#!/usr/bin/env python3
"""Offline Kaggle Cell-3 Runtime for Clean-Room v8 Unified 2-Head (D_NDCG_MRR_Bin + G2_phys Meta-Gate).

Drops directly into Cell 3 on top of Cell 1 (russcore/casmi-clean-d9-7of11-code-v6) and
Cell 2 (russcore/casmi-fusion-d9s3-v4) WITHOUT modifying Cell 1 or Cell 2!
Reads Cell 1 & Cell 2 outputs on /kaggle/working and /kaggle/tmp/fusion:
  - submission.csv (Cell 2 V4-B + IB-052; immediately backed up for byte-identical fail-closed rollback!)
  - submission.his.csv + his_pool.parquet + locked_ids.json (Cell 1 DB lists, scores, top_score, s1 locks)
  - /kaggle/tmp/fusion/bprime-*.csv (long11 B' beams), bigdec-*.json (big300i B128 beams),
    blend-*.pool.json + blend-*.scored.json (316M FM total_p2s & fwd_s2p_all)
  - test.parquet (MS2 spectra)
Scores 5-fold CleanPeakFP-PB-v1, 5-fold CleanDreaMS-v1, 5-fold FIORA-v2, and (when enabled by manifest)
5-fold FM-IsoRank-S2P-v1 over each unlocked molecule's metric-key-deduplicated union pool, computes the
exact v8 feature table + G2_phys Meta-Gate, ranks with exported Head_C2 & Head_C3 LightGBM models,
enforces exact 25 unique valid SMILES/row & hard-locked invariance, and atomically writes submission.csv.
Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, QED, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


class _LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / float(r)
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features, dtype=torch.float32), requires_grad=False)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32), requires_grad=False)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale


def _inject_lora(
    model: nn.Module,
    start_layer: int = 12,
    r: int = 16,
    alpha: float = 32.0,
    targets: tuple[str, ...] = ("qkv", "proj", "out"),
) -> list[_LoRALinear]:
    adapters: list[_LoRALinear] = []
    for i in range(start_layer, len(model.blocks)):
        blk = model.blocks[i]
        for attr in targets:
            if hasattr(blk, attr) and isinstance(getattr(blk, attr), nn.Linear):
                w = _LoRALinear(getattr(blk, attr), r=r, alpha=alpha)
                setattr(blk, attr, w)
                adapters.append(w)
    return adapters


def _native_amp_dtype(dev: torch.device, *, prefer_fp16: bool = False, tag: str = "") -> torch.dtype:
    """Check native BF16 hardware support (never software emulation on T4!) and log effective dtype."""
    if dev.type != "cuda":
        return torch.float32
    with torch.cuda.device(dev):
        cap = torch.cuda.get_device_capability(dev)
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(cap[0] >= 8)
    amp_dt = torch.float16 if (prefer_fp16 or not native_bf16) else torch.bfloat16
    if tag:
        print(f"[amp:{tag}] dev={dev} cap={cap} native_bf16={native_bf16} amp_dt={amp_dt}", flush=True)
    return amp_dt


def _set_lora_enabled(adapters: list[_LoRALinear], enabled: bool) -> None:
    for ad in adapters:
        ad.enabled = enabled


def _compute_fp6311_from_smiles(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    g3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ma = np.zeros(167, dtype=np.int8)
    out = np.zeros((len(smis), 6311), dtype=np.uint8)
    ok = np.zeros(len(smis), dtype=np.bool_)
    for i, s in enumerate(smis):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        out[i, :4096] = g2.GetFingerprintAsNumPy(m)
        out[i, 4096:6144] = g3.GetFingerprintAsNumPy(m)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), ma)
        out[i, 6144:] = (ma > 0).astype(np.uint8)
        ok[i] = True
    return out, ok


def _z(x: np.ndarray, clip: float = 3.5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    mu = float(np.mean(x[fin]))
    sd = float(np.std(x[fin]))
    if sd < 1e-9:
        return np.zeros_like(x)
    return np.clip(np.where(fin, (x - mu) / sd, 0.0), -clip, clip)


def _rank_inv(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    ord_i = np.argsort(-x, kind="stable")
    rk = np.empty_like(ord_i)
    rk[ord_i] = np.arange(1, x.size + 1)
    return 1.0 / rk.astype(np.float64)


def _gap_max(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    mx = float(np.max(x[fin]))
    return np.where(fin, x - mx, -10.0)


def _z_subset(vals: np.ndarray, valid: np.ndarray, clip: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(vals)
    z = np.zeros(n, dtype=np.float32)
    gap = np.full(n, -4.0, dtype=np.float32)
    rk_inv = np.zeros(n, dtype=np.float32)
    idx = np.flatnonzero(valid)
    if idx.size < 2:
        return z, gap, rk_inv
    v = vals[idx]
    mu, sd = float(np.mean(v)), float(np.std(v))
    if sd > 1e-8:
        zv = np.clip((v - mu) / sd, -clip, clip)
        z[idx] = zv.astype(np.float32)
        gap[idx] = (zv - float(np.max(zv))).astype(np.float32)
        gap[~valid] = float(np.min(gap[idx])) - 0.5
    ord_i = np.argsort(-v, kind="stable")
    for r, ii in enumerate(ord_i):
        rk_inv[idx[ii]] = 1.0 / (r + 1.0)
    return z, gap, rk_inv


def _sm(x: np.ndarray, T: float = 1.5) -> np.ndarray:
    z = (x - np.max(x)) / T
    e = np.exp(np.clip(z, -40.0, 0.0))
    return e / (e.sum() + 1e-12)


def _ent(p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


def _ent_norm(p: np.ndarray) -> float:
    """Normalized entropy matching eval_v9c_gate_v3_clean_cpu._ent bit-for-bit."""
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q = q / max(float(q.sum()), 1e-12)
    return float(-(q * np.log(q)).sum() / max(math.log(len(q)), 1.0)) if len(q) > 1 else 0.0


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p / (1.0 - p)))


def _sig(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def compute_disputed_and_cloud(
    B: np.ndarray,
    z_logits: np.ndarray,
    w_fm: np.ndarray,
    idx_db1: int,
    idx_bm1: int,
) -> dict[str, np.ndarray]:
    k = B.shape[0]
    if k == 0:
        return {}
    inter = B @ B.T
    pop = B.sum(axis=1)
    union = pop[:, None] + pop[None, :] - inter
    T = inter / np.maximum(union, 1.0)
    np.fill_diagonal(T, 0.0)
    xor_cnt = np.maximum(pop[:, None] + pop[None, :] - 2.0 * inter, 0.0)
    pb_raw = (B @ z_logits).astype(np.float64)
    W_diff = pb_raw[:, None] - pb_raw[None, :]
    W_norm = W_diff / np.sqrt(xor_cnt + 4.0)
    P_win = 1.0 / (1.0 + np.exp(-np.clip(W_norm / 1.5, -20.0, 20.0)))
    np.fill_diagonal(P_win, 0.5)

    prelim = _z(pb_raw) + w_fm
    top12 = np.argsort(-prelim, kind="stable")[: min(12, k)]
    top5 = top12[: min(5, k)]

    B12 = B[top12]
    p_bit = B12.mean(axis=0)
    disp_w = (4.0 * p_bit * (1.0 - p_bit)).astype(np.float32)
    pb_disp_var = (B @ (z_logits * disp_w)).astype(np.float64)

    copeland_12 = np.zeros(k, dtype=np.float64)
    min_win_5 = np.zeros(k, dtype=np.float64)
    win_closest3 = np.zeros(k, dtype=np.float64)
    tani_max_rival = np.zeros(k, dtype=np.float64)
    for a in range(k):
        rivals12 = [b for b in top12 if b != a]
        copeland_12[a] = float(P_win[a, rivals12].mean()) if rivals12 else 0.5
        rivals5 = [b for b in top5 if b != a]
        min_win_5[a] = float(P_win[a, rivals5].min()) if rivals5 else 0.5
        if rivals12:
            t_r = T[a, rivals12]
            ord_t = np.argsort(-t_r)[: min(3, len(rivals12))]
            c3 = [rivals12[i] for i in ord_t]
            win_closest3[a] = float(P_win[a, c3].mean())
            tani_max_rival[a] = float(t_r[ord_t[0]])
        else:
            win_closest3[a] = 0.5

    w_sm = np.exp(np.clip(w_fm - np.max(w_fm), -20.0, 0.0))
    w_sm = w_sm / (w_sm.sum() + 1e-12)
    tani_cloud = T @ w_sm
    tani_db1 = T[:, idx_db1] if idx_db1 >= 0 else np.zeros(k, dtype=np.float64)
    tani_bm1 = T[:, idx_bm1] if idx_bm1 >= 0 else np.zeros(k, dtype=np.float64)
    if idx_db1 >= 0:
        tani_db1[idx_db1] = 1.0
    if idx_bm1 >= 0:
        tani_bm1[idx_bm1] = 1.0
    return {
        "pb_disp_var_z": _z(pb_disp_var),
        "pb_copeland_12": copeland_12,
        "pb_min_win_5": min_win_5,
        "pb_win_closest3": win_closest3,
        "tani_cloud": tani_cloud,
        "tani_max_rival": tani_max_rival,
        "tani_db1": tani_db1,
        "tani_bm1": tani_bm1,
    }


def extract_v8_gate_vec(
    feat_dict: dict[str, np.ndarray],
    p2: np.ndarray,
    p3: np.ndarray,
    *,
    strict_cell2: bool,
    use_s2pv1: bool,
    use_stageb_symm: bool = False,
    use_m4k_symm: bool = False,
    use_dreams_isorank_v2: bool = False,
    use_dreams_isorank_v3: bool = False,
    use_pl16: bool = False,
    use_p2s_v2fd: bool = False,
) -> np.ndarray:
    """Bit-exact replica of eval_v8c_metagate_cpu.extract_query_gate_feats + train_v8_deploy_oof961_cpu.extract_gate_feats_ext."""
    in_db = feat_dict["in_db"] > 0.5
    in_bm = (feat_dict["in_l11"] > 0.5) | (feat_dict["in_big"] > 0.5)
    bm_only = (~in_db) & in_bm
    has_db = bool(in_db.any())

    def _mx(col: str, mask: np.ndarray, default: float = -3.0) -> float:
        if (not mask.any()) or col not in feat_dict:
            return default
        v = feat_dict[col][mask]
        return float(np.nanmax(v)) if v.size else default

    def _top2_gap(col: str, mask: np.ndarray) -> float:
        if mask.sum() < 2 or col not in feat_dict:
            return 0.0
        v = np.sort(feat_dict[col][mask])[::-1]
        return float(v[0] - v[1])

    db_fiora_raw = _mx("fiora_raw", in_db, 0.0)
    bo_fiora_raw = _mx("fiora_raw", bm_only, 0.0)
    db_fiora_z = _mx("fiora_z", in_db, -3.0)
    bo_fiora_z = _mx("fiora_z", bm_only, -3.0)

    db_s2p_z = _mx("fm_s2p_z", in_db, -3.0)
    bo_s2p_z = _mx("fm_s2p_z", bm_only, -3.0)
    db_s2p_frag = 0.0 if strict_cell2 else _mx("fm_s2p_frag_z", in_db, -3.0)
    bo_s2p_frag = 0.0 if strict_cell2 else _mx("fm_s2p_frag_z", bm_only, -3.0)
    db_p2s_z = _mx("fm_p2s_z", in_db, -3.0)
    bo_p2s_z = _mx("fm_p2s_z", bm_only, -3.0)
    db_dual_z = _mx("fm_dual_z", in_db, -3.0)
    bo_dual_z = _mx("fm_dual_z", bm_only, -3.0)

    db_pb_z = _mx("pb_ens_z", in_db, -3.0)
    bo_pb_z = _mx("pb_ens_z", bm_only, -3.0)
    db_pk_z = _mx("pb_pk_z", in_db, -3.0)
    bo_pk_z = _mx("pb_pk_z", bm_only, -3.0)
    db_dr_z = _mx("pb_dr_z", in_db, -3.0)
    bo_dr_z = _mx("pb_dr_z", bm_only, -3.0)
    db_disp_z = _mx("pb_disp_var_z", in_db, -3.0)
    bo_disp_z = _mx("pb_disp_var_z", bm_only, -3.0)

    votes_bo = (
        float(bo_fiora_raw > db_fiora_raw)
        + float(bo_s2p_z > db_s2p_z)
        + float(bo_p2s_z > db_p2s_z)
        + float(bo_pk_z > db_pk_z)
        + float(bo_dr_z > db_dr_z)
    )
    if has_db:
        db_idx = np.flatnonzero(in_db)
        i_db1 = db_idx[int(np.argmax(feat_dict["db_score"][db_idx]))]
        db1_fiora = float(feat_dict["fiora_raw"][i_db1])
        db1_s2p = float(feat_dict["fm_s2p_z"][i_db1])
        db1_pb = float(feat_dict["pb_ens_z"][i_db1])
    else:
        db1_fiora, db1_s2p, db1_pb = 0.0, -3.0, -3.0

    p2_s = np.sort(p2)[::-1]
    p3_s = np.sort(p3)[::-1]
    p2_top1 = float(p2_s[0]) if p2_s.size else 0.0
    p2_m12 = float(p2_s[0] - p2_s[1]) if p2_s.size > 1 else p2_top1
    p2_ent = _ent(p2)
    p3_top1 = float(p3_s[0]) if p3_s.size else 0.0
    p3_m12 = float(p3_s[0] - p3_s[1]) if p3_s.size > 1 else p3_top1
    p3_ent = _ent(p3)

    pure_phys = np.array([
        float(feat_dict["q_db_ts"][0]), float(feat_dict["q_db_margin12"][0]),
        float(feat_dict["q_is_neg"][0]), float(feat_dict["q_is_dual"][0]),
        float(feat_dict["q_log_nacq"][0]), float(feat_dict["q_log_mass"][0]),
        db_fiora_raw, bo_fiora_raw, bo_fiora_raw - db_fiora_raw, bo_fiora_z - db_fiora_z,
        bo_s2p_z - db_s2p_z, (0.0 if strict_cell2 else (bo_s2p_frag - db_s2p_frag)),
        bo_p2s_z - db_p2s_z, bo_dual_z - db_dual_z,
        bo_pb_z - db_pb_z, bo_pk_z - db_pk_z, bo_dr_z - db_dr_z, bo_disp_z - db_disp_z,
        votes_bo, db1_fiora, db1_s2p, db1_pb,
        p2_top1, p2_m12, p2_ent, p3_top1, p3_m12, p3_ent,
        _top2_gap("fiora_raw", in_db), _top2_gap("fiora_raw", bm_only),
    ], dtype=np.float32)

    vecs = [pure_phys]
    if use_s2pv1:
        sc = feat_dict["s2p_scored"] > 0.5
        db_sl = _mx("s2p_lora_z", in_db & sc, -3.0)
        bo_sl = _mx("s2p_lora_z", bm_only & sc, -3.0)
        db_sd = _mx("s2p_delta_z", in_db & sc, -3.0)
        bo_sd = _mx("s2p_delta_z", bm_only & sc, -3.0)
        vecs.append(np.array([bo_sl - db_sl, bo_sd - db_sd, float(bo_sl > db_sl)], dtype=np.float32))
    if use_stageb_symm:
        sb_diffs = []
        sb_votes = 0.0
        for c in ("sb_fsub_list_z", "sb_sgpt_tot_z", "sb_sphr_tot_z", "sb_spgine_z", "sb_frnet_z", "sb_mist_bce_z", "sb_mean7_z"):
            db_v = _mx(c, in_db, -3.0)
            bo_v = _mx(c, bm_only, -3.0)
            sb_diffs.append(bo_v - db_v)
            if c != "sb_mean7_z":
                sb_votes += float(bo_v > db_v)
        sb_diffs.append(sb_votes)
        vecs.append(np.asarray(sb_diffs, dtype=np.float32))
    if use_m4k_symm:
        vecs.append(np.asarray([
            _mx("m4k_cfp_bce_z", bm_only, -3.0) - _mx("m4k_cfp_bce_z", in_db, -3.0),
            _mx("m4k_pkfp_bce_z", bm_only, -3.0) - _mx("m4k_pkfp_bce_z", in_db, -3.0),
            _mx("m4k_ens_bce_z", bm_only, -3.0) - _mx("m4k_ens_bce_z", in_db, -3.0),
        ], dtype=np.float32))
    if use_dreams_isorank_v2:
        db_dz, bo_dz = _mx("dir2_z", in_db, -3.0), _mx("dir2_z", bm_only, -3.0)
        db_dr, bo_dr = _mx("dir2_raw", in_db, -5.0), _mx("dir2_raw", bm_only, -5.0)
        vecs.append(np.asarray([bo_dz - db_dz, bo_dr - db_dr, float(bo_dz > db_dz)], dtype=np.float32))
    elif use_dreams_isorank_v3:
        db_d3z, bo_d3z = _mx("dir3_z", in_db, -3.0), _mx("dir3_z", bm_only, -3.0)
        db_d3r, bo_d3r = _mx("dir3_raw", in_db, -5.0), _mx("dir3_raw", bm_only, -5.0)
        vecs.append(np.asarray([bo_d3z - db_d3z, bo_d3r - db_d3r, float(bo_d3z > db_d3z)], dtype=np.float32))
    if use_pl16:
        has_bm = float(bm_only.any())
        db_pr, bo_pr = _mx("pl16_raw", in_db, -5.0), _mx("pl16_raw", bm_only, -5.0)
        db_pz, bo_pz = _mx("pl16_z", in_db, -3.0), _mx("pl16_z", bm_only, -3.0)
        vecs.append(np.asarray([
            (bo_pr - db_pr) * has_bm, (bo_pz - db_pz) * has_bm,
            float(bo_pr > db_pr) * has_bm, db_pr, bo_pr * has_bm,
        ], dtype=np.float32))
    if use_dreams_isorank_v2 and use_dreams_isorank_v3:
        db_d3z, bo_d3z = _mx("dir3_z", in_db, -3.0), _mx("dir3_z", bm_only, -3.0)
        db_d3r, bo_d3r = _mx("dir3_raw", in_db, -5.0), _mx("dir3_raw", bm_only, -5.0)
        vecs.append(np.asarray([bo_d3z - db_d3z, bo_d3r - db_d3r, float(bo_d3z > db_d3z)], dtype=np.float32))
    if use_p2s_v2fd:
        db_p2z, bo_p2z = _mx("p2s_lora_z", in_db, -3.0), _mx("p2s_lora_z", bm_only, -3.0)
        db_p2d, bo_p2d = _mx("p2s_delta_z", in_db, -3.0), _mx("p2s_delta_z", bm_only, -3.0)
        vecs.append(np.asarray([bo_p2z - db_p2z, bo_p2d - db_p2d, float(bo_p2z > db_p2z)], dtype=np.float32))
    return np.nan_to_num(np.concatenate(vecs), nan=0.0)


def extract_v10_gate_vec(
    feat_dict: dict[str, np.ndarray],
    p2_lgb: np.ndarray,
    p3_lgb: np.ndarray,
    p2_mlp: np.ndarray,
    manifest: dict[str, Any],
) -> np.ndarray:
    """Bit-exact replica of G0 / G2_NoSet / G3_Clean + extra_gate_cols from eval_v9c_gate_v3_clean_cpu & eval_v10."""
    base = extract_v8_gate_vec(
        feat_dict, p2_lgb, p3_lgb,
        strict_cell2=bool(manifest.get("strict_cell2", True)),
        use_s2pv1=bool(manifest.get("use_s2pv1", False)),
        use_stageb_symm=bool(manifest.get("use_stageb_symm", False)),
        use_m4k_symm=bool(manifest.get("use_m4k_symm", False)),
        use_dreams_isorank_v2=bool(manifest.get("use_dreams_isorank_v2", False)),
        use_dreams_isorank_v3=bool(manifest.get("use_dreams_isorank_v3", False)),
        use_pl16=bool(manifest.get("use_pl16", False)),
        use_p2s_v2fd=bool(manifest.get("use_p2s_v2fd", False)),
    ).astype(np.float64)

    gate_ver = str(manifest.get("gate_version", "g0")).strip().lower()
    extra_cols = list(manifest.get("extra_gate_cols") or [])
    in_db = feat_dict["in_db"] > 0.5
    in_l11 = feat_dict["in_l11"] > 0.5
    in_big = feat_dict["in_big"] > 0.5
    bm_only = (in_l11 | in_big) & (~in_db)
    has_bm = float(bm_only.any())

    def _mx_a(arr: np.ndarray, mask: np.ndarray, default: float = -3.0) -> float:
        return float(np.nanmax(arr[mask])) if (mask.any() and np.isfinite(arr[mask]).any()) else default

    parts = [base]
    if gate_ver in ("g2_noset", "g3_clean"):
        neg_disp = -feat_dict["pb_disp_var_z"].astype(np.float64)
        db_nd, bo_nd = _mx_a(neg_disp, in_db, -3.0), _mx_a(neg_disp, bm_only, -3.0)
        neg_dmr = -feat_dict["pb_disp_minus_raw"].astype(np.float64)
        db_dmr, bo_dmr = _mx_a(neg_dmr, in_db, -3.0), _mx_a(neg_dmr, bm_only, -3.0)

        p2m_db_sum = float(p2_mlp[in_db].sum()) if in_db.any() else 0.0
        p2m_top1 = float(p2_mlp.max()) if len(p2_mlp) else 0.0
        p2m_db_max = _mx_a(p2_mlp, in_db, 0.0)
        p2m_bo_max = _mx_a(p2_mlp, bm_only, 0.0)
        p3l_db_sum = float(p3_lgb[in_db].sum()) if in_db.any() else 0.0
        p3l_bo_max = _mx_a(p3_lgb, bm_only, 0.0)
        p3l_db_max = _mx_a(p3_lgb, in_db, 0.0)

        z0 = np.zeros_like(neg_disp)
        b_pop = _mx_a(feat_dict.get("i_pc_pop_log", z0).astype(np.float64), in_db, 0.0)
        b_t1 = _mx_a(feat_dict.get("i_t1_bio_prior", z0).astype(np.float64), in_db, 0.0)
        b_ref = _mx_a(feat_dict.get("i_t1_log1p_refs", z0).astype(np.float64), in_db, 0.0)
        parts.append(np.array([
            db_nd, bo_nd, bo_nd - db_nd,
            db_dmr, bo_dmr, bo_dmr - db_dmr,
            p2m_db_sum, p2m_top1, p2m_db_max - p2m_bo_max,
            p3l_db_sum, p3l_bo_max - p3l_db_max,
            b_pop, b_t1, b_ref,
        ], dtype=np.float64))

    if gate_ver == "g3_clean":
        pl_cols = list(manifest.get("pl16_cols") or [])
        gaps, wins = [], 0
        for c in pl_cols:
            if c not in feat_dict:
                continue
            arr = feat_dict[c].astype(np.float64)
            db_v = _mx_a(arr, in_db, -3.0)
            bo_v = _mx_a(arr, bm_only, -3.0)
            gaps.append((bo_v - db_v) * has_bm)
            if bo_v > db_v and has_bm > 0.5:
                wins += 1
        gaps_a = np.asarray(gaps, dtype=np.float64) if gaps else np.zeros(1)
        if in_db.any():
            db_idx = np.flatnonzero(in_db)
            top_db_i = db_idx[int(np.argmax(p2_lgb[db_idx]))]
            top_db_l11 = float(in_l11[top_db_i])
            top_db_big = float(in_big[top_db_i])
            top_db_both = float(in_l11[top_db_i] and in_big[top_db_i])
            top_db_p3_rank_inv = float(1.0 / (1 + int((p3_lgb > p3_lgb[top_db_i]).sum())))
        else:
            top_db_l11 = top_db_big = top_db_both = top_db_p3_rank_inv = 0.0
        if bm_only.any() and "tani_db1" in feat_dict:
            bo_idx = np.flatnonzero(bm_only)
            top_bo_i = bo_idx[int(np.argmax(p3_lgb[bo_idx]))]
            bo_tani_db1 = float(feat_dict["tani_db1"][top_bo_i])
            bo_in_both = float(in_l11[top_bo_i] and in_big[top_bo_i])
        else:
            bo_tani_db1 = bo_in_both = 0.0
        pl_p = _sm(feat_dict["pl16_raw"].astype(np.float64), 1.5)
        pl_db_sum = float(pl_p[in_db].sum()) if in_db.any() else 0.0
        pl_top1_is_db = float(in_db[int(np.argmax(pl_p))]) if len(pl_p) else 0.0
        parts.append(np.array([
            float(wins) / max(len(gaps), 1),
            float(np.median(gaps_a)), float(np.percentile(gaps_a, 25)),
            float(np.percentile(gaps_a, 75)), float(np.mean(gaps_a)), float(np.std(gaps_a)),
            top_db_l11, top_db_big, top_db_both, top_db_p3_rank_inv,
            bo_tani_db1, bo_in_both,
            pl_db_sum, pl_top1_is_db, _ent_norm(p2_lgb), _ent_norm(p2_mlp), _ent_norm(p3_lgb),
        ], dtype=np.float64))

    if extra_cols:
        ex_g = []
        for ec in extra_cols:
            arr = feat_dict[ec].astype(np.float64)
            dv = _mx_a(arr, in_db, -3.0)
            bv = _mx_a(arr, bm_only, -3.0)
            ex_g.extend([dv, bv, bv - dv])
        parts.append(np.asarray(ex_g, dtype=np.float64))

    return np.nan_to_num(np.concatenate(parts), nan=0.0)


def _predict_listnet_mlp_numpy(X: np.ndarray, npz_d: dict[str, np.ndarray]) -> np.ndarray:
    """Bit-exact pure-NumPy forward pass for exported ListNetResMLP (zero PyTorch overhead)."""
    x = np.clip(np.nan_to_num((X.astype(np.float64) - npz_d["mu"]) / npz_d["sd"], nan=0.0), -5.0, 5.0)
    skip_out = x @ npz_d["skip_W"].T + npz_d["skip_b"]

    def _ln(v: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = v.mean(axis=-1, keepdims=True)
        var = ((v - m) ** 2).mean(axis=-1, keepdims=True)
        return ((v - m) / np.sqrt(var + 1e-5)) * w + b

    def _silu(v: np.ndarray) -> np.ndarray:
        return v / (1.0 + np.exp(-np.clip(v, -40.0, 40.0)))

    h = _silu(_ln(x @ npz_d["l1_W"].T + npz_d["l1_b"], npz_d["ln1_w"], npz_d["ln1_b"]))
    h = _silu(_ln(h @ npz_d["l2_W"].T + npz_d["l2_b"], npz_d["ln2_w"], npz_d["ln2_b"]))
    out = h @ npz_d["l3_W"].T + npz_d["l3_b"]
    return (skip_out + out).reshape(-1)


def score_v8_molecule_parts(
    feat_dict: dict[str, np.ndarray],
    manifest: dict[str, Any],
    h2_boosters: list[tuple[str, Any]],
    h3_boosters: list[tuple[str, Any]],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run exported Head_C2, Head_C3, and G2_phys Meta-Gate ONCE and return `(p2, p3, p_gate)`.

    Gate-shift blending (`w * p2 + (1 - w) * p3`) is purely algebraic on `(p2, p3, p_gate)`,
    avoiding duplicate booster passes for Selective R1 and Option B base-anchor scoring (Round-8 P2).
    """
    c2_cols = manifest.get("c2_feature_cols") or manifest["feature_cols"]
    c3_cols = manifest.get("c3_feature_cols") or manifest["feature_cols"]
    X2 = np.column_stack([feat_dict[c] for c in c2_cols]).astype(np.float32)
    X3 = X2 if (c3_cols == c2_cols) else np.column_stack([feat_dict[c] for c in c3_cols]).astype(np.float32)
    T = float(manifest.get("softmax_temp", 1.5))
    w_xgb = float(manifest.get("xgb_weight", 0.0)) if bool(manifest.get("use_xgb_heads", False)) else 0.0
    use_mlp = bool(manifest.get("use_mlp_heads", False))
    w_mlp_c2 = float(manifest.get("w_mlp_c2", 0.0)) if use_mlp else 0.0
    w_mlp_c3 = float(manifest.get("w_mlp_c3", 0.0)) if use_mlp else 0.0
    decoupled_gate = bool(manifest.get("decoupled_gate", False))

    def _ens_pred(boosters: list[tuple[str, Any]], X_in: np.ndarray, w_mlp: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lgb_acc = np.zeros(X_in.shape[0], dtype=np.float64)
        xgb_acc = np.zeros(X_in.shape[0], dtype=np.float64)
        mlp_acc = np.zeros(X_in.shape[0], dtype=np.float64)
        n_lgb, n_xgb, n_mlp = 0, 0, 0
        dm_x = None
        for head_t, bst in boosters:
            if head_t.startswith("xgb_"):
                if dm_x is None:
                    import xgboost as _xgb
                    dm_x = _xgb.DMatrix(X_in)
                xgb_acc += bst.predict(dm_x, output_margin=True)
                n_xgb += 1
            elif head_t == "mlp":
                if w_mlp > 0.0:
                    mlp_acc += _predict_listnet_mlp_numpy(X_in, bst)
                    n_mlp += 1
            else:
                lgb_acc += bst.predict(X_in, raw_score=(head_t == "bin"))
                n_lgb += 1
        out_lgb = lgb_acc / float(max(1, n_lgb))
        out_mlp = (mlp_acc / float(n_mlp)) if n_mlp > 0 else out_lgb.copy()
        out = out_lgb.copy()
        if n_xgb > 0 and w_xgb > 0.0:
            out = (1.0 - w_xgb) * out + w_xgb * (xgb_acc / float(n_xgb))
        if n_mlp > 0 and w_mlp > 0.0:
            out = (1.0 - w_mlp) * out + w_mlp * out_mlp
        return out, out_lgb, out_mlp

    l2, l2_lgb, l2_mlp = _ens_pred(h2_boosters, X2, w_mlp_c2)
    l3, l3_lgb, _ = _ens_pred(h3_boosters, X3, w_mlp_c3)
    p2 = _sm(l2, T)
    p3 = _sm(l3, T)
    p2_g = _sm(l2_lgb, T) if decoupled_gate else p2
    p3_g = _sm(l3_lgb, T) if decoupled_gate else p3
    p2_m = _sm(l2_mlp, T)
    if str(manifest.get("gate_version", "g0")).strip().lower() != "g0" or bool(manifest.get("extra_gate_cols")):
        qv = extract_v10_gate_vec(feat_dict, p2_g, p3_g, p2_m, manifest)
    else:
        qv = extract_v8_gate_vec(
            feat_dict, p2_g, p3_g,
            strict_cell2=bool(manifest.get("strict_cell2", True)),
            use_s2pv1=bool(manifest.get("use_s2pv1", False)),
            use_stageb_symm=bool(manifest.get("use_stageb_symm", False)),
            use_m4k_symm=bool(manifest.get("use_m4k_symm", False)),
            use_dreams_isorank_v2=bool(manifest.get("use_dreams_isorank_v2", False)),
            use_dreams_isorank_v3=bool(manifest.get("use_dreams_isorank_v3", False)),
            use_pl16=bool(manifest.get("use_pl16", False)),
            use_p2s_v2fd=bool(manifest.get("use_p2s_v2fd", False)),
        )
    pgs = []
    for gm in manifest["gate_models"]:
        mu = np.asarray(gm["mean"], dtype=np.float64)
        sc = np.asarray(gm["scale"], dtype=np.float64)
        cf = np.asarray(gm["coef"], dtype=np.float64)
        ic = float(gm["intercept"])
        xz = (qv.astype(np.float64) - mu) / np.where(sc < 1e-12, 1.0, sc)
        pgs.append(_sig(float(np.dot(xz, cf) + ic)))
    pg = float(np.mean(pgs))
    return p2, p3, pg


def score_v8_molecule_from_features(
    feat_dict: dict[str, np.ndarray],
    manifest: dict[str, Any],
    h2_boosters: list[tuple[str, Any]],
    h3_boosters: list[tuple[str, Any]],
    gate_shift: float,
) -> tuple[np.ndarray, float]:
    """Run exported Head_C2, Head_C3 (LGBM + optional XGBoost / Pure-NumPy ListNet-MLP), and G2_phys Meta-Gate."""
    p2, p3, pg = score_v8_molecule_parts(feat_dict, manifest, h2_boosters, h3_boosters)
    w = _sig(_logit(pg) + float(gate_shift))
    return w * p2 + (1.0 - w) * p3, pg


def _load_boosters(art_dir: Path, manifest: dict[str, Any]) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    h2, h3 = [], []
    use_xgb = bool(manifest.get("use_xgb_heads", False)) and float(manifest.get("xgb_weight", 0.0)) > 0.0
    xgb_heads = list(manifest.get("xgb_heads") or []) if use_xgb else []
    use_mlp = bool(manifest.get("use_mlp_heads", False))
    w_mlp_c2 = float(manifest.get("w_mlp_c2", 0.0)) if use_mlp else 0.0
    w_mlp_c3 = float(manifest.get("w_mlp_c3", 0.0)) if use_mlp else 0.0
    _xgb = None
    if xgb_heads:
        import xgboost as _xgb
    for fk in manifest["folds"]:
        for sd in manifest["seeds"]:
            for hd in manifest["heads"]:
                p2 = art_dir / f"head_c2_f{fk}_{hd}_s{sd}.txt"
                p3 = art_dir / f"head_c3_f{fk}_{hd}_s{sd}.txt"
                assert p2.is_file() and p3.is_file(), f"Missing exported v8 model: {p2} / {p3}"
                h2.append((hd, lgb.Booster(model_file=str(p2))))
                h3.append((hd, lgb.Booster(model_file=str(p3))))
            for xhd in xgb_heads:
                px2 = art_dir / f"head_c2_f{fk}_{xhd}_s{sd}.json"
                px3 = art_dir / f"head_c3_f{fk}_{xhd}_s{sd}.json"
                assert px2.is_file() and px3.is_file(), f"Missing exported XGB model: {px2} / {px3}"
                b2, b3 = _xgb.Booster(), _xgb.Booster()
                b2.load_model(str(px2))
                b3.load_model(str(px3))
                h2.append((xhd, b2))
                h3.append((xhd, b3))
        for msd in manifest.get("mlp_seeds", manifest["seeds"]):
            if w_mlp_c2 > 0.0:
                pm2 = art_dir / f"head_c2_f{fk}_mlp_s{msd}.npz"
                assert pm2.is_file(), f"Missing exported MLP C2 model: {pm2}"
                h2.append(("mlp", {k: np.asarray(v, dtype=np.float64) for k, v in np.load(pm2).items()}))
            if w_mlp_c3 > 0.0:
                pm3 = art_dir / f"head_c3_f{fk}_mlp_s{msd}.npz"
                assert pm3.is_file(), f"Missing exported MLP C3 model: {pm3}"
                h3.append(("mlp", {k: np.asarray(v, dtype=np.float64) for k, v in np.load(pm3).items()}))
    return h2, h3


def _find_input(owner: str, name: str) -> Path | None:
    for base in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
        for cand in (base / name, base / owner / name):
            if cand.is_dir():
                return cand
    return None


_FM_IMPORT_LOCK = threading.Lock()


def _check_deadline(deadline_ts: float | None, stage: str) -> None:
    if deadline_ts is not None and time.time() >= deadline_ts:
        raise TimeoutError(f"v11 Cell-3 hit internal safety deadline ({stage})")


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return ("out of memory" in msg) or ("cuda error: out of memory" in msg)
    return False


def _lpt_balance_2way(items: Sequence[tuple[str, float]]) -> tuple[list[str], list[str]]:
    """Deterministic Longest-Processing-Time-first 2-GPU load balancer (0 drops, 0 dups)."""
    ordered = sorted(items, key=lambda kv: (-float(kv[1]), str(kv[0])))
    b0: list[str] = []
    b1: list[str] = []
    l0 = 0.0
    l1 = 0.0
    for key, wt in ordered:
        w = max(0.0, float(wt))
        if l0 <= l1:
            b0.append(str(key))
            l0 += w
        else:
            b1.append(str(key))
            l1 += w
    return b0, b1


def _ensure_fm_casmi_importable(fm_src_dir: Path, dz_code_dir: Path | None = None) -> None:
    """Thread-safely ensure fm_src_dir/casmi (metric, spectrum_likelihood, tokens2) is importable."""
    s_fm = str(fm_src_dir)
    fm_pkg = str(fm_src_dir / "casmi")
    with _FM_IMPORT_LOCK:
        if not sys.path or sys.path[0] != s_fm:
            try:
                sys.path.remove(s_fm)
            except ValueError:
                pass
            sys.path.insert(0, s_fm)
        if "casmi" in sys.modules:
            pkg_path = getattr(sys.modules["casmi"], "__path__", None)
            if pkg_path is not None and fm_pkg not in pkg_path:
                pkg_path.insert(0, fm_pkg)
        else:
            import casmi  # noqa: F401
            pkg_path = getattr(sys.modules["casmi"], "__path__", None)
            if pkg_path is not None and dz_code_dir is not None:
                dz_pkg = str(dz_code_dir / "casmi")
                if Path(dz_pkg).is_dir() and dz_pkg not in pkg_path:
                    pkg_path.append(dz_pkg)


@torch.no_grad()
def _masked_upper_seq_ll(
    model: nn.Module,
    adapters: list[_LoRALinear],
    start_layer: int,
    rel_layers: Any,
    h_mid: torch.Tensor,
    rotation: Any,
    bias: Any,
    see: Any,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    lora_on: bool,
    scale_val: float,
    dev: torch.device,
    amp_dt: torch.dtype,
    *,
    sqrt_norm: bool = False,
) -> np.ndarray:
    """Bit-exact masked-token LM-head GEMM & CE over upper blocks (cuts 35-50% LM-head FLOPs & VRAM)."""
    _set_lora_enabled(adapters, lora_on)
    for ad in adapters:
        ad.scale = scale_val
    b_sz, l_sz = tgt.shape
    mask_bool = mask.bool()
    if not bool(mask_bool.any()):
        return np.zeros(b_sz, dtype=np.float32)
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=(dev.type == "cuda")):
        x = h_mid
        for idx_b in range(start_layer, len(model.blocks)):
            x = model.blocks[idx_b](x, rotation, bias if (not rel_layers or idx_b < rel_layers) else None, see)
        x_m = x[mask_bool]
        logits_m = model.ln(x_m) @ model.embed.weight.T
    nll_m = F.cross_entropy(logits_m.float(), tgt[mask_bool], reduction="none")
    # Scatter into tiny [B, L] fp32 tensor for deterministic sum(dim=-1) identical to unmasked path
    nll_full = torch.zeros((b_sz, l_sz), dtype=torch.float32, device=tgt.device)
    nll_full[mask_bool] = nll_m
    raw_s = -nll_full.sum(dim=-1)
    if sqrt_norm:
        raw_s = raw_s / torch.sqrt(mask_bool.sum(dim=-1).float().clamp(min=1.0))
    return raw_s.cpu().numpy()


@torch.no_grad()
def _score_s2p_5fold_gpu(
    model_ckpt: Path,
    teacher_ckpt: Path,
    vocab_path: Path,
    lora_ckpts: list[Path],
    test_pq: Path,
    need_by_mol: dict[str, set[str]],
    fm_src_dir: Path,
    *,
    max_acq: int = 6,
    device_str: str = "cuda:0",
    compute_w05: bool = True,
    w05_allow_by_mol: dict[str, set[str]] | None = None,
    tokens_per_pass: int = 20480,
    max_batch: int = 32,
    p2s_tokens_per_pass: int = 16384,
    p2s_max_batch: int = 24,
    p2s_lora_ckpts: list[Path] | None = None,
    p2s_max_acq: int = 3,
    masses_fallback: dict[str, float] | None = None,
    deadline_ts: float | None = None,
    preloaded_corpus: tuple[Any, list[str], dict[str, Any]] | None = None,
    text_cache: dict[str, tuple[str | None, float | None]] | None = None,
) -> tuple[dict[tuple[str, str], tuple[float, float, float, float, float]], dict[tuple[str, str], tuple[float, float, float]]]:
    """Score 5-fold averaged FM-IsoRank-S2P (+ optional 5-fold FM-IsoRank-P2S-v2-FeatDrop) on ONE loaded 316M FM."""
    if not need_by_mol:
        return {}, {}
    _check_deadline(deadline_ts, f"s2p:start:{device_str}")
    os.environ["CASMI_TEACHER"] = str(teacher_ckpt)
    _ensure_fm_casmi_importable(fm_src_dir)
    from casmi import spectrum_likelihood as sl, tokens2 as t2
    from casmi.spectrum_queries import load_queries

    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
    amp_dt = _native_amp_dtype(dev, prefer_fp16=True, tag="s2p")
    if preloaded_corpus is not None:
        corpus, qids, vocab = preloaded_corpus
    else:
        vocab = json.loads(vocab_path.read_text())
        corpus, qids = load_queries(str(test_pq), vocab, strict=False)
    adduct_names = vocab["adducts"]
    qidx = {str(m): i for i, m in enumerate(qids)}

    # Build S2P rows (+ optional multi-acq P2S rows) using exact scheme-2 acquisition grammar
    rows_all: list[tuple[np.ndarray, int]] = []
    owners: list[tuple[str, str]] = []
    row_needs_w05: list[bool] = []
    p2s_rows: list[tuple[np.ndarray, int]] = []
    p2s_owners: list[tuple[str, str]] = []
    local_text_cache: dict[str, tuple[str | None, float | None]] = dict(text_cache) if text_cache is not None else {}

    for m, smi_set in sorted(need_by_mol.items()):
        qi = qidx.get(m)
        if qi is None:
            continue
        acqs_blocks = []
        meas_vals = []
        spec = corpus.spec
        for si in corpus.spectra_of(qi):
            lo_p, hi_p = corpus.peak_offsets[si : si + 2]
            ad = int(spec["adduct"][si])
            ad_nm = adduct_names[ad] if 0 <= ad < len(adduct_names) else None
            pmz_v = float(spec["precursor_mz"][si])
            blk = t2.acquisition(
                pmz_v, ad, int(spec["instrument"][si]),
                float(spec["ce"][si]), int(spec["mode"][si]), ad_nm,
                corpus.mz[lo_p:hi_p], corpus.intensity[lo_p:hi_p],
            )
            if blk is not None:
                acqs_blocks.append(blk)
                mm_v = sl.measured_mass(pmz_v, ad_nm)
                if mm_v is not None and np.isfinite(mm_v) and mm_v > 10.0:
                    meas_vals.append(float(mm_v))
                if len(acqs_blocks) >= max_acq:
                    break
        if not acqs_blocks:
            continue
        q_mass = float(np.median(meas_vals)) if meas_vals else float((masses_fallback or {}).get(m, 350.0))
        p2s_blks = acqs_blocks[:p2s_max_acq]
        w05_set_m = w05_allow_by_mol.get(m) if (compute_w05 and w05_allow_by_mol is not None) else None
        for smi in sorted(smi_set):
            if smi not in local_text_cache:
                mol = Chem.MolFromSmiles(smi)
                flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else ""
                txt = sl.structure_text(flat, "smiles:formula") if flat else None
                mass = sl.neutral_mass_of(txt) if txt else None
                if not txt or t2.structure_tokens(txt) is None or mass is None:
                    txt, mass = None, None
                local_text_cache[smi] = (txt, mass)
            txt, mass = local_text_cache[smi]
            if txt is None:
                continue
            want_w05 = bool(compute_w05 and (w05_allow_by_mol is None or (w05_set_m is not None and smi in w05_set_m)))
            for blk in acqs_blocks:
                made = t2.s2p_row(txt, blk, mass=mass)
                if made is not None and len(made[0]) <= 1024:
                    rows_all.append(made)
                    owners.append((m, smi))
                    row_needs_w05.append(want_w05)
            if p2s_lora_ckpts:
                made_p = t2.p2s_row(txt, p2s_blks, measured=q_mass)
                if made_p is None or len(made_p[0]) > 1024:
                    made_p = t2.p2s_row(txt, p2s_blks[:1], measured=q_mass)
                if made_p is not None and len(made_p[0]) <= 1024:
                    p2s_rows.append(made_p)
                    p2s_owners.append((m, smi))
    if not rows_all and not p2s_rows:
        return {}, {}

    state = torch.load(model_ckpt, map_location="cpu", weights_only=False)
    model = sl.build_model(**state["config"]).to(dev).eval()
    model.load_state_dict(state["model"])
    del state

    # Load all fold S2P LoRA state dicts into GPU RAM (5 * 3.4 MB = 17 MB VRAM!)
    l_objs = [torch.load(p, map_location="cpu", weights_only=False) for p in lora_ckpts]
    lcfg = l_objs[0]["config"]
    start_layer = int(lcfg["start_layer"])
    rel_layers = model.config.get("relation_layers")
    adapters = _inject_lora(
        model,
        start_layer=start_layer,
        r=lcfg["r"],
        alpha=lcfg["alpha"],
        targets=tuple(lcfg.get("targets", ("qkv", "proj", "out"))),
    )
    model.to(dev).eval()
    base_scale = float(lcfg["alpha"]) / float(lcfg["r"])

    param_map = dict(model.named_parameters())
    fold_gpu_sds = []
    for lobj in l_objs:
        pairs = []
        for k, v in lobj["lora_state"].items():
            assert k in param_map, f"Missing LoRA param {k}"
            pairs.append((param_map[k], v.float().to(dev)))
        fold_gpu_sds.append(pairs)

    p2s_fold_gpu_sds = []
    p2s_base_scale = base_scale
    if p2s_lora_ckpts:
        p_objs = [torch.load(p, map_location="cpu", weights_only=False) for p in p2s_lora_ckpts]
        pcfg = p_objs[0]["config"]
        assert int(pcfg["start_layer"]) == start_layer and int(pcfg["r"]) == int(lcfg["r"]), "P2S LoRA geometry mismatch vs S2P"
        p2s_base_scale = float(pcfg["alpha"]) / float(pcfg["r"])
        for pobj in p_objs:
            pairs = []
            for k, v in pobj["lora_state"].items():
                assert k in param_map, f"Missing P2S LoRA param {k}"
                pairs.append((param_map[k], v.float().to(dev)))
            p2s_fold_gpu_sds.append(pairs)

    class _StopAtMid(Exception):
        def __init__(self, cap_args):
            self.cap_args = cap_args

    capture_mid = [False]

    def _pre_hook(_mod, args):
        if capture_mid[0]:
            raise _StopAtMid(args)

    hook_h = model.blocks[start_layer].register_forward_pre_hook(_pre_hook)

    def _upper_seq_ll(h_mid, rotation, bias, see, tgt, mask, lora_on: bool, scale_val: float, sqrt_norm: bool = False) -> np.ndarray:
        return _masked_upper_seq_ll(
            model, adapters, start_layer, rel_layers,
            h_mid, rotation, bias, see, tgt, mask,
            lora_on, scale_val, dev, amp_dt, sqrt_norm=sqrt_norm,
        )

    order_w05 = sorted((i for i in range(len(rows_all)) if row_needs_w05[i]), key=lambda i: len(rows_all[i][0]))
    order_now05 = sorted((i for i in range(len(rows_all)) if not row_needs_w05[i]), key=lambda i: len(rows_all[i][0]))
    vals_ref = np.zeros(len(rows_all), dtype=np.float64)
    vals_lora = np.zeros(len(rows_all), dtype=np.float64)
    vals_w05 = np.zeros(len(rows_all), dtype=np.float64)
    n_f = float(len(fold_gpu_sds))

    p2s_vals_ref = np.zeros(len(p2s_rows), dtype=np.float64)
    p2s_vals_lora = np.zeros(len(p2s_rows), dtype=np.float64)

    def _run_s2p_bucket(bucket_order: list[int], run_w05: bool) -> None:
        if not bucket_order:
            return
        cur_toks = max(4096, int(tokens_per_pass))
        cur_bs = max(1, int(max_batch))
        lo, n_st = 0, 0
        while lo < len(bucket_order):
            _check_deadline(deadline_ts, f"s2p:phase1:{device_str}")
            hi = lo + 1
            while (
                hi < len(bucket_order)
                and (hi - lo) < cur_bs
                and (hi - lo + 1) * len(rows_all[bucket_order[hi]][0]) <= cur_toks
            ):
                hi += 1
            chunk = [rows_all[bucket_order[i]] for i in range(lo, hi)]
            b = len(chunk)
            max_len = max(len(r[0]) for r in chunk)
            padded = np.full((b, max_len), t2.PAD, dtype=np.int64)
            starts = np.empty(b, dtype=np.int64)
            lens = np.empty(b, dtype=np.int64)
            for j, (toks, st) in enumerate(chunk):
                padded[j, : len(toks)] = toks
                starts[j] = st
                lens[j] = len(toks)
            tokens = inp = tgt = mask = h_mid = cap_args = None
            try:
                tokens = torch.from_numpy(padded).to(dev)
                inp, tgt = tokens[:, :-1], (tokens[:, 1:] & sl.TOKEN_MASK)
                pos = torch.arange(max_len - 1, device=dev).unsqueeze(0)
                st_t = torch.from_numpy(starts - 1).to(dev).unsqueeze(1)
                en_t = torch.from_numpy(lens - 1).to(dev).unsqueeze(1)
                mask = (pos >= st_t) & (pos < en_t)

                _set_lora_enabled(adapters, False)
                capture_mid[0] = True
                try:
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=(dev.type == "cuda")):
                        _ = model(inp)
                except _StopAtMid as stop_ex:
                    cap_args = stop_ex.cap_args
                finally:
                    capture_mid[0] = False
                assert cap_args is not None, f"Failed to capture hidden state at block {start_layer}"
                h_mid, rotation, bias, see = cap_args

                r_ref = _upper_seq_ll(h_mid, rotation, bias, see, tgt, mask, False, base_scale, sqrt_norm=False)
                r_l1 = np.zeros(b, dtype=np.float64)
                r_l05 = np.zeros(b, dtype=np.float64)

                for pairs in fold_gpu_sds:
                    for p_dst, t_src in pairs:
                        p_dst.data.copy_(t_src)
                    r_l1 += _upper_seq_ll(h_mid, rotation, bias, see, tgt, mask, True, base_scale, sqrt_norm=False) / n_f
                    if run_w05:
                        r_l05 += _upper_seq_ll(h_mid, rotation, bias, see, tgt, mask, True, base_scale * 0.50, sqrt_norm=False) / n_f
                if not run_w05:
                    r_l05 = 0.5 * (r_ref + r_l1)

                for j, idx_o in enumerate(range(lo, hi)):
                    oi = bucket_order[idx_o]
                    vals_ref[oi] = float(r_ref[j])
                    vals_lora[oi] = float(r_l1[j])
                    vals_w05[oi] = float(r_l05[j])
            except BaseException as exc:
                tokens = inp = tgt = mask = h_mid = cap_args = None
                if dev.type == "cuda" and _is_cuda_oom(exc) and b > 1:
                    torch.cuda.empty_cache()
                    if cur_toks > 12288:
                        cur_toks = 12288
                        cur_bs = min(cur_bs, 24)
                    else:
                        cur_toks = max(4096, cur_toks // 2)
                        cur_bs = max(1, min(cur_bs // 2, b // 2))
                    print(f"[v11-S2P OOM retry {device_str}] tokens_per_pass->{cur_toks} max_batch->{cur_bs}", flush=True)
                    continue
                raise
            finally:
                del tokens, inp, tgt, mask, h_mid, cap_args
            n_st += 1
            if n_st % 64 == 0 and dev.type == "cuda":
                torch.cuda.empty_cache()
            lo = hi

    try:
        # Phase 1: 5-fold S2P (partitioned into exact-w05 bucket + fast NoW05 tail bucket!)
        _run_s2p_bucket(order_w05, run_w05=True)
        _run_s2p_bucket(order_now05, run_w05=False)

        # Phase 2: Optional 5-fold P2S-v2-FeatDrop on the EXACT SAME loaded 316M FM!
        if p2s_rows and p2s_fold_gpu_sds:
            p_ord = sorted(range(len(p2s_rows)), key=lambda i: len(p2s_rows[i][0]))
            n_pf = float(len(p2s_fold_gpu_sds))
            cur_p2s_toks = max(4096, int(p2s_tokens_per_pass))
            cur_p2s_bs = max(1, int(p2s_max_batch))
            lo, n_st = 0, 0
            while lo < len(p_ord):
                _check_deadline(deadline_ts, f"p2s:phase2:{device_str}")
                hi = lo + 1
                while (
                    hi < len(p_ord)
                    and (hi - lo) < cur_p2s_bs
                    and (hi - lo + 1) * len(p2s_rows[p_ord[hi]][0]) <= cur_p2s_toks
                ):
                    hi += 1
                chunk = [p2s_rows[p_ord[i]] for i in range(lo, hi)]
                b = len(chunk)
                max_len = max(len(r[0]) for r in chunk)
                padded = np.full((b, max_len), t2.PAD, dtype=np.int64)
                starts = np.empty(b, dtype=np.int64)
                lens = np.empty(b, dtype=np.int64)
                for j, (toks, st) in enumerate(chunk):
                    padded[j, : len(toks)] = toks
                    starts[j] = st
                    lens[j] = len(toks)
                tokens = inp = tgt = mask = h_mid = cap_args = None
                try:
                    tokens = torch.from_numpy(padded).to(dev)
                    inp, tgt = tokens[:, :-1], (tokens[:, 1:] & sl.TOKEN_MASK)
                    pos = torch.arange(max_len - 1, device=dev).unsqueeze(0)
                    st_t = torch.from_numpy(starts - 1).to(dev).unsqueeze(1)
                    en_t = torch.from_numpy(lens - 1).to(dev).unsqueeze(1)
                    mask = (pos >= st_t) & (pos < en_t)

                    _set_lora_enabled(adapters, False)
                    capture_mid[0] = True
                    try:
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=(dev.type == "cuda")):
                            _ = model(inp)
                    except _StopAtMid as stop_ex:
                        cap_args = stop_ex.cap_args
                    finally:
                        capture_mid[0] = False
                    assert cap_args is not None
                    h_mid, rotation, bias, see = cap_args

                    pr_ref = _upper_seq_ll(h_mid, rotation, bias, see, tgt, mask, False, p2s_base_scale, sqrt_norm=True)
                    pr_l1 = np.zeros(b, dtype=np.float64)
                    for pairs in p2s_fold_gpu_sds:
                        for p_dst, t_src in pairs:
                            p_dst.data.copy_(t_src)
                        pr_l1 += _upper_seq_ll(h_mid, rotation, bias, see, tgt, mask, True, p2s_base_scale, sqrt_norm=True) / n_pf

                    for j, idx_o in enumerate(range(lo, hi)):
                        oi = p_ord[idx_o]
                        p2s_vals_ref[oi] = float(pr_ref[j])
                        p2s_vals_lora[oi] = float(pr_l1[j])
                except BaseException as exc:
                    tokens = inp = tgt = mask = h_mid = cap_args = None
                    if dev.type == "cuda" and _is_cuda_oom(exc) and b > 1:
                        torch.cuda.empty_cache()
                        if cur_p2s_toks > 8192:
                            cur_p2s_toks = 8192
                            cur_p2s_bs = min(cur_p2s_bs, 16)
                        else:
                            cur_p2s_toks = max(4096, cur_p2s_toks // 2)
                            cur_p2s_bs = max(1, min(cur_p2s_bs // 2, b // 2))
                        print(f"[v11-P2S OOM retry {device_str}] tokens_per_pass->{cur_p2s_toks} max_batch->{cur_p2s_bs}", flush=True)
                        continue
                    raise
                finally:
                    del tokens, inp, tgt, mask, h_mid, cap_args
                n_st += 1
                if n_st % 64 == 0 and dev.type == "cuda":
                    torch.cuda.empty_cache()
                lo = hi
    finally:
        hook_h.remove()

    sc_ref: dict[tuple[str, str], float] = {}
    sc_lora_sum: dict[tuple[str, str], float] = {}
    sc_w05_sum: dict[tuple[str, str], float] = {}
    for ow, vr, vl, vw in zip(owners, vals_ref, vals_lora, vals_w05):
        sc_ref[ow] = sc_ref.get(ow, 0.0) + float(vr)
        sc_lora_sum[ow] = sc_lora_sum.get(ow, 0.0) + float(vl)
        sc_w05_sum[ow] = sc_w05_sum.get(ow, 0.0) + float(vw)

    s2p_out = {
        k: (sc_ref[k], sc_lora_sum[k], sc_lora_sum[k] - sc_ref[k], sc_w05_sum[k], sc_w05_sum[k] - sc_ref[k])
        for k in sc_ref
    }
    p2s_out = {
        ow: (float(vr), float(vl), float(vl - vr))
        for ow, vr, vl in zip(p2s_owners, p2s_vals_ref, p2s_vals_lora)
    }

    del model, fold_gpu_sds, p2s_fold_gpu_sds
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return s2p_out, p2s_out


STAGEB_RAW_COLS = (
    "fcf_phys_ll", "fcf_raw_ll",
    "mist_bce", "mist_stan",
    "frnet_score",
    "sphr_wcos", "sphr_total", "sphr_ent",
    "fsub_list", "fsub_sym", "fsub_match",
    "sgpt_total", "sgpt_dual",
    "spgine_blend",
)
M4K_RAW_COLS = (
    "m4k_cfp_bce", "m4k_cfp_cos",
    "m4k_pkfp_bce", "m4k_pkfp_cos",
    "m4k_ens_bce", "m4k_ens_cos",
)
_CLEAN_7_FAMILIES = (
    "formula_cf_411k",
    "mist_timstof",
    "frnet_clean",
    "specpred_hr_411k",
    "fragsubstruct_crossenc_411k",
    "specgpt_storyteller_411k",
    "specpred_gine_411k",
)
# Verified strictly-pairwise Stage-B families with 100% raw-value & schema parity in Cell-1 `his_pool.parquet`
STAGEB_REUSABLE_FAMILY_COLS: dict[str, tuple[str, ...]] = {
    "mist_timstof": ("mist_bce", "mist_stan"),
    "specpred_hr_411k": ("sphr_wcos", "sphr_total", "sphr_ent"),
    "specgpt_storyteller_411k": ("sgpt_total", "sgpt_dual"),
    "specpred_gine_411k": ("spgine_blend",),
}
# Families explicitly deferred from `his_pool.parquet` reuse (ALWAYS run on full union for zero-loss parity):
#   - formula_cf_411k: Cell-1 uses PPM-calibrated qp.nm_cal + -20.0 nonfinite fill vs Cell-3 median(nmass) + -1e9 (~1-2s GPU).
#   - frnet_clean: score_frnet_clean_grouped (frnet_clean.py:1414-1418) z-scores each fold per-molecule across candidates!
#   - fragsubstruct_crossenc_411k: listwise cross-candidate attention across all molecule candidates.
STAGEB_DEFERRED_FAMILIES: dict[str, str] = {
    "formula_cf_411k": "Cell-1 uses PPM-calibrated qp.nm_cal & -20.0 sentinel vs Cell-3 median nm_by_mid (~1-2s GPU)",
    "frnet_clean": "frnet_clean.py:1414-1418 z-scores each fold per-molecule across candidate list (not raw pairwise)",
    "fragsubstruct_crossenc_411k": "listwise cross-candidate attention across all molecule candidates",
}
_STAGEB_FAMILY_TELEMETRY_TOKEN: dict[str, str] = {
    "mist_timstof": "MIST-timsTOF",
    "frnet_clean": "FRNetClean",
    "specpred_hr_411k": "SpecPred-HR-411k",
    "fragsubstruct_crossenc_411k": "FragSubstruct-CrossEnc-411k",
    "specgpt_storyteller_411k": "SpecGPT-Storyteller-411k",
    "specpred_gine_411k": "SpecPred-GINE-411k",
}
_DROPPED_FP_FAMILIES = (
    "fpnet_v7_411k",
    "fpnet_v8_multispec",
    "dreams_v4_411k",
    "speccand_v2",
)
_SINGLE_FULL_ATTRS = (
    "glacier_v1_pos", "glacier_v1_neg", "glacier_411k_pos", "glacier_411k_neg",
    "iceberg_v1_pos", "iceberg_v1_neg", "iceberg_v2_pos", "iceberg_v2_neg",
    "iceberg_411k_gen_pos", "iceberg_411k_gen_neg", "iceberg_411k_inten_pos", "iceberg_411k_inten_neg",
    "iceberg_atlas_dir", "denovo_v4_ckpt",
)


def extract_his_pool_stageb_cache(
    pdf: pd.DataFrame,
    target_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract verified strictly-pairwise Stage-B raw scores from Cell-1 `his_pool.parquet` for exact (molecule_id, smiles) matches.

    Any missing column or sentinel-filled (0.0) unscored entry is left as NaN so `_stageb_worker_impl`
    automatically falls back to live scoring for that row/family with zero silent mismatch.
    """
    all_reuse_cols = [c for cols in STAGEB_REUSABLE_FAMILY_COLS.values() for c in cols]
    if pdf is None or len(pdf) == 0 or target_df is None or len(target_df) == 0:
        empty = pd.DataFrame({"molecule_id": [], "smiles": [], **{c: [] for c in all_reuse_cols}})
        return empty, {"n_target_rows": int(len(target_df) if target_df is not None else 0), "families": {}, "deferred": dict(STAGEB_DEFERRED_FAMILIES)}

    tgt = target_df[["molecule_id", "smiles"]].drop_duplicates().copy()
    tgt["molecule_id"] = tgt["molecule_id"].astype(str)
    tgt["smiles"] = tgt["smiles"].astype(str)
    tgt_keys = set(zip(tgt["molecule_id"].tolist(), tgt["smiles"].tolist()))

    pdf_cols = set(pdf.columns)
    present_cols = [c for c in all_reuse_cols if c in pdf_cols]
    if "molecule_id" not in pdf_cols or "smiles" not in pdf_cols or not present_cols:
        empty = pd.DataFrame({"molecule_id": [], "smiles": [], **{c: [] for c in all_reuse_cols}})
        return empty, {"n_target_rows": len(tgt), "families": {}, "deferred": dict(STAGEB_DEFERRED_FAMILIES)}

    keep_cols = ["molecule_id", "smiles"] + present_cols
    sort_col = "final_score" if "final_score" in pdf_cols else ("score" if "score" in pdf_cols else None)
    if sort_col is not None and sort_col not in keep_cols:
        keep_cols.append(sort_col)
    p_sub = pdf[keep_cols].copy()
    p_sub["molecule_id"] = p_sub["molecule_id"].astype(str)
    p_sub["smiles"] = p_sub["smiles"].astype(str)
    keep_mask = [((m, s) in tgt_keys) for m, s in zip(p_sub["molecule_id"].tolist(), p_sub["smiles"].tolist())]
    p_sub = p_sub.loc[keep_mask].copy()
    if len(p_sub) == 0:
        empty = pd.DataFrame({"molecule_id": [], "smiles": [], **{c: [] for c in all_reuse_cols}})
        return empty, {"n_target_rows": len(tgt), "families": {}, "deferred": dict(STAGEB_DEFERRED_FAMILIES)}

    if sort_col is not None:
        p_sub["_ord"] = pd.to_numeric(p_sub[sort_col], errors="coerce").fillna(-1e9)
        p_sub = p_sub.sort_values("_ord", ascending=False, kind="mergesort")
    p_sub = p_sub.drop_duplicates(subset=["molecule_id", "smiles"], keep="first").reset_index(drop=True)

    n = len(p_sub)
    out_d: dict[str, Any] = {
        "molecule_id": p_sub["molecule_id"].to_numpy(),
        "smiles": p_sub["smiles"].to_numpy(),
    }
    for c in all_reuse_cols:
        out_d[c] = np.full(n, np.nan, dtype=np.float32)

    fam_stats: dict[str, dict[str, Any]] = {}
    for fam, fcols in STAGEB_REUSABLE_FAMILY_COLS.items():
        missing = [c for c in fcols if c not in pdf_cols]
        if missing:
            fam_stats[fam] = {"reused": False, "reason": f"missing_cols:{missing}", "hits": 0, "total": len(tgt)}
            continue
        arrs = {c: pd.to_numeric(p_sub[c], errors="coerce").to_numpy(dtype=np.float64) for c in fcols}
        # Strict non-sentinel validity mask matching Ver30GPUPluginRunner (0.0 = NaN/unscored fill!)
        if fam == "mist_timstof":
            # MIST BCE is strictly < 0 whenever scored (mean of log(clip(p, 1e-5, 1-1e-5)))
            valid = np.isfinite(arrs["mist_bce"]) & (arrs["mist_bce"] < -1e-9) & np.isfinite(arrs["mist_stan"])
        elif fam == "specpred_hr_411k":
            valid = (
                np.isfinite(arrs["sphr_wcos"])
                & np.isfinite(arrs["sphr_total"])
                & np.isfinite(arrs["sphr_ent"])
                & ((arrs["sphr_total"] > 1e-9) | (arrs["sphr_wcos"] > 1e-9) | (arrs["sphr_ent"] > 1e-9))
            )
        elif fam == "specgpt_storyteller_411k":
            # SpecGPT log-likelihoods are strictly < 0 whenever scored
            valid = (
                np.isfinite(arrs["sgpt_total"])
                & (arrs["sgpt_total"] < -1e-9)
                & np.isfinite(arrs["sgpt_dual"])
                & (arrs["sgpt_dual"] < -1e-9)
            )
        elif fam == "specpred_gine_411k":
            valid = np.isfinite(arrs["spgine_blend"]) & (arrs["spgine_blend"] > 1e-9)
        else:
            valid = np.ones(n, dtype=bool)
            for c in fcols:
                valid &= np.isfinite(arrs[c])

        n_hit = int(valid.sum())
        for c in fcols:
            out_d[c][valid] = arrs[c][valid].astype(np.float32)
        fam_stats[fam] = {"reused": n_hit > 0, "hits": n_hit, "total": len(tgt)}

    cache_df = pd.DataFrame(out_d)
    any_hit = np.zeros(n, dtype=bool)
    for c in all_reuse_cols:
        any_hit |= np.isfinite(cache_df[c].to_numpy(dtype=np.float64))
    cache_df = cache_df.loc[any_hit].reset_index(drop=True)
    return cache_df, {
        "n_target_rows": len(tgt),
        "n_cache_rows": len(cache_df),
        "families": fam_stats,
        "deferred": dict(STAGEB_DEFERRED_FAMILIES),
    }


def _stageb_worker_impl(
    sub_df: pd.DataFrame,
    test_pq: Path,
    *,
    require_5f: bool = True,
    deadline_ts: float | None = None,
    cached_df: pd.DataFrame | None = None,
    only_families: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Run all 7 clean-room 5-fold Stage-A/B neural families over union (molecule_id, smiles) rows.

    Reuses verified strictly-pairwise DB scores from `cached_df` (`his_pool.parquet`) for
    {mist_timstof, specpred_hr_411k, specgpt_storyteller_411k, specpred_gine_411k} while keeping
    full-union scoring for {formula_cf_411k, frnet_clean, fragsubstruct_crossenc_411k}.
    """
    _check_deadline(deadline_ts, "stageb:start")
    os.environ["CASMI_FSUB_SGPT_MAX_CANDS"] = "208"
    import ver30_clean_infer as vi
    import ver30_gpu_plugins as vgp
    from casmi_v2.formula_cf import score_candidate_formulas

    sub = sub_df[["molecule_id", "smiles"]].drop_duplicates().reset_index(drop=True)
    sub["molecule_id"] = sub["molecule_id"].astype(str)
    sub["smiles"] = sub["smiles"].astype(str)
    if len(sub) == 0:
        cols = {"molecule_id": [], "smiles": []}
        for c in STAGEB_RAW_COLS:
            cols[c] = []
        return pd.DataFrame(cols)

    all_smis = sorted(sub["smiles"].unique().tolist())
    fm_by_smi: dict[str, str] = {}
    em_by_smi: dict[str, float] = {}
    for s in all_smis:
        ml = Chem.MolFromSmiles(s) if s else None
        if ml is not None:
            fm_by_smi[s] = rdMolDescriptors.CalcMolFormula(ml)
            em_by_smi[s] = float(Descriptors.ExactMolWt(ml))
        else:
            fm_by_smi[s] = ""
            em_by_smi[s] = 0.0

    _, _, _, model_specs = vi.load_test_spectra(test_pq)
    mids_set = set(sub["molecule_id"].tolist())
    model_specs = {m: sp for m, sp in model_specs.items() if m in mids_set}
    nm_by_mid = {
        m: float(np.median([sp["nmass"] for sp in sps])) if sps else 350.0
        for m, sps in model_specs.items()
    }

    assets_ds = _find_input("russcore", "casmi-clean-d9-7of11-assets-v1")
    unp_dir = Path("/tmp/clean7_assets")
    if assets_ds is not None or unp_dir.is_dir():
        model_roots: list[Path] = []
        for base_r in (unp_dir, assets_ds):
            if base_r is None or not base_r.is_dir():
                continue
            model_roots.append(base_r)
            for sub_nm in (
                "models", "models_rerank", "specpred_gine_411k_v1", "formula_cf_411k",
                "fragsubstruct_crossenc_411k", "specgpt_storyteller_411k", "specpred_hr_411k",
            ):
                sd = base_r / sub_nm
                if sd.is_dir():
                    model_roots.append(sd)
                    if (sd / sub_nm).is_dir():
                        model_roots.append(sd / sub_nm)
        model_roots = [r for r in dict.fromkeys(model_roots) if "dreams-v4" not in str(r).lower()]
        am = vgp.discover_ver30_clean_models(
            model_roots,
            glacier_repo_dir=None,
            iceberg_repo_dir=None,
            frigid_src_dir=None,
            ice_py_site=None,
        )
    else:
        paths = vi.resolve_ver30_paths()
        model_roots = [r for r in paths.get("model_roots", []) if "dreams-v4" not in str(r).lower()]
        am = vgp.discover_ver30_clean_models(
            model_roots,
            glacier_repo_dir=paths["glacier_repo"],
            iceberg_repo_dir=paths["iceberg_repo"],
            frigid_src_dir=paths["frigid_src"],
            ice_py_site=paths["ice_py_site"],
        )
    for fam in _DROPPED_FP_FAMILIES:
        if hasattr(am, fam):
            setattr(am, fam, [])
    for attr in _SINGLE_FULL_ATTRS:
        if hasattr(am, attr):
            setattr(am, attr, None)
    for dattr in ("iceberg_411k_pos", "iceberg_411k_neg", "extra_plugins"):
        if hasattr(am, dattr):
            setattr(am, dattr, {})
    only_set = set(only_families) if only_families is not None else set(_CLEAN_7_FAMILIES)
    for fam in _CLEAN_7_FAMILIES:
        if fam not in only_set:
            continue
        ck = list(getattr(am, fam, []) or [])
        min_f = 5 if require_5f else 1
        assert len(ck) >= min_f, f"Clean Stage-A/B family {fam} missing folds: got {len(ck)} < {min_f}"

    dev_s = "cuda" if torch.cuda.is_available() else "cpu"
    # Pad runner deadline by +1250s past our explicit deadline_ts so Ver30GPUPluginRunner's internal
    # 1200s skip-to-zero guard never silently zeroes a family while we are still before deadline_ts!
    # Our own _check_deadline() enforces the exact deadline_ts before every family.
    runner_dl = (float(deadline_ts) + 1250.0) if deadline_ts is not None else (time.time() + 14400.0)
    runner = vgp.Ver30GPUPluginRunner(
        am,
        device=dev_s,
        mock_gpu=(dev_s != "cuda"),
        hard_deadline_ts=runner_dl,
    )

    fcf_phys = np.full(len(sub), np.nan, dtype=np.float32)
    fcf_raw = np.full(len(sub), np.nan, dtype=np.float32)
    if "formula_cf_411k" in only_set:
        _check_deadline(deadline_ts, "stageb:formula_cf")
        mids_u = sorted(mids_set)
        sa = runner.run_stage_a_encoders(mids_u, model_specs)
        cf_map = sa.get("formula_cf_lp") or {}
        for m, g in sub.groupby("molecule_id", sort=False):
            lp = cf_map.get(str(m))
            if lp is not None and len(lp) == 351:
                ix = g.index.to_numpy()
                fms = [fm_by_smi.get(s, "") for s in g["smiles"].tolist()]
                res_cf = score_candidate_formulas(lp, fms, nm_by_mid[str(m)])
                fcf_phys[ix] = np.asarray(res_cf["physics_ll"], dtype=np.float32)
                fcf_raw[ix] = np.asarray(res_cf["raw_ll"], dtype=np.float32)

    sb_fams_all = (
        "mist_timstof",
        "frnet_clean",
        "specpred_hr_411k",
        "fragsubstruct_crossenc_411k",
        "specgpt_storyteller_411k",
        "specpred_gine_411k",
    )
    req_sb_fams = tuple(f for f in sb_fams_all if f in only_set)
    saved_ckpts = {fam: list(getattr(am, fam, []) or []) for fam in sb_fams_all}
    n_sub = len(sub)
    sb_out: dict[str, np.ndarray] = {
        c: np.zeros(n_sub, dtype=np.float32)
        for c in STAGEB_RAW_COLS
        if c not in ("fcf_phys_ll", "fcf_raw_ll")
    }

    def _run_subset_fams(sub_part: pd.DataFrame, fam_names: Sequence[str], stage_tag: str) -> dict[str, np.ndarray]:
        _check_deadline(deadline_ts, f"stageb:{stage_tag}")
        if len(sub_part) == 0 or not fam_names:
            return {}
        for fam in sb_fams_all:
            setattr(am, fam, saved_ckpts[fam] if fam in fam_names else [])
        n_active_before = len(runner.telemetry["active_models"])
        try:
            res = runner.run_stage_b_pair_rerankers(sub_part, model_specs, {}, fm_by_smi, em_by_smi, nm_by_mid)
        finally:
            for fam in sb_fams_all:
                setattr(am, fam, saved_ckpts[fam])
        errs = {k: v for k, v in runner.telemetry.items() if k.endswith("_error")}
        assert not errs, f"Stage-B symmetric errors ({stage_tag}): {errs}"
        if not runner.mock_gpu:
            new_active = runner.telemetry["active_models"][n_active_before:]
            for fam in fam_names:
                tok = _STAGEB_FAMILY_TELEMETRY_TOKEN[fam]
                assert any(tok in a for a in new_active), (
                    f"Stage-B family {fam} silently skipped in {stage_tag} (active={new_active}, rem_s={runner._remaining_sec():.0f})"
                )
        return res

    # If no cache supplied (or explicit family subset), run requested Stage-B families in a single pass
    if cached_df is None or len(cached_df) == 0 or only_families is not None:
        if req_sb_fams:
            sb_full = _run_subset_fams(sub, req_sb_fams, "+".join(req_sb_fams) if only_families is not None else "all_full")
            for c in sb_out:
                if c in sb_full:
                    sb_out[c] = np.asarray(sb_full[c], dtype=np.float32)
    else:
        # 1. Always run full-union families (listwise FragSubstruct + per-mol-z-scored FRNetClean)
        sb_union = _run_subset_fams(sub, ("frnet_clean", "fragsubstruct_crossenc_411k"), "full_union")
        for c in ("frnet_score", "fsub_list", "fsub_sym", "fsub_match"):
            sb_out[c] = np.asarray(sb_union[c], dtype=np.float32)

        # 2. Index cached rows by exact (molecule_id, smiles)
        cdf = cached_df.copy()
        cdf["molecule_id"] = cdf["molecule_id"].astype(str)
        cdf["smiles"] = cdf["smiles"].astype(str)
        c_key_to_row = {
            (m, s): idx
            for idx, (m, s) in enumerate(zip(cdf["molecule_id"].tolist(), cdf["smiles"].tolist()))
        }
        sub_keys = list(zip(sub["molecule_id"].tolist(), sub["smiles"].tolist()))
        sub_to_cidx = np.array([c_key_to_row.get(k, -1) for k in sub_keys], dtype=np.int64)
        has_c = sub_to_cidx >= 0

        # Precompute full-union POS flag & first-12 distinct formulas per molecule for exact MIST parity
        pos_mids = {m for m, sps in model_specs.items() if any(int(sp["mode"]) > 0 for sp in sps)}
        mist_top12_ok = np.zeros(n_sub, dtype=bool)
        for m, g in sub.groupby("molecule_id", sort=False):
            if str(m) not in pos_mids:
                continue
            seen_f: set[str] = set()
            for ri, s in zip(g.index.tolist(), g["smiles"].tolist()):
                fm = fm_by_smi.get(s, "")
                if fm:
                    if fm not in seen_f and len(seen_f) < 12:
                        seen_f.add(fm)
                    if fm in seen_f:
                        mist_top12_ok[ri] = True

        miss_masks: dict[str, np.ndarray] = {}
        for fam, fcols in STAGEB_REUSABLE_FAMILY_COLS.items():
            if not all(c in cdf.columns for c in fcols):
                miss_masks[fam] = np.ones(n_sub, dtype=bool)
                continue
            c_arrs = {c: pd.to_numeric(cdf[c], errors="coerce").to_numpy(dtype=np.float32) for c in fcols}
            hit_mask = np.zeros(n_sub, dtype=bool)
            if has_c.any():
                c_pos = sub_to_cidx[has_c]
                ok_c = np.ones(len(c_pos), dtype=bool)
                for c in fcols:
                    vals_c = c_arrs[c][c_pos]
                    ok_c &= np.isfinite(vals_c)
                    # Round-10 Astra P1-3: reject unscored 0.0 sentinels as cache hits so valid retries are not suppressed
                    if c in ("mist_bce", "sgpt_total", "sgpt_dual"):
                        ok_c &= (vals_c < -1e-9)
                sub_pos = np.flatnonzero(has_c)
                hit_pos = sub_pos[ok_c]
                hit_mask[hit_pos] = True
                c_hit = c_pos[ok_c]
                for c in fcols:
                    sb_out[c][hit_pos] = c_arrs[c][c_hit]
            miss = ~hit_mask
            if fam == "mist_timstof":
                # Only POS rows within full-union top-12 distinct formulas can ever receive non-zero MIST scores
                miss = miss & mist_top12_ok
            miss_masks[fam] = miss

        # 3. Group pairwise families sharing identical missing-row masks to minimize runner overhead
        groups_by_mask: dict[bytes, tuple[np.ndarray, list[str]]] = {}
        for fam in ("mist_timstof", "specpred_hr_411k", "specgpt_storyteller_411k", "specpred_gine_411k"):
            mm = miss_masks[fam]
            if not mm.any():
                continue
            mb = mm.tobytes()
            if mb not in groups_by_mask:
                groups_by_mask[mb] = (mm, [])
            groups_by_mask[mb][1].append(fam)

        for mm, fam_grp in groups_by_mask.values():
            miss_idx = np.flatnonzero(mm)
            sub_miss = sub.iloc[miss_idx].reset_index(drop=True)
            sb_part = _run_subset_fams(sub_miss, fam_grp, "+".join(fam_grp))
            for fam in fam_grp:
                for c in STAGEB_REUSABLE_FAMILY_COLS[fam]:
                    sb_out[c][miss_idx] = np.asarray(sb_part[c], dtype=np.float32)

    out = pd.DataFrame({
        "molecule_id": sub["molecule_id"].to_numpy(),
        "smiles": sub["smiles"].to_numpy(),
        "fcf_phys_ll": fcf_phys,
        "fcf_raw_ll": fcf_raw,
        **sb_out,
    })
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _score_stageb_symm_5fold(
    sub_df: pd.DataFrame,
    test_pq: Path,
    extra_sys_paths: list[str],
    *,
    require_5f: bool = True,
    deadline_ts: float | None = None,
    cached_df: pd.DataFrame | None = None,
    only_families: Sequence[str] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Score symmetric 7-family Stage-A/B across 2 GPUs in isolated subprocesses with LPT load balance & deadline_ts."""
    if len(sub_df) == 0:
        return {}
    _check_deadline(deadline_ts, "stageb:dispatch")
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    mids_u = sorted(sub_df["molecule_id"].astype(str).unique().tolist())
    if n_gpus >= 2 and len(mids_u) >= 20:
        tmp_root = Path("/tmp/v11_stageb_work")
        tmp_root.mkdir(parents=True, exist_ok=True)
        # Weight each molecule by uncached rows (heavy pairwise models) + 0.35 * total rows (listwise/FRNet)
        tot_cnt = sub_df.groupby(sub_df["molecule_id"].astype(str)).size().to_dict()
        cached_cnt: dict[str, int] = {}
        if cached_df is not None and len(cached_df) > 0:
            cached_cnt = cached_df.groupby(cached_df["molecule_id"].astype(str)).size().to_dict()
        lpt_items = [
            (m, max(1.0, float(tot_cnt.get(m, 1) - cached_cnt.get(m, 0)) + 0.35 * float(tot_cnt.get(m, 1))))
            for m in mids_u
        ]
        b0, b1 = _lpt_balance_2way(lpt_items)
        m0, m1 = set(b0), set(b1)
        p_in0, p_out0 = tmp_root / "in_g0.parquet", tmp_root / "out_g0.parquet"
        p_in1, p_out1 = tmp_root / "in_g1.parquet", tmp_root / "out_g1.parquet"
        p_c0, p_c1 = tmp_root / "cache_g0.parquet", tmp_root / "cache_g1.parquet"
        sub_mids_s = sub_df["molecule_id"].astype(str)
        sub_df[sub_mids_s.isin(m0)].to_parquet(p_in0, index=False)
        sub_df[sub_mids_s.isin(m1)].to_parquet(p_in1, index=False)
        has_cache = cached_df is not None and len(cached_df) > 0
        if has_cache:
            c_mids_s = cached_df["molecule_id"].astype(str)
            cached_df[c_mids_s.isin(m0)].to_parquet(p_c0, index=False)
            cached_df[c_mids_s.isin(m1)].to_parquet(p_c1, index=False)
        procs: list[tuple[int, subprocess.Popen]] = []
        for gi, (pin, pout, pcache) in enumerate(((p_in0, p_out0, p_c0), (p_in1, p_out1, p_c1))):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gi)
            pp_cur = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = ":".join(extra_sys_paths + ([pp_cur] if pp_cur else []))
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--stageb-worker", "--in-pq", str(pin), "--test-pq", str(test_pq), "--out-pq", str(pout),
            ]
            if not require_5f:
                cmd.append("--allow-1f")
            if has_cache:
                cmd.extend(["--cache-pq", str(pcache)])
            if only_families is not None:
                cmd.extend(["--only-families", ",".join(str(x) for x in only_families)])
            if deadline_ts is not None:
                cmd.extend(["--deadline-ts", f"{float(deadline_ts):.3f}"])
            procs.append((gi, subprocess.Popen(cmd, env=env)))
        try:
            for gi, pr in procs:
                if deadline_ts is not None:
                    rem = deadline_ts - time.time()
                    if rem <= 0.0:
                        raise TimeoutError(f"v11 Cell-3 hit internal safety deadline waiting on Stage-B GPU-{gi}")
                    try:
                        rc = pr.wait(timeout=rem)
                    except subprocess.TimeoutExpired as exc:
                        raise TimeoutError(f"v11 Cell-3 hit internal safety deadline inside Stage-B GPU-{gi}") from exc
                else:
                    rc = pr.wait()
                if rc == 124:
                    raise TimeoutError(f"v11 Cell-3 Stage-B GPU-{gi} worker hit internal safety deadline")
                assert rc == 0, f"Stage-B GPU-{gi} worker failed with exit code {rc}"
        except BaseException:
            for _, pr in procs:
                if pr.poll() is None:
                    try:
                        pr.terminate()
                        pr.wait(timeout=10)
                    except Exception:
                        try:
                            pr.kill()
                        except Exception:
                            pass
            raise
        res_df = pd.concat([pd.read_parquet(p_out0), pd.read_parquet(p_out1)], ignore_index=True)
    else:
        res_df = _stageb_worker_impl(
            sub_df, test_pq,
            require_5f=require_5f, deadline_ts=deadline_ts,
            cached_df=cached_df, only_families=only_families,
        )

    vals = res_df[list(STAGEB_RAW_COLS)].to_numpy(dtype=np.float64)
    return {
        (str(m), str(s)): row
        for m, s, row in zip(res_df["molecule_id"], res_df["smiles"], vals)
    }


def _score_m4k_symm_5fold(
    cfp_dir: Path,
    pkfp_dir: Path,
    test_pq: Path,
    sub_df: pd.DataFrame,
    *,
    device_str: str = "cuda",
    smi_to_fp: dict[str, np.ndarray] | None = None,
    preloaded_model_specs: dict[str, list[dict[str, Any]]] | None = None,
    deadline_ts: float | None = None,
    out_prob_maps: dict[str, Any] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Score 5-fold CleanFP-4096 v3 + CleanPeakFP-v2 symmetrically over union (molecule_id, smiles) rows.

    Reuses precomputed `smi_to_fp[:, :4096]` (verified bit-exact vs GetMorganGenerator(radius=2, fpSize=4096))
    and runs CleanFP-4096 + CleanPeakFP-v2 concurrently across 2 GPUs when available.
    """
    if len(sub_df) == 0:
        return {}
    _check_deadline(deadline_ts, "m4k:start")
    import clean_fp4096_infer as cfi
    import clean_peakfp_infer as cpi
    import ver30_clean_infer as vi

    sub = sub_df[["molecule_id", "smiles"]].drop_duplicates().reset_index(drop=True)
    sub["molecule_id"] = sub["molecule_id"].astype(str)
    sub["smiles"] = sub["smiles"].astype(str)
    mids_u = sorted(sub["molecule_id"].unique().tolist())
    mids_set = set(mids_u)
    if preloaded_model_specs is not None:
        model_specs = {m: sp for m, sp in preloaded_model_specs.items() if m in mids_set}
    else:
        _, _, _, all_ms = vi.load_test_spectra(test_pq)
        model_specs = {m: sp for m, sp in all_ms.items() if m in mids_set}
    nm_by_mid = {m: float(np.median([sp["nmass"] for sp in sps])) if sps else 350.0 for m, sps in model_specs.items()}

    cfp_ckpts = sorted(cfp_dir.glob("clean_fp4096_fold[0-4]_fp16.pt"))
    pkfp_ckpts = sorted(pkfp_dir.glob("clean_peakfp_fold[0-4]_best_fp16.pt"))
    assert len(cfp_ckpts) == 5 and len(pkfp_ckpts) == 5, f"Missing 5f M4K ckpts: cfp={len(cfp_ckpts)} pkfp={len(pkfp_ckpts)}"

    n_gpus = torch.cuda.device_count() if (device_str.startswith("cuda") and torch.cuda.is_available()) else 0
    if n_gpus >= 2:
        # Both upstream helpers check `device == "cuda"`, so bind each worker thread via torch.cuda.device(gi)
        def _run_cfp():
            with torch.cuda.device(0):
                return cfi.predict_clean_fp4096_batch(cfp_ckpts, model_specs, nm_by_mid, mids_u, device="cuda")

        def _run_pkfp():
            with torch.cuda.device(1):
                return cpi.predict_clean_peakfp_batch(pkfp_ckpts, model_specs, nm_by_mid, mids_u, device="cuda", logit_temp=1.30)

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_cfp = ex.submit(_run_cfp)
            f_pkfp = ex.submit(_run_pkfp)
            cfp_map = f_cfp.result()
            pkfp_map = f_pkfp.result()
    else:
        dev_arg = "cuda" if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        cfp_map = cfi.predict_clean_fp4096_batch(cfp_ckpts, model_specs, nm_by_mid, mids_u, device=dev_arg)
        pkfp_map = cpi.predict_clean_peakfp_batch(pkfp_ckpts, model_specs, nm_by_mid, mids_u, device=dev_arg, logit_temp=1.30)
    ens_map = cpi.blend_cfp_and_peakfp_probs(cfp_map, pkfp_map, w_pkfp=0.60)
    if out_prob_maps is not None:
        out_prob_maps["cfp"] = cfp_map
        out_prob_maps["pkfp"] = pkfp_map
        out_prob_maps["ens"] = ens_map

    mg = None
    ob_cache: dict[str, np.ndarray | None] = {}
    for s in sorted(sub["smiles"].unique().tolist()):
        if smi_to_fp is not None and s in smi_to_fp:
            ob_cache[s] = np.flatnonzero(smi_to_fp[s][:4096] > 0.5).astype(np.int64)
        else:
            if mg is None:
                mg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
            ml = Chem.MolFromSmiles(s) if s else None
            ob_cache[s] = np.fromiter(mg.GetFingerprint(ml).GetOnBits(), dtype=np.int64) if ml is not None else None

    def _sc(prob: np.ndarray, obs: list[np.ndarray | None]) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(prob, dtype=np.float64)
        _, lw, base, p_norm = cfi.prep_fp4096_weights(p)
        bce = np.full(len(obs), np.nan, dtype=np.float64)
        cos = np.full(len(obs), np.nan, dtype=np.float64)
        for i, ix in enumerate(obs):
            if ix is not None and ix.size > 0:
                bce[i] = float(base + lw[ix].sum())
                cos[i] = float(p[ix].sum() / (max(p_norm, 1e-8) * np.sqrt(float(ix.size))))
        return bce, cos

    out_map: dict[tuple[str, str], np.ndarray] = {}
    for m, g in sub.groupby("molecule_id", sort=False):
        smis = g["smiles"].tolist()
        obs = [ob_cache.get(s) for s in smis]
        cb, cc = _sc(cfp_map[m], obs) if m in cfp_map else (np.full(len(smis), np.nan), np.full(len(smis), np.nan))
        pb, pc = _sc(pkfp_map[m], obs) if m in pkfp_map else (np.full(len(smis), np.nan), np.full(len(smis), np.nan))
        eb, ec = _sc(ens_map[m], obs) if m in ens_map else (np.full(len(smis), np.nan), np.full(len(smis), np.nan))
        for i, s in enumerate(smis):
            out_map[(str(m), s)] = np.array([cb[i], cc[i], pb[i], pc[i], eb[i], ec[i]], dtype=np.float64)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_map


def _score_pb6311_2gpu(
    pb_inf: Any,
    raw_specs: dict[str, list[dict[str, Any]]],
    unlocked: list[str],
    vc_mod: Any,
    *,
    pkpb_dir: Path | None,
    fpnet_pb2_dir: Path | None,
    dreams_dir: Path | None,
    tag: str = "best",
    batch_size: int = 64,
    deadline_ts: float | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Run Pure-Bayes 6311 encoders sharded across 2 GPUs with LPT molecule load balancing when available."""
    _check_deadline(deadline_ts, "pb6311:start")
    if not unlocked:
        return {}, {}
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2 and len(unlocked) >= 2:
        b0, b1 = _lpt_balance_2way([(m, float(max(1, len(raw_specs.get(m) or ())))) for m in unlocked])

        def _worker(m_part: list[str], dev_s: str):
            _check_deadline(deadline_ts, f"pb6311:{dev_s}")
            pf, _, info = pb_inf.predict_pb6311_families_batch(
                raw_specs, m_part, vc_mod, torch.device(dev_s),
                pkpb_dir=pkpb_dir, fpnet_pb2_dir=fpnet_pb2_dir, dreams_dir=dreams_dir,
                tag=tag, batch_size=batch_size,
            )
            return pf, info

        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_worker, b0, "cuda:0")
            f1 = ex.submit(_worker, b1, "cuda:1")
            pf0, info0 = f0.result()
            pf1, info1 = f1.result()
        merged: dict[str, dict[str, np.ndarray]] = {}
        for fam in set(pf0.keys()) | set(pf1.keys()):
            d: dict[str, np.ndarray] = {}
            d.update(pf0.get(fam) or {})
            d.update(pf1.get(fam) or {})
            merged[fam] = d
        return merged, {"gpu0": info0, "gpu1": info1}
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    per_fam, _, info = pb_inf.predict_pb6311_families_batch(
        raw_specs, unlocked, vc_mod, dev,
        pkpb_dir=pkpb_dir, fpnet_pb2_dir=fpnet_pb2_dir, dreams_dir=dreams_dir,
        tag=tag, batch_size=batch_size,
    )
    return per_fam, info


def _score_fiora_2gpu(
    fiora_inf: Any,
    fv_mod: Any,
    fiora_use: Path,
    raw_specs: dict[str, list[dict[str, Any]]],
    unions: dict[str, dict[str, list[str]]],
    unlocked: list[str],
    *,
    max_specs: int = 12,
    deadline_ts: float | None = None,
) -> dict[tuple[str, str], float]:
    """Score 5-fold FIORA-v2 across 2 GPUs with LPT balancing (each thread owns its GPU models & cleavage cache)."""
    _check_deadline(deadline_ts, "fiora:start")
    if not unlocked:
        return {}

    def _run_shard(m_list: list[str], dev_s: str) -> dict[tuple[str, str], float]:
        dev_i = torch.device(dev_s if torch.cuda.is_available() else "cpu")
        fiora_models, fiora_folds = fiora_inf.load_fiora_v2_models(fiora_use, dev_i, tag="best")
        assert len(fiora_models) == 5, f"Expected 5 FIORA-v2 ckpts on {dev_s}, got {len(fiora_models)} ({fiora_folds})"
        cleav_cache: dict[str, Any] = {}
        out_m: dict[tuple[str, str], float] = {}
        try:
            for m in m_list:
                _check_deadline(deadline_ts, f"fiora:{dev_s}")
                smis_m = sorted({s for lst in unions[m].values() for s in lst})
                if not smis_m or not raw_specs[m]:
                    continue
                res_f = fv_mod.score_fiora_v2_candidates(
                    fiora_models, raw_specs[m], smis_m, dev_i, cleav_cache=cleav_cache, max_specs=max_specs,
                )
                bl = res_f["blend"]
                for s, v in zip(smis_m, bl):
                    if np.isfinite(v):
                        out_m[(m, s)] = float(v)
        finally:
            del fiora_models
            if dev_i.type == "cuda":
                torch.cuda.empty_cache()
        return out_m

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2 and len(unlocked) >= 2:
        items = [
            (
                m,
                float(max(1, len({s for lst in unions[m].values() for s in lst})))
                * float(min(max_specs, max(1, len(raw_specs.get(m) or ())))),
            )
            for m in unlocked
        ]
        b0, b1 = _lpt_balance_2way(items)
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_run_shard, b0, "cuda:0")
            f1 = ex.submit(_run_shard, b1, "cuda:1")
            out: dict[tuple[str, str], float] = {}
            out.update(f0.result())
            out.update(f1.result())
        return out
    return _run_shard(unlocked, "cuda:0")


def _score_dir_ensemble_2gpu(
    score_fn: Any,
    dreams_use: Path,
    dir_use: Path,
    raw_specs: dict[str, list[dict[str, Any]]],
    rep_by_m: dict[str, list[tuple[str, str]]],
    smi_to_fp: dict[str, np.ndarray],
    vc_mod: Any,
    *,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    deadline_ts: float | None = None,
    stage_name: str = "dir2",
) -> dict[tuple[str, str], float]:
    """Shard 5-fold DreaMS-IsoRank-v2/v3 across 2 GPUs with LPT molecule balancing when available."""
    _check_deadline(deadline_ts, f"{stage_name}:start")
    if not rep_by_m:
        return {}
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2 and len(rep_by_m) >= 2:
        items = [
            (m, float(max(1, len(reps))) * float(min(6, max(1, len(raw_specs.get(m) or ())))))
            for m, reps in rep_by_m.items()
            if reps
        ]
        b0, b1 = _lpt_balance_2way(items)
        r0 = {m: rep_by_m[m] for m in b0}
        r1 = {m: rep_by_m[m] for m in b1}
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(score_fn, dreams_use, dir_use, raw_specs, r0, smi_to_fp, vc_mod, torch.device("cuda:0"), folds=folds)
            f1 = ex.submit(score_fn, dreams_use, dir_use, raw_specs, r1, smi_to_fp, vc_mod, torch.device("cuda:1"), folds=folds)
            out: dict[tuple[str, str], float] = {}
            out.update(f0.result())
            out.update(f1.result())
        return out
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return score_fn(dreams_use, dir_use, raw_specs, rep_by_m, smi_to_fp, vc_mod, dev, folds=folds)


def _resolve_dir4_fold_ckpt(dir4_dir: Path, fk: int, dir4_tag: str = "last_ema") -> Path:
    """Resolve DreaMS-IsoRank-v4-NP fold checkpoint cleanly with tag fallback."""
    tried = []
    for tag in dict.fromkeys((dir4_tag, "last_ema", "best_ema", "best", "last")):
        p = Path(dir4_dir) / f"dreams_isorank_v4_np_fold{fk}_{tag}_fp16.pt"
        tried.append(p.name)
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing DreaMS-IsoRank-v4-NP fold {fk} ckpt in {dir4_dir} (tried {tried})")


@torch.no_grad()
def score_dreams_isorank_v2_v4_shared_ensemble(
    dreams_dir: Path,
    dir2_dir: Path | None,
    dir4_dir: Path | None,
    raw_specs: Mapping[str, Sequence[Mapping[str, Any]]],
    rep_by_m: Mapping[str, Sequence[tuple[str, str]]],
    smi_to_fp: Mapping[str, np.ndarray],
    vc_mod: Any,
    device: torch.device,
    *,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    dir4_tag: str = "last_ema",
    max_adducts: int = 6,
    deadline_ts: float | None = None,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Shared-backbone 5-fold DreaMS-IsoRank-v2 (d=320) + v4-NP (d=384) scorer (0.0s extra DreaMS backbone compute!).

    Extracts frozen CleanDreaMS-v1 peak/global tokens ONCE per fold and feeds both DreaMSIsoRankV2Head heads,
    reusing precomputed molecular graphs and FP6311 vectors with bit-exact parity vs train_dreams_isorank_v4_np.py.
    """
    from collections import defaultdict as _dd
    import clean_dreams_isorank_v2_infer as dir2_inf
    import clean_pb6311_infer as pb_inf

    mids_u = sorted(m for m, reps in rep_by_m.items() if reps)
    if not mids_u or (dir2_dir is None and dir4_dir is None):
        return {}, {}

    # 1. Build per-molecule adduct-merged DreaMS spectrum inputs once
    spec_inputs: dict[str, list[dict[str, Any]]] = {}
    for m in mids_u:
        by_ad: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, float]]] = _dd(list)
        for sp in raw_specs.get(m) or []:
            by_ad[(int(sp["adduct_id"]), int(sp["mode"]))].append((sp["mz"], sp["it"], float(sp["prec_mz"])))
        items = sorted(by_ad.items(), key=lambda kv: -len(kv[1]))[:max_adducts]
        spec_inputs[m] = [
            pb_inf.featurize_dreams_adduct_spectra(sps, aid, md, vc_mod, max_peaks=100)
            for (aid, md), sps in items
        ]

    # 2. Precompute molecular graphs once across all unique rep SMILES (MAX_ATOMS=96, MAX_CUTS=48)
    uniq_smis = sorted({bs for reps in rep_by_m.values() for _, bs in reps})
    g_cache = {s: dir2_inf.featurize_mol_graph_cuts(s) for s in uniq_smis}

    amp_dtype = _native_amp_dtype(device, prefer_fp16=False, tag="dir2_dir4")
    use_amp = device.type == "cuda"

    acc2_sum: dict[tuple[str, str], float] = {}
    acc2_cnt: dict[tuple[str, str], int] = {}
    acc4_sum: dict[tuple[str, str], float] = {}
    acc4_cnt: dict[tuple[str, str], int] = {}

    def _run_head_on_cached_tokens(
        head: nn.Module,
        cached_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]],
        acc_s: dict[tuple[str, str], float],
        acc_c: dict[tuple[str, str], int],
    ) -> None:
        sf_by_m: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for pr_c, gr_c, sp_c, own_c in cached_chunks:
            pr_d = pr_c.to(device, non_blocking=True)
            gr_d = gr_c.to(device, non_blocking=True)
            sp_d = sp_c.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pt, gs, pv, sr = head.encode_specs(pr_d, gr_d, sp_d)
            for j, m_o in enumerate(own_c):
                sf_by_m.setdefault(m_o, []).append((pt[j : j + 1], gs[j : j + 1], pv[j : j + 1], sr[j : j + 1]))

        for m in mids_u:
            sfs = sf_by_m.get(m) or []
            if not sfs:
                continue
            smis_m = [bs for _, bs in rep_by_m[m]]
            v_smis, v_gs, v_fps = [], [], []
            for s in smis_m:
                gr_m = g_cache.get(s)
                fpv = smi_to_fp.get(s)
                if gr_m is not None and fpv is not None:
                    v_smis.append(s)
                    v_gs.append(gr_m)
                    v_fps.append(fpv)
            if not v_gs:
                continue
            gb = dir2_inf.batch_graphs(v_gs)
            fp_t = torch.from_numpy(np.stack(v_fps, axis=0)).to(
                device, dtype=(amp_dtype if use_amp else torch.float32),
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mt, mv, gm, gfp, cm, cmk = head.encode_mols(gb, fp_t, device)
                K_m = len(v_gs)
                sc_acc = torch.zeros(K_m, dtype=torch.float32, device=device)
                for pt, gs, pv, sr in sfs:
                    sc_acc += head.score_pairs(
                        pt.expand(K_m, -1, -1), gs.expand(K_m, -1), pv.expand(K_m, -1), sr.expand(K_m, -1, -1),
                        mt, mv, gm, gfp, cm, cmk,
                    )
                sc_np = (sc_acc / float(len(sfs))).cpu().numpy()
            for s, v in zip(v_smis, sc_np):
                if np.isfinite(v):
                    acc_s[(m, s)] = acc_s.get((m, s), 0.0) + float(v)
                    acc_c[(m, s)] = acc_c.get((m, s), 0) + 1
        del sf_by_m

    flat_fe: list[dict[str, Any]] = []
    owners: list[str] = []
    for m in mids_u:
        for fe in spec_inputs.get(m, []):
            flat_fe.append(fe)
            owners.append(m)

    for fk in folds:
        _check_deadline(deadline_ts, f"dir2_dir4:fold{fk}")
        dr_mods, _, _ = pb_inf.load_dreams_v1_models(dreams_dir, device, tag="best", fold_only=fk)
        assert len(dr_mods) == 1, f"Missing CleanDreaMS-v1 fold {fk} in {dreams_dir}"
        dreams_net = dr_mods[0]

        # Extract frozen CleanDreaMS-v1 tokens ONCE per fold (shared across v2 + v4-NP!)
        cached_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]] = []
        for lo in range(0, len(flat_fe), 64):
            ch = flat_fe[lo : lo + 64]
            sp = torch.from_numpy(np.stack([x["spec"] for x in ch], axis=0)).to(device)
            nm = torch.tensor([float(x["nmass"]) for x in ch], dtype=torch.float32, device=device)
            aid = torch.tensor([int(x["adduct_id"]) for x in ch], dtype=torch.long, device=device)
            mid = torch.tensor([int(x["mode_id"]) for x in ch], dtype=torch.long, device=device)
            ce = torch.from_numpy(np.stack([x["ce_feats"] for x in ch], axis=0)).to(device)
            nmg = torch.tensor([float(x["n_merged"]) for x in ch], dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pr, gr = dir2_inf._extract_dreams_tokens(dreams_net, sp, nm, aid, mid, ce, nmg)
            cached_chunks.append((pr.detach().cpu(), gr.detach().cpu(), sp.detach().cpu(), owners[lo : lo + 64]))
        del dreams_net
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if dir2_dir is not None:
            ck2_p = Path(dir2_dir) / f"dreams_isorank_v2_fold{fk}_best_fp16.pt"
            assert ck2_p.is_file(), f"Missing DreaMS-IsoRank-v2 fold {fk} ckpt: {ck2_p}"
            ck2 = torch.load(ck2_p, map_location="cpu", weights_only=False)
            h2 = dir2_inf.DreaMSIsoRankV2Head(
                d_model=int(ck2.get("d_model", 320)), n_gine=int(ck2.get("n_gine", 5)),
            ).to(device)
            h2.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck2["state_dict"].items()}, strict=True)
            h2.eval()
            _run_head_on_cached_tokens(h2, cached_chunks, acc2_sum, acc2_cnt)
            del h2, ck2
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if dir4_dir is not None:
            ck4_p = _resolve_dir4_fold_ckpt(Path(dir4_dir), fk, dir4_tag=dir4_tag)
            ck4 = torch.load(ck4_p, map_location="cpu", weights_only=False)
            h4 = dir2_inf.DreaMSIsoRankV2Head(
                d_model=int(ck4.get("d_model", 384)), n_gine=int(ck4.get("n_gine", 5)),
            ).to(device)
            h4.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck4["state_dict"].items()}, strict=True)
            h4.eval()
            _run_head_on_cached_tokens(h4, cached_chunks, acc4_sum, acc4_cnt)
            del h4, ck4
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del cached_chunks

    out2 = {k: acc2_sum[k] / float(acc2_cnt[k]) for k in acc2_sum}
    out4 = {k: acc4_sum[k] / float(acc4_cnt[k]) for k in acc4_sum}
    return out2, out4


def _score_dir2_dir4_shared_2gpu(
    dreams_use: Path,
    dir2_use: Path | None,
    dir4_use: Path | None,
    raw_specs: Mapping[str, Sequence[Mapping[str, Any]]],
    rep_by_m: Mapping[str, Sequence[tuple[str, str]]],
    smi_to_fp: Mapping[str, np.ndarray],
    vc_mod: Any,
    *,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    dir4_tag: str = "last_ema",
    deadline_ts: float | None = None,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Shard shared-backbone DreaMS-IsoRank-v2 + v4-NP across 2 GPUs with LPT balancing."""
    _check_deadline(deadline_ts, "dir2_dir4:start")
    if not rep_by_m or (dir2_use is None and dir4_use is None):
        return {}, {}
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2 and len(rep_by_m) >= 2:
        items = [
            (m, float(max(1, len(reps))) * float(min(6, max(1, len(raw_specs.get(m) or ())))))
            for m, reps in rep_by_m.items()
            if reps
        ]
        b0, b1 = _lpt_balance_2way(items)
        r0 = {m: rep_by_m[m] for m in b0}
        r1 = {m: rep_by_m[m] for m in b1}
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(
                score_dreams_isorank_v2_v4_shared_ensemble,
                dreams_use, dir2_use, dir4_use, raw_specs, r0, smi_to_fp, vc_mod, torch.device("cuda:0"),
                folds=folds, dir4_tag=dir4_tag, deadline_ts=deadline_ts,
            )
            f1 = ex.submit(
                score_dreams_isorank_v2_v4_shared_ensemble,
                dreams_use, dir2_use, dir4_use, raw_specs, r1, smi_to_fp, vc_mod, torch.device("cuda:1"),
                folds=folds, dir4_tag=dir4_tag, deadline_ts=deadline_ts,
            )
            d2_0, d4_0 = f0.result()
            d2_1, d4_1 = f1.result()
            out2 = {**d2_0, **d2_1}
            out4 = {**d4_0, **d4_1}
        return out2, out4
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return score_dreams_isorank_v2_v4_shared_ensemble(
        dreams_use, dir2_use, dir4_use, raw_specs, rep_by_m, smi_to_fp, vc_mod, dev,
        folds=folds, dir4_tag=dir4_tag, deadline_ts=deadline_ts,
    )


def _run_scheme1_shared_oom_safe(
    sl_mod: Any,
    model: nn.Module,
    rows: list[tuple[np.ndarray, int]],
    shared: list[int],
    dev_s: str,
    *,
    tokens_per_pass: int = 32768,
) -> np.ndarray:
    """Call `sl.row_logprob_shared` with automatic OOM fallback to smaller tokens_per_pass."""
    cur_tpp = int(tokens_per_pass)
    while True:
        try:
            return sl_mod.row_logprob_shared(model, rows, shared, device=dev_s, tokens_per_pass=cur_tpp)
        except BaseException as exc:
            if "cuda" in str(dev_s) and _is_cuda_oom(exc) and cur_tpp > 4096:
                torch.cuda.empty_cache()
                cur_tpp = max(4096, cur_tpp // 2)
                print(f"[v11-Scheme1 OOM retry {dev_s}] shrinking tokens_per_pass->{cur_tpp}", flush=True)
                continue
            raise


@torch.no_grad()
def _score_scheme1_single_gpu(
    ckpt_path: Path,
    vocab_path: Path,
    test_pq: Path,
    smis_by_mol: dict[str, list[str]],
    fm_src_dir: Path,
    *,
    device_str: str = "cuda:0",
    deadline_ts: float | None = None,
    preloaded_corpus: tuple[Any, list[str], dict[str, Any]] | None = None,
    preloaded_ckpt: tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor]] | None = None,
    text_cache: dict[str, tuple[str | None, float | None]] | None = None,
    peaks_cache: dict[tuple[int, int], Any] | None = None,
    mol_batch_size: int = 32,
) -> dict[tuple[str, str], tuple[float, float, int, int]]:
    """Exact bit-parity Scheme-1 bidirectional union scoring (P2S encode3 + S2P encode2) with multi-mol batching."""
    if not smis_by_mol:
        return {}
    _check_deadline(deadline_ts, f"scheme1:start:{ckpt_path.name}:{device_str}")
    _ensure_fm_casmi_importable(fm_src_dir)
    from casmi import spectrum_likelihood as sl
    from casmi.spectrum_queries import load_queries

    dev_s = device_str if torch.cuda.is_available() else "cpu"
    if preloaded_ckpt is not None:
        cfg, c_args, sd = preloaded_ckpt
    else:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = st["config"]
        c_args = st.get("args") or {}
        sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in st["model"].items()}
        del st

    model = sl.build_model(**cfg).to(dev_s).eval()
    model.load_state_dict(sd)
    if preloaded_ckpt is None:
        del sd

    form = str(c_args.get("structure", "smiles:formula"))
    max_peaks = int(c_args.get("max_peaks", sl.MAX_PEAKS))
    floor = float(c_args.get("floor", sl.FLOOR))
    fine = bool(cfg.get("fine", False))
    notes = bool(cfg.get("notes", False))
    context = int(cfg.get("context", 1664))

    if preloaded_corpus is not None:
        corpus, ids, vocab = preloaded_corpus
    else:
        vocab = json.loads(vocab_path.read_text())
        corpus, ids = load_queries(str(test_pq), vocab, strict=False)
    id_to_idx = {str(m): i for i, m in enumerate(ids)}
    local_peaks: dict[tuple[int, int], Any] = dict(peaks_cache) if peaks_cache is not None else {}
    local_text: dict[str, tuple[str | None, float | None]] = dict(text_cache) if text_cache is not None else {}

    def _get_peaks(s_i: int, side: int, mz, it):
        key = (s_i, side)
        if key not in local_peaks:
            local_peaks[key] = sl.peak_tokens(
                mz, it, max_peaks=max_peaks, floor=floor, fine=fine,
                notes=sl.isotope_notes(mz, it)[side] if notes else None,
            )
        return local_peaks[key]

    # Prepare active molecules once, then batch `mol_batch_size` molecules per `row_logprob_shared` pass!
    mol_jobs: list[tuple[str, list[str], list[int], list[tuple[int, str, float | None]]]] = []
    for m, smis in sorted(smis_by_mol.items()):
        qi = id_to_idx.get(m)
        if qi is None or not smis:
            continue
        spectra = list(corpus.spectra_of(qi))
        if not spectra:
            continue
        texts: list[tuple[int, str, float | None]] = []
        for k, smi in enumerate(smis):
            if smi not in local_text:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    local_text[smi] = (None, None)
                else:
                    csmi = Chem.MolToSmiles(mol, isomericSmiles=False)
                    txt = sl.structure_text(csmi, form)
                    mass = sl.neutral_mass_of(txt) if txt else None
                    local_text[smi] = (txt, mass)
            txt, mass = local_text[smi]
            if txt:
                texts.append((k, txt, mass))
        if texts:
            mol_jobs.append((m, smis, spectra, texts))

    out: dict[tuple[str, str], tuple[float, float, int, int]] = {}
    mb = max(1, int(mol_batch_size))
    try:
        for b0 in range(0, len(mol_jobs), mb):
            _check_deadline(deadline_ts, f"scheme1:{ckpt_path.name}:{device_str}:batch{b0}")
            batch_jobs = mol_jobs[b0 : b0 + mb]
            b_n = len(batch_jobs)
            t_accs = [np.zeros(len(j[1]), dtype=np.float64) for j in batch_jobs]
            tolds = [np.zeros(len(j[1]), dtype=np.int32) for j in batch_jobs]
            f_accs = [np.zeros(len(j[1]), dtype=np.float64) for j in batch_jobs]
            seens = [np.zeros(len(j[1]), dtype=np.int32) for j in batch_jobs]

            p2s_rows: list[tuple[np.ndarray, int]] = []
            p2s_owner: list[tuple[int, int]] = []
            s2p_rows: list[tuple[np.ndarray, int]] = []
            s2p_owner: list[tuple[int, int]] = []

            for bi, (_, _, spectra, texts) in enumerate(batch_jobs):
                for k, txt, mass in texts:
                    for s_i in spectra:
                        lo, hi = corpus.peak_offsets[s_i], corpus.peak_offsets[s_i + 1]
                        prec = float(corpus.spec["precursor_mz"][s_i])
                        add = int(corpus.spec["adduct"][s_i])
                        inst = int(corpus.spec["instrument"][s_i])
                        ce = float(corpus.spec["ce"][s_i])
                        mz, it = corpus.mz[lo:hi], corpus.intensity[lo:hi]
                        made_p = sl.encode3(
                            txt, sl.measured_mass(prec, vocab["adducts"][add]), prec, add,
                            inst, ce, mz, it,
                            max_peaks=max_peaks, floor=floor, fine=fine, notes=notes,
                            peaks=_get_peaks(s_i, 0, mz, it),
                        )
                        if made_p is not None and len(made_p[0]) <= context:
                            p2s_rows.append(made_p)
                            p2s_owner.append((bi, k))
                        if mass is not None:
                            made_s = sl.encode2(
                                txt, mass, prec, add, inst, ce, mz, it,
                                max_peaks=max_peaks, floor=floor, fine=fine, notes=notes,
                                peaks=_get_peaks(s_i, 1, mz, it),
                            )
                            if made_s is not None and len(made_s[0]) <= context:
                                s2p_rows.append(made_s)
                                s2p_owner.append((bi, k))

            if p2s_rows:
                p2s_lp = _run_scheme1_shared_oom_safe(
                    sl, model, p2s_rows, [r[1] for r in p2s_rows], dev_s, tokens_per_pass=32768,
                )
                for (bi, k), lp_v in zip(p2s_owner, p2s_lp):
                    t_accs[bi][k] += float(lp_v)
                    tolds[bi][k] += 1

            if s2p_rows:
                s2p_lp = _run_scheme1_shared_oom_safe(
                    sl, model, s2p_rows, [r[1] - (sl.PREFIX2 - 3) for r in s2p_rows], dev_s, tokens_per_pass=32768,
                )
                for (bi, k), lp_v in zip(s2p_owner, s2p_lp):
                    f_accs[bi][k] += float(lp_v)
                    seens[bi][k] += 1

            for bi in range(b_n):
                m, smis, _, _ = batch_jobs[bi]
                total = np.where(tolds[bi] > 0, t_accs[bi], np.nan)
                forward = np.where(seens[bi] > 0, f_accs[bi], np.nan)
                for smi, t_v, f_v, tl, sn in zip(smis, total, forward, tolds[bi], seens[bi]):
                    out[(m, smi)] = (
                        float(t_v) if np.isfinite(t_v) else np.nan,
                        float(f_v) if np.isfinite(f_v) else np.nan,
                        int(tl), int(sn),
                    )
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def _score_scheme1_models_2gpu(
    spec_list: list[tuple[str, Path]],
    vocab_path: Path,
    test_pq: Path,
    rep_by_m: dict[str, list[tuple[str, str]]],
    fm_src_dir: Path,
    *,
    deadline_ts: float | None = None,
    preloaded_corpus: tuple[Any, list[str], dict[str, Any]] | None = None,
    mol_batch_size: int = 32,
    out_acc: dict[str, dict[tuple[str, str], tuple[float, float, int, int]]] | None = None,
) -> dict[str, dict[tuple[str, str], tuple[float, float, int, int]]]:
    """Persistent 2-GPU batched Scheme-1 scorer with single `load_queries`, shared RDKit/peak caches, and LPT sharding."""
    out_all = out_acc if out_acc is not None else {}
    if not spec_list or not rep_by_m:
        return out_all

    _ensure_fm_casmi_importable(fm_src_dir)
    from casmi import spectrum_likelihood as sl
    from casmi.spectrum_queries import load_queries

    if preloaded_corpus is not None:
        corpus, ids, vocab = preloaded_corpus
    else:
        vocab = json.loads(vocab_path.read_text())
        corpus, ids = load_queries(str(test_pq), vocab, strict=False)
    shared_corpus = (corpus, ids, vocab)
    id_to_idx = {str(m): i for i, m in enumerate(ids)}

    smis_by_mol = {m: list(dict.fromkeys(bs for _, bs in reps)) for m, reps in rep_by_m.items() if reps}
    all_uniq_smis = sorted({s for slist in smis_by_mol.values() for s in slist})
    all_active_spectra: set[int] = set()
    for m in smis_by_mol:
        qi = id_to_idx.get(m)
        if qi is not None:
            all_active_spectra.update(int(s_i) for s_i in corpus.spectra_of(qi))
    sorted_spectra = sorted(all_active_spectra)

    # Pre-split molecules once via LPT weighted by n_smis * n_spectra
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_2gpu = (n_gpus >= 2 and len(smis_by_mol) >= 2)
    m0: dict[str, list[str]] = {}
    m1: dict[str, list[str]] = {}
    if use_2gpu:
        lpt_items = [
            (m, float(len(slist)) * float(max(1, len(list(corpus.spectra_of(id_to_idx[m]))) if m in id_to_idx else 1)))
            for m, slist in smis_by_mol.items()
        ]
        b0, b1 = _lpt_balance_2way(lpt_items)
        m0 = {m: smis_by_mol[m] for m in b0}
        m1 = {m: smis_by_mol[m] for m in b1}

    text_cache_by_form: dict[str, dict[str, tuple[str | None, float | None]]] = {}
    peaks_cache_by_sig: dict[tuple[int, float, bool, bool], dict[tuple[int, int], Any]] = {}

    def _get_text_cache(form: str) -> dict[str, tuple[str | None, float | None]]:
        if form not in text_cache_by_form:
            tc: dict[str, tuple[str | None, float | None]] = {}
            for smi in all_uniq_smis:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    tc[smi] = (None, None)
                else:
                    csmi = Chem.MolToSmiles(mol, isomericSmiles=False)
                    txt = sl.structure_text(csmi, form)
                    mass = sl.neutral_mass_of(txt) if txt else None
                    tc[smi] = (txt, mass)
            text_cache_by_form[form] = tc
        return text_cache_by_form[form]

    def _get_peaks_cache(max_peaks: int, floor: float, fine: bool, notes: bool) -> dict[tuple[int, int], Any]:
        sig = (max_peaks, floor, fine, notes)
        if sig not in peaks_cache_by_sig:
            pc: dict[tuple[int, int], Any] = {}
            for s_i in sorted_spectra:
                lo, hi = corpus.peak_offsets[s_i], corpus.peak_offsets[s_i + 1]
                mz, it = corpus.mz[lo:hi], corpus.intensity[lo:hi]
                nt_pair = sl.isotope_notes(mz, it) if notes else (None, None)
                for side in (0, 1):
                    pc[(s_i, side)] = sl.peak_tokens(
                        mz, it, max_peaks=max_peaks, floor=floor, fine=fine, notes=nt_pair[side],
                    )
            peaks_cache_by_sig[sig] = pc
        return peaks_cache_by_sig[sig]

    # Single persistent ThreadPoolExecutor reused across all Scheme-1 models!
    ex = ThreadPoolExecutor(max_workers=2) if use_2gpu else None
    try:
        for pref, ckpt_p in spec_list:
            _check_deadline(deadline_ts, f"scheme1:before:{pref}")
            st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            cfg = st["config"]
            c_args = st.get("args") or {}
            sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in st["model"].items()}
            del st
            form = str(c_args.get("structure", "smiles:formula"))
            max_peaks = int(c_args.get("max_peaks", sl.MAX_PEAKS))
            floor = float(c_args.get("floor", sl.FLOOR))
            fine = bool(cfg.get("fine", False))
            notes = bool(cfg.get("notes", False))

            tc = _get_text_cache(form)
            pc = _get_peaks_cache(max_peaks, floor, fine, notes)
            pre_ck = (cfg, c_args, sd)

            try:
                if ex is not None:
                    f0 = ex.submit(
                        _score_scheme1_single_gpu, ckpt_p, vocab_path, test_pq, m0, fm_src_dir,
                        device_str="cuda:0", deadline_ts=deadline_ts,
                        preloaded_corpus=shared_corpus, preloaded_ckpt=pre_ck,
                        text_cache=tc, peaks_cache=pc, mol_batch_size=mol_batch_size,
                    )
                    f1 = ex.submit(
                        _score_scheme1_single_gpu, ckpt_p, vocab_path, test_pq, m1, fm_src_dir,
                        device_str="cuda:1", deadline_ts=deadline_ts,
                        preloaded_corpus=shared_corpus, preloaded_ckpt=pre_ck,
                        text_cache=tc, peaks_cache=pc, mol_batch_size=mol_batch_size,
                    )
                    res_p: dict[tuple[str, str], tuple[float, float, int, int]] = {}
                    res_p.update(f0.result())
                    res_p.update(f1.result())
                    out_all[pref] = res_p
                else:
                    out_all[pref] = _score_scheme1_single_gpu(
                        ckpt_p, vocab_path, test_pq, smis_by_mol, fm_src_dir,
                        device_str="cuda:0", deadline_ts=deadline_ts,
                        preloaded_corpus=shared_corpus, preloaded_ckpt=pre_ck,
                        text_cache=tc, peaks_cache=pc, mol_batch_size=mol_batch_size,
                    )
            finally:
                del sd, pre_ck
    finally:
        if ex is not None:
            ex.shutdown(wait=True)
    return out_all


V11_META_DEFAULTS: dict[str, Any] = {
    "version": "v11",
    "gate_shift": None,
    "s2p_w05_top_k": None,
    "s2p_w05_tail_mode": "mask_zero",
    "use_keep1_npx": False,
    "npx_alpha": 0.10,
    "npx_clip_val": 4.0,
    "npx_standardize_r2_25": False,
    "npx_sign": 1.0,
    "npx_artifact_relpath": "npx_ensemble",
    "use_keep1_ertl_np": False,
    "ertl_np_alpha": 0.10,
    "ertl_np_clip_val": 4.0,
    "use_keep1_extlib_r2_hedge": False,
    "extlib_r2_cos_min": 0.75,
    "extlib_r2_cos_max": 0.90,
    "extlib_r2_min_peaks": 5,
    "extlib_r2_same_adduct_only": True,
    "extlib_r2_min_ent": 0.65,
    "extlib_r2_min_margin": 0.0,
    "extlib_r2_use_eff_cos": False,
    "extlib_r2_dedup_multi_v13": True,
    "extlib_r2_nm_ppm": 12.0,
    "extlib_r2_tol_da": 0.015,
    "extlib_r2_tol_ppm": 20.0,
    "extlib_r2_soft_min_cos": 0.65,
    "extlib_r2_soft_min_peaks": 4,
    "extlib_r2_max_hits_per_mol": 10,
    "extlib_v4_relpath": "",
    "use_dreams_isorank_v4": False,
    "dir4_tag": "last_ema",
    "use_zerodilute_optb": False,
    "optb_preset": "B6_2m_K8_TruthfulFlag",
    "optb_routing": "R0",
    "optb_head_c3_mode": "retrained",
    "optb_reth3_subdir": "optb_reth3",
    "optb_beams": 64,
    "optb_group": 4,
    "optb_s2p_new_k": 8,
    "optb_s2p_new_w1_only": True,
    "optb_peracq_models": [],
    "optb_peracq_beams": 32,
    "optb_peracq_acquisitions": 6,
    "optb_peracq_keep": 128,
    "optb_peracq_stage0_pb_cap": 16,
    "fail_closed_optional_assets": True,
}

EXTLIB_R2_PRESETS: dict[str, dict[str, Any]] = {
    "samead_075_090_k5_ent65": {
        "extlib_r2_cos_min": 0.75,
        "extlib_r2_cos_max": 0.90,
        "extlib_r2_min_peaks": 5,
        "extlib_r2_same_adduct_only": True,
        "extlib_r2_min_ent": 0.65,
        "extlib_r2_min_margin": 0.0,
        "extlib_r2_use_eff_cos": False,
        "extlib_r2_dedup_multi_v13": True,
    },
    "effcos_072_090_k4": {
        "extlib_r2_cos_min": 0.72,
        "extlib_r2_cos_max": 0.90,
        "extlib_r2_min_peaks": 4,
        "extlib_r2_same_adduct_only": False,
        "extlib_r2_min_ent": 0.0,
        "extlib_r2_min_margin": 0.0,
        "extlib_r2_use_eff_cos": True,
        "extlib_r2_dedup_multi_v13": True,
    },
}

_NP_MODEL_LOCK = threading.Lock()
_NP_FSCORE_CACHE: Any = None
_NP_SCORER_MOD: Any = None
_NP_MORGAN_GEN: Any = None


def _load_v11_meta(art_dir: Path, v8_dir: Path | None = None) -> tuple[dict[str, Any], Path | None]:
    """Load optional v11_meta.json; default strictly OFF when absent (bit-exact v10 parity)."""
    cfg = dict(V11_META_DEFAULTS)
    cands = [art_dir / "v11_meta.json"]
    if v8_dir is not None:
        cands.append(v8_dir / "v11_meta.json")
    for p in cands:
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                preset = str(raw.get("extlib_r2_preset") or "").strip()
                if preset and preset in EXTLIB_R2_PRESETS:
                    cfg.update(EXTLIB_R2_PRESETS[preset])
                cfg.update(raw)
                return cfg, p
    return cfg, None


def compute_s2p_w05_features(
    s2_val: np.ndarray,
    s2_val_w05: np.ndarray,
    s2_lora: np.ndarray,
    s2_del: np.ndarray,
    s2_w05: np.ndarray,
    s2_dw05: np.ndarray,
    *,
    tail_mode: str = "mask_zero",
) -> dict[str, np.ndarray]:
    """Assemble S2P z-scored features; matches v10 when s2_val_w05==s2_val and Add.145/145b when pruned."""
    lz, lgap, lrk = _z_subset(s2_lora, s2_val)
    dz, _, _ = _z_subset(s2_del, s2_val)
    w_mask = s2_val_w05 if str(tail_mode) == "mask_zero" else s2_val
    wz, _, _ = _z_subset(s2_w05, w_mask)
    dwz, _, _ = _z_subset(s2_dw05, w_mask)
    return {
        "s2p_lora_z": lz,
        "s2p_lora_gap": lgap,
        "s2p_delta_z": dz,
        "s2p_w05_z": wz,
        "s2p_delta_w05_z": dwz,
        "s2p_lora_rk_inv": lrk,
        "s2p_scored": s2_val.astype(np.float32),
    }


def _get_npx_rdkit_tools() -> tuple[Any, Any, Any]:
    """Thread-safe lazy loader for RDKit built-in NP_Score + Morgan-2048 generator (zero external files)."""
    global _NP_FSCORE_CACHE, _NP_SCORER_MOD, _NP_MORGAN_GEN
    if _NP_FSCORE_CACHE is not None and _NP_SCORER_MOD is not None and _NP_MORGAN_GEN is not None:
        return _NP_SCORER_MOD, _NP_FSCORE_CACHE, _NP_MORGAN_GEN
    with _NP_MODEL_LOCK:
        if _NP_FSCORE_CACHE is None or _NP_SCORER_MOD is None:
            np_contrib = os.path.join(RDConfig.RDContribDir, "NP_Score")
            if np_contrib not in sys.path:
                sys.path.append(np_contrib)
            import npscorer as _nps
            _NP_SCORER_MOD = _nps
            _NP_FSCORE_CACHE = _nps.readNPModel()
        if _NP_MORGAN_GEN is None:
            _NP_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
                radius=2, fpSize=2048, includeChirality=False,
            )
    return _NP_SCORER_MOD, _NP_FSCORE_CACHE, _NP_MORGAN_GEN


def featurize_npx_smiles(smiles_list: Sequence[str]) -> tuple[np.ndarray, Any]:
    """Compute exact 26 RDKit structural descriptors + Morgan-2048 CSR (RemoveStereochemistry).

    Zero popularity/citation lookup, deterministic, bit-exact match of
    public_clean_screen/screen_test3_npx_e180x.py::_featurize_chunk.
    """
    from scipy import sparse

    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, 26), dtype=np.float32), sparse.csr_matrix((0, 2048), dtype=np.float32)

    nps_mod, fscore, morgan_gen = _get_npx_rdkit_tools()
    phys = np.zeros((n, 26), dtype=np.float32)
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            nps = float(nps_mod.scoreMol(mol, fscore))
        except Exception:
            nps = 0.0
        atoms = mol.GetAtoms()
        c_n = sum(1 for a in atoms if a.GetAtomicNum() == 7)
        c_o = sum(1 for a in atoms if a.GetAtomicNum() == 8)
        c_s = sum(1 for a in atoms if a.GetAtomicNum() == 16)
        c_f = sum(1 for a in atoms if a.GetAtomicNum() == 9)
        c_cl = sum(1 for a in atoms if a.GetAtomicNum() == 17)
        c_br = sum(1 for a in atoms if a.GetAtomicNum() == 35)
        c_p = sum(1 for a in atoms if a.GetAtomicNum() == 15)
        try:
            qed_v = float(QED.qed(mol))
        except Exception:
            qed_v = 0.5
        try:
            bertz = float(Descriptors.BertzCT(mol))
            if not np.isfinite(bertz):
                bertz = 0.0
        except Exception:
            bertz = 0.0

        phys[i] = [
            nps,
            float(Descriptors.ExactMolWt(mol)),
            float(Descriptors.MolLogP(mol)),
            float(rdMolDescriptors.CalcTPSA(mol)),
            float(rdMolDescriptors.CalcFractionCSP3(mol)),
            float(rdMolDescriptors.CalcNumRings(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
            float(rdMolDescriptors.CalcNumSaturatedRings(mol)),
            float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
            float(rdMolDescriptors.CalcNumHBD(mol)),
            float(rdMolDescriptors.CalcNumHBA(mol)),
            float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            float(mol.GetNumHeavyAtoms()),
            float(c_n),
            float(c_o),
            float(c_s),
            float(c_f),
            float(c_cl),
            float(c_br),
            float(c_p),
            float(rdMolDescriptors.CalcNumSpiroAtoms(mol)),
            float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
            float(rdMolDescriptors.CalcNumAmideBonds(mol)),
            qed_v,
            float(np.log1p(max(bertz, 0.0))),
        ]
        fp = morgan_gen.GetFingerprint(mol)
        ob = np.fromiter(fp.GetOnBits(), dtype=np.int32)
        if ob.size:
            rows_l.append(np.full(ob.size, i, dtype=np.int32))
            cols_l.append(ob)

    if rows_l:
        rr = np.concatenate(rows_l)
        cc = np.concatenate(cols_l)
        fp_csr = sparse.csr_matrix((np.ones(rr.size, dtype=np.float32), (rr, cc)), shape=(n, 2048), dtype=np.float32)
    else:
        fp_csr = sparse.csr_matrix((n, 2048), dtype=np.float32)
    return phys, fp_csr


def load_npx_ensemble(
    art_dir: Path,
    v8_dir: Path | None = None,
    relpath: str = "npx_ensemble",
) -> dict[str, Any] | None:
    """Load portable (.npz + .txt) or pickle popularity-free structural NPX ensemble; returns None if missing."""
    cands: list[Path] = []
    if os.environ.get("CASMI_NPX_ARTIFACT"):
        cands.append(Path(os.environ["CASMI_NPX_ARTIFACT"]))
    if relpath:
        rp = Path(relpath)
        if rp.is_absolute():
            cands.append(rp)
        else:
            cands.append(art_dir / rp)
            if v8_dir is not None:
                cands.append(v8_dir / rp)
    cands.extend([
        art_dir / "npx_ensemble",
        art_dir / "npx_ensemble.pkl",
    ])
    if v8_dir is not None:
        cands.extend([v8_dir / "npx_ensemble", v8_dir / "npx_ensemble.pkl"])

    chosen: Path | None = None
    for c in cands:
        if c.is_dir() and ((c / "npx_manifest.json").is_file() or (c / "npx_ensemble.pkl").is_file()):
            chosen = c
            break
        if c.is_file():
            chosen = c
            break
    if chosen is None:
        return None

    # Format A: portable zero-pickle directory (npx_manifest.json + per-fold .npz & .txt)
    if chosen.is_dir() and (chosen / "npx_manifest.json").is_file():
        man = json.loads((chosen / "npx_manifest.json").read_text(encoding="utf-8"))
        folds_out: dict[int, dict[str, Any]] = {}
        for ent in man.get("folds") or []:
            fk = int(ent["fold"])
            lr_p = chosen / str(ent["lr_npz"])
            lgb_p = chosen / str(ent["lgb_txt"])
            if not (lr_p.is_file() and lgb_p.is_file()):
                return None
            z = np.load(lr_p, allow_pickle=False)
            scale = np.asarray(z["scaler_scale"], dtype=np.float64)
            scale = np.where(scale == 0.0, 1.0, scale)
            folds_out[fk] = {
                "format": "portable",
                "scaler_mean": np.asarray(z["scaler_mean"], dtype=np.float64),
                "scaler_scale": scale,
                "lr_coef": np.asarray(z["lr_coef"], dtype=np.float64).ravel(),
                "lr_intercept": float(np.asarray(z["lr_intercept"], dtype=np.float64).ravel()[0]),
                "lgb_booster": lgb.Booster(model_file=str(lgb_p)),
                "w_lr": float(ent.get("w_lr", 0.5)),
                "w_lgb": float(ent.get("w_lgb", 0.5)),
            }
        if not folds_out:
            return None
        return {"format": "portable", "path": str(chosen), "folds": folds_out, "meta": man}

    # Format B: optional pickle artifact
    pkl_p = chosen / "npx_ensemble.pkl" if chosen.is_dir() else chosen
    if not pkl_p.is_file():
        return None
    with pkl_p.open("rb") as fh:
        obj = pickle.load(fh)
    if not isinstance(obj, dict) or not obj.get("folds"):
        return None
    folds_pkl: dict[int, dict[str, Any]] = {}
    raw_f = obj["folds"]
    items = raw_f.items() if isinstance(raw_f, dict) else enumerate(raw_f)
    for fk_k, ent in items:
        fk = int(ent.get("fold", fk_k)) if isinstance(ent, dict) else int(fk_k)
        if not isinstance(ent, dict):
            continue
        if "lr_coef" in ent and "scaler_mean" in ent:
            scale = np.asarray(ent["scaler_scale"], dtype=np.float64)
            scale = np.where(scale == 0.0, 1.0, scale)
            gbm = ent.get("lgb_booster") or ent.get("gbm")
            if isinstance(gbm, str):
                gbm = lgb.Booster(model_str=gbm)
            folds_pkl[fk] = {
                "format": "portable",
                "scaler_mean": np.asarray(ent["scaler_mean"], dtype=np.float64),
                "scaler_scale": scale,
                "lr_coef": np.asarray(ent["lr_coef"], dtype=np.float64).ravel(),
                "lr_intercept": float(np.asarray(ent["lr_intercept"], dtype=np.float64).ravel()[0]),
                "lgb_booster": gbm,
                "w_lr": float(ent.get("w_lr", 0.5)),
                "w_lgb": float(ent.get("w_lgb", 0.5)),
            }
        elif "scaler" in ent and "lr" in ent and ("gbm" in ent or "lgb_booster" in ent):
            folds_pkl[fk] = {
                "format": "sklearn",
                "scaler": ent["scaler"],
                "lr": ent["lr"],
                "gbm": ent.get("gbm") or ent.get("lgb_booster"),
                "w_lr": float(ent.get("w_lr", 0.5)),
                "w_lgb": float(ent.get("w_lgb", 0.5)),
            }
    if not folds_pkl:
        return None
    return {"format": "pickle", "path": str(pkl_p), "folds": folds_pkl, "meta": obj.get("meta") or {}}


def score_npx_smiles(
    smiles_list: Sequence[str],
    npx_model: Mapping[str, Any],
    *,
    folds: Sequence[int] | None = None,
) -> dict[str, float]:
    """Score unique candidate SMILES with the popularity-free structural NPX ensemble (0.5*LR + 0.5*LGB)."""
    from scipy import sparse

    uniq = sorted({str(s) for s in smiles_list if s})
    if not uniq:
        return {}
    fold_map = npx_model.get("folds") or {}
    use_fks = [int(fk) for fk in (folds if folds is not None else sorted(fold_map.keys())) if int(fk) in fold_map]
    if not use_fks:
        return {}

    phys, fp_csr = featurize_npx_smiles(uniq)
    X_gb = sparse.hstack([fp_csr, sparse.csr_matrix(phys)], format="csr")
    ens_sum = np.zeros(len(uniq), dtype=np.float64)

    for fk in use_fks:
        fd = fold_map[fk]
        w_lr = float(fd.get("w_lr", 0.5))
        w_lgb = float(fd.get("w_lgb", 0.5))
        if fd.get("format") == "sklearn":
            X_p = np.clip(fd["scaler"].transform(phys), -6.0, 6.0).astype(np.float32)
            X_lr = sparse.hstack([fp_csr, sparse.csr_matrix(X_p)], format="csr")
            logit_lr = np.asarray(fd["lr"].decision_function(X_lr), dtype=np.float64).ravel()
            gbm = fd["gbm"]
            if isinstance(gbm, lgb.Booster):
                logit_lgb = np.asarray(gbm.predict(X_gb, raw_score=True), dtype=np.float64).ravel()
            else:
                logit_lgb = np.asarray(gbm.predict(X_gb, raw_score=True), dtype=np.float64).ravel()
        else:
            X_p = np.clip(
                (phys.astype(np.float64) - fd["scaler_mean"]) / fd["scaler_scale"],
                -6.0,
                6.0,
            ).astype(np.float32)
            X_lr = sparse.hstack([fp_csr, sparse.csr_matrix(X_p)], format="csr")
            logit_lr = (
                np.asarray(X_lr.astype(np.float64).dot(fd["lr_coef"]), dtype=np.float64).ravel()
                + float(fd["lr_intercept"])
            )
            bst = fd["lgb_booster"]
            logit_lgb = np.asarray(bst.predict(X_gb, raw_score=True), dtype=np.float64).ravel()
        ens_sum += (w_lr * logit_lr + w_lgb * logit_lgb) / float(len(use_fks))

    return {s: float(ens_sum[i]) for i, s in enumerate(uniq)}


def apply_keep1_npx_order(
    smis: Sequence[str],
    smi_to_npx: Mapping[str, float],
    alpha: float,
    *,
    clip_val: float = 4.0,
    standardize_r2_25: bool = False,
    sign: float = 1.0,
) -> list[str]:
    """Strict KEEP1 NPX reorder: lock Rank 1 unconditionally, reorder ONLY Ranks 2..min(25, len).

    Matches public_clean_screen/screen_test3_npx_e180x.py::apply_keep1_npx bit-for-bit:
      sc = -log(1 + i) + alpha * sign * clip(sig, -clip_val, clip_val), i = 1..top_n-1.
    """
    out = list(smis)
    if len(out) <= 2 or float(alpha) == 0.0 or not smi_to_npx:
        return out
    top_n = min(25, len(out))
    tail_smis = out[1:top_n]
    raw = np.array([float(smi_to_npx.get(s, 0.0)) for s in tail_smis], dtype=np.float64)
    raw = np.nan_to_num(raw, nan=0.0, posinf=float(clip_val), neginf=-float(clip_val))
    if standardize_r2_25:
        sd = float(np.std(raw))
        sig = np.clip((raw - float(np.mean(raw))) / sd, -float(clip_val), float(clip_val)) if sd > 1e-9 else np.zeros_like(raw)
    else:
        sig = np.clip(raw, -float(clip_val), float(clip_val))
    i_arr = np.arange(1, top_n, dtype=np.float64)
    sc = -np.log(1.0 + i_arr) + float(alpha) * float(sign) * sig
    sub_ord = np.argsort(-sc, kind="stable")
    out[1:top_n] = [tail_smis[int(j)] for j in sub_ord]
    assert out[0] == smis[0], "KEEP1 NPX invariant violated: Rank-1 SMILES changed!"
    return out


def _resolve_extlib_v4_npz(
    art_dir: Path,
    v8_dir: Path | None = None,
    code_dir: Path | None = None,
    relpath: str = "",
) -> Path | None:
    """Locate clean_extlib_v4_strict_direct.npz from existing code-v7 / v11 mounts; returns None if missing."""
    cands: list[Path] = []
    if os.environ.get("CASMI_EXTLIB_V4_NPZ"):
        cands.append(Path(os.environ["CASMI_EXTLIB_V4_NPZ"]))
    if relpath:
        rp = Path(relpath)
        if rp.is_absolute():
            cands.append(rp)
        else:
            cands.append(art_dir / rp)
            if v8_dir is not None:
                cands.append(v8_dir / rp)
            if code_dir is not None:
                cands.append(code_dir / rp)
    cands.append(Path("/tmp/clean7_assets/extlib_v4/clean_extlib_v4_strict_direct.npz"))
    if code_dir is not None:
        cands.append(code_dir / "extlib_v4/clean_extlib_v4_strict_direct.npz")
    if v8_dir is not None:
        cands.append(v8_dir / "extlib_v4/clean_extlib_v4_strict_direct.npz")
    for p in cands:
        if p.is_file():
            return p
    return None


def _init_extlib_v4_engine(
    extlib_npz: Path,
    *,
    dedup_multi_v13: bool = True,
    cache_dir: Path | None = None,
    v8_dir: Path | None = None,
) -> Any:
    """Initialize CleanExtLibCrossAdduct with instant neutral-mass pre-seeding from sibling *_nm.npy."""
    from clean_extlib_crossadduct import CleanExtLibCrossAdduct

    cdir = Path(cache_dir or "/tmp/v11_extlib_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    # Pre-seed exact neutral-mass cache from code-v7's clean_extlib_v4_strict_direct_nm.npy (<0.01s vs ~25s RDKit loop!)
    sib_nm = extlib_npz.parent / "clean_extlib_v4_strict_direct_nm.npy"
    if sib_nm.is_file():
        try:
            nm_arr = np.load(sib_nm, mmap_mode="r")
            dst_nm = cdir / f"extlib_v2_struct_nm_{int(nm_arr.shape[0])}.npy"
            if not dst_nm.exists():
                try:
                    os.symlink(sib_nm, dst_nm)
                except OSError:
                    shutil.copy2(sib_nm, dst_nm)
        except Exception:
            pass
    # Optionally pre-seed multi-v13 clone mask if staged with clean v4 filename
    for base_d in [extlib_npz.parent] + ([v8_dir, v8_dir / "extlib_v4"] if v8_dir is not None else []):
        if base_d is None or not base_d.is_dir():
            continue
        for cand_m in sorted(base_d.glob("extlib_v4_multi_v13_ambig_*.npy")):
            suffix = cand_m.name[len("extlib_v4_multi_v13_ambig_") :]
            dst_m = cdir / f"extlib_v2_multi_v13_ambig_{suffix}"
            if not dst_m.exists():
                try:
                    os.symlink(cand_m, dst_m)
                except OSError:
                    shutil.copy2(cand_m, dst_m)
    return CleanExtLibCrossAdduct(
        extlib_npz,
        cache_dir=cdir,
        exclude_enveda180_source=True,
        build_analog_inv_index=False,
        dedup_multi_v13=bool(dedup_multi_v13),
    )


def select_extlib_r2_hit(
    qres: Mapping[str, Any],
    *,
    cos_min: float = 0.75,
    cos_max: float = 0.90,
    min_peaks: int = 5,
    same_adduct_only: bool = True,
    min_ent: float = 0.65,
    min_margin: float = 0.0,
    use_eff_cos: bool = False,
) -> dict[str, Any] | None:
    """Exact ExtLib v4 Tier-2 Rank-2 hit filter matching screen_test4_uniq_extlib.py:438-455."""
    cand_hits: list[tuple[float, dict[str, Any]]] = []
    for h in qres.get("hits") or []:
        if same_adduct_only and int(h.get("extlib_is_cross", 0)) == 1:
            continue
        cv = float(h["extlib_eff_cos"] if use_eff_cos else h["extlib_cos"])
        pk = int(h.get("extlib_n_peaks", 0))
        ent = float(h.get("extlib_ent", 0.0))
        if pk >= int(min_peaks) and ent >= float(min_ent):
            cand_hits.append((cv, dict(h)))
    if not cand_hits:
        return None
    cand_hits.sort(key=lambda x: -x[0])
    top_cv, top_h = cand_hits[0]
    sec_cv = cand_hits[1][0] if len(cand_hits) >= 2 else 0.0
    if float(cos_min) <= top_cv < float(cos_max) and (top_cv - sec_cv) >= float(min_margin):
        return top_h
    return None


def apply_keep1_extlib_r2_hedge(
    smis: Sequence[str],
    hit: Mapping[str, Any] | None,
    key_fn: Callable[[str], str],
    *,
    tgt_len: int | None = None,
) -> tuple[list[str], str]:
    """Strict KEEP1 ExtLib v4 Tier-2 Rank-2 Hedge: lock Rank 1 unconditionally, place hit at Rank 2.

    Matches screen_test4_uniq_extlib.py:460-477 for both in-pool promotions and out-of-pool insertions.
    Returns (new_smis, action) where action in {'none','already_r1','invalid_hit','promoted_in_pool','inserted_new'}.
    """
    out = list(smis)
    L = int(tgt_len) if tgt_len is not None else len(out)
    if hit is None or len(out) < 2 or L < 2:
        return out[:L], "none"
    hk = str(hit.get("v13_key") or "").strip().upper()[:14]
    if not hk:
        return out[:L], "invalid_hit"

    out_keys = [str(key_fn(s) or "").strip().upper()[:14] for s in out]
    if hk == out_keys[0]:
        return out[:L], "already_r1"

    # Case 1: hit metric key already in Ranks 2..L -> promote ONLY selected index `pos` to Rank 2 (preserves exact len!)
    for pos in range(1, len(out)):
        if out_keys[pos] == hk:
            hit_smi = out[pos]
            rest = [out[i] for i in range(1, len(out)) if i != pos]
            new_out = ([out[0], hit_smi] + rest)[:L]
            assert new_out[0] == out[0], "KEEP1 ExtLib invariant violated: Rank-1 SMILES changed!"
            return new_out, "promoted_in_pool"

    # Case 2: out-of-pool hit -> validate SMILES via RDKit and insert at Rank 2 (shifting rest down)
    raw_smi = str(hit.get("smiles") or "").strip()
    if not raw_smi or ";" in raw_smi:
        return out[:L], "invalid_hit"
    mol = Chem.MolFromSmiles(raw_smi)
    if mol is None:
        return out[:L], "invalid_hit"
    hit_smi = Chem.MolToSmiles(mol, canonical=True)
    if not hit_smi or ";" in hit_smi or Chem.MolFromSmiles(hit_smi) is None:
        return out[:L], "invalid_hit"
    smi_mk = str(key_fn(hit_smi) or "").strip().upper()[:14]
    if smi_mk and smi_mk == out_keys[0]:
        return out[:L], "already_r1"
    if smi_mk:
        for pos in range(1, len(out)):
            if out_keys[pos] == smi_mk:
                rest = [out[i] for i in range(1, len(out)) if i != pos]
                new_out = ([out[0], out[pos]] + rest)[:L]
                assert new_out[0] == out[0], "KEEP1 ExtLib invariant violated: Rank-1 SMILES changed!"
                return new_out, "promoted_in_pool"
    new_out = ([out[0], hit_smi] + out[1:])[:L]
    assert new_out[0] == out[0], "KEEP1 ExtLib invariant violated: Rank-1 SMILES changed!"
    return new_out, "inserted_new"


def score_ertl_np_smiles(smiles_list: Sequence[str]) -> tuple[dict[str, float], bool]:
    """Compute pure zero-weight RDKit Ertl 2008 NPScore (RemoveStereochemistry) for unique SMILES; fail-closed."""
    try:
        nps_mod, fscore, _ = _get_npx_rdkit_tools()
    except Exception as exc:
        print(f"[v11-KEEP1-ErtlNP WARN] RDKit NP_Score unavailable ({type(exc).__name__}: {exc}); fail-closed to no-op", flush=True)
        return {}, False
    out: dict[str, float] = {}
    for s in smiles_list:
        ss = str(s)
        if ss in out:
            continue
        mol = Chem.MolFromSmiles(ss)
        if mol is None:
            out[ss] = 0.0
            continue
        try:
            Chem.RemoveStereochemistry(mol)
            out[ss] = float(nps_mod.scoreMol(mol, fscore))
        except Exception:
            out[ss] = 0.0
    return out, True


def apply_keep1_ertl_logp_order_smis(
    smis: Sequence[str],
    score_map: Mapping[str, float] | None,
    ertl_map: Mapping[str, float],
    alpha: float,
    *,
    clip_val: float = 4.0,
) -> list[str]:
    """Strict Rank-1-invariant log-probability-anchored KEEP1 Ertl 2008 NPScore reorder on Ranks 2..min(25, len)."""
    out = list(smis)
    if float(alpha) == 0.0 or len(out) <= 2 or not ertl_map or not score_map:
        return out
    top_n = min(25, len(out))
    tail = out[1:top_n]
    raw = np.array([float(ertl_map.get(str(s), 0.0)) for s in tail], dtype=np.float64)
    raw = np.nan_to_num(raw, nan=0.0, posinf=float(clip_val), neginf=-float(clip_val))
    sd = float(np.std(raw))
    sig = np.clip((raw - float(np.mean(raw))) / sd, -float(clip_val), float(clip_val)) if sd > 1e-9 else np.zeros_like(raw)
    probs = np.array([float(score_map.get(str(s), 1e-9)) for s in tail], dtype=np.float64)
    anc = np.log(np.clip(probs, 1e-9, None))
    ord_sub = np.argsort(-(anc + float(alpha) * sig), kind="stable")
    new_out = [out[0]] + [tail[int(i)] for i in ord_sub] + out[top_n:]
    assert new_out[0] == out[0], "KEEP1 ErtlNP invariant violated: Rank-1 SMILES changed!"
    return new_out


def apply_v11_keep1_postprocess(
    out_smis_by_mol: Mapping[str, list[str]],
    key_fn: Callable[[str], str],
    *,
    use_keep1_npx: bool = False,
    npx_alpha: float = 0.10,
    npx_clip_val: float = 4.0,
    npx_standardize_r2_25: bool = False,
    npx_sign: float = 1.0,
    npx_model: Mapping[str, Any] | None = None,
    npx_folds: Sequence[int] | None = None,
    use_keep1_ertl_np: bool = False,
    ertl_np_alpha: float = 0.10,
    ertl_np_clip_val: float = 4.0,
    base_scores_by_mol: Mapping[str, Mapping[str, float]] | None = None,
    use_keep1_extlib_r2_hedge: bool = False,
    extlib_hits_by_mol: Mapping[str, Mapping[str, Any]] | None = None,
    extlib_cfg: Mapping[str, Any] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Run default-OFF v11 KEEP1 Ranks 2..25 post-processing with hard Rank-1 invariance & fail-closed guards."""
    res_map: dict[str, list[str]] = {m: list(smis) for m, smis in out_smis_by_mol.items()}
    stats: dict[str, Any] = {
        "npx_active": False,
        "npx_fail_closed": False,
        "n_npx_r2_25_changed": 0,
        "dt_npx_s": 0.0,
        "ertl_np_active": False,
        "ertl_np_fail_closed": False,
        "n_ertl_np_r2_25_changed": 0,
        "dt_ertl_np_s": 0.0,
        "extlib_r2_active": False,
        "extlib_r2_fail_closed": False,
        "n_extlib_r2_triggered": 0,
        "n_extlib_r2_promoted": 0,
        "n_extlib_r2_inserted": 0,
        "n_extlib_r2_already_r1": 0,
        "dt_extlib_r2_s": 0.0,
        "keep1_r1_invariance_ok": True,
    }
    if not res_map:
        return res_map, stats

    # Step 1a: Optional zero-weight RDKit Ertl 2008 NPScore reorder on Ranks 2..25 (log-prob anchored)
    if use_keep1_ertl_np and float(ertl_np_alpha) != 0.0:
        if not base_scores_by_mol:
            stats["ertl_np_fail_closed"] = True
        else:
            t_er = time.perf_counter()
            all_top_smis = sorted({s for smis in res_map.values() for s in smis[1:min(25, len(smis))]})
            smi_to_ertl, ertl_ok = score_ertl_np_smiles(all_top_smis)
            if not ertl_ok or not smi_to_ertl:
                stats["ertl_np_fail_closed"] = True
            else:
                stats["ertl_np_active"] = True
                for m, smis in res_map.items():
                    if len(smis) <= 2:
                        continue
                    new_smis = apply_keep1_ertl_logp_order_smis(
                        smis,
                        base_scores_by_mol.get(m),
                        smi_to_ertl,
                        ertl_np_alpha,
                        clip_val=ertl_np_clip_val,
                    )
                    assert new_smis[0] == smis[0], "KEEP1 ErtlNP Rank-1 invariant failed!"
                    if new_smis != smis:
                        stats["n_ertl_np_r2_25_changed"] += 1
                        res_map[m] = new_smis
            stats["dt_ertl_np_s"] = round(time.perf_counter() - t_er, 2)

    # Step 1b: Optional popularity-free structural NPX reorder on Ranks 2..25
    if use_keep1_npx and float(npx_alpha) != 0.0:
        if npx_model is None:
            stats["npx_fail_closed"] = True
        else:
            t_np = time.perf_counter()
            all_top_smis = sorted({s for smis in res_map.values() for s in smis[1:min(25, len(smis))]})
            smi_to_npx = score_npx_smiles(all_top_smis, npx_model, folds=npx_folds)
            stats["npx_active"] = bool(smi_to_npx)
            for m, smis in res_map.items():
                if len(smis) <= 2:
                    continue
                new_smis = apply_keep1_npx_order(
                    smis,
                    smi_to_npx,
                    npx_alpha,
                    clip_val=npx_clip_val,
                    standardize_r2_25=npx_standardize_r2_25,
                    sign=npx_sign,
                )
                assert new_smis[0] == smis[0], "KEEP1 NPX Rank-1 invariant failed!"
                if new_smis != smis:
                    stats["n_npx_r2_25_changed"] += 1
                    res_map[m] = new_smis
            stats["dt_npx_s"] = round(time.perf_counter() - t_np, 2)

    # Step 2: Optional ExtLib v4 Tier-2 Rank-2 Hedge (strictly KEEP1: Rank 1 locked, hit placed at Rank 2)
    if use_keep1_extlib_r2_hedge:
        if extlib_hits_by_mol is None:
            stats["extlib_r2_fail_closed"] = True
        else:
            t_ex = time.perf_counter()
            ec = dict(extlib_cfg or {})
            stats["extlib_r2_active"] = True
            for m, smis in res_map.items():
                if len(smis) < 2:
                    continue
                qres = extlib_hits_by_mol.get(m)
                if not qres:
                    continue
                hit = select_extlib_r2_hit(
                    qres,
                    cos_min=float(ec.get("cos_min", 0.75)),
                    cos_max=float(ec.get("cos_max", 0.90)),
                    min_peaks=int(ec.get("min_peaks", 5)),
                    same_adduct_only=bool(ec.get("same_adduct_only", True)),
                    min_ent=float(ec.get("min_ent", 0.65)),
                    min_margin=float(ec.get("min_margin", 0.0)),
                    use_eff_cos=bool(ec.get("use_eff_cos", False)),
                )
                new_smis, act = apply_keep1_extlib_r2_hedge(smis, hit, key_fn, tgt_len=len(smis))
                assert new_smis[0] == smis[0], "KEEP1 ExtLib Rank-1 invariant failed!"
                if act == "already_r1":
                    stats["n_extlib_r2_already_r1"] += 1
                elif act == "promoted_in_pool":
                    stats["n_extlib_r2_triggered"] += 1
                    stats["n_extlib_r2_promoted"] += 1
                    res_map[m] = new_smis
                elif act == "inserted_new":
                    stats["n_extlib_r2_triggered"] += 1
                    stats["n_extlib_r2_inserted"] += 1
                    res_map[m] = new_smis
            stats["dt_extlib_r2_s"] = round(time.perf_counter() - t_ex, 2)

    # Final hard invariant verification across 100% of molecules
    for m, orig in out_smis_by_mol.items():
        cur = res_map[m]
        assert len(cur) == len(orig), f"KEEP1 row length changed ({len(cur)} vs {len(orig)})"
        if orig:
            assert cur[0] == orig[0], "KEEP1 final Rank-1 invariance check failed!"
    return res_map, stats


def _resolve_scheme1_specs(
    scheme1_cfg: Sequence[Mapping[str, Any]],
    *,
    v8_dir: Path | None,
    code_dir: Path | None,
    r316_dir: Path | None,
    pm9_dir: Path | None,
    fb_priority_s1: Sequence[str] | None = None,
) -> list[tuple[str, Path]]:
    """Resolve ONLY the Scheme-1 checkpoints requested by manifest['scheme1_models'], ordered with fallback prefixes first."""
    resolved_s1: list[tuple[str, Path]] = []
    for ent in scheme1_cfg:
        pref = str(ent["prefix"])
        src_k = str(ent.get("source", "v10"))
        rel_p = str(ent.get("relpath") or ent.get("filename") or "")
        cand_p: Path | None = None
        if src_k == "r316" and r316_dir:
            cand_p = next((p for p in r316_dir.rglob(Path(rel_p).name)), None)
        elif src_k == "pm9" and pm9_dir:
            cand_p = next((p for p in pm9_dir.rglob(Path(rel_p).name)), None)
        else:
            for base_s in (v8_dir, code_dir):
                if base_s is None:
                    continue
                if (base_s / rel_p).is_file():
                    cand_p = base_s / rel_p
                    break
                hit = next((p for p in base_s.rglob(Path(rel_p).name)), None)
                if hit is not None:
                    cand_p = hit
                    break
        assert cand_p is not None and cand_p.is_file(), f"Missing Scheme-1 ckpt for {pref}: {ent}"
        resolved_s1.append((pref, cand_p))
    if fb_priority_s1:
        prio_list = list(fb_priority_s1)
        prio_rank = {p_k: idx for idx, p_k in enumerate(prio_list)}
        resolved_s1 = sorted(resolved_s1, key=lambda kv: prio_rank.get(kv[0], len(prio_list)))
    return resolved_s1


def _resolve_fallback_manifest(
    fallback_spec: str | Path | Sequence[str | Path] | None,
    v8_dir: Path,
    completed_stages: set[str],
    completed_s1_prefixes: set[str],
    *,
    has_fp2: bool,
    has_bio5: bool,
) -> tuple[Path, dict[str, Any]] | None:
    """Resolve the first compatible fallback manifest directory satisfied by already-completed families."""
    if not fallback_spec:
        return None
    cands_raw = [fallback_spec] if isinstance(fallback_spec, (str, Path)) else list(fallback_spec)
    for item in cands_raw:
        if not item:
            continue
        p = Path(str(item))
        resolved: Path | None = None
        if (p / "v8_manifest.json").is_file():
            resolved = p
        else:
            for sub_root in ("v11_deploy_artifacts", "v11_fallbacks", "v10_deploy_artifacts", "v9_deploy_artifacts", "v8_deploy_artifacts"):
                cand = v8_dir / sub_root / str(item)
                if (cand / "v8_manifest.json").is_file():
                    resolved = cand
                    break
        if resolved is None:
            continue
        fb_man = json.loads((resolved / "v8_manifest.json").read_text())
        if bool(fb_man.get("use_s2pv1", False)) and "s2p" not in completed_stages:
            continue
        if bool(fb_man.get("use_p2s_v2fd", False)) and "p2s" not in completed_stages:
            continue
        if bool(fb_man.get("use_stageb_symm", False)) and "stageb" not in completed_stages:
            continue
        if bool(fb_man.get("use_m4k_symm", False)) and "m4k" not in completed_stages:
            continue
        if bool(fb_man.get("use_dreams_isorank_v2", False)) and "dir2" not in completed_stages:
            continue
        if bool(fb_man.get("use_dreams_isorank_v3", False)) and "dir3" not in completed_stages:
            continue
        if bool(fb_man.get("use_dreams_isorank_v4", False)) and "dir4" not in completed_stages:
            continue
        if bool(fb_man.get("use_fpnet_pb2", False)) and not has_fp2:
            continue
        if bool(fb_man.get("use_bio5_c2", False)) and not has_bio5:
            continue
        req_s1 = {str(e["prefix"]) for e in (fb_man.get("scheme1_models") or [])}
        if not req_s1.issubset(completed_s1_prefixes):
            continue
        return resolved, fb_man
    return None


def infer_adduct_median_neutral_mass(
    qdf: pd.DataFrame,
    roster: Sequence[str],
    vc_mod: Any | None = None,
    ep_mod: Any | None = None,
) -> dict[str, float]:
    """Infer acquisition-order-invariant adduct-aware median neutral mass per molecule.

    Uses `enveda_physics_v1._infer_neutral_mass` across all acquisitions of each molecule
    and returns the median finite mass (>= 50 Da), falling back to `mono_mass` if present,
    then polarity-adjusted `precursor_mz`, then `350.0`.
    """
    if ep_mod is None:
        import enveda_physics_v1 as ep_mod  # type: ignore[no-redef]
    roster_set = {str(m) for m in roster}
    mono_map: dict[str, float] = {}
    vals_by_m: dict[str, list[float]] = {m: [] for m in roster_set}
    fb_by_m: dict[str, list[float]] = {m: [] for m in roster_set}
    for r in qdf.itertuples(index=False):
        m = str(r.molecule_id)
        if m not in roster_set:
            continue
        if hasattr(r, "mono_mass"):
            try:
                mm = float(r.mono_mass)
                if np.isfinite(mm) and mm >= 50.0:
                    mono_map.setdefault(m, mm)
            except (TypeError, ValueError):
                pass
        ad_s = str(getattr(r, "adduct", "") or "")
        md_s = str(getattr(r, "ionization_mode", "") or "")
        is_neg = md_s.strip().lower().startswith("neg") or ad_s.strip().endswith("-")
        mode_i = -1 if is_neg else 1
        try:
            pmz = float(r.precursor_mz)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(pmz):
            continue
        nm_res = ep_mod._infer_neutral_mass(pmz, ad_s, mode_i)
        nm = float(nm_res[0]) if isinstance(nm_res, tuple) else float(nm_res)
        if np.isfinite(nm) and nm >= 50.0:
            vals_by_m[m].append(nm)
        fb_by_m[m].append(max(50.0, pmz + 1.007276 if is_neg else pmz - 1.007276))

    out: dict[str, float] = {}
    for m in roster:
        ms = str(m)
        if ms in mono_map:
            out[ms] = mono_map[ms]
        elif vals_by_m.get(ms):
            out[ms] = float(np.median(vals_by_m[ms]))
        elif fb_by_m.get(ms):
            out[ms] = float(np.median(fb_by_m[ms]))
        else:
            out[ms] = 350.0
    return out


def apply_selective_r1_order(
    base_scores: np.ndarray,
    challenger_scores: np.ndarray,
    in_db_mask: np.ndarray,
    *,
    is_locked: bool = False,
) -> tuple[np.ndarray, bool]:
    """Asymmetric 1-way Beam-to-DB Rank-1 correction (default-OFF, Add.166).

    Triggers ONLY when `base_scores` puts a non-DB beam at rank 1 (`not in_db[i]`)
    while higher-C2-prior `challenger_scores` (`sh + delta`, typically `delta = ln(2)`)
    selects a DB candidate at rank 1 (`in_db[j]`). Promotes `j` to rank 1 and preserves
    the base ordering of ranks 2..K.
    """
    b_sc = np.asarray(base_scores, dtype=np.float64)
    ord0 = np.argsort(-b_sc, kind="stable")
    if is_locked or len(ord0) < 2:
        return ord0, False
    ch_sc = np.asarray(challenger_scores, dtype=np.float64)
    db_m = np.asarray(in_db_mask, dtype=bool)
    i = int(ord0[0])
    j = int(np.argsort(-ch_sc, kind="stable")[0])
    if (not bool(db_m[i])) and bool(db_m[j]) and (j != i):
        ord1 = np.asarray([j] + [int(x) for x in ord0 if int(x) != j], dtype=np.int64)
        return ord1, True
    return ord0, False


def run_v8_kaggle_cell3(
    *,
    v8_assets_slug: str = "russcore/casmi-clean-v8-assets-v1",
    code_ds_slug: str = "russcore/casmi-clean-d9-7of11-code-v6",
    pkpb_ds_slug: str = "russcore/casmi-clean-pkpb-v1-5f",
    fpnet_pb2_ds_slug: str | None = None,
    fusion_ds_slug: str = "russcore/casmi-fusion-d9s3-v4",
    r316_ds_slug: str = "russcore/casmi-r316-weights",
    pm9_ds_slug: str = "russcore/casmi-token-submission-s12-pm9",
    arm_subdir: str = "3_StrictCell2_S2Pv1_53f",
    secondary_arm_subdir: str = "",
    secondary_weight: float = 0.50,
    secondary_s2p_top_k: int = 20,
    secondary_gate_shift: float | None = None,
    secondary_s2p_w05_top_k: int | None = None,
    secondary_w05_tail_mode: str | None = None,
    gate_shift: float | None = 0.75,
    s2p_top_k: int = 20,
    s2p_w05_top_k: int | None = None,
    s2p_w05_tail_mode: str | None = None,
    s2p_tokens_per_pass: int = 20480,
    s2p_max_batch: int = 32,
    stageb_reuse_his_pool: bool = True,
    scheme1_mol_batch_size: int = 32,
    fallback_manifest_dir: str | Path | Sequence[str | Path] | None = None,
    use_keep1_npx: bool | None = None,
    npx_alpha: float | None = None,
    use_keep1_ertl_np: bool | None = None,
    ertl_np_alpha: float | None = None,
    use_keep1_extlib_r2_hedge: bool | None = None,
    extlib_r2_cfg: Mapping[str, Any] | None = None,
    use_adduct_neutral_mass: bool | None = None,
    use_selective_r1: bool | None = None,
    selective_r1_delta: float | None = None,
    deadline_hours: float = 8.55,
) -> dict[str, Any]:
    """Production Kaggle Cell-3 entry point with zero-loss v11 runtime opts & fail-closed rollback."""
    t0 = time.perf_counter()
    sub_p = Path("/kaggle/working/submission.csv")
    bak_p = Path("/kaggle/working/submission.v4b_pre_v8.csv")
    his_p = Path("/kaggle/working/submission.his.csv")
    rec_p = Path("/kaggle/working/v8-record.json")
    t0_file = Path("/kaggle/working/.t0")
    assert sub_p.is_file(), "Missing submission.csv before v8 Cell 3"
    shutil.copy2(sub_p, bak_p)
    pre_sha = hashlib.sha256(bak_p.read_bytes()).hexdigest()[:16]

    try:
        deadline_ts: float | None = None
        if t0_file.is_file():
            nb_t0 = float(t0_file.read_text(encoding="utf-8").strip())
            deadline_ts = nb_t0 + float(deadline_hours) * 3600.0
            if time.time() >= deadline_ts:
                rec = {"status": "noop_deadline", "pre_sha": pre_sha, "post_sha": pre_sha}
                rec_p.write_text(json.dumps(rec, indent=2))
                print("[v11-Cell3]", json.dumps(rec), flush=True)
                return rec

        v8_dir = _find_input(*v8_assets_slug.split("/"))
        code_dir = _find_input(*code_ds_slug.split("/"))
        pkpb_dir = _find_input(*pkpb_ds_slug.split("/")) if pkpb_ds_slug else None
        fus_dir = _find_input(*fusion_ds_slug.split("/"))
        r316_dir = _find_input(*r316_ds_slug.split("/"))
        pm9_dir = _find_input(*pm9_ds_slug.split("/"))
        assert v8_dir and code_dir and fus_dir, f"Missing inputs: v8={v8_dir} code={code_dir} fus={fus_dir}"

        # Unpack FM runtime source & load ver30_clean7 + v8 asset modules, keeping companion module dir at sys.path[0]!
        ov = Path("/tmp/ver30_clean7")
        _self_dir = str(Path(__file__).resolve().parent)
        for ps in (str(v8_dir), str(ov), str(ov / "dz_code"), str(fus_dir)):
            if Path(ps).is_dir() and ps not in sys.path:
                sys.path.insert(0, ps)
        if _self_dir in sys.path:
            sys.path.remove(_self_dir)
        sys.path.insert(0, _self_dir)

        # Locate or unpack pm9 code.bin (extracts to runtime/source/casmi/...) for casmi.metric & casmi.tokens2 / spectrum_likelihood
        fm_src = Path("/tmp/v8_fm_src")
        fm_src_dir = next(
            (p for p in (Path("/kaggle/tmp/fusion/pm9/runtime/source"), fm_src / "runtime/source", fm_src / "source") if (p / "casmi/metric.py").is_file()),
            None,
        )
        if fm_src_dir is None and pm9_dir and (pm9_dir / "code.bin").is_file():
            import tarfile
            fm_src.mkdir(parents=True, exist_ok=True)
            with tarfile.open(pm9_dir / "code.bin", "r:*") as tf:
                try:
                    tf.extractall(fm_src, filter="data")
                except TypeError:
                    tf.extractall(fm_src)
            fm_src_dir = next(
                (p for p in (fm_src / "runtime/source", fm_src / "source") if (p / "casmi/metric.py").is_file()),
                None,
            )
        assert fm_src_dir is not None and (fm_src_dir / "casmi/metric.py").is_file(), f"Could not locate casmi/metric.py from {pm9_dir}"
        _ensure_fm_casmi_importable(fm_src_dir, dz_code_dir=(ov / "dz_code"))

        import ver30_common as vc
        import clean_fiora_v2_infer as fiora_inf
        import clean_pb6311_infer as pb_inf
        import fused_d9s3_step_v4 as v4
        from casmi.metric import metric_key

        _arm_abs = Path(arm_subdir)
        art_dir = next(
            (p for p in (
                *([_arm_abs] if _arm_abs.is_absolute() else []),
                v8_dir / "v11_deploy_artifacts" / arm_subdir,
                v8_dir / "v10_deploy_artifacts" / arm_subdir,
                v8_dir / "v9_deploy_artifacts" / arm_subdir,
                v8_dir / "v8_deploy_artifacts" / arm_subdir,
            ) if p.is_dir()),
            v8_dir / "v10_deploy_artifacts" / arm_subdir,
        )
        manifest = json.loads((art_dir / "v8_manifest.json").read_text())
        v11_meta, v11_meta_path = _load_v11_meta(art_dir, v8_dir)
        # Resolve default-OFF v11 config flags (caller explicit args override v11_meta.json; v10 packs stay 100% OFF!)
        if gate_shift is None:
            meta_gs = v11_meta.get("gate_shift")
            eff_gate_shift = float(meta_gs) if meta_gs is not None else 0.75
        else:
            eff_gate_shift = float(gate_shift)
        if s2p_w05_top_k is None:
            meta_kw05 = v11_meta.get("s2p_w05_top_k")
            eff_w05_top_k = int(meta_kw05) if (meta_kw05 is not None and int(meta_kw05) > 0) else None
        else:
            eff_w05_top_k = int(s2p_w05_top_k) if int(s2p_w05_top_k) > 0 else None
        eff_w05_tail_mode = (
            str(s2p_w05_tail_mode)
            if s2p_w05_tail_mode is not None
            else str(v11_meta.get("s2p_w05_tail_mode", "mask_zero"))
        )
        eff_use_keep1_npx = (
            bool(use_keep1_npx) if use_keep1_npx is not None else bool(v11_meta.get("use_keep1_npx", False))
        )
        eff_npx_alpha = (
            float(npx_alpha) if npx_alpha is not None else float(v11_meta.get("npx_alpha", 0.10))
        )
        eff_npx_clip = float(v11_meta.get("npx_clip_val", 4.0))
        eff_npx_std = bool(v11_meta.get("npx_standardize_r2_25", False))
        eff_npx_sign = float(v11_meta.get("npx_sign", 1.0))
        eff_npx_rel = str(v11_meta.get("npx_artifact_relpath", "npx_ensemble"))
        eff_use_keep1_ertl_np = (
            bool(use_keep1_ertl_np)
            if use_keep1_ertl_np is not None
            else bool(v11_meta.get("use_keep1_ertl_np", False))
        )
        eff_ertl_np_alpha = (
            float(ertl_np_alpha)
            if ertl_np_alpha is not None
            else float(v11_meta.get("ertl_np_alpha", 0.10))
        )
        eff_ertl_np_clip = float(v11_meta.get("ertl_np_clip_val", 4.0))
        eff_use_keep1_extlib = (
            bool(use_keep1_extlib_r2_hedge)
            if use_keep1_extlib_r2_hedge is not None
            else bool(v11_meta.get("use_keep1_extlib_r2_hedge", False))
        )
        eff_extlib_cfg = {
            "cos_min": float(v11_meta.get("extlib_r2_cos_min", 0.75)),
            "cos_max": float(v11_meta.get("extlib_r2_cos_max", 0.90)),
            "min_peaks": int(v11_meta.get("extlib_r2_min_peaks", 5)),
            "same_adduct_only": bool(v11_meta.get("extlib_r2_same_adduct_only", True)),
            "min_ent": float(v11_meta.get("extlib_r2_min_ent", 0.65)),
            "min_margin": float(v11_meta.get("extlib_r2_min_margin", 0.0)),
            "use_eff_cos": bool(v11_meta.get("extlib_r2_use_eff_cos", False)),
            "dedup_multi_v13": bool(v11_meta.get("extlib_r2_dedup_multi_v13", True)),
            "nm_ppm": float(v11_meta.get("extlib_r2_nm_ppm", 12.0)),
            "tol_da": float(v11_meta.get("extlib_r2_tol_da", 0.015)),
            "tol_ppm": float(v11_meta.get("extlib_r2_tol_ppm", 20.0)),
            "soft_min_cos": float(v11_meta.get("extlib_r2_soft_min_cos", 0.65)),
            "soft_min_peaks": int(v11_meta.get("extlib_r2_soft_min_peaks", 4)),
            "max_hits_per_mol": int(v11_meta.get("extlib_r2_max_hits_per_mol", 10)),
            "extlib_v4_relpath": str(v11_meta.get("extlib_v4_relpath", "")),
        }
        if extlib_r2_cfg:
            eff_extlib_cfg.update(dict(extlib_r2_cfg))
        eff_use_optb = bool(v11_meta.get("use_zerodilute_optb", False))
        eff_use_adduct_nm = (
            bool(use_adduct_neutral_mass)
            if use_adduct_neutral_mass is not None
            else bool(v11_meta.get("use_adduct_neutral_mass", False))
        )
        eff_use_selective_r1 = (
            bool(use_selective_r1)
            if use_selective_r1 is not None
            else bool(v11_meta.get("use_selective_r1", False))
        )
        eff_selective_r1_delta = (
            float(selective_r1_delta)
            if selective_r1_delta is not None
            else float(v11_meta.get("selective_r1_delta", math.log(2.0)))
        )
        eff_mask_sb_zeros = bool(v11_meta.get("mask_stageb_zero_sentinels", False))
        eff_optb_sb_base_plus_novel = bool(v11_meta.get("optb_stageb_base_plus_novel", False))
        eff_optb_clip_35_fiora = bool(v11_meta.get("optb_clip_35_fiora_finite", False))

        h2_bst, h3_bst = _load_boosters(art_dir, manifest)
        use_s2p = bool(manifest.get("use_s2pv1", False))
        s2p_no_w05 = bool(manifest.get("s2p_no_w05", False))
        use_p2s = bool(manifest.get("use_p2s_v2fd", False))
        p2s_tag = str(manifest.get("p2s_tag", "last"))
        use_bio5 = bool(manifest.get("use_bio5_c2", False))
        bio5_cols = list(manifest.get("bio5_cols") or ["pc_pop_log", "t1_bio_prior", "t1_log1p_refs", "t1_log1p_orgs", "t1_np_likeness"])
        strict_c2 = bool(manifest.get("strict_cell2", True))
        use_fp2 = bool(manifest.get("use_fpnet_pb2", False))
        use_stageb = bool(manifest.get("use_stageb_symm", False))
        use_m4k = bool(manifest.get("use_m4k_symm", False))
        use_dir2 = bool(manifest.get("use_dreams_isorank_v2", False))
        use_dir3 = bool(manifest.get("use_dreams_isorank_v3", False))
        use_dir4 = bool(manifest.get("use_dreams_isorank_v4", False))
        dir4_tag = str(manifest.get("dir4_tag") or v11_meta.get("dir4_tag") or "last_ema")
        scheme1_cfg = list(manifest.get("scheme1_models") or [])
        use_pl16 = bool(manifest.get("use_pl16", False))
        pl16_cols = list(manifest.get("pl16_cols") or [])
        pl16_w = np.asarray(manifest.get("pl16_weights") or [], dtype=np.float64)
        if use_pl16:
            assert len(pl16_cols) > 0 and len(pl16_cols) == len(pl16_w), f"Invalid pl16 manifest spec: {len(pl16_cols)} vs {len(pl16_w)}"

        manifest2, h2_bst2, h3_bst2, pl16_cols2, pl16_w2 = None, None, None, [], np.zeros(0, dtype=np.float64)
        eff_sec_gate_shift = float(eff_gate_shift)
        eff_sec_w05_top_k: int | None = None
        eff_sec_w05_tail_mode = "mask_zero"
        if secondary_arm_subdir:
            art_dir2 = next(
                (p for p in (
                    v8_dir / "v11_deploy_artifacts" / secondary_arm_subdir,
                    v8_dir / "v11_fallbacks" / secondary_arm_subdir,
                    v8_dir / "v10_deploy_artifacts" / secondary_arm_subdir,
                    v8_dir / "v9_deploy_artifacts" / secondary_arm_subdir,
                    v8_dir / "v8_deploy_artifacts" / secondary_arm_subdir,
                ) if p.is_dir()),
                v8_dir / "v8_deploy_artifacts" / secondary_arm_subdir,
            )
            manifest2 = json.loads((art_dir2 / "v8_manifest.json").read_text())
            v11_meta2, _ = _load_v11_meta(art_dir2, None)
            if secondary_gate_shift is not None:
                eff_sec_gate_shift = float(secondary_gate_shift)
            elif v11_meta.get("secondary_gate_shift") is not None:
                eff_sec_gate_shift = float(v11_meta["secondary_gate_shift"])
            elif v11_meta2.get("gate_shift") is not None:
                eff_sec_gate_shift = float(v11_meta2["gate_shift"])
            else:
                eff_sec_gate_shift = float(eff_gate_shift)
            if secondary_s2p_w05_top_k is not None:
                eff_sec_w05_top_k = int(secondary_s2p_w05_top_k) if int(secondary_s2p_w05_top_k) > 0 else None
            elif v11_meta.get("secondary_s2p_w05_top_k") is not None:
                _sk = int(v11_meta["secondary_s2p_w05_top_k"])
                eff_sec_w05_top_k = _sk if _sk > 0 else None
            elif v11_meta2.get("s2p_w05_top_k") is not None:
                _sk = int(v11_meta2["s2p_w05_top_k"])
                eff_sec_w05_top_k = _sk if _sk > 0 else None
            else:
                eff_sec_w05_top_k = None
            if secondary_w05_tail_mode is not None:
                eff_sec_w05_tail_mode = str(secondary_w05_tail_mode)
            elif v11_meta.get("secondary_w05_tail_mode") is not None:
                eff_sec_w05_tail_mode = str(v11_meta["secondary_w05_tail_mode"])
            else:
                eff_sec_w05_tail_mode = str(v11_meta2.get("s2p_w05_tail_mode", "mask_zero"))
            h2_bst2, h3_bst2 = _load_boosters(art_dir2, manifest2)
            if bool(manifest2.get("use_pl16", False)):
                pl16_cols2 = list(manifest2.get("pl16_cols") or [])
                pl16_w2 = np.asarray(manifest2.get("pl16_weights") or [], dtype=np.float64)
                assert len(pl16_cols2) > 0 and len(pl16_cols2) == len(pl16_w2)

        def _pick_dir(cands: list[Path | None], glob_pat: str, label: str) -> Path:
            for c in cands:
                if c is not None and c.is_dir() and len(list(c.glob(glob_pat))) >= 5:
                    return c
            raise AssertionError(f"Missing 5-fold {label} ckpts ({glob_pat}) in {[str(x) for x in cands if x]}")

        pkpb_use = _pick_dir(
            [
                Path(os.environ["CASMI_PKPB_DIR"]) if os.environ.get("CASMI_PKPB_DIR") else None,
                Path("/tmp/clean7_assets/peakfp_pb_v1"),
                code_dir / "peakfp_pb_v1",
                v8_dir / "peakfp_pb_v1_clean4",
                pkpb_dir,
            ],
            "clean_peakfp_pb_v1_fold[0-4]_best_fp16.pt",
            "CleanPeakFP-PB-v1",
        )
        dreams_use = _pick_dir(
            [
                Path(os.environ["CASMI_DREAMS_V1_DIR"]) if os.environ.get("CASMI_DREAMS_V1_DIR") else None,
                Path("/tmp/clean7_assets/dreams_v1"),
                code_dir / "dreams_v1",
                v8_dir / "dreams_v1_clean4",
            ],
            "clean_dreams_v1_fold[0-4]_best_fp16.pt",
            "CleanDreaMS-v1",
        )
        fpnet_pb2_dir = None
        if use_fp2:
            fpnet_pb2_dir = _pick_dir(
                [
                    Path(os.environ["CASMI_FPNET_PB2_DIR"]) if os.environ.get("CASMI_FPNET_PB2_DIR") else None,
                    Path("/tmp/clean7_assets/fpnet_pb_v2"),
                    code_dir / "fpnet_pb_v2",
                    v8_dir / "fpnet_pb_v2_clean4",
                    _find_input(*fpnet_pb2_ds_slug.split("/")) if fpnet_pb2_ds_slug else None,
                ],
                "clean_fpnet_pb_v2_fold[0-4]_best_fp16.pt",
                "CleanFPNet-PB-v2",
            )
        fiora_use = _pick_dir(
            [
                Path(os.environ["CASMI_FIORA_V2_DIR"]) if os.environ.get("CASMI_FIORA_V2_DIR") else None,
                Path("/tmp/clean7_assets/fiora_v2"),
                code_dir / "fiora_v2",
            ],
            "fiora_v2_fold[0-4]_best_fp16.pt",
            "FIORA-v2",
        )
        cfp4k_use, pkfp2_use, dir2_use, dir3_use, dir4_use = None, None, None, None, None
        if use_dir2:
            dir2_use = _pick_dir(
                [
                    Path(os.environ["CASMI_DIR2_DIR"]) if os.environ.get("CASMI_DIR2_DIR") else None,
                    v8_dir / "dreams_isorank_v2_clean4",
                    code_dir / "dreams_isorank_v2_clean4",
                ],
                "dreams_isorank_v2_fold[0-4]_best_fp16.pt",
                "DreaMS-IsoRank-v2",
            )
        if use_dir4:
            dir4_use = _pick_dir(
                [
                    Path(os.environ["CASMI_DIR4_DIR"]) if os.environ.get("CASMI_DIR4_DIR") else None,
                    v8_dir / "dreams_isorank_v4_np_clean4",
                    code_dir / "dreams_isorank_v4_np_clean4",
                ],
                f"dreams_isorank_v4_np_fold[0-4]_{dir4_tag}_fp16.pt",
                f"DreaMS-IsoRank-v4-NP({dir4_tag})",
            )
        if use_dir3:
            dir3_use = _pick_dir(
                [
                    Path(os.environ["CASMI_DIR3_DIR"]) if os.environ.get("CASMI_DIR3_DIR") else None,
                    v8_dir / "dreams_isorank_v3_clean4",
                    code_dir / "dreams_isorank_v3_clean4",
                ],
                "dreams_isorank_v3_fold[0-4]_best_fp16.pt",
                "DreaMS-IsoRank-v3-RingCut",
            )
        if use_m4k:
            cfp4k_use = _pick_dir(
                [
                    Path(os.environ["CASMI_CFP4K_DIR"]) if os.environ.get("CASMI_CFP4K_DIR") else None,
                    Path("/tmp/clean7_assets/clean_fp4096"),
                    code_dir / "clean_fp4096",
                ],
                "clean_fp4096_fold[0-4]_fp16.pt",
                "CleanFP-4096-v3",
            )
            pkfp2_use = _pick_dir(
                [
                    Path(os.environ["CASMI_PKFP2_DIR"]) if os.environ.get("CASMI_PKFP2_DIR") else None,
                    Path("/tmp/clean7_assets/clean_peakfp"),
                    code_dir / "clean_peakfp",
                ],
                "clean_peakfp_fold[0-4]_best_fp16.pt",
                "CleanPeakFP-v2",
            )

        # Locate competition test.parquet
        test_pq = None
        for cand in (
            Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet"),
            Path("/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet"),
        ):
            if cand.is_file():
                test_pq = cand
                break
        if test_pq is None:
            found = list(Path("/kaggle/input").rglob("test.parquet"))
            assert found, "Could not locate test.parquet"
            test_pq = found[0]

        # Read pre-v8 submission (exact 2-col molecule_id,smiles semicolon-delimited format!)
        with bak_p.open(newline="", encoding="utf-8") as fh:
            rows_v4 = [r for r in csv.reader(fh) if r]
        header = rows_v4[0]
        assert header == ["molecule_id", "smiles"], f"Unexpected submission.csv header: {header}"
        roster = [r[0].strip() for r in rows_v4[1:]]
        raw_v4_str = {r[0].strip(): r[1] for r in rows_v4[1:]}
        sub_v4_map = {r[0].strip(): [s.strip() for s in r[1].split(";") if s.strip()] for r in rows_v4[1:]}

        sub_his_map = dict(sub_v4_map)
        if his_p.is_file():
            with his_p.open(newline="", encoding="utf-8") as fh:
                rh = [r for r in csv.reader(fh) if r]
            if len(rh) > 1 and len(rh[0]) >= 2:
                sub_his_map = {r[0].strip(): [s.strip() for s in r[1].split(";") if s.strip()] for r in rh[1:]}

        pool_p = next((p for p in (Path("/kaggle/tmp/his_pool.parquet"), Path("/kaggle/working/his_pool.parquet")) if p.is_file()), None)
        assert pool_p is not None, "Missing his_pool.parquet from Cell 1"
        locked_ids: set[str] = set()
        for lock_p in (Path("/kaggle/tmp/locked_ids.json"), Path("/kaggle/working/locked_ids.json")):
            if lock_p.is_file() and lock_p.stat().st_size > 0:
                try:
                    lo_obj = json.loads(lock_p.read_text(encoding="utf-8"))
                    if isinstance(lo_obj, dict):
                        lo_obj = lo_obj.get("locked_ids") or lo_obj.get("hard_owner_mids") or []
                    if isinstance(lo_obj, list):
                        locked_ids.update(str(x).strip() for x in lo_obj if str(x).strip())
                except Exception:
                    pass
        pdf = pd.read_parquet(pool_p)
        pdf["molecule_id"] = pdf["molecule_id"].astype(str)
        if "hard_locked" in pdf.columns:
            hl_col = pdf["hard_locked"]
            hl_mask = hl_col.fillna(False).to_numpy(bool) if hl_col.dtype == bool else np.asarray([str(v).strip().lower() in ("1", "true", "yes") for v in hl_col.tolist()], dtype=bool)
            locked_ids.update(pdf.loc[hl_mask, "molecule_id"].tolist())
        if "train_c1_max_cos" in pdf.columns and "train_c1_max_cos_m2" in pdf.columns:
            tc_v = pd.to_numeric(pdf["train_c1_max_cos"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            tm_v = pd.to_numeric(pdf["train_c1_max_cos_m2"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            locked_ids.update(pdf.loc[(tc_v >= 0.95) & (tm_v >= 0.03), "molecule_id"].tolist())
        sig_map = v4.signals_of(pool_p, score_scale="raw", locked_ids=locked_ids)
        score_col = "final_score" if "final_score" in pdf.columns else ("score" if "score" in pdf.columns else None)
        db_scores_by_m: dict[str, dict[str, float]] = {}
        bio5_by_m_smi: dict[str, dict[str, np.ndarray]] = {}
        bio5_by_m_vk: dict[str, dict[str, np.ndarray]] = {}
        sc_num = pd.to_numeric(pdf[score_col], errors="coerce").to_numpy(float) if score_col else None

        def _extract_bio5_maps(cols_b5: list[str]) -> bool:
            if not score_col or sc_num is None:
                return False
            missing_b5 = [c for c in cols_b5 if c not in pdf.columns]
            if missing_b5:
                return False
            bio5_by_m_smi.clear()
            bio5_by_m_vk.clear()
            vk_col_pdf = "v13_key" if "v13_key" in pdf.columns else ("inchikey14" if "inchikey14" in pdf.columns else None)
            b5_mat_all = np.column_stack([
                pd.to_numeric(pdf[c], errors="coerce").fillna(0.0).to_numpy(np.float64)
                for c in cols_b5
            ])
            ord_pdf = np.argsort(-np.nan_to_num(sc_num, nan=-1e9), kind="stable")
            mids_p = pdf["molecule_id"].to_numpy()
            smis_p = pdf["smiles"].astype(str).to_numpy()
            vks_p = pdf[vk_col_pdf].astype(str).to_numpy() if vk_col_pdf else None
            for idx_p in ord_pdf:
                m_i = str(mids_p[idx_p])
                s_i = str(smis_p[idx_p])
                row_b = b5_mat_all[idx_p]
                bio5_by_m_smi.setdefault(m_i, {}).setdefault(s_i, row_b)
                if vks_p is not None:
                    bio5_by_m_vk.setdefault(m_i, {}).setdefault(str(vks_p[idx_p]), row_b)
            return True

        if score_col and sc_num is not None:
            for m, s, v in zip(pdf["molecule_id"], pdf["smiles"].astype(str), sc_num):
                if not np.isfinite(v):
                    continue
                d = db_scores_by_m.setdefault(m, {})
                if v > d.get(s, -1e9):
                    d[s] = float(v)
            if use_bio5:
                ok_b5 = _extract_bio5_maps(bio5_cols)
                assert ok_b5, f"Missing Bio5 columns in his_pool.parquet: {[c for c in bio5_cols if c not in pdf.columns]}"

        # Parse test.parquet spectra once BEFORE parsing 316M JSONs so expected_acqs matches Cell 2 strictly (Round-8 P1.13)
        qdf = pd.read_parquet(test_pq)
        qdf["molecule_id"] = qdf["molecule_id"].astype(str)
        expected_acqs_by_m: dict[str, int] = dict(Counter(qdf["molecule_id"].tolist()))
        raw_specs: dict[str, list[dict]] = {m: [] for m in roster}
        pol_meta: dict[str, tuple[float, float, float, float]] = {}
        masses: dict[str, float] = {m: 350.0 for m in roster}
        for r in qdf.itertuples(index=False):
            m = str(r.molecule_id)
            if m not in raw_specs:
                continue
            ad_s = str(getattr(r, "adduct", "") or "")
            md_s = str(getattr(r, "ionization_mode", "") or "")
            aid = vc.encode_adduct_str(ad_s, md_s)
            md = vc.MODE_NEG if (md_s.strip().lower().startswith("neg") or ad_s.strip().endswith("-")) else vc.MODE_POS
            mz = np.asarray(r.ms2_mzs, dtype=np.float32)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
            pmz = float(r.precursor_mz)
            if hasattr(r, "mono_mass") and np.isfinite(float(r.mono_mass)):
                masses[m] = float(r.mono_mass)
            elif masses[m] == 350.0 and np.isfinite(pmz):
                masses[m] = max(50.0, pmz - 1.007276 if md == vc.MODE_POS else pmz + 1.007276)
            if mz.size > 0 and it.size > 0:
                raw_specs[m].append({
                    "mz": mz, "it": it, "prec_mz": pmz, "adduct_id": int(aid), "mode": int(md),
                    "adduct": ad_s, "ionization_mode": md_s, "ce_ev": -1.0, "is_ramp": False,
                })
        for m in roster:
            mds = {sp_i["mode"] for sp_i in raw_specs[m]}
            is_pos = 1.0 if vc.MODE_POS in mds else 0.0
            is_neg = 1.0 if vc.MODE_NEG in mds else 0.0
            pol_meta[m] = (is_pos, is_neg, 1.0 if (is_pos and is_neg) else 0.0, float(len(raw_specs[m])))
        if eff_use_adduct_nm:
            try:
                masses = infer_adduct_median_neutral_mass(qdf, roster, vc)
            except Exception as _nm_exc:
                print(f"[v11-Cell3 WARN] Adduct-aware neutral mass failed ({type(_nm_exc).__name__}); keeping legacy fallback", flush=True)

        # Read Cell-2 fusion artifacts from /kaggle/tmp/fusion!
        fwork = Path("/kaggle/tmp/fusion")
        b_l11: dict[str, list[str]] = {}
        b_big: dict[str, list[str]] = {}
        sc_fm: dict[str, dict[str, tuple[float, float]]] = {}
        if fwork.is_dir():
            for fp in sorted(fwork.glob("bprime-*.csv")):
                part_o, _ = v4.load_rescored_bprime(fp.with_suffix(""), require_pool=True)
                for m, lst in part_o.items():
                    b_l11[str(m)] = list(lst)[:24]
            for fp in sorted(fwork.glob("bigdec-*.json")):
                try:
                    raw_b = json.loads(fp.read_text()).get("molecules") or {}
                    for m, val in raw_b.items():
                        lst = [s for s in ((val or {}).get("ranked_both") or []) if s]
                        if lst:
                            b_big[str(m)] = lst[:24]
                except Exception:
                    pass
            # Blend union scores (DB + long11 top-10 + big300i top-12) with strict expected_acqs parity vs Cell 2
            for sp in sorted(fwork.glob("blend-*.scored.json")):
                pp = sp.with_name(sp.name.replace(".scored.json", ".pool.json"))
                if not pp.is_file():
                    continue
                try:
                    pobj = json.loads(pp.read_text())
                    if isinstance(pobj, dict) and "molecules" in pobj and isinstance(pobj["molecules"], dict):
                        pobj = pobj["molecules"]
                    sobj = json.loads(sp.read_text()).get("molecules") or {}
                    for m, pent in pobj.items():
                        mp, _ = v4.parse_blend_scores_strict(
                            pent, sobj.get(m), expected_acqs=expected_acqs_by_m.get(str(m))
                        )
                        if mp:
                            dst = sc_fm.setdefault(str(m), {})
                            for smi, pair in mp.items():
                                dst.setdefault(smi, (float(pair[0]), float(pair[1])))
                except Exception:
                    pass
            # Also fill any extra long11 beam candidates (ranks 11..24) from bprime-*.csv.rescored.json for free!
            for sp in sorted(fwork.glob("bprime-*.csv.rescored.json")):
                pp = sp.with_name(sp.name.replace(".rescored.json", ".rescore-pool.json"))
                if not pp.is_file():
                    continue
                try:
                    pobj = json.loads(pp.read_text())
                    if isinstance(pobj, dict) and "molecules" in pobj and isinstance(pobj["molecules"], dict):
                        pobj = pobj["molecules"]
                    sobj = json.loads(sp.read_text()).get("molecules") or {}
                    for m, pent in pobj.items():
                        mp, _ = v4.parse_blend_scores_strict(
                            pent, sobj.get(m), expected_acqs=expected_acqs_by_m.get(str(m))
                        )
                        if mp:
                            dst = sc_fm.setdefault(str(m), {})
                            for smi, pair in mp.items():
                                dst.setdefault(smi, (float(pair[0]), float(pair[1])))
                except Exception:
                    pass

        scored_mids = set(pdf["molecule_id"].tolist())
        unlocked = [
            m for m in roster
            if (m in scored_mids) and (not bool((sig_map.get(m) or {}).get("lock", False))) and (m not in locked_ids)
        ]
        completed_stages: set[str] = set()

        # 1. 5-fold Pure-Bayes 6311 encoders (2-GPU LPT sharded when >=2 GPUs!)
        _check_deadline(deadline_ts, "stage1:pb6311")
        t_pb = time.perf_counter()
        if unlocked:
            per_fam_pb, pb_info = _score_pb6311_2gpu(
                pb_inf, raw_specs, unlocked, vc,
                pkpb_dir=pkpb_use,
                fpnet_pb2_dir=fpnet_pb2_dir,
                dreams_dir=dreams_use,
                tag="best",
                batch_size=64,
                deadline_ts=deadline_ts,
            )
            z_pk = per_fam_pb.get("pkpb") or {}
            z_dr = per_fam_pb.get("dreams") or {}
            z_fp2 = (per_fam_pb.get("fpnet_pb2") or {}) if use_fp2 else {}
            assert z_pk and z_dr, f"Missing PB6311 predictions: info={pb_info}"
            if use_fp2:
                assert z_fp2, f"Missing CleanFPNet-PB-v2 predictions: info={pb_info}"
        else:
            z_pk, z_dr, z_fp2 = {}, {}, {}
        completed_stages.add("pb")
        dt_pb = time.perf_counter() - t_pb

        # 2. Build metric-key-deduplicated union per unlocked molecule + collect all unique SMILES
        mk_cache: dict[str, str] = {}
        def _kfn(s: str) -> str:
            if s not in mk_cache:
                mk_cache[s] = metric_key(s) or ""
            return mk_cache[s]

        unions: dict[str, dict[str, list[str]]] = {}
        h_l_by_m: dict[str, list[str]] = {}
        all_smis: set[str] = set()
        for m in unlocked:
            h_l_raw = sub_his_map.get(m, [])[:24]
            _db_pool_m = db_scores_by_m.get(m)
            # Round-9 P2.d + Round-10 P1-2: one authoritative DB-filtered list across Stages 2, 4, 5, and 6
            h_l = [s for s in h_l_raw if s in _db_pool_m] if _db_pool_m else list(h_l_raw)
            h_l_by_m[m] = h_l
            l11_l = b_l11.get(m, [])[:24]
            big_l = b_big.get(m, [])[:24]
            raw_u = list(dict.fromkeys(h_l + l11_l + big_l))
            by_k: dict[str, list[str]] = {}
            for s in raw_u:
                mk = _kfn(s)
                if mk:
                    by_k.setdefault(mk, []).append(s)
                    all_smis.add(s)
            unions[m] = by_k

        # 3. 5-fold FIORA-v2 scoring over all union candidates (2-GPU LPT sharded when >=2 GPUs!)
        _check_deadline(deadline_ts, "stage3:fiora_v2")
        t_fi = time.perf_counter()
        fiora_map: dict[tuple[str, str], float] = {}
        _fv = None
        if unlocked:
            import train_fiora_v2_bondcleave as _fv
            fiora_map = _score_fiora_2gpu(
                fiora_inf, _fv, fiora_use, raw_specs, unions, unlocked,
                max_specs=12, deadline_ts=deadline_ts,
            )
        completed_stages.add("fiora")
        dt_fi = time.perf_counter() - t_fi

        # 4. Featurize all union SMILES into FP6311 once + select exact representative SMILES per metric key
        smis_list = sorted(all_smis)
        fp_mat, fp_ok = _compute_fp6311_from_smiles(smis_list)
        smi_to_fp = {s: fp_mat[i].astype(np.float32) for i, s in enumerate(smis_list) if fp_ok[i]}

        rep_by_m: dict[str, list[tuple[str, str]]] = {}
        union_rows_rep: list[tuple[str, str]] = []
        for m in unlocked:
            by_k = unions.get(m) or {}
            if not by_k:
                continue
            h_l = h_l_by_m.get(m, [])
            db_rk_m = {s: i + 1 for i, s in enumerate(h_l)}
            sm_m = sc_fm.get(m, {})
            reps_m = []
            for mk, slist in by_k.items():
                bs = max(slist, key=lambda s: (s in smi_to_fp, (m, s) in fiora_map, s in sm_m, s in db_rk_m))
                reps_m.append((mk, bs))
                union_rows_rep.append((m, bs))
            rep_by_m[m] = reps_m

        # Single CPU `load_queries(test_pq)` prep shared across Stage 5 (S2P/P2S) AND Stage 5f (4x Scheme-1)!
        shared_fm_corpus: tuple[Any, list[str], dict[str, Any]] | None = None
        vocab_p_shared: Path | None = None
        if (use_s2p or use_p2s or scheme1_cfg) and pm9_dir:
            vocab_p_shared = next(pm9_dir.rglob("vocabulary.json"), None)
            if vocab_p_shared is not None:
                from casmi.spectrum_queries import load_queries as _load_fm_queries
                _v_obj = json.loads(vocab_p_shared.read_text())
                _c_obj, _q_ids = _load_fm_queries(str(test_pq), _v_obj, strict=False)
                shared_fm_corpus = (_c_obj, _q_ids, _v_obj)

        # Stages 5..5f: wrapped in a unified TimeoutError guard for graceful `fallback_manifest_dir` recovery!
        s2p_map: dict[tuple[str, str], tuple[float, float, float, float, float]] = {}
        p2s_map: dict[tuple[str, str], tuple[float, float, float]] = {}
        w05_allow_by_mol: dict[str, set[str]] | None = None
        gpu_w05_exact_by_mol: dict[str, set[str]] | None = None
        dt_s2p = 0.0
        sec_s2p_mask: dict[str, set[str]] = {}
        sec_w05_mask: dict[str, set[str]] | None = None
        sb_map: dict[tuple[str, str], np.ndarray] = {}
        m4k_map: dict[tuple[str, str], np.ndarray] = {}
        dir2_map: dict[tuple[str, str], float] = {}
        dir3_map: dict[tuple[str, str], float] = {}
        dir4_map: dict[tuple[str, str], float] = {}
        s1_maps: dict[str, dict[tuple[str, str], tuple[float, float, int, int]]] = {}
        dt_sb = dt_m4k = dt_dir2 = dt_dir3 = dt_dir4 = dt_s1 = 0.0
        sb_cache_stats: dict[str, Any] = {}
        applied_status = "applied"
        fallback_arm_used: str | None = None
        deadline_hit_stage: str | None = None
        s2p_lora_ckpts_saved: list[Path] | None = None
        resolved_s1_saved: list[tuple[str, Path]] | None = None
        extra_sb_sys_paths: list[str] = [
            ps for ps in (str(v8_dir), str(ov), str(ov / "dz_code"), str(fus_dir), str(fm_src_dir)) if Path(ps).is_dir()
        ]
        m4k_prob_maps: dict[str, Any] | None = {} if eff_use_optb else None

        u_df_union = (
            pd.DataFrame(union_rows_rep, columns=["molecule_id", "smiles"]).drop_duplicates().reset_index(drop=True)
            if union_rows_rep else pd.DataFrame(columns=["molecule_id", "smiles"])
        )

        # Inspect any fallback manifest's required Scheme-1 prefixes so we schedule them FIRST in Stage 5f
        fb_priority_s1: list[str] = []
        if fallback_manifest_dir:
            fb_raw = [fallback_manifest_dir] if isinstance(fallback_manifest_dir, (str, Path)) else list(fallback_manifest_dir)
            for item in fb_raw:
                p_fb = Path(str(item))
                cand_fb = p_fb if (p_fb / "v8_manifest.json").is_file() else next(
                    (
                        v8_dir / sr / str(item)
                        for sr in ("v11_deploy_artifacts", "v11_fallbacks", "v10_deploy_artifacts", "v9_deploy_artifacts", "v8_deploy_artifacts")
                        if (v8_dir / sr / str(item) / "v8_manifest.json").is_file()
                    ),
                    None,
                )
                if cand_fb is not None:
                    try:
                        for ent in (json.loads((cand_fb / "v8_manifest.json").read_text()).get("scheme1_models") or []):
                            pr_f = str(ent["prefix"])
                            if pr_f not in fb_priority_s1:
                                fb_priority_s1.append(pr_f)
                    except Exception:
                        pass

        try:
            # 5. Optional 5-fold FM-IsoRank-S2P (+ optional 5-fold FM-IsoRank-P2S-v2-FeatDrop on SAME 316M FM load!)
            if use_s2p or use_p2s:
                _check_deadline(deadline_ts, "stage5:s2p")
                t_s2p = time.perf_counter()
                v8_base_dir = _find_input("russcore", "casmi-clean-v8-assets-v1")
                s2p_dir = _pick_dir(
                    [
                        v8_dir / "fm_isorank_s2p_clean4",
                        code_dir / "fm_isorank_s2p_clean4",
                        (v8_base_dir / "fm_isorank_s2p_clean4") if v8_base_dir else None,
                    ],
                    "fm_isorank_s2p_fold[0-4]_best_fp16.pt",
                    "FM-IsoRank-S2P-v1",
                )
                lora_ckpts = sorted(s2p_dir.glob("fm_isorank_s2p_fold[0-4]_best_fp16.pt"))
                assert len(lora_ckpts) == 5, f"Expected 5 S2P LoRA ckpts, got {len(lora_ckpts)}"
                s2p_lora_ckpts_saved = list(lora_ckpts)
                p2s_lora_ckpts: list[Path] | None = None
                if use_p2s:
                    p2s_pat = f"fm_p2s_v2fd_fold[0-4]_{p2s_tag}_fp16.pt"
                    p2s_dir = _pick_dir(
                        [
                            Path(os.environ["CASMI_P2S_V2FD_DIR"]) if os.environ.get("CASMI_P2S_V2FD_DIR") else None,
                            v8_dir / "fm_isorank_p2s_v2fd_clean4",
                            code_dir / "fm_isorank_p2s_v2fd_clean4",
                        ],
                        p2s_pat,
                        f"FM-IsoRank-P2S-v2-FeatDrop({p2s_tag})",
                    )
                    p2s_lora_ckpts = sorted(p2s_dir.glob(p2s_pat))
                    assert len(p2s_lora_ckpts) == 5, f"Expected 5 P2S LoRA ckpts ({p2s_pat}), got {len(p2s_lora_ckpts)}"
                r316_ck = next((p for nm in ("ckpt.pt", "step-1050000.pt") for p in r316_dir.rglob(nm)), None)
                tchr_ck = next((p for nm in ("teacher.pt", "step-1200000.pt") for p in r316_dir.rglob(nm)), None)
                vocab_p = vocab_p_shared or next(pm9_dir.rglob("vocabulary.json"), None)
                assert r316_ck and tchr_ck and vocab_p, f"Missing r316/pm9 files: r316={r316_ck} tchr={tchr_ck} vocab={vocab_p}"

                # Select top-K + top-10 DB candidates per unlocked molecule (matching training distribution!)
                # Keep primary (`prim_w05_allow_by_mol`) and secondary (`sec_w05_mask`) w05 masks STRICTLY independent
                # while passing their union (`gpu_w05_allow_by_mol`) to GPU scoring!
                need_s2p: dict[str, set[str]] = {}
                prim_w05_allow_by_mol: dict[str, set[str]] | None = (
                    {} if (eff_w05_top_k is not None and eff_w05_top_k > 0 and (not s2p_no_w05)) else None
                )
                sec_needs_s2p = bool(manifest2 is not None and bool(manifest2.get("use_s2pv1", False)))
                sec_w05_mask: dict[str, set[str]] | None = (
                    {}
                    if (
                        sec_needs_s2p
                        and eff_sec_w05_top_k is not None
                        and eff_sec_w05_top_k > 0
                        and (not bool(manifest2.get("s2p_no_w05", False)))
                    )
                    else None
                )
                sec_wants_full_w05 = bool(
                    sec_needs_s2p
                    and eff_sec_w05_top_k is None
                    and (not bool(manifest2.get("s2p_no_w05", False)))
                )
                prim_wants_full_w05 = bool(prim_w05_allow_by_mol is None and (not s2p_no_w05))
                gpu_w05_allow_by_mol: dict[str, set[str]] | None = (
                    None if (prim_wants_full_w05 or sec_wants_full_w05) else {}
                )
                for m in unlocked:
                    by_k = unions[m]
                    if not by_k:
                        continue
                    h_l = h_l_by_m.get(m, [])
                    db_rk_m = {s: i + 1 for i, s in enumerate(h_l)}
                    sm_m = sc_fm.get(m, {})
                    db_sc_m = db_scores_by_m.get(m, {})
                    cands_k = []
                    for mk, slist in by_k.items():
                        bs = max(slist, key=lambda s: (s in smi_to_fp, (m, s) in fiora_map, s in sm_m, s in db_rk_m))
                        p2s_v = max((sm_m[s][0] for s in slist if s in sm_m), default=np.nan)
                        s2p_v = max((sm_m[s][1] for s in slist if s in sm_m), default=np.nan)
                        fi_v = max((fiora_map[(m, s)] for s in slist if (m, s) in fiora_map), default=np.nan)
                        drk = max((1.0 / db_rk_m[s] for s in slist if s in db_rk_m), default=0.0)
                        dsc = max((db_sc_m.get(s, 0.0) for s in slist if s in db_rk_m), default=0.0)
                        cands_k.append((bs, p2s_v, s2p_v, fi_v, drk, dsc))
                    p2z = _z(np.array([c[1] for c in cands_k]))
                    s2z = _z(np.array([c[2] for c in cands_k]))
                    fiz = _z(np.array([c[3] for c in cands_k]))
                    dsc_a = np.array([c[5] for c in cands_k], dtype=np.float64)
                    dsd = float(np.std(dsc_a))
                    dsz = np.clip((dsc_a - float(np.mean(dsc_a))) / dsd, -4.0, 4.0) if dsd > 1e-9 else np.zeros_like(dsc_a)
                    pr = p2z + 1.5 * s2z + fiz + 0.5 * dsz
                    head = np.argsort(-pr, kind="stable")[: min(s2p_top_k, len(cands_k))]
                    topd = np.argsort(-np.array([c[4] for c in cands_k]), kind="stable")[: min(10, len(cands_k))]
                    sel_indices = set(head.tolist()) | set(topd.tolist())
                    ss = need_s2p.setdefault(m, set())
                    for ii in sel_indices:
                        ss.add(cands_k[ii][0])
                    if prim_w05_allow_by_mol is not None:
                        keep_w05_idx = set(
                            np.argsort(-pr, kind="stable")[: min(int(eff_w05_top_k), len(cands_k))].tolist()
                        )
                        prim_w05_allow_by_mol[m] = {cands_k[ii][0] for ii in sel_indices if ii in keep_w05_idx}
                    if secondary_arm_subdir:
                        head2 = np.argsort(-pr, kind="stable")[: min(secondary_s2p_top_k, len(cands_k))]
                        sel2_indices = set(head2.tolist()) | set(topd.tolist())
                        ss2 = sec_s2p_mask.setdefault(m, set())
                        for ii in sel2_indices:
                            ss2.add(cands_k[ii][0])
                            ss.add(cands_k[ii][0])
                        if sec_w05_mask is not None:
                            keep2_idx = set(
                                np.argsort(-pr, kind="stable")[: min(int(eff_sec_w05_top_k), len(cands_k))].tolist()
                            )
                            sec_w05_mask[m] = {cands_k[ii][0] for ii in sel2_indices if ii in keep2_idx}
                    if gpu_w05_allow_by_mol is not None:
                        u_w05: set[str] = set()
                        if prim_w05_allow_by_mol is not None:
                            u_w05 |= prim_w05_allow_by_mol.get(m, set())
                        if sec_w05_mask is not None:
                            u_w05 |= sec_w05_mask.get(m, set())
                        gpu_w05_allow_by_mol[m] = u_w05
                w05_allow_by_mol = prim_w05_allow_by_mol

                # Precompute S2P RDKit/token text_cache ONCE on CPU before spawning 2 GPU threads
                from casmi import spectrum_likelihood as _sl_s2p, tokens2 as _t2_s2p
                s2p_text_cache: dict[str, tuple[str | None, float | None]] = {}
                for smi in sorted({s for ss_m in need_s2p.values() for s in ss_m}):
                    mol = Chem.MolFromSmiles(smi)
                    flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else ""
                    txt = _sl_s2p.structure_text(flat, "smiles:formula") if flat else None
                    mass = _sl_s2p.neutral_mass_of(txt) if txt else None
                    if not txt or _t2_s2p.structure_tokens(txt) is None or mass is None:
                        txt, mass = None, None
                    s2p_text_cache[smi] = (txt, mass)

                n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
                fm_compute_w05 = bool((not s2p_no_w05) or sec_wants_full_w05 or (sec_w05_mask is not None))
                # Track exact GPU-computed w05 sets so deadline fallback NEVER promotes midpoint approximations (Round-8 P1.12).
                if not fm_compute_w05:
                    gpu_w05_exact_by_mol = {}
                elif gpu_w05_allow_by_mol is None:
                    gpu_w05_exact_by_mol = None
                else:
                    gpu_w05_exact_by_mol = {km: set(vs) for km, vs in gpu_w05_allow_by_mol.items()}
                fm_kw = dict(
                    max_acq=6,
                    compute_w05=fm_compute_w05,
                    w05_allow_by_mol=gpu_w05_allow_by_mol,
                    tokens_per_pass=int(s2p_tokens_per_pass),
                    max_batch=int(s2p_max_batch),
                    p2s_lora_ckpts=p2s_lora_ckpts,
                    p2s_max_acq=3,
                    masses_fallback=masses,
                    deadline_ts=deadline_ts,
                    preloaded_corpus=shared_fm_corpus,
                    text_cache=s2p_text_cache,
                )
                try:
                    if n_gpus >= 2 and len(need_s2p) >= 2:
                        # LPT load balance by len(need_s2p[m]) * min(6, n_acq[m])
                        lpt_s2p = [
                            (m, float(len(ss_m)) * float(min(6, max(1, int(pol_meta[m][3])))))
                            for m, ss_m in need_s2p.items()
                        ]
                        b0, b1 = _lpt_balance_2way(lpt_s2p)
                        m0 = {m: need_s2p[m] for m in b0}
                        m1 = {m: need_s2p[m] for m in b1}
                        with ThreadPoolExecutor(max_workers=2) as ex:
                            f0 = ex.submit(_score_s2p_5fold_gpu, r316_ck, tchr_ck, vocab_p, lora_ckpts, test_pq, m0, fm_src_dir, device_str="cuda:0", **fm_kw)
                            f1 = ex.submit(_score_s2p_5fold_gpu, r316_ck, tchr_ck, vocab_p, lora_ckpts, test_pq, m1, fm_src_dir, device_str="cuda:1", **fm_kw)
                            s0, p0 = f0.result()
                            s1, p1 = f1.result()
                            s2p_map.update(s0); s2p_map.update(s1)
                            p2s_map.update(p0); p2s_map.update(p1)
                    else:
                        s2p_map, p2s_map = _score_s2p_5fold_gpu(r316_ck, tchr_ck, vocab_p, lora_ckpts, test_pq, need_s2p, fm_src_dir, device_str="cuda:0", **fm_kw)
                finally:
                    dt_s2p = time.perf_counter() - t_s2p
                if use_s2p:
                    completed_stages.add("s2p")
                if use_p2s:
                    completed_stages.add("p2s")

            # 5b. Optional symmetric 7-family Stage-A/B scoring over full union (with verified Cell-1 pairwise DB reuse!)
            if use_stageb and len(u_df_union) > 0:
                _check_deadline(deadline_ts, "stage5b:stageb")
                t_sb = time.perf_counter()
                sb_cache_df = None
                if stageb_reuse_his_pool:
                    sb_cache_df, sb_cache_stats = extract_his_pool_stageb_cache(pdf, u_df_union)
                extra_sp = [ps for ps in (str(v8_dir), str(ov), str(ov / "dz_code"), str(fus_dir), str(fm_src_dir)) if Path(ps).is_dir()]
                sb_map = _score_stageb_symm_5fold(
                    u_df_union, test_pq, extra_sp,
                    require_5f=True, deadline_ts=deadline_ts, cached_df=sb_cache_df,
                )
                completed_stages.add("stageb")
                dt_sb = time.perf_counter() - t_sb

            # 5c. Optional symmetric CleanFP-4096 v3 + CleanPeakFP-v2 scoring over full union (reusing smi_to_fp[:4096]!)
            if use_m4k and len(u_df_union) > 0:
                _check_deadline(deadline_ts, "stage5c:m4k")
                t_m4 = time.perf_counter()
                assert cfp4k_use is not None and pkfp2_use is not None
                m4k_map = _score_m4k_symm_5fold(
                    cfp4k_use, pkfp2_use, test_pq, u_df_union,
                    device_str=("cuda" if torch.cuda.is_available() else "cpu"),
                    smi_to_fp=smi_to_fp,
                    deadline_ts=deadline_ts,
                    out_prob_maps=m4k_prob_maps,
                )
                completed_stages.add("m4k")
                dt_m4k = time.perf_counter() - t_m4

            # 5d. Optional 5-fold DreaMS-IsoRank-v2 + optional v4-NP (shared frozen CleanDreaMS-v1 backbone = 0.0s extra backbone!)
            if (use_dir2 or use_dir4) and rep_by_m:
                _check_deadline(deadline_ts, "stage5d:dir2_dir4" if use_dir4 else "stage5d:dir2")
                t_d2 = time.perf_counter()
                if use_dir4:
                    dir2_map, dir4_map = _score_dir2_dir4_shared_2gpu(
                        dreams_use,
                        (dir2_use if use_dir2 else None),
                        dir4_use,
                        raw_specs, rep_by_m, smi_to_fp, vc,
                        folds=(0, 1, 2, 3, 4), dir4_tag=dir4_tag, deadline_ts=deadline_ts,
                    )
                    if use_dir2:
                        completed_stages.add("dir2")
                    completed_stages.add("dir4")
                    dt_dir2 = time.perf_counter() - t_d2
                    dt_dir4 = dt_dir2
                else:
                    import clean_dreams_isorank_v2_infer as dir2_inf
                    assert dir2_use is not None
                    dir2_map = _score_dir_ensemble_2gpu(
                        dir2_inf.score_dreams_isorank_v2_ensemble,
                        dreams_use, dir2_use, raw_specs, rep_by_m, smi_to_fp, vc,
                        folds=(0, 1, 2, 3, 4), deadline_ts=deadline_ts, stage_name="dir2",
                    )
                    completed_stages.add("dir2")
                    dt_dir2 = time.perf_counter() - t_d2

            # 5e. Optional 5-fold DreaMS-IsoRank-v3-RingCut (2-GPU LPT sharded when >=2 GPUs!)
            if use_dir3 and rep_by_m:
                _check_deadline(deadline_ts, "stage5e:dir3")
                t_d3 = time.perf_counter()
                import clean_dreams_isorank_v3_infer as dir3_inf
                assert dir3_use is not None
                dir3_map = _score_dir_ensemble_2gpu(
                    dir3_inf.score_dreams_isorank_v3_ensemble,
                    dreams_use, dir3_use, raw_specs, rep_by_m, smi_to_fp, vc,
                    folds=(0, 1, 2, 3, 4), deadline_ts=deadline_ts, stage_name="dir3",
                )
                completed_stages.add("dir3")
                dt_dir3 = time.perf_counter() - t_d3

            # 5f. Optional multi-FM Scheme-1 bidirectional union scoring (persistent 2-GPU batched, 1x load_queries!)
            if scheme1_cfg and rep_by_m:
                _check_deadline(deadline_ts, "stage5f:scheme1")
                t_s1 = time.perf_counter()
                vocab_p_s1 = vocab_p_shared or (next(pm9_dir.rglob("vocabulary.json"), None) if pm9_dir else None)
                assert vocab_p_s1 is not None, f"Missing vocabulary.json in {pm9_dir} for Scheme-1 scoring"
                resolved_s1 = _resolve_scheme1_specs(
                    scheme1_cfg,
                    v8_dir=v8_dir,
                    code_dir=code_dir,
                    r316_dir=r316_dir,
                    pm9_dir=pm9_dir,
                    fb_priority_s1=fb_priority_s1,
                )
                resolved_s1_saved = list(resolved_s1)
                try:
                    _score_scheme1_models_2gpu(
                        resolved_s1, vocab_p_s1, test_pq, rep_by_m, fm_src_dir,
                        deadline_ts=deadline_ts,
                        preloaded_corpus=shared_fm_corpus,
                        mol_batch_size=int(scheme1_mol_batch_size),
                        out_acc=s1_maps,
                    )
                finally:
                    dt_s1 = time.perf_counter() - t_s1
        except TimeoutError as dl_exc:
            deadline_hit_stage = str(dl_exc)
            print(
                f"[v11-Cell3 DEADLINE] {dl_exc} | completed_stages={sorted(completed_stages)} "
                f"completed_s1={sorted(s1_maps.keys())}",
                flush=True,
            )
            # Check if a fallback manifest can run cleanly with already-completed families (e.g. 18-fam or 16-fam)
            fb_hit = _resolve_fallback_manifest(
                fallback_manifest_dir,
                v8_dir,
                completed_stages,
                set(s1_maps.keys()),
                has_fp2=bool(z_fp2),
                has_bio5=bool(bio5_by_m_smi or bio5_by_m_vk or (score_col and all(c in pdf.columns for c in bio5_cols))),
            )
            if fb_hit is None:
                raise
            fb_dir, fb_man = fb_hit
            if bool(fb_man.get("use_bio5_c2", False)) and not (bio5_by_m_smi or bio5_by_m_vk):
                fb_b5_cols = list(fb_man.get("bio5_cols") or bio5_cols)
                if not _extract_bio5_maps(fb_b5_cols):
                    raise
            h2_bst, h3_bst = _load_boosters(fb_dir, fb_man)
            art_dir = fb_dir
            manifest = fb_man
            manifest2, h2_bst2, h3_bst2 = None, None, None
            # Reload arm-local v11_meta.json for the fallback arm (None for v8d/v8b -> clean defaults!)
            fb_v11_meta, fb_meta_p = _load_v11_meta(fb_dir, None)
            v11_meta, v11_meta_path = fb_v11_meta, fb_meta_p
            # Round-10 3/3 consensus fix: always reset arm-coupled serving flags & shift to fallback arm's own meta!
            meta_gs = fb_v11_meta.get("gate_shift")
            eff_gate_shift = float(meta_gs) if meta_gs is not None else 0.75
            eff_mask_sb_zeros = bool(fb_v11_meta.get("mask_stageb_zero_sentinels", False))
            eff_optb_sb_base_plus_novel = bool(fb_v11_meta.get("optb_stageb_base_plus_novel", False))
            eff_optb_clip_35_fiora = bool(fb_v11_meta.get("optb_clip_35_fiora_finite", False))
            eff_use_keep1_ertl_np = bool(fb_v11_meta.get("use_keep1_ertl_np", False))
            eff_ertl_np_alpha = float(fb_v11_meta.get("ertl_np_alpha", 0.10))
            eff_ertl_np_clip = float(fb_v11_meta.get("ertl_np_clip_val", 4.0))
            if s2p_w05_tail_mode is None:
                eff_w05_tail_mode = str(fb_v11_meta.get("s2p_w05_tail_mode", "mask_zero"))
            # On fallback (e.g. v8d/v8b), honor fallback arm's native w05_top_k while NEVER promoting
            # uncomputed midpoint w05 approximations (`0.5*(ref+full)`) to exact w05 features (Round-8 P1.12).
            _fb_kw = fb_v11_meta.get("s2p_w05_top_k")
            eff_w05_top_k = int(_fb_kw) if (_fb_kw is not None and int(_fb_kw) > 0) else None
            if eff_w05_top_k is None:
                w05_allow_by_mol = gpu_w05_exact_by_mol
                if gpu_w05_exact_by_mol is not None:
                    print(
                        "[v11-Cell3 FALLBACK] Retaining exact GPU w05 mask (no midpoint w05 promotion) for full-w05 fallback arm.",
                        flush=True,
                    )
            elif gpu_w05_exact_by_mol is not None:
                if w05_allow_by_mol is None:
                    w05_allow_by_mol = {km: set(vs) for km, vs in gpu_w05_exact_by_mol.items()}
                else:
                    w05_allow_by_mol = {
                        km: (set(w05_allow_by_mol.get(km, ())) & set(gpu_w05_exact_by_mol.get(km, ())))
                        for km in set(w05_allow_by_mol) | set(gpu_w05_exact_by_mol)
                    }
            if use_selective_r1 is None:
                eff_use_selective_r1 = bool(fb_v11_meta.get("use_selective_r1", False))
            if selective_r1_delta is None:
                eff_selective_r1_delta = float(fb_v11_meta.get("selective_r1_delta", math.log(2.0)))
            if use_keep1_npx is None:
                eff_use_keep1_npx = bool(fb_v11_meta.get("use_keep1_npx", False))
            if npx_alpha is None:
                eff_npx_alpha = float(fb_v11_meta.get("npx_alpha", 0.10))
            if use_keep1_extlib_r2_hedge is None:
                eff_use_keep1_extlib = bool(fb_v11_meta.get("use_keep1_extlib_r2_hedge", False))
            eff_extlib_cfg = {
                "cos_min": float(fb_v11_meta.get("extlib_r2_cos_min", 0.75)),
                "cos_max": float(fb_v11_meta.get("extlib_r2_cos_max", 0.90)),
                "min_peaks": int(fb_v11_meta.get("extlib_r2_min_peaks", 5)),
                "same_adduct_only": bool(fb_v11_meta.get("extlib_r2_same_adduct_only", True)),
                "min_ent": float(fb_v11_meta.get("extlib_r2_min_ent", 0.65)),
                "min_margin": float(fb_v11_meta.get("extlib_r2_min_margin", 0.0)),
                "use_eff_cos": bool(fb_v11_meta.get("extlib_r2_use_eff_cos", False)),
                "dedup_multi_v13": bool(fb_v11_meta.get("extlib_r2_dedup_multi_v13", True)),
                "nm_ppm": float(fb_v11_meta.get("extlib_r2_nm_ppm", 12.0)),
                "tol_da": float(fb_v11_meta.get("extlib_r2_tol_da", 0.015)),
                "tol_ppm": float(fb_v11_meta.get("extlib_r2_tol_ppm", 20.0)),
                "soft_min_cos": float(fb_v11_meta.get("extlib_r2_soft_min_cos", 0.65)),
                "soft_min_peaks": int(fb_v11_meta.get("extlib_r2_soft_min_peaks", 4)),
                "max_hits_per_mol": int(fb_v11_meta.get("extlib_r2_max_hits_per_mol", 10)),
                "extlib_v4_relpath": str(fb_v11_meta.get("extlib_v4_relpath", "")),
            }
            if extlib_r2_cfg:
                eff_extlib_cfg.update(dict(extlib_r2_cfg))
            use_s2p = bool(manifest.get("use_s2pv1", False))
            s2p_no_w05 = bool(manifest.get("s2p_no_w05", False))
            use_p2s = bool(manifest.get("use_p2s_v2fd", False))
            use_bio5 = bool(manifest.get("use_bio5_c2", False))
            bio5_cols = list(manifest.get("bio5_cols") or bio5_cols)
            strict_c2 = bool(manifest.get("strict_cell2", True))
            use_fp2 = bool(manifest.get("use_fpnet_pb2", False))
            use_stageb = bool(manifest.get("use_stageb_symm", False))
            use_m4k = bool(manifest.get("use_m4k_symm", False))
            use_dir2 = bool(manifest.get("use_dreams_isorank_v2", False))
            use_dir3 = bool(manifest.get("use_dreams_isorank_v3", False))
            use_dir4 = bool(manifest.get("use_dreams_isorank_v4", False))
            scheme1_cfg = list(manifest.get("scheme1_models") or [])
            use_pl16 = bool(manifest.get("use_pl16", False))
            pl16_cols = list(manifest.get("pl16_cols") or [])
            pl16_w = np.asarray(manifest.get("pl16_weights") or [], dtype=np.float64)
            applied_status = "applied_deadline_fallback"
            fallback_arm_used = str(manifest.get("arm") or fb_dir.name)
            print(
                f"[v11-Cell3 FALLBACK] Switching cleanly from {arm_subdir} -> {fallback_arm_used} "
                f"(s1_models={[e['prefix'] for e in scheme1_cfg]})",
                flush=True,
            )

        # 6. Score every unlocked molecule with v8/v9/v10/v11 Head_C2 + Head_C3 + Meta-Gate!
        # Preload base extra ensemble arms (if optb_ensemble_arms is configured and no secondary arm) so
        # base rankings retain the full 3-way ensemble + Selective R1 even if Option B times out or no-ops (P0.3).
        base_ens_primary_w = 1.0
        base_extra_ens_arms: list[dict[str, Any]] = []
        _optb_ens_specs = v11_meta.get("optb_ensemble_arms") if (fallback_arm_used is None and manifest2 is None) else None
        if _optb_ens_specs:
            _prim_nm = str(manifest.get("arm") or manifest.get("name") or "")
            _w_sum_b = 0.0
            _found_pb = False
            for _spi, _sp in enumerate(_optb_ens_specs):
                _anm = str(_sp["arm"])
                _wt = float(_sp["weight"])
                _w_sum_b += _wt
                if (not _found_pb) and (_spi == 0 or _anm == _prim_nm):
                    base_ens_primary_w = _wt
                    _found_pb = True
                else:
                    _ed = art_dir.parent / _anm
                    if _ed.is_dir() and (_ed / "v8_manifest.json").is_file():
                        _em = json.loads((_ed / "v8_manifest.json").read_text())
                        _eh2, _eh3 = _load_boosters(_ed, _em)
                        base_extra_ens_arms.append({
                            "arm_name": _anm,
                            "weight": _wt,
                            "manifest": _em,
                            "h2_bst": _eh2,
                            "h3_bst": _eh3,
                            "use_pl16": bool(_em.get("use_pl16", False)),
                            "pl16_cols": list(_em.get("pl16_cols") or []),
                            "pl16_w": np.asarray(_em.get("pl16_weights") or [], dtype=np.float64),
                        })
            if abs(_w_sum_b - 1.0) >= 1e-5 or (len(base_extra_ens_arms) + 1) != len(_optb_ens_specs):
                base_ens_primary_w = 1.0
                base_extra_ens_arms = []
        s1_expected_n_spec: dict[str, int] = {}
        if shared_fm_corpus is not None:
            _sc_corp, _sc_qids, _ = shared_fm_corpus
            for _qi, _qm in enumerate(_sc_qids):
                s1_expected_n_spec[str(_qm)] = len(list(_sc_corp.spectra_of(_qi)))
        unlocked_out_by_m: dict[str, list[str]] = {}
        unlocked_scores_by_m: dict[str, dict[str, float]] = {}
        optb_base_cache: dict[str, dict[str, Any]] | None = {} if (eff_use_optb and fallback_arm_used is None) else None
        n_changed, n_r1_changed, n_sel_r1_cell3, gate_ps = 0, 0, 0, []
        n_fm_pairs, n_fiora_pairs, n_s2p_pairs, n_p2s_pairs, n_sb_pairs, n_m4k_pairs, n_dir2_pairs, n_dir3_pairs, n_dir4_pairs, n_bio5_nonzero = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        for m in roster:
            if m not in unions or not unions[m]:
                continue
            by_k = unions[m]
            keys_u = list(by_k.keys())
            K = len(keys_u)
            db_sc_raw = db_scores_by_m.get(m, {})
            h_l = h_l_by_m.get(m, [])
            l11_l = b_l11.get(m, [])[:24]
            big_l = b_big.get(m, [])[:24]
            db_rk_map = {s: i + 1 for i, s in enumerate(h_l)}
            l11_rk_map = {s: i + 1 for i, s in enumerate(l11_l)}
            big_rk_map = {s: i + 1 for i, s in enumerate(big_l)}
            b5_smi_m = bio5_by_m_smi.get(m, {})
            b5_vk_m = bio5_by_m_vk.get(m, {})
            sm_m = sc_fm.get(m, {})

            in_db = np.zeros(K); in_l11 = np.zeros(K); in_big = np.zeros(K); n_dups = np.zeros(K)
            db_rk_inv = np.zeros(K); bm_rk_inv = np.zeros(K); db_sc = np.zeros(K)
            p2s = np.full(K, np.nan); s2p = np.full(K, np.nan); fiora_v = np.full(K, np.nan)
            B_mat = np.zeros((K, 6311), dtype=np.float32)
            rep_smis = []
            s2_lora = np.zeros(K); s2_del = np.zeros(K); s2_w05 = np.zeros(K); s2_dw05 = np.zeros(K)
            s2_val = np.zeros(K, dtype=bool)
            p2_lora = np.zeros(K); p2_del = np.zeros(K); p2_val = np.zeros(K, dtype=bool)
            bio5_mat = np.zeros((K, len(bio5_cols)), dtype=np.float64)

            for ki, mk in enumerate(keys_u):
                slist = by_k[mk]
                n_dups[ki] = float(len(slist))
                bs = max(slist, key=lambda s: (s in smi_to_fp, (m, s) in fiora_map, s in sm_m, s in db_rk_map))
                rep_smis.append(bs)
                if bs in smi_to_fp:
                    B_mat[ki] = smi_to_fp[bs]
                if (m, bs) in s2p_map:
                    s2_val[ki] = True
                    _, s2_lora[ki], s2_del[ki], s2_w05[ki], s2_dw05[ki] = s2p_map[(m, bs)]
                if (m, bs) in p2s_map:
                    p2_val[ki] = True
                    _, p2_lora[ki], p2_del[ki] = p2s_map[(m, bs)]
                for s in slist:
                    if s in db_rk_map:
                        in_db[ki] = 1.0
                        db_rk_inv[ki] = max(db_rk_inv[ki], 1.0 / db_rk_map[s])
                        db_sc[ki] = max(db_sc[ki], db_sc_raw.get(s, 0.0))
                if use_bio5 and in_db[ki] > 0.5:
                    if mk in b5_vk_m:
                        bio5_mat[ki] = b5_vk_m[mk]
                    else:
                        for s in slist:
                            if s in b5_smi_m:
                                bio5_mat[ki] = b5_smi_m[s]
                                break
                for s in slist:
                    if s in l11_rk_map:
                        in_l11[ki] = 1.0
                        bm_rk_inv[ki] = max(bm_rk_inv[ki], 1.0 / l11_rk_map[s])
                    if s in big_rk_map:
                        in_big[ki] = 1.0
                        bm_rk_inv[ki] = max(bm_rk_inv[ki], 1.0 / big_rk_map[s])
                    if s in sm_m:
                        t_v, f_v = sm_m[s]
                        if np.isfinite(t_v):
                            p2s[ki] = t_v if not np.isfinite(p2s[ki]) else max(p2s[ki], t_v)
                        if np.isfinite(f_v):
                            s2p[ki] = f_v if not np.isfinite(s2p[ki]) else max(s2p[ki], f_v)
                    if (m, s) in fiora_map:
                        fv = fiora_map[(m, s)]
                        fiora_v[ki] = fv if not np.isfinite(fiora_v[ki]) else max(fiora_v[ki], fv)

            n_fm_pairs += int(np.isfinite(p2s).sum())
            n_fiora_pairs += int(np.isfinite(fiora_v).sum())
            n_s2p_pairs += int(s2_val.sum())
            n_p2s_pairs += int(p2_val.sum())

            zp_v = z_pk.get(m, np.zeros(6311, dtype=np.float32))
            zd_v = z_dr.get(m, np.zeros(6311, dtype=np.float32))
            zf2_v = z_fp2.get(m) if use_fp2 else None
            z_ens_v = (zp_v + zd_v + zf2_v) / 3.0 if zf2_v is not None else 0.5 * (zp_v + zd_v)
            pb_pk = (B_mat @ zp_v).astype(np.float64)
            pb_dr = (B_mat @ zd_v).astype(np.float64)
            pb_ens = (B_mat @ z_ens_v).astype(np.float64)
            pb_fp2 = (B_mat @ zf2_v).astype(np.float64) if zf2_v is not None else np.zeros(K, dtype=np.float64)

            fm_p2s_z = _z(p2s); fm_s2p_z = _z(s2p); fm_dual_z = fm_p2s_z + 1.5 * fm_s2p_z
            fiora_z = _z(fiora_v); fiora_gap = _gap_max(fiora_v)
            pb_ens_z = _z(pb_ens)
            db_mask = in_db > 0.5; bm_mask = (in_l11 > 0.5) | (in_big > 0.5)
            idx_db1 = int(np.argmax(db_sc)) if db_mask.any() else -1
            idx_bm1 = int(np.argmax(np.where(bm_mask, fm_dual_z + fiora_z, -1e9))) if bm_mask.any() else -1
            disp = compute_disputed_and_cloud(B_mat, z_ens_v, fm_dual_z + fiora_z, idx_db1, idx_bm1)

            db_sorted = np.sort(db_sc[db_mask])[::-1] if db_mask.any() else np.array([0.0])
            q_db_ts = float(db_sorted[0]) if db_sorted.size else 0.0
            q_db_m12 = float(db_sorted[0] - db_sorted[1]) if db_sorted.size >= 2 else q_db_ts
            def _bmd(arr):
                bo = bm_mask & (~db_mask)
                v_db = float(np.nanmax(arr[db_mask])) if (db_mask.any() and np.isfinite(arr[db_mask]).any()) else 0.0
                v_bm = float(np.nanmax(arr[bo])) if (bo.any() and np.isfinite(arr[bo]).any()) else v_db
                return v_bm - v_db

            db_sd = float(np.std(db_sc))
            db_sc_z = np.clip((db_sc - float(np.mean(db_sc))) / db_sd, -4.0, 4.0) if db_sd > 1e-9 else np.zeros_like(db_sc)
            db_sc_gap = db_sc - (float(db_sc.max()) if db_sc.size else 0.0)
            _, is_neg, is_dual, n_acq = pol_meta[m]
            log_mass = float(np.log1p(masses[m]))

            feat_d = {
                "in_db": in_db.astype(np.float32), "in_l11": in_l11.astype(np.float32), "in_big": in_big.astype(np.float32),
                "n_sources": (in_db + in_l11 + in_big).astype(np.float32), "n_dups": np.log1p(n_dups).astype(np.float32),
                "db_rank_inv": db_rk_inv.astype(np.float32), "bm_rank_inv": bm_rk_inv.astype(np.float32),
                "db_score": db_sc.astype(np.float32), "db_score_z": db_sc_z.astype(np.float32),
                "db_score_gap": db_sc_gap.astype(np.float32), "db_in_and_top": (in_db * db_rk_inv).astype(np.float32),
                "fm_p2s_z": fm_p2s_z.astype(np.float32), "fm_p2s_gap": _gap_max(fm_p2s_z).astype(np.float32),
                "fm_s2p_z": fm_s2p_z.astype(np.float32), "fm_s2p_gap": _gap_max(fm_s2p_z).astype(np.float32),
                "fm_dual_z": fm_dual_z.astype(np.float32),
                "fiora_raw": np.nan_to_num(fiora_v, nan=0.0).astype(np.float32), "fiora_z": fiora_z.astype(np.float32),
                "fiora_gap": fiora_gap.astype(np.float32), "fiora_rk_inv": _rank_inv(np.nan_to_num(fiora_v, nan=-1e9)).astype(np.float32),
                "pb_pk_z": _z(pb_pk).astype(np.float32), "pb_dr_z": _z(pb_dr).astype(np.float32),
                "pb_ens_z": pb_ens_z.astype(np.float32), "pb_ens_gap": _gap_max(pb_ens_z).astype(np.float32),
                "pb_ens_rk_inv": _rank_inv(pb_ens).astype(np.float32), "pb_fp2_z": (_z(pb_fp2) if zf2_v is not None else np.zeros(K, dtype=np.float64)).astype(np.float32),
                "pb_disp_var_z": disp["pb_disp_var_z"].astype(np.float32), "pb_copeland_12": disp["pb_copeland_12"].astype(np.float32),
                "pb_min_win_5": disp["pb_min_win_5"].astype(np.float32), "pb_win_closest3": disp["pb_win_closest3"].astype(np.float32),
                "pb_disp_minus_raw": (disp["pb_disp_var_z"] - pb_ens_z).astype(np.float32), "pb_tani_max_rival": disp["tani_max_rival"].astype(np.float32),
                "tani_cloud": disp["tani_cloud"].astype(np.float32), "tani_db1": disp["tani_db1"].astype(np.float32), "tani_bm1": disp["tani_bm1"].astype(np.float32),
                "q_db_ts": np.full(K, q_db_ts, dtype=np.float32), "q_db_margin12": np.full(K, q_db_m12, dtype=np.float32),
                "q_fiora_bm_minus_db": np.full(K, _bmd(fiora_v), dtype=np.float32), "q_pb_bm_minus_db": np.full(K, _bmd(pb_ens_z), dtype=np.float32),
                "q_s2p_bm_minus_db": np.full(K, _bmd(fm_s2p_z), dtype=np.float32),
                "q_in_db_x_fiora_gap": (in_db * fiora_gap).astype(np.float32), "q_in_bm_x_fiora_gap": (bm_mask.astype(np.float64) * fiora_gap).astype(np.float32),
                "q_is_neg": np.full(K, is_neg, dtype=np.float32), "q_is_dual": np.full(K, is_dual, dtype=np.float32),
                "q_log_nacq": np.full(K, np.log1p(n_acq), dtype=np.float32), "q_log_mass": np.full(K, log_mass, dtype=np.float32),
            }
            if use_s2p:
                s2_w05_fin = s2_val & np.isfinite(s2_w05) & np.isfinite(s2_dw05)
                if w05_allow_by_mol is not None:
                    allow_w05_m = w05_allow_by_mol.get(m, ())
                    s2_val_w05 = np.array(
                        [bool(s2_w05_fin[ki] and (rep_smis[ki] in allow_w05_m)) for ki in range(K)],
                        dtype=bool,
                    )
                else:
                    s2_val_w05 = s2_w05_fin
                feat_d.update(
                    compute_s2p_w05_features(
                        s2_val, s2_val_w05, s2_lora, s2_del, s2_w05, s2_dw05,
                        tail_mode=eff_w05_tail_mode,
                    )
                )
            if use_stageb:
                sb_idx = {c: i for i, c in enumerate(STAGEB_RAW_COLS)}
                sb_mat = np.full((K, len(STAGEB_RAW_COLS)), np.nan, dtype=np.float64)
                for ki, bs in enumerate(rep_smis):
                    rv = sb_map.get((m, bs))
                    if rv is not None:
                        sb_mat[ki] = rv
                        n_sb_pairs += 1
                mb_raw = sb_mat[:, sb_idx["mist_bce"]]
                def _zg_sb(cnm: str):
                    v = sb_mat[:, sb_idx[cnm]]
                    fin = np.isfinite(v)
                    if eff_mask_sb_zeros:
                        # Round-9 P0: real mist_bce and sgpt_{total,dual} are strictly negative; 0.0 is unscored sentinel!
                        if cnm in ("mist_bce", "sgpt_total", "sgpt_dual"):
                            fin = fin & (v < -1e-9)
                        elif cnm == "mist_stan":
                            fin = fin & np.isfinite(mb_raw) & (mb_raw < -1e-9)
                    return _z_subset(np.where(fin, v, 0.0), fin, clip=4.0)
                fcf_z, fcf_g, _ = _zg_sb("fcf_phys_ll")
                mb_z, _, _ = _zg_sb("mist_bce")
                ms_z, _, _ = _zg_sb("mist_stan")
                fr_z, _, _ = _zg_sb("frnet_score")
                sw_z, _, _ = _zg_sb("sphr_wcos")
                st_z, st_g, _ = _zg_sb("sphr_total")
                se_z, _, _ = _zg_sb("sphr_ent")
                fl_z, fl_g, _ = _zg_sb("fsub_list")
                fs_z, _, _ = _zg_sb("fsub_sym")
                fm_z, _, _ = _zg_sb("fsub_match")
                gt_z, gt_g, _ = _zg_sb("sgpt_total")
                gd_z, _, _ = _zg_sb("sgpt_dual")
                gi_z, _, _ = _zg_sb("spgine_blend")
                m7_raw = (fcf_z + mb_z + fr_z + st_z + fl_z + gt_z + gi_z) / 7.0
                m7_z, m7_g, m7_rk = _z_subset(m7_raw.astype(np.float64), np.ones(K, dtype=bool), clip=4.0)
                feat_d.update({
                    "sb_fcf_phys_z": fcf_z, "sb_fcf_phys_gap": fcf_g,
                    "sb_mist_bce_z": mb_z, "sb_mist_stan_z": ms_z,
                    "sb_frnet_z": fr_z,
                    "sb_sphr_wcos_z": sw_z, "sb_sphr_tot_z": st_z, "sb_sphr_tot_gap": st_g, "sb_sphr_ent_z": se_z,
                    "sb_fsub_list_z": fl_z, "sb_fsub_list_gap": fl_g, "sb_fsub_sym_z": fs_z, "sb_fsub_match_z": fm_z,
                    "sb_sgpt_tot_z": gt_z, "sb_sgpt_tot_gap": gt_g, "sb_sgpt_dual_z": gd_z,
                    "sb_spgine_z": gi_z,
                    "sb_mean7_z": m7_z, "sb_mean7_gap": m7_g, "sb_mean7_rk_inv": m7_rk,
                })
            if use_m4k:
                m4_idx = {c: i for i, c in enumerate(M4K_RAW_COLS)}
                m4_mat = np.full((K, len(M4K_RAW_COLS)), np.nan, dtype=np.float64)
                for ki, bs in enumerate(rep_smis):
                    rv = m4k_map.get((m, bs))
                    if rv is not None:
                        m4_mat[ki] = rv
                        n_m4k_pairs += 1
                def _zg_m4(cnm: str):
                    v = m4_mat[:, m4_idx[cnm]]
                    fin = np.isfinite(v)
                    return _z_subset(np.where(fin, v, 0.0), fin, clip=4.0)
                cb_z, _, _ = _zg_m4("m4k_cfp_bce")
                cc_z, _, _ = _zg_m4("m4k_cfp_cos")
                pb_z, _, _ = _zg_m4("m4k_pkfp_bce")
                pc_z, _, _ = _zg_m4("m4k_pkfp_cos")
                eb_z, eb_g, eb_rk = _zg_m4("m4k_ens_bce")
                ec_z, _, _ = _zg_m4("m4k_ens_cos")
                feat_d.update({
                    "m4k_cfp_bce_z": cb_z, "m4k_cfp_cos_z": cc_z,
                    "m4k_pkfp_bce_z": pb_z, "m4k_pkfp_cos_z": pc_z,
                    "m4k_ens_bce_z": eb_z, "m4k_ens_bce_gap": eb_g,
                    "m4k_ens_cos_z": ec_z, "m4k_ens_rk_inv": eb_rk,
                })
            if use_dir2:
                d2_arr = np.full(K, np.nan, dtype=np.float64)
                for ki, bs in enumerate(rep_smis):
                    dv = dir2_map.get((m, bs))
                    if dv is not None and np.isfinite(dv):
                        d2_arr[ki] = float(dv)
                        n_dir2_pairs += 1
                d2_fin = np.isfinite(d2_arr)
                d2_z, d2_gap, d2_rk = _z_subset(np.where(d2_fin, d2_arr, 0.0), d2_fin, clip=4.0)
                feat_d.update({
                    "dir2_raw": np.where(d2_fin, d2_arr, 0.0).astype(np.float32),
                    "dir2_z": d2_z, "dir2_gap": d2_gap, "dir2_rk_inv": d2_rk,
                })
            if use_dir3:
                d3_arr = np.full(K, np.nan, dtype=np.float64)
                for ki, bs in enumerate(rep_smis):
                    dv = dir3_map.get((m, bs))
                    if dv is not None and np.isfinite(dv):
                        d3_arr[ki] = float(dv)
                        n_dir3_pairs += 1
                d3_fin = np.isfinite(d3_arr)
                d3_z, d3_gap, d3_rk = _z_subset(np.where(d3_fin, d3_arr, 0.0), d3_fin, clip=4.0)
                feat_d.update({
                    "dir3_raw": np.where(d3_fin, d3_arr, 0.0).astype(np.float32),
                    "dir3_z": d3_z, "dir3_gap": d3_gap, "dir3_rk_inv": d3_rk,
                })
            if use_dir4:
                d4_arr = np.full(K, np.nan, dtype=np.float64)
                for ki, bs in enumerate(rep_smis):
                    dv = dir4_map.get((m, bs))
                    if dv is not None and np.isfinite(dv):
                        d4_arr[ki] = float(dv)
                        n_dir4_pairs += 1
                d4_fin = np.isfinite(d4_arr)
                d4_z, d4_gap, d4_rk = _z_subset(np.where(d4_fin, d4_arr, 0.0), d4_fin, clip=4.0)
                feat_d.update({
                    "dir4_raw": np.where(d4_fin, d4_arr, 0.0).astype(np.float32),
                    "dir4_z": d4_z, "dir4_gap": d4_gap, "dir4_rk_inv": d4_rk,
                })
                if use_dir2:
                    ens50_raw = 0.5 * feat_d["dir2_z"].astype(np.float64) + 0.5 * d4_z.astype(np.float64)
                    e50_ok = d2_fin | d4_fin
                    e50_z, e50_gap, e50_rk = _z_subset(ens50_raw, e50_ok, clip=4.0)
                    feat_d.update({
                        "dir2_v4_ens50": ens50_raw.astype(np.float32),
                        "dir2_v4_ens50_z": e50_z,
                        "dir2_v4_ens50_gap": e50_gap,
                        "dir2_v4_ens50_rk_inv": e50_rk,
                    })
            if use_bio5:
                n_bio5_nonzero += int(np.any(np.abs(bio5_mat) > 1e-12, axis=1).sum())
                for bj, bc in enumerate(bio5_cols):
                    bv = bio5_mat[:, bj]
                    bz, _, _ = _z_subset(bv, db_mask, clip=4.0)
                    feat_d[f"i_{bc}"] = bv.astype(np.float32)
                    feat_d[f"i_{bc}_z"] = bz
            if use_p2s:
                plz, plgap, plrk = _z_subset(p2_lora, p2_val, clip=4.0)
                pdz, _, _ = _z_subset(p2_del, p2_val, clip=4.0)
                feat_d.update({
                    "p2s_lora_z": plz, "p2s_lora_gap": plgap,
                    "p2s_delta_z": pdz, "p2s_lora_rk_inv": plrk,
                })
            if scheme1_cfg:
                s1_base_raw_m: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
                for ent in scheme1_cfg:
                    pref = str(ent["prefix"])
                    sm_p = s1_maps.get(pref) or {}
                    p2_a = np.full(K, np.nan, dtype=np.float64)
                    s2_a = np.full(K, np.nan, dtype=np.float64)
                    tl_a = np.zeros(K, dtype=np.int32)
                    sn_a = np.zeros(K, dtype=np.int32)
                    for ki, bs in enumerate(rep_smis):
                        val_s1 = sm_p.get((m, bs))
                        if val_s1 is not None:
                            p2_a[ki], s2_a[ki], tl_a[ki], sn_a[ki] = val_s1
                    if optb_base_cache is not None:
                        s1_base_raw_m[pref] = (p2_a, s2_a, tl_a, sn_a)
                    exp_s1_n = int(s1_expected_n_spec.get(m, 0))
                    # Round-9 P1: match OOF & Option B max-observed coverage so 1 unencodable acq never wipes all 4 Scheme-1 models
                    req_t = int(tl_a.max()) if K else 0
                    req_s = int(sn_a.max()) if K else 0
                    ok_p = np.isfinite(p2_a) & (tl_a == req_t) & (req_t > 0)
                    ok_s = np.isfinite(s2_a) & (sn_a == req_s) & (req_s > 0)
                    pz, pgap, _ = _z_subset(np.where(ok_p, p2_a, 0.0), ok_p, clip=4.0)
                    sz, sgap, _ = _z_subset(np.where(ok_s, s2_a, 0.0), ok_s, clip=4.0)
                    both_ok = ok_p & ok_s
                    dual_raw = np.where(both_ok, pz + sz, np.where(ok_p, pz, np.where(ok_s, sz, 0.0)))
                    any_ok = ok_p | ok_s
                    dz, dgap, drk = _z_subset(dual_raw.astype(np.float64), any_ok, clip=4.0)
                    feat_d.update({
                        f"{pref}_p2s_z": pz, f"{pref}_p2s_gap": pgap,
                        f"{pref}_s2p_z": sz, f"{pref}_s2p_gap": sgap,
                        f"{pref}_dual_z": dz, f"{pref}_dual_gap": dgap, f"{pref}_rk_inv": drk,
                    })
            if use_pl16:
                X_pl = np.column_stack([np.nan_to_num(feat_d[c].astype(np.float64), nan=0.0) for c in pl16_cols])
                pl_raw = X_pl @ pl16_w
                pl_z, pl_gap, pl_rk = _z_subset(pl_raw, np.ones(K, dtype=bool), clip=4.0)
                feat_d.update({
                    "pl16_raw": pl_raw.astype(np.float32),
                    "pl16_z": pl_z, "pl16_gap": pl_gap, "pl16_rk_inv": pl_rk,
                })

            if optb_base_cache is not None:
                optb_base_cache[m] = {
                    "base_feat_d": feat_d,
                    "rep_smis": list(rep_smis),
                    "base_v13_keys": set(keys_u),
                    "B_mat_base": B_mat,
                    "raw_base_1050k": (p2s, s2p, s2p),
                    "fiora_base_raw": fiora_v.copy(),
                    "s2p_base_raw": (s2_val, s2_val_w05, s2_lora, s2_del, s2_w05, s2_dw05) if use_s2p else None,
                    "sb_base_raw": sb_mat if use_stageb else None,
                    "m4k_base_raw": m4_mat if use_m4k else None,
                    "dir2_base_raw": d2_arr if use_dir2 else None,
                    "dir4_base_raw": d4_arr if use_dir4 else None,
                    "s1_base_raw": s1_base_raw_m if scheme1_cfg else None,
                }

            p2_p, p3_p, pg = score_v8_molecule_parts(feat_d, manifest, h2_bst, h3_bst)
            w_p = _sig(_logit(pg) + float(eff_gate_shift))
            final_sc = w_p * p2_p + (1.0 - w_p) * p3_p
            ch_sc: np.ndarray | None = None
            if eff_use_selective_r1 and eff_selective_r1_delta > 0.0:
                w_pch = _sig(_logit(pg) + float(eff_gate_shift + eff_selective_r1_delta))
                ch_sc = w_pch * p2_p + (1.0 - w_pch) * p3_p
            precomp_parts_m: dict[str, tuple[np.ndarray, np.ndarray, float]] = {"__primary__": (p2_p, p3_p, pg)}
            if base_extra_ens_arms:
                final_sc = base_ens_primary_w * np.asarray(final_sc, dtype=np.float64)
                pg = base_ens_primary_w * float(pg)
                if ch_sc is not None:
                    ch_sc = base_ens_primary_w * np.asarray(ch_sc, dtype=np.float64)
                for _ea in base_extra_ens_arms:
                    _fd_e = dict(feat_d)
                    if _ea["use_pl16"] and _ea["pl16_cols"]:
                        _x_ple = np.column_stack([np.nan_to_num(_fd_e[c].astype(np.float64), nan=0.0) for c in _ea["pl16_cols"]])
                        _plr_e = _x_ple @ _ea["pl16_w"]
                        _plz_e, _plg_e, _plr_k = _z_subset(_plr_e, np.ones(K, dtype=bool), clip=4.0)
                        _fd_e.update({
                            "pl16_raw": _plr_e.astype(np.float32),
                            "pl16_z": _plz_e, "pl16_gap": _plg_e, "pl16_rk_inv": _plr_k,
                        })
                    _p2_e, _p3_e, _pg_e = score_v8_molecule_parts(_fd_e, _ea["manifest"], _ea["h2_bst"], _ea["h3_bst"])
                    precomp_parts_m[str(_ea["arm_name"])] = (_p2_e, _p3_e, _pg_e)
                    _we = float(_ea["weight"])
                    _w_e = _sig(_logit(_pg_e) + float(eff_gate_shift))
                    final_sc = final_sc + _we * (_w_e * _p2_e + (1.0 - _w_e) * _p3_e)
                    pg = pg + _we * float(_pg_e)
                    if ch_sc is not None:
                        _w_ech = _sig(_logit(_pg_e) + float(eff_gate_shift + eff_selective_r1_delta))
                        ch_sc = ch_sc + _we * (_w_ech * _p2_e + (1.0 - _w_ech) * _p3_e)
            if optb_base_cache is not None and m in optb_base_cache:
                optb_base_cache[m]["precomp_base_parts"] = precomp_parts_m
            if manifest2 is not None and h2_bst2 is not None and h3_bst2 is not None:
                feat_d2 = dict(feat_d)
                allow2 = sec_s2p_mask.get(m, set()) if (use_s2p or use_p2s) else set()
                if use_s2p:
                    s2_val2 = np.array([bool(s2_val[ki] and (rep_smis[ki] in allow2)) for ki in range(K)], dtype=bool)
                    s2_w05_fin2 = s2_val2 & np.isfinite(s2_w05) & np.isfinite(s2_dw05)
                    if sec_w05_mask is not None:
                        allow2_w05 = sec_w05_mask.get(m, set())
                        s2_val_w05_2 = np.array(
                            [bool(s2_w05_fin2[ki] and (rep_smis[ki] in allow2_w05)) for ki in range(K)],
                            dtype=bool,
                        )
                    else:
                        s2_val_w05_2 = s2_w05_fin2
                    feat_d2.update(
                        compute_s2p_w05_features(
                            s2_val2, s2_val_w05_2, s2_lora, s2_del, s2_w05, s2_dw05,
                            tail_mode=eff_sec_w05_tail_mode,
                        )
                    )
                if bool(manifest2.get("use_p2s_v2fd", False)):
                    p2_val2 = np.array([bool(p2_val[ki] and (rep_smis[ki] in allow2)) for ki in range(K)], dtype=bool)
                    plz2, plgap2, plrk2 = _z_subset(p2_lora, p2_val2, clip=4.0)
                    pdz2, _, _ = _z_subset(p2_del, p2_val2, clip=4.0)
                    feat_d2.update({
                        "p2s_lora_z": plz2, "p2s_lora_gap": plgap2,
                        "p2s_delta_z": pdz2, "p2s_lora_rk_inv": plrk2,
                    })
                if bool(manifest2.get("use_pl16", False)):
                    X_pl2 = np.column_stack([np.nan_to_num(feat_d2[c].astype(np.float64), nan=0.0) for c in pl16_cols2])
                    pl_raw2 = X_pl2 @ pl16_w2
                    pl_z2, pl_gap2, pl_rk2 = _z_subset(pl_raw2, np.ones(K, dtype=bool), clip=4.0)
                    feat_d2.update({
                        "pl16_raw": pl_raw2.astype(np.float32),
                        "pl16_z": pl_z2, "pl16_gap": pl_gap2, "pl16_rk_inv": pl_rk2,
                    })
                sc2, pg2 = score_v8_molecule_from_features(feat_d2, manifest2, h2_bst2, h3_bst2, eff_sec_gate_shift)
                w2_ens = float(secondary_weight)
                final_sc = (1.0 - w2_ens) * final_sc + w2_ens * sc2
                pg = (1.0 - w2_ens) * pg + w2_ens * pg2
                if ch_sc is not None:
                    sc2_ch, _ = score_v8_molecule_from_features(
                        feat_d2, manifest2, h2_bst2, h3_bst2, eff_sec_gate_shift + eff_selective_r1_delta
                    )
                    ch_sc = (1.0 - w2_ens) * ch_sc + w2_ens * sc2_ch
            gate_ps.append(pg)
            if ch_sc is not None:
                ord_i, trig_r1 = apply_selective_r1_order(final_sc, ch_sc, db_mask, is_locked=False)
                if trig_r1:
                    n_sel_r1_cell3 += 1
            else:
                ord_i = np.argsort(-final_sc, kind="stable")
            ranked = [rep_smis[i] for i in ord_i]
            # Emit exact target length (matching pre-v8 row, up to 25) with unique valid SMILES,
            # preferring distinct metric keys first, then raw-unique fallback only if needed to preserve row length.
            tgt_len = len(sub_v4_map[m])
            cand_stream = ranked + sub_v4_map[m] + sub_his_map.get(m, [])
            out_smis, seen_s, seen_mk = [], set(), set()
            for s in cand_stream:
                if not s or s in seen_s or Chem.MolFromSmiles(s) is None:
                    continue
                mk_s = _kfn(s)
                if mk_s and mk_s in seen_mk:
                    continue
                seen_s.add(s)
                if mk_s:
                    seen_mk.add(mk_s)
                out_smis.append(s)
                if len(out_smis) == tgt_len:
                    break
            if len(out_smis) < tgt_len:
                for s in cand_stream:
                    if s and s not in seen_s and Chem.MolFromSmiles(s) is not None:
                        seen_s.add(s)
                        out_smis.append(s)
                        if len(out_smis) == tgt_len:
                            break
            assert len(out_smis) == tgt_len and 1 <= len(out_smis) <= 25, f"Row length mismatch ({len(out_smis)} vs {tgt_len})"
            assert all(tok.strip() and ";" not in tok for tok in out_smis), "Invalid SMILES token in output row"
            unlocked_out_by_m[m] = out_smis
            unlocked_scores_by_m[m] = {rep_smis[i]: float(final_sc[i]) for i in range(len(rep_smis))}

        # 6a. Optional default-OFF v11b Zero-Dilution Option B (isolated guard: Timeout/Error falls back to exact V11a!)
        optb_stats: dict[str, Any] = {
            "use_zerodilute_optb": bool(eff_use_optb),
            "optb_status": "disabled",
            "optb_fallback_to_v11a": False,
            "optb_dt_s": 0.0,
        }
        if eff_use_optb and fallback_arm_used is None and optb_base_cache:
            try:
                _check_deadline(deadline_ts, "stage6a:optb_start")
                import v11b_zerodilute_optb as v11b

                cfg_optb = v11b.resolve_optb_config(v11_meta)
                optb_paths = v11b.resolve_optb_runtime_paths(
                    cfg_optb,
                    v8_dir=v8_dir, r316_dir=r316_dir, pm9_dir=pm9_dir,
                    fm_src_dir=fm_src_dir, code_dir=code_dir,
                )
                h3_exp_bst_optb, c3_exp_cols_optb = None, None
                if cfg_optb.head_c3_mode == "RetH3":
                    reth3_sub = str(v11_meta.get("optb_reth3_subdir", "optb_reth3"))
                    h3_exp_bst_optb, c3_exp_cols_optb, _ = v11b.load_optb_reth3_boosters(
                        art_dir, reth3_subdir=reth3_sub,
                    )
                optb_out_by_m, optb_run_stats = v11b.run_zerodilute_optb_stage(
                    cfg_optb,
                    unlocked,
                    optb_base_cache,
                    sub_v4_map=sub_v4_map,
                    sub_his_map=sub_his_map,
                    base_unlocked_out_by_m=unlocked_out_by_m,
                    key_fn=_kfn,
                    manifest=manifest,
                    h2_bst=h2_bst,
                    h3_bst=h3_bst,
                    h3_exp_bst=h3_exp_bst_optb,
                    c3_exp_feature_cols=c3_exp_cols_optb,
                    eff_gate_shift=eff_gate_shift,
                    z_pk_by_m=z_pk,
                    z_dr_by_m=z_dr,
                    z_fp2_by_m=(z_fp2 if use_fp2 else None),
                    smi_to_fp=smi_to_fp,
                    m4k_prob_maps=m4k_prob_maps,
                    test_pq=test_pq,
                    pol_meta=pol_meta,
                    raw_specs=raw_specs,
                    masses=masses,
                    vc_mod=vc,
                    fiora_inf=fiora_inf,
                    fv_mod=_fv,
                    fiora_use=fiora_use,
                    dreams_use=dreams_use,
                    dir2_use=dir2_use,
                    dir4_use=dir4_use,
                    dir4_tag=dir4_tag,
                    resolved_s1=resolved_s1_saved,
                    s2p_lora_ckpts=s2p_lora_ckpts_saved,
                    optb_paths=optb_paths,
                    fm_src_dir=fm_src_dir,
                    extra_sb_sys_paths=extra_sb_sys_paths,
                    shared_fm_corpus=shared_fm_corpus,
                    s2p_tokens_per_pass=int(s2p_tokens_per_pass),
                    s2p_max_batch=int(s2p_max_batch),
                    scheme1_mol_batch_size=int(scheme1_mol_batch_size),
                    deadline_ts=deadline_ts,
                    work_dir=Path("/tmp/v11b_optb_work"),
                    optb_ensemble_specs=v11_meta.get("optb_ensemble_arms"),
                    optb_keep1_ertl_alpha=float(v11_meta.get("optb_keep1_ertl_alpha", 0.0)),
                    optb_keep1_ertl_clip=float(v11_meta.get("optb_keep1_ertl_clip", 4.0)),
                    optb_art_root=art_dir.parent,
                    optb_reth3_subdir=str(v11_meta.get("optb_reth3_subdir", "optb_reth3")),
                    optb_use_selective_r1=bool(eff_use_selective_r1),
                    optb_selective_r1_delta=float(eff_selective_r1_delta),
                    expected_n_spec_by_mol=(s1_expected_n_spec if s1_expected_n_spec else expected_acqs_by_m),
                    mask_stageb_zero_sentinels=bool(eff_mask_sb_zeros),
                    optb_stageb_base_plus_novel=bool(eff_optb_sb_base_plus_novel),
                    optb_clip_35_fiora_finite=bool(eff_optb_clip_35_fiora),
                )
                unlocked_out_by_m = optb_out_by_m
                optb_stats.update(optb_run_stats)
                optb_stats["optb_fallback_to_v11a"] = False
            except TimeoutError as optb_te:
                _fb_lbl = f"{1 + len(base_extra_ens_arms)}-way base" if base_extra_ens_arms else "V11a base"
                print(
                    f"[v11b-OptB FALLBACK -> {_fb_lbl} TIMEOUT] {optb_te} | preserving exact pre-OptB {_fb_lbl} rankings!",
                    flush=True,
                )
                optb_stats["optb_status"] = "fallback_base_timeout" if base_extra_ens_arms else "fallback_v11a_timeout"
                optb_stats["optb_fallback_to_v11a"] = True
                optb_stats["optb_fallback_base_arms"] = 1 + len(base_extra_ens_arms)
                optb_stats["optb_fallback_reason"] = str(optb_te)
            except Exception as optb_exc:
                _fb_lbl = f"{1 + len(base_extra_ens_arms)}-way base" if base_extra_ens_arms else "V11a base"
                print(
                    f"[v11b-OptB FALLBACK -> {_fb_lbl} ERROR] {type(optb_exc).__name__}: {optb_exc} | preserving exact pre-OptB {_fb_lbl} rankings!",
                    flush=True,
                )
                optb_stats["optb_status"] = "fallback_base_error" if base_extra_ens_arms else "fallback_v11a_error"
                optb_stats["optb_fallback_to_v11a"] = True
                optb_stats["optb_fallback_base_arms"] = 1 + len(base_extra_ens_arms)
                optb_stats["optb_fallback_reason"] = f"{type(optb_exc).__name__}: {optb_exc}"
        elif eff_use_optb and fallback_arm_used is not None:
            optb_stats["optb_status"] = "skipped_after_base_fallback"
            optb_stats["optb_fallback_to_v11a"] = True

        # 6b. Optional default-OFF v11 KEEP1 Ranks 2..25 extensions (ErtlNP + NPX structural reorder + ExtLib v4 R2 hedge)
        eff_run_cell3_ertl = bool(eff_use_keep1_ertl_np and not optb_stats.get("optb_ertl_active", False))
        keep1_stats: dict[str, Any] = {
            "npx_active": False,
            "npx_fail_closed": False,
            "n_npx_r2_25_changed": 0,
            "dt_npx_s": 0.0,
            "ertl_np_active": False,
            "ertl_np_fail_closed": False,
            "n_ertl_np_r2_25_changed": 0,
            "dt_ertl_np_s": 0.0,
            "extlib_r2_active": False,
            "extlib_r2_fail_closed": False,
            "n_extlib_r2_triggered": 0,
            "n_extlib_r2_promoted": 0,
            "n_extlib_r2_inserted": 0,
            "n_extlib_r2_already_r1": 0,
            "dt_extlib_r2_s": 0.0,
            "keep1_r1_invariance_ok": True,
        }
        if unlocked_out_by_m and (eff_run_cell3_ertl or eff_use_keep1_npx or eff_use_keep1_extlib):
            npx_model_loaded: dict[str, Any] | None = None
            if eff_use_keep1_npx and eff_npx_alpha != 0.0:
                try:
                    npx_model_loaded = load_npx_ensemble(art_dir, v8_dir, relpath=eff_npx_rel)
                except Exception as _npx_exc:
                    print(f"[v11-KEEP1-NPX WARN] Failed loading NPX artifact ({type(_npx_exc).__name__}); fail-closed to no-op", flush=True)
                    npx_model_loaded = None
                if npx_model_loaded is None:
                    print("[v11-KEEP1-NPX WARN] Optional NPX ensemble artifact missing; fail-closed to no-op", flush=True)

            extlib_hits_by_m: dict[str, dict[str, Any]] | None = None
            if eff_use_keep1_extlib:
                t_eq = time.perf_counter()
                ext_npz = _resolve_extlib_v4_npz(art_dir, v8_dir, code_dir, relpath=str(eff_extlib_cfg.get("extlib_v4_relpath", "")))
                if ext_npz is None:
                    print("[v11-KEEP1-ExtLib WARN] Optional clean_extlib_v4_strict_direct.npz missing; fail-closed to no-op", flush=True)
                else:
                    try:
                        from clean_extlib_crossadduct import CleanExtLibConfig
                        import enveda_physics_v1 as _epv1

                        ext_eng = _init_extlib_v4_engine(
                            ext_npz,
                            dedup_multi_v13=bool(eff_extlib_cfg["dedup_multi_v13"]),
                            v8_dir=v8_dir,
                        )
                        cfg_ext_q = CleanExtLibConfig(
                            nm_ppm=float(eff_extlib_cfg["nm_ppm"]),
                            tol_da=float(eff_extlib_cfg["tol_da"]),
                            tol_ppm=float(eff_extlib_cfg["tol_ppm"]),
                            soft_min_cos=float(eff_extlib_cfg["soft_min_cos"]),
                            soft_min_peaks=int(eff_extlib_cfg["soft_min_peaks"]),
                            max_hits_per_mol=int(eff_extlib_cfg["max_hits_per_mol"]),
                        )
                        unl_keys = set(unlocked_out_by_m.keys())
                        qp_map = _epv1.extract_query_physics_from_df(qdf[qdf["molecule_id"].isin(unl_keys)].copy())
                        extlib_hits_by_m = {}
                        for m_q in unlocked_out_by_m:
                            qp_m = qp_map.get(m_q)
                            if eff_use_adduct_nm and m_q in masses and np.isfinite(float(masses[m_q])):
                                nm_q = float(masses[m_q])
                            else:
                                nm_q = float(qp_m.nm_cal) if (qp_m is not None and np.isfinite(float(qp_m.nm_cal))) else float(masses.get(m_q, float("nan")))
                            qsp_ext = [
                                {
                                    "precursor_mz": float(sp["prec_mz"]),
                                    "adduct": str(sp["adduct"]),
                                    "ionization_mode": str(sp["ionization_mode"]),
                                    "ms2_mzs": sp["mz"],
                                    "ms2_normalized_intensities": sp["it"],
                                }
                                for sp in raw_specs.get(m_q, [])
                            ]
                            extlib_hits_by_m[m_q] = ext_eng.query_molecule(qsp_ext, nm_q, cfg=cfg_ext_q)
                    except Exception as _ext_exc:
                        print(f"[v11-KEEP1-ExtLib WARN] ExtLib v4 query failed ({type(_ext_exc).__name__}); fail-closed to no-op", flush=True)
                        extlib_hits_by_m = None
                dt_ext_q = time.perf_counter() - t_eq
            else:
                dt_ext_q = 0.0

            unlocked_out_by_m, keep1_stats = apply_v11_keep1_postprocess(
                unlocked_out_by_m,
                _kfn,
                use_keep1_npx=eff_use_keep1_npx,
                npx_alpha=eff_npx_alpha,
                npx_clip_val=eff_npx_clip,
                npx_standardize_r2_25=eff_npx_std,
                npx_sign=eff_npx_sign,
                npx_model=npx_model_loaded,
                use_keep1_ertl_np=eff_run_cell3_ertl,
                ertl_np_alpha=eff_ertl_np_alpha,
                ertl_np_clip_val=eff_ertl_np_clip,
                base_scores_by_mol=unlocked_scores_by_m,
                use_keep1_extlib_r2_hedge=eff_use_keep1_extlib,
                extlib_hits_by_mol=extlib_hits_by_m,
                extlib_cfg=eff_extlib_cfg,
            )
            if eff_use_keep1_extlib:
                keep1_stats["dt_extlib_r2_s"] = round(float(keep1_stats["dt_extlib_r2_s"]) + dt_ext_q, 2)

        # 6c. Finalize submission rows in exact roster order
        new_rows = [header]
        for m in roster:
            if m not in unlocked_out_by_m:
                new_rows.append([m, raw_v4_str[m]])
                continue
            out_smis = unlocked_out_by_m[m]
            tgt_len = len(sub_v4_map[m])
            assert len(out_smis) == tgt_len and 1 <= len(out_smis) <= 25, f"Row length mismatch ({len(out_smis)} vs {tgt_len})"
            assert all(tok.strip() and ";" not in tok for tok in out_smis), "Invalid SMILES token in output row"
            if out_smis != sub_v4_map[m]:
                n_changed += 1
            if out_smis[0] != sub_v4_map[m][0]:
                n_r1_changed += 1
            new_rows.append([m, ";".join(out_smis)])

        assert len(new_rows) == len(rows_v4)
        # Strict invariant check: locked molecules must be byte-identical to pre-v8 submission!
        unlocked_set = set(unlocked)
        for old_r, new_r in zip(rows_v4[1:], new_rows[1:]):
            assert old_r[0].strip() == new_r[0], "Roster order mismatch"
            if old_r[0].strip() not in unlocked_set:
                assert new_r[1] == old_r[1], "Locked row mutated!"
        tmp_p = sub_p.with_suffix(".v8tmp.csv")
        with tmp_p.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(new_rows)
        os.replace(tmp_p, sub_p)
        csv_committed = True
        post_sha = hashlib.sha256(sub_p.read_bytes()).hexdigest()[:16]
        rec = {
            "status": applied_status,
            "arm": fallback_arm_used or arm_subdir,
            "requested_arm": arm_subdir,
            "fallback_arm": fallback_arm_used,
            "deadline_hit_stage": deadline_hit_stage,
            "secondary_arm": (secondary_arm_subdir or None) if fallback_arm_used is None else None,
            "secondary_weight": float(secondary_weight) if (secondary_arm_subdir and fallback_arm_used is None) else 0.0,
            "secondary_gate_shift": float(eff_sec_gate_shift) if (secondary_arm_subdir and fallback_arm_used is None) else None,
            "secondary_s2p_w05_top_k": int(eff_sec_w05_top_k) if (secondary_arm_subdir and fallback_arm_used is None and eff_sec_w05_top_k is not None) else None,
            "gate_shift": float(eff_gate_shift),
            "use_adduct_neutral_mass": bool(eff_use_adduct_nm),
            "use_selective_r1": bool(eff_use_selective_r1),
            "selective_r1_delta": float(eff_selective_r1_delta) if eff_use_selective_r1 else 0.0,
            "n_selective_r1_cell3": int(n_sel_r1_cell3),
            "use_s2pv1": use_s2p,
            "s2p_no_w05": s2p_no_w05,
            "s2p_w05_top_k": int(eff_w05_top_k) if (eff_w05_top_k is not None and int(eff_w05_top_k) > 0) else None,
            "s2p_w05_tail_mode": eff_w05_tail_mode,
            "v11_meta_loaded": bool(v11_meta_path is not None),
            "use_keep1_npx": bool(eff_use_keep1_npx),
            "npx_active": bool(keep1_stats["npx_active"]),
            "npx_fail_closed": bool(keep1_stats["npx_fail_closed"]),
            "npx_alpha": float(eff_npx_alpha) if eff_use_keep1_npx else 0.0,
            "n_npx_r2_25_changed": int(keep1_stats["n_npx_r2_25_changed"]),
            "dt_npx_s": float(keep1_stats["dt_npx_s"]),
            "use_keep1_ertl_np": bool(eff_use_keep1_ertl_np),
            "ertl_np_active": bool(keep1_stats["ertl_np_active"]),
            "ertl_np_fail_closed": bool(keep1_stats["ertl_np_fail_closed"]),
            "ertl_np_alpha": float(eff_ertl_np_alpha) if eff_run_cell3_ertl else 0.0,
            "n_ertl_np_r2_25_changed": int(keep1_stats["n_ertl_np_r2_25_changed"]),
            "dt_ertl_np_s": float(keep1_stats["dt_ertl_np_s"]),
            "use_keep1_extlib_r2_hedge": bool(eff_use_keep1_extlib),
            "extlib_r2_active": bool(keep1_stats["extlib_r2_active"]),
            "extlib_r2_fail_closed": bool(keep1_stats["extlib_r2_fail_closed"]),
            "n_extlib_r2_triggered": int(keep1_stats["n_extlib_r2_triggered"]),
            "n_extlib_r2_promoted": int(keep1_stats["n_extlib_r2_promoted"]),
            "n_extlib_r2_inserted": int(keep1_stats["n_extlib_r2_inserted"]),
            "n_extlib_r2_already_r1": int(keep1_stats["n_extlib_r2_already_r1"]),
            "dt_extlib_r2_s": float(keep1_stats["dt_extlib_r2_s"]),
            "keep1_r1_invariance_ok": bool(keep1_stats["keep1_r1_invariance_ok"]),
            "s2p_tokens_per_pass": int(s2p_tokens_per_pass),
            "stageb_reuse_his_pool": bool(stageb_reuse_his_pool),
            "stageb_reuse_stats": sb_cache_stats.get("families") if sb_cache_stats else None,
            "scheme1_mol_batch_size": int(scheme1_mol_batch_size),
            "use_p2s_v2fd": use_p2s,
            "use_bio5_c2": use_bio5,
            "use_fpnet_pb2": use_fp2,
            "use_stageb_symm": use_stageb,
            "use_m4k_symm": use_m4k,
            "use_dreams_isorank_v2": use_dir2,
            "use_dreams_isorank_v3": use_dir3,
            "use_dreams_isorank_v4": use_dir4,
            "use_zerodilute_optb": bool(eff_use_optb),
            "mask_stageb_zero_sentinels": bool(eff_mask_sb_zeros),
            "optb_stageb_base_plus_novel": bool(eff_optb_sb_base_plus_novel),
            "optb_clip_35_fiora_finite": bool(eff_optb_clip_35_fiora),
            "optb_stats": optb_stats,
            "use_xgb_heads": bool(manifest.get("use_xgb_heads", False)),
            "xgb_weight": float(manifest.get("xgb_weight", 0.0)),
            "use_mlp_heads": bool(manifest.get("use_mlp_heads", False)),
            "decoupled_gate": bool(manifest.get("decoupled_gate", False)),
            "w_mlp_c2": float(manifest.get("w_mlp_c2", 0.0)),
            "w_mlp_c3": float(manifest.get("w_mlp_c3", 0.0)),
            "use_pl16": use_pl16,
            "strict_cell2": strict_c2,
            "n_mols": len(roster),
            "n_unlocked": len(unlocked),
            "n_locked": len(roster) - len(unlocked),
            "n_b_l11_mols": len(b_l11),
            "n_b_big_mols": len(b_big),
            "n_sc_fm_mols": len(sc_fm),
            "n_fm_pairs": n_fm_pairs,
            "n_fiora_pairs": n_fiora_pairs,
            "n_s2p_pairs": n_s2p_pairs,
            "n_p2s_pairs": n_p2s_pairs,
            "n_stageb_pairs": n_sb_pairs,
            "n_m4k_pairs": n_m4k_pairs,
            "n_dir2_pairs": n_dir2_pairs,
            "n_dir3_pairs": n_dir3_pairs,
            "n_dir4_pairs": n_dir4_pairs,
            "n_bio5_nonzero": n_bio5_nonzero,
            "n_changed": n_changed,
            "n_r1_changed": n_r1_changed,
            "gate_p_mean": round(float(np.mean(gate_ps)), 4) if gate_ps else 0.0,
            "dt_pb_s": round(dt_pb, 1),
            "dt_fiora_s": round(dt_fi, 1),
            "dt_s2p_s": round(dt_s2p, 1),
            "dt_stageb_s": round(dt_sb, 1),
            "dt_m4k_s": round(dt_m4k, 1),
            "dt_dir2_s": round(dt_dir2, 1),
            "dt_dir3_s": round(dt_dir3, 1),
            "dt_dir4_s": round(dt_dir4, 1),
            "dt_s1_s": round(dt_s1, 1),
            "n_s1_models": len(scheme1_cfg),
            "gate_version": str(manifest.get("gate_version", "g0")),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "pre_sha": pre_sha,
            "post_sha": post_sha,
        }
        rec_p.write_text(json.dumps(rec, indent=2))
        Path("/kaggle/working/v10-record.json").write_text(json.dumps(rec, indent=2))
        Path("/kaggle/working/v11-record.json").write_text(json.dumps(rec, indent=2))
        print("[v11-Cell3]", json.dumps(rec), flush=True)
        return rec
    except Exception as exc:
        if not locals().get("csv_committed", False):
            shutil.copy2(bak_p, sub_p)
            post_sha = hashlib.sha256(sub_p.read_bytes()).hexdigest()[:16]
            status_err = "rollback_error"
        else:
            post_sha = hashlib.sha256(sub_p.read_bytes()).hexdigest()[:16]
            status_err = "committed_telemetry_error"
        rec = {
            "status": status_err,
            "error": f"{type(exc).__name__}: {exc}",
            "tb": traceback.format_exc()[-800:],
            "pre_sha": pre_sha,
            "post_sha": post_sha,
        }
        try:
            rec_p.write_text(json.dumps(rec, indent=2))
        except Exception:
            pass
        print(f"[v11-Cell3 {status_err.upper()}]", json.dumps(rec), flush=True)
        if not bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN")):
            raise
        return rec


run_v9_kaggle_cell3 = run_v8_kaggle_cell3
run_v10_kaggle_cell3 = run_v8_kaggle_cell3
run_v10_unified_cell3 = run_v8_kaggle_cell3
run_v11_kaggle_cell3 = run_v8_kaggle_cell3
run_v11_unified_cell3 = run_v8_kaggle_cell3


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser()
    _p.add_argument("--stageb-worker", action="store_true")
    _p.add_argument("--in-pq", type=Path)
    _p.add_argument("--test-pq", type=Path)
    _p.add_argument("--out-pq", type=Path)
    _p.add_argument("--cache-pq", type=Path, default=None)
    _p.add_argument("--only-families", type=str, default="")
    _p.add_argument("--deadline-ts", type=float, default=None)
    _p.add_argument("--allow-1f", action="store_true")
    _a = _p.parse_args()
    if _a.stageb_worker:
        _sub = pd.read_parquet(_a.in_pq)
        _cdf = pd.read_parquet(_a.cache_pq) if (_a.cache_pq is not None and _a.cache_pq.is_file()) else None
        _only_f = [x.strip() for x in _a.only_families.split(",") if x.strip()] or None
        try:
            _res = _stageb_worker_impl(
                _sub, _a.test_pq,
                require_5f=(not _a.allow_1f),
                deadline_ts=_a.deadline_ts,
                cached_df=_cdf,
                only_families=_only_f,
            )
            _res.to_parquet(_a.out_pq, index=False)
        except TimeoutError as _te:
            print(f"[v11-stageb-worker DEADLINE] {_te}", flush=True)
            sys.exit(124)
