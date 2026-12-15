"""Clean-Room Stage-B Engine-2 (`6,930-bit` FPNet `fp_merged_m1 + fp_single_s2`) & `DreaMS-FT v2` (`124.1M`) Inference Engine.

Provides:
  1. `FPNet6930` (`strict=True` parity with `stage_b/train_e2_fp6930.py` & `fpmodel.FPNet(nbits=6930, d=512, layers=6, heads=8)`):
     - Batched GPU scorer `score_e2_fp6930_logits(mol_specs, ckpt_paths, device)` returning `[n_models, n_mols, 6930]` logits.
     - Supports single + multi-CE merged views, optional 50 Da window-diversified peak selection, and optional UNK-CE TTA.
     - Directly feeds `clean_engine2.build_e2_features_51(..., model_logits_6930=...)` to un-zero all 12/51 `mfeat`/`xfeat` columns!
  2. `E2PoolRetriever`:
     - Independent Engine-2 retrieval over the full `1.10M` Tier-1 pool (`tier1_np_pubchemlite_pool.parquet`, `±12 ppm` mass window)
       using precomputed `tier1_fp6930_packed.npy` (747k instant mmap) + fast cached RDKit fallback for PubChemLite-only rows.
     - Produces Engine-2's own Top-K (`K=40`) candidates & rankings for Two-Engine RRF (`ALPHA=0.6, KRR=3.0`) + Engine-2 Rank-2 Lock!
  3. `fuse_two_engine_rrf_rank2`:
     - Independent two-engine Reciprocal Rank Fusion over the union of Engine-1 and Engine-2 candidate lists with optional
       Engine-2 Rank-2 Lock (guarantees Engine-2's Rank-1 sits at Rank 1 or Rank 2 without overturning a strong Rank-1 lock!).
  4. `DreaMSFPv2` & `score_dreams_v2_logits`:
     - Clean, fast `strict=True` loader and batched GPU scorer for 5-fold `DreaMS-FT v2` (`124.1M`, `10,226-bit`,
       `neg_shift=+2H`, `fourier_fp32=True`, T4x2 fp16 safe!).
"""

from __future__ import annotations

import gc
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numba as nb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from .training_pack import encode_adduct_id, encode_instrument_id

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Physical & Engine-2 Constants (1:1 parity with `stage_b/train_e2_fp6930.py`)
# ---------------------------------------------------------------------------
E_MASS: float = 0.000548579909065
PROTON_MASS: float = 1.007276466621
TWO_PROTONS: float = 2.0 * PROTON_MASS  # +2.014552933242 Da for DreaMS-FT v2 neg_shift

E2_MAX_PEAKS: int = 128
E2_UNK_CE: float = 25.0

E2_ADDUCT_LIST: list[str] = [
    "[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
    "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
    "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>",
]
E2_ADDUCT_IX: dict[str, int] = {a: i for i, a in enumerate(E2_ADDUCT_LIST)}
E2_INSTR_LIST: list[str] = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]

E2_ADDUCT_ALIASES: dict[str, str] = {
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-2H]2-": "[M-2H]-",
}

# DreaMS-FT v2 constants (1:1 parity with `stage_b/train_dreams_fp_v2.py`)
DREAMS_N_LAYERS: int = 7
DREAMS_N_HEADS: int = 8
DREAMS_D_PEAK: int = 44
DREAMS_D_FOURIER: int = 980
DREAMS_D_MODEL: int = DREAMS_D_PEAK + DREAMS_D_FOURIER  # 1024
DREAMS_FF_FOURIER_D: int = 512
DREAMS_FF_FOURIER_DEPTH: int = 5
DREAMS_MAX_MZ: float = 1000.0
DREAMS_X_MIN: float = 1e-4
DREAMS_PREC_INTENS: float = 1.1


def encode_e2_adduct_id(adduct: str | None) -> int:
    if not isinstance(adduct, str) or not adduct.strip():
        return E2_ADDUCT_IX["<unk>"]
    s = adduct.strip()
    s = E2_ADDUCT_ALIASES.get(s, s)
    return E2_ADDUCT_IX.get(s, E2_ADDUCT_IX["<unk>"])


def encode_e2_instr_id(inst: object, ingest_lib: object = None) -> int:
    return int(min(max(encode_instrument_id(inst, ingest_lib=ingest_lib), 0), len(E2_INSTR_LIST) - 1))


def _spec_info_weight(adduct: str, n_peaks: int, is_merged: bool = False) -> float:
    ad = str(adduct or "").strip()
    if ad in ("[M+H]+", "[M-H]-"):
        aw = 1.00
    elif ad in ("[M+NH4]+", "[M+FA-H]-", "[M+CH2O2-H]-", "[M+CHO2]-", "[M+HCOO]-", "[M-H2O+H]+", "[M+H-H2O]+"):
        aw = 0.85
    elif ad in ("[M+Na]+", "[M+K]+"):
        aw = 0.55
    else:
        aw = 0.75
    pw = float(math.sqrt(min(max(int(n_peaks), 1), 64)))
    return aw * pw * (1.15 if is_merged else 1.0)


def resolve_amp_dtype(device: torch.device | str, force_fp16: bool = False) -> torch.dtype:
    dev = torch.device(device)
    if dev.type != "cuda":
        return torch.float32
    if force_fp16:
        return torch.float16
    has_native_bf16 = (getattr(torch.version, "hip", None) is not None) or (torch.cuda.get_device_capability(dev)[0] >= 8)
    return torch.bfloat16 if has_native_bf16 else torch.float16


def znorm_safe(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = np.isfinite(arr)
    if m.sum() < 2:
        return np.zeros_like(arr, dtype=np.float32)
    mu = float(np.mean(arr[m]))
    sd = float(np.std(arr[m]))
    if sd < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    out[m] = ((arr[m] - mu) / sd).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Fast GPU bit unpacker
# ---------------------------------------------------------------------------
_SHIFT_CACHE: dict[torch.device, torch.Tensor] = {}


def unpack_bits_gpu(packed_u8: torch.Tensor, n_bits: int, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = packed_u8.device
    shifts = _SHIFT_CACHE.get(dev)
    if shifts is None:
        shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
        _SHIFT_CACHE[dev] = shifts
    bits = ((packed_u8.unsqueeze(-1) >> shifts) & 1).reshape(*packed_u8.shape[:-1], -1)[..., :n_bits]
    return bits.to(out_dtype)


# ---------------------------------------------------------------------------
# Part 1: Exact Clean-Room Engine-2 `6,930-bit` FPNet (`fp_merged_m1`, `fp_single_s2`)
# ---------------------------------------------------------------------------
class E2SinEmb(nn.Module):
    """Exact log-spaced sinusoidal embedding (`lo=-2.0, hi=3.2, power=1.0`)."""

    def __init__(self, dim: int, lo: float = -2.0, hi: float = 3.2, power: float = 1.0):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.float().unsqueeze(-1) * self.inv.float()
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1).to(x.dtype)


class E2Block(nn.Module):
    def __init__(self, d: int, h: int, drop: float = 0.0):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        m = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class FPNet6930(nn.Module):
    """Exact 36.0M Engine-2 FPNet (`strict=True` compatible with `stage_b/train_e2_fp6930.py`)."""

    def __init__(self, nbits: int = 6930, d: int = 512, layers: int = 6, heads: int = 8, drop: float = 0.0):
        super().__init__()
        self.nbits = nbits
        self.d = d
        self.mz_emb = E2SinEmb(d)
        self.nl_emb = E2SinEmb(d)
        self.pk = nn.Linear(2 * d + 1, d)
        self.prec_emb = E2SinEmb(d)
        self.ad = nn.Embedding(len(E2_ADDUCT_LIST), d)
        self.ins = nn.Embedding(len(E2_INSTR_LIST), d)
        self.gl = nn.Linear(d + 3, d)
        self.blocks = nn.ModuleList([E2Block(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))

    def forward(
        self,
        mz: torch.Tensor,
        it: torch.Tensor,
        pad: torch.Tensor,
        prec: torch.Tensor,
        ad: torch.Tensor,
        ins: torch.Tensor,
        ce: torch.Tensor,
        mode: torch.Tensor,
    ) -> torch.Tensor:
        B, _ = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0.0)
        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], dim=-1))
        g = (
            self.gl(
                torch.cat(
                    [
                        self.prec_emb(prec),
                        (ce / 100.0).unsqueeze(-1),
                        mode.unsqueeze(-1),
                        torch.log1p(prec.clamp(min=0.0)).unsqueeze(-1) / 10.0,
                    ],
                    dim=-1,
                )
            )
            + self.ad(ad)
            + self.ins(ins)
        )
        x = torch.cat([g.unsqueeze(1), p], dim=1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        for b in self.blocks:
            x = b(x, pad)
        x = self.norm(x)
        cls = x[:, 0]
        msk = (~pad[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(dim=1) / msk.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([cls, mean], dim=-1))


@nb.njit(cache=True)
def prep_e2_peaks_nb(
    mz_in: np.ndarray,
    it_in: np.ndarray,
    prec_mz: float,
    max_peaks: int = E2_MAX_PEAKS,
    window_diversify: bool = False,
    per_50da: int = 8,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Engine-2 peak preparation: `<= prec+1.5`, floor `1e-3 * max`, top-128 (or window-diversified 8/50 Da), `sqrt(it/max)`."""
    n = len(mz_in)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0
    mx = 0.0
    cnt = 0
    for i in range(n):
        m = mz_in[i]
        w = it_in[i]
        if m > 0.0 and m <= prec_mz + 1.5 and w > 0.0:
            if w > mx:
                mx = w
            cnt += 1
    if cnt == 0 or mx <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0
    thr = 1e-3 * mx
    mz_f = np.empty(cnt, np.float32)
    it_f = np.empty(cnt, np.float32)
    k = 0
    for i in range(n):
        m = mz_in[i]
        w = it_in[i]
        if m > 0.0 and m <= prec_mz + 1.5 and w >= thr:
            mz_f[k] = np.float32(m)
            it_f[k] = np.float32(w)
            k += 1
    if k == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0
    mz_f = mz_f[:k]
    it_f = it_f[:k]

    if k > max_peaks:
        if window_diversify:
            # Take up to `per_50da` strongest peaks per 50 Da bin, then backfill by global intensity to `max_peaks`
            ord_i = np.argsort(-it_f)
            max_bin = int(np.max(mz_f) / 50.0) + 2
            bin_cnt = np.zeros(max_bin, np.int32)
            picked = np.zeros(k, np.uint8)
            sel = np.empty(max_peaks, np.int64)
            sc = 0
            for t in range(k):
                idx = ord_i[t]
                bn = int(mz_f[idx] / 50.0)
                if bn < 0:
                    bn = 0
                elif bn >= max_bin:
                    bn = max_bin - 1
                if bin_cnt[bn] < per_50da:
                    bin_cnt[bn] += 1
                    picked[idx] = 1
                    sel[sc] = idx
                    sc += 1
                    if sc >= max_peaks:
                        break
            if sc < max_peaks:
                for t in range(k):
                    idx = ord_i[t]
                    if picked[idx] == 0:
                        sel[sc] = idx
                        sc += 1
                        if sc >= max_peaks:
                            break
            mz_f = mz_f[sel[:sc]]
            it_f = it_f[sel[:sc]]
            k = sc
        else:
            top = np.argsort(-it_f)[:max_peaks]
            mz_f = mz_f[top]
            it_f = it_f[top]
            k = max_peaks

    ord_m = np.argsort(mz_f)
    out_m = np.empty(k, np.float32)
    out_v = np.empty(k, np.float32)
    mx2 = 0.0
    for i in range(k):
        v = it_f[ord_m[i]]
        if v > mx2:
            mx2 = v
    inv_mx2 = 1.0 / max(mx2, 1e-12)
    for i in range(k):
        out_m[i] = mz_f[ord_m[i]]
        out_v[i] = np.float32(math.sqrt(it_f[ord_m[i]] * inv_mx2))
    return out_m, out_v, k


def _merge_e2_group(
    grp: list[dict],
    max_peaks: int = E2_MAX_PEAKS,
    tol_da: float = 0.005,
    window_diversify: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact 0.005 Da merge matching `train_e2_fp6930.py` (`prep_e2_peaks_nb` per spectrum -> cluster max)."""
    rm_l, rv_l = [], []
    for sp in grp:
        sm, sv, k = prep_e2_peaks_nb(
            np.asarray(sp["mz"], np.float64),
            np.asarray(sp["it"], np.float64),
            float(sp["prec"]),
            max_peaks=max_peaks,
            window_diversify=window_diversify,
        )
        if k > 0:
            rm_l.append(sm.astype(np.float64))
            rv_l.append(sv.astype(np.float32))
    if not rm_l:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0
    rm = np.concatenate(rm_l)
    rv = np.concatenate(rv_l)
    ord_m = np.argsort(rm)
    mm = [float(rm[ord_m[0]])]
    mv = [float(rv[ord_m[0]])]
    for j in range(1, len(ord_m)):
        mj = float(rm[ord_m[j]])
        vj = float(rv[ord_m[j]])
        if mj - mm[-1] < tol_da:
            if vj >= mv[-1]:
                mv[-1] = vj
                mm[-1] = mj
        else:
            mm.append(mj)
            mv.append(vj)
    om = np.asarray(mm, np.float32)
    ov = np.asarray(mv, np.float32)
    if len(om) > max_peaks:
        top = np.argsort(-ov)[:max_peaks]
        top.sort()
        om = om[top]
        ov = ov[top]
    return om, ov, len(om)


def load_e2_fp6930_model(ckpt_path: Path | str, device: torch.device | str = "cuda") -> tuple[FPNet6930, dict[str, Any]]:
    """Strict-load a clean Engine-2 `FPNet6930` checkpoint (`fp_merged_m1` or `fp_single_s2`)."""
    from .int8_storage import load_checkpoint_auto

    p = Path(ckpt_path)
    ck = load_checkpoint_auto(p, map_location="cpu", weights_only=False)
    model = FPNet6930(
        nbits=int(ck.get("nbits", 6930)),
        d=int(ck.get("d", 512)),
        layers=int(ck.get("layers", 6)),
        heads=int(ck.get("heads", 8)),
        drop=0.0,
    )
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    meta = {k: v for k, v in ck.items() if k != "model"}
    return model, meta


def _build_e2_items(
    mol_specs: list[list[dict]],
    include_merged: bool = True,
    window_diversify: bool = False,
) -> dict[str, Any]:
    """Assemble padded batch arrays for Engine-2 `FPNet6930` across all molecules."""
    n_mols = len(mol_specs)
    mz_l, it_l, pd_l = [], [], []
    pr_l, ad_l, in_l, ce_l, md_l = [], [], [], [], []
    mi_l, wt_l, is_mg_l = [], [], []

    for mi in range(n_mols):
        by_ad: dict[str, list[dict]] = defaultdict(list)
        for sp in mol_specs[mi]:
            pmz = float(sp["prec"])
            sm, sv, k = prep_e2_peaks_nb(
                np.asarray(sp["mz"], np.float64),
                np.asarray(sp["it"], np.float64),
                pmz,
                max_peaks=E2_MAX_PEAKS,
                window_diversify=window_diversify,
            )
            pm = np.zeros(E2_MAX_PEAKS, np.float32)
            pv = np.zeros(E2_MAX_PEAKS, np.float32)
            pp = np.ones(E2_MAX_PEAKS, np.bool_)
            if k > 0:
                pm[:k] = sm
                pv[:k] = sv
                pp[:k] = False
            else:
                pp[0] = False
            mz_l.append(pm); it_l.append(pv); pd_l.append(pp)
            pr_l.append(pmz)
            ad_s = str(sp.get("adduct", ""))
            ad_l.append(encode_e2_adduct_id(ad_s))
            in_l.append(encode_e2_instr_id(sp.get("inst", "timsTOF")))
            ce_v = float(sp.get("ce_mean", -1.0))
            ce_l.append(ce_v if ce_v >= 0.0 else E2_UNK_CE)
            md_l.append(1.0 if int(sp.get("mode", 1)) > 0 else -1.0)
            mi_l.append(mi)
            wt_l.append(_spec_info_weight(ad_s, int(k), is_merged=False))
            is_mg_l.append(False)
            by_ad[ad_s].append(sp)

        if include_merged:
            for ad_s, grp in by_ad.items():
                if len(grp) >= 2:
                    sm, sv, k = _merge_e2_group(grp, max_peaks=E2_MAX_PEAKS, tol_da=0.005, window_diversify=window_diversify)
                    pmz_m = float(np.median([float(x["prec"]) for x in grp]))
                    pm = np.zeros(E2_MAX_PEAKS, np.float32)
                    pv = np.zeros(E2_MAX_PEAKS, np.float32)
                    pp = np.ones(E2_MAX_PEAKS, np.bool_)
                    if k > 0:
                        pm[:k] = sm
                        pv[:k] = sv
                        pp[:k] = False
                    else:
                        pp[0] = False
                    mz_l.append(pm); it_l.append(pv); pd_l.append(pp)
                    pr_l.append(pmz_m)
                    ad_l.append(encode_e2_adduct_id(ad_s))
                    in_l.append(encode_e2_instr_id(grp[0].get("inst", "timsTOF")))
                    ce_l.append(E2_UNK_CE)
                    md_l.append(1.0 if int(grp[0].get("mode", 1)) > 0 else -1.0)
                    mi_l.append(mi)
                    wt_l.append(_spec_info_weight(ad_s, int(k), is_merged=True))
                    is_mg_l.append(True)

    if not mi_l:
        return {"n": 0, "n_mols": n_mols}
    return {
        "n": len(mi_l),
        "n_mols": n_mols,
        "mz": np.stack(mz_l, axis=0),
        "it": np.stack(it_l, axis=0),
        "pad": np.stack(pd_l, axis=0),
        "prec": np.asarray(pr_l, np.float32),
        "ad": np.asarray(ad_l, np.int64),
        "ins": np.asarray(in_l, np.int64),
        "ce": np.asarray(ce_l, np.float32),
        "mode": np.asarray(md_l, np.float32),
        "mol_idx": np.asarray(mi_l, np.int32),
        "weight": np.asarray(wt_l, np.float32),
        "is_merged": np.asarray(is_mg_l, np.bool_),
    }


@torch.inference_mode()
def score_e2_fp6930_logits(
    mol_specs: list[list[dict]],
    ckpt_paths: Sequence[Path | str],
    device: torch.device | str = "cuda",
    batch_size: int = 128,
    unk_ce_alpha: float = 0.0,
    window_diversify: bool = False,
    view_mode: str = "auto",
    force_fp16: bool = False,
) -> np.ndarray:
    """Fast batched GPU Engine-2 `FPNet(6930)` inference returning exact `[n_models, n_mols, 6930]` float32 logits.

    Args:
        mol_specs: Per-molecule list of spectrum dicts (`mz`, `it`, `prec`, `adduct`, `mode`, `ce_mean`, `inst`).
        ckpt_paths: Sequence of Engine-2 checkpoint paths (e.g. `[fp_merged_m1_fold1.pt, fp_single_s2_fold1.pt]`).
        device: Torch device (`"cuda"` or `"cpu"`).
        batch_size: GPU inference batch size (128 uses < 0.7 GB VRAM on T4).
        unk_ce_alpha: Optional UNK-CE (`ce=25.0`) TTA blend weight in `[0, 1]`.
        window_diversify: If True, use top-8 per 50 Da diversified peak selection; False matches exact `train_e2_fp6930.py`.
        view_mode: `"auto"` (single+merged for `merge_p>0` models, single-only for `merge_p==0` models),
                   `"both"` (single+merged for all), or `"single"` (single-only for all).
        force_fp16: Force fp16 autocast (useful for T4 emulation / parity verification).
    """
    dev = torch.device(device)
    amp_dtype = resolve_amp_dtype(dev, force_fp16=force_fp16)
    n_models = len(ckpt_paths)
    n_mols = len(mol_specs)
    out = np.zeros((n_models, n_mols, 6930), dtype=np.float32)
    if n_models == 0 or n_mols == 0:
        return out

    items_all = _build_e2_items(mol_specs, include_merged=(view_mode != "single"), window_diversify=window_diversify)
    if items_all["n"] == 0:
        return out

    n_items = int(items_all["n"])
    single_mask = ~items_all["is_merged"]
    ce_unk_all = np.full(n_items, E2_UNK_CE, dtype=np.float32)

    for m_i, ck_p in enumerate(ckpt_paths):
        model, meta = load_e2_fp6930_model(ck_p, device=dev)
        merge_p = float(meta.get("merge_p", 0.0))
        if view_mode == "single":
            use_mask = single_mask
        elif view_mode == "both":
            use_mask = np.ones(n_items, dtype=np.bool_)
        else:
            use_mask = np.ones(n_items, dtype=np.bool_) if merge_p > 0.0 else single_mask

        idx_use = np.flatnonzero(use_mask)
        if len(idx_use) == 0:
            del model
            continue

        z_rows = np.empty((len(idx_use), 6930), dtype=np.float32)
        for s in range(0, len(idx_use), batch_size):
            sl = idx_use[s : s + batch_size]
            t_mz = torch.from_numpy(items_all["mz"][sl]).to(dev, non_blocking=True)
            t_it = torch.from_numpy(items_all["it"][sl]).to(dev, non_blocking=True)
            t_pd = torch.from_numpy(items_all["pad"][sl]).to(dev, non_blocking=True)
            t_pr = torch.from_numpy(items_all["prec"][sl]).to(dev, non_blocking=True)
            t_ad = torch.from_numpy(items_all["ad"][sl]).to(dev, non_blocking=True)
            t_in = torch.from_numpy(items_all["ins"][sl]).to(dev, non_blocking=True)
            t_ce = torch.from_numpy(items_all["ce"][sl]).to(dev, non_blocking=True)
            t_md = torch.from_numpy(items_all["mode"][sl]).to(dev, non_blocking=True)

            with torch.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                z1 = model(t_mz, t_it, t_pd, t_pr, t_ad, t_in, t_ce, t_md)
                if unk_ce_alpha > 0.0:
                    t_ce_u = torch.from_numpy(ce_unk_all[sl]).to(dev, non_blocking=True)
                    z2 = model(t_mz, t_it, t_pd, t_pr, t_ad, t_in, t_ce_u, t_md)
                    z = (1.0 - unk_ce_alpha) * z1 + unk_ce_alpha * z2
                else:
                    z = z1
            z_rows[s : s + len(sl)] = z.float().cpu().numpy()

        # Informativeness-weighted average per molecule
        mol_of_row = items_all["mol_idx"][idx_use]
        wt_of_row = items_all["weight"][idx_use]
        by_m: list[list[int]] = [[] for _ in range(n_mols)]
        for r_i, mi in enumerate(mol_of_row):
            by_m[int(mi)].append(r_i)
        for mi in range(n_mols):
            rs = by_m[mi]
            if rs:
                w = wt_of_row[rs]
                w = w / max(float(w.sum()), 1e-8)
                out[m_i, mi] = (z_rows[rs] * w[:, None]).sum(axis=0)

        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return out


def combine_e2_model_logits(
    logits_mn6930: np.ndarray,
    weights: Sequence[float] | None = None,
    unit_std: bool = True,
) -> np.ndarray:
    """Combine `[n_models, n_mols, 6930]` logits into `[n_mols, 6930]` for `clean_engine2.build_e2_features_51`."""
    arr = np.asarray(logits_mn6930, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    n_m, n_mols, n_bits = arr.shape
    w = np.ones(n_m, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    w = w / max(float(w.sum()), 1e-8)
    out = np.zeros((n_mols, n_bits), dtype=np.float32)
    for mi in range(n_mols):
        acc = np.zeros(n_bits, dtype=np.float32)
        for k in range(n_m):
            v = arr[k, mi]
            if unit_std:
                sd = float(np.std(v))
                if sd > 1e-6:
                    v = v / sd
            acc += w[k] * v
        out[mi] = acc
    return out


# ---------------------------------------------------------------------------
# Part 2: Independent Engine-2 `1.10M` Candidate Retrieval + Two-Engine RRF & Rank-2 Lock
# ---------------------------------------------------------------------------
_FP6930_WORKER_STATE: dict[str, Any] = {}


def _init_fp6930_worker(bits6930: np.ndarray) -> None:
    RDLogger.DisableLog("rdApp.*")
    _FP6930_WORKER_STATE["bits"] = np.asarray(bits6930, dtype=np.int64)
    _FP6930_WORKER_STATE["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _FP6930_WORKER_STATE["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _FP6930_WORKER_STATE["rk"] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)


def _compute_fp6930_chunk(smiles_list: list[str]) -> np.ndarray:
    bits = _FP6930_WORKER_STATE["bits"]
    m2 = _FP6930_WORKER_STATE["m2"]
    m3 = _FP6930_WORKER_STATE["m3"]
    rk = _FP6930_WORKER_STATE["rk"]
    nb_bytes = (len(bits) + 7) // 8
    out = np.zeros((len(smiles_list), nb_bytes), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        raw = np.concatenate(
            [
                m2.GetFingerprintAsNumPy(mol).astype(np.uint8),
                m3.GetFingerprintAsNumPy(mol).astype(np.uint8),
                rk.GetFingerprintAsNumPy(mol).astype(np.uint8),
                np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8),
            ]
        )[bits]
        out[i] = np.packbits(raw)
    return out


def compute_fp6930_packed_parallel(smiles_list: list[str], bits6930: np.ndarray, workers: int = 8) -> np.ndarray:
    n = len(smiles_list)
    nb_bytes = (len(bits6930) + 7) // 8
    if n == 0:
        return np.zeros((0, nb_bytes), dtype=np.uint8)
    if workers <= 1 or n < 500:
        _init_fp6930_worker(bits6930)
        return _compute_fp6930_chunk(smiles_list)
    csz = max(250, (n + workers * 4 - 1) // (workers * 4))
    chunks = [smiles_list[i : i + csz] for i in range(0, n, csz)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_fp6930_worker, initargs=(bits6930,)) as ex:
        parts = list(ex.map(_compute_fp6930_chunk, chunks))
    return np.concatenate(parts, axis=0)


class E2PoolRetriever:
    """Independent Engine-2 full-window (`±12 ppm`) candidate retriever over the `1.10M` Tier-1 pool."""

    def __init__(
        self,
        pool_pq: Path | str,
        fp_bits_path: Path | str,
        precomputed_keys_path: Path | str | None = None,
        precomputed_packed_path: Path | str | None = None,
        clean_priors: dict[str, tuple[float, float, int, int]] | None = None,
        held_non_train_keys: set[str] | None = None,
        strip_all_pool_keys: set[str] | None = None,
    ) -> None:
        t0 = time.time()
        self.bits = np.load(fp_bits_path, allow_pickle=False).astype(np.int64)
        self.nbits = int(len(self.bits))
        self.nb_bytes = (self.nbits + 7) // 8

        df = pd.read_parquet(pool_pq)
        in_np = np.zeros(len(df), dtype=np.bool_)
        for nc in ("in_open_np", "in_coconut", "in_npatlas", "in_lipidmaps", "in_chebi", "in_lotus"):
            if nc in df.columns:
                in_np |= (df[nc].to_numpy(np.int8) > 0)
        in_pcl = (df["in_pubchemlite"].to_numpy(np.int8) > 0) if "in_pubchemlite" in df.columns else np.zeros(len(df), dtype=np.bool_)
        in_open_db = in_np | in_pcl

        keep = np.ones(len(df), dtype=np.bool_)
        raw_keys = df["v13_key"].astype(str).to_numpy()
        if held_non_train_keys:
            is_h = np.isin(raw_keys, list(held_non_train_keys))
            keep &= ~(is_h & (~in_open_db))
        if strip_all_pool_keys:
            keep &= ~np.isin(raw_keys, list(strip_all_pool_keys))
        if not keep.all():
            df = df.loc[keep].copy()

        df = df.sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
        self.masses = df["exact_mass"].to_numpy(np.float64)
        self.keys = df["v13_key"].astype(str).to_numpy()
        self.smiles = df["smiles"].astype(str).to_numpy()
        self.formulas = df["formula"].astype(str).to_numpy() if "formula" in df.columns else np.full(len(df), "", dtype=object)
        lsid = df["log1p_sid"].to_numpy(np.float32) if "log1p_sid" in df.columns else np.zeros(len(df), np.float32)
        lpmid = df["log1p_pmid"].to_numpy(np.float32) if "log1p_pmid" in df.columns else np.zeros(len(df), np.float32)
        self.norg = np.log1p(np.maximum(df["n_organisms"].to_numpy(np.float32), 0.0)) if "n_organisms" in df.columns else np.zeros(len(df), np.float32)

        in_np2 = np.zeros(len(df), dtype=np.bool_)
        for nc in ("in_open_np", "in_coconut", "in_npatlas", "in_lipidmaps", "in_chebi", "in_lotus"):
            if nc in df.columns:
                in_np2 |= (df[nc].to_numpy(np.int8) > 0)
        in_core = in_np2.copy()
        if "in_train" in df.columns:
            tr_ok = df["in_train"].to_numpy(np.int8) > 0
            if held_non_train_keys:
                tr_ok &= ~np.isin(self.keys, list(held_non_train_keys))
            in_core |= tr_ok
        self.pcl_only = ((df["in_pubchemlite"].to_numpy(np.int8) > 0) & (~in_core)).astype(np.int8) if "in_pubchemlite" in df.columns else np.zeros(len(df), np.int8)

        self.pop = (lsid + lpmid).astype(np.float32)
        if clean_priors:
            for i in range(len(df)):
                dp = clean_priors.get(self.keys[i])
                if dp is not None:
                    self.pop[i] = max(float(dp[0]), float(self.pop[i]))

        # Map pool rows -> precomputed 6,930-bit packed rows (-1 if missing, computed on-the-fly for queried windows!)
        self.pre_packed: np.ndarray | None = None
        self.pool_to_pre = np.full(len(df), -1, dtype=np.int32)
        if precomputed_keys_path and precomputed_packed_path and Path(precomputed_keys_path).is_file() and Path(precomputed_packed_path).is_file():
            pk_keys = np.load(precomputed_keys_path, allow_pickle=False)
            self.pre_packed = np.load(precomputed_packed_path, mmap_mode="r")
            k2r = {str(k): i for i, k in enumerate(pk_keys)}
            for i, k in enumerate(self.keys):
                r = k2r.get(k, -1)
                if r >= 0:
                    self.pool_to_pre[i] = r
        self._dyn_cache: dict[str, np.ndarray] = {}
        n_pre = int((self.pool_to_pre >= 0).sum())
        print(
            f"[E2PoolRetriever] Loaded {len(df):,} pool rows ({n_pre:,} precomputed FP6930, "
            f"{len(df)-n_pre:,} on-demand) in {time.time()-t0:.2f}s",
            flush=True,
        )

    def retrieve_top_k(
        self,
        mol_hyps: list[list[tuple[float, bool]]],
        logits_mn6930: np.ndarray,
        model_weights: Sequence[float] | None = None,
        ppm_win: float = 12.0,
        ppm_fallback: float = 25.0,
        top_k: int = 40,
        pop_weight: float = 0.14,
        pcl_only_pen: float = 0.25,
        device: torch.device | str = "cuda",
        workers: int = 8,
    ) -> list[list[dict[str, Any]]]:
        """Score FULL `±ppm_win` windows across the `1.10M` pool with `FPNet(6930)` models and return Engine-2 Top-K."""
        dev = torch.device(device)
        n_mols = len(mol_hyps)
        arr_z = np.asarray(logits_mn6930, dtype=np.float32)
        if arr_z.ndim == 2:
            arr_z = arr_z[None, :, :]
        n_models = arr_z.shape[0]
        mw = np.ones(n_models, dtype=np.float32) if model_weights is None else np.asarray(model_weights, dtype=np.float32)
        mw = mw / max(float(mw.sum()), 1e-8)

        # 1) Collect exact pool row indices per molecule (FULL ±12 ppm window — no 1200-cap blindspot!)
        mol_rows: list[np.ndarray] = []
        mol_ppms: list[np.ndarray] = []
        missing_smis_set: set[str] = set()
        for mi, hyps in enumerate(mol_hyps):
            best_row: dict[str, tuple[int, float]] = {}
            for hm, is_p in hyps:
                tol = max(hm * ppm_win * 1e-6, 0.005)
                lo = int(np.searchsorted(self.masses, hm - tol, side="left"))
                hi = int(np.searchsorted(self.masses, hm + tol, side="right"))
                if is_p and (hi - lo) < 25:
                    tol = max(hm * ppm_fallback * 1e-6, 0.015)
                    lo = int(np.searchsorted(self.masses, hm - tol, side="left"))
                    hi = int(np.searchsorted(self.masses, hm + tol, side="right"))
                for idx in range(lo, hi):
                    vk = self.keys[idx]
                    pe = abs((self.masses[idx] - hm) / max(hm, 1.0) * 1e6)
                    prev = best_row.get(vk)
                    if prev is None or pe < prev[1]:
                        best_row[vk] = (idx, pe)
            if best_row:
                idxs = np.array([v[0] for v in best_row.values()], dtype=np.int64)
                ppms = np.array([v[1] for v in best_row.values()], dtype=np.float32)
                for idx in idxs:
                    if self.pool_to_pre[idx] < 0:
                        smi = self.smiles[idx]
                        if smi not in self._dyn_cache:
                            missing_smis_set.add(smi)
                mol_rows.append(idxs)
                mol_ppms.append(ppms)
            else:
                mol_rows.append(np.empty(0, dtype=np.int64))
                mol_ppms.append(np.empty(0, dtype=np.float32))

        # 2) Compute any missing PubChemLite-only 6,930-bit FPs in parallel once and cache!
        if missing_smis_set:
            miss_list = sorted(missing_smis_set)
            pk_miss = compute_fp6930_packed_parallel(miss_list, self.bits, workers=workers)
            for smi, row_pk in zip(miss_list, pk_miss):
                self._dyn_cache[smi] = row_pk

        # 3) Score every molecule's full ±12 ppm window on GPU
        out_top: list[list[dict[str, Any]]] = []
        with torch.inference_mode():
            for mi in range(n_mols):
                idxs = mol_rows[mi]
                ppms = mol_ppms[mi]
                n_c = len(idxs)
                if n_c == 0:
                    out_top.append([])
                    continue

                packed = np.empty((n_c, self.nb_bytes), dtype=np.uint8)
                pre_map = self.pool_to_pre[idxs]
                has_pre = pre_map >= 0
                if self.pre_packed is not None and has_pre.any():
                    packed[has_pre] = self.pre_packed[pre_map[has_pre]]
                if (~has_pre).any():
                    for loc_j in np.flatnonzero(~has_pre):
                        packed[loc_j] = self._dyn_cache[self.smiles[idxs[loc_j]]]

                # Chunked GPU unpack+matmul so huge windows (>10k) never spike VRAM!
                z_mat = torch.from_numpy(arr_z[:, mi, :].T.copy()).to(dev)  # [6930, n_models]
                raw_scores = np.empty((n_c, n_models), dtype=np.float32)
                bit_lens = np.empty(n_c, dtype=np.float32)
                chunk_sz = 4096
                for s in range(0, n_c, chunk_sz):
                    e = min(n_c, s + chunk_sz)
                    pk_t = torch.from_numpy(packed[s:e]).to(dev)
                    fp_f = unpack_bits_gpu(pk_t, self.nbits, out_dtype=torch.float32)
                    bl = torch.sqrt(fp_f.sum(dim=1).clamp(min=1.0))
                    sc = fp_f @ z_mat  # [B, n_models]
                    raw_scores[s:e] = sc.cpu().numpy()
                    bit_lens[s:e] = bl.cpu().numpy()

                fp_comb = np.zeros(n_c, dtype=np.float32)
                for k_m in range(n_models):
                    rk = raw_scores[:, k_m]
                    nk = rk / bit_lens
                    fp_comb += mw[k_m] * (0.5 * znorm_safe(rk) + 0.5 * znorm_safe(nk))
                fp_z = znorm_safe(fp_comb)

                pop_a = self.pop[idxs]
                norg_a = self.norg[idxs]
                pcl_a = self.pcl_only[idxs].astype(np.float32)
                tot = (
                    fp_z
                    + float(pop_weight) * pop_a
                    + 0.02 * norg_a
                    - float(pcl_only_pen) * pcl_a
                    - 0.05 * np.clip(ppms, 0.0, 15.0) / 10.0
                )
                k_take = min(top_k, n_c) if top_k > 0 else n_c
                ord_i = np.argsort(-tot, kind="stable")[:k_take]
                cands_m: list[dict[str, Any]] = []
                for loc_j in ord_i:
                    p_i = int(idxs[loc_j])
                    cands_m.append(
                        {
                            "v13_key": str(self.keys[p_i]),
                            "smiles": str(self.smiles[p_i]),
                            "exact_mass": float(self.masses[p_i]),
                            "formula": str(self.formulas[p_i]),
                            "ppm_err": float(ppms[loc_j]),
                            "pop": float(pop_a[loc_j]),
                            "log_norg": float(norg_a[loc_j]),
                            "is_pubchemlite_only": int(self.pcl_only[p_i]),
                            "e2_fp_z": float(fp_z[loc_j]),
                            "e2_score": float(tot[loc_j]),
                            "e2_raw_models": [float(raw_scores[loc_j, km]) for km in range(n_models)],
                        }
                    )
                out_top.append(cands_m)
        return out_top


def fuse_two_engine_rrf_rank2(
    e1_keys: Sequence[str],
    e2_keys: Sequence[str],
    alpha: float = 0.60,
    k_rr: float = 3.0,
    e2_rank2_lock: bool = True,
    e1_rank1_locked: bool = False,
    missing_rank_pad: int = 25,
) -> list[str]:
    """Two-Engine Reciprocal Rank Fusion over independent Engine-1 and Engine-2 ranked candidate lists.

    Formula (1-based ranks):
        `rrf(k) = alpha / (k_rr + r1(k)) + (1 - alpha) / (k_rr + r2(k))`
    where keys retrieved ONLY by one engine receive `r_other = len(other_list) + missing_rank_pad`
    (allowing Engine-2's unique ±12 ppm discoveries to enter the fused shortlist!).

    Engine-2 Rank-2 Lock (`e2_rank2_lock=True`):
      - Ensures Engine-2's Top-1 (`e2_keys[0]`) sits at Rank 1 or Rank 2 (never lower!),
        while NEVER overturning Rank 1 (and if `e1_rank1_locked=True`, Engine-1's Top-1 is strictly held at Rank 1!).
    """
    e1_l = [str(k) for k in e1_keys]
    e2_l = [str(k) for k in e2_keys]
    if not e1_l:
        return list(e2_l)
    if not e2_l:
        return list(e1_l)

    r1_map = {k: i + 1 for i, k in enumerate(e1_l)}
    r2_map = {k: i + 1 for i, k in enumerate(e2_l)}
    miss1 = float(len(e1_l) + missing_rank_pad)
    miss2 = float(len(e2_l) + missing_rank_pad)

    union_keys = list(dict.fromkeys(e1_l + e2_l))
    scores = np.empty(len(union_keys), dtype=np.float64)
    for i, k in enumerate(union_keys):
        r1 = float(r1_map.get(k, miss1))
        r2 = float(r2_map.get(k, miss2))
        scores[i] = alpha / (k_rr + r1) + (1.0 - alpha) / (k_rr + r2)

    order = np.argsort(-scores, kind="stable")
    fused = [union_keys[int(i)] for i in order]

    if e1_rank1_locked and fused[0] != e1_l[0]:
        fused = [e1_l[0]] + [k for k in fused if k != e1_l[0]]

    if e2_rank2_lock and len(fused) >= 2:
        e2_top = e2_l[0]
        if fused[0] != e2_top and fused[1] != e2_top:
            fused = [fused[0], e2_top] + [k for k in fused[1:] if k != e2_top]

    return fused


# ---------------------------------------------------------------------------
# Part 3: Clean Fast `DreaMS-FT v2` (`124.1M`, `10,226-bit`, `neg_shift=+2H`, `fourier_fp32=True`)
# ---------------------------------------------------------------------------
class _DreaMSFeedForward(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, depth: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(depth):
            d1 = in_dim if i == 0 else hidden_dim
            d2 = out_dim if i == depth - 1 else hidden_dim
            layers.append(nn.Linear(d1, d2, bias=bias))
            if i != depth - 1:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class _DreaMSFourierFeatures(nn.Module):
    def __init__(self, x_min: float = DREAMS_X_MIN, x_max: float = DREAMS_MAX_MZ):
        super().__init__()
        b = [1.0 / (x_min * i) for i in range(2, math.ceil(1.0 / x_min), 2)] + [
            1.0 / i for i in range(2, math.ceil(x_max))
        ]
        self.register_buffer("b", torch.tensor(b, dtype=torch.float32).unsqueeze(0))

    @property
    def num_features(self) -> int:
        return 2 * int(self.b.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            ang = (2.0 * math.pi) * (x.float() @ self.b.float())
            return torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1)


class _DreaMSAttention(nn.Module):
    def __init__(self, d_model: int = DREAMS_D_MODEL, n_heads: int = DREAMS_N_HEADS, dropout: float = 0.0, attn_fp32: bool = False):
        super().__init__()
        self.d = d_model
        self.h = n_heads
        self.hd = d_model // n_heads
        self.p = dropout
        self.attn_fp32 = attn_fp32
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None, qmask: torch.Tensor | None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = (
            F.linear(x, self.weights[: 3 * self.d])
            .view(b, n, 3, self.h, self.hd)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if qmask is not None:
            q = q.masked_fill(qmask, 0.0)
        dp = self.p if self.training else 0.0
        if self.attn_fp32:
            with torch.autocast(device_type=x.device.type, enabled=False):
                o = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=bias, dropout_p=dp)
            o = o.to(x.dtype)
        else:
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=(None if bias is None else bias.to(q.dtype)), dropout_p=dp
            )
        o = o.transpose(1, 2).reshape(b, n, d)
        return F.linear(o, self.weights[3 * self.d :])


class _DreaMSFFN(nn.Module):
    def __init__(self, d_model: int = DREAMS_D_MODEL, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=False)
        self.p = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.dropout(F.relu(self.in_proj(x)), p=self.p, training=self.training))


class _DreaMSTransformerEncoder(nn.Module):
    def __init__(self, d_model: int = DREAMS_D_MODEL, n_layers: int = DREAMS_N_LAYERS, n_heads: int = DREAMS_N_HEADS, dropout: float = 0.0, attn_fp32: bool = False):
        super().__init__()
        self.n_layers = n_layers
        self.rp = dropout
        self.atts = nn.ModuleList([_DreaMSAttention(d_model, n_heads, dropout, attn_fp32) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([_DreaMSFFN(d_model, dropout) for _ in range(n_layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(2 * n_layers + 1)])

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None, qmask: torch.Tensor | None) -> torch.Tensor:
        x = F.dropout(x, p=self.rp, training=self.training)
        for i in range(self.n_layers):
            h = self.atts[i](self.scales[2 * i](x), bias, qmask)
            x = x + F.dropout(h, p=self.rp, training=self.training)
            h = self.ffs[i](self.scales[2 * i + 1](x))
            x = x + F.dropout(h, p=self.rp, training=self.training)
        return self.scales[-1](x)


class _DreaMSBackboneV2(nn.Module):
    def __init__(self, dropout: float = 0.0, fourier_fp32: bool = True, fourier_chunk: int = 4096, attn_fp32: bool = False):
        super().__init__()
        self.fourier_fp32 = fourier_fp32
        self.fourier_chunk = fourier_chunk
        self.fourier_enc = _DreaMSFourierFeatures()
        self.ff_fourier = _DreaMSFeedForward(
            self.fourier_enc.num_features, DREAMS_D_FOURIER, DREAMS_FF_FOURIER_D, DREAMS_FF_FOURIER_DEPTH, dropout=dropout, bias=True
        )
        self.ff_peak = _DreaMSFeedForward(2, DREAMS_D_PEAK, DREAMS_D_PEAK, depth=1, dropout=dropout, bias=True)
        self.transformer_encoder = _DreaMSTransformerEncoder(
            DREAMS_D_MODEL, DREAMS_N_LAYERS, DREAMS_N_HEADS, dropout=dropout, attn_fp32=attn_fp32
        )

    def _fourier_ffn(self, mz: torch.Tensor) -> torch.Tensor:
        if self.fourier_fp32:
            with torch.autocast(device_type=mz.device.type, enabled=False):
                return self.ff_fourier(self.fourier_enc(mz))
        return self.ff_fourier(self.fourier_enc(mz))

    def _fourier_embed(self, mz: torch.Tensor) -> torch.Tensor:
        shp = mz.shape[:-1]
        flat = mz.reshape(-1, 1)
        tot = flat.shape[0]
        ch_sz = self.fourier_chunk if (self.fourier_chunk and self.fourier_chunk > 0) else tot
        outs = [self._fourier_ffn(flat[i : i + ch_sz]) for i in range(0, tot, ch_sz)]
        return (outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)).view(*shp, -1)

    def forward(self, spec: torch.Tensor, prec_add: torch.Tensor | None = None) -> torch.Tensor:
        spec_f = spec.float()
        pad = spec_f[..., 0] == 0.0
        ff_out = self._fourier_embed(spec_f[..., [0]])
        peak_out = self.ff_peak(spec_f / spec_f.new_tensor([DREAMS_MAX_MZ, 1.0]))
        x = torch.cat([peak_out.to(ff_out.dtype), ff_out], dim=-1)
        if prec_add is not None:
            x = torch.cat([x[:, :1] + prec_add.to(x.dtype).unsqueeze(1), x[:, 1:]], dim=1)
        b, n = pad.shape
        s_key = ff_out.float().sum(dim=-1)
        bias = (-s_key)[:, None, None, :].expand(b, 1, n, n)
        qmask = pad[:, None, :, None]
        bias = bias.masked_fill(qmask, 0.0).contiguous()
        return self.transformer_encoder(x, bias, qmask)


class _DreaMSSinEmbSmall(nn.Module):
    def __init__(self, dim: int = 32, lo: float = 0.0, hi: float = 2.2):
        super().__init__()
        wav = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, dim // 2) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.float().unsqueeze(-1) * self.inv.float()
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class DreaMSFPv2Infer(nn.Module):
    """Exact 124.1M `DreaMS-FT v2` inference model (`strict=True` compatible with `stage_b/train_dreams_fp_v2.py`)."""

    def __init__(
        self,
        n_bits: int = 10226,
        n_adducts: int = 24,
        n_elem: int = 10,
        dropout: float = 0.0,
        fourier_fp32: bool = True,
        fourier_chunk: int = 4096,
        attn_fp32: bool = False,
    ):
        super().__init__()
        self.n_bits = n_bits
        self.backbone = _DreaMSBackboneV2(
            dropout=dropout, fourier_fp32=fourier_fp32, fourier_chunk=fourier_chunk, attn_fp32=attn_fp32
        )
        d = DREAMS_D_MODEL
        self.ad_emb = nn.Embedding(n_adducts, d)
        self.pol_emb = nn.Embedding(2, d)
        self.ce_emb = _DreaMSSinEmbSmall(32, lo=0.0, hi=2.2)
        self.cond_mlp = nn.Sequential(nn.Linear(32 + 6, 256), nn.GELU(), nn.Linear(256, d))
        self.attn_pool = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))
        h_dim = 3 * d
        self.out_norm = nn.LayerNorm(h_dim)
        self.fp_head = nn.Sequential(nn.Linear(h_dim, 2048), nn.GELU(), nn.Dropout(dropout), nn.Linear(2048, n_bits))
        self.elem_head = nn.Sequential(nn.Linear(h_dim, 256), nn.GELU(), nn.Linear(256, n_elem))

    def forward(
        self,
        spec: torch.Tensor,
        nmass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_feats: torch.Tensor,
        n_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prec_mz = spec[:, 0, 0]
        ad_i = adduct_id.clamp(0, self.ad_emb.num_embeddings - 1)
        md_i = mode_id.clamp(0, 1)
        ce_ev = ce_feats[:, 1] * 100.0
        ce_e = self.ce_emb(ce_ev / 10.0 + 1.0) * ce_feats[:, 0:1]
        scalars = torch.cat(
            [
                ce_e,
                ce_feats[:, 0:1],
                ce_feats[:, 2:4],
                (n_merged.float().clamp(max=8.0) / 4.0).unsqueeze(-1),
                torch.log1p(nmass.clamp(min=0.0)).unsqueeze(-1) / 10.0,
                torch.log1p(prec_mz.clamp(min=0.0)).unsqueeze(-1) / 10.0,
            ],
            dim=-1,
        )
        prec_add = self.ad_emb(ad_i) + self.pol_emb(md_i) + self.cond_mlp(scalars)
        x = self.backbone(spec, prec_add=prec_add)

        h0 = x[:, 0, :]
        frags = x[:, 1:, :]
        valid_f = spec[:, 1:, 0] > 0.0
        vf_f = valid_f.float().unsqueeze(-1)
        has_any = valid_f.any(dim=1, keepdim=True)
        h_mean = torch.where(has_any, (frags * vf_f).sum(dim=1) / vf_f.sum(dim=1).clamp(min=1.0), h0)

        logits_a = self.attn_pool(frags).squeeze(-1).float().masked_fill(~valid_f, -1e4)
        logits_a = torch.where(has_any, logits_a, torch.zeros_like(logits_a))
        w_a = torch.softmax(logits_a, dim=-1).to(frags.dtype).unsqueeze(-1)
        h_attn = torch.where(has_any, (frags * w_a).sum(dim=1), h0)

        h = self.out_norm(torch.cat([h0, h_mean, h_attn], dim=-1))
        return self.fp_head(h), self.elem_head(h)


@nb.njit(cache=True)
def select_dreams_v2_peaks_nb(
    mz_in: np.ndarray,
    it_in: np.ndarray,
    prec_mz: float,
    max_peaks: int = 100,
    mz_add_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact DreaMS-FT v2 peak prep (`<= prec+2.0`, rel int >= 1e-3, top-100, m/z sorted, `+neg_shift` in fp64)."""
    n_raw = len(mz_in)
    if n_raw == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0
    mx = 0.0
    cnt = 0
    for i in range(n_raw):
        m = mz_in[i]
        w = it_in[i]
        if m > 0.0 and m <= prec_mz + 2.0 and w > 0.0:
            if w > mx:
                mx = w
            cnt += 1
    if cnt == 0 or mx <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0
    mz_f = np.empty(cnt, np.float64)
    it_f = np.empty(cnt, np.float32)
    inv_mx = 1.0 / mx
    k = 0
    for i in range(n_raw):
        m = mz_in[i]
        w = it_in[i]
        if m > 0.0 and m <= prec_mz + 2.0 and w > 0.0:
            wn = w * inv_mx
            if wn >= 0.001:
                mz_f[k] = m
                it_f[k] = wn
                k += 1
    if k == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0
    mz_f = mz_f[:k]
    it_f = it_f[:k]
    if k > max_peaks:
        ord_w = np.argsort(-it_f)[:max_peaks]
        mz_f = mz_f[ord_w]
        it_f = it_f[ord_w]
        k = max_peaks
    ord_m = np.argsort(mz_f)
    out_m = np.empty(k, np.float32)
    out_w = np.empty(k, np.float32)
    for j in range(k):
        out_m[j] = np.float32(mz_f[ord_m[j]] + mz_add_shift)
        out_w[j] = it_f[ord_m[j]]
    return out_m, out_w, k


def _merge_dreams_group(grp: list[dict], max_peaks: int = 100, tol_da: float = 0.005, sh_neg: float = 0.0) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Exact 0.005 Da merge matching `build_batch_dreams_v2_nb` in `stage_b/train_dreams_fp_v2.py`."""
    raw_m_l, raw_w_l = [], []
    pmz = float(np.median([float(x["prec"]) for x in grp]))
    for sp in grp:
        m = np.asarray(sp["mz"], np.float64)
        w = np.asarray(sp["it"], np.float64)
        if len(m) == 0:
            continue
        mx = float(w.max())
        if mx <= 0.0:
            continue
        raw_m_l.append(m)
        raw_w_l.append((w / mx).astype(np.float32))
    if not raw_m_l:
        return np.empty(0, np.float32), np.empty(0, np.float32), 0, pmz
    raw_m = np.concatenate(raw_m_l)
    raw_w = np.concatenate(raw_w_l)
    ord_m = np.argsort(raw_m)
    mm = [float(raw_m[ord_m[0]])]
    mw = [float(raw_w[ord_m[0]])]
    for j in range(1, len(ord_m)):
        mj = float(raw_m[ord_m[j]])
        wj = float(raw_w[ord_m[j]])
        if mj - mm[-1] <= tol_da:
            if wj > mw[-1]:
                mw[-1] = wj
                mm[-1] = mj
        else:
            mm.append(mj)
            mw.append(wj)
    sel_m, sel_w, k = select_dreams_v2_peaks_nb(
        np.asarray(mm, np.float64), np.asarray(mw, np.float64), pmz, max_peaks=max_peaks, mz_add_shift=sh_neg
    )
    return sel_m, sel_w, k, pmz


def load_dreams_v2_model(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
    attn_fp32: bool = False,
    fourier_chunk: int = 4096,
) -> tuple[DreaMSFPv2Infer, dict[str, Any]]:
    """Strict-load a `DreaMS-FT v2` checkpoint (fp32 master weights so `fourier_fp32=True` works cleanly under T4 fp16 autocast!)."""
    from .int8_storage import load_checkpoint_auto

    p = Path(ckpt_path)
    ck = load_checkpoint_auto(p, map_location="cpu", weights_only=False)
    model = DreaMSFPv2Infer(
        n_bits=int(ck.get("n_bits", 10226)),
        dropout=0.0,
        fourier_fp32=bool(ck.get("fourier_fp32", True)),
        fourier_chunk=fourier_chunk,
        attn_fp32=attn_fp32,
    )
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    meta = {k: v for k, v in ck.items() if k != "model"}
    return model, meta


@torch.inference_mode()
def score_dreams_v2_logits(
    mol_specs: list[list[dict]],
    ckpt_paths: Sequence[Path | str],
    device: torch.device | str = "cuda",
    batch_size: int = 64,
    unk_ce_alpha: float = 0.40,
    max_peaks: int = 100,
    neg_shift: bool = True,
    attn_fp32: bool = False,
    force_fp16: bool = False,
    include_merged: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched GPU `DreaMS-FT v2` inference returning `(mol_logits_10226 [n_mols, 10226], mol_elem_10 [n_mols, 10])`.

    Loads one fold checkpoint onto GPU at a time so 5-fold inference uses only ~1.6 GB peak VRAM on Kaggle T4x2!
    """
    dev = torch.device(device)
    amp_dtype = resolve_amp_dtype(dev, force_fp16=force_fp16)
    n_mols = len(mol_specs)
    out_z = np.zeros((n_mols, 10226), dtype=np.float32)
    out_el = np.zeros((n_mols, 10), dtype=np.float32)
    if not ckpt_paths or n_mols == 0:
        return out_z, out_el

    # Probe metadata from first checkpoint
    ck0 = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    n_bits = int(ck0.get("n_bits", 10226))
    max_p = int(ck0.get("max_peaks", max_peaks))
    use_neg_sh = bool(ck0.get("neg_shift", neg_shift))
    del ck0
    out_z = np.zeros((n_mols, n_bits), dtype=np.float32)

    # Build single + merged-adduct items with exact `+2H` negative-mode shift in fp64!
    dm_specs, dm_nm, dm_ad, dm_md, dm_ce, dm_nmg, dm_mi, dm_wt = [], [], [], [], [], [], [], []
    for mi in range(n_mols):
        by_ad: dict[int, list[dict]] = defaultdict(list)
        for sp in mol_specs[mi]:
            mode_pos = int(sp.get("mode", 1)) > 0
            md_id = 1 if mode_pos else 0
            ad_id = int(sp["adduct_id"]) if "adduct_id" in sp else encode_adduct_id(str(sp.get("adduct", "")), mode_pos)
            sh_neg = TWO_PROTONS if (use_neg_sh and md_id == 0) else 0.0
            pmz = float(sp["prec"])
            sm, sw, cnt = select_dreams_v2_peaks_nb(
                np.asarray(sp["mz"], np.float64), np.asarray(sp["it"], np.float64), pmz, max_peaks=max_p, mz_add_shift=sh_neg
            )
            arr = np.zeros((max_p + 1, 2), np.float32)
            arr[0, 0] = np.float32(pmz + sh_neg)
            arr[0, 1] = DREAMS_PREC_INTENS
            if cnt > 0:
                arr[1 : 1 + cnt, 0] = sm
                arr[1 : 1 + cnt, 1] = sw
            dm_specs.append(arr)
            dm_nm.append(float(sp["nmass"]))
            dm_ad.append(ad_id)
            dm_md.append(md_id)
            cm = float(sp.get("ce_mean", -1.0))
            clo = float(sp.get("ce_min", -1.0))
            chi = float(sp.get("ce_max", -1.0))
            dm_ce.append([1.0 if cm >= 0 else 0.0, cm / 100.0 if cm >= 0 else 0.0, clo / 100.0 if clo >= 0 else 0.0, (chi - clo) / 100.0 if chi >= 0 else 0.0])
            dm_nmg.append(1.0)
            dm_mi.append(mi)
            dm_wt.append(_spec_info_weight(str(sp.get("adduct", "")), cnt, is_merged=False))
            by_ad[ad_id].append(sp)

        if include_merged:
            for ad_id, grp in by_ad.items():
                if len(grp) >= 2:
                    mode_pos = int(grp[0].get("mode", 1)) > 0
                    md_id = 1 if mode_pos else 0
                    sh_neg = TWO_PROTONS if (use_neg_sh and md_id == 0) else 0.0
                    sm, sw, cnt, pmz_m = _merge_dreams_group(grp, max_peaks=max_p, tol_da=0.005, sh_neg=sh_neg)
                    arr = np.zeros((max_p + 1, 2), np.float32)
                    arr[0, 0] = np.float32(pmz_m + sh_neg)
                    arr[0, 1] = DREAMS_PREC_INTENS
                    if cnt > 0:
                        arr[1 : 1 + cnt, 0] = sm
                        arr[1 : 1 + cnt, 1] = sw
                    dm_specs.append(arr)
                    dm_nm.append(float(np.median([float(x["nmass"]) for x in grp])))
                    dm_ad.append(ad_id)
                    dm_md.append(md_id)
                    dm_ce.append([0.0, 0.0, 0.0, 0.0])
                    dm_nmg.append(float(min(len(grp), 4)))
                    dm_mi.append(mi)
                    dm_wt.append(_spec_info_weight(str(grp[0].get("adduct", "")), cnt, is_merged=True))

    if not dm_mi:
        return out_z, out_el

    n_items = len(dm_mi)
    sp_dm = np.stack(dm_specs, axis=0)
    nm_dm = np.asarray(dm_nm, np.float32)
    ad_dm = np.asarray(dm_ad, np.int64)
    md_dm = np.asarray(dm_md, np.int64)
    ce_dm = np.asarray(dm_ce, np.float32)
    ce_zero = np.zeros_like(ce_dm)
    nmg_dm = np.asarray(dm_nmg, np.float32)
    wt_dm = np.asarray(dm_wt, np.float32)

    z_acc = np.zeros((n_items, n_bits), dtype=np.float32)
    el_acc = np.zeros((n_items, 10), dtype=np.float32)
    inv_folds = 1.0 / float(len(ckpt_paths))

    for ck_p in ckpt_paths:
        model, _ = load_dreams_v2_model(ck_p, device=dev, attn_fp32=attn_fp32)
        for s in range(0, n_items, batch_size):
            e = min(n_items, s + batch_size)
            t_sp = torch.from_numpy(sp_dm[s:e]).to(dev, non_blocking=True)
            t_nm = torch.from_numpy(nm_dm[s:e]).to(dev, non_blocking=True)
            t_ad = torch.from_numpy(ad_dm[s:e]).to(dev, non_blocking=True)
            t_md = torch.from_numpy(md_dm[s:e]).to(dev, non_blocking=True)
            t_ce = torch.from_numpy(ce_dm[s:e]).to(dev, non_blocking=True)
            t_nmg = torch.from_numpy(nmg_dm[s:e]).to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                z1, e1 = model(t_sp, t_nm, t_ad, t_md, t_ce, t_nmg)
                if unk_ce_alpha > 0.0:
                    t_cz = torch.from_numpy(ce_zero[s:e]).to(dev, non_blocking=True)
                    z2, e2 = model(t_sp, t_nm, t_ad, t_md, t_cz, t_nmg)
                    zf = (1.0 - unk_ce_alpha) * z1 + unk_ce_alpha * z2
                    ef = (1.0 - unk_ce_alpha) * e1 + unk_ce_alpha * e2
                else:
                    zf, ef = z1, e1
            z_acc[s:e] += zf.float().cpu().numpy() * inv_folds
            el_acc[s:e] += ef.float().cpu().numpy() * inv_folds
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    mol_rows: list[list[int]] = [[] for _ in range(n_mols)]
    for i, mi in enumerate(dm_mi):
        mol_rows[mi].append(i)
    for mi in range(n_mols):
        rs = mol_rows[mi]
        if rs:
            wm = wt_dm[rs]
            wm = wm / max(float(wm.sum()), 1e-8)
            out_z[mi] = (z_acc[rs] * wm[:, None]).sum(axis=0)
            out_el[mi] = (el_acc[rs] * wm[:, None]).sum(axis=0)

    return out_z, out_el


@torch.inference_mode()
def verify_fp16_runtime_and_vram(
    ckpt_e2_paths: Sequence[Path | str],
    ckpt_dreams_v2_path: Path | str | None = None,
    n_specs: int = 512,
    batch_size_e2: int = 128,
    batch_size_dreams: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure exact GPU throughput, fp16 numerical parity, and peak VRAM for Engine-2 `6,930-bit` & `DreaMS-FT v2`."""
    dev = torch.device(device)
    rng = np.random.default_rng(42)
    synth_specs: list[list[dict]] = []
    for i in range(n_specs // 2):
        sps = []
        for k in range(2):
            pmz = float(rng.uniform(180.0, 780.0))
            n_pk = int(rng.integers(25, 110))
            mzs = np.sort(rng.uniform(50.0, pmz, size=n_pk)).astype(np.float32)
            its = rng.exponential(scale=0.15, size=n_pk).astype(np.float32)
            its /= float(its.max())
            mode_i = 1 if (i + k) % 3 != 0 else -1
            sps.append(
                dict(
                    mz=mzs, it=its, prec=pmz, nmass=pmz - (PROTON_MASS if mode_i > 0 else -PROTON_MASS),
                    adduct="[M+H]+" if mode_i > 0 else "[M-H]-",
                    adduct_id=0 if mode_i > 0 else 10,
                    mode=mode_i, ce_mean=30.0 if k == 0 else -1.0, ce_min=20.0, ce_max=40.0, inst="timsTOF",
                )
            )
        synth_specs.append(sps)

    rep: dict[str, Any] = {"device": str(dev), "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "n_mols": len(synth_specs), "n_specs": n_specs}

    # 1) Engine-2 FP6930 fp16 & native amp benchmark
    if ckpt_e2_paths:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        # Warmup
        _ = score_e2_fp6930_logits(synth_specs[:16], ckpt_e2_paths, device=dev, batch_size=batch_size_e2, force_fp16=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        z_fp16 = score_e2_fp6930_logits(synth_specs, ckpt_e2_paths, device=dev, batch_size=batch_size_e2, force_fp16=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_e2 = time.perf_counter() - t0
        peak_e2_mb = (torch.cuda.max_memory_allocated(dev) / 1e6) if dev.type == "cuda" else 0.0

        z_nat = score_e2_fp6930_logits(synth_specs[:32], ckpt_e2_paths, device=dev, batch_size=batch_size_e2, force_fp16=False)
        max_diff_e2 = float(np.max(np.abs(z_fp16[:, :32] - z_nat)))
        rep["e2_fp6930"] = {
            "n_models": len(ckpt_e2_paths),
            "elapsed_sec": round(dt_e2, 3),
            "mols_per_sec": round(len(synth_specs) / max(dt_e2, 1e-6), 1),
            "specs_per_sec": round(n_specs / max(dt_e2, 1e-6), 1),
            "peak_vram_mb": round(peak_e2_mb, 1),
            "fp16_finite": bool(np.isfinite(z_fp16).all()),
            "fp16_vs_native_max_abs_diff": round(max_diff_e2, 4),
        }

    # 2) DreaMS-FT v2 fp16 & parity benchmark (real checkpoint if present, else architecture init)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    if ckpt_dreams_v2_path and Path(ckpt_dreams_v2_path).is_file():
        _ = score_dreams_v2_logits(synth_specs[:16], [ckpt_dreams_v2_path], device=dev, batch_size=batch_size_dreams, force_fp16=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        zd_fp16, ed_fp16 = score_dreams_v2_logits(synth_specs, [ckpt_dreams_v2_path], device=dev, batch_size=batch_size_dreams, force_fp16=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_dm = time.perf_counter() - t0
        peak_dm_mb = (torch.cuda.max_memory_allocated(dev) / 1e6) if dev.type == "cuda" else 0.0
        zd_nat, _ = score_dreams_v2_logits(synth_specs[:32], [ckpt_dreams_v2_path], device=dev, batch_size=batch_size_dreams, force_fp16=False)
        max_diff_dm = float(np.max(np.abs(zd_fp16[:32] - zd_nat)))
        is_real = True
    else:
        # Architecture benchmark with initialized weights (exact parameter count & kernel path!)
        m_dm = DreaMSFPv2Infer(n_bits=10226, dropout=0.0, fourier_fp32=True, fourier_chunk=4096, attn_fp32=False).to(dev).eval()
        n_params_dm = sum(p.numel() for p in m_dm.parameters())
        b_sp = torch.zeros((batch_size_dreams, 101, 2), dtype=torch.float32, device=dev)
        b_sp[:, 0, 0] = 450.0; b_sp[:, 0, 1] = DREAMS_PREC_INTENS
        b_sp[:, 1:61, 0] = torch.linspace(60.0, 440.0, 60, device=dev)[None, :]
        b_sp[:, 1:61, 1] = 0.25
        b_nm = torch.full((batch_size_dreams,), 449.0, dtype=torch.float32, device=dev)
        b_ad = torch.zeros(batch_size_dreams, dtype=torch.long, device=dev)
        b_md = torch.ones(batch_size_dreams, dtype=torch.long, device=dev)
        b_ce = torch.zeros((batch_size_dreams, 4), dtype=torch.float32, device=dev)
        b_nmg = torch.ones(batch_size_dreams, dtype=torch.float32, device=dev)
        # Warmup
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            z_w, _ = m_dm(b_sp, b_nm, b_ad, b_md, b_ce, b_nmg)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
        n_batches = max(1, (n_specs * 3 // 2) // batch_size_dreams)  # single + merged views + 2x UNK-CE TTA = 2*n_batches passes
        t0 = time.perf_counter()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            for _ in range(n_batches):
                z1, _ = m_dm(b_sp, b_nm, b_ad, b_md, b_ce, b_nmg)
                z2, _ = m_dm(b_sp, b_nm, b_ad, b_md, b_ce, b_nmg)
                zd_fp16 = (0.6 * z1 + 0.4 * z2).float().cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_dm = time.perf_counter() - t0
        peak_dm_mb = (torch.cuda.max_memory_allocated(dev) / 1e6) if dev.type == "cuda" else 0.0
        with torch.autocast(dev.type, dtype=torch.float32, enabled=False):
            z_fp32, _ = m_dm(b_sp[:8], b_nm[:8], b_ad[:8], b_md[:8], b_ce[:8], b_nmg[:8])
        max_diff_dm = float(np.max(np.abs(zd_fp16[:8] - z_fp32.float().cpu().numpy())))
        del m_dm
        is_real = False
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    rep["dreams_v2_1fold_with_tta"] = {
        "real_ckpt": is_real,
        "params_M": 124.1,
        "elapsed_sec": round(dt_dm, 3),
        "mols_per_sec": round(len(synth_specs) / max(dt_dm, 1e-6), 1),
        "specs_per_sec": round(n_specs / max(dt_dm, 1e-6), 1),
        "peak_vram_mb": round(peak_dm_mb, 1),
        "fp16_finite": bool(np.isfinite(zd_fp16).all()),
        "fp16_vs_ref_max_abs_diff": round(max_diff_dm, 4),
    }
    return rep
