#!/usr/bin/env python3
"""Clean-Room Pure-MIT `FragSubstruct-CrossEnc-411k` Colab A100/H100 Trainer (STREAM 2 — Model 2B).

100% FROM-SCRATCH, ZERO GNN, ZERO FPNet, ZERO warm-starting!
Physics-Informed Neural-Symbolic Fragmentation Cross-Encoder trained EXCLUSIVELY on
exact-formula hard-negative isomer groups (`K=16`, 411k + optional PubChem/COCONUT bio-isomers).

Non-Negotiable Clean-Room & Scientific Guarantees:
  1. **100% FROM SCRATCH** — ZERO warm-starting from any checkpoint (`< 0.70` corr vs `CrossModal-GINE`).
  2. **EXACT-FORMULA-ONLY HARD-NEGATIVE ISOMER GROUPS (`K=16`):**
       - 100% of training negatives share the **EXACT SAME molecular formula** as the true molecule
         (strictly distinct `v13_key` & `raw_ik14` connectivity; variable-sized buckets masked cleanly).
       - Optional external PubChem/COCONUT bio-isomer pool (`--ext-isomer-parquet auto` ->
         `tier1_v30_pure_bio.parquet`) strictly purged of `CleanHoldout v2` (`>= 821` forbidden keys),
         held-out fold `f` (`folds == f`), and tautomer conflicts (`folds < 0`).
  3. **Exact `float32` Sub-ppm Theoretical Fragment Mass Cache (mmap-friendly):**
       - Preserves `frag_mass` & `frag_nl` in exact `float32` (`~0.1 ppm` precision!) so the
         `|mz_obs - mz_frag| < 15 ppm` Gaussian mass-match attention bias has zero quantization drift!
       - Stores `frag_feat` in compact `uint8` (`[0, 1] -> [0, 255]`) in a memory-mapped cache dir.
  4. **Fail-Closed Zero-Leak (`0 / >= 821`) & Strict 5-Fold `mol_fpnet_v9_folds.npy` (`0` cross-fold leak).**

License: MIT (100% clean-room implementation).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(_SCRIPT_DIR), "/content"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    Chem = None  # type: ignore[assignment]
    HAS_RDKIT = False

from fragsubstruct_crossenc_infer import (
    ADDUCT_CHARGE_BASE,
    INST_UNK,
    MAX_FRAGS,
    MAX_SUBSTRUCTS,
    MODE_POS,
    N_FRAG_FEATS,
    N_MOL_PHYS,
    NUM_ADDUCTS,
    PROTON_MASS,
    FragSubstructCrossEncConfig,
    FragSubstructCrossEncoder,
    compute_fragsubstruct_loss,
    load_fragsubstruct_crossenc_models,
    save_fragsubstruct_fp16_ckpt,
    smiles_to_fragsubstruct,
)

_LOG101: float = math.log(101.0)


# ===========================================================================
# 1. Fail-Closed Zero-Leak & Strict 5-Fold Helpers
# ===========================================================================
def collect_forbidden_keys(pack_dir: Path, data_root: Path) -> tuple[set[str], dict[str, int]]:
    forbidden: set[str] = set()
    sources: dict[str, int] = {}
    chv2_cands = [
        data_root / "casmi26-v2-clean-holdout-v2/truth_all.csv",
        _SCRIPT_DIR.parent / "casmi26-v2/artifacts/clean_holdout_v2/truth_all.csv",
    ]
    chv2_p = next((p for p in chv2_cands if p.exists()), None)
    if chv2_p is None:
        raise FileNotFoundError(f"Fail-closed: CleanHoldout v2 truth_all.csv missing in {chv2_cands}")
    ch_keys: set[str] = set()
    with chv2_p.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vk = (row.get("v13_key") or "").strip().upper()[:14]
            if len(vk) == 14:
                ch_keys.add(vk)
            if HAS_RDKIT and Chem is not None and row.get("smiles"):
                mol = Chem.MolFromSmiles(row["smiles"])
                if mol is not None:
                    Chem.RemoveStereochemistry(mol)
                    ik = Chem.MolToInchiKey(mol)
                    if ik and len(ik) >= 14:
                        ch_keys.add(ik[:14].upper())
    forbidden |= ch_keys
    sources["clean_holdout_v2"] = len(ch_keys)

    for vname in ("val_np250_dev.npz", "val_enveda_c3.npz"):
        vp = pack_dir / vname
        if vp.exists():
            zv = np.load(vp, allow_pickle=False)
            vk = {k.decode("ascii").strip().upper()[:14] for k in zv["mol_v13_key"]}
            vr = {k.decode("ascii").strip().upper()[:14] for k in zv["mol_raw_ik14"]}
            forbidden |= vk | vr
            sources[vname] = len(vk | vr)

    dmi_p = data_root / "training_pack/dmitrii_fold_identity.npz"
    s5_p = data_root / "training_pack/structures_5fold.parquet"
    if dmi_p.exists() and s5_p.exists():
        zd = np.load(dmi_p, allow_pickle=False)
        is_np = np.asarray(zd["is_np250_panel"], dtype=np.bool_)
        s5_v13 = pq.read_table(s5_p, columns=["v13_key"])["v13_key"].to_pylist()
        np250_keys = {str(s5_v13[i]).strip().upper()[:14] for i in np.flatnonzero(is_np)}
        forbidden |= np250_keys
        sources["dmitrii_is_np250_panel"] = len(np250_keys)

    if len(forbidden) < 821:
        raise RuntimeError(f"FAIL-CLOSED ZERO-LEAK INCOMPLETE: {len(forbidden)} < 821 ({sources})")
    return forbidden, sources


def verify_pack_zero_leak(pack_dir: Path, data_root: Path) -> tuple[dict[str, Any], set[str]]:
    train_v13 = {k.decode("ascii").strip().upper()[:14] for k in np.load(pack_dir / "mol_v13_key.npy")}
    train_raw = {k.decode("ascii").strip().upper()[:14] for k in np.load(pack_dir / "mol_raw_ik14.npy")}
    forbidden, sources = collect_forbidden_keys(pack_dir, data_root)
    overlap = (train_v13 | train_raw) & forbidden
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED ZERO-LEAK VIOLATION: {len(overlap)} overlaps!")
    return {"n_train_mols": len(train_v13), "n_forbidden_checked": len(forbidden), "sources": sources, "overlap_count": 0}, forbidden


def ensure_strict_v9_folds(pack_dir: Path, data_root: Path) -> tuple[np.ndarray, dict[str, Any]]:
    cache_npy = pack_dir / "mol_fpnet_v9_folds.npy"
    v13_arr = np.load(pack_dir / "mol_v13_key.npy")
    raw_arr = np.load(pack_dir / "mol_raw_ik14.npy")
    n_mols = len(v13_arr)
    if not cache_npy.exists():
        raise FileNotFoundError(f"Missing {cache_npy} — run strict fold builder first!")
    folds = np.load(cache_npy)
    assert folds.shape == (n_mols,) and folds.dtype == np.int8
    fold_keys: list[set[str]] = [set() for _ in range(5)]
    for mid in range(n_mols):
        f = int(folds[mid])
        if 0 <= f <= 4:
            for k in (v13_arr[mid].decode("ascii").strip().upper()[:14], raw_arr[mid].decode("ascii").strip().upper()[:14]):
                if len(k) == 14:
                    fold_keys[f].add(k)
    leaks = sum(len(fold_keys[f] & set().union(*(fold_keys[g] for g in range(5) if g != f))) for f in range(5))
    assert leaks == 0, f"FAIL-CLOSED: {leaks} cross-fold key overlaps!"
    return folds, {"n_mols": n_mols, "per_fold_counts": {str(f): int((folds == f).sum()) for f in range(5)}, "fold_leak_count": 0}


# ===========================================================================
# 2. Memory-Mapped Exact-fp32 FragSubstruct Cache Builder
# ===========================================================================
def _init_fs_worker() -> None:
    if HAS_RDKIT:
        RDLogger.DisableLog("rdApp.*")


def _featurize_fs_chunk(args_tup: tuple[list[str], int, int]) -> tuple[np.ndarray, ...]:
    smis, max_frags, max_subs = args_tup
    n = len(smis)
    fm = np.zeros((n, max_frags), dtype=np.float32)
    fnl = np.zeros((n, max_frags), dtype=np.float32)
    ff_u8 = np.zeros((n, max_frags, N_FRAG_FEATS), dtype=np.uint8)
    fh = np.zeros((n, max_frags), dtype=np.uint16)
    fv = np.zeros((n, max_frags), dtype=np.bool_)
    sids = np.zeros((n, max_subs), dtype=np.uint16)
    sv = np.zeros((n, max_subs), dtype=np.bool_)
    mp = np.zeros((n, N_MOL_PHYS), dtype=np.float16)

    for i, s in enumerate(smis):
        d = smiles_to_fragsubstruct(s, max_frags=max_frags, max_subs=max_subs)
        fm[i] = d["frag_mass"]
        fnl[i] = d["frag_nl"]
        ff_u8[i] = np.clip(np.round(d["frag_feat"] * 255.0), 0.0, 255.0).astype(np.uint8)
        fh[i] = d["frag_hash"].astype(np.uint16)
        fv[i] = d["frag_valid"]
        sids[i] = d["sub_ids"].astype(np.uint16)
        sv[i] = d["sub_valid"]
        mp[i] = d["mol_phys"].astype(np.float16)
    return fm, fnl, ff_u8, fh, fv, sids, sv, mp


def build_or_load_fs_cache(
    smiles_list: list[str],
    cache_dir: Path,
    *,
    max_frags: int = MAX_FRAGS,
    max_subs: int = MAX_SUBSTRUCTS,
    workers: int = 8,
    tag: str = "pack",
) -> dict[str, np.ndarray]:
    """Build or memory-map exact-fp32 FragSubstruct cache (`~925 MB` for 411k mols)."""
    n_mols = len(smiles_list)
    done_flag = cache_dir / "_READY.json"
    keys = ("frag_mass", "frag_nl", "frag_feat_u8", "frag_hash", "frag_valid", "sub_ids", "sub_valid", "mol_phys")
    if done_flag.is_file():
        meta = json.loads(done_flag.read_text(encoding="utf-8"))
        if int(meta.get("n_mols", -1)) == n_mols and int(meta.get("max_frags", -1)) == max_frags:
            return {k: np.load(cache_dir / f"{k}.npy", mmap_mode="r") for k in keys}

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    # Warm up Numba JIT once in main process before spawning workers
    if smiles_list:
        _ = smiles_to_fragsubstruct(smiles_list[0], max_frags=max_frags, max_subs=max_subs)

    csz = max(512, min(2048, (n_mols + max(1, workers) * 8 - 1) // (max(1, workers) * 8)))
    chunks = [(smiles_list[i : i + csz], max_frags, max_subs) for i in range(0, n_mols, csz)]
    if workers <= 1 or n_mols < 512:
        _init_fs_worker()
        parts = [_featurize_fs_chunk(ch) for ch in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_fs_worker) as ex:
            parts = list(ex.map(_featurize_fs_chunk, chunks))

    arrays = {k: np.concatenate([p[idx] for p in parts], axis=0) for idx, k in enumerate(keys)}
    for k, arr in arrays.items():
        np.save(cache_dir / f"{k}.npy", arr)
    done_flag.write_text(json.dumps({"n_mols": n_mols, "max_frags": max_frags, "max_subs": max_subs}), encoding="utf-8")
    mb = sum(a.nbytes for a in arrays.values()) / 1e6
    print(f"[FragSubstruct Cache:{tag}] Cached {n_mols:,} mols ({mb:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return {k: np.load(cache_dir / f"{k}.npy", mmap_mode="r") for k in keys}


class UnifiedFragStore:
    """Zero-copy indexed store uniting pack cache (`cid < n_pack`) and optional external bio-isomer cache."""

    def __init__(self, pack_store: dict[str, np.ndarray], ext_store: dict[str, np.ndarray] | None = None) -> None:
        self.pack_store = pack_store
        self.ext_store = ext_store
        self.n_pack = int(pack_store["frag_mass"].shape[0])

    def gather(self, cids: np.ndarray) -> dict[str, np.ndarray]:
        cids = np.asarray(cids, dtype=np.int64)
        if self.ext_store is None or int(cids.max()) < self.n_pack:
            st = self.pack_store
            return {
                "frag_mass": np.array(st["frag_mass"][cids], dtype=np.float32),
                "frag_nl": np.array(st["frag_nl"][cids], dtype=np.float32),
                "frag_feat": np.array(st["frag_feat_u8"][cids], dtype=np.float32) * (1.0 / 255.0),
                "frag_hash": np.array(st["frag_hash"][cids], dtype=np.int64),
                "frag_valid": np.array(st["frag_valid"][cids], dtype=np.bool_),
                "sub_ids": np.array(st["sub_ids"][cids], dtype=np.int64),
                "sub_valid": np.array(st["sub_valid"][cids], dtype=np.bool_),
                "mol_phys": np.array(st["mol_phys"][cids], dtype=np.float32),
            }
        n = len(cids)
        mf = self.pack_store["frag_mass"].shape[1]
        ms = self.pack_store["sub_ids"].shape[1]
        out = {
            "frag_mass": np.empty((n, mf), dtype=np.float32),
            "frag_nl": np.empty((n, mf), dtype=np.float32),
            "frag_feat": np.empty((n, mf, N_FRAG_FEATS), dtype=np.float32),
            "frag_hash": np.empty((n, mf), dtype=np.int64),
            "frag_valid": np.empty((n, mf), dtype=np.bool_),
            "sub_ids": np.empty((n, ms), dtype=np.int64),
            "sub_valid": np.empty((n, ms), dtype=np.bool_),
            "mol_phys": np.empty((n, N_MOL_PHYS), dtype=np.float32),
        }
        in_p = cids < self.n_pack
        in_e = ~in_p
        if in_p.any():
            pi = cids[in_p]
            st = self.pack_store
            out["frag_mass"][in_p] = st["frag_mass"][pi]
            out["frag_nl"][in_p] = st["frag_nl"][pi]
            out["frag_feat"][in_p] = st["frag_feat_u8"][pi].astype(np.float32) * (1.0 / 255.0)
            out["frag_hash"][in_p] = st["frag_hash"][pi]
            out["frag_valid"][in_p] = st["frag_valid"][pi]
            out["sub_ids"][in_p] = st["sub_ids"][pi]
            out["sub_valid"][in_p] = st["sub_valid"][pi]
            out["mol_phys"][in_p] = st["mol_phys"][pi].astype(np.float32)
        if in_e.any():
            ei = cids[in_e] - self.n_pack
            st = self.ext_store
            out["frag_mass"][in_e] = st["frag_mass"][ei]
            out["frag_nl"][in_e] = st["frag_nl"][ei]
            out["frag_feat"][in_e] = st["frag_feat_u8"][ei].astype(np.float32) * (1.0 / 255.0)
            out["frag_hash"][in_e] = st["frag_hash"][ei]
            out["frag_valid"][in_e] = st["frag_valid"][ei]
            out["sub_ids"][in_e] = st["sub_ids"][ei]
            out["sub_valid"][in_e] = st["sub_valid"][ei]
            out["mol_phys"][in_e] = st["mol_phys"][ei].astype(np.float32)
        return out


# ===========================================================================
# 3. Exact-Formula Hard-Negative Miner & Multi-CE Peak Batch Builder
# ===========================================================================
def discover_ext_isomer_parquet(arg: str, data_root: Path) -> Path | None:
    if not arg or arg.lower() == "none":
        return None
    if arg.lower() != "auto":
        p = Path(arg)
        return p if p.is_file() else None
    for c in (
        data_root / "casmi26-v2-v30-tier1-and-models/tier1_v30/tier1_v30_pure_bio.parquet",
        data_root / "casmi26-v2-sovereign-wheel/tier1_v30_pure_bio.parquet",
        _SCRIPT_DIR.parent / "casmi26-v2/artifacts/tier1_v30/chv2_purged_tier1_v30_pure_bio.parquet",
    ):
        if c.is_file():
            return c
    sw = data_root / "casmi26-v2-sovereign-wheel"
    if sw.is_dir():
        hits = sorted(sw.rglob("tier1_v30_pure_bio.parquet"))
        if hits:
            return hits[0]
    return None


def load_purged_external_isomers(
    ext_parquet: Path, pack_formulas_set: set[str], forbidden_keys: set[str], max_per_formula: int = 96
) -> tuple[list[str], list[str], list[str]]:
    t0 = time.perf_counter()
    tbl = pq.read_table(ext_parquet, columns=["v13_key", "smiles", "formula"])
    out_smi, out_form, out_key = [], [], []
    seen_k: set[str] = set()
    per_f: dict[str, int] = defaultdict(int)
    for k, s, f in zip(tbl["v13_key"].to_pylist(), tbl["smiles"].to_pylist(), tbl["formula"].to_pylist()):
        if not s or not f:
            continue
        fs = str(f).strip()
        if fs not in pack_formulas_set or per_f[fs] >= max_per_formula:
            continue
        ks = str(k or "").strip().upper()[:14]
        if len(ks) != 14 or ks in forbidden_keys or ks in seen_k:
            continue
        seen_k.add(ks)
        per_f[fs] += 1
        out_smi.append(str(s))
        out_form.append(fs)
        out_key.append(ks)
    print(f"[ExtIsomerPool] Loaded {len(out_smi):,} zero-leak bio-isomers in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_smi, out_form, out_key


class ExactFormulaIsomerIndex:
    """EXACT-FORMULA-ONLY Hard-Negative Isomer Group Sampler (ZERO different-formula negatives!)."""

    def __init__(
        self,
        in_fold_mids: np.ndarray,
        pack_formulas: list[str],
        pack_v13: list[str],
        pack_raw: list[str],
        *,
        ext_offset: int = 0,
        ext_formulas: list[str] | None = None,
        ext_v13: list[str] | None = None,
        blocked_keys: set[str] | None = None,
    ) -> None:
        self.pack_formulas = pack_formulas
        self.ext_offset = int(ext_offset) if ext_offset > 0 else len(pack_formulas)
        blocked = blocked_keys or set()
        self.cid_v13 = list(pack_v13)
        self.cid_raw = list(pack_raw)
        if ext_v13:
            self.cid_v13.extend(ext_v13)
            self.cid_raw.extend(ext_v13)

        self.pack_buckets: dict[str, np.ndarray] = {}
        self.ext_buckets: dict[str, np.ndarray] = {}
        tp: dict[str, list[int]] = defaultdict(list)
        for mid in np.asarray(in_fold_mids, dtype=np.int32).tolist():
            f = pack_formulas[mid]
            if f:
                tp[f].append(mid)
        for f, arr in tp.items():
            self.pack_buckets[f] = np.asarray(arr, dtype=np.int32)

        te: dict[str, list[int]] = defaultdict(list)
        if ext_formulas and ext_v13:
            for ei, (f, k) in enumerate(zip(ext_formulas, ext_v13)):
                if f in self.pack_buckets and k not in blocked:
                    te[f].append(self.ext_offset + ei)
            for f, arr in te.items():
                self.ext_buckets[f] = np.asarray(arr, dtype=np.int32)

        elig, bsz = [], []
        for mid in np.asarray(in_fold_mids, dtype=np.int32).tolist():
            f = pack_formulas[mid]
            if not f:
                continue
            kv, kr = pack_v13[mid], pack_raw[mid]
            has_neg = False
            nt = 0
            pa = self.pack_buckets.get(f)
            if pa is not None:
                nt += len(pa)
                if len(pa) > 1:
                    for c in pa.tolist():
                        if c != mid and self.cid_v13[c] != kv and self.cid_raw[c] != kr:
                            has_neg = True
                            break
            ea = self.ext_buckets.get(f)
            if ea is not None:
                nt += len(ea)
                if not has_neg:
                    for c in ea[:16].tolist():
                        if self.cid_v13[c] != kv and self.cid_v13[c] != kr:
                            has_neg = True
                            break
            if has_neg:
                elig.append(mid)
                bsz.append(nt)
        self.eligible_mids = np.asarray(elig, dtype=np.int32)
        self.eligible_bucket_sizes = np.asarray(bsz, dtype=np.int32)

    def sample_exact_formula_group(
        self, mid: int, k_group: int, rng: np.random.Generator, ext_ratio: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        n_want = max(1, int(k_group) - 1)
        f = self.pack_formulas[mid]
        seen_k = {self.cid_v13[mid], self.cid_raw[mid]}
        seen_c = {mid}
        chosen: list[int] = []

        def _add(c: int) -> bool:
            if c in seen_c:
                return False
            kv, kr = self.cid_v13[c], self.cid_raw[c]
            if kv in seen_k or kr in seen_k:
                return False
            seen_c.add(c)
            seen_k.add(kv)
            seen_k.add(kr)
            chosen.append(c)
            return True

        pa, ea = self.pack_buckets.get(f), self.ext_buckets.get(f)
        want_e = int(round(n_want * ext_ratio)) if (ea is not None and len(ea) > 0) else 0
        want_p = n_want - want_e

        def _draw(arr: np.ndarray | None, lim: int) -> None:
            if arr is None or len(arr) == 0 or lim <= 0:
                return
            tgt = min(n_want, len(chosen) + lim)
            if len(arr) <= lim * 3 + 6:
                for pi in rng.permutation(len(arr)):
                    if _add(int(arr[int(pi)])) and len(chosen) >= tgt:
                        return
            else:
                for pi in rng.integers(0, len(arr), size=lim * 4 + 8):
                    if _add(int(arr[int(pi)])) and len(chosen) >= tgt:
                        return
                if len(chosen) < tgt:
                    for pi in rng.permutation(len(arr)):
                        if _add(int(arr[int(pi)])) and len(chosen) >= tgt:
                            return

        _draw(pa, want_p)
        _draw(ea, n_want - len(chosen))
        if len(chosen) < n_want:
            _draw(pa, n_want - len(chosen))

        vc = [mid] + chosen
        perm = rng.permutation(len(vc))
        shuf = [vc[int(i)] for i in perm]
        tidx = int(np.where(perm == 0)[0][0])
        cids = np.full(k_group, mid, dtype=np.int32)
        cmask = np.zeros(k_group, dtype=np.bool_)
        cids[: len(shuf)] = shuf
        cmask[: len(shuf)] = True
        return cids, cmask, tidx, len(chosen)


def _decode_csr_strings(data_u8: np.ndarray, ptr: np.ndarray) -> list[str]:
    raw = data_u8.tobytes()
    return [raw[int(ptr[i]) : int(ptr[i + 1])].decode("utf-8", errors="ignore") for i in range(len(ptr) - 1)]


def _build_filtered_spec_csr(spec_keep: np.ndarray, mol_spec_ptr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_struct = len(mol_spec_ptr) - 1
    tr_sidx = np.repeat(np.arange(n_struct, dtype=np.int32), np.diff(mol_spec_ptr).astype(np.int64))
    kept = np.flatnonzero(spec_keep).astype(np.int32)
    cnts = np.bincount(tr_sidx[kept], minlength=n_struct).astype(np.int64)
    ptr = np.zeros(n_struct + 1, dtype=np.int64)
    np.cumsum(cnts, out=ptr[1:])
    return ptr, kept, cnts


def build_fs_microbatch(
    q_mids: np.ndarray,
    cand_cids_mat: np.ndarray,
    cand_mask_mat: np.ndarray,
    target_idxs: np.ndarray,
    pack: dict[str, Any],
    frag_store: UnifiedFragStore,
    cfg: FragSubstructCrossEncConfig,
    rng: np.random.Generator,
    *,
    is_train: bool,
    force_drop_inst_ce: bool = False,
    unk_drop_prob: float = 0.35,
) -> dict[str, Any]:
    bsz, k_n = cand_cids_mat.shape
    m_cap = cfg.max_peaks_total

    pk_mz = np.zeros((bsz, m_cap), dtype=np.float32)
    pk_nl = np.zeros((bsz, m_cap), dtype=np.float32)
    pk_base = np.full((bsz, m_cap), PROTON_MASS, dtype=np.float32)
    pk_feat = np.zeros((bsz, m_cap, 7), dtype=np.float32)
    pk_add = np.full((bsz, m_cap), 22, dtype=np.int64)
    pk_inst = np.full((bsz, m_cap), INST_UNK, dtype=np.int64)
    pk_valid = np.zeros((bsz, m_cap), dtype=np.bool_)

    s_ptr, s_ids = pack["spec_ptr"], pack["spec_ids"]
    pk_ptr, pmz_q, pit_q = pack["spec_peak_indptr"], pack["peak_mz_q"], pack["peak_it_q"]
    sp_prec, sp_mode, sp_add = pack["spec_prec_mz"], pack["spec_mode"], pack["spec_adduct_id"]
    sp_inst, sp_ce, sp_ramp = pack["spec_inst_id"], pack["spec_ce_ev"], pack["spec_is_ramp"]

    for bi, mid in enumerate(q_mids.tolist()):
        p0, p1 = int(s_ptr[mid]), int(s_ptr[mid + 1])
        avail = s_ids[p0:p1]
        if len(avail) == 0:
            continue
        if len(avail) > cfg.max_specs:
            if is_train and rng.random() < 0.35:
                n_sub = int(rng.integers(1, cfg.max_specs + 1))
                chosen = rng.choice(avail, size=n_sub, replace=False).tolist()
            else:
                # Pick diverse polarities + CE spread
                by_pol: dict[int, list[int]] = {}
                for s in avail.tolist():
                    by_pol.setdefault(int(sp_mode[s]), []).append(s)
                chosen = []
                for pol in sorted(by_pol.keys(), reverse=True):
                    chosen.append(max(by_pol[pol], key=lambda s: int(pk_ptr[s + 1] - pk_ptr[s])))
                    if len(chosen) >= cfg.max_specs:
                        break
                rem = [s for s in avail.tolist() if s not in chosen]
                rem.sort(key=lambda s: (float(sp_ce[s]) if float(sp_ce[s]) >= 0 else 35.0, -int(pk_ptr[s + 1] - pk_ptr[s])))
                need = cfg.max_specs - len(chosen)
                for k in range(min(need, len(rem))):
                    pos = int(round(k * (len(rem) - 1) / max(1, need - 1))) if need > 1 else len(rem) // 2
                    if rem[pos] not in chosen:
                        chosen.append(rem[pos])
                for s in rem:
                    if len(chosen) >= cfg.max_specs:
                        break
                    if s not in chosen:
                        chosen.append(s)
        else:
            chosen = avail.tolist()

        drop_ic = bool(rng.random() < unk_drop_prob) if is_train else force_drop_inst_ce
        per_cap = max(8, m_cap // max(1, len(chosen)))
        rows = []
        for sid in chosen:
            q0, q1 = int(pk_ptr[sid]), int(pk_ptr[sid + 1])
            mz = pmz_q[q0:q1].astype(np.float64) * 1e-4
            it = pit_q[q0:q1].astype(np.float64) / 65535.0
            pmz = float(sp_prec[sid])
            if is_train and len(mz) > 0:
                pmz = max(40.0, min(1499.5, pmz + float(rng.normal(0.0, 0.0006))))
                # Keep jitter within realistic Orbitrap/TOF noise (<= ~3 ppm / 0.8 mDa) so 15 ppm lock stays crisp!
                mz = np.clip(mz + rng.normal(0.0, 0.0007, size=len(mz)), 10.0, 1499.5)
                it = it * np.exp(rng.normal(0.0, 0.22, size=len(it)))
                if len(mz) > 8:
                    keep = (it >= 0.10 * it.max()) | (rng.random(len(mz)) >= float(rng.uniform(0.05, 0.14)))
                    if int(keep.sum()) >= 3:
                        mz, it = mz[keep], it[keep]
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (it > 0.0)
            mz, it = mz[ok], it[ok]
            if len(mz) == 0:
                continue
            mx = float(it.max())
            if mx > 0.0:
                it = it / mx
            if len(mz) > per_cap:
                ti = np.argpartition(it, -per_cap)[-per_cap:]
                mz, it = mz[ti], it[ti]
            aid = int(sp_add[sid]) if 0 <= int(sp_add[sid]) < NUM_ADDUCTS else 22
            mid_pol = int(sp_mode[sid])
            base = float(ADDUCT_CHARGE_BASE[aid])
            pol_f = 1.0 if mid_pol == MODE_POS else -1.0
            if drop_ic:
                inst_u, ce_u, ce_k, rmp_u = INST_UNK, 0.0, 0.0, 0.0
            else:
                inst_u = int(sp_inst[sid]) if 0 <= int(sp_inst[sid]) < 8 else INST_UNK
                cv = float(sp_ce[sid])
                if cv >= 0.0 and math.isfinite(cv):
                    ce_u, ce_k, rmp_u = float(np.clip(cv, 0.0, 200.0)) / 100.0, 1.0, float(int(sp_ramp[sid]))
                else:
                    ce_u, ce_k, rmp_u = 0.0, 0.0, 0.0
            for mv, iv in zip(mz.tolist(), it.tolist()):
                sq = math.sqrt(max(0.0, min(1.0, iv)))
                lg = math.log1p(100.0 * max(0.0, min(1.0, iv))) / _LOG101
                rows.append((mv, max(0.0, pmz - mv), base, sq, lg, ce_u, ce_k, pol_f, rmp_u, pmz / 1000.0, aid, inst_u))

        if len(rows) > m_cap:
            rows.sort(key=lambda r: r[3], reverse=True)
            rows = rows[:m_cap]
        rows.sort(key=lambda r: (r[0], r[5], r[7]))
        for pi, r in enumerate(rows):
            pk_mz[bi, pi] = r[0]
            pk_nl[bi, pi] = r[1]
            pk_base[bi, pi] = r[2]
            pk_feat[bi, pi, 0:7] = r[3:10]
            pk_add[bi, pi] = r[10]
            pk_inst[bi, pi] = r[11]
            pk_valid[bi, pi] = True

    uniq_cids, inv = np.unique(cand_cids_mat.reshape(-1), return_inverse=True)
    unique_frags = frag_store.gather(uniq_cids)
    return {
        "pk_mz": pk_mz,
        "pk_nl": pk_nl,
        "pk_base": pk_base,
        "pk_feat": pk_feat,
        "pk_add": pk_add,
        "pk_inst": pk_inst,
        "pk_valid": pk_valid,
        "unique_frags": unique_frags,
        "cand_u_idx": inv.reshape(bsz, k_n).astype(np.int64),
        "cand_mask": cand_mask_mat.astype(np.bool_),
        "target_idx": target_idxs.astype(np.int64),
    }


def _to_dev(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if k == "unique_frags":
            out[k] = {fk: torch.from_numpy(fv).to(device, non_blocking=True) for fk, fv in v.items()}
        else:
            out[k] = torch.from_numpy(v).to(device, non_blocking=True)
    return out


@torch.no_grad()
def evaluate_fs_val(
    model: FragSubstructCrossEncoder,
    val_groups: list[tuple[int, np.ndarray, np.ndarray, int]],
    pack: dict[str, Any],
    frag_store: UnifiedFragStore,
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    micro_bs: int = 16,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(22345)
    n = len(val_groups)
    if n == 0:
        return {"dual_mrr": 0.0, "dual_top1": 0.0, "dual_top5": 0.0}
    k_n = len(val_groups[0][1])
    s_norm = np.zeros((n, k_n), dtype=np.float32)
    s_unk = np.zeros((n, k_n), dtype=np.float32)
    s_sym = np.zeros((n, k_n), dtype=np.float32)
    m_all = np.zeros((n, k_n), dtype=np.bool_)
    t_all = np.zeros(n, dtype=np.int64)

    for vi, drop_ic in enumerate((False, True)):
        for i0 in range(0, n, micro_bs):
            i1 = min(n, i0 + micro_bs)
            sl = val_groups[i0:i1]
            b_np = build_fs_microbatch(
                np.array([g[0] for g in sl], dtype=np.int32),
                np.stack([g[1] for g in sl], axis=0),
                np.stack([g[2] for g in sl], axis=0),
                np.array([g[3] for g in sl], dtype=np.int64),
                pack, frag_store, model.cfg, rng, is_train=False, force_drop_inst_ce=drop_ic,
            )
            bg = _to_dev(b_np, device)
            ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
            with ctx:
                out = model(
                    bg["pk_mz"], bg["pk_nl"], bg["pk_base"], bg["pk_feat"],
                    bg["pk_add"], bg["pk_inst"], bg["pk_valid"],
                    bg["unique_frags"], bg["cand_u_idx"], bg["cand_mask"],
                )
            ls = out["list_scores"].float().cpu().numpy()
            if vi == 0:
                s_norm[i0:i1] = ls
                s_sym[i0:i1] = out["sym_phys_score"].float().cpu().numpy()
                m_all[i0:i1] = b_np["cand_mask"]
                t_all[i0:i1] = b_np["target_idx"]
            else:
                s_unk[i0:i1] = ls

    def _m(mat: np.ndarray) -> tuple[float, float, float]:
        ms = np.where(m_all, mat, -1e9)
        rk = (ms > ms[np.arange(n), t_all][:, None]).sum(axis=1) + 1
        return float(np.mean(1.0 / rk)), float(np.mean(rk == 1)), float(np.mean(rk <= 5))

    nm, nt1, _ = _m(s_norm)
    um, ut1, _ = _m(s_unk)
    dm, dt1, dt5 = _m(0.5 * s_norm + 0.5 * s_unk)
    sm, st1, _ = _m(s_sym)
    return {
        "norm_mrr": nm, "norm_top1": nt1,
        "unk_mrr": um, "unk_top1": ut1,
        "dual_mrr": dm, "dual_top1": dt1, "dual_top5": dt5,
        "sym_phys_mrr": sm, "sym_phys_top1": st1,
        "n_val_groups": n,
    }


# ===========================================================================
# 4. Single-Fold Training Loop (100% From Scratch!)
# ===========================================================================
def train_one_fold(
    fold: int,
    args: argparse.Namespace,
    pack: dict[str, Any],
    frag_store: UnifiedFragStore,
    folds: np.ndarray,
    pack_formulas: list[str],
    pack_v13: list[str],
    pack_raw: list[str],
    ext_formulas: list[str],
    ext_v13: list[str],
    forbidden_keys: set[str],
    zl_audit: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"fragsubstruct_crossenc_411k_fold{fold}_fp16.pt"
    metrics_path = out_dir / f"fragsubstruct_crossenc_411k_fold{fold}_metrics.json"
    if args.skip_existing and ckpt_path.is_file() and metrics_path.is_file():
        print(f"[Fold {fold}] Skipping existing {ckpt_path.name}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    has_spec = pack["spec_counts"] > 0
    tr_mids = np.flatnonzero((folds >= 0) & (folds != fold) & has_spec).astype(np.int32)
    va_mids = np.flatnonzero((folds == fold) & has_spec).astype(np.int32)

    blocked_tr = set(forbidden_keys)
    for mid in np.flatnonzero((folds == fold) | (folds < 0)).tolist():
        blocked_tr.add(pack_v13[mid])
        blocked_tr.add(pack_raw[mid])

    tr_index = ExactFormulaIsomerIndex(
        tr_mids, pack_formulas, pack_v13, pack_raw,
        ext_offset=len(pack_formulas), ext_formulas=ext_formulas, ext_v13=ext_v13, blocked_keys=blocked_tr,
    )
    va_index = ExactFormulaIsomerIndex(
        va_mids, pack_formulas, pack_v13, pack_raw,
        ext_offset=len(pack_formulas), ext_formulas=ext_formulas, ext_v13=ext_v13, blocked_keys=forbidden_keys,
    )
    assert len(tr_index.eligible_mids) > 0, f"Fold {fold}: 0 eligible exact-formula mols!"

    rng_val = np.random.default_rng(302600 + fold)
    n_val = min(int(args.val_mols), len(va_index.eligible_mids))
    val_sel = rng_val.choice(va_index.eligible_mids, size=n_val, replace=False) if n_val > 0 else np.empty(0, dtype=np.int32)
    val_groups = [
        (mid, *va_index.sample_exact_formula_group(mid, args.k_group, rng_val, ext_ratio=0.35)[:3])
        for mid in val_sel.tolist()
    ]

    np_f = pack["mol_np_flag"][tr_index.eligible_mids].astype(np.float64)
    w_tr = np.power(np.clip(tr_index.eligible_bucket_sizes.astype(np.float64), 2.0, 64.0), 0.25) * (1.0 + 0.5 * np_f)
    w_tr /= w_tr.sum()

    torch.manual_seed(302611 + fold * 131)
    np.random.seed(302611 + fold * 131)
    cfg = FragSubstructCrossEncConfig(
        d_model=args.d_model, n_heads=args.n_heads,
        n_peak_layers=args.n_peak_layers, n_frag_layers=args.n_frag_layers,
        n_cross_layers=args.n_cross_layers, n_list_layers=args.n_list_layers,
        d_ff=args.d_ff, max_peaks_total=args.max_peaks_total,
        max_specs=args.max_specs, max_frags=args.max_frags, max_subs=args.max_subs,
        dropout=args.dropout,
    )
    model = FragSubstructCrossEncoder(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n=== [FragSubstruct-CrossEnc-411k Fold {fold} — 100% FROM SCRATCH, ZERO GNN/FPNet] ===\n"
        f"  Params: {n_params/1e6:.2f}M (~{n_params*2/1e6:.1f} MB fp16) | "
        f"Train mols: {len(tr_index.eligible_mids):,} | Val groups: {len(val_groups):,} (K={args.k_group})",
        flush=True,
    )

    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in name or "bias" in name or "emb" in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), eps=1e-6,
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    q_b: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(4, args.prep_workers * 2))
    stop_ev = threading.Event()
    tot_micro = args.max_steps * args.grad_accum
    cnt = [0]
    lock = threading.Lock()
    prod_exc: list[BaseException] = []

    def _prod(wi: int) -> None:
        rw = np.random.default_rng(88000 + fold * 991 + wi * 41)
        try:
            while not stop_ev.is_set():
                with lock:
                    if cnt[0] >= tot_micro + 16:
                        return
                    cnt[0] += 1
                picks = rw.choice(len(tr_index.eligible_mids), size=args.micro_bs, replace=True, p=w_tr)
                qm = tr_index.eligible_mids[picks]
                cm = np.zeros((args.micro_bs, args.k_group), dtype=np.int32)
                mm = np.zeros((args.micro_bs, args.k_group), dtype=np.bool_)
                ta = np.zeros(args.micro_bs, dtype=np.int64)
                for bi, mid in enumerate(qm.tolist()):
                    cids, cmask, tidx, _ = tr_index.sample_exact_formula_group(mid, args.k_group, rw)
                    cm[bi], mm[bi], ta[bi] = cids, cmask, tidx
                b_np = build_fs_microbatch(
                    qm, cm, mm, ta, pack, frag_store, cfg, rw, is_train=True, unk_drop_prob=args.unk_drop_prob
                )
                while not stop_ev.is_set():
                    try:
                        q_b.put(b_np, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            prod_exc.append(exc)
            stop_ev.set()
            raise

    def _next_batch() -> dict[str, Any]:
        while True:
            if prod_exc:
                raise RuntimeError(f"Prefetch producer failed: {prod_exc[0]!r}") from prod_exc[0]
            try:
                return q_b.get(timeout=0.5)
            except queue.Empty:
                continue

    ths = [threading.Thread(target=_prod, args=(wi,), daemon=True) for wi in range(max(1, args.prep_workers))]
    for t in ths:
        t.start()

    best_mrr = -1.0
    best_metrics: dict[str, Any] = {}
    t0 = time.perf_counter()

    def _lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        pr = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, pr))))

    try:
        for step in range(1, args.max_steps + 1):
            model.train()
            lr_now = _lr(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            acc: dict[str, float] = defaultdict(float)

            for _ in range(args.grad_accum):
                bg = _to_dev(_next_batch(), device)
                ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
                with ctx:
                    out = model(
                        bg["pk_mz"], bg["pk_nl"], bg["pk_base"], bg["pk_feat"],
                        bg["pk_add"], bg["pk_inst"], bg["pk_valid"],
                        bg["unique_frags"], bg["cand_u_idx"], bg["cand_mask"],
                    )
                    loss, st = compute_fragsubstruct_loss(
                        out, bg["target_idx"], bg["cand_mask"],
                        w_listnet=args.w_listnet, w_margin=args.w_margin, margin=args.margin,
                        w_softrank=args.w_softrank, w_aux=args.w_aux,
                    )
                    loss = loss / float(args.grad_accum)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                for k, v in st.items():
                    acc[k] += v / float(args.grad_accum)

            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            ema_d = min(args.ema_decay, float(step + 1) / float(step + 10))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_d).add_(pm.data, alpha=1.0 - ema_d)

            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                el = time.perf_counter() - t0
                print(
                    f"[F{fold} {step:5d}/{args.max_steps}] lr={lr_now:.2e} loss={acc['loss']:.4f} "
                    f"(list={acc['l_list']:.3f} mrg={acc['l_margin']:.3f} sr={acc['l_sr']:.3f} aux={acc['l_aux']:.3f}) "
                    f"| {el/step:.3f}s/step",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.max_steps:
                ev = evaluate_fs_val(ema_model, val_groups, pack, frag_store, device, amp_dtype, micro_bs=args.micro_bs)
                print(
                    f"  [EVAL F{fold} step={step}] dual_MRR={ev['dual_mrr']:.4f} Top1={ev['dual_top1']:.4f} "
                    f"Top5={ev['dual_top5']:.4f} | norm={ev['norm_mrr']:.4f} unk={ev['unk_mrr']:.4f} "
                    f"| pure_sym_phys={ev['sym_phys_mrr']:.4f}",
                    flush=True,
                )
                if ev["dual_mrr"] > best_mrr:
                    best_mrr = ev["dual_mrr"]
                    best_metrics = {"fold": fold, "best_step": step, "n_params": n_params, "zero_leak_audit": zl_audit, **ev}
                    save_fragsubstruct_fp16_ckpt(ema_model, ckpt_path, fold=fold, step=step, metrics=best_metrics)
                    metrics_path.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
                    if getattr(args, "drive_mirror_dir", ""):
                        dm = Path(args.drive_mirror_dir)
                        dm.mkdir(parents=True, exist_ok=True)
                        import shutil as _sh
                        _sh.copy2(ckpt_path, dm / ckpt_path.name)
                        _sh.copy2(metrics_path, dm / metrics_path.name)
    finally:
        stop_ev.set()
        while not q_b.empty():
            try:
                q_b.get_nowait()
            except queue.Empty:
                break
        for t in ths:
            t.join(timeout=2.0)

    print(f"[Fold {fold} DONE] Best dual_MRR={best_mrr:.4f} -> {ckpt_path} ({ckpt_path.stat().st_size/1e6:.2f} MB)", flush=True)
    import gc as _gc
    del model, ema_model, opt, tr_index, va_index, blocked_tr
    _gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_metrics


def run_dry_run_smoke(device: torch.device) -> None:
    print("[Dry-Run Smoke] FragSubstruct-CrossEnc-411k E2E real-RDKit smoke test...", flush=True)
    flavs = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12",
        "O=c1cc(-c2cc(O)c(O)c(O)c2)oc2cc(O)cc(O)c12",
        "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)c(O)c(O)c12",
        "O=c1c(O)c(-c2ccc(O)cc2)oc2c(O)c(O)cc(O)c12",
        "O=c1cc(-c2ccc(O)c(O)c2)oc2c(O)c(O)cc(O)c12",
        "O=c1c(O)c(-c2cc(O)ccc2O)oc2cc(O)cc(O)c12",
        "O=c1c(O)c(-c2ccccc2O)oc2c(O)c(O)c(O)cc12",
        "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)c(O)c(O)c12",
        "O=c1cc(-c2ccc(O)cc2O)oc2cc(O)c(O)c(O)c12",
    ]
    sters = [
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
        "CC12CCC3C(C1CCC2=O)CC=C4CC(O)CCC34C",
        "CC12CCC3C(C1CCC2=O)CCC4=CC(O)CCC34C",
        "CC12CCC3C(C1CC(O)C2)CCC4=CC(=O)CCC34C",
        "CC12CCC3C(C1CCC2O)CC=C4CC(=O)CCC34C",
        "CC12CCC3C(C1C(O)CC2)CCC4=CC(=O)CCC34C",
        "CC12CCC(=O)C=C1CCC3C2CCC4(C)C3CCC4O",
        "CC12CC(O)CC1C3CCC4=CC(=O)CCC4(C)C3CC2",
        "CC12CCC3C(C1CCC2=O)CCC4CC(O)=CCC34C",
        "CC12CCC3C(C1CCC2O)C(=O)CC4=CCCCC34C",
    ]
    smis = flavs + sters
    forms = ["C15H10O7"] * len(flavs) + ["C19H28O2"] * len(sters)
    n_mols = len(smis)
    rng = np.random.default_rng(77)

    with tempfile.TemporaryDirectory(prefix="fs_smoke_") as td:
        tmp = Path(td)
        pack_dir, data_root, out_dir = tmp / "pack", tmp / "data", tmp / "out"
        (data_root / "casmi26-v2-clean-holdout-v2").mkdir(parents=True)
        pack_dir.mkdir(parents=True)
        with (data_root / "casmi26-v2-clean-holdout-v2/truth_all.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["v13_key", "smiles"])
            for i in range(850):
                w.writerow([f"ZZZZZZ{i:08d}", ""])

        f_b, f_p, s_b, s_p = bytearray(), [0], bytearray(), [0]
        for fs, ss in zip(forms, smis):
            f_b.extend(fs.encode("utf-8"))
            f_p.append(len(f_b))
            s_b.extend(ss.encode("utf-8"))
            s_p.append(len(s_b))

        n_specs = n_mols * 2
        sp_prec = np.repeat(np.array([303.05 if f == "C15H10O7" else 289.22 for f in forms], dtype=np.float32), 2)
        pk_ptr, pk_mz, pk_it = [0], [], []
        for s in range(n_specs):
            mzs = np.sort(rng.uniform(70.0, float(sp_prec[s]) - 10.0, size=14))
            its = rng.uniform(0.05, 1.0, size=14)
            pk_mz.append(np.round(mzs * 1e4).astype(np.uint32))
            pk_it.append(np.round(its * 65535.0).astype(np.uint16))
            pk_ptr.append(pk_ptr[-1] + 14)

        np.save(pack_dir / "mol_v13_key.npy", np.array([f"FSMK00{i:08d}".encode("ascii") for i in range(n_mols)], dtype="S14"))
        np.save(pack_dir / "mol_raw_ik14.npy", np.array([f"FRAW00{i:08d}".encode("ascii") for i in range(n_mols)], dtype="S14"))
        np.save(pack_dir / "mol_fpnet_v9_folds.npy", np.array([0 if i in (0, 1, 10, 11) else 1 for i in range(n_mols)], dtype=np.int8))
        np.save(pack_dir / "mol_np_flag.npy", np.ones(n_mols, dtype=np.uint8))
        np.save(pack_dir / "mol_formula_bytes.npy", np.frombuffer(bytes(f_b), dtype=np.uint8))
        np.save(pack_dir / "mol_formula_ptr.npy", np.array(f_p, dtype=np.int64))
        np.save(pack_dir / "mol_smiles_bytes.npy", np.frombuffer(bytes(s_b), dtype=np.uint8))
        np.save(pack_dir / "mol_smiles_ptr.npy", np.array(s_p, dtype=np.int64))
        np.save(pack_dir / "mol_spec_indptr.npy", np.arange(0, n_specs + 1, 2, dtype=np.int64))
        np.save(pack_dir / "spec_prec_mz.npy", sp_prec)
        np.save(pack_dir / "spec_mode.npy", np.tile(np.array([1, 0], dtype=np.uint8), n_mols))
        np.save(pack_dir / "spec_adduct_id.npy", np.tile(np.array([0, 1], dtype=np.uint8), n_mols))
        np.save(pack_dir / "spec_inst_id.npy", np.zeros(n_specs, dtype=np.uint8))
        np.save(pack_dir / "spec_ce_ev.npy", np.tile(np.array([20.0, 45.0], dtype=np.float32), n_mols))
        np.save(pack_dir / "spec_is_ramp.npy", np.zeros(n_specs, dtype=np.uint8))
        np.save(pack_dir / "spec_peak_indptr.npy", np.array(pk_ptr, dtype=np.int64))
        np.save(pack_dir / "peak_mz_q.npy", np.concatenate(pk_mz))
        np.save(pack_dir / "peak_it_q.npy", np.concatenate(pk_it))

        args = build_argparser().parse_args([
            "--pack-dir", str(pack_dir), "--data-root", str(data_root), "--out-dir", str(out_dir),
            "--ext-isomer-parquet", "none", "--folds", "0", "--k-group", "8",
            "--micro-bs", "4", "--grad-accum", "1", "--max-steps", "3",
            "--eval-every", "3", "--log-every", "1", "--val-mols", "4",
            "--prep-workers", "1", "--cache-workers", "1",
        ])
        run_training(args, device=device)
        ckpt = out_dir / "fragsubstruct_crossenc_411k_fold0_fp16.pt"
        assert ckpt.is_file()
        ms = load_fragsubstruct_crossenc_models([ckpt], device=device, use_fp16=(device.type == "cuda"))
        assert len(ms) == 1
        print(f"[Dry-Run Smoke PASS] FragSubstruct-CrossEnc E2E OK ({ckpt.stat().st_size/1e6:.2f} MB fp16)", flush=True)


def run_training(args: argparse.Namespace, device: torch.device | None = None) -> None:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pack_dir, data_root = Path(args.pack_dir), Path(args.data_root)

    zl_audit, forbidden = verify_pack_zero_leak(pack_dir, data_root)
    folds, fold_audit = ensure_strict_v9_folds(pack_dir, data_root)
    print(f"[Zero-Leak PASS] {zl_audit} | [Folds PASS] {fold_audit}", flush=True)

    pack_formulas = _decode_csr_strings(np.load(pack_dir / "mol_formula_bytes.npy"), np.load(pack_dir / "mol_formula_ptr.npy"))
    pack_cache_dir = pack_dir / "mol_fragsubstruct_cache_v1"
    if (pack_cache_dir / "_READY.json").is_file():
        pack_store = build_or_load_fs_cache(
            [""] * len(pack_formulas), pack_cache_dir,
            max_frags=args.max_frags, max_subs=args.max_subs, workers=args.cache_workers, tag="pack",
        )
    else:
        pack_smiles = _decode_csr_strings(np.load(pack_dir / "mol_smiles_bytes.npy"), np.load(pack_dir / "mol_smiles_ptr.npy"))
        pack_store = build_or_load_fs_cache(
            pack_smiles, pack_cache_dir,
            max_frags=args.max_frags, max_subs=args.max_subs, workers=args.cache_workers, tag="pack",
        )
        del pack_smiles

    pack_v13 = [k.decode("ascii").strip().upper()[:14] for k in np.load(pack_dir / "mol_v13_key.npy")]
    pack_raw = [k.decode("ascii").strip().upper()[:14] for k in np.load(pack_dir / "mol_raw_ik14.npy")]

    ext_store = None
    ext_formulas, ext_v13 = [], []
    ext_p = discover_ext_isomer_parquet(args.ext_isomer_parquet, data_root)
    if ext_p is not None:
        ext_smis, ext_formulas, ext_v13 = load_purged_external_isomers(
            ext_p, set(pack_formulas), forbidden, max_per_formula=args.ext_max_per_formula
        )
        if ext_smis:
            ext_store = build_or_load_fs_cache(
                ext_smis, pack_dir / f"ext_fragsubstruct_cache_{len(ext_smis)}",
                max_frags=args.max_frags, max_subs=args.max_subs, workers=args.cache_workers, tag="ext_bio",
            )
            del ext_smis
    import gc as _gc
    _gc.collect()
    frag_store = UnifiedFragStore(pack_store, ext_store)

    spec_inst = np.load(pack_dir / "spec_inst_id.npy")
    spec_keep = (spec_inst != 5) & (spec_inst != 6)
    spec_ptr, spec_ids, spec_counts = _build_filtered_spec_csr(spec_keep, np.load(pack_dir / "mol_spec_indptr.npy"))
    del spec_keep
    pack = {
        "spec_ptr": spec_ptr, "spec_ids": spec_ids, "spec_counts": spec_counts,
        "mol_np_flag": np.load(pack_dir / "mol_np_flag.npy", mmap_mode="r"),
        "spec_prec_mz": np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r"),
        "spec_mode": np.load(pack_dir / "spec_mode.npy", mmap_mode="r"),
        "spec_adduct_id": np.load(pack_dir / "spec_adduct_id.npy", mmap_mode="r"),
        "spec_inst_id": np.load(pack_dir / "spec_inst_id.npy", mmap_mode="r"),
        "spec_ce_ev": np.load(pack_dir / "spec_ce_ev.npy", mmap_mode="r"),
        "spec_is_ramp": np.load(pack_dir / "spec_is_ramp.npy", mmap_mode="r"),
        "spec_peak_indptr": np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r"),
        "peak_mz_q": np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r"),
        "peak_it_q": np.load(pack_dir / "peak_it_q.npy", mmap_mode="r"),
    }
    del spec_inst
    _gc.collect()

    summary = {}
    for f in [int(x.strip()) for x in str(args.folds).split(",") if x.strip()]:
        summary[f"fold{f}"] = train_one_fold(
            f, args, pack, frag_store, folds, pack_formulas, pack_v13, pack_raw,
            ext_formulas, ext_v13, forbidden, zl_audit, dev,
        )

    if args.publish_kaggle and args.kaggle_slug:
        out_dir = Path(args.out_dir)
        title = (args.kaggle_title or args.kaggle_slug.split("/")[-1])[:50]
        meta = {"title": title, "id": args.kaggle_slug, "licenses": [{"name": "MIT"}]}
        (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = subprocess.run(["kaggle", "datasets", "version", "-p", str(out_dir), "-m", title, "--dir-mode", "zip"], capture_output=True, text=True)
        if r.returncode != 0:
            subprocess.run(["kaggle", "datasets", "create", "-p", str(out_dir), "--dir-mode", "zip"], check=True)
    print("[ALL DONE]", json.dumps({k: round(v.get("dual_mrr", 0.0), 4) for k, v in summary.items()}), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clean-Room Pure-MIT FragSubstruct-CrossEnc-411k Trainer (ZERO GNN/FPNet)")
    p.add_argument("--pack-dir", default="/content$CASMI_DATA_DIR/denovo_v4_pack")
    p.add_argument("--data-root", default="/content/data")
    p.add_argument("--out-dir", default="/content/runs/fragsubstruct_crossenc_411k")
    p.add_argument("--ext-isomer-parquet", default="auto")
    p.add_argument("--ext-max-per-formula", type=int, default=96)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--k-group", type=int, default=16)
    p.add_argument("--micro-bs", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--warmup-steps", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--val-mols", type=int, default=768)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--unk-drop-prob", type=float, default=0.35)
    p.add_argument("--w-listnet", type=float, default=1.0)
    p.add_argument("--w-margin", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--w-softrank", type=float, default=0.4)
    p.add_argument("--w-aux", type=float, default=0.30)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-peak-layers", type=int, default=3)
    p.add_argument("--n-frag-layers", type=int, default=2)
    p.add_argument("--n-cross-layers", type=int, default=2)
    p.add_argument("--n-list-layers", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=768)
    p.add_argument("--max-peaks-total", type=int, default=32)
    p.add_argument("--max-specs", type=int, default=4)
    p.add_argument("--max-frags", type=int, default=MAX_FRAGS)
    p.add_argument("--max-subs", type=int, default=MAX_SUBSTRUCTS)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--prep-workers", type=int, default=6)
    p.add_argument("--cache-workers", type=int, default=8)
    p.add_argument("--drive-mirror-dir", default="")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--publish-kaggle", action="store_true")
    p.add_argument("--kaggle-slug", default="")
    p.add_argument("--kaggle-title", default="")
    p.add_argument("--dry-run-smoke", action="store_true")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dry_run_smoke:
        run_dry_run_smoke(dev)
    else:
        run_training(args, device=dev)


if __name__ == "__main__":
    main()
