#!/usr/bin/env python3
"""Clean-Room Pure-MIT `SpecGPT-Storyteller-411k` Colab A100/H100 Trainer (Stream 5).

Trains our 100% Clean-Room Pure-MIT Bayes-Rule Generative Autoregressive MS/MS Peak-Sequence GPT
(`SpecGPTStoryteller411k`, `~15.2M` params -> `~30.3 MB` fp16 checkpoint, strictly `<= 32 MB/fold`)
across ALL 411,824 clean real molecules / 2.54M Pos+Neg real MS/MS spectra in `/content$CASMI_DATA_DIR/denovo_v4_pack`:

  1. **Fail-Closed Zero-Leakage (`0/733` CleanHoldout v2 + `0 / >=821` total holdouts):**
       - Hard-asserts `0` overlap of BOTH `mol_v13_key.npy` and `mol_raw_ik14.npy` against
         `CleanHoldout v2` (`truth_all.csv`, all 733 molecules), `val_np250_dev.npz`,
         `val_enveda_c3.npz`, and `dmitrii_is_np250_panel`.
       - Uses strict `mol_fpnet_v9_folds.npy` (`int8[N_mols]`, tautomer conflicts masked `-1`),
         hard-asserting `0` cross-fold `v13_key` / `raw_ik14` overlap for every fold!
  2. **Sequential Fragmentation Cascade Physics (`0.01 Da` Exact Chain-Rule Autoregression):**
       - Top-`K=48` peaks ordered strictly **descending by m/z** (`mz_1 >= mz_2 >= ... >= mz_K`).
       - Exact normalized chain-rule output heads:
           `P(mz_int_or_EOS | h_t) * P(mz_frac_0.01Da | h_t, mz_int_t) * P(int_bin | h_t, mz_int_t, mz_frac_t)`
  3. **Dual Training Objective (Generative NLL + Exact-Formula Bayes-Ratio Isomer Calibration):**
       - Epochs `1..bayes_start_epoch` (default `1..2`): high-throughput pure generative NLL
         `L_nll = NLL(mz_int_and_eos) + NLL(mz_frac) + 0.5 * NLL(int_bin)` over all 411k real
         molecules (`2.54M` Pos + Neg spectra, dropping low-res IonTrap=5 & QQQ=6).
       - Epochs `> bayes_start_epoch` (or from Epoch 1 if `--bayes-start-epoch 0`): joint
         `L_nll + w_bayes * L_bayes` on in-fold exact-formula / ±10 ppm hard-negative isomer groups
         (`K=8`, 1 true + 7 hard isomers), deduplicating unique SMILES per batch and optimizing
         `CrossEntropy([LL_pos, LL_neg_1, ..., LL_neg_m] / tau)` directly in ONE forward pass!
  4. **Auto-Eval MRR@25 Every Epoch + Resume-Safe Checkpointing + Drive/Kaggle Sync:**
       - Evaluates EVERY epoch on held-out fold (`folds == f`) `K=25` exact-formula isomer panel
         (all 5 views: `gpt_ll_total`, `gpt_ll_mz`, `gpt_ll_frac`, `gpt_ll_unk_ce`, `gpt_ll_dual`)
         PLUS zero-leak `val_np250_dev.npz` (`N=125`) AND optional `eval_1059` strict OOF panel!
       - Atomic per-epoch resume checkpoint (`resume_fold{f}.pt`) + compact best `fp16` Kaggle-T4
         checkpoint (`specgpt_storyteller_411k_fold{f}_fp16.pt`, `~30.3 MB`).

License: MIT (100% Clean-Room Path-A Sovereign implementation).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import pickle
import queue
import shutil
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
import torch
import torch.nn as nn

try:
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except Exception:
    pq = None  # type: ignore[assignment]
    HAS_PYARROW = False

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

from specgpt_storyteller_infer import (
    CE_BUCKET_UNK,
    MODE_NEG,
    MODE_POS,
    _FP32_EXACT_BUFFERS,
    SpecGPTConfig,
    SpecGPTStoryteller411k,
    build_specgpt_group_features,
    canonicalize_smiles_stereofree,
    collate_peak_sequences,
    collate_smiles_tokens,
    compute_specgpt_losses,
    encode_ce_bucket,
    encode_peak_sequence_descending,
    load_specgpt_models,
    save_specgpt_fp16_ckpt,
    score_specgpt_batch,
    tokenize_canonical_smiles,
)


# ===========================================================================
# 1. Fail-Closed Zero-Leak Verification (`0/733` CleanHoldout v2 + NP250 + C3)
# ===========================================================================
def verify_pack_zero_leak(pack_dir: Path, data_root: Path) -> dict[str, Any]:
    """Fail-closed check: assert 0 overlap of `denovo_v4_pack` against CleanHoldout v2 + NP250 + EnvedaC3."""
    train_v13 = {k.decode("ascii").strip().upper()[:14] for k in np.load(pack_dir / "mol_v13_key.npy")}
    train_raw = {k.decode("ascii").strip().upper()[:14] for k in np.load(pack_dir / "mol_raw_ik14.npy")}
    train_all = train_v13 | train_raw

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
    n_ch_rows = 0
    with chv2_p.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            n_ch_rows += 1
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
    if len(ch_keys) < 733:
        raise RuntimeError(
            f"FAIL-CLOSED CleanHoldout v2 AUDIT INCOMPLETE: expected >= 733 keys, found {len(ch_keys)} in {chv2_p}"
        )
    ch_overlap = train_all & ch_keys
    if ch_overlap:
        raise RuntimeError(
            f"FAIL-CLOSED CleanHoldout v2 ZERO-LEAK VIOLATION: {len(ch_overlap)}/{len(ch_keys)} overlapping keys!"
        )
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
    if HAS_PYARROW and pq is not None and dmi_p.exists() and s5_p.exists():
        zd = np.load(dmi_p, allow_pickle=False)
        is_np = np.asarray(zd["is_np250_panel"], dtype=np.bool_)
        s5_v13 = pq.read_table(s5_p, columns=["v13_key"])["v13_key"].to_pylist()
        np250_keys = {str(s5_v13[i]).strip().upper()[:14] for i in np.flatnonzero(is_np)}
        forbidden |= np250_keys
        sources["dmitrii_is_np250_panel"] = len(np250_keys)

    overlap = train_all & forbidden
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED ZERO-LEAK VIOLATION: {len(overlap)} overlapping keys in {pack_dir}!")

    return {
        "n_train_mols": len(train_v13),
        "clean_holdout_v2_rows": n_ch_rows,
        "clean_holdout_v2_overlap": 0,
        "n_forbidden_checked": len(forbidden),
        "sources_checked": sources,
        "overlap_count": 0,
    }


def _deterministic_blake2b_fold(key: str, n_folds: int = 5) -> int:
    h = hashlib.blake2b(key.strip().upper()[:14].encode("ascii"), digest_size=4).digest()
    return int.from_bytes(h, "little") % int(n_folds)


def ensure_strict_v9_folds(pack_dir: Path, data_root: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load & verify `mol_fpnet_v9_folds.npy` (asserting 0 cross-fold `v13_key`/`raw_ik14` leaks)."""
    cache_npy = pack_dir / "mol_fpnet_v9_folds.npy"
    v13_arr = np.load(pack_dir / "mol_v13_key.npy")
    raw_arr = np.load(pack_dir / "mol_raw_ik14.npy")
    n_mols = len(v13_arr)

    if cache_npy.exists():
        folds = np.load(cache_npy)
        if folds.shape != (n_mols,) or folds.dtype != np.int8:
            raise ValueError(f"Invalid {cache_npy}: shape={folds.shape}, dtype={folds.dtype}")
    else:
        s5_p = data_root / "training_pack/structures_5fold.parquet"
        dmi_p = data_root / "training_pack/dmitrii_fold_identity.npz"
        if not (HAS_PYARROW and pq is not None and s5_p.exists() and dmi_p.exists()):
            raise FileNotFoundError(f"Missing {cache_npy} and ({s5_p}, {dmi_p}) for strict 5-fold split!")
        zd = np.load(dmi_p, allow_pickle=False)
        fold_id = np.asarray(zd["fold_identity"], dtype=np.int8)
        is_np250 = np.asarray(zd["is_np250_panel"], dtype=np.bool_)
        s5_v13 = [str(k or "").strip().upper()[:14] for k in pq.read_table(s5_p, columns=["v13_key"])["v13_key"].to_pylist()]
        s5_key_to_folds: dict[str, set[int]] = {}
        for i, kv in enumerate(s5_v13):
            if bool(is_np250[i]) or len(kv) != 14:
                continue
            s5_key_to_folds.setdefault(kv, set()).add(int(fold_id[i]))
        folds = np.full(n_mols, -1, dtype=np.int8)
        for mid in range(n_mols):
            kv = v13_arr[mid].decode("ascii").strip().upper()[:14]
            kr = raw_arr[mid].decode("ascii").strip().upper()[:14]
            fs: set[int] = set()
            if kv in s5_key_to_folds:
                fs |= s5_key_to_folds[kv]
            if kr in s5_key_to_folds:
                fs |= s5_key_to_folds[kr]
            if len(fs) == 1:
                folds[mid] = next(iter(fs))
            elif len(fs) == 0:
                folds[mid] = _deterministic_blake2b_fold(kv if kv else kr)
        kf: dict[str, set[int]] = {}
        for mid in range(n_mols):
            f = int(folds[mid])
            if f < 0:
                continue
            for k in (
                v13_arr[mid].decode("ascii").strip().upper()[:14],
                raw_arr[mid].decode("ascii").strip().upper()[:14],
            ):
                if len(k) == 14:
                    kf.setdefault(k, set()).add(f)
        bad_k = {k for k, fs in kf.items() if len(fs) > 1}
        for mid in range(n_mols):
            kv = v13_arr[mid].decode("ascii").strip().upper()[:14]
            kr = raw_arr[mid].decode("ascii").strip().upper()[:14]
            if kv in bad_k or kr in bad_k:
                folds[mid] = -1
        tmp_n = cache_npy.with_suffix(".tmp.npy")
        np.save(tmp_n, folds)
        os.replace(tmp_n, cache_npy)

    # Always verify 0 cross-fold key overlaps
    fold_keys: list[set[str]] = [set() for _ in range(5)]
    for mid in range(n_mols):
        f = int(folds[mid])
        if 0 <= f <= 4:
            kv = v13_arr[mid].decode("ascii").strip().upper()[:14]
            kr = raw_arr[mid].decode("ascii").strip().upper()[:14]
            if len(kv) == 14:
                fold_keys[f].add(kv)
            if len(kr) == 14:
                fold_keys[f].add(kr)
    leaks = sum(
        len(fold_keys[f] & set().union(*(fold_keys[g] for g in range(5) if g != f)))
        for f in range(5)
    )
    assert leaks == 0, f"FAIL-CLOSED: {leaks} cross-fold key overlaps in {cache_npy}!"
    audit = {
        "n_mols": n_mols,
        "per_fold_counts": {str(f): int((folds == f).sum()) for f in range(5)},
        "masked_conflicts": int((folds < 0).sum()),
        "fold_leak_count": 0,
        "source": str(cache_npy),
    }
    return folds, audit


# ===========================================================================
# 2. Pre-Tokenized Canonical Stereofree SMILES CSR Cache (~20 MB for 411k mols!)
# ===========================================================================
def _decode_csr_strings(data_u8: np.ndarray, ptr: np.ndarray) -> list[str]:
    raw = np.asarray(data_u8, dtype=np.uint8).tobytes()
    n = len(ptr) - 1
    return [raw[int(ptr[i]) : int(ptr[i + 1])].decode("utf-8", errors="ignore") for i in range(n)]


def _init_smi_worker() -> None:
    if HAS_RDKIT:
        RDLogger.DisableLog("rdApp.*")


def _tokenize_smiles_chunk(args_pair: tuple[list[str], int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    smis, max_len = args_pair
    lens = np.empty(len(smis), dtype=np.int32)
    emasses = np.empty(len(smis), dtype=np.float32)
    tok_parts: list[np.ndarray] = []
    for i, smi in enumerate(smis):
        canon, em, _ = canonicalize_smiles_stereofree(smi)
        toks = tokenize_canonical_smiles(canon, max_len=max_len)
        lens[i] = len(toks)
        emasses[i] = em
        tok_parts.append(toks)
    tok_cat = np.concatenate(tok_parts, axis=0) if tok_parts else np.zeros(0, dtype=np.uint8)
    return lens, tok_cat, emasses


def ensure_smiles_token_csr_cache(
    pack_dir: Path,
    *,
    max_smi_len: int = 128,
    workers: int = 6,
) -> dict[str, np.ndarray]:
    """Load or build compact canonical stereofree SMILES token CSR (`mol_specgpt_smi_tok_v1.npz`)."""
    cache_p = pack_dir / f"mol_specgpt_smi_tok_L{max_smi_len}_v1.npz"
    mol_ptr = np.load(pack_dir / "mol_smiles_ptr.npy")
    n_mols = len(mol_ptr) - 1

    if cache_p.is_file():
        z = np.load(cache_p, allow_pickle=False)
        if len(z["tok_indptr"]) == n_mols + 1:
            return {
                "tok_indptr": z["tok_indptr"].astype(np.int64),
                "tok_ids": z["tok_ids"].astype(np.uint8),
                "mol_exact_mass": z["mol_exact_mass"].astype(np.float32),
            }

    t0 = time.perf_counter()
    smis = _decode_csr_strings(np.load(pack_dir / "mol_smiles_bytes.npy"), mol_ptr)
    print(f"[SMILES Tok Cache] Canonicalizing & tokenizing {n_mols:,} mols (workers={workers})...", flush=True)
    chunk_sz = 4096
    chunks = [(smis[i : i + chunk_sz], max_smi_len) for i in range(0, n_mols, chunk_sz)]
    if workers <= 1 or n_mols < 2000:
        _init_smi_worker()
        parts = [_tokenize_smiles_chunk(ch) for ch in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_smi_worker) as ex:
            parts = list(ex.map(_tokenize_smiles_chunk, chunks))

    lens = np.concatenate([p[0] for p in parts], axis=0)
    tok_indptr = np.zeros(n_mols + 1, dtype=np.int64)
    np.cumsum(lens, out=tok_indptr[1:])
    tok_ids = np.concatenate([p[1] for p in parts], axis=0)
    calc_mass = np.concatenate([p[2] for p in parts], axis=0)

    # Fallback to pack's mol_exact_mass wherever RDKit mass was 0
    if (pack_dir / "mol_exact_mass.npy").is_file():
        pack_mass = np.load(pack_dir / "mol_exact_mass.npy").astype(np.float32)
        calc_mass = np.where(calc_mass > 1.0, calc_mass, pack_mass)

    out = {"tok_indptr": tok_indptr, "tok_ids": tok_ids, "mol_exact_mass": calc_mass}
    tmp = cache_p.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, cache_p)
    mb = sum(v.nbytes for v in out.values()) / 1e6
    print(
        f"[SMILES Tok Cache] Saved {cache_p.name}: mols={n_mols:,}, tokens={len(tok_ids):,} "
        f"(avg {len(tok_ids)/max(1, n_mols):.1f} tok/mol, {mb:.1f} MB) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out


# ===========================================================================
# 3. Strict In-Fold Exact-Formula / ±10 ppm Hard-Negative Isomer Index
# ===========================================================================
class ExactFormulaIsomerIndex:
    """Fast exact-formula -> ±10 ppm -> nearest-mass isomer negative sampler (zero duplicate connectivity!)."""

    def __init__(
        self,
        pool_mids: np.ndarray,
        mol_exact_mass: np.ndarray,
        mol_formula_bytes: np.ndarray,
        mol_formula_ptr: np.ndarray,
        mol_v13_key: np.ndarray,
        mol_raw_ik14: np.ndarray,
        ppm_window: float = 10.0,
    ) -> None:
        self.ppm_window = float(ppm_window)
        self.mol_exact_mass = np.asarray(mol_exact_mass, dtype=np.float64)
        pool_mids = np.asarray(pool_mids, dtype=np.int32)
        masses = self.mol_exact_mass[pool_mids]
        ord_m = np.argsort(masses, kind="mergesort")
        self.sorted_mids = pool_mids[ord_m]
        self.sorted_masses = masses[ord_m]
        self.n = len(self.sorted_mids)

        raw_f = np.asarray(mol_formula_bytes, dtype=np.uint8).tobytes()
        form_buckets: dict[bytes, list[int]] = defaultdict(list)
        for mid in self.sorted_mids.tolist():
            f0, f1 = int(mol_formula_ptr[mid]), int(mol_formula_ptr[mid + 1])
            form_buckets[raw_f[f0:f1]].append(mid)
        self.form_arrays: dict[bytes, np.ndarray] = {
            fb: np.array(arr, dtype=np.int32) for fb, arr in form_buckets.items() if len(arr) >= 2
        }
        self.mol_formula_bytes = raw_f
        self.mol_formula_ptr = np.asarray(mol_formula_ptr, dtype=np.int64)
        self.mol_v13 = mol_v13_key
        self.mol_raw = mol_raw_ik14

        tols = np.maximum(0.005, self.sorted_masses * (self.ppm_window * 1e-6))
        self.win_lo = np.searchsorted(self.sorted_masses, self.sorted_masses - tols, side="left").astype(np.int32)
        self.win_hi = np.searchsorted(self.sorted_masses, self.sorted_masses + tols, side="right").astype(np.int32)
        self.mid_to_spos = np.full(len(self.mol_exact_mass), -1, dtype=np.int32)
        self.mid_to_spos[self.sorted_mids] = np.arange(self.n, dtype=np.int32)

    def formula_bucket_size(self, mid: int) -> int:
        f0, f1 = int(self.mol_formula_ptr[mid]), int(self.mol_formula_ptr[mid + 1])
        arr = self.form_arrays.get(self.mol_formula_bytes[f0:f1])
        return int(len(arr)) if arr is not None else 1

    def sample_hard_negatives(
        self,
        mid: int,
        n_neg: int,
        rng: np.random.Generator,
        *,
        exact_formula_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Return `(cands [1+n_neg] with slot 0 == mid, valid_mask [1+n_neg], n_same_formula_negs)`."""
        chosen: list[int] = []
        seen: set[int] = {mid}
        seen_v13 = {self.mol_v13[mid]}
        seen_raw = {self.mol_raw[mid]}

        def _try_add(cand: int) -> bool:
            if cand in seen or self.mol_v13[cand] in seen_v13 or self.mol_raw[cand] in seen_raw:
                return False
            seen.add(cand)
            seen_v13.add(self.mol_v13[cand])
            seen_raw.add(self.mol_raw[cand])
            chosen.append(cand)
            return True

        # 1. Exact same-formula isomers first
        f0, f1 = int(self.mol_formula_ptr[mid]), int(self.mol_formula_ptr[mid + 1])
        f_arr = self.form_arrays.get(self.mol_formula_bytes[f0:f1])
        if f_arr is not None and len(f_arr) > 1:
            if len(f_arr) <= n_neg * 2 + 4:
                for pi in rng.permutation(len(f_arr)):
                    if _try_add(int(f_arr[int(pi)])) and len(chosen) >= n_neg:
                        break
            else:
                for pi in rng.integers(0, len(f_arr), size=n_neg * 3 + 8):
                    if _try_add(int(f_arr[int(pi)])) and len(chosen) >= n_neg:
                        break
                if len(chosen) < n_neg:
                    for pi in rng.permutation(len(f_arr)):
                        if _try_add(int(f_arr[int(pi)])) and len(chosen) >= n_neg:
                            break
        n_sf = len(chosen)

        # 2. ±ppm exact-mass isomers (unless strict exact_formula_only requested)
        if (not exact_formula_only) and len(chosen) < n_neg:
            spos = int(self.mid_to_spos[mid])
            if spos >= 0:
                lo, hi = int(self.win_lo[spos]), int(self.win_hi[spos])
            else:
                m0 = float(self.mol_exact_mass[mid])
                tol = max(0.005, m0 * (self.ppm_window * 1e-6))
                lo = int(np.searchsorted(self.sorted_masses, m0 - tol, side="left"))
                hi = int(np.searchsorted(self.sorted_masses, m0 + tol, side="right"))
                spos = int(np.searchsorted(self.sorted_masses, m0, side="left"))
            if (hi - lo) > 1:
                span = hi - lo
                need = n_neg - len(chosen)
                if span <= need * 3 + 8:
                    for p in rng.permutation(span) + lo:
                        if _try_add(int(self.sorted_mids[int(p)])) and len(chosen) >= n_neg:
                            break
                else:
                    for p in rng.integers(lo, hi, size=need * 4 + 12):
                        if _try_add(int(self.sorted_mids[int(p)])) and len(chosen) >= n_neg:
                            break
            # 3. Expanding nearest-mass window fallback
            if len(chosen) < n_neg:
                radius = max(n_neg * 4, 48)
                m0 = float(self.mol_exact_mass[mid])
                while len(chosen) < n_neg and radius <= self.n:
                    lo2 = max(0, spos - radius)
                    hi2 = min(self.n, spos + radius + 1)
                    lpos = np.arange(lo2, hi2, dtype=np.int32)
                    dm = np.abs(self.sorted_masses[lpos] - m0)
                    for idx_l in np.argsort(dm, kind="mergesort"):
                        if _try_add(int(self.sorted_mids[int(lpos[int(idx_l)])])) and len(chosen) >= n_neg:
                            break
                    if lo2 == 0 and hi2 == self.n:
                        break
                    radius *= 2

        cands = np.full(1 + n_neg, mid, dtype=np.int32)
        mask = np.zeros(1 + n_neg, dtype=np.bool_)
        cands[0] = mid
        mask[0] = True
        n_got = min(len(chosen), n_neg)
        if n_got > 0:
            cands[1 : 1 + n_got] = chosen[:n_got]
            mask[1 : 1 + n_got] = True
        return cands, mask, n_sf


def _build_filtered_spec_csr(
    spec_keep: np.ndarray,
    mol_spec_ptr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_struct = len(mol_spec_ptr) - 1
    orig_counts = np.diff(mol_spec_ptr).astype(np.int64)
    spec_to_mol = np.repeat(np.arange(n_struct, dtype=np.int32), orig_counts)
    kept_sids = np.flatnonzero(spec_keep).astype(np.int32)
    kept_mols = spec_to_mol[kept_sids]
    counts = np.bincount(kept_mols, minlength=n_struct).astype(np.int64)
    ptr = np.zeros(n_struct + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    return ptr, kept_sids, counts, spec_to_mol


# ===========================================================================
# 4. Fast Micro-Batch Assemblers (Pure Generative NLL & Joint NLL + Bayes-Ratio)
# ===========================================================================
def _slice_smi_tokens(smi_csr: dict[str, np.ndarray], mids: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    ptr = smi_csr["tok_indptr"]
    ids = smi_csr["tok_ids"]
    em = smi_csr["mol_exact_mass"]
    toks = [ids[int(ptr[m]) : int(ptr[m + 1])] for m in mids.tolist()]
    return toks, em[mids].astype(np.float32)


def assemble_nll_microbatch(
    spec_ids: np.ndarray,
    pack: dict[str, Any],
    smi_csr: dict[str, np.ndarray],
    *,
    max_peaks: int = 48,
    max_smi_len: int = 128,
    unk_ce_drop: float = 0.25,
    augment: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Assemble pure generative NLL micro-batch of `B` real `(spectrum, true_mol)` pairs."""
    b = len(spec_ids)
    mids = pack["spec_to_mol"][spec_ids]
    sp_prec = pack["sp_prec"]
    sp_mode = pack["sp_mode"]
    sp_add = pack["sp_add"]
    sp_ce = pack["sp_ce"]
    sp_ramp = pack["sp_ramp"]
    sp_pk_ptr = pack["sp_pk_ptr"]
    pk_mz_q = pack["pk_mz_q"]
    pk_it_q = pack["pk_it_q"]

    pk_items = []
    mode_arr = np.empty(b, dtype=np.int64)
    add_arr = np.empty(b, dtype=np.int64)
    ceb_arr = np.empty(b, dtype=np.int64)
    cec_arr = np.empty((b, 3), dtype=np.float32)

    for i, sid in enumerate(spec_ids.tolist()):
        p0, p1 = int(sp_pk_ptr[sid]), int(sp_pk_ptr[sid + 1])
        mzs = np.asarray(pk_mz_q[p0:p1], dtype=np.float64) * 1e-4
        its = np.asarray(pk_it_q[p0:p1], dtype=np.float64) / 65535.0
        pk_items.append(
            encode_peak_sequence_descending(
                mzs, its, float(sp_prec[sid]), max_peaks=max_peaks, augment=augment, rng=rng
            )
        )
        mode_arr[i] = int(sp_mode[sid])
        add_arr[i] = int(sp_add[sid])
        drop_ce = augment and rng is not None and float(rng.random()) < float(unk_ce_drop)
        if drop_ce:
            ceb_arr[i] = CE_BUCKET_UNK
            cec_arr[i] = (0.0, 0.0, 0.0)
        else:
            bkt, cn, ck, rf = encode_ce_bucket(float(sp_ce[sid]), is_ramp=int(sp_ramp[sid]))
            ceb_arr[i] = bkt
            cec_arr[i] = (cn, ck, rf)

    pk_b = collate_peak_sequences(pk_items, max_peaks=max_peaks)
    uniq_mids, inv_idx = np.unique(mids, return_inverse=True)
    tok_list, uniq_em = _slice_smi_tokens(smi_csr, uniq_mids)
    smi_toks, smi_val = collate_smiles_tokens(tok_list, max_len=max_smi_len)

    return {
        "mode": "nll",
        "uniq_smi_ids": torch.from_numpy(smi_toks),
        "uniq_smi_valid": torch.from_numpy(smi_val),
        "pair_u_idx": torch.from_numpy(inv_idx.astype(np.int64)),
        "mol_exact_mass": torch.from_numpy(uniq_em[inv_idx]),
        "mode_id": torch.from_numpy(mode_arr),
        "adduct_id": torch.from_numpy(add_arr),
        "ce_bucket": torch.from_numpy(ceb_arr),
        "ce_cont": torch.from_numpy(cec_arr),
        "prec_mz": torch.from_numpy(pk_b["prec_mz"]),
        "in_mz_int": torch.from_numpy(pk_b["in_mz_int"]),
        "in_mz_frac": torch.from_numpy(pk_b["in_mz_frac"]),
        "in_nl_int": torch.from_numpy(pk_b["in_nl_int"]),
        "in_int_bin": torch.from_numpy(pk_b["in_int_bin"]),
        "in_cont": torch.from_numpy(pk_b["in_cont"]),
        "tgt_mz_int": torch.from_numpy(pk_b["tgt_mz_int"]),
        "tgt_mz_frac": torch.from_numpy(pk_b["tgt_mz_frac"]),
        "tgt_int_bin": torch.from_numpy(pk_b["tgt_int_bin"]),
    }


def assemble_bayes_microbatch(
    spec_ids: np.ndarray,
    cand_mids: np.ndarray,   # [B, K] where slot 0 == true mol!
    cand_mask: np.ndarray,   # [B, K] bool
    pack: dict[str, Any],
    smi_csr: dict[str, np.ndarray],
    *,
    max_peaks: int = 48,
    max_smi_len: int = 128,
    unk_ce_drop: float = 0.25,
    augment: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Assemble joint NLL + Exact-Formula Bayes-Ratio micro-batch (`B` groups x `K` isomers).

    Deduplicates all unique SMILES across the `[B, K]` grid so the Molecule Encoder runs ONCE per unique SMILES,
    while tile-expanding each spectrum cleanly across its `K` candidate isomers!
    """
    b, k = cand_mids.shape
    sp_prec = pack["sp_prec"]
    sp_mode = pack["sp_mode"]
    sp_add = pack["sp_add"]
    sp_ce = pack["sp_ce"]
    sp_ramp = pack["sp_ramp"]
    sp_pk_ptr = pack["sp_pk_ptr"]
    pk_mz_q = pack["pk_mz_q"]
    pk_it_q = pack["pk_it_q"]

    pk_items = []
    mode_arr = np.empty(b, dtype=np.int64)
    add_arr = np.empty(b, dtype=np.int64)
    ceb_arr = np.empty(b, dtype=np.int64)
    cec_arr = np.empty((b, 3), dtype=np.float32)

    for i, sid in enumerate(spec_ids.tolist()):
        p0, p1 = int(sp_pk_ptr[sid]), int(sp_pk_ptr[sid + 1])
        mzs = np.asarray(pk_mz_q[p0:p1], dtype=np.float64) * 1e-4
        its = np.asarray(pk_it_q[p0:p1], dtype=np.float64) / 65535.0
        pk_items.append(
            encode_peak_sequence_descending(
                mzs, its, float(sp_prec[sid]), max_peaks=max_peaks, augment=augment, rng=rng
            )
        )
        mode_arr[i] = int(sp_mode[sid])
        add_arr[i] = int(sp_add[sid])
        drop_ce = augment and rng is not None and float(rng.random()) < float(unk_ce_drop)
        if drop_ce:
            ceb_arr[i] = CE_BUCKET_UNK
            cec_arr[i] = (0.0, 0.0, 0.0)
        else:
            bkt, cn, ck, rf = encode_ce_bucket(float(sp_ce[sid]), is_ramp=int(sp_ramp[sid]))
            ceb_arr[i] = bkt
            cec_arr[i] = (cn, ck, rf)

    pk_b = collate_peak_sequences(pk_items, max_peaks=max_peaks)

    flat_cands = cand_mids.reshape(-1)
    uniq_mids, inv_idx = np.unique(flat_cands, return_inverse=True)
    tok_list, uniq_em = _slice_smi_tokens(smi_csr, uniq_mids)
    smi_toks, smi_val = collate_smiles_tokens(tok_list, max_len=max_smi_len)

    # Repeat spectrum arrays K times along axis 0 -> [B*K, ...] matching flat_cands!
    def _rep_k(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.repeat(arr, k, axis=0))

    return {
        "mode": "bayes",
        "b_groups": int(b),
        "k_group": int(k),
        "uniq_smi_ids": torch.from_numpy(smi_toks),
        "uniq_smi_valid": torch.from_numpy(smi_val),
        "pair_u_idx": torch.from_numpy(inv_idx.astype(np.int64)),
        "mol_exact_mass": torch.from_numpy(uniq_em[inv_idx]),
        "cand_mask": torch.from_numpy(cand_mask.astype(np.bool_)),
        "mode_id": _rep_k(mode_arr),
        "adduct_id": _rep_k(add_arr),
        "ce_bucket": _rep_k(ceb_arr),
        "ce_cont": _rep_k(cec_arr),
        "prec_mz": _rep_k(pk_b["prec_mz"]),
        "in_mz_int": _rep_k(pk_b["in_mz_int"]),
        "in_mz_frac": _rep_k(pk_b["in_mz_frac"]),
        "in_nl_int": _rep_k(pk_b["in_nl_int"]),
        "in_int_bin": _rep_k(pk_b["in_int_bin"]),
        "in_cont": _rep_k(pk_b["in_cont"]),
        "tgt_mz_int": _rep_k(pk_b["tgt_mz_int"]),
        "tgt_mz_frac": _rep_k(pk_b["tgt_mz_frac"]),
        "tgt_int_bin": _rep_k(pk_b["tgt_int_bin"]),
    }


# ===========================================================================
# 5. Live Every-Epoch MRR@25 Evaluators (Held-Out Fold K=25, NP250, eval_1059)
# ===========================================================================
def _compute_mrr25_from_scores(scores: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    """Compute MRR@25, Top-1, Top-5 where slot `0` is ALWAYS the true structure."""
    n = scores.shape[0]
    if n == 0:
        return {"mrr25": 0.0, "top1": 0.0, "top5": 0.0}
    mrr_s = t1_s = t5_s = 0.0
    for i in range(n):
        sc = np.where(valid_mask[i], scores[i], -1e9)
        s0 = sc[0]
        # Conservative tie handling: count strictly greater + half of ties? Standard: strictly greater + 1
        rk = 1 + int(np.sum(sc[1:] >= s0))
        if rk <= 25:
            mrr_s += 1.0 / float(rk)
        if rk == 1:
            t1_s += 1.0
        if rk <= 5:
            t5_s += 1.0
    return {
        "mrr25": round(mrr_s / n, 5),
        "top1": round(t1_s / n, 5),
        "top5": round(t5_s / n, 5),
    }


def build_heldout_eval_panel(
    val_mols: np.ndarray,
    full_iso_idx: ExactFormulaIsomerIndex,
    pack: dict[str, Any],
    *,
    n_eval: int = 512,
    k_cands: int = 25,
    max_specs_eval: int = 4,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Build deterministic held-out fold (`folds == f`) `K=25` exact-formula isomer eval panel."""
    rng = np.random.default_rng(seed)
    fsizes = np.array([full_iso_idx.formula_bucket_size(int(m)) for m in val_mols], dtype=np.int32)
    hard = val_mols[fsizes >= 5]
    med = val_mols[(fsizes >= 2) & (fsizes < 5)]
    rest = val_mols[fsizes < 2]

    chosen: list[int] = []
    for pool in (hard, med, rest):
        if len(chosen) >= n_eval:
            break
        need = n_eval - len(chosen)
        if len(pool) <= need:
            chosen.extend(int(x) for x in rng.permutation(pool))
        else:
            chosen.extend(int(x) for x in rng.choice(pool, size=need, replace=False))

    q_mids = np.array(chosen, dtype=np.int32)
    n_q = len(q_mids)
    cand_mids = np.empty((n_q, k_cands), dtype=np.int32)
    cand_mask = np.empty((n_q, k_cands), dtype=np.bool_)
    sf_cnts = np.empty(n_q, dtype=np.int32)
    q_spec_lists: list[list[int]] = []

    sp_ptr = pack["clean_mol_ptr"]
    sp_ids = pack["clean_mol_ids"]
    sp_mode = pack["sp_mode"]

    for i, mid in enumerate(q_mids.tolist()):
        c_arr, m_arr, n_sf = full_iso_idx.sample_hard_negatives(mid, k_cands - 1, rng, exact_formula_only=False)
        cand_mids[i] = c_arr
        cand_mask[i] = m_arr
        sf_cnts[i] = n_sf
        s0, s1 = int(sp_ptr[mid]), int(sp_ptr[mid + 1])
        avail = sp_ids[s0:s1]
        pos = [int(s) for s in avail if int(sp_mode[s]) == MODE_POS]
        neg = [int(s) for s in avail if int(sp_mode[s]) == MODE_NEG]
        pick: list[int] = []
        pi = ni = 0
        while len(pick) < max_specs_eval and (pi < len(pos) or ni < len(neg)):
            if pi < len(pos):
                pick.append(pos[pi])
                pi += 1
            if len(pick) < max_specs_eval and ni < len(neg):
                pick.append(neg[ni])
                ni += 1
        if not pick and len(avail) > 0:
            pick = [int(avail[0])]
        q_spec_lists.append(pick)

    return {
        "query_mids": q_mids,
        "cand_mids": cand_mids,
        "cand_mask": cand_mask,
        "q_spec_lists": q_spec_lists,
        "mean_same_formula": round(float(sf_cnts.mean()), 2) if n_q else 0.0,
        "n_mols": n_q,
        "k_cands": k_cands,
    }


@torch.inference_mode()
def evaluate_heldout_panel(
    model: SpecGPTStoryteller411k,
    panel: dict[str, Any],
    pack: dict[str, Any],
    smi_csr: dict[str, np.ndarray],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    pair_bs: int = 256,
) -> dict[str, Any]:
    """Evaluate held-out fold `K=25` isomer panel across all 5 SpecGPT Bayes views + exact NLL!"""
    t0 = time.perf_counter()
    was_train = model.training
    model.eval()
    use_amp = device.type == "cuda"
    store_dt = amp_dtype if use_amp else torch.float32

    cand_mids = panel["cand_mids"]
    cand_mask = panel["cand_mask"]
    q_spec_lists = panel["q_spec_lists"]
    n_q, k_c = cand_mids.shape

    # Encode all unique candidate SMILES in the eval panel ONCE!
    uniq_mids, inv_flat = np.unique(cand_mids.reshape(-1), return_inverse=True)
    cand_u_idx = inv_flat.reshape(n_q, k_c)
    tok_list, uniq_em = _slice_smi_tokens(smi_csr, uniq_mids)
    n_u = len(uniq_mids)
    g_max_smi = min(model.cfg.max_smi_len, max(2, max(len(t) for t in tok_list)))
    u_mem = torch.zeros((n_u, g_max_smi, model.cfg.d_model), dtype=store_dt, device=device)
    u_pool = torch.zeros((n_u, model.cfg.d_model), dtype=store_dt, device=device)
    u_val = torch.zeros((n_u, g_max_smi), dtype=torch.bool, device=device)

    for u0 in range(0, n_u, 512):
        u1 = min(n_u, u0 + 512)
        tnp, vnp = collate_smiles_tokens(tok_list[u0:u1], max_len=model.cfg.max_smi_len)
        lc = tnp.shape[1]
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
        with ctx:
            mm, mp = model.encode_smiles(torch.from_numpy(tnp).to(device), torch.from_numpy(vnp).to(device))
        u_mem[u0:u1, :lc] = mm.to(dtype=store_dt)
        u_pool[u0:u1] = mp.to(dtype=store_dt)
        u_val[u0:u1, :lc] = torch.from_numpy(vnp).to(device)

    # Pre-encode all query spectra
    sp_prec = pack["sp_prec"]
    sp_mode = pack["sp_mode"]
    sp_add = pack["sp_add"]
    sp_ce = pack["sp_ce"]
    sp_ramp = pack["sp_ramp"]
    sp_pk_ptr = pack["sp_pk_ptr"]
    pk_mz_q = pack["pk_mz_q"]
    pk_it_q = pack["pk_it_q"]

    spec_enc_cache: dict[int, dict[str, Any]] = {}
    work: list[tuple[int, int, int, int, int]] = []  # (seq_len, qi, sid, ci, uid)
    for qi in range(n_q):
        for sid in q_spec_lists[qi]:
            if sid not in spec_enc_cache:
                p0, p1 = int(sp_pk_ptr[sid]), int(sp_pk_ptr[sid + 1])
                mzs = np.asarray(pk_mz_q[p0:p1], dtype=np.float64) * 1e-4
                its = np.asarray(pk_it_q[p0:p1], dtype=np.float64) / 65535.0
                pk = encode_peak_sequence_descending(mzs, its, float(sp_prec[sid]), max_peaks=model.cfg.max_peaks, augment=False)
                bkt, cn, ck, rf = encode_ce_bucket(float(sp_ce[sid]), is_ramp=int(sp_ramp[sid]))
                spec_enc_cache[sid] = {
                    "pk": pk,
                    "mode_id": int(sp_mode[sid]),
                    "adduct_id": int(sp_add[sid]),
                    "ce_bkt": bkt,
                    "ce_cont": np.array([cn, ck, rf], dtype=np.float32),
                    "ce_known": bool(ck > 0.5),
                }
            sl = int(spec_enc_cache[sid]["pk"]["seq_len"])
            for ci in range(k_c):
                if cand_mask[qi, ci]:
                    work.append((sl, qi, sid, ci, int(cand_u_idx[qi, ci])))

    work.sort(key=lambda x: x[0])
    s_tot = np.zeros((n_q, k_c), dtype=np.float64)
    s_mz = np.zeros((n_q, k_c), dtype=np.float64)
    s_frac = np.zeros((n_q, k_c), dtype=np.float64)
    s_int = np.zeros((n_q, k_c), dtype=np.float64)
    s_unk = np.zeros((n_q, k_c), dtype=np.float64)
    s_steps = np.zeros((n_q, k_c), dtype=np.float64)
    s_peaks = np.zeros((n_q, k_c), dtype=np.float64)

    # Track positive-only generative NLL breakdown
    pos_nll_mz_int = pos_nll_frac = pos_nll_int = pos_steps = pos_pks = 0.0

    for w0 in range(0, len(work), pair_bs):
        w1 = min(len(work), w0 + pair_bs)
        ch = work[w0:w1]
        bs = len(ch)
        uids = np.array([x[4] for x in ch], dtype=np.int64)
        pks = [spec_enc_cache[x[2]]["pk"] for x in ch]
        pk_b = collate_peak_sequences(pks, max_peaks=model.cfg.max_peaks)

        t_uid = torch.from_numpy(uids).to(device)
        b_mem = u_mem[t_uid]
        b_pool = u_pool[t_uid]
        b_sval = u_val[t_uid]
        l_sb = max(2, int(b_sval.any(dim=0).nonzero()[-1].item()) + 1)
        b_mem, b_sval = b_mem[:, :l_sb], b_sval[:, :l_sb]

        t_mode = torch.tensor([spec_enc_cache[x[2]]["mode_id"] for x in ch], dtype=torch.long, device=device)
        t_add = torch.tensor([spec_enc_cache[x[2]]["adduct_id"] for x in ch], dtype=torch.long, device=device)
        t_ceb = torch.tensor([spec_enc_cache[x[2]]["ce_bkt"] for x in ch], dtype=torch.long, device=device)
        t_cec = torch.from_numpy(np.stack([spec_enc_cache[x[2]]["ce_cont"] for x in ch], axis=0)).to(device)
        ce_kn_np = np.array([spec_enc_cache[x[2]]["ce_known"] for x in ch], dtype=np.bool_)
        t_em = torch.from_numpy(uniq_em[uids]).to(device)
        t_pm = torch.from_numpy(pk_b["prec_mz"]).to(device)
        t_in_mi = torch.from_numpy(pk_b["in_mz_int"]).to(device)
        t_in_mf = torch.from_numpy(pk_b["in_mz_frac"]).to(device)
        t_in_nl = torch.from_numpy(pk_b["in_nl_int"]).to(device)
        t_in_ib = torch.from_numpy(pk_b["in_int_bin"]).to(device)
        t_in_ct = torch.from_numpy(pk_b["in_cont"]).to(device)
        t_tg_mi = torch.from_numpy(pk_b["tgt_mz_int"]).to(device)
        t_tg_mf = torch.from_numpy(pk_b["tgt_mz_frac"]).to(device)
        t_tg_ib = torch.from_numpy(pk_b["tgt_int_bin"]).to(device)

        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
        with ctx:
            res = model.score_log_likelihood_from_encoded(
                b_mem, b_pool, b_sval, t_mode, t_add, t_ceb, t_cec, t_em, t_pm,
                t_in_mi, t_in_mf, t_in_nl, t_in_ib, t_in_ct, t_tg_mi, t_tg_mf, t_tg_ib,
            )

        ll_tot = res["ll_total_sum"].cpu().numpy()
        ll_mz = res["ll_mz_sum"].cpu().numpy()
        ll_mi = res["ll_mz_int_sum"].cpu().numpy()
        ll_fr = res["ll_mz_frac_sum"].cpu().numpy()
        ll_ib = res["ll_int_sum"].cpu().numpy()
        n_st = res["n_valid_steps"].cpu().numpy()
        n_pk = res["n_valid_peaks"].cpu().numpy()

        ll_unk = ll_tot.copy()
        if bool(ce_kn_np.any()):
            kn_i = np.flatnonzero(ce_kn_np)
            t_ki = torch.from_numpy(kn_i).to(device)
            with ctx:
                res_u = model.score_log_likelihood_from_encoded(
                    b_mem[t_ki], b_pool[t_ki], b_sval[t_ki],
                    t_mode[t_ki], t_add[t_ki],
                    torch.full((len(kn_i),), CE_BUCKET_UNK, dtype=torch.long, device=device),
                    torch.zeros((len(kn_i), 3), dtype=torch.float32, device=device),
                    t_em[t_ki], t_pm[t_ki],
                    t_in_mi[t_ki], t_in_mf[t_ki], t_in_nl[t_ki], t_in_ib[t_ki], t_in_ct[t_ki],
                    t_tg_mi[t_ki], t_tg_mf[t_ki], t_tg_ib[t_ki],
                )
            ll_unk[kn_i] = res_u["ll_total_sum"].cpu().numpy()

        for j in range(bs):
            _, qi, _, ci, _ = ch[j]
            s_tot[qi, ci] += float(ll_tot[j])
            s_mz[qi, ci] += float(ll_mz[j])
            s_frac[qi, ci] += float(ll_fr[j])
            s_int[qi, ci] += float(ll_ib[j])
            s_unk[qi, ci] += float(ll_unk[j])
            s_steps[qi, ci] += float(n_st[j])
            s_peaks[qi, ci] += float(n_pk[j])
            if ci == 0:
                pos_nll_mz_int += -float(ll_mi[j])
                pos_nll_frac += -float(ll_fr[j])
                pos_nll_int += -float(ll_ib[j])
                pos_steps += float(n_st[j])
                pos_pks += float(n_pk[j])

    t_den = np.maximum(1.0, s_steps)
    p_den = np.maximum(1.0, s_peaks)
    v_tot = s_tot / t_den
    v_mz = s_mz / t_den
    v_frac = s_frac / p_den
    v_unk = s_unk / t_den
    v_dual = 0.5 * (v_tot + v_unk)

    nll_mi = pos_nll_mz_int / max(1.0, pos_steps)
    nll_fr = pos_nll_frac / max(1.0, pos_pks)
    nll_ib = pos_nll_int / max(1.0, pos_pks)

    if was_train:
        model.train()

    return {
        "n_mols": n_q,
        "k_cands": k_c,
        "mean_same_formula": panel["mean_same_formula"],
        "eval_sec": round(time.perf_counter() - t0, 2),
        "val_nll_total": round(nll_mi + nll_fr + model.cfg.int_loss_weight * nll_ib, 4),
        "val_nll_mz_int": round(nll_mi, 4),
        "val_nll_mz_frac": round(nll_fr, 4),
        "val_nll_int": round(nll_ib, 4),
        "gpt_ll_total": _compute_mrr25_from_scores(v_tot, cand_mask),
        "gpt_ll_mz": _compute_mrr25_from_scores(v_mz, cand_mask),
        "gpt_ll_frac": _compute_mrr25_from_scores(v_frac, cand_mask),
        "gpt_ll_unk_ce": _compute_mrr25_from_scores(v_unk, cand_mask),
        "gpt_ll_dual": _compute_mrr25_from_scores(v_dual, cand_mask),
    }


def preload_np250_zero_leak_bundle(
    pack_dir: Path,
    full_iso_idx: ExactFormulaIsomerIndex,
    pack_smiles: list[str],
    *,
    k_cands: int = 25,
    np250_cands_pkl: Path | None = None,
) -> dict[str, Any]:
    """Preload zero-leak `val_np250_dev.npz` (N=125) with K=25 exact-formula/±10ppm decoys or Tier-1 cands."""
    vp = pack_dir / "val_np250_dev.npz"
    if not vp.is_file():
        return {"available": False}
    zv = np.load(vp, allow_pickle=False)
    np_smis = _decode_csr_strings(zv["mol_smiles_bytes"], zv["mol_smiles_ptr"])
    np_forms = _decode_csr_strings(zv["mol_formula_bytes"], zv["mol_formula_ptr"])
    np_mass = zv["mol_exact_mass"].astype(np.float64)
    np_msp = zv["mol_spec_indptr"].astype(np.int64)
    sp_prec = zv["spec_prec_mz"].astype(np.float32)
    sp_mode = zv["spec_mode"].astype(np.int64)
    sp_add = zv["spec_adduct_id"].astype(np.int64)
    sp_ce = zv["spec_ce_ev"].astype(np.float32)
    sp_ramp = zv["spec_is_ramp"].astype(np.uint8)
    pk_ptr = zv["spec_peak_indptr"].astype(np.int64)
    pk_mz_q = zv["peak_mz_q"]
    pk_it_q = zv["peak_it_q"]

    n_q = len(np_smis)
    mol_specs: list[list[dict[str, Any]]] = []
    mol_cand_smis: list[list[str]] = []
    rng = np.random.default_rng(20261129)

    for qi in range(n_q):
        s0, s1 = int(np_msp[qi]), int(np_msp[qi + 1])
        sp_list = []
        for sid in range(s0, s1):
            p0, p1 = int(pk_ptr[sid]), int(pk_ptr[sid + 1])
            sp_list.append(
                {
                    "mz": np.asarray(pk_mz_q[p0:p1], dtype=np.float64) * 1e-4,
                    "it": np.asarray(pk_it_q[p0:p1], dtype=np.float64) / 65535.0,
                    "prec": float(sp_prec[sid]),
                    "mode": int(sp_mode[sid]),
                    "adduct": int(sp_add[sid]),
                    "ce_ev": float(sp_ce[sid]),
                    "is_ramp": int(sp_ramp[sid]),
                }
            )
        mol_specs.append(sp_list)

        # Build K=25 competing isomers: slot 0 = true NP250 molecule, slots 1..24 = exact-formula / ±10 ppm decoys
        cands = [np_smis[qi]]
        fb = np_forms[qi].encode("utf-8")
        f_arr = full_iso_idx.form_arrays.get(fb)
        picked: set[int] = set()
        if f_arr is not None and len(f_arr) > 0:
            perm = rng.permutation(len(f_arr))[: k_cands - 1]
            for pi in perm:
                mid = int(f_arr[int(pi)])
                picked.add(mid)
                cands.append(pack_smiles[mid])
        if len(cands) < k_cands:
            m0 = float(np_mass[qi])
            tol = max(0.005, m0 * 10e-6)
            lo = int(np.searchsorted(full_iso_idx.sorted_masses, m0 - tol, side="left"))
            hi = int(np.searchsorted(full_iso_idx.sorted_masses, m0 + tol, side="right"))
            if hi > lo:
                for p in rng.permutation(hi - lo) + lo:
                    mid = int(full_iso_idx.sorted_mids[int(p)])
                    if mid not in picked:
                        picked.add(mid)
                        cands.append(pack_smiles[mid])
                        if len(cands) >= k_cands:
                            break
        mol_cand_smis.append(cands)

    return {
        "available": True,
        "n_mols": n_q,
        "k_cands": k_cands,
        "mol_specs": mol_specs,
        "mol_cand_smis": mol_cand_smis,
    }


@torch.inference_mode()
def evaluate_np250_zero_leak(
    model: SpecGPTStoryteller411k,
    np_bundle: dict[str, Any],
    amp_dtype: torch.dtype,
    *,
    pair_bs: int = 256,
) -> dict[str, Any]:
    """Evaluate strict zero-leak `val_np250_dev.npz` using `score_specgpt_batch` directly!"""
    if not np_bundle.get("available"):
        return {"skipped": True}
    t0 = time.perf_counter()
    raw = score_specgpt_batch(
        [model],
        np_bundle["mol_specs"],
        np_bundle["mol_cand_smis"],
        max_cands=np_bundle["k_cands"],
        max_specs_per_mol=6,
        pair_batch_size=pair_bs,
        compute_unk_ce_view=True,
        amp_dtype=amp_dtype,
    )
    n_q = np_bundle["n_mols"]
    res: dict[str, Any] = {"n_mols": n_q, "eval_sec": round(time.perf_counter() - t0, 2)}
    for vk in ("gpt_ll_total", "gpt_ll_mz", "gpt_ll_frac", "gpt_ll_unk_ce", "gpt_ll_dual"):
        mrr_s = t1_s = 0.0
        for qi in range(n_q):
            sc = raw[vk][qi]
            if len(sc) < 2 or not np.isfinite(sc[0]):
                continue
            rk = 1 + int(np.sum(sc[1:] >= sc[0]))
            if rk <= 25:
                mrr_s += 1.0 / float(rk)
            if rk == 1:
                t1_s += 1.0
        res[vk] = {"mrr25": round(mrr_s / max(1, n_q), 5), "top1": round(t1_s / max(1, n_q), 5)}
    return res


@torch.inference_mode()
def evaluate_eval1059_optional(
    model: SpecGPTStoryteller411k,
    eval1059_pkl: Path | None,
    fold: int,
    amp_dtype: torch.dtype,
    *,
    pair_bs: int = 256,
) -> dict[str, Any]:
    """Optional strict OOF `eval_1059` pre-bundled eval (`np250`, plus `f0` on fold 0 and `npf1` on fold 1)."""
    if eval1059_pkl is None or not eval1059_pkl.is_file():
        return {"skipped": True}
    t0 = time.perf_counter()
    data = pickle.loads(eval1059_pkl.read_bytes())
    # Expected lightweight dict: {panel_name: {"mol_specs": [...], "mol_cand_smis": [...], "y_list": [...]}}
    panels_to_run = ["np250"]
    if fold == 0 and "f0" in data:
        panels_to_run.append("f0")
    if fold == 1 and "npf1" in data:
        panels_to_run.append("npf1")

    out: dict[str, Any] = {"panels": {}, "eval_sec": 0.0}
    for pname in panels_to_run:
        if pname not in data:
            continue
        p = data[pname]
        raw = score_specgpt_batch(
            [model],
            p["mol_specs"],
            p["mol_cand_smis"],
            max_cands=40,
            max_specs_per_mol=6,
            pair_batch_size=pair_bs,
            compute_unk_ce_view=True,
            amp_dtype=amp_dtype,
        )
        mrr_s = t1_s = 0.0
        n_m = len(p["y_list"])
        for mi in range(n_m):
            sc = raw["gpt_ll_dual"][mi]
            y = np.asarray(p["y_list"][mi], dtype=np.int8)
            oi = np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="stable")[:25]
            hits = np.flatnonzero(y[oi] == 1)
            rr = 1.0 / float(int(hits[0]) + 1) if len(hits) else 0.0
            mrr_s += rr
            t1_s += 1.0 if rr == 1.0 else 0.0
        out["panels"][pname] = {
            "n_mols": n_m,
            "dual_mrr25": round(mrr_s / max(1, n_m), 5),
            "dual_top1": round(t1_s / max(1, n_m), 5),
        }
    out["eval_sec"] = round(time.perf_counter() - t0, 2)
    return out


# ===========================================================================
# 6. Resume-Safe Checkpointing, Drive Backup & Kaggle Publish Helpers
# ===========================================================================
def _sync_to_drive(local_path: Path, drive_dir: Path | None) -> None:
    if drive_dir is None or not local_path.is_file():
        return
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        dst = drive_dir / local_path.name
        tmp = drive_dir / (local_path.name + ".tmp")
        shutil.copy2(local_path, tmp)
        os.replace(tmp, dst)
    except Exception as exc:
        print(f"  [Drive Sync WARN] {local_path.name}: {exc}", flush=True)


def save_resume_checkpoint(
    path: Path,
    *,
    fold: int,
    epoch: int,
    global_step: int,
    best_mrr: float,
    best_epoch: int,
    model: SpecGPTStoryteller411k,
    ema_sd: dict[str, torch.Tensor] | None,
    opt: torch.optim.Optimizer,
    sched: Any,
    scaler: torch.amp.GradScaler,
    history: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fold": int(fold),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_mrr": float(best_mrr),
        "best_epoch": int(best_epoch),
        "config": model.cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema_sd": ({k: v.detach().cpu() for k, v in ema_sd.items()} if ema_sd is not None else None),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "history": history,
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def publish_to_kaggle(out_dir: Path, slug: str, title: str, msg: str) -> None:
    pub_dir = out_dir / "_kaggle_publish"
    pub_dir.mkdir(parents=True, exist_ok=True)
    for p in list(out_dir.glob("specgpt_storyteller_411k_fold*_fp16.pt")) + list(out_dir.glob("*_metrics.json")):
        dst = pub_dir / p.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.link(p, dst)
    meta = {"title": title, "id": slug, "licenses": [{"name": "MIT"}]}
    (pub_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    r = subprocess.run(
        ["kaggle", "datasets", "version", "-p", str(pub_dir), "-m", msg, "--dir-mode", "zip"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        r2 = subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(pub_dir), "--dir-mode", "zip"],
            capture_output=True,
            text=True,
        )
        print(f"[Kaggle Publish create rc={r2.returncode}] {r2.stdout.strip()} {r2.stderr.strip()}", flush=True)
    else:
        print(f"[Kaggle Publish version rc={r.returncode}] {r.stdout.strip()}", flush=True)


# ===========================================================================
# 7. Per-Fold Training Loop (Colab A100/H100 bf16, Dual Objective, Resume-Safe)
# ===========================================================================
def train_one_fold(
    fold: int,
    args: argparse.Namespace,
    pack: dict[str, Any],
    smi_csr: dict[str, np.ndarray],
    folds: np.ndarray,
    full_iso_idx: ExactFormulaIsomerIndex,
    np_bundle: dict[str, Any],
    zl_audit: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    drive_dir = Path(args.drive_out_dir) if args.drive_out_dir else None
    ckpt_path = out_dir / f"specgpt_storyteller_411k_fold{fold}_fp16.pt"
    resume_path = out_dir / f"resume_fold{fold}.pt"
    metrics_path = out_dir / f"specgpt_storyteller_411k_fold{fold}_metrics.json"

    if args.skip_existing and ckpt_path.is_file() and (not args.resume or not resume_path.is_file()):
        print(f"[Fold {fold}] Skipping existing finished checkpoint {ckpt_path.name}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {"fold": fold, "skipped": True}

    t_f = time.perf_counter()
    fold_seed = int(args.seed) + fold * 7919
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)

    # Strict zero-leak in-fold pools!
    clean_counts = pack["clean_counts"]
    mol_v13 = pack["mol_v13_key"]
    mol_raw = pack["mol_raw_ik14"]
    mol_np = pack["mol_np_flag"]
    mol_mass = pack["mol_exact_mass"]
    spec_keep = pack["spec_keep"]
    spec_to_mol = pack["spec_to_mol"]
    sp_mode = pack["sp_mode"]
    sp_inst = pack["sp_inst"]

    train_pool_mids = np.flatnonzero((folds >= 0) & (folds != fold)).astype(np.int32)
    train_spec_mask = ((folds >= 0) & (folds != fold))[spec_to_mol] & spec_keep
    train_spec_ids = np.flatnonzero(train_spec_mask).astype(np.int32)
    val_query_mids = np.flatnonzero((folds == fold) & (clean_counts > 0)).astype(np.int32)

    # Fail-closed per-fold zero-leak assertions!
    assert not np.any(folds[train_pool_mids] == fold), "FAIL-CLOSED: fold leak in train_pool_mids!"
    assert not np.any(folds[train_pool_mids] < 0), "FAIL-CLOSED: conflict leak in train_pool_mids!"
    assert len(set(mol_v13[train_pool_mids].tolist()) & set(mol_v13[val_query_mids].tolist())) == 0, (
        "FAIL-CLOSED: v13_key cross-fold leak!"
    )
    assert len(set(mol_raw[train_pool_mids].tolist()) & set(mol_raw[val_query_mids].tolist())) == 0, (
        "FAIL-CLOSED: raw_ik14 cross-fold leak!"
    )

    # Build strict IN-FOLD hard exact-formula / ±10 ppm isomer index for L_bayes!
    train_iso_idx = ExactFormulaIsomerIndex(
        train_pool_mids,
        mol_mass,
        pack["mol_formula_bytes"],
        pack["mol_formula_ptr"],
        mol_v13,
        mol_raw,
        ppm_window=args.ppm_window,
    )

    # Importance weights across ALL legal high-res Pos + Neg spectra (upweight NP, Neg, >=500 Da, ToF, multi-isomer)
    s_mols = spec_to_mol[train_spec_ids]
    s_w = np.ones(len(train_spec_ids), dtype=np.float64)
    # Inverse sqrt spectrum count per molecule prevents 50-spectrum molecules from dominating rare molecules!
    mol_sp_cnt = np.maximum(1, clean_counts[s_mols]).astype(np.float64)
    s_w /= np.sqrt(mol_sp_cnt)
    s_w[mol_np[s_mols] > 0] *= 1.6
    s_w[sp_mode[train_spec_ids] == MODE_NEG] *= 1.5
    s_w[mol_mass[s_mols] >= 500.0] *= 1.5
    s_w[(sp_inst[train_spec_ids] == 1) | (sp_inst[train_spec_ids] == 3)] *= 1.3
    s_probs_nll = s_w / s_w.sum()

    # For Bayes-Ratio phase, boost molecules that have >=2 exact same-formula isomers in-fold!
    fsize_arr = np.zeros(len(mol_mass), dtype=np.int32)
    for m in train_pool_mids.tolist():
        fsize_arr[m] = train_iso_idx.formula_bucket_size(m)
    s_w_bayes = s_w.copy()
    s_w_bayes[fsize_arr[s_mols] >= 2] *= 2.5
    s_w_bayes[fsize_arr[s_mols] >= 6] *= 1.3
    s_probs_bayes = s_w_bayes / s_w_bayes.sum()

    # Build deterministic held-out fold K=25 hard exact-formula eval panel
    val_panel = build_heldout_eval_panel(
        val_query_mids,
        full_iso_idx,
        pack,
        n_eval=int(args.val_mols),
        k_cands=int(args.val_k_cands),
        max_specs_eval=int(args.val_max_specs),
        seed=fold_seed + 4242,
    )

    # Model initialization (100% clean-room from scratch!)
    cfg = SpecGPTConfig(
        d_model=int(args.d_model),
        n_heads=int(args.n_heads),
        n_kv_heads=int(args.n_kv_heads),
        n_enc_layers=int(args.n_enc_layers),
        n_dec_layers=int(args.n_dec_layers),
        d_ff=int(args.d_ff),
        dropout=float(args.dropout),
        max_smi_len=int(args.max_smi_len),
        max_peaks=int(args.max_peaks),
        int_loss_weight=float(args.w_int),
    )
    model = SpecGPTStoryteller411k(cfg).to(device)
    pstats = model.count_params()
    assert pstats["fp16_mb"] <= 36.0, f"Model fp16 size {pstats['fp16_mb']} MB exceeds budget!"

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_amp else torch.float32)
    use_scaler = use_amp and (amp_dtype == torch.float16)

    # AdamW with clean decay / no-decay separation
    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in name or "bias" in name or "emb" in name or "log_tau" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    fused_ok = (
        device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    )
    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": float(args.weight_decay)},
            {"params": nodecay_p, "weight_decay": 0.0},
        ],
        lr=float(args.lr),
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=fused_ok,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    epochs = int(args.epochs)
    steps_per_epoch = int(args.steps_per_epoch)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(int(args.warmup_steps), max(1, total_steps // 10))
    lr_min_ratio = float(args.lr_min_ratio)

    def _lr_mult(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = min(1.0, float(st - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [_lr_mult, _lr_mult])

    use_ema = float(args.ema_decay) > 0.0
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()} if use_ema else None
    ema_fp_keys = [
        k for k, v in (ema_sd or {}).items()
        if v.is_floating_point() and not any(b in k for b in _FP32_EXACT_BUFFERS)
    ]
    ema_fp_tensors = [ema_sd[k] for k in ema_fp_keys] if ema_sd is not None else []

    start_epoch = 1
    global_step = 0
    best_mrr = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    # Optional resume from Drive or local resume checkpoint!
    if args.resume:
        cand_res = resume_path
        if (not cand_res.is_file()) and drive_dir is not None and (drive_dir / resume_path.name).is_file():
            shutil.copy2(drive_dir / resume_path.name, cand_res)
        if cand_res.is_file():
            ck = torch.load(cand_res, map_location="cpu", weights_only=False)
            assert int(ck["fold"]) == fold, f"Resume fold mismatch: {ck['fold']} vs {fold}"
            model.load_state_dict(ck["model"], strict=True)
            if ema_sd is not None and ck.get("ema_sd") is not None:
                for k in ema_sd:
                    ema_sd[k].copy_(ck["ema_sd"][k].to(device))
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            if use_scaler and ck.get("scaler") is not None:
                scaler.load_state_dict(ck["scaler"])
            start_epoch = int(ck["epoch"]) + 1
            global_step = int(ck["global_step"])
            best_mrr = float(ck["best_mrr"])
            best_epoch = int(ck["best_epoch"])
            history = list(ck.get("history") or [])
            print(
                f"[Fold {fold} RESUMED] from {cand_res.name}: next_epoch={start_epoch}/{epochs}, "
                f"global_step={global_step}, best_mrr={best_mrr:.4f} (@ep={best_epoch})",
                flush=True,
            )

    print(
        f"\n=== [SpecGPT-Storyteller-411k Fold {fold}] dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'} "
        f"amp={amp_dtype if use_amp else 'fp32'} ===\n"
        f"  Params: total={pstats['total']:,} ({pstats['fp16_mb']:.2f} MB fp16) | "
        f"enc={pstats['encoder']:,} dec={pstats['decoder']:,} heads={pstats['chain_rule_heads']:,} cond={pstats['conditioning']:,}\n"
        f"  Pools : train_mols={len(train_pool_mids):,} train_specs={len(train_spec_ids):,} | "
        f"val_panel={val_panel['n_mols']} x K={val_panel['k_cands']} (mean_sf={val_panel['mean_same_formula']:.2f}) | "
        f"epochs={epochs} x {steps_per_epoch} st/ep (bayes_start_ep={args.bayes_start_epoch}, w_bayes={args.w_bayes})",
        flush=True,
    )

    def _run_epoch_eval(ep_num: int, st_num: int) -> tuple[float, dict[str, Any]]:
        live_bak = None
        if ema_sd is not None and st_num > 0:
            live_bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd, strict=True)
        ev_hold = evaluate_heldout_panel(
            model, val_panel, pack, smi_csr, device, amp_dtype, pair_bs=int(args.eval_pair_bs)
        )
        ev_np250 = evaluate_np250_zero_leak(model, np_bundle, amp_dtype, pair_bs=int(args.eval_pair_bs))
        ev_1059 = evaluate_eval1059_optional(
            model,
            Path(args.eval1059_pkl) if args.eval1059_pkl else None,
            fold,
            amp_dtype,
            pair_bs=int(args.eval_pair_bs),
        )
        if live_bak is not None:
            model.load_state_dict(live_bak, strict=True)
            del live_bak
        model.train()
        ev = {
            "fold": fold,
            "epoch": ep_num,
            "step": st_num,
            "heldout": ev_hold,
            "np250": ev_np250,
            "eval1059": ev_1059,
        }
        sel_mrr = float(ev_hold["gpt_ll_dual"]["mrr25"])
        return sel_mrr, ev

    for ep in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        use_bayes_ep = (float(args.w_bayes) > 0.0) and (ep > int(args.bayes_start_epoch))
        mbs = int(args.bayes_micro_bs if use_bayes_ep else args.nll_micro_bs)
        gacc = int(args.bayes_grad_accum if use_bayes_ep else args.nll_grad_accum)
        n_hard_neg = int(args.n_hard_neg)
        k_grp = 1 + n_hard_neg

        # Smooth ramp for w_bayes on its first active epoch
        if use_bayes_ep:
            w_bayes_now = float(args.w_bayes) * (0.5 if ep == int(args.bayes_start_epoch) + 1 else 1.0)
        else:
            w_bayes_now = 0.0

        # Background producer threads for this epoch
        q_batches: queue.Queue = queue.Queue(maxsize=max(4, int(args.prep_workers) * 2))
        stop_ev = threading.Event()
        micro_needed = steps_per_epoch * gacc
        micro_cnt = [0]
        cnt_lock = threading.Lock()

        def _producer(wid: int) -> None:
            rng_w = np.random.default_rng(fold_seed + ep * 10007 + wid * 97)
            probs = s_probs_bayes if use_bayes_ep else s_probs_nll
            while not stop_ev.is_set():
                with cnt_lock:
                    if micro_cnt[0] >= micro_needed:
                        return
                    micro_cnt[0] += 1
                picks = rng_w.choice(len(train_spec_ids), size=mbs, replace=True, p=probs)
                sids = train_spec_ids[picks]
                if not use_bayes_ep:
                    mb = assemble_nll_microbatch(
                        sids,
                        pack,
                        smi_csr,
                        max_peaks=cfg.max_peaks,
                        max_smi_len=cfg.max_smi_len,
                        unk_ce_drop=float(args.unk_ce_drop),
                        augment=True,
                        rng=rng_w,
                    )
                    mb["mean_sf"] = 0.0
                else:
                    c_mat = np.empty((mbs, k_grp), dtype=np.int32)
                    m_mat = np.empty((mbs, k_grp), dtype=np.bool_)
                    sf_tot = 0
                    q_mids = spec_to_mol[sids]
                    for bi, mid in enumerate(q_mids.tolist()):
                        c_arr, cm_arr, n_sf = train_iso_idx.sample_hard_negatives(
                            mid, n_hard_neg, rng_w, exact_formula_only=bool(args.bayes_exact_formula_only)
                        )
                        c_mat[bi] = c_arr
                        m_mat[bi] = cm_arr
                        sf_tot += n_sf
                    mb = assemble_bayes_microbatch(
                        sids,
                        c_mat,
                        m_mat,
                        pack,
                        smi_csr,
                        max_peaks=cfg.max_peaks,
                        max_smi_len=cfg.max_smi_len,
                        unk_ce_drop=float(args.unk_ce_drop),
                        augment=True,
                        rng=rng_w,
                    )
                    mb["mean_sf"] = sf_tot / float(mbs)
                while not stop_ev.is_set():
                    try:
                        q_batches.put(mb, timeout=0.25)
                        break
                    except queue.Full:
                        continue

        workers = [
            threading.Thread(target=_producer, args=(wi,), daemon=True)
            for wi in range(max(1, int(args.prep_workers)))
        ]
        for th in workers:
            th.start()

        acc: dict[str, float] = defaultdict(float)
        n_log = 0
        skipped_nf = 0
        t_blk = time.perf_counter()

        try:
            model.train()
            for ep_st in range(1, steps_per_epoch + 1):
                opt.zero_grad(set_to_none=True)
                st_acc: dict[str, float] = defaultdict(float)

                for _ in range(gacc):
                    mb = q_batches.get()
                    u_smi = mb["uniq_smi_ids"].to(device, non_blocking=True)
                    u_val = mb["uniq_smi_valid"].to(device, non_blocking=True)
                    p_uid = mb["pair_u_idx"].to(device, non_blocking=True)

                    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
                    with ctx:
                        u_mem, u_pool = model.encode_smiles(u_smi, u_val)
                        p_mem = u_mem[p_uid]
                        p_pool = u_pool[p_uid]
                        p_sval = u_val[p_uid]

                        ll_all = model.score_log_likelihood_from_encoded(
                            p_mem,
                            p_pool,
                            p_sval,
                            mb["mode_id"].to(device, non_blocking=True),
                            mb["adduct_id"].to(device, non_blocking=True),
                            mb["ce_bucket"].to(device, non_blocking=True),
                            mb["ce_cont"].to(device, non_blocking=True),
                            mb["mol_exact_mass"].to(device, non_blocking=True),
                            mb["prec_mz"].to(device, non_blocking=True),
                            mb["in_mz_int"].to(device, non_blocking=True),
                            mb["in_mz_frac"].to(device, non_blocking=True),
                            mb["in_nl_int"].to(device, non_blocking=True),
                            mb["in_int_bin"].to(device, non_blocking=True),
                            mb["in_cont"].to(device, non_blocking=True),
                            mb["tgt_mz_int"].to(device, non_blocking=True),
                            mb["tgt_mz_frac"].to(device, non_blocking=True),
                            mb["tgt_int_bin"].to(device, non_blocking=True),
                            int_weight=cfg.int_loss_weight,
                        )
                        if mb["mode"] == "bayes":
                            k_g = int(mb["k_group"])
                            # Positive slot is every k_g-th entry (slot 0 of every group)!
                            ll_pos = {key: val[0::k_g] for key, val in ll_all.items()}
                            loss, stats = compute_specgpt_losses(
                                ll_pos,
                                ll_group=ll_all,
                                cand_mask=mb["cand_mask"].to(device, non_blocking=True),
                                bayes_log_tau=model.bayes_log_tau,
                                w_bayes=w_bayes_now,
                                w_int=cfg.int_loss_weight,
                            )
                        else:
                            loss, stats = compute_specgpt_losses(
                                ll_all,
                                w_bayes=0.0,
                                w_int=cfg.int_loss_weight,
                            )

                    scaled_loss = loss / float(gacc)
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    for sk, sv in stats.items():
                        st_acc[sk] += sv / float(gacc)
                    st_acc["sf"] += float(mb["mean_sf"]) / float(gacc)

                if use_scaler:
                    scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                if torch.isfinite(gn):
                    if use_scaler:
                        scaler.step(opt)
                        scaler.update()
                    else:
                        opt.step()
                    if ema_sd is not None:
                        eff_d = min(float(args.ema_decay), float(global_step + 2) / float(global_step + 12))
                        with torch.no_grad():
                            live_sd = model.state_dict()
                            live_fp = [live_sd[k].detach() for k in ema_fp_keys]
                            torch._foreach_mul_(ema_fp_tensors, eff_d)
                            torch._foreach_add_(ema_fp_tensors, live_fp, alpha=1.0 - eff_d)
                else:
                    skipped_nf += 1
                    if use_scaler:
                        scaler.update()

                sched.step()
                global_step += 1

                for sk, sv in st_acc.items():
                    acc[sk] += sv
                n_log += 1

                if ep_st == 1 or (ep_st % int(args.log_every) == 0) or (ep_st == steps_per_epoch):
                    dt = time.perf_counter() - t_blk
                    sps = n_log / max(dt, 1e-4)
                    lr_now = sched.get_last_lr()[0]
                    vram = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                    phase = f"NLL+BAYES(w={w_bayes_now:.2f},K={k_grp})" if use_bayes_ep else f"NLL(bs={mbs*gacc})"
                    print(
                        f"[F{fold} ep {ep}/{epochs} st {ep_st:4d}/{steps_per_epoch}] {phase} lr={lr_now:.2e} | "
                        f"loss={acc['loss']/n_log:.4f} (nll={acc['l_nll']/n_log:.3f}: "
                        f"int={acc['nll_mz_int']/n_log:.3f} frac={acc['nll_mz_frac']/n_log:.3f} ib={acc['nll_int']/n_log:.3f}"
                        + (
                            f" | bayes={acc['l_bayes']/n_log:.3f} acc1={acc['bayes_acc1']/n_log:.3f} "
                            f"tau={acc['bayes_tau']/n_log:.3f} sf={acc['sf']/n_log:.1f}/{n_hard_neg}"
                            if use_bayes_ep
                            else ""
                        )
                        + f") | skip={skipped_nf} vram={vram:.1f}GB ({sps:.2f} st/s)",
                        flush=True,
                    )
                    acc.clear()
                    n_log = 0
                    t_blk = time.perf_counter()
        finally:
            stop_ev.set()
            while not q_batches.empty():
                try:
                    q_batches.get_nowait()
                except queue.Empty:
                    break
            for th in workers:
                th.join(timeout=3.0)

        # Mandatory every-epoch MRR@25 evaluation + resume-safe checkpointing!
        sel_mrr, ev = _run_epoch_eval(ep, global_step)
        ev["epoch_train_sec"] = round(time.perf_counter() - ep_t0, 1)
        history.append(ev)
        h_ev = ev["heldout"]

        mark = ""
        if sel_mrr > best_mrr or (ep == epochs and not ckpt_path.is_file()):
            if sel_mrr > best_mrr:
                best_mrr = sel_mrr
                best_epoch = ep
                mark = " *BEST*"
            save_specgpt_fp16_ckpt(
                model,
                ckpt_path,
                fold=fold,
                epoch=ep,
                step=global_step,
                metrics=ev,
                state_dict_override=ema_sd,
                extra={
                    "zero_leak_audit": zl_audit,
                    "params": pstats,
                    "train_mols_in_fold": int(len(train_pool_mids)),
                    "train_specs_in_fold": int(len(train_spec_ids)),
                },
            )
            _sync_to_drive(ckpt_path, drive_dir)

        # Save atomic resume checkpoint after every epoch!
        save_resume_checkpoint(
            resume_path,
            fold=fold,
            epoch=ep,
            global_step=global_step,
            best_mrr=best_mrr,
            best_epoch=best_epoch,
            model=model,
            ema_sd=ema_sd,
            opt=opt,
            sched=sched,
            scaler=scaler,
            history=history,
        )
        _sync_to_drive(resume_path, drive_dir)

        msg = (
            f"  [EVAL F{fold} ep {ep}/{epochs}] ({h_ev['eval_sec']}s) "
            f"NLL={h_ev['val_nll_total']:.3f} (mi={h_ev['val_nll_mz_int']:.3f} fr={h_ev['val_nll_mz_frac']:.3f} ib={h_ev['val_nll_int']:.3f}) | "
            f"HOLD_K{h_ev['k_cands']}[dual_MRR25={h_ev['gpt_ll_dual']['mrr25']:.4f} T1={h_ev['gpt_ll_dual']['top1']:.4f} "
            f"| tot={h_ev['gpt_ll_total']['mrr25']:.4f} mz={h_ev['gpt_ll_mz']['mrr25']:.4f} "
            f"frac={h_ev['gpt_ll_frac']['mrr25']:.4f} unk={h_ev['gpt_ll_unk_ce']['mrr25']:.4f}]{mark}"
        )
        if not ev["np250"].get("skipped"):
            n2 = ev["np250"]
            msg += f" | NP250[dual_MRR25={n2['gpt_ll_dual']['mrr25']:.4f} T1={n2['gpt_ll_dual']['top1']:.4f}]"
        if not ev["eval1059"].get("skipped") and ev["eval1059"].get("panels"):
            p_str = " ".join(
                f"{pk}={pv['dual_mrr25']:.4f}" for pk, pv in ev["eval1059"]["panels"].items()
            )
            msg += f" | eval1059[{p_str}]"
        print(msg, flush=True)

    # Clean up large optimizer resume checkpoint once all epochs succeed (unless --keep-resume)
    if (not args.keep_resume) and resume_path.is_file() and ckpt_path.is_file():
        resume_path.unlink(missing_ok=True)

    fold_summary = {
        "arch": "SpecGPTStoryteller411k",
        "stream": "Stream5-SpecGPT-Storyteller",
        "license": "MIT",
        "fold": fold,
        "best_epoch": best_epoch,
        "best_dual_mrr25": round(best_mrr, 5),
        "ckpt_path": str(ckpt_path),
        "ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 2) if ckpt_path.is_file() else 0.0,
        "elapsed_sec": round(time.perf_counter() - t_f, 1),
        "params": pstats,
        "config": cfg.to_dict(),
        "zero_leak_audit": zl_audit,
        "history": history,
    }
    metrics_path.write_text(json.dumps(fold_summary, indent=2), encoding="utf-8")
    _sync_to_drive(metrics_path, drive_dir)
    print(
        f"[Fold {fold} DONE] best_dual_MRR25={best_mrr:.4f} @ep={best_epoch} | "
        f"ckpt={fold_summary['ckpt_mb']:.2f} MB | {fold_summary['elapsed_sec']/60.0:.1f}m",
        flush=True,
    )

    if args.publish_kaggle and args.kaggle_slug:
        publish_to_kaggle(
            out_dir,
            args.kaggle_slug,
            "CASMI26 v2 SpecGPT Storyteller 411k 5-Fold",
            f"Add SpecGPT-Storyteller-411k fold {fold} (MRR25={best_mrr:.4f})",
        )
    return fold_summary


# ===========================================================================
# 8. Self-Contained Real-RDKit End-to-End Dry-Run + Resume Smoke Test
# ===========================================================================
def run_dry_run_smoke(device: torch.device) -> None:
    """E2E test: zero-leak guard, SMILES cache, NLL epoch, Bayes-Ratio epoch, resume, fp16 reload & multi-view infer!"""
    print("[Dry-Run Smoke] Building synthetic exact-formula flavonoid/steroid mini-pack...", flush=True)
    flavonoids = [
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
    steroids = [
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
    smis = flavonoids + steroids
    forms = ["C15H10O7"] * len(flavonoids) + ["C19H28O2"] * len(steroids)
    masses = np.array([302.04265] * len(flavonoids) + [288.20893] * len(steroids), dtype=np.float64)
    n_mols = len(smis)
    rng = np.random.default_rng(123)

    with tempfile.TemporaryDirectory(prefix="specgpt_smoke_") as td:
        tmp = Path(td)
        pack_dir = tmp / "denovo_v4_pack"
        data_root = tmp / "data"
        out_dir = tmp / "out"
        pack_dir.mkdir(parents=True)
        (data_root / "casmi26-v2-clean-holdout-v2").mkdir(parents=True)

        # Write 750 forbidden CleanHoldout v2 keys (0 overlap)
        with (data_root / "casmi26-v2-clean-holdout-v2/truth_all.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["v13_key", "smiles"])
            for i in range(750):
                w.writerow([f"ZZZZZZ{i:08d}", ""])

        v13_arr = np.array([f"SMKKEY{i:08d}".encode("ascii") for i in range(n_mols)], dtype="S14")
        raw_arr = np.array([f"RAWKEY{i:08d}".encode("ascii") for i in range(n_mols)], dtype="S14")
        folds = np.array([0 if i in (0, 1, 10, 11) else 1 for i in range(n_mols)], dtype=np.int8)

        f_b, f_p = bytearray(), [0]
        s_b, s_p = bytearray(), [0]
        for fs, ss in zip(forms, smis):
            f_b.extend(fs.encode("utf-8"))
            f_p.append(len(f_b))
            s_b.extend(ss.encode("utf-8"))
            s_p.append(len(s_b))

        n_specs = n_mols * 2
        mol_spec_ptr = np.arange(0, n_specs + 1, 2, dtype=np.int64)
        spec_prec = np.repeat(masses.astype(np.float32) + 1.0073, 2)
        spec_mode = np.tile(np.array([1, 0], dtype=np.uint8), n_mols)
        spec_add = np.tile(np.array([0, 10], dtype=np.uint8), n_mols)
        spec_inst = np.ones(n_specs, dtype=np.uint8)
        spec_ce = np.tile(np.array([25.0, 45.0], dtype=np.float32), n_mols)
        spec_ramp = np.zeros(n_specs, dtype=np.uint8)

        pk_ptr = [0]
        pk_mz, pk_it = [], []
        for s in range(n_specs):
            mzs = np.sort(rng.uniform(60.0, float(spec_prec[s]) - 5.0, size=18))
            its = rng.uniform(0.02, 1.0, size=18)
            pk_mz.append(np.round(mzs * 1e4).astype(np.uint32))
            pk_it.append(np.round(its * 65535.0).astype(np.uint16))
            pk_ptr.append(pk_ptr[-1] + 18)

        np.save(pack_dir / "mol_v13_key.npy", v13_arr)
        np.save(pack_dir / "mol_raw_ik14.npy", raw_arr)
        np.save(pack_dir / "mol_fpnet_v9_folds.npy", folds)
        np.save(pack_dir / "mol_np_flag.npy", np.ones(n_mols, dtype=np.uint8))
        np.save(pack_dir / "mol_exact_mass.npy", masses)
        np.save(pack_dir / "mol_formula_bytes.npy", np.frombuffer(bytes(f_b), dtype=np.uint8))
        np.save(pack_dir / "mol_formula_ptr.npy", np.array(f_p, dtype=np.int64))
        np.save(pack_dir / "mol_smiles_bytes.npy", np.frombuffer(bytes(s_b), dtype=np.uint8))
        np.save(pack_dir / "mol_smiles_ptr.npy", np.array(s_p, dtype=np.int64))
        np.save(pack_dir / "mol_spec_indptr.npy", mol_spec_ptr)
        np.save(pack_dir / "spec_prec_mz.npy", spec_prec)
        np.save(pack_dir / "spec_mode.npy", spec_mode)
        np.save(pack_dir / "spec_adduct_id.npy", spec_add)
        np.save(pack_dir / "spec_inst_id.npy", spec_inst)
        np.save(pack_dir / "spec_ce_ev.npy", spec_ce)
        np.save(pack_dir / "spec_is_ramp.npy", spec_ramp)
        np.save(pack_dir / "spec_peak_indptr.npy", np.array(pk_ptr, dtype=np.int64))
        np.save(pack_dir / "peak_mz_q.npy", np.concatenate(pk_mz))
        np.save(pack_dir / "peak_it_q.npy", np.concatenate(pk_it))

        # Run 2 epochs (Epoch 1 = NLL only, Epoch 2 = Joint NLL + Bayes-Ratio) with --keep-resume!
        base_argv = [
            "--pack-dir", str(pack_dir),
            "--data-root", str(data_root),
            "--out-dir", str(out_dir),
            "--folds", "0",
            "--epochs", "2",
            "--bayes-start-epoch", "1",
            "--steps-per-epoch", "2",
            "--nll-micro-bs", "4",
            "--nll-grad-accum", "1",
            "--bayes-micro-bs", "2",
            "--bayes-grad-accum", "1",
            "--n-hard-neg", "3",
            "--val-mols", "4",
            "--val-k-cands", "8",
            "--log-every", "1",
            "--prep-workers", "1",
            "--cache-workers", "1",
            "--keep-resume",
        ]
        args1 = build_argparser().parse_args(base_argv)
        run_training(args1, device=device)
        assert (out_dir / "resume_fold0.pt").is_file(), "Resume checkpoint missing!"

        # Test seamless resume into Epoch 3!
        args2 = build_argparser().parse_args(base_argv + ["--epochs", "3", "--resume"])
        run_training(args2, device=device)

        ckpt = out_dir / "specgpt_storyteller_411k_fold0_fp16.pt"
        assert ckpt.is_file(), "Best fp16 checkpoint missing!"
        sz_mb = ckpt.stat().st_size / 1e6
        assert sz_mb <= 32.0, f"fp16 checkpoint too large: {sz_mb:.2f} MB > 32 MB!"

        # Reload fp16 checkpoint & run multi-view inference + group-normalized Stage-5 features
        models = load_specgpt_models([ckpt], device=device, use_fp16=(device.type == "cuda"))
        raw_sc = score_specgpt_batch(
            models,
            [[{"mz": np.linspace(80, 290, 20), "it": np.linspace(0.1, 1.0, 20), "prec": 303.05, "mode": 1, "adduct": "[M+H]+", "ce_ev": 35.0}]],
            [flavonoids[:5]],
            max_cands=5,
        )
        feats = build_specgpt_group_features(raw_sc, [["C15H10O7"] * 5])
        assert all(np.all(np.isfinite(v)) for v in feats.values()), "Non-finite inference features!"
        print(
            f"[Dry-Run Smoke PASS] SpecGPT-Storyteller-411k E2E + Resume + FP16 Infer OK "
            f"(ckpt={sz_mb:.2f} MB, {len(feats)} Stage-5 feature cols)",
            flush=True,
        )


# ===========================================================================
# 9. Main Training Orchestrator & CLI
# ===========================================================================
def run_training(args: argparse.Namespace, device: torch.device | None = None) -> None:
    t_global = time.perf_counter()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    pack_dir = Path(args.pack_dir)
    data_root = Path(args.data_root)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # 1. Fail-closed zero-leak audit + strict `mol_fpnet_v9_folds.npy`
    zl_audit = verify_pack_zero_leak(pack_dir, data_root)
    folds, fold_audit = ensure_strict_v9_folds(pack_dir, data_root)
    print(f"[Zero-Leak PASS] {json.dumps(zl_audit)}", flush=True)
    print(f"[Strict v9 Folds PASS] {json.dumps(fold_audit)}", flush=True)

    # 2. Pre-tokenized canonical stereofree SMILES CSR cache
    smi_csr = ensure_smiles_token_csr_cache(
        pack_dir, max_smi_len=int(args.max_smi_len), workers=int(args.cache_workers)
    )

    # 3. Load denovo_v4_pack arrays (memory-mapped peaks -> tiny RAM footprint!)
    mol_exact_mass = np.load(pack_dir / "mol_exact_mass.npy").astype(np.float64)
    mol_np_flag = np.load(pack_dir / "mol_np_flag.npy").astype(np.uint8)
    mol_v13_key = np.load(pack_dir / "mol_v13_key.npy")
    mol_raw_ik14 = np.load(pack_dir / "mol_raw_ik14.npy")
    mol_formula_bytes = np.load(pack_dir / "mol_formula_bytes.npy")
    mol_formula_ptr = np.load(pack_dir / "mol_formula_ptr.npy").astype(np.int64)
    mol_spec_ptr = np.load(pack_dir / "mol_spec_indptr.npy").astype(np.int64)

    sp_prec = np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r")
    sp_mode = np.load(pack_dir / "spec_mode.npy")
    sp_add = np.load(pack_dir / "spec_adduct_id.npy")
    sp_inst = np.load(pack_dir / "spec_inst_id.npy")
    sp_ce = np.load(pack_dir / "spec_ce_ev.npy", mmap_mode="r")
    sp_ramp = np.load(pack_dir / "spec_is_ramp.npy", mmap_mode="r")
    sp_pk_ptr = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
    pk_mz_q = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
    pk_it_q = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")

    n_specs = len(sp_prec)
    if args.keep_lowres:
        spec_keep = np.ones(n_specs, dtype=np.bool_)
    else:
        spec_keep = (sp_inst != 5) & (sp_inst != 6)
    clean_mol_ptr, clean_mol_ids, clean_counts, spec_to_mol = _build_filtered_spec_csr(spec_keep, mol_spec_ptr)
    print(
        f"[Pack Loaded] mols={len(mol_exact_mass):,} | high_res_specs={int(spec_keep.sum()):,}/{n_specs:,} "
        f"({100.0 * spec_keep.mean():.1f}%) | mols_with_spec={int((clean_counts > 0).sum()):,}",
        flush=True,
    )

    pack = {
        "mol_exact_mass": mol_exact_mass,
        "mol_np_flag": mol_np_flag,
        "mol_v13_key": mol_v13_key,
        "mol_raw_ik14": mol_raw_ik14,
        "mol_formula_bytes": mol_formula_bytes,
        "mol_formula_ptr": mol_formula_ptr,
        "clean_mol_ptr": clean_mol_ptr,
        "clean_mol_ids": clean_mol_ids,
        "clean_counts": clean_counts,
        "spec_keep": spec_keep,
        "spec_to_mol": spec_to_mol,
        "sp_prec": sp_prec,
        "sp_mode": sp_mode,
        "sp_add": sp_add,
        "sp_inst": sp_inst,
        "sp_ce": sp_ce,
        "sp_ramp": sp_ramp,
        "sp_pk_ptr": sp_pk_ptr,
        "pk_mz_q": pk_mz_q,
        "pk_it_q": pk_it_q,
    }

    all_legal_mids = np.flatnonzero(folds >= 0).astype(np.int32)
    full_iso_idx = ExactFormulaIsomerIndex(
        all_legal_mids,
        mol_exact_mass,
        mol_formula_bytes,
        mol_formula_ptr,
        mol_v13_key,
        mol_raw_ik14,
        ppm_window=float(args.ppm_window),
    )

    # Preload optional zero-leak `val_np250_dev.npz` panel
    np_bundle: dict[str, Any] = {"available": False}
    if (pack_dir / "val_np250_dev.npz").is_file():
        pack_smiles = _decode_csr_strings(np.load(pack_dir / "mol_smiles_bytes.npy"), np.load(pack_dir / "mol_smiles_ptr.npy"))
        np_bundle = preload_np250_zero_leak_bundle(pack_dir, full_iso_idx, pack_smiles, k_cands=int(args.val_k_cands))
        del pack_smiles
        print(f"[Zero-Leak NP250 Ready] n_mols={np_bundle['n_mols']} x K={np_bundle['k_cands']}", flush=True)

    fold_list = [int(x.strip()) for x in str(args.folds).split(",") if x.strip()]
    summary_rows = []
    for fold in fold_list:
        row = train_one_fold(fold, args, pack, smi_csr, folds, full_iso_idx, np_bundle, zl_audit, dev)
        summary_rows.append({k: v for k, v in row.items() if k != "history"})
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    sum_out = {
        "arch": "SpecGPTStoryteller411k",
        "stream": "Stream5-SpecGPT-Storyteller",
        "license": "MIT",
        "zero_leak_audit": zl_audit,
        "total_wall_s": round(time.perf_counter() - t_global, 1),
        "folds": summary_rows,
    }
    sum_p = Path(args.out_dir) / f"specgpt_storyteller_411k_summary_{'_'.join(map(str, fold_list))}.json"
    sum_p.write_text(json.dumps(sum_out, indent=2), encoding="utf-8")
    if args.drive_out_dir:
        _sync_to_drive(sum_p, Path(args.drive_out_dir))
    print(f"\n=== [SpecGPT-Storyteller-411k] ALL DONE in {sum_out['total_wall_s']/60.0:.1f}m -> {sum_p} ===", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack-dir", type=str, default="/content$CASMI_DATA_DIR/denovo_v4_pack")
    p.add_argument("--data-root", type=str, default="/content/data")
    p.add_argument("--out-dir", type=str, default="/content/runs/specgpt_storyteller_411k")
    p.add_argument("--drive-out-dir", type=str, default="", help="Optional Google Drive sync dir")
    p.add_argument("--eval1059-pkl", type=str, default="", help="Optional pre-bundled eval_1059 pkl for OOF MRR@25")
    p.add_argument("--folds", type=str, default="0,1,2,3,4")
    # Architecture (~15.2M params -> ~30.3 MB fp16, strictly <= 32 MB/fold)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-kv-heads", type=int, default=2)
    p.add_argument("--n-enc-layers", type=int, default=4)
    p.add_argument("--n-dec-layers", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=576)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--max-smi-len", type=int, default=128)
    p.add_argument("--max-peaks", type=int, default=48)
    # Dual Objective Schedule (NLL epochs 1..2 -> Joint NLL + Exact-Formula Bayes-Ratio epochs 3..8)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--steps-per-epoch", type=int, default=2500)
    p.add_argument("--bayes-start-epoch", type=int, default=2, help="Enable L_bayes strictly after this epoch (0=from epoch 1)")
    p.add_argument("--w-int", type=float, default=0.50)
    p.add_argument("--w-bayes", type=float, default=0.50)
    p.add_argument("--n-hard-neg", type=int, default=7, help="Hard exact-formula negative isomers per group in Bayes phase (K=1+M)")
    p.add_argument("--bayes-exact-formula-only", action="store_true")
    p.add_argument("--ppm-window", type=float, default=10.0)
    p.add_argument("--unk-ce-drop", type=float, default=0.25)
    p.add_argument("--keep-lowres", action="store_true")
    # Batching & Optimization (A100/H100 bf16 optimal)
    p.add_argument("--nll-micro-bs", type=int, default=128)
    p.add_argument("--nll-grad-accum", type=int, default=2)
    p.add_argument("--bayes-micro-bs", type=int, default=32)
    p.add_argument("--bayes-grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--lr-min-ratio", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=800)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    # Evaluation & System
    p.add_argument("--val-mols", type=int, default=512)
    p.add_argument("--val-k-cands", type=int, default=25)
    p.add_argument("--val-max-specs", type=int, default=4)
    p.add_argument("--eval-pair-bs", type=int, default=256)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--prep-workers", type=int, default=6)
    p.add_argument("--cache-workers", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Resume from resume_fold{f}.pt if present")
    p.add_argument("--keep-resume", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--publish-kaggle", action="store_true")
    p.add_argument("--kaggle-slug", type=str, default="keithtyser/casmi26-v2-specgpt-storyteller-411k")
    p.add_argument("--seed", type=int, default=20261129)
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
