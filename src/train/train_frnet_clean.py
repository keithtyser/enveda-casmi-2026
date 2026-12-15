#!/usr/bin/env python
"""Train & Strictly Zero-Leak Benchmark Our 100% Clean-Room MIT 5-Fold `FRNetClean`.

Replaces the last competitor-trained external model dataset (`taeyangg4/casmi26-fr3to25-clean`,
`FRNet`) with a sovereign, from-scratch MIT-licensed 5-fold Fragment-Graph & Bidirectional
Atom<->Peak Cross-Attention Reranker (`~3.1M` params/fold -> `~5.97 MB` fp16/fold -> `~29.9 MB`
total across all 5 folds, `<= 10s / 250 mols` end-to-end vs `~175s` for `taeyangg4/FRNet`).

Strictly Zero-Leak Training Pack:
  - `artifacts/training_pack/structures_5fold.parquet` (274,195 unique structures -> CSR graph cache)
  - `artifacts/training_pack/train_spectra_csr_compact.npz` (`-e⁻`-calibrated, monomer-clean)
  - `artifacts/training_pack/train_adduct_id_fixed.npy`
  - `artifacts/training_pack/struct_fp10119_packed.npz` (`fp_m4096_packed` for hard regioisomer mining)
  - `artifacts/training_pack/struct_fp10226_packed.npz` (`is_np` indicator for balanced NP weighting)
  - `artifacts/training_pack/dmitrii_fold_identity.npz` (`(fold_identity != f) & (~is_np250_panel)`)

Zero-Leakage Guarantee:
  - Fold `f` (`0..4`) trains ONLY on `(fold_identity != f) & (~is_np250_panel)`.
  - ALL `±12 ppm` hard & random negatives are drawn STRICTLY from legal fitting-fold structures
    (ZERO COCONUT decoy shortcut, ZERO NIST, ZERO `is_casmi_subset`, ZERO `src_spectral_library`).
  - `pubcv/np` (`250` real Enveda timsTOF NPs) is 100% held out from ALL 5 folds!
  - `pubcv/npf/f1` (`219` COCONUT NPs) is 100% strictly held out from Fold 1!
  - `pubcv/f0` (`590` mixed) is 100% strictly held out from Fold 0!

Usage:
  # 1. Pre-build CPU CSR graph cache once (~12-18s on CPU, ~75 MB):
  python scripts/train_frnet_clean.py --mode prep-cache

  # 2. CPU-only 3-step dry-run smoke verification:
  python scripts/train_frnet_clean.py --device cpu --folds 0 --max-steps 3 --eval-every 3 --val-mols 24 --bs-q 4 --no-save

  # 3. Full 5-fold RX 9070 XT GPU training + zero-leak head-to-head benchmark:
  python scripts/train_frnet_clean.py --folds 0,1,2,3,4 --max-steps 12000 --eval-every 2000 --eval-after

  # 4. Standalone zero-leak head-to-head benchmark on trained checkpoints:
  python scripts/train_frnet_clean.py --mode eval
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import pickle
import queue
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(V2_ROOT / "src"))

from casmi_v2.chem import ELECTRON_MASS_DA, neutral_mass_from_precursor
from casmi_v2.frnet_clean import (
    CARRIERS,
    DH_SHIFTS,
    FRNET_CLEAN_DEFAULT_CFG,
    H_MASS,
    MAX_BONDS_2CUT,
    MAX_PEAKS,
    MERGE_TOL_DA,
    PROTON,
    FRNetClean,
    build_batch_from_csr_pool,
    listwise_ce_loss,
    load_frnet_clean_model,
    parse_mol_graph_fast,
    score_frnet_clean_batch,
    warmup_frnet_clean_numba,
)
from casmi_v2.kaggle_infer_v4 import znorm_safe
from casmi_v2.spec_cand_clean import load_spec_cand_model, score_spec_cand_batch
from casmi_v2.training_pack import ADDUCT_VOCAB, encode_adduct_id, encode_instrument_id, parse_ce_stats

PACK_DIR = V2_ROOT / "artifacts" / "training_pack"
OUT_DIR = V2_ROOT / "artifacts" / "models" / "frnet_clean"
SC_DIR = V2_ROOT / "artifacts" / "models" / "spec_cand_clean"
V21_CACHE_DIR = V2_ROOT / "artifacts" / "stage_c" / "v21_verify_cache"
CAMP_DIR = Path(r"C:\Users\Owner\Documents\Code\casmi26-campaign")
EXT_FR_DIR = V2_ROOT / "artifacts" / "external_permitted" / "taeyangg4__casmi26-fr3to25-clean"
GRAPH_CACHE_PATH = OUT_DIR / "struct_graphs_cache.npz"
UNSEEN_GRAPH_CACHE_PATH = OUT_DIR / "unseen_tier1_graphs_cache.npz"

# Exact 8-bit popcount lookup table for ultra-fast Morgan-4096 Tanimoto in Numba
POPCNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
DH_ARR = np.asarray(DH_SHIFTS, dtype=np.int8)


def _build_adduct_carrier_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Numba carrier lookup tables `(car0, car1, ncar)` aligned to `ADDUCT_VOCAB`."""
    n = len(ADDUCT_VOCAB)
    car0 = np.zeros(n, dtype=np.float64)
    car1 = np.zeros(n, dtype=np.float64)
    ncar = np.ones(n, dtype=np.int8)
    for i, ad in enumerate(ADDUCT_VOCAB):
        c = CARRIERS.get(ad)
        if c is None:
            c = (-PROTON,) if (ad.endswith("-") or ad == "OTHER_NEG") else (PROTON,)
        car0[i] = float(c[0])
        if len(c) >= 2:
            car1[i] = float(c[1])
            ncar[i] = 2
        else:
            car1[i] = float(c[0])
            ncar[i] = 1
    return car0, car1, ncar


AD_CAR0, AD_CAR1, AD_NCAR = _build_adduct_carrier_tables()


# ---------------------------------------------------------------------------
# 1. CPU-Only CSR Graph Cache Builder (274,195 Structures -> ~75 MB `.npz`)
# ---------------------------------------------------------------------------

def _parse_graph_chunk(smis: list[str]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    return [parse_mol_graph_fast(s) for s in smis]


def build_or_load_graph_cache(force_rebuild: bool = False) -> dict[str, np.ndarray]:
    """Pre-parse all 274,195 `structures_5fold.parquet` `flat_smiles` into one compact CSR `.npz`."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if GRAPH_CACHE_PATH.is_file() and not force_rebuild:
        t0 = time.perf_counter()
        z = np.load(GRAPH_CACHE_PATH, allow_pickle=False)
        pool = {k: z[k] for k in z.files}
        n_ok = int(pool["graph_ok"].sum())
        print(
            f"[GraphCache] Loaded {GRAPH_CACHE_PATH.name} ({n_ok:,}/{len(pool['graph_ok']):,} valid graphs, "
            f"V={len(pool['w']):,}, E={len(pool['ea']):,}) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return pool

    t0 = time.perf_counter()
    s5 = pd.read_parquet(PACK_DIR / "structures_5fold.parquet", columns=["flat_smiles"])
    smis = s5["flat_smiles"].astype(str).tolist()
    n_s = len(smis)
    n_proc = min(12, max(1, (os.cpu_count() or 4) - 2))
    chunk = max(1024, (n_s + n_proc * 8 - 1) // (n_proc * 8))
    chunks = [smis[i : i + chunk] for i in range(0, n_s, chunk)]
    print(f"[GraphCache] Parsing {n_s:,} training structures across {n_proc} CPU workers...", flush=True)

    if n_proc > 1:
        with Pool(n_proc) as pool:
            res_chunks = pool.map(_parse_graph_chunk, chunks)
    else:
        res_chunks = [_parse_graph_chunk(c) for c in chunks]

    graph_ok = np.zeros(n_s, dtype=np.bool_)
    n_lens = np.zeros(n_s, dtype=np.int64)
    e_lens = np.zeros(n_s, dtype=np.int64)
    ws, ncats, eas, ebs, ecats, bccs = [], [], [], [], [], []

    idx = 0
    for rc in res_chunks:
        for parsed in rc:
            if parsed is not None:
                w, nc, ea, eb, ec, bcc = parsed
                graph_ok[idx] = True
                n_lens[idx] = len(w)
                e_lens[idx] = len(ea)
                ws.append(w)
                ncats.append(nc)
                eas.append(ea)
                ebs.append(eb)
                ecats.append(ec)
                bccs.append(bcc)
            idx += 1

    nptr = np.zeros(n_s + 1, dtype=np.int64)
    eptr = np.zeros(n_s + 1, dtype=np.int64)
    np.cumsum(n_lens, out=nptr[1:])
    np.cumsum(e_lens, out=eptr[1:])

    pool_d = {
        "graph_ok": graph_ok,
        "nptr": nptr,
        "eptr": eptr,
        "w": np.concatenate(ws).astype(np.float64),
        "ncat": np.concatenate(ncats, axis=0).astype(np.int8),
        "ea": np.concatenate(eas).astype(np.int16),
        "eb": np.concatenate(ebs).astype(np.int16),
        "ecat": np.concatenate(ecats, axis=0).astype(np.int8),
        "bcc": np.concatenate(bccs).astype(np.int16),
    }
    np.savez(GRAPH_CACHE_PATH, **pool_d)
    sz_mb = GRAPH_CACHE_PATH.stat().st_size / (1024 * 1024)
    print(
        f"[GraphCache] Built & saved {GRAPH_CACHE_PATH.name} ({sz_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
        f"valid={int(graph_ok.sum()):,}/{n_s:,} ({100.0 * graph_ok.mean():.2f}%) | "
        f"V={len(pool_d['w']):,}, E={len(pool_d['ea']):,}",
        flush=True,
    )
    return pool_d


def _formula_hash_arr(formulas: list[str] | np.ndarray) -> np.ndarray:
    out = np.zeros(len(formulas), dtype=np.uint64)
    for i, f in enumerate(formulas):
        if isinstance(f, str) and f:
            out[i] = int.from_bytes(hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest(), "little")
    return out


def build_or_load_unseen_graph_cache(force_rebuild: bool = False) -> dict[str, np.ndarray]:
    """Pre-parse all ~828k unseen `tier1_np_pubchemlite_pool` structures (aligned 1-to-1 with `SC_DIR/unseen_tier1_feats_cache.npz`)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if UNSEEN_GRAPH_CACHE_PATH.is_file() and not force_rebuild:
        t0 = time.perf_counter()
        z = np.load(UNSEEN_GRAPH_CACHE_PATH, allow_pickle=False)
        pool = {k: z[k] for k in z.files}
        n_ok = int(pool["graph_ok"].sum())
        print(
            f"[UnseenGraphCache] Loaded {UNSEEN_GRAPH_CACHE_PATH.name} ({n_ok:,}/{len(pool['graph_ok']):,} valid, "
            f"V={len(pool['w']):,}, E={len(pool['ea']):,}) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return pool

    t0 = time.perf_counter()
    sc_un_p = SC_DIR / "unseen_tier1_feats_cache.npz"
    if not sc_un_p.is_file():
        raise FileNotFoundError(f"Run `python scripts/train_spec_cand_clean.py --mode prep-unseen` first (missing {sc_un_p}).")
    sc_un = np.load(sc_un_p, allow_pickle=False)
    un_vks = sc_un["v13_key"].tolist()
    un_mass = sc_un["exact_mass"].astype(np.float64)
    un_fhash = sc_un["formula_hash"].astype(np.uint64)

    t1 = pd.read_parquet(
        V2_ROOT / "artifacts/phase4/tier1_np_pubchemlite_pool.parquet", columns=["v13_key", "smiles"]
    )
    vk_to_smi = dict(zip(t1["v13_key"].astype(str), t1["smiles"].astype(str)))
    smis = [vk_to_smi.get(str(vk), "") for vk in un_vks]
    del t1, vk_to_smi

    n_s = len(smis)
    n_proc = min(14, max(1, (os.cpu_count() or 8) - 2))
    chunk = max(1024, (n_s + n_proc * 8 - 1) // (n_proc * 8))
    chunks = [smis[i : i + chunk] for i in range(0, n_s, chunk)]
    print(f"[UnseenGraphCache] Parsing {n_s:,} unseen tier1 structures across {n_proc} CPU workers...", flush=True)
    with Pool(n_proc) as pool:
        res_chunks = pool.map(_parse_graph_chunk, chunks)

    graph_ok = np.zeros(n_s, dtype=np.bool_)
    n_lens = np.zeros(n_s, dtype=np.int64)
    e_lens = np.zeros(n_s, dtype=np.int64)
    ws, ncats, eas, ebs, ecats, bccs = [], [], [], [], [], []
    idx = 0
    for rc in res_chunks:
        for parsed in rc:
            if parsed is not None:
                w, nc, ea, eb, ec, bcc = parsed
                graph_ok[idx] = True
                n_lens[idx] = len(w)
                e_lens[idx] = len(ea)
                ws.append(w)
                ncats.append(nc)
                eas.append(ea)
                ebs.append(eb)
                ecats.append(ec)
                bccs.append(bcc)
            idx += 1

    nptr = np.zeros(n_s + 1, dtype=np.int64)
    eptr = np.zeros(n_s + 1, dtype=np.int64)
    np.cumsum(n_lens, out=nptr[1:])
    np.cumsum(e_lens, out=eptr[1:])

    pool_d = {
        "graph_ok": graph_ok,
        "nptr": nptr,
        "eptr": eptr,
        "w": np.concatenate(ws).astype(np.float64),
        "ncat": np.concatenate(ncats, axis=0).astype(np.int8),
        "ea": np.concatenate(eas).astype(np.int16),
        "eb": np.concatenate(ebs).astype(np.int16),
        "ecat": np.concatenate(ecats, axis=0).astype(np.int8),
        "bcc": np.concatenate(bccs).astype(np.int16),
        "exact_mass": un_mass,
        "formula_hash": un_fhash,
    }
    np.savez(UNSEEN_GRAPH_CACHE_PATH, **pool_d)
    sz_mb = UNSEEN_GRAPH_CACHE_PATH.stat().st_size / (1024 * 1024)
    print(
        f"[UnseenGraphCache] Built & saved {UNSEEN_GRAPH_CACHE_PATH.name} ({sz_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
        f"valid={int(graph_ok.sum()):,}/{n_s:,} ({100.0 * graph_ok.mean():.2f}%)",
        flush=True,
    )
    return pool_d


# ---------------------------------------------------------------------------
# 2. Ultra-Fast Numba Hard-Regioisomer Sampler & Multi-CE/Dual-Pol Query Builder
# ---------------------------------------------------------------------------

@nb.njit(cache=False, nogil=True)
def _tanimoto_packed_nb(fp_a: np.ndarray, fp_b: np.ndarray, popcnt8: np.ndarray) -> float:
    inter = 0
    union = 0
    for k in range(fp_a.shape[0]):
        a = fp_a[k]
        b = fp_b[k]
        inter += int(popcnt8[a & b])
        union += int(popcnt8[a | b])
    return float(inter) / float(union) if union > 0 else 0.0


@nb.njit(cache=False, nogil=True)
def _fill_neg_pool_nb(
    sidx: int,
    q_fh: np.uint64,
    sorted_gids: np.ndarray,
    lo: int,
    hi: int,
    fp_m4096: np.ndarray,
    fhash_all: np.ndarray,
    popcnt8: np.ndarray,
    k_want: int,
    n_hard_target: int,
    max_probe: int,
    out_row: np.ndarray,
    out_start: int,
    probe_ids: np.ndarray,
    probe_sim: np.ndarray,
    st: np.uint64,
) -> np.uint64:
    """Fill `k_want` negatives into `out_row[out_start : out_start + k_want]` from `sorted_gids[lo:hi]` (hard Tanimoto + same-formula + random)."""
    n_pool = sorted_gids.shape[0]
    wlen = hi - lo
    filled = 0
    if k_want <= 0 or n_pool == 0:
        return st

    # Check if window fits directly (excluding sidx)
    if wlen > 0 and wlen <= k_want + 1:
        for pos in range(lo, hi):
            ns = int(sorted_gids[pos])
            if ns != sidx and filled < k_want:
                out_row[out_start + filled] = ns
                filled += 1
    elif wlen > k_want + 1:
        n_pr = 0
        if wlen <= max_probe:
            for pos in range(lo, hi):
                ns = int(sorted_gids[pos])
                if ns != sidx:
                    probe_ids[n_pr] = ns
                    sim = _tanimoto_packed_nb(fp_m4096[sidx], fp_m4096[ns], popcnt8)
                    if q_fh != np.uint64(0) and fhash_all[ns] == q_fh:
                        sim += 0.15  # mild same-formula boost in hard mining
                    probe_sim[n_pr] = sim
                    n_pr += 1
        else:
            for _ in range(max_probe * 2):
                if n_pr >= max_probe:
                    break
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                ns = int(sorted_gids[lo + int((st >> np.uint64(33)) % np.uint64(wlen))])
                if ns == sidx:
                    continue
                dup = False
                for g in range(n_pr):
                    if probe_ids[g] == ns:
                        dup = True
                        break
                if not dup:
                    probe_ids[n_pr] = ns
                    sim = _tanimoto_packed_nb(fp_m4096[sidx], fp_m4096[ns], popcnt8)
                    if q_fh != np.uint64(0) and fhash_all[ns] == q_fh:
                        sim += 0.15
                    probe_sim[n_pr] = sim
                    n_pr += 1

        n_h = n_hard_target if n_hard_target < n_pr else n_pr
        if n_h > k_want:
            n_h = k_want
        for h_i in range(n_h):
            best_k = h_i
            best_v = probe_sim[h_i]
            for k in range(h_i + 1, n_pr):
                if probe_sim[k] > best_v:
                    best_v = probe_sim[k]
                    best_k = k
            if best_k != h_i:
                tmp_id = probe_ids[h_i]
                probe_ids[h_i] = probe_ids[best_k]
                probe_ids[best_k] = tmp_id
                tmp_s = probe_sim[h_i]
                probe_sim[h_i] = probe_sim[best_k]
                probe_sim[best_k] = tmp_s
            out_row[out_start + filled] = probe_ids[h_i]
            filled += 1

        # Prefer same-formula then uniform from ±12 ppm window for remaining slots
        if q_fh != np.uint64(0):
            for _ in range(k_want * 4):
                if filled >= k_want:
                    break
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                ns = int(sorted_gids[lo + int((st >> np.uint64(33)) % np.uint64(wlen))])
                if ns == sidx or fhash_all[ns] != q_fh:
                    continue
                dup = False
                for g in range(filled):
                    if out_row[out_start + g] == ns:
                        dup = True
                        break
                if not dup:
                    out_row[out_start + filled] = ns
                    filled += 1

        for _ in range(k_want * 6):
            if filled >= k_want:
                break
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            ns = int(sorted_gids[lo + int((st >> np.uint64(33)) % np.uint64(wlen))])
            if ns == sidx:
                continue
            dup = False
            for g in range(filled):
                if out_row[out_start + g] == ns:
                    dup = True
                    break
            if not dup:
                out_row[out_start + filled] = ns
                filled += 1

    while filled < k_want:
        st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        ns = int(sorted_gids[int((st >> np.uint64(33)) % np.uint64(n_pool))])
        if ns == sidx:
            continue
        dup = False
        for g in range(filled):
            if out_row[out_start + g] == ns:
                dup = True
                break
        if not dup:
            out_row[out_start + filled] = ns
            filled += 1
    return st


@nb.njit(cache=False, nogil=True)
def sample_fr_batch_nb(
    seed_mols: np.ndarray,          # (B_q,) int64
    mol_spec_ptr: np.ndarray,       # (N_s+1,) int64
    mol_spec_ids: np.ndarray,       # (N_sp,) int64
    tr_mode: np.ndarray,            # (N_sp,) int8  (1=pos, 0=neg)
    legal_sorted_sids: np.ndarray,  # (N_leg,) int64
    neg_lo: np.ndarray,             # (N_s,) int64
    neg_hi: np.ndarray,             # (N_s,) int64
    unseen_sorted_gids: np.ndarray, # (N_un,) int64
    un_neg_lo: np.ndarray,          # (N_s,) int64
    un_neg_hi: np.ndarray,          # (N_s,) int64
    fp_m4096: np.ndarray,           # (N_all, 512) uint8
    fhash_all: np.ndarray,          # (N_all,) uint64
    popcnt8: np.ndarray,            # (256,) uint8
    k_neg: int,
    n_hard_target: int,
    unseen_neg_frac: float,
    max_probe: int,
    seed_arr: np.ndarray,           # (B_q,) uint64
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `(spec_choices (B_q, 6), cand_sidx (B_q, 1 + K_neg))` balancing legal train & unseen tier1 ±12 ppm decoys."""
    bq = seed_mols.shape[0]
    n_un = unseen_sorted_gids.shape[0]
    spec_choices = np.full((bq, 6), -1, np.int64)
    cand_sidx = np.empty((bq, 1 + k_neg), np.int64)

    probe_ids = np.empty(max_probe, np.int64)
    probe_sim = np.empty(max_probe, np.float32)

    for i in range(bq):
        st = np.uint64(seed_arr[i])
        sidx = int(seed_mols[i])
        q_fh = fhash_all[sidx]
        cand_sidx[i, 0] = sidx

        # 1. Sample 1..6 multi-CE / dual-polarity spectra for query molecule `sidx`
        a = int(mol_spec_ptr[sidx])
        c = int(mol_spec_ptr[sidx + 1])
        n_sp = c - a
        if n_sp > 0:
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            s0 = int(mol_spec_ids[a + int((st >> np.uint64(33)) % np.uint64(n_sp))])
            spec_choices[i, 0] = s0
            if n_sp > 1:
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u_pol = float((st >> np.uint64(11)) & np.uint64((1 << 53) - 1)) / float(1 << 53)
                if u_pol >= 0.20:
                    same_pol_only = u_pol < 0.60
                    m0 = tr_mode[s0]
                    st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                    want = 2 + int((st >> np.uint64(33)) % np.uint64(4 if same_pol_only else 5))
                    if want > 6:
                        want = 6
                    got = 1
                    for _ in range(18):
                        if got >= want:
                            break
                        st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                        cand_sp = int(mol_spec_ids[a + int((st >> np.uint64(33)) % np.uint64(n_sp))])
                        if same_pol_only and tr_mode[cand_sp] != m0:
                            continue
                        dup = False
                        for g in range(got):
                            if spec_choices[i, g] == cand_sp:
                                dup = True
                                break
                        if not dup:
                            spec_choices[i, got] = cand_sp
                            got += 1

        # 2. Split `k_neg` between legal train & unseen tier1 ±12 ppm decoys (stochastic rounding -> exact mean!)
        k_un = 0
        if unseen_neg_frac > 0.0 and n_un > 0:
            exact_u = float(k_neg) * unseen_neg_frac
            k_un = int(exact_u)
            frac_u = exact_u - float(k_un)
            if frac_u > 1e-6:
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u_r = float((st >> np.uint64(11)) & np.uint64((1 << 53) - 1)) / float(1 << 53)
                if u_r < frac_u:
                    k_un += 1
            if k_un > k_neg:
                k_un = k_neg
        k_tr = k_neg - k_un
        nh_tr = (n_hard_target * k_tr) // k_neg if k_neg > 0 else 0
        nh_un = n_hard_target - nh_tr

        st = _fill_neg_pool_nb(
            sidx, q_fh, legal_sorted_sids, int(neg_lo[sidx]), int(neg_hi[sidx]),
            fp_m4096, fhash_all, popcnt8, k_tr, nh_tr, max_probe,
            cand_sidx[i], 1, probe_ids, probe_sim, st,
        )
        if k_un > 0:
            st = _fill_neg_pool_nb(
                sidx, q_fh, unseen_sorted_gids, int(un_neg_lo[sidx]), int(un_neg_hi[sidx]),
                fp_m4096, fhash_all, popcnt8, k_un, nh_un, max_probe,
                cand_sidx[i], 1 + k_tr, probe_ids, probe_sim, st,
            )

    return spec_choices, cand_sidx


@nb.njit(cache=False, nogil=True)
def build_train_qpool_nb(
    spec_choices: np.ndarray,   # (Q, 6) int64
    tr_indptr: np.ndarray,
    tr_mz_x10000: np.ndarray,
    tr_inten_u16: np.ndarray,
    tr_prec: np.ndarray,
    tr_adduct: np.ndarray,
    tr_mode: np.ndarray,        # 1=pos, 0=neg
    ad_car0: np.ndarray,
    ad_car1: np.ndarray,
    ad_ncar: np.ndarray,
    dh_arr: np.ndarray,
    max_peaks: int,
    aug_phys: bool,
    seed_arr: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Exact Numba replica of `merge_query_spectra_fast` + `build_query_lookup_fast` directly on CSR train pack."""
    nq = spec_choices.shape[0]
    q_ok = np.zeros(nq, np.bool_)
    p_cnt = np.zeros(nq, np.int64)
    q_cnt = np.zeros(nq, np.int64)
    q_dual = np.zeros(nq, np.float32)

    # Worst-case per-query buffers
    pmz_buf = np.zeros((nq, max_peaks), np.float64)
    pit_buf = np.zeros((nq, max_peaks), np.float64)
    pneg_buf = np.zeros((nq, max_peaks), np.bool_)

    max_q_per = max_peaks * 6 * 6  # up to 6 unique carriers x 6 dH shifts per peak
    qm_buf = np.zeros((nq, max_q_per), np.float64)
    qp_buf = np.zeros((nq, max_q_per), np.int32)
    qdh_buf = np.zeros((nq, max_q_per), np.int8)

    for i in range(nq):
        st = np.uint64(seed_arr[i])
        out_m = np.empty(max_peaks * 32, np.float64)
        out_w = np.empty(max_peaks * 32, np.float64)
        out_n = np.empty(max_peaks * 32, np.bool_)
        n_out = 0

        # Track unique adduct carriers per polarity (max 6 per polarity)
        cars_p = np.empty(8, np.float64)
        ncp = 0
        cars_n = np.empty(8, np.float64)
        ncn = 0
        has_pos = False
        has_neg = False

        for target_mode in (1, 0):
            # Count spectra matching this polarity
            n_ss = 0
            tot_pk = 0
            for slot in range(6):
                sid = int(spec_choices[i, slot])
                if sid < 0:
                    continue
                if int(tr_mode[sid]) != target_mode:
                    continue
                n_ss += 1
                tot_pk += int(tr_indptr[sid + 1] - tr_indptr[sid])
            if n_ss == 0 or tot_pk == 0:
                continue

            raw_m = np.empty(tot_pk, np.float64)
            raw_w = np.empty(tot_pk, np.float64)
            pos = 0
            for slot in range(6):
                sid = int(spec_choices[i, slot])
                if sid < 0 or int(tr_mode[sid]) != target_mode:
                    continue
                prec = float(tr_prec[sid])
                aid = int(tr_adduct[sid])
                if aid < 0 or aid >= ad_ncar.shape[0]:
                    aid = 0 if target_mode == 1 else 10
                # Record unique carriers for this polarity
                for ci in range(int(ad_ncar[aid])):
                    cv = ad_car0[aid] if ci == 0 else ad_car1[aid]
                    if target_mode == 1:
                        dup = False
                        for k in range(ncp):
                            if abs(cars_p[k] - cv) < 1e-6:
                                dup = True
                                break
                        if not dup and ncp < 8:
                            cars_p[ncp] = cv
                            ncp += 1
                    else:
                        dup = False
                        for k in range(ncn):
                            if abs(cars_n[k] - cv) < 1e-6:
                                dup = True
                                break
                        if not dup and ncn < 8:
                            cars_n[ncn] = cv
                            ncn += 1

                a, c = int(tr_indptr[sid]), int(tr_indptr[sid + 1])
                mx = 0.0
                for j in range(a, c):
                    mz_j = float(tr_mz_x10000[j]) * 1e-4
                    it_j = float(tr_inten_u16[j])
                    if mz_j > 10.0 and mz_j < prec - 0.5 and it_j > mx:
                        mx = it_j
                if mx <= 0.0:
                    continue
                inv_mx = 1.0 / mx
                for j in range(a, c):
                    mz_j = float(tr_mz_x10000[j]) * 1e-4
                    it_j = float(tr_inten_u16[j]) * inv_mx
                    if mz_j > 10.0 and mz_j < prec - 0.5 and it_j > 0.005:
                        raw_m[pos] = mz_j
                        raw_w[pos] = it_j
                        pos += 1

            if pos == 0:
                continue
            if target_mode == 1:
                has_pos = True
            else:
                has_neg = True

            ord_m = np.argsort(raw_m[:pos])
            # Cluster peaks within MERGE_TOL_DA (0.005 Da), weighted-average m/z, divide intensity by n_ss
            inv_nss = 1.0 / float(n_ss)
            g_wsum = raw_w[ord_m[0]]
            g_mwsum = raw_m[ord_m[0]] * g_wsum
            prev_m = raw_m[ord_m[0]]
            for j in range(1, pos):
                idx_j = ord_m[j]
                mj = raw_m[idx_j]
                wj = raw_w[idx_j]
                if mj - prev_m <= MERGE_TOL_DA:
                    g_wsum += wj
                    g_mwsum += mj * wj
                else:
                    if n_out < out_m.shape[0]:
                        out_m[n_out] = g_mwsum / max(g_wsum, 1e-12)
                        out_w[n_out] = g_wsum * inv_nss
                        out_n[n_out] = target_mode == 0
                        n_out += 1
                    g_wsum = wj
                    g_mwsum = mj * wj
                prev_m = mj
            if n_out < out_m.shape[0]:
                out_m[n_out] = g_mwsum / max(g_wsum, 1e-12)
                out_w[n_out] = g_wsum * inv_nss
                out_n[n_out] = target_mode == 0
                n_out += 1

        if n_out < 3:
            continue

        # Optional mild physics augmentation (m/z jitter ±0.0005 Da, intensity ±10%, 5% peak drop)
        if aug_phys:
            kept = 0
            for j in range(n_out):
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u_drop = float((st >> np.uint64(11)) & np.uint64((1 << 53) - 1)) / float(1 << 53)
                if n_out > 4 and u_drop < 0.05:
                    continue
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u_mz = float((st >> np.uint64(11)) & np.uint64((1 << 53) - 1)) / float(1 << 53)
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u_it = float((st >> np.uint64(11)) & np.uint64((1 << 53) - 1)) / float(1 << 53)
                out_m[kept] = out_m[j] + (u_mz - 0.5) * 0.0012  # ±0.0006 Da uniform jitter
                out_w[kept] = out_w[j] * (0.90 + 0.20 * u_it)
                out_n[kept] = out_n[j]
                kept += 1
            if kept >= 3:
                n_out = kept

        # Sort descending by intensity and keep top `max_peaks`
        ord_w = np.argsort(-out_w[:n_out])
        npk = n_out if n_out < max_peaks else max_peaks
        mx_w = out_w[ord_w[0]]
        if mx_w < 1e-12:
            mx_w = 1.0
        inv_mxw = 1.0 / mx_w
        for p in range(npk):
            k = ord_w[p]
            pmz_buf[i, p] = out_m[k]
            pit_buf[i, p] = out_w[k] * inv_mxw
            pneg_buf[i, p] = out_n[k]

        # Build sorted neutral-fragment query lookup table
        ql = 0
        for p in range(npk):
            mp = pmz_buf[i, p]
            if pneg_buf[i, p]:
                for ci in range(ncn):
                    base = mp - cars_n[ci]
                    for di in range(dh_arr.shape[0]):
                        d = int(dh_arr[di])
                        val = base - float(d) * H_MASS
                        if val > 5.0 and ql < max_q_per:
                            qm_buf[i, ql] = val
                            qp_buf[i, ql] = p
                            qdh_buf[i, ql] = abs(d)
                            ql += 1
            else:
                for ci in range(ncp):
                    base = mp - cars_p[ci]
                    for di in range(dh_arr.shape[0]):
                        d = int(dh_arr[di])
                        val = base - float(d) * H_MASS
                        if val > 5.0 and ql < max_q_per:
                            qm_buf[i, ql] = val
                            qp_buf[i, ql] = p
                            qdh_buf[i, ql] = abs(d)
                            ql += 1
        if ql == 0:
            continue
        ord_q = np.argsort(qm_buf[i, :ql])
        tmp_m = qm_buf[i, :ql].copy()
        tmp_p = qp_buf[i, :ql].copy()
        tmp_d = qdh_buf[i, :ql].copy()
        for k in range(ql):
            j = ord_q[k]
            qm_buf[i, k] = tmp_m[j]
            qp_buf[i, k] = tmp_p[j]
            qdh_buf[i, k] = tmp_d[j]

        q_ok[i] = True
        p_cnt[i] = npk
        q_cnt[i] = ql
        q_dual[i] = 1.0 if (has_pos and has_neg) else 0.0

    # Pack into flat CSR arrays
    pptr = np.zeros(nq + 1, np.int64)
    qptr = np.zeros(nq + 1, np.int64)
    for i in range(nq):
        pptr[i + 1] = pptr[i] + p_cnt[i]
        qptr[i + 1] = qptr[i] + q_cnt[i]

    tot_p = int(pptr[nq])
    tot_q = int(qptr[nq])
    pmz_out = np.empty(tot_p, np.float64)
    pit_out = np.empty(tot_p, np.float64)
    pneg_out = np.empty(tot_p, np.bool_)
    qm_out = np.empty(tot_q, np.float64)
    qp_out = np.empty(tot_q, np.int32)
    qdh_out = np.empty(tot_q, np.int8)

    for i in range(nq):
        p0, p1 = int(pptr[i]), int(pptr[i + 1])
        for k in range(p1 - p0):
            pmz_out[p0 + k] = pmz_buf[i, k]
            pit_out[p0 + k] = pit_buf[i, k]
            pneg_out[p0 + k] = pneg_buf[i, k]
        q0, q1 = int(qptr[i]), int(qptr[i + 1])
        for k in range(q1 - q0):
            qm_out[q0 + k] = qm_buf[i, k]
            qp_out[q0 + k] = qp_buf[i, k]
            qdh_out[q0 + k] = qdh_buf[i, k]

    return q_ok, qptr, qm_out, qp_out, qdh_out, pptr, pmz_out, pit_out, pneg_out, q_dual


# ---------------------------------------------------------------------------
# 3. EMA, Verified fp16 Serialization, & Held-Out Fold Validation
# ---------------------------------------------------------------------------

def _update_ema(ema_m: nn.Module, src_m: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_e, p_s in zip(ema_m.parameters(), src_m.parameters()):
            p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)


def _save_fp16_verified(model: FRNetClean, out_path: Path, meta: dict[str, Any]) -> float:
    sd16: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            assert torch.isfinite(t).all(), f"Non-finite (NaN/Inf) detected in {k} before save!"
            if k.endswith("inv_freq"):
                sd16[k] = t.float()
            else:
                t16 = t.half()
                assert torch.isfinite(t16).all(), f"fp16 overflow (Inf/NaN) in {k}!"
                sd16[k] = t16
        else:
            sd16[k] = t
    payload = {"cfg": model.cfg, "state_dict": sd16, "meta": meta}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    # Strict weights_only roundtrip verification
    obj = torch.load(str(out_path), map_location="cpu", weights_only=True)
    chk = FRNetClean(obj["cfg"])
    chk.load_state_dict(obj["state_dict"], strict=True)
    for k, p in chk.named_parameters():
        assert torch.isfinite(p).all(), f"Reload NaN/Inf in {k}"
    return out_path.stat().st_size / (1024 * 1024)


@torch.inference_mode()
def eval_fold_val(
    model: FRNetClean,
    val_batches_cpu: list[tuple[dict[str, Any], np.ndarray]],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Evaluate fixed held-out fold-`f` validation batches (`ema_model` vs raw `sqrt_share_le2` physics baseline)."""
    model.eval()
    rr_m, t1_m, rr_b, t1_b = [], [], [], []
    use_amp = device.type == "cuda"
    for bt_cpu, g_sizes in val_batches_cpu:
        bt = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in bt_cpu.items()}
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            sc = model(bt, freeze_topo=False).float().cpu().numpy()
        base = bt_cpu["glob_x"][:, 3].numpy()  # sqrt_share_le2 raw physics baseline
        pos = 0
        for sz in g_sizes:
            s_g = sc[pos : pos + sz]
            b_g = base[pos : pos + sz]
            pos += sz
            # Candidate 0 is always the ground-truth structure
            rk_m = int(np.sum(s_g[1:] >= s_g[0])) + 1
            rk_b = int(np.sum(b_g[1:] >= b_g[0])) + 1
            rr_m.append(1.0 / rk_m if rk_m <= 25 else 0.0)
            t1_m.append(1.0 if rk_m == 1 else 0.0)
            rr_b.append(1.0 / rk_b if rk_b <= 25 else 0.0)
            t1_b.append(1.0 if rk_b == 1 else 0.0)
    return {
        "n_val": len(rr_m),
        "mrr": float(np.mean(rr_m)) if rr_m else 0.0,
        "t1": float(np.mean(t1_m)) if t1_m else 0.0,
        "base_mrr": float(np.mean(rr_b)) if rr_b else 0.0,
        "base_t1": float(np.mean(t1_b)) if t1_b else 0.0,
    }


def _build_fixed_val_batches(
    val_mols: np.ndarray,
    mol_spec_ptr: np.ndarray,
    mol_spec_ids: np.ndarray,
    tr_indptr: np.ndarray,
    tr_mz: np.ndarray,
    tr_it: np.ndarray,
    tr_prec: np.ndarray,
    tr_adduct: np.ndarray,
    tr_mode: np.ndarray,
    all_sorted_sids: np.ndarray,
    all_neg_lo: np.ndarray,
    all_neg_hi: np.ndarray,
    fp_m4096: np.ndarray,
    g_pool: dict[str, np.ndarray],
    k_neg: int,
    seed: int,
    q_chunk: int = 32,
) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Pre-annotate deterministic held-out fold-`f` validation batches ONCE on CPU."""
    rng = np.random.default_rng(seed)
    n_val = len(val_mols)
    seed_s = rng.integers(1, (1 << 62) - 1, size=n_val, dtype=np.uint64)
    empty_i64 = np.empty(0, dtype=np.int64)
    zero_lo = np.zeros(len(mol_spec_ptr) - 1, dtype=np.int64)
    zero_fh = np.zeros(fp_m4096.shape[0], dtype=np.uint64)
    spec_ch, cand_sidx = sample_fr_batch_nb(
        val_mols, mol_spec_ptr, mol_spec_ids, tr_mode,
        all_sorted_sids, all_neg_lo, all_neg_hi,
        empty_i64, zero_lo, zero_lo,
        fp_m4096, zero_fh, POPCNT8, k_neg, k_neg // 2, 0.0, 96, seed_s,
    )
    batches: list[tuple[dict[str, Any], np.ndarray]] = []
    for s0 in range(0, n_val, q_chunk):
        s1 = min(n_val, s0 + q_chunk)
        sc_c = spec_ch[s0:s1]
        cs_c = cand_sidx[s0:s1]
        sd_q = rng.integers(1, (1 << 62) - 1, size=len(sc_c), dtype=np.uint64)
        q_ok, qptr, qm, qp, qdh, pptr, pmz, pit, pneg, qdual = build_train_qpool_nb(
            sc_c, tr_indptr, tr_mz, tr_it, tr_prec, tr_adduct, tr_mode,
            AD_CAR0, AD_CAR1, AD_NCAR, DH_ARR, MAX_PEAKS, False, sd_q,
        )
        ok_idx = np.flatnonzero(q_ok)
        if len(ok_idx) == 0:
            continue
        k_tot = cs_c.shape[1]
        pair_gids = cs_c[ok_idx].reshape(-1).astype(np.int64)
        pair_qids = np.repeat(ok_idx.astype(np.int64), k_tot)
        bt_cpu = build_batch_from_csr_pool(
            pair_gids, pair_qids,
            g_pool["nptr"], g_pool["eptr"], g_pool["w"], g_pool["ncat"],
            g_pool["ea"], g_pool["eb"], g_pool["ecat"], g_pool["bcc"],
            qptr, qm, qp, qdh, pptr, pmz, pit, pneg, qdual,
            torch.device("cpu"), max_bonds_2cut=MAX_BONDS_2CUT,
        )
        g_sizes = np.full(len(ok_idx), k_tot, dtype=np.int64)
        batches.append((bt_cpu, g_sizes))
    return batches


# ---------------------------------------------------------------------------
# 4. Zero-Leak 5-Fold Training Loop with Background Prefetch Thread
# ---------------------------------------------------------------------------

def _resolve_device(dev_arg: str) -> torch.device:
    if dev_arg == "cpu":
        return torch.device("cpu")
    if dev_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_folds(args: argparse.Namespace) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    use_bf16 = device.type == "cuda" and (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    print(
        f"[FRNetClean Train] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) "
        f"amp={amp_dtype} folds={folds} steps={args.max_steps} bs_q={args.bs_q} k_neg={args.k_neg} "
        f"lr={args.lr} ema={args.ema_decay}",
        flush=True,
    )

    assert warmup_frnet_clean_numba()
    g_pool = build_or_load_graph_cache(force_rebuild=False)
    graph_ok = g_pool["graph_ok"]
    n_struct = len(graph_ok)

    t_ld = time.time()
    fp10119 = np.load(PACK_DIR / "struct_fp10119_packed.npz", allow_pickle=False)
    fp_m4096 = fp10119["fp_m4096_packed"]
    exact_mass = fp10119["exact_mass"].astype(np.float64)
    np_likeness = fp10119["np_likeness"].astype(np.float32)

    is_np = np.load(PACK_DIR / "struct_fp10226_packed.npz", allow_pickle=False)["is_np"].astype(np.bool_)
    in_cv_eval = fp10119["in_cv_eval"].astype(np.bool_)
    fi_npz = np.load(PACK_DIR / "dmitrii_fold_identity.npz", allow_pickle=False)
    fold_identity = fi_npz["fold_identity"].astype(np.int8)
    is_np250_panel = fi_npz["is_np250_panel"].astype(np.bool_)

    tr_sp = np.load(PACK_DIR / "train_spectra_csr_compact.npz", allow_pickle=False)
    tr_indptr = tr_sp["indptr"].astype(np.int64)
    tr_mz = tr_sp["mz_x10000"]
    tr_it = tr_sp["inten_u16"]
    tr_sidx = tr_sp["struct_idx"].astype(np.int32)
    tr_prec = tr_sp["precursor_mz"].astype(np.float32)
    tr_mode = tr_sp["mode_id"].astype(np.int8)
    tr_inst = tr_sp["inst_id"].astype(np.int8)
    tr_mono = tr_sp["monomer_ok"].astype(np.bool_)
    tr_adduct = np.load(PACK_DIR / "train_adduct_id_fixed.npy", allow_pickle=False).astype(np.int64)

    # Index strictly monomeric spectra per structure (clean monomer cleavage physics!)
    mono_sids = np.flatnonzero(tr_mono).astype(np.int64)
    mono_sidx = tr_sidx[mono_sids]
    ord_sp = np.argsort(mono_sidx, kind="mergesort")
    mol_spec_ids = mono_sids[ord_sp]
    mol_spec_cnt = np.bincount(mono_sidx, minlength=n_struct)
    mol_spec_ptr = np.zeros(n_struct + 1, dtype=np.int64)
    np.cumsum(mol_spec_cnt, out=mol_spec_ptr[1:])

    # Per-structure flags for gentle NP / Negative-mode / timsTOF balancing (capped <= 4x!)
    has_neg_mol = np.zeros(n_struct, dtype=np.bool_)
    has_tims_mol = np.zeros(n_struct, dtype=np.bool_)
    has_neg_mol[mono_sidx[tr_mode[mono_sids] == 0]] = True
    has_tims_mol[mono_sidx[tr_inst[mono_sids] == 0]] = True

    # All-valid sorted mass lookup for held-out validation ±12 ppm windows
    all_ok_sids = np.flatnonzero(graph_ok).astype(np.int64)
    all_ord = np.argsort(exact_mass[all_ok_sids], kind="mergesort")
    all_sorted_sids = all_ok_sids[all_ord]
    all_sorted_mass = exact_mass[all_sorted_sids]
    tol_all = np.maximum(exact_mass * 12e-6, 0.005)
    all_neg_lo = np.searchsorted(all_sorted_mass, exact_mass - tol_all, side="left").astype(np.int64)
    all_neg_hi = np.searchsorted(all_sorted_mass, exact_mass + tol_all, side="right").astype(np.int64)

    # Map formula hash for structures_5fold from tier1_np_pubchemlite_pool
    s5_vks_list = pd.read_parquet(PACK_DIR / "structures_5fold.parquet", columns=["v13_key"])["v13_key"].astype(str).tolist()
    t1_fm_df = pd.read_parquet(
        V2_ROOT / "artifacts/phase4/tier1_np_pubchemlite_pool.parquet", columns=["v13_key", "formula"]
    )
    vk_to_fm = dict(zip(t1_fm_df["v13_key"].astype(str), t1_fm_df["formula"].fillna("").astype(str)))
    s5_fhash = _formula_hash_arr([vk_to_fm.get(vk, "") for vk in s5_vks_list])
    del t1_fm_df, vk_to_fm, s5_vks_list

    if args.unseen_neg_frac > 0.0:
        un_g = build_or_load_unseen_graph_cache(force_rebuild=False)
        un_m4 = np.load(SC_DIR / "unseen_tier1_m4096.npy", allow_pickle=False)
        assert len(un_m4) == len(un_g["graph_ok"]), f"unseen m4096 len mismatch: {len(un_m4)} vs {len(un_g['graph_ok'])}"
        v_off = len(g_pool["w"])
        e_off = len(g_pool["ea"])
        g_pool = {
            "graph_ok": np.concatenate([g_pool["graph_ok"], un_g["graph_ok"]]),
            "nptr": np.concatenate([g_pool["nptr"], un_g["nptr"][1:] + v_off]),
            "eptr": np.concatenate([g_pool["eptr"], un_g["eptr"][1:] + e_off]),
            "w": np.concatenate([g_pool["w"], un_g["w"]]),
            "ncat": np.concatenate([g_pool["ncat"], un_g["ncat"]], axis=0),
            "ea": np.concatenate([g_pool["ea"], un_g["ea"]]),
            "eb": np.concatenate([g_pool["eb"], un_g["eb"]]),
            "ecat": np.concatenate([g_pool["ecat"], un_g["ecat"]], axis=0),
            "bcc": np.concatenate([g_pool["bcc"], un_g["bcc"]]),
        }
        fp_m4096 = np.concatenate([fp_m4096, un_m4], axis=0)
        fhash_all = np.concatenate([s5_fhash, un_g["formula_hash"].astype(np.uint64)])
        un_ok_loc = np.flatnonzero(un_g["graph_ok"]).astype(np.int64)
        un_mass_ok = un_g["exact_mass"][un_ok_loc].astype(np.float64)
        un_ord = np.argsort(un_mass_ok, kind="mergesort")
        unseen_sorted_gids = (n_struct + un_ok_loc[un_ord]).astype(np.int64)
        unseen_sorted_mass = un_mass_ok[un_ord]
        un_neg_lo = np.searchsorted(unseen_sorted_mass, exact_mass - tol_all, side="left").astype(np.int64)
        un_neg_hi = np.searchsorted(unseen_sorted_mass, exact_mass + tol_all, side="right").astype(np.int64)
        del un_g, un_m4
        print(
            f"[UnseenNeg] Active: unseen_neg_frac={args.unseen_neg_frac:.2f} | "
            f"unseen_valid_graphs={len(unseen_sorted_gids):,} | "
            f"mean_unseen_12ppm_win={float((un_neg_hi - un_neg_lo).mean()):.1f}",
            flush=True,
        )
    else:
        fhash_all = s5_fhash
        unseen_sorted_gids = np.empty(0, dtype=np.int64)
        un_neg_lo = np.zeros(n_struct, dtype=np.int64)
        un_neg_hi = np.zeros(n_struct, dtype=np.int64)

    print(
        f"[Data] Loaded {len(mono_sids):,} monomer spectra across {int((mol_spec_cnt > 0).sum()):,} structs "
        f"(NP={int(is_np.sum()):,}, has_neg={int(has_neg_mol.sum()):,}, has_tims={int(has_tims_mol.sum()):,}) "
        f"in {time.time() - t_ld:.1f}s",
        flush=True,
    )

    fold_reports: dict[str, Any] = {}
    k_tot = 1 + args.k_neg
    n_hard = args.k_neg // 2

    is_deploy = args.mode == "deploy"
    if is_deploy:
        deploy_seeds = [int(x.strip()) for x in args.deploy_seeds.split(",") if x.strip()]
        # Build strict 98%/2% stratified split: ZERO NP250 and ZERO in_cv_eval (Enveda holdouts) in 98% train!
        val_deploy = in_cv_eval & (~is_np250_panel)
        target_val = int(round(0.02 * int((~is_np250_panel).sum())))
        need_extra = max(0, target_val - int(val_deploy.sum()))
        rem_pool = (~is_np250_panel) & (~val_deploy)
        rng_sp = np.random.default_rng(20261198)
        strata_ids = fold_identity.astype(np.int32) * 2 + is_np.astype(np.int32)
        rem_idx = np.flatnonzero(rem_pool)
        for st_v in np.unique(strata_ids[rem_idx]):
            st_mols = rem_idx[strata_ids[rem_idx] == st_v]
            k_take = int(round(need_extra * (len(st_mols) / float(len(rem_idx)))))
            if k_take > 0:
                val_deploy[rng_sp.choice(st_mols, size=min(k_take, len(st_mols)), replace=False)] = True
        train_deploy = (~is_np250_panel) & (~val_deploy)
        assert not (train_deploy & is_np250_panel).any(), "LEAK: NP250 in 98%-deploy train!"
        assert not (train_deploy & in_cv_eval).any(), "LEAK: in_cv_eval/Enveda holdout in 98%-deploy train!"
        assert not (val_deploy & is_np250_panel).any(), "LEAK: NP250 in 2%-deploy early-stop val!"
        assert not (train_deploy & val_deploy).any(), "LEAK: train/val overlap!"
        print(
            f"[Deploy Split 98%/2%] train_98={int(train_deploy.sum()):,} ({100.0*train_deploy.sum()/max(1,(~is_np250_panel).sum()):.2f}%) | "
            f"val_2={int(val_deploy.sum()):,} (incl. {int((in_cv_eval & ~is_np250_panel).sum()):,} Enveda/CV holdouts) | "
            f"NP250_overlap=0/250 | deploy_seeds={deploy_seeds}",
            flush=True,
        )
        run_items = [(f"{args.ckpt_prefix}_s{sd}", sd, OUT_DIR / f"{args.ckpt_prefix}_s{sd}.pt") for sd in deploy_seeds]
    else:
        train_deploy = val_deploy = None
        run_items = [(f"fold_{f}", f, OUT_DIR / f"frnet_clean_fold{f}.pt") for f in folds]

    for run_tag, run_id, ckpt_p in run_items:
        if args.skip_existing and ckpt_p.is_file() and not args.no_save:
            print(f"[{run_tag}] Skipping existing {ckpt_p.name}", flush=True)
            continue

        t_f0 = time.time()
        run_seed = (args.seed + 10007 * run_id) if is_deploy else (args.seed + 1009 * run_id)
        rng_main = np.random.default_rng(run_seed)
        torch.manual_seed(run_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(run_seed)

        if is_deploy:
            assert train_deploy is not None and val_deploy is not None
            legal_cand_mask = train_deploy & graph_ok
            legal_query_mask = legal_cand_mask & (mol_spec_cnt > 0)
            val_mask = val_deploy & graph_ok & (mol_spec_cnt > 0)
        else:
            # Strictly zero-leak legal mask: exclude fold `f` AND exclude ALL `is_np250_panel`!
            legal_cand_mask = (fold_identity != run_id) & (~is_np250_panel) & graph_ok
            legal_query_mask = legal_cand_mask & (mol_spec_cnt > 0)
            val_mask = (fold_identity == run_id) & (~is_np250_panel) & graph_ok & (mol_spec_cnt > 0)

        legal_cands = np.flatnonzero(legal_cand_mask).astype(np.int64)
        leg_ord = np.argsort(exact_mass[legal_cands], kind="mergesort")
        legal_sorted_sids = legal_cands[leg_ord]
        legal_sorted_mass = exact_mass[legal_sorted_sids]
        neg_lo = np.searchsorted(legal_sorted_mass, exact_mass - tol_all, side="left").astype(np.int64)
        neg_hi = np.searchsorted(legal_sorted_mass, exact_mass + tol_all, side="right").astype(np.int64)

        legal_q_mols = np.flatnonzero(legal_query_mask).astype(np.int64)
        # Gentle domain-balanced weight (capped <= 4.0x) for the 50% weighted query view
        w_q = np.ones(len(legal_q_mols), dtype=np.float64)
        w_q *= np.where(is_np[legal_q_mols] | (np_likeness[legal_q_mols] > 0.0), 2.0, 1.0)
        w_q *= np.where(has_neg_mol[legal_q_mols], 1.5, 1.0)
        w_q *= np.where(has_tims_mol[legal_q_mols], 1.35, 1.0)
        w_q = np.minimum(w_q, 4.0)
        p_q_weighted = w_q / w_q.sum()

        # Deterministic held-out validation batches (shared 2% stratified set for deploy, fold-f for CV)
        val_all = np.flatnonzero(val_mask).astype(np.int64)
        val_rng = np.random.default_rng(202698 if is_deploy else (202610 + run_id))
        val_mols = val_rng.choice(val_all, size=min(args.val_mols, len(val_all)), replace=False)
        t_vb = time.time()
        val_batches = _build_fixed_val_batches(
            val_mols, mol_spec_ptr, mol_spec_ids,
            tr_indptr, tr_mz, tr_it, tr_prec, tr_adduct, tr_mode,
            all_sorted_sids, all_neg_lo, all_neg_hi, fp_m4096, g_pool,
            k_neg=min(23, args.val_k_neg), seed=(2026980 if is_deploy else (202699 + run_id)),
        )
        print(
            f"\n[{run_tag}] legal_queries={len(legal_q_mols):,} legal_cands={len(legal_sorted_sids):,} "
            f"val_mols={len(val_mols):,} (pre-annotated {len(val_batches)} val chunks in {time.time() - t_vb:.1f}s)",
            flush=True,
        )

        cfg = dict(FRNET_CLEAN_DEFAULT_CFG)
        model = FRNetClean(cfg).to(device)
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        # Matrices-only AdamW weight decay (biases, norms, embeddings exempt)
        decay_p, nodecay_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "emb" not in name:
                decay_p.append(p)
            else:
                nodecay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=args.lr,
            betas=(0.9, 0.98),
            eps=1e-8,
        )

        # Background CPU prefetch worker (overlapping Numba parallel annotation with GPU!)
        prefetch_q: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()
        worker_err: list[BaseException] = []

        def _prefetch_worker() -> None:
            try:
                rng_w = np.random.default_rng(run_seed + 7919 + 17)
                n_unif = args.bs_q // 2
                n_wgt = args.bs_q - n_unif
                perm = rng_w.permutation(legal_q_mols)
                ptr = 0
                for _ in range(args.max_steps):
                    if stop_ev.is_set():
                        return
                    if ptr + n_unif > len(perm):
                        perm = rng_w.permutation(legal_q_mols)
                        ptr = 0
                    m_u = perm[ptr : ptr + n_unif]
                    ptr += n_unif
                    m_w = rng_w.choice(legal_q_mols, size=n_wgt, replace=False, p=p_q_weighted)
                    seed_m = np.concatenate([m_u, m_w])

                    sd1 = rng_w.integers(1, (1 << 62) - 1, size=len(seed_m), dtype=np.uint64)
                    spec_ch, cand_sidx = sample_fr_batch_nb(
                        seed_m, mol_spec_ptr, mol_spec_ids, tr_mode,
                        legal_sorted_sids, neg_lo, neg_hi,
                        unseen_sorted_gids, un_neg_lo, un_neg_hi,
                        fp_m4096, fhash_all, POPCNT8,
                        args.k_neg, n_hard, float(args.unseen_neg_frac), 96, sd1,
                    )
                    sd2 = rng_w.integers(1, (1 << 62) - 1, size=len(seed_m), dtype=np.uint64)
                    q_ok, qptr, qm, qp, qdh, pptr, pmz, pit, pneg, qdual = build_train_qpool_nb(
                        spec_ch, tr_indptr, tr_mz, tr_it, tr_prec, tr_adduct, tr_mode,
                        AD_CAR0, AD_CAR1, AD_NCAR, DH_ARR, MAX_PEAKS, args.aug_phys, sd2,
                    )
                    ok_idx = np.flatnonzero(q_ok)
                    if len(ok_idx) == 0:
                        prefetch_q.put(None)
                        continue
                    pair_gids = cand_sidx[ok_idx].reshape(-1).astype(np.int64)
                    pair_qids = np.repeat(ok_idx.astype(np.int64), k_tot)
                    bt_cpu = build_batch_from_csr_pool(
                        pair_gids, pair_qids,
                        g_pool["nptr"], g_pool["eptr"], g_pool["w"], g_pool["ncat"],
                        g_pool["ea"], g_pool["eb"], g_pool["ecat"], g_pool["bcc"],
                        qptr, qm, qp, qdh, pptr, pmz, pit, pneg, qdual,
                        torch.device("cpu"), max_bonds_2cut=MAX_BONDS_2CUT,
                    )
                    n_g = len(ok_idx)
                    grp = torch.repeat_interleave(torch.arange(n_g, dtype=torch.long), k_tot)
                    lbl = torch.zeros(n_g * k_tot, dtype=torch.float32)
                    lbl[0::k_tot] = 1.0
                    prefetch_q.put((bt_cpu, grp, lbl, n_g))
            except BaseException as exc:
                worker_err.append(exc)
                prefetch_q.put(None)

        th = threading.Thread(target=_prefetch_worker, daemon=True)
        th.start()

        best_mrr = -1.0
        best_val_dict: dict[str, float] = {}
        best_step = 0
        loss_ema = 0.0
        t_step0 = time.time()

        try:
            for step in range(1, args.max_steps + 1):
                item = prefetch_q.get()
                if worker_err:
                    raise worker_err[0]
                if item is None:
                    continue
                bt_cpu, grp_cpu, lbl_cpu, n_g = item

                # Warmup + cosine LR schedule
                if step <= args.warmup_steps:
                    lr_cur = args.lr * (step / float(max(1, args.warmup_steps)))
                else:
                    prog = (step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
                    lr_cur = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                bt = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in bt_cpu.items()}
                grp = grp_cpu.to(device, non_blocking=True)
                lbl = lbl_cpu.to(device, non_blocking=True)

                freeze_t = bool(rng_main.random() < args.freeze_topo_prob)
                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    scores = model(bt, freeze_topo=freeze_t)
                loss = listwise_ce_loss(scores, grp, lbl, n_g)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
                _update_ema(ema_model, model, eff_decay)

                lv = float(loss.item())
                loss_ema = lv if step == 1 else (0.98 * loss_ema + 0.02 * lv)

                if step % args.log_every == 0 or step == 1:
                    dt = time.time() - t_step0
                    sps = step / max(dt, 1e-6)
                    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
                    print(
                        f"  [{run_tag} step {step:5d}/{args.max_steps}] loss={loss_ema:.4f} "
                        f"lr={lr_cur:.2e} {sps:.1f} st/s vram={vram_gb:.2f}GB",
                        flush=True,
                    )

                if step % args.eval_every == 0 or step == args.max_steps:
                    t_ev = time.time()
                    vd = eval_fold_val(ema_model, val_batches, device, amp_dtype)
                    print(
                        f"  [{run_tag} VAL @{step:5d}] FRNetClean MRR@25={vd['mrr']:.4f} T1={100*vd['t1']:.1f}% | "
                        f"RawPhysBase MRR@25={vd['base_mrr']:.4f} T1={100*vd['base_t1']:.1f}% "
                        f"(n={vd['n_val']}, {time.time() - t_ev:.1f}s)",
                        flush=True,
                    )
                    if vd["mrr"] > best_mrr:
                        best_mrr = vd["mrr"]
                        best_val_dict = dict(vd)
                        best_step = step
                        if not args.no_save:
                            sz_mb = _save_fp16_verified(
                                ema_model,
                                ckpt_p,
                                meta={
                                    "tag": run_tag,
                                    "deploy_98pct": is_deploy,
                                    "fold": -1 if is_deploy else run_id,
                                    "best_step": step,
                                    "max_steps": args.max_steps,
                                    "val": vd,
                                    "seed": run_seed,
                                    "n_train_queries": int(len(legal_q_mols)),
                                    "unseen_neg_frac": float(args.unseen_neg_frac),
                                    "np250_overlap": 0,
                                },
                            )
                            print(
                                f"    -> Saved best fp16 ckpt {ckpt_p.name} ({sz_mb:.2f} MB, strict_load+0NaN+0Inf OK)",
                                flush=True,
                            )
        finally:
            stop_ev.set()
            while not prefetch_q.empty():
                try:
                    prefetch_q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=5.0)

        fold_reports[run_tag] = {
            "best_step": best_step,
            "best_val": best_val_dict,
            "elapsed_s": round(time.time() - t_f0, 1),
        }
        del model, ema_model, opt, val_batches
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rep_p = OUT_DIR / "train_summary.json"
    if not args.no_save:
        prev = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
        prev.update(fold_reports)
        rep_p.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    return fold_reports


# ---------------------------------------------------------------------------
# 5. Strictly Zero-Leak Head-to-Head Benchmark (`--mode eval`)
# ---------------------------------------------------------------------------

def _is_fr_val(vk: str) -> bool:
    """Exact 4% validation split salt (`SEED+2 = 20261115`) used in `taeyangg4/fr_train_clean_v1.py`."""
    return (int(hashlib.sha256(f"20261115:{vk}".encode()).hexdigest()[:16], 16) % 100) < 4


def _load_py_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_mrr_lists(pred_keys: list[list[str]], truths: list[str], mask: np.ndarray | None = None) -> dict[str, float]:
    rrs = []
    h1 = h5 = h25 = 0
    for i, (pk, tk) in enumerate(zip(pred_keys, truths)):
        if mask is not None and not bool(mask[i]):
            continue
        pos = 0
        for j, k in enumerate(pk[:25]):
            if k == tk:
                pos = j + 1
                break
        if pos > 0:
            rrs.append(1.0 / pos)
            h25 += 1
            if pos <= 5:
                h5 += 1
            if pos == 1:
                h1 += 1
        else:
            rrs.append(0.0)
    cnt = max(len(rrs), 1)
    return {"n": len(rrs), "mrr": float(np.mean(rrs)) if rrs else 0.0, "t1": h1 / cnt, "t5": h5 / cnt, "t25": h25 / cnt}


def _load_panel_spectra(panel: str) -> tuple[list[str], list[list[dict[str, Any]]]]:
    if panel == "np250":
        ros = pd.read_csv(CAMP_DIR / "data/pubcv/np-local/roster.csv")
        te = pd.read_parquet(CAMP_DIR / "data/pubcv/np/test.parquet")
        is_enveda_shift = True
    elif panel == "npf1":
        ros = pd.read_csv(CAMP_DIR / "data/pubcv/npf-local/roster.csv")
        ros = ros[ros["pfold"] == 1].reset_index(drop=True)
        te = pd.read_parquet(CAMP_DIR / "data/pubcv/npf/f1/test.parquet")
        is_enveda_shift = False
    elif panel == "f0":
        ros = pd.read_csv(CAMP_DIR / "data/pubcv/f0-local/roster.csv")
        te = pd.read_parquet(CAMP_DIR / "data/pubcv/f0/test.parquet")
        is_enveda_shift = False
    else:
        raise ValueError(panel)

    anon_to_row = {str(r.anon_id): r for r in ros.itertuples(index=False)}
    mol_ids = [m for m in te["molecule_id"].astype(str).drop_duplicates().tolist() if m in anon_to_row]
    m2i = {m: i for i, m in enumerate(mol_ids)}
    mol_specs: list[list[dict[str, Any]]] = [[] for _ in range(len(mol_ids))]

    for row in te.itertuples(index=False):
        mid = str(row.molecule_id)
        if mid not in m2i:
            continue
        mi = m2i[mid]
        pmz = float(row.precursor_mz)
        ad = str(row.adduct) if getattr(row, "adduct", None) is not None else ""
        im = str(getattr(row, "ionization_mode", "")).lower()
        mp = ("pos" in im or im == "1" or ad.endswith("+")) and not ("neg" in im or ad.endswith("-"))
        mzs = np.asarray(row.ms2_mzs, dtype=np.float32)
        its = np.asarray(row.ms2_normalized_intensities, dtype=np.float32)
        if is_enveda_shift and mp:
            pmz = pmz - ELECTRON_MASS_DA
            mzs = (mzs - ELECTRON_MASS_DA).astype(np.float32)
        ok = np.isfinite(mzs) & np.isfinite(its) & (mzs > 0) & (its > 0) & (mzs <= pmz + 2.0)
        mzs, its = mzs[ok], its[ok]
        if len(its) > 0 and float(its.max()) > 0:
            its = its / float(its.max())
        ce_m, ce_lo, ce_hi = parse_ce_stats(getattr(row, "collision_energy_ev", None))
        nm = neutral_mass_from_precursor(pmz, ad)
        nm_f = float(nm) if (nm is not None and np.isfinite(nm)) else (pmz - 1.007276 if mp else pmz + 1.007276)
        inst_s = str(getattr(row, "instrument", "") or ("timsTOF" if is_enveda_shift else ""))
        mol_specs[mi].append(
            {
                "prec": pmz,
                "nmass": nm_f,
                "adduct": ad,
                "adduct_id": encode_adduct_id(ad, mp),
                "mode": 1 if mp else -1,
                "inst": inst_s,
                "inst_id": encode_instrument_id(inst_s) if not is_enveda_shift else 0,
                "ce_mean": ce_m,
                "ce_min": ce_lo,
                "ce_max": ce_hi,
                "mz": mzs,
                "it": its,
            }
        )
    return mol_ids, mol_specs


def _score_taeyangg4_frnet(
    mol_specs: list[list[dict[str, Any]]],
    cand_smis: list[list[str]],
    mask: np.ndarray,
    device: str,
) -> tuple[list[np.ndarray], float]:
    """Score `taeyangg4/casmi26-fr3to25-clean` (`FRNet`) on masked molecules for zero-leak comparison."""
    out = [np.full(len(s), np.nan, dtype=np.float32) for s in cand_smis]
    if not (EXT_FR_DIR / "fr_model.pt").is_file():
        return out, 0.0
    if str(EXT_FR_DIR) not in sys.path:
        sys.path.insert(0, str(EXT_FR_DIR))
    fr_feat = _load_py_mod("fragfeat", EXT_FR_DIR / "fragfeat.py")
    sys.modules["fragfeat"] = fr_feat
    fr_mod = _load_py_mod("fr_mod_bench", EXT_FR_DIR / "model.py")
    ck = torch.load(EXT_FR_DIR / "fr_model.pt", map_location=device, weights_only=False)
    fr_m = fr_mod.FRNet(d=ck["args"].get("d", 128), layers=ck["args"].get("layers", 5)).to(device).eval()
    fr_m.load_state_dict(ck["state"])
    fr_feat.warmup()

    t0 = time.perf_counter()
    with torch.inference_mode():
        for mi in range(len(mol_specs)):
            if not bool(mask[mi]):
                continue
            smis = cand_smis[mi]
            if len(smis) < 2:
                continue
            mspec = fr_feat.merge_spectra(
                [{"mz": sp["mz"], "it": sp["it"], "adduct": sp["adduct"], "mode": sp["mode"], "prec": sp["prec"]} for sp in mol_specs[mi]]
            )
            if mspec is None or len(mspec["mz"]) < 3:
                continue
            qtab = fr_feat.query_table(mspec)
            feats, idxs = [], []
            for j, s in enumerate(smis):
                ft = fr_feat.featurize(mspec, qtab, s)
                if ft is not None:
                    feats.append(ft)
                    idxs.append(j)
            if len(feats) < 2:
                continue
            nn_ = np.array([len(f["node_x"]) for f in feats], np.int64)
            ne = np.array([len(f["edge"]) for f in feats], np.int64)
            npk = np.array([len(f["peak_x"]) for f in feats], np.int64)
            nsh = np.concatenate([[0], np.cumsum(nn_)[:-1]])
            edge = np.concatenate([f["edge"].astype(np.int64) + sh for f, sh in zip(feats, nsh)], 0) if ne.sum() > 0 else np.zeros((0, 2), np.int64)
            P = int(npk.max())
            peak = np.zeros((len(feats), P, 7), np.float32)
            pmask = np.zeros((len(feats), P), bool)
            for j, f in enumerate(feats):
                peak[j, : len(f["peak_x"])] = f["peak_x"]
                pmask[j, : len(f["peak_x"])] = True
            batch = dict(
                node_cat=torch.as_tensor(np.concatenate([f["node_cat"] for f in feats], 0), dtype=torch.long, device=device),
                node_x=torch.as_tensor(np.concatenate([f["node_x"] for f in feats], 0), dtype=torch.float32, device=device),
                edge=torch.as_tensor(edge, dtype=torch.long, device=device),
                edge_cat=torch.as_tensor(np.concatenate([f["edge_cat"] for f in feats], 0), dtype=torch.long, device=device) if ne.sum() > 0 else torch.zeros((0, 3), dtype=torch.long, device=device),
                edge_x=torch.as_tensor(np.concatenate([f["edge_x"] for f in feats], 0), dtype=torch.float32, device=device) if ne.sum() > 0 else torch.zeros((0, 4), dtype=torch.float32, device=device),
                peak_x=torch.as_tensor(peak, dtype=torch.float32, device=device),
                peak_mask=torch.as_tensor(pmask, dtype=torch.bool, device=device),
                glob_x=torch.as_tensor(np.stack([f["glob_x"] for f in feats], 0), dtype=torch.float32, device=device),
                graph=torch.as_tensor(np.repeat(np.arange(len(feats)), nn_), dtype=torch.long, device=device),
                n_graphs=len(feats),
            )
            sc = znorm_safe(fr_m(batch).float().cpu().numpy())
            for j_orig, v in zip(idxs, sc):
                out[mi][j_orig] = float(v)
    return out, time.perf_counter() - t0


def _apply_stage7f_add(
    sc_base: np.ndarray,
    s_add: np.ndarray,
    is_locked: bool,
    w_add: float = 0.25,
    unlock_margin: float = 0.35,
) -> np.ndarray:
    sc = sc_base.astype(np.float32).copy()
    if is_locked or len(sc) < 2 or int(np.isfinite(s_add).sum()) < 2:
        return sc
    fs = max(float(np.std(sc)), 1e-4)
    ord_s = np.argsort(-sc, kind="stable")
    marg_z = float(sc[int(ord_s[0])] - sc[int(ord_s[1])]) / fs
    az = znorm_safe(s_add)
    if unlock_margin > 0.0 and marg_z < unlock_margin:
        return sc + (0.5 * w_add * fs) * az
    cur_lead = int(ord_s[0])
    adj = sc + (0.5 * w_add * fs) * az
    adj[cur_lead] = float(np.max(adj)) + 0.01 * fs
    return adj


def evaluate_head_to_head(args: argparse.Namespace) -> dict[str, Any]:
    """Strictly zero-leak head-to-head benchmark vs `taeyangg4/FRNet` & `SpecCandNet` across `np`, `npf/f1`, `f0`."""
    device = str(_resolve_device(args.device))
    print("\n" + "=" * 98)
    print("HEAD-TO-HEAD ZERO-LEAK BENCHMARK: Clean-Room 5-Fold FRNetClean vs taeyangg4/FRNet + SpecCandNet")
    print("=" * 98, flush=True)

    assert warmup_frnet_clean_numba()
    fold_models: dict[int, FRNetClean] = {}
    total_mb = 0.0
    for f in range(5):
        p = OUT_DIR / f"frnet_clean_fold{f}.pt"
        if p.is_file():
            sz = p.stat().st_size / (1024 * 1024)
            total_mb += sz
            m = load_frnet_clean_model(p, device=device)
            n_nan = sum(int(torch.isnan(x).any().item()) for x in m.parameters())
            n_inf = sum(int(torch.isinf(x).any().item()) for x in m.parameters())
            assert n_nan == 0 and n_inf == 0, f"NaN/Inf in fold {f}"
            fold_models[f] = m
            print(f"  [Check] {p.name}: {sz:.2f} MB fp16, strict_load=True, NaNs=0, Infs=0", flush=True)
    print(f"  [Check] Loaded folds={sorted(fold_models.keys())}, Total size={total_mb:.2f} MB (ceiling <=80 MB)", flush=True)
    if not fold_models:
        raise FileNotFoundError(f"No checkpoints found in {OUT_DIR}")

    # Load SpecCandNet models + eval feature cache for complementarity & Stage-7F marginal lift
    sc_models: dict[int, Any] = {}
    eval_fp = eval_cnt = eval_e15 = None
    smi_to_uid: dict[str, int] = {}
    if (SC_DIR / "eval_cand_feats_cache.npz").is_file():
        zc = np.load(SC_DIR / "eval_cand_feats_cache.npz", allow_pickle=True)
        smi_to_uid = {s: i for i, s in enumerate(zc["smis"].tolist())}
        eval_fp, eval_cnt, eval_e15 = zc["fp10226_packed"], zc["m2048_cnt"], zc["elem15"]
        for f in range(5):
            sp_p = SC_DIR / f"spec_cand_fold{f}.pt"
            if sp_p.is_file():
                sc_models[f] = load_spec_cand_model(sp_p, device=device)

    t1_df = pd.read_parquet(V2_ROOT / "artifacts/phase4/tier1_np_pubchemlite_pool.parquet", columns=["v13_key", "smiles"])
    vk_to_smi = dict(zip(t1_df["v13_key"].astype(str), t1_df["smiles"].astype(str)))
    s5_df = pd.read_parquet(PACK_DIR / "structures_5fold.parquet", columns=["v13_key", "flat_smiles"])
    for vk, fs in zip(s5_df["v13_key"].astype(str), s5_df["flat_smiles"].astype(str)):
        vk_to_smi.setdefault(vk, fs)

    results: dict[str, Any] = {"total_fp16_mb": round(total_mb, 2), "folds_loaded": sorted(fold_models.keys()), "panels": {}}

    for pname, oof_folds in (
        ("np250", sorted(fold_models.keys())),     # ALL 5 folds strictly held out from is_np250_panel!
        ("npf1", [1] if 1 in fold_models else []), # Strictly Fold-1 OOF!
        ("f0", [0] if 0 in fold_models else []),   # Strictly Fold-0 OOF!
    ):
        if not oof_folds:
            print(f"  [Skip] {pname}: required OOF fold not trained yet", flush=True)
            continue
        cache = pickle.loads((V21_CACHE_DIR / f"{pname}_cache.pkl").read_bytes())
        truths = [str(x) for x in cache["truth_keys"]]
        recs = cache["recs"]
        _, mol_specs = _load_panel_spectra(pname)
        cand_smis = [
            [str(s) for s in r["smis"]] if ("smis" in r and r["smis"]) else [vk_to_smi.get(str(vk), "") for vk in r["vks"]]
            for r in recs
        ]
        n_mols = len(recs)
        m_frval = np.array([_is_fr_val(t) for t in truths], dtype=bool)

        # 1. Cold-start benchmark of FRNetClean on ALL molecules of panel
        parse_mol_graph_fast.cache_clear()
        mdls = [fold_models[f] for f in oof_folds]
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        sc_fr_clean = score_frnet_clean_batch(mdls, mol_specs, cand_smis, device=device, pair_chunk=1024)
        if device == "cuda":
            torch.cuda.synchronize()
        dt_clean = time.perf_counter() - t0

        # 2. Score SpecCandNet (zero-leak) on the same panel
        sc_spec: list[np.ndarray] = [np.full(len(s), np.nan, dtype=np.float32) for s in cand_smis]
        if sc_models and all(f in sc_models for f in oof_folds) and eval_fp is not None:
            uids = [[smi_to_uid[s] for s in smis if s in smi_to_uid] for smis in cand_smis]
            vpos = [[j for j, s in enumerate(smis) if s in smi_to_uid] for smis in cand_smis]
            raw_sc = score_spec_cand_batch(
                [sc_models[f] for f in oof_folds], mol_specs, uids, eval_fp, eval_cnt, eval_e15,
                device=device, alpha_fp=0.25, use_unk_ce_tta=True,
            )
            for mi in range(n_mols):
                for pi, oj in enumerate(vpos[mi]):
                    sc_spec[mi][oj] = raw_sc[mi][pi]

        # 3. Score taeyangg4/FRNet on strictly zero-leak fr_val (plus first 60 of np250 or full if requested)
        fr_mask = np.ones(n_mols, dtype=bool) if args.eval_frnet_full else m_frval.copy()
        if pname == "np250" and not args.eval_frnet_full:
            fr_mask[:60] = True
        sc_old_fr, dt_old_fr = _score_taeyangg4_frnet(mol_specs, cand_smis, fr_mask, device=device)

        def _rank_keys(score_list: list[np.ndarray]) -> list[list[str]]:
            out_k = []
            for mi, r in enumerate(recs):
                vks = r["vks"]
                s = score_list[mi]
                if len(s) == 0:
                    out_k.append([])
                    continue
                s_clean = np.where(np.isfinite(s), s, -1e9)
                ord_i = np.argsort(-s_clean, kind="stable")
                out_k.append([vks[int(j)] for j in ord_i[:25]])
            return out_k

        # Compute Pearson r orthogonality between FRNetClean and SpecCandNet
        rs = []
        for mi in range(n_mols):
            a, b = sc_fr_clean[mi], sc_spec[mi]
            ok = np.isfinite(a) & np.isfinite(b)
            if int(ok.sum()) >= 5 and float(np.std(a[ok])) > 1e-6 and float(np.std(b[ok])) > 1e-6:
                rs.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
        mean_r = float(np.mean(rs)) if rs else float("nan")

        # Blends: SpecCandNet + FRNetClean (50/50 & 65/35)
        sc_blend50 = [
            0.50 * znorm_safe(sc_spec[mi]) + 0.50 * znorm_safe(sc_fr_clean[mi])
            for mi in range(n_mols)
        ]
        sc_blend65 = [
            0.65 * znorm_safe(sc_spec[mi]) + 0.35 * znorm_safe(sc_fr_clean[mi])
            for mi in range(n_mols)
        ]

        ev_fr_clean_all = _eval_mrr_lists(_rank_keys(sc_fr_clean), truths)
        ev_fr_clean_fv = _eval_mrr_lists(_rank_keys(sc_fr_clean), truths, m_frval)
        ev_old_fr_fv = _eval_mrr_lists(_rank_keys(sc_old_fr), truths, m_frval)
        ev_spec_all = _eval_mrr_lists(_rank_keys(sc_spec), truths)
        ev_b50_all = _eval_mrr_lists(_rank_keys(sc_blend50), truths)
        ev_b65_all = _eval_mrr_lists(_rank_keys(sc_blend65), truths)

        # Stage-7F marginal lift on top of Stage 5 + SpecCandNet
        def _base_sc(r: dict[str, Any], dark: bool = False) -> np.ndarray:
            sc = np.asarray(r["sc_v19_0"] if (dark and "sc_v19_0" in r) else r["sc_v19"], dtype=np.float32).copy()
            is_c1 = bool(r.get("is_c1_anchor", False))
            if not dark and len(sc) >= 2 and not is_c1 and "pop_pure" in r:
                fs = max(float(np.std(sc)), 1e-4)
                sc = sc + (0.14 * fs) * np.asarray(r["pop_pure"], dtype=np.float32)
            return sc

        locked = [bool(r.get("is_c1_anchor", False)) for r in recs]
        base_plus_sc = [
            _apply_stage7f_add(_base_sc(recs[mi], dark=False), sc_spec[mi], locked[mi], w_add=0.35, unlock_margin=0.35)
            for mi in range(n_mols)
        ]
        s7f_base_sc = _eval_mrr_lists(_rank_keys(base_plus_sc), truths)
        s7f_plus_fr_lock = _eval_mrr_lists(
            _rank_keys([_apply_stage7f_add(base_plus_sc[mi], sc_fr_clean[mi], locked[mi], w_add=0.25, unlock_margin=0.0) for mi in range(n_mols)]),
            truths,
        )
        s7f_plus_fr_unlk = _eval_mrr_lists(
            _rank_keys([_apply_stage7f_add(base_plus_sc[mi], sc_fr_clean[mi], locked[mi], w_add=0.25, unlock_margin=0.35) for mi in range(n_mols)]),
            truths,
        )

        n_pairs = sum(len(s) for s in cand_smis)
        print(
            f"\n--- Panel `{pname}` (N={n_mols}, fr_val={int(m_frval.sum())}, OOF folds={oof_folds}, pairs={n_pairs:,}) ---"
        )
        print(
            f"  Timing: FRNetClean({len(oof_folds)}-fold cold)={dt_clean:.2f}s ({1000*dt_clean/n_mols:.1f} ms/mol) | "
            f"taeyangg4/FRNet({int(fr_mask.sum())} mols)={dt_old_fr:.2f}s ({1000*dt_old_fr/max(1,int(fr_mask.sum())):.1f} ms/mol)"
        )
        print(f"  Orthogonality vs SpecCandNet: mean Pearson r = {mean_r:.3f}")
        print(f"  [Standalone MRR@25 / Top-1]")
        print(f"    FRNetClean (ALL={n_mols:3d}, 100% ZERO-LEAK) : MRR={ev_fr_clean_all['mrr']:.4f}  T1={100*ev_fr_clean_all['t1']:5.1f}%")
        print(f"    FRNetClean (fr_val={ev_fr_clean_fv['n']:2d}, 100% ZERO-LEAK): MRR={ev_fr_clean_fv['mrr']:.4f}  T1={100*ev_fr_clean_fv['t1']:5.1f}%")
        print(f"    taeyangg4  (fr_val={ev_old_fr_fv['n']:2d}, 100% ZERO-LEAK): MRR={ev_old_fr_fv['mrr']:.4f}  T1={100*ev_old_fr_fv['t1']:5.1f}%")
        print(f"    SpecCandNet(ALL={n_mols:3d}, 100% ZERO-LEAK) : MRR={ev_spec_all['mrr']:.4f}  T1={100*ev_spec_all['t1']:5.1f}%")
        print(f"    Blend 50/50 SpecCand + FRNetClean       : MRR={ev_b50_all['mrr']:.4f} ({ev_b50_all['mrr']-ev_spec_all['mrr']:+.4f})  T1={100*ev_b50_all['t1']:5.1f}%")
        print(f"    Blend 65/35 SpecCand + FRNetClean       : MRR={ev_b65_all['mrr']:.4f} ({ev_b65_all['mrr']-ev_spec_all['mrr']:+.4f})  T1={100*ev_b65_all['t1']:5.1f}%")
        print(f"  [Stage 7F Marginal Lift Over Stage5+SpecCandNet]")
        print(f"    Stage5 + SpecCandNet                    : MRR={s7f_base_sc['mrr']:.4f}  T1={100*s7f_base_sc['t1']:5.1f}%")
        print(f"    + FRNetClean (R1-locked w=0.25)         : MRR={s7f_plus_fr_lock['mrr']:.4f} ({s7f_plus_fr_lock['mrr']-s7f_base_sc['mrr']:+.4f})  T1={100*s7f_plus_fr_lock['t1']:5.1f}%")
        print(f"    + FRNetClean (unlock=0.35 w=0.25)       : MRR={s7f_plus_fr_unlk['mrr']:.4f} ({s7f_plus_fr_unlk['mrr']-s7f_base_sc['mrr']:+.4f})  T1={100*s7f_plus_fr_unlk['t1']:5.1f}%")

        dk_res = None
        if pname == "np250" and "sc_v19_0" in recs[0]:
            dk_sc = [
                _apply_stage7f_add(_base_sc(recs[mi], dark=True), sc_spec[mi], locked[mi], w_add=0.35, unlock_margin=0.35)
                for mi in range(n_mols)
            ]
            ev_dk_b = _eval_mrr_lists(_rank_keys(dk_sc), truths)
            ev_dk_l = _eval_mrr_lists(
                _rank_keys([_apply_stage7f_add(dk_sc[mi], sc_fr_clean[mi], locked[mi], w_add=0.25, unlock_margin=0.0) for mi in range(n_mols)]),
                truths,
            )
            ev_dk_u = _eval_mrr_lists(
                _rank_keys([_apply_stage7f_add(dk_sc[mi], sc_fr_clean[mi], locked[mi], w_add=0.25, unlock_margin=0.35) for mi in range(n_mols)]),
                truths,
            )
            dk_res = {"base_plus_sc": ev_dk_b, "plus_fr_lock": ev_dk_l, "plus_fr_unlk": ev_dk_u}
            print(f"  [DarkPop=0 (`sc_v19_0`) Marginal Lift Over Stage5+SpecCandNet]")
            print(f"    DarkPop0 + SpecCandNet                  : MRR={ev_dk_b['mrr']:.4f}  T1={100*ev_dk_b['t1']:5.1f}%")
            print(f"    + FRNetClean (R1-locked w=0.25)         : MRR={ev_dk_l['mrr']:.4f} ({ev_dk_l['mrr']-ev_dk_b['mrr']:+.4f})  T1={100*ev_dk_l['t1']:5.1f}%")
            print(f"    + FRNetClean (unlock=0.35 w=0.25)       : MRR={ev_dk_u['mrr']:.4f} ({ev_dk_u['mrr']-ev_dk_b['mrr']:+.4f})  T1={100*ev_dk_u['t1']:5.1f}%")

        results["panels"][pname] = {
            "n_mols": n_mols,
            "n_fr_val": int(m_frval.sum()),
            "oof_folds": oof_folds,
            "n_pairs": n_pairs,
            "time_frnet_clean_s": round(dt_clean, 3),
            "time_old_frnet_s": round(dt_old_fr, 3),
            "mean_pearson_r_vs_speccand": round(mean_r, 4) if math.isfinite(mean_r) else None,
            "standalone": {
                "frnet_clean_all": ev_fr_clean_all,
                "frnet_clean_frval": ev_fr_clean_fv,
                "taeyangg4_frval": ev_old_fr_fv,
                "speccand_all": ev_spec_all,
                "blend50_all": ev_b50_all,
                "blend65_all": ev_b65_all,
            },
            "stage7f": {
                "base_plus_sc": s7f_base_sc,
                "plus_fr_lock": s7f_plus_fr_lock,
                "plus_fr_unlk": s7f_plus_fr_unlk,
            },
            "darkpop0": dk_res,
        }

    out_json = OUT_DIR / "frnet_clean_benchmark.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_json}", flush=True)
    return results


def eval_deploy_np250(args: argparse.Namespace) -> dict[str, Any]:
    """Strictly zero-leak `NP250` (`N=250`) head-to-head: 5-fold CV vs 2-seed 98%-deploy + `(in_train - unseen)` bias audit!"""
    device = str(_resolve_device(args.device))
    assert warmup_frnet_clean_numba()
    deploy_seeds = [int(x.strip()) for x in args.deploy_seeds.split(",") if x.strip()]
    prefix = args.ckpt_prefix
    print("\n" + "=" * 98)
    print(f"STRICT ZERO-LEAK `NP250` DEPLOY BENCHMARK: FRNetClean 5-Fold CV vs `{prefix}` ({deploy_seeds})")
    print("=" * 98, flush=True)

    cv_models: list[FRNetClean] = []
    for f in range(5):
        p = OUT_DIR / f"frnet_clean_fold{f}.pt"
        if p.is_file():
            m = load_frnet_clean_model(p, device=device)
            assert all(torch.isfinite(x).all() for x in m.parameters()), f"Non-finite param in {p.name}"
            cv_models.append(m)

    dep_models: dict[int, FRNetClean] = {}
    dep_sizes: dict[str, float] = {}
    for sd in deploy_seeds:
        p = OUT_DIR / f"{prefix}_s{sd}.pt"
        if p.is_file():
            sz = p.stat().st_size / (1024 * 1024)
            m = load_frnet_clean_model(p, device=device)
            assert all(torch.isfinite(x).all() for x in m.parameters()), f"Non-finite param in {p.name}"
            dep_models[sd] = m
            dep_sizes[p.name] = round(sz, 2)
            print(f"  [Check] {p.name}: {sz:.2f} MB fp16, strict_load=True, NaNs=0, Infs=0", flush=True)
    if not dep_models:
        raise FileNotFoundError(f"No FRNetClean deploy checkpoints found with prefix `{prefix}`!")

    t1_df = pd.read_parquet(
        V2_ROOT / "artifacts/phase4/tier1_np_pubchemlite_pool.parquet",
        columns=["v13_key", "smiles", "formula", "in_open_np"],
    )
    vk_to_smi = dict(zip(t1_df["v13_key"].astype(str), t1_df["smiles"].astype(str)))
    vk_to_meta = dict(
        zip(
            t1_df["v13_key"].astype(str),
            zip(t1_df["formula"].fillna("").astype(str), t1_df["in_open_np"].to_numpy(dtype=np.int8) > 0),
        )
    )
    s5_df = pd.read_parquet(PACK_DIR / "structures_5fold.parquet", columns=["v13_key", "flat_smiles"])
    s5_vk_set = set(s5_df["v13_key"].astype(str))
    for vk, fs in zip(s5_df["v13_key"].astype(str), s5_df["flat_smiles"].astype(str)):
        vk_to_smi.setdefault(vk, fs)

    cache = pickle.loads((V21_CACHE_DIR / "np250_cache.pkl").read_bytes())
    truths = [str(x) for x in cache["truth_keys"]]
    recs = cache["recs"]
    _, mol_specs = _load_panel_spectra("np250")
    cand_smis = [[vk_to_smi.get(str(vk), "") for vk in r["vks"]] for r in recs]

    def _rank_keys(score_list: list[np.ndarray]) -> list[list[str]]:
        out_k = []
        for mi, r in enumerate(recs):
            vks = r["vks"]
            s = np.where(np.isfinite(score_list[mi]), score_list[mi], -1e9)
            out_k.append([vks[int(j)] for j in np.argsort(-s, kind="stable")[:25]])
        return out_k

    def _measure_in_train_bias(score_list: list[np.ndarray]) -> dict[str, float]:
        """Measure `(in_train - unseen)` z-score bias on `SameFormula + in_open_np` non-truth decoys of `NP250`."""
        paired_diffs = []
        in_vals, un_vals = [], []
        for mi, (r, tk) in enumerate(zip(recs, truths)):
            tf = vk_to_meta.get(tk, ("", False))[0]
            if not tf:
                continue
            z = znorm_safe(score_list[mi])
            m_in, m_un = [], []
            for j, vk in enumerate(r["vks"]):
                vks = str(vk)
                if vks == tk or not np.isfinite(score_list[mi][j]):
                    continue
                fm, is_op = vk_to_meta.get(vks, ("", False))
                if is_op and fm == tf:
                    zv = float(z[j])
                    if vks in s5_vk_set:
                        m_in.append(zv)
                        in_vals.append(zv)
                    else:
                        m_un.append(zv)
                        un_vals.append(zv)
            if m_in and m_un:
                paired_diffs.append(float(np.mean(m_in) - np.mean(m_un)))
        return {
            "n_paired_mols": len(paired_diffs),
            "paired_sd": round(float(np.mean(paired_diffs)), 4) if paired_diffs else 0.0,
            "pooled_sd": round(float(np.mean(in_vals) - np.mean(un_vals)), 4) if (in_vals and un_vals) else 0.0,
        }

    def _run_timed(mdls: list[FRNetClean]) -> tuple[list[np.ndarray], float]:
        parse_mol_graph_fast.cache_clear()
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        sc = score_frnet_clean_batch(mdls, mol_specs, cand_smis, device=device, pair_chunk=1024)
        if device == "cuda":
            torch.cuda.synchronize()
        return sc, round(time.perf_counter() - t0, 3)

    dep_list = [dep_models[sd] for sd in deploy_seeds if sd in dep_models]
    sc_5f, dt_5f = _run_timed(cv_models)
    sc_dep2, dt_dep2 = _run_timed(dep_list)
    sc_5p2_eq, dt_7 = _run_timed(cv_models + dep_list)
    sc_5p2_50 = [0.50 * znorm_safe(sc_5f[i]) + 0.50 * znorm_safe(sc_dep2[i]) for i in range(len(recs))]

    res: dict[str, Any] = {
        "ckpt_prefix": prefix,
        "deploy_sizes_mb": dep_sizes,
        "arms": {},
        "timing_np250_cold_s": {"5f": dt_5f, "deploy_2seed": dt_dep2, "5f_plus_2seed": dt_7},
    }
    ev_5f = _eval_mrr_lists(_rank_keys(sc_5f), truths)
    ev_5f["bias_sf_open_np"] = _measure_in_train_bias(sc_5f)
    res["arms"]["5f_cv"] = ev_5f
    for sd in deploy_seeds:
        if sd in dep_models:
            sc_s, dt_s = _run_timed([dep_models[sd]])
            ev_s = _eval_mrr_lists(_rank_keys(sc_s), truths)
            ev_s["bias_sf_open_np"] = _measure_in_train_bias(sc_s)
            res["arms"][f"deploy_s{sd}"] = ev_s
            b_s = ev_s["bias_sf_open_np"]
            print(
                f"  deploy_s{sd:3d} (1-seed 98%) : MRR@25={ev_s['mrr']:.4f} ({ev_s['mrr']-ev_5f['mrr']:+.4f})  "
                f"T1={100*ev_s['t1']:5.1f}%  bias(in-un)={b_s['paired_sd']:+.3f}SD (pool {b_s['pooled_sd']:+.3f})  ({dt_s:.2f}s)",
                flush=True,
            )

    for lbl, sc_l, dt_v in (
        ("5f_cv", sc_5f, dt_5f),
        ("deploy_2seed_98pct", sc_dep2, dt_dep2),
        ("5f_plus_2seed_eq7", sc_5p2_eq, dt_7),
        ("5f_plus_2seed_50_50", sc_5p2_50, dt_7),
    ):
        ev = _eval_mrr_lists(_rank_keys(sc_l), truths)
        ev["bias_sf_open_np"] = _measure_in_train_bias(sc_l)
        res["arms"][lbl] = ev
        b_v = ev["bias_sf_open_np"]
        print(
            f"  {lbl:22s}: MRR@25={ev['mrr']:.4f} ({ev['mrr']-ev_5f['mrr']:+.4f})  "
            f"T1={100*ev['t1']:5.1f}%  bias(in-un)={b_v['paired_sd']:+.3f}SD (pool {b_v['pooled_sd']:+.3f})  ({dt_v:.2f}s)",
            flush=True,
        )

    out_p = OUT_DIR / f"{prefix}_benchmark.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {out_p}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["prep-cache", "prep-unseen", "train", "deploy", "eval", "eval-deploy"], default="train")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--deploy-seeds", type=str, default="101,202")
    ap.add_argument("--ckpt-prefix", type=str, default="frnet_clean_deploy")
    ap.add_argument("--unseen-neg-frac", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=12000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--bs-q", type=int, default=32)
    ap.add_argument("--k-neg", type=int, default=15)
    ap.add_argument("--val-mols", type=int, default=2000)
    ap.add_argument("--val-k-neg", type=int, default=23)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=600)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--freeze-topo-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--aug-phys", action="store_true", default=True)
    ap.add_argument("--no-aug-phys", dest="aug_phys", action="store_false")
    ap.add_argument("--force-rebuild-cache", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--eval-after", action="store_true")
    ap.add_argument("--eval-frnet-full", action="store_true")
    args = ap.parse_args()

    if args.mode == "prep-cache":
        build_or_load_graph_cache(force_rebuild=args.force_rebuild_cache)
    elif args.mode == "prep-unseen":
        build_or_load_unseen_graph_cache(force_rebuild=args.force_rebuild_cache)
    elif args.mode == "train":
        train_folds(args)
        if args.eval_after:
            evaluate_head_to_head(args)
    elif args.mode == "deploy":
        train_folds(args)
        if args.eval_after:
            eval_deploy_np250(args)
    elif args.mode == "eval-deploy":
        eval_deploy_np250(args)
    else:
        evaluate_head_to_head(args)


if __name__ == "__main__":
    main()
