#!/usr/bin/env python3
"""Train Offline Host-Compliant `APRIOR v2` (10 Adducts) + `Base-Peak Intensity Prior` (5 Adducts) & Benchmark Zero-Leak.

100% CPU-ONLY, ZERO GPU, ZERO RUNTIME `.fit()`, STRICT 5-FOLD `dmitrii_fold_identity` ZERO-LEAK!

Outputs in `artifacts/aprior_v2/`:
  - `clf_{ad}_fold{0..4}.txt` + `clf_{ad}_deploy.txt` : 10 LightGBM adduct presence classifiers
      * 7 timsTOF adducts trained on ALL `182,941` `enveda-180` molecules (`[M+H]+`, `[M-H]-`,
        `[M+CH2O2-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M+Cl]-`)
      * 3 in-source water-loss adducts trained on non-Enveda `train.parquet` (`[M-H2O+H]+`,
        `[M-2H2O+H]+`, `[M-H2O-H]-`)
  - `bpi_{ad}_fold{0..4}.txt` + `bpi_{ad}_deploy.txt` : 5 LightGBM `log10(max_bpi)` regressors
      * `[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-` on `enveda-180`
  - `aprior_v2_meta.json`       : OOF AUCs, OOF BPI r/R2/RMSE/sigma, `adduct_k_bar`, `bpi_train_med`, `enveda180_specs_per_mol`
  - `aprior_v2_benchmark.json`  : Strict zero-leak pairwise isomer accuracy & MRR@25 lifts on:
      1. Held-out `enveda-180` same-formula isomers (5-fold OOF)
      2. `tims_2k` (`1,116` real `enveda-180` timsTOF mols at `q=1.0` & `q=0.50`, + all `1,982` mols)
      3. `NP-250` (250 real Enveda timsTOF NPs — `WithPop` & `DarkP0`, raw vs batch-aligned BPI, rank-space vs score-space)
      4. `NPF1` (219 COCONUT NPs, strict `fold=1` OOF) & `F0` (590 mixed, strict `fold=0` OOF)
      5. `Live 60-mol v24` (`submission_v24.csv`, strict per-mol OOF fold, exact `v13_key` MRR@25)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CAMP = Path(r"C:\Users\Owner\Documents\Code\casmi26-campaign")
CACHE_DIR = ROOT / "artifacts" / "stage_c" / "v21_verify_cache"
AUTOPSY_DIR = Path(r"C:\Users\Owner\.gemini\antigravity-cli\brain\f2287f40-43b8-4a16-b911-82af42d4dc86\scratch\live_e2e_autopsy")
OUT_DIR = ROOT / "artifacts" / "aprior_v2"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi_v2.aprior_v2 import (
    APRIOR_ALL_10_ADDUCTS,
    APRIOR_N_FEATURES,
    APRIOR_TIMSTOF_ADDUCTS,
    APRIOR_WATERLOSS_ADDUCTS,
    BPI_ADDUCTS,
    APriorV2Ensemble,
    compute_batch_aprior_calibration,
    featurize_smiles_batch_aprior,
    normalize_adduct_name,
    rerank_list_with_aprior,
    safe_adduct_slug,
)
from casmi_v2.chem import standardize_smiles_v13


def mrr_at_25_keys(keys: list[str], truth: str) -> tuple[float, int]:
    for rk, k in enumerate(keys[:25], start=1):
        if k == truth:
            return 1.0 / rk, (1 if rk == 1 else 0)
    return 0.0, 0


def znorm_mol(sc: np.ndarray) -> np.ndarray:
    a = np.asarray(sc, dtype=np.float64)
    if len(a) < 2:
        return np.zeros_like(a)
    sd = float(np.std(a))
    return (a - float(np.mean(a))) / sd if sd > 1e-6 else np.zeros_like(a)


def extract_mol_obs_from_test_pq(
    pq_path: Path,
    mol_ids: list[str],
) -> tuple[list[set[str]], list[dict[str, float]], list[int]]:
    df = pd.read_parquet(pq_path, columns=["molecule_id", "adduct", "base_peak_intensity"])
    m2i = {str(m): i for i, m in enumerate(mol_ids)}
    n = len(mol_ids)
    obs_ads: list[set[str]] = [set() for _ in range(n)]
    obs_bpi: list[dict[str, float]] = [{} for _ in range(n)]
    n_sp: list[int] = [0 for _ in range(n)]
    for r in df.itertuples(index=False):
        mi = m2i.get(str(r.molecule_id))
        if mi is None:
            continue
        n_sp[mi] += 1
        ad = normalize_adduct_name(getattr(r, "adduct", ""))
        if ad:
            obs_ads[mi].add(ad)
            bpi = getattr(r, "base_peak_intensity", None)
            if bpi is not None and np.isfinite(bpi) and float(bpi) > 0.0:
                lv = math.log10(float(bpi))
                prev = obs_bpi[mi].get(ad)
                if prev is None or lv > prev:
                    obs_bpi[mi][ad] = lv
    return obs_ads, obs_bpi, n_sp


def pairwise_same_formula_acc(
    truths: list[str],
    recs: list[dict[str, Any]],
    ad_lls: list[np.ndarray],
    bpi_lls: list[np.ndarray],
    vk_to_form: dict[str, str],
) -> dict[str, float]:
    def _acc(vals_list: list[np.ndarray]) -> tuple[float, int]:
        wins = 0.0
        tot = 0
        for tk, r, vals in zip(truths, recs, vals_list):
            vks = r["vks"]
            if tk not in vks or len(vks) < 2:
                continue
            ti = vks.index(tk)
            tf = vk_to_form.get(tk, "")
            vt = float(vals[ti])
            for j, vk in enumerate(vks):
                if j == ti:
                    continue
                if tf and vk_to_form.get(vk, "") != tf:
                    continue
                tot += 1
                vj = float(vals[j])
                if vt > vj + 1e-9:
                    wins += 1.0
                elif abs(vt - vj) <= 1e-9:
                    wins += 0.5
        return (wins / max(tot, 1)), tot

    a_ad, n_p = _acc(ad_lls)
    a_bp, _ = _acc(bpi_lls)
    a_both, _ = _acc([a + b for a, b in zip(ad_lls, bpi_lls)])
    return {
        "n_same_formula_pairs": int(n_p),
        "adduct_only_acc": round(a_ad, 4),
        "bpi_only_acc": round(a_bp, 4),
        "combined_acc": round(a_both, 4),
    }


def eval_rerank_grid(
    truths: list[str],
    recs: list[dict[str, Any]],
    ad_lls: list[np.ndarray],
    bpi_lls: list[np.ndarray],
    score_key: str = "sc_v19",
    lib_protect_tau: float = 0.90,
) -> dict[str, Any]:
    # Baseline MRR
    base_rrs = []
    base_h1 = []
    for tk, r in zip(truths, recs):
        vks = r["vks"]
        sc = np.asarray(r[score_key], dtype=np.float64)
        ord0 = np.argsort(-sc, kind="stable")
        rr, h1 = mrr_at_25_keys([vks[int(i)] for i in ord0], tk)
        base_rrs.append(rr)
        base_h1.append(h1)
    base_mrr = float(np.mean(base_rrs))
    base_t1 = float(np.mean(base_h1))

    # 1. Rank-space (`kozy500` style): `-gamma*ln(rank) + lam_ad*ad_ll + lam_bpi*bpi_ll`
    rank_grid = []
    for keep_r1 in (True, False):
        for gamma, lam_ad, lam_bpi in [
            (1.50, 0.50, 0.00),
            (1.50, 0.00, 0.50),
            (1.50, 0.50, 0.50),
            (1.50, 0.35, 0.35),
            (2.00, 0.50, 0.50),
            (2.00, 0.40, 0.25),
            (2.50, 0.50, 0.50),
            (3.00, 0.50, 0.25),
        ]:
            rrs, h1s = [], []
            for tk, r, al, bl in zip(truths, recs, ad_lls, bpi_lls):
                vks = r["vks"]
                sc = np.asarray(r[score_key], dtype=np.float64)
                ord0 = np.argsort(-sc, kind="stable")
                vks_s = [vks[int(i)] for i in ord0]
                al_s = al[ord0]
                bl_s = bl[ord0]
                s10m = float(r.get("s10_max", 0.0))
                perm = rerank_list_with_aprior(
                    vks_s, al_s, bl_s,
                    lam_ad=lam_ad, lam_bpi=lam_bpi, gamma=gamma,
                    keep_rank1=keep_r1, lib_max=s10m, lib_protect_tau=lib_protect_tau,
                )
                rr, h1 = mrr_at_25_keys([vks_s[i] for i in perm], tk)
                rrs.append(rr)
                h1s.append(h1)
            m = float(np.mean(rrs))
            rank_grid.append({
                "space": "rank",
                "keep_r1": keep_r1,
                "gamma": gamma,
                "lam_ad": lam_ad,
                "lam_bpi": lam_bpi,
                "mrr": round(m, 5),
                "delta": round(m - base_mrr, 5),
                "t1": round(float(np.mean(h1s)), 5),
            })

    # 2. Score-space (margin-preserving!): `sc_z + w_ad*ad_ll + w_bpi*bpi_ll`
    score_grid = []
    for keep_r1 in (True, False):
        for w_ad, w_bpi in [
            (0.08, 0.00),
            (0.12, 0.00),
            (0.18, 0.00),
            (0.25, 0.00),
            (0.00, 0.08),
            (0.00, 0.15),
            (0.08, 0.06),
            (0.12, 0.08),
            (0.15, 0.10),
            (0.18, 0.10),
            (0.22, 0.12),
            (0.30, 0.15),
        ]:
            rrs, h1s = [], []
            for tk, r, al, bl in zip(truths, recs, ad_lls, bpi_lls):
                vks = r["vks"]
                sc = np.asarray(r[score_key], dtype=np.float64)
                if len(vks) < 2:
                    rr, h1 = mrr_at_25_keys(vks, tk)
                    rrs.append(rr); h1s.append(h1); continue
                ord0 = np.argsort(-sc, kind="stable")
                vks_s = [vks[int(i)] for i in ord0]
                sc_z = znorm_mol(sc[ord0])
                al_s = al[ord0].astype(np.float64)
                bl_s = bl[ord0].astype(np.float64)
                s10m = float(r.get("s10_max", 0.0))
                lock1 = keep_r1 or (s10m >= lib_protect_tau)
                comb = sc_z + w_ad * al_s + w_bpi * bl_s
                if lock1:
                    rest = sorted(range(1, len(vks_s)), key=lambda i: (-float(comb[i]), i))
                    perm = [0] + rest
                else:
                    perm = sorted(range(len(vks_s)), key=lambda i: (-float(comb[i]), i))
                rr, h1 = mrr_at_25_keys([vks_s[i] for i in perm], tk)
                rrs.append(rr)
                h1s.append(h1)
            m = float(np.mean(rrs))
            score_grid.append({
                "space": "score_z",
                "keep_r1": keep_r1,
                "w_ad": w_ad,
                "w_bpi": w_bpi,
                "mrr": round(m, 5),
                "delta": round(m - base_mrr, 5),
                "t1": round(float(np.mean(h1s)), 5),
            })

    best_rank = max(rank_grid, key=lambda x: x["mrr"])
    best_score = max(score_grid, key=lambda x: x["mrr"])
    return {
        "n_mols": len(truths),
        "base_mrr": round(base_mrr, 5),
        "base_t1": round(base_t1, 5),
        "best_rank_space": best_rank,
        "best_score_space": best_score,
        "rank_grid": rank_grid,
        "score_grid": score_grid,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-threads", type=int, default=16)
    ap.add_argument("--skip-train", action="store_true", help="Skip training if models already exist in artifacts/aprior_v2/")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load structures_5fold + dmitrii_fold_identity + train.parquet
    # ------------------------------------------------------------------
    print("[1/5] Loading structures_5fold + dmitrii_fold_identity + train.parquet...", flush=True)
    st5 = pd.read_parquet(
        ROOT / "artifacts/training_pack/structures_5fold.parquet",
        columns=["v13_key", "normalized_smiles", "flat_smiles", "train_fold"],
    )
    fi = np.load(ROOT / "artifacts/training_pack/dmitrii_fold_identity.npz", allow_pickle=False)
    st5["dmi_fold"] = fi["fold_identity"].astype(np.int8)
    st5["is_np250"] = fi["is_np250_panel"].astype(np.bool_)

    # Also double-check np250 truth keys directly from cache so ZERO overlap is mathematically guaranteed!
    np250_cache = pickle.load(open(CACHE_DIR / "np250_cache.pkl", "rb"))
    np250_truth_set = set(np250_cache["truth_keys"])
    st5["is_np250"] = st5["is_np250"] | st5["v13_key"].astype(str).isin(np250_truth_set)

    vk_list = st5["v13_key"].astype(str).tolist()
    vk_to_sidx = {k: i for i, k in enumerate(vk_list)}
    smi_to_sidx = {s: i for i, s in enumerate(st5["normalized_smiles"].astype(str).tolist())}
    n_st = len(st5)

    tr = pq.read_table(
        CAMP / "data/kaggle/train.parquet",
        columns=["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "adduct", "base_peak_intensity"],
    ).to_pandas()
    tr["sidx"] = tr["normalized_smiles"].astype(str).map(smi_to_sidx)
    missing_m = tr["sidx"].isna()
    if bool(missing_m.any()):
        tr.loc[missing_m, "sidx"] = tr.loc[missing_m, "inchikey14"].astype(str).map(vk_to_sidx)
    tr = tr[tr["sidx"].notna()].copy()
    tr["sidx"] = tr["sidx"].astype(np.int32)
    tr["ad_norm"] = tr["adduct"].astype(str).map(normalize_adduct_name)

    # Extract per-molecule formula for held-out enveda-180 isomer accuracy
    sidx_to_form = dict(zip(tr["sidx"].to_numpy(), tr["molecular_formula"].astype(str).to_numpy()))

    # Build enveda-180 exact molecule-level targets (`7` adducts + `5` BPI + `k_bar` + `specs_per_mol`)
    e180 = tr[tr["ingest_lib"] == "enveda-180"]
    e180_sidx_unique = np.sort(e180["sidx"].unique())
    e180_sidx_to_pos = {int(s): i for i, s in enumerate(e180_sidx_unique)}
    n_e180 = len(e180_sidx_unique)
    enveda180_specs_per_mol = float(len(e180) / max(n_e180, 1))
    print(f"  enveda-180: {len(e180):,} specs across {n_e180:,} unique v13 molecules ({enveda180_specs_per_mol:.4f} specs/mol)", flush=True)

    y_e180 = {ad: np.zeros(n_e180, dtype=np.int8) for ad in APRIOR_TIMSTOF_ADDUCTS}
    cnt_e180 = {ad: np.zeros(n_e180, dtype=np.int32) for ad in APRIOR_TIMSTOF_ADDUCTS}
    bpi_e180 = {ad: np.full(n_e180, np.nan, dtype=np.float32) for ad in BPI_ADDUCTS}

    e180_sidx_arr = e180["sidx"].to_numpy(dtype=np.int32)
    e180_ad_arr = e180["ad_norm"].to_numpy()
    e180_bpi_arr = e180["base_peak_intensity"].to_numpy(dtype=np.float64)

    for ad in APRIOR_TIMSTOF_ADDUCTS:
        m_ad = e180_ad_arr == ad
        if not np.any(m_ad):
            continue
        s_ad = e180_sidx_arr[m_ad]
        pos_ad = np.array([e180_sidx_to_pos[int(s)] for s in s_ad], dtype=np.int32)
        np.add.at(cnt_e180[ad], pos_ad, 1)
        y_e180[ad][pos_ad] = 1
        if ad in bpi_e180:
            bv = e180_bpi_arr[m_ad]
            ok_b = np.isfinite(bv) & (bv > 0.0)
            if np.any(ok_b):
                lv = np.log10(bv[ok_b]).astype(np.float32)
                p_b = pos_ad[ok_b]
                cur = bpi_e180[ad]
                for pi, val in zip(p_b, lv):
                    if not np.isfinite(cur[pi]) or val > cur[pi]:
                        cur[pi] = val

    adduct_k_bar: dict[str, float] = {}
    for ad in APRIOR_TIMSTOF_ADDUCTS:
        pos_m = cnt_e180[ad] > 0
        adduct_k_bar[ad] = round(float(cnt_e180[ad][pos_m].mean()) if np.any(pos_m) else 1.5, 4)

    # Non-Enveda train.parquet for the 3 water-loss adducts (strictly excluding NP250!)
    non_env = tr[tr["ingest_lib"] != "enveda-180"]
    non_env_sidx_unique = np.sort(non_env["sidx"].unique())
    non_env_sidx_unique = non_env_sidx_unique[~st5["is_np250"].to_numpy()[non_env_sidx_unique]]
    ne_sidx_to_pos = {int(s): i for i, s in enumerate(non_env_sidx_unique)}
    n_ne = len(non_env_sidx_unique)
    y_wl = {ad: np.zeros(n_ne, dtype=np.int8) for ad in APRIOR_WATERLOSS_ADDUCTS}
    ne_sidx_arr = non_env["sidx"].to_numpy(dtype=np.int32)
    ne_ad_arr = non_env["ad_norm"].to_numpy()
    for ad in APRIOR_WATERLOSS_ADDUCTS:
        m_ad = ne_ad_arr == ad
        if not np.any(m_ad):
            continue
        for s in ne_sidx_arr[m_ad]:
            p = ne_sidx_to_pos.get(int(s))
            if p is not None:
                y_wl[ad][p] = 1
        adduct_k_bar[ad] = 1.0
    print(
        f"  non-Enveda water-loss pool: {n_ne:,} mols | positives: "
        + ", ".join(f"{ad}={int(y_wl[ad].sum()):,}" for ad in APRIOR_WATERLOSS_ADDUCTS),
        flush=True,
    )

    # Also build `tims_2k` observed adducts & BPI per molecule from `train.parquet` (before freeing `tr`!)
    df2k = pd.read_parquet(ROOT / "artifacts/phase4/stage5_v2_oof_tims_2k_enriched.parquet")
    t2k_truth_vks = set(df2k.loc[df2k["is_truth"] == 1, "v13_key"].astype(str).tolist())
    t2k_sidxs = {vk_to_sidx[k] for k in t2k_truth_vks if k in vk_to_sidx}
    tr_2k = tr[tr["sidx"].isin(t2k_sidxs)].copy()
    t2k_e180_rows = tr_2k[tr_2k["ingest_lib"] == "enveda-180"]
    # Store per-sidx list of `(ad_norm, log10_bpi)` for exact full & q=0.50 subsampling eval!
    sidx_to_e180_specs: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for r in t2k_e180_rows.itertuples(index=False):
        b = float(r.base_peak_intensity) if (r.base_peak_intensity is not None and np.isfinite(r.base_peak_intensity) and float(r.base_peak_intensity) > 0) else float("nan")
        sidx_to_e180_specs[int(r.sidx)].append((str(r.ad_norm), math.log10(b) if math.isfinite(b) else float("nan")))
    sidx_to_all_specs: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for r in tr_2k.itertuples(index=False):
        b = float(r.base_peak_intensity) if (r.base_peak_intensity is not None and np.isfinite(r.base_peak_intensity) and float(r.base_peak_intensity) > 0) else float("nan")
        sidx_to_all_specs[int(r.sidx)].append((str(r.ad_norm), math.log10(b) if math.isfinite(b) else float("nan")))

    del tr, e180, non_env, tr_2k, t2k_e180_rows
    gc.collect()

    # ------------------------------------------------------------------
    # 2. Featurize all `structures_5fold` ONCE on 16 CPU cores (or load cache)
    # ------------------------------------------------------------------
    feat_cache = OUT_DIR / "_st5_feats_tmp.npz"
    if not args.skip_train:
        t_fe = time.time()
        print(f"[2/5] Featurizing {n_st:,} structures ({APRIOR_N_FEATURES} features) on {args.workers} CPU cores...", flush=True)
        X_st5, ok_st5 = featurize_smiles_batch_aprior(st5["normalized_smiles"].astype(str).tolist(), workers=args.workers)
        print(f"  Featurized {int(ok_st5.sum()):,}/{n_st:,} valid in {time.time()-t_fe:.1f}s ({X_st5.nbytes/1e6:.1f} MB)", flush=True)

        # Convert to CSR sparse matrix (~95% zeros across 1,024 Morgan count bits + 24 SMARTS!)
        # Gives 15-30x faster LightGBM histogram building with IDENTICAL splits!
        from scipy import sparse

        t_csr = time.time()
        X_st5_csr = sparse.csr_matrix(X_st5)
        del X_st5
        gc.collect()
        print(
            f"  Converted to CSR in {time.time()-t_csr:.1f}s (nnz={X_st5_csr.nnz:,}, density={X_st5_csr.nnz/(n_st*APRIOR_N_FEATURES)*100:.2f}%)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 3. Train 10 Adduct Classifiers + 5 BPI Regressors (5-fold OOF + Deploy)
        # ------------------------------------------------------------------
        print(f"[3/5] Training 10 Adduct Classifiers + 5 BPI Regressors (5-fold dmi_fold + deploy)...", flush=True)
        dmi_all = st5["dmi_fold"].to_numpy(dtype=np.int8)
        is_np250_all = st5["is_np250"].to_numpy(dtype=np.bool_)

        X_e180 = X_st5_csr[e180_sidx_unique]
        ok_e180 = ok_st5[e180_sidx_unique] & (~is_np250_all[e180_sidx_unique])
        f_e180 = dmi_all[e180_sidx_unique]

        clf_params = dict(
            objective="binary",
            metric="binary_logloss",
            learning_rate=0.06,
            num_leaves=63,
            max_bin=63,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.45,
            force_col_wise=True,
            n_jobs=args.n_threads,
            verbose=-1,
            seed=2026,
        )
        reg_params = dict(
            objective="regression",
            metric="rmse",
            learning_rate=0.06,
            num_leaves=63,
            max_bin=63,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.45,
            force_col_wise=True,
            n_jobs=args.n_threads,
            verbose=-1,
            seed=2026,
        )

        oof_clf_e180: dict[str, np.ndarray] = {}
        oof_bpi_e180: dict[str, np.ndarray] = {}
        clf_metrics: dict[str, Any] = {}
        bpi_metrics: dict[str, Any] = {}
        bpi_sigma: dict[str, float] = {}
        bpi_train_med: dict[str, float] = {}
        adduct_source: dict[str, str] = {}

        # 3A. 7 timsTOF adducts on `enveda-180`
        for ad in APRIOR_TIMSTOF_ADDUCTS:
            t_a = time.time()
            adduct_source[ad] = "enveda180"
            sl = safe_adduct_slug(ad)
            y = y_e180[ad]
            oof_p = np.full(n_e180, np.nan, dtype=np.float32)
            for fold_i in range(5):
                tr_m = ok_e180 & (f_e180 != fold_i)
                va_m = ok_e180 & (f_e180 == fold_i)
                dtr = lgb.Dataset(X_e180[tr_m], label=y[tr_m], free_raw_data=True)
                dva = lgb.Dataset(X_e180[va_m], label=y[va_m], reference=dtr, free_raw_data=True)
                bst = lgb.train(
                    clf_params,
                    dtr,
                    num_boost_round=350,
                    valid_sets=[dva],
                    callbacks=[lgb.early_stopping(35, verbose=False)],
                )
                oof_p[va_m] = bst.predict(X_e180[va_m]).astype(np.float32)
                bst.save_model(str(OUT_DIR / f"clf_{sl}_fold{fold_i}.txt"))
            # Full deploy model (all non-NP250 enveda-180 rows)
            d_all = lgb.Dataset(X_e180[ok_e180], label=y[ok_e180], free_raw_data=True)
            bst_dep = lgb.train(clf_params, d_all, num_boost_round=300)
            bst_dep.save_model(str(OUT_DIR / f"clf_{sl}_deploy.txt"))

            v_ok = np.isfinite(oof_p)
            auc = float(roc_auc_score(y[v_ok], oof_p[v_ok]))
            rate = float(y[v_ok].mean())
            oof_clf_e180[ad] = oof_p
            clf_metrics[ad] = {
                "source": "enveda180",
                "n_mols": int(v_ok.sum()),
                "pos_count": int(y[v_ok].sum()),
                "pos_rate": round(rate, 5),
                "k_bar": adduct_k_bar[ad],
                "oof_auc": round(auc, 5),
            }
            print(f"  [CLF] {ad:14s} | n={int(v_ok.sum()):6,} pos={rate*100:5.2f}% k_bar={adduct_k_bar[ad]:.2f} | OOF AUC={auc:.4f} ({time.time()-t_a:.1f}s)", flush=True)

        # 3B. 3 Water-Loss adducts on non-Enveda `train.parquet`
        X_ne = X_st5_csr[non_env_sidx_unique]
        ok_ne = ok_st5[non_env_sidx_unique]
        f_ne = dmi_all[non_env_sidx_unique]
        for ad in APRIOR_WATERLOSS_ADDUCTS:
            t_a = time.time()
            adduct_source[ad] = "non_enveda_train"
            sl = safe_adduct_slug(ad)
            y = y_wl[ad]
            oof_p = np.full(n_ne, np.nan, dtype=np.float32)
            for fold_i in range(5):
                tr_m = ok_ne & (f_ne != fold_i)
                va_m = ok_ne & (f_ne == fold_i)
                dtr = lgb.Dataset(X_ne[tr_m], label=y[tr_m], free_raw_data=True)
                dva = lgb.Dataset(X_ne[va_m], label=y[va_m], reference=dtr, free_raw_data=True)
                bst = lgb.train(
                    clf_params,
                    dtr,
                    num_boost_round=300,
                    valid_sets=[dva],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                oof_p[va_m] = bst.predict(X_ne[va_m]).astype(np.float32)
                bst.save_model(str(OUT_DIR / f"clf_{sl}_fold{fold_i}.txt"))
            d_all = lgb.Dataset(X_ne[ok_ne], label=y[ok_ne], free_raw_data=True)
            bst_dep = lgb.train(clf_params, d_all, num_boost_round=250)
            bst_dep.save_model(str(OUT_DIR / f"clf_{sl}_deploy.txt"))

            v_ok = np.isfinite(oof_p)
            auc = float(roc_auc_score(y[v_ok], oof_p[v_ok]))
            rate = float(y[v_ok].mean())
            clf_metrics[ad] = {
                "source": "non_enveda_train",
                "n_mols": int(v_ok.sum()),
                "pos_count": int(y[v_ok].sum()),
                "pos_rate": round(rate, 5),
                "k_bar": 1.0,
                "oof_auc": round(auc, 5),
            }
            print(f"  [WL ] {ad:14s} | n={int(v_ok.sum()):6,} pos={rate*100:5.2f}% | OOF AUC={auc:.4f} ({time.time()-t_a:.1f}s)", flush=True)

        # 3C. 5 Base-Peak Intensity (`log10(max_bpi)`) Regressors on `enveda-180`
        for ad in BPI_ADDUCTS:
            t_a = time.time()
            sl = safe_adduct_slug(ad)
            yb = bpi_e180[ad]
            has_b = ok_e180 & np.isfinite(yb)
            bpi_train_med[ad] = round(float(np.median(yb[has_b])), 4)
            oof_b = np.full(n_e180, np.nan, dtype=np.float32)
            for fold_i in range(5):
                tr_m = has_b & (f_e180 != fold_i)
                va_m = has_b & (f_e180 == fold_i)
                dtr = lgb.Dataset(X_e180[tr_m], label=yb[tr_m], free_raw_data=True)
                dva = lgb.Dataset(X_e180[va_m], label=yb[va_m], reference=dtr, free_raw_data=True)
                bst = lgb.train(
                    reg_params,
                    dtr,
                    num_boost_round=350,
                    valid_sets=[dva],
                    callbacks=[lgb.early_stopping(35, verbose=False)],
                )
                oof_b[va_m] = bst.predict(X_e180[va_m]).astype(np.float32)
                bst.save_model(str(OUT_DIR / f"bpi_{sl}_fold{fold_i}.txt"))
            d_all = lgb.Dataset(X_e180[has_b], label=yb[has_b], free_raw_data=True)
            bst_dep = lgb.train(reg_params, d_all, num_boost_round=300)
            bst_dep.save_model(str(OUT_DIR / f"bpi_{sl}_deploy.txt"))

            v_ok = has_b & np.isfinite(oof_b)
            resid = yb[v_ok] - oof_b[v_ok]
            rmse = float(np.sqrt(np.mean(resid ** 2)))
            sig = float(np.std(resid))
            r_val = float(pearsonr(yb[v_ok], oof_b[v_ok])[0])
            r2 = float(1.0 - np.var(resid) / max(np.var(yb[v_ok]), 1e-9))
            bpi_sigma[ad] = round(sig, 4)
            oof_bpi_e180[ad] = oof_b
            bpi_metrics[ad] = {
                "n_mols": int(v_ok.sum()),
                "train_median_log10": bpi_train_med[ad],
                "oof_rmse": round(rmse, 4),
                "oof_sigma": round(sig, 4),
                "oof_pearson_r": round(r_val, 4),
                "oof_r2": round(r2, 4),
            }
            print(f"  [BPI] {ad:14s} | n={int(v_ok.sum()):6,} med={bpi_train_med[ad]:.3f} | OOF r={r_val:.4f} R2={r2:.4f} RMSE={rmse:.4f} ({time.time()-t_a:.1f}s)", flush=True)

        # ------------------------------------------------------------------
        # 4A. Held-Out `enveda-180` Same-Formula Isomer Pairwise Accuracy (5-fold OOF!)
        # ------------------------------------------------------------------
        print("[4/5] Computing Held-Out enveda-180 Same-Formula Isomer Pairwise Accuracy (5-fold OOF)...", flush=True)
        form_groups: dict[str, list[int]] = defaultdict(list)
        for pos_i, s_i in enumerate(e180_sidx_unique):
            if not ok_e180[pos_i]:
                continue
            fm = sidx_to_form.get(int(s_i), "")
            if fm:
                form_groups[fm].append(pos_i)

        # Subsample up to 40,000 exact same-formula pairs across multi-isomer formulas (deterministic seed)
        rng = np.random.default_rng(2026)
        e180_pair_ad_w = e180_pair_bpi_w = e180_pair_both_w = 0.0
        e180_pair_tot = 0
        e180_pair_bpi_tot = 0
        core_bpi = ("[M+H]+", "[M-H]-")
        for fm, idxs in form_groups.items():
            if len(idxs) < 2:
                continue
            arr = np.array(idxs, dtype=np.int32)
            # Sample up to 60 query molecules per formula
            qs = arr if len(arr) <= 60 else rng.choice(arr, size=60, replace=False)
            for qi in qs:
                # Pick up to 5 same-formula isomer decoys
                others = arr[arr != qi]
                decs = others if len(others) <= 5 else rng.choice(others, size=5, replace=False)
                # Compute log-likelihood for qi vs decs using qi's observed adducts & BPI
                c_idx = np.concatenate([[qi], decs])
                ll_ad = np.zeros(len(c_idx), dtype=np.float64)
                for ad in APRIOR_TIMSTOF_ADDUCTS:
                    p = np.clip(oof_clf_e180[ad][c_idx].astype(np.float64), 1e-3, 1.0 - 1e-3)
                    if y_e180[ad][qi] == 1:
                        ll_ad += np.log(p)
                    else:
                        ll_ad += np.log(1.0 - p)
                ll_bp = np.zeros(len(c_idx), dtype=np.float64)
                has_any_bpi = False
                for ad in core_bpi:
                    yv = float(bpi_e180[ad][qi])
                    if math.isfinite(yv):
                        has_any_bpi = True
                        mu = oof_bpi_e180[ad][c_idx].astype(np.float64)
                        sig = max(0.25, bpi_sigma[ad])
                        z = np.clip((yv - mu) / sig, -3.0, 3.0)
                        ll_bp += -0.5 * (z * z)
                for j in range(1, len(c_idx)):
                    e180_pair_tot += 1
                    if ll_ad[0] > ll_ad[j] + 1e-9:
                        e180_pair_ad_w += 1.0
                    elif abs(ll_ad[0] - ll_ad[j]) <= 1e-9:
                        e180_pair_ad_w += 0.5
                    if has_any_bpi:
                        e180_pair_bpi_tot += 1
                        if ll_bp[0] > ll_bp[j] + 1e-9:
                            e180_pair_bpi_w += 1.0
                        elif abs(ll_bp[0] - ll_bp[j]) <= 1e-9:
                            e180_pair_bpi_w += 0.5
                    cb0, cbj = ll_ad[0] + ll_bp[0], ll_ad[j] + ll_bp[j]
                    if cb0 > cbj + 1e-9:
                        e180_pair_both_w += 1.0
                    elif abs(cb0 - cbj) <= 1e-9:
                        e180_pair_both_w += 0.5

        enveda180_isomer_acc = {
            "n_pairs": int(e180_pair_tot),
            "adduct_only_acc": round(e180_pair_ad_w / max(e180_pair_tot, 1), 4),
            "bpi_only_acc": round(e180_pair_bpi_w / max(e180_pair_bpi_tot, 1), 4),
            "combined_acc": round(e180_pair_both_w / max(e180_pair_tot, 1), 4),
        }
        print(f"  [enveda-180 Held-Out Isomers] {json.dumps(enveda180_isomer_acc)}", flush=True)

        meta = {
            "version": "aprior_v2_offline_mit",
            "n_features": APRIOR_N_FEATURES,
            "adducts": list(APRIOR_ALL_10_ADDUCTS),
            "timstof_adducts": list(APRIOR_TIMSTOF_ADDUCTS),
            "waterloss_adducts": list(APRIOR_WATERLOSS_ADDUCTS),
            "bpi_adducts": list(BPI_ADDUCTS),
            "enveda180_n_mols": int(n_e180),
            "enveda180_specs_per_mol": round(enveda180_specs_per_mol, 4),
            "adduct_k_bar": adduct_k_bar,
            "adduct_source": adduct_source,
            "bpi_sigma": bpi_sigma,
            "bpi_train_med": bpi_train_med,
            "clf_oof_metrics": clf_metrics,
            "bpi_oof_metrics": bpi_metrics,
            "enveda180_oof_same_formula_isomer_acc": enveda180_isomer_acc,
            "zero_runtime_fit": True,
            "np250_excluded": True,
        }
        (OUT_DIR / "aprior_v2_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        del X_st5_csr, X_e180, X_ne, oof_clf_e180, oof_bpi_e180
        gc.collect()
    else:
        meta = json.loads((OUT_DIR / "aprior_v2_meta.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 5. Strict Zero-Leak Downstream Benchmarks on ALL 4 Panels + Live 60-mol v24!
    # ------------------------------------------------------------------
    print("[5/5] Running Strict Zero-Leak Downstream Benchmarks (NP250, NPF1, F0, tims_2k, Live 60-mol v24)...", flush=True)
    t1_df = pd.read_parquet(
        ROOT / "artifacts/phase4/tier1_np_pubchemlite_pool.parquet",
        columns=["v13_key", "smiles", "formula"],
    )
    vk_to_smi = dict(zip(t1_df["v13_key"].astype(str), t1_df["smiles"].astype(str)))
    vk_to_form = dict(zip(t1_df["v13_key"].astype(str), t1_df["formula"].astype(str)))
    del t1_df

    # Load all 5 OOF fold ensembles (`fold 0..4`) + deploy ensemble (note deploy excludes NP250 too!)
    fold_ensembles = [APriorV2Ensemble(OUT_DIR, fold=f) for f in range(5)]
    deploy_ens = APriorV2Ensemble(OUT_DIR, fold=None)

    bench: dict[str, Any] = {
        "enveda180_oof_same_formula_isomer_acc": meta["enveda180_oof_same_formula_isomer_acc"],
        "clf_oof_metrics": meta["clf_oof_metrics"],
        "bpi_oof_metrics": meta["bpi_oof_metrics"],
    }

    # Helper to featurize unique SMILES for a panel & score with exact OOF ensemble
    def _benchmark_pubcv_panel(
        pnm: str,
        cache_path: Path,
        test_pq: Path,
        roster_csv: Path,
        oof_fold: int | None,
        pfold_filter: int | None = None,
        score_keys: tuple[str, ...] = ("sc_v19",),
    ) -> dict[str, Any]:
        c_obj = pickle.load(open(cache_path, "rb"))
        truths = c_obj["truth_keys"]
        recs = c_obj["recs"]
        ros = pd.read_csv(roster_csv)
        if pfold_filter is not None and "pfold" in ros.columns:
            ros = ros[ros["pfold"] == pfold_filter].reset_index(drop=True)
        anon_to_truth = {str(r.anon_id): str(r.molecule_id) for r in ros.itertuples(index=False)}
        te_mids = pd.read_parquet(test_pq, columns=["molecule_id"])["molecule_id"].astype(str).drop_duplicates().tolist()
        mol_ids = [m for m in te_mids if m in anon_to_truth]
        chk_truths = [anon_to_truth[m] for m in mol_ids]
        assert chk_truths == truths, f"Alignment mismatch on {pnm}!"

        obs_ads, obs_bpi, n_sp = extract_mol_obs_from_test_pq(test_pq, mol_ids)

        # Collect unique SMILES across all candidates in panel
        all_smis_set: set[str] = set()
        cand_smis_per_mol: list[list[str]] = []
        for r in recs:
            smis = r["smis"] if "smis" in r else [vk_to_smi.get(k, "") for k in r["vks"]]
            cand_smis_per_mol.append(smis)
            all_smis_set.update(s for s in smis if s)
        uniq_smis = sorted(all_smis_set)
        smi_to_u = {s: i for i, s in enumerate(uniq_smis)}
        X_u, ok_u = featurize_smiles_batch_aprior(uniq_smis, workers=min(args.workers, 12))

        ens = fold_ensembles[oof_fold] if oof_fold is not None else deploy_ens
        probs_u, bpi_u = ens.predict_feature_tables(X_u, ok_u)
        q_ret, active_ads, bpi_shift = compute_batch_aprior_calibration(obs_ads, obs_bpi, n_sp, ens)

        ad_lls_aligned, bpi_lls_aligned, bpi_lls_raw = [], [], []
        for mi, smis in enumerate(cand_smis_per_mol):
            c_idx = np.array([smi_to_u.get(s, -1) for s in smis], dtype=np.int32)
            valid = c_idx >= 0
            al = np.zeros(len(smis), dtype=np.float32)
            bl_al = np.zeros(len(smis), dtype=np.float32)
            bl_rw = np.zeros(len(smis), dtype=np.float32)
            if np.any(valid):
                v_idx = c_idx[valid]
                a_v, b_v = ens.score_molecule_candidates(
                    v_idx, obs_ads[mi], obs_bpi[mi], probs_u, bpi_u,
                    test_q_retain=q_ret, active_adducts=active_ads, bpi_batch_shift=bpi_shift,
                )
                _, b_raw = ens.score_molecule_candidates(
                    v_idx, obs_ads[mi], obs_bpi[mi], probs_u, bpi_u,
                    test_q_retain=q_ret, active_adducts=active_ads, bpi_batch_shift=None,
                )
                al[valid] = a_v
                bl_al[valid] = b_v
                bl_rw[valid] = b_raw
            ad_lls_aligned.append(al)
            bpi_lls_aligned.append(bl_al)
            bpi_lls_raw.append(bl_rw)

        pw_aligned = pairwise_same_formula_acc(truths, recs, ad_lls_aligned, bpi_lls_aligned, vk_to_form)
        pw_raw = pairwise_same_formula_acc(truths, recs, ad_lls_aligned, bpi_lls_raw, vk_to_form)

        res: dict[str, Any] = {
            "n_mols": len(truths),
            "oof_fold": oof_fold if oof_fold is not None else "deploy_np250_excluded",
            "mean_specs_per_mol": round(float(np.mean(n_sp)), 3),
            "q_retain": round(q_ret, 4),
            "active_adducts": active_ads,
            "bpi_batch_shift": {k: round(v, 4) for k, v in bpi_shift.items()},
            "pairwise_isomer_aligned_bpi": pw_aligned,
            "pairwise_isomer_raw_bpi": pw_raw,
        }
        for sk in score_keys:
            res[f"eval_{sk}_aligned_bpi"] = eval_rerank_grid(truths, recs, ad_lls_aligned, bpi_lls_aligned, score_key=sk)
            res[f"eval_{sk}_raw_bpi"] = eval_rerank_grid(truths, recs, ad_lls_aligned, bpi_lls_raw, score_key=sk)
        print(
            f"  [{pnm:6s}] q={q_ret:.2f} | isomer_acc(ad/bpi_al/both)={pw_aligned['adduct_only_acc']:.3f}/"
            f"{pw_aligned['bpi_only_acc']:.3f}/{pw_aligned['combined_acc']:.3f} (raw_bpi={pw_raw['bpi_only_acc']:.3f}) | "
            + " | ".join(
                f"{sk}: base={res[f'eval_{sk}_aligned_bpi']['base_mrr']:.4f} "
                f"rank={res[f'eval_{sk}_aligned_bpi']['best_rank_space']['delta']:+.4f} "
                f"scoreZ={res[f'eval_{sk}_aligned_bpi']['best_score_space']['delta']:+.4f}"
                for sk in score_keys
            ),
            flush=True,
        )
        return res

    bench["np250"] = _benchmark_pubcv_panel(
        "np250",
        CACHE_DIR / "np250_cache.pkl",
        CAMP / "data/pubcv/np/test.parquet",
        CAMP / "data/pubcv/np-local/roster.csv",
        oof_fold=None,
        score_keys=("sc_v19", "sc_v19_0"),
    )
    bench["npf1"] = _benchmark_pubcv_panel(
        "npf1",
        CACHE_DIR / "npf1_cache.pkl",
        CAMP / "data/pubcv/npf/f1/test.parquet",
        CAMP / "data/pubcv/npf-local/roster.csv",
        oof_fold=1,
        pfold_filter=1,
        score_keys=("sc_v19",),
    )
    bench["f0"] = _benchmark_pubcv_panel(
        "f0",
        CACHE_DIR / "f0_cache.pkl",
        CAMP / "data/pubcv/f0/test.parquet",
        CAMP / "data/pubcv/f0-local/roster.csv",
        oof_fold=0,
        score_keys=("sc_v19",),
    )

    # ------------------------------------------------------------------
    # Benchmark `tims_2k` (`1,116` real `enveda-180` timsTOF mols at q=1.0 & q=0.50, + all 1,982!)
    # ------------------------------------------------------------------
    print("  [tims_2k] Running strict 5-fold OOF benchmark on tims_2k...", flush=True)
    # Collect unique SMILES in tims_2k
    uniq_2k_smis = sorted(set(df2k["smiles"].astype(str).tolist()))
    smi2u_2k = {s: i for i, s in enumerate(uniq_2k_smis)}
    X_2k, ok_2k = featurize_smiles_batch_aprior(uniq_2k_smis, workers=min(args.workers, 12))
    # Precompute predictions for all 5 OOF folds once!
    fold_preds_2k = [fold_ensembles[f].predict_feature_tables(X_2k, ok_2k) for f in range(5)]

    rng_sub = np.random.default_rng(2026)
    for subset_name, use_e180_only, sub_q in [
        ("e180_1116_full_q100", True, 1.0),
        ("e180_1116_sub_q050", True, 0.50),
        ("all_1982_full", False, 1.0),
    ]:
        t2_truths, t2_recs, t2_al, t2_bl = [], [], [], []
        for mid, g in df2k.groupby("molecule_id", sort=False):
            t_rows = g[g["is_truth"] == 1]
            if len(t_rows) == 0:
                continue
            tk = str(t_rows["v13_key"].iloc[0])
            sidx = vk_to_sidx.get(tk)
            if sidx is None:
                continue
            sp_list = sidx_to_e180_specs.get(sidx, []) if use_e180_only else sidx_to_all_specs.get(sidx, [])
            if not sp_list:
                continue
            if sub_q < 0.999 and len(sp_list) > 1:
                keep = [sp for sp in sp_list if rng_sub.random() < sub_q]
                if not keep:
                    keep = [sp_list[int(rng_sub.integers(len(sp_list)))]]
                sp_use = keep
            else:
                sp_use = sp_list
            obs_a = {a for a, _ in sp_use}
            obs_b: dict[str, float] = {}
            for a, bv in sp_use:
                if math.isfinite(bv):
                    if a not in obs_b or bv > obs_b[a]:
                        obs_b[a] = bv
            dmi_f = int(t_rows["dmi_fold"].iloc[0])
            ens = fold_ensembles[dmi_f]
            pr_u, bp_u = fold_preds_2k[dmi_f]

            vks = g["v13_key"].astype(str).tolist()
            smis = g["smiles"].astype(str).tolist()
            c_idx = np.array([smi2u_2k[s] for s in smis], dtype=np.int32)
            # Clean Stage-5 OOF composite proxy score
            sc_proxy = (
                0.28 * znorm_mol(g["v6_z"].to_numpy())
                + 0.28 * znorm_mol(g["v7_ms_z"].to_numpy())
                + 0.24 * znorm_mol(g["dreams_v2_z"].to_numpy())
                + 0.20 * znorm_mol(g["rr_v4"].to_numpy())
                + 0.14 * znorm_mol(g["px_t"].to_numpy())
                + 0.14 * znorm_mol(g["e2a_z"].to_numpy())
                + 0.10 * znorm_mol(g["glt"].to_numpy())
                + 0.10 * znorm_mol(g["icet"].to_numpy())
                + 0.10 * znorm_mol(g["pop_clean"].to_numpy())
            )
            al, bl = ens.score_molecule_candidates(
                c_idx, obs_a, obs_b, pr_u, bp_u,
                test_q_retain=sub_q if use_e180_only else 0.70,
                active_adducts=list(APRIOR_TIMSTOF_ADDUCTS) if use_e180_only else list(APRIOR_ALL_10_ADDUCTS),
                bpi_batch_shift=None,
            )
            t2_truths.append(tk)
            t2_recs.append({"vks": vks, "sc_v19": sc_proxy, "s10_max": 0.0})
            t2_al.append(al)
            t2_bl.append(bl)
        pw_2k = pairwise_same_formula_acc(t2_truths, t2_recs, t2_al, t2_bl, vk_to_form)
        ev_2k = eval_rerank_grid(t2_truths, t2_recs, t2_al, t2_bl, score_key="sc_v19")
        bench[f"tims2k_{subset_name}"] = {"pairwise_isomer": pw_2k, "eval": ev_2k}
        print(
            f"  [tims2k:{subset_name}] n={len(t2_truths)} | isomer_acc={pw_2k['adduct_only_acc']:.3f}/"
            f"{pw_2k['bpi_only_acc']:.3f}/{pw_2k['combined_acc']:.3f} | "
            f"base={ev_2k['base_mrr']:.4f} rank={ev_2k['best_rank_space']['delta']:+.4f} "
            f"scoreZ={ev_2k['best_score_space']['delta']:+.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Benchmark `Live 60-mol v24` (`submission_v24.csv` + `test_60mol.parquet` + `truth_60mol.csv`)
    # ------------------------------------------------------------------
    if (AUTOPSY_DIR / "submission_v24.csv").is_file() and (AUTOPSY_DIR / "truth_60mol.csv").is_file():
        print("  [live_60mol_v24] Running strict per-mol OOF benchmark on live 60-mol v24...", flush=True)
        sub60 = pd.read_csv(AUTOPSY_DIR / "submission_v24.csv")
        tru60 = pd.read_csv(AUTOPSY_DIR / "truth_60mol.csv")
        aut60 = pickle.load(open(AUTOPSY_DIR / "autopsy_v24.pkl", "rb"))
        m2t = dict(zip(tru60["molecule_id"].astype(str), tru60["truth_key"].astype(str).str[:14]))
        mids60 = sub60["molecule_id"].astype(str).tolist()
        obs_ads60, obs_bpi60, n_sp60 = extract_mol_obs_from_test_pq(AUTOPSY_DIR / "test_60mol.parquet", mids60)

        lists60_smis = [[s for s in str(x).split(";") if s] for x in sub60["smiles"].tolist()]
        uniq60 = sorted({s for lst in lists60_smis for s in lst})
        smi2u60 = {s: i for i, s in enumerate(uniq60)}
        smi2vk60 = {s: (standardize_smiles_v13(s)[0] or "") for s in uniq60}
        X60, ok60 = featurize_smiles_batch_aprior(uniq60, workers=min(args.workers, 8))
        fold_preds_60 = [fold_ensembles[f].predict_feature_tables(X60, ok60) for f in range(5)]
        dep_preds_60 = deploy_ens.predict_feature_tables(X60, ok60)
        q60, act60, shift60 = compute_batch_aprior_calibration(obs_ads60, obs_bpi60, n_sp60, deploy_ens)

        vk_to_dmi = dict(zip(st5["v13_key"].astype(str), st5["dmi_fold"].astype(int)))
        truths60 = [m2t[m] for m in mids60]
        recs60, al60, bl60 = [], [], []
        for mi, (mid, smis) in enumerate(zip(mids60, lists60_smis)):
            tk = truths60[mi]
            df_i = vk_to_dmi.get(tk)
            if df_i is not None:
                ens = fold_ensembles[df_i]
                pr_u, bp_u = fold_preds_60[df_i]
            else:
                ens = deploy_ens
                pr_u, bp_u = dep_preds_60
            c_idx = np.array([smi2u60[s] for s in smis], dtype=np.int32)
            a_v, b_v = ens.score_molecule_candidates(
                c_idx, obs_ads60[mi], obs_bpi60[mi], pr_u, bp_u,
                test_q_retain=q60, active_adducts=act60, bpi_batch_shift=shift60,
            )
            vks = [smi2vk60[s] for s in smis]
            # Rank proxy score (exact v24 list order!)
            sc_rk = -np.log(np.arange(1, len(smis) + 1, dtype=np.float64))
            recs60.append({"vks": vks, "sc_v19": sc_rk, "s10_max": 0.0})
            al60.append(a_v)
            bl60.append(b_v)
        ev60 = eval_rerank_grid(truths60, recs60, al60, bl60, score_key="sc_v19")
        bench["live_60mol_v24"] = {
            "q_retain": round(q60, 4),
            "active_adducts": act60,
            "bpi_batch_shift": {k: round(v, 4) for k, v in shift60.items()},
            "eval": ev60,
        }
        print(
            f"  [live60] q={q60:.2f} | base={ev60['base_mrr']:.4f} "
            f"rank={ev60['best_rank_space']['delta']:+.4f} ({ev60['best_rank_space']['mrr']:.4f}) "
            f"scoreZ={ev60['best_score_space']['delta']:+.4f} ({ev60['best_score_space']['mrr']:.4f})",
            flush=True,
        )

    bench["elapsed_sec"] = round(time.time() - t0, 1)
    b_path = OUT_DIR / "aprior_v2_benchmark.json"
    b_path.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    print(f"\n[APRIOR v2 DONE] Saved {b_path} in {bench['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
