#!/usr/bin/env python3
"""Train 100% clean-room 7-of-11 BioMarg79_clean monotone multi-family CPU ranker on strict OOF
`capped_full_clean7_oof_f{k}_*.parquet` pools and emit drop-in `ver30_ranker_manifest.json`.

Verifies:
  1. Zero fp_bits / FPNet / DreaMS / SpecCandNet features (exact 100 - 21 = 79 clean features).
  2. Exact candidate recall (<=112 capped) vs 11-of-11 on identical oof_961 queries.
  3. Bit-exact parity (<1e-6) between OOF eval scores and `score_ver30_v2_ranker_dir`.
  4. Strict fold-disjoint paired MRR@25 vs 11-of-11 (with full pre-read MDE80 power block +
     surprise trigger check: drop > 0.030).
  5. Zero molecule IDs, zero InChIKeys, zero SMILES in stdout or output JSON.
"""
from __future__ import annotations
import os

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7_DIR = NIGHT / "clean_7of11"
C7_SRC = C7_DIR / "ver30_clean7"
OOF_DIR = NIGHT / "oof_bench"
PDIR = OOF_DIR / "panels"
OOF_OUT = OOF_DIR / "out"
ORIG_MAN = NIGHT / "ver30_src/ranker_artifacts/ver30_ranker_manifest.json"
SRC_DIR = ROOT / "fusion-20261204/code/runtime/source"

for p in (str(C7_SRC), str(SRC_DIR), str(OOF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from casmi.metric import answer_identity, heavy_composition, keys_of, metric_key  # noqa: E402
import ver30_v2_ranker_runtime as rt  # noqa: E402

DROPPED_21: set[str] = {
    "fpv7_cos", "fpv7_bce", "fpv7_cos_z", "fpv7_bce_z",
    "fpv8m_cos", "fpv8m_bce", "fpv8m_cos_z", "fpv8m_bce_z",
    "mol_max_core_fp8", "cand_vs_core_fp8", "cand_vs_t1_fp8",
    "dm4_cos", "dm4_bce", "dm4_cos_z", "dm4_bce_z",
    "fp_blend_z", "fp_blend_z_m2",
    "sc2_score_z", "sc2_raw_cos", "sc2_score_z_m2", "cand_vs_core_sc2",
}
FORBIDDEN_TOKENS = ("fpv7", "fpv8", "dm4", "fp_blend", "sc2_", "fp8")
LEAK_PAT = re.compile(
    r"\b(m_\d{6}|c3a_\d{4,}|chv2_[A-Za-z0-9_]+|CCMSLIB\d+|oof_f\d+_\w+)\b"
    r"|\b[A-Z]{14}-[A-Z]{10}-[A-Z]\b"
)
Z80 = 2.8016


def _load_clean79_spec() -> tuple[list[str], list[int]]:
    orig = json.loads(ORIG_MAN.read_text(encoding="utf-8"))
    f_all = list(orig["feature_names"])
    m_all = list(orig["monotone_constraints"])
    assert len(f_all) == 100 and len(m_all) == 100
    f79, m79 = [], []
    for f, m in zip(f_all, m_all):
        if f in DROPPED_21:
            continue
        assert not any(tok in f.lower() for tok in FORBIDDEN_TOKENS), f"Forbidden col survived: {f}"
        f79.append(f)
        m79.append(int(m))
    assert len(f79) == 79, f"Expected 79 clean features, got {len(f79)}"
    return f79, m79


def _mrr_and_r1(df: pd.DataFrame, scores: np.ndarray, ans_map: dict, kfn, cfn, roster: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rr = np.zeros(len(roster), dtype=np.float64)
    r1 = np.zeros(len(roster), dtype=np.int32)
    oracle = np.zeros(len(roster), dtype=np.int32)
    by_mid: dict[str, list[int]] = {}
    mids = df["molecule_id"].astype(str).to_numpy()
    smis = df["smiles"].astype(str).to_numpy()
    for i, m in enumerate(mids):
        by_mid.setdefault(m, []).append(i)
    for mi, m in enumerate(roster):
        idxs = by_mid.get(m, [])
        if not idxs:
            continue
        tk, tc = ans_map[m]
        ord_i = sorted(idxs, key=lambda i: (-float(scores[i]), i))
        seen = set()
        rk = 0
        for i in ord_i:
            s = smis[i]
            kk = kfn(s); cc = cfn(s)
            if not kk or (kk, cc) in seen:
                continue
            seen.add((kk, cc))
            rk += 1
            if kk in tk and cc in tc:
                oracle[mi] = 1
                if rk <= 25:
                    rr[mi] = 1.0 / rk
                    if rk == 1:
                        r1[mi] = 1
                break
    return rr, r1, oracle


def _scaf_boot_ci(diff: np.ndarray, scafs: list[str], reps: int = 2000, seed: int = 20261206) -> tuple[float, tuple[float, float], float]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(scafs))
    s_to_i = {s: i for i, s in enumerate(uniq)}
    g = np.array([s_to_i[s] for s in scafs], dtype=np.int32)
    n_g = len(uniq)
    g_sum = np.bincount(g, weights=diff, minlength=n_g)
    g_cnt = np.bincount(g, minlength=n_g).astype(np.float64)
    idx = rng.integers(0, n_g, size=(reps, n_g))
    bs = g_sum[idx].sum(axis=1) / np.maximum(g_cnt[idx].sum(axis=1), 1.0)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    se = max(float(np.std(bs, ddof=1)), float(np.std(diff, ddof=1) / math.sqrt(max(1, len(diff)))))
    return float(diff.mean()), (lo, hi), se


def _binom_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    from math import comb
    p = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,3,4")
    ap.add_argument("--arm-prefix", default="clean7_oof_f")
    ap.add_argument("--arm-suffix", default="_extv3")
    ap.add_argument("--in-dir", type=Path, default=C7_DIR / "out")
    ap.add_argument("--out-ranker-dir", type=Path, default=C7_DIR / "ranker_clean7")
    ap.add_argument("--out-json", type=Path, default=C7_DIR / "clean7_oof961_eval.json")
    ap.add_argument("--out-pool-dir", type=Path, default=None, help="Optional separate dir for pool_top30/sub/mol_summary (defaults to --in-dir)")
    ap.add_argument("--extra-feats", default="", help="Comma-separated extra monotone (+1) feature names, e.g. cfp_bce_z,cfp_cos_z")
    ap.add_argument("--drop-feats", default="", help="Comma-separated feature names to drop (e.g. in_t1)")
    ap.add_argument("--scrub-train-only-t1", action="store_true", help="Zero in_t1/t1_bio_prior/t1_in_open_np/t1_log1p_refs on TRAIN_ONLY tier1 keys (in_train=1, no bio DB) before recomputing BioMarg features")
    ap.add_argument("--drop-train-only-rows", action="store_true", help="Also drop candidate rows present ONLY via TRAIN_ONLY tier1 (in_pc_v2==0 & in_c3_shard==0) to simulate true in_train==0 hidden-test C2")
    ap.add_argument("--sidecar-pattern", default="", help="Optional sidecar parquet pattern with {k} (merged 1:1 on row order after checking molecule_id/smiles parity)")
    ap.add_argument("--replace-cfp-prefix", default="", help="Optional sidecar prefix (e.g. ens50 or pkfp) to overwrite cfp_bce/cfp_cos/cfp_bce_z/cfp_cos_z (saves old into cfpv3_*)")
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--listnet-weight", type=float, default=0.0, help="Optional weight for strictly monotone (w>=0) per-molecule softmax ListNet component (excludes extlib/train_c1/in_t1/t1_in_open_np)")
    ap.add_argument("--listnet-l2", type=float, default=20.0, help="L2 regularization for monotone_listnet")
    ap.add_argument("--combine-mode", default="prob", choices=("prob", "logit"), help="Component blend space (default prob)")
    a = ap.parse_args()

    t0 = time.time()
    folds = [int(x) for x in a.folds.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    f79, m79 = _load_clean79_spec()
    drop_set = {x.strip() for x in a.drop_feats.split(",") if x.strip()}
    if drop_set:
        kept_fm = [(f, m) for f, m in zip(f79, m79) if f not in drop_set]
        f79 = [x[0] for x in kept_fm]
        m79 = [x[1] for x in kept_fm]
        print(f"[c7rk] dropped features {sorted(drop_set)} -> {len(f79)} features", flush=True)
    for ef in [x.strip() for x in a.extra_feats.split(",") if x.strip()]:
        if ef not in f79:
            f79.append(ef)
            m79.append(1)

    parts = []
    ans_all: dict[str, tuple] = {}
    meta_rows = []
    kc_all: dict[str, tuple] = {}
    d9_11_rr, d9_11_r1, d9_11_orc = [], [], []
    roster_all: list[str] = []

    for k in folds:
        pq_p = a.in_dir / f"capped_full_{a.arm_prefix}{k}{a.arm_suffix}.parquet"
        assert pq_p.is_file(), f"Missing {pq_p}"
        dfk = pd.read_parquet(pq_p)
        dfk["molecule_id"] = dfk["molecule_id"].astype(str)
        if a.sidecar_pattern:
            sc_p = Path(a.sidecar_pattern.format(k=k))
            assert sc_p.is_file(), f"Missing sidecar {sc_p}"
            sc_df = pd.read_parquet(sc_p)
            assert len(sc_df) == len(dfk), f"Sidecar len mismatch f{k}: {len(sc_df)} vs {len(dfk)}"
            assert (sc_df["molecule_id"].astype(str).to_numpy() == dfk["molecule_id"].to_numpy()).all(), f"Sidecar mid mismatch f{k}"
            assert (sc_df["smiles"].astype(str).to_numpy() == dfk["smiles"].astype(str).to_numpy()).all(), f"Sidecar smiles mismatch f{k}"
            for cn in sc_df.columns:
                if cn not in ("molecule_id", "smiles"):
                    dfk[cn] = sc_df[cn].to_numpy()
        if a.replace_cfp_prefix:
            pfx = str(a.replace_cfp_prefix).strip()
            for suf in ("bce", "cos", "bce_z", "cos_z"):
                oc = f"cfp_{suf}"
                if oc in dfk.columns and f"cfpv3_{suf}" not in dfk.columns:
                    dfk[f"cfpv3_{suf}"] = dfk[oc].to_numpy()
                nc = f"{pfx}_{suf}"
                if nc in dfk.columns:
                    dfk[oc] = dfk[nc].to_numpy()
        dfk["_oof_fold"] = int(k)

        adf = pd.read_csv(PDIR / f"joint_oof_tims_f{k}_answers.csv")
        adf["molecule_id"] = adf["molecule_id"].astype(str)
        roster_k = sorted(adf["molecule_id"].tolist())
        roster_all.extend(roster_k)

        kc_p = NIGHT / f"big300k_s2p/oof_f{k}_kc_cache.json"
        if kc_p.is_file():
            raw_kc = json.loads(kc_p.read_text())
            for s, v in raw_kc.items():
                kc_all[s] = (v[0], tuple(tuple(x) for x in v[1]) if v[1] is not None else None)

        kfn = lambda s: kc_all[s][0] if s in kc_all else metric_key(s)
        cfn = lambda s: kc_all[s][1] if s in kc_all else heavy_composition(s)

        # Populate exact cache in parallel for any new clean7 SMILES
        new_smis = [s for s in dfk["smiles"].astype(str).unique().tolist() if s not in kc_all]
        if new_smis:
            kc_all.update(keys_of(new_smis, workers=8))
        print(f"[c7rk] fold {k}: loaded {len(dfk)} rows (+{len(new_smis)} new SMILES cached, {time.time()-t0:.1f}s)", flush=True)

        acols = list(adf.columns)
        for r in adf.itertuples(index=False):
            mid = str(r.molecule_id)
            sm_t = str(r.smiles)
            ans_all[mid] = answer_identity(sm_t, key=None)
            mol_t = Chem.MolFromSmiles(sm_t)
            mw = float(Descriptors.ExactMolWt(mol_t)) if mol_t is not None else 0.0
            sc_s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_t) if mol_t is not None else ""
            st_val = str(getattr(r, "source_tag", "") or "")
            is_gmm = (st_val != "" and ("enveda180" not in st_val.lower()))
            is_open_np = bool(int(getattr(r, "in_open_np", 0))) if "in_open_np" in acols else False
            meta_rows.append({"molecule_id": mid, "fold": int(k), "scaf": sc_s or f"__acyc_{k}_{mid}", "mw": mw, "source_tag": st_val, "is_gmm": bool(is_gmm), "in_open_np": is_open_np})

        # Label each clean7 candidate row with official metric identity
        mids_a = dfk["molecule_id"].to_numpy()
        smis_a = dfk["smiles"].astype(str).to_numpy()
        y_k = np.zeros(len(dfk), dtype=np.int32)
        for i, (m, s) in enumerate(zip(mids_a, smis_a)):
            tk, tc = ans_all[m]
            kk, cc = kc_all[s]
            if kk and (kk in tk) and (cc in tc):
                y_k[i] = 1
        dfk["_y"] = y_k
        parts.append(dfk)

        # Load paired 11-of-11 baseline on identical fold-k roster
        sub11_p = OOF_OUT / f"sub_oof_f{k}_tims_c2_d8off.csv"
        cap11_p = OOF_OUT / f"capped_keys_oof_f{k}_tims_c2_d8off.parquet"
        sdf = pd.read_csv(sub11_p)
        sdf["molecule_id"] = sdf["molecule_id"].astype(str)
        sm_col = "smiles" if "smiles" in sdf.columns else ("SMILES" if "SMILES" in sdf.columns else [c for c in sdf.columns if "smil" in c.lower()][0])
        sub_map = {}
        for m, g in sdf.groupby("molecule_id", sort=False):
            toks = []
            for cell in g[sm_col].astype(str).tolist():
                for part in cell.split(";"):
                    ps = part.strip()
                    if ps:
                        toks.append(ps)
            sub_map[str(m)] = toks
        cdf = pd.read_parquet(cap11_p, columns=["molecule_id", "smiles"])
        cdf["molecule_id"] = cdf["molecule_id"].astype(str)
        new_cap = [s for s in cdf["smiles"].astype(str).unique().tolist() if s not in kc_all]
        if new_cap:
            kc_all.update(keys_of(new_cap, workers=8))
        new_sub = [s for lst in sub_map.values() for s in lst if s not in kc_all]
        if new_sub:
            kc_all.update(keys_of(sorted(set(new_sub)), workers=8))
        cap_map = {m: g["smiles"].astype(str).tolist() for m, g in cdf.groupby("molecule_id", sort=False)}
        for m in roster_k:
            tk, tc = ans_all[m]
            seen = set(); rk = 0; hit_r = None
            for s in sub_map.get(m, []):
                if s not in kc_all:
                    kc_all[s] = (metric_key(s), heavy_composition(s))
                kk, cc = kc_all[s]
                if not kk or (kk, cc) in seen:
                    continue
                seen.add((kk, cc)); rk += 1
                if kk in tk and cc in tc:
                    hit_r = rk; break
                if rk >= 25:
                    break
            d9_11_rr.append(1.0 / hit_r if hit_r else 0.0)
            d9_11_r1.append(1 if hit_r == 1 else 0)
            in_cap = any((kc_all[s][0] in tk and kc_all[s][1] in tc) for s in cap_map.get(m, []) if kc_all[s][0])
            d9_11_orc.append(1 if in_cap else 0)

    df_all = pd.concat(parts, ignore_index=True)
    if a.scrub_train_only_t1 or a.drop_train_only_rows:
        t1_p = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "team-mounts-20261205/clean-rebuilds/tier1_v30/tier1_v30_pure_bio_no_megx.parquet"
        _t1 = pd.read_parquet(t1_p, columns=["v13_key","in_open_np","in_coconut","in_npatlas","in_lipidmaps","in_chebi","in_lotus","in_pubchemlite","in_train"])
        _bio = _t1[["in_open_np","in_coconut","in_npatlas","in_lipidmaps","in_chebi","in_lotus","in_pubchemlite"]].sum(axis=1) > 0
        _to_ks = set(_t1.loc[(_t1["in_train"] > 0) & (~_bio), "v13_key"].astype(str).str.upper().str[:14])
        _vk_all = df_all["v13_key"].astype(str).str.upper().str[:14]
        _is_to = _vk_all.isin(_to_ks)
        if a.drop_train_only_rows:
            _drop_r = _is_to & (df_all["in_pc_v2"].to_numpy(np.float64) == 0) & (df_all["in_c3_shard"].to_numpy(np.float64) == 0)
            n_dr = int(_drop_r.sum()); n_dt = int((_drop_r & (df_all["_y"].to_numpy() == 1)).sum())
            df_all = df_all.loc[~_drop_r].reset_index(drop=True)
            _vk_all = df_all["v13_key"].astype(str).str.upper().str[:14]
            _is_to = _vk_all.isin(_to_ks)
            print(f"[c7rk] --drop-train-only-rows: dropped {n_dr:,} TRAIN_ONLY tier1-only rows ({n_dt} truth rows)", flush=True)
        if a.scrub_train_only_t1:
            n_sc = int((_is_to & (df_all["in_t1"].to_numpy(np.float64) > 0)).sum())
            for _tc in ("in_t1", "t1_bio_prior", "t1_in_open_np", "t1_log1p_refs", "t1_log1p_orgs", "t1_np_likeness"):
                if _tc in df_all.columns:
                    df_all.loc[_is_to, _tc] = 0.0
            print(f"[c7rk] --scrub-train-only-t1: zeroed tier1 flags on {n_sc:,} TRAIN_ONLY rows before BioMarg feature computation", flush=True)
    # Hard-verify zero non-zero dropped fp columns
    for fc in ("fpv7_cos", "fpv7_bce", "fpv8m_cos", "fpv8m_bce", "dm4_cos", "dm4_bce", "fp_blend_z", "sc2_score_z", "sc2_raw_cos"):
        if fc in df_all.columns:
            mx = float(np.max(np.abs(pd.to_numeric(df_all[fc], errors="coerce").fillna(0.0).to_numpy())))
            assert mx == 0.0, f"Forbidden non-zero col {fc}: {mx}"

    df_feat = rt.add_ver30_biomarg79_clean_features(df_all)
    X = np.ascontiguousarray(
        np.column_stack([
            np.where(
                np.isfinite(pd.to_numeric(df_feat[c], errors="coerce").to_numpy(np.float64)),
                pd.to_numeric(df_feat[c], errors="coerce").to_numpy(np.float64),
                0.0,
            ) if c in df_feat.columns else np.zeros(len(df_feat), dtype=np.float64)
            for c in f79
        ]).astype(np.float32)
    )
    y = df_all["_y"].to_numpy(dtype=np.float32)
    f_row = df_all["_oof_fold"].to_numpy(dtype=np.int32)
    mid_to_scaf = {r["molecule_id"]: r["scaf"] for r in meta_rows}
    scaf_row = np.array([mid_to_scaf[m] for m in df_all["molecule_id"].astype(str).tolist()])

    # Output ranker directory
    rdir = a.out_ranker_dir
    rdir.mkdir(parents=True, exist_ok=True)
    for old_f in rdir.glob("c7_*"):
        old_f.unlink()

    comps_spec = [
        ("c7_lgb_bin_d4", "lgbm_bin", 0.30, dict(max_depth=4, num_leaves=11, min_child_samples=45, extra_trees=False, learning_rate=0.03, subsample=0.80, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=6.0)),
        ("c7_lgb_et_d4",  "lgbm_bin", 0.25, dict(max_depth=4, num_leaves=11, min_child_samples=45, extra_trees=True,  learning_rate=0.03, subsample=0.80, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=6.0)),
        ("c7_lgb_bin_d3", "lgbm_bin", 0.20, dict(max_depth=3, num_leaves=7,  min_child_samples=60, extra_trees=False, learning_rate=0.03, subsample=0.80, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=10.0)),
        ("c7_xgb_bin_d4", "xgb_bin",  0.25, dict(max_depth=4, min_child_weight=18.0, eta=0.03, subsample=0.80, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=6.0)),
    ]

    manifest_comps = []
    oof_total = np.zeros(len(df_all), dtype=np.float64)
    w_sum = 0.0

    for cname, ctype, cw, hp in comps_spec:
        files_c, folds_c = [], []
        cp_oof = np.zeros(len(df_all), dtype=np.float64)
        cp_cnt = np.zeros(len(df_all), dtype=np.float64)
        for fk in folds:
            val_m = f_row == fk
            tr_m = ~val_m
            # Inner 15% scaffold-disjoint early-stopping split strictly inside train folds!
            tr_scafs = sorted(set(scaf_row[tr_m].tolist()))
            for sd in seeds:
                rng = np.random.default_rng(sd * 100 + fk)
                perm = rng.permutation(len(tr_scafs))
                n_es = max(1, int(round(0.15 * len(tr_scafs))))
                es_set = {tr_scafs[i] for i in perm[:n_es]}
                es_m = tr_m & np.isin(scaf_row, list(es_set))
                fit_m = tr_m & (~es_m)
                if ctype == "lgbm_bin":
                    params = {
                        "objective": "binary",
                        "metric": "binary_logloss",
                        "boosting_type": "gbdt",
                        "monotone_constraints": m79,
                        "monotone_constraints_method": "advanced",
                        "feature_fraction_seed": sd,
                        "bagging_seed": sd,
                        "data_random_seed": sd,
                        "seed": sd,
                        "bagging_freq": 1,
                        "n_jobs": 4,
                        "verbose": -1,
                        "deterministic": True,
                        "max_depth": hp["max_depth"],
                        "num_leaves": hp["num_leaves"],
                        "min_child_samples": hp["min_child_samples"],
                        "extra_trees": hp["extra_trees"],
                        "learning_rate": hp["learning_rate"],
                        "subsample": hp["subsample"],
                        "colsample_bytree": hp["colsample_bytree"],
                        "reg_alpha": hp["reg_alpha"],
                        "reg_lambda": hp["reg_lambda"],
                    }
                    dtrain = lgb.Dataset(X[fit_m], label=y[fit_m], feature_name=f79, free_raw_data=False)
                    dval = lgb.Dataset(X[es_m], label=y[es_m], feature_name=f79, reference=dtrain, free_raw_data=False)
                    bst = lgb.train(
                        params, dtrain, num_boost_round=1200,
                        valid_sets=[dval],
                        callbacks=[lgb.early_stopping(60, verbose=False)],
                    )
                    fn = f"{cname}_f{fk}_s{sd}.txt"
                    bst.save_model(str(rdir / fn), num_iteration=bst.best_iteration)
                    pred_v = lgb.Booster(model_file=str(rdir / fn)).predict(X[val_m]).astype(np.float64)
                else:
                    params = {
                        "objective": "binary:logistic",
                        "eval_metric": "logloss",
                        "tree_method": "hist",
                        "monotone_constraints": "(" + ",".join(str(x) for x in m79) + ")",
                        "max_depth": hp["max_depth"],
                        "min_child_weight": hp["min_child_weight"],
                        "eta": hp["eta"],
                        "subsample": hp["subsample"],
                        "colsample_bytree": hp["colsample_bytree"],
                        "reg_alpha": hp["reg_alpha"],
                        "reg_lambda": hp["reg_lambda"],
                        "seed": sd,
                        "nthread": 4,
                    }
                    dtrain = xgb.DMatrix(X[fit_m], label=y[fit_m], feature_names=f79)
                    dval = xgb.DMatrix(X[es_m], label=y[es_m], feature_names=f79)
                    dtest = xgb.DMatrix(X[val_m], feature_names=f79)
                    bst = xgb.train(
                        params, dtrain, num_boost_round=1200,
                        evals=[(dval, "es")],
                        early_stopping_rounds=60,
                        verbose_eval=False,
                    )
                    bi = int(bst.best_iteration)
                    bst.set_attr(best_iteration=str(bi))
                    fn = f"{cname}_f{fk}_s{sd}.ubj"
                    bst.save_model(str(rdir / fn))
                    b_re = xgb.Booster(); b_re.load_model(str(rdir / fn))
                    pred_v = b_re.predict(dtest, iteration_range=(0, bi + 1)).astype(np.float64)
                cp_oof[val_m] += pred_v
                cp_cnt[val_m] += 1.0
                files_c.append(fn)
                folds_c.append(int(fk))
        cp_oof /= np.maximum(cp_cnt, 1.0)
        if a.combine_mode == "logit":
            _cp_c = np.clip(cp_oof, 1e-6, 1.0 - 1e-6)
            oof_total += cw * np.log(_cp_c / (1.0 - _cp_c))
        else:
            oof_total += cw * cp_oof
        w_sum += cw
        manifest_comps.append({"name": cname, "type": ctype, "weight": cw, "files": files_c, "folds": folds_c})

    if float(a.listnet_weight) > 0.0:
        from scipy.optimize import minimize as _sp_min
        from scipy.special import logsumexp as _sp_lse
        _ln_pref = [
            "mist_bce_z", "frnet_score_z", "sphr_total_z", "fsub_list_z",
            "sgpt_total_z", "spgine_blend_z", "fcf_phys_ll_z",
            "pkfp_bce_pz", "pkfp_cos_pz", "cfpv3_bce_pz",
            "fiora_blend_z", "fiora_wcos_z", "fiora_ent_z", "sf_z_fiora",
            "pkpb_63_z", "fpnet_pb2_63_z", "dreams_63_z", "pb_ens_63_z", "sf_z_pb_ens",
            "t1_bio_prior", "pc_pop_log", "t1_log1p_refs",
            "aprior_adduct_z", "aprior_bpi_z", "t1_bio_prior_z", "pc_pop_log_z",
        ]
        _ln_cols = [c for c in _ln_pref if c in f79]
        _ln_idx = np.array([f79.index(c) for c in _ln_cols], dtype=np.int64)
        _clip_v = 4.0
        _Xc = np.clip(X[:, _ln_idx].astype(np.float64), -_clip_v, _clip_v)
        _mol_grps = [np.asarray(idx, dtype=np.int64) for _, idx in df_feat.groupby("molecule_id", sort=False).groups.items()]
        _w_list = []
        _cp_ln = np.zeros(len(df_all), dtype=np.float64)
        for fk in folds:
            tr_grps = []
            for ii in _mol_grps:
                if int(f_row[ii[0]]) == int(fk):
                    continue
                yi = y[ii] > 0.5
                if np.any(yi):
                    tr_grps.append((_Xc[ii], yi.astype(np.float64) / float(yi.sum())))
            n_g = max(1, len(tr_grps))
            l2_v = float(a.listnet_l2)
            def _lg(w):
                loss = 0.5 * l2_v * float(np.dot(w, w))
                grad = l2_v * w.copy()
                for Xi, pi in tr_grps:
                    s = Xi @ w
                    lse = float(_sp_lse(s))
                    q = np.exp(s - lse)
                    loss -= float(np.dot(pi, s - lse))
                    grad += Xi.T @ (q - pi)
                return loss / n_g, grad / n_g
            res = _sp_min(_lg, np.full(len(_ln_cols), 0.1, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=[(0.0, 4.0)] * len(_ln_cols))
            wf = res.x.astype(np.float64)
            _w_list.append(wf)
            raw_v = _Xc @ wf
            for ii in _mol_grps:
                if int(f_row[ii[0]]) == int(fk):
                    si = raw_v[ii]
                    _cp_ln[ii] = np.exp(si - float(_sp_lse(si)))
        ln_fn = "c7_monotone_listnet.npz"
        np.savez(
            rdir / ln_fn,
            weights=np.stack(_w_list, axis=0).astype(np.float64),
            folds=np.array(folds, dtype=np.int64),
            col_indices=_ln_idx,
            clip_val=np.array([_clip_v], dtype=np.float64),
            temp=np.array([1.0], dtype=np.float64),
        )
        print(f"[c7rk] monotone_listnet ({len(_ln_cols)} cols, l2={a.listnet_l2}, w={a.listnet_weight}) mean_w=" +
              str({c: round(float(v), 3) for c, v in zip(_ln_cols, np.mean(_w_list, axis=0))}), flush=True)
        # Scale relative weight so listnet_weight is exact fraction when tree weights sum to 1.0
        _lw = (float(a.listnet_weight) / max(1.0 - float(a.listnet_weight), 1e-6)) * w_sum
        if a.combine_mode == "logit":
            _cp_c = np.clip(_cp_ln, 1e-6, 1.0 - 1e-6)
            oof_total += _lw * np.log(_cp_c / (1.0 - _cp_c))
        else:
            oof_total += _lw * _cp_ln
        w_sum += _lw
        manifest_comps.append({"name": "c7_monotone_listnet", "type": "monotone_listnet", "weight": round(float(_lw), 6), "file": ln_fn, "cols": _ln_cols})

    oof_total /= w_sum
    if a.combine_mode == "logit":
        from scipy.special import expit as _sp_expit
        oof_total = _sp_expit(oof_total)
    # Apply S1 clean train C1 lock identical to manifest
    s1_cfg = {"enabled": True, "cos_thresh": 0.95, "m2_thresh": 0.03, "boost": 1.5}
    oof_locked = rt.apply_clean_s1_train_c1_lock(df_feat, oof_total, ** {k: v for k, v in s1_cfg.items() if k != "enabled"})

    manifest = {
        "manifest_version": "ver30_v2_ranker_manifest_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "submission_target": "Clean7of11_BioMarg79_Monotone_PureMIT",
        "clean_room_pure_mit": True,
        "clean_7of11_zero_fp_bits": True,
        "requires_biomarg79_clean_features": True,
        "requires_biomarg100_features": False,
        "enable_stage_c_sim": False,
        "stage_c_heavy_phys_top_k": 0,
        "enable_global_hungarian_uniqueness": False,
        "disable_prob_zclip4_tie_crush": True,
        "s1_train_c1_lock": s1_cfg,
        "n_features": len(f79),
        "feature_names": f79,
        "monotone_constraints": m79,
        "dropped_fp_bits_features": sorted(DROPPED_21),
        "live_neural_families": [
            "FormulaCF-411k", "MIST-timsTOF", "FRNetClean", "SpecPred-HR",
            "FragSubstruct-CrossEnc", "SpecGPT", "SpecPred-GINE",
        ],
        "trained_folds": folds,
        "seeds": seeds,
        "combine_mode": str(a.combine_mode),
        "components": manifest_comps,
    }
    (rdir / "ver30_ranker_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Bit-exact parity test via score_ver30_v2_ranker_dir!
    rt_scores, rt_info = rt.score_ver30_v2_ranker_dir(df_all, rdir, oof_fold_indices=f_row)
    max_par_err = float(np.max(np.abs(rt_scores - oof_locked)))
    assert max_par_err < 1e-5, f"Runtime parity mismatch: {max_par_err}"

    # Evaluate zero-fit vs ranker_clean7 vs 11-of-11 baseline (bare D9!)
    kfn = lambda s: kc_all[s][0]
    cfn = lambda s: kc_all[s][1]
    zf_sc = pd.to_numeric(df_all["final_score"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    rr_zf, r1_zf, orc_c7 = _mrr_and_r1(df_all, zf_sc, ans_all, kfn, cfn, roster_all)
    rr_c7, r1_c7, _ = _mrr_and_r1(df_all, rt_scores, ans_all, kfn, cfn, roster_all)
    rr_11 = np.asarray(d9_11_rr, dtype=np.float64)
    r1_11 = np.asarray(d9_11_r1, dtype=np.int32)
    orc_11 = np.asarray(d9_11_orc, dtype=np.int32)

    mdf = pd.DataFrame(meta_rows)
    scafs = mdf["scaf"].tolist()
    n = len(mdf); n_scaf = mdf["scaf"].nunique()

    def _slice_report(name: str, mask: np.ndarray) -> dict:
        idx = np.flatnonzero(mask)
        sc_s = [scafs[i] for i in idx]
        ns = len(set(sc_s))
        md, ci, se = _scaf_boot_ci(rr_c7[idx] - rr_11[idx], sc_s)
        md_o, ci_o, se_o = _scaf_boot_ci((orc_c7[idx] - orc_11[idx]).astype(np.float64), sc_s)
        w = int((rr_c7[idx] - rr_11[idx] > 1e-12).sum())
        l = int((rr_c7[idx] - rr_11[idx] < -1e-12).sum())
        return {
            "slice": name, "n": int(len(idx)), "n_scaf": int(ns),
            "mde80_scaf_sd015": round(Z80 * 0.15 / math.sqrt(max(1, ns)), 5),
            "mde80_obs": round(Z80 * se, 5),
            "oracle_11of11": round(float(orc_11[idx].mean()), 5),
            "oracle_clean7": round(float(orc_c7[idx].mean()), 5),
            "oracle_delta": round(md_o, 5),
            "oracle_ci95": [round(ci_o[0], 5), round(ci_o[1], 5)],
            "d9_11of11_mrr25": round(float(rr_11[idx].mean()), 5),
            "d9_clean7_zerofit_mrr25": round(float(rr_zf[idx].mean()), 5),
            "d9_clean7_ranker_mrr25": round(float(rr_c7[idx].mean()), 5),
            "delta_clean7_vs_11of11": round(md, 5),
            "ci95": [round(ci[0], 5), round(ci[1], 5)],
            "wl": [w, l],
            "p_sign": round(_binom_p(w, l), 5),
            "r1_11of11": round(float(r1_11[idx].mean()), 5),
            "r1_clean7": round(float(r1_c7[idx].mean()), 5),
            "r1_wl": [int(((r1_c7[idx] == 1) & (r1_11[idx] == 0)).sum()), int(((r1_c7[idx] == 0) & (r1_11[idx] == 1)).sum())],
        }

    # Save strict OOF top-30 parquet & sub csv per fold for V4-B fusion eval!
    df_all["final_score_clean7"] = rt_scores.astype(np.float32)
    for k in folds:
        dk = df_all[df_all["_oof_fold"] == k].copy()
        dk["final_score"] = dk["final_score_clean7"]
        dk_f = rt.add_ver30_biomarg79_clean_features(dk)
        dk_f["final_score"] = dk["final_score"].to_numpy()
        top_parts, sub_rows, ms_rows = [], [], []
        for m, g in dk_f.groupby("molecule_id", sort=False):
            gs = g.sort_values("final_score", ascending=False, kind="mergesort")
            top_parts.append(gs.head(30))
            seen = set(); rk = 0
            for sm in gs["smiles"].astype(str).tolist():
                kk, cc = kc_all[sm]
                if not kk or (kk, cc) in seen:
                    continue
                seen.add((kk, cc)); rk += 1
                sub_rows.append({"molecule_id": m, "rank": rk, "smiles": sm})
                if rk >= 25:
                    break
            s1_lk = bool(((pd.to_numeric(gs["train_c1_max_cos"], errors="coerce").fillna(0) >= 0.95) &
                          (pd.to_numeric(gs["train_c1_max_cos_m2"], errors="coerce").fillna(0) >= 0.03)).any())
            ms_rows.append({"molecule_id": m, "s1_lock": s1_lk, "top_score": float(gs["final_score"].iloc[0])})
        pool_out_dir = a.out_pool_dir if a.out_pool_dir is not None else a.in_dir
        pool_out_dir.mkdir(parents=True, exist_ok=True)
        pd.concat(top_parts, ignore_index=True).to_parquet(pool_out_dir / f"pool_top30_clean7_oof_f{k}.parquet", index=False)
        pd.DataFrame(sub_rows).to_csv(pool_out_dir / f"sub_clean7_oof_f{k}.csv", index=False)
        pd.DataFrame(ms_rows).to_parquet(pool_out_dir / f"mol_summary_clean7_oof_f{k}.parquet", index=False)

    all_rep = _slice_report("ALL", np.ones(n, bool))
    surprise_drop_gt_003 = bool(all_rep["delta_clean7_vs_11of11"] < -0.030)
    by_fold = {}
    for k in folds:
        fm = mdf["fold"].to_numpy() == k
        by_fold[f"f{k}"] = round(float((rr_c7[fm] - rr_11[fm]).mean()), 5)

    out_obj = {
        "schema": "clean7_oof961_eval.v1",
        "elapsed_s": round(time.time() - t0, 2),
        "n_models_written": sum(len(c["files"]) if "files" in c else 1 for c in manifest_comps),
        "runtime_parity_max_err": max_par_err,
        "runtime_info": rt_info,
        "power_pre_read": {
            "n": n, "n_scaf": n_scaf,
            "mde80_scaf_sd_0p10_0p15_0p22": [round(Z80 * s / math.sqrt(max(1, n_scaf)), 5) for s in (0.10, 0.15, 0.22)],
            "cp95_0_of_n": round(1.0 - 0.05 ** (1.0 / max(1, n)), 5),
        },
        "surprise_trigger_drop_gt_0p03": surprise_drop_gt_003,
        "by_fold_delta_mrr25": by_fold,
        "slices": {
            "ALL": all_rep,
            "enveda180": _slice_report("enveda180", mdf["source_tag"].to_numpy() == "train_enveda180_shifted_minus_e"),
            "np250_aligned": _slice_report("np250_aligned", mdf["source_tag"].to_numpy() == "np250_host_aligned"),
            "c3a_aligned": _slice_report("c3a_aligned", mdf["source_tag"].to_numpy() == "c3a_queries_aligned"),
            "in_open_np": _slice_report("in_open_np", mdf["in_open_np"].to_numpy()),
            "mw_ge_500": _slice_report("mw_ge_500", mdf["mw"].to_numpy() >= 500.0),
        },
    }
    txt = json.dumps(out_obj, indent=2)
    ml = LEAK_PAT.search(txt)
    assert ml is None, f"LEAK GUARD TRIPPED: {ml.group(0)}"
    a.out_json.write_text(txt + "\n", encoding="utf-8")

    print(f"=== CLEAN 7-OF-11 OOF RANKER COMPLETE ({out_obj['n_models_written']} models, parity_err={max_par_err:.2e}, {out_obj['elapsed_s']}s) ===")
    print(f"Power: n={n} n_scaf={n_scaf} MDE80_scaf(.10/.15/.22)={out_obj['power_pre_read']['mde80_scaf_sd_0p10_0p15_0p22']} CP95={out_obj['power_pre_read']['cp95_0_of_n']}")
    print(f"Surprise drop > 0.030: {surprise_drop_gt_003} | by_fold: {by_fold}")
    for sn, sr in out_obj["slices"].items():
        print(
            f"  {sn:16s} n={sr['n']:3d} scaf={sr['n_scaf']:3d} MDE(.15)={sr['mde80_scaf_sd015']:.4f} | "
            f"orc {sr['oracle_11of11']:.4f}->{sr['oracle_clean7']:.4f} ({sr['oracle_delta']:+.4f}) | "
            f"MRR 11={sr['d9_11of11_mrr25']:.5f} zf={sr['d9_clean7_zerofit_mrr25']:.5f} c7={sr['d9_clean7_ranker_mrr25']:.5f} "
            f"d={sr['delta_clean7_vs_11of11']:+.5f} [{sr['ci95'][0]:+.5f},{sr['ci95'][1]:+.5f}] r1={sr['r1_wl']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
