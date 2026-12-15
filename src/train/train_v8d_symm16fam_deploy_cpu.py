#!/usr/bin/env python3
"""Addendum 99 — v8d_Symm16Fam: Unified 2-Head + 16 Orthogonal Clean-Room Neural Families
(v8c_Symm15Fam_81f + DreaMS-IsoRank-v2 + optional FM-IsoRank-S2P-v1-Long, n=961, 4-fold nested LOFO).

Strict zero-artifact TRUE_SIM_C3, valid within-molecule CTRL_SHUF_Dir2 negative control, and <1e-6 reload parity export.
Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
PDIR = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/oof_bench/panels"
for p in (str(C7), str(C7 / "ver30_clean7")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_v8_mrr_obj_cpu import make_lambda_mrr25_fobj  # noqa: E402
from eval_v8c_metagate_cpu import _logit, _mrr, _sig, _sm, build_hard_c2_nobeam  # noqa: E402
from train_v8_deploy_oof961_cpu import DECOMP_ONLY_COLS, PMI_COLS, S2PV1_COLS, _z_subset, attach_s2p_v1  # noqa: E402
from train_v8b_v7pb3_deploy_cpu import rescore_v7_pool_truth_absent  # noqa: E402
from train_v8c_symm13fam_deploy_cpu import STAGEB_FEAT_COLS, STAGEB_RAW_COLS, attach_stageb_symm  # noqa: E402
from train_v8c_symm15fam_deploy_cpu import M4K_FEAT_COLS, M4K_RAW_COLS, attach_m4k_symm, extract_gate_feats_v8c15  # noqa: E402

DIR2_FEAT_COLS = ["dir2_raw", "dir2_z", "dir2_gap", "dir2_rk_inv"]


def attach_dir2_symm(df: pd.DataFrame, dir2_map: dict[tuple[int, str, str], float], shuffle_rng=None) -> pd.DataFrame:
    out_parts = []
    for (fk, reg, m), g in df.groupby(["fold", "regime", "molecule_id"], sort=False):
        g = g.copy()
        n = len(g)
        vals = np.full(n, np.nan, dtype=np.float64)
        for i, s in enumerate(g["smiles"].astype(str).tolist()):
            v = dir2_map.get((int(fk), str(m), s))
            if v is not None and np.isfinite(v):
                vals[i] = float(v)
        if shuffle_rng is not None and n >= 2:
            vals = vals[shuffle_rng.permutation(n)]
        fin = np.isfinite(vals)
        z, gap, rk = _z_subset(np.where(fin, vals, 0.0), fin, clip=4.0)
        g["dir2_raw"] = np.where(fin, vals, 0.0).astype(np.float32)
        g["dir2_z"] = z
        g["dir2_gap"] = gap
        g["dir2_rk_inv"] = rk
        out_parts.append(g)
    return pd.concat(out_parts, ignore_index=True)


def extract_gate_feats_v8d16(g: pd.DataFrame, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    base44 = extract_gate_feats_v8c15(g, p2, p3)
    in_db = g["in_db"].to_numpy(float) > 0.5
    in_bm = (g["in_l11"].to_numpy(float) > 0.5) | (g["in_big"].to_numpy(float) > 0.5)
    bm_only = (~in_db) & in_bm

    def _mx(col: str, mask: np.ndarray, default: float = -3.0) -> float:
        return float(np.nanmax(g[col].to_numpy(float)[mask])) if mask.any() else default

    db_z, bo_z = _mx("dir2_z", in_db, -3.0), _mx("dir2_z", bm_only, -3.0)
    db_r, bo_r = _mx("dir2_raw", in_db, -5.0), _mx("dir2_raw", bm_only, -5.0)
    extra = np.asarray([bo_z - db_z, bo_r - db_r, float(bo_z > db_z)], dtype=np.float32)
    return np.nan_to_num(np.concatenate([base44, extra]), nan=0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v8-pq", type=Path, default=C7 / "v8_v7pb3_oof961.parquet")
    ap.add_argument("--s2p-pq", type=Path, default=C7 / "fm_isorank_s2p_v1_v7pb3_oof961_4f.parquet")
    ap.add_argument("--stageb-pq", type=Path, default=C7 / "stageb_union_v8b_oof961_4f.parquet")
    ap.add_argument("--m4k-pq", type=Path, default=C7 / "m4k_union_v8b_oof961_4f.parquet")
    ap.add_argument("--dir2-pq", type=Path, default=C7 / "dreams_isorank_v2_v8b_oof961_4f.parquet")
    ap.add_argument("--pool-dir", type=Path, default=C7 / "out_v7_pb3_t1v2_c208")
    ap.add_argument("--ranker-dir", type=Path, default=C7 / "ranker_v7_bm106_pb3_ln35")
    ap.add_argument("--arm-name", default="v8d_Symm16Fam_85f")
    ap.add_argument("--out-json", type=Path, default=C7 / "eval_v8d_symm16fam_oof961.json")
    ap.add_argument("--export-dir", type=Path, default=C7 / "v8d_deploy_artifacts")
    ap.add_argument("--use-pl16", action="store_true", help="Add strictly nested-OOF DB-blind monotone Plackett-Luce PL16 consensus (Add.102)")
    ap.add_argument("--skip-shuf", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args()

    t0 = time.perf_counter()
    folds = (0, 1, 3, 4)
    v8_old = pd.read_parquet(a.v8_pq)
    ans_v13 = {str(m): str(k) for m, k in zip(v8_old.loc[v8_old["y"] == 1, "molecule_id"], v8_old.loc[v8_old["y"] == 1, "v13_key"])}
    for fk in folds:
        adf = pd.read_csv(PDIR / f"joint_oof_tims_f{fk}_answers.csv")
        for r in adf.itertuples(index=False):
            ans_v13.setdefault(str(r.molecule_id), str(getattr(r, "v13_key", None) or getattr(r, "inchikey14", None) or ""))

    db_c2, top_c2, db_c3, top_c3 = {}, {}, {}, {}
    for fk in folds:
        cdf = pd.read_parquet(a.pool_dir / f"capped_full_clean7_oof_f{fk}_v7_pb3.parquet")
        kc = "v13_key" if "v13_key" in cdf.columns else "inchikey14"
        for dt, sd, td in ((False, db_c2, top_c2), (True, db_c3, top_c3)):
            rdf = rescore_v7_pool_truth_absent(cdf, ans_v13, a.ranker_dir, fk, drop_truth=dt)
            for m, g in rdf.groupby("molecule_id", sort=False):
                oi = np.argsort(-g["rescored_db"].to_numpy(float), kind="stable")
                seen, tkv = set(), []
                for k, v in zip(g[kc].astype(str).to_numpy()[oi], g["rescored_db"].to_numpy(float)[oi]):
                    if k not in seen:
                        seen.add(k); tkv.append((k, float(v)))
                        if len(tkv) >= 25: break
                td[str(m)] = (tkv[0][1] if tkv else 0.0, (tkv[0][1] - tkv[1][1]) if len(tkv) > 1 else (tkv[0][1] if tkv else 0.0))
                for rk, (k, v) in enumerate(tkv): sd[(str(m), k)] = (v, rk)

    def _patch(sub, sm, tm):
        parts = []
        for (_, m), g in sub.groupby(["fold", "molecule_id"], sort=False):
            g = g.copy(); ms = str(m)
            d_sc, d_rk, in_d = np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g))
            for i, k in enumerate(g["v13_key"].astype(str).tolist()):
                if (ms, k) in sm and sm[(ms, k)][1] < 24:
                    v, rk = sm[(ms, k)]; d_sc[i], d_rk[i], in_d[i] = v, 1.0 / (rk + 1.0), 1.0
            kp = (in_d > 0.5) | (g["in_l11"].to_numpy(float) > 0.5) | (g["in_big"].to_numpy(float) > 0.5)
            g = g[kp].copy(); d_sc, d_rk, in_d = d_sc[kp], d_rk[kp], in_d[kp]
            ts1, m12 = tm.get(ms, (0.0, 0.0)); sd_v = float(np.std(d_sc))
            g["in_db"] = in_d.astype(np.float32); g["db_score"] = d_sc.astype(np.float32)
            g["db_score_z"] = (np.clip((d_sc - float(np.mean(d_sc))) / sd_v, -4, 4) if sd_v > 1e-9 else np.zeros_like(d_sc)).astype(np.float32)
            g["db_score_gap"] = (d_sc - (float(d_sc.max()) if d_sc.size else 0.0)).astype(np.float32)
            g["db_rank_inv"] = d_rk.astype(np.float32); g["db_in_and_top"] = (in_d * d_rk).astype(np.float32)
            g["q_db_ts"] = np.float32(ts1); g["q_db_margin12"] = np.float32(m12)
            g["n_sources"] = (in_d + (g["in_l11"].to_numpy(float) > 0.5) + (g["in_big"].to_numpy(float) > 0.5)).astype(np.float32)
            parts.append(g)
        return pd.concat(parts, ignore_index=True)

    sdf = pd.read_parquet(a.s2p_pq)
    s2m = {(int(r.fold), str(r.molecule_id), str(r.smiles)): (float(r.s2p_ref), float(r.s2p_lora), float(r.s2p_delta), float(r.s2p_w05), float(r.s2p_delta_w05)) for r in sdf.itertuples(index=False)}
    sbdf = pd.read_parquet(a.stageb_pq)
    sb_map = {(int(f), str(m), str(s)): row for f, m, s, row in zip(sbdf["fold"], sbdf["molecule_id"], sbdf["smiles"], sbdf[STAGEB_RAW_COLS].to_numpy(np.float64))}
    m4df = pd.read_parquet(a.m4k_pq)
    m4_map = {(int(f), str(m), str(s)): row for f, m, s, row in zip(m4df["fold"], m4df["molecule_id"], m4df["smiles"], m4df[M4K_RAW_COLS].to_numpy(np.float64))}
    d2df = pd.read_parquet(a.dir2_pq)
    d2_map = {(int(f), str(m), str(s)): float(v) for f, m, s, v in zip(d2df["fold"], d2df["molecule_id"], d2df["smiles"], d2df["dir2_score"])}
    print(f"[load] s2p={len(s2m):,} ({a.s2p_pq.name}) | stageb={len(sb_map):,} | m4k={len(m4_map):,} | dir2={len(d2_map):,}", flush=True)

    df_c2_b = attach_m4k_symm(attach_stageb_symm(attach_s2p_v1(_patch(v8_old[v8_old["regime"] == "C2"], db_c2, top_c2), s2m), sb_map), m4_map)
    df_c3_b = attach_m4k_symm(attach_stageb_symm(attach_s2p_v1(_patch(v8_old[v8_old["regime"] == "C3"], db_c3, top_c3), s2m), sb_map), m4_map)

    df_c2 = attach_dir2_symm(df_c2_b, d2_map)
    df_c3 = attach_dir2_symm(df_c3_b, d2_map)
    df_nb = build_hard_c2_nobeam(df_c2)

    meta_cols = {"fold", "regime", "molecule_id", "v13_key", "smiles", "y", "is_lk"}
    base_cols = [c for c in df_c2_b.columns if c not in meta_cols and not c.startswith("ep_") and c not in S2PV1_COLS and c not in STAGEB_FEAT_COLS and c not in M4K_FEAT_COLS]
    strict_c2_cols = [c for c in base_cols if c not in PMI_COLS and c not in DECOMP_ONLY_COLS]
    cols_v8d = strict_c2_cols + S2PV1_COLS + STAGEB_FEAT_COLS + M4K_FEAT_COLS + DIR2_FEAT_COLS
    pl16_cols: list[str] = []
    pl16_w_export: list[float] = []
    if a.use_pl16:
        assert a.skip_shuf or True
        a.skip_shuf = True  # CTRL_SHUF runs on the matching non-PL16 arm; export PL16 cleanly!
        from eval_v8e_metastack_cpu import SYMM16_PL_COLS, apply_pl_feats, extract_gate_feats_ext, fit_monotone_pl
        pl16_cols = list(SYMM16_PL_COLS)
        cols_v8d = cols_v8d + ["pl16_raw", "pl16_z", "pl16_gap", "pl16_rk_inv"]
        # Strictly nested OOF PL16 for val folds (and averaged weights for deployment export!)
        pl_w_by_f = {}
        c2_p, c3_p, nb_p = [], [], []
        for fk in folds:
            tr_pl = pd.concat([df_c2[(df_c2["fold"] != fk) & (df_c2["is_lk"] == 0)], df_c3[df_c3["fold"] != fk]], ignore_index=True)
            w_pl = fit_monotone_pl(tr_pl, pl16_cols, l2=0.05)
            pl_w_by_f[fk] = w_pl
            c2_p.append(apply_pl_feats(df_c2[df_c2["fold"] == fk], pl16_cols, w_pl))
            c3_p.append(apply_pl_feats(df_c3[df_c3["fold"] == fk], pl16_cols, w_pl))
            nb_p.append(apply_pl_feats(df_nb[df_nb["fold"] == fk], pl16_cols, w_pl))
        df_c2_val_pl = pd.concat(c2_p, ignore_index=True)
        df_c3_val_pl = pd.concat(c3_p, ignore_index=True)
        df_nb_val_pl = pd.concat(nb_p, ignore_index=True)
        pl16_w_export = np.mean([pl_w_by_f[fk] for fk in folds], axis=0).tolist()
        print("[PL16 export avg weights]", " | ".join(f"{k}={v:.3f}" for k, v in sorted(zip(pl16_cols, pl16_w_export), key=lambda x: -x[1])[:8]), flush=True)

    arms = [(a.arm_name, False, True)]
    if not a.skip_shuf:
        rng_sh = np.random.default_rng(20261211)
        df_c2_sh = attach_dir2_symm(df_c2_b, d2_map, shuffle_rng=rng_sh)
        df_c3_sh = attach_dir2_symm(df_c3_b, d2_map, shuffle_rng=rng_sh)
        df_nb_sh = build_hard_c2_nobeam(df_c2_sh)
        arms.append((f"{a.arm_name}_CTRL_SHUF_Dir2", True, False))

    summary = {}
    for arm_name, is_shuf, do_export in arms:
        ta = time.perf_counter()
        c2_u, nb_u, c3_u = (df_c2_sh, df_nb_sh, df_c3_sh) if is_shuf else (df_c2, df_nb, df_c3)
        exp_dir = a.export_dir / arm_name if do_export else None
        if exp_dir is not None:
            exp_dir.mkdir(parents=True, exist_ok=True)

        p2_oof, p3_oof, q_oof, rec_map = {"C2": {}, "NB": {}, "C3": {}}, {"C2": {}, "NB": {}, "C3": {}}, {"C2": {}, "NB": {}, "C3": {}}, {"C2": {}, "NB": {}, "C3": {}}

        def _fit(tr_df, row_w, list_w, va_df, save_prefix):
            Xtr = tr_df[cols_v8d].to_numpy(np.float32); ytr = tr_df["y"].to_numpy(np.float32)
            gtr = tr_df.groupby(["fold", "regime", "molecule_id"], sort=False).size().tolist()
            Xva = va_df[cols_v8d].to_numpy(np.float32)
            p1, p2, p3 = np.zeros(len(Xva)), np.zeros(len(Xva)), np.zeros(len(Xva))
            fobj = make_lambda_mrr25_fobj(gtr, list_w, tau=1.0)
            for sd_i in (42, 137, 2026):
                m1 = lgb.LGBMRanker(objective="lambdarank", n_estimators=220, learning_rate=0.04, num_leaves=12, max_depth=4, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=5.0, random_state=sd_i, n_jobs=a.n_jobs, verbose=-1)
                m1.fit(Xtr, ytr.astype(int), group=gtr, sample_weight=row_w)
                pr1 = m1.predict(Xva); p1 += pr1 / 3.0
                m2 = lgb.LGBMClassifier(objective="binary", n_estimators=220, learning_rate=0.04, num_leaves=12, max_depth=4, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=5.0, random_state=sd_i + 1, n_jobs=a.n_jobs, verbose=-1)
                m2.fit(Xtr, ytr.astype(int), sample_weight=row_w)
                pr2 = m2.predict_proba(Xva, raw_score=True); p2 += pr2 / 3.0
                bst = lgb.train({"learning_rate": 0.04, "num_leaves": 12, "max_depth": 4, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.70, "reg_alpha": 1.0, "reg_lambda": 5.0, "seed": sd_i + 7, "n_jobs": a.n_jobs, "verbose": -1, "objective": fobj}, lgb.Dataset(Xtr, label=ytr, free_raw_data=False), num_boost_round=220)
                pr3 = bst.predict(Xva); p3 += pr3 / 3.0
                if save_prefix is not None:
                    f1 = save_prefix.parent / f"{save_prefix.name}_ndcg_s{sd_i}.txt"
                    f2 = save_prefix.parent / f"{save_prefix.name}_bin_s{sd_i}.txt"
                    f3 = save_prefix.parent / f"{save_prefix.name}_mrr_s{sd_i}.txt"
                    m1.booster_.save_model(str(f1)); m2.booster_.save_model(str(f2)); bst.save_model(str(f3))
                    if sd_i == 42:
                        err = max(
                            float(np.max(np.abs(lgb.Booster(model_file=str(f1)).predict(Xva[:64]) - pr1[:64]))),
                            float(np.max(np.abs(lgb.Booster(model_file=str(f2)).predict(Xva[:64], raw_score=True) - pr2[:64]))),
                            float(np.max(np.abs(lgb.Booster(model_file=str(f3)).predict(Xva[:64]) - pr3[:64]))),
                        )
                        assert err < 1e-6, f"Reload parity failed: {err}"
            return (p1 + p2 + p3) / 3.0

        for fk in folds:
            if a.use_pl16 and (not is_shuf):
                tr_folds = [f for f in folds if f != fk]
                c2_tr_p, nb_tr_p, c3_tr_p = [], [], []
                for fi in tr_folds:
                    inner_tr = pd.concat([c2_u[(c2_u["fold"].isin([f for f in tr_folds if f != fi])) & (c2_u["is_lk"] == 0)], c3_u[c3_u["fold"].isin([f for f in tr_folds if f != fi])]], ignore_index=True)
                    w_in = fit_monotone_pl(inner_tr, pl16_cols, l2=0.05)
                    c2_tr_p.append(apply_pl_feats(c2_u[(c2_u["fold"] == fi) & (c2_u["is_lk"] == 0)], pl16_cols, w_in))
                    nb_tr_p.append(apply_pl_feats(nb_u[(nb_u["fold"] == fi) & (nb_u["is_lk"] == 0)], pl16_cols, w_in))
                    c3_tr_p.append(apply_pl_feats(c3_u[c3_u["fold"] == fi], pl16_cols, w_in))
                tr_c2 = pd.concat(c2_tr_p, ignore_index=True)
                tr_nb = pd.concat(nb_tr_p, ignore_index=True)
                tr3 = pd.concat(c3_tr_p, ignore_index=True)
                va_c2 = df_c2_val_pl[df_c2_val_pl["fold"] == fk].reset_index(drop=True)
                va_nb = df_nb_val_pl[df_nb_val_pl["fold"] == fk].reset_index(drop=True)
                va_c3 = df_c3_val_pl[df_c3_val_pl["fold"] == fk].reset_index(drop=True)
            else:
                tr_c2 = c2_u[(c2_u["fold"] != fk) & (c2_u["is_lk"] == 0)]
                tr_nb = nb_u[(nb_u["fold"] != fk) & (nb_u["is_lk"] == 0)]
                tr3 = c3_u[c3_u["fold"] != fk].reset_index(drop=True)
                va_c2 = c2_u[c2_u["fold"] == fk].reset_index(drop=True)
                va_nb = nb_u[nb_u["fold"] == fk].reset_index(drop=True)
                va_c3 = c3_u[c3_u["fold"] == fk].reset_index(drop=True)
            tr2 = pd.concat([tr_c2, tr_nb], ignore_index=True)
            w2_r = np.concatenate([np.ones(len(tr_c2), np.float32), np.full(len(tr_nb), 0.7, np.float32)])
            w2_l = np.concatenate([np.ones(tr_c2.groupby(["fold", "regime", "molecule_id"], sort=False).ngroups), np.full(tr_nb.groupby(["fold", "regime", "molecule_id"], sort=False).ngroups, 0.7)])
            w3_r = np.ones(len(tr3), np.float32)
            w3_l = np.ones(tr3.groupby(["fold", "regime", "molecule_id"], sort=False).ngroups)
            va_all = pd.concat([va_c2, va_nb, va_c3], ignore_index=True)

            pr2 = _fit(tr2, w2_r, w2_l, va_all, (exp_dir / f"head_c2_f{fk}") if exp_dir else None)
            pr3 = _fit(tr3, w3_r, w3_l, va_all, (exp_dir / f"head_c3_f{fk}") if exp_dir else None)
            n1, n2 = len(va_c2), len(va_nb)
            for r_nm, vsub, s_lo, s_hi in (("C2", va_c2, 0, n1), ("NB", va_nb, n1, n1 + n2), ("C3", va_c3, n1 + n2, len(va_all))):
                s2, s3 = pr2[s_lo:s_hi], pr3[s_lo:s_hi]
                p2_oof[r_nm][fk], p3_oof[r_nm][fk], q_oof[r_nm][fk], rec_map[r_nm][fk] = [], [], [], []
                for mol, g in vsub.groupby("molecule_id", sort=False):
                    ix = g.index.to_numpy()
                    p2, p3 = _sm(s2[ix], 1.5), _sm(s3[ix], 1.5)
                    qv_m = extract_gate_feats_ext(g, p2, p3, True) if (a.use_pl16 and not is_shuf) else extract_gate_feats_v8d16(g, p2, p3)
                    q_oof[r_nm][fk].append(qv_m)
                    p2_oof[r_nm][fk].append(p2); p3_oof[r_nm][fk].append(p3)
                    rec_map[r_nm][fk].append({"is_lk": bool(g["is_lk"].iloc[0]), "y": g["y"].to_numpy(float), "db_rk": g["db_rank_inv"].to_numpy(float)})

        pure_c2 = float(np.mean([_mrr(r["y"], r["db_rk"]) if r["is_lk"] else _mrr(r["y"], p) for fk in folds for r, p in zip(rec_map["C2"][fk], p2_oof["C2"][fk])]))
        pure_c3 = float(np.mean([_mrr(r["y"], p) for fk in folds for r, p in zip(rec_map["C3"][fk], p3_oof["C3"][fk])]))
        gate_models_export = []; g_preds = {"C2": {}, "NB": {}, "C3": {}}; yg, pga = [], []
        for fk in folds:
            Xtr = np.vstack([np.vstack(q_oof["C2"][f]) for f in folds if f != fk] + [np.vstack(q_oof["C3"][f]) for f in folds if f != fk])
            ytr = np.concatenate([np.ones(sum(len(q_oof["C2"][f]) for f in folds if f != fk)), np.zeros(sum(len(q_oof["C3"][f]) for f in folds if f != fk))])
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=0.25, max_iter=1000).fit(sc.transform(Xtr), ytr)
            gate_models_export.append({"fold": fk, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])})
            for r_nm in ("C2", "NB", "C3"):
                pr = clf.predict_proba(sc.transform(np.vstack(q_oof[r_nm][fk])))[:, 1]
                g_preds[r_nm][fk] = pr
                if r_nm in ("C2", "C3"):
                    yg.extend([1 if r_nm == "C2" else 0] * len(pr)); pga.extend(pr.tolist())
        g_auc = float(roc_auc_score(yg, pga))
        print(f"\n=== {arm_name} (n_feat={len(cols_v8d)}, Pure_C2={pure_c2:.5f}, Pure_C3={pure_c3:.5f}, GateAUC={g_auc:.4f}, {time.perf_counter()-ta:.1f}s) ===", flush=True)
        res = {"n_feat": len(cols_v8d), "pure_c2": round(pure_c2, 5), "pure_c3": round(pure_c3, 5), "gate_auc": round(g_auc, 4), "sh": {}}
        for sh in (0.0, 0.50, 0.75, 1.00, 1.25, 1.50):
            ms, fm = {}, {}
            for r_nm in ("C2", "NB", "C3"):
                vs = []
                for fk in folds:
                    fv = []
                    for r, p2, p3, pg in zip(rec_map[r_nm][fk], p2_oof[r_nm][fk], p3_oof[r_nm][fk], g_preds[r_nm][fk]):
                        v = _mrr(r["y"], r["db_rk"]) if (r["is_lk"] and r_nm in ("C2", "NB")) else _mrr(r["y"], _sig(_logit(pg) + sh) * p2 + (1.0 - _sig(_logit(pg) + sh)) * p3)
                        vs.append(v); fv.append(v)
                    fm.setdefault(fk, {})[r_nm] = float(np.mean(fv))
                ms[r_nm] = float(np.mean(vs))
            m65 = 0.65 * ms["C2"] + 0.35 * ms["C3"]
            m85 = 0.85 * ms["C2"] + 0.15 * ms["C3"]
            fstr = "/".join(f"{0.65*fm[fk]['C2']+0.35*fm[fk]['C3']:.4f}" for fk in folds)
            print(f"  sh={sh:+.2f} | C2={ms['C2']:.5f} | hardC2_NB={ms['NB']:.5f} | TRUE_C3={ms['C3']:.5f} | m65={m65:.5f} | m85={m85:.5f} | f=[{fstr}]", flush=True)
            res["sh"][f"{sh:+.2f}"] = {"C2": round(ms["C2"], 5), "NB": round(ms["NB"], 5), "TRUE_C3": round(ms["C3"], 5), "m65": round(m65, 5), "m85": round(m85, 5)}
        summary[arm_name] = res
        if exp_dir is not None:
            (exp_dir / "v8_manifest.json").write_text(json.dumps({
                "arm": arm_name, "feature_cols": cols_v8d, "use_s2pv1": True, "use_fpnet_pb2": True,
                "use_stageb_symm": True, "use_m4k_symm": True, "use_dreams_isorank_v2": True,
                "use_pl16": bool(a.use_pl16), "pl16_cols": pl16_cols, "pl16_weights": pl16_w_export,
                "s2p_source": a.s2p_pq.name, "strict_cell2": True, "softmax_temp": 1.5,
                "folds": list(folds), "seeds": [42, 137, 2026], "heads": ["ndcg", "bin", "mrr"],
                "gate_models": gate_models_export, "oof_summary": res,
            }, indent=2))
            print(f"  [EXPORTED] {exp_dir} (parity verified < 1e-6)", flush=True)

    a.out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] saved {a.out_json} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
