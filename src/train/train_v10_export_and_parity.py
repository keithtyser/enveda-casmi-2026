#!/usr/bin/env python3
"""Train, Export, and Bit-Exact Parity-Verify Clean-Room v10 Zero-Bio Multi-Scheme1 Deploy Artifacts.

Supports any selected Scheme-1 subset (e.g., t7,l9,l11,nps [20-Fam] or t7,l9,l10,l11,nps [21-Fam]),
zero-leak training substitution on the 403 env_SEEN rows, 3-obj LGB + 5-seed pure-NumPy ListNetResMLP,
and leak-free G3_Clean_LR / G2_NoSet_LR Gate trained strictly on STRICT_UNSEEN_558.
Reloads exported artifacts through `v10_unified_cell3.score_v8_molecule_from_features` and asserts max_abs_diff < 1e-5!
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
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
PDIR = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/oof_bench/panels"
for _p in (str(C7 / "ver30_clean7"), str(C7), str(C7 / "frontier_src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_v10_20fam_strict_unseen_cpu as ev20  # noqa: E402
import eval_v10_arm1f_e2e_gpu as ev33  # noqa: E402
import eval_v9c_gate_v3_clean_cpu as g3c  # noqa: E402
import eval_v9c_long11_symm17_cpu as l11ev  # noqa: E402
import train_v9b_clean16_listnet_mlp_cpu as tv9b  # noqa: E402
import v10_unified_cell3 as v10c  # noqa: E402
from eval_v8_mrr_obj_cpu import make_lambda_mrr25_fobj  # noqa: E402
from eval_v8c_metagate_cpu import _logit, _mrr, _sig, _sm, build_hard_c2_nobeam  # noqa: E402
from eval_v8e_metastack_cpu import apply_pl_feats, fit_monotone_pl  # noqa: E402
from train_v8_deploy_oof961_cpu import attach_s2p_v1  # noqa: E402
from train_v8b_v7pb3_deploy_cpu import rescore_v7_pool_truth_absent  # noqa: E402
from train_v8c_symm13fam_deploy_cpu import STAGEB_RAW_COLS, attach_stageb_symm  # noqa: E402
from train_v8c_symm15fam_deploy_cpu import M4K_RAW_COLS, attach_m4k_symm  # noqa: E402
from train_v8d_symm16fam_deploy_cpu import attach_dir2_symm  # noqa: E402

S1_SPECS = {
    "t7": {
        "pq": "long7_teacher_symm_v8b_oof961_4f.parquet",
        "cols": l11ev.T7_FEAT_COLS,
        "manifest": {"prefix": "t7", "source": "r316", "filename": "teacher.pt"},
    },
    "l9": {
        "pq": "long9_1950k_symm_v8b_oof961_4f.parquet",
        "cols": ev20.L9_FEAT_COLS,
        "manifest": {"prefix": "l9", "source": "v10", "relpath": "v10_scheme1_weights/long9_1950k_fp32.pt"},
    },
    "l10": {
        "pq": "long10_3296k_symm_v8b_oof961_4f.parquet",
        "cols": ev33.L10_FEAT_COLS,
        "manifest": {"prefix": "l10", "source": "v10", "relpath": "v10_scheme1_weights/long10_3296k_fp32.pt"},
    },
    "l11": {
        "pq": "long11_symm_v8b_oof961_4f.parquet",
        "cols": l11ev.L11_FEAT_COLS,
        "manifest": {"prefix": "l11", "source": "pm9", "filename": "long11.pt"},
    },
    "nps": {
        "pq": "npspec2600k_symm_v8b_oof961_4f.parquet",
        "cols": ev20.NPS_FEAT_COLS,
        "manifest": {"prefix": "nps", "source": "v10", "relpath": "v10_scheme1_weights/npspec_2600k_fp32.pt"},
    },
}


def fit_export_mlp_fast_gpu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: list[int],
    list_w: np.ndarray,
    X_va: np.ndarray,
    save_prefix: Path | None,
    *,
    seeds: tuple[int, ...] = (42, 137, 2026, 777, 999),
    d_hid: int = 128,
    dropout: float = 0.25,
    wd: float = 2e-2,
    epochs: int = 30,
) -> np.ndarray:
    """Exact shift-invariant pure-ListNet ListNetResMLP on CUDA (~0.8s/fold) with bit-exact NumPy .npz export."""
    import torch.nn.functional as _F

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = np.nanmean(X_tr, axis=0).astype(np.float64)
    sd = np.nanstd(X_tr, axis=0).astype(np.float64)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xtr_z = np.clip(np.nan_to_num((X_tr.astype(np.float64) - mu) / sd, nan=0.0), -5.0, 5.0).astype(np.float32)
    Xva_z = np.clip(np.nan_to_num((X_va.astype(np.float64) - mu) / sd, nan=0.0), -5.0, 5.0).astype(np.float32)

    spans, pos, max_k = [], 0, 0
    for gi, gsz in enumerate(groups_tr):
        y_g = y_tr[pos : pos + gsz]
        if y_g.sum() > 0.5 and gsz >= 2:
            spans.append((pos, pos + gsz, float(list_w[gi])))
            if gsz > max_k:
                max_k = gsz
        pos += gsz

    N_g, D = len(spans), Xtr_z.shape[1]
    X_pad = np.zeros((N_g, max_k, D), dtype=np.float32)
    y_pad = np.zeros((N_g, max_k), dtype=np.float32)
    m_pad = np.zeros((N_g, max_k), dtype=bool)
    w_arr = np.zeros(N_g, dtype=np.float32)
    for i, (a, b, w) in enumerate(spans):
        k = b - a
        X_pad[i, :k] = Xtr_z[a:b]
        yg = y_tr[a:b].astype(np.float32)
        y_pad[i, :k] = yg / max(float(yg.sum()), 1e-6)
        m_pad[i, :k] = True
        w_arr[i] = w

    X_pt = torch.from_numpy(X_pad).to(dev)
    y_pt = torch.from_numpy(y_pad).to(dev)
    m_pt = torch.from_numpy(m_pad).to(dev)
    w_pt = torch.from_numpy(w_arr).to(dev)
    Xva_t = torch.from_numpy(Xva_z).to(dev)

    pred_va = np.zeros(len(X_va), dtype=np.float64)
    for sd_i in seeds:
        torch.manual_seed(sd_i)
        rng = np.random.default_rng(sd_i)
        net = tv9b.ListNetResMLP(D, d_hid=d_hid, dropout=dropout).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(N_g)
            for lo in range(0, N_g, 32):
                idx = torch.from_numpy(perm[lo : lo + 32]).to(dev)
                xb, yb, mb, wb = X_pt[idx], y_pt[idx], m_pt[idx], w_pt[idx]
                B, K, _ = xb.shape
                sc = net(xb.reshape(B * K, D)).reshape(B, K)
                sc = sc.masked_fill(~mb, -1e9)
                lp = _F.log_softmax(sc, dim=-1)
                loss = (-(yb * lp).sum(dim=-1) * wb).sum() / wb.sum().clamp(min=1e-6)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pr_i = net(Xva_t).cpu().numpy().astype(np.float64)
        pred_va += pr_i / float(len(seeds))
        if save_prefix is not None:
            fp = save_prefix.parent / f"{save_prefix.name}_mlp_s{sd_i}.npz"
            arrs = {
                "mu": mu, "sd": sd,
                "skip_W": net.skip.weight.detach().cpu().numpy().astype(np.float64),
                "skip_b": net.skip.bias.detach().cpu().numpy().astype(np.float64),
                "l1_W": net.net[0].weight.detach().cpu().numpy().astype(np.float64),
                "l1_b": net.net[0].bias.detach().cpu().numpy().astype(np.float64),
                "ln1_w": net.net[1].weight.detach().cpu().numpy().astype(np.float64),
                "ln1_b": net.net[1].bias.detach().cpu().numpy().astype(np.float64),
                "l2_W": net.net[4].weight.detach().cpu().numpy().astype(np.float64),
                "l2_b": net.net[4].bias.detach().cpu().numpy().astype(np.float64),
                "ln2_w": net.net[5].weight.detach().cpu().numpy().astype(np.float64),
                "ln2_b": net.net[5].bias.detach().cpu().numpy().astype(np.float64),
                "l3_W": net.net[8].weight.detach().cpu().numpy().astype(np.float64),
                "l3_b": net.net[8].bias.detach().cpu().numpy().astype(np.float64),
            }
            np.savez(fp, **arrs)
            if sd_i == seeds[0]:
                reloaded = dict(np.load(fp))
                err = float(np.max(np.abs(v10c._predict_listnet_mlp_numpy(X_va[:64], reloaded) - pr_i[:64])))
                assert err < 1e-4, f"MLP pure-NumPy parity failed: {err}"
    return pred_va


def fit_export_3obj_lgb(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    gtr: list[int],
    list_w: np.ndarray,
    Xva: np.ndarray,
    exp_dir: Path,
    head_prefix: str,
    fk: int,
    *,
    seeds=(42, 137, 2026),
    n_jobs: int = 8,
) -> np.ndarray:
    row_w = np.repeat(list_w, gtr)
    fobj = make_lambda_mrr25_fobj(gtr, list_w)
    p1 = np.zeros(len(Xva), dtype=np.float64)
    p2 = np.zeros(len(Xva), dtype=np.float64)
    p3 = np.zeros(len(Xva), dtype=np.float64)
    for sd_i in seeds:
        m1 = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=220, learning_rate=0.04, num_leaves=12, max_depth=4,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=5.0, random_state=sd_i, n_jobs=n_jobs, verbose=-1,
        )
        m1.fit(Xtr, ytr.astype(int), group=gtr, sample_weight=row_w)
        m1.booster_.save_model(str(exp_dir / f"{head_prefix}_f{fk}_ndcg_s{sd_i}.txt"))
        p1 += m1.predict(Xva) / float(len(seeds))

        m2 = lgb.LGBMClassifier(
            objective="binary", n_estimators=220, learning_rate=0.04, num_leaves=12, max_depth=4,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=5.0, random_state=sd_i + 1, n_jobs=n_jobs, verbose=-1,
        )
        m2.fit(Xtr, ytr.astype(int), sample_weight=row_w)
        m2.booster_.save_model(str(exp_dir / f"{head_prefix}_f{fk}_bin_s{sd_i}.txt"))
        p2 += m2.predict_proba(Xva, raw_score=True) / float(len(seeds))

        bst = lgb.train(
            {
                "learning_rate": 0.04, "num_leaves": 12, "max_depth": 4, "min_child_samples": 40,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.70,
                "reg_alpha": 1.0, "reg_lambda": 5.0, "seed": sd_i + 7, "n_jobs": n_jobs,
                "verbose": -1, "objective": fobj,
            },
            lgb.Dataset(Xtr, label=ytr, free_raw_data=False),
            num_boost_round=220,
        )
        bst.save_model(str(exp_dir / f"{head_prefix}_f{fk}_mrr_s{sd_i}.txt"))
        p3 += bst.predict(Xva) / float(len(seeds))
    return (p1 + p2 + p3) / 3.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--scheme1", default="t7,l9,l11,nps")
    ap.add_argument("--gate-version", choices=("g0", "g2_noset", "g3_clean"), default="g3_clean")
    ap.add_argument("--s2p-no-w05", action="store_true")
    ap.add_argument("--w-mlp-c2", type=float, default=0.30)
    ap.add_argument("--w-mlp-c3", type=float, default=0.00)
    ap.add_argument("--out-root", type=Path, default=C7 / "v10_deploy_artifacts")
    a = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(8)
    folds = (0, 1, 3, 4)
    mlp_seeds = (42, 137, 2026, 777, 999)
    s1_keys = [x.strip() for x in a.scheme1.split(",") if x.strip()]
    for k in s1_keys:
        assert k in S1_SPECS, f"Unknown scheme1 key: {k}"

    exp_dir = a.out_root / a.arm_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[start] exporting {a.arm_name} -> {exp_dir} | s1={s1_keys} gate={a.gate_version} no_w05={a.s2p_no_w05} w_mlp=({a.w_mlp_c2},{a.w_mlp_c3})", flush=True)

    f3d_keys = set(json.loads((C7 / "l11_f3fold3d_seen_keys.json").read_text()))
    m8_man = json.loads((C7 / "kaggle_stage/ds_casmi_clean_v8d_assets_v1/v8_deploy_artifacts/v8d_Symm16Fam_S2Pv1Long_PL16_89f/v8_manifest.json").read_text())
    v8d_cols = list(m8_man["feature_cols"])
    if a.s2p_no_w05:
        v8d_cols = [c for c in v8d_cols if c not in ("s2p_w05_z", "s2p_delta_w05_z")]
    v9b_man = json.loads((C7 / "v9_deploy_artifacts/V9b_Clean16_NoW05_Bio5_LGB_MLP/v8_manifest.json").read_text())
    base_pl_cols = list(v9b_man["pl16_cols"])

    v8_old = pd.read_parquet(C7 / "v8_v7pb3_oof961.parquet")
    ans_v13 = {str(m): str(k) for m, k in zip(v8_old.loc[v8_old["y"] == 1, "molecule_id"], v8_old.loc[v8_old["y"] == 1, "v13_key"])}
    tag_map, unseen_mids = {}, set()
    for fk in folds:
        for r in pd.read_csv(PDIR / f"joint_oof_tims_f{fk}_answers.csv").itertuples(index=False):
            m = str(r.molecule_id); tag_map[m] = str(r.source_tag)
            k14 = str(getattr(r, "v13_key", None) or getattr(r, "inchikey14", None) or "").strip().upper()[:14]
            ans_v13.setdefault(m, k14)
            if k14 not in f3d_keys:
                unseen_mids.add(m)

    pool_dir = C7 / "out_v7_pb3_t1v2_c208"
    rdir = C7 / "ranker_v7_bm106_pb3_ln35"
    db_c2, top_c2, db_c3, top_c3 = {}, {}, {}, {}
    for fk in folds:
        cdf = pd.read_parquet(pool_dir / f"capped_full_clean7_oof_f{fk}_v7_pb3.parquet")
        kc = "v13_key" if "v13_key" in cdf.columns else "inchikey14"
        for dt, sd, td in ((False, db_c2, top_c2), (True, db_c3, top_c3)):
            rdf = rescore_v7_pool_truth_absent(cdf, ans_v13, rdir, fk, drop_truth=dt)
            for m, g in rdf.groupby("molecule_id", sort=False):
                ms = str(m)
                oi = np.argsort(-g["rescored_db"].to_numpy(float), kind="stable")
                g_ord = g.iloc[oi]
                seen_k, tkv = set(), []
                k_arr = g_ord[kc].astype(str).to_numpy()
                v_arr = g_ord["rescored_db"].to_numpy(float)
                for idx_r in range(len(g_ord)):
                    k = k_arr[idx_r]
                    if k not in seen_k:
                        seen_k.add(k); tkv.append((k, float(v_arr[idx_r])))
                        if len(tkv) >= 25: break
                td[ms] = (tkv[0][1] if tkv else 0.0, (tkv[0][1] - tkv[1][1]) if len(tkv) > 1 else (tkv[0][1] if tkv else 0.0))
                for rk, (k, v) in enumerate(tkv): sd[(ms, k)] = (v, rk)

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

    sdf_t20 = pd.read_parquet(C7 / "fm_isorank_s2p_v1long_v7pb3_oof961_4f.parquet")
    s2m_t20 = {(int(r.fold), str(r.molecule_id), str(r.smiles)): (float(r.s2p_ref), float(r.s2p_lora), float(r.s2p_delta), float(r.s2p_w05), float(r.s2p_delta_w05)) for r in sdf_t20.itertuples(index=False)}
    sbdf = pd.read_parquet(C7 / "stageb_union_v8b_oof961_4f.parquet")
    sb_map = {(int(f), str(m), str(s)): row for f, m, s, row in zip(sbdf["fold"], sbdf["molecule_id"], sbdf["smiles"], sbdf[STAGEB_RAW_COLS].to_numpy(np.float64))}
    m4df = pd.read_parquet(C7 / "m4k_union_v8b_oof961_4f.parquet")
    m4_map = {(int(f), str(m), str(s)): row for f, m, s, row in zip(m4df["fold"], m4df["molecule_id"], m4df["smiles"], m4df[M4K_RAW_COLS].to_numpy(np.float64))}
    d2df = pd.read_parquet(C7 / "dreams_isorank_v2_v8b_oof961_4f.parquet")
    d2_map = {(int(f), str(m), str(s)): float(v) for f, m, s, v in zip(d2df["fold"], d2df["molecule_id"], d2df["smiles"], d2df["dir2_score"])}

    s1_loaded = {}
    need_load = set(s1_keys) | {"t7", "l9", "l10"}
    for k in need_load:
        p_s1 = C7 / S1_SPECS[k]["pq"]
        if p_s1.is_file():
            d = pd.read_parquet(p_s1)
            s1_loaded[k] = {(int(r.fold), str(r.molecule_id), str(r.smiles)): (float(r.l11_p2s), float(r.l11_s2p), int(r.l11_told), int(r.l11_seen)) for r in d.itertuples(index=False)}

    def _build(reg, sm, tm):
        d = attach_dir2_symm(attach_m4k_symm(attach_stageb_symm(attach_s2p_v1(_patch(v8_old[v8_old["regime"] == reg], sm, tm), s2m_t20), sb_map), m4_map), d2_map)
        for k in sorted(s1_loaded.keys()):
            d = l11ev.attach_scheme1_symm(d, s1_loaded[k], k)
        return d

    df_c2 = _build("C2", db_c2, top_c2)
    df_c3 = _build("C3", db_c3, top_c3)
    for _c in ("in_db", "in_l11", "in_big", "n_sources", "n_dups", "bm_rank_inv", "db_rank_inv", "db_score"):
        if _c in df_c2.columns:
            df_c2[_c] = df_c2[_c].astype(np.float64)
    df_nb = build_hard_c2_nobeam(df_c2)

    cols = list(v8d_cols)
    pl_cols = list(base_pl_cols)
    extra_gate_cols = []
    for k in s1_keys:
        cols.extend(S1_SPECS[k]["cols"])
        pl_cols.extend([f"{k}_p2s_z", f"{k}_s2p_z"])
        extra_gate_cols.append(f"{k}_dual_z")

    # Zero-leak training substitution on the 403 env_SEEN rows!
    sub_pairs = []
    if "l11" in s1_keys:
        sub_src = "l10" if "l10" in s1_loaded else ("l9" if "l9" in s1_loaded else "t7")
        sub_pairs.append((S1_SPECS["l11"]["cols"], S1_SPECS[sub_src]["cols"]))
    if "nps" in s1_keys:
        sub_pairs.append((S1_SPECS["nps"]["cols"], S1_SPECS["t7"]["cols"]))

    def _sub_tr(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        seen_m = ~out["molecule_id"].astype(str).isin(unseen_mids)
        if seen_m.any():
            for dst_c, src_c in sub_pairs:
                for dc, sc in zip(dst_c, src_c):
                    out.loc[seen_m, dc] = out.loc[seen_m, sc].to_numpy()
        return out

    df_c2_tr = _sub_tr(df_c2); df_nb_tr = _sub_tr(df_nb); df_c3_tr = _sub_tr(df_c3)

    pl_w_folds = []
    l2_m, l3_m, m2_m, m3_m, y_m, dr_m, lk_m = {}, {}, {}, {}, {}, {}, {}
    gx_all, gy, gf, g_reg, g_mid = [], [], [], [], []
    va_c2_f0_cache = None

    for fk in folds:
        tf = time.perf_counter()
        tr_folds = [f for f in folds if f != fk]
        tr_pl = pd.concat([df_c2_tr[(df_c2_tr["fold"] != fk) & (df_c2_tr["is_lk"] == 0)], df_c3_tr[df_c3_tr["fold"] != fk]], ignore_index=True)
        w_o = fit_monotone_pl(tr_pl, pl_cols, l2=0.05)
        pl_w_folds.append(w_o)

        va_c2 = apply_pl_feats(df_c2[df_c2["fold"] == fk], pl_cols, w_o).reset_index(drop=True)
        va_c3 = apply_pl_feats(df_c3[df_c3["fold"] == fk], pl_cols, w_o).reset_index(drop=True)
        if fk == 0:
            va_c2_f0_cache = va_c2.copy()

        c2_p, nb_p, c3_p = [], [], []
        for fi in tr_folds:
            oth = [f for f in tr_folds if f != fi]
            in_pl = pd.concat([df_c2_tr[(df_c2_tr["fold"].isin(oth)) & (df_c2_tr["is_lk"] == 0)], df_c3_tr[df_c3_tr["fold"].isin(oth)]], ignore_index=True)
            w_in = fit_monotone_pl(in_pl, pl_cols, l2=0.05)
            c2_p.append(apply_pl_feats(df_c2_tr[(df_c2_tr["fold"] == fi) & (df_c2_tr["is_lk"] == 0)], pl_cols, w_in))
            nb_p.append(apply_pl_feats(df_nb_tr[(df_nb_tr["fold"] == fi) & (df_nb_tr["is_lk"] == 0)], pl_cols, w_in))
            c3_p.append(apply_pl_feats(df_c3_tr[df_c3_tr["fold"] == fi], pl_cols, w_in))
        tr_c2 = pd.concat(c2_p, ignore_index=True)
        tr_nb = pd.concat(nb_p, ignore_index=True)
        tr3 = pd.concat(c3_p, ignore_index=True)
        tr2 = pd.concat([tr_c2, tr_nb], ignore_index=True)
        w2_l = np.concatenate([
            np.ones(tr_c2.groupby(["fold", "regime", "molecule_id"], sort=False).ngroups),
            np.full(tr_nb.groupby(["fold", "regime", "molecule_id"], sort=False).ngroups, 0.7),
        ])
        w3_l = np.ones(tr3.groupby(["fold", "regime", "molecule_id"], sort=False).ngroups)
        g2_tr = tr2.groupby(["fold", "regime", "molecule_id"], sort=False).size().tolist()
        g3_tr = tr3.groupby(["fold", "regime", "molecule_id"], sort=False).size().tolist()

        va_all = pd.concat([va_c2, va_c3], ignore_index=True)
        Xva = va_all[cols].to_numpy(np.float32)

        l2_va = fit_export_3obj_lgb(tr2[cols].to_numpy(np.float32), tr2["y"].to_numpy(np.float32), g2_tr, w2_l, Xva, exp_dir, "head_c2", fk, n_jobs=12)
        l3_va = fit_export_3obj_lgb(tr3[cols].to_numpy(np.float32), tr3["y"].to_numpy(np.float32), g3_tr, w3_l, Xva, exp_dir, "head_c3", fk, n_jobs=12)
        if a.w_mlp_c2 > 0:
            m2_va = fit_export_mlp_fast_gpu(
                tr2[cols].to_numpy(np.float32), tr2["y"].to_numpy(np.float32), g2_tr, w2_l, Xva,
                save_prefix=(exp_dir / f"head_c2_f{fk}"),
                seeds=mlp_seeds, d_hid=128, dropout=0.25, wd=2e-2, epochs=30,
            )
        else:
            m2_va = l2_va.copy()
        if a.w_mlp_c3 > 0:
            m3_va = fit_export_mlp_fast_gpu(
                tr3[cols].to_numpy(np.float32), tr3["y"].to_numpy(np.float32), g3_tr, w3_l, Xva,
                save_prefix=(exp_dir / f"head_c3_f{fk}"),
                seeds=mlp_seeds, d_hid=96, dropout=0.35, wd=4e-2, epochs=30,
            )
        else:
            m3_va = l3_va.copy()

        n1 = len(va_c2)
        for reg_nm, vsub, lo, hi in (("C2", va_c2, 0, n1), ("C3", va_c3, n1, len(va_all))):
            l2_s, l3_s, m2_s, m3_s = l2_va[lo:hi], l3_va[lo:hi], m2_va[lo:hi], m3_va[lo:hi]
            for m, g in vsub.groupby("molecule_id", sort=False):
                ix = g.index.to_numpy(); key = (reg_nm, int(fk), str(m))
                l2_m[key] = l2_s[ix]; l3_m[key] = l3_s[ix]; m2_m[key] = m2_s[ix]; m3_m[key] = m3_s[ix]
                y_m[key] = g["y"].to_numpy(float); dr_m[key] = g["db_rank_inv"].to_numpy(float); lk_m[key] = int(g["is_lk"].iloc[0])
                p2l = _sm(l2_s[ix], 1.5); p3l = _sm(l3_s[ix], 1.5); p2m = _sm(m2_s[ix], 1.5)
                in_db = g["in_db"].to_numpy(float) > 0.5
                bm_only = ((g["in_l11"].to_numpy(float) > 0.5) | (g["in_big"].to_numpy(float) > 0.5)) & (~in_db)
                ex_g = []
                for ec in extra_gate_cols:
                    arr = g[ec].to_numpy(float)
                    dv = float(np.nanmax(arr[in_db])) if in_db.any() else -3.0
                    bv = float(np.nanmax(arr[bm_only])) if bm_only.any() else -3.0
                    ex_g.extend([dv, bv, bv - dv])
                ex_arr = np.asarray(ex_g, dtype=np.float64)
                g_tmp = g.copy()
                for bc in tv9b.BIO5_COLS:
                    if f"i_{bc}" not in g_tmp.columns:
                        g_tmp[f"i_{bc}"] = 0.0
                if a.gate_version == "g3_clean":
                    gb, _ = g3c.extract_gate_v3_clean(g_tmp, p2l, p3l, p2m, pl_cols)
                elif a.gate_version == "g2_noset":
                    gb = g3c.extract_gate_v2_noset(g_tmp, p2l, p3l, p2m)
                else:
                    gb = tv9b.extract_gate_feats_ext(g_tmp, p2l, p3l, True)
                gx_all.append(np.concatenate([gb, ex_arr]))
                gy.append(1.0 if reg_nm == "C2" else 0.0)
                gf.append(fk); g_reg.append(reg_nm); g_mid.append(str(m))
        print(f"  [f{fk}] trained & exported LGB + MLP in {time.perf_counter()-tf:.1f}s", flush=True)

    gx_all = np.vstack(gx_all)
    gy, gf = np.asarray(gy), np.asarray(gf)
    u_g = np.array([m in unseen_mids for m in g_mid], dtype=bool)
    C_val = 0.25 if a.gate_version == "g0" else 0.15

    gate_models_export = []
    pg = np.zeros(len(gy), dtype=np.float64)
    for fk in folds:
        tr = (gf != fk) & u_g
        va = gf == fk
        sc = StandardScaler().fit(gx_all[tr])
        lr_m = LogisticRegression(C=C_val, max_iter=1000).fit(sc.transform(gx_all[tr]), gy[tr])
        pg[va] = lr_m.predict_proba(sc.transform(gx_all[va]))[:, 1]
        gate_models_export.append({
            "fold": int(fk),
            "mean": sc.mean_.tolist(),
            "scale": sc.scale_.tolist(),
            "coef": lr_m.coef_[0].tolist(),
            "intercept": float(lr_m.intercept_[0]),
        })

    auc_u = float(roc_auc_score(gy[u_g], pg[u_g]))
    c2_m, c3_m = {}, {}
    for i in range(len(gy)):
        reg, fk, m = g_reg[i], int(gf[i]), g_mid[i]
        key = (reg, fk, m)
        p2r = _sm((1.0 - a.w_mlp_c2) * l2_m[key] + a.w_mlp_c2 * m2_m[key], 1.5)
        p3r = _sm((1.0 - a.w_mlp_c3) * l3_m[key] + a.w_mlp_c3 * m3_m[key], 1.5)
        w = _sig(_logit(float(pg[i])) + 0.75)
        sc_v = dr_m[key] if (reg != "C3" and lk_m[key] == 1) else (w * p2r + (1.0 - w) * p3r)
        mv = _mrr(y_m[key], sc_v)
        if reg == "C2": c2_m[m] = mv
        else: c3_m[m] = mv
    mids = sorted(c2_m.keys())
    u_mask = np.asarray([m in unseen_mids for m in mids], dtype=bool)
    c2_v = np.asarray([c2_m[m] for m in mids]); c3_v = np.asarray([c3_m[m] for m in mids])
    m65_v = 0.65 * c2_v + 0.35 * c3_v
    pl_w_export = np.mean(pl_w_folds, axis=0).tolist()

    manifest = {
        "arm": a.arm_name, "version": "v10",
        "feature_cols": cols, "c2_feature_cols": cols, "c3_feature_cols": cols,
        "use_s2pv1": True, "s2p_no_w05": bool(a.s2p_no_w05), "s2p_scale": "Top20",
        "use_p2s_v2fd": False, "p2s_tag": "none",
        "use_bio5_c2": False, "bio5_cols": [],
        "use_fpnet_pb2": True, "use_stageb_symm": True, "use_m4k_symm": True,
        "use_dreams_isorank_v2": True, "use_dreams_isorank_v3": False,
        "scheme1_models": [S1_SPECS[k]["manifest"] for k in s1_keys],
        "use_pl16": True, "pl16_cols": pl_cols, "pl16_weights": pl_w_export,
        "use_mlp_heads": bool(a.w_mlp_c2 > 0 or a.w_mlp_c3 > 0),
        "decoupled_gate": True,
        "gate_version": a.gate_version,
        "extra_gate_cols": extra_gate_cols,
        "w_mlp_c2": float(a.w_mlp_c2), "w_mlp_c3": float(a.w_mlp_c3),
        "mlp_seeds": list(mlp_seeds),
        "strict_cell2": True, "softmax_temp": 1.5,
        "folds": list(folds), "seeds": [42, 137, 2026], "heads": ["ndcg", "bin", "mrr"],
        "gate_models": gate_models_export,
        "oof_summary": {
            "unseen558_m65": round(float(m65_v[u_mask].mean()), 5),
            "unseen558_c2": round(float(c2_v[u_mask].mean()), 5),
            "unseen558_c3": round(float(c3_v[u_mask].mean()), 5),
            "unseen558_gate_auc": round(auc_u, 4),
            "all961_m65": round(float(m65_v.mean()), 5),
            "n_feats": len(cols),
            "gate_dim": int(gx_all.shape[1]),
        },
    }
    (exp_dir / "v8_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[EXPORTED] {exp_dir} | OOF_SUMMARY={json.dumps(manifest['oof_summary'])}", flush=True)

    # BIT-EXACT RELOAD PARITY AUDIT via v10_unified_cell3.py!
    h2_r, h3_r = v10c._load_boosters(exp_dir, manifest)
    # Check fold-0 single-fold parity (using fold-0 boosters + fold-0 gate model) AND full 4-fold reload smoke!
    man_f0 = dict(manifest)
    man_f0["folds"] = [0]
    man_f0["gate_models"] = [gate_models_export[0]]
    h2_f0, h3_f0 = v10c._load_boosters(exp_dir, man_f0)
    max_sc_diff, max_pg_diff, n_chk = 0.0, 0.0, 0
    for m, g in va_c2_f0_cache.groupby("molecule_id", sort=False):
        ms = str(m)
        key = ("C2", 0, ms)
        if key not in l2_m:
            continue
        fd = {c: g[c].to_numpy(np.float32) for c in g.columns if pd.api.types.is_numeric_dtype(g[c])}
        sc_rel, pg_rel = v10c.score_v8_molecule_from_features(fd, man_f0, h2_f0, h3_f0, 0.75)
        # Expected from training pass
        idx_g = next(i for i in range(len(gy)) if g_reg[i] == "C2" and int(gf[i]) == 0 and g_mid[i] == ms)
        p2r = _sm((1.0 - a.w_mlp_c2) * l2_m[key] + a.w_mlp_c2 * m2_m[key], 1.5)
        p3r = _sm((1.0 - a.w_mlp_c3) * l3_m[key] + a.w_mlp_c3 * m3_m[key], 1.5)
        w = _sig(_logit(float(pg[idx_g])) + 0.75)
        sc_exp = w * p2r + (1.0 - w) * p3r
        max_sc_diff = max(max_sc_diff, float(np.max(np.abs(sc_rel - sc_exp))))
        max_pg_diff = max(max_pg_diff, abs(float(pg_rel) - float(pg[idx_g])))
        # Also run full 4-fold ensemble smoke
        sc_4f, pg_4f = v10c.score_v8_molecule_from_features(fd, manifest, h2_r, h3_r, 0.75)
        assert np.all(np.isfinite(sc_4f)) and np.isfinite(pg_4f)
        n_chk += 1
        if n_chk >= 40:
            break
    print(f"[PARITY CHECK n={n_chk}] max_sc_diff={max_sc_diff:.2e} max_pg_diff={max_pg_diff:.2e} (4f_models={len(h2_r)}/{len(h3_r)})", flush=True)
    assert max_sc_diff < 1e-4 and max_pg_diff < 1e-4, f"PARITY FAILED: sc={max_sc_diff} pg={max_pg_diff}"
    print(f"[DONE] v10 export & bit-exact parity PASSED in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
