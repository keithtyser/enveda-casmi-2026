#!/usr/bin/env python3
"""CPU-Only Zero-Dilution Option B (`v11b`) RetH3 Exporter & L150-vs-L1000 Verifier.

Takes frozen exported `V11a` base arm(s) (e.g., `V11a_20Fam_L150_Kw8_PureLGB_G2_ExtLib` and/or
`V11a_20Fam_L1000_Kw8_PureLGB_G2_ExtLib`), preserves their `Head-C2`, `FrzH3`, `G2_NoSet` Meta-Gate,
and `PL20` weights BYTE-FOR-BYTE untouched (`0.0` diff on `Head-C2` & `G2_NoSet`), and trains + exports
ONLY the 4-fold `RetH3` LightGBM boosters (`optb_reth3/head_c3_f{fk}_{hd}_s{sd}.txt`, ~11 MB) for:
  - `B6_2m_K8_TruthfulFlag` (`nps+l10`, `mf_fiora`, `K=8`, `truthful_l11=True`, 118f `cols_v10b + [in_new_bm]`)
  - `B5_3m_K12_MF_Dir2` (`nps+l10+t7`, `mf_dir2`, `K=12`, `truthful_l11=False`, 117f `cols_v10b`)

Verifies:
  1. Exact base-anchor parity (`max_abs_diff == 0.0` across all 117 base features incl. `PL20`).
  2. Exact reload parity (`max_abs_diff < 1e-12`) between saved `.txt` `RetH3` boosters and in-memory OOF.
  3. Hard Zero-C2-Dilution invariant (`p2_new == 0.0`, `Head-C2` & `G2_NoSet` bit-identical to `V11a`).
  4. Full 4-fold OOF `S_transfer` comparison (`L150` vs `L1000` x `B6` vs `B5` x `RetH3`/`FrzH3`).

HARD RULES:
- Strictly CPU-ONLY (`CUDA_VISIBLE_DEVICES=""`, <= 8 CPU threads).
- NEVER modifies frozen `ds_casmi_clean_v10_assets_v1` or `ds_casmi_clean_v11_assets_v1`.
- NEVER reads `chv2/` or `lockbox_half`. Zero molecule IDs, SMILES, or InChIKeys printed or saved.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import lightgbm as lgb
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
NIGHT = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
PDIR = NIGHT / "oof_bench/panels"
V9B_DIR = C7 / "kaggle_stage/ds_casmi_clean_v9b_assets_v1"
D9_PYLIBS = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "d9-pylibs"

for _p in (str(THIS_DIR), str(D9_PYLIBS), str(V9B_DIR), str(C7 / "ver30_clean7"), str(C7), str(C7 / "frontier_src")):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import v11_unified_cell3 as v11c  # noqa: E402
import v11b_zerodilute_optb as v11b  # noqa: E402

FOLDS = (0, 1, 3, 4)
SEEDS = (42, 137, 2026)
HEADS = ("ndcg", "bin", "mrr")
SHIFTS = (0.75, 0.85)

PRESET_SPECS: dict[str, dict[str, Any]] = {
    "B6_2m_K8_TruthfulFlag": {
        "short_tag": "B6_2m_K8",
        "rk_col": "rk_2m_mf_fiora",
        "rk_cap": 8,
        "bm_rk_col": "best_bm_rk_2m",
        "s2p_new_k": 8,
        "truthful_l11": True,
    },
    "B5_3m_K12_MF_Dir2": {
        "short_tag": "B5_3m_K12",
        "rk_col": "rk_3m_mf_dir2",
        "rk_cap": 12,
        "bm_rk_col": "best_bm_rk_3m",
        "s2p_new_k": 8,
        "truthful_l11": False,
    },
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_sha256_manifest(root_dir: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    entries: dict[str, dict[str, Any]] = {}
    agg = hashlib.sha256()
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file() or p.name == "PROVENANCE_MANIFEST.json":
            continue
        rel = p.relative_to(root_dir).as_posix()
        sh = _sha256_file(p)
        entries[rel] = {"sha256": sh, "bytes": int(p.stat().st_size)}
        agg.update(f"{rel}:{sh}\n".encode("utf-8"))
    return agg.hexdigest()[:16], entries


def _write_clean_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _arm_l2_tag(l2_40m: float) -> str:
    if abs(l2_40m - 10.0) < 1e-6:
        return "L1000"
    if abs(l2_40m - 1.50) < 1e-6:
        return "L150"
    return f"L{int(round(l2_40m * 100.0))}"


def _derive_v11b_arm_name(base_arm_name: str, preset_name: str, l2_40m: float) -> str:
    ptag = PRESET_SPECS[preset_name]["short_tag"]
    ltag = _arm_l2_tag(l2_40m)
    if base_arm_name.startswith("V11a_20Fam_"):
        return f"V11b_{ptag}_{ltag}_Kw8_PureLGB_G2_ExtLib"
    return f"V11b_{ptag}_{base_arm_name}"


def _copy_frozen_v11a_base_files(base_dir: Path, dst_dir: Path) -> int:
    """Copy frozen V11a Head-C2, Head-C3 (FrzH3), and v8_manifest.json BYTE-FOR-BYTE untouched."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    n_copied = 0
    for p in sorted(base_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in ("PROVENANCE_MANIFEST.json", "v11_meta.json"):
            continue
        if p.name == "v8_manifest.json" or p.name.startswith("head_c2_") or p.name.startswith("head_c3_"):
            shutil.copy2(p, dst_dir / p.name)
            n_copied += 1
    return n_copied


def _build_v11b_meta(
    base_dir: Path,
    *,
    arm_name: str,
    preset_name: str,
    routing_mode: str,
    head_c3_mode: str,
    gate_shift: float | None,
) -> dict[str, Any]:
    base_meta_p = base_dir / "v11_meta.json"
    meta = json.loads(base_meta_p.read_text(encoding="utf-8")) if base_meta_p.is_file() else dict(v11c.V11_META_DEFAULTS)
    cfg = v11b.resolve_optb_config(preset_name)
    meta["arm"] = str(arm_name)
    meta["version"] = "v11b"
    meta["base_v11a_arm"] = str(base_dir.name)
    if gate_shift is not None:
        meta["gate_shift"] = float(gate_shift)
    meta["use_zerodilute_optb"] = True
    meta["optb_preset"] = str(preset_name)
    meta["optb_routing"] = str(routing_mode)
    meta["optb_head_c3_mode"] = "retrained" if head_c3_mode == "RetH3" else "frozen"
    meta["optb_reth3_subdir"] = "optb_reth3"
    meta["optb_beams"] = int(cfg.beams)
    meta["optb_group"] = int(cfg.group)
    meta["optb_s2p_new_k"] = int(cfg.s2p_new_k)
    meta["optb_s2p_new_w1_only"] = bool(cfg.s2p_new_w1_only)
    return meta


def _predict_exported_fold_head(
    base_dir: Path,
    head_prefix: str,
    fk: int,
    X: np.ndarray,
    *,
    seeds: tuple[int, ...] = SEEDS,
    heads: tuple[str, ...] = HEADS,
) -> np.ndarray:
    """Predict fold-fk exported 3-obj LightGBM head bit-identically to v11_unified_cell3.score_v8_molecule_from_features."""
    acc = np.zeros(len(X), dtype=np.float64)
    cnt = 0
    for sd in seeds:
        for hd in heads:
            p = base_dir / f"{head_prefix}_f{fk}_{hd}_s{sd}.txt"
            assert p.is_file(), f"Missing exported base booster: {p}"
            bst = lgb.Booster(model_file=str(p))
            acc += bst.predict(X, raw_score=(hd == "bin"))
            cnt += 1
    return acc / float(max(1, cnt))


def _save_3obj_fold_models(
    models: list[tuple[Any, Any, Any]],
    out_dir: Path,
    fk: int,
    *,
    seeds: tuple[int, ...] = SEEDS,
) -> list[str]:
    """Save 3-obj (ndcg, bin, mrr) LightGBM boosters for fold fk in exact v11_unified_cell3 naming."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for sd_i, (m1, m2, bst) in zip(seeds, models):
        p_ndcg = out_dir / f"head_c3_f{fk}_ndcg_s{sd_i}.txt"
        p_bin = out_dir / f"head_c3_f{fk}_bin_s{sd_i}.txt"
        p_mrr = out_dir / f"head_c3_f{fk}_mrr_s{sd_i}.txt"
        m1.booster_.save_model(str(p_ndcg))
        m2.booster_.save_model(str(p_bin))
        bst.save_model(str(p_mrr))
        saved.extend([p_ndcg.name, p_bin.name, p_mrr.name])
    return saved


def run_dry_run(a: argparse.Namespace) -> int:
    base_dirs = [Path(x.strip()) for x in a.base_arm_dirs.split(",") if x.strip()]
    presets = [x.strip() for x in a.presets.split(",") if x.strip()]
    out_summary: dict[str, Any] = {"dry_run": True, "exported": []}
    for bdir in base_dirs:
        assert (bdir / "v8_manifest.json").is_file(), f"Missing v8_manifest.json in {bdir}"
        bman = json.loads((bdir / "v8_manifest.json").read_text(encoding="utf-8"))
        l2_40m = float(bman.get("l2_40m", 1.50))
        fcols = list(bman["feature_cols"])
        for pname in presets:
            assert pname in PRESET_SPECS, f"Unknown preset: {pname}"
            spec = PRESET_SPECS[pname]
            arm_nm = a.arm_name if (a.arm_name and len(base_dirs) == 1 and len(presets) == 1) else _derive_v11b_arm_name(bdir.name, pname, l2_40m)
            dst = a.out_dir / arm_nm
            n_base = _copy_frozen_v11a_base_files(bdir, dst)
            c3_cols = fcols + (["in_new_bm"] if spec["truthful_l11"] else [])
            rdir = dst / "optb_reth3"
            rdir.mkdir(parents=True, exist_ok=True)
            rman = {
                "schema_version": "casmi_v11b_optb_reth3_v1",
                "dry_run": True,
                "arm": arm_nm,
                "base_v11a_arm": bdir.name,
                "optb_preset": pname,
                "truthful_l11": bool(spec["truthful_l11"]),
                "rk_col": spec["rk_col"],
                "rk_cap": int(spec["rk_cap"]),
                "s2p_new_k": int(spec["s2p_new_k"]),
                "l2_base": float(bman.get("l2_base", 0.05)),
                "l2_40m": l2_40m,
                "folds": list(FOLDS),
                "seeds": list(SEEDS),
                "heads": list(HEADS),
                "c3_exp_feature_cols": c3_cols,
                "n_c3_exp_features": len(c3_cols),
                "provenance": "Zero-Dilution Option B RetH3 (public-allowed training sources only; frozen V11a Head-C2 & G2_NoSet untouched)",
            }
            _write_clean_json(rdir / "optb_reth3_manifest.json", rman)
            v11_meta = _build_v11b_meta(
                bdir, arm_name=arm_nm, preset_name=pname,
                routing_mode=a.routing, head_c3_mode="RetH3", gate_shift=a.gate_shift,
            )
            _write_clean_json(dst / "v11_meta.json", v11_meta)
            sha16, fsha = _build_sha256_manifest(dst)
            _write_clean_json(dst / "PROVENANCE_MANIFEST.json", {
                "arm": arm_nm, "version": "v11b", "dry_run": True,
                "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "sha16": sha16, "n_files": len(fsha), "files_sha256": fsha,
            })
            out_summary["exported"].append({
                "arm": arm_nm, "base_arm": bdir.name, "preset": pname,
                "n_base_copied": n_base, "n_c3_exp_features": len(c3_cols), "sha16": sha16,
            })
            print(f"[DRY-RUN OK] {dst} | base_copied={n_base} n_c3_cols={len(c3_cols)} sha16={sha16}", flush=True)
    if a.summary_json:
        _write_clean_json(a.summary_json, out_summary)
    return 0


def run_full_export(a: argparse.Namespace) -> int:
    from rdkit import Chem, RDConfig, RDLogger
    from sklearn.metrics import roc_auc_score

    RDLogger.DisableLog("rdApp.*")
    np_dir = Path(RDConfig.RDContribDir) / "NP_Score"
    if str(np_dir) not in sys.path:
        sys.path.insert(0, str(np_dir))

    import eval_add145_stransfer_cpu as e145
    import eval_add145c_v11_stack_cpu as e145c
    import eval_add145d_zerodilute_and_tta_cpu as e145d
    import eval_v9c_gate_v3_clean_cpu as g3c
    import eval_v9c_long11_symm17_cpu as l11ev
    import npscorer
    import train_v9b_clean16_listnet_mlp_cpu as tv9b
    from eval_v8c_metagate_cpu import _logit, _sig, _sm
    from train_v8b_v7pb3_deploy_cpu import rescore_v7_pool_truth_absent
    from train_v8c_symm13fam_deploy_cpu import STAGEB_RAW_COLS, attach_stageb_symm
    from train_v8c_symm15fam_deploy_cpu import M4K_RAW_COLS, attach_m4k_symm
    from train_v8d_symm16fam_deploy_cpu import attach_dir2_symm

    t0 = time.perf_counter()
    lgb_threads = max(1, min(2, int(a.n_jobs) // 4))
    base_dirs = [Path(x.strip()) for x in a.base_arm_dirs.split(",") if x.strip()]
    presets = [x.strip() for x in a.presets.split(",") if x.strip()]
    for bdir in base_dirs:
        assert (bdir / "v8_manifest.json").is_file(), f"Missing base arm v8_manifest.json: {bdir}"
    for pname in presets:
        assert pname in PRESET_SPECS, f"Unknown Option B preset: {pname}"

    print(
        f"[start] export_v11b_reth3_cpu (CPU-ONLY, n_jobs={a.n_jobs}, lgb_threads={lgb_threads}) | "
        f"bases={[b.name for b in base_dirs]} presets={presets}",
        flush=True,
    )

    # 1. Load shared OOF benchmark data ONCE (bit-identical to eval_add145d_zerodilute_and_tta_cpu.py)
    fscore = npscorer.readNPModel()
    f3d_keys = set(json.loads((C7 / "l11_f3fold3d_seen_keys.json").read_text()))
    v8_old = pd.read_parquet(C7 / "v8_v7pb3_oof961.parquet")
    ndf_raw = pd.read_parquet(C7 / "add140_new_cands_oof961_4f.parquet")
    ndf_raw["molecule_id"] = ndf_raw["molecule_id"].astype(str)
    ndf_raw["smiles"] = ndf_raw["smiles"].astype(str)

    ans_v13 = {
        str(m): str(k).upper()[:14]
        for m, k in zip(v8_old.loc[v8_old["y"] == 1, "molecule_id"], v8_old.loc[v8_old["y"] == 1, "v13_key"])
    }
    tag_map: dict[str, str] = {}
    ans_fold: dict[str, int] = {}
    unseen_mids: set[str] = set()
    np_score_ns: dict[str, float] = {}
    np_score_rw: dict[str, float] = {}

    for fk in FOLDS:
        for r in pd.read_csv(PDIR / f"joint_oof_tims_f{fk}_answers.csv").itertuples(index=False):
            m = str(r.molecule_id)
            tag_map[m] = str(r.source_tag)
            ans_fold[m] = int(fk)
            k14 = str(getattr(r, "v13_key", None) or getattr(r, "inchikey14", None) or "").strip().upper()[:14]
            ans_v13.setdefault(m, k14)
            if k14 not in f3d_keys:
                unseen_mids.add(m)
            mol = Chem.MolFromSmiles(str(r.smiles))
            if mol is not None:
                np_score_rw[m] = float(npscorer.scoreMol(mol, fscore))
                Chem.RemoveStereochemistry(mol)
                np_score_ns[m] = float(npscorer.scoreMol(mol, fscore))
            else:
                np_score_rw[m] = np_score_ns[m] = float("nan")

    pool_dir = C7 / "out_v7_pb3_t1v2_c208"
    rdir_v7 = C7 / "ranker_v7_bm106_pb3_ln35"
    db_c2, top_c2, db_c3, top_c3 = {}, {}, {}, {}
    zerobio_top25_mids, zerobio_fullpool_mids = set(), set()

    for fk in FOLDS:
        cdf = pd.read_parquet(pool_dir / f"capped_full_clean7_oof_f{fk}_v7_pb3.parquet")
        kc = "v13_key" if "v13_key" in cdf.columns else "inchikey14"
        cdf_m = cdf["molecule_id"].astype(str)
        cdf_k = cdf[kc].astype(str).str.upper().str[:14]
        cdf_b = pd.to_numeric(cdf["t1_bio_prior"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        for ms_i, ks_i, b_i in zip(cdf_m.tolist(), cdf_k.tolist(), cdf_b):
            if ks_i == ans_v13.get(ms_i) and b_i <= 0.0:
                zerobio_fullpool_mids.add(ms_i)
        for dt_f, sd, td in ((False, db_c2, top_c2), (True, db_c3, top_c3)):
            rdf = rescore_v7_pool_truth_absent(cdf, ans_v13, rdir_v7, fk, drop_truth=dt_f)
            for m, g in rdf.groupby("molecule_id", sort=False):
                ms = str(m)
                oi = np.argsort(-g["rescored_db"].to_numpy(float), kind="stable")
                g_ord = g.iloc[oi]
                seen_k, tkv = set(), []
                k_arr = g_ord[kc].astype(str).to_numpy()
                v_arr = g_ord["rescored_db"].to_numpy(float)
                t1b = pd.to_numeric(g_ord["t1_bio_prior"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                for idx_r in range(len(g_ord)):
                    k = k_arr[idx_r]
                    if k not in seen_k:
                        seen_k.add(k)
                        tkv.append((k, float(v_arr[idx_r])))
                        if not dt_f and k.upper()[:14] == ans_v13.get(ms) and t1b[idx_r] <= 0.0:
                            zerobio_top25_mids.add(ms)
                        if len(tkv) >= 25:
                            break
                td[ms] = (tkv[0][1] if tkv else 0.0, (tkv[0][1] - tkv[1][1]) if len(tkv) > 1 else (tkv[0][1] if tkv else 0.0))
                for rk, (k, v) in enumerate(tkv):
                    sd[(ms, k)] = (v, rk)

    def _patch(sub: pd.DataFrame, sm: dict, tm: dict) -> pd.DataFrame:
        parts = []
        for (_, m), g in sub.groupby(["fold", "molecule_id"], sort=False):
            g = g.copy()
            ms = str(m)
            d_sc, d_rk, in_d = np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g))
            for i, k in enumerate(g["v13_key"].astype(str).tolist()):
                if (ms, k) in sm and sm[(ms, k)][1] < 24:
                    v, rk = sm[(ms, k)]
                    d_sc[i], d_rk[i], in_d[i] = v, 1.0 / (rk + 1.0), 1.0
            kp = (in_d > 0.5) | (g["in_l11"].to_numpy(float) > 0.5) | (g["in_big"].to_numpy(float) > 0.5)
            g = g[kp].copy()
            d_sc, d_rk, in_d = d_sc[kp], d_rk[kp], in_d[kp]
            ts1, m12 = tm.get(ms, (0.0, 0.0))
            sd_v = float(np.std(d_sc))
            g["in_db"] = in_d.astype(np.float32)
            g["db_score"] = d_sc.astype(np.float32)
            g["db_score_z"] = (np.clip((d_sc - float(np.mean(d_sc))) / sd_v, -4, 4) if sd_v > 1e-9 else np.zeros_like(d_sc)).astype(np.float32)
            g["db_score_gap"] = (d_sc - (float(d_sc.max()) if d_sc.size else 0.0)).astype(np.float32)
            g["db_rank_inv"] = d_rk.astype(np.float32)
            g["db_in_and_top"] = (in_d * d_rk).astype(np.float32)
            g["q_db_ts"] = np.float32(ts1)
            g["q_db_margin12"] = np.float32(m12)
            g["n_sources"] = (in_d + (g["in_l11"].to_numpy(float) > 0.5) + (g["in_big"].to_numpy(float) > 0.5)).astype(np.float32)
            g["in_new_bm"] = np.float32(0.0)
            parts.append(g)
        return pd.concat(parts, ignore_index=True)

    v10b_c2_patched = _patch(v8_old[v8_old["regime"] == "C2"], db_c2, top_c2)
    v10b_c3_patched = _patch(v8_old[v8_old["regime"] == "C3"], db_c3, top_c3)

    # Load all 20 family tables + exact 1050k + PB6311 + FP6311 (exact eval_add145d paths!)
    sdf_t20 = pd.read_parquet(C7 / "fm_isorank_s2p_v1long_v7pb3_oof961_4f.parquet")
    s2m_t20 = {
        (int(r.fold), str(r.molecule_id), str(r.smiles)): (
            float(r.s2p_ref), float(r.s2p_lora), float(r.s2p_delta), float(r.s2p_w05), float(r.s2p_delta_w05)
        )
        for r in sdf_t20.itertuples(index=False)
    }
    sdf_new = pd.read_parquet(C7 / "add140_new_fm_s2p_4f.parquet")
    s2m_new = {
        (int(r.fold), str(r.molecule_id), str(r.smiles)): (
            float(r.s2p_ref), float(r.s2p_lora), float(r.s2p_delta), float(r.s2p_w05), float(r.s2p_delta_w05)
        )
        for r in sdf_new.itertuples(index=False)
    }
    sb_map: dict[tuple[int, str, str], np.ndarray] = {}
    for fn in ("stageb_union_v8b_oof961_4f.parquet", "add140_new_stageb_4f.parquet"):
        d = pd.read_parquet(C7 / fn)
        for f, m, s, row in zip(d["fold"], d["molecule_id"], d["smiles"], d[STAGEB_RAW_COLS].to_numpy(np.float64)):
            sb_map.setdefault((int(f), str(m), str(s)), row)
    m4_map: dict[tuple[int, str, str], np.ndarray] = {}
    for fn in ("m4k_union_v8b_oof961_4f.parquet", "add140_new_m4k_4f.parquet"):
        d = pd.read_parquet(C7 / fn)
        for f, m, s, row in zip(d["fold"], d["molecule_id"], d["smiles"], d[M4K_RAW_COLS].to_numpy(np.float64)):
            m4_map.setdefault((int(f), str(m), str(s)), row)
    fi_new_df = pd.read_parquet(C7 / "add140_new_fiora_dir2_4f.parquet")
    fi_new_df["molecule_id"] = fi_new_df["molecule_id"].astype(str)
    fi_new_df["smiles"] = fi_new_df["smiles"].astype(str)
    fiora_new_map = {(int(r.fold), str(r.molecule_id), str(r.smiles)): float(r.fiora_raw) for r in fi_new_df.itertuples(index=False)}
    d2_map: dict[tuple[int, str, str], float] = {}
    for fn in ("dreams_isorank_v2_v8b_oof961_4f.parquet", "add140_new_fiora_dir2_4f.parquet"):
        d = pd.read_parquet(C7 / fn)
        for f, m, s, v in zip(d["fold"], d["molecule_id"], d["smiles"], d["dir2_score"]):
            d2_map.setdefault((int(f), str(m), str(s)), float(v))

    t7_m = e145c._load_s1_merged("long7_teacher_symm_v8b_oof961_4f.parquet", "add140_new_teacher_4f.parquet")
    l10_m = e145c._load_s1_merged("long10_3296k_symm_v8b_oof961_4f.parquet", "add140_new_long10_4f.parquet")
    l11_m = e145c._load_s1_merged("long11_symm_v8b_oof961_4f.parquet", "add140_new_long11_4f.parquet")
    nps_m = e145c._load_s1_merged("npspec2600k_symm_v8b_oof961_4f.parquet", "add140_new_npspec_4f.parquet")

    m4_new = pd.read_parquet(C7 / "add140_new_m4k_4f.parquet")
    sb_new = pd.read_parquet(C7 / "add140_new_stageb_4f.parquet")
    for d in (m4_new, sb_new):
        d["molecule_id"] = d["molecule_id"].astype(str)
        d["smiles"] = d["smiles"].astype(str)
    new_df = e145c.precompute_stage1_ranks(ndf_raw, m4_new, sb_new, fi_new_df)
    exact_1050k_map = e145c.load_exact_1050k_maps(include_add140=True)

    pb_npz = np.load(C7 / "pb6311_z_oof961_4f.npz", allow_pickle=True)
    pb_z_map = {
        str(m): (pb_npz["z_pk"][i].astype(np.float32), pb_npz["z_dr"][i].astype(np.float32), pb_npz["z_fp2"][i].astype(np.float32))
        for i, m in enumerate(pb_npz["molecule_id"].tolist())
    }
    sel_new_mask = (new_df["rk_3m_mf_dir2"] <= 12) | (new_df["rk_2m_mf_fiora"] <= 8)
    all_smis = sorted(set(v8_old["smiles"].astype(str).unique().tolist()) | set(new_df.loc[sel_new_mask, "smiles"].astype(str).unique().tolist()))
    import multiprocessing as _mp
    from concurrent.futures import ProcessPoolExecutor as _PPE
    n_fp_w = min(6, int(a.n_jobs))
    chunks_s = [all_smis[i::n_fp_w] for i in range(n_fp_w)]
    smi_to_fp: dict[str, np.ndarray] = {}
    ctx_sp = _mp.get_context("spawn")
    with _PPE(max_workers=n_fp_w, mp_context=ctx_sp) as ex_fp:
        for ch_s, (fm_c, ok_c) in zip(chunks_s, ex_fp.map(e145d._compute_fp6311_chunk, chunks_s)):
            for i, s in enumerate(ch_s):
                if ok_c[i]:
                    smi_to_fp[s] = fm_c[i].astype(np.float32)

    # Build base V11a feature tables (pre-PL20 — shared by both L150 and L1000!)
    def _build_v11a_base_reg(df_p: pd.DataFrame) -> pd.DataFrame:
        d = attach_dir2_symm(attach_m4k_symm(attach_stageb_symm(df_p, sb_map), m4_map), d2_map)
        for mp, pref in ((t7_m, "t7"), (l10_m, "l10"), (l11_m, "l11"), (nps_m, "nps")):
            d = l11ev.attach_scheme1_symm(d, mp, pref)
        d, _ = e145.attach_s2p_v1_pruned_w05(d, s2m_t20, k_w05=8)
        for _c in ("in_db", "in_l11", "in_big", "n_sources", "n_dups", "bm_rank_inv", "db_rank_inv", "db_score"):
            d[_c] = d[_c].astype(np.float64)
        return d

    df_c2_v11a = _build_v11a_base_reg(v10b_c2_patched)
    df_c3_v11a = _build_v11a_base_reg(v10b_c3_patched)

    sub_pairs = [
        ([f"l11_{s}" for s in ("p2s_z", "p2s_gap", "s2p_z", "s2p_gap", "dual_z", "dual_gap", "rk_inv")],
         [f"l10_{s}" for s in ("p2s_z", "p2s_gap", "s2p_z", "s2p_gap", "dual_z", "dual_gap", "rk_inv")]),
        ([f"nps_{s}" for s in ("p2s_z", "p2s_gap", "s2p_z", "s2p_gap", "dual_z", "dual_gap", "rk_inv")],
         [f"t7_{s}" for s in ("p2s_z", "p2s_gap", "s2p_z", "s2p_gap", "dual_z", "dual_gap", "rk_inv")]),
    ]

    def _sub_tr(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        seen_m = ~out["molecule_id"].astype(str).isin(unseen_mids)
        if seen_m.any():
            for dst_c, src_c in sub_pairs:
                for dc, sc in zip(dst_c, src_c):
                    out.loc[seen_m, dc] = out.loc[seen_m, sc].to_numpy()
        return out

    c2_tr_base = _sub_tr(df_c2_v11a)
    c3_tr_base = _sub_tr(df_c3_v11a)

    # Evaluation masks (matching eval_add145d identically)
    mids = sorted(df_c2_v11a["molecule_id"].astype(str).unique().tolist())
    u_c2_base = df_c2_v11a[df_c2_v11a["molecule_id"].astype(str).isin(unseen_mids)]
    gen_miss_mids = {str(m) for m, g in u_c2_base.groupby("molecule_id", sort=False) if not bool(((g["y"] == 1) & (g["in_db"] > 0.5)).any())}
    u_mk = np.array([m in unseen_mids for m in mids], dtype=bool)
    env_mk = np.array([(m in unseen_mids) and ("enveda" in tag_map.get(m, "")) for m in mids], dtype=bool)
    c3a_mk = np.array([(m in unseen_mids) and ("c3a" in tag_map.get(m, "")) for m in mids], dtype=bool)
    np_mk = np.array([(m in unseen_mids) and ("np" in tag_map.get(m, "")) for m in mids], dtype=bool)
    ec_mk = env_mk | c3a_mk
    zb_top25_mk = np.array([m in zerobio_top25_mids for m in mids], dtype=bool)
    zb_full_mk = np.array([m in zerobio_fullpool_mids for m in mids], dtype=bool)
    nps_ns = np.array([np_score_ns.get(m, np.nan) for m in mids], dtype=np.float64)
    nps_rw = np.array([np_score_rw.get(m, np.nan) for m in mids], dtype=np.float64)
    masks = {
        "u_mk": u_mk, "env_mk": env_mk, "c3a_mk": c3a_mk, "np_mk": np_mk,
        "ec_zb_full": ec_mk & zb_full_mk, "ec_zb_top25": ec_mk & zb_top25_mk,
        "npgt0_mk": u_mk & np.isfinite(nps_ns) & (nps_ns > 0.0),
        "npgt0_zb_top25": u_mk & zb_top25_mk & np.isfinite(nps_ns) & (nps_ns > 0.0),
        "unf_np_ge0_zb_full": u_mk & zb_full_mk & np.isfinite(nps_rw) & (nps_rw >= 0.0),
        "gm_mk": np.array([m in gen_miss_mids for m in mids], dtype=bool),
        "fold_arr": np.array([ans_fold[m] for m in mids], dtype=int),
    }

    print(f"[prep] Shared OOF tables + 1050k({len(exact_1050k_map):,}) + FP6311({len(smi_to_fp):,}) loaded in {time.perf_counter()-t0:.1f}s", flush=True)

    # Pre-build base-anchored expanded tables ONCE per preset (shared across L150 and L1000!)
    optb_kw = dict(
        ans_v13=ans_v13, new_df=new_df, exact_1050k_map=exact_1050k_map,
        s2m_t20=s2m_t20, s2m_new=s2m_new, fiora_new_map=fiora_new_map,
        pb_z_map=pb_z_map, smi_to_fp=smi_to_fp, sb_map=sb_map, m4_map=m4_map,
        d2_map=d2_map, t7_m=t7_m, l10_m=l10_m, l11_m=l11_m, nps_m=nps_m,
    )
    exp_tables: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for pname in presets:
        tp = time.perf_counter()
        sp = PRESET_SPECS[pname]
        df_c2_e = e145d.build_base_anchored_option_b_df(
            v10b_c2_patched, rk_col=sp["rk_col"], rk_cap=int(sp["rk_cap"]), bm_rk_col=sp["bm_rk_col"],
            s2p_new_k=int(sp["s2p_new_k"]), truthful_l11=bool(sp["truthful_l11"]), k_w05=8, **optb_kw,
        )
        df_c3_e = e145d.build_base_anchored_option_b_df(
            v10b_c3_patched, rk_col=sp["rk_col"], rk_cap=int(sp["rk_cap"]), bm_rk_col=sp["bm_rk_col"],
            s2p_new_k=int(sp["s2p_new_k"]), truthful_l11=bool(sp["truthful_l11"]), k_w05=8, **optb_kw,
        )
        exp_tables[pname] = (df_c2_e, df_c3_e, _sub_tr(df_c3_e))
        print(f"[prep-optb] {pname}: c2_rows={len(df_c2_e):,} c3_rows={len(df_c3_e):,} ({time.perf_counter()-tp:.1f}s)", flush=True)

    all_results: dict[str, Any] = {"bases": {}, "arms": {}}

    # 2. For each frozen V11a base arm (e.g., L150 and L1000), evaluate frozen base & train/export RetH3 per preset
    for bdir in base_dirs:
        tb = time.perf_counter()
        bman = json.loads((bdir / "v8_manifest.json").read_text(encoding="utf-8"))
        cols_v10b = list(bman["feature_cols"])
        pl_cols = list(bman["pl16_cols"])
        extra_gate_cols = list(bman.get("extra_gate_cols") or ["t7_dual_z", "l10_dual_z", "l11_dual_z", "nps_dual_z"])
        l2_base = float(bman.get("l2_base", 0.05))
        l2_40m = float(bman.get("l2_40m", 1.50))
        gate_models_by_fk = {int(gm["fold"]): gm for gm in bman["gate_models"]}
        assert set(gate_models_by_fk.keys()) == set(FOLDS), f"Unexpected gate folds: {sorted(gate_models_by_fk.keys())}"

        # Compute exact fold PL20 weights (w_o, w_in) matching base V11a and verify pl16_weights parity!
        w_o_by_fk: dict[int, np.ndarray] = {}
        w_in_by_fk: dict[int, dict[int, np.ndarray]] = {}
        va_c2_base_by_fk: dict[int, pd.DataFrame] = {}
        va_c3_base_by_fk: dict[int, pd.DataFrame] = {}
        l2_base_m, l3_base_m, pg_base_m, y_base_m, dr_base_m, lk_base_m, indb_base_m = {}, {}, {}, {}, {}, {}, {}

        for fk in FOLDS:
            tr_folds = [f for f in FOLDS if f != fk]
            tr_pl = pd.concat(
                [c2_tr_base[(c2_tr_base["fold"] != fk) & (c2_tr_base["is_lk"] == 0)], c3_tr_base[c3_tr_base["fold"] != fk]],
                ignore_index=True,
            )
            w_o = e145.fit_monotone_pl_weighted(tr_pl, pl_cols, tag_map, dom_weights=(1.0, 1.0, 1.0), l2_base=l2_base, l2_40m=l2_40m)
            w_o_by_fk[fk] = w_o
            in_ws: dict[int, np.ndarray] = {}
            for fi in tr_folds:
                oth = [f for f in tr_folds if f != fi]
                in_pl = pd.concat(
                    [c2_tr_base[(c2_tr_base["fold"].isin(oth)) & (c2_tr_base["is_lk"] == 0)], c3_tr_base[c3_tr_base["fold"].isin(oth)]],
                    ignore_index=True,
                )
                in_ws[fi] = e145.fit_monotone_pl_weighted(in_pl, pl_cols, tag_map, dom_weights=(1.0, 1.0, 1.0), l2_base=l2_base, l2_40m=l2_40m)
            w_in_by_fk[fk] = in_ws

            va_c2 = e145.apply_pl_feats_fast(df_c2_v11a[df_c2_v11a["fold"] == fk], pl_cols, w_o).reset_index(drop=True)
            va_c3 = e145.apply_pl_feats_fast(df_c3_v11a[df_c3_v11a["fold"] == fk], pl_cols, w_o).reset_index(drop=True)
            va_c2_base_by_fk[fk] = va_c2
            va_c3_base_by_fk[fk] = va_c3

            va_all = pd.concat([va_c2, va_c3], ignore_index=True)
            Xva = va_all[cols_v10b].to_numpy(np.float32)
            l2_s = _predict_exported_fold_head(bdir, "head_c2", fk, Xva)
            l3_s = _predict_exported_fold_head(bdir, "head_c3", fk, Xva)
            n1 = len(va_c2)
            gm = gate_models_by_fk[fk]
            mu_g = np.asarray(gm["mean"], dtype=np.float64)
            sc_g = np.asarray(gm["scale"], dtype=np.float64)
            cf_g = np.asarray(gm["coef"], dtype=np.float64)
            ic_g = float(gm["intercept"])

            for reg_nm, vsub, l2_sub, l3_sub in (("C2", va_c2, l2_s[:n1], l3_s[:n1]), ("C3", va_c3, l2_s[n1:], l3_s[n1:])):
                for m, g in vsub.groupby("molecule_id", sort=False):
                    ix = g.index.to_numpy()
                    ms = str(m)
                    key = (reg_nm, fk, ms)
                    l2_base_m[key] = l2_sub[ix]
                    l3_base_m[key] = l3_sub[ix]
                    y_base_m[key] = g["y"].to_numpy(np.float64)
                    dr_base_m[key] = g["db_rank_inv"].to_numpy(np.float64)
                    lk_base_m[key] = int(g["is_lk"].iloc[0])
                    indb_base_m[key] = g["in_db"].to_numpy(float) > 0.5
                    p2l = _sm(l2_sub[ix], 1.5)
                    p3l = _sm(l3_sub[ix], 1.5)
                    in_db = indb_base_m[key]
                    bm_only = ((g["in_l11"].to_numpy(float) > 0.5) | (g["in_big"].to_numpy(float) > 0.5)) & (~in_db)
                    ex_g = []
                    for ec in extra_gate_cols:
                        arr = g[ec].to_numpy(float)
                        dv = float(np.nanmax(arr[in_db])) if in_db.any() else -3.0
                        bv = float(np.nanmax(arr[bm_only])) if bm_only.any() else -3.0
                        ex_g.extend([dv, bv, bv - dv])
                    gt = g.copy()
                    for bc in tv9b.BIO5_COLS:
                        if f"i_{bc}" not in gt.columns:
                            gt[f"i_{bc}"] = 0.0
                    g2 = g3c.extract_gate_v2_noset(gt, p2l, p3l, p2l)
                    qv = np.concatenate([g2, np.asarray(ex_g, dtype=np.float64)])
                    xz = (qv - mu_g) / np.where(sc_g < 1e-12, 1.0, sc_g)
                    pg_base_m[key] = float(_sig(float(np.dot(xz, cf_g) + ic_g)))

        # Verify frozen V11a PL20 weights & OOF S_transfer parity!
        w_mean = np.mean([w_o_by_fk[fk] for fk in FOLDS], axis=0)
        pl_w_diff = float(np.max(np.abs(w_mean - np.asarray(bman["pl16_weights"], dtype=np.float64))))
        assert pl_w_diff < 1e-6, f"Base PL20 weight reproduction mismatch on {bdir.name}: {pl_w_diff}"

        c2_y_b = {m: y_base_m[("C2", ans_fold[m], m)] for m in mids}
        c3_y_b = {m: y_base_m[("C3", ans_fold[m], m)] for m in mids}
        c2_indb_b = {m: indb_base_m[("C2", ans_fold[m], m)] for m in mids}
        base_shifts, base_orders, base_vecs = {}, {}, {}
        for sh in SHIFTS:
            sh_k = f"{sh:+.2f}"
            c2_o, c3_o = {}, {}
            for m in mids:
                fk = ans_fold[m]
                for reg_nm, dst_o in (("C2", c2_o), ("C3", c3_o)):
                    key = (reg_nm, fk, m)
                    p2r = _sm(l2_base_m[key], 1.5)
                    p3r = _sm(l3_base_m[key], 1.5)
                    w = _sig(_logit(pg_base_m[key]) + sh)
                    sc_v = dr_base_m[key] if (reg_nm != "C3" and lk_base_m[key] == 1) else (w * p2r + (1.0 - w) * p3r)
                    dst_o[m] = np.argsort(-sc_v, kind="stable")
            ev, vecs = e145c.evaluate_orders_full(mids, c2_o, c3_o, c2_y_b, c3_y_b, c2_indb_b, masks)
            base_shifts[sh_k] = ev
            base_orders[sh_k] = (c2_o, c3_o)
            base_vecs[sh_k] = vecs

        exp_s = float((bman.get("oof_summary") or {}).get("unseen558_S_transfer", 0.0))
        got_s = float(base_shifts["+0.75"]["S_transfer"])
        if exp_s > 0.0:
            assert abs(got_s - exp_s) < 1e-4, f"Frozen base {bdir.name} S_transfer mismatch: got={got_s:.5f} exp={exp_s:.5f}"

        all_results["bases"][bdir.name] = {
            "l2_40m": l2_40m,
            "pl_w_repro_max_diff": pl_w_diff,
            "shifts": base_shifts,
        }
        print(
            f"\n[BASE VERIFIED] {bdir.name} (l2_40m={l2_40m}) in {time.perf_counter()-tb:.1f}s | "
            f"pl_w_diff={pl_w_diff:.2e} | sh=+0.75: S={got_s:.5f} m65={base_shifts['+0.75']['U558_m65']:.5f} "
            f"C2_553510={base_shifts['+0.75']['C2_55_35_10']:.5f} C3_553510={base_shifts['+0.75']['simC3_55_35_10']:.5f} "
            f"FB={base_shifts['+0.75']['FB_R1_all_ec360']}/{base_shifts['+0.75']['FB_R1_stole_ec360']}",
            flush=True,
        )

        # 3. For each Option B preset, fit ONLY 4-fold RetH3, verify reload parity < 1e-12, evaluate & export!
        for pname in presets:
            ta = time.perf_counter()
            sp = PRESET_SPECS[pname]
            df_c2_exp, df_c3_exp, c3_exp_tr = exp_tables[pname]
            feat_cols_h3 = list(cols_v10b) + (["in_new_bm"] if sp["truthful_l11"] else [])

            arm_nm = a.arm_name if (a.arm_name and len(base_dirs) == 1 and len(presets) == 1) else _derive_v11b_arm_name(bdir.name, pname, l2_40m)
            dst_arm = a.out_dir / arm_nm
            rdir = dst_arm / "optb_reth3"

            def _fit_h3_fold(fk: int) -> dict[str, Any]:
                tr_folds = [f for f in FOLDS if f != fk]
                w_o_b = w_o_by_fk[fk]
                va_c2 = e145d.apply_pl_feats_base_anchored(df_c2_exp[df_c2_exp["fold"] == fk], pl_cols, w_o_b)
                va_c3 = e145d.apply_pl_feats_base_anchored(df_c3_exp[df_c3_exp["fold"] == fk], pl_cols, w_o_b)

                b_va_c2 = va_c2[va_c2["in_new_bm"] < 0.5].reset_index(drop=True)
                ref_va_c2 = va_c2_base_by_fk[fk].reset_index(drop=True)
                pl_diff = float(np.max(np.abs(b_va_c2[cols_v10b].to_numpy(np.float64) - ref_va_c2[cols_v10b].to_numpy(np.float64))))

                c3_p = [
                    e145d.apply_pl_feats_base_anchored(c3_exp_tr[c3_exp_tr["fold"] == fi], pl_cols, w_in_by_fk[fk][fi])
                    for fi in tr_folds
                ]
                tr3 = pd.concat(c3_p, ignore_index=True)
                w3_l = np.ones(tr3.groupby(["fold", "regime", "molecule_id"], sort=False).ngroups, dtype=np.float64)
                g3_tr = tr3.groupby(["fold", "regime", "molecule_id"], sort=False).size().tolist()

                m3_exp = e145d.fit_3obj_lgb_models(
                    tr3[feat_cols_h3].to_numpy(np.float32), tr3["y"].to_numpy(np.float32),
                    g3_tr, w3_l, seeds=SEEDS, n_jobs=lgb_threads,
                )
                va_all = pd.concat([va_c2, va_c3], ignore_index=True)
                l3_ret = e145d.predict_3obj_lgb_models(m3_exp, va_all[feat_cols_h3].to_numpy(np.float32))
                l3_frz = _predict_exported_fold_head(bdir, "head_c3", fk, va_all[cols_v10b].to_numpy(np.float32))
                n1 = len(va_c2)
                return {
                    "fk": fk, "pl_diff": pl_diff, "m3_exp": m3_exp,
                    "va_c2": va_c2, "va_c3": va_c3,
                    "l3_ret_c2": l3_ret[:n1], "l3_ret_c3": l3_ret[n1:],
                    "l3_frz_c2": l3_frz[:n1], "l3_frz_c3": l3_frz[n1:],
                }

            with ThreadPoolExecutor(max_workers=4) as ex:
                h3_outs = {fo["fk"]: fo for fo in ex.map(_fit_h3_fold, FOLDS)}

            max_pl_diff = max(fo["pl_diff"] for fo in h3_outs.values())
            assert max_pl_diff <= 1e-6, f"Base-anchor PL20 parity failed on {arm_nm}: {max_pl_diff}"

            # Evaluate RetH3 and FrzH3 across R0, R1_035, R2_KEEP1, R3_HYB035
            y_exp, indb_exp, isnew_exp, dr_exp, lk_exp, l3_ret_m, l3_frz_m = {}, {}, {}, {}, {}, {}, {}
            for fk in FOLDS:
                fo = h3_outs[fk]
                for reg_nm, vsub, lr_s, lf_s in (
                    ("C2", fo["va_c2"], fo["l3_ret_c2"], fo["l3_frz_c2"]),
                    ("C3", fo["va_c3"], fo["l3_ret_c3"], fo["l3_frz_c3"]),
                ):
                    for m, g in vsub.groupby("molecule_id", sort=False):
                        ix = g.index.to_numpy()
                        key = (reg_nm, fk, str(m))
                        y_exp[key] = g["y"].to_numpy(np.float64)
                        indb_exp[key] = g["in_db"].to_numpy(float) > 0.5
                        isnew_exp[key] = g["in_new_bm"].to_numpy(float) > 0.5
                        dr_exp[key] = g["db_rank_inv"].to_numpy(np.float64)
                        lk_exp[key] = int(g["is_lk"].iloc[0])
                        l3_ret_m[key] = lr_s[ix]
                        l3_frz_m[key] = lf_s[ix]
                        bcnt = int((~isnew_exp[key]).sum())
                        assert bcnt == len(l2_base_m[key]) and (not isnew_exp[key][:bcnt].any())

            c2_y_e = {m: y_exp[("C2", ans_fold[m], m)] for m in mids}
            c3_y_e = {m: y_exp[("C3", ans_fold[m], m)] for m in mids}
            c2_indb_e = {m: indb_exp[("C2", ans_fold[m], m)] for m in mids}

            mode_res: dict[str, Any] = {}
            for mlabel, l3_src, rtype in (
                ("RetH3_R0", l3_ret_m, "R0"),
                ("RetH3_R1_035", l3_ret_m, "R1_035"),
                ("RetH3_R2_KEEP1", l3_ret_m, "R2_KEEP1"),
                ("RetH3_R3_HYB035", l3_ret_m, "R3_HYB035"),
                ("FrzH3_R0", l3_frz_m, "R0"),
            ):
                sh_res = {}
                for sh in SHIFTS:
                    sh_k = f"{sh:+.2f}"
                    c2_ord, c3_ord = {}, {}
                    c2_r1_flips = 0
                    c2_r1_new = 0
                    for m in mids:
                        fk = ans_fold[m]
                        for reg_nm, dst_o in (("C2", c2_ord), ("C3", c3_ord)):
                            key = (reg_nm, fk, m)
                            base_n = len(l2_base_m[key])
                            tot_n = len(l3_src[key])
                            p2_full = np.zeros(tot_n, dtype=np.float64)
                            p2_full[:base_n] = _sm(l2_base_m[key], 1.5)
                            p3_full = _sm(l3_src[key], 1.5)
                            pg_v = pg_base_m[key]
                            w = _sig(_logit(pg_v) + sh)
                            sc_r0 = dr_exp[key] if (reg_nm != "C3" and lk_exp[key] == 1) else (w * p2_full + (1.0 - w) * p3_full)

                            if reg_nm == "C3" or lk_exp[key] == 1 or rtype == "R0":
                                ord_m = np.argsort(-sc_r0, kind="stable")
                            elif rtype == "R1_035":
                                if pg_v < 0.35:
                                    ord_m = np.argsort(-sc_r0, kind="stable")
                                else:
                                    b_ord = base_orders[sh_k][0][m]
                                    ord_m = np.concatenate([b_ord, np.arange(base_n, tot_n, dtype=np.int64)])
                            elif rtype == "R2_KEEP1":
                                r1 = int(base_orders[sh_k][0][m][0])
                                r0_o = np.argsort(-sc_r0, kind="stable")
                                ord_m = np.asarray([r1] + [int(i) for i in r0_o if int(i) != r1], dtype=np.int64)
                            elif rtype == "R3_HYB035":
                                if pg_v < 0.35:
                                    ord_m = np.argsort(-sc_r0, kind="stable")
                                else:
                                    r1 = int(base_orders[sh_k][0][m][0])
                                    r0_o = np.argsort(-sc_r0, kind="stable")
                                    ord_m = np.asarray([r1] + [int(i) for i in r0_o if int(i) != r1], dtype=np.int64)
                            else:
                                raise ValueError(rtype)

                            dst_o[m] = ord_m
                            if reg_nm == "C2" and (m in unseen_mids):
                                if int(ord_m[0]) != int(base_orders[sh_k][0][m][0]):
                                    c2_r1_flips += 1
                                if int(ord_m[0]) >= base_n:
                                    c2_r1_new += 1

                    ev, vecs = e145c.evaluate_orders_full(
                        mids, c2_ord, c3_ord, c2_y_e, c3_y_e, c2_indb_e, masks,
                        refs={"vs_base": base_vecs[sh_k]}, n_boot=2000,
                    )
                    dp = ev["deltas"]["vs_base"]
                    sh_res[sh_k] = {
                        **ev,
                        "dS_transfer": dp["dS_transfer"],
                        "dS_transfer_ci": dp["dS_transfer_ci"],
                        "dm65": dp["dU558_m65"],
                        "dc2_553510": round(float(ev["C2_55_35_10"] - base_shifts[sh_k]["C2_55_35_10"]), 5),
                        "dc3_553510": round(float(ev["simC3_55_35_10"] - base_shifts[sh_k]["simC3_55_35_10"]), 5),
                        "folds_pos_4f": f"{dp['S_pos_folds']}/4",
                        "c2_u558_r1_flips": c2_r1_flips,
                        "c2_u558_r1_new": c2_r1_new,
                    }
                mode_res[mlabel] = sh_res

            # 4. Export artifact directory (copy frozen V11a base untouched + save RetH3 + verify reload parity < 1e-12!)
            n_base_copied = _copy_frozen_v11a_base_files(bdir, dst_arm)
            saved_files: list[str] = []
            for fk in FOLDS:
                saved_files.extend(_save_3obj_fold_models(h3_outs[fk]["m3_exp"], rdir, fk, seeds=SEEDS))

            # Reload parity check on EVERY fold against in-memory RetH3 predictions!
            max_reload_diff = 0.0
            for fk in FOLDS:
                fo = h3_outs[fk]
                X_va_c2 = fo["va_c2"][feat_cols_h3].to_numpy(np.float32)
                pred_reloaded = _predict_exported_fold_head(rdir, "head_c3", fk, X_va_c2, seeds=SEEDS, heads=HEADS)
                d_fk = float(np.max(np.abs(pred_reloaded - fo["l3_ret_c2"])))
                max_reload_diff = max(max_reload_diff, d_fk)
            assert max_reload_diff < 1e-12, f"RetH3 reload parity failed on {arm_nm}: {max_reload_diff}"

            rman = {
                "schema_version": "casmi_v11b_optb_reth3_v1",
                "arm": arm_nm,
                "base_v11a_arm": bdir.name,
                "optb_preset": pname,
                "truthful_l11": bool(sp["truthful_l11"]),
                "rk_col": sp["rk_col"],
                "rk_cap": int(sp["rk_cap"]),
                "s2p_new_k": int(sp["s2p_new_k"]),
                "l2_base": l2_base,
                "l2_40m": l2_40m,
                "folds": list(FOLDS),
                "seeds": list(SEEDS),
                "heads": list(HEADS),
                "c3_exp_feature_cols": feat_cols_h3,
                "n_c3_exp_features": len(feat_cols_h3),
                "n_boosters": len(saved_files),
                "base_anchor_pl20_max_abs_diff": max_pl_diff,
                "reload_parity_max_abs_diff": max_reload_diff,
                "oof_summary": {
                    "RetH3_R0_sh075": mode_res["RetH3_R0"]["+0.75"],
                    "RetH3_R0_sh085": mode_res["RetH3_R0"]["+0.85"],
                    "FrzH3_R0_sh075": mode_res["FrzH3_R0"]["+0.75"],
                },
                "provenance": "Zero-Dilution Option B RetH3 (public-allowed training sources only; frozen V11a Head-C2 & G2_NoSet untouched)",
            }
            _write_clean_json(rdir / "optb_reth3_manifest.json", rman)

            v11_meta = _build_v11b_meta(
                bdir, arm_name=arm_nm, preset_name=pname,
                routing_mode=a.routing, head_c3_mode="RetH3", gate_shift=a.gate_shift,
            )
            _write_clean_json(dst_arm / "v11_meta.json", v11_meta)

            # Verify loader round-trip via v11b.load_optb_reth3_boosters & score_zero_dilution_optb_molecule!
            h3_loaded, c3_cols_loaded, _ = v11b.load_optb_reth3_boosters(dst_arm, reth3_subdir="optb_reth3")
            assert len(h3_loaded) == 36 and c3_cols_loaded == feat_cols_h3
            h2_loaded, h3_base_loaded = v11c._load_boosters(dst_arm, bman)
            # Run a real fold-0 sample molecule through score_zero_dilution_optb_molecule to confirm p2_new == 0.0
            sample_va = h3_outs[0]["va_c2"]
            for _, gm_s in sample_va.groupby("molecule_id", sort=False):
                bn_s = int((gm_s["in_new_bm"].to_numpy(float) < 0.5).sum())
                if len(gm_s) > bn_s:
                    exp_fd_s = {c: gm_s[c].to_numpy(np.float32) for c in feat_cols_h3}
                    base_fd_s = {c: exp_fd_s[c][:bn_s] for c in cols_v10b}
                    _, _, _, diag_s = v11b.score_zero_dilution_optb_molecule(
                        base_fd_s, exp_fd_s, bn_s, bman, h2_loaded, h3_base_loaded,
                        h3_exp_bst=h3_loaded, c3_exp_feature_cols=c3_cols_loaded,
                        gate_shift=float(v11_meta["gate_shift"]), routing_mode=a.routing,
                    )
                    assert diag_s["p2_new_max_abs"] == 0.0 and diag_s["max_base_feat_diff"] <= 1e-6
                    break

            sha16, fsha = _build_sha256_manifest(dst_arm)
            _write_clean_json(dst_arm / "PROVENANCE_MANIFEST.json", {
                "arm": arm_nm, "version": "v11b", "base_v11a_arm": bdir.name, "optb_preset": pname,
                "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "sha16": sha16, "n_files": len(fsha), "files_sha256": fsha,
                "reload_parity_max_abs_diff": max_reload_diff,
            })

            r0_75 = mode_res["RetH3_R0"]["+0.75"]
            f0_75 = mode_res["FrzH3_R0"]["+0.75"]
            print(
                f"[EXPORTED] {arm_nm} ({time.perf_counter()-ta:.1f}s) | base_copied={n_base_copied} reth3={len(saved_files)} "
                f"reload_diff={max_reload_diff:.2e} pl_diff={max_pl_diff:.2e} sha16={sha16}\n"
                f"   RetH3_R0@+0.75: S={r0_75['S_transfer']:.5f} (dS={r0_75['dS_transfer']:+.5f}, {r0_75['folds_pos_4f']}) "
                f"m65={r0_75['U558_m65']:.5f} C2={r0_75['C2_55_35_10']:.5f} C3={r0_75['simC3_55_35_10']:.5f} "
                f"envU={r0_75['envU_C2']:.4f} c3aU={r0_75['c3aU_C2']:.4f} npU={r0_75['npU_C2']:.4f} "
                f"FB={r0_75['FB_R1_all_ec360']}/{r0_75['FB_R1_stole_ec360']} flips={r0_75['c2_u558_r1_flips']} newR1={r0_75['c2_u558_r1_new']}\n"
                f"   FrzH3_R0@+0.75: S={f0_75['S_transfer']:.5f} (dS={f0_75['dS_transfer']:+.5f}, {f0_75['folds_pos_4f']}) "
                f"flips={f0_75['c2_u558_r1_flips']}",
                flush=True,
            )

            all_results["arms"][arm_nm] = {
                "base_arm": bdir.name,
                "l2_40m": l2_40m,
                "preset": pname,
                "out_dir": str(dst_arm),
                "sha16": sha16,
                "base_anchor_pl20_max_abs_diff": max_pl_diff,
                "reload_parity_max_abs_diff": max_reload_diff,
                "modes": mode_res,
            }

    all_results["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    if a.summary_json:
        _write_clean_json(a.summary_json, all_results)
        print(f"[summary] Wrote {a.summary_json}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-arm-dirs",
        type=str,
        default=",".join([
            str(THIS_DIR / "v11_deploy_artifacts/V11a_20Fam_L150_Kw8_PureLGB_G2_ExtLib"),
            str(THIS_DIR / "v11_deploy_artifacts/V11a_20Fam_L1000_Kw8_PureLGB_G2_ExtLib"),
        ]),
        help="Comma-separated frozen V11a base arm directories to build Zero-Dilution Option B RetH3 on top of.",
    )
    ap.add_argument(
        "--presets",
        type=str,
        default="B6_2m_K8_TruthfulFlag,B5_3m_K12_MF_Dir2",
        help="Comma-separated Option B presets (B6_2m_K8_TruthfulFlag, B5_3m_K12_MF_Dir2).",
    )
    ap.add_argument("--arm-name", type=str, default="", help="Optional explicit output arm directory name (single base+preset).")
    ap.add_argument("--out-dir", type=Path, default=THIS_DIR / "v11_deploy_artifacts")
    ap.add_argument("--routing", type=str, default="R0", choices=("R0", "R1_035", "R1_025", "R2_KEEP1", "R3_HYB035"))
    ap.add_argument("--gate-shift", type=float, default=0.75)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--summary-json", type=Path, default=THIS_DIR / "v11b_optb_l150_vs_l1000_summary.json")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> int:
    a = parse_args()
    if a.dry_run:
        return run_dry_run(a)
    return run_full_export(a)


if __name__ == "__main__":
    raise SystemExit(main())
