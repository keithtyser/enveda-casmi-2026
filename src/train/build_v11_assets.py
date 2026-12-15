#!/usr/bin/env python3
"""Clean-Room v11 Asset Pack Trainer, Exporter, and Kaggle Dataset Stager.

100% drop-in compatible with frozen `russcore/casmi-clean-d9-7of11-code-v7`,
`russcore/casmi-fusion-d9s3-v4`, `russcore/casmi-r316-weights`, and
`russcore/casmi-token-submission-s12-pm9` (matching `ds_casmi_clean_v10_assets_v1` layout).

Key capabilities:
  - Supports Pure-LGB (default: `w_mlp=(0.0, 0.0)`, `g2_noset`) OR MLP30/30 (`w_mlp=(0.30, 0.30)`, `g3_clean`)
  - Configurable grouped 40M Scheme-1 L2 regularization (`--l2-40m`, default `1.50`, pure training-time PL20 reg -> 0 runtime overhead)
  - Configurable `s2p_w05_top_k` (`--s2p-w05-top-k`, default `8`, using exact `attach_s2p_v1_pruned_w05` so train & serve match bit-for-bit)
  - Configurable `--gate-shift` (`0.75` / `0.85`), `--dom-scheme` (`uniform`, `domB_130_115_025`, `domC_150_100_020`)
  - Optional popularity-free structural `NPX` ensemble (`--train-npx` or `--npx-artifact-dir`, portable zero-pickle `.npz`+`.txt` format + optional `.pkl`)
  - Optional `ExtLib v4` Tier-2 Rank-2 Hedge config flags (uses `code-v7/extlib_v4/clean_extlib_v4_strict_direct.npz` with ZERO extra dataset upload!)
  - Clean `v11_meta.json` schema (all new flags default OFF unless explicitly enabled) + SHA256 `PROVENANCE_MANIFEST.json`
  - Fast `--dry-run` mode for schema + SHA256 manifest verification without running multi-minute OOF fits.

NEVER modifies frozen v8/v9/v10 datasets. Zero molecule IDs, SMILES, or InChIKeys printed or written to JSON.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Default to CPU-only unless explicitly allowed for MLP GPU fit
if "--allow-gpu" not in sys.argv:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import lightgbm as lgb
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
NIGHT = C7.parent
PDIR = NIGHT / "oof_bench/panels"
STAGE = C7 / "kaggle_stage"
V10_REF_DS = STAGE / "ds_casmi_clean_v10_assets_v1"

for _p in (str(THIS_DIR), str(C7 / "ver30_clean7"), str(C7), str(C7 / "frontier_src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v11_unified_cell3 as v11c  # noqa: E402

FORBIDDEN_SUBSTRS = (
    "bmdms", "nist", "megx", "fp_bits", "mist_msg_aug",
    "clean_extlib_v2", "gnps_full", ".zst", "open_fp_part_",
)

COLS_40M_PL = frozenset({
    "t7_p2s_z", "t7_s2p_z",
    "l9_p2s_z", "l9_s2p_z",
    "l10_p2s_z", "l10_s2p_z",
    "l11_p2s_z", "l11_s2p_z",
    "nps_p2s_z", "nps_s2p_z",
})

DOM_SCHEMES: dict[str, tuple[float, float, float]] = {
    "uniform": (1.00, 1.00, 1.00),
    "domB_130_115_025": (1.30, 1.15, 0.25),
    "domC_150_100_020": (1.50, 1.00, 0.20),
}

S1_MANIFEST_SPECS: dict[str, dict[str, Any]] = {
    "t7": {
        "pq": "long7_teacher_symm_v8b_oof961_4f.parquet",
        "cols": ["t7_p2s_z", "t7_p2s_gap", "t7_s2p_z", "t7_s2p_gap", "t7_dual_z", "t7_dual_gap", "t7_rk_inv"],
        "manifest": {"prefix": "t7", "source": "r316", "filename": "teacher.pt"},
    },
    "l9": {
        "pq": "long9_1950k_symm_v8b_oof961_4f.parquet",
        "cols": ["l9_p2s_z", "l9_p2s_gap", "l9_s2p_z", "l9_s2p_gap", "l9_dual_z", "l9_dual_gap", "l9_rk_inv"],
        "manifest": {"prefix": "l9", "source": "v10", "relpath": "v10_scheme1_weights/long9_1950k_fp32.pt"},
    },
    "l10": {
        "pq": "long10_3296k_symm_v8b_oof961_4f.parquet",
        "cols": ["l10_p2s_z", "l10_p2s_gap", "l10_s2p_z", "l10_s2p_gap", "l10_dual_z", "l10_dual_gap", "l10_rk_inv"],
        "manifest": {"prefix": "l10", "source": "v10", "relpath": "v10_scheme1_weights/long10_3296k_fp32.pt"},
    },
    "l11": {
        "pq": "long11_symm_v8b_oof961_4f.parquet",
        "cols": ["l11_p2s_z", "l11_p2s_gap", "l11_s2p_z", "l11_s2p_gap", "l11_dual_z", "l11_dual_gap", "l11_rk_inv"],
        "manifest": {"prefix": "l11", "source": "pm9", "filename": "long11.pt"},
    },
    "nps": {
        "pq": "npspec2600k_symm_v8b_oof961_4f.parquet",
        "cols": ["nps_p2s_z", "nps_p2s_gap", "nps_s2p_z", "nps_s2p_gap", "nps_dual_z", "nps_dual_gap", "nps_rk_inv"],
        "manifest": {"prefix": "nps", "source": "v10", "relpath": "v10_scheme1_weights/npspec_2600k_fp32.pt"},
    },
}


def _assert_clean_json_text(text: str) -> None:
    if re.search(r'"[A-Z]{14}"', text):
        raise RuntimeError("JSON safety check failed: potential 14-char InChIKey detected!")
    low = text.lower()
    for bad_key in ('"smiles"', '"molecule_id"', '"v13_key"', '"inchikey14"'):
        if bad_key in low:
            raise RuntimeError(f"JSON safety check failed: forbidden key {bad_key} detected!")


def _write_clean_json(path: Path, obj: Any) -> None:
    txt = json.dumps(obj, indent=2)
    _assert_clean_json_text(txt)
    path.write_text(txt, encoding="utf-8")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sha256_manifest(root: Path, *, exclude_names: tuple[str, ...] = ("PROVENANCE_MANIFEST.json", "dataset-metadata.json")) -> tuple[str, dict[str, dict[str, Any]]]:
    """Compute sorted per-file SHA256 manifest + tree sha16 and enforce zero forbidden files."""
    h_tree = hashlib.sha256()
    files_meta: dict[str, dict[str, Any]] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in exclude_names:
            continue
        rel = str(p.relative_to(root))
        low = rel.lower()
        for bad in FORBIDDEN_SUBSTRS:
            if "no_megx" in low and bad == "megx":
                continue
            assert bad not in low, f"FORBIDDEN FILE IN CLEAN V11 BUNDLE: {rel}"
        sha = _file_sha256(p)
        files_meta[rel] = {"sha256": sha, "bytes": int(p.stat().st_size)}
        h_tree.update(rel.encode("utf-8"))
        h_tree.update(bytes.fromhex(sha))
    return h_tree.hexdigest()[:16], files_meta


def build_v11_meta_dict(a: argparse.Namespace) -> dict[str, Any]:
    """Construct clean, schema-validated v11_meta.json dict (all new extensions default OFF unless requested)."""
    eff_kw05 = int(a.s2p_w05_top_k) if (a.s2p_w05_top_k is not None and int(a.s2p_w05_top_k) > 0) else None
    meta: dict[str, Any] = dict(v11c.V11_META_DEFAULTS)
    if a.extlib_preset:
        assert a.extlib_preset in v11c.EXTLIB_R2_PRESETS, f"Unknown extlib preset: {a.extlib_preset}"
        meta.update(v11c.EXTLIB_R2_PRESETS[a.extlib_preset])
        meta["extlib_r2_preset"] = str(a.extlib_preset)

    meta.update({
        "schema_version": "casmi_v11_meta_v1",
        "arm": str(a.arm_name),
        "mode": str(a.mode),
        "training_knobs": {
            "l2_base": float(a.l2_base),
            "l2_40m": float(a.l2_40m),
            "dom_scheme": str(a.dom_scheme),
            "scheme1": [x.strip() for x in a.scheme1.split(",") if x.strip()],
            "s2p_no_w05": bool(a.s2p_no_w05),
            "s2p_w05_top_k": eff_kw05,
            "gate_version": str(a.gate_version),
            "w_mlp_c2": float(a.w_mlp_c2),
            "w_mlp_c3": float(a.w_mlp_c3),
            "l2_40m_inference_overhead": "zero (pure training-time PL20 ridge regularization saved into pl16_weights & boosters)",
        },
        "gate_shift": float(a.gate_shift),
        "s2p_w05_top_k": eff_kw05,
        "s2p_w05_tail_mode": str(a.s2p_w05_tail_mode),
        "use_keep1_npx": bool(a.use_keep1_npx),
        "npx_alpha": float(a.npx_alpha),
        "npx_clip_val": float(a.npx_clip_val),
        "npx_standardize_r2_25": bool(a.npx_standardize_r2_25),
        "npx_sign": float(a.npx_sign),
        "npx_artifact_relpath": str(a.npx_artifact_relpath),
        "use_keep1_extlib_r2_hedge": bool(a.use_keep1_extlib_r2_hedge),
        "extlib_r2_dedup_multi_v13": True,
        "extlib_v4_relpath": str(a.extlib_v4_relpath or ""),
        "use_dreams_isorank_v4": bool(a.use_dir4),
        "dir4_tag": str(a.dir4_tag),
        "fail_closed_optional_assets": True,
    })
    if a.extlib_cos_min is not None:
        meta["extlib_r2_cos_min"] = float(a.extlib_cos_min)
    if a.extlib_cos_max is not None:
        meta["extlib_r2_cos_max"] = float(a.extlib_cos_max)
    if a.extlib_min_peaks is not None:
        meta["extlib_r2_min_peaks"] = int(a.extlib_min_peaks)
    if a.extlib_min_ent is not None:
        meta["extlib_r2_min_ent"] = float(a.extlib_min_ent)
    if a.extlib_min_margin is not None:
        meta["extlib_r2_min_margin"] = float(a.extlib_min_margin)
    if a.extlib_same_adduct_only is not None:
        meta["extlib_r2_same_adduct_only"] = bool(a.extlib_same_adduct_only)
    if a.extlib_use_eff_cos is not None:
        meta["extlib_r2_use_eff_cos"] = bool(a.extlib_use_eff_cos)
    return meta


def export_npx_ensemble_portable(
    out_dir: Path,
    folds_data: dict[int, dict[str, Any]],
    *,
    meta: dict[str, Any] | None = None,
    also_write_pkl: bool = False,
) -> Path:
    """Export popularity-free structural NPX ensemble in portable zero-pickle format (.npz + .txt)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_entries = []
    pkl_folds: dict[int, dict[str, Any]] = {}
    for fk in sorted(folds_data.keys()):
        fd = folds_data[fk]
        lr_name = f"npx_lr_f{fk}.npz"
        lgb_name = f"npx_lgb_f{fk}.txt"
        sc = fd["scaler"]
        lr = fd["lr"]
        gbm = fd["gbm"]
        np.savez(
            out_dir / lr_name,
            scaler_mean=np.asarray(sc.mean_, dtype=np.float64),
            scaler_scale=np.asarray(sc.scale_, dtype=np.float64),
            lr_coef=np.asarray(lr.coef_, dtype=np.float64).ravel(),
            lr_intercept=np.asarray(lr.intercept_, dtype=np.float64).ravel(),
        )
        bst = gbm.booster_ if hasattr(gbm, "booster_") else gbm
        bst.save_model(str(out_dir / lgb_name))
        fold_entries.append({
            "fold": int(fk),
            "lr_npz": lr_name,
            "lgb_txt": lgb_name,
            "w_lr": float(fd.get("w_lr", 0.5)),
            "w_lgb": float(fd.get("w_lgb", 0.5)),
        })
        if also_write_pkl:
            pkl_folds[int(fk)] = {
                "fold": int(fk),
                "scaler_mean": np.asarray(sc.mean_, dtype=np.float64),
                "scaler_scale": np.asarray(sc.scale_, dtype=np.float64),
                "lr_coef": np.asarray(lr.coef_, dtype=np.float64).ravel(),
                "lr_intercept": np.asarray(lr.intercept_, dtype=np.float64).ravel(),
                "lgb_booster": bst.model_to_string(),
                "w_lr": float(fd.get("w_lr", 0.5)),
                "w_lgb": float(fd.get("w_lgb", 0.5)),
            }

    manifest = {
        "schema_version": "casmi_v11_npx_ensemble_v1",
        "provenance": "100% popularity-free structural RDKit 26-phys + Morgan-2048 (zero PubChem citations/popularity, zero test overlap)",
        "n_phys": 26,
        "fp_bits": 2048,
        "folds": fold_entries,
        "meta": meta or {},
    }
    _write_clean_json(out_dir / "npx_manifest.json", manifest)
    if also_write_pkl:
        with (out_dir.parent / f"{out_dir.name}.pkl").open("wb") as fh:
            pickle.dump({"folds": pkl_folds, "meta": meta or {}}, fh, protocol=4)
    return out_dir


def train_and_export_npx_clean(
    out_dir: Path,
    *,
    forbidden_v13: set[str],
    folds: tuple[int, ...] = (0, 1, 3, 4),
    n_jobs: int = 6,
    also_write_pkl: bool = False,
) -> dict[str, Any]:
    """Train & export the popularity-free 4-fold structural NPX ensemble (exact screen_test3_npx_e180x.py recipe)."""
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    t0 = time.perf_counter()
    pk = C7 / "clean_pack_v4"
    pk_v13 = np.array([
        x.decode("ascii", "ignore").upper()[:14] if isinstance(x, (bytes, np.bytes_)) else str(x).upper()[:14]
        for x in np.load(pk / "mol_v13_key.npy")
    ])
    pk_np = np.load(pk / "mol_np_flag.npy")
    pk_fld = np.load(pk / "mol_fpnet_v9_folds.npy")
    pk_ptr = np.load(pk / "mol_spec_indptr.npy")
    s_env = np.load(pk / "spec_is_enveda.npy")
    smi_bytes = np.load(pk / "mol_smiles_bytes.npy").tobytes()
    smi_ptr = np.load(pk / "mol_smiles_ptr.npy")
    n_pk = len(pk_v13)
    pk_only_env = np.array(
        [bool(s_env[pk_ptr[i] : pk_ptr[i + 1]].all()) and (pk_ptr[i + 1] > pk_ptr[i]) for i in range(n_pk)],
        dtype=bool,
    )

    t1 = pd.read_parquet(
        NIGHT / "tier1_clean_direct/tier1_clean_direct_v2_plus_pcl2026.parquet",
        columns=["v13_key", "smiles", "in_open_np", "in_coconut", "in_lotus", "in_npatlas"],
    )
    t1["v13_key"] = t1["v13_key"].astype(str).str.upper().str[:14]
    t1_open_np_set = set(t1.loc[t1["in_open_np"] == 1, "v13_key"].tolist())

    valid_e180_mask = pk_only_env & (pk_np == 0) & (pk_fld >= 0) & np.array([k not in t1_open_np_set for k in pk_v13], dtype=bool)
    e180_only_all = set(pk_v13[valid_e180_mask].tolist())
    forb = set(pk_v13[pk_fld < 0].tolist()) | set(forbidden_v13)

    rng = np.random.default_rng(20261211)
    neg_idx = np.flatnonzero(valid_e180_mask & np.array([k not in forb for k in pk_v13], dtype=bool))
    sel_neg = rng.choice(neg_idx, size=min(24000, len(neg_idx)), replace=False)
    neg_smis = [smi_bytes[int(smi_ptr[i]) : int(smi_ptr[i + 1])].decode("ascii", "ignore").strip() for i in sel_neg]
    neg_folds = pk_fld[sel_neg].astype(int)

    t1_np = t1[(t1["in_lotus"] == 1) | (t1["in_coconut"] == 1) | (t1["in_npatlas"] == 1)]
    t1_np = t1_np[~t1_np["v13_key"].isin(forb) & ~t1_np["v13_key"].isin(e180_only_all)]
    t1_conf = t1_np[(t1_np["in_lotus"] == 1) | (t1_np["in_npatlas"] == 1)]
    t1_coco = t1_np[(t1_np["in_lotus"] == 0) & (t1_np["in_npatlas"] == 0) & (t1_np["in_coconut"] == 1)]
    n_conf = min(12000, len(t1_conf))
    n_coco = min(12000, len(t1_coco))
    pos_smis = (
        t1_conf.sample(n=n_conf, random_state=42)["smiles"].astype(str).tolist()
        + t1_coco.sample(n=n_coco, random_state=137)["smiles"].astype(str).tolist()
    )
    pos_folds = rng.integers(0, 5, size=len(pos_smis))

    tr_smis = neg_smis + pos_smis
    tr_y = np.concatenate([np.zeros(len(neg_smis), dtype=np.int32), np.ones(len(pos_smis), dtype=np.int32)])
    tr_fold = np.concatenate([neg_folds, pos_folds])

    tr_phys, tr_fp = v11c.featurize_npx_smiles(tr_smis)
    folds_data: dict[int, dict[str, Any]] = {}
    cv_aucs: dict[str, dict[str, float]] = {}

    for fk in folds:
        tr_m = tr_fold != fk
        va_m = tr_fold == fk
        sc = StandardScaler().fit(tr_phys[tr_m])
        Xtr_p = np.clip(sc.transform(tr_phys[tr_m]), -6.0, 6.0).astype(np.float32)
        Xva_p = np.clip(sc.transform(tr_phys[va_m]), -6.0, 6.0).astype(np.float32)
        Xtr_lr = sparse.hstack([tr_fp[tr_m], sparse.csr_matrix(Xtr_p)], format="csr")
        Xva_lr = sparse.hstack([tr_fp[va_m], sparse.csr_matrix(Xva_p)], format="csr")
        lr = LogisticRegression(C=0.25, max_iter=500, solver="lbfgs").fit(Xtr_lr, tr_y[tr_m])
        va_lr_l = lr.decision_function(Xva_lr)

        Xtr_gb = sparse.hstack([tr_fp[tr_m], sparse.csr_matrix(tr_phys[tr_m])], format="csr")
        Xva_gb = sparse.hstack([tr_fp[va_m], sparse.csr_matrix(tr_phys[va_m])], format="csr")
        gbm = lgb.LGBMClassifier(
            objective="binary", n_estimators=300, learning_rate=0.05, num_leaves=31, max_depth=6,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.0, reg_lambda=5.0, random_state=42 + fk, n_jobs=n_jobs, verbose=-1,
        )
        gbm.fit(Xtr_gb, tr_y[tr_m])
        va_gb_l = gbm.predict(Xva_gb, raw_score=True)
        va_ens_l = 0.5 * va_lr_l + 0.5 * va_gb_l
        cv_aucs[f"f{fk}"] = {
            "lr_auc": round(float(roc_auc_score(tr_y[va_m], va_lr_l)), 5),
            "lgb_auc": round(float(roc_auc_score(tr_y[va_m], va_gb_l)), 5),
            "ens_auc": round(float(roc_auc_score(tr_y[va_m], va_ens_l)), 5),
        }
        folds_data[int(fk)] = {"scaler": sc, "lr": lr, "gbm": gbm, "w_lr": 0.5, "w_lgb": 0.5}

    meta = {
        "n_neg": len(neg_smis),
        "n_pos": len(pos_smis),
        "n_conf": n_conf,
        "n_coco": n_coco,
        "cv_aucs": cv_aucs,
        "train_sec": round(time.perf_counter() - t0, 1),
    }
    export_npx_ensemble_portable(out_dir, folds_data, meta=meta, also_write_pkl=also_write_pkl)
    print(f"[npx-export] {out_dir} | aucs={json.dumps(cv_aucs)} | elapsed={meta['train_sec']}s", flush=True)
    return meta


def stage_kaggle_dataset(
    art_dir: Path,
    ds_dir: Path,
    *,
    ds_slug: str,
    ds_title: str,
    arm_name: str,
    manifest: dict[str, Any],
    v11_meta: dict[str, Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage a complete drop-in Kaggle v11 dataset directory matching frozen code-v7 + fusion-d9s3-v4."""
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)

    # Copy v11 runtime module
    shutil.copy2(THIS_DIR / "v11_unified_cell3.py", ds_dir / "v11_unified_cell3.py")
    # Copy exported arm directory under v11_deploy_artifacts/<arm_name>
    shutil.copytree(art_dir, ds_dir / "v11_deploy_artifacts" / arm_name)
    # Also write top-level v11_meta.json pointer/copy for convenience
    _write_clean_json(ds_dir / "v11_meta.json", v11_meta)

    s1_files: list[str] = []
    if not dry_run:
        assert V10_REF_DS.is_dir(), f"Missing clean v10 reference dir for helper/clean4 copy: {V10_REF_DS}"
        shutil.copy2(V10_REF_DS / "clean_pb6311_infer.py", ds_dir / "clean_pb6311_infer.py")
        shutil.copy2(V10_REF_DS / "clean_dreams_isorank_v2_infer.py", ds_dir / "clean_dreams_isorank_v2_infer.py")
        shutil.copytree(V10_REF_DS / "dreams_isorank_v2_clean4", ds_dir / "dreams_isorank_v2_clean4")
        shutil.copytree(V10_REF_DS / "fm_isorank_s2p_clean4", ds_dir / "fm_isorank_s2p_clean4")
        if bool(manifest.get("use_dreams_isorank_v4", False)):
            d4_tag = str(manifest.get("dir4_tag") or v11_meta.get("dir4_tag") or "last_ema")
            d4_src = C7 / "dreams_isorank_v4_np_clean4"
            d4_dst = ds_dir / "dreams_isorank_v4_np_clean4"
            d4_dst.mkdir(parents=True, exist_ok=True)
            for fk in range(5):
                ck_p = d4_src / f"dreams_isorank_v4_np_fold{fk}_{d4_tag}_fp16.pt"
                assert ck_p.is_file(), f"Missing DreaMS-IsoRank-v4-NP fold {fk} ckpt: {ck_p}"
                shutil.copy2(ck_p, d4_dst / ck_p.name)
        for ent in manifest.get("scheme1_models") or []:
            if str(ent.get("source", "v10")) == "v10":
                rel_p = str(ent["relpath"])
                src_w = C7 / rel_p
                assert src_w.is_file(), f"Missing Scheme-1 weight: {src_w}"
                dst_w = ds_dir / rel_p
                dst_w.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_w, dst_w)
                s1_files.append(f"{rel_p} ({dst_w.stat().st_size / 1e6:.1f} MB)")

    sha16, files_sha256 = build_sha256_manifest(ds_dir)
    _write_clean_json(
        ds_dir / "dataset-metadata.json",
        {"title": ds_title, "id": ds_slug, "licenses": [{"name": "MIT"}]},
    )
    prov = {
        "dataset": ds_slug,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha16": sha16,
        "arm": arm_name,
        "dry_run": bool(dry_run),
        "provenance": "100% clean-room MIT (zero BMDMS-NP, zero NIST, zero MEGx, zero fp_bits.npy)",
        "kaggle_mount_compat": [
            "russcore/casmi-clean-d9-7of11-code-v7",
            "russcore/casmi-fusion-d9s3-v4",
            "russcore/casmi-r316-weights",
            "russcore/casmi-token-submission-s12-pm9",
        ],
        "extlib_v4_source": "Mounted inside frozen russcore/casmi-clean-d9-7of11-code-v7/extlib_v4/clean_extlib_v4_strict_direct.npz (0 extra upload)",
        "scheme1_models": manifest.get("scheme1_models") or [],
        "scheme1_uploaded_weights": s1_files,
        "v11_meta": v11_meta,
        "oof_summary": manifest.get("oof_summary") or {},
        "n_files": len(files_sha256),
        "files_sha256": files_sha256,
    }
    _write_clean_json(ds_dir / "PROVENANCE_MANIFEST.json", prov)
    return prov


def run_dry_run(a: argparse.Namespace) -> int:
    """Fast CPU-only dry run: writes schema-valid v8_manifest.json, v11_meta.json, and SHA256 PROVENANCE_MANIFEST.json."""
    s1_keys = [x.strip() for x in a.scheme1.split(",") if x.strip()]
    for k in s1_keys:
        assert k in S1_MANIFEST_SPECS, f"Unknown scheme1 key: {k}"

    exp_dir = a.out_dir / a.arm_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    v11_meta = build_v11_meta_dict(a)

    manifest = {
        "arm": str(a.arm_name),
        "version": "v11",
        "dry_run": True,
        "feature_cols": [],
        "c2_feature_cols": [],
        "c3_feature_cols": [],
        "use_s2pv1": True,
        "s2p_no_w05": bool(a.s2p_no_w05),
        "s2p_w05_top_k": v11_meta["s2p_w05_top_k"],
        "s2p_scale": "Top20",
        "use_p2s_v2fd": False,
        "p2s_tag": "none",
        "use_bio5_c2": False,
        "bio5_cols": [],
        "use_fpnet_pb2": True,
        "use_stageb_symm": True,
        "use_m4k_symm": True,
        "use_dreams_isorank_v2": True,
        "use_dreams_isorank_v3": False,
        "use_dreams_isorank_v4": bool(a.use_dir4),
        "dir4_tag": str(a.dir4_tag),
        "scheme1_models": [S1_MANIFEST_SPECS[k]["manifest"] for k in s1_keys],
        "use_pl16": True,
        "pl16_cols": [],
        "pl16_weights": [],
        "l2_base": float(a.l2_base),
        "l2_40m": float(a.l2_40m),
        "dom_scheme": str(a.dom_scheme),
        "use_mlp_heads": bool(a.w_mlp_c2 > 0 or a.w_mlp_c3 > 0),
        "decoupled_gate": True,
        "gate_version": str(a.gate_version),
        "extra_gate_cols": [f"{k}_dual_z" for k in s1_keys],
        "w_mlp_c2": float(a.w_mlp_c2),
        "w_mlp_c3": float(a.w_mlp_c3),
        "mlp_seeds": [42, 137, 2026, 777, 999],
        "strict_cell2": True,
        "softmax_temp": 1.5,
        "folds": [0, 1, 3, 4],
        "seeds": [42, 137, 2026],
        "heads": ["ndcg", "bin", "mrr"],
        "gate_models": [],
        "oof_summary": {},
    }
    _write_clean_json(exp_dir / "v8_manifest.json", manifest)
    _write_clean_json(exp_dir / "v11_meta.json", v11_meta)

    sha16, files_sha256 = build_sha256_manifest(exp_dir)
    prov = {
        "arm": str(a.arm_name),
        "version": "v11",
        "dry_run": True,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha16": sha16,
        "n_files": len(files_sha256),
        "files_sha256": files_sha256,
    }
    _write_clean_json(exp_dir / "PROVENANCE_MANIFEST.json", prov)

    if a.stage_kaggle_ds:
        ds_dir = a.stage_ds_dir or (a.out_dir / f"ds_{a.ds_slug.split('/')[-1].replace('-', '_')}")
        ds_prov = stage_kaggle_dataset(
            exp_dir, ds_dir,
            ds_slug=a.ds_slug, ds_title=a.ds_title, arm_name=a.arm_name,
            manifest=manifest, v11_meta=v11_meta, dry_run=True,
        )
        print(f"[DRY-RUN STAGED DS] {ds_dir} | sha16={ds_prov['sha16']} files={ds_prov['n_files']}", flush=True)

    print(
        f"[DRY-RUN OK] {exp_dir} | sha16={sha16} | mode={a.mode} l2_40m={a.l2_40m} "
        f"kw05={v11_meta['s2p_w05_top_k']} gate_shift={v11_meta['gate_shift']} "
        f"npx={v11_meta['use_keep1_npx']} extlib_r2={v11_meta['use_keep1_extlib_r2_hedge']}",
        flush=True,
    )
    return 0


def _load_dir4_oof_map(folds: tuple[int, ...], dir4_tag: str = "last_ema") -> dict[tuple[int, str, str], float]:
    """Load fold-disjoint DreaMS-IsoRank-v4-NP OOF parquets (dreams_isorank_v4_np_oof_f{0,1,3,4}_{tag}.parquet)."""
    d4_dir = C7 / "dreams_isorank_v4_np_clean4"
    d4_map: dict[tuple[int, str, str], float] = {}
    merged_p = C7 / f"dreams_isorank_v4_np_oof961_4f_{dir4_tag}.parquet"
    if merged_p.is_file():
        df = pd.read_parquet(merged_p)
        sc_col = "dir4np_score" if "dir4np_score" in df.columns else "dir4_score"
        for f, m, s, v in zip(df["fold"], df["molecule_id"], df["smiles"], df[sc_col]):
            d4_map[(int(f), str(m), str(s))] = float(v)
        return d4_map
    for fk in folds:
        p_f = d4_dir / f"dreams_isorank_v4_np_oof_f{fk}_{dir4_tag}.parquet"
        assert p_f.is_file(), f"Missing DreaMS-IsoRank-v4-NP OOF fold {fk} parquet: {p_f}"
        df = pd.read_parquet(p_f)
        sc_col = "dir4np_score" if "dir4np_score" in df.columns else "dir4_score"
        for m, s, v in zip(df["molecule_id"], df["smiles"], df[sc_col]):
            d4_map[(int(fk), str(m), str(s))] = float(v)
    return d4_map


def attach_dir4_symm(df: pd.DataFrame, d4_map: dict[tuple[int, str, str], float], *, add_ens50: bool = True) -> pd.DataFrame:
    """Attach dir4_raw, dir4_z, dir4_gap, dir4_rk_inv (+ optional dir2_v4_ens50*) bit-identical to v11_unified_cell3.py."""
    out = df.reset_index(drop=True).copy()
    n = len(out)
    raw_a = np.zeros(n, dtype=np.float32)
    z_a = np.zeros(n, dtype=np.float32)
    gap_a = np.full(n, -4.0, dtype=np.float32)
    rk_a = np.zeros(n, dtype=np.float32)
    e50_raw_a = np.zeros(n, dtype=np.float32)
    e50_z_a = np.zeros(n, dtype=np.float32)
    e50_gap_a = np.full(n, -4.0, dtype=np.float32)
    e50_rk_a = np.zeros(n, dtype=np.float32)

    has_d2 = add_ens50 and ("dir2_z" in out.columns) and ("dir2_raw" in out.columns)
    for (_, _, _), g in out.groupby(["fold", "regime", "molecule_id"], sort=False):
        ix = g.index.to_numpy()
        fk = int(g["fold"].iloc[0])
        ms = str(g["molecule_id"].iloc[0])
        arr = np.full(len(ix), np.nan, dtype=np.float64)
        for j, smi in enumerate(g["smiles"].astype(str).tolist()):
            v = d4_map.get((fk, ms, smi))
            if v is not None and np.isfinite(v):
                arr[j] = float(v)
        fin = np.isfinite(arr)
        z, gap, rk = v11c._z_subset(np.where(fin, arr, 0.0), fin, clip=4.0)
        raw_a[ix] = np.where(fin, arr, 0.0).astype(np.float32)
        z_a[ix] = z
        gap_a[ix] = gap
        rk_a[ix] = rk
        if has_d2:
            d2z = g["dir2_z"].to_numpy(np.float64)
            if "dir2_rk_inv" in out.columns:
                d2_fin = g["dir2_rk_inv"].to_numpy(np.float64) > 0.0
            else:
                d2_fin = np.abs(g["dir2_raw"].to_numpy(np.float64)) > 1e-12
            e50 = 0.5 * d2z + 0.5 * z.astype(np.float64)
            ez, eg, erk = v11c._z_subset(e50, d2_fin | fin, clip=4.0)
            e50_raw_a[ix] = e50.astype(np.float32)
            e50_z_a[ix] = ez
            e50_gap_a[ix] = eg
            e50_rk_a[ix] = erk

    out["dir4_raw"] = raw_a
    out["dir4_z"] = z_a
    out["dir4_gap"] = gap_a
    out["dir4_rk_inv"] = rk_a
    if has_d2:
        out["dir2_v4_ens50"] = e50_raw_a
        out["dir2_v4_ens50_z"] = e50_z_a
        out["dir2_v4_ens50_gap"] = e50_gap_a
        out["dir2_v4_ens50_rk_inv"] = e50_rk_a
    return out


def run_full_fit_and_export(a: argparse.Namespace) -> int:
    """Full 4-fold OOF fit, export, bit-exact reload parity check, and SHA256 manifest generation."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    import eval_add145_stransfer_cpu as e145
    import eval_v9c_gate_v3_clean_cpu as g3c
    import eval_v9c_long11_symm17_cpu as l11ev
    import train_v9b_clean16_listnet_mlp_cpu as tv9b
    import train_v10_export_and_parity as tv10
    from eval_v8c_metagate_cpu import _logit, _mrr, _sig, _sm, build_hard_c2_nobeam
    from train_v8b_v7pb3_deploy_cpu import rescore_v7_pool_truth_absent
    from train_v8c_symm13fam_deploy_cpu import STAGEB_RAW_COLS, attach_stageb_symm
    from train_v8c_symm15fam_deploy_cpu import M4K_RAW_COLS, attach_m4k_symm
    from train_v8d_symm16fam_deploy_cpu import attach_dir2_symm

    t0 = time.perf_counter()
    torch.set_num_threads(int(a.n_jobs))
    folds = (0, 1, 3, 4)
    mlp_seeds = (42, 137, 2026, 777, 999)
    s1_keys = [x.strip() for x in a.scheme1.split(",") if x.strip()]
    for k in s1_keys:
        assert k in S1_MANIFEST_SPECS, f"Unknown scheme1 key: {k}"

    v11_meta = build_v11_meta_dict(a)
    eff_kw05 = v11_meta["s2p_w05_top_k"]
    dom_weights = DOM_SCHEMES[a.dom_scheme]

    exp_dir = a.out_dir / a.arm_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[v11-build] arm={a.arm_name} mode={a.mode} s1={s1_keys} l2_40m={a.l2_40m} "
        f"kw05={eff_kw05} dom={a.dom_scheme} gate={a.gate_version} sh={a.gate_shift} "
        f"w_mlp=({a.w_mlp_c2},{a.w_mlp_c3})",
        flush=True,
    )

    f3d_keys = set(json.loads((C7 / "l11_f3fold3d_seen_keys.json").read_text()))
    m8_man = json.loads((C7 / "kaggle_stage/ds_casmi_clean_v8d_assets_v1/v8_deploy_artifacts/v8d_Symm16Fam_S2Pv1Long_PL16_89f/v8_manifest.json").read_text())
    v8d_cols = list(m8_man["feature_cols"])
    if a.s2p_no_w05:
        v8d_cols = [c for c in v8d_cols if c not in ("s2p_w05_z", "s2p_delta_w05_z")]
    v9b_man = json.loads((C7 / "v9_deploy_artifacts/V9b_Clean16_NoW05_Bio5_LGB_MLP/v8_manifest.json").read_text())
    base_pl_cols = list(v9b_man["pl16_cols"])

    v8_old = pd.read_parquet(C7 / "v8_v7pb3_oof961.parquet")
    ans_v13 = {str(m): str(k) for m, k in zip(v8_old.loc[v8_old["y"] == 1, "molecule_id"], v8_old.loc[v8_old["y"] == 1, "v13_key"])}
    tag_map: dict[str, str] = {}
    unseen_mids: set[str] = set()
    for fk in folds:
        for r in pd.read_csv(PDIR / f"joint_oof_tims_f{fk}_answers.csv").itertuples(index=False):
            m = str(r.molecule_id)
            tag_map[m] = str(r.source_tag)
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
        for dt_f, sd, td in ((False, db_c2, top_c2), (True, db_c3, top_c3)):
            rdf = rescore_v7_pool_truth_absent(cdf, ans_v13, rdir, fk, drop_truth=dt_f)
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
                        seen_k.add(k)
                        tkv.append((k, float(v_arr[idx_r])))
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
            parts.append(g)
        return pd.concat(parts, ignore_index=True)

    sdf_t20 = pd.read_parquet(C7 / "fm_isorank_s2p_v1long_v7pb3_oof961_4f.parquet")
    s2m_t20 = {
        (int(r.fold), str(r.molecule_id), str(r.smiles)): (
            float(r.s2p_ref), float(r.s2p_lora), float(r.s2p_delta), float(r.s2p_w05), float(r.s2p_delta_w05)
        )
        for r in sdf_t20.itertuples(index=False)
    }
    sbdf = pd.read_parquet(C7 / "stageb_union_v8b_oof961_4f.parquet")
    sb_map = {(int(f), str(m), str(s)): row for f, m, s, row in zip(sbdf["fold"], sbdf["molecule_id"], sbdf["smiles"], sbdf[STAGEB_RAW_COLS].to_numpy(np.float64))}
    m4df = pd.read_parquet(C7 / "m4k_union_v8b_oof961_4f.parquet")
    m4_map = {(int(f), str(m), str(s)): row for f, m, s, row in zip(m4df["fold"], m4df["molecule_id"], m4df["smiles"], m4df[M4K_RAW_COLS].to_numpy(np.float64))}
    d2df = pd.read_parquet(C7 / "dreams_isorank_v2_v8b_oof961_4f.parquet")
    d2_map = {(int(f), str(m), str(s)): float(v) for f, m, s, v in zip(d2df["fold"], d2df["molecule_id"], d2df["smiles"], d2df["dir2_score"])}
    d4_map = _load_dir4_oof_map(folds, dir4_tag=str(a.dir4_tag)) if a.use_dir4 else {}

    s1_loaded = {}
    need_load = set(s1_keys) | {"t7", "l9", "l10"}
    for k in need_load:
        p_s1 = C7 / S1_MANIFEST_SPECS[k]["pq"]
        if p_s1.is_file():
            d = pd.read_parquet(p_s1)
            s1_loaded[k] = {
                (int(r.fold), str(r.molecule_id), str(r.smiles)): (
                    float(r.l11_p2s), float(r.l11_s2p), int(r.l11_told), int(r.l11_seen)
                )
                for r in d.itertuples(index=False)
            }

    def _build_reg(reg: str, sm: dict, tm: dict) -> tuple[pd.DataFrame, dict[str, float]]:
        d = _patch(v8_old[v8_old["regime"] == reg], sm, tm)
        d = attach_dir2_symm(attach_m4k_symm(attach_stageb_symm(d, sb_map), m4_map), d2_map)
        if a.use_dir4:
            d = attach_dir4_symm(d, d4_map, add_ens50=True)
        for k in sorted(s1_loaded.keys()):
            d = l11ev.attach_scheme1_symm(d, s1_loaded[k], k)
        d, st = e145.attach_s2p_v1_pruned_w05(d, s2m_t20, k_w05=(0 if a.s2p_no_w05 else eff_kw05))
        return d, st

    df_c2, s2p_stats_c2 = _build_reg("C2", db_c2, top_c2)
    df_c3, s2p_stats_c3 = _build_reg("C3", db_c3, top_c3)
    for _c in ("in_db", "in_l11", "in_big", "n_sources", "n_dups", "bm_rank_inv", "db_rank_inv", "db_score"):
        if _c in df_c2.columns:
            df_c2[_c] = df_c2[_c].astype(np.float64)
    df_nb = build_hard_c2_nobeam(df_c2)

    cols = list(v8d_cols)
    pl_cols = list(base_pl_cols)
    extra_gate_cols = []
    if a.use_dir4:
        cols.extend(["dir4_raw", "dir4_z", "dir4_gap", "dir4_rk_inv"])
        if a.dir4_include_ens50:
            cols.extend(["dir2_v4_ens50", "dir2_v4_ens50_z", "dir2_v4_ens50_gap", "dir2_v4_ens50_rk_inv"])
        pl_cols.append("dir4_z")
    for k in s1_keys:
        cols.extend(S1_MANIFEST_SPECS[k]["cols"])
        pl_cols.extend([f"{k}_p2s_z", f"{k}_s2p_z"])
        extra_gate_cols.append(f"{k}_dual_z")

    # Zero-leak training substitution on the 403 env_SEEN rows
    sub_pairs = []
    if "l11" in s1_keys:
        sub_src = "l10" if "l10" in s1_loaded else ("l9" if "l9" in s1_loaded else "t7")
        sub_pairs.append((S1_MANIFEST_SPECS["l11"]["cols"], S1_MANIFEST_SPECS[sub_src]["cols"]))
    if "nps" in s1_keys:
        sub_pairs.append((S1_MANIFEST_SPECS["nps"]["cols"], S1_MANIFEST_SPECS["t7"]["cols"]))

    def _sub_tr(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        seen_m = ~out["molecule_id"].astype(str).isin(unseen_mids)
        if seen_m.any():
            for dst_c, src_c in sub_pairs:
                for dc, sc in zip(dst_c, src_c):
                    out.loc[seen_m, dc] = out.loc[seen_m, sc].to_numpy()
        return out

    df_c2_tr = _sub_tr(df_c2)
    df_nb_tr = _sub_tr(df_nb)
    df_c3_tr = _sub_tr(df_c3)

    # Ensure COLS_40M_PL in e145 covers l9 too if l9 is selected
    orig_cols_40m = e145.COLS_40M_PL
    e145.COLS_40M_PL = COLS_40M_PL
    try:
        pl_w_folds = []
        l2_m, l3_m, m2_m, m3_m, y_m, dr_m, lk_m = {}, {}, {}, {}, {}, {}, {}
        gx_all, gy, gf, g_reg, g_mid = [], [], [], [], []
        va_c2_f0_cache = None

        for fk in folds:
            tf = time.perf_counter()
            tr_folds = [f for f in folds if f != fk]
            tr_pl = pd.concat(
                [df_c2_tr[(df_c2_tr["fold"] != fk) & (df_c2_tr["is_lk"] == 0)], df_c3_tr[df_c3_tr["fold"] != fk]],
                ignore_index=True,
            )
            w_o = e145.fit_monotone_pl_weighted(
                tr_pl, pl_cols, tag_map, dom_weights=dom_weights, l2_base=float(a.l2_base), l2_40m=float(a.l2_40m),
            )
            pl_w_folds.append(w_o)

            va_c2 = e145.apply_pl_feats_fast(df_c2[df_c2["fold"] == fk], pl_cols, w_o).reset_index(drop=True)
            va_c3 = e145.apply_pl_feats_fast(df_c3[df_c3["fold"] == fk], pl_cols, w_o).reset_index(drop=True)
            if fk == 0:
                va_c2_f0_cache = va_c2.copy()

            c2_p, nb_p, c3_p = [], [], []
            for fi in tr_folds:
                oth = [f for f in tr_folds if f != fi]
                in_pl = pd.concat(
                    [df_c2_tr[(df_c2_tr["fold"].isin(oth)) & (df_c2_tr["is_lk"] == 0)], df_c3_tr[df_c3_tr["fold"].isin(oth)]],
                    ignore_index=True,
                )
                w_in = e145.fit_monotone_pl_weighted(
                    in_pl, pl_cols, tag_map, dom_weights=dom_weights, l2_base=float(a.l2_base), l2_40m=float(a.l2_40m),
                )
                c2_p.append(e145.apply_pl_feats_fast(df_c2_tr[(df_c2_tr["fold"] == fi) & (df_c2_tr["is_lk"] == 0)], pl_cols, w_in))
                nb_p.append(e145.apply_pl_feats_fast(df_nb_tr[(df_nb_tr["fold"] == fi) & (df_nb_tr["is_lk"] == 0)], pl_cols, w_in))
                c3_p.append(e145.apply_pl_feats_fast(df_c3_tr[df_c3_tr["fold"] == fi], pl_cols, w_in))

            tr_c2 = pd.concat(c2_p, ignore_index=True)
            tr_nb = pd.concat(nb_p, ignore_index=True)
            tr3 = pd.concat(c3_p, ignore_index=True)
            tr2 = pd.concat([tr_c2, tr_nb], ignore_index=True)

            def _group_dom_weights(df_g: pd.DataFrame, mult: float) -> np.ndarray:
                ws = []
                for (_, _, m_i), _ in df_g.groupby(["fold", "regime", "molecule_id"], sort=False):
                    ws.append(mult * e145.dom_weight_of_tag(tag_map.get(str(m_i), ""), dom_weights))
                return np.asarray(ws, dtype=np.float64)

            w2_l = np.concatenate([_group_dom_weights(tr_c2, 1.0), _group_dom_weights(tr_nb, 0.7)])
            w3_l = _group_dom_weights(tr3, 1.0)
            g2_tr = tr2.groupby(["fold", "regime", "molecule_id"], sort=False).size().tolist()
            g3_tr = tr3.groupby(["fold", "regime", "molecule_id"], sort=False).size().tolist()

            va_all = pd.concat([va_c2, va_c3], ignore_index=True)
            Xva = va_all[cols].to_numpy(np.float32)

            l2_va = tv10.fit_export_3obj_lgb(tr2[cols].to_numpy(np.float32), tr2["y"].to_numpy(np.float32), g2_tr, w2_l, Xva, exp_dir, "head_c2", fk, n_jobs=int(a.n_jobs))
            l3_va = tv10.fit_export_3obj_lgb(tr3[cols].to_numpy(np.float32), tr3["y"].to_numpy(np.float32), g3_tr, w3_l, Xva, exp_dir, "head_c3", fk, n_jobs=int(a.n_jobs))

            if a.w_mlp_c2 > 0:
                m2_va = tv10.fit_export_mlp_fast_gpu(
                    tr2[cols].to_numpy(np.float32), tr2["y"].to_numpy(np.float32), g2_tr, w2_l, Xva,
                    save_prefix=(exp_dir / f"head_c2_f{fk}"),
                    seeds=mlp_seeds, d_hid=128, dropout=0.25, wd=2e-2, epochs=30,
                )
            else:
                m2_va = l2_va.copy()
            if a.w_mlp_c3 > 0:
                m3_va = tv10.fit_export_mlp_fast_gpu(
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
                    ix = g.index.to_numpy()
                    key = (reg_nm, int(fk), str(m))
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
            print(f"  [f{fk}] trained & exported in {time.perf_counter()-tf:.1f}s", flush=True)
    finally:
        e145.COLS_40M_PL = orig_cols_40m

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
        w = _sig(_logit(float(pg[i])) + float(a.gate_shift))
        sc_v = dr_m[key] if (reg != "C3" and lk_m[key] == 1) else (w * p2r + (1.0 - w) * p3r)
        mv = _mrr(y_m[key], sc_v)
        if reg == "C2":
            c2_m[m] = mv
        else:
            c3_m[m] = mv

    mids = sorted(c2_m.keys())
    u_mask = np.asarray([m in unseen_mids for m in mids], dtype=bool)
    env_mask = np.asarray(["enveda" in tag_map.get(m, "") for m in mids], dtype=bool) & u_mask
    c3a_mask = np.asarray(["c3a" in tag_map.get(m, "") for m in mids], dtype=bool) & u_mask
    np_mask = np.asarray(["np" in tag_map.get(m, "") for m in mids], dtype=bool) & u_mask
    c2_v = np.asarray([c2_m[m] for m in mids])
    c3_v = np.asarray([c3_m[m] for m in mids])
    m65_v = 0.65 * c2_v + 0.35 * c3_v
    c2_553510 = 0.55 * float(c2_v[env_mask].mean()) + 0.35 * float(c2_v[c3a_mask].mean()) + 0.10 * float(c2_v[np_mask].mean())
    c3_553510 = 0.55 * float(c3_v[env_mask].mean()) + 0.35 * float(c3_v[c3a_mask].mean()) + 0.10 * float(c3_v[np_mask].mean())
    s_transfer = 0.90 * c2_553510 + 0.10 * c3_553510
    pl_w_export = np.mean(pl_w_folds, axis=0).tolist()

    # Optional NPX structural ensemble training or copy
    npx_meta: dict[str, Any] | None = None
    if a.train_npx:
        oof_all_v13 = (
            set(ans_v13.values())
            | set(df_c2["v13_key"].astype(str).str.upper().str[:14].tolist())
            | set(df_c3["v13_key"].astype(str).str.upper().str[:14].tolist())
        )
        npx_meta = train_and_export_npx_clean(
            exp_dir / a.npx_artifact_relpath,
            forbidden_v13=oof_all_v13,
            folds=folds,
            n_jobs=int(a.n_jobs),
            also_write_pkl=bool(a.also_write_npx_pkl),
        )
    elif a.npx_artifact_dir:
        src_npx = Path(a.npx_artifact_dir)
        dst_npx = exp_dir / a.npx_artifact_relpath
        if src_npx.is_dir():
            if dst_npx.exists():
                shutil.rmtree(dst_npx)
            shutil.copytree(src_npx, dst_npx)
        elif src_npx.is_file():
            dst_npx.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_npx, exp_dir / src_npx.name)

    manifest = {
        "arm": str(a.arm_name),
        "version": "v11",
        "feature_cols": cols,
        "c2_feature_cols": cols,
        "c3_feature_cols": cols,
        "use_s2pv1": True,
        "s2p_no_w05": bool(a.s2p_no_w05),
        "s2p_w05_top_k": eff_kw05,
        "s2p_scale": "Top20",
        "use_p2s_v2fd": False,
        "p2s_tag": "none",
        "use_bio5_c2": False,
        "bio5_cols": [],
        "use_fpnet_pb2": True,
        "use_stageb_symm": True,
        "use_m4k_symm": True,
        "use_dreams_isorank_v2": True,
        "use_dreams_isorank_v3": False,
        "use_dreams_isorank_v4": bool(a.use_dir4),
        "dir4_tag": str(a.dir4_tag),
        "scheme1_models": [S1_MANIFEST_SPECS[k]["manifest"] for k in s1_keys],
        "use_pl16": True,
        "pl16_cols": pl_cols,
        "pl16_weights": pl_w_export,
        "l2_base": float(a.l2_base),
        "l2_40m": float(a.l2_40m),
        "dom_scheme": str(a.dom_scheme),
        "use_mlp_heads": bool(a.w_mlp_c2 > 0 or a.w_mlp_c3 > 0),
        "decoupled_gate": True,
        "gate_version": str(a.gate_version),
        "extra_gate_cols": extra_gate_cols,
        "w_mlp_c2": float(a.w_mlp_c2),
        "w_mlp_c3": float(a.w_mlp_c3),
        "mlp_seeds": list(mlp_seeds),
        "strict_cell2": True,
        "softmax_temp": 1.5,
        "folds": list(folds),
        "seeds": [42, 137, 2026],
        "heads": ["ndcg", "bin", "mrr"],
        "gate_models": gate_models_export,
        "oof_summary": {
            "unseen558_S_transfer": round(float(s_transfer), 5),
            "unseen558_c2_553510": round(float(c2_553510), 5),
            "unseen558_c3_553510": round(float(c3_553510), 5),
            "unseen558_m65": round(float(m65_v[u_mask].mean()), 5),
            "unseen558_c2": round(float(c2_v[u_mask].mean()), 5),
            "unseen558_c3": round(float(c3_v[u_mask].mean()), 5),
            "unseen558_gate_auc": round(auc_u, 4),
            "all961_m65": round(float(m65_v.mean()), 5),
            "s2p_w05_stats_c2": s2p_stats_c2,
            "s2p_w05_stats_c3": s2p_stats_c3,
            "n_feats": len(cols),
            "gate_dim": int(gx_all.shape[1]),
        },
    }
    if npx_meta is not None:
        v11_meta["npx_train_meta"] = npx_meta
    _write_clean_json(exp_dir / "v8_manifest.json", manifest)
    _write_clean_json(exp_dir / "v11_meta.json", v11_meta)

    # Bit-exact reload parity audit via v11_unified_cell3.py
    h2_r, h3_r = v11c._load_boosters(exp_dir, manifest)
    man_f0 = dict(manifest)
    man_f0["folds"] = [0]
    man_f0["gate_models"] = [gate_models_export[0]]
    h2_f0, h3_f0 = v11c._load_boosters(exp_dir, man_f0)
    max_sc_diff, max_pg_diff, n_chk = 0.0, 0.0, 0
    for m, g in va_c2_f0_cache.groupby("molecule_id", sort=False):
        ms = str(m)
        key = ("C2", 0, ms)
        if key not in l2_m:
            continue
        fd = {c: g[c].to_numpy(np.float32) for c in g.columns if pd.api.types.is_numeric_dtype(g[c])}
        sc_rel, pg_rel = v11c.score_v8_molecule_from_features(fd, man_f0, h2_f0, h3_f0, float(a.gate_shift))
        idx_g = next(i for i in range(len(gy)) if g_reg[i] == "C2" and int(gf[i]) == 0 and g_mid[i] == ms)
        p2r = _sm((1.0 - a.w_mlp_c2) * l2_m[key] + a.w_mlp_c2 * m2_m[key], 1.5)
        p3r = _sm((1.0 - a.w_mlp_c3) * l3_m[key] + a.w_mlp_c3 * m3_m[key], 1.5)
        w = _sig(_logit(float(pg[idx_g])) + float(a.gate_shift))
        sc_exp = w * p2r + (1.0 - w) * p3r
        max_sc_diff = max(max_sc_diff, float(np.max(np.abs(sc_rel - sc_exp))))
        max_pg_diff = max(max_pg_diff, abs(float(pg_rel) - float(pg[idx_g])))
        sc_4f, pg_4f = v11c.score_v8_molecule_from_features(fd, manifest, h2_r, h3_r, float(a.gate_shift))
        assert np.all(np.isfinite(sc_4f)) and np.isfinite(pg_4f)
        n_chk += 1
        if n_chk >= 40:
            break
    assert max_sc_diff < 1e-4 and max_pg_diff < 1e-4, f"Reload parity failed: sc={max_sc_diff} pg={max_pg_diff}"

    sha16, files_sha256 = build_sha256_manifest(exp_dir)
    prov = {
        "arm": str(a.arm_name),
        "version": "v11",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha16": sha16,
        "reload_parity": {"n_checked": n_chk, "max_sc_diff": max_sc_diff, "max_pg_diff": max_pg_diff},
        "oof_summary": manifest["oof_summary"],
        "n_files": len(files_sha256),
        "files_sha256": files_sha256,
    }
    _write_clean_json(exp_dir / "PROVENANCE_MANIFEST.json", prov)

    if a.stage_kaggle_ds:
        ds_dir = a.stage_ds_dir or (a.out_dir / f"ds_{a.ds_slug.split('/')[-1].replace('-', '_')}")
        ds_prov = stage_kaggle_dataset(
            exp_dir, ds_dir,
            ds_slug=a.ds_slug, ds_title=a.ds_title, arm_name=a.arm_name,
            manifest=manifest, v11_meta=v11_meta, dry_run=False,
        )
        print(f"[STAGED DS] {ds_dir} | sha16={ds_prov['sha16']} files={ds_prov['n_files']}", flush=True)

    print(
        f"[DONE] {exp_dir} | sha16={sha16} | parity(sc={max_sc_diff:.2e}, pg={max_pg_diff:.2e}) | "
        f"S_transfer={manifest['oof_summary']['unseen558_S_transfer']:.5f} | elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--mode", choices=("pure_lgb", "mlp30"), default="pure_lgb")
    ap.add_argument("--scheme1", default="t7,l10,l11,nps")
    ap.add_argument("--l2-base", type=float, default=0.05)
    ap.add_argument("--l2-40m", type=float, default=1.50)
    ap.add_argument("--dom-scheme", choices=tuple(DOM_SCHEMES.keys()), default="uniform")
    ap.add_argument("--s2p-w05-top-k", type=int, default=8, help="<=0 disables pruning (all w05 like v10)")
    ap.add_argument("--s2p-w05-tail-mode", choices=("mask_zero", "interp_half"), default="mask_zero")
    ap.add_argument("--s2p-no-w05", action="store_true")
    ap.add_argument("--gate-version", choices=("g0", "g2_noset", "g3_clean"), default=None)
    ap.add_argument("--gate-shift", type=float, default=0.75)
    ap.add_argument("--w-mlp-c2", type=float, default=None)
    ap.add_argument("--w-mlp-c3", type=float, default=None)
    # Default-OFF KEEP1 NPX flags
    ap.add_argument("--use-keep1-npx", action="store_true")
    ap.add_argument("--npx-alpha", type=float, default=0.10)
    ap.add_argument("--npx-clip-val", type=float, default=4.0)
    ap.add_argument("--npx-standardize-r2-25", action="store_true")
    ap.add_argument("--npx-sign", type=float, default=1.0)
    ap.add_argument("--npx-artifact-relpath", default="npx_ensemble")
    ap.add_argument("--train-npx", action="store_true")
    ap.add_argument("--npx-artifact-dir", default="")
    ap.add_argument("--also-write-npx-pkl", action="store_true")
    # Default-OFF KEEP1 ExtLib v4 Tier-2 Rank-2 Hedge flags
    ap.add_argument("--use-keep1-extlib-r2-hedge", action="store_true")
    ap.add_argument("--extlib-preset", choices=("", "samead_075_090_k5_ent65", "effcos_072_090_k4"), default="samead_075_090_k5_ent65")
    ap.add_argument("--extlib-cos-min", type=float, default=None)
    ap.add_argument("--extlib-cos-max", type=float, default=None)
    ap.add_argument("--extlib-min-peaks", type=int, default=None)
    ap.add_argument("--extlib-min-ent", type=float, default=None)
    ap.add_argument("--extlib-min-margin", type=float, default=None)
    ap.add_argument("--extlib-same-adduct-only", type=int, choices=(0, 1), default=None)
    ap.add_argument("--extlib-use-eff-cos", type=int, choices=(0, 1), default=None)
    ap.add_argument("--extlib-v4-relpath", default="")
    # Default-OFF DreaMS-IsoRank-v4-NP flags (0.0s extra DreaMS backbone compute!)
    ap.add_argument("--use-dir4", action="store_true")
    ap.add_argument("--dir4-tag", default="last_ema")
    ap.add_argument("--dir4-include-ens50", action="store_true")
    # Output & staging
    ap.add_argument("--out-dir", type=Path, default=THIS_DIR / "v11_deploy_artifacts")
    ap.add_argument("--stage-kaggle-ds", action="store_true")
    ap.add_argument("--stage-ds-dir", type=Path, default=None)
    ap.add_argument("--ds-slug", default="russcore/casmi-clean-v11-assets-v1")
    ap.add_argument("--ds-title", default="CASMI Clean v11 RuntimeOpt Assets v1")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")

    a = ap.parse_args(argv)
    if a.mode == "pure_lgb":
        if a.w_mlp_c2 is None:
            a.w_mlp_c2 = 0.0
        if a.w_mlp_c3 is None:
            a.w_mlp_c3 = 0.0
        if a.gate_version is None:
            a.gate_version = "g2_noset"
    else:
        if a.w_mlp_c2 is None:
            a.w_mlp_c2 = 0.30
        if a.w_mlp_c3 is None:
            a.w_mlp_c3 = 0.30
        if a.gate_version is None:
            a.gate_version = "g3_clean"
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.dry_run:
        return run_dry_run(a)
    return run_full_fit_and_export(a)


if __name__ == "__main__":
    raise SystemExit(main())
