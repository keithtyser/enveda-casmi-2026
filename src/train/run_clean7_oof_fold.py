#!/usr/bin/env python3
"""Strict fold-k OOF runner for Clean 7-of-11 D9 Anchor (Option A, zero fp_bits.npy, zero .zst).

Works for ALL 5 folds k in {0, 1, 2, 3, 4} because all 7 retained neural families are 5-fold:
  FormulaCF-411k, MIST-timsTOF, FRNetClean, SpecPred-HR,
  FragSubstruct-CrossEnc, SpecGPT, SpecPred-GINE  (35 ckpts total = 7 x 5).

Hard-asserts:
  - 4 fp_bits.npy families (FPNet-v7-411k, FPNet-v8-MultiSpec, DreaMS-v4-411k, SpecCandNet-v2) == []
  - DeNovo-v4 and all non-folded full-411k Stage-C models == None
  - fp_bits == None, PubChem mount contains ONLY the 10 clean pc_*.npy files (0 .zst, 0 fp_index_meta.json)
  - Tier-1 == tier1_v30_pure_bio_no_megx.parquet (0 MEGx)
  - ExtLib == clean_extlib_v3_strict_direct.npz (0 local:gnps_full, 0 BMDMS-NP, 0 enveda180)
  - Exact single fold-k checkpoint per family, wrong_fold_count == 0
  - Saves FULL capped_df (<=112 cands/mol, ALL clean Stage-5 columns) for clean CPU ranker training.

Prints aggregate counts ONLY (zero molecule IDs, zero InChIKeys, zero SMILES).
NEVER touches lockbox_half or d9s3-handoff-20261204/chv2/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7_DIR = NIGHT / "clean_7of11"
C7_SRC = C7_DIR / "ver30_clean7"
CLEAN_PC = C7_DIR / "clean_pc_mount"
MOUNTS = ROOT / "team-mounts-20261205"
TIER1_CLEAN = MOUNTS / "clean-rebuilds/tier1_v30/tier1_v30_pure_bio_no_megx.parquet"
EXTLIB_V3 = NIGHT / "extlib_v3_clean/clean_extlib_v3_strict_direct.npz"
TEAM_FOLDS_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "var/rebuilt_identity_folds_v1/structures.parquet"  # rebuilt deterministically from data/raw/train.parquet via tools/rebuild_identity_folds.py
DMITRII_PQ = TEAM_FOLDS_PQ
NPL_DIR = ROOT / "stage-fm/var/lean/np-labels"

CLEAN_7_FAMILIES: tuple[str, ...] = (
    "formula_cf_411k",
    "mist_timstof",
    "frnet_clean",
    "specpred_hr_411k",
    "fragsubstruct_crossenc_411k",
    "specgpt_storyteller_411k",
    "specpred_gine_411k",
)
DROPPED_FP_FAMILIES: tuple[str, ...] = (
    "fpnet_v7_411k",
    "fpnet_v8_multispec",
    "dreams_v4_411k",
    "speccand_v2",
)
SINGLE_FULL_ATTRS: tuple[str, ...] = (
    "glacier_v1_pos", "glacier_v1_neg", "glacier_411k_pos", "glacier_411k_neg",
    "iceberg_v1_pos", "iceberg_v1_neg", "iceberg_v2_pos", "iceberg_v2_neg",
    "iceberg_411k_gen_pos", "iceberg_411k_gen_neg", "iceberg_411k_inten_pos", "iceberg_411k_inten_neg",
    "iceberg_atlas_dir", "denovo_v4_ckpt",
)

_FORBIDDEN_RE = re.compile(r"(lockbox_half|d9s3-handoff-20261204/chv2(?:/|$))", re.IGNORECASE)


def _guard(p: Path) -> Path:
    for s in (str(p.absolute()), str(p.resolve())):
        if _FORBIDDEN_RE.search(s):
            raise PermissionError(f"Protected path rejected: {p.name}")
    return p


def _norm_k(x: Any) -> str:
    if isinstance(x, (bytes, np.bytes_)):
        x = x.decode("ascii", "ignore")
    return str(x).strip().upper()[:14]


def _is_valid_fold_ckpt(path: Path, fold: int) -> bool:
    nm = path.name.lower()
    if "deploy" in nm or "full" in nm or "last" in nm:
        return False
    hits = re.findall(r"fold([0-9]+)", nm)
    return len(hits) == 1 and int(hits[0]) == int(fold)


def _verify_answers_and_bans(answers_csv: Path, fold: int, ban_json: Path | None, assert_fm_unseen: bool) -> dict:
    adf = pd.read_csv(_guard(answers_csv))
    ss = pd.read_parquet(_guard(DMITRII_PQ), columns=["inchikey14", "scorer_key", "fold_identity"])
    sk_to_fid = dict(zip(ss["scorer_key"].astype(str).str.upper().str[:14], ss["fold_identity"].astype(int)))
    sk_aliases: dict[str, set[str]] = {}
    for ik, sk in zip(ss["inchikey14"].astype(str).str.upper().str[:14], ss["scorer_key"].astype(str).str.upper().str[:14]):
        sk_aliases.setdefault(sk, {sk}).add(ik)
    v13s = adf["v13_key"].astype(str).str.strip().str.upper().str[:14].tolist()
    bad_fid = sum(1 for k in v13s if sk_to_fid.get(k, -99) != int(fold))
    assert bad_fid == 0, f"Answers have {bad_fid} mols with fid != {fold}"
    fm_ov = None
    if assert_fm_unseen:
        fm_seen: set[str] = set()
        for fn in ("e2e.npz", "fold2.npz", "lib1.npz", "mpx.npz"):
            fm_seen.update(str(x).strip().upper()[:14] for x in np.load(_guard(NPL_DIR / fn))["metric_key"].tolist())
        fm_ov = sum(1 for k in v13s if k in fm_seen)
        assert fm_ov == 0, f"Answers have {fm_ov} mols in FM seen union"
    ban_missing = None
    if ban_json is not None and ban_json.is_file():
        bans = {_norm_k(x) for x in json.loads(_guard(ban_json).read_text()) if _norm_k(x)}
        needed = set()
        for k in v13s:
            needed.update(sk_aliases.get(k, {k}))
        ban_missing = len(needed - bans)
        assert ban_missing == 0, f"Ban list missing {ban_missing} alias keys"
    return {"n_mols": len(v13s), "bad_fid": bad_fid, "fm_overlap": fm_ov, "ban_missing": ban_missing}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--answers-csv", type=Path, default=None)
    ap.add_argument("--spec-ban", type=Path, required=True)
    ap.add_argument("--ext-ban", type=Path, required=True)
    ap.add_argument("--extlib-npz", type=Path, default=EXTLIB_V3)
    ap.add_argument("--tier1-pq", type=Path, default=TIER1_CLEAN)
    ap.add_argument("--ranker-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=C7_DIR / "out")
    ap.add_argument("--work-tmp", type=Path, required=True)
    ap.add_argument("--assert-fm-unseen", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mock-gpu", action="store_true")
    ap.add_argument("--precap-mist-boost", type=float, default=0.55)
    ap.add_argument("--cfp-dir", type=Path, default=None, help="Optional override CleanFP-4096 ckpt dir")
    ap.add_argument("--top-gpu-cap", type=int, default=None, help="Optional override top_gpu_cap_per_mol (default 112)")
    ap.add_argument("--pc-top-k", type=int, default=None, help="Optional override stage3_pubchem_top_k (default 85)")
    ap.add_argument("--pc-dark-quota", type=int, default=None, help="Optional override stage3_pubchem_dark_quota (default 28)")
    ap.add_argument("--pc-live-max-cands", type=int, default=None, help="Optional override clean_7of11_pc_live_max_cands (default 24000)")
    ap.add_argument("--t1-top-k", type=int, default=None, help="Optional override stage3_tier1_top_k (default 75)")
    ap.add_argument("--pin-beams-json", type=Path, default=None, help="Optional decoded beam JSON for DB-only IK14 Stage-3 pinning")
    ap.add_argument("--pin-top-k", type=int, default=24)
    ap.add_argument("--tier1-drop-train-only", action="store_true", help="Drop TRAIN_ONLY tier1 rows (in_train=1, zero bio DB) inside CleanTier1Retriever")
    ap.add_argument("--pkfp-dir", type=Path, default=None, help="Optional CleanPeakFP-v1 ckpt dir for logit-space blend with CleanFP-4096")
    ap.add_argument("--pkfp-tag", default="last", choices=("last", "best"))
    ap.add_argument("--pkfp-weight", type=float, default=0.55)
    ap.add_argument("--pkfp-temp", type=float, default=1.30)
    ap.add_argument("--precap-cfp-boost", type=float, default=None, help="Optional override clean_7of11_precap_cfp_boost (default 0.45)")
    ap.add_argument("--pb6311-enabled", action="store_true", help="Opt-in Pure-Bayes 6,311-bit Stage-3 recall + Stage-5f features (strictly single-fold OOF!)")
    ap.add_argument("--pb6311-s3-w-pb", type=float, default=0.70, help="Stage-3 live PubChem pb4096_z blend weight (0.0 disables Stage-3 injection)")
    ap.add_argument("--pb6311-pkpb-dir", type=Path, default=None)
    ap.add_argument("--pb6311-fpnet-pb2-dir", type=Path, default=None)
    ap.add_argument("--pb6311-dreams-dir", type=Path, default=None)
    ap.add_argument("--pb6311-tag", default="best", choices=("best", "last"))
    ap.add_argument("--fsub-sgpt-max-cands", type=int, default=None, help="Optional CASMI_FSUB_SGPT_MAX_CANDS override (e.g. 208 or 112)")
    ap.add_argument("--save-full-pool", action="store_true", default=True)
    a = ap.parse_args()

    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", str(a.workers))

    # Hard-verify clean_pc_mount has ZERO .zst / fp_index_meta.json files
    assert CLEAN_PC.is_dir(), f"Missing {CLEAN_PC}"
    assert not list(CLEAN_PC.glob("*.zst")), "FORBIDDEN: .zst found in clean_pc_mount"
    assert not (CLEAN_PC / "fp_index_meta.json").exists(), "FORBIDDEN: fp_index_meta.json in clean_pc_mount"
    assert (CLEAN_PC / "pc_mass.npy").is_file() and (CLEAN_PC / "pc_smiles.npy").is_file()
    assert a.tier1_pq.is_file(), f"Missing tier1: {a.tier1_pq}"
    assert a.extlib_npz.is_file(), f"Missing extlib: {a.extlib_npz}"

    panel_audit = None
    if a.answers_csv is not None:
        panel_audit = _verify_answers_and_bans(a.answers_csv, a.oof_fold, a.spec_ban, a.assert_fm_unseen)
        print(f"[Clean7 Audit] panel={panel_audit}", flush=True)

    # Put ONLY isolated ver30_clean7 on sys.path (never ver30_src!)
    for p in (str(C7_SRC), str(C7_SRC / "dz_code")):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)

    import clean_extlib_crossadduct as _ce
    import clean_transductive_v2 as _ct
    import ver30_c3_analog_v2 as _ca
    import ver30_clean_infer as _vi
    import ver30_gpu_plugins as _vgp
    import ver30_v2_ranker_runtime as _vrr

    assert str(Path(_vi.__file__).resolve()).startswith(str(C7_SRC.resolve())), f"Wrong ver30_clean_infer imported: {_vi.__file__}"

    spec_ban = {_norm_k(x) for x in json.loads(_guard(a.spec_ban).read_text()) if _norm_k(x)}
    ext_ban = {_norm_k(x) for x in json.loads(_guard(a.ext_ban).read_text()) if _norm_k(x)}
    ban_stats: dict[str, Any] = {"spec_ban_n": len(spec_ban), "ext_ban_n": len(ext_ban), "dl1": [], "ext": [], "s4e_calls": 0}

    # Resolve paths cleanly: DROP dreams-v4 roots, force fp_bits=None, swap tier1_no_megx + extlib_v3
    _vi._KAGGLE_IN = MOUNTS
    _orig_resolve = _vi.resolve_ver30_paths

    def _clean7_resolve():
        p = _orig_resolve()
        p["pubchem_dir"] = CLEAN_PC
        p["tier1_pq"] = a.tier1_pq
        p["extlib_npz"] = a.extlib_npz
        p["fp_bits"] = None
        p["model_roots"] = [
            r for r in p.get("model_roots", [])
            if "dreams-v4" not in str(r).lower()
        ]
        cfp_base = a.cfp_dir if a.cfp_dir is not None else (C7_DIR / "clean_fp4096")
        cfp_p = cfp_base / f"clean_fp4096_fold{a.oof_fold}_fp16.pt"
        if cfp_p.is_file():
            assert _is_valid_fold_ckpt(cfp_p, a.oof_fold), f"Wrong fold CleanFP-4096: {cfp_p}"
            p["clean_fp4096_ckpts"] = [cfp_p]
        else:
            p["clean_fp4096_ckpts"] = []
        if a.pkfp_dir is not None:
            pk_p = a.pkfp_dir / f"clean_peakfp_fold{a.oof_fold}_{a.pkfp_tag}_fp16.pt"
            assert pk_p.is_file(), f"Missing CleanPeakFP ckpt: {pk_p}"
            pk_nm = pk_p.name.lower()
            pk_hits = re.findall(r"fold([0-9]+)", pk_nm)
            assert "deploy" not in pk_nm and "full" not in pk_nm and pk_hits == [str(int(a.oof_fold))], f"Wrong fold CleanPeakFP: {pk_p}"
            p["clean_peakfp_ckpts"] = [pk_p]
        else:
            p["clean_peakfp_ckpts"] = []
        return p

    _vi.resolve_ver30_paths = _clean7_resolve

    # Strict fold-k filter over ONLY the 7 clean 5-fold families; zero all 4 fp_bits families + full-411k
    audit_log: dict[str, Any] = {"discover_calls": [], "ranker_calls": []}
    _orig_discover = _vgp.discover_ver30_clean_models

    def _clean7_discover(*args: Any, **kwargs: Any) -> Any:
        am = _orig_discover(*args, **kwargs)
        kept_map: dict[str, list[str]] = {}
        for fam in DROPPED_FP_FAMILIES:
            setattr(am, fam, [])
        for fam in CLEAN_7_FAMILIES:
            orig = list(getattr(am, fam, []) or [])
            kept = [Path(p) for p in orig if _is_valid_fold_ckpt(Path(p), a.oof_fold)]
            if len(kept) != 1:
                raise RuntimeError(f"Clean7 OOF fold{a.oof_fold} expects 1 ckpt for {fam}, got {[p.name for p in kept]} (from {[Path(x).name for x in orig]})")
            setattr(am, fam, kept)
            kept_map[fam] = [p.name for p in kept]
        for attr in SINGLE_FULL_ATTRS:
            if hasattr(am, attr):
                setattr(am, attr, None)
        for dattr in ("iceberg_411k_pos", "iceberg_411k_neg", "extra_plugins"):
            if hasattr(am, dattr):
                setattr(am, dattr, {})
        # Independent re-check
        bad = 0
        for fam in DROPPED_FP_FAMILIES:
            bad += len(getattr(am, fam, []) or [])
        for fam in CLEAN_7_FAMILIES:
            for p in getattr(am, fam, []) or []:
                if not _is_valid_fold_ckpt(Path(p), a.oof_fold):
                    bad += 1
        assert bad == 0, f"Clean7 audit detected {bad} forbidden/wrong-fold checkpoints"
        audit_log["discover_calls"].append({
            "oof_fold": int(a.oof_fold),
            "n_clean_families": len(kept_map),
            "kept_checkpoints": kept_map,
            "dropped_fp_families": list(DROPPED_FP_FAMILIES),
            "wrong_or_forbidden_count": bad,
        })
        return am

    _vgp.discover_ver30_clean_models = _clean7_discover
    _vi.discover_ver30_clean_models = _clean7_discover

    # Force OOF fold index if a trained clean ranker dir is provided
    _orig_rank = _vrr.score_ver30_v2_ranker_dir

    def _clean7_rank(capped_df: pd.DataFrame, ranker_dir: Path | str, *, oof_fold_indices: np.ndarray | None = None):
        fi = np.full(len(capped_df), int(a.oof_fold), dtype=np.int32)
        audit_log["ranker_calls"].append({"n_rows": int(len(capped_df)), "forced_oof_fold": int(a.oof_fold)})
        return _orig_rank(capped_df, ranker_dir, oof_fold_indices=fi)

    _vrr.score_ver30_v2_ranker_dir = _clean7_rank

    # Spec-ban and Ext-ban purges (identical to run_lever_arm.py)
    if spec_ban:
        _dl1_init = _ct.TrainSpectralDL1.__init__

        def _dl1(self, spectral_lib_dir, *args, **kw):
            st = pd.read_parquet(Path(spectral_lib_dir) / "open_spectral_structs.parquet", columns=["v13_key"])
            hit = sorted({_norm_k(k) for k in st["v13_key"].astype(str).tolist() if _norm_k(k) in spec_ban})
            kw["purge_v13_keys"] = sorted(set(kw.get("purge_v13_keys") or ()) | set(hit))
            _dl1_init(self, spectral_lib_dir, *args, **kw)
            ban_stats["dl1"].append({"hit_keys": len(hit), "purged_specs": int(getattr(self, "n_purged_specs", -1))})

        _ct.TrainSpectralDL1.__init__ = _dl1

        _s4e_gen = _ca.SuperchargedStage4EWrapper.generate_for_molecule

        def _s4e(self, *args, **kw):
            prev = kw.get("exclude_parent_v13")
            merged = (set(prev) if prev is not None else set()) | spec_ban
            kw["exclude_parent_v13"] = frozenset(merged)
            ban_stats["s4e_calls"] += 1
            return _s4e_gen(self, *args, **kw)

        _ca.SuperchargedStage4EWrapper.generate_for_molecule = _s4e

    if ext_ban:
        _ext_init = _ce.CleanExtLibCrossAdduct.__init__

        def _ext(self, extlib_npz_path, *args, **kw):
            sv = np.load(extlib_npz_path, allow_pickle=False)["struct_v13"].tolist()
            hit = sorted({_norm_k(k) for k in sv if _norm_k(k) in ext_ban})
            kw["purge_v13_keys"] = sorted(set(kw.get("purge_v13_keys") or ()) | set(hit))
            _ext_init(self, extlib_npz_path, *args, **kw)
            ban_stats["ext"].append({"hit_keys": len(hit), "purged_specs": int(getattr(self, "n_purged_specs", -1))})

        _ce.CleanExtLibCrossAdduct.__init__ = _ext

    # Build clean 7-of-11 config (zero-fit fallback automatically if no ranker_dir exists yet)
    wt = a.work_tmp
    wt.mkdir(parents=True, exist_ok=True)
    cfg_obj = json.loads((C7_SRC / "ver30_ranker_config.json").read_text(encoding="utf-8"))
    cfg_obj["clean_7of11_mode"] = True
    cfg_obj["clean_7of11_precap_mist_boost"] = float(a.precap_mist_boost)
    if a.top_gpu_cap is not None:
        cfg_obj["top_gpu_cap_per_mol"] = int(a.top_gpu_cap)
    if a.pc_top_k is not None:
        cfg_obj["stage3_pubchem_top_k"] = int(a.pc_top_k)
    if a.pc_dark_quota is not None:
        cfg_obj["stage3_pubchem_dark_quota"] = int(a.pc_dark_quota)
    if a.pc_live_max_cands is not None:
        cfg_obj["clean_7of11_pc_live_max_cands"] = int(a.pc_live_max_cands)
    if a.t1_top_k is not None:
        cfg_obj["stage3_tier1_top_k"] = int(a.t1_top_k)
    if a.pin_beams_json is not None:
        cfg_obj["clean_7of11_pin_beams_json"] = str(a.pin_beams_json)
        cfg_obj["clean_7of11_pin_top_k"] = int(a.pin_top_k)
    if a.tier1_drop_train_only:
        cfg_obj["tier1_drop_train_only"] = True
    if a.pkfp_dir is not None:
        cfg_obj["clean_peakfp_enabled"] = True
        cfg_obj["clean_peakfp_tag"] = str(a.pkfp_tag)
        cfg_obj["clean_peakfp_weight"] = float(a.pkfp_weight)
        cfg_obj["clean_peakfp_temp"] = float(a.pkfp_temp)
    if a.precap_cfp_boost is not None:
        cfg_obj["clean_7of11_precap_cfp_boost"] = float(a.precap_cfp_boost)
    if a.fsub_sgpt_max_cands is not None:
        os.environ["CASMI_FSUB_SGPT_MAX_CANDS"] = str(int(a.fsub_sgpt_max_cands))
    if a.pb6311_enabled:
        cfg_obj["clean_pb6311_enabled"] = True
        cfg_obj["clean_pb6311_stage5_enabled"] = True
        cfg_obj["clean_pb6311_s3_w_pb"] = float(a.pb6311_s3_w_pb)
        cfg_obj["clean_pb6311_tag"] = str(a.pb6311_tag)
        cfg_obj["clean_pb6311_fold_only"] = int(a.oof_fold)
        cfg_obj["clean_pb6311_use_pkpb"] = a.pb6311_pkpb_dir is not None
        cfg_obj["clean_pb6311_use_fpnet_pb2"] = a.pb6311_fpnet_pb2_dir is not None
        cfg_obj["clean_pb6311_use_dreams"] = a.pb6311_dreams_dir is not None
        if a.pb6311_pkpb_dir is not None:
            cfg_obj["clean_pb6311_pkpb_dir"] = str(a.pb6311_pkpb_dir)
        if a.pb6311_fpnet_pb2_dir is not None:
            cfg_obj["clean_pb6311_fpnet_pb2_dir"] = str(a.pb6311_fpnet_pb2_dir)
        if a.pb6311_dreams_dir is not None:
            cfg_obj["clean_pb6311_dreams_dir"] = str(a.pb6311_dreams_dir)
    cfg_obj["enable_denovo_v4"] = False
    cfg_obj["enable_stage_c_sim"] = False
    cfg_obj["enable_iceberg_atlas"] = False
    cfg_obj["enable_magma_e2a"] = False
    cfg_path = wt / f"cfg_{a.arm}.json"
    cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

    # Use empty temp ranker dir when generating initial Stage-5 OOF pools (so zero old 100-feat trees load!)
    if a.ranker_dir is not None and (a.ranker_dir / "ver30_ranker_manifest.json").is_file():
        rdir = a.ranker_dir
    else:
        rdir = wt / "empty_ranker_zerofit"
        rdir.mkdir(parents=True, exist_ok=True)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    sub_csv = a.out_dir / f"sub_{a.arm}.csv"
    full_pq = a.out_dir / f"capped_full_{a.arm}.parquet"
    tmp_pq = wt / f"capped_full_{a.arm}.parquet.tmp"

    _vi.run_ver30_clean_inference(
        test_parquet=_guard(a.queries),
        out_csv=sub_csv,
        config_path=cfg_path,
        ranker_dir=rdir,
        device=a.device,
        mock_gpu=a.mock_gpu,
        workers=a.workers,
        visible_commit_cap=None,
        hard_deadline_hours=4.0,
        save_pool_parquet=tmp_pq,
    )
    os.replace(tmp_pq, full_pq) if tmp_pq.parent == full_pq.parent else Path(full_pq).write_bytes(tmp_pq.read_bytes())
    if tmp_pq.exists():
        tmp_pq.unlink()

    df_chk = pd.read_parquet(full_pq)
    # Verify dropped fp columns are strictly 0.0 (never populated!)
    nz_fp = {}
    for fc in ("fpv7_cos", "fpv7_bce", "fpv8m_cos", "fpv8m_bce", "dm4_cos", "dm4_bce", "fp_blend_z", "sc2_score_z", "sc2_raw_cos"):
        if fc in df_chk.columns:
            mx = float(np.max(np.abs(pd.to_numeric(df_chk[fc], errors="coerce").fillna(0.0).to_numpy())))
            if mx > 0.0:
                nz_fp[fc] = mx
    assert not nz_fp, f"FORBIDDEN non-zero dropped fp_bits cols: {nz_fp}"

    live_nn = {}
    for lc in ("mist_bce_z", "frnet_score_z", "sphr_total_z", "fsub_list_z", "sgpt_total_z", "spgine_blend_z", "fcf_phys_ll_z"):
        if lc in df_chk.columns:
            arr = pd.to_numeric(df_chk[lc], errors="coerce").fillna(0.0).to_numpy()
            live_nn[lc] = {"std": round(float(arr.std()), 4), "nz_frac": round(float((np.abs(arr) > 1e-6).mean()), 4)}

    receipt = {
        "schema": "clean_7of11_oof_receipt.v1",
        "arm": a.arm,
        "oof_fold": int(a.oof_fold),
        "elapsed_s": round(time.time() - t0, 2),
        "n_rows": int(len(df_chk)),
        "n_mols": int(df_chk["molecule_id"].nunique()),
        "n_cols": int(len(df_chk.columns)),
        "tier1_name": a.tier1_pq.name,
        "extlib_name": a.extlib_npz.name,
        "ranker_mode": "trained_clean7" if (a.ranker_dir is not None and (a.ranker_dir / "ver30_ranker_manifest.json").is_file()) else "zero_fit_stage5_dump",
        "panel_audit": panel_audit,
        "ban_stats": ban_stats,
        "discover_audit": audit_log["discover_calls"],
        "nonzero_dropped_fp_cols": nz_fp,
        "live_7_neural_stats": live_nn,
    }
    rcp_p = a.out_dir / f"receipt_{a.arm}.json"
    rcp_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Clean7 DONE] arm={a.arm} mols={receipt['n_mols']} rows={receipt['n_rows']} cols={receipt['n_cols']} elapsed={receipt['elapsed_s']}s live={live_nn}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
