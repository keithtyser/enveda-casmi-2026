#!/usr/bin/env python3
"""Pure-MIT Clean-Room `VER30` GPU Model Plug-In Registry (`ver30_gpu_plugins.py`).

100% Pure-MIT Clean-Room, Prize-Eligible ONLY — 100% Bit-Exact API & Feature-Schema Parity
with `score_ver30_gpu_shards_anchorcv.py`!

  - HARD-ASSERTS exclusion of `FPNet-v10` (PlantSim), `FPNet-v9-PeakTF`, `e180_solo`,
    `NIST/MSDC/Wiley/mzCloud`, and ALL `0.509`/`0.512` public-fork assets!
    (Explicit surgical allowance ONLY for the legitimate `fpnet_v7_411k_fold*.pt` weights
    stored inside `sovereign-wheel/models_fpnet_v9/fpnet_v7_411k_fold*.pt`.)
  - T4 `sm_75` / PyTorch 2.11+cu130 MATH-only SDPA safety guard + FP16/BF16 autocast + per-stage deadlines.
  - Exact 13 Proven Winning Pure-MIT 411k Models across 3 Clean Stages:
      * Stage A (Spectrum -> 10,226-bit FP / 4,096-bit MIST / 351-logit FormulaCF):
          1. `FPNet-v7-411k` (5f) -> `fpv7_cos`, `fpv7_bce`, `fpv7_cos_z`, `fpv7_bce_z`
          2. `FPNet-v8-MultiSpec` (cv012+cv234) -> `fpv8m_cos`, `fpv8m_bce`, `fpv8m_cos_z`, `fpv8m_bce_z`
          3. `DreaMS-v4-411k` (5f) -> `dm4_cos`, `dm4_bce`, `dm4_cos_z`, `dm4_bce_z`
          4. `FormulaCF-411k` (5f) -> `fcf_phys_ll`, `fcf_raw_ll`, `fcf_phys_ll_z`, `fcf_raw_ll_z`
          5. `MIST-timsTOF` (5f, top-12 formulas/mol) -> `mist_bce`, `mist_stan`, `mist_bce_z`, `mist_stan_z`
      * Stage B (Pairwise Spectrum x Candidate on blind `top_gpu_cap <= 112` cands/mol):
          6. `SpecCandNet-v2` (cv012+cv234) -> `sc2_score`, `sc2_raw_cos`, `sc2_score_z`, `gpu_speccand_z`
          7. `FRNetClean` (5f) -> `frnet_score`, `frnet_score_z`, `gpu_frnet_z`
          8. `SpecPred-HR-411k` (5f) -> `sphr_wcos`, `sphr_total`, `sphr_ent`, `*_z`, `gpu_specpred_hr_total_z`
          9. `FragSubstruct-CrossEnc-411k` (5f) -> `fsub_list`, `fsub_sym`, `fsub_match`, `*_z`, `gpu_crossenc_list_z`
         10. `SpecGPT-Storyteller-411k` (5f) -> `sgpt_total`, `sgpt_dual`, `sgpt_total_z`, `gpu_specgpt_total_z`
         11. `SpecPred-GINE-411k` (5f) -> `spgine_blend`, `spgine_blend_z`, `gpu_gine_cos_z`
      * Stage C (Heavy Forward Simulators on Top-32/mol via isolated subprocess runners):
         12. `GLACIER-411k` (Orig + v1 + 411k Pos/Neg) -> `gl411_*`, `gl_v1_*`, `gpu_glacier_z`
         13. `ICEBERG-T-411k` (Orig + v1 + v2 Pos/Neg) -> `ice_*`, `gpu_iceberg_z`
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

# HARD COMPLIANCE BLOCKLIST: never allow ANY banned component to load or register!
BANNED_MODEL_TOKENS: tuple[str, ...] = (
    "fpnet_v10",
    "fpnet-v10",
    "plantsim",
    "fpnet_v9",
    "fpnet-v9",
    "peaktf",
    "e180_solo",
    "nist",
    "msdc",
    "wiley",
    "mzcloud",
    "0509",
    "0512",
    "public_fork",
)

APPROVED_411K_FAMILIES: tuple[str, ...] = (
    "fpnet_v7_411k",
    "fpnet_v8_multispec",
    "dreams_v4_411k",
    "mist_timstof",
    "formula_cf_411k",
    "specpred_hr_411k",
    "fragsubstruct_crossenc_411k",
    "specgpt_storyteller_411k",
    "specpred_gine_411k",
    "speccand_v2",
    "frnet_clean",
    "glacier_411k",
    "iceberg_t_411k",
)


def assert_clean_path(path_or_name: str | Path, context: str = "") -> None:
    """Hard-assert that NO banned model/dataset token is present in any path or plugin name.

    Surgical exception: `models_fpnet_v9/fpnet_v7_411k_fold*.pt` inside `casmi26-v2-sovereign-wheel`
    stores strictly `fpnet_v7_411k` checkpoints (zero `fpnet_v9` weights!). Every actual `fpnet_v9`
    or `peaktf` filename is still 100% hard-blocked!
    """
    p = Path(str(path_or_name))
    full_low = str(path_or_name).lower().replace("\\", "/")
    name_low = p.name.lower()
    is_legit_v7_in_legacy_dir = name_low.startswith("fpnet_v7_411k")
    for tok in BANNED_MODEL_TOKENS:
        if tok in name_low:
            raise RuntimeError(
                f"[VER30 COMPLIANCE BLOCK] Banned token '{tok}' in filename ({context}): {path_or_name}!"
            )
        if tok in full_low:
            if is_legit_v7_in_legacy_dir and tok == "fpnet_v9":
                continue
            raise RuntimeError(
                f"[VER30 COMPLIANCE BLOCK] Banned token '{tok}' detected in {context}: {path_or_name}!"
            )


def _is_clean_candidate_file(p: Path) -> bool:
    try:
        assert_clean_path(p, context="glob_filter")
        return True
    except RuntimeError:
        return False


def _zscore_per_mol(mids_arr: np.ndarray, vals: np.ndarray, clip: float = 4.0) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float32)
    a64 = np.asarray(vals, dtype=np.float64)
    for m in np.unique(mids_arr):
        idx = np.where(mids_arr == m)[0]
        sub = a64[idx]
        fin = np.isfinite(sub)
        if fin.sum() >= 2:
            sd = float(np.std(sub[fin]))
            if sd > 1e-8:
                out[idx[fin]] = np.clip((sub[fin] - float(np.mean(sub[fin]))) / sd, -clip, clip).astype(np.float32)
    return out


def _fp_cos_bce(z_vec: np.ndarray, cmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP cosine + normalized BCE logit dot product matching `score_all_models_ne222.fp_cos_bce`."""
    c_f = cmat.astype(np.float32, copy=False)
    cn = np.maximum(np.linalg.norm(c_f, axis=1), 1e-8)
    z_f = np.asarray(z_vec, dtype=np.float32)
    p_v = 1.0 / (1.0 + np.exp(-np.clip(z_f, -18.0, 18.0)))
    cos_a = (c_f @ p_v) / (cn * (float(np.linalg.norm(p_v)) + 1e-8))
    # Log-sigmoid binary cross-entropy likelihood (numerically stable)
    log_p = -np.logaddexp(0.0, -z_f)
    log_1mp = -np.logaddexp(0.0, z_f)
    bce_a = (c_f @ (log_p - log_1mp) + float(log_1mp.sum())) / float(len(z_f))
    return cos_a.astype(np.float64), bce_a.astype(np.float64)


def install_t4_sdpa_guard(device: str = "cuda") -> dict[str, Any]:
    """Install Turing `sm_75` / PyTorch 2.11+cu130 MATH-only SDPA guard (no-op on CPU)."""
    if str(device).lower() == "cpu":
        return {"device": "cpu", "wrapped_sdpa": False, "math_only_sdp": False}
    try:
        from casmi_v2.ver24_oceanboil_addon import install_ver24_sdpa_guard
        return install_ver24_sdpa_guard(device=device, dev_idx=0)
    except Exception:
        try:
            import torch
            if torch.cuda.is_available():
                cc = torch.cuda.get_device_capability(0)
                if cc[0] < 8 and hasattr(torch.backends.cuda, "enable_flash_sdp"):
                    torch.backends.cuda.enable_flash_sdp(False)
                    torch.backends.cuda.enable_mem_efficient_sdp(False)
                    torch.backends.cuda.enable_math_sdp(True)
                return {"device": device, "cc": cc, "math_only_sdp": cc[0] < 8}
        except Exception:
            pass
    return {"device": device, "wrapped_sdpa": False, "math_only_sdp": False}


@dataclass
class Ver30ModelAssetMap:
    """Discovered Pure-MIT 411k checkpoint paths across Kaggle `/kaggle/input` or local scratch."""

    fpnet_v7_411k: list[Path] = field(default_factory=list)
    fpnet_v8_multispec: list[Path] = field(default_factory=list)
    dreams_v4_411k: list[Path] = field(default_factory=list)
    mist_timstof: list[Path] = field(default_factory=list)
    formula_cf_411k: list[Path] = field(default_factory=list)
    specpred_hr_411k: list[Path] = field(default_factory=list)
    fragsubstruct_crossenc_411k: list[Path] = field(default_factory=list)
    specgpt_storyteller_411k: list[Path] = field(default_factory=list)
    specpred_gine_411k: list[Path] = field(default_factory=list)
    speccand_v2: list[Path] = field(default_factory=list)
    frnet_clean: list[Path] = field(default_factory=list)
    # Forward-physics simulator checkpoints & runner repos
    glacier_v1_pos: Path | None = None
    glacier_v1_neg: Path | None = None
    glacier_411k_pos: Path | None = None
    glacier_411k_neg: Path | None = None
    glacier_repo_dir: Path | None = None
    iceberg_v1_pos: Path | None = None
    iceberg_v1_neg: Path | None = None
    iceberg_v2_pos: Path | None = None
    iceberg_v2_neg: Path | None = None
    iceberg_411k_pos: dict[str, Path] = field(default_factory=dict)
    iceberg_411k_neg: dict[str, Path] = field(default_factory=dict)
    iceberg_repo_dir: Path | None = None
    iceberg_atlas_dir: Path | None = None
    denovo_v4_ckpt: Path | None = None
    frigid_src_dir: Path | None = None
    ice_py_site: Path | None = None
    extra_plugins: dict[str, list[Path]] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "fpnet_v7_411k": len(self.fpnet_v7_411k),
            "fpnet_v8_multispec": len(self.fpnet_v8_multispec),
            "dreams_v4_411k": len(self.dreams_v4_411k),
            "mist_timstof": len(self.mist_timstof),
            "formula_cf_411k": len(self.formula_cf_411k),
            "specpred_hr_411k": len(self.specpred_hr_411k),
            "fragsubstruct_crossenc_411k": len(self.fragsubstruct_crossenc_411k),
            "specgpt_storyteller_411k": len(self.specgpt_storyteller_411k),
            "specpred_gine_411k": len(self.specpred_gine_411k),
            "speccand_v2": len(self.speccand_v2),
            "frnet_clean": len(self.frnet_clean),
            "glacier_411k": int(self.glacier_411k_pos is not None) + int(self.glacier_411k_neg is not None),
            "glacier_v1": int(self.glacier_v1_pos is not None) + int(self.glacier_v1_neg is not None),
            "iceberg_t_v1v2": int(self.iceberg_v1_pos is not None) + int(self.iceberg_v2_pos is not None),
            "iceberg_t_411k": int(bool(self.iceberg_411k_pos)) + int(bool(self.iceberg_411k_neg)),
            "iceberg_atlas": self.iceberg_atlas_dir is not None,
            "denovo_v4": self.denovo_v4_ckpt is not None,
            "glacier_repo": self.glacier_repo_dir is not None,
            "iceberg_repo": self.iceberg_repo_dir is not None,
            "frigid_src": self.frigid_src_dir is not None,
            "extra_plugins": {k: len(v) for k, v in self.extra_plugins.items()},
        }


def _glob_clean(roots: Sequence[Path], patterns: Sequence[str], *, max_files: int = 10) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        if not r.exists():
            continue
        for pat in patterns:
            for p in sorted(r.glob(pat)):
                if not p.is_file():
                    continue
                if not _is_clean_candidate_file(p):
                    continue
                key = p.name.lower()
                if key not in seen:
                    seen.add(key)
                    found.append(p)
                    if len(found) >= max_files:
                        return found
    return found


def discover_ver30_clean_models(
    search_roots: Sequence[Path],
    *,
    glacier_repo_dir: Path | None = None,
    iceberg_repo_dir: Path | None = None,
    frigid_src_dir: Path | None = None,
    ice_py_site: Path | None = None,
) -> Ver30ModelAssetMap:
    """Discover ALL 13 Pure-MIT 411k Clean-Room model families while strictly excluding banned models."""
    roots = [Path(r) for r in search_roots if Path(r).exists()]
    am = Ver30ModelAssetMap(
        glacier_repo_dir=glacier_repo_dir,
        iceberg_repo_dir=iceberg_repo_dir,
        frigid_src_dir=frigid_src_dir,
        ice_py_site=ice_py_site,
    )

    # 1. FPNet-v7-411k (strictly `fpnet_v7_411k_fold*.pt`, including sovereign-wheel's `models_fpnet_v9/` dir!)
    am.fpnet_v7_411k = _glob_clean(roots, [
        "fpnet_v7_411k/models_fpnet_v9/fpnet_v7_411k_fold*.pt",
        "models_fpnet_v9/fpnet_v7_411k_fold*.pt",
        "**/fpnet_v7_411k_fold*.pt",
    ], max_files=5)
    # 2. FPNet-v8-MultiSpec (finetuned Pillar-A cv012 + cv234)
    am.fpnet_v8_multispec = _glob_clean(roots, [
        "models_pillar_a_v8m/fpnet_v8_multispec_finetune_*.pt",
        "pillar_a_v8_multispec/fpnet_v8_multispec_finetune_*.pt",
        "**/fpnet_v8_multispec_finetune_*.pt",
    ], max_files=4)
    # 3. DreaMS-v4-411k (5f across dreams-v4-411k, -part2, -f4 or local dreams_v4/)
    am.dreams_v4_411k = _glob_clean(roots, [
        "dreams_fp_v2_fold*.pt",
        "dreams_v4/dreams_fp_v2_fold*.pt",
        "**/dreams_fp_v2_fold*.pt",
    ], max_files=5)
    # 4. MIST-timsTOF (5f)
    am.mist_timstof = _glob_clean(roots, [
        "models/mist_timstof/mist_timstof_fold*.ckpt",
        "mist_timstof/mist_timstof_fold*.ckpt",
        "**/mist_timstof_fold*.ckpt",
    ], max_files=5)
    # 5. FormulaCF-411k (5f)
    am.formula_cf_411k = _glob_clean(roots, [
        "formula_cf_411k/formula_cf_411k_fold*.pt",
        "**/formula_cf_411k_fold*.pt",
    ], max_files=5)
    # 6. SpecPred-HR-411k (5f)
    am.specpred_hr_411k = _glob_clean(roots, [
        "specpred_hr_411k/specpred_hr_411k_fold*.pt",
        "**/specpred_hr_411k_fold*.pt",
    ], max_files=5)
    # 7. FragSubstruct-CrossEnc-411k (5f)
    am.fragsubstruct_crossenc_411k = _glob_clean(roots, [
        "fragsubstruct_crossenc_411k/fragsubstruct_crossenc_411k_fold*.pt",
        "**/fragsubstruct_crossenc_411k_fold*.pt",
    ], max_files=5)
    # 8. SpecGPT-Storyteller-411k (5f)
    am.specgpt_storyteller_411k = _glob_clean(roots, [
        "specgpt_storyteller_411k/specgpt_storyteller_411k_fold*.pt",
        "**/specgpt_storyteller_411k_fold*.pt",
    ], max_files=5)
    # 9. SpecPred-GINE-411k (5f, strictly non-last fold checkpoints!)
    am.specpred_gine_411k = _glob_clean(roots, [
        "specpred_gine_411k_v1/specpred_gine_411k_fold[0-4]_fp16.pt",
        "vast_nov25/specpred_gine_411k_v1/specpred_gine_411k_fold[0-4]_fp16.pt",
        "**/specpred_gine_411k_fold[0-4]_fp16.pt",
    ], max_files=5)
    # 10. SpecCandNet-v2 (finetuned cv012 + cv234)
    am.speccand_v2 = _glob_clean(roots, [
        "models_speccand_v2/speccand_v2_finetune_*.pt",
        "speccand_v2_virtual_np/speccand_v2_finetune_*.pt",
        "**/speccand_v2_finetune_*.pt",
    ], max_files=4)
    # 11. FRNetClean (5f)
    am.frnet_clean = _glob_clean(roots, [
        "models_rerank/frnet_clean/frnet_clean_fold*.pt",
        "frnet_clean/frnet_clean_fold*.pt",
        "**/frnet_clean_fold*.pt",
    ], max_files=5)

    # 12. GLACIER v1 + GLACIER-411k Pos/Neg
    gv1p = _glob_clean(roots, ["models/glacier_t/glacier_t_full.pt", "**/glacier_t_full.pt"], max_files=1)
    gv1n = _glob_clean(roots, ["models/glacier_t/glacier_t_neg_full.pt", "**/glacier_t_neg_full.pt"], max_files=1)
    glp = _glob_clean(roots, ["glacier_full_411k/glacier_full_411k_pos.pt", "**/glacier_full_411k_pos.pt"], max_files=1)
    gln = _glob_clean(roots, ["glacier_full_411k/glacier_full_411k_neg.pt", "**/glacier_full_411k_neg.pt"], max_files=1)
    am.glacier_v1_pos = gv1p[0] if gv1p else None
    am.glacier_v1_neg = gv1n[0] if gv1n else None
    am.glacier_411k_pos = glp[0] if glp else None
    am.glacier_411k_neg = gln[0] if gln else None

    # 13. ICEBERG-T v1/v2 + ICEBERG-411k Pos/Neg + dict512 Atlas
    iv1p = _glob_clean(roots, ["models/icet/inten_icet_full.pt", "**/inten_icet_full.pt"], max_files=1)
    iv1n = _glob_clean(roots, ["models/icet/inten_icet_neg_full.pt", "**/inten_icet_neg_full.pt"], max_files=1)
    iv2p = _glob_clean(roots, ["models_icet_v2/inten_icet_v2_pos.pt", "**/inten_icet_v2_pos.pt"], max_files=1)
    iv2n = _glob_clean(roots, ["models_icet_v2/inten_icet_v2_neg.pt", "**/inten_icet_v2_neg.pt"], max_files=1)
    am.iceberg_v1_pos = iv1p[0] if iv1p else None
    am.iceberg_v1_neg = iv1n[0] if iv1n else None
    am.iceberg_v2_pos = iv2p[0] if iv2p else None
    am.iceberg_v2_neg = iv2n[0] if iv2n else None

    ice_gp = _glob_clean(roots, ["iceberg_full_411k/gen_iceberg_411k_pos.pt", "**/gen_iceberg_411k_pos.pt"], max_files=1)
    ice_ip = _glob_clean(roots, ["iceberg_full_411k/inten_iceberg_411k_pos.pt", "**/inten_iceberg_411k_pos.pt"], max_files=1)
    if ice_gp and ice_ip:
        am.iceberg_411k_pos = {"gen": ice_gp[0], "inten": ice_ip[0]}
    ice_gn = _glob_clean(roots, ["iceberg_full_411k/gen_iceberg_411k_neg.pt", "**/gen_iceberg_411k_neg.pt"], max_files=1)
    ice_in = _glob_clean(roots, ["iceberg_full_411k/inten_iceberg_411k_neg.pt", "**/inten_iceberg_411k_neg.pt"], max_files=1)
    if ice_gn and ice_in:
        am.iceberg_411k_neg = {"gen": ice_gn[0], "inten": ice_in[0]}

    for r in roots:
        for cand_d in (r / "iceberg_atlas_dict512_v30", r):
            if (
                (cand_d / "atlas_meta.json").is_file()
                or ((cand_d / "meta.json").is_file() and ((cand_d / "meta" / "ik13_u64.npy").is_file() or (cand_d / "pos_s00").exists()))
                or list(cand_d.glob("*.dict512*"))
            ):
                am.iceberg_atlas_dir = cand_d
                break
        if am.iceberg_atlas_dir is not None:
            break

    dn4 = _glob_clean(
        roots,
        ["denovo_prefixlm_v4_411k/denovo_prefixlm_v4_411k_best_int8.pt", "**/denovo_prefixlm_v4_411k_best*.pt"],
        max_files=1,
    )
    am.denovo_v4_ckpt = dn4[0] if dn4 else None

    # Final hard compliance sweep across EVERY discovered checkpoint!
    for field_name in APPROVED_411K_FAMILIES:
        val = getattr(am, field_name, None)
        if isinstance(val, list):
            for p in val:
                assert_clean_path(p, context=field_name)
    for opt_p in (am.glacier_v1_pos, am.glacier_v1_neg, am.glacier_411k_pos, am.glacier_411k_neg,
                  am.iceberg_v1_pos, am.iceberg_v1_neg, am.iceberg_v2_pos, am.iceberg_v2_neg):
        if opt_p is not None:
            assert_clean_path(opt_p, "sim_ckpt")
    for k, p in list(am.iceberg_411k_pos.items()) + list(am.iceberg_411k_neg.items()):
        assert_clean_path(p, f"iceberg_411k_{k}")

    return am


def _score_fpnet_v8_multispec_batch(
    ckpts: list[Path], mol_specs: list[list[dict[str, Any]]], device: str
) -> np.ndarray:
    """Bit-exact `FPNet-v8-MultiSpec` forward matching `score_ver30_gpu_shards_anchorcv.py`."""
    import torch
    from casmi_v2.colab_fpnet_v7_multispec import (
        FPNetV7MultiSpec,
        MAX_PK_TOTAL,
        MAX_SLOTS,
        SINGLE_SPEC_PEAKS,
        select_topk_peaks_v7,
    )
    from casmi_v2.kaggle_infer_v4 import _clamp_emb_tensor, load_checkpoint_auto

    n_mols = len(mol_specs)
    v7_pk_mz = np.zeros((n_mols, MAX_PK_TOTAL), np.float32)
    v7_pk_nl = np.zeros((n_mols, MAX_PK_TOTAL), np.float32)
    v7_pk_it = np.zeros((n_mols, MAX_PK_TOTAL), np.float32)
    v7_pk_rf = np.zeros((n_mols, MAX_PK_TOTAL), np.float32)
    v7_pk_sl = np.zeros((n_mols, MAX_PK_TOTAL), np.int64)
    v7_pk_mk = np.zeros((n_mols, MAX_PK_TOTAL), np.bool_)
    v7_sp_pr = np.zeros((n_mols, MAX_SLOTS), np.float32)
    v7_sp_nm = np.zeros((n_mols, MAX_SLOTS), np.float32)
    v7_sp_ad = np.zeros((n_mols, MAX_SLOTS), np.int64)
    v7_sp_md = np.zeros((n_mols, MAX_SLOTS), np.int64)
    v7_sp_ce = np.zeros((n_mols, MAX_SLOTS, 4), np.float32)
    v7_sp_np = np.zeros((n_mols, MAX_SLOTS), np.float32)
    v7_sp_mk = np.zeros((n_mols, MAX_SLOTS), np.bool_)

    for mi in range(n_mols):
        sps = sorted(mol_specs[mi], key=lambda x: -len(x["mz"]))
        chosen_idx: list[int] = []
        seen_ads: set[int] = set()
        for idx_s, sp in enumerate(sps):
            aid = int(sp.get("adduct_id", sp.get("ad_id", 0)))
            if aid not in seen_ads:
                seen_ads.add(aid)
                chosen_idx.append(idx_s)
                if len(chosen_idx) >= MAX_SLOTS:
                    break
        if len(chosen_idx) < MAX_SLOTS:
            chosen_set = set(chosen_idx)
            for idx_s in range(len(sps)):
                if idx_s not in chosen_set:
                    chosen_idx.append(idx_s)
                    if len(chosen_idx) >= MAX_SLOTS:
                        break
        chosen_sp = [sps[idx_s] for idx_s in chosen_idx]
        n_s = len(chosen_sp)
        if n_s == 0:
            v7_sp_mk[mi, 0] = True
            continue
        per_sp = SINGLE_SPEC_PEAKS if n_s == 1 else (MAX_PK_TOTAL // n_s)
        p_cur = 0
        for si_v7, sp in enumerate(chosen_sp):
            pmz = float(sp["prec"])
            v7_sp_pr[mi, si_v7] = pmz
            v7_sp_nm[mi, si_v7] = float(sp["nmass"])
            v7_sp_ad[mi, si_v7] = int(np.clip(int(sp.get("adduct_id", sp.get("ad_id", 0))), 0, 23))
            v7_sp_md[mi, si_v7] = 1 if int(sp["mode"]) > 0 else 0
            cm = float(sp.get("ce_mean", -1.0))
            clo = float(sp.get("ce_min", sp.get("ce_lo", -1.0)))
            chi = float(sp.get("ce_max", sp.get("ce_hi", -1.0)))
            v7_sp_ce[mi, si_v7] = [
                1.0 if cm >= 0 else 0.0,
                cm / 100.0 if cm >= 0 else 0.0,
                clo / 100.0 if clo >= 0 else 0.0,
                (chi - clo) / 100.0 if chi >= 0 else 0.0,
            ]
            v7_sp_np[mi, si_v7] = float(len(sp["mz"]))
            v7_sp_mk[mi, si_v7] = True
            sm_a, sw, srf, cnt = select_topk_peaks_v7(sp["mz"].astype(np.float32), sp["it"].astype(np.float32), pmz, per_sp)
            for k_i in range(cnt):
                if p_cur >= MAX_PK_TOTAL:
                    break
                v7_pk_mz[mi, p_cur] = sm_a[k_i]
                v7_pk_nl[mi, p_cur] = max(pmz - sm_a[k_i], 0.0)
                v7_pk_it[mi, p_cur] = sw[k_i]
                v7_pk_rf[mi, p_cur] = srf[k_i]
                v7_pk_sl[mi, p_cur] = min(si_v7, MAX_SLOTS - 1)
                v7_pk_mk[mi, p_cur] = True
                p_cur += 1

    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    mol_z = np.zeros((n_mols, 10226), dtype=np.float32)
    for vp in ckpts:
        assert_clean_path(vp, "fpnet_v8_multispec")
        ck = load_checkpoint_auto(vp, map_location="cpu", weights_only=False)
        mdl = FPNetV7MultiSpec(
            n_bits=int(ck["n_bits"]), d_model=int(ck["d_model"]), n_layers=int(ck["n_layers"]),
            n_heads=int(ck["n_heads"]), ff_hidden=int(ck.get("ff_hidden", 1408)), dropout=0.0,
        ).to(device).eval()
        sd0 = mdl.state_dict()
        mdl.load_state_dict({k: (sd0[k].cpu() if k.endswith(".inv") else (v.float() if v.is_floating_point() else v)) for k, v in ck["model"].items()})
        with torch.inference_mode():
            for s in range(0, n_mols, 64):
                e = min(n_mols, s + 64)
                t_pmz = torch.from_numpy(v7_pk_mz[s:e]).to(device); t_pnl = torch.from_numpy(v7_pk_nl[s:e]).to(device)
                t_pit = torch.from_numpy(v7_pk_it[s:e]).to(device); t_prf = torch.from_numpy(v7_pk_rf[s:e]).to(device)
                t_psl = _clamp_emb_tensor(torch.from_numpy(v7_pk_sl[s:e]).to(device), mdl.slot_emb)
                t_pmk = torch.from_numpy(v7_pk_mk[s:e]).to(device)
                t_spr = torch.from_numpy(v7_sp_pr[s:e]).to(device); t_snm = torch.from_numpy(v7_sp_nm[s:e]).to(device)
                t_sad = _clamp_emb_tensor(torch.from_numpy(v7_sp_ad[s:e]).to(device), mdl.adduct_emb)
                t_smd = _clamp_emb_tensor(torch.from_numpy(v7_sp_md[s:e]).to(device), mdl.mode_emb)
                t_sce = torch.from_numpy(v7_sp_ce[s:e]).to(device); t_snp = torch.from_numpy(v7_sp_np[s:e]).to(device)
                t_smk = torch.from_numpy(v7_sp_mk[s:e]).to(device)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                    z1, _ = mdl(t_pmz, t_pnl, t_pit, t_prf, t_psl, t_pmk, t_spr, t_snm, t_sad, t_smd, t_sce, t_snp, t_smk)
                    z2, _ = mdl(t_pmz, t_pnl, t_pit, t_prf, t_psl, t_pmk, t_spr, t_snm, t_sad, t_smd, torch.zeros_like(t_sce), t_snp, t_smk)
                    zf = 0.6 * z1 + 0.4 * z2
                mol_z[s:e] += zf.float().cpu().numpy() / float(len(ckpts))
        del mdl, ck
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return mol_z


class Ver30GPUPluginRunner:
    """Modular, deadline-guarded Stage A / B / C neural scorer matching `score_ver30_gpu_shards_anchorcv.py` 100%."""

    def __init__(
        self,
        assets: Ver30ModelAssetMap,
        *,
        device: str = "cuda",
        mock_gpu: bool = False,
        hard_deadline_ts: float | None = None,
    ):
        self.assets = assets
        self.mock_gpu = bool(mock_gpu)
        self.device = "cpu" if self.mock_gpu else str(device)
        self.hard_deadline_ts = hard_deadline_ts
        self.extra_stage_b_hooks: list[tuple[str, Callable[..., dict[str, np.ndarray]]]] = []
        self.telemetry: dict[str, Any] = {
            "mock_gpu": self.mock_gpu,
            "device": self.device,
            "discovered_models": assets.summary(),
            "stage_timings_sec": {},
            "active_models": [],
            "skipped_models": [],
        }
        if not self.mock_gpu and self.device.startswith("cuda"):
            self.telemetry["sdpa_guard"] = install_t4_sdpa_guard(self.device)

    def register_extra_stage_b_plugin(
        self, name: str, fn: Callable[..., dict[str, np.ndarray]]
    ) -> None:
        """Plug in newly trained Clean-Room models (e.g. `MIST-2026`, `Fiora-411k`) cleanly."""
        assert_clean_path(name, context="extra_stage_b_plugin")
        self.extra_stage_b_hooks.append((name, fn))

    def _remaining_sec(self) -> float:
        if self.hard_deadline_ts is None:
            return 1e9
        return max(0.0, self.hard_deadline_ts - time.time())

    # -------------------------------------------------------------------------
    # STAGE A: Molecule-Level Spectrum Encoders (FPNet-v7, FPNet-v8m, DreaMS-v4, FormulaCF)
    # -------------------------------------------------------------------------
    def run_stage_a_encoders(
        self,
        mids: Sequence[str],
        model_specs: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Run Stage-A Pure-MIT spectrum encoders (`FPNet-v7-411k`, `FPNet-v8-MultiSpec`, `DreaMS-v4`, `FormulaCF`)."""
        t0 = time.perf_counter()
        n_mols = len(mids)
        ms_list = [model_specs[m] for m in mids]
        out: dict[str, dict[str, np.ndarray]] = {
            "fp7_logits": {},
            "fp8_logits": {},
            "dreams_logits": {},
            "formula_cf_lp": {},
        }

        if self.mock_gpu:
            # Fast CPU smoke-test: run real FormulaCF fold0 if N<=32 and ckpt exists, else neutral zeros
            if n_mols <= 32 and self.assets.formula_cf_411k:
                try:
                    from casmi_v2.formula_cf import load_formula_cf_model, predict_formula_cf_log_probs

                    assert_clean_path(self.assets.formula_cf_411k[0], "formula_cf_411k_cpu")
                    mods_cf = [load_formula_cf_model(self.assets.formula_cf_411k[0], device="cpu")]
                    lp_out = predict_formula_cf_log_probs(mods_cf, ms_list, device="cpu", batch_size=16, unk_ce_alpha=0.35)
                    lp_b = np.asarray(lp_out[0] if isinstance(lp_out, tuple) else lp_out, dtype=np.float32)
                    for i, m in enumerate(mids):
                        out["formula_cf_lp"][m] = lp_b[i]
                    self.telemetry["active_models"].append("FormulaCF-411k(cpu_1f)")
                    del mods_cf
                except Exception as exc:
                    self.telemetry["cpu_encoder_note"] = f"fallback_zero_mock ({exc.__class__.__name__}: {exc})"

            for m in mids:
                out["fp7_logits"].setdefault(m, np.zeros(10226, dtype=np.float32))
                out["formula_cf_lp"].setdefault(m, np.zeros(351, dtype=np.float32))
            self.telemetry["stage_timings_sec"]["stage_a"] = round(time.perf_counter() - t0, 2)
            return out

        # Production GPU path (2xT4 / RX-9070-XT): EXACT loaders matching `score_ver30_gpu_shards_anchorcv.py`!
        import torch

        try:
            # 1a. FPNet-v7-411k (5f, strictly fpnet_v7_411k_fold*.pt!)
            if self.assets.fpnet_v7_411k:
                from casmi_v2.fpnet_v9_infer import load_fpnet_v9_models, predict_fpnet_v9_batch

                for p in self.assets.fpnet_v7_411k:
                    assert_clean_path(p, "fpnet_v7_411k")
                mods_v7 = load_fpnet_v9_models(self.assets.fpnet_v7_411k, device=self.device)
                _, z_v7, _ = predict_fpnet_v9_batch(
                    mods_v7, ms_list, device=self.device, w_norm=0.60, w_unk=0.40, batch_size=64, use_amp=True
                )
                for i, m in enumerate(mids):
                    out["fp7_logits"][m] = np.asarray(z_v7[i], dtype=np.float32)
                del mods_v7; gc.collect(); torch.cuda.empty_cache()
                self.telemetry["active_models"].append(f"FPNet-v7-411k({len(self.assets.fpnet_v7_411k)}f)")

            # 1b. FPNet-v8-MultiSpec (finetuned cv012 + cv234)
            if self.assets.fpnet_v8_multispec:
                z_v8m = _score_fpnet_v8_multispec_batch(self.assets.fpnet_v8_multispec, ms_list, device=self.device)
                for i, m in enumerate(mids):
                    out["fp8_logits"][m] = np.asarray(z_v8m[i], dtype=np.float32)
                self.telemetry["active_models"].append(f"FPNet-v8-MultiSpec({len(self.assets.fpnet_v8_multispec)}ck)")

            # 1c. DreaMS-v4-411k (5f)
            if self.assets.dreams_v4_411k:
                from casmi_v2.ver23_physics_network_addon import score_stage4b_dreams_v4_411k

                z_dm4, _, _ = score_stage4b_dreams_v4_411k(
                    ms_list, self.assets.dreams_v4_411k, device=self.device, batch_size=64, unk_ce_alpha=0.40
                )
                for i, m in enumerate(mids):
                    out["dreams_logits"][m] = np.asarray(z_dm4[i], dtype=np.float32)
                gc.collect(); torch.cuda.empty_cache()
                self.telemetry["active_models"].append(f"DreaMS-v4-411k({len(self.assets.dreams_v4_411k)}f)")

            # 1d. FormulaCF-411k (5f)
            if self.assets.formula_cf_411k:
                from casmi_v2.formula_cf import load_formula_cf_model, predict_formula_cf_log_probs

                f_mods = [load_formula_cf_model(p, device=self.device) for p in self.assets.formula_cf_411k]
                lp_out = predict_formula_cf_log_probs(
                    f_mods, ms_list, device=self.device, batch_size=64, unk_ce_alpha=0.35
                )
                lp_arr = np.asarray(lp_out[0] if isinstance(lp_out, tuple) else lp_out, dtype=np.float32)
                for i, m in enumerate(mids):
                    out["formula_cf_lp"][m] = lp_arr[i]
                del f_mods; gc.collect(); torch.cuda.empty_cache()
                self.telemetry["active_models"].append(f"FormulaCF-411k({len(self.assets.formula_cf_411k)}f)")
        except Exception as exc:
            self.telemetry["stage_a_error"] = f"{exc.__class__.__name__}: {exc}"
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for m in mids:
            out["fp7_logits"].setdefault(m, np.zeros(10226, dtype=np.float32))
            out["formula_cf_lp"].setdefault(m, np.zeros(351, dtype=np.float32))
        self.telemetry["stage_timings_sec"]["stage_a"] = round(time.perf_counter() - t0, 2)
        return out

    # -------------------------------------------------------------------------
    # STAGE A2 (MIST-timsTOF) + STAGE B: Pairwise 411k Rerankers on `top_gpu_cap <= 112/mol`
    # -------------------------------------------------------------------------
    def predict_mist_formula_fps(
        self,
        model_specs: Mapping[str, list[dict[str, Any]]],
        forms_by_mid: Mapping[str, Sequence[str]],
    ) -> dict[tuple[str, str], np.ndarray]:
        """Batch-predict clean MIST-timsTOF (Morgan-4096) prob vectors for `(mid, formula)` pairs."""
        if self.mock_gpu or not self.assets.mist_timstof or not forms_by_mid or self._remaining_sec() <= 1200:
            return {}
        import shutil
        import tempfile
        import torch
        if self.assets.frigid_src_dir and str(self.assets.frigid_src_dir) not in sys.path:
            sys.path.insert(0, str(self.assets.frigid_src_dir))
        from mist.models.checkpoint import load_mist_checkpoint
        from mist.data.data import Spectra
        from mist.data.featurizers import PeakFormula
        from mist.utils import chem_utils, spectra_utils

        _ADDUCT_TO_MIST = {
            "[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+",
            "[M-H2O+H]+": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+",
            "[M+NH4]+": "[M+H3N+H]+", "[M+H3N+H]+": "[M+H3N+H]+",
            "[M+H-2H2O]+": "[M-H4O2+H]+", "[M-2H2O+H]+": "[M-H4O2+H]+",
            "[M]+": "[M]+",
        }
        mt_items, mt_meta = [], []
        for m, fms in forms_by_mid.items():
            srows = model_specs.get(m, ())
            if not srows or not any(int(sp.get("mode", 1)) > 0 for sp in srows):
                continue
            for fm in dict.fromkeys(f for f in fms if f):
                mt_items.append((len(mt_meta), srows, fm))
                mt_meta.append((m, fm))
        if not mt_items:
            return {}

        from casmi_v2.int8_storage import patch_torch_load_int8_auto
        with patch_torch_load_int8_auto():
            encs = [load_mist_checkpoint(p, device=self.device) for p in self.assets.mist_timstof]
        fp_out: dict[int, np.ndarray] = {}
        mist_dl = time.time() + min(self._remaining_sec() * 0.20, 1200.0)
        subform_dir = Path(tempfile.mkdtemp(prefix="ver30_mist_s3_"))
        try:
            specs_all, owners_all = [], []
            sp_counter = 0
            for key_id, spec_rows, formula in mt_items:
                if time.time() > mist_dl:
                    break
                try:
                    dense = chem_utils.formula_to_dense(formula)
                    if float(np.prod(dense[dense > 0] + 1)) > 2e6 or float(dense.max()) >= 250.0:
                        continue
                except Exception:
                    continue
                for r in spec_rows:
                    adduct = str(r.get("adduct", "[M+H]+"))
                    ion = _ADDUCT_TO_MIST.get(adduct, chem_utils.ion_remap.get(adduct, adduct))
                    mv = r.get("mode", None)
                    is_pos = (int(mv) > 0) if mv is not None else str(r.get("ionization_mode", "")).lower().startswith("pos")
                    if (not is_pos) or (ion not in chem_utils.ION_LST):
                        continue
                    mz = np.asarray(r.get("mz", r.get("ms2_mzs")), dtype=np.float64).ravel()
                    it = np.asarray(r.get("it", r.get("ms2_normalized_intensities")), dtype=np.float64).ravel()
                    n_p = min(len(mz), len(it))
                    mz, it = mz[:n_p], it[:n_p]
                    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0.0)
                    if ok.sum() < 1:
                        continue
                    sid = f"sp_{sp_counter}"; sp_counter += 1
                    raw_peaks = np.column_stack((mz[ok], it[ok] / max(float(it[ok].max()), 1e-9)))
                    try:
                        pmass = float(r.get("prec", r.get("precursor_mz", float(mz[ok].max()) + 1.0)))
                        proc_spec = spectra_utils.process_spec_file({"parentmass": pmass}, [(sid, raw_peaks)])
                        out_d = spectra_utils.get_output_dict(sid, proc_spec, formula, "ppm", 20.0, ion)
                    except Exception:
                        try:
                            rp_cap = raw_peaks[np.argsort(-raw_peaks[:, 1])[:60]] if len(raw_peaks) > 60 else raw_peaks
                            out_d = spectra_utils.get_output_dict(sid, rp_cap, formula, "ppm", 20.0, ion)
                        except Exception:
                            continue
                    if out_d["output_tbl"] is not None and len(out_d["output_tbl"]["formula"]) == 0:
                        out_d = {"cand_form": formula, "cand_ion": ion, "output_tbl": None}
                    (subform_dir / f"{sid}.json").write_text(json.dumps(out_d))
                    specs_all.append(Spectra(spectra_name=sid, spectra_file="", spectra_formula=formula, instrument="QTOF"))
                    owners_all.append(int(key_id))
            if specs_all:
                featurizer = PeakFormula(
                    subform_folder=str(subform_dir), cls_type="ms1",
                    inten_transform="float", magma_modulo=2048, max_peaks=10,
                )
                feats_all, owners = [], []
                for sp_obj, own_k in zip(specs_all, owners_all):
                    try:
                        feats_all.append(featurizer.featurize(sp_obj))
                        owners.append(own_k)
                    except Exception:
                        continue
                if feats_all:
                    is_cuda = str(self.device).startswith("cuda")
                    has_bf16 = is_cuda and (getattr(torch.version, "hip", None) is not None or torch.cuda.get_device_capability(0)[0] >= 8)
                    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
                    acc_sum: dict[int, np.ndarray] = {}
                    acc_cnt: dict[int, int] = {}
                    with torch.inference_mode():
                        for s_i in range(0, len(feats_all), 128):
                            e_i = min(len(feats_all), s_i + 128)
                            batch = PeakFormula.collate_fn(feats_all[s_i:e_i])
                            batch = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in batch.items()}
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=is_cuda):
                                probs = np.zeros((e_i - s_i, 4096), dtype=np.float64)
                                for emod in encs:
                                    pm_i, _ = emod(batch)
                                    probs += pm_i.float().detach().cpu().numpy().astype(np.float64) / float(len(encs))
                            for loc_j, owner_k in enumerate(owners[s_i:e_i]):
                                if owner_k not in acc_sum:
                                    acc_sum[owner_k] = probs[loc_j].copy()
                                    acc_cnt[owner_k] = 1
                                else:
                                    acc_sum[owner_k] += probs[loc_j]
                                    acc_cnt[owner_k] += 1
                    for k, v in acc_sum.items():
                        fp_out[k] = (v / float(acc_cnt[k])).astype(np.float32)
        finally:
            shutil.rmtree(subform_dir, ignore_errors=True)
        del encs; gc.collect(); torch.cuda.empty_cache()
        return {mt_meta[k]: v for k, v in fp_out.items()}

    def score_mist_timstof_pool(
        self,
        pool_df: pd.DataFrame,
        model_specs: Mapping[str, list[dict[str, Any]]],
        fm_by_smi: Mapping[str, str],
        *,
        order_col: str | None = None,
        top_formulas: int = 12,
        precomputed_by_mf: Mapping[tuple[str, str], np.ndarray] | None = None,
    ) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
        """Score `MIST-timsTOF` (5f, Morgan-4096) on a candidate pool, optionally ordered by `order_col`.

        Designed to run ahead of `top_gpu_cap <= 112` in clean 7-of-11 mode and be reused in Stage-B
        without double GPU inference.
        """
        if self.mock_gpu or len(pool_df) == 0 or not self.assets.mist_timstof or self._remaining_sec() <= 1200:
            return {}, {}
        import torch
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        mids_arr = pool_df["molecule_id"].astype(str).to_numpy()
        smis_arr = pool_df["smiles"].astype(str).to_numpy()
        ord_vals = (
            pd.to_numeric(pool_df[order_col], errors="coerce").fillna(-1e9).to_numpy(dtype=np.float64)
            if (order_col is not None and order_col in pool_df.columns) else None
        )
        mids_u = list(dict.fromkeys(mids_arr.tolist()))
        rows_by_mid: dict[str, list[int]] = {m: [] for m in mids_u}
        for ri, m in enumerate(mids_arr):
            rows_by_mid[m].append(ri)
        cands_by_mid: dict[str, list[str]] = {}
        for m in mids_u:
            idxs = rows_by_mid[m]
            if ord_vals is not None and len(idxs) > 1:
                idxs = sorted(idxs, key=lambda i: (-float(ord_vals[i]), i))
            cands_by_mid[m] = [smis_arr[i] for i in idxs]

        if self.assets.frigid_src_dir and str(self.assets.frigid_src_dir) not in sys.path:
            sys.path.insert(0, str(self.assets.frigid_src_dir))
        import shutil
        import tempfile
        from mist.models.checkpoint import load_mist_checkpoint
        from mist.data.data import Spectra
        from mist.data.featurizers import PeakFormula
        from mist.utils import chem_utils, spectra_utils

        _ADDUCT_TO_MIST = {
            "[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+",
            "[M-H2O+H]+": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+",
            "[M+NH4]+": "[M+H3N+H]+", "[M+H3N+H]+": "[M+H3N+H]+",
            "[M+H-2H2O]+": "[M-H4O2+H]+", "[M-2H2O+H]+": "[M-H4O2+H]+",
            "[M]+": "[M]+",
        }
        m4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
        m4_cache: dict[str, np.ndarray | None] = {}
        for s in set(smis_arr.tolist()):
            mol = Chem.MolFromSmiles(s)
            m4_cache[s] = m4_gen.GetFingerprintAsNumPy(mol).astype(np.float32) if mol is not None else None

        from casmi_v2.int8_storage import patch_torch_load_int8_auto
        with patch_torch_load_int8_auto():
            encs = [load_mist_checkpoint(p, device=self.device) for p in self.assets.mist_timstof]
        mt_items, mt_meta = [], []
        for m in mids_u:
            if not any(int(sp["mode"]) > 0 for sp in model_specs[m]):
                continue
            fms_u, seen_f = [], set()
            for s in cands_by_mid[m]:
                fm = fm_by_smi.get(s, "")
                if fm and fm not in seen_f:
                    seen_f.add(fm); fms_u.append(fm)
                    if len(fms_u) >= int(top_formulas):
                        break
            for fm in fms_u:
                if precomputed_by_mf and (m, fm) in precomputed_by_mf:
                    continue
                mt_items.append((len(mt_meta), model_specs[m], fm))
                mt_meta.append((m, fm))

        fp_out: dict[int, np.ndarray] = {}
        mist_dl = time.time() + min(self._remaining_sec() * 0.25, 1800.0)
        subform_dir = Path(tempfile.mkdtemp(prefix="ver30_mist_pre_"))
        try:
            specs_all, owners_all = [], []
            sp_counter = 0
            for key_id, spec_rows, formula in mt_items:
                if time.time() > mist_dl:
                    break
                if not formula or not spec_rows:
                    continue
                try:
                    dense = chem_utils.formula_to_dense(formula)
                    if float(np.prod(dense[dense > 0] + 1)) > 2e6 or float(dense.max()) >= 250.0:
                        continue
                except Exception:
                    continue
                for r in spec_rows:
                    adduct = str(r.get("adduct", "[M+H]+"))
                    ion = _ADDUCT_TO_MIST.get(adduct, chem_utils.ion_remap.get(adduct, adduct))
                    mode_val = r.get("mode", None)
                    is_pos = (int(mode_val) > 0) if mode_val is not None else (str(r.get("ionization_mode", "")).lower().startswith("pos"))
                    if (not is_pos) or (ion not in chem_utils.ION_LST):
                        continue
                    mz = np.asarray(r.get("mz", r.get("ms2_mzs")), dtype=np.float64).ravel()
                    it = np.asarray(r.get("it", r.get("ms2_normalized_intensities")), dtype=np.float64).ravel()
                    n_p = min(len(mz), len(it))
                    mz, it = mz[:n_p], it[:n_p]
                    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0.0)
                    if ok.sum() < 1:
                        continue
                    sid = f"sp_{sp_counter}"; sp_counter += 1
                    raw_peaks = np.column_stack((mz[ok], it[ok] / max(float(it[ok].max()), 1e-9)))
                    try:
                        pmass = float(r.get("prec", r.get("precursor_mz", float(mz[ok].max()) + 1.0)))
                        proc_spec = spectra_utils.process_spec_file({"parentmass": pmass}, [(sid, raw_peaks)])
                        out_d = spectra_utils.get_output_dict(sid, proc_spec, formula, "ppm", 20.0, ion)
                    except Exception:
                        try:
                            rp_cap = raw_peaks[np.argsort(-raw_peaks[:, 1])[:60]] if len(raw_peaks) > 60 else raw_peaks
                            out_d = spectra_utils.get_output_dict(sid, rp_cap, formula, "ppm", 20.0, ion)
                        except Exception:
                            continue
                    if out_d["output_tbl"] is not None and len(out_d["output_tbl"]["formula"]) == 0:
                        out_d = {"cand_form": formula, "cand_ion": ion, "output_tbl": None}
                    (subform_dir / f"{sid}.json").write_text(json.dumps(out_d))
                    specs_all.append(Spectra(spectra_name=sid, spectra_file="", spectra_formula=formula, instrument="QTOF"))
                    owners_all.append(int(key_id))
            if specs_all:
                featurizer = PeakFormula(
                    subform_folder=str(subform_dir), cls_type="ms1",
                    inten_transform="float", magma_modulo=2048, max_peaks=10,
                )
                feats_all, owners = [], []
                for sp_obj, own_k in zip(specs_all, owners_all):
                    try:
                        feats_all.append(featurizer.featurize(sp_obj))
                        owners.append(own_k)
                    except Exception:
                        continue
                if feats_all:
                    is_cuda = str(self.device).startswith("cuda")
                    has_bf16 = is_cuda and (getattr(torch.version, "hip", None) is not None or torch.cuda.get_device_capability(0)[0] >= 8)
                    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
                    acc_sum: dict[int, np.ndarray] = {}
                    acc_cnt: dict[int, int] = {}
                    with torch.inference_mode():
                        for s_i in range(0, len(feats_all), 128):
                            e_i = min(len(feats_all), s_i + 128)
                            batch = PeakFormula.collate_fn(feats_all[s_i:e_i])
                            batch = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in batch.items()}
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=is_cuda):
                                probs = np.zeros((e_i - s_i, 4096), dtype=np.float64)
                                for emod in encs:
                                    pm_i, _ = emod(batch)
                                    probs += pm_i.float().detach().cpu().numpy().astype(np.float64) / float(len(encs))
                            for loc_j, owner_k in enumerate(owners[s_i:e_i]):
                                if owner_k not in acc_sum:
                                    acc_sum[owner_k] = probs[loc_j].copy()
                                    acc_cnt[owner_k] = 1
                                else:
                                    acc_sum[owner_k] += probs[loc_j]
                                    acc_cnt[owner_k] += 1
                    for k, v in acc_sum.items():
                        fp_out[k] = (v / float(acc_cnt[k])).astype(np.float32)
        finally:
            shutil.rmtree(subform_dir, ignore_errors=True)
        del encs; gc.collect(); torch.cuda.empty_cache()

        by_mf = dict(precomputed_by_mf) if precomputed_by_mf else {}
        by_mf.update({mt_meta[k]: v for k, v in fp_out.items()})
        mb_d: dict[tuple[str, str], float] = {}
        ms_d: dict[tuple[str, str], float] = {}
        for m in mids_u:
            for s in cands_by_mid[m]:
                pv, ym = by_mf.get((m, fm_by_smi.get(s, ""))), m4_cache.get(s)
                if pv is None or ym is None:
                    continue
                pc = np.clip(pv, 1e-5, 1.0 - 1e-5)
                mb_d[(m, s)] = float((ym * np.log(pc) + (1.0 - ym) * np.log(1.0 - pc)).mean())
                inter = float((ym * pv).sum())
                ms_d[(m, s)] = inter / max(float(ym.sum() + pv.sum() - inter), 1e-6)
        return mb_d, ms_d

    def run_stage_b_pair_rerankers(
        self,
        pool_df: pd.DataFrame,
        model_specs: Mapping[str, list[dict[str, Any]]],
        fp10k_cache: Mapping[str, np.ndarray],
        fm_by_smi: Mapping[str, str],
        em_by_smi: Mapping[str, float],
        nm_by_mid: Mapping[str, float],
        *,
        precomputed_mist: tuple[Mapping[tuple[str, str], float], Mapping[tuple[str, str], float]] | None = None,
    ) -> dict[str, np.ndarray]:
        """Score capped candidates (`<= 112/mol`) across `MIST-timsTOF` + all 6 Stage-B 411k families."""
        t0 = time.perf_counter()
        n_rows = len(pool_df)
        out_raw: dict[str, np.ndarray] = {
            k: np.full(n_rows, np.nan, dtype=np.float32)
            for k in (
                "mist_bce", "mist_stan",
                "sc2_score", "sc2_raw_cos", "frnet_score",
                "sphr_wcos", "sphr_total", "sphr_ent",
                "fsub_list", "fsub_sym", "fsub_match",
                "sgpt_total", "sgpt_dual", "spgine_blend",
            )
        }
        mids_arr = pool_df["molecule_id"].astype(str).to_numpy()
        smis_arr = pool_df["smiles"].astype(str).to_numpy()

        if self.mock_gpu or n_rows == 0:
            self.telemetry["skipped_models"].append("Stage-B+MIST(mock_gpu=True)")
            cols = {k: np.zeros(n_rows, dtype=np.float32) for k in out_raw}
            for zc in ("mist_bce", "mist_stan", "sc2_score", "frnet_score", "sphr_wcos", "sphr_total",
                       "fsub_list", "fsub_sym", "sgpt_total", "spgine_blend"):
                cols[f"{zc}_z"] = np.zeros(n_rows, dtype=np.float32)
            cols["gpu_specpred_hr_total_z"] = cols["sphr_total_z"]
            cols["gpu_crossenc_list_z"] = cols["fsub_list_z"]
            cols["gpu_specgpt_total_z"] = cols["sgpt_total_z"]
            cols["gpu_gine_cos_z"] = cols["spgine_blend_z"]
            cols["gpu_speccand_z"] = cols["sc2_score_z"]
            cols["gpu_frnet_z"] = cols["frnet_score_z"]
            self.telemetry["stage_timings_sec"]["stage_b"] = round(time.perf_counter() - t0, 2)
            return cols

        import torch
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        mids_u = list(dict.fromkeys(mids_arr.tolist()))
        ms_list = [model_specs[m] for m in mids_u]
        cands_by_mid: dict[str, list[str]] = {m: [] for m in mids_u}
        pair_to_idx: dict[tuple[str, str], list[int]] = {}
        for idx_r, (m, s) in enumerate(zip(mids_arr, smis_arr)):
            cands_by_mid[m].append(s)
            pair_to_idx.setdefault((m, s), []).append(idx_r)
        mc_cap = [cands_by_mid[m] for m in mids_u]

        def _scatter(col_name: str, val_map: Mapping[tuple[str, str], float]) -> None:
            arr = out_raw[col_name]
            for k_pair, v in val_map.items():
                if np.isfinite(v):
                    for ri in pair_to_idx.get(k_pair, ()):
                        arr[ri] = float(v)

        # 1e. MIST-timsTOF (reuse pre-cap clean-7of11 scores if supplied, else run top-12 distinct formulas)
        if precomputed_mist is not None:
            mb_pre, ms_pre = precomputed_mist
            _scatter("mist_bce", mb_pre)
            _scatter("mist_stan", ms_pre)
            self.telemetry["active_models"].append(f"MIST-timsTOF({len(self.assets.mist_timstof)}f,precap)")
        elif self.assets.mist_timstof and self._remaining_sec() > 1200:
            try:
                if self.assets.frigid_src_dir and str(self.assets.frigid_src_dir) not in sys.path:
                    sys.path.insert(0, str(self.assets.frigid_src_dir))
                import shutil
                import tempfile
                from mist.models.checkpoint import load_mist_checkpoint
                from mist.data.data import Spectra
                from mist.data.featurizers import PeakFormula
                from mist.utils import chem_utils, spectra_utils

                _ADDUCT_TO_MIST = {
                    "[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+",
                    "[M-H2O+H]+": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+",
                    "[M+NH4]+": "[M+H3N+H]+", "[M+H3N+H]+": "[M+H3N+H]+",
                    "[M+H-2H2O]+": "[M-H4O2+H]+", "[M-2H2O+H]+": "[M-H4O2+H]+",
                    "[M]+": "[M]+",
                }

                m4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
                m4_cache: dict[str, np.ndarray | None] = {}
                for s in set(smis_arr.tolist()):
                    mol = Chem.MolFromSmiles(s)
                    m4_cache[s] = m4_gen.GetFingerprintAsNumPy(mol).astype(np.float32) if mol is not None else None

                from casmi_v2.int8_storage import patch_torch_load_int8_auto
                with patch_torch_load_int8_auto():
                    encs = [load_mist_checkpoint(p, device=self.device) for p in self.assets.mist_timstof]
                mt_items, mt_meta = [], []
                for m in mids_u:
                    if not any(int(sp["mode"]) > 0 for sp in model_specs[m]):
                        continue
                    fms_u, seen_f = [], set()
                    for s in cands_by_mid[m]:
                        fm = fm_by_smi.get(s, "")
                        if fm and fm not in seen_f:
                            seen_f.add(fm); fms_u.append(fm)
                            if len(fms_u) >= 12:
                                break
                    for fm in fms_u:
                        mt_items.append((len(mt_meta), model_specs[m], fm))
                        mt_meta.append((m, fm))

                fp_out: dict[int, np.ndarray] = {}
                mist_dl = time.time() + min(self._remaining_sec() * 0.25, 1800.0)
                subform_dir = Path(tempfile.mkdtemp(prefix="ver30_mist_"))
                try:
                    specs_all, owners_all = [], []
                    sp_counter = 0
                    for key_id, spec_rows, formula in mt_items:
                        if time.time() > mist_dl:
                            break
                        if not formula or not spec_rows:
                            continue
                        try:
                            dense = chem_utils.formula_to_dense(formula)
                            if float(np.prod(dense[dense > 0] + 1)) > 2e6 or float(dense.max()) >= 250.0:
                                continue
                        except Exception:
                            continue
                        for r in spec_rows:
                            adduct = str(r.get("adduct", "[M+H]+"))
                            ion = _ADDUCT_TO_MIST.get(adduct, chem_utils.ion_remap.get(adduct, adduct))
                            mode_val = r.get("mode", None)
                            is_pos = (int(mode_val) > 0) if mode_val is not None else (str(r.get("ionization_mode", "")).lower().startswith("pos"))
                            if (not is_pos) or (ion not in chem_utils.ION_LST):
                                continue
                            mz = np.asarray(r.get("mz", r.get("ms2_mzs")), dtype=np.float64).ravel()
                            it = np.asarray(r.get("it", r.get("ms2_normalized_intensities")), dtype=np.float64).ravel()
                            n_p = min(len(mz), len(it))
                            mz, it = mz[:n_p], it[:n_p]
                            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0.0)
                            if ok.sum() < 1:
                                continue
                            sid = f"sp_{sp_counter}"; sp_counter += 1
                            raw_peaks = np.column_stack((mz[ok], it[ok] / max(float(it[ok].max()), 1e-9)))
                            try:
                                pmass = float(r.get("prec", r.get("precursor_mz", float(mz[ok].max()) + 1.0)))
                                proc_spec = spectra_utils.process_spec_file({"parentmass": pmass}, [(sid, raw_peaks)])
                                out_d = spectra_utils.get_output_dict(sid, proc_spec, formula, "ppm", 20.0, ion)
                            except Exception:
                                try:
                                    rp_cap = raw_peaks[np.argsort(-raw_peaks[:, 1])[:60]] if len(raw_peaks) > 60 else raw_peaks
                                    out_d = spectra_utils.get_output_dict(sid, rp_cap, formula, "ppm", 20.0, ion)
                                except Exception:
                                    continue
                            if out_d["output_tbl"] is not None and len(out_d["output_tbl"]["formula"]) == 0:
                                out_d = {"cand_form": formula, "cand_ion": ion, "output_tbl": None}
                            (subform_dir / f"{sid}.json").write_text(json.dumps(out_d))
                            specs_all.append(Spectra(spectra_name=sid, spectra_file="", spectra_formula=formula, instrument="QTOF"))
                            owners_all.append(int(key_id))

                    if specs_all:
                        featurizer = PeakFormula(
                            subform_folder=str(subform_dir), cls_type="ms1",
                            inten_transform="float", magma_modulo=2048, max_peaks=10,
                        )
                        feats_all, owners = [], []
                        for sp_obj, own_k in zip(specs_all, owners_all):
                            try:
                                feats_all.append(featurizer.featurize(sp_obj))
                                owners.append(own_k)
                            except Exception:
                                continue
                        if feats_all:
                            is_cuda = str(self.device).startswith("cuda")
                            has_bf16 = is_cuda and (getattr(torch.version, "hip", None) is not None or torch.cuda.get_device_capability(0)[0] >= 8)
                            amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
                            acc_sum: dict[int, np.ndarray] = {}
                            acc_cnt: dict[int, int] = {}
                            with torch.inference_mode():
                                for s_i in range(0, len(feats_all), 128):
                                    e_i = min(len(feats_all), s_i + 128)
                                    batch = PeakFormula.collate_fn(feats_all[s_i:e_i])
                                    batch = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in batch.items()}
                                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=is_cuda):
                                        probs = np.zeros((e_i - s_i, 4096), dtype=np.float64)
                                        for emod in encs:
                                            pm_i, _ = emod(batch)
                                            probs += pm_i.float().detach().cpu().numpy().astype(np.float64) / float(len(encs))
                                    for loc_j, owner_k in enumerate(owners[s_i:e_i]):
                                        if owner_k not in acc_sum:
                                            acc_sum[owner_k] = probs[loc_j].copy()
                                            acc_cnt[owner_k] = 1
                                        else:
                                            acc_sum[owner_k] += probs[loc_j]
                                            acc_cnt[owner_k] += 1
                            for k, v in acc_sum.items():
                                fp_out[k] = (v / float(acc_cnt[k])).astype(np.float32)
                finally:
                    shutil.rmtree(subform_dir, ignore_errors=True)

                del encs; gc.collect(); torch.cuda.empty_cache()
                by_mf = {mt_meta[k]: v for k, v in fp_out.items()}
                mb_d, ms_d = {}, {}
                for m in mids_u:
                    for s in cands_by_mid[m]:
                        pv, ym = by_mf.get((m, fm_by_smi.get(s, ""))), m4_cache.get(s)
                        if pv is None or ym is None:
                            continue
                        pc = np.clip(pv, 1e-5, 1.0 - 1e-5)
                        mb_d[(m, s)] = float((ym * np.log(pc) + (1.0 - ym) * np.log(1.0 - pc)).mean())
                        inter = float((ym * pv).sum())
                        ms_d[(m, s)] = inter / max(float(ym.sum() + pv.sum() - inter), 1e-6)
                _scatter("mist_bce", mb_d)
                _scatter("mist_stan", ms_d)
                self.telemetry["active_models"].append(f"MIST-timsTOF({len(self.assets.mist_timstof)}f)")
            except Exception as exc:
                self.telemetry["mist_error"] = f"{exc.__class__.__name__}: {exc}"
                print(f"  [STAGE-B ERROR] MIST-timsTOF: {exc!r}", flush=True)

        # 2a. SpecCandNet-v2 (strictly `(U, 1279) np.uint8` big-endian packed bits for `unpack_bits_gpu_v2`!)
        if self.assets.speccand_v2 and self._remaining_sec() > 1200:
            try:
                from casmi_v2.spec_cand_v2 import (
                    elem10_from_formula_str,
                    load_spec_cand_v2_model,
                    score_spec_cand_v2_batch,
                    warmup_spec_cand_v2_numba,
                )

                warmup_spec_cand_v2_numba()
                u_smis_b, u_fp_b, u_el_b, u_ms_b = [], [], [], []
                smi_to_u: dict[str, int] = {}
                mol_uids: list[list[int]] = []
                for m in mids_u:
                    uids = []
                    for s in cands_by_mid[m]:
                        if s not in smi_to_u:
                            smi_to_u[s] = len(u_smis_b)
                            u_smis_b.append(s)
                            raw_fp = fp10k_cache.get(s)
                            if raw_fp is None:
                                u_fp_b.append(np.zeros(1279, dtype=np.uint8))
                            elif raw_fp.dtype == np.uint8 and raw_fp.shape == (1279,):
                                u_fp_b.append(raw_fp)
                            else:
                                # Pack 10,226 unpacked bits -> (1279,) uint8 big-endian matching shifts=[7..0]!
                                u_fp_b.append(np.packbits((np.asarray(raw_fp) > 0.5).astype(np.uint8), bitorder="big"))
                            u_el_b.append(elem10_from_formula_str(fm_by_smi.get(s, "")))
                            u_ms_b.append(em_by_smi.get(s, nm_by_mid.get(m, 300.0)))
                        uids.append(smi_to_u[s])
                    mol_uids.append(uids)
                u_fp_packed = np.ascontiguousarray(np.stack(u_fp_b, axis=0), dtype=np.uint8)
                assert u_fp_packed.dtype == np.uint8 and u_fp_packed.shape[1] == 1279, (
                    f"SpecCandNet-v2 requires (U, 1279) uint8 packed bits, got {u_fp_packed.shape} {u_fp_packed.dtype}"
                )
                sc2_mdls = [load_spec_cand_v2_model(p, device=self.device) for p in self.assets.speccand_v2]
                sc2_out, sc2_raw = score_spec_cand_v2_batch(
                    sc2_mdls, ms_list, mol_uids,
                    u_fp_packed, np.stack(u_el_b, axis=0), np.asarray(u_ms_b, dtype=np.float32),
                    device=self.device, return_raw_cos=True,
                )
                del sc2_mdls; gc.collect(); torch.cuda.empty_cache()
                s_d, r_d = {}, {}
                for mi, m in enumerate(mids_u):
                    for ui, vs, vr in zip(mol_uids[mi], sc2_out[mi], sc2_raw[mi]):
                        s = u_smis_b[ui]
                        s_d[(m, s)] = float(vs); r_d[(m, s)] = float(vr)
                _scatter("sc2_score", s_d); _scatter("sc2_raw_cos", r_d)
                self.telemetry["active_models"].append(f"SpecCandNet-v2({len(self.assets.speccand_v2)}ck)")
            except Exception as exc:
                self.telemetry["speccand_v2_error"] = f"{exc.__class__.__name__}: {exc}"

        # 2b. FRNetClean
        if self.assets.frnet_clean and self._remaining_sec() > 1200:
            try:
                from casmi_v2.frnet_clean import load_frnet_clean_model, score_frnet_clean_batch, warmup_frnet_clean_numba

                warmup_frnet_clean_numba()
                fr_mdls = [load_frnet_clean_model(p, device=self.device) for p in self.assets.frnet_clean]
                fr_out = score_frnet_clean_batch(fr_mdls, ms_list, mc_cap, device=self.device, pair_chunk=1024)
                del fr_mdls; gc.collect(); torch.cuda.empty_cache()
                f_d = {}
                for mi, m in enumerate(mids_u):
                    for s, v in zip(mc_cap[mi], fr_out[mi]):
                        f_d[(m, s)] = float(v)
                _scatter("frnet_score", f_d)
                self.telemetry["active_models"].append(f"FRNetClean({len(self.assets.frnet_clean)}f)")
            except Exception as exc:
                self.telemetry["frnet_clean_error"] = f"{exc.__class__.__name__}: {exc}"

        # 2c-2e. SpecPred-HR, FragSubstruct-CrossEnc, SpecGPT-Storyteller
        try:
            from casmi_v2.ver24_oceanboil_addon import (
                score_fragsubstruct_crossenc_411k,
                score_specgpt_storyteller_411k,
                score_specpred_hr_411k,
            )

            _mc_ov = int(os.environ.get("CASMI_FSUB_SGPT_MAX_CANDS", "0") or "0")
            _mc_lim = _mc_ov if _mc_ov > 0 else max(208, max((len(x) for x in mc_cap), default=208))
            for tag, ckpts, fn, kw, key_map in [
                ("SpecPred-HR-411k", self.assets.specpred_hr_411k, score_specpred_hr_411k, {"workers": 4},
                 {"wcos": "sphr_wcos", "total": "sphr_total", "ent": "sphr_ent"}),
                ("FragSubstruct-CrossEnc-411k", self.assets.fragsubstruct_crossenc_411k, score_fragsubstruct_crossenc_411k,
                 {"max_cands": _mc_lim},
                 {"list_score": "fsub_list", "sym_phys": "fsub_sym", "frag_match": "fsub_match"}),
                ("SpecGPT-Storyteller-411k", self.assets.specgpt_storyteller_411k, score_specgpt_storyteller_411k,
                 {"max_cands": _mc_lim},
                 {"gpt_ll_total": "sgpt_total", "gpt_ll_dual": "sgpt_dual"}),
            ]:
                if not ckpts or self._remaining_sec() < 1200:
                    continue
                res, _ = fn(ms_list, mc_cap, ckpts, device=self.device, **kw)
                gc.collect(); torch.cuda.empty_cache()
                for sub_k, out_col in key_map.items():
                    lst_d = res.get(sub_k) or []
                    vd = {}
                    for mi, m in enumerate(mids_u):
                        if mi < len(lst_d) and isinstance(lst_d[mi], dict):
                            for s, v in lst_d[mi].items():
                                vd[(m, str(s))] = float(v)
                    _scatter(out_col, vd)
                self.telemetry["active_models"].append(f"{tag}({len(ckpts)}f)")
        except Exception as exc:
            self.telemetry["stage_b_oceanboil_error"] = f"{exc.__class__.__name__}: {exc}"

        # 2f. SpecPred-GINE-411k
        if self.assets.specpred_gine_411k and self._remaining_sec() > 1000:
            try:
                from casmi_v2.specpred_gine_infer import load_specpred_gine_models, score_specpred_gine_batch

                mods_spg = load_specpred_gine_models(self.assets.specpred_gine_411k, device=self.device)
                bl_spg, _, _ = score_specpred_gine_batch(mods_spg, ms_list, mc_cap, device=self.device)
                del mods_spg; gc.collect(); torch.cuda.empty_cache()
                gd = {}
                for mi, m in enumerate(mids_u):
                    for s, v in bl_spg[mi].items():
                        gd[(m, str(s))] = float(v)
                _scatter("spgine_blend", gd)
                self.telemetry["active_models"].append(f"SpecPred-GINE-411k({len(self.assets.specpred_gine_411k)}f)")
            except Exception as exc:
                self.telemetry["specpred_gine_error"] = f"{exc.__class__.__name__}: {exc}"

        # Extra plug-ins (e.g. MIST-2026 / Fiora-411k)
        for pname, pfn in self.extra_stage_b_hooks:
            if self._remaining_sec() > 900:
                extra_d = pfn(pool_df, model_specs, device=self.device)
                for ek, ev in extra_d.items():
                    out_raw[ek] = np.asarray(ev, dtype=np.float32)
                self.telemetry["active_models"].append(pname)

        # Emit both raw + per-mol z-scored columns + exact aliases matching `ver30_gpu_pair_shard.parquet`!
        # Compute z-scores BEFORE 0.0-filling NaNs (so POS-only MIST / missing entries stay clean in z-norm),
        # then replace non-finite raw values with 0.0 (bit-exact match with LightGBM `feature_infos` training fill!).
        cols: dict[str, np.ndarray] = {}
        for zc in ("mist_bce", "mist_stan", "sc2_score", "frnet_score", "sphr_wcos", "sphr_total",
                   "fsub_list", "fsub_sym", "sgpt_total", "spgine_blend"):
            cols[f"{zc}_z"] = _zscore_per_mol(mids_arr, out_raw[zc])
        for rk, rv in out_raw.items():
            cols[rk] = np.where(np.isfinite(rv), rv, 0.0).astype(np.float32)
        cols["gpu_specpred_hr_total_z"] = cols["sphr_total_z"]
        cols["gpu_crossenc_list_z"] = cols["fsub_list_z"]
        cols["gpu_specgpt_total_z"] = cols["sgpt_total_z"]
        cols["gpu_gine_cos_z"] = cols["spgine_blend_z"]
        cols["gpu_speccand_z"] = cols["sc2_score_z"]
        cols["gpu_frnet_z"] = cols["frnet_score_z"]

        self.telemetry["stage_timings_sec"]["stage_b"] = round(time.perf_counter() - t0, 2)
        return cols

    # -------------------------------------------------------------------------
    # STAGE B+: Optional O(1) ~4s `ICEBERG Dict512 Atlas` Lookup (ZERO GPU time!)
    # -------------------------------------------------------------------------
    def run_iceberg_dict512_atlas(
        self,
        pool_df: pd.DataFrame,
        model_specs: Mapping[str, list[dict[str, Any]]],
        fm_by_smi: Mapping[str, str],
    ) -> dict[str, np.ndarray]:
        """Fast O(1) CPU lookup against `AtlasDict512Index` matching `score_ver30_iceberg_atlas_shard.py` bit-exact."""
        t0 = time.perf_counter()
        n_rows = len(pool_df)
        raw_keys = ("atlas_pos", "atlas_neg", "atlas_comb", "atlas_wcos", "atlas_ent")
        out_raw = {k: np.full(n_rows, np.nan, dtype=np.float32) for k in raw_keys}
        has_hit = np.zeros(n_rows, dtype=np.float32)
        mids_arr = pool_df["molecule_id"].astype(str).to_numpy()

        if n_rows == 0 or self.assets.iceberg_atlas_dir is None:
            self.telemetry["skipped_models"].append("ICEBERG-Dict512-Atlas(unmounted)")
            cols = {k: np.zeros(n_rows, dtype=np.float32) for k in raw_keys}
            cols["atlas_has_hit"] = has_hit
            for zc in raw_keys:
                cols[f"{zc}_z"] = np.zeros(n_rows, dtype=np.float32)
            self.telemetry["stage_timings_sec"]["stage_b_atlas"] = round(time.perf_counter() - t0, 2)
            return cols

        def _atlas_wcos_blend(wcos_a, ent_a, ment_a, nm_mcos_a, nm_ent_a, fallback_a):
            n_a = len(fallback_a)
            num = np.zeros(n_a, dtype=np.float64)
            den = np.zeros(n_a, dtype=np.float64)
            m_can = np.isfinite(wcos_a) & np.isfinite(ent_a)
            if m_can.any():
                ent_mix = np.where(np.isfinite(ment_a), 0.65 * ent_a + 0.35 * ment_a, ent_a)
                num[m_can] += 0.55 * wcos_a[m_can] + 0.45 * ent_mix[m_can]
                den[m_can] += 1.0
            m_nm = np.isfinite(nm_mcos_a)
            if m_nm.any():
                s_nm = np.where(np.isfinite(nm_ent_a), 0.55 * nm_mcos_a + 0.45 * nm_ent_a, nm_mcos_a)
                w_nm = np.where(m_can, 0.35, 1.0)
                num[m_nm] += w_nm[m_nm] * s_nm[m_nm]
                den[m_nm] += w_nm[m_nm]
            out_a = np.full(n_a, np.nan, dtype=np.float32)
            ok_d = den > 0.0
            if ok_d.any():
                out_a[ok_d] = (num[ok_d] / den[ok_d]).astype(np.float32)
                return out_a
            return fallback_a

        try:
            from casmi_v2.atlas_dict512 import AtlasDict512Index

            atlas_idx = AtlasDict512Index(self.assets.iceberg_atlas_dir)
            pos_df = pool_df.reset_index(drop=True)
            try:
                for mid, grp in pos_df.groupby("molecule_id", sort=False):
                    sps = model_specs.get(str(mid), [])
                    if not sps:
                        continue
                    ii = grp.index.to_numpy(dtype=np.int64)
                    c_smis = grp["smiles"].astype(str).tolist()
                    if "v13_key" in grp.columns:
                        c_keys = grp["v13_key"].astype(str).str.strip().str.upper().str.slice(0, 14).tolist()
                    else:
                        from rdkit import Chem
                        c_keys = []
                        for sm in c_smis:
                            mol_k = Chem.MolFromSmiles(sm)
                            c_keys.append(Chem.MolToInchiKey(mol_k)[:14].upper() if mol_k is not None else "")
                    c_fms = [str(fm_by_smi.get(s, "")) for s in c_smis]
                    q_specs_at = []
                    for sp in sps:
                        cm = float(sp.get("ce_mean", -1.0))
                        clo = float(sp.get("ce_min", cm))
                        chi = float(sp.get("ce_max", cm))
                        ce_ev = cm if (cm >= 0.0 and abs(chi - clo) < 1e-3) else None
                        q_specs_at.append({
                            "ionization_mode": "positive" if int(sp["mode"]) > 0 else "negative",
                            "adduct": str(sp.get("adduct", "[M+H]+" if int(sp["mode"]) > 0 else "[M-H]-")),
                            "precursor_mz": float(sp["prec"]),
                            "ms2_mzs": sp["mz"],
                            "ms2_normalized_intensities": sp["it"],
                            "collision_energy_ev": ce_ev,
                        })
                    res = atlas_idx.score_atlas_candidates(
                        q_specs_at, c_keys,
                        candidate_smiles=c_smis,
                        candidate_formulas=c_fms,
                        exact_raw_ik14_only=True,
                        mask_prec_da=0.0,
                        apply_enveda_pos_electron_fix=False,
                    )
                    p_sc = _atlas_wcos_blend(
                        res["pos_mh_wcos"], res["pos_mh_ent"], res["pos_mh_merged_ent"],
                        res["pos_nonmh_modcos"], res["pos_nonmh_ent"], res["pos_any_score"],
                    )
                    n_sc = _atlas_wcos_blend(
                        res["neg_mnh_wcos"], res["neg_mnh_ent"], res["neg_mnh_merged_ent"],
                        res["neg_nonmnh_modcos"], res["neg_nonmnh_ent"], res["neg_any_score"],
                    )
                    c_sc = np.full(len(c_smis), np.nan, dtype=np.float32)
                    ok_p, ok_n = np.isfinite(p_sc), np.isfinite(n_sc)
                    both = ok_p & ok_n
                    c_sc[ok_p & ~ok_n] = p_sc[ok_p & ~ok_n]
                    c_sc[ok_n & ~ok_p] = n_sc[ok_n & ~ok_p]
                    c_sc[both] = (0.55 * p_sc[both] + 0.45 * n_sc[both]).astype(np.float32)
                    out_raw["atlas_pos"][ii] = p_sc
                    out_raw["atlas_neg"][ii] = n_sc
                    out_raw["atlas_comb"][ii] = c_sc
                    out_raw["atlas_wcos"][ii] = np.where(np.isfinite(res["pos_mh_wcos"]), res["pos_mh_wcos"], res["neg_mnh_wcos"]).astype(np.float32)
                    out_raw["atlas_ent"][ii] = np.where(np.isfinite(res["pos_mh_ent"]), res["pos_mh_ent"], res["neg_mnh_ent"]).astype(np.float32)
                    has_hit[ii] = np.isfinite(c_sc).astype(np.float32)
            finally:
                if hasattr(atlas_idx, "close"):
                    atlas_idx.close()
            self.telemetry["active_models"].append("ICEBERG-Dict512-Atlas(O1)")
        except Exception as exc:
            self.telemetry["iceberg_atlas_error"] = f"{exc.__class__.__name__}: {exc}"
            print(f"  [STAGE-B+ ERROR] ICEBERG-Dict512-Atlas: {exc!r}", flush=True)

        cols: dict[str, np.ndarray] = {}
        for zc in raw_keys:
            cols[f"{zc}_z"] = _zscore_per_mol(mids_arr, out_raw[zc])
            cols[zc] = np.where(np.isfinite(out_raw[zc]), out_raw[zc], 0.0).astype(np.float32)
        cols["atlas_has_hit"] = has_hit
        self.telemetry["stage_timings_sec"]["stage_b_atlas"] = round(time.perf_counter() - t0, 2)
        return cols

    # -------------------------------------------------------------------------
    # STAGE C: Heavy Forward Simulators on Top-K/mol (`GLACIER-411k` + optional `ICEBERG-T-411k`)
    # -------------------------------------------------------------------------
    def run_stage_c_heavy_physics_top32(
        self,
        pool_df: pd.DataFrame,
        pre_rank_scores: np.ndarray,
        model_specs: Mapping[str, list[dict[str, Any]]],
        nm_by_mid: Mapping[str, float],
        *,
        top_k: int = 32,
        run_glacier: bool = True,
        run_iceberg: bool = True,
        casmi_pkg_root: Path | None = None,
    ) -> dict[str, np.ndarray]:
        """Score post-Stage-B Top-32 candidates/mol with `GLACIER-411k` + `ICEBERG-T-411k` subprocess runners."""
        t0 = time.perf_counter()
        n_rows = len(pool_df)
        sim_keys = (
            "gl411_orig", "gl_v1_pos", "gl_v1_neg", "gl411_pos", "gl411_neg", "gl411_comb",
            "ice_orig", "ice_pos", "ice_neg", "ice_v2_pos", "ice_v2_neg", "ice_comb",
        )
        out_raw = {k: np.full(n_rows, np.nan, dtype=np.float32) for k in sim_keys}
        mids_arr = pool_df["molecule_id"].astype(str).to_numpy()
        smis_arr = pool_df["smiles"].astype(str).to_numpy()

        if self.mock_gpu or n_rows == 0 or self._remaining_sec() < 900:
            self.telemetry["skipped_models"].append(
                f"Stage-C(mock_gpu={self.mock_gpu}, rem_s={self._remaining_sec():.0f})"
            )
            cols = {k: np.zeros(n_rows, dtype=np.float32) for k in sim_keys}
            for zc in ("gl411_comb", "gl411_pos", "gl411_orig", "gl_v1_pos", "ice_orig", "ice_comb", "ice_v2_pos"):
                cols[f"{zc}_z"] = np.zeros(n_rows, dtype=np.float32)
            cols["gpu_glacier_z"] = cols["gl411_comb_z"]
            cols["gpu_iceberg_z"] = cols["ice_comb_z"]
            self.telemetry["stage_timings_sec"]["stage_c"] = round(time.perf_counter() - t0, 2)
            return cols

        # Build exact Top-32 per molecule & locate runner scripts cleanly inside overlay or casmi_v2 package!
        import casmi_v2.glacier_dual_runner as _gdr
        import casmi_v2.icet_dual_runner as _idr
        from casmi_v2.kaggle_infer_v4 import _prepare_simulator_spectra

        gl_script = Path(_gdr.__file__).resolve()
        ice_script = Path(_idr.__file__).resolve()
        pkg_root = casmi_pkg_root or gl_script.parent.parent

        mids_u = list(dict.fromkeys(mids_arr.tolist()))
        pair_to_idx: dict[tuple[str, str], list[int]] = {}
        cands_top32: dict[str, list[str]] = {}
        for idx_r, (m, s) in enumerate(zip(mids_arr, smis_arr)):
            pair_to_idx.setdefault((m, s), []).append(idx_r)
        for m in mids_u:
            idx = np.where(mids_arr == m)[0]
            ord_i = idx[np.argsort(-pre_rank_scores[idx], kind="mergesort")[:top_k]]
            cands_top32[m] = [smis_arr[i] for i in ord_i]

        gl_items, ice_items = [], []
        for m in mids_u:
            gl_sp, ice_sp = _prepare_simulator_spectra(
                model_specs[m], nm_by_mid[m],
                has_glt_neg=True, gl_pos_all7=True, gl_keep_legacy_v1=True,
                ice_pos_all7=True, ice_keep_legacy_v1=True,
            )
            if gl_sp:
                gl_items.append({"mid": m, "cands": cands_top32[m], "spectra": gl_sp})
            if ice_sp:
                ice_items.append({"mid": m, "cands": cands_top32[m], "spectra": ice_sp})

        sub_env = dict(os.environ)
        py_parts = [str(pkg_root)]
        if self.assets.ice_py_site and self.assets.ice_py_site.is_dir():
            py_parts.insert(0, str(self.assets.ice_py_site))
        sub_env["PYTHONPATH"] = os.pathsep.join(py_parts + ([sub_env["PYTHONPATH"]] if sub_env.get("PYTHONPATH") else []))

        def _extract_nn(raw_d: dict, key: str, mid: str) -> dict[str, float]:
            sub = (raw_d.get(key) or {}).get(mid) or {}
            return {k: float(v) for k, v in sub.items() if v is not None}

        gl_raw: dict[str, Any] = {}
        if run_glacier and gl_items and self.assets.glacier_repo_dir and self.assets.glacier_v1_pos and self._remaining_sec() > 900:
            try:
                with tempfile.TemporaryDirectory() as td:
                    fin = Path(td) / "gl_in.json"
                    fout = Path(td) / "gl_out.json"
                    fin.write_text(json.dumps(gl_items), encoding="utf-8")
                    bud = int(min(self._remaining_sec() * 0.45, 2100.0))
                    cmd = [
                        sys.executable, str(gl_script), str(self.assets.glacier_repo_dir), str(fin), str(fout),
                        "--glt-ckpt", str(self.assets.glacier_v1_pos),
                        "--sum-ce-alpha", "0.5", "--sum-ce-mode", "always",
                        "--device", self.device, "--budget", str(bud), "--site", "none",
                        "--cache-dir", td, "--max-cache-mb", "512.0",
                        "--max-atoms", "95", "--pos-adducts", "all7", "--keep-legacy-s5-v1", "--any-rdkit",
                    ]
                    if self.assets.glacier_411k_pos:
                        cmd += ["--glt-ckpt2", str(self.assets.glacier_411k_pos), "--glt-blend-w2", "0.0"]
                    if self.assets.glacier_v1_neg:
                        cmd += ["--glt-neg-ckpt", str(self.assets.glacier_v1_neg)]
                    if self.assets.glacier_411k_neg:
                        cmd += ["--glt-neg-ckpt2", str(self.assets.glacier_411k_neg), "--glt-neg-blend-w2", "0.0"]
                    r = subprocess.run(cmd, env=sub_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=bud + 120)
                    if fout.is_file():
                        gl_raw = json.loads(fout.read_text(encoding="utf-8"))
                        self.telemetry["active_models"].append(f"GLACIER-411k(top{top_k},rc={r.returncode})")
            except Exception as exc:
                self.telemetry["glacier_error"] = f"{exc.__class__.__name__}: {exc}"

        ice_merged: dict[str, dict[str, dict[str, float]]] = {k: {} for k in ("orig", "icet", "icet_v2", "icet_neg", "icet_v2_neg")}
        if run_iceberg and ice_items and self.assets.iceberg_repo_dir and self.assets.iceberg_v1_pos and self._remaining_sec() > 600:
            try:
                chunk_sz = 250
                for ci in range(0, len(ice_items), chunk_sz):
                    if self._remaining_sec() < 300:
                        break
                    ch = ice_items[ci:ci + chunk_sz]
                    with tempfile.TemporaryDirectory() as td:
                        fin = Path(td) / "ice_in.json"
                        fout = Path(td) / "ice_out.json"
                        fin.write_text(json.dumps(ch), encoding="utf-8")
                        bud = int(min(self._remaining_sec() * 0.65, 1800.0))
                        cmd = [
                            sys.executable, str(ice_script), str(self.assets.iceberg_repo_dir), str(fin), str(fout),
                            "--icet-ckpt", str(self.assets.iceberg_v1_pos),
                            "--device", self.device, "--budget", str(bud), "--site", "none",
                            "--cache-dir", td, "--max-atoms", "95", "--pos-adducts", "all7",
                            "--keep-legacy-s5-v1", "--any-rdkit", "--quiet",
                        ]
                        if self.assets.iceberg_v2_pos:
                            cmd += ["--icet-ckpt2", str(self.assets.iceberg_v2_pos), "--icet-blend-w2", "0.0"]
                        if self.assets.iceberg_v1_neg:
                            cmd += ["--icet-neg-ckpt", str(self.assets.iceberg_v1_neg)]
                        if self.assets.iceberg_v2_neg:
                            cmd += ["--icet-neg-ckpt2", str(self.assets.iceberg_v2_neg), "--icet-neg-blend-w2", "0.0"]
                        subprocess.run(cmd, env=sub_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=bud + 120)
                        if fout.is_file():
                            rd = json.loads(fout.read_text(encoding="utf-8"))
                            for mk in ice_merged:
                                for m_k, sd_m in (rd.get(mk) or {}).items():
                                    nn = {s: float(v) for s, v in (sd_m or {}).items() if v is not None}
                                    if nn:
                                        ice_merged[mk][m_k] = nn
                self.telemetry["active_models"].append(f"ICEBERG-T(top{top_k})")
            except Exception as exc:
                self.telemetry["iceberg_error"] = f"{exc.__class__.__name__}: {exc}"

        for m in mids_u:
            go = _extract_nn(gl_raw, "orig", m)
            gv1p, gv1n = _extract_nn(gl_raw, "glt", m), _extract_nn(gl_raw, "glt_neg", m)
            gp, gn = _extract_nn(gl_raw, "glt_v2", m), _extract_nn(gl_raw, "glt_v2_neg", m)
            io = ice_merged["orig"].get(m, {})
            ip, in_ = ice_merged["icet"].get(m, {}), ice_merged["icet_neg"].get(m, {})
            i2p, i2n = ice_merged["icet_v2"].get(m, {}), ice_merged["icet_v2_neg"].get(m, {})
            for s in cands_top32[m]:
                ris = pair_to_idx.get((m, s), ())
                if not ris:
                    continue
                vals_s: dict[str, float] = {}
                if s in go: vals_s["gl411_orig"] = go[s]
                if s in gv1p: vals_s["gl_v1_pos"] = gv1p[s]
                if s in gv1n: vals_s["gl_v1_neg"] = gv1n[s]
                if s in gp: vals_s["gl411_pos"] = gp[s]
                if s in gn: vals_s["gl411_neg"] = gn[s]
                vp, vn = gp.get(s), gn.get(s)
                if vp is not None and vn is not None: vals_s["gl411_comb"] = 0.55 * vp + 0.45 * vn
                elif vp is not None: vals_s["gl411_comb"] = vp
                elif vn is not None: vals_s["gl411_comb"] = vn
                if s in io: vals_s["ice_orig"] = io[s]
                if s in ip: vals_s["ice_pos"] = ip[s]
                if s in in_: vals_s["ice_neg"] = in_[s]
                if s in i2p: vals_s["ice_v2_pos"] = i2p[s]
                if s in i2n: vals_s["ice_v2_neg"] = i2n[s]
                ivp, ivn = i2p.get(s, ip.get(s)), i2n.get(s, in_.get(s))
                if ivp is not None and ivn is not None: vals_s["ice_comb"] = 0.55 * ivp + 0.45 * ivn
                elif ivp is not None: vals_s["ice_comb"] = ivp
                elif ivn is not None: vals_s["ice_comb"] = ivn
                for ck, cv in vals_s.items():
                    for ri in ris:
                        out_raw[ck][ri] = float(cv)

        cols: dict[str, np.ndarray] = {}
        for zc in ("gl411_comb", "gl411_pos", "gl411_orig", "gl_v1_pos", "ice_orig", "ice_comb", "ice_v2_pos"):
            cols[f"{zc}_z"] = _zscore_per_mol(mids_arr, out_raw[zc])
        for rk, rv in out_raw.items():
            cols[rk] = np.where(np.isfinite(rv), rv, 0.0).astype(np.float32)
        cols["gpu_glacier_z"] = cols["gl411_comb_z"]
        cols["gpu_iceberg_z"] = cols["ice_comb_z"]

        self.telemetry["stage_timings_sec"]["stage_c"] = round(time.perf_counter() - t0, 2)
        return cols
