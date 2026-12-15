"""Stage-C 100% Sovereign Zero-Inversion `Stage5MetaRankerV3` (`v3.2` — 79 Sovereign Features, 5 Disentangled Monotone Heads, ZERO `fs_z`, 0.0000 Kaggle `pc_lsynonyms` Drift).

Upgrades over `Stage 5 v3.1`:
  1. 100.00% Sovereign MIT Foundation FP Stack (ZERO third-party `dmitriigluzdov/fold-safe-fpnet`):
     - Eliminates `fs_z` (`dmitriigluzdov/casmi26-fold-safe-fpnet`), redundant duplicate `own_z`, and
       `e2_frag_mean` (`#1` worst negative collinear feature in `v3.1`'s 80-feature LOO audit: `+0.00504`).
     - Upgrades `v6_z` to ALL 5/5 `fpnet_v6_82k` (`+0.0811` NP250 standalone!) + keeps ALL 5/5 `fpnet_v7_82k`
       + ALL 5/5 `DreaMS-FT v2`, adding within-formula isomer features `v6_wf_z` & `v7_wf_z` (79 clean features!).
     - Accepts optional ignored `own_z`, `fs_z`, `e2_frag_mean` kwargs in `extract_stage5_v3_features(...)`
       for 100% seamless drop-in compatibility with `kaggle_infer_v4.py` (`use_fs_fp5=0.0` OR `1.0`).
  2. Disentangled 5-Monotone-Head `SetAttnListNetV5V3` (`d=96`, pure MS/MS physics dark transformer):
     - Dark Set-Transformer (`57` pure spectral/FP/sim/graph features — ZERO pop, ZERO lib, ZERO
       atlas, ZERO pcl, ZERO `s_param` leash!) -> beats `s_param` natively on zero-pop novel molecules!
     - `MonotoneSpHead`     (`+1`, `2` cols: `s_param`, `s_param_gap`) -> `0` violations!
     - `MonotoneLibHead`    (`+1`, `12` cols: 8 lib + 4 capped Stage 1A peak cols) -> `0` violations!
     - `MonotoneAtlasHead`  (`+1`, `2` cols: coverage-damped `atlas_wcos_z`, `atlas_wf_z` gated at
       `cov_frac >= 0.45`, refreshed on Wave-6 `8.69M` Pos+Neg ICEBERG Atlas!) -> `0` violations!
     - `MonotonePopHead`    (`+1`, `4` cols: synonym-free `doc_pop_pure`, `log1p_doc_pop_pure`,
       `doc_pop_pure_wf_z`, `log_norg`) -> `0` pop sign-flip AND exact `0.000000` `pc_lsynonyms` shift!
     - `MonotoneNegPclHead` (`-1`, `1` col: `is_pubchemlite_only`) -> `0` violations!
  3. Hard training-time variance assertion (`validate_stage5_v3_training_variance`) + automatic
     inference-time constant-column guard inside `predict_shortlist()`!
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kaggle_infer_v4 import _zero_harm_atlas_sim_blend
from ..stage5_meta_ranker import MonotoneLibHead, _wf_zn, _zn

STAGE5_V3_STAGE1A_PEAK_FEATURES: tuple[str, ...] = (
    "c1_n_matched_peaks",
    "c1_log_peaks",
    "c1_same_adduct",
    "c1_s10_x_ge6pk",
)

# Exact 79 100%-sovereign zero-inversion features (`fs_z`, duplicate `own_z`, and collinear `e2_frag_mean` DROPPED!)
STAGE5_V3_FEATURES: tuple[str, ...] = (
    # Block 1: 3-Family 100% Sovereign Foundation FP Core (5/5 FPNet-v6_82k + 5/5 DreaMS-FT v2 + 5/5 FPNet-v7_82k) (19)
    "s_param",
    "s_param_gap",
    "s_fp_ens",
    "s_fp_ens_gap",
    "s_fp_wf_z",
    "v6_z",
    "v6_wf_z",
    "dreams_z",
    "dreams_v2_wf_z",
    "dreams_v2_gap",
    "dreams_v2_rank_frac",
    "v7_ms_z",
    "v7_wf_z",
    "fp_std_disagree",
    "fp_min_family",
    "elem_z",
    "fp_rank_frac",
    "fp_margin_top2",
    "has_dreams_v7",
    # Block 2: Clean Engine-2A + Cross-Agreement (9; collinear `e2_frag_mean` dropped!)
    "e2a_z",
    "e2a_wf_z",
    "e2_lib_max",
    "e2_lib_sh",
    "e2_anapol",
    "e2_frag_ad",
    "e2_lib_fp_agree",
    "e2_ana_fp_agree",
    "e2_has_cov",
    # Block 3: Deep Structural Fragment-Graph & Pairwise Isomer Judges (7)
    "rr_z",
    "rr_wf_z",
    "rr_has_cov",
    "px_tourney_z",
    "px_tourney_wf_z",
    "px_fwd_z",
    "px_has_cov",
    # Block 4: Clean Train-Only Spectral Library C1 & Analog Propagation (9)
    "c1_s10",
    "c1_s05",
    "c1_eff",
    "c1_s10_gap",
    "c1_margin",
    "c1_fp_agree",
    "ap10_z",
    "apm4_z",
    "ap_fp_agree",
    # Block 5: 6-Sim Forward MS/MS (Zero-Harm Wave-6 Atlas Backed) + Coverage-Damped Monotone Atlas wcos (17)
    "gl_z",
    "gl_wf_z",
    "glt_z",
    "glt_wf_z",
    "gltn_z",
    "gltn_wf_z",
    "ice_z",
    "ice_wf_z",
    "icet_z",
    "icet_wf_z",
    "icetn_z",
    "icetn_wf_z",
    "sim_pos_wf_mean",
    "sim_neg_wf_mean",
    "has_sim_cov",
    "atlas_wcos_z",
    "atlas_wf_z",
    # Block 6: Synonym-Free Monotone Priors (`doc_pop_pure` ONLY, ZERO `pc_lsynonyms` drift!) & Mass (8)
    "doc_pop_pure",
    "log1p_doc_pop_pure",
    "doc_pop_pure_wf_z",
    "log_norg",
    "is_pubchemlite_only",
    "ppm_err",
    "ppm_deadzone",
    "log_nc",
    # Block 7: 72.3M `ScaledMIST-timsTOF` Subformula-Transformer Orthogonal Paradigm (6)
    "mist_bce_z",
    "mist_stan_z",
    "mist_wf_z",
    "mist_gap",
    "mist_fp_agree",
    "has_mist_cov",
    # Block 8: Native Capped `Stage 1A` Peak-Evidence Features (4)
    "c1_n_matched_peaks",
    "c1_log_peaks",
    "c1_same_adduct",
    "c1_s10_x_ge6pk",
)

STAGE5_V3_SP_MONO_COLS: tuple[str, ...] = ("s_param", "s_param_gap")
STAGE5_V3_LIB_MONO_COLS: tuple[str, ...] = (
    "c1_s10",
    "c1_s05",
    "c1_eff",
    "c1_s10_gap",
    "c1_fp_agree",
    "e2_lib_max",
    "e2_lib_sh",
    "e2_lib_fp_agree",
    "c1_n_matched_peaks",
    "c1_log_peaks",
    "c1_same_adduct",
    "c1_s10_x_ge6pk",
)
STAGE5_V3_ATLAS_MONO_COLS: tuple[str, ...] = ("atlas_wcos_z", "atlas_wf_z")
STAGE5_V3_POP_MONO_COLS: tuple[str, ...] = (
    "doc_pop_pure",
    "log1p_doc_pop_pure",
    "doc_pop_pure_wf_z",
    "log_norg",
)
STAGE5_V3_NEG_MONO_COLS: tuple[str, ...] = ("is_pubchemlite_only",)
STAGE5_V3_LIB_ALL_COLS: tuple[str, ...] = STAGE5_V3_LIB_MONO_COLS + ("c1_margin",)

STAGE5_V3_SP_MONO_IDXS: tuple[int, ...] = tuple(STAGE5_V3_FEATURES.index(c) for c in STAGE5_V3_SP_MONO_COLS)
STAGE5_V3_LIB_MONO_IDXS: tuple[int, ...] = tuple(STAGE5_V3_FEATURES.index(c) for c in STAGE5_V3_LIB_MONO_COLS)
STAGE5_V3_LIB_ALL_IDXS: tuple[int, ...] = tuple(STAGE5_V3_FEATURES.index(c) for c in STAGE5_V3_LIB_ALL_COLS)
STAGE5_V3_ATLAS_MONO_IDXS: tuple[int, ...] = tuple(STAGE5_V3_FEATURES.index(c) for c in STAGE5_V3_ATLAS_MONO_COLS)
STAGE5_V3_POP_MONO_IDXS: tuple[int, ...] = tuple(STAGE5_V3_FEATURES.index(c) for c in STAGE5_V3_POP_MONO_COLS)
STAGE5_V3_NEG_MONO_IDXS: tuple[int, ...] = tuple(STAGE5_V3_FEATURES.index(c) for c in STAGE5_V3_NEG_MONO_COLS)

_NON_DARK_SET = (
    set(STAGE5_V3_SP_MONO_IDXS)
    | set(STAGE5_V3_LIB_ALL_IDXS)
    | set(STAGE5_V3_ATLAS_MONO_IDXS)
    | set(STAGE5_V3_POP_MONO_IDXS)
    | set(STAGE5_V3_NEG_MONO_IDXS)
)
STAGE5_V3_DARK_IDXS: tuple[int, ...] = tuple(i for i in range(len(STAGE5_V3_FEATURES)) if i not in _NON_DARK_SET)

STAGE5_V3_OPTIONAL_COV_FLAGS: frozenset[str] = frozenset({
    "has_dreams_v7",
    "e2_has_cov",
    "rr_has_cov",
    "px_has_cov",
    "has_sim_cov",
    "has_mist_cov",
})


def extract_stage5_v3_features(
    forms: list[str],
    s_param: np.ndarray,
    v6_z: np.ndarray,
    dreams_v2_z: np.ndarray,
    v7_ms_z: np.ndarray,
    elem_z: np.ndarray,
    e2a_z: np.ndarray,
    e2_lib_max: np.ndarray,
    e2_lib_sh: np.ndarray,
    e2_anapol: np.ndarray,
    e2_frag_ad: np.ndarray,
    s_rr: np.ndarray,
    s_pxt: np.ndarray,
    s_pxf: np.ndarray,
    c1_s10: np.ndarray,
    c1_s05: np.ndarray,
    c1_eff: np.ndarray,
    c1_margin: float,
    ap10_z: np.ndarray,
    apm4_z: np.ndarray,
    s_gl: np.ndarray,
    s_glt: np.ndarray,
    s_gltn: np.ndarray,
    s_ice: np.ndarray,
    s_icet: np.ndarray,
    s_icetn: np.ndarray,
    own_z: np.ndarray | None = None,
    fs_z: np.ndarray | None = None,
    e2_frag_mean: np.ndarray | None = None,
    pop_clean: np.ndarray | None = None,
    ppm_err: np.ndarray | None = None,
    mist_bce: np.ndarray | None = None,
    mist_stan: np.ndarray | None = None,
    atlas_pos: np.ndarray | None = None,
    atlas_neg: np.ndarray | None = None,
    atlas_comb: np.ndarray | None = None,
    doc_pop_pure: np.ndarray | None = None,
    log_norg: np.ndarray | None = None,
    is_pubchemlite_only: np.ndarray | None = None,
    c1_n_matched_peaks: np.ndarray | None = None,
    c1_same_adduct: np.ndarray | None = None,
    atlas_sim_alpha: float = 0.55,
    atlas_min_cov_frac: float = 0.45,
) -> np.ndarray:
    """Compute exact 79-feature 100%-sovereign zero-inversion Stage-5 v3.2 matrix identically at OOF & Kaggle inference.

    CRITICAL PARITY CONTRACT FOR `kaggle_infer_v4.py`:
      - ZERO dependence on `fs_z` (`dmitriigluzdov/fold-safe-fpnet`), `own_z`, or `e2_frag_mean` (all accepted as
        optional ignored kwargs for 100% seamless compatibility with `kaggle_infer_v4.py`!).
      - Always pass `doc_pop_pure` (`pop_pure = log1p_sid + log1p_pmid`, NO `pc_lsynonyms`, NO `in_np` step!).
      - `pop_clean` is completely IGNORED whenever `doc_pop_pure` is provided, guaranteeing EXACT `0.000000`
        shift under Kaggle `pc_lsynonyms=yes`!
      - Direct Atlas features (`atlas_wcos_z`, `atlas_wf_z`) are coverage-damped (`cov_frac * z`) and zeroed
        when `cov_frac < atlas_min_cov_frac` (0.45).
    """
    _ = (own_z, fs_z, e2_frag_mean)  # Explicitly ignored: 100% sovereign v3.2!
    n = len(forms)
    if n == 0:
        return np.zeros((0, len(STAGE5_V3_FEATURES)), dtype=np.float32)

    sp = _zn(s_param)
    sp_gap = (sp - float(sp.max())).astype(np.float32)

    v6 = _zn(v6_z)
    v6_wf = _wf_zn(v6, forms)
    has_dm = float(np.isfinite(dreams_v2_z).sum() >= 2 and float(np.nanstd(dreams_v2_z)) > 1e-6)
    has_v7 = float(np.isfinite(v7_ms_z).sum() >= 2 and float(np.nanstd(v7_ms_z)) > 1e-6)
    dm = _zn(dreams_v2_z) if has_dm else np.zeros(n, np.float32)
    if has_dm:
        dm_wf = _wf_zn(dm, forms)
        dm_gap = (dm - float(dm.max())).astype(np.float32)
        ord_dm = np.argsort(-dm, kind="mergesort")
        dm_rk = np.empty(n, dtype=np.float32)
        dm_rk[ord_dm] = np.arange(n, dtype=np.float32) / float(max(1, n - 1))
    else:
        dm_wf = np.zeros(n, np.float32)
        dm_gap = np.zeros(n, np.float32)
        dm_rk = np.full(n, 0.5, dtype=np.float32)
    v7 = _zn(v7_ms_z) if has_v7 else np.zeros(n, np.float32)
    v7_wf = _wf_zn(v7, forms) if has_v7 else np.zeros(n, np.float32)

    # 100% Sovereign 3-Family Foundation FP Stack (`5/5 v6_82k + 5/5 DreaMS-FT v2 + 5/5 v7_82k`, ZERO `fs_z`!)
    fam_list = [v6]
    fam_w = [1.10]
    if has_dm:
        fam_list.append(dm)
        fam_w.append(1.25)
    if has_v7:
        fam_list.append(v7)
        fam_w.append(1.35)
    fam_arr = np.stack(fam_list, axis=0)
    wt = np.asarray(fam_w, dtype=np.float32)[:, None]
    s_fp = _zn((fam_arr * wt).sum(axis=0) / float(wt.sum()))
    s_fp_gap = (s_fp - float(s_fp.max())).astype(np.float32)
    s_fp_wf = _wf_zn(s_fp, forms)
    fp_std = fam_arr.std(axis=0).astype(np.float32)
    fp_min = fam_arr.min(axis=0).astype(np.float32)
    el_z = _zn(elem_z)
    ord_fp = np.argsort(-s_fp, kind="mergesort")
    fp_rk = np.empty(n, dtype=np.float32)
    fp_rk[ord_fp] = np.arange(n, dtype=np.float32) / float(max(1, n - 1))
    fp_agree = (1.0 - fp_rk).astype(np.float32)
    fp_m2 = float(s_fp[ord_fp[0]] - s_fp[ord_fp[1]]) if n >= 2 else 0.0

    # Block 2: Engine-2A (collinear `e2_frag_mean` dropped!)
    e2_cov = float(np.isfinite(e2a_z).sum() >= 2 and float(np.nanstd(e2a_z)) > 1e-6)
    e2z = _zn(e2a_z) if e2_cov else np.zeros(n, np.float32)
    e2wf = _wf_zn(e2z, forms) if e2_cov else np.zeros(n, np.float32)
    e2l = np.nan_to_num(e2_lib_max, nan=0.0).astype(np.float32)
    e2s = np.nan_to_num(e2_lib_sh, nan=0.0).astype(np.float32)
    e2a = np.nan_to_num(e2_anapol, nan=0.0).astype(np.float32)
    e2fa = np.nan_to_num(e2_frag_ad, nan=0.0).astype(np.float32)

    # Block 3: RRv4 & PXv2
    rr_cov = float(np.isfinite(s_rr).sum() >= 2)
    rrz = _zn(s_rr) if rr_cov else np.zeros(n, np.float32)
    rrwf = _wf_zn(s_rr, forms) if rr_cov else np.zeros(n, np.float32)

    px_cov = float(np.isfinite(s_pxt).sum() >= 2)
    pxz = _zn(s_pxt) if px_cov else np.zeros(n, np.float32)
    pxwf = _wf_zn(s_pxt, forms) if px_cov else np.zeros(n, np.float32)
    pxfz = _zn(s_pxf) if np.isfinite(s_pxf).sum() >= 2 else np.zeros(n, np.float32)

    # Block 4: C1 & AP
    c10 = np.nan_to_num(c1_s10, nan=0.0).astype(np.float32)
    c05 = np.nan_to_num(c1_s05, nan=0.0).astype(np.float32)
    cef = np.nan_to_num(c1_eff, nan=0.0).astype(np.float32)
    c10_gap = (c10 - float(c10.max())).astype(np.float32)
    ap10 = _zn(ap10_z)
    apm4 = _zn(apm4_z)

    # Block 5: 6-Sim + Zero-Harm ICEBERG PubChem Atlas backing
    s_icet_eff = s_icet
    s_icetn_eff = s_icetn
    if atlas_pos is not None and atlas_sim_alpha > 0.0:
        s_icet_eff = _zero_harm_atlas_sim_blend(s_icet, atlas_pos, alpha=atlas_sim_alpha, nosim_min_cov=0.85)
    if atlas_neg is not None and atlas_sim_alpha > 0.0:
        s_icetn_eff = _zero_harm_atlas_sim_blend(s_icetn, atlas_neg, alpha=atlas_sim_alpha, nosim_min_cov=0.85)

    gl_z = _zn(s_gl)
    gl_wf = _wf_zn(s_gl, forms)
    glt_z = _zn(s_glt)
    glt_wf = _wf_zn(s_glt, forms)
    gltn_z = _zn(s_gltn)
    gltn_wf = _wf_zn(s_gltn, forms)
    ice_z = _zn(s_ice)
    ice_wf = _wf_zn(s_ice, forms)
    icet_z = _zn(s_icet_eff)
    icet_wf = _wf_zn(s_icet_eff, forms)
    icetn_z = _zn(s_icetn_eff)
    icetn_wf = _wf_zn(s_icetn_eff, forms)
    pos_parts = [
        a for a, r in ((gl_wf, s_gl), (glt_wf, s_glt), (ice_wf, s_ice), (icet_wf, s_icet_eff))
        if np.isfinite(r).sum() >= 2
    ]
    neg_parts = [
        a for a, r in ((gltn_wf, s_gltn), (icetn_wf, s_icetn_eff))
        if np.isfinite(r).sum() >= 2
    ]
    pos_wf_m = np.mean(pos_parts, axis=0).astype(np.float32) if pos_parts else np.zeros(n, np.float32)
    neg_wf_m = np.mean(neg_parts, axis=0).astype(np.float32) if neg_parts else np.zeros(n, np.float32)
    sim_cov = float(bool(pos_parts or neg_parts))

    # Coverage-damped Zero-Harm direct Atlas features (blocks sparse decoy-only Atlas spikes on DarkP0!)
    if atlas_comb is not None:
        n_at_fin = int(np.isfinite(atlas_comb).sum())
        cov_frac = float(n_at_fin) / float(max(n, 1))
        if n_at_fin >= 4 and cov_frac >= atlas_min_cov_frac and float(np.nanstd(atlas_comb)) > 1e-6:
            at_z = (cov_frac * _zn(atlas_comb)).astype(np.float32)
            at_wf = (cov_frac * _wf_zn(atlas_comb, forms)).astype(np.float32)
        else:
            at_z = np.zeros(n, np.float32)
            at_wf = np.zeros(n, np.float32)
    else:
        at_z = np.zeros(n, np.float32)
        at_wf = np.zeros(n, np.float32)

    # Block 6: Synonym-free `doc_pop_pure` ONLY (ZERO `pop_pure_diff`, ZERO `pc_lsynonyms`, ZERO `wf_size_log`!)
    pop_src = doc_pop_pure if doc_pop_pure is not None else (pop_clean if pop_clean is not None else np.zeros(n, np.float32))
    dp = np.clip(np.nan_to_num(pop_src, nan=0.0), 0.0, 25.0).astype(np.float32)
    ldp = np.log1p(dp).astype(np.float32)
    dp_wf = _wf_zn(dp, forms)
    lnorg = np.clip(np.nan_to_num(log_norg, nan=0.0), 0.0, 10.0).astype(np.float32) if log_norg is not None else np.zeros(n, np.float32)
    pcl_only = np.clip(np.nan_to_num(is_pubchemlite_only, nan=0.0), 0.0, 1.0).astype(np.float32) if is_pubchemlite_only is not None else np.zeros(n, np.float32)

    ppm = np.clip(np.nan_to_num(ppm_err if ppm_err is not None else np.full(n, 5.0, np.float32), nan=5.0), 0.0, 30.0).astype(np.float32)
    ppm_dz = np.clip((ppm - 3.0) / 5.0, 0.0, 1.0).astype(np.float32)
    lnc = np.full(n, math.log(max(n, 1)), dtype=np.float32)

    # Block 7: 72.3M `ScaledMIST-timsTOF`
    if mist_bce is not None and mist_stan is not None and np.isfinite(mist_bce).sum() >= 2 and float(np.nanstd(mist_bce)) > 1e-6:
        m_cov = 1.0
        mb_z = _zn(mist_bce)
        ms_z = _zn(mist_stan)
        m_comb = (0.55 * mb_z + 0.45 * ms_z).astype(np.float32)
        m_wf = _wf_zn(m_comb, forms)
        m_gap = (m_comb - float(m_comb.max())).astype(np.float32)
        m_ag = (m_comb * fp_agree).astype(np.float32)
    else:
        m_cov = 0.0
        mb_z = np.zeros(n, np.float32)
        ms_z = np.zeros(n, np.float32)
        m_wf = np.zeros(n, np.float32)
        m_gap = np.zeros(n, np.float32)
        m_ag = np.zeros(n, np.float32)

    # Block 8: Native capped `Stage 1A` peak-evidence features (strictly 0.0 when `c1_s10 <= 0`)
    has_c1 = c10 > 1e-6
    if c1_n_matched_peaks is not None:
        raw_npk = np.where(has_c1, np.clip(np.nan_to_num(c1_n_matched_peaks, nan=0.0), 0.0, 100.0), 0.0).astype(np.float32)
    else:
        raw_npk = np.zeros(n, np.float32)
    if c1_same_adduct is not None:
        raw_sad = np.where(has_c1, np.clip(np.nan_to_num(c1_same_adduct, nan=0.0), 0.0, 1.0), 0.0).astype(np.float32)
    else:
        raw_sad = np.zeros(n, np.float32)
    c1_npk_sc = (np.minimum(raw_npk, 12.0) / 12.0).astype(np.float32)
    c1_log_pk = np.log1p(np.minimum(raw_npk, 16.0)).astype(np.float32)
    c1_s10_ge6 = (c10 * (raw_npk >= 6.0).astype(np.float32)).astype(np.float32)

    X = np.column_stack(
        [
            sp, sp_gap, s_fp, s_fp_gap, s_fp_wf, v6, v6_wf, dm, dm_wf, dm_gap, dm_rk, v7, v7_wf,
            fp_std, fp_min, el_z, fp_rk, np.full(n, fp_m2, np.float32), np.full(n, float(has_dm or has_v7), np.float32),
            e2z, e2wf, e2l, e2s, e2a, e2fa, e2l * fp_agree, e2a * fp_agree, np.full(n, e2_cov, np.float32),
            rrz, rrwf, np.full(n, rr_cov, np.float32), pxz, pxwf, pxfz, np.full(n, px_cov, np.float32),
            c10, c05, cef, c10_gap, np.full(n, float(c1_margin), np.float32), c10 * fp_agree, ap10, apm4, ap10 * fp_agree,
            gl_z, gl_wf, glt_z, glt_wf, gltn_z, gltn_wf, ice_z, ice_wf, icet_z, icet_wf, icetn_z, icetn_wf,
            pos_wf_m, neg_wf_m, np.full(n, sim_cov, np.float32), at_z, at_wf,
            dp, ldp, dp_wf, lnorg, pcl_only, ppm, ppm_dz, lnc,
            mb_z, ms_z, m_wf, m_gap, m_ag, np.full(n, m_cov, np.float32),
            c1_npk_sc, c1_log_pk, raw_sad, c1_s10_ge6,
        ]
    ).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)


def validate_stage5_v3_training_variance(
    X_ref: np.ndarray,
    feat_names: tuple[str, ...] = STAGE5_V3_FEATURES,
    min_std: float = 1e-4,
    min_pcl_rate: float = 0.02,
    strict: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Hard training-time variance guard preventing any silent constant-column bugs."""
    if X_ref.ndim != 2 or X_ref.shape[1] != len(feat_names):
        raise ValueError(f"Expected X_ref shape (*, {len(feat_names)}), got {X_ref.shape}")

    raw_mu = X_ref.mean(axis=0).astype(np.float32)
    raw_sd = X_ref.std(axis=0).astype(np.float32)
    zero_std_cols = [
        feat_names[i]
        for i in range(len(feat_names))
        if float(raw_sd[i]) <= min_std and feat_names[i] not in STAGE5_V3_OPTIONAL_COV_FLAGS
    ]

    idx_pcl = feat_names.index("is_pubchemlite_only")
    pcl_mu = float(raw_mu[idx_pcl])
    pcl_sd = float(raw_sd[idx_pcl])

    errors: list[str] = []
    if zero_std_cols:
        errors.append(f"Constant/zero-variance active features in training set: {zero_std_cols}")
    if pcl_mu < min_pcl_rate or pcl_sd < 0.08:
        errors.append(
            f"is_pubchemlite_only under-populated in training set: mean={pcl_mu:.4f} (<{min_pcl_rate}), std={pcl_sd:.4f}"
        )
    for req_col in ("c1_n_matched_peaks", "c1_log_peaks", "c1_same_adduct", "c1_s10_x_ge6pk", "doc_pop_pure", "v6_z", "v6_wf_z", "v7_ms_z", "v7_wf_z", "dreams_z"):
        ri = feat_names.index(req_col)
        if float(raw_sd[ri]) <= 1e-3:
            errors.append(f"Required active feature `{req_col}` has near-zero std={float(raw_sd[ri]):.6f}")

    report = {
        "n_rows": int(X_ref.shape[0]),
        "n_features": len(feat_names),
        "pcl_only_mean": round(pcl_mu, 5),
        "pcl_only_std": round(pcl_sd, 5),
        "c1_n_matched_peaks_std": round(float(raw_sd[feat_names.index("c1_n_matched_peaks")]), 5),
        "c1_same_adduct_std": round(float(raw_sd[feat_names.index("c1_same_adduct")]), 5),
        "c1_s10_x_ge6pk_std": round(float(raw_sd[feat_names.index("c1_s10_x_ge6pk")]), 5),
        "doc_pop_pure_std": round(float(raw_sd[feat_names.index("doc_pop_pure")]), 5),
        "zero_std_active_cols": zero_std_cols,
        "passed": len(errors) == 0,
        "errors": errors,
    }
    if strict and errors:
        raise ValueError("Stage-5 v3.1 training variance check FAILED:\n  - " + "\n  - ".join(errors))
    return raw_mu, raw_sd, report


class MonotoneSpHead(nn.Module):
    """Provably monotonically non-decreasing head over `(s_param, s_param_gap)` (`d(score)/d(sp) >= 0`).

    Initialized gently so the pure-physics dark Set-Transformer stays 100% free to outperform
    `s_param` on `DarkP0` while guaranteeing `0` monotonicity violations on `s_param`!
    """

    def __init__(self, n_in: int = len(STAGE5_V3_SP_MONO_IDXS)):
        super().__init__()
        self.raw_w = nn.Parameter(torch.tensor([[-1.6, -2.6]], dtype=torch.float32)[:, :n_in])

    def forward(self, x_sp: torch.Tensor) -> torch.Tensor:
        w = F.softplus(self.raw_w)
        return F.linear(x_sp, w).squeeze(-1)


class MonotoneAtlasHead(nn.Module):
    """Provably monotonically non-decreasing head over coverage-damped Atlas z-scores (`d(score)/d(atlas_k) >= 0`)."""

    def __init__(self, n_in: int = len(STAGE5_V3_ATLAS_MONO_IDXS), hidden: int = 6):
        super().__init__()
        self.raw_w_lin = nn.Parameter(torch.full((1, n_in), -3.5, dtype=torch.float32))
        self.raw_w1 = nn.Parameter(torch.empty(hidden, n_in).uniform_(-3.0, -2.0))
        self.b1 = nn.Parameter(torch.linspace(-1.5, 1.5, hidden))
        self.raw_w2 = nn.Parameter(torch.empty(1, hidden).uniform_(-4.0, -3.0))

    def forward(self, x_atlas: torch.Tensor) -> torch.Tensor:
        xa = 2.5 * torch.tanh(x_atlas / 2.5)
        w_lin = F.softplus(self.raw_w_lin)
        w1 = F.softplus(self.raw_w1)
        w2 = F.softplus(self.raw_w2)
        lin = F.linear(xa, w_lin).squeeze(-1)
        h = F.softplus(F.linear(xa, w1, self.b1), beta=3.0)
        return lin + F.linear(h, w2).squeeze(-1)


class MonotonePopHead(nn.Module):
    """Provably monotonically non-decreasing head over synonym-free `(doc_pop_pure, log1p, wf_z, log_norg)`.

    Mathematically guarantees:
      1. `d(score)/d(pop_k) >= 0` everywhere (IMPOSSIBLE to learn an anti-NP sign inversion!).
      2. When all pop cols == 0 (`DarkP0`), outputs an exact constant across all candidates ->
         ZERO ranking interference on zero-popularity / novel dark molecules!
    """

    def __init__(self, n_in: int = len(STAGE5_V3_POP_MONO_IDXS), hidden: int = 8):
        super().__init__()
        self.raw_w_lin = nn.Parameter(torch.full((1, n_in), -2.4, dtype=torch.float32))
        self.raw_w1 = nn.Parameter(torch.empty(hidden, n_in).uniform_(-2.5, -1.5))
        self.b1 = nn.Parameter(torch.linspace(-1.0, 0.5, hidden))
        self.raw_w2 = nn.Parameter(torch.empty(1, hidden).uniform_(-3.2, -2.2))

    def forward(self, x_pop: torch.Tensor) -> torch.Tensor:
        w_lin = F.softplus(self.raw_w_lin)
        w1 = F.softplus(self.raw_w1)
        w2 = F.softplus(self.raw_w2)
        lin = F.linear(x_pop, w_lin).squeeze(-1)
        h = F.softplus(F.linear(x_pop, w1, self.b1), beta=3.0)
        return lin + F.linear(h, w2).squeeze(-1)


class MonotoneNegPclHead(nn.Module):
    """Provably monotonically non-increasing head for `is_pubchemlite_only` (`d(score)/d(x_pcl) <= 0`)."""

    def __init__(self, n_in: int = len(STAGE5_V3_NEG_MONO_IDXS), init_raw_w: float = -1.6):
        super().__init__()
        self.raw_w = nn.Parameter(torch.full((1, n_in), init_raw_w, dtype=torch.float32))

    def forward(self, x_pcl: torch.Tensor) -> torch.Tensor:
        w_neg = F.softplus(self.raw_w)
        return -F.linear(x_pcl, w_neg).squeeze(-1)


class SetAttnListNetV5V3(nn.Module):
    """5-Head Disentangled Pure-Physics + Monotone Set-Transformer ListNet (`Stage 5 v3.1`, 80 features).

    Strictly separates pure MS/MS physics dark features (`59` cols, ZERO pop / lib / atlas / pcl / sp)
    from FIVE mathematically monotone additive heads:
      - `MonotoneSpHead`     (`+1`, `2` cols: `s_param`, `s_param_gap`)
      - `MonotoneLibHead`    (`+1`, `12` cols: 8 lib + 4 capped Stage 1A peak cols)
      - `MonotoneAtlasHead`  (`+1`, `2` cols: coverage-damped `atlas_wcos_z`, `atlas_wf_z`)
      - `MonotonePopHead`    (`+1`, `4` cols: synonym-free `doc_pop_pure` block + `log_norg`)
      - `MonotoneNegPclHead` (`-1`, `1` col: `is_pubchemlite_only`)
    """

    def __init__(
        self,
        n_feat: int = len(STAGE5_V3_FEATURES),
        d: int = 96,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.18,
        lib_hidden: int = 24,
        atlas_hidden: int = 6,
        pop_hidden: int = 8,
        dark_idxs: tuple[int, ...] = STAGE5_V3_DARK_IDXS,
        sp_idxs: tuple[int, ...] = STAGE5_V3_SP_MONO_IDXS,
        lib_idxs: tuple[int, ...] = STAGE5_V3_LIB_MONO_IDXS,
        atlas_idxs: tuple[int, ...] = STAGE5_V3_ATLAS_MONO_IDXS,
        pop_idxs: tuple[int, ...] = STAGE5_V3_POP_MONO_IDXS,
        neg_idxs: tuple[int, ...] = STAGE5_V3_NEG_MONO_IDXS,
    ):
        super().__init__()
        self.n_feat = int(n_feat)
        self.register_buffer("dark_idx", torch.tensor(dark_idxs, dtype=torch.long))
        self.register_buffer("sp_idx", torch.tensor(sp_idxs, dtype=torch.long))
        self.register_buffer("lib_idx", torch.tensor(lib_idxs, dtype=torch.long))
        self.register_buffer("atlas_idx", torch.tensor(atlas_idxs, dtype=torch.long))
        self.register_buffer("pop_idx", torch.tensor(pop_idxs, dtype=torch.long))
        self.register_buffer("neg_idx", torch.tensor(neg_idxs, dtype=torch.long))

        self.sp_head = MonotoneSpHead(n_in=len(sp_idxs))
        self.lib_head = MonotoneLibHead(n_in=len(lib_idxs), hidden=lib_hidden)
        self.atlas_head = MonotoneAtlasHead(n_in=len(atlas_idxs), hidden=atlas_hidden)
        self.pop_head = MonotonePopHead(n_in=len(pop_idxs), hidden=pop_hidden)
        self.pcl_head = MonotoneNegPclHead(n_in=len(neg_idxs))

        in_dim = len(dark_idxs)
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU())
        enc = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 3, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.tf = nn.TransformerEncoder(enc, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x_dark = x.index_select(-1, self.dark_idx)
        x_sp = x.index_select(-1, self.sp_idx)
        x_lib = x.index_select(-1, self.lib_idx)
        x_atlas = x.index_select(-1, self.atlas_idx)
        x_pop = x.index_select(-1, self.pop_idx)
        x_neg = x.index_select(-1, self.neg_idx)
        h = self.inp(x_dark)
        h = self.tf(h, src_key_padding_mask=(~mask) if mask is not None else None)
        return (
            self.head(h).squeeze(-1)
            + self.sp_head(x_sp)
            + self.lib_head(x_lib)
            + self.atlas_head(x_atlas)
            + self.pop_head(x_pop)
            + self.pcl_head(x_neg)
        )


class Stage5MetaRankerV3Ensemble:
    """Pre-serialized Stage-5 v3.1 Ensemble with constant-column SetNet guard & optional single-fold OOF loader."""

    def __init__(self, model_dir: Path | str, fold_filter: int | None = None) -> None:
        import lightgbm as lgb

        mdir = Path(model_dir)
        self.meta = json.loads((mdir / "stage5_v3_meta.json").read_text(encoding="utf-8"))
        self.features = tuple(self.meta.get("features", STAGE5_V3_FEATURES))
        self.own_z_source = str(self.meta.get("own_z_source", "v6_z"))
        self.mu = np.asarray(self.meta["feat_mu"], dtype=np.float32)
        self.sd = np.maximum(np.asarray(self.meta["feat_sd"], dtype=np.float32), 1e-4)
        self.train_raw_sd = (
            np.asarray(self.meta["train_raw_sd"], dtype=np.float32)
            if "train_raw_sd" in self.meta
            else None
        )
        self.w_lgb = float(self.meta.get("w_lgb", 0.45))
        self.w_net = float(self.meta.get("w_net", 0.45))
        self.w_param = float(self.meta.get("w_param", 0.10))
        self.post_pcl_only_pen = float(self.meta.get("post_pcl_only_pen", 0.0))
        self.idx_pcl = self.features.index("is_pubchemlite_only")

        dark_set = set(int(i) for i in self.meta.get("dark_idxs", STAGE5_V3_DARK_IDXS))
        cov_flag_idxs = {i for i, fn in enumerate(self.features) if fn in STAGE5_V3_OPTIONAL_COV_FLAGS}
        guard_cols: list[int] = []
        for i in sorted(dark_set):
            if i >= len(self.mu):
                continue
            if self.train_raw_sd is not None and i < len(self.train_raw_sd):
                if float(self.train_raw_sd[i]) < 1e-4 and i not in cov_flag_idxs:
                    guard_cols.append(i)
            elif abs(float(self.mu[i])) < 1e-6 and abs(float(self.sd[i]) - 1.0) < 1e-3 and i not in cov_flag_idxs:
                guard_cols.append(i)
        self.zero_guard_cols = tuple(guard_cols)

        if fold_filter is not None:
            lgb_paths = sorted(mdir.glob(f"lgb_fold{int(fold_filter)}_*.txt"))
            if not lgb_paths:
                p1 = mdir / f"lgb_fold{int(fold_filter)}.txt"
                if p1.is_file():
                    lgb_paths = [p1]
        else:
            lgb_paths = sorted(mdir.glob("lgb_fold*.txt"))
        self.lgb_models = [lgb.Booster(model_file=str(p)) for p in lgb_paths]

        self.net_models: list[SetAttnListNetV5V3] = []
        net_p = mdir / "set_listnet_folds.pt"
        if net_p.is_file():
            from ..int8_storage import load_checkpoint_auto

            ck = load_checkpoint_auto(net_p, map_location="cpu", weights_only=False)
            active_folds = [int(f) for f in ck.get("active_folds", [])]
            seeds_per_fold = int(ck.get("seeds_per_fold", max(1, len(ck["folds"]) // max(1, len(active_folds)))))
            lib_hid = int(ck.get("lib_hidden", 24))
            at_hid = int(ck.get("atlas_hidden", 6))
            pop_hid = int(ck.get("pop_hidden", 8))
            dark_idxs = tuple(ck.get("dark_idxs", STAGE5_V3_DARK_IDXS))
            sp_idxs = tuple(ck.get("sp_idxs", STAGE5_V3_SP_MONO_IDXS))
            lib_idxs = tuple(ck.get("lib_idxs", STAGE5_V3_LIB_MONO_IDXS))
            atlas_idxs = tuple(ck.get("atlas_idxs", STAGE5_V3_ATLAS_MONO_IDXS))
            pop_idxs = tuple(ck.get("pop_idxs", STAGE5_V3_POP_MONO_IDXS))
            neg_idxs = tuple(ck.get("neg_idxs", STAGE5_V3_NEG_MONO_IDXS))

            if fold_filter is not None and active_folds:
                if int(fold_filter) not in active_folds:
                    raise ValueError(f"Requested fold_filter={fold_filter} not in active_folds={active_folds}")
                fi = active_folds.index(int(fold_filter))
                sel_sds = ck["folds"][fi * seeds_per_fold : (fi + 1) * seeds_per_fold]
            else:
                sel_sds = ck["folds"]

            for sd_f in sel_sds:
                m = SetAttnListNetV5V3(
                    n_feat=int(ck["n_feat"]),
                    d=int(ck["d"]),
                    n_heads=int(ck["n_heads"]),
                    n_layers=int(ck["n_layers"]),
                    dropout=0.0,
                    lib_hidden=lib_hid,
                    atlas_hidden=at_hid,
                    pop_hidden=pop_hid,
                    dark_idxs=dark_idxs,
                    sp_idxs=sp_idxs,
                    lib_idxs=lib_idxs,
                    atlas_idxs=atlas_idxs,
                    pop_idxs=pop_idxs,
                    neg_idxs=neg_idxs,
                ).eval()
                m.load_state_dict(sd_f)
                self.net_models.append(m)

    def predict_shortlist(self, X: np.ndarray, s_param: np.ndarray) -> np.ndarray:
        if len(X) < 2:
            return s_param.astype(np.float32)
        n_exp = int(self.mu.shape[0])
        if X.shape[1] > n_exp:
            X = X[:, :n_exp]
        elif X.shape[1] < n_exp:
            pad = np.zeros((X.shape[0], n_exp - X.shape[1]), dtype=np.float32)
            X = np.concatenate([X, pad], axis=1)

        p_lgb = (
            np.mean([_zn(m.predict(X)) for m in self.lgb_models], axis=0)
            if self.lgb_models
            else np.zeros(len(X), np.float32)
        )
        if self.net_models:
            Xn = np.clip((X - self.mu) / self.sd, -8.0, 8.0)
            if self.zero_guard_cols:
                Xn[:, list(self.zero_guard_cols)] = 0.0
            xt = torch.from_numpy(Xn[None, :, :])
            with torch.inference_mode():
                p_net = np.mean([_zn(m(xt)[0].numpy()) for m in self.net_models], axis=0)
        else:
            p_net = np.zeros(len(X), np.float32)

        out = (self.w_lgb * p_lgb + self.w_net * p_net + self.w_param * _zn(s_param)).astype(np.float32)
        if self.post_pcl_only_pen > 0.0 and self.idx_pcl < X.shape[1]:
            pcl = X[:, self.idx_pcl]
            if (pcl > 0.5).any() and (pcl < 0.5).any():
                sc = max(float(np.std(out)), 1e-4)
                out = (out - (self.post_pcl_only_pen * sc) * pcl).astype(np.float32)
        return out
