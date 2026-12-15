#!/usr/bin/env python3
"""Clean-Room MIT `VER23` (`0.450 -> 0.55+` Prize-Compliant) Physics, Networking & 411k Stage-5 v6 Addon.

100% self-contained Pure MIT single-source-of-truth module shared identically by
`train_stage5_v6_full.py`, `backfill_stage5_v6_local.py`, and `casmi_v2/kaggle_infer_v4.py`
(zero dependency on any non-MIT or probe code, guaranteeing 0.0000 train <-> infer drift and
strictly `< 2.5 GB` peak T4 VRAM per stage!):

  1. **Unified 411k Asset Discovery (`discover_ver23_411k_assets`):**
     - Cleanly separates `FPNet-v7-411k` (`FPNetV7MultiSpec`) and `FPNet-v9-411k` (`FPNetV9PeakTF`) so BOTH
       5-fold architectures run without `_dedup_per_fold` colliding!
     - Auto-merges split `DreaMS-v4-411k` datasets (`casmi26-v2-dreams-v4-411k`, `-part2`, `-f4`) while
       strictly excluding legacy 82k `models_dreams/dreams_fp_v2`!
     - Discovers `SpecPred-GINE-411k`, `CrossModal-GINE-CutAttn`, and `CrossModalPeakTFv1` with fail-closed
       `allowed_folds` OOF filtering.
  2. **Clean-Room Stage Hooks (Bit-Exact Parity with `backfill_stage5_v6_local.py`):**
     - `Stage 4B-2c / 4B-6b`: 1-fold-at-a-time GPU scoring for `DreaMS-v4-411k` (`~1.6 GB` VRAM) and
       `FPNet-v9-411k PeakTF` (`< 0.8 GB` VRAM).
     - `Stage 6F-3` (`score_stage6f3_magma_v2`): 18-dim pure-physics `MAGMA-v2` (BDE cuts + 0.80x RDA +
       14 element-conserving cascades + CE slope + RDKit SMARTS adduct feasibility).
     - `Stage 6L` (`score_stage6l_specpred_gine`): 5-fold `SpecPred-GINE-411k` forward 2D-graph -> MS/MS
       spectrum predictor (Pos+Neg, `w_norm=0.50, w_unk=0.50`, `< 500 MB` VRAM).
     - `Stage 6M` (`score_stage6m_flash_analog_network`): `FlashAnalogNetwork` candidate-pool consensus
       molecular networking (`w = sim^2` weighted max-Tanimoto across ALL neighbor candidates, self-key
       excluded on isomer edges, exact `e10_n + delta_e == e10_q` on enzymatic edges -> bit-exact match
       to `s5v6_flash_analog_net_{aug2k,eval1059}.parquet`!).
  3. **Bit-Exact Stage-5 v6 (`167f = 115f v5 + 52f v6`) Feature Appender & Production Loader:**
     - `STAGE5_V6_EXTRA_COLS` (52f: 100%-real 411k `prob_cos` + `logit_cos`, SpecPred-GINE, CrossModal-GINE,
       CrossModalPeakTF, MAGMA-v2, FlashAnalogNetwork) + `S5V6_COL_TO_PARQUET` + `extract_s5v6_block_from_parquets(...)`
     - `append_stage5_v6_features(X5_v5, forms, ...)`
     - `Stage5MetaRankerV6Ensemble` (loads `stage5_v6_meta.json`, LGB boosters, optional `SetAttnListNet`,
       supports split LGB/SetNet schemas AND single-fold OOF `fold_filter`).
  4. **Stage-10D Probability-Averaged 411k Ensemble Helper (`build_stage10d_411k_fp_probs`):**
     - Averages calibrated `sigmoid(z_k)` across 82k + 411k families cleanly.
  5. **Verified `VER23_CLEANROOM_WEIGHTS_OVERRIDE` & `VER23_PURE_MIT_DATASETS`:**
     - Merges all `VER21a` live-proven poison purges + `VER21b` 44.4M Clean-Room MIT Virtual NP (`Stage 10D`)
       + `VER21c` 100% Pure MIT (drops `russcore` / Stage 10C) + all VER23 411k + Stage-5 v6 flags!

License: MIT (100% clean-room Path-A Sovereign implementation).
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

N_FP_BITS: int = 10226
_FOLD_RE = re.compile(r"fold([0-9]+|full)", re.IGNORECASE)
_FORM_TOK_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_ELEM10_MAP = {"C": 0, "H": 1, "N": 2, "O": 3, "P": 4, "S": 5, "F": 6, "Cl": 7, "Br": 8, "I": 9}


# ===========================================================================
# 0. Self-Contained Normalization & Asset Dataclass (Bit-Exact to Stage 5 & Backfill)
# ===========================================================================
def znorm(x: np.ndarray | Sequence[float]) -> np.ndarray:
    """Bit-exact within-molecule z-score matching `stage5_v3_ranker._zn` & `backfill_stage5_v6_local._zn`."""
    arr = np.asarray(x, dtype=np.float64)
    m = np.isfinite(arr)
    if int(m.sum()) < 2:
        return np.zeros(len(arr), dtype=np.float32)
    sd = float(np.std(arr[m]))
    if sd <= 1e-8:
        return np.zeros(len(arr), dtype=np.float32)
    out = np.zeros(len(arr), dtype=np.float32)
    out[m] = ((arr[m] - float(np.mean(arr[m]))) / sd).astype(np.float32)
    return out


def within_formula_znorm(x: np.ndarray | Sequence[float], forms: Sequence[str]) -> np.ndarray:
    """Bit-exact within-formula z-score matching `stage5_v3_ranker._wf_zn` & `backfill_stage5_v6_local._wf_zn`."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float32)
    if n < 2 or len(forms) != n:
        return out
    by_f: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(forms):
        fs = str(f or "").strip()
        by_f[fs if fs else f"__u_{i}"].append(i)
    for idxs in by_f.values():
        if len(idxs) < 2:
            continue
        ix = np.asarray(idxs, dtype=np.int64)
        sub = arr[ix]
        m = np.isfinite(sub)
        if int(m.sum()) >= 2:
            sd = float(np.std(sub[m]))
            if sd > 1e-8:
                z = np.zeros(len(ix), dtype=np.float32)
                z[m] = ((sub[m] - float(np.mean(sub[m]))) / sd).astype(np.float32)
                out[ix] = z
    return out


def delta_top1(x: np.ndarray | Sequence[float]) -> np.ndarray:
    """Bit-exact `x - nanmax(x)` matching `backfill_stage5_v6_local._delta_top1`."""
    arr = np.asarray(x, dtype=np.float64)
    m = np.isfinite(arr)
    if not m.any():
        return np.full(len(arr), np.nan, dtype=np.float32)
    mx = float(np.max(arr[m]))
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[m] = (arr[m] - mx).astype(np.float32)
    return out


@dataclass
class Ver23AssetPaths:
    """Resolved checkpoint paths for all 6 clean-room 411k model families."""

    fp_bits_path: Path | None = None
    fpnet_v7_411k: list[Path] = field(default_factory=list)
    dreams_v4_411k: list[Path] = field(default_factory=list)
    fpnet_v9_411k: list[Path] = field(default_factory=list)
    specpred_gine_411k: list[Path] = field(default_factory=list)
    crossmodal_gine_411k: list[Path] = field(default_factory=list)
    crossmodal_peaktf_411k: list[Path] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "fp_bits": str(self.fp_bits_path) if self.fp_bits_path else "",
            "fpnet_v7_411k": len(self.fpnet_v7_411k),
            "dreams_v4_411k": len(self.dreams_v4_411k),
            "fpnet_v9_411k": len(self.fpnet_v9_411k),
            "specpred_gine_411k": len(self.specpred_gine_411k),
            "crossmodal_gine_411k": len(self.crossmodal_gine_411k),
            "crossmodal_peaktf_411k": len(self.crossmodal_peaktf_411k),
        }


def _extract_fold_tag(path: Path) -> str:
    m = _FOLD_RE.search(path.name)
    return m.group(1).lower() if m else ""


def _parse_allowed_folds(allowed_folds: Sequence[str | int] | str | None) -> set[str] | None:
    if allowed_folds is None:
        return None
    if isinstance(allowed_folds, str):
        toks = [t.strip().lower() for t in allowed_folds.split(",") if t.strip()]
        return set(toks) if toks else None
    toks = [str(t).strip().lower() for t in allowed_folds if str(t).strip()]
    return set(toks) if toks else None


def _dedup_fold_paths(paths: Sequence[Path], allowed_folds: Sequence[str | int] | str | None = None) -> list[Path]:
    allow = _parse_allowed_folds(allowed_folds)
    clean = [
        p for p in paths
        if p.is_file() and not any(bad in p.name.lower() for bad in ("_last", "dry", "tmp"))
    ]
    by_tag: dict[str, list[Path]] = {}
    for p in sorted(clean):
        tag = _extract_fold_tag(p) or p.name
        if allow is not None and tag not in allow:
            continue
        by_tag.setdefault(tag, []).append(p)

    def _pri(p: Path) -> tuple[int, int, str]:
        nm = p.name.lower()
        return (1 if "_best" in nm else 0, 0 if "fp16" in nm else 1, nm)

    return [sorted(by_tag[t], key=_pri)[0] for t in sorted(by_tag.keys())]


# ===========================================================================
# 1. Stage-5 v6 Feature Schema (`167f = 115f Stage-5 v5 + 52f VER23 411k/Phys/Net`)
# ===========================================================================
# NOTE: Every signal column name matches the exact `s5v6_*_{aug2k,eval1059}.parquet` column 1-to-1!
# Because FPNet-v7-411k, DreaMS-v4-411k, and FPNet-v9-411k are trained on 100% REAL spectra (0% synthetic),
# `logit_cos` outperforms `prob_cos` by +6..+10 MRR points across every panel -> include BOTH prob_cos & logit_cos!
STAGE5_V6_EXTRA_COLS: tuple[str, ...] = (
    # FPNet-v7-411k (8f: prob_cos + logit_cos)
    "v7_411k_prob_cos",
    "v7_411k_z_prob",
    "v7_411k_wf_z_prob",
    "v7_411k_delta_prob_top1",
    "v7_411k_logit_cos",
    "v7_411k_z_logit",
    "v7_411k_wf_z_logit",
    "v7_411k_delta_logit_top1",
    # DreaMS-v4-411k (8f: prob_cos + logit_cos)
    "dm4_411k_prob_cos",
    "dm4_411k_z_prob",
    "dm4_411k_wf_z_prob",
    "dm4_411k_delta_prob_top1",
    "dm4_411k_logit_cos",
    "dm4_411k_z_logit",
    "dm4_411k_wf_z_logit",
    "dm4_411k_delta_logit_top1",
    # FPNet-v9-411k (8f: prob_cos + logit_cos; gracefully NaN until v9 5f completes!)
    "v9_411k_prob_cos",
    "v9_411k_z_prob",
    "v9_411k_wf_z_prob",
    "v9_411k_delta_prob_top1",
    "v9_411k_logit_cos",
    "v9_411k_z_logit",
    "v9_411k_wf_z_logit",
    "v9_411k_delta_logit_top1",
    # SpecPred-GINE-411k Forward 2D-Graph -> MS/MS block (6f)
    "spg_wcos",
    "spg_scos",
    "spg_ent",
    "spg_z",
    "spg_wf_z",
    "spg_delta_top1",
    # CrossModal-GINE-CutAttn Peak-to-Atom block (5f)
    "cmg_bi",
    "cmg_cut",
    "cmg_z",
    "cmg_cut_z",
    "cmg_wf_z",
    # CrossModalPeakTFv1 Dual-Tower InfoNCE block (4f)
    "cmp_cos",
    "cmp_z",
    "cmp_wf_z",
    "cmp_delta_top1",
    # MAGMA-v2 Pure Physics block (8f)
    "magma_composite",
    "magma_comp_zn",
    "magma_comp_wf_zn",
    "magma_bde_score",
    "magma_1cut_labile_int",
    "magma_absent_labile_rate",
    "magma_adduct_feas",
    "magma_ce_bde_slope",
    # FlashAnalogNetwork Candidate-Pool Consensus block (4f)
    "net_consensus_tan",
    "net_enz_consensus_tan",
    "net_z",
    "net_wf_z",
    # Coverage indicator (1f) -> 8+8+8+6+5+4+8+4+1 = 52f!
    "has_v6_411k_cov",
)
assert len(STAGE5_V6_EXTRA_COLS) == 52

S5V6_FAMILY_PREFIXES: dict[str, str] = {
    "fpnet_v7_411k": "s5v6_fpnet_v7_411k",
    "dreams_v4_411k": "s5v6_dreams_v4_411k",
    "fpnet_v9_411k": "s5v6_fpnet_v9_411k",
    "specpred_gine_411k": "s5v6_specpred_gine_411k",
    "crossmodal_gine_411k": "s5v6_crossmodal_gine_411k",
    "crossmodal_peaktf_411k": "s5v6_crossmodal_peaktf_411k",
    "magma_v2_physics": "s5v6_magma_v2_physics",
    "flash_analog_net": "s5v6_flash_analog_net",
}

S5V6_COL_TO_PARQUET: dict[str, tuple[str, str]] = {
    **{c: ("fpnet_v7_411k", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("v7_411k_")},
    **{c: ("dreams_v4_411k", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("dm4_411k_")},
    **{c: ("fpnet_v9_411k", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("v9_411k_")},
    **{c: ("specpred_gine_411k", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("spg_")},
    **{c: ("crossmodal_gine_411k", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("cmg_")},
    **{c: ("crossmodal_peaktf_411k", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("cmp_")},
    **{c: ("magma_v2_physics", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("magma_")},
    **{c: ("flash_analog_net", c) for c in STAGE5_V6_EXTRA_COLS if c.startswith("net_")},
}

S5V6_NEURAL_411K_COLS: tuple[str, ...] = tuple(
    c for c in STAGE5_V6_EXTRA_COLS
    if c.startswith(("v7_411k_", "dm4_411k_", "v9_411k_", "spg_", "cmg_", "cmp_"))
)
S5V6_PHYS_NET_COLS: tuple[str, ...] = tuple(
    c for c in STAGE5_V6_EXTRA_COLS
    if c.startswith(("magma_", "net_"))
)


def extract_s5v6_block_from_parquets(
    dfs_by_family: dict[str, Any],
    n_rows: int,
    *,
    extra_cols: Sequence[str] = STAGE5_V6_EXTRA_COLS,
) -> np.ndarray:
    """Assemble exact `[n_rows, len(extra_cols)]` Stage-5 v6 block from modular `s5v6_*` OOF DataFrames!

    Strictly respects each family DataFrame's `oof_mask` column (rows where `oof_mask == False` are
    forced to `NaN` — zero leak!). Missing optional families cleanly stay `NaN`.
    """
    M = np.full((n_rows, len(extra_cols)), np.nan, dtype=np.float32)
    any_row_cov = np.zeros(n_rows, dtype=np.bool_)

    for j, cname in enumerate(extra_cols):
        if cname == "has_v6_411k_cov":
            continue
        spec = S5V6_COL_TO_PARQUET.get(cname)
        if spec is None:
            continue
        fam, pq_col = spec
        df = dfs_by_family.get(fam)
        if df is None or pq_col not in df.columns:
            continue
        vals = df[pq_col].to_numpy(dtype=np.float32, copy=True)
        if len(vals) != n_rows:
            raise ValueError(f"Row mismatch for {fam}.{pq_col}: {len(vals)} != {n_rows}")
        if "oof_mask" in df.columns:
            mask = df["oof_mask"].to_numpy(dtype=np.bool_)
            vals = np.where(mask, vals, np.nan).astype(np.float32)
        M[:, j] = vals
        any_row_cov |= np.isfinite(vals)

    for j, cname in enumerate(extra_cols):
        if cname == "has_v6_411k_cov":
            M[:, j] = any_row_cov.astype(np.float32)
    return M


# ===========================================================================
# 2. Clean-Room VER23 Default `_WEIGHTS_OVERRIDE` & Dataset Manifest
# ===========================================================================
VER23_CLEANROOM_WEIGHTS_OVERRIDE: dict[str, object] = {
    # --- All VER21a Live-Proven Poison Purges ---
    "extlib_hard_tau": 0.94,               # Fixes -0.020 false-positive ExtLib steals (VER20 was 0.85)
    "w_glt2_post_wf": 0.0,                 # Fixes -0.017 GLACIER-T v2 post-ranker R1 poison (VER20 was 0.15)
    "stage10a_v30_tau_r1": 0.85,           # Stops PubChem R1 flooding (VER20 was 0.45)
    "stage10a_v30_tau_agg": 0.35,          # Stops PubChem slot flooding (VER20 was 0.05)
    "duel_require_dual_sim_r1": 1.0,       # Safety guard (even though Stage 10C is dropped in pure MIT!)
    "w_spec_cand": 0.08,                   # Restores zero-leak SpecCandNet-v2
    "w_fr_clean_with_sim": 0.25,           # Restores zero-leak FRNetClean
    "stage4d_use_formula_cf": 1.0,         # Activates already-scored FormulaCF in Stage 4D
    # --- VER21b 44.4M Clean-Room MIT Virtual NP Compact (Stage 10D, hardened 9h-safe throughput!) ---
    "use_virtual_np_tier": 1.0,
    "virtual_np_max_raw_pre_fp": 1024,
    "virtual_np_top_k_keep": 128,
    "virtual_np_k_max": 1,
    "virtual_np_lock_top_k": 1,
    "virtual_np_allow_r1_override": 1.0,
    "virtual_np_c1_margin": 1.50,
    "virtual_np_c_margin": 1.00,
    "virtual_np_min_npar_r1": 2,
    "virtual_np_strategy": "notrestpos",
    "virtual_np_fill_slot_lo": 3,
    "virtual_np_fill_slot_hi": 8,
    "virtual_np_min_vt_z_fill": 0.0,
    # --- VER23 All Six 411k Foundation Families ON (exact backfill_stage5_v6_local view weights!) ---
    "use_fpnet_v9": 1.0,                   # Slot A: 5f FPNet-v7-411k (FPNetV7MultiSpec, norm=0.60/unk=0.40)
    "w_fpnet_v9": 1.50,
    "fpnet_v9_w_norm": 0.60,
    "fpnet_v9_w_unk": 0.40,
    "stage4d_w_v9_logit": 2.00,
    "stage4d_v9_in_pa_cos": 1.0,
    "alpha_v9_in_v8m": 0.0,                # Cleanly separated in Stage-5 v6 (no aliasing into v8m!)
    "use_fpnet_v9_peaktf": 1.0,            # Slot B: 5f FPNet-v9-411k (FPNetV9PeakTF, norm=0.50/unk=0.50)
    "w_fpnet_v9_peaktf": 1.25,
    "fpnet_v9_peaktf_w_norm": 0.50,
    "fpnet_v9_peaktf_w_unk": 0.50,
    "use_dreams_v4_411k": 1.0,             # 5f DreaMS-v4-411k (unk_ce=0.40, neg_shift=+2H)
    "w_dreams_v4_411k": 1.50,
    "use_crossmodal_peaktf": 1.0,          # 5f CrossModalPeakTFv1 (alpha_fp=0.0, norm=0.50/unk=0.50)
    "use_crossmodal_gine": 1.0,            # 5f CrossModal-GINE-CutAttn (cut_w=1.0, norm=0.50/unk=0.50)
    "crossmodal_gine_w": 0.75,
    "crossmodal_gine_cut_w": 1.0,
    "crossmodal_w_norm": 0.50,
    "crossmodal_w_unk": 0.50,
    "crossmodal_gine_w_norm": 0.50,
    "crossmodal_gine_w_unk": 0.50,
    "use_specpred_gine": 1.0,              # NEW Stage 6L: 5f SpecPred-GINE-411k (norm=0.50/unk=0.50)
    "specpred_gine_w_norm": 0.50,
    "specpred_gine_w_unk": 0.50,
    # --- VER23 Pure Physics + Unsupervised Test-Set Networking ---
    "use_magma_v2": 1.0,                   # NEW Stage 6F-3: 18f pure-physics MAGMA-v2
    "use_flash_analog_net": 1.0,           # NEW Stage 6M: Unsupervised candidate-pool consensus networking
    "flash_testnet_min_sim": 0.55,
    "flash_testnet_min_matched": 3,
    # --- VER23 Brand-New Stage-5 v6 (155f Joint Ranker) ---
    "use_stage5_v6": 1.0,
    "stage5_v6_dir_name": "stage5_v6_full",
    "use_stage5_v5": 1.0,                  # Graceful automatic fallback if stage5_v6 bundle not staged yet
    "stage5_v5_dir_name": "stage5_v5_hybrid_b",
    # --- VER21a/b/c Core Production Overrides (Single Source of Truth for Local & Kaggle!) ---
    "anchor_close_loophole": 1.0,
    "anchor_never_skip_pubchem_physics": 1.0,
    "anchor_t2_glt_override_margin": 0.05,
    "anchor_t2_lock_slots": "lock12_246810",
    "c3_judge_version": "v3_no_atlas",
    "e2_ortho_dir_name": "e2_ortho_lgb",
    "e2_ortho_fusion_type": "rrf_r1lock",  # Never lets legacy 62f E2 override 167f 8-family Stage-5 v6 R1!
    "enable_hc1_protect": 1.0,
    "extlib_agree_tau": 0.99,
    "extlib_t2_override_cos_cap": 0.96,
    "extlib_t2_override_p_r1": 0.45,
    "extlib_v2_glt_veto_cos_cap": 0.92,
    "extlib_v2_soft_mode": "none",
    "extlib_v2_soft_slope": 0.0,
    "npx_e180x_allow_e180x_r1_demote": 1.0,
    "npx_e180x_allow_r1_swap": 1.0,
    "post_sim_after_e2": 0.0,
    "stage10a_agg_slots_mode": "safe_13579",
    "stage10a_version": "v30",
    "stage1a_min_da": 0.01,
    "stage4d_w_npx_t2": 0.2,
    "stage5_s_param_blend": 0.0,           # Pure Stage-5 v6 (no 30% legacy s_param dilution!)
    "stage5_s_param_blend_hard": 0.0,
    "stage9_use_v2_sim_veto": 1.0,
    "stage9_v2_veto_margin": 0.1,
    "use_cond_freeze": 1.0,
    "use_mass_lead": 1.0,
    "w_fr_clean_no_sim": 0.45,
    "w_icet2_post_wf": 0.0,
    "w_megx_prior": 0.25,
    "w_post_pop_pure": 0.10,
    "crossmodal_t1_rrf_with_s5v6": 0.0,    # Avoid Stage 7I double-counting CrossModal on top of Stage-5 v6!
    # --- Pure MIT Clean-Room Guarantees ---
    "use_fs_fp5": 0.0,
    "use_e2_ortho_fusion": 1.0,
    "use_aprior_v2": 1.0,
    "use_atlas_dict512": 1.0,
    "use_extlib_v2": 1.0,
    "use_megx_prior": 1.0,
    "use_npx_e180x": 1.0,
    "quarantine_e180x_synthetics": 1.0,
}

VER23_PURE_MIT_DATASETS: tuple[str, ...] = (
    "keithtyser/casmi26-v2-sovereign-wheel",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "ahmedberatozer/casmi26-glacier",
    "ahmedberatozer/casmi26-iceberg",
    "xhhuang/casmi26-frigid-clean-src",
    "metric/rdkit-2026-3-3-wheel",
    "shishiradhikari11/casmi-rdkit2025-cp313",
    "keithtyser/casmi26-v2-iceberg-atlas-dict512-v30",
    "keithtyser/casmi26-v2-virtual-np-compact",
    "keithtyser/casmi26-v2-dreams-v4-411k",
    "keithtyser/casmi26-v2-dreams-v4-411k-part2",
    "keithtyser/casmi26-v2-dreams-v4-411k-f4",
    "keithtyser/casmi26-v2-fpnet-v9-411k-5f",
)


# ===========================================================================
# 3. Asset Discovery & Calibrated Stage-10D Probability Averaging
# ===========================================================================
def discover_ver23_411k_assets(
    bundle_dir: Path | str,
    *,
    external_roots: Sequence[Path | str] = (),
    w_cfg: dict[str, Any] | None = None,
    allowed_folds: Sequence[str | int] | str | None = None,
) -> Ver23AssetPaths:
    """Discover all 6 clean-room 411k model families honoring explicit dir & strict `allowed_folds` overrides."""
    cfg = w_cfg or {}
    roots = [Path(r) for r in ([bundle_dir] + list(external_roots)) if r and Path(r).exists()]
    if allowed_folds is not None and str(allowed_folds).strip() != "":
        allowed: Sequence[str | int] | str | None = allowed_folds
    else:
        allowed = str(cfg.get("ver23_allowed_folds", "") or "").strip() or "0,1,2,3,4"
    exp = {
        "fpnet_v7_411k": str(cfg.get("fpnet_v9_dir", "") or "").strip(),
        "fpnet_v9_411k": str(cfg.get("fpnet_v9_peaktf_dir", "") or "").strip(),
        "dreams_v4_411k": str(cfg.get("dreams_v4_dir", "") or "").strip(),
        "specpred_gine_411k": str(cfg.get("specpred_gine_dir", "") or "").strip(),
        "crossmodal_gine_411k": str(cfg.get("crossmodal_gine_dir", "") or "").strip(),
        "crossmodal_peaktf_411k": str(cfg.get("crossmodal_peaktf_dir", "") or "").strip(),
    }

    _PRUNE_SUBSTRS = (
        "pubchem-popularity-prior",
        "iceberg-atlas",
        "virtual-np",
        "casmi26-glacier",
        "casmi26-iceberg",
        "training_pack",
        "spectral_lib",
        "rdkit",
        "enveda-casmi26",
        "frigid",
        "ice_py_site",
        "__pycache__",
        ".git",
    )

    def _walk_candidate_dirs(root_dir: Path, max_depth: int = 5) -> list[Path]:
        import os

        out_dirs: list[Path] = []
        if not root_dir.is_dir():
            return out_dirs
        base_depth = len(root_dir.resolve().parts)
        for cur, subdirs, _ in os.walk(root_dir, followlinks=True):
            cur_p = Path(cur)
            out_dirs.append(cur_p)
            depth = len(cur_p.resolve().parts) - base_depth
            if depth >= max_depth:
                subdirs[:] = []
                continue
            subdirs[:] = sorted(
                d for d in subdirs
                if not any(pr in d.lower() for pr in _PRUNE_SUBSTRS)
            )
        return out_dirs

    all_cand_dirs: list[Path] = []
    for r in roots:
        all_cand_dirs.extend(_walk_candidate_dirs(r, max_depth=5))

    def _collect(key: str, patterns: Sequence[str], dir_hints: Sequence[str], exclude_hints: Sequence[str] = ()) -> list[Path]:
        found: list[Path] = []
        if exp.get(key):
            ep = Path(exp[key])
            if ep.is_file():
                found.append(ep)
            elif ep.is_dir():
                for pat in patterns:
                    found.extend(ep.rglob(pat))
            return _dedup_fold_paths(found, allowed_folds=allowed)

        for d in all_cand_dirs:
            low_p = str(d).lower().replace("\\", "/")
            if dir_hints and not any(h in low_p for h in dir_hints):
                continue
            if exclude_hints and any(eh in low_p for eh in exclude_hints):
                continue
            for pat in patterns:
                found.extend(d.glob(pat))
        return _dedup_fold_paths(found, allowed_folds=allowed)

    assets = Ver23AssetPaths()
    for d in all_cand_dirs:
        h = d / "fp_bits.npy"
        if h.is_file():
            try:
                if len(np.load(h)) == N_FP_BITS:
                    assets.fp_bits_path = h
                    break
            except Exception:
                continue

    assets.fpnet_v7_411k = _collect(
        "fpnet_v7_411k",
        patterns=("fpnet_v7_411k_fold*.pt",),
        dir_hints=("fpnet_v9", "fpnet_v7_411k", "sovereign-wheel", "411k"),
    )
    assets.fpnet_v9_411k = _collect(
        "fpnet_v9_411k",
        patterns=("fpnet_v9_411k_fold*.pt",),
        dir_hints=("fpnet-v9-411k", "fpnet_v9_411k", "models_fpnet_v9_peaktf", "fpnet_v9"),
    )
    assets.dreams_v4_411k = _collect(
        "dreams_v4_411k",
        patterns=("dreams_fp_v2_fold*.pt", "dreams_v4_411k_fold*.pt"),
        dir_hints=("dreams-v4-411k", "dreams_v4_411k", "dreams_v4"),
        exclude_hints=("models_dreams/dreams_fp_v2", "models_pillar_a_dm3"),
    )
    assets.specpred_gine_411k = _collect(
        "specpred_gine_411k",
        patterns=("specpred_gine*.pt",),
        dir_hints=("specpred", "gine"),
        exclude_hints=("crossmodal_gine",),
    )
    assets.crossmodal_gine_411k = _collect(
        "crossmodal_gine_411k",
        patterns=("crossmodal_gine_cutattn_*.pt",),
        dir_hints=("crossmodal_gine", "crossmodal-gine", "gine_cutattn", "gine-cutattn"),
    )
    assets.crossmodal_peaktf_411k = _collect(
        "crossmodal_peaktf_411k",
        patterns=("crossmodal_peaktf_v1_*.pt",),
        dir_hints=("crossmodal_peaktf", "crossmodal-peaktf", "peaktf"),
    )
    return assets


def score_fpnet_v9_peaktf_one_fold_at_a_time(
    ckpt_paths: Sequence[Path],
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    *,
    device: str = "cpu",
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `FPNet-v9-411k` (`FPNetV9PeakTF`) strictly 1 fold on GPU at a time (`< 0.8 GB` VRAM!)."""
    import torch
    try:
        from .fpnet_v9_infer import load_fpnet_v9_model, predict_fpnet_v9_batch
    except ImportError:
        from casmi_v2.fpnet_v9_infer import load_fpnet_v9_model, predict_fpnet_v9_batch

    n_mols = len(mol_specs)
    if not ckpt_paths or n_mols == 0:
        return np.zeros((n_mols, N_FP_BITS), dtype=np.float32), np.zeros((n_mols, 10), dtype=np.float32)

    z_acc = np.zeros((n_mols, N_FP_BITS), dtype=np.float64)
    el_acc = np.zeros((n_mols, 10), dtype=np.float64)
    inv_f = 1.0 / float(len(ckpt_paths))
    for cp in ckpt_paths:
        mdl = load_fpnet_v9_model(cp, device=device)
        _, z_f, el_f = predict_fpnet_v9_batch(
            [mdl],
            mol_specs,
            device=device,
            w_norm=w_norm,
            w_unk=w_unk,
            max_acqs=max_acqs,
            max_peaks=96,
            batch_size=batch_size,
            use_amp=(str(device).startswith("cuda")),
        )
        z_acc += z_f.astype(np.float64) * inv_f
        el_acc += el_f.astype(np.float64) * inv_f
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return z_acc.astype(np.float32), el_acc.astype(np.float32)


def score_stage4b_fpnet_v9_peaktf(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Drop-in Stage 4B-6b wrapper for 5-fold `FPNet-v9-411k` PeakTF (1 fold on GPU at a time, `<0.8 GB` VRAM)."""
    t0 = time.time()
    z_out, el_out = score_fpnet_v9_peaktf_one_fold_at_a_time(
        ckpt_paths,
        mol_specs,
        device=device,
        w_norm=w_norm,
        w_unk=w_unk,
        max_acqs=max_acqs,
        batch_size=batch_size,
    )
    return z_out, el_out, {"n_folds": len(ckpt_paths), "elapsed_sec": round(time.time() - t0, 2)}


def score_stage4b_dreams_v4_411k(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    batch_size: int = 64,
    unk_ce_alpha: float = 0.40,
    neg_shift: bool = True,
    include_merged: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Drop-in Stage 4B-6c wrapper for 5-fold `DreaMS-v4-411k` (sequential 1 fold at a time, `~1.6 GB` VRAM!)."""
    import torch
    try:
        from .e2_fp6930_engine import score_dreams_v2_logits
    except ImportError:
        from casmi_v2.e2_fp6930_engine import score_dreams_v2_logits

    t0 = time.time()
    n_mols = len(mol_specs)
    if not ckpt_paths or n_mols == 0:
        return (
            np.zeros((n_mols, N_FP_BITS), dtype=np.float32),
            np.zeros((n_mols, 10), dtype=np.float32),
            {"n_folds": 0, "elapsed_sec": 0.0},
        )
    z_acc = np.zeros((n_mols, N_FP_BITS), dtype=np.float64)
    el_acc = np.zeros((n_mols, 10), dtype=np.float64)
    inv_f = 1.0 / float(len(ckpt_paths))
    for cp in ckpt_paths:
        z_f, el_f = score_dreams_v2_logits(
            mol_specs,
            [cp],
            device=device,
            batch_size=batch_size,
            unk_ce_alpha=unk_ce_alpha,
            neg_shift=neg_shift,
            include_merged=include_merged,
        )
        z_acc += np.asarray(z_f, dtype=np.float64) * inv_f
        el_acc += np.asarray(el_f, dtype=np.float64) * inv_f
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return (
        z_acc.astype(np.float32),
        el_acc.astype(np.float32),
        {"n_folds": len(ckpt_paths), "elapsed_sec": round(time.time() - t0, 2)},
    )


def build_stage10d_411k_fp_probs(
    weighted_logit_banks: Sequence[tuple[np.ndarray | None, float]],
    n_mols: int,
    *,
    n_bits: int = N_FP_BITS,
) -> list[np.ndarray | None]:
    """Calibrated probability-averaged `[10226]` query FPs for Stage 10D Virtual NP.

    Averages `sigmoid(clip(z_k, -20, 20))` rather than raw logits so temperature-calibrated
    `FPNet-v9-411k` (`bit_log_temp`), `FPNet-v7-411k`, and `DreaMS-v4-411k` fuse cleanly with
    zero scale distortion!
    """
    out: list[np.ndarray | None] = []
    for mi in range(n_mols):
        p_num = np.zeros(n_bits, dtype=np.float64)
        w_den = 0.0
        for bank, w in weighted_logit_banks:
            if bank is None or float(w) <= 0.0 or mi >= len(bank):
                continue
            z = np.asarray(bank[mi], dtype=np.float64)
            if z.shape != (n_bits,) or not np.isfinite(z).all() or float(np.std(z)) <= 1e-6:
                continue
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            p_num += float(w) * p
            w_den += float(w)
        if w_den > 0.0:
            out.append((p_num / w_den).astype(np.float32))
        else:
            out.append(None)
    return out


# ===========================================================================
# 4. Drop-In Stage 6F-3 (`MAGMA-v2`), Stage 6L (`SpecPred-GINE`), Stage 6M (`FlashAnalogNetwork`)
# ===========================================================================
def score_stage6f3_magma_v2(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    *,
    workers: int = 1,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Drop-in Stage 6F-3: Pure-physics 18-dim `MAGMA-v2` scorer (CPU/Numba, 0 VRAM)."""
    try:
        from .magma_v2_physics import MagmaV2PhysicsEngine
    except ImportError:
        from magma_v2_physics import MagmaV2PhysicsEngine

    t0 = time.time()
    n_mols = len(mol_specs)
    out: list[dict[str, np.ndarray]] = [{} for _ in range(n_mols)]
    eng = MagmaV2PhysicsEngine()
    n_scored = 0
    for mi in range(n_mols):
        if not mol_specs[mi] or not mol_cand_smis[mi]:
            continue
        uniq = list(dict.fromkeys(s for s in mol_cand_smis[mi] if s))
        if not uniq:
            continue
        mat = eng.score_candidates_batch(mol_specs[mi], uniq)
        out[mi] = {s: mat[j] for j, s in enumerate(uniq)}
        n_scored += 1
    return out, {"n_magma_v2_mols": n_scored, "workers": int(workers), "elapsed_sec": round(time.time() - t0, 2)}


def score_stage6l_specpred_gine(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    workers: int = 4,
) -> tuple[list[dict[str, float]], list[dict[str, float]], list[dict[str, float]], dict[str, Any]]:
    """Drop-in Stage 6L: 5-fold `SpecPred-GINE-411k` (Pos+Neg forward 2D-graph -> MS/MS, `<500 MB` T4 VRAM)."""
    import torch
    try:
        from .specpred_gine_infer import load_specpred_gine_model, score_specpred_gine_batch
    except ImportError:
        from casmi_v2.specpred_gine_infer import load_specpred_gine_model, score_specpred_gine_batch

    t0 = time.time()
    n_mols = len(mol_specs)
    w_acc: list[dict[str, float]] = [{} for _ in range(n_mols)]
    s_acc: list[dict[str, float]] = [{} for _ in range(n_mols)]
    e_acc: list[dict[str, float]] = [{} for _ in range(n_mols)]
    if not ckpt_paths or n_mols == 0:
        return w_acc, s_acc, e_acc, {"n_models": 0, "n_spg_mols": 0, "elapsed_sec": 0.0}

    g_cache: dict[str, Any] = {}
    n_f = float(len(ckpt_paths))
    for cp in ckpt_paths:
        mdl = load_specpred_gine_model(cp, device=device)
        wc, sc, es = score_specpred_gine_batch(
            [mdl],
            mol_specs,
            mol_cand_smis,
            device=device,
            w_norm=w_norm,
            w_unk=w_unk,
            max_acqs=max_acqs,
            workers=workers,
            graph_cache=g_cache,
        )
        for mi in range(n_mols):
            for smi, val in wc[mi].items():
                w_acc[mi][smi] = w_acc[mi].get(smi, 0.0) + val / n_f
                s_acc[mi][smi] = s_acc[mi].get(smi, 0.0) + sc[mi].get(smi, 0.0) / n_f
                e_acc[mi][smi] = e_acc[mi].get(smi, 0.0) + es[mi].get(smi, 0.0) / n_f
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    n_spg_mols = sum(1 for x in w_acc if x)
    return w_acc, s_acc, e_acc, {
        "n_models": len(ckpt_paths),
        "n_spg_mols": n_spg_mols,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def score_stage6m_flash_analog_network(
    mol_ids: Sequence[str],
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    mol_cand_vks: Sequence[Sequence[str]] | None = None,
    *,
    min_sim: float = 0.55,
    min_matched: int = 3,
    top_k_neighbors: int = 8,
) -> tuple[list[dict[str, float]], list[dict[str, float]], dict[str, Any]]:
    """Drop-in Stage 6M: Candidate-Pool Consensus Test-Set Molecular Networking (`< 2s` CPU, 0 VRAM).

    Bit-exact match to `backfill_stage5_v6_local._compute_cohort_flash_net`:
      - Connects batch molecules via shifted-entropy similarity (`min_sim=0.55, min_matched=3, top_k=8`).
      - For each query candidate `c` and each neighbor molecule `j` (weight `w = sim^2`), takes the
        max Morgan-2048 Tanimoto over ALL candidates of neighbor `j` (excluding identical `v13_key` on
        same-mass isomer edges `bt_i == 0`), producing `net_consensus_tan` (`tn_st_out`) and enzymatic
        formula-verified `net_enz_consensus_tan` (`tn_bt_out`) where `e10_n + delta_e == e10_q`!
    Returns `(testnet_sim_tan_mol, testnet_bt_match_mol, telemetry)`.
    """
    try:
        from .flash_analog_network import _BT_E10, build_test_set_molecular_network, smiles_to_morgan_fp
    except ImportError:
        from flash_analog_network import _BT_E10, build_test_set_molecular_network, smiles_to_morgan_fp
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    n_mols = len(mol_ids)
    tn_st_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    tn_bt_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    if n_mols < 2:
        return tn_st_out, tn_bt_out, {"n_testnet_mols": 0, "n_total_edges": 0, "elapsed_sec": 0.0}

    mids_s = [str(m) for m in mol_ids]
    edges = build_test_set_molecular_network(
        mids_s,
        mol_specs,
        min_sim=min_sim,
        min_matched=min_matched,
        top_k_neighbors=top_k_neighbors,
    )
    mid_to_i = {m: i for i, m in enumerate(mids_s)}

    fp_cache: dict[str, Any] = {}
    e10_cache: dict[str, np.ndarray] = {}
    vk_cache: dict[str, str] = {}

    def _get_smi_info(smi: str, vk_hint: str = "") -> tuple[Any, np.ndarray, str]:
        if smi not in fp_cache:
            fp_cache[smi] = smiles_to_morgan_fp(smi)
            mol = Chem.MolFromSmiles(smi) if smi else None
            arr = np.zeros(10, dtype=np.int32)
            ik = vk_hint
            if mol is not None:
                for sym, cnt_s in _FORM_TOK_RE.findall(rdMolDescriptors.CalcMolFormula(mol)):
                    ei = _ELEM10_MAP.get(sym)
                    if ei is not None:
                        arr[ei] += int(cnt_s) if cnt_s else 1
                if not ik:
                    try:
                        Chem.RemoveStereochemistry(mol)
                        ik = (Chem.MolToInchiKey(mol) or "")[:14].upper()
                    except Exception:
                        ik = ""
            e10_cache[smi] = arr
            vk_cache[smi] = ik
        return fp_cache[smi], e10_cache[smi], (vk_hint or vk_cache[smi])

    # Pre-cache valid neighbor candidate FPs + v13_keys + elem10 matrices
    nbr_cache: list[tuple[list[Any], list[str], np.ndarray]] = []
    for mi in range(n_mols):
        smis_m = list(mol_cand_smis[mi])
        vks_m = list(mol_cand_vks[mi]) if (mol_cand_vks is not None and len(mol_cand_vks[mi]) == len(smis_m)) else [""] * len(smis_m)
        v_fps, v_vks, v_e10 = [], [], []
        for s, vk in zip(smis_m, vks_m):
            if not s:
                continue
            fp, e10, vk_r = _get_smi_info(s, vk)
            if fp is not None:
                v_fps.append(fp)
                v_vks.append(vk_r)
                v_e10.append(e10)
        e10_arr = np.asarray(v_e10, dtype=np.int32) if v_e10 else np.zeros((0, 10), dtype=np.int32)
        nbr_cache.append((v_fps, v_vks, e10_arr))

    for mi, mid in enumerate(mids_s):
        nbrs = edges.get(mid, ())
        if not nbrs or not mol_cand_smis[mi]:
            continue
        smis_q = list(dict.fromkeys(s for s in mol_cand_smis[mi] if s))
        vks_hint = {}
        if mol_cand_vks is not None and len(mol_cand_vks[mi]) == len(mol_cand_smis[mi]):
            for s, vk in zip(mol_cand_smis[mi], mol_cand_vks[mi]):
                if s and s not in vks_hint:
                    vks_hint[s] = str(vk)

        nc = len(smis_q)
        sc_all = np.zeros(nc, dtype=np.float64)
        sc_enz = np.zeros(nc, dtype=np.float64)
        w_all = 0.0
        w_enz = 0.0
        q_infos = [_get_smi_info(s, vks_hint.get(s, "")) for s in smis_q]

        for nb_mid, sim, _dm, bt_i, bt_s in nbrs:
            ni = mid_to_i[nb_mid]
            fps_n, vks_n, e10_n = nbr_cache[ni]
            if not fps_n:
                continue
            w = float(sim) * float(sim)
            w_all += w
            is_enz = int(bt_i) > 0
            if is_enz:
                w_enz += w
                delta_e = int(bt_s) * _BT_E10[int(bt_i)].astype(np.int32)

            for ci in range(nc):
                cfp, ce10, cvk = q_infos[ci]
                if cfp is None:
                    continue
                tans = np.array(DataStructs.BulkTanimotoSimilarity(cfp, fps_n), dtype=np.float64)
                if int(bt_i) == 0 and cvk:
                    for jj, vn in enumerate(vks_n):
                        if vn == cvk:
                            tans[jj] = -1.0
                mt = float(np.max(tans))
                if mt > 0.0:
                    sc_all[ci] += w * mt
                if is_enz:
                    ok_f = np.all(e10_n + delta_e[None, :] == ce10[None, :], axis=1)
                    if ok_f.any():
                        mt_e = float(np.max(tans[ok_f]))
                        if mt_e > 0.0:
                            sc_enz[ci] += w * mt_e

        if w_all > 0.0:
            sc_all /= w_all
        if w_enz > 0.0:
            sc_enz /= w_enz

        for ci, s in enumerate(smis_q):
            tn_st_out[mi][s] = float(sc_all[ci])
            tn_bt_out[mi][s] = float(sc_enz[ci])

    return tn_st_out, tn_bt_out, {
        "n_testnet_mols": len(edges),
        "n_total_edges": sum(len(v) for v in edges.values()),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ===========================================================================
# 5. Stage-5 v6 Bit-Exact Feature Appender (`115f v5 -> 167f v6`) & Production Loader
# ===========================================================================
_FP_8F_SUBCOLS: tuple[str, ...] = (
    "prob_cos",
    "z_prob",
    "wf_z_prob",
    "delta_prob_top1",
    "logit_cos",
    "z_logit",
    "wf_z_logit",
    "delta_logit_top1",
)


def _compute_fp_8f(
    fp_bits_f32: np.ndarray | None,
    z_vec: np.ndarray | None,
    forms: Sequence[str],
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Exact 8-col `(prob_cos/z/wf_z/delta_top1 + logit_cos/z/wf_z/delta_top1)` matching `backfill_stage5_v6_local.py`."""
    n = len(forms)
    if n == 0:
        e0 = np.empty(0, dtype=np.float32)
        return {k: e0 for k in _FP_8F_SUBCOLS}
    if fp_bits_f32 is None or z_vec is None or len(fp_bits_f32) != n or float(np.std(z_vec)) <= 1e-6:
        nan_a = np.full(n, np.nan, dtype=np.float32)
        return {k: nan_a.copy() for k in _FP_8F_SUBCOLS}

    zf = np.asarray(z_vec, dtype=np.float32)
    z_u = (zf / max(float(np.linalg.norm(zf)), 1e-6)).astype(np.float32)
    p = (1.0 / (1.0 + np.exp(-np.clip(zf, -20.0, 20.0)))).astype(np.float32)
    p_u = (p / max(float(np.linalg.norm(p)), 1e-6)).astype(np.float32)

    bits = np.asarray(fp_bits_f32, dtype=np.float32)
    bl = np.sqrt(np.maximum(bits.sum(axis=1), 1.0)).astype(np.float32)
    ok = np.ones(n, dtype=np.bool_) if valid_mask is None else np.asarray(valid_mask, dtype=np.bool_)
    pcos = np.where(ok, (bits @ p_u) / np.maximum(bl, 1e-6), np.nan).astype(np.float32)
    lcos = np.where(ok, (bits @ z_u) / np.maximum(bl, 1e-6), np.nan).astype(np.float32)

    if int(np.isfinite(pcos).sum()) >= 2:
        zp = znorm(pcos)
        wf_zp = within_formula_znorm(pcos, forms)
        dp = delta_top1(pcos)
        zl = znorm(lcos)
        wf_zl = within_formula_znorm(lcos, forms)
        dl = delta_top1(lcos)
    else:
        z0 = np.zeros(n, dtype=np.float32)
        zp = wf_zp = dp = zl = wf_zl = dl = z0
    return {
        "prob_cos": pcos,
        "z_prob": zp,
        "wf_z_prob": wf_zp,
        "delta_prob_top1": dp,
        "logit_cos": lcos,
        "z_logit": zl,
        "wf_z_logit": wf_zl,
        "delta_logit_top1": dl,
    }


def append_stage5_v6_features(
    X5_v5: np.ndarray,
    forms: Sequence[str],
    *,
    extra_cols: Sequence[str] = STAGE5_V6_EXTRA_COLS,
    fp_bits_f32: np.ndarray | None = None,
    fp_valid_mask: np.ndarray | None = None,
    z_v7_411k: np.ndarray | None = None,
    z_dm4_411k: np.ndarray | None = None,
    z_v9_411k: np.ndarray | None = None,
    spg_wcos: np.ndarray | None = None,
    spg_scos: np.ndarray | None = None,
    spg_ent: np.ndarray | None = None,
    cmg_bi: np.ndarray | None = None,
    cmg_cut: np.ndarray | None = None,
    cmg_blend: np.ndarray | None = None,
    cmp_cos: np.ndarray | None = None,
    magma_v2_mat18: np.ndarray | None = None,
    fan_testnet_sim_tan: np.ndarray | None = None,
    fan_testnet_bt_match: np.ndarray | None = None,
    has_v6_411k_cov: float | None = None,
) -> np.ndarray:
    """Append exact 52f Stage-5 v6 block onto `X5_v5 (115f)` -> `167f` (100% bit-exact train <-> infer parity!)."""
    n = int(X5_v5.shape[0])
    nan_v = lambda: np.full(n, np.nan, dtype=np.float32)
    col_map: dict[str, np.ndarray] = {}

    # 1. Three 100%-real 411k 10,226-bit FP families (8f each: prob_cos + logit_cos!)
    for pfx, zv in (("v7_411k", z_v7_411k), ("dm4_411k", z_dm4_411k), ("v9_411k", z_v9_411k)):
        d8 = _compute_fp_8f(fp_bits_f32, zv, forms, valid_mask=fp_valid_mask)
        for sub, arr in d8.items():
            col_map[f"{pfx}_{sub}"] = arr

    # 2. SpecPred-GINE-411k (6f)
    if spg_wcos is not None and spg_scos is not None and spg_ent is not None and len(spg_wcos) == n:
        wc = np.asarray(spg_wcos, dtype=np.float32)
        sc = np.asarray(spg_scos, dtype=np.float32)
        en = np.asarray(spg_ent, dtype=np.float32)
        bl = (0.50 * wc + 0.25 * sc + 0.25 * en).astype(np.float32)
        col_map["spg_wcos"] = wc
        col_map["spg_scos"] = sc
        col_map["spg_ent"] = en
        col_map["spg_z"] = znorm(bl)
        col_map["spg_wf_z"] = within_formula_znorm(bl, forms)
        col_map["spg_delta_top1"] = delta_top1(bl)
    else:
        for k in ("spg_wcos", "spg_scos", "spg_ent", "spg_z", "spg_wf_z", "spg_delta_top1"):
            col_map[k] = nan_v()

    # 3. CrossModal-GINE-CutAttn (5f)
    if cmg_blend is not None and len(cmg_blend) == n:
        gb = np.asarray(cmg_blend, dtype=np.float32)
        gi = np.asarray(cmg_bi, dtype=np.float32) if cmg_bi is not None else nan_v()
        gc_a = np.asarray(cmg_cut, dtype=np.float32) if cmg_cut is not None else nan_v()
        col_map["cmg_bi"] = gi
        col_map["cmg_cut"] = gc_a
        col_map["cmg_z"] = znorm(gb)
        col_map["cmg_cut_z"] = znorm(gc_a)
        col_map["cmg_wf_z"] = within_formula_znorm(gb, forms)
    else:
        for k in ("cmg_bi", "cmg_cut", "cmg_z", "cmg_cut_z", "cmg_wf_z"):
            col_map[k] = nan_v()

    # 4. CrossModalPeakTFv1 (4f)
    if cmp_cos is not None and len(cmp_cos) == n and int(np.isfinite(cmp_cos).sum()) >= 1:
        pc = np.asarray(cmp_cos, dtype=np.float32)
        col_map["cmp_cos"] = pc
        col_map["cmp_z"] = znorm(pc)
        col_map["cmp_wf_z"] = within_formula_znorm(pc, forms)
        col_map["cmp_delta_top1"] = delta_top1(pc)
    else:
        for k in ("cmp_cos", "cmp_z", "cmp_wf_z", "cmp_delta_top1"):
            col_map[k] = nan_v()

    # 5. MAGMA-v2 Pure Physics (8f)
    if magma_v2_mat18 is not None and len(magma_v2_mat18) == n and magma_v2_mat18.shape[1] >= 18:
        mg = np.asarray(magma_v2_mat18, dtype=np.float32)
        comp = mg[:, 17]
        col_map["magma_composite"] = comp
        col_map["magma_comp_zn"] = znorm(comp)
        col_map["magma_comp_wf_zn"] = within_formula_znorm(comp, forms)
        col_map["magma_bde_score"] = mg[:, 3]
        col_map["magma_1cut_labile_int"] = mg[:, 4]
        col_map["magma_absent_labile_rate"] = mg[:, 10]
        col_map["magma_adduct_feas"] = mg[:, 14]
        col_map["magma_ce_bde_slope"] = mg[:, 13]
    else:
        for k in (
            "magma_composite", "magma_comp_zn", "magma_comp_wf_zn", "magma_bde_score",
            "magma_1cut_labile_int", "magma_absent_labile_rate", "magma_adduct_feas", "magma_ce_bde_slope",
        ):
            col_map[k] = nan_v()

    # 6. FlashAnalogNetwork Candidate-Pool Consensus (4f)
    if fan_testnet_sim_tan is not None and len(fan_testnet_sim_tan) == n:
        ts = np.asarray(fan_testnet_sim_tan, dtype=np.float32)
        tb = np.asarray(fan_testnet_bt_match, dtype=np.float32) if fan_testnet_bt_match is not None else np.zeros(n, np.float32)
        col_map["net_consensus_tan"] = ts
        col_map["net_enz_consensus_tan"] = tb
        col_map["net_z"] = znorm(ts)
        col_map["net_wf_z"] = within_formula_znorm(ts, forms)
    else:
        col_map["net_consensus_tan"] = np.zeros(n, np.float32)
        col_map["net_enz_consensus_tan"] = np.zeros(n, np.float32)
        col_map["net_z"] = np.zeros(n, np.float32)
        col_map["net_wf_z"] = np.zeros(n, np.float32)

    if has_v6_411k_cov is None:
        any_cov = any(
            (k in col_map and np.isfinite(col_map[k]).any())
            for k in ("v7_411k_prob_cos", "dm4_411k_prob_cos", "v9_411k_prob_cos", "spg_wcos", "cmg_bi", "cmp_cos", "magma_composite")
        )
        cov_val = 1.0 if any_cov else 0.0
    else:
        cov_val = float(has_v6_411k_cov)

    M_v6 = np.full((n, len(extra_cols)), np.nan, dtype=np.float32)
    for j, cname in enumerate(extra_cols):
        if cname == "has_v6_411k_cov":
            M_v6[:, j] = cov_val
        elif cname in col_map:
            M_v6[:, j] = col_map[cname]

    return np.hstack([np.asarray(X5_v5, dtype=np.float32), M_v6]).astype(np.float32)


class Stage5MetaRankerV6Ensemble:
    """Drop-in Production Loader for `Stage 5 v6` (`stage5_v6_meta.json`, 167f LGB + 15 SetAttnListNet).

    Follows the exact `Stage5MetaRankerV5Ensemble.predict_shortlist(X_lgb, s_param)` contract in
    `casmi_v2/stage_c/stage5_v5_ranker.py` so `kaggle_infer_v4.py` swaps in `v6` cleanly with zero friction!
    """

    def __init__(self, model_dir: str | Path, fold_filter: int | None = None) -> None:
        import lightgbm as lgb

        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "stage5_v6_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing stage5_v6_meta.json in {self.model_dir}")

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.version: str = str(self.meta.get("version", "stage5_v6"))
        self.is_hybrid_split_schema: bool = bool(self.meta.get("is_hybrid_split_schema", False))

        if self.is_hybrid_split_schema:
            self.lgb_features = tuple(self.meta["lgb_features"])
            self.lgb_v5_extra_cols = tuple(self.meta["lgb_v30_extra_cols"])
            self.lgb_v6_extra_cols = tuple(self.meta["lgb_v6_extra_cols"])
            self.net_features = tuple(self.meta["net_features"])
            self.net_col_idxs = np.asarray(self.meta["net_col_indices_in_lgb"], dtype=np.int64)
            self.net_feat_mu = np.asarray(self.meta["net_feat_mu"], dtype=np.float32)
            self.net_feat_sd = np.asarray(self.meta["net_feat_sd"], dtype=np.float32)
        else:
            self.lgb_features = tuple(self.meta["features"])
            self.lgb_v5_extra_cols = tuple(self.meta.get("v30_extra_cols", ()))
            self.lgb_v6_extra_cols = tuple(self.meta.get("v6_extra_cols", STAGE5_V6_EXTRA_COLS))
            self.net_features = self.lgb_features
            self.net_col_idxs = np.arange(len(self.lgb_features), dtype=np.int64)
            self.net_feat_mu = np.asarray(self.meta.get("feat_mu", np.zeros(len(self.lgb_features))), dtype=np.float32)
            self.net_feat_sd = np.asarray(self.meta.get("feat_sd", np.ones(len(self.lgb_features))), dtype=np.float32)

        self.features = self.lgb_features
        self.n_lgb_feat = len(self.lgb_features)
        self.n_net_feat = len(self.net_features)
        self.atlas_min_cov_frac = float(self.meta.get("atlas_min_cov_frac", 0.95))
        self.w_lgb = float(self.meta.get("w_lgb", 0.55))
        self.w_net = float(self.meta.get("w_net", 0.35))
        self.w_param = float(self.meta.get("w_param", 0.10))
        self.renorm_component_means = bool(self.meta.get("renorm_component_means", True))

        if fold_filter is not None:
            active_folds = [int(fold_filter)]
        else:
            active_folds = [
                f for f in range(5)
                if any((self.model_dir / f"lgb_fold{f}_{tag}.txt").is_file() for tag in ("a", "b"))
            ]
        if not active_folds:
            raise FileNotFoundError(f"No lgb_fold{{0..4}}_{{a,b}}.txt boosters found in {self.model_dir}")
        self.active_folds = tuple(active_folds)

        self.lgb_models: list[Any] = []
        for f in self.active_folds:
            for tag in ("a", "b"):
                p = self.model_dir / f"lgb_fold{f}_{tag}.txt"
                if p.is_file():
                    self.lgb_models.append(lgb.Booster(model_file=str(p)))

        self.net_models: list[Any] = []
        net_pt = self.model_dir / "set_listnet_folds.pt"
        if net_pt.is_file() and self.w_net > 0.0:
            try:
                from .int8_storage import load_checkpoint_auto
                from .stage_c.stage5_v3_ranker import SetAttnListNetV5V3
            except ImportError:
                from casmi_v2.int8_storage import load_checkpoint_auto
                from casmi_v2.stage_c.stage5_v3_ranker import SetAttnListNetV5V3

            ck = load_checkpoint_auto(net_pt, map_location="cpu", weights_only=False)
            if int(ck["n_feat"]) != self.n_net_feat:
                raise ValueError(f"SetAttnListNet n_feat={ck['n_feat']} != {self.n_net_feat}")
            spf = int(ck.get("seeds_per_fold", 3))
            ck_folds = ck["folds"]
            ck_fold_ids = ck.get("fold_ids")
            for f in self.active_folds:
                for sd_i in range(spf):
                    if isinstance(ck_folds, dict):
                        sd = ck_folds.get(f * spf + sd_i, ck_folds.get(f"{f}_{sd_i}"))
                        if sd is None:
                            continue
                    elif ck_fold_ids is not None and f in ck_fold_ids:
                        idx = list(ck_fold_ids).index(f) * spf + sd_i
                        if idx >= len(ck_folds):
                            continue
                        sd = ck_folds[idx]
                    else:
                        idx = f * spf + sd_i
                        if idx >= len(ck_folds):
                            continue
                        sd = ck_folds[idx]
                    m = SetAttnListNetV5V3(
                        n_feat=int(ck["n_feat"]),
                        d=int(ck["d"]),
                        n_heads=int(ck["n_heads"]),
                        n_layers=int(ck["n_layers"]),
                        dropout=0.0,
                        lib_hidden=int(ck["lib_hidden"]),
                        atlas_hidden=int(ck["atlas_hidden"]),
                        pop_hidden=int(ck["pop_hidden"]),
                        dark_idxs=tuple(ck["dark_idxs"]),
                        sp_idxs=tuple(ck["sp_idxs"]),
                        lib_idxs=tuple(ck["lib_idxs"]),
                        atlas_idxs=tuple(ck["atlas_idxs"]),
                        pop_idxs=tuple(ck["pop_idxs"]),
                        neg_idxs=tuple(ck["neg_idxs"]),
                    ).eval()
                    m.load_state_dict(sd)
                    self.net_models.append(m)

    def predict_shortlist(
        self,
        X_lgb: np.ndarray,
        s_param: np.ndarray,
        *,
        X_net_override: np.ndarray | None = None,
    ) -> np.ndarray:
        import torch

        if len(X_lgb) < 2:
            return np.asarray(s_param, dtype=np.float32)
        if X_lgb.shape[1] != self.n_lgb_feat:
            raise ValueError(f"Expected X_lgb with {self.n_lgb_feat} cols, got {X_lgb.shape[1]}")

        pl_raw = np.mean([znorm(b.predict(X_lgb)) for b in self.lgb_models], axis=0).astype(np.float32)
        pl = znorm(pl_raw) if self.renorm_component_means else pl_raw

        if self.net_models and self.w_net > 0.0:
            X_net = X_net_override if X_net_override is not None else X_lgb[:, self.net_col_idxs]
            raw_n = (X_net - self.net_feat_mu) / np.maximum(self.net_feat_sd, 1e-6)
            xn = np.clip(np.where(np.isfinite(raw_n), raw_n, 0.0), -8.0, 8.0).astype(np.float32)
            xt = torch.from_numpy(xn[None, :, :])
            with torch.inference_mode():
                pn_raw = np.mean([znorm(m(xt)[0].float().numpy()) for m in self.net_models], axis=0).astype(np.float32)
            pn = znorm(pn_raw) if self.renorm_component_means else pn_raw
            w_l, w_n, w_p = self.w_lgb, self.w_net, self.w_param
        else:
            pn = np.zeros(len(X_lgb), dtype=np.float32)
            den = max(self.w_lgb + self.w_param, 1e-6)
            w_l, w_n, w_p = self.w_lgb / den, 0.0, self.w_param / den

        pz = znorm(np.asarray(s_param, dtype=np.float32))
        return (w_l * pl + w_n * pn + w_p * pz).astype(np.float32)
