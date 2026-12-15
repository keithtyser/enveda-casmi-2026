#!/usr/bin/env python3
"""Clean-Room Pure-MIT `VER24` Ocean-Boil Unified Inference & Integration Kit.

Standalone, T4-`sm_75`-hardened, RAM-bounded, deadline-guarded Python module ready to be imported directly
by `VER24`'s `kaggle_infer_v4.py` (ZERO import-time GPU allocations or side effects!).

Consolidates ALL **9+1** Clean-Room Ocean-Boil families & `VER24` upgrades behind one clean interface:
  1. **Unified Asset Discovery (`discover_ver24_oceanboil_assets`):**
     - Resolves checkpoints seamlessly from EITHER local `models_411k_local/` + `casmi26-v2/artifacts/models/`
       OR a single consolidated Kaggle mount `/kaggle/input/casmi26-v2-ver24-oceanboil-bundle/` (with strict
       `allowed_folds` filtering for zero-leak OOF evaluation).
  2. **T4 `sm_75` SDPA Safety Guard (`install_ver24_sdpa_guard`):**
     - Idempotent `_casmi_safe_sdpa` wrapper (contiguous dtype harmonization + empty-row mask guard + Turing
       `cc[0] < 8` `MATH`-only SDPA backend) eliminating `cudaErrorIllegalAddress` on PyTorch 2.11+cu130.
  3. **Batched Inference Dispatchers for ALL 9 New Ocean-Boil Families (+ `IsomerDiff-411k`):**
     - `GLACIER-411k-Full` (`glacier_full_411k_{pos,neg}.pt` — Stage 6B drop-in resolver)
     - `ICEBERG-411k-Full` (`{gen,inten}_iceberg_411k_{pos,neg}.pt` — Stage 6C drop-in resolver + explicit
       `rdkit 2025.03.x` isolated-site compatibility verification & graceful fallback!)
     - `FormulaCF-411k` (5f `formula_cf_411k_fold0..4_fp16.pt` — Stage 4D drop-in + DeNovo prefix provider!)
     - `SpecPred-HR-411k v2` (5f -> 6 signals: `total`, `frag`, `nl`, `coarse`, `wcos`, `ent`)
     - `Graphormer-IsomerX-411k` (5f -> 4 signals: `list_score`, `bi_cos`, `cut_score`, `comp_margin`)
     - `MultiSpec-IsomerResNet-411k` (5f -> 3 signals: `list_score`, `bi_cos`, `cos_margin`)
     - `FragSubstruct-CrossEnc-411k` (5f -> 4 signals: `list_score`, `frag_match`, `sym_phys`, `comp_margin`)
     - `SpecGPT-Storyteller-411k` (5f -> 5 primary + 1 aux views: `gpt_ll_total`, `gpt_ll_mz`, `gpt_ll_frac`,
       `gpt_ll_unk_ce`, `gpt_ll_dual`, `gpt_ll_int`)
     - `IsomerDiff-411k` (5f -> 3 signals: `list_score`, `comp_margin`, `cut_score`)
     - `DeNovo-PrefixLM-v4-411k` (`int8`, FormulaCF-guided prefix mode, gated strictly by `C3 Judge v4`!)
  4. **Stage 4D Top-128 Clean-Room Config & Query Builder (`VER24_STAGE4D_TOP128_CONFIG`):**
     - `top_k=128`, `dark_quota=45`, `FPNet-v9` EXCLUDED from Stage 4D, `75% v30_D2L + 25% (v7_411k + dm4_411k)`,
       5-fold `FormulaCF-411k w=0.70`, `stage4d_w_npx_t2=0.0`.
  5. **Stage 11 Decoupled `e180_solo` Stable Tail-Demotion (`apply_stage11_e180_solo_tail_demotion`):**
     - Fixes the `mol_e180_s1a_quarantined` `s10_max = 1.0` lock leak; decouples `NPX` OFF (`use_npx_e180x=0.0`,
       `stage4d_w_npx_t2=0.0`); `e180_solo_post_pen=1.50`; Tier-A `e180_solo_keys` ONLY (zero Tier-B collateral!).
  6. **C3 Discovery Pipeline (`run_ver24_c3_discovery_pipeline`):**
     - Cleanly wires `C3PhysicsJudgeV4Ensemble` -> 4-tier zero-collateral `Virtual NP v2` (`tf_logodds_64_cleanroom.json`
       + 2-step + `MAGMA-v2`) + FormulaCF-guided `DeNovo-PrefixLM-v4-411k`.
  7. **Unified `Stage-5 v7` / `Stage-10A v32` Inference Adapters (`UnifiedStage5V7Adapter`, `UnifiedStage10AV32Adapter`):**
     - Seamless auto-promotion when `stage5_v7` / `stage10a_v32` land, with verified graceful fallback to
       `Stage5MetaRankerV6Ensemble` (`167f`) and `stage10a_v31_kgmon_bundle.pt`!

License: MIT (100% Clean-Room Sovereign Stack).
"""
from __future__ import annotations

import gc
import importlib
import json
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# Ensure sibling modules in `public_bench_oracle` and `casmi26-v2/src` are importable when run standalone
_THIS_DIR = Path(__file__).resolve().parent
_CASMI_SRC = _THIS_DIR.parent / "casmi26-v2" / "src"
for _p in (_THIS_DIR, _CASMI_SRC):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ===========================================================================
# 1. T4 `sm_75` SDPA Safety Guard, Deadline & Memory Helpers
# ===========================================================================
_VER24_SDPA_LOCK = threading.Lock()


def install_ver24_sdpa_guard(device: str = "cuda", dev_idx: int = 0) -> dict[str, Any]:
    """Install idempotent Turing `sm_75` / PyTorch 2.11+cu130 SDPA safety guard (0% GPU touch when `device=='cpu'`)."""
    import torch
    import torch.nn.functional as _F

    info: dict[str, Any] = {
        "wrapped_sdpa": False,
        "math_only_sdp": False,
        "cc": None,
        "is_hip": bool(getattr(torch.version, "hip", None) is not None),
    }

    with _VER24_SDPA_LOCK:
        if not getattr(_F.scaled_dot_product_attention, "_casmi_safe_sdpa", False):
            orig_sdpa = _F.scaled_dot_product_attention

            def _casmi_safe_sdpa(
                query,
                key,
                value,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=None,
                **kwargs,
            ):
                if not (query.dtype == key.dtype == value.dtype):
                    if query.is_cuda and torch.is_autocast_enabled("cuda"):
                        tgt_dt = torch.get_autocast_dtype("cuda")
                    else:
                        tgt_dt = torch.promote_types(torch.promote_types(query.dtype, key.dtype), value.dtype)
                    if query.dtype != tgt_dt:
                        query = query.to(tgt_dt)
                    if key.dtype != tgt_dt:
                        key = key.to(tgt_dt)
                    if value.dtype != tgt_dt:
                        value = value.to(tgt_dt)
                if not query.is_contiguous():
                    query = query.contiguous()
                if not key.is_contiguous():
                    key = key.contiguous()
                if not value.is_contiguous():
                    value = value.contiguous()
                if attn_mask is not None:
                    if attn_mask.is_floating_point() and attn_mask.dtype != query.dtype:
                        attn_mask = attn_mask.to(query.dtype)
                    elif (
                        attn_mask.dtype == torch.bool
                        and attn_mask.ndim == 4
                        and attn_mask.shape[1] == 1
                        and attn_mask.shape[2] == 1
                        and attn_mask.shape[-1] > 0
                    ):
                        empty_r = ~attn_mask.any(dim=-1, keepdim=True)
                        attn_mask = attn_mask.clone()
                        attn_mask[..., :1] |= empty_r
                    if not attn_mask.is_contiguous():
                        attn_mask = attn_mask.contiguous()
                return orig_sdpa(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                    **kwargs,
                )

            setattr(_casmi_safe_sdpa, "_casmi_safe_sdpa", True)
            _F.scaled_dot_product_attention = _casmi_safe_sdpa
        info["wrapped_sdpa"] = True

        if str(device).startswith("cuda") and torch.cuda.is_available():
            is_hip = bool(getattr(torch.version, "hip", None) is not None)
            cc = torch.cuda.get_device_capability(int(dev_idx))
            info["cc"] = f"sm_{cc[0]}{cc[1]}" if not is_hip else f"hip_{cc[0]}{cc[1]}"
            force_env = os.environ.get("CASMI_FORCE_MATH_SDP", "auto").strip().lower()
            use_math_only = (
                force_env in ("1", "true", "yes")
                or (force_env == "auto" and (not is_hip) and int(cc[0]) < 8)
            )
            if use_math_only:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                    torch.backends.cuda.enable_cudnn_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
                info["math_only_sdp"] = True

    return info


def deadline_has_budget(deadline: float | None, min_reserve_sec: float = 300.0) -> bool:
    """Return True iff `deadline` is unset or has at least `min_reserve_sec` remaining."""
    if deadline is None:
        return True
    return (float(deadline) - time.time()) > float(min_reserve_sec)


def release_memory(device: str | Any = "cpu") -> None:
    """Release temporary Python + CUDA caches without touching GPU when `device == 'cpu'`."""
    gc.collect()
    if str(device).startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ===========================================================================
# 2. VER24 Stage 4D Top-128 Config & Clean-Room Weight Overrides
# ===========================================================================
VER24_STAGE4D_TOP128_CONFIG: dict[str, Any] = {
    "stage4d_top_k": 128,
    "stage4d_dark_quota": 45,
    "stage4d_exclude_fpnet_v9": True,      # FPNet-v9 strictly excluded from Stage 4D retrieval!
    "stage4d_w_v30_d2l": 0.75,             # 75% v30_D2L baseline FP query
    "stage4d_w_411k_v7_dm4": 0.25,         # 25% (v7_411k + dm4_411k) unit-std ensemble
    "stage4d_v7_dm4_inner_weights": (0.52, 0.48),
    "stage4d_use_formula_cf": 1.0,
    "stage4d_w_formula_cf": 0.70,          # 5-fold FormulaCF-411k at exact verified w=0.70
    "stage4d_w_npx_t2": 0.0,               # NPX decoupled OFF (proven -0.0298 on uncatalogued NPs!)
}

def _load_ver23_base_weights() -> dict[str, Any]:
    """Import EVERY production VER23 key as the strict base under VER24 (zero dropped VER23 keys!)."""
    try:
        from .ver23_physics_network_addon import VER23_CLEANROOM_WEIGHTS_OVERRIDE as _V23_BASE

        return dict(_V23_BASE)
    except Exception:
        try:
            from casmi_v2.ver23_physics_network_addon import VER23_CLEANROOM_WEIGHTS_OVERRIDE as _V23_BASE

            return dict(_V23_BASE)
        except Exception:
            try:
                from ver23_physics_network_addon import VER23_CLEANROOM_WEIGHTS_OVERRIDE as _V23_BASE

                return dict(_V23_BASE)
            except Exception:
                return {}


_VER24_CLEANROOM_UPGRADES: dict[str, Any] = {
    # --- Master VER24 Clean-Room Ocean-Boil Toggle ---
    "use_ver24_oceanboil": 1.0,
    # --- Core VER23 Clean-Room 411k Foundation (inherited & hardened) ---
    "use_fpnet_v9": 1.0,
    "use_fpnet_v9_peaktf": 1.0,
    "use_dreams_v4_411k": 1.0,
    "use_specpred_gine": 1.0,
    "use_crossmodal_peaktf": 1.0,
    "use_crossmodal_gine": 1.0,
    "use_magma_v2": 1.0,
    "use_flash_analog_net": 1.0,
    "use_stage5_v6": 1.0,
    "stage5_v6_dir_name": "stage5_v6_full",
    # --- Stage 4D Top-128 + FormulaCF-411k (FPNet-v9 strictly excluded from Stage 4D!) ---
    "stage4d_top_k": 128.0,
    "stage4d_dark_quota": 45.0,
    "stage4d_use_formula_cf": 1.0,
    "stage4d_w_formula_cf": 0.70,
    "stage4d_w_npx_t2": 0.0,
    "stage4d_exclude_fpnet_v9": 1.0,
    "stage4d_w_v9_peaktf_logit": 0.0,
    "stage4d_w_v30_d2l": 0.75,
    "stage4d_w_411k_v7_dm4": 0.25,
    # --- Decoupled Clean-Room `e180_solo` Synthetic-Decoy Demotion (NO NPX, NO Tier B!) ---
    "use_npx_e180x": 0.0,
    "quarantine_e180x_synthetics": 1.0,
    "e180_solo_post_pen": 1.50,
    "use_stage11_e180_solo_tail": 1.0,
    "stage11_e180_demote_r1": 1.0,
    "stage11_e180_use_tier_b": 0.0,
    # --- Stream 2: GLACIER-411k-Full & ICEBERG-411k-Full Stage 6BC Orthogonal 50/50 Simulator Blend ---
    "use_glacier_411k_full": 1.0,
    "use_iceberg_411k_full": 1.0,
    "ver24_sim_blend_mode": "blend50_both_rawz",
    "stage5_v7_gl_ice_align_mode": "blend50_both_rawz",
    # --- Streams 1 / 5: All New 411k Ocean-Boil Rerankers (FULL T1+T2 coverage — zero silent truncation!) ---
    "ver24_s6_max_cands": 200.0,
    "use_specpred_hr_411k": 1.0,
    "use_graphormer_isomerx_411k": 1.0,
    "use_multispec_isomer_resnet_411k": 1.0,
    "use_fragsubstruct_crossenc_411k": 1.0,
    "use_specgpt_storyteller_411k": 1.0,
    "use_isomer_diff_411k": 1.0,
    # --- Stream 4: C3 Judge v4 + 4-Tier Zero-Collateral Virtual NP v2 + FormulaCF-Guided DeNovo-v4 (60k!) ---
    "use_c3_physics_judge": 1.0,
    "c3_judge_version": "v4_411k",
    "c3_judge_v4_target_prior": 0.20,
    "use_virtual_np_tier": 1.0,
    "use_virtual_np_v2": 1.0,
    "vt_v2_p_c3_med_tau": 0.25,
    "vt_v2_p_c3_high_tau": 0.45,
    "vt_v2_kmax_high_conf_t1": 0.0,         # Zero C1/C2 collateral!
    "vt_v2_kmax_med_uncertain": 4.0,
    "vt_v2_kmax_high_novelty": 8.0,
    "vt_v2_enable_2step": 1.0,
    "vt_v2_enable_magma_v2": 1.0,
    "use_denovo_v4_411k": 1.0,
    "denovo_v4_p_c3_min": 0.40,
    "denovo_v4_use_formulacf_prefix": 1.0,
    "denovo_v4_beam_size": 16.0,
    # --- Unified Champion Meta-Rankers (`0.65*v6 + 0.35*v7_HC`; `0.78*z(55/45 ArmA/ArmB)+0.22*z(sr) + 0.76/0.24 GL411/ICE411`) ---
    "use_stage5_v7": 1.0,
    "ver24_stage5_v7_alpha": 0.35,
    "stage5_v7_dir_name": "stage5_v7_kgmon",
    "stage10a_version": "v32",
    "stage10a_v32_dir_name": "stage10a_v32_kgmon",
    "stage10a_v32_arm_a_weight": 0.55,
    "stage10a_v32_srank_blend_w": 0.22,
    "stage10a_v32_sim_blend_w": 0.24,
    "stage10a_v32_skip_double_cm_rrf": 1.0,
    "stage10a_v32_t2_slots_r1": 15.0,
    "stage10a_v32_t2_slots_agg": 10.0,
    "stage10a_v32_tau_r1": 0.85,
    "stage10a_v32_tau_agg": 0.25,
    "stage10a_v32_beta_kg6": 0.0,
    "stage10a_agg_slots_mode": "safe_13579",
    # --- Pure-MIT Clean-Room Guarantees (ZERO russcore, ZERO fs_fp5!) ---
    "use_fs_fp5": 0.0,
    "use_stage10c_c3_router": 0.0,
}
VER24_CLEANROOM_WEIGHTS_OVERRIDE: dict[str, Any] = {
    **_load_ver23_base_weights(),
    **_VER24_CLEANROOM_UPGRADES,
}
VER24_OCEANBOIL_WEIGHTS_OVERRIDE: dict[str, Any] = VER24_CLEANROOM_WEIGHTS_OVERRIDE


def _unit_std_f32(vec: np.ndarray) -> np.ndarray:
    a = np.asarray(vec, dtype=np.float32)
    fin = np.isfinite(a)
    if int(fin.sum()) < 2:
        return np.zeros_like(a, dtype=np.float32)
    sd = float(np.std(a[fin]))
    if sd <= 1e-6:
        return np.zeros_like(a, dtype=np.float32)
    out = np.zeros_like(a, dtype=np.float32)
    out[fin] = a[fin] / sd
    return out


def build_stage4d_411k_query_vector(
    z_v30_d2l: np.ndarray,
    *,
    z_v7_411k: np.ndarray | None = None,
    z_dm4_411k: np.ndarray | None = None,
    z_v9_411k: np.ndarray | None = None,  # Accepted for signature parity; IGNORED when exclude_fpnet_v9=True!
    w_v30_d2l: float = 0.75,
    w_411k: float = 0.25,
    v7_dm4_weights: tuple[float, float] = (0.52, 0.48),
    exclude_fpnet_v9: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build exact `VER24` Stage 4D Top-128 10,226-bit query vector: `75% v30_D2L + 25% (v7_411k + dm4_411k)`.

    `FPNet-v9` is strictly excluded by default (`exclude_fpnet_v9=True`) per zero-leak Stage 4D audit.
    """
    _ = z_v9_411k  # Intentionally unused when exclude_fpnet_v9=True
    base = _unit_std_f32(z_v30_d2l)
    parts_411k: list[tuple[np.ndarray, float]] = []
    if z_v7_411k is not None and np.isfinite(z_v7_411k).any():
        parts_411k.append((_unit_std_f32(z_v7_411k), float(v7_dm4_weights[0])))
    if z_dm4_411k is not None and np.isfinite(z_dm4_411k).any():
        parts_411k.append((_unit_std_f32(z_dm4_411k), float(v7_dm4_weights[1])))
    if (not exclude_fpnet_v9) and z_v9_411k is not None and np.isfinite(z_v9_411k).any():
        parts_411k.append((_unit_std_f32(z_v9_411k), 0.15))

    if not parts_411k:
        return base, {"used_411k": False, "excluded_v9": bool(exclude_fpnet_v9), "n_411k_heads": 0}

    w_sum_411 = sum(w for _, w in parts_411k)
    z_411_acc = np.zeros_like(base, dtype=np.float32)
    for arr, w in parts_411k:
        z_411_acc += (w / max(w_sum_411, 1e-8)) * arr
    z_411 = _unit_std_f32(z_411_acc)

    wt_tot = max(float(w_v30_d2l) + float(w_411k), 1e-8)
    z_comb = _unit_std_f32((float(w_v30_d2l) / wt_tot) * base + (float(w_411k) / wt_tot) * z_411)
    return z_comb, {
        "used_411k": True,
        "excluded_v9": bool(exclude_fpnet_v9),
        "n_411k_heads": len(parts_411k),
        "w_v30_d2l": float(w_v30_d2l),
        "w_411k": float(w_411k),
    }


# ===========================================================================
# 3. Unified Asset Discovery (Local `models_411k_local` OR Consolidated Kaggle Mount!)
# ===========================================================================
_FOLD_RE = re.compile(r"fold([0-4]|full)", re.IGNORECASE)
_PRUNE_DIR_SUBSTRS = (
    "pubchem_shards",
    "tier1_v30_vt",
    "virtual-np-compact",
    "iceberg_atlas",
    "iceberg-atlas",
    "__pycache__",
    ".git",
    "_bundles_",
)


def _parse_allowed_folds(allowed_folds: Sequence[str | int] | str | None) -> set[str] | None:
    if allowed_folds is None:
        return None
    if isinstance(allowed_folds, str):
        toks = [t.strip().lower() for t in allowed_folds.replace(";", ",").split(",") if t.strip()]
    else:
        toks = [str(t).strip().lower() for t in allowed_folds if str(t).strip()]
    return set(toks) if toks else None


def _dedup_sort_folds(paths: Sequence[Path], allowed: set[str] | None = None) -> tuple[Path, ...]:
    by_fold: dict[str, Path] = {}
    for p in sorted(paths, key=lambda x: (len(str(x)), x.name.lower())):
        nl = p.name.lower()
        if "last" in nl or "latest" in nl or "tmp" in nl:
            continue
        m = _FOLD_RE.search(nl)
        ft = m.group(1).lower() if m else nl
        if allowed is not None and ft not in allowed:
            continue
        if ft not in by_fold:
            by_fold[ft] = p
    return tuple(by_fold[k] for k in sorted(by_fold.keys()))


@dataclass(frozen=True)
class Ver24OceanBoilAssets:
    """Resolved checkpoint & bundle paths for all 9+1 Clean-Room Ocean-Boil families + VER24 meta-models."""

    glacier_411k_pos: Path | None = None
    glacier_411k_neg: Path | None = None
    iceberg_411k_gen_pos: Path | None = None
    iceberg_411k_gen_neg: Path | None = None
    iceberg_411k_inten_pos: Path | None = None
    iceberg_411k_inten_neg: Path | None = None
    formula_cf_411k: tuple[Path, ...] = ()
    specpred_hr_411k: tuple[Path, ...] = ()
    graphormer_isomerx_411k: tuple[Path, ...] = ()
    multispec_isomer_resnet_411k: tuple[Path, ...] = ()
    fragsubstruct_crossenc_411k: tuple[Path, ...] = ()
    specgpt_storyteller_411k: tuple[Path, ...] = ()
    isomer_diff_411k: tuple[Path, ...] = ()
    denovo_prefixlm_v4_411k: Path | None = None
    c3_judge_v4_dir: Path | None = None
    virtual_np_v2_priors: Path | None = None
    stage5_v7_dir: Path | None = None
    stage5_v6_fallback_dir: Path | None = None
    stage10a_v32_bundle: Path | None = None
    stage10a_v31_fallback_bundle: Path | None = None
    search_roots: tuple[Path, ...] = ()

    def summary_dict(self) -> dict[str, Any]:
        return {
            "glacier_411k": {"pos": bool(self.glacier_411k_pos), "neg": bool(self.glacier_411k_neg)},
            "iceberg_411k": {
                "gen_pos": bool(self.iceberg_411k_gen_pos),
                "gen_neg": bool(self.iceberg_411k_gen_neg),
                "inten_pos": bool(self.iceberg_411k_inten_pos),
                "inten_neg": bool(self.iceberg_411k_inten_neg),
            },
            "formula_cf_411k_folds": len(self.formula_cf_411k),
            "specpred_hr_411k_folds": len(self.specpred_hr_411k),
            "graphormer_isomerx_411k_folds": len(self.graphormer_isomerx_411k),
            "multispec_isomer_resnet_411k_folds": len(self.multispec_isomer_resnet_411k),
            "fragsubstruct_crossenc_411k_folds": len(self.fragsubstruct_crossenc_411k),
            "specgpt_storyteller_411k_folds": len(self.specgpt_storyteller_411k),
            "isomer_diff_411k_folds": len(self.isomer_diff_411k),
            "denovo_prefixlm_v4_411k": str(self.denovo_prefixlm_v4_411k.name) if self.denovo_prefixlm_v4_411k else None,
            "c3_judge_v4": str(self.c3_judge_v4_dir) if self.c3_judge_v4_dir else None,
            "virtual_np_v2_priors": str(self.virtual_np_v2_priors.name) if self.virtual_np_v2_priors else None,
            "stage5_v7": str(self.stage5_v7_dir) if self.stage5_v7_dir else None,
            "stage5_v6_fallback": str(self.stage5_v6_fallback_dir) if self.stage5_v6_fallback_dir else None,
            "stage10a_v32": str(self.stage10a_v32_bundle) if self.stage10a_v32_bundle else None,
            "stage10a_v31_fallback": str(self.stage10a_v31_fallback_bundle) if self.stage10a_v31_fallback_bundle else None,
        }


def discover_ver24_oceanboil_assets(
    search_roots: Sequence[Path | str] = (),
    *,
    allowed_folds: Sequence[str | int] | str | None = None,
    max_depth: int = 5,
) -> Ver24OceanBoilAssets:
    """Fast, shard-pruned discovery of all `VER24` Ocean-Boil checkpoints across local OR Kaggle mounts."""
    default_roots = [
        Path("/kaggle/input/casmi26-v2-ver24-oceanboil-bundle"),
        Path("/kaggle/input/datasets/keithtyser/casmi26-v2-ver24-oceanboil-bundle"),
        Path("/kaggle/input/casmi26-v2-ver24-oceanboil-weights"),
        Path("/kaggle/input/datasets/keithtyser/casmi26-v2-ver24-oceanboil-weights"),
        Path("/content/ver24_inputs"),
        Path("/kaggle/input"),
        _THIS_DIR.parent / "models_411k_local",
        _THIS_DIR.parent / "casmi26-v2" / "artifacts" / "models",
    ]
    roots_clean: list[Path] = []
    seen_r: set[str] = set()
    for r in list(search_roots) + default_roots:
        if not r:
            continue
        rp = Path(r)
        rs = str(rp)
        if rp.exists() and rs not in seen_r:
            seen_r.add(rs)
            roots_clean.append(rp)

    allowed = _parse_allowed_folds(allowed_folds)
    buckets: dict[str, list[Path]] = {
        "gl_pos": [], "gl_neg": [],
        "ice_g_pos": [], "ice_g_neg": [], "ice_i_pos": [], "ice_i_neg": [],
        "fcf": [], "sphr": [], "gx": [], "msir": [], "fsc": [], "sgpt": [], "isodiff": [],
        "denovo": [], "c3v4": [], "vtv2": [], "s5v7": [], "s5v6": [], "s10v32": [], "s10v31": [],
    }

    for root in roots_clean:
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).parts) - base_depth
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [
                    d for d in dirnames
                    if not any(ps in d.lower() for ps in _PRUNE_DIR_SUBSTRS)
                ]
            dp = Path(dirpath)
            for fn in filenames:
                fl = fn.lower()
                fp = dp / fn
                if fl == "glacier_full_411k_pos.pt":
                    buckets["gl_pos"].append(fp)
                elif fl == "glacier_full_411k_neg.pt":
                    buckets["gl_neg"].append(fp)
                elif fl == "gen_iceberg_411k_pos.pt":
                    buckets["ice_g_pos"].append(fp)
                elif fl == "gen_iceberg_411k_neg.pt":
                    buckets["ice_g_neg"].append(fp)
                elif fl == "inten_iceberg_411k_pos.pt":
                    buckets["ice_i_pos"].append(fp)
                elif fl == "inten_iceberg_411k_neg.pt":
                    buckets["ice_i_neg"].append(fp)
                elif fl.startswith("formula_cf_411k_fold") and fl.endswith(".pt"):
                    buckets["fcf"].append(fp)
                elif fl.startswith("specpred_hr_411k_fold") and fl.endswith(".pt"):
                    buckets["sphr"].append(fp)
                elif fl.startswith("graphormer_isomerx_411k_fold") and fl.endswith(".pt"):
                    buckets["gx"].append(fp)
                elif fl.startswith("multispec_isomer_resnet_411k_fold") and fl.endswith(".pt"):
                    buckets["msir"].append(fp)
                elif fl.startswith("fragsubstruct_crossenc_411k_fold") and fl.endswith(".pt"):
                    buckets["fsc"].append(fp)
                elif fl.startswith("specgpt_storyteller_411k_fold") and fl.endswith(".pt"):
                    buckets["sgpt"].append(fp)
                elif fl.startswith("isomer_diff_411k_fold") and fl.endswith(".pt"):
                    buckets["isodiff"].append(fp)
                elif ("denovo_prefixlm_v4" in fl or "prefixlm_v4" in fl) and fl.endswith(".pt") and "latest" not in fl:
                    buckets["denovo"].append(fp)
                elif fl == "c3_judge_v4_meta.json":
                    buckets["c3v4"].append(dp)
                elif fl == "tf_logodds_64_cleanroom.json":
                    buckets["vtv2"].append(fp)
                elif fl in ("stage5_v7_kgmon_meta.json", "stage5_v7_meta.json"):
                    buckets["s5v7"].append(dp)
                elif fl == "stage5_v6_meta.json":
                    buckets["s5v6"].append(dp)
                elif "stage10a_v32" in fl and fl.endswith(".pt"):
                    buckets["s10v32"].append(fp)
                elif fl == "stage10a_v31_kgmon_bundle.pt":
                    buckets["s10v31"].append(fp)

    def _first(key: str) -> Path | None:
        return sorted(buckets[key], key=lambda p: (len(str(p)), p.name))[0] if buckets[key] else None

    denovo_best = None
    if buckets["denovo"]:
        denovo_best = sorted(
            buckets["denovo"],
            key=lambda p: (0 if "411k" in p.name.lower() else 1, 0 if "int8" in p.name.lower() else 1, 0 if "best" in p.name.lower() else 1, p.name),
        )[0]

    s10v32_best = None
    if buckets["s10v32"]:
        # Strictly prefer cross-OS portable bundle (`stage10a_v32_kgmon_bundle_portable.pt`) over raw Linux pickle!
        s10v32_best = sorted(
            buckets["s10v32"],
            key=lambda p: (0 if "portable" in p.name.lower() else 1, len(str(p)), p.name),
        )[0]

    return Ver24OceanBoilAssets(
        glacier_411k_pos=_first("gl_pos"),
        glacier_411k_neg=_first("gl_neg"),
        iceberg_411k_gen_pos=_first("ice_g_pos"),
        iceberg_411k_gen_neg=_first("ice_g_neg"),
        iceberg_411k_inten_pos=_first("ice_i_pos"),
        iceberg_411k_inten_neg=_first("ice_i_neg"),
        formula_cf_411k=_dedup_sort_folds(buckets["fcf"], allowed),
        specpred_hr_411k=_dedup_sort_folds(buckets["sphr"], allowed),
        graphormer_isomerx_411k=_dedup_sort_folds(buckets["gx"], allowed),
        multispec_isomer_resnet_411k=_dedup_sort_folds(buckets["msir"], allowed),
        fragsubstruct_crossenc_411k=_dedup_sort_folds(buckets["fsc"], allowed),
        specgpt_storyteller_411k=_dedup_sort_folds(buckets["sgpt"], allowed),
        isomer_diff_411k=_dedup_sort_folds(buckets["isodiff"], allowed),
        denovo_prefixlm_v4_411k=denovo_best,
        c3_judge_v4_dir=_first("c3v4"),
        virtual_np_v2_priors=_first("vtv2"),
        stage5_v7_dir=_first("s5v7"),
        stage5_v6_fallback_dir=_first("s5v6"),
        stage10a_v32_bundle=s10v32_best,
        stage10a_v31_fallback_bundle=_first("s10v31"),
        search_roots=tuple(roots_clean),
    )


# ===========================================================================
# 4. Stage 6B (`GLACIER-411k-Full`) & Stage 6C (`ICEBERG-411k-Full`) Drop-Ins
#    with Explicit `rdkit 2025.03.6` Isolated-Site Compatibility Verification!
# ===========================================================================
def verify_iceberg_rdkit2025_compat(
    ice_site_dir: Path | str | None = None,
    *,
    rdkit_wheel_roots: Sequence[Path | str] = (),
) -> dict[str, Any]:
    """Verify `rdkit 2025.03.x` compatibility for `ICEBERG-411k-Full` subprocesses (zero Kekulize drift!).

    Checks in priority order:
      1. Isolated `ice_site_dir` contains `rdkit` 2025.03.x (`_version.py` or dist-info metadata).
      2. Available offline wheel matching `rdkit-2025.3.6*` under `rdkit_wheel_roots` or `/kaggle/input`.
      3. Active Python environment's `rdkit.__version__` (flags `needs_isolated_site=True` if 2026.x).
    """
    info: dict[str, Any] = {
        "rdkit_2025_ready": False,
        "isolated_site_ok": False,
        "wheel_found": None,
        "active_rdkit_version": None,
        "needs_isolated_site": False,
        "reason": "",
    }
    try:
        import rdkit

        ver = str(getattr(rdkit, "__version__", "unknown"))
        info["active_rdkit_version"] = ver
        if ver.startswith("2025.03"):
            info["rdkit_2025_ready"] = True
        else:
            info["needs_isolated_site"] = True
    except Exception:
        info["needs_isolated_site"] = True

    if ice_site_dir is not None:
        sd = Path(ice_site_dir)
        if sd.is_dir():
            dist_25 = list(sd.glob("rdkit-2025.3*.dist-info")) + list(sd.glob("rdkit-2025.03*.dist-info"))
            if dist_25:
                info["isolated_site_ok"] = True
                info["rdkit_2025_ready"] = True
                info["reason"] = f"isolated_site_pinned:{dist_25[0].name}"
                return info

    # Probe offline wheels
    probe_roots = [Path(r) for r in rdkit_wheel_roots if r and Path(r).exists()]
    if Path("/kaggle/input").is_dir():
        probe_roots.append(Path("/kaggle/input"))
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    for pr in probe_roots:
        for pat in (f"*rdkit*2025.3*{py_tag}*.whl*", "*rdkit*2025.3*.whl*"):
            hits = sorted(pr.rglob(pat))
            if hits:
                info["wheel_found"] = str(hits[0])
                info["rdkit_2025_ready"] = True
                info["reason"] = f"wheel_available:{hits[0].name}"
                return info

    if not info["rdkit_2025_ready"]:
        info["reason"] = f"rdkit_2025_missing (active={info['active_rdkit_version']}) -> fallback_safe"
    return info


def resolve_stage6bc_411k_sim_overrides(
    assets: Ver24OceanBoilAssets,
    *,
    legacy_gl_pos: Path | None = None,
    legacy_gl_neg: Path | None = None,
    legacy_ice_gen_pos: Path | None = None,
    legacy_ice_gen_neg: Path | None = None,
    legacy_ice_inten_pos: Path | None = None,
    legacy_ice_inten_neg: Path | None = None,
    ice_site_dir: Path | str | None = None,
    rdkit_wheel_roots: Sequence[Path | str] = (),
    require_rdkit2025_for_iceberg_411k: bool = True,
) -> dict[str, Any]:
    """Resolve Stage 6B (`GLACIER-411k-Full`) & Stage 6C (`ICEBERG-411k-Full`) drop-ins with graceful fallback."""
    rd_compat = verify_iceberg_rdkit2025_compat(ice_site_dir=ice_site_dir, rdkit_wheel_roots=rdkit_wheel_roots)

    gl_pos_411 = assets.glacier_411k_pos is not None and assets.glacier_411k_pos.is_file()
    gl_neg_411 = assets.glacier_411k_neg is not None and assets.glacier_411k_neg.is_file()

    ice_pos_ready = (
        assets.iceberg_411k_gen_pos is not None
        and assets.iceberg_411k_inten_pos is not None
        and assets.iceberg_411k_gen_pos.is_file()
        and assets.iceberg_411k_inten_pos.is_file()
        and (rd_compat["rdkit_2025_ready"] or not require_rdkit2025_for_iceberg_411k)
    )
    ice_neg_ready = (
        assets.iceberg_411k_gen_neg is not None
        and assets.iceberg_411k_inten_neg is not None
        and assets.iceberg_411k_gen_neg.is_file()
        and assets.iceberg_411k_inten_neg.is_file()
        and (rd_compat["rdkit_2025_ready"] or not require_rdkit2025_for_iceberg_411k)
    )

    return {
        "glacier_pos_ckpt": assets.glacier_411k_pos if gl_pos_411 else legacy_gl_pos,
        "glacier_neg_ckpt": assets.glacier_411k_neg if gl_neg_411 else legacy_gl_neg,
        "glacier_411k_active": bool(gl_pos_411 or gl_neg_411),
        "iceberg_gen_pos_ckpt": assets.iceberg_411k_gen_pos if ice_pos_ready else legacy_ice_gen_pos,
        "iceberg_inten_pos_ckpt": assets.iceberg_411k_inten_pos if ice_pos_ready else legacy_ice_inten_pos,
        "iceberg_gen_neg_ckpt": assets.iceberg_411k_gen_neg if ice_neg_ready else legacy_ice_gen_neg,
        "iceberg_inten_neg_ckpt": assets.iceberg_411k_inten_neg if ice_neg_ready else legacy_ice_inten_neg,
        "iceberg_411k_active": bool(ice_pos_ready or ice_neg_ready),
        "iceberg_fallback_triggered": bool(
            (assets.iceberg_411k_gen_pos is not None) and (not ice_pos_ready)
        ),
        "rdkit2025_compat": rd_compat,
    }


# ===========================================================================
# 5. Batched Dispatchers for ALL New Neural 411k Families (Sequential Fold-by-Fold, <500 MB VRAM!)
# ===========================================================================
def _import_any(mod_names: Sequence[str]):
    last_err: Exception | None = None
    for mn in mod_names:
        try:
            return importlib.import_module(mn)
        except Exception as exc:
            last_err = exc
    raise ImportError(f"Could not import any of {mod_names}: {last_err!r}")


def score_formula_cf_411k_batch(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_neutral_masses: Sequence[float],
    ckpt_paths: Sequence[Path],
    *,
    mol_cand_formulas: Sequence[Sequence[str]] | None = None,
    device: str = "cpu",
    batch_size: int = 64,
    unk_ce_alpha: float = 0.35,
    w_ppm: float = 0.80,
    deadline: float | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], list[str], dict[str, Any]]:
    """Score 1..5 folds of `FormulaCF-411k` -> `(avg_log_probs_351[N, 351], per_mol_scores, top1_formulas, info)`.

    Loads strictly 1 fold at a time (bounded VRAM) and performs exact Bayesian probability averaging per head
    matching `casmi_v2.formula_cf.predict_formula_cf_log_probs` bit-for-bit!
    """
    import torch

    t0 = time.time()
    n_mols = len(mol_specs)
    empty_lp = np.zeros((n_mols, 351), dtype=np.float32)
    empty_sc: list[dict[str, Any]] = [{} for _ in range(n_mols)]
    empty_top1 = ["" for _ in range(n_mols)]
    if not ckpt_paths or n_mols == 0 or not deadline_has_budget(deadline, 120.0):
        return empty_lp, empty_sc, empty_top1, {
            "n_models": 0,
            "skipped_deadline": not deadline_has_budget(deadline, 120.0),
            "elapsed_sec": 0.0,
        }

    install_ver24_sdpa_guard(device=device)
    fcf_mod = _import_any(("casmi_v2.formula_cf", "formula_cf"))

    dev = torch.device(device)
    prob_acc = np.zeros((n_mols, int(fcf_mod.FORMULA_TOTAL_LOGITS)), dtype=np.float64)
    n_ok = 0

    for cp in ckpt_paths:
        if not deadline_has_budget(deadline, 120.0):
            break
        mdl = fcf_mod.load_formula_cf_model(cp, device=dev)
        lp_m, _aux_m = fcf_mod.predict_formula_cf_log_probs(
            [mdl],
            mol_specs,
            device=dev,
            batch_size=int(batch_size),
            unk_ce_alpha=float(unk_ce_alpha),
        )
        prob_acc += np.exp(np.asarray(lp_m, dtype=np.float64))
        n_ok += 1
        del mdl
        release_memory(device)

    if n_ok == 0:
        return empty_lp, empty_sc, empty_top1, {"n_models": 0, "elapsed_sec": round(time.time() - t0, 2)}

    # Exact Bayesian per-head probability averaging across folds
    prob_avg = prob_acc / float(n_ok)
    avg_lp = np.empty_like(prob_avg, dtype=np.float32)
    for s_h, e_h in fcf_mod.FORMULA_HEAD_SLICES:
        p_h = np.maximum(prob_avg[:, s_h:e_h], 1e-12)
        p_h /= p_h.sum(axis=-1, keepdims=True)
        avg_lp[:, s_h:e_h] = np.log(p_h).astype(np.float32)

    per_mol_scores: list[dict[str, Any]] = [{} for _ in range(n_mols)]
    top1_formulas = ["" for _ in range(n_mols)]
    if mol_cand_formulas is not None:
        for mi in range(n_mols):
            fms = list(dict.fromkeys(str(f or "").strip() for f in mol_cand_formulas[mi] if str(f or "").strip()))
            if not fms:
                continue
            sc = fcf_mod.score_candidate_formulas(avg_lp[mi], fms, float(mol_neutral_masses[mi]), w_ppm=w_ppm)
            sc["formula_lp_map"] = {
                str(fms[i]): float(sc["physics_ll"][i]) for i in range(len(fms))
            }
            per_mol_scores[mi] = sc
            if sc.get("top_formulas"):
                top1_formulas[mi] = str(sc["top_formulas"][0])

    return avg_lp, per_mol_scores, top1_formulas, {
        "n_models": n_ok,
        "n_mols": n_mols,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def score_specpred_hr_411k(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    workers: int = 4,
    deadline: float | None = None,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """Fold-by-fold T4-safe `SpecPred-HR-411k v2` dispatcher -> 6 signals (`total, frag, nl, coarse, wcos, ent`)."""
    t0 = time.time()
    n_mols = len(mol_specs)
    keys = ("total", "frag", "nl", "coarse", "wcos", "ent")
    acc: dict[str, list[dict[str, float]]] = {k: [{} for _ in range(n_mols)] for k in keys}
    if not ckpt_paths or n_mols == 0 or not deadline_has_budget(deadline, 180.0):
        return acc, {"n_models": 0, "skipped_deadline": not deadline_has_budget(deadline, 180.0), "elapsed_sec": 0.0}

    install_ver24_sdpa_guard(device=device)
    mod = _import_any(("casmi_v2.specpred_hr_infer", "specpred_hr_infer"))

    g_cache: dict[str, Any] = {}
    n_ok = 0
    for cp in ckpt_paths:
        if not deadline_has_budget(deadline, 180.0):
            break
        mdl = mod.load_specpred_hr_model(cp, device=device)
        res = mod.score_specpred_hr_batch(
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
        for k in keys:
            for mi in range(n_mols):
                for smi, val in res[k][mi].items():
                    acc[k][mi][smi] = acc[k][mi].get(smi, 0.0) + float(val)
        n_ok += 1
        del mdl
        release_memory(device)

    if n_ok > 1:
        inv_n = 1.0 / float(n_ok)
        for k in keys:
            for mi in range(n_mols):
                for smi in acc[k][mi]:
                    acc[k][mi][smi] *= inv_n

    return acc, {"n_models": n_ok, "n_scored_mols": sum(1 for x in acc["total"] if x), "elapsed_sec": round(time.time() - t0, 2)}


def _score_listwise_array_family(
    mod_names: Sequence[str],
    load_fn_name: str,
    score_fn_name: str,
    out_keys: Sequence[str],
    cache_kwarg: str,
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    extra_score_kwargs: Mapping[str, Any] | None = None,
    deadline: float | None = None,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """Generic fold-by-fold bounded-VRAM dispatcher for `Graphormer-IsomerX`, `MultiSpec-ResNet`, `FragSubstruct`, `SpecGPT`."""
    t0 = time.time()
    n_mols = len(mol_specs)
    acc: dict[str, list[dict[str, float]]] = {k: [{} for _ in range(n_mols)] for k in out_keys}
    if not ckpt_paths or n_mols == 0 or not deadline_has_budget(deadline, 180.0):
        return acc, {"n_models": 0, "skipped_deadline": not deadline_has_budget(deadline, 180.0), "elapsed_sec": 0.0}

    install_ver24_sdpa_guard(device=device)
    mod = _import_any(mod_names)
    load_fn = getattr(mod, load_fn_name)
    score_fn = getattr(mod, score_fn_name)
    shared_cache: dict[str, Any] = {}
    kw_base = dict(extra_score_kwargs or {})
    kw_base[cache_kwarg] = shared_cache

    n_ok = 0
    for cp in ckpt_paths:
        if not deadline_has_budget(deadline, 180.0):
            break
        models_1 = load_fn([cp], device=device, use_fp16=str(device).startswith("cuda"))
        res = score_fn(models_1, mol_specs, mol_cand_smis, **kw_base)
        for k in out_keys:
            if k not in res:
                continue
            for mi in range(n_mols):
                arr = res[k][mi]
                smis_m = mol_cand_smis[mi]
                for j, smi in enumerate(smis_m):
                    if j < len(arr) and smi:
                        acc[k][mi][smi] = acc[k][mi].get(smi, 0.0) + float(arr[j])
        n_ok += 1
        del models_1
        release_memory(device)

    if n_ok > 1:
        inv_n = 1.0 / float(n_ok)
        for k in out_keys:
            for mi in range(n_mols):
                for smi in acc[k][mi]:
                    acc[k][mi][smi] *= inv_n

    first_k = out_keys[0]
    return acc, {
        "n_models": n_ok,
        "n_scored_mols": sum(1 for x in acc[first_k] if x),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def score_graphormer_isomerx_411k(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    max_cands: int = 40,
    dual_view: bool = True,
    deadline: float | None = None,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """5-fold `Graphormer-IsomerX-411k` -> `list_score`, `bi_cos`, `cut_score`, `comp_margin`."""
    return _score_listwise_array_family(
        ("casmi_v2.graphormer_isomerx_infer", "graphormer_isomerx_infer"),
        "load_graphormer_isomerx_models",
        "score_graphormer_isomerx_batch",
        ("list_score", "bi_cos", "cut_score", "comp_margin"),
        "graph_cache",
        mol_specs,
        mol_cand_smis,
        ckpt_paths,
        device=device,
        extra_score_kwargs={"max_cands": int(max_cands), "dual_view": bool(dual_view)},
        deadline=deadline,
    )


def score_multispec_isomer_resnet_411k(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    max_cands: int = 40,
    dual_view: bool = True,
    deadline: float | None = None,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """5-fold `MultiSpec-IsomerResNet-411k` -> `list_score`, `bi_cos`, `cos_margin`."""
    return _score_listwise_array_family(
        ("casmi_v2.multispec_isomer_resnet_infer", "multispec_isomer_resnet_infer"),
        "load_multispec_isomer_resnet_models",
        "score_multispec_isomer_resnet_batch",
        ("list_score", "bi_cos", "cos_margin"),
        "feat_cache",
        mol_specs,
        mol_cand_smis,
        ckpt_paths,
        device=device,
        extra_score_kwargs={"max_cands": int(max_cands), "dual_view": bool(dual_view)},
        deadline=deadline,
    )


def score_fragsubstruct_crossenc_411k(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    max_cands: int = 40,
    dual_view: bool = True,
    deadline: float | None = None,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """5-fold `FragSubstruct-CrossEnc-411k` -> `list_score`, `frag_match`, `sym_phys`, `comp_margin`."""
    return _score_listwise_array_family(
        ("casmi_v2.fragsubstruct_crossenc_infer", "fragsubstruct_crossenc_infer"),
        "load_fragsubstruct_crossenc_models",
        "score_fragsubstruct_crossenc_batch",
        ("list_score", "frag_match", "sym_phys", "comp_margin"),
        "frag_cache",
        mol_specs,
        mol_cand_smis,
        ckpt_paths,
        device=device,
        extra_score_kwargs={"max_cands": int(max_cands), "dual_view": bool(dual_view)},
        deadline=deadline,
    )


def score_specgpt_storyteller_411k(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    max_cands: int = 40,
    max_specs_per_mol: int = 8,
    compute_unk_ce_view: bool = True,
    deadline: float | None = None,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """5-fold `SpecGPT-Storyteller-411k` -> 5 primary + 1 aux views (`gpt_ll_total..gpt_ll_int`)."""
    return _score_listwise_array_family(
        ("casmi_v2.specgpt_storyteller_infer", "specgpt_storyteller_infer"),
        "load_specgpt_models",
        "score_specgpt_batch",
        ("gpt_ll_total", "gpt_ll_mz", "gpt_ll_frac", "gpt_ll_unk_ce", "gpt_ll_dual", "gpt_ll_int"),
        "smiles_cache",
        mol_specs,
        mol_cand_smis,
        ckpt_paths,
        device=device,
        extra_score_kwargs={
            "max_cands": int(max_cands),
            "max_specs_per_mol": int(max_specs_per_mol),
            "compute_unk_ce_view": bool(compute_unk_ce_view),
        },
        deadline=deadline,
    )


def score_isomer_diff_411k(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    ckpt_paths: Sequence[Path],
    *,
    device: str = "cpu",
    top_k_list: int = 25,
    workers: int = 4,
    deadline: float | None = None,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """5-fold `IsomerDiff-411k` -> `list_score`, `comp_margin`, `cut_score`."""
    t0 = time.time()
    n_mols = len(mol_specs)
    acc: dict[str, list[dict[str, float]]] = {k: [{} for _ in range(n_mols)] for k in ("list_score", "comp_margin", "cut_score")}
    if not ckpt_paths or n_mols == 0 or not deadline_has_budget(deadline, 180.0):
        return acc, {"n_models": 0, "skipped_deadline": not deadline_has_budget(deadline, 180.0), "elapsed_sec": 0.0}

    install_ver24_sdpa_guard(device=device)
    mod = _import_any(("casmi_v2.isomer_diff_reranker", "isomer_diff_reranker"))
    g_cache: dict[str, Any] = {}
    n_ok = 0
    for cp in ckpt_paths:
        if not deadline_has_budget(deadline, 180.0):
            break
        mdl = mod.load_isomer_diff_model(cp, device=device)
        lo, co, cu = mod.score_isomer_diff_batch(
            [mdl],
            mol_specs,
            mol_cand_smis,
            top_k_list=int(top_k_list),
            device=device,
            workers=int(workers),
            graph_cache=g_cache,
        )
        for key_k, src_l in (("list_score", lo), ("comp_margin", co), ("cut_score", cu)):
            for mi in range(n_mols):
                for smi, val in src_l[mi].items():
                    acc[key_k][mi][smi] = acc[key_k][mi].get(smi, 0.0) + float(val)
        n_ok += 1
        del mdl
        release_memory(device)

    if n_ok > 1:
        inv_n = 1.0 / float(n_ok)
        for key_k in acc:
            for mi in range(n_mols):
                for smi in acc[key_k][mi]:
                    acc[key_k][mi][smi] *= inv_n

    return acc, {"n_models": n_ok, "n_scored_mols": sum(1 for x in acc["list_score"] if x), "elapsed_sec": round(time.time() - t0, 2)}


def run_oceanboil_stage6_suite(
    assets: Ver24OceanBoilAssets,
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    *,
    device: str = "cpu",
    w_cfg: Mapping[str, Any] | None = None,
    deadline: float | None = None,
    workers: int = 4,
) -> tuple[dict[str, dict[str, list[dict[str, float]]]], dict[str, Any]]:
    """Run ALL enabled Stage-6 Ocean-Boil neural scorers in ROI-priority order with strict deadline & VRAM guards."""
    cfg = dict(VER24_CLEANROOM_WEIGHTS_OVERRIDE)
    if w_cfg:
        cfg.update(w_cfg)

    t0 = time.time()
    results: dict[str, dict[str, list[dict[str, float]]]] = {}
    telemetry: dict[str, Any] = {}

    # v2.4 Fix: score FULL T1 + Stage-4D Top-128 T2 candidate pools across ALL 6 Ocean-Boil families
    # (prevents default max_cands=40 / top_k_list=25 from silently dropping 99.97% of Tier-2 candidates!)
    _cfg_max_k = max(40, int(round(float(cfg.get("ver24_s6_max_cands", 200.0)))))
    _obs_max_k = max((len(cs) for cs in mol_cand_smis), default=40)
    _full_max_k = max(40, min(_cfg_max_k, _obs_max_k))
    telemetry["max_cands_effective"] = int(_full_max_k)

    dispatch_order: list[tuple[str, str, tuple[Path, ...], Callable[[], tuple[Any, dict[str, Any]]]]] = [
        (
            "specpred_hr_411k",
            "use_specpred_hr_411k",
            assets.specpred_hr_411k,
            lambda: score_specpred_hr_411k(mol_specs, mol_cand_smis, assets.specpred_hr_411k, device=device, workers=workers, deadline=deadline),
        ),
        (
            "isomer_diff_411k",
            "use_isomer_diff_411k",
            assets.isomer_diff_411k,
            lambda: score_isomer_diff_411k(mol_specs, mol_cand_smis, assets.isomer_diff_411k, device=device, top_k_list=_full_max_k, workers=workers, deadline=deadline),
        ),
        (
            "graphormer_isomerx_411k",
            "use_graphormer_isomerx_411k",
            assets.graphormer_isomerx_411k,
            lambda: score_graphormer_isomerx_411k(mol_specs, mol_cand_smis, assets.graphormer_isomerx_411k, device=device, max_cands=_full_max_k, deadline=deadline),
        ),
        (
            "multispec_isomer_resnet_411k",
            "use_multispec_isomer_resnet_411k",
            assets.multispec_isomer_resnet_411k,
            lambda: score_multispec_isomer_resnet_411k(mol_specs, mol_cand_smis, assets.multispec_isomer_resnet_411k, device=device, max_cands=_full_max_k, deadline=deadline),
        ),
        (
            "fragsubstruct_crossenc_411k",
            "use_fragsubstruct_crossenc_411k",
            assets.fragsubstruct_crossenc_411k,
            lambda: score_fragsubstruct_crossenc_411k(mol_specs, mol_cand_smis, assets.fragsubstruct_crossenc_411k, device=device, max_cands=_full_max_k, deadline=deadline),
        ),
        (
            "specgpt_storyteller_411k",
            "use_specgpt_storyteller_411k",
            assets.specgpt_storyteller_411k,
            lambda: score_specgpt_storyteller_411k(mol_specs, mol_cand_smis, assets.specgpt_storyteller_411k, device=device, max_cands=_full_max_k, deadline=deadline),
        ),
    ]

    for fam_name, flag_k, ckpts, runner in dispatch_order:
        if float(cfg.get(flag_k, 1.0)) <= 0.5 or not ckpts:
            telemetry[fam_name] = {"active": False, "n_models": 0}
            continue
        if not deadline_has_budget(deadline, 240.0):
            telemetry[fam_name] = {"active": False, "skipped_deadline": True}
            continue
        try:
            res_f, tel_f = runner()
            results[fam_name] = res_f
            telemetry[fam_name] = dict(tel_f, active=True)
        except Exception as exc:
            telemetry[fam_name] = {"active": False, "error": repr(exc)[:300]}
        release_memory(device)

    telemetry["total_elapsed_sec"] = round(time.time() - t0, 2)
    return results, telemetry


# ===========================================================================
# 6. Stage 11 Decoupled `e180_solo` Stable Tail-Demotion (ZERO NPX, ZERO Tier B!)
# ===========================================================================
def effective_s10_max_with_e180_quarantine(
    raw_s10_max: float,
    *,
    quarantine_e180x: bool = True,
    mol_e180_s1a_quarantined: bool = False,
) -> float:
    """Fix the `VER23` `mol_e180_s1a_quarantined` lock leak: return `0.0` when top Stage-1A hit was quarantined."""
    if quarantine_e180x and mol_e180_s1a_quarantined:
        return 0.0
    return float(raw_s10_max) if math.isfinite(float(raw_s10_max)) else 0.0


def apply_stage11_e180_solo_tail_demotion(
    cands: Sequence[str],
    vks: Sequence[str],
    e180_solo_keys: frozenset[str] | set[str],
    *,
    is_verified_non_e180_anchor: bool = False,
    demote_r1: bool = True,
    eval_exclude_keys: frozenset[str] | set[str] | None = None,
) -> tuple[list[str], bool, bool]:
    """Stable tail-demotion of confirmed `e180_solo` synthetics across final Top-25 (NO NPX, NO Tier B, 0 dropped).

    Covers Tier-1 + Stage 4D 105.88M PubChem + Stage 10A + VirtualNP + DeNovo in O(K) (`<50 ms` for 2,000 mols!).
    Never demotes Rank-1 when `is_verified_non_e180_anchor=True` (verified non-`e180_solo` C1/ExtLib lock).
    """
    cand_list = list(cands)
    n = len(cand_list)
    if n <= 1 or not e180_solo_keys:
        return cand_list, False, False

    excl = {str(k).strip().upper()[:14] for k in (eval_exclude_keys or ())}
    is_e: list[bool] = []
    for vk in vks:
        k14 = str(vk or "").strip().upper()[:14]
        flagged = bool(k14) and (k14 in e180_solo_keys) and (k14 not in excl)
        is_e.append(flagged)

    if (not any(is_e)) or all(is_e):
        return cand_list, False, False

    keep_r1 = (not demote_r1) or bool(is_verified_non_e180_anchor) or (not is_e[0])
    head = [0] if keep_r1 else []
    rest = list(range(1, n)) if head else list(range(n))
    order = head + [i for i in rest if not is_e[i]] + [i for i in rest if is_e[i]]
    new_cands = [cand_list[i] for i in order]
    changed = new_cands != cand_list
    r1_demoted = bool(changed and new_cands[0] != cand_list[0])
    return new_cands, changed, r1_demoted


# ===========================================================================
# 7. Stream 4 C3 Discovery Wiring: `C3 Judge v4` -> 4-Tier `Virtual NP v2` + `DeNovo-v4`
# ===========================================================================
@dataclass(frozen=True)
class Ver24C3RoutingDecision:
    mol_idx: int
    p_c3: float
    tier: str                  # "high_conf_t1" | "med_uncertain" | "high_novelty_c3"
    vt_k_max: int
    vt_lock_top_k: int
    vt_enable_2step: bool
    vt_enable_magma_v2: bool
    run_denovo_v4: bool
    prefix_formula: str = ""


def route_molecule_c3_v4_policy(
    mol_idx: int,
    p_c3: float,
    *,
    is_locked_anchor: bool = False,
    top1_conf: float = 0.0,
    prefix_formula: str = "",
    w_cfg: Mapping[str, Any] | None = None,
) -> Ver24C3RoutingDecision:
    """Zero-collateral 4-tier routing decision unifying `C3 Judge v4`, `Virtual NP v2`, and `DeNovo-PrefixLM-v4`."""
    cfg = dict(VER24_CLEANROOM_WEIGHTS_OVERRIDE)
    if w_cfg:
        cfg.update(w_cfg)

    p_med = float(cfg.get("vt_v2_p_c3_med_tau", 0.25))
    p_hi = float(cfg.get("vt_v2_p_c3_high_tau", 0.45))
    dn_min = float(cfg.get("denovo_v4_p_c3_min", 0.40))
    pc = 0.0 if is_locked_anchor else float(np.clip(p_c3, 0.0, 1.0))
    _dn_on = (not is_locked_anchor) and (pc >= dn_min) and (float(cfg.get("use_denovo_v4_411k", 1.0)) > 0.5)
    _dn_pf = str(prefix_formula or "").strip() if (_dn_on and float(cfg.get("denovo_v4_use_formulacf_prefix", 1.0)) > 0.5) else ""

    if is_locked_anchor or pc < p_med:
        return Ver24C3RoutingDecision(
            mol_idx=int(mol_idx),
            p_c3=pc,
            tier="high_conf_t1",
            vt_k_max=int(cfg.get("vt_v2_kmax_high_conf_t1", 0)),
            vt_lock_top_k=2,
            vt_enable_2step=False,
            vt_enable_magma_v2=False,
            run_denovo_v4=False,
            prefix_formula="",
        )
    if pc < p_hi:
        return Ver24C3RoutingDecision(
            mol_idx=int(mol_idx),
            p_c3=pc,
            tier="med_uncertain",
            vt_k_max=int(cfg.get("vt_v2_kmax_med_uncertain", 4)),
            vt_lock_top_k=(2 if float(top1_conf) >= 0.45 else 1),
            vt_enable_2step=False,
            vt_enable_magma_v2=bool(float(cfg.get("vt_v2_enable_magma_v2", 1.0)) > 0.5),
            run_denovo_v4=_dn_on,
            prefix_formula=_dn_pf,
        )
    return Ver24C3RoutingDecision(
        mol_idx=int(mol_idx),
        p_c3=pc,
        tier="high_novelty_c3",
        vt_k_max=int(cfg.get("vt_v2_kmax_high_novelty", 8)),
        vt_lock_top_k=1,
        vt_enable_2step=bool(float(cfg.get("vt_v2_enable_2step", 1.0)) > 0.5),
        vt_enable_magma_v2=bool(float(cfg.get("vt_v2_enable_magma_v2", 1.0)) > 0.5),
        run_denovo_v4=_dn_on,
        prefix_formula=_dn_pf,
    )


def score_batch_c3_judge_v4(
    assets: Ver24OceanBoilAssets,
    per_mol_cand_arrays: Sequence[Mapping[str, np.ndarray | Sequence[float] | None]],
    *,
    is_locked_anchor: Sequence[bool] | None = None,
    top1_conf: Sequence[float] | None = None,
    prefix_formulas: Sequence[str] | None = None,
    target_prior: float = 0.20,
    w_cfg: Mapping[str, Any] | None = None,
    num_threads: int = 4,
) -> tuple[np.ndarray, list[Ver24C3RoutingDecision], dict[str, Any]]:
    """Run CPU-only `C3PhysicsJudgeV4Ensemble` across all molecules and emit 4-tier `Virtual NP v2` + `DeNovo-v4` routes."""
    t0 = time.time()
    n = len(per_mol_cand_arrays)
    if n == 0:
        return np.zeros(0, dtype=np.float64), [], {"active": False, "n_mols": 0}

    c3_mod = _import_any(("casmi_v2.c3_judge_v4_411k", "c3_judge_v4_411k"))
    mean_non_nan = 0.0
    if assets.c3_judge_v4_dir is None or not (assets.c3_judge_v4_dir / "c3_judge_v4_meta.json").is_file():
        p_arr = np.full(n, float(target_prior), dtype=np.float64)
        active = False
    else:
        ens = c3_mod.C3PhysicsJudgeV4Ensemble(assets.c3_judge_v4_dir, num_threads=num_threads)
        X_rows = [
            c3_mod.dict_to_feature_vector(
                c3_mod.extract_c3_v4_molecule_features(
                    ca,
                    external_rank_scores=ca.get("_external_rank_scores"),
                ),
                ens.feature_names,
            )
            for ca in per_mol_cand_arrays
        ]
        X = np.stack(X_rows, axis=0)
        mean_non_nan = float(np.mean(np.sum(np.isfinite(X), axis=1)))
        p_arr = ens.predict_proba_matrix(X, target_prior=float(target_prior))["p_c3"]
        active = True

    decisions: list[Ver24C3RoutingDecision] = []
    tier_counts = {"high_conf_t1": 0, "med_uncertain": 0, "high_novelty_c3": 0}
    n_denovo = 0
    for mi in range(n):
        lk = bool(is_locked_anchor[mi]) if is_locked_anchor is not None else False
        t1c = float(top1_conf[mi]) if top1_conf is not None else 0.0
        pf = str(prefix_formulas[mi]) if prefix_formulas is not None else ""
        dec = route_molecule_c3_v4_policy(mi, float(p_arr[mi]), is_locked_anchor=lk, top1_conf=t1c, prefix_formula=pf, w_cfg=w_cfg)
        decisions.append(dec)
        tier_counts[dec.tier] += 1
        n_denovo += int(dec.run_denovo_v4)

    return p_arr, decisions, {
        "active": active,
        "n_mols": n,
        "mean_non_nan_feats": round(mean_non_nan, 2),
        "tier_counts": tier_counts,
        "n_denovo_v4_triggered": n_denovo,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def load_virtual_np_v2_logodds(assets: Ver24OceanBoilAssets) -> tuple[np.ndarray, dict[str, Any]]:
    """Load calibrated zero-leak 64-transform `tf_logodds_64_cleanroom.json` (fallback uniform zeros)."""
    p = assets.virtual_np_v2_priors
    if p is None or not p.is_file():
        return np.zeros(64, dtype=np.float32), {"loaded": False, "path": None}
    raw = json.loads(p.read_text(encoding="utf-8"))
    arr = np.asarray(raw.get("tf_logodds_64", raw.get("tf_logodds", np.zeros(64))), dtype=np.float32)
    if arr.shape != (64,):
        arr = np.zeros(64, dtype=np.float32)
    return arr, {"loaded": True, "path": str(p), "n_virtuals_cal": raw.get("n_virtuals_total")}


def run_ver24_c3_discovery_pipeline(
    assets: Ver24OceanBoilAssets,
    per_mol_cand_arrays: Sequence[Mapping[str, np.ndarray | Sequence[float] | None]],
    *,
    mol_specs: Sequence[Sequence[dict[str, Any]]] | None = None,
    mol_primary_nm: Sequence[float] | np.ndarray | None = None,
    t1_keysets: Sequence[set[str]] | None = None,
    is_locked_anchor: Sequence[bool] | None = None,
    ext_promoted_arr: Sequence[bool] | None = None,
    mol_pc_r1: Sequence[bool] | None = None,
    top1_conf: Sequence[float] | None = None,
    formula_cf_lp: Sequence[dict[str, float] | None] | None = None,
    prefix_formulas: Sequence[str] | None = None,
    mol_fp_prob_10226: Sequence[np.ndarray | None] | None = None,
    fp_scorer_fn: Callable[[int, Sequence[str]], np.ndarray] | None = None,
    w_cfg: Mapping[str, Any] | None = None,
    device: str = "cpu",
    num_threads: int = 4,
    deadline: float | None = None,
    execute_denovo_v4: bool = True,
) -> dict[str, Any]:
    """Unified Stream-4 C3 Discovery orchestrator: `C3 Judge v4` -> 4-Tier `Virtual NP v2` + FormulaCF-guided `DeNovo-v4`.

    Zero-collateral contract:
      - `high_conf_t1` (`is_locked_anchor` OR `p_c3 < 0.25`): `vt_k_max = 0`, `run_denovo_v4 = False` (0% C1/C2 risk!).
      - `med_uncertain` (`0.25 <= p_c3 < 0.45`): `vt_k_max = 4`, `enable_2step = False`, `enable_magma_v2 = True`.
      - `high_novelty_c3` (`p_c3 >= 0.45`, non-locked): `vt_k_max = 8`, `enable_2step = True`, `enable_magma_v2 = True`,
        AND FormulaCF-prefix-guided `DeNovo-PrefixLM-v4-411k` (`int8`) when checkpoint is present and deadline permits!
    """
    cfg = dict(VER24_CLEANROOM_WEIGHTS_OVERRIDE)
    if w_cfg:
        cfg.update(w_cfg)

    n = len(per_mol_cand_arrays)
    # Derive prefix formulas from formula_cf_lp if caller did not pass explicit prefix_formulas
    pf_list = list(prefix_formulas) if prefix_formulas is not None else [""] * n
    if prefix_formulas is None and formula_cf_lp is not None:
        for mi in range(min(n, len(formula_cf_lp))):
            fm = formula_cf_lp[mi]
            if fm:
                best_f = max(fm.items(), key=lambda kv: float(kv[1]))[0]
                pf_list[mi] = str(best_f).strip()

    p_c3, decisions, judge_info = score_batch_c3_judge_v4(
        assets,
        per_mol_cand_arrays,
        is_locked_anchor=is_locked_anchor,
        top1_conf=top1_conf,
        prefix_formulas=pf_list,
        target_prior=float(cfg.get("c3_judge_v4_target_prior", 0.20)),
        w_cfg=cfg,
        num_threads=num_threads,
    )
    tf_logodds, vt_prior_info = load_virtual_np_v2_logodds(assets)

    vt_policy_by_mol: dict[int, dict[str, Any]] = {
        dec.mol_idx: {
            "tier": dec.tier,
            "p_c3": dec.p_c3,
            "k_max": dec.vt_k_max,
            "lock_top_k": dec.vt_lock_top_k,
            "enable_2step": dec.vt_enable_2step,
            "enable_magma_v2": dec.vt_enable_magma_v2,
            "skip_vt": (dec.vt_k_max <= 0),
        }
        for dec in decisions
    }

    denovo_cands_by_mi: dict[int, list[dict[str, Any]]] = {}
    denovo_stats: dict[str, Any] = {
        "active": False,
        "reason": "not_requested",
        "n_triggered": sum(1 for d in decisions if d.run_denovo_v4),
    }

    want_dn = bool(execute_denovo_v4) and float(cfg.get("use_denovo_v4_411k", 1.0)) > 0.5
    if want_dn:
        if assets.denovo_prefixlm_v4_411k is None or not assets.denovo_prefixlm_v4_411k.is_file():
            denovo_stats["reason"] = "ckpt_pending_or_missing"
        elif mol_specs is None or mol_primary_nm is None or t1_keysets is None:
            denovo_stats["reason"] = "inputs_not_supplied"
        elif not deadline_has_budget(deadline, 240.0):
            denovo_stats["reason"] = "skipped_deadline"
        elif denovo_stats["n_triggered"] == 0:
            denovo_stats["reason"] = "no_molecules_above_p_c3_min"
        else:
            install_ver24_sdpa_guard(device=device)
            dn_mod = _import_any(("casmi_v2.denovo_stage10b_v4", "denovo_stage10b_v4"))
            lk_arr = [bool(is_locked_anchor[i]) if is_locked_anchor is not None else False for i in range(n)]
            ext_arr = [bool(ext_promoted_arr[i]) if ext_promoted_arr is not None else False for i in range(n)]
            pcr1_arr = [bool(mol_pc_r1[i]) if mol_pc_r1 is not None else False for i in range(n)]
            # Build formula_cf_lp maps from prefix_formulas if only prefix_formulas was supplied
            fcf_maps = formula_cf_lp
            if fcf_maps is None and any(pf_list):
                fcf_maps = [{pf: 0.0} if pf else None for pf in pf_list]
            denovo_cands_by_mi, dn_st = dn_mod.run_stage10b_denovo_v4_c3(
                ckpt_path=assets.denovo_prefixlm_v4_411k,
                mol_specs=mol_specs,
                mol_primary_nm=mol_primary_nm,
                mol_is_anchor=lk_arr,
                ext_promoted_arr=ext_arr,
                mol_pc_r1=pcr1_arr,
                p_c3_gen0_arr=p_c3,
                t1_keysets=t1_keysets,
                mol_fp_prob_10226=mol_fp_prob_10226,
                formula_cf_lp=fcf_maps,
                fp_scorer_fn=fp_scorer_fn,
                beam_size=int(cfg.get("denovo_v4_beam_size", 16)),
                p_c3_min=float(cfg.get("denovo_v4_p_c3_min", 0.40)),
                use_formula_cf=bool(float(cfg.get("denovo_v4_use_formulacf_prefix", 1.0)) > 0.5),
                device=device,
                deadline=deadline,
            )
            denovo_stats = dict(dn_st, active=True, n_triggered=denovo_stats["n_triggered"])
            release_memory(device)

    return {
        "p_c3": p_c3,
        "decisions": decisions,
        "judge_info": judge_info,
        "vt_tf_logodds": tf_logodds,
        "vt_prior_info": vt_prior_info,
        "vt_policy_by_mol": vt_policy_by_mol,
        "denovo_cands_by_mi": denovo_cands_by_mi,
        "denovo_stats": denovo_stats,
    }


# ===========================================================================
# 8. Exact `Stage-5 v7` (`250f`) & `Stage-10A v32` (`58f` Gate + `T2_V32`) Builders & Unified Adapters
# ===========================================================================
ISODIFF_V7_COLS: tuple[str, ...] = (
    "isodiff_list", "isodiff_comp", "isodiff_cut",
    "isodiff_z", "isodiff_wf_z", "isodiff_comp_z", "isodiff_delta_top1",
)
V7_OCEAN_COLS: tuple[str, ...] = (
    "sphr_total", "sphr_frag", "sphr_nl", "sphr_coarse", "sphr_wcos", "sphr_ent",
    "sphr_z", "sphr_wf_z", "sphr_delta_top1",
    "sphr_frag_z", "sphr_nl_z", "sphr_coarse_z", "sphr_ent_z",
    "gix_list", "gix_bi", "gix_cut", "gix_comp", "gix_z", "gix_wf_z", "gix_delta_top1",
    "msir_list", "msir_bi", "msir_margin", "msir_z", "msir_wf_z", "msir_delta_top1",
    "fsub_list", "fsub_frag_match", "fsub_sym_phys", "fsub_comp", "fsub_z", "fsub_wf_z", "fsub_delta_top1",
    "fcf411_prob", "fcf411_logp", "fcf411_phys_ll", "fcf411_z", "fcf411_delta_top1",
    "sgpt_ll_dual", "sgpt_ll_total", "sgpt_ll_mz", "sgpt_ll_frac", "sgpt_ll_unk_ce", "sgpt_ll_int",
    "sgpt_z", "sgpt_wf_z", "sgpt_delta_top1",
    "sgpt_tot_z", "sgpt_mz_z", "sgpt_frac_z", "sgpt_unk_z", "sgpt_margin_rival", "sgpt_ce_gap",
    "has_v7_ocean_cov",
)
V7_KGMON3_COLS: tuple[str, ...] = (
    "v7_xpar_neg_log_rkprod", "v7_xpar_inv_harm_rk", "v7_xpar_neg_min_rk",
    "v7_xpar_rk_std", "v7_xpar_n_top1", "v7_xpar_mean_z", "v7_xpar_wf_mean_z",
    "v7_xpar_min_z", "v7_xpar_std_z", "v7_xpar_margin_rival", "v7_xpar_sharpness",
    "v7_new6_mean_z", "v7_new6_wf_mean_z", "v7_new6_inv_harm_rk",
    "v7_new6_n_top1", "v7_new6_std_z", "v7_new6_margin_rival",
    "v7_sphr_x_fsub_agree", "v7_sgpt_x_cmg_agree", "v7_fsub_x_gix_agree",
    "v7_new6_vs_fp411_agree", "v7_active_paradigms_frac",
)
STAGE5_V7_EXTRA_COLS: tuple[str, ...] = ISODIFF_V7_COLS + V7_OCEAN_COLS + V7_KGMON3_COLS  # 83f -> 167+83 = 250f!

_LEGACY_GL_POS_COLS: tuple[str, ...] = ("gl_z", "glt_z", "glt2_z")
_LEGACY_GL_POS_WF_COLS: tuple[str, ...] = ("gl_wf_z", "glt_wf_z", "glt2_wf_z")
_LEGACY_GL_NEG_COLS: tuple[str, ...] = ("gltn_z", "glt2n_z")
_LEGACY_GL_NEG_WF_COLS: tuple[str, ...] = ("gltn_wf_z", "glt2n_wf_z")
_LEGACY_ICE_POS_COLS: tuple[str, ...] = ("ice_z", "icet_z", "icet2_z")
_LEGACY_ICE_POS_WF_COLS: tuple[str, ...] = ("ice_wf_z", "icet_wf_z", "icet2_wf_z")
_LEGACY_ICE_NEG_COLS: tuple[str, ...] = ("icetn_z", "icet2n_z")
_LEGACY_ICE_NEG_WF_COLS: tuple[str, ...] = ("icetn_wf_z", "icet2n_wf_z")


def _v7_safe_z(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    m = np.isfinite(a)
    if int(m.sum()) < 2:
        return np.zeros(len(a), dtype=np.float32)
    sd = float(np.std(a[m]))
    if sd <= 1e-8:
        return np.zeros(len(a), dtype=np.float32)
    out = np.zeros(len(a), dtype=np.float32)
    out[m] = ((a[m] - float(np.mean(a[m]))) / sd).astype(np.float32)
    return out


def _v7_safe_wf_z(x: np.ndarray, forms: Sequence[str]) -> np.ndarray:
    from collections import defaultdict

    a = np.asarray(x, dtype=np.float64)
    n = len(a)
    out = np.zeros(n, dtype=np.float32)
    if n < 2:
        return out
    by_f: dict[str, list[int]] = defaultdict(list)
    for i, fm in enumerate(forms):
        k = str(fm or "").strip()
        by_f[k if k else f"__u_{i}"].append(i)
    for idxs in by_f.values():
        if len(idxs) < 2:
            continue
        ix = np.asarray(idxs, dtype=np.int64)
        sub = a[ix]
        m = np.isfinite(sub)
        if int(m.sum()) >= 2:
            sd = float(np.std(sub[m]))
            if sd > 1e-8:
                z = np.zeros(len(ix), dtype=np.float32)
                z[m] = ((sub[m] - float(np.mean(sub[m]))) / sd).astype(np.float32)
                out[ix] = z
    return out


def _v7_delta_top1(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    m = np.isfinite(a)
    if not m.any():
        return np.full(len(a), np.nan, dtype=np.float32)
    mx = float(np.max(a[m]))
    out = np.full(len(a), np.nan, dtype=np.float32)
    out[m] = (a[m] - mx).astype(np.float32)
    return out


def _v7_margin_rival(x: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.asarray(x, dtype=np.float64)
    n = len(a)
    m = np.isfinite(a)
    if int(m.sum()) < 2:
        return np.zeros(n, dtype=np.float32), 0.0
    sd = max(float(np.std(a[m])), 1e-6)
    vals = np.sort(a[m])[::-1]
    t1, t2 = float(vals[0]), float(vals[1])
    g = np.where(m, (a - t1) / sd, -4.0).astype(np.float32)
    best_i = int(np.argmax(np.where(m, a, -1e18)))
    g[best_i] = float((t1 - t2) / sd)
    return g, float(np.clip((t1 - t2) / sd, 0.0, 10.0))


def apply_gl411_ice411_dropin_to_mol_matrix(
    X_mol: np.ndarray,
    forms: Sequence[str],
    feat_names: Sequence[str],
    *,
    gl411_pos: np.ndarray | None = None,
    gl411_neg: np.ndarray | None = None,
    ice411_pos: np.ndarray | None = None,
    ice411_neg: np.ndarray | None = None,
    align_mode: str = "blend50_both_rawz",
) -> np.ndarray:
    """Clean per-molecule orthogonal simulator blend (`blend50_both_rawz` = `z_mol(0.5*z_legacy + 0.5*z_411k)`) or drop-in."""
    X = np.asarray(X_mol, dtype=np.float32).copy()
    fidx = {c: i for i, c in enumerate(feat_names)}

    def _align(new_raw: np.ndarray, ref_col: str) -> tuple[np.ndarray, np.ndarray]:
        fin = np.isfinite(new_raw)
        if int(fin.sum()) < 2 or float(np.std(new_raw[fin])) <= 1e-8:
            return np.zeros(len(new_raw), dtype=np.float32), np.zeros(len(new_raw), dtype=np.float32)
        zn = _v7_safe_z(new_raw)
        if align_mode == "blend50_both_rawz" and ref_col in fidx:
            ref = X[:, fidx[ref_col]]
            rf = np.isfinite(ref)
            if int(rf.sum()) >= 2 and float(np.std(ref[rf])) > 1e-8:
                z_leg = _v7_safe_z(ref)
                raw_mix = 0.5 * z_leg + 0.5 * zn
                return _v7_safe_z(raw_mix), _v7_safe_wf_z(raw_mix, forms)
        elif align_mode == "rank_gauss_match" and ref_col in fidx:
            ref = X[:, fidx[ref_col]]
            rf = np.isfinite(ref)
            lsd = float(np.std(ref[rf])) if int(rf.sum()) >= 2 else 1.0
            if lsd > 1e-4:
                zn = (zn * lsd).astype(np.float32)
        return zn, _v7_safe_wf_z(new_raw, forms)

    has_gp = gl411_pos is not None and int(np.isfinite(gl411_pos).sum()) >= 2
    has_gn = gl411_neg is not None and int(np.isfinite(gl411_neg).sum()) >= 2
    has_ip = ice411_pos is not None and int(np.isfinite(ice411_pos).sum()) >= 2
    has_in = ice411_neg is not None and int(np.isfinite(ice411_neg).sum()) >= 2

    if has_gp:
        gz, gwf = _align(np.asarray(gl411_pos, dtype=np.float32), "glt_z")
        for c in _LEGACY_GL_POS_COLS:
            if c in fidx:
                X[:, fidx[c]] = gz
        for c in _LEGACY_GL_POS_WF_COLS:
            if c in fidx:
                X[:, fidx[c]] = gwf
    if has_gn:
        gnz, gnwf = _align(np.asarray(gl411_neg, dtype=np.float32), "gltn_z")
        for c in _LEGACY_GL_NEG_COLS:
            if c in fidx:
                X[:, fidx[c]] = gnz
        for c in _LEGACY_GL_NEG_WF_COLS:
            if c in fidx:
                X[:, fidx[c]] = gnwf
    if has_ip:
        iz, iwf = _align(np.asarray(ice411_pos, dtype=np.float32), "icet_z")
        for c in _LEGACY_ICE_POS_COLS:
            if c in fidx:
                X[:, fidx[c]] = iz
        for c in _LEGACY_ICE_POS_WF_COLS:
            if c in fidx:
                X[:, fidx[c]] = iwf
    if has_in:
        inz, inwf = _align(np.asarray(ice411_neg, dtype=np.float32), "icetn_z")
        for c in _LEGACY_ICE_NEG_COLS:
            if c in fidx:
                X[:, fidx[c]] = inz
        for c in _LEGACY_ICE_NEG_WF_COLS:
            if c in fidx:
                X[:, fidx[c]] = inwf

    if (has_gp or has_ip) and all(k in fidx for k in ("sim_pos_wf_mean", "glt_wf_z", "icet_wf_z")):
        X[:, fidx["sim_pos_wf_mean"]] = 0.5 * (X[:, fidx["glt_wf_z"]] + X[:, fidx["icet_wf_z"]])
    if (has_gn or has_in) and all(k in fidx for k in ("sim_neg_wf_mean", "gltn_wf_z", "icetn_wf_z")):
        X[:, fidx["sim_neg_wf_mean"]] = 0.5 * (X[:, fidx["gltn_wf_z"]] + X[:, fidx["icetn_wf_z"]])
    return X


def append_stage5_v7_features(
    X5_v6: np.ndarray,
    forms: Sequence[str],
    smis: Sequence[str],
    *,
    v6_feature_names: Sequence[str],
    stage6_ocean_results: Mapping[str, Mapping[str, list[dict[str, float]]]] | None = None,
    mol_idx: int = 0,
    fcf411_scores_mol: Mapping[str, Any] | None = None,
    gl411_pos_map: Mapping[str, float] | None = None,
    gl411_neg_map: Mapping[str, float] | None = None,
    ice411_pos_map: Mapping[str, float] | None = None,
    ice411_neg_map: Mapping[str, float] | None = None,
    gl_ice_align_mode: str = "z_exact",
) -> np.ndarray:
    """Bit-exact `167f Stage-5 v6 -> 250f Stage-5 v7 KGMON` feature builder for ONE molecule!

    Optionally applies clean z/wf_z drop-in alignment for `GLACIER-411k-Full` & `ICEBERG-411k-Full`!
    """
    from scipy.stats import rankdata

    Xv6 = np.asarray(X5_v6, dtype=np.float32)
    k = int(Xv6.shape[0])
    if k == 0:
        return np.zeros((0, Xv6.shape[1] + len(STAGE5_V7_EXTRA_COLS)), dtype=np.float32)

    if any(m is not None for m in (gl411_pos_map, gl411_neg_map, ice411_pos_map, ice411_neg_map)):
        Xv6 = apply_gl411_ice411_dropin_to_mol_matrix(
            Xv6,
            forms,
            v6_feature_names,
            gl411_pos=np.array([gl411_pos_map.get(s, np.nan) for s in smis], dtype=np.float32) if gl411_pos_map else None,
            gl411_neg=np.array([gl411_neg_map.get(s, np.nan) for s in smis], dtype=np.float32) if gl411_neg_map else None,
            ice411_pos=np.array([ice411_pos_map.get(s, np.nan) for s in smis], dtype=np.float32) if ice411_pos_map else None,
            ice411_neg=np.array([ice411_neg_map.get(s, np.nan) for s in smis], dtype=np.float32) if ice411_neg_map else None,
            align_mode=gl_ice_align_mode,
        )

    cols: dict[str, np.ndarray] = {c: np.full(k, np.nan, dtype=np.float32) for c in STAGE5_V7_EXTRA_COLS}
    res = stage6_ocean_results or {}

    def _pull_map(fam: str, subkey: str) -> np.ndarray:
        f_d = res.get(fam)
        if not f_d or subkey not in f_d or mol_idx >= len(f_d[subkey]) or not f_d[subkey][mol_idx]:
            return np.full(k, np.nan, dtype=np.float32)
        mp = f_d[subkey][mol_idx]
        return np.array([float(mp.get(s, np.nan)) for s in smis], dtype=np.float32)

    # 1. IsomerDiff-411k
    iso_l = _pull_map("isomer_diff_411k", "list_score")
    iso_c = _pull_map("isomer_diff_411k", "comp_margin")
    iso_u = _pull_map("isomer_diff_411k", "cut_score")
    cols["isodiff_list"], cols["isodiff_comp"], cols["isodiff_cut"] = iso_l, iso_c, iso_u
    if int(np.isfinite(iso_l).sum()) >= 2:
        cols["isodiff_z"] = _v7_safe_z(iso_l)
        cols["isodiff_wf_z"] = _v7_safe_wf_z(iso_l, forms)
        cols["isodiff_comp_z"] = _v7_safe_z(iso_c)
        cols["isodiff_delta_top1"] = _v7_delta_top1(iso_l)

    # 2. SpecPred-HR-411k (13f)
    for dst, sk in (("sphr_total", "total"), ("sphr_frag", "frag"), ("sphr_nl", "nl"), ("sphr_coarse", "coarse"), ("sphr_wcos", "wcos"), ("sphr_ent", "ent")):
        cols[dst] = _pull_map("specpred_hr_411k", sk)
    if int(np.isfinite(cols["sphr_total"]).sum()) >= 2:
        cols["sphr_z"] = _v7_safe_z(cols["sphr_total"])
        cols["sphr_wf_z"] = _v7_safe_wf_z(cols["sphr_total"], forms)
        cols["sphr_delta_top1"] = _v7_delta_top1(cols["sphr_total"])
        cols["sphr_frag_z"] = _v7_safe_z(cols["sphr_frag"])
        cols["sphr_nl_z"] = _v7_safe_z(cols["sphr_nl"])
        cols["sphr_coarse_z"] = _v7_safe_z(cols["sphr_coarse"])
        cols["sphr_ent_z"] = _v7_safe_z(cols["sphr_ent"])

    # 3. Graphormer-IsomerX-411k (7f)
    for dst, sk in (("gix_list", "list_score"), ("gix_bi", "bi_cos"), ("gix_cut", "cut_score"), ("gix_comp", "comp_margin")):
        cols[dst] = _pull_map("graphormer_isomerx_411k", sk)
    if int(np.isfinite(cols["gix_list"]).sum()) >= 2:
        cols["gix_z"] = _v7_safe_z(cols["gix_list"])
        cols["gix_wf_z"] = _v7_safe_wf_z(cols["gix_list"], forms)
        cols["gix_delta_top1"] = _v7_delta_top1(cols["gix_list"])

    # 4. MultiSpec-IsomerResNet-411k (6f)
    for dst, sk in (("msir_list", "list_score"), ("msir_bi", "bi_cos"), ("msir_margin", "cos_margin")):
        cols[dst] = _pull_map("multispec_isomer_resnet_411k", sk)
    if int(np.isfinite(cols["msir_list"]).sum()) >= 2:
        cols["msir_z"] = _v7_safe_z(cols["msir_list"])
        cols["msir_wf_z"] = _v7_safe_wf_z(cols["msir_list"], forms)
        cols["msir_delta_top1"] = _v7_delta_top1(cols["msir_list"])

    # 5. FragSubstruct-CrossEnc-411k (7f)
    for dst, sk in (("fsub_list", "list_score"), ("fsub_frag_match", "frag_match"), ("fsub_sym_phys", "sym_phys"), ("fsub_comp", "comp_margin")):
        cols[dst] = _pull_map("fragsubstruct_crossenc_411k", sk)
    if int(np.isfinite(cols["fsub_list"]).sum()) >= 2:
        cols["fsub_z"] = _v7_safe_z(cols["fsub_list"])
        cols["fsub_wf_z"] = _v7_safe_wf_z(cols["fsub_list"], forms)
        cols["fsub_delta_top1"] = _v7_delta_top1(cols["fsub_list"])

    # 6. FormulaCF-411k (5f)
    if fcf411_scores_mol and fcf411_scores_mol.get("top_formulas"):
        fm_p_map: dict[str, float] = {}
        fm_ll_map: dict[str, float] = {}
        t_fms = list(fcf411_scores_mol.get("top_formulas", ()))
        p_ord = fcf411_scores_mol.get("posterior_probs")
        ll_ord = fcf411_scores_mol.get("physics_ll")
        order_ix = fcf411_scores_mol.get("order")
        if p_ord is not None and ll_ord is not None and order_ix is not None:
            for r_i, o_i in enumerate(order_ix):
                fm_s = str(t_fms[r_i]).strip()
                fm_p_map[fm_s] = float(p_ord[int(o_i)])
                fm_ll_map[fm_s] = float(ll_ord[int(o_i)])
        if fm_p_map:
            probs = np.array([fm_p_map.get(str(fm).strip(), 0.0) for fm in forms], dtype=np.float32)
            lls = np.array([fm_ll_map.get(str(fm).strip(), -20.0) for fm in forms], dtype=np.float32)
            cols["fcf411_prob"] = probs
            cols["fcf411_logp"] = np.log(np.maximum(probs, 1e-6)).astype(np.float32)
            cols["fcf411_phys_ll"] = lls
            cols["fcf411_z"] = _v7_safe_z(lls)
            cols["fcf411_delta_top1"] = _v7_delta_top1(lls)

    # 7. SpecGPT-Storyteller-411k (14f)
    for dst, sk in (
        ("sgpt_ll_dual", "gpt_ll_dual"), ("sgpt_ll_total", "gpt_ll_total"),
        ("sgpt_ll_mz", "gpt_ll_mz"), ("sgpt_ll_frac", "gpt_ll_frac"),
        ("sgpt_ll_unk_ce", "gpt_ll_unk_ce"), ("sgpt_ll_int", "gpt_ll_int"),
    ):
        cols[dst] = _pull_map("specgpt_storyteller_411k", sk)
    with np.errstate(all="ignore"):
        cols["sgpt_ce_gap"] = (cols["sgpt_ll_total"] - cols["sgpt_ll_unk_ce"]).astype(np.float32)
    if int(np.isfinite(cols["sgpt_ll_dual"]).sum()) >= 2:
        cols["sgpt_z"] = _v7_safe_z(cols["sgpt_ll_dual"])
        cols["sgpt_wf_z"] = _v7_safe_wf_z(cols["sgpt_ll_dual"], forms)
        cols["sgpt_delta_top1"] = _v7_delta_top1(cols["sgpt_ll_dual"])
        cols["sgpt_tot_z"] = _v7_safe_z(cols["sgpt_ll_total"])
        cols["sgpt_mz_z"] = _v7_safe_z(cols["sgpt_ll_mz"])
        cols["sgpt_frac_z"] = _v7_safe_z(cols["sgpt_ll_frac"])
        cols["sgpt_unk_z"] = _v7_safe_z(cols["sgpt_ll_unk_ce"])
        cols["sgpt_margin_rival"], _ = _v7_margin_rival(cols["sgpt_ll_dual"])

    ocean_any = (
        np.isfinite(cols["sphr_total"]) | np.isfinite(cols["gix_list"]) | np.isfinite(cols["msir_list"])
        | np.isfinite(cols["fsub_list"]) | np.isfinite(cols["fcf411_prob"]) | np.isfinite(cols["sgpt_ll_dual"])
    )
    cols["has_v7_ocean_cov"] = ocean_any.astype(np.float32)

    # 8. KGMON #3 Cross-Paradigm Group-Relative Features (22f)
    for kc in V7_KGMON3_COLS:
        cols[kc] = np.zeros(k, dtype=np.float32)

    v6_idx = {c: i for i, c in enumerate(v6_feature_names)}

    def _v6c(cname: str) -> np.ndarray:
        return Xv6[:, v6_idx[cname]] if cname in v6_idx else np.full(k, np.nan, dtype=np.float32)

    if k >= 2:
        with np.errstate(all="ignore"):
            fp411_z = np.nanmean(np.stack([_v6c("v7_411k_z_logit"), _v6c("dm4_411k_z_logit"), _v6c("v9_411k_z_logit")], axis=1), axis=1).astype(np.float32)
            fp411_wf = np.nanmean(np.stack([_v6c("v7_411k_wf_z_logit"), _v6c("dm4_411k_wf_z_logit"), _v6c("v9_411k_wf_z_logit")], axis=1), axis=1).astype(np.float32)
        all11_z = [
            fp411_z, _v6c("cmg_z"), _v6c("cmp_z"), _v6c("spg_z"), _v6c("magma_comp_zn"),
            cols["isodiff_z"], cols["sphr_z"], cols["gix_z"], cols["msir_z"], cols["fsub_z"], cols["sgpt_z"],
        ]
        all11_wf = [
            fp411_wf, _v6c("cmg_wf_z"), _v6c("cmp_wf_z"), _v6c("spg_wf_z"), _v6c("magma_comp_wf_zn"),
            cols["isodiff_wf_z"], cols["sphr_wf_z"], cols["gix_wf_z"], cols["msir_wf_z"], cols["fsub_wf_z"], cols["sgpt_wf_z"],
        ]
        rks, zs, wfs = [], [], []
        n_t1 = np.zeros(k, dtype=np.float32)
        for az, awf in zip(all11_z, all11_wf):
            fin = np.isfinite(az)
            if int(fin.sum()) >= 2 and float(np.std(az[fin])) > 1e-6:
                rk = (k + 1.0) - rankdata(np.where(fin, az, -1e18), method="average")
                rks.append(rk.astype(np.float64))
                zs.append(np.where(fin, az, 0.0).astype(np.float64))
                wfs.append(np.where(np.isfinite(awf), awf, 0.0).astype(np.float64))
                mx = float(np.max(az[fin]))
                n_t1 += (fin & (az >= mx - 1e-7)).astype(np.float32)
        cols["v7_active_paradigms_frac"][:] = float(len(rks)) / float(len(all11_z))
        if rks:
            R, Z, W = np.stack(rks, axis=1), np.stack(zs, axis=1), np.stack(wfs, axis=1)
            mz = np.mean(Z, axis=1)
            mg_all, sh_all = _v7_margin_rival(mz)
            cols["v7_xpar_neg_log_rkprod"] = (-np.mean(np.log(np.maximum(R, 1.0)), axis=1)).astype(np.float32)
            cols["v7_xpar_inv_harm_rk"] = np.mean(1.0 / np.maximum(R, 1.0), axis=1).astype(np.float32)
            cols["v7_xpar_neg_min_rk"] = (-np.min(R, axis=1)).astype(np.float32)
            cols["v7_xpar_rk_std"] = (np.std(R, axis=1) / max(float(k), 1.0)).astype(np.float32)
            cols["v7_xpar_n_top1"] = (n_t1 / float(len(rks))).astype(np.float32)
            cols["v7_xpar_mean_z"] = mz.astype(np.float32)
            cols["v7_xpar_wf_mean_z"] = np.mean(W, axis=1).astype(np.float32)
            cols["v7_xpar_min_z"] = np.min(Z, axis=1).astype(np.float32)
            cols["v7_xpar_std_z"] = np.std(Z, axis=1).astype(np.float32)
            cols["v7_xpar_margin_rival"] = mg_all
            cols["v7_xpar_sharpness"][:] = sh_all

        new6_z = [cols["sphr_z"], cols["gix_z"], cols["msir_z"], cols["fsub_z"], cols["sgpt_z"], cols["isodiff_z"]]
        new6_wf = [cols["sphr_wf_z"], cols["gix_wf_z"], cols["msir_wf_z"], cols["fsub_wf_z"], cols["sgpt_wf_z"], cols["isodiff_wf_z"]]
        nrks, nzs, nwfs = [], [], []
        nt1 = np.zeros(k, dtype=np.float32)
        for az, awf in zip(new6_z, new6_wf):
            fin = np.isfinite(az)
            if int(fin.sum()) >= 2 and float(np.std(az[fin])) > 1e-6:
                rk = (k + 1.0) - rankdata(np.where(fin, az, -1e18), method="average")
                nrks.append(rk.astype(np.float64))
                nzs.append(np.where(fin, az, 0.0).astype(np.float64))
                nwfs.append(np.where(np.isfinite(awf), awf, 0.0).astype(np.float64))
                mx = float(np.max(az[fin]))
                nt1 += (fin & (az >= mx - 1e-7)).astype(np.float32)
        if nrks:
            NR, NZ, NW = np.stack(nrks, axis=1), np.stack(nzs, axis=1), np.stack(nwfs, axis=1)
            nmz = np.mean(NZ, axis=1)
            nmg, _ = _v7_margin_rival(nmz)
            cols["v7_new6_mean_z"] = nmz.astype(np.float32)
            cols["v7_new6_wf_mean_z"] = np.mean(NW, axis=1).astype(np.float32)
            cols["v7_new6_inv_harm_rk"] = np.mean(1.0 / np.maximum(NR, 1.0), axis=1).astype(np.float32)
            cols["v7_new6_n_top1"] = (nt1 / float(len(nrks))).astype(np.float32)
            cols["v7_new6_std_z"] = np.std(NZ, axis=1).astype(np.float32)
            cols["v7_new6_margin_rival"] = nmg

        def _mul0(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.where(np.isfinite(a) & np.isfinite(b), np.clip(a, -4.0, 4.0) * np.clip(b, -4.0, 4.0), 0.0).astype(np.float32)

        cols["v7_sphr_x_fsub_agree"] = _mul0(cols["sphr_z"], cols["fsub_z"])
        cols["v7_sgpt_x_cmg_agree"] = _mul0(cols["sgpt_z"], _v6c("cmg_z"))
        cols["v7_fsub_x_gix_agree"] = _mul0(cols["fsub_z"], cols["gix_z"])
        cols["v7_new6_vs_fp411_agree"] = _mul0(cols["v7_new6_mean_z"], fp411_z)

    M_v7 = np.column_stack([cols[c] for c in STAGE5_V7_EXTRA_COLS]).astype(np.float32)
    return np.hstack([Xv6, M_v7]).astype(np.float32)


def _eval_stage5_tabm_ple_sd(sd: Mapping[str, Any], X_net_norm: np.ndarray) -> np.ndarray:
    """Standalone pure-PyTorch inference for serialized `Stage5TabMPLE` `state_dict` (ZERO trainer import!)."""
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        xf = torch.from_numpy(np.asarray(X_net_norm, dtype=np.float32))
        n = xf.shape[0]
        xd = xf.index_select(-1, sd["dark_idx"].long())
        ang = xd.unsqueeze(-1) * sd["ple_freq"].float().unsqueeze(0)
        ple = torch.cat([xd, torch.sin(ang).reshape(n, -1), torch.cos(ang).reshape(n, -1)], dim=-1)
        h0 = F.linear(ple, sd["d_in_proj.weight"].float(), sd["d_in_proj.bias"].float())
        d_hid = int(h0.shape[-1])
        h0 = F.silu(F.layer_norm(h0, (d_hid,), sd["d_ln1.weight"].float(), sd["d_ln1.bias"].float()))
        hk = h0.unsqueeze(1) * sd["d_r1"].float().unsqueeze(0)
        hk = F.linear(hk, sd["d_fc2.weight"].float(), sd["d_fc2.bias"].float())
        hk = F.silu(F.layer_norm(hk, (int(hk.shape[-1]),), sd["d_ln2.weight"].float(), sd["d_ln2.bias"].float()))
        hk = hk * sd["d_r2"].float().unsqueeze(0)
        y_dark = F.linear(hk, sd["d_out.weight"].float(), sd["d_out.bias"].float()).squeeze(-1)

        xm = torch.cat([xf.index_select(-1, sd["pos_idx"].long()), -xf.index_select(-1, sd["neg_idx"].long())], dim=-1)
        r1 = F.softplus(sd["m_r1"].float()) + 0.1
        w1 = F.softplus(sd["m_w1"].float())
        w2 = F.softplus(sd["m_w2"].float())
        r2 = F.softplus(sd["m_r2"].float()) + 0.1
        sk = F.softplus(sd["m_skip"].float())
        hm = F.softplus(F.linear(xm.unsqueeze(1) * r1.unsqueeze(0), w1) + sd["m_b1"].float().unsqueeze(0)) * r2.unsqueeze(0)
        y_mono = F.linear(hm, w2).squeeze(-1) + F.linear(xm, sk)
        return (sd["bias"].float() + y_dark + y_mono).mean(dim=-1).numpy().astype(np.float32)


class UnifiedStage5V7Adapter:
    """Unified Champion Stage-5 adapter: `(1 - alpha) * Stage-5 v6 + alpha * Stage-5 v7_HC` (`alpha=0.35`, 0/2800 mono)."""

    def __init__(
        self,
        assets: Ver24OceanBoilAssets,
        *,
        allowed_folds: Sequence[int] | None = None,
        device: str = "cpu",
    ) -> None:
        self.version: str = "none"
        self.feature_names: tuple[str, ...] = ()
        self.v6_feature_names: tuple[str, ...] = ()
        self.is_v7: bool = False
        self.has_v6_blend: bool = False
        self.atlas_min_cov_frac: float = 0.95
        self.backend: Any = None
        self.v6_backend: Any = None
        self.model_dir: Path | None = None

        v7_meta_p = None
        if assets.stage5_v7_dir is not None:
            for cand_m in ("stage5_v7_kgmon_meta.json", "stage5_v7_meta.json"):
                if (assets.stage5_v7_dir / cand_m).is_file():
                    v7_meta_p = assets.stage5_v7_dir / cand_m
                    break

        # Load Stage-5 v6 (`167f`) whenever available (used BOTH as standalone fallback AND for champion 0.65*v6 + 0.35*v7_HC blend!)
        if assets.stage5_v6_fallback_dir is not None and (assets.stage5_v6_fallback_dir / "stage5_v6_meta.json").is_file():
            v23_mod = _import_any(("casmi_v2.ver23_physics_network_addon", "ver23_physics_network_addon"))
            ff = int(allowed_folds[0]) if (allowed_folds is not None and len(allowed_folds) == 1) else None
            self.v6_backend = v23_mod.Stage5MetaRankerV6Ensemble(
                assets.stage5_v6_fallback_dir,
                fold_filter=ff,
            )
            self.v6_feature_names = tuple(self.v6_backend.features)
            self.has_v6_blend = True

        if v7_meta_p is not None:
            self.model_dir = assets.stage5_v7_dir
            self._load_v7_bundle(assets.stage5_v7_dir, v7_meta_p, allowed_folds=allowed_folds, device=device)
            self.is_v7 = True
            if self.has_v6_blend:
                self.version = f"champion_blend(v6+{self.version})"
        elif self.v6_backend is not None:
            self.model_dir = assets.stage5_v6_fallback_dir
            self.backend = self.v6_backend
            self.version = f"fallback:{self.v6_backend.version}"
            self.feature_names = tuple(self.v6_backend.features)
            self.atlas_min_cov_frac = float(getattr(self.v6_backend, "atlas_min_cov_frac", 0.95))
            self.is_v7 = False
        else:
            raise FileNotFoundError("Neither Stage-5 v7 nor Stage-5 v6 fallback bundle found in assets!")

    @staticmethod
    def _get_fold_items(container: Any, f: int) -> list[Any]:
        if isinstance(container, dict):
            val = container.get(f, container.get(str(f), ()))
            return list(val) if isinstance(val, (list, tuple)) else ([val] if val else [])
        if isinstance(container, (list, tuple)) and 0 <= f < len(container):
            val = container[f]
            return list(val) if isinstance(val, (list, tuple)) else ([val] if val else [])
        return []

    def _load_v7_bundle(
        self,
        model_dir: Path,
        meta_path: Path,
        *,
        allowed_folds: Sequence[int] | None,
        device: str,
    ) -> None:
        import lightgbm as lgb
        import torch

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.version = str(meta.get("version", "stage5_v7_kgmon_2026"))
        self.feature_names = tuple(meta["features"])
        self.atlas_min_cov_frac = float(meta.get("atlas_min_cov_frac", 0.95))
        af = sorted(set(int(f) for f in allowed_folds)) if allowed_folds is not None else [0, 1, 2, 3, 4]

        lgb_models: list[Any] = []
        xgb_models: list[Any] = []
        for f in af:
            for suf in ("a", "b", ""):
                lp = model_dir / (f"lgb_fold{f}_{suf}.txt" if suf else f"lgb_fold{f}.txt")
                if lp.is_file():
                    lgb_models.append(lgb.Booster(model_file=str(lp)))
            for suf in ("a", "b", ""):
                for ext in (".ubj", ".json"):
                    xp = model_dir / (f"xgb_fold{f}_{suf}{ext}" if suf else f"xgb_fold{f}{ext}")
                    if xp.is_file():
                        import xgboost as xgb

                        bst = xgb.Booster()
                        bst.load_model(str(xp))
                        bst.set_param({"nthread": 4})
                        xgb_models.append(bst)
                        break

        tabm_sds: list[dict[str, Any]] = []
        setnet_models: list[Any] = []
        ridge_models: list[dict[str, Any]] = []
        net_col_idxs = list(meta.get("net_col_indices", range(len(self.feature_names))))
        feat_mu = np.asarray(meta.get("feat_mu", np.zeros(len(self.feature_names))), dtype=np.float32)
        feat_sd = np.asarray(meta.get("feat_sd", np.ones(len(self.feature_names))), dtype=np.float32)

        nr_pt = model_dir / "stage5_v7_neural_and_ridge.pt"
        if nr_pt.is_file():
            pt = torch.load(str(nr_pt), map_location="cpu", weights_only=False)
            net_col_idxs = list(pt.get("net_col_idxs", net_col_idxs))
            net_dark = tuple(pt["net_dark_idxs"])
            tm_folds = pt.get("tabm_folds", ())
            rg_folds = pt.get("ridge_folds", ())
            sn_folds = pt.get("setnet_folds", ())
            for f in af:
                tabm_sds.extend(self._get_fold_items(tm_folds, f))
                ridge_models.extend(self._get_fold_items(rg_folds, f))
            has_sn = any(self._get_fold_items(sn_folds, f) for f in af)
            if has_sn:
                from .stage_c.stage5_v3_ranker import SetAttnListNetV5V3
                from .stage_c.stage5_v4_ranker import (
                    STAGE5_V4_ATLAS_MONO_IDXS, STAGE5_V4_LIB_MONO_IDXS,
                    STAGE5_V4_NEG_MONO_IDXS, STAGE5_V4_POP_MONO_IDXS, STAGE5_V4_SP_MONO_IDXS,
                )

                n_net = len(net_col_idxs)
                for f in af:
                    for sd in self._get_fold_items(sn_folds, f):
                        m = SetAttnListNetV5V3(
                            n_feat=n_net, d=96, n_heads=4, n_layers=2, dropout=0.0,
                            lib_hidden=24, atlas_hidden=6, pop_hidden=8,
                            dark_idxs=net_dark, sp_idxs=STAGE5_V4_SP_MONO_IDXS,
                            lib_idxs=STAGE5_V4_LIB_MONO_IDXS, atlas_idxs=STAGE5_V4_ATLAS_MONO_IDXS,
                            pop_idxs=STAGE5_V4_POP_MONO_IDXS, neg_idxs=STAGE5_V4_NEG_MONO_IDXS,
                        ).eval()
                        m.load_state_dict(sd)
                        setnet_models.append(m)

        # Strictly prefer `weights_hill_climb_full` (`v7_HC` champion!) over generic weights_final
        weights = dict(
            meta.get("weights_hill_climb_full")
            or meta.get("weights_final")
            or meta.get("family_weights")
            or {"lgb": 0.55, "xgb": 0.30, "s_param": 0.15}
        )
        self.backend = {
            "kind": "v7_kgmon",
            "meta": meta,
            "lgb": lgb_models,
            "xgb": xgb_models,
            "tabm_sds": tabm_sds,
            "setnet": setnet_models,
            "ridge": ridge_models,
            "net_col_idxs": np.asarray(net_col_idxs, dtype=np.int64),
            "feat_mu": feat_mu,
            "feat_sd": feat_sd,
            "weights": weights,
            "device": str(device),
        }

    def score_molecule_matrix(self, X: np.ndarray, *, s_param: np.ndarray | None = None) -> np.ndarray:
        """Score `[K, F]` candidate feature matrix cleanly across Stage-5 v7 KGMON (5 families) OR Stage-5 v6."""
        import torch

        Xf = np.asarray(X, dtype=np.float32)
        if len(Xf) == 0:
            return np.zeros(0, dtype=np.float32)
        if not isinstance(self.backend, dict):
            sp = np.zeros(len(Xf), dtype=np.float32) if s_param is None else np.asarray(s_param, dtype=np.float32)
            return np.asarray(self.backend.predict_shortlist(Xf, sp), dtype=np.float32)
        if len(Xf) < 2:
            return np.zeros(len(Xf), dtype=np.float32)

        b = self.backend
        ws = b["weights"]
        acc = np.zeros(len(Xf), dtype=np.float64)
        wsum = 0.0

        if b["lgb"] and float(ws.get("lgb", 0.0)) > 0.0:
            wl = float(ws["lgb"])
            sc_l = _v7_safe_z(np.mean([_v7_safe_z(m.predict(Xf, num_threads=4)) for m in b["lgb"]], axis=0))
            acc += wl * sc_l
            wsum += wl

        if b["xgb"] and float(ws.get("xgb", 0.0)) > 0.0:
            import xgboost as xgb

            wx = float(ws["xgb"])
            dm = xgb.DMatrix(Xf)
            sc_x = _v7_safe_z(np.mean([_v7_safe_z(m.predict(dm)) for m in b["xgb"]], axis=0))
            acc += wx * sc_x
            wsum += wx

        if (b["tabm_sds"] and float(ws.get("tabm", 0.0)) > 0.0) or (b["setnet"] and float(ws.get("setnet", 0.0)) > 0.0):
            ix = b["net_col_idxs"]
            raw_n = (Xf[:, ix] - b["feat_mu"][ix]) / np.maximum(b["feat_sd"][ix], 1e-6)
            Xn = np.clip(np.where(np.isfinite(raw_n), raw_n, 0.0), -8.0, 8.0).astype(np.float32)
            if b["tabm_sds"] and float(ws.get("tabm", 0.0)) > 0.0:
                wt = float(ws["tabm"])
                sc_t = _v7_safe_z(np.mean([_v7_safe_z(_eval_stage5_tabm_ple_sd(sd, Xn)) for sd in b["tabm_sds"]], axis=0))
                acc += wt * sc_t
                wsum += wt
            if b["setnet"] and float(ws.get("setnet", 0.0)) > 0.0:
                wn = float(ws["setnet"])
                xt = torch.from_numpy(Xn)[None]
                with torch.inference_mode():
                    sc_n = _v7_safe_z(np.mean([_v7_safe_z(m(xt)[0].float().numpy()) for m in b["setnet"]], axis=0))
                acc += wn * sc_n
                wsum += wn

        if b["ridge"] and float(ws.get("ridge", 0.0)) > 0.0:
            wr = float(ws["ridge"])
            rp_l = []
            for rm in b["ridge"]:
                mu_r = np.asarray(rm.get("mu", b["feat_mu"]), dtype=np.float32)
                sd_r = np.asarray(rm.get("sd", b["feat_sd"]), dtype=np.float32)
                xr = np.clip(np.where(np.isfinite(Xf), (Xf - mu_r) / np.maximum(sd_r, 1e-6), 0.0), -8.0, 8.0)
                rp_l.append(_v7_safe_z(xr @ np.asarray(rm["w"], dtype=np.float64)))
            acc += wr * _v7_safe_z(np.mean(rp_l, axis=0))
            wsum += wr

        if float(ws.get("s_param", 0.0)) > 0.0:
            wsp = float(ws["s_param"])
            sc_sp = _v7_safe_z(s_param) if s_param is not None else _v7_safe_z(Xf[:, 0])
            acc += wsp * sc_sp
            wsum += wsp

        return (acc / max(wsum, 1e-8)).astype(np.float32)

    def score_champion_blend(
        self,
        X_v6_aligned: np.ndarray,
        X_v7: np.ndarray | None = None,
        *,
        s_param: np.ndarray | None = None,
        alpha_v7: float = 0.35,
    ) -> np.ndarray:
        """VER24 Stage-5 Champion: `(1 - alpha) * z(Stage-5 v6) + alpha * z(Stage-5 v7_HC)` (`0/2,800` monotone!)."""
        sp = np.zeros(len(X_v6_aligned), dtype=np.float32) if s_param is None else np.asarray(s_param, dtype=np.float32)
        a7 = float(np.clip(alpha_v7, 0.0, 1.0))
        if (not self.is_v7) or X_v7 is None or a7 <= 1e-6:
            if self.v6_backend is not None:
                return np.asarray(self.v6_backend.predict_shortlist(np.asarray(X_v6_aligned, dtype=np.float32), sp), dtype=np.float32)
            return self.score_molecule_matrix(X_v6_aligned, s_param=sp)
        s7 = self.score_molecule_matrix(X_v7, s_param=sp)
        if self.v6_backend is None or a7 >= 1.0 - 1e-6:
            return s7
        s6 = np.asarray(self.v6_backend.predict_shortlist(np.asarray(X_v6_aligned, dtype=np.float32), sp), dtype=np.float32)
        return ((1.0 - a7) * _v7_safe_z(s6) + a7 * _v7_safe_z(s7)).astype(np.float32)


def _eval_kgmon_tabm_ple_sd(sd: Mapping[str, Any], X_rg: np.ndarray) -> np.ndarray:
    """Standalone pure-PyTorch inference for serialized `MonotoneTabMPLE` `state_dict` (zero trainer import!)."""
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        x = torch.from_numpy(np.asarray(X_rg, dtype=np.float32))
        n = x.shape[0]
        pos_idx = sd["pos_idx"].long()
        neg_idx = sd["neg_idx"].long()
        free_idx = sd["free_idx"].long()
        k_ens = int(sd["m_b1"].shape[0]) if "m_b1" in sd else int(sd["f_r1"].shape[0])
        out = sd["bias"].float().view(1, 1).expand(n, k_ens).clone()
        if "m_w1" in sd and (len(pos_idx) + len(neg_idx)) > 0:
            parts = []
            if len(pos_idx) > 0:
                parts.append(x[:, pos_idx])
            if len(neg_idx) > 0:
                parts.append(-x[:, neg_idx])
            xm = torch.cat(parts, dim=-1)
            r1 = F.softplus(sd["m_r1"].float()) + 0.1
            w1 = F.softplus(sd["m_w1"].float())
            w2 = F.softplus(sd["m_w2"].float())
            r2 = F.softplus(sd["m_r2"].float()) + 0.1
            sk = F.softplus(sd["m_skip"].float())
            xm_k = xm.unsqueeze(1) * r1.unsqueeze(0)
            h = F.softplus(F.linear(xm_k, w1) + sd["m_b1"].float().unsqueeze(0))
            h = h * r2.unsqueeze(0)
            out = out + F.linear(h, w2).squeeze(-1) + F.linear(xm, sk)
        if "ple_freq" in sd and len(free_idx) > 0:
            xf = x[:, free_idx]
            ang = xf.unsqueeze(-1) * sd["ple_freq"].float().unsqueeze(0)
            ple = torch.cat([xf, torch.sin(ang).reshape(n, -1), torch.cos(ang).reshape(n, -1)], dim=-1)
            hf = F.silu(F.linear(ple, sd["f_fc1.weight"].float(), sd["f_fc1.bias"].float()))
            hf = hf.unsqueeze(1) * sd["f_r1"].float().unsqueeze(0)
            out = out + F.linear(hf, sd["f_fc2.weight"].float(), sd["f_fc2.bias"].float()).squeeze(-1)
        return out.mean(dim=1).numpy().astype(np.float64)


_SETATTN_MHA_CACHE: dict[int, Any] = {}


def _eval_kgmon_setattn_sd(sd: Mapping[str, Any], X_rg: np.ndarray) -> np.ndarray:
    """Standalone pure-PyTorch inference for serialized `SetAttnListNetRanker` `state_dict` on one molecule group."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    with torch.inference_mode():
        x_pad = torch.from_numpy(np.asarray(X_rg, dtype=np.float32)).unsqueeze(0)  # (1, K, D)
        m_sign = sd["m_sign"].float()
        mono_w = sd["mono_w"].float()
        base = torch.matmul(x_pad, F.softplus(mono_w) * m_sign)
        free_idx = sd["free_idx"].long()
        if len(free_idx) == 0:
            return base[0].numpy().astype(np.float64)
        xf = x_pad[:, :, free_idx]
        h = F.linear(xf, sd["in_proj.weight"].float(), sd["in_proj.bias"].float())
        d_m = int(h.shape[-1])
        sd_key = id(sd)
        attn = _SETATTN_MHA_CACHE.get(sd_key)
        if attn is None:
            n_heads = 4 if (d_m % 4 == 0) else 1
            attn = nn.MultiheadAttention(d_m, n_heads, dropout=0.0, batch_first=True)
            attn.load_state_dict(
                {
                    "in_proj_weight": sd["attn.in_proj_weight"].float(),
                    "in_proj_bias": sd["attn.in_proj_bias"].float(),
                    "out_proj.weight": sd["attn.out_proj.weight"].float(),
                    "out_proj.bias": sd["attn.out_proj.bias"].float(),
                },
                strict=True,
            )
            attn.eval()
            _SETATTN_MHA_CACHE[sd_key] = attn
        a_out, _ = attn(h, h, h, need_weights=False)
        h = F.layer_norm(h + a_out, (d_m,), sd["ln1.weight"].float(), sd["ln1.bias"].float())
        ff1 = F.silu(F.linear(h, sd["ff.0.weight"].float(), sd["ff.0.bias"].float()))
        ff2 = F.linear(ff1, sd["ff.2.weight"].float(), sd["ff.2.bias"].float())
        h = F.layer_norm(h + ff2, (d_m,), sd["ln2.weight"].float(), sd["ln2.bias"].float())
        ctx = F.linear(h, sd["ctx_head.weight"].float(), sd["ctx_head.bias"].float()).squeeze(-1)
        ctx = ctx * sd["ctx_scale"].float().clamp(-1.0, 1.0)
        return (base + ctx)[0].numpy().astype(np.float64)


def build_stage10a_v32_ocean_h2h_13f(
    t1_sig: Mapping[str, float],
    t2_top_sig: Mapping[str, float],
    t2_all_sigs: Sequence[Mapping[str, float]],
) -> np.ndarray:
    """Bit-exact 13f Ocean-Boil H2H Gate vector (`T2_top1 - T1_top1` + consensus + Top-15 sharpness)."""
    def _d(col: str, clip_v: float = 5.0) -> float:
        a = float(t2_top_sig.get(col, np.nan))
        b = float(t1_sig.get(col, np.nan))
        return float(np.clip(a - b, -clip_v, clip_v)) if (math.isfinite(a) and math.isfinite(b)) else 0.0

    h_fcf = _d("fcf411_prob", 1.0)
    t2_fcf_raw = float(t2_top_sig.get("fcf411_prob", 0.0))
    t2_fcf = t2_fcf_raw if math.isfinite(t2_fcf_raw) else 0.0
    h_sphr = _d("sphr_total", 2.0)
    h_sent = _d("sphr_ent", 2.0)
    h_gix = _d("gix_list", 5.0)
    h_msir = _d("msir_list", 5.0)
    h_fsub = _d("fsub_list", 5.0)
    h_sgpt = _d("sgpt_ll_dual", 5.0)
    h_smz = _d("sgpt_ll_mz", 5.0)

    scales = [(h_fcf, 0.35), (h_sphr, 0.25), (h_gix, 1.5), (h_msir, 1.5), (h_fsub, 1.5), (h_sgpt, 1.0)]
    norm_h = [float(np.clip(v / sc, -3.0, 3.0)) for v, sc in scales if abs(v) > 1e-9]
    if norm_h:
        h_mean = float(np.mean(norm_h))
        h_min = float(np.min(norm_h))
        h_nwin = float(sum(1 for v in norm_h if v > 0.0)) / float(len(norm_h))
    else:
        h_mean = h_min = h_nwin = 0.0

    sub_sigs = list(t2_all_sigs[:15])
    sharp = 0.0
    if len(sub_sigs) >= 2:
        acc = np.zeros(len(sub_sigs), dtype=np.float64)
        cnt = 0
        for col in ("sphr_total", "gix_list", "fsub_list", "sgpt_ll_dual", "fcf411_prob"):
            arr = np.array([float(s.get(col, np.nan)) for s in sub_sigs], dtype=np.float64)
            if int(np.isfinite(arr).sum()) >= 2 and float(np.nanstd(arr)) > 1e-6:
                acc += _v7_safe_z(arr)
                cnt += 1
        if cnt > 0:
            acc /= float(cnt)
            s_ord = np.sort(acc)[::-1]
            sharp = float(np.clip(s_ord[0] - s_ord[1], 0.0, 5.0))

    return np.array(
        [h_fcf, t2_fcf, h_sphr, h_sent, h_gix, h_msir, h_fsub, h_sgpt, h_smz, h_mean, h_min, h_nwin, sharp],
        dtype=np.float32,
    )


S10A_V32_UNIV_T2_BASE_FEATS: tuple[str, ...] = (
    "pc_s_rank_z",
    "pc_s_rank_gap",
    "pc_z_spec_z",
    "pc_pop_clean",
    "raw_rk_frac",
    "t2_v7_411k_z",
    "t2_v7_lcos_z",
    "t2_dm4_411k_z",
    "t2_dm4_lcos_z",
    "t2_cmg_411k_z",
    "t2_cmg_cut_z",
    "t2_cmp_411k_z",
    "t2_fcf411_prob",
    "t2_fcf411_logp",
    "t2_sphr_tot_z",
    "t2_sphr_frag_z",
    "t2_sphr_nl_z",
    "t2_sphr_ent_z",
    "t2_gix_list_z",
    "t2_fsub_list_z",
    "t2_fsub_frag_z",
    "t2_sgpt_dual_z",
    "t2_sgpt_mz_z",
    "t2_sgpt_frac_z",
    "t2_sgpt_unk_z",
)

S10A_V32_UNIV_PARADIGMS: dict[str, tuple[str, ...]] = {
    "fp_pcos": ("t2_v7_411k_z", "t2_dm4_411k_z"),
    "fp_lcos": ("t2_v7_lcos_z", "t2_dm4_lcos_z"),
    "crossmodal": ("t2_cmg_411k_z", "t2_cmp_411k_z"),
    "specpred_hr": ("t2_sphr_tot_z", "t2_sphr_frag_z", "t2_sphr_nl_z", "t2_sphr_ent_z"),
    "graphormer": ("t2_gix_list_z",),
    "fragsub": ("t2_fsub_list_z", "t2_fsub_frag_z"),
    "specgpt": ("t2_sgpt_dual_z", "t2_sgpt_mz_z", "t2_sgpt_frac_z", "t2_sgpt_unk_z"),
    "formula": ("t2_fcf411_prob",),
}


def compute_fp10226_pcos_lcos_for_smiles(
    smis: Sequence[str],
    z_vec: np.ndarray | None,
    smi_to_fp10226_packed: Mapping[str, np.ndarray],
    fp_len: int = 10226,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact `(prob_cos_map, logit_cos_map)` for `FPNet-v7/v9` or `DreaMS-v4` on arbitrary SMILES."""
    if z_vec is None or not smis:
        return {}, {}
    z = np.asarray(z_vec, dtype=np.float32).reshape(-1)[:fp_len]
    if z.shape[0] < fp_len:
        return {}, {}
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    p_n = float(np.linalg.norm(p))
    z_n = float(np.linalg.norm(z))
    if p_n <= 1e-8 or z_n <= 1e-8:
        return {}, {}
    p_u = p / p_n
    z_u = z / z_n
    pcos_map: dict[str, float] = {}
    lcos_map: dict[str, float] = {}
    for s in smis:
        pk = smi_to_fp10226_packed.get(s)
        if pk is None:
            continue
        bits = np.unpackbits(np.asarray(pk, dtype=np.uint8), bitorder="big")[:fp_len].astype(np.float32)
        bn = float(np.linalg.norm(bits))
        if bn <= 1e-8:
            continue
        pcos_map[s] = float(np.dot(bits, p_u) / bn)
        lcos_map[s] = float(np.dot(bits, z_u) / bn)
    return pcos_map, lcos_map


def build_stage10a_v32_t2_matrix(
    t2_recs: Sequence[Mapping[str, Any]],
    row_sigs: Sequence[Mapping[str, float]],
) -> tuple[np.ndarray, list[str]]:
    """Standalone bit-exact `T2_V32` feature matrix (`25f base + 58f KGMON #3 = 83f`) matching `train_stage10a_v32_kgmon.py`."""
    from collections import defaultdict
    from scipy.stats import rankdata

    k = len(t2_recs)
    if k == 0:
        return np.zeros((0, 83), dtype=np.float32), []

    fms = [str(d.get("fm", d.get("formula", "")) or "") for d in t2_recs]
    sr = np.array([float(d.get("pc_s_rank", d.get("pc_S", 0.0))) for d in t2_recs], dtype=np.float32)
    zs = np.array([float(d.get("pc_z_spec", 0.0)) for d in t2_recs], dtype=np.float32)
    pop = np.array([float(d.get("pop_clean", d.get("pop", 0.0))) for d in t2_recs], dtype=np.float32)
    rrk = np.array([float(d.get("raw_rk", idx)) for idx, d in enumerate(t2_recs)], dtype=np.float32)
    sr_z = _v7_safe_z(sr)
    sr_gap = (sr_z - float(np.max(sr_z))) if k > 0 else np.zeros(0, dtype=np.float32)

    def _raw(col: str, default: float = np.nan) -> np.ndarray:
        return np.array([float(s.get(col, default)) for s in row_sigs], dtype=np.float32)

    def _z(col: str) -> np.ndarray:
        return _v7_safe_z(_raw(col, np.nan))

    fcf_p = np.nan_to_num(_raw("fcf411_prob", 0.0), nan=0.0).astype(np.float32)
    fcf_lp = np.nan_to_num(_raw("fcf411_logp", -6.0), nan=-6.0).astype(np.float32)

    base_cols: dict[str, np.ndarray] = {
        "pc_s_rank_z": sr_z,
        "pc_s_rank_gap": sr_gap,
        "pc_z_spec_z": _v7_safe_z(zs),
        "pc_pop_clean": pop,
        "raw_rk_frac": (1.0 - rrk / max(float(k), 1.0)).astype(np.float32),
        "t2_v7_411k_z": _z("v7_411k_pcos"),
        "t2_v7_lcos_z": _z("v7_411k_lcos"),
        "t2_dm4_411k_z": _z("dm4_411k_pcos"),
        "t2_dm4_lcos_z": _z("dm4_411k_lcos"),
        "t2_cmg_411k_z": _z("cmg_blend"),
        "t2_cmg_cut_z": _z("cmg_cut"),
        "t2_cmp_411k_z": _z("cmp_blend"),
        "t2_fcf411_prob": fcf_p,
        "t2_fcf411_logp": fcf_lp,
        "t2_sphr_tot_z": _z("sphr_total"),
        "t2_sphr_frag_z": _z("sphr_frag"),
        "t2_sphr_nl_z": _z("sphr_nl"),
        "t2_sphr_ent_z": _z("sphr_ent"),
        "t2_gix_list_z": _z("gix_list"),
        "t2_fsub_list_z": _z("fsub_list"),
        "t2_fsub_frag_z": _z("fsub_frag_match"),
        "t2_sgpt_dual_z": _z("sgpt_ll_dual"),
        "t2_sgpt_mz_z": _z("sgpt_ll_mz"),
        "t2_sgpt_frac_z": _z("sgpt_ll_frac"),
        "t2_sgpt_unk_z": _z("sgpt_ll_unk_ce"),
    }

    p_names = list(S10A_V32_UNIV_PARADIGMS.keys())
    n_p = len(p_names)
    kg_cols: dict[str, np.ndarray] = {}
    rk_list: list[np.ndarray] = []
    z_list: list[np.ndarray] = []
    n_top1 = np.zeros(k, dtype=np.float32)
    cov_cnt = np.zeros(k, dtype=np.float32)

    by_f: dict[str, list[int]] = defaultdict(list)
    for i, fm in enumerate(fms):
        fs = str(fm or "").strip()
        by_f[fs if fs else f"__u_{i}"].append(i)

    for pk in p_names:
        arrs = [base_cols[c].astype(np.float64) for c in S10A_V32_UNIV_PARADIGMS[pk]]
        with np.errstate(all="ignore"):
            raw_g = np.nanmean(np.stack(arrs, axis=1), axis=1)
        fin = np.isfinite(raw_g)
        cov_cnt += fin.astype(np.float32)
        zg = _v7_safe_z(raw_g)
        if int(fin.sum()) >= 2:
            vals = np.sort(raw_g[fin])[::-1]
            t1_v, t2_v = float(vals[0]), float(vals[1])
            sd_v = max(float(np.std(raw_g[fin])), 1e-6)
            g1 = np.where(fin, (raw_g - t1_v) / sd_v, -4.0).astype(np.float32)
            best_i = int(np.argmax(np.where(fin, raw_g, -1e18)))
            g2 = g1.copy()
            g2[best_i] = float((t1_v - t2_v) / sd_v)
            sharp = float(np.clip((t1_v - t2_v) / sd_v, 0.0, 10.0))
        else:
            g1 = np.zeros(k, dtype=np.float32)
            g2 = np.zeros(k, dtype=np.float32)
            sharp = 0.0
        wf_z = _v7_safe_wf_z(raw_g, fms)
        wf_p = np.full(k, 0.5, dtype=np.float32)
        for idxs in by_f.values():
            if len(idxs) < 2:
                continue
            ix = np.asarray(idxs, dtype=np.int64)
            sub = raw_g[ix]
            m = np.isfinite(sub)
            if int(m.sum()) >= 2:
                rk_wf = rankdata(np.where(m, sub, -1e18), method="average")
                wf_p[ix] = ((rk_wf - 1.0) / max(len(ix) - 1, 1)).astype(np.float32)
        kg_cols[f"kg_{pk}_z"] = zg
        kg_cols[f"kg_{pk}_gap1"] = g1
        kg_cols[f"kg_{pk}_gap2"] = g2
        kg_cols[f"kg_{pk}_wf_z"] = wf_z
        kg_cols[f"kg_{pk}_wf_pct"] = wf_p
        kg_cols[f"kg_{pk}_sharp"] = np.full(k, sharp, dtype=np.float32)

        if int(fin.sum()) >= 2 and float(np.std(raw_g[fin])) > 1e-8:
            rk = (k + 1.0) - rankdata(np.where(fin, raw_g, -1e18), method="average")
            rk_list.append(rk.astype(np.float64))
            z_list.append(zg.astype(np.float64))
            top_v = float(np.max(raw_g[fin]))
            n_top1 += (fin & (raw_g >= top_v - 1e-9)).astype(np.float32)

    if rk_list:
        R = np.stack(rk_list, axis=1)
        Z = np.stack(z_list, axis=1)
        kg_cols["kg_xpar_neg_log_rkprod"] = (-np.mean(np.log(np.maximum(R, 1.0)), axis=1)).astype(np.float32)
        kg_cols["kg_xpar_inv_harm_rk"] = np.mean(1.0 / np.maximum(R, 1.0), axis=1).astype(np.float32)
        kg_cols["kg_xpar_neg_min_rk"] = (-np.min(R, axis=1)).astype(np.float32)
        kg_cols["kg_xpar_rk_std"] = (np.std(R, axis=1) / max(float(k), 1.0)).astype(np.float32)
        kg_cols["kg_xpar_n_top1"] = n_top1
        kg_cols["kg_xpar_mean_z"] = np.mean(Z, axis=1).astype(np.float32)
        kg_cols["kg_xpar_min_z"] = np.min(Z, axis=1).astype(np.float32)
        kg_cols["kg_xpar_std_z"] = np.std(Z, axis=1).astype(np.float32)
    else:
        for nm in (
            "kg_xpar_neg_log_rkprod", "kg_xpar_inv_harm_rk", "kg_xpar_neg_min_rk",
            "kg_xpar_rk_std", "kg_xpar_n_top1", "kg_xpar_mean_z", "kg_xpar_min_z", "kg_xpar_std_z",
        ):
            kg_cols[nm] = np.zeros(k, dtype=np.float32)
    kg_cols["kg_mol_log_k"] = np.full(k, float(math.log1p(k)), dtype=np.float32)
    kg_cols["kg_row_cov_frac"] = (cov_cnt / max(float(n_p), 1.0)).astype(np.float32)

    all_names = list(S10A_V32_UNIV_T2_BASE_FEATS) + list(kg_cols.keys())
    all_cols = [base_cols[c] for c in S10A_V32_UNIV_T2_BASE_FEATS] + [kg_cols[c] for c in kg_cols]
    return np.column_stack(all_cols).astype(np.float32), all_names


S10A_V32_ARM_A_BASE_FEATS: tuple[str, ...] = (
    "pc_s_rank_z", "pc_s_rank_gap", "pc_z_spec_z", "pc_S_z", "pc_pop_clean", "raw_rk_frac",
    "t2_pa_pcos_z", "t2_pa_pcos_gap", "t2_fcf_prob", "same_fm_t1",
    "t2_v7_411k_z", "t2_v7_lcos_z", "t2_dm4_411k_z", "t2_dm4_lcos_z",
    "t2_spg_411k_z", "t2_spg_ent_z", "t2_cmg_411k_z", "t2_cmg_cut_z",
    "t2_cmp_411k_z", "t2_magma_v2_z", "t2_magma_exp_z", "t2_net_v2_z",
    "t2_fcf411_prob", "t2_fcf411_logp",
    "t2_sphr_tot_z", "t2_sphr_frag_z", "t2_sphr_nl_z", "t2_sphr_ent_z",
    "t2_gix_list_z", "t2_msir_list_z",
    "t2_fsub_list_z", "t2_fsub_frag_z",
    "t2_sgpt_dual_z", "t2_sgpt_mz_z", "t2_sgpt_frac_z", "t2_sgpt_unk_z",
)

S10A_V32_ARM_A_PARADIGMS: dict[str, tuple[str, ...]] = {
    "fp_pcos": ("t2_v7_411k_z", "t2_dm4_411k_z", "t2_pa_pcos_z"),
    "fp_lcos": ("t2_v7_lcos_z", "t2_dm4_lcos_z"),
    "fwd_sim": ("t2_sphr_tot_z", "t2_sphr_frag_z", "t2_sphr_nl_z", "t2_sphr_ent_z", "t2_spg_411k_z"),
    "crossmodal": ("t2_cmg_411k_z", "t2_cmp_411k_z"),
    "graph_iso": ("t2_gix_list_z", "t2_msir_list_z"),
    "fragsub": ("t2_fsub_list_z", "t2_fsub_frag_z"),
    "specgpt": ("t2_sgpt_dual_z", "t2_sgpt_mz_z", "t2_sgpt_frac_z", "t2_sgpt_unk_z"),
    "physics": ("t2_magma_v2_z", "t2_magma_exp_z"),
    "formula": ("t2_fcf411_prob", "t2_fcf_prob"),
    "network": ("t2_net_v2_z",),
}


def build_stage10a_v32_arm_a_106f_matrix(
    t2_recs: Sequence[Mapping[str, Any]],
    row_sigs: Sequence[Mapping[str, float]],
    *,
    t1_top_formula: str = "",
) -> tuple[np.ndarray, list[str]]:
    """Standalone bit-exact `ArmA_FullOcean_106f` (`36f base + 70f KGMON #3 = 106f`) matching `train_stage10a_v32_kgmon.py`."""
    from collections import defaultdict
    from scipy.stats import rankdata

    k = len(t2_recs)
    if k == 0:
        return np.zeros((0, 106), dtype=np.float32), []

    fms = [str(d.get("fm", d.get("formula", "")) or "") for d in t2_recs]
    sr = np.array([float(d.get("pc_s_rank", d.get("pc_S", 0.0))) for d in t2_recs], dtype=np.float32)
    zs = np.array([float(d.get("pc_z_spec", 0.0)) for d in t2_recs], dtype=np.float32)
    pS = np.array([float(d.get("pc_S", d.get("pc_s_rank", 0.0))) for d in t2_recs], dtype=np.float32)
    pop = np.array([float(d.get("pop_clean", d.get("pop", 0.0))) for d in t2_recs], dtype=np.float32)
    rrk = np.array([float(d.get("raw_rk", idx)) for idx, d in enumerate(t2_recs)], dtype=np.float32)
    sr_z = _v7_safe_z(sr)
    sr_gap = (sr_z - float(np.max(sr_z))) if k > 0 else np.zeros(0, dtype=np.float32)

    def _raw(col: str, default: float = np.nan) -> np.ndarray:
        return np.array([float(s.get(col, default)) for s in row_sigs], dtype=np.float32)

    def _z(col: str) -> np.ndarray:
        return _v7_safe_z(_raw(col, np.nan))

    pa_z = _z("pa_pcos")
    pa_gap = (pa_z - float(np.max(pa_z))) if k > 0 else np.zeros(0, dtype=np.float32)
    fcf_old = np.nan_to_num(_raw("fcf_old_prob", np.nan), nan=0.0).astype(np.float32)
    fcf411_p = np.nan_to_num(_raw("fcf411_prob", 0.0), nan=0.0).astype(np.float32)
    if float(np.max(fcf_old)) <= 1e-8 and float(np.max(fcf411_p)) > 0.0:
        fcf_old = fcf411_p
    fcf411_lp = np.nan_to_num(_raw("fcf411_logp", -6.0), nan=-6.0).astype(np.float32)
    t1_fm_c = str(t1_top_formula or "").strip()
    same_fm = np.array([1.0 if (t1_fm_c and fm.strip() == t1_fm_c) else 0.0 for fm in fms], dtype=np.float32)

    base_cols: dict[str, np.ndarray] = {
        "pc_s_rank_z": sr_z,
        "pc_s_rank_gap": sr_gap,
        "pc_z_spec_z": _v7_safe_z(zs),
        "pc_S_z": _v7_safe_z(pS),
        "pc_pop_clean": pop,
        "raw_rk_frac": (1.0 - rrk / max(float(k), 1.0)).astype(np.float32),
        "t2_pa_pcos_z": pa_z,
        "t2_pa_pcos_gap": pa_gap,
        "t2_fcf_prob": fcf_old,
        "same_fm_t1": same_fm,
        "t2_v7_411k_z": _z("v7_411k_pcos"),
        "t2_v7_lcos_z": _z("v7_411k_lcos"),
        "t2_dm4_411k_z": _z("dm4_411k_pcos"),
        "t2_dm4_lcos_z": _z("dm4_411k_lcos"),
        "t2_spg_411k_z": _z("spg_blend"),
        "t2_spg_ent_z": _z("spg_ent"),
        "t2_cmg_411k_z": _z("cmg_blend"),
        "t2_cmg_cut_z": _z("cmg_cut"),
        "t2_cmp_411k_z": _z("cmp_blend"),
        "t2_magma_v2_z": _z("magma_comp"),
        "t2_magma_exp_z": _z("magma_exp_int"),
        "t2_net_v2_z": _z("net_tan"),
        "t2_fcf411_prob": fcf411_p,
        "t2_fcf411_logp": fcf411_lp,
        "t2_sphr_tot_z": _z("sphr_total"),
        "t2_sphr_frag_z": _z("sphr_frag"),
        "t2_sphr_nl_z": _z("sphr_nl"),
        "t2_sphr_ent_z": _z("sphr_ent"),
        "t2_gix_list_z": _z("gix_list"),
        "t2_msir_list_z": _z("msir_list"),
        "t2_fsub_list_z": _z("fsub_list"),
        "t2_fsub_frag_z": _z("fsub_frag_match"),
        "t2_sgpt_dual_z": _z("sgpt_ll_dual"),
        "t2_sgpt_mz_z": _z("sgpt_ll_mz"),
        "t2_sgpt_frac_z": _z("sgpt_ll_frac"),
        "t2_sgpt_unk_z": _z("sgpt_ll_unk_ce"),
    }

    p_names = list(S10A_V32_ARM_A_PARADIGMS.keys())
    n_p = len(p_names)
    kg_cols: dict[str, np.ndarray] = {}
    rk_list: list[np.ndarray] = []
    z_list: list[np.ndarray] = []
    n_top1 = np.zeros(k, dtype=np.float32)
    cov_cnt = np.zeros(k, dtype=np.float32)

    by_f: dict[str, list[int]] = defaultdict(list)
    for i, fm in enumerate(fms):
        fs = str(fm or "").strip()
        by_f[fs if fs else f"__u_{i}"].append(i)

    for pk in p_names:
        arrs = [base_cols[c].astype(np.float64) for c in S10A_V32_ARM_A_PARADIGMS[pk]]
        with np.errstate(all="ignore"):
            raw_g = np.nanmean(np.stack(arrs, axis=1), axis=1)
        fin = np.isfinite(raw_g)
        cov_cnt += fin.astype(np.float32)
        zg = _v7_safe_z(raw_g)
        if int(fin.sum()) >= 2:
            vals = np.sort(raw_g[fin])[::-1]
            t1_v, t2_v = float(vals[0]), float(vals[1])
            sd_v = max(float(np.std(raw_g[fin])), 1e-6)
            g1 = np.where(fin, (raw_g - t1_v) / sd_v, -4.0).astype(np.float32)
            best_i = int(np.argmax(np.where(fin, raw_g, -1e18)))
            g2 = g1.copy()
            g2[best_i] = float((t1_v - t2_v) / sd_v)
            sharp = float(np.clip((t1_v - t2_v) / sd_v, 0.0, 10.0))
        else:
            g1 = np.zeros(k, dtype=np.float32)
            g2 = np.zeros(k, dtype=np.float32)
            sharp = 0.0
        wf_z = _v7_safe_wf_z(raw_g, fms)
        wf_p = np.full(k, 0.5, dtype=np.float32)
        for idxs in by_f.values():
            if len(idxs) < 2:
                continue
            ix = np.asarray(idxs, dtype=np.int64)
            sub = raw_g[ix]
            m = np.isfinite(sub)
            if int(m.sum()) >= 2:
                rk_wf = rankdata(np.where(m, sub, -1e18), method="average")
                wf_p[ix] = ((rk_wf - 1.0) / max(len(ix) - 1, 1)).astype(np.float32)
        kg_cols[f"kg_{pk}_z"] = zg
        kg_cols[f"kg_{pk}_gap1"] = g1
        kg_cols[f"kg_{pk}_gap2"] = g2
        kg_cols[f"kg_{pk}_wf_z"] = wf_z
        kg_cols[f"kg_{pk}_wf_pct"] = wf_p
        kg_cols[f"kg_{pk}_sharp"] = np.full(k, sharp, dtype=np.float32)

        if int(fin.sum()) >= 2 and float(np.std(raw_g[fin])) > 1e-8:
            rk = (k + 1.0) - rankdata(np.where(fin, raw_g, -1e18), method="average")
            rk_list.append(rk.astype(np.float64))
            z_list.append(zg.astype(np.float64))
            top_v = float(np.max(raw_g[fin]))
            n_top1 += (fin & (raw_g >= top_v - 1e-9)).astype(np.float32)

    if rk_list:
        R = np.stack(rk_list, axis=1)
        Z = np.stack(z_list, axis=1)
        kg_cols["kg_xpar_neg_log_rkprod"] = (-np.mean(np.log(np.maximum(R, 1.0)), axis=1)).astype(np.float32)
        kg_cols["kg_xpar_inv_harm_rk"] = np.mean(1.0 / np.maximum(R, 1.0), axis=1).astype(np.float32)
        kg_cols["kg_xpar_neg_min_rk"] = (-np.min(R, axis=1)).astype(np.float32)
        kg_cols["kg_xpar_rk_std"] = (np.std(R, axis=1) / max(float(k), 1.0)).astype(np.float32)
        kg_cols["kg_xpar_n_top1"] = n_top1
        kg_cols["kg_xpar_mean_z"] = np.mean(Z, axis=1).astype(np.float32)
        kg_cols["kg_xpar_min_z"] = np.min(Z, axis=1).astype(np.float32)
        kg_cols["kg_xpar_std_z"] = np.std(Z, axis=1).astype(np.float32)
    else:
        for nm in (
            "kg_xpar_neg_log_rkprod", "kg_xpar_inv_harm_rk", "kg_xpar_neg_min_rk",
            "kg_xpar_rk_std", "kg_xpar_n_top1", "kg_xpar_mean_z", "kg_xpar_min_z", "kg_xpar_std_z",
        ):
            kg_cols[nm] = np.zeros(k, dtype=np.float32)
    kg_cols["kg_mol_log_k"] = np.full(k, float(math.log1p(k)), dtype=np.float32)
    kg_cols["kg_row_cov_frac"] = (cov_cnt / max(float(n_p), 1.0)).astype(np.float32)

    all_names = list(S10A_V32_ARM_A_BASE_FEATS) + list(kg_cols.keys())
    all_cols = [base_cols[c] for c in S10A_V32_ARM_A_BASE_FEATS] + [kg_cols[c] for c in kg_cols]
    return np.column_stack(all_cols).astype(np.float32), all_names


class UnifiedStage10AV32Adapter:
    """Unified `Stage-10A v32` (KGMON-2026) T2 Ranker (`55/45 ArmA_106f + ArmB_83f + 0.76/0.24 GL411/ICE411`) & Gate adapter.

    Supports cross-OS `portable_v1_os_agnostic_json` (`stage10a_v32_kgmon_bundle_portable.pt`: string-serialized LGB,
    JSON-serialized XGB, and `qt_params` QuantileTransformer — 0.000e+00 bit-exact Linux + Windows!), raw `v32`,
    and automatic fallback to `stage10a_v31_kgmon_bundle.pt` across all 5 KGMON families!
    """

    def __init__(self, assets: Ver24OceanBoilAssets, *, num_threads: int = 4) -> None:
        import lightgbm as lgb
        import torch
        import xgboost as xgb
        from sklearn.preprocessing import QuantileTransformer

        self.num_threads = max(1, int(num_threads))
        b_path = assets.stage10a_v32_bundle or assets.stage10a_v31_fallback_bundle
        if b_path is None or not b_path.is_file():
            raise FileNotFoundError("Neither Stage-10A v32 nor Stage-10A v31 fallback bundle found in assets!")

        self.bundle_path = b_path
        self.is_v32 = bool(b_path == assets.stage10a_v32_bundle)
        self.version = "stage10a_v32_kgmon" if self.is_v32 else "fallback:stage10a_v31_kgmon"
        raw = torch.load(str(b_path), map_location="cpu", weights_only=False)
        self.raw = raw
        self.is_portable = str(raw.get("format", "")).startswith("portable")
        self._lgb_cache: dict[int, Any] = {}

        # Materialize ALL portable artifacts cleanly ONCE (LGB strings, XGB JSON strings, qt_params QuantileTransformer!)
        def _hydrate_qt(qp: Mapping[str, Any]) -> Any:
            qt_obj = QuantileTransformer(
                n_quantiles=int(qp["n_quantiles_"]),
                output_distribution=str(qp.get("output_distribution", "normal")),
            )
            qt_obj.quantiles_ = np.asarray(qp["quantiles_"], dtype=np.float64)
            qt_obj.references_ = np.asarray(qp["references_"], dtype=np.float64)
            qt_obj.n_quantiles_ = int(qp["n_quantiles_"])
            qt_obj.n_features_in_ = int(qp["n_features_in_"])
            qt_obj.ignore_implicit_zeros = False
            return qt_obj

        def _hydrate_item(item: Any, fam_name: str) -> Any:
            if isinstance(item, str):
                s_strip = item.lstrip()
                if s_strip.startswith("{") or "xgb" in fam_name.lower():
                    bst = xgb.Booster()
                    bst.load_model(bytearray(item.encode("utf-8")))
                    bst.set_param({"nthread": self.num_threads})
                    return bst
                return lgb.Booster(model_str=item)
            if isinstance(item, dict) and "qt_params" in item and "qt" not in item:
                out_d = dict(item)
                out_d["qt"] = _hydrate_qt(item["qt_params"])
                return out_d
            return item

        for sec_k in ("t2_arm_a_models", "t2_models", "gate_models", "gate_kg6_models", "gate_v31_models"):
            if sec_k in self.raw and isinstance(self.raw[sec_k], dict):
                for fk, flist in list(self.raw[sec_k].items()):
                    if isinstance(flist, list) and flist:
                        self.raw[sec_k][fk] = [_hydrate_item(m, fk) for m in flist]

        self.t2_arm_a_features: tuple[str, ...] = tuple(raw.get("t2_arm_a_names", ()))
        self.t2_features: tuple[str, ...] = tuple(
            raw.get("t2_v32_names", raw.get("t2_univ_top128_features", raw.get("t2_full_features", ())))
        )
        self.gate_features: tuple[str, ...] = tuple(
            raw.get("gate_v32_feats", raw.get("gate_v32_features", raw.get("gate_v31_features", ())))
        )
        self.gate_kg6_features: tuple[str, ...] = tuple(raw.get("gate_kg6_feats", ()))
        self.unified_sym_features: tuple[str, ...] = tuple(raw.get("unified_sym_features", ()))

        best_cfg = raw.get("best_zero_fp_cfg", {}) or {}
        self.beta_kg6: float = float(best_cfg.get("beta_kg6", 0.0))
        self.beta_unified: float = float(raw.get("recommended_beta_unified", 0.25))
        self.tau_r1: float = float(best_cfg.get("tau_r1", raw.get("recommended_tau_r1", 0.70)))
        self.tau_agg: float = float(best_cfg.get("tau_agg", raw.get("recommended_tau_agg", 0.35)))

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        xc = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-xc))

    def _predict_single_artifact(self, mdl: Any, Xf: np.ndarray, *, is_gate: bool) -> np.ndarray | None:
        if isinstance(mdl, dict):
            X_clean = np.nan_to_num(Xf, nan=0.0, posinf=0.0, neginf=0.0)
            if "coef" in mdl and "mu" in mdl and "sd" in mdl:
                z = (X_clean - np.asarray(mdl["mu"], dtype=np.float64)) / np.maximum(np.asarray(mdl["sd"], dtype=np.float64), 1e-6)
                logits = z @ np.asarray(mdl["coef"], dtype=np.float64) + float(mdl.get("bias", 0.0))
                return self._sigmoid(logits) if is_gate else logits
            if "w" in mdl and "mu" in mdl and "sd" in mdl:
                z = (X_clean - np.asarray(mdl["mu"], dtype=np.float64)) / np.maximum(np.asarray(mdl["sd"], dtype=np.float64), 1e-6)
                out = z @ np.asarray(mdl["w"], dtype=np.float64)
                return self._sigmoid(out) if is_gate else out
            if "state_dict" in mdl and "qt" in mdl:
                X_rg = np.clip(mdl["qt"].transform(X_clean), -6.0, 6.0).astype(np.float32)
                sd = mdl["state_dict"]
                if "mono_w" in sd and "m_sign" in sd:
                    raw_out = _eval_kgmon_setattn_sd(sd, X_rg)
                else:
                    raw_out = _eval_kgmon_tabm_ple_sd(sd, X_rg)
                return self._sigmoid(raw_out) if is_gate else raw_out
            return None

        if hasattr(mdl, "predict_proba") and is_gate:
            return np.asarray(mdl.predict_proba(Xf)[:, 1], dtype=np.float64)
        if hasattr(mdl, "predict"):
            try:
                p = np.asarray(mdl.predict(Xf), dtype=np.float64)
            except TypeError:
                import xgboost as xgb

                p = np.asarray(mdl.predict(xgb.DMatrix(Xf)), dtype=np.float64)
            return p
        return None

    def _predict_tree_linear_family(
        self,
        models_dict: Mapping[str, list[Any]],
        weights: Mapping[str, float],
        X: np.ndarray,
        *,
        is_gate: bool,
    ) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float32)
        acc = np.zeros(len(Xf), dtype=np.float64)
        wsum = 0.0
        for fam, mlist in models_dict.items():
            w = float(weights.get(fam, 0.0))
            if w <= 1e-8 or not mlist:
                continue
            preds_f = []
            for mdl in mlist:
                p = self._predict_single_artifact(mdl, Xf, is_gate=is_gate)
                if p is not None and len(p) == len(Xf):
                    preds_f.append(p)
            if preds_f:
                acc += w * np.mean(preds_f, axis=0)
                wsum += w
        if wsum <= 1e-8:
            return np.zeros(len(Xf), dtype=np.float64)
        return acc / wsum

    def score_t2_arm_a(self, X_t2_106f: np.ndarray) -> np.ndarray:
        """Rank Stage 4D Top-128 T2 candidates using `ArmA_FullOcean_106f` (all 5 KGMON families)."""
        if len(X_t2_106f) == 0 or "t2_arm_a_models" not in self.raw:
            return np.zeros(len(X_t2_106f), dtype=np.float32)
        return self._predict_tree_linear_family(
            self.raw["t2_arm_a_models"], self.raw["t2_arm_a_weights"], X_t2_106f, is_gate=False
        ).astype(np.float32)

    def score_t2_candidates(self, X_t2: np.ndarray, *, use_top128_head: bool = True) -> np.ndarray:
        """Rank Stage 4D Top-128 T2 candidates using `ArmB_KGMON6_83f` (or `v31` fallback)."""
        if len(X_t2) == 0:
            return np.zeros(0, dtype=np.float32)
        if "t2_models" in self.raw:
            m_d = self.raw["t2_models"]
            w_d = self.raw["t2_v32_weights"]
        elif use_top128_head and "t2_univ_top128_models" in self.raw:
            m_d = self.raw["t2_univ_top128_models"]
            w_d = self.raw["t2_univ_top128_weights"]
        else:
            m_d = self.raw["t2_full_models"]
            w_d = self.raw["t2_full_weights"]
        return self._predict_tree_linear_family(m_d, w_d, X_t2, is_gate=False).astype(np.float32)

    def score_t2_champion_blend(
        self,
        X_arm_a_106f: np.ndarray | None,
        X_arm_b_83f: np.ndarray | None,
        *,
        alpha_a: float = 0.55,
        pc_s_rank: np.ndarray | None = None,
        srank_blend_w: float = 0.22,
        gl411_scores: np.ndarray | None = None,
        ice411_scores: np.ndarray | None = None,
        sim_blend_w: float = 0.24,
    ) -> np.ndarray:
        """VER24 Stage-10A Champion (exact `train_stage10a_v32_kgmon.py:1234` parity):
        `0.78 * z(0.55*ArmA_106f + 0.45*ArmB_83f) + 0.22 * z(pc_s_rank)` -> `0.76/0.24` live `GL411/ICE411`!
        """
        has_a = (
            X_arm_a_106f is not None
            and len(X_arm_a_106f) > 0
            and "t2_arm_a_models" in self.raw
            and X_arm_a_106f.shape[1] == len(self.t2_arm_a_features)
        )
        has_b = (
            X_arm_b_83f is not None
            and len(X_arm_b_83f) > 0
            and "t2_models" in self.raw
            and X_arm_b_83f.shape[1] == len(self.t2_features)
        )
        if has_a and has_b:
            sa = _v7_safe_z(self.score_t2_arm_a(X_arm_a_106f))  # type: ignore[arg-type]
            sb = _v7_safe_z(self.score_t2_candidates(X_arm_b_83f))  # type: ignore[arg-type]
            aa = float(np.clip(alpha_a, 0.0, 1.0))
            t2_z = _v7_safe_z(aa * sa + (1.0 - aa) * sb)
        elif has_a:
            t2_z = _v7_safe_z(self.score_t2_arm_a(X_arm_a_106f))  # type: ignore[arg-type]
        elif has_b:
            t2_z = _v7_safe_z(self.score_t2_candidates(X_arm_b_83f))  # type: ignore[arg-type]
        else:
            return np.zeros(0, dtype=np.float32)

        k = len(t2_z)
        srw = float(np.clip(srank_blend_w, 0.0, 1.0))
        if srw > 1e-6 and pc_s_rank is not None and len(pc_s_rank) == k and k >= 2:
            sr_arr = np.asarray(pc_s_rank, dtype=np.float32)
            if int(np.isfinite(sr_arr).sum()) >= 2 and float(np.nanstd(sr_arr)) > 1e-8:
                t2_z = ((1.0 - srw) * t2_z + srw * _v7_safe_z(sr_arr)).astype(np.float32)

        sw = float(np.clip(sim_blend_w, 0.0, 1.0))
        if sw > 1e-6 and k >= 2:
            sim_z = np.zeros(k, dtype=np.float32)
            cnt_s = 0
            if gl411_scores is not None and len(gl411_scores) == k:
                gv = np.asarray(gl411_scores, dtype=np.float32)
                if int(np.isfinite(gv).sum()) >= 2 and float(np.nanstd(gv)) > 1e-8:
                    sim_z += _v7_safe_z(gv)
                    cnt_s += 1
            if ice411_scores is not None and len(ice411_scores) == k:
                iv = np.asarray(ice411_scores, dtype=np.float32)
                if int(np.isfinite(iv).sum()) >= 2 and float(np.nanstd(iv)) > 1e-8:
                    sim_z += _v7_safe_z(iv)
                    cnt_s += 1
            if cnt_s > 0:
                return ((1.0 - sw) * t2_z + sw * (sim_z / float(cnt_s))).astype(np.float32)
        return t2_z.astype(np.float32)

    def predict_gate_prob(
        self,
        X_gate: np.ndarray,
        X_sym: np.ndarray | None = None,
        *,
        beta_kg6_override: float | None = None,
    ) -> np.ndarray:
        """Predict `P(T2 beats T1)` blending `Gate v32 (58f)` + `KGMON #6 Universal (27f)` (or `v31` + `Unified Sym`)."""
        if len(X_gate) == 0:
            return np.zeros(0, dtype=np.float64)
        g_m = self.raw.get("gate_models") or self.raw.get("gate_v32_models") or self.raw.get("gate_v31_models") or {}
        g_w = self.raw.get("gate_v32_weights") or self.raw.get("gate_v31_weights") or {}
        p_g = np.clip(
            self._predict_tree_linear_family(g_m, g_w, X_gate, is_gate=True),
            1e-6,
            1.0 - 1e-6,
        )
        # v32: blend 58f Gate with 27f KGMON #6 Universal Gate using `beta_kg6` (supports runtime override)!
        eff_beta_kg6 = (
            float(np.clip(beta_kg6_override, 0.0, 1.0))
            if (beta_kg6_override is not None and float(beta_kg6_override) >= 0.0)
            else float(self.beta_kg6)
        )
        if "gate_kg6_models" in self.raw and self.gate_kg6_features and eff_beta_kg6 > 0.0:
            g_idx = {c: i for i, c in enumerate(self.gate_features)}
            if all(c in g_idx for c in self.gate_kg6_features):
                Xs = np.asarray(X_gate, dtype=np.float32)[:, [g_idx[c] for c in self.gate_kg6_features]]
                kg_w = {"LGB": 0.40, "XGB": 0.35, "Log": 0.25}
                p_k = np.clip(self._predict_tree_linear_family(self.raw["gate_kg6_models"], kg_w, Xs, is_gate=True), 1e-6, 1.0 - 1e-6)
                return (1.0 - eff_beta_kg6) * p_g + eff_beta_kg6 * p_k
        # v31 fallback: blend with Unified Symmetric head
        if X_sym is not None and self.beta_unified > 0.0 and "unified_sym_models" in self.raw:
            sym_m = self.raw["unified_sym_models"]
            sym_w = {k: 1.0 / max(len(sym_m), 1) for k in sym_m}
            p_u = np.clip(self._predict_tree_linear_family(sym_m, sym_w, X_sym, is_gate=True), 1e-6, 1.0 - 1e-6)
            return (1.0 - self.beta_unified) * p_g + self.beta_unified * p_u
        return p_g


__all__ = [
    "STAGE5_V7_EXTRA_COLS",
    "VER24_CLEANROOM_WEIGHTS_OVERRIDE",
    "VER24_OCEANBOIL_WEIGHTS_OVERRIDE",
    "VER24_STAGE4D_TOP128_CONFIG",
    "Ver24C3RoutingDecision",
    "Ver24OceanBoilAssets",
    "UnifiedStage10AV32Adapter",
    "UnifiedStage5V7Adapter",
    "append_stage5_v7_features",
    "apply_gl411_ice411_dropin_to_mol_matrix",
    "apply_stage11_e180_solo_tail_demotion",
    "build_stage10a_v32_arm_a_106f_matrix",
    "build_stage10a_v32_ocean_h2h_13f",
    "build_stage10a_v32_t2_matrix",
    "build_stage4d_411k_query_vector",
    "compute_fp10226_pcos_lcos_for_smiles",
    "deadline_has_budget",
    "discover_ver24_oceanboil_assets",
    "effective_s10_max_with_e180_quarantine",
    "install_ver24_sdpa_guard",
    "load_virtual_np_v2_logodds",
    "release_memory",
    "resolve_stage6bc_411k_sim_overrides",
    "route_molecule_c3_v4_policy",
    "run_oceanboil_stage6_suite",
    "run_ver24_c3_discovery_pipeline",
    "score_batch_c3_judge_v4",
    "score_formula_cf_411k_batch",
    "score_fragsubstruct_crossenc_411k",
    "score_graphormer_isomerx_411k",
    "score_isomer_diff_411k",
    "score_multispec_isomer_resnet_411k",
    "score_specgpt_storyteller_411k",
    "score_specpred_hr_411k",
    "verify_iceberg_rdkit2025_compat",
]
