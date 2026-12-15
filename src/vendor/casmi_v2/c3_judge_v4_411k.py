"""Clean-Room `C3 Physics Judge v4 (411k)` — Single-Source-of-Truth Scale-Invariant Monotonic Schema & Calibrated 3-Family Ensemble.

100% Pure-MIT Clean-Room, Strictly CPU-Safe, Zero DB-Popularity & Zero Pool-Crowding/Fold-Scale Shortcuts:
  - Estimates `p_c3 = P(true structure is ABSENT from Tier-1 candidate pool | spectrum + Tier-1 candidates)`.
  - Uses EXCLUSIVELY scale-invariant, physics-monotonic **absolute spectrum-to-structure fit** features across
    ALL orthogonal 411k + Pure-Physics paradigms (`IsomerDiff-Cut-411k`, `CrossModal-GINE-411k`, `SpecPred-GINE-411k`,
    `FPNet-v7-411k`, `DreaMS-v4-411k`, `MAGMA-v2` Pure Physics, `FlashAnalogNetwork`, `FormulaCF`, plus cross-paradigm
    rank/score correlation) + modular NaN-native future-stream slots (`Stream 1: FragSubstruct-CrossEnc-411k`,
    `Stream 2: GLACIER/ICEBERG-411k`, `Stream 5: FormulaCF-411k`).
  - Explicitly EXCLUDES:
      * DB popularity & library shortcuts (`doc_pop`, `in_open_np`, `c1_s10`)
      * Pool-crowding sign-flip traps (`n_cands`, `*_gap12`, `*_z_top1`, `cons_p1_softmax`)
      * Fold-norm-shifted cosine/logit heads (`v9_logit`, unrenormalized `cmp_cos_top1`)
  - Enforces exact first-principles `monotone_constraints` (`-1` for match/fit scores, `+1` for mismatch/violation errors)
    in BOTH LightGBM and XGBoost, blended with Standard-Scaled Calibrated Logistic + CPU MLP and nested OOF Platt/Isotonic calibration.
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Single-Source-of-Truth Scale-Invariant Physics-Monotonic Schema (43 features)
# (`-1` => higher score means BETTER match => LOWER p_c3;
#  `+1` => higher score means WORSE mismatch/error => HIGHER p_c3;
#   `0` => neutral coverage flag)
# ---------------------------------------------------------------------------
C3_V4_FEATURE_SPECS: tuple[tuple[str, int], ...] = (
    # --- Block A: 411k Cross-Modal, Pairwise IsomerDiff & Forward-Spec Absolute Fit (12f) ---
    ("isodiff_cut_top1", -1),
    ("isodiff_cut_mean3", -1),
    ("cmg_cut_top1", -1),
    ("cmg_cut_mean3", -1),
    ("cmg_bi_top1", -1),
    ("cmg_bi_mean3", -1),
    ("cm_joint_cut_top1", -1),      # mean(cmg_cut_top1, isodiff_cut_top1)
    ("cm_joint_cut_mean3", -1),     # mean(cmg_cut_mean3, isodiff_cut_mean3)
    ("spg_wcos_top1", -1),
    ("spg_scos_top1", -1),
    ("spg_ent_top1", -1),
    ("spg_joint_top1", -1),         # mean(spg_wcos_top1, spg_scos_top1, spg_ent_top1)
    # --- Block B: 411k Neural Fingerprint Absolute Fit & Elemental Consistency (7f) ---
    ("v7_prob_top1", -1),
    ("v7_logit_top1", -1),
    ("v7_logit_mean3", -1),
    ("dm4_prob_top1", -1),
    ("dm4_logit_top1", -1),
    ("dm4_logit_mean3", -1),
    ("fp411_r1_neg_elem_l1", -1),   # stored as `-elem_l1` (higher = smaller elemental error => lower p_c3!)
    # --- Block C: Pure-Physics MAGMA-v2 + FlashAnalogNetwork (12f, ZERO neural domain shift!) ---
    ("magma_comp_r1", -1),
    ("magma_comp_max", -1),
    ("magma_exp_int_r1", -1),
    ("magma_exp_peak_r1", -1),
    ("magma_bde_r1", -1),
    ("magma_1cut_labile_r1", -1),
    ("magma_cascade_gain_r1", -1),
    ("magma_absent_labile_r1", +1),  # HIGHER absent-labile violation rate => HIGHER p_c3!
    ("magma_adduct_feas_r1", -1),
    ("magma_mass_acc_r1", -1),
    ("r1_ppm_err_abs", +1),          # HIGHER precursor mass error (ppm) => HIGHER p_c3!
    ("net_consensus_tan_r1", -1),
    # --- Block D: Cross-Paradigm Coherence (4f, invariant to isomer crowding & fold count!) ---
    ("agree_mean_pair_corr", -1),
    ("agree_fp_cm_corr", -1),
    ("agree_fp_phys_corr", -1),
    ("agree_cm_phys_corr", -1),
    # --- Block E: Coverage Flag (1f) ---
    ("has_411k_neural_cov", 0),
    # --- Block F: Modular Future-Stream Slots (Streams 1 / 2 / 5, 7f, NaN-native w/ slot dropout!) ---
    ("s1_frag_crossenc_top1", -1),
    ("s1_frag_crossenc_mean3", -1),
    ("s2_glacier_top1", -1),
    ("s2_iceberg_top1", -1),
    ("s5_fcf_top1_prob", -1),
    ("s5_fcf_r1_prob", -1),
    ("s5_fcf_r1_is_top1_formula", -1),
)

C3_V4_FEATURES: tuple[str, ...] = tuple(c for c, _ in C3_V4_FEATURE_SPECS)
C3_V4_MONOTONE: tuple[int, ...] = tuple(m for _, m in C3_V4_FEATURE_SPECS)

C3_V4_STREAM1_COLS: tuple[str, ...] = ("s1_frag_crossenc_top1", "s1_frag_crossenc_mean3")
C3_V4_STREAM2_COLS: tuple[str, ...] = ("s2_glacier_top1", "s2_iceberg_top1")
C3_V4_STREAM5_COLS: tuple[str, ...] = ("s5_fcf_top1_prob", "s5_fcf_r1_prob", "s5_fcf_r1_is_top1_formula")
C3_V4_FUTURE_SLOT_COLS: tuple[str, ...] = C3_V4_STREAM1_COLS + C3_V4_STREAM2_COLS + C3_V4_STREAM5_COLS

C3_V4_FAMILY_DROP_GROUPS: dict[str, tuple[str, ...]] = {
    "isodiff": ("isodiff_cut_top1", "isodiff_cut_mean3"),
    "cmg": ("cmg_cut_top1", "cmg_cut_mean3", "cmg_bi_top1", "cmg_bi_mean3"),
    "spg": ("spg_wcos_top1", "spg_scos_top1", "spg_ent_top1", "spg_joint_top1"),
    "fp_v7": ("v7_prob_top1", "v7_logit_top1", "v7_logit_mean3"),
    "fp_dm4": ("dm4_prob_top1", "dm4_logit_top1", "dm4_logit_mean3"),
    "net": ("net_consensus_tan_r1",),
    "stream1": C3_V4_STREAM1_COLS,
    "stream2": C3_V4_STREAM2_COLS,
    "stream5": C3_V4_STREAM5_COLS,
}

C3_V4_ALL_NEURAL_411K_COLS: tuple[str, ...] = (
    "isodiff_cut_top1", "isodiff_cut_mean3",
    "cmg_cut_top1", "cmg_cut_mean3", "cmg_bi_top1", "cmg_bi_mean3",
    "cm_joint_cut_top1", "cm_joint_cut_mean3",
    "spg_wcos_top1", "spg_scos_top1", "spg_ent_top1", "spg_joint_top1",
    "v7_prob_top1", "v7_logit_top1", "v7_logit_mean3",
    "dm4_prob_top1", "dm4_logit_top1", "dm4_logit_mean3",
    "fp411_r1_neg_elem_l1",
    "agree_mean_pair_corr", "agree_fp_cm_corr", "agree_fp_phys_corr", "agree_cm_phys_corr",
)


def _safe_arr(x: np.ndarray | Sequence[float] | None, n: int) -> np.ndarray:
    if x is None:
        return np.full(n, np.nan, dtype=np.float64)
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (n,):
        return np.full(n, np.nan, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, np.nan)


def _top1_and_mean3(arr: np.ndarray) -> tuple[float, float]:
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return math.nan, math.nan
    s = np.sort(fin)[::-1]
    return float(s[0]), float(s[: min(3, len(s))].mean())


def _z_vec(arr: np.ndarray) -> np.ndarray | None:
    fin_m = np.isfinite(arr)
    if int(fin_m.sum()) < 2:
        return None
    vals = arr[fin_m]
    sd = float(vals.std())
    if sd < 1e-7:
        return None
    mu = float(vals.mean())
    out = np.zeros_like(arr, dtype=np.float64)
    out[fin_m] = np.clip((vals - mu) / sd, -5.0, 5.0)
    return out


def _safe_corr(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return math.nan
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3:
        return math.nan
    xa, xb = a[m], b[m]
    sa, sb = float(xa.std()), float(xb.std())
    if sa < 1e-7 or sb < 1e-7:
        return math.nan
    return float(np.corrcoef(xa, xb)[0, 1])


def _nanmean_list(vals: Sequence[float]) -> float:
    fin = [float(v) for v in vals if math.isfinite(float(v))]
    return float(np.mean(fin)) if fin else math.nan


def extract_c3_v4_molecule_features(
    cand_arrays: Mapping[str, np.ndarray | Sequence[float] | None],
    *,
    n_cands: int | None = None,
    has_neg_spec: float = math.nan,
    external_rank_scores: np.ndarray | Sequence[float] | None = None,
) -> dict[str, float]:
    """Extract the exact 43-feature scale-invariant physics-monotonic `C3 Physics Judge v4` dict for ONE molecule."""
    if n_cands is None:
        n_cands = 0
        for v in cand_arrays.values():
            if v is not None:
                n_cands = len(v)
                break
    n = int(n_cands)
    feat: dict[str, float] = {k: math.nan for k in C3_V4_FEATURES}
    if n <= 0:
        feat["has_411k_neural_cov"] = 0.0
        return feat

    def g(key: str) -> np.ndarray:
        return _safe_arr(cand_arrays.get(key), n)

    # --- Block A: CrossModal-GINE, Pairwise IsomerDiff-Cut, SpecPred-GINE ---
    iso_cut = g("isodiff_cut")
    cmg_cut, cmg_bi = g("cmg_cut"), g("cmg_bi")
    spg_wcos, spg_scos, spg_ent = g("spg_wcos"), g("spg_scos"), g("spg_ent")

    feat["isodiff_cut_top1"], feat["isodiff_cut_mean3"] = _top1_and_mean3(iso_cut)
    feat["cmg_cut_top1"], feat["cmg_cut_mean3"] = _top1_and_mean3(cmg_cut)
    feat["cmg_bi_top1"], feat["cmg_bi_mean3"] = _top1_and_mean3(cmg_bi)
    feat["cm_joint_cut_top1"] = _nanmean_list([feat["cmg_cut_top1"], feat["isodiff_cut_top1"]])
    feat["cm_joint_cut_mean3"] = _nanmean_list([feat["cmg_cut_mean3"], feat["isodiff_cut_mean3"]])

    feat["spg_wcos_top1"], _ = _top1_and_mean3(spg_wcos)
    feat["spg_scos_top1"], _ = _top1_and_mean3(spg_scos)
    feat["spg_ent_top1"], _ = _top1_and_mean3(spg_ent)
    feat["spg_joint_top1"] = _nanmean_list([feat["spg_wcos_top1"], feat["spg_scos_top1"], feat["spg_ent_top1"]])

    # --- Block B: 411k FP (v7 & dm4) ---
    v7p, v7l = g("v7_prob"), g("v7_logit")
    dm4p, dm4l = g("dm4_prob"), g("dm4_logit")
    v7_el, dm4_el = g("v7_elem_l1"), g("dm4_elem_l1")

    feat["v7_prob_top1"], _ = _top1_and_mean3(v7p)
    feat["v7_logit_top1"], feat["v7_logit_mean3"] = _top1_and_mean3(v7l)
    feat["dm4_prob_top1"], _ = _top1_and_mean3(dm4p)
    feat["dm4_logit_top1"], feat["dm4_logit_mean3"] = _top1_and_mean3(dm4l)

    # --- Consensus Rank-1 Selection (purely internal, zero DB-pop shortcut) ---
    z_fp_list = [z for z in (_z_vec(v7l), _z_vec(dm4l), _z_vec(v7p), _z_vec(dm4p)) if z is not None]
    z_cm_list = [z for z in (_z_vec(cmg_bi), _z_vec(cmg_cut), _z_vec(iso_cut)) if z is not None]
    z_sp_list = [z for z in (_z_vec(spg_wcos), _z_vec(spg_ent)) if z is not None]
    magma_comp = g("magma_composite")
    z_phys = _z_vec(magma_comp)

    z_fp = np.mean(z_fp_list, axis=0) if z_fp_list else None
    z_cm = np.mean(z_cm_list, axis=0) if z_cm_list else None
    z_sp = np.mean(z_sp_list, axis=0) if z_sp_list else None

    feat["has_411k_neural_cov"] = float(bool(z_fp_list or z_cm_list or z_sp_list))

    ext_sc = _safe_arr(external_rank_scores, n) if external_rank_scores is not None else None
    if ext_sc is not None and int(np.isfinite(ext_sc).sum()) >= 2:
        cons = ext_sc
    else:
        acc = np.zeros(n, dtype=np.float64)
        wsum = 0.0
        for zv, w in ((z_fp, 0.40), (z_cm, 0.33), (z_sp, 0.15), (z_phys, 0.12)):
            if zv is not None:
                acc += w * zv
                wsum += w
        cons = (acc / wsum) if wsum > 1e-8 else np.zeros(n, dtype=np.float64)

    r1_idx = int(np.argsort(-np.where(np.isfinite(cons), cons, -1e9), kind="stable")[0])

    def _at_r1(arr: np.ndarray) -> float:
        return float(arr[r1_idx]) if math.isfinite(arr[r1_idx]) else math.nan

    feat["fp411_r1_neg_elem_l1"] = _nanmean_list([_at_r1(v7_el), _at_r1(dm4_el)])

    # --- Block C: Pure-Physics MAGMA-v2 + FlashAnalogNetwork ---
    feat["magma_comp_r1"] = _at_r1(magma_comp)
    feat["magma_comp_max"], _ = _top1_and_mean3(magma_comp)
    feat["magma_exp_int_r1"] = _at_r1(g("magma_exp_int_frac"))
    feat["magma_exp_peak_r1"] = _at_r1(g("magma_exp_peak_frac"))
    feat["magma_bde_r1"] = _at_r1(g("magma_bde_score"))
    feat["magma_1cut_labile_r1"] = _at_r1(g("magma_1cut_labile_int"))
    feat["magma_cascade_gain_r1"] = _at_r1(g("magma_cascade_gain_int"))
    feat["magma_absent_labile_r1"] = _at_r1(g("magma_absent_labile_rate"))
    feat["magma_adduct_feas_r1"] = _at_r1(g("magma_adduct_feas"))
    feat["magma_mass_acc_r1"] = _at_r1(g("magma_mass_acc"))

    ppm_v = _at_r1(g("ppm_err"))
    feat["r1_ppm_err_abs"] = abs(ppm_v) if math.isfinite(ppm_v) else math.nan
    feat["net_consensus_tan_r1"] = _at_r1(g("net_consensus_tan"))

    # --- Block D: Cross-Paradigm Coherence ---
    feat["agree_fp_cm_corr"] = _safe_corr(z_fp, z_cm)
    feat["agree_fp_phys_corr"] = _safe_corr(z_fp, z_phys)
    feat["agree_cm_phys_corr"] = _safe_corr(z_cm, z_phys)
    paradigms = [zv for zv in (z_fp, z_cm, z_sp, z_phys) if zv is not None]
    pair_corrs = []
    for i in range(len(paradigms)):
        for j in range(i + 1, len(paradigms)):
            c_ij = _safe_corr(paradigms[i], paradigms[j])
            if math.isfinite(c_ij):
                pair_corrs.append(c_ij)
    feat["agree_mean_pair_corr"] = float(np.mean(pair_corrs)) if pair_corrs else math.nan

    # --- Block F: Modular Future-Stream Slots (Streams 1 / 2 / 5) ---
    feat["s1_frag_crossenc_top1"], feat["s1_frag_crossenc_mean3"] = _top1_and_mean3(g("s1_frag_crossenc"))
    feat["s2_glacier_top1"], _ = _top1_and_mean3(g("s2_glacier"))
    feat["s2_iceberg_top1"], _ = _top1_and_mean3(g("s2_iceberg"))

    s5_p, s5_top = g("s5_fcf_prob"), g("s5_fcf_is_top1")
    feat["s5_fcf_top1_prob"], _ = _top1_and_mean3(s5_p)
    feat["s5_fcf_r1_prob"] = _at_r1(s5_p)
    if math.isfinite(s5_top[r1_idx]):
        feat["s5_fcf_r1_is_top1_formula"] = float(s5_top[r1_idx] > 0.5)

    return feat


def dict_to_feature_vector(feat_dict: Mapping[str, float], feature_names: Sequence[str] = C3_V4_FEATURES) -> np.ndarray:
    out = np.full(len(feature_names), np.nan, dtype=np.float32)
    for i, c in enumerate(feature_names):
        v = feat_dict.get(c, math.nan)
        if v is not None and math.isfinite(float(v)):
            out[i] = float(v)
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _patch_sklearn_estimator_compat(obj: Any) -> Any:
    """Recursively patch cross-version `sklearn` attributes (e.g. `sklearn 1.9.1 -> 1.6.1` `LogisticRegression.multi_class`)."""
    if obj is None:
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            _patch_sklearn_estimator_compat(v)
        return obj
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _patch_sklearn_estimator_compat(v)
        return obj
    if hasattr(obj, "steps") and isinstance(getattr(obj, "steps"), list):
        for _, st in obj.steps:
            _patch_sklearn_estimator_compat(st)
    cls_name = type(obj).__name__
    if cls_name == "LogisticRegression" or (hasattr(obj, "coef_") and hasattr(obj, "intercept_") and hasattr(obj, "classes_")):
        if not hasattr(obj, "multi_class"):
            try:
                setattr(obj, "multi_class", "auto")
            except Exception:
                pass
    return obj


def _extract_pure_numpy_linmlp_fold(fd: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract version-agnostic pure-NumPy weights from a pickled `sklearn` `(lr, mlp)` fold dict."""
    try:
        def _extract_pre(pipe: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
            ns = getattr(pipe, "named_steps", {})
            imp = ns["imp"]
            sc = ns["sc"]
            clip = ns.get("clip")
            stats = np.asarray(imp.statistics_, dtype=np.float64)
            mean_ = np.asarray(sc.mean_, dtype=np.float64)
            scale_ = np.asarray(sc.scale_, dtype=np.float64)
            scale_ = np.where(np.abs(scale_) < 1e-12, 1.0, scale_)
            kw = getattr(clip, "kw_args", None) or {}
            a_min = float(kw.get("a_min", -4.0))
            a_max = float(kw.get("a_max", 4.0))
            return stats, mean_, scale_, a_min, a_max

        lr_p = fd["lr"]
        mlp_p = fd["mlp"]
        lr_stats, lr_mu, lr_sc, lr_lo, lr_hi = _extract_pre(lr_p)
        mlp_stats, mlp_mu, mlp_sc, mlp_lo, mlp_hi = _extract_pre(mlp_p)
        lr_clf = lr_p.named_steps["clf"]
        mlp_clf = mlp_p.named_steps["clf"]
        lr_classes = list(np.asarray(lr_clf.classes_).tolist())
        mlp_classes = list(np.asarray(mlp_clf.classes_).tolist())
        if lr_classes != [0, 1] or mlp_classes != [0, 1]:
            return None
        if str(getattr(mlp_clf, "out_activation_", "logistic")) != "logistic":
            return None
        return {
            "w_lr": float(fd.get("w_lr", 0.5)),
            "lr_stats": lr_stats,
            "lr_mu": lr_mu,
            "lr_sc": lr_sc,
            "lr_lo": lr_lo,
            "lr_hi": lr_hi,
            "lr_coef": np.asarray(lr_clf.coef_, dtype=np.float64).reshape(-1),
            "lr_int": float(np.asarray(lr_clf.intercept_, dtype=np.float64).reshape(-1)[0]),
            "mlp_stats": mlp_stats,
            "mlp_mu": mlp_mu,
            "mlp_sc": mlp_sc,
            "mlp_lo": mlp_lo,
            "mlp_hi": mlp_hi,
            "mlp_act": str(getattr(mlp_clf, "activation", "relu")),
            "mlp_coefs": [np.asarray(w, dtype=np.float64) for w in mlp_clf.coefs_],
            "mlp_ints": [np.asarray(b, dtype=np.float64) for b in mlp_clf.intercepts_],
        }
    except Exception:
        return None


def _predict_pure_numpy_linmlp_fold(np_fd: Mapping[str, Any], Xf: np.ndarray) -> np.ndarray:
    """Bit-exact pure-NumPy forward pass for `(SimpleImputer -> StandardScaler -> clip -> LR + MLP)`."""
    X64 = np.asarray(Xf, dtype=np.float64)

    def _pre(stats: np.ndarray, mu: np.ndarray, sc: np.ndarray, lo: float, hi: float) -> np.ndarray:
        x = np.where(np.isfinite(X64), X64, stats[None, :])
        x = (x - mu[None, :]) / sc[None, :]
        return np.clip(x, lo, hi)

    x_lr = _pre(np_fd["lr_stats"], np_fd["lr_mu"], np_fd["lr_sc"], np_fd["lr_lo"], np_fd["lr_hi"])
    p_lr = _sigmoid(x_lr @ np_fd["lr_coef"] + float(np_fd["lr_int"]))

    h = _pre(np_fd["mlp_stats"], np_fd["mlp_mu"], np_fd["mlp_sc"], np_fd["mlp_lo"], np_fd["mlp_hi"])
    act = str(np_fd["mlp_act"])
    coefs = np_fd["mlp_coefs"]
    ints = np_fd["mlp_ints"]
    for li, (W, b) in enumerate(zip(coefs, ints)):
        h = h @ W + b[None, :]
        if li < len(coefs) - 1:
            if act == "relu":
                h = np.maximum(h, 0.0)
            elif act == "tanh":
                h = np.tanh(h)
            elif act == "logistic":
                h = _sigmoid(h)
        else:
            h = _sigmoid(h)
    p_mlp = h.reshape(-1)
    w_lr = float(np_fd["w_lr"])
    return w_lr * p_lr + (1.0 - w_lr) * p_mlp


def resolve_c3_judge_dir(
    bundle_dir: str | Path,
    version: str = "v4_411k",
    explicit_dir: str | Path | None = None,
    external_roots: Sequence[str | Path] | None = None,
) -> Path:
    """Discover Clean-Room `c3_judge_v4_411k` directory cleanly across bundle & Kaggle/Colab roots."""
    if explicit_dir:
        exp_p = Path(explicit_dir)
        if (exp_p / "c3_judge_v4_meta.json").is_file() or (exp_p / "c3_judge_meta.json").is_file():
            return exp_p
    bdir = Path(bundle_dir)
    v = str(version or "v4_411k").strip().lower()
    if v in ("v4", "v4_411k", "c3_judge_v4", "c3_judge_v4_411k"):
        cands: list[Path] = [
            bdir / "c3_judge_v4_411k",
            bdir / "artifacts" / "models" / "c3_judge_v4_411k",
            bdir / "models" / "c3_judge_v4_411k",
        ]
        for er in (external_roots or ()):
            ep = Path(er)
            cands.extend([
                ep / "c3_judge_v4_411k",
                ep / "artifacts" / "models" / "c3_judge_v4_411k",
                ep,
            ])
        for c in cands:
            if (c / "c3_judge_v4_meta.json").is_file():
                return c
        return bdir / "artifacts" / "models" / "c3_judge_v4_411k"
    return bdir / "artifacts" / "models" / "c3_physics_judge_v3_no_atlas"


class C3PhysicsJudgeV4Ensemble:
    """Production CPU-only 3-family physics-monotonic calibrated Clean-Room `C3 Physics Judge v4 (411k)` ensemble."""

    def __init__(self, model_dir: Path | str, *, num_threads: int = 4) -> None:
        import lightgbm as lgb
        import xgboost as xgb

        self.model_dir = Path(model_dir)
        self.num_threads = max(1, int(num_threads))
        self.meta: dict[str, Any] = json.loads((self.model_dir / "c3_judge_v4_meta.json").read_text(encoding="utf-8"))
        self.feature_names: tuple[str, ...] = tuple(self.meta["feature_names"])
        self.blend_weights: dict[str, float] = dict(self.meta["blend_weights"])
        self.calibrator: dict[str, Any] = json.loads((self.model_dir / "calibrator.json").read_text(encoding="utf-8"))

        self.lgb_models: list[Any] = []
        self.xgb_models: list[Any] = []
        for f in range(int(self.meta.get("n_folds", 5))):
            lp = self.model_dir / f"lgb_fold{f}.txt"
            if lp.is_file():
                self.lgb_models.append(lgb.Booster(model_file=str(lp)))
            xp = self.model_dir / f"xgb_fold{f}.json"
            if xp.is_file():
                bst = xgb.Booster()
                bst.load_model(str(xp))
                bst.set_param({"nthread": self.num_threads})
                self.xgb_models.append(bst)

        with (self.model_dir / "linmlp_folds.pkl").open("rb") as fh:
            self.linmlp_folds: list[dict[str, Any]] = pickle.load(fh)
        _patch_sklearn_estimator_compat(self.linmlp_folds)
        self._np_linmlp_folds: list[dict[str, Any] | None] = [
            _extract_pure_numpy_linmlp_fold(fd) for fd in self.linmlp_folds
        ]

        assert self.lgb_models and self.xgb_models and self.linmlp_folds, f"Incomplete C3 Judge v4 bundle in {self.model_dir}"

    def _apply_calibration(self, raw_p: np.ndarray) -> np.ndarray:
        kind = str(self.calibrator.get("kind", "platt"))
        if kind == "platt":
            a = float(self.calibrator["coef"])
            b = float(self.calibrator["intercept"])
            return _sigmoid(a * _logit(raw_p) + b)
        if kind == "isotonic":
            xs = np.asarray(self.calibrator["x_thresholds"], dtype=np.float64)
            ys = np.asarray(self.calibrator["y_thresholds"], dtype=np.float64)
            return np.interp(np.clip(raw_p, 0.0, 1.0), xs, ys)
        return np.clip(raw_p, 1e-6, 1.0 - 1e-6)

    def predict_proba_matrix(self, X: np.ndarray, *, target_prior: float | None = None) -> dict[str, np.ndarray]:
        """Return calibrated `p_c3` (optionally Bayes-shifted to `target_prior`) & per-family probs (pure CPU)."""
        import xgboost as xgb

        Xf = np.asarray(X, dtype=np.float32)
        n = len(Xf)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return {"p_c3": z, "p_raw": z, "p_lgb": z, "p_xgb": z, "p_linmlp": z}

        p_lgb = np.mean([b.predict(Xf, num_threads=self.num_threads) for b in self.lgb_models], axis=0)
        dmat = xgb.DMatrix(Xf, feature_names=list(self.feature_names))
        p_xgb = np.mean([b.predict(dmat) for b in self.xgb_models], axis=0)

        p_lm_folds = []
        for idx_f, fd in enumerate(self.linmlp_folds):
            np_fd = self._np_linmlp_folds[idx_f] if idx_f < len(self._np_linmlp_folds) else None
            if np_fd is not None:
                p_lm_folds.append(_predict_pure_numpy_linmlp_fold(np_fd, Xf))
            else:
                _patch_sklearn_estimator_compat(fd)
                p_lr = fd["lr"].predict_proba(Xf)[:, 1]
                p_mlp = fd["mlp"].predict_proba(Xf)[:, 1]
                w_lr = float(fd.get("w_lr", 0.5))
                p_lm_folds.append(w_lr * p_lr + (1.0 - w_lr) * p_mlp)
        p_linmlp = np.mean(p_lm_folds, axis=0)

        w_l = float(self.blend_weights.get("lgb", 0.45))
        w_x = float(self.blend_weights.get("xgb", 0.40))
        w_m = float(self.blend_weights.get("linmlp", 0.15))
        ws = max(w_l + w_x + w_m, 1e-8)
        p_raw = np.clip((w_l * p_lgb + w_x * p_xgb + w_m * p_linmlp) / ws, 1e-6, 1.0 - 1e-6)
        p_cal = np.clip(self._apply_calibration(p_raw), 1e-6, 1.0 - 1e-6)
        if target_prior is not None:
            pi_tr = float(self.calibrator.get("pi_train", 0.5))
            lo_tr = math.log(max(pi_tr, 1e-6) / max(1.0 - pi_tr, 1e-6))
            lo_tg = math.log(max(float(target_prior), 1e-6) / max(1.0 - float(target_prior), 1e-6))
            p_cal = np.clip(_sigmoid(_logit(p_cal) + (lo_tg - lo_tr)), 1e-6, 1.0 - 1e-6)
        return {
            "p_c3": p_cal.astype(np.float64),
            "p_raw": p_raw.astype(np.float64),
            "p_lgb": p_lgb.astype(np.float64),
            "p_xgb": p_xgb.astype(np.float64),
            "p_linmlp": p_linmlp.astype(np.float64),
        }

    def predict_single(self, feat_dict: Mapping[str, float], *, target_prior: float | None = None) -> float:
        x = dict_to_feature_vector(feat_dict, self.feature_names)[None, :]
        return float(self.predict_proba_matrix(x, target_prior=target_prior)["p_c3"][0])


__all__ = [
    "C3PhysicsJudgeV4Ensemble",
    "C3_V4_ALL_NEURAL_411K_COLS",
    "C3_V4_FAMILY_DROP_GROUPS",
    "C3_V4_FEATURES",
    "C3_V4_FEATURE_SPECS",
    "C3_V4_FUTURE_SLOT_COLS",
    "C3_V4_MONOTONE",
    "C3_V4_STREAM1_COLS",
    "C3_V4_STREAM2_COLS",
    "C3_V4_STREAM5_COLS",
    "dict_to_feature_vector",
    "extract_c3_v4_molecule_features",
    "resolve_c3_judge_dir",
]
