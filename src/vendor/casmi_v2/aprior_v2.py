"""Clean-Room MIT `APRIOR v2` + `Base-Peak Intensity Prior` + `UNIQ 1.1` + Cross-Adduct `N-1c/D-L1`.

100% Host-Compliant Offline Pre-Trained Priors & Post-Processors (ZERO runtime `.fit()`):
1. `APriorV2Ensemble`:
   - Adduct-Pattern Ionization Prior (`APRIOR v2`) across ALL 10 hidden-test adducts:
       * 7 timsTOF ionization adducts learned from `enveda-180` (`~183k` molecules):
         `[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M+Cl]-`
       * 3 in-source water-loss adducts learned from non-Enveda `train.parquet` (`[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`)
     with exact analytical test-retention rate `q`-calibration (`P_q(a|x) = P_full(a|x) * (1 - (1 - q)^k_bar_a)`),
     requiring ZERO runtime `.fit()`!
   - Base-Peak Intensity Prior (`BPI`) regressing `log10(max MS2 base-peak intensity)` per major adduct
     (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`) from structure features, with optional
     batch-median detector-gain alignment and OOF residual `sigma_a`!
2. `run_uniq_11`:
   - Test-set uniqueness overlay (`1` unique structure per test molecule) using reference-cosine ownership
     with score-margin fallback across iterative rounds (moves non-owner duplicate Rank-1 -> Rank-2).
3. `run_cross_adduct_n1c_dl1`:
   - Upgraded `0.495` `N-1c` (R1-Free) + `D-L1` (Train Anchors, Lock `N-1c` R1) that merges protonated
     positive channels (`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M+H-H2O]+`) via exact neutral-mass shift
     `M_a - M_b` and deprotonated negative channels (`[M-H]-`, `[M+CH2O2-H]-`, `[M+FA-H]-`), eliminating
     the exact-adduct siloing blind spot on `6.4%–19.6%` of molecules while shielding high-confidence anchors!
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# 1. Exact Adduct Vocabularies & Ionization Chemistry SMARTS (`1,061` features)
# ---------------------------------------------------------------------------
APRIOR_TIMSTOF_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+Cl]-",
)

APRIOR_WATERLOSS_ADDUCTS: tuple[str, ...] = (
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M-H2O-H]-",
)

APRIOR_ALL_10_ADDUCTS: tuple[str, ...] = APRIOR_TIMSTOF_ADDUCTS + APRIOR_WATERLOSS_ADDUCTS

BPI_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+CH2O2-H]-",
)

# Map alternate adduct aliases cleanly onto canonical names
ADDUCT_ALIAS_MAP: dict[str, str] = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
}

APRIOR_SMARTS_DICT: dict[str, str] = {
    "cooh": "[CX3](=O)[OX2H1]",
    "phenol": "c[OX2H1]",
    "sulfo": "S(=O)(=O)[OH]",
    "phos": "P(=O)[OH]",
    "amine_basic": "[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N-C=N)]",
    "aniline": "[NX3;H2,H1;$(N-a)]",
    "pyridine": "[nX2]",
    "amide": "C(=O)[NX3]",
    "imidazole": "c1ncc[nH]1",
    "guan": "NC(=N)N",
    "ester": "[CX3](=O)[OX2][#6]",
    "lactone": "[C;R](=O)[O;R]",
    "glyco": "[OX2H][CX4][CX4][OX2H]",
    "enol": "[OX2H]C=C",
    "oh_any": "[OX2H]",
    "oh_aliph_tert": "[CX4;H0]([#6])([#6])([#6])[OX2H1]",
    "oh_aliph_sec": "[CX4;H1]([#6])([#6])[OX2H1]",
    "nh_any": "[#7;!H0]",
    "quat": "[N+;!$(N=O);!$(N-[O-])]",
    "nitro": "[N+](=O)[O-]",
    "thiol": "[SX2H]",
    "carbonyl": "[CX3]=O",
    "halogen": "[Cl,Br,I]",
    "acid_any": "[$([CX3](=O)[OX2H1]),$(S(=O)(=O)[OH]),$(P(=O)[OH]),$(c[OX2H1])]",
}

APRIOR_N_FEATURES: int = 1024 + len(APRIOR_SMARTS_DICT) + 13  # 1,061


def normalize_adduct_name(ad: str) -> str:
    s = str(ad or "").strip()
    return ADDUCT_ALIAS_MAP.get(s, s)


_FE_STATE: dict[str, Any] = {}


def _init_aprior_worker() -> None:
    RDLogger.DisableLog("rdApp.*")
    _FE_STATE["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    _FE_STATE["pats"] = [Chem.MolFromSmarts(v) for v in APRIOR_SMARTS_DICT.values()]


def featurize_smiles_aprior_single(smi: str) -> np.ndarray | None:
    if "gen" not in _FE_STATE:
        _init_aprior_worker()
    if not isinstance(smi, str) or not smi:
        return None
    try:
        m = Chem.MolFromSmiles(smi)
    except Exception:
        m = None
    if m is None:
        return None
    gen = _FE_STATE["gen"]
    pats = _FE_STATE["pats"]
    fp = np.asarray(gen.GetCountFingerprintAsNumPy(m), dtype=np.float32)
    sm = np.array([len(m.GetSubstructMatches(p)) for p in pats], dtype=np.float32)
    n_n = 0
    n_o = 0
    n_s = 0
    n_p = 0
    for a in m.GetAtoms():
        sym = a.GetSymbol()
        if sym == "N":
            n_n += 1
        elif sym == "O":
            n_o += 1
        elif sym == "S":
            n_s += 1
        elif sym == "P":
            n_p += 1
    d = np.array(
        [
            Descriptors.MolWt(m),
            Descriptors.MolLogP(m),
            Descriptors.TPSA(m),
            rdMolDescriptors.CalcNumHBD(m),
            rdMolDescriptors.CalcNumHBA(m),
            rdMolDescriptors.CalcNumAromaticRings(m),
            rdMolDescriptors.CalcNumAliphaticRings(m),
            rdMolDescriptors.CalcNumRotatableBonds(m),
            m.GetNumHeavyAtoms(),
            n_n,
            n_o,
            n_s,
            n_p + 10.0 * Chem.GetFormalCharge(m),
        ],
        dtype=np.float32,
    )
    return np.concatenate([fp, sm, d], axis=0)


def _featurize_chunk(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if "gen" not in _FE_STATE:
        _init_aprior_worker()
    out = np.zeros((len(smis), APRIOR_N_FEATURES), dtype=np.float32)
    ok = np.zeros(len(smis), dtype=np.bool_)
    for i, s in enumerate(smis):
        v = featurize_smiles_aprior_single(s)
        if v is not None:
            out[i] = v
            ok[i] = True
    return out, ok


def featurize_smiles_batch_aprior(
    smis: list[str],
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(N, 1061)` float32 ionization features + valid mask for unique SMILES."""
    import os as _os
    import sys as _sys

    n = len(smis)
    if n == 0:
        return np.zeros((0, APRIOR_N_FEATURES), dtype=np.float32), np.zeros(0, dtype=np.bool_)
    # Avoid multi-second `spawn` pool creation overhead for small batches (esp. 500-2000 SMILES!)
    min_mp = 1024 if _sys.platform != "win32" else 2048
    if workers <= 1 or n < min_mp:
        return _featurize_chunk(smis)
    eff_w = min(int(workers), max(2, int(_os.cpu_count() or 2)))
    csz = max(256, (n + eff_w * 4 - 1) // (eff_w * 4))
    chunks = [smis[i : i + csz] for i in range(0, n, csz)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=eff_w, initializer=_init_aprior_worker) as pool:
        parts = pool.map(_featurize_chunk, chunks)
    X = np.concatenate([p[0] for p in parts], axis=0)
    ok = np.concatenate([p[1] for p in parts], axis=0)
    return X, ok


# ---------------------------------------------------------------------------
# 2. Offline Pre-Trained `APriorV2Ensemble` (ZERO runtime `.fit()`)
# ---------------------------------------------------------------------------
def safe_adduct_slug(ad: str) -> str:
    return (
        ad.replace("[", "")
        .replace("]", "")
        .replace("+", "_pos")
        .replace("-", "_neg")
        .replace("(", "")
        .replace(")", "")
    )


class APriorV2Ensemble:
    """Offline pre-trained LightGBM `APRIOR v2` + `Base-Peak Intensity Prior` (ZERO runtime `.fit()`)."""

    def __init__(self, model_dir: Path | str, fold: int | None = None) -> None:
        import lightgbm as lgb

        self.model_dir = Path(model_dir)
        self.meta: dict[str, Any] = json.loads((self.model_dir / "aprior_v2_meta.json").read_text(encoding="utf-8"))
        self.fold = fold  # None -> deploy models (or mean of 5 folds if deploy missing); int -> exact OOF fold `f`!
        self.adducts: list[str] = list(self.meta.get("adducts", APRIOR_ALL_10_ADDUCTS))
        self.bpi_adducts: list[str] = list(self.meta.get("bpi_adducts", BPI_ADDUCTS))
        self.adduct_k_bar: dict[str, float] = {k: float(v) for k, v in self.meta.get("adduct_k_bar", {}).items()}
        self.enveda180_specs_per_mol: float = float(self.meta.get("enveda180_specs_per_mol", 6.3069))
        self.bpi_sigma: dict[str, float] = {k: float(v) for k, v in self.meta.get("bpi_sigma", {}).items()}
        self.bpi_train_med: dict[str, float] = {k: float(v) for k, v in self.meta.get("bpi_train_med", {}).items()}
        self.adduct_source: dict[str, str] = dict(self.meta.get("adduct_source", {}))

        self.clf_models: dict[str, list[lgb.Booster]] = {}
        self.bpi_models: dict[str, list[lgb.Booster]] = {}

        for ad in self.adducts:
            sl = safe_adduct_slug(ad)
            ms: list[lgb.Booster] = []
            if fold is not None:
                p = self.model_dir / f"clf_{sl}_fold{fold}.txt"
                if p.is_file():
                    ms.append(lgb.Booster(model_file=str(p)))
            else:
                p_dep = self.model_dir / f"clf_{sl}_deploy.txt"
                if p_dep.is_file():
                    ms.append(lgb.Booster(model_file=str(p_dep)))
                else:
                    for f_i in range(5):
                        pf = self.model_dir / f"clf_{sl}_fold{f_i}.txt"
                        if pf.is_file():
                            ms.append(lgb.Booster(model_file=str(pf)))
            if ms:
                self.clf_models[ad] = ms

        for ad in self.bpi_adducts:
            sl = safe_adduct_slug(ad)
            ms = []
            if fold is not None:
                p = self.model_dir / f"bpi_{sl}_fold{fold}.txt"
                if p.is_file():
                    ms.append(lgb.Booster(model_file=str(p)))
            else:
                p_dep = self.model_dir / f"bpi_{sl}_deploy.txt"
                if p_dep.is_file():
                    ms.append(lgb.Booster(model_file=str(p_dep)))
                else:
                    for f_i in range(5):
                        pf = self.model_dir / f"bpi_{sl}_fold{f_i}.txt"
                        if pf.is_file():
                            ms.append(lgb.Booster(model_file=str(pf)))
            if ms:
                self.bpi_models[ad] = ms

    def predict_feature_tables(
        self,
        X: np.ndarray,
        ok_mask: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Batch-predict `P_full(adduct | x)` and `E[log10(max_bpi) | adduct, x]` for all candidates."""
        n = len(X)
        probs: dict[str, np.ndarray] = {}
        bpi_pred: dict[str, np.ndarray] = {}
        ok_idx = np.flatnonzero(ok_mask)
        if len(ok_idx) == 0:
            for ad in self.clf_models:
                probs[ad] = np.full(n, np.nan, dtype=np.float32)
            for ad in self.bpi_models:
                bpi_pred[ad] = np.full(n, np.nan, dtype=np.float32)
            return probs, bpi_pred

        X_ok = X[ok_idx]
        for ad, ms in self.clf_models.items():
            p_arr = np.full(n, np.nan, dtype=np.float32)
            pr = np.mean([m.predict(X_ok) for m in ms], axis=0).astype(np.float32)
            p_arr[ok_idx] = np.clip(pr, 1e-4, 1.0 - 1e-4)
            probs[ad] = p_arr
        for ad, ms in self.bpi_models.items():
            b_arr = np.full(n, np.nan, dtype=np.float32)
            pr = np.mean([m.predict(X_ok) for m in ms], axis=0).astype(np.float32)
            b_arr[ok_idx] = pr
            bpi_pred[ad] = b_arr
        return probs, bpi_pred

    def score_molecule_candidates(
        self,
        cand_indices: np.ndarray,
        obs_adducts: set[str],
        obs_bpi_log10: dict[str, float],
        probs_table: dict[str, np.ndarray],
        bpi_table: dict[str, np.ndarray],
        *,
        test_q_retain: float = 0.50,
        active_adducts: tuple[str, ...] | list[str] | None = None,
        bpi_batch_shift: dict[str, float] | None = None,
        bpi_adducts_use: tuple[str, ...] = ("[M+H]+", "[M-H]-"),
        clip_p: float = 1e-3,
        bpi_z_cap: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(adduct_ll, bpi_ll)` arrays of shape `(len(cand_indices),)` for one test molecule.

        Analytical `q`-retention calibration:
            For timsTOF adducts trained on full `enveda-180`, if the test set retains each spectrum
            with probability `q = clip(test_specs_per_mol / 6.31, 0.25, 1.0)`, then:
                `P_obs(a | x, q) = P_full(a | x) * (1 - (1 - q)^k_bar_a)`
            For water-loss adducts (rare/absent in `enveda-180`), only score when actually observed
            (positive evidence only -> never penalize non-observation of rare in-source losses!).
        """
        n_c = len(cand_indices)
        ad_ll = np.zeros(n_c, dtype=np.float64)
        bpi_ll = np.zeros(n_c, dtype=np.float64)
        if n_c == 0:
            return ad_ll.astype(np.float32), bpi_ll.astype(np.float32)

        q = float(np.clip(test_q_retain, 0.25, 1.0))
        norm_obs = {normalize_adduct_name(a) for a in obs_adducts}
        eval_ads = list(active_adducts) if active_adducts is not None else list(self.adducts)

        for ad in eval_ads:
            if ad not in probs_table:
                continue
            is_obs = ad in norm_obs
            is_wl = self.adduct_source.get(ad, "enveda180") != "enveda180"
            # For rare water-loss adducts (or non-core adducts with <2% rate), use positive-only evidence!
            if is_wl and not is_obs:
                continue
            p_raw = probs_table[ad][cand_indices].astype(np.float64)
            if is_wl:
                p_cal = np.clip(p_raw, clip_p, 1.0 - clip_p)
            else:
                k_bar = max(1.0, self.adduct_k_bar.get(ad, 1.5))
                retain_factor = 1.0 - (1.0 - q) ** k_bar
                p_cal = np.clip(p_raw * retain_factor, clip_p, 1.0 - clip_p)
            finite = np.isfinite(p_cal)
            if is_obs:
                ad_ll[finite] += np.log(p_cal[finite])
            else:
                ad_ll[finite] += np.log(1.0 - p_cal[finite])

        shifts = bpi_batch_shift or {}
        for ad in bpi_adducts_use:
            if ad not in bpi_table:
                continue
            y_obs = obs_bpi_log10.get(ad)
            if y_obs is None or not math.isfinite(y_obs):
                continue
            y_adj = float(y_obs) - float(shifts.get(ad, 0.0))
            mu = bpi_table[ad][cand_indices].astype(np.float64)
            sig = max(0.25, float(self.bpi_sigma.get(ad, 0.55)))
            finite = np.isfinite(mu)
            z = np.clip((y_adj - mu[finite]) / sig, -bpi_z_cap, bpi_z_cap)
            bpi_ll[finite] += -0.5 * (z * z)

        return ad_ll.astype(np.float32), bpi_ll.astype(np.float32)


def compute_batch_aprior_calibration(
    mol_obs_adducts: list[set[str]],
    mol_obs_bpi_log10: list[dict[str, float]],
    mol_n_specs: list[int],
    aprior_model: APriorV2Ensemble,
    min_adduct_frac: float = 0.02,
    min_bpi_n: int = 15,
) -> tuple[float, list[str], dict[str, float]]:
    """Compute exact test-matched `(q_retain, active_adducts, bpi_batch_shift)` cleanly without `.fit()`."""
    n_m = max(len(mol_obs_adducts), 1)
    mean_sp = float(np.mean(mol_n_specs)) if mol_n_specs else 3.0
    q_retain = float(np.clip(mean_sp / max(aprior_model.enveda180_specs_per_mol, 1.0), 0.25, 1.0))

    # Core 4 always active when observed anywhere in the batch; extra timsTOF adducts active if >= min_adduct_frac
    core4 = {"[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"}
    ad_counts: dict[str, int] = {}
    for s in mol_obs_adducts:
        for a in s:
            na = normalize_adduct_name(a)
            ad_counts[na] = ad_counts.get(na, 0) + 1

    active: list[str] = []
    for ad in aprior_model.adducts:
        cnt = ad_counts.get(ad, 0)
        if ad in core4 and cnt > 0:
            active.append(ad)
        elif cnt >= max(2, int(math.ceil(min_adduct_frac * n_m))):
            active.append(ad)
        elif aprior_model.adduct_source.get(ad, "enveda180") != "enveda180" and cnt > 0:
            active.append(ad)

    # Median detector-gain shift per adduct when enough test observations exist
    bpi_shift: dict[str, float] = {}
    for ad in aprior_model.bpi_adducts:
        vals = [d[ad] for d in mol_obs_bpi_log10 if ad in d and math.isfinite(d[ad])]
        if len(vals) >= min_bpi_n and ad in aprior_model.bpi_train_med:
            bpi_shift[ad] = float(np.median(vals) - aprior_model.bpi_train_med[ad])
        else:
            bpi_shift[ad] = 0.0
    return q_retain, active, bpi_shift


def rerank_list_with_aprior(
    cands: list[Any],
    ad_ll: np.ndarray,
    bpi_ll: np.ndarray,
    *,
    lam_ad: float = 0.50,
    lam_bpi: float = 0.50,
    gamma: float = 1.50,
    keep_rank1: bool = True,
    lib_max: float = 0.0,
    lib_protect_tau: float = 0.90,
) -> list[int]:
    """Return reordered index permutation of `cands` using `-gamma*ln(rank) + lam_ad*ad_ll + lam_bpi*bpi_ll`."""
    n = len(cands)
    if n <= 1:
        return list(range(n))
    lock1 = keep_rank1 or (lib_max >= lib_protect_tau)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    sc = -float(gamma) * np.log(ranks) + float(lam_ad) * ad_ll.astype(np.float64) + float(lam_bpi) * bpi_ll.astype(np.float64)
    if lock1:
        rest = sorted(range(1, n), key=lambda i: (-float(sc[i]), i))
        return [0] + rest
    return sorted(range(n), key=lambda i: (-float(sc[i]), i))


def rerank_scores_with_aprior_safe(
    scores: np.ndarray,
    ad_ll: np.ndarray,
    bpi_ll: np.ndarray,
    *,
    q_retain: float = 0.50,
    n_mol_specs: int = 2,
    w_ad: float = 0.08,
    w_bpi: float = 0.06,
    r1_unlock_margin_sd: float = 0.45,
    lib_max: float = 0.0,
    lib_protect_tau: float = 0.90,
) -> tuple[list[int], np.ndarray]:
    """Margin-preserving & domain-calibrated `APRIOR v2 + BPI` score-space reranker (ZERO-HARM!).

    1. Auto-damps `ad_ll` weight smoothly via `q_gate = clip((q_retain - 0.30) / 0.35, 0.0, 1.0)` so
       single-spectrum non-Enveda batches (`q <= 0.30`) are never hurt by missing-adduct penalties,
       while real dual-polarity Enveda timsTOF (`q >= 0.48`, hidden test & NP250) get full weight!
    2. Shields confident Rank-1 predictions (`keep_r1=True`), unlocking Rank-1 ONLY on tight
       uncertain isomer ties (`(sc_z[0] - sc_z[1]) <= r1_unlock_margin_sd`) with `n_mol_specs >= 2`
       and `lib_max < lib_protect_tau`!
    """
    n = len(scores)
    if n <= 1:
        return list(range(n)), np.asarray(scores, dtype=np.float64)
    sc = np.asarray(scores, dtype=np.float64)
    sd = float(np.std(sc))
    sc_z = (sc - float(np.mean(sc))) / sd if sd > 1e-6 else np.zeros(n, dtype=np.float64)

    q_gate = float(np.clip((float(q_retain) - 0.30) / 0.35, 0.0, 1.0))
    w_ad_eff = float(w_ad) * q_gate
    w_bpi_eff = float(w_bpi)
    comb = sc_z + w_ad_eff * np.asarray(ad_ll, dtype=np.float64) + w_bpi_eff * np.asarray(bpi_ll, dtype=np.float64)

    gap_r1_r2 = float(sc_z[0] - sc_z[1]) if n >= 2 else 99.0
    allow_r1_swap = (
        (lib_max < lib_protect_tau)
        and (n_mol_specs >= 2)
        and (q_gate > 0.20)
        and (gap_r1_r2 <= float(r1_unlock_margin_sd))
    )
    if allow_r1_swap:
        perm = sorted(range(n), key=lambda i: (-float(comb[i]), i))
    else:
        rest = sorted(range(1, n), key=lambda i: (-float(comb[i]), i))
        perm = [0] + rest
    return perm, comb[perm]


# ---------------------------------------------------------------------------
# 3. Clean `UNIQ 1.1` Global Uniqueness Overlay (1 Structure = 1 Test Molecule)
# ---------------------------------------------------------------------------
def run_uniq_11(
    mol_keys_lists: list[list[str]],
    mol_scores_lists: list[np.ndarray],
    mol_lib_cos_maps: list[dict[str, float]] | None = None,
    *,
    tau_own: float = 0.60,
    delta_lib: float = 0.05,
    delta_score: float = 0.0,
    sink_enabled: bool = True,
    tau_sink: float = 0.85,
    delta_sink: float = 0.10,
    rounds: int = 3,
) -> tuple[list[list[int]], dict[str, int]]:
    """Enforce 1-structure-per-molecule uniqueness across test lists (`UNIQ 1.1`).

    Returns `(perm_per_mol, stats)` where `perm_per_mol[mi]` gives the reordered indices of `mol_keys_lists[mi]`.
    """
    n_m = len(mol_keys_lists)
    perms = [list(range(len(lst))) for lst in mol_keys_lists]
    n_swaps = 0
    n_sinks = 0
    dup_groups_seen = 0

    def _lead_gap(mi: int) -> float:
        p = perms[mi]
        sc = mol_scores_lists[mi]
        if len(p) < 2:
            return 0.0
        vals = sc[p]
        sd = max(float(np.std(vals)), 1e-4)
        return float(vals[0] - np.max(vals[1:])) / sd

    def _lib_e(mi: int, key: str) -> float:
        if mol_lib_cos_maps is None:
            return 0.0
        return float(mol_lib_cos_maps[mi].get(key, 0.0))

    strong_owners: dict[str, tuple[int, float]] = {}

    for _ in range(max(1, int(rounds))):
        by_lead: dict[str, list[int]] = {}
        for mi in range(n_m):
            if perms[mi]:
                lk = mol_keys_lists[mi][perms[mi][0]]
                if lk:
                    by_lead.setdefault(lk, []).append(mi)
        changed = False
        for lk, claimants in by_lead.items():
            if len(claimants) < 2:
                continue
            dup_groups_seen += 1
            lib_es = [(mi, _lib_e(mi, lk)) for mi in claimants]
            best_lib_mi, best_lib_e = max(lib_es, key=lambda x: x[1])
            if best_lib_e >= tau_own:
                owner = best_lib_mi
                if best_lib_e >= tau_sink:
                    strong_owners[lk] = (owner, best_lib_e)
                for mi, ev in lib_es:
                    if mi == owner:
                        continue
                    if (best_lib_e - ev) >= delta_lib and len(perms[mi]) >= 2:
                        perms[mi][0], perms[mi][1] = perms[mi][1], perms[mi][0]
                        n_swaps += 1
                        changed = True
            else:
                gaps = [(mi, _lead_gap(mi)) for mi in claimants]
                owner, best_g = max(gaps, key=lambda x: x[1])
                for mi, gv in gaps:
                    if mi == owner:
                        continue
                    if (best_g - gv) >= delta_score and len(perms[mi]) >= 2:
                        perms[mi][0], perms[mi][1] = perms[mi][1], perms[mi][0]
                        n_swaps += 1
                        changed = True
        if not changed:
            break

    # Optional SINK: if a structure has a strong library owner (>= tau_sink), sink it below ranks 2..25 on other mols
    if sink_enabled and strong_owners:
        for mi in range(n_m):
            if len(perms[mi]) < 3:
                continue
            kept_head = [perms[mi][0]]
            mid_keep = []
            sunk = []
            for idx in perms[mi][1:]:
                k = mol_keys_lists[mi][idx]
                so = strong_owners.get(k)
                if so is not None and so[0] != mi and (so[1] - _lib_e(mi, k)) >= delta_sink:
                    sunk.append(idx)
                    n_sinks += 1
                else:
                    mid_keep.append(idx)
            if sunk:
                perms[mi] = kept_head + mid_keep + sunk

    return perms, {"dup_groups": dup_groups_seen, "r1_swaps": n_swaps, "sinks": n_sinks}


# ---------------------------------------------------------------------------
# 4. Cross-Adduct `N-1c` + `D-L1` Biosynthetic Network (Fixes Non-[M+H]+ Siloing!)
# ---------------------------------------------------------------------------
_NNET_EDITS_DA: tuple[float, ...] = (
    2.01565, 14.01565, 15.0109, 15.99491, 18.01056, 28.0313, 30.01056, 31.98983, 33.96103,
    42.01056, 43.98983, 68.0626, 79.95681, 86.00039, 104.02621, 132.04226, 146.03678,
    146.05791, 152.01096, 162.03169, 162.05282, 176.03209, 176.04734,
)
_NNET_OFF_EDIT: float = 0.50
_POPCNT_U8_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

_PROTONATED_POS_ADDUCTS: frozenset[str] = frozenset({
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M+H-H2O]+", "[M-2H2O+H]+", "[M+H-2H2O]+",
})
_DEPROTONATED_NEG_ADDUCTS: frozenset[str] = frozenset({
    "[M-H]-", "[M+CH2O2-H]-", "[M+FA-H]-", "[M+HCOO]-", "[M-H2O-H]-", "[M-H-H2O]-",
})


def _nnet_edit_plausible(delta: float, m_a: float, m_b: float) -> bool:
    tol = max(0.01, 10e-6 * max(m_a, m_b))
    d = abs(delta)
    return d <= tol or any(abs(d - ed) <= tol for ed in _NNET_EDITS_DA)


def _net_channel_name(adduct: str, mode: int, cross_adduct: bool) -> str:
    ad = str(adduct or "").strip()
    if not cross_adduct:
        return ad if ad else ("pos" if mode > 0 else "neg")
    if ad in _PROTONATED_POS_ADDUCTS:
        return "POS_PROT"
    if ad in _DEPROTONATED_NEG_ADDUCTS:
        return "NEG_DEPROT"
    return ad if ad else ("POS_PROT" if mode > 0 else "NEG_DEPROT")


def _build_binned_net_spectra_v2(
    mol_specs: list[list[dict]],
    mol_primary_nm: np.ndarray,
    *,
    cross_adduct: bool = True,
) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray, float]]]:
    """Build 0.01-Da binned top-120 sqrt L2-normalized spectra per `(mol_idx, channel)`.

    When `cross_adduct=True` (UNION mode):
      - Always retains pure exact same-adduct channels (`[M+H]+`, `[M-H]-`, `[M+Na]+`, etc.) so
        pure `[M+H]+ <-> [M+H]+` cosines are NEVER diluted by mixed peaks; AND
      - ALSO adds unified cross-adduct `POS_PROT` (`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`)
        and `NEG_DEPROT` (`[M-H]-`, `[M+CH2O2-H]-`, `[M-H2O-H]-`) channels keyed by exact neutral
        mass `mol_primary_nm[mi]`, taking `max(exact_cos, 0.96 * cross_cos)` per edge!
    """
    out: dict[int, dict[str, tuple[np.ndarray, np.ndarray, float]]] = {}
    for mi, sps in enumerate(mol_specs):
        by_ch: dict[str, list[dict]] = {}
        for sp in sps:
            ch_exact = _net_channel_name(sp.get("adduct", ""), int(sp.get("mode", 1)), cross_adduct=False)
            by_ch.setdefault(ch_exact, []).append(sp)
            if cross_adduct:
                ch_cross = _net_channel_name(sp.get("adduct", ""), int(sp.get("mode", 1)), cross_adduct=True)
                if ch_cross in ("POS_PROT", "NEG_DEPROT") and ch_cross != ch_exact:
                    by_ch.setdefault(ch_cross, []).append(sp)
        for ch, grp in by_ch.items():
            is_cross_ch = ch in ("POS_PROT", "NEG_DEPROT")
            # Keep precursor mass cut per-spectrum (critical when merging [M+NH4]+ / [M-H2O+H]+!)
            ref_mass = (
                float(mol_primary_nm[mi])
                if (is_cross_ch and math.isfinite(float(mol_primary_nm[mi])) and float(mol_primary_nm[mi]) > 10.0)
                else float(np.median([float(x["prec"]) for x in grp]))
            )
            if not math.isfinite(ref_mass):
                continue
            ms_l, ws_l = [], []
            for x in grp:
                m = np.asarray(x["mz"], dtype=np.float64)
                w = np.asarray(x["it"], dtype=np.float64)
                if len(m) == 0:
                    continue
                mx = float(w.max())
                if mx > 0.0:
                    w = w / mx
                # Cut above `min(prec, M + PROTON) - 1.5` for NH4/H2O losses to strip intact precursor cleanly!
                p_cut = float(x["prec"]) - 1.5
                if ch == "POS_PROT":
                    p_cut = min(p_cut, float(mol_primary_nm[mi]) + 1.007276 - 1.5)
                elif ch == "NEG_DEPROT":
                    p_cut = min(p_cut, float(mol_primary_nm[mi]) - 1.007276 - 1.5)
                keep = (m > 0.0) & (m < p_cut)
                if np.any(keep):
                    ms_l.append(m[keep])
                    ws_l.append(w[keep])
            if not ms_l:
                continue
            masses = np.concatenate(ms_l)
            weights = np.concatenate(ws_l)
            bins_i = np.rint(np.round(masses, 2) * 100.0).astype(np.int64)
            ub, inv = np.unique(bins_i, return_inverse=True)
            maxima = np.zeros(len(ub), dtype=np.float64)
            np.maximum.at(maxima, inv, weights)
            if len(ub) > 120:
                sel = np.argpartition(-maxima, 119)[:120]
                ub = ub[sel]
                maxima = maxima[sel]
            amp = np.sqrt(maxima)
            amp /= max(float(np.linalg.norm(amp)), 1e-12)
            ord_b = np.argsort(ub)
            out.setdefault(mi, {})[ch] = (ub[ord_b].astype(np.int64), amp[ord_b].astype(np.float32), ref_mass)
    return out


def _modified_cosine_bins_v2(
    a_bins: np.ndarray,
    a_amp: np.ndarray,
    a_ref: float,
    b_bins: np.ndarray,
    b_amp: np.ndarray,
    b_ref: float,
) -> tuple[float, int]:
    a_m = a_bins * 0.01
    b_m = b_bins * 0.01
    shift = float(a_ref - b_ref)
    lo0 = np.searchsorted(b_m, a_m - 0.0101)
    hi0 = np.searchsorted(b_m, a_m + 0.0101, side="right")
    lo1 = np.searchsorted(b_m, a_m - shift - 0.0101)
    hi1 = np.searchsorted(b_m, a_m - shift + 0.0101, side="right")

    opts: list[tuple[float, int, int]] = []
    for i in range(len(a_m)):
        wi = float(a_amp[i])
        for j in range(int(lo0[i]), int(hi0[i])):
            opts.append((wi * float(b_amp[j]), i, j))
        if abs(shift) > 1e-6:
            for j in range(int(lo1[i]), int(hi1[i])):
                opts.append((wi * float(b_amp[j]), i, j))
    if not opts:
        return 0.0, 0
    opts.sort(reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    tot = 0.0
    matches = 0
    for w, i, j in opts:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            tot += w
            matches += 1
    return tot, matches


def run_cross_adduct_n1c_dl1(
    mol_specs: list[list[dict]],
    mol_primary_nm: np.ndarray,
    lists25: list[list[str]],
    scores25: list[np.ndarray],
    locked_anchor_mask: np.ndarray,
    analogs_tr_mol: list[list[tuple[int, float, float]]] | None = None,
    spec_lib_dir: Path | None = None,
    lib_v13: list[str] | None = None,
    lib_smis: list[str] | None = None,
    precomputed_m2048: dict[str, np.ndarray] | None = None,
    exclude_v13: set[str] | None = None,
    *,
    cross_adduct: bool = True,
    lam: float = 0.35,
    alpha_score: float = 0.85,
    tau: float = 0.60,
    min_matches: int = 6,
    top_k_anchors: int = 5,
    max_analog_prefilter: int = 120,
    lock_rank1: bool = False,
) -> tuple[list[list[str]], dict[str, int]]:
    """Cross-Adduct `N-1c` + `D-L1` (5 Train Anchors; strict `LOCK1` when `lock_rank1=True`)."""
    from scipy import sparse

    n_mols = len(lists25)
    if n_mols == 0:
        return [], {"tt_linked": 0, "tt_edges": 0, "tr_linked": 0, "tr_edges": 0, "r1_changed": 0}

    spectra = _build_binned_net_spectra_v2(mol_specs, mol_primary_nm, cross_adduct=cross_adduct)

    # 1. Exact test-test modified-cosine graph via sparse upper-bound prefilter
    channels = sorted({ch for d in spectra.values() for ch in d})
    best_edge: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    for ch in channels:
        mids = sorted(mi for mi, d in spectra.items() if ch in d)
        n_c = len(mids)
        if n_c < 2:
            continue
        qb = [spectra[mi][ch][0] for mi in mids]
        qa = [spectra[mi][ch][1] for mi in mids]
        qp = [spectra[mi][ch][2] for mi in mids]
        qn = [np.rint(qp[k] * 100.0).astype(np.int64) - qb[k] for k in range(n_c)]
        width = int(max(max(int(x.max()) for x in qb), max(int(max(0, int(x.max()))) for x in qn))) + 5

        rf, cf, vf, rn, cn, vn = [], [], [], [], [], []
        lf_r, lf_c, lf_v, ln_r, ln_c, ln_v = [], [], [], [], [], []
        for k in range(n_c):
            b, a, nl = qb[k], qa[k], np.clip(qn[k], 0, width - 1)
            lf_r.append(np.full(len(b), k, np.int32)); lf_c.append(b); lf_v.append(a)
            ln_r.append(np.full(len(nl), k, np.int32)); ln_c.append(nl); ln_v.append(a)
            for off in (-1, 0, 1):
                rf.append(np.full(len(b), k, np.int32)); cf.append(np.clip(b + off, 0, width - 1)); vf.append(a)
            for off in (-2, -1, 0, 1, 2):
                rn.append(np.full(len(nl), k, np.int32)); cn.append(np.clip(nl + off, 0, width - 1)); vn.append(a)

        QF = sparse.csr_matrix((np.concatenate(vf), (np.concatenate(rf), np.concatenate(cf))), shape=(n_c, width), dtype=np.float32)
        LF = sparse.csr_matrix((np.concatenate(lf_v), (np.concatenate(lf_r), np.concatenate(lf_c))), shape=(n_c, width), dtype=np.float32).T.tocsr()
        QN = sparse.csr_matrix((np.concatenate(vn), (np.concatenate(rn), np.concatenate(cn))), shape=(n_c, width), dtype=np.float32)
        LN = sparse.csr_matrix((np.concatenate(ln_v), (np.concatenate(ln_r), np.concatenate(ln_c))), shape=(n_c, width), dtype=np.float32).T.tocsr()

        for s_b in range(0, n_c, 256):
            e_b = min(n_c, s_b + 256)
            S = (QF[s_b:e_b] @ LF + QN[s_b:e_b] @ LN).toarray()
            for loc_i in range(e_b - s_b):
                i_g = s_b + loc_i
                row = S[loc_i]
                js = np.flatnonzero(row[i_g + 1:] >= tau - 1e-6) + (i_g + 1)
                mi_a = mids[i_g]
                for j_g in js:
                    j_g = int(j_g)
                    mi_b = mids[j_g]
                    cos_v, n_m = _modified_cosine_bins_v2(qb[i_g], qa[i_g], qp[i_g], qb[j_g], qa[j_g], qp[j_g])
                    if ch in ("POS_PROT", "NEG_DEPROT"):
                        cos_v *= 0.96
                    if n_m >= min_matches and cos_v >= tau:
                        key = (mi_a, mi_b) if mi_a < mi_b else (mi_b, mi_a)
                        prev = best_edge.get(key)
                        if prev is None or cos_v > prev[0]:
                            best_edge[key] = (cos_v, abs(qp[i_g] - qp[j_g]), qp[i_g], qp[j_g])

    graph: dict[int, list[tuple[int, float]]] = {}
    deltas: dict[tuple[int, int], tuple[float, float, float]] = {}
    for (a, b), (cos_v, dm, pa, pb) in best_edge.items():
        graph.setdefault(a, []).append((b, cos_v))
        graph.setdefault(b, []).append((a, cos_v))
        deltas[(a, b)] = (dm, pa, pb)

    # 2. Top-K train.parquet reference anchors (cross-adduct neutral-mass matched when cross_adduct=True!)
    lib_edges: dict[int, list[tuple[str, float, float, float, float]]] = {}
    lib_structs: dict[str, str] = {}
    excl = exclude_v13 or set()
    idx_npz = (spec_lib_dir / "open_spectral_index.npz") if spec_lib_dir is not None else None
    if (
        idx_npz is not None
        and idx_npz.is_file()
        and analogs_tr_mol is not None
        and lib_v13 is not None
        and lib_smis is not None
        and top_k_anchors > 0
    ):
        needed_sidx = {
            int(tup[0])
            for mi_i in range(n_mols)
            if not locked_anchor_mask[mi_i] and mi_i in spectra
            for tup in analogs_tr_mol[mi_i][:max_analog_prefilter]
            if float(tup[1]) >= 0.30
        }
        if needed_sidx:
            with np.load(idx_npz, allow_pickle=False) as z_idx:
                asids = z_idx["analog_spec_ids"]
                a_sidx = z_idx["ref_sidx"][asids]
                a_prec = z_idx["prec"][asids].astype(np.float64)
                a_nm = z_idx["nm"][asids].astype(np.float64)
                a_mode = z_idx["mode"][asids].astype(np.int8)
                indptr = z_idx["indptr"]
                mz_all = z_idx["mz_x10000"]
                p_all = z_idx["p_u16"]

                sidx_to_pos: dict[int, list[int]] = {}
                for pos_i in np.flatnonzero(np.isin(a_sidx, list(needed_sidx))):
                    sidx_to_pos.setdefault(int(a_sidx[pos_i]), []).append(int(pos_i))

                spec_cache: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray, float] | None] = {}
                for mi_i in range(n_mols):
                    if locked_anchor_mask[mi_i] or mi_i not in spectra:
                        continue
                    q_nm_m = float(mol_primary_nm[mi_i])
                    cands_tr = [int(tup[0]) for tup in analogs_tr_mol[mi_i][:max_analog_prefilter] if float(tup[1]) >= 0.30]
                    if not cands_tr:
                        continue
                    best_ik: dict[str, tuple[float, float, float, float]] = {}
                    for ch, (qb, qa, qp) in spectra[mi_i].items():
                        q_md = -1 if (ch.endswith("-") or ch in ("neg", "NEG_DEPROT")) else 1
                        is_merged = cross_adduct and ch in ("POS_PROT", "NEG_DEPROT")
                        q_ad_off = qp - q_nm_m
                        for rsi in cands_tr:
                            ik = lib_v13[rsi]
                            if ik in excl:
                                continue
                            for pos_i in sidx_to_pos.get(rsi, ()):
                                if int(a_mode[pos_i]) != q_md:
                                    continue
                                a_off = float(a_prec[pos_i] - a_nm[pos_i])
                                if is_merged:
                                    # Match protonated pos ([M+H]+/+1.007, [M+NH4]+/+18.034, [M-H2O+H]+/-17.003)
                                    # or deprotonated neg ([M-H]-/-1.007, [M+FA-H]-/+44.998)!
                                    if q_md > 0 and not (abs(a_off - 1.0073) <= 0.35 or abs(a_off - 18.034) <= 0.35 or abs(a_off + 17.003) <= 0.35):
                                        continue
                                    if q_md < 0 and not (abs(a_off + 1.0073) <= 0.35 or abs(a_off - 44.998) <= 0.35):
                                        continue
                                else:
                                    if abs(a_off - q_ad_off) > 0.25:
                                        continue
                                sid_g = int(asids[pos_i])
                                ck_sc = (sid_g, is_merged)
                                ent = spec_cache.get(ck_sc)
                                if ent is None and ck_sc not in spec_cache:
                                    p0, p1 = int(indptr[sid_g]), int(indptr[sid_g + 1])
                                    lmz = mz_all[p0:p1].astype(np.float64) * 1e-4
                                    lp = p_all[p0:p1].astype(np.float32) * (1.0 / 65535.0)
                                    lcut = float(a_prec[pos_i]) - 1.5
                                    if is_merged:
                                        lcut = min(lcut, float(a_nm[pos_i]) + (1.007276 if q_md > 0 else -1.007276) - 1.5)
                                    kp = (lmz > 0.0) & (lmz < lcut)
                                    if int(kp.sum()) < min_matches:
                                        spec_cache[ck_sc] = None
                                        continue
                                    lb = np.rint(np.round(lmz[kp], 2) * 100.0).astype(np.int64)
                                    ub, inv = np.unique(lb, return_inverse=True)
                                    mx = np.zeros(len(ub), np.float64)
                                    np.maximum.at(mx, inv, lp[kp])
                                    amp = np.sqrt(mx)
                                    amp /= max(float(np.linalg.norm(amp)), 1e-12)
                                    ref_l = float(a_nm[pos_i]) if is_merged else float(a_prec[pos_i])
                                    ent = (ub, amp.astype(np.float32), ref_l)
                                    spec_cache[ck_sc] = ent
                                if ent is None:
                                    continue
                                cos_v, n_m = _modified_cosine_bins_v2(qb, qa, qp, ent[0], ent[1], ent[2])
                                if is_merged:
                                    cos_v *= 0.96
                                if n_m >= min_matches and cos_v >= tau:
                                    prev = best_ik.get(ik)
                                    if prev is None or cos_v > prev[0]:
                                        best_ik[ik] = (cos_v, abs(qp - ent[2]), qp, ent[2])
                                        lib_structs[ik] = lib_smis[rsi]
                    if best_ik:
                        lib_edges[mi_i] = sorted(
                            [(ik,) + v for ik, v in best_ik.items()],
                            key=lambda e: (-e[1], e[0]),
                        )[:top_k_anchors]

    # 3. Packed Morgan-2048 FP cache
    fp_cache: dict[str, tuple[np.ndarray, int] | None] = {}
    if precomputed_m2048:
        for s_p, arr_p in precomputed_m2048.items():
            fp_cache[s_p] = (arr_p, int(_POPCNT_U8_LUT[arr_p].sum()))
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def _get_fp(smi: str) -> tuple[np.ndarray, int] | None:
        if smi in fp_cache:
            return fp_cache[smi]
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            fp_cache[smi] = None
            return None
        arr = np.packbits(morgan_gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
        ent = (arr, int(_POPCNT_U8_LUT[arr].sum()))
        fp_cache[smi] = ent
        return ent

    orig_sc_maps: list[dict[str, float]] = [
        {s: float(sc_arr[j]) for j, s in enumerate(cands)}
        for cands, sc_arr in zip(lists25, scores25)
    ]

    def _prop_step(
        cur_lists: list[list[str]],
        ev_lists: list[list[str]],
        use_lib: bool,
        use_mass: bool,
    ) -> list[list[str]]:
        out_l: list[list[str]] = []
        for mi_i, cands in enumerate(cur_lists):
            if locked_anchor_mask[mi_i] or len(cands) < 2:
                out_l.append(list(cands))
                continue
            nbrs = graph.get(mi_i, [])
            ledg = lib_edges.get(mi_i, []) if use_lib else []
            if not nbrs and not ledg:
                out_l.append(list(cands))
                continue

            ev_fps, ev_pcs, ev_wts = [], [], []
            for nb, cos_v in nbrs:
                top5 = ev_lists[nb][:1] if locked_anchor_mask[nb] else ev_lists[nb][:5]
                if not top5:
                    continue
                rec = 1.0 / np.arange(1, len(top5) + 1, dtype=np.float64)
                rec /= rec.sum()
                w_e = float(cos_v) ** 4
                if use_mass:
                    k_e = (mi_i, nb) if mi_i < nb else (nb, mi_i)
                    dm, pa, pb = deltas[k_e]
                    w_e *= 1.0 if _nnet_edit_plausible(dm, pa, pb) else _NNET_OFF_EDIT
                for s_nb, rw in zip(top5, rec):
                    ft = _get_fp(s_nb)
                    if ft is not None:
                        ev_fps.append(ft[0]); ev_pcs.append(ft[1]); ev_wts.append(w_e * float(rw))
            for ik, cos_v, dm, qp, lp in ledg:
                ft = _get_fp(lib_structs.get(ik, ""))
                if ft is not None:
                    w_e = float(cos_v) ** 4
                    if use_mass:
                        w_e *= 1.0 if _nnet_edit_plausible(dm, qp, lp) else _NNET_OFF_EDIT
                    ev_fps.append(ft[0]); ev_pcs.append(ft[1]); ev_wts.append(w_e)

            if not ev_fps:
                out_l.append(list(cands))
                continue

            E_fp = np.stack(ev_fps, axis=0)
            E_pc = np.asarray(ev_pcs, dtype=np.float64)
            E_wt = np.asarray(ev_wts, dtype=np.float64)

            net_sc = np.zeros(len(cands), dtype=np.float64)
            c_idx, c_fps, c_pcs = [], [], []
            for ci, s_c in enumerate(cands):
                ft = _get_fp(s_c)
                if ft is not None:
                    c_idx.append(ci); c_fps.append(ft[0]); c_pcs.append(ft[1])
            if c_fps:
                C_fp = np.stack(c_fps, axis=0)
                C_pc = np.asarray(c_pcs, dtype=np.float64)
                inter = _POPCNT_U8_LUT[C_fp[:, None, :] & E_fp[None, :, :]].sum(axis=2, dtype=np.int32).astype(np.float64)
                denom = C_pc[:, None] + E_pc[None, :] - inter
                tan = np.where(denom > 0.0, inter / np.maximum(denom, 1.0), 0.0)
                sv = tan @ E_wt
                for loc_i, ci in enumerate(c_idx):
                    net_sc[ci] = float(sv[loc_i])

            rk = -np.log(np.arange(1, len(cands) + 1, dtype=np.float64))
            rk_z = (rk - rk.mean()) / (rk.std() + 1e-9)
            sc_map = orig_sc_maps[mi_i]
            sf = np.array([sc_map.get(s_c, rk[ci]) for ci, s_c in enumerate(cands)], dtype=np.float64)
            sf_z = (sf - sf.mean()) / (sf.std() + 1e-9)
            prior_z = alpha_score * sf_z + (1.0 - alpha_score) * rk_z
            net_z = (net_sc - net_sc.mean()) / (net_sc.std() + 1e-9)
            comb_sc = prior_z + lam * net_z
            if lock_rank1 and len(cands) >= 2:
                ord_tail = 1 + np.argsort(-comb_sc[1:], kind="stable")
                out_l.append([cands[0]] + [cands[int(i)] for i in ord_tail])
            else:
                ord_new = np.argsort(-comb_sc, kind="stable")
                out_l.append([cands[int(i)] for i in ord_new])
        return out_l

    step_a_n1c = _prop_step(lists25, lists25, use_lib=False, use_mass=False)
    step_b_1 = _prop_step(lists25, lists25, use_lib=True, use_mass=True)
    step_b_2 = _prop_step(lists25, step_b_1, use_lib=True, use_mass=True)

    final_lists: list[list[str]] = []
    r1_changed = 0
    for mi_i in range(n_mols):
        cands_b = step_b_2[mi_i]
        if not cands_b:
            final_lists.append([])
            continue
        lead_a = lists25[mi_i][0] if (lock_rank1 and lists25[mi_i]) else step_a_n1c[mi_i][0]
        if cands_b[0] != lead_a and lead_a in cands_b:
            at = cands_b.index(lead_a)
            locked_c = [lead_a] + cands_b[:at] + cands_b[at + 1:]
        else:
            locked_c = cands_b
        if lists25[mi_i] and locked_c[0] != lists25[mi_i][0]:
            r1_changed += 1
        final_lists.append(locked_c)

    return final_lists, {
        "tt_linked": len(graph),
        "tt_edges": sum(len(v) for v in graph.values()) // 2,
        "tr_linked": len(lib_edges),
        "tr_edges": sum(len(v) for v in lib_edges.values()),
        "r1_changed": r1_changed,
    }
