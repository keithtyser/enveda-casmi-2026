"""Clean-Room Exhaustive 105.88M PubChem Fingerprint GPU Scorer + Pool Documentation Prior Loader.

Leverages `dmitriigluzdov/casmi26-pubchem-popularity-prior` (`CandidateView` + `FingerprintIndex` over
`fingerprints-000.bin .. fingerprints-011.bin`, 105,875,489 base + 36,303 delta + 11,177 growth structures,
all precomputed in exact `fp_bits.npy` 10,226-bit space with RDKit 2026.03.3!) to score EVERY SINGLE
PubChem isomer in `±10 ppm` directly on GPU with our 10-model `own_fp5 + fs_fp5` FPNet logits — ZERO RDKit
CPU bottleneck and ZERO blind popularity-only pre-truncation!
"""

from __future__ import annotations

import importlib.util
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

_PC_RDKIT_LOCK = threading.Lock()

import numpy as np
import pandas as pd
import torch

from .chem import canonicalize_smiles_to_ik14, has_synthetic_isotope_label

_PC_ELEM_IDX = {e: i for i, e in enumerate(("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"))}
_PC_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_PC_CHARGE_TAIL_RE = re.compile(r"[+-]\d*$")

# Exact IUPAC monoisotopic atomic masses for `F4` formula physics (`ppm + Nitrogen-rule/RDBE + CHNOPS`)
_PC_ATOMIC_MASS: dict[str, float] = {
    "C": 12.0, "H": 1.00782503223, "N": 14.00307400443, "O": 15.99491461957,
    "P": 30.97376199842, "S": 31.9720711744, "F": 18.99840316273, "Cl": 34.968852682,
    "Br": 78.9183376, "I": 126.9044719, "B": 11.00930536, "Si": 27.97692653465,
    "Se": 79.9165218, "As": 74.92159457, "Na": 22.9897692820, "K": 38.9637064864,
    "Fe": 55.93493633, "Mg": 23.985041697, "Ca": 39.962590863, "Zn": 63.92914201,
    "Cu": 62.92959772, "Al": 26.98153853, "Sn": 119.90220163, "Ge": 73.921177761,
    "Co": 58.93319429, "Mn": 54.93804391, "Ni": 57.93534241, "Cr": 51.94050623,
    "Mo": 97.90540482, "Hg": 201.97064340, "Pb": 207.9766525, "Li": 7.0160034366,
    "Ti": 47.94794198, "V": 50.94395704, "Ag": 106.9050916, "Au": 196.96656879,
    "Pt": 194.9647917, "Pd": 105.9034804, "Ru": 101.9043441, "Rh": 102.9054980,
    "Bi": 208.9803991, "Sb": 120.9038120, "Te": 129.906222748, "Ga": 68.9255735,
    "In": 114.903878776, "Cd": 113.90336509, "Ba": 137.90524700, "Sr": 87.9056125,
    "Cs": 132.9054519610, "Rb": 84.9117897379, "Zr": 89.9046977, "W": 183.95093092,
    "Re": 186.9557501, "Ir": 192.9629216, "Os": 191.9614770, "Ta": 180.9479958,
    "Nb": 92.9063730, "Y": 88.9058403, "La": 138.9063563, "Ce": 139.9054431,
    "Gd": 157.9241123, "Eu": 152.9212380, "Tb": 158.9253547, "Dy": 163.9291819,
    "Yb": 173.9388664, "Lu": 174.9407752, "U": 238.0507884, "Th": 232.0380558,
    "D": 2.01410177812, "T": 3.0160492779,
}
_PC_FORM_PHYS_CACHE: dict[str, tuple[np.ndarray, float, bool, bool, float]] = {}


def _pc_formula_elem10_log(form: str) -> np.ndarray:
    v = np.zeros(10, dtype=np.float32)
    for el, cnt in _PC_ELEM_RE.findall(form):
        idx = _PC_ELEM_IDX.get(el)
        if idx is not None:
            v[idx] += float(int(cnt) if cnt else 1)
    return np.log1p(v)


def parse_formula_physics(form: str) -> tuple[np.ndarray, float, bool, bool, float]:
    """Parse chemical formula -> `(elem10_log[10], exact_mass, nrule_rdbe_ok, chnops_hal_only, rdbe)`."""
    hit = _PC_FORM_PHYS_CACHE.get(form)
    if hit is not None:
        return hit
    e10 = np.zeros(10, dtype=np.float32)
    if not isinstance(form, str) or not form:
        res = (e10, float("nan"), False, False, -99.0)
        _PC_FORM_PHYS_CACHE[form] = res
        return res
    has_net_charge = bool(_PC_CHARGE_TAIL_RE.search(form))
    s = _PC_CHARGE_TAIL_RE.sub("", form.strip())
    if not s or "." in s or " " in s:
        res = (e10, float("nan"), False, False, -99.0)
        _PC_FORM_PHYS_CACHE[form] = res
        return res

    mass = 0.0
    only10 = True
    mass_ok = True
    pos = 0
    for m in _PC_ELEM_RE.finditer(s):
        if m.start() != pos:
            mass_ok = False
            break
        pos = m.end()
        el = m.group(1)
        cnt = int(m.group(2)) if m.group(2) else 1
        idx = _PC_ELEM_IDX.get(el)
        if idx is not None:
            e10[idx] += float(cnt)
        else:
            only10 = False
        am = _PC_ATOMIC_MASS.get(el)
        if am is None:
            mass_ok = False
        else:
            mass += am * cnt
    if pos != len(s) or not mass_ok:
        mass = float("nan")

    # Nitrogen rule + Senior RDBE for neutral closed-shell covalent organic molecules:
    # 2*RDBE = 2*C - (H + F + Cl + Br + I) + (N + P) + 2 (must be even & >= 0 for CHNOPS+hal neutrals!)
    c, h, n, o, p, s_cnt, f, cl, br, i_cnt = [int(x) for x in e10]
    rdbe2 = 2 * c - (h + f + cl + br + i_cnt) + (n + p) + 2
    rdbe = 0.5 * rdbe2
    if has_net_charge:
        nrule_ok = False
    elif only10:
        nrule_ok = (rdbe2 % 2 == 0) and (rdbe2 >= 0) and (c >= 1)
    else:
        nrule_ok = (c >= 1) and (rdbe2 >= -4)

    res = (np.log1p(e10).astype(np.float32), float(mass), bool(nrule_ok), bool(only10), float(rdbe))
    _PC_FORM_PHYS_CACHE[form] = res
    return res


def compute_formula_f4_score(
    form: str,
    el_pred: np.ndarray,
    target_mass: float,
    *,
    w_ppm: float = 0.04,
    ppm_deadzone: float = 3.0,
    nrule_pen: float = 3.0,
    exotic_pen: float = 1.5,
) -> float:
    """Exact `F4` physics formula score: `-L1(el_pred, e10_log) - 0.04*max(0, ppm-3) - 3*(!nrule) - 1.5*(!only10)`."""
    if not isinstance(form, str) or not form:
        return float("nan")
    e10_log, fmass, n_ok, o10, _ = parse_formula_physics(form)
    sc = -float(np.abs(np.asarray(el_pred, dtype=np.float64) - e10_log.astype(np.float64)).sum())
    if w_ppm > 0.0 and math.isfinite(fmass) and target_mass > 0.0:
        ppm_e = abs(fmass - float(target_mass)) * (1e6 / max(float(target_mass), 1.0))
        if ppm_deadzone > 0.0:
            sc -= w_ppm * max(0.0, ppm_e - ppm_deadzone)
        else:
            sc -= w_ppm * ppm_e
    if nrule_pen > 0.0 and not n_ok:
        sc -= nrule_pen
    if exotic_pen > 0.0 and not o10:
        sc -= exotic_pen
    return sc


def standardize_window_f4_scores(
    forms: Sequence[str],
    valid_mask: np.ndarray | None,
    el_pred: np.ndarray,
    target_mass: float,
    *,
    w_ppm: float = 0.04,
    ppm_deadzone: float = 3.0,
    nrule_pen: float = 3.0,
    exotic_pen: float = 1.5,
) -> tuple[np.ndarray, float, float]:
    """Compute full-window standardized `z_f4` across ALL valid rows (NO hard pre-deletion -> preserves std!).

    Returns `(z_f4[N] float64, mu_f4, sd_f4)`. Unique formulas are scored once per window (~0.12 ms/mol).
    """
    n = len(forms)
    if n == 0:
        return np.zeros(0, dtype=np.float64), 0.0, 1.0
    ep = np.asarray(el_pred, dtype=np.float64)
    if ep.shape != (10,) or not np.isfinite(ep).all():
        return np.zeros(n, dtype=np.float64), 0.0, 1.0

    f_cache: dict[str, float] = {}
    raw = np.full(n, np.nan, dtype=np.float64)
    for i, fs in enumerate(forms):
        if valid_mask is not None and not bool(valid_mask[i]):
            continue
        if not fs:
            continue
        v = f_cache.get(fs)
        if v is None:
            v = compute_formula_f4_score(
                fs, ep, target_mass, w_ppm=w_ppm, ppm_deadzone=ppm_deadzone, nrule_pen=nrule_pen, exotic_pen=exotic_pen
            )
            f_cache[fs] = v
        raw[i] = v

    m_fin = np.isfinite(raw)
    if int(m_fin.sum()) < 2:
        return np.zeros(n, dtype=np.float64), 0.0, 1.0
    mu = float(np.mean(raw[m_fin]))
    sd = float(np.std(raw[m_fin]))
    if sd <= 1e-8:
        return np.zeros(n, dtype=np.float64), mu, 1.0
    z = np.zeros(n, dtype=np.float64)
    z[m_fin] = (raw[m_fin] - mu) / (sd + 1e-9)
    return z, mu, sd + 1e-9


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_pop_clean(
    lsid: np.ndarray | float,
    lpmid: np.ndarray | float,
    lpatent: np.ndarray | float = 0.0,
    lsynonyms: np.ndarray | float = 0.0,
    pc_np: np.ndarray | float = 0.0,
    lotus_refs: np.ndarray | float = 0.0,
    src_spec: np.ndarray | float = 0.0,
    w_src_spec: float = 0.0,
) -> np.ndarray:
    """Clean rich PubChem popularity score using `lsid`, `lpmid`, `lpatent`, `lsynonyms`, `pc_np`, `lotus_refs`.

    By default (`w_src_spec=0.0`), strictly excludes `src_spectral_library` (`src_mask & 1`) for bit-exact
    Stage-5 Tier-1 dark safety. When explicitly enabled (`w_src_spec=0.50`, host-approved `[760328]` Nov 21),
    adds `+w_src_spec * (src_spec > 0)` ONLY to the caller-selected gate score.
    """
    base = (
        np.asarray(lsid, dtype=np.float32)
        + np.asarray(lpmid, dtype=np.float32)
        + 0.35 * np.asarray(lpatent, dtype=np.float32)
        + 0.50 * np.asarray(lsynonyms, dtype=np.float32)
        + 1.00 * (np.asarray(pc_np, dtype=np.float32) > 0.0).astype(np.float32)
        + 0.50 * np.log1p(np.maximum(np.asarray(lotus_refs, dtype=np.float32), 0.0))
    )
    if float(w_src_spec) != 0.0:
        base = base + np.float32(w_src_spec) * (np.asarray(src_spec, dtype=np.float32) > 0.0).astype(np.float32)
    return base.astype(np.float32)


def compute_full_window_stats(
    fz_raw_valid: np.ndarray,
    fz_nrm_valid: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute exact full-window `(mu, sd)` across ALL valid finite isomers BEFORE any Top-4,800 truncation!

    Eliminates the 1.67x-1.78x right-tail truncation inflation of `pc_S_diff` and `pc_rel_z` on large windows.
    """
    fz_arr = np.asarray(fz_raw_valid, dtype=np.float64)
    fn_arr = np.asarray(fz_nrm_valid, dtype=np.float64)
    m_fz = np.isfinite(fz_arr)
    m_fn = np.isfinite(fn_arr)
    fz_full = fz_arr[m_fz]
    fn_full = fn_arr[m_fn]
    if len(fz_full) == 0:
        return 0.0, 1.0, 0.0, 1.0
    mu_fz = float(np.mean(fz_full))
    sd_fz = float(np.std(fz_full)) + 1e-9
    if len(fn_full) == 0:
        return mu_fz, sd_fz, 0.0, 1.0
    mu_fn = float(np.mean(fn_full))
    sd_fn = float(np.std(fn_full)) + 1e-9
    return mu_fz, sd_fz, mu_fn, sd_fn


def load_pool_documentation_priors(pop_dir: Path | None) -> dict[str, tuple[float, int, int]]:
    """Load exact PubChem documentation prior (`pop`, `src_spec`, `np_flag`) keyed by `ik14` from `pool_popularity.csv`.

    Returns `{ik14: (doc_pop, src_spec_flag, np_flag)}` where:
      - `doc_pop = log1p(substances) + log1p(pubmed)` (exact `POOL_POP` definition from `frozen_0465`!)
      - `src_spec_flag = 1` if deposited by a spectral library (`src_mask & 1`), else `0`
      - `np_flag = 1` if in COCONUT/LOTUS/NPAtlas, else `0`
    """
    out: dict[str, tuple[float, int, int]] = {}
    if pop_dir is None:
        return out
    csv_p = pop_dir / "pool_popularity.csv"
    if not csv_p.is_file():
        return out
    t0 = time.time()
    use_cols = [
        "inchikey14", "pop", "log1p_substances", "log1p_pubmed",
        "np_coconut", "np_lotus", "np_npatlas", "src_spectral_library", "src_mask",
    ]
    hdr = pd.read_csv(csv_p, nrows=0).columns.tolist()
    cols = [c for c in use_cols if c in hdr]
    df = pd.read_csv(csv_p, usecols=cols)
    kcol = "inchikey14" if "inchikey14" in df.columns else df.columns[0]
    if "pop" in df.columns:
        pop_v = df["pop"].fillna(0.0).to_numpy(np.float32)
    else:
        pop_v = (
            df["log1p_substances"].fillna(0.0).to_numpy(np.float32)
            + df["log1p_pubmed"].fillna(0.0).to_numpy(np.float32)
        )
    if "src_spectral_library" in df.columns:
        spec_v = df["src_spectral_library"].fillna(0).to_numpy(np.int8)
    elif "src_mask" in df.columns:
        spec_v = ((df["src_mask"].fillna(0).to_numpy(np.int32) & 1) != 0).astype(np.int8)
    else:
        spec_v = np.zeros(len(df), np.int8)
    np_v = np.zeros(len(df), np.int8)
    for nc in ("np_coconut", "np_lotus", "np_npatlas"):
        if nc in df.columns:
            np_v |= (df[nc].fillna(0).to_numpy(np.int8) != 0).astype(np.int8)

    for k, pv, sv, nv in zip(df[kcol].astype(str), pop_v, spec_v, np_v):
        k14 = k[:14]
        prev = out.get(k14)
        if prev is None or float(pv) > prev[0]:
            out[k14] = (float(pv), int(sv), int(nv))
    print(f"[DocPrior] Loaded {len(out):,} PubChem pool documentation priors in {time.time()-t0:.1f}s", flush=True)
    return out


def load_pool_clean_and_gate_priors(
    pop_dir: Path | None,
    include_npy_extras: bool = False,
    include_gate_npy_extras: bool = True,
    include_src_spec_in_gate: bool = False,
    w_src_spec_gate: float = 0.50,
) -> dict[str, tuple[float, float, float, int, int]]:
    """Load `pop_pure`, Stage-5 parity `pop_clean_s5`, and symmetric Stage-10A `pop_clean_gate` keyed by `ik14`.

    Returns `{ik14: (pop_pure, pop_clean_s5, pop_clean_gate, src_spec_flag, np_flag)}` where:
      - `pop_pure = lsid + lpmid` (ZERO `src_spectral_library`, ZERO `pc_lsynonyms` -> Stage 5 v3.2 has 0.000000 shift!)
      - `pop_clean_s5`: strictly local-to-Kaggle parity (`lsynonyms=0.0`, ZERO `src_spectral_library`) for Stage 5 dark safety!
      - `pop_clean_gate`: symmetric Stage 4D/10A popularity prior including 100%-legal `pc_lsynonyms.npy` (+0.5*lsyn) and
        `pc_lotus_refs.npy` (+0.5*log1p(lotus_refs)) when `include_gate_npy_extras=True`, plus opt-in host-approved
        `+w_src_spec_gate * src_spectral_library` (`[760328]`, Nov 21) ONLY when `include_src_spec_in_gate=True`,
        matching `PubChemFPEngine.search_molecule` 1:1 across Tier-1 & Tier-2!
    """
    out: dict[str, tuple[float, float, float, int, int]] = {}
    if pop_dir is None:
        return out
    csv_p = pop_dir / "pool_popularity.csv"
    if not csv_p.is_file():
        return out
    t0 = time.time()
    use_cols = [
        "pool_row", "inchikey14", "pop", "log1p_substances", "log1p_pubmed", "log1p_patents",
        "np_coconut", "np_lotus", "np_npatlas", "src_spectral_library", "src_mask",
    ]
    hdr = pd.read_csv(csv_p, nrows=0).columns.tolist()
    cols = [c for c in use_cols if c in hdr]
    df = pd.read_csv(csv_p, usecols=cols)
    kcol = "inchikey14" if "inchikey14" in df.columns else df.columns[0]
    lsid_v = df["log1p_substances"].fillna(0.0).to_numpy(np.float32) if "log1p_substances" in df.columns else np.zeros(len(df), np.float32)
    lpmid_v = df["log1p_pubmed"].fillna(0.0).to_numpy(np.float32) if "log1p_pubmed" in df.columns else np.zeros(len(df), np.float32)
    lpat_v = df["log1p_patents"].fillna(0.0).to_numpy(np.float32) if "log1p_patents" in df.columns else np.zeros(len(df), np.float32)
    pop_pure_v = df["pop"].fillna(0.0).to_numpy(np.float32) if "pop" in df.columns else (lsid_v + lpmid_v)
    if "src_spectral_library" in df.columns:
        spec_v = df["src_spectral_library"].fillna(0).to_numpy(np.int8)
    elif "src_mask" in df.columns:
        spec_v = ((df["src_mask"].fillna(0).to_numpy(np.int32) & 1) != 0).astype(np.int8)
    else:
        spec_v = np.zeros(len(df), np.int8)
    np_v = np.zeros(len(df), np.int8)
    for nc in ("np_coconut", "np_lotus", "np_npatlas"):
        if nc in df.columns:
            np_v |= (df[nc].fillna(0).to_numpy(np.int8) != 0).astype(np.int8)

    lsyn_v = np.zeros(len(df), np.float32)
    lref_v = np.zeros(len(df), np.float32)
    pool_has_extras = False
    if (include_npy_extras or include_gate_npy_extras) and "pool_row" in df.columns:
        prows = df["pool_row"].fillna(-1).to_numpy(np.int64)
        p_syn = pop_dir / "pool_lsynonyms.npy"
        if p_syn.is_file():
            arr_syn = np.load(p_syn, mmap_mode="r")
            ok = (prows >= 0) & (prows < len(arr_syn))
            lsyn_v[ok] = np.asarray(arr_syn[prows[ok]], dtype=np.float32)
            pool_has_extras = True
        p_lref = pop_dir / "pool_lotus_refs.npy"
        if p_lref.is_file():
            arr_lr = np.load(p_lref, mmap_mode="r")
            ok = (prows >= 0) & (prows < len(arr_lr))
            lref_v[ok] = np.asarray(arr_lr[prows[ok]], dtype=np.float32)
            pool_has_extras = True

    w_ss_g = float(w_src_spec_gate) if include_src_spec_in_gate else 0.0
    pop_clean_s5_v = compute_pop_clean(
        lsid=lsid_v, lpmid=lpmid_v, lpatent=lpat_v,
        lsynonyms=(lsyn_v if include_npy_extras else 0.0),
        pc_np=np_v,
        lotus_refs=(lref_v if include_npy_extras else 0.0),
    )
    pop_clean_gate_v = compute_pop_clean(
        lsid=lsid_v, lpmid=lpmid_v, lpatent=lpat_v,
        lsynonyms=(lsyn_v if include_gate_npy_extras else 0.0),
        pc_np=np_v,
        lotus_refs=(lref_v if include_gate_npy_extras else 0.0),
        src_spec=spec_v,
        w_src_spec=w_ss_g,
    )
    for k, pp, pc5, pcg, sv, nv in zip(df[kcol].astype(str), pop_pure_v, pop_clean_s5_v, pop_clean_gate_v, spec_v, np_v):
        k14 = k[:14]
        prev = out.get(k14)
        if prev is None or float(pc5) > prev[1] or float(pcg) > prev[2]:
            out[k14] = (
                max(float(pp), prev[0]) if prev is not None else float(pp),
                max(float(pc5), prev[1]) if prev is not None else float(pc5),
                max(float(pcg), prev[2]) if prev is not None else float(pcg),
                max(int(sv), prev[3]) if prev is not None else int(sv),
                max(int(nv), prev[4]) if prev is not None else int(nv),
            )

    n_pcl_added = 0
    pcl_has_lsyn = False
    pcl_pq = pop_dir / "pubchemlite_annotations.parquet"
    if pcl_pq.is_file():
        try:
            pcl_df = pd.read_parquet(pcl_pq)
            pk_col = "ik14" if "ik14" in pcl_df.columns else ("candidate_key" if "candidate_key" in pcl_df.columns else None)
            if pk_col is not None and len(pcl_df) > 0:
                p_lsid = pcl_df["lsid"].fillna(0.0).to_numpy(np.float32) if "lsid" in pcl_df.columns else np.zeros(len(pcl_df), np.float32)
                p_lpmid = pcl_df["lpmid"].fillna(0.0).to_numpy(np.float32) if "lpmid" in pcl_df.columns else np.zeros(len(pcl_df), np.float32)
                p_lpat = pcl_df["lpatent"].fillna(0.0).to_numpy(np.float32) if "lpatent" in pcl_df.columns else np.zeros(len(pcl_df), np.float32)
                p_np = (pcl_df["np"].fillna(0).to_numpy(np.int32) != 0).astype(np.int8) if "np" in pcl_df.columns else np.zeros(len(pcl_df), np.int8)
                p_spec = ((pcl_df["src_mask"].fillna(0).to_numpy(np.int32) & 1) != 0).astype(np.int8) if "src_mask" in pcl_df.columns else np.zeros(len(pcl_df), np.int8)
                p_lref_pq = pcl_df["lotus_refs"].fillna(0.0).to_numpy(np.float32) if "lotus_refs" in pcl_df.columns else np.zeros(len(pcl_df), np.float32)
                p_lref = p_lref_pq.copy()
                p_lsyn = np.zeros(len(pcl_df), np.float32)
                if (include_npy_extras or include_gate_npy_extras) and "tier_row" in pcl_df.columns:
                    trows = pcl_df["tier_row"].fillna(-1).to_numpy(np.int64)
                    for syn_p in (pop_dir / "pc_lsynonyms.npy", pop_dir / "casmi26-pubchem-tier" / "pc_lsynonyms.npy"):
                        if syn_p.is_file():
                            arr_ps = np.load(syn_p, mmap_mode="r")
                            ok_t = (trows >= 0) & (trows < len(arr_ps))
                            p_lsyn[ok_t] = np.asarray(arr_ps[trows[ok_t]], dtype=np.float32)
                            pcl_has_lsyn = True
                            break
                    for lr_p in (pop_dir / "pc_lotus_refs.npy", pop_dir / "casmi26-pubchem-tier" / "pc_lotus_refs.npy"):
                        if lr_p.is_file():
                            arr_pl = np.load(lr_p, mmap_mode="r")
                            ok_t = (trows >= 0) & (trows < len(arr_pl))
                            p_lref[ok_t] = np.maximum(p_lref[ok_t], np.asarray(arr_pl[trows[ok_t]], dtype=np.float32))
                            break
                p_pp = p_lsid + p_lpmid
                p_pc5 = compute_pop_clean(
                    lsid=p_lsid, lpmid=p_lpmid, lpatent=p_lpat,
                    lsynonyms=(p_lsyn if include_npy_extras else 0.0),
                    pc_np=p_np,
                    lotus_refs=(p_lref if include_npy_extras else p_lref_pq),
                )
                p_pcg = compute_pop_clean(
                    lsid=p_lsid, lpmid=p_lpmid, lpatent=p_lpat,
                    lsynonyms=(p_lsyn if include_gate_npy_extras else 0.0),
                    pc_np=p_np,
                    lotus_refs=(p_lref if include_gate_npy_extras else 0.0),
                    src_spec=p_spec,
                    w_src_spec=w_ss_g,
                )
                for k, pp, pc5, pcg, sv, nv in zip(pcl_df[pk_col].astype(str), p_pp, p_pc5, p_pcg, p_spec, p_np):
                    k14 = k[:14]
                    if len(k14) < 14:
                        continue
                    prev = out.get(k14)
                    if prev is None:
                        out[k14] = (float(pp), float(pc5), float(pcg), int(sv), int(nv))
                        n_pcl_added += 1
                    elif float(pc5) > prev[1] or float(pcg) > prev[2]:
                        out[k14] = (
                            max(float(pp), prev[0]),
                            max(float(pc5), prev[1]),
                            max(float(pcg), prev[2]),
                            max(int(sv), prev[3]),
                            max(int(nv), prev[4]),
                        )
        except Exception as exc_pcl:
            print(f"[DocPrior] pubchemlite_annotations join warning (non-fatal): {exc_pcl!r}", flush=True)

    print(
        f"[DocPrior] Loaded {len(out):,} PubChem priors (pop_pure + pop_clean_s5 + pop_clean_gate, "
        f"gate_src_spec={'+' + f'{w_ss_g:.2f}' if w_ss_g > 0 else 'off'}; "
        f"+{n_pcl_added:,} PubChemLite keys, s5_npy={'yes' if (include_npy_extras and (pcl_has_lsyn or pool_has_extras)) else 'zero_drift'}, "
        f"gate_npy={'yes' if (include_gate_npy_extras and (pcl_has_lsyn or pool_has_extras)) else 'off'}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return out


def load_pool_clean_priors(
    pop_dir: Path | None,
    include_npy_extras: bool = False,
) -> dict[str, tuple[float, float, int, int]]:
    """Backward-compatible wrapper returning `{ik14: (pop_pure, pop_clean_s5, src_spec_flag, np_flag)}` (parity-locked)."""
    full = load_pool_clean_and_gate_priors(pop_dir, include_npy_extras=include_npy_extras)
    return {k: (v[0], v[1], v[3], v[4]) for k, v in full.items()}


def combine_fp10226_unit_logits(
    z_own: np.ndarray,
    z_fs: np.ndarray,
    z_extra: np.ndarray | None = None,
    w_own: float = 0.60,
    w_fs: float = 1.00,
    w_extra: float = 1.00,
    z_extra2: np.ndarray | None = None,
    w_extra2: float = 0.00,
    extra_weighted: list[tuple[np.ndarray | None, float]] | None = None,
) -> np.ndarray:
    """Fuse 10,226-bit FPNet logit banks after unit-std normalization so every bank contributes in exact calibrated weight!

    Eliminates the 4.2x std mismatch between `own_fp5` (std~0.40) and `fs_fp5` (std~1.70) and guarantees
    identical scaling between Tier-1 `best_pool_fz` and Tier-2 PubChem `pc_raw_fz`!
    Optional `extra_weighted` appends additional `(logits, weight)` banks (e.g. Pillar A `dreams_v3` / `fpnet_v8m`)
    directly into the single logit column with zero extra GEMM overhead (default `None` = bit-exact legacy!).
    """
    parts: list[np.ndarray] = []
    ws: list[float] = []
    items: list[tuple[np.ndarray | None, float]] = [
        (z_own, w_own),
        (z_fs, w_fs),
        (z_extra, w_extra),
        (z_extra2, w_extra2),
    ]
    if extra_weighted:
        items.extend(extra_weighted)
    for arr, w in items:
        if arr is None or w <= 0.0:
            continue
        a = np.asarray(arr, dtype=np.float32)
        sd = float(np.std(a))
        if sd > 1e-6:
            parts.append(a / sd)
            ws.append(float(w))
    if not parts:
        return np.zeros_like(np.asarray(z_own, dtype=np.float32))
    w_tot = sum(ws)
    out = np.zeros_like(parts[0], dtype=np.float32)
    for p, w in zip(parts, ws):
        out += (w / w_tot) * p
    return out


def combine_fp10226_unit_sigmoid(
    weighted_logits: list[tuple[np.ndarray | None, float]],
) -> np.ndarray:
    """Build exact 1-column unit-L2 sigmoid ensemble vector `p_pa_unit` for cosine-similarity GEMM!

    By linearity of dot product, `(bits @ p_pa_unit) / ||bits||_2` equals the exact weighted average cosine
    similarity `sum_i (w_i / W) * cos(bits, sigmoid(z_i))` across all supplied models in ONE extra GEMM column!
    """
    parts: list[np.ndarray] = []
    ws: list[float] = []
    for arr, w in weighted_logits:
        if arr is None or float(w) <= 0.0:
            continue
        z = np.clip(np.asarray(arr, dtype=np.float64), -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nrm = float(np.linalg.norm(p))
        if nrm > 1e-8:
            parts.append(p / nrm)
            ws.append(float(w))
    if not parts:
        return np.zeros(0, dtype=np.float32)
    w_tot = sum(ws)
    out = np.zeros_like(parts[0], dtype=np.float64)
    for p, w in zip(parts, ws):
        out += (w / w_tot) * p
    return out.astype(np.float32)


def apply_npx_t2_soft_rerank(
    outs: list[dict],
    npx_scorer: Any | None,
    *,
    w_npx_t2: float = 0.15,
    logit_clip: float = 4.0,
) -> list[dict]:
    """Optional soft `npx_fullmass` T2 reranking on retrieved Stage-4D Top-K candidate dicts.

    Scores only the Top-K retrieved SMILES (<=25 -> <10 ms/mol CPU!), preserves exact base scores
    when `npx_scorer is None` or `w_npx_t2 <= 0`, and adds `w_npx_t2 * std(pc_s_rank) * clip(logit(p), -4, 4)`.
    """
    if npx_scorer is None or float(w_npx_t2) <= 0.0 or len(outs) < 2:
        return outs
    smis = [str(d.get("smiles", "")) for d in outs]
    if hasattr(npx_scorer, "predict_smiles"):
        probs = np.asarray(npx_scorer.predict_smiles(smis, workers=1), dtype=np.float64)
    else:
        probs = np.asarray(npx_scorer(smis), dtype=np.float64)
    pc = np.clip(probs, 1e-6, 1.0 - 1e-6)
    lgs = np.clip(np.log(pc / (1.0 - pc)), -float(logit_clip), float(logit_clip))
    base_sr = np.array([float(d.get("pc_s_rank", d.get("pc_S", 0.0))) for d in outs], dtype=np.float64)
    sd_sr = max(float(np.std(base_sr)), 1e-4)
    new_sr = base_sr + (float(w_npx_t2) * sd_sr) * lgs
    for j, d in enumerate(outs):
        d["pc_s_rank_base"] = float(base_sr[j])
        d["npx_prob"] = float(pc[j])
        d["npx_logit"] = float(lgs[j])
        d["pc_s_rank"] = float(new_sr[j])
    ord_j = np.argsort(-new_sr, kind="stable")
    return [outs[int(j)] for j in ord_j]


class PubChemFPEngine:
    """Exhaustive GPU scorer over 105.88M PubChem + delta + growth using precomputed `fingerprints-*.bin`."""

    def __init__(self, pop_dir: Path, device: str = "cuda", fp_bits_10226: np.ndarray | None = None):
        self.pop_dir = Path(pop_dir)
        self.device = device
        self.fp_bits_10226 = np.asarray(fp_bits_10226, dtype=np.int64) if fp_bits_10226 is not None else None
        self.available = (
            (self.pop_dir / "fingerprint_index.py").is_file()
            and (self.pop_dir / "INDEX.json").is_file()
            and (self.pop_dir / "fingerprints-000.bin").is_file()
            and (self.pop_dir / "casmi26-pubchem-tier" / "pc_mass.npy").is_file()
        )
        self._fp_mod = None
        self._view = None
        self._index = None
        self._selected_gpu = None
        self._shifts_u8 = None
        self._base_off = None
        self._base_buf = None
        self._supp_smiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if self.available:
            self._fp_mod = _load_mod("dmitrii_fp_index_v4", self.pop_dir / "fingerprint_index.py")
            self._view = self._fp_mod.CandidateView(self.pop_dir)
            self._index = self._fp_mod.FingerprintIndex(self.pop_dir, collection="pubchem", cache_parts=4)
            spec = self._index.spec["views"]["public"]
            sel = np.asarray(self._index._array(spec["native_positions"]), dtype=np.int64)
            self._selected_gpu = torch.from_numpy(sel).to(device)
            self._shifts_u8 = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
            self._base_off = np.load(self.pop_dir / "casmi26-pubchem-tier" / "pc_off.npy", mmap_mode="r")
            self._base_buf = np.load(self.pop_dir / "casmi26-pubchem-tier" / "pc_smiles.npy", mmap_mode="r")
            # v2.4 Self-healing `pc_mass.npy` integrity guard (0.001ms fast-path on clean Kaggle files;
            # automatically recovers read-only clean trailing `.npy` if a mirror had a prepended partial download!)
            self._verify_or_heal_base_pc_mass()
            for origin_id, pref in ((1, "delta_pc_"), (2, "growth_pc_")):
                off_p = self.pop_dir / f"{pref}off.npy"
                smi_p = self.pop_dir / f"{pref}smiles.npy"
                if off_p.is_file() and smi_p.is_file():
                    self._supp_smiles[origin_id] = (
                        np.load(off_p, mmap_mode="r"),
                        np.load(smi_p, mmap_mode="r"),
                    )

    def _verify_or_heal_base_pc_mass(self) -> None:
        """Verify base `pc_mass.npy` byte-length & monotonicity; auto-heal read-only memmap if prepended."""
        if self._view is None or not getattr(self._view, "sources", None):
            return
        prefix, parent_dir, mass_arr = self._view.sources[0]
        pm_path = Path(parent_dir) / f"{prefix}mass.npy"
        if not pm_path.is_file():
            return
        n_rows = int(len(mass_arr))
        f_sz = int(pm_path.stat().st_size)
        with pm_path.open("rb") as _fh:
            _hdr = _fh.read(10)
            _hlen = (int.from_bytes(_hdr[8:10], "little") + 10) if len(_hdr) == 10 and _hdr[:6] == b"\x93NUMPY" else 128
        exp_sz = n_rows * int(mass_arr.dtype.itemsize) + _hlen
        # Fast-path monotonicity probe across 4,096 stride points + exact byte-size check
        _probe_step = max(1, n_rows // 4096)
        _probe = np.asarray(mass_arr[::_probe_step], dtype=np.float64)
        _is_mono = bool(np.all(np.isfinite(_probe)) and np.all(np.diff(_probe) >= -1e-9))
        if f_sz == exp_sz and _is_mono:
            print(
                f"[PubChemFPEngine] pc_mass.npy integrity OK ({n_rows:,} rows, {f_sz:,} B, "
                f"range=[{float(mass_arr[0]):.4f}, {float(mass_arr[-1]):.4f}], monotonic)",
                flush=True,
            )
            return
        # Attempt read-only clean trailing `.npy` memmap recovery (exact byte offset `f_sz - exp_sz`)
        tail_off = f_sz - exp_sz
        if tail_off > 0:
            with pm_path.open("rb") as _fh:
                _fh.seek(tail_off)
                _thdr = _fh.read(10)
                if len(_thdr) == 10 and _thdr[:6] == b"\x93NUMPY":
                    _thlen = int.from_bytes(_thdr[8:10], "little") + 10
                    _clean = np.memmap(pm_path, dtype=mass_arr.dtype, mode="r", offset=tail_off + _thlen, shape=(n_rows,))
                    _cp = np.asarray(_clean[::_probe_step], dtype=np.float64)
                    if bool(np.all(np.isfinite(_cp)) and np.all(np.diff(_cp) >= -1e-9)):
                        self._view.sources[0] = (prefix, parent_dir, _clean)
                        print(
                            f"[PubChemFPEngine] AUTO-HEALED prepended pc_mass.npy (skipped {tail_off:,} B prefix -> "
                            f"clean {exp_sz:,} B tail, range=[{float(_clean[0]):.4f}, {float(_clean[-1]):.4f}], monotonic)!",
                            flush=True,
                        )
                        return
        raise RuntimeError(
            f"[PubChemFPEngine] pc_mass.npy CORRUPT (size={f_sz:,} vs expected={exp_sz:,}, mono={_is_mono}) "
            f"and could not locate clean trailing .npy header!"
        )

    def _decode_base_smiles(self, row_idx: int) -> str:
        s0 = int(self._base_off[row_idx])
        s1 = int(self._base_off[row_idx + 1])
        return bytes(self._base_buf[s0:s1]).decode("ascii", "ignore").strip()

    def _decode_supp_smiles(self, origin_id: int, row_idx: int) -> str:
        pair = self._supp_smiles.get(origin_id)
        if pair is None:
            return ""
        off_a, buf_a = pair
        s0 = int(off_a[row_idx])
        s1 = int(off_a[row_idx + 1])
        return bytes(buf_a[s0:s1]).decode("ascii", "ignore").strip()

    def search_molecule(
        self,
        target_mass: float,
        z_own: np.ndarray,
        z_fs: np.ndarray,
        best_pool_fz: float,
        pool_keyset: set[str],
        ppm: float = 10.0,
        pop_lam: float = 0.15,
        top_k: int = 25,
        max_window_score: int = 80000,
        z_extra: np.ndarray | None = None,
        z_extra2: np.ndarray | None = None,
        el_pred: np.ndarray | None = None,
        raw_fp_fn=None,
        pool_fz_pop_pairs: (
            list[tuple[float, float]]
            | list[tuple[float, float, str]]
            | list[tuple[float, float, str, str]]
            | None
        ) = None,
        include_npy_extras: bool = True,
        include_src_spec_in_gate: bool = False,
        w_src_spec_gate: float = 0.50,
        npx_scorer=None,
        w_npx_t2: float = 0.15,
        use_formula_f4: bool = False,
        w_el_f4: float = 0.80,
        dark_quota: int = 7,
        z_pillar_a: list[tuple[np.ndarray | None, float]] | None = None,
        pa_cos_unit: np.ndarray | None = None,
        w_pa_cos: float = 0.0,
        formula_cf_log_probs: np.ndarray | dict | None = None,
        w_formula_cf: float = 0.0,
        use_unit_zspec: bool = False,
    ) -> list[dict]:
        """Exhaustively score ALL `±ppm` PubChem (+ delta/growth!) isomers on GPU with unit-std balanced `z_comb`.

        Computes full-window `p2_fz_mu` / `p2_fz_sd` across the ENTIRE valid mass window `v_idx` BEFORE Top-4,800
        shortlist truncation (eliminates 1.67x-1.78x right-tail truncation inflation of `pc_S_diff`!), and scores
        `pc_S = zf + 0.15 * pop_clean_gate` including 100%-legal `pc_lsynonyms.npy` (+0.5*lsyn) & `pc_lotus_refs.npy`
        (+0.5*log1p(lotus_refs)) when `include_npy_extras=True`, plus optional host-approved `+w_src_spec_gate`
        on `src_spectral_library` (`src_mask & 1`, `[760328]`) when `include_src_spec_in_gate=True`, and optional
        soft `npx_fullmass` Top-K T2 reranking when `npx_scorer` is supplied!
        """
        if not self.available or not np.isfinite(target_mass) or target_mass < 50.0:
            return []

        req_fields = ["lsid", "lpmid", "np", "ik14"]
        if hasattr(self._view, "_field"):
            if self._view._field(0, "lpatent") is not None:
                req_fields.append("lpatent")
            if include_npy_extras:
                if self._view._field(0, "lsynonyms") is not None:
                    req_fields.append("lsynonyms")
                if self._view._field(0, "lotus_refs") is not None:
                    req_fields.append("lotus_refs")
            if include_src_spec_in_gate and self._view._field(0, "src_mask") is not None:
                req_fields.append("src_mask")
        hits = self._view.window(
            target_mass,
            ppm=ppm,
            fields=tuple(req_fields),
            smiles=False,
        )
        n_all = len(hits["mass"])
        if n_all == 0:
            return []

        origin_arr = hits["origin"]
        base_pos = np.flatnonzero(origin_arr == 0)
        supp_pos = np.flatnonzero(origin_arr != 0)
        if len(base_pos) == 0 and len(supp_pos) == 0:
            return []

        def _ma_f32(key: str) -> np.ndarray:
            arr = hits[key]
            return np.asarray(np.ma.filled(arr, 0.0), dtype=np.float32)

        lsid_all = _ma_f32("lsid")
        lpmid_all = _ma_f32("lpmid")
        lpatent_all = _ma_f32("lpatent") if "lpatent" in hits else np.zeros(n_all, dtype=np.float32)
        lsyn_all = _ma_f32("lsynonyms") if (include_npy_extras and "lsynonyms" in hits) else np.zeros(n_all, dtype=np.float32)
        lref_all = _ma_f32("lotus_refs") if (include_npy_extras and "lotus_refs" in hits) else np.zeros(n_all, dtype=np.float32)
        pc_np_all = (np.asarray(np.ma.filled(hits["np"], 0), dtype=np.int32) != 0).astype(np.float32)
        src_spec_all = (
            ((np.asarray(np.ma.filled(hits["src_mask"], 0), dtype=np.int32) & 1) != 0).astype(np.float32)
            if (include_src_spec_in_gate and "src_mask" in hits)
            else np.zeros(n_all, dtype=np.float32)
        )

        pop_pure_all = lsid_all + lpmid_all
        # Symmetric Stage 4D/10A `pop_clean_gate`: optional host-approved `+w_src_spec_gate` on `src_mask & 1`
        # ONLY when `include_src_spec_in_gate=True` (default False = 100% bit-exact parity!).
        pop_clean_all = compute_pop_clean(
            lsid=lsid_all,
            lpmid=lpmid_all,
            lpatent=lpatent_all,
            lsynonyms=lsyn_all,
            pc_np=pc_np_all,
            lotus_refs=lref_all,
            src_spec=src_spec_all,
            w_src_spec=(float(w_src_spec_gate) if include_src_spec_in_gate else 0.0),
        )

        # If window is extraordinarily huge (>80k), take top 70k by pop_clean + mass-nearest 10k
        if len(base_pos) > max_window_score:
            pop_b = pop_clean_all[base_pos]
            kp = max_window_score - 10000
            sel_pop = np.argpartition(-pop_b, kp - 1)[:kp]
            ppm_b = np.abs(hits["mass"][base_pos] - target_mass)
            sel_ppm = np.argpartition(ppm_b, 9999)[:10000]
            base_pos = base_pos[np.union1d(sel_pop, sel_ppm)]

        z_o_f = np.asarray(z_own, dtype=np.float32)
        z_f_f = np.asarray(z_fs, dtype=np.float32)
        has_pa_logit = bool(z_pillar_a) and any(arr is not None and float(w) > 0.0 for arr, w in z_pillar_a)
        z_comb = combine_fp10226_unit_logits(
            z_o_f, z_f_f, z_extra, z_extra2=z_extra2, extra_weighted=(z_pillar_a if has_pa_logit else None)
        )
        w_pa_c = float(w_pa_cos)
        pa_c_f: np.ndarray | None = None
        if pa_cos_unit is not None and w_pa_c > 0.0:
            _cand_pa = np.asarray(pa_cos_unit, dtype=np.float32)
            if _cand_pa.shape == z_comb.shape and np.isfinite(_cand_pa).all() and float(np.linalg.norm(_cand_pa)) > 1e-8:
                pa_c_f = _cand_pa
        use_pa_cos = pa_c_f is not None

        same_of = (z_own is z_fs) or np.array_equal(z_o_f, z_f_f)
        same_oc_scale: float | None = None
        if same_of and z_extra is None and z_extra2 is None and not has_pa_logit:
            sd_o = float(np.std(z_o_f))
            if sd_o > 1e-6:
                same_oc_scale = 1.0 / sd_o
        if same_oc_scale is not None:
            if use_pa_cos:
                z_mat_t = torch.from_numpy(np.stack([z_o_f, pa_c_f], axis=1)).to(self.device)  # (10226, 2)
            else:
                z_mat_t = torch.from_numpy(z_o_f).to(self.device).unsqueeze(1)  # (10226, 1) -> 3x fewer GEMMs + D2H!
        else:
            if use_pa_cos:
                z_mat_t = torch.from_numpy(np.stack([z_o_f, z_f_f, z_comb, pa_c_f], axis=1)).to(self.device)  # (10226, 4)
            else:
                z_mat_t = torch.from_numpy(np.stack([z_o_f, z_f_f, z_comb], axis=1)).to(self.device)  # (10226, 3)

        src_rows = hits["source_row"][base_pos]
        n_b = len(src_rows)
        fz_raw = np.full(n_b, -1e9, dtype=np.float32)
        fz_own_arr = np.full(n_b, -1e9, dtype=np.float32)
        fz_fs_arr = np.full(n_b, -1e9, dtype=np.float32)
        fz_nrm = np.full(n_b, -1e9, dtype=np.float32)
        pa_cos_arr = np.full(n_b, -1e9, dtype=np.float32) if use_pa_cos else None
        form_arr = np.empty(n_b, dtype="S64")
        valid_mask = np.zeros(n_b, dtype=np.bool_)

        chunk_sz = 4096
        chunks_se = [(s, min(n_b, s + chunk_sz)) for s in range(0, n_b, chunk_sz)]
        with torch.inference_mode():
            # Async 1-chunk FUSE read-ahead overlaps disk I/O with GPU bit-unpack + GEMM!
            use_prefetch = len(chunks_se) >= 2
            pf_ex = None
            pf_fut = None
            if use_prefetch:
                import concurrent.futures as _cf
                pf_ex = _cf.ThreadPoolExecutor(max_workers=1)
                pf_fut = pf_ex.submit(self._index.get, src_rows[chunks_se[0][0] : chunks_se[0][1]], view="native")
            try:
                for ci_c, (s, e) in enumerate(chunks_se):
                    if pf_fut is not None:
                        pk_nat, forms_c, status_c = pf_fut.result()
                        if ci_c + 1 < len(chunks_se):
                            ns, ne = chunks_se[ci_c + 1]
                            pf_fut = pf_ex.submit(self._index.get, src_rows[ns:ne], view="native")  # type: ignore[union-attr]
                        else:
                            pf_fut = None
                    else:
                        pk_nat, forms_c, status_c = self._index.get(src_rows[s:e], view="native")
                    form_arr[s:e] = forms_c
                    ok_c = status_c == 0
                    valid_mask[s:e] = ok_c
                    if not ok_c.any():
                        continue
                    pk_t = torch.from_numpy(pk_nat).to(self.device, non_blocking=True)
                    bits_nat = ((pk_t.unsqueeze(-1) >> self._shifts_u8) & 1).reshape(e - s, -1)[:, :10226]
                    bits_pub = bits_nat[:, self._selected_gpu].float()
                    bl = torch.sqrt(bits_pub.sum(dim=1).clamp(min=1.0))
                    proj = bits_pub @ z_mat_t  # (B, 1/2/3/4) in ONE GEMM!
                    ok_idx = np.flatnonzero(ok_c)
                    if same_oc_scale is not None:
                        r_o_t = proj[:, 0]
                        r_c_t = r_o_t * same_oc_scale
                        if use_pa_cos and pa_cos_arr is not None:
                            out_2 = torch.stack([r_o_t, r_c_t, r_c_t / bl, proj[:, 1] / bl], dim=1).cpu().numpy()
                            pa_cos_arr[s + ok_idx] = out_2[ok_idx, 3]
                        else:
                            out_2 = torch.stack([r_o_t, r_c_t, r_c_t / bl], dim=1).cpu().numpy()
                        fz_own_arr[s + ok_idx] = out_2[ok_idx, 0]
                        fz_fs_arr[s + ok_idx] = out_2[ok_idx, 0]
                        fz_raw[s + ok_idx] = out_2[ok_idx, 1]
                        fz_nrm[s + ok_idx] = out_2[ok_idx, 2]
                    else:
                        if use_pa_cos and pa_cos_arr is not None:
                            out_4 = torch.stack(
                                [proj[:, 0], proj[:, 1], proj[:, 2], proj[:, 2] / bl, proj[:, 3] / bl], dim=1
                            ).cpu().numpy()
                            pa_cos_arr[s + ok_idx] = out_4[ok_idx, 4]
                        else:
                            out_4 = torch.cat([proj, (proj[:, 2] / bl).unsqueeze(1)], dim=1).cpu().numpy()
                        fz_own_arr[s + ok_idx] = out_4[ok_idx, 0]
                        fz_fs_arr[s + ok_idx] = out_4[ok_idx, 1]
                        fz_raw[s + ok_idx] = out_4[ok_idx, 2]
                        fz_nrm[s + ok_idx] = out_4[ok_idx, 3]
                    del pk_t, bits_nat, bits_pub, bl, proj
            finally:
                if pf_ex is not None:
                    pf_ex.shutdown(wait=True)

        v_idx = np.flatnonzero(valid_mask)
        if len(v_idx) == 0 and len(supp_pos) == 0:
            return []

        # Smoking Gun #2 Fix: compute `p2_fz_mu` & `p2_fz_sd` across the ENTIRE valid mass window `v_idx`
        # BEFORE Top-4,800 truncation (eliminates 1.67x-1.78x right-tail truncation inflation of `pc_S_diff`!)
        if len(v_idx) > 0:
            p2_fz_mu, p2_fz_sd, p2_fn_mu, p2_fn_sd = compute_full_window_stats(fz_raw[v_idx], fz_nrm[v_idx])
        else:
            p2_fz_mu, p2_fz_sd, p2_fn_mu, p2_fn_sd = 0.0, 1.0, 0.0, 1.0

        # Optional Pillar-A 2nd GEMM cosine column standardized across FULL valid window `v_idx` BEFORE Pass-2 cap!
        pa_cos_ready = False
        p2_pa_mu = 0.0
        p2_pa_sd = 1.0
        z_pa_full = np.zeros(len(v_idx), dtype=np.float64)
        if use_pa_cos and pa_cos_arr is not None and len(v_idx) > 0:
            pa_v_full = pa_cos_arr[v_idx].astype(np.float64)
            m_pa = np.isfinite(pa_v_full) & (pa_v_full > -1e8)
            if int(m_pa.sum()) >= 2:
                sd_pa = float(np.std(pa_v_full[m_pa]))
                if sd_pa > 1e-8:
                    p2_pa_mu = float(np.mean(pa_v_full[m_pa]))
                    p2_pa_sd = sd_pa + 1e-9
                    z_pa_full[m_pa] = (pa_v_full[m_pa] - p2_pa_mu) / p2_pa_sd
                    pa_cos_ready = True

        # Optional Formula-First `F4` physics (`ppm + Nitrogen-rule/RDBE + CHNOPS`, NO hard deletion before std!):
        # Standardize across ALL valid rows in `v_idx` (`~0.12 ms/mol` via `np.unique` on S64!), then use in BOTH
        # Pass-2 `>5,000` selection AND `z_spec` (`w_el_f4`)! Default `use_formula_f4=False` is 100% legacy bit-exact.
        f4_ready = False
        f4_mu = 0.0
        f4_sd = 1.0
        z_f4_full = np.zeros(len(v_idx), dtype=np.float64)
        ep_f4: np.ndarray | None = None
        if use_formula_f4 and el_pred is not None and len(v_idx) > 0:
            ep_cand = np.asarray(el_pred, dtype=np.float64)
            if ep_cand.shape == (10,) and np.isfinite(ep_cand).all():
                ep_f4 = ep_cand
                u_bytes, u_inv = np.unique(form_arr[v_idx], return_inverse=True)
                u_sc = np.full(len(u_bytes), np.nan, dtype=np.float64)
                for ui, ub in enumerate(u_bytes):
                    fs_u = bytes(ub).decode("ascii", "ignore").strip()
                    if fs_u:
                        u_sc[ui] = compute_formula_f4_score(fs_u, ep_f4, target_mass)
                f4_raw_full = u_sc[u_inv]
                m_f4 = np.isfinite(f4_raw_full)
                if int(m_f4.sum()) >= 2:
                    sd_raw = float(np.std(f4_raw_full[m_f4]))
                    if sd_raw > 1e-8:
                        f4_mu = float(np.mean(f4_raw_full[m_f4]))
                        f4_sd = sd_raw + 1e-9
                        z_f4_full[m_f4] = np.clip((f4_raw_full[m_f4] - f4_mu) / f4_sd, -15.0, 15.0)
                        f4_ready = True

        # Optional Instrument-Blind `FormulaCF` calibrated `posterior_probs` in `[0, 1]` (NO z-norm -> immune to
        # `-300` exotic/salt left-tail SD inflation, bounded asymmetric upside `+w_formula_cf * p`, `0.0` on
        # unparseable entries!), added alongside `z_f4` in Pass-2 & `z_spec`!
        # Default `formula_cf_log_probs=None, w_formula_cf=0.0` is 100% bit-exact legacy.
        cf_ready = False
        cf_max_phys = 0.0
        cf_sum_exp = 1.0
        cf_f2p: dict[str, float] = {}
        p_cf_full = np.zeros(len(v_idx), dtype=np.float64)
        lp_cf_vec: np.ndarray | None = None
        w_cf_val = float(w_formula_cf)
        if formula_cf_log_probs is not None and w_cf_val > 0.0 and len(v_idx) > 0:
            if isinstance(formula_cf_log_probs, dict):
                _raw_lp = formula_cf_log_probs.get("log_probs", formula_cf_log_probs.get("log_probs_351"))
            else:
                _raw_lp = formula_cf_log_probs
            if _raw_lp is not None:
                _lp_arr = np.asarray(_raw_lp, dtype=np.float64)
                if _lp_arr.ndim == 1 and _lp_arr.size == 351 and np.isfinite(_lp_arr).all():
                    from .formula_cf import score_candidate_formulas

                    lp_cf_vec = _lp_arr
                    u_cf_b, u_cf_inv = np.unique(form_arr[v_idx], return_inverse=True)
                    u_cf_forms = [bytes(ub).decode("ascii", "ignore").strip() for ub in u_cf_b]
                    u_cf_res = score_candidate_formulas(lp_cf_vec, u_cf_forms, target_mass=target_mass)
                    u_cf_phys = u_cf_res["physics_ll"]
                    m_u_ok = np.isfinite(u_cf_phys) & (u_cf_phys > -1e8)
                    if np.any(m_u_ok):
                        u_cf_prob = np.where(m_u_ok, u_cf_res["posterior_probs"], 0.0).astype(np.float64)
                        p_cf_full = u_cf_prob[u_cf_inv]
                        cf_max_phys = float(np.max(u_cf_phys[m_u_ok]))
                        cf_sum_exp = max(float(np.sum(np.exp(np.clip(u_cf_phys[m_u_ok] - cf_max_phys, -60.0, 0.0)))), 1e-30)
                        cf_f2p = {fs: float(pv) for fs, pv in zip(u_cf_forms, u_cf_prob) if fs}
                        cf_ready = True

        # Full-window `z_spec` standardization ONLY when `use_unit_zspec=True` (opt-in for `Stage 10A v30`!).
        # When `use_unit_zspec=False` (default = exact `b48a9c5` parity for legacy `v25` Stage 10A gate!),
        # `z_spec` preserves exact legacy scale without changing `pc_s_rank` / `pc_s_rank_diff`!
        zspec_norm_active = bool(use_unit_zspec and ((use_formula_f4 and f4_ready) or cf_ready or pa_cos_ready))
        zspec_win_mu = 0.0
        zspec_win_sd = 1.0
        z_spec_full_for_p1: np.ndarray | None = None
        if len(v_idx) > 0 and (pa_cos_ready or f4_ready or cf_ready):
            _zs_full = (
                0.65 * (fz_raw[v_idx].astype(np.float64) - p2_fz_mu) / p2_fz_sd
                + 0.35 * (fz_nrm[v_idx].astype(np.float64) - p2_fn_mu) / p2_fn_sd
            )
            if pa_cos_ready:
                _zs_full = (1.0 - w_pa_c) * _zs_full + w_pa_c * z_pa_full
            if f4_ready:
                _zs_full = _zs_full + float(w_el_f4) * z_f4_full
            if cf_ready:
                _zs_full = _zs_full + w_cf_val * p_cf_full
            z_spec_full_for_p1 = _zs_full
            if zspec_norm_active and len(v_idx) >= 2:
                _sd_zs_full = float(np.std(_zs_full))
                if math.isfinite(_sd_zs_full) and _sd_zs_full > 1e-8:
                    zspec_win_mu = float(np.mean(_zs_full))
                    zspec_win_sd = _sd_zs_full + 1e-9

        # Pass-2 Top-5000 shortlist ONLY for candidate extraction / formula scoring (stats already locked on FULL window!)
        if len(v_idx) > 5000:
            if z_spec_full_for_p1 is not None:
                p1_k = z_spec_full_for_p1
            else:
                p1_k = fz_raw[v_idx]
            sel_r = np.argpartition(-p1_k, 4799)[:4800]
            sel_p = np.argpartition(-pop_clean_all[base_pos[v_idx]], 199)[:200]
            p2_rel = np.union1d(sel_r, sel_p)
            v_p2 = v_idx[p2_rel]
            z_pa_p2_base = z_pa_full[p2_rel] if pa_cos_ready else None
            z_f4_p2_base = z_f4_full[p2_rel] if f4_ready else None
            p_cf_p2_base = p_cf_full[p2_rel] if cf_ready else None
        else:
            v_p2 = v_idx
            z_pa_p2_base = z_pa_full if pa_cos_ready else None
            z_f4_p2_base = z_f4_full if f4_ready else None
            p_cf_p2_base = p_cf_full if cf_ready else None

        # Optionally score the tiny `delta_pc` + `growth_pc` supplement rows (typically 0..15 per ±10ppm window!)
        supp_records: list[tuple[int, str, str, float, float, float, float, float]] = []
        if len(supp_pos) > 0 and raw_fp_fn is not None and self.fp_bits_10226 is not None and self._supp_smiles:
            from rdkit import Chem
            from rdkit.Chem import rdMolDescriptors
            for hi in supp_pos[:64]:
                oid = int(origin_arr[hi])
                srow = int(hits["source_row"][hi])
                smi_s = self._decode_supp_smiles(oid, srow)
                if not smi_s or has_synthetic_isotope_label(smi_s):
                    continue
                try:
                    with _PC_RDKIT_LOCK:
                        rfp = raw_fp_fn(smi_s)
                        if rfp is None:
                            continue
                        mol_s = Chem.MolFromSmiles(smi_s)
                        frm_s = rdMolDescriptors.CalcMolFormula(mol_s) if mol_s is not None else ""
                    fb = rfp[self.fp_bits_10226].astype(np.float32)
                    bl_v = float(np.sqrt(max(float(fb.sum()), 1.0)))
                    rc_v = float(fb @ z_comb)
                    ro_v = float(fb @ z_o_f)
                    rf_v = float(fb @ z_f_f)
                    pa_s = float(fb @ pa_c_f) / bl_v if (use_pa_cos and pa_c_f is not None) else 0.0
                    supp_records.append((int(hi), smi_s, frm_s, rc_v, rc_v / bl_v, ro_v, rf_v, pa_s))
                except Exception:
                    continue

        if len(v_p2) == 0 and not supp_records:
            return []

        if len(v_p2) > 0:
            fz_v = fz_raw[v_p2].astype(np.float64)
            fn_v = fz_nrm[v_p2].astype(np.float64)
        else:
            fz_v = np.array([r[3] for r in supp_records], dtype=np.float64)
            fn_v = np.array([r[4] for r in supp_records], dtype=np.float64)
            p2_fz_mu = float(np.mean(fz_v))
            p2_fz_sd = max(float(np.std(fz_v)), 1.0)
            p2_fn_mu = float(np.mean(fn_v))
            p2_fn_sd = max(float(np.std(fn_v)), 1.0)

        # Build unified candidate list (base v_p2 + supplement records) standardized against FULL-WINDOW distribution!
        n_base_p2 = len(v_p2)
        n_tot_p2 = n_base_p2 + len(supp_records)
        all_fz = np.empty(n_tot_p2, dtype=np.float64)
        all_fn = np.empty(n_tot_p2, dtype=np.float64)
        all_pop_pure = np.empty(n_tot_p2, dtype=np.float64)
        all_pop_clean = np.empty(n_tot_p2, dtype=np.float64)
        all_forms: list[str] = []

        if n_base_p2 > 0:
            all_fz[:n_base_p2] = fz_v
            all_fn[:n_base_p2] = fn_v
            all_pop_pure[:n_base_p2] = pop_pure_all[base_pos[v_p2]].astype(np.float64)
            all_pop_clean[:n_base_p2] = pop_clean_all[base_pos[v_p2]].astype(np.float64)
            all_forms.extend(bytes(form_arr[int(bi)]).decode("ascii", "ignore").strip() for bi in v_p2)

        for si, (hi, _, frm_s, rc_v, rn_v, _, _, _) in enumerate(supp_records):
            idx_t = n_base_p2 + si
            all_fz[idx_t] = rc_v
            all_fn[idx_t] = rn_v
            all_pop_pure[idx_t] = float(pop_pure_all[hi])
            all_pop_clean[idx_t] = float(pop_clean_all[hi])
            all_forms.append(frm_s)

        zf = (all_fz - p2_fz_mu) / p2_fz_sd
        zn = (all_fn - p2_fn_mu) / p2_fn_sd
        z_spec = 0.65 * zf + 0.35 * zn
        if pa_cos_ready:
            z_pa_all = np.zeros(n_tot_p2, dtype=np.float64)
            if n_base_p2 > 0 and z_pa_p2_base is not None:
                z_pa_all[:n_base_p2] = z_pa_p2_base
            for si, (_, _, _, _, _, _, _, pa_s) in enumerate(supp_records):
                if math.isfinite(pa_s):
                    z_pa_all[n_base_p2 + si] = (pa_s - p2_pa_mu) / p2_pa_sd
            z_spec = (1.0 - w_pa_c) * z_spec + w_pa_c * z_pa_all
        if use_formula_f4 and f4_ready and ep_f4 is not None and n_tot_p2 >= 2:
            z_f4_all = np.zeros(n_tot_p2, dtype=np.float64)
            if n_base_p2 > 0 and z_f4_p2_base is not None:
                z_f4_all[:n_base_p2] = z_f4_p2_base
            for si, (_, _, frm_s, _, _, _, _, _) in enumerate(supp_records):
                if frm_s:
                    v_s = compute_formula_f4_score(frm_s, ep_f4, target_mass)
                    if math.isfinite(v_s):
                        z_f4_all[n_base_p2 + si] = float(np.clip((v_s - f4_mu) / f4_sd, -15.0, 15.0))
            z_spec = z_spec + float(w_el_f4) * z_f4_all
        elif el_pred is not None and n_tot_p2 >= 2:
            ep = np.asarray(el_pred, dtype=np.float32)
            if ep.shape == (10,) and np.isfinite(ep).all():
                f_cache: dict[str, float] = {}
                el_sc = np.full(n_tot_p2, np.nan, dtype=np.float64)
                for ii, fs in enumerate(all_forms):
                    v_el = f_cache.get(fs)
                    if v_el is None:
                        v_el = -float(np.abs(ep - _pc_formula_elem10_log(fs)).sum()) if fs else float("nan")
                        f_cache[fs] = v_el
                    el_sc[ii] = v_el
                m_el = np.isfinite(el_sc)
                if m_el.sum() >= 2 and float(np.std(el_sc[m_el])) > 1e-8:
                    z_el = np.zeros_like(el_sc)
                    z_el[m_el] = (el_sc[m_el] - float(np.mean(el_sc[m_el]))) / (float(np.std(el_sc[m_el])) + 1e-9)
                    z_spec = z_spec + 0.25 * z_el
        if cf_ready and lp_cf_vec is not None and n_tot_p2 >= 2:
            p_cf_all = np.zeros(n_tot_p2, dtype=np.float64)
            if n_base_p2 > 0 and p_cf_p2_base is not None:
                p_cf_all[:n_base_p2] = p_cf_p2_base
            if supp_records:
                from .formula_cf import score_candidate_formulas

                supp_forms = [r[2] for r in supp_records]
                supp_phys = score_candidate_formulas(lp_cf_vec, supp_forms, target_mass=target_mass)["physics_ll"]
                for si, (frm_s, v_s) in enumerate(zip(supp_forms, supp_phys)):
                    if frm_s and frm_s in cf_f2p:
                        p_cf_all[n_base_p2 + si] = cf_f2p[frm_s]
                    elif math.isfinite(float(v_s)) and float(v_s) > -1e8:
                        e_s = math.exp(max(-60.0, min(0.0, float(v_s) - cf_max_phys)))
                        p_cf_all[n_base_p2 + si] = e_s / (cf_sum_exp + e_s)
            z_spec = z_spec + w_cf_val * p_cf_all

        if zspec_norm_active:
            if len(v_idx) < 2 and len(z_spec) >= 2:
                _sd_zs_fb = float(np.std(z_spec))
                if math.isfinite(_sd_zs_fb) and _sd_zs_fb > 1e-8:
                    zspec_win_mu = float(np.mean(z_spec))
                    zspec_win_sd = _sd_zs_fb + 1e-9
            z_spec = (z_spec - zspec_win_mu) / zspec_win_sd

        # Calibrated full-window `pc_S = zf + 0.15 * pop_clean` (NO `src_spectral_library`, exact full-window z-scale!)
        s_gate = zf + 0.15 * all_pop_clean
        s_rank = z_spec + pop_lam * all_pop_clean

        # Exact unified Tier-1 competitor `best_pool_S` & `best_pool_s_rank` on the IDENTICAL full-window z-scale &
        # `pop_clean_gate` (including symmetric Formula-F4 & FormulaCF terms so `pc_s_rank_diff` has ZERO asymmetry!).
        # v22 P1 Fix #5: Look up BOTH `v13_key` (`p[2]`) AND `raw_ik14` (`p[3]`) inside `hits["ik14"]` so tautomerized
        # Tier-1 leaders match PubChem's raw InChIKey14 cleanly and NEVER suffer inflated `pc_S_diff`!
        win_t1_pop: dict[str, float] = {}
        win_t1_form: dict[str, str] = {}
        if pool_fz_pop_pairs and "ik14" in hits:
            t1_req_keys: set[str] = set()
            for p in pool_fz_pop_pairs:
                if len(p) >= 3 and p[2]:
                    t1_req_keys.add(str(p[2])[:14])
                if len(p) >= 4 and p[3]:
                    t1_req_keys.add(str(p[3])[:14])
            if t1_req_keys:
                ik_h = hits["ik14"]
                ik_vals = np.ma.filled(ik_h, b"" if ik_h.dtype.kind == "S" else "")
                matched_his: list[tuple[int, str]] = []
                if ik_vals.dtype.kind == "S":
                    req_b = np.fromiter(
                        (k.encode("ascii", "ignore")[:14] for k in t1_req_keys),
                        dtype=ik_vals.dtype,
                        count=len(t1_req_keys),
                    )
                    m_hi = np.flatnonzero(np.isin(ik_vals, req_b))
                    for hi in m_hi:
                        hi_i = int(hi)
                        vk_h = ik_vals[hi_i].decode("ascii", "ignore")[:14]
                        matched_his.append((hi_i, vk_h))
                elif ik_vals.dtype.kind == "U":
                    req_u = np.array(list(t1_req_keys), dtype=ik_vals.dtype)
                    m_hi = np.flatnonzero(np.isin(ik_vals, req_u))
                    for hi in m_hi:
                        hi_i = int(hi)
                        vk_h = str(ik_vals[hi_i])[:14]
                        matched_his.append((hi_i, vk_h))
                else:
                    for hi_i in range(len(ik_vals)):
                        raw_v = ik_vals[hi_i]
                        vk_h = raw_v.decode("ascii", "ignore")[:14] if isinstance(raw_v, (bytes, np.bytes_)) else str(raw_v)[:14]
                        if vk_h in t1_req_keys:
                            matched_his.append((hi_i, vk_h))
                need_win_form = any((len(p) < 5 or not p[4]) for p in pool_fz_pop_pairs) and (f4_ready or cf_ready)
                hi_to_bi: dict[int, int] = {}
                if need_win_form and matched_his and len(base_pos) > 0:
                    m_hi_set = {h_i for h_i, _ in matched_his}
                    for bi_i, bp_h in enumerate(base_pos):
                        bp_hi = int(bp_h)
                        if bp_hi in m_hi_set and valid_mask[bi_i]:
                            hi_to_bi[bp_hi] = bi_i
                for hi_i, vk_h in matched_his:
                    pv_h = float(pop_clean_all[hi_i])
                    if pv_h > win_t1_pop.get(vk_h, -1e9):
                        win_t1_pop[vk_h] = pv_h
                    if need_win_form and vk_h not in win_t1_form and hi_i in hi_to_bi:
                        fm_h = bytes(form_arr[hi_to_bi[hi_i]]).decode("ascii", "ignore").strip()
                        if fm_h:
                            win_t1_form[vk_h] = fm_h

        def _best_t1_pop(p_tup: tuple) -> float:
            best_v = float(p_tup[1])
            if len(p_tup) >= 3 and p_tup[2]:
                best_v = max(best_v, win_t1_pop.get(str(p_tup[2])[:14], 0.0))
            if len(p_tup) >= 4 and p_tup[3]:
                best_v = max(best_v, win_t1_pop.get(str(p_tup[3])[:14], 0.0))
            return best_v

        def _best_t1_form(p_tup: tuple) -> str:
            if len(p_tup) >= 5 and p_tup[4]:
                fs_p = str(p_tup[4]).strip()
                if fs_p:
                    return fs_p
            if len(p_tup) >= 3 and p_tup[2]:
                fs_w = win_t1_form.get(str(p_tup[2])[:14], "")
                if fs_w:
                    return fs_w
            if len(p_tup) >= 4 and p_tup[3]:
                fs_w = win_t1_form.get(str(p_tup[3])[:14], "")
                if fs_w:
                    return fs_w
            return ""

        def _pool_pair_s_rank(p_tup: tuple) -> float:
            p_zf = (float(p_tup[0]) - p2_fz_mu) / p2_fz_sd
            if len(p_tup) >= 6 and p_tup[5] is not None and math.isfinite(float(p_tup[5])):
                p_zn = (float(p_tup[5]) - p2_fn_mu) / p2_fn_sd
            else:
                p_zn = p_zf
            p_zs = 0.65 * p_zf + 0.35 * p_zn
            if pa_cos_ready and len(p_tup) >= 7 and p_tup[6] is not None and math.isfinite(float(p_tup[6])):
                p_zs = (1.0 - w_pa_c) * p_zs + w_pa_c * ((float(p_tup[6]) - p2_pa_mu) / p2_pa_sd)
            p_frm = _best_t1_form(p_tup)
            if use_formula_f4 and f4_ready and ep_f4 is not None and p_frm:
                v_f4_p = compute_formula_f4_score(p_frm, ep_f4, target_mass)
                if math.isfinite(v_f4_p):
                    p_zs = p_zs + float(w_el_f4) * ((v_f4_p - f4_mu) / f4_sd)
            if cf_ready and lp_cf_vec is not None and p_frm:
                if p_frm in cf_f2p:
                    p_cf_p = cf_f2p[p_frm]
                else:
                    from .formula_cf import score_candidate_formulas

                    v_cf_p = float(score_candidate_formulas(lp_cf_vec, [p_frm], target_mass=target_mass)["physics_ll"][0])
                    if math.isfinite(v_cf_p) and v_cf_p > -1e8:
                        e_p = math.exp(max(-60.0, min(0.0, v_cf_p - cf_max_phys)))
                        p_cf_p = e_p / (cf_sum_exp + e_p)
                    else:
                        p_cf_p = 0.0
                p_zs = p_zs + w_cf_val * p_cf_p
            if zspec_norm_active:
                p_zs = (p_zs - zspec_win_mu) / zspec_win_sd
            return float(p_zs + pop_lam * _best_t1_pop(p_tup))

        if pool_fz_pop_pairs:
            best_pool_S = max(
                ((float(p[0]) - p2_fz_mu) / p2_fz_sd + 0.15 * _best_t1_pop(p))
                for p in pool_fz_pop_pairs
            )
            best_pool_s_rank = max(_pool_pair_s_rank(p) for p in pool_fz_pop_pairs)
        elif np.isfinite(best_pool_fz):
            best_pool_S = (float(best_pool_fz) - p2_fz_mu) / p2_fz_sd
            best_pool_s_rank = best_pool_S
        else:
            best_pool_S = -1e6
            best_pool_s_rank = -1e6

        # Union of top-120 by `s_rank` (`z_spec + pop_clean`) AND top-30 by PURE `z_spec` (rescues dark pop=0 PubChem-only!)
        n_dark_q = min(max(int(dark_quota), 0), int(top_k))
        k_pop = min(max(120, int(top_k) * 2), n_tot_p2)
        k_dark = min(max(30, n_dark_q * 2), n_tot_p2)
        top_pop = np.argpartition(-s_rank, k_pop - 1)[:k_pop]
        top_pop = top_pop[np.argsort(-s_rank[top_pop], kind="stable")]
        top_dark = np.argpartition(-z_spec, k_dark - 1)[:k_dark]
        top_dark = top_dark[np.argsort(-z_spec[top_dark], kind="stable")]
        # Interleave: take n_pop_budget = max(top_k - dark_quota, 1) from s_rank, then top pure-spectral dark hits!
        seen_rel: set[int] = set()
        top_rel_list: list[int] = []
        for r in top_pop:
            ri = int(r)
            if ri not in seen_rel:
                seen_rel.add(ri)
                top_rel_list.append(ri)
        dark_rel_list: list[int] = []
        for r in top_dark:
            ri = int(r)
            if ri not in seen_rel:
                seen_rel.add(ri)
                dark_rel_list.append(ri)

        ik_arr = hits["ik14"]
        mass_arr = hits["mass"]
        seen_keys = set(pool_keyset)
        out: list[dict] = []
        n_pop_budget = max(top_k - n_dark_q, 1)

        def _append_rel(r_i: int, is_dark_rescue: bool = False) -> bool:
            if r_i < n_base_p2:
                bi = int(v_p2[r_i])
                hi = int(base_pos[bi])
                raw_ik = ik_arr[hi]
                vk = raw_ik.decode("ascii", "ignore")[:14] if isinstance(raw_ik, (bytes, np.bytes_)) else str(raw_ik)[:14]
                if vk and vk in seen_keys:
                    return False
                smi = self._decode_base_smiles(int(src_rows[bi]))
                sc_o = float(fz_own_arr[bi])
                sc_f = float(fz_fs_arr[bi])
            else:
                hi, smi, _, _, _, sc_o, sc_f, _ = supp_records[r_i - n_base_p2]
                raw_ik = ik_arr[hi]
                vk = raw_ik.decode("ascii", "ignore")[:14] if isinstance(raw_ik, (bytes, np.bytes_)) else str(raw_ik)[:14]
                if vk and vk in seen_keys:
                    return False
            if not smi or has_synthetic_isotope_label(smi):
                return False
            with _PC_RDKIT_LOCK:
                v13 = canonicalize_smiles_to_ik14(smi) or vk
            if not v13 or v13 in seen_keys:
                return False
            seen_keys.add(v13)
            em = float(mass_arr[hi])
            ppm_s = (em - target_mass) / max(target_mass, 1.0) * 1e6
            raw_comb = float(all_fz[r_i])
            rel_fz = (raw_comb - best_pool_fz) if np.isfinite(best_pool_fz) else 1e6
            rel_z = float(rel_fz / p2_fz_sd) if np.isfinite(best_pool_fz) else 10.0
            s_val = float(s_gate[r_i])
            s_diff = float(s_val - best_pool_S) if best_pool_S > -1e5 else 10.0
            sr_val = float(s_rank[r_i])
            sr_diff = float(sr_val - best_pool_s_rank) if best_pool_s_rank > -1e5 else 10.0
            out.append(dict(
                v13_key=v13,
                smiles=smi,
                exact_mass=em,
                formula=all_forms[r_i],
                ppm_signed=float(ppm_s),
                ppm_err=abs(float(ppm_s)),
                pop=float(all_pop_clean[r_i]),
                pop_pure=float(all_pop_pure[r_i]),
                pop_clean=float(all_pop_clean[r_i]),
                pc_S=s_val,
                pc_S_diff=s_diff,
                pc_s_rank=sr_val,
                pc_s_rank_diff=sr_diff,
                pc_z_spec=float(z_spec[r_i]),
                pc_raw_fz=raw_comb,
                pc_rel_fz=float(rel_fz),
                pc_rel_z=rel_z,
                p2_fz_mu=float(p2_fz_mu),
                p2_fz_sd=float(p2_fz_sd),
                n_valid_window=int(len(v_idx)),
                pc_dark_rescue=int(is_dark_rescue),
                sc_own=sc_o,
                sc_fs=sc_f,
                tier=2,
                is_primary=1,
            ))
            return True

        for r_i in top_rel_list:
            _append_rel(r_i, is_dark_rescue=False)
            if len(out) >= n_pop_budget:
                break
        for r_i in dark_rel_list:
            if len(out) >= top_k:
                break
            _append_rel(r_i, is_dark_rescue=True)
        if len(out) < top_k:
            for r_i in top_rel_list:
                if len(out) >= top_k:
                    break
                _append_rel(r_i, is_dark_rescue=False)
        if npx_scorer is not None and float(w_npx_t2) > 0.0 and len(out) >= 2:
            out = apply_npx_t2_soft_rerank(out, npx_scorer, w_npx_t2=float(w_npx_t2))
        return out
