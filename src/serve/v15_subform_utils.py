"""MIST15 inference components from the V6 clean core.

The packaged helper includes the original V14 subgrid and layer definitions,
V15 assignment and encoder, and the MIT-licensed fp_clean_v1 RDKit schema.
It loads only in scoring workers.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from torch import nn
from torch.nn import functional as F

FP_DIM = FP_V1_DIM = 10407
M4K_DIM = 4096


ELEM12 = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Na", "K")
ELEM12_IDX = {el: i for i, el in enumerate(ELEM12)}
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

_PT = Chem.GetPeriodicTable()
ELEM12_MASS = np.array([_PT.GetMostCommonIsotopeMass(el) for el in ELEM12], dtype=np.float64)
ELECTRON_MASS = 0.00054858
MH_MASS = float(ELEM12_MASS[1])
MNA_MASS = float(ELEM12_MASS[10])
MK_MASS = float(ELEM12_MASS[11])

# RDBE = 1 + 0.5 * (2*C + N + P - H - F - Cl - Br - I)
RDBE_MULT12 = np.array([2.0, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)

ADDUCT14 = (
    "[M+H]+",        # 0
    "[M+Na]+",       # 1
    "[M+K]+",        # 2
    "[M-H2O+H]+",    # 3
    "[M+NH4]+",      # 4
    "[M]+",          # 5
    "[M-2H2O+H]+",   # 6
    "[M-H]-",        # 7
    "[M+Cl]-",       # 8
    "[M+CH2O2-H]-",  # 9
    "[M-H2O-H]-",    # 10
    "[M+C2H4O2-H]-", # 11
    "[M]-",          # 12
    "[M+Br]-",       # 13
)
ADDUCT14_OTHER = 14
N_ADDUCT15 = 15

DIMER_PACK_ADDUCT_IDS = frozenset({8, 9, 17, 21})

# clean_train_pack_v5 PACK_ADDUCT_ID_TO_STR -> ADDUCT14 id (-1 = skip dimer/unsupported)
PACK_ADDUCT_TO_A14 = {
    0: 0,    # [M+H]+
    1: 1,    # [M+Na]+
    2: 2,    # [M+K]+
    3: 4,    # [M+NH4]+
    4: 3,    # [M-H2O+H]+
    5: 6,    # [M-2H2O+H]+
    6: 5,    # [M]+
    7: 0,    # [M+2H]2+ fallback (excluded if possible)
    8: -1,   # [2M+H]+ dimer
    9: -1,   # [2M+Na]+ dimer
    10: 7,   # [M-H]-
    11: 9,   # [M+CH2O2-H]-
    12: 8,   # [M+Cl]-
    13: 11,  # [M+C2H4O2-H]-
    14: 10,  # [M-H2O-H]-
    15: 7,   # [M-CO2-H]- -> [M-H]- fallback
    16: 7,   # [M-2H]2-
    17: -1,  # [2M-H]- dimer
    19: 0,   # [M+C2H3N+H]+
    21: -1,  # [2M+CH2O2-H]- dimer
    22: 0,   # [M+H]+ (alt id)
    23: 7,   # [M-H]- (alt id)
}

STR_TO_A14 = {
    "[M+H]+": 0, "M+H": 0,
    "[M+Na]+": 1, "M+Na": 1,
    "[M+K]+": 2, "M+K": 2,
    "[M-H2O+H]+": 3, "[M+H-H2O]+": 3, "M+H-H2O": 3, "M-H2O+H": 3,
    "[M+NH4]+": 4, "[M+H3N+H]+": 4, "M+NH4": 4,
    "[M]+": 5, "M+": 5,
    "[M-2H2O+H]+": 6, "[M+H-2H2O]+": 6, "[M-H4O2+H]+": 6, "M-2H2O+H": 6,
    "[M-H]-": 7, "M-H": 7,
    "[M+Cl]-": 8, "M+Cl": 8,
    "[M+CH2O2-H]-": 9, "[M+FA-H]-": 9, "[M+HCOO]-": 9, "[M+HCOOH-H]-": 9,
    "[M-H2O-H]-": 10, "[M-H-H2O]-": 10,
    "[M+C2H4O2-H]-": 11, "[M+HAc-H]-": 11, "[M+Hac-H]-": 11, "[M+CH3COO]-": 11,
    "[M]-": 12, "M-": 12,
    "[M+Br]-": 13, "M+Br": 13,
}

# Precursor ion mass offset relative to neutral molecule mass
ADDUCT14_PREC_SHIFT = {
    0: MH_MASS - ELECTRON_MASS,
    1: MNA_MASS - ELECTRON_MASS,
    2: MK_MASS - ELECTRON_MASS,
    3: -ELEM12_MASS[3] - MH_MASS - ELECTRON_MASS,
    4: ELEM12_MASS[2] + 4.0 * MH_MASS - ELECTRON_MASS,
    5: -ELECTRON_MASS,
    6: -2.0 * ELEM12_MASS[3] - 3.0 * MH_MASS - ELECTRON_MASS,
    7: -MH_MASS + ELECTRON_MASS,
    8: ELEM12_MASS[7] + ELECTRON_MASS,
    9: ELEM12_MASS[0] + MH_MASS + 2.0 * ELEM12_MASS[3] + ELECTRON_MASS,
    10: -ELEM12_MASS[3] - 3.0 * MH_MASS + ELECTRON_MASS,
    11: 2.0 * ELEM12_MASS[0] + 3.0 * MH_MASS + 2.0 * ELEM12_MASS[3] + ELECTRON_MASS,
    12: ELECTRON_MASS,
    13: ELEM12_MASS[8] + ELECTRON_MASS,
}

# Per-adduct candidate fragment mass offsets applied to neutral subformulas F <= M:
# Neutral F <= M keeps root_form - frag_form nonnegative for every adduct.
ADDUCT14_FRAG_SHIFTS = {
    0: (MH_MASS - ELECTRON_MASS,),
    1: (MNA_MASS - ELECTRON_MASS, MH_MASS - ELECTRON_MASS),
    2: (MK_MASS - ELECTRON_MASS, MH_MASS - ELECTRON_MASS),
    3: (MH_MASS - ELECTRON_MASS,),
    4: (MH_MASS - ELECTRON_MASS,),
    5: (-ELECTRON_MASS, MH_MASS - ELECTRON_MASS),
    6: (MH_MASS - ELECTRON_MASS,),
    7: (-MH_MASS + ELECTRON_MASS, ELECTRON_MASS),
    8: (-MH_MASS + ELECTRON_MASS, ELEM12_MASS[7] + ELECTRON_MASS),
    9: (-MH_MASS + ELECTRON_MASS, ELECTRON_MASS),
    10: (-MH_MASS + ELECTRON_MASS,),
    11: (-MH_MASS + ELECTRON_MASS, ELECTRON_MASS),
    12: (ELECTRON_MASS, -MH_MASS + ELECTRON_MASS),
    13: (-MH_MASS + ELECTRON_MASS, ELEM12_MASS[8] + ELECTRON_MASS),
    14: (MH_MASS - ELECTRON_MASS, -MH_MASS + ELECTRON_MASS),
}


def map_adduct_to_a14(adduct_str: str | None = None, adduct_id: int | None = None, mode: int = 1, allow_dimer_fallback: bool = False) -> int:
    if adduct_str:
        s = str(adduct_str).replace(" ", "")
        if s in STR_TO_A14:
            return STR_TO_A14[s]
        if s.startswith("[2M") or s.startswith("2M"):
            if not allow_dimer_fallback:
                return -1
            return 0 if int(mode) == 1 else 7
    if adduct_id is not None:
        aid = int(adduct_id)
        if aid in DIMER_PACK_ADDUCT_IDS:
            if not allow_dimer_fallback:
                return -1
            return 0 if int(mode) == 1 else 7
        got = PACK_ADDUCT_TO_A14.get(aid, -2)
        if got >= 0:
            return got
    return 0 if int(mode) == 1 else 7


def parse_formula_elem12(formula: str) -> np.ndarray | None:
    v = np.zeros(12, dtype=np.int32)
    if not formula:
        return None
    s = str(formula).strip()
    # Strip charge suffix e.g. + or -
    s = re.sub(r"[+-]\d*$", "", s)
    matched_any = False
    for el, cnt in _ELEM_RE.findall(s):
        idx = ELEM12_IDX.get(el)
        if idx is None:
            return None
        c = int(cnt) if cnt else 1
        v[idx] += c
        matched_any = True
    if not matched_any:
        return None
    return np.clip(v, 0, 254).astype(np.uint8)


def elem10_to_elem12(e10: np.ndarray) -> np.ndarray:
    out = np.zeros(12, dtype=np.uint8)
    out[:10] = np.clip(e10, 0, 254).astype(np.uint8)
    return out


def generate_neutral_subformulas(elem12: np.ndarray, max_grid: int = 300_000) -> tuple[np.ndarray, np.ndarray]:
    """Generate sorted (sub_vecs[M, 12] uint8, sub_masses[M] float64) for any neutral molecule elem12."""
    e = np.asarray(elem12, dtype=np.int64)
    nz = np.flatnonzero(e > 0)
    if len(nz) == 0:
        return np.zeros((0, 12), dtype=np.uint8), np.zeros(0, dtype=np.float64)

    prod = 1
    overflow = False
    for idx in nz:
        prod *= int(e[idx]) + 1
        if prod > max_grid:
            overflow = True
            break

    if not overflow:
        grids = [np.arange(int(e[i]) + 1, dtype=np.uint8) for i in nz]
        mg = np.meshgrid(*grids, indexing="ij")
        sub = np.zeros((prod, 12), dtype=np.uint8)
        for idx, g in zip(nz, mg):
            sub[:, idx] = g.ravel()
    else:
        # Large NPs: union low-mass fragment subgrid + complementary bounded-loss subgrid
        cap_frag = np.array([16, 36, 5, 8, 1, 2, 3, 2, 1, 1, 1, 1], dtype=np.int64)
        ef = np.minimum(e, cap_frag)
        nz_f = np.flatnonzero(ef > 0)
        # Shrink cap slightly if still large
        while int(np.prod(ef[nz_f] + 1)) > 120_000 and ef[1] > 16:
            ef = np.maximum(0, np.minimum(ef, np.array([12, 26, 4, 6, 1, 1, 2, 1, 1, 1, 0, 0])))
            break
        pf = int(np.prod(ef[nz_f] + 1)) if len(nz_f) > 0 else 1
        if pf <= 180_000 and len(nz_f) > 0:
            mg_f = np.meshgrid(*[np.arange(int(ef[i]) + 1, dtype=np.uint8) for i in nz_f], indexing="ij")
            sub_f = np.zeros((pf, 12), dtype=np.uint8)
            for idx, g in zip(nz_f, mg_f):
                sub_f[:, idx] = g.ravel()
        else:
            sub_f = np.zeros((0, 12), dtype=np.uint8)

        # Complementary small-loss subgrid: F = e - loss
        cap_loss = np.array([10, 22, 3, 7, 1, 1, 2, 1, 1, 1, 0, 0], dtype=np.int64)
        el_max = np.minimum(e, cap_loss)
        nz_l = np.flatnonzero(el_max > 0)
        while len(nz_l) > 0 and int(np.prod(el_max[nz_l] + 1)) > 120_000:
            # Reduce largest count
            jmax = int(nz_l[np.argmax(el_max[nz_l])])
            el_max[jmax] = max(1, el_max[jmax] - 1)
        pl = int(np.prod(el_max[nz_l] + 1)) if len(nz_l) > 0 else 1
        if pl <= 150_000 and len(nz_l) > 0:
            mg_l = np.meshgrid(*[np.arange(int(el_max[i]) + 1, dtype=np.uint8) for i in nz_l], indexing="ij")
            losses = np.zeros((pl, 12), dtype=np.int16)
            for idx, g in zip(nz_l, mg_l):
                losses[:, idx] = g.ravel()
            sub_l = np.clip(e[None, :] - losses, 0, 254).astype(np.uint8)
        else:
            sub_l = e[None, :].astype(np.uint8)

        comb = np.vstack([sub_f, sub_l, e[None, :].astype(np.uint8)])
        # The fixed-size V12 view preserves trailing zero bytes during deduplication.
        comb = np.ascontiguousarray(comb)
        _, uniq_idx = np.unique(comb.view(np.dtype((np.void, 12))).ravel(), return_index=True)
        sub = comb[np.sort(uniq_idx)]

    sub_f = sub.astype(np.float64)
    rdbe = 1.0 + 0.5 * (sub_f @ RDBE_MULT12)
    mass = sub_f @ ELEM12_MASS
    ok = (rdbe >= -0.5) & (mass >= 12.0)
    sub = sub[ok]
    mass = mass[ok]
    ord_m = np.argsort(mass, kind="mergesort")
    return sub[ord_m], mass[ord_m]


MC_MASS = float(ELEM12_MASS[0])
MH_MASS = float(ELEM12_MASS[1])
HET_MASS = ELEM12_MASS[2:].astype(np.float64)
HET_RDBE = RDBE_MULT12[2:].astype(np.float64)


def _build_het_table(root_e12: np.ndarray, max_het: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build bounded heteroatom combination table (elems 2..11) for exact middle-mass peak solving."""
    he = np.asarray(root_e12[2:], dtype=np.int64).copy()
    nz = np.flatnonzero(he > 0)
    if len(nz) == 0:
        return np.zeros((1, 10), dtype=np.uint8), np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    # Shrink largest heteroatom count only if Cartesian product exceeds max_het
    while int(np.prod(he[nz] + 1)) > max_het:
        j = int(nz[np.argmax(he[nz])])
        if he[j] <= 1:
            break
        he[j] -= 1
    prod = int(np.prod(he[nz] + 1))
    if prod > max_het:
        # Rare extreme heteroatom count: keep top-3 most abundant heteroatoms
        top3 = nz[np.argsort(-he[nz])[:3]]
        he2 = np.zeros(10, dtype=np.int64)
        he2[top3] = np.minimum(he[top3], 15)
        he = he2
        nz = np.flatnonzero(he > 0)
        prod = int(np.prod(he[nz] + 1))
    grids = [np.arange(int(he[i]) + 1, dtype=np.uint8) for i in nz]
    mg = np.meshgrid(*grids, indexing="ij")
    tab = np.zeros((prod, 10), dtype=np.uint8)
    for idx, g in zip(nz, mg):
        tab[:, idx] = g.ravel()
    hm = tab.astype(np.float64) @ HET_MASS
    hr = tab.astype(np.float64) @ HET_RDBE
    return tab, hm, hr


def solve_peak_subformula_exact(
    target_mass: float,
    root_e12: np.ndarray,
    tol: float,
    het_tab: np.ndarray,
    het_mass: np.ndarray,
    het_rdbe: np.ndarray,
) -> tuple[np.ndarray | None, float]:
    """Find a subformula for one peak when the full grid exceeds the size limit."""
    max_c = int(root_e12[0])
    max_h = int(root_e12[1])
    rem = target_mass - het_mass  # [M_het]
    valid_h = (rem >= -0.01) & (rem <= max_c * MC_MASS + max_h * MH_MASS + tol + 0.01)
    if not valid_h.any():
        return None, 1e9

    h_idx = np.flatnonzero(valid_h)
    rem_v = rem[h_idx]
    rdbe_v = het_rdbe[h_idx]

    # For each heteroatom tuple, C ranges in [c_lo, c_hi]; check candidate C values vectorized
    # At fixed rem_v, max possible H is min(max_h, 2*C + 2 + het_rdbe_term); fast check around rem/12
    c_hi_all = np.minimum(max_c, np.floor((rem_v + tol) / MC_MASS).astype(np.int64))
    c_lo_all = np.maximum(0, np.ceil((rem_v - max_h * MH_MASS - tol) / MC_MASS).astype(np.int64))
    ok_range = c_hi_all >= c_lo_all
    if not ok_range.any():
        return None, 1e9

    best_err = tol + 1.0
    best_vec: np.ndarray | None = None

    # For each candidate carbon count, round the residual mass to a hydrogen count.
    max_span = int(np.max(c_hi_all[ok_range] - c_lo_all[ok_range]))
    h_idx_ok = h_idx[ok_range]
    rem_ok = rem_v[ok_range]
    rdbe_ok = rdbe_v[ok_range]
    c_lo_ok = c_lo_all[ok_range]
    c_hi_ok = c_hi_all[ok_range]

    for dc in range(max_span + 1):
        c_try = c_lo_ok + dc
        m_c = c_try <= c_hi_ok
        if not m_c.any():
            continue
        rem_h = rem_ok[m_c] - c_try[m_c] * MC_MASS
        h_try = np.rint(rem_h / MH_MASS).astype(np.int64)
        err = np.abs(rem_h - h_try * MH_MASS)
        good = (h_try >= 0) & (h_try <= max_h) & (err <= tol)
        if not good.any():
            continue
        c_g = c_try[m_c][good]
        h_g = h_try[good]
        rdbe_g = 1.0 + 0.5 * (2.0 * c_g - h_g + rdbe_ok[m_c][good])
        # Also require valid nitrogen/valence sanity & RDBE >= -0.5
        ok_r = (rdbe_g >= -0.5) & ((c_g + h_g) > 0)
        if not ok_r.any():
            continue
        err_r = err[good][ok_r]
        jmin = int(np.argmin(err_r))
        if float(err_r[jmin]) < best_err:
            best_err = float(err_r[jmin])
            orig_i = int(h_idx_ok[m_c][good][ok_r][jmin])
            vec = np.zeros(12, dtype=np.uint8)
            vec[0] = int(c_g[ok_r][jmin])
            vec[1] = int(h_g[ok_r][jmin])
            vec[2:] = het_tab[orig_i]
            best_vec = vec

    return best_vec, best_err


def prepare_formula_subgrid_v15(elem12: np.ndarray, max_grid: int = 300_000) -> dict[str, Any]:
    """Return cached lookup pack for a formula (handles both small exact grid & large NP exact peak solver)."""
    e = np.asarray(elem12, dtype=np.int64)
    nz = np.flatnonzero(e > 0)
    prod = 1
    overflow = False
    for idx in nz:
        prod *= int(e[idx]) + 1
        if prod > max_grid:
            overflow = True
            break
    sub_vecs, sub_masses = generate_neutral_subformulas(elem12, max_grid=max_grid)
    het_pack = _build_het_table(elem12) if overflow else None
    return {
        "sub_vecs": sub_vecs,
        "sub_masses": sub_masses,
        "overflow": overflow,
        "het_pack": het_pack,
    }


def assign_spectrum_subforms_v15(
    mz: np.ndarray,
    it: np.ndarray,
    prec_mz: float,
    root_elem12: np.ndarray,
    grid_pack: dict[str, Any],
    adduct14: int,
    *,
    max_tokens: int = 48,
    max_search_peaks: int = 72,
    ppm_tol: float = 20.0,
    min_da_tol: float = 0.005,
    max_unassigned: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Assign up to `max_tokens-1` tokens (exact subformula type=2 + unassigned fallback type=3) + slot-0 root (type=1).

    Returns fixed-size arrays of length `max_tokens`:
      forms[L, 12] uint8, ints[L] f32, types[L] uint8 (0=PAD,1=ROOT,2=FRAG,3=UNASSIGNED),
      ppms[L] f32, pk_mzs[L] f32, pk_nls[L] f32, n_valid int
    """
    forms = np.zeros((max_tokens, 12), dtype=np.uint8)
    ints = np.zeros(max_tokens, dtype=np.float32)
    types = np.zeros(max_tokens, dtype=np.uint8)
    ppms = np.zeros(max_tokens, dtype=np.float32)
    pk_mzs = np.zeros(max_tokens, dtype=np.float32)
    pk_nls = np.zeros(max_tokens, dtype=np.float32)

    root_mass = float(root_elem12.astype(np.float64) @ ELEM12_MASS)
    forms[0] = root_elem12
    ints[0] = 1.0
    types[0] = 1
    ppms[0] = 0.0
    pk_mzs[0] = root_mass
    pk_nls[0] = 0.0

    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    pmz = float(prec_mz) if math.isfinite(prec_mz) and prec_mz > 10.0 else 2500.0
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0) & (mz_a >= 12.0) & (mz_a <= pmz + 1.5)
    if not ok.any():
        return forms, ints, types, ppms, pk_mzs, pk_nls, 1

    mz_a, it_a = mz_a[ok], it_a[ok]
    max_it = float(it_a.max())
    if max_it <= 0.0:
        return forms, ints, types, ppms, pk_mzs, pk_nls, 1
    it_a = it_a / max_it
    ord_pk = np.lexsort((mz_a, -it_a))[:max_search_peaks]
    mz_s = mz_a[ord_pk]
    it_s = it_a[ord_pk]

    shifts = ADDUCT14_FRAG_SHIFTS.get(int(adduct14), ADDUCT14_FRAG_SHIFTS[14])
    sub_vecs = grid_pack["sub_vecs"]
    sub_masses = grid_pack["sub_masses"]
    n_sub = len(sub_masses)
    overflow = bool(grid_pack["overflow"])
    het_pack = grid_pack["het_pack"]

    frag_map: dict[bytes, tuple[np.ndarray, float, float, float, float]] = {}
    unassigned: list[tuple[float, float, float]] = []  # (pk_it, pk_mz, nl)
    root_key = root_elem12.tobytes()

    for pk_mz, pk_it in zip(mz_s, it_s):
        best_err = 1e9
        best_vec: np.ndarray | None = None
        best_ppm = 0.0
        best_targ = 0.0
        tol = max(min_da_tol, float(pk_mz) * ppm_tol * 1e-6)

        if n_sub > 0:
            for sh_i, sh in enumerate(shifts):
                targ = float(pk_mz) - float(sh)
                if targ < 11.5 or targ > root_mass + 0.5:
                    continue
                pos = int(np.searchsorted(sub_masses, targ))
                for cand_i in (pos - 1, pos):
                    if 0 <= cand_i < n_sub:
                        err = abs(float(sub_masses[cand_i]) - targ)
                        if err <= tol:
                            adj = err + 0.0005 * sh_i
                            if adj < best_err:
                                best_err = adj
                                best_vec = sub_vecs[cand_i]
                                best_ppm = (targ - float(sub_masses[cand_i])) / max(float(pk_mz), 50.0) * 1e6
                                best_targ = float(sub_masses[cand_i])

        # Try the exact solver when the bounded grid has no match.
        if best_vec is None and overflow and het_pack is not None:
            htab, hm, hr = het_pack
            for sh_i, sh in enumerate(shifts):
                targ = float(pk_mz) - float(sh)
                if targ < 11.5 or targ > root_mass + 0.5:
                    continue
                vec, err = solve_peak_subformula_exact(targ, root_elem12, tol, htab, hm, hr)
                if vec is not None:
                    adj = err + 0.0005 * sh_i
                    if adj < best_err:
                        best_err = adj
                        best_vec = vec
                        vm = float(vec.astype(np.float64) @ ELEM12_MASS)
                        best_ppm = (targ - vm) / max(float(pk_mz), 50.0) * 1e6
                        best_targ = vm

        if best_vec is not None:
            kb = best_vec.tobytes()
            if kb == root_key:
                continue
            prev = frag_map.get(kb)
            nl_val = max(0.0, root_mass - best_targ)
            if prev is None or float(pk_it) > prev[1]:
                frag_map[kb] = (best_vec, float(pk_it), float(best_ppm), float(pk_mz), float(nl_val))
        else:
            nl_est = max(0.0, root_mass - (float(pk_mz) - float(shifts[0])))
            unassigned.append((float(pk_it), float(pk_mz), float(nl_est)))

    # Fill assigned fragments first (descending intensity, deterministic tiebreak on bytes)
    items_f = sorted(frag_map.values(), key=lambda x: (-x[1], x[0].tobytes()))
    n_f_cap = max_tokens - 1
    # Keep up to six unassigned peaks when the assigned fragments nearly fill the slots.
    n_res_u = min(6, len(unassigned)) if len(items_f) >= (n_f_cap - 6) else min(max_unassigned, len(unassigned))
    n_take_f = min(len(items_f), n_f_cap - n_res_u)

    slot = 1
    for vec, pit, pppm, pmz_f, pnl_f in items_f[:n_take_f]:
        forms[slot] = vec
        ints[slot] = pit
        types[slot] = 2
        ppms[slot] = float(np.clip(pppm, -25.0, 25.0))
        pk_mzs[slot] = pmz_f
        pk_nls[slot] = pnl_f
        slot += 1

    # Fill remaining slots with the strongest unassigned peaks (type 3).
    unassigned.sort(key=lambda x: (-x[0], x[1]))
    n_take_u = min(len(unassigned), max_unassigned, max_tokens - slot)
    for pit, pmz_u, pnl_u in unassigned[:n_take_u]:
        ints[slot] = pit
        types[slot] = 3
        ppms[slot] = 0.0
        pk_mzs[slot] = pmz_u
        pk_nls[slot] = pnl_u
        slot += 1

    return forms, ints, types, ppms, pk_mzs, pk_nls, slot


class CleanFPv1Generator:
    """Thread/process-local RDKit `fp_clean_v1` (10,407-bit) generator."""

    def __init__(self) -> None:
        self._m1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024, includeChirality=False)
        self._m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
        self._m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False)
        self._fm2 = rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=1024,
            includeChirality=False,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        self._rdk = rdFingerprintGenerator.GetRDKitFPGenerator(minPath=1, maxPath=6, fpSize=2048)
        self._ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024, includeChirality=False)
        self._tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024, includeChirality=False)

    def featurize_mol_bits(self, mol: Chem.Mol | None) -> np.ndarray:
        """Return uint8[10407] binary array (0/1). Strips stereochemistry first for strict canonical invariance."""
        out = np.zeros(FP_DIM, dtype=np.uint8)
        if mol is None:
            return out
        m = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m)
        buf1k = np.zeros(1024, dtype=np.uint8)
        buf2k = np.zeros(2048, dtype=np.uint8)
        bufm = np.zeros(167, dtype=np.uint8)

        DataStructs.ConvertToNumpyArray(self._m1.GetFingerprint(m), buf1k)
        out[0:1024] = buf1k
        DataStructs.ConvertToNumpyArray(self._m2.GetFingerprint(m), buf2k)
        out[1024:3072] = buf2k
        DataStructs.ConvertToNumpyArray(self._m3.GetFingerprint(m), buf2k)
        out[3072:5120] = buf2k
        DataStructs.ConvertToNumpyArray(self._fm2.GetFingerprint(m), buf1k)
        out[5120:6144] = buf1k
        DataStructs.ConvertToNumpyArray(self._rdk.GetFingerprint(m), buf2k)
        out[6144:8192] = buf2k
        DataStructs.ConvertToNumpyArray(self._ap.GetFingerprint(m), buf1k)
        out[8192:9216] = buf1k
        DataStructs.ConvertToNumpyArray(self._tt.GetFingerprint(m), buf1k)
        out[9216:10240] = buf1k
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), bufm)
        out[10240:10407] = bufm
        return out

    def featurize_smiles_packed(self, smi: str) -> np.ndarray:
        m = Chem.MolFromSmiles(str(smi)) if smi else None
        return np.packbits(self.featurize_mol_bits(m))


def _make_bit_lut(bitorder: str, dev: torch.device) -> torch.Tensor:
    bytes_u8 = np.arange(256, dtype=np.uint8)[:, None]
    bits = np.unpackbits(bytes_u8, axis=1, bitorder=bitorder).astype(np.float32)
    return torch.from_numpy(bits).to(dev)


class PosCosEmbedder12(nn.Module):
    def __init__(self, n_elems: int = 12, num_funcs: int = 9):
        super().__init__()
        self.n_elems = n_elems
        self.num_funcs = num_funcs
        freqs = (0.5 ** np.linspace(1.0, 9.0, num_funcs)) * (2.0 * math.pi)
        args = np.arange(255, dtype=np.float32)[:, None] * freqs[None, :].astype(np.float32)
        mat = np.zeros((256, num_funcs), dtype=np.float32)
        mat[:255] = -np.cos(args) + 1.0
        self.register_buffer("mat", torch.from_numpy(mat), persistent=False)
        self.extra = nn.Parameter(torch.randn(num_funcs, dtype=torch.float32) * 0.5, requires_grad=False)

    @property
    def full_dim(self) -> int:
        return self.n_elems * self.num_funcs

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            c = counts.long().clamp(0, 255)
            tbl = torch.cat([self.mat[:255], self.extra.unsqueeze(0)], dim=0)
            return tbl[c].flatten(-2)


def _subset_formula_differences(form_diffs: torch.Tensor) -> torch.Tensor:
    same_sign = torch.all(form_diffs >= 0, dim=-1) | torch.all(form_diffs <= 0, dim=-1)
    return torch.where(same_sign.unsqueeze(-1), form_diffs.abs(), torch.zeros_like(form_diffs))


class PairwiseSubformLayer(nn.Module):
    def __init__(self, d_model: int = 768, n_heads: int = 12, dim_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.bias_u = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.bias_v = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pair_feats: torch.Tensor, key_pad_mask: torch.Tensor) -> torch.Tensor:
        b, length, _ = x.shape
        h_in = self.ln1(x)
        q, k, v = self.qkv(h_in).view(b, length, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.permute(0, 2, 1, 3) / math.sqrt(self.head_dim)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        q1 = q + self.bias_u[None, :, None, :].to(q.dtype)
        q2 = q + self.bias_v[None, :, None, :].to(q.dtype)
        a_c = torch.matmul(q1, k.transpose(-2, -1))
        b_d = torch.matmul(pair_feats.to(q.dtype), q2.unsqueeze(-1)).squeeze(-1)
        attn = (a_c + b_d).float().masked_fill(key_pad_mask[:, None, None, :], -1e4)
        attn = self.drop(F.softmax(attn, dim=-1)).to(v.dtype)
        ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(b, length, self.d_model)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class FPGrowingModule(nn.Module):
    def __init__(self, hidden_dim: int = 768, final_dim: int = 4096, num_splits: int = 4):
        super().__init__()
        dims = [int(math.ceil(final_dim / (2 ** k))) for k in range(num_splits + 1)][::-1]
        self.output_dims = dims
        self.initial_predict = nn.Sequential(nn.Linear(hidden_dim, dims[0]), nn.Sigmoid())
        self.predict_bricks = nn.ModuleList([nn.Sequential(nn.Linear(dims[i], dims[i + 1]), nn.Sigmoid()) for i in range(len(dims) - 1)])
        self.gate_bricks = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, dims[i + 1]), nn.Sigmoid()) for i in range(len(dims) - 1)])

    def forward(self, hidden: torch.Tensor) -> list[torch.Tensor]:
        cur = self.initial_predict(hidden)
        outs = [cur]
        for pb, gb in zip(self.predict_bricks, self.gate_bricks):
            cur = gb(hidden) * pb(cur)
            outs.append(cur)
        return outs


class ContinuousMassFourier(nn.Module):
    def __init__(self, n_freqs: int = 16):
        super().__init__()
        freqs = (2.0 ** np.linspace(-7.0, 2.0, n_freqs)).astype(np.float32) * (2.0 * math.pi)
        self.register_buffer("freqs", torch.from_numpy(freqs), persistent=False)
        self.out_dim = 4 * n_freqs + 2

    def forward(self, mz: torch.Tensor, nl: torch.Tensor) -> torch.Tensor:
        mz_c = mz.float().clamp(0.0, 2500.0)
        nl_c = nl.float().clamp(0.0, 2500.0)
        a_mz = mz_c.unsqueeze(-1) * self.freqs[None, None, :]
        a_nl = nl_c.unsqueeze(-1) * self.freqs[None, None, :]
        return torch.cat([
            torch.sin(a_mz), torch.cos(a_mz),
            torch.sin(a_nl), torch.cos(a_nl),
            torch.log1p(mz_c).unsqueeze(-1) / 8.0,
            torch.log1p(nl_c).unsqueeze(-1) / 8.0,
        ], dim=-1)


class CleanMISTHardIsoV15(nn.Module):
    def __init__(self, d_model: int = 768, n_layers: int = 6, n_heads: int = 12, emb_dim: int = 512, dropout: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_adduct15 = N_ADDUCT15
        self.form_emb = PosCosEmbedder12(n_elems=12, num_funcs=9)
        self.mass_emb = ContinuousMassFourier(n_freqs=16)
        fdim = self.form_emb.full_dim
        mdim = self.mass_emb.out_dim

        in_dim = fdim * 2 + mdim + 4 + 3 + N_ADDUCT15 + 2 + 8 + 1
        self.peak_mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(fdim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.layers = nn.ModuleList([
            PairwiseSubformLayer(d_model=d_model, n_heads=n_heads, dim_ff=2048, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.pool_norm = nn.LayerNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)

        self.m4k_decoder = FPGrowingModule(hidden_dim=d_model, final_dim=M4K_DIM, num_splits=4)
        self.fpv1_head = nn.Sequential(
            nn.Linear(d_model, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, FP_V1_DIM),
        )
        self.spec_proj = nn.Sequential(
            nn.Linear(d_model, 768),
            nn.GELU(),
            nn.Linear(768, emb_dim),
        )
        self.mol_tower = nn.Sequential(
            nn.Linear(M4K_DIM + FP_V1_DIM + 12, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 768),
            nn.GELU(),
            nn.Linear(768, emb_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.iso_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.fp_rank_scale_m4 = nn.Parameter(torch.tensor(math.log(0.15)))
        self.fp_rank_scale_v1 = nn.Parameter(torch.tensor(math.log(0.08)))

    def encode_spectra_hidden(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        p_forms = batch["peak_forms"]
        p_ints = batch["peak_ints"]
        p_types = batch["peak_types"]
        p_ppm = batch["peak_ppm"]
        p_mz = batch["peak_mz"]
        p_nl = batch["peak_nl"]
        b, length, _ = p_forms.shape

        root_f = p_forms[:, 0:1, :].int()
        is_assigned = (p_types == 1) | (p_types == 2)
        diffs_root = torch.where(is_assigned.unsqueeze(-1), (root_f - p_forms.int()).clamp(0, 255), torch.zeros_like(p_forms.int()))
        f_vec = self.form_emb(p_forms) * is_assigned.unsqueeze(-1).float()
        l_vec = self.form_emb(diffs_root) * is_assigned.unsqueeze(-1).float()
        m_vec = self.mass_emb(p_mz, p_nl)

        oh_type = F.one_hot(p_types.long().clamp(0, 3), 4).float()
        inten_f = torch.stack([p_ints.float(), torch.log1p(p_ints.float().clamp_min(0.0)), p_ppm.float() / 20.0], dim=-1)
        oh_add = F.one_hot(batch["adduct14"].long().clamp(0, self.n_adduct15 - 1), self.n_adduct15).float()
        oh_mode = F.one_hot(batch["mode"].long().clamp(0, 1), 2).float()
        oh_inst = F.one_hot(batch["inst_id"].long().clamp(0, 7), 8).float()
        ce_f = (batch["ce_ev"].float().clamp(-1.0, 150.0) / 50.0).unsqueeze(-1)
        cond = torch.cat([oh_add, oh_mode, oh_inst, ce_f], dim=-1)[:, None, :].expand(b, length, -1)

        x_in = torch.cat([f_vec, l_vec, m_vec, oh_type, inten_f, cond], dim=-1)
        x = self.peak_mlp(x_in)

        both_ass = is_assigned[:, :, None] & is_assigned[:, None, :]
        raw_diffs = _subset_formula_differences(p_forms[:, :, None, :].int() - p_forms[:, None, :, :].int()).clamp(0, 254)
        pair_diffs = torch.where(both_ass.unsqueeze(-1), raw_diffs, torch.zeros_like(raw_diffs))
        pair_f = self.pair_mlp(self.form_emb(pair_diffs)) * both_ass.unsqueeze(-1).to(x.dtype)
        pair_f = pair_f.view(b, length, length, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4)

        pad_mask = p_types == 0
        for layer in self.layers:
            x = layer(x, pair_f, pad_mask)

        h_root = x[:, 0].float()
        valid_pk = (p_types == 2) | (p_types == 3)
        att_lg = self.pool_gate(x).squeeze(-1).float() + torch.log(p_ints.float().clamp_min(1e-4))
        att_lg = att_lg.masked_fill(~valid_pk, -1e4)
        att_w = F.softmax(att_lg, dim=-1) * valid_pk.float()
        att_w = att_w / att_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        h_frag = (x.float() * att_w.unsqueeze(-1)).sum(dim=1)
        return self.pool_norm(h_root + 0.50 * h_frag)

    def decode_from_hidden(self, h0: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            m4k_probs = self.m4k_decoder(h0.float())
        fpv1_logits = self.fpv1_head(h0)
        spec_emb = F.normalize(self.spec_proj(h0).float(), dim=-1)
        return spec_emb, m4k_probs, fpv1_logits

    def encode_mols(self, m4k_bits: torch.Tensor, fpv1_bits: torch.Tensor, elem12: torch.Tensor) -> torch.Tensor:
        e_feat = torch.log1p(elem12.float().clamp_min(0.0))
        x = torch.cat([m4k_bits.float(), fpv1_bits.float(), e_feat], dim=-1)
        return F.normalize(self.mol_tower(x).float(), dim=-1)
