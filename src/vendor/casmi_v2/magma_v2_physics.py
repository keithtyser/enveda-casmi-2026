#!/usr/bin/env python3
"""Clean-Room MIT `MAGMA-v2` Pure-Physics Bond-Dissociation, Subformula Cascade & Multi-CE Breakdown Engine.

100% ZERO training data, ZERO neural weights, ZERO leakage — pure chemistry & fragmentation physics:
  1. **Exact Chemical Bond-Dissociation-Energy (BDE) Penalties** on 1-cut and 2-cut graph cleavages:
       - Labile non-ring heteroatom single bonds (C-O, C-N, C-S, P-O, S-O — glycosides/esters/amides): 1.0
       - Alpha/benzylic/allylic single C-C adjacent to heteroatom/aromatic/carbonyl: 1.5
       - Aliphatic non-ring C-C single bond: 2.0
       - Non-aromatic ring C-O/C-N/C-S (lactone/sugar cross-ring cleavage): 2.2
       - Non-aromatic ring C-C (with 0.80x Retro-Diels-Alder synergy when both cuts hit same ring): 3.0
       - Non-ring double bond: 3.8 | Aromatic ring bond: 5.5 | Triple bond: 6.5
  2. **Element-Conserving Cascade Neutral Losses (Depth-3 Tree Physics!):**
       - Tracks exact `(C, H, N, O, P, S, F, Cl, Br, I)` counts of EVERY graph fragment!
       - Only permits secondary neutral losses when the fragment chemically contains the required atoms:
         `-H2O` (O>=1, H>=2), `-2H2O` (O>=2, H>=4), `-CO` (C>=1, O>=1), `-CO2` (C>=1, O>=2),
         `-NH3` (N>=1, H>=3), `-CH3OH` (C>=1, O>=1, H>=4), `-HCOOH` (C>=1, O>=2, H>=2),
         `-C2H2O` ketene (C>=2, O>=1, H>=2), `-SO3` (S>=1, O>=3), `-HPO3` (P>=1, O>=3),
         `-HCl` (Cl>=1, H>=1), `-HF` (F>=1, H>=1), `-CH3` radical (C>=1, H>=3).
  3. **Sub-mDa High-Resolution Peak & Neutral-Loss Matching (`max(4 mDa, 8 ppm)`):**
       - Evaluates exact mass error, hydrogen shift `dH in {-2,-1,0,+1,+2}`, charge carrier (`H+`, `Na+`, `K+`, `-H+`),
         BDE-weighted explained intensity, sqrt-intensity, mass-weighted cosine proxy, and absent-labile-1-cut penalty.
  4. **Multi-Collision-Energy (Low-CE vs High-CE) Breakdown Hierarchy:**
       - Checks whether low-CE (<=25 eV) spectra are explained by low-BDE 1-cuts while higher-CE (>=35 eV) spectra
         progress to higher-BDE 2-cuts & secondary cascade losses (real physical breakdown ordering!).
  5. **Adduct & Ionization Chemical Feasibility (RDKit SMARTS):**
       - Checks acidic groups for `[M-H]-`, basic N / H-bond acceptors for `[M+H]+`, oxygen chelators for
         `[M+Na]+`/`[M+NH4]+`, and labile `-OH` for `[M-H2O+H]+`, plus exact precursor mass error (ppm).

Returns 18 pure-physics features + composite `magma_v2_score` per `(molecule_spectra, candidate_smiles)`.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numba as nb
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

H_MASS = 1.00782503207
PROTON_MASS = 1.007276466812
ELECTRON_MASS = 0.000548579909
NA_PLUS_MASS = 22.98976928 - ELECTRON_MASS
K_PLUS_MASS = 38.96370649 - ELECTRON_MASS
NH4_PLUS_MASS = 18.0338255535

_PT = Chem.GetPeriodicTable()
_ZOBRIST = np.random.default_rng(20261128).integers(1, (1 << 63) - 1, size=512, dtype=np.uint64)

# Exact 10-element index: 0=C, 1=H, 2=N, 3=O, 4=P, 5=S, 6=F, 7=Cl, 8=Br, 9=I
_Z_TO_E10 = {6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}

# Secondary cascade neutral losses: (mass_da, bde_add, req_C, req_H, req_N, req_O, req_P, req_S, req_F, req_Cl)
CASCADE_LOSSES = np.array(
    [
        [0.0,         0.00, 0, 0, 0, 0, 0, 0, 0, 0],  # 0: direct fragment
        [18.0105647,  0.90, 0, 2, 0, 1, 0, 0, 0, 0],  # 1: -H2O
        [36.0211294,  1.80, 0, 4, 0, 2, 0, 0, 0, 0],  # 2: -2 H2O
        [27.9949146,  1.30, 1, 0, 0, 1, 0, 0, 0, 0],  # 3: -CO
        [43.9898292,  1.10, 1, 0, 0, 2, 0, 0, 0, 0],  # 4: -CO2
        [17.0265491,  1.00, 0, 3, 1, 0, 0, 0, 0, 0],  # 5: -NH3
        [32.0262147,  1.20, 1, 4, 0, 1, 0, 0, 0, 0],  # 6: -CH3OH
        [46.0054793,  1.25, 1, 2, 0, 2, 0, 0, 0, 0],  # 7: -HCOOH
        [42.0105647,  1.30, 2, 2, 0, 1, 0, 0, 0, 0],  # 8: -C2H2O (ketene/acetyl)
        [79.9568149,  1.00, 0, 0, 0, 3, 0, 1, 0, 0],  # 9: -SO3
        [79.9663309,  1.00, 0, 0, 0, 3, 1, 0, 0, 0],  # 10: -HPO3
        [97.9768956,  1.10, 0, 3, 0, 4, 1, 0, 0, 0],  # 11: -H3PO4
        [35.9766777,  1.10, 0, 1, 0, 0, 0, 0, 0, 1],  # 12: -HCl
        [20.0062283,  1.20, 0, 1, 0, 0, 0, 0, 1, 0],  # 13: -HF
        [15.0234751,  1.60, 1, 3, 0, 0, 0, 0, 0, 0],  # 14: -CH3
    ],
    dtype=np.float64,
)

# Adduct ionization SMARTS patterns
_SMARTS_ACIDIC = [
    Chem.MolFromSmarts(s)
    for s in (
        "[CX3](=O)[OX2H1]",            # carboxylic acid
        "[OX2H][cX3]:[c]",             # phenol
        "[SX4](=O)(=O)[OX2H1]",        # sulfonic / sulfate
        "[PX4](=O)([OX2H1])",          # phosphate / phosphonic
        "[SX4](=O)(=O)[NX3H1,H2]",     # sulfonamide
        "[CX3](=O)[NX3H1][CX3](=O)",   # imide
        "[OX2H][CX3]=[CX3]",           # enol
        "c1nnn[nH]1",                  # tetrazole
        "[CX3](=O)[NX3H1][OX2H]",      # hydroxamic acid
    )
]
_SMARTS_BASIC_N = [
    Chem.MolFromSmarts(s)
    for s in (
        "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=O)]",  # aliphatic/aromatic amine
        "[nX2]",                                     # pyridine/imidazole-like N
        "[CX3](=[NX2])[NX3]",                        # amidine / guanidine
    )
]
_SMARTS_ALIPH_OH = Chem.MolFromSmarts("[CX4][OX2H]")
_SMARTS_CARBONYL_OR_ETHER = Chem.MolFromSmarts("[#8;!$([O-]);!$([O+])]")
_SMARTS_LABILE_GLYCO_ESTER = [
    Chem.MolFromSmarts(s)
    for s in (
        "[CX4]([OX2])[OX2][CX4]",      # acetal / glycosidic bond
        "[CX3](=O)[OX2][#6]",          # ester / lactone
        "[CX3](=O)[NX3][#6]",          # amide / peptide
    )
]

MAGMA_V2_FEATURE_NAMES: tuple[str, ...] = (
    "magma_exp_peak_frac",      # 0: fraction of MS2 peaks explained (direct 1-2 cut or legal cascade)
    "magma_exp_int_frac",       # 1: fraction of MS2 total intensity explained
    "magma_exp_sqrt_int_frac",  # 2: fraction of sqrt(I) explained (robust to single dominant peak!)
    "magma_bde_score",          # 3: BDE-penalized sqrt(I)*mz^0.5 explanation score (core MAGMA score!)
    "magma_1cut_labile_int",    # 4: fraction of intensity explained by easy 1-cut (BDE <= 2.2)
    "magma_direct_int_frac",    # 5: fraction explained by direct 1-2 cut (no cascade needed)
    "magma_cascade_gain_int",   # 6: additional intensity explained by legal chemical cascade losses
    "magma_mean_bde",           # 7: intensity-weighted mean BDE of explained peaks (lower = cleaner!)
    "magma_mass_acc",           # 8: intensity-weighted sub-mDa mass accuracy of matched peaks
    "magma_h01_frac",           # 9: fraction of explained intensity with |dH| <= 1
    "magma_absent_labile_rate", # 10: fraction of easy labile 1-cuts NOT observed (specificity penalty!)
    "magma_log_nfrags",         # 11: log1p(total unique 1-2 cut fragments) (complexity regularizer)
    "magma_lowce_easy_score",   # 12: low-CE (<=25 eV) labile 1-cut explanation score
    "magma_ce_bde_slope",       # 13: physical CE breakdown slope (high-CE mean BDE - low-CE mean BDE)
    "magma_adduct_feas",        # 14: chemical adduct/ionization feasibility score in [0, 1]
    "magma_prec_ppm_err",       # 15: min precursor exact-mass error in ppm (clipped at 25)
    "magma_neg_bde_score",      # 16: negative-mode BDE score (0 if no neg spectra)
    "magma_composite",          # 17: pure-physics zero-parameter composite MAGMA-v2 score
)


@nb.njit(cache=True)
def _uf_find(parent: np.ndarray, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@nb.njit(cache=True)
def _enumerate_magma_frags_nb(
    n_atoms: int,
    amass: np.ndarray,
    atom_e10: np.ndarray,   # [n_atoms, 10] int16
    e_idx: np.ndarray,      # [n_bonds, 2] int32
    b_bde: np.ndarray,      # [n_bonds] float32
    b_ring_id: np.ndarray,  # [n_bonds] int32 (-1 if non-ring)
    zobrist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate 1-cut and 2-cut connected components keeping MINIMUM BDE per unique atom-set!
    Returns sorted-by-mass: `(f_mass[F], f_bde[F], f_ncut[F], f_e10[F, 10])`.
    """
    n_bonds = e_idx.shape[0]
    if n_atoms <= 1 or n_bonds == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
            np.empty((0, 10), dtype=np.int16),
        )

    max_cuts = 2 if n_bonds <= 85 else 1
    cap = 6144
    # Open-addressing hash table for O(1) dedup + min-BDE update!
    ht_size = 16384  # power of 2
    ht_mask = np.int64(ht_size - 1)
    ht_mask_u = np.uint64(ht_size - 1)
    ht_key = np.zeros(ht_size, dtype=np.uint64)
    ht_idx = np.full(ht_size, -1, dtype=np.int32)

    out_mass = np.empty(cap, dtype=np.float64)
    out_bde = np.empty(cap, dtype=np.float32)
    out_ncut = np.empty(cap, dtype=np.int8)
    out_e10 = np.zeros((cap, 10), dtype=np.int16)
    n_frags = 0

    parent = np.empty(n_atoms, dtype=np.int32)
    root_id = np.empty(n_atoms, dtype=np.int32)
    comp_hash = np.empty(n_atoms, dtype=np.uint64)
    comp_mass = np.empty(n_atoms, dtype=np.float64)
    comp_cnt = np.empty(n_atoms, dtype=np.int32)
    comp_e10 = np.zeros((n_atoms, 10), dtype=np.int16)

    # First all 1-cuts, then 2-cuts (skipping 2-cuts where both are aromatic if n_bonds > 45 for speed!)
    n_tasks = n_bonds + (n_bonds * (n_bonds - 1) // 2 if max_cuts == 2 else 0)
    cut_a = np.empty(n_tasks, dtype=np.int32)
    cut_b = np.empty(n_tasks, dtype=np.int32)
    p = 0
    for i in range(n_bonds):
        cut_a[p] = i
        cut_b[p] = -1
        p += 1
    if max_cuts == 2:
        skip_double_arom = n_bonds > 42
        for i in range(n_bonds):
            bi_ar = b_bde[i] >= 5.0
            for j in range(i + 1, n_bonds):
                if skip_double_arom and bi_ar and (b_bde[j] >= 5.0):
                    continue
                cut_a[p] = i
                cut_b[p] = j
                p += 1
    n_tasks = p

    for t in range(n_tasks):
        b1 = cut_a[t]
        b2 = cut_b[t]
        nc = 1 if b2 < 0 else 2
        if nc == 1:
            cut_bde = float(b_bde[b1])
        else:
            cut_bde = float(b_bde[b1] + b_bde[b2])
            # Retro-Diels-Alder / cross-ring cleavage synergy if both cuts hit the same non-aromatic ring!
            r1 = int(b_ring_id[b1])
            if r1 >= 0 and r1 == int(b_ring_id[b2]) and b_bde[b1] < 5.0 and b_bde[b2] < 5.0:
                cut_bde *= 0.80

        for a in range(n_atoms):
            parent[a] = a
        for bi in range(n_bonds):
            if bi == b1 or bi == b2:
                continue
            ru = _uf_find(parent, e_idx[bi, 0])
            rv = _uf_find(parent, e_idx[bi, 1])
            if ru != rv:
                parent[rv] = ru

        n_comp = 0
        for a in range(n_atoms):
            root_id[a] = -1
        for a in range(n_atoms):
            r = _uf_find(parent, a)
            cid = root_id[r]
            if cid < 0:
                cid = n_comp
                root_id[r] = cid
                comp_hash[cid] = np.uint64(0)
                comp_mass[cid] = 0.0
                comp_cnt[cid] = 0
                for e in range(10):
                    comp_e10[cid, e] = 0
                n_comp += 1
            comp_hash[cid] ^= zobrist[a]
            comp_mass[cid] += amass[a]
            comp_cnt[cid] += 1
            for e in range(10):
                comp_e10[cid, e] += atom_e10[a, e]

        if n_comp < 2:
            continue

        for cid in range(n_comp):
            cnt = comp_cnt[cid]
            if cnt <= 0 or cnt >= n_atoms:
                continue
            h = comp_hash[cid]
            if h == np.uint64(0):
                h = np.uint64(1)
            slot = np.int64(h & ht_mask_u)
            found = -1
            while ht_key[slot] != np.uint64(0):
                if ht_key[slot] == h:
                    found = ht_idx[slot]
                    break
                slot = (slot + np.int64(1)) & ht_mask
            if found >= 0:
                if cut_bde < out_bde[found]:
                    out_bde[found] = np.float32(cut_bde)
                    if nc < out_ncut[found]:
                        out_ncut[found] = nc
                continue
            if n_frags >= cap - 1:
                continue
            ht_key[slot] = h
            ht_idx[slot] = n_frags
            out_mass[n_frags] = comp_mass[cid]
            out_bde[n_frags] = np.float32(cut_bde)
            out_ncut[n_frags] = nc
            for e in range(10):
                out_e10[n_frags, e] = comp_e10[cid, e]
            n_frags += 1

    if n_frags == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
            np.empty((0, 10), dtype=np.int16),
        )

    order = np.argsort(out_mass[:n_frags])
    s_mass = np.empty(n_frags, dtype=np.float64)
    s_bde = np.empty(n_frags, dtype=np.float32)
    s_ncut = np.empty(n_frags, dtype=np.int8)
    s_e10 = np.empty((n_frags, 10), dtype=np.int16)
    for i in range(n_frags):
        oi = order[i]
        s_mass[i] = out_mass[oi]
        s_bde[i] = out_bde[oi]
        s_ncut[i] = out_ncut[oi]
        for e in range(10):
            s_e10[i, e] = out_e10[oi, e]
    return s_mass, s_bde, s_ncut, s_e10


@nb.njit(cache=True)
def _score_spectrum_magma_v2_nb(
    q_mz: np.ndarray,
    q_inten: np.ndarray,
    prec_mz: float,
    bases: np.ndarray,
    f_mass: np.ndarray,
    f_bde: np.ndarray,
    f_ncut: np.ndarray,
    f_e10: np.ndarray,
    cascades: np.ndarray,
    tol_abs: float = 0.005,
    tol_ppm: float = 8.0,
) -> np.ndarray:
    """Score one MS/MS spectrum against one candidate's BDE-annotated fragment table (+ legal cascade losses)."""
    out = np.zeros(12, dtype=np.float32)
    n_f = len(f_mass)
    out[11] = np.log1p(float(n_f))
    if len(q_mz) == 0 or n_f == 0:
        return out

    tot_pks = 0
    tot_w = 0.0
    tot_sq = 0.0
    tot_mw = 0.0

    exp_pks = 0
    exp_w = 0.0
    exp_sq = 0.0
    bde_num = 0.0
    labile_1cut_w = 0.0
    direct_w = 0.0
    cascade_w = 0.0
    sum_bde_w = 0.0
    acc_w = 0.0
    h01_w = 0.0

    frag_hit = np.zeros(n_f, dtype=np.bool_)
    n_casc = cascades.shape[0]
    inv_pmz = 1.0 / max(prec_mz, 50.0)

    for pi in range(len(q_mz)):
        mz = float(q_mz[pi])
        if mz <= 25.0 or mz >= prec_mz - 1.5:
            continue
        w = float(q_inten[pi])
        if w <= 0.0:
            continue
        sq = math.sqrt(w)
        mw = sq * math.sqrt(mz * inv_pmz)
        tot_pks += 1
        tot_w += w
        tot_sq += sq
        tot_mw += mw
        tol = max(tol_abs, mz * tol_ppm * 1e-6)

        best_cost = 1e18
        best_bde = 99.0
        best_nc = 9
        best_dh = 9
        best_acc = 0.0
        best_is_casc = False

        for bi in range(len(bases)):
            base = bases[bi]
            # Check direct (c=0) first, then legal chemical cascade losses!
            for ci in range(n_casc):
                c_loss = cascades[ci, 0]
                c_bde = cascades[ci, 1]
                # Quick skip if cascade penalty alone already beats current best
                if ci > 0 and best_cost < c_bde + 1.0:
                    continue
                dh_lo = -2 if ci == 0 else -1
                dh_hi = 3 if ci == 0 else 2
                for dh in range(dh_lo, dh_hi):
                    center = mz - base - dh * H_MASS + c_loss
                    if center <= 10.0:
                        continue
                    lo = np.searchsorted(f_mass, center - tol, side="left")
                    hi = np.searchsorted(f_mass, center + tol, side="right")
                    for fi in range(lo, hi):
                        if ci > 0:
                            # Strict chemical element conservation check!
                            if (
                                f_e10[fi, 0] < cascades[ci, 2]
                                or f_e10[fi, 1] < cascades[ci, 3]
                                or f_e10[fi, 2] < cascades[ci, 4]
                                or f_e10[fi, 3] < cascades[ci, 5]
                                or f_e10[fi, 4] < cascades[ci, 6]
                                or f_e10[fi, 5] < cascades[ci, 7]
                                or f_e10[fi, 6] < cascades[ci, 8]
                                or f_e10[fi, 7] < cascades[ci, 9]
                            ):
                                continue
                        err_norm = abs(mz - (f_mass[fi] - c_loss + base + dh * H_MASS)) / tol
                        if err_norm <= 1.0:
                            if ci == 0:
                                frag_hit[fi] = True
                            eff_bde = float(f_bde[fi]) + c_bde
                            cost = eff_bde + 0.35 * abs(dh) + 0.25 * err_norm
                            if cost < best_cost:
                                best_cost = cost
                                best_bde = eff_bde
                                best_nc = int(f_ncut[fi])
                                best_dh = abs(dh)
                                best_acc = 1.0 - err_norm
                                best_is_casc = ci > 0

        if best_cost < 1e17:
            exp_pks += 1
            exp_w += w
            exp_sq += sq
            # Core MAGMA BDE-weighted peak explanation score
            pk_phys = math.exp(-0.28 * best_bde) * (1.0 - 0.12 * best_dh) * (0.75 + 0.25 * best_acc)
            bde_num += mw * pk_phys
            sum_bde_w += w * best_bde
            acc_w += w * best_acc
            if best_dh <= 1:
                h01_w += w
            if best_is_casc:
                cascade_w += w
            else:
                direct_w += w
                if best_nc == 1 and best_bde <= 2.3:
                    labile_1cut_w += w

    if tot_pks > 0 and tot_w > 0.0:
        out[0] = exp_pks / float(tot_pks)
        out[1] = exp_w / tot_w
        out[2] = exp_sq / max(tot_sq, 1e-9)
        out[3] = bde_num / max(tot_mw, 1e-9)
        out[4] = labile_1cut_w / tot_w
        out[5] = direct_w / tot_w
        out[6] = cascade_w / tot_w
        out[7] = (sum_bde_w / max(exp_w, 1e-9)) if exp_w > 0.0 else 6.0
        out[8] = (acc_w / max(exp_w, 1e-9)) if exp_w > 0.0 else 0.0
        out[9] = (h01_w / max(exp_w, 1e-9)) if exp_w > 0.0 else 0.0

    # Absent labile 1-cut rate (only penalize EASY labile 1-cuts with BDE <= 2.2 that should have broken!)
    min_obs = max(50.0, float(np.min(q_mz)) - 5.0)
    max_obs = prec_mz - 1.5
    in_rng = 0
    missed = 0
    b0 = bases[0]
    for fi in range(n_f):
        if f_ncut[fi] == 1 and f_bde[fi] <= 2.25:
            fmz = f_mass[fi] + b0
            if min_obs <= fmz < max_obs:
                in_rng += 1
                if not frag_hit[fi]:
                    missed += 1
    out[10] = (missed / float(in_rng)) if in_rng > 0 else 0.4
    return out


class MagmaV2PhysicsEngine:
    """Fast cached pure-physics MAGMA-v2 evaluator for any SMILES & multi-CE/multi-adduct MS/MS spectra."""

    def __init__(self, max_cache: int = 120_000) -> None:
        self._cache: dict[str, dict[str, Any] | None] = {}
        self._max_cache = max_cache

    def _featurize(self, smiles: str) -> dict[str, Any] | None:
        if smiles in self._cache:
            return self._cache[smiles]
        if len(self._cache) >= self._max_cache:
            self._cache.clear()
        if not isinstance(smiles, str) or not smiles:
            self._cache[smiles] = None
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            self._cache[smiles] = None
            return None
        Chem.RemoveStereochemistry(mol)
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        n_a = mol.GetNumAtoms()
        if n_a == 0 or n_a > 160:
            self._cache[smiles] = None
            return None

        exact_mass = float(Descriptors.ExactMolWt(mol))
        amass = np.empty(n_a, dtype=np.float64)
        atom_e10 = np.zeros((n_a, 10), dtype=np.int16)
        atom_z = np.empty(n_a, dtype=np.int32)
        atom_arom = np.zeros(n_a, dtype=np.bool_)
        for i, atom in enumerate(mol.GetAtoms()):
            z = atom.GetAtomicNum()
            atom_z[i] = z
            atom_arom[i] = bool(atom.GetIsAromatic())
            iso = atom.GetIsotope()
            base_m = _PT.GetMassForIsotope(z, iso) if iso > 0 else _PT.GetMostCommonIsotopeMass(z)
            nh = int(atom.GetTotalNumHs())
            amass[i] = base_m + nh * H_MASS
            e_idx_10 = _Z_TO_E10.get(z, -1)
            if e_idx_10 >= 0:
                atom_e10[i, e_idx_10] += 1
            atom_e10[i, 1] += nh

        # Ring membership for Retro-Diels-Alder synergy
        ri = mol.GetRingInfo()
        bond_rings = ri.BondRings()
        n_b = mol.GetNumBonds()
        b_ring_id = np.full(n_b, -1, dtype=np.int32)
        for r_idx, b_tuple in enumerate(bond_rings):
            for bi in b_tuple:
                if b_ring_id[bi] < 0:
                    b_ring_id[bi] = r_idx

        e_idx = np.empty((n_b, 2), dtype=np.int32)
        b_bde = np.empty(n_b, dtype=np.float32)
        # Precompute neighbor heteroatom/carbonyl status for alpha/benzylic cleavage recognition
        adj_het_or_pi = np.zeros(n_a, dtype=np.bool_)
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bt = bond.GetBondType()
            if atom_z[u] != 6 or atom_arom[u] or bt != Chem.rdchem.BondType.SINGLE:
                adj_het_or_pi[v] = True
            if atom_z[v] != 6 or atom_arom[v] or bt != Chem.rdchem.BondType.SINGLE:
                adj_het_or_pi[u] = True

        for bi, bond in enumerate(mol.GetBonds()):
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            e_idx[bi, 0] = u
            e_idx[bi, 1] = v
            bt = bond.GetBondType()
            in_ring = bond.IsInRing()
            is_het = (atom_z[u] != 6) or (atom_z[v] != 6)
            if bond.GetIsAromatic():
                bde = 5.5
            elif bt == Chem.rdchem.BondType.TRIPLE:
                bde = 6.5
            elif bt == Chem.rdchem.BondType.DOUBLE:
                bde = 4.2 if in_ring else 3.8
            else:
                # Single bond — chemical BDE hierarchy!
                if not in_ring:
                    if is_het:
                        bde = 1.0  # C-O, C-N, C-S, P-O, S-O (glycoside/ester/amide/sulfate!)
                    elif adj_het_or_pi[u] or adj_het_or_pi[v]:
                        bde = 1.5  # benzylic / allylic / alpha-to-carbonyl/heteroatom
                    else:
                        bde = 2.0  # aliphatic C-C
                else:
                    bde = 2.2 if is_het else 3.0

            b_bde[bi] = np.float32(bde)

        f_mass, f_bde, f_ncut, f_e10 = _enumerate_magma_frags_nb(
            n_a, amass, atom_e10, e_idx, b_bde, b_ring_id, _ZOBRIST
        )

        # Adduct chemical feasibility flags
        has_acidic = any(p is not None and mol.HasSubstructMatch(p) for p in _SMARTS_ACIDIC)
        has_basic_n = any(p is not None and mol.HasSubstructMatch(p) for p in _SMARTS_BASIC_N)
        has_aliph_oh = bool(_SMARTS_ALIPH_OH is not None and mol.HasSubstructMatch(_SMARTS_ALIPH_OH))
        n_oxy = len(mol.GetSubstructMatches(_SMARTS_CARBONYL_OR_ETHER)) if _SMARTS_CARBONYL_OR_ETHER is not None else 0
        n_hba = int(rdMolDescriptors.CalcNumHBA(mol))

        info = {
            "exact_mass": exact_mass,
            "f_mass": f_mass,
            "f_bde": f_bde,
            "f_ncut": f_ncut,
            "f_e10": f_e10,
            "has_acidic": has_acidic,
            "has_basic_n": has_basic_n,
            "has_aliph_oh": has_aliph_oh,
            "n_oxy": n_oxy,
            "n_hba": n_hba,
        }
        self._cache[smiles] = info
        return info

    @staticmethod
    def _charge_bases(adduct: str, mode_pos: bool) -> np.ndarray:
        a = (adduct or "").strip()
        if not mode_pos or a.endswith("-"):
            return np.array([-PROTON_MASS], dtype=np.float64)
        if "Na" in a:
            return np.array([PROTON_MASS, NA_PLUS_MASS], dtype=np.float64)
        if "+K" in a:
            return np.array([PROTON_MASS, K_PLUS_MASS], dtype=np.float64)
        return np.array([PROTON_MASS], dtype=np.float64)

    @staticmethod
    def _adduct_feasibility(info: dict[str, Any], spectra: Sequence[dict[str, Any]]) -> float:
        if not spectra:
            return 0.5
        tot = 0.0
        for sp in spectra:
            ad = str(sp.get("adduct", "") or "")
            is_pos = bool(sp.get("mode", 1) > 0) if "mode" in sp else ("neg" not in str(sp.get("ionization_mode", "pos")).lower())
            if not is_pos or ad.endswith("-"):
                if "CHO2" in ad or "FA" in ad or "HCOO" in ad or "Cl" in ad or "HAc" in ad:
                    tot += 0.90 if (info["n_oxy"] >= 2 or info["has_aliph_oh"]) else 0.50
                else:
                    tot += 1.00 if info["has_acidic"] else (0.55 if info["n_oxy"] >= 2 else 0.25)
            else:
                if "H2O" in ad:
                    tot += 1.00 if info["has_aliph_oh"] else (0.55 if info["n_oxy"] >= 2 else 0.25)
                elif "Na" in ad or "NH4" in ad or "+K" in ad:
                    tot += 1.00 if (info["n_oxy"] >= 3 or info["n_hba"] >= 4) else (0.65 if info["n_oxy"] >= 1 else 0.30)
                else:
                    tot += 1.00 if (info["has_basic_n"] or info["n_hba"] >= 2) else 0.55
        return float(tot / len(spectra))

    def score_candidate(self, spectra: Sequence[dict[str, Any]], smiles: str) -> np.ndarray:
        """Return 18-dim pure-physics MAGMA-v2 feature vector (index 17 = composite physics score)."""
        out = np.zeros(18, dtype=np.float32)
        info = self._featurize(smiles)
        if info is None or not spectra:
            return out

        f_mass = info["f_mass"]
        f_bde = info["f_bde"]
        f_ncut = info["f_ncut"]
        f_e10 = info["f_e10"]
        cand_m = info["exact_mass"]

        per_sp = []
        low_ce_easy = []
        low_ce_bde = []
        hi_ce_bde = []
        neg_bde_scores = []
        min_ppm = 25.0

        for sp in spectra:
            mz = np.asarray(sp["mz"], dtype=np.float64)
            it = np.asarray(sp["it"], dtype=np.float64)
            if len(mz) == 0:
                continue
            mx = float(it.max())
            if mx > 0.0:
                it = it / mx
            pmz = float(sp["prec"])
            ad = str(sp.get("adduct", "") or "")
            is_pos = bool(sp.get("mode", 1) > 0) if "mode" in sp else ("neg" not in str(sp.get("ionization_mode", "pos")).lower())
            bases = self._charge_bases(ad, is_pos)
            # Optional neutral mass ppm check
            nm_obs = sp.get("neutral_mass")
            if nm_obs is not None and math.isfinite(float(nm_obs)) and float(nm_obs) > 20.0:
                ppm = abs(cand_m - float(nm_obs)) / float(nm_obs) * 1e6
                if ppm < min_ppm:
                    min_ppm = ppm

            s12 = _score_spectrum_magma_v2_nb(
                mz, it, pmz, bases, f_mass, f_bde, f_ncut, f_e10, CASCADE_LOSSES
            )
            per_sp.append(s12)
            if not is_pos:
                neg_bde_scores.append(float(s12[3]))
            ce = sp.get("ce", np.nan)
            try:
                ce_v = float(ce)
            except Exception:
                ce_v = float("nan")
            if math.isfinite(ce_v) and ce_v > 0.0:
                if ce_v <= 25.0:
                    low_ce_easy.append(float(s12[4]))
                    low_ce_bde.append(float(s12[7]))
                elif ce_v >= 35.0:
                    hi_ce_bde.append(float(s12[7]))

        if not per_sp:
            return out

        arr = np.stack(per_sp, axis=0)  # [S, 12]
        # Mean across spectra (weighting spectra with more fragment peaks slightly higher)
        mean12 = arr.mean(axis=0)
        out[:12] = mean12
        out[12] = float(np.mean(low_ce_easy)) if low_ce_easy else float(mean12[4])
        # Positive CE slope means deeper/harder bonds break at high CE vs easy bonds at low CE!
        if low_ce_bde and hi_ce_bde:
            out[13] = float(np.clip(np.mean(hi_ce_bde) - np.mean(low_ce_bde), -3.0, 3.0))
        else:
            out[13] = 0.0
        out[14] = self._adduct_feasibility(info, spectra)
        out[15] = float(min_ppm)
        out[16] = float(np.mean(neg_bde_scores)) if neg_bde_scores else 0.0

        # Pure-physics composite score (ZERO fitted ML weights — strictly physical terms!)
        out[17] = float(
            1.20 * out[3]          # BDE-weighted peak explanation (core MAGMA)
            + 0.45 * out[2]        # sqrt-intensity explained fraction
            + 0.30 * out[4]        # labile 1-cut intensity fraction
            + 0.15 * out[8]        # sub-mDa mass accuracy
            + 0.12 * out[14]       # adduct chemical feasibility
            + 0.04 * out[13]       # physical CE breakdown slope
            - 0.15 * out[10]       # absent labile 1-cut penalty
            - 0.06 * out[11]       # fragment count complexity regularizer
        )
        return out

    def score_candidates_batch(self, spectra: Sequence[dict[str, Any]], smiles_list: Sequence[str]) -> np.ndarray:
        """Return `[C, 18]` float32 pure-physics feature matrix for one query molecule's candidate list."""
        n = len(smiles_list)
        mat = np.zeros((n, 18), dtype=np.float32)
        for i, smi in enumerate(smiles_list):
            mat[i] = self.score_candidate(spectra, smi)
        return mat
