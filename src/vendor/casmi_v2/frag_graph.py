"""Clean-room Molecular Graph Featurizer & Numba 1-2 Cut Sub-mDa Fragment Physics Engine.

Provides:
  1. `featurize_mol_graph(smiles)`: Canonical heavy-atom graph (`ATOM_CARD = (13,7,5,3,2,2,4)`,
     `BOND_CARD = (4,2,2)`, isotopic + H exact atom masses `amass`) shared across `MetFrag-v2`, `RR_v3`, and `PXv2`.
  2. `enumerate_fragments_nb(...)`: Numba-compiled 1-cut and 2-cut connected-component enumerator with 64-bit
     Zobrist hash deduplication (1-cut priority over 2-cut), sorted ascending by exact fragment neutral mass.
  3. `match_peaks_nb(...)` & `score_fragment_physics_nb(...)`: Sub-mDa (`max(0.005 Da, 10 ppm)`) fragment peak
     matcher across `d_H in {-2,-1,0,+1,+2}` and adduct charge carriers (`[H]+`, `[Na]+`, `[K]+`, `-[H]+`),
     including `PXv2`-style absent 1-cut fragment penalties and bond-cut endpoint indices.
"""

from __future__ import annotations

import numba as nb
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import PeriodicTable

RDLogger.DisableLog("rdApp.*")

H_MASS = 1.00782503207
PROTON_MASS = 1.007276466812
ELECTRON_MASS = 0.000548579909
NA_PLUS_MASS = 22.98976928 - ELECTRON_MASS
K_PLUS_MASS = 38.96370649 - ELECTRON_MASS

ATOM_CARD = (13, 7, 5, 3, 2, 2, 4)
BOND_CARD = (4, 2, 2)

_ELEM_MAP = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11}
_HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
}
_BOND_MAP = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}

_ZOBRIST = np.random.default_rng(20261022).integers(1, (1 << 63) - 1, size=4096, dtype=np.uint64)
_PT = Chem.GetPeriodicTable()


def featurize_mol_graph(smiles: str) -> dict[str, np.ndarray] | None:
    """Parse SMILES into heavy-atom graph arrays + 1-2 cut fragment table."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    n_a = mol.GetNumAtoms()
    if n_a == 0 or n_a > 256:
        return None

    amass = np.empty(n_a, dtype=np.float64)
    a_code = np.empty((n_a, 7), dtype=np.uint8)
    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        iso = atom.GetIsotope()
        base_m = _PT.GetMassForIsotope(z, iso) if iso > 0 else _PT.GetMostCommonIsotopeMass(z)
        nh = atom.GetTotalNumHs()
        amass[i] = base_m + nh * H_MASS
        a_code[i, 0] = _ELEM_MAP.get(z, 12)
        a_code[i, 1] = min(atom.GetDegree(), 6)
        a_code[i, 2] = min(nh, 4)
        a_code[i, 3] = min(max(atom.GetFormalCharge() + 1, 0), 2)
        a_code[i, 4] = 1 if atom.GetIsAromatic() else 0
        a_code[i, 5] = 1 if atom.IsInRing() else 0
        a_code[i, 6] = _HYB_MAP.get(atom.GetHybridization(), 3)

    n_b = mol.GetNumBonds()
    e_idx = np.empty((n_b, 2), dtype=np.int32)
    e_code = np.empty((n_b, 3), dtype=np.uint8)
    for bi, bond in enumerate(mol.GetBonds()):
        e_idx[bi, 0] = bond.GetBeginAtomIdx()
        e_idx[bi, 1] = bond.GetEndAtomIdx()
        e_code[bi, 0] = _BOND_MAP.get(bond.GetBondType(), 0)
        e_code[bi, 1] = 1 if bond.IsInRing() else 0
        e_code[bi, 2] = 1 if bond.GetIsConjugated() else 0

    f_mass, f_ncut, f_cut, f_off, f_atoms = enumerate_fragments_nb(n_a, amass, e_idx, _ZOBRIST)
    return {
        "amass": amass,
        "a_code": a_code,
        "e_idx": e_idx,
        "e_code": e_code,
        "f_mass": f_mass,
        "f_ncut": f_ncut,
        "f_cut": f_cut,
        "f_off": f_off,
        "f_atoms": f_atoms,
    }


@nb.njit(cache=True)
def _uf_find(parent: np.ndarray, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@nb.njit(cache=True)
def enumerate_fragments_nb(
    n_atoms: int,
    amass: np.ndarray,
    e_idx: np.ndarray,
    zobrist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_bonds = e_idx.shape[0]
    if n_atoms <= 1 or n_bonds == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
            np.empty((0, 2), dtype=np.int32),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
        )

    max_cuts = 2 if n_bonds <= 90 else 1
    # Pre-size hash set & dynamic buffers
    cap = 8192
    seen_hashes = np.zeros(cap, dtype=np.uint64)
    n_seen = 0

    out_mass = np.empty(cap, dtype=np.float64)
    out_ncut = np.empty(cap, dtype=np.int8)
    out_cut = np.empty((cap, 2), dtype=np.int32)
    atom_buf = np.empty(cap * 32, dtype=np.int32)
    out_off = np.zeros(cap + 1, dtype=np.int64)
    n_frags = 0
    atom_ptr = 0

    parent = np.empty(n_atoms, dtype=np.int32)
    root_id = np.empty(n_atoms, dtype=np.int32)
    comp_hash = np.empty(n_atoms, dtype=np.uint64)
    comp_mass = np.empty(n_atoms, dtype=np.float64)
    comp_cnt = np.empty(n_atoms, dtype=np.int32)

    # Build pair schedule: all 1-cuts first (j = -1), then 2-cuts (i < j)
    n_tasks = n_bonds + (n_bonds * (n_bonds - 1) // 2 if max_cuts == 2 else 0)
    cut_a = np.empty(n_tasks, dtype=np.int32)
    cut_b = np.empty(n_tasks, dtype=np.int32)
    p = 0
    for i in range(n_bonds):
        cut_a[p] = i
        cut_b[p] = -1
        p += 1
    if max_cuts == 2:
        for i in range(n_bonds):
            for j in range(i + 1, n_bonds):
                cut_a[p] = i
                cut_b[p] = j
                p += 1

    for t in range(n_tasks):
        b1 = cut_a[t]
        b2 = cut_b[t]
        nc = 1 if b2 < 0 else 2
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
                n_comp += 1
            comp_hash[cid] ^= zobrist[a]
            comp_mass[cid] += amass[a]
            comp_cnt[cid] += 1

        if n_comp < 2:
            continue

        for cid in range(n_comp):
            cnt = comp_cnt[cid]
            if cnt <= 0 or cnt >= n_atoms:
                continue
            h = comp_hash[cid]
            dup = False
            for k in range(n_seen):
                if seen_hashes[k] == h:
                    dup = True
                    break
            if dup:
                continue
            if n_frags >= cap - 1 or atom_ptr + cnt >= len(atom_buf):
                break
            seen_hashes[n_seen] = h
            n_seen += 1
            out_mass[n_frags] = comp_mass[cid]
            out_ncut[n_frags] = nc
            out_cut[n_frags, 0] = b1
            out_cut[n_frags, 1] = b2
            for a in range(n_atoms):
                if root_id[_uf_find(parent, a)] == cid:
                    atom_buf[atom_ptr] = a
                    atom_ptr += 1
            n_frags += 1
            out_off[n_frags] = atom_ptr

    if n_frags == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
            np.empty((0, 2), dtype=np.int32),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
        )

    order = np.argsort(out_mass[:n_frags])
    s_mass = np.empty(n_frags, dtype=np.float64)
    s_ncut = np.empty(n_frags, dtype=np.int8)
    s_cut = np.empty((n_frags, 2), dtype=np.int32)
    s_off = np.zeros(n_frags + 1, dtype=np.int64)
    s_atoms = np.empty(atom_ptr, dtype=np.int32)
    cur = 0
    for idx in range(n_frags):
        oi = order[idx]
        s_mass[idx] = out_mass[oi]
        s_ncut[idx] = out_ncut[oi]
        s_cut[idx, 0] = out_cut[oi, 0]
        s_cut[idx, 1] = out_cut[oi, 1]
        a0 = out_off[oi]
        a1 = out_off[oi + 1]
        for k in range(a0, a1):
            s_atoms[cur] = atom_buf[k]
            cur += 1
        s_off[idx + 1] = cur
    return s_mass, s_ncut, s_cut, s_off, s_atoms


def charge_bases_for_adduct(adduct: str, mode_pos: bool) -> np.ndarray:
    a = (adduct or "").strip()
    if not mode_pos or a.endswith("-"):
        return np.array([-PROTON_MASS], dtype=np.float64)
    if "Na" in a:
        return np.array([PROTON_MASS, NA_PLUS_MASS], dtype=np.float64)
    if "+K" in a:
        return np.array([PROTON_MASS, K_PLUS_MASS], dtype=np.float64)
    return np.array([PROTON_MASS], dtype=np.float64)


@nb.njit(cache=True)
def score_fragment_physics_nb(
    q_mz: np.ndarray,
    q_inten: np.ndarray,
    prec_mz: float,
    bases: np.ndarray,
    f_mass: np.ndarray,
    f_ncut: np.ndarray,
    tol_abs: float = 0.008,
    tol_ppm: float = 10.0,
) -> np.ndarray:
    """Compute 9 fast sub-mDa 1-2 cut fragment & absent-1-cut features for one spectrum vs one candidate."""
    out = np.zeros(9, dtype=np.float32)
    n_f = len(f_mass)
    n_1cut = 0
    for fi in range(n_f):
        if f_ncut[fi] == 1:
            n_1cut += 1
    out[7] = np.log1p(float(n_1cut))
    if len(q_mz) == 0 or n_f == 0:
        return out

    # Filter fragment peaks strictly below precursor (`mz < prec_mz - 1.5`)
    tot_pks = 0
    tot_w = 0.0
    tot_sq = 0.0
    exp_pks = 0
    exp_w = 0.0
    exp_sq = 0.0
    exp_1cut_w = 0.0
    exp_h01_w = 0.0
    acc_w = 0.0

    frag_hit = np.zeros(n_f, dtype=np.bool_)

    for pi in range(len(q_mz)):
        mz = float(q_mz[pi])
        if mz >= prec_mz - 1.5:
            continue
        w = float(q_inten[pi])
        if w <= 0.0:
            continue
        sq = np.sqrt(w)
        tot_pks += 1
        tot_w += w
        tot_sq += sq
        tol = max(tol_abs, mz * tol_ppm * 1e-6)

        best_key = 1e18
        best_nc = 0
        best_dh = 9
        best_acc = 0.0

        for bi in range(len(bases)):
            base = bases[bi]
            for dh in range(-2, 3):
                center = mz - base - dh * H_MASS
                lo = np.searchsorted(f_mass, center - tol, side="left")
                hi = np.searchsorted(f_mass, center + tol, side="right")
                for fi in range(lo, hi):
                    frag_hit[fi] = True
                    err_norm = abs(mz - (f_mass[fi] + base + dh * H_MASS)) / tol
                    if err_norm <= 1.0:
                        nc = int(f_ncut[fi])
                        key = 100.0 * nc + 10.0 * abs(dh) + err_norm
                        if key < best_key:
                            best_key = key
                            best_nc = nc
                            best_dh = abs(dh)
                            best_acc = 1.0 - err_norm

        if best_key < 1e17:
            exp_pks += 1
            exp_w += w
            exp_sq += sq
            acc_w += w * best_acc
            if best_nc == 1:
                exp_1cut_w += w
            if best_dh <= 1:
                exp_h01_w += w

    if tot_pks > 0 and tot_w > 0.0:
        out[0] = exp_pks / float(tot_pks)
        out[1] = exp_w / tot_w
        out[2] = exp_sq / max(tot_sq, 1e-9)
        out[3] = exp_1cut_w / tot_w
        out[4] = exp_h01_w / tot_w
        out[5] = acc_w / tot_w

    # PXv2-inspired absent 1-cut fragment rate inside observable window `[max(50, min_mz-5), prec_mz - 1.5]`
    min_obs = max(50.0, float(np.min(q_mz)) - 5.0)
    max_obs = prec_mz - 1.5
    in_range_1cut = 0
    missed_1cut = 0
    b0 = bases[0]
    for fi in range(n_f):
        if f_ncut[fi] == 1:
            fmz = f_mass[fi] + b0
            if min_obs <= fmz < max_obs:
                in_range_1cut += 1
                if not frag_hit[fi]:
                    missed_1cut += 1
    abs_rate = (missed_1cut / float(in_range_1cut)) if in_range_1cut > 0 else 0.5
    out[6] = abs_rate
    # Specificity-penalized fragment physics score
    out[8] = out[1] + 0.5 * out[3] - 0.10 * np.log1p(n_f / 30.0) - 0.18 * abs_rate
    return out
