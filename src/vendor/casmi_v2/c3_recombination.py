"""Clean-room Class-3 Novel Structure Synthesis: Acyclic 2-Piece Recombination + Biosynthetic Site-Edits.

Generates chemically valid, exact-mass novel candidate structures (`gen_only == 1`) from spectral neighbors
(shifted-entropy analogs from `OpenSpectralEngine` and/or top de novo Transformer beams) with ZERO label use:

  1. Acyclic 2-Piece Bond Recombination (`recombine_neighbors`):
     - Cuts acyclic single heavy-atom bonds (`FragmentOnBonds`) across spectral neighbors + opens exchangeable
       `O-H / N-H / S-H` attachment sites on top neighbors, plus `[H]` cap (`1.007825032 Da`) and common
       biosynthetic substituent radicals (`-CH3`, `-OH`, `-OCH3`, `-COCH3`, `-prenyl`, `-hexose`).
     - Binary-searches all pairs `(piece_A, piece_B)` summing to `measured_nmass +/- ppm` and zips via `Chem.molzip`.
  2. Exact-Delta Ring/Bond Biosynthetic Edits (`biosynthetic_edits`):
     - When `m_query - m_neighbor` matches `+/- H2` (`+/- 2.01565 Da`, alkene saturation / dehydrogenation) or
       aromatic `C-H -> C-OH / C-CH3 / C-OCH3 / C-Cl`, enumerates all sanitized regioisomers matching `measured_nmass`.
  3. Canonicalizes & deduplicates all synthesized structures by official `v13` (`RemoveStereochemistry` before
     `TautomerEnumerator`), strictly filtering out any key already present in the DB candidate pool (`genfix` rule).
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from .chem import canonicalize_smiles_to_ik14

RDLogger.DisableLog("rdApp.*")

H_CAP_SMILES = "[*][H]"
H_MASS = 1.00782503207

# Universal biosynthetic substituent library (`[*]` attachment weighs 0.0 Da in RDKit ExactMolWt!)
BIOSYNTHETIC_PIECES: list[tuple[str, int]] = [
    ("[*]C", 2),                           # Methyl (+CH3)
    ("[*]O", 2),                           # Hydroxyl (+OH)
    ("[*]OC", 2),                          # Methoxy (+OCH3)
    ("[*]N", 3),                           # Amino (+NH2)
    ("[*]C(=O)C", 2),                      # Acetyl (+COCH3)
    ("[*]C=O", 3),                         # Formyl (+CHO)
    ("[*]C(=O)O", 3),                      # Carboxyl (+COOH)
    ("[*]CC=C(C)C", 2),                    # Prenyl (+C5H9)
    ("[*]OC1OC(CO)C(O)C(O)C1O", 3),        # O-Hexosyl (+O-C6H11O5)
    ("[*]C1OC(CO)C(O)C(O)C1O", 3),         # C-Hexosyl (+C6H11O5)
    ("[*]OC1OC(C)C(O)C(O)C1O", 3),         # O-Deoxyhexosyl (+O-rhamnose)
    ("[*]OC1OCC(O)C(O)C1O", 3),            # O-Pentosyl
    ("[*]OC1OC(C(=O)O)C(O)C(O)C1O", 3),    # O-Glucuronide
    ("[*]C(=O)CC(=O)O", 3),                # Malonyl
    ("[*]Cl", 4),                          # Chloro
]


def _extract_pieces(smiles: str, max_atoms: int = 95, open_xh: bool = False, open_ch_arom: bool = False) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    found: dict[str, float] = {}
    if mol is None or mol.GetNumAtoms() > max_atoms or mol.GetNumAtoms() < 2:
        return found
    Chem.RemoveStereochemistry(mol)

    if open_xh:
        for atom in mol.GetAtoms():
            z = atom.GetAtomicNum()
            nh = atom.GetTotalNumHs()
            if nh <= 0:
                continue
            if z in (7, 8, 16) or (open_ch_arom and z == 6 and atom.GetIsAromatic()):
                rw = Chem.RWMol(mol)
                site = rw.GetAtomWithIdx(atom.GetIdx())
                site.SetNumExplicitHs(nh - 1)
                site.SetNoImplicit(True)
                dummy_idx = rw.AddAtom(Chem.Atom(0))
                rw.AddBond(atom.GetIdx(), dummy_idx, Chem.BondType.SINGLE)
                try:
                    part = rw.GetMol()
                    Chem.SanitizeMol(part)
                    ps = Chem.MolToSmiles(part, canonical=True)
                    if ps not in found:
                        found[ps] = float(Descriptors.ExactMolWt(part))
                except Exception:
                    pass

    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        try:
            broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
            for part in Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False):
                try:
                    Chem.SanitizeMol(part)
                    ps = Chem.MolToSmiles(part, canonical=True)
                    if ps not in found:
                        found[ps] = float(Descriptors.ExactMolWt(part))
                except Exception:
                    pass
        except Exception:
            pass
    return found


def _join_two_pieces(p1: str, p2: str) -> tuple[str, float] | None:
    try:
        a = Chem.MolFromSmiles(p1)
        b = Chem.MolFromSmiles(p2)
        if a is None or b is None:
            return None
        for m in (a, b):
            for at in m.GetAtoms():
                if at.GetAtomicNum() == 0:
                    at.SetAtomMapNum(1)
        merged = Chem.RemoveHs(Chem.molzip(a, b))
        Chem.SanitizeMol(merged)
        smi = Chem.MolToSmiles(merged, canonical=True)
        if "." in smi or "*" in smi:
            return None
        return smi, float(Descriptors.ExactMolWt(merged))
    except Exception:
        return None


def _redox_bond_edits(smiles: str, target_nm: float, tol_da: float) -> list[tuple[str, float]]:
    """Enumerate exact `-H2` (single -> double bond dehydrogenation) or `+H2` (double -> single hydrogenation) edits."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() > 95:
        return []
    Chem.RemoveStereochemistry(mol)
    m0 = float(Descriptors.ExactMolWt(mol))
    dm = target_nm - m0
    out: list[tuple[str, float]] = []

    # +H2: saturate a non-aromatic C=C or C=O bond (`+2.015650 Da`)
    if abs(dm - 2.0 * H_MASS) <= tol_da * 1.5:
        for bond in mol.GetBonds():
            if bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            u, v = bond.GetBeginAtom(), bond.GetEndAtom()
            if u.GetAtomicNum() == 6 and v.GetAtomicNum() in (6, 8, 7):
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(bond.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                try:
                    cand = rw.GetMol()
                    Chem.SanitizeMol(cand)
                    em = float(Descriptors.ExactMolWt(cand))
                    if abs(em - target_nm) <= tol_da:
                        out.append((Chem.MolToSmiles(cand, canonical=True), em))
                except Exception:
                    pass

    # -H2: desaturate a C-C or CH-OH single bond (`-2.015650 Da`)
    elif abs(dm + 2.0 * H_MASS) <= tol_da * 1.5:
        for bond in mol.GetBonds():
            if bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            u, v = bond.GetBeginAtom(), bond.GetEndAtom()
            if u.GetTotalNumHs() >= 1 and v.GetTotalNumHs() >= 1 and u.GetAtomicNum() == 6 and v.GetAtomicNum() in (6, 8):
                rw = Chem.RWMol(mol)
                b_ed = rw.GetBondWithIdx(bond.GetIdx())
                b_ed.SetBondType(Chem.BondType.DOUBLE)
                for idx_a in (u.GetIdx(), v.GetIdx()):
                    at = rw.GetAtomWithIdx(idx_a)
                    if at.GetNumExplicitHs() > 0:
                        at.SetNumExplicitHs(at.GetNumExplicitHs() - 1)
                try:
                    cand = rw.GetMol()
                    Chem.SanitizeMol(cand)
                    em = float(Descriptors.ExactMolWt(cand))
                    if abs(em - target_nm) <= tol_da:
                        out.append((Chem.MolToSmiles(cand, canonical=True), em))
                except Exception:
                    pass
    return out


def synthesize_c3_candidates(
    neighbor_smiles: list[tuple[str, float]],
    measured_nm: float,
    existing_db_v13_keys: set[str],
    ppm: float = 12.0,
    max_novel: int = 80,
) -> list[dict[str, object]]:
    """Synthesize novel (`gen_only == 1`) exact-mass C3 structures from ranked `(smiles, neighbor_sim)` pairs."""
    if not np.isfinite(measured_nm) or measured_nm <= 30.0 or not neighbor_smiles:
        return []

    tol_da = max(measured_nm * ppm * 1e-6, 0.008)
    piece_mass: dict[str, float] = {H_CAP_SMILES: H_MASS}
    piece_rank: dict[str, int] = {H_CAP_SMILES: 0}
    piece_sim: dict[str, float] = {H_CAP_SMILES: 1.0}

    for p_smi, pen_r in BIOSYNTHETIC_PIECES:
        pm = Chem.MolFromSmiles(p_smi)
        if pm is not None:
            piece_mass[p_smi] = float(Descriptors.ExactMolWt(pm))
            piece_rank[p_smi] = pen_r
            piece_sim[p_smi] = 0.75

    # Extract pieces from top neighbors (open X-H on top 12, open aromatic C-H on top 6)
    for rank_i, (smi, n_sim) in enumerate(neighbor_smiles[:28]):
        pieces = _extract_pieces(smi, open_xh=(rank_i < 12), open_ch_arom=(rank_i < 6))
        for ps, pmass in pieces.items():
            if ps not in piece_mass:
                piece_mass[ps] = pmass
                piece_rank[ps] = rank_i + 1
                piece_sim[ps] = float(n_sim)

    names = sorted(piece_mass.keys(), key=lambda k: piece_mass[k])
    masses = np.asarray([piece_mass[k] for k in names], dtype=np.float64)

    # Candidate accumulator keyed by `smiles` before expensive tautomer canonicalization
    raw_hits: dict[str, tuple[tuple[int, int], float, float, str]] = {}

    for a in range(len(names)):
        ma = masses[a]
        if ma > measured_nm - 0.5:
            break
        lo, hi = np.searchsorted(masses, [measured_nm - ma - tol_da, measured_nm - ma + tol_da])
        for b in range(max(int(lo), a), int(hi)):
            res = _join_two_pieces(names[a], names[b])
            if res is None:
                continue
            joined_smi, em = res
            if abs(em - measured_nm) > tol_da:
                continue
            ra, rb = piece_rank[names[a]], piece_rank[names[b]]
            ord_key = (ra + rb, max(ra, rb))
            comb_sim = 0.5 * (piece_sim[names[a]] + piece_sim[names[b]])
            prev = raw_hits.get(joined_smi)
            if prev is None or ord_key < prev[0]:
                raw_hits[joined_smi] = (ord_key, em, comb_sim, "recomb_2piece")
        if len(raw_hits) >= 600:
            break

    # Add +/- H2 redox bond edits on top 12 neighbors
    for rank_i, (smi, n_sim) in enumerate(neighbor_smiles[:12]):
        for ed_smi, em in _redox_bond_edits(smi, measured_nm, tol_da):
            ord_key = (rank_i + 1, rank_i + 1)
            prev = raw_hits.get(ed_smi)
            if prev is None or ord_key < prev[0]:
                raw_hits[ed_smi] = (ord_key, em, float(n_sim), "redox_h2")

    # Sort best rank-sum first, canonicalize to official `v13`, and keep strictly novel `v13_key not in DB`!
    ordered_raw = sorted(raw_hits.items(), key=lambda kv: (kv[1][0], -kv[1][2], kv[0]))
    novel_out: list[dict[str, object]] = []
    seen_v13: set[str] = set(existing_db_v13_keys)

    for smi_cand, (ord_key, em, c_sim, src_tag) in ordered_raw:
        v13 = canonicalize_smiles_to_ik14(smi_cand)
        if v13 is None or v13 in seen_v13:
            continue
        seen_v13.add(v13)
        novel_out.append(
            {
                "v13_key": v13,
                "smiles": smi_cand,
                "exact_mass": em,
                "mass_ppm_err": abs(em - measured_nm) / measured_nm * 1e6,
                "recomb_rank_sum": int(ord_key[0]),
                "recomb_parent_sim": round(float(c_sim), 4),
                "gen_source": src_tag,
            }
        )
        if len(novel_out) >= max_novel:
            break
    return novel_out
