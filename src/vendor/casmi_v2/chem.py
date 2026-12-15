"""Exact chemistry, IUPAC adduct mass physics, Enveda electron-offset calibration, and RDKit 2026.03.3 v13 canonicalization."""

from __future__ import annotations

import re
import threading
import warnings
from functools import lru_cache

import numpy as np
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

EXPECTED_RDKIT_VERSION = "2026.03.3"
if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
    warnings.warn(
        f"RDKit version {rdkit.__version__} != official scorer pin {EXPECTED_RDKIT_VERSION}",
        RuntimeWarning,
        stacklevel=2,
    )

# Exact CODATA / IUPAC monoisotopic atomic masses (Da) and electron rest mass (Da).
ELECTRON_MASS_DA: float = 0.00054857990907
PROTON_MASS_DA: float = 1.00782503223 - ELECTRON_MASS_DA  # 1.00727645232 Da

# Enveda timsTOF positive-mode spectra in train.parquet were calibrated against neutral Na (22.989769)
# instead of Na+ (22.989221), shifting positive-mode m/z +0.00054858 Da too high.
# Kaggle fixed this ONLY in the hidden rerun test set on 2026-10-07 (discussions 743395, 746954, 748882).
ENVEDA_LIBS: frozenset[str] = frozenset({"enveda-180", "enveda-np-examples", "enveda-2k"})
ENVEDA_POS_MZ_SHIFT_DA: float = -ELECTRON_MASS_DA

MONOISOTOPIC_ATOM_MASS: dict[str, float] = {
    "H": 1.00782503223,
    "Li": 7.0160034366,
    "B": 11.00930536,
    "C": 12.0000000000,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "Mg": 23.985041697,
    "Si": 27.97692653465,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "K": 38.9637064864,
    "Ca": 39.962590863,
    "Br": 78.9183376,
    "I": 126.9044719,
}

# Common shorthand neutral/ion tokens occasionally seen in MS/MS libraries
SHORTHAND_FORMULA_TOKENS: dict[str, str] = {
    "FA": "CH2O2",
    "HCOOH": "CH2O2",
    "Hac": "C2H4O2",
    "HOAc": "C2H4O2",
    "AcOH": "C2H4O2",
    "ACN": "C2H3N",
    "MeCN": "C2H3N",
    "MeOH": "CH4O",
    "DMSO": "C2H6OS",
    "TFA": "C2HF3O2",
    "IsoProp": "C3H8O",
}

_ATOM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_ADDUCT_OUTER_RE = re.compile(r"^\[(\d*)M([^\]]*)\](\d*)([+-])$")
_ADDUCT_TERM_RE = re.compile(r"([+-])(\d*)([A-Za-z0-9]+)")

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
_TAUTOMER_ENUMERATOR.SetMaxTautomers(128)
_TAUTOMER_ENUMERATOR.SetMaxTransforms(256)
_RDKIT_CANON_LOCK = threading.Lock()


@lru_cache(maxsize=262_144)
def canonicalize_smiles_to_ik14(smiles: str) -> str | None:
    """Exact official v13 scorer canonicalization (RDKit 2026.03.3).

    Strips stereochemistry BEFORE TautomerEnumerator().Canonicalize() so stereocenters
    cannot pin adjacent double bonds into distinct tautomers. Thread-safe for Dual-GPU pools.
    """
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        with _RDKIT_CANON_LOCK:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            Chem.RemoveStereochemistry(mol)
            canon_mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
            ik = Chem.MolToInchiKey(canon_mol)
        return ik[:14] if ik else None
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=262_144)
def standardize_smiles_v13(smiles: str) -> tuple[str | None, str | None, float]:
    """Return (v13_ik14, stereo_stripped_canonical_smiles, exact_mass) or (None, None, nan)."""
    if not isinstance(smiles, str) or not smiles:
        return None, None, float("nan")
    try:
        with _RDKIT_CANON_LOCK:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None, None, float("nan")
            Chem.RemoveStereochemistry(mol)
            mass = float(Descriptors.ExactMolWt(mol))
            flat_smi = Chem.MolToSmiles(mol, canonical=True)
            canon_mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
            ik = Chem.MolToInchiKey(canon_mol)
        return (ik[:14] if ik else None), flat_smi, mass
    except (ValueError, RuntimeError, TypeError):
        return None, None, float("nan")


@lru_cache(maxsize=262_144)
def heavy_atom_composition(smiles: str) -> tuple[tuple[str, int], ...] | None:
    """Official metric heavy-atom count pre-gate (excludes H and formal charge)."""
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        counts: dict[str, int] = {}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym != "H":
                counts[sym] = counts.get(sym, 0) + 1
        return tuple(sorted(counts.items()))
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=262_144)
def murcko_scaffold_smiles(smiles: str, generic: bool = False) -> str:
    """Return stereo-stripped Bemis-Murcko (or generic skeletal) scaffold SMILES; falls back to acyclic key."""
    if not isinstance(smiles, str) or not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        Chem.RemoveStereochemistry(mol)
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumHeavyAtoms() == 0:
            return f"acyclic:{heavy_atom_composition(smiles)}"
        if generic:
            scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
        return Chem.MolToSmiles(scaf, canonical=True)
    except (ValueError, RuntimeError, TypeError):
        return ""


@lru_cache(maxsize=4096)
def formula_exact_mass(formula: str) -> float:
    """Compute exact monoisotopic neutral mass from a chemical formula string."""
    if not isinstance(formula, str) or not formula.strip():
        return float("nan")
    s = formula.strip()
    if any(ch in s for ch in "+-. "):
        return float("nan")
    pos = 0
    total = 0.0
    for m in _ATOM_RE.finditer(s):
        if m.start() != pos:
            return float("nan")
        pos = m.end()
        elem, cnt_s = m.group(1), m.group(2)
        if elem not in MONOISOTOPIC_ATOM_MASS:
            return float("nan")
        cnt = int(cnt_s) if cnt_s else 1
        total += cnt * MONOISOTOPIC_ATOM_MASS[elem]
    if pos != len(s) or total <= 0.0:
        return float("nan")
    return total


@lru_cache(maxsize=1024)
def parse_adduct(adduct: str) -> tuple[int, int, float] | None:
    """Universal algebraic IUPAC parser for `[nM ± term1 ± term2 ...]z±` adducts.

    Returns `(n_mer, signed_charge, delta_mass_da)` such that:
        m/z = (n_mer * M_neutral + delta_mass_da) / abs(signed_charge)
        M_neutral = (abs(signed_charge) * m/z - delta_mass_da) / n_mer
    Returns `None` if `adduct` cannot be algebraically parsed (e.g. `[Cat]2+`).
    """
    if not isinstance(adduct, str):
        return None
    s = adduct.strip()
    m = _ADDUCT_OUTER_RE.match(s)
    if m is None:
        return None
    n_s, body, z_s, sign_s = m.groups()
    n_mer = int(n_s) if n_s else 1
    abs_z = int(z_s) if z_s else 1
    if n_mer < 1 or abs_z < 1:
        return None
    signed_z = abs_z if sign_s == "+" else -abs_z

    delta = 0.0
    if body:
        pos = 0
        for tm in _ADDUCT_TERM_RE.finditer(body):
            if tm.start() != pos:
                return None
            pos = tm.end()
            op, mult_s, tok = tm.groups()
            mult = int(mult_s) if mult_s else 1
            tok = SHORTHAND_FORMULA_TOKENS.get(tok, tok)
            fmass = formula_exact_mass(tok)
            if not np.isfinite(fmass):
                return None
            delta += (1.0 if op == "+" else -1.0) * mult * fmass
        if pos != len(body):
            return None

    # Account for lost/gained electrons: +z loses z electrons (-z * m_e); -z gains |z| electrons (+|z| * m_e)
    delta -= signed_z * ELECTRON_MASS_DA
    return n_mer, signed_z, delta


def is_monomeric_adduct(adduct: str) -> bool:
    """True iff `adduct` parses cleanly and has `n_mer == 1` (excludes [2M+H]+, [2M+Na]+, etc.)."""
    parsed = parse_adduct(adduct)
    return parsed is not None and parsed[0] == 1


def is_polarity_consistent(adduct: str, ionization_mode: str) -> bool:
    """True iff adduct charge sign matches `ionization_mode` ('positive' vs 'negative')."""
    parsed = parse_adduct(adduct)
    if parsed is None or not isinstance(ionization_mode, str):
        return False
    mode = ionization_mode.strip().lower()
    if mode.startswith("pos"):
        return parsed[1] > 0
    if mode.startswith("neg"):
        return parsed[1] < 0
    return False


def neutral_mass_from_precursor(precursor_mz: float, adduct: str) -> float:
    """Convert observed `(precursor_mz, adduct)` to neutral monoisotopic mass `M` (or `nan`)."""
    if precursor_mz is None or not np.isfinite(precursor_mz) or precursor_mz <= 0:
        return float("nan")
    parsed = parse_adduct(adduct)
    if parsed is None:
        return float("nan")
    n_mer, signed_z, delta = parsed
    val = (abs(signed_z) * float(precursor_mz) - delta) / n_mer
    return val if val > 0.0 else float("nan")


_ISOTOPE_LABEL_RE = re.compile(r"\[(?:2H|3H|11C|13C|14C|15N|17O|18O|18F|32P|33S|34S|35S|37Cl|81Br|123I|125I|131I)\b|\[\d+[A-Z]")


def has_synthetic_isotope_label(smiles: str) -> bool:
    """True iff `smiles` contains an explicit isotope-labeled atom (e.g. `[2H]`, `[13C]`, `[15N]`, `[18O]`).

    In `107.3M` PubChem, deuterated/`13C` internal standards land inside `8.5 ppm` of unrelated higher-mass
    monoisotopic natural products (`13,195` false-mass decoys vs `0 / 2,609` truths across all CV panels).
    """
    if not isinstance(smiles, str) or "[" not in smiles:
        return False
    return _ISOTOPE_LABEL_RE.search(smiles) is not None


def align_enveda_positive_mz(
    precursor_mz: float,
    ms2_mzs: np.ndarray,
    ingest_lib: str | None,
    ionization_mode: str,
) -> tuple[float, np.ndarray]:
    """Apply the -0.00054858 Da 1-electron correction to positive-mode Enveda training spectra.

    Hidden test spectra on Kaggle ALREADY received this fix on 2026-10-07, whereas
    `train.parquet` (`enveda-180`, `enveda-np-examples`, `enveda-2k`) did NOT (discussion 748882).
     NEVER apply this to live Kaggle hidden test spectra (`ingest_lib` is None on hidden test).
    """
    mz_arr = np.asarray(ms2_mzs, dtype=np.float64)
    if ingest_lib in ENVEDA_LIBS and str(ionization_mode).strip().lower().startswith("pos"):
        return float(precursor_mz) + ENVEDA_POS_MZ_SHIFT_DA, mz_arr + ENVEDA_POS_MZ_SHIFT_DA
    return float(precursor_mz), mz_arr
