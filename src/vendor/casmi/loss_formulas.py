"""Annotate peaks with neutral-loss formulas under a hypothesised molecular formula.

A fragment that keeps the precursor's charge carrier differs from the precursor m/z by the mass of
a neutral piece, and that piece is a sub-formula of the molecule. So for a formula hypothesis every
peak either has a sub-formula within tolerance of (precursor m/z - peak m/z) or it does not. This is
how a chemist reads a spectrum: 162.0317 below the precursor is C9H6O3 (a caffeoyl unit), 162.0528 is
C6H10O5 (a hexose). The hypothesis can be the label's formula (fitting) or a ranked candidate
(inference). A match is a mass coincidence under that hypothesis, not a proof of the fragmentation.
"""
import numpy as np
from rdkit import Chem

ELEMENTS = (6, 1, 7, 8, 16, 15, 9, 17, 35, 53)            # C H N O S P F Cl Br I
_TABLE = Chem.GetPeriodicTable()
MASS = np.asarray([_TABLE.GetMostCommonIsotopeMass(z) for z in ELEMENTS])


def subformulas(counts, *, limit=400_000):
    """All sub-formulas of an atom-count row [119] over ELEMENTS: (masses sorted, counts [n, len(ELEMENTS)]).

    Returns None when the formula has other elements or more than `limit` sub-formulas.
    """
    counts = np.asarray(counts, np.int64)
    own = counts[list(ELEMENTS)]
    if counts.sum() != own.sum() or np.prod(own + 1.) > limit:
        return None
    grids = np.meshgrid(*[np.arange(n + 1) for n in own], indexing='ij')
    table = np.stack([g.ravel() for g in grids], 1)
    masses = table @ MASS
    order = np.argsort(masses, kind='stable')
    return masses[order], table[order].astype(np.int16)


def plausible(table, *, neutral):
    """Mask of sub-formulas a chemist would accept as a fragment ion (or, with `neutral`, as a lost piece).

    Rings-plus-double-bonds must not be negative, heteroatoms may not swamp the carbons, and a piece
    without carbon must be tiny (water, ammonia, a hydrogen halide). Without this a loose mass window
    is satisfied by absurd formulas such as CH14NO4P and every candidate formula "explains" every peak.
    """
    table = np.asarray(table, np.int64)
    carbon, hydrogen, nitrogen, oxygen, sulfur, phosphorus = (table[:, i] for i in range(6))
    halogens = table[:, 6:].sum(1)
    rdbe = carbon - (hydrogen + halogens) / 2 + (nitrogen + phosphorus) / 2 + 1
    hetero = nitrogen + oxygen + sulfur + phosphorus + halogens
    heavy = carbon + hetero
    small = (carbon == 0) & (heavy <= 2) if neutral else np.zeros(len(table), bool)
    return ((carbon >= 1) & (rdbe >= (0 if neutral else -.5)) & (hetero <= carbon + 3)) | small | (heavy == 0)


def annotate_losses(counts, precursor_mz, mz, *, tolerance=.005, strict=False):
    """For each peak: the sub-formula whose mass is closest to (precursor m/z - m/z), if within `tolerance` Da.

    Returns (matched [peaks] bool, loss counts [peaks, len(ELEMENTS)] int16 (zeros when unmatched),
    error [peaks] in Da, alternatives [peaks] = number of sub-formulas inside the tolerance).
    The whole molecule and the empty loss are valid matches (a peak at the precursor loses nothing).
    """
    mz = np.asarray(mz, np.float64)
    matched, error, alternatives = np.zeros(len(mz), bool), np.zeros(len(mz)), np.zeros(len(mz), np.int32)
    losses = np.zeros((len(mz), len(ELEMENTS)), np.int16)
    built = subformulas(counts)
    if built is None or not len(mz):
        return matched, losses, error, alternatives
    masses, table = built
    if strict:
        keep = plausible(table, neutral=True)
        masses, table = masses[keep], table[keep]
    gap = precursor_mz - mz
    low, high = np.searchsorted(masses, gap - tolerance, side='left'), np.searchsorted(masses, gap + tolerance, side='right')
    alternatives[:] = high - low
    centre = np.clip(np.searchsorted(masses, gap), 1, len(masses) - 1)
    nearest = np.where(np.abs(masses[centre] - gap) < np.abs(masses[centre - 1] - gap), centre, centre - 1)
    error[:] = masses[nearest] - gap
    matched[:] = np.abs(error) <= tolerance
    losses[matched] = table[nearest[matched]]
    return matched, losses, np.where(matched, error, 0.), alternatives


def formula_text(row):
    names = ('C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I')
    return ''.join(f'{name}{int(n) if n > 1 else ""}' for name, n in zip(names, row) if n) or '-'


ELECTRON = 0.00054858
PROTON_H = 1.00782503207


def annotate_fragments(counts, mz, *, charge=1, tolerance=.002, strict=True):
    """For each peak: the sub-formula of the protonated (charge +1) or deprotonated (-1) molecule whose ion mass is closest to m/z.

    Returns (matched, fragment counts [peaks, len(ELEMENTS)], error in Da, alternatives), like `annotate_losses`.
    Only [M+H]+ and [M-H]- are modelled; other charge carriers need their own element.
    """
    counts = np.asarray(counts, np.int64).copy()
    counts[1] += charge
    mz = np.asarray(mz, np.float64)
    matched, error, alternatives = np.zeros(len(mz), bool), np.zeros(len(mz)), np.zeros(len(mz), np.int32)
    fragments = np.zeros((len(mz), len(ELEMENTS)), np.int16)
    built = subformulas(counts) if counts[1] >= 0 else None
    if built is None or not len(mz):
        return matched, fragments, error, alternatives
    masses, table = built
    if strict:
        keep = plausible(table, neutral=False)
        masses, table = masses[keep], table[keep]
    target = mz + charge * ELECTRON
    low, high = np.searchsorted(masses, target - tolerance, side='left'), np.searchsorted(masses, target + tolerance, side='right')
    alternatives[:] = high - low
    centre = np.clip(np.searchsorted(masses, target), 1, len(masses) - 1)
    nearest = np.where(np.abs(masses[centre] - target) < np.abs(masses[centre - 1] - target), centre, centre - 1)
    error[:] = masses[nearest] - target
    matched[:] = np.abs(error) <= tolerance
    fragments[matched] = table[nearest[matched]]
    return matched, fragments, np.where(matched, error, 0.), alternatives


# Peak annotation as a model input. States: 0 formula hidden (set by the model), 1 adduct not modelled or no sub-formula table,
# 2 no sub-formula at this m/z, 3 exactly one sub-formula in the window, 4 several (the nearest is given).
HIDDEN, UNSUPPORTED_ADDUCT, UNMATCHED, UNIQUE, AMBIGUOUS = range(5)
UNSUPPORTED = ('Na', 'K', 'Ca', 'OTHER', '2+', '3+', '2-')   # metal carriers and multiple charges: fragments are not sub-formulas of M+-H


def supported_adducts(names):
    """Indices of the adduct names whose fragments are read as sub-formulas of the protonated or deprotonated molecule."""
    return [i for i, name in enumerate(names) if not any(tag in name for tag in UNSUPPORTED)]


def window(mz):
    """Mass window of the model-input annotation in Da: 2 mDa plus 5 ppm."""
    return .002 + 5e-6 * np.asarray(mz, np.float64)


def peak_formula_arrays(counts, peak_mz, peak_row, peak_spec, spec_mode, spec_adduct, supported):
    """Fragment formula and lost-piece formula of every peak under each row's molecular formula `counts` [molecules, 119].

    Returns peak_frag and peak_loss [peaks, len(ELEMENTS)] int16 (zeros unless matched) and peak_state [peaks] int64.
    The lost piece is (M+H or M-H) minus the fragment, whatever the acquisition's own adduct. Positive mode is spec_mode 1.
    """
    counts, peak_mz, peak_row = np.asarray(counts, np.int64), np.asarray(peak_mz, np.float64), np.asarray(peak_row)
    positive = (np.asarray(spec_mode) == 1)[peak_spec]
    usable = np.isin(np.asarray(spec_adduct), supported)[peak_spec]
    fragment = np.zeros((len(peak_mz), len(ELEMENTS)), np.int16)
    loss = np.zeros_like(fragment)
    state = np.full(len(peak_mz), UNSUPPORTED_ADDUCT, np.int64)
    order = np.argsort(peak_row, kind='stable')
    bounds = np.searchsorted(peak_row[order], np.arange(len(counts) + 1))
    for row in range(len(counts)):
        members = order[bounds[row]:bounds[row + 1]]
        for charge, chosen in ((1, members[usable[members] & positive[members]]), (-1, members[usable[members] & ~positive[members]])):
            if not len(chosen) or subformulas(counts[row]) is None:
                continue
            matched, found, _, alternatives = annotate_fragments(counts[row], peak_mz[chosen], charge=charge, tolerance=window(peak_mz[chosen]))
            ion = counts[row][list(ELEMENTS)].copy()
            ion[1] += charge
            fragment[chosen] = found
            loss[chosen[matched]] = ion[None] - found[matched]
            state[chosen] = np.where(matched, np.where(alternatives > 1, AMBIGUOUS, UNIQUE), UNMATCHED)
    return dict(peak_frag=fragment, peak_loss=loss, peak_state=state)
