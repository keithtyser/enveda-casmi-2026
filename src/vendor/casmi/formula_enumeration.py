"""Molecular formulas from a measured mass alone, for molecules whose formula is in no table.

Every neutral, even-electron formula over C H N O S P F Cl Br I inside a ppm window that passes loose composition rules:
a whole, non-negative ring-plus-double-bond count; hydrogens at most 2C + N + P + 2 plus an allowance for hypervalent
sulfur and phosphorus; heteroatom-to-carbon ratios and absolute caps wide enough for natural products and drug-like
molecules; at most two of the rarer elements (S, P, F, Cl, Br, I) at once. The rules remove chemistry that small
organic molecules do not have; they are not proof that a listed formula exists as a structure, and a real formula
outside them (a third rare element, more than the caps) is lost. Output rows are atom-count vectors indexed by atomic
number, like the formula table.
"""
import itertools

import numpy as np

MASS = {1: 1.00782503207, 6: 12.0, 7: 14.0030740048, 8: 15.99491461956, 9: 18.99840322, 15: 30.97376163, 16: 31.972071,
        17: 34.96885268, 35: 78.9183371, 53: 126.904473}
CAPS = {7: 12, 8: 30, 16: 4, 15: 3, 9: 9, 17: 6, 35: 4, 53: 3}
RATIO = {7: 1.3, 8: 1.2, 16: .8, 15: .3, 9: 1.5, 17: .8, 35: .8, 53: .5}   # heteroatoms per carbon, at most
RARE = (16, 15, 9, 17, 35, 53)


def enumerate_formulas(mass, *, ppm=10., max_rare=2, limit=20000):
    """[formulas, 119] int64 atom counts of every plausible formula within `ppm` of `mass`, ordered by mass error."""
    if not np.isfinite(mass) or mass <= 12:
        return np.zeros((0, 119), np.int64)
    tolerance = mass * ppm * 1e-6
    found = []
    for rare in itertools.chain.from_iterable(itertools.combinations(RARE, n) for n in range(max_rare + 1)):
        elements = (7, 8) + rare
        ranges = [np.arange(0 if z in (7, 8) else 1, min(CAPS[z], int(mass // MASS[z])) + 1) for z in elements]
        if any(len(r) == 0 for r in ranges):
            continue
        grid = np.stack(np.meshgrid(*ranges, indexing='ij'), -1).reshape(-1, len(elements))
        hetero = grid @ np.asarray([MASS[z] for z in elements])
        grid, hetero = grid[hetero <= mass - 12], hetero[hetero <= mass - 12]
        if not len(grid):
            continue
        carbons = np.arange(1, int(mass // 12) + 1)
        rest = mass - hetero[:, None] - 12. * carbons[None]                      # mass left for hydrogens [combos, carbons]
        hydrogens = np.rint(rest / MASS[1]).astype(np.int64)
        ok = (hydrogens >= 0) & (np.abs(rest - hydrogens * MASS[1]) <= tolerance)
        rows, cols = np.nonzero(ok)
        if not len(rows):
            continue
        c, h, counts = carbons[cols], hydrogens[rows, cols], grid[rows]
        number = dict(zip(elements, counts.T))
        get = lambda z: number.get(z, np.zeros(len(c), np.int64))
        halogens = get(9) + get(17) + get(35) + get(53)
        unsaturation2 = 2 * c + 2 + get(7) + get(15) - h - halogens              # twice the ring-plus-double-bond count
        keep = (unsaturation2 >= 0) & (unsaturation2 % 2 == 0)
        keep &= h <= 2 * c + get(7) + get(15) + 2 + 2 * get(16) + 2 * get(15)    # hypervalent S and P carry extra hydrogens' worth of bonds
        keep &= h + halogens >= .2 * c                                           # not a bare carbon cluster
        for z in elements:
            keep &= counts[:, elements.index(z)] <= np.maximum(np.ceil(RATIO[z] * c), 1 if z in RARE else 0)
        for i in np.flatnonzero(keep):
            row = np.zeros(119, np.int64)
            row[6], row[1] = c[i], h[i]
            for z, n in zip(elements, counts[i]):
                row[z] = n
            found.append(row)
    if not found:
        return np.zeros((0, 119), np.int64)
    table = np.unique(np.stack(found), axis=0)
    error = np.abs(table @ np.asarray([MASS.get(z, 0.) for z in range(119)]) - mass)
    return table[np.argsort(error, kind='stable')][:limit]


def with_table(mass, table, table_mass, *, ppm=10., **options):
    """Enumerated formulas and tabulated formulas of the same window as one array, plus which rows the table holds."""
    low, high = np.searchsorted(table_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
    tabulated = np.asarray(table[low:high], np.int64).reshape(-1, 119)
    both = np.concatenate([tabulated, enumerate_formulas(mass, ppm=ppm, **options)])
    if not len(both):
        return both, np.zeros(0, bool)
    rows, first = np.unique(both, axis=0, return_index=True)
    order = np.argsort(first, kind='stable')
    return rows[order], np.sort(first) < len(tabulated)
