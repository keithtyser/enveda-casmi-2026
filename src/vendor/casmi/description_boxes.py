"""Description boxes computed from the input spectra alone (S271; owner, 2026-11-14 01:05 to 01:07 EST: "offering more
features via more 'text'", "if we give it enough text etc, it can learn to do all its thinking in its internal states",
"via the 'description of the problem'").

Four box kinds. Each is a list of items; the declared-header layout wraps a box as <KIND> ... END (the layout owns the
kind and end tokens, `render` writes only the contents):

FORMULAS    the k best molecular formulas for the neutral mass worked out from the precursor and the adduct, by a scorer
            that reads only the peaks given: per candidate its formula text, the mass error in whole ppm, the share of
            peak intensity (in percent) that a plausible sub-formula of the ion explains, and how many peaks it explains.
PEAKS       one box per candidate (in FORMULAS order; the box names its candidate's place): for each peak a plausible
            sub-formula of the ion fits in the S195 window (2 mDa + 5 ppm), strongest first up to `most`: the peak's m/z
            (whole and thousandths), its fragment formula when exactly one fits ('?' and the count when several do), and
            the lost piece (ion minus fragment) when the fragment is unique. Peaks no sub-formula fits are not listed;
            their numbers stay in the spectrum box.
ISOTOPE     for each peak with an isotope partner: its m/z, the +1 partner's bucket step (partner bucket minus peak bucket;
            carbons ~ 2^-step / 1.0%, coarse by a factor of about 1.4 either way), and the +2 partner's element class by
            position (S, L for chlorine, B for bromine).
TRAJECTORY  across the acquisitions given: their energies, ascending, then for the strongest fragments seen in at least
            two of them, m/z and the intensity bucket in each acquisition ('.' when absent).

Everything is computed from what the row shows: each acquisition's precursor m/z, adduct name, energy and peak list (m/z
to the thousandth, log2 buckets). The same function runs at training and at reading; nothing reads the answer. The ion
the fragments come from is M+H for positive adducts and M-H for negative ones (fragments of dimers and of most
adducts are fragments of the protonated or deprotonated monomer); metal adducts and multiple charges get no PEAKS box.
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np

from casmi import spectrum_likelihood as sl
from casmi.formula_enumeration import enumerate_formulas
from casmi.loss_formulas import ELEMENTS, MASS, UNSUPPORTED, formula_text, window

ELECTRON = 0.00054858
H_MASS = 1.00782503207
ISOTOPE_ONE, ISOTOPE_WINDOW = 1.003355, .003
ISOTOPE_TWO = ((1.9945, 1.996425, 'S'), (1.996425, 1.9975, 'L'), (1.9975, 1.9995, 'B'))      # 34S, 37Cl, 81Br by position
KINDS = ('FORMULAS', 'PEAKS', 'ISOTOPE', 'TRAJECTORY')
UNSEEN = -1.            # evidence of a fragment or lost piece the dictionary never met (its smoothed ratio would be positive,
                        # since the dictionary holds more wrong-formula molecules than right ones, and favour exotic formulas)


@dataclass
class Acquisition:
    """One acquisition as the row shows it: precursor m/z, adduct name, energy in eV (None unknown), peaks in ascending
    m/z with their log2 buckets (0 the base peak)."""
    precursor: float
    adduct: str
    energy: float = None
    mz: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bucket: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    instrument: int = None                       # index in the pack vocabulary, None unknown
    adduct_index: int = None

    @property
    def intensity(self):
        """Relative intensity at the middle of each bucket (bucket b holds (2^-(b+1), 2^-b])."""
        return np.power(2., -(np.asarray(self.bucket, np.float64) + .5))


def charge_of(adduct):
    """+1 or -1 from the adduct name's sign, 0 when it carries a metal or several charges (no fragment table)."""
    if not isinstance(adduct, str) or any(tag in adduct for tag in UNSUPPORTED):
        return 0
    return 1 if adduct.endswith('+') else -1 if adduct.endswith('-') else 0


def acquisitions_from_tokens(tokens, adduct_names):
    """The acquisitions of a scheme-1 spectrum-first row or prefix (casmi.spectrum_likelihood.encode3 and
    casmi.joint_rows): each block SEP UNK UNK <precursor whole, thousandths> <adduct> <instrument> <energy> PK <peaks>,
    read up to the next SEP. Peaks are (whole, thousandths, bucket) triples; tokens with annotation bits are masked."""
    t = [int(x) & sl.TOKEN_MASK for x in tokens]
    out, k = [], 0
    while k + 8 < len(t):
        if not (t[k] == sl.SEP and t[k + 1] == sl.UNK and t[k + 2] == sl.UNK and t[k + 8] == sl.PK):
            k += 1
            continue
        whole, milli, adduct, instrument, energy = t[k + 3], t[k + 4], t[k + 5], t[k + 6], t[k + 7]
        precursor = (whole - sl.WHOLE0) + (milli - sl.MILLI0) / 1000. if whole != sl.UNK else float('nan')
        name = adduct_names[adduct - sl.ADDUCT0] if sl.ADDUCT0 <= adduct < sl.ADDUCT0 + len(adduct_names) else 'OTHER'
        eV = None if energy == sl.ENERGY0 + sl.ENERGY - 1 else 5. * (energy - sl.ENERGY0)
        j, mz, bucket = k + 9, [], []
        while j + 2 < len(t) and sl.WHOLE0 <= t[j] < sl.MILLI0 and sl.MILLI0 <= t[j + 1] < sl.INTENSITY0 and sl.INTENSITY0 <= t[j + 2] < sl.ENERGY0:
            mz.append((t[j] - sl.WHOLE0) + (t[j + 1] - sl.MILLI0) / 1000.)
            bucket.append(t[j + 2] - sl.INTENSITY0)
            j += 3
        index = adduct - sl.ADDUCT0 if sl.ADDUCT0 <= adduct < sl.ADDUCT0 + len(adduct_names) else None
        made = instrument - sl.INSTRUMENT0 if sl.INSTRUMENT0 <= instrument < sl.INSTRUMENT0 + sl.INSTRUMENTS else None
        out.append(Acquisition(precursor, name, eV, np.asarray(mz), np.asarray(bucket, np.int64), made, index))
        k = j
    return out


def neutral_mass(acquisitions):
    """The neutral mass from the first acquisition whose adduct is a formula (casmi.spectrum_likelihood.measured_mass)."""
    for a in acquisitions:
        m = sl.measured_mass(a.precursor, a.adduct) if math.isfinite(a.precursor) else None
        if m is not None:
            return m
    return None


ANSWER_ORDER = (0, 1, 8, 7, 6, 9, 2, 3, 5, 4)          # C H, then by symbol: Br Cl F I N O P S
SYMBOLS = ('C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I')


def answer_text(counts10):
    """A formula as the rows write the answer's (casmi.spectrum_likelihood.formula_head): carbon, hydrogen, then the
    other elements by symbol, every count written ('C10H15N1', 'C1H2O2'), so the model can copy it; '-' when empty."""
    c = np.asarray(counts10, np.int64)
    return ''.join(f'{SYMBOLS[i]}{int(c[i])}' for i in ANSWER_ORDER if c[i] > 0) or '-'


def fold_of(metric_key, folds=2):
    """The cross-fitting fold of a molecule (by its metric key): dictionary k never counts a molecule of fold k."""
    import hashlib
    return int(hashlib.sha1(metric_key.encode()).hexdigest()[:8], 16) % folds


def _counts10(row119):
    return np.asarray(row119, np.int64)[list(ELEMENTS)]


def _ions(cands10, charge):
    ions = np.asarray(cands10, np.int64).copy()
    ions[:, 1] += charge
    return ions


class FragmentTable:
    """Every formula over C H N O S P F Cl Br I up to `limit` Da (caps below, at most two rare-element kinds), sorted by
    mass, with what each use needs: fragment-ion plausibility (S195 `plausible(neutral=False)`) and lost-piece
    plausibility (`plausible(neutral=True)`, which admits tiny inorganic pieces such as water). Built once per process
    (about 10M rows at 600 Da). A peak at or below `limit` is read as a fragment; above it, as the precursor ion minus a
    lost piece at or below `limit`."""
    CAPS = (45, 90, 10, 18, 3, 2, 6, 4, 3, 2)

    def __init__(self, limit=600.):
        import itertools
        self.limit = limit
        caps = np.asarray(self.CAPS)
        C, N, O = (g.ravel() for g in np.meshgrid(np.arange(caps[0] + 1), np.arange(caps[2] + 1), np.arange(caps[3] + 1), indexing='ij'))
        base = C * MASS[0] + N * MASS[2] + O * MASS[3]
        H = np.arange(caps[1] + 1)
        combos = [()]
        for k in (1, 2):
            for kinds in itertools.combinations(range(4, 10), k):
                combos += [tuple(zip(kinds, counts)) for counts in itertools.product(*[range(1, caps[i] + 1) for i in kinds])]
        rows, masses, frag, loss = [], [], [], []
        for combo in combos:
            rare = np.zeros(10, np.int64)
            for i, c in combo:
                rare[i] = c
            rmass = float(rare @ MASS)
            if rmass > limit:
                continue
            m = base[:, None] + H[None] * MASS[1] + rmass
            ci, hi = np.nonzero(m <= limit)
            c, n, o, h = C[ci], N[ci], O[ci], H[hi]
            halogens = rare[6:].sum()
            hetero = n + o + rare[4] + rare[5] + halogens
            rdbe2 = 2 * c - (h + halogens) + (n + rare[5]) + 2
            heavy = c + hetero
            small = (c == 0) & (heavy <= 2)
            f = ((c >= 1) & (rdbe2 >= -1) & (hetero <= c + 3)) | (heavy == 0)
            l = ((c >= 1) & (rdbe2 >= 0) & (hetero <= c + 3)) | small
            keep = f | l
            if not keep.any():
                continue
            block = np.zeros((int(keep.sum()), 10), np.int8)
            block[:, 0], block[:, 1], block[:, 2], block[:, 3] = c[keep], h[keep], n[keep], o[keep]
            block[:, 4:] = rare[4:]
            rows.append(block)
            masses.append(m[ci, hi][keep])
            frag.append(f[keep])
            loss.append(l[keep])
        masses = np.concatenate(masses)
        order = np.argsort(masses, kind='stable')
        self.mass, self.counts = masses[order], np.concatenate(rows)[order]
        self.fragment, self.loss = np.concatenate(frag)[order], np.concatenate(loss)[order]

    def window(self, low, high):
        return np.searchsorted(self.mass, low, 'left'), np.searchsorted(self.mass, high, 'right')


_FRAGMENTS = {}


def fragment_table(limit=600.):
    """The process's FragmentTable (built on first use; build it before forking workers so they share it)."""
    if limit not in _FRAGMENTS:
        _FRAGMENTS[limit] = FragmentTable(limit)
    return _FRAGMENTS[limit]


def candidate_fits(cands10, acquisition, *, top=30, floor=.02, tables=None):
    """For every candidate and read peak: how many plausible fragment sub-formulas of the candidate's ion fall inside the
    S195 window, and the one nearest in mass; whether the candidate was searched completely.

    The read peaks are the `top` strongest at or above `floor` (bucket midpoints) below the precursor - 0.5. A peak at
    or below the fragment table's limit is matched as a fragment; above it, as ion minus a plausible lost piece (whose
    own mass is at most the limit; the fragment then follows). Returns (read peak indices, counts [C, J], nearest
    [C, J, 10] fragment counts, searched [C]), or None when the adduct has no fragment table. `searched` is False for a
    candidate when a read peak is above the limit and its lost piece would be too (the search is then incomplete:
    a count of 0 there does not mean nothing fits). `tables`: a FragmentTable (default: the process's 600 Da table)."""
    charge = charge_of(acquisition.adduct)
    if not charge or not len(acquisition.mz):
        return None
    table = tables if isinstance(tables, FragmentTable) else fragment_table()
    mz, intensity = np.asarray(acquisition.mz, np.float64), acquisition.intensity
    below = mz < acquisition.precursor - .5 if math.isfinite(acquisition.precursor) else np.ones(len(mz), bool)
    read = np.argsort(-intensity, kind='stable')
    read = read[below[read] & (intensity[read] >= floor)][:top]
    ions = np.maximum(_ions(cands10, charge), 0)
    ion_mass = ions @ MASS
    counts = np.zeros((len(ions), len(read)), np.int64)
    nearest = np.zeros((len(ions), len(read), 10), np.int64)
    searched = np.ones(len(ions), bool)
    target = mz[read] + charge * ELECTRON
    tol = window(mz[read])
    for j in range(len(read)):
        if target[j] <= table.limit:
            lo, hi = table.window(target[j] - tol[j], target[j] + tol[j])
            pick = np.flatnonzero(table.fragment[lo:hi]) + lo
            if not len(pick):
                continue
            entries = table.counts[pick].astype(np.int64)
            entries = entries[np.argsort(np.abs(table.mass[pick] - target[j]), kind='stable')]
            ok = (entries[None] <= ions[:, None]).all(2)
            counts[:, j] = ok.sum(1)
            nearest[:, j] = entries[ok.argmax(1)]
            continue
        lost = ion_mass - target[j]                                     # per candidate
        if lost.min() - tol[j] > table.limit:
            searched &= ~(lost - tol[j] > table.limit)
            continue
        searched &= ~(lost - tol[j] > table.limit)
        lo, hi = table.window(lost.min() - tol[j], lost.max() + tol[j])
        pick = np.flatnonzero(table.loss[lo:hi]) + lo
        if not len(pick):
            continue
        pieces, pmass = table.counts[pick].astype(np.int64), table.mass[pick]
        fragments = ions[:, None, :] - pieces[None]                     # [C, P, 10]
        ok = (np.abs(pmass[None] - lost[:, None]) <= tol[j]) & (fragments >= 0).all(2) & (pieces[None].sum(2) > 0)
        if not ok.any():
            continue
        # the fragment must itself be a plausible ion (rings and double bonds, heteroatoms against carbons)
        f = fragments
        halogens = f[:, :, 6:].sum(2)
        hetero = f[:, :, 2:4].sum(2) + f[:, :, 4] + f[:, :, 5] + halogens
        rdbe2 = 2 * f[:, :, 0] - (f[:, :, 1] + halogens) + (f[:, :, 2] + f[:, :, 5]) + 2
        ok &= (f[:, :, 0] >= 1) & (rdbe2 >= -1) & (hetero <= f[:, :, 0] + 3)
        err = np.where(ok, np.abs(pmass[None] - lost[:, None]), np.inf)
        best = err.argmin(1)
        counts[:, j] = ok.sum(1)
        nearest[:, j] = fragments[np.arange(len(ions)), best]
    return read, counts, nearest, searched


@dataclass
class Formulas:
    """The scorer's result: the k best candidates [(counts10, ppm error, explained share, peaks explained, evidence,
    searched)], how many formulas the enumeration found in the window, and how many it scored."""
    best: list
    found: int
    scored: int


def score_formulas(acquisitions, *, ppm=10., candidates=200, k=3, dictionary=None, tables=None):
    """The k best formulas for the given acquisitions (all of them; the caller passes only what the row shows).

    Candidates: casmi.formula_enumeration (neutral, even-electron, loose composition rules, at most two rare-element
    kinds) within `ppm` of the neutral mass (+ the half-thousandth the precursor token rounds away), ordered by
    rare-element kinds then mass error, the first `candidates` scored: the searched domain. Evidence, summed over the
    acquisitions with a fragment table: with a casmi.formula_dictionary.FormulaDictionary, each read peak's nearest
    fragment and its lost piece scored as sqrt(relative intensity) x log(right / wrong) (the dictionary's own score; a
    piece it never met scores UNSEEN);
    without one, the explained share. Ties (and acquisitions without a fragment table, such as metal adducts): fewer
    rare-element kinds, then smaller mass error. Nothing here reads a label. Empty when the mass is unknown or nothing
    is in the window."""
    mass = neutral_mass(acquisitions)
    if mass is None:
        return Formulas([], 0, 0)
    table = enumerate_formulas(mass, ppm=ppm + 1e6 * .0005 / mass)
    if not len(table):
        return Formulas([], 0, 0)
    cands = np.stack([_counts10(r) for r in table])
    errors = (cands @ MASS - mass) / mass * 1e6
    order = np.lexsort((np.abs(errors), (cands[:, 4:] > 0).sum(1)))[:candidates]
    found = len(cands)
    cands, errors = cands[order], errors[order]
    evidence, explained, total, count = np.zeros(len(cands)), np.zeros(len(cands)), 0., np.zeros(len(cands), np.int64)
    searched = np.ones(len(cands), bool)
    ratio = {}
    for a in acquisitions:
        made = candidate_fits(cands, a, tables=tables)
        if made is None:
            continue
        read, fits, nearest, ok = made
        searched &= ok
        charge = charge_of(a.adduct)
        weight = a.intensity[read]
        total += weight.sum()
        hit = fits > 0
        explained += hit @ weight
        count += hit.sum(1)
        if dictionary is None:
            continue
        ions = _ions(cands, charge)
        for c, j in zip(*np.nonzero(hit)):
            frag = tuple(int(v) for v in nearest[c, j])
            loss = tuple(int(v) for v in ions[c] - nearest[c, j])
            for key in ((charge, 'F', frag), (charge, 'L', loss)):
                if key not in ratio:
                    seen = dictionary.right.get(key, 0) + dictionary.wrong.get(key, 0)
                    ratio[key] = dictionary.ratio(key) if seen else UNSEEN
            evidence[c] += np.sqrt(weight[j]) * (ratio[(charge, 'F', frag)] + ratio[(charge, 'L', loss)])
    share = explained / total if total > 0 else np.zeros(len(cands))
    score = evidence if dictionary is not None else share
    pick = np.lexsort((np.arange(len(cands)), -np.round(score, 6)))[:k]          # ties: fewer rare-element kinds, then smaller error
    return Formulas([(cands[i], float(errors[i]), float(share[i]), int(count[i]), float(score[i]), bool(searched[i])) for i in pick], found, len(cands))


def peak_annotations(counts10, acquisitions, *, most=10, tables=None, every_loss=False):
    """[(m/z, sign, fragment text or None, alternatives, loss text or None)] of the read peaks, over every given
    acquisition with a fragment table, that a plausible sub-formula of the candidate's ion fits: strongest first, a peak
    seen in several acquisitions (3 mDa, same polarity) once, from the acquisition where it is strongest. The fragment
    only when exactly one fits within the searched domain; the lost piece then too, when it has no more heavy atoms than
    the fragment (the smaller piece is the informative one), or always with `every_loss`. None when no acquisition could
    be searched (table limit)."""
    found, any_searched = [], False
    for a in acquisitions:
        made = candidate_fits(np.asarray([counts10]), a, tables=tables)
        if made is None:
            continue
        read, fits, nearest, searched = made
        if not searched[0]:
            continue
        any_searched = True
        charge = charge_of(a.adduct)
        ion = _ions(np.asarray([counts10]), charge)[0]
        for j, i in enumerate(read):
            n = int(fits[0, j])
            if not n:
                continue
            if n == 1:
                f = nearest[0, j]
                loss = ion - f
                small = loss.sum() > 0 and (every_loss or (loss[0] + loss[2:].sum()) <= (f[0] + f[2:].sum()))
                found.append((int(a.bucket[i]), float(a.mz[i]), charge, answer_text(f), 1, answer_text(loss) if small else None))
            else:
                found.append((int(a.bucket[i]), float(a.mz[i]), charge, None, n, None))
    if not any_searched:
        return None
    found.sort(key=lambda x: (x[0], x[1]))
    out, seen = [], []
    for _, mz, charge, fragment, n, loss in found:
        if any(abs(mz - m) <= .003 and charge == c for m, c in seen):
            continue
        seen.append((mz, charge))
        out.append((mz, charge, fragment, n, loss))
        if len(out) >= most:
            break
    return out


C13_SHARE = .010816


def carbon_range(step):
    """(low, high) carbons for a +1 partner `step` buckets weaker than its peak: buckets hold factors of two, so the
    ratio lies in (2^-(step+1), 2^-(step-1)); carbons = ratio / 1.0816%, capped to 1..99."""
    low = max(1, int(math.floor(2. ** -(step + 1) / C13_SHARE)))
    high = min(99, int(math.ceil(2. ** -(step - 1) / C13_SHARE)))
    return low, high


def isotope_notes(acquisitions, *, most=8):
    """[(m/z, carbon range or None, +2 class or None)] of peaks with an isotope partner, over every given acquisition,
    strongest first (a peak seen in several acquisitions once, from the one where it is strongest), at most `most`.
    A +1 partner must be weaker than its peak (step >= 1); the carbon range is coarse (factor-of-two buckets). A +2
    partner counts when its bucket is within 7 of the peak; its class is by position at the thousandth (S, L chlorine,
    B bromine), which overlap near their borders: the first that fits is written."""
    found = []
    for a in acquisitions:
        mz, bucket = np.asarray(a.mz, np.float64), np.asarray(a.bucket, np.int64)
        for i in range(len(mz)):
            one = np.flatnonzero(np.abs(mz - mz[i] - ISOTOPE_ONE) <= ISOTOPE_WINDOW)
            carbons = None
            if len(one):
                j = one[np.argmin(bucket[one])]
                if bucket[j] > bucket[i]:
                    carbons = carbon_range(int(bucket[j] - bucket[i]))
            two = None
            for lo, hi, name in ISOTOPE_TWO:
                near = np.flatnonzero((mz - mz[i] >= lo - 5e-4) & (mz - mz[i] < hi + 5e-4) & (bucket - bucket[i] <= 7))
                if len(near):
                    two = name
                    break
            if carbons is not None or two is not None:
                found.append((int(bucket[i]), float(mz[i]), carbons, two))
    found.sort(key=lambda x: (x[0], x[1]))
    out, seen = [], []
    for _, mz, carbons, two in found:
        if any(abs(mz - m) <= .003 for m in seen):
            continue
        seen.append(mz)
        out.append((mz, carbons, two))
        if len(out) >= most:
            break
    return out


def energy_trajectory(acquisitions, *, most=6, tolerance=.003):
    """(adduct index, instrument, energies ascending, [(m/z, [bucket or None per acquisition])]) for the largest group of
    acquisitions with the same adduct, instrument and polarity (at least two with known energies; ties: the group of the
    earliest acquisition), the strongest fragments seen in at least two of them; None when no group qualifies."""
    groups = {}
    for a in acquisitions:
        if len(a.mz) and a.energy is not None:
            groups.setdefault((a.adduct, a.instrument, charge_of(a.adduct) or a.adduct[-1:]), []).append(a)
    groups = [g for g in groups.values() if len(g) >= 2]
    if not groups:
        return None
    same = sorted(max(groups, key=len), key=lambda a: a.energy)
    pool = sorted((int(b), float(m)) for a in same for m, b in zip(a.mz, a.bucket))
    rows, taken = [], []
    for b, m in pool:
        if any(abs(m - t) <= tolerance for t in taken):
            continue
        seen = []
        for a in same:
            hit = np.flatnonzero(np.abs(a.mz - m) <= tolerance)
            seen.append(int(a.bucket[hit[np.argmin(a.bucket[hit])]]) if len(hit) else None)
        if sum(x is not None for x in seen) >= 2:
            rows.append((m, seen))
            taken.append(m)
        if len(rows) >= most:
            break
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    return same[0].adduct_index, same[0].instrument, [a.energy for a in same], rows


def describe(acquisitions, *, k=3, most=10, diff_most=6, iso_most=4, trajectory_most=5, dictionary=None, tables=None, **search):
    """{kind: contents} of every box the given acquisitions support; a kind with nothing to say is left out. Pass only
    the acquisitions the row shows, after acquisition selection: a spectrum that is wanted or dropped must not be
    described (every box is recomputed without it).

    FORMULAS (best [(text, ppm int, explained percent, peaks explained, evidence int, searched)], found, scored).
    PEAKS [per candidate: [(m/z, sign, fragment, alternatives, loss)] or None (search incomplete)] over all acquisitions
    with a fragment table: the first candidate's `most` strongest annotated peaks, and for each further candidate only
    the peaks whose annotation differs from the first's (at most `diff_most`; empty: they agree). ISOTOPE [(m/z, carbon
    range, +2 class)] over all acquisitions. TRAJECTORY (adduct index, instrument, energies, rows)."""
    boxes = {}
    scored = score_formulas(acquisitions, k=k, dictionary=dictionary, tables=tables, **search)
    if scored.best:
        boxes['FORMULAS'] = ([(answer_text(c), int(round(e)), int(round(100 * s)), n, int(round(v)), ok) for c, e, s, n, v, ok in scored.best],
                             scored.found, scored.scored)
        if any(charge_of(a.adduct) and len(a.mz) for a in acquisitions):
            first = peak_annotations(scored.best[0][0], acquisitions, most=10 ** 6, tables=tables)
            known = {(round(m, 3), c): (f, n) for m, c, f, n, _ in (first or [])}
            boxes['PEAKS'] = [first[:most] if first is not None else None]
            for c, *_ in scored.best[1:]:
                other = peak_annotations(c, acquisitions, most=10 ** 6, tables=tables)
                boxes['PEAKS'].append(None if other is None else [x for x in other if known.get((round(x[0], 3), x[1])) != (x[2], x[3])][:diff_most])
    notes = isotope_notes(acquisitions, most=iso_most)
    if notes:
        boxes['ISOTOPE'] = notes
    trajectory = energy_trajectory(acquisitions, most=trajectory_most)
    if trajectory:
        boxes['TRAJECTORY'] = trajectory
    return boxes


SCHEME1_ROOM, SCHEME1_DECLARATION, SCHEME1_FRAMING, SCHEME1_MOST = 407, 10, 2, 40     # 654 positions - 247 kept for the answer


def formula_tokens(counts10):
    """Scheme-1 tokens of a formula exactly as the answer's formula part is written (casmi.spectrum_likelihood.
    structure_tokens of 'C20H15N3O2|...': each symbol as characters, each count one whole-number token), without the
    bar; None when a count is out of range."""
    made = sl.structure_tokens(answer_text(counts10) + '|')
    return made[:-1] if made else None


def candidates_tokens(acquisitions, dictionary, *, k=3, most=SCHEME1_MOST):
    """Content tokens of the compact CANDIDATES box: the k best formulas, each spelled as the answer spells its formula
    (`formula_tokens`) and followed by ';' ('!' before the ';' when its sub-formula search was incomplete); formulas
    dropped from the end until at most `most` tokens remain; [] when there is none."""
    scored = score_formulas(acquisitions, k=k, dictionary=dictionary)
    parts = []
    for c, *_, ok in scored.best:
        spelled = formula_tokens(c)
        if spelled:
            parts.append(spelled + ([] if ok else _text('!')) + _text(';'))
    while parts and sum(len(x) for x in parts) > most:
        parts.pop()
    return [t for x in parts for t in x]


def annotation_tokens(entries, scheme=1):
    """Content tokens of an ANNOTATION box from peak_annotations entries, in their order (strongest first): per peak its
    m/z as the scheme writes peaks (scheme 1: whole + thousandths; scheme 2: whole + ten-thousandths), then the fragment
    formula and, after '-', the lost piece, both spelled as the answer's formula is (count tokens), then ';'. A peak
    several formulas fit (within the searched domain) is written '?' and the count. Returns a list per entry, so a caller
    can stop at its room."""
    out = []
    for mz, _, fragment, alternatives, loss in entries:
        if scheme == 2:
            from casmi import tokens2 as t2
            head, spell, char, count = t2.mass_pair(mz), t2.formula_tokens, t2.char, t2.WHOLE0
        else:
            head = list(sl.milli_pair(mz))
            spell = lambda text: (sl.structure_tokens(text + '|') or [None])[:-1] or None
            char, count = (lambda c: sl.BYTE0 + ord(c) - 32), sl.WHOLE0
        if head is None:
            continue
        if fragment:
            body = spell(fragment)
            if not body:
                continue
            if loss:
                lost = spell(loss)
                body = body + ([char('-')] + lost if lost else [])
        else:
            body = [char('?'), count + min(int(alternatives), 999)]
        out.append(list(head) + body + [char(';')])
    return out


SCHEME1_ANNOTATED = 16


def scheme1_boxes(prefix_tokens, adduct_names, dictionary, *, room=SCHEME1_ROOM, declaration=SCHEME1_DECLARATION, framing=SCHEME1_FRAMING,
                  most=SCHEME1_MOST, annotated=SCHEME1_ANNOTATED):
    """[(box kind name, content tokens)] for one scheme-1 row or query, the single function training rows and the reader
    share. `prefix_tokens`: the legacy prefix the row shows (tokens[:start] of an f3 row, or the reader's joined prefix);
    every box is computed from its blocks only.

    CANDIDATES (the k best formulas) when len(prefix) + declaration + framing + box <= room; then ANNOTATION: the read
    peaks under the first candidate (strongest first, at most `annotated`), each m/z, fragment formula and lost piece
    (`annotation_tokens`), as many whole entries as the remaining room holds (none: no box). Without room for
    CANDIDATES there is no box at all. The caller passes the dictionary of the row's own fold for a fitting row
    (cross-fitting) and dictionary 0 for a query."""
    acquisitions = acquisitions_from_tokens(prefix_tokens, adduct_names)
    scored = score_formulas(acquisitions, k=3, dictionary=dictionary)
    parts = []
    for c, *_, ok in scored.best:
        spelled = formula_tokens(c)
        if spelled:
            parts.append(spelled + ([] if ok else _text('!')) + _text(';'))
    while parts and sum(len(x) for x in parts) > most:
        parts.pop()
    box = [t for x in parts for t in x]
    left = room - len(prefix_tokens) - declaration - framing - len(box)
    if not box or left < 0:
        return []
    out = [('CANDIDATES', box)]
    entries = peak_annotations(scored.best[0][0], acquisitions, most=annotated, every_loss=True)
    left -= framing
    if entries:
        body = []
        for entry in annotation_tokens(entries, scheme=1):
            if len(body) + len(entry) > left:
                break
            body += entry
        if body:
            out.append(('ANNOTATION', body))
    return out


def acquisitions_from_tokens2(tokens, adduct_names):
    """The acquisitions of a scheme-2 row or prefix (casmi.tokens2): every ACQ block (ACQ <precursor W F> <adduct>
    <instrument> <energy> <polarity> <charge> PK <peaks>), peaks to the ten-thousandth with their buckets."""
    from casmi import tokens2 as t2
    t = [int(x) for x in tokens]
    out = []
    for at in [i for i, x in enumerate(t) if x == t2.ACQ]:
        try:
            block, _ = t2._block(t, at)
        except (ValueError, IndexError):
            continue
        name = adduct_names[block['adduct']] if 0 <= block['adduct'] < len(adduct_names) else 'OTHER'
        energy = None if block['energy'] == t2.ENERGY - 1 else 5. * block['energy']
        mz = np.asarray([m for m, _ in block['peaks']], np.float64)
        bucket = np.asarray([b for _, b in block['peaks']], np.int64)
        out.append(Acquisition(block['precursor'] if block['precursor'] is not None else float('nan'), name, energy, mz, bucket,
                               block['instrument'], block['adduct']))
    return out


SCHEME2_MOST, SCHEME2_ANNOTATED = 60, 32


def scheme2_boxes(prefix_tokens, adduct_names, dictionary, *, room=None, most=SCHEME2_MOST, annotated=SCHEME2_ANNOTATED, acquisitions=None):
    """[(box kind name, content tokens in casmi.tokens2's vocabulary)] for one scheme-2 row or query: CANDIDATES (the
    three best formulas, each `tokens2.formula_tokens` of the answer-style text, then ';', '!' before it for an
    incomplete search; at most `most` tokens) and ANNOTATION under the first candidate (per read peak, strongest first,
    at most `annotated`: its mass pair, fragment formula, '-' and lost piece, ';'; '?' and a count when several fit).
    `room`: tokens the boxes may take in all (None: only the caps). `acquisitions`: pass them directly instead of
    parsing `prefix_tokens` (the same function for a builder that holds packed peaks). Dictionary: the row's own fold
    for a fitting row, dictionary 0 for a query."""
    from casmi import tokens2 as t2
    if acquisitions is None:
        acquisitions = acquisitions_from_tokens2(prefix_tokens, adduct_names)
    scored = score_formulas(acquisitions, k=3, dictionary=dictionary)
    parts = []
    for c, *_, ok in scored.best:
        spelled = t2.formula_tokens(answer_text(c))
        if spelled:
            parts.append(spelled + ([] if ok else [t2.char('!')]) + [t2.char(';')])
    while parts and sum(len(x) for x in parts) > most:
        parts.pop()
    box = [t for x in parts for t in x]
    if not box or (room is not None and len(box) > room):
        return []
    out = [('CANDIDATES', box)]
    left = None if room is None else room - len(box)
    entries = peak_annotations(scored.best[0][0], acquisitions, most=annotated, every_loss=True)
    if entries:
        body = []
        for entry in annotation_tokens(entries, scheme=2):
            if left is not None and len(body) + len(entry) > left:
                break
            body += entry
        if body:
            out.append(('ANNOTATION', body))
    return out


def hill_text(counts10):
    """A formula in Hill order without written ones ('C10H15N', 'C9H8BrClN2O'): the common chemistry spelling."""
    c = np.asarray(counts10, np.int64)
    order = (0, 1) + tuple(sorted(range(2, 10), key=lambda i: SYMBOLS[i]))
    return ''.join(f'{SYMBOLS[i]}{int(c[i]) if c[i] > 1 else ""}' for i in order if c[i] > 0) or '-'


def text_description(acquisitions, dictionary, *, style='head', annotated=24, k=3, whole=False):
    """The CANDIDATES and ANNOTATION boxes as plain English for a text model (Qwen), from the given acquisitions only.
    `style`: 'head' writes formulas as the scheme-1/2 answers do ('C10H15N1'), 'hill' as chemists do ('C10H15N'); use
    the style the model's own answer uses. Two lines; '' when no formula is in the window. `whole`: every number a whole
    number (m/z in 0.0001 Da, mass error in 0.1 ppm), as the Qwen rows of S276 write them."""
    spell = answer_text if style == 'head' else hill_text
    scored = score_formulas(acquisitions, k=k, dictionary=dictionary)
    if not scored.best:
        return ''
    err = (lambda e: f'{round(e * 10):+d} tenths of a ppm') if whole else (lambda e: f'{e:+.1f} ppm')
    at = (lambda mz: f'{round(mz * 10000)}') if whole else (lambda mz: f'{mz:.4f}')
    items = [f'{spell(c)} ({err(e)}, explains {100 * s:.0f}% of fragment intensity{"" if ok else ", search incomplete"})'
             for c, e, s, _, _, ok in scored.best]
    more = f'; {scored.found - scored.scored} further formulas in the mass window were not scored' if scored.found > scored.scored else ''
    lines = ['Candidate molecular formulas from the precursor mass and the fragments, best first: ' + '; '.join(items) + more + '.']
    entries = peak_annotations(scored.best[0][0], acquisitions, most=annotated, every_loss=True) or []
    if entries:
        def piece(text):
            return spell(_counts_of_answer(text)) if text else ''
        parts = []
        for mz, charge, fragment, n, loss in entries:
            sign = '+' if charge > 0 else '-'
            if fragment:
                parts.append(f'm/z {at(mz)} = {piece(fragment)}{sign}' + (f' (lost {piece(loss)})' if loss else ''))
            else:
                parts.append(f'm/z {at(mz)}: {n} formulas fit')
        lines.append(f'Fragment formulas if the molecule is {spell(scored.best[0][0])}, strongest peaks first: ' + '; '.join(parts) + '.')
    return '\n'.join(lines)


def _counts_of_answer(text):
    v = np.zeros(10, np.int64)
    for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', text):
        v[SYMBOLS.index(e)] += int(n) if n else 1
    return v


def _text(s):
    return [sl.BYTE0 + ord(c) - 32 for c in s]


def _mz(value):
    return list(sl.milli_pair(value))


def render(kind, contents, *, place=None, signs=False):
    """Scheme-1 tokens of one box's contents (no kind or end token: the layout writes those). Text is printable
    characters, m/z a (whole, thousandths) pair, buckets intensity tokens, energies energy tokens, the adduct and the
    instrument their own tokens. `place`: a PEAKS box's candidate place in FORMULAS (1-based), written first. `signs`:
    write each PEAKS entry's polarity (+/-), for rows that hold both.

    FORMULAS: 'C9H11N1O2 +1 87 +12;' per candidate (formulas as the answer writes them: `answer_text`) (text, ppm, explained percent, evidence; '!' after the text when its
    sub-formula search was incomplete), then '>N;' when the window held N formulas beyond the scored ones.
    PEAKS: '#1;' then per peak <m/z> 'C7H7;' or 'C8H10N1-C1H2O2;' (fragment, lost piece) or '?3;' (several fit); a box
    of '!' says the search was incomplete. ISOTOPE: <m/z> 'C6-23' (+1 partner) '+2L' ';'. TRAJECTORY: <adduct>
    <instrument> <energies> ';' then per fragment <m/z> <bucket or '.' per acquisition> ';'."""
    out = []
    if kind == 'FORMULAS':
        best, found, scored = contents
        for text, error, share, _, evidence, searched in best:
            out += _text(f'{text}{"" if searched else "!"} {error:+d} {share} {evidence:+d};')
        if found > scored:
            out += _text(f'>{found - scored};')
    elif kind == 'PEAKS':
        if place is not None:
            out += _text(f'#{place};')
        if contents is None:
            return out + _text('!;')
        for mz, charge, fragment, alternatives, loss in contents:
            out += _mz(mz)
            sign = ('+' if charge > 0 else '-') if signs else ''
            out += _text(sign + (f'{fragment}' + (f'-{loss}' if loss else '') if fragment else f'?{alternatives}') + ';')
    elif kind == 'ISOTOPE':
        for mz, carbons, two in contents:
            out += _mz(mz)
            out += _text((f'C{carbons[0]}-{carbons[1]}' if carbons else '') + (f'+2{two}' if two else '') + ';')
    elif kind == 'TRAJECTORY':
        adduct, instrument, energies, rows = contents
        out += [sl.ADDUCT0 + adduct if adduct is not None else sl.ADDUCT_UNKNOWN, sl.INSTRUMENT0 + instrument if instrument is not None else sl.INSTRUMENT_UNKNOWN]
        out += [sl.energy_token(e) for e in energies] + _text(';')
        for mz, seen in rows:
            out += _mz(mz) + [sl.INTENSITY0 + b if b is not None else sl.BYTE0 + ord('.') - 32 for b in seen] + _text(';')
    else:
        raise ValueError(f'unknown box kind {kind!r}')
    return out


def rendered(acquisitions, **options):
    """[(kind, tokens)] of every box `describe` gives, in KINDS order, PEAKS once per candidate (place written inside)."""
    boxes = describe(acquisitions, **options)
    signs = len({charge_of(a.adduct) for a in acquisitions if charge_of(a.adduct)}) > 1
    out = []
    for kind in KINDS:
        if kind not in boxes:
            continue
        if kind == 'PEAKS':
            out += [('PEAKS', render('PEAKS', p, place=i + 1, signs=signs)) for i, p in enumerate(boxes['PEAKS'])]
        else:
            out.append((kind, render(kind, boxes[kind])))
    return out
