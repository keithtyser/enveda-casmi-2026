"""Spectrum likelihood model SL: log P(spectrum | structure, adduct, energy, instrument), learned on the contest's spectra
(owner request, November 12; docs/representations.md S213).

One decoder-only transformer reads a row

    BOS <structure bytes> SEP <neutral mass: whole Da, mDa> <adduct> <instrument> <energy> PK <peaks> EOS

The structure is RDKit canonical SMILES without stereochemistry (the metric ignores it); the mass is the structure's own
monoisotopic mass. Peaks are the `MAX_PEAKS` tallest at or above `FLOOR` of the base peak after points that round to the
same mDa are summed, written in ascending m/z, each as whole m/z, mDa and a log2 intensity bucket. A candidate's score
for one spectrum is the summed log-probability of the peak tokens and EOS given everything before them.
"""
import math

import numpy as np

from casmi import peak_curation

PAD, BOS, SEP, PK, EOS, UNK = range(6)
BYTE0, BYTES = 6, 95                       # printable ASCII 32..126
WHOLE0, WHOLE = BYTE0 + BYTES, 2000        # whole m/z (or Da) 0..1999
MILLI0, MILLI = WHOLE0 + WHOLE, 1000       # thousandths 0..999
INTENSITY0, INTENSITY = MILLI0 + MILLI, 8  # bucket b: relative intensity in (2^-(b+1), 2^-b]; the last bucket is open
ENERGY0, ENERGY = INTENSITY0 + INTENSITY, 42   # 5 eV steps 0..40 (200 eV and above in 40), 41 unknown
ADDUCT0, ADDUCTS = ENERGY0 + ENERGY, 64        # adduct index in the pack vocabulary
INSTRUMENT0, INSTRUMENTS = ADDUCT0 + ADDUCTS, 16
VOCAB = INSTRUMENT0 + INSTRUMENTS
FINE0, FINE = VOCAB, 10000                 # ten-thousandths 0..9999: with fine=True they stand where the thousandths tokens stand (S215)
VOCAB_FINE = FINE0 + FINE
MAX_PEAKS, FLOOR, MAX_STRUCTURE = 48, .01, 256
CONTEXT = 1 + MAX_STRUCTURE + 7 + 3 * MAX_PEAKS + 1


# Isotope annotations (owner, 2026-11-12: "add the carbon count and halogen flags to the model"; S216). A row built with
# notes carries one whole number per peak in the high bits of its intensity token (token | note << NOTE_SHIFT):
# bits 0-5 the carbons implied by a +1 partner (1..63, 0 none), bits 6-7 the +2 partner's element by position (1 sulfur-like,
# 2 chlorine-like, 3 bromine-like, 0 none).
NOTE_SHIFT, TOKEN_MASK = 16, 0xFFFF
ISO_C13, ISO_PASS, ISO_ONE, ISO_ONE_WINDOW = .010816, .93, 1.003355, .003      # 13C per carbon; share of the +1 ion the timsTOF isolation passes (measured)
ISO_TWO = (1.9945, 1.9995)                                                     # 34S 1.99580, 37Cl 1.99705, 81Br 1.99795
ISO_TWO_CUTS = (1.996425, 1.997500)                                            # halfway between the three


def isotope_notes(mz, intensity):
    """(parent side, child side) annotation codes for every point of one acquisition, in the order given.

    +1: the taller of the first two points within 3 mDa of m/z + 1.003355, when it is above zero and at most 0.9 of the
    point: carbons = its ratio / (1.0816% x 0.93), rounded, 1 to 63. +2: the same within 1.9945 to 1.9995 with a ratio
    of 1% to 150%: the element by where it sits (sulfur below 1.99643, chlorine to 1.99750, bromine above). The parent
    side puts the code on the lower point (it needs the whole spectrum); the child side puts it on the partner, for the
    tallest parent that claims it, so a row read in ascending m/z learns it only after reading the partner."""
    mz, weight = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    order = np.argsort(mz, kind='stable')
    m, v = mz[order], weight[order]
    n = len(m)
    parent, child = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for shift, (low, high) in ((0, (ISO_ONE - ISO_ONE_WINDOW, ISO_ONE + ISO_ONE_WINDOW)), (6, ISO_TWO)):
        a, b = np.searchsorted(m, m + low, 'left'), np.searchsorted(m, m + high, 'right')
        has = np.flatnonzero((b > a) & (v > 0))
        if not len(has):
            continue
        first, second = a[has], np.minimum(a[has] + 1, b[has] - 1)
        partner = np.where(v[second] > v[first], second, first)
        ratio = v[partner] / v[has]
        if shift == 0:
            good = (ratio > 0) & (ratio <= .9)
            code = np.clip(np.rint(ratio / (ISO_C13 * ISO_PASS)), 1, 63).astype(np.int64)
        else:
            good = (ratio >= .01) & (ratio <= 1.5)
            gap = m[partner] - m[has]
            code = np.where(gap < ISO_TWO_CUTS[0], 1, np.where(gap < ISO_TWO_CUTS[1], 2, 3)).astype(np.int64)
        has, partner, code = has[good], partner[good], code[good] << shift
        parent[has] |= code
        rank = np.argsort(v[has], kind='stable')                              # the tallest parent writes last
        held = np.zeros(n, np.int64)
        held[partner[rank]] = code[rank]
        child |= held
    back = np.empty(n, np.int64)
    back[order] = np.arange(n)
    return parent[back], child[back]


def structure_text(smiles, form='smiles'):
    """The structure as the rows write it, or None when it cannot be written. form 'smiles': RDKit canonical SMILES
    without stereochemistry; 'smiles:formula' and 'smiles:scaffold:formula' put the formula (S219) and the ring scaffold
    (S223) before it; 'skeleton' is the generic ring skeleton alone (S226, None without a ring). 'tree:<root>' or
    'tree:<root>:masses': the S-expression of the block tree
    (casmi.tree_text, S218; root heaviest, spine, branching or centre), with a whole-number mass per part when asked."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    if form == 'skeleton':                                       # the ring skeleton alone, as the target of its own task (S226)
        return ring_skeleton(smiles) or None
    if form in ('smiles:formula', 'smiles:scaffold:formula'):    # the formula first, then the structure: 'C10H15N1|NCCCCc1ccccc1'
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return None
        text = Chem.MolToSmiles(mol, isomericSmiles=False)
        if form == 'smiles:scaffold:formula':                    # and the ring scaffold between them (S223): 'C10H15N1|c1ccccc1|NCCCCc1ccccc1'
            text = scaffold_of(text) + '|' + text
        return formula_head(mol) + '|' + text
    if form and form != 'smiles':
        from casmi.tree_text import tree_text
        kind, root, *rest = form.split(':')
        if kind != 'tree' or rest not in ([], ['masses']):
            raise ValueError(f'unknown structure form {form!r}')
        return tree_text(smiles, masses=bool(rest), root=root)
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


def scaffold_of(smiles):
    """Murcko scaffold of a structure (its rings and the chains between them, stereo-free, canonical); '' when it has no ring."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def ring_skeleton(smiles):
    """Generic ring skeleton of a structure: its Murcko scaffold with every atom a carbon and every bond single, and
    what that leaves hanging off the rings (a former C=O) removed; '' when it has no ring or does not parse."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ''
    Chem.RemoveStereochemistry(mol)
    generic = MurckoScaffold.GetScaffoldForMol(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol)))
    return Chem.MolToSmiles(generic)


def formula_head(mol, atoms=None):
    """Element counts of a molecule as text, every count written: carbon, hydrogen, then the rest by symbol
    ('C10H15N1'). Charge is not part of it. atoms: count these atom indices only (a part of the molecule, with the
    hydrogens its atoms carry there)."""
    counts = {}
    for atom in (mol.GetAtoms() if atoms is None else (mol.GetAtomWithIdx(int(i)) for i in atoms)):
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        counts['H'] = counts.get('H', 0) + atom.GetTotalNumHs()
    order = [e for e in ('C', 'H') if counts.get(e)] + sorted(e for e in counts if e not in ('C', 'H') and counts[e])
    return ''.join(f'{e}{counts[e]}' for e in order)


def neutral_mass_of(text):
    """Monoisotopic mass of a structure given as SMILES (with or without a formula head) or as tree text."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    text = text.rsplit('|', 1)[-1]                               # the structure is the last part, after a formula head and a scaffold
    if text.startswith('('):
        from casmi.tree_text import to_smiles
        text = to_smiles(text)
    mol = Chem.MolFromSmiles(text)
    return Descriptors.ExactMolWt(mol) if mol is not None else None


# Monoisotopic masses of the elements in the pack's adducts, and the electron for the charge.
ADDUCT_ELEMENTS = {'H': 1.00782503207, 'C': 12., 'N': 14.0030740048, 'O': 15.99491461956, 'Na': 22.9897692809, 'K': 38.96370668,
                   'Cl': 34.96885268, 'Br': 78.9183371, 'Ca': 39.96259098}
ELECTRON = 0.000548579909065


def measured_mass(precursor, adduct):
    """Neutral mass from the input alone: the precursor m/z and the adduct's name ('[2M+Na-2H]-'). None when the adduct
    is not a formula ('OTHER'), uses an element outside the table, or the precursor is unusable. Never the structure's."""
    import re
    match = re.fullmatch(r'\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])', adduct if isinstance(adduct, str) else '')
    if not match or precursor is None or not math.isfinite(float(precursor)) or float(precursor) <= 0:
        return None
    charge = int(match[3] or 1) * (1 if match[4] == '+' else -1)
    delta = 0.
    for sign, term in re.findall(r'([+-])([^+-]+)', match[2]):
        count, formula = re.match(r'(\d*)(.*)', term).groups()
        parts = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
        if not parts or ''.join(e + n for e, n in parts) != formula or any(e not in ADDUCT_ELEMENTS for e, _ in parts):
            return None
        delta += (1 if sign == '+' else -1) * int(count or 1) * sum(ADDUCT_ELEMENTS[e] * int(n or 1) for e, n in parts)
    mass = (float(precursor) * abs(charge) - delta + charge * ELECTRON) / int(match[1] or 1)
    return mass if mass > 0 else None


def peak_tokens(mz, intensity, *, max_peaks=MAX_PEAKS, floor=FLOOR, fine=False, notes=None, curate=None, precursor=None):
    """Token ids of a spectrum's peaks (three per peak) in ascending m/z; [] when none survives. fine: the m/z is kept to
    ten-thousandths (the fourth decimal carries real precision on timsTOF; the fifth and sixth do not, roadmap 2026-11-12).
    curate: a casmi.peak_curation.Curation (S269) applied to the merged peaks, with the acquisition's `precursor` m/z."""
    unit, second = (10000, FINE0) if fine else (1000, MILLI0)
    mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    ok = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz > 0)
    milli = np.round(mz[ok] * float(unit)).astype(np.int64)
    weight = intensity[ok]
    inside = milli < WHOLE * unit
    milli, weight = milli[inside], weight[inside]
    if not len(milli):
        return []
    keys, inverse = np.unique(milli, return_inverse=True)
    summed = np.bincount(inverse, weights=weight)
    noted = np.zeros(len(keys), np.int64)
    if notes is not None:                                 # a merged peak takes the annotation of its tallest point
        by_key = np.lexsort((-weight, milli))
        lead = by_key[np.concatenate([[True], milli[by_key][1:] != milli[by_key][:-1]])]
        noted = np.asarray(notes, np.int64)[ok][inside][lead]
    if curate is not None:
        pick = peak_curation.select(keys / float(unit), summed, curation=curate, floor=floor, max_peaks=max_peaks, precursor=precursor)
        keys, summed, noted = keys[pick], summed[pick], noted[pick]
        if not len(keys):
            return []
        top = summed.max()
    else:
        top = summed.max()
        keep = summed >= floor * top
        keys, summed, noted = keys[keep], summed[keep], noted[keep]
        if len(keys) > max_peaks:
            tallest = np.sort(np.argsort(-summed, kind='stable')[:max_peaks])
            keys, summed, noted = keys[tallest], summed[tallest], noted[tallest]
    bucket = np.minimum(INTENSITY - 1, np.floor(-np.log2(summed / top) + 1e-12).astype(np.int64))
    out = np.empty(3 * len(keys), np.int64)
    out[0::3], out[1::3], out[2::3] = WHOLE0 + keys // unit, second + keys % unit, (INTENSITY0 + bucket) | (noted << NOTE_SHIFT)
    return out.tolist()


def energy_token(energy):
    if energy is None or not math.isfinite(float(energy)):
        return ENERGY0 + ENERGY - 1
    return ENERGY0 + int(min(40, max(0, round(float(energy) / 5.))))


def prefix_tokens(text, mass, adduct, instrument, energy):
    """Tokens up to and including PK, or None when the structure or a condition cannot be written."""
    try:
        raw = text.encode('ascii') if text else b''
    except UnicodeEncodeError:
        return None
    if not raw or len(raw) > MAX_STRUCTURE or any(b < 32 or b > 126 for b in raw):
        return None
    if mass is None or not 0 < mass < WHOLE or not 0 <= adduct < ADDUCTS or not 0 <= instrument < INSTRUMENTS:
        return None
    milli = int(round(mass * 1000.))
    if milli >= WHOLE * 1000:
        return None
    return ([BOS] + [BYTE0 + b - 32 for b in raw] + [SEP, WHOLE0 + milli // 1000, MILLI0 + milli % 1000, ADDUCT0 + int(adduct),
            INSTRUMENT0 + int(instrument), energy_token(energy), PK])


def context_for(max_peaks):
    return 1 + MAX_STRUCTURE + 7 + 3 * max_peaks + 1


def encode(text, mass, adduct, instrument, energy, mz, intensity, *, max_peaks=MAX_PEAKS, floor=FLOOR):
    """(tokens, start): the whole row and the index of its first scored token, or None."""
    prefix = prefix_tokens(text, mass, adduct, instrument, energy)
    peaks = peak_tokens(mz, intensity, max_peaks=max_peaks, floor=floor)
    if prefix is None or not peaks:
        return None
    return np.asarray(prefix + peaks + [EOS], np.int16), len(prefix)


# Format 2 (owner, November 12: priors from unlabelled spectra, labels dropped where a source lacks them). A row is
#   BOS [structure bytes] SEP <neutral mass Da, mDa | UNK UNK> <precursor Da, mDa | UNK UNK> <adduct> <instrument> <energy> PK <peaks> EOS
# A row without a structure (an unlabelled spectrum, or a labelled one with its structure dropped in training) has no
# structure bytes and an unknown mass. Unknown adduct, instrument and energy have their own tokens.
ADDUCT_UNKNOWN, INSTRUMENT_UNKNOWN, ENERGY_UNKNOWN = ADDUCT0 + ADDUCTS - 1, INSTRUMENT0, ENERGY0 + ENERGY - 1
PREFIX2 = 9          # tokens from SEP to PK inclusive


def peak_noise(x, mz=0., intensity=0., *, fine=False, generator=None):
    """A batch of token rows with a little measurement noise, drawn anew at every call (S233): a recorded spectrum is
    one draw of what the molecule gives, and the fit should not see the same draw at every pass. Each peak's thousandths
    token (ten-thousandths with `fine`) moves one step up or down with chance `mz`; each peak's intensity bucket moves
    one bucket with chance `intensity`. A peak is found by its tokens, not by its place in the row, so every layout is
    reached (structure-first, spectrum-first, several acquisitions in one row): an intensity token is always a peak's,
    and a thousandths token is a peak's exactly when an intensity token follows it. The precursor, the measured mass
    and an offset (casmi.offset_rows) are followed by something else and never move; whole m/z never moves (a step out
    of the token's range is not taken, there is no carry). Tokens carrying a note (bits above TOKEN_MASK) are left.
    An offset row is NOT kept consistent: after noise an offset is no longer precursor minus its peak."""
    import torch
    low, size = (FINE0, FINE) if fine else (MILLI0, MILLI)
    is_intensity = (x >= INTENSITY0) & (x < INTENSITY0 + INTENSITY)
    is_fraction = (x >= low) & (x < low + size)
    is_fraction[:, :-1] &= is_intensity[:, 1:]
    is_fraction[:, -1] = False
    out = x
    for chance, where, first, count in ((mz, is_fraction, low, size), (intensity, is_intensity, INTENSITY0, INTENSITY)):
        if chance:
            moved = x + torch.randint(0, 2, x.shape, device=x.device, generator=generator) * 2 - 1
            hit = where & (torch.rand(x.shape, device=x.device, generator=generator) < chance) & (moved >= first) & (moved < first + count)
            out = torch.where(hit, moved, out)
    return out


RESIDUAL = 10                                    # replicate tables hold m/z differences of -10..10 thousandths


def replicate_tables(table, device=None, *, least=2000):
    """(move, missing, residual) tensors for `resample_peaks` from the counts tools/measure_replicate_noise.py writes:
    per instrument class and energy stated or not (stratum = 2 * instrument + stated), the bucket of the partner peak
    given a peak's bucket (8 x 8), the share of peaks of a bucket without a partner (8), and the m/z difference of
    matched peaks in thousandths (-10..10). A stratum with fewer than `least` matched peaks takes the counts of all
    strata together."""
    import torch
    strata = 2 * INSTRUMENTS
    move, seen, gone, residual = torch.zeros(strata, 8, 8), torch.zeros(strata, 8), torch.zeros(strata, 8), torch.zeros(strata, 2 * RESIDUAL + 1)
    for entry in table.values():
        k = 2 * int(entry['instrument']) + (entry['energy'] == 'energy stated')
        move[k] += torch.tensor(entry['move'], dtype=torch.float); seen[k] += torch.tensor(entry['seen'], dtype=torch.float)
        gone[k] += torch.tensor(entry['missing'], dtype=torch.float)
        for d, count in entry['residual'].items():
            if abs(int(d)) <= RESIDUAL:
                residual[k, int(d) + RESIDUAL] += count
    thin = move.sum((1, 2)) < least
    move[thin], seen[thin], gone[thin], residual[thin] = move.sum(0), seen.sum(0), gone.sum(0), residual.sum(0)
    empty = move.sum(2) == 0                                      # a bucket never seen keeps its bucket
    move = torch.where(empty[..., None], torch.eye(8).expand(strata, 8, 8), move)
    residual[residual.sum(1) == 0, RESIDUAL] = 1.
    out = move / move.sum(2, keepdim=True), gone / seen.clamp(min=1.), residual / residual.sum(1, keepdim=True)
    return tuple(t.to(device) for t in out)


def resample_peaks(x, n, s, tables, *, share=1., drop=1., generator=None):
    """Another measurement of each row's spectrum, drawn from what replicated measurements show (S234; owner,
    2026-11-13: a recorded spectrum is one draw d of the population p the molecule gives; "if we can use d to emulate p,
    lets sample from our emulated p instead"). x: padded token rows, n: their lengths, s: their starts, as the trainer
    holds them; returns (x, n, s). With chance `share` a row is redrawn, peak by peak, by its instrument class and
    whether its energy is stated (the labels before the peaks; in a row of several acquisitions each has its own):
      presence   a peak is left out with the chance (times `drop`) that a peak of its bucket has no partner in a
                 replicate; an acquisition never loses all its peaks
      intensity  a kept peak's bucket is drawn from the partner buckets of its bucket, then the acquisition is put back
                 on its strongest peak (buckets shifted so that the smallest is 0, as a recorded spectrum always is)
      m/z        a kept peak moves by a difference drawn from the matched pairs (whole m/z carries); a move that would
                 put two peaks of an acquisition out of ascending order is not made
    The partner table is the distribution of a second measurement GIVEN the first, which is what a redraw from d
    needs; it is not the noise about the true spectrum (that has half the variance). Not emulated: peaks that appear
    only in the other measurement (a redrawn row has fewer peaks than a real replicate would), one calibration shift
    for a whole spectrum, differences between instrument classes. Offset rows (casmi.offset_rows) and rows with notes
    must not be given: the peak is found by its three tokens and anything written after it is not kept consistent."""
    import torch
    move, missing, residual = tables
    rows, width = x.shape
    column = torch.arange(width, device=x.device)[None]
    token = x.clone()
    is_intensity = (x >= INTENSITY0) & (x < INTENSITY0 + INTENSITY) & (column < n[:, None]) & (column >= 2)
    picked = torch.rand(rows, device=x.device, generator=generator) < share
    at = (is_intensity & picked[:, None]).nonzero()
    r, p = at[:, 0], at[:, 1]
    ok = (x[r, p - 1] >= MILLI0) & (x[r, p - 1] < MILLI0 + MILLI) & (x[r, p - 2] >= WHOLE0) & (x[r, p - 2] < WHOLE0 + WHOLE)
    r, p = r[ok], p[ok]
    if not len(r):
        return x, n, s

    def label_before(first, count):                               # the last token of a label range at or before each column
        mine = (x >= first) & (x < first + count)
        where = torch.where(mine, column, -1).cummax(1).values
        return torch.where(where >= 0, torch.gather(x, 1, where.clamp(min=0)), torch.full_like(x, -1))
    instrument, energy = label_before(INSTRUMENT0, INSTRUMENTS)[r, p], label_before(ENERGY0, ENERGY)[r, p]
    stratum = 2 * torch.where(instrument >= 0, instrument - INSTRUMENT0, torch.zeros_like(instrument)) + ((energy >= 0) & (energy != ENERGY_UNKNOWN))
    blocks = (x == PK).cumsum(1)
    segment = r * (int(blocks.max()) + 1) + blocks[r, p]                       # one acquisition of one row; ascending along `at`
    segments = int(segment.max()) + 1
    bucket = x[r, p] - INTENSITY0
    mz = (x[r, p - 2] - WHOLE0) * 1000 + x[r, p - 1] - MILLI0

    gone = torch.rand(len(r), device=x.device, generator=generator) < drop * missing[stratum, bucket]
    kept_in = torch.zeros(segments, device=x.device, dtype=torch.long).scatter_add_(0, segment, (~gone).long())
    gone &= kept_in[segment] > 0                                               # an acquisition keeps its peaks when every one was drawn out
    keep = ~gone

    new_bucket = torch.multinomial(move[stratum, bucket], 1, generator=generator)[:, 0]
    low = torch.full((segments,), INTENSITY, device=x.device, dtype=torch.long).scatter_reduce_(0, segment[keep], new_bucket[keep], 'amin')
    new_bucket = (new_bucket - low[segment]).clamp(0, INTENSITY - 1)

    moved = (mz + torch.multinomial(residual[stratum], 1, generator=generator)[:, 0] - RESIDUAL).clamp(0, WHOLE * 1000 - 1)
    k = keep.nonzero()[:, 0]
    for _ in range(2):                                                         # an out-of-order pair goes back to its recorded m/z
        bad = (segment[k][1:] == segment[k][:-1]) & (moved[k][1:] <= moved[k][:-1])
        back = torch.cat([k[1:][bad], k[:-1][bad]])
        moved[back] = mz[back]
    bad = (segment[k][1:] == segment[k][:-1]) & (moved[k][1:] <= moved[k][:-1])
    if bad.any():                                                              # still out of order: the whole acquisition keeps its m/z
        broken = torch.zeros(segments, device=x.device, dtype=torch.bool)
        broken[segment[k[1:][bad]]] = True
        moved = torch.where(broken[segment], mz, moved)

    token[r, p] = INTENSITY0 + new_bucket
    token[r, p - 1] = MILLI0 + moved % 1000
    token[r, p - 2] = WHOLE0 + moved // 1000
    stay = torch.ones_like(x, dtype=torch.bool)
    for back in range(3):
        stay[r[gone], p[gone] - back] = False
    lost = ~stay
    order = torch.argsort(lost.to(torch.int8), dim=1, stable=True)
    token = torch.gather(token, 1, order)
    n_new = n - lost.sum(1)
    token = torch.where(column < torch.minimum(n_new, torch.full_like(n_new, width))[:, None], token, torch.full_like(token, PAD))
    return token, n_new, s - (lost & (column < s[:, None])).sum(1)


def loss_weights(width, n, s, prefix_weight):
    """Weight of every predicted position of a padded batch (width - 1 columns): 1 on the scored part of a row (from
    its start to its last token), `prefix_weight` on what comes before it, 0 on padding. n, s: lengths and starts of
    the rows. A row set can state its own `prefix_weight` in rows.json (question rows state 0: a question drawn at
    random is not something to learn to predict); the trainer's --prefix-weight holds for every other row."""
    import torch
    pos = torch.arange(width - 1, device=n.device)[None]
    n, s = n[:, None], s[:, None]
    weight = (pos < n - 1).float() * prefix_weight
    return torch.where((pos >= s - 1) & (pos < n - 1), torch.ones_like(weight), weight)


def peak_strata(x):
    """Per token of a batch of rows, the replicate stratum of the labels at or before it (2 * instrument class + energy
    stated), read as `resample_peaks` reads it: in a row of several acquisitions each peak goes by its own labels. A
    position before any instrument label is in stratum 0 or 1 (class unknown)."""
    import torch
    column = torch.arange(x.shape[1], device=x.device)[None]

    def label_before(first, count):
        mine = (x >= first) & (x < first + count)
        where = torch.where(mine, column, -1).cummax(1).values
        return torch.where(where >= 0, torch.gather(x, 1, where.clamp(min=0)), torch.full_like(x, -1))
    instrument, energy = label_before(INSTRUMENT0, INSTRUMENTS), label_before(ENERGY0, ENERGY)
    return 2 * torch.where(instrument >= 0, instrument - INSTRUMENT0, torch.zeros_like(instrument)) + ((energy >= 0) & (energy != ENERGY_UNKNOWN))


def soft_intensity_targets(x, move, strata=None):
    """(rows, columns, distributions) for every intensity token of the token rows x: where it stands and the partner
    buckets replicated measurements show for its bucket in its stratum (`move` of `replicate_tables`; each
    distribution sums to one over the INTENSITY buckets). `strata`: `peak_strata` of the rows as recorded, when the
    labels in x have since been dropped; by default read from x."""
    import torch
    token = x & TOKEN_MASK
    r, p = ((token >= INTENSITY0) & (token < INTENSITY0 + INTENSITY)).nonzero(as_tuple=True)
    strata = peak_strata(token) if strata is None else strata
    return r, p, move[strata[r, p], token[r, p] - INTENSITY0]


def soft_intensity_nll(nll, logits, x, move, share, strata=None):
    """The per-token loss with soft intensity targets (S241; Astra, 2026-11-13: 65% of matched timsTOF replicate peaks
    land in another bucket, so the recorded bucket is an uncertain target, not one to be made finer). nll: the hard
    loss of predicting x[:, 1:] from logits (rows, width - 1); wherever the predicted token is a peak's intensity
    bucket the loss becomes (1 - share) * nll + share * (cross-entropy against the partner buckets of that bucket in
    the row's stratum). Every other position keeps its loss, and with share 0 nothing changes. Inputs are untouched:
    the model still reads the recorded bucket of every earlier peak."""
    import torch
    if not share:
        return nll
    r, p, partner = soft_intensity_targets(x, move, strata)
    keep = p >= 1                                                 # the token at column p is predicted at position p - 1
    r, p, partner = r[keep], p[keep] - 1, partner[keep]
    if not len(r):
        return nll
    spread = torch.log_softmax(logits[r, p].float(), -1)[:, INTENSITY0:INTENSITY0 + INTENSITY]
    return nll.index_put((r, p), (1 - share) * nll[r, p] + share * -(partner.to(spread.dtype) * spread).sum(-1))


def context_for2(max_peaks):
    return 1 + MAX_STRUCTURE + PREFIX2 + 3 * max_peaks + 1 + 3          # + 3: the longer of the two row orders (encode3)


def milli_pair(value, fine=False):
    """(whole, thousandths) tokens of a mass or m/z, ten-thousandths with fine, or (UNK, UNK) when unknown or out of range."""
    unit, second = (10000, FINE0) if fine else (1000, MILLI0)
    if value is None or not math.isfinite(float(value)) or not 0 < float(value) < WHOLE:
        return UNK, UNK
    milli = int(round(float(value) * float(unit)))
    if milli >= WHOLE * unit:
        return UNK, UNK
    return WHOLE0 + milli // unit, second + milli % unit


_PART_MASS = None


def structure_tokens(text, fine=False):
    """Tokens of a structure text: its characters, except that a part mass of the tree text ('(' digits ' ', whole
    millidaltons; S218) becomes the two number tokens a peak's m/z uses (milli_pair), so a part and a peak of that mass
    share tokens, and each count of a formula head ('C10H15N1|', S219) becomes one whole-number token. None for text
    that cannot be written (not printable ASCII, or a number out of range)."""
    global _PART_MASS
    import re
    _PART_MASS = _PART_MASS or re.compile(r'\((\d+) ')
    if not isinstance(text, str) or not text or any(ord(c) < 32 or ord(c) > 126 for c in text):
        return None
    out, at = [], 0
    head, bar, rest = text.partition('|')
    if bar and re.fullmatch(r'(?:[A-Z][a-z]?\d+)+', head):       # a formula head: each count is one number token
        for symbol, count in re.findall(r'([A-Z][a-z]?)(\d+)', head):
            if int(count) >= WHOLE:
                return None
            out += [BYTE0 + ord(c) - 32 for c in symbol] + [WHOLE0 + int(count)]
        if PLAN_HOOK is not None:                                # latent1: the plan span stands just before the bar
            plan = PLAN_HOOK(rest)
            if plan is None:
                return None
            out += [int(x) for x in plan]
        out.append(BYTE0 + ord('|') - 32)
        text = rest
    for m in _PART_MASS.finditer(text):
        pair = milli_pair(int(m[1]) / 1000., fine)
        if pair[0] == UNK:
            return None
        out += [BYTE0 + ord(c) - 32 for c in text[at:m.start() + 1]] + list(pair)
        at = m.end()
    return out + [BYTE0 + ord(c) - 32 for c in text[at:]]


PLAN_HOOK = None          # latent1 (S301): SMILES -> its plan span (casmi.plan_tokens.tokens_for), set by a reader or row builder of a plan model
BAR = BYTE0 + ord('|') - 32


def plan_vocabulary(vocabulary):
    """latent1: a scheme-1 vocabulary grown by plan tokens (ids VOCAB and up; a fine model's is exactly VOCAB_FINE)."""
    return VOCAB < int(vocabulary) < VOCAB_FINE


def strip_plan(tokens):
    """latent1 (S301): structure tokens without the plan span a plan model writes inside its formula head (from the first
    id at or above VOCAB up to, not including, the head's bar). Unchanged when there is no plan token; None when a plan
    token stands at or after the bar (not a text a plan model can mean)."""
    toks = [int(t) for t in tokens]
    first = next((i for i, t in enumerate(toks) if t >= VOCAB), None)
    if first is None:
        return toks
    bar = next((i for i in range(first, len(toks)) if toks[i] == BAR), None)
    if bar is None or any(t >= VOCAB for t in toks[bar:]):
        return None
    return toks[:first] + toks[bar:]


def text_of(tokens):
    """The structure text of structure tokens (the inverse of structure_tokens without `fine`): characters, and a pair of
    number tokens back to '<millidaltons> '. None when the tokens are not such a text. A plan model's plan span is left
    out (strip_plan)."""
    if any(int(t) >= VOCAB for t in tokens):
        tokens = strip_plan(tokens)
        if tokens is None:
            return None
    out, i = [], 0
    while i < len(tokens):
        t = int(tokens[i])
        if BYTE0 <= t < BYTE0 + BYTES:
            out.append(chr(t - BYTE0 + 32)); i += 1
        elif WHOLE0 <= t < WHOLE0 + WHOLE and i + 1 < len(tokens) and MILLI0 <= int(tokens[i + 1]) < MILLI0 + MILLI:
            out.append(f'{(t - WHOLE0) * 1000 + int(tokens[i + 1]) - MILLI0} '); i += 2
        elif WHOLE0 <= t < WHOLE0 + WHOLE and out and out[-1].isalpha():       # a count in a formula head
            out.append(str(t - WHOLE0)); i += 1
        else:
            return None
    return ''.join(out)


def input_block_ends(tokens):
    """S298 (long11): per row of a batch [rows, n] (scheme 1), the end B of its input spectrum block: the positions 0..B-1
    attend to one another both ways when a model is built with input_attention='full'. A spectrum-first row (it opens
    BOS SEP and holds a later SEP: encode3, joint views, prompts being written from) has B = its last SEP + 1: the
    spectrum blocks and the SEP before the neutral mass; the mass and everything after stay causal. Any other row
    (structure first, structure dropped, structure only) has B = 0: wholly causal. Safe when no position before B - 1
    is scored (the trainer zeroes those weights; a reader scores from its row's start, at or after B)."""
    import torch
    t = tokens & TOKEN_MASK
    n = t.shape[1]
    if n < 2:
        return torch.zeros(t.shape[0], dtype=torch.long, device=t.device)
    sep = t == SEP
    last = n - 1 - sep.flip(1).to(torch.int8).argmax(1)
    spectrum_first = (t[:, 0] == BOS) & (t[:, 1] == SEP) & (sep.sum(1) >= 2)
    return torch.where(spectrum_first, last + 1, torch.zeros_like(last))


def input_attention_mask(ends, n, device):
    """bool [rows, n, n], True where query i may attend to key j: j <= i, or both inside the row's input block."""
    import torch
    i = torch.arange(n, device=device)
    causal = i[:, None] >= i[None, :]
    inside = i[None, :] < ends[:, None]
    return causal[None] | (inside[:, :, None] & inside[:, None, :])


def _plain(model):
    """True for a model the cached decoder can run: equal heads, no relation bias, no annotations (learned or rotary
    positions, with or without the role embeddings of scheme 2)."""
    c = getattr(model, 'config', None)
    scheme2_features = c and c.get('peak_features') and c.get('scheme', 1) == 2      # scheme-1 features (long10) are cached: see _Cache.step
    return bool(c) and hasattr(model, 'blocks') and not (c.get('relations') or c.get('notes') or c.get('qk_norm') or c.get('head_widths') or scheme2_features or c.get('teacher'))


class _Cache:
    """Keys and values for writing one token at a time. Each prefix is run once (left-padded, so every prefix ends in
    the last column); every text of a prefix then attends to that prefix's keys and to the keys of its own written
    tokens, which are the only part that follows a text when the beam reorders."""

    def __init__(self, model, prefixes, *, device, half, pooled=False):
        import torch
        import torch.nn.functional as F
        c = model.config
        self.model, self.heads, self.each, self.context, self.device, self.half = model, c['heads'], c['width'] // c['heads'], c['context'], device, half
        self.rope, self.roles = bool(c.get('rope')), getattr(model, 'role', None) is not None
        self.features = getattr(model, 'feature', None) is not None
        self.features1 = self.features and c.get('scheme', 1) == 1          # long10: written tokens get their features from a window
        self.teacher = getattr(model, 'teacher', None) is not None
        n, longest = len(prefixes), max(len(p) for p in prefixes)
        self.start = torch.tensor([len(p) for p in prefixes], device=device)
        tokens = torch.full((n, longest), PAD, dtype=torch.long, device=device)
        for i, p in enumerate(prefixes):
            tokens[i, longest - len(p):] = torch.as_tensor(np.asarray(p, np.int64), device=device)
        if self.features1:
            from casmi import peak_features1
            self.tail = F.pad(tokens, (peak_features1.WINDOW, 0), value=PAD)[:, -(peak_features1.WINDOW - 1):]     # each prefix's last tokens
        column = torch.arange(longest, device=device)
        self.valid = column[None] >= (longest - self.start)[:, None]
        see = torch.ones(longest, longest, dtype=torch.bool, device=device).tril()[None] & (self.valid[:, None, :] | torch.eye(longest, dtype=torch.bool, device=device)[None])
        if c.get('input_attention') == 'full':                  # S298: each prompt's input block both ways (left-padded: shifted by its padding)
            right = torch.full((n, longest), PAD, dtype=torch.long, device=device)
            for i, p in enumerate(prefixes):
                right[i, :len(p)] = torch.as_tensor(np.asarray(p, np.int64), device=device)
            ends = input_block_ends(right)
            lo = longest - self.start
            inside = (column[None] >= lo[:, None]) & (column[None] < (lo + ends)[:, None])
            see = see | (inside[:, :, None] & inside[:, None, :])
        self.pk, self.pv = [], []
        with torch.no_grad(), self._cast():
            place = (column[None] - (longest - self.start)[:, None]).clamp(min=0)
            x = model.embed(tokens) if self.rope else model.embed(tokens) + model.position(place)
            if self.roles:                                       # scheme 2: what a number token is a number of
                from casmi import tokens2
                x = x + model.role(tokens2.roles(tokens))
            if self.features:                                   # S282: the prefix's computed features (left padding carries none)
                x = x + model.feature(model.peak_features(tokens).to(model.feature.weight.dtype))
            if self.teacher:                                    # S282 group E: the prefix only (prefill), never a written token
                x = x + model.teacher(model.teacher_states(tokens).to(model.teacher.weight.dtype))
            for block in model.blocks:
                q, k, v = (z.reshape(n, longest, self.heads, self.each).transpose(1, 2) for z in block.qkv(block.ln1(x)).chunk(3, -1))
                if self.rope:
                    q, k = self._turn(q, place[:, None]), self._turn(k, place[:, None])
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=see[:, None])
                x = x + block.proj(a.transpose(1, 2).reshape(n, longest, -1))
                x = x + block.feed(block.ln2(x))
                self.pk.append(k); self.pv.append(v)
            self.first_hidden = model.ln(x[:, -1])                           # the state the first written token is read from
            if pooled:                                          # --dump-hidden: the final states averaged over each prompt's input block
                right = torch.full((n, longest), PAD, dtype=torch.long, device=device)
                for i, p in enumerate(prefixes):
                    right[i, :len(p)] = torch.as_tensor(np.asarray(p, np.int64), device=device)
                lo, ends = longest - self.start, input_block_ends(right)
                inside = (column[None] >= lo[:, None] + 1) & (column[None] < (lo + ends)[:, None])
                inside = inside | ((ends <= 1)[:, None] & self.valid)
                self.pooled = (model.ln(x).float() * inside[..., None]).sum(1) / inside.sum(1, keepdim=True).clamp(min=1)
            self.first = (self.first_hidden @ model.embed.weight.T).float()      # logits of the first written token, per prefix

    def _turn(self, y, place):
        """Rotary positions: y [..., head width] turned by the angle of `place` (broadcast against y without its last axis)."""
        import torch
        cos, sin = getattr(self.model, f'cos{self.each}')[place].to(y.dtype), getattr(self.model, f'sin{self.each}')[place].to(y.dtype)
        return torch.stack((y[..., ::2] * cos - y[..., 1::2] * sin, y[..., ::2] * sin + y[..., 1::2] * cos), -1).flatten(-2)

    def _cast(self):
        import torch
        cuda = 'cuda' in str(self.device)
        return torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=torch.float16 if cuda else torch.bfloat16, enabled=self.half)

    def begin(self, width, max_new):
        import torch
        n = len(self.start)
        self.room = min(64, max_new + 1)                         # written tokens the buffers hold; grown when a text gets longer
        shape = (n, width, self.heads, self.room, self.each)
        self.gk = [torch.zeros(shape, dtype=k.dtype, device=self.device) for k in self.pk]
        self.gv = [torch.zeros(shape, dtype=k.dtype, device=self.device) for k in self.pk]
        self.t = 0
        if self.features1:                                       # per text: the last tokens before the one it writes next
            self.recent = self.tail[:, None, :].expand(n, width, -1).clone()

    def _grow(self):
        import torch
        more = torch.zeros_like(self.gk[0][:, :, :, :64])
        self.gk = [torch.cat([k, more], 3) for k in self.gk]
        self.gv = [torch.cat([v, more], 3) for v in self.gv]
        self.room += 64

    def fork(self, rows):
        """A copy whose texts are the given rows ([prefixes, M] indices) of this one's written part (for a lookahead);
        the prefix keys are shared, this cache is left as it is."""
        import copy
        new = copy.copy(self)
        index = rows[:, :, None, None, None].expand(-1, -1, self.heads, self.gk[0].shape[3], self.each)
        new.gk = [k.gather(1, index) for k in self.gk]
        new.gv = [v.gather(1, index) for v in self.gv]
        if self.features1:
            new.recent = self.recent.gather(1, rows[:, :, None].expand(-1, -1, self.recent.shape[-1]))
        return new

    def reorder(self, parent):
        """Every text takes over the written part of its parent ([prefixes, width] indices)."""
        if self.features1:
            self.recent = self.recent.gather(1, parent[:, :, None].expand(-1, -1, self.recent.shape[-1]))
        if self.t:
            index = parent[:, :, None, None, None].expand(-1, -1, self.heads, self.t, self.each)
            for l in range(len(self.gk)):
                self.gk[l][:, :, :, :self.t] = self.gk[l][:, :, :, :self.t].gather(1, index)
                self.gv[l][:, :, :, :self.t] = self.gv[l][:, :, :, :self.t].gather(1, index)

    def step(self, token):
        """Feed the token each text just wrote ([prefixes, width]); logits of the next one ([prefixes, width, vocabulary])."""
        import torch
        if self.t >= self.room:
            self._grow()
        model, t, known = self.model, self.t, self.pk[0].shape[2]
        n, width = token.shape
        if self.features and not self.features1:                # written tokens carry no feature only while no fraction, intensity, energy or record token is written
            from casmi import tokens2
            if bool((token >= tokens2.FRAC0).any()):
                raise ValueError('the cached writer with peak features writes no token at or above the fractions')
        with torch.no_grad(), self._cast():
            place = (self.start + t).clamp(max=self.context - 1)
            x = model.embed(token) if self.rope else model.embed(token) + model.position(place)[:, None]
            if self.features1:                                  # scheme 1 (long10): the written token's features, exact from its last five tokens
                from casmi import peak_features1
                self.recent = torch.cat([self.recent, token[:, :, None].to(self.recent.dtype)], -1)
                got = peak_features1.written_window(self.recent.reshape(n * width, -1), model._feature_groups).view(n, width, -1)
                if getattr(model, '_feature_drop', None):        # fitted with feature dropout: read with every feature given
                    got = peak_features1.all_given(got)
                x = x + model.feature(got.to(model.feature.weight.dtype))
                self.recent = self.recent[:, :, 1:]
            if self.roles:
                from casmi import tokens2
                x = x + model.role(tokens2.written_roles(token))
            for l, block in enumerate(model.blocks):
                q, k, v = (z.reshape(n, width, self.heads, self.each) for z in block.qkv(block.ln1(x)).chunk(3, -1))
                if self.rope:
                    q, k = self._turn(q, place[:, None, None]), self._turn(k, place[:, None, None])
                self.gk[l][:, :, :, t], self.gv[l][:, :, :, t] = k.to(self.gk[l].dtype), v.to(self.gv[l].dtype)
                before = torch.einsum('nbhd,nhtd->nbht', q, self.pk[l].to(q.dtype)).masked_fill(~self.valid[:, None, None, :], float('-inf'))
                own = torch.einsum('nbhd,nbhtd->nbht', q, self.gk[l][:, :, :, :t + 1].to(q.dtype))
                weight = torch.softmax(torch.cat([before, own], -1).float() / self.each ** .5, -1).to(q.dtype)
                a = torch.einsum('nbht,nhtd->nbhd', weight[..., :known], self.pv[l].to(q.dtype)) + torch.einsum('nbht,nbhtd->nbhd', weight[..., known:], self.gv[l][:, :, :, :t + 1].to(q.dtype))
                x = x + block.proj(a.reshape(n, width, -1))
                x = x + block.feed(block.ln2(x))
            self.t += 1
            self.hidden = model.ln(x)                                        # the state each text's next token is read from
            return (self.hidden @ model.embed.weight.T).float()


def _open_tokens(vocabulary, numbers, device):
    import torch
    allowed = torch.zeros(vocabulary, dtype=torch.bool, device=device)
    allowed[BYTE0:BYTE0 + BYTES] = True
    allowed[EOS] = True
    if numbers:
        allowed[WHOLE0:WHOLE0 + WHOLE] = True
        allowed[MILLI0:MILLI0 + MILLI] = True
    if plan_vocabulary(vocabulary):                              # latent1: a plan model writes its plan tokens (inside the head only: _plan_open)
        allowed[VOCAB:vocabulary] = True
    return allowed


class _InPlan:
    """latent1: an atom-budget state while its text writes a plan span. Plan tokens and the core formula's characters and
    counts do not move the budget; the bar ends the span and goes to the underlying head state as its own bar."""
    head = True

    def __init__(self, inner):
        self.inner = inner

    def push(self, c):
        return self.inner.push(c) if c == '|' else self

    def count(self, n):
        return self

    def key(self):
        return ('plan', id(self.inner))

    def allowed(self, c):
        return True

    def complete(self):
        return False


def _plan_open(open_, vocabulary, bars, in_plan):
    """latent1: what a text may write given where it stands: no plan token once its head's bar is written, and no end
    inside a plan span. open_: [vocabulary] or [n, beams, vocabulary]; bars, in_plan: [n, beams]."""
    import torch
    plan = torch.zeros(vocabulary, dtype=torch.bool, device=bars.device)
    plan[VOCAB:vocabulary] = True
    end = torch.zeros_like(plan)
    end[EOS] = True
    shut = ((bars > 0)[..., None] & plan) | (in_plan[..., None] & end)
    return (open_ if open_.dim() == 3 else open_[None, None]) & ~shut


def _code_capped(candidates, beams, vocabulary, codes, cap):
    """latent1 --group-by-code: the `beams` best candidates when each code token (codes: bool [vocabulary]) may be taken
    by at most `cap` of them; other tokens are not capped. candidates: [n, beams x vocabulary] summed scores."""
    import torch
    k = min(candidates.shape[1], beams * 4)
    top, where = candidates.topk(k, dim=1)
    token = where % vocabulary
    is_code = codes[token]
    if not bool(is_code.any()):
        return top[:, :beams], where[:, :beams]
    same = (token[:, :, None] == token[:, None, :]) & is_code[:, :, None]
    earlier = torch.ones(k, k, dtype=torch.bool, device=candidates.device).tril(-1)
    rank = (same & earlier[None]).sum(2)
    kept = top.masked_fill(is_code & (rank >= cap), float('-inf'))
    best, at = kept.topk(beams, dim=1)
    return best, where.gather(1, at)


_MASKS = {}                                                      # (budget state key, vocabulary) -> what that state forbids


def _blocked(states, alive, beams, vocabulary, characters):
    """(prefixes, beams, vocabulary) bool: what each text's atom budget forbids next. A text still inside a head it
    writes itself (formula_budget.Head) is only kept from ending; past the bar no number token can be written."""
    block = np.zeros((len(states), beams, vocabulary), bool)
    for i, row in enumerate(states):
        for b, state in enumerate(row or ()):
            if alive[i, b]:
                if getattr(state, 'head', False):
                    block[i, b, EOS] = True
                    continue
                key = state.key()
                mask = _MASKS.get((key, vocabulary))
                if mask is None:                                 # states with one key permit the same characters
                    mask = np.zeros(vocabulary, bool)
                    mask[BYTE0:BYTE0 + BYTES] = [not state.allowed(c) for c in characters]
                    mask[WHOLE0:WHOLE0 + WHOLE] = True
                    mask[MILLI0:MILLI0 + MILLI] = True
                    mask[EOS] = not state.complete()
                    if len(_MASKS) < 100000:
                        _MASKS[(key, vocabulary)] = mask
                block[i, b] = mask
    return block


def _advanced(states, came, wrote, beams, characters, planning=False):
    """The budget states after each kept text's token: a character moves it, a count is told to a head, else unchanged."""
    def step(state, token):
        if planning and token >= VOCAB and not isinstance(state, _InPlan):  # latent1: the plan span starts
            return _InPlan(state)
        if BYTE0 <= token < BYTE0 + BYTES:
            return state.push(characters[token - BYTE0])
        if WHOLE0 <= token < WHOLE0 + WHOLE and getattr(state, 'head', False):
            return state.count(token - WHOLE0)
        return state
    return [row and [step(row[came[i, b]], int(wrote[i, b])) for b in range(beams)] for i, row in enumerate(states)]


def _could_enter(done, score, beams):
    """Could a text with this score, still being written, have entered the `beams` best of `done` (scores only fall)."""
    return len(done) < beams or score > sorted(d[0] for d in done)[-beams]


def _nucleus(draw, top_p):
    """Sampling probabilities kept to the likeliest tokens that together hold top_p (1: unchanged); last axis = tokens."""
    if top_p >= 1.:
        return draw
    ordered, index = draw.sort(-1, descending=True)
    outside = (ordered.cumsum(-1) - ordered) >= top_p
    return draw.new_zeros(draw.shape).scatter_(-1, index, ordered.masked_fill(outside, 0.))


MASKED = -1e30                                                   # a summed score at or below this holds a forbidden token


def _follow_step(follow, t, score, logp, candidates, top, parent, token, beams):
    """Evaluation only (write_beam's `follow`): where each followed text stands at step t of the beam."""
    import torch
    for i, f in enumerate(follow):
        if f is None or f['fate'] is not None:
            continue
        want = f['tokens']
        if t >= len(want):
            f['fate'], f['at'] = 'overlong', t
            continue
        b, w = f['row'], int(want[t])
        s = float(score[i, b] + logp[i, b, w])
        if not s > MASKED:
            f['fate'], f['at'] = 'masked', t
            continue
        rank = int((candidates[i] > s).sum()) + 1
        cutoff = float(top[i, beams - 1])
        f['steps'].append((t, round(s, 3), rank, round(cutoff, 3) if cutoff > MASKED else None))
        kept = ((parent[i] == b) & (token[i] == w)).nonzero()
        if not len(kept):
            f['fate'], f['at'], f['rank'], f['margin'] = 'pruned', t, rank, round(s - cutoff, 3) if cutoff > MASKED else None
        elif w == EOS:
            f['fate'], f['at'], f['score'] = 'finished', t, round(s, 3)
        else:
            f['row'] = int(kept[0, 0])


def _follow_killed(follow, t, score, full, beaten):
    """After step t: a followed text still open whose row the beam closed (length or context; settled: it could no
    longer enter the finished texts the beam returns)."""
    import torch
    for i, f in enumerate(follow):
        if f is not None and f['fate'] is None and not bool(torch.isfinite(score[i, f['row']])):
            f['fate'], f['at'] = ('settled' if i in beaten else 'length' if bool(full[i].any()) else 'closed'), t


def _rollout(cache, parent, token, k, allowed, chunk=256):
    """Greedy lookahead: each candidate (row `parent` writing `token`) extended by its k likeliest next tokens one at a
    time; the summed log-probability of those k tokens ([prefixes, candidates]; 0 after an end)."""
    import torch
    out = torch.zeros(parent.shape, device=parent.device)
    for lo in range(0, parent.shape[1], chunk):
        rows, wrote = parent[:, lo:lo + chunk], token[:, lo:lo + chunk]
        f = cache.fork(rows)
        logits = f.step(wrote)
        alive = wrote != EOS
        gain = torch.zeros(rows.shape, device=parent.device)
        for j in range(k):
            best, nxt = torch.log_softmax(logits.masked_fill(~allowed, float('-inf')), -1).max(-1)
            gain = gain + torch.where(alive, best, torch.zeros_like(best))
            alive = alive & (nxt != EOS)
            if j + 1 < k and bool(alive.any()):
                logits = f.step(nxt)
            elif j + 1 < k:
                break
        out[:, lo:lo + chunk] = gain
    return out


def _steered(candidates, beams, vocabulary, t, cache, hidden, allowed, lookahead, value):
    """Which `beams` candidates a steered beam keeps: among the likeliest `beams + extra` by summed log-probability, the
    best by that plus a lookahead (summed log-probability of k greedy next tokens) and/or lambda * log v, v the
    completion-value head's probability that the text through this token finishes in the returned list. Returns
    (summed log-probabilities, indices) of the kept candidates: the scores stay log-probabilities."""
    import torch
    import torch.nn.functional as F
    extra = max((lookahead or {}).get('extra', 0), (value or {}).get('extra', 0)) or beams
    true, where = candidates.topk(min(beams + extra, candidates.shape[1]), dim=1)
    parent, token = torch.div(where, vocabulary, rounding_mode='floor'), where % vocabulary
    bonus = torch.zeros_like(true)

    def shuffled(x, spec):
        if spec.get('shuffle') is None:
            return x
        gen = spec.setdefault('_gen', torch.Generator(device=x.device).manual_seed(int(spec['shuffle'])))
        order = torch.argsort(torch.rand(x.shape, generator=gen, device=x.device), dim=1)
        return x.gather(1, order)

    if value is not None:
        h = hidden.gather(1, parent[:, :, None].expand(-1, -1, hidden.shape[-1])).float()
        q = (h * value['A'].T[token]).sum(-1) + h @ value['w'] + value['b']
        bonus = bonus + value['lam'] * shuffled(F.logsigmoid(q), value)
    if lookahead is not None and t >= lookahead.get('start', 0) and t % lookahead.get('every', 1) == 0:
        bonus = bonus + shuffled(_rollout(cache, parent, token, lookahead['k'], allowed), lookahead)
    rank = torch.where(torch.isfinite(true), true + bonus, true)
    pick = rank.topk(beams, dim=1).indices
    stats = (lookahead or value or {}).get('_stats')
    if stats is not None:                                    # evaluation only: how far the bonus moves the cut (true is sorted, so the plain beam keeps columns < beams)
        fin = torch.isfinite(true)
        for i in range(true.shape[0]):
            f = fin[i]
            if int(f.sum()) > beams:
                b, x = bonus[i][f], true[i][f]
                stats.append((t, round(float(x[:beams].max() - x[beams - 1]), 4), round(float(x[beams - 1] - x.min()), 4),
                              round(float(b.std()), 4), round(float(b.max() - b.min()), 4), int((pick[i] >= beams).sum())))
    return true.gather(1, pick), where.gather(1, pick)


def _write_beam_cached(model, prefixes, beams, max_new, numbers, device, half, budgets, stop_bars=0, cut=None, follow=None, valid=None,
                       lookahead=None, value_head=None, record=None, group_codes=None, nearmiss=None):
    import torch
    bar = BYTE0 + ord('|') - 32
    if follow is not None:
        for f in follow:
            if f is not None:
                f.update(row=0, steps=[], fate=None)
        lineage = torch.full((len(prefixes), beams), -1, dtype=torch.long, device=device)   # per kept row: its row at the step the followed text was pruned
    states = [[b] * beams if b is not None else None for b in budgets] if budgets is not None else None
    characters = [chr(32 + k) for k in range(BYTES)]
    n = len(prefixes)
    cache = _Cache(model, prefixes, device=device, half=half)
    cache.begin(beams, max_new)
    last = cache.first[:, None, :].expand(n, beams, -1)
    hidden = cache.first_hidden[:, None, :].expand(n, beams, -1)
    vocabulary = last.shape[-1]
    allowed = _open_tokens(vocabulary, numbers, device)
    planning = plan_vocabulary(vocabulary)                    # latent1: a plan model writes its plan inside the head
    in_plan = torch.zeros((n, beams), dtype=torch.bool, device=device)
    if group_codes is not None:                              # (codes bool [vocabulary], cap): diversity only, never a forced code
        group_codes = (torch.as_tensor(group_codes[0], dtype=torch.bool, device=device), int(group_codes[1]))
    written = torch.zeros((n, beams, max_new + 1), dtype=torch.long, device=device)
    if record is not None:                                   # completion-value data: per step the parents, sampled rows' states, where texts finished
        rng, parents, sampled, where_done = np.random.default_rng(0), [], [[] for _ in range(n)], [{} for _ in range(n)]
    score = torch.full((n, beams), float('-inf'), device=device)
    score[:, 0] = 0.
    import heapq
    done = [[] for _ in range(n)]
    best = [[] for _ in range(n)]                            # per prefix: a min-heap of its `beams` best finished scores (best[i][0]: the beams-th best)
    hit = [False] * n
    bars = torch.zeros((n, beams), dtype=torch.long, device=device)
    if stop_bars:                                            # a head ends at its bar, not at the end token
        allowed = allowed.clone()
        allowed[EOS] = False

    def finish(i, value, text):
        if valid is not None and not valid(text):            # an invalid text does not take a finished place
            return
        done[i].append((value, text))
        if len(best[i]) < beams:
            heapq.heappush(best[i], value)
        elif value > best[i][0]:
            heapq.heapreplace(best[i], value)

    could_enter = lambda i, value: len(done[i]) < beams or value > best[i][0]     # _could_enter(done[i], value, beams)
    limit = max_new - 1 if stop_bars else max_new            # the last step a text may still write at: a whole text holds max_new tokens and then its end
    only_end = torch.zeros_like(allowed)
    only_end[EOS] = True
    for t in range(max_new + 1):
        open_ = allowed
        if states is not None:                               # per text: what its atom budget still permits
            block = _blocked(states, torch.isfinite(score).cpu().numpy(), beams, vocabulary, characters)
            open_ = allowed[None, None] & ~torch.from_numpy(block).to(device)
        if planning:
            open_ = _plan_open(open_, vocabulary, bars, in_plan)
        logp = torch.log_softmax(last.masked_fill(~open_, float('-inf')), -1).nan_to_num(nan=float('-inf'), neginf=float('-inf'))
        if t == max_new and not stop_bars:                   # a text of max_new tokens can only end, at the model's own price for the end
            logp = logp.masked_fill(~only_end, float('-inf'))
        candidates = (score[:, :, None] + logp).view(n, beams * vocabulary)
        if lookahead is None and value_head is None and group_codes is not None:
            top, where = _code_capped(candidates, beams, vocabulary, *group_codes)
        elif lookahead is None and value_head is None:
            top, where = candidates.topk(beams, dim=1)
        else:
            top, where = _steered(candidates, beams, vocabulary, t, cache, hidden, allowed, lookahead, value_head)
        parent, token = torch.div(where, vocabulary, rounding_mode='floor'), where % vocabulary
        if nearmiss is not None:                             # BRANCH-DECODER: the pruned candidates ranked beams+1 .. beams+window (before the follow moves on)
            from casmi import branch_decoder
            branch_decoder.nearmiss_step(nearmiss, t, score, logp, candidates, top, written, beams, follow=follow, bar=bar)
        if follow is not None:
            _follow_step(follow, t, score, logp, candidates, top, parent, token, beams)
        if record is not None:
            parents.append(parent.cpu().numpy())
            open_rows = (torch.isfinite(top) & (token != EOS)).cpu().numpy()
            for i in range(n):
                if record[i] is None:
                    continue
                rows = np.flatnonzero(open_rows[i])
                for b in rng.choice(rows, min(len(rows), record[i].get('per_step', 8)), replace=False) if len(rows) else []:
                    sampled[i].append((t, int(b), hidden[i, int(parent[i, b])].half().cpu().numpy(), int(token[i, b])))
        if states is not None:
            states = _advanced(states, parent.cpu().numpy(), token.cpu().numpy(), beams, characters, planning)
        written = written.gather(1, parent[:, :, None].expand(-1, -1, max_new + 1)).clone()
        written[:, :, t] = token
        bars = bars.gather(1, parent) + (token == bar)
        if planning:
            in_plan = (in_plan.gather(1, parent) | (token >= VOCAB)) & (token != bar)
        if follow is not None:                               # what the beam held above a followed text when it was pruned, and what those rows became
            lineage = lineage.gather(1, parent)
            for i, f in enumerate(follow):
                if f is not None and f['fate'] == 'pruned' and f['at'] == t and 'ahead' not in f:
                    kept = torch.isfinite(top[i])
                    lineage[i] = torch.where(kept, torch.arange(beams, device=device), torch.full_like(lineage[i], -1))
                    f['ahead'] = [written[i, b, :t + 1].tolist() if bool(kept[b]) else None for b in range(beams)]
                    f['descendants'] = []
        ended = ((bars >= stop_bars) if stop_bars else (token == EOS)) & torch.isfinite(top)
        at = ended.nonzero()                                 # the finished texts, copied off the card at once (row-major, as listed before)
        if len(at):
            for (i, b), value, text in zip(at.tolist(), top[at[:, 0], at[:, 1]].tolist(), written[at[:, 0], at[:, 1], :t + 1 if stop_bars else t].tolist()):
                finish(i, value, text)
                if record is not None:
                    where_done[i].setdefault(tuple(text), (t, b))
                if follow is not None and follow[i] is not None and int(lineage[i, b]) >= 0:
                    follow[i]['descendants'].append((int(lineage[i, b]), round(value, 3), text))
        edge = cache.start[:, None] + t + 1 >= cache.context    # the model's context is full: no position left for a further token
        full = (t >= limit) | edge
        if cut is not None and t < limit:                    # a text still in the running that only the context stopped
            stopped = (edge & ~ended & torch.isfinite(top)).nonzero()
            if len(stopped):
                for (i, _), value in zip(stopped.tolist(), top[stopped[:, 0], stopped[:, 1]].tolist()):
                    hit[i] = hit[i] or could_enter(i, value)
        score = torch.where(ended | full, torch.full_like(top, float('-inf')), top)
        settled, beaten = [i for i in range(n) if len(done[i]) >= beams], []
        if settled:                                          # nothing still open can beat what is already finished
            most = score.max(1).values.tolist()
            beaten = [i for i in settled if most[i] < best[i][0]]
            if beaten:
                score[beaten] = float('-inf')
        if follow is not None:
            _follow_killed(follow, t, score, full, beaten)
        if not torch.isfinite(score).any():
            break
        cache.reorder(parent)
        last = cache.step(token)
        hidden = cache.hidden
    if cut is not None:
        cut.extend(hit)
    returned = [sorted(d, key=lambda x: -x[0])[:beams] for d in done]
    if record is not None:                                   # label: the text through that token has a descendant in the returned list that parses
        for i in range(n):
            if record[i] is None:
                continue
            good = set()
            for _, text in returned[i]:
                if tuple(text) not in where_done[i] or not record[i]['valid'](text):
                    continue
                t_end, b = where_done[i][tuple(text)]
                for step in range(t_end, -1, -1):
                    good.add((step, b))
                    b = int(parents[step][i, b])
            record[i]['rows'] = [(t, h, token, int((t, b) in good)) for t, b, h, token in sampled[i]]
    if follow is not None:                                   # did the finished text survive the final cut to `beams`
        for f, kept in zip(follow, returned):
            if f is not None and f['fate'] == 'finished':
                f['returned'] = f['score'] >= round(kept[-1][0], 3) if kept else False
    return returned


def write_beam(model, prefixes, *, beams=16, max_new=MAX_STRUCTURE, numbers=False, device='cuda', half=True, budgets=None, cached=None, stop_bars=0, cut=None, follow=None, valid=None,
               lookahead=None, value_head=None, record=None, group_codes=None, nearmiss=None):
    """Beam search for the structure after each prefix (the tokens of a spectrum-first row up to and including the mass
    pair, encode3's `start`). Per prefix: up to `beams` finished continuations as (summed log-probability, structure
    tokens without EOS), best first. Only characters, EOS and (with `numbers`) number tokens can be written. With
    `budgets` (one casmi.formula_budget.Budget or None per prefix) a prefix's texts can only place the heavy atoms of
    its budget and can only end when all are placed; a formula_budget.Head instead holds each text to the heavy atoms
    of the formula head that text writes itself (needs `numbers`). stop_bars: write heads instead of whole texts: a text ends when it
    has written this many '|' (2: formula and scaffold of the S223 form), the bar included, and cannot end before.
    cached: keep keys and values (_Cache) so a step costs one token
    per text instead of the whole row; None uses it whenever the model's layout allows. Without it every step is a full
    forward over all beams of all prefixes. cut: a list that gets one bool a prefix, True when a text still in the
    running (it could have entered the prefix's returned texts) was stopped by the end of the model's context rather
    than by max_new: that prefix's list may lack an answer that a shorter prefix would have let the beam finish.
    follow (evaluation only, cached beam): one dict a prefix or None; a dict's 'tokens' (a given text and EOS) is
    followed through the search and the dict gets its fate ('finished', 'pruned', 'masked', 'settled', 'length',
    'closed', 'overlong'), the step `at`, and per step (step, summed score, rank among the step's candidates, the
    beam's cutoff); a pruned text also gets its rank and margin there, a finished one whether it was `returned`.
    valid (cached beam): valid(tokens) -> bool; a finished text that fails it takes no finished place.
    lookahead / value_head (cached beam; casmi.spectrum_likelihood._steered): steer which candidates are kept by a
    greedy lookahead of k tokens or lambda * log v of a completion-value head (dict A [width, vocabulary], w [width],
    b, lam; 'shuffle': a seed that permutes the bonus among the candidates, a placebo). record (cached beam): one
    dict or None a prefix ('valid' callable, 'per_step'); it gets 'rows': (step, parent state, token, label) for
    sampled kept texts, label 1 when the text through that token has a returned descendant that parses. nearmiss
    (cached beam; casmi.branch_decoder.NearMiss or None a prefix): records the pruned candidates near the cut."""
    import torch
    if cached or (cached is None and _plain(model)):
        return _write_beam_cached(model, prefixes, beams, max_new, numbers, device, half, budgets, stop_bars, cut, follow, valid, lookahead, value_head, record, group_codes,
                                  nearmiss)
    if nearmiss is not None:
        raise NotImplementedError('near-miss recording needs the cached beam')
    if stop_bars:
        raise NotImplementedError('heads that end at a bar need the cached beam')
    if follow is not None or valid is not None or lookahead is not None or value_head is not None or record is not None:
        raise NotImplementedError('following, gating, lookahead, a value head or value data need the cached beam')
    if group_codes is not None or (hasattr(model, 'embed') and plan_vocabulary(model.embed.weight.shape[0])):
        raise NotImplementedError('a plan model and code grouping need the cached beam')
    states = [[b] * beams if b is not None else None for b in budgets] if budgets is not None else None
    characters = [chr(32 + k) for k in range(BYTES)]
    n = len(prefixes)
    start = torch.tensor([len(p) for p in prefixes], device=device)
    cap = int(start.max()) + max_new + 2                         # room for max_new tokens and the end
    context = (getattr(model, 'config', None) or {}).get('context')
    if context:                                                  # a text that would run past the model's positions is dropped, not fed
        cap = min(cap, int(context) + 1)
    seq = torch.full((n, beams, cap), PAD, dtype=torch.long, device=device)
    for i, p in enumerate(prefixes):
        seq[i, :, :len(p)] = torch.as_tensor(np.asarray(p, np.int64), device=device)
    length = start[:, None].expand(n, beams).clone()
    score = torch.full((n, beams), float('-inf'), device=device)
    score[:, 0] = 0.
    done, allowed = [[] for _ in range(n)], None
    hit = [False] * n
    rows = torch.arange(n * beams, device=device)
    with torch.no_grad():
        for _ in range(max_new + 1):
            if not torch.isfinite(score).any():
                break
            width = int(length.max())
            with torch.autocast(device_type='cuda' if 'cuda' in str(device) else 'cpu', dtype=torch.float16 if 'cuda' in str(device) else torch.bfloat16, enabled=half):
                logits = model(seq.view(n * beams, cap)[:, :width])
            last = logits[rows, length.view(-1) - 1].float()
            if allowed is None:
                allowed = torch.zeros(last.shape[-1], dtype=torch.bool, device=device)
                allowed[BYTE0:BYTE0 + BYTES] = True
                allowed[EOS] = True
                if numbers:
                    allowed[WHOLE0:WHOLE0 + WHOLE] = True
                    allowed[MILLI0:MILLI0 + MILLI] = True
            open_ = allowed
            if states is not None:                               # per text: what its atom budget still permits
                block = _blocked(states, torch.isfinite(score).cpu().numpy(), beams, last.shape[-1], characters).reshape(n * beams, -1)
                open_ = allowed[None] & ~torch.from_numpy(block).to(device)
            logp = torch.log_softmax(last.masked_fill(~open_, float('-inf')), -1).nan_to_num(nan=float('-inf'), neginf=float('-inf'))
            at_end = (length - start[:, None] >= max_new).view(-1)   # a text of max_new tokens can only end, at the model's own price for the end
            if bool(at_end.any()):
                only_end = torch.zeros_like(allowed)
                only_end[EOS] = True
                logp = logp.masked_fill(~(only_end[None] | ~at_end[:, None]), float('-inf'))
            vocabulary = logp.shape[-1]
            top, where = (score.view(-1, 1) + logp).view(n, beams * vocabulary).topk(beams, dim=1)
            parent, token = torch.div(where, vocabulary, rounding_mode='floor'), where % vocabulary
            if states is not None:
                states = _advanced(states, parent.cpu().numpy(), token.cpu().numpy(), beams, characters)
            seq = seq.gather(1, parent[:, :, None].expand(-1, -1, cap)).clone()
            length = length.gather(1, parent)
            seq.scatter_(2, length[:, :, None], token[:, :, None])
            length = (length + 1).clamp(max=cap - 1)
            ended = (token == EOS) & torch.isfinite(top)
            for i, b in ended.nonzero().tolist():
                done[i].append((float(top[i, b]), seq[i, b, int(start[i]):int(length[i, b]) - 1].tolist()))
            if cut is not None and context and cap == int(context) + 1:   # the context, not max_new, set the cap
                for i, b in ((length >= cap - 1) & ~ended & torch.isfinite(top) & (length - start[:, None] < max_new)).nonzero().tolist():
                    hit[i] = hit[i] or _could_enter(done[i], float(top[i, b]), beams)
            score = torch.where(ended | (length >= cap - 1), torch.full_like(top, float('-inf')), top)
            for i in range(n):                                   # nothing still open can beat what is already finished
                if len(done[i]) >= beams and float(score[i].max()) < sorted(d[0] for d in done[i])[-beams]:
                    score[i] = float('-inf')
    if cut is not None:
        cut.extend(hit)
    return [sorted(d, key=lambda x: -x[0])[:beams] for d in done]


def lane_openings(model, prefixes, heads, depth, count, *, device='cuda', half=True):
    """Per prefix: (log-probability of its given head tokens, [(log-probability, opening tokens)] of the `count`
    likeliest openings of `depth` characters after the head, best first), among the tokens a beam may write (number
    tokens only inside the head; an opening holds characters and no end). One cached pass for all prefixes."""
    import torch
    n, longest = len(prefixes), max(len(h) for h in heads)
    cache = _Cache(model, prefixes, device=device, half=half)
    cache.begin(count, longest + depth)
    last = cache.first[:, None, :].expand(n, count, -1)
    vocabulary = last.shape[-1]
    head_allowed = _open_tokens(vocabulary, True, device)
    chars = _open_tokens(vocabulary, False, device)
    chars[EOS] = False
    score = torch.full((n, count), float('-inf'), device=device)
    score[:, 0] = 0.
    head_score = torch.zeros(n, device=device)
    written = torch.zeros((n, count, depth), dtype=torch.long, device=device)
    steps = longest + depth
    for t in range(steps):
        forced = [t < len(h) for h in heads]                     # a prefix still inside its given head
        logp_head = torch.log_softmax(last.masked_fill(~head_allowed, float('-inf')), -1)
        logp_char = torch.log_softmax(last.masked_fill(~chars, float('-inf')), -1).nan_to_num(nan=float('-inf'), neginf=float('-inf'))
        token = torch.zeros((n, count), dtype=torch.long, device=device)
        parent = torch.arange(count, device=device)[None].expand(n, count).clone()
        for i, h in enumerate(heads):
            at = t - len(h)                                      # position in the opening (negative: in the head)
            if forced[i]:
                token[i] = int(h[t])
                head_score[i] += logp_head[i, 0, int(h[t])]
            elif at < depth:
                top, where = (score[i, :, None] + logp_char[i]).view(-1).topk(count)
                parent[i], token[i] = torch.div(where, vocabulary, rounding_mode='floor'), where % vocabulary
                written[i] = written[i].gather(0, parent[i][:, None].expand(-1, depth)).clone()
                written[i, :, at] = token[i]
                score[i] = top
        if t + 1 == steps:
            break
        cache.reorder(parent)
        last = cache.step(token)
    out = []
    for i in range(n):
        keep = torch.isfinite(score[i])
        out.append((float(head_score[i]), [(float(v), w.tolist()) for v, w in zip(score[i][keep].tolist(), written[i][keep])]))
    return out


def write_mixed(model, prefixes, *, beams=64, lanes=2, lane_width=12, depth=3, samples=24, temperature=1.05, top_p=1., numbers=False, device='cuda',
                half=True, budgets=None, seed=0, placebo=False, valid=None, max_new=MAX_STRUCTURE, lane_budget=None, count=32):
    """A mixed writer (supply, Nov 24 2026): a protected beam of `beams`; `lanes` restart beams of `lane_width`, each
    under an opening of `depth` characters written after the head of the protected beam's best text, chosen among the
    model's `count` likeliest openings there that no protected text under that head begins with (placebo: a seeded
    random choice among those openings instead of the likeliest); and `samples` draws at `temperature`. Per prefix:
    the distinct finished texts, likeliest first; a lane's texts carry the summed score of the head and opening before
    them. budgets as write_beam (protected beam and draws); lane_budget(head text, opening text) gives a lane's budget
    (None: that opening is skipped). valid(tokens) gates the protected beam's finished texts and filters the rest."""
    bar = BYTE0 + ord('|') - 32
    found = [dict() for _ in prefixes]

    def add(i, score, tokens):
        key = tuple(int(t) for t in tokens)
        if key not in found[i] or score > found[i][key]:
            found[i][key] = score

    for i, f in enumerate(write_beam(model, prefixes, beams=beams, numbers=numbers, device=device, half=half, budgets=budgets, valid=valid, max_new=max_new)):
        for score, tokens in f:
            add(i, score, tokens)
    rng = np.random.default_rng(seed)
    ready = [i for i in range(len(prefixes)) if found[i] and lanes]
    heads = {}
    for i in ready:
        best = max(found[i], key=found[i].get)
        heads[i] = list(best[:best.index(bar) + 1]) if bar in best else []
    work = []                                                    # (prefix index, lane prefix, tokens before the lane's text, its writing score, budget)
    if ready:
        got = lane_openings(model, [prefixes[i] for i in ready], [heads[i] for i in ready], depth, count, device=device, half=half)
        for i, (head_score, options) in zip(ready, got):
            head = heads[i]
            taken = {k[len(head):len(head) + depth] for k in found[i] if list(k[:len(head)]) == head}
            options = [(v, o) for v, o in options if tuple(o) not in taken]
            if placebo:
                options = [options[k] for k in rng.permutation(len(options))]
            for v, o in options:
                lane_b = lane_budget(text_of(head[:-1]) or '', ''.join(chr(32 + t - BYTE0) for t in o)) if lane_budget is not None and head else None
                if lane_budget is not None and head and lane_b is None:
                    continue
                lane = np.concatenate([np.asarray(prefixes[i], np.int64), np.asarray(head + o, np.int64)]).astype(np.asarray(prefixes[i]).dtype)
                work.append((i, lane, head + o, head_score + v, lane_b))
                if sum(w[0] == i for w in work) >= lanes:
                    break
    if work:
        lane_found = write_beam(model, [w[1] for w in work], beams=lane_width, numbers=False, device=device, half=half,
                                budgets=[w[4] for w in work] if lane_budget is not None else None, max_new=max_new)
        for (i, _, before, given, _), f in zip(work, lane_found):
            for score, tokens in f:
                text = before + list(tokens)
                if valid is None or valid(text):
                    add(i, given + score, text)
    if samples:
        for i, f in enumerate(write_sample(model, prefixes, samples=samples, temperature=temperature, top_p=top_p, numbers=numbers, device=device, half=half,
                                           seed=seed, budgets=budgets, max_new=max_new)):
            for score, tokens in f:
                if valid is None or valid(tokens):
                    add(i, score, tokens)
    return [sorted(((v, list(k)) for k, v in f.items()), key=lambda x: -x[0]) for f in found]


def write_sample(model, prefixes, *, samples=64, temperature=1., max_new=MAX_STRUCTURE, numbers=False, device='cuda', half=True, seed=0, rows=256, cached=None, top_p=1., budgets=None, cut=None):
    """Ancestral samples of the structure after each prefix (write_beam's prefixes). Per prefix: its distinct finished
    continuations among `samples` draws at `temperature`, as (summed log-probability at temperature 1, structure tokens
    without EOS), likeliest first. A draw that reaches the model's context unfinished is dropped. cached as in
    write_beam; `rows` bounds how many texts are open at once. budgets as in write_beam (cached sampler only): a draw
    can only place the heavy atoms of its budget; its score is then the log-probability among the permitted tokens.
    cut: a list that gets one bool a prefix, True when a draw was dropped at the end of the context (not at max_new)."""
    import torch
    hit = [False] * len(prefixes)
    generator = torch.Generator(device=device).manual_seed(seed)
    context = (getattr(model, 'config', None) or {}).get('context')
    found = [{} for _ in prefixes]
    if cached or (cached is None and _plain(model)):
        n = len(prefixes)
        cache = _Cache(model, prefixes, device=device, half=half)
        allowed = _open_tokens(cache.first.shape[-1], numbers, device)
        characters = [chr(32 + k) for k in range(BYTES)]
        each = max(1, min(samples, rows // max(n, 1)))
        for lo in range(0, samples, each):
            width = min(each, samples - lo)
            cache.begin(width, max_new)
            last = cache.first[:, None, :].expand(n, width, -1)
            written = torch.zeros((n, width, max_new + 1), dtype=torch.long, device=device)
            total, open_ = torch.zeros((n, width), device=device), torch.ones((n, width), dtype=torch.bool, device=device)
            states = [[b] * width if b is not None else None for b in budgets] if budgets is not None else None
            same = np.tile(np.arange(width), (n, 1))
            for t in range(max_new + 1):
                masked = last.masked_fill(~allowed, float('-inf'))
                stuck = None
                if states is not None:                            # per draw: what its atom budget still permits
                    block = torch.from_numpy(_blocked(states, open_.cpu().numpy(), width, masked.shape[-1], characters)).to(device)
                    stuck = ~(allowed[None, None] & ~block).any(-1)
                    block[..., EOS] &= ~stuck                      # a draw with nothing permitted ends and is not kept
                    masked = masked.masked_fill(block, float('-inf'))
                draw = _nucleus(torch.softmax(masked / temperature, -1), top_p)
                token = torch.multinomial(draw.view(n * width, -1), 1, generator=generator).view(n, width)
                total = total + torch.where(open_, torch.log_softmax(masked, -1).gather(2, token[:, :, None])[:, :, 0], torch.zeros_like(total))
                written[:, :, t] = token
                if states is not None:
                    states = _advanced(states, same, token.cpu().numpy(), width, characters)
                for i, b in (open_ & (token == EOS) & (True if stuck is None else ~stuck)).nonzero().tolist():
                    found[i].setdefault(tuple(written[i, b, :t].tolist()), float(total[i, b]))
                edge = cache.start[:, None] + t + 1 >= cache.context
                if t + 1 < max_new:                              # a draw still open that only the context stopped
                    for i in (open_ & (token != EOS) & edge).any(1).nonzero()[:, 0].tolist():
                        hit[i] = True
                open_ = open_ & (token != EOS) & (t + 1 < max_new) & ~edge
                if not bool(open_.any()):
                    break
                last = cache.step(token)
        if cut is not None:
            cut.extend(hit)
        return [sorted(((v, list(k)) for k, v in f.items()), key=lambda x: -x[0]) for f in found]
    if budgets is not None:
        raise NotImplementedError('budgets need the cached sampler')
    work = [i for i in range(len(prefixes)) for _ in range(samples)]
    allowed = None
    with torch.no_grad():
        for lo in range(0, len(work), rows):
            owner = work[lo:lo + rows]
            start = torch.tensor([len(prefixes[i]) for i in owner], device=device)
            cap = int(start.max()) + max_new + 1
            if context:
                cap = min(cap, int(context) + 1)
            seq = torch.full((len(owner), cap), PAD, dtype=torch.long, device=device)
            for r, i in enumerate(owner):
                seq[r, :len(prefixes[i])] = torch.as_tensor(np.asarray(prefixes[i], np.int64), device=device)
            length, total = start.clone(), torch.zeros(len(owner), device=device)
            open_ = torch.ones(len(owner), dtype=torch.bool, device=device)
            index = torch.arange(len(owner), device=device)
            while bool(open_.any()):
                with torch.autocast(device_type='cuda' if 'cuda' in str(device) else 'cpu', dtype=torch.float16 if 'cuda' in str(device) else torch.bfloat16, enabled=half):
                    logits = model(seq[:, :int(length[open_].max())])
                last = logits[index, (length - 1).clamp(max=logits.shape[1] - 1)].float()
                if allowed is None:
                    allowed = torch.zeros(last.shape[-1], dtype=torch.bool, device=device)
                    allowed[BYTE0:BYTE0 + BYTES] = True
                    allowed[EOS] = True
                    if numbers:
                        allowed[WHOLE0:WHOLE0 + WHOLE] = True
                        allowed[MILLI0:MILLI0 + MILLI] = True
                last = last.masked_fill(~allowed, float('-inf'))
                token = torch.multinomial(_nucleus(torch.softmax(last / temperature, -1), top_p), 1, generator=generator)[:, 0]
                total = total + torch.where(open_, torch.log_softmax(last, -1).gather(1, token[:, None])[:, 0], torch.zeros_like(total))
                seq[index[open_], length[open_]] = token[open_]
                ended = open_ & (token == EOS)
                length = torch.where(open_, (length + 1).clamp(max=cap - 1), length)
                for r in ended.nonzero()[:, 0].tolist():
                    text = tuple(seq[r, int(start[r]):int(length[r]) - 1].tolist())
                    found[owner[r]].setdefault(text, float(total[r]))
                if context and cap == int(context) + 1:          # the context, not max_new, set the cap
                    for r in (open_ & ~ended & (length >= cap - 1) & (length - start < max_new)).nonzero()[:, 0].tolist():
                        hit[owner[r]] = True
                open_ = open_ & ~ended & (length < cap - 1)
    if cut is not None:
        cut.extend(hit)
    return [sorted(((v, list(k)) for k, v in f.items()), key=lambda x: -x[0]) for f in found]


def prefix_tokens2(text, mass, precursor, adduct, instrument, energy, fine=False):
    """Format-2 tokens up to and including PK; text None for a row without a structure. None when a given structure cannot
    be written."""
    written = []
    if text is not None:
        written = structure_tokens(text, fine)
        if not written or len(written) > MAX_STRUCTURE:
            return None
        if milli_pair(mass, fine)[0] == UNK:
            return None
    adduct = ADDUCT_UNKNOWN if adduct is None or not 0 <= int(adduct) < ADDUCTS - 1 else ADDUCT0 + int(adduct)
    instrument = INSTRUMENT_UNKNOWN if instrument is None or not 0 <= int(instrument) < INSTRUMENTS else INSTRUMENT0 + int(instrument)
    return ([BOS] + written + [SEP, *(milli_pair(mass, fine) if text is not None else (UNK, UNK)), *milli_pair(precursor, fine),
            adduct, instrument, energy_token(energy), PK])


def encode2(text, mass, precursor, adduct, instrument, energy, mz, intensity, *, max_peaks=MAX_PEAKS, floor=FLOOR, fine=False, notes=False, peaks=None):
    """Format-2 (tokens, start), or None. notes: child-side isotope annotations (isotope_notes), nothing a later peak reveals.
    peaks: this spectrum's peak tokens as peak_tokens (with these options) gives them, when already made (a reader scoring
    many structures under one spectrum makes them once); mz and intensity are then not read."""
    prefix = prefix_tokens2(text, mass, precursor, adduct, instrument, energy, fine)
    if peaks is None:
        peaks = peak_tokens(mz, intensity, max_peaks=max_peaks, floor=floor, fine=fine, notes=isotope_notes(mz, intensity)[1] if notes else None)
    if prefix is None or not peaks:
        return None
    return np.asarray(prefix + peaks + [EOS], np.int32 if notes else np.int16), len(prefix)


# Typed relations between peaks (owner's graph model, 2026-11-12): a mass difference that matches one of these within
# RELATION_TOLERANCE thousandths. Types 1..16: between two peaks; 17..32: between the precursor and a peak; 0: none.
RELATION_LOSSES = (('13C', 1.003355), ('H', 1.007825), ('H2', 2.015650), ('CH2', 14.015650), ('CH3', 15.023475), ('O', 15.994915), ('NH3', 17.026549),
                   ('H2O', 18.010565), ('CO', 27.994915), ('C2H4', 28.031300), ('CH2O', 30.010565), ('CH3OH', 32.026215), ('C2H2O', 42.010565),
                   ('CO2', 43.989829), ('HCOOH', 46.005479), ('C6H10O5', 162.052824))
RELATION_TOLERANCE = 2
RELATION_TYPES = 1 + 2 * len(RELATION_LOSSES)


def relation_table(fine=False):
    """type of a mass difference given in thousandths (index), 0 where it matches no listed loss; with fine the index is in
    ten-thousandths and the window is the same width about the loss rounded to ten-thousandths."""
    unit = 10000 if fine else 1000
    reach = RELATION_TOLERANCE * (unit // 1000)
    table = np.zeros(int(round(RELATION_LOSSES[-1][1] * unit)) + reach + 2, np.int64)
    for kind, (_, mass) in enumerate(RELATION_LOSSES, 1):
        centre = int(round(mass * unit))
        table[centre - reach:centre + reach + 1] = kind
    return table


def relation_types(tokens, table, fine=False):
    """[rows, n, n] relation type of query position i towards key position j, from the tokens alone (format 2).

    A position's anchor is the last peak whose m/z it has fully read (its own peak from the thousandths token on, the
    peak before at a whole-m/z token). Towards a key inside an earlier or the same peak: the type of anchor m/z minus
    that peak's m/z. Towards the two precursor tokens: the precursor-family type of precursor minus anchor. Everything
    else, and every pair whose difference matches no listed loss, is 0. Entry (i, j) uses no token after i.
    """
    import torch
    rows, n = tokens.shape
    position = torch.arange(n, device=tokens.device)
    start = (tokens == PK).float().argmax(1) + 1                                   # first peak token
    has = (tokens == PK).any(1)
    since = position[None] - start[:, None]
    peak, phase = torch.div(since, 3, rounding_mode='floor'), since % 3
    first = (start[:, None] + 3 * peak).clamp(0, n - 1)
    whole, milli = tokens.gather(1, first), tokens.gather(1, (first + 1).clamp(0, n - 1))
    unit, second, span = (10000, FINE0, FINE) if fine else (1000, MILLI0, MILLI)
    full = (since >= 0) & (whole >= WHOLE0) & (whole < WHOLE0 + WHOLE) & (milli >= second) & (milli < second + span) & (first + 1 < n) & has[:, None]
    mass = (whole - WHOLE0) * unit + (milli - second)                              # the m/z, in the table's unit, of the peak a position lies in
    before = torch.roll(mass, 1, 1), torch.roll(full, 1, 1), torch.roll(peak, 1, 1)
    own = phase >= 1
    anchor_mass = torch.where(own, mass, before[0])
    anchor_peak = torch.where(own, peak, before[2])
    anchor_ok = torch.where(own, full, before[1] & (since >= 1))
    difference = anchor_mass[:, :, None] - mass[:, None, :]
    usable = anchor_ok[:, :, None] & full[:, None, :] & (peak[:, None, :] <= anchor_peak[:, :, None]) & (difference >= 0) & (difference < len(table))
    kinds = table[difference.clamp(0, len(table) - 1)] * usable
    at = (start - 6).clamp(0, n - 1)                                               # precursor whole, then thousandths
    p_whole, p_milli = tokens.gather(1, at[:, None])[:, 0], tokens.gather(1, (at + 1).clamp(0, n - 1)[:, None])[:, 0]
    p_ok = has & (start >= 6) & (p_whole >= WHOLE0) & (p_whole < WHOLE0 + WHOLE) & (p_milli >= second) & (p_milli < second + span)
    loss = ((p_whole - WHOLE0) * unit + (p_milli - second))[:, None] - anchor_mass
    family = table[loss.clamp(0, len(table) - 1)]
    family = torch.where((family > 0) & anchor_ok & p_ok[:, None] & (loss >= 0) & (loss < len(table)), family + len(RELATION_LOSSES), torch.zeros_like(family))
    for shift in (0, 1):
        column = (at + shift).clamp(0, n - 1)[:, None, None].expand(rows, n, 1)
        kinds = kinds.scatter(2, column, family[:, :, None])
    return kinds


def encode3(text, measured, precursor, adduct, instrument, energy, mz, intensity, *, max_peaks=MAX_PEAKS, floor=FLOOR, fine=False, notes=False, marker='', peaks=None):
    """The same row in the other order, for writing a structure from a spectrum (one model, both directions; owner,
    2026-11-12): the spectrum first, laid out as a row without a structure (BOS SEP UNK UNK <precursor> <adduct>
    <instrument> <energy> PK <peaks>), then SEP <neutral mass> <structure characters> EOS. (tokens, start) with start
    at the first structure character, or None.

    measured: the neutral mass worked out from the input (measured_mass of the precursor and the adduct), or None for
    two UNK tokens. Everything before `start` is what a query supplies; the structure's own exact mass must not be
    passed here (the first version did, which told the writer the answer's mass to the millidalton; Astra, 2026-11-12).
    marker: characters written after the peaks and before the mass, naming a spectrum that was not measured (S224); a
    query never carries one. peaks: as encode2's (the parent-side notes with `notes`)."""
    written = structure_tokens(text, fine)
    if not written or len(written) > MAX_STRUCTURE:
        return None
    head = prefix_tokens2(None, None, precursor, adduct, instrument, energy, fine)
    if peaks is None:                                            # parent side: the spectrum is given
        peaks = peak_tokens(mz, intensity, max_peaks=max_peaks, floor=floor, fine=fine, notes=isotope_notes(mz, intensity)[0] if notes else None)
    if not peaks:
        return None
    tag = [BYTE0 + ord(c) - 32 for c in marker]                  # e.g. 'SYNTH_RULE' on a synthetic spectrum: after the peaks, so the
    tokens = head + peaks + tag + [SEP, *milli_pair(measured, fine)] + written + [EOS]      # label positions before PK stay where they are
    if len(tokens) > context_for2(max_peaks):
        return None
    return np.asarray(tokens, np.int32 if notes else np.int16), len(head) + len(peaks) + len(tag) + 3


def head_layout(text):
    """'256,128,64,8x8' -> (256, 128, 64, 8, 8, 8, 8, 8, 8, 8, 8): attention head widths; AxB is A heads of width B."""
    out = []
    for part in str(text).split(','):
        count, _, each = part.partition('x')
        out += [int(each)] * int(count) if each else [int(count)]
    return tuple(out)


def build_model(width=512, layers=8, heads=8, context=CONTEXT, dropout=0., rope=False, zero_init=False, swiglu=False, rmsnorm=False, qk_norm=False,
                head_widths=None, gaussian_sine=False, relations=False, fine=False, notes=False, relation_layers=0, vocab=None, scheme=1, roles=False, rope_scale=1.,
                peak_features=None, teacher=None, feature_dropout=None, input_attention=None, fingerprint=0):
    """Decoder-only transformer over the row tokens; the output layer is the tied embedding.

    input_attention (S298, long11): 'full' lets the positions of a spectrum-first row's input block (input_block_ends)
    attend to one another both ways; everything else stays causal. None: causal everywhere (every model before long11).

    feature_dropout (scheme-1 peak features, long10; owner 2026-11-17): shares of the feature columns hidden from a
    training row, one drawn per row with equal chances (e.g. [0, .2, .4]); the projection then reads the values and a
    "not given" flag per column (peak_features1.drop_columns), 2 x DIM inputs. Eval mode (reading, the held-out measure,
    the cached writer) hides nothing. Scheme 2 (the 316M, big300i; code15 efaa9dc): the same rule over the computed
    columns of the groups asked (hidden_columns, feature_input), the shares drawn once in forward so that the teacher's
    states are hidden from a row with that row's share (and --teacher-dropout is not used).

    vocab, scheme, roles: scheme 2 (casmi.tokens2, S237) gives its vocabulary size here; with `roles` every number token
    also gets a learned embedding of what it is a number of (count, precursor, fragment, mass; zero at the start).
    peak_features: groups of casmi.peak_features (S282) computed from the token ids in the forward pass and added to the
    embeddings through one linear map that starts at zero (a resumed checkpoint is the same function at the start).
    teacher: dict(path=<checkpoint>, mid=6, dropout=.25): the frozen model of that checkpoint (the 40M) reads each P2S
    row's prompt and its states go into the prompt's tokens (casmi.teacher_states, S282 group E) through a second
    zero-started map; a share `dropout` of training rows goes without them. CASMI_TEACHER overrides the path.

    fingerprint (latent1, S301): bits of a fingerprint head (FP_BITS: 1,024-bit Morgan radius 2 then MACCS 166) read
    from the mean state over a spectrum-first row's input block (positions 1..B-1, input_block_ends); fitted with a
    BCE loss (trainer --fp-weight). The head is the last parameter; a checkpoint without it gets it at its start.

    head_widths: attention heads of unequal width (a few wide heads beside many narrow ones); their sum is the width of
    the query/key/value projections and replaces `heads`. Adjacent heads of one width share an attention call.
    gaussian_sine: feed-forward v * exp(-w^2 / 2) * sin(u) from three projections u, v, w of the input, each 3/4 of the
    gated hidden width (the parameters of the swiglu one).
    relations: typed relations between peaks (relation_types) as a learned attention bias per head and type, shared by
    all layers; half of the heads start with a preference for related peaks, the others at zero. Format 2 rows.
    relation_layers: only this many layers from the bottom get the biases (0: all). A biased layer cannot use the fused
    attention kernel: with all twelve the first run made 59% of the plain model's updates in equal time.

    rope: rotary positions in every attention layer instead of a learned absolute table (the peak block starts wherever
    the structure ends). zero_init: each block's two output projections start at zero, so a block starts as the identity.
    swiglu: gated feed-forward (SiLU gate, hidden 8/3 of the width, about the parameters of the 4x GELU one). rmsnorm:
    RMSNorm in place of LayerNorm. qk_norm: queries and keys normalised, with one learned scale per head.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn
    if peak_features:                                    # scheme 2: casmi.peak_features (S282, the 316M); scheme 1: its port (long10, the 40M)
        if scheme == 2:
            from casmi import peak_features as _pf
        else:
            from casmi import peak_features1 as _pf
        peak_features = _pf.parse_groups(peak_features if isinstance(peak_features, str) else ','.join(peak_features))
    widths =tuple(int(w) for w in head_widths) if head_widths else (width // heads,) * heads
    attention = sum(widths)
    runs, first = [], 0                      # (first channel, first head, heads, head width) per run of equal heads
    while first < len(widths):
        stop = first
        while stop < len(widths) and widths[stop] == widths[first]:
            stop += 1
        runs.append((sum(widths[:first]), first, stop - first, widths[first]))
        first = stop
    if rope and any(w % 2 for w in widths):
        raise ValueError('rotary positions need even head widths')
    if input_attention not in (None, 'causal', 'full'):
        raise ValueError(f'input_attention {input_attention!r}: None, causal or full')
    input_attention = None if input_attention == 'causal' else input_attention
    if input_attention and (scheme != 1 or notes):
        raise ValueError('input_attention full reads scheme-1 rows without notes')
    hidden = int(8 * width / 3 / 32) * 32
    third = 3 * hidden // 4
    norm = (lambda: nn.RMSNorm(width)) if rmsnorm else (lambda: nn.LayerNorm(width))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = norm(), norm()
            self.qkv, self.proj = nn.Linear(width, 3 * attention), nn.Linear(attention, width)
            if gaussian_sine:
                self.gate, self.out = nn.Linear(width, 3 * third), nn.Linear(third, width)
            elif swiglu:
                self.gate, self.out = nn.Linear(width, 2 * hidden), nn.Linear(hidden, width)
            else:
                self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
            if qk_norm:
                self.scale = nn.Parameter(torch.full((len(widths), 1, 1), 10.))
            self.drop = nn.Dropout(dropout)

        def feed(self, x):
            if gaussian_sine:
                u, v, w = self.gate(x).chunk(3, -1)
                return self.out(v * torch.exp(-.5 * w.square()) * torch.sin(u))
            if not swiglu:
                return self.mlp(x)
            a, b = self.gate(x).chunk(2, -1)
            return self.out(F.silu(a) * b)

        def forward(self, x, rotation, bias=None, see=None):
            b, n, _ = x.shape
            projected = self.qkv(self.ln1(x)).chunk(3, -1)
            parts = []
            for at, first, count, each in runs:
                q, k, v = (z[..., at:at + count * each].reshape(b, n, count, each).transpose(1, 2) for z in projected)
                if rotation is not None:
                    cos, sin = rotation[each]
                    turn = lambda y: torch.stack((y[..., ::2] * cos - y[..., 1::2] * sin, y[..., ::2] * sin + y[..., 1::2] * cos), -1).flatten(-2)
                    q, k = turn(q), turn(k)
                if qk_norm:
                    q, k = F.normalize(q, dim=-1) * self.scale[first:first + count], F.normalize(k, dim=-1)
                if bias is None and see is None:
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout if self.training else 0.)
                elif bias is None:                           # S298: input blocks both ways
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=see, dropout_p=dropout if self.training else 0.)
                else:
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, first:first + count].to(q.dtype), dropout_p=dropout if self.training else 0.)
                parts.append(a.transpose(1, 2).reshape(b, n, count * each))
            x = x + self.drop(self.proj(parts[0] if len(parts) == 1 else torch.cat(parts, -1)))
            return x + self.drop(self.feed(self.ln2(x)))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = dict(width=width, layers=layers, heads=heads, context=context, dropout=dropout, rope=rope, zero_init=zero_init,
                               swiglu=swiglu, rmsnorm=rmsnorm, qk_norm=qk_norm, head_widths=list(widths) if head_widths else None, gaussian_sine=gaussian_sine,
                               relations=relations, fine=fine, notes=notes, relation_layers=relation_layers)
            if scheme != 1 or vocab or roles:                # written only for a model that has them: a scheme-1 checkpoint keeps its old config
                self.config.update(vocab=vocab, scheme=scheme, roles=roles)
            if rope_scale != 1.:                             # S273: rotary position interpolation for a context longer than the one fitted
                self.config.update(rope_scale=rope_scale)
            if peak_features:                                # S282: written only when used
                self.config.update(peak_features=list(peak_features))
            if feature_dropout:                              # long10: written only when used
                self.config.update(feature_dropout=[float(s) for s in feature_dropout])
            if input_attention:                              # S298: written only when used (an older reader refuses the key)
                self.config.update(input_attention=input_attention)
            if teacher:
                self.config.update(teacher=dict(teacher))
            if fingerprint:                                  # latent1: written only when used
                self.config.update(fingerprint=int(fingerprint))
            self.embed = nn.Embedding(vocab or (VOCAB_FINE if fine else VOCAB), width)
            if roles:
                from casmi import tokens2
                self._roles_of = tokens2.roles
                self.role = nn.Embedding(tokens2.ROLES, width)
            self.position = None if rope else nn.Embedding(context, width)
            if notes:
                self.note_carbons, self.note_plus_two = nn.Embedding(64, width), nn.Embedding(4, width)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.ln = norm()
            for module in self.modules():              # small initial weights: the output layer is the tied embedding
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            if notes:                                      # annotations start silent
                nn.init.zeros_(self.note_carbons.weight); nn.init.zeros_(self.note_plus_two.weight)
            if roles:
                nn.init.zeros_(self.role.weight)
            if zero_init:
                for block in self.blocks:
                    nn.init.zeros_(block.proj.weight)
                    nn.init.zeros_(block.out.weight if swiglu or gaussian_sine else block.mlp[2].weight)
            if relations:
                start = torch.zeros(len(widths), RELATION_TYPES)
                start[:len(widths) // 2, 1:] = 1.
                self.relation = nn.Parameter(start)
                self.register_buffer('relation_table', torch.as_tensor(relation_table(fine)), persistent=False)
            if rope:
                for each in sorted(set(widths)):
                    angle = (torch.arange(context) * rope_scale)[:, None] / (10000 ** (torch.arange(0, each, 2) / each))[None]
                    self.register_buffer(f'cos{each}', angle.cos(), persistent=False)
                    self.register_buffer(f'sin{each}', angle.sin(), persistent=False)
            if peak_features:                                # last parameter: saved optimizer and averaging lists stay in order
                if notes or fine:
                    raise ValueError('peak features read plain tokens: not with notes or fine m/z')
                self._feature_groups, self._features_of = peak_features, _pf.features
                self._feature_drop = [float(s) for s in feature_dropout] if feature_dropout else None
                self.feature = nn.Linear(getattr(_pf, 'dim', lambda groups: _pf.DIM)(peak_features) * (2 if self._feature_drop else 1), width, bias=False)
                nn.init.zeros_(self.feature.weight)
                if self._feature_drop and scheme == 2:       # the 316M (big300i, code15 efaa9dc): the computed columns of the groups asked
                    active = torch.zeros(_pf.DIM, dtype=torch.bool)
                    for g in peak_features:
                        active[_pf.OFFSET[g]:_pf.OFFSET[g] + len(_pf.COLUMNS[g])] = True
                    self.register_buffer('feature_active', active, persistent=False)
            elif feature_dropout:
                raise ValueError('feature dropout needs peak features')
            if teacher:                                      # after `feature`: the last parameter
                import os
                from casmi import teacher_states as _ts
                if scheme != 2:
                    raise ValueError('the teacher reads scheme-2 prompts')
                object.__setattr__(self, '_teacher', _ts.load(os.environ.get('CASMI_TEACHER') or teacher['path']))      # not a submodule: never saved, never fitted
                self._teacher_mid, self._teacher_drop = int(teacher.get('mid', 6)), float(teacher.get('dropout', .25))
                self.teacher = nn.Linear(2 * self._teacher.config['width'], width, bias=False)
                nn.init.zeros_(self.teacher.weight)
            if fingerprint:                                  # latent1: after everything else, the last parameter
                self.fingerprint = nn.Linear(width, int(fingerprint))
                nn.init.zeros_(self.fingerprint.weight)

        @torch.compiler.disable                              # S282: eager; compiled, the pairwise peak columns fuse into kernels ptxas takes many minutes over
        def peak_features(self, tokens, shares=None):
            if self._feature_drop and scheme == 2:           # the 316M: the rows' shares come from forward (the teacher's states use them too)
                return self.feature_input(tokens, shares if self.training else None)
            if not self._feature_drop:
                return self._features_of(tokens, self._feature_groups)
            from casmi import peak_features1
            if not self.training:                            # reading: every feature given, no flag
                return peak_features1.all_given(self._features_of(tokens, self._feature_groups))
            return peak_features1.drop_columns(*self._features_of(tokens, self._feature_groups, defined=True), self._feature_drop)

        @torch.compiler.disable
        def teacher_states(self, tokens, shares=None):
            from casmi import teacher_states as _ts
            if self._teacher.embed.weight.device != tokens.device:
                self._teacher.to(tokens.device)
            got = _ts.states(self._teacher, tokens, self._teacher_mid)
            if self.training and shares is not None:           # feature dropout: the states are one more feature, hidden with the row's share
                got = got * (torch.rand(tokens.shape[0], device=tokens.device) >= shares)[:, None, None]
            elif self.training and self._teacher_drop:
                got = got * (torch.rand(tokens.shape[0], 1, 1, device=tokens.device) >= self._teacher_drop)
            return got

        @torch.compiler.disable
        def row_shares(self, rows, device):
            """Scheme-2 feature dropout (the 316M): each row's hidden share, drawn afresh at every call."""
            choices = torch.tensor(self._feature_drop, dtype=torch.float, device=device)
            return choices[torch.randint(len(choices), (rows,), device=device)]

        @torch.compiler.disable
        def hidden_columns(self, shares):
            """bool [rows, DIM]: round(share x computed columns) of the computed columns, a fresh uniform draw per row."""
            rows, active = shares.shape[0], self.feature_active
            k = torch.round(shares * int(active.sum())).long()
            keys = torch.where(active[None], torch.rand(rows, active.shape[0], device=shares.device), torch.full((rows, active.shape[0]), 2., device=shares.device))
            order = keys.argsort(-1)                             # computed columns first, in random order
            take = torch.arange(active.shape[0], device=shares.device)[None] < k[:, None]
            return torch.zeros_like(take).scatter(1, order, take)

        @torch.compiler.disable
        def feature_input(self, tokens, shares=None):
            """Scheme 2 with feature dropout: [values, not-given flags]; shares None (reading, the cached writer): all given."""
            if shares is None:
                values = self._features_of(tokens, self._feature_groups)
                return torch.cat([values, torch.zeros_like(values)], -1)
            values, defined = self._features_of(tokens, self._feature_groups, defined=True)
            hidden = self.hidden_columns(shares)[:, None, :]
            return torch.cat([values * ~hidden, (defined & hidden).to(values.dtype)], -1)

        def input_mean(self, states, tokens):
            """latent1: ([rows, width] the normalised states ([rows, n, width], forward(states=True)) of the rows `tokens`
            ([rows, >= n]) averaged over each row's input block (positions 1..B-1), [rows] whether the row has one).
            A row without (structure first) gets the mean over all positions and should not be scored."""
            n = states.shape[1]
            ends = input_block_ends(tokens[:, :n]).clamp(max=n)
            at = torch.arange(n, device=states.device)[None]
            inside = ((at >= 1) & (at < ends[:, None])) | (ends[:, None] <= 1)
            return (states * inside[..., None]).sum(1) / inside.sum(1, keepdim=True).clamp(min=1), ends > 1

        def fingerprint_logits(self, states, tokens):
            """latent1: [rows, bits] fingerprint logits from the input block's mean state (input_mean)."""
            return self.fingerprint(self.input_mean(states, tokens)[0].to(self.fingerprint.weight.dtype))

        def forward(self, tokens, states=False):
            """Logits [rows, length, vocabulary]; with `states` also the normalised states they are read from (the
            output layer's input, [rows, length, width]; long10's next-latent loss)."""
            n = tokens.shape[1]
            if notes:
                note, tokens = tokens >> NOTE_SHIFT, tokens & TOKEN_MASK
                x = self.embed(tokens) + self.note_carbons(note & 63) + self.note_plus_two((note >> 6) & 3)
            else:
                x = self.embed(tokens)
            if roles:
                x = x + self.role(self._roles_of(tokens))
            shares = self.row_shares(tokens.shape[0], tokens.device) if feature_dropout and scheme == 2 and self.training else None
            if peak_features:
                x = x + self.feature(self.peak_features(tokens, shares).to(self.feature.weight.dtype))
            if teacher:
                x = x + self.teacher(self.teacher_states(tokens, shares).to(self.teacher.weight.dtype))
            rotation = None
            if self.position is not None:
                x = x + self.position(torch.arange(n, device=tokens.device))
            else:
                rotation = {each: (getattr(self, f'cos{each}')[:n].to(x.dtype), getattr(self, f'sin{each}')[:n].to(x.dtype)) for each in set(widths)}
            bias = None
            see = input_attention_mask(input_block_ends(tokens), n, tokens.device)[:, None] if input_attention == 'full' else None    # S298
            if relations:
                kinds = relation_types(tokens, self.relation_table, fine)                             # [rows, n, n]
                learned = torch.cat([self.relation[:, :1] * 0., self.relation[:, 1:]], 1)             # type 0 (no relation) stays at zero
                bias = learned[:, kinds].transpose(0, 1).float()                                      # [rows, heads, n, n]
                bias = bias.masked_fill(~see if see is not None else torch.ones(n, n, dtype=torch.bool, device=tokens.device).triu(1), float('-inf'))
            for index, block in enumerate(self.blocks):
                x = block(x, rotation, bias if not relation_layers or index < relation_layers else None, see)
            if states:
                x = self.ln(x)
                return x @ self.embed.weight.T, x
            return self.ln(x) @ self.embed.weight.T

    return Model()


EXTEND_FIRST, EXTEND_PERIOD = 128, 384                   # long10: rows copied into a longer learned position table


def extend_positions(table, context, first=EXTEND_FIRST, period=EXTEND_PERIOD):
    """A learned position table [old, width] grown to `context` rows (long10; owner, 2026-11-16: all spectra of a
    molecule in one row, about 1,664 tokens, where the 40M's table has 654). Rows 0..old-1 are kept as they are, so a
    row no longer than the old table gives the same outputs. Row i >= old is a copy of trained row
    first + (i - old) % period: the table's trained rows 128..511 repeated (Longformer's start for a longer learned
    table, Beltagy et al. 2020: copies keep every relative offset inside a copy, which the attention heads use; a
    random or zero start keeps none). The long9 table at 1,750,000 updates: row norms 0.73-0.83 for rows 32-511, then
    0.64 (512-543), 0.51, 0.23, 0.08 and 0.004 (640-653): the last rows, rarely reached and shrunk by weight decay 0.1,
    are not a start. Period 384 is a multiple of three (a peak's three tokens). Returns a new tensor; a table already
    `context` rows or longer is returned unchanged."""
    import torch
    old = table.shape[0]
    if context <= old:
        return table
    if first + period > old:
        raise ValueError(f'the copied rows {first}..{first + period - 1} are not all in a table of {old} rows')
    source = first + (torch.arange(old, context) - old) % period
    return torch.cat([table, table[source]], 0)


def row_logprob(model, rows, *, device, batch=128, half=True, tokens_per_pass=32768):
    """Summed log-probability of tokens[start:] given tokens[:start] for each (tokens, start) row. A pass holds at most
    `batch` rows and `tokens_per_pass` padded tokens (its float log-softmax is rows x width x vocabulary: 128 record rows
    of 2,000 tokens asked for 15 GB)."""
    import torch
    out = np.full(len(rows), np.nan)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    chunks, lo = [], 0
    while lo < len(order):                                       # rows in length order: the last row of a chunk is its widest
        hi = lo + 1
        while hi < len(order) and hi - lo < batch and (hi - lo + 1) * len(rows[order[hi]][0]) <= tokens_per_pass:
            hi += 1
        chunks.append(order[lo:hi]); lo = hi
    sums, where = [], []                                         # each row's sum stays on the card until the end: one copy, no wait a row
    with torch.no_grad():
        for chunk in chunks:
            width = max(len(rows[i][0]) for i in chunk)
            block = np.full((len(chunk), width), PAD, np.int64)
            for r, i in enumerate(chunk):
                block[r, :len(rows[i][0])] = rows[i][0]
            tokens = torch.from_numpy(block).to(device)
            with torch.autocast(device_type='cuda' if 'cuda' in str(device) else 'cpu', dtype=torch.float16 if 'cuda' in str(device) else torch.bfloat16, enabled=half):
                logits = model(tokens[:, :-1])
            logp = torch.log_softmax(logits.float(), -1).gather(-1, tokens[:, 1:, None] & TOKEN_MASK)[..., 0]
            for r, i in enumerate(chunk):
                n, start = len(rows[i][0]), rows[i][1]
                sums.append(logp[r, start - 1:n - 1].sum()); where.append(i)
    if sums:
        out[np.asarray(where)] = torch.stack(sums).cpu().numpy()
    return out


def _shared_scorer(model):
    """True for a model row_logprob_shared runs: the cached writer's layout (_plain), learned positions, no role
    embeddings (scheme 1, with or without long10's computed features)."""
    c = getattr(model, 'config', None) or {}
    return _plain(model) and getattr(model, 'position', None) is not None and getattr(model, 'role', None) is None and not c.get('rope')


def _writer_tokens(tokens, thousandths=True):
    """True when every token is one a structure writer writes (characters, W, M, EOS) or PAD: their computed features
    (long10) depend on the last peak_features1.WINDOW tokens alone (peak_features1.written_window). thousandths=False:
    no M either; such tokens carry no feature at all (every feature position is an M, an energy token or a peak's
    intensity token), so their features are zero."""
    t = np.asarray(tokens)
    return bool(np.all(((t >= BYTE0) & (t < (MILLI0 + MILLI if thousandths else MILLI0))) | (t == EOS) | (t == PAD)))


def row_logprob_shared(model, rows, shared, *, device, batch=1024, half=True, tokens_per_pass=32768, kv_tokens=None):
    """row_logprob's numbers for rows that begin alike, with each shared beginning run once. Rows whose first shared[i]
    tokens are equal form a group: the group's prefix runs once (causal, as in the whole row) and keeps its keys and
    values per layer; each row's remaining tokens then run attending to the prefix's keys and to their own. A scoring
    pass is mostly such rows: every candidate's spectrum-first row (encode3) under one spectrum begins with that
    spectrum's prompt (shared = start), and every spectrum's structure-first row (encode2) of one candidate begins with
    BOS <structure> SEP <neutral mass> (shared = start - (PREFIX2 - 3)). The same sums as row_logprob up to float rounding
    (other kernels add in another order). shared[i] is clipped to [1, start]; a model whose layout this does not run
    (_shared_scorer) is scored by row_logprob. kv_tokens: most rows x (prefix + own) positions a pass attends over.
    (Measured on a 4060 with a T4's attention kernel: packing the rows without padding and merging two attention calls
    by their log-sum-exp ran 15-25% slower than this padded form, so it was not kept.)"""
    import torch
    import torch.nn.functional as F
    if not rows:
        return np.zeros(0)
    if not _shared_scorer(model):
        return row_logprob(model, rows, device=device, half=half, tokens_per_pass=tokens_per_pass)
    kv_tokens = kv_tokens or 4 * tokens_per_pass
    c = model.config
    heads, each, context = c['heads'], c['width'] // c['heads'], c['context']
    both_ways = c.get('input_attention') == 'full'               # S298: a shared prefix must hold the whole input block of each of its rows
    if both_ways:
        import torch as _t
        for i, (tokens, start) in enumerate(rows):
            k = int(min(max(1, shared[i]), start, len(tokens) - 1))
            if int(input_block_ends(_t.as_tensor(np.asarray(tokens, np.int64)[None]))[0]) > k:
                return row_logprob(model, rows, device=device, half=half, tokens_per_pass=tokens_per_pass)
    features = getattr(model, 'feature', None) is not None
    cuda = 'cuda' in str(device)
    cast = lambda: torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=torch.float16 if cuda else torch.bfloat16, enabled=half)
    keys, member, prefixes = {}, [], []
    for i, (tokens, start) in enumerate(rows):
        k = int(min(max(1, shared[i]), start, len(tokens) - 1))
        key = np.asarray(tokens[:k]).astype(np.int64).tobytes()
        if key not in keys:
            keys[key] = len(prefixes); prefixes.append(np.frombuffer(key, np.int64))
        member.append(keys[key])
    of = [[] for _ in prefixes]
    for i, g in enumerate(member):
        of[g].append(i)
    out = np.full(len(rows), np.nan)
    sums, where = [], []

    def features_of(tokens):
        return model.feature(model.peak_features(tokens).to(model.feature.weight.dtype))

    def prefix_pass(group):                                      # [prefix keys, values per layer], log P(next | whole prefix)
        n, width = len(group), max(len(prefixes[g]) for g in group)
        block = np.full((n, width), PAD, np.int64)
        for r, g in enumerate(group):
            block[r, :len(prefixes[g])] = prefixes[g]
        tokens = torch.from_numpy(block).to(device)
        ks, vs = [], []
        with cast():
            x = model.embed(tokens)
            if features:
                x = x + features_of(tokens)
            x = x + model.position(torch.arange(width, device=device))
            see = input_attention_mask(input_block_ends(tokens), width, device)[:, None] if both_ways else None
            for blk in model.blocks:
                q, k, v = (z.reshape(n, width, heads, each).transpose(1, 2) for z in blk.qkv(blk.ln1(x)).chunk(3, -1))
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True) if see is None else F.scaled_dot_product_attention(q, k, v, attn_mask=see)
                x = x + blk.proj(a.transpose(1, 2).reshape(n, width, heads * each))
                x = x + blk.feed(blk.ln2(x))
                ks.append(k.contiguous()); vs.append(v.contiguous())
            last = x[torch.arange(n, device=device), torch.as_tensor([len(prefixes[g]) - 1 for g in group], device=device)]
            logits = model.ln(last) @ model.embed.weight.T
        return ks, vs, torch.log_softmax(logits.float(), -1)

    def suffix_pass(chunk, at, pk, pv, plen, first):             # chunk: rows; at: their group's index in the block
        n = len(chunk)
        length = [len(rows[i][0]) - plen[a] for i, a in zip(chunk, at)]
        width, room = max(length), max(plen[a] for a in at)
        block = np.full((n, width), PAD, np.int64)
        for r, i in enumerate(chunk):
            block[r, :length[r]] = rows[i][0][plen[at[r]]:]
        tokens = torch.from_numpy(block).to(device)
        index = torch.as_tensor(at, device=device)
        offset = torch.as_tensor([plen[a] for a in at], device=device)
        column = torch.arange(width, device=device)
        see = torch.cat([(torch.arange(room, device=device)[None] < offset[:, None])[:, None, :].expand(n, width, room),
                         torch.ones(width, width, dtype=torch.bool, device=device).tril()[None].expand(n, width, width)], -1)[:, None]
        with cast():
            x = model.embed(tokens)
            if features and not _writer_tokens(block, thousandths=False):    # structure characters and counts carry none
                if _writer_tokens(block):                        # the last WINDOW - 1 prefix tokens decide them (written_window)
                    from casmi import peak_features1
                    w = peak_features1.WINDOW - 1
                    lead = np.full((n, w), PAD, np.int64)
                    for r, i in enumerate(chunk):
                        tail = rows[i][0][max(0, plen[at[r]] - w):plen[at[r]]]
                        lead[r, w - len(tail):] = tail
                    x = x + features_of(torch.cat([torch.from_numpy(lead).to(device), tokens], 1))[:, w:]
                else:                                            # peaks: the whole row decides them
                    whole = np.full((n, room + width), PAD, np.int64)
                    for r, i in enumerate(chunk):
                        whole[r, :len(rows[i][0])] = rows[i][0]
                    got = features_of(torch.from_numpy(whole).to(device))
                    x = x + got.gather(1, (offset[:, None] + column[None])[..., None].expand(-1, -1, got.shape[-1]))
            x = x + model.position((offset[:, None] + column[None]).clamp(max=context - 1))
            one = at[0] if all(a == at[0] for a in at) else None  # one prefix: its keys are broadcast, not gathered
            lead = (lambda y: y[one:one + 1, :, :room].expand(n, -1, -1, -1)) if one is not None else (lambda y: y.index_select(0, index)[:, :, :room])
            for l, blk in enumerate(model.blocks):
                q, k, v = (z.reshape(n, width, heads, each).transpose(1, 2) for z in blk.qkv(blk.ln1(x)).chunk(3, -1))
                k = torch.cat([lead(pk[l]), k], 2)
                v = torch.cat([lead(pv[l]), v], 2)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=see)
                x = x + blk.proj(a.transpose(1, 2).reshape(n, width, heads * each))
                x = x + blk.feed(blk.ln2(x))
            logits = model.ln(x[:, :-1]) @ model.embed.weight.T if width > 1 else None
        target = tokens[:, 1:, None] & TOKEN_MASK
        logp = torch.log_softmax(logits.float(), -1).gather(-1, target)[..., 0] if logits is not None else torch.zeros(n, 0, device=device)
        head = first[index].gather(1, tokens[:, :1] & TOKEN_MASK)   # the first token of a row, given its whole prefix
        whole = torch.cat([head, logp], 1)                       # position p: log P(row token plen + p)
        lo = torch.as_tensor([rows[i][1] - plen[a] for i, a in zip(chunk, at)], device=device)
        hi = torch.as_tensor(length, device=device)
        place = torch.arange(whole.shape[1], device=device)
        sums.append(torch.where((place[None] >= lo[:, None]) & (place[None] < hi[:, None]), whole, torch.zeros_like(whole)).sum(1)); where.extend(chunk)

    order = sorted(range(len(prefixes)), key=lambda g: len(prefixes[g]))
    blocks, current, size = [], [], 0
    for g in order:                                              # groups of similar prefix length, a bounded number of row tokens a block
        need = sum(len(rows[i][0]) - len(prefixes[g]) for i in of[g])
        if current and size + need > 8 * tokens_per_pass:
            blocks.append(current); current, size = [], 0
        current.append(g); size += need
    blocks.append(current)
    with torch.no_grad():
        for groups in blocks:
            room = max(len(prefixes[g]) for g in groups)
            pk = [None] * len(model.blocks); pv = [None] * len(model.blocks); first = []
            plen = [len(prefixes[g]) for g in groups]
            lo = 0
            while lo < len(groups):                              # the block's prefixes, as many a pass as tokens_per_pass holds
                hi = lo + 1
                while hi < len(groups) and (hi - lo + 1) * len(prefixes[groups[hi]]) <= tokens_per_pass:
                    hi += 1
                ks, vs, last = prefix_pass(groups[lo:hi])
                pad = lambda y: F.pad(y, (0, 0, 0, room - y.shape[2]))
                for l in range(len(ks)):
                    pk[l] = pad(ks[l]) if pk[l] is None else torch.cat([pk[l], pad(ks[l])], 0)
                    pv[l] = pad(vs[l]) if pv[l] is None else torch.cat([pv[l], pad(vs[l])], 0)
                first.append(last); lo = hi
            first = torch.cat(first, 0)
            place = {g: a for a, g in enumerate(groups)}
            mine = sorted(((i, place[member[i]]) for g in groups for i in of[g]), key=lambda x: (len(rows[x[0]][0]) - plen[x[1]], plen[x[1]]))   # own length first: padding the run is dearer than padding the keys
            lo = 0
            while lo < len(mine):
                hi, width, wide = lo + 1, len(rows[mine[lo][0]][0]) - plen[mine[lo][1]], plen[mine[lo][1]]
                while hi < len(mine) and hi - lo < batch:
                    w = max(width, len(rows[mine[hi][0]][0]) - plen[mine[hi][1]])
                    p = max(wide, plen[mine[hi][1]])
                    if (hi - lo + 1) * w > tokens_per_pass or (hi - lo + 1) * (w + p) > kv_tokens:
                        break
                    width, wide, hi = w, p, hi + 1
                suffix_pass([x[0] for x in mine[lo:hi]], [x[1] for x in mine[lo:hi]], pk, pv, plen, first)
                lo = hi
            del pk, pv, first
    if sums:
        out[np.asarray(where)] = torch.cat(sums).cpu().numpy()
    return out


FP_MORGAN, FP_MACCS = 1024, 167
FP_BITS = FP_MORGAN + FP_MACCS


def fingerprint_bits(smiles):
    """latent1: float32 [FP_BITS] (Morgan radius 2 folded to 1,024 bits, then RDKit's MACCS keys, bit 0 unused) of a
    SMILES, stereo removed; None when it does not parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    out = np.zeros(FP_BITS, np.float32)
    out[list(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=FP_MORGAN).GetOnBits())] = 1.
    out[[FP_MORGAN + b for b in MACCSkeys.GenMACCSKeys(mol).GetOnBits()]] = 1.
    return out


def grow_vocabulary(table, vocab):
    """latent1: an embedding table (or an optimizer moment, moments=True semantics by the caller) grown to `vocab` rows,
    the new rows at the mean of the old ones (the embedding is tied to the output layer; owner spec, 2026-11-24)."""
    import torch
    if table.shape[0] >= vocab:
        return table
    grown = table.new_zeros((vocab, table.shape[1]))
    grown[:table.shape[0]] = table
    grown[table.shape[0]:] = table.float().mean(0).to(table.dtype)
    return grown


def grow_feature_columns(weight, old, new, flagged):
    """latent1: a feature projection's weight (or one of its optimizer moments), [..., old x halves], with its input
    grown from `old` to `new` columns: the new ones follow the old in each half (values, then with feature dropout
    the "not given" flags) and start at zero, so the model's output is unchanged."""
    halves = 2 if flagged else 1
    if weight.shape[-1] == new * halves:
        return weight
    if weight.shape[-1] != old * halves:
        raise ValueError(f'feature weight of {weight.shape[-1]} inputs: expected {old * halves}')
    out = weight.new_zeros(tuple(weight.shape[:-1]) + (new * halves,))
    for h in range(halves):
        out[..., h * new:h * new + old] = weight[..., h * old:(h + 1) * old]
    return out


def row_structure(tokens):
    """latent1: the SMILES a spectrum-first row writes (after its last SEP: the measured mass's two tokens, then
    '<formula head>|<SMILES>' and EOS), or None for any other row."""
    toks = [int(t) & TOKEN_MASK for t in tokens]
    if len(toks) < 4 or toks[0] != BOS or toks[1] != SEP:
        return None
    last = len(toks) - 1 - toks[::-1].index(SEP)
    body = toks[last + 3:]
    if EOS in body:
        body = body[:body.index(EOS)]
    text = text_of(body)
    if not text:
        return None
    return text.split('|', 1)[1] if '|' in text else text
