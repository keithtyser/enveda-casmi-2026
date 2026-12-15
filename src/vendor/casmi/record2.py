"""Full-record spectrum boxes for the scheme-2 token model (owner, 2026-11-14 01:07 EST: "why dont we literally give it
the JSON we get", "...that's what ive been asking for..."; S273).

A box carries every field of an input row except its ids, in a fixed declared order:

    REC ACQ M(precursor) <adduct> <instrument> <polarity> <charge>
        CNT W[m] <energy>{m}                      collision_energy_ev, every value (scheme 1's 5 eV steps)
        <characters of collision_energy_orig> SEP verbatim, at most ORIG characters ('20,40,60', '-60', '35 NCE')
        <characters of the units> SEP             verbatim, at most ORIG characters ('eV', 'NCE', 'unknown')
        CNT W[b]                                  b = floor(log2(base_peak_intensity)); UNK when missing
        CNT W[k] CNT W[n]                         shown k of the acquisition's n peaks
        PK (W F <level>){k}                       ascending m/z; m/z to the ten-thousandth; level = min(31,
                                                  floor(-2 log2(intensity / base peak))), half-octave steps to 2^-15.5

No intensity floor and no per-acquisition cap: when a molecule's boxes do not fit the prefix budget, the weakest peaks
(relative to their own base peak) go first across the whole molecule, after every acquisition has kept its
min(n, KEEP) strongest; an acquisition is never dropped. `shown k of n` says what was cut. The same function decides
at training and at reading, with a fixed budget (context minus RESERVE for MASS, formula, structure and EOS), so a
molecule shows the same peaks in both.

Points equal to the ten-thousandth are summed (as scheme 2); peaks at m/z >= 4096 or with non-positive intensity are
not written and not counted. New tokens sit after casmi.tokens2's vocabulary (REC0 = 14,570 .. VOCAB = 14,604);
layout tokens for scheme 2 start at VOCAB.
"""
import math

import numpy as np

from casmi import tokens2 as t2

REC0 = t2.VOCAB
REC, CNT = REC0, REC0 + 1
LEVEL0, LEVELS = REC0 + 2, 32
VOCAB = LEVEL0 + LEVELS
KEEP, ORIG, RESERVE = 8, 24, 256


def level(relative):
    """Half-octave intensity level of a peak relative to its base peak (0 for the base peak, 31 at and below 2^-15.5)."""
    if not relative > 0:
        return LEVELS - 1
    return int(min(LEVELS - 1, math.floor(-2. * math.log2(min(1., relative)) + 1e-9)))


def _text(value):
    text = '' if value is None else str(value)
    text = ''.join(c if 32 <= ord(c) < 127 else '?' for c in text)[:ORIG]
    return [t2.char(c) for c in text] + [t2.SEP]


def _energies(values):
    if values is None:
        values = []
    elif np.isscalar(values):
        values = [values]
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return [CNT, t2.WHOLE0 + len(values)] + [t2.energy_token(abs(v)) for v in values]


def _bpi(value):
    if value is None or not np.isfinite(float(value)) or float(value) <= 0:
        return [CNT, t2.UNK]
    return [CNT, t2.WHOLE0 + int(min(t2.WHOLE - 1, max(0, math.floor(math.log2(float(value))))))]


def peaks(mz, intensity):
    """(keys, relative intensities) of an acquisition: points equal to the ten-thousandth summed, inside 0 < m/z < 4096,
    positive intensity, ascending m/z; relative to the strongest."""
    mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    ok = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz > 0) & (mz < t2.WHOLE)
    key = np.round(mz[ok] * 10000.).astype(np.int64)
    key = np.minimum(key, t2.WHOLE * 10000 - 1)
    if not len(key):
        return key, np.zeros(0)
    keys, inverse = np.unique(key, return_inverse=True)
    summed = np.bincount(inverse, weights=intensity[ok])
    return keys, summed / summed.max()


class Acquisition:
    """One input row: everything but its ids."""

    def __init__(self, precursor, adduct, instrument, mode, adduct_name, energies, orig, units, base_peak, mz, intensity):
        adduct = t2.ADDUCT_UNKNOWN if adduct is None or not 0 <= int(adduct) < t2.ADDUCTS - 1 else t2.ADDUCT0 + int(adduct)
        instrument = t2.INSTRUMENT_UNKNOWN if instrument is None or not 0 <= int(instrument) < t2.INSTRUMENTS else t2.INSTRUMENT0 + int(instrument)
        pair = t2.mass_pair(None if precursor is None else float(precursor)) or [t2.UNK, t2.UNK]
        self.head = [REC, t2.ACQ] + list(pair) + [adduct, instrument, t2.polarity_token(mode), t2.charge_token(adduct_name)]
        self.head += _energies(energies) + _text(orig) + _text(units) + _bpi(base_peak)
        self.keys, self.relative = peaks(mz, intensity)

    @property
    def n(self):
        return len(self.keys)

    def length(self, k):
        return len(self.head) + 4 + 1 + 3 * k

    def tokens(self, chosen):
        """The box with the peaks of `chosen` (indices into this acquisition's peaks), ascending m/z."""
        chosen = np.sort(np.asarray(chosen, np.int64))
        out = list(self.head) + [CNT, t2.WHOLE0 + min(len(chosen), t2.WHOLE - 1), CNT, t2.WHOLE0 + min(self.n, t2.WHOLE - 1), t2.PK]
        for i in chosen:
            q = int(self.keys[i])
            out += [t2.WHOLE0 + q // 10000, t2.FRAC0 + q % 10000, LEVEL0 + level(float(self.relative[i]))]
        return out


def select(acquisitions, budget):
    """[chosen peak indices] per acquisition under `budget` tokens for all boxes together, or None when even the boxes
    with min(n, KEEP) peaks each do not fit. Each keeps its min(n, KEEP) strongest, then the strongest remaining peaks
    of the whole molecule (relative to their own base peak; ties: earlier acquisition, lower m/z) fill the rest."""
    order = [np.lexsort((np.arange(a.n), -a.relative)) for a in acquisitions]
    first = [min(a.n, KEEP) for a in acquisitions]
    used = sum(a.length(k) for a, k in zip(acquisitions, first))
    if used > budget:
        return None
    left = (budget - used) // 3
    rest = [(-float(a.relative[i]), j, int(i)) for j, (a, o, k) in enumerate(zip(acquisitions, order, first)) for i in o[k:]]
    rest.sort()
    extra = [[] for _ in acquisitions]
    for _, j, i in rest[:max(0, left)]:
        extra[j].append(i)
    return [list(o[:k]) + e for o, k, e in zip(order, first, extra)]


def prefix(acquisitions, measured, *, context=t2.CONTEXT, reserve=RESERVE):
    """BOS P2S <boxes> MASS M(measured) FORM: what a query supplies, or None when the boxes cannot fit."""
    tail = [t2.MASS] + list(t2.mass_pair(measured) or (t2.UNK, t2.UNK)) + [t2.FORM]
    chosen = select(acquisitions, context - reserve - 2 - len(tail))
    if chosen is None:
        return None
    out = [t2.BOS, t2.P2S]
    for a, c in zip(acquisitions, chosen):
        out += a.tokens(c)
    return out + tail


def row(text, acquisitions, measured, *, context=t2.CONTEXT, reserve=RESERVE):
    """(tokens, start) of a writing row, start at the first formula token; None when the answer is longer than the
    reserve allows or the boxes cannot fit."""
    answer = t2.structure_tokens(text)
    if answer is None:
        return None
    formula, structure = answer
    body = formula + [t2.SEP, t2.SMILES] + structure + [t2.EOS]
    if len(body) > reserve:
        return None
    head = prefix(acquisitions, measured, context=context, reserve=reserve)
    if head is None:
        return None
    return head + body, len(head)


def nearest_old(token):
    """The tokens2 token a record token starts from when a scheme-2 checkpoint's vocabulary grows."""
    if token == REC:
        return t2.ACQ
    if token == CNT:
        return t2.SEP
    return t2.INTENSITY0 + min(t2.INTENSITY - 1, (token - LEVEL0) // 2)


def grow(table, vocab=VOCAB, *, seed=0, noise=.1, moments=False):
    """An embedding table (or an optimizer moment of it) grown to `vocab` rows. Weights: each new row is its nearest
    old token's row plus independent Gaussian noise of `noise` times that row's spread (the embedding is tied to the
    output logits, so zero rows are not neutral); moments: zero rows."""
    import torch
    if table.shape[0] >= vocab:
        return table
    grown = torch.zeros((vocab, table.shape[1]), dtype=table.dtype, device=table.device)
    grown[:table.shape[0]] = table
    if not moments:
        g = torch.Generator().manual_seed(seed)
        for token in range(table.shape[0], vocab):
            base = table[nearest_old(token)].float()
            grown[token] = (base + noise * float(base.std()) * torch.randn(base.shape, generator=g)).to(table.dtype)
    return grown


def shown(tokens):
    """[(k, n)] of every box in a row: the declared shown and total peak counts."""
    tokens = list(tokens)
    out = []
    for at, t in enumerate(tokens):
        if t == t2.PK and at >= 4 and tokens[at - 4] == CNT and tokens[at - 2] == CNT:
            out.append((tokens[at - 3] - t2.WHOLE0, tokens[at - 1] - t2.WHOLE0))
    return out
