"""Score molecular-formula hypotheses by how familiar their fragment and lost-piece formulas are.

Under a formula hypothesis every strong peak is read as a sub-formula of the (de)protonated molecule
and as the piece it lacks (casmi.loss_formulas). A dictionary counts, over fitting molecules, in how
many each such formula occurs under the label formula and under wrong formulas of the same mass. A
candidate's score is the sum of log count ratios of its own annotations: C5H6N5+ (protonated
adenine) is common under right formulas, C4H5NO2SFCl+ is what a wrong formula makes of a peak.
No model and no instrument label are involved. A score is evidence about the formula only.
"""
from collections import Counter

import numpy as np

from .loss_formulas import ELEMENTS, annotate_fragments, window


def spectrum_keys(counts, spectra, *, floor=.02, top=30):
    """Annotations of one molecule's acquisitions under formula `counts` [119].

    spectra: iterable of (mz, intensity, positive) for acquisitions with a supported adduct. Per acquisition the `top` most
    intense peaks at or above `floor` of its base peak are read. Returns ({key: strongest relative intensity}, matched
    intensity, total intensity); a key is (charge, 'F' fragment or 'L' lost piece, element counts over ELEMENTS).
    """
    found, matched_sum, total = {}, 0., 0.
    base = np.asarray(counts, np.int64)[list(ELEMENTS)]
    for mz, intensity, positive in spectra:
        mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
        if not len(mz) or intensity.max() <= 0:
            continue
        relative = intensity / intensity.max()
        keep = np.argsort(-relative, kind='stable')[:top]
        keep = keep[relative[keep] >= floor]
        charge = 1 if positive else -1
        matched, fragment, _, _ = annotate_fragments(counts, mz[keep], charge=charge, tolerance=window(mz[keep]))
        ion = base.copy()
        ion[1] += charge
        total += float(relative[keep].sum())
        matched_sum += float(relative[keep][matched].sum())
        for row, weight in zip(fragment[matched], relative[keep][matched]):
            for key in ((charge, 'F', tuple(int(v) for v in row)), (charge, 'L', tuple(int(v) for v in ion - row))):
                found[key] = max(found.get(key, 0.), float(weight))
    return found, matched_sum, total


class FormulaDictionary:
    """Per-molecule occurrence counts of annotation keys under right and under wrong formulas."""
    def __init__(self):
        self.right, self.wrong, self.n_right, self.n_wrong = Counter(), Counter(), 0, 0

    def add(self, found, *, right):
        """Count one molecule's keys (each once) under its label formula (`right`) or under a wrong formula."""
        (self.right if right else self.wrong).update(found.keys())
        if right:
            self.n_right += 1
        else:
            self.n_wrong += 1

    def merge(self, other):
        self.right.update(other.right); self.wrong.update(other.wrong)
        self.n_right += other.n_right; self.n_wrong += other.n_wrong
        return self

    def ratio(self, key):
        """log of (share of right-formula molecules with this key / share of wrong-formula annotations with it), add-one smoothed."""
        return float(np.log((self.right.get(key, 0) + 1.) / (self.n_right + 2.)) - np.log((self.wrong.get(key, 0) + 1.) / (self.n_wrong + 2.)))

    def score(self, found):
        """(fragment score, lost-piece score) of one hypothesis: sum of sqrt(relative intensity) x log ratio over its keys."""
        parts = {'F': 0., 'L': 0.}
        for key, weight in found.items():
            parts[key[1]] += np.sqrt(weight) * self.ratio(key)
        return parts['F'], parts['L']

    def save(self, path):
        keys = sorted(set(self.right) | set(self.wrong))
        table = np.asarray([[k[0], k[1] == 'L', *k[2]] for k in keys], np.int16).reshape(len(keys), 2 + len(ELEMENTS))
        np.savez_compressed(path, keys=table, right=np.asarray([self.right.get(k, 0) for k in keys], np.int64),
                            wrong=np.asarray([self.wrong.get(k, 0) for k in keys], np.int64), totals=np.asarray([self.n_right, self.n_wrong]))

    @classmethod
    def load(cls, path):
        stored, out = np.load(path), cls()
        out.n_right, out.n_wrong = (int(v) for v in stored['totals'])
        for row, right, wrong in zip(stored['keys'].tolist(), stored['right'].tolist(), stored['wrong'].tolist()):
            key = (row[0], 'L' if row[1] else 'F', tuple(row[2:]))
            if right:
                out.right[key] = right
            if wrong:
                out.wrong[key] = wrong
        return out


def corpus_spectra(corpus, molecule, supported, *, limit=12):
    """(mz, intensity, positive) of a packed-corpus molecule's first `limit` acquisitions with a supported adduct."""
    for s in corpus.spectra_of(molecule)[:limit]:
        if int(corpus.spec['adduct'][s]) in supported:
            a, b = corpus.peak_offsets[s], corpus.peak_offsets[s + 1]
            yield np.asarray(corpus.mz[a:b], np.float64), np.asarray(corpus.intensity[a:b], np.float64), corpus.spec['mode'][s] == 1


def batch_spectra(batch, supported, *, limit=12):
    """(mz, intensity, positive) of the first `limit` supported acquisitions of a one-molecule batch (device tensors or arrays)."""
    host = lambda value: value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
    owner, mz, intensity = host(batch['peak_spec']), host(batch['peak_mz']).astype(np.float64), host(batch['peak_intensity']).astype(np.float64)
    adduct, mode = host(batch['spec_adduct']), host(batch['spec_mode'])
    for s in range(min(len(adduct), limit)):
        if int(adduct[s]) in supported:
            chosen = owner == s
            yield mz[chosen], intensity[chosen], mode[s] == 1


def elect_with_dictionary(head_order, rows, dictionary, spectra):
    """Indices into the candidate formula rows to draw under, given the feature head's order (best first).

    Where the dictionary's best formula is the head's best, only that one (every draw goes to it);
    otherwise the head's first, the dictionary's first and the head's second.
    """
    spectra = list(spectra)
    scores = [sum(dictionary.score(spectrum_keys(np.asarray(row, np.int64), spectra)[0])) for row in rows]
    pick = int(np.argmax(scores))
    if pick == int(head_order[0]):
        return [pick]
    return list(dict.fromkeys([int(head_order[0]), pick, *[int(i) for i in head_order[1:2]]]))
