"""Host-recommended peak curation as an option of both peak encoders (S269; owner, 2026-11-14: "we got those from host
recommendations if we didnt use thbose fully yet").

`select` works on the merged peaks of one acquisition (points equal at the encoder's unit already summed) and returns
the indices to keep, in ascending m/z. Steps, each switched on by the `Curation` it is given, in this order:

    above   drop peaks above the acquisition's own precursor m/z plus `above` Da (for [2M+H]+ the dimer's precursor)
    floor   drop peaks under `floor` of the base peak of what is left (the encoder's own floor when not set)
    deiso   drop a peak 1.003355 Da (+/- 0.003) above a stronger peak when its ratio to that peak is at most what a
            13C companion of an all-carbon fragment of that m/z could reach (x1.3); a peak 1.00783 above (hydrogen
            transfer) is outside the window and stays
    window  keep the `per_window` tallest in every `window`-Da bin of m/z (bins start at 0); with `fill`, those are
            guaranteed and the rest of the budget is filled by the tallest of the others (a floor per window, not a cap)
    cap     keep the encoder's `max_peaks` tallest

With no Curation (None) the encoders run exactly as before. `min_peaks` is read only by row builders (`enough`): a
training spectrum with fewer kept peaks is left out; a query is never dropped.
"""
from dataclasses import dataclass
import re

import numpy as np

C13 = 1.003355
C13_PER_CARBON = .010816
ISOTOPE_WINDOW = .003
ISOTOPE_SLACK = 1.3


@dataclass(frozen=True)
class Curation:
    above: float | None = None
    floor: float | None = None
    deiso: bool = False
    window: float | None = None
    per_window: int = 6
    fill: bool = False
    min_peaks: int = 0

    @classmethod
    def parse(cls, text):
        """'above2,floor0.001,deiso,win50x6,fill,min5' (any subset, any order); '' or 'off' gives None."""
        if not text or text == 'off':
            return None
        fields = {}
        for part in text.split(','):
            if part == 'deiso':
                fields['deiso'] = True
            elif part == 'fill':
                fields['fill'] = True
            elif m := re.fullmatch(r'above([\d.]+)', part):
                fields['above'] = float(m[1])
            elif m := re.fullmatch(r'floor([\d.]+)', part):
                fields['floor'] = float(m[1])
            elif m := re.fullmatch(r'win([\d.]+)x(\d+)', part):
                fields['window'], fields['per_window'] = float(m[1]), int(m[2])
            elif m := re.fullmatch(r'min(\d+)', part):
                fields['min_peaks'] = int(m[1])
            else:
                raise ValueError(f'unknown curation step {part!r}')
        return cls(**fields)

    def text(self):
        parts = []
        if self.above is not None:
            parts.append(f'above{self.above:g}')
        if self.floor is not None:
            parts.append(f'floor{self.floor:g}')
        if self.deiso:
            parts.append('deiso')
        if self.window is not None:
            parts.append(f'win{self.window:g}x{self.per_window}')
        if self.fill:
            parts.append('fill')
        if self.min_peaks:
            parts.append(f'min{self.min_peaks}')
        return ','.join(parts) or 'off'


def isotope_companions(mz, height):
    """Boolean per peak (mz ascending): a 13C companion of a stronger peak 1.003355 Da below it."""
    mz, height = np.asarray(mz, np.float64), np.asarray(height, np.float64)
    companion = np.zeros(len(mz), bool)
    low = np.searchsorted(mz, mz - C13 - ISOTOPE_WINDOW, side='left')
    high = np.searchsorted(mz, mz - C13 + ISOTOPE_WINDOW, side='right')
    for j in np.flatnonzero(high > low):
        for i in range(low[j], high[j]):
            carbons = max(1., np.floor((mz[i] - 1.) / 12.))
            if height[i] > height[j] and height[j] <= ISOTOPE_SLACK * C13_PER_CARBON * carbons * height[i]:
                companion[j] = True
                break
    return companion


def select(mz, height, *, curation, floor, max_peaks, precursor=None):
    """Indices (ascending m/z) of the merged peaks `mz` (ascending) with summed heights `height` that the curation keeps."""
    mz, height = np.asarray(mz, np.float64), np.asarray(height, np.float64)
    keep = np.ones(len(mz), bool)
    if curation.above is not None and precursor is not None and np.isfinite(precursor) and precursor > 0:
        keep &= mz <= float(precursor) + curation.above
    if not keep.any():
        return np.zeros(0, np.int64)
    top = height[keep].max()
    keep &= height >= (curation.floor if curation.floor is not None else floor) * top
    if curation.deiso:
        index = np.flatnonzero(keep)
        keep[index[isotope_companions(mz[index], height[index])]] = False
    index = np.flatnonzero(keep)
    if curation.window is not None and len(index):
        bins = np.floor(mz[index] / curation.window).astype(np.int64)
        order = np.lexsort((-height[index], bins))
        rank = np.empty(len(order), np.int64)
        start = np.concatenate([[True], bins[order][1:] != bins[order][:-1]])
        group = np.cumsum(start) - 1
        first = np.flatnonzero(start)
        rank[order] = np.arange(len(order)) - first[group]
        chosen = index[rank < curation.per_window]
        if curation.fill and len(chosen) < max_peaks:
            rest = np.setdiff1d(index, chosen)
            rest = rest[np.argsort(-height[rest], kind='stable')[:max_peaks - len(chosen)]]
            chosen = np.sort(np.concatenate([chosen, rest]))
        index = chosen
    if len(index) > max_peaks:
        index = np.sort(index[np.argsort(-height[index], kind='stable')[:max_peaks]])
    return index


def enough(peak_count, curation):
    """A training spectrum with `peak_count` kept peaks stays under this curation."""
    return curation is None or peak_count >= curation.min_peaks
