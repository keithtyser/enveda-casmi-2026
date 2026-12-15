"""Contest-format query rows (test.parquet schema) as an in-memory all-peak corpus.

No label column is read. No mass shift is applied: hidden test m/z is already aligned.
Every supplied peak is kept; rows are grouped by `molecule_id` in first-appearance order.
"""
import numpy as np
import pyarrow.parquet as pq

from .chemistry import neutral_mass
from .spectrum_prefix import SpectrumCorpus

MODES = {'positive': 1, 'negative': 2}


def instrument_class(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    s = text.lower().replace('-', '').replace(' ', '')
    if 'tims' in s:
        return 1
    if 'orbitrap' in s or 'qft' in s or 'itft' in s or 'exactive' in s or 'fticr' in s:
        return 2
    if 'tof' in s:
        return 3
    if 'qqq' in s or 'esiqq' in s or 'triple' in s:
        return 4
    if 'iontrap' in s or s.endswith('it') or 'esiit' in s:
        return 5
    return 6


PLAIN_ADDUCTS = ('[M+H]+', '[M-H]-')


def trust_plain_adducts(neutral, plain, owner, *, ppm=10.):
    """Neutral masses in which a molecule's [M+H]+ and [M-H]- acquisitions overrule its other adducts.

    neutral [acquisitions] (NaN = unknown), plain [acquisitions] bool, owner [acquisitions] molecule index. Where a
    molecule has a plain acquisition with a known mass, every acquisition of it whose known mass differs from the median
    of the plain ones by more than `ppm` gets that median. Some library records of water-loss and ammonium adducts carry
    a precursor m/z one unit low; a molecule without a plain acquisition, or whose acquisitions agree, is left as it is,
    and so is an unknown mass. Returns (masses, number of acquisitions changed).
    """
    neutral, plain, owner = np.asarray(neutral, np.float64).copy(), np.asarray(plain, bool), np.asarray(owner)
    changed = 0
    for molecule in np.unique(owner[plain & np.isfinite(neutral)]):
        rows = np.flatnonzero(owner == molecule)
        reference = float(np.median(neutral[rows][plain[rows] & np.isfinite(neutral[rows])]))
        off = rows[np.isfinite(neutral[rows]) & (np.abs(neutral[rows] - reference) > reference * ppm * 1e-6)]
        neutral[off] = reference
        changed += len(off)
    return neutral, changed


def load_queries(path, vocabulary, *, strict=True, plain_adducts_overrule=False):
    """Contest-format query rows as an in-memory corpus plus the molecule ids in file order.

    With strict=False an acquisition with empty or misaligned peak arrays is left out instead of stopping the run;
    its molecule keeps its place in the id list and may end up with no acquisition at all (the caller must cope).
    `plain_adducts_overrule` applies `trust_plain_adducts` to the neutral masses (the precursor m/z stays as supplied).
    """
    table = pq.read_table(path, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode',
                                         'instrument_type', 'precursor_mz', 'collision_energy_ev']).to_pandas()
    molecule_ids = list(dict.fromkeys(table.molecule_id))
    if not strict:
        usable = [v is not None and w is not None and len(v) > 0 and len(v) == len(w) for v, w in zip(table.ms2_mzs, table.ms2_normalized_intensities)]
        table = table[usable].reset_index(drop=True)
    owner = table.molecule_id.map({m: i for i, m in enumerate(molecule_ids)}).to_numpy(np.int64)
    adducts = {a: i for i, a in enumerate(vocabulary['adducts'])}
    sizes = np.asarray([len(v) for v in table.ms2_mzs], np.int64)
    if not np.array_equal(sizes, [len(v) for v in table.ms2_normalized_intensities]) or not sizes.all():
        raise ValueError('Every query spectrum needs aligned nonempty peak arrays')
    neutral = np.full(len(table), np.nan)
    for i, (mz, adduct) in enumerate(zip(table.precursor_mz, table.adduct)):
        try:
            neutral[i] = neutral_mass(float(mz), adduct)
        except (ValueError, TypeError):
            pass
    if plain_adducts_overrule:
        neutral, _ = trust_plain_adducts(neutral, table.adduct.isin(PLAIN_ADDUCTS).to_numpy(), owner)
    energy = np.asarray([np.mean(v) if v is not None and len(v) else np.nan for v in table.collision_energy_ev], np.float32)
    molecules = len(molecule_ids)
    offsets = np.zeros(molecules + 1, np.int64)
    offsets[1:] = np.cumsum(np.bincount(owner, minlength=molecules))
    corpus = SpectrumCorpus.from_arrays(
        tokens=np.zeros((molecules, 2), np.uint16), lengths=np.full(molecules, 2, np.int32),
        counts=np.zeros((molecules, 119), np.int32), fp=np.zeros((molecules, 128), np.uint8),
        mol_offsets=offsets, mol_index=np.argsort(owner, kind='stable'),
        peak_offsets=np.concatenate([[0], np.cumsum(sizes)]),
        mz=np.concatenate([np.asarray(v, np.float64) for v in table.ms2_mzs]),
        intensity=np.concatenate([np.asarray(v, np.float32) for v in table.ms2_normalized_intensities]),
        spec=dict(precursor_mz=table.precursor_mz.to_numpy(np.float64), neutral_mass=neutral,
                  adduct=table.adduct.map(lambda a: adducts.get(a, 0)).to_numpy(np.int16),
                  mode=table.ionization_mode.map(MODES).fillna(0).to_numpy(np.int8),
                  instrument=table.instrument_type.map(instrument_class).to_numpy(np.int8), ce=energy,
                  library=np.full(len(table), -1, np.int8)))
    return corpus, molecule_ids


def spectrum_signature(precursors, sizes, firsts):
    """Label-free fingerprint of a molecule's acquisitions: precursor m/z, peak count and first peak of each."""
    return tuple(sorted((round(float(p), 4), int(n), round(float(f), 4)) for p, n, f in zip(precursors, sizes, firsts)))


def panel_signature(corpus, molecule):
    """The label-free signature of one packed-panel molecule (see `spectrum_signature`)."""
    spectra = corpus.spectra_of(molecule)
    return spectrum_signature(corpus.spec['precursor_mz'][spectra], corpus.spec_peaks[spectra],
                              [corpus.mz[corpus.peak_offsets[s]] for s in spectra])


def match_panel_to_queries(corpus, queries_path):
    """Map packed-panel molecule index -> query `molecule_id` by spectrum content, never by label."""
    table = pq.read_table(queries_path, columns=['molecule_id', 'precursor_mz', 'ms2_mzs']).to_pandas()
    by_signature = {spectrum_signature(rows.precursor_mz, [len(v) for v in rows.ms2_mzs], [v[0] for v in rows.ms2_mzs]): molecule_id
                    for molecule_id, rows in table.groupby('molecule_id', sort=False)}
    matched = {}
    for molecule in range(len(corpus)):
        signature = panel_signature(corpus, molecule)
        if signature in by_signature:
            matched[molecule] = by_signature[signature]
    return matched
