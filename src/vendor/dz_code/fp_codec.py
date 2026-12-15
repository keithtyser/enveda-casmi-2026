import numpy as np
from casmi import fpnet,chem
FIELDS=['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev']

def encode(values):
    mz, it, precursor, adduct, mode, ce = values
    precursor = float(precursor)
    if not np.isfinite(precursor) or precursor <= 0:
        raise ValueError('Invalid observed precursor')
    mz, it = fpnet.prep_peaks(mz, it, precursor)
    energy = np.asarray([] if ce is None else ce, np.float64)
    finite = energy[np.isfinite(energy)]
    polarity = 1. if str(mode).lower() in ['positive', 'pos', '+', '1'] else -1. if str(mode).lower() in ['negative', 'neg', '-', '-1'] else 1. if str(adduct).endswith('+') else -1. if str(adduct).endswith('-') else 0.
    meta = np.array([precursor, float(finite.mean()) if len(finite) else 0., float(bool(len(finite))), min(max(1, len(energy)), 8) / 4., polarity], '<f4')
    ad = chem.adduct_index(adduct)
    assert np.isfinite(mz).all() and np.isfinite(it).all() and np.isfinite(meta).all()
    return mz, it, meta, ad
