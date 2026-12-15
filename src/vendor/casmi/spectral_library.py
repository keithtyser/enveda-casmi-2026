"""Class-1 spectral library tier (bundle C, Dec 3 2026): match test spectra against labelled library spectra, take the
best library structure and decide by a learned two-tier gate whether it goes to rank 1, rank 2 or stays where the
ranking put it.

Matching is the measured matcher (expanded-base-20261203/library_match.py, itself tools/dbaug_library.py of Nov 20 plus
entropy similarity and acquisition counts): peaks within 1.5 Da of the precursor removed, the 100 strongest kept,
square-root intensities to unit norm; greedy pairing within 0.01 Da, best products first; cosine = sum of paired
products; entropy similarity (Li et al. 2021, with low-entropy reweighting) over the same pairs. A structure's
similarity is its best over every (query acquisition, library spectrum) pair; acquisitions hit counts the query
acquisitions with cosine >= 0.7 to it.

The gate (gate.json, fitted out of fold by library-kernel-20261203/lk.py): a logistic P(best hit is the answer) over
FEATURES, then tier 1 when P >= t1 and the match is unambiguous (>= min_matched peaks, entropy margin >= min_gap over
the second structure, acquisitions hit share >= acq_share_min, and entropy >= hi_sim or the hit already within the
ranking's first e6_top), tier 2 when P >= t2. Tier 2 never displaces the ranking's first structure."""
import math

import numpy as np

ENVEDA_SHIFT = 0.000548
FEATURES = ('ent1', 'cos1', 'log_matched', 'acq_share', 'log_nhits', 'ent_gap', 'cos_gap', 'log_e6_rank')


def clean(mz, intensity, precursor, top=100):
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    keep = (np.abs(mz - precursor) > 1.5) & (intensity > 0)
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > top:
        k = np.argsort(-intensity)[:top]
        mz, intensity = mz[k], intensity[k]
    o = np.argsort(mz)
    w = np.sqrt(intensity[o])
    n = np.linalg.norm(w)
    return mz[o], (w / n if n else w)


def _xlogx(x):
    x = np.asarray(x, float)
    return np.where(x > 0, x * np.log(np.where(x > 0, x, 1.)), 0.)


def _entropy_weights(w):
    p = np.asarray(w, float) ** 2
    s = p.sum()
    if s <= 0:
        return p
    p = p / s
    S = float(-np.sum(_xlogx(p)))
    if S < 3:
        p = p ** (0.25 + 0.25 * S)
        p = p / p.sum()
    return p


def similarity(a, b, tol=0.01):
    """(cosine, matched peaks, entropy similarity) of two cleaned spectra."""
    (ma, wa), (mb, wb) = a, b
    if not len(ma) or not len(mb):
        return 0., 0, 0.
    lo = np.searchsorted(mb, ma - tol, 'left')
    hi = np.searchsorted(mb, ma + tol, 'right')
    ii, jj = [], []
    for i in np.nonzero(hi > lo)[0]:
        for j in range(lo[i], hi[i]):
            ii.append(i); jj.append(j)
    if not ii:
        return 0., 0, 0.
    ii, jj = np.array(ii), np.array(jj)
    prod = wa[ii] * wb[jj]
    order = np.argsort(-prod)
    used_a, used_b, score, ra, rb = set(), set(), 0., [], []
    for k in order:
        if ii[k] in used_a or jj[k] in used_b:
            continue
        used_a.add(ii[k]); used_b.add(jj[k]); score += prod[k]; ra.append(int(ii[k])); rb.append(int(jj[k]))
    pa, pb = _entropy_weights(wa), _entropy_weights(wb)
    x, y = pa[ra], pb[rb]
    ent = float(np.sum(_xlogx(x + y) - _xlogx(x) - _xlogx(y)) / np.log(4))
    return float(min(score, 1.)), len(ra), min(max(ent, 0.), 1.)


def hit_lists(pairs, acquisitions, keep=30):
    """pairs: (molecule, query acquisition, key, smiles, cosine, matched, entropy) for every compared pair.
    -> {molecule: {key, smiles, cosine, matched, entropy, acq_hits, acquisitions}}, structures by best cosine."""
    best, ent, acq = {}, {}, {}
    for m, k, key, smi, c, n, e in pairs:
        b = best.setdefault(m, {})
        if key not in b or c > b[key][0]:
            b[key] = (c, n, smi)
        d = ent.setdefault(m, {})
        d[key] = max(d.get(key, -1.), e)
        if c >= 0.7:
            acq.setdefault(m, {}).setdefault(key, set()).add(k)
    out = {}
    for m, b in best.items():
        ranked = sorted(b.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:keep]
        out[m] = dict(key=[k for k, _ in ranked], smiles=[v[2] for _, v in ranked], cosine=[round(v[0], 4) for _, v in ranked],
                      matched=[v[1] for _, v in ranked], entropy=[round(ent[m].get(k, 0.), 4) for k, _ in ranked],
                      acq_hits=[len(acq.get(m, {}).get(k, ())) for k, _ in ranked], acquisitions=int(acquisitions.get(m, 1)))
    return out


def best_hit(lists):
    """The structure with the best entropy similarity (ties: cosine) and its library-side gate features, or None."""
    if not lists or not lists.get('key'):
        return None
    rows = sorted((j for j in range(len(lists['key'])) if lists['smiles'][j]), key=lambda j: (-lists['entropy'][j], -lists['cosine'][j]))
    if not rows:
        return None
    j = rows[0]
    second = sorted((lists['cosine'][x] for x in rows if x != j), reverse=True)
    return dict(key=lists['key'][j], smiles=lists['smiles'][j], ent1=lists['entropy'][j], cos1=lists['cosine'][j], matched=lists['matched'][j],
                acq_share=lists['acq_hits'][j] / max(1, lists['acquisitions']), nhits=sum(c >= 0.7 for c in lists['cosine']),
                ent_gap=lists['entropy'][j] - (lists['entropy'][rows[1]] if len(rows) > 1 else 0.), cos_gap=lists['cosine'][j] - (second[0] if second else 0.))


def features(hit, rank):
    """FEATURES of a hit whose structure stands at `rank` (1-based; 26 when not among the first 25) of the ranking."""
    return [hit['ent1'], hit['cos1'], math.log1p(hit['matched']), hit['acq_share'], math.log1p(hit['nhits']), hit['ent_gap'], hit['cos_gap'],
            math.log(rank)]


def probability(gate, hit, rank):
    x = (np.asarray(features(hit, rank), float) - np.asarray(gate['mean'], float)) / np.asarray(gate['scale'], float)
    return float(1 / (1 + math.exp(-(gate['intercept'] + float(x @ np.asarray(gate['coef'], float))))))


def tier(gate, hit, rank):
    """0: leave the ranking; 1: the hit goes first; 2: the hit goes second."""
    if hit is None:
        return 0
    p = probability(gate, hit, rank)
    sure = (hit['matched'] >= gate['min_matched'] and hit['ent_gap'] >= gate['min_gap'] and hit['acq_share'] >= gate['acq_share_min']
            and (hit['ent1'] >= gate['hi_sim'] or rank <= gate['e6_top']))
    if p >= gate['t1'] and sure:
        return 1
    return 2 if p >= gate['t2'] else 0


def promote(ranked, smiles, level, key):
    """The ranking with the hit moved to first (level 1) or second (level 2, unless it is already first); key: metric key."""
    hk = key(smiles)
    rest = [s for s in ranked if key(s) != hk]
    if level == 1:
        return [smiles] + rest
    if level == 2:
        return list(ranked) if ranked and key(ranked[0]) == hk else rest[:1] + [smiles] + rest[1:]
    return list(ranked)


def rank_of(ranked, hit_key, key, most=25):
    keys = [key(s) for s in ranked[:most]]
    return keys.index(hit_key) + 1 if hit_key in keys else most + 1
