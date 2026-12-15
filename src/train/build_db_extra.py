"""NP-database base (Dec 3): per query, every LOTUS / COCONUT structure within 10 ppm of a measured neutral mass
(sl.measured_mass of each spectrum's precursor and adduct), one structure per host metric key, written as an --extra
reading for write_structures.py. Also reports pool sizes and whether the answer's metric key is present.
  build_db_extra.py PANEL QUERIES.parquet ANSWERS.csv OUT.json"""
import bisect
import csv
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

B = Path(os.environ.get('CASMI_DATA_DIR', './data'))
S = B / 'stage-fm'
SRC = {'lotus': B / 'eb005-20261202/primary/lotus-260413-structures.csv',
       'coconut': B / 'eb005-20261202/primary/coconut-csv-10-2026-structures.csv'}
PPM = 10.0
CAP = 3000


def mass_of(s):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s)
    if m is None or not m.GetNumAtoms():
        return None
    frags = Chem.GetMolFrags(m, asMols=True)
    if len(frags) > 1:
        m = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    Chem.RemoveStereochemistry(m)
    return Descriptors.ExactMolWt(m), Chem.MolToSmiles(m, isomericSmiles=False)


def bank():
    cache_path = B / 'npdb-20261203/bank.pkl'
    if cache_path.exists():
        return pickle.load(open(cache_path, 'rb'))
    raw = []
    for name, path in SRC.items():
        with open(path) as h:
            raw += [(name, r['smiles']) for r in csv.DictReader(h) if r['smiles']]
    t = time.time()
    with Pool(12) as p:
        got = p.map(mass_of, [s for _, s in raw], chunksize=2000)
    print(f'parsed {len(raw)} rows in {time.time() - t:.0f} s', flush=True)
    kc = pickle.load(open(B / 'eb005-20261202/work/metric-cache.pkl', 'rb'))['cache']
    by_key = {}
    miss = 0
    for (src, s), g in zip(raw, got):
        if g is None:
            continue
        v = kc.get(s) or kc.get(g[1])
        if v is None or v[0] is None:
            miss += 1
            key = 'SMILES:' + g[1]
        else:
            key = v[0]
        e = by_key.setdefault(key, [g[0], g[1], set()])
        e[2].add(src)
    print(f'distinct metric keys {len(by_key)}; rows without a cached key {miss}', flush=True)
    items = sorted(((v[0], k, v[1], tuple(sorted(v[2]))) for k, v in by_key.items()))
    out = dict(mass=np.array([x[0] for x in items]), key=[x[1] for x in items], smiles=[x[2] for x in items], src=[x[3] for x in items])
    pickle.dump(out, open(cache_path, 'wb'), protocol=4)
    return out


def main():
    panel, queries, answers_path, out = sys.argv[1:5]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vendor'))
    from casmi import spectrum_likelihood as sl
    from casmi.metric import metric_key
    from casmi.spectrum_queries import load_queries
    vocabulary = json.loads((S / 'var/lean/e2e-v1/vocabulary.json').read_text())
    corpus, ids = load_queries(str(S / queries) if not queries.startswith('/') else queries, vocabulary, strict=False)
    answers = {r['molecule_id']: r['smiles'] for r in csv.DictReader(open(answers_path))}
    db = bank()
    mass = db['mass']
    res, stats = {}, {}
    for i, m in enumerate(ids):
        neutral = sorted({round(sl.measured_mass(float(corpus.spec['precursor_mz'][s]), vocabulary['adducts'][int(corpus.spec['adduct'][s])]), 6)
                          for s in corpus.spectra_of(i)})
        hits = set()
        for nm in neutral:
            tol = nm * PPM * 1e-6
            lo, hi = bisect.bisect_left(mass, nm - tol), bisect.bisect_right(mass, nm + tol)
            hits.update(range(lo, hi))
        hits = sorted(hits, key=lambda j: abs(mass[j] - neutral[0]))
        capped = len(hits) > CAP
        hits = hits[:CAP]
        ak = None
        if m in answers:
            try:
                ak = metric_key(answers[m].split(',')[0])
            except Exception:
                ak = None
        present = ak is not None and any(db['key'][j] == ak for j in hits)
        res[m] = dict(ranked=[db['smiles'][j] for j in hits])
        stats[m] = dict(n=len(hits), capped=capped, present=present, neutral=neutral)
    json.dump(dict(molecules=res), open(out, 'w'))
    keyset = set(db['key'])
    for m, st in stats.items():
        try:
            ak = metric_key(answers[m].split(',')[0]) if m in answers else None
        except Exception:
            ak = None
        st['answer_in_db_any_mass'] = ak in keyset if ak else False
    json.dump(stats, open(out.replace('.json', '-stats.json'), 'w'), indent=0)
    n = np.array([s['n'] for s in stats.values()])
    print(f'{panel}: {len(stats)} queries; DB candidates median {np.median(n):.0f}, p25 {np.percentile(n, 25):.0f}, p75 {np.percentile(n, 75):.0f}, '
          f'max {n.max()}, zero {int((n == 0).sum())}, capped {sum(s["capped"] for s in stats.values())}; '
          f'answer in 10-ppm DB list {sum(s["present"] for s in stats.values())}; answer key anywhere in DB {sum(s["answer_in_db_any_mass"] for s in stats.values())}', flush=True)


if __name__ == '__main__':
    main()
