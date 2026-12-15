#!/usr/bin/env python3
"""Class-3 router for Keith's sovereign notebook (Nov 24 2026): after his pipeline has written submission.csv and
routing-signals.json (the casmi-ours dump at the end of run_phase4_inference), every molecule whose class-3 judge
p_c3 >= --tau gets his own 25 structures reordered by our 40M token model (long11, update 3,300,000); every other
molecule keeps his list unchanged. Our model scores his 25 here (they join its pool through --extra) in the same
128-beam reading the replay used (--beams; a narrower reading is a separate setting that has not been measured). Order = z(structure score) + 0.1 z(spectrum-given-structure
score), both z-scored over his 25; a structure our reader could not score (or could not key) keeps its own place and
the scored ones are reordered among the remaining places. --veto V also requires s10_max < V; a molecule whose
signals lack s10_max is vetoed (keeps his list).

Measured on a rebuild of his CASMI-Unified-CV v3 (NP-250 molecules of the dev folds, out-of-fold, tau 0.85; exact
per-row table, Nov 24): class 1 0.946 -> 0.946, class 2 0.854 -> 0.848, class 3 0.051 -> 0.260 MRR; with --veto 0.72
class 3 0.232 and class 2 0.854. See the team repo, docs/research/russ-keith-cv-router-20261123/.

--router-model JSON --router-share S replaces the p_c3 rule by the learned router (router_model.py, written by
detector/deploy_router.py): every molecule with all 13 routing signals is read at --router-beams (128, as fitted), and
a molecule is routed when the model's predicted gain reaches the share's threshold; it then gets the model's policy
(`inter`: our w 0.3 list alternated with his re-ordered 25; `full`: the re-order). Any missing signal or feature keeps
his list. The signals must be the 13-key dump of our patched v27 (kaggle_infer_v4.py:9634-9646), not the 2-key block.

  python keith_router.py --bundle /kaggle/input/<this dataset> --test /kaggle/input/<competition>/test.parquet \
      --submission /kaggle/working/submission.csv --signals /kaggle/working/routing-signals.json [--tau 0.85] [--veto 0.72]
Writes the routed list over --submission (the original is kept as submission.his.csv) unless --out is given. Every
exit writes --out atomically (his list unchanged when nothing is routed, the budget is gone or the reader fails) and a
record beside it, <out>.router.json (status, beams, flagged, changed). A missing or non-finite p_c3 or s10_max keeps
his list."""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np


def _finite(value):
    """float(value) when it is a finite number, else None (missing, NaN, infinite or not a number)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def routed(signals, tau, veto=None):
    """Whether a molecule's signals send it to our reorder: a finite p_c3 >= tau, and with a veto a finite s10_max
    < veto. A missing or non-finite signal keeps his list."""
    p = _finite(signals.get('p_c3'))
    if p is None or p < tau:
        return False
    if veto is None:
        return True
    s10 = _finite(signals.get('s10_max'))
    return s10 is not None and s10 < veto


def reorder(his, pool, key, weight=0.1):
    """His list reordered by z(total) + weight z(forward) over the candidates our pool scored; an unscored or unkeyable
    candidate keeps its place. None when fewer than two are scored (his list stays). Scored = scored under every spectrum
    (rows and forward_rows explicitly present, positive, and at the pool's maximum with finite total and forward)."""
    smiles = pool.get('smiles') or []
    n = len(smiles)
    rows_raw = pool.get('rows')
    fwd_rows_raw = pool.get('forward_rows')
    totals = pool.get('total')
    forwards = pool.get('forward')
    if n == 0 or not isinstance(rows_raw, list) or not isinstance(fwd_rows_raw, list) or not isinstance(totals, list) or not isinstance(forwards, list):
        return None
    if not (len(rows_raw) == len(fwd_rows_raw) == len(totals) == len(forwards) == n):
        return None
    told = np.asarray([int(t) if t is not None else 0 for t in rows_raw], int)
    seen = np.asarray([int(t) if t is not None else 0 for t in fwd_rows_raw], int)
    fin = np.asarray([_finite(totals[i]) is not None and _finite(forwards[i]) is not None for i in range(n)], bool)
    ok_cov = fin & (told > 0) & (seen > 0)
    if not ok_cov.any():
        return None
    whole = ok_cov & (told == told[ok_cov].max()) & (seen == seen[ok_cov].max())
    at = {}
    for i, s in enumerate(smiles):
        k = key(s)
        if k is not None and whole[i]:
            at.setdefault(k, i)
    idx = [at.get(k) if (k := key(s)) is not None else None for s in his]
    ok = np.array([i is not None for i in idx])
    if ok.sum() < 2:
        return None
    tot = np.array([float(totals[i]) if i is not None else 0.0 for i in idx], float)
    fwd = np.array([float(forwards[i]) if i is not None else 0.0 for i in idx], float)
    z = lambda v: (v[ok] - v[ok].mean()) / (v[ok].std() or 1.0)
    slots = np.flatnonzero(ok)
    scored = slots[np.argsort(-(z(tot) + weight * z(fwd)), kind='stable')]
    new = list(his)
    for place, j in zip(slots, scored):
        new[place] = his[j]
    return new


def learned(model, share, signals, his, pool, key):
    """The learned router's list for one molecule, or None to keep his: missing features, a score below the share's
    threshold, or a list holding anything but his and our structures all keep his list."""
    from router_model import inter_list, raw_features, vector
    try:
        raw = raw_features(signals, his, pool, key)
    except (KeyError, IndexError, TypeError, ValueError):
        raw = None
    x = vector(raw, model.names) if raw is not None else None
    if x is None or model.predict(x) < model.threshold(share):
        return None
    full = reorder(his, pool, key) or list(his)
    new = full if model.policy == 'full' else inter_list(full, pool, key)
    allowed = set(his) | set(pool['smiles'])
    if not new or any(s not in allowed for s in new):
        return None
    return new


def finish(rows, fields, submission, out, record):
    """Write the rows to `out` atomically (his original kept as submission.his.csv when `out` is the submission) and the
    run's record beside it (`<out>.router.json`: status, beams, flagged, changed). Every exit path calls it, so `out`
    always holds a complete list: his, unchanged, when nothing was routed."""
    out, submission = Path(out), Path(submission)
    if out.resolve() == submission.resolve():
        shutil.copyfile(submission, submission.with_name('submission.his.csv'))
    staged = out.with_name(out.name + '.tmp')
    with open(staged, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    staged.replace(out)
    side = out.with_name(out.name + '.router.json')
    side_tmp = side.with_name(side.name + '.tmp')
    side_tmp.write_text(json.dumps(record, sort_keys=True) + '\n')
    side_tmp.replace(side)
    print(f"[router] {record['status']}: changed {record.get('changed', 0)}/{record.get('flagged', 0)} flagged molecules at "
          f"{record.get('beams')} beams -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True, help='folder holding code.bin, vocabulary.json and the checkpoint')
    ap.add_argument('--checkpoint', default='m3300.pt')
    ap.add_argument('--test', required=True)
    ap.add_argument('--submission', required=True)
    ap.add_argument('--signals', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--tau', type=float, default=0.85)
    ap.add_argument('--veto', type=float, default=None, help='also require s10_max < this (missing s10_max: vetoed)')
    ap.add_argument('--work', default='/kaggle/tmp/casmi-router')
    ap.add_argument('--beams', type=int, default=128,
                    help='reader beams; the replay (0.946/0.848/0.260) used the 128-beam pool, so fewer is a separate, unmeasured setting')
    ap.add_argument('--budget-sec', type=float, default=3600.0, help='the reader is stopped after this; then his lists stay')
    ap.add_argument('--router-model', default='', help='learned router (router_model.Trees JSON) in place of the p_c3 rule')
    ap.add_argument('--router-share', type=float, default=None, help='with --router-model: the class-3 share whose threshold is used')
    ap.add_argument('--router-beams', type=int, default=128, help='with --router-model: reader beams (the model was fitted on 128)')
    a = ap.parse_args()
    model = None
    if a.router_model:
        if a.router_share is None:
            ap.error('--router-model needs --router-share (one of the shares the model has thresholds for)')
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from router_model import SIG, Trees
        model = Trees.load(a.router_model)
        model.threshold(a.router_share)
        a.beams = a.router_beams
    t0 = time.time()
    bundle, work = Path(a.bundle), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else Path(a.submission)
    rows = list(csv.DictReader(open(a.submission)))
    fields = list(rows[0].keys())
    sig = json.loads(Path(a.signals).read_text())
    record = dict(beams=a.beams, mode='learned' if model is not None else 'p_c3', tau=a.tau, veto=a.veto, changed=0)
    end = lambda status: finish(rows, fields, a.submission, out, dict(record, status=status, seconds=round(time.time() - t0)))
    if model is not None:
        complete = lambda s: all(k in s and s[k] is not None for k in SIG)
        flagged = [r['molecule_id'] for r in rows if (r.get('smiles') or '').strip() and complete(sig.get(r['molecule_id'], {}))]
        print(f'[router] learned router ({model.policy}, share {a.router_share}): reading {len(flagged)}/{len(rows)} molecules with complete signals at {a.beams} beams', flush=True)
    else:
        flagged = [r['molecule_id'] for r in rows if routed(sig.get(r['molecule_id'], {}), a.tau, a.veto)]
        print(f'[router] {len(flagged)}/{len(rows)} molecules with p_c3 >= {a.tau}' + (f' and s10_max < {a.veto}' if a.veto is not None else ''), flush=True)
    record['flagged'] = len(flagged)
    if not flagged:
        return end('no molecule routed; his lists unchanged')
    code = work / 'code' / 'runtime'
    try:
        if not (code / 'source').is_dir():
            with tarfile.open(bundle / 'code.bin', 'r:gz') as tar:
                tar.extractall(code.parent, filter='data')
        env = dict(os.environ, PYTHONPATH=f'{code / "source"}:{os.environ.get("PYTHONPATH", "")}', PYTHONUNBUFFERED='1')
        probe = subprocess.run([sys.executable, '-c', 'import rdkit, torch; print(rdkit.__version__)'], env=env, capture_output=True, text=True)
        if probe.returncode != 0 or probe.stdout.strip() != '2026.03.3':
            tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
            site = work / 'site'
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target', str(site), '--quiet',
                            *map(str, sorted((code / 'wheels' / tag).glob('*.whl')))], check=True)
            env['PYTHONPATH'] = f'{code / "source"}:{site}:{os.environ.get("PYTHONPATH", "")}'
    except (OSError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        return end(f'reader setup failed ({type(exc).__name__}); his lists unchanged')
    his = {r['molecule_id']: [s for s in (r.get('smiles') or '').split(';') if s][:25] for r in rows}
    (work / 'extra.json').write_text(json.dumps({'molecules': {m: {'ranked': his[m]} for m in flagged}}))
    (work / 'only.txt').write_text('\n'.join(flagged) + '\n')
    reading = work / 'reading.json'
    cmd = [sys.executable, str(code / 'tools/write_structures.py'), '--checkpoint', str(bundle / a.checkpoint), '--queries', a.test,
           '--vocabulary', str(bundle / 'vocabulary.json'), '--out', str(reading), '--joint', 'all', '--joint-order', 'polar',
           '--beams', str(a.beams), '--group', '4', '--shared-prefix', '--forward', '--pool', '--extra', str(work / 'extra.json'),
           '--extra-depth', '25', '--only', str(work / 'only.txt')]
    left = a.budget_sec - (time.time() - t0)
    if left <= 0:
        return end('no budget left for the reader; his lists unchanged')
    try:
        subprocess.run(cmd, env=env, check=True, timeout=left)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return end(f'reader stopped ({type(exc).__name__}); his lists unchanged')
    updates = {}
    try:                                       # any failure here keeps every list his; changes apply only after all succeed
        sys.path.insert(0, str(code / 'source'))
        from casmi.metric import keys_of
        mols = json.loads(reading.read_text())['molecules']
        smiles = sorted({s for m in flagged if m in mols for s in his[m] + list(mols[m]['pool']['smiles'])})
        kc = keys_of(smiles, workers=2)
        key = lambda s: kc[s][0] if s in kc else None
        for r in rows:
            m = r['molecule_id']
            if m not in mols or m not in flagged or not his[m]:
                continue
            if model is not None:
                new = learned(model, a.router_share, sig.get(m, {}), his[m], mols[m]['pool'], key)
            else:
                new = reorder(his[m], mols[m]['pool'], key)
            if new is not None:
                updates[m] = new
    except Exception as exc:
        return end(f'reading not usable ({type(exc).__name__}); his lists unchanged')
    for r in rows:
        if r['molecule_id'] in updates:
            record['changed'] += updates[r['molecule_id']] != his[r['molecule_id']]
            r['smiles'] = ';'.join(updates[r['molecule_id']])
    end('routed')


if __name__ == '__main__':
    main()
