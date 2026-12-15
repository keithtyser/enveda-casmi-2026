#!/usr/bin/env python3
"""Per-molecule fusion of Keith's retrieval lists with our B' lists (Dec 4 2026; Gemini + Astra repo decision).

Rules, each off unless its option is given (everything off returns his list exactly):
  --lock                  direct-match / anchored molecules (signals anchor or c1_anchor = 1) keep his list untouched
  --lock-s10 V            also lock when s10_max >= V and p_c3 < 0.45 (Gemini's tier 1)
  --insert-margin T       weak retrieval (s10_margin < T): keep his first --protect (2), put the first --insert-n (3)
                          distinct B' host keys after them, refill from his order, cut at 25
  --insert-all            insertion for every unlocked molecule (ungated; INSERTION's measured form)
  --judge-tau P           p_c3 >= P: his 25 reordered by our 40M (keith_router.reorder over --reading's pool, weight
                          --judge-weight); a molecule the reading lacks keeps his order
  --aggressive-s10 V      with --judge-tau: judge fires and s10_max < V -> B' first, his first second, then B' (Gemini's tier 3)
Order: lock, then aggressive, then judge reorder, then insertion on the result. A missing or non-finite signal never
changes a list. Keys are host metric keys (casmi.metric.keys_of); an unkeyable structure of his keeps its slot.

  python tools/fuse_retrieval.py --his his.csv --signals routing-signals.json --ours bprime.csv --out fused.csv \
      --lock --insert-margin 0.05 [--judge-tau 0.85 --reading reading.json] [--aggressive-s10 0.72]"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path


def finite(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def locked(sig, opts):
    if not opts.get('lock'):
        return False
    if sig.get('anchor') == 1 or sig.get('c1_anchor') == 1:
        return True
    v, s10, p = opts.get('lock_s10'), finite(sig.get('s10_max')), finite(sig.get('p_c3'))
    return v is not None and s10 is not None and p is not None and s10 >= v and p < 0.45


def judged(sig, opts):
    tau, p = opts.get('judge_tau'), finite(sig.get('p_c3'))
    return tau is not None and p is not None and p >= tau


def dedup(seq, key, limit=25):
    """First occurrence of each host key, order kept; an unkeyable entry is kept as is; at most `limit` entries."""
    out, seen = [], set()
    for s in seq:
        k = key(s)
        if k is not None:
            if k in seen:
                continue
            seen.add(k)
        out.append(s)
        if len(out) == limit:
            break
    return out


def insert(base, ours, key, n=3, protect=2, limit=25, skip=None):
    """base[:protect], then the first n of ours whose host keys are not among those (nor skipped), then the rest of base."""
    head = list(base[:protect])
    taken = {key(s) for s in head} - {None}
    picks = []
    for s in ours:
        k = key(s)
        if k is None or k in taken or (skip is not None and skip(s)):
            continue
        taken.add(k)
        picks.append(s)
        if len(picks) == n:
            break
    return dedup(head + picks + list(base[protect:]), key, limit)


def fuse(his, ours, sig, key, opts, reordered=None):
    """One molecule's fused list. `reordered`: his list in our 40M's order (None: not read)."""
    if not any(opts.get(k) is not None and opts.get(k) is not False for k in ('lock', 'insert_margin', 'judge_tau')):
        return list(his)
    if locked(sig, opts) or not his:
        return list(his)
    j = judged(sig, opts)
    s10 = finite(sig.get('s10_max'))
    if j and opts.get('aggressive_s10') is not None and s10 is not None and s10 < opts['aggressive_s10'] and ours:
        return dedup([ours[0], his[0]] + list(ours[1:]) + list(his[1:]), key)
    base = reordered if (j and reordered is not None) else list(his)
    margin = finite(sig.get('s10_margin'))
    on = opts.get('insert_margin') is not None
    weak = on and (opts.get('insert_all') or (margin is not None and margin < opts['insert_margin']))
    if weak and ours:
        return insert(base, ours, key, opts.get('insert_n', 3), opts.get('protect', 2), skip=opts.get('skip'))
    return list(base)


def whole_rows(s):
    """Rows scored under every spectrum (told and seen at their maximum) and their (total, forward) arrays."""
    import numpy as np
    ok = np.asarray([t is not None for t in s['total']])
    told, seen = np.asarray([t or 0 for t in s['told']]), np.asarray([t or 0 for t in s['seen']])
    total = np.asarray([t if t is not None else 0. for t in s['total']], float)
    forward = np.asarray([t if t is not None else 0. for t in s['forward']], float)
    whole = ok & (told == (told[ok].max() if ok.any() else 0)) & (seen == (seen[ok].max() if ok.any() else 0)) & (told > 0) & (seen > 0)
    return whole, total, forward


def v2_order(smiles, s40, s316, key, lam=1.0, fw40=0.3, fw316=1.5, limit=25):
    """Judge router v2: a candidate set (his 25 + our top 10) ranked by z40 + lam z316, both standardized over the same
    rows (those both models scored under every spectrum); the other rows follow in their given order."""
    import numpy as np
    w40, t40, f40 = whole_rows(s40)
    w316, t316, f316 = whole_rows(s316)
    both = w40 & w316
    if both.sum() < 2:
        return dedup(list(smiles), key, limit)
    z = lambda v: (v - v[both].mean()) / (v[both].std() or 1.)
    score = z(t40) + fw40 * z(f40) + lam * (z(t316) + fw316 * z(f316))
    o = np.argsort(-score, kind='stable')
    o = np.concatenate([o[both[o]], np.flatnonzero(~both)])
    return dedup([smiles[i] for i in o], key, limit)


def read_lists(path, limit=None):
    return {r['molecule_id']: [s for s in (r.get('smiles') or '').split(';') if s][:limit] for r in csv.DictReader(open(path))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--his', required=True)
    ap.add_argument('--signals', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lock', action='store_true')
    ap.add_argument('--lock-s10', type=float, default=None)
    ap.add_argument('--insert-margin', type=float, default=None)
    ap.add_argument('--insert-all', action='store_true')
    ap.add_argument('--insert-n', type=int, default=3)
    ap.add_argument('--protect', type=int, default=2)
    ap.add_argument('--judge-tau', type=float, default=None)
    ap.add_argument('--judge-weight', type=float, default=0.1)
    ap.add_argument('--reading', default='', help="our 40M reading whose pools hold his 25 (keith_router's work/reading.json)")
    ap.add_argument('--aggressive-s10', type=float, default=None)
    a = ap.parse_args()
    from casmi.metric import keys_of
    his, ours = read_lists(a.his, 25), read_lists(a.ours)
    sig = json.loads(Path(a.signals).read_text())
    pools = json.loads(Path(a.reading).read_text())['molecules'] if a.reading else {}
    kc = keys_of(sorted({s for v in his.values() for s in v} | {s for v in ours.values() for s in v}
                        | {s for v in pools.values() for s in v['pool']['smiles']}), workers=4)
    key = lambda s: kc[s][0] if s in kc else None
    if a.insert_all and a.insert_margin is None:
        a.insert_margin = math.inf
    opts = dict(lock=a.lock or None, lock_s10=a.lock_s10, insert_margin=a.insert_margin, insert_all=a.insert_all, insert_n=a.insert_n, protect=a.protect,
                judge_tau=a.judge_tau, aggressive_s10=a.aggressive_s10)
    if a.judge_tau is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'var/review/team-cv-20261123'))
        from keith_router import reorder
    changed, rows = 0, []
    for m, h in his.items():
        re_ = reorder(h, pools[m]['pool'], key, a.judge_weight) if a.judge_tau is not None and m in pools else None
        new = fuse(h, ours.get(m, []), sig.get(m, {}), key, opts, re_)
        changed += new != h
        rows.append((m, ';'.join(new)))
    staged = Path(a.out + '.tmp')
    with open(staged, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['molecule_id', 'smiles'])
        w.writerows(rows)
    staged.replace(a.out)
    print(json.dumps(dict(molecules=len(rows), changed=changed)), flush=True)


if __name__ == '__main__':
    main()
