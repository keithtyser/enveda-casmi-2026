"""One ranking over the pooled structures of several readings, and its rescoring by other checkpoints.

A reading of `tools/write_structures.py --pool` stores, for every structure it ranked, the raw scores of both
directions (structure given spectra `total`, spectra given structure `forward`) and which prefix or --extra file wrote
it (`views`: 'own', 'extra0', ...). Readings of one checkpoint over the same spectra can differ in exported scores with batch composition.
The first reading retains its scores; joined pools are ranked as the reader ranks one pool: z(total) + weight * z(forward) over the structures
every spectrum scored (`fuse`). Each structure carries the names of its sources, so a configuration is the set of
sources whose structures join the ranking. `rescore` adds the same fused score of other checkpoints over the first M
of a ranking (the checkpoint ensemble of the November 14 study, `var/lean/class3/supply/ens.py`)."""
import math
import os

import numpy as np


def fusion_weight(weight=None):
    """Standalone default 1; production children inherit one kernel setting.

    Refuse an explicit conflicting weight rather than quietly mixing scales.
    """
    configured = os.environ.get("CASMI_Z_WEIGHT")
    value = float(configured if weight is None and configured is not None else 1.0 if weight is None else weight)
    if not math.isfinite(value) or value < 0:
        raise ValueError("fusion weight must be finite and nonnegative")
    if configured is not None and value != float(configured):
        raise ValueError(f"fusion weight {value} conflicts with CASMI_Z_WEIGHT={configured}")
    return value


TOTAL, ROWS, LENGTH, FORWARD, FORWARD_ROWS, PEAKS, SOURCES = range(7)


def add_reading(pools, molecules, extras, own):
    """Join one reading's pools into `pools` (molecule -> smiles -> row); `extras` names its --extra files in order,
    `own` its own beam. Returns the largest score difference seen for a structure scored twice over equal rows."""
    drift = 0.
    for m, v in molecules.items():
        p = v.get('pool')
        if not p:
            continue
        mine = pools.setdefault(m, {})
        for j, s in enumerate(p['smiles']):
            src = {own if (k == 'own' or not k.startswith('extra')) else extras[int(k[5:])] for k in p['views'][j]} or {own}
            row = [p['total'][j], p['rows'][j], p['structure_tokens'][j], p['forward'][j], p['forward_rows'][j], p['peak_tokens'][j], src]
            if s in mine:
                if mine[s][ROWS] == row[ROWS]:
                    drift = max(drift, abs(mine[s][TOTAL] - row[TOTAL]))
                mine[s][SOURCES] |= src
            else:
                mine[s] = row
    return drift


def fuse(cands, scores, weight=None):
    """(order best first, fused score) of `cands`; structures not scored under every spectrum go last."""
    weight = fusion_weight(weight)
    if len(cands) == 0:
        return [], np.array([], float)
    total = np.asarray([scores[s][TOTAL] for s in cands], float)
    forward = np.asarray([scores[s][FORWARD] for s in cands], float)
    seen = np.asarray([scores[s][FORWARD_ROWS] for s in cands])
    whole = seen == seen.max()
    if len(cands) < 2 or whole.sum() < 2:
        return list(np.argsort(-total, kind='stable')), np.where(whole, total, -np.inf)
    z = lambda v: (v - v[whole].mean()) / (v[whole].std() or 1.)
    both = np.where(whole, z(total) + weight * z(forward), -np.inf)
    return list(np.argsort(-both, kind='stable')), both


def ranked(pool, sources, weight=None):
    """The structures of `pool` written by any of `sources`, best first."""
    cands = [s for s, x in pool.items() if x[SOURCES] & sources]
    if not cands:
        return []
    order, _ = fuse(cands, pool, weight)
    return [cands[k] for k in order]


def rescore(order, pool, others, depth, weight=None):
    """`order` with its first `depth` structures (those every other checkpoint scored) re-ordered by the fused score of
    `pool` plus the fused scores of `others` (pools of one molecule from other checkpoints); the rest keep their places
    after them."""
    top = order[:depth]
    keep = [s for s in top if all(s in o for o in others)]
    if not keep or not others:
        return list(order)
    _, total = fuse(keep, pool, weight)
    total = total.copy()
    for o in others:
        _, b = fuse(keep, o, weight)
        total = total + b
    kept = set(keep)
    return [keep[k] for k in np.argsort(-total, kind='stable')] + [s for s in order if s not in kept]
