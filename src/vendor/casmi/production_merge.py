"""Opt-in measured merge policy. No model or checkpoint dependencies."""
import numpy as np


def anchor_scores(total, forward, seen, own, weight, *, mode='own'):
    """Measured supply scores, with strict own-anchor failure and explicit pool mode.

    Coverage uses exact equality to the reference maximum, not structure-row
    counts. Pool mode preserves the research raw-total fallback. Own mode
    fails on a degenerate positive-weight reference instead of changing policy.
    The zero-weight research control ranks raw totals.
    """
    total, forward = np.asarray(total, float), np.asarray(forward, float)
    seen, own = np.asarray(seen), np.asarray(own, bool)
    if not (total.ndim == 1 and total.shape == forward.shape == seen.shape == own.shape):
        raise ValueError('anchor own: inconsistent pool shapes')
    if mode not in ('own', 'pool'):
        raise ValueError('invalid measured anchor mode')
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('fusion weight must be finite and nonnegative')
    if not np.isfinite(seen).all() or (seen < 0).any() or (seen != np.floor(seen)).any():
        raise ValueError('invalid forward coverage counts')
    if mode == 'pool':
        own = np.ones(len(total), bool)
    elif own.sum() < 2:
        raise ValueError('anchor own: need at least two own candidates')
    if not np.isfinite(total).all() or not np.isfinite(forward).all():
        raise ValueError('nonfinite pool scores')
    if weight == 0 or len(total) == 0:
        return total.copy()
    top = seen[own].max()
    whole = seen == top
    ref = whole & own
    if mode == 'own' and ref.sum() < 2:
        raise ValueError('anchor own: need at least two own candidates at maximum forward coverage')
    if mode == 'own' and top == 0:
        raise ValueError('anchor own: no scored own forward rows')
    if ref.sum() < 2:
        return total.copy()
    z = lambda v: (v - v[ref].mean()) / (v[ref].std() or 1.)
    both = np.where(whole, z(total) + weight * z(forward), -np.inf)
    if not np.isfinite(both[whole]).all():
        raise ValueError('nonfinite fused scores')
    return both


def exported_scores(values):
    """The measured supply merge used the writer's exported 3-decimal totals."""
    return np.asarray([round(float(x), 3) for x in values], float)


def exported_mass_fits(off, gate):
    """Same 2-decimal ppm gate used by supply_merge on saved pools."""
    if not gate:
        return None
    ppm = np.asarray([None if x is None else round(float(x), 2) for x in off], float)
    return ppm <= gate


def dedup_own(written, views=None, wrote=None, firsts=None, key=None):
    """Keep first valid own spelling per metric key, in original insertion order.

    Merge view provenance and best writing evidence; score only the surviving
    spelling. Return metric-key -> representative for subsequent extras.
    """
    if key is None:
        from casmi.metric import metric_key as key
    reps, mapping = {}, {}
    for s in list(written):
        k = key(s)
        if k is not None and k not in reps:
            reps[k] = s
            mapping[s] = s
            continue
        rep = reps.get(k)
        mapping[s] = rep
        del written[s]
        if views is not None:
            old = views.pop(s, {})
            if rep is not None:
                to = views.setdefault(rep, {})
                for label, rank in old.items():
                    to[label] = min(to.get(label, rank), rank)
        if wrote is not None:
            value = wrote.pop(s, float('-inf'))
            if rep is not None:
                wrote[rep] = max(wrote.get(rep, float('-inf')), value)
    if firsts is not None:
        for label, s in firsts.items():
            firsts[label] = mapping.get(s, s)
    return reps


def add_extra_keys(written, views, reps, listed, label, depth, normalize, key=None):
    """Read in source order, cap new identities rather than raw aliases.

    Existing identities annotate their retained representative without using
    a new slot. Invalid/unencodable entries do not use a slot either. A zero
    depth is unlimited. Ranks remain original source positions.
    """
    if depth < 0:
        raise ValueError('key dedup: extra-depth must be nonnegative')
    if key is None:
        from casmi.metric import metric_key as key
    added = 0
    for rank, raw in enumerate(listed, 1):
        made = normalize(raw)
        if made is None:
            continue
        s, text = made
        k = key(s)
        if k is None:
            continue
        if k not in reps:
            if depth and added >= depth:
                continue  # still record later aliases of admitted identities
            reps[k] = s
            written[s] = text
            added += 1
        views.setdefault(reps[k], {}).setdefault(label, rank)
    return added


def score_partitioned(rows, owner, own, score):
    """Call the unchanged scoring backend on own rows, then donor-only rows.

    Preserve the exact subsequence/order of rows in each partition and scatter
    results back to their original positions. Never pad own batches with donors;
    shared-prefix grouping and grid preparation happen *inside* each call.
    """
    owner = np.asarray(owner)
    own = np.asarray(own, bool)
    if own.ndim != 1 or owner.shape != (len(rows),):
        raise ValueError('score partitions: inconsistent row ownership')
    if not rows:
        return np.empty(0, float)
    if not np.issubdtype(owner.dtype, np.integer) or (owner < 0).any() or (owner >= len(own)).any():
        raise ValueError('score partitions: invalid candidate index')
    row_own = own[owner]
    if row_own.all() or not row_own.any():
        return score(rows)  # exact single-partition legacy invocation
    result = np.empty(len(rows), float)
    for mask in (row_own, ~row_own):
        idx = np.flatnonzero(mask)
        values = np.asarray(score([rows[j] for j in idx]))
        if values.shape != (len(idx),):
            raise ValueError('score partitions: backend returned wrong row count')
        result[idx] = values
    return result
