"""Grouped batches: part of every batch is groups of similar molecules drawn together (owner, 2026-11-18 ~00:0x EST:
"can we try to group similar data, so it has to learn those together").

A pool of rows (tools/build_group_keys.py: rows.npz, groups.npz) holds the rows of identities that belong to groups of
one or more keys (formula, scaffold, npclass, specnn, later practice). A batch of a grouped stream is made at the width
of a row drawn at random from the pool (so widths follow the pool's rows), with batch_plan's fixed rows per width
(budget // (width x times)), so a compiled model sees no new shapes. A share `grouped` of its rows comes as groups:
a key drawn by `keyshares`, one of its groups (chance in proportion to the members it can give, at most the largest
size), between `size` low and high of its identities without replacement (all of them when it has fewer, never fewer
than two), one row each that fits the width; groups sit in consecutive places. The rest of the batch is rows of that
width drawn uniformly (no group), so a batch is never wholly grouped: grouped rows raise the correlation of a batch's
gradients (the 316M's optimiser blew up on Nov 17), and the random half keeps every update an ordinary sample.
Everything a plan draws comes from the `rng` passed in, so a pass seeded by the trainer is repeatable.
"""
from collections import Counter

import numpy as np


def parse_spec(text):
    """'grouped=0.5,size=4-8,keys=formula/scaffold,keyshare=0.6/0.4' -> keyword arguments of GroupedBatches."""
    options = dict(o.split('=', 1) for o in text.split(',')) if text else {}
    out = dict(grouped=float(options.get('grouped', .5)))
    low, _, high = options.get('size', '4-8').partition('-')
    out['size'] = (int(low), int(high or low))
    if 'keys' in options:
        out['keys'] = options['keys'].split('/')
    if 'keyshare' in options:
        out['keyshares'] = [float(x) for x in options['keyshare'].split('/')]
    return out


class GroupedBatches:
    def __init__(self, lengths, groups, *, keys=None, keyshares=None, grouped=.5, size=(4, 8), bucket=16, budget=24000, times=1, rows=None):
        """lengths: tokens a pool row; groups: groups.npz as a dict; rows: the pool rows that may be drawn (default all)."""
        self.lengths = np.asarray(lengths, np.int64)
        longest = int(self.lengths.max())
        self.width = np.minimum(longest, -(-self.lengths // bucket) * bucket)
        self.rows = np.arange(len(self.lengths)) if rows is None else np.asarray(rows, np.int64)
        usable = np.zeros(len(self.lengths), bool); usable[self.rows] = True
        self.usable = usable
        available = [k[:-len('_offsets')] for k in groups if k.endswith('_offsets') and k != 'ident_offsets']
        self.keys = list(keys) if keys else [k for k in ('formula', 'scaffold', 'npclass', 'specnn', 'practice') if k in available]
        missing = [k for k in self.keys if k not in available]
        if missing:
            raise ValueError(f'no groups of key {missing} in the pool')
        shares = np.asarray(keyshares if keyshares is not None else [1.] * len(self.keys), np.float64)
        if len(shares) != len(self.keys) or (shares <= 0).any():
            raise ValueError('one positive share a key')
        self.keyshares = shares / shares.sum()
        if not 0 < grouped < 1:
            raise ValueError('grouped is the share of a batch that comes in groups: between 0 and 1 (a wholly grouped batch is refused)')
        if not 2 <= size[0] <= size[1]:
            raise ValueError('groups of 2 or more')
        self.grouped, self.size, self.budget, self.times = float(grouped), (int(size[0]), int(size[1])), int(budget), int(times)
        self.ident_offsets, self.ident_rows = np.asarray(groups['ident_offsets']), np.asarray(groups['ident_rows'])
        self.groups = {}
        for k in self.keys:
            offsets, members = np.asarray(groups[f'{k}_offsets']), np.asarray(groups[f'{k}_members'])
            sizes = np.diff(offsets)
            if not len(sizes):
                raise ValueError(f'key {k} has no groups')
            weight = np.minimum(sizes, self.size[1]).astype(np.float64)
            self.groups[k] = (offsets, members, weight / weight.sum())
        self.by_width = {int(w): self.rows[self.width[self.rows] == w] for w in np.unique(self.width[self.rows])}
        self.counts = Counter()

    def _row_of(self, identity, width, rng):
        rows = self.ident_rows[self.ident_offsets[identity]:self.ident_offsets[identity + 1]]
        rows = rows[self.usable[rows] & (self.width[rows] <= width)]
        return int(rng.choice(rows)) if len(rows) else None

    def _group(self, key, width, room, rng):
        """Rows of one group of `key` that fit `width`, at most `room`, or [] when the drawn group gives fewer than two."""
        offsets, members, weight = self.groups[key]
        g = int(rng.choice(len(weight), p=weight))
        pool = members[offsets[g]:offsets[g + 1]]
        want = min(int(rng.integers(self.size[0], self.size[1] + 1)), room, len(pool))
        if want < 2:
            return []
        out = []
        for identity in rng.permutation(pool)[:4 * want]:   # a large group (a class) is not filtered whole
            r = self._row_of(int(identity), width, rng)
            if r is not None:
                out.append(r)
                if len(out) == want:
                    break
        return out if len(out) >= 2 else []

    def batch(self, rng):
        """(width, rows, [(key, first place, count)] of its groups)."""
        width = int(self.width[int(rng.choice(self.rows))])
        count = max(1, self.budget // (width * self.times))
        target = int(round(self.grouped * count))
        rows, made, tries = [], [], 0
        while len(rows) < target - 1 and tries < 40:
            key = self.keys[int(rng.choice(len(self.keys), p=self.keyshares))]
            for _ in range(8):                                   # a group that cannot fill this width is redrawn within its key, so the key shares hold
                got = self._group(key, width, target - len(rows), rng)
                if got:
                    break
            tries += 1
            if got:
                made.append((key, len(rows), len(got)))
                rows += got
        fill = self.by_width[width]
        rows += rng.choice(fill, count - len(rows), replace=len(fill) < count - len(rows)).tolist()
        self.counts['batches'] += 1; self.counts['rows'] += count; self.counts['grouped_rows'] += sum(c for _, _, c in made)
        for key, _, c in made:
            self.counts[f'{key}_groups'] += 1; self.counts[f'{key}_rows'] += c
        return width, np.asarray(rows, np.int64), made

    def plan(self, count, rng):
        """[(width, rows)] of `count` batches."""
        return [self.batch(rng)[:2] for _ in range(int(count))]
