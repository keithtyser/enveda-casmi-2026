"""m/z on a measured-noise grid (owner, 2026-11-18: "hide whatever precision instruments dont normally allow", "we make it
a whole number, but drop to where the noise is", "no need to be stuck in base 10", "we can do whatever is optimal";
docs/representations.md S294).

Every m/z value of a scheme-1 token row (a peak's whole m/z and thousandths, the precursor, the measured neutral mass)
becomes a whole number of grid steps, written back as the step's centre in the same two tokens, so the vocabulary and a
trained model's embedding table are unchanged. A step is set per instrument class by measurement
(tools/measure_mz_precision.py): `abs:A` A mDa everywhere; `ppm:P` P ppm of the value (log-spaced bins); `mix:A,P` the
larger of the two (A mDa at low m/z, P ppm above A / P * 1e6 mDa). Where a step is no wider than the 1 mDa the rows
already hold, the value is left as it is. Two peaks of one acquisition on one step become one peak: intensities summed
(each log2 bucket read at its geometric middle), the acquisition put back on its strongest peak.

One function does it for training and reading: `bin_tokens` on a padded batch (the trainer, at batch time, before label
dropout, so a block's class is its recorded one) and `bin_rows` / `bin_prefixes` on token lists (tools/write_structures.py,
before every model call) call the same code. Values only change before a row's start (the input) and in peak triples, so
a structure's characters and formula counts after the start are never touched. Not for rows with isotope notes, offsets
or layout boxes, and not with --noise-mz (it would move values off the grid).
"""
import math

from casmi import spectrum_likelihood as sl

CLASSES = ('unknown', 'timsTOF', 'orbitrap_ft', 'qtof', 'triple_quad', 'ion_trap', 'other')   # the pack's instrument_classes


def parse_one(text):
    """'abs:2' / 'ppm:5' / 'mix:1.5,4' / 'none' -> (kind, A mDa, P ppm)."""
    kind, _, rest = text.strip().partition(':')
    if kind == 'none':
        return ('none', 0., 0.)
    numbers = [float(v) for v in rest.split(',')] if rest else []
    if kind == 'abs' and len(numbers) == 1 and numbers[0] > 0:
        return ('abs', numbers[0], 0.)
    if kind == 'ppm' and len(numbers) == 1 and numbers[0] > 0:
        return ('ppm', 0., numbers[0])
    if kind == 'mix' and len(numbers) == 2 and min(numbers) > 0:
        return ('mix', numbers[0], numbers[1])
    raise ValueError(f'not a grid: {text!r} (abs:A, ppm:P, mix:A,P or none)')


def parse(spec):
    """'mix:1.5,4' (every class) or 'timsTOF=mix:1,3;qtof=ppm:20;default=abs:2' -> a tuple of sl.INSTRUMENTS grids, by
    instrument token offset (0 = unknown, as the pack's class 0)."""
    if '=' not in spec:
        return (parse_one(spec),) * sl.INSTRUMENTS
    parts = dict(item.split('=', 1) for item in spec.split(';') if item.strip())
    default = parse_one(parts.pop('default', 'none'))
    table = [default] * sl.INSTRUMENTS
    for name, grid in parts.items():
        if name.strip() not in CLASSES:
            raise ValueError(f'unknown instrument class {name!r}; one of {CLASSES}')
        table[CLASSES.index(name.strip())] = parse_one(grid)
    return tuple(table)


def representative(milli, kind, a, p):
    """The grid value (a whole number of mDa: the centre of the value's step) of one or many mDa values (torch tensor or
    int). Values whose step is no wider than 1 mDa are returned as they are, so the map is idempotent. The rows hold
    rounded mDa, so the whole number m stands for [m - 0.5, m + 0.5): a step [k a, (k + 1) a) of those whole numbers covers
    [k a - 0.5, (k + 1) a - 0.5) and its centre is (k + 0.5) a - 0.5, written rounded half up as floor((k + 0.5) a)
    (abs:3: 3k + 1, the middle of 3k, 3k + 1, 3k + 2; abs:2: 2k + 1)."""
    import torch
    m = torch.as_tensor(milli).to(torch.float64)
    if kind == 'none':
        return torch.as_tensor(milli)
    if kind == 'abs':
        if a <= 1:
            return torch.as_tensor(milli)
        out = torch.floor((torch.floor(m / a) + .5) * a)
        return out.to(torch.as_tensor(milli).dtype)
    q = p * 1e-6
    safe = m.clamp(min=1.)
    if kind == 'ppm':
        L = math.log1p(q)
        step = lambda v: torch.floor(torch.log(v.clamp(min=1.) / 1000.) / L)
        centre = 1000. * torch.exp((step(safe) + .5) * L)
        width = safe * q
    else:                                                     # mix: width = max(a, m q); u(m) = m / a below m0, logarithmic above
        m0 = a / q
        step = lambda v: torch.floor(torch.where(v.clamp(min=1.) <= m0, v.clamp(min=1.) / a, m0 / a + torch.log(v.clamp(min=1.) / m0) / q))
        uc = step(safe) + .5
        centre = torch.where(uc <= m0 / a, uc * a, m0 * torch.exp((uc - m0 / a) * q))
        width = torch.maximum(torch.full_like(safe, a), safe * q)
    half_up = torch.floor(centre)                             # centre - 0.5 (whole mDa stand for their middle), rounded half up
    value = torch.where(step(half_up) == step(safe), half_up, torch.floor(centre + .5))    # a step under 2 mDa wide may not hold it
    out = torch.where(width > 1., value, m)
    return out.to(torch.as_tensor(milli).dtype)


def _grid_values(milli, cls, table):
    import torch
    out = milli.clone()
    for c in torch.unique(cls).tolist():
        kind, a, p = table[int(c)] if 0 <= int(c) < len(table) else table[0]
        if kind == 'none':
            continue
        here = cls == c
        out[here] = representative(milli[here], kind, a, p)
    return out


def _bin(x, n, s, table):
    """(tokens with every value on its grid, before compaction; mask of the tokens of merged-away peaks)."""
    import torch
    rows, width = x.shape
    column = torch.arange(width, device=x.device)[None]
    lost = torch.zeros_like(x, dtype=torch.bool)
    inside = column < n[:, None]
    is_whole = (x >= sl.WHOLE0) & (x < sl.WHOLE0 + sl.WHOLE)
    is_milli = (x >= sl.MILLI0) & (x < sl.MILLI0 + sl.MILLI)
    is_int = (x >= sl.INTENSITY0) & (x < sl.INTENSITY0 + sl.INTENSITY)
    is_inst = (x >= sl.INSTRUMENT0) & (x < sl.INSTRUMENT0 + sl.INSTRUMENTS)
    pair = torch.zeros_like(is_whole)
    pair[:, :-1] = is_whole[:, :-1] & is_milli[:, 1:] & inside[:, 1:]
    peak = torch.zeros_like(pair)
    peak[:, :-2] = pair[:, :-2] & is_int[:, 2:] & inside[:, 2:]
    mass = pair & ~peak & (column + 1 < s[:, None])               # precursor, measured mass: inputs only
    take = peak | mass
    if not take.any():
        return x, lost

    # the instrument class of each value: a mass in a block's header takes the next instrument label before that block's PK,
    # anything else the last label before it (peaks follow their header; the measured mass follows the last block)
    before = torch.where(is_inst, column, -1).cummax(1).values
    last_inst = torch.where(before >= 0, torch.gather(x, 1, before.clamp(min=0)), torch.full_like(x, sl.INSTRUMENT0))
    big = width + 1
    nxt = torch.where(is_inst, column, big).flip(1).cummin(1).values.flip(1)
    nxt_pk = torch.where(x == sl.PK, column, big).flip(1).cummin(1).values.flip(1)
    next_inst = torch.gather(x, 1, nxt.clamp(max=width - 1))
    inst = torch.where(mass & (nxt < nxt_pk), next_inst, last_inst) - sl.INSTRUMENT0

    r, c = take.nonzero(as_tuple=True)
    milli = (x[r, c] - sl.WHOLE0).long() * 1000 + (x[r, c + 1] - sl.MILLI0).long()
    gridded = _grid_values(milli, inst[r, c].long(), table)
    token = x.clone()
    token[r, c] = (sl.WHOLE0 + gridded // 1000).to(x.dtype)
    token[r, c + 1] = (sl.MILLI0 + gridded % 1000).to(x.dtype)

    # peaks of one acquisition (between PK marks) on one value become one: buckets summed at their geometric middles,
    # then the acquisition put back on its strongest peak (bucket 0), as a recorded spectrum always is
    is_peak = peak[r, c]
    pr, pc, pv = r[is_peak], c[is_peak], gridded[is_peak]
    if len(pr) < 2:
        return token, lost
    block = (x == sl.PK).cumsum(1)[pr, pc]
    same = (pr[1:] == pr[:-1]) & (block[1:] == block[:-1]) & (pv[1:] == pv[:-1])
    if not same.any():
        return token, lost
    one = torch.ones(1, dtype=torch.bool, device=x.device)
    first = torch.cat([one, ~same])
    group = first.long().cumsum(0) - 1
    bucket = (x[pr, pc + 2] - sl.INTENSITY0).double()
    height = torch.zeros(int(group.max()) + 1, dtype=torch.float64, device=x.device).scatter_add_(0, group, torch.pow(2., -(bucket + .5)))
    merged = torch.floor(-torch.log2(height) + 1e-9).long()                     # -1 when two top peaks add above the base
    segment = pr * (int(block.max()) + 2) + block
    low = torch.full((int(segment.max()) + 1,), 99, dtype=torch.long, device=x.device).scatter_reduce_(0, segment[first], merged[group[first]], 'amin')
    new_bucket = (merged[group] - low[segment].clamp(max=0)).clamp(0, sl.INTENSITY - 1)
    token[pr[first], pc[first] + 2] = (sl.INTENSITY0 + new_bucket[first]).to(x.dtype)
    gone = ~first
    for back in range(3):
        lost[pr[gone], pc[gone] + back] = True
    return token, lost


def bin_tokens(x, n, s, table):
    """(x, n, s) of a padded batch of scheme-1 token rows with every m/z value on the grid of its block's instrument class
    (`table` from `parse`). n, s: lengths and starts as the trainer holds them; rows only shrink (merged peaks)."""
    import torch
    token, lost = _bin(x, n, s, table)
    if not lost.any():
        return token, n, s
    column = torch.arange(x.shape[1], device=x.device)[None]
    order = torch.argsort(lost.to(torch.int8), dim=1, stable=True)
    token = torch.gather(token, 1, order)
    n_new = n - lost.sum(1)
    token = torch.where(column < n_new[:, None], token, torch.full_like(token, sl.PAD))
    return token, n_new, s - (lost & (column < s[:, None])).sum(1)


def bin_rows(rows, table, device='cpu'):
    """[(tokens, start)] -> ([(tokens as int64 numpy, start)], removed) through the trainer's own function; removed(i, p) is
    how many of row i's tokens before position p were merged away (to move a shared-prefix length with the row)."""
    import numpy as np
    import torch
    if not rows:
        return [], (lambda i, p: 0)
    n = torch.tensor([len(t) for t, _ in rows])
    s = torch.tensor([int(st) for _, st in rows])
    x = torch.full((len(rows), int(n.max())), sl.PAD, dtype=torch.long)
    for i, (t, _) in enumerate(rows):
        x[i, :len(t)] = torch.as_tensor(np.asarray(t, np.int64))
    token, lost = _bin(x.to(device), n.to(device), s.to(device), table)
    token, lost = token.cpu(), lost.cpu()
    out, gone = [], []
    for i in range(len(rows)):
        keep = ~lost[i, :int(n[i])]
        out.append((token[i, :int(n[i])][keep].numpy().copy(), int(s[i]) - int(lost[i, :int(s[i])].sum())))
        gone.append(np.cumsum(np.concatenate([[0], lost[i, :int(n[i])].numpy().astype(np.int64)])))
    return out, (lambda i, p: int(gone[i][min(int(p), len(gone[i]) - 1)]))


def bin_prefixes(prefixes, table, device='cpu'):
    """Writing prefixes (everything a query supplies; the start is the end) on the grid."""
    rows, _ = bin_rows([(p, len(p)) for p in prefixes], table, device)
    return [t.tolist() for t, _ in rows]
