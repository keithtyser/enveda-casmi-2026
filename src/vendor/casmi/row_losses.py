"""Per-row training losses by token class, recorded by the trainer as it fits, and the rows that stand out
(owner, 2026-11-17: "lets also start flagging everything that gets a high perplexity, for quality review", then
"we can have the active trainers just record that", "just flag ones that stand out as it trains", "so we can go back
later"). Nothing is changed or removed: this is a review queue.

Token classes (`token_classes`), per position of a row, by token value and the section it stands in:

    structure   SMILES characters (scheme 1: characters after the formula bar, or of a structure without a head;
                scheme 2: everything after SMILES)
    formula     the formula head: element letters and counts up to and including the bar (scheme 2: after FORM)
    peak_mz     the m/z numbers of peaks (whole and thousandths; scheme 2: whole and ten-thousandths)
    intensity   intensity buckets (scheme 2 record rows: their intensity levels too)
    mass        the numbers right after SEP (scheme 1) or ACQ / MASS (scheme 2): neutral mass, precursor m/z,
                measured mass
    labels      adduct, instrument and energy tokens (scheme 2: polarity and charge too)
    other       controls (BOS, SEP, PK, EOS, UNK ...), markers and anything else

plus `scored`: the row's scored part (loss weight 1: the peaks of a structure-to-spectrum row, the structure of a
writing row), whatever classes it holds. Scheme-1 auxiliary layouts (question, held-peak, peak-formula, inventory
and spectrum-to-spectrum rows) are classed by the same token rules, so their per-class split is approximate there
(a held peak list after SEP counts as peak_mz, a question's numbers as peak_mz or mass); `scored` is exact in
every layout.

The log (`RowLog`, one folder per run, `<run>/rowloss/`): for every fitted row of every update, the update, the
rate share, the row set, the row (for a view stream the molecule and visit; `Views.chosen` gives its source rows)
and the mean loss of each stored class, written as one compressed .npz per evaluation interval
(rows-<first>-<last>.npz). Means are stored as one byte each on a log scale (`quantize`: 0 = no token of the class,
else ln(mean) = (q - 1) / 16 - 9.2: 6% steps from 1e-4 to 800 nats); with counts=True also the token count of each
class (uint16; counts are a function of the row, so they can be recomputed from the rows). Raw chunks are kept for
`keep_days` (7) and then deleted (logged in pruned.log). Kept permanently: flags.tsv (the rows that stood out) and
summary.jsonl (per chunk and row set: rows, flagged rows, median and spread of every class).

Standing out (`stand_out`): within one row set and one evaluation interval (the same weights and the same point of
the rate cycle), a row's class mean is compared with the other rows' on a log scale: robust z = (ln m - median) /
(1.4826 MAD), with the last intervals of that row set pooled in (at most `ref_chunks`) when the interval holds too
few rows. A row is flagged for a class when z >= `z` and its mean is at least `excess` nats a token above the
median, with at least MIN_TOKENS tokens of the class. The thresholds are in every chunk's metadata; the raw log lets
the flags be recomputed with others.

Restarts: a chunk is written as .part before the checkpoint is saved and made final after it, with its flags; a
restart from update S moves every chunk past S (and their flags) to superseded-<time>/ and finishes a .part that
ends at S. So every update up to the checkpoint is logged once, without gaps or duplicates.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

CLASSES = ('scored', 'structure', 'formula', 'peak_mz', 'intensity', 'mass', 'labels', 'other')
STORED = 7                                                       # 'other' is not written to the log
MIN_TOKENS = (2, 3, 2, 4, 2, 2, 1)                               # a class is judged on a row only with this many tokens
Q_BASE, Q_STEP = -9.2, 16.


def quantize(means, counts):
    """uint8 codes of class means: 0 where the class has no token, else 1 + round(16 (ln m + 9.2)) in 1..255."""
    m = np.asarray(means, np.float64)
    q = np.clip(np.round(Q_STEP * (np.log(np.maximum(m, 1e-12)) - Q_BASE)) + 1, 1, 255)
    return np.where(np.asarray(counts) > 0, q, 0).astype(np.uint8)


def dequantize(q):
    """Class means of `quantize` codes (NaN where the class had no token)."""
    q = np.asarray(q, np.float64)
    return np.where(q > 0, np.exp((q - 1) / Q_STEP + Q_BASE), np.nan)


# --------------------------------------------------------------------------------------------- token classes
def _hits(tok, markers):
    hit = tok == markers[0]
    for m in markers[1:]:
        hit = hit | (tok == m)
    return hit


def _last_marker(tok, markers):
    """Per position, the value of the last marker token at or before it (0 where none)."""
    import torch
    column = torch.arange(tok.shape[1], device=tok.device)[None].expand_as(tok)
    where = torch.where(_hits(tok, markers), column, torch.full_like(column, -1)).cummax(1).values
    return torch.where(where >= 0, torch.gather(tok, 1, where.clamp(min=0)), torch.zeros_like(tok))


def _next_marker(tok, markers):
    """Per position, the value of the first marker token strictly after it (0 where none)."""
    import torch
    width = tok.shape[1]
    column = torch.arange(width, device=tok.device)[None].expand_as(tok)
    at = torch.where(_hits(tok, markers), column, torch.full_like(column, width)).flip(1).cummin(1).values.flip(1)
    after = torch.cat([at[:, 1:], torch.full_like(at[:, :1], width)], 1)
    return torch.where(after < width, torch.gather(tok, 1, after.clamp(max=width - 1)), torch.zeros_like(tok))


def token_classes(x, scheme=1):
    """Class index (1 structure .. 7 other, as CLASSES; 0 padding) of every token of a batch of rows x [rows, width]."""
    import torch
    if scheme == 2:
        return _classes2(x)
    from casmi import spectrum_likelihood as sl
    tok = x & sl.TOKEN_MASK
    bar = sl.BYTE0 + ord('|') - 32
    byte = (tok >= sl.BYTE0) & (tok < sl.BYTE0 + sl.BYTES)
    letter = ((tok >= sl.BYTE0 + ord('A') - 32) & (tok <= sl.BYTE0 + ord('Z') - 32)) | ((tok >= sl.BYTE0 + ord('a') - 32) & (tok <= sl.BYTE0 + ord('z') - 32))
    whole = (tok >= sl.WHOLE0) & (tok < sl.WHOLE0 + sl.WHOLE)
    number = whole | ((tok >= sl.MILLI0) & (tok < sl.MILLI0 + sl.MILLI)) | (tok >= sl.FINE0)
    intensity = (tok >= sl.INTENSITY0) & (tok < sl.INTENSITY0 + sl.INTENSITY)
    label = (tok >= sl.ENERGY0) & (tok < sl.INSTRUMENT0 + sl.INSTRUMENTS)
    in_peaks = _last_marker(tok, (sl.BOS, sl.SEP, sl.PK, bar)) == sl.PK
    bar_next = _next_marker(tok, (sl.SEP, sl.PK, sl.EOS, bar)) == bar
    prev_letter = torch.cat([torch.zeros_like(letter[:, :1]), letter[:, :-1]], 1)
    column = torch.arange(tok.shape[1], device=tok.device)[None].expand_as(tok)
    since_sep = column - torch.where(tok == sl.SEP, column, torch.full_like(column, -10)).cummax(1).values
    head_number = number & ~in_peaks & (since_sep >= 1) & (since_sep <= 4)     # SEP <mass pair> or SEP UNK UNK <precursor pair>
    count = whole & prev_letter & ~in_peaks                      # a formula count follows its element letter
    formula = ((tok == bar) | (letter & bar_next) | count) & ~in_peaks
    structure = byte & ~formula & ~in_peaks
    out = torch.full_like(tok, 7)
    out = torch.where(number & ~head_number & ~count, torch.full_like(out, 3), out)
    out = torch.where(head_number, torch.full_like(out, 5), out)
    out = torch.where(structure, torch.full_like(out, 1), out)
    out = torch.where(formula, torch.full_like(out, 2), out)
    out = torch.where(intensity, torch.full_like(out, 4), out)
    out = torch.where(label, torch.full_like(out, 6), out)
    return torch.where(tok == sl.PAD, torch.zeros_like(out), out)


def _classes2(x):
    import torch
    from casmi import tokens2 as t2
    tok = x
    last = _last_marker(tok, (t2.BOS, t2.S2P, t2.P2S, t2.FORM, t2.SEP, t2.SMILES, t2.MASS, t2.ACQ, t2.PK, t2.EOS))
    control = tok < t2.CONTROLS
    whole = (tok >= t2.WHOLE0) & (tok < t2.WHOLE0 + t2.WHOLE)
    number = whole | ((tok >= t2.FRAC0) & (tok < t2.FRAC0 + t2.FRAC))
    before = torch.cat([torch.zeros_like(tok[:, :1]), tok[:, :-1]], 1)
    twice = torch.cat([torch.zeros_like(tok[:, :2]), tok[:, :-2]], 1)
    lead = torch.where(whole, before, twice)                     # the token before a number's pair (as tokens2.roles)
    head_number = number & ((lead == t2.ACQ) | (lead == t2.MASS))
    level0 = t2.VOCAB + 2                                        # casmi.record2's 32 intensity levels (after REC, CNT)
    intensity = ((tok >= t2.INTENSITY0) & (tok < t2.INTENSITY0 + t2.INTENSITY)) | ((tok >= level0) & (tok < level0 + 32))
    label = (tok >= t2.ENERGY0) & (tok < t2.CHARGE0 + t2.CHARGES)
    out = torch.full_like(tok, 7)
    out = torch.where(number & (last == t2.PK), torch.full_like(out, 3), out)
    out = torch.where(head_number, torch.full_like(out, 5), out)
    out = torch.where(~control & (last == t2.SMILES), torch.full_like(out, 1), out)
    out = torch.where(~control & (last == t2.FORM), torch.full_like(out, 2), out)
    out = torch.where(intensity, torch.full_like(out, 4), out)
    out = torch.where(label, torch.full_like(out, 6), out)
    return torch.where(tok == t2.PAD, torch.zeros_like(out), out)


def row_sums(nll, weight, x, scheme=1):
    """(sums, counts) [rows, 8] float32 / int32 of the per-position loss `nll` [rows, width - 1] (the loss of
    predicting x[:, 1:]) by CLASSES: column 0 the scored part (weight 1), 1..7 the token classes over every position
    with a weight above 0 (prefix and scored). A view of the trainer's own loss: nothing is recomputed."""
    import torch
    cls = token_classes(x, scheme)[:, 1:]
    valid = weight > 0
    nll = nll.detach().float()
    hot = torch.nn.functional.one_hot(torch.where(valid, cls, torch.zeros_like(cls)), 8).float()     # [rows, width - 1, 8]; 0 = no weight
    hot[..., 0] = (weight == 1).float()                          # column 0: the scored positions
    sums = torch.einsum('rw,rwc->rc', nll, hot)
    counts = hot.sum(1).int()
    return sums, counts


# --------------------------------------------------------------------------------------------- standing out
def stand_out(means, counts, groups, *, z=5., excess=.5, reference=None, least=100):
    """Flags of rows that stand out within their group. means, counts: [rows, k] (class means, token counts; k <=
    STORED, in CLASSES order); groups: [rows] group id (the row set). reference: {group: [per class: [arrays of log
    means of earlier rows]]} pooled in where a group has fewer than `least` judged rows of a class. Returns
    (zs [rows, k] float32, NaN where not judged; flagged [rows, k] bool; stats {group: {class: [rows judged,
    median mean, spread of logs]}})."""
    means, counts, groups = np.asarray(means, np.float64), np.asarray(counts), np.asarray(groups)
    zs = np.full(means.shape, np.nan, np.float32)
    flagged = np.zeros(means.shape, bool)
    stats = {}
    logs = np.log(np.maximum(means, 1e-4))
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        stats[int(g)] = {}
        earlier = (reference or {}).get(int(g))
        for c in range(means.shape[1]):
            judged = rows[counts[rows, c] >= MIN_TOKENS[c]]
            values = logs[judged, c]
            pool = values
            if earlier is not None and len(values) < least and earlier[c]:
                pool = np.concatenate([values] + list(earlier[c]))
            if not len(values) or len(pool) < 20:
                continue
            middle = float(np.median(pool))
            spread = max(1.4826 * float(np.median(np.abs(pool - middle))), .05)
            score = (values - middle) / spread
            zs[judged, c] = score
            flagged[judged, c] = (score >= z) & (means[judged, c] - math.exp(middle) >= excess)
            stats[int(g)][CLASSES[c]] = [int(len(values)), round(math.exp(middle), 5), round(spread, 4)]
    return zs, flagged, stats


# --------------------------------------------------------------------------------------------- the log
class RowLog:
    """The trainer's per-row log in `folder`. streams: [dict(name=..., kind='main'|'stream'|'view', path=...)] in the
    trainer's id order (0 = the main rows). resolvers: {stream id: f(molecule, visit) -> [source rows]} for view
    streams, used for flagged rows only."""

    FLAG_COLUMNS = (['chunk_last', 'update', 'rate', 'stream', 'stream_name', 'row', 'visit', 'source_rows', 'flagged']
                    + [f'{c}_{k}' for c in CLASSES[:STORED] for k in ('mean', 'tokens', 'z')])

    def __init__(self, folder, streams, *, scheme=1, counts=False, z=5., excess=.5, keep_days=7., ref_chunks=5, resolvers=None, meta=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.streams, self.scheme, self.counts = list(streams), int(scheme), bool(counts)
        self.z, self.excess, self.keep_days, self.ref_chunks = float(z), float(excess), float(keep_days), int(ref_chunks)
        self.resolvers = dict(resolvers or {})
        self.meta = dict(meta or {})
        self.view_ids = sorted(k for k, s in enumerate(self.streams) if s.get('kind') == 'view')
        self.reference = {}                                      # stream -> [per class: [arrays of log means of the last intervals]]
        self.summary = None
        self._reset()
        (self.folder / 'streams.json').write_text(json.dumps(self.streams, indent=1))

    def _reset(self):
        self.first = None
        self.batches = []                                        # (update, rate share, stream, rows)
        self.ids, self.visits, self.sums, self.cnts = [], [], [], []

    # ------------------------------------------------------------------ during training
    def add(self, update, rate, stream, rows, nll, weight, x, visits=None):
        """One fitted batch of update `update`: `rows` its row indices (a view stream: molecules, with `visits`),
        nll / weight / x the trainer's per-position loss, weights and tokens of that batch. Stays on the device."""
        sums, counts = row_sums(nll, weight, x, self.scheme)
        rows = np.asarray(rows, np.int64)
        if self.first is None:
            self.first = int(update)
        self.batches.append((int(update), float(rate), int(stream), len(rows)))
        self.ids.append(rows.astype(np.uint32))
        if stream in self.view_ids:
            self.visits.append(np.asarray(visits, np.int64).astype(np.uint32))
        self.sums.append(sums)
        self.cnts.append(counts)

    def _arrays(self):
        import torch
        if not self.sums:
            return np.zeros((0, 8), np.float32), np.zeros((0, 8), np.int64)
        return torch.cat(self.sums).cpu().numpy(), torch.cat(self.cnts).cpu().numpy().astype(np.int64)

    def write_part(self, last):
        """Write the interval ending at update `last` as rows-<first>-<last>.npz.part with its flags (before the
        checkpoint of `last` is saved). Returns its summary."""
        started = time.time()
        sums, counts = self._arrays()
        means = sums / np.maximum(counts, 1)
        batch = np.asarray(self.batches, np.float64).reshape(-1, 4)
        n = batch[:, 3].astype(np.int64)
        stream = np.repeat(batch[:, 2].astype(np.int64), n)
        update = np.repeat(batch[:, 0].astype(np.int64), n)
        rate = np.repeat(batch[:, 1], n)
        ids = np.concatenate(self.ids) if self.ids else np.zeros(0, np.uint32)
        visits = np.concatenate(self.visits) if self.visits else np.zeros(0, np.uint32)
        is_view = np.isin(stream, self.view_ids)
        visit = np.full(len(ids), -1, np.int64)
        visit[is_view] = visits
        zs, flagged, stats = stand_out(means[:, :STORED], counts[:, :STORED], stream, z=self.z, excess=self.excess, reference=self.reference)
        for g in np.unique(stream):                              # this interval's log means, for the next intervals of a small row set
            rows = np.flatnonzero(stream == g)
            per = self.reference.setdefault(int(g), [[] for _ in range(STORED)])
            for c in range(STORED):
                judged = rows[counts[rows, c] >= MIN_TOKENS[c]]
                values = np.log(np.maximum(means[judged, c], 1e-4))
                if len(values) > 20000:
                    values = values[np.random.default_rng(int(last) + c).choice(len(values), 20000, replace=False)]
                per[c].append(values)
                del per[c][:-self.ref_chunks]
        any_flag = flagged.any(1)
        lines = []
        for r in np.flatnonzero(any_flag):
            s = int(stream[r])
            source = ''
            if s in self.resolvers:
                try:
                    source = ','.join(str(int(v)) for v in self.resolvers[s](int(ids[r]), int(visit[r])))
                except Exception as error:                       # a flag is never lost to a resolver
                    source = f'?{type(error).__name__}'
            cells = [str(int(last)), str(int(update[r])), f'{rate[r]:.4f}', str(s), self.streams[s]['name'] if s < len(self.streams) else '?',
                     str(int(ids[r])), str(int(visit[r])) if visit[r] >= 0 else '', source, '+'.join(CLASSES[c] for c in range(STORED) if flagged[r, c])]
            for c in range(STORED):
                cells += [f'{means[r, c]:.4f}' if counts[r, c] else '', str(int(counts[r, c])), '' if np.isnan(zs[r, c]) else f'{zs[r, c]:.2f}']
            lines.append('\t'.join(cells))
        first = self.first if self.first is not None else int(last) + 1
        arrays = dict(batch_update=batch[:, 0].astype(np.uint32), batch_rate=batch[:, 1].astype(np.float32), batch_stream=batch[:, 2].astype(np.uint8),
                      batch_rows=n.astype(np.uint32), row=ids, visit=visits, means=quantize(means[:, :STORED], counts[:, :STORED]),
                      flag_rows=np.flatnonzero(any_flag).astype(np.uint32), flag_classes=np.packbits(flagged[any_flag], axis=1, bitorder='little').ravel(),
                      flag_z=np.nan_to_num(zs[any_flag], nan=-99.).astype(np.float16))
        if self.counts:
            arrays['counts'] = np.minimum(counts[:, :STORED], 65535).astype(np.uint16)
        meta = dict(first=int(first), last=int(last), rows=int(len(ids)), batches=int(len(batch)), classes=list(CLASSES[:STORED]), counts=self.counts,
                    quantized=dict(base=Q_BASE, step=Q_STEP, zero='no token of the class'), z=self.z, excess=self.excess, min_tokens=list(MIN_TOKENS),
                    ref_chunks=self.ref_chunks, scheme=self.scheme, streams=[s['name'] for s in self.streams], views=self.view_ids,
                    flagged=int(any_flag.sum()), written=time.strftime('%Y-%m-%dT%H:%M:%S'), **self.meta)
        part = self.folder / f'rows-{first:09d}-{int(last):09d}.npz.part'
        with open(part, 'wb') as f:
            np.savez_compressed(f, meta=np.asarray(json.dumps(meta)), flag_lines=np.asarray('\n'.join(lines)), **arrays)
        names = lambda g: self.streams[g]['name'] if g < len(self.streams) else str(g)
        self.summary = dict(first=int(first), last=int(last), rows=int(len(ids)), flagged=int(any_flag.sum()), bytes=int(part.stat().st_size),
                            seconds=round(time.time() - started, 2),
                            streams={names(int(g)): dict(rows=int((stream == g).sum()), flagged=int(any_flag[stream == g].sum()), classes=stats.get(int(g), {}))
                                     for g in np.unique(stream)})
        self._reset()
        return self.summary

    def commit(self, last):
        """After the checkpoint of `last` is saved: the chunk's flags go into flags.tsv, its summary into summary.jsonl,
        the chunk becomes final and chunks older than keep_days go."""
        parts = list(self.folder.glob(f'rows-*-{int(last):09d}.npz.part'))
        if not parts:
            return None
        self._finish(parts[0])
        self.prune()
        return self.summary

    def _finish(self, part):
        with np.load(part) as z:
            text = str(z['flag_lines'])
            meta = json.loads(str(z['meta']))
        last = int(meta['last'])
        flags = self.folder / 'flags.tsv'
        kept = self._flag_lines(lambda chunk: chunk != last)  # finishing twice (a restart at this update) keeps one copy
        with open(flags.with_name('flags.tsv.tmp'), 'w') as f:
            f.write('\t'.join(self.FLAG_COLUMNS) + '\n')
            f.writelines(line + '\n' for line in kept)
            if text:
                f.write(text + '\n')
        flags.with_name('flags.tsv.tmp').replace(flags)
        summary = self.summary if self.summary is not None and self.summary.get('last') == last else dict(first=meta['first'], last=last, rows=meta['rows'], flagged=meta['flagged'])
        done = {json.loads(line).get('last') for line in open(self.folder / 'summary.jsonl')} if (self.folder / 'summary.jsonl').exists() else set()
        if last not in done:
            with open(self.folder / 'summary.jsonl', 'a') as f:
                f.write(json.dumps(summary) + '\n')
        part.replace(part.with_name(part.name[:-len('.part')]))

    def _flag_lines(self, keep):
        flags = self.folder / 'flags.tsv'
        if not flags.exists():
            return []
        out = []
        with open(flags) as f:
            next(f, None)
            for line in f:
                line = line.rstrip('\n')
                cells = line.split('\t')
                if len(cells) == len(self.FLAG_COLUMNS) and cells[0].isdigit() and keep(int(cells[0])):
                    out.append(line)                             # a line cut by a crash has fewer cells and is dropped
        return out

    # ------------------------------------------------------------------ restarts and retention
    def resume(self, step):
        """The run continues after update `step`: chunks that end past it (and their flags and summary lines) move to
        superseded-<time>/; a .part that ends at `step` (its checkpoint was saved) is finished; every other .part goes
        too. Returns what was moved and finished."""
        moved, finished, later = [], [], []
        for path in sorted(self.folder.glob('rows-*.npz*')):
            last = int(path.name.split('-')[2].split('.')[0])
            if last > step or (path.name.endswith('.part') and last != step):
                later.append(path)
            elif path.name.endswith('.part'):
                self._finish(path)
                finished.append(path.name)
        late_flags = self._flag_lines(lambda chunk: chunk > step)
        summary = self.folder / 'summary.jsonl'
        lines = [line for line in open(summary)] if summary.exists() else []
        late_summary = [line for line in lines if (json.loads(line).get('last') or 0) > step]
        if later or late_flags or late_summary:
            away = self.folder / f'superseded-{time.strftime("%Y%m%d-%H%M%S")}'
            away.mkdir(exist_ok=True)
            for path in later:
                path.replace(away / path.name)
                moved.append(path.name)
            if late_flags:
                (away / 'flags.tsv').write_text('\t'.join(self.FLAG_COLUMNS) + '\n' + ''.join(line + '\n' for line in late_flags))
            kept = self._flag_lines(lambda chunk: chunk <= step)
            flags = self.folder / 'flags.tsv'
            with open(flags.with_name('flags.tsv.tmp'), 'w') as f:
                f.write('\t'.join(self.FLAG_COLUMNS) + '\n')
                f.writelines(line + '\n' for line in kept)
            flags.with_name('flags.tsv.tmp').replace(flags)
            if late_summary:
                (away / 'summary.jsonl').write_text(''.join(late_summary))
                summary.with_name('summary.jsonl.tmp').write_text(''.join(line for line in lines if line not in late_summary))
                summary.with_name('summary.jsonl.tmp').replace(summary)
        with open(self.folder / 'events.log', 'a') as f:
            f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), event='resume', step=int(step), moved=moved, finished=finished)) + '\n')
        self._reset()
        return dict(moved=moved, finished=finished)

    def prune(self, now=None):
        """Delete raw chunks older than keep_days (by modification time); each deletion is logged in pruned.log.
        flags.tsv and summary.jsonl are never pruned."""
        if not self.keep_days or self.keep_days <= 0:
            return []
        now = time.time() if now is None else now
        gone = []
        for path in sorted(self.folder.glob('rows-*.npz')):
            age = now - path.stat().st_mtime
            if age > 86400. * self.keep_days:
                size = path.stat().st_size
                path.unlink()
                gone.append(path.name)
                with open(self.folder / 'pruned.log', 'a') as f:
                    f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), removed=path.name, bytes=size, age_days=round(age / 86400., 2))) + '\n')
        return gone


def read_chunk(path):
    """(meta, per-row dict) of one chunk: update, rate, stream, row (a view stream: the molecule), visit (-1 for rows
    of other streams), means [rows, STORED] (dequantized; NaN where the class had no token), counts or None, and the
    chunk's flagged rows with their classes [rows, STORED] bool and z values."""
    with np.load(path) as z:
        meta = json.loads(str(z['meta']))
        n = z['batch_rows'].astype(np.int64)
        stream = np.repeat(z['batch_stream'].astype(np.int64), n)
        visit = np.full(len(stream), -1, np.int64)
        visit[np.isin(stream, meta.get('views', []))] = z['visit'].astype(np.int64)
        flag_rows = z['flag_rows'].astype(np.int64)
        classes = np.unpackbits(z['flag_classes'].reshape(len(flag_rows), -1), axis=1, bitorder='little')[:, :STORED].astype(bool) if len(flag_rows) else np.zeros((0, STORED), bool)
        out = dict(update=np.repeat(z['batch_update'].astype(np.int64), n), rate=np.repeat(z['batch_rate'].astype(np.float64), n), stream=stream,
                   row=z['row'].astype(np.int64), visit=visit, means=dequantize(z['means']), counts=z['counts'].astype(np.int64) if 'counts' in z.files else None,
                   flag_rows=flag_rows, flag_classes=classes, flag_z=z['flag_z'].astype(np.float32))
    return meta, out
