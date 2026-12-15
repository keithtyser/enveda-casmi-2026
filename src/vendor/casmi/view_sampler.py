"""Views of the paired molecules made anew at every visit, instead of rows built once and replayed (S250).

A row set of spectrum-first rows (casmi.spectrum_likelihood.encode3, one acquisition a row, with `owners`) is the
material; a view is a training row cut and joined from it when it is needed, as casmi.joint_rows does at build time:
nothing is re-encoded. Asked for by the owner on 2026-11-13 ("other things that might help regularize or prevent silly
overfitting"); the design is the one both review lists of that day converge on.

  molecule balance   a pass draws the molecule first (every molecule of a stratum equally often, the strata keeping the
                     shares they have when rows are drawn uniformly), then its acquisition(s); without it the draw is
                     by row, as today.
  fresh partners     a joint view's acquisitions are chosen at the visit: half the visits a random subset of 2 to
                     `acquisitions`, half the reader's choice (joint_rows.acquisition_order 'polar'), when adduct names
                     are given. A set that does not fit the context loses whole acquisitions before it is ordered, so a
                     view is never a truncated set.
  balanced slots     the chosen set is presented rotated by the visit number, so over visits every acquisition stands
                     in every place; the measured mass (the row's tail) is always the set's first acquisition in its
                     canonical order, so two rotations of one set hold the same tokens, mass and length.
  tail coverage      a block of more than `peaks` stored peaks keeps its `protect` strongest and takes the other
                     `peaks - protect` one from each mass stratum of the rest, walking a shuffled queue that is used up
                     before it is reshuffled (protect=None: the strongest `peaks`, as joint_rows.strongest).
  mask, order        switches for whole-peak masking and for the order of whole peak triples; both change what the
                     prefix says in ways that must not be fitted, so they need the stream's prefix weight to be 0.
  spelling           with a bank (tools/build_spelling_bank.py, S257) the answer of a fitted view is one of its
                     molecule's stored spellings, chosen by the visit, with the bank's marker after the peaks; a share
                     of the visits (1 - bank_share) keeps the canonical text and no marker. A spelling that would not
                     fit the context gives way to the next of the bank, then to the canonical text. Held-out views
                     keep the canonical text. No RDKit call: the bank holds tokens.

Everything a view depends on is the seed, the options and `state()` (a cursor per stratum and a use count per row):
restoring the state a pass began with gives the same views again. `drop_block_labels` is the label dropout that
reaches every block of a joint row (the trainer's own reaches the first block only).

All-spectra views (kind 'all', long10, S283; owner 2026-11-16 23:40 EST: "all spectra at once ... on 50% of rows, and
compacted other 50%"): up to `acquisitions` (9) acquisitions of a molecule with two or more, half the visits the first
nine in the reader's order (joint_rows.acquisition_order 'polar', the order of write_structures.py --joint all
--joint-order polar), half a random nine in a random order (all of them when it has nine or fewer); the measured mass
is the first shown block's. Each view is FULL or COMPACT (`full_share` of the visits FULL), built by
joint_rows.join_all, the function the reader calls, so a reading prefix is a fitted prefix token for token. No tail
coverage (the strongest peaks, as the reader), no rotation, no mask or redrawn order.

NP weighting (`np_flags`, `np_share`; also in balanced_rows): with molecule balance, the molecules fall in two groups,
natural-product-like or not (tools/np_labels.py, one flag an owner); the NP group gets `np_share` of the draws and every
molecule of a group is drawn equally often. It replaces the instrument strata. A flag is for sampling only, never an
identity.
"""
import numpy as np

from casmi import joint_rows
from casmi import spectrum_likelihood as sl

KINDS = ('single', 'joint', 'all')
ORDERS = ('ascending', 'redraw')
_M = np.uint64(0xFFFFFFFFFFFFFFFF)


def hashed(*parts):
    """A 64-bit hash of integers or integer arrays (broadcast together): counter-based randomness with no state."""
    with np.errstate(over='ignore'):
        h = np.uint64(0x9E3779B97F4A7C15)
        for part in parts:
            h = (h ^ np.asarray(part).astype(np.uint64)) * np.uint64(0xBF58476D1CE4E5B9) & _M
            h = (h ^ (h >> np.uint64(31))) * np.uint64(0x94D049BB133111EB) & _M
            h = h ^ (h >> np.uint64(29))
    return h


class Cycle:
    """Draws items so that every item of a group comes equally often (each group is walked through in a shuffled order
    that is used up before it is reshuffled) and every group gets its share of a draw. State: one cursor a group."""

    def __init__(self, groups, shares, seed):
        self.groups = [np.asarray(g) for g in groups]
        shares = np.asarray(shares, np.float64)
        self.shares, self.seed, self.cursor = shares / shares.sum(), int(seed), np.zeros(len(groups), np.int64)

    def draw(self, count):
        """(items, visit number of each: how many times the group had been walked through before, group of each)."""
        exact = self.shares * count
        take = np.floor(exact).astype(np.int64)
        for g in np.argsort(-(exact - take), kind='stable')[:count - int(take.sum())]:      # largest remainders
            take[g] += 1
        items, visits, groups = [], [], []
        for g, (members, n) in enumerate(zip(self.groups, take)):
            at = self.cursor[g] + np.arange(n)
            turn, place = at // len(members), at % len(members)
            out = np.empty(n, members.dtype)
            for t in np.unique(turn):
                out[turn == t] = members[np.random.default_rng([self.seed, g, int(t)]).permutation(len(members))[place[turn == t]]]
            items.append(out); visits.append(turn); groups.append(np.full(n, g))
            self.cursor[g] += n
        mixed = np.random.default_rng([self.seed, 104729, int(self.cursor.sum())]).permutation(count)
        return np.concatenate(items)[mixed], np.concatenate(visits)[mixed], np.concatenate(groups)[mixed]


def gini(counts):
    """Inequality of exposure: 0 when every molecule is drawn equally often, towards 1 when few take all draws."""
    c = np.sort(np.asarray(counts, np.float64))
    return float((2 * np.arange(1, len(c) + 1) - len(c) - 1) @ c / (len(c) * c.sum())) if len(c) and c.sum() else 0.


def np_share_of(text):
    """'0.3' -> 0.3 (one NP group); '0.15/0.15' -> (0.15, 0.15): shares of levels 1, 2, ... of integer owner levels
    (tools/mine_isomer_families.py err-owners.npy: 1 NP-like, 2 error-prone classes)."""
    if isinstance(text, (tuple, list)):
        return tuple(float(x) for x in text)
    text = str(text)
    return tuple(float(x) for x in text.split('/')) if '/' in text else float(text)


def np_groups(molecules, np_flags, np_share):
    """(groups, shares) of molecule balance under NP weighting: [molecules not flagged, molecules flagged] (an owner past
    the end of `np_flags` is not flagged) and [1 - np_share, np_share]. With a tuple of shares (s1, ..., sL), the flags
    are integer levels 0..L by owner: [level 0, level 1, ..., level L] and [1 - sum, s1, ..., sL] (isomer-family work,
    2026-11-17: error-prone classes as level 2 inside the NP share)."""
    if isinstance(np_share, (tuple, list)):
        levels, molecules = np.asarray(np_flags, np.int64), np.asarray(molecules)
        shares = [float(s) for s in np_share]
        if not all(s > 0 for s in shares) or not sum(shares) < 1:
            raise ValueError('level shares are each above 0 and sum below 1')
        level = np.zeros(len(molecules), np.int64)
        inside = molecules < len(levels)
        level[inside] = levels[molecules[inside]]
        if level.min() < 0 or level.max() > len(shares):
            raise ValueError(f'owner levels run 0..{len(shares)} for {len(shares)} shares')
        groups = [np.flatnonzero(level == g) for g in range(len(shares) + 1)]
        if any(not len(g) for g in groups):
            raise ValueError('every level needs molecules')
        return groups, [1. - sum(shares)] + shares
    flags, molecules = np.asarray(np_flags, bool), np.asarray(molecules)
    if not 0 < float(np_share) < 1:
        raise ValueError('np_share is the share of draws that go to NP-like molecules: between 0 and 1')
    flag = np.zeros(len(molecules), bool)
    inside = molecules < len(flags)
    flag[inside] = flags[molecules[inside]]
    if flag.all() or not flag.any():
        raise ValueError('NP weighting needs NP-like and other molecules')
    return [np.flatnonzero(~flag), np.flatnonzero(flag)], [1. - float(np_share), float(np_share)]


def balanced_rows(owners, rows, count, cursor, seed, strata=None, np_flags=None, np_share=None):
    """`count` of `rows` (indices into a row set) for one pass, molecule first: every molecule of a stratum equally
    often, its rows in turn. `cursor`: draws made in earlier passes (pass number x count keeps it stateless). `strata`:
    a label a row; the strata keep the shares their rows have. `np_flags` (a flag an owner) and `np_share`: the strata
    are NP-like or not instead, the NP-like molecules taking `np_share` of the draws (`strata` is then not read)."""
    rows = np.asarray(rows)
    order = rows[np.argsort(owners[rows], kind='stable')]
    first = np.flatnonzero(np.r_[True, np.diff(owners[order]) != 0])
    size = np.diff(np.r_[first, len(order)])
    if np_flags is not None:
        groups, shares = np_groups(owners[order[first]], np_flags, np_share)
        cycle = Cycle(groups, shares, seed)
    else:
        label = np.zeros(len(first), np.int64) if strata is None else np.unique(np.asarray(strata)[order[first]], return_inverse=True)[1]
        groups = [np.flatnonzero(label == g) for g in range(int(label.max()) + 1)]
        cycle = Cycle(groups, [size[g].sum() for g in groups], seed)
    share = cycle.shares * cursor
    cycle.cursor[:] = np.round(share).astype(np.int64)
    molecule, visit, _ = cycle.draw(count)
    k = size[molecule]
    turn, place = visit // k, visit % k
    out = np.empty(count, rows.dtype)
    for n in np.unique(k):                                       # molecules with n rows: the row at this place of this turn's shuffle
        at = np.flatnonzero(k == n)
        keys = hashed(seed, order[first[molecule[at]][:, None] + np.arange(n)[None]], turn[at][:, None])
        out[at] = np.take_along_axis(order[first[molecule[at]][:, None] + np.arange(n)[None]], np.argsort(keys, 1, kind='stable'), 1)[np.arange(len(at)), place[at]]
    return out


def cut(peaks, most, protect, used, seed, row):
    """The peak triples a block keeps. protect=None or few peaks: the `most` strongest (joint_rows.strongest). Else
    the `protect` strongest and one from each of `most - protect` mass strata of the rest, the `used`-th of a shuffled
    queue that is walked through before it is reshuffled. Ascending m/z as stored."""
    if protect is None or len(peaks) <= most:
        return joint_rows.strongest(peaks, most)
    by_strength = np.argsort(peaks[:, 2].astype(np.int64) & sl.TOKEN_MASK, kind='stable')
    rest = np.sort(by_strength[protect:])
    want = most - protect
    part = np.repeat(np.arange(want), [len(c) for c in np.array_split(rest, want)])
    longest = int(np.bincount(part).max())
    turn, place = divmod(int(used), longest)
    queue = rest[np.lexsort((hashed(seed, row, turn, rest), part))]                          # each stratum shuffled, strata in order
    begin = np.r_[0, np.cumsum(np.bincount(part, minlength=want))[:-1]]
    picked = queue[begin + place % np.bincount(part, minlength=want)]
    return peaks[np.sort(np.r_[by_strength[:protect], picked])]


class Views:
    """A sampler of views over one row set. `pass_rows(tokens)` gives the rows of a pass as (tokens, offsets, starts,
    rows that are fitted, rows that are held out): fresh views first, then the same held-out views every time."""

    def __init__(self, tokens, offsets, starts, owners, validation, *, kind='joint', seed=0, balance=True, acquisitions=3, peaks=48, protect=36,
                 policy_share=.5, adduct_names=None, context=654, mask=0., order='ascending', prefix_weight=None, bank=None, bank_most=0, bank_share=1., bank_marker='RND',
                 full_share=.5, compact_context=joint_rows.COMPACT_CONTEXT, np_flags=None, np_share=None, count_weights=None, excluded=None):
        if kind not in KINDS or order not in ORDERS:
            raise ValueError('kind is single, joint or all, order is ascending or redraw')
        if (mask or order != 'ascending') and prefix_weight != 0:
            raise ValueError('masked peaks and a redrawn peak order must not be fitted as targets: the stream needs prefix_weight 0 in its rows.json')
        if kind == 'all':                                        # the strongest peaks, as the reader: no tail coverage
            protect = None
            if mask or order != 'ascending':
                raise ValueError('all-spectra views are built by joint_rows.join_all as the reader builds them: no mask, no redrawn order')
            if not 0 <= full_share <= 1 or not joint_rows.ROOM + 1 + (sl.PREFIX2 + 3 * joint_rows.LEAST) * 2 <= compact_context <= context:
                raise ValueError('full_share is a share of the visits; compact_context must hold two acquisitions with a peak and the longest structure, and not exceed the context')
        if protect is not None and not 0 < protect < peaks:
            raise ValueError('protect counts the strongest peaks kept every time: between 1 and peaks - 1, or None')
        if np_flags is not None and not balance:
            raise ValueError('NP weighting is a weighting of molecule-first draws: it needs balance')
        self.tokens, self.offsets, self.starts, self.owners = tokens, np.asarray(offsets), np.asarray(starts, np.int64), np.asarray(owners)
        self.kind, self.seed, self.balance, self.acquisitions, self.peaks, self.protect = kind, int(seed), bool(balance), acquisitions, peaks, protect
        self.policy_share, self.names, self.context, self.mask, self.order = policy_share if adduct_names else 0., adduct_names, context, mask, order
        self.full_share, self.compact_context = float(full_share), int(compact_context)
        self.np_share = None if np_flags is None else np_share_of(np_share)
        self.count_weights = None                                # kind all, the random half: the number of acquisitions drawn from these weights (Fable, final review finding 6)
        if count_weights is not None:
            weights = {int(k): float(v) for k, v in dict(count_weights).items() if int(k) >= 2 and float(v) > 0}
            if kind != 'all' or not weights:
                raise ValueError('count_weights are weights of acquisition counts of 2 or more, for all-spectra views')
            self.count_weights = dict(sorted(weights.items()))
            self._counts = np.asarray(list(self.count_weights), np.int64)
            self._count_cut = np.cumsum(list(self.count_weights.values())) / sum(self.count_weights.values())
        self.pass_compact = None                                 # kind all: per fitted row of the last pass_rows, COMPACT (else FULL)
        self.pass_molecules = self.pass_visits = np.zeros(0, np.int64)     # per fitted row of the last pass_rows: what it was made from
        self.counts = dict(views=0, full=0, compact=0, acquisitions_offered=0, acquisitions_shown=0, views_with_acquisitions_dropped=0,
                           blocks=0, blocks_cut_below_full=0, peaks_full=0, peaks_kept=0)     # all-spectra views made (held-out views not counted)
        self.used = np.zeros(len(self.starts), np.uint16)        # times a row's tail queue has been drawn from
        self.bank = None
        if bank is not None:                                     # (owners, first, tokens, offsets) of bank.npz
            self.bank = dict(index={int(m): k for k, m in enumerate(np.asarray(bank[0]))}, first=np.asarray(bank[1]), tokens=bank[2], offsets=np.asarray(bank[3]))
            self.bank_most, self.bank_share, self.bank_marker = int(bank_most), float(bank_share), str(bank_marker)
            self._mark = np.asarray([sl.BYTE0 + ord(c) - 32 for c in self.bank_marker], np.int64)
        held = np.asarray(validation, bool)
        self.excluded = 0                                        # quarantined rows (rows.npz `excluded`): never in a view, fitted or held out
        rows = np.argsort(self.owners, kind='stable')
        if excluded is not None:
            excluded = np.asarray(excluded, bool)
            if excluded.shape != held.shape:
                raise ValueError('excluded is one flag per row')
            rows, self.excluded = rows[~excluded[rows]], int(excluded.sum())
        first = np.flatnonzero(np.r_[True, np.diff(self.owners[rows]) != 0])
        self.rows_of = {int(self.owners[g[0]]): g for g in np.split(rows, first[1:])} if len(rows) else {}
        molecule_held = {m: bool(held[g].any()) for m, g in self.rows_of.items()}     # a molecule with a held-out row is never fitted (a mixed one: Astra's final review, finding 4)
        least = 2 if kind in ('joint', 'all') else 1
        fit = np.asarray([m for m, g in self.rows_of.items() if not molecule_held[m] and len(g) >= least], np.int64)
        self.held_molecules = np.asarray([m for m, g in self.rows_of.items() if molecule_held[m] and len(g) >= least], np.int64)
        instrument = lambda m: int(self.tokens[self.offsets[self.rows_of[m][0]] + 7]) & int(sl.TOKEN_MASK)
        label = np.asarray([instrument(int(m)) for m in fit])
        self.strata = [int(x) for x in np.unique(label)]
        if np_flags is not None:                                 # NP-like or not, at the shares asked; every molecule of a group equally often
            index, shares = np_groups(fit, np_flags, self.np_share)
            groups = [fit[g] for g in index]
            self.strata = ['rest', 'np'] if len(index) == 2 else ['rest'] + [f'level{k}' for k in range(1, len(index))]
            self.np_molecules = int(sum(len(g) for g in index[1:]))
        elif self.balance:
            groups = [fit[label == x] for x in self.strata]
            shares = [sum(len(self.rows_of[int(m)]) for m in g) for g in groups]            # the share its rows have today
        else:                                                    # by row: one group of rows, the molecule is the row's owner
            groups, shares = [np.concatenate([self.rows_of[int(m)] for m in fit])], [1.]
        self.cycle = Cycle(groups, shares, self.seed)
        self.fit_molecules = fit
        self._held = self._build(self.held_molecules, np.zeros(len(self.held_molecules), np.int64), held=True)

    # ------------------------------------------------------------------ state
    def state(self):
        return dict(cursor=self.cycle.cursor.copy(), used=self.used.copy(), options=self.options())

    def load_state(self, state):
        if state['options'] != self.options():
            raise ValueError(f'the checkpoint drew its views with other options: {state["options"]} against {self.options()}')
        self.cycle.cursor[:], self.used[:] = state['cursor'], state['used']

    def options(self):
        return dict(kind=self.kind, seed=self.seed, balance=self.balance, acquisitions=self.acquisitions, peaks=self.peaks, protect=self.protect,
                    policy_share=self.policy_share, mask=self.mask, order=self.order, rows=int(len(self.starts)),
                    **(dict(spell=self.bank_most, spell_share=self.bank_share, spell_marker=self.bank_marker, spellings=int(len(self.bank['offsets']) - 1)) if self.bank else {}),
                    **(dict(full_share=self.full_share, compact_context=self.compact_context, context=int(self.context)) if self.kind == 'all' else {}),
                    **(dict(np_share=self.np_share, np_molecules=self.np_molecules) if self.np_share is not None else {}),
                    **(dict(count_weights=self.count_weights) if self.count_weights is not None else {}),
                    **(dict(excluded=self.excluded) if self.excluded else {}))

    # ------------------------------------------------------------------ one view
    def adduct_name(self, r):
        """The adduct name of a stored row's block; '?' for the unknown adduct (sl.ADDUCT_UNKNOWN, e.g. a block the mass
        audit could not explain, S35): ranked with the other single-molecule adducts by acquisition_order."""
        k = (int(self.tokens[self.offsets[r] + 6]) & int(sl.TOKEN_MASK)) - sl.ADDUCT0
        return self.names[k] if 0 <= k < len(self.names) else '?'

    def compact(self, molecule, visit):
        """Whether the all-spectra view of this visit is COMPACT (else FULL): 1 - full_share of the visits."""
        return int(hashed(self.seed, 37, molecule, visit)) % 1000 >= round(1000 * self.full_share)

    def chosen(self, molecule, visit):
        """The rows of a view in canonical order (the first supplies the mass) and the rotation they are shown in."""
        rows = self.rows_of[int(molecule)]
        if self.kind == 'single':
            turn, place = divmod(int(visit), len(rows))
            return [int(rows[np.argsort(hashed(self.seed, rows, turn), kind='stable')[place]])], 0
        most = min(self.acquisitions, len(rows))
        if self.policy_share and int(hashed(self.seed, 11, molecule, visit)) % 1000 < 1000 * self.policy_share:
            adducts = [self.adduct_name(r) for r in rows]
            picked = [int(rows[i]) for i in joint_rows.acquisition_order(adducts, [0.] * len(rows), 'polar', most)[:most]]
        elif self.kind == 'all':                                 # a random `most` of them in a random order
            if self.count_weights is not None:                   # how many: drawn from count_weights (at most the molecule's rows and `acquisitions`)
                drawn = self._counts[min(len(self._counts) - 1, int(np.searchsorted(self._count_cut, (int(hashed(self.seed, 41, molecule, visit)) % 1000000) / 1e6, side='right')))]
                most = max(2, min(most, int(drawn)))
            return [int(r) for r in rows[np.argsort(hashed(self.seed, 17, rows, visit), kind='stable')[:most]]], 0
        else:
            size = 2 + int(hashed(self.seed, 13, molecule, visit)) % (most - 1)
            picked = sorted(int(r) for r in rows[np.argsort(hashed(self.seed, 17, rows, visit), kind='stable')[:size]])
        if self.kind == 'all':                                   # shown in this order; join_all drops for room, as the reader
            return picked, 0
        tail = int(self.offsets[picked[0] + 1] - self.offsets[picked[0]] - self.starts[picked[0]]) + 3
        block = lambda r: 9 + 3 * min(self.peaks, (int(self.starts[r]) - 3 - joint_rows.HEAD) // 3)
        while len(picked) > 2 and 1 + sum(block(r) for r in picked) + tail > self.context:     # whole acquisitions go, from the end
            picked.pop()
        return picked, int(visit) % len(picked)

    def view(self, molecule, visit, held=False):
        """(tokens, start) of the view of `molecule` at its `visit`. `held`: the fixed view a held-out molecule is scored on
        (no tail draw, no mask, ascending peaks, the canonical text)."""
        out, start = self._view(molecule, visit, held)
        return (out, start) if self.bank is None or held else self.spelled(out, start, molecule, visit)

    def spelled(self, out, start, molecule, visit):
        """The view with its answer's SMILES replaced by the bank spelling this visit draws, the marker after the peaks."""
        k = self.bank['index'].get(int(molecule))
        if k is None or int(hashed(self.seed, 31, molecule, visit)) % 1000 >= round(1000 * self.bank_share):
            return out, start
        first = int(self.bank['first'][k])
        count = int(self.bank['first'][k + 1]) - first
        count = min(count, self.bank_most) if self.bank_most else count
        bars = np.flatnonzero((out[start:-1].astype(np.int64) & int(sl.TOKEN_MASK)) == sl.BYTE0 + ord('|') - 32)
        if not count or not len(bars):
            return out, start
        cut = start + int(bars[0]) + 1                           # after the formula's bar
        pick = int(hashed(self.seed, 29, molecule, visit)) % count
        for step in range(count):
            s = first + (pick + step) % count
            text = self.bank['tokens'][self.bank['offsets'][s]:self.bank['offsets'][s + 1]]
            if cut + len(self._mark) + len(text) + 1 <= self.context and cut - start + len(text) <= sl.MAX_STRUCTURE:
                made = np.concatenate([out[:start - 3], self._mark, out[start - 3:cut], text, [sl.EOS]]).astype(out.dtype)
                return made, start + len(self._mark)
        return out, start

    def _view(self, molecule, visit, held=False):
        picked, turn = self.chosen(molecule, visit)
        if self.kind == 'all':                                   # the reader's function: joint_rows.join_all
            compact = self.compact(molecule, visit)
            out, start, used, kept = joint_rows.join_all([(self.tokens[self.offsets[r]:self.offsets[r + 1]], int(self.starts[r])) for r in picked], compact=compact,
                                                         most=self.peaks, context=self.context, compact_context=self.compact_context)
            if not held:
                c, full = self.counts, [min(self.peaks, (int(self.starts[r]) - 3 - joint_rows.HEAD) // 3) for r in picked[:used]]
                c['views'] += 1; c['compact' if compact else 'full'] += 1
                c['acquisitions_offered'] += len(picked); c['acquisitions_shown'] += used; c['views_with_acquisitions_dropped'] += used < len(picked)
                c['blocks'] += used; c['blocks_cut_below_full'] += sum(k < f for k, f in zip(kept, full)); c['peaks_full'] += sum(full); c['peaks_kept'] += sum(kept)
            return out, start
        parts = [joint_rows.split(self.tokens[self.offsets[r]:self.offsets[r + 1]], int(self.starts[r])) for r in picked]
        tail = parts[0][2]
        if self.kind == 'single' and not self.mask and self.order == 'ascending':
            return np.concatenate([parts[0][0], parts[0][1].reshape(-1), tail]), int(self.starts[picked[0]])
        down = not held and self.order == 'redraw' and bool(int(hashed(self.seed, 19, molecule, visit)) & 1)
        blocks = []
        for r, (head, peaks, _) in zip(picked, parts):
            if self.kind == 'joint':
                drawn = not held and self.protect is not None and len(peaks) > self.peaks
                peaks = cut(peaks, self.peaks, None if held else self.protect, self.used[r], self.seed, r)
                self.used[r] += drawn
            if self.mask and not held:
                gone = hashed(self.seed, 23, r, visit, np.arange(len(peaks))) % np.uint64(10000) < np.uint64(round(10000 * self.mask))
                peaks = np.where(gone[:, None], np.asarray(sl.UNK, peaks.dtype), peaks)
            blocks.append((head, peaks[::-1] if down else peaks))
        blocks = blocks[turn:] + blocks[:turn]
        out = np.concatenate([np.asarray([sl.BOS], tail.dtype)] + [np.concatenate([head[1:], peaks.reshape(-1)]) for head, peaks in blocks] + [tail]).astype(tail.dtype)
        return out, len(out) - len(tail) + 3

    def _build(self, molecules, visits, held=False):
        made = [self.view(int(m), int(v), held) for m, v in zip(molecules, visits)]
        offsets = np.r_[0, np.cumsum([len(t) for t, _ in made])].astype(np.int64)
        tokens = np.concatenate([t for t, _ in made]) if made else np.zeros(0, self.tokens.dtype)
        return tokens.astype(self.tokens.dtype), offsets, np.asarray([s for _, s in made], np.int64)

    # ------------------------------------------------------------------ a pass
    def draw(self, count):
        """(molecules, visit numbers) of the next `count` views; advances the cursor."""
        items, visits, _ = self.cycle.draw(count)
        if self.balance:
            return items, visits
        owners = self.owners[items]                              # by row: the visit number tells the row's own turns apart
        return owners, visits * np.asarray([len(self.rows_of[int(m)]) for m in owners]) + np.asarray([int(np.searchsorted(self.rows_of[int(m)], r)) for m, r in zip(owners, items)])

    def pass_rows(self, wanted_tokens, chunk=20000):
        """Fresh views until they hold `wanted_tokens` tokens, then the held-out views: (tokens, offsets, starts, fit, held)."""
        parts, total, compact, drawn = [], 0, [], []
        while total < wanted_tokens:
            molecules, visits = self.draw(chunk)
            parts.append(self._build(molecules, visits))
            drawn.append((np.asarray(molecules, np.int64), np.asarray(visits, np.int64)))
            if self.kind == 'all':
                compact.append(np.fromiter((self.compact(m, v) for m, v in zip(molecules, visits)), bool, len(molecules)))
            total += len(parts[-1][0])
        self.pass_compact = np.concatenate(compact) if compact else None
        # per fitted row of this pass, the molecule and visit it was made from (chosen(molecule, visit) gives its source
        # rows): the trainer's per-row loss log (casmi.row_losses) names a view row by them
        self.pass_molecules = np.concatenate([m for m, _ in drawn]) if drawn else np.zeros(0, np.int64)
        self.pass_visits = np.concatenate([v for _, v in drawn]) if drawn else np.zeros(0, np.int64)
        parts.append(self._held)
        tokens = np.concatenate([p[0] for p in parts])
        offsets = np.r_[0, np.cumsum(np.concatenate([np.diff(p[1]) for p in parts]))].astype(np.int64)
        starts = np.concatenate([p[2] for p in parts])
        n_held = len(self._held[2])
        return tokens, offsets, starts, np.arange(len(starts) - n_held), np.arange(len(starts) - n_held, len(starts))


def spec_options(kind, options):
    """Keyword arguments of Views from the key=value options of a trainer --view-stream spec (ROWS.NPZ:SHARE:KIND:k=v,...),
    every key in one place: balance=1|0, acquisitions (3; all: 9), peaks=48, protect=36|none (all: none), policy=0.5,
    mask=0, order=ascending|redraw; all: full=0.5 (share of FULL views), compact=654 (the context a COMPACT view fits);
    np=FLAGS.npy (a flag an owner, tools/build_np_owner_flags.py) with npshare=0.3 (share of draws to NP-like molecules);
    all: counts=FILE.json ({"2": weight, ...}; the random half's number of acquisitions drawn from it, e.g. the visible
    test's histogram, var/lean/sl/long10-test-acquisitions.py). The trainer adds seed, adduct_names, context, prefix_weight and the spelling bank itself."""
    out = dict(balance=options.get('balance', '1') == '1', acquisitions=int(options.get('acquisitions', joint_rows.ALL_ACQUISITIONS if kind == 'all' else 3)),
               peaks=int(options.get('peaks', 48)), protect=None if kind == 'all' or options.get('protect', '36') == 'none' else int(options.get('protect', 36)),
               policy_share=float(options.get('policy', .5)), mask=float(options.get('mask', 0)), order=options.get('order', 'ascending'))
    if kind == 'all':
        out.update(full_share=float(options.get('full', .5)), compact_context=int(options.get('compact', joint_rows.COMPACT_CONTEXT)))
    if 'np' in options:
        out.update(np_flags=np.load(options['np']), np_share=np_share_of(options.get('npshare', .3)))     # npshare=0.15/0.15: integer levels
    if 'counts' in options:                                      # all: counts=FILE.json ({"2": weight, "3": ...}): the random half's acquisition count
        import json
        with open(options['counts']) as f:
            out.update(count_weights=json.load(f))
    return out


def drop_block_labels(x, instrument, energy, generator=None):
    """Label dropout for every block of spectrum-first rows (single or joint): each block's instrument and energy token
    is replaced by 'unknown' with the given chances, independently. A block's PK token is found by value; the two labels
    stand right before it. The trainer's own dropout (columns 7 and 8) reaches the first block only."""
    import torch
    pk = x == sl.PK
    chance = torch.rand(x.shape + (2,), device=x.device, generator=generator)
    out = x.clone()
    at_instrument = torch.zeros_like(pk); at_instrument[:, :-2] = pk[:, 2:] & (chance[:, 2:, 0] < instrument)
    at_energy = torch.zeros_like(pk); at_energy[:, :-1] = pk[:, 1:] & (chance[:, 1:, 1] < energy)
    out[at_instrument] = sl.INSTRUMENT_UNKNOWN
    out[at_energy] = sl.ENERGY_UNKNOWN
    return out
