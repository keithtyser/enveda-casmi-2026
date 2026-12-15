"""Several acquisitions of one molecule in one spectrum-first row (S230).

A spectrum-first row (casmi.spectrum_likelihood.encode3) shows the writer one acquisition:

    BOS SEP UNK UNK <precursor> <adduct> <instrument> <energy> PK <peaks> SEP <measured mass> <formula | structure> EOS

A panel molecule has four to five acquisitions (other energies, other adducts) and the writer read them one at a time.
A joint row puts further acquisitions after the first, each as the same block without BOS:

    BOS <block 1> <block 2> [<block 3>] SEP <measured mass of the first> <formula | structure> EOS
    block := SEP UNK UNK <precursor> <adduct> <instrument> <energy> PK <peaks>

A row with one block is exactly the row of today, so a query with one acquisition is unchanged. Rows are made by
cutting and joining existing rows: nothing is re-encoded, so peaks, labels and structure are the tokens the single
rows have. Each block keeps at most `most` peaks, the most intense by their bucket (ties: lower m/z first), still in
ascending m/z; acquisitions are dropped from the end until the row fits the context.

All-spectra rows (join_all, long10, S283) are the same grammar with up to nine blocks, FULL (48 peaks a block, a longer
context) or COMPACT (every block cut to one even cap so that the row fits 654 tokens), the room for the structure
always that of the longest structure, so the reader's prefix is the fitted row's prefix token for token.
"""
import numpy as np

from casmi import spectrum_likelihood as sl

HEAD = 1 + sl.PREFIX2                                            # BOS and the nine tokens up to PK


ORDERS = ('file', 'monomer', 'energy', 'polar')


def adduct_rank(name):
    """0 for the plain ion of one molecule ([M+H]+, [M-H]-), 2 for an ion of several ([2M+H]+, [3M+Na]+), 1 otherwise."""
    if name in ('[M+H]+', '[M-H]-'):
        return 0
    return 2 if name[1:2].isdigit() else 1


def acquisition_order(adducts, energies, policy='file', count=3):
    """The order in which a molecule's acquisitions are offered to a prefix that holds only the first `count` of them.

    'file': as they come. 'monomer': plain single-molecule ions first, other single-molecule adducts next, ions of
    several molecules last, file order within each. 'energy': as 'monomer', and when the leading group holds more than
    `count` acquisitions, `count` of them spread over its collision energies (lowest, ..., highest) come first.
    'polar': as 'monomer', and when the first `count` are all of one polarity while the leading group holds an
    acquisition of the other, the first such takes the last of the `count` places (both polarities in the prefix).
    Nothing but adduct names and energies is read: no peak, no structure. Returns a permutation of range(len(adducts)).
    """
    if policy not in ORDERS:
        raise ValueError(f'unknown order {policy!r}')
    index = list(range(len(adducts)))
    if policy == 'file':
        return index
    ranks = [adduct_rank(a) for a in adducts]
    index.sort(key=lambda i: ranks[i])
    if policy == 'energy' and index:
        lead = [i for i in index if ranks[i] == ranks[index[0]] and energies[i] == energies[i]]
        if len(lead) > count:
            by_energy = sorted(lead, key=lambda i: energies[i])
            spread = [by_energy[round(k * (len(lead) - 1) / (count - 1))] for k in range(count)] if count > 1 else by_energy[:1]
            picked = sorted(set(spread), key=index.index)
            index = picked + [i for i in index if i not in picked]
    if policy == 'polar' and len(index) > count > 1:
        sign = lambda i: adducts[i][-1:]
        first = {sign(i) for i in index[:count]}
        other = [i for i in index[count:] if ranks[i] == ranks[index[0]] and sign(i) not in first]
        if len(first) == 1 and other:
            index = index[:count - 1] + [other[0]] + [i for i in index[count - 1:] if i != other[0]]
    return index


VIEWS = ('polar', 'energy', 'monomer', 'file', 'disjoint', 'single', 'pair')


def view_sets(adducts, energies, views, count=3, singles=2, pairs=3):
    """The acquisitions of each prefix a multi-view reading writes from: [(name, [indices into the molecule's
    acquisitions])], in the order of `views`, never two prefixes over the same set of acquisitions.

    'polar', 'energy', 'monomer', 'file': the first `count` under that order (acquisition_order). 'disjoint': the next
    `count` under the polar order, acquisitions the polar prefix does not hold (none when the molecule has no more).
    'single': each of the first `singles` acquisitions under the polar order alone, named 'single0', 'single1', ...
    'pair': every pair among the first `pairs` acquisitions under the polar order, named 'pair01', 'pair02', ...
    Only adduct names and energies are read. A molecule with one acquisition gets one prefix whatever is asked."""
    polar = acquisition_order(adducts, energies, 'polar', count)
    out, seen = [], set()

    def add(name, index):
        key = tuple(sorted(index))
        if index and key not in seen:
            seen.add(key); out.append((name, list(index)))
    for view in views:
        if view not in VIEWS:
            raise ValueError(f'unknown view {view!r}')
        if view == 'disjoint':
            add(view, polar[count:2 * count])
        elif view == 'single':
            for k, i in enumerate(polar[:singles]):
                add(f'single{k}', [i])
        elif view == 'pair':
            first = polar[:pairs]
            for x in range(len(first)):
                for y in range(x + 1, len(first)):
                    add(f'pair{x}{y}', [first[x], first[y]])
        else:
            add(view, acquisition_order(adducts, energies, view, count)[:count])
    return out


def split(tokens, start):
    """(head with BOS, peak tokens as triples, tail from the SEP before the mass) of a spectrum-first row or of its
    prefix (tokens[:start]); the tail of a prefix is SEP and the two mass tokens."""
    tokens = np.asarray(tokens)
    if tokens[0] != sl.BOS or tokens[HEAD - 1] != sl.PK or tokens[start - 3] != sl.SEP or (start - 3 - HEAD) % 3:
        raise ValueError('not a spectrum-first row without a marker')
    return tokens[:HEAD], tokens[HEAD:start - 3].reshape(-1, 3), tokens[start - 3:]


def strongest(peaks, most):
    """The `most` most intense peak triples (smallest intensity bucket; ties by lower m/z), in their original order."""
    if len(peaks) <= most:
        return peaks
    keep = np.sort(np.argsort(peaks[:, 2].astype(np.int64) & sl.TOKEN_MASK, kind='stable')[:most])
    return peaks[keep]


READ_ROOM = 160                                                  # tokens a joint prefix leaves for the structure when it is read (below)
OLD_READ_ROOM = sl.MAX_STRUCTURE + 1                             # the room the readers left before Nov 17 2026: every structure the beam can write


def join(rows, *, most=48, context=654, room=0):
    """One row from several rows of one molecule, [(tokens, start), ...], the first supplying the mass and whatever
    follows it. `room`: tokens that must still fit after the result (a prefix that a structure will be written after).
    Returns (tokens, start, acquisitions used).

    Fitted joint rows (tools/build_joint_rows.py) are joined whole with room 0, so an acquisition goes only when the
    row's own structure leaves it no place. A reader cannot know the structure: it leaves READ_ROOM (160 tokens; answers
    are 52 tokens on average, p99 101, 0.15% over 160), which keeps every acquisition a fitted row of three 48-peak
    blocks holds (at most 463 prefix tokens of 654). OLD_READ_ROOM (257) dropped the third acquisition of 87 of c3a's
    347 molecules with three or more (Fable's final review, finding 3); tools/write_structures.py falls back to it for a
    molecule whose beam reaches the end of the context with a text still in the running."""
    parts = [split(tokens, start) for tokens, start in rows]
    tail = parts[0][2]
    blocks = [np.concatenate([head, strongest(peaks, most).reshape(-1)]) for head, peaks, _ in parts]
    blocks = [blocks[0]] + [b[1:] for b in blocks[1:]]            # later acquisitions without BOS
    while len(blocks) > 1 and sum(len(b) for b in blocks) + len(tail) + room > context:
        blocks.pop()
    out = np.concatenate(blocks + [tail]).astype(np.asarray(rows[0][0]).dtype)
    return out, len(out) - len(tail) + 3, len(blocks)


# ---------------------------------------------------------------- all-spectra rows (long10, owner 2026-11-16 23:40 EST)
ALL_ACQUISITIONS = 9                                             # the visible test's largest molecule has nine acquisitions
COMPACT_CONTEXT = 654                                            # the 40M's context up to long9: a compact row fits it
ROOM = 3 + sl.MAX_STRUCTURE + 1                                  # SEP, the two mass tokens, the longest structure and EOS
LEAST = 1                                                        # peaks a block keeps at the least in a compact row


def even_caps(counts, slots, least=LEAST):
    """Peaks each block keeps when `slots` peaks are all the room there is: one cap for every block (a block with fewer
    peaks keeps all of its own), the highest cap that fits, and the slots still left one more peak each to the first
    blocks that have more, so two blocks differ by at most one. None when `least` peaks a block do not fit."""
    counts = np.asarray(counts, np.int64)
    if int(counts.sum()) <= slots:
        return counts
    if len(counts) * least > slots:
        return None
    low, high = least, int(counts.max())                         # the cap: the largest k with sum(min(counts, k)) <= slots
    while low < high:
        k = (low + high + 1) // 2
        low, high = (k, high) if int(np.minimum(counts, k).sum()) <= slots else (low, k - 1)
    kept = np.minimum(counts, low)
    left = slots - int(kept.sum())
    more = np.flatnonzero(counts > low)[:left]
    kept[more] += 1
    return kept


def join_all(rows, *, compact=False, most=48, context=654, compact_context=COMPACT_CONTEXT, least=LEAST):
    """The all-spectra row of one molecule from its rows in the order shown, [(tokens, start), ...] (full stored rows in
    fitting, prefixes in reading: the blocks do not depend on which), the first supplying the measured mass and whatever
    follows it. The room for the structure is always ROOM (the longest structure), never the row's own structure, so
    the blocks are the same for every answer and the reader builds the training row exactly.

    FULL (compact=False): each acquisition keeps its `most` most intense peaks (strongest), acquisitions go from the end
    only while BOS + blocks + ROOM > context. COMPACT: the same acquisitions, every block cut to an even cap (most intense
    first, at most `most`; even_caps) so that BOS + blocks + ROOM <= compact_context; acquisitions go from the end only
    when `least` peaks a block still do not fit. Ascending m/z within a block, as stored.
    Returns (tokens, start, acquisitions used, peaks kept per block)."""
    parts = [split(tokens, start) for tokens, start in rows]
    tail = parts[0][2]
    counts = [min(most, len(peaks)) for _, peaks, _ in parts]
    limit = compact_context if compact else context
    while True:
        n = len(counts)
        slots = (limit - ROOM - 1 - n * sl.PREFIX2) // 3         # BOS, then PREFIX2 tokens and three a peak per block
        kept = even_caps(counts, slots, least) if compact else (np.asarray(counts) if sum(counts) <= slots else None)
        if kept is not None or n == 1:
            break
        counts = counts[:-1]
    if kept is None:                                             # one acquisition that does not fit: as many of its strongest as do
        kept = np.asarray([max(1, slots)])
    blocks = [np.concatenate([head if k == 0 else head[1:], strongest(peaks, int(c)).reshape(-1)]) for k, ((head, peaks, _), c) in enumerate(zip(parts, kept))]
    out = np.concatenate(blocks + [tail]).astype(np.asarray(rows[0][0]).dtype)
    return out, len(out) - len(tail) + 3, len(kept), [int(c) for c in kept]
