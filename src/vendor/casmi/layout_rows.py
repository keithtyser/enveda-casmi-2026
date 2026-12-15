"""A declared row layout for the scheme-1 token model (owner, 2026-11-14 00:45 to 00:50 EST; S272).

Owner: "lets make the first part {declaration of what task will be and what will be given} <--so it can expect",
"then it gives sevral {boxes} of info", "and one of those is the mass spectra, etc", "the format order is always
DECLARED (We can change it)", "so it always knows what is about to show up". Every row becomes

    BOS TASK <task> GIVEN <box kind> ... WANT <output kind> ... END <box> ... ANSWER <outputs> EOS
    box := <box kind> <content> END

The boxes stand in the declared GIVEN order (which may change from row to row); the outputs keep the separators the
writer already uses ('|' between formula and structure, EOS at the end), so the beam writer and the scorer read the
same answer tokens as before. Rows are wrapped when a batch is made, from the rows as built (casmi.spectrum_likelihood
encode2 / encode3, casmi.joint_rows): nothing is re-encoded and `unwrap` gives the original row back exactly (fixed
order, no box left out). Wrapping moves no answer token before ANSWER and adds no token derived from the answer.

Box contents (legacy tokens, verbatim):
  SPECTRUM    one acquisition: precursor (2), adduct, instrument, energy, PK, peaks  (the legacy block minus SEP UNK UNK)
  CONDITIONS  the conditions of a spectrum the row asks for: precursor (2), adduct, instrument, energy
  MASS        the neutral mass pair (measured in spectrum-first rows, the structure's in structure-first rows)
  FORMULA     the formula head of a given structure text ('C W20 H W15 ...')
  STRUCTURE   the SMILES of a given structure text
  MARKER      the marker characters a row kind writes after its peaks (S224), kept so nothing is lost
  SOURCE      one value: measured, made by our model, ICEBERG, the rule-based simulator, the precursor alone
  TEXT        anything the parser does not take apart (the legacy prefix after BOS, verbatim)
Output kinds: FORMULA, STRUCTURE (the 'formula|SMILES' answer), PEAKS (a spectrum's peaks after PK), TEXT.
"""
import numpy as np

from casmi import joint_rows
from casmi import spectrum_likelihood as sl

LAYOUT0 = sl.VOCAB
TASK, GIVEN, WANT, ANSWER, END = range(LAYOUT0, LAYOUT0 + 5)
BOX0, BOXES = LAYOUT0 + 5, 24
BOX_NAMES = ('SPECTRUM', 'CONDITIONS', 'MASS', 'FORMULA', 'STRUCTURE', 'MARKER', 'SOURCE', 'TEXT', 'PEAKS',
             'CANDIDATES', 'ANNOTATION', 'ISOTOPES', 'TRAJECTORY')                    # the last four: description boxes (annot)
BOX = {name: BOX0 + k for k, name in enumerate(BOX_NAMES)}
TASK0, TASKS = BOX0 + BOXES, 32
TASK_NAMES = ('write-structure', 'write-spectrum', 'spectrum-alone', 'structure-from-mass', 'chain', 'other',
              'heavy-first', 'random-start', 'opening', 'question', 'inventory-out', 'inventory-in', 'novel-peaks',
              'relocation', 'path-cut', 'withheld-peaks', 'spectrum-to-spectrum', 'spelling-exercise', 'fragment-spelling',
              'pieces', 'simulated')
TASK_OF = {name: TASK0 + k for k, name in enumerate(TASK_NAMES)}
SOURCE0, SOURCES = TASK0 + TASKS, 8
SOURCE_NAMES = ('measured', 'our-model', 'iceberg', 'rule-based', 'precursor-alone', 'unlabelled')
SOURCE_OF = {name: SOURCE0 + k for k, name in enumerate(SOURCE_NAMES)}
VOCAB = SOURCE0 + SOURCES

MARKER_TASK = {'HVY': 'heavy-first', 'RND': 'random-start', 'OPN': 'opening', 'QST': 'question', 'INV': 'inventory-out',
               'ICF': 'inventory-in', 'NOV': 'novel-peaks', 'REP': 'relocation', 'PCA': 'path-cut', 'PCT': 'path-cut',
               'HLD': 'withheld-peaks', 'HLI': 'withheld-peaks', 'HLM': 'withheld-peaks', 'M2M': 'spectrum-to-spectrum',
               'SAF': 'fragment-spelling', 'SIMU': 'simulated', 'ICEB': 'simulated', 'SYNTH_RULE': 'simulated',
               'SPC': 'spelling-exercise', 'SPV': 'spelling-exercise', 'SPR': 'spelling-exercise', 'SPK': 'spelling-exercise'}
MARKER_SOURCE = {'SIMU': 'our-model', 'ICEB': 'iceberg', 'SYNTH_RULE': 'rule-based'}
WRITES_STRUCTURE = ('write-structure', 'heavy-first', 'random-start', 'simulated', 'fragment-spelling', 'inventory-in', 'structure-from-mass')
OPTIONAL = ('MASS', 'SOURCE')                                    # given boxes a row may leave out (and SPECTRUM beyond the first)
DESCRIPTIONS = ('CANDIDATES', 'ANNOTATION', 'ISOTOPES', 'TRAJECTORY')  # computed from the shown spectra (S271): never left in when a spectrum goes
_BAR = sl.BYTE0 + ord('|') - 32


class Unparsed(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------- parsing
def _blocks(prefix):
    """[block contents], rest: spectrum-first blocks (SEP UNK UNK <precursor 2> A I E PK <peaks>) at the head of
    `prefix` (BOS removed), each without its SEP UNK UNK; rest is what follows the last block."""
    out, at, n = [], 0, len(prefix)
    while at + 9 <= n and prefix[at] == sl.SEP and prefix[at + 1] == sl.UNK and prefix[at + 2] == sl.UNK and prefix[at + 8] == sl.PK:
        end = at + 9
        while end + 3 <= n and sl.WHOLE0 <= (int(prefix[end]) & sl.TOKEN_MASK) < sl.MILLI0 and sl.MILLI0 <= (int(prefix[end + 1]) & sl.TOKEN_MASK) < sl.INTENSITY0 \
                and sl.INTENSITY0 <= (int(prefix[end + 2]) & sl.TOKEN_MASK) < sl.ENERGY0:
            end += 3
        out.append(prefix[at + 3:end])
        at = end
    return out, prefix[at:]


def _marker_text(tokens):
    if not len(tokens) or not all(sl.BYTE0 <= int(t) < sl.BYTE0 + sl.BYTES for t in tokens):
        return None
    return ''.join(chr(int(t) - sl.BYTE0 + 32) for t in tokens)


def parse(tokens, start, fmt):
    """(task, given [(box kind, content)], wanted [output kinds], answer tokens incl. EOS, extra) of a legacy row.
    fmt 3: spectrum first; fmt 2: structure first (or no structure). Falls back to one TEXT box."""
    tokens = np.asarray(tokens)
    if tokens[0] != sl.BOS:
        raise Unparsed('no BOS')
    prefix, answer = tokens[1:start], tokens[start:]
    if fmt == 3:
        blocks, rest = _blocks(prefix)
        if blocks and len(rest) >= 3 and rest[-3] == sl.SEP:
            marker = _marker_text(rest[:-3])
            if len(rest) == 3 or marker is not None:
                given = [('SPECTRUM', b) for b in blocks] + [('MASS', rest[-2:])]
                task, source = 'write-structure', None
                if marker:
                    task = MARKER_TASK.get(marker) or next((v for k, v in MARKER_TASK.items() if marker.startswith(k)), 'other')
                    source = MARKER_SOURCE.get(marker)
                    given.append(('MARKER', rest[:-3]))
                if source:
                    given.append(('SOURCE', np.asarray([SOURCE_OF[source]], tokens.dtype)))
                # what is asked follows from the task alone (never from the answer: the reader's prefix has none)
                wanted = ['FORMULA', 'STRUCTURE'] if task in WRITES_STRUCTURE else ['TEXT']
                return task, given, wanted, answer, dict(fmt=3)
    if fmt == 2:
        sep = np.flatnonzero(prefix == sl.SEP)
        if len(sep) and len(prefix) - sep[0] == 9 and prefix[-1] == sl.PK:
            text, tail = prefix[:sep[0]], prefix[sep[0] + 1:]
            mass, conditions = tail[:2], tail[2:7]
            given = []
            if len(text):
                bar = np.flatnonzero(text == _BAR)
                if len(bar):
                    given += [('FORMULA', text[:bar[0]]), ('STRUCTURE', text[bar[0] + 1:])]
                else:
                    given += [('STRUCTURE', text)]
            if not (mass[0] == sl.UNK and mass[1] == sl.UNK):
                given.append(('MASS', mass))
            given.append(('CONDITIONS', conditions))
            task = 'write-spectrum' if len(text) else 'spectrum-alone'
            return task, given, ['PEAKS'], answer, dict(fmt=2, structure=bool(len(text)), bar=bool(len(text)) and bool((text == _BAR).any()), unk_mass=bool(mass[0] == sl.UNK and mass[1] == sl.UNK))
    return 'other', [('TEXT', prefix)], ['TEXT'], answer, dict(fmt=0)


# ---------------------------------------------------------------------------------------------------------- wrapping
def compose(task, given, wanted, answer, dtype=np.int16, lead=()):
    """(tokens, start): the declared row. `lead`: tokens put right after ANSWER and before the scored answer (PK for a
    spectrum asked for), so they are given, not scored."""
    head = [sl.BOS, TASK, TASK_OF[task], GIVEN] + [BOX[k] for k, _ in given] + [WANT] + [BOX[k] for k in wanted] + [END]
    body = []
    for k, content in given:
        body += [BOX[k], *np.asarray(content).tolist(), END]
    out = np.asarray(head + body + [ANSWER, *lead] + np.asarray(answer).tolist(), dtype)
    return out, len(out) - len(answer)


def wrap(tokens, start, fmt, *, order=None, drop=(), context=None, task=None, extra=()):
    """The declared form of a legacy row. order: a permutation of the given boxes (None: as parsed); drop: indices of
    given boxes left out (declared so). context: the most tokens the row may have; acquisitions go from the end (as
    joint_rows does). task: overrides the parsed task name. extra: description boxes [(kind, content)] computed from
    the row's shown spectra (S271), declared after the parsed boxes; they go with any spectrum that goes."""
    t, given, wanted, answer, info = parse(tokens, start, fmt)
    given = given + [(k, np.asarray(c)) for k, c in extra]
    lead = []
    if info.get('fmt') == 2:                                    # the PK that opens the asked peaks stays given
        lead = [sl.PK]
    keep = [g for k, g in enumerate(given) if k not in set(drop)]
    if order is not None:
        keep = [keep[k] for k in order]
    out, s = compose(task or t, keep, wanted, answer, np.asarray(tokens).dtype, lead)
    while context and len(out) > context:                          # whole acquisitions go, from the end (as joint_rows does); peaks are never cut for text
        spectra = [k for k, (kind, _) in enumerate(keep) if kind == 'SPECTRUM']
        if len(spectra) <= 1:
            raise Unparsed('does not fit the context')
        keep.pop(spectra[-1])
        keep = [g for g in keep if g[0] not in DESCRIPTIONS]       # computed from the spectra that were there: they cannot stay
        out, s = compose(task or t, keep, wanted, answer, np.asarray(tokens).dtype, lead)
    return out, s


def boxes_of(tokens):
    """(task name, [given kinds], [wanted kinds], [(kind, content)], answer start) of a declared row."""
    tokens = np.asarray(tokens)
    if tokens[0] != sl.BOS or tokens[1] != TASK or tokens[3] != GIVEN:
        raise Unparsed('not a declared row')
    task = TASK_NAMES[int(tokens[2]) - TASK0]
    at = 4
    given = []
    while tokens[at] != WANT:
        given.append(BOX_NAMES[int(tokens[at]) - BOX0]); at += 1
    at += 1
    wanted = []
    while tokens[at] != END:
        wanted.append(BOX_NAMES[int(tokens[at]) - BOX0]); at += 1
    at += 1
    found = []
    for kind in given:
        if tokens[at] != BOX[kind]:
            raise Unparsed(f'box {kind} not where the header puts it')
        end = at + 1
        while tokens[end] != END:
            end += 1
        found.append((kind, tokens[at + 1:end])); at = end + 1
    if tokens[at] != ANSWER:
        raise Unparsed('no ANSWER after the boxes')
    return task, given, wanted, found, at + 1


def unwrap(tokens, start):
    """The legacy row (tokens, start) a declared row was made from (fixed order, nothing left out)."""
    task, given, wanted, found, at = boxes_of(tokens)
    found = [(k, c) for k, c in found if k not in DESCRIPTIONS]   # derived, not part of the row as built
    tokens = np.asarray(tokens)
    dtype = tokens.dtype
    if wanted == ['PEAKS']:                                      # structure first: BOS text SEP mass conditions PK | peaks
        parts = dict((k, c) for k, c in found)
        text = []
        if 'FORMULA' in parts:
            text = parts['FORMULA'].tolist() + [_BAR] + parts['STRUCTURE'].tolist()
        elif 'STRUCTURE' in parts:
            text = parts['STRUCTURE'].tolist()
        mass = parts['MASS'].tolist() if 'MASS' in parts else [sl.UNK, sl.UNK]
        out = np.asarray([sl.BOS] + text + [sl.SEP] + mass + parts['CONDITIONS'].tolist() + [sl.PK] + tokens[at + 1:].tolist(), dtype)
        return out, len(out) - (len(tokens) - at - 1)
    if [k for k, _ in found] == ['TEXT']:
        out = np.asarray([sl.BOS] + found[0][1].tolist() + tokens[at:].tolist(), dtype)
        return out, 1 + len(found[0][1])
    blocks = [c for k, c in found if k == 'SPECTRUM']
    mass = next(c for k, c in found if k == 'MASS')
    marker = next((c for k, c in found if k == 'MARKER'), np.zeros(0, dtype))
    body = [sl.BOS]
    for b in blocks:
        body += [sl.SEP, sl.UNK, sl.UNK] + b.tolist()
    body += marker.tolist() + [sl.SEP] + mass.tolist()
    out = np.asarray(body + tokens[at:].tolist(), dtype)
    return out, len(body)


def stream_task(described, path=''):
    """The task a whole stream declares when its rows do not say it themselves (its rows.json; S272 mapping)."""
    marker = (described or {}).get('marker') or ''
    if marker in MARKER_TASK:
        return MARKER_TASK[marker]
    name = str(path)
    if '/s3' in name and 'spell' not in name and 'icf' not in name:
        return 'structure-from-mass'
    return None


def overhead_bound(tokens, offsets):
    """An upper bound, per legacy row, on the tokens wrapping adds (for planning batch widths before wrapping)."""
    pk = np.add.reduceat((np.asarray(tokens) == sl.PK).astype(np.int64), np.asarray(offsets)[:-1]) if len(offsets) > 1 else np.zeros(0, np.int64)
    return 16 + 2 * pk


# ---------------------------------------------------------------------------------------------------------- sampling
def declared(tokens, start, fmt, rng, *, shuffle=True, drop=.15, context=None, extra=(), keep_order=.5):
    """The declared row as fitted: the given boxes in a random order (declared), each optional box left out with
    chance `drop` (at least one SPECTRUM always stays). Deterministic for a given rng state."""
    t, given, wanted, answer, info = parse(tokens, start, fmt)
    given = given + [(k, np.asarray(c)) for k, c in extra]
    gone = []
    first_spectrum = next((k for k, (kind, _) in enumerate(given) if kind == 'SPECTRUM'), None)
    for k, (kind, _) in enumerate(given):
        optional = kind in OPTIONAL or (kind == 'SPECTRUM' and k != first_spectrum and not extra)     # with descriptions no spectrum goes (they were computed from all)
        if optional and drop and rng.random() < drop:
            gone.append(k)
    n = len(given) - len(gone)
    order = None
    if shuffle and n > 1 and rng.random() >= keep_order:          # the reading order in a share `keep_order` of rows (adversarial review item 5)
        order = rng.permutation(n).tolist()
    return wrap(tokens, start, fmt, order=order, drop=gone, context=context, extra=extra)


def wrap_batch(rows, fmt, mode, rng, context, drop=.15):
    """[(tokens, start)] for legacy rows [(tokens, start)]: mode 'fixed' (as parsed) or 'declared' (shuffled order and
    box dropout). A row the parser cannot take apart is wrapped as one TEXT box."""
    out = []
    for tokens, start in rows:
        if mode == 'declared':
            out.append(declared(tokens, start, fmt, rng, drop=drop, context=context))
        else:
            out.append(wrap(tokens, start, fmt, context=context))
    return out


# ---------------------------------------------------------------------------------------------------------- chain
def chain_row(given_blocks, mass, wanted_block, answer, dtype=np.int16, *, order=None, wanted_peaks=48):
    """GIVEN SPECTRUM.. MASS CONDITIONS WANT PEAKS FORMULA STRUCTURE: the peaks of one held-out acquisition (its
    conditions given), END, then 'formula|SMILES' EOS (owner, 00:50 EST: "we could try doing the MS->MS-> Formula etc").
    given_blocks / wanted_block: SPECTRUM contents; answer: the legacy answer tokens incl. EOS."""
    conditions = np.asarray(wanted_block[:5])
    peaks = np.asarray(wanted_block[6:]).reshape(-1, 3)
    peaks = joint_rows.strongest(peaks, wanted_peaks)
    given = [('SPECTRUM', b) for b in given_blocks] + [('MASS', mass)]
    if order is not None:
        given = [given[k] for k in order]
    given.append(('CONDITIONS', conditions))
    out, s = compose('chain', given, ['PEAKS', 'FORMULA', 'STRUCTURE'], np.concatenate([peaks.reshape(-1), [END], np.asarray(answer)]).astype(dtype), dtype, lead=[sl.PK])
    return out, s


def grow_embedding(state, key, vocab, like=None, noise=0., seed=0):
    """A state dict's (or optimizer moment's) embedding table grown to `vocab` rows. New rows are zero (optimizer
    moments), or the row `like` plus independent Gaussian noise of `noise` times that row's spread (weights: the
    embedding is tied to the output logits, so zero rows are not neutral; Astra, 2026-11-14, layout review item 8)."""
    import torch
    table = state[key]
    if table.shape[0] >= vocab:
        return table
    grown = torch.zeros((vocab, table.shape[1]), dtype=table.dtype, device=table.device)
    grown[:table.shape[0]] = table
    if like is not None:
        base = table[like].float()
        g = torch.Generator().manual_seed(seed)
        fresh = base[None] + noise * float(base.std()) * torch.randn((vocab - table.shape[0], table.shape[1]), generator=g)
        grown[table.shape[0]:] = fresh.to(table.dtype)
    return grown
