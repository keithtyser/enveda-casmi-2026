"""The opening of a structure text: its first few SMILES characters after the formula (S255).

Why (2026-11-13): for the class-3 panel answers the writer never finishes, the true text is not just outside the beam;
it scores below everything the beam finished, and the loss sits at the start of the SMILES (the first token at which
the answer is not the model's choice lies at 4%, 8% and 20% of its length, quartiles; within the first four SMILES
characters for half of them). Owner: "can we come up with a regime where it just focuses on getting the first few
letters correct?" Three regimes use this module:

  A  a loss weight on the first K characters after the formula's bar in every row whose scored part holds one
     (`opening_weight`; trainer --opening-tokens K --opening-weight W). No row changes.
  B  opening rows: a spectrum-first row cut after the first K characters of its SMILES, marker OPN after the peaks:

         ... PK <peaks> O P N SEP <mass> <formula> | <first K characters> EOS

     Short answers, so an update of opening rows holds many more spectra than one of whole rows.
  C  no single right opening: the spelling rows of S232 (casmi.spelling_rows, marker RND), read with the marker in
     the prefix so that the beam spreads over spellings and structures are merged (write_structures.py --spell).

`best_openings` and `opening_place` measure the thing the regimes target: where the true opening stands among the
model's own likeliest openings of a given depth.
"""
import numpy as np

from casmi import spectrum_likelihood as sl

MARKER = 'OPN'
_MARK = [sl.BYTE0 + ord(c) - 32 for c in MARKER]
BAR = sl.BYTE0 + ord('|') - 32


def split_answer(tokens, start):
    """(formula tokens with their bar, SMILES character tokens) of a row's scored part tokens[start:-1], or None when it
    has no bar (not a formula-first answer) or holds anything but characters after it."""
    answer = [int(t) & sl.TOKEN_MASK for t in tokens[start:-1]]
    if BAR not in answer:
        return None
    cut = answer.index(BAR) + 1
    rest = answer[cut:]
    if not rest or any(not sl.BYTE0 <= t < sl.BYTE0 + sl.BYTES for t in rest):
        return None
    return answer[:cut], rest


def opening_row(tokens, start, count, *, context=654):
    """(tokens, start) of the opening row of a spectrum-first row: its head and peaks, the marker, SEP and mass, the
    formula with its bar, the first `count` characters of the SMILES, EOS. A SMILES of `count` characters or fewer is
    written whole. None when the answer is not formula|SMILES or the row would not fit the context."""
    parts = split_answer(tokens, start)
    if parts is None or count < 1:
        return None
    formula, smiles = parts
    tokens = np.asarray(tokens)
    out = tokens[:start - 3].tolist() + _MARK + tokens[start - 3:start].tolist() + formula + smiles[:count] + [sl.EOS]
    if len(out) > context:
        return None
    return np.asarray(out, tokens.dtype), start + len(_MARK)


def opening_weight(x, weight, s, count, factor, bar=BAR):
    """`weight` (rows by width - 1, as casmi.spectrum_likelihood.loss_weights gives it) with the positions that predict
    the first `count` tokens after the first bar of each row's scored part multiplied by `factor`. Rows whose scored
    part has no bar (peaks as the answer, a question's count) are unchanged; so is everything when count is 0 or
    factor is 1. x: the padded batch, s: the rows' starts. Column c of `weight` predicts token c + 1."""
    import torch
    if not count or factor == 1.:
        return weight
    width = x.shape[1]
    column = torch.arange(width, device=x.device)[None]
    scored = ((x & sl.TOKEN_MASK) == bar) & (column >= s[:, None])
    has = scored.any(1)
    first = torch.where(has, scored.float().argmax(1), torch.full_like(s, width))      # the bar's token index
    at = column[:, :width - 1]
    chosen = has[:, None] & (at >= first[:, None]) & (at < first[:, None] + count) & (weight > 0)
    return torch.where(chosen, weight * factor, weight)


def reader_prefix(corpus, i, names, *, joint=3, order='polar', peaks=48, context=654, max_peaks=128, floor=.005, fine=False, notes=False):
    """The tokens a reader writes molecule `i`'s structure after (tools/write_structures.py with --joint and
    --joint-order): its acquisitions in the reader's order, joined, up to and including SEP and the mass. None when no
    acquisition can be written."""
    from casmi import joint_rows
    spectra = [int(s) for s in corpus.spectra_of(i)]
    chosen = joint_rows.acquisition_order([names[int(corpus.spec['adduct'][s])] for s in spectra], [float(corpus.spec['ce'][s]) for s in spectra], order, joint)
    made = []
    for s in [spectra[k] for k in chosen][:joint]:
        lo, hi = corpus.peak_offsets[s], corpus.peak_offsets[s + 1]
        precursor, adduct = float(corpus.spec['precursor_mz'][s]), int(corpus.spec['adduct'][s])
        row = sl.encode3('C', sl.measured_mass(precursor, names[adduct]), precursor, adduct, int(corpus.spec['instrument'][s]), float(corpus.spec['ce'][s]),
                         corpus.mz[lo:hi], corpus.intensity[lo:hi], max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
        if row is not None:
            made.append((row[0][:row[1]], row[1]))
    if not made:
        return None
    if len(made) > 1:
        return np.asarray(joint_rows.join(made, most=peaks, context=context, room=sl.MAX_STRUCTURE + 1)[0])
    return np.asarray(made[0][0])


def reader_prefix2(corpus, i, names, *, joint=3, order='polar', context=2048):
    """Scheme 2 (casmi.tokens2): the tokens a reader writes molecule `i`'s structure after, as tools/write_structures.py
    builds them with --joint: BOS P2S, up to `joint` acquisition blocks in the reader's order, MASS M FORM. None when
    no acquisition or no mass can be written."""
    from casmi import joint_rows
    from casmi import tokens2 as t2
    spectra = [int(s) for s in corpus.spectra_of(i)]
    if order != 'file':
        spectra = [spectra[k] for k in joint_rows.acquisition_order([names[int(corpus.spec['adduct'][s])] for s in spectra], [float(corpus.spec['ce'][s]) for s in spectra], order, joint)]
    blocks, first = [], None
    for s in spectra[:joint]:
        lo, hi = corpus.peak_offsets[s], corpus.peak_offsets[s + 1]
        adduct = int(corpus.spec['adduct'][s])
        block = t2.acquisition(float(corpus.spec['precursor_mz'][s]), adduct, int(corpus.spec['instrument'][s]), float(corpus.spec['ce'][s]), int(corpus.spec['mode'][s]),
                               names[adduct], corpus.mz[lo:hi], corpus.intensity[lo:hi])
        if block is not None:
            blocks.append(block)
            first = s if first is None else first
    blocks = blocks[:t2.MAX_ACQUISITIONS]
    while len(blocks) > 1 and 2 + sum(len(b) for b in blocks) + 4 + t2.MAX_STRUCTURE + 3 > context:
        blocks.pop()
    if not blocks:
        return None
    mass = sl.measured_mass(float(corpus.spec['precursor_mz'][first]), names[int(corpus.spec['adduct'][first])])
    made = t2.p2s_prefix(blocks, mass) if mass is not None else None
    return None if made is None else np.asarray(made)


def scheme2_tokens(size, device):
    """What a scheme-2 beam may write (casmi.tokens2.write_beam): formula and structure tokens, SEP, SMILES and EOS; no
    letter, '%', '|' or space as a character."""
    import torch
    from casmi import tokens2 as t2
    allowed = torch.zeros(size, dtype=torch.bool, device=device)
    allowed[t2.CHAR0:t2.WHOLE0 + t2.WHOLE] = True
    for c in range(t2.CHARS):
        if chr(32 + c).isalpha() or chr(32 + c) in '%| ':
            allowed[t2.CHAR0 + c] = False
    allowed[[t2.EOS, t2.SEP, t2.SMILES]] = True
    return allowed


def opening_cache(model, prefix, *, device, half=True):
    """The prefix run once (casmi.spectrum_likelihood._Cache, the writer's own cache), for `best_openings` and
    `opening_scores` of one molecule."""
    return sl._Cache(model, [np.asarray(prefix).astype(np.int64)], device=device, half=half)


def best_openings(model, prefix, depths, count, *, device, half=True, numbers=False, cache=None, allowed=None, end=sl.EOS):
    """{depth: [(summed log-probability, (tokens...))]}, best first, for each depth in `depths`: a beam of width `count`
    over max(depths) character steps after `prefix`, scored among the tokens a beam may write, never ending the text.
    With `cache` (opening_cache of the same prefix) one token a step; without, one full forward pass a step.
    `allowed`, `end`: another token set and end token than scheme 1's (scheme2_tokens, casmi.tokens2.EOS)."""
    import torch
    prefix = np.asarray(prefix).astype(np.int64)
    deepest, out = max(depths), {}
    if cache is not None:
        cache.begin(count, deepest)
        last = cache.first[:, None, :].expand(1, count, -1)
        size = last.shape[-1]
        allowed = sl._open_tokens(size, numbers, device) if allowed is None else allowed
        score = torch.full((1, count), float('-inf'), device=device)
        score[0, 0] = 0.
        written = torch.zeros((1, count, deepest), dtype=torch.long, device=device)
        for t in range(deepest):
            logp = torch.log_softmax(last.masked_fill(~allowed, float('-inf')), -1)
            logp[..., end] = float('-inf')
            score, where = (score[:, :, None] + logp).view(1, count * size).topk(count, dim=1)
            parent, token = torch.div(where, size, rounding_mode='floor'), where % size
            written = written.gather(1, parent[:, :, None].expand(-1, -1, deepest)).clone()
            written[:, :, t] = token
            if t + 1 in depths:
                out[t + 1] = [(s, tuple(r[:t + 1])) for s, r in zip(score[0].tolist(), written[0].tolist()) if s > float('-inf')]
            if t + 1 < deepest:
                cache.reorder(parent)
                last = cache.step(token)
        return out
    cuda = 'cuda' in str(device)
    rows, scores = [()], np.zeros(1)
    with torch.no_grad():
        for step in range(1, deepest + 1):
            tokens = torch.as_tensor(np.stack([np.concatenate([prefix, np.asarray(r, np.int64)]) for r in rows])).to(device)
            with torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=torch.float16 if cuda else torch.bfloat16, enabled=half):
                logits = model(tokens)[:, -1].float()
            open_ = sl._open_tokens(logits.shape[-1], numbers, device) if allowed is None else allowed
            logp = torch.log_softmax(logits.masked_fill(~open_, float('-inf')), -1)
            logp[:, end] = float('-inf')
            total = (torch.as_tensor(scores, device=device)[:, None] + logp).view(-1)
            keep = torch.topk(total, min(count, int(torch.isfinite(total).sum())))
            size = logp.shape[-1]
            rows = [rows[int(k) // size] + (int(k) % size,) for k in keep.indices.tolist()]
            scores = keep.values.cpu().numpy().astype(float)
            if step in depths:
                out[step] = list(zip(scores.tolist(), rows))
    return out


def opening_scores(cache, openings, *, numbers=False, allowed=None):
    """Per opening (a tuple of tokens written after the cache's prefix): the log-probability of each of its tokens given
    the ones before, among the tokens a beam may write (the end token included, as `best_openings` normalises)."""
    import torch
    deepest, device = max(len(o) for o in openings), cache.device
    tokens = torch.zeros((1, len(openings), deepest), dtype=torch.long, device=device)
    for k, o in enumerate(openings):
        tokens[0, k, :len(o)] = torch.as_tensor(list(o), device=device)
        tokens[0, k, len(o):] = o[-1]                             # fed and never read
    cache.begin(len(openings), deepest)
    last = cache.first[:, None, :].expand(1, len(openings), -1)
    allowed = sl._open_tokens(last.shape[-1], numbers, device) if allowed is None else allowed
    out = torch.zeros((len(openings), deepest))
    for t in range(deepest):
        logp = torch.log_softmax(last.masked_fill(~allowed, float('-inf')), -1)
        out[:, t] = logp[0].gather(-1, tokens[0, :, t, None])[:, 0].cpu()
        if t + 1 < deepest:
            last = cache.step(tokens[:, :, t])
    return [out[k, :len(o)].tolist() for k, o in enumerate(openings)]


def greedy(model, prefixes, most, *, allowed, end, device, half=True):
    """Per prefix the tokens written by taking the likeliest allowed token at every step, up to `most` or the end token
    (not included). The cached decoder, one text a prefix."""
    import torch
    cache = sl._Cache(model, [np.asarray(p).astype(np.int64) for p in prefixes], device=device, half=half)
    cache.begin(1, most)
    last, out, open_ = cache.first[:, None, :], [[] for _ in prefixes], [True] * len(prefixes)
    for step in range(most):
        token = last.masked_fill(~allowed, float('-inf')).argmax(-1)
        for k, t in enumerate(token[:, 0].tolist()):
            open_[k] = open_[k] and t != end
            if open_[k]:
                out[k].append(t)
        if not any(open_) or step + 1 == most or int(cache.start.max()) + step + 1 >= cache.context:
            break
        last = cache.step(token)
    return out


def opening_place(found, score):
    """Place of an opening with summed log-probability `score` among the beam's openings `found` of the same depth:
    1 + the number that score higher. For an opening the beam does not list (dropped on the way, or beyond its
    width); one it lists has its place in the list."""
    return 1 + sum(1 for other, _ in found if other > score + 1e-9)


def first_atom(smiles):
    """What a SMILES begins with, for the question of how arbitrary its start is: (element of the atom the text starts
    at, True when that atom has one heavy neighbour or none, number of such terminal atoms in the molecule, number of
    heavy atoms). None when the text does not parse."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    start = mol.GetAtomWithIdx(0)                                # RDKit numbers atoms in text order: atom 0 is the first written
    ends = sum(1 for a in mol.GetAtoms() if a.GetDegree() <= 1)
    return start.GetSymbol(), start.GetDegree() <= 1, ends, mol.GetNumAtoms()
