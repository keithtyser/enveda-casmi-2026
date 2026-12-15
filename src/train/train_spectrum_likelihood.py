#!/usr/bin/env python3
"""Fit the spectrum likelihood model SL (casmi.spectrum_likelihood) on the packed fitting split.

Every spectrum of every fitting molecule becomes one row (any adduct, polarity and instrument); molecules of the
evaluation panels are left out by metric key, and 3% of the rest (by a hash of the key) are held out for the loss.
Rows are encoded once into `<out>/rows.npz` (reused when present). Loss: next-token cross-entropy, weight 1 on the peak
tokens and EOS (what scoring sums), `--prefix-weight` on the structure and condition tokens.
  python tools/train_spectrum_likelihood.py --pack var/lean/e2e-v1 --out var/lean/sl/pilot [--epochs 3] [--width 512 --layers 8]
"""
import argparse
import hashlib
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from casmi import spectrum_likelihood as sl
from casmi import held_panels

PANELS = held_panels.NAMES
ARRAYS = ('peak-offsets', 'peak-mz', 'peak-intensity', 'spec-mol', 'spec-adduct', 'spec-instrument', 'spec-ce', 'spec-precursor_mz')
_state = {}


def _held(structure):
    """True when a wrong structure (SMILES, or a written 'head|SMILES') is a held panel's answer by its plain InChIKey block."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(structure.rsplit('|', 1)[-1])
    if mol is None:
        return False
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToInchiKey(mol)[:14] in _state['held_plain']


def _structures(sources):
    """Per source structure (its text, or (text, metric key)): (text, mass, texts of wrong structures for contrast rows).
    The wrong structures are same-formula structures of another identity from `_state['isomers']` when there are any
    (formula head -> [(SMILES, metric key)]), topped up with sampled one-move neighbours."""
    out = []
    form, count, isomers = _state.get('structure', 'smiles'), _state.get('negatives', 0), _state.get('isomers')
    for s in sources:
        s, own = s if isinstance(s, tuple) else (s, None)
        text = sl.structure_text(s, form)
        near = []
        if text and count and isomers is not None:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(s)
            bucket = isomers.get(sl.formula_head(mol), ())
            rng = np.random.default_rng(int(hashlib.sha1(s.encode()).hexdigest()[:8], 16))
            for k in rng.permutation(len(bucket))[:4 * count]:
                other, key = bucket[int(k)]
                written = sl.structure_text(other, form) if key != own and not _held(other) else None       # another spelling or tautomer of the answer is not a wrong structure
                if written and written != text and written not in near:
                    near.append(written)
                if len(near) == count:
                    break
        mined = []
        if text and count and _state.get('mined'):               # rivals the model itself wrote for this molecule (S227), identity checked here
            from casmi.generation_codec import identity
            for other in _state['mined'].get(text, ()):
                try:
                    same = own is None or identity(other.rsplit('|', 1)[-1])[0] == own
                except Exception:
                    same = True                                  # a key that cannot be computed: not used
                if not same and other != text and other not in mined and not _held(other):
                    mined.append(other)
        if text and count and len(near) < count:
            from rdkit import Chem
            from casmi.tree_moves import sample_neighbours
            mol = Chem.MolFromSmiles(s)
            Chem.RemoveStereochemistry(mol)
            for other in sample_neighbours(mol, count - len(near), seed=len(s)):
                key = Chem.MolToInchiKey(Chem.MolFromSmiles(other))[:14]
                written = sl.structure_text(other, form) if key not in _state['held_plain'] else None      # a panel answer is never used as a wrong arrangement
                if written:
                    near.append(written)
        if mined:                                                # mined rivals first; the others fill the remaining places
            near = list(dict.fromkeys(mined + near))[:count]
        out.append((text, sl.neutral_mass_of(text) if text else None, near))
    return out


def _init(train):
    _state['d'] = {k: np.load(Path(train) / f'{k}.npy', mmap_mode='r') for k in ARRAYS}


def _encode(spectra):
    d, texts, masses, rows = _state['d'], _state['texts'], _state['masses'], []
    for s in spectra:
        m = int(d['spec-mol'][s])
        lo, hi = int(d['peak-offsets'][s]), int(d['peak-offsets'][s + 1])
        if not texts.get(m):
            row = None
        elif _state['format'] == 3:
            row = sl.encode3(texts[m], sl.measured_mass(float(d['spec-precursor_mz'][s]), _state['adducts'][int(d['spec-adduct'][s])]), float(d['spec-precursor_mz'][s]), int(d['spec-adduct'][s]), int(d['spec-instrument'][s]), float(d['spec-ce'][s]),
                             d['peak-mz'][lo:hi], d['peak-intensity'][lo:hi], max_peaks=_state['max_peaks'], floor=_state['floor'], fine=_state['fine'], notes=_state['notes'], marker=_state.get('marker', ''))
        elif _state['format'] == 2:
            row = sl.encode2(texts[m], masses[m], float(d['spec-precursor_mz'][s]), int(d['spec-adduct'][s]), int(d['spec-instrument'][s]), float(d['spec-ce'][s]),
                             d['peak-mz'][lo:hi], d['peak-intensity'][lo:hi], max_peaks=_state['max_peaks'], floor=_state['floor'], fine=_state['fine'], notes=_state['notes'])
            near = _state.get('near', {}).get(m)
            if row is not None and near:                         # the same spectrum under one of the molecule's one-move neighbours (same formula, same mass)
                other = sl.encode2(near[int(s) % len(near)], masses[m], float(d['spec-precursor_mz'][s]), int(d['spec-adduct'][s]), int(d['spec-instrument'][s]), float(d['spec-ce'][s]),
                                   d['peak-mz'][lo:hi], d['peak-intensity'][lo:hi], max_peaks=_state['max_peaks'], floor=_state['floor'], fine=_state['fine'], notes=_state['notes'])
                rows.append((s, m, row, other))
                continue
        else:
            row = sl.encode(texts[m], masses[m], int(d['spec-adduct'][s]), int(d['spec-instrument'][s]), float(d['spec-ce'][s]),
                            d['peak-mz'][lo:hi], d['peak-intensity'][lo:hi], max_peaks=_state['max_peaks'], floor=_state['floor'])
        rows.append((s, m, row, None))
    return rows


def build_rows(pack, out, workers, limit=0, seed=0, max_peaks=sl.MAX_PEAKS, floor=sl.FLOOR, fmt=1, fine=False, notes=False, structure='smiles', negatives=0, split='train', marker='', isomers_from=None, mined_from=None):
    _state['structure'], _state['negatives'], _state['held_plain'] = structure, negatives if fmt == 2 else 0, set()      # before the first pool: its workers inherit them
    _state['marker'] = marker
    if marker and fmt != 3:
        raise SystemExit('--marker is written in spectrum-first rows (--format 3)')
    train = Path(pack) / split
    molecules = json.loads((train / 'molecules.json').read_text())
    held, rosters = set(), [Path(pack) / panel / 'molecules.json' for panel in PANELS] + [held_panels.SEALED / 'molecules.json']
    for roster in rosters:
        held |= {m['metric_key'] for m in json.loads(roster.read_text())}
    if _state['negatives']:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        for roster in rosters:
            for m in json.loads(roster.read_text()):
                mol = Chem.MolFromSmiles(m['source'])
                if mol is not None:
                    Chem.RemoveStereochemistry(mol)
                    _state['held_plain'].add(Chem.MolToInchiKey(mol)[:14])
    spec_mol = np.load(train / 'spec-mol.npy')
    wanted = np.unique(spec_mol)
    wanted = wanted[[molecules[m]['metric_key'] not in held for m in wanted]]
    if limit:
        wanted = np.sort(np.random.default_rng(seed).choice(wanted, min(limit, len(wanted)), replace=False))
    chunks = np.array_split(wanted, max(1, workers * 8))
    _state['isomers'] = None
    if isomers_from and _state['negatives']:                    # same-formula structures of a checked corpus as wrong structures (S225)
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        _state['isomers'] = {}
        for line in Path(isomers_from).open():
            smiles, key = line.rstrip('\n').split('\t')
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and key not in held:
                _state['isomers'].setdefault(sl.formula_head(mol), []).append((smiles, key))
    _state['mined'] = None
    if mined_from and _state['negatives']:
        _state['mined'] = {}
        for path in mined_from:
            for line in Path(path).open():
                record = json.loads(line)
                if record['rivals'] and record['label']:
                    _state['mined'][record['label']] = record['rivals']
    with Pool(workers) as pool:
        parts = pool.map(_structures, [[(molecules[m]['source'], molecules[m]['metric_key']) for m in c] for c in chunks])
    texts, masses, near = {}, {}, {}
    for c, part in zip(chunks, parts):
        for m, (text, mass, others) in zip(c, part):
            if text:
                texts[int(m)], masses[int(m)] = text, mass
                if others:
                    near[int(m)] = others
    _state['near'] = near
    spectra = np.flatnonzero(np.isin(spec_mol, np.asarray(sorted(texts), dtype=spec_mol.dtype)))
    _state['texts'], _state['masses'] = texts, masses          # inherited by the forked workers
    _state['adducts'] = json.loads((Path(pack) / 'vocabulary.json').read_text())['adducts']
    _state['max_peaks'], _state['floor'], _state['format'], _state['fine'], _state['notes'] = max_peaks, floor, fmt, fine, notes
    jobs = np.array_split(spectra, max(1, workers * 16))
    tokens, offsets, starts, owners = [], [0], [], []
    wrong, wrong_offsets, wrong_starts = [], [0], []             # beside every row: the same spectrum under a one-move neighbour, or nothing
    with Pool(workers, initializer=_init, initargs=(str(train),)) as pool:
        for rows in pool.imap(_encode, jobs, chunksize=1):
            for s, m, row, other in rows:
                if row is None:
                    continue
                tokens.append(row[0]); offsets.append(offsets[-1] + len(row[0])); starts.append(row[1]); owners.append(m)
                if _state['negatives']:
                    piece = other[0] if other is not None else row[0][:0]
                    wrong.append(piece); wrong_offsets.append(wrong_offsets[-1] + len(piece)); wrong_starts.append(other[1] if other is not None else 0)
    if _state['negatives']:
        np.savez(out / 'neg.npz', tokens=np.concatenate(wrong).astype(np.int32 if notes else np.int16), offsets=np.asarray(wrong_offsets, np.int64), starts=np.asarray(wrong_starts, np.int32))
    owners = np.asarray(owners, np.int64)
    name = lambda m: molecules[m]['metric_key'] or molecules[m]['source']      # a pack without metric keys (synthetic) hashes the structure text
    validation = np.asarray([int(hashlib.sha1(name(m).encode()).hexdigest(), 16) % 100 < 3 for m in owners], bool)
    np.savez(out / 'rows.npz', tokens=np.concatenate(tokens).astype(np.int32 if notes else np.int16), offsets=np.asarray(offsets, np.int64),
             starts=np.asarray(starts, np.int32), owners=owners, validation=validation)
    sizes = np.diff(np.asarray(offsets)) - np.asarray(starts) - 1
    if fmt == 3:                                                 # spectrum first: the peaks end three tokens before the scored part
        sizes = np.asarray(starts) - 3 - (1 + sl.PREFIX2)
    if notes:
        every = np.concatenate(tokens) >> sl.NOTE_SHIFT
    report = dict(format=fmt, structure=structure, **(dict(split=split, marker=marker) if split != 'train' or marker else {}), **(dict(contrast_rows=int((np.diff(np.asarray(wrong_offsets)) > 0).sum()), neighbours_per_molecule=negatives) if _state['negatives'] else {}),
                  fine=bool(fine), notes=bool(notes), **(dict(peaks_with_a_carbon_note=int(((every & 63) > 0).sum()), peaks_with_a_plus_two_note=int(((every >> 6) > 0).sum())) if notes else {}), max_peaks=max_peaks, floor=floor, rows_at_the_peak_cap=int((sizes >= 3 * max_peaks).sum()), mean_peaks=round(float(sizes.mean() / 3), 2),
                  molecules_kept=len(texts), molecules_held_out_panels=len(held & {molecules[m]['metric_key'] for m in np.unique(spec_mol)}),
                  rows=len(starts), rows_validation=int(validation.sum()), spectra_considered=int(len(spectra)))
    (out / 'rows.json').write_text(json.dumps(report, indent=1))
    return report


def spectrum_first(source, main_format):
    """Whether a batch's rows are spectrum-first (format 3): a stream's own format, or the main rows' when the batch is
    the main set's (source None). Label dropout and input noise go by this; a format-3 main set (long10's no-noise
    recipe) once got neither, because only streams were checked."""
    return (main_format if source is None else source.fmt) == 3


def cycle_progress(step, cycle):
    """Share of the current cosine cycle that is done before update `step` (updates counted from 0): 0 at the first
    update of a cycle, (cycle - 1) / cycle at its last, so a checkpoint kept after a multiple of `cycle` updates holds
    weights that were just cooled, and the next update starts at the full rate again."""
    return (step % cycle) / cycle


def lr_share(step, warmup, final_lr, progress):
    """Share of the learning rate at an update: linear warm-up, then a cosine from 1 to `final_lr` over `progress` 0..1."""
    return min(1., (step + 1) / warmup) * (final_lr + (1 - final_lr) * .5 * (1 + math.cos(math.pi * progress)))


def newton_schulz(g, steps=5, polish=0, fused=False):
    """Approximately the nearest semi-orthogonal matrix to g. `steps` fast quintic Newton-Schulz steps as in Muon
    (coefficients 3.4445, -4.7750, 2.0315; bfloat16 on a GPU; the product is taken on the short side): they bring
    singular values near 1 quickly but do not converge, leaving a band of about 0.68 to 1.13 once enough steps have
    run. `polish` further steps of the classical cubic X <- 1.5 X - 0.5 (X X^T) X, in the same precision, pull that
    band onto 1 (two steps: 0.97 to 1.00). The recipe of the owner's other project, measured there on real momentum
    buffers (2026-11-13): 8 fast steps, because 5 left attention query matrices with 17 to 76% of directions under
    half strength, then 2 cubic steps. A direction the gradient hardly has stays small either way.

    fused: the same polynomials with each "scale, multiply, add" taken as one product-and-add call (torch.addmm /
    baddbmm: beta * input + alpha * (a @ b)), so a step is three calls and no separate elementwise passes. The same
    arithmetic; a sum is rounded once where the plain form rounds the product and then the sum."""
    import torch
    x = g.bfloat16() if g.is_cuda else g.float()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if fused:
        product = torch.baddbmm if x.dim() == 3 else torch.addmm
        for _ in range(steps):
            s = x @ x.mT
            x = product(x, product(s, s, s, beta=-4.7750, alpha=2.0315), x, beta=3.4445, alpha=1.)
        for _ in range(polish):
            x = product(x, x @ x.mT, x, beta=1.5, alpha=-.5)
        return (x.mT if tall else x).to(g.dtype)
    for _ in range(steps):
        s = x @ x.mT
        x = 3.4445 * x + (-4.7750 * s + 2.0315 * s @ s) @ x
    for _ in range(polish):
        x = 1.5 * x - .5 * (x @ x.mT) @ x
    return (x.mT if tall else x).to(g.dtype)


def Muon(params, lr=.02, momentum=.95, steps=5, weight_decay=0., polish=0, together=0, fused=False):
    """Muon (Jordan et al., 2024) for weight matrices: Nesterov momentum, then the update is orthogonalised; decoupled weight decay.

    together: orthogonalise up to this many matrices of one shape in one stacked Newton-Schulz call (0: one matrix at a
    time). The same arithmetic per matrix (norms and products are taken over the last two dimensions); the stacked
    products may round differently in the last bit."""
    import torch

    class _Muon(torch.optim.Optimizer):
        def __init__(self):
            super().__init__(list(params), dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                if together:
                    by_shape = {}
                    for p in group['params']:
                        if p.grad is not None:
                            by_shape.setdefault(tuple(p.shape), []).append(p)
                    for same in by_shape.values():
                        for first in range(0, len(same), together):
                            some, blended = same[first:first + together], []
                            for p in some:
                                state = self.state[p]
                                if 'buffer' not in state:
                                    state['buffer'] = torch.zeros_like(p.grad)
                                buffer = state['buffer'].lerp_(p.grad, 1 - group['momentum'])
                                blended.append(p.grad.lerp(buffer, group['momentum']))
                            updates = newton_schulz(torch.stack(blended), steps, polish, fused)
                            del blended
                            for p, update in zip(some, updates.unbind(0)):
                                if group['weight_decay']:
                                    p.mul_(1 - group['lr'] * group['weight_decay'])
                                p.add_(update, alpha=-group['lr'] * max(1., p.size(-2) / p.size(-1)) ** .5)
                    continue
                for p in group['params']:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if 'buffer' not in state:
                        state['buffer'] = torch.zeros_like(p.grad)
                    buffer = state['buffer'].lerp_(p.grad, 1 - group['momentum'])
                    update = newton_schulz(p.grad.lerp(buffer, group['momentum']), steps, polish, fused)
                    if group['weight_decay']:
                        p.mul_(1 - group['lr'] * group['weight_decay'])
                    p.add_(update, alpha=-group['lr'] * max(1., p.size(-2) / p.size(-1)) ** .5)

    return _Muon()


def batch_plan(indices, lengths, bucket, budget, rng, keep_partial=False, carry=False):
    """[(width, row indices)]: rows grouped by length rounded up to `bucket`, a fixed number of rows per width
    (budget // width, so a compiled model sees few shapes), in shuffled order. A width's last short group is dropped
    unless `keep_partial`; a width class with fewer rows than one group is then never fitted.

    carry (--carry-rows): no row is left out of a pass. Going from the narrowest width up, the rows a width cannot put
    into a full group (its remainder, or all of it when it is rarer than one group) join the next wider width and are
    padded up to it; what is left at the widest width is one smaller batch. Narrow buckets then cost no rows: only
    the few carried rows carry extra padding."""
    width = np.minimum(int(lengths.max()), -(-lengths[indices] // bucket) * bucket)
    out = []
    if carry and not keep_partial:
        widths, left = np.unique(width), indices[:0]
        for k, w in enumerate(widths):
            rows = rng.permutation(np.concatenate([left, indices[width == w]]))
            size = max(1, budget // int(w))
            stop = len(rows) if k == len(widths) - 1 else len(rows) - len(rows) % size
            out += [(int(w), rows[i:i + size]) for i in range(0, stop, size)]
            left = rows[stop:]
        rng.shuffle(out)
        return out
    for w in np.unique(width):
        rows = rng.permutation(indices[width == w])
        size = max(1, budget // int(w))
        stop = len(rows) if keep_partial else len(rows) - len(rows) % size
        out += [(int(w), rows[i:i + size]) for i in range(0, stop, size)]
    rng.shuffle(out)
    return out


def family_plan(indices, groups, lengths, bucket, budget, rng, times=1, keep_partial=False):
    """[(width, row indices)] for an isomer-family stream (--family-stream): a family's rows (one `groups` id) sit in
    consecutive places, so same-formula siblings share a batch. Each family takes one width, its longest row rounded up
    to `bucket` (`lengths` must already cover a pair's other row); within a width the families come in shuffled order,
    each family's rows shuffled, and are cut into groups of budget // (width * times) rows (times 2 for pair batches,
    whose rows are scored twice), the fixed rows-per-width of batch_plan, so a compiled model sees no new shapes. A family
    may run on into the next batch of its width; a width's last short group is dropped unless `keep_partial`."""
    indices = np.asarray(indices)
    if not len(indices):
        return []
    order = indices[np.argsort(groups[indices], kind='stable')]
    first = np.flatnonzero(np.r_[True, np.diff(groups[order]) != 0])
    families = np.split(order, first[1:])
    width = np.asarray([min(int(lengths.max()), -(-int(lengths[f].max()) // bucket) * bucket) for f in families])
    out = []
    for w in np.unique(width):
        members = [families[k] for k in rng.permutation(np.flatnonzero(width == w))]
        rows = np.concatenate([rng.permutation(f) for f in members])
        size = max(1, budget // (int(w) * times))
        stop = len(rows) if keep_partial else len(rows) - len(rows) % size
        out += [(int(w), rows[i:i + size]) for i in range(0, stop, size)]
    rng.shuffle(out)
    return out


def piece_bounds(rows, pieces):
    """[(first, stop)]: `rows` rows as at most `pieces` consecutive runs whose sizes differ by at most one."""
    pieces = max(1, min(int(pieces), int(rows)))
    cut = [k * rows // pieces for k in range(pieces + 1)]
    return [(cut[k], cut[k + 1]) for k in range(pieces)]


def split_backward(nll_of, weight, pieces):
    """The backward pass of one batch in `pieces` passes over consecutive rows (--accumulate), for a card that cannot
    hold the batch's activations at once. Each pass divides by the weight of the WHOLE batch, so the gradients add up
    to those of (nll * weight).sum() / weight.sum() taken in one pass: the same rows, the same normalisation, and the
    caller still takes one clipping, one optimizer and one averaging step. nll_of(first, stop): the per-token loss of
    rows first..stop. Returns the batch's loss, detached. Dropout is drawn per pass: another draw of the same loss."""
    whole = weight.sum()
    total = None
    for first, stop in piece_bounds(len(weight), pieces):
        part = (nll_of(first, stop) * weight[first:stop]).sum() / whole
        part.backward()
        total = part.detach() if total is None else total + part.detach()
    return total


def token_nll(net, x, kind, dtype, states=False):
    """Next-token loss at every position of a padded batch, before weights, with the logits and targets (the trainer's
    loss; float32 runs without autocast, for cards without bfloat16). states: also the model's normalised states
    (long10's next-latent loss), as a fourth value."""
    import torch
    import torch.nn.functional as F
    with torch.autocast(kind, dtype=dtype, enabled=dtype != torch.float32):
        logits = net(x[:, :-1], states=True) if states else net(x[:, :-1])
    if states:
        logits, held = logits
    target = x[:, 1:] & sl.TOKEN_MASK
    nll = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction='none').view(target.shape)
    return (nll, logits, target, held) if states else (nll, logits, target)


def data_key(path):
    """A row set's name independent of where it is mounted: the folder and its parent ('sl2/p2s-np', 'lib1/p2s-np')."""
    return '/'.join(Path(path).parts[-3:-1])


def data_print(tokens, offsets, validation, **more):
    """Fingerprints of a row set's tokens, offsets and held-out mask (blake2b of the bytes, 16 bytes each); a resume
    compares them so a checkpoint never silently continues on other rows or masks (training audit 2026-11-16, finding 10:
    the 316M's leak repair was lost in a migration and nothing noticed). `more`: further named inputs, every one recorded
    even when None (so one added later is a change): starts, owners, the quarantine mask `excluded`, NP flags, and for a
    view stream (Astra's final review, finding 7) its vocabulary and the sampler's options; an array by its bytes and
    dtype, anything else by its JSON."""
    import hashlib
    def h(x, typed=True):                                        # the array's own buffer (no copy of a 9 GB stream): the digest of its bytes
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            digest = hashlib.blake2b(memoryview(np.ascontiguousarray(x)).cast('B'), digest_size=16)
            if typed:                                            # the three first parts as before (prints of checkpoints written earlier)
                digest.update(f'{x.dtype} {x.shape}'.encode())
            return digest.hexdigest()
        return hashlib.blake2b(json.dumps(x, sort_keys=True, default=str).encode(), digest_size=16).hexdigest()
    return dict(tokens=h(tokens, False), offsets=h(offsets, False), validation=h(validation, False), **{k: h(v) for k, v in more.items()})


class RowsFile:
    """An opened rows.npz whose `tokens` may be memory-mapped (stored members only); other arrays are read as usual."""

    def __init__(self, path, mmap=False):
        self.path, self.z, self.mmap = path, np.load(path), mmap
        self.files = self.z.files

    def __contains__(self, key):
        return key in self.z.files

    def __getitem__(self, key):
        if key == 'tokens' and self.mmap:
            import zipfile
            with zipfile.ZipFile(self.path) as zf:
                info = zf.getinfo('tokens.npy')
            if info.compress_type == 0:
                with open(self.path, 'rb') as f:
                    f.seek(info.header_offset)
                    local = f.read(30)
                    f.seek(info.header_offset + 30 + int.from_bytes(local[26:28], 'little') + int.from_bytes(local[28:30], 'little'))
                    version = np.lib.format.read_magic(f)
                    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(f)
                    offset = f.tell()
                return np.memmap(self.path, dtype=dtype, mode='r', offset=offset, shape=shape, order='F' if fortran else 'C')
        return self.z[key]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.z.close()


def quarantine(z, rows):
    """The quarantine mask of an opened rows.npz (`excluded`, row-aligned, True: never fitted, never in a held-out probe,
    never cut into views; agreed with agent masstail, Nov 17 2026, Astra's final review finding 4), None when the set has none."""
    if 'excluded' not in z.files:
        return None
    excluded = np.asarray(z['excluded'], bool)
    if excluded.shape != (rows,):
        raise SystemExit(f'excluded has shape {excluded.shape}, not one flag per row ({rows})')
    return excluded


def split(validation, excluded=None):
    """(fitted rows, held-out rows): quarantined rows are in neither, whatever their validation flag."""
    validation = np.asarray(validation, bool)
    kept = np.ones_like(validation) if excluded is None else ~np.asarray(excluded, bool)
    return np.flatnonzero(~validation & kept), np.flatnonzero(validation & kept)


def data_changes(saved, now):
    """['<set>: tokens, validation', ...] for row sets in both the checkpoint and this run whose fingerprints differ.
    Sets only on one side are a mixture change (that is what --fresh-pass is for), not listed here."""
    if not saved:
        return []
    out = []
    for key in sorted(set(saved) & set(now)):                    # every part the checkpoint recorded (an older one: tokens, offsets, validation)
        parts = [part for part in saved[key] if saved[key].get(part) != now[key].get(part)]
        if parts:
            out.append(f'{key}: {", ".join(parts)}')
    return out


def held_measure(nll_of, groups):
    """The held-out measure. groups: the main rows' batches, then each stream's batches or None; a batch is (x, scored),
    scored = (weight == 1) as floats. Returns (main loss a scored token, [each stream's, 4 places, or None])."""
    import torch
    sums = []
    with torch.no_grad():
        for batches in groups:
            if batches is None:
                sums.append(None)
                continue
            total, count = 0., 0.
            for x, scored in batches:
                nll = nll_of(x)
                total += float((nll * scored).sum()); count += float(scored.sum())
            sums.append((total, count))
    (total, count), rest = sums[0], sums[1:]
    return total / count, [None if s is None else round(s[0] / max(s[1], 1.), 4) for s in rest]


def save_snapshot(out, state):
    """--snapshots: the evaluated weights of `state` (a checkpoint's `model`, `config`, `step`, `held_peak_nll`, `args`,
    `data`) as <out>/snapshots/step-<step>.pt in float16, without the optimiser or the live weights; written to a .tmp
    and renamed (a reader never sees half a file), never pruned. A tensor that float16 cannot hold (|w| >= 60,000) and
    integer buffers keep their own type. Readers load it like any checkpoint (load_state_dict casts to the model's
    float32). Returns (path, bytes)."""
    import torch
    folder = Path(out) / 'snapshots'
    folder.mkdir(parents=True, exist_ok=True)
    weights = {}
    for k, v in state['model'].items():
        v = v.detach()
        small = v.is_floating_point() and (v.numel() == 0 or float(v.abs().max()) < 6e4)
        weights[k] = v.to('cpu', torch.float16 if small else v.dtype).clone()
    path = folder / f"step-{state['step']}.pt"
    tmp = path.with_name(path.name + '.tmp')
    torch.save(dict(model=weights, config=state['config'], step=state['step'], held_peak_nll=state['held_peak_nll'], args=state['args'], data=state['data'],
                    snapshot=dict(dtype='float16', of='model', note='weights only; the run continues from latest.pt / step-N.pt')), tmp)
    tmp.replace(path)
    return path, path.stat().st_size


def export_held(path, groups, meta):
    """--export-held: the held-out measure's batches as made (tokens int32, scored positions bool), for --eval-only."""
    arrays, counts = {}, []
    for g, batches in enumerate(groups):
        if batches is None:
            counts.append(-1)
            continue
        k = 0
        for x, scored in batches:
            arrays[f'x{g}_{k}'] = x.cpu().numpy().astype(np.int32)
            arrays[f'm{g}_{k}'] = scored.cpu().numpy() == 1.
            k += 1
        counts.append(k)
    np.savez_compressed(path, counts=np.asarray(counts), meta=np.asarray(json.dumps(meta)), **arrays)
    return counts


def eval_held(a):
    """--eval-only: the held-out measure of a checkpoint (or a weights file of tools/held_weights.py) on --held-file's
    batches, without the rows: the averaged weights (held_*) and the live ones (live_*), as the trainer prints them."""
    import torch
    started = time.time()
    with np.load(a.held_file) as z:
        counts, meta = z['counts'], json.loads(str(z['meta']))
        saved = [None if c < 0 else [(z[f'x{g}_{k}'], z[f'm{g}_{k}']) for k in range(c)] for g, c in enumerate(counts)]
    state = torch.load(a.weights, map_location='cpu', weights_only=False)
    live = state['live'] if 'live' in state else (state.get('resume') or {}).get('live')
    kind = a.device.split(':')[0]
    if kind == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    dtype = getattr(torch, a.eval_dtype)
    model = sl.build_model(**state['config']).to(a.device).eval()

    def groups():
        for g in saved:
            yield None if g is None else ((torch.as_tensor(x, device=a.device).long(), torch.as_tensor(m, device=a.device).float()) for x, m in g)
    out = dict(step=state['step'])
    for name, weights in (('held', state['model']), ('live', live)):
        if a.eval_which not in ('both', name) or weights is None:
            continue
        model.load_state_dict(weights)
        nll, of_streams = held_measure(lambda x: token_nll(model, x, kind, dtype)[0], groups())
        out.update({f'{name}_peak_nll': round(nll, 4), f'{name}_streams': of_streams})
    out.update(streams=meta.get('names'), eval_dtype=a.eval_dtype, device=torch.cuda.get_device_name(a.device) if kind == 'cuda' else kind,
               evaluation_seconds=round(time.time() - started, 1))
    print(json.dumps(out), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pack', default='var/lean/e2e-v1')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--epochs', type=float, default=3.)
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--layers', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.)
    p.add_argument('--budget', type=int, default=48000, help='padded tokens per update')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--prefix-weight', type=float, default=.1)
    p.add_argument('--opening-tokens', type=int, default=0, help='S255: weight the loss on the first this many tokens after the formula bar of a row\'s scored part by --opening-weight (training only; rows without a bar in their scored part are unchanged; scheme 2: the tokens after SMILES)')
    p.add_argument('--opening-weight', type=float, default=1., help='with --opening-tokens: the factor on those positions')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--held-every', type=int, default=0, help='score the held-out rows only every this many updates (0: at every --eval-every); saving stays at --eval-every')
    p.add_argument('--export-held', type=Path, help='write the held-out measure\'s batches (main probe, each stream\'s first --stream-held held-out rows) to this .npz and exit')
    p.add_argument('--eval-only', action='store_true', help='score --weights on --held-file\'s batches (no rows are loaded), print the held-out JSON line and exit')
    p.add_argument('--held-file', type=Path, help='with --eval-only: a file of --export-held')
    p.add_argument('--weights', type=Path, help='with --eval-only: a checkpoint, or a weights file of tools/held_weights.py')
    p.add_argument('--eval-dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16', help='with --eval-only: autocast type (float32: none)')
    p.add_argument('--eval-which', choices=('both', 'held', 'live'), default='both', help='with --eval-only: the averaged weights (held), the live ones, or both')
    p.add_argument('--stream-held', type=int, default=3000, help='held-out rows of each --stream scored at every evaluation (its first ones); the main rows keep their own 5,000-row sample')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--rows-only', action='store_true')
    p.add_argument('--max-peaks', type=int, default=sl.MAX_PEAKS)
    p.add_argument('--floor', type=float, default=sl.FLOOR)
    p.add_argument('--limit-molecules', type=int, default=0, help='smoke tests: this many fitting molecules')
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-steps', type=int, default=0, help='smoke tests: stop after this many updates')
    p.add_argument('--max-minutes', type=float, default=0., help='fixed-time experiment: train this many minutes after the --warm-steps updates (the schedule follows time, not updates)')
    p.add_argument('--optimizer', choices=['adamw', 'muon'], default='adamw', help='muon: orthogonalised momentum on the weight matrices, AdamW on the rest')
    p.add_argument('--muon-lr', type=float, default=.02)
    p.add_argument('--muon-steps', type=int, default=5, help='fast Newton-Schulz steps (8 in the recipe with polishing)')
    p.add_argument('--muon-polish', type=int, default=0, help='cubic Newton-Schulz steps after the fast ones, so the orthogonalised update has singular values at 1 and not in a band around it (2 in that recipe)')
    p.add_argument('--muon-together', type=int, default=0, help='orthogonalise up to this many weight matrices of one shape in one stacked Newton-Schulz call (0: one at a time); the same update, fewer kernel launches')
    p.add_argument('--muon-fused', action='store_true', help='Newton-Schulz with each scale-multiply-add as one addmm call: the same steps, fewer passes over the matrices (sums rounded once)')
    p.add_argument('--accumulate', type=int, default=1, help='take each update in this many backward passes over consecutive rows of its batch (one clipping, optimizer and averaging step): the batch plan, the rows of an update and its normalisation are those of --budget, the memory is that of --budget / N. For a 24 GB card. Not with contrast updates')
    p.add_argument('--compile', action='store_true', help='torch.compile the model (fixed batch shapes per length bucket)')
    p.add_argument('--compile-mode', default='default', help='torch.compile mode: default, reduce-overhead, max-autotune, max-autotune-no-cudagraphs')
    p.add_argument('--bucket', type=int, default=32, help='row lengths are padded up to a multiple of this')
    p.add_argument('--carry-rows', action='store_true', help='no row is left out of a pass: rows a width cannot put into a full batch join the next wider width, the widest leftover is one smaller batch (so narrow buckets cost no rows); another batch plan: with --resume give --fresh-pass')
    p.add_argument('--rope', action='store_true')
    p.add_argument('--zero-init', action='store_true')
    p.add_argument('--swiglu', action='store_true')
    p.add_argument('--rmsnorm', action='store_true')
    p.add_argument('--qk-norm', action='store_true')
    p.add_argument('--head-widths', help="unequal attention heads, e.g. 256,128,64,8x8 (AxB: A heads of width B); replaces --heads")
    p.add_argument('--gaussian-sine', action='store_true', help='feed-forward v * exp(-w^2/2) * sin(u), parameters matched to swiglu')
    p.add_argument('--relations', action='store_true', help='typed mass-difference relations between peaks as attention biases (format 2)')
    p.add_argument('--relation-layers', type=int, default=0, help='with --relations: only this many layers from the bottom get the biases (0: all)')
    p.add_argument('--fine', action='store_true', help='when building rows (format 2): m/z to ten-thousandths, one 10,000-value token in place of the thousandths token')
    p.add_argument('--rows', type=Path, help='read rows.npz and rows.json from this folder instead of --out')
    p.add_argument('--negatives', type=int, default=0, help='when building format-2 rows: also write neg.npz, the same spectrum under one of this many sampled one-move neighbours of the structure (casmi.tree_moves), row for row')
    p.add_argument('--negatives-from', type=Path, help='with --negatives: a file of SMILES, tab, metric key (tools/build_structure_corpus.py targets.tsv); the wrong structures are then same-formula structures of it with another key, one-move neighbours only where it has too few')
    p.add_argument('--negatives-mined', type=Path, action='append', help='with --negatives: JSON lines of tools/mine_written_rivals.py (repeatable); mined rivals come first among the wrong structures of a molecule (the others fill the remaining places), after their metric keys are checked against the label')
    p.add_argument('--contrast', type=Path, help='neg.npz built beside the rows: on a share of updates the row and its neighbour row are both scored and the neighbour must score lower')
    p.add_argument('--contrast-share', type=float, default=.25, help='share of updates that carry the contrast (they use half the rows, twice)')
    p.add_argument('--contrast-weight', type=float, default=1.)
    p.add_argument('--structure', default='smiles', help='when building rows: how a structure is written: smiles, or tree:<heaviest|spine|branching|centre>[:masses] (S218)')
    p.add_argument('--notes', action='store_true', help='when building rows (format 2 or 3): isotope annotations per peak, carbons implied by a +1 partner and the element of a +2 partner')
    p.add_argument('--ema', type=float, default=0., help='decay of the averaged weights that are evaluated and saved (0: off)')
    p.add_argument('--warm-steps', type=int, default=100, help='updates left out of the throughput count')
    p.add_argument('--eval-live', action='store_true', help='with --ema: every evaluation also scores the weights being fitted (live_peak_nll, live_streams on the evaluation line); the averaged weights stay what is saved and read')
    p.add_argument('--eval-compiled', action='store_true', help='with --compile: held-out losses through the compiled model (eval mode, one extra compilation) instead of the eager one; the same losses, faster')
    p.add_argument('--ema-foreach', action='store_true', help='with --ema: update the averaged weights with one multi-tensor lerp instead of a loop over tensors (the same values)')
    p.add_argument('--profile-steps', type=int, default=0, help='speed work: profile this many updates (from 10 after --warm-steps) into profile.txt / profile.json in --out')
    p.add_argument('--format', type=int, choices=[1, 2, 3], default=1, help='2: precursor m/z slot and unknown tokens (rows without a structure, label dropout); 3: the other order, spectrum then structure (the scored part is the structure)')
    p.add_argument('--weight-decay', type=float, default=.1)
    p.add_argument('--init-weights', type=Path, help='start from these weights (a checkpoint\'s model), with a fresh optimiser, schedule and pass (not with --resume)')
    p.add_argument('--lora-rank', type=int, default=0, help='casmi.lora: freeze the model and fit low-rank adapters of this rank on each block\'s projections (0: off)')
    p.add_argument('--lora-alpha', type=float, default=0., help='with --lora-rank: the adapters\' alpha (update scale alpha / rank; 0: the rank)')
    p.add_argument('--lora-targets', default='attn,mlp', help='with --lora-rank: attn, mlp or both')
    p.add_argument('--lora-dropout', type=float, default=0.)
    p.add_argument('--lora-weight-decay', type=float, default=0., help='with --lora-rank: AdamW weight decay of the adapters (the frozen base has none)')
    p.add_argument('--exclude-rows', type=Path, help='an .npz of boolean masks, one per rows.npz path as given (main, --stream, --family-stream folder/rows.npz): masked rows are quarantined like a set\'s own `excluded` (never fitted or probed); the files stay untouched')
    p.add_argument('--probe-rows', type=int, default=5000, help='held-out main rows scored at each evaluation (smoke tests on a CPU: a few)')
    p.add_argument('--mmap-rows', action='store_true', help='memory-map the token arrays of stored (uncompressed) rows.npz files instead of reading them into memory')
    p.add_argument('--final-lr', type=float, default=.1, help='share of the learning rate left at the end of the cosine')
    p.add_argument('--keep-every', type=int, default=0, help='also keep a checkpoint every this many updates (step-N.pt)')
    p.add_argument('--resume', type=Path, help='continue from a latest.pt or step-N.pt: live and averaged weights, optimiser state, position in the pass, random state')
    p.add_argument('--accept-data-change', action='store_true', help='with --resume: continue although a row set\'s tokens, offsets or held-out mask differ from those the checkpoint was fitted on (refused otherwise)')
    p.add_argument('--fresh-pass', action='store_true', help='with --resume: start a new pass over the main rows instead of continuing at the saved position (use when the streams or their shares changed)')
    p.add_argument('--cycle-updates', type=int, default=0, help='the cosine from the full rate to --final-lr repeats every this many updates, by update number (a run resumed at any update is at the right place in its cycle); a checkpoint kept at a multiple of it is a cooled one. Overrides --max-minutes and --schedule-updates for the schedule')
    p.add_argument('--schedule-updates', type=int, default=0, help='updates the cosine spans (default: the whole run); later updates keep --final-lr, so a run can be extended')
    p.add_argument('--drop-structure', type=float, default=0., help='format 2: share of labelled rows fitted without their structure')
    p.add_argument('--drop-instrument', type=float, default=0.)
    p.add_argument('--drop-energy', type=float, default=0.)
    p.add_argument('--drop-adduct', type=float, default=0.)
    p.add_argument('--noise-mz', type=float, default=0., help='chance per peak of moving its m/z by one mDa (one step of the fraction token), redrawn at every step, in every row that holds peaks (S233; before 2026-11-13 only the structure-first rows)')
    p.add_argument('--noise-intensity', type=float, default=0., help='chance per peak of moving its intensity one bucket')
    p.add_argument('--noise-inputs-only', action='store_true', help='peak noise only where the spectrum is the input (spectrum-first rows), not where the peaks are what the model predicts')
    p.add_argument('--mz-grid', default='', help="S294: every m/z value on a measured-noise grid per instrument class (casmi.mz_grid: 'mix:1.5,4', or 'timsTOF=mix:1,3;qtof=ppm:20;default=abs:2'), at batch time in every row, held rows too; scheme 1, not with --notes, --layout or --noise-mz. The reader takes the same grid from the checkpoint's args")
    p.add_argument('--resample', type=Path, default=None, help='replicate tables (tools/measure_replicate_noise.py): training rows are shown as another measurement drawn from them (S234; casmi.spectrum_likelihood.resample_peaks)')
    p.add_argument('--resample-share', type=float, default=1., help='share of training rows shown as a redraw, the rest as recorded')
    p.add_argument('--resample-drop', type=float, default=1., help='scale on the measured chance that a peak is absent from the redraw')
    p.add_argument('--mask-structure', type=float, default=0., help='chance per structure character of hiding it')
    p.add_argument('--peak-features', default='', help="S282: computed features of the prompt's masses and peaks (casmi.peak_features groups, comma list or 'all') through a projection that starts at zero; scheme 2, and scheme 1 (long10: casmi.peak_features1, the same groups on the 40M's tokens)")
    p.add_argument('--once-streams', default=os.environ.get('CASMI_ONCE_STREAMS', ''), help="synthetic streams with a most-uses limit: 'path:N,...' as given to --stream (owner, Nov 18: synthetic rows up to 30 uses, once a pass); a limited stream is never cycled within a pass, a row at its limit is never drawn again; the ledger (once-ledger-<stream>.npy in --out) carries over a resume. Default: $CASMI_ONCE_STREAMS")
    p.add_argument('--input-attention', choices=['causal', 'full'], default='causal', help="S298 (long11): 'full' lets the input block of every spectrum-first row (its spectra and the SEP before the mass; casmi.spectrum_likelihood.input_block_ends) attend both ways; the loss weights before each row's block end are set to 0, so nothing scored sees what follows it")
    p.add_argument('--fp-weight', type=float, default=0., help='latent1 (S301): a fingerprint head (Morgan 1,024 + MACCS, casmi.spectrum_likelihood.fingerprint_bits) read from the mean state of each main row\'s input block, fitted with BCE at this weight; needs --fp-targets. 0: no head (the model is unchanged)')
    p.add_argument('--fp-targets', type=Path, default=None, help='with --fp-weight: the bits per owner of the main rows (tools/build_fp_targets.py)')
    p.add_argument('--nce-weight', type=float, default=0., help='latent1 (S301): in-batch InfoNCE between each spectrum-first row\'s input-block mean state and its structure\'s (a structure-first prompt BOS <structure> SEP through the same model), both through trainer-side projections; rows of one structure are not each other\'s negatives. 0: off')
    p.add_argument('--nce-temperature', type=float, default=.07)
    p.add_argument('--nce-dim', type=int, default=128)
    p.add_argument('--feature-dropout', default='', help="long10, with scheme-1 --peak-features: shares of the feature columns hidden from a training row, one drawn per row and visit with equal chances, the columns drawn afresh (e.g. 0,0.2,0.4; one number: that share on every row); the projection also reads a 'not given' flag per column; reading hides nothing (casmi.peak_features1.drop_columns)")
    p.add_argument('--context', type=int, default=0, help='long10, scheme 1 with learned positions: the position table holds this many rows (0: what the rows need). A checkpoint with a shorter table keeps its rows and gets copies of trained rows after them (casmi.spectrum_likelihood.extend_positions); their optimizer moments start at zero')
    p.add_argument('--next-latent', type=int, default=0, help='long10 (NextLat, arXiv 2511.05963; casmi.next_latent): from the state at each structure position of a row\'s scored part, predict the states this many steps ahead (stop-gradient targets); training only, 0: off')
    p.add_argument('--next-latent-weight', type=float, default=.02, help='with --next-latent: weight of the mean smooth-L1 distance to the later states')
    p.add_argument('--next-latent-kl', type=float, default=.02, help='with --next-latent: weight of the KL between the next-token distributions of the later state and of the predicted one (output layer held fixed)')
    p.add_argument('--next-latent-ramp', type=int, default=2000, help='with --next-latent: both weights rise linearly from 0 over this many updates after --cycle-origin')
    p.add_argument('--cycle-origin', type=int, default=0, help='long10: the update the warm-up, the cosine cycles of --cycle-updates and the next-latent ramp count from (a continuation that starts its own schedule); 0: update 0')
    p.add_argument('--balance-main-np', type=Path, default=None, help='with --balance-main: bool flags by owner (np.load; NP-like molecules), a share --balance-main-np-share of draws goes to them (casmi.view_sampler.balanced_rows np_flags; the instrument strata are then not kept)')
    p.add_argument('--balance-main-np-share', type=lambda s: tuple(float(x) for x in s.split('/')) if '/' in s else float(s), default=.3,
                   help="0.3: share of NP-like draws (bool flags); '0.15/0.15': shares of integer owner levels 1 and 2 (tools/mine_isomer_families.py err-owners.npy)")
    p.add_argument('--family-stream', action='append', default=[], metavar='FOLDER:SHARE[:key=value,...]',
                   help='isomer families (tools/build_isomer_streams.py; owner 2026-11-17): FOLDER holds rows.npz, rows.json and groups.npy (a family id a row); '
                        'its batches keep a family in consecutive places (family_plan). Keys: contrast=W: FOLDER/neg.npz (row for row: the same prompt, '
                        "a sibling's or a rival's structure) makes every batch of the stream a pair batch: the usual loss on the rows plus W x softplus(the row's "
                        "summed scored loss - the neg row's + margin) per scored token, the neg row never fitted as an answer; contrast=0 or none: plain rows; "
                        "margin=M (nats, default 0; beam-search optimisation pairs); norm=token (default) or event (the pair term a mean per pair). "
                        'Pair batches take the plain token loss (no next-latent terms), so they go with --next-latent')
    p.add_argument('--grouped-stream', action='append', default=[], metavar='FOLDER:SHARE[:key=value,...]',
                   help='grouped batches (casmi.grouped_batches; owner 2026-11-18: "group similar data, so it has to learn those together"): FOLDER is a pool '
                        'of tools/build_group_keys.py (rows.npz, rows.json, groups.npz); a share grouped= of every batch (0.5) comes as groups of size= '
                        '(4-8) similar molecules of keys= (formula/scaffold/npclass/specnn) drawn at keyshare= (one share a key), the rest random rows of '
                        'the batch width')
    p.add_argument('--teacher', type=Path, default=None, help='S282 group E: a checkpoint of a scheme-1 model (the 40M) whose frozen states on each P2S prompt go into the prompt tokens through a zero-started map')
    p.add_argument('--teacher-mid', type=int, default=6, help='with --teacher: the middle layer taken beside the last')
    p.add_argument('--teacher-dropout', type=float, default=.25, help='with --teacher: share of training rows without the teacher states')
    p.add_argument('--roles', action='store_true', help='scheme-2 rows (casmi.tokens2, S237): a learned embedding of what each number token is a number of (count, precursor, fragment, mass)')
    p.add_argument('--learned-positions', action='store_true', help='scheme-2 rows: a learned position table instead of the rotary positions they use by default')
    p.add_argument('--soft-intensity', help='TABLE.json:SHARE, e.g. var/lean/sl/replicate-noise.json:0.2: the target of an intensity token is (1 - SHARE) its bucket plus SHARE the partner buckets replicates show for it (scheme 2: all instruments pooled; scheme 1, S241: by the row\'s instrument class and energy stated, casmi.spectrum_likelihood.soft_intensity_nll)')
    p.add_argument('--unlabelled', type=Path, help='format 2: rows.npz of spectra without a structure (tools/build_unlabelled_rows.py)')
    p.add_argument('--unlabelled-share', type=float, default=.5, help='share of updates drawn from --unlabelled')
    p.add_argument('--split', default='train', help='when building rows: the folder of the pack to read (train; synth-np for the rule-based synthetic spectra)')
    p.add_argument('--marker', default='', help="when building spectrum-first rows: characters written after the peaks, e.g. SYNTH_RULE for spectra that were not measured (S224)")
    p.add_argument('--stream', action='append', default=[], metavar='ROWS.NPZ:SHARE', help='a further row set fitted on this share of the updates (repeatable): the other row order, structures without spectra, unlabelled or synthetic spectra')
    p.add_argument('--view-stream', action='append', default=[], metavar='ROWS.NPZ:SHARE:KIND[:key=value,...]',
                   help='a stream whose rows are made anew at every pass from spectrum-first rows with owners (casmi.view_sampler, S250; scheme 1). KIND: single or joint. Keys: balance=1|0 (molecule first), acquisitions=3, peaks=48, protect=36|none (tail coverage), policy=0.5 (share of joint views that take the reader\'s acquisitions; needs --views-vocabulary), mask=0, order=ascending|redraw, spell=BANK.npz (S257: the answer is a spelling drawn from the bank at every visit, marker RND; spellk=8 uses the bank\'s first 8, spellshare=1 is the share of visits respelled, spellmark=RND), prefix=<prefix weight of this stream; mask and order need 0>, cap=<batches made a pass; 0: all the pass needs>')
    p.add_argument('--views-vocabulary', type=Path, default=None, help='the pack vocabulary.json: its adduct names, for the reader\'s choice of acquisitions in joint views')
    p.add_argument('--balance-main', action='store_true', help='the main rows of a pass are drawn molecule first (every molecule equally often, its rows in turn, instruments keeping their share): casmi.view_sampler.balanced_rows; needs owners in rows.npz')
    p.add_argument('--layout', choices=['none', 'fixed', 'declared'], default='none', help="S272 (owner, 2026-11-14): every row as BOS TASK <task> GIVEN <boxes> WANT <outputs> END <boxes> ANSWER <answer>, wrapped when a batch is made (casmi.layout_rows; scheme 1). fixed: the boxes as parsed; declared: the given boxes in a random declared order and optional boxes left out with --box-drop (held-out rows stay fixed). The vocabulary grows by casmi.layout_rows' tokens (zero rows on --resume)")
    p.add_argument('--descriptions', action='store_true', help='with --layout: a row set with a desc.npz beside its rows.npz (S271 description boxes, row-aligned: box_tokens, box_offsets, box_kind, row_first) has them declared as given boxes after its own')
    p.add_argument('--layout-loss', choices=['prefix', 'zero'], default='prefix', help='with --layout: the declaration and box tokens are weighted as the rest of the prefix (prefix) or not at all (zero; Astra: 0.1 on a long given part is a large share of the loss)')
    p.add_argument('--box-drop', type=float, default=.15, help='with --layout declared: chance of leaving out each optional given box (MASS, SOURCE, every SPECTRUM but the first)')
    p.add_argument('--drop-every-block', action='store_true', help='--drop-instrument and --drop-energy reach every block of a spectrum-first stream row (joint rows), not the first block only (scheme 1)')
    p.add_argument('--row-log', action='store_true', help="owner, 2026-11-17 (\"just flag ones that stand out as it trains\"): record every fitted row's mean loss by token class (casmi.row_losses) in <out>/rowloss/, one .npz per --eval-every, and flag rows that stand out against their row set in the same interval (flags.tsv, kept); the loss and the fit are unchanged")
    p.add_argument('--row-log-counts', type=int, choices=(0, 1), default=0, help='with --row-log: also store the token count of each class per row (1; counts can be recomputed from the rows)')
    p.add_argument('--row-log-z', type=float, default=5., help='with --row-log: robust z (log scale, against the same row set in the same interval) at or above which a row stands out')
    p.add_argument('--row-log-excess', type=float, default=.5, help='with --row-log: and at least this many nats a token above that row set\'s median')
    p.add_argument('--row-log-keep-days', type=float, default=7., help='with --row-log: raw chunks older than this are deleted (logged); flags.tsv and summary.jsonl are kept')
    p.add_argument('--snapshots', action='store_true', help='at every evaluation also write <out>/snapshots/step-<N>.pt: the evaluated weights in float16, no optimiser state, '
                   'atomically, never pruned (owner, 2026-11-17: "every time we do an eval, keep that copy on record", "incase we overtrain")')
    a = p.parse_args()
    if a.eval_only:
        return eval_held(a)
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows_at = a.rows or a.out
    if not (rows_at / 'rows.npz').exists():
        if a.fine and a.format == 1:
            raise SystemExit('--fine needs --format 2 or 3')
        print('rows', json.dumps(build_rows(a.pack, rows_at, a.workers, a.limit_molecules, a.seed, a.max_peaks, a.floor, a.format, a.fine, a.notes, a.structure, a.negatives, a.split, a.marker, a.negatives_from, a.negatives_mined)), 'seconds', round(time.time() - started), flush=True)
    if a.rows_only:
        return
    import torch
    import torch.nn.functional as F
    exclude_masks = {}
    if a.exclude_rows is not None:
        with np.load(a.exclude_rows) as zx:
            exclude_masks = {k: zx[k].astype(bool) for k in zx.files}

    masks_used = set()

    def excluding(path, excluded, rows):
        mask = exclude_masks.get(str(path))
        if mask is None:
            return excluded
        masks_used.add(str(path))
        if mask.shape != (rows,):
            raise SystemExit(f'--exclude-rows: {path} has {rows} rows, its mask {mask.shape}')
        print('excluded rows', json.dumps(dict(rows=str(path), masked=int(mask.sum()), quarantined_before=int(excluded.sum()) if excluded is not None else 0)), flush=True)
        return mask if excluded is None else (excluded | mask)
    with RowsFile(rows_at / 'rows.npz', a.mmap_rows) as z:
        tokens, offsets, starts, validation = z['tokens'], z['offsets'], z['starts'], z['validation']
        owners_main = z['owners'] if 'owners' in z.files else None
        excluded_main = excluding(rows_at / 'rows.npz', quarantine(z, len(starts)), len(starts))
    np_main = None
    if a.balance_main_np is not None:                            # long10: NP-like molecules get a share of the main rows' draws
        if not a.balance_main:
            raise SystemExit('--balance-main-np goes with --balance-main')
        np_main = np.load(a.balance_main_np)
    data_prints = {data_key(rows_at / 'rows.npz'): data_print(tokens, offsets, validation, starts=starts, owners=owners_main, excluded=excluded_main,
                                                              np=np_main, np_share=a.balance_main_np_share if np_main is not None else None)}
    lengths = np.diff(offsets)
    rng = np.random.default_rng(a.seed)
    fit, held = split(validation, excluded_main)
    probe = rng.choice(held, min(a.probe_rows, len(held)), replace=False)
    torch.manual_seed(a.seed)
    device = a.device
    kind = device.split(':')[0]
    if kind == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    tokens_made = json.loads((rows_at / 'rows.json').read_text())
    a.fine = bool(tokens_made.get('fine', False))                                      # the rows decide
    a.notes = bool(tokens_made.get('notes', False))
    a.structure = tokens_made.get('structure', 'smiles')
    if a.notes and (a.resample is not None or a.noise_mz or a.noise_intensity or a.mask_structure or a.drop_structure or a.drop_instrument or a.drop_energy or a.drop_adduct):
        raise SystemExit('rows with isotope annotations cannot be combined with the token noise and label dropout options yet')
    for path in ([a.unlabelled] if a.unlabelled is not None else []) + [Path(s.rsplit(':', 1)[0]) for s in a.stream]:      # further streams of rows
        other = path.parent / 'rows.json'
        second = json.loads(other.read_text()) if other.exists() else {}
        if a.fine != bool(second.get('fine', False)):
            raise SystemExit('the streams of rows are written at different m/z precision')
        a.notes = a.notes or bool(second.get('notes', False))
    a.max_peaks, a.floor, a.format = tokens_made.get('max_peaks', a.max_peaks), tokens_made.get('floor', a.floor), tokens_made.get('format', 1)     # the rows decide
    grid_table = None
    if a.mz_grid:
        from casmi import mz_grid
        if a.notes or a.noise_mz or a.layout != 'none' or tokens_made.get('scheme', 1) != 1 or a.fine:
            raise SystemExit('--mz-grid is built for scheme-1 thousandths rows: not with --notes, --noise-mz, --layout or ten-thousandths rows')
        grid_table = mz_grid.parse(a.mz_grid)
        print('mz grid', json.dumps(dict(spec=a.mz_grid, classes={name: grid_table[i] for i, name in enumerate(mz_grid.CLASSES)})), flush=True)
    context = sl.context_for2(a.max_peaks) if a.format >= 2 else sl.context_for(a.max_peaks)
    a.scheme = tokens_made.get('scheme', 1)
    for path in ([a.unlabelled] if a.unlabelled is not None else []) + [Path(s.rsplit(':', 1)[0]) for s in a.stream]:
        other = path.parent / 'rows.json'
        if (json.loads(other.read_text()).get('scheme', 1) if other.exists() else 1) != a.scheme:
            raise SystemExit(f'{path} is not written in the vocabulary of the main rows (scheme {a.scheme})')
    extra = {}
    if a.scheme == 2:                                            # casmi.tokens2 (S237): its vocabulary, 2,048 positions, rotary unless told otherwise
        from casmi import tokens2
        if a.mask_structure or a.drop_structure or a.relations or a.fine or a.notes:
            raise SystemExit('not built for scheme-2 rows: --mask-structure, --drop-structure, --relations, --fine, --notes')
        context, a.rope = tokens_made.get('context', tokens2.CONTEXT), not a.learned_positions
        vocab2 = max([int(tokens_made.get('vocabulary', tokens2.VOCAB))] + [int(json.loads((Path(s.rsplit(':', 1)[0]).parent / 'rows.json').read_text()).get('vocabulary', tokens2.VOCAB))
                                                                         for s in a.stream if (Path(s.rsplit(':', 1)[0]).parent / 'rows.json').exists()])
        for start in (a.resume, a.init_weights):                 # a checkpoint fitted with record rows keeps its record tokens when continued on rows without them
            if start:
                vocab2 = max(vocab2, int(torch.load(start, map_location='cpu', weights_only=False, mmap=True)['config'].get('vocab') or 0))
        extra = dict(vocab=vocab2, scheme=2, roles=a.roles)            # record rows (casmi.record2, S273) bring 34 tokens after tokens2's vocabulary
        if a.peak_features:
            from casmi import peak_features
            extra['peak_features'] = peak_features.parse_groups(a.peak_features)
        if a.teacher:
            extra['teacher'] = dict(path=str(a.teacher.resolve()), mid=a.teacher_mid, dropout=a.teacher_dropout)
        if a.feature_dropout and a.peak_features:                # the 316M (big300i, code15): the teacher's states hidden with the row's share too
            extra['feature_dropout'] = [float(s) for s in a.feature_dropout.split(',')]
        if tokens_made.get('rope_scale'):                         # S273: rows written for a longer context than 2,048 interpolate the rotary positions
            extra['rope_scale'] = float(tokens_made['rope_scale'])
    elif a.roles or a.teacher:
        raise SystemExit('--roles and --teacher are for scheme-2 rows')
    elif a.peak_features:                                        # long10: the S282 groups on scheme-1 tokens (casmi.peak_features1)
        from casmi import peak_features1
        if a.fine or a.notes or a.layout != 'none':
            raise SystemExit('scheme-1 peak features read plain rows: not with --fine, --notes or --layout')
        extra = dict(peak_features=peak_features1.parse_groups(a.peak_features))
        if a.feature_dropout:
            extra['feature_dropout'] = [float(s) for s in a.feature_dropout.split(',')]
    if a.feature_dropout and 'feature_dropout' not in extra:
        raise SystemExit('--feature-dropout goes with --peak-features')
    if a.context and (a.scheme != 1 or a.rope):
        raise SystemExit('--context grows the learned position table of scheme-1 rows')
    if a.context:                                                # long10: the table the longest rows need (all spectra of a molecule in one row)
        context = max(context, a.context)
    if a.layout != 'none':
        from casmi import layout_rows
        if a.scheme != 1 or a.fine or a.notes or a.drop_structure or a.mask_structure or a.soft_intensity or a.resample is not None or a.drop_every_block or a.contrast_share and a.contrast is not None or a.opening_tokens:
            raise SystemExit('--layout is built for plain scheme-1 rows: not with --fine, --notes, --drop-structure, --mask-structure, --soft-intensity, --resample, --drop-every-block, contrast updates or --opening-tokens')
        extra = dict(vocab=layout_rows.VOCAB)
    if a.scheme == 1 and a.layout == 'none' and not a.fine:     # latent1 (S301): plan rows bring tokens after VOCAB (their rows.json says how many)
        vocab1 = [int(tokens_made.get('vocabulary') or 0)] + [int(json.loads((Path(s.rsplit(':', 1)[0]).parent / 'rows.json').read_text()).get('vocabulary') or 0)
                                                               for s in a.stream if (Path(s.rsplit(':', 1)[0]).parent / 'rows.json').exists()]
        for start in (a.resume, a.init_weights):
            if start:
                vocab1.append(int(torch.load(start, map_location='cpu', weights_only=False, mmap=True)['config'].get('vocab') or 0))
        if max(vocab1) > sl.VOCAB:
            if not sl.plan_vocabulary(max(vocab1)):
                raise SystemExit(f'scheme-1 rows of vocabulary {max(vocab1)}: a plan vocabulary lies between {sl.VOCAB} and {sl.VOCAB_FINE}')
            extra['vocab'] = max(vocab1)
    if a.fp_weight > 0:
        if a.scheme != 1 or a.fp_targets is None:
            raise SystemExit('--fp-weight reads scheme-1 spectrum-first rows and needs --fp-targets')
        extra['fingerprint'] = sl.FP_BITS
    if a.nce_weight > 0 and (a.scheme != 1 or a.notes or a.fine or a.layout != 'none'):
        raise SystemExit('--nce-weight reads plain scheme-1 rows')
    if a.input_attention == 'full':                              # S298 (long11): spectrum-first input blocks both ways
        if a.scheme != 1 or a.notes or a.fine or a.layout != 'none':
            raise SystemExit('--input-attention full reads plain scheme-1 rows: not with --notes, --fine or --layout')
        extra['input_attention'] = 'full'
    if a.soft_intensity and a.layout == 'none' and (a.mask_structure or a.drop_structure or a.notes or a.fine):
        raise SystemExit('--soft-intensity on scheme-1 rows: not with --mask-structure, --drop-structure, --notes or --fine (the strata are read before the labels are dropped and must stay in place)')
    model = sl.build_model(a.width, a.layers, a.heads, context=context, dropout=a.dropout, rope=a.rope, zero_init=a.zero_init, swiglu=a.swiglu, rmsnorm=a.rmsnorm, qk_norm=a.qk_norm,
                           head_widths=sl.head_layout(a.head_widths) if a.head_widths else None, gaussian_sine=a.gaussian_sine, relations=a.relations, fine=a.fine, notes=a.notes, relation_layers=a.relation_layers, **extra).to(device)
    print('parameters', sum(x.numel() for x in model.parameters()), 'rows', len(fit), 'held', len(held), flush=True)
    fp_targets = nce_heads = None
    if a.fp_weight > 0:                                          # latent1: bits per owner of the main rows
        if owners_main is None:
            raise SystemExit('--fp-weight needs owners in the main rows.npz')
        with np.load(a.fp_targets) as zf:
            fp_targets = (zf['owners'], zf['bits'])
        covered = np.isin(owners_main, fp_targets[0])
        print('fingerprint targets', json.dumps(dict(file=str(a.fp_targets), owners=len(fp_targets[0]), main_rows_covered=round(float(covered.mean()), 4), weight=a.fp_weight)), flush=True)
    if a.nce_weight > 0:                                         # latent1: the projections are the trainer's (never read, never in `model`)
        nce_heads = torch.nn.ModuleDict(dict(spectrum=torch.nn.Linear(a.width, a.nce_dim), structure=torch.nn.Linear(a.width, a.nce_dim))).to(device)
        print('contrastive', json.dumps(dict(weight=a.nce_weight, temperature=a.nce_temperature, dim=a.nce_dim)), flush=True)
    aux_on = fp_targets is not None or nce_heads is not None

    class Rows:
        """A row set kept on the CPU; a batch is gathered and padded when asked for, so the GPU holds the model and not
        the corpus (Astra, 2026-11-12: every stream as a padded GPU matrix would use the card a long run needs)."""
        def __init__(self, tokens, offsets, starts, share=0., held=None, fmt=2, excluded=None):
            self.tokens, self.offsets, self.lengths, self.starts, self.share, self.fmt = tokens, offsets, np.diff(offsets), starts.astype(np.int64), share, fmt
            self.prefix_weight = None                            # a stream's own weight on what precedes its scored part (its rows.json); None: --prefix-weight
            held = np.zeros(len(self.lengths), bool) if held is None else held
            self.fit, self.held = split(held, excluded)

        def take(self, rows, width, training=False):
            if getattr(self, 'raw_lengths', None) is not None:
                return self.take_declared(rows, width, training)
            rows = np.asarray(rows)
            n = np.minimum(self.lengths[rows], width)
            inside = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
            out = np.zeros((len(rows), width), self.tokens.dtype)
            out[np.repeat(np.arange(len(rows)), n), inside] = self.tokens[np.repeat(self.offsets[rows], n) + inside]
            return torch.as_tensor(out, device=device).long(), torch.as_tensor(self.lengths[rows], device=device), torch.as_tensor(self.starts[rows], device=device)

        def declare(self, fmt, task, rng, described=None):
            """--layout: rows are wrapped when a batch is made; widths are planned on a bound of the wrapped length.
            described: the folder of the rows; with --descriptions its desc.npz is read (S271 boxes, row-aligned)."""
            self.raw_lengths, self.layout_fmt, self.layout_task, self.layout_rng = self.lengths.copy(), fmt, task, rng
            self.lengths = self.raw_lengths + layout_rows.overhead_bound(self.tokens, self.offsets)
            self.desc = None
            if a.descriptions and described is not None and (Path(described) / 'desc.npz').exists():
                with np.load(Path(described) / 'desc.npz') as z:
                    self.desc = {k: z[k] for k in ('box_tokens', 'box_offsets', 'box_kind', 'row_first')}
                if len(self.desc['row_first']) != len(self.raw_lengths) + 1:
                    raise SystemExit(f'{described}/desc.npz is not aligned with its rows')
                first, offsets = self.desc['row_first'], self.desc['box_offsets']
                self.lengths = self.lengths + (offsets[first[1:]] - offsets[first[:-1]]) + 3 * (first[1:] - first[:-1])
                print('descriptions', described, 'rows with boxes', int((first[1:] > first[:-1]).sum()), flush=True)
            fits = self.lengths <= context                       # a row the declaration could push past the context is left out (never its peaks cut; about 3 in 100,000)
            self.fits = fits
            self.layout_left_out = int((~fits[self.fit]).sum()) + int((~fits[self.held]).sum())
            self.fit, self.held = self.fit[fits[self.fit]], self.held[fits[self.held]]
            self.lengths = np.minimum(self.lengths, context)

        def take_declared(self, rows, width, training):
            rows = np.asarray(rows)
            out = np.zeros((len(rows), width), np.int64)
            n, s = np.zeros(len(rows), np.int64), np.zeros(len(rows), np.int64)
            rng = self.layout_rng
            for k, r in enumerate(rows):
                legacy = np.array(self.tokens[self.offsets[r]:self.offsets[r] + self.raw_lengths[r]], np.int64)
                start = int(self.starts[r])
                if training:                                     # the label dropout of the trainer, on the row as built (S272: before wrapping)
                    if self.layout_fmt == 3 and len(legacy) > 9 and legacy[9] == sl.PK:
                        if rng.random() < a.drop_instrument: legacy[7] = sl.INSTRUMENT_UNKNOWN
                        if rng.random() < a.drop_energy: legacy[8] = sl.ENERGY_UNKNOWN
                    elif self.layout_fmt == 2 and self is main:
                        if rng.random() < a.drop_energy: legacy[start - 2] = sl.ENERGY_UNKNOWN
                        if rng.random() < a.drop_instrument: legacy[start - 3] = sl.INSTRUMENT_UNKNOWN
                        if rng.random() < a.drop_adduct: legacy[start - 4] = sl.ADDUCT_UNKNOWN
                extra = ()
                if self.desc is not None:
                    d = self.desc
                    extra = [(layout_rows.BOX_NAMES[int(d['box_kind'][b])], d['box_tokens'][d['box_offsets'][b]:d['box_offsets'][b + 1]]) for b in range(int(d['row_first'][r]), int(d['row_first'][r + 1]))]
                try:
                    if training and a.layout == 'declared':
                        made, at = layout_rows.declared(legacy, start, self.layout_fmt, rng, drop=a.box_drop, context=context, extra=extra)
                    else:
                        made, at = layout_rows.wrap(legacy, start, self.layout_fmt, context=context, extra=extra)
                    if self.layout_task and int(made[2]) in (layout_rows.TASK_OF['other'], layout_rows.TASK_OF['write-structure']):
                        made = made.copy(); made[2] = layout_rows.TASK_OF[self.layout_task]      # the stream says what its rows are (structure-only, question rows ...)
                except layout_rows.Unparsed:
                    made, at = layout_rows.wrap(legacy, start, 0, context=None)
                m = min(len(made), width)
                out[k, :m], n[k], s[k] = made[:m], m, at
            return torch.as_tensor(out, device=device), torch.as_tensor(n, device=device), torch.as_tensor(s, device=device)

    streams = []                                                 # further row sets, each fitted on its own share of the updates
    once_limits = {path: int(n or 1) for path, _, n in (s.rpartition(':') if s.rsplit(':', 1)[-1].isdigit() else (s, '', '1') for s in a.once_streams.split(',') if s)}
    once_ledger = {}                                             # --once-streams: uses of every row of a limited stream, carried over a resume
    for path, share in ([(a.unlabelled, a.unlabelled_share)] if a.unlabelled is not None else []) + [(Path(s.rsplit(':', 1)[0]), float(s.rsplit(':', 1)[1])) for s in a.stream]:
        with RowsFile(path, a.mmap_rows) as z:                   # a stream's own held-out rows are never fitted (they are the main rows' held-out molecules in another layout)
            loaded = z['tokens'], z['offsets'], z['starts'], z['validation'] if 'validation' in z else None      # each read once from disk
            loaded += (excluding(path, quarantine(z, len(loaded[2])), len(loaded[2])),)
        streams.append(Rows(loaded[0], loaded[1], loaded[2], share, loaded[3], excluded=loaded[4]))
        data_prints[data_key(path)] = data_print(loaded[0], loaded[1], loaded[3], starts=loaded[2], excluded=loaded[4])
        del loaded
        described = path.parent / 'rows.json'
        streams[-1].fmt = json.loads(described.read_text()).get('format', 2) if described.exists() else 2
        streams[-1].prefix_weight = json.loads(described.read_text()).get('prefix_weight') if described.exists() else None
        streams[-1].folder = path.parent
        streams[-1].name = str(path)
        streams[-1].once = once_limits.get(str(path), 0)          # most uses of one row of a limited synthetic stream (0: not limited)
        if streams[-1].once:                                    # the run's ledger so far: rows at their limit are never drawn again
            streams[-1].ledger = a.out / f"once-ledger-{hashlib.blake2b(str(path).encode(), digest_size=6).hexdigest()}.npy"
            once_ledger[str(path)] = np.load(streams[-1].ledger) if streams[-1].ledger.exists() else np.zeros(len(streams[-1].lengths), np.int64)
            streams[-1].fit = streams[-1].fit[once_ledger[str(path)][streams[-1].fit] < streams[-1].once]
            print('limited stream', str(path), 'most uses', streams[-1].once, 'rows left', len(streams[-1].fit), 'draws so far', int(once_ledger[str(path)].sum()), flush=True)
        if a.layout != 'none':
            streams[-1].layout_task = layout_rows.stream_task(json.loads(described.read_text()) if described.exists() else {}, path)
        print('stream', str(path), 'rows', len(streams[-1].fit), 'held out', len(streams[-1].held), 'share', share, *(('prefix weight', streams[-1].prefix_weight) if streams[-1].prefix_weight is not None else ()), flush=True)
    for spec in a.family_stream:                                 # isomer families: siblings in one batch, optionally as pair batches
        folder, share, *more = spec.split(':')
        folder, share = Path(folder), float(share)
        options = dict(o.split('=', 1) for o in more[0].split(',')) if more and more[0] else {}
        weight = float(options.get('contrast', 0) if options.get('contrast', 'none') != 'none' else 0)
        if a.layout != 'none':
            raise SystemExit('--family-stream is built for plain rows: not with --layout')
        with RowsFile(folder / 'rows.npz', a.mmap_rows) as z:
            loaded = z['tokens'], z['offsets'], z['starts'], z['validation'] if 'validation' in z else None
            loaded += (excluding(folder / 'rows.npz', quarantine(z, len(loaded[2])), len(loaded[2])),)
        groups = np.load(folder / 'groups.npy')
        if len(groups) != len(loaded[2]):
            raise SystemExit(f'{folder}/groups.npy is not one family id a row')
        stream = Rows(loaded[0], loaded[1], loaded[2], share, loaded[3], excluded=loaded[4])
        described = json.loads((folder / 'rows.json').read_text()) if (folder / 'rows.json').exists() else {}
        stream.fmt, stream.prefix_weight, stream.folder, stream.name = described.get('format', 3), described.get('prefix_weight'), folder, str(folder / 'rows.npz')
        stream.family, stream.pair_weight, stream.neg = groups.astype(np.int64), weight, None
        stream.pair_margin = float(options.get('margin', 0))     # beam-search optimisation: the row must beat its neg row by this many nats
        stream.pair_norm = options.get('norm', 'token')           # 'event': the pair term is a mean per pair (one pruning event), not per scored token
        if stream.pair_norm not in ('token', 'event'):
            raise SystemExit(f'--family-stream {folder}: norm must be token or event')
        more_prints = dict(starts=loaded[2], excluded=loaded[4], groups=stream.family, family_options=dict(contrast=weight))
        if weight > 0:
            with np.load(folder / 'neg.npz') as z:
                n_tokens, n_offsets, n_starts = z['tokens'], z['offsets'], z['starts']
            if len(n_starts) != len(loaded[2]) or (np.diff(n_offsets) <= 0).any():
                raise SystemExit(f'{folder}/neg.npz must hold one neg row for every row')
            if not np.array_equal(n_starts, loaded[2]):
                raise SystemExit(f'{folder}/neg.npz: a neg row repeats its row up to the scored part (the same start)')
            stream.neg = Rows(n_tokens, n_offsets, n_starts, fmt=stream.fmt)
            stream.neg.prefix_weight = stream.prefix_weight
            stream.plan_lengths = np.maximum(stream.lengths, stream.neg.lengths)      # one width covers both rows of a pair
            more_prints.update(neg_tokens=n_tokens, neg_offsets=n_offsets)
        data_prints[data_key(folder / 'rows.npz')] = data_print(loaded[0], loaded[1], loaded[3], **more_prints)
        del loaded
        streams.append(stream)
        print('family stream', str(folder), 'rows', len(stream.fit), 'held out', len(stream.held), 'families', int(len(np.unique(groups[stream.fit]))),
              'share', share, 'pair weight', weight, 'pair margin', stream.pair_margin, 'pair norm', stream.pair_norm,
              'neg', described.get('neg', 'as built') if weight > 0 else 'none (plain rows)', flush=True)
    for spec in a.grouped_stream:                                # grouped batches: groups of similar molecules beside random rows
        from casmi import grouped_batches
        folder, share, *more = spec.split(':')
        folder, share = Path(folder), float(share)
        if a.layout != 'none':
            raise SystemExit('--grouped-stream is built for plain rows: not with --layout')
        with np.load(folder / 'rows.npz') as z:
            loaded = z['tokens'], z['offsets'], z['starts'], z['validation'] if 'validation' in z else None
            loaded += (excluding(folder / 'rows.npz', quarantine(z, len(loaded[2])), len(loaded[2])),)
        with np.load(folder / 'groups.npz') as z:
            groups = {k: z[k] for k in z.files}
        stream = Rows(loaded[0], loaded[1], loaded[2], share, loaded[3], excluded=loaded[4])
        described = json.loads((folder / 'rows.json').read_text()) if (folder / 'rows.json').exists() else {}
        stream.fmt, stream.prefix_weight, stream.folder, stream.name = described.get('format', 3), described.get('prefix_weight'), folder, str(folder / 'rows.npz')
        options = grouped_batches.parse_spec(more[0] if more else '')
        stream.grouper = grouped_batches.GroupedBatches(stream.lengths, groups, bucket=a.bucket, budget=a.budget, rows=stream.fit, **options)
        data_prints[data_key(folder / 'rows.npz')] = data_print(loaded[0], loaded[1], loaded[3], starts=loaded[2], excluded=loaded[4],
                                                                groups=np.concatenate([groups[k].ravel() for k in sorted(groups)]), grouped_options=options)
        del loaded
        streams.append(stream)
        print('grouped stream', str(folder), 'rows', len(stream.fit), 'keys', json.dumps(dict(zip(stream.grouper.keys, stream.grouper.keyshares.round(4).tolist()))),
              'grouped', stream.grouper.grouped, 'size', stream.grouper.size, 'share', share, flush=True)
    if a.accumulate > 1 and any(getattr(s, 'pair_weight', 0) for s in streams):
        raise SystemExit('--accumulate is not built for pair batches (a row and its neg row are scored together)')
    views, view_inputs = [], {}                                 # (stream, sampler, batches made a pass): rows made anew at every pass (S250); the rows they are cut from
    if a.view_stream or a.balance_main or a.drop_every_block:
        from casmi import view_sampler
    if a.layout != 'none':
        from casmi import layout_rows
    if (a.view_stream or a.drop_every_block) and a.scheme != 1:
        raise SystemExit('--view-stream and --drop-every-block are built for scheme-1 rows (scheme 2 drops labels in every block already)')
    if a.balance_main and owners_main is None:
        raise SystemExit('--balance-main needs owners in the main rows.npz')
    def spell_bank(options):                                     # spell=BANK.npz: the answer's spelling is drawn from the bank at every visit (S257)
        if 'spell' not in options:
            return {}
        with np.load(options['spell']) as z:
            bank = z['owners'], z['first'], z['tokens'], z['offsets']
        return dict(bank=bank, bank_most=int(options.get('spellk', 0)), bank_share=float(options.get('spellshare', 1.)), bank_marker=options.get('spellmark', 'RND'))

    for spec in a.view_stream:
        path, share, view_kind, *more = spec.split(':')
        options = dict(o.split('=', 1) for o in more[0].split(',')) if more else {}
        described = Path(path).parent / 'rows.json'
        made = json.loads(described.read_text()) if described.exists() else {}
        if made.get('format') != 3 or made.get('marker'):
            raise SystemExit(f'{path}: views are cut from spectrum-first rows without a marker')
        own = float(options['prefix']) if 'prefix' in options else made.get('prefix_weight')
        if view_kind == 'chain':                                 # S272: chain views (GIVEN spectra, WANT a further spectrum, formula, structure) are deferred (Astra's layout review)
            raise SystemExit('chain views are not built yet (casmi.layout_rows.chain_row exists; the sampler and the reading are deferred)')
        if path not in view_inputs:                              # each array read once from disk, shared by the streams cut from it
            with np.load(path) as z:
                view_inputs[path] = dict(tokens=z['tokens'], offsets=z['offsets'], starts=z['starts'], owners=z['owners'], validation=z['validation'])
                view_inputs[path]['excluded'] = excluding(path, quarantine(z, len(view_inputs[path]['starts'])), len(view_inputs[path]['starts']))
        given = view_inputs[path]
        names = json.loads(a.views_vocabulary.read_text())['adducts'] if a.views_vocabulary else None
        made_options, bank = view_sampler.spec_options(view_kind, options), spell_bank(options)
        sampler = view_sampler.Views(given['tokens'], given['offsets'], given['starts'], given['owners'], given['validation'], kind=view_kind, seed=a.seed,
                                     adduct_names=names, context=int(options['context']) if 'context' in options else context, prefix_weight=own,
                                     excluded=given['excluded'], **made_options, **bank)    # every key=value of the spec through view_sampler.spec_options (long10: kind 'all', full, compact, np, npshare, counts)
        key = f'{data_key(path)} views {view_kind}'
        key += f' {sum(k.startswith(key) for k in data_prints) + 1}' if key in data_prints else ''
        data_prints[key] = data_print(given['tokens'], given['offsets'], given['validation'], starts=given['starts'], owners=given['owners'], excluded=given['excluded'],
                                      np=made_options.get('np_flags'), vocabulary=names, options=dict(sampler.options(), prefix_weight=own),
                                      **({'bank': np.concatenate([np.asarray(x).ravel().astype(np.int64) for x in bank['bank']])} if bank else {}))
        stream = Rows(*sampler.pass_rows(0)[:3], float(share))
        stream.fmt, stream.prefix_weight = 3, own
        stream.born_declared = view_kind == 'chain'
        stream.fit, stream.held = sampler.pass_rows(0)[3:]
        stream.name, stream.print_key = spec, key
        stream.sampler, stream.view_path = sampler, Path(path).resolve()      # latent1: a view row's owner is its sampler's pass_molecules entry
        streams.append(stream); views.append((stream, sampler, int(options.get('cap', 0))))
        print('view stream', path, json.dumps(sampler.options()), 'molecules', len(sampler.fit_molecules), 'held out', len(sampler.held_molecules), 'share', share, flush=True)
    if set(exclude_masks) - masks_used:                          # a mask no loader read would leave its rows in the fit
        raise SystemExit(f'--exclude-rows: no rows file loaded as {sorted(set(exclude_masks) - masks_used)}')
    if sum(s.share for s in streams) >= 1:
        raise SystemExit('the streams leave no share for the main rows')
    if a.accumulate < 1:
        raise SystemExit('--accumulate counts backward passes: 1 or more')
    if a.accumulate > 1 and a.contrast is not None and a.contrast_share > 0:
        raise SystemExit('--accumulate is not built for contrast updates (a row and its neighbour row are scored together): set --contrast-share 0')
    contrast = None
    if a.contrast is not None:
        with np.load(a.contrast) as z:
            c_tokens, c_offsets, c_starts = z['tokens'], z['offsets'], z['starts']
        c_lengths = np.diff(c_offsets)
        if len(c_lengths) != len(lengths):
            raise SystemExit('--contrast rows do not line up with the rows')
        contrast = Rows(c_tokens, c_offsets, c_starts)
        print('contrast rows', int((c_lengths > 0).sum()), flush=True)
    main = Rows(tokens, offsets, starts)
    if a.layout != 'none':                                       # S272: every row set built by the encoders is wrapped at batch time; views of a chain stream are born declared
        layout_rng = np.random.default_rng(4000 + a.seed)
        main.declare(a.format, layout_rows.stream_task(tokens_made, rows_at), layout_rng, rows_at)
        lengths = main.lengths
        fit, held, probe = fit[main.fits[fit]], held[main.fits[held]], probe[main.fits[probe]]
        for stream in streams:
            if any(stream is v[0] for v in views):
                continue
            stream.declare(stream.fmt, getattr(stream, 'layout_task', None), layout_rng, getattr(stream, 'folder', None))
        print('layout', json.dumps(dict(mode=a.layout, loss=a.layout_loss, box_drop=a.box_drop if a.layout == 'declared' else 0., vocabulary=layout_rows.VOCAB,
                                        rows_left_out=[main.layout_left_out] + [getattr(x, 'layout_left_out', 0) for x in streams])), flush=True)
    longest = max(int(lengths.max()), max([int(s.lengths.max()) for s in streams if len(s.lengths)], default=0), int(contrast.lengths.max()) if contrast else 0, context if views else 0,
                  max([int(s.neg.lengths.max()) for s in streams if getattr(s, 'neg', None) is not None], default=0))
    position = torch.arange(longest, device=device)

    def bucketed(indices, rng, keep_partial=False, lengths=lengths):
        """[(width, row indices)]: rows grouped by length rounded up to `--bucket`, a fixed number of rows per width (so a
        compiled model sees few shapes), in shuffled order. A width's last short group is dropped unless `keep_partial`."""
        return batch_plan(indices, lengths, a.bucket, a.budget, rng, keep_partial, a.carry_rows)

    tables = (tokens2 if a.scheme == 2 else sl).replicate_tables(json.loads(a.resample.read_text()), device) if a.resample is not None else None      # scheme 2: tools/measure_replicate_noise2.py

    recorded = [None, None]                                      # (the batch last made for training, its strata before label dropout): --soft-intensity, scheme 1

    def batch_of(width, rows, source=None, training=False):
        x, n, s = (main if source is None else source).take(rows, width, training)
        declared_rows = getattr(main if source is None else source, 'raw_lengths', None) is not None or getattr(source, 'born_declared', False)
        if training and tables is not None:                         # before label dropout: the redraw goes by the row's true instrument and energy
            x, n, s = (tokens2 if a.scheme == 2 else sl).resample_peaks(x, n, s, tables, share=a.resample_share, drop=a.resample_drop)
        if grid_table is not None:                                  # S294: every row, training or held, before label dropout (a block's recorded class)
            x, n, s = mz_grid.bin_tokens(x, n, s, grid_table)
        strata = sl.peak_strata(x) if training and a.scheme == 1 and a.soft_intensity else None    # by the labels as recorded
        if a.scheme == 2:                                          # labels and peaks are found by token class in every row layout
            if training:
                x = tokens2.drop_labels(x, instrument=a.drop_instrument, energy=a.drop_energy, adduct=a.drop_adduct)
                if a.noise_mz or a.noise_intensity:
                    x = tokens2.peak_noise(x, a.noise_mz, a.noise_intensity)
        elif declared_rows:
            pass                                                 # --layout: label dropout was done on the rows as built, before wrapping
        elif training and spectrum_first(source, a.format) and a.drop_every_block and (a.drop_instrument or a.drop_energy):
            x = view_sampler.drop_block_labels(x, a.drop_instrument, a.drop_energy)     # every block of a joint row (S250)
        elif training and spectrum_first(source, a.format) and (a.drop_instrument or a.drop_energy):
            # spectrum-first rows open with BOS SEP UNK UNK <precursor: 2> <adduct> <instrument> <energy> PK: the same label dropout as the main rows
            chance = torch.rand((len(rows), 2), device=device)
            x[:, 7] = torch.where(chance[:, 0] < a.drop_instrument, sl.INSTRUMENT_UNKNOWN, x[:, 7])
            x[:, 8] = torch.where(chance[:, 1] < a.drop_energy, sl.ENERGY_UNKNOWN, x[:, 8])
        if training and a.scheme == 1 and a.format == 2 and source is None and not declared_rows:          # labels dropped at random: the model also learns to do without
            line, chance = torch.arange(len(rows), device=device), torch.rand((len(rows), 4), device=device)
            x[line, s - 2] = torch.where(chance[:, 0] < a.drop_energy, sl.ENERGY_UNKNOWN, x[line, s - 2])
            x[line, s - 3] = torch.where(chance[:, 1] < a.drop_instrument, sl.INSTRUMENT_UNKNOWN, x[line, s - 3])
            x[line, s - 4] = torch.where(chance[:, 2] < a.drop_adduct, sl.ADDUCT_UNKNOWN, x[line, s - 4])
            drop = chance[:, 3] < a.drop_structure
            if drop.any():                                         # BOS, then the row from its SEP on, the mass unknown
                span = s - (sl.PREFIX2 + 1)
                column = position[:width][None]
                moved = torch.gather(x, 1, (column + span[:, None] * (column >= 1)).clamp(max=width - 1)) * (column < (n - span)[:, None])
                moved[:, 2], moved[:, 3] = sl.UNK, sl.UNK
                x = torch.where(drop[:, None], moved, x)
                n, s = torch.where(drop, n - span, n), torch.where(drop, torch.full_like(s, sl.PREFIX2 + 1), s)
        if training and a.scheme == 1 and (a.noise_mz or a.noise_intensity or a.mask_structure):       # a little noise, new for every sample
            column = position[:width][None]
            if not a.noise_inputs_only or spectrum_first(source, a.format):
                x = sl.peak_noise(x, a.noise_mz, a.noise_intensity, fine=a.fine)     # every row that holds peaks, whatever its layout (S233)
            if a.mask_structure:
                written = (column >= 1) & (column < (s - (sl.PREFIX2 if a.format == 2 else 7))[:, None]) & (x >= sl.BYTE0) & (x < sl.BYTE0 + sl.BYTES)
                x = torch.where(written & (torch.rand(x.shape, device=device) < a.mask_structure), torch.full_like(x, sl.UNK), x)
        weight = sl.loss_weights(width, n, s, a.prefix_weight if source is None or source.prefix_weight is None else source.prefix_weight)
        if a.input_attention == 'full':                          # S298: a position before its row's block end sees what it predicts: never scored
            ends = sl.input_block_ends(x[:, :-1])
            inside = position[:width - 1][None] < (ends - 1)[:, None]
            input_seen['rows'] = input_seen['rows'] + (ends > 0).sum(); input_seen['scored_zeroed'] = input_seen['scored_zeroed'] + (inside & (weight == 1.)).sum()
            weight = torch.where(inside, torch.zeros_like(weight), weight)
        if declared_rows and a.layout_loss == 'zero':            # no loss on predicting a declaration or box token (they are given, never asked for)
            target = x[:, 1:]
            weight = torch.where((target >= layout_rows.LAYOUT0) & (target < layout_rows.VOCAB), torch.zeros_like(weight), weight)
        if training and a.opening_tokens and a.opening_weight != 1.:      # S255: the first characters of the SMILES count more
            from casmi import opening_rows
            weight = opening_rows.opening_weight(x, weight, s, a.opening_tokens, a.opening_weight, bar=tokens2.SMILES if a.scheme == 2 else opening_rows.BAR)     # scheme 2: the structure begins after SMILES
        if strata is not None:
            recorded[0], recorded[1] = x, strata
        return x, weight

    soft = None
    soft1 = None
    if a.soft_intensity and a.scheme == 1:                       # S241: by stratum, the tables --resample uses
        table, share = a.soft_intensity.rsplit(':', 1)
        soft1 = (sl.replicate_tables(json.loads(Path(table).read_text()), device)[0], float(share))
    elif a.soft_intensity:                                       # Astra, 2026-11-13: 65% of timsTOF replicate peaks land in another bucket; uncertain targets, not finer ones
        table, share = a.soft_intensity.rsplit(':', 1)
        counts = np.sum([np.asarray(entry['move'], np.float64) for entry in json.loads(Path(table).read_text()).values()], 0)
        soft = (torch.as_tensor(counts / np.maximum(counts.sum(1, keepdims=True), 1.), dtype=torch.float32, device=device), float(share))

    latent_seen = dict(distance=0., kl=0., sources=0, updates=0)   # --next-latent: sums since the last evaluation line
    family_seen = dict(pairs=0, right=0., gap=0., abs=0.)          # --family-stream pair batches since the last evaluation line
    input_seen = dict(rows=0, scored_zeroed=0)                      # --input-attention full: rows with an input block, scored positions zeroed (must stay 0)

    aux_seen = dict(fp=0., fp_rows=0, nce=0., nce_right=0., nce_rows=0, updates=0)    # --fp-weight / --nce-weight: sums since the last evaluation line

    def aux_terms(held, x, rows, source):
        """latent1: the weighted fingerprint BCE (rows of the main rows or of views cut from them, with targets and an input block) plus the weighted in-batch
        InfoNCE (spectrum-first rows whose structure ends in the row) of one batch, from its normalised states."""
        inputs = x[:, :-1]
        total = held.new_zeros((), dtype=torch.float32)
        pooled, has_block = model.input_mean(held.float(), inputs)
        aux_seen['updates'] += 1
        own = None
        if fp_targets is not None and source is None:
            own = owners_main[rows]
        elif fp_targets is not None and getattr(source, 'view_path', None) == (rows_at / 'rows.npz').resolve():     # views cut from the main rows: the same owners
            drawn = source.sampler.pass_molecules
            own = np.where(rows < len(drawn), drawn[np.minimum(rows, max(len(drawn) - 1, 0))] if len(drawn) else -1, -1)
        if own is not None:
            at = np.searchsorted(fp_targets[0], own).clip(max=len(fp_targets[0]) - 1)
            ok = torch.as_tensor(fp_targets[0][at] == own, device=device) & has_block
            if bool(ok.any()):
                pick = ok.cpu().numpy()
                bits = torch.as_tensor(np.unpackbits(fp_targets[1][at[pick]], axis=1, count=sl.FP_BITS), dtype=torch.float32, device=device)
                logits = model.fingerprint(pooled[ok].to(model.fingerprint.weight.dtype)).float()
                fp = F.binary_cross_entropy_with_logits(logits, bits)
                total = total + a.fp_weight * fp
                aux_seen['fp'] += fp.detach() * len(bits); aux_seen['fp_rows'] += len(bits)
        if nce_heads is not None:
            plain, blocked = (x & sl.TOKEN_MASK).cpu().numpy(), has_block.cpu().numpy()
            use, spans, keys, index = [], [], [], {}
            for r, row in enumerate(plain):
                if row[0] != sl.BOS or row[1] != sl.SEP or not blocked[r]:
                    continue
                last = len(row) - 1 - int(np.argmax(row[::-1] == sl.SEP))
                body = row[last + 3:]
                end = np.nonzero(body == sl.EOS)[0]
                if not len(end) or sl.BAR not in body[:end[0]]:
                    continue
                use.append(r); spans.append(body[:end[0]]); keys.append(index.setdefault(body[:end[0]].tobytes(), len(index)))
            if len(use) >= 2:
                prompt = np.full((len(use), max(len(b) for b in spans) + 2), sl.PAD, np.int64)
                for k, b in enumerate(spans):
                    prompt[k, 0], prompt[k, 1:1 + len(b)], prompt[k, 1 + len(b)] = sl.BOS, b, sl.SEP
                prompt = torch.as_tensor(prompt, device=device)
                with torch.autocast(kind, dtype=torch.bfloat16):
                    _, structure_states = model(prompt, states=True)
                at = torch.arange(prompt.shape[1], device=device)[None]
                inside = (at >= 1) & (at <= torch.as_tensor([len(b) for b in spans], device=device)[:, None])
                structure = (structure_states.float() * inside[..., None]).sum(1) / inside.sum(1, keepdim=True)
                chosen = torch.as_tensor(use, device=device)
                zs = F.normalize(nce_heads['spectrum'](pooled[chosen].float()), dim=-1)
                zt = F.normalize(nce_heads['structure'](structure), dim=-1)
                logits = zs @ zt.T / a.nce_temperature
                keys = torch.as_tensor(keys, device=device)
                same = keys[:, None] == keys[None, :]
                logits = logits.masked_fill(same & ~torch.eye(len(use), dtype=torch.bool, device=device), float('-inf'))
                target = torch.arange(len(use), device=device)
                nce = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
                total = total + a.nce_weight * nce
                aux_seen['nce'] += nce.detach() * len(use); aux_seen['nce_rows'] += len(use)
                aux_seen['nce_right'] += (logits.argmax(1) == target).sum().detach()
        return total

    def loss_of(net, x, weight, latent_at=None, aux=None):
        """(per-token loss, the batch's token loss); latent_at: the update, with --next-latent in training: the
        token loss plus the ramped next-latent terms (logged apart in latent_seen; the per-token loss stays the
        token loss). aux: (rows, source) of a training batch with --fp-weight / --nce-weight: (per-token loss, token
        loss plus the latent1 terms, token loss)."""
        if aux is not None:
            nll, logits, target, held = token_nll(net, x, kind, torch.bfloat16, states=True)
            if soft1 is not None and model.training:
                nll = sl.soft_intensity_nll(nll, logits, x, soft1[0], soft1[1], recorded[1] if recorded[0] is x else None)
            token_loss = (nll * weight).sum() / weight.sum()
            return nll, token_loss + aux_terms(held, x, *aux), token_loss
        if latent_at is not None:
            nll, logits, target, held = token_nll(net, x, kind, torch.bfloat16, states=True)
        else:
            nll, logits, target = token_nll(net, x, kind, torch.bfloat16)
        if soft is not None and model.training:                  # the held-out loss stays the plain one
            at = ((target >= tokens2.INTENSITY0) & (target < tokens2.INTENSITY0 + tokens2.INTENSITY)).nonzero(as_tuple=True)
            if len(at[0]):
                spread = F.log_softmax(logits[at].float(), -1)[:, tokens2.INTENSITY0:tokens2.INTENSITY0 + tokens2.INTENSITY]
                partner = -(soft[0][target[at] - tokens2.INTENSITY0] * spread).sum(-1)
                nll = nll.index_put(at, (1 - soft[1]) * nll[at] + soft[1] * partner)
        if soft1 is not None and model.training:                 # scheme 1; a batch not made for training (a contrast pair) has its labels as recorded
            nll = sl.soft_intensity_nll(nll, logits, x, soft1[0], soft1[1], recorded[1] if recorded[0] is x else None)
        token_loss = (nll * weight).sum() / weight.sum()
        if latent_at is None:
            return nll, token_loss
        with torch.autocast(kind, dtype=torch.bfloat16):
            distance, kl, sources = next_latent.losses(latent_step, held, x, weight, model.embed, a.next_latent)
        ramp = latent_ramp(latent_at)
        latent_seen['distance'] += distance.detach(); latent_seen['kl'] += kl.detach(); latent_seen['sources'] += sources; latent_seen['updates'] += 1
        if sources:                                              # the gradient-size check reads the last batch that had roll-outs
            latent_seen['batch'] = x, weight
        return nll, token_loss + ramp * (a.next_latent_weight * distance + a.next_latent_kl * kl), token_loss

    def latent_gradients(x, weight, at):
        """Sol's check (docs/ideas-20261116.html row 11: the auxiliary must not dominate the token loss): on one batch,
        the norm of the token loss's gradient and of the ramped next-latent terms' gradient over the model's
        parameters, and the second's share of their sum. Nothing is fitted. Through the eager model: a compiled backward
        with donated buffers cannot be taken twice from one graph (retain_graph), which this needs."""
        params = [p for p in model.parameters() if p.requires_grad]
        nll, _, _, held = token_nll(model, x, kind, torch.bfloat16, states=True)
        token_loss = (nll * weight).sum() / weight.sum()
        with torch.autocast(kind, dtype=torch.bfloat16):
            distance, kl, _ = next_latent.losses(latent_step, held, x, weight, model.embed, a.next_latent)
        aux = latent_ramp(at) * (a.next_latent_weight * distance + a.next_latent_kl * kl)
        size = lambda grads: float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None)))
        first = size(torch.autograd.grad(token_loss, params, retain_graph=True, allow_unused=True))
        second = size(torch.autograd.grad(aux, params, allow_unused=True)) if aux.requires_grad else 0.
        return dict(token_grad_norm=round(first, 5), next_latent_grad_norm=round(second, 6), next_latent_grad_share=round(second / max(first + second, 1e-12), 4))

    def contrast_loss(net, width, rows):
        """Half the rows, each with its neighbour row: the usual loss on the rows plus, per pair, softplus of the row's
        summed peak loss minus the neighbour's (the neighbour must explain the spectrum worse), scaled per scored token."""
        rows = rows[:max(1, len(rows) // 2)]
        rows = rows[contrast.lengths[rows] > 0]
        if not len(rows):
            return None
        other_width = min(int(contrast.lengths.max()), -(-int(contrast.lengths[rows].max()) // a.bucket) * a.bucket)
        x, w = batch_of(width, rows)
        y, v = batch_of(other_width, rows, contrast)
        nll, loss = loss_of(net, x, w)
        other, _ = loss_of(net, y, v)
        mine, theirs = (nll * (w == 1.)).sum(1), (other * (v == 1.)).sum(1)
        pair = F.softplus(mine - theirs).sum() / (w == 1.).sum()
        return x, loss + a.contrast_weight * pair, float((mine < theirs).float().mean())

    def family_pair_loss(net, width, rows, source):
        """A pair batch of an isomer-family stream: every row and its neg row (the same prompt, another structure of the
        same formula). The neg row takes the row's prompt as made for training (label dropout, noise), so the pair differs
        only after the start. (row, the usual token loss + W x softplus(row's summed scored loss - neg row's) per scored
        token of the rows, share of pairs the row wins); the neg row's tokens are never fitted as an answer."""
        x, w = batch_of(width, rows, source, training=True)
        y, v = batch_of(width, rows, source.neg)
        start = torch.as_tensor(source.starts[rows], device=device)
        y = torch.where(position[:width][None] < start[:, None], x, y)
        nll, loss = loss_of(net, x, w)
        other, _ = loss_of(net, y, v)
        mine, theirs = (nll * (w == 1.)).sum(1), (other * (v == 1.)).sum(1)
        pair = F.softplus(source.pair_margin + mine - theirs).sum() / (len(rows) if source.pair_norm == 'event' else (w == 1.).sum())
        gap = (theirs - mine).detach()
        family_seen['pairs'] += len(rows); family_seen['right'] += float((gap > 0).sum()); family_seen['gap'] += float(gap.sum()); family_seen['abs'] += float(gap.abs().sum())
        return x, loss + source.pair_weight * pair, float((mine < theirs).float().mean())

    def held_groups():
        """The held-out measure's batches in its order: main's probe, then each stream's first --stream-held held-out rows."""
        def of(rows, source, row_lengths):
            for width, part in bucketed(rows, np.random.default_rng(1), keep_partial=True, lengths=row_lengths):
                x, w = batch_of(width, part, source)
                yield x, (w == 1.).float()
        yield of(probe, None, lengths)
        for stream in streams:
            yield of(stream.held[:a.stream_held], stream, stream.lengths) if len(stream.held) else None

    if a.export_held:
        counts = export_held(a.export_held, held_groups(), dict(names=[getattr(s, 'name', None) for s in streams], stream_held=a.stream_held, budget=a.budget, bucket=a.bucket,
                                                                carry_rows=a.carry_rows, rows=str(rows_at), seed=a.seed, scheme=a.scheme, probe=len(probe)))
        print('exported', json.dumps(dict(file=str(a.export_held), batches=counts)), flush=True)
        return

    if a.init_weights is not None:
        if a.resume:
            raise SystemExit('--init-weights starts a run; --resume continues one: give one')
        start_state = torch.load(a.init_weights, map_location='cpu', weights_only=False, mmap=True)
        model.load_state_dict(start_state['model'])               # strict: the same model as the one the weights were fitted in
        print('initial weights', json.dumps(dict(file=str(a.init_weights), step=start_state.get('step'))), flush=True)
        del start_state
    lora_params = None
    if a.lora_rank:
        from casmi import lora
        if a.ema or a.next_latent or aux_on or a.optimizer != 'adamw':
            raise SystemExit('--lora-rank fits adapters with AdamW alone: not with --ema, --next-latent, --fp-weight / --nce-weight or --optimizer muon')
        lora_params = lora.add(model, a.lora_rank, a.lora_alpha or float(a.lora_rank), a.lora_targets, a.lora_dropout)
        print('lora', json.dumps(dict(model.lora, parameters=sum(x.numel() for x in lora_params), frozen=sum(x.numel() for x in model.parameters() if not x.requires_grad),
                                      weight_decay=a.lora_weight_decay)), flush=True)
    lookups = ('embed', 'position', 'role')                      # embedding tables are not weight matrices: AdamW, not Muon
    new_maps = ('feature.', 'teacher.')                          # S282: an optimizer of their own, so a checkpoint without them resumes
    aux_maps = ('fingerprint.',)                                 # latent1: the fingerprint head, with the contrastive projections in 'aux'
    added = [x for n, x in model.named_parameters() if n.startswith(new_maps)]
    matrices = [x for n, x in model.named_parameters() if x.dim() == 2 and not n.startswith(lookups + new_maps + aux_maps)]
    others = [x for n, x in model.named_parameters() if not (x.dim() == 2 and not n.startswith(lookups)) and not n.startswith(new_maps + aux_maps)]
    if a.optimizer == 'muon':
        optimizers = [Muon(matrices, lr=a.muon_lr, momentum=.95, steps=a.muon_steps, weight_decay=a.weight_decay, polish=a.muon_polish, together=a.muon_together, fused=a.muon_fused),
                      torch.optim.AdamW([{'params': [x for x in others if x.dim() >= 2], 'weight_decay': a.weight_decay},
                                         {'params': [x for x in others if x.dim() < 2], 'weight_decay': 0.}], lr=a.lr, betas=(.9, .95), fused=kind == 'cuda')]
    else:
        kept = [x for n, x in model.named_parameters() if not n.startswith(('feature.', 'teacher.') + aux_maps)]
        optimizers = [torch.optim.AdamW([{'params': [x for x in kept if x.dim() >= 2], 'weight_decay': a.weight_decay},
                                         {'params': [x for x in kept if x.dim() < 2], 'weight_decay': 0.}], lr=a.lr, betas=(.9, .95), fused=kind == 'cuda')]
    optimizer_names = [f'base{k}' for k in range(len(optimizers))]
    if lora_params is not None:                                  # only the adapters move; the base and its feature / teacher maps stay as loaded
        optimizers = [torch.optim.AdamW(lora_params, lr=a.lr, betas=(.9, .95), weight_decay=a.lora_weight_decay, fused=kind == 'cuda')]
        optimizer_names, added = ['lora'], []
    if added:
        optimizers.append(torch.optim.AdamW(added, lr=a.lr, betas=(.9, .95), weight_decay=a.weight_decay, fused=kind == 'cuda'))
        optimizer_names.append('feature')
    latent_step = None
    if a.next_latent:                                            # long10: the step model is the trainer's, not the model's (never read, never in `model`)
        from casmi import next_latent
        if a.accumulate > 1 or (a.contrast is not None and a.contrast_share > 0) or a.layout != 'none':
            raise SystemExit('--next-latent is built for whole-batch updates of plain rows: not with --accumulate, contrast updates or --layout')
        latent_step = next_latent.Step(a.width).to(device)
        optimizers.append(torch.optim.AdamW(latent_step.parameters(), lr=a.lr, betas=(.9, .95), weight_decay=a.weight_decay, fused=kind == 'cuda'))
        optimizer_names.append('latent')
        print('next latent', json.dumps(dict(steps=a.next_latent, weight=a.next_latent_weight, kl=a.next_latent_kl, ramp=a.next_latent_ramp, origin=a.cycle_origin,
                                             parameters=sum(x.numel() for x in latent_step.parameters()))), flush=True)
    if aux_on:
        if latent_step is not None or a.accumulate > 1:
            raise SystemExit('--fp-weight / --nce-weight are built for whole-batch updates without --next-latent')
        aux_params = [x for n, x in model.named_parameters() if n.startswith(aux_maps)] + (list(nce_heads.parameters()) if nce_heads is not None else [])
        optimizers.append(torch.optim.AdamW(aux_params, lr=a.lr, betas=(.9, .95), weight_decay=a.weight_decay, fused=kind == 'cuda'))
        optimizer_names.append('aux')
    latent_ramp = lambda step: min(1., max(0, step - a.cycle_origin) / max(1, a.next_latent_ramp))
    fitted = list(model.parameters()) + (list(latent_step.parameters()) if latent_step is not None else []) + (list(nce_heads.parameters()) if nce_heads is not None else [])
    base = [[g['lr'] for g in o.param_groups] for o in optimizers]
    per_epoch = len(bucketed(fit, np.random.default_rng(0)))
    if streams:                                                  # an epoch is one pass over the main rows plus the streams' shares
        per_epoch = int(round(per_epoch / max(1e-9, 1 - sum(s.share for s in streams))))
    total = int(a.epochs * per_epoch) if not a.max_steps else a.max_steps
    if a.max_minutes:
        total = 10 ** 9
    train_start = time.time()
    span = a.schedule_updates or total
    progress = lambda step: min(1., (time.time() - train_start) / (60 * a.max_minutes)) if a.max_minutes else min(1., step / span)
    if a.cycle_updates:                                          # the cosine repeats: every multiple of --cycle-updates is the end of a cool-down
        progress = lambda step: cycle_progress(step - a.cycle_origin, a.cycle_updates)
    schedule = lambda step: lr_share(step - a.cycle_origin, a.warmup, a.final_lr, progress(step))      # --cycle-origin 0: by update number, as before
    net = model
    if a.compile:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = 128
        net = torch.compile(model, mode=a.compile_mode)
    ema = [x.detach().clone() for x in model.parameters()] if a.ema else None

    held_streams, live_held = [], {}

    def held_loss(score=True):
        if not score:                                            # the state that is saved (averaged weights with --ema), nothing scored
            held_streams.clear(); live_held.clear()
            if not ema:
                return None, {k: v.detach().clone() for k, v in model.state_dict().items()}
            live = [x.detach().clone() for x in model.parameters()]
            for x, e in zip(model.parameters(), ema):
                x.data.copy_(e)
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for x, e in zip(model.parameters(), live):
                x.data.copy_(e)
            return None, state
        model.eval()
        live = [x.detach().clone() for x in model.parameters()] if ema else None
        if ema:
            for x, e in zip(model.parameters(), ema):
                x.data.copy_(e)

        def measure():                                           # (held-out loss of the main rows, [of each stream]) with the weights now in the model
            scorer = net if a.eval_compiled else model           # soft targets apply in training only: the plain loss of token_nll
            return held_measure(lambda x: token_nll(scorer, x, kind, torch.bfloat16)[0], held_groups())
        held_nll, of_streams = measure()
        held_streams.clear(); held_streams.extend(of_streams)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ema:
            for x, e in zip(model.parameters(), live):
                x.data.copy_(e)
        live_held.clear()
        if ema and a.eval_live:                                  # the weights being fitted, beside the averaged ones that are saved and read
            live_nll, live_streams = measure()
            live_held.update(live_peak_nll=round(live_nll, 4), live_streams=live_streams)
        model.train()
        return held_nll, state

    step, best, log = 0, float('inf'), open(a.out / 'train.log', 'a')
    seen_tokens, real_tokens, clock, epoch, skip = 0, 0, time.time(), 0, 0
    paused = 0.                                                  # seconds of evaluation and saving since the clock started: not fitting time
    if a.resume:
        held_state = torch.load(a.resume, map_location='cpu', weights_only=False)
        more = held_state.get('resume')
        if more is None:
            raise SystemExit(f'{a.resume} was written without continuation state')
        changed = data_changes(held_state.get('data'), data_prints)
        if changed and not (a.accept_data_change and a.fresh_pass):   # the saved position and views belong to the old rows (Astra's final review, finding 7)
            raise SystemExit(f'{a.resume} was fitted on other rows, masks or views: {"; ".join(changed)}. Pass --accept-data-change with --fresh-pass to continue on purpose')
        if changed:
            print('data changed since the checkpoint (accepted, fresh pass):', json.dumps(changed), flush=True)
        renewed = {line.split(': ')[0] for line in changed}         # view streams whose inputs changed draw their views anew
        if a.fresh_pass:                                         # and so do view streams the checkpoint never saw (new folders, e.g. the mechanical-check exclusion's)
            renewed |= {key for key in data_prints if ' views ' in key and key not in (held_state.get('data') or {})}
        if a.layout != 'none':                                   # S272: the checkpoint's vocabulary grows; new rows (and their optimizer moments) start at zero
            old = more['live']['embed.weight'].shape
            more['live']['embed.weight'] = layout_rows.grow_embedding(more['live'], 'embed.weight', layout_rows.VOCAB, like=sl.SEP, noise=.1, seed=a.seed)
            for saved in more['optimizers']:
                for moments in saved['state'].values():
                    for key, value in list(moments.items()):
                        if hasattr(value, 'shape') and tuple(value.shape) == tuple(old):
                            moments[key] = layout_rows.grow_embedding(moments, key, layout_rows.VOCAB)
            if more.get('ema') is not None:                      # the averaged weights start where the live ones do
                more['ema'] = [layout_rows.grow_embedding({'x': e}, 'x', layout_rows.VOCAB, like=sl.SEP, noise=.1, seed=a.seed) if tuple(e.shape) == tuple(old) else e for e in more['ema']]
            print('vocabulary grown', json.dumps(dict(old=list(old), new=layout_rows.VOCAB)), flush=True)
        if a.scheme == 2 and more['live']['embed.weight'].shape[0] < extra['vocab']:     # S273: record tokens, each started from its nearest old token plus noise
            from casmi import record2
            old = more['live']['embed.weight'].shape
            more['live']['embed.weight'] = record2.grow(more['live']['embed.weight'], extra['vocab'], seed=a.seed)
            for saved in more['optimizers']:
                for moments in saved['state'].values():
                    for key, value in list(moments.items()):
                        if hasattr(value, 'shape') and tuple(value.shape) == tuple(old):
                            moments[key] = record2.grow(value, extra['vocab'], moments=True)
            if more.get('ema') is not None:
                more['ema'] = [record2.grow(e, extra['vocab'], seed=a.seed) if tuple(e.shape) == tuple(old) else e for e in more['ema']]
            print('vocabulary grown', json.dumps(dict(old=list(old), new=extra['vocab'])), flush=True)
        if a.scheme == 1 and extra.get('vocab') and more['live']['embed.weight'].shape[0] < extra['vocab']:     # latent1: plan tokens start at the mean of the old ones, their moments at zero
            old = tuple(more['live']['embed.weight'].shape)
            more['live']['embed.weight'] = sl.grow_vocabulary(more['live']['embed.weight'], extra['vocab'])
            for saved in more['optimizers']:
                for moments in saved['state'].values():
                    for key, value in list(moments.items()):
                        if hasattr(value, 'shape') and tuple(value.shape) == old:
                            moments[key] = torch.cat([value, value.new_zeros((extra['vocab'] - old[0], old[1]))], 0)
            if more.get('ema') is not None:
                more['ema'] = [sl.grow_vocabulary(e, extra['vocab']) if tuple(e.shape) == old else e for e in more['ema']]
            print('vocabulary grown', json.dumps(dict(old=list(old), new=extra['vocab'], new_rows='mean')), flush=True)
        if 'feature.weight' in more['live'] and more['live']['feature.weight'].shape != model.feature.weight.shape and a.scheme == 1:      # latent1: a feature group added ('diag')
            from casmi import peak_features1
            old = tuple(more['live']['feature.weight'].shape)
            flagged = 'feature_dropout' in extra
            was = old[1] // (2 if flagged else 1)
            now = peak_features1.dim(extra['peak_features'])
            grow = lambda w: sl.grow_feature_columns(w, was, now, flagged)
            more['live']['feature.weight'] = grow(more['live']['feature.weight'])
            for saved in more['optimizers']:
                for moments in saved['state'].values():
                    for key, value in list(moments.items()):
                        if hasattr(value, 'shape') and tuple(value.shape) == old:
                            moments[key] = grow(value)
            if more.get('ema') is not None:
                more['ema'] = [grow(e) if tuple(e.shape) == old else e for e in more['ema']]
            print('feature columns grown', json.dumps(dict(old=was, new=now, groups=list(extra['peak_features']))), flush=True)
        fresh_aux = [k for k in model.state_dict() if k.startswith(aux_maps) and k not in more['live']]
        fresh = [k for k in model.state_dict() if k.startswith(new_maps) and k not in more['live']]
        if fresh:                                                # S282 on a checkpoint without them: the new maps at zero (they are the last parameters), their optimizer new
            more['live'].update({k: model.state_dict()[k].detach().cpu().clone() for k in fresh})
            if more.get('ema') is not None:
                fresh_params = [x for n, x in model.named_parameters() if n in fresh]
                more['ema'] = list(more['ema']) + [x.detach().clone() for x in fresh_params]
            print('peak features added', json.dumps(dict(keys=fresh, groups=list(extra.get('peak_features', ())), teacher=extra.get('teacher'), feature_dropout=extra.get('feature_dropout'))), flush=True)
        if fresh_aux:                                            # latent1 on a checkpoint without the head: it starts as built (the last parameters), in a new optimizer
            more['live'].update({k: model.state_dict()[k].detach().cpu().clone() for k in fresh_aux})
            if more.get('ema') is not None:
                more['ema'] = list(more['ema']) + [x.detach().clone() for n, x in model.named_parameters() if n in fresh_aux]
            print('fingerprint head added', json.dumps(dict(keys=fresh_aux)), flush=True)
        table = getattr(model, 'position', None)
        if table is not None and more['live']['position.weight'].shape[0] < table.weight.shape[0]:      # long10 --context: a longer table
            old = tuple(more['live']['position.weight'].shape)
            more['live']['position.weight'] = sl.extend_positions(more['live']['position.weight'], table.weight.shape[0])
            for o, saved in zip(optimizers, more['optimizers']):  # its optimizer moments: rows kept, new rows at zero
                flat = [x for g in o.param_groups for x in g['params']]
                at = next((i for i, x in enumerate(flat) if x is table.weight), None)
                if at is None:
                    continue
                key = [i for g in saved['param_groups'] for i in g['params']][at]      # the saved ids in the same flat order
                for name, value in list(saved['state'].get(key, {}).items()):
                    if hasattr(value, 'shape') and tuple(value.shape) == old:
                        saved['state'][key][name] = torch.cat([value, value.new_zeros((table.weight.shape[0] - old[0],) + old[1:])], 0)
            if more.get('ema') is not None:
                more['ema'] = [sl.extend_positions(e, table.weight.shape[0]) if tuple(e.shape) == old else e for e in more['ema']]
            print('positions extended', json.dumps(dict(old=old[0], new=table.weight.shape[0], copied_from=[sl.EXTEND_FIRST, sl.EXTEND_FIRST + sl.EXTEND_PERIOD - 1])), flush=True)
        model.load_state_dict(more['live'])
        saved_names = more.get('optimizer_names')                # a checkpoint before long10: its base optimizers, then S282's feature map's
        if saved_names is None and lora_params is not None and len(more['optimizers']) == 1 \
                and sum(len(g['params']) for g in more['optimizers'][0]['param_groups']) == len(lora_params):
            saved_names = ['lora']                               # a LoRA run's checkpoint from before its names were saved: one AdamW over exactly the adapters
        if saved_names is None:
            nbase = sum(name.startswith('base') for name in optimizer_names)
            saved_names = [f'base{k}' for k in range(min(nbase, len(more['optimizers'])))] + ['feature'] * (len(more['optimizers']) > nbase)
        if len(saved_names) != len(more['optimizers']):
            raise SystemExit(f"{a.resume} holds {len(more['optimizers'])} optimizers named {saved_names}")
        by_name = dict(zip(saved_names, more['optimizers']))
        for name in optimizer_names:                             # new ones start fresh only when their parameters are new too
            if name not in by_name and not (name == 'feature' and fresh) and not (name == 'latent' and more.get('latent') is None) and not (name == 'aux' and more.get('nce') is None and (fresh_aux or not a.fp_weight)):
                raise SystemExit(f'{a.resume} holds optimizers {saved_names}, this run has {optimizer_names}')
        if set(saved_names) - set(optimizer_names):
            print('optimizers not continued', json.dumps(sorted(set(saved_names) - set(optimizer_names))), flush=True)
        configured = [[g['weight_decay'] for g in o.param_groups] for o in optimizers]
        for o, name in zip(optimizers, optimizer_names):
            if name in by_name:
                o.load_state_dict(by_name[name])
        if latent_step is not None and more.get('latent') is not None:
            latent_step.load_state_dict(more['latent'])
        if nce_heads is not None and more.get('nce') is not None:
            nce_heads.load_state_dict(more['nce'])
        if a.next_latent:
            print('next latent', 'continued' if more.get('latent') is not None else 'started (step model at zero output)', flush=True)
        for o, decays in zip(optimizers, configured):           # load_state_dict brings back the saved weight decay (Muon's group, AdamW's): this run's --weight-decay wins
            for g, decay in zip(o.param_groups, decays):
                g['weight_decay'] = decay
        print('resumed weight decay', [[g['weight_decay'] for g in o.param_groups] for o in optimizers], flush=True)
        if ema:
            ema = [x.to(device).clone() for x in more['ema']]
        step, best, epoch, skip = held_state['step'], more['best'], more['epoch'], more['position']
        torch.set_rng_state(more['rng'])
        if kind == 'cuda':
            torch.cuda.set_rng_state(more['cuda_rng'])
        for (stream, sampler, _), saved in zip(views, more.get('views') or []):      # the views this pass began with are drawn again
            if stream.print_key in renewed:
                print('views made anew (their rows changed):', stream.print_key, flush=True)
            else:
                sampler.load_state(saved)
        if a.fresh_pass:                                         # a changed mixture has another batch plan: the saved position belongs to the old one
            epoch, skip = epoch + 1, 0
        print('resumed', json.dumps(dict(step=step, epoch=epoch, position=skip, fresh_pass=bool(a.fresh_pass))), flush=True)
    first_step = step
    if a.cycle_origin > step:
        raise SystemExit(f'--cycle-origin {a.cycle_origin} is after the first update ({step})')
    row_log, stream_id = None, {id(s): k + 1 for k, s in enumerate(streams)}     # --row-log: 0 is the main rows, k + 1 the k-th stream
    if a.row_log:
        from casmi import row_losses
        described = [dict(name=Path(rows_at).name, kind='main', path=str(rows_at / 'rows.npz'), prefix_weight=a.prefix_weight)]
        resolvers = {}
        for k, s in enumerate(streams):
            view = next((v for v in views if v[0] is s), None)
            if view is None:
                described.append(dict(name=Path(s.name).parent.name, kind='stream', path=s.name, prefix_weight=a.prefix_weight if s.prefix_weight is None else s.prefix_weight))
            else:                                                # a view row is named by its molecule and visit; Views.chosen gives its source rows
                described.append(dict(name=f'{Path(s.name.split(":")[0]).parent.name}:{s.name.split(":")[2]}', kind='view', path=s.name.split(':')[0], spec=s.name, prefix_weight=s.prefix_weight))
                resolvers[k + 1] = (lambda sampler: lambda molecule, visit: sampler.chosen(molecule, visit)[0])(view[1])
        row_log = row_losses.RowLog(a.out / 'rowloss', described, scheme=a.scheme, counts=bool(a.row_log_counts), z=a.row_log_z, excess=a.row_log_excess,
                                    keep_days=a.row_log_keep_days, resolvers=resolvers, meta=dict(lr=a.lr, eval_every=a.eval_every, run=str(a.out)))
        print('row log', json.dumps(dict(folder=str(a.out / 'rowloss'), streams=len(described), counts=bool(a.row_log_counts), z=a.row_log_z, excess=a.row_log_excess,
                                         keep_days=a.row_log_keep_days, **row_log.resume(step))), flush=True)

    def log_rows(rows, source, nll, w, x, update, rate):
        """--row-log: one fitted batch's per-row losses (kept on the device until the interval is written)."""
        sid = 0 if source is None else stream_id[id(source)]
        if getattr(source, 'view_molecules', None) is not None:
            row_log.add(update, rate, sid, source.view_molecules[rows], nll, w, x, visits=source.view_visits[rows])
        else:
            row_log.add(update, rate, sid, rows, nll, w, x)
    long10 = dict(context=context, peak_features=list(extra.get('peak_features', ())), feature_dropout=extra.get('feature_dropout'), next_latent=a.next_latent, cycle_origin=a.cycle_origin) if (a.context or a.next_latent or a.cycle_origin or (a.scheme == 1 and a.peak_features)) else {}
    print(json.dumps(dict(updates=total, per_epoch=per_epoch, optimizer=a.optimizer, compile=a.compile, rope=a.rope, zero_init=a.zero_init, ema=a.ema, budget=a.budget, **(dict(accumulate=a.accumulate) if a.accumulate > 1 else {}), **(dict(carry_rows=True) if a.carry_rows else {}), **long10)), flush=True)
    stop = False
    contrast_rng, pairs_right, family_right = np.random.default_rng(3000 + a.seed), [], []
    while step < total and not stop:
        view_state = [sampler.state() for _, sampler, _ in views]  # what the pass begins with: a restart makes the same views again
        if a.balance_main and np_main is not None:
            fit_now = view_sampler.balanced_rows(owners_main, fit, len(fit), epoch * len(fit), a.seed, None, np_flags=np_main, np_share=a.balance_main_np_share)
        else:
            fit_now = view_sampler.balanced_rows(owners_main, fit, len(fit), epoch * len(fit), a.seed, tokens[offsets[:-1] + starts - 3] if a.format == 2 else None) if a.balance_main else fit
        plan = [(width, rows, None) for width, rows in bucketed(fit_now, np.random.default_rng(a.seed + epoch))]
        main_batches = len(plan)
        for k, stream in enumerate(streams):    # a random part of each stream every pass, at its share of the updates (a short stream is cycled)
            wanted = int(round(main_batches * stream.share / max(1e-9, 1 - sum(s.share for s in streams))))
            for held_stream, sampler, cap in views:
                if held_stream is stream:                         # this pass's views: enough for its batches (or `cap` of them, then repeated)
                    stream.tokens, stream.offsets, stream.starts, stream.fit, stream.held = sampler.pass_rows(int(1.05 * (min(wanted, cap) if cap else wanted) * a.budget) + 40 * a.budget)
                    stream.lengths = np.diff(stream.offsets)
                    stream.view_molecules, stream.view_visits = sampler.pass_molecules, sampler.pass_visits     # --row-log: what each fitted view row was made from
                    if getattr(sampler, 'counts', None) and sampler.counts.get('views'):      # long10 'all' views: full / compact, acquisitions dropped (counted since the start)
                        print('views made', json.dumps(dict(stream=getattr(stream, 'name', None), epoch=epoch, **{k: int(v) for k, v in sampler.counts.items()})), flush=True)
            extra, turn = [], 0
            if getattr(stream, 'grouper', None) is not None:     # grouped batches: made for this pass, seeded by the pass
                before = dict(stream.grouper.counts)
                extra = stream.grouper.plan(wanted, np.random.default_rng(1000 + 97 * k + a.seed + epoch))
                made = {key: v - before.get(key, 0) for key, v in stream.grouper.counts.items()}
                print('grouped batches', json.dumps(dict(stream=stream.name, epoch=epoch, **made)), flush=True)
            while len(extra) < wanted:
                if getattr(stream, 'family', None) is not None:  # isomer families: siblings in consecutive places of a batch
                    more = family_plan(stream.fit, stream.family, getattr(stream, 'plan_lengths', stream.lengths), a.bucket, a.budget,
                                       np.random.default_rng(1000 + 97 * k + 7919 * turn + a.seed + epoch), times=2 if stream.pair_weight else 1)
                else:
                    more = bucketed(stream.fit, np.random.default_rng(1000 + 97 * k + 7919 * turn + a.seed + epoch), lengths=stream.lengths)
                if not more:
                    break
                extra += more; turn += 1
                if getattr(stream, 'once', 0):
                    break                                        # a limited stream is never cycled within a pass
            if getattr(stream, 'once', 0):                       # --once-streams: each row at most once a pass and `once` times a run
                if len(extra) < wanted:                          # draw what is left (the share falls) and say so
                    print('limited stream short', json.dumps(dict(stream=stream.name, epoch=epoch, batches_left=len(extra), wanted=wanted)), flush=True)
                    wanted = len(extra)
                used = np.concatenate([np.asarray(rows) for _, rows in extra[:wanted]]) if wanted else np.zeros(0, np.int64)
                uses = once_ledger[stream.name]
                if len(np.unique(used)) != len(used) or (uses[used] >= stream.once).any():
                    raise SystemExit(f'limited stream {stream.name}: a row would be drawn twice in a pass or more than {stream.once} times')
                np.add.at(uses, used, 1)
                stream.fit = stream.fit[uses[stream.fit] < stream.once]   # rows at their limit are never drawn again
                np.save(stream.ledger, uses)
                print('limited stream', json.dumps(dict(stream=stream.name, epoch=epoch, most_uses=stream.once, drawn_this_pass=int(len(used)), draws=int(uses.sum()), left=int(len(stream.fit)))), flush=True)
            plan += [(width, rows, stream) for width, rows in extra[:wanted]]
        if streams:
            np.random.default_rng(2000 + a.seed + epoch).shuffle(plan)
            if a.context or a.next_latent:                       # long10: what this pass draws, batches and padded tokens per row set
                drawn = {}
                for width, rows, source in plan:
                    key = 'main' if source is None else getattr(source, 'name', '?')
                    count, tokens_of = drawn.get(key, (0, 0))
                    drawn[key] = (count + 1, tokens_of + width * len(rows))
                print('pass plan', json.dumps(dict(epoch=epoch, batches=len(plan), streams={k: dict(batches=c, share=round(c / len(plan), 4), padded_tokens=t) for k, (c, t) in drawn.items()})), flush=True)
        if views:                                                # long10 (Fable's final review): where the answers of this pass's view rows start, FULL and COMPACT apart
            edges = [0, 256, 512, 654, 800, 1000, 1200, 1400, 10 ** 6]
            spread = {}
            for held_stream, sampler, _ in views:
                rows_drawn = [rows for _, rows, source in plan if source is held_stream]
                if not rows_drawn:
                    continue
                rows_drawn = np.concatenate(rows_drawn)
                at = held_stream.starts[rows_drawn]
                flags = getattr(sampler, 'pass_compact', None)
                parts = {'compact': at[flags[rows_drawn]], 'full': at[~flags[rows_drawn]]} if flags is not None and len(flags) >= len(held_stream.fit) else {'rows': at}
                for part, starts_of in parts.items():
                    spread[f'{held_stream.name.split(":")[2]} {part}'] = dict(rows=int(len(starts_of)), median=int(np.median(starts_of)) if len(starts_of) else None,
                                                                             counts=np.histogram(starts_of, edges)[0].tolist())
            wide = [width for width, _, _ in plan]
            print('answer starts', json.dumps(dict(epoch=epoch, edges=edges[:-1], streams=spread, batches_wider_than_654=round(float(np.mean(np.asarray(wide) > 654)), 5),
                                                   batches_wider_than_1000=round(float(np.mean(np.asarray(wide) > 1000)), 5))), flush=True)
        for index, (width, rows, source) in enumerate(plan):
            if index < skip:
                continue
            if step >= total:
                break
            if source is not None and getattr(source, 'family', None) is not None:     # dose of a family stream: rows and scored tokens drawn
                source.drawn = getattr(source, 'drawn', 0) + len(rows)
                source.drawn_scored = getattr(source, 'drawn_scored', 0) + int((source.lengths[rows] - source.starts[rows]).sum())
            for o, lrs in zip(optimizers, base):
                for g, lr in zip(o.param_groups, lrs):
                    g['lr'] = lr * schedule(step)
            paired = contrast_loss(net, width, rows) if contrast is not None and source is None and contrast_rng.random() < a.contrast_share else None
            family_pair = paired is None and source is not None and bool(getattr(source, 'pair_weight', 0))
            if family_pair:
                paired = family_pair_loss(net, width, rows, source)
            nll = None                                           # --row-log: the per-position loss of this batch (not for contrast updates)
            if paired is not None:
                x, loss, right = paired
                (family_right if family_pair else pairs_right).append(right)
                if latent_step is not None:                      # the progress line reads token_loss: a pair batch has no next-latent terms
                    token_loss = loss
            elif a.accumulate > 1:
                x, w = batch_of(width, rows, source, training=True)
                loss = None                                         # taken below, in pieces
            elif latent_step is not None:                        # long10: the token loss plus the ramped next-latent terms
                x, w = batch_of(width, rows, source, training=True)
                nll, loss, token_loss = loss_of(net, x, w, latent_at=step)
            elif aux_on:                                         # latent1: the token loss plus the fingerprint and contrastive terms
                x, w = batch_of(width, rows, source, training=True)
                nll, loss, token_loss = loss_of(net, x, w, aux=(rows, source))
            else:
                x, w = batch_of(width, rows, source, training=True)
                nll, loss = loss_of(net, x, w)
            for o in optimizers:
                o.zero_grad(set_to_none=True)
            if loss is None:
                strata = recorded[1] if recorded[0] is x else None  # --soft-intensity, scheme 1: each piece goes by its own rows' strata
                pieces = []

                def piece(first, stop):
                    if strata is not None:
                        recorded[0], recorded[1] = x[first:stop], strata[first:stop]
                        out = loss_of(net, recorded[0], w[first:stop])[0]
                    else:
                        out = loss_of(net, x[first:stop], w[first:stop])[0]
                    if row_log is not None:
                        pieces.append(out.detach())
                    return out
                loss = split_backward(piece, w, a.accumulate)
                nll = torch.cat(pieces) if row_log is not None and sum(len(q) for q in pieces) == len(x) else None
            else:
                loss.backward()
            if row_log is not None and nll is not None:
                log_rows(rows, source, nll, w, x, step + 1, schedule(step))
            torch.nn.utils.clip_grad_norm_(fitted if latent_step is not None or nce_heads is not None else model.parameters(), 1.)    # with the step model: one norm over everything fitted
            for o in optimizers:
                o.step()
            if ema:
                with torch.no_grad():
                    decay = min(a.ema, (1 + step) / (10 + step))
                    if a.ema_foreach:                            # one multi-tensor kernel instead of one launch a tensor; the same lerp
                        torch._foreach_lerp_(ema, [live.detach() for live in model.parameters()], 1 - decay)
                    else:
                        for e, live in zip(ema, model.parameters()):
                            e.lerp_(live.detach(), 1 - decay)
            step += 1
            seen_tokens += int(x.numel()); real_tokens += int((lengths if source is None else source.lengths)[rows].sum())
            if step - first_step == a.warm_steps:              # throughput and a time budget are counted after compilation and warm-up
                seen_tokens, real_tokens, clock, paused = 0, 0, time.time(), 0.
                train_start = clock
            if a.profile_steps and step - first_step == a.warm_steps + 10:
                profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
                profiler.__enter__(); profiled_from = time.time()
            if a.profile_steps and step - first_step == a.warm_steps + 10 + a.profile_steps:
                torch.cuda.synchronize(); profiler.__exit__(None, None, None)
                averages = profiler.key_averages()
                (a.out / 'profile.txt').write_text(f'{a.profile_steps} updates in {time.time() - profiled_from:.2f} s\n' + averages.table(sort_by='self_device_time_total', row_limit=80))
                (a.out / 'profile.json').write_text(json.dumps([dict(name=e.key, self_device_us=e.self_device_time_total, count=e.count, cpu_us=e.self_cpu_time_total) for e in averages]))
            if step % 200 == 0 and step - first_step > a.warm_steps:
                elapsed = time.time() - clock
                print(f'step {step}/{total} epoch {epoch} loss {(token_loss if latent_step is not None or (aux_on and paired is None) else loss).item():.4f} tokens/s {seen_tokens / elapsed:.0f} unpadded/s {real_tokens / elapsed:.0f}'
                      + (f' pairs right {np.mean(pairs_right[-50:]):.3f}' if pairs_right else '')
                      + (f' family pairs right {np.mean(family_right[-50:]):.3f}' if family_right else '')
                      + (f' latent {float(latent_seen["distance"]) / max(1, latent_seen["updates"]):.4f} kl {float(latent_seen["kl"]) / max(1, latent_seen["updates"]):.4f} ramp {latent_ramp(step - 1):.3f}' if latent_step is not None else '')
                      + (f' rate {schedule(step - 1):.3f}' if a.cycle_updates else '')
                      + (f' peak GB {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}' if kind == 'cuda' else ''), file=log, flush=True)
            stop = bool(a.max_minutes) and time.time() - train_start >= 60 * a.max_minutes
            if step % a.eval_every == 0 or step == total or stop:
                pause_from = time.time()
                scored_now = not a.held_every or step % a.held_every == 0 or step == total or stop
                held_nll, state_dict = held_loss(scored_now)
                evaluated = time.time() - pause_from
                state = dict(model=state_dict, config=model.config, step=step, held_peak_nll=held_nll, args=vars(a) | {'out': str(a.out)}, data=data_prints)
                latent_line = {}
                if latent_step is not None:                       # the terms since the last line, and on this update's batch the size of each loss's gradient
                    latent_line = dict(next_latent_distance=round(float(latent_seen['distance']) / max(1, latent_seen['updates']), 5),
                                       next_latent_kl=round(float(latent_seen['kl']) / max(1, latent_seen['updates']), 5),
                                       next_latent_sources=round(latent_seen['sources'] / max(1, latent_seen['updates']), 1), next_latent_ramp=round(latent_ramp(step - 1), 4),
                                       **(latent_gradients(*latent_seen['batch'], step - 1) if 'batch' in latent_seen else {}))
                    latent_seen.update(distance=0., kl=0., sources=0, updates=0)
                if aux_on and aux_seen['updates']:                # latent1: per row since the last line
                    latent_line.update(fp_bce=round(float(aux_seen['fp']) / max(1, aux_seen['fp_rows']), 5), fp_rows=int(aux_seen['fp_rows']),
                                       nce=round(float(aux_seen['nce']) / max(1, aux_seen['nce_rows']), 5), nce_right=round(float(aux_seen['nce_right']) / max(1, aux_seen['nce_rows']), 4),
                                       nce_rows=int(aux_seen['nce_rows']))
                    aux_seen.update(fp=0., fp_rows=0, nce=0., nce_right=0., nce_rows=0, updates=0)
                if a.input_attention == 'full':                   # S298: rows read with an input block both ways; a scored position zeroed is a layout the rule does not fit
                    latent_line.update(input_block_rows=int(input_seen['rows']), input_block_scored_zeroed=int(input_seen['scored_zeroed']))
                    input_seen.update(rows=0, scored_zeroed=0)
                if family_seen['pairs']:                          # pair batches since the last line: share the row wins, mean neg-minus-row summed loss, its mean size
                    latent_line.update(family_pairs=family_seen['pairs'], family_pairs_right=round(family_seen['right'] / family_seen['pairs'], 4),
                                       family_pair_gap=round(family_seen['gap'] / family_seen['pairs'], 4), family_pair_abs_gap=round(family_seen['abs'] / family_seen['pairs'], 6))
                    family_seen.update(pairs=0, right=0., gap=0., abs=0.)
                drawn = {s.folder.name: [int(getattr(s, 'drawn', 0)), int(getattr(s, 'drawn_scored', 0))] for s in streams if getattr(s, 'family', None) is not None}
                if drawn:                                          # cumulative since this run started: [rows, scored tokens] per family stream
                    latent_line['family_drawn'] = drawn
                more = dict(live={k: v.detach().clone() for k, v in model.state_dict().items()}, optimizers=[o.state_dict() for o in optimizers], ema=ema, epoch=epoch,
                            position=index + 1, views=view_state, best=best if held_nll is None else min(best, held_nll), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if kind == 'cuda' else None)
                if 'latent' in optimizer_names or 'aux' in optimizer_names or 'lora' in optimizer_names:      # written only when the old layout (base optimizers, then the feature map's) does not say it
                    more['optimizer_names'] = list(optimizer_names)
                if nce_heads is not None:
                    more['nce'] = {k: v.detach().clone() for k, v in nce_heads.state_dict().items()}
                if latent_step is not None:
                    more['latent'] = {k: v.detach().clone() for k, v in latent_step.state_dict().items()}
                snapshot_line = {}
                if a.snapshots:                                  # weights only, float16, one per evaluation, never pruned; before the checkpoint, so every saved step has one
                    snapshot_from = time.time()
                    _, size = save_snapshot(a.out, state)
                    snapshot_line = dict(snapshot_mb=round(size / 2 ** 20, 1), snapshot_seconds=round(time.time() - snapshot_from, 2))
                row_line = row_log.write_part(step) if row_log is not None else None     # before the checkpoint: a restart from it finishes this part
                for name in ['latest.pt'] + ([f'step-{step}.pt'] if a.keep_every and step % a.keep_every == 0 else []):
                    torch.save(dict(state, resume=more), a.out / (name + '.tmp'))      # `model` is what is evaluated (the averaged weights with --ema); `resume` continues the run
                    (a.out / (name + '.tmp')).replace(a.out / name)                   # a reader or a restart never sees half a file
                if row_log is not None:                          # after it: flags into flags.tsv, the chunk final, chunks past --row-log-keep-days deleted
                    row_log.commit(step)
                    print('row log', json.dumps(dict(step=step, first=row_line['first'], rows=row_line['rows'], flagged=row_line['flagged'], megabytes=round(row_line['bytes'] / 2 ** 20, 2),
                                                     seconds=row_line['seconds'], flagged_by_set={k: v['flagged'] for k, v in row_line['streams'].items() if v['flagged']})), flush=True)
                if held_nll is not None and held_nll < best:
                    best = held_nll
                    torch.save(state, a.out / 'best.pt')
                elapsed = time.time() - clock
                paused += time.time() - pause_from
                fitting = max(elapsed - paused, 1e-9)                # tokens_per_second counts evaluation and saving as it always did; fit_* leave them out
                print(json.dumps(dict(step=step, epoch=epoch, held_peak_nll=None if held_nll is None else round(held_nll, 4), **(dict(held_streams=list(held_streams)) if streams and held_nll is not None else {}), best=round(best, 4), minutes=round((time.time() - started) / 60, 1),
                                      tokens_per_second=round(seen_tokens / max(elapsed, 1e-9)), unpadded_per_second=round(real_tokens / max(elapsed, 1e-9)),
                                      fit_tokens_per_second=round(seen_tokens / fitting), fit_unpadded_per_second=round(real_tokens / fitting), **live_held, **latent_line,
                                      evaluation_seconds=round(evaluated, 1), saving_seconds=round(time.time() - pause_from - evaluated, 1), **snapshot_line,
                                      **(dict(peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)) if kind == 'cuda' else {}))), flush=True)
            if stop:
                break
        if stop or step >= total:
            break
        epoch, skip = epoch + 1, 0
    print('done', json.dumps(dict(steps=step, epochs=round(step / per_epoch, 2), final_held_peak_nll=held_nll, best_held_peak_nll=best, minutes=round((time.time() - started) / 60, 1))), flush=True)


if __name__ == '__main__':
    main()
