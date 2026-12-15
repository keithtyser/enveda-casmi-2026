"""Computed per-token features of scheme-2 rows for the 316M (S282; owner, 2026-11-15 19:0x EST: "embed features into
the token vectors that are given in the prompt", "various calculations of each peak", "even more ... for each molecule
or ion", "isotope", "relative values for each").

`features(tokens, groups)` reads only token ids (casmi.tokens2) and returns float32 [rows, length, DIM]; the model adds
`Linear(DIM, width)` of it, zero at the start, to the token embeddings. A value at position t depends only on tokens at
positions <= t. Tokens that carry nothing (structure, formula, controls, record tokens) get zeros. The structure writer
(tokens2.write_beam) never writes a fraction, intensity or energy token, so every token it writes has zero features and
the cached writer adds none (the cache checks this).

A mass is W F (whole-number token, ten-thousandths token); its value sits on the F token. A peak's intensity is its
bucket b (S237: relative intensity in [2^-(b+1), 2^-b]) or its record level l (S273: in [2^-(l+1)/2, 2^-l/2]); both
become one exponent e = b or l / 2, relative intensity 2^-e. Groups (`COLUMNS` names every column):
  mass       F of every precursor (after ACQ), fragment (after PK or an intensity token) and neutral or candidate mass
             (after MASS): sin/cos of the exact value at periods 0.001 to 5,000 Da (from the integer ten-thousandths: the
             value is recoverable exactly), mass defect, defect per Da, log value, Kendrick (CH2) mass defect, nominal
             parity (nitrogen rule on a neutral mass), role.
  loss       fragment F: neutral loss to the block's precursor (sin/cos), closeness to 15 common losses, m/z / precursor,
             loss / precursor.
  relative   fragment F: gap to the previous peak of the block (sin/cos, log), index in the block, m/z difference to the
             strongest earlier peak of the block / precursor, and for 15 common differences the count of earlier peaks
             of the block that far below it. The gap to the next peak is the next peak's previous gap.
  intensity  fragment intensity token: bucket, relative intensity, share of the block's earlier peaks that are
             stronger, strongest of the block so far, cumulative relative intensity of the block so far.
  isotope    fragment F: closeness of an earlier block peak 1.00336 (13C), 1.99580 (34S), 1.99705 (37Cl), 1.99795 (81Br)
             Da below, the 13C partner's intensity; intensity token: log2 intensity ratio to the 13C partner, the carbon
             count it implies (1.07% a carbon; buckets are factors of two, so the count is within a factor of two), log2
             ratio to the ~2 Da partner. Peaks are in ascending m/z, so the heavier peak carries the feature.
  ion        the block's energy token (a record box's last): eV, eV / precursor; fragment intensity token: the block so far: peaks, spectral entropy,
             strongest peak's m/z / precursor, intensity share above half the precursor, block number; F of a MASS pair
             (P2S rows, after the spectra): the same five as of the last peak before it.
  cross      fragment F: a peak of an earlier block at the same m/z (tolerance below), its relative intensity, the
             energy difference to that block, how many such peaks (the breakdown curve across energies).
A group left out keeps its columns at zero, so the projection has one shape for every choice of groups. Tolerance:
max(3 mDa, 10 ppm); isotope spacings: sigma max(1 mDa, 3 ppm). At most MAX_LISTED fragments a row get the peak-list
groups (relative, intensity, isotope, ion stats, cross); mass and loss reach every fragment.
"""
import math

from casmi import record2
from casmi import tokens2 as t2

GROUPS = ('mass', 'loss', 'relative', 'intensity', 'isotope', 'ion', 'cross')
UNIT = 10000                                                     # ten-thousandths a dalton
PERIODS = (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10 ** 4, 2 * 10 ** 4, 5 * 10 ** 4, 10 ** 5, 2 * 10 ** 5, 5 * 10 ** 5,
           10 ** 6, 2 * 10 ** 6, 5 * 10 ** 6, 10 ** 7, 2 * 10 ** 7, 5 * 10 ** 7)       # in UNIT: 0.001 .. 5,000 Da
COMMON = (('CH2', 14.01565), ('O', 15.99491), ('CH4', 16.03130), ('NH3', 17.02655), ('H2O', 18.01056), ('C2H2', 26.01565),
          ('HCN', 27.01090), ('CO', 27.99491), ('C2H4', 28.03130), ('CH2O', 30.01056), ('CH3OH', 32.02621),
          ('C2H2O', 42.01056), ('CO2', 43.98983), ('CH2O2', 46.00548), ('C6H10O5', 162.05282))
ISOTOPES = (('13C', 1.003355), ('34S', 1.995796), ('37Cl', 1.997050), ('81Br', 1.997953))
TOL_UNITS, TOL_PPM, ISO_UNITS, ISO_PPM = 30, 10., 10, 3.
MAX_LISTED = 3 * t2.MAX_PEAKS
KENDRICK = 14. / 14.01565


def _waves(prefix):
    return [f'{prefix} {s} {p / UNIT:g}' for p in PERIODS for s in ('sin', 'cos')]


COLUMNS = dict(
    mass=_waves('mass') + ['mass defect', 'mass defect per Da', 'mass log', 'mass Kendrick defect', 'mass nominal odd',
                           'role precursor', 'role fragment', 'role neutral'],
    loss=_waves('loss') + [f'loss near {name}' for name, _ in COMMON] + ['loss m/z over precursor', 'loss over precursor'],
    relative=_waves('gap') + ['gap log', 'gap has previous', 'block index', 'to strongest earlier over precursor',
                              'has strongest earlier'] + [f'earlier at -{name}' for name, _ in COMMON],
    intensity=['intensity bucket', 'intensity relative', 'intensity stronger share', 'intensity strongest so far',
               'intensity cumulative'],
    isotope=[f'isotope {name} below' for name, _ in ISOTOPES] + ['isotope 13C partner intensity', 'isotope has 13C partner',
                                                                'isotope 13C log2 ratio', 'isotope carbons', 'isotope 2 Da log2 ratio'],
    ion=['ion energy', 'ion energy over precursor'] + [f'ion block {s}' for s in ('peaks', 'entropy', 'strongest over precursor', 'share above half', 'number')]
        + [f'ion last block {s}' for s in ('peaks', 'entropy', 'strongest over precursor', 'share above half', 'number')],
    cross=['cross found', 'cross intensity', 'cross energy difference', 'cross count'])
OFFSET, _at = {}, 0
for _g in GROUPS:
    OFFSET[_g] = _at
    _at += len(COLUMNS[_g])
DIM = _at
NAMES = [name for g in GROUPS for name in COLUMNS[g]]
INDEX = {name: i for i, name in enumerate(NAMES)}


def parse_groups(text):
    """'all', '' / 'none' or a comma list of GROUPS -> tuple of groups in GROUPS order."""
    if not text or text == 'none':
        return ()
    if text == 'all':
        return GROUPS
    asked = {g.strip() for g in text.split(',') if g.strip()}
    bad = sorted(asked - set(GROUPS))
    if bad:
        raise ValueError(f'unknown peak feature groups {bad}; known: {GROUPS}')
    return tuple(g for g in GROUPS if g in asked)


def _last(mask, positions):
    """Per row, the last position <= t where `mask` holds; -1 before the first."""
    import torch
    return torch.cummax(torch.where(mask, positions, torch.full_like(positions, -1)), 1).values


def waves(q):
    """sin, cos of 2 pi q / P at every period (q: integer ten-thousandths, any sign): [..., 2 * len(PERIODS)]."""
    import torch
    out = []
    for p in PERIODS:
        phase = torch.remainder(q, p).float() * (2 * math.pi / p)
        out += [torch.sin(phase), torch.cos(phase)]
    return torch.stack(out, -1)


def recover(columns):
    """The integer ten-thousandths from a value's 2 * len(PERIODS) wave columns (the inverse of `waves`, for 0 <= q <
    the largest period): the largest period gives the value roughly, each smaller one fixes it modulo its period."""
    import torch
    phase = lambda k: torch.remainder(torch.atan2(columns[..., 2 * k], columns[..., 2 * k + 1]).double() / (2 * math.pi), 1.)
    q = phase(len(PERIODS) - 1) * PERIODS[-1]
    for k in range(len(PERIODS) - 2, -1, -1):
        p = PERIODS[k]
        r = phase(k) * p
        q = q + torch.remainder(r - q + p / 2, p) - p / 2
    return torch.round(q).long()


def _tolerance(q, units, ppm):
    import torch
    return torch.clamp(q.abs().float() * (ppm * 1e-6), min=float(units))


def features(tokens, groups=GROUPS, defined=False):
    """float32 [rows, length, DIM] (module text). tokens: integer tensor [rows, length] of scheme-2 ids. defined: also
    return a bool [rows, length, DIM] that holds where a column is written (where it carries a value, zero or not): the
    positions a hidden column's 'not given' flag goes to under feature dropout (build_model's feature_dropout)."""
    import torch
    import torch.nn.functional as F
    groups = tuple(groups)
    t = tokens.long()
    rows, n = t.shape
    dev = t.device
    out = torch.zeros(rows, n + 1, DIM, device=dev)              # column n: a sink for writes that are masked out
    seen = torch.zeros(rows, n + 1, DIM, dtype=torch.bool, device=dev) if defined else None
    done = lambda: (out[:, :n], seen[:, :n]) if defined else out[:, :n]
    if not groups or n == 0:
        return done()
    use = lambda g: g in groups
    pos = torch.arange(n, device=dev).expand(rows, n)
    back = lambda k: F.pad(t, (k, 0), value=t2.PAD)[:, :n]
    prev, prev2 = back(1), back(2)
    in_range = lambda x, first, size: (x >= first) & (x < first + size)
    pair = in_range(t, t2.FRAC0, t2.FRAC) & in_range(prev, t2.WHOLE0, t2.WHOLE)
    q = torch.where(pair, (prev - t2.WHOLE0) * UNIT + (t - t2.FRAC0), torch.zeros_like(t))
    is_prec = pair & (prev2 == t2.ACQ)
    is_mass = pair & (prev2 == t2.MASS)
    mark = lambda x: in_range(x, t2.INTENSITY0, t2.INTENSITY) | in_range(x, record2.LEVEL0, record2.LEVELS)
    exponent = lambda x: torch.where(in_range(x, t2.INTENSITY0, t2.INTENSITY), (x - t2.INTENSITY0).float(),
                                     torch.where(in_range(x, record2.LEVEL0, record2.LEVELS), (x - record2.LEVEL0).float() / 2., torch.full_like(x, -1, dtype=torch.float)))
    is_frag = pair & ((prev2 == t2.PK) | mark(prev2))
    acq = t == t2.ACQ
    block = torch.cumsum(acq.long(), 1)
    last_acq = _last(acq, pos)
    at_acq = lambda offset: torch.where(last_acq >= 0, t.gather(1, (last_acq + offset).clamp(0, n - 1)), torch.full_like(t, t2.PAD))
    prec_q = torch.where(in_range(at_acq(1), t2.WHOLE0, t2.WHOLE) & in_range(at_acq(2), t2.FRAC0, t2.FRAC) & (pos - last_acq >= 2),
                         (at_acq(1) - t2.WHOLE0) * UNIT + at_acq(2) - t2.FRAC0, torch.full_like(t, -1))
    prec_ok = prec_q > 0
    is_energy = in_range(t, t2.ENERGY0, t2.ENERGY)
    last_energy = _last(is_energy, pos)
    energy_tok = t.gather(1, last_energy.clamp(min=0)) - t2.ENERGY0
    ev = torch.where((last_energy > last_acq) & (last_acq >= 0) & (energy_tok < t2.ENERGY - 1), energy_tok.float() * 5., torch.full_like(q, -1, dtype=torch.float))
    x, prec_x = q.float() / UNIT, prec_q.clamp(min=0).float() / UNIT

    def put(group, mask, values):                                # values [rows, n, k] at the positions where mask holds
        o = OFFSET[group]
        out[:, :n, o:o + values.shape[-1]] = torch.where(mask[..., None], values, out[:, :n, o:o + values.shape[-1]])
        if seen is not None:
            seen[:, :n, o:o + values.shape[-1]] |= mask[..., None]

    if use('mass'):
        defect = x - torch.round(x)
        kendrick = x * KENDRICK
        put('mass', is_prec | is_frag | is_mass, torch.cat([waves(q), torch.stack([
            defect, defect / x.clamp(min=50.) * 1000., torch.log1p(x) / math.log(4097.), torch.round(kendrick) - kendrick,
            torch.remainder(torch.round(x), 2.), is_prec.float(), is_frag.float(), is_mass.float()], -1)], -1))
    if use('loss'):
        loss = prec_q - q
        sigma = _tolerance(prec_q, TOL_UNITS, TOL_PPM)
        near = torch.stack([torch.exp(-.5 * ((loss.float() - round(c * UNIT)) / sigma) ** 2) for _, c in COMMON], -1)
        put('loss', is_frag & prec_ok, torch.cat([waves(loss), near, torch.stack([x / prec_x.clamp(min=1e-3), loss.float() / UNIT / prec_x.clamp(min=1e-3)], -1)], -1))
    if use('ion'):
        put('ion', is_energy & (ev >= 0) & prec_ok, torch.stack([ev / 100., ev / prec_x.clamp(min=1.) * 10.], -1))

    if not any(use(g) for g in ('relative', 'intensity', 'isotope', 'ion', 'cross')):
        return done()
    P = min(n // 3 + 1, MAX_LISTED)                             # peak slots: a peak takes three tokens
    rank = torch.cumsum(is_frag.long(), 1) - 1
    slot = torch.where(is_frag & (rank < P), rank, torch.full_like(rank, P))
    gather_into = lambda values, fill: torch.full((rows, P + 1), fill, dtype=values.dtype, device=dev).scatter(1, slot, values)[:, :P]
    pp = gather_into(pos, -1)                                    # position of each listed peak's F
    valid = pp >= 0
    pq = torch.where(valid, gather_into(q, 0), torch.zeros_like(pp))
    pb = torch.where(valid, gather_into(block, -1), torch.full_like(pp, -1))
    pprec = gather_into(prec_q, -1)
    pprec_ok = pprec > 0
    over_prec = lambda v: torch.where(pprec_ok, v.float() / pprec.clamp(min=1).float(), torch.zeros_like(v, dtype=torch.float))
    pev = gather_into(ev, -1.)
    following = F.pad(t, (0, 1), value=t2.PAD)[:, 1:]
    pbk = torch.where(valid, gather_into(exponent(following), -1.), torch.full_like(pp, -1, dtype=torch.float))      # e, -1 unknown
    known = pbk >= 0
    rel = torch.where(known, torch.pow(2., -pbk), torch.zeros_like(pq, dtype=torch.float))
    i_ = torch.arange(P, device=dev)
    earlier = (i_[None, :] < i_[:, None])[None] & valid[:, :, None] & valid[:, None, :]    # [rows, i, j]: j listed before i
    same = earlier & (pb[:, :, None] == pb[:, None, :])
    upto = same | (torch.eye(P, dtype=torch.bool, device=dev)[None] & valid[:, :, None])
    known_j = known[:, None, :]
    diff = pq[:, :, None] - pq[:, None, :]                       # q_i - q_j
    big = torch.full((rows, P, P), 99., device=dev)
    rows_ = torch.arange(rows, device=dev)[:, None].expand(rows, P)

    def put_at(group, column, at, mask, values):                 # values [rows, P, k] at token positions `at` of the listed peaks
        o = OFFSET[group] + column
        out[rows_, torch.where(mask & valid, at, torch.full_like(at, n)), o:o + values.shape[-1]] = values
        if seen is not None:
            seen[rows_, torch.where(mask & valid, at, torch.full_like(at, n)), o:o + values.shape[-1]] = True

    at_f, at_i = pp.clamp(min=0), (pp + 1).clamp(min=0)
    with_int = valid & known & (pp + 1 < n)

    if use('relative'):
        start = torch.cummax(torch.where((i_[None] == 0) | (pb != F.pad(pb, (1, 0), value=-2)[:, :P]), i_[None].expand(rows, P), torch.full_like(pp, -1)), 1).values
        has_prev = valid & (i_[None] > start)
        gap = torch.where(has_prev, pq - F.pad(pq, (1, 0))[:, :P], torch.zeros_like(pq))
        best, best_j = torch.where(same & known_j, pbk[:, None, :], big).min(2)
        has_best = best < 99
        to_best = torch.where(has_best, over_prec(pq - pq.gather(1, best_j)), torch.zeros_like(pq, dtype=torch.float))
        sigma = _tolerance(pq, TOL_UNITS, TOL_PPM)[:, :, None]
        counts = torch.stack([(same & ((diff - round(c * UNIT)).abs().float() <= sigma)).sum(2) for _, c in COMMON], -1).float()
        # 'gap log' is signed: rows listing peaks out of m/z order (held-mix) have gaps below -1 Da, where log1p is NaN
        put_at('relative', 0, at_f, valid, torch.cat([waves(gap), torch.stack([
            torch.sign(gap).float() * torch.log1p(gap.abs().float() / UNIT), has_prev.float(), (i_[None] - start).float() / 128., to_best, has_best.float()], -1), torch.log1p(counts)], -1))

    if use('intensity') or use('ion'):
        cum = (upto.float() * rel[:, None, :]).sum(2)
        if use('intensity'):
            before = same.sum(2).float()
            stronger = (same & known_j & (pbk[:, None, :] < pbk[:, :, None])).sum(2).float()
            strongest = ~(same & known_j & (pbk[:, None, :] <= pbk[:, :, None])).any(2)
            put_at('intensity', 0, at_i, with_int, torch.stack([pbk / 7., rel, stronger / before.clamp(min=1.), strongest.float(), torch.log1p(cum)], -1))
        if use('ion'):
            plogp = torch.where(rel > 0, rel * torch.log(rel.clamp(min=1e-12)), torch.zeros_like(rel))
            peaks_so_far = upto.sum(2).float()
            entropy = torch.log(cum.clamp(min=1e-12)) - (upto.float() * plogp[:, None, :]).sum(2) / cum.clamp(min=1e-12)
            entropy = torch.where(peaks_so_far >= 2, entropy / torch.log(peaks_so_far.clamp(min=2.)), torch.zeros_like(entropy))
            top = torch.where(upto & known_j, pbk[:, None, :], big).min(2).indices
            top_ratio = over_prec(pq.gather(1, top))
            above = (upto.float() * rel[:, None, :] * (2 * pq[:, None, :] > pprec[:, :, None]).float()).sum(2) / cum.clamp(min=1e-12) * pprec_ok.float()
            stats = torch.stack([peaks_so_far / 128., entropy, top_ratio, above, pb.float() / 3.], -1)
            put_at('ion', 2, at_i, with_int, stats)
            here = torch.zeros(rows, n + 1, dtype=torch.bool, device=dev)
            here[rows_, torch.where(with_int, at_i, torch.full_like(at_i, n))] = True
            last = _last(here[:, :n], pos)
            o = OFFSET['ion']
            carried = out[:, :n, o + 2:o + 7].gather(1, last.clamp(min=0)[..., None].expand(-1, -1, 5))
            out[:, :n, o + 7:o + 12] = torch.where((is_mass & (last >= 0))[..., None], carried, out[:, :n, o + 7:o + 12])
            if seen is not None:
                seen[:, :n, o + 7:o + 12] |= (is_mass & (last >= 0))[..., None]

    if use('isotope'):
        sigma = _tolerance(pq, ISO_UNITS, ISO_PPM)[:, :, None]
        near = []
        for name, spacing in ISOTOPES:
            off = (diff - round(spacing * UNIT)).float()
            weight = torch.where(same & (off.abs() <= 3 * sigma), torch.exp(-.5 * (off / sigma) ** 2), torch.zeros_like(off))
            near.append(weight.max(2).values)
            if name == '13C':
                partner_w, partner = torch.where(known_j, weight, torch.zeros_like(weight)).max(2)
                has13 = partner_w > 0
                partner_bk = torch.where(has13, pbk.gather(1, partner), torch.full_like(pbk, -1.))
        off2 = (diff - round(1.99705 * UNIT)).float()
        two = same & known_j & (off2.abs() <= 3 * sigma + 10)
        two_j = torch.where(two, -off2.abs(), torch.full_like(off2, -1e9)).max(2).indices
        two_bk = torch.where(two.any(2), pbk.gather(1, two_j), torch.full_like(pbk, -1.))
        put_at('isotope', 0, at_f, valid, torch.stack(near + [torch.where(has13, torch.pow(2., -partner_bk), torch.zeros_like(rel)), has13.float()], -1))
        ratio13 = torch.where(has13 & known, partner_bk - pbk, torch.zeros_like(rel))      # log2 (this / partner)
        carbons = torch.where(has13 & known, torch.clamp(torch.pow(2., ratio13) / .0107, max=150.) / 100., torch.zeros_like(rel))
        ratio2 = torch.where((two_bk >= 0) & known, two_bk - pbk, torch.zeros_like(rel))
        put_at('isotope', 6, at_i, with_int, torch.stack([ratio13 / 7., carbons, ratio2 / 7.], -1))

    if use('cross'):
        sigma = _tolerance(pq, TOL_UNITS, TOL_PPM)[:, :, None]
        match = earlier & (pb[:, :, None] != pb[:, None, :]) & known_j & (diff.abs().float() <= sigma)
        found = match.any(2)
        best, best_j = torch.where(match, pbk[:, None, :], big).min(2)
        other_ev = pev.gather(1, best_j)
        energy_diff = torch.where(found & (pev >= 0) & (other_ev >= 0), (pev - other_ev) / 100., torch.zeros_like(pev))
        put_at('cross', 0, at_f, valid, torch.stack([found.float(), torch.where(found, torch.pow(2., -best), torch.zeros_like(best)),
                                                     energy_diff, torch.log1p(match.sum(2).float())], -1))
    return done()
