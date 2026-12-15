"""Computed per-token features of scheme-1 rows for the 40M (long10; the S282 groups of casmi.peak_features ported from
the 316M's scheme-2 tokens to casmi.spectrum_likelihood's tokens; owner, 2026-11-16 23:40 EST: "computed per-peak
features ... ported to the 40M's scheme-1 rows: the pf1 groups").

`features(tokens, groups)` reads only token ids and returns float32 [rows, length, DIM]; the model adds
`Linear(DIM, width)` of it, zero at the start, to the token embeddings. A value at position t depends only on tokens at
positions <= t. Tokens that carry nothing (structure characters, formula counts, labels, controls) get zeros.

Scheme-1 rows (casmi.spectrum_likelihood) hold a mass as W M (whole-number token, thousandths token); its value sits on
the M token, in integer millidaltons (UNIT). A block opens with SEP:
  structure first (format 2)   BOS <structure> SEP <neutral W M | UNK UNK> <precursor W M> <adduct> <instrument> <energy> PK <peaks> EOS
  spectrum first (format 3)    BOS SEP UNK UNK <precursor W M> <adduct> <instrument> <energy> PK <peaks> [SEP UNK UNK <precursor> ... PK <peaks>]...
                               SEP <measured neutral W M> <formula | structure> EOS
so in every layout the precursor's M stands four places after its block's SEP, a neutral mass's M two places after a
SEP, and a fragment's M two places after PK or after the previous peak's intensity token. A peak's intensity is its
bucket b (relative intensity in (2^-(b+1), 2^-b]); the exponent is e = b. Roles by token class and these offsets only:
  precursor   M with W before it and SEP four places back
  neutral     M with W before it and SEP two places back (the structure's mass in format 2, the measured mass in format 3)
  fragment    M with W before it and PK or an intensity token two places back
Groups and columns are those of casmi.peak_features (module text there) with these differences: masses are integer
millidaltons, the waves run over 20 periods 0.002 to 5,000 Da (0.001 Da is one unit and carries nothing at this
precision), tolerances are max(3 mDa, 10 ppm) and isotope sigmas max(1 mDa, 3 ppm), the ~2 Da partner window has 1 mDa
of slack, and up to MAX_LISTED fragments a row (every fragment of a 9 x 48-peak row) get the peak-list groups.
A structure writer writes characters, formula counts (W), thousandths (M) and EOS: a written token is a feature position
only when it is an M after a written W right after the measured mass (SEP four places back); `written_window` gives the
exact features of such tokens from the last five tokens (casmi.spectrum_likelihood._Cache).
"""
import math

from casmi import peak_features as _pf
from casmi import spectrum_likelihood as sl

GROUPS = _pf.GROUPS
UNIT = 1000                                                      # millidaltons a dalton
PERIODS = (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10 ** 4, 2 * 10 ** 4, 5 * 10 ** 4, 10 ** 5, 2 * 10 ** 5,
           5 * 10 ** 5, 10 ** 6, 2 * 10 ** 6, 5 * 10 ** 6)                            # in UNIT: 0.002 .. 5,000 Da
COMMON, ISOTOPES = _pf.COMMON, _pf.ISOTOPES
TOL_UNITS, TOL_PPM, ISO_UNITS, ISO_PPM = 3, 10., 1, 3.
TWO_SLACK = 1                                                    # units of slack on the ~2 Da partner window (1 mDa)
MAX_LISTED = 1024
KENDRICK = _pf.KENDRICK
WINDOW = 5                                                       # tokens that decide a written token's features


def _waves(prefix):
    return [f'{prefix} {s} {p / UNIT:g}' for p in PERIODS for s in ('sin', 'cos')]


COLUMNS = dict(
    mass=_waves('mass') + ['mass defect', 'mass defect per Da', 'mass log', 'mass Kendrick defect', 'mass nominal odd',
                           'role precursor', 'role fragment', 'role neutral'],
    loss=_waves('loss') + [f'loss near {name}' for name, _ in COMMON] + ['loss m/z over precursor', 'loss over precursor'],
    relative=_waves('gap') + ['gap log', 'gap has previous', 'block index', 'to strongest earlier over precursor',
                              'has strongest earlier'] + [f'earlier at -{name}' for name, _ in COMMON],
    intensity=list(_pf.COLUMNS['intensity']),
    isotope=list(_pf.COLUMNS['isotope']),
    ion=list(_pf.COLUMNS['ion']),
    cross=list(_pf.COLUMNS['cross']))
OFFSET, _at = {}, 0
for _g in GROUPS:
    OFFSET[_g] = _at
    _at += len(COLUMNS[_g])
DIM = _at
NAMES = [name for g in GROUPS for name in COLUMNS[g]]
INDEX = {name: i for i, name in enumerate(NAMES)}

# latent1 (S301; owner 2026-11-24 "how do scientists deduce it by hand"): class-aware diagnostic ions and losses of
# natural products, an optional group after the others, so DIM and every model fitted without it are unchanged.
# (name, exact mass, source). Sourced: var/review/lit-20261124/LIT.md rows 47-52 and the papers it cites. "computed"
# marks a mass computed from a formula for an ion or loss that chemists use by convention but LIT.md does not source.
DIAG_IONS = (                                                    # fragment ions, m/z of the singly charged ion
    ('flavonoid 1,3A+ 5,7-diOH', 153.0182, 'LIT.md row 48 (computed for the 5,7-dihydroxy A ring)'),
    ('oleanolic aglycone', 457.3682, 'LIT.md row 49'), ('oleanolic -H2O', 439.3576, 'LIT.md row 49'),
    ('oleanolic -HCOOH', 411.3629, 'LIT.md row 49'), ('oleanolic -HCOOH-H2O', 393.3522, 'LIT.md row 49'),
    ('hederagenin aglycone', 455.3525, 'LIT.md row 49'), ('hederagenin -H2O', 437.3419, 'LIT.md row 49'),
    ('tropane C8H14N+', 124.1121, 'LIT.md row 52, unsourced'),
    ('coumaroyl C9H7O2+', 147.0441, 'LIT.md row 52, unsourced'), ('caffeoyl C9H7O3+', 163.0390, 'LIT.md row 52, unsourced'),
    ('feruloyl C10H9O3+', 177.0546, 'computed'),
    ('hexose oxonium C6H11O5+', 163.0601, 'computed'), ('hexose -H2O C6H9O4+', 145.0495, 'computed'),
    ('hexose -2H2O C6H7O3+', 127.0390, 'computed'), ('deoxyhexose oxonium C6H11O4+', 147.0652, 'computed'),
    ('pentose oxonium C5H9O4+', 133.0495, 'computed'),
    ('tropylium C7H7+', 91.0542, 'computed'),
    ('immonium Leu/Ile', 86.0964, 'computed'), ('immonium Pro', 70.0651, 'computed'), ('immonium Phe', 120.0808, 'computed'),
    ('immonium Tyr', 136.0757, 'computed'), ('immonium Trp', 159.0917, 'computed'), ('immonium His', 110.0713, 'computed'),
    ('quercetin [M+H]+', 303.0499, 'computed'), ('kaempferol/luteolin [M+H]+', 287.0550, 'computed'),
    ('apigenin/genistein [M+H]+', 271.0601, 'computed'), ('naringenin [M+H]+', 273.0757, 'computed'),
    ('myricetin [M+H]+', 319.0448, 'computed'), ('isorhamnetin [M+H]+', 317.0656, 'computed'), ('daidzein [M+H]+', 255.0652, 'computed'),
    ('quinic acid [M-H]-', 191.0561, 'computed'), ('caffeic acid [M-H]-', 179.0350, 'computed'),
    ('caffeic -CO2 [M-H]-', 135.0452, 'computed'))
DIAG_LOSSES = (                                                  # neutral losses not in COMMON
    ('deoxyhexose C6H10O4', 146.0579, 'LIT.md row 47'), ('pentose C5H8O4', 132.0423, 'LIT.md row 47'),
    ('glucuronyl C6H8O6', 176.0321, 'LIT.md row 47'), ('malonyl C3H2O3', 86.0004, 'computed'),
    ('coumaroyl C9H6O2', 146.0368, 'computed'), ('caffeoyl C9H6O3', 162.0317, 'computed'),
    ('feruloyl C10H8O3', 176.0473, 'computed'), ('galloyl C7H4O4', 152.0110, 'computed'),
    ('methyl radical CH3', 15.0235, 'computed'), ('SO3', 79.9568, 'computed'), ('HPO3', 79.9663, 'computed'),
    ('acetic acid C2H4O2', 60.0211, 'computed'), ('prenyl C5H8', 68.0626, 'computed'), ('isobutene C4H8', 56.0626, 'computed'))
COLUMNS['diag'] = ([f'ion near {name}' for name, _, _ in DIAG_IONS] + [f'loss near {name}' for name, _, _ in DIAG_LOSSES]
                   + [f'earlier at -{name}' for name, _, _ in DIAG_LOSSES])
OFFSET['diag'] = DIM
GROUPS_ALL = GROUPS + ('diag',)


def dim(groups=GROUPS):
    """The feature width of a model reading these groups: DIM, and the diagnostic columns when 'diag' is among them."""
    return DIM + (len(COLUMNS['diag']) if 'diag' in tuple(groups) else 0)


def parse_groups(text):
    """casmi.peak_features.parse_groups, plus the optional 'diag' group: 'all' stays the S282 groups; 'all,diag' adds it."""
    if not text or text == 'none':
        return ()
    asked = {g.strip() for g in text.split(',') if g.strip()}
    if 'all' in asked:
        asked = (asked - {'all'}) | set(GROUPS)
    bad = sorted(asked - set(GROUPS_ALL))
    if bad:
        raise ValueError(f'unknown peak feature groups {bad}; known: {GROUPS_ALL}')
    return tuple(g for g in GROUPS_ALL if g in asked)


def waves(q):
    """sin, cos of 2 pi q / P at every period (q: integer millidaltons, any sign): [..., 2 * len(PERIODS)]."""
    import torch
    out = []
    for p in PERIODS:
        phase = torch.remainder(q, p).float() * (2 * math.pi / p)
        out += [torch.sin(phase), torch.cos(phase)]
    return torch.stack(out, -1)


def recover(columns):
    """The integer millidaltons from a value's 2 * len(PERIODS) wave columns (the inverse of `waves`, 0 <= q < 5,000 Da)."""
    import torch
    phase = lambda k: torch.remainder(torch.atan2(columns[..., 2 * k], columns[..., 2 * k + 1]).double() / (2 * math.pi), 1.)
    q = phase(len(PERIODS) - 1) * PERIODS[-1]
    for k in range(len(PERIODS) - 2, -1, -1):
        p = PERIODS[k]
        r = phase(k) * p
        q = q + torch.remainder(r - q + p / 2, p) - p / 2
    return torch.round(q).long()


def features(tokens, groups=GROUPS, defined=False):
    """float32 [rows, length, DIM] (module text). tokens: integer tensor [rows, length] of scheme-1 ids (notes in the
    high bits are ignored). defined: also a bool [rows, length, DIM], True where a column is computed (written) at a
    position, whatever its value: the positions a dropped column's "not given" flag goes to (`drop_columns`)."""
    import torch
    import torch.nn.functional as F
    groups = tuple(groups)
    t = tokens.long() & sl.TOKEN_MASK
    rows, n = t.shape
    dev = t.device
    width = dim(groups)
    out = torch.zeros(rows, n + 1, width, device=dev)            # column n: a sink for writes that are masked out
    given = torch.zeros(rows, n + 1, width, dtype=torch.bool, device=dev) if defined else None
    done = lambda: (out[:, :n], given[:, :n]) if defined else out[:, :n]
    if not groups or n == 0:
        return done()
    use = lambda g: g in groups
    pos = torch.arange(n, device=dev).expand(rows, n)
    back = lambda k: F.pad(t, (k, 0), value=sl.PAD)[:, :n]
    prev, prev2, prev4 = back(1), back(2), back(4)
    in_range = lambda x, first, size: (x >= first) & (x < first + size)
    pair = in_range(t, sl.MILLI0, sl.MILLI) & in_range(prev, sl.WHOLE0, sl.WHOLE)
    q = torch.where(pair, (prev - sl.WHOLE0) * UNIT + (t - sl.MILLI0), torch.zeros_like(t))
    is_prec = pair & (prev4 == sl.SEP)
    is_mass = pair & (prev2 == sl.SEP)
    mark = lambda x: in_range(x, sl.INTENSITY0, sl.INTENSITY)
    exponent = lambda x: torch.where(mark(x), (x - sl.INTENSITY0).float(), torch.full_like(x, -1, dtype=torch.float))
    is_frag = pair & ((prev2 == sl.PK) | mark(prev2))
    opens = t == sl.SEP
    block = torch.cumsum(opens.long(), 1)
    last_sep = _pf._last(opens, pos)
    at_sep = lambda offset: torch.where(last_sep >= 0, t.gather(1, (last_sep + offset).clamp(0, n - 1)), torch.full_like(t, sl.PAD))
    prec_q = torch.where(in_range(at_sep(3), sl.WHOLE0, sl.WHOLE) & in_range(at_sep(4), sl.MILLI0, sl.MILLI) & (pos - last_sep >= 4),
                         (at_sep(3) - sl.WHOLE0) * UNIT + at_sep(4) - sl.MILLI0, torch.full_like(t, -1))
    prec_ok = prec_q > 0
    is_energy = in_range(t, sl.ENERGY0, sl.ENERGY)
    last_energy = _pf._last(is_energy, pos)
    energy_tok = t.gather(1, last_energy.clamp(min=0)) - sl.ENERGY0
    ev = torch.where((last_energy > last_sep) & (last_sep >= 0) & (energy_tok < sl.ENERGY - 1), energy_tok.float() * 5., torch.full_like(q, -1, dtype=torch.float))
    x, prec_x = q.float() / UNIT, prec_q.clamp(min=0).float() / UNIT
    tolerance = lambda v, units, ppm: _pf._tolerance(v, units, ppm)

    def put(group, mask, values):                                # values [rows, n, k] at the positions where mask holds
        o = OFFSET[group]
        out[:, :n, o:o + values.shape[-1]] = torch.where(mask[..., None], values, out[:, :n, o:o + values.shape[-1]])
        if defined:
            given[:, :n, o:o + values.shape[-1]] |= mask[..., None]

    if use('mass'):
        defect = x - torch.round(x)
        kendrick = x * KENDRICK
        put('mass', is_prec | is_frag | is_mass, torch.cat([waves(q), torch.stack([
            defect, defect / x.clamp(min=50.) * 1000., torch.log1p(x) / math.log(4097.), torch.round(kendrick) - kendrick,
            torch.remainder(torch.round(x), 2.), is_prec.float(), is_frag.float(), is_mass.float()], -1)], -1))
    if use('loss'):
        loss = prec_q - q
        sigma = tolerance(prec_q, TOL_UNITS, TOL_PPM)
        near = torch.stack([torch.exp(-.5 * ((loss.float() - round(c * UNIT)) / sigma) ** 2) for _, c in COMMON], -1)
        put('loss', is_frag & prec_ok, torch.cat([waves(loss), near, torch.stack([x / prec_x.clamp(min=1e-3), loss.float() / UNIT / prec_x.clamp(min=1e-3)], -1)], -1))
    if use('ion'):
        put('ion', is_energy & (ev >= 0) & prec_ok, torch.stack([ev / 100., ev / prec_x.clamp(min=1.) * 10.], -1))
    if use('diag'):                                              # latent1: ions near a diagnostic m/z, losses near a diagnostic loss
        sigma_q = tolerance(q, TOL_UNITS, TOL_PPM)
        ions = torch.stack([torch.exp(-.5 * ((q.float() - round(m * UNIT)) / sigma_q) ** 2) for _, m, _ in DIAG_IONS], -1)
        put('diag', is_frag, ions)
        loss = prec_q - q
        sigma_l = tolerance(prec_q, TOL_UNITS, TOL_PPM)
        losses = torch.stack([torch.exp(-.5 * ((loss.float() - round(m * UNIT)) / sigma_l) ** 2) for _, m, _ in DIAG_LOSSES], -1)
        o = OFFSET['diag'] + len(DIAG_IONS)
        mask = is_frag & prec_ok
        out[:, :n, o:o + losses.shape[-1]] = torch.where(mask[..., None], losses, out[:, :n, o:o + losses.shape[-1]])
        if defined:
            given[:, :n, o:o + losses.shape[-1]] |= mask[..., None]

    if not any(use(g) for g in ('relative', 'intensity', 'isotope', 'ion', 'cross', 'diag')):
        return done()
    P = min(n // 3 + 1, MAX_LISTED)                             # peak slots: a peak takes three tokens
    rank = torch.cumsum(is_frag.long(), 1) - 1
    slot = torch.where(is_frag & (rank < P), rank, torch.full_like(rank, P))
    gather_into = lambda values, fill: torch.full((rows, P + 1), fill, dtype=values.dtype, device=dev).scatter(1, slot, values)[:, :P]
    pp = gather_into(pos, -1)                                    # position of each listed peak's M
    valid = pp >= 0
    pq = torch.where(valid, gather_into(q, 0), torch.zeros_like(pp))
    pb = torch.where(valid, gather_into(block, -1), torch.full_like(pp, -1))
    pprec = gather_into(prec_q, -1)
    pprec_ok = pprec > 0
    over_prec = lambda v: torch.where(pprec_ok, v.float() / pprec.clamp(min=1).float(), torch.zeros_like(v, dtype=torch.float))
    pev = gather_into(ev, -1.)
    following = F.pad(t, (0, 1), value=sl.PAD)[:, 1:]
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
        if defined:
            given[rows_, torch.where(mask & valid, at, torch.full_like(at, n)), o:o + values.shape[-1]] = True

    at_f, at_i = pp.clamp(min=0), (pp + 1).clamp(min=0)
    with_int = valid & known & (pp + 1 < n)

    if use('relative'):
        start = torch.cummax(torch.where((i_[None] == 0) | (pb != F.pad(pb, (1, 0), value=-2)[:, :P]), i_[None].expand(rows, P), torch.full_like(pp, -1)), 1).values
        has_prev = valid & (i_[None] > start)
        gap = torch.where(has_prev, pq - F.pad(pq, (1, 0))[:, :P], torch.zeros_like(pq))
        best, best_j = torch.where(same & known_j, pbk[:, None, :], big).min(2)
        has_best = best < 99
        to_best = torch.where(has_best, over_prec(pq - pq.gather(1, best_j)), torch.zeros_like(pq, dtype=torch.float))
        sigma = tolerance(pq, TOL_UNITS, TOL_PPM)[:, :, None]
        counts = torch.stack([(same & ((diff - round(c * UNIT)).abs().float() <= sigma)).sum(2) for _, c in COMMON], -1).float()
        # 'gap log' is signed, as on the 316M (2a2c642): a row listing peaks out of m/z order has gaps below -1 Da, where log1p is NaN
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
            last = _pf._last(here[:, :n], pos)
            o = OFFSET['ion']
            carried = out[:, :n, o + 2:o + 7].gather(1, last.clamp(min=0)[..., None].expand(-1, -1, 5))
            out[:, :n, o + 7:o + 12] = torch.where((is_mass & (last >= 0))[..., None], carried, out[:, :n, o + 7:o + 12])
            if defined:
                given[:, :n, o + 7:o + 12] |= (is_mass & (last >= 0))[..., None]

    if use('isotope'):
        sigma = tolerance(pq, ISO_UNITS, ISO_PPM)[:, :, None]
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
        two = same & known_j & (off2.abs() <= 3 * sigma + TWO_SLACK)
        two_j = torch.where(two, -off2.abs(), torch.full_like(off2, -1e9)).max(2).indices
        two_bk = torch.where(two.any(2), pbk.gather(1, two_j), torch.full_like(pbk, -1.))
        put_at('isotope', 0, at_f, valid, torch.stack(near + [torch.where(has13, torch.pow(2., -partner_bk), torch.zeros_like(rel)), has13.float()], -1))
        ratio13 = torch.where(has13 & known, partner_bk - pbk, torch.zeros_like(rel))      # log2 (this / partner)
        carbons = torch.where(has13 & known, torch.clamp(torch.pow(2., ratio13) / .0107, max=150.) / 100., torch.zeros_like(rel))
        ratio2 = torch.where((two_bk >= 0) & known, two_bk - pbk, torch.zeros_like(rel))
        put_at('isotope', 6, at_i, with_int, torch.stack([ratio13 / 7., carbons, ratio2 / 7.], -1))

    if use('diag'):                                              # latent1: earlier (lower) peaks of the block one diagnostic loss below this one
        sigma = tolerance(pq, TOL_UNITS, TOL_PPM)[:, :, None]
        counts = torch.stack([(same & ((diff - round(m * UNIT)).abs().float() <= sigma)).sum(2) for _, m, _ in DIAG_LOSSES], -1).float()
        put_at('diag', len(DIAG_IONS) + len(DIAG_LOSSES), at_f, valid, torch.log1p(counts))

    if use('cross'):
        sigma = tolerance(pq, TOL_UNITS, TOL_PPM)[:, :, None]
        match = earlier & (pb[:, :, None] != pb[:, None, :]) & known_j & (diff.abs().float() <= sigma)
        found = match.any(2)
        best, best_j = torch.where(match, pbk[:, None, :], big).min(2)
        other_ev = pev.gather(1, best_j)
        energy_diff = torch.where(found & (pev >= 0) & (other_ev >= 0), (pev - other_ev) / 100., torch.zeros_like(pev))
        put_at('cross', 0, at_f, valid, torch.stack([found.float(), torch.where(found, torch.pow(2., -best), torch.zeros_like(best)),
                                                     energy_diff, torch.log1p(match.sum(2).float())], -1))
    return done()


def drop_columns(values, given, shares, generator=None):
    """Feature dropout (owner, 2026-11-17 01:4x EST: "sometimes we don't report the features. randomly chosen each
    time. we randomly pick 40% of features not to compute for the model"; 01:5x EST: the share hidden is drawn for
    every row from {0%, 20%, 40%}, each a third of the time): for every row a share is drawn from `shares` (equal
    chances), then round(share x DIM) columns drawn afresh, uniformly without replacement, are left out for the whole
    row (zero, no rescaling), and a "not given" flag is set for them where they would have carried a value (`given`),
    since 0 is a legitimate value of most columns. Returns [rows, length, 2 x DIM]: the values, then the flags. Tokens
    are never touched. shares: one share or a sequence of them."""
    import torch
    rows, dim = values.shape[0], values.shape[-1]
    shares = torch.as_tensor([float(s) for s in (shares if hasattr(shares, '__len__') else [shares])], device=values.device)
    pick = torch.randint(0, len(shares), (rows,), device=values.device, generator=generator)
    k = torch.round(shares[pick] * dim).long()                    # columns hidden in each row
    rank = torch.rand(rows, dim, device=values.device, generator=generator).argsort(-1).argsort(-1)       # a random order of the columns
    dropped = (rank < k[:, None])[:, None, :]                     # [rows, 1, DIM]
    return torch.cat([values.masked_fill(dropped, 0.), (given & dropped).to(values.dtype)], -1)


def all_given(values):
    """The input of a model fitted with feature dropout when nothing is dropped (reading): the values, then zero flags."""
    import torch
    return torch.cat([values, torch.zeros_like(values)], -1)


def written_window(window, groups=GROUPS):
    """float32 [rows, DIM]: the features of the last token of each row of `window` ([rows, WINDOW] token ids, the last
    WINDOW tokens of a row up to the token just written; PAD where the row is shorter). Exact for tokens a structure
    writer writes (characters, W, M, EOS): such a token can only be a precursor-role M (SEP four places back), whose
    columns depend on these five tokens alone; the role of a fragment, neutral mass, energy or intensity token needs
    a token a writer never writes (PK, SEP, an intensity or an energy token) at most two places back."""
    return features(window, groups)[:, -1]          # a model fitted with feature dropout reads them through all_given
