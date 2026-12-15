"""End-to-end spectrum prefix for the causal structure writer.

Every supplied peak of every chosen acquisition becomes one token; nothing is binned,
capped or ranked away. A small set of learned latents reads all peak tokens by
cross-attention and becomes the writer's 32 description slots, replacing the fingerprint
bottleneck. m/z phases are computed in float64 before any float32 cast.

The formula counts are an optional hypothesis: rows can declare them unknown, and the
measured neutral mass (precursor m/z and supplied adduct, never a label) is always given.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PERIODS = tuple(2.0 ** k for k in range(-5, 12))  # 0.03125 ... 2048 m/z
PEAK_FEATURES = 4 * len(PERIODS) + 6
SPECTRUM_FEATURES = 4 * len(PERIODS) + 5


def phases(x, sigma=None):
    """sin/cos of x at every period; x is float64, the fractional turn is taken before casting.

    With `sigma` (the standard error of x, same shape and unit) each period's pair is scaled by exp(-2 pi^2 sigma^2 / P^2):
    the expected value of that sine and cosine when x has a Gaussian error sigma (S207). A period much longer than the
    error keeps its full length; one shorter than the error goes to zero, so the value and how well it is known are one vector.
    """
    periods = torch.tensor(PERIODS, dtype=torch.float64, device=x.device)
    turn = torch.remainder(x[..., None] / periods, 1.0).float() * (2 * math.pi)
    out = torch.cat([turn.sin(), turn.cos()], -1)
    if sigma is None:
        return out
    kept = torch.exp(-2 * math.pi ** 2 * (sigma.double()[..., None] / periods) ** 2).float()
    return out * torch.cat([kept, kept], -1)


def mass_error(table, instrument, mz, relative=None):
    """Standard error in Da of an m/z measured on each row's instrument class: sqrt((ppm * mz)^2 + floor^2 + k^2 / relative).

    `table`: dict(ppm, da, optional k), one value per instrument class, fitted on residuals of the fitting split (S207).
    `relative`: a peak's intensity as a share of its spectrum's strongest peak; a weak peak's centre is known worse. Without
    it (a precursor, a neutral mass) the intensity term is left out."""
    pick = lambda name: torch.as_tensor(table[name], dtype=torch.float64, device=mz.device)[instrument]
    square = (pick('ppm') * 1e-6 * mz.double()) ** 2 + pick('da') ** 2
    if relative is not None and 'k' in table:
        square = square + pick('k') ** 2 / relative.double().clamp(1e-4, 1.)
    return torch.sqrt(square)


def peak_features(mz, precursor, intensity, sigma=None):
    """`sigma`: (error of each peak's m/z, error of its precursor), both in Da; the gap's error is their root sum of squares."""
    gap = precursor - mz
    intensity = intensity.float()
    extra = torch.stack([(mz / 1000).float(), (gap / 1000).float(), (mz - torch.round(mz)).float(), intensity,
                         intensity.clamp_min(0).sqrt(), intensity.clamp_min(1e-6).log10() / 6 + 1], -1)
    if sigma is None:
        return torch.cat([phases(mz), phases(gap), extra], -1)
    return torch.cat([phases(mz, sigma[0]), phases(gap, torch.sqrt(sigma[0] ** 2 + sigma[1] ** 2)), extra], -1)


def spectrum_features(precursor, neutral, ce, sigma=None):
    has_mass = torch.isfinite(neutral)
    mass = torch.where(has_mass, neutral, torch.zeros_like(neutral))
    has_ce = torch.isfinite(ce)
    energy = torch.where(has_ce, ce, torch.zeros_like(ce)).float()
    extra = torch.stack([(precursor / 1000).float(), (mass / 1000).float(), has_mass.float(),
                         torch.log1p(energy.clamp_min(0)) / 5, has_ce.float()], -1)
    return torch.cat([phases(precursor, sigma), phases(mass, sigma) * has_mass[..., None], extra], -1)


CONTEXT_FEATURES = 16
CHAIN = .03                         # points of one acquisition chained closer than this are one physical peak (S208)
TWIN, TWIN_WINDOW = 1.00335, .004   # a 13C twin sits this far above its parent


def point_context(mz, intensity, owner, slopes=True):
    """What surrounds each point inside its own acquisition, from the points alone [points, CONTEXT_FEATURES] (S208).

    Columns: 0 tallest of its group; 1 group size; 2 log height against the group's tallest; 3 distance from it (10 mDa units);
    4, 5 a point within CHAIN on the left, on the right; 6, 7 slope of log intensity towards and away from the point (f', per
    10 mDa); 8 their difference (f''); 9, 10 a point one 13C above and its log height against this one; 11, 12 the same below;
    13 rank by intensity in the acquisition (0 strongest, 1 weakest); 14 number of points in the acquisition; 15 log height
    against the mean of the ten points on either side. Nothing is removed and no label is read. `slopes=False` zeroes 4 to 8.
    """
    count = len(mz)
    out = torch.zeros((count, CONTEXT_FEATURES), dtype=torch.float32, device=mz.device)
    if not count:
        return out
    mz, logi = mz.double(), torch.log(intensity.double().clamp_min(1e-12))
    key = owner.double() * 1e5 + mz                     # acquisitions lie 100,000 apart on this axis
    order = torch.argsort(key, stable=True)
    k, m, li, o = key[order], mz[order], logi[order], owner[order]
    inf = torch.tensor(float('inf'), dtype=torch.float64, device=mz.device)
    gap_left = torch.full((count,), float('inf'), dtype=torch.float64, device=mz.device)
    gap_left[1:] = torch.where(o[1:] == o[:-1], m[1:] - m[:-1], inf)
    gap_right = torch.cat([gap_left[1:], inf[None]])
    near_left, near_right = gap_left < CHAIN, gap_right < CHAIN
    group = torch.cumsum((~near_left).long(), 0) - 1
    groups = int(group[-1]) + 1
    size = torch.bincount(group, minlength=groups)
    top = torch.full((groups,), -float('inf'), dtype=torch.float64, device=mz.device).scatter_reduce(0, group, li, 'amax')
    tallest = li >= top[group]
    apex = torch.full((groups,), float('inf'), dtype=torch.float64, device=mz.device).scatter_reduce(0, group[tallest], m[tallest], 'amin')
    tallest = tallest & (m == apex[group])                # one apex per group: the lowest m/z among equally tall points
    left, right = torch.roll(li, 1), torch.roll(li, -1)
    slope_left = torch.where(near_left, (li - left) / (gap_left.clamp_min(1e-6) / .01), torch.zeros_like(li))
    slope_right = torch.where(near_right, (right - li) / (gap_right.clamp_min(1e-6) / .01), torch.zeros_like(li))
    curvature = torch.where(near_left & near_right, slope_right - slope_left, torch.zeros_like(li))

    def strongest(offset):                                # log height of the tallest point within TWIN_WINDOW of m/z + offset, same acquisition
        low, high = torch.searchsorted(k, k + offset - TWIN_WINDOW), torch.searchsorted(k, k + offset + TWIN_WINDOW)
        best = torch.full((count,), -float('inf'), dtype=torch.float64, device=mz.device)
        for step in range(6):                             # a window of 8 mDa holds a handful of points at most
            at = low + step
            best = torch.maximum(best, torch.where(at < high, li[at.clamp(max=count - 1)], -inf))
        return best
    above, below = strongest(TWIN), strongest(-TWIN)
    has_above, has_below = torch.isfinite(above), torch.isfinite(below)
    spectra = int(o.max()) + 1
    points = torch.bincount(o, minlength=spectra)
    start = torch.cumsum(points, 0) - points
    by_height = torch.argsort(o.double() * 1e3 - li, stable=True)       # within an acquisition: strongest first
    rank = torch.empty(count, dtype=torch.float64, device=mz.device)
    rank[by_height] = torch.arange(count, dtype=torch.float64, device=mz.device)
    rank = (rank - start[o]) / (points[o] - 1).clamp_min(1)
    index = torch.arange(count, device=mz.device)
    low, high = torch.maximum(index - 10, start[o]), torch.minimum(index + 10, start[o] + points[o] - 1)
    total = torch.cat([torch.zeros(1, dtype=torch.float64, device=mz.device), torch.cumsum(li, 0)])
    around = (total[high + 1] - total[low]) / (high - low + 1)
    columns = [tallest.double(), torch.log1p(size[group].double()) / 3, (li - top[group]) / 5, ((m - apex[group]) / .01).clamp(-5, 5) / 5,
               near_left.double(), near_right.double(), slope_left.clamp(-5, 5) / 5, slope_right.clamp(-5, 5) / 5, curvature.clamp(-10, 10) / 10,
               has_above.double(), torch.where(has_above, (above - li).clamp(-8, 8) / 8, torch.zeros_like(li)),
               has_below.double(), torch.where(has_below, (li - below).clamp(-8, 8) / 8, torch.zeros_like(li)),
               rank, torch.log1p(points[o].double()) / 8, ((li - around) / 5).clamp(-3, 3)]
    features = torch.stack(columns, -1).float()
    if not slopes:
        features[:, 4:9] = 0
    out[order] = features
    return out


FORMULA_PERIODS = (2., 4., 8., 16., 32., 64.)
FORMULA_PEAK_FEATURES = 20 * (2 + 2 * len(FORMULA_PERIODS)) + 2


def formula_peak_features(fragment, loss):
    """Exact element counts of a peak's fragment formula and of the piece it lacks, as numbers [peaks, FORMULA_PEAK_FEATURES].

    Scaled, logarithmic and periodic encodings of each count, so 12 and 13 carbons differ, plus both rings-plus-double-bonds values.
    """
    x = torch.cat([fragment, loss], -1).float()
    turn = x[..., None] / torch.tensor(FORMULA_PERIODS, device=x.device) * (2 * math.pi)
    rdbe = lambda f: f[:, 0] - (f[:, 1] + f[:, 6:].sum(1)) / 2 + (f[:, 2] + f[:, 5]) / 2 + 1
    extra = torch.stack([rdbe(fragment.float()) / 8, rdbe(loss.float()) / 8], -1)
    return torch.cat([x / 16, torch.log1p(x.clamp_min(0)) / 3, turn.sin().flatten(1), turn.cos().flatten(1), extra], -1)


# Mass-rotary attention: the score between two peaks depends on their exact m/z difference.
# Half the heads use a geometric ladder; the other half use common neutral-loss masses, each at
# its own period and at a ~0.25 m/z harmonic, so "these peaks differ by n waters" is one phase.
GEOMETRIC_ROTARY = tuple(2.0 ** k for k in range(-4, 12))
LOSS_MASSES = (2.01565006, 14.01565006, 15.99491462, 17.02654910, 18.01056468, 27.99491462, 43.98982924, 162.05282342)
CHEMICAL_ROTARY = tuple(LOSS_MASSES) + tuple(m / round(m / 0.25) for m in LOSS_MASSES)


def rotary_angles(mz, heads):
    """cos/sin [..., heads, 16] of each peak's m/z; the fractional turn is taken in float64."""
    ladders = [GEOMETRIC_ROTARY if h < heads // 2 else CHEMICAL_ROTARY for h in range(heads)]
    periods = torch.tensor(ladders, dtype=torch.float64, device=mz.device)
    turn = torch.remainder(mz[..., None, None] / periods, 1.0).float() * (2 * math.pi)
    return turn.cos(), turn.sin()


def rotate(x, cos, sin):
    """Rotate the first 2R dimensions of each head by the token's mass angles; the rest stay content-only."""
    pairs = cos.shape[-1]
    a, b, rest = x[..., :pairs], x[..., pairs:2 * pairs], x[..., 2 * pairs:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, rest], -1)


class MassRotaryBlock(nn.Module):
    """Self-attention among the peaks of one acquisition with mass-difference-aware scores."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, cos, sin, mask):
        size, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(size, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        pairs = min(cos.shape[-1], q.shape[-1] // 2)  # at most half-and-half; narrow test models rotate fewer pairs
        cos, sin = cos[..., :pairs].transpose(1, 2).to(q.dtype), sin[..., :pairs].transpose(1, 2).to(q.dtype)
        attended = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=mask[:, None, None, :])
        x = x + self.out(attended.transpose(1, 2).reshape(size, length, width))
        return x + self.mlp(self.norm2(x))


class LatentBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm_q, self.norm_s, self.norm_m = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.kv, self.cross_out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)
        self.qkv, self.self_out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def _split(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    def forward(self, latents, tokens, mask):
        k, v = self.kv(tokens).chunk(2, -1)
        attended = F.scaled_dot_product_attention(self._split(self.q(self.norm_q(latents))), self._split(k), self._split(v),
                                                  attn_mask=mask[:, None, None, :])
        latents = latents + self.cross_out(attended.transpose(1, 2).flatten(2))
        q, k, v = self.qkv(self.norm_s(latents)).chunk(3, -1)
        attended = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v))
        latents = latents + self.self_out(attended.transpose(1, 2).flatten(2))
        return latents + self.mlp(self.norm_m(latents))


class SpectrumEncoder(nn.Module):
    """All peaks of all chosen acquisitions of one molecule -> `slots` latent vectors."""
    def __init__(self, *, width=512, layers=6, heads=8, slots=32, adducts=64, instruments=8, modes=3,
                 mixer_layers=0, mixer_limit=1024, spectrum_values=False, peak_formulas=False, peak_context=False):
        super().__init__()
        self.width, self.slots, self.heads, self.mixer_limit = width, slots, heads, mixer_limit
        self.values = self.formula_peak = self.context = None
        self.context_slopes = peak_context != 'plain'
        if peak_context:   # what surrounds each point (point_context); starts silent, so an older checkpoint can take it on
            self.context = nn.Sequential(nn.Linear(CONTEXT_FEATURES, width), nn.GELU(), nn.Linear(width, width))
            nn.init.zeros_(self.context[-1].weight); nn.init.zeros_(self.context[-1].bias)
        self.sigma = None   # mass-error table (mass_error); set by the constructor that owns this encoder
        if peak_formulas:  # each peak's fragment and lost-piece formula under the formula in force (casmi.loss_formulas)
            self.formula_peak = nn.Sequential(nn.Linear(FORMULA_PEAK_FEATURES, width), nn.GELU(), nn.Linear(width, width))
            self.formula_state = nn.Embedding(5, width)
            for weight in (self.formula_peak[-1].weight, self.formula_peak[-1].bias, self.formula_state.weight):
                nn.init.zeros_(weight)
        if spectrum_values:  # label-free loss/ion/summary values of each acquisition (casmi.spectrum_bank), added to its token
            from .spectrum_bank import NAMES
            self.values = nn.Sequential(nn.Linear(len(NAMES), width), nn.GELU(), nn.Linear(width, width))
            nn.init.zeros_(self.values[-1].weight); nn.init.zeros_(self.values[-1].bias)
        self.mixer = nn.ModuleList([MassRotaryBlock(width, heads) for _ in range(mixer_layers)])
        self.peak = nn.Sequential(nn.Linear(PEAK_FEATURES, width), nn.GELU(), nn.Linear(width, width))
        self.spectrum = nn.Sequential(nn.Linear(SPECTRUM_FEATURES, width), nn.GELU(), nn.Linear(width, width))
        self.adduct, self.instrument, self.mode = nn.Embedding(adducts, width), nn.Embedding(instruments, width), nn.Embedding(modes, width)
        self.kind = nn.Embedding(2, width)  # 0 peak token, 1 acquisition token
        self.token_norm = nn.LayerNorm(width)
        self.latents = nn.Parameter(torch.randn(slots, width) * .02)
        self.blocks = nn.ModuleList([LatentBlock(width, heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)

    def forward(self, batch):
        return self.encode(batch)[0]

    def encode(self, batch):
        """batch holds flat per-peak and per-acquisition tensors plus their padded positions.
        Returns the latents and the token-level memory (every peak and acquisition token) with its mask."""
        owner = batch['peak_spec']
        spec_sigma = peak_sigma = None
        if self.sigma is not None:   # the error follows the instrument that measured the spectrum, not a declared one
            measured = batch.get('spec_instrument_measured', batch['spec_instrument'])
            spec_sigma = mass_error(self.sigma, measured, batch['spec_precursor'])
            top = torch.zeros(len(measured), dtype=batch['peak_intensity'].dtype, device=owner.device).scatter_reduce(0, owner, batch['peak_intensity'], 'amax', include_self=False)
            relative = batch['peak_intensity'] / top[owner].clamp_min(1e-12)
            peak_sigma = (mass_error(self.sigma, measured[owner], batch['peak_mz'], relative), spec_sigma[owner])
        spectrum = (self.spectrum(spectrum_features(batch['spec_precursor'], batch['spec_neutral'], batch['spec_ce'], spec_sigma))
                    + self.adduct(batch['spec_adduct']) + self.instrument(batch['spec_instrument']) + self.mode(batch['spec_mode']))
        if self.values is not None:
            from .spectrum_bank import acquisition_features_torch
            computed = acquisition_features_torch(batch['peak_mz'], batch['peak_intensity'], owner, batch['spec_precursor'])
            spectrum = spectrum + self.values(torch.log1p(computed.clamp_min(0))).to(spectrum.dtype)
        peaks = self.peak(peak_features(batch['peak_mz'], batch['spec_precursor'][owner], batch['peak_intensity'], peak_sigma)) + spectrum[owner]
        if self.context is not None:
            peaks = peaks + self.context(point_context(batch['peak_mz'], batch['peak_intensity'], owner, self.context_slopes)).to(peaks.dtype)
        if self.formula_peak is not None and 'peak_state' in batch:
            annotated = (batch['peak_state'] >= 3)[:, None]
            peaks = peaks + (self.formula_state(batch['peak_state'])
                             + self.formula_peak(formula_peak_features(batch['peak_frag'], batch['peak_loss'])) * annotated).to(peaks.dtype)
        if len(self.mixer):
            peaks = self.mix(peaks, owner, batch['peak_mz'], batch['peak_intensity'], len(spectrum))
        size, length = batch['molecules'], batch['padded_length']
        tokens = spectrum.new_zeros((size, length, self.width))
        mask = torch.zeros((size, length), dtype=torch.bool, device=spectrum.device)
        tokens[batch['peak_row'], batch['peak_column']] = (peaks + self.kind.weight[0]).to(tokens.dtype)
        tokens[batch['spec_row'], batch['spec_column']] = (spectrum + self.kind.weight[1]).to(tokens.dtype)
        mask[batch['peak_row'], batch['peak_column']] = True
        mask[batch['spec_row'], batch['spec_column']] = True
        tokens = self.token_norm(tokens)
        latents = self.latents[None].expand(size, -1, -1)
        for block in self.blocks:
            latents = block(latents, tokens, mask)
        return self.final_norm(latents), tokens, mask


    def mix(self, peaks, owner, mz, intensity, spectra):
        """Peak-peak attention inside each acquisition. Every peak still reaches the latents;
        in an acquisition with more than `mixer_limit` peaks only the most intense ones exchange
        information here and the others pass through unchanged."""
        sizes = torch.bincount(owner, minlength=spectra)
        starts = torch.cumsum(sizes, 0) - sizes
        order = torch.argsort(owner.double() * 4 - intensity.double(), stable=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=order.device)
        rank = rank - starts[owner]
        mixed = peaks
        for low, high in [(0, 64), (64, 128), (128, 256), (256, 512), (512, 1 << 62)]:
            chosen = (sizes[owner] > low) & (sizes[owner] <= high) & (rank < self.mixer_limit)
            if not chosen.any():
                continue
            rows = torch.unique(owner[chosen], return_inverse=True)[1]
            columns = rank[chosen]
            length = int(columns.max()) + 1
            grid = peaks.new_zeros((int(rows.max()) + 1, length, self.width))
            mask = torch.zeros(grid.shape[:2], dtype=torch.bool, device=peaks.device)
            grid[rows, columns] = peaks[chosen]
            mask[rows, columns] = True
            cos, sin = rotary_angles(mz[chosen], self.heads)
            grid_cos = cos.new_ones((grid.shape[0], length, *cos.shape[1:]))
            grid_sin = sin.new_zeros((grid.shape[0], length, *sin.shape[1:]))
            grid_cos[rows, columns], grid_sin[rows, columns] = cos, sin
            for block in self.mixer:
                grid = block(grid, grid_cos, grid_sin, mask)
            mixed = mixed.to(grid.dtype).index_put((chosen.nonzero()[:, 0],), grid[rows, columns])
        return mixed


class CrossBlock(nn.Module):
    """Writer positions read every peak token directly; zero-initialised so it starts as a no-op."""
    def __init__(self, width, memory_width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.q, self.kv, self.out = nn.Linear(width, width), nn.Linear(memory_width, 2 * width), nn.Linear(width, width)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def _split(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    def project(self, memory):
        k, v = self.kv(memory).chunk(2, -1)
        return self._split(k), self._split(v)

    def attend(self, x, k, v, mask, active):
        """`mask` is boolean (True = readable) or additive (0 = fully readable, -inf = hidden, log-weights in between)."""
        q = self._split(self.q(self.norm(x)))
        bias = mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype) if bias.is_floating_point() else bias)
        return x + self.out(attended.transpose(1, 2).flatten(2)) * active[:, None, None].to(x.dtype)

    def forward(self, x, memory, mask, active):
        return self.attend(x, *self.project(memory), mask, active)


class SpectrumConstructor(nn.Module):
    """Spectrum encoder + pretrained causal writer; starts exactly at the formula-only writer."""
    def __init__(self, decoder, *, encoder_width=512, encoder_layers=6, adducts=64, mixer_layers=0, mixer_limit=1024,
                 contrastive=False, formula_head=False, cross_layers=0, feature_bins=None, feature_cross_layers=0, feature_order=0.,
                 feature_queries=False, spectrum_values=False, feature_trust=False, draft_cross_layers=0, peak_formulas=None, analogs=0,
                 analog_reader='text', graph_layers=4, graph_width=256, graph_order=True, graph_blind=False, budget_input=False,
                 next_latent=0, bond_facts=False, mass_sigma=None, peak_context=False, point_kinds=False):
        super().__init__()
        self.decoder = decoder
        self.options = dict(encoder_width=encoder_width, encoder_layers=encoder_layers, adducts=adducts, mixer_layers=mixer_layers,
                            mixer_limit=mixer_limit, contrastive=contrastive, formula_head=formula_head, cross_layers=cross_layers,
                            feature_bins=list(feature_bins) if feature_bins else None, feature_cross_layers=feature_cross_layers,
                            feature_order=feature_order, feature_queries=feature_queries, spectrum_values=spectrum_values,
                            feature_trust=feature_trust, draft_cross_layers=draft_cross_layers,
                            peak_formulas=list(peak_formulas) if peak_formulas else None,   # adduct ids whose peaks are annotated
                            analogs=analogs,   # how many spectral neighbours' structures the draft blocks read
                            analog_reader=analog_reader,   # 'text': their label characters; 'graph': their atoms from a graph network;
                            # 'both': the characters, each atom's character also carrying that atom's graph state
                            graph_layers=graph_layers, graph_width=graph_width, graph_order=graph_order,
                            graph_blind=graph_blind,   # control: the same layers with bonds and paths withheld
                            budget_input=budget_input,   # the writer reads, at every step, what is left of the shown formula
                            next_latent=next_latent,   # fitting only: steps ahead over which the writer's own next state is predicted
                            bond_facts=bond_facts,   # fitting only: at each character that writes a bond, the writer says what bond it made
                            mass_sigma=mass_sigma,   # dict(ppm, da) per instrument class: mass phases are scaled by how well the mass is known (S207)
                            peak_context=peak_context,   # True, or 'plain' without the slopes: each point also shows what surrounds it (S208)
                            point_kinds=point_kinds)   # fitting only: every point's token, after a look at the latents, says what kind of point it is (S209)
        depth = len(decoder.blocks)
        spread = lambda count: sorted({round((i + 1) * depth / count) - 1 for i in range(count)}) if count else []
        self.cross = nn.ModuleDict({str(i): CrossBlock(decoder.width, encoder_width, decoder.heads) for i in spread(cross_layers)})
        if next_latent:  # NextLat (arXiv 2511.05963): a small model predicts the writer's next pre-output state from the current one and
            # the next character, so that state has to summarise everything written so far. Used in fitting only.
            width = decoder.width
            self.latent_norm = nn.LayerNorm(2 * width)
            self.latent_step = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            nn.init.zeros_(self.latent_step[-1].weight)
            nn.init.zeros_(self.latent_step[-1].bias)             # starts by predicting no change
        if bond_facts:  # casmi.bond_facts (S204): order, ring, role, strength, what hangs off the bond, whether the spectrum shows it break
            from .bond_facts import TARGET_SIZES
            self.bond_head = nn.Sequential(nn.Linear(decoder.width, decoder.width), nn.GELU(), nn.Linear(decoder.width, sum(TARGET_SIZES)))
        if budget_input:  # casmi.smiles_feasibility features of the prefix written so far, added to each written character
            from .smiles_feasibility import BUDGET_FEATURES
            self.budget_in = nn.Linear(BUDGET_FEATURES, decoder.width)
            nn.init.zeros_(self.budget_in.weight)
            nn.init.zeros_(self.budget_in.bias)                   # so a fit resumed from a model without it starts unchanged
        # Structure features (casmi.feature_bank): predicted from the latents, and optionally shown to the writer.
        self.feature_policy = dict(p_none=.3, p_self=.3, noise=.05)
        self.prototype = None   # fitting only: dict(rows, mass, counted, share, ppm[, smiles]) of bank rows shown instead of the label's row
        self.feature_cross = nn.ModuleDict()
        # Draft structure: the label of a similar molecule, read through the writer's own token embeddings so it can be copied and edited.
        self.draft_cross = nn.ModuleDict({str(i): CrossBlock(decoder.width, decoder.width, decoder.heads) for i in spread(draft_cross_layers)})
        if draft_cross_layers:
            self.draft_position = nn.Embedding(decoder.max_actions + 2, decoder.width)
            nn.init.normal_(self.draft_position.weight, std=.02)
        if analogs:  # spectral neighbours (casmi.spectral_analogs) take the draft's place: several structures, each with its relation to the query
            if not draft_cross_layers:
                raise ValueError('Analog structures are read by the draft blocks: set draft_cross_layers')
            self.analog_slot = nn.Embedding(ANALOG_RANKS, decoder.width)   # by place in the neighbour table, not in the shown list
            nn.init.normal_(self.analog_slot.weight, std=.02)
            self.analog_relation = nn.Sequential(nn.Linear(2 * len(PERIODS) + 2, decoder.width), nn.GELU(), nn.Linear(decoder.width, decoder.width))
            if analog_reader not in ('text', 'graph', 'both'):
                raise ValueError('analog_reader is text, graph or both')
            if analog_reader != 'text':  # neighbours as molecular graphs: atoms exchange information along bonds and paths, then are read
                from .graph_ranker import RELATIONS, GraphLayer
                self.graph_fields = nn.ModuleList([nn.Embedding(n, graph_width) for n in (119, 8, 9, 8, 2, 2)])
                self.graph_relation = nn.Embedding(RELATIONS, 8)
                self.graph_blocks = nn.ModuleList([GraphLayer(graph_width, 8) for _ in range(graph_layers)])
                self.graph_norm = nn.LayerNorm(graph_width)
                self.graph_out = nn.Linear(graph_width, decoder.width)
                if graph_order and analog_reader == 'graph':  # each atom's place in the neighbour's label, so a run of it can be followed
                    self.graph_place = nn.Embedding(GRAPH_ATOMS + 1, graph_width)
                    nn.init.normal_(self.graph_place.weight, std=.02)
                if analog_reader == 'both':  # the atom states are added to the characters: nothing changes until this projection moves
                    nn.init.zeros_(self.graph_out.weight)
                    nn.init.zeros_(self.graph_out.bias)
        if feature_bins:
            bins = torch.as_tensor(list(feature_bins))
            total, offsets = int(bins.sum()), torch.cumsum(bins, 0) - bins
            index = offsets[:, None] + torch.arange(int(bins.max()))[None]
            self.register_buffer('feature_index', torch.where(torch.arange(int(bins.max()))[None] < bins[:, None], index, total), persistent=False)
            self.register_buffer('feature_offsets', offsets, persistent=False)
            self.register_buffer('feature_sizes', bins, persistent=False)
            # Spread of each feature's class index on the fitting split; the trainer fills it from the bank specification.
            self.register_buffer('feature_spread', torch.ones(len(bins)))
            if feature_queries:  # one learned query per feature reads the latents, instead of one pooled vector for all features
                self.feature_query = nn.Parameter(torch.randn(len(bins), encoder_width) * .02)
                self.feature_read = nn.MultiheadAttention(encoder_width, 8, batch_first=True)
                self.feature_mix = nn.Sequential(nn.LayerNorm(encoder_width), nn.Linear(encoder_width, 2 * encoder_width), nn.GELU(),
                                                 nn.Linear(2 * encoder_width, encoder_width), nn.LayerNorm(encoder_width))
                self.feature_class = nn.Embedding(total + 1, encoder_width, padding_idx=total)
                self.feature_bias = nn.Parameter(torch.zeros(total + 1))
            else:
                self.feature_head = nn.Sequential(nn.Linear(encoder_width, 2 * encoder_width), nn.GELU(), nn.Linear(2 * encoder_width, total))
            if feature_cross_layers:
                self.feature_value = nn.Embedding(total, encoder_width)
                if feature_trust:  # how far the writer may read a shown value: per-feature usefulness and agreement with the head
                    self.feature_trust_bias = nn.Parameter(torch.full((len(bins),), 3.))
                    self.feature_trust_scale = nn.Parameter(torch.ones(()))
                if feature_order:  # classes are ordered values: neighbouring values share a numeric encoding
                    self.feature_number = nn.Sequential(nn.Linear(2 * len(ORDER_PERIODS) + 1, encoder_width), nn.GELU(),
                                                        nn.Linear(encoder_width, encoder_width))
                self.feature_cross = nn.ModuleDict({str(i): CrossBlock(decoder.width, encoder_width, decoder.heads)
                                                    for i in spread(feature_cross_layers)})
        self.encoder = SpectrumEncoder(width=encoder_width, layers=encoder_layers, slots=decoder.score_tokens, adducts=adducts,
                                       mixer_layers=mixer_layers, mixer_limit=mixer_limit, spectrum_values=spectrum_values,
                                       peak_formulas=bool(peak_formulas), peak_context=peak_context)
        self.encoder.sigma = mass_sigma
        if point_kinds:
            from .point_kinds import KINDS
            self.kind_reader = nn.MultiheadAttention(encoder_width, 4, batch_first=True)
            self.kind_head = nn.Sequential(nn.Linear(encoder_width, encoder_width), nn.GELU(), nn.Linear(encoder_width, len(KINDS)))
        if contrastive:
            self.contrast_spectrum = nn.Linear(encoder_width, 256)
            self.contrast_molecule = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 256))
            self.contrast_scale = nn.Parameter(torch.tensor(math.log(20.)))
        if formula_head:
            self.formula = nn.Linear(encoder_width, 119)
        self.to_slots = nn.Linear(encoder_width, decoder.width)
        self.mass = nn.Sequential(nn.Linear(2 * len(PERIODS) + 1, decoder.width), nn.GELU(), nn.Linear(decoder.width, decoder.width))
        self.unknown_counts = nn.Parameter(torch.randn(decoder.count_tokens, decoder.width) * .02)
        self.fingerprint = nn.Linear(encoder_width, 1024)
        for layer in (self.to_slots, self.mass[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # A formula-only writer only ever trained its "no spectrum" mode vector; reuse it for
        # the spectrum mode so the first update starts from the pretrained function.
        with torch.no_grad():
            decoder.condition_mode.weight[0] = decoder.condition_mode.weight[1]

    def prefix(self, batch, *, counts_known, spectrum_known):
        condition = self.condition(batch, counts_known=counts_known, spectrum_known=spectrum_known)
        return condition['prefix'], condition['latents']

    def condition(self, batch, *, counts_known, spectrum_known):
        """Everything the writer is given for these molecules: prefix, latents and peak-token memory."""
        d = self.decoder
        size = batch['molecules']
        if self.options['peak_formulas']:
            batch = self.with_peak_formulas(batch, counts_known)
        latents, tokens, mask = self.encoder.encode(batch)
        slots = d.missing_scores[None] + self.to_slots(latents) * spectrum_known[:, None, None].to(latents.dtype)
        mass = batch['neutral_mass']
        has_mass = torch.isfinite(mass)
        mass = torch.where(has_mass, mass, torch.zeros_like(mass))
        mass_sigma = None
        if self.options['mass_sigma'] is not None and len(batch['spec_row']):   # a row's mass is known as well as its acquisitions measure it
            measured = batch.get('spec_instrument_measured', batch['spec_instrument'])
            each = mass_error(self.options['mass_sigma'], measured, mass[batch['spec_row']])
            mass_sigma = torch.zeros(size, dtype=torch.float64, device=mass.device).scatter_reduce(0, batch['spec_row'], each, 'mean', include_self=False)
        mass_vector = self.mass(torch.cat([phases(mass, mass_sigma), (mass / 1000).float()[:, None]], -1)) * has_mass[:, None]
        mode = d.condition_mode((~spectrum_known).long()) + mass_vector
        counts = d.count_projection(d.count_features(batch['counts'])).reshape(size, d.count_tokens, d.width)
        counts = torch.where(counts_known[:, None, None], counts, self.unknown_counts[None].to(counts.dtype))
        memory = (tokens, mask, spectrum_known) if len(self.cross) else None
        condition = dict(prefix=torch.cat([mode[:, None], slots, counts], 1), latents=latents, memory=memory, features=None)
        if self.options['point_kinds'] and self.training:
            condition['points'] = (tokens, mask)
        if self.options['analogs'] and 'analog_tokens' in batch:  # neighbours come from the spectrum: a row without one reads none
            reader = self.options.get('analog_reader', 'text')
            if reader != 'text':
                graphs = batch if 'analog_atoms' in batch else to_device(analog_graph_arrays(batch['analog_tokens'].cpu().numpy()), batch['analog_tokens'].device)
                atoms_shown = graphs['analog_atom_mask'].bool() & spectrum_known[:, None, None]
            if reader == 'graph':
                condition['draft'] = self.analog_graph_memory(graphs['analog_atoms'], graphs['analog_relation'], atoms_shown, (batch['analog_delta'], mass_sigma),
                                                              batch['analog_similarity'], batch['analog_rank'])
            else:
                shown = batch['analog_tokens'] * spectrum_known[:, None, None]
                condition['draft'] = self.analog_memory(shown, (batch['analog_delta'], mass_sigma), batch['analog_similarity'], batch['analog_rank'],
                                                        graphs=(graphs['analog_atoms'], graphs['analog_relation'], atoms_shown, graphs['analog_atom_place'])
                                                        if reader == 'both' else None)
        return condition

    def with_peak_formulas(self, batch, counts_known):
        """The batch with every peak's fragment and lost-piece formula under the formula shown to the writer.

        Rows whose formula is hidden get none. Fitting takes the annotation the data workers computed from the label formula;
        anywhere else it is recomputed here from batch['counts'], so a formula hypothesis is annotated as that hypothesis.
        """
        if not (self.training and 'peak_state' in batch):
            if counts_known.any():
                from .loss_formulas import peak_formula_arrays
                host = lambda name: batch[name].detach().cpu().numpy()
                arrays = peak_formula_arrays(*(host(name) for name in ['counts', 'peak_mz', 'peak_row', 'peak_spec', 'spec_mode', 'spec_adduct']),
                                             self.options['peak_formulas'])
                batch = dict(batch, **{name: torch.as_tensor(value, device=counts_known.device) for name, value in arrays.items()})
            else:
                zeros = torch.zeros((len(batch['peak_mz']), 10), dtype=torch.int16, device=counts_known.device)
                batch = dict(batch, peak_frag=zeros, peak_loss=zeros, peak_state=torch.zeros(len(zeros), dtype=torch.long, device=zeros.device))
        hidden = ~counts_known[batch['peak_row']]
        return dict(batch, peak_state=batch['peak_state'].masked_fill(hidden, 0))

    def structure_condition(self, counts, mass, *, counts_known):
        """What `condition` gives a row declared without a spectrum, built from a structure alone:
        the no-spectrum mode, the neutral mass, and the formula counts or their unknown marker."""
        d = self.decoder
        size = len(counts)
        mode = d.condition_mode(torch.ones(size, dtype=torch.long, device=counts.device)) \
            + self.mass(torch.cat([phases(mass), (mass / 1000).float()[:, None]], -1))
        shown = d.count_projection(d.count_features(counts)).reshape(size, d.count_tokens, d.width)
        shown = torch.where(counts_known[:, None, None], shown, self.unknown_counts[None].to(shown.dtype))
        slots = d.missing_scores[None].expand(size, -1, -1).to(shown.dtype)
        return dict(prefix=torch.cat([mode[:, None].to(shown.dtype), slots, shown], 1), latents=None, memory=None, features=None)

    def feature_logits(self, latents):
        """[molecules, features, widest] log-odds over each feature's bins; bins a feature lacks are -inf."""
        if self.options['feature_queries']:
            query = self.feature_query[None].expand(len(latents), -1, -1).to(latents.dtype)
            read = self.feature_mix(query + self.feature_read(query, latents, latents, need_weights=False)[0])
            scores = torch.einsum('bfw,fkw->bfk', read.float(), self.feature_class(self.feature_index).float()) + self.feature_bias[self.feature_index]
            return scores.masked_fill(self.feature_index[None] == self.feature_class.padding_idx, -torch.inf)
        flat = self.feature_head(latents.mean(1)).float()
        return torch.cat([flat, flat.new_full((len(flat), 1), -torch.inf)], 1)[:, self.feature_index]

    def feature_memory(self, values, known, weight=None):
        """Feature values the writer may read. Rows with nothing known contribute exactly nothing.

        `weight` in (0, 1] per shown value turns the readable/hidden switch into a degree: its logarithm
        is added to the writer's attention score for that value, so weight 1 is a plain shown value
        and a weight near 0 hides it.
        """
        values = torch.where(known, values, torch.zeros_like(values)).clamp(max=self.feature_sizes[None] - 1)
        active = known.any(1)
        tokens = self.feature_value(self.feature_offsets[None] + values)
        if self.options['feature_order']:
            tokens = tokens + self.feature_number(ordered_value(values))
        if weight is None:
            return tokens, known | ~active[:, None], active
        mask = torch.where(known, weight.float().clamp_min(1e-4).log(), torch.full_like(weight.float(), -torch.inf))
        return tokens, torch.where(active[:, None], mask, torch.zeros_like(mask)), active

    def draft_memory(self, tokens):
        """A similar molecule's label tokens [molecules, length] (BOS ... EOS, zero-padded) as memory the writer may read.

        A row of zeros means no draft and contributes exactly nothing. The draft is a hint to be corrected
        from the spectrum, never the answer: fitting never shows a molecule its own label here.
        """
        present = tokens != 0
        active = present.any(1)
        memory = self.decoder.embedding(tokens) + self.draft_position(torch.arange(tokens.shape[1], device=tokens.device))[None]
        return memory, present | ~active[:, None], active

    def analog_memory(self, tokens, delta, similarity, rank, graphs=None):
        """Label tokens of spectral neighbours [molecules, analogs, length] (BOS ... EOS, zero-padded) as one memory.

        Every token of a neighbour also carries its place in the neighbour table (`rank`, 0 = most similar spectrum, kept
        when fitting shows a subset), the query's measured neutral mass minus the neighbour's own mass (`delta`, the size
        of the edit) and its spectral similarity. A neighbour is a hint with an unknown relation to the answer; fitting
        never lists a molecule as its own neighbour. All-zero rows add nothing.
        """
        rows, count, length = tokens.shape
        present = (tokens != 0).flatten(1)
        active = present.any(1)
        delta, sigma = delta if isinstance(delta, tuple) else (delta, None)   # the query mass's error is the difference's error
        delta = torch.nan_to_num(delta.double())
        sigma = None if sigma is None else sigma[:, None].expand_as(delta)
        relation = self.analog_relation(torch.cat([phases(delta, sigma), (delta / 1000).float()[..., None], similarity.float()[..., None]], -1))
        memory = (self.decoder.embedding(tokens) + self.draft_position(torch.arange(length, device=tokens.device))[None, None]
                  + (self.analog_slot(rank.clamp(0, ANALOG_RANKS - 1)) + relation)[:, :, None])
        if graphs is not None:  # each atom's graph state joins the character that writes that atom (first character of its symbol)
            atoms, bonds, mask, place = graphs
            states = self.graph_states(atoms, bonds, mask).reshape(rows, count, atoms.shape[2], -1).float()
            aligned = mask & (place >= 0) & (place < length)
            index = place.clamp(0, length - 1).long()[..., None].expand(-1, -1, -1, states.shape[-1])
            memory = memory.float().scatter_add(2, index, states * aligned[..., None])
        return pack_memory(memory.flatten(1, 2), present, active)

    def analog_graph_memory(self, atoms, relation, mask, delta, similarity, rank):
        """Spectral neighbours as molecular graphs: one memory token per atom, [molecules, analogs x atoms, width].

        atoms [molecules, analogs, A, 6] and relation [molecules, analogs, A, A] are casmi.graph_ranker.featurize arrays, mask
        [molecules, analogs, A] marks real atoms. Atoms first exchange information within their own molecule (attention biased by
        bond order and path length), then every atom carries its neighbour's rank, mass difference and similarity like the text
        memory does. The graph holds no spelling: two SMILES of one structure give the same atoms (in another order when
        `graph_order` adds each atom's place in the label). Isotopes and stereo are not represented.
        """
        rows, count, size, _ = atoms.shape
        x = self.graph_states(atoms, relation, mask)
        delta, sigma = delta if isinstance(delta, tuple) else (delta, None)
        delta = torch.nan_to_num(delta.double())
        sigma = None if sigma is None else sigma[:, None].expand_as(delta)
        about = self.analog_relation(torch.cat([phases(delta, sigma), (delta / 1000).float()[..., None], similarity.float()[..., None]], -1))
        memory = x.reshape(rows, count, size, -1) + (self.analog_slot(rank.clamp(0, ANALOG_RANKS - 1)) + about)[:, :, None].to(x.dtype)
        present = mask.flatten(1)
        active = present.any(1)
        return pack_memory(memory.flatten(1, 2).float(), present, active)   # float32 like the text memory, whatever autocast did above

    def graph_states(self, atoms, relation, mask):
        """Atom states [molecules x analogs, A, writer width] after the graph layers (see analog_graph_memory)."""
        size = atoms.shape[2]
        a, r, m = atoms.flatten(0, 1).long(), relation.flatten(0, 1).long(), mask.flatten(0, 1)
        x = sum(field(a[..., i]) for i, field in enumerate(self.graph_fields))
        if hasattr(self, 'graph_place'):
            x = x + self.graph_place(torch.arange(size, device=x.device).clamp_max(GRAPH_ATOMS))[None]
        bias = self.graph_relation(r).permute(0, 3, 1, 2).float()
        if self.options.get('graph_blind'):
            bias = torch.zeros_like(bias)                          # control: atoms see each other with no bond or path information
        bias = bias.masked_fill(~m[:, None, None, :], -1e4)
        for block in self.graph_blocks:
            x = block(x, bias)
        return self.graph_out(self.graph_norm(x))

    def trust_weights(self, log_probability, values):
        """Weight in (0, 1) for showing `values` [.., features]: a learned per-feature usefulness, lowered where the
        feature head gives the shown value less probability than its own best class (log_probability [.., features, classes])."""
        picked = log_probability.float().gather(-1, values.clamp(max=log_probability.shape[-1] - 1)[..., None])[..., 0]
        behind = torch.nan_to_num(picked - log_probability.float().max(-1).values, neginf=-30.)
        return torch.sigmoid(self.feature_trust_bias + self.feature_trust_scale * behind)

    def pick_prototype(self, log_probability, mass, own, *, position=False):
        """A bank row of the measured mass that agrees with the predicted features, never the molecule's own row; None if none.

        Fitting-time counterpart of the joint hypotheses used at inference: the writer must treat such a
        row as a noisy hint. One of the best four rows is drawn at random. With `position` the row's index
        in the bank is returned too (for its label).
        """
        from .staged_sampling import feature_prototypes
        bank = self.prototype
        if not torch.isfinite(mass):
            return None
        edge = torch.stack([mass * (1 - bank['ppm'] * 1e-6), mass * (1 + bank['ppm'] * 1e-6)])
        low, high = torch.searchsorted(bank['mass'], edge).tolist()
        if high <= low:
            return None
        window = bank['rows'][low:high]
        other = (window.long() != own[None]).any(1)
        window, index = window[other], torch.arange(low, high, device=window.device)[other]
        best = feature_prototypes(log_probability, window, bank['counted'], count=4) if len(window) else []
        if not best:
            return None
        chosen = best[int(torch.randint(len(best), ()))]
        return (window[chosen].long(), int(index[chosen])) if position else window[chosen].long()

    def show_features(self, condition, batch, *, source, threshold=.5):
        """Attach feature inputs to a `condition` result: 'oracle' (the label's values, an upper bound)
        or 'predicted' (this model's own most probable bins where their probability reaches `threshold`)."""
        weight = None
        if source == 'oracle':
            values, known = batch['feat'], batch['feat'] != FEATURE_MISSING
        elif source == 'predicted':
            scores = self.feature_logits(condition['latents']).log_softmax(-1)
            confidence, values = scores.exp().max(-1)
            known = confidence >= threshold
            if self.options['feature_trust']:
                weight = self.trust_weights(scores, values)
        else:
            raise ValueError('Feature source is oracle or predicted')
        return dict(condition, features=self.feature_memory(values, known, weight))

    def logits(self, prefix, tokens, memory=None, features=None, draft=None, budget=None):
        """`budget` [rows, length, BUDGET_FEATURES]: what is left of the shown formula after each input token (zeros = not shown)."""
        return F.linear(self.states(prefix, tokens, memory, features, draft, budget), self.decoder.embedding.weight[:259])

    def states(self, prefix, tokens, memory=None, features=None, draft=None, budget=None):
        """The writer's state at every input token, after the final normalisation: what the output layer reads."""
        d = self.decoder
        written = d.embedding(tokens)
        if budget is not None and self.options.get('budget_input'):
            written = written + self.budget_in(budget.to(written.dtype))
        x = torch.cat([prefix, written], 1)
        x = F.dropout(x + d.position(torch.arange(x.shape[1], device=x.device))[None], p=d.dropout, training=self.training)
        for index, block in enumerate(d.blocks):
            x = block(x)
            if memory is not None and str(index) in self.cross:
                x = self.cross[str(index)](x, *memory)
            if features is not None and str(index) in self.feature_cross:
                x = self.feature_cross[str(index)](x, *features)
            if draft is not None and str(index) in self.draft_cross:
                x = self.draft_cross[str(index)](x, *draft)
        return d.final_norm(x[:, d.prefix_length:])

    def next_latent_losses(self, states, tokens):
        """NextLat's two terms for states [rows, length, width] at input tokens [rows, length] (BOS first, zero padding).

        From each state the step model rolls forward `next_latent` characters, reading the characters actually written; every
        predicted state is pulled towards the writer's own later state (smooth L1, the target held fixed) and towards giving
        the same next-character distribution (KL, the output layer held fixed). The gradient reaches the writer through the
        state the roll-out starts from.
        """
        head = self.decoder.embedding.weight[:259].detach()
        written = self.decoder.embedding(tokens)
        real = tokens != 0
        predicted, distance, divergence, steps = states, 0., 0., self.options['next_latent']
        for ahead in range(1, steps + 1):
            if states.shape[1] <= ahead:
                steps = ahead - 1
                break
            start = predicted[:, :-1]
            predicted = start + self.latent_step(self.latent_norm(torch.cat([start, written[:, ahead:]], -1)))
            target, valid = states[:, ahead:].detach(), real[:, ahead:]
            count = valid.sum().clamp_min(1)
            distance = distance + (F.smooth_l1_loss(predicted.float(), target.float(), reduction='none').mean(-1) * valid).sum() / count
            fixed = F.linear(target.float(), head.float()).log_softmax(-1)
            rolled = F.linear(predicted.float(), head.float()).log_softmax(-1)
            divergence = divergence + ((fixed.exp() * (fixed - rolled)).sum(-1) * valid).sum() / count
        return distance / max(steps, 1), divergence / max(steps, 1)

    def bond_fact_loss(self, states, targets, spectrum_known):
        """Mean over fact fields of the cross-entropy at the tokens that write a bond (casmi.bond_facts.bond_targets).

        states [rows, length, width] are read after the bond's token; targets [rows, length, fields] hold -100 where nothing is
        asked. The last field, whether the shown spectra have the bond's fragment, is asked only of rows shown a spectrum.
        """
        targets = targets.long().clone()
        targets[..., -1] = targets[..., -1].masked_fill(~spectrum_known[:, None], -100)
        return bond_fact_loss(self.bond_head, states, targets)

    def writer(self, condition, row=0):
        """Cached sampler for one conditioned molecule (row of a `condition` result)."""
        one = lambda memory: None if memory is None else tuple(part[row:row + 1] for part in memory)
        return PrefixWriter(self.decoder, condition['prefix'][row:row + 1].float(), cross=self.cross, memory=one(condition['memory']),
                            extra=[(self.feature_cross, one(condition.get('features'))), (self.draft_cross, one(condition.get('draft')))],
                            budget_in=self.budget_in if self.options.get('budget_input') else None)

    def loss(self, batch, *, counts_known, spectrum_known):
        condition = self.condition(batch, counts_known=counts_known, spectrum_known=spectrum_known)
        prefix, latents = condition['prefix'], condition['latents']
        target = batch['tokens']
        feature_loss = None
        if self.options['feature_bins'] and 'feat' in batch:
            feature_scores = self.feature_logits(latents)
            defined = batch['feat'] != FEATURE_MISSING
            error = F.cross_entropy(feature_scores.transpose(1, 2), batch['feat'].masked_fill(~defined, -100), reduction='none')
            if self.options['feature_order']:
                error = error + self.options['feature_order'] * ranked_probability_score(
                    feature_scores, batch['feat'].masked_fill(~defined, 0)) / self.feature_spread
            feature_loss = (error * defined).sum(1) / defined.sum(1).clamp_min(1)
            if len(self.feature_cross) and self.training:  # evaluation shows nothing: monitor losses stay comparable with plain models
                with torch.no_grad():
                    scores = feature_scores.log_softmax(-1)
                    confidence, predicted = scores.exp().max(-1)
                    values, known = training_feature_inputs(batch['feat'], predicted, confidence, spectrum_known, self.feature_sizes,
                                                            **self.feature_policy)
                    own = (values == predicted).all(1) & known.any(1)          # rows shown their own predictions
                    hinted = torch.zeros_like(own)
                    drafts = {}
                    if self.prototype is not None:  # some rows get a similar bank molecule's row instead: a hint to be corrected
                        for row in ((torch.rand(len(values), device=values.device) < self.prototype['share']) & spectrum_known).nonzero()[:, 0].tolist():
                            picked = self.pick_prototype(scores[row], batch['neutral_mass'][row], batch['feat'][row], position=True)
                            if picked is not None:
                                chosen, place = picked
                                values[row], known[row], hinted[row] = chosen, chosen != FEATURE_MISSING, True
                                if len(self.draft_cross) and self.prototype.get('smiles') is not None:
                                    drafts[row] = bytes(self.prototype['smiles'][place])
                weight = None
                if self.options['feature_trust']:  # label values are read fully; own predictions and bank rows by learned trust
                    weight = torch.where((own | hinted)[:, None], self.trust_weights(scores, values), torch.ones_like(scores[..., 0]))
                condition['features'] = self.feature_memory(values, known, weight)
                if len(self.draft_cross) and not self.options['analogs']:  # those rows also read that molecule's structure as a draft
                    condition['draft'] = self.draft_memory(draft_tokens(drafts, len(values), values.device))
        budget = batch['budget'][:, :target.shape[1] - 1] * counts_known[:, None, None] if 'budget' in batch else None   # shown with the formula only
        states = self.states(prefix, target[:, :-1], condition['memory'], condition['features'], condition.get('draft'), budget)
        logits = F.linear(states, self.decoder.embedding.weight[:259])
        gold = target[:, 1:]
        per_token = F.cross_entropy(logits.float().transpose(1, 2), gold, ignore_index=0, reduction='none')
        language = per_token.sum() / (gold != 0).sum()
        pooled = latents.mean(1)
        weight = spectrum_known.float()
        norm = weight.sum().clamp_min(1)
        fingerprint = F.binary_cross_entropy_with_logits(self.fingerprint(pooled).float(), batch['fp'], reduction='none').mean(1)
        losses = dict(language=language, fingerprint=(fingerprint * weight).sum() / norm)
        if self.options.get('next_latent') and self.training:
            losses['next_latent'], losses['next_latent_kl'] = self.next_latent_losses(states, target[:, :-1])
        if self.options.get('bond_facts') and 'bond_targets' in batch and self.training:
            losses['bonds'] = self.bond_fact_loss(states, batch['bond_targets'][:, :states.shape[1]], spectrum_known)
        if feature_loss is not None:
            losses['features'] = (feature_loss * weight).sum() / norm
        if 'points' in condition and 'peak_kind' in batch:
            losses['kinds'] = self.kind_loss(condition['latents'], *condition['points'], batch)
        if 'decoy_tokens' in batch:
            losses['ranking'] = self.ranking_loss(condition, target, batch['decoy_tokens'], batch['decoy_valid'] & spectrum_known[:, None],
                                                  rows=getattr(self, 'rank_rows', 32))
        if self.options['formula_head']:
            error = F.smooth_l1_loss(self.formula(pooled).float(), torch.log1p(batch['counts'].float()), reduction='none').sum(1)
            losses['formula'] = (error * weight).sum() / norm
        if self.options['contrastive']:
            scores = self.embed_spectrum(pooled) @ self.embed_molecule(batch['fp']).T * self.contrast_scale.exp().clamp(max=100.)
            same = (batch['fp'][:, None] == batch['fp'][None]).all(-1)
            scores = scores.masked_fill(same & ~torch.eye(len(same), dtype=torch.bool, device=same.device), -1e4)
            labels = torch.arange(len(scores), device=scores.device)
            both = F.cross_entropy(scores, labels, reduction='none') + F.cross_entropy(scores.T, labels, reduction='none')
            losses['contrastive'] = (both * weight).sum() / (2 * norm)
        return losses

    def kind_logits(self, latents, tokens, mask, batch):
        """[points, kinds]: each point's token reads the latents once and says what kind of point it is (casmi.point_kinds)."""
        read = self.kind_reader(tokens.float(), latents.float(), latents.float(), need_weights=False)[0]
        return self.kind_head(tokens.float() + read)[batch['peak_row'], batch['peak_column']]

    def kind_loss(self, latents, tokens, mask, batch):
        """Cross-entropy of the point kinds, every labelled point counting once whatever its intensity (S209)."""
        target = batch['peak_kind']
        if not (target >= 0).any():
            return latents.sum() * 0.
        return F.cross_entropy(self.kind_logits(latents, tokens, mask, batch).float(), target, ignore_index=-100)

    def ranking_loss(self, condition, target, decoys, valid, *, rows=32):
        """Listwise loss over [label, same-formula decoys] by summed log-likelihood, all under one conditioning.

        The label is scored again beside its decoys with what a candidate can be shown at inference: the spectrum memory and
        the neighbour (draft) memory, and no feature values (label-derived features would hand the loss the answer). So a
        decoy equal to the label ties with it whatever the model reads. Only rows with at least one usable decoy contribute,
        at most `rows` of them per step.
        """
        chosen = valid.any(1).nonzero()[:, 0]
        if not len(chosen):
            return condition['prefix'].sum() * 0.
        if len(chosen) > rows:   # a random subset: batches are ordered by peak count, so the first rows would always be the smallest spectra
            chosen = chosen[torch.randperm(len(chosen), device=chosen.device)[:rows]].sort().values
        tokens, usable = decoys[chosen], valid[chosen]
        count, each, length = tokens.shape
        label = target[chosen]
        width = max(length, label.shape[1])
        listed = torch.cat([F.pad(label, (0, width - label.shape[1]))[:, None], F.pad(tokens, (0, width - length))], 1)
        flat = listed.reshape(count * (each + 1), width)
        repeat = lambda memory: None if memory is None else tuple(part[chosen].repeat_interleave(each + 1, 0) for part in memory)
        logits = self.logits(condition['prefix'][chosen].repeat_interleave(each + 1, 0), flat[:, :-1], repeat(condition['memory']), None,
                             repeat(condition.get('draft')))
        gold = flat[:, 1:]
        logp = -F.cross_entropy(logits.float().transpose(1, 2), gold, ignore_index=0, reduction='none').sum(1).reshape(count, each + 1)
        usable = torch.cat([torch.ones((count, 1), dtype=torch.bool, device=usable.device), usable], 1)
        return -logp.masked_fill(~usable, -torch.inf).log_softmax(1)[:, 0].mean()

    def embed_spectrum(self, pooled):
        return F.normalize(self.contrast_spectrum(pooled).float(), dim=-1)

    def embed_molecule(self, fingerprint):
        return F.normalize(self.contrast_molecule(fingerprint).float(), dim=-1)


FEATURE_MISSING = 255
ANALOG_RANKS = 32   # width of the neighbour table (tools/build_spectral_analogs.py --top)
PACK_MEMORY = __import__('os').environ.get('CASMI_PACK_MEMORY', '1') != '0'   # tests and timing runs switch this off: packing changes no score


def pack_memory(memory, present, active):
    """Neighbour memory with each molecule's real tokens moved to the front and the all-padding tail cut off.

    memory [molecules, tokens, width], present [molecules, tokens]. Attention never reads a padded token, so the writer's
    scores are unchanged; only the work on padding goes away. Returns (memory, readable mask, active rows) as the draft
    blocks expect: a molecule with no neighbour gets an all-readable mask and is switched off by `active`.
    """
    if PACK_MEMORY and memory.shape[1] > 1:
        keep = int(present.sum(1).max().clamp_min(1))
        if keep < memory.shape[1]:
            order = torch.sort((~present).to(torch.uint8), dim=1, stable=True).indices[:, :keep]
            memory = memory.gather(1, order[..., None].expand(-1, -1, memory.shape[-1]))
            present = present.gather(1, order)
    return memory, present | ~active[:, None], active
GRAPH_ATOMS = 160   # largest neighbour read as a graph (casmi.graph_ranker.featurize)


def _label_graph(label):
    from functools import lru_cache
    global _label_graph
    from .graph_ranker import featurize

    @lru_cache(maxsize=50_000)
    def cached(text):
        label = text.decode('utf-8', 'replace')
        graph = featurize(label, max_atoms=GRAPH_ATOMS)
        if graph is None:
            return None
        written = atom_positions(label)
        place = np.asarray(written, np.int16) + 1 if len(written) == len(graph['atoms']) else np.full(len(graph['atoms']), -1, np.int16)
        return graph['atoms'].astype(np.uint8), graph['relation'].astype(np.uint8), place   # place: token index (after BOS) or -1

    _label_graph = cached
    return cached(label)


def analog_graph_arrays(tokens):
    """Graph arrays of listed neighbours from their label tokens [molecules, analogs, length] (BOS, byte + 3 ..., EOS, zeros).

    Returns analog_atoms [molecules, analogs, A, 6], analog_relation [molecules, analogs, A, A] (uint8), analog_atom_mask and
    analog_atom_place [molecules, analogs, A]: the token of the label that writes each atom, -1 where the label's atoms could not
    be lined up with the graph's (an explicit hydrogen atom, for example). A slot without a neighbour, or with a label that
    does not parse or has more than GRAPH_ATOMS atoms, is all padding.
    """
    tokens = np.asarray(tokens)
    rows, count, _ = tokens.shape
    graphs = [[_label_graph(bytes(int(t) - 3 for t in tokens[row, slot] if t > 2)) if tokens[row, slot].any() else None for slot in range(count)]
              for row in range(rows)]
    size = max([len(g[0]) for row in graphs for g in row if g is not None] + [1])
    atoms = np.zeros((rows, count, size, 6), np.uint8)
    relation = np.zeros((rows, count, size, size), np.uint8)
    mask = np.zeros((rows, count, size), bool)
    place = np.full((rows, count, size), -1, np.int16)
    for row in range(rows):
        for slot, graph in enumerate(graphs[row]):
            if graph is not None:
                n = len(graph[0])
                atoms[row, slot, :n], relation[row, slot, :n, :n], mask[row, slot, :n], place[row, slot, :n] = graph[0], graph[1], True, graph[2]
    return dict(analog_atoms=atoms, analog_relation=relation, analog_atom_mask=mask, analog_atom_place=place)


def atom_positions(label):
    """Character index at which each atom of a SMILES is written, in order: a bracket atom at its '[', Cl and Br at their first
    letter. RDKit numbers the atoms of a parsed SMILES in this order, as long as it removes none."""
    out, i = [], 0
    while i < len(label):
        c = label[i]
        if c == '[':
            out.append(i)
            i = label.find(']', i)
            if i < 0:
                return []
        elif c in 'BCNOPSFI' or c in 'bcnops':
            out.append(i)
            if label[i:i + 2] in ('Cl', 'Br'):
                i += 1
        i += 1
    return out
ORDER_PERIODS = (2., 4., 8., 16., 32., 64., 128., 256.)


def draft_tokens(labels, rows, device):
    """Label bytes {row: bytes} as zero-padded token rows [rows, length] (BOS, byte + 3 ..., EOS); rows without a label stay zero."""
    usable = {row: label for row, label in labels.items() if 0 < len(label) <= 255}
    width = max((len(label) for label in usable.values()), default=0) + 2
    tokens = torch.zeros((rows, width), dtype=torch.long, device=device)
    for row, label in usable.items():
        tokens[row, :len(label) + 2] = torch.tensor([1, *[value + 3 for value in label], 2], device=device)
    return tokens


def ranked_probability_score(scores, target):
    """Sum over classes of (predicted CDF - true CDF)^2 for [..., classes] log-odds and integer targets.

    A proper scoring rule that respects order: mass one class away costs little, mass far away costs
    much, and, unlike an error of the expected value, a prediction split around the truth that gives
    the truth no probability is still charged. Classes a feature lacks carry -inf log-odds and add nothing.
    """
    predicted = scores.softmax(-1).cumsum(-1)
    reached = torch.arange(scores.shape[-1], device=scores.device) >= target[..., None]
    return ((predicted - reached.to(predicted.dtype)) ** 2).sum(-1)


def ordered_value(values):
    """A class index as a number: its scale and its phase at several periods, so 6 is next to 7 and far from 40."""
    v = values.float()[..., None]
    turn = v * (2 * math.pi) / torch.tensor(ORDER_PERIODS, device=values.device)
    return torch.cat([v / 64, turn.sin(), turn.cos()], -1)


def training_feature_inputs(true, predicted, confidence, spectrum_known, sizes, *, p_none, p_self, noise, generator=None):
    """Which feature values the writer is shown for each row of a fitting batch.

    A row sees nothing (`p_none`), its own predictions above a random confidence bar (`p_self`, only
    with a spectrum), or the label's values: all of them a quarter of the time, otherwise a random
    share, each shown value moved one bin up or down with probability `noise`. So the writer meets
    every subset, wrong values, and exactly the kind of input it gets at inference.
    """
    size, count = true.shape
    draw = lambda *shape: torch.rand(shape, device=true.device, generator=generator)
    pick = draw(size)
    none = pick < p_none
    own = (pick >= p_none) & (pick < p_none + p_self) & spectrum_known
    rate = torch.where(draw(size, 1) < .25, torch.ones(size, 1, device=true.device), draw(size, 1))
    defined = true != FEATURE_MISSING
    step = torch.where(draw(size, count) < .5, 1, -1) * (draw(size, count) < noise)
    shown = torch.minimum((true.masked_fill(~defined, 0) + step).clamp_min(0), sizes[None] - 1)
    values = torch.where(own[:, None], predicted, shown)
    known = torch.where(own[:, None], confidence >= draw(size, 1) * .6 + .35, (draw(size, count) < rate) & defined)
    return values, known & ~none[:, None]


class PrefixWriter:
    """Adapter for the generic sampler: a fixed prefix repeated for every draw of one molecule."""
    def __init__(self, decoder, prefix, cross=None, memory=None, extra=(), budget_in=None):
        self.decoder, self.prefix = decoder, prefix
        self.budget_in, self.budget = budget_in, None   # a search sets `budget` [rows, BUDGET_FEATURES] before each step, or leaves None
        self.cross = []  # every memory the writer reads: (blocks by layer, projected keys/values, mask, active)
        for blocks, held in [(cross, memory), *extra]:
            if blocks is not None and held is not None and len(blocks):
                tokens, mask, active = held
                self.cross.append((blocks, {name: block.project(tokens.float()) for name, block in blocks.items()}, mask, active))

    def _cross(self, index, x):
        name, size = str(index), len(x)
        for blocks, projected, mask, active in self.cross:
            if name in blocks:
                k, v = (part.expand(size, -1, -1, -1) for part in projected[name])
                x = blocks[name].attend(x, k, v, mask.expand(size, -1), active.expand(size))
        return x

    def start(self, fp, counts, masked):
        d = self.decoder
        x = self.prefix.expand(len(fp), -1, -1) + d.position(torch.arange(d.prefix_length, device=fp.device))[None]
        caches = []
        for index, block in enumerate(d.blocks):
            x, cache = block(x, return_cache=True)
            caches.append(cache)
            x = self._cross(index, x)
        return None, dict(caches=caches, position=d.prefix_length)

    def step(self, token, state, context):
        d = self.decoder
        if not self.cross and self.budget_in is None:
            return d.step(token, state, context)
        position = state['position']
        x = d.embedding(token)[:, None] + d.position.weight[position][None, None]
        if self.budget_in is not None and self.budget is not None:
            x = x + self.budget_in(self.budget.to(x.dtype))[:, None]
        caches = []
        for index, (block, cache) in enumerate(zip(d.blocks, state['caches'])):
            x, cache = block(x, cache, return_cache=True)
            caches.append(cache)
            x = self._cross(index, x)
        return d._output(x[:, 0]), dict(caches=caches, position=position + 1)


class SpectrumCorpus:
    """Packed molecules, acquisitions and peaks written by tools/build_spectrum_corpus.py."""
    @classmethod
    def from_arrays(cls, **arrays):
        """In-memory corpus (for example contest query rows); same fields as the packed files."""
        corpus = cls.__new__(cls)
        for name in ['tokens', 'lengths', 'counts', 'fp', 'mol_offsets', 'mol_index', 'peak_offsets', 'mz', 'intensity', 'spec']:
            setattr(corpus, name, arrays[name])
        corpus.spec_peaks = np.diff(corpus.peak_offsets)
        corpus.decoys = corpus.features = corpus.peak_formulas = corpus.analogs = None
        return corpus

    def __init__(self, root, *, targets='plain', features='', decoy_rows='mol-decoys.npy'):
        root = Path(root)
        load = lambda name, **kw: np.load(root / name, **kw)
        suffix = '' if targets == 'plain' else f'-{targets}'
        self.tokens, self.lengths = load(f'mol-tokens{suffix}.npy'), load(f'mol-lengths{suffix}.npy')
        self.counts, self.fp = load('mol-counts.npy'), load('mol-fp.npy')
        self.mol_offsets, self.mol_index = load('mol-spec-offsets.npy'), load('mol-spec-index.npy')
        self.peak_offsets = load('peak-offsets.npy')
        self.mz, self.intensity = load('peak-mz.npy', mmap_mode='r'), load('peak-intensity.npy', mmap_mode='r')
        self.spec = {name: load(f'spec-{name}.npy') for name in ['precursor_mz', 'neutral_mass', 'adduct', 'mode', 'instrument', 'ce', 'library']}
        self.spec_peaks = np.diff(self.peak_offsets)
        bank = f'mol-feat-{features}.npy' if features else 'mol-feat.npy'   # tools/build_feature_bank.py; a named set must exist
        self.features = load(bank) if features or (root / bank).exists() else None
        self.decoys = self.peak_formulas = None   # peak_formulas: supported adduct ids; collate then annotates peaks under the label formula
        self.analogs = None                       # attach_analogs: collate then lists each molecule's spectral neighbours
        if (root / decoy_rows).exists() and targets == 'plain':  # rows into the decoy table: same-formula decoys (tools/build_decoy_index.py)
            self.decoys = load(decoy_rows)                        # or another choice of rows, such as same-inventory decoys first
            self.decoy_tokens, self.decoy_lengths = load('decoy-tokens.npy', mmap_mode='r'), load('decoy-lengths.npy')
            if (root / 'decoy-mass.npy').exists() and (root / 'mol-mass.npy').exists():  # for mass-window decoys
                masses = load('decoy-mass.npy')
                self.decoy_by_mass = np.argsort(masses, kind='stable')
                self.decoy_mass_sorted, self.mol_mass = masses[self.decoy_by_mass], load('mol-mass.npy')

    def __len__(self):
        return len(self.lengths)

    def spectra_of(self, molecule):
        return self.mol_index[self.mol_offsets[molecule]:self.mol_offsets[molecule + 1]]

    def choose(self, molecule, rng, *, max_spectra, peak_budget=300_000):
        """A random nonempty subset of acquisitions; every peak of each chosen one is kept."""
        available = self.spectra_of(molecule)
        count = int(rng.integers(1, min(len(available), max_spectra) + 1))
        chosen = rng.choice(available, count, replace=False)
        while len(chosen) > 1 and self.spec_peaks[chosen].sum() > peak_budget:
            chosen = chosen[:-1]
        return np.sort(chosen)

    def sample_decoys(self, molecules, rng, each, *, max_tokens=257, window=0, ppm=20.):
        """Up to `each` random same-formula decoys per molecule as padded token rows plus a validity mask.

        With `window`, that many further decoys are drawn from structures whose exact mass lies within
        `ppm` of the label's mass, whatever their formula: the neighbours a mass-window candidate list holds.
        """
        ids = np.full((len(molecules), each + window), -1, np.int64)
        for row, molecule in enumerate(molecules):
            available = self.decoys[molecule]
            available = available[available >= 0]
            available = available[self.decoy_lengths[available] <= max_tokens]
            picked = rng.permutation(available)[:each]
            ids[row, :len(picked)] = picked
            if window:
                mass = self.mol_mass[molecule]
                low, high = np.searchsorted(self.decoy_mass_sorted, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
                if high > low:
                    near = self.decoy_by_mass[rng.integers(low, high, size=min(window * 2, high - low))]
                    near = np.unique(near[(self.decoy_lengths[near] <= max_tokens) & ~np.isin(near, picked)])[:window]
                    ids[row, each:each + len(near)] = rng.permutation(near)
        valid = ids >= 0
        width = int(self.decoy_lengths[ids[valid]].max()) if valid.any() else 2
        tokens = np.zeros((len(molecules), ids.shape[1], width), np.int64)
        tokens[valid] = np.asarray(self.decoy_tokens[np.sort(ids[valid])])[np.argsort(np.argsort(ids[valid])), :width]
        return dict(decoy_tokens=tokens, decoy_valid=valid)

    def attach_analogs(self, table, library, *, count, max_tokens=257, pool=16, show=1., exact=.5, hard=.25, limits=(.4, .55, .7, .85), graphs=False):
        """Neighbour table of this split (tools/build_spectral_analogs.py) and the corpus its indices point into."""
        data = np.load(table)
        self.attach_analog_arrays(data['index'], data['similarity'], data['tanimoto'], library, count=count, max_tokens=max_tokens, pool=pool,
                                  show=show, exact=exact, hard=hard, limits=limits, graphs=graphs)

    def attach_analog_arrays(self, index, similarity, tanimoto, library, *, count, max_tokens=257, pool=16, show=1., exact=.5, hard=.25,
                             limits=(.4, .55, .7, .85), graphs=False):
        """Neighbour rows given directly, one per molecule of this corpus in its own order (for example a panel's table re-ordered to
        contest query rows). `tanimoto` is only read by the fitting policy and may be zeros elsewhere."""
        from rdkit import Chem
        if len(index) != len(self) or index.max() >= len(library):
            raise ValueError('Neighbour table does not fit this split and library')
        periodic = Chem.GetPeriodicTable()
        isotope = np.asarray([0.] + [periodic.GetMostCommonIsotopeMass(z) for z in range(1, 119)])
        self.analogs = dict(index=np.asarray(index), similarity=np.asarray(similarity), tanimoto=np.asarray(tanimoto), library=library,
                            mass=library.counts.astype(np.float64) @ isotope, count=count, max_tokens=max_tokens, pool=pool, show=show,
                            exact=exact, hard=hard, limits=tuple(limits), graphs=graphs)   # graphs: also hand over casmi.graph_ranker arrays

    def analog_arrays(self, molecules, mass, rng=None):
        """Label tokens of up to `count` spectral neighbours per molecule, measured neutral mass minus each neighbour's mass, similarity.

        Without `rng` (sampling, monitoring) the best `count` are listed. With it (fitting) a row lists none with probability
        1 - show. Of the listing rows an `exact` share get the same best `count`; a `hard` share get the best `count` after
        neighbours whose fingerprint resembles the label beyond a random limit are withheld, like a library that lacks the
        query's chemistry; the rest get `count` drawn from the best `pool`, nearer ones more often. So in fitting the label
        influences which neighbours a hard row lists (never their content); outside fitting no label is used.
        Also returned: each listed neighbour's place in the table (analog_rank).
        """
        a = self.analogs
        library, count = a['library'], a['count']
        picked = np.full((len(molecules), count), -1, np.int64)
        score = np.zeros((len(molecules), count), np.float32)
        place = np.zeros((len(molecules), count), np.int64)
        for row, molecule in enumerate(molecules):
            index = a['index'][molecule]
            usable = np.flatnonzero(index >= 0)
            usable = usable[library.lengths[index[usable]] <= a['max_tokens']]
            if rng is not None:
                if rng.random() >= a['show']:
                    continue
                mode = rng.random()
                if a['exact'] <= mode < a['exact'] + a['hard']:
                    usable = usable[a['tanimoto'][molecule, usable] <= rng.choice(a['limits'])]
                elif mode >= a['exact'] + a['hard']:
                    usable = usable[:a['pool']]
                    if len(usable) > count:
                        weight = 1 / (1 + np.arange(len(usable)))
                        usable = np.sort(rng.choice(usable, count, replace=False, p=weight / weight.sum()))
            usable = usable[:count]
            picked[row, :len(usable)], score[row, :len(usable)], place[row, :len(usable)] = index[usable], a['similarity'][molecule, usable], usable
        valid = picked >= 0
        width = int(library.lengths[picked[valid]].max()) if valid.any() else 2
        tokens = np.zeros((len(molecules), count, width), np.int64)
        tokens[valid] = library.tokens[picked[valid], :width]
        known = np.isfinite(mass)[:, None] & valid
        delta = np.where(known, np.nan_to_num(mass)[:, None] - a['mass'][np.maximum(picked, 0)], 0.)
        out = dict(analog_tokens=tokens, analog_delta=delta, analog_similarity=score, analog_rank=place)
        if a.get('graphs'):
            out.update(analog_graph_arrays(tokens))
        return out

    def collate(self, molecules, chosen, rng=None):
        """Flat peak/acquisition arrays with padded positions; peaks first, then one token per acquisition.

        `rng` only matters with analogs attached: fitting passes it so the listed neighbours vary (see analog_arrays)."""
        spec = np.concatenate(chosen)
        per_molecule = np.asarray([len(c) for c in chosen])
        spec_row = np.repeat(np.arange(len(molecules)), per_molecule)
        sizes = self.spec_peaks[spec]
        index = np.concatenate([np.arange(a, a + n) for a, n in zip(self.peak_offsets[spec], sizes)])
        peak_spec = np.repeat(np.arange(len(spec)), sizes)
        peak_row = spec_row[peak_spec]
        peaks_per_molecule = np.bincount(peak_row, minlength=len(molecules))
        starts = np.concatenate([[0], np.cumsum(peaks_per_molecule)[:-1]])
        peak_column = np.arange(len(index)) - starts[peak_row]
        first_spec = np.concatenate([[0], np.cumsum(per_molecule)[:-1]])
        spec_column = peaks_per_molecule[spec_row] + np.arange(len(spec)) - first_spec[spec_row]
        neutral = self.spec['neutral_mass'][spec]
        mass = np.asarray([np.nanmedian(neutral[spec_row == i]) if np.isfinite(neutral[spec_row == i]).any() else np.nan
                           for i in range(len(molecules))])
        width = int(self.lengths[molecules].max())
        features = {} if self.features is None else dict(feat=self.features[molecules].astype(np.int64))
        if self.peak_formulas is not None:
            from .loss_formulas import peak_formula_arrays
            features.update(peak_formula_arrays(self.counts[molecules], self.mz[index], peak_row, peak_spec, self.spec['mode'][spec],
                                                self.spec['adduct'][spec], self.peak_formulas))
        if self.analogs is not None:
            features.update(self.analog_arrays(np.asarray(molecules), mass, rng))
        out = dict(
            **features, molecules=len(molecules), padded_length=int((peaks_per_molecule + per_molecule).max()),
            peak_mz=np.asarray(self.mz[index], np.float64), peak_intensity=np.asarray(self.intensity[index], np.float32),
            peak_spec=peak_spec, peak_row=peak_row, peak_column=peak_column, spec_row=spec_row, spec_column=spec_column,
            spec_precursor=self.spec['precursor_mz'][spec], spec_neutral=neutral, spec_ce=self.spec['ce'][spec].astype(np.float64),
            spec_adduct=self.spec['adduct'][spec].astype(np.int64), spec_instrument=self.spec['instrument'][spec].astype(np.int64),
            spec_mode=self.spec['mode'][spec].astype(np.int64), neutral_mass=mass,
            tokens=self.tokens[molecules, :width].astype(np.int64), counts=self.counts[molecules].astype(np.int64),
            fp=np.unpackbits(self.fp[molecules], axis=1, bitorder='little').astype(np.float32))
        if getattr(self, 'budget', False):   # fitting a writer that reads what is left of the formula (casmi.smiles_feasibility)
            out['budget'] = label_budget_features(out['tokens'], out['counts'])
        if getattr(self, 'kinds', None):     # fitting an encoder that is asked what each point is (casmi.point_kinds); (id of [M+H]+, id of [M-H]-)
            from .point_kinds import batch_kinds
            out['peak_kind'] = batch_kinds(out['counts'], out['peak_mz'], out['peak_intensity'], peak_spec, peak_row, out['spec_adduct'], out['spec_precursor'], *self.kinds)
        if getattr(self, 'bonds', False):    # fitting a writer that is asked what bond each character made (casmi.bond_facts)
            from .bond_facts import bond_targets, fragment_masses
            shown = None if self.bonds == 'facts' else fragment_masses(out['peak_mz'], peak_spec, peak_row, out['spec_precursor'], neutral, len(molecules))
            out['bond_targets'] = bond_targets(out['tokens'], shown)   # 'facts': a split of rule-simulated spectra is not asked what they show
        return out


def label_budget_features(tokens, counts):
    """[molecules, length, BUDGET_FEATURES]: for every input position of each label (BOS, then its characters), what is left of
    the label's own formula once the label is written up to there. Computed by the same prefix checker a search uses, from the
    prefix only: two labels of one formula that share a prefix share these numbers along it. Zeros after the label ends, or
    from the first character the checker cannot place."""
    from functools import lru_cache
    global _budget_of
    from .smiles_feasibility import BUDGET_FEATURES, FormulaBudget, counts_from_vector
    if '_budget_of' not in globals():
        _budget_of = lru_cache(maxsize=4096)(lambda key: FormulaBudget(counts_from_vector(key), hydrogens=int(key[1])))
    tokens = np.asarray(tokens)
    out = np.zeros((*tokens.shape, BUDGET_FEATURES), np.float32)
    for row in range(len(tokens)):
        budget = _budget_of(tuple(int(v) for v in counts[row]))
        state = budget.start
        out[row, 0] = budget.features(state)
        for position in range(1, tokens.shape[1]):
            token = int(tokens[row, position])
            if token <= 2:
                break
            state = budget.advance(state, chr(token - 3))
            if state is None:
                break
            out[row, position] = budget.features(state)
    return out


def attach_panel_analogs(model, corpus, panel, library=None):
    """List each panel molecule's spectral neighbours for a model that reads them; the library defaults to the fitting split beside the panel."""
    if not model.options.get('analogs'):
        return False
    library = Path(library or Path(panel).parent / 'train')
    corpus.attach_analogs(Path(panel) / f'analogs-{library.name}.npz', SpectrumCorpus(library), count=model.options['analogs'],
                          max_tokens=model.decoder.max_actions + 1)
    return True


def bond_fact_loss(head, states, targets):
    """Mean over the fact fields of casmi.bond_facts of the cross-entropy at the tokens that write a bond.

    `head` maps a state to sum(TARGET_SIZES) scores; targets [rows, length, fields] (long) hold -100 where nothing is asked.
    Shared by the spectrum fit and the structure-only pretraining, so one head serves both.
    """
    from .bond_facts import TARGET_SIZES
    written = (targets >= 0).any(-1)
    if not written.any():
        return states.sum() * 0.
    scores, wanted, total, start = head(states[written]).float(), targets[written], 0., 0
    for field, size in enumerate(TARGET_SIZES):
        if (wanted[:, field] >= 0).any():
            total = total + F.cross_entropy(scores[:, start:start + size], wanted[:, field], ignore_index=-100)
        start += size
    return total / len(TARGET_SIZES)


def to_device(batch, device='cuda'):
    return {k: (torch.as_tensor(v).to(device, non_blocking=True) if isinstance(v, (np.ndarray, torch.Tensor)) else v)
            for k, v in batch.items()}


def changed_options(options, saved):
    """Names of model options that differ from a checkpoint's. An option the checkpoint predates counts as its default (off)."""
    import inspect
    defaults = {name: p.default for name, p in inspect.signature(SpectrumConstructor.__init__).parameters.items()
                if p.default is not inspect.Parameter.empty}
    before = {**defaults, **saved}
    return {name for name, value in options.items() if before.get(name) != value}


def load_spectrum_constructor(path, device='cuda'):
    """Rebuild a saved end-to-end constructor from its checkpoint (architecture + options + weights)."""
    import pathlib

    from .transformer_constructor import PrefixConstructor
    # Early checkpoints stored their run configuration with path objects; allow exactly that type.
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        state = torch.load(path, map_location='cpu', weights_only=True)
    state['config'] = {k: str(v) if isinstance(v, pathlib.PurePath) else v for k, v in state.get('config', {}).items()}
    model = SpectrumConstructor(PrefixConstructor(**state['architecture']), **state['model_options']).to(device)
    if state['model_options'].get('feature_bins') and 'feature_spread' not in state['model']:  # fitted before the spread was stored
        state['model']['feature_spread'] = torch.ones(len(state['model_options']['feature_bins']))
    model.load_state_dict(state['model'], strict=True)
    return model.eval().requires_grad_(False), state


def augment(batch, *, peak_dropout=0., intensity_jitter=0., instrument_dropout=0., mz_jitter_ppm=0., generator=None):
    """Label-free training augmentation on a device batch; returns a new dict.

    Peak dropout removes a random subset for this presentation only (the corpus keeps every peak
    and inference uses all of them). Intensity jitter is multiplicative log-normal noise.
    Instrument dropout hides the instrument class so chemistry is not keyed to one instrument.
    m/z jitter moves every fragment of an acquisition by one shared calibration error (sigma in ppm)
    plus a third of that per peak; the reported precursor and the neutral mass are left as supplied.
    """
    out = dict(batch)
    device = batch['peak_mz'].device
    draw = lambda n: torch.rand(n, device=device, generator=generator)
    if mz_jitter_ppm:
        normal = lambda n: torch.randn(n, device=device, generator=generator, dtype=torch.float64)
        shift = normal(len(batch['spec_precursor']))[batch['peak_spec']] + normal(len(batch['peak_mz'])) / 3
        out['peak_mz'] = batch['peak_mz'] * (1 + shift * mz_jitter_ppm * 1e-6)
    if peak_dropout:
        keep = draw(len(batch['peak_mz'])) >= peak_dropout
        for name in ['peak_mz', 'peak_intensity', 'peak_spec', 'peak_row', 'peak_column', 'peak_frag', 'peak_loss', 'peak_state']:
            if name in out:
                out[name] = out[name][keep]
    if intensity_jitter:
        noise = torch.randn(len(out['peak_intensity']), device=device, generator=generator) * intensity_jitter
        out['peak_intensity'] = (out['peak_intensity'] * noise.exp()).clamp(max=1.)
    if instrument_dropout:
        hide = draw(len(batch['spec_instrument'])) < instrument_dropout
        out['spec_instrument'] = torch.where(hide, torch.zeros_like(batch['spec_instrument']), batch['spec_instrument'])
    return out


INSTRUMENT_CLASSES = ('unknown', 'timsTOF', 'orbitrap_ft', 'qtof', 'triple_quad', 'ion_trap', 'other')


def declare_instrument(batch, name):
    """Replace the declared instrument class of every acquisition in a device batch; None keeps the measured one.

    Peaks, masses, adducts and energies are untouched. Used when the instrument token, not the
    spectrum, carries a chemistry prior learned from confounded training data.
    """
    if name is None:
        return batch
    return dict(batch, spec_instrument=torch.full_like(batch['spec_instrument'], INSTRUMENT_CLASSES.index(name)),
                spec_instrument_measured=batch.get('spec_instrument_measured', batch['spec_instrument']))   # mass errors keep following the real one
