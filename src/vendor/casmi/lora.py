"""Low-rank adapters (LoRA) on a token model's block projections: the base stays frozen, each adapted linear layer adds
strength * (alpha / rank) * B A x, with B zero at the start so the adapted model starts as the base exactly.

Adapted layers keep their names and their base parameters (`<name>.weight`, `<name>.bias`) and add `<name>.lora_A` and
`<name>.lora_B`, so a base checkpoint loads with strict=False and `merged` writes a plain state dict any reader loads.
Targets are the projections of each block of casmi.spectrum_likelihood.build_model: attention `qkv` and `proj`, and the
feed-forward `gate` and `out` (Gaussian sine, SwiGLU) or `mlp.0` and `mlp.2` (GELU)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION = ('qkv', 'proj')
FEED = ('gate', 'out', 'mlp.0', 'mlp.2')


class LoRALinear(nn.Linear):
    """nn.Linear plus a low-rank update; the base weight and bias are the wrapped layer's own tensors."""

    def __init__(self, base, rank, alpha, dropout=0.):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        if base.bias is None:
            self.register_parameter('bias', None)
        else:
            self.bias = base.bias
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.rank, self.alpha, self.scaling, self.strength = rank, alpha, alpha / rank, 1.
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if not self.strength:
            return y
        return y + F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * (self.scaling * self.strength)


def targets_of(spec):
    """'attn,mlp' (or 'all') -> the projection names adapted in each block."""
    parts = {p.strip() for p in spec.split(',') if p.strip()}
    if parts - {'attn', 'mlp', 'all'}:
        raise ValueError(f'LoRA targets are attn, mlp or all, not {spec}')
    return (ATTENTION if parts & {'attn', 'all'} else ()) + (FEED if parts & {'mlp', 'all'} else ())


def add(model, rank, alpha, targets='attn,mlp', dropout=0.):
    """Freeze every parameter of `model`, then wrap each block's targeted projections. Returns the adapter parameters."""
    names = targets_of(targets)
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for block_name, block in model.named_modules():
        if type(block).__name__ != 'Block':
            continue
        for name in names:
            parent, _, leaf = (block_name + '.' + name).rpartition('.')
            try:
                holder = model.get_submodule(parent)
            except AttributeError:                               # this block's feed-forward has other projections
                continue
            layer = getattr(holder, leaf, None)
            if isinstance(layer, nn.Linear) and not isinstance(layer, LoRALinear):
                setattr(holder, leaf, LoRALinear(layer, rank, alpha, dropout))
                wrapped.append(parent + '.' + leaf)
    if not wrapped:
        raise ValueError('no block projection to adapt')
    model.lora = dict(rank=rank, alpha=alpha, targets=targets, dropout=dropout, layers=len(wrapped))
    return [p for n, p in model.named_parameters() if n.endswith(('lora_A', 'lora_B'))]


def set_strength(model, strength):
    """Scale every adapter's update (0: the base exactly)."""
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.strength = float(strength)


def adapter_state(state):
    """The adapter tensors of a state dict (a few MB at rank 16-32)."""
    return {k: v for k, v in state.items() if k.endswith(('lora_A', 'lora_B'))}


def merged(state, alpha, rank, strength=1.):
    """A plain state dict: every `<name>.weight` gets strength * alpha / rank * B @ A added (in float32, then the base
    dtype), the adapter tensors are dropped. Strength 0 returns the base weights unchanged."""
    out = {k: v for k, v in state.items() if not k.endswith(('lora_A', 'lora_B'))}
    for k in state:
        if k.endswith('.lora_A'):
            name = k[:-len('.lora_A')]
            a, b = state[k].float(), state[name + '.lora_B'].float()
            w = out[name + '.weight']
            if strength:
                out[name + '.weight'] = (w.float() + float(strength) * (alpha / rank) * (b @ a)).to(w.dtype)
    return out
