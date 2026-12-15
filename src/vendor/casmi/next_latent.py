"""Next-latent prediction for the 40M token model (long10; owner's idea 5 in docs/ideas-20261116.html, Astra's form:
two steps, 0.02 latent + 0.02 output KL, ramped over 2,000 updates; NextLat, arXiv 2511.05963). Ported from the
constructor model's `next_latent_losses` (casmi.spectrum_prefix, S-arm at roadmap 1604-1611: c3a within 25 142 -> 162).

From the state h_t a writing position holds (the output layer's input at t), a small step model reads h_t and the
embedding of the token actually written next, e(x_{t+1}), and predicts the state at t + 1:
    p_{t+1} = h_t + step(norm([h_t, e(x_{t+1})]))
and then from p_{t+1} and e(x_{t+2}) the state at t + 2, and so on for `steps` steps. Each predicted state is pulled
towards the model's own later state (smooth L1, the target detached) and towards giving the same next-token
distribution through the output layer (KL(target || predicted), the output layer and the target detached). The
gradient reaches the model through h_t (where the roll-out starts) and through the token embedding of the written
tokens. The step model starts by predicting no change (its last layer at zero). It is training-only: not part of the
model, its checkpoint or its reading.

Writing positions ("the structure suffix"): input position t of a row whose next token x_{t+1} is in the row's scored
part (loss weight 1) and is a structure token: a printable character, a formula count (a whole-number token right after
a character), or EOS. A roll-out from t over k steps needs positions t..t+k all writing, so it never leaves one
structure: spectrum-first rows (format 3: the formula and structure after the spectrum) and structure-only rows have
them; structure-first rows (format 2, whose scored part is the peaks), spectrum-to-spectrum and unlabelled rows have none.
"""
import torch
import torch.nn.functional as F
from torch import nn

from casmi import spectrum_likelihood as sl


class Step(nn.Module):
    """The constructor's step model: LayerNorm(2w), Linear 2w->2w, GELU, Linear 2w->2w, GELU, Linear 2w->w (zero)."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(2 * width)
        self.net = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.02)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.net[-1].weight)                       # starts by predicting no change

    def forward(self, state, written):
        return state + self.net(self.norm(torch.cat([state, written.to(state.dtype)], -1)))


def writing(x, weight):
    """bool [rows, width - 1]: input positions whose next token is a scored structure token (module text). x: the
    padded token rows [rows, width]; weight: the loss weights of the predicted positions [rows, width - 1]."""
    tokens = x & sl.TOKEN_MASK
    now, nxt = tokens[:, :-1], tokens[:, 1:]
    byte = lambda y: (y >= sl.BYTE0) & (y < sl.BYTE0 + sl.BYTES)
    count = (nxt >= sl.WHOLE0) & (nxt < sl.WHOLE0 + sl.WHOLE) & byte(now)
    return (weight == 1.) & (byte(nxt) | count | (nxt == sl.EOS))


def losses(step, states, x, weight, embed, steps=2):
    """(distance, divergence, sources): NextLat's two terms, each the mean over its step's valid roll-outs and then over
    the steps, and the count of roll-outs that start (step 1). states: the model's normalised states at the input
    positions [rows, width - 1, w]; x, weight as `writing`; embed: the model's token embedding (nn.Embedding)."""
    on = writing(x, weight)
    length = on.shape[1]
    tokens = x[:, :-1] & sl.TOKEN_MASK                            # the input tokens: the one at t + k is the k-th written after t
    head = embed.weight.detach().float()
    alive = on                                                    # roll-outs still valid after k steps: positions t..t+k all writing
    r = t = predicted = None
    distance = states.new_zeros((), dtype=torch.float32)
    divergence = states.new_zeros((), dtype=torch.float32)
    done, sources = 0, 0
    for ahead in range(1, steps + 1):
        if length <= ahead:
            break
        alive = alive[:, :-1] & on[:, ahead:]                     # [rows, length - ahead]: t, t + 1, ..., t + ahead all writing
        rr, tt = alive.nonzero(as_tuple=True)
        if not len(rr):
            break
        if predicted is None:
            start = states[rr, tt]
            sources = len(rr)
        else:                                                     # the roll-outs that go on: a subset of the last step's
            start = predicted[_subset(r, t, rr, tt, length)]
        predicted = step(start, embed(tokens[rr, tt + ahead]))
        target = states[rr, tt + ahead].detach()
        with torch.autocast(device_type=states.device.type, enabled=False):      # both terms in float32 whatever the caller's autocast
            distance = distance + F.smooth_l1_loss(predicted.float(), target.float(), reduction='none').mean(-1).mean()
            fixed = F.linear(target.float(), head).log_softmax(-1)
            rolled = F.linear(predicted.float(), head).log_softmax(-1)
            divergence = divergence + (fixed.exp() * (fixed - rolled)).sum(-1).mean()
        r, t, done = rr, tt, ahead
    return distance / max(done, 1), divergence / max(done, 1), sources


def _subset(r, t, rr, tt, length):
    """Indices into the roll-outs (r, t) of last step of those that go on as (rr, tt) (a subset, both in row-major order)."""
    key, wanted = r * length + t, rr * length + tt
    return torch.searchsorted(key, wanted)
