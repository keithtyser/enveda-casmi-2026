"""Openings: the likeliest first few characters of a text after a prefix, to run one beam under each (a stratified
beam). A single beam spends its width where the first tokens are likeliest; when the answer's first characters are not
the preferred ones (casmi.supply_probe: the first departure of an unwritten answer sits at 4% to 20% of its SMILES),
every continuation of it is pruned. Separate beams under the K likeliest openings keep K different beginnings alive.
"""
import numpy as np

from casmi import spectrum_likelihood as sl


def openings(model, prefix, depth, count, *, device, half=True):
    """The `count` likeliest continuations of exactly `depth` character tokens after `prefix` (no EOS, no number
    tokens), as [(summed log-probability among the tokens a beam may write, [tokens])], best first. A beam of width
    `count` over `depth` steps with a full forward pass a step; fewer are returned when fewer exist."""
    import torch
    prefix = np.asarray(prefix).astype(np.int64)
    cuda = 'cuda' in str(device)
    rows, scores = [[]], np.zeros(1)
    with torch.no_grad():
        for _ in range(depth):
            tokens = torch.as_tensor(np.stack([np.concatenate([prefix, np.asarray(r, np.int64)]) for r in rows])).to(device)
            with torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=torch.float16 if cuda else torch.bfloat16, enabled=half):
                logits = model(tokens)[:, -1].float()
            allowed = sl._open_tokens(logits.shape[-1], False, device)
            logp = torch.log_softmax(logits.masked_fill(~allowed, float('-inf')), -1)      # as the beam: among characters and EOS
            logp[:, sl.EOS] = float('-inf')                                                # an opening does not end the text
            total = (torch.as_tensor(scores, device=device)[:, None] + logp).view(-1)
            keep = torch.topk(total, min(count, int(torch.isfinite(total).sum())))
            width = logp.shape[-1]
            rows = [rows[int(k) // width] + [int(k) % width] for k in keep.indices.tolist()]
            scores = keep.values.cpu().numpy().astype(float)
    return [(float(s), r) for s, r in zip(scores, rows)]


def place(model, prefix, opening, count, *, device, half=True):
    """Where a given opening stands among the model's `count` likeliest openings of its depth (1 = likeliest; None:
    not among them). Evaluation: how many openings a stratified beam would need to hold the true one."""
    wanted = [int(t) for t in opening]
    found = [r for _, r in openings(model, prefix, len(wanted), count, device=device, half=half)]
    return found.index(wanted) + 1 if wanted in found else None


def spelled(tokens):
    """Character tokens as text."""
    return ''.join(chr(32 + int(t) - sl.BYTE0) for t in tokens)
