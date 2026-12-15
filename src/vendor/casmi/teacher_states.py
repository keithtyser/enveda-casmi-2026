"""Group E of S282: the frozen 40M's hidden states in the 316M's prompt (owner, 2026-11-15 19:2x EST: "could we even feed
the 40M model's embeddings as an extra embedding too? -- and we only do this on prefill never text generation").

A P2S row's prompt (BOS P2S A{1..3} MASS M(measured) FORM, S237 blocks) is rewritten as the 40M's scheme-1 joint
prompt (casmi.joint_rows: BOS <block>... SEP <measured>, block = SEP UNK UNK <precursor> <adduct> <instrument>
<energy> PK <peaks>), masses to the thousandth, polarity and charge left out (scheme 1 has none). The rewrite reads the
prompt left to right and emits each scheme-1 token when the scheme-2 tokens it needs have been read, so what the 40M
sees up to any point depends only on the 316M's tokens up to there:
  - peaks are not merged (two peaks equal to the thousandth stay two, which the 40M's own encoder would have summed);
  - every peak of every block is kept while the rewrite fits the 40M's 654 positions (the 40M's joint reading keeps
    the 48 strongest of each block and drops whole blocks from the end: both need the whole block or prompt first);
  - a peak at m/z >= 2,000 is left out (scheme 1 has no such token); a precursor or mass there is UNK UNK.
Where the states go: the 40M's state at a peak's intensity token on that peak's intensity token, at a block's PK on
its PK, at its last prompt token (the measured mass) on FORM. Each is the 40M's middle-layer residual (after block
`mid`, layer-normalised without parameters) next to its final normalised state: 2 x its width. Nothing goes on S2P
rows, on any token after FORM, on record boxes (S273) or after the first token the rewrite does not expect. The cached
writer adds them for the prefix only, never for a written token.
"""
import numpy as np

from casmi import spectrum_likelihood as sl
from casmi import tokens2 as t2

CONTEXT = 654                                                    # the 40M's learned positions
TAIL = 3                                                         # SEP W M of the measured mass


def _milli(q):
    """Scheme-1 (W, M) of a mass in ten-thousandths, (UNK, UNK) at 2,000 and above."""
    m = (int(q) + 5) // 10
    if not 0 < m < sl.WHOLE * 1000:
        return [sl.UNK, sl.UNK]
    return [sl.WHOLE0 + m // 1000, sl.MILLI0 + m % 1000]


def _pair(row, i):
    """Ten-thousandths of the W F pair at i, i+1; None for UNK UNK; False for anything else."""
    w, f = int(row[i]), int(row[i + 1])
    if w == t2.UNK and f == t2.UNK:
        return None
    if t2.WHOLE0 <= w < t2.WHOLE0 + t2.WHOLE and t2.FRAC0 <= f < t2.FRAC0 + t2.FRAC:
        return (w - t2.WHOLE0) * 10000 + f - t2.FRAC0
    return False


def rewrite(row):
    """(scheme-1 tokens, placement) for one scheme-2 row (1-D ints, leading PAD allowed): placement[p] is the scheme-1
    position whose 40M state goes on scheme-2 position p, -1 for none. ([], all -1) for a row that is not a P2S row."""
    row = np.asarray(row, np.int64)
    n = len(row)
    at = np.full(n, -1, np.int64)
    first = int(np.argmax(row != t2.PAD)) if (row != t2.PAD).any() else n
    if n - first < 2 or row[first] != t2.BOS or row[first + 1] != t2.P2S:
        return [], at
    out, i, full = [sl.BOS], first + 2, False
    while i < n:
        t = int(row[i])
        if t == t2.ACQ:
            if i + 8 >= n:
                break
            h = row[i + 1:i + 9]
            precursor = _pair(row, i + 1)
            ok = (precursor is not False and t2.ADDUCT0 <= h[2] < t2.ADDUCT0 + t2.ADDUCTS and t2.INSTRUMENT0 <= h[3] < t2.INSTRUMENT0 + t2.INSTRUMENTS
                  and t2.ENERGY0 <= h[4] < t2.ENERGY0 + t2.ENERGY and t2.POLARITY0 <= h[5] < t2.POLARITY0 + t2.POLARITIES
                  and t2.CHARGE0 <= h[6] < t2.CHARGE0 + t2.CHARGES and h[7] == t2.PK)
            if not ok:
                break
            i += 9
            if full or len(out) + 9 + TAIL > CONTEXT:
                full = True
            else:
                out += [sl.SEP, sl.UNK, sl.UNK] + (_milli(precursor) if precursor else [sl.UNK, sl.UNK])
                out += [sl.ADDUCT0 + int(h[2]) - t2.ADDUCT0, sl.INSTRUMENT0 + int(h[3]) - t2.INSTRUMENT0, sl.ENERGY0 + int(h[4]) - t2.ENERGY0, sl.PK]
                at[i - 1] = len(out) - 1
            while i + 2 < n and _pair(row, i) and t2.INTENSITY0 <= row[i + 2] < t2.INTENSITY0 + t2.INTENSITY:
                q = _pair(row, i)
                if not full and len(out) + 3 + TAIL > CONTEXT:
                    full = True
                if not full and q < sl.WHOLE * 10000 - 5:
                    out += _milli(q) + [sl.INTENSITY0 + int(row[i + 2]) - t2.INTENSITY0]
                    at[i + 2] = len(out) - 1
                i += 3
        elif t == t2.MASS:
            if i + 3 >= n:
                break
            mass = _pair(row, i + 1)
            if mass is False or row[i + 3] != t2.FORM:
                break
            out += [sl.SEP] + (_milli(mass) if mass else [sl.UNK, sl.UNK])
            at[i + 3] = len(out) - 1
            break
        else:
            break
    return out, at


def load(path, device='cpu'):
    """The frozen 40M of a checkpoint (its averaged weights), eval mode, no gradients."""
    import torch
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    model = sl.build_model(**state['config'])
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    return model.to(device)


def half_dtype(device):
    """The 40M's autocast type on a card: bfloat16 where the card computes it (compute capability 8 and up: the G4 that
    fits, the 3090 / 4090 readers), float16 below (Kaggle's T4, 7.5: bfloat16 there is emulated). CASMI_TEACHER_DTYPE
    (bf16 / fp16) overrides, so a reader on a newer card can run the T4's arithmetic."""
    import os
    import torch
    asked = os.environ.get('CASMI_TEACHER_DTYPE', '')
    if asked:
        return {'bf16': torch.bfloat16, 'fp16': torch.float16}[asked]
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def states(teacher, rows, mid, *, half=True):
    """float32 [len(rows), n, 2 * teacher width]: each row's 40M states at its placements (zeros elsewhere). rows: integer
    tensor [rows, n] of scheme-2 tokens (any padding). On a card, autocast in half_dtype(card)."""
    import torch
    import torch.nn.functional as F
    device = rows.device
    cpu = rows.detach().cpu().numpy()
    made = [rewrite(r) for r in cpu]
    width = teacher.config['width']
    out = torch.zeros(rows.shape[0], rows.shape[1], 2 * width, device=device)
    longest = max((len(m[0]) for m in made), default=0)
    if longest == 0:
        return out
    tokens = torch.full((len(made), longest), sl.PAD, dtype=torch.long)
    for k, (s1, _) in enumerate(made):
        tokens[k, :len(s1)] = torch.as_tensor(s1)
    tokens = tokens.to(device)
    cuda = device.type == 'cuda'
    with torch.no_grad(), torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=half_dtype(device) if cuda else torch.bfloat16, enabled=half and cuda):
        x = teacher.embed(tokens) + teacher.position(torch.arange(longest, device=device))
        middle = None
        for k, block in enumerate(teacher.blocks):
            x = block(x, None, None)
            if k + 1 == mid:
                middle = F.layer_norm(x.float(), (width,))
        both = torch.cat([middle, teacher.ln(x).float()], -1)
    place = torch.as_tensor(np.stack([m[1] for m in made]), device=device)
    rows_ = torch.arange(len(made), device=device)[:, None].expand_as(place)
    got = both[rows_, place.clamp(min=0)]
    return torch.where((place >= 0)[..., None], got, out)
