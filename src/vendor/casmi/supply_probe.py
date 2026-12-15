"""Why an answer is not among the structures a beam wrote: lost by the search, or not believed by the model.

Evaluation only: every function here is given the true structure. Nothing here is used when answers are written.

token_scores gives, for a row (prefix + a given continuation), what the beam would have summed for that continuation:
the log-probability of each of its tokens among the tokens the beam may write (characters, EOS, and number tokens for
formula-first rows), the token the model preferred at each position and the rank of the given token there. where_lost
compares the summed score with the scores of the texts the beam finished.
"""
import numpy as np

from casmi import spectrum_likelihood as sl


def spell(token):
    """A token as text: a character, a whole number, a thousandths value (with a leading point), or its name."""
    token = int(token) & sl.TOKEN_MASK
    if sl.BYTE0 <= token < sl.BYTE0 + sl.BYTES:
        return chr(32 + token - sl.BYTE0)
    if sl.WHOLE0 <= token < sl.WHOLE0 + sl.WHOLE:
        return str(token - sl.WHOLE0)
    if sl.MILLI0 <= token < sl.MILLI0 + sl.MILLI:
        return f'.{token - sl.MILLI0:03d}'
    return {sl.EOS: 'EOS', sl.SEP: 'SEP', sl.PK: 'PK', sl.BOS: 'BOS', sl.PAD: 'PAD'}.get(token, f'<{token}>')


def token_scores(model, rows, *, numbers, device, batch=32, half=True):
    """Per (tokens, start) row: (log-probability of each of tokens[start:] among the tokens a beam may write,
    the model's preferred token at each of those positions, the rank of the row's token there, 1 = preferred)."""
    import torch
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    cuda = 'cuda' in str(device)
    with torch.no_grad():
        for lo in range(0, len(order), batch):
            chunk = order[lo:lo + batch]
            width = max(len(rows[i][0]) for i in chunk)
            tokens = torch.full((len(chunk), width), sl.PAD, dtype=torch.long)
            for r, i in enumerate(chunk):
                tokens[r, :len(rows[i][0])] = torch.as_tensor(np.asarray(rows[i][0]).astype(np.int64))
            tokens = tokens.to(device)
            with torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=torch.float16 if cuda else torch.bfloat16, enabled=half):
                logits = model(tokens[:, :-1])
            logits = logits.float()
            allowed = sl._open_tokens(logits.shape[-1], numbers, device)
            for r, i in enumerate(chunk):
                n, start = len(rows[i][0]), rows[i][1]
                logp = torch.log_softmax(logits[r, start - 1:n - 1].masked_fill(~allowed, float('-inf')), -1)
                want = tokens[r, start:n] & sl.TOKEN_MASK
                mine = logp.gather(-1, want[:, None])[:, 0]
                out[i] = (mine.cpu().numpy().astype(float), logp.argmax(-1).cpu().numpy(), ((logp > mine[:, None]).sum(-1) + 1).cpu().numpy())
    return out


def where_lost(answer, kept, top=25):
    """'search above top': the answer's summed score beats the top-th finished text (a beam that kept it would have
    listed it); 'search within kept': it beats the worst finished text only; 'model': it is below everything the beam
    finished; 'no beam': nothing was finished. `kept`: the finished texts' scores."""
    kept = sorted((float(x) for x in kept), reverse=True)
    if not kept:
        return 'no beam'
    if len(kept) < top or answer > kept[top - 1]:
        return 'search above top'
    return 'search within kept' if answer > kept[-1] else 'model'


def first_departure(logp, preferred, rank, wanted):
    """The first position where the answer's token is not the model's preferred one: (position, the answer's token as
    text, the preferred token as text, log-probability of the answer's token), or None when every token is preferred."""
    for k, r in enumerate(rank):
        if int(r) > 1:
            return k, spell(wanted[k]), spell(preferred[k]), float(logp[k])
    return None
