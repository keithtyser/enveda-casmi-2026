"""Near-miss branching decoder (BRANCH-DECODER, Dec 4 2026).

WHY-UNWRITTEN: an answer the 40M never writes leaves the 128 beam at one to three steps where its next token is the
model's 2nd-5th choice; its prefix then ranks about 160-190 among the step's candidates. This module records, at
every step of the cached beam, the pruned candidates ranked beams+1 .. beams+window (the near misses) with features,
keeps the `forks` best by a linear policy, and completes each kept near miss with its own small beam.

NearMiss is the per-prefix recorder handed to spectrum_likelihood._write_beam_cached (`nearmiss`); write_branch runs
the base beam with recorders, then the fork completions, and returns the union like write_mixed."""
import heapq

import numpy as np

FEATURES = ('step', 'step_share', 'rank_excess', 'gap', 'token_logp', 'sibling_rank', 'sibling_margin', 'parent_rank',
            'parent_gap', 'entropy', 'ring_digit', 'branch_open', 'branch_close', 'bond', 'aromatic', 'atom', 'bar_seen')


def token_class(char):
    """Character classes of the near miss's last token (one-hot over ring digit, '(', ')', bond, aromatic, atom)."""
    return (char.isdigit() or char == '%', char == '(', char == ')', char in '=#/\\', char.islower(), char.isupper())


class NearMiss:
    """Recorder for one prefix. mode 'features': every near miss's feature row is kept (with a label column when the
    beam follows a true text); mode 'select': only the `forks` best by policy weights w (score = X @ w + b) are kept with
    their tokens, at most `per_step` from one step. max_new scales the step share."""

    def __init__(self, window=128, mode='select', w=None, b=0., forks=16, per_step=2, max_new=160, keep_x=False):
        self.window, self.mode, self.forks, self.per_step, self.max_new, self.keep_x = window, mode, forks, per_step, max_new, keep_x
        self.xrows = {}                                      # keep_x: counter -> feature row of a kept near miss
        self.w = None if w is None else np.asarray(w, np.float64)
        self.b = float(b)
        self.rows, self.labels = [], []
        self.heap = []                                       # (policy score, counter, step, summed score, tokens)
        self.counter = 0
        self.answer = None                                   # 'features' with a followed text: (step, rank) where it left

    def policy(self, X):
        return X @ self.w + self.b

    def add(self, t, X, label, fetch):
        """X: [k, len(FEATURES)] rows of this step's near misses; label: bool [k] or None; fetch(j) -> (summed score,
        tokens) of near miss j (called only for kept ones)."""
        if self.mode == 'features':
            self.rows.append(X.astype(np.float32))
            self.labels.append(np.zeros(len(X), bool) if label is None else label)
            if label is not None and label.any():
                self.answer = (t, int(X[np.flatnonzero(label)[0], FEATURES.index('rank_excess')]))
            return
        p = self.policy(X)
        if label is not None and label.any():            # evaluation only: the followed text's near miss and its policy place
            jp = int(np.flatnonzero(label)[0])
            self.answer = dict(step=t, rank_excess=int(X[jp, FEATURES.index('rank_excess')]), policy=round(float(p[jp]), 4),
                               step_place=int((p > p[jp]).sum()) + 1, tokens=fetch(jp)[1])
        order = np.argsort(-p, kind='stable')[:self.per_step]
        for j in order:
            v = float(p[j])
            if len(self.heap) >= self.forks and v <= self.heap[0][0]:
                continue
            s, tokens = fetch(int(j))
            item = (v, self.counter, t, s, tokens)
            if self.keep_x:
                self.xrows[self.counter] = X[j].astype(np.float32)
            self.counter += 1
            if len(self.heap) < self.forks:
                heapq.heappush(self.heap, item)
            else:
                gone = heapq.heapreplace(self.heap, item)
                self.xrows.pop(gone[1], None)

    def selected(self):
        """Kept near misses, best policy score first: (policy score, step, summed score, tokens)."""
        return [(v, t, s, tok) for v, _, t, s, tok in sorted(self.heap, key=lambda x: -x[0])]

    def selected_rows(self):
        """keep_x: kept near misses with their feature rows, best first: (policy score, step, summed score, tokens, row)."""
        return [(v, t, s, tok, self.xrows.get(c)) for v, c, t, s, tok in sorted(self.heap, key=lambda x: -x[0])]

    def answer_kept(self):
        """Evaluation only: was the followed text's near miss among the kept forks (None: it never was a near miss)."""
        if not isinstance(self.answer, dict):
            return None
        return any(list(tok) == self.answer['tokens'] for _, _, _, _, tok in self.heap)

    def table(self):
        X = np.concatenate(self.rows) if self.rows else np.zeros((0, len(FEATURES)), np.float32)
        y = np.concatenate(self.labels) if self.labels else np.zeros(0, bool)
        return X, y


def nearmiss_step(recorders, t, score, logp, candidates, top, written, beams, follow=None, bar=None):
    """Called by _write_beam_cached once a step, before the beam is reordered: score [n, beams] (the parents' summed
    scores), logp [n, beams, vocabulary], candidates [n, beams * vocabulary], top [n, beams] (kept), written [n, beams,
    max_new + 1] (the parents' tokens up to step t - 1). follow (evaluation only): the followed texts, whose current row
    and next token label the near miss that is the true text's prefix."""
    import torch
    from casmi import spectrum_likelihood as sl
    live = [i for i, r in enumerate(recorders) if r is not None]
    if not live:
        return
    window = max(recorders[i].window for i in live)
    vocabulary = logp.shape[-1]
    ext, where = candidates.topk(beams + window, dim=1)
    nm, nw = ext[:, beams:], where[:, beams:]
    parent, token = torch.div(nw, vocabulary, rounding_mode='floor'), nw % vocabulary
    ok = torch.isfinite(nm)
    rows = torch.arange(logp.shape[0], device=logp.device)[:, None]
    plp = logp[rows, parent]                                  # [n, window, vocabulary]: the parent's next-token log-probabilities
    tlp = plp.gather(2, token[:, :, None])[:, :, 0]
    best = plp.max(-1).values
    sib_rank = (plp > tlp[:, :, None]).sum(-1) + 1
    probs = logp.exp()
    entropy = -(probs * logp.nan_to_num(neginf=0.)).sum(-1)  # [n, beams]
    p_entropy = entropy.gather(1, parent)
    p_score = score.gather(1, parent)
    head = score[:, :1]
    cutoff = top[:, beams - 1:beams]
    feats = dict(rank_excess=torch.arange(1, window + 1, device=logp.device)[None].expand_as(nm).float(),
                 gap=(cutoff - nm), token_logp=tlp, sibling_rank=sib_rank.float(), sibling_margin=best - tlp,
                 parent_rank=(parent + 1).float(), parent_gap=(head - p_score), entropy=p_entropy)
    cpu = {k: v.float().cpu().numpy() for k, v in feats.items()}
    tok, par, okc, nmc = token.cpu().numpy(), parent.cpu().numpy(), ok.cpu().numpy(), nm.float().cpu().numpy()
    bar_seen = None
    if bar is not None:
        bar_seen = (written[:, :, :max(t, 1)] == bar).any(-1).cpu().numpy() if t > 0 else np.zeros((logp.shape[0], beams), bool)
    for i in live:
        r = recorders[i]
        keep = okc[i] & (np.arange(window) < r.window)
        keep &= tok[i] != sl.EOS
        if not keep.any():
            continue
        j = np.flatnonzero(keep)
        chars = [chr(32 + int(x) - sl.BYTE0) if sl.BYTE0 <= int(x) < sl.BYTE0 + sl.BYTES else '' for x in tok[i, j]]
        cls = np.asarray([token_class(c) if c else (False,) * 6 for c in chars], np.float32).reshape(len(j), 6)
        X = np.column_stack([np.full(len(j), t, np.float32), np.full(len(j), t / max(r.max_new, 1), np.float32),
                             *(cpu[k][i, j] for k in ('rank_excess', 'gap', 'token_logp', 'sibling_rank', 'sibling_margin', 'parent_rank', 'parent_gap', 'entropy')),
                             cls, (bar_seen[i, par[i, j]] if bar_seen is not None else np.zeros(len(j))).astype(np.float32)])
        X = np.nan_to_num(X, nan=0., posinf=1e3, neginf=-1e3)
        label = None
        if follow is not None and follow[i] is not None and follow[i].get('fate') is None and t < len(follow[i]['tokens']):
            label = (par[i, j] == follow[i]['row']) & (tok[i, j] == int(follow[i]['tokens'][t]))

        def fetch(k, i=i, j=j):
            b, w = int(par[i, j[k]]), int(tok[i, j[k]])
            return float(nmc[i, j[k]]), written[i, b, :t].tolist() + [w]
        r.add(t, X, label, fetch)


def write_branch(model, prefixes, *, beams=128, forks=16, fork_width=8, window=128, w=None, b=0., per_step=2, numbers=False,
                 device='cuda', half=True, budgets=None, valid=None, max_new=None, follow=None, out_selected=None):
    """Base beam of `beams` with near-miss recorders, then each prefix's `forks` best near misses (linear policy w, b)
    completed by a beam of `fork_width`. Per prefix: distinct finished texts, likeliest first; a fork's texts carry the
    near miss's summed score plus the completion's. out_selected (a list) gets per prefix the kept near misses."""
    from casmi import spectrum_likelihood as sl
    max_new = sl.MAX_STRUCTURE if max_new is None else max_new
    recorders = [NearMiss(window=window, mode='select', w=w, b=b, forks=forks, per_step=per_step, max_new=max_new) for _ in prefixes]
    found = [dict() for _ in prefixes]

    def add(i, score, tokens):
        key = tuple(int(t) for t in tokens)
        if key not in found[i] or score > found[i][key]:
            found[i][key] = score

    base = sl.write_beam(model, prefixes, beams=beams, numbers=numbers, device=device, half=half, budgets=budgets, valid=valid,
                         max_new=max_new, follow=follow, nearmiss=recorders)
    for i, f in enumerate(base):
        for score, tokens in f:
            add(i, score, tokens)
    work = []
    for i, r in enumerate(recorders):
        kept = r.selected()
        if out_selected is not None:                     # per prefix: the kept near misses; with a followed text, where its near miss stood
            info = dict(forks=[(round(v, 4), t, round(s, 3), list(tok)) for v, t, s, tok in kept])
            if follow is not None and follow[i] is not None:
                a = r.answer if isinstance(r.answer, dict) else None
                info['answer'] = None if a is None else {k: v for k, v in a.items() if k != 'tokens'}
                info['answer_kept'] = r.answer_kept()
            out_selected.append(info)
        for _, t, s, tok in kept:
            lane = np.concatenate([np.asarray(prefixes[i], np.int64), np.asarray(tok, np.int64)]).astype(np.asarray(prefixes[i]).dtype)
            work.append((i, lane, list(tok), s, max(1, max_new - len(tok))))
    if work:
        room = max(x[4] for x in work)
        lane_found = sl.write_beam(model, [x[1] for x in work], beams=fork_width, numbers=numbers, device=device, half=half, max_new=room)
        for (i, _, before, given, _), f in zip(work, lane_found):
            for score, tokens in f:
                text = before + list(tokens)
                if valid is None or valid(text):
                    add(i, given + score, text)
    return [sorted(((v, list(k)) for k, v in f.items()), key=lambda x: -x[0]) for f in found]
