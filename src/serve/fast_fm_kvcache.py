"""Shared-prefix P2S and opt-in scheme-2 S2P likelihoods for the CASMI readers.

Use shared_lengths(rows, is_scheme1, sl, t2) on the final encoded rows.
Pass the result as shared= to score_merged_1pass_fast. No state survives
a scoring call or a change of checkpoint. Scores follow sl.row_logprob,
including the first target and EOS. Different SDPA and GEMM shapes can
round differently, so verify each target GPU with the parity script.
"""

from __future__ import annotations

import copy
import gc
import time
from itertools import groupby

import numpy as np
import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.bias import CausalBias, causal_lower_right
except ImportError:  # Earlier PyTorch builds use the explicit boolean mask.
    causal_lower_right = None

_MIN_PREFIX_REUSE = 4
_MIN_S2P_PREFIX_REUSE = 3


def _check_deadline(deadline_ts):
    if deadline_ts is not None and time.time() >= deadline_ts:
        raise TimeoutError("FM scoring deadline reached")


def shared_lengths(rows, is_scheme1, sl, t2):
    """Find the prefix from the actual encoder output, including any truncation."""
    result = []
    for tokens, start in rows:
        start = int(start)
        if is_scheme1:
            # encode2 ends the unscored part in PK. Keep SEP and the mass pair.
            k = start - (sl.PREFIX2 - 3) if tokens[start - 1] == sl.PK else start
        elif tokens[1] == t2.S2P:
            # ACQ, precursor pair, adduct, instrument, energy, polarity, charge, PK.
            k = start - 9
            if k < 2 or tokens[k] != t2.ACQ or tokens[start - 1] != t2.PK:
                raise ValueError("Expected an acquisition header before the S2P peaks")
        elif tokens[1] == t2.P2S:
            k = start
        else:
            raise ValueError("Expected a tokens2 P2S or S2P row")
        result.append(k)
    return result


def _runs(config):
    widths = config.get("head_widths")
    if not widths:
        widths = [config["width"] // config["heads"]] * config["heads"]
    at = first = 0
    for each, run in groupby(map(int, widths)):
        count = len(list(run))
        yield at, first, count, each
        at += each * count
        first += count


def _autocast(device, half):
    cuda = torch.device(device).type == "cuda"
    return torch.autocast("cuda" if cuda else "cpu", enabled=half,
                          dtype=torch.float16 if cuda else torch.bfloat16)


def _turn(y, cos, sin):
    even, odd = y[..., ::2], y[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


def _transform(model, runs, x, positions, see, cache=None, join=None):
    """Prefill saves post-RoPE, post-normalization keys. Suffix calls only read them."""
    b, n, _ = x.shape
    rotation = {}
    if model.position is not None:
        x = x + model.position(positions)
    else:
        # Model.forward converts the saved (already rope_scale-adjusted)
        # buffers to the embedding dtype, even under FP16 autocast.
        for each in {run[3] for run in runs}:
            rotation[each] = tuple(
                getattr(model, f"{name}{each}")[positions].to(x.dtype).reshape(-1, 1, n, each // 2)
                for name in ("cos", "sin")
            )
    saved = []
    # CausalBias validates dtypes before CUDA autocast reaches SDPA. Match
    # SDPA's normal FP16 cast only here, after RoPE, QK norm and scale.
    lower_right = causal_lower_right is not None and isinstance(see, CausalBias)
    for layer, block in enumerate(model.blocks):
        projected = block.qkv(block.ln1(x)).chunk(3, -1)
        parts = []
        for j, (at, first, count, each) in enumerate(runs):
            q, k, v = (z[..., at:at + count * each].reshape(b, n, count, each).transpose(1, 2)
                       for z in projected)
            if rotation:
                q, k = _turn(q, *rotation[each]), _turn(k, *rotation[each])
            if model.config.get("qk_norm"):
                q = F.normalize(q, dim=-1) * block.scale[first:first + count]
                k = F.normalize(k, dim=-1)
            if cache is None:
                # Avoid retaining the entire qkv allocation through a view of v.
                saved.append((k.contiguous(), v.contiguous()))
            else:
                pk, pv = cache[layer * len(runs) + j]
                k, v = join(pk, k), join(pv, v)
            if lower_right:
                q, k = q.to(v.dtype), k.to(v.dtype)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=see, is_causal=see is None)
            parts.append(a.transpose(1, 2).reshape(b, n, count * each))
        x = x + block.drop(block.proj(parts[0] if len(parts) == 1 else torch.cat(parts, -1)))
        x = x + block.drop(block.feed(block.ln2(x)))
    return x, saved


def _embeddings(model, tokens, positions=None, *, writer=False, teacher=False):
    # Read roles and peak history before gathering. An isolated suffix loses
    # the two tokens that determine a number's role and earlier acquisition data.
    def select(t):
        if positions is None:
            return t
        return t[torch.arange(len(t), device=t.device)[:, None], positions]

    x = model.embed(select(tokens))
    if getattr(model, "role", None) is not None:
        x = x + model.role(select(model._roles_of(tokens)))
    if getattr(model, "feature", None) is not None and not writer:
        # In eval this calls feature_input(..., None) when feature_active exists.
        # All computed values remain visible and the missing flags are zero.
        features = select(model.peak_features(tokens, None))
        x = x + model.feature(features.to(model.feature.weight.dtype))
    if teacher:
        states = model.teacher_states(tokens, None)
        x = x + model.teacher(states.to(model.teacher.weight.dtype))
    return x


def _cacheable(model, sl, t2):
    c = getattr(model, "config", {}) or {}
    if (c.get("scheme") != 2 or model.training or c.get("relations") or c.get("notes")
            or c.get("input_attention") not in (None, "causal", "full")
            or not hasattr(model, "blocks") or any(b.training for b in model.blocks)):
        return False
    if c.get("roles") and getattr(model, "_roles_of", None) is not t2.roles:
        return False
    if c.get("peak_features") or getattr(model, "feature", None) is not None:
        # Only the scheme-2 causal columns have the writer's zero-feature guarantee.
        feature_fn = getattr(model, "peak_features", None)
        if (getattr(model, "feature", None) is None or not hasattr(model, "_features_of")
                or getattr(feature_fn, "__module__", None) != sl.__name__):
            return False
        from casmi import peak_features
        if model._features_of is not peak_features.features or model.feature.bias is not None:
            return False
    if c.get("teacher") or getattr(model, "teacher", None) is not None:
        # S282 rewrites through FORM only. A different teacher might read the answer.
        teacher_fn = getattr(model, "teacher_states", None)
        if (getattr(model, "teacher", None) is None or getattr(model, "_teacher", None) is None
                or getattr(model._teacher, "training", True) or model.teacher.bias is not None
                or getattr(teacher_fn, "__module__", None) != sl.__name__):
            return False
        from casmi import teacher_states
        if not hasattr(teacher_states, "rewrite"):
            return False
    return True


def _s2p_reader(model, rows, sl, t2):
    """Skip the PM9 teacher rewrite only when every input starts with BOS S2P."""
    if (getattr(model, "teacher", None) is None
            or getattr(model.forward, "__module__", None) != sl.__name__
            or not _cacheable(model, sl, t2)
            or not all(len(t) > 2 and t[0] == t2.BOS and t[1] == t2.S2P for t, _ in rows)):
        return model
    # PM9 places no teacher states on S2P tokens. Project one zero vector and
    # broadcast its result. Keep the original model intact for later P2S calls.
    reader = copy.copy(model)
    zero = model.teacher.weight.new_zeros((1, 1, model.teacher.in_features))
    reader.teacher_states = lambda tokens, shares=None: zero
    return reader


def _reduce_rows(parts, out):
    if out is None:  # Keep the list interface for standalone reduction checks.
        return [part.sum() for part in parts]
    # Write each unpadded reduction directly into the result buffer. This
    # keeps the original summation order without retaining a scalar per row.
    for dest, part in zip(out.unbind(), parts, strict=True):
        torch.sum(part, dim=0, out=dest)
    return out


def _s2p_sums(logits, tokens, spans, token_mask, *, out=None):
    """Score targets [start:n] from logits [start-1:n-1], including EOS."""
    blocks = [logits[r, start - 1:n - 1] for r, (start, n) in enumerate(spans)]
    targets = [tokens[r, start:n] for r, (start, n) in enumerate(spans)]
    if logits.device.type == "cpu":
        # These slices are contiguous. Avoid copying a full vocabulary matrix
        # just to concatenate it, and bound the FP32 workspace to one row.
        parts = (torch.log_softmax(x.float(), -1).gather(1, (y & token_mask)[:, None])[:, 0]
                 for x, y in zip(blocks, targets, strict=True))
        return _reduce_rows(parts, out)
    return _packed_s2p_sums(blocks, targets, token_mask, out=out)


def _packed_s2p_sums(blocks, targets, token_mask, *, out=None):
    """On GPU use a single softmax per batch and leave the packed targets on device."""
    packed = torch.cat(blocks)
    ids = torch.cat(targets) & token_mask
    logp = torch.log_softmax(packed.float(), -1).gather(1, ids[:, None])[:, 0]
    return _reduce_rows(logp.split([len(y) for y in targets]), out)


@torch.no_grad()
def row_logprob_s2p(model, rows, *, device, batch=128, half=True, tokens_per_pass=32768,
                    deadline_ts=None, enable_s2p_prefix_cache: bool = False):
    """Score S2P rows. Reuse scheme-2 prefixes only on explicit opt-in.

    Require at least three scans per distinct prefix on average. Unsupported
    models, mixed directions and low reuse keep the full forward pass.
    """
    if not isinstance(enable_s2p_prefix_cache, bool):
        raise ValueError("enable_s2p_prefix_cache must be a boolean")
    if min(batch, tokens_per_pass) <= 0:
        raise ValueError("Batch and token budgets must be positive")
    if not rows:
        return np.empty(0, np.float64)
    _check_deadline(deadline_ts)
    from casmi import spectrum_likelihood as sl, tokens2 as t2

    if any(not 1 <= start < len(tokens) for tokens, start in rows):
        raise ValueError("Expected a context token and at least one scored token")
    if (enable_s2p_prefix_cache and len(rows) >= _MIN_S2P_PREFIX_REUSE
            and _cacheable(model, sl, t2)
            and all(t[0] == t2.BOS and t[1] == t2.S2P for t, _ in rows)):
        try:
            lengths = shared_lengths(rows, False, sl, t2)
        except ValueError:
            # A nonstandard acquisition header has no safe split.
            pass
        else:
            prefixes = _prefix_groups(rows, lengths, min_reuse=_MIN_S2P_PREFIX_REUSE)
            if prefixes is not None:
                return row_logprob_shared_r316(
                    model, rows, lengths, device=device, batch=batch, half=half,
                    tokens_per_pass=tokens_per_pass, kv_tokens=tokens_per_pass,
                    _prefixes=prefixes, deadline_ts=deadline_ts, _s2p=True)
    reader = _s2p_reader(model, rows, sl, t2)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    sums = torch.empty(len(rows), dtype=torch.float32, device=device)
    offset = 0
    for chunk in _chunks(order, lambda i: (len(rows[i][0]), 0), batch,
                         tokens_per_pass, tokens_per_pass):
        _check_deadline(deadline_ts)
        width = len(rows[chunk[-1]][0])
        block = np.full((len(chunk), width), sl.PAD, np.int64)
        spans = []
        for r, i in enumerate(chunk):
            row, start = rows[i]
            block[r, :len(row)] = row
            spans.append((int(start), len(row)))
        tokens = torch.from_numpy(block).to(device)
        with _autocast(device, half):
            logits = reader(tokens[:, :-1])
        _s2p_sums(logits, tokens, spans, sl.TOKEN_MASK, out=sums[offset:offset + len(chunk)])
        offset += len(chunk)
        del logits
    result = np.empty(len(rows), np.float64)
    result[order] = sums.cpu().numpy()
    _check_deadline(deadline_ts)
    return result


def _prefix_groups(rows, shared, *, min_reuse=1):
    """Group exact prefixes once. Each unusable split counts as a singleton."""
    limit = len(rows) // min_reuse
    if not limit:
        return None
    groups, plain = {}, []
    for i, (tokens, start) in enumerate(rows):
        k = min(int(shared[i]), int(start), len(tokens) - 1)
        if k < 1:
            plain.append(i)
        else:
            key = np.asarray(tokens[:k], dtype=np.int64).tobytes()
            groups.setdefault(key, []).append(i)
        # More rows cannot reduce the number of distinct prefixes.
        if len(groups) + len(plain) > limit:
            return None
    return groups, plain


def _safe_groups(rows, prefixes, full, teacher, sl, t2):
    """Keep singletons and unsafe splits out of the cache without losing order."""
    groups, unshared = prefixes
    plain = list(unshared)
    cached = []
    for key, indices in groups.items():
        if len(indices) == 1:
            plain.extend(indices)
            continue
        prefix = np.frombuffer(key, np.int64)
        k = len(prefix)
        if teacher:
            # S2P has no teacher placements. A P2S split inside a prompt
            # would drop the rest of its teacher states.
            complete = (k >= 6 and prefix[1] == t2.P2S and prefix[k - 4] == t2.MASS
                        and prefix[k - 1] == t2.FORM)
            if prefix[0] != t2.BOS or k < 2 or (prefix[1] != t2.S2P and not complete):
                plain.extend(indices)
                continue
        if full:
            safe = []
            for i in indices:
                inp = torch.as_tensor(np.asarray(rows[i][0][:-1], np.int64)[None])
                if int(sl.input_block_ends(inp)[0]) > k:
                    plain.append(i)
                else:
                    safe.append(i)
            indices = safe
        if len(indices) > 1:
            cached.append((prefix, indices))
        else:
            plain.extend(indices)
    return sorted(cached, key=lambda g: len(g[0])), sorted(plain)


def _chunks(items, sizes, batch, tokens_per_pass, kv_tokens):
    """Bound both padded query tokens and padded key/value tokens."""
    lo = 0
    while lo < len(items):
        hi = lo
        width = room = 0
        while hi < len(items) and hi - lo < batch:
            w, p = sizes(items[hi])
            width, room = max(width, w), max(room, p)
            count = hi - lo + 1
            if count > 1 and (count * width > tokens_per_pass or count * (width + room) > kv_tokens):
                break
            hi += 1
        yield items[lo:hi]
        lo = hi


def _prefill(model, groups, runs, device, half, full, teacher, sl, t2):
    lengths = [len(prefix) for prefix, _ in groups]
    width = max(lengths)
    block = np.full((len(groups), width), sl.PAD, np.int64)
    for r, (prefix, _) in enumerate(groups):
        block[r, :len(prefix)] = prefix
    tokens = torch.from_numpy(block).to(device)
    see = sl.input_attention_mask(sl.input_block_ends(tokens), width, device)[:, None] if full else None
    with _autocast(device, half):
        # S282 assigns zero teacher vectors to all S2P positions. Avoid its
        # GPU-to-CPU rewrite round trip for a batch containing only S2P rows.
        x = _embeddings(model, tokens, teacher=teacher and bool(np.any(block[:, 1] == t2.P2S)))
        x, cache = _transform(model, runs, x, torch.arange(width, device=device), see)
        last = x[torch.arange(len(groups), device=device), torch.tensor(lengths, device=device) - 1]
    return cache, last


def _suffix_mask(width, room, device, half):
    """Align the first suffix query with key `room` for equal prefix lengths."""
    if (half and device.type == "cuda" and causal_lower_right is not None
            and torch.cuda.get_device_capability(device)[0] >= 8):
        return causal_lower_right(width, room + width)
    return torch.ones(width, room + width, device=device, dtype=torch.bool).tril(room)


def _suffix(model, rows, chunk, runs, cache, last, device, half, sl, t2):
    # One more target than suffix queries. The final prefix state predicts
    # target k, and the final suffix query predicts EOS.
    indices, members, lengths = zip(*chunk)
    b, room = len(chunk), max(lengths)
    sizes = [len(rows[i][0]) - k for i, k in zip(indices, lengths)]
    width = max(sizes) - 1
    block = np.full((b, room + width + 1), sl.PAD, np.int64)
    writer = True
    for r, (i, k) in enumerate(zip(indices, lengths)):
        tokens = rows[i][0]
        block[r, :len(tokens)] = tokens
        # Same precondition as spectrum_likelihood._Cache.step. A written
        # formula or SMILES has no fraction, intensity, energy or record ID.
        writer = writer and tokens[1] == t2.P2S and bool(np.all(block[r, k:] < t2.FRAC0))
    whole = torch.from_numpy(block).to(device)
    member = torch.tensor(members, device=device)
    offset = torch.tensor(lengths, device=device)
    places = offset[:, None] + torch.arange(width + 1, device=device)
    targets = whole.gather(1, places) & sl.TOKEN_MASK
    single = len(set(members)) == 1
    mixed = min(lengths) != room
    pos = places[:, :-1]

    def join(saved, current):
        if single:
            lead = saved[members[0]:members[0] + 1, :, :room].expand(b, -1, -1, -1)
        else:
            lead = saved[:, :, :room].index_select(0, member)
        joined = torch.cat((lead, current), 2)
        if mixed:
            # Keep key j at absolute column j, even for a shorter prefix.
            # Masking a gap is mathematically equivalent but changes the
            # attention reduction order. Only masked tail slots can be stale.
            joined.scatter_(2, pos[:, None, :, None].expand_as(current), current)
        return joined

    with _autocast(device, half):
        head = last.index_select(0, member)[:, None]
        if width:
            # is_causal=True alone would align query 0 with key 0, not key k.
            # For equal offsets the lower-right causal bias allows fused CUDA
            # attention without materializing a matrix for each candidate.
            if mixed:
                see = torch.arange(room + width, device=device) <= pos[:, None, :, None]
            else:
                see = _suffix_mask(width, room, whole.device, half)
            x = _embeddings(model, whole[:, :-1], pos, writer=writer)
            # Only the unused padded positions can exceed the model context.
            embedding_pos = pos.clamp_max(model.config["context"] - 1)
            x, _ = _transform(model, runs, x, embedding_pos, see, cache, join)
            x = torch.cat((head, x), 1)
        else:
            x = head
        logits = model.ln(x) @ model.embed.weight.T
    logp = torch.log_softmax(logits.float(), -1).gather(-1, targets[..., None])[..., 0]
    # Preserve row_logprob's unpadded tensor reduction and skip unscored S2P metadata.
    return torch.stack([logp[r, int(rows[i][1]) - lengths[r]:sizes[r]].sum()
                        for r, i in enumerate(indices)])


@torch.no_grad()
def row_logprob_shared_r316(model, rows, shared, *, device, batch=512, half=True,
                            tokens_per_pass=16384, kv_tokens=None, _prefixes=None,
                            deadline_ts=None, _s2p=False):
    """Score a list of (tokens, start) rows, sharing only byte-identical prefixes."""
    if not rows:
        return np.empty(0, dtype=np.float64)
    _check_deadline(deadline_ts)
    from casmi import spectrum_likelihood as sl, tokens2 as t2

    if len(shared) != len(rows):
        raise ValueError("One shared length is required per row")
    kv_tokens = 4 * tokens_per_pass if kv_tokens is None else kv_tokens
    if min(batch, tokens_per_pass, kv_tokens) <= 0:
        raise ValueError("Batch and token budgets must be positive")
    kwargs = dict(device=device, batch=batch, half=half, tokens_per_pass=tokens_per_pass)
    fallback = row_logprob_s2p if _s2p else sl.row_logprob
    if _s2p:
        kwargs["deadline_ts"] = deadline_ts
    if not _cacheable(model, sl, t2):
        return fallback(model, rows, **kwargs)
    full = model.config.get("input_attention") == "full"
    teacher = getattr(model, "teacher", None) is not None
    # The merged scorer already grouped the slice. Direct benchmarks force
    # caching, even at low reuse, to measure its cost against the reference.
    prefixes = _prefixes if _prefixes is not None else _prefix_groups(rows, shared)
    groups, plain = _safe_groups(rows, prefixes, full, teacher, sl, t2)
    # Unsafe splits become independent rows and can lower effective reuse.
    min_reuse = _MIN_PREFIX_REUSE if _prefixes is not None else 1
    if _s2p:
        min_reuse = _MIN_S2P_PREFIX_REUSE
    if not groups or len(rows) < min_reuse * (len(groups) + len(plain)):
        return fallback(model, rows, **kwargs)
    out = np.empty(len(rows), dtype=np.float64)
    if plain:
        out[plain] = fallback(model, [rows[i] for i in plain], **kwargs)
    runs = list(_runs(model.config))
    sums, where = [], []

    def sizes(item):
        i, _, k = item
        return len(rows[i][0]) - k, k

    for part in _chunks(groups, lambda g: (len(g[0]), 0), batch, tokens_per_pass, kv_tokens):
        _check_deadline(deadline_ts)
        cache, last = _prefill(model, part, runs, device, half, full, teacher, sl, t2)
        items = [(i, j, len(prefix)) for j, (prefix, indices) in enumerate(part) for i in indices]
        items.sort(key=sizes)
        for chunk in _chunks(items, sizes, batch, tokens_per_pass, kv_tokens):
            _check_deadline(deadline_ts)
            sums.append(_suffix(model, rows, chunk, runs, cache, last, device, half, sl, t2))
            where.extend(i for i, _, _ in chunk)
        del cache, last
    out[where] = torch.cat(sums).cpu().numpy()
    _check_deadline(deadline_ts)
    return out


def score_merged_1pass_fast(label, model, rows, is_scheme1, dev, sl, t2, *,
                            shared=None, deadline_ts=None, enable_s2p_prefix_cache: bool = False):
    """Use the caller's absolute stop time. A timeout forbids fallback or retry.

    Cache P2S slices with at least four rows per prefix on average.
    Opt-in scheme-2 S2P caching requires an average of at least three.
    Without shared lengths use the reference P2S reader. Keep S2P context intact.
    Retry only the current slice on CUDA OOM, keeping earlier scores intact.
    """
    if not isinstance(enable_s2p_prefix_cache, bool):
        raise ValueError("enable_s2p_prefix_cache must be a boolean")
    out = np.full(len(rows), np.nan, np.float64)
    if shared is not None and len(shared) != len(rows):
        raise ValueError("One shared length is required per row")
    # Keep adjacent candidate/acquisition rows together. Limit the total
    # prefix memory held by the native scheme-1 reader between deadline checks.
    budgets = ((8192, 32768, 32), (4096, 16384, 16), (2048, 8192, 8))
    s2p = label.endswith("S2P")
    if s2p and torch.device(dev).type == "cuda":
        budgets = ((16384, 65536, 64), *budgets)
    level = lo = 0
    while lo < len(rows):
        _check_deadline(deadline_ts)
        tokens, kv, batch = budgets[level]
        hi, used = lo, 0
        while hi < len(rows) and hi - lo < 512:
            used += len(rows[hi][0])
            if hi > lo and used > 4 * kv:
                break
            hi += 1
        kwargs = dict(device=dev, batch=batch, half=torch.device(dev).type == "cuda", tokens_per_pass=tokens)
        try:
            part = rows[lo:hi]
            lengths = shared[lo:hi] if shared is not None else None
            prefixes = None
            if not s2p and lengths is not None:
                prefixes = _prefix_groups(part, lengths, min_reuse=_MIN_PREFIX_REUSE)
            if s2p:
                if enable_s2p_prefix_cache and not is_scheme1:
                    kwargs["enable_s2p_prefix_cache"] = True
                values = row_logprob_s2p(model, part, deadline_ts=deadline_ts, **kwargs)
            elif prefixes is None:
                values = sl.row_logprob(model, part, **kwargs)
            elif is_scheme1:
                values = sl.row_logprob_shared(model, part, lengths, kv_tokens=kv, **kwargs)
            else:
                values = row_logprob_shared_r316(model, part, lengths, kv_tokens=kv,
                                                  _prefixes=prefixes, deadline_ts=deadline_ts, **kwargs)
            _check_deadline(deadline_ts)
            out[lo:hi] = values
            lo = hi
            continue
        except torch.cuda.OutOfMemoryError:
            _check_deadline(deadline_ts)
            print(f"  [{label} OOM] rows {lo}:{hi}, tokens={tokens}, kv={kv}", flush=True)
        # Release the traceback (and tensors in its frames) before empty_cache.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        level += 1
        if level == len(budgets):
            break
    finite = np.isfinite(out).sum()
    if finite != len(rows):
        print(f"  [{label} COVERAGE] finite={finite:,}/{len(rows):,}", flush=True)
    return out
