#!/usr/bin/env python3
"""Fine-tune WS52 IsoCross with sparse scans and select on the fixed WS59 C3 panel."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset


# Reference directories use short names on workstation and full names in the workspace.
ROOT = Path(__file__).resolve().parent.parent
SIBLINGS = ("ws59_v21_overnight_readers", "ws58_v21_0_engine",
            "ws52_v20_isocross_xxl_polish", "ws51_v20_mist_xxl_polish")
sys.path[:0] = [str(ROOT / (name if (ROOT / name).is_dir() else name.split("_")[0]))
                for name in SIBLINGS]

import train_v20_isocross_xxl_polish as polish  # noqa: E402
import v19_isocross_xxl_runtime as runtime  # noqa: E402
from train_v20_isocross_xxl_polish import (  # noqa: E402
    FOLDS, PANEL, blend_states, init_device, learning_rate, make_anchor,
    parent_l2, snapshot, state_sha256, validate, ws,
)
from v21_pack import load_c3_pack, pack, parse_parent_hashes  # noqa: E402

RUN = "v21_isocross_xxl"
MIN_COS = .9999
ATOM_MASS = dict(zip(ws.ELEMENTS, ws.MASS))
ATOM = re.compile(r"([A-Z][a-z]?)([0-9]*)")


def load_data(base, *, pack_dir=None, index_dir=None, synth_dir=None, synth_frac=0.):
    """Keep WS52's protected roster and 32-way C3 slates, plus pinned training IDs."""
    data, folds, panels, dev_keys, roster = load_c3_pack(base, ws.protected_keys, pack_dir)
    protected = ws.expand_aliases(data, roster)
    forbidden = ws.expand_aliases(data, protected | dev_keys)
    synth = ws.SyntheticPack(synth_dir, data, forbidden) if synth_frac else None
    dev, reserved = ws.build_dev((data, folds, panels), protected, synth)
    if dev[ws.DEV[0]] or not dev[PANEL] or not reserved.isdisjoint(protected):
        raise ValueError("Expected disjoint C3-only dev slates")
    idx = ws.V5Index(data, folds, index_dir or base / "data/v14_index", base)
    idx.protected, idx.synth = forbidden | reserved, synth
    idx.audit.update(protected_sha256=ws.key_digest(roster), dev_slate_keys_sha256=ws.key_digest(reserved),
                     denied_identity_count=len(idx.protected), extra_sha256=pack.EXTRA_SHA)
    if synth is not None:
        idx.audit.update(synth.audit)
    return idx, dev


def training_scans(specs, rng):
    """Keep IDs aligned through WS37 filtering, dimer fallback, shuffle and CE selection."""
    ids = {int(sp.get("inst_id", 0)) for sp in specs}
    if len(ids) <= 1:
        obs = ws.acquisitions(specs, rng)
        mask = (obs["peaks"][..., 3] > 0).any(-1)
        return dict(obs, scan_mask=mask, inst_id=mask.astype(np.int64) * next(iter(ids), 0))
    # Even equal CE/polarity pairs can have different IDs. Shuffle full records.
    groups = defaultdict(list)
    for dimers in (False, True):
        for sp in specs:
            if (sp.get("adduct_id") in ws.DIMERS) != dimers:
                continue
            obs = ws.acquisitions([sp], rng)
            peaks, cond = obs["peaks"][0], obs["cond"][0]
            if (peaks[:, 3] > 0).any():
                groups[int(cond[2]), int(cond[1])].append((peaks, cond, int(sp.get("inst_id", 0))))
        if groups:
            break
    for group in groups.values():
        rng.shuffle(group)
    result = ws.acquisitions([])
    result["inst_id"] = np.zeros(ws.NS, np.int64)
    ordered = [groups[key][j] for j in range(ws.NS) for key in sorted(groups) if j < len(groups[key])]
    for i, (peaks, cond, iid) in enumerate(ordered[:ws.NS]):
        result["peaks"][i], result["cond"][i], result["inst_id"][i] = peaks, cond, iid
    result["scan_mask"] = (result["peaks"][..., 3] > 0).any(-1)
    return result


def formula_mass(formula):
    """Neutral monoisotopic mass for the element vocabulary supported by WS37."""
    tokens = ATOM.findall(formula)
    if (not tokens or "".join(e + n for e, n in tokens) != formula
            or any(e not in ATOM_MASS for e, _ in tokens)):
        return None
    return sum(float(ATOM_MASS[e]) * int(n or 1) for e, n in tokens)


class TrainingSlates(ws.TrainingSlates):
    """Keep WS37's per-worker RNG and cache, without changing its 32-way dev constant."""

    def __init__(self, index, fk, seed, synth_frac=0., slate_k=80, mass_distractor_frac=.25):
        IterableDataset.__init__(self)
        if not 2 <= slate_k <= 80 or not 0 <= mass_distractor_frac <= 1:
            raise ValueError("Expected 2 to 80 candidates and a distractor fraction in [0, 1]")
        if not 0 <= synth_frac <= 1 or (synth_frac and index.synth is None):
            raise ValueError("Need a verified corpus for nonzero synthetic mixing")
        self.idx, self.seed, self.synth_frac = index, seed + 1009 * fk, synth_frac
        self.slate_k = slate_k
        self.n_mass = round((slate_k - 1) * mass_distractor_frac)
        self.n_hard = slate_k - 1 - self.n_mass
        tr, pub = ws.fold_eligibility(index.data, index.folds, index.mask, fk, index.protected)
        self.allowed = np.concatenate((tr, pub))
        groups = defaultdict(list)
        for i in np.flatnonzero(self.allowed).tolist():
            fm = index.formula[i]
            if fm:
                groups[fm].append(i)
        # Sort formulas once per fold. Never search masked rows, including prior aliases.
        self.groups = {fm: np.asarray(ids, np.int32) for fm, ids in groups.items()}
        if self.n_mass:
            self.mass_order = sorted((m, f) for f in groups if (m := formula_mass(f)) is not None)
            self.masses = np.array([m for m, _ in self.mass_order])
        self.queries = np.asarray([i for i in np.flatnonzero(tr).tolist()
                                   if len(groups.get(index.formula[i], ())) > self.n_hard], dtype=np.int32)
        if not len(self.queries) and synth_frac < 1:
            raise RuntimeError("No training queries with enough eligible isomers")
        self.audit = dict(index.audit, fold=fk, train=int(tr.sum()), prior=int(pub.sum()),
                          synth_frac=synth_frac, potential_queries=len(self.queries), slate_k=slate_k,
                          mass_distractor_frac=mass_distractor_frac, mass_negatives=self.n_mass,
                          hard_negatives=self.n_hard)
        print(json.dumps(self.audit), flush=True)

    def nearest_formulas(self, formula):
        mass = formula_mass(formula)
        if mass is None:
            return
        right = int(np.searchsorted(self.masses, mass))
        left = right - 1
        while left >= 0 or right < len(self.masses):
            if left >= 0 and (right == len(self.masses)
                              or mass - self.masses[left] <= self.masses[right] - mass):
                _, fm = self.mass_order[left]
                left -= 1
            else:
                _, fm = self.mass_order[right]
                right += 1
            if fm != formula:
                yield fm

    def mine(self, i, synthetic=False):
        idx = self.idx
        if synthetic:
            smi = idx.synth.smiles(i)
            pos = ws.structure(smi)
            if pos is None:
                return None
            pair = ws.smiles_keys(smi)
            if pair != tuple(idx.synth.keys[i]) or not idx.protected.isdisjoint(pair):
                raise ValueError("Synthetic SMILES disagrees with audited keys or is protected")
            seen, fm, query = set(pair), pos.formula, np.packbits(pos.fp)
        else:
            if not 0 <= i < idx.n or not self.allowed[i]:
                raise ValueError("Ineligible training query")
            smi, fm = idx.smiles(i), idx.formula[i]
            pos = ws.structure(smi)
            if pos is None or pos.formula != fm:
                return None
            seen = {idx.v13[i], idx.raw[i]}
            query = idx.data["mol_fp_clean_v1_packed"][i]
        selected, similarity = [], [1.]

        def take(group, limit):
            ids = self.groups[group]
            # As in WS37, indexed hard isomers only break ties in the full rerank.
            if not synthetic and group == fm:
                seeds = []
                for j, public in zip(idx.hard[i], idx.public[i]):
                    if j < 0:
                        continue
                    if public:
                        mapped = idx.p2a[j]
                        if mapped < 0:
                            continue
                        j = idx.n + mapped
                    if self.allowed[j] and idx.formula[j] == fm:
                        seeds.append(int(j))
                if seeds:
                    first = np.array(list(dict.fromkeys(seeds)), np.int32)
                    ids = np.concatenate((first, ids[~np.isin(ids, first)]))
            if not self.allowed[ids].all():
                raise ValueError("Ineligible member in mining pool")
            rows = idx.fingerprints(ids)
            scores = ws.tanimoto(query, rows[:, 384:640] if synthetic else rows)
            for t in np.argsort(-scores, kind="stable"):
                j = int(ids[t])
                if scores[t] >= .9999 or idx.v13[j] in seen or idx.raw[j] in seen:
                    continue
                mol = ws.structure(idx.smiles(j))
                if mol is None or mol.formula != group:
                    continue
                selected.append(j)
                similarity.append(scores[t])
                seen.update((idx.v13[j], idx.raw[j]))
                if len(selected) == limit:
                    break

        if self.n_hard:
            if len(self.groups.get(fm, ())) < self.n_hard:
                return None
            take(fm, self.n_hard)
            if len(selected) != self.n_hard:
                return None
        if self.n_mass:
            for group in self.nearest_formulas(fm):
                take(group, self.slate_k - 1)
                if len(selected) == self.slate_k - 1:
                    break
        if len(selected) != self.slate_k - 1:
            return None
        return smi, selected, np.asarray(similarity, np.float32)

    def sample(self, rng, synthetic, mine):
        for _ in range(512):
            i = (int(rng.integers(len(self.idx.synth.keys))) if synthetic
                 else int(rng.choice(self.queries)))
            result = mine(i, synthetic)
            if result is None:
                continue
            smi, ids, scores = result
            specs = self.idx.synth.specs(i) if synthetic else pack.read_specs(self.idx.data, i)
            # WS37 jitters intensities (log sigma .09) and m/z (1 ppm) with a training RNG.
            obs = training_scans(specs, rng)
            if not obs["peaks"].any():
                continue
            order = rng.permutation(self.slate_k)
            mols = [ws.structure(smi)] + [ws.structure(self.idx.smiles(j)) for j in ids]
            return {**obs, **ws.candidates([mols[p] for p in order]), "similarity": scores[order],
                    "target": np.int64(order.argmin()), "synthetic": np.bool_(synthetic)}
        raise RuntimeError(f"No complete slate in 512 attempts (synthetic={synthetic})")


def audit_slates(stream, augmentation=None):
    """Audit the entire eligibility mask and a full slate from each active source."""
    idx, fold = stream.idx, stream.audit["fold"]
    blocked = (~idx.mask.astype(bool)) | (idx.folds == fold) | ~np.isin(idx.folds, FOLDS)
    denied = ws.expand_aliases(idx.data, idx.protected | set(idx.v13[:idx.n][blocked])
                               | set(idx.raw[:idx.n][blocked]))
    if (not denied.isdisjoint(idx.v13[stream.allowed])
            or not denied.isdisjoint(idx.raw[stream.allowed])):
        raise ValueError(f"Fold {fold} has forbidden eligible keys")

    def checked_mine(i, synthetic):
        result = stream.mine(i, synthetic)
        if result is None:
            return None
        smi, negatives, _ = result
        ids = negatives if synthetic else [i, *negatives]
        if not stream.allowed[ids].all():
            raise ValueError("Ineligible slate member")
        if sum(idx.formula[j] != ws.structure(smi).formula for j in negatives) != stream.n_mass:
            raise ValueError("Wrong mass distractor count")
        seen = set()
        for name in [smi, *(idx.smiles(j) for j in negatives)]:
            pair = ws.smiles_keys(name)
            if not seen.isdisjoint(pair) or not denied.isdisjoint(pair):
                raise ValueError("Duplicate or forbidden identity in mined slate")
            seen.update(pair)
        return result

    rng = np.random.default_rng(stream.seed)
    for synthetic, fraction in ((False, 1 - stream.synth_frac), (True, stream.synth_frac)):
        if not fraction:
            continue
        item = stream.sample(rng, synthetic, checked_mine)
        if item["valid"].sum() != stream.slate_k or bool(item["synthetic"]) != synthetic:
            raise ValueError("Incomplete or misassigned audit slate")
        record = dict(fold=fold, synthetic=synthetic, slate_size=stream.slate_k,
                      eligible_denied_overlap=0, mass_negatives=stream.n_mass)
        if augmentation is not None:
            batch = ws.collate([item])
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(stream.seed)
                peaks = augment_batch(batch, **augmentation)["peaks"]
            active = batch["scan_mask"]
            maxima = peaks[..., 3].amax(-1)
            if (not torch.isfinite(peaks).all() or not torch.all(maxima[active] == 1)
                    or not torch.equal(peaks[~active], batch["peaks"][~active])):
                raise ValueError("Sparse scan audit failed")
            record.update(augmentation=augmentation, active_scans=int(active.sum()),
                          peaks_before=int((batch["peaks"][..., 3] > 0).sum()),
                          peaks_after=int((peaks[..., 3] > 0).sum()), empty_valid_scans=0)
        print(json.dumps(record), flush=True)
    stream.audit.update(eligible_denied_overlap=0, denied_identity_count=len(idx.protected))


def check_sparse(sparse_peak_prob, sparse_k_min, sparse_k_max, int_jitter):
    if not 0 <= sparse_peak_prob <= 1:
        raise ValueError("--sparse-peak-prob must be in [0, 1]")
    if (type(sparse_k_min) is not int or type(sparse_k_max) is not int
            or not 1 <= sparse_k_min <= sparse_k_max):
        raise ValueError("Expected 1 <= --sparse-k-min <= --sparse-k-max")
    if not 0 <= int_jitter < 1:
        raise ValueError("--int-jitter must be in [0, 1)")


def augmentation_args(args):
    return {key: getattr(args, key) for key in (
        "inst_drop_prob", "peak_drop_prob", "sparse_peak_prob", "sparse_k_min",
        "sparse_k_max", "int_jitter")}


def augment_batch(batch, inst_drop_prob=.5, peak_drop_prob=.05, sparse_peak_prob=.5,
                  sparse_k_min=10, sparse_k_max=55, int_jitter=.15):
    """Prune each active scan on device. Keep WS37's I and log I channels in sync."""
    if not (0 <= inst_drop_prob <= 1 and 0 <= peak_drop_prob <= 1):
        raise ValueError("Drop probabilities must be in [0, 1]")
    check_sparse(sparse_peak_prob, sparse_k_min, sparse_k_max, int_jitter)
    result = dict(batch)
    peaks = batch["peaks"]
    intensity = peaks[..., 3]
    active = intensity > 0
    scans = active.any(-1)
    if "scan_mask" in batch:
        scans = scans & batch["scan_mask"].bool()
    if inst_drop_prob and "inst_id" in batch:
        ids = batch["inst_id"]
        swap = scans & (torch.rand(ids.shape, device=ids.device) < inst_drop_prob)
        if "synthetic" in batch:
            swap &= ~batch["synthetic"][:, None]
        result["inst_id"] = torch.where(swap, torch.randint_like(ids, 1, 4), ids)
    if not active.shape[-1]:
        return result
    keep = active
    if sparse_peak_prob and sparse_k_min < active.shape[-1]:
        sparse = torch.rand(scans.shape, device=peaks.device) < sparse_peak_prob
        k = torch.randint(sparse_k_min, sparse_k_max + 1, scans.shape, device=peaks.device)
        order = torch.argsort(intensity, dim=-1, descending=True, stable=True)
        first_k = torch.arange(active.shape[-1], device=peaks.device) < k.unsqueeze(-1)
        top = torch.zeros_like(active).scatter_(-1, order, first_k)
        keep = keep & (~sparse.unsqueeze(-1) | top)
    if peak_drop_prob:
        keep = keep & (torch.rand(active.shape, device=peaks.device) >= peak_drop_prob)
        # The strongest peak always belongs to the top-k set. Restore it only on empty scans.
        rescue = scans & ~keep.any(-1)
        strongest = intensity.argmax(dim=-1, keepdim=True)
        keep |= torch.zeros_like(active).scatter_(-1, strongest, rescue.unsqueeze(-1))
    weights = intensity.float()
    if int_jitter:
        weights = weights * torch.empty_like(weights).uniform_(1 - int_jitter, 1 + int_jitter)
    weights = weights.clamp_min(torch.finfo(weights.dtype).tiny).masked_fill(~keep, 0.)
    weights /= weights.amax(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    updated = peaks.masked_fill(~keep.unsqueeze(-1), 0.)
    updated[..., 3] = weights
    if peaks.shape[-1] > 4:
        updated[..., 4] = torch.log1p(100 * weights) / math.log(101)
    result["peaks"] = torch.where(scans[..., None, None], updated, peaks)
    return result


def instrument_table(net):
    """Learn a scan offset only while training. ID zero is the neutral vector."""
    table = torch.nn.Embedding(8, net.cfg.d, padding_idx=0, device=next(net.parameters()).device)
    torch.nn.init.zeros_(table.weight)
    return table


def step_model(net, batch, opt, scaler, device, anchor, coefficient, instruments=None):
    if instruments is None:
        return polish.step_model(net, batch, opt, scaler, device, anchor, coefficient)
    if not net.training:
        raise ValueError("Instrument conditioning is training-only")

    def condition(_module, _inputs, out):
        return out + instruments(batch["inst_id"].long()).to(out.dtype)

    # WS37 adds continuous_ce to the scan metadata. This scoped hook adds
    # an independent term without changing CE, mode, adduct or ramp.
    with net.continuous_ce.register_forward_hook(condition):
        return polish.step_model(net, batch, opt, scaler, device, anchor, coefficient)


def file_name(fold, fmt):
    prefix = RUN if fmt == "fp32" else ws.RUN
    return f"{prefix}_fold{fold}_best_{fmt}.pt"


def receipt_name(fold):
    return f"{RUN}_fold{fold}_receipt.json"


def check_parent_meta(meta, fold, audit):
    source, metrics = meta["audit"], meta["dev_mrr25"]
    if (type(fold) is not int or fold not in FOLDS
            or any(type(m.get("fold")) is not int or m["fold"] != fold for m in (meta, source))
            or meta["fold_sha256"] != ws.FOLD_SHA or meta["pack_sha256"] != ws.INPUT_SHA):
        raise ValueError(f"Wrong parent fold or data SHA-256 for fold {fold}")
    if (set(metrics) != set(ws.DEV) or metrics[ws.DEV[0]] is not None
            or metrics[PANEL] != meta["score"] or not 0 <= meta["score"] <= 1
            or meta.get("selection_panel", PANEL) != PANEL):
        raise ValueError("Only C3 development scores are allowed")
    if not 0 <= source["synth_frac"] <= 1:
        raise ValueError("Invalid parent synthetic fraction")
    if source["synth_frac"] and (source.get("synth_overlap") != 0
                                or not re.fullmatch("[0-9a-f]{64}", source.get("manifest_sha256") or "")):
        raise ValueError(f"Invalid synthetic parent audit for fold {fold}")
    if audit is not None:
        # Mixed pretraining can have a different reserved dev roster from real polish.
        keys = ["mask_sha256", "protected_sha256", "hard_sha256"]
        if not source["synth_frac"] and not audit.get("manifest_sha256"):
            keys.extend(["dev_slate_keys_sha256", "denied_identity_count"])
        for key in keys:
            if key in audit and source.get(key) != audit[key]:
                raise ValueError(f"Parent {key} mismatch for fold {fold}")
    if meta.get("kind") in ("polish", "soup"):
        ancestor = meta["parent_meta"]
        if (ancestor["fold"] != fold or ancestor["audit"]["fold"] != fold
                or ancestor["pack_sha256"] != ws.INPUT_SHA or ancestor["fold_sha256"] != ws.FOLD_SHA
                or any(not re.fullmatch("[0-9a-f]{64}", meta.get(k) or "")
                       for k in ("parent_sha256", "fp32_state_sha256"))):
            raise ValueError(f"Parent lineage mismatch for fold {fold}")


def load_parent(directory, fold, device, audit=None, *, expected_sha256=None):
    """Prefer WS52's raw FP32 state, bound to the fold by its receipt or paired FP16."""
    directory = Path(directory)
    fp32 = directory / polish.file_name(fold, "fp32")
    fp16 = directory / polish.file_name(fold, "fp16")
    paths = [directory / polish.receipt_name(fold, soup) for soup in (False, True)]
    receipts = [p for p in paths if p.is_file()]
    if len(receipts) > 1:
        raise ValueError(f"Ambiguous WS52 receipts for fold {fold}")
    receipt = json.loads(receipts[0].read_text(encoding="utf8")) if receipts else None
    if not (fp32.is_file() or fp16.is_file()):
        raise FileNotFoundError(f"Missing FP32 and FP16 parents for fold {fold} in {directory}")
    hashes = {}
    for fmt, path in (("fp32", fp32), ("fp16", fp16)):
        if path.is_file():
            hashes[fmt] = ws.digest([path])
            if receipt:
                record = receipt["files"][fmt]
                if record["name"] != path.name or record["sha256"] != hashes[fmt]:
                    raise ValueError(f"Parent {fmt} file SHA-256 mismatch for fold {fold}")
    fmt = "fp32" if "fp32" in hashes else "fp16"
    if expected_sha256 is not None and hashes[fmt] != expected_sha256.lower():
        raise ValueError(f"Parent SHA-256 mismatch for fold {fold}")
    if fmt == "fp16" and not receipt and not expected_sha256:
        raise ValueError(f"Missing FP16 parent receipt. Supply --parent-sha256 {fold}=HASH")
    meta = None
    if receipt is not None:
        meta = {k: v for k, v in receipt.items() if k not in ("files", "parity")}
        if meta["kind"] not in ("polish", "soup"):
            raise ValueError("Expected a WS52 polish or soup receipt")
    if "fp16" in hashes:
        ck = torch.load(fp16, map_location="cpu", weights_only=True)
        polish.check_fp16(ck, fold, audit)
        if receipt is not None and (ck["meta"] != meta
                or state_sha256(ck["state_dict"]) != receipt["files"]["fp16"]["state_sha256"]):
            raise ValueError(f"Parent FP16 state or metadata disagrees with receipt for fold {fold}")
        meta = ck["meta"]
        state = ck["state_dict"]
    if meta is None:
        raise ValueError("Raw WS52 FP32 weights need a fold receipt or paired FP16 metadata")
    check_parent_meta(meta, fold, audit)
    if fmt == "fp32":
        state = torch.load(fp32, map_location="cpu", weights_only=True)
        if not all(torch.is_tensor(v) and v.dtype == torch.float32 and torch.isfinite(v).all()
                   for v in state.values()):
            raise ValueError("Invalid FP32 parent weights")
        digest = state_sha256(state)
        if (digest != meta.get("fp32_state_sha256") or
                (receipt is not None and digest != receipt["files"]["fp32"]["state_sha256"])):
            raise ValueError(f"Parent FP32 state SHA-256 mismatch for fold {fold}")
        if "fp16" in hashes and (state.keys() != ck["state_dict"].keys() or any(
                not torch.equal(w.half(), ck["state_dict"][key]) for key, w in state.items())):
            raise ValueError("FP32 parent does not round to the paired FP16 checkpoint")
    net = ws.IsoCrossXXLNet(ws.XXLConfig())
    net.load_state_dict(state, strict=True)
    print(json.dumps(dict(fold=fold, parent_sha256=hashes[fmt], parent_format=fmt)), flush=True)
    return net.to(device).eval(), dict(sha256=hashes[fmt], meta=meta, format=fmt)


def cosine(x, y):
    if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Nonfinite or inconsistent parity tensors")
    x, y = x.flatten().double(), y.flatten().double()
    den = x.norm() * y.norm()
    return float((x.dot(y) / den).clamp(-1., 1.)) if den else float(torch.equal(x, y))


@torch.no_grad()
def save_pair(net, meta, stage, probe):
    """Enforce WS58's matrix gate as well as WS37's three logit comparisons."""
    fold = meta["fold"]
    device = next(net.parameters()).device
    probe = ws.move(probe, device)
    valid = probe["valid"]
    if not valid.any():
        raise ValueError("No valid candidates in parity probe")
    fp16, q8 = (stage / file_name(fold, fmt) for fmt in ("fp16", "q8"))
    original = net(probe)[valid]
    torch.save(ws.checkpoint(net, meta), fp16)
    reference = ws.load_model(fp16, device, fold)(probe)[valid]
    floats = torch.load(fp16, map_location="cpu", weights_only=True)["state_dict"]
    for group in (0, 32, 8):
        torch.save(ws.checkpoint(net, meta, True, group), q8)
        packed = torch.load(q8, map_location="cpu", weights_only=True)
        runtime.validate_checkpoint(packed, fold, synthetic=True)
        matrices = {}
        for key, value in floats.items():
            weight = packed["state_dict"][key]
            if value.ndim == 2:
                matrices[key] = cosine(value, runtime.decode_weight(weight))
            elif not torch.equal(weight, value):
                raise ValueError(f"Q8 changed unquantized weight {key}")
        quantized = runtime.load_model(q8, device, fold)(probe)[valid]
        checks = dict(q8_cosine=cosine(reference, quantized), q8_vs_fp32=cosine(original, quantized),
                      fp16_vs_fp32=cosine(original, reference), min_cos=min(matrices.values()))
        if min(checks.values()) >= MIN_COS:
            return dict(checks, q8_group_size=group or "row", probe_logits=original.numel(),
                        fold=fold, worst_factor=min(matrices, key=matrices.get))
        print(f"fold={fold} rejected group={group or 'row'} {checks}", flush=True)
    raise ValueError(f"Fold {fold} failed checkpoint parity at group 8: {checks}")


def export_best(net, meta, out_dir, probe):
    """Publish only a validated FP32 sidecar, FP16 reference, Q8 reader and receipt."""
    fold = meta["fold"]
    out_dir = Path(out_dir)
    artifacts = [file_name(fold, fmt) for fmt in ("fp32", "fp16", "q8")] + [receipt_name(fold)]
    for name in artifacts:
        if (out_dir / name).exists() or (out_dir / name).is_symlink():
            raise FileExistsError(f"Use a fresh --out-dir, found {out_dir / name}")
    state = snapshot(net)
    meta = dict(meta, fp32_state_sha256=state_sha256(state))
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temp:
        # The runtime infers the synthetic slot from the containing folder.
        stage = Path(temp) / runtime.SYNTH_RUN
        stage.mkdir()
        was_training = net.training
        try:
            with torch.random.fork_rng(devices=[]):
                parity = save_pair(net.eval(), meta, stage, probe)
        finally:
            net.train(was_training)
        torch.save(state, stage / file_name(fold, "fp32"))
        files = {}
        for fmt in ("fp32", "fp16", "q8"):
            path = stage / file_name(fold, fmt)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            sha = state_sha256(saved if fmt == "fp32" else saved["state_dict"])
            if fmt == "fp32" and sha != meta["fp32_state_sha256"]:
                raise ValueError("FP32 sidecar failed reload")
            files[fmt] = dict(name=path.name, bytes=path.stat().st_size,
                              sha256=ws.digest([path]), state_sha256=sha)
        receipt = dict(meta, files=files, parity=parity)
        name = receipt_name(fold)
        (stage / name).write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                  encoding="utf8")
        for artifact in artifacts:
            (stage / artifact).replace(out_dir / artifact)
    print(f"saved {out_dir / name} {parity}", flush=True)
    return receipt


def export_soup(parent, polished, receipt, dev, device, out_dir, alpha):
    net = ws.IsoCrossXXLNet(ws.XXLConfig())
    net.load_state_dict(blend_states(polished, parent, alpha), strict=True)
    score = validate(net.to(device).eval(), dev, device)
    meta = {k: v for k, v in receipt.items() if k not in ("files", "parity", "fp32_state_sha256")}
    meta.update(kind="soup", soup_alpha=alpha, polished_score=receipt["score"],
                polished_improved=receipt["improved"], improved=score > receipt["step0_score"],
                polished_fp32_state_sha256=receipt["fp32_state_sha256"],
                polished_sha256=receipt["files"]["fp16"]["sha256"],
                score=score, dev_mrr25={ws.DEV[0]: None, PANEL: score})
    return export_best(net, meta, out_dir, dev[PANEL][0])


def make_stream(idx, fold, args):
    return TrainingSlates(idx, fold, args.seed, args.synth_frac, args.slate_k, args.mass_distractor_frac)


def train_fold(idx, fold, dev, device, args):
    net, parent = load_parent(args.init_dir, fold, device, idx.audit,
                              expected_sha256=args.parent_sha256.get(fold))
    seed = args.seed + fold
    torch.manual_seed(seed)
    stream = make_stream(idx, fold, args)
    augmentation = augmentation_args(args)
    audit_slates(stream, augmentation)
    loader = DataLoader(stream, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=ws.collate, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0, prefetch_factor=1 if args.workers else None)
    parent_state = snapshot(net)
    anchor = make_anchor(net)
    baseline = validate(net, dev, device)
    print(f"fold={fold} step0_score={baseline:.10f}", flush=True)
    best, best_score, best_epoch = parent_state, baseline, 0
    instruments = instrument_table(net)
    opt = torch.optim.AdamW([*net.parameters(), *instruments.parameters()], lr=args.lr, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not ws.native_bf16(device))
    it = iter(loader)
    total = args.steps_per_epoch * args.epochs
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        started = time.perf_counter()
        losses = torch.zeros((), device=device)
        synthetic = 0
        for j in range(1, args.steps_per_epoch + 1):
            step = (epoch - 1) * args.steps_per_epoch + j
            lr = learning_rate(step, total, args.lr, args.warmup_steps)
            for group in opt.param_groups:
                group["lr"] = lr
            batch = next(it)
            synthetic += int(batch["synthetic"].sum())
            if step == 1:
                with torch.no_grad():
                    before = float(parent_l2(net, anchor))
                if before != 0.:
                    raise ValueError(f"Nonzero initial drift: {before}")
            batch = augment_batch(ws.move(batch, device), **augmentation)
            losses += step_model(net, batch, opt, scaler, device, anchor, args.parent_l2, instruments)
            if step == 1:
                with torch.no_grad():
                    after = float(parent_l2(net, anchor))
                if not math.isfinite(after) or after <= 0.:
                    raise FloatingPointError(f"Expected positive finite drift after AdamW step 1, got {after}")
                print(f"fold={fold} parent_l2_step0={before} parent_l2_step1={after}", flush=True)
            if j % args.log_every == 0 or j == args.steps_per_epoch:
                avg_loss = float(losses) / j
                if not math.isfinite(avg_loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                rate = j / (time.perf_counter() - started)
                print(f"fold={fold} step={step}/{total} loss={avg_loss:.6f} lr={lr:.6g} "
                      f"steps/s={rate:.3f}", flush=True)
        score = validate(net, dev, device)
        history.append(dict(epoch=epoch, score=score, mean_loss=avg_loss, lr=lr, synthetic_slates=synthetic,
                            real_slates=args.steps_per_epoch * args.batch_size - synthetic))
        if score > best_score:
            best, best_score, best_epoch = snapshot(net), score, epoch
        print(f"fold={fold} epoch={epoch} {PANEL}={score:.10f} best_epoch={best_epoch}", flush=True)

    del it, loader, opt
    if not best_epoch and not args.save_if_no_improve:
        print(f"fold={fold} no strict improvement, no files written", flush=True)
        return None
    # Restore the actual winner, even if the last epoch fell below it.
    net.load_state_dict(best, strict=True)
    meta = dict(kind="polish", fold=fold, epoch=best_epoch, best_epoch=best_epoch,
                step=best_epoch * args.steps_per_epoch, seed=seed, improved=best_epoch > 0,
                score=best_score, step0_score=baseline, selection_panel=PANEL,
                dev_mrr25={ws.DEV[0]: None, PANEL: best_score}, history=history,
                fold_sha256=ws.FOLD_SHA, pack_sha256=ws.INPUT_SHA, audit=stream.audit,
                parent_sha256=parent["sha256"], parent_meta=parent["meta"], parent_format=parent["format"],
                slate_k=args.slate_k, mass_distractor_frac=args.mass_distractor_frac,
                **augmentation, instrument_conditioning="train_only", log_intensity_jitter_std=.09,
                parent_l2=args.parent_l2, parent_l2_step0=before, parent_l2_step1=after,
                epochs=args.epochs, steps_per_epoch=args.steps_per_epoch, batch_size=args.batch_size,
                lr=args.lr, warmup_steps=args.warmup_steps, workers=args.workers,
                synth_dir=str(args.synth_dir.resolve()) if args.synth_frac else None)
    receipt = export_best(net, meta, args.out_dir, dev[PANEL][0])
    if args.soup_alpha is not None:
        export_soup(parent_state, best, receipt, dev, device,
                    args.out_dir / f"soup_{args.soup_alpha:g}", args.soup_alpha)
    return receipt


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--benchmark", action="store_true", help="Run WS37's generated-input timing test")
    modes.add_argument("--audit-only", action="store_true", help="Check selected parents and slates on CPU")
    ap.add_argument("--base", type=Path, default=ws.BASE)
    ap.add_argument("--pack-dir", type=Path)
    ap.add_argument("--index-dir", type=Path)
    ap.add_argument("--init-dir", type=Path, help="WS52 FP32 with receipt or WS37/WS52 FP16")
    ap.add_argument("--parent-sha256", action="append", default=[], metavar="FOLD=HASH",
                    help="Pin a parent's SHA-256. Required for standalone FP16 without a receipt.")
    ap.add_argument("--out-dir", type=Path, help="New directory. Default BASE/runs/ws64_v215_isocross_sparse")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--folds", type=polish.parse_folds, default=FOLDS)
    ap.add_argument("--slate-k", type=int, default=80, help="Total candidates including the positive (2-80)")
    ap.add_argument("--mass-distractor-frac", type=polish.alpha_value, default=.25,
                    help="Fraction of negatives drawn from nearest other formulas")
    ap.add_argument("--inst-drop-prob", type=polish.alpha_value, default=.5,
                    help="Replace measured scan IDs with uniform IDs 1..3 during training")
    ap.add_argument("--peak-drop-prob", type=polish.alpha_value, default=.05)
    ap.add_argument("--sparse-peak-prob", type=float, default=.5)
    ap.add_argument("--sparse-k-min", type=int, default=10)
    ap.add_argument("--sparse-k-max", type=int, default=55)
    ap.add_argument("--int-jitter", type=float, default=.15)
    ap.add_argument("--synth-frac", type=float, default=0.)
    ap.add_argument("--synth-dir", type=Path)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps-per-epoch", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--parent-l2", type=float, default=1.e-3)
    ap.add_argument("--workers", type=int, default=12 if os.name != "nt" else 0)
    ap.add_argument("--seed", type=int, default=1963)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--iters", type=int, default=30, help="WS37 benchmark repetitions")
    ap.add_argument("--save-if-no-improve", action=argparse.BooleanOptionalAction, default=True,
                    help="Keep the exact parent if no epoch beats its C3 score")
    ap.add_argument("--soup-alpha", type=polish.alpha_value, default=.5,
                    help="Also export this fraction of the FP32 winner")
    args = ap.parse_args(argv)
    args.parent_sha256 = parse_parent_hashes(ap, args.parent_sha256)
    args.out_dir = args.out_dir or args.base / "runs/ws64_v215_isocross_sparse"
    try:
        check_sparse(args.sparse_peak_prob, args.sparse_k_min, args.sparse_k_max, args.int_jitter)
    except ValueError as exc:
        ap.error(str(exc))
    if not 2 <= args.slate_k <= 80:
        ap.error("--slate-k must be between 2 and 80")
    if not args.benchmark and args.init_dir is None:
        ap.error("--init-dir is required unless --benchmark is set")
    if not 0 <= args.synth_frac <= 1 or (args.synth_frac and not args.synth_dir):
        ap.error("Use --synth-frac in [0,1] and supply --synth-dir for a nonzero fraction")
    if (min(args.epochs, args.steps_per_epoch, args.batch_size, args.iters, args.log_every) < 1
            or min(args.warmup_steps, args.workers, args.seed) < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.parent_l2) or args.parent_l2 < 0):
        ap.error("Invalid training or timing settings")
    if not args.benchmark:
        out = args.out_dir.resolve()
        if args.init_dir.resolve() in (out, *out.parents):
            ap.error("Output would overwrite the parent directory")
        if not args.audit_only and (args.out_dir.exists() or args.out_dir.is_symlink()):
            ap.error("--out-dir must be fresh and must not exist")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = init_device("cpu" if args.audit_only else args.device)
    if args.benchmark:
        return ws.benchmark(device, args)
    idx, dev = load_data(args.base, pack_dir=args.pack_dir, index_dir=args.index_dir,
                         synth_dir=args.synth_dir, synth_frac=args.synth_frac)
    for key, expected in runtime.RELEASE_AUDIT.items():
        if key == "synth_frac" or (args.synth_frac and key == "dev_slate_keys_sha256"):
            continue
        if idx.audit.get(key) != expected:
            raise ValueError(f"Data does not match WS58 release audit {key}")
    print("Instrument IDs condition training only. C3 and WS58 use the original WS37 model.", flush=True)
    if args.audit_only:
        source = None
        for fold in args.folds:
            net, parent = load_parent(args.init_dir, fold, device, idx.audit,
                                      expected_sha256=args.parent_sha256.get(fold))
            del net
            lineage = tuple(parent["meta"]["audit"].get(k) for k in
                            ("synth_frac", "manifest_sha256", "dev_slate_keys_sha256"))
            if source is not None and lineage != source:
                raise ValueError(f"Inconsistent WS37 parent audits for fold {fold}")
            source = lineage
            audit_slates(make_stream(idx, fold, args), augmentation_args(args))
        print(json.dumps(dict(status="PASS", device=str(device), folds=args.folds,
                              pack_sha256=ws.INPUT_SHA, fold_sha256=ws.FOLD_SHA,
                              dev_sha256=pack.DEV_SHA[1], eligible_denied_overlap=0)), flush=True)
        return
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for fold in args.folds:
        train_fold(idx, fold, dev, device, args)
        if device.type == "cuda":
            print(f"fold={fold} peak_cuda_bytes={torch.cuda.max_memory_allocated(device)}", flush=True)


if __name__ == "__main__":
    main()
