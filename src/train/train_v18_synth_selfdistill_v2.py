#!/usr/bin/env python3
"""Train v18 joint P2S/S2P LoRA on the clean workstation pack.

Run --stage gen first. --stage hard16 requires its matching fold checkpoint.
Both stages select on A1-disjoint NP and C3 development MRR@25 only. The
generation stage defaults to one traversal of the shuffled synthetic corpus
per fold. A positive --steps-per-fold sets an explicit budget instead.

For two GPUs run separate processes with CUDA_VISIBLE_DEVICES=0 --folds 0,2,4
and CUDA_VISIBLE_DEVICES=1 --folds 1,3. Use the same --exclude-keys-csv files
as the generator. Fold summaries are independent, so writers never share one.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import math
import os
import pathlib
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rdmd
import torch
from torch import nn
from torch.nn import functional as F

import build_clean_synth_corpus as corpus

sys.modules.setdefault("pathlib._local", pathlib)
WEIGHTS = {
    "r316": "r316_weights/ckpt.pt",
    "long10": "v10_assets/v10_scheme1_weights/long10_3296k_fp32.pt",
    "long11": "s12_pm9/long11.pt",
    "npspec": "v10_assets/v10_scheme1_weights/npspec_2600k_fp32.pt",
    "t7": "r316_weights/teacher.pt",
}
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(base.weight.new_empty((rank, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(base.weight.new_zeros((base.out_features, rank), dtype=torch.float32))
        nn.init.normal_(self.lora_A, std=base.in_features ** -0.5)
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)
        return y


def inject(model, start, rank, alpha):
    model.requires_grad_(False)
    adapters, targets = [], set()
    if not 0 <= start < len(model.blocks):
        raise ValueError("Invalid first LoRA layer")
    for blk in model.blocks[start:]:
        mlp = ("mlp.0", "mlp.2") if isinstance(getattr(blk, "mlp", None), nn.Sequential) else ("gate", "out")
        for name in ("qkv", "proj", *mlp):
            module = blk.get_submodule(name)
            if not isinstance(module, nn.Linear):
                raise TypeError(f"Unexpected projection {name}")
            adapter = LoRALinear(module, rank, alpha)
            container, _, attr = name.rpartition(".")
            setattr(blk.get_submodule(container), attr, adapter)
            adapters.append(adapter)
            targets.add(name)
    return adapters, dict(r=rank, alpha=alpha, start_layer=start, targets=sorted(targets))


def select_devs(packs, sources, extra=(), dev_keys=None, *, blind_exclude_csv=()):
    """Keep blind identities out of the dev queries and their candidate slates."""
    blind = sources[corpus.PANELS[2]].copy()
    for path in extra:
        # The combined truth file includes dev cohorts. Training still excludes all of it.
        if Path(path).parts[-2:] == ("clean_holdout_v2", "truth_all.csv"):
            continue
        blind.update(sources[str(path)])
    for path in blind_exclude_csv:
        if str(path) not in sources:
            raise ValueError(f"--blind-exclude-csv must name an audited source: {path}")
        blind.update(sources[str(path)])
    for name, keys in sources.items():
        if Path(name).parent.name.lower().startswith("a1_"):
            blind.update(keys)
    devs = {}
    def keys_for(s):
        smi = (s.decode() if isinstance(s, bytes) else str(s)).strip()
        return dev_keys[smi] if dev_keys is not None else corpus.smiles_keys(smi)

    for panel in corpus.PANELS[:2]:
        items = packs[panel]
        kept, removed = [], 0
        for item in items:
            labels = np.asarray(item["cand_is_truth"])
            if labels.shape != (len(item["cand_smis"]),) or not np.any(labels > 0):
                raise ValueError(f"{panel} has no identifiable positive")
            ids = set()
            for k, v in item.items():
                if corpus.key_field(k) and not k.lower().startswith("cand"):
                    ids.update(corpus.key14(x) for x in corpus.field_values(v))
            if not ids.isdisjoint(blind):
                continue
            mask = np.asarray([blind.isdisjoint(keys_for(s)) for s in item["cand_smis"]])
            if not mask[labels > 0].all() or mask.sum() < 2:
                continue
            removed += int((~mask).sum())
            kept.append(dict(specs=item["specs"], cand_smis=np.asarray(item["cand_smis"])[mask],
                             cand_is_truth=labels[mask]))
        print(f"{panel} total={len(items)} excluded={len(items)-len(kept)} "
              f"removed_decoys={removed} usable={len(kept)}", flush=True)
        if not kept:
            raise ValueError(f"No A1-disjoint validation queries in {panel}")
        devs[panel] = kept
    return devs


class RealPack:
    def __init__(self, data, forbidden, cache, workers):
        self.tp = data / "clean_train_pack_v5"
        self.idx = data / "v14_index"
        self.keys, self.raw = corpus.load_pack_keys(self.tp)
        checked, quarantine, signature = corpus.verify_pack(self.tp, cache, workers, self.keys, self.raw)
        self.forbidden = forbidden.union(quarantine)
        self.clean = np.load(self.idx / "clean_train_mask.npy").astype(bool)
        for field in ("mol_fold_clean_v5", "mol_spec_indptr", "mol_exact_mass", "mol_np_flag",
                      "mol_smiles_bytes", "mol_smiles_ptr", "mol_formula_bytes", "mol_formula_ptr",
                      "spec_peak_indptr", "spec_prec_mz", "spec_mode", "spec_adduct_id", "spec_inst_id",
                      "spec_ce_ev", "peak_mz_q", "peak_it_q"):
            setattr(self, field, np.load(self.tp / f"{field}.npy", mmap_mode="r"))
        self.folds = self.mol_fold_clean_v5
        if self.clean.shape != self.folds.shape or len(self.folds) != len(self.keys):
            raise ValueError("Clean mask, fold and identity arrays must align")
        self.valid = checked & self.clean & (self.folds >= 0) & (self.folds < 5)
        self.valid &= self.mol_spec_indptr[1:] > self.mol_spec_indptr[:-1]
        self.id_digest = corpus.digest([signature, corpus.sha256(self.tp / "mol_fold_clean_v5.npy"),
                                        corpus.sha256(self.idx / "clean_train_mask.npy")])

    def string(self, name, i):
        start, end = getattr(self, f"mol_{name}_ptr")[i:i+2]
        return bytes(getattr(self, f"mol_{name}_bytes")[start:end]).decode()

    def split(self, fold):
        blocked = self.forbidden.copy()
        for i in np.flatnonzero(~self.valid | (self.folds == fold)):
            blocked.update((self.keys[i], self.raw[i]))
        allowed = np.fromiter((k not in blocked and r not in blocked for k, r in zip(self.keys, self.raw)), bool)
        ids = np.flatnonzero(self.valid & (self.folds != fold) & allowed)
        if not len(ids):
            raise ValueError("No measured training molecules left")
        print(f"fold={fold} clean_other_folds={int((self.valid & (self.folds!=fold)).sum())} "
              f"real_after_purge={len(ids)} blocked_keys={len(blocked)}", flush=True)
        return ids, blocked

    def specs(self, i, rng):
        start, end = self.mol_spec_indptr[i:i+2]
        out = []
        for j in rng.permutation(np.arange(start, end)):
            a, b = self.spec_peak_indptr[j:j+2]
            if a == b or self.spec_adduct_id[j] in {8, 9, 17, 21}:
                continue
            out.append(dict(adduct_id=self.spec_adduct_id[j], mode=self.spec_mode[j],
                            inst_id=self.spec_inst_id[j], ce_ev=self.spec_ce_ev[j],
                            prec_mz=self.spec_prec_mz[j], mz=self.peak_mz_q[a:b].astype(float) * 1e-4,
                            it=self.peak_it_q[a:b].astype(float)))
            if len(out) == 3:
                break
        return out


class SyntheticPack:
    """Load only committed parts. Keep all six spectra contiguous per molecule."""
    def __init__(self, directory, forbidden, audit_id):
        manifest = json.loads((directory / "manifest.json").read_text())
        if (manifest["schema"] != corpus.SCHEMA or manifest["audit"]["audit_id"] != audit_id
                or manifest["audit"]["counts"]["remaining_forbidden_keys"] != 0
                or manifest["conditions"] != [list(c) for c in corpus.CONDITIONS]):
            raise ValueError("Corpus provenance or conditions changed. Rebuild with the same exclusion files.")
        self.run_id = manifest["run_id"]
        self.parts = []
        seen = set()
        offsets = [0]
        for part in manifest["parts"]:
            path = directory / part["path"]
            if path.parent != directory or corpus.sha256(path) != part["sha256"]:
                raise ValueError("Invalid corpus shard or checksum")
            with np.load(path, allow_pickle=False) as z:
                n = part["n_mols"]
                if (z["key"].shape != (n,) or z["raw"].shape != (n,) or z["smiles"].shape != (n,)
                        or z["mass"].shape != (n,) or not np.all((z["mass"] >= 150) & (z["mass"] <= 1100))):
                    raise ValueError("Invalid molecule metadata")
                for k, raw in zip(z["key"], z["raw"]):
                    pair = {corpus.key14(k), corpus.key14(raw)}
                    if not seen.isdisjoint(pair) or not forbidden.isdisjoint(pair):
                        raise ValueError("Duplicate, real-pack or excluded identity in synthetic shard")
                    seen.update(pair)
                chunk = {k: z[k] for k in ("smiles", "mass", "length", "mz", "intensity")}
                if (chunk["length"].shape != (n, 6) or not np.all((chunk["length"] > 0) & (chunk["length"] <= 48))
                        or any(chunk[k].shape != (n, 6, 48) or not np.isfinite(chunk[k]).all()
                               for k in ("mz", "intensity"))):
                    raise ValueError("Invalid synthetic peak array")
                self.parts.append(chunk)
                offsets.append(offsets[-1] + n)
        self.offsets = np.asarray(offsets)
        self.n = offsets[-1]
        if self.n < 1 or self.n != manifest["n_mols"] or self.n * 6 != manifest["n_spectra"]:
            raise ValueError("Incomplete synthetic manifest")
        print(f"verified_synthetic={self.n} real_or_forbidden_overlap=0", flush=True)

    def example(self, i, rng):
        pi = self.offsets.searchsorted(i, side="right") - 1
        j = i - self.offsets[pi]
        x = self.parts[pi]
        specs = []
        for k in rng.permutation(6)[:3]:
            _, ce = corpus.CONDITIONS[k]
            n = x["length"][j, k]
            pos = k < 3
            specs.append(dict(adduct_id=0 if pos else 10, mode=int(pos), inst_id=0, ce_ev=ce,
                              prec_mz=x["mass"][j] + (1 if pos else -1) * 1.00727645209,
                              mz=x["mz"][j, k, :n], it=x["intensity"][j, k, :n]))
        return x["smiles"][j].decode(), specs


class RowEncoder:
    """Translate pack acquisitions into the backbone's native training rows."""

    def __init__(self, arch, state, vocab, max_seq):
        from casmi import joint_rows, spectrum_likelihood as sl, tokens2
        from fiora_os_v1_pure_torch import PACK_ADDUCT_ID_TO_STR

        self.sl, self.t2, self.order = sl, tokens2, joint_rows.acquisition_order
        self.multi = arch == "r316"
        self.pad = tokens2.PAD if self.multi else sl.PAD
        self.token_mask = sl.TOKEN_MASK
        cfg, args = state["config"], state.get("args") or {}
        self.max_seq = min(max_seq, int(cfg.get("context") or max_seq))
        self.fine, self.notes = bool(cfg.get("fine")), bool(cfg.get("notes"))
        self.max_peaks = int(args.get("max_peaks", sl.MAX_PEAKS))
        self.floor = float(args.get("floor", sl.FLOOR))
        ids = {name: i for i, name in enumerate(vocab["adducts"])}
        self.adducts = {i: (name, ids.get(name, ids.get("OTHER", 0)))
                        for i, name in PACK_ADDUCT_ID_TO_STR.items() if i not in {8, 9, 17, 21}}
        self.instruments = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 6}

    @lru_cache(maxsize=350000)
    def text(self, smi):
        if isinstance(smi, bytes):
            smi = smi.decode("utf-8")
        txt = self.sl.structure_text(smi, "smiles:formula") if smi else None
        if not txt:
            return None
        if self.multi:
            if self.t2.structure_tokens(txt) is None:
                return None
        else:
            tok = self.sl.structure_tokens(txt, self.fine)
            if not tok or len(tok) > self.sl.MAX_STRUCTURE:
                return None
        mass = self.sl.neutral_mass_of(txt)
        return (txt, float(mass)) if mass and math.isfinite(mass) else None

    def _prepare(self, specs, polar=False):
        valid = []
        for sp in specs:
            aid = int(sp["adduct_id"])
            if aid not in self.adducts or not len(sp["mz"]):
                continue
            name, ad = self.adducts[aid]
            inst = self.instruments.get(int(sp.get("inst_id", 0)), 0)
            pmz, ce = float(sp["prec_mz"]), float(sp.get("ce_ev", -1))
            ce = ce if math.isfinite(ce) else -1.0
            measured = self.sl.measured_mass(pmz, name)
            if measured is None or not math.isfinite(measured):
                continue
            mz, it = np.asarray(sp["mz"], np.float64), np.asarray(sp["it"], np.float64)
            if self.multi:
                mode = 1 if int(sp["mode"]) == 1 else 2
                block = self.t2.acquisition(pmz, ad, inst, ce, mode, name, mz, it)
                if block is None:
                    continue
            else:
                # P2S may see parent isotope notes. S2P can only see child notes.
                notes = self.sl.isotope_notes(mz, it) if self.notes else (None,)
                peaks = [self.sl.peak_tokens(mz, it, max_peaks=self.max_peaks, floor=self.floor,
                                             fine=self.fine, notes=note) for note in notes]
                if not peaks[0]:
                    continue
                block = ((pmz, ad, inst, ce, mz, it), peaks)
            valid.append((name, ce, measured, block))
            if not polar and len(valid) >= (3 if self.multi else 1):
                break
        if polar and valid:
            k = min(len(valid), 3 if self.multi else 4)
            idx = self.order([v[0] for v in valid], [v[1] for v in valid], "polar", k)
            valid = [valid[i] for i in idx[:k]]
        return valid

    def _encode(self, cand, acqs, p2s):
        txt, mass = cand
        _, _, mm, block = acqs[0]
        if self.multi:
            if p2s:
                measured = float(np.median([a[2] for a in acqs])) if len(acqs) > 1 else mm
                return self.t2.p2s_row(txt, [a[3] for a in acqs], measured=measured)
            return self.t2.s2p_row(txt, block, mass=mass)
        params, peaks = block
        encode = self.sl.encode3 if p2s else self.sl.encode2
        return encode(txt, mm if p2s else mass, *params, max_peaks=self.max_peaks,
                      floor=self.floor, fine=self.fine, notes=self.notes,
                      peaks=peaks[0 if p2s else -1])

    def rows(self, cands, specs, p2s):
        acqs = self._prepare(specs)
        if not acqs or not cands or any(c is None for c in cands):
            return None
        # Shorten the prompt for the entire slate together, never for one isomer.
        for k in range(len(acqs) if self.multi and p2s else 1, 0, -1):
            rows = [self._encode(c, acqs[:k], p2s) for c in cands]
            if all(r is not None and len(r[0]) <= self.max_seq for r in rows):
                return rows
        return None

    def validation_items(self, items):
        for item in items:
            ys = np.asarray(item["cand_is_truth"])
            cands = [self.text(s) for s in item["cand_smis"]]
            if ys.shape != (len(cands),):
                raise ValueError("Validation labels and candidates do not align")
            acqs = self._prepare(item["specs"], polar=True)
            groups = [[[], []] for _ in cands]
            for side in (0, 1):
                if self.multi and side == 0 and acqs:
                    # Use a common P2S prompt for every candidate that can fit.
                    views = [acqs]
                    while len(views[0]) > 1 and any(
                        (r := self._encode(c, views[0], True)) is None or len(r[0]) > self.max_seq
                        for c in cands if c is not None
                    ):
                        views[0] = views[0][:-1]
                else:
                    views = [[a] for a in acqs]
                for i, cand in enumerate(cands):
                    if cand is None:
                        continue
                    rows = [self._encode(cand, view, side == 0) for view in views]
                    if all(r is not None and len(r[0]) <= self.max_seq for r in rows):
                        groups[i][side] = rows
            yield ys, groups



def tanimoto(query, matrix):
    """Exact packed fp_clean_v1 Tanimoto. Call on bounded candidate blocks."""
    inter = POPCOUNT[np.bitwise_and(query, matrix)].sum(axis=1, dtype=np.int32)
    union = POPCOUNT[np.bitwise_or(query, matrix)].sum(axis=1, dtype=np.int32)
    return inter / np.maximum(union, 1)


@lru_cache(maxsize=250000)
def chemistry(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None or "." in smi or Chem.GetFormalCharge(m):
        return None
    return (rdmd.CalcMolFormula(m), *corpus.identities(m))


class HardIsomers:
    """Rank the entire same-formula public and measured pool before selecting 15 negatives."""
    def __init__(self, real):
        self.real = real
        self.train_fp = np.load(real.tp / "mol_fp_clean_v1_packed.npy", mmap_mode="r")
        self.pub_fp = np.load(real.idx / "pub_fp_clean_v1_packed.npy", mmap_mode="r")
        self.pub_keys = np.load(real.idx / "pub_v13_key.npy", mmap_mode="r")
        with (real.idx / "pub_smiles_and_formula_map.pkl").open("rb") as f:
            public = pickle.load(f)
        self.pub_smis, self.pub_map = public["pub_smis"], public["fm_to_pub"]
        with (real.idx / "train_formula_map.pkl").open("rb") as f:
            self.train_map = pickle.load(f)
        if (len(self.pub_keys) != len(self.pub_fp) or len(self.train_fp) != len(real.keys)
                or self.train_fp.shape[1:] != self.pub_fp.shape[1:]):
            raise ValueError("Isomer fingerprints and index lengths do not align")

    def slate(self, i, target, blocked, encoder):
        fm = self.real.string("formula", i)
        pools = (self.pub_map.get(fm, ()), self.train_map.get(fm, ()))
        if sum(map(len, pools)) < 15:
            return None
        query = self.train_fp[i]
        ranked = []
        for public, ids, matrix in ((True, pools[0], self.pub_fp), (False, pools[1], self.train_fp)):
            for lo in range(0, len(ids), 1024):
                idx = np.asarray(ids[lo:lo+1024], dtype=np.int64)
                if idx.min() < 0 or idx.max() >= len(matrix):
                    raise ValueError("Invalid formula index")
                ranked.extend(zip(tanimoto(query, matrix[idx]), [public] * len(idx), idx.tolist()))
        ranked.sort(key=lambda r: -r[0])
        seen = {self.real.keys[i], self.real.raw[i]}
        texts, result = {target[0]}, [target]
        for _, public, j in ranked:
            key = corpus.key14(self.pub_keys[j]) if public else self.real.keys[j]
            if key in seen or key in blocked:
                continue
            smi = self.pub_smis[j] if public else self.real.string("smiles", j)
            if isinstance(smi, bytes):
                smi = smi.decode()
            info = chemistry(smi)
            if info is None or info[0] != fm:
                continue
            pair = {*info[1:], key}
            if not pair.isdisjoint(seen) or not pair.isdisjoint(blocked):
                continue
            cand = encoder.text(smi)
            if cand is None or cand[0] in texts:
                continue
            seen.update(pair)
            texts.add(cand[0])
            result.append(cand)
            if len(result) == 16:
                return result
        return None


class Sampler:
    def __init__(self, real, synth, hard, fold, encoder, rng):
        self.real, self.synth, self.hard = real, synth, hard
        self.encoder, self.rng = encoder, rng
        self.ids, self.blocked = real.split(fold)
        weights = (1 + (real.mol_np_flag[self.ids] > 0).astype(float)) * (
            1 + 0.5 * (real.mol_exact_mass[self.ids] >= 400))
        self.cdf = weights.cumsum()
        self.order, self.cursor = [], 0
        self.unique_synth = set()
        self.failed = set()

    def draw(self, n, synthetic):
        """Draw paired directions on exactly the same positive molecules."""
        p_rows, s_rows = [], []
        for _ in range(max(n * 100, 500)):
            if synthetic:
                if self.cursor == len(self.order):
                    self.order, self.cursor = self.rng.permutation(self.synth.n), 0
                i = int(self.order[self.cursor])
                self.cursor += 1
                smi, specs = self.synth.example(i, self.rng)
                candidates = [self.encoder.text(smi)]
            else:
                i = int(self.ids[self.cdf.searchsorted(self.rng.random() * self.cdf[-1])])
                if i in self.failed:
                    continue
                smi = self.real.string("smiles", i)
                truth = self.encoder.text(smi)
                if not truth:
                    self.failed.add(i)
                    continue
                candidates = [truth]
                if self.hard:
                    info = chemistry(smi)
                    if not info or info[0] != self.real.string("formula", i):
                        self.failed.add(i)
                        continue
                    candidates = self.hard.slate(i, truth, self.blocked, self.encoder)
                    if not candidates:
                        self.failed.add(i)
                        continue
                specs = self.real.specs(i, self.rng)
            p = self.encoder.rows(candidates, specs, True)
            s = self.encoder.rows(candidates, specs, False)
            if not p or not s:
                continue
            p_rows.extend(p)
            s_rows.extend(s)
            if synthetic:
                self.unique_synth.add(i)
            if len(p_rows) == n * (16 if self.hard else 1):
                return p_rows, s_rows
        raise RuntimeError("Cannot draw enough complete training examples. Check formula pools, folds and tokenizer.")

    def batches(self, steps, n):
        """Overlap CPU isomer mining and tokenization with GPU work. One thread owns the RNG."""
        def make_batch():
            sources = [self.draw(n, False)]
            if self.synth is not None:
                sources.append(self.draw(n, True))
            return sources, len(self.unique_synth)

        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(make_batch)
            for step in range(1, steps + 1):
                batches, unique = pending.result()
                if step < steps:
                    pending = worker.submit(make_batch)
                yield step, batches, unique


def logits_for(model, rows, encoder, device):
    """Use the native forward for roles, teacher states, full input attention and isotope notes."""
    lens = np.array([len(r[0]) for r in rows])
    starts = np.array([int(r[1]) for r in rows])
    if np.any((starts < 1) | (starts >= lens)):
        raise ValueError("Empty target sequence")
    arr = np.full((len(rows), int(lens.max())), encoder.pad, dtype=np.int64)
    for i, (seq, _) in enumerate(rows):
        arr[i, :len(seq)] = seq
    tokens = torch.from_numpy(arr).to(device)
    pos = torch.arange(1, arr.shape[1], device=device)
    mask = (pos >= torch.from_numpy(starts).to(device)[:, None]) & (pos < torch.from_numpy(lens).to(device)[:, None])
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(tokens[:, :-1])
    targets = tokens[:, 1:] & encoder.token_mask
    return logits, targets, mask


def scores(logits, targets, mask):
    nll = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction="none").view_as(mask)
    total = (nll * mask).sum(1)
    return -total, total / mask.sum(1)


def train_loss(model, adapters, rows, encoder, device, hard, anchor):
    ref = None
    if anchor:
        for ad in adapters:
            ad.enabled = False
        try:
            with torch.no_grad():
                base_logits, _, mask = logits_for(model, rows, encoder, device)
                ref = base_logits[mask].float().softmax(-1)
                del base_logits
        finally:
            for ad in adapters:
                ad.enabled = True
    logits, targets, mask = logits_for(model, rows, encoder, device)
    lp, nll = scores(logits, targets, mask)
    if hard:
        mat = lp.reshape(-1, 16)
        truth = torch.zeros(len(mat), device=device, dtype=torch.long)
        rank = F.cross_entropy(mat, truth)
        margin = F.relu(1.5 + mat[:, 1:].amax(1) - mat[:, 0]).mean()
        return rank + 0.25 * margin + 0.12 * nll[::16].mean()
    loss = nll.mean()
    if ref is not None:
        loss = loss + anchor * F.kl_div(logits[mask].float().log_softmax(-1), ref, reduction="batchmean")
    return loss


class Evaluation:
    """Cache tokenized dev rows once, matching the native per-direction acquisition rules."""
    def __init__(self, items, encoder):
        self.truth, self.groups, self.rows = [], [], []
        for truth, groups in encoder.validation_items(items):
            self.truth.append(truth)
            idx = []
            for sides in groups:
                offsets = []
                for views in sides:
                    offsets.append(slice(len(self.rows), len(self.rows) + len(views)))
                    self.rows.extend(views)
                idx.append(offsets)
            self.groups.append(idx)
        if not self.rows:
            raise ValueError("No encodable validation rows")
        self.order = sorted(range(len(self.rows)), key=lambda i: len(self.rows[i][0]))

    @torch.no_grad()
    def measure(self, model, encoder, device):
        model.eval()
        values = np.empty(len(self.rows), dtype=np.float64)
        lo = 0
        while lo < len(self.order):
            hi = lo + 1
            while hi < len(self.order) and (hi - lo + 1) * len(self.rows[self.order[hi]][0]) <= 16384:
                hi += 1
            ids = self.order[lo:hi]
            lp, _ = scores(*logits_for(model, [self.rows[i] for i in ids], encoder, device))
            values[ids] = lp.cpu().numpy()
            lo = hi
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite validation likelihood")
        reciprocal = []
        for y, offsets in zip(self.truth, self.groups):
            scored = [(j, values[p].mean(), values[s].mean()) for j, (p, s) in enumerate(offsets)
                      if p.stop > p.start and s.stop > s.start]
            if len(scored) < 2:
                reciprocal.append(0.0)
                continue
            ids, p, s = np.asarray(scored).T
            z = lambda x: (x - x.mean()) / max(x.std(), 1e-6)
            joint = z(p) + (0.7 if encoder.multi else 1.0) * z(s)
            hits = np.flatnonzero(y[ids.astype(int)[np.argsort(-joint, kind="stable")[:25]]] > 0)
            reciprocal.append(1.0 / (1 + int(hits[0])) if hits.size else 0.0)
        return float(np.mean(reciprocal))



def checkpoint_name(arch, stage, fold):
    return f"v18_synth_{arch}_{stage}_fold{fold}_best_fp16.pt"


def load_gen(path, model, config, expected):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (obj["config"] != config or obj["meta"]["stage"] != "gen"
            or any(obj["meta"].get(k) != v for k, v in expected.items())):
        raise ValueError("Gen checkpoint differs in fold, architecture, base, purge or training pack")
    weights = obj["lora_state"]
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != weights.keys():
        raise ValueError("Incomplete gen adapter state")
    with torch.no_grad():
        for name, param in trainable.items():
            val = weights[name]
            if val.shape != param.shape or val.dtype != torch.float16 or not torch.isfinite(val).all():
                raise ValueError(f"Invalid gen LoRA weight {name}")
            param.copy_(val)
    return obj["meta"]["corpus_id"]


def save_checkpoint(path, model, config, meta):
    state = {n: p.detach().half().cpu() for n, p in model.named_parameters() if p.requires_grad}
    if not state or not all(torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError("Nonfinite fp16 adapter state")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(lora_state=state, backbone=meta["arch"], config=config, meta=meta), tmp)
    tmp.replace(path)


def train_fold(args, fold, state, encoder, real, synth, hard, validation, audit_id, base_sha):
    t0 = time.perf_counter()
    device = torch.device(args.device)
    seed = args.seed + 137 * fold + int(hard is not None)
    torch.manual_seed(seed)
    sampler = Sampler(real, synth, hard, fold, encoder, np.random.default_rng(seed))
    # Build a fresh backbone and adapters for every fold. No carry-over from earlier folds.
    model = encoder.sl.build_model(**state["config"])
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    adapters, config = inject(model, args.start_layer, args.r, args.alpha)
    parent = None
    identity = dict(arch=args.arch, fold=fold, audit_id=audit_id, pack_id=real.id_digest, base_sha256=base_sha)
    if hard is not None:
        parent = args.gen_dir / checkpoint_name(args.arch, "gen", fold)
        corpus_id = load_gen(parent, model, config, identity)
    else:
        corpus_id = synth.run_id
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    b = args.batch_mols
    steps = args.steps_per_fold or (1000 if hard is not None else math.ceil(synth.n / b))
    warmup = min(60, max(1, steps // 10))
    eval_every = args.eval_every or max(1, math.ceil(steps / 4))
    best, best_meta = -math.inf, None
    path = args.out_dir / checkpoint_name(args.arch, args.stage, fold)
    provenance = dict(**identity, stage=args.stage, seed=seed, corpus_id=corpus_id, lr=args.lr,
                      parent_sha256=corpus.sha256(parent) if parent else None,
                      dev_sizes={k: len(v.truth) for k, v in validation.items()},
                      real_kl=args.real_kl if not hard else 0.0)
    print(f"{args.arch} {args.stage} fold={fold} trainable={sum(p.numel() for p in params):,} "
          f"steps={steps} mols_per_source={b} rank={args.r} alpha={args.alpha}", flush=True)
    # Disable dropout and stochastic feature masking for matched anchor passes.
    # eval() does not disable adapter gradients.
    model.eval()
    loss_sum, last_step, clock = 0., 0, time.perf_counter()
    for step, sources, unique in sampler.batches(steps, b):
        progress = max(0., (step - warmup) / max(1, steps - warmup))
        lr = args.lr * min(1., step / warmup) * (0.05 + 0.475 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        # Equal molecule counts and objective weights per source and direction.
        for source, directions in enumerate(sources):
            for batch in directions:
                stride = 16 if hard else 1
                micro = stride * args.micro_mols
                for offset in range(0, len(batch), micro):
                    rows = batch[offset:offset+micro]
                    loss = train_loss(model, adapters, rows, encoder, device, hard is not None,
                                      args.real_kl if source == 0 and not hard else 0.0)
                    scaled = loss * (len(rows) / len(batch)) / (2 * len(sources))
                    scaled.backward()
                    loss_sum = loss_sum + scaled.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        evaluate = step % eval_every == 0 or step == steps
        if step in (1, 10) or step % 100 == 0 or evaluate:
            value = float(loss_sum) / (step - last_step)
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite training loss")
            elapsed = time.perf_counter() - clock
            seconds = elapsed / (step - last_step)
            print(f"fold={fold} step={step}/{steps} loss={value:.5f} sec_per_step={seconds:.3f} "
                  f"train_ETA_min={seconds*(steps-step)/60:.1f} unique_synth={unique}", flush=True)
            loss_sum, last_step, clock = 0., step, time.perf_counter()
        if evaluate:
            metrics = {name: ev.measure(model, encoder, device) for name, ev in validation.items()}
            score = 0.60 * metrics[corpus.PANELS[0]] + 0.40 * metrics[corpus.PANELS[1]]
            meta = dict(**provenance, step=step, sel_score=score, joint_mrr25=metrics,
                        real_draws=step*b, synth_draws=0 if hard else step*b,
                        unique_synth=unique, val_sec=time.perf_counter()-clock)
            print(json.dumps(meta), flush=True)
            if score > best:
                save_checkpoint(path, model, config, meta)
                best, best_meta = score, meta
            clock = time.perf_counter()
    summary = dict(best=best_meta, completed_steps=steps, completed_unique_synth=len(sampler.unique_synth),
                   seconds=time.perf_counter()-t0, sha256=corpus.sha256(path))
    corpus.save_json(path.with_suffix(".json"), summary)
    print(f"saved={path} sha256={summary['sha256']} elapsed_min={summary['seconds']/60:.1f}", flush=True)


def run(args):
    data = args.base / "data"
    os.environ["CASMI_TEACHER"] = str(data / WEIGHTS["t7"])
    sys.path[:0] = [str(args.base / "code/fm_src/runtime/source"),
                    str(args.base / "code/clean_code_v5/ver30_clean_core"), str(args.base / "code")]
    # Hard16 reads only identity metadata from the shared audit, never synthetic spectra.
    dev_keys = {}
    sources, stats, packs, audit_id = corpus.purge_inputs(
        args.base, args.exclude_keys_csv, args.audit_dir, args.workers, dev_keys)
    print(f"audit_id={audit_id} sources={json.dumps(stats)}", flush=True)
    devs = select_devs(packs, sources, args.exclude_keys_csv, dev_keys,
                       blind_exclude_csv=args.blind_exclude_csv)
    forbidden = set().union(*sources.values())
    del packs, sources, dev_keys
    real = RealPack(data, forbidden, args.audit_dir, args.workers)
    synth, hard = None, None
    if args.stage == "gen":
        synth = SyntheticPack(args.synth_dir, real.forbidden.union(real.keys, real.raw), audit_id)
    else:
        hard = HardIsomers(real)
    base_path = data / WEIGHTS[args.arch]
    state = torch.load(base_path, map_location="cpu", weights_only=False)
    base_sha = corpus.sha256(base_path)
    vocab = json.loads((data / "s12_pm9/vocabulary.json").read_text())
    encoder = RowEncoder(args.arch, state, vocab, args.max_seq)
    validation = {k: Evaluation(items, encoder) for k, items in devs.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        train_fold(args, fold, state, encoder, real, synth, hard, validation, audit_id, base_sha)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=list(WEIGHTS), required=True)
    ap.add_argument("--stage", choices=("gen", "hard16"), required=True)
    ap.add_argument("--base", type=Path, default=corpus.BASE)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--gen-dir", type=Path)
    ap.add_argument("--synth-dir", type=Path)
    ap.add_argument("--audit-dir", type=Path)
    ap.add_argument("--exclude-keys-csv", type=Path, action="append", default=[])
    ap.add_argument("--blind-exclude-csv", type=Path, action="append", default=[],
                    help="Also exclude an audited CSV from dev queries and decoys, even truth_all.csv")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=182026)
    ap.add_argument("--steps-per-fold", type=int, default=0, help="0 = one synthetic pass or 1000 hard steps")
    ap.add_argument("--eval-every", type=int, default=0, help="0 = four checks per fold")
    ap.add_argument("--batch-mols", type=int, help="Per source per step. Defaults to 32 gen or 2 hard")
    ap.add_argument("--micro-mols", type=int, help="Per backward pass. Defaults to 16 gen or 1 hard slate")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 12))
    ap.add_argument("--r", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=256.)
    ap.add_argument("--start-layer", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--real-kl", type=float, default=0.1, help="Gen KL(base || LoRA) weight on real targets, 0 disables")
    ap.add_argument("--max-seq", type=int, default=1280)
    args = ap.parse_args()
    args.folds = [int(x) for x in args.folds.split(",")]
    if len(set(args.folds)) != len(args.folds) or not set(args.folds).issubset(range(5)):
        ap.error("Choose distinct folds from 0 through 4")
    gen = args.stage == "gen"
    if args.start_layer is None:
        args.start_layer = 6 if args.arch == "r316" else 2
    if args.lr is None:
        args.lr = 8e-5 if gen else 4e-5
    if args.batch_mols is None:
        args.batch_mols = 32 if gen else 2
    if args.micro_mols is None:
        args.micro_mols = 16 if gen else 1
    if (min(args.r, args.alpha, args.lr, args.max_seq, args.batch_mols, args.micro_mols, args.workers) <= 0
            or min(args.real_kl, args.steps_per_fold, args.eval_every) < 0
            or not all(map(math.isfinite, (args.real_kl, args.lr, args.alpha)))):
        ap.error("Invalid optimizer, batch or validation settings")
    args.out_dir = args.out_dir or args.base / f"runs/v18_synth_{args.arch}_{args.stage}"
    args.gen_dir = args.gen_dir or args.base / f"runs/v18_synth_{args.arch}_gen"
    args.synth_dir = args.synth_dir or args.base / "data/v18_synth_corpus"
    args.audit_dir = args.audit_dir or args.synth_dir / "audit"
    run(args)


if __name__ == "__main__":
    main()
