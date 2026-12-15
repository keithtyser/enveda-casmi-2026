#!/usr/bin/env python3
"""WS64. Train paired P2S/S2P LoRAs on sparse views of the clean workstation pack.

Use trusted local campaign data and the original build_clean_synth_corpus.py.
Pass the parent's exclusion CSVs in their original order. Run --audit-only
first to check every requested fold, candidate and encoder on CPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
import os
import pathlib
from pathlib import Path
import pickle
import re
import sys
import time
import zipfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors as rdmd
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
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
STAGES = ("gen", "hard16", "soup50", "v20_hard", "v15")
NP_DEV, C3_DEV, A1_BLIND = corpus.PANELS
BLIND_COHORTS = {"A1", "B0A", "B1A", "B0B", "B1B"}
DEFAULT_POOL = (0, 1, 2, 3)
WS60_C3_SHA256 = "54cffd6d9d7d08a89a1500b5ba82cb098e4ffc822740a128398ee837c08bfc97"
WS60_CEILING = 171 / 176


def validate_sparse(sparse_peak_prob, sparse_k_min, sparse_k_max, int_jitter):
    if not 0 <= sparse_peak_prob <= 1 or not 0 <= int_jitter < 1:
        raise ValueError("Require 0 <= sparse_peak_prob <= 1 and 0 <= int_jitter < 1")
    if (any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            for k in (sparse_k_min, sparse_k_max)) or not 1 <= sparse_k_min <= sparse_k_max):
        raise ValueError("Require integers 1 <= sparse_k_min <= sparse_k_max")


def _peaks(mz, it, k=None, *, sort=False):
    mz, it = np.array(mz, copy=True), np.array(it, dtype=np.float64, copy=True)
    if mz.ndim != 1 or it.shape != mz.shape or not (np.isfinite(it).all() and np.isfinite(mz).all()):
        raise ValueError("Expected aligned finite 1-D peak arrays")
    if k is not None and len(mz) > k:
        idx = np.argsort(-it, kind="stable")[:k]
        mz, it, sort = mz[idx], it[idx], True
    if sort:
        idx = np.argsort(mz, kind="stable")
        mz, it = mz[idx], it[idx]
    return mz, it


def _normalize(it):
    if it.size:
        np.maximum(it, np.finfo(it.dtype).tiny, out=it)
        it /= it.max()
    return it


def augment_spectrum_peaks(mz, it, rng, *, sparse_peak_prob=0.5, sparse_k_min=10,
                           sparse_k_max=55, int_jitter=0.15):
    """Randomly thin a scan before jitter. The caller owns the RNG and both input arrays."""
    validate_sparse(sparse_peak_prob, sparse_k_min, sparse_k_max, int_jitter)
    k = None
    if sparse_peak_prob and rng.random() < sparse_peak_prob:
        k = int(rng.integers(sparse_k_min, sparse_k_max + 1))
    mz, it = _peaks(mz, it, k)
    if int_jitter and it.size:
        it *= rng.uniform(1.0 - int_jitter, 1.0 + int_jitter, size=len(it))
        _normalize(it)
    return mz, it


def sparse_qtof_view(specs, k=24, qtof_id=3):
    """Build the deterministic validation view without consuming a training draw."""
    validate_sparse(1., k, k, 0.)
    if qtof_id != 3:
        raise ValueError("PM9 QTOF must be instrument 3")
    result = []
    for sp in specs:
        mz, it = _peaks(sp["mz"], sp["it"], k, sort=True)
        result.append(dict(sp, mz=mz, it=_normalize(it), inst_id=qtof_id))
    return result


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(base.weight.new_empty((rank, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(base.weight.new_zeros((base.out_features, rank), dtype=torch.float32))
        nn.init.normal_(self.lora_A, std=base.in_features ** -0.5)

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)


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


def cohort_prefix(name):
    return name.strip().upper().split("_")[0]


def query_overlaps(tp, sources):
    """Compare the dev rosters with cohort identities, without reading dev labels."""
    cohorts = {Path(name).parent.name: keys for name, keys in sources.items()
               if Path(name).name == "truth.csv"}
    overlaps = {}
    for panel in (NP_DEV, C3_DEV):
        path = tp / f"{panel}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as z:
            pairs = list(zip(map(corpus.key14, z["mol_v13_key"]),
                             map(corpus.key14, z["mol_raw_ik14"]), strict=True))
        overlaps[panel] = dict(queries=len(pairs), by_cohort={
            name: sum(k in keys or r in keys for k, r in pairs) for name, keys in cohorts.items()})
    return overlaps


def select_devs(packs, sources, extra=(), dev_keys=None, *, blind_exclude_csv=(),
                sel_panel="c3_only", expand_aliases=None):
    """Keep blind identities out of the dev queries and their candidate slates."""
    blind = sources[A1_BLIND].copy()
    for path in extra:
        # The combined truth file includes dev cohorts. Training still excludes all of it.
        if Path(path).parts[-2:] == ("clean_holdout_v2", "truth_all.csv"):
            with Path(path).open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    if cohort_prefix(row.get("subcohort") or "") in BLIND_COHORTS:
                        for name, value in row.items():
                            if value and corpus.key_field(name):
                                blind.add(corpus.key14(value))
                            elif value and corpus.smiles_field(name):
                                blind.update(corpus.smiles_keys(value))
            continue
        blind.update(sources[str(path)])
    for path in blind_exclude_csv:
        if str(path) not in sources:
            raise ValueError(f"--blind-exclude-csv must name an audited source: {path}")
        blind.update(sources[str(path)])
    for name, keys in sources.items():
        if cohort_prefix(Path(name).parent.name) in BLIND_COHORTS:
            blind.update(keys)
    if expand_aliases:
        expand_aliases(blind)
    devs = {}

    def keys_for(s):
        smi = (s.decode() if isinstance(s, bytes) else str(s)).strip()
        if dev_keys is not None and smi in dev_keys:
            return dev_keys[smi]
        return corpus.smiles_keys(smi)

    for panel in ((C3_DEV,) if sel_panel == "c3_only" else (NP_DEV, C3_DEV)):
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
            if "cand_vks" in item:
                keys = item["cand_vks"]
                if len(keys) != len(mask):
                    raise ValueError(f"{panel} candidate keys and structures differ in length")
                mask &= np.asarray([corpus.key14(k) not in blind for k in keys])
            if not mask[labels > 0].all() or mask.sum() < 2:
                continue
            removed += int((~mask).sum())
            kept.append(dict(specs=item["specs"], cand_smis=np.asarray(item["cand_smis"])[mask],
                             cand_is_truth=labels[mask]))
        print(f"{panel} total={len(items)} excluded={len(items)-len(kept)} "
              f"removed_decoys={removed} usable={len(kept)}", flush=True)
        if not kept:
            raise ValueError(f"No blind-disjoint validation queries in {panel}")
        devs[panel] = kept
    return devs


class RealPack:
    def __init__(self, data, forbidden, cache, workers):
        self.tp = data / "clean_train_pack_v5"
        self.idx = data / "v14_index"
        self.keys, self.raw = corpus.load_pack_keys(self.tp)
        checked, quarantine, signature = corpus.verify_pack(self.tp, cache, workers, self.keys, self.raw)
        self.mismatches = np.flatnonzero(~checked)
        self.forbidden = forbidden.union(quarantine)
        # The v19 filter also uses v5 dev identities, which may extend the v18 panels.
        for panel in corpus.PANELS[:2]:
            path = self.tp / f"{panel}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    for name in ("mol_v13_key", "mol_raw_ik14"):
                        self.forbidden.update(map(corpus.key14, z[name]))
        # A held-out raw identity can have a second, canonical key in the public bank.
        self.aliases = {}
        self._add_aliases(zip(self.keys, self.raw))
        prior = [self.tp / f"prior_{field}.npy" for field in ("v13_key", "raw_ik14")]
        if any(p.exists() for p in prior):
            canonical, raw = (np.load(p, mmap_mode="r") for p in prior)
            if canonical.shape != raw.shape:
                raise ValueError("Prior identity lengths differ")
            diff = canonical != raw
            self._add_aliases(zip(map(corpus.key14, canonical[diff]), map(corpus.key14, raw[diff])))
        mask = np.load(self.idx / "clean_train_mask.npy")
        if not np.isin(mask, (0, 1)).all():
            raise ValueError("Invalid clean training mask")
        self.clean = mask.astype(bool)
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

    def _add_aliases(self, pairs):
        for k, r in pairs:
            if k != r:
                self.aliases.setdefault(k, set()).add(r)
                self.aliases.setdefault(r, set()).add(k)

    def expand_aliases(self, blocked):
        pending = list(self.aliases.keys() & blocked)
        while pending:
            for key in self.aliases[pending.pop()]:
                if key not in blocked:
                    blocked.add(key)
                    pending.append(key)
        return blocked

    def split(self, fold):
        blocked = self.forbidden.copy()
        for i in np.flatnonzero(~self.valid | (self.folds == fold)):
            blocked.update((self.keys[i], self.raw[i]))
        self.expand_aliases(blocked)
        allowed = np.fromiter((k not in blocked and r not in blocked for k, r in zip(self.keys, self.raw)), bool)
        ids = np.flatnonzero(self.valid & (self.folds != fold) & allowed)
        if not len(ids):
            raise ValueError("No measured training molecules left")
        print(f"fold={fold} clean_other_folds={int((self.valid & (self.folds!=fold)).sum())} "
              f"real_after_purge={len(ids)} blocked_keys={len(blocked)}", flush=True)
        return ids, blocked

    def check_v15_pool(self, fold, exclusions):
        """V15 used the clean mask and all other folds, before the WS49 purge."""
        if not exclusions:
            raise ValueError("V15 requires nonempty --exclude-keys-csv identities")
        ids = np.flatnonzero(self.clean & (self.folds != fold))
        hits = sum(self.keys[i] in exclusions or self.raw[i] in exclusions for i in ids)
        # V15 predates the WS49 quarantine. Recheck the actual structures for rows
        # whose stored identities did not match the audited SMILES.
        for i in self.mismatches:
            if self.clean[i] and self.folds[i] != fold:
                actual = corpus.smiles_keys(self.string("smiles", i))
                if not exclusions.isdisjoint(actual):
                    raise ValueError(f"V15 fold {fold} quarantined structure overlap with exclusions")
        if hits:
            raise ValueError(f"V15 fold {fold} training pool overlap with exclusions: {hits}")
        return dict(eligible_mols=len(ids), excluded_keys=len(exclusions), overlap=hits)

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
    def __init__(self, directory, forbidden, audit_id, expected=None, *, audit_only=False):
        directory = directory.resolve()
        raw_manifest = (directory / "manifest.json").read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        manifest = json.loads(raw_manifest)
        settings = manifest["settings"]
        if (manifest["schema"] != corpus.SCHEMA or manifest["audit"]["audit_id"] != audit_id
                or settings["audit_id"] != audit_id or settings["n_mols"] != manifest["n_mols"]
                or settings["selection"] != manifest["audit"]["selection_sha256"]
                or len(settings["weights"]) != 5 or len(settings["fiora"]) != 2
                or not all(re.fullmatch("[0-9a-f]{64}", x)
                           for x in (settings["selection"], *settings["weights"], *settings["fiora"]))
                or corpus.digest(settings)[:24] != manifest["run_id"]
                or manifest["audit"]["counts"]["remaining_forbidden_keys"] != 0
                or manifest["conditions"] != [list(c) for c in corpus.CONDITIONS]):
            raise ValueError("Corpus provenance or conditions changed. Rebuild with the same exclusion files.")
        if expected is not None and manifest["n_mols"] != expected:
            raise ValueError(f"Expected {expected} synthetic molecules, found {manifest['n_mols']}")
        self.run_id = manifest["run_id"]
        self.parts = []
        seen = set()
        offsets = [0]
        for part in manifest["parts"]:
            path = (directory / part["path"]).resolve()
            if path.parent != directory or path.name != part["path"] or corpus.sha256(path) != part["sha256"]:
                raise ValueError("Invalid corpus shard or checksum")
            with np.load(path, allow_pickle=False) as z:
                n = part["n_mols"]
                chunk = {k: z[k] for k in ("key", "raw", "smiles", "mass", "length", "mz", "intensity")}
                if (type(n) is not int or n < 1
                        or any(chunk[k].shape != (n,) for k in ("key", "raw", "smiles", "mass"))
                        or chunk["smiles"].dtype.kind != "S"
                        or not np.all((chunk["mass"] >= 150) & (chunk["mass"] <= 1100))):
                    raise ValueError("Invalid molecule metadata")
                for k, raw in zip(chunk["key"], chunk["raw"]):
                    pair = {corpus.key14(k), corpus.key14(raw)}
                    if not seen.isdisjoint(pair) or not forbidden.isdisjoint(pair):
                        raise ValueError("Duplicate, real-pack or excluded identity in synthetic shard")
                    seen.update(pair)
                if (chunk["length"].dtype.kind not in "iu" or chunk["length"].shape != (n, 6)
                        or not np.all((chunk["length"] > 0) & (chunk["length"] <= 48))
                        or any(chunk[k].shape != (n, 6, 48) or not np.isfinite(chunk[k]).all()
                               for k in ("mz", "intensity"))):
                    raise ValueError("Invalid synthetic peak array")
                active = np.arange(48) < chunk["length"][..., None]
                intensity = chunk["intensity"][active]
                if (np.any(chunk["mz"][active] <= 0) or np.any(intensity <= 0)
                        or np.any(intensity > 1.001)):
                    raise ValueError("Invalid active synthetic peaks")
                if not audit_only:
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
        smi = x["smiles"][j].decode()
        info = chemistry(smi)
        if not info or info[1:] != (corpus.key14(x["raw"][j]), corpus.key14(x["key"][j])):
            raise ValueError("Synthetic SMILES differs from its audited identities")
        specs = []
        for k in rng.permutation(6)[:3]:
            _, ce = corpus.CONDITIONS[k]
            n = x["length"][j, k]
            pos = k < 3
            specs.append(dict(adduct_id=0 if pos else 10, mode=int(pos), inst_id=0, ce_ev=ce,
                              prec_mz=x["mass"][j] + (1 if pos else -1) * 1.00727645209,
                              mz=x["mz"][j, k, :n], it=x["intensity"][j, k, :n]))
        return smi, specs


def instrument_names(vocab):
    # The production PM9 vocabulary calls this list "instrument_classes".
    names = vocab.get("instrument_classes", vocab.get("instruments"))
    if isinstance(names, dict):
        size = len(names)
        if all(type(i) is int for i in names.values()):
            names = {i: name for name, i in names.items()}
        else:
            names = {int(i): name for i, name in names.items()}
        if set(names) != set(range(size)):
            raise ValueError("Instrument IDs must be contiguous from zero")
        names = [names[i] for i in range(len(names))]
    if (not isinstance(names, (list, tuple)) or not 1 <= len(names) <= 16
            or any(not isinstance(name, str) or not name.strip() for name in names)):
        raise ValueError("Invalid instrument vocabulary")
    return tuple(names)


def validate_pool(pool, names):
    if (not pool or len(set(pool)) != len(pool)
            or any(type(i) is not int or not 0 <= i < len(names) for i in pool)):
        raise ValueError(f"Invalid --inst-pool {pool} for instrument vocabulary {names}")


def qtof_id(names):
    matches = [i for i, name in enumerate(names) if re.sub("[^a-z0-9]", "", name.lower()) == "qtof"]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one QTOF in the instrument vocabulary, got {names}")
    return matches[0]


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
        self.inst_names = instrument_names(vocab)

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

    def _prepare(self, specs, polar=False, *, rng=None, inst_drop_prob=0., inst_pool=DEFAULT_POOL,
                 ce_jitter=0., force_inst=None, **peak_options):
        """Sample once per acquisition. Validation never consumes the training RNG."""
        if rng is not None:
            if polar or force_inst is not None:
                raise ValueError("Training augmentation cannot be combined with validation")
            validate_pool(inst_pool, self.inst_names)
        if force_inst is not None:
            validate_pool((force_inst,), self.inst_names)
        valid = []
        for sp in specs:
            aid = int(sp["adduct_id"])
            if aid not in self.adducts or not len(sp["mz"]):
                continue
            name, ad = self.adducts[aid]
            inst = self.instruments.get(int(sp.get("inst_id", 0)), 0)
            pmz = float(sp["prec_mz"])
            ce = -1. if sp.get("ce_ev") is None else float(sp["ce_ev"])
            ce = ce if math.isfinite(ce) else -1.0
            measured = self.sl.measured_mass(pmz, name)
            if measured is None or not math.isfinite(measured):
                continue
            if force_inst is not None:
                inst = force_inst
            elif rng is not None:
                if inst_drop_prob and rng.random() < inst_drop_prob:
                    inst = int(rng.choice(inst_pool))
                if ce_jitter and ce > 0:
                    ce = max(1., ce + rng.uniform(-ce_jitter, ce_jitter))
            mz, it = np.asarray(sp["mz"], np.float64), np.asarray(sp["it"], np.float64)
            if rng is not None:
                mz, it = augment_spectrum_peaks(mz, it, rng, **peak_options)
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

    def rows(self, cands, specs, p2s, **augmentation):
        return self.prepared_rows(cands, self._prepare(specs, **augmentation), p2s)

    def prepared_rows(self, cands, acqs, p2s):
        if not acqs or not cands or any(c is None for c in cands):
            return None
        # Shorten the prompt for the entire slate together, never for one isomer.
        for k in range(len(acqs) if self.multi and p2s else 1, 0, -1):
            rows = [self._encode(c, acqs[:k], p2s) for c in cands]
            if all(r is not None and len(r[0]) <= self.max_seq for r in rows):
                return rows
        return None

    def validation_items(self, items, *, qtof=3, dev_sparse_k=24):
        for item in items:
            ys = np.asarray(item["cand_is_truth"])
            cands = [self.text(s) for s in item["cand_smis"]]
            if ys.shape != (len(cands),):
                raise ValueError("Validation labels and candidates do not align")
            native = self._prepare(item["specs"], polar=True)
            sparse = sparse_qtof_view(item["specs"], dev_sparse_k, qtof)
            sides = [(True, native), (False, native),
                     (True, self._prepare(sparse, polar=True, force_inst=qtof))]
            groups = [[[] for _ in sides] for _ in cands]
            for side, (p2s, acqs) in enumerate(sides):
                if self.multi and p2s and acqs:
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
                    rows = [self._encode(cand, view, p2s) for view in views]
                    if all(r is not None and len(r[0]) <= self.max_seq for r in rows):
                        groups[i][side] = rows
            yield ys, groups


def tanimoto(query, matrix):
    """Exact Tanimoto on packed Morgan fingerprints in bounded candidate blocks."""
    inter = POPCOUNT[np.bitwise_and(query, matrix)].sum(axis=1, dtype=np.int32)
    union = POPCOUNT[np.bitwise_or(query, matrix)].sum(axis=1, dtype=np.int32)
    return inter / np.maximum(union, 1)


@lru_cache(maxsize=250000)
def chemistry(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None or "." in smi or Chem.GetFormalCharge(m):
        return None
    return (rdmd.CalcMolFormula(m), *corpus.identities(m))


def morgan_packed(smi):
    mol = Chem.MolFromSmiles(smi)
    Chem.RemoveStereochemistry(mol)
    return np.packbits(MORGAN.GetFingerprintAsNumPy(mol))


def expand_dev_slates(items, pool, protected, dev_hard_k=48, *, cached_keys=None):
    """Append exact-formula candidates in pool order. Keep the full WS60 prefix intact."""
    if dev_hard_k < 0 or not items:
        raise ValueError("Expected a nonempty dev panel and nonnegative dev_hard_k")
    result, slates, truths, added = [], [], [], []
    for item in items:
        smis = [s.decode() if isinstance(s, bytes) else str(s) for s in item["cand_smis"]]
        y = np.asarray(item["cand_is_truth"])
        if y.shape != (len(smis),) or np.count_nonzero(y > 0) != 1:
            raise ValueError("Expected exactly one dev truth")
        truth = smis[int(np.argmax(y))]
        fm = rdmd.CalcMolFormula(Chem.MolFromSmiles(truth))
        seen, keys = set(), []
        for smi in smis:
            raw, key = (cached_keys[smi] if cached_keys is not None else corpus.smiles_keys(smi))
            if not protected.isdisjoint((raw, key)) or key in keys:
                raise ValueError("Protected or duplicate WS60 dev identity")
            seen.update((raw, key))
            keys.append(key)
        truths.append(keys[int(np.argmax(y))])
        if dev_hard_k > 16 and len(smis) < dev_hard_k:
            for other in pool(fm, truth):
                if isinstance(other, bytes):
                    other = other.decode()
                info = chemistry(other)
                if not info or info[0] != fm:
                    continue
                pair = info[1:]
                if not seen.isdisjoint(pair) or not protected.isdisjoint(pair):
                    continue
                seen.update(pair)
                smis.append(other)
                keys.append(info[2])
                if len(keys) >= dev_hard_k:
                    break
        added.append(len(keys) - len(y))
        result.append(dict(item, cand_smis=np.asarray(smis), cand_vks=np.asarray(keys),
                           cand_is_truth=np.pad(y, (0, added[-1]))))
        slates.append(keys)
    sizes = list(map(len, slates))
    stats = dict(dev_hard_k=dev_hard_k, dev_mean_k=sum(sizes) / len(sizes), dev_min_k=min(sizes),
                 dev_max_k=max(sizes), dev_candidates=sum(sizes), dev_added=sum(added),
                 dev_expanded=sum(n > 0 for n in added), dev_roster_sha256=corpus.digest(truths),
                 dev_slate_keys_sha256=corpus.digest(slates), dev_protected_overlap=0)
    return result, stats


class HardIsomers:
    """Rank the whole same-formula pool by Morgan radius-2 Tanimoto."""

    def __init__(self, real, k):
        self.real, self.k = real, k
        self.pub_keys = np.load(real.idx / "pub_v13_key.npy", mmap_mode="r")
        with (real.idx / "pub_smiles_and_formula_map.pkl").open("rb") as stream:
            public = pickle.load(stream)
        self.pub_smis, self.pub_map = public["pub_smis"], public["fm_to_pub"]
        with (real.idx / "train_formula_map.pkl").open("rb") as stream:
            self.train_map = pickle.load(stream)
        if len(self.pub_smis) != len(self.pub_keys):
            raise ValueError("Public index size mismatch")

        def bank(path, n):
            matrix = np.load(path, mmap_mode="r")
            if matrix.shape != (n, 1301) or matrix.dtype != np.uint8:
                raise ValueError(f"Unexpected fp_clean_v1 layout: {path}")
            # fp_clean_v1 contains eight families. Morgan r=2 occupies bits [1024,3072).
            return matrix[:, 128:384]

        self.train_fp = bank(real.tp / "mol_fp_clean_v1_packed.npy", len(real.keys))
        self.pub_fp = bank(real.idx / "pub_fp_clean_v1_packed.npy", len(self.pub_keys))

    def ranked(self, pools, query):
        # Stable ties follow the pinned public and then measured formula indices.
        ranked = []
        for public, ids, matrix in ((True, pools[0], self.pub_fp), (False, pools[1], self.train_fp)):
            for lo in range(0, len(ids), 1024):
                idx = np.asarray(ids[lo:lo+1024], dtype=np.int64)
                if idx.min() < 0 or idx.max() >= len(matrix):
                    raise ValueError("Invalid formula index")
                ranked.extend(zip(tanimoto(query, matrix[idx]), [public] * len(idx), idx.tolist()))
        ranked.sort(key=lambda row: -row[0])
        return ranked

    def dev_pool(self, fm, truth):
        pools = (self.pub_map.get(fm, ()), self.train_map.get(fm, ()))
        for _, public, j in self.ranked(pools, morgan_packed(truth)):
            key = corpus.key14(self.pub_keys[j]) if public else self.real.keys[j]
            if key in self.real.forbidden or (not public and not self.real.valid[j]):
                continue
            yield self.pub_smis[j] if public else self.real.string("smiles", j)

    def slate(self, smi, blocked, encoder, real_id=None):
        info, target = chemistry(smi), encoder.text(smi)
        if not info or not target:
            return None
        fm, raw, canonical = info
        seen = {raw, canonical}
        if not blocked.isdisjoint(seen):
            raise ValueError("Blocked training positive")
        if real_id is not None and fm != self.real.string("formula", real_id):
            return None
        pools = (self.pub_map.get(fm, ()), self.train_map.get(fm, ()))
        if sum(map(len, pools)) < self.k - 1:
            return None
        query = morgan_packed(smi) if real_id is None else self.train_fp[real_id]
        texts, result = {target[0]}, [target]
        for _, public, j in self.ranked(pools, query):
            key = corpus.key14(self.pub_keys[j]) if public else self.real.keys[j]
            if key in seen or key in blocked:
                continue
            other = self.pub_smis[j] if public else self.real.string("smiles", j)
            if isinstance(other, bytes):
                other = other.decode()
            identity = chemistry(other)
            if not identity or identity[0] != fm:
                continue
            pair = {key, *identity[1:]}
            if not pair.isdisjoint(seen) or not pair.isdisjoint(blocked):
                continue
            cand = encoder.text(other)
            if cand is None or cand[0] in texts:
                continue
            seen.update(pair)
            texts.add(cand[0])
            result.append(cand)
            if len(result) == self.k:
                return result
        return None


class Sampler:
    """Keep each positive and its K-1 decoys together in both directions."""

    def __init__(self, real, synth, hard, fold, encoder, rng, *, inst_drop_prob=0.5,
                 inst_pool=DEFAULT_POOL, ce_jitter=4., sparse_peak_prob=.5, sparse_k_min=10,
                 sparse_k_max=55, int_jitter=.15):
        self.real, self.synth, self.hard = real, synth, hard
        self.encoder, self.rng = encoder, rng
        self.augmentation = dict(rng=rng, inst_drop_prob=inst_drop_prob,
                                 inst_pool=inst_pool, ce_jitter=ce_jitter, sparse_peak_prob=sparse_peak_prob,
                                 sparse_k_min=sparse_k_min, sparse_k_max=sparse_k_max, int_jitter=int_jitter)
        self.ids, self.blocked = real.split(fold)
        weights = (1 + (real.mol_np_flag[self.ids] > 0).astype(float)) * (
            1 + 0.5 * (real.mol_exact_mass[self.ids] >= 400))
        self.cdf = weights.cumsum()
        self.order, self.cursor = [], 0
        self.unique_synth, self.failed_real, self.failed_synth = set(), set(), set()
        self.synthetic_draws = 0

    def draw(self, synthetic):
        failed = self.failed_synth if synthetic else self.failed_real
        for _ in range(500):
            if synthetic:
                if len(failed) == self.synth.n:
                    break
                if self.cursor == len(self.order):
                    self.order, self.cursor = self.rng.permutation(self.synth.n), 0
                i = int(self.order[self.cursor])
                self.cursor += 1
                if i in failed:
                    continue
                smi, specs = self.synth.example(i, self.rng)
            else:
                if len(failed) == len(self.ids):
                    break
                i = int(self.ids[self.cdf.searchsorted(self.rng.random() * self.cdf[-1])])
                if i in failed:
                    continue
                smi = self.real.string("smiles", i)
            candidates = self.hard.slate(smi, self.blocked, self.encoder, None if synthetic else i)
            if not candidates:
                failed.add(i)
                continue
            if not synthetic:
                specs = self.real.specs(i, self.rng)
            # Reuse one augmented acquisition across the whole slate and both directions.
            acqs = self.encoder._prepare(specs, **self.augmentation)
            p = self.encoder.prepared_rows(candidates, acqs, True)
            s = self.encoder.prepared_rows(candidates, acqs, False)
            if not p or not s:
                continue
            if len(p) != self.hard.k or len(s) != self.hard.k:
                raise ValueError("Incomplete isomer slate")
            if len({len(seq) - start for seq, start in s}) != 1:
                raise ValueError("Candidate-dependent S2P target length")
            if synthetic:
                self.unique_synth.add(i)
                self.synthetic_draws += 1
            return p, s
        source = "synthetic" if synthetic else "real"
        raise RuntimeError(f"No usable {source} slate after bounded retries. Check pools, exclusions and K.")

    def batches(self, steps, n, frac):
        # Round the cumulative quota, so small batches can realize e.g. 35% over time.
        def make_batch(step):
            count = math.floor(step * n * frac + 0.5) - self.synthetic_draws
            p_rows, s_rows = [], []
            for synthetic in self.rng.permutation(np.arange(n) < count):
                p, s = self.draw(synthetic)
                p_rows.extend(p)
                s_rows.extend(s)
            return (p_rows, s_rows), self.synthetic_draws, len(self.unique_synth)

        # Only the producer owns the sampler RNG and counters.
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(make_batch, 1)
            for step in range(1, steps + 1):
                batch = pending.result()
                if step < steps:
                    pending = worker.submit(make_batch, step + 1)
                yield step, *batch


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


def per_row(token_loss, mask):
    losses = token_loss.new_zeros(mask.shape).masked_scatter(mask, token_loss)
    return losses.sum(1)


def scores(logits, targets, mask):
    # Expand only target positions to FP32, especially important for long P2S prompts.
    losses = F.cross_entropy(logits[mask].float(), targets[mask], reduction="none")
    total = per_row(losses, mask)
    return -total, total / mask.sum(1)


def snapshot_parent(adapters):
    """Freeze independent copies after loading the parent, on the model's device."""
    return [(ad, nn.Parameter(ad.lora_A.detach().clone(), requires_grad=False),
             nn.Parameter(ad.lora_B.detach().clone(), requires_grad=False)) for ad in adapters]


@contextmanager
def use_parent(parent):
    """Swap references, preserving the optimizer's Parameter objects and version counters."""
    live = []
    with torch.no_grad():
        try:
            for ad, a, b in parent:
                live.append((ad, ad.lora_A, ad.lora_B))
                ad.lora_A, ad.lora_B = a, b
            yield
        finally:
            for ad, a, b in live:
                ad.lora_A, ad.lora_B = a, b


def anchored_positives(model, parent, positives, encoder, device):
    """KL(parent || live), averaged over target tokens within each molecule."""
    with use_parent(parent):
        teacher, _, mask = logits_for(model, positives, encoder, device)
        log_ref = teacher[mask].float().log_softmax(-1)
        del teacher
    # Use identical padding and batch shapes for both passes. With equal adapters
    # log_target=True subtracts identical log probabilities, giving exactly zero.
    logits, targets, mask = logits_for(model, positives, encoder, device)
    log_live = logits[mask].float().log_softmax(-1)
    kl = F.kl_div(log_live, log_ref, reduction="none", log_target=True).sum(-1)
    lp = -per_row(F.nll_loss(log_live, targets[mask], reduction="none"), mask)
    return lp, mask.sum(1), (per_row(kl, mask) / mask.sum(1)).mean()


def normalize_scores(lp, lengths, norm, beta):
    if norm == "per_token":
        lp = lp / lengths
    elif norm == "sqrt_len":
        lp = lp / lengths.to(lp.dtype).sqrt()
    elif norm != "none":
        raise ValueError(f"Unknown normalization {norm}")
    return lp * beta


def ranking_loss(lp, lengths, k, norm, beta, margin_val, nll_weight):
    mat = normalize_scores(lp, lengths, norm, beta).reshape(-1, k)
    truth = torch.zeros(len(mat), device=mat.device, dtype=torch.long)
    rank = F.cross_entropy(mat, truth)
    margin = F.relu(margin_val + mat[:, 1:].amax(1) - mat[:, 0]).mean()
    nll = -lp / lengths
    return rank + 0.25 * margin + nll_weight * nll[::k].mean()


def train_loss(model, parent, rows, encoder, device, args, direction):
    k = args.slate_k
    if not rows or len(rows) % k:
        raise ValueError("Expected complete slates")
    if args.parent_kl:
        pos, n_pos, kl = anchored_positives(model, parent, rows[::k], encoder, device)
        negatives = [row for i, row in enumerate(rows) if i % k]
        logits, targets, mask = logits_for(model, negatives, encoder, device)
        neg, _ = scores(logits, targets, mask)

        def interleave(first, rest):
            return torch.cat((first[:, None], rest.view(-1, k - 1)), dim=1).flatten()

        lp = interleave(pos, neg)
        lengths = interleave(n_pos, mask.sum(1))
    else:
        logits, targets, mask = logits_for(model, rows, encoder, device)
        lp, _ = scores(logits, targets, mask)
        lengths, kl = mask.sum(1), 0.
    loss = ranking_loss(lp, lengths, k, getattr(args, f"{direction}_norm"),
                        getattr(args, f"{direction}_beta"), getattr(args, f"margin_{direction}"),
                        args.nll_weight)
    return loss + args.parent_kl * kl


class Evaluation:
    """Cache tokenized dev rows once, matching the native per-direction acquisition rules."""
    def __init__(self, items, encoder, *, qtof=3, dev_sparse_k=24):
        self.qtof = qtof
        self.truth, self.groups, self.rows = [], [], []
        for truth, groups in encoder.validation_items(items, qtof=qtof, dev_sparse_k=dev_sparse_k):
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
        sums = dict(joint=0., p2s=0., s2p=0., qtof_sparse_p2s=0., qtof_sparse_joint=0.)
        for y, offsets in zip(self.truth, self.groups):
            matrix = np.full((len(offsets[0]), len(y)), np.nan)
            for j, sides in enumerate(offsets):
                for i, view in enumerate(sides):
                    if view.stop > view.start:
                        matrix[i, j] = values[view].mean()
            s = matrix[1]
            sums["s2p"] += reciprocal_rank(y, s)
            for prefix, p in zip(("", "qtof_sparse_"), matrix[::2]):
                sums[prefix + "p2s"] += reciprocal_rank(y, p)
                both = np.isfinite(p) & np.isfinite(s)
                if both.sum() >= 2:
                    def z(x):
                        return (x - x.mean()) / max(x.std(), 1e-6)

                    joint = z(p[both]) + (0.7 if encoder.multi else 1.0) * z(s[both])
                    sums[prefix + "joint"] += reciprocal_rank(y[both], joint)
        return {name: value / len(self.truth) for name, value in sums.items()}


def reciprocal_rank(y, values):
    ids = np.flatnonzero(np.isfinite(values))
    if len(ids) < 2:
        return 0.
    order = np.argsort(-values[ids], kind="stable")[:25]
    hits = np.flatnonzero(y[ids[order]] > 0)
    return 1. / (1 + int(hits[0])) if hits.size else 0.


def selection_score(p2s, qtof_sparse_p2s, s2p, sel_p2s_weight=.70):
    if not 0 <= sel_p2s_weight <= 1:
        raise ValueError("sel_p2s_weight must be in [0,1]")
    return sel_p2s_weight * .5 * (p2s + qtof_sparse_p2s) + (1. - sel_p2s_weight) * s2p


def selection_metrics(metrics, weight, baseline=None):
    views = {k: metrics[C3_DEV][k] for k in ("p2s", "qtof_sparse_p2s", "s2p")}
    score = selection_score(**views, sel_p2s_weight=weight)
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite selection score")
    if baseline is None:
        baseline = score
    return dict(**views, sel_score=score, step0_sel_score=baseline,
                delta_vs_step0=score - baseline, step0_below_ws60_ceiling=baseline < WS60_CEILING)


def checkpoint_name(arch, fold):
    return f"v215_sparse_{arch}_fold{fold}_best_fp16.pt"


def legacy_name(arch, label, fold):
    return f"v18_synth_{arch}_{label}_fold{fold}_best_fp16.pt"


def resolve_parent(args, fold):
    root = args.init_dir.resolve()
    if args.init_glob:
        pattern = args.init_glob.format(arch=args.arch, fold=fold, stage=args.init_stage or "*")
        paths = list(root.glob(pattern))
    else:
        labels = ("hard16", "gen", "soup50", "soup")
        if args.init_stage in ("gen", "hard16"):
            labels = (args.init_stage,)
        paths = [] if args.init_stage == "v20_hard" else [
            root / legacy_name(args.arch, label, fold) for label in labels]
        if args.init_stage in (None, "v20_hard"):
            paths.append(root / f"v20_hard_{args.arch}_fold{fold}_best_fp16.pt")
        if args.allow_v15_parent and args.init_stage in (None, "v15"):
            paths.extend(root / name for name in (
                f"v15_{args.arch}_hardiso_lora_fold{fold}_best_fp16.pt",
                f"fold{fold}_best_fp16.pt", f"fold{fold}_fp16.pt", f"fold{fold}.pt"))
    paths = [p for p in paths if p.is_file() and p.resolve().is_relative_to(root)]
    if len(paths) != 1:
        raise ValueError(f"Expected one parent for {args.arch} fold {fold} under {root}, "
                         f"got {len(paths)}. Check --init-stage or use an explicit --init-glob.")
    return paths[0]


def parent_stage(meta):
    label = meta.get("stage")
    if {"soup_w_gen", "soup_parent_sha256"}.intersection(meta) or label in ("soup", "soup50"):
        pins = meta.get("soup_parent_sha256")
        if (label not in ("gen", "hard16", "soup", "soup50") or meta.get("soup_w_gen") != 0.5
                or not isinstance(pins, dict) or pins.keys() != {"gen", "hard16"}
                or not all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in pins.values())):
            raise ValueError("Invalid 50/50 soup weight or parent hashes")
        return "soup50"
    if label not in STAGES:
        raise ValueError("Unknown parent stage")
    return label


def adapter_layout(args, state):
    """Infer exact projection shapes from base weights without constructing the decoder."""
    weights = state["model"]
    layers = state["config"]["layers"]
    if not 0 <= args.start_layer < layers:
        raise ValueError("Invalid first LoRA layer")
    shapes, targets = {}, set()
    for i in range(args.start_layer, layers):
        prefix = f"blocks.{i}."
        mlp = ("mlp.0", "mlp.2") if prefix + "mlp.0.weight" in weights else ("gate", "out")
        for target in ("qkv", "proj", *mlp):
            key = prefix + target
            out_dim, in_dim = weights[key + ".weight"].shape
            shapes[key + ".lora_A"] = (args.r, in_dim)
            shapes[key + ".lora_B"] = (out_dim, args.r)
            targets.add(target)
    config = dict(r=args.r, alpha=args.alpha, start_layer=args.start_layer, targets=sorted(targets))
    return config, shapes


def verify_lineage(path, meta, stage):
    """Check upstream hashes as well when the original V18 directories are present."""
    if stage == "soup50":
        pins = meta["soup_parent_sha256"]
    elif stage == "hard16":
        pins = {"gen": meta.get("parent_sha256")}
    else:
        return {}
    checked = {}
    for label, pin in pins.items():
        if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin):
            raise ValueError(f"Invalid V18 {label} parent SHA-256")
        sibling = path.parent.parent / f"v18_synth_{meta['arch']}_{label}"
        source = sibling / legacy_name(meta["arch"], label, meta["fold"])
        if source.exists() and source.resolve() != path.resolve():
            if corpus.sha256(source) != pin:
                raise ValueError(f"V18 {label} parent SHA-256 mismatch")
            checked[label] = pin
    return checked


def load_parent(path, config, shapes, expected, stage=None, *, model=None, pinned_sha=None,
                allow_v15_parent=False, real=None, exclusions=None):
    """Validate every factor before copying any. Hash the same bytes that torch loads."""
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if pinned_sha is not None and pinned_sha != sha:
        raise ValueError(f"Parent changed after preflight: {path}")
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k), dict)
                                           for k in ("meta", "lora_state", "config")):
        raise ValueError(f"Malformed parent checkpoint {path}")
    meta, weights, cfg = obj["meta"], obj["lora_state"], obj["config"]
    # Some V15 parents were rewrapped with V18 filenames and the current audit.
    # Never retry a failed V18 validation as a less restrictive legacy load.
    v15_tag = meta.get("corpus_id") == "v15_real_only"
    wrapped = "v15_meta" in meta or (v15_tag and meta.get("stage") == "hard16")
    raw = (not wrapped and meta.get("stage") in (None, "v15", "v15_real")
           and not any(k in meta for k in ("soup_w_gen", "soup_parent_sha256", "parent_sha256"))
           and (v15_tag or "v15" in path.name.lower() or "v15" in path.parent.name.lower()
                or meta.get("stage") in ("v15", "v15_real") or stage == "v15"
                or {"val_np250", "val_c3"} <= meta.keys()))
    is_v15 = wrapped or raw
    if is_v15:
        if not allow_v15_parent:
            raise ValueError("V15 requires --allow-v15-parent")
        if real is None or not exclusions:
            raise ValueError("V15 requires verified zero overlap with --exclude-keys-csv")
        exclusions = real.expand_aliases(exclusions.copy())
        v15_pool = real.check_v15_pool(expected["fold"], exclusions)
        if wrapped and (meta.get("stage") != "hard16" or meta.get("corpus_id") != "v15_real_only"):
            raise ValueError("Invalid V15 wrapper")
        if raw and (meta.get("corpus_id") not in (None, "v15_real_only")
                    or path.name.startswith(("v18_synth_", "v20_hard_"))):
            raise ValueError("Cannot load a synthetic parent as V15")
        for record in (meta, meta.get("v15_meta", {})):
            if (not isinstance(record, dict) or record.get("synth_frac", 0) != 0
                    or any(k in record and record[k] != v for k, v in expected.items())):
                raise ValueError("V15 parent architecture, fold, pack or provenance mismatch")
            for field in ("train_keys", "training_keys", "negative_keys"):
                if field in record and not exclusions.isdisjoint(map(corpus.key14, record[field])):
                    raise ValueError(f"V15 {field} overlap with exclusions")
        if isinstance(cfg.get("targets"), (list, tuple)):
            cfg = dict(cfg, targets=sorted(cfg["targets"]))
        actual = "v15"
    else:
        actual = parent_stage(meta)
        if actual == "v15":
            raise ValueError("Invalid V15 provenance")
    if stage is not None and stage != actual and not (wrapped and stage == "hard16"):
        raise ValueError(f"Parent stage is {actual}, expected {stage}")
    # Respect the known storage labels even when a glob selected the file.
    conventional = re.fullmatch(r"v18_synth_(.+)_(gen|hard16|soup50|soup)_fold([0-9]+)_best_fp16.pt",
                                path.name)
    if conventional:
        arch, stored, fold = conventional.groups()
        if (arch != expected["arch"] or int(fold) != expected["fold"]
                or (stored != meta["stage"] and actual != "soup50")):
            raise ValueError("Parent filename conflicts with the requested fold or metadata")
    if re.fullmatch(r"v20_hard_.+_fold[0-9]+_best_fp16.pt", path.name):
        if (path.name != f"v20_hard_{expected['arch']}_fold{expected['fold']}_best_fp16.pt"
                or actual != "v20_hard"):
            raise ValueError("Parent filename conflicts with v20 metadata")
    match = re.search(r"fold(\d+)(?:[_.]|$)", path.name)
    if match and int(match.group(1)) != expected["fold"]:
        raise ValueError("Parent filename conflicts with requested fold")
    if (obj.get("backbone") != expected["arch"] or type(meta.get("fold")) is not int
            or meta["fold"] != expected["fold"] or obj.get("fold", meta["fold"]) != expected["fold"]):
        raise ValueError(f"Parent backbone or fold mismatch: {path}")
    if not raw and (any(meta.get(k) != v for k, v in expected.items())
                    or not isinstance(meta.get("corpus_id"), str) or not meta["corpus_id"].strip()):
        raise ValueError(f"Parent architecture, fold, base, purge or training pack mismatch: {path}")
    lineage = {} if is_v15 or pinned_sha else verify_lineage(path, meta, actual)
    if (cfg != config or type(cfg["r"]) is not int or type(cfg["start_layer"]) is not int
            or type(cfg["alpha"]) not in (float, int)):
        raise ValueError("Parent LoRA config mismatch")
    if not shapes or weights.keys() != shapes.keys():
        raise ValueError("Missing or extra parent LoRA keys")
    for name, shape in shapes.items():
        t = weights[name]
        if (not torch.is_tensor(t) or t.dtype != torch.float16 or t.layout != torch.strided
                or tuple(t.shape) != shape or not np.isfinite(t.detach().numpy()).all()):
            raise ValueError(f"Invalid FP16 LoRA weight {name}")
    if model is not None:
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if {n: tuple(p.shape) for n, p in params.items()} != shapes:
            raise ValueError("Injected model and parent layout differ")
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(weights[name])
    result = dict(path=str(path), sha256=sha, stage=actual,
                  corpus_id="v15_real_only" if is_v15 else meta["corpus_id"])
    if is_v15:
        result["v15_pool"] = v15_pool
    if lineage:
        result["verified_lineage"] = lineage
    return result


def save_factors(path, state, config, meta):
    if not state or not all(v.dtype == torch.float16 and np.isfinite(v.numpy()).all()
                            for v in state.values()):
        raise FloatingPointError("Nonfinite fp16 adapter state")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(lora_state=state, backbone=meta["arch"], config=config, meta=meta), tmp)
    tmp.replace(path)


def export_layout(state, config):
    """WS62/63 expect rank 128. Zero padding preserves B @ A and alpha / rank."""
    if (config["r"], config["alpha"]) == (128, 256):
        return state, config
    if (config["r"], config["alpha"]) != (64, 128):
        raise ValueError("Unsupported export layout")
    padded = {k: F.pad(v, (0, 0, 0, 64) if k.endswith(".lora_A") else (0, 64))
              for k, v in state.items()}
    return padded, dict(config, r=128, alpha=256.)


def save_checkpoint(path, model, config, meta):
    state = {n: p.detach().half().cpu() for n, p in model.named_parameters() if p.requires_grad}
    save_factors(path, *export_layout(state, config), meta)


def export_soup(path, dest, origin, alpha):
    """Blend FP16 factors in FP32. Alpha is the selected child's weight."""
    data = Path(origin["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != origin["sha256"]:
        raise ValueError("Parent changed before soup export")
    original = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    parent, _ = export_layout(original["lora_state"], original["config"])
    child = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: torch.lerp(parent[k].float(), v.float(), alpha).half()
             for k, v in child["lora_state"].items()}
    meta = dict(child["meta"], stage="v21_instdrop_soup", soup_alpha=alpha,
                child_sha256=corpus.sha256(path), score_source="selected_child")
    save_factors(dest, state, child["config"], meta)


def output_paths(args, fold):
    path = args.out_dir / checkpoint_name(args.arch, fold)
    soup = (args.out_dir / f"soup_{args.soup_alpha:g}" / path.name
            if args.soup_alpha is not None else None)
    return path, soup


def backward_batch(model, parent, directions, encoder, device, args):
    """Accumulate molecule means, including the last short microbatch."""
    micro = args.slate_k * args.micro_mols
    total = 0.
    for direction, batch, weight in zip(("p2s", "s2p"), directions, (args.p2s_weight, args.s2p_weight)):
        if not weight:
            continue
        for offset in range(0, len(batch), micro):
            rows = batch[offset:offset + micro]
            loss = train_loss(model, parent, rows, encoder, device, args, direction)
            scaled = loss * (weight / (args.p2s_weight + args.s2p_weight)) * (len(rows) / len(batch))
            scaled.backward()
            total = total + scaled.detach()
    return total


def parent_model(args, state, encoder, identity, origin, real, exclusions):
    model = encoder.sl.build_model(**state["config"])
    model.load_state_dict(state["model"], strict=True)
    adapters, config = inject(model, args.start_layer, args.r, args.alpha)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters() if p.requires_grad}
    load_parent(Path(origin["path"]), config, shapes, identity, origin["stage"],
                model=model, pinned_sha=origin["sha256"], allow_v15_parent=args.allow_v15_parent,
                real=real, exclusions=exclusions)
    return model.eval(), adapters, config


def train_fold(args, state, encoder, real, synth, hard, validation, identity, origin, exclusions, dev_stats):
    start = time.perf_counter()
    fold = identity["fold"]
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    seed = args.seed + 137 * fold
    torch.manual_seed(seed)
    sampler = Sampler(real, synth, hard, fold, encoder, np.random.default_rng(seed), **augmentation_args(args))
    model, adapters, config = parent_model(args, state, encoder, identity, origin, real, exclusions)
    # Disable dropout and feature masking for the paired passes. LoRA gradients stay on.
    model.to(device).eval()
    parent = snapshot_parent(adapters) if args.parent_kl else None
    params = [p for p in model.parameters() if p.requires_grad]
    steps, b = args.steps_per_fold, args.batch_mols
    warmup = min(60, max(1, steps // 10))
    eval_every = args.eval_every or math.ceil(steps / 4)
    path, soup = output_paths(args, fold)
    provenance = dict(
        **identity, **dev_stats, stage="v21_instdrop", run="ws64_v215_sparse_deep", seed=seed, lr=args.lr,
        train_rank=args.r, train_alpha=args.alpha, **augmentation_args(args),
        parent_sha256=origin["sha256"], parent_stage=origin["stage"], parent_corpus_id=origin["corpus_id"],
        corpus_id=synth.run_id if synth else "real_only",
        v15_measured_pool=origin.get("v15_pool"),
        qtof_id=qtof_id(encoder.inst_names) if args.dev_inst_tta else None,
        synth_manifest_sha256=synth.manifest_sha256 if synth else None,
        dev_sizes={k: len(v.truth) for k, v in validation.items()},
        **{key: getattr(args, key) for key in (
            "parent_kl", "slate_k", "synth_frac", "sel_mode", "sel_panel", "dev_inst_tta",
            "sel_p2s_weight", "dev_sparse_k", "batch_mols", "micro_mols", "max_seq",
            "p2s_norm", "p2s_beta", "s2p_norm", "s2p_beta", "margin_p2s", "margin_s2p",
            "p2s_weight", "s2p_weight", "nll_weight")})
    print(f"{args.arch} fold={fold} parent={origin['stage']} trainable={sum(p.numel() for p in params):,} "
          f"steps={steps} batch_mols={b} micro_mols={args.micro_mols} K={args.slate_k}", flush=True)
    history = []
    best, saved = None, False

    def evaluate(step, drawn, unique):
        nonlocal best, saved
        t0 = time.perf_counter()
        metrics = {name: panel.measure(model, encoder, device) for name, panel in validation.items()}
        selected = selection_metrics(metrics, args.sel_p2s_weight, history[0]["sel_score"] if history else None)
        score, baseline = selected["sel_score"], selected["step0_sel_score"]
        new_best = best is None or score > best["sel_score"]
        write = new_best and (step > 0 or args.save_if_no_improve)
        entry = dict(step=step, metrics=metrics, **selected, **dev_stats,
                     step0_score=baseline, best_score=score if new_best else best["sel_score"],
                     improved_over_step0=score > baseline,
                     real_draws=step * b - drawn, synth_draws=drawn, unique_synth=unique,
                     val_sec=time.perf_counter() - t0, checkpoint_saved=write)
        history.append(entry)
        meta = {**provenance, **entry}
        if new_best:
            best = meta
        if write:
            save_checkpoint(path, model, config, meta)
            saved = True
        print(json.dumps(meta, allow_nan=False), flush=True)

    evaluate(0, 0, 0)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    loss_sum, last_step, clock = 0., 0, time.perf_counter()
    for step, directions, drawn, unique in sampler.batches(steps, b, args.synth_frac):
        progress = max(0., (step - warmup) / max(1, steps - warmup))
        lr = args.lr * min(1., step / warmup) * (0.05 + 0.475 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_sum = loss_sum + backward_batch(model, parent, directions, encoder, device, args)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        check = step % eval_every == 0 or step == steps
        if step in (1, 10) or step % 100 == 0 or check:
            value = float(loss_sum) / (step - last_step)
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite training loss")
            seconds = (time.perf_counter() - clock) / (step - last_step)
            print(f"fold={fold} step={step}/{steps} loss={value:.5f} sec_per_step={seconds:.3f} "
                  f"synth_draws={drawn} unique_synth={unique}", flush=True)
            loss_sum, last_step, clock = 0., step, time.perf_counter()
        if check:
            evaluate(step, drawn, unique)
            clock = time.perf_counter()

    if saved and soup:
        export_soup(path, soup, origin, args.soup_alpha)
    summary = dict(**dev_stats, best=best, history=history, parent=origin, completed_steps=steps,
                   improved_over_step0=best["improved_over_step0"], seconds=time.perf_counter() - start,
                   checkpoint=str(path) if saved else None, sha256=corpus.sha256(path) if saved else None,
                   soup_checkpoint=str(soup) if saved and soup else None,
                   soup_sha256=corpus.sha256(soup) if saved and soup else None)
    if device.type == "cuda":
        summary.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    corpus.save_json(path.with_suffix(".json"), summary)
    print(f"fold={fold} best_step={best['step']} saved={summary['checkpoint']} sha256={summary['sha256']}",
          flush=True)
    return summary


def augmentation_args(args):
    return {key: getattr(args, key) for key in
            ("inst_drop_prob", "inst_pool", "ce_jitter", "sparse_peak_prob",
             "sparse_k_min", "sparse_k_max", "int_jitter")}


def audit_fold(args, fold, real, hard, encoder, protected):
    sampler = Sampler(real, None, hard, fold, encoder, np.random.default_rng(args.seed + 137 * fold),
                      **augmentation_args(args))
    hits = sum(real.keys[i] in protected or real.raw[i] in protected for i in sampler.ids)
    if hits or not protected.issubset(sampler.blocked):
        raise ValueError("Protected training identity")
    p, s = sampler.draw(False)
    return dict(eligible_mols=len(sampler.ids), protected_overlap=hits, p2s_rows=len(p), s2p_rows=len(s))


@torch.inference_mode()
def verify_step0(model, encoder, panel, items, weight):
    """Certify non-saturation on CPU. An unscored competitor can only lower a truth's rank.

    Count unencodable truths as zero, exactly like reciprocal_rank. For each remaining
    query, give the truth rank one until a scored decoy proves a tighter upper bound.
    Try close isomers first. This never estimates MRR from a subset of queries.
    """
    start = time.perf_counter()
    sides = ("p2s", "s2p", "qtof_sparse_p2s")
    ceilings = np.zeros((len(items), 3))
    pairs = []
    for i, (y, groups, item) in enumerate(zip(panel.truth, panel.groups, items, strict=True)):
        t = int(y.argmax())
        valid = np.array([[v.stop > v.start for v in g] for g in groups])
        ceilings[i] = valid[t] & (valid.sum(0) >= 2)
        if not ceilings[i].any():
            continue
        fps = np.stack([morgan_packed(str(s)) for s in item["cand_smis"]])
        sims = tanimoto(fps[t], fps)
        for j in np.argsort(-sims, kind="stable"):
            if j == t:
                continue
            for side in (1, 2, 0):
                if ceilings[i, side] and valid[j, side] and (1 - weight if side == 1 else weight):
                    pairs.append((-sims[j], i, side, int(j), t))

    def bound():
        native, reverse, sparse = ceilings.mean(0)
        return float(selection_score(native, sparse, reverse, weight))

    def outcome():
        return dict(method="CPU FP32 rank upper bound", queries=len(items), compared_pairs=compared,
                    scored_rows=scored_rows, witnesses=witnesses, view_upper_bounds=dict(zip(sides, ceilings.mean(0).tolist())),
                    sel_score_upper_bound=bound(), ws60_ceiling=WS60_CEILING,
                    verified_below_ceiling=bound() < WS60_CEILING, seconds=time.perf_counter() - start)

    compared = scored_rows = 0
    witnesses, truth_lp = [], {}
    for _, i, side, j, t in sorted(pairs):
        if bound() < WS60_CEILING:
            break
        groups = panel.groups[i]
        key = i, side
        rows = panel.rows[groups[j][side]]
        n = len(rows)
        if key not in truth_lp:
            rows = rows + panel.rows[groups[t][side]]
        lp, _ = scores(*logits_for(model, rows, encoder, torch.device("cpu")))
        values = lp.double().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite step-0 log likelihood")
        if key not in truth_lp:
            truth_lp[key] = float(values[n:].mean())
        compared += 1
        scored_rows += len(rows)
        decoy = float(values[:n].mean())
        if decoy > truth_lp[key]:
            ceilings[i, side] = .5
            witnesses.append(dict(query=i, view=sides[side], truth_index=t, decoy_index=j,
                                  truth_lp=truth_lp[key], decoy_lp=decoy))
    result = outcome()
    if not result["verified_below_ceiling"]:
        raise RuntimeError(f"Step-0 non-saturation unproven: {result}")
    return result


def run(args):
    t0 = time.perf_counter()
    init, out, cache = (p.resolve() for p in (args.init_dir, args.out_dir, args.audit_dir))
    if out.is_relative_to(init) or cache.is_relative_to(init):
        raise ValueError("--out-dir and --audit-dir must stay outside --init-dir")
    if not args.audit_only and (out.exists() or args.out_dir.is_symlink()):
        raise FileExistsError(f"Choose a fresh --out-dir: {out}")
    if cache.is_relative_to(out):
        raise ValueError("Keep --audit-dir outside the fresh --out-dir")
    data = args.base / "data"
    vocab = json.loads((data / "s12_pm9/vocabulary.json").read_text())
    names = instrument_names(vocab)
    validate_pool(args.inst_pool, names)
    qtof = qtof_id(names)
    if qtof != 3:
        raise ValueError("PM9 QTOF must be instrument 3")
    dev_keys = {}
    sources, stats, packs, audit_id = corpus.purge_inputs(
        args.base, args.exclude_keys_csv, args.audit_dir, args.workers, dev_keys)
    truth = data / "clean_holdout_v2/truth_all.csv"
    roster = stats[str(truth)]
    if roster["rows"] != 733 or roster["explicit_keys"] != 733:
        raise ValueError("Expected the 733-key holdout roster")
    # Additional v19 blind candidates are identity-only. Keep the v18 digest intact.
    a1_path = data / "full_oof_stage/v57_bench/a1_152_5f_v57.parquet"
    if a1_path.exists():
        blind = corpus.pq.read_table(a1_path, columns=["v13_key"]).column(0).unique()
        sources[corpus.PANELS[2]].update(map(corpus.key14, blind.to_pylist()))
    print(f"audit_id={audit_id} sources={json.dumps(stats)}", flush=True)
    forbidden = set().union(*sources.values())
    real = RealPack(data, forbidden, args.audit_dir, args.workers)
    overlaps = query_overlaps(real.tp, sources)
    print(f"query_overlap={json.dumps(overlaps)}", flush=True)
    if len(overlaps[C3_DEV]["by_cohort"]) != 6 or any(overlaps[C3_DEV]["by_cohort"].values()):
        raise ValueError("Missing cohort or C3 query overlap")
    devs = select_devs(packs, sources, args.exclude_keys_csv, dev_keys,
                       blind_exclude_csv=args.blind_exclude_csv, sel_panel=args.sel_panel,
                       expand_aliases=real.expand_aliases)
    exclusions = set().union(*(sources[str(path)] for path in args.exclude_keys_csv))
    blind = real.expand_aliases(exclusions.union(sources[A1_BLIND]))
    real.expand_aliases(real.forbidden)
    hard = HardIsomers(real, args.slate_k)
    originals = devs[C3_DEV]
    devs[C3_DEV], dev_stats = expand_dev_slates(originals, hard.dev_pool, blind,
                                                args.dev_hard_k, cached_keys=dev_keys)
    if len(originals) != 176 or dev_stats["dev_roster_sha256"] != WS60_C3_SHA256:
        raise ValueError("The WS60 C3 query roster changed")
    # Keep new validation decoys out of both positive and negative training pools.
    for orig, item in zip(originals, devs[C3_DEV], strict=True):
        for smi in item["cand_smis"][len(orig["cand_smis"]):]:
            pair = chemistry(str(smi))[1:]
            real.forbidden.update(pair)
    real.expand_aliases(real.forbidden)
    print(json.dumps(dev_stats), flush=True)
    del packs, sources, dev_keys, forbidden
    synth = None
    if args.synth_frac:
        deny = real.expand_aliases(real.forbidden.union(real.keys, real.raw))
        synth = SyntheticPack(args.synth_dir, deny, audit_id,
                              args.expected_synth_mols, audit_only=args.audit_only)
        del deny

    base_path = data / WEIGHTS[args.arch]
    # The trusted PM9 base includes Python pathlib objects. Adapters use weights_only=True.
    state = torch.load(base_path, map_location="meta" if args.audit_only and not args.verify_step0 else "cpu",
                       mmap=zipfile.is_zipfile(base_path), weights_only=False)
    config, shapes = adapter_layout(args, state)
    identity = dict(arch=args.arch, audit_id=audit_id, pack_id=real.id_digest, base_sha256=corpus.sha256(base_path))
    os.environ["CASMI_TEACHER"] = str(data / WEIGHTS["t7"])
    sys.path[:0] = [str(args.base / "code/fm_src/runtime/source"),
                    str(args.base / "code/clean_code_v5/ver30_clean_core"), str(args.base / "code")]
    encoder = RowEncoder(args.arch, state, vocab, args.max_seq)
    parents, splits = {}, {}
    for fold in args.folds:
        if args.audit_only:
            splits[fold] = audit_fold(args, fold, real, hard, encoder, blind)
        parents[fold] = load_parent(resolve_parent(args, fold), config, shapes,
                                    dict(identity, fold=fold), args.init_stage,
                                    allow_v15_parent=args.allow_v15_parent, real=real,
                                    exclusions=exclusions)
    if len({(p["stage"], p["corpus_id"]) for p in parents.values()}) != 1:
        raise ValueError("Mixed parent stages or corpora across folds")
    validation = {name: Evaluation(items, encoder, qtof=qtof, dev_sparse_k=args.dev_sparse_k)
                  for name, items in devs.items()}
    panel = validation[C3_DEV]
    valid = [[int(row.start < row.stop) for row in groups[int(y.argmax())]]
             for y, groups in zip(panel.truth, panel.groups, strict=True)]
    audit = dict(**identity, **dev_stats, parents=parents, synth_mols=synth.n if synth else 0,
                 splits=splits, holdout=roster, holdout_sha256=corpus.sha256(truth),
                 dev_sparse_k=args.dev_sparse_k, sel_p2s_weight=args.sel_p2s_weight,
                 validation_rows=len(panel.rows), validation_tokens=sum(len(r[0]) for r in panel.rows),
                 encodable_truths=dict(zip(("p2s", "s2p", "qtof_sparse_p2s"), np.sum(valid, axis=0).tolist())),
                 pack_identity_mismatches=len(real.mismatches),
                 query_overlap=overlaps, qtof_id=qtof, **augmentation_args(args), sel_panel=args.sel_panel,
                 synth_manifest_sha256=synth.manifest_sha256 if synth else None,
                 synth_overlap=0 if synth else None, dev_sizes={k: len(v) for k, v in devs.items()},
                 audit_seconds=time.perf_counter() - t0)
    if args.verify_step0:
        audit["step0_check"] = {}
        for fold in args.folds:
            model, _, _ = parent_model(args, state, encoder, dict(identity, fold=fold), parents[fold], real, exclusions)
            audit["step0_check"][fold] = verify_step0(model, encoder, panel, devs[C3_DEV], args.sel_p2s_weight)
            del model
        audit["audit_seconds"] = time.perf_counter() - t0
    print(json.dumps(dict(audit=audit)), flush=True)
    if args.audit_only:
        return audit

    args.out_dir.mkdir(parents=True, exist_ok=False)
    if args.soup_alpha is not None:
        output_paths(args, args.folds[0])[1].parent.mkdir()
    corpus.save_json(args.out_dir / "audit.json", audit)
    return {fold: train_fold(args, state, encoder, real, synth, hard, validation,
                             dict(identity, fold=fold), parents[fold], exclusions, dev_stats) for fold in args.folds}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--arch", choices=list(WEIGHTS), required=True)
    ap.add_argument("--base", type=Path, default=corpus.BASE)
    ap.add_argument("--init-dir", type=Path, required=True)
    ap.add_argument("--init-stage", choices=STAGES, help="Otherwise infer from a unique parent")
    ap.add_argument("--init-glob", help="Relative glob with {arch}, {fold} and optionally {stage}")
    ap.add_argument("--out-dir", type=Path, help="New directory for the selected folds")
    ap.add_argument("--allow-v15-parent", action="store_true",
                    help="Allow real V15 parents after checking the measured training pool against exclusions")
    ap.add_argument("--soup-alpha", type=float, default=.5, help="Also export an FP16 blend with this weight on the child")
    ap.add_argument("--synth-dir", type=Path)
    ap.add_argument("--expected-synth-mols", type=int)
    ap.add_argument("--synth-frac", type=float, default=0., help="Fraction of molecules. 0 skips the corpus")
    ap.add_argument("--inst-drop-prob", type=float, default=0.5, help="Training replacement probability")
    ap.add_argument("--inst-pool", default="0,1,2,3", help="Comma-separated model instrument IDs")
    ap.add_argument("--sparse-peak-prob", type=float, default=.50)
    ap.add_argument("--sparse-k-min", type=int, default=10)
    ap.add_argument("--sparse-k-max", type=int, default=55)
    ap.add_argument("--int-jitter", type=float, default=.15)
    ap.add_argument("--dev-hard-k", type=int, default=48, help="Append isomers toward K. K <= 16 keeps WS60 slates")
    ap.add_argument("--dev-sparse-k", type=int, default=24)
    ap.add_argument("--sel-p2s-weight", type=float, default=.70)
    ap.add_argument("--ce-jitter", type=float, default=4., help="Training CE jitter half-width in eV")
    ap.add_argument("--audit-dir", type=Path)
    ap.add_argument("--audit-only", action="store_true", help="Verify data and parents on CPU, then exit")
    ap.add_argument("--verify-step0", action="store_true",
                    help="During CPU audit, prove a strict upper bound below the old selection ceiling")
    ap.add_argument("--exclude-keys-csv", type=Path, action="append", default=[])
    ap.add_argument("--blind-exclude-csv", type=Path, action="append", default=[],
                    help="Also remove an audited CSV from dev queries and decoys, even truth_all.csv")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=202026)
    ap.add_argument("--steps-per-fold", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=300, help="0 selects four checks after step 0")
    ap.set_defaults(sel_panel="c3_only", sel_mode="sparse", dev_inst_tta=True)
    ap.add_argument("--save-if-no-improve", "--save-init", action=argparse.BooleanOptionalAction,
                    default=True, help="Save the initial checkpoint before any updates")
    ap.add_argument("--batch-mols", type=int, default=2, help="Total molecules per optimizer step")
    ap.add_argument("--micro-mols", type=int, default=1, help="Whole slates per backward pass")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 12))
    ap.add_argument("--r", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=256.)
    ap.add_argument("--start-layer", type=int, help="6 for r316, 2 for the other decoders")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--max-seq", type=int, default=1280)
    ap.add_argument("--parent-kl", type=float, default=0.15)
    ap.add_argument("--slate-k", type=int, default=24)
    ap.add_argument("--nll-weight", type=float, default=0.12)
    for direction, norm, beta, weight in (("p2s", "none", 1., 1.), ("s2p", "per_token", 16., 1.5)):
        ap.add_argument(f"--{direction}-norm", choices=("per_token", "sqrt_len", "none"), default=norm)
        ap.add_argument(f"--{direction}-beta", type=float, default=beta)
        ap.add_argument(f"--margin-{direction}", type=float, default=1.5)
        ap.add_argument(f"--{direction}-weight", type=float, default=weight)
    args = ap.parse_args(argv)
    if args.verify_step0 and not args.audit_only:
        ap.error("--verify-step0 requires --audit-only")
    try:
        validate_sparse(args.sparse_peak_prob, args.sparse_k_min, args.sparse_k_max, args.int_jitter)
    except ValueError as exc:
        ap.error(str(exc))
    if args.dev_hard_k < 0 or args.dev_sparse_k < 1 or not 0 <= args.sel_p2s_weight <= 1:
        ap.error("Invalid dev K or selection weight")
    truth = args.base / "data/clean_holdout_v2/truth_all.csv"
    for paths in (args.exclude_keys_csv, args.blind_exclude_csv):
        if truth not in paths:
            paths.append(truth)
    try:
        args.inst_pool = [int(x) for x in args.inst_pool.split(",")]
        validate_pool(args.inst_pool, range(16))
    except ValueError:
        ap.error("--inst-pool requires distinct integer IDs in [0,15]")
    if not 0 <= args.inst_drop_prob <= 1 or args.ce_jitter < 0:
        ap.error("Invalid instrument replacement probability or CE jitter")
    if args.soup_alpha is not None and not 0 < args.soup_alpha < 1:
        ap.error("--soup-alpha must be strictly between 0 and 1")
    if (args.r, args.alpha) not in ((64, 128), (128, 256)):
        ap.error("Model /5 requires --r 64 --alpha 128 or --r 128 --alpha 256")
    if args.init_stage == "v15" and not args.allow_v15_parent:
        ap.error("--init-stage v15 requires --allow-v15-parent")
    try:
        args.folds = [int(x) for x in args.folds.split(",")]
    except ValueError:
        ap.error("--folds must be comma-separated integers")
    if len(set(args.folds)) != len(args.folds) or not set(args.folds).issubset(range(5)):
        ap.error("Choose distinct folds from 0 through 4")
    if args.start_layer is None:
        args.start_layer = 6 if args.arch == "r316" else 2
    if not 8 <= args.slate_k <= 32:
        ap.error("--slate-k must be in [8,32]")
    if not 0 <= args.synth_frac <= 1 or (args.expected_synth_mols is not None and args.expected_synth_mols < 1):
        ap.error("Invalid synthetic fraction or expected molecule count")
    if (any(isinstance(x, float) and not math.isfinite(x) for x in vars(args).values())
            or min(args.r, args.alpha, args.lr, args.max_seq, args.batch_mols, args.micro_mols,
                   args.workers, args.steps_per_fold, args.p2s_beta, args.s2p_beta) <= 0
            or min(args.seed, args.parent_kl, args.start_layer, args.eval_every, args.nll_weight,
                   args.margin_p2s, args.margin_s2p, args.p2s_weight, args.s2p_weight) < 0
            or not args.p2s_weight + args.s2p_weight):
        ap.error("Invalid training hyperparameters")
    args.out_dir = args.out_dir or args.base / f"runs/ws64_v215_sparse_deep/{args.arch}"
    args.synth_dir = args.synth_dir or args.base / "data/v19_synth_corpus_clean"
    args.audit_dir = args.audit_dir or args.base / "data/v18_synth_corpus/audit"
    return args


if __name__ == "__main__":
    run(parse_args())
