#!/usr/bin/env python3
"""Build the v18 clean-room FIORA-v2 corpus.

Run once with --prepare-only, then run --num-shards 2 --shard-id 0 and
--num-shards 2 --shard-id 1 on separate CUDA_VISIBLE_DEVICES. Both workers
use the same deterministic selection. The last worker publishes manifest.json.
Only load trusted local campaign pickles and checkpoints.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
import multiprocessing as mp
import os
import pathlib
from pathlib import Path
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

BASE = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
PANELS = ("val_np250_dev", "val_c3_dev200", "a1_152_tf012")
CONDITIONS = [(ion, ce) for ion in ("[M+H]+", "[M-H]-") for ce in (10, 20, 40)]
SCHEMA = "v18_clean_fiora_6x48_v1"
sys.modules.setdefault("pathlib._local", pathlib)
RDLogger.DisableLog("rdApp.*")


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash_stream(f)


def _hash_stream(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_npz(path, **arrays):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def key14(v):
    if isinstance(v, bytes):
        v = v.decode("ascii")
    s = str(v).strip().upper()
    if not re.fullmatch(r"[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?", s):
        raise ValueError("Malformed InChIKey in clean-room inputs")
    return s[:14]


@lru_cache(maxsize=1)
def enumerator():
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(1000)
    te.SetMaxTransforms(1000)
    te.SetReassignStereo(False)
    return te


def identities(mol):
    raw = key14(Chem.MolToInchiKey(mol))
    Chem.RemoveStereochemistry(mol)
    canonical = enumerator().Canonicalize(mol)
    return raw, key14(Chem.MolToInchiKey(canonical))


def _try_smiles_keys(smi):
    mol = Chem.MolFromSmiles(smi)
    return None if mol is None else identities(mol)


def smiles_keys(smi):
    pair = _try_smiles_keys(smi)
    if pair is None:
        raise ValueError("Unparseable exclusion structure")
    return pair


def exclusion_files(base, extra=()):
    data = base / "data"
    truth = sorted((data / "clean_holdout_v2").rglob("truth.csv"))
    if not truth:
        raise FileNotFoundError("No clean_holdout_v2/**/truth.csv files")
    files = [data / "v14_index/val_benchmarks.pkl",
             data / "full_oof_stage/bull250_v13.parquet",
             base / "runs/bull250_t1000_keys.parquet", *truth, *extra]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def key_field(name):
    name = name.lower().replace("-", "_")
    return (name in {"key", "key14", "keys", "truth_v13", "t1000", "ik", "vk", "v13",
                     "truth_key", "cand_keys", "cand_vks", "cand_v13s", "v13s", "cand_key",
                     "truth_vk", "mol_vk", "raw_key", "cand_v13", "mol_v13", "truth_t1000",
                     "cand_iks", "key_t1000", "v13_t1000"}
            or any(s in name.replace("_", "") for s in ("inchikey", "ik14", "v13key", "t1000key")))


def smiles_field(name):
    return name.lower() in {"smiles", "smi", "smis", "canonical_smiles", "truth_smiles",
                            "cand_smis", "cand_smiles", "cand_s2_texts", "isomeric_smiles"}


def field_values(value):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        yield from field_values(value.item())
    elif isinstance(value, (tuple, list, set, np.ndarray, pd.Series)):
        for elem in value:
            yield from field_values(elem)
    elif value is not None and not pd.isna(value) and str(value).strip():
        yield value.decode() if isinstance(value, bytes) else str(value).strip()


def collect_exclusions(files, packs, pool, dev_keys=None):
    """Read only identity fields from panels. Never filter by truth labels."""
    sources, stats = {}, {}

    def collect(name, rows):
        explicit, smiles_counts, keyed_counts = set(), Counter(), Counter()
        n = 0
        for n, row in enumerate(rows, 1):
            has_key = False
            row_smiles = []
            for col, value in row.items():
                if key_field(col):
                    for v in field_values(value):
                        explicit.add(key14(v))
                        has_key = True
                elif smiles_field(col):
                    for v in field_values(value):
                        row_smiles.append(v.rsplit("|", 1)[-1] if col == "cand_s2_texts" else v)
            if not has_key and not row_smiles:
                raise ValueError(f"{name} row {n} has no usable identity")
            smiles_counts.update(row_smiles)
            if has_key:
                keyed_counts.update(row_smiles)
        if not n:
            raise ValueError(f"Empty exclusion source {name}")
        keys = explicit.copy()
        ordered = sorted(smiles_counts)
        unparseable = unparseable_with_key = 0
        for smi, pair in zip(ordered, pool.imap(_try_smiles_keys, ordered, chunksize=32)):
            if pair is None:
                # candidate() also rejects these. Count repeats even though we parse once.
                unparseable += smiles_counts[smi]
                unparseable_with_key += keyed_counts[smi]
                if unparseable > 10:
                    raise ValueError(f"More than 10 unparseable SMILES in {name}")
                continue
            keys.update(pair)
            if dev_keys is not None and name in PANELS[:2]:
                dev_keys[smi] = pair
        if not keys:
            raise ValueError(f"No valid exclusion keys in {name}")
        stats[name] = dict(rows=n, explicit_keys=len(explicit), smiles=len(ordered), keys=len(keys),
                           unparseable_smiles=unparseable, unparseable_smiles_with_key=unparseable_with_key)
        sources[name] = keys

    for panel in PANELS:
        collect(panel, packs[panel])
    for i, path in enumerate(files[1:], 1):
        if path.suffix.lower() == ".parquet":
            cols = [c for c in pq.ParquetFile(path).schema.names if key_field(c) or smiles_field(c)]
            if not cols:
                raise ValueError(f"No key or SMILES columns in {path}")
            frame = pd.read_parquet(path, columns=cols)
        else:
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            if len(frame.columns) == 1 and not (key_field(frame.columns[0]) or smiles_field(frame.columns[0])):
                # A headerless list must not lose the first excluded molecule.
                if re.fullmatch(r"[A-Za-z]{14}(?:-[A-Za-z]{10}-[A-Za-z])?", frame.columns[0].strip()):
                    frame = pd.read_csv(path, dtype=str, header=None, keep_default_na=False)
                frame.columns = ["key"]
        collect(str(path), (dict(zip(frame.columns, row)) for row in frame.itertuples(index=False, name=None)))
        if i == 1:
            bull_size = len(frame)
        if i == 2 and len(frame) != bull_size:
            raise ValueError("Truncated or mismatched Bull250 key sidecar")
    return sources, stats


def load_pack_keys(tp):
    keys = []
    for name in ("mol_v13_key", "mol_raw_ik14"):
        vals = np.load(tp / (name + ".npy"), allow_pickle=False)
        keys.append([key14(v) for v in vals])
    if len(keys[0]) != len(keys[1]):
        raise ValueError("Clean pack key lengths differ")
    return keys


def _pack_identity(smi):
    try:
        return smiles_keys(smi)
    except (ValueError, RuntimeError, OverflowError):
        return "", ""


def verify_pack(tp, cache, workers, canonical, raw):
    """Check real SMILES once across all jobs. Quarantine inconsistent pack entries."""
    names = ("mol_smiles_ptr", "mol_smiles_bytes", "mol_v13_key", "mol_raw_ik14")
    paths = [tp / f"{name}.npy" for name in names]
    signature = digest([rdkit.__version__, sha256(__file__), *map(sha256, paths)])
    path = cache / f"pack-{signature}.npz"
    meta = path.with_suffix(".json")
    with locked(cache):
        if not meta.exists():
            ptr, buf = [np.load(p, mmap_mode="r") for p in paths[:2]]
            if len(ptr) != len(raw) + 1 or ptr[0] != 0 or ptr[-1] != len(buf) or np.any(ptr[1:] < ptr[:-1]):
                raise ValueError("Invalid pack SMILES offsets")
            smis = (bytes(buf[a:b]).decode() for a, b in zip(ptr, ptr[1:]))
            with worker_pool(workers) as pool:
                pairs = list(pool.imap(_pack_identity, smis, chunksize=64))
            save_npz(path, identities=np.asarray(pairs, dtype="S14"))
            save_json(meta, {"sha256": sha256(path)})
        if sha256(path) != json.loads(meta.read_text())["sha256"]:
            raise ValueError("Pack identity cache checksum mismatch")
        with np.load(path, allow_pickle=False) as z:
            actual = z["identities"].astype(str)
    if actual.shape != (len(raw), 2):
        raise ValueError("Incomplete pack audit")
    ok = (actual[:, 0] == raw) & (actual[:, 1] == canonical)
    quarantine = set(actual[~ok].ravel().tolist()) - {""}
    print(f"real_pack_checked={len(ok)} identity_mismatch={int((~ok).sum())}", flush=True)
    return ok, quarantine, signature


def candidate(record):
    """Compute both identities independently of the parquet metadata."""
    smi, np_score, in_train, supplied = record
    if not smi or "." in smi or any(c.isspace() for c in smi):
        return "invalid"
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None or not 1 <= m.GetNumAtoms() <= 160 or Chem.GetFormalCharge(m):
            return "invalid"
        atoms = [a.GetAtomicNum() for a in m.GetAtoms()]
        if 6 not in atoms or set(atoms) - {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}:
            return "nonorganic_or_unsupported"
        if any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in m.GetAtoms()):
            return "isotope_or_radical"
        mass = rdmd.CalcExactMolWt(m)
        if not 150 <= mass <= 1100:
            return "mass"
        raw, key = identities(m)
        flat = Chem.MolToSmiles(m, isomericSmiles=False)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        # Prefer NP sources and heteroatom-rich, moderately flexible drug-like structures.
        drug = (mass <= 550 and rdmd.CalcNumRotatableBonds(m) <= 10
                and 1 <= rdmd.CalcNumHBA(m) <= 10 and rdmd.CalcNumHBD(m) <= 5)
        return (key, raw, flat, mass, scaffold, np_score + float(drug), in_train, supplied)
    except (ValueError, RuntimeError, OverflowError):
        return "chemistry_failed"


def tier_records(path):
    available = pq.ParquetFile(path).schema.names
    fields = ["smiles", "in_train", "np_likeness", "in_open_np", "in_coconut", "in_npatlas", "in_lotus"]
    columns = [c for c in available if c in fields or key_field(c)]
    if "smiles" not in columns:
        raise ValueError("Tier-1 parquet requires smiles")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            def val(k):
                v = float(row.get(k) or 0)
                return v if math.isfinite(v) else 0.0
            np_hit = any(val(col) > 0 for col in fields[3:])
            priority = 2.0 * np_hit + max(-1.0, min(1.0, val("np_likeness")))
            supplied = tuple(key14(x) for c, v in row.items() if key_field(c) for x in field_values(v))
            yield (str(row["smiles"] or "").strip(), priority, val("in_train") > 0, supplied)


def select(tier, sources, stats, pool, seed):
    """Count overlapping source matches independently, then purge their union once."""
    lookup = defaultdict(list)
    for name, keys in sources.items():
        stats[name]["matched_rows"] = 0
        for k in keys:
            lookup[k].append(name)
    counts, eligible = Counter(), []
    for row in pool.imap(candidate, tier_records(tier), chunksize=64):
        counts["input_rows"] += 1
        if isinstance(row, str):
            counts[row] += 1
            continue
        key, raw, smi, mass, scaffold, score, in_train, supplied = row
        hits = {name for k in (key, raw, *supplied) for name in lookup.get(k, ())}
        for name in hits:
            stats[name]["matched_rows"] += 1
        if hits:
            counts["purged_union_rows"] += 1
        elif in_train:
            counts["other_in_train"] += 1
        else:
            eligible.append((score, key, raw, smi, mass, scaffold))
        if counts["input_rows"] % 50000 == 0:
            print("Tier-1 processed", counts["input_rows"], flush=True)
    # Deterministic shuffle breaks ties without depending on Python hash order.
    np.random.default_rng(seed).shuffle(eligible)
    eligible.sort(key=lambda r: -r[0])
    seen, depths, ranked = set(), Counter(), []
    for score, key, raw, smi, mass, scaffold in eligible:
        if key in seen or raw in seen:
            counts["duplicate_rows"] += 1
            continue
        seen.update((key, raw))
        ranked.append((depths[scaffold], -score, (key, raw, smi, mass, scaffold)))
        depths[scaffold] += 1
    ranked.sort(key=lambda r: r[:2])
    counts["eligible"] = len(ranked)
    counts["nonempty_scaffolds"] = len(depths) - int("" in depths)
    counts["remaining_forbidden_keys"] = len(seen.intersection(lookup))
    if counts["remaining_forbidden_keys"]:
        raise RuntimeError("Purge invariant failed")
    return [r[2] for r in ranked], dict(counts)


class CleanFiora:
    """Run the five clean FIORA-v2 folds on batches of distinct molecules."""

    energies = (10, 20, 40)

    def __init__(self, core_dir, checkpoint_dir, device, batch_size, floor):
        import sys
        from pathlib import Path

        import torch

        if batch_size < 1 or not 0 < floor <= 1:
            raise ValueError("Require positive batch_size and 0 < intensity floor <= 1")
        core = Path(core_dir).resolve()
        for name in ("clean_fiora_v2_infer.py", "clean_fiora_v2_model.py"):
            if not (core / name).is_file():
                raise FileNotFoundError(core / name)
        sys.path[:0] = [str(core), str(core.parent / "ver30_clean_trainers")]
        import clean_fiora_v2_model as fv
        from clean_fiora_v2_infer import load_fiora_v2_models

        self.fv = fv
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.floor = floor
        self.models, folds = load_fiora_v2_models(
            checkpoint_dir, self.device, tag="best", folds=range(5)
        )
        self.cfg = self.models[0].cfg
        if folds != list(range(5)) or any(m.cfg != self.cfg for m in self.models):
            raise ValueError("Expected all five FIORA-v2 folds with identical configurations")
        self.adducts = []
        for name in ("[M+H]+", "[M-H]-"):
            aid = fv.encode_adduct_str(name)
            label, mult, charge, shift, mode = fv.ADDUCT_SPEC[aid]
            if (label, mult, charge) != (name, 1, 1):
                raise ValueError(f"Unexpected FIORA-v2 adduct mapping for {name}")
            self.adducts.append((name, aid, shift, mode))

    def _predict(self, entries):
        """Reuse graph tensors for all six conditions and transfer the fold means once."""
        import torch

        fv = self.fv
        b = fv.collate_fiora_v2_entries(entries)
        b = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
             for k, v in b.items()}
        lengths = None
        predictions = []
        with torch.inference_mode(), torch.amp.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            for _, aid, _, mode in self.adducts:
                b["adduct_id"].fill_(aid)
                b["cond_meta"][:, 3].fill_(float(mode == fv.MODE_POS))
                b["cond_meta"][:, 4].fill_(float(mode == fv.MODE_NEG))
                for ce in self.energies:
                    b["cond_meta"][:, 0].fill_(ce / 100.0)
                    total = None
                    for model in self.models:
                        raw, sizes = model.forward_batch(b)
                        if lengths is None:
                            lengths = sizes
                        if lengths != sizes:
                            raise ValueError("Inconsistent FIORA-v2 channel layout")
                        # Match serving: average sqrt-intensity across folds, then merge.
                        if total is None:
                            total = raw.float()
                        else:
                            total.add_(raw.float())
                    predictions.append(total.div_(len(self.models)))
            return torch.stack(predictions).cpu().numpy(), lengths

    def simulate(self, smiles, masses):
        """Yield (input index, adduct, CE, m/z, relative intensity), sorted by m/z."""
        import numpy as np

        if len(smiles) != len(masses):
            raise ValueError("SMILES and exact mass counts differ")
        fv, cfg = self.fv, self.cfg
        for start in range(0, len(smiles), self.batch_size):
            entries, indices = [], []
            for i in range(start, min(start + self.batch_size, len(smiles))):
                graph = fv.enumerate_fiora_v2_cleavages(
                    str(smiles[i]), max_acyc_bonds=cfg.max_acyc_bonds,
                    max_ring_cuts=cfg.max_ring_cuts, max_seq2_cuts=cfg.max_seq2_cuts,
                )
                if graph is None:
                    continue
                mass = float(masses[i])
                if not np.isclose(graph["mol_exact_mass"], mass, atol=1e-4, rtol=0):
                    raise ValueError(f"FIORA-v2 neutral mass mismatch at input index {i}")
                # CE, ramp, CE known, positive, negative, neutral mass. _predict fills
                # the condition-specific fields before each forward pass.
                meta = np.array([0, 0, 1, 0, 0, mass / 1000.0], dtype=np.float32)
                entries.append({"cleav": graph, "adduct_id": 0, "cond_meta": meta})
                indices.append(i)
            if not entries:
                continue
            scores, lengths = self._predict(entries)
            if (len(lengths) != len(entries) or sum(lengths) != scores.shape[1]
                    or not np.isfinite(scores).all()):
                raise ValueError("Invalid FIORA-v2 predictions")
            offset = 0
            for i, entry, size in zip(indices, entries, lengths):
                row = 0
                for name, aid, shift, _ in self.adducts:
                    mz, mask = fv.compute_fiora_v2_channels(
                        entry["cleav"], float(masses[i]) + shift, aid
                    )
                    if len(mz) != size:
                        raise ValueError("FIORA-v2 channel count differs from theoretical masses")
                    for ce in self.energies:
                        pmz, pit = fv.merge_fiora_v2_channels_to_peaks(
                            mz, mask, scores[row, offset:offset + size],
                            min_rel_intensity=self.floor, top_k_peaks=48,
                        )
                        if len(pmz):
                            yield i, name, ce, pmz, pit
                        row += 1
                offset += size


@contextmanager
def locked(directory):
    """Share CPU preparation and atomic publication between workstation processes."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".v18.lock").open("a+b") as f:
        if sys.platform.startswith("linux"):
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def worker_pool(workers):
    if workers == 1:
        from contextlib import nullcontext
        class Serial:
            def imap(self, fn, iterable, chunksize=None):
                return map(fn, iterable)
        return nullcontext(Serial())
    return mp.get_context("spawn").Pool(workers)


def purge_inputs(base, extra, cache, workers, dev_keys=None):
    files = exclusion_files(base, extra)
    audit_id = digest([rdkit.__version__, sha256(__file__), [(str(p), sha256(p)) for p in files]])
    with files[0].open("rb") as f:
        packs = pickle.load(f)
    with locked(cache):
        path = cache / f"{audit_id}.npz"
        meta = path.with_suffix(".json")
        if meta.exists():
            info = json.loads(meta.read_text())
            if sha256(path) != info["sha256"]:
                raise ValueError("Purge cache checksum mismatch")
            stats = info["sources"]
            with np.load(path, allow_pickle=False) as z:
                sources = {k: set(z[str(i)].astype(str).tolist()) for i, k in enumerate(stats)}
                if dev_keys is not None:
                    dev_keys.update(zip(z["dev_smiles"].astype(str).tolist(), z["dev_pairs"].astype(str).tolist()))
        else:
            pairs = {} if dev_keys is None else dev_keys
            with worker_pool(workers) as pool:
                sources, stats = collect_exclusions(files, packs, pool, pairs)
            save_npz(path, dev_smiles=np.asarray(list(pairs), "S"), dev_pairs=np.asarray(list(pairs.values()), "S14"),
                     **{str(i): np.asarray(sorted(v), dtype="S14") for i, v in enumerate(sources.values())})
            save_json(meta, {"sha256": sha256(path), "sources": stats})
    return sources, stats, packs, audit_id


def prepare(args):
    out = args.out_dir
    sources, stats, packs, audit_id = purge_inputs(
        args.base, args.exclude_keys_csv, out / "audit", args.workers)
    del packs
    tp = args.base / "data/clean_train_pack_v5"
    pack_files = [tp / f"mol_{field}.npy" for field in ("v13_key", "raw_ik14")] if tp.exists() else []
    if pack_files and (tp / "mol_smiles_ptr.npy").exists():
        pack_files.extend([tp / "mol_smiles_ptr.npy", tp / "mol_smiles_bytes.npy"])
    signature = dict(audit_id=audit_id, tier_sha256=sha256(args.tier1_parquet),
                     pack_sha256=[sha256(p) for p in pack_files], seed=args.seed)
    cached = out / ("selection-" + digest(signature) + ".npz")
    meta = cached.with_suffix(".json")
    with locked(out):
        if not meta.exists():
            if pack_files:
                canonical, raw = load_pack_keys(tp)
                sources["real_pack"] = set(canonical).union(raw)
                if len(pack_files) == 4:
                    _, mismatched, _ = verify_pack(tp, out / "audit", args.workers, canonical, raw)
                    sources["real_pack"].update(mismatched)
                stats["real_pack"] = dict(rows=len(raw), keys=len(sources["real_pack"]))
            with worker_pool(args.workers) as pool:
                ordered, counts = select(args.tier1_parquet, sources, stats, pool, args.seed)
            if not ordered:
                raise ValueError(f"No eligible molecules after purge {counts}")
            keys, raw, smis, mass, scaffolds = zip(*ordered)
            save_npz(cached, key=np.asarray(keys, "S14"), raw=np.asarray(raw, "S14"),
                     smiles=np.asarray(smis, "S"), mass=np.asarray(mass, np.float64),
                     scaffold=np.asarray(scaffolds, "S"))
            save_json(meta, {**signature, "sources": stats, "counts": counts,
                             "rdkit": rdkit.__version__, "selection_sha256": sha256(cached)})
        info = json.loads(meta.read_text())
        if info["selection_sha256"] != sha256(cached):
            raise ValueError("Selection checksum mismatch")
    print(json.dumps(info, indent=2), flush=True)
    if info["counts"]["eligible"] < args.n_mols:
        raise ValueError("Requested more molecules than remain after purge")
    return cached, info


def synthesize(sim, arrays, ids):
    """Keep six complete views together. Never duplicate or zero-fill a missing spectrum."""
    n = len(ids)
    mz = np.zeros((n, 6, 48), np.float32)
    it = np.zeros((n, 6, 48), np.float16)
    lengths = np.zeros((n, 6), np.uint8)
    for i, ion, ce, x, y in sim.simulate(arrays["smiles"][ids].astype(str), arrays["mass"][ids]):
        j = CONDITIONS.index((ion, ce))
        k = len(x)
        if (not 1 <= k <= 48 or k != len(y) or lengths[i, j] or not np.isfinite(x).all()
                or not np.isfinite(y).all() or min(y) <= 0 or min(x) <= 0 or max(y) > 1.0001):
            raise ValueError("Invalid spectrum from FIORA")
        lengths[i, j], mz[i, j, :k], it[i, j, :k] = k, x, y
    ok = np.all(lengths > 0, axis=1)
    return {**{k: v[ids[ok]] for k, v in arrays.items()},
            "length": lengths[ok], "mz": mz[ok], "intensity": it[ok]}


def publish(args, run_id, settings, info, parts, attempted):
    out = args.out_dir
    workers = [out / f"{run_id}-shard-{i:04d}.json" for i in range(args.num_shards)]
    with locked(out):
        save_json(workers[args.shard_id], dict(run_id=run_id, shard_id=args.shard_id,
                                               parts=parts, attempted=attempted))
        if not all(p.is_file() for p in workers):
            print("Shard complete. Waiting for remaining shard manifests.", flush=True)
            return
        records = [json.loads(p.read_text()) for p in workers]
        parts = [p for w in records for p in w["parts"]]
        seen, scaffolds = set(), set()
        total = 0
        for part in parts:
            path = out / part["path"]
            if sha256(path) != part["sha256"]:
                raise ValueError("Shard checksum mismatch")
            with np.load(path, allow_pickle=False) as z:
                keys, raw = z["key"], z["raw"]
                for pair in zip(keys, raw):
                    if seen.intersection(pair):
                        raise ValueError("Duplicate synthetic key across shards")
                    seen.update(pair)
                total += len(keys)
                scaffolds.update(z["scaffold"].tolist())
        if total != args.n_mols:
            raise ValueError("Incomplete molecule count")
        manifest = dict(schema=SCHEMA, run_id=run_id, settings=settings, audit=info, parts=parts,
                        n_mols=total, n_spectra=total * 6, conditions=CONDITIONS,
                        nonempty_scaffolds=len(scaffolds - {b""}),
                        incomplete_molecules=sum(w["attempted"] for w in records) - total)
        save_json(out / "manifest.json", manifest)
        print(f"Published {total:,} molecules, {total * 6:,} spectra, "
              f"{manifest['nonempty_scaffolds']:,} nonempty scaffolds", flush=True)


def build(args):
    cached, info = prepare(args)
    if args.prepare_only:
        return
    checkpoints = [args.checkpoint_dir / f"fiora_v2_fold{i}_best_fp16.pt" for i in range(5)]
    settings = dict(selection=info["selection_sha256"], audit_id=info["audit_id"], n_mols=args.n_mols,
                    num_shards=args.num_shards, floor=args.floor, weights=[sha256(p) for p in checkpoints],
                    fiora=[sha256(args.core_dir / f"clean_fiora_v2_{s}.py") for s in ("infer", "model")])
    run_id = digest(settings)[:24]
    sim = CleanFiora(args.core_dir, args.checkpoint_dir, args.device, args.batch_size, args.floor)
    with np.load(cached, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    ids = np.arange(args.shard_id, len(arrays["key"]), args.num_shards)
    goal = len(range(args.shard_id, args.n_mols, args.num_shards))
    parts, attempted, done = [], 0, 0
    t0 = time.monotonic()
    while done < goal:
        take = ids[attempted:attempted + min(args.part_size, goal - done)]
        if not len(take):
            raise RuntimeError("Insufficient complete FIORA spectra. No partial manifest published.")
        chunk = synthesize(sim, arrays, take)
        attempted += len(take)
        n = len(chunk["key"])
        if not n:
            continue
        path = args.out_dir / f"{run_id}-{args.shard_id:04d}-{len(parts):05d}.npz"
        save_npz(path, **chunk)
        parts.append(dict(path=path.name, n_mols=n, sha256=sha256(path)))
        done += n
        rate = done / max(1e-9, time.monotonic() - t0)
        print(f"shard={args.shard_id} mols={done}/{goal} skipped={attempted-done} "
              f"mol/s={rate:.2f} ETA_min={(goal-done)/rate/60:.1f}", flush=True)
    publish(args, run_id, settings, info, parts, attempted)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--tier1-parquet", type=Path)
    ap.add_argument("--exclude-keys-csv", type=Path, action="append", default=[])
    ap.add_argument("--core-dir", type=Path)
    ap.add_argument("--checkpoint-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-mols", type=int, default=250000)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--part-size", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 24))
    ap.add_argument("--floor", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=182026)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if (not 0 <= args.shard_id < args.num_shards <= args.n_mols
            or min(args.workers, args.batch_size, args.part_size) < 1 or not 0 < args.floor <= 1):
        ap.error("Invalid shard ID, molecule count, worker count, batch size or intensity floor")
    args.tier1_parquet = args.tier1_parquet or args.base / "data/tier1_v34_clean_union.parquet"
    args.out_dir = args.out_dir or args.base / "data/v18_synth_corpus"
    args.core_dir = args.core_dir or args.base / "code/clean_code_v5/ver30_clean_core"
    args.checkpoint_dir = args.checkpoint_dir or (
        args.base / "codex16/input/casmi26-clean-models-v5/models/rus_clean_pack_v4/fiora_v2")
    build(args)


if __name__ == "__main__":
    main()
