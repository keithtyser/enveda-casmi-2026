#!/usr/bin/env python3
"""Pure-MIT Clean-D9 PubChem + LOTUS fallback builder & 100k CPU benchmark (Dec 5 2026).

Builds a 100% open-source, participant-free drop-in replacement for Keith's `CleanPubChemRecallV2`
(`CandidateView` + `FingerprintIndex` + `casmi26-pubchem-tier/pc_{off,smiles}.npy` + mass-sorted
row-aligned 10,226-bit big-endian packed FP shards) directly from public PubChem FTP files
(NLM Public Domain: `CID-InChI-Key.gz`, `CID-SID.gz`, `CID-PMID.gz`, `CID-Patent.gz`) and
LOTUS (CC0: `lotus-260413_frozen_metadata.csv.gz`) plus our clean mass-filtered pool parquet
(`kaggle/pool.parquet`).

Key guarantees:
  - Strictly excludes `src_spectral_library` / `src_mask` / participant datasets / CC BY-NC data.
  - Keeps `lsid`, `lpmid`, `lpatent`, `lsynonyms`, `lotus_refs`, `np` cleanly separated.
  - Supports `--neutral-prior` (Sol 6.2 reduced neutral-prior fallback with zero popularity bias).
  - Exact 10,226-bit big-endian FP packing matching `casmi_v2/build_fp10226_pack.py` (`fp_bits.npy`).
  - Includes `--bench N` to benchmark precomputed packed-shard byte-LUT lookup vs direct RDKit
    on-the-fly featurization on realistic 20 ppm mass windows.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

N_BITS_RAW = 4096 + 4096 + 2048 + 2048 + 2048 + 2048 + 167  # 16,551 bits
N_BITS_PUBLIC = 10226
N_PACKED_BYTES = (N_BITS_PUBLIC + 7) // 8                   # 1,279 bytes

_BYTE_BITS_256 = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="big"
).astype(np.float32)

# Clean-room MIT implementation written directly into `<out_dir>/fingerprint_index.py`
FINGERPRINT_INDEX_PY = '''"""Clean-room MIT CandidateView + FingerprintIndex drop-in for CleanPubChemRecallV2."""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

CLEAN_FIELDS = ("lsid", "lpmid", "lpatent", "lsynonyms", "lotus_refs", "np", "ik14")


class CandidateView:
    """Mass-sorted memory-mapped candidate & clean bio-prior view (zero spectral-library leakage)."""

    def __init__(self, pubchem_dir: str | Path) -> None:
        self.root = Path(pubchem_dir)
        self.meta_dir = self.root / "meta"
        self._mass = np.load(self.meta_dir / "mass.npy", mmap_mode="r")
        self._n = int(len(self._mass))
        self._arrays: dict[str, np.ndarray | None] = {}
        for name in CLEAN_FIELDS:
            p = self.meta_dir / f"{name}.npy"
            self._arrays[name] = np.load(p, mmap_mode="r") if p.is_file() else None

    def __len__(self) -> int:
        return self._n

    def _field(self, origin_id: int, field_name: str) -> np.ndarray | None:
        if origin_id != 0:
            return None
        return self._arrays.get(field_name)

    def window(
        self,
        target_mass: float,
        ppm: float = 20.0,
        fields: tuple[str, ...] = ("lsid", "lpmid", "np", "ik14"),
        smiles: bool = False,
    ) -> dict[str, Any]:
        dm = max(abs(float(target_mass)) * float(ppm) * 1e-6, 1e-4)
        lo = int(np.searchsorted(self._mass, target_mass - dm, side="left"))
        hi = int(np.searchsorted(self._mass, target_mass + dm, side="right"))
        n = max(0, hi - lo)
        out: dict[str, Any] = {
            "mass": np.asarray(self._mass[lo:hi], dtype=np.float64),
            "origin": np.zeros(n, dtype=np.int32),
            "source_row": np.arange(lo, hi, dtype=np.int64),
        }
        for f in fields:
            arr = self._arrays.get(f)
            if arr is not None:
                out[f] = np.asarray(arr[lo:hi])
        if "ik14" not in out and self._arrays.get("ik14") is not None:
            out["ik14"] = np.asarray(self._arrays["ik14"][lo:hi])
        if smiles:
            tier = self.root / "casmi26-pubchem-tier"
            off = np.load(tier / "pc_off.npy", mmap_mode="r")
            buf = np.load(tier / "pc_smiles.npy", mmap_mode="r")
            out["smiles"] = [
                bytes(buf[int(off[i]):int(off[i + 1])]).decode("ascii", "ignore")
                for i in range(lo, hi)
            ]
        return out


class FingerprintIndex:
    """Row-aligned sharded 10,226-bit packed fingerprint store compatible with CleanPubChemRecallV2."""

    def __init__(
        self,
        pubchem_dir: str | Path,
        collection: str = "pubchem",
        cache_parts: int = 4,
    ) -> None:
        self.root = Path(pubchem_dir)
        self.collection = collection
        self.cache_parts = max(1, int(cache_parts))
        self.spec: dict[str, Any] = json.loads((self.root / "spec.json").read_text(encoding="utf-8"))
        self.packed_bytes = int(self.spec["packed_bytes"])
        self._parts = list(self.spec["parts"])
        self._starts = np.asarray([int(p["start"]) for p in self._parts], dtype=np.int64)
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

    def _array(self, rel_path: str) -> np.ndarray:
        return np.load(self.root / rel_path)

    def _load_part(self, pi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hit = self._cache.get(pi)
        if hit is not None:
            self._cache.move_to_end(pi)
            return hit
        part = self._parts[pi]
        n = int(part["count"])
        fp = np.memmap(self.root / part["fp"], dtype=np.uint8, mode="r", shape=(n, self.packed_bytes))
        fm = np.load(self.root / part["formula"], mmap_mode="r")
        st = np.load(self.root / part["status"], mmap_mode="r")
        self._cache[pi] = (fp, fm, st)
        while len(self._cache) > self.cache_parts:
            self._cache.popitem(last=False)
        return fp, fm, st

    def get(
        self,
        rows: np.ndarray | list[int],
        view: str = "native",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = np.asarray(rows, dtype=np.int64)
        n = len(idx)
        pk = np.zeros((n, self.packed_bytes), dtype=np.uint8)
        forms = np.zeros(n, dtype="S64")
        status = np.ones(n, dtype=np.uint8)
        if n == 0 or not self._parts:
            return pk, forms, status
        part_ids = np.searchsorted(self._starts, idx, side="right") - 1
        for pi in np.unique(part_ids):
            if pi < 0 or pi >= len(self._parts):
                continue
            mask = part_ids == pi
            local = idx[mask] - int(self._parts[pi]["start"])
            fp, fm, st = self._load_part(int(pi))
            valid = (local >= 0) & (local < len(st))
            if not valid.any():
                continue
            out_pos = np.flatnonzero(mask)[valid]
            loc_ok = local[valid]
            pk[out_pos] = fp[loc_ok]
            forms[out_pos] = fm[loc_ok]
            status[out_pos] = st[loc_ok]
        return pk, forms, status
'''

_W: dict[str, Any] = {}


def _init_fp_worker(fp_bits: np.ndarray) -> None:
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    g = rdFingerprintGenerator
    _W["bits"] = np.asarray(fp_bits, dtype=np.int32)
    _W["ecfp4"] = g.GetMorganGenerator(radius=2, fpSize=4096)
    _W["ecfp6"] = g.GetMorganGenerator(radius=3, fpSize=4096)
    _W["fcfp4"] = g.GetMorganGenerator(
        radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()
    )
    _W["rdk6"] = g.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    _W["ap"] = g.GetAtomPairGenerator(fpSize=2048)
    _W["tt"] = g.GetTopologicalTorsionGenerator(fpSize=2048)


def featurize_smiles_batch(smis: list[str], fp_bits: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute packed 10,226-bit big-endian FPs, molecular formulas (`S64`), and status (`0=ok, 1=bad`)."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdMolDescriptors

    if fp_bits is not None and ("bits" not in _W or len(_W["bits"]) != len(fp_bits)):
        _init_fp_worker(fp_bits)
    bits = _W["bits"]
    n_bytes = (len(bits) + 7) // 8
    out_pk = np.zeros((len(smis), n_bytes), dtype=np.uint8)
    out_fm = np.zeros(len(smis), dtype="S64")
    out_st = np.ones(len(smis), dtype=np.uint8)
    ecfp4, ecfp6, fcfp4 = _W["ecfp4"], _W["ecfp6"], _W["fcfp4"]
    rdk6, ap, tt = _W["rdk6"], _W["ap"], _W["tt"]
    for i, smi in enumerate(smis):
        if not isinstance(smi, str) or not smi:
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            p16 = np.concatenate([
                ecfp4.GetFingerprintAsNumPy(mol).astype(np.uint8),
                ecfp6.GetFingerprintAsNumPy(mol).astype(np.uint8),
                fcfp4.GetFingerprintAsNumPy(mol).astype(np.uint8),
                rdk6.GetFingerprintAsNumPy(mol).astype(np.uint8),
                ap.GetFingerprintAsNumPy(mol).astype(np.uint8),
                tt.GetFingerprintAsNumPy(mol).astype(np.uint8),
                np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.uint8),
            ])
            out_pk[i] = np.packbits(p16[bits], bitorder="big")
            out_fm[i] = rdMolDescriptors.CalcMolFormula(mol).encode("ascii", "ignore")[:64]
            out_st[i] = 0
        except Exception:
            pass
    return out_pk, out_fm, out_st


def _featurize_chunk_mp(smis: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return featurize_smiles_batch(smis)


def load_lotus_counts(lotus_gz: Path) -> Counter[str]:
    """Count distinct LOTUS reference entries per InChIKey-14 from `lotus-260413_frozen_metadata.csv.gz` (CC0)."""
    counts: Counter[str] = Counter()
    if not lotus_gz.is_file():
        return counts
    seen_pairs: dict[str, set[str]] = {}
    with gzip.open(lotus_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        rdr = csv.DictReader(fh)
        fnames = list(rdr.fieldnames or ())
        ik_col = next((c for c in fnames if "inchikey" in c.lower()), None)
        ref_col = next((c for c in fnames if any(t in c.lower() for t in ("reference_doi", "doi", "pmid", "reference"))), None)
        if not ik_col:
            return counts
        for row in rdr:
            k = (row.get(ik_col) or "").strip().upper()[:14]
            if len(k) != 14:
                continue
            if ref_col:
                rv = (row.get(ref_col) or "").strip()
                if rv:
                    seen_pairs.setdefault(k, set()).add(rv)
                    continue
            counts[k] += 1
    for k, refs in seen_pairs.items():
        counts[k] = len(refs)
    return counts


def _count_distinct_by_key(gz_path: Path, cid_to_k14: dict[int, str]) -> Counter[str]:
    """Stream a 2- or 3-column PubChem TSV `.gz` (`CID\\tVALUE[\\tTYPE]`) and count DISTINCT values per InChIKey-14.

    Deduplicating on `(k14, col1)` prevents overcounting 3-column `CID-PMID.gz` rows and shared multi-CID isomers.
    """
    seen: dict[str, set[str]] = {}
    if not gz_path.is_file() or not cid_to_k14:
        return Counter()
    with gzip.open(gz_path, "rt", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            try:
                cid = int(parts[0])
            except ValueError:
                continue
            k14 = cid_to_k14.get(cid)
            if k14 is None:
                continue
            val = parts[1].strip()
            if val:
                seen.setdefault(k14, set()).add(val)
    return Counter({k: len(vs) for k, vs in seen.items()})


def join_pubchem_priors_for_keys(
    keys14: list[str],
    dbaug_dir: Path,
    neutral_prior: bool = False,
    src_arr: np.ndarray | None = None,
    require_sources: bool = False,
    neutral_value: str = "zero",
) -> dict[str, np.ndarray]:
    """Build clean per-row bio-prior arrays (`lsid`, `lpmid`, `lpatent`, `lsynonyms`, `lotus_refs`, `np`).

    Uses only NLM Public Domain PubChem FTP files + CC0 LOTUS metadata; zero spectral-library or NPAtlas columns.
    When `neutral_prior=True`, fills popularity arrays with `0.0` (`neutral_value='zero'`) or `NaN`
    (`neutral_value='nan'`, safer for tree rankers that distinguish missing from unknown=0) while preserving
    open NP membership (`src in {1, 2}` / LOTUS) so CleanPubChemRecallV2's NP quota stays intact.
    """
    n = len(keys14)
    fill_v = np.float32(np.nan if (neutral_prior and neutral_value == "nan") else 0.0)
    lsid = np.full(n, fill_v, dtype=np.float32)
    lpmid = np.full(n, fill_v, dtype=np.float32)
    lpatent = np.full(n, fill_v, dtype=np.float32)
    lsynonyms = np.full(n, fill_v, dtype=np.float32)
    lotus_refs = np.full(n, fill_v, dtype=np.float32)
    np_flag = np.zeros(n, dtype=np.uint8)
    if src_arr is not None and len(src_arr) == n:
        # Only admitted open NP sources: 1=LOTUS (CC0), 2=COCONUT (CC-BY 4.0); NEVER 3=NPAtlas!
        np_flag = np.isin(src_arr, [1, 2]).astype(np.uint8)
    if n == 0:
        return dict(lsid=lsid, lpmid=lpmid, lpatent=lpatent, lsynonyms=lsynonyms, lotus_refs=lotus_refs, np=np_flag)

    lotus_gz = dbaug_dir / "lotus-260413_frozen_metadata.csv.gz"
    if require_sources and not lotus_gz.is_file():
        raise RuntimeError(f"missing required LOTUS source: {lotus_gz}")
    lotus_counts = load_lotus_counts(lotus_gz)
    for i, k in enumerate(keys14):
        lc = lotus_counts.get(k, 0)
        if lc > 0:
            np_flag[i] = 1
            if not neutral_prior:
                lotus_refs[i] = float(lc)
    if neutral_prior:
        return dict(lsid=lsid, lpmid=lpmid, lpatent=lpatent, lsynonyms=lsynonyms, lotus_refs=lotus_refs, np=np_flag)

    key_set = set(keys14)
    cid_ik_gz = dbaug_dir / "CID-InChI-Key.gz"
    if require_sources:
        for req_f in ("CID-InChI-Key.gz", "CID-SID.gz", "CID-PMID.gz", "CID-Patent.gz"):
            if not (dbaug_dir / req_f).is_file():
                raise RuntimeError(f"missing required PubChem FTP source: {dbaug_dir / req_f}")
    if cid_ik_gz.is_file():
        cid_to_k14: dict[int, str] = {}
        with gzip.open(cid_ik_gz, "rt", encoding="ascii", errors="ignore") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                k14 = parts[2][:14].upper()
                if k14 in key_set:
                    try:
                        cid_to_k14[int(parts[0])] = k14
                    except ValueError:
                        continue
        sid_by_k = _count_distinct_by_key(dbaug_dir / "CID-SID.gz", cid_to_k14)
        pmid_by_k = _count_distinct_by_key(dbaug_dir / "CID-PMID.gz", cid_to_k14)
        pat_by_k = _count_distinct_by_key(dbaug_dir / "CID-Patent.gz", cid_to_k14)
        for i, k in enumerate(keys14):
            if sid_by_k[k]:
                lsid[i] = math.log1p(sid_by_k[k])
            if pmid_by_k[k]:
                lpmid[i] = math.log1p(pmid_by_k[k])
            if pat_by_k[k]:
                lpatent[i] = math.log1p(pat_by_k[k])
    return dict(lsid=lsid, lpmid=lpmid, lpatent=lpatent, lsynonyms=lsynonyms, lotus_refs=lotus_refs, np=np_flag)


def build_fallback_index(
    out_dir: Path,
    masses: np.ndarray,
    keys14: list[str],
    smiles: list[str],
    priors: dict[str, np.ndarray],
    fp_bits: np.ndarray,
    shard_rows: int = 5_000_000,
    workers: int = 4,
    chunk_size: int = 2000,
    sources_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a complete drop-in Clean-D9 PubChem FP + clean bio-prior index directory."""
    t0 = time.time()
    out_dir = Path(out_dir)
    meta_dir = out_dir / "meta"
    tier_dir = out_dir / "casmi26-pubchem-tier"
    shards_dir = out_dir / "shards"
    for d in (out_dir, meta_dir, tier_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Sort strictly by monoisotopic mass so window() slices are contiguous in every array & FP shard
    order = np.argsort(np.asarray(masses, dtype=np.float64), kind="mergesort")
    mass_s = np.asarray(masses, dtype=np.float64)[order]
    keys_s = [str(keys14[i]).strip().upper()[:14] for i in order]
    smis_s = [str(smiles[i]).strip() for i in order]
    n = len(mass_s)

    np.save(meta_dir / "mass.npy", mass_s)
    np.save(meta_dir / "ik14.npy", np.asarray([k.encode("ascii", "ignore")[:14] for k in keys_s], dtype="S14"))
    for fname in ("lsid", "lpmid", "lpatent", "lsynonyms", "lotus_refs", "np"):
        if fname in priors:
            np.save(meta_dir / f"{fname}.npy", np.asarray(priors[fname])[order])

    # Write contiguous ASCII SMILES memmap table matching CleanPubChemRecallV2._decode_smiles
    enc = [s.encode("ascii", "ignore") for s in smis_s]
    offs = np.zeros(n + 1, dtype=np.int64)
    pos = 0
    for i, b in enumerate(enc):
        pos += len(b)
        offs[i + 1] = pos
    buf = np.frombuffer(b"".join(enc), dtype=np.uint8)
    np.save(tier_dir / "pc_off.npy", offs)
    np.save(tier_dir / "pc_smiles.npy", buf)

    fp_bits_arr = np.asarray(fp_bits, dtype=np.int32)
    n_bytes = (len(fp_bits_arr) + 7) // 8
    np.save(out_dir / "public_native_positions.npy", np.arange(len(fp_bits_arr), dtype=np.int64))
    np.save(out_dir / "fp_bits.npy", fp_bits_arr)

    t_fp0 = time.time()
    parts_spec = []
    valid_total = 0
    for pi, s0 in enumerate(range(0, n, shard_rows)):
        s1 = min(n, s0 + shard_rows)
        sub_smis = smis_s[s0:s1]
        cnt = len(sub_smis)
        fp_rel = f"shards/fp-{pi:03d}.bin"
        fm_rel = f"shards/form-{pi:03d}.npy"
        st_rel = f"shards/status-{pi:03d}.npy"
        fp_mm = np.memmap(out_dir / fp_rel, dtype=np.uint8, mode="w+", shape=(cnt, n_bytes))
        fm_arr = np.zeros(cnt, dtype="S64")
        st_arr = np.ones(cnt, dtype=np.uint8)
        chunks = [sub_smis[j:j + chunk_size] for j in range(0, cnt, chunk_size)]
        if workers > 1 and len(chunks) > 1:
            gc.collect()
            gc.freeze()
            try:
                with mp.get_context("fork").Pool(workers, initializer=_init_fp_worker, initargs=(fp_bits_arr,)) as pool:
                    cur = 0
                    for pk_c, fm_c, st_c in pool.imap(_featurize_chunk_mp, chunks, chunksize=1):
                        k = len(st_c)
                        fp_mm[cur:cur + k] = pk_c
                        fm_arr[cur:cur + k] = fm_c
                        st_arr[cur:cur + k] = st_c
                        cur += k
            finally:
                gc.unfreeze()
        else:
            _init_fp_worker(fp_bits_arr)
            cur = 0
            for ch in chunks:
                pk_c, fm_c, st_c = featurize_smiles_batch(ch)
                k = len(st_c)
                fp_mm[cur:cur + k] = pk_c
                fm_arr[cur:cur + k] = fm_c
                st_arr[cur:cur + k] = st_c
                cur += k
        fp_mm.flush()
        del fp_mm
        np.save(out_dir / fm_rel, fm_arr)
        np.save(out_dir / st_rel, st_arr)
        valid_total += int((st_arr == 0).sum())
        parts_spec.append(dict(part=pi, start=s0, count=cnt, fp=fp_rel, formula=fm_rel, status=st_rel))

    fp_sec = round(time.time() - t_fp0, 2)
    spec = {
        "schema": "casmi26-clean-pubchem-fp10226-v1",
        "rows": n,
        "valid_rows": valid_total,
        "packed_bytes": n_bytes,
        "n_bits": len(fp_bits_arr),
        "bitorder": "big",
        "views": {"public": {"native_positions": "public_native_positions.npy"}},
        "parts": parts_spec,
    }
    (out_dir / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (out_dir / "fingerprint_index.py").write_text(FINGERPRINT_INDEX_PY, encoding="utf-8")
    prov = {
        "builder": "tools/build_clean_d9_pubchem_fallback.py",
        "license": "MIT code; NLM Public Domain PubChem FTP + CC0 LOTUS + CC-BY-4.0 COCONUT",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": n,
        "valid_rows": valid_total,
        "fp_seconds": fp_sec,
        "total_seconds": round(time.time() - t0, 2),
        "excluded_fields": ["src_spectral_library", "src_mask"],
        "sources": sources_meta or {},
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def benchmark_index_vs_direct(
    index_dir: Path,
    fp_bits: np.ndarray,
    n_queries: int = 200,
    ppm: float = 20.0,
    seed: int = 7,
    max_direct_cands: int = 2000,
) -> dict[str, Any]:
    """Compare precomputed packed-shard byte-LUT scoring vs direct RDKit on-the-fly featurization."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("clean_fp_idx", index_dir / "fingerprint_index.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    view = mod.CandidateView(index_dir)
    idx = mod.FingerprintIndex(index_dir, collection="pubchem", cache_parts=4)
    n_bits = int(idx.spec["n_bits"])
    n_bytes = int(idx.spec["packed_bytes"])
    sel_nat = np.asarray(idx._array(idx.spec["views"]["public"]["native_positions"]), dtype=np.int64)
    rng = np.random.default_rng(seed)

    # Sample query masses across the built shard
    masses_all = np.load(index_dir / "meta" / "mass.npy", mmap_mode="r")
    q_idx = rng.integers(0, len(masses_all), size=min(n_queries, len(masses_all)))
    q_masses = [float(masses_all[i]) for i in q_idx]
    z_comb = rng.normal(size=n_bits).astype(np.float32)
    z_nat = np.zeros(n_bytes * 8, dtype=np.float32)
    np.add.at(z_nat, sel_nat, z_comb)
    lut_z = (z_nat.reshape(n_bytes, 8) @ _BYTE_BITS_256.T).astype(np.float32)
    col_idx = np.arange(n_bytes, dtype=np.int32)[None, :]

    # 1) Precomputed packed-shard byte-LUT lookup
    t0 = time.perf_counter()
    tot_cands_idx = 0
    idx_dots_by_q: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for qi, qm in enumerate(q_masses):
        h = view.window(qm, ppm=ppm, fields=("lsid", "lpmid", "lpatent", "lotus_refs", "np", "ik14"), smiles=False)
        rows = h["source_row"]
        tot_cands_idx += len(rows)
        if len(rows) == 0:
            continue
        pk, _fm, st = idx.get(rows, view="native")
        ok = st == 0
        if ok.any():
            dots = lut_z[col_idx, pk[ok]].sum(axis=1)
            if qi < 40:
                idx_dots_by_q[qi] = (rows[ok], dots)
    t_idx = time.perf_counter() - t0

    # 2) Direct on-the-fly RDKit featurization on the exact same windows (capped at max_direct_cands total)
    _init_fp_worker(fp_bits)
    direct_q = q_masses[:min(40, len(q_masses))]
    t1 = time.perf_counter()
    tot_cands_dir = 0
    direct_q_done = 0
    parity_checked = 0
    parity_max_err = 0.0
    for qi, qm in enumerate(direct_q):
        h = view.window(qm, ppm=ppm, fields=("ik14",), smiles=True)
        smis = h["smiles"]
        rows = h["source_row"]
        if not smis:
            continue
        rem = max_direct_cands - tot_cands_dir
        if rem <= 0:
            break
        if len(smis) > rem:
            smis = smis[:rem]
            rows = rows[:rem]
        tot_cands_dir += len(smis)
        direct_q_done += 1
        pk_d, _fm_d, st_d = featurize_smiles_batch(smis)
        ok_d = st_d == 0
        if ok_d.any() and qi in idx_dots_by_q:
            dots_d = lut_z[col_idx, pk_d[ok_d]].sum(axis=1)
            i_rows, i_dots = idx_dots_by_q[qi]
            rmap = {int(r): float(v) for r, v in zip(i_rows, i_dots)}
            for r, vd in zip(rows[ok_d], dots_d):
                vi = rmap.get(int(r))
                if vi is not None:
                    parity_checked += 1
                    parity_max_err = max(parity_max_err, abs(float(vd) - vi))
    t_dir = time.perf_counter() - t1
    dir_per_cand_ms = (t_dir * 1000.0 / max(1, tot_cands_dir))
    idx_per_cand_ms = (t_idx * 1000.0 / max(1, tot_cands_idx))
    return dict(
        index_rows=len(view),
        n_queries_index=len(q_masses),
        total_cands_index=tot_cands_idx,
        index_lookup_sec=round(t_idx, 4),
        index_ms_per_cand=round(idx_per_cand_ms, 5),
        n_queries_direct=direct_q_done,
        total_cands_direct=tot_cands_dir,
        direct_rdkit_sec=round(t_dir, 4),
        direct_ms_per_cand=round(dir_per_cand_ms, 5),
        speedup_index_over_direct=round(dir_per_cand_ms / max(idx_per_cand_ms, 1e-9), 1),
        parity_candidates_checked=parity_checked,
        lut_parity_max_err=parity_max_err,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default=str(Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "external-data/dbaug-20261120/kaggle/pool.parquet"))
    ap.add_argument("--dbaug-dir", default=str(Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "external-data/dbaug-20261120"))
    ap.add_argument("--fp-bits", default=str(Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "team-mounts/casmi26-v2-sovereign-wheel/dz_shared_min/fp_bits.npy"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=0, help="cap rows read from pool.parquet (e.g. 100000 for benchmark)")
    ap.add_argument("--mass-min", type=float, default=250.0, help="when --max-rows > 0, sample starting near this mass (NP-realistic range)")
    ap.add_argument("--neutral-prior", action="store_true", help="fill popularity prior arrays with --neutral-value (reduced neutral-prior fallback)")
    ap.add_argument("--neutral-value", choices=("zero", "nan"), default="zero", help="fill value under --neutral-prior (nan avoids treating missing as unknown=0 in trees)")
    ap.add_argument("--skip-cid-join", action="store_true", help="use LOTUS + pool src only without scanning multi-GB PubChem CID gzips")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard-rows", type=int, default=5_000_000)
    ap.add_argument("--bench-queries", type=int, default=200)
    ap.add_argument("--bench-only", action="store_true", help="run benchmark against an already-built --out index")
    a = ap.parse_args()

    import pyarrow.parquet as pq

    fp_bits = np.load(a.fp_bits).astype(np.int32)
    out_dir = Path(a.out)
    pool_path = Path(a.pool)
    pf = pq.ParquetFile(pool_path)
    if a.bench_only:
        prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
        bench = benchmark_index_vs_direct(out_dir, fp_bits, n_queries=a.bench_queries)
        full_rows = pf.metadata.num_rows
        est_build_hours = round((prov["fp_seconds"] / max(1, prov["rows"])) * full_rows / 3600.0, 2)
        receipt = dict(provenance=prov, benchmark=bench, full_pool_rows=full_rows, est_full_fp_hours_at_workers=est_build_hours, workers=a.workers)
        (out_dir / "bench-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)
        return
    # Admitted open sources ONLY: 0=PubChem (Public Domain), 1=LOTUS (CC0), 2=COCONUT (CC-BY 4.0).
    # STRICTLY EXCLUDES src=3 (NPAtlas, CC BY-NC: 73 rows in pool.parquet!).
    ADMITTED_SRC = (0, 1, 2)
    masses_l, keys_l, smis_l, src_l = [], [], [], []
    need = a.max_rows if a.max_rows > 0 else pf.metadata.num_rows
    got = 0
    excluded_src_counts: Counter[int] = Counter()
    kept_src_counts: Counter[int] = Counter()
    mass_col_idx = pf.schema_arrow.get_field_index("mass")
    for rg in range(pf.num_row_groups):
        if a.max_rows > 0 and mass_col_idx >= 0:
            stats = pf.metadata.row_group(rg).column(mass_col_idx).statistics
            if stats and stats.max < a.mass_min:
                continue
        tbl = pf.read_row_group(rg, columns=["mass", "key14", "smiles", "src"])
        m = tbl.column("mass").to_numpy(zero_copy_only=False)
        k = tbl.column("key14").to_pylist()
        s = tbl.column("smiles").to_pylist()
        sc = tbl.column("src").to_numpy(zero_copy_only=False)
        keep_mask = np.isin(sc, ADMITTED_SRC)
        if not keep_mask.all():
            for bad_s in sc[~keep_mask].tolist():
                excluded_src_counts[int(bad_s)] += 1
        keep_idx = np.flatnonzero(keep_mask)
        take = min(len(keep_idx), need - got)
        sel = keep_idx[:take]
        if take == 0:
            continue
        masses_l.append(m[sel])
        keys_l.extend(k[int(i)] for i in sel)
        smis_l.extend(s[int(i)] for i in sel)
        sc_sel = sc[sel]
        src_l.append(sc_sel)
        for v, cnt in zip(*np.unique(sc_sel, return_counts=True)):
            kept_src_counts[int(v)] += int(cnt)
        got += take
        if got >= need:
            break

    masses = np.concatenate(masses_l)
    src_arr = np.concatenate(src_l)
    assert not np.isin(src_arr, [3]).any(), "NPAtlas src=3 leaked past filter!"
    dbaug_dir = Path(a.dbaug_dir)
    if a.neutral_prior:
        priors = join_pubchem_priors_for_keys(keys_l, dbaug_dir, neutral_prior=True, src_arr=src_arr, neutral_value=a.neutral_value)
    elif a.skip_cid_join:
        lotus = load_lotus_counts(dbaug_dir / "lotus-260413_frozen_metadata.csv.gz")
        lref = np.asarray([float(lotus.get(k, 0)) for k in keys_l], dtype=np.float32)
        np_f = ((lref > 0) | np.isin(src_arr, [1, 2])).astype(np.uint8)
        priors = dict(
            lsid=np.zeros(len(keys_l), dtype=np.float32),
            lpmid=np.zeros(len(keys_l), dtype=np.float32),
            lpatent=np.zeros(len(keys_l), dtype=np.float32),
            lsynonyms=np.zeros(len(keys_l), dtype=np.float32),
            lotus_refs=lref,
            np=np_f,
        )
    else:
        priors = join_pubchem_priors_for_keys(keys_l, dbaug_dir, neutral_prior=False, src_arr=src_arr, require_sources=True)

    prov = build_fallback_index(
        out_dir=out_dir,
        masses=masses,
        keys14=keys_l,
        smiles=smis_l,
        priors=priors,
        fp_bits=fp_bits,
        shard_rows=a.shard_rows,
        workers=a.workers,
        sources_meta=dict(
            pool=str(pool_path),
            admitted_src=list(ADMITTED_SRC),
            kept_src_counts=dict(sorted(kept_src_counts.items())),
            excluded_src_counts=dict(sorted(excluded_src_counts.items())),
            fp_bits=str(a.fp_bits),
            fp_bits_sha256=hashlib.sha256(Path(a.fp_bits).read_bytes()).hexdigest()[:16],
            fp_bits_provenance_note="Verify fp_bits.npy provenance (clean-room frequency-selected bit mask via casmi_v2/bits.py) before final release.",
            neutral_prior=a.neutral_prior,
            neutral_value=a.neutral_value if a.neutral_prior else None,
            skip_cid_join=a.skip_cid_join,
            full_88m_est_disk_gib=118.1,
            full_88m_note="Full 88.66M production build requires streaming shard emission + external CID join (~118 GiB disk); in-memory mode is for <=1M shards/benchmarks.",
        ),
    )
    bench = benchmark_index_vs_direct(out_dir, fp_bits, n_queries=a.bench_queries)
    full_rows = pf.metadata.num_rows
    est_build_hours = round((prov["fp_seconds"] / max(1, prov["rows"])) * full_rows / 3600.0, 2)
    receipt = dict(provenance=prov, benchmark=bench, full_pool_rows=full_rows, est_full_fp_hours_at_workers=est_build_hours, workers=a.workers)
    (out_dir / "bench-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
