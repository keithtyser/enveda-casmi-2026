#!/usr/bin/env python3
"""Rebuild drop-in clean Tier-1 natural-product/bio structure catalog directly from official
upstream CC0 / CC-BY / host-approved CC-BY-NC sources (ZERO participant mirror datasets!):

Sources (all direct official downloads with archived SHA256 hashes):
  1. COCONUT 2026-10 (`csv-10-2026.zip`, CC0 1.0)
  2. LOTUS frozen metadata (`lotus-260413_frozen_metadata.csv.gz`, CC0 1.0) — also provides
     exact `n_organisms` and `n_references` counts per canonical `v13_key`!
  3. ChEBI 3-stars (`chebi_3_stars.sdf.gz`, CC BY 4.0)
  4. LIPID MAPS (`LMSD.sdf.zip`, CC BY 4.0)
  5. NPAtlas (`NPAtlas_download.tsv`, CC BY-NC 4.0, host-approved thread #748882)
  6. Official PubChem FTP (`CID-InChI-Key.gz`, `CID-SID.gz`, `CID-PMID.gz`, `CID-Patent.gz`,
     public domain) — supplies exact `log1p_sid`, `log1p_pmid`, `log1p_patent` per matched key!

Outputs TWO drop-in parquets matching exact 20-column schema of `tier1_v30_pure_bio_no_megx.parquet`:
  - `tier1_clean_direct_bio.parquet` (includes NPAtlas CC BY-NC 4.0, `0` MEGx, `0` participant mirrors)
  - `tier1_clean_direct_strict_cc0_ccby.parquet` (drops NPAtlas-only rows, zeros `in_npatlas`)
  - `tier1_clean_direct_manifest.json` (source SHA256s, counts, licenses; zero IDs/SMILES/keys)
"""
from __future__ import annotations
import os

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

csv.field_size_limit(min(sys.maxsize, 1 << 28))
RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
IN_DIR = ROOT / "external-data/tier1_cc0_inputs"
LOTUS_GZ = ROOT / "external-data/dbaug-20261120/lotus-260413_frozen_metadata.csv.gz"
PC_DIR = ROOT / "external-data/dbaug-20261120"
OUT_DIR = NIGHT / "tier1_clean_direct"

sys.path.insert(0, str(ROOT / "fusion-20261204/code/runtime/source"))
from casmi.metric import metric_key, require_version  # noqa: E402


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _canon_chunk(smis: list[str]) -> list[tuple[str, str, str, str, float, str] | None]:
    """Return (raw_smi, v13_key, raw_ik14, canon_smi, exact_mass, formula) or None."""
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                out.append(None)
                continue
            if "." in s:
                fr = Chem.GetMolFrags(m, asMols=True)
                if fr:
                    m = max(fr, key=lambda x: x.GetNumHeavyAtoms())
            if m.GetNumHeavyAtoms() < 2:
                out.append(None)
                continue
            em = float(Descriptors.ExactMolWt(m))
            if not (25.0 <= em < 3000.0):
                out.append(None)
                continue
            fm = rdMolDescriptors.CalcMolFormula(m)
            Chem.RemoveStereochemistry(m)
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            rik = Chem.MolToInchiKey(m)[:14].upper()
            mk = metric_key(can)
            if not mk or len(mk) < 14:
                out.append(None)
                continue
            out.append((s, mk[:14].upper(), rik, can, em, fm))
        except Exception:
            out.append(None)
    return out


def _canon_map(raw_smis: set[str], workers: int) -> dict[str, tuple[str, str, str, float, str]]:
    sl = sorted(raw_smis)
    ch_sz = 2000
    chunks = [sl[i:i + ch_sz] for i in range(0, len(sl), ch_sz)]
    res: dict[str, tuple[str, str, str, float, str]] = {}
    with mp.Pool(processes=workers) as pool:
        for blk in pool.imap_unordered(_canon_chunk, chunks, chunksize=1):
            for it in blk:
                if it is not None:
                    res[it[0]] = it[1:]
    return res


def _read_sdf_smiles(stream) -> list[str]:
    out = []
    supp = Chem.ForwardSDMolSupplier(stream, sanitize=True, removeHs=True)
    for m in supp:
        if m is None:
            continue
        try:
            out.append(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))
        except Exception:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--skip-pubchem-ftp", action="store_true")
    a = ap.parse_args()

    require_version()
    t0 = time.time()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    coco_zip = IN_DIR / "csv-10-2026.zip"
    chebi_gz = IN_DIR / "chebi_3_stars.sdf.gz"
    lmsd_zip = IN_DIR / "LMSD.sdf.zip"
    npa_tsv = IN_DIR / "NPAtlas_download.tsv"
    for req in (coco_zip, LOTUS_GZ, chebi_gz, lmsd_zip, npa_tsv):
        assert req.is_file(), f"Missing official source: {req}"

    # 1. Read COCONUT 2026-10 (CC0)
    coco_smis: set[str] = set()
    coco_npl: dict[str, float] = {}
    with zipfile.ZipFile(coco_zip) as zf:
        cn = next(x for x in zf.namelist() if x.endswith(".csv"))
        with zf.open(cn) as fb:
            rdr = csv.DictReader(io.TextIOWrapper(fb, encoding="utf-8", errors="replace"))
            for row in rdr:
                sm = (row.get("canonical_smiles") or "").strip()
                if sm:
                    coco_smis.add(sm)
                    nv = row.get("np_likeness") or row.get("np_classifier_score") or ""
                    if nv:
                        try:
                            coco_npl[sm] = float(nv)
                        except ValueError:
                            pass
    print(f"[{time.time()-t0:.1f}s] COCONUT 2026-10: {len(coco_smis):,} unique raw SMILES", flush=True)

    # 2. Read LOTUS frozen metadata (CC0) + organism/reference counts per raw SMILES
    lotus_orgs: dict[str, set[str]] = defaultdict(set)
    lotus_refs: dict[str, set[str]] = defaultdict(set)
    lotus_smis: set[str] = set()
    with gzip.open(LOTUS_GZ, "rt", encoding="utf-8", errors="replace") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            sm = (row.get("structure_smiles_2D") or row.get("structure_smiles") or "").strip()
            if not sm:
                continue
            lotus_smis.add(sm)
            org = (row.get("organism_wikidata") or row.get("organism_name") or "").strip()
            ref = (row.get("reference_wikidata") or row.get("reference_doi") or "").strip()
            if org:
                lotus_orgs[sm].add(org)
            if ref:
                lotus_refs[sm].add(ref)
    print(f"[{time.time()-t0:.1f}s] LOTUS 260413: {len(lotus_smis):,} unique raw SMILES", flush=True)

    # 3. Read ChEBI 3-stars (CC BY 4.0)
    with gzip.open(chebi_gz, "rb") as fb:
        chebi_smis = set(_read_sdf_smiles(fb))
    print(f"[{time.time()-t0:.1f}s] ChEBI 3-stars: {len(chebi_smis):,} unique SMILES", flush=True)

    # 4. Read LIPID MAPS (CC BY 4.0)
    lmsd_smis: set[str] = set()
    with zipfile.ZipFile(lmsd_zip) as zf:
        sn = next(x for x in zf.namelist() if x.lower().endswith(".sdf"))
        with zf.open(sn) as fb:
            lmsd_smis = set(_read_sdf_smiles(fb))
    print(f"[{time.time()-t0:.1f}s] LIPID MAPS: {len(lmsd_smis):,} unique SMILES", flush=True)

    # 5. Read NPAtlas (CC BY-NC 4.0, host-approved #748882)
    npa_smis: set[str] = set()
    with npa_tsv.open("r", encoding="utf-8", errors="replace") as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for row in rdr:
            sm = (row.get("compound_smiles") or "").strip()
            if sm:
                npa_smis.add(sm)
    print(f"[{time.time()-t0:.1f}s] NPAtlas: {len(npa_smis):,} unique SMILES", flush=True)

    all_raw = coco_smis | lotus_smis | chebi_smis | lmsd_smis | npa_smis
    print(f"[{time.time()-t0:.1f}s] Canonicalizing {len(all_raw):,} union raw SMILES ({a.workers}w)...", flush=True)
    cmap = _canon_map(all_raw, workers=a.workers)
    print(f"[{time.time()-t0:.1f}s] Canonicalized {len(cmap):,}/{len(all_raw):,}", flush=True)

    # Aggregate strictly by official v13_key
    recs: dict[str, dict] = {}
    ik_to_vks: dict[str, set[str]] = defaultdict(set)

    def _touch(sm: str, flag_col: str):
        it = cmap.get(sm)
        if it is None:
            return None
        vk, rik, can, em, fm = it
        r = recs.get(vk)
        if r is None:
            r = {
                "v13_key": vk, "smiles": can, "exact_mass": em, "formula": fm,
                "in_coconut": 0, "in_npatlas": 0, "in_lipidmaps": 0, "in_chebi": 0, "in_lotus": 0,
                "np_likeness": 0.0, "n_orgs_set": set(), "n_refs_set": set(),
            }
            recs[vk] = r
        r[flag_col] = 1
        ik_to_vks[vk].add(vk)
        ik_to_vks[rik].add(vk)
        return r

    for sm in coco_smis:
        r = _touch(sm, "in_coconut")
        if r is not None and sm in coco_npl:
            r["np_likeness"] = max(r["np_likeness"], coco_npl[sm])
    for sm in lotus_smis:
        r = _touch(sm, "in_lotus")
        if r is not None:
            if sm in lotus_orgs:
                r["n_orgs_set"].update(lotus_orgs[sm])
            if sm in lotus_refs:
                r["n_refs_set"].update(lotus_refs[sm])
    for sm in chebi_smis:
        _touch(sm, "in_chebi")
    for sm in lmsd_smis:
        _touch(sm, "in_lipidmaps")
    for sm in npa_smis:
        _touch(sm, "in_npatlas")

    print(f"[{time.time()-t0:.1f}s] Merged {len(recs):,} unique official v13_key structures", flush=True)

    # 6. Optional PubChem FTP metadata join (CID-InChI-Key.gz -> CID-SID/PMID/Patent counts)
    vk_sid: Counter[str] = Counter()
    vk_pmid: Counter[str] = Counter()
    vk_pat: Counter[str] = Counter()
    cid_ik = PC_DIR / "CID-InChI-Key.gz"
    if not a.skip_pubchem_ftp and cid_ik.is_file():
        cid_to_vks: dict[int, list[str]] = {}
        want_iks = set(ik_to_vks.keys())
        with gzip.open(cid_ik, "rt", encoding="ascii", errors="ignore") as f:
            for ln in f:
                ps = ln.split("\t")
                if len(ps) >= 3:
                    ik14 = ps[2][:14].upper()
                    if ik14 in want_iks:
                        try:
                            cid_to_vks[int(ps[0])] = list(ik_to_vks[ik14])
                        except ValueError:
                            pass
        print(f"[{time.time()-t0:.1f}s] Matched {len(cid_to_vks):,} PubChem CIDs from official CID-InChI-Key.gz", flush=True)
        for fn, ctr in (("CID-SID.gz", vk_sid), ("CID-PMID.gz", vk_pmid), ("CID-Patent.gz", vk_pat)):
            fp = PC_DIR / fn
            if not fp.is_file():
                continue
            with gzip.open(fp, "rt", encoding="ascii", errors="ignore") as f:
                for ln in f:
                    tb = ln.find("\t")
                    if tb > 0:
                        try:
                            cid = int(ln[:tb])
                        except ValueError:
                            continue
                        vks = cid_to_vks.get(cid)
                        if vks:
                            for vk in vks:
                                ctr[vk] += 1
            print(f"[{time.time()-t0:.1f}s] Joined {fn}: {len(ctr):,} nonzero v13_keys", flush=True)

    rows = []
    for vk in sorted(recs):
        r = recs[vk]
        in_open = int(bool(r["in_coconut"] or r["in_lotus"] or r["in_lipidmaps"] or r["in_chebi"] or r["in_npatlas"]))
        rows.append({
            "v13_key": vk,
            "smiles": r["smiles"],
            "exact_mass": float(r["exact_mass"]),
            "formula": r["formula"],
            "in_open_np": np.int8(in_open),
            "in_coconut": np.int8(r["in_coconut"]),
            "in_npatlas": np.int8(r["in_npatlas"]),
            "in_lipidmaps": np.int8(r["in_lipidmaps"]),
            "in_chebi": np.int8(r["in_chebi"]),
            "in_lotus": np.int8(r["in_lotus"]),
            "in_pubchemlite": np.int8(0),
            "in_train": np.int8(0),
            "train_fold": np.int8(-1),
            "np_likeness": np.float32(r["np_likeness"]),
            "n_organisms": np.int32(len(r["n_orgs_set"])),
            "n_references": np.int32(len(r["n_refs_set"])),
            "log1p_sid": np.float32(math.log1p(vk_sid.get(vk, 0))),
            "log1p_pmid": np.float32(math.log1p(vk_pmid.get(vk, 0))),
            "log1p_patent": np.float32(math.log1p(vk_pat.get(vk, 0))),
            "src_spec": np.int8(0),
        })
    df = pd.DataFrame(rows)
    out_bio = a.out_dir / "tier1_clean_direct_bio.parquet"
    df.to_parquet(out_bio, index=False)

    # Strict CC0/CC-BY variant (drops NPAtlas-only rows & zeros in_npatlas)
    m_cc = (df["in_coconut"] | df["in_lotus"] | df["in_lipidmaps"] | df["in_chebi"]) > 0
    df_s = df[m_cc].copy()
    df_s["in_npatlas"] = np.int8(0)
    df_s["in_open_np"] = np.int8(1)
    out_strict = a.out_dir / "tier1_clean_direct_strict_cc0_ccby.parquet"
    df_s.to_parquet(out_strict, index=False)

    man = {
        "schema": "casmi.tier1_clean_direct.v1",
        "elapsed_s": round(time.time() - t0, 1),
        "zero_participant_mirrors": True,
        "zero_megx": True,
        "sources": {
            "coconut_2026_10": {"license": "CC0-1.0", "sha256": _sha256_file(coco_zip)},
            "lotus_260413": {"license": "CC0-1.0", "sha256": _sha256_file(LOTUS_GZ)},
            "chebi_3_stars": {"license": "CC-BY-4.0", "sha256": _sha256_file(chebi_gz)},
            "lipidmaps_lmsd": {"license": "CC-BY-4.0", "sha256": _sha256_file(lmsd_zip)},
            "npatlas": {"license": "CC-BY-NC-4.0 (host thread #748882)", "sha256": _sha256_file(npa_tsv)},
        },
        "bio_rows": int(len(df)),
        "bio_sha256": _sha256_file(out_bio),
        "strict_cc0_ccby_rows": int(len(df_s)),
        "strict_sha256": _sha256_file(out_strict),
        "dropped_npatlas_only": int(len(df) - len(df_s)),
        "counts": {
            c: int(df[c].sum()) for c in ("in_coconut", "in_lotus", "in_chebi", "in_lipidmaps", "in_npatlas")
        },
        "pubchem_ftp_joined": {
            "nonzero_sid": int((df["log1p_sid"] > 0).sum()),
            "nonzero_pmid": int((df["log1p_pmid"] > 0).sum()),
            "nonzero_patent": int((df["log1p_patent"] > 0).sum()),
        },
    }
    (a.out_dir / "tier1_clean_direct_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"TIER1_CLEAN_DIRECT_DONE in {man['elapsed_s']}s | bio={len(df):,} | strict_cc0_ccby={len(df_s):,} (dropped_npa_only={len(df)-len(df_s):,}) | counts={man['counts']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
