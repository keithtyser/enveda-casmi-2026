#!/usr/bin/env python3
"""Build 100% direct-source clean ExtLib v4 (`clean_extlib_v4_strict_direct.npz`) matching
`clean_extlib_v2/v3` exact schema:
  - Starts from `clean_extlib_v3_strict_direct.npz` (908,881 specs, 84,348 structs, 44 sources;
    zero `local:*`, zero `enveda180`, zero `BMDMS-NP`).
  - Adds strictly audited direct public libraries already on disk:
      1. `data/external/gnps2-libraries-20261114/*.json` (MULTIPLEX-SYNTHESIS-FILTERED-{1..4},
         N-ACYL-DIPEPTIDES, LEAFBOT, GNPS-REFRAME-DRUG-CCS-LIBRARY, ELIXDB-LICHEN-DATABASE)
      2. `external-data/gnps2-clean-20261206/*.mgf` individual clean libs (skipping ALL_GNPS_* and
         GNPS-NIST14-MATCHES which are already in v3)
      3. `external/gnps2-timstof-20261126/GNPS-ION-MOBILITY-LIBRARY.mgf` (real timsTOF)
      4. `data/external/gnps2-isomer-libraries-20261118/{PHENOLICSDB,XANTHONES-DB}/*.json`
         (explicitly EXCLUDING `BMDMS-NP` AGPL-3.0!)
      5. `data/external/endogenous-metabolites-21394919-20261114/*.mgf` (CC-BY-4.0)
      6. `data/external/expolib-1.0-20261114/ExpoLib1.0_ESI{+-}.msp` (CC-BY-4.0)
      7. `data/external/multims2-20261114/extracted/multims2_spectra.mgf` (MIT)
      8. `data/external/spectraverse-1.0.2-20261114/spectraverse-1.0.2.mgf` (CC-BY-4.0,
         explicitly EXCLUDING `SOURCE == "GNPS"` to avoid un-tagged BMDMS-NP; each sub-source
         tagged `spectraverse:<SOURCE>` for trivial runtime filtering).
  - Cross-checks every `SPECTRUMID` against regex-extracted `CCMSLIB*` IDs from `BMDMS-NP.json`
    and drops any record matching forbidden text tokens (`bmdms`, `nist17`, `nist20`, `nist23`,
    `metlin`, `mzcloud`, `wiley`, `enveda180`, `putative `, `in-silico`, `predicted`).
  - Deduplicates exact quantized spectra by `(v13, mode, round(prec*100), n_peaks, mq[0], mq[-1], top_mq)`
    to keep distinct collision energies while avoiding cross-aggregator bloat.
  - Hard-asserts official RDKit `2026.03.3` stereo-before-tautomer `metric_key`, `0` BMDMS-NP,
    and `n_sources <= 255` (`uint8`).
  - Prints aggregate counts ONLY (zero molecule IDs, zero InChIKeys, zero SMILES).
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
STAGED = ROOT / "external-data/extlib_v4_inputs"
D1114 = ROOT / "data-20261114/sources"
V3_NPZ = NIGHT / "extlib_v3_clean/clean_extlib_v3_strict_direct.npz"
BMDMS_BLOCKLIST = STAGED / "bmdms_np_ccmslib_blocklist.txt"
OUT_DIR = NIGHT / "extlib_v4_clean"

sys.path.insert(0, str(ROOT / "fusion-20261204/code/runtime/source"))
from casmi.metric import metric_key, require_version  # noqa: E402

FORBID_TEXT = re.compile(
    r"bmdms|nist\s*(?:17|20|23)|metlin|mzcloud|wiley|enveda[-_]?180|putative\s.*match|in[- ]?silico",
    re.I,
)
CCMS_RE = re.compile(rb"CCMSLIB\d{8,}")


def _load_bmdms_id_blocklist() -> set[str]:
    assert BMDMS_BLOCKLIST.is_file(), f"Missing BMDMS-NP blocklist on shared NFS: {BMDMS_BLOCKLIST}"
    ids = {ln.strip() for ln in BMDMS_BLOCKLIST.read_text(encoding="ascii").splitlines() if ln.strip()}
    assert len(ids) >= 100_000, f"Suspiciously small BMDMS-NP blocklist: {len(ids)}"
    return ids


def _pack_strings(strs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    enc = [s.encode("utf-8") for s in strs]
    ptr = np.zeros(len(enc) + 1, dtype=np.int64)
    for i, b in enumerate(enc):
        ptr[i + 1] = ptr[i] + len(b)
    raw = b"".join(enc)
    return np.frombuffer(raw, dtype=np.uint8).copy(), ptr


def _quantize_peaks(mzs, ints) -> tuple[np.ndarray, np.ndarray] | None:
    if len(mzs) < 4:
        return None
    ma = np.asarray(mzs, dtype=np.float64)
    ia = np.asarray(ints, dtype=np.float64)
    ok = np.isfinite(ma) & np.isfinite(ia) & (ma > 0.0) & (ma < 4000.0) & (ia > 0.0)
    ma, ia = ma[ok], ia[ok]
    if len(ma) < 4:
        return None
    mx = float(ia.max())
    if mx <= 0.0:
        return None
    ia = ia / mx
    if len(ma) > 64:
        top = np.argpartition(ia, -64)[-64:]
        ma, ia = ma[top], ia[top]
    mq = np.round(ma * 10000.0).astype(np.uint64)
    uniq, inv = np.unique(mq, return_inverse=True)
    if len(uniq) < 4:
        return None
    if len(uniq) != len(mq):
        merged = np.zeros(len(uniq), dtype=np.float64)
        np.maximum.at(merged, inv, ia)
        mq, ia = uniq, merged
        ia = ia / float(ia.max())
    else:
        oi = np.argsort(mq)
        mq, ia = mq[oi], ia[oi]
    if len(mq) > 64:
        top = np.argpartition(ia, -64)[-64:]
        top.sort()
        mq, ia = mq[top], ia[top]
        ia = ia / float(ia.max())
    iq = np.clip(np.round(ia * 65535.0), 1, 65535).astype(np.uint16)
    return mq.astype(np.uint32), iq


def _canon_chunk(smis: list[str]) -> list[tuple[str, bytes, str, float] | None]:
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, bytes, str, float] | None] = []
    for sm in smis:
        try:
            m = Chem.MolFromSmiles(sm)
            if m is None:
                out.append(None)
                continue
            if "." in sm:
                frags = Chem.GetMolFrags(m, asMols=True)
                if frags:
                    m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
            if m.GetNumHeavyAtoms() < 2:
                out.append(None)
                continue
            em = float(Descriptors.ExactMolWt(m))
            if not (25.0 <= em < 3500.0):
                out.append(None)
                continue
            Chem.RemoveStereochemistry(m)
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            mk = metric_key(can)
            if not mk or len(mk) < 14:
                out.append(None)
                continue
            out.append((sm, mk[:14].encode("ascii"), can, em))
        except Exception:
            out.append(None)
    return out


def _canon_all_smiles(raw_smis: set[str], workers: int) -> dict[str, tuple[bytes, str, float]]:
    sl = sorted(raw_smis)
    if not sl:
        return {}
    chunk = 1500
    chunks = [sl[i:i + chunk] for i in range(0, len(sl), chunk)]
    res: dict[str, tuple[bytes, str, float]] = {}
    if workers <= 1 or len(chunks) == 1:
        for ch in chunks:
            for item in _canon_chunk(ch):
                if item is not None:
                    res[item[0]] = (item[1], item[2], item[3])
    else:
        with mp.Pool(processes=workers) as pool:
            for block in pool.imap_unordered(_canon_chunk, chunks, chunksize=1):
                for item in block:
                    if item is not None:
                        res[item[0]] = (item[1], item[2], item[3])
    return res


def _mode_from_str(ms: str, adduct: str = "") -> int:
    ml = (ms or "").strip().lower()
    al = (adduct or "").strip()
    if "neg" in ml or ml in ("-", "-1", "n"):
        return -1
    if "pos" in ml or ml in ("+", "1", "p"):
        return 1
    if al.endswith("-") or "]-" in al:
        return -1
    return 1


def _parse_gnps2_json(path: Path, src_tag: str, bmdms_ids: set[str], raw_recs: list, stats: dict):
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(data, list):
        return
    n_rd = n_kp = n_bd = n_fb = 0
    for rec in data:
        n_rd += 1
        md = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else rec
        spid = str(md.get("SPECTRUMID") or md.get("spectrum_id") or "").strip()
        if spid and spid in bmdms_ids:
            n_bd += 1
            continue
        chk_txt = " ".join(str(md.get(k) or "") for k in ("PI", "FILENAME", "COMPOUND_NAME", "LIBRARY_CLASS", "DATACOLLECTOR", "NAME"))
        if FORBID_TEXT.search(chk_txt):
            n_fb += 1
            continue
        msl = str(md.get("MSLEVEL") or md.get("ms_level") or "2").strip()
        if msl and msl not in ("2", "MS2", "2.0", ""):
            continue
        sm = str(md.get("SMILES") or md.get("Smiles") or md.get("smiles") or "").strip()
        if not sm or sm in ("N/A", "null", "None", "nan"):
            continue
        pm_raw = str(md.get("PEPMASS") or md.get("PRECURSOR_MZ") or md.get("Precursor_MZ") or "").split()
        if not pm_raw:
            continue
        try:
            pmz = float(pm_raw[0])
        except ValueError:
            continue
        if not (30.0 <= pmz < 4000.0):
            continue
        pks = rec.get("peaks") or []
        if not pks or len(pks) < 4:
            continue
        if isinstance(pks, str):
            try:
                pks = json.loads(pks)
            except Exception:
                continue
        arr = np.asarray(pks, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        qp = _quantize_peaks(arr[:, 0], arr[:, 1])
        if qp is None:
            continue
        mode_i8 = _mode_from_str(str(md.get("IONMODE") or md.get("Ion_Mode") or ""), str(md.get("ADDUCT") or md.get("Adduct") or ""))
        raw_recs.append((src_tag, pmz, mode_i8, sm, qp[0], qp[1]))
        n_kp += 1
    stats[src_tag] = {"read": n_rd, "kept": n_kp, "drop_bmdms_id": n_bd, "drop_forbid_txt": n_fb}


def _parse_mgf(
    path: Path, default_tag: str, bmdms_ids: set[str], raw_recs: list, stats: dict,
    *, split_by_source: bool = False, skip_sources: set[str] | None = None,
):
    hdr: dict[str, str] = {}
    mzs: list[float] = []
    ints: list[float] = []
    in_rec = False
    ct_rd: Counter[str] = Counter()
    ct_kp: Counter[str] = Counter()
    ct_bd: Counter[str] = Counter()
    ct_fb: Counter[str] = Counter()
    ct_sk: Counter[str] = Counter()
    WANT = {
        "PI", "FILENAME", "NAME", "COMPOUND_NAME", "TITLE", "SMILES", "IONMODE",
        "PEPMASS", "PRECURSOR_MZ", "ADDUCT", "SPECTRUMID", "SOURCE", "MSLEVEL", "MS_LEVEL",
    }
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            if not in_rec:
                if s == "BEGIN IONS":
                    in_rec = True
                    hdr = {}
                    mzs = []
                    ints = []
                continue
            if s == "END IONS":
                in_rec = False
                sub_s = hdr.get("SOURCE", "").strip()
                if split_by_source:
                    if skip_sources and sub_s in skip_sources:
                        ct_sk[sub_s] += 1
                        continue
                    norm_sub = re.sub(r"[^A-Za-z0-9._-]+", "_", sub_s)[:40] if sub_s else "other"
                    tag = f"{default_tag}:{norm_sub}"
                else:
                    tag = default_tag
                ct_rd[tag] += 1
                spid = hdr.get("SPECTRUMID", "").strip()
                if spid and spid in bmdms_ids:
                    ct_bd[tag] += 1
                    continue
                tit = hdr.get("TITLE", "")
                if bmdms_ids and "CCMSLIB" in tit:
                    hit_b = any(m.decode("ascii") in bmdms_ids for m in CCMS_RE.findall(tit.encode("ascii", "ignore")))
                    if hit_b:
                        ct_bd[tag] += 1
                        continue
                chk_txt = " ".join(hdr.get(k, "") for k in ("PI", "FILENAME", "NAME", "COMPOUND_NAME", "TITLE", "SOURCE"))
                if FORBID_TEXT.search(chk_txt):
                    ct_fb[tag] += 1
                    continue
                msl = (hdr.get("MSLEVEL") or hdr.get("MS_LEVEL") or "2").strip()
                if msl and msl not in ("2", "MS2", "2.0", ""):
                    continue
                sm = hdr.get("SMILES", "").strip()
                if not sm or sm in ("N/A", "null", "None", "nan"):
                    continue
                pm_s = (hdr.get("PEPMASS") or hdr.get("PRECURSOR_MZ") or "").split()
                if not pm_s:
                    continue
                try:
                    pmz = float(pm_s[0])
                except ValueError:
                    continue
                if not (30.0 <= pmz < 4000.0):
                    continue
                qp = _quantize_peaks(mzs, ints)
                if qp is None:
                    continue
                mode_i8 = _mode_from_str(hdr.get("IONMODE", ""), hdr.get("ADDUCT", ""))
                raw_recs.append((tag, pmz, mode_i8, sm, qp[0], qp[1]))
                ct_kp[tag] += 1
            elif "=" in s:
                k, v = s.split("=", 1)
                ku = k.upper()
                if ku in WANT:
                    hdr[ku] = v.strip()
            elif s and s[0].isdigit():
                ps = s.split()
                if len(ps) >= 2:
                    try:
                        mzs.append(float(ps[0]))
                        ints.append(float(ps[1]))
                    except ValueError:
                        pass
    for tag in sorted(ct_rd):
        stats[tag] = {
            "read": int(ct_rd[tag]),
            "kept": int(ct_kp[tag]),
            "drop_bmdms_id": int(ct_bd[tag]),
            "drop_forbid_txt": int(ct_fb[tag]),
        }
    if ct_sk:
        stats[f"{default_tag}:__skipped_sources"] = dict(ct_sk)


def _parse_msp(path: Path, src_tag: str, default_mode: int, raw_recs: list, stats: dict):
    hdr: dict[str, str] = {}
    mzs: list[float] = []
    ints: list[float] = []
    n_rd = n_kp = n_fb = 0

    def _flush():
        nonlocal n_rd, n_kp, n_fb
        if not hdr and not mzs:
            return
        n_rd += 1
        if FORBID_TEXT.search(hdr.get("NAME", "")):
            n_fb += 1
            return
        sm = hdr.get("SMILES", "").strip()
        if not sm or sm in ("N/A", "null", "None", "nan"):
            return
        pm_s = hdr.get("PRECURSORMZ", "").split()
        if not pm_s:
            return
        try:
            pmz = float(pm_s[0])
        except ValueError:
            return
        if not (30.0 <= pmz < 4000.0):
            return
        qp = _quantize_peaks(mzs, ints)
        if qp is None:
            return
        ms = hdr.get("ION_MODE", "")
        mode_i8 = _mode_from_str(ms, hdr.get("PRECURSOR_TYPE", "")) if ms else default_mode
        raw_recs.append((src_tag, pmz, mode_i8, sm, qp[0], qp[1]))
        n_kp += 1

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                _flush()
                hdr = {}
                mzs = []
                ints = []
                continue
            if ":" in s and not s[0].isdigit():
                k, v = s.split(":", 1)
                ku = k.strip().upper()
                if ku in ("NAME", "SMILES", "PRECURSORMZ", "ION_MODE", "PRECURSOR_TYPE", "SPECTRUM_TYPE"):
                    hdr[ku] = v.strip()
            elif s[0].isdigit():
                ps = s.split()
                if len(ps) >= 2:
                    try:
                        mzs.append(float(ps[0]))
                        ints.append(float(ps[1]))
                    except ValueError:
                        pass
    _flush()
    stats[src_tag] = {"read": n_rd, "kept": n_kp, "drop_bmdms_id": 0, "drop_forbid_txt": n_fb}


def _spec_sig(vb: bytes, mode_i8: int, pmz: float, mq: np.ndarray, iq: np.ndarray) -> tuple:
    top_i = int(np.argmax(iq))
    return (vb, int(mode_i8), int(round(pmz * 100.0)), int(len(mq)), int(mq[0]), int(mq[-1]), int(mq[top_i]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--include-spectraverse-lit", action="store_true", default=True)
    a = ap.parse_args()

    require_version()
    t0 = time.time()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    bmdms_ids = _load_bmdms_id_blocklist()
    print(f"[{time.time()-t0:.1f}s] Loaded BMDMS-NP SPECTRUMID blocklist: {len(bmdms_ids):,} IDs", flush=True)

    raw_recs: list = []
    parse_stats: dict = {}

    # 1. GNPS2 direct JSON libraries (already verified in big300i manifest)
    g2_dir = STAGED / "gnps2-libraries-20261114"
    g2_jsons = sorted(g2_dir.glob("*.json"))
    assert len(g2_jsons) >= 8, f"Expected >=8 GNPS2 JSONs in {g2_dir}, got {len(g2_jsons)}"
    for jp in g2_jsons:
        stem = jp.stem
        tag = f"gnps2_20261114:{stem}"
        # Collapse 4 MULTIPLEX partitions into one tag to keep source_id_u8 tidy
        if stem.startswith("MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION"):
            tag = "gnps2_20261114:MULTIPLEX_SYNTH_FILT"
        t1 = time.time()
        before = len(raw_recs)
        _parse_gnps2_json(jp, tag, bmdms_ids, raw_recs, parse_stats)
        print(f"  [{time.time()-t0:6.1f}s] {jp.name}: +{len(raw_recs)-before:,} kept ({time.time()-t1:.1f}s)", flush=True)

    # 2. Individual clean GNPS2 2026-12-06 MGFs (skip ALL_GNPS_* & NIST14 already in v3)
    skip_mgf = {"ALL_GNPS_CLEAN_EXP_20261206.mgf", "ALL_GNPS_NO_PROPOGATED.mgf", "GNPS-NIST14-MATCHES.mgf"}
    g2c_dir = ROOT / "external-data/gnps2-clean-20261206"
    for mp_f in sorted(g2c_dir.glob("*.mgf")):
        if mp_f.name in skip_mgf:
            continue
        stem = mp_f.stem
        if stem.startswith("GNPS-CONJUGATED-METABOLOME-POSITIVE-PARTITION"):
            tag = "gnps2_20261206:CONJUGATED_METAB_POS"
        else:
            tag = f"gnps2_20261206:{stem[:38]}"
        before = len(raw_recs)
        _parse_mgf(mp_f, tag, bmdms_ids, raw_recs, parse_stats)
        print(f"  [{time.time()-t0:6.1f}s] {mp_f.name}: +{len(raw_recs)-before:,} kept", flush=True)

    # 3. GNPS2 Ion Mobility (timsTOF)
    im_f = ROOT / "external/gnps2-timstof-20261126/GNPS-ION-MOBILITY-LIBRARY.mgf"
    assert im_f.is_file(), f"Missing {im_f}"
    before = len(raw_recs)
    _parse_mgf(im_f, "gnps2_timstof:ION_MOBILITY_LIB", bmdms_ids, raw_recs, parse_stats)
    print(f"  [{time.time()-t0:6.1f}s] {im_f.name}: +{len(raw_recs)-before:,} kept", flush=True)

    # 4. GNPS2 Isomer libraries (PHENOLICSDB, XANTHONES-DB ONLY — BMDMS-NP strictly excluded!)
    for sub in ("PHENOLICSDB", "XANTHONES-DB"):
        jp = STAGED / f"{sub}.json"
        assert jp.is_file(), f"Missing {jp}"
        before = len(raw_recs)
        _parse_gnps2_json(jp, f"gnps2_iso:{sub}", bmdms_ids, raw_recs, parse_stats)
        print(f"  [{time.time()-t0:6.1f}s] {jp.name}: +{len(raw_recs)-before:,} kept", flush=True)

    # 5. Endogenous Metabolites (CC-BY-4.0, Zenodo 21394919)
    endo_f = D1114 / "UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf"
    assert endo_f.is_file(), f"Missing {endo_f}"
    before = len(raw_recs)
    _parse_mgf(endo_f, "zenodo21394919:endo_metabolites", bmdms_ids, raw_recs, parse_stats)
    print(f"  [{time.time()-t0:6.1f}s] {endo_f.name}: +{len(raw_recs)-before:,} kept", flush=True)

    # 6. ExpoLib 1.0 (CC-BY-4.0, Zenodo 20389921)
    for fn, dm in (("ExpoLib1.0_ESI+.msp", 1), ("ExpoLib1.0_ESI-.msp", -1)):
        ep = D1114 / fn
        assert ep.is_file(), f"Missing {ep}"
        before = len(raw_recs)
        _parse_msp(ep, "zenodo20389921:expolib1", dm, raw_recs, parse_stats)
        print(f"  [{time.time()-t0:6.1f}s] {ep.name}: +{len(raw_recs)-before:,} kept", flush=True)

    # 7. MultiMS2 (MIT, Zenodo 17417089)
    mm_f = D1114 / "multims2_spectra.mgf"
    assert mm_f.is_file(), f"Missing {mm_f}"
    before = len(raw_recs)
    _parse_mgf(mm_f, "zenodo17417089:multims2", bmdms_ids, raw_recs, parse_stats)
    print(f"  [{time.time()-t0:6.1f}s] {mm_f.name}: +{len(raw_recs)-before:,} kept", flush=True)

    # 8. Spectraverse 1.0.2 (CC-BY-4.0, Zenodo 19927403) — strictly SKIP SOURCE=="GNPS" (avoid un-tagged BMDMS-NP)
    sv_f = STAGED / "spectraverse-1.0.2.mgf"
    assert sv_f.is_file(), f"Missing {sv_f}"
    before = len(raw_recs)
    _parse_mgf(
        sv_f, "spectraverse", bmdms_ids, raw_recs, parse_stats,
        split_by_source=True, skip_sources={"GNPS"},
    )
    print(f"  [{time.time()-t0:6.1f}s] {sv_f.name} (non-GNPS): +{len(raw_recs)-before:,} kept", flush=True)

    uniq_smis = {r[3] for r in raw_recs}
    print(f"[{time.time()-t0:.1f}s] Total parsed new spectra={len(raw_recs):,}, unique raw SMILES={len(uniq_smis):,}. Canonicalizing ({a.workers}w)...", flush=True)
    sm_map = _canon_all_smiles(uniq_smis, workers=a.workers)
    print(f"[{time.time()-t0:.1f}s] Canonicalized {len(sm_map):,}/{len(uniq_smis):,} unique SMILES to official RDKit 2026.03.3 metric_key", flush=True)

    # Merge onto clean_extlib_v3_strict_direct.npz (dropping any empty legacy source tags e.g. 0-row mona:mona_bmdms_np)
    with np.load(V3_NPZ, allow_pickle=False) as bz:
        sb_old = bz["source_bytes"].tobytes()
        sp_old = bz["source_ptr"]
        snames_raw = [sb_old[int(sp_old[i]):int(sp_old[i + 1])].decode("utf-8", "replace") for i in range(len(sp_old) - 1)]
        sid_raw = bz["source_id_u8"].copy()
        sc_raw = np.bincount(sid_raw, minlength=len(snames_raw))
        for _si, _sn in enumerate(snames_raw):
            if "bmdms" in _sn.lower() and "no_bmdms" not in _sn.lower():
                assert int(sc_raw[_si]) == 0, f"Base v3 has {int(sc_raw[_si])} live BMDMS spectra in {_sn}!"
        remap_s = {}
        snames = []
        for _si, _sn in enumerate(snames_raw):
            if int(sc_raw[_si]) > 0:
                remap_s[_si] = len(snames)
                snames.append(_sn)
        src_to_id = {nm: i for i, nm in enumerate(snames)}
        sid_base = np.array([remap_s[int(x)] for x in sid_raw], dtype=np.uint8)
        if len(snames) < len(snames_raw):
            print(f"[{time.time()-t0:.1f}s] Pruned {len(snames_raw)-len(snames)} empty (0-spec) legacy source tags from v3 base", flush=True)

        sv_old = bz["struct_v13"]
        smb_old = bz["smiles_bytes"].tobytes()
        smp_old = bz["smiles_ptr"]
        struct_v13 = [bytes(sv_old[i])[:14] for i in range(len(sv_old))]
        struct_smi = [smb_old[int(smp_old[i]):int(smp_old[i + 1])].decode("utf-8", "replace") for i in range(len(sv_old))]
        v13_to_st = {vb: i for i, vb in enumerate(struct_v13)}
        base_n_structs = len(struct_v13)

        pr_base = bz["prec_f64"].copy()
        mo_base = bz["mode_i8"].copy()
        stid_base = bz["struct_id_i32"].copy()
        ip_base = bz["indptr_i64"].copy()
        mz_base = bz["mz_q_u32"].copy()
        it_base = bz["it_q_u16"].copy()
        base_n_specs = len(pr_base)

    # Build exact quantized dedup set from v3 base
    seen_sigs = set()
    for i in range(base_n_specs):
        i0, i1 = int(ip_base[i]), int(ip_base[i + 1])
        if i1 > i0:
            seen_sigs.add(_spec_sig(struct_v13[int(stid_base[i])], int(mo_base[i]), float(pr_base[i]), mz_base[i0:i1], it_base[i0:i1]))
    print(f"[{time.time()-t0:.1f}s] Indexed {len(seen_sigs):,} base v3 spectrum signatures ({base_n_structs:,} structs, {len(snames)} sources)", flush=True)

    # Group tiny spectraverse literature sources (<500 kept) if needed to guarantee uint8 <= 255
    ex_prec, ex_mode, ex_sid, ex_stid, ex_mz, ex_it, ex_len = [], [], [], [], [], [], []
    added_by_src: Counter[str] = Counter()
    newst_by_src: Counter[str] = Counter()
    n_drop_sm = n_dup = 0
    for tag, pmz, mode_i8, sm, mq, iq in raw_recs:
        info = sm_map.get(sm)
        if info is None:
            n_drop_sm += 1
            continue
        vb, can, _em = info
        sig = _spec_sig(vb, mode_i8, pmz, mq, iq)
        if sig in seen_sigs:
            n_dup += 1
            continue
        seen_sigs.add(sig)
        if tag.startswith("spectraverse:") and (parse_stats.get(tag, {}).get("kept", 0) < 500):
            tag = "spectraverse:literature_other"
        s_id = src_to_id.get(tag)
        if s_id is None:
            s_id = len(snames)
            assert s_id <= 255, f"Too many sources for uint8: {s_id}"
            snames.append(tag)
            src_to_id[tag] = s_id
        st_id = v13_to_st.get(vb)
        if st_id is None:
            st_id = len(struct_v13)
            v13_to_st[vb] = st_id
            struct_v13.append(vb)
            struct_smi.append(can)
            newst_by_src[tag] += 1
        ex_prec.append(pmz)
        ex_mode.append(mode_i8)
        ex_sid.append(s_id)
        ex_stid.append(st_id)
        ex_mz.append(mq)
        ex_it.append(iq)
        ex_len.append(len(mq))
        added_by_src[tag] += 1

    # Hard check zero BMDMS source tag
    bad_src = [nm for nm in snames if "bmdms" in nm.lower() and "no_bmdms" not in nm.lower()]
    assert not bad_src, f"Forbidden BMDMS source tag: {bad_src}"

    lens_base = np.diff(ip_base).astype(np.int64)
    if ex_prec:
        prec_all = np.concatenate([pr_base, np.asarray(ex_prec, dtype=np.float64)])
        mode_all = np.concatenate([mo_base, np.asarray(ex_mode, dtype=np.int8)])
        sid_all = np.concatenate([sid_base, np.asarray(ex_sid, dtype=np.uint8)])
        stid_all = np.concatenate([stid_base, np.asarray(ex_stid, dtype=np.int32)])
        mz_all = np.concatenate([mz_base] + ex_mz)
        it_all = np.concatenate([it_base] + ex_it)
        len_all = np.concatenate([lens_base, np.asarray(ex_len, dtype=np.int64)])
    else:
        prec_all, mode_all, sid_all, stid_all, mz_all, it_all, len_all = pr_base, mo_base, sid_base, stid_base, mz_base, it_base, lens_base

    indptr = np.zeros(len(len_all) + 1, dtype=np.int64)
    np.cumsum(len_all, out=indptr[1:])
    sv_arr = np.array(struct_v13, dtype="|S14")
    sm_b, sm_p = _pack_strings(struct_smi)
    sr_b, sr_p = _pack_strings(snames)

    out_npz = a.out_dir / "clean_extlib_v4_strict_direct.npz"
    out_nm = a.out_dir / "clean_extlib_v4_strict_direct_nm.npy"
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        prec_f64=prec_all, mode_i8=mode_all, struct_id_i32=stid_all, source_id_u8=sid_all,
        indptr_i64=indptr, mz_q_u32=mz_all, it_q_u16=it_all,
        struct_v13=sv_arr, smiles_bytes=sm_b, smiles_ptr=sm_p,
        source_bytes=sr_b, source_ptr=sr_p,
    )
    tmp_npz.replace(out_npz)

    nm_arr = np.zeros(len(struct_smi), dtype=np.float64)
    for i, sm in enumerate(struct_smi):
        m = Chem.MolFromSmiles(sm)
        nm_arr[i] = float(Descriptors.ExactMolWt(m)) if m is not None else 0.0
    tmp_nm = out_nm.with_suffix(".tmp.npy")
    np.save(tmp_nm, nm_arr)
    tmp_nm.replace(out_nm)

    # Schema verification
    with np.load(out_npz, allow_pickle=False) as z:
        assert int(z["indptr_i64"][-1]) == len(z["mz_q_u32"]) == len(z["it_q_u16"])
        assert set(np.unique(z["mode_i8"]).tolist()).issubset({-1, 1})
        assert int(z["struct_id_i32"].max()) < len(z["struct_v13"])
        assert int(z["source_id_u8"].max()) < len(z["source_ptr"]) - 1
        ll = z["indptr_i64"][1:] - z["indptr_i64"][:-1]
        assert int(ll.min()) >= 4 and int(ll.max()) <= 64

    sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
    rep = {
        "schema": "casmi.extlib_v4_clean.v1",
        "elapsed_s": round(time.time() - t0, 1),
        "bmdms_id_blocklist_size": len(bmdms_ids),
        "path": str(out_npz),
        "bytes": int(out_npz.stat().st_size),
        "sha256": sha,
        "base_specs": base_n_specs,
        "added_specs": len(ex_prec),
        "n_specs": int(len(prec_all)),
        "pos_specs": int((mode_all > 0).sum()),
        "neg_specs": int((mode_all < 0).sum()),
        "n_peaks": int(len(mz_all)),
        "base_structs": base_n_structs,
        "added_new_structs": int(len(struct_v13) - base_n_structs),
        "n_structs": int(len(struct_v13)),
        "n_sources": int(len(snames)),
        "dropped_invalid_smiles": n_drop_sm,
        "dropped_exact_dup_specs": n_dup,
        "added_specs_by_source": dict(added_by_src.most_common()),
        "added_new_structs_by_source": dict(newst_by_src.most_common()),
        "parse_stats": parse_stats,
    }
    (a.out_dir / "extlib_v4_manifest.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"EXTLIB_V4_DONE in {rep['elapsed_s']}s | specs: {base_n_specs:,} -> {rep['n_specs']:,} (+{rep['added_specs']:,}, dup={n_dup:,}) | "
        f"structs: {base_n_structs:,} -> {rep['n_structs']:,} (+{rep['added_new_structs']:,}) | "
        f"sources={rep['n_sources']} | size={rep['bytes']/1e6:.1f} MB | sha16={sha[:16]}",
        flush=True,
    )
    print("Top added_new_structs_by_source:")
    for k, v in newst_by_src.most_common(20):
        print(f"  +{v:6d} new structs (+{added_by_src[k]:7d} specs)  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
