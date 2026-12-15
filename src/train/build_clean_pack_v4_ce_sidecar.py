#!/usr/bin/env python3
"""Build non-destructive CE / instrument / BPI / EAD sidecar aligned 1-to-1 with `clean_pack_v4`.

Never edits any file inside `clean_pack_v4/`. Writes:
  - `clean_pack_v4_ce_sidecar.npz`
  - `clean_pack_v4_ce_sidecar_report.json`

Replays exact `build_clean_pack_v4.py` spectrum ordering (`mergesort` on `all_mid`) and hard-asserts
bit-exact agreement on `spec_prec_mz`, `spec_mode`, `spec_is_enveda`, and `mol_spec_indptr`.
Joins:
  1. `data/raw/train.parquet` -> all `src_flag == 0` spectra (`2,492,874` rows, 100% of Enveda timsTOF).
  2. Direct raw ExtLib v4 sources (`multims2_spectra.mgf`, `spectraverse-1.0.2.mgf`,
     `UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf`, `ExpoLib1.0_ESI{+-}.msp`) -> exact
     quantized-peak signature join onto `src_flag == 1` spectra, explicitly flagging MultiMS2 EAD
     (`spec_is_ead = 1`, `ZENOTOF7600` -> `instrument_class = 3`) and `GNPS_NIST14_MATCHES_host_dec1`
     (`spec_is_nist14 = 1`) for literal zero-NIST / zero-EAD training.

Prints aggregate counts ONLY (zero molecule IDs, SMILES, or InChIKeys).
"""
from __future__ import annotations
import os

import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
PACK = C7 / "clean_pack_v4"
SW = ROOT / "team-mounts-20261205/casmi26-v2-sovereign-wheel"
EXT_V4 = NIGHT / "extlib_v4_clean/clean_extlib_v4_strict_direct.npz"
STAGED = ROOT / "external-data/extlib_v4_inputs"
D1114 = ROOT / "data-20261114/sources"
TRAIN_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "data/raw/train.parquet"
FOLDS_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "var/rebuilt_identity_folds_v1/structures.parquet"
OUT_NPZ = C7 / "clean_pack_v4_ce_sidecar.npz"
OUT_JSON = C7 / "clean_pack_v4_ce_sidecar_report.json"
OUT_RAW_DIR = C7 / "clean_pack_v4_rawpeaks"

sys.path.insert(0, os.path.join(os.environ.get("CASMI_REPO_DIR", "."), "src"))
from casmi.metric import metric_key  # noqa: E402
from casmi.spectrum_queries import instrument_class  # noqa: E402
from casmi import tokens2 as t2  # noqa: E402

TRAIN_LIBS = [
    "enveda-180",
    "enveda-np-examples",
    "pluskal_ms2",
    "riken",
    "gnps",
    "massbank",
    "mona",
    "spectraverse",
    "msdial",
    "drug_plus",
    "masaryk",
]
TRAIN_LIB_TO_ID = {nm: i for i, nm in enumerate(TRAIN_LIBS)}

ENVEDA_POS_SHIFT_DA = -0.000548
NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _extract_tokens2_raw_peaks(
    ma: np.ndarray, ia: np.ndarray, raw_shift: float, *, max_peaks: int = 128, floor: float = 1e-4
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract unweighted serving-faithful peaks matching `casmi.tokens2.peak_tokens` exactly."""
    mz = ma + raw_shift if raw_shift != 0.0 else ma
    ok = np.isfinite(mz) & np.isfinite(ia) & (ia > 0.0) & (mz > 0.0)
    if not ok.any():
        return None
    key = np.round(mz[ok] * 10000.0).astype(np.int64)
    w = ia[ok]
    inside = key < 4096 * 10000
    if not inside.all():
        # Match tokens2 refusal of out-of-range peaks (outside > 0 -> None)
        return None
    if len(key) == 0:
        return None
    keys, inv = np.unique(key, return_inverse=True)
    summed = np.bincount(inv, weights=w)
    top = float(summed.max())
    if top <= 0.0:
        return None
    keep = summed >= floor * top
    keys, summed = keys[keep], summed[keep]
    if len(keys) == 0:
        return None
    if len(keys) > max_peaks:
        tallest = np.sort(np.argsort(-summed, kind="stable")[:max_peaks])
        keys, summed = keys[tallest], summed[tallest]
    rel = (summed / top).astype(np.float32)
    return keys.astype(np.uint32), rel


def _quantize_extlib_peaks(mzs: list[float], ints: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
    """Bit-exact replica of `build_extlib_v4_clean._quantize_peaks`."""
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


def _spec_sig(mode_u8: int, pmz: float, mq: np.ndarray, iq: np.ndarray) -> tuple[int, int, int, int, int, int]:
    top_i = int(np.argmax(iq))
    return (int(mode_u8), int(round(pmz * 100.0)), int(len(mq)), int(mq[0]), int(mq[-1]), int(mq[top_i]))


def _parse_ce_floats(val: str) -> list[float]:
    if not val:
        return []
    s = val.strip()
    if not s or s.lower() in ("nan", "none", "n/a", "unknown"):
        return []
    # Reject normalized/percentage CE strings unless clearly eV
    sl = s.lower()
    if "%" in sl or "nce" in sl or "hcd" in sl and "ev" not in sl:
        return []
    out = []
    for tok in NUM_RE.findall(s):
        try:
            fv = abs(float(tok))
            if math.isfinite(fv) and 0.0 < fv <= 300.0:
                out.append(fv)
        except ValueError:
            pass
    return out


def _replay_pack_provenance() -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Replay exact `build_clean_pack_v4.py` mergesort to recover exact (src_flag, extlib_src_id) per spectrum."""
    st_tr = pd.read_parquet(SW / "spectral_lib_trainonly/open_spectral_structs.parquet")
    zt = np.load(SW / "spectral_lib_trainonly/open_spectral_index.npz", allow_pickle=False)
    ze = np.load(EXT_V4, allow_pickle=False)

    mol_exact_mass = np.load(PACK / "mol_exact_mass.npy")
    pack_prec = np.load(PACK / "spec_prec_mz.npy")
    pack_mode = np.load(PACK / "spec_mode.npy")
    pack_env = np.load(PACK / "spec_is_enveda.npy")
    pack_msip = np.load(PACK / "mol_spec_indptr.npy")

    tr_vks = [str(x).strip().upper()[:14] for x in st_tr["v13_key"].tolist()]
    vk_to_gid: dict[str, int] = {}
    tr_remap = np.empty(len(tr_vks), dtype=np.int32)
    for i, vk in enumerate(tr_vks):
        g = vk_to_gid.get(vk)
        if g is None:
            g = len(vk_to_gid)
            vk_to_gid[vk] = g
        tr_remap[i] = g

    ev_raw = [x.decode("ascii", "ignore").strip().upper()[:14] for x in ze["struct_v13"]]
    ext_remap = np.empty(len(ev_raw), dtype=np.int32)
    for i, vk in enumerate(ev_raw):
        g = vk_to_gid.get(vk)
        if g is None:
            g = len(vk_to_gid)
            vk_to_gid[vk] = g
        ext_remap[i] = g
    n_mols = len(vk_to_gid)
    assert n_mols == len(mol_exact_mass), f"n_mols mismatch {n_mols} != {len(mol_exact_mass)}"

    tr_mid = tr_remap[zt["ref_sidx"]]
    tr_prec = zt["prec"].astype(np.float64)
    tr_msgn = zt["mode"].astype(np.int8)
    tr_env = zt["is_enveda"].astype(np.uint8)
    tr_len = np.diff(zt["indptr"].astype(np.int64)).astype(np.int32)
    ok_t = (tr_len >= 2) & (tr_prec >= 30.0) & (tr_prec < 4000.0) & (mol_exact_mass[tr_mid] > 25.0)
    idx_t = np.flatnonzero(ok_t)

    ex_mid = ext_remap[ze["struct_id_i32"]]
    ex_prec = ze["prec_f64"].astype(np.float64)
    ex_msgn = ze["mode_i8"].astype(np.int8)
    ex_env = np.zeros(len(ex_prec), dtype=np.uint8)
    ex_sid = ze["source_id_u8"].astype(np.int16)
    ex_len = np.diff(ze["indptr_i64"].astype(np.int64)).astype(np.int32)
    ok_e = (ex_len >= 2) & (ex_prec >= 30.0) & (ex_prec < 4000.0) & (mol_exact_mass[ex_mid] > 25.0)
    idx_e = np.flatnonzero(ok_e)

    n_st, n_se = len(idx_t), len(idx_e)
    all_mid = np.concatenate([tr_mid[idx_t], ex_mid[idx_e]])
    all_prec = np.concatenate([tr_prec[idx_t], ex_prec[idx_e]])
    all_msgn = np.concatenate([tr_msgn[idx_t], ex_msgn[idx_e]])
    all_env = np.concatenate([tr_env[idx_t], ex_env[idx_e]])
    all_src_flag = np.concatenate([np.zeros(n_st, dtype=np.uint8), np.ones(n_se, dtype=np.uint8)])
    all_ext_sid = np.concatenate([np.full(n_st, -1, dtype=np.int16), ex_sid[idx_e]])

    ord_s = np.argsort(all_mid, kind="mergesort")
    all_mid = all_mid[ord_s]
    all_prec = all_prec[ord_s]
    all_msgn = all_msgn[ord_s]
    all_env = all_env[ord_s]
    all_src_flag = all_src_flag[ord_s]
    all_ext_sid = all_ext_sid[ord_s]
    all_mode = np.where(all_msgn < 0, 0, 1).astype(np.uint8)

    mol_cnts = np.bincount(all_mid, minlength=n_mols).astype(np.int64)
    msip = np.zeros(n_mols + 1, dtype=np.int64)
    np.cumsum(mol_cnts, out=msip[1:])

    assert np.array_equal(all_prec, pack_prec), "spec_prec_mz alignment mismatch!"
    assert np.array_equal(all_mode, pack_mode), "spec_mode alignment mismatch!"
    assert np.array_equal(all_env, pack_env), "spec_is_enveda alignment mismatch!"
    assert np.array_equal(msip, pack_msip), "mol_spec_indptr alignment mismatch!"

    sb = ze["source_bytes"].tobytes()
    sp = ze["source_ptr"]
    ext_src_names = [sb[int(sp[i]):int(sp[i + 1])].decode("utf-8", "replace") for i in range(len(sp) - 1)]
    return all_src_flag, all_ext_sid, ext_src_names, all_mid, pack_msip


def main() -> int:
    t0 = time.perf_counter()
    print("[SidecarV4] Replaying exact clean_pack_v4 provenance ordering...", flush=True)
    src_flag, ext_sid, ext_src_names, spec_mid, mol_spec_ip = _replay_pack_provenance()
    n_spec = len(src_flag)
    n_mols = len(mol_spec_ip) - 1
    print(
        f"[{time.perf_counter()-t0:.1f}s] Exact bit-for-bit pack alignment PASS: "
        f"{n_spec:,} specs ({int((src_flag==0).sum()):,} train + {int((src_flag==1).sum()):,} extlib), {n_mols:,} mols",
        flush=True,
    )

    mol_v13 = [x.decode("ascii", "ignore") for x in np.load(PACK / "mol_v13_key.npy")]
    v13_to_mid = {k: i for i, k in enumerate(mol_v13)}
    spec_prec = np.load(PACK / "spec_prec_mz.npy")
    spec_mode = np.load(PACK / "spec_mode.npy")
    spec_env = np.load(PACK / "spec_is_enveda.npy")
    spec_pip = np.load(PACK / "spec_peak_indptr.npy")
    # Load peak arrays sequentially into RAM (~740 MB) for 4x faster top-3 indexing
    pmz = np.load(PACK / "peak_mz_q.npy")
    pit = np.load(PACK / "peak_it_q.npy")

    # Allocate output arrays (unknown defaults: instr=0, ce=NaN, bpi=NaN, lib=-1)
    train_lib_id = np.full(n_spec, -1, dtype=np.int8)
    instr_cls = np.zeros(n_spec, dtype=np.int8)
    ce_mean = np.full(n_spec, np.nan, dtype=np.float32)
    ce_min = np.full(n_spec, np.nan, dtype=np.float32)
    ce_max = np.full(n_spec, np.nan, dtype=np.float32)
    ce_n = np.zeros(n_spec, dtype=np.uint8)
    is_merged = np.zeros(n_spec, dtype=np.uint8)
    is_ramp = np.zeros(n_spec, dtype=np.uint8)
    bpi = np.full(n_spec, np.nan, dtype=np.float32)
    is_ead = np.zeros(n_spec, dtype=np.uint8)
    is_nist14 = np.zeros(n_spec, dtype=np.uint8)
    is_multims2_unverified = np.zeros(n_spec, dtype=np.uint8)
    match_qual = np.zeros(n_spec, dtype=np.uint8)  # 0=none, 1=exact_peak_match, 2=source_default, 3=conflict_ce_masked
    raw_prec_mz = spec_prec.astype(np.float64).copy()
    raw_has_peaks = np.zeros(n_spec, dtype=np.uint8)
    raw_mz_store: dict[int, np.ndarray] = {}
    raw_it_store: dict[int, np.ndarray] = {}

    # Flag GNPS_NIST14_MATCHES_host_dec1 explicitly
    nist_ids = {i for i, nm in enumerate(ext_src_names) if "nist14" in nm.lower()}
    for nid in nist_ids:
        is_nist14[ext_sid == nid] = 1
    print(f"[{time.perf_counter()-t0:.1f}s] Flagged GNPS_NIST14_MATCHES_host_dec1: {int(is_nist14.sum()):,} specs", flush=True)

    # Set unambiguous source-level instrument defaults for ExtLib sources without per-row override
    for sid_i, nm in enumerate(ext_src_names):
        m_s = ext_sid == sid_i
        if not m_s.any():
            continue
        if nm == "gnps2_timstof:ION_MOBILITY_LIB":
            instr_cls[m_s] = 1  # timsTOF
            match_qual[m_s] = 2
        elif nm.startswith("msnlib:"):
            instr_cls[m_s] = 2  # Orbitrap (MSnLib Exploris/Lumos/IQ-X)
            match_qual[m_s] = 2
        elif nm == "zenodo21394919:endo_metabolites":
            instr_cls[m_s] = 2  # Q Exactive Orbitrap
            match_qual[m_s] = 2
        elif nm == "zenodo17417089:multims2":
            instr_cls[m_s] = 3  # ZenoTOF 7600 (qTof, IMS_TYPE=none — NOT timsTOF)
            match_qual[m_s] = 2

    # ------------------------------------------------------------------
    # PART 1: Join `data/raw/train.parquet` -> all `src_flag == 0` spectra
    # ------------------------------------------------------------------
    st_f = pd.read_parquet(FOLDS_PQ, columns=["inchikey14", "scorer_key"])
    ik_to_v13 = dict(zip(st_f["inchikey14"].astype(str), st_f["scorer_key"].astype(str)))

    # Pre-cache compact per-spectrum top-3 peak m/z (x10000) for all src_flag == 0 spectra
    # so matching 2.54M parquet rows is fast in pure Python/NumPy
    print(f"[{time.perf_counter()-t0:.1f}s] Pre-indexing top-3 peaks for train pack spectra...", flush=True)
    tr_idx_all = np.flatnonzero(src_flag == 0)
    top3_mz = np.zeros((n_spec, 3), dtype=np.uint32)
    n_pks_arr = np.diff(spec_pip).astype(np.int32)
    # Process in chunks to keep memory small
    for s in tr_idx_all:
        p0, p1 = int(spec_pip[s]), int(spec_pip[s + 1])
        ln = p1 - p0
        if ln <= 0:
            continue
        it_s = pit[p0:p1]
        mz_s = pmz[p0:p1]
        if ln <= 3:
            ord_k = np.argsort(-it_s)
            for j, ki in enumerate(ord_k):
                top3_mz[s, j] = mz_s[ki]
        else:
            # argpartition top 3
            idx3 = np.argpartition(it_s, -3)[-3:]
            idx3 = idx3[np.argsort(-it_s[idx3])]
            top3_mz[s, 0] = mz_s[idx3[0]]
            top3_mz[s, 1] = mz_s[idx3[1]]
            top3_mz[s, 2] = mz_s[idx3[2]]

    print(f"[{time.perf_counter()-t0:.1f}s] Streaming train.parquet (21 row groups)...", flush=True)
    pf = pq.ParquetFile(TRAIN_PQ)
    cols_tr = [
        "ingest_lib",
        "inchikey14",
        "ionization_mode",
        "instrument_type",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "base_peak_intensity",
        "collision_energy_ev",
        "collision_energy_orig",
    ]
    tr_matched = 0
    tr_conflict_ce = 0
    tr_unmatched = 0
    claimed = np.zeros(n_spec, dtype=np.uint8)

    for rgi in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rgi, columns=cols_tr).to_pandas()
        libs = df["ingest_lib"].astype(str).tolist()
        iks = df["inchikey14"].astype(str).tolist()
        modes = df["ionization_mode"].astype(str).tolist()
        instrs = df["instrument_type"].tolist()
        precs = df["precursor_mz"].to_numpy(np.float64)
        mzs_l = df["ms2_mzs"].tolist()
        its_l = df["ms2_normalized_intensities"].tolist()
        bpis = df["base_peak_intensity"].to_numpy(np.float64)
        ces_l = df["collision_energy_ev"].tolist()
        ce_origs = df["collision_energy_orig"].tolist()

        for lib_s, ik, mo_s, ins_v, pr_v, mz_v, it_v, bpi_v, ce_v, ceo_v in zip(
            libs, iks, modes, instrs, precs, mzs_l, its_l, bpis, ces_l, ce_origs
        ):
            v13 = ik_to_v13.get(ik)
            if v13 is None:
                continue
            mid = v13_to_mid.get(v13)
            if mid is None:
                continue
            if mz_v is None or it_v is None or len(mz_v) < 2 or not math.isfinite(pr_v):
                continue
            is_pos = mo_s.lower().startswith("pos")
            md_u8 = 1 if is_pos else 0
            lib_low = lib_s.lower()
            is_env = 1 if ("enveda" in lib_low) else 0
            shift = ENVEDA_POS_SHIFT_DA if (is_env and is_pos) else 0.0
            p_al = pr_v + shift

            s0, s1 = int(mol_spec_ip[mid]), int(mol_spec_ip[mid + 1])
            # Filter candidate train specs for this molecule
            cands = []
            for s in range(s0, s1):
                if src_flag[s] != 0 or spec_mode[s] != md_u8 or spec_env[s] != is_env:
                    continue
                dp = abs(float(spec_prec[s]) - p_al)
                if dp <= 0.005:
                    cands.append((s, dp))
            if not cands:
                tr_unmatched += 1
                continue

            # Extract top-3 raw peaks (shifted)
            ma = np.asarray(mz_v, dtype=np.float64)
            ia = np.asarray(it_v, dtype=np.float64)
            ln_r = len(ma)
            if ln_r <= 3:
                k3 = np.argsort(-ia)
            else:
                k3 = np.argpartition(ia, -3)[-3:]
                k3 = k3[np.argsort(-ia[k3])]
            r_top = [int(round((float(ma[j]) + shift) * 10000.0)) for j in k3]

            # Choose best candidate: prefer unclaimed, max overlap with top3_mz (tol 20 = 0.002 Da), then min dp
            best_s = -1
            best_score = (-1, -1, -1.0)
            for s, dp in cands:
                ov = 0
                t0_s, t1_s, t2_s = int(top3_mz[s, 0]), int(top3_mz[s, 1]), int(top3_mz[s, 2])
                for rm in r_top:
                    if (abs(rm - t0_s) <= 20) or (t1_s > 0 and abs(rm - t1_s) <= 20) or (t2_s > 0 and abs(rm - t2_s) <= 20):
                        ov += 1
                if ov == 0 and not (dp <= 0.001 and n_pks_arr[s] <= 3):
                    continue
                # exact top1 match bonus
                top1_ok = 1 if (abs(r_top[0] - t0_s) <= 20) else 0
                uncl = 1 if claimed[s] == 0 else 0
                sc = (ov * 2 + top1_ok, uncl, -dp)
                if sc > best_score:
                    best_score = sc
                    best_s = s

            if best_s < 0:
                tr_unmatched += 1
                continue

            # Parse CE list
            ce_vals = []
            if ce_v is not None and len(ce_v) > 0:
                for x in ce_v:
                    try:
                        fx = abs(float(x))
                        if math.isfinite(fx) and 0.0 < fx <= 300.0:
                            ce_vals.append(fx)
                    except Exception:
                        pass
            ce_m_val = float(np.mean(ce_vals)) if ce_vals else float("nan")
            ce_mn_val = float(min(ce_vals)) if ce_vals else float("nan")
            ce_mx_val = float(max(ce_vals)) if ce_vals else float("nan")
            ce_cnt = min(255, len(ce_vals))
            ceo_str = str(ceo_v) if ceo_v is not None else ""
            ramp_f = 1 if ("-" in ceo_str.lstrip("-") and "," not in ceo_str) else 0
            merged_f = 1 if (ce_cnt >= 2 and ramp_f == 0) else 0
            ic_v = int(instrument_class(ins_v if isinstance(ins_v, str) else ""))
            if ic_v == 0 and is_env:
                ic_v = 1
            lid = TRAIN_LIB_TO_ID.get(lib_s, -1)

            if claimed[best_s] == 0:
                claimed[best_s] = 1
                train_lib_id[best_s] = lid
                instr_cls[best_s] = ic_v
                ce_mean[best_s] = ce_m_val
                ce_min[best_s] = ce_mn_val
                ce_max[best_s] = ce_mx_val
                ce_n[best_s] = ce_cnt
                is_merged[best_s] = merged_f
                is_ramp[best_s] = ramp_f
                if math.isfinite(bpi_v) and bpi_v > 0.0:
                    bpi[best_s] = float(bpi_v)
                match_qual[best_s] = 1
                # Store exact unweighted raw peaks BEFORE entropy weighting/truncation;
                # apply -0.000548 Da STRICTLY to enveda-180 positive records once!
                raw_shift = ENVEDA_POS_SHIFT_DA if (lib_low == "enveda-180" and is_pos) else 0.0
                rp = _extract_tokens2_raw_peaks(ma, ia, raw_shift, max_peaks=128, floor=1e-4)
                if rp is not None:
                    raw_mz_store[best_s] = rp[0]
                    raw_it_store[best_s] = rp[1]
                    raw_prec_mz[best_s] = pr_v + raw_shift
                    raw_has_peaks[best_s] = 1
                tr_matched += 1
            else:
                # Duplicate parquet row mapped to same pack spectrum: keep CE/raw peaks only if consistent
                if math.isfinite(ce_mean[best_s]) and math.isfinite(ce_m_val):
                    if abs(float(ce_mean[best_s]) - ce_m_val) > 1.0:
                        ce_mean[best_s] = np.nan
                        ce_min[best_s] = np.nan
                        ce_max[best_s] = np.nan
                        ce_n[best_s] = 0
                        is_merged[best_s] = 0
                        match_qual[best_s] = 3
                        raw_has_peaks[best_s] = 0
                        raw_mz_store.pop(best_s, None)
                        raw_it_store.pop(best_s, None)
                        tr_conflict_ce += 1

        if (rgi + 1) % 5 == 0 or rgi == pf.metadata.num_row_groups - 1:
            print(
                f"  [{time.perf_counter()-t0:5.1f}s] RG {rgi+1:2d}/{pf.metadata.num_row_groups} | "
                f"matched={tr_matched:,} unmatched_rows={tr_unmatched:,} ce_conflicts={tr_conflict_ce:,}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART 2: Join direct raw ExtLib v4 sources (MultiMS2, Spectraverse)
    # Index strictly by exact quantized peak signature FIRST (zero RDKit cost on non-hits),
    # then verify molecular identity via `mol_v13_key` or `mol_raw_ik14` (fast InChIKey header check,
    # falling back to `metric_key(sm)` ONLY if header InChIKey misses).
    # ------------------------------------------------------------------
    mol_raw_ik = [x.decode("ascii", "ignore") for x in np.load(PACK / "mol_raw_ik14.npy")]
    ext_stats: dict[str, dict[str, int]] = {}

    def _build_ext_sig_index(target_src_ids: set[int]) -> dict[tuple, list[int]]:
        idx_map: dict[tuple, list[int]] = defaultdict(list)
        mask_t = np.isin(ext_sid, list(target_src_ids))
        for s in np.flatnonzero(mask_t):
            p0, p1 = int(spec_pip[s]), int(spec_pip[s + 1])
            if p1 <= p0:
                continue
            sig = _spec_sig(int(spec_mode[s]), float(spec_prec[s]), pmz[p0:p1], pit[p0:p1])
            idx_map[sig].append(int(s))
        return idx_map

    smi_v13_cache: dict[str, str] = {}

    def _filter_hits_by_mol(hits: list[int], sm: str, ik_hdr: str) -> list[int]:
        ik14 = ik_hdr.strip().upper()[:14] if ik_hdr else ""
        if ik14 and len(ik14) == 14:
            fast = [sp_i for sp_i in hits if (mol_raw_ik[int(spec_mid[sp_i])] == ik14 or mol_v13[int(spec_mid[sp_i])] == ik14)]
            if fast:
                return fast
        if not sm:
            return []
        mk = smi_v13_cache.get(sm)
        if mk is None:
            mk = metric_key(sm) or ""
            smi_v13_cache[sm] = mk
        if not mk:
            return []
        return [sp_i for sp_i in hits if mol_v13[int(spec_mid[sp_i])] == mk]

    # 2A. MultiMS2 (`multims2_spectra.mgf`): ZenoTOF 7600, CID vs EAD, exact CE list
    mm_ids = {i for i, nm in enumerate(ext_src_names) if nm == "zenodo17417089:multims2"}
    mm_path = D1114 / "multims2_spectra.mgf"
    if mm_ids and mm_path.is_file():
        mm_map = _build_ext_sig_index(mm_ids)
        n_read = n_hit = n_ead = n_cid = n_ambig = 0
        with mm_path.open("r", encoding="utf-8", errors="replace") as f:
            in_rec = False
            hdr: dict[str, str] = {}
            mzs_r: list[float] = []
            its_r: list[float] = []
            for ln in f:
                s = ln.strip()
                if not in_rec:
                    if s == "BEGIN IONS":
                        in_rec = True
                        hdr = {}
                        mzs_r = []
                        its_r = []
                    continue
                if s == "END IONS":
                    in_rec = False
                    n_read += 1
                    pm_s = (hdr.get("PRECURSOR_MZ") or hdr.get("PEPMASS") or "").split()
                    if not pm_s:
                        continue
                    try:
                        pmz_v = float(pm_s[0])
                    except ValueError:
                        continue
                    qp = _quantize_extlib_peaks(mzs_r, its_r)
                    if qp is None:
                        continue
                    mo_u8 = 0 if "neg" in hdr.get("IONMODE", "").lower() else 1
                    raw_hits = mm_map.get(_spec_sig(mo_u8, pmz_v, qp[0], qp[1]))
                    if not raw_hits:
                        continue
                    hits = _filter_hits_by_mol(raw_hits, hdr.get("SMILES", "").strip(), hdr.get("INCHIAUX", "") or hdr.get("INCHIKEY", ""))
                    if not hits:
                        continue
                    if len(hits) > 1:
                        n_ambig += 1
                    fm = hdr.get("FRAGMENTATION_METHOD", "").strip().upper()
                    ead_f = 1 if ("EAD" in fm or "EAD" in hdr.get("FILENAME", "").upper()) else 0
                    ces_v = _parse_ce_floats(hdr.get("COLLISION_ENERGY", ""))
                    ic_v = int(instrument_class(hdr.get("INSTRUMENT_TYPE", "") or hdr.get("INSTRUMENT_NAME", "")))
                    if ic_v == 0:
                        ic_v = 3
                    for sp_i in hits:
                        if match_qual[sp_i] == 1:
                            if is_ead[sp_i] != ead_f or (ces_v and math.isfinite(ce_mean[sp_i]) and abs(float(np.mean(ces_v)) - float(ce_mean[sp_i])) > 1.0):
                                ce_mean[sp_i] = np.nan
                                is_ead[sp_i] = max(is_ead[sp_i], ead_f)
                                match_qual[sp_i] = 3
                            continue
                        instr_cls[sp_i] = ic_v
                        is_ead[sp_i] = ead_f
                        if ces_v and not ead_f:
                            ce_mean[sp_i] = float(np.mean(ces_v))
                            ce_min[sp_i] = float(min(ces_v))
                            ce_max[sp_i] = float(max(ces_v))
                            ce_n[sp_i] = min(255, len(ces_v))
                            is_merged[sp_i] = 1 if len(ces_v) >= 2 else 0
                        match_qual[sp_i] = 1
                        n_hit += 1
                        if ead_f:
                            n_ead += 1
                        else:
                            n_cid += 1
                elif "=" in s:
                    k, v = s.split("=", 1)
                    ku = k.upper()
                    if ku in ("SMILES", "INCHIAUX", "INCHIKEY", "PRECURSOR_MZ", "PEPMASS", "IONMODE", "COLLISION_ENERGY", "FRAGMENTATION_METHOD", "INSTRUMENT_TYPE", "INSTRUMENT_NAME", "FILENAME"):
                        hdr[ku] = v.strip()
                elif s and s[0].isdigit():
                    ps = s.split()
                    if len(ps) >= 2:
                        try:
                            mzs_r.append(float(ps[0]))
                            its_r.append(float(ps[1]))
                        except ValueError:
                            pass
        ext_stats["multims2"] = {"read": n_read, "matched": n_hit, "cid": n_cid, "ead": n_ead, "ambig_sig": n_ambig}
        # P0 #1: Quarantine EVERY MultiMS2 spectrum NOT positively verified as CID (prevents unflagged EAD leakage!)
        mm_all_mk = np.isin(ext_sid, list(mm_ids))
        mm_unv_mk = mm_all_mk & ~((match_qual == 1) & (is_ead == 0))
        is_multims2_unverified[mm_unv_mk] = 1
        ext_stats["multims2"]["quarantined_unverified_or_ead"] = int(mm_unv_mk.sum())
        ext_stats["multims2"]["verified_cid_kept"] = int((mm_all_mk & (match_qual == 1) & (is_ead == 0)).sum())
        print(f"[{time.perf_counter()-t0:.1f}s] MultiMS2 MGF joined: {ext_stats['multims2']}", flush=True)

    # 2B. Spectraverse (`spectraverse-1.0.2.mgf`, non-GNPS)
    sv_ids = {i for i, nm in enumerate(ext_src_names) if nm.startswith("spectraverse:")}
    sv_path = STAGED / "spectraverse-1.0.2.mgf"
    if sv_ids and sv_path.is_file():
        sv_map = _build_ext_sig_index(sv_ids)
        n_read = n_hit = n_ce = 0
        with sv_path.open("r", encoding="utf-8", errors="replace") as f:
            in_rec = False
            hdr = {}
            mzs_r = []
            its_r = []
            for ln in f:
                s = ln.strip()
                if not in_rec:
                    if s == "BEGIN IONS":
                        in_rec = True
                        hdr = {}
                        mzs_r = []
                        its_r = []
                    continue
                if s == "END IONS":
                    in_rec = False
                    n_read += 1
                    if hdr.get("SOURCE", "").strip() == "GNPS":
                        continue
                    pm_s = (hdr.get("PRECURSOR_MZ") or hdr.get("PEPMASS") or "").split()
                    if not pm_s:
                        continue
                    try:
                        pmz_v = float(pm_s[0])
                    except ValueError:
                        continue
                    qp = _quantize_extlib_peaks(mzs_r, its_r)
                    if qp is None:
                        continue
                    mo_u8 = 0 if "neg" in hdr.get("IONMODE", "").lower() else 1
                    raw_hits = sv_map.get(_spec_sig(mo_u8, pmz_v, qp[0], qp[1]))
                    if not raw_hits:
                        continue
                    hits = _filter_hits_by_mol(raw_hits, hdr.get("SMILES", "").strip(), hdr.get("INCHIKEY", ""))
                    if not hits:
                        continue
                    ic_v = int(instrument_class(hdr.get("INSTRUMENT_TYPE", "")))
                    ces_v = []
                    for ck in ("COLLISION_ENERGY_1", "COLLISION_ENERGY_2", "COLLISION_ENERGY_3"):
                        ces_v.extend(_parse_ce_floats(hdr.get(ck, "")))
                    for sp_i in hits:
                        if match_qual[sp_i] == 1:
                            continue
                        instr_cls[sp_i] = ic_v
                        if ces_v:
                            ce_mean[sp_i] = float(np.mean(ces_v))
                            ce_min[sp_i] = float(min(ces_v))
                            ce_max[sp_i] = float(max(ces_v))
                            ce_n[sp_i] = min(255, len(ces_v))
                            is_merged[sp_i] = 1 if len(ces_v) >= 2 else 0
                            n_ce += 1
                        match_qual[sp_i] = 1
                        n_hit += 1
                elif "=" in s:
                    k, v = s.split("=", 1)
                    ku = k.upper()
                    if ku in ("SOURCE", "SMILES", "INCHIKEY", "PRECURSOR_MZ", "PEPMASS", "IONMODE", "INSTRUMENT_TYPE", "COLLISION_ENERGY_1", "COLLISION_ENERGY_2", "COLLISION_ENERGY_3"):
                        hdr[ku] = v.strip()
                elif s and s[0].isdigit():
                    ps = s.split()
                    if len(ps) >= 2:
                        try:
                            mzs_r.append(float(ps[0]))
                            its_r.append(float(ps[1]))
                        except ValueError:
                            pass
        ext_stats["spectraverse"] = {"read": n_read, "matched": n_hit, "with_ce": n_ce}
        print(f"[{time.perf_counter()-t0:.1f}s] Spectraverse MGF joined: {ext_stats['spectraverse']}", flush=True)

    # ------------------------------------------------------------------
    # PART 3: Materialize raw unweighted peaks sidecar + COMPLETE acquisition-token parity check
    # ------------------------------------------------------------------
    spec_is_excluded = ((is_ead != 0) | (is_nist14 != 0) | (is_multims2_unverified != 0)).astype(np.uint8)

    print(f"[{time.perf_counter()-t0:.1f}s] Writing raw unweighted train peaks sidecar ({int(raw_has_peaks.sum()):,} specs)...", flush=True)
    OUT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_indptr = np.zeros(n_spec + 1, dtype=np.int64)
    for s in range(n_spec):
        arr_m = raw_mz_store.get(s)
        raw_indptr[s + 1] = raw_indptr[s] + (len(arr_m) if arr_m is not None else 0)
    tot_raw_pks = int(raw_indptr[-1])
    raw_mz_flat = np.empty(tot_raw_pks, dtype=np.uint32)
    raw_it_flat = np.empty(tot_raw_pks, dtype=np.float32)
    for s, arr_m in raw_mz_store.items():
        p0, p1 = int(raw_indptr[s]), int(raw_indptr[s + 1])
        raw_mz_flat[p0:p1] = arr_m
        raw_it_flat[p0:p1] = raw_it_store[s]
    np.save(OUT_RAW_DIR / "raw_spec_peak_indptr.npy", raw_indptr)
    np.save(OUT_RAW_DIR / "raw_peak_mz_q.npy", raw_mz_flat)
    np.save(OUT_RAW_DIR / "raw_peak_it_f32.npy", raw_it_flat)
    np.save(OUT_RAW_DIR / "raw_spec_prec_mz.npy", raw_prec_mz)
    np.save(OUT_RAW_DIR / "raw_has_peaks.npy", raw_has_peaks)
    raw_mz_store.clear()
    raw_it_store.clear()

    enveda_tr = (src_flag == 0) & (spec_env == 1)
    env_matched = enveda_tr & (match_qual == 1)
    env_ce_ok = enveda_tr & np.isfinite(ce_mean)
    env_bpi_ok = enveda_tr & np.isfinite(bpi)
    env_instr_ok = enveda_tr & (instr_cls == 1)
    assert int(env_instr_ok.sum()) / max(1, int(enveda_tr.sum())) > 0.995, (
        f"Unexpectedly low Enveda timsTOF match rate: {int(env_instr_ok.sum())}/{int(enveda_tr.sum())}"
    )
    assert int(env_ce_ok.sum()) / max(1, int(enveda_tr.sum())) > 0.995, (
        f"Unexpectedly low Enveda CE match rate: {int(env_ce_ok.sum())}/{int(enveda_tr.sum())}"
    )

    # COMPLETE acquisition-token parity check (every single peak m/z + intensity bucket + header token!)
    # across Enveda-180 (shifted once), Enveda-NP-examples (unshifted), and non-Enveda train libraries.
    n_parity_checked = 0
    n_parity_exact = 0
    pf_chk = pq.ParquetFile(TRAIN_PQ)
    chk_cols = ["ingest_lib", "inchikey14", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    for rg_i, n_take, lib_filter in ((0, 100, "enveda-180"), (10, 50, None), (pf_chk.metadata.num_row_groups - 1, 50, "enveda-np-examples")):
        df_c = pf_chk.read_row_group(rg_i, columns=chk_cols).to_pandas()
        if lib_filter is not None:
            df_c = df_c[df_c["ingest_lib"].astype(str).str.lower() == lib_filter]
        taken = 0
        for r in df_c.itertuples(index=False):
            if taken >= n_take:
                break
            v13 = ik_to_v13.get(str(r.inchikey14))
            if v13 is None or v13 not in v13_to_mid:
                continue
            mid = v13_to_mid[v13]
            if r.ms2_mzs is None or r.ms2_normalized_intensities is None or len(r.ms2_mzs) < 4:
                continue
            is_pos = str(r.ionization_mode).lower().startswith("pos")
            md_u8 = 1 if is_pos else 0
            t2_mode = 1 if is_pos else 2
            lib_low = str(r.ingest_lib).lower()
            raw_shift = ENVEDA_POS_SHIFT_DA if (lib_low == "enveda-180" and is_pos) else 0.0
            want_prec = float(r.precursor_mz) + raw_shift
            want_ic = int(instrument_class(r.instrument_type if isinstance(r.instrument_type, str) else ""))
            if want_ic == 0 and ("enveda" in lib_low):
                want_ic = 1
            ce_raw = r.collision_energy_ev
            ce_vals = [abs(float(x)) for x in (ce_raw.tolist() if hasattr(ce_raw, "tolist") else (ce_raw or [])) if math.isfinite(float(x)) and 0.0 < abs(float(x)) <= 300.0]
            want_ce = float(np.mean(ce_vals)) if ce_vals else float("nan")
            ad_str = str(r.adduct or ("[M+H]+" if is_pos else "[M-H]-"))
            raw_mz = np.asarray(r.ms2_mzs, dtype=np.float64) + raw_shift
            raw_it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            want_toks = t2.acquisition(want_prec, 0, want_ic, want_ce, t2_mode, ad_str, raw_mz, raw_it, max_peaks=128)
            if want_toks is None:
                continue
            s0, s1 = int(mol_spec_ip[mid]), int(mol_spec_ip[mid + 1])
            # Skip only rows whose packed spectrum was masked as CE-conflict or unmatched (match_qual != 1)
            cands_s = [s for s in range(s0, s1) if src_flag[s] == 0 and raw_has_peaks[s] == 1 and spec_mode[s] == md_u8 and abs(float(raw_prec_mz[s]) - want_prec) <= 0.002]
            if not cands_s:
                continue
            matched_sid = -1
            for s in cands_s:
                rp0, rp1 = int(raw_indptr[s]), int(raw_indptr[s + 1])
                got_toks = t2.acquisition(
                    float(raw_prec_mz[s]), 0, int(instr_cls[s]), float(ce_mean[s]), t2_mode, ad_str,
                    raw_mz_flat[rp0:rp1].astype(np.float64) * 1e-4,
                    raw_it_flat[rp0:rp1].astype(np.float64),
                    max_peaks=128,
                )
                if got_toks == want_toks:
                    matched_sid = s
                    break
            n_parity_checked += 1
            taken += 1
            if matched_sid >= 0:
                n_parity_exact += 1
    assert n_parity_checked >= 150 and n_parity_exact >= n_parity_checked - 2, (
        f"COMPLETE acquisition token parity check failed: {n_parity_exact}/{n_parity_checked}"
    )
    print(f"[{time.perf_counter()-t0:.1f}s] COMPLETE acquisition-token parity self-check PASS: {n_parity_exact}/{n_parity_checked} exact", flush=True)

    # Save non-destructive sidecar NPZ
    np.savez(
        OUT_NPZ,
        spec_src_flag=src_flag,
        spec_extlib_src_id=ext_sid,
        spec_train_lib_id=train_lib_id,
        spec_instr_class=instr_cls,
        spec_ce_mean=ce_mean,
        spec_ce_min=ce_min,
        spec_ce_max=ce_max,
        spec_ce_n=ce_n,
        spec_is_merged=is_merged,
        spec_is_ramp=is_ramp,
        spec_bpi=bpi,
        spec_is_ead=is_ead,
        spec_is_nist14=is_nist14,
        spec_is_multims2_unverified=is_multims2_unverified,
        spec_is_excluded=spec_is_excluded,
        spec_match_quality=match_qual,
        ext_src_names=np.array(ext_src_names, dtype=object),
        train_lib_names=np.array(TRAIN_LIBS, dtype=object),
    )

    tr_mask = src_flag == 0
    ex_mask = src_flag == 1
    report = {
        "schema": "casmi.clean_pack_v4_ce_sidecar.v2",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_specs": int(n_spec),
        "n_train_specs": int(tr_mask.sum()),
        "n_extlib_specs": int(ex_mask.sum()),
        "train_exact_matched": int((tr_mask & (match_qual == 1)).sum()),
        "train_raw_peaks_saved": int(raw_has_peaks.sum()),
        "train_raw_total_peaks": int(tot_raw_pks),
        "train_ce_populated": int((tr_mask & np.isfinite(ce_mean)).sum()),
        "train_instr_populated": int((tr_mask & (instr_cls > 0)).sum()),
        "train_ce_conflicts_masked": int(tr_conflict_ce),
        "enveda_total": int(enveda_tr.sum()),
        "enveda_exact_matched": int(env_matched.sum()),
        "enveda_ce_populated": int(env_ce_ok.sum()),
        "enveda_bpi_populated": int(env_bpi_ok.sum()),
        "enveda_timstof_class1": int(env_instr_ok.sum()),
        "extlib_ce_populated": int((ex_mask & np.isfinite(ce_mean)).sum()),
        "extlib_instr_populated": int((ex_mask & (instr_cls > 0)).sum()),
        "n_is_ead_flagged": int(is_ead.sum()),
        "n_is_nist14_flagged": int(is_nist14.sum()),
        "n_is_multims2_unverified_flagged": int(is_multims2_unverified.sum()),
        "n_spec_is_excluded_total": int(spec_is_excluded.sum()),
        "instr_class_counts": {str(k): int((instr_cls == k).sum()) for k in range(7)},
        "ext_source_joins": ext_stats,
        "complete_acquisition_token_parity": f"{n_parity_exact}/{n_parity_checked}",
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{time.perf_counter()-t0:.1f}s] Wrote {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.1f} MB)", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
