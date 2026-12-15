#!/usr/bin/env python3
"""Fast (~45s) supplement writing exact `vocabulary.json` adduct ID & charge token for raw train peaks."""
from __future__ import annotations
import os

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
PACK = C7 / "clean_pack_v4"
RAW = C7 / "clean_pack_v4_rawpeaks"
SIDECAR = C7 / "clean_pack_v4_ce_sidecar.npz"
VOCAB = NIGHT / "v4_bundle/pm9_mirror/vocabulary.json"
TRAIN_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "data/raw/train.parquet"
FOLDS_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "var/rebuilt_identity_folds_v1/structures.parquet"

sys.path.insert(0, os.path.join(os.environ.get("CASMI_REPO_DIR", "."), "src"))
from casmi import tokens2 as t2  # noqa: E402
from casmi.spectrum_queries import instrument_class  # noqa: E402

ENVEDA_POS_SHIFT_DA = -0.000548


def main() -> int:
    t0 = time.perf_counter()
    vocab = json.loads(VOCAB.read_text())
    ad_names = vocab["adducts"]
    fm_ad_map = {a: i for i, a in enumerate(ad_names)}

    mol_v13 = [x.decode("ascii", "ignore") for x in np.load(PACK / "mol_v13_key.npy")]
    v13_to_mid = {k: i for i, k in enumerate(mol_v13)}
    mol_spec_ip = np.load(PACK / "mol_spec_indptr.npy")
    spec_mode = np.load(PACK / "spec_mode.npy")

    raw_ip = np.load(RAW / "raw_spec_peak_indptr.npy")
    raw_mz = np.load(RAW / "raw_peak_mz_q.npy", mmap_mode="r")
    raw_it = np.load(RAW / "raw_peak_it_f32.npy", mmap_mode="r")
    raw_pr = np.load(RAW / "raw_spec_prec_mz.npy")
    raw_has = np.load(RAW / "raw_has_peaks.npy")
    sc = np.load(SIDECAR, allow_pickle=True)
    src_flag = sc["spec_src_flag"]
    instr_cls = sc["spec_instr_class"]
    ce_mean = sc["spec_ce_mean"]

    n_spec = len(raw_has)
    raw_fm_aid = np.full(n_spec, -1, dtype=np.int16)
    raw_top1_mz = np.zeros(n_spec, dtype=np.uint32)
    for s in np.flatnonzero(raw_has == 1):
        p0, p1 = int(raw_ip[s]), int(raw_ip[s + 1])
        if p1 > p0:
            best_j = p0 + int(np.argmax(raw_it[p0:p1]))
            raw_top1_mz[s] = raw_mz[best_j]
    print(f"[{time.perf_counter()-t0:.1f}s] Indexed top-1 raw peak for {int((raw_has==1).sum()):,} train specs", flush=True)

    st_f = pd.read_parquet(FOLDS_PQ, columns=["inchikey14", "scorer_key"])
    ik_to_v13 = dict(zip(st_f["inchikey14"].astype(str), st_f["scorer_key"].astype(str)))

    pf = pq.ParquetFile(TRAIN_PQ)
    cols = ["ingest_lib", "inchikey14", "ionization_mode", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    matched = 0
    for rgi in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rgi, columns=cols).to_pandas()
        for lib_s, ik, mo_s, ad_v, pr_v, mz_v, it_v in zip(
            df["ingest_lib"].astype(str),
            df["inchikey14"].astype(str),
            df["ionization_mode"].astype(str),
            df["adduct"],
            df["precursor_mz"].to_numpy(np.float64),
            df["ms2_mzs"],
            df["ms2_normalized_intensities"],
        ):
            v13 = ik_to_v13.get(ik)
            if v13 is None:
                continue
            mid = v13_to_mid.get(v13)
            if mid is None or mz_v is None or it_v is None or len(mz_v) == 0 or not math.isfinite(pr_v):
                continue
            is_pos = mo_s.lower().startswith("pos")
            md_u8 = 1 if is_pos else 0
            lib_low = lib_s.lower()
            raw_shift = ENVEDA_POS_SHIFT_DA if (lib_low == "enveda-180" and is_pos) else 0.0
            want_pr = pr_v + raw_shift
            s0, s1 = int(mol_spec_ip[mid]), int(mol_spec_ip[mid + 1])
            cands = [s for s in range(s0, s1) if raw_has[s] == 1 and spec_mode[s] == md_u8 and abs(float(raw_pr[s]) - want_pr) <= 0.002]
            if not cands:
                continue
            if len(cands) == 1:
                best_s = cands[0]
            else:
                ma = np.asarray(mz_v, dtype=np.float64)
                ia = np.asarray(it_v, dtype=np.float64)
                t1 = int(round((float(ma[int(np.argmax(ia))]) + raw_shift) * 10000.0))
                best_s = min(cands, key=lambda s: (0 if raw_fm_aid[s] < 0 else 1, 0 if abs(int(raw_top1_mz[s]) - t1) <= 20 else 1, abs(float(raw_pr[s]) - want_pr)))
            if raw_fm_aid[best_s] < 0:
                ad_s = str(ad_v) if ad_v is not None else ""
                raw_fm_aid[best_s] = int(fm_ad_map.get(ad_s, 0))
                matched += 1
        if (rgi + 1) % 7 == 0 or rgi == pf.metadata.num_row_groups - 1:
            print(f"  [{time.perf_counter()-t0:.1f}s] RG {rgi+1}/{pf.metadata.num_row_groups} matched_adducts={matched:,}", flush=True)

    np.save(RAW / "raw_fm_adduct_id.npy", raw_fm_aid)
    cov = int(((raw_has == 1) & (raw_fm_aid >= 0)).sum())
    tot = int((raw_has == 1).sum())
    assert cov == tot, f"Incomplete adduct fill: {cov}/{tot}"

    # Verify COMPLETE token-for-token parity INCLUDING real adduct & charge tokens across 3 row groups (300 rows)!
    chk_cols = ["ingest_lib", "inchikey14", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    n_chk = n_ok = 0
    for rgi, n_take, lf in ((0, 100, "enveda-180"), (10, 100, None), (pf.metadata.num_row_groups - 1, 100, "enveda-np-examples")):
        df_c = pf.read_row_group(rgi, columns=chk_cols).to_pandas()
        if lf:
            df_c = df_c[df_c["ingest_lib"].astype(str).str.lower() == lf]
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
            want_pr = float(r.precursor_mz) + raw_shift
            want_ic = int(instrument_class(r.instrument_type if isinstance(r.instrument_type, str) else ""))
            if want_ic == 0 and ("enveda" in lib_low):
                want_ic = 1
            ce_r = r.collision_energy_ev
            ce_vs = [abs(float(x)) for x in (ce_r.tolist() if hasattr(ce_r, "tolist") else (ce_r or [])) if math.isfinite(float(x)) and 0.0 < abs(float(x)) <= 300.0]
            want_ce = float(np.mean(ce_vs)) if ce_vs else float("nan")
            ad_s = str(r.adduct) if r.adduct is not None else ""
            want_ad = int(fm_ad_map.get(ad_s, 0))
            want_ad_nm = ad_names[want_ad]
            want_t = t2.acquisition(want_pr, want_ad, want_ic, want_ce, t2_mode, want_ad_nm, np.asarray(r.ms2_mzs, np.float64) + raw_shift, np.asarray(r.ms2_normalized_intensities, np.float64), max_peaks=128)
            if want_t is None:
                continue
            s0, s1 = int(mol_spec_ip[mid]), int(mol_spec_ip[mid + 1])
            cands = [s for s in range(s0, s1) if src_flag[s] == 0 and raw_has[s] == 1 and spec_mode[s] == md_u8 and abs(float(raw_pr[s]) - want_pr) <= 0.002]
            if not cands:
                continue
            hit = False
            for s in cands:
                p0, p1 = int(raw_ip[s]), int(raw_ip[s + 1])
                fa = int(raw_fm_aid[s])
                got_t = t2.acquisition(float(raw_pr[s]), fa, int(instr_cls[s]), float(ce_mean[s]), t2_mode, ad_names[fa], raw_mz[p0:p1].astype(np.float64) * 1e-4, raw_it[p0:p1].astype(np.float64), max_peaks=128)
                if got_t == want_t:
                    hit = True
                    break
            n_chk += 1
            taken += 1
            if hit:
                n_ok += 1
    print(f"[{time.perf_counter()-t0:.1f}s] Saved raw_fm_adduct_id.npy ({cov:,}/{tot:,}); FULL adduct+peak token parity: {n_ok}/{n_chk}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
