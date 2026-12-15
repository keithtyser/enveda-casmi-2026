"""Build deterministic, zero-scaffold-leakage 5-fold neural & retrieval training pack.

Produces compact, SHA-256-logged tensors in `artifacts/training_pack/` (~250 MB total):
  1. `structures_5fold.parquet`: All 274,195 unique `v13` structures with Murcko-grouped `train_fold` in `0..4`
     guaranteed 100% leak-free with respect to all 4 `CASMI-Unified-CV` panels (both `v13_key` and `murcko_scaffold`).
  2. `struct_fp10119_packed.npz`: Packed `uint8` `10,119`-bit RDKit 2026.03.3 fingerprints `(N_struct, 1265)`
     plus per-fold out-of-fold bit prior frequencies `fold_bit_priors` `(5, 10119)` and `morgan4096_packed` `(N_struct, 512)`.
  3. `train_spectra_csr.npz`: All valid `train.parquet` MS/MS spectra (`-0.00054858 Da` aligned on positive Enveda rows,
     top-128 cleaned peaks in CSR `float32`, chimeric `RIKEN`/`GeMS` rows downweighted, monomeric/polarity flags,
     adduct/mode/instrument/CE metadata, and `struct_idx` / `train_fold`).
  4. `cv_queries_csr.npz`: Pre-aligned query spectra for all 4 `CASMI-Unified-CV` panels in the exact same CSR schema
     so any local or Colab GPU trainer produces zero-leakage OOF predictions across all 4 panels in seconds.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .bits import PACKED_RAW_BYTES, TOTAL_RAW_BITS, _init_worker, raw_10407_packed
from .chem import (
    ENVEDA_LIBS,
    align_enveda_positive_mz,
    is_monomeric_adduct,
    is_polarity_consistent,
    neutral_mass_from_precursor,
)
from .cv_build import assign_scaffold_folds
from .repro import PROJECT_ROOT, record_artifact, resolve_raw_path

ADDUCT_VOCAB = [
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+H-H2O]+",
    "[M+H-2H2O]+",
    "[M]+",
    "[M+2H]2+",
    "[2M+H]+",
    "[2M+Na]+",
    "[M-H]-",
    "[M+FA-H]-",
    "[M+Cl]-",
    "[M+Hac-H]-",
    "[M-H-H2O]-",
    "[M-H-CO2]-",
    "[M-2H]2-",
    "[2M-H]-",
    "OTHER_POS",
    "OTHER_NEG",
    "UNK",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}


ADDUCT_ALIASES = {
    "[M-H2O+H]+": "[M+H-H2O]+",
    "[M-2H2O+H]+": "[M+H-2H2O]+",
    "[M+CH2O2-H]-": "[M+FA-H]-",
    "[M+HCOO]-": "[M+FA-H]-",
    "[M+C2H4O2-H]-": "[M+Hac-H]-",
    "[M+CH3COO]-": "[M+Hac-H]-",
    "[M-H2O-H]-": "[M-H-H2O]-",
    "[M-CO2-H]-": "[M-H-CO2]-",
}


def encode_adduct_id(adduct: str | None, mode_pos: bool) -> int:
    if not isinstance(adduct, str) or not adduct.strip():
        return ADDUCT_TO_ID["UNK"]
    s = adduct.strip()
    s = ADDUCT_ALIASES.get(s, s)
    if s in ADDUCT_TO_ID:
        return ADDUCT_TO_ID[s]
    return ADDUCT_TO_ID["OTHER_POS" if mode_pos else "OTHER_NEG"]


def encode_instrument_id(inst: object, ingest_lib: object = None) -> int:
    """0=timsTOF/QTOF-tims, 1=Orbitrap/FT, 2=QTOF, 3=IonTrap/Other."""
    if isinstance(ingest_lib, str) and ingest_lib in ENVEDA_LIBS:
        return 0
    s = inst.lower() if isinstance(inst, str) else ""
    if "tims" in s or "bruker" in s:
        return 0
    if "orbitrap" in s or "ft" in s or "q-exactive" in s or "lumos" in s or "velos" in s:
        return 1
    if "qtof" in s or "q-tof" in s or "tof" in s:
        return 2
    return 3


def parse_ce_stats(ce_val: object) -> tuple[float, float, float]:
    if ce_val is None:
        return -1.0, -1.0, -1.0
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        vals: list[float] = []
        for x in ce_val:
            if x is None:
                continue
            try:
                v = abs(float(x))
            except Exception:
                continue
            if np.isfinite(v) and 0.0 <= v <= 300.0:
                vals.append(v)
        if not vals:
            return -1.0, -1.0, -1.0
        return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))
    try:
        v = abs(float(ce_val))
        if np.isfinite(v) and 0.0 <= v <= 300.0:
            return v, v, v
    except Exception:
        pass
    return -1.0, -1.0, -1.0


def _clean_peaks_top128(mz_arr: np.ndarray, it_arr: np.ndarray, max_peaks: int = 128, rel_floor: float = 0.001):
    if len(mz_arr) == 0 or len(mz_arr) != len(it_arr):
        return np.empty(0, np.float32), np.empty(0, np.float32)
    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (it_arr > 0.0) & (mz_arr > 0.0)
    if not np.any(valid):
        return np.empty(0, np.float32), np.empty(0, np.float32)
    m = mz_arr[valid]
    w = it_arr[valid]
    wmax = float(np.max(w))
    if wmax <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keep = w >= (rel_floor * wmax)
    m = m[keep]
    w = w[keep] / wmax
    if len(m) > max_peaks:
        idx = np.argpartition(-w, max_peaks)[:max_peaks]
        m = m[idx]
        w = w[idx]
    order = np.argsort(m)
    return m[order].astype(np.float32), w[order].astype(np.float32)


def _fp_worker_chunk(args: tuple[list[str], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    smiles_list, sel_idx = args
    n = len(smiles_list)
    packed_sel_bytes = (len(sel_idx) + 7) // 8
    out_sel = np.zeros((n, packed_sel_bytes), dtype=np.uint8)
    out_m4096 = np.zeros((n, 512), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        pk = raw_10407_packed(smi)
        if pk is not None:
            out_m4096[i] = pk[:512]
            bits = np.unpackbits(pk)[:TOTAL_RAW_BITS]
            out_sel[i] = np.packbits(bits[sel_idx])
    return out_sel, out_m4096


def assign_global_leak_free_folds(struct_df: pd.DataFrame, n_folds: int = 5) -> pd.DataFrame:
    """Assign `train_fold` in `0..4` to all 274,195 structures with zero `v13_key` or `murcko_scaffold` leak into CV."""
    df = struct_df.copy().sort_values("v13_key").reset_index(drop=True)
    df["struct_idx"] = np.arange(len(df), dtype=np.int32)

    cv_sub = df.loc[df["in_cv_eval"]]
    # Lock every Murcko scaffold present in CV to its exact CV fold
    scaf_to_cv_fold: dict[str, int] = {}
    for scaf, fld in zip(cv_sub["murcko_scaffold"], cv_sub["cv_fold"]):
        if isinstance(scaf, str) and scaf:
            scaf_to_cv_fold[scaf] = int(fld)

    locked_fold = np.full(len(df), -1, dtype=np.int8)
    for i, (in_cv, cvf, scaf) in enumerate(zip(df["in_cv_eval"], df["cv_fold"], df["murcko_scaffold"])):
        if in_cv and cvf >= 0:
            locked_fold[i] = int(cvf)
        elif isinstance(scaf, str) and scaf in scaf_to_cv_fold:
            locked_fold[i] = scaf_to_cv_fold[scaf]

    rem_mask = locked_fold < 0
    if np.any(rem_mask):
        rem_df = df.loc[rem_mask, ["v13_key", "murcko_scaffold"]].copy()
        rem_folds = assign_scaffold_folds(rem_df, n_folds=n_folds)
        locked_fold[rem_mask] = rem_folds.to_numpy(dtype=np.int8)

    df["train_fold"] = locked_fold

    # Hard zero-leakage assertions
    assert (df.loc[df["in_cv_eval"], "train_fold"] == df.loc[df["in_cv_eval"], "cv_fold"]).all()
    non_empty = df.loc[df["murcko_scaffold"].astype(str).str.len() > 0]
    assert non_empty.groupby("murcko_scaffold")["train_fold"].nunique().max() == 1, "Scaffold leak across train_fold!"
    return df


def build_training_pack(cv_dir: Path, fp_dir: Path, out_dir: Path, workers: int = 20) -> dict[str, object]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Assigning leak-free 5-fold Murcko splits across all 274,195 v13 structures...", flush=True)
    structs_path = out_dir / "structures_5fold.parquet"
    fp_pack_path = out_dir / "struct_fp10119_packed.npz"
    sel_bits = np.load(fp_dir / "selected_fp_bits.npy")
    if structs_path.is_file() and fp_pack_path.is_file():
        structs = pd.read_parquet(structs_path)
        tfolds = structs["train_fold"].to_numpy(dtype=np.int8)
        print(f"      Reusing cached {structs_path.name} and {fp_pack_path.name}", flush=True)
    else:
        raw_structs = pd.read_parquet(cv_dir / "train_structures_v13.parquet")
        structs = assign_global_leak_free_folds(raw_structs, n_folds=5)
        structs.to_parquet(structs_path, index=False)

        print(f"[2/4] Computing packed 10,119-bit + Morgan-4096 fingerprints ({workers} workers)...", flush=True)
        smiles_list = structs["flat_smiles"].tolist()
        chunk_sz = 4000
        tasks = [(smiles_list[i : i + chunk_sz], sel_bits) for i in range(0, len(smiles_list), chunk_sz)]
        with Pool(processes=workers, initializer=_init_worker) as pool:
            res = pool.map(_fp_worker_chunk, tasks)

        fp_sel_packed = np.vstack([r[0] for r in res])
        fp_m4096_packed = np.vstack([r[1] for r in res])

        # Compute leak-free out-of-fold bit priors `(5, 10119)` strictly on `train_fold != k`
        n_bits = len(sel_bits)
        fold_priors = np.zeros((5, n_bits), dtype=np.float32)
        tfolds = structs["train_fold"].to_numpy(dtype=np.int8)
        fold_counts = np.zeros(5, dtype=np.int64)
        fold_bit_sums = np.zeros((5, n_bits), dtype=np.int64)
        for s in range(0, len(structs), 16384):
            e = min(len(structs), s + 16384)
            unpacked = np.unpackbits(fp_sel_packed[s:e], axis=1)[:, :n_bits]
            tf_slice = tfolds[s:e]
            for f in range(5):
                m = tf_slice == f
                if np.any(m):
                    fold_counts[f] += int(np.sum(m))
                    fold_bit_sums[f] += unpacked[m].sum(axis=0, dtype=np.int64)
        tot_count = int(fold_counts.sum())
        tot_sums = fold_bit_sums.sum(axis=0)
        for f in range(5):
            tr_cnt = max(1, tot_count - int(fold_counts[f]))
            tr_sum = tot_sums - fold_bit_sums[f]
            fold_priors[f] = np.clip((tr_sum + 1.0) / (tr_cnt + 2.0), 1e-5, 1.0 - 1e-5).astype(np.float32)

        np.savez_compressed(
            fp_pack_path,
            fp_sel_packed=fp_sel_packed,
            fp_m4096_packed=fp_m4096_packed,
            selected_fp_bits=sel_bits,
            fold_bit_priors=fold_priors,
            exact_mass=structs["exact_mass"].to_numpy(dtype=np.float64),
            np_likeness=structs["np_likeness"].to_numpy(dtype=np.float32),
            train_fold=tfolds,
            in_cv_eval=structs["in_cv_eval"].to_numpy(dtype=bool),
        )
        print(f"      Saved {fp_pack_path.name} ({fp_pack_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    print("[3/4] Packing & aligning all train.parquet MS/MS spectra into CSR float32 tensors...", flush=True)
    smi_cache = pd.read_parquet(cv_dir / "_smi_canon_cache.parquet", columns=["normalized_smiles", "v13_key"])
    v13_to_idx = dict(zip(structs["v13_key"], structs["struct_idx"]))
    smi_to_idx = {
        smi: v13_to_idx[k]
        for smi, k in zip(smi_cache["normalized_smiles"], smi_cache["v13_key"])
        if k in v13_to_idx
    }
    struct_exact_mass = structs["exact_mass"].to_numpy(dtype=np.float64)
    struct_np_like = structs["np_likeness"].to_numpy(dtype=np.float32)

    train_path = resolve_raw_path("competition_train")
    # Pre-scan metadata to detect chimeric duplicate `(ingest_lib, ionization_mode, round(precursor_mz, 2))` clusters across distinct structures
    meta_df = pq.read_table(
        train_path,
        columns=["ingest_lib", "normalized_smiles", "ionization_mode", "precursor_mz", "precursor_error_ppm"],
    ).to_pandas()
    meta_df["sidx"] = meta_df["normalized_smiles"].map(smi_to_idx).fillna(-1).astype(np.int32)
    meta_df["mz_bin"] = np.round(meta_df["precursor_mz"].to_numpy(dtype=np.float64), 2)
    dup_struct_cnt = meta_df.groupby(["ingest_lib", "ionization_mode", "mz_bin"])["sidx"].transform("nunique")
    is_chimeric_cluster = (dup_struct_cnt >= 4) & (
        meta_df["ingest_lib"].str.contains("riken|gems", case=False, na=False)
    )
    chimeric_flags = is_chimeric_cluster.to_numpy(dtype=bool)
    del meta_df

    pf = pq.ParquetFile(train_path)
    cols = [
        "ingest_lib",
        "normalized_smiles",
        "ionization_mode",
        "instrument_type",
        "adduct",
        "precursor_mz",
        "precursor_error_ppm",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    libs_seen: dict[str, int] = {}

    indptr = [0]
    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []
    rec_sidx: list[int] = []
    rec_fold: list[int] = []
    rec_prec: list[float] = []
    rec_nmass: list[float] = []
    rec_adduct: list[int] = []
    rec_mode: list[int] = []
    rec_inst: list[int] = []
    rec_lib: list[int] = []
    rec_mono: list[bool] = []
    rec_ce_mean: list[float] = []
    rec_ce_min: list[float] = []
    rec_ce_max: list[float] = []
    rec_weight: list[float] = []

    row_cursor = 0
    for batch in pf.iter_batches(batch_size=150_000, columns=cols):
        bdf = batch.to_pandas()
        for row in bdf.itertuples(index=False):
            r_idx = row_cursor
            row_cursor += 1
            sidx = smi_to_idx.get(row.normalized_smiles, -1)
            if sidx < 0:
                continue
            p_mz, m_arr = align_enveda_positive_mz(
                float(row.precursor_mz), row.ms2_mzs, row.ingest_lib, row.ionization_mode
            )
            if not np.isfinite(p_mz) or p_mz <= 0.0:
                continue
            cmz, cit = _clean_peaks_top128(m_arr, np.asarray(row.ms2_normalized_intensities, dtype=np.float64))
            if len(cmz) == 0:
                continue

            mode_pos = str(row.ionization_mode).strip().lower().startswith("pos")
            mono_ok = bool(is_monomeric_adduct(row.adduct) and is_polarity_consistent(row.adduct, row.ionization_mode))
            nm = neutral_mass_from_precursor(p_mz, row.adduct)
            if not np.isfinite(nm) or nm <= 0.0:
                nm = float(struct_exact_mass[sidx])

            lib_str = row.ingest_lib if isinstance(row.ingest_lib, str) and row.ingest_lib else "unknown"
            if lib_str not in libs_seen:
                libs_seen[lib_str] = len(libs_seen)
            lib_id = libs_seen[lib_str]
            inst_id = encode_instrument_id(row.instrument_type, lib_str)
            add_id = encode_adduct_id(row.adduct, mode_pos)
            ce_mean, ce_min, ce_max = parse_ce_stats(row.collision_energy_ev)

            # Domain & data-hygiene sample weight
            w = 1.0
            if lib_str in ENVEDA_LIBS:
                w *= 2.0  # Upweight Bruker timsTOF domain
            if struct_np_like[sidx] > 0.0:
                w *= 1.35  # Upweight natural-product chemical space
            if not mono_ok:
                w *= 0.40  # Downweight dimers / inconsistent adducts
            ppm_err = float(row.precursor_error_ppm) if row.precursor_error_ppm is not None else 0.0
            if np.isfinite(ppm_err) and abs(ppm_err) > 10.0:
                w *= 0.35  # Downweight miscalibrated precursor rows
            if chimeric_flags[r_idx]:
                w *= 0.30  # Downweight chimeric RIKEN/GeMS precursor clusters

            mz_chunks.append(cmz)
            it_chunks.append(cit)
            indptr.append(indptr[-1] + len(cmz))
            rec_sidx.append(sidx)
            rec_fold.append(int(tfolds[sidx]))
            rec_prec.append(p_mz)
            rec_nmass.append(nm)
            rec_adduct.append(add_id)
            rec_mode.append(1 if mode_pos else 0)
            rec_inst.append(inst_id)
            rec_lib.append(lib_id)
            rec_mono.append(mono_ok)
            rec_ce_mean.append(ce_mean)
            rec_ce_min.append(ce_min)
            rec_ce_max.append(ce_max)
            rec_weight.append(w)

    spec_pack_path = out_dir / "train_spectra_csr.npz"
    lib_vocab = [k for k, _ in sorted(libs_seen.items(), key=lambda kv: kv[1])]
    np.savez_compressed(
        spec_pack_path,
        indptr=np.asarray(indptr, dtype=np.int64),
        mz=np.concatenate(mz_chunks),
        inten=np.concatenate(it_chunks),
        struct_idx=np.asarray(rec_sidx, dtype=np.int32),
        train_fold=np.asarray(rec_fold, dtype=np.int8),
        precursor_mz=np.asarray(rec_prec, dtype=np.float32),
        neutral_mass=np.asarray(rec_nmass, dtype=np.float32),
        adduct_id=np.asarray(rec_adduct, dtype=np.int16),
        mode_id=np.asarray(rec_mode, dtype=np.int8),
        inst_id=np.asarray(rec_inst, dtype=np.int8),
        lib_id=np.asarray(rec_lib, dtype=np.int8),
        monomer_ok=np.asarray(rec_mono, dtype=bool),
        ce_mean=np.asarray(rec_ce_mean, dtype=np.float32),
        ce_min=np.asarray(rec_ce_min, dtype=np.float32),
        ce_max=np.asarray(rec_ce_max, dtype=np.float32),
        sample_weight=np.asarray(rec_weight, dtype=np.float32),
        adduct_vocab=np.asarray(ADDUCT_VOCAB),
        lib_vocab=np.asarray(lib_vocab),
    )
    print(f"      Saved {spec_pack_path.name}: {len(rec_sidx):,} spectra ({spec_pack_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    print("[4/4] Packing all 4 CASMI-Unified-CV query panels into `cv_queries_csr.npz`...", flush=True)
    q_indptr = [0]
    q_mz: list[np.ndarray] = []
    q_it: list[np.ndarray] = []
    q_panel: list[str] = []
    q_mid: list[str] = []
    q_sid: list[str] = []
    q_fold: list[int] = []
    q_prec: list[float] = []
    q_nmass: list[float] = []
    q_adduct: list[int] = []
    q_adduct_str: list[str] = []
    q_mode: list[int] = []
    q_inst: list[int] = []
    q_ce_mean: list[float] = []
    q_ce_min: list[float] = []
    q_ce_max: list[float] = []

    for pname in ("tims_np_c1", "tims_np_c2_dark", "clean_np_c2_s2", "tims_c3_strat"):
        r_df = pd.read_parquet(cv_dir / pname / "truth_roster.parquet")
        q_df = pd.read_parquet(cv_dir / pname / "queries.parquet")
        mid_to_fold = dict(zip(r_df["molecule_id"], r_df["fold"]))
        for row in q_df.itertuples(index=False):
            # Queries in `queries.parquet` are ALREADY electron-aligned in `cv_build.py`!
            p_mz = float(row.precursor_mz)
            cmz, cit = _clean_peaks_top128(
                np.asarray(row.ms2_mzs, dtype=np.float64),
                np.asarray(row.ms2_normalized_intensities, dtype=np.float64),
            )
            if len(cmz) == 0:
                cmz = np.asarray([p_mz], dtype=np.float32)
                cit = np.asarray([1.0], dtype=np.float32)
            mode_pos = str(row.ionization_mode).strip().lower().startswith("pos")
            nm = neutral_mass_from_precursor(p_mz, row.adduct)
            inst_id = 0 if pname.startswith("tims_") else encode_instrument_id(row.instrument_type, None)
            add_id = encode_adduct_id(row.adduct, mode_pos)
            ce_mean, ce_min, ce_max = parse_ce_stats(row.collision_energy_ev)

            q_mz.append(cmz)
            q_it.append(cit)
            q_indptr.append(q_indptr[-1] + len(cmz))
            q_panel.append(pname)
            q_mid.append(str(row.molecule_id))
            q_sid.append(str(row.spectrum_id))
            q_fold.append(int(mid_to_fold[row.molecule_id]))
            q_prec.append(p_mz)
            q_nmass.append(float(nm) if np.isfinite(nm) else -1.0)
            q_adduct.append(add_id)
            q_adduct_str.append(row.adduct if isinstance(row.adduct, str) else "")
            q_mode.append(1 if mode_pos else 0)
            q_inst.append(inst_id)
            q_ce_mean.append(ce_mean)
            q_ce_min.append(ce_min)
            q_ce_max.append(ce_max)

    cv_q_path = out_dir / "cv_queries_csr.npz"
    np.savez_compressed(
        cv_q_path,
        indptr=np.asarray(q_indptr, dtype=np.int64),
        mz=np.concatenate(q_mz),
        inten=np.concatenate(q_it),
        panel=np.asarray(q_panel),
        molecule_id=np.asarray(q_mid),
        spectrum_id=np.asarray(q_sid),
        fold=np.asarray(q_fold, dtype=np.int8),
        precursor_mz=np.asarray(q_prec, dtype=np.float32),
        neutral_mass=np.asarray(q_nmass, dtype=np.float32),
        adduct_id=np.asarray(q_adduct, dtype=np.int16),
        adduct_str=np.asarray(q_adduct_str),
        mode_id=np.asarray(q_mode, dtype=np.int8),
        inst_id=np.asarray(q_inst, dtype=np.int8),
        ce_mean=np.asarray(q_ce_mean, dtype=np.float32),
        ce_min=np.asarray(q_ce_min, dtype=np.float32),
        ce_max=np.asarray(q_ce_max, dtype=np.float32),
    )

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_structures": int(len(structs)),
        "n_selected_bits": int(len(sel_bits)),
        "n_train_spectra": int(len(rec_sidx)),
        "n_cv_query_spectra": int(len(q_mid)),
        "n_chimeric_downweighted_rows": int(np.sum(chimeric_flags)),
        "structures_by_fold": structs["train_fold"].value_counts().sort_index().to_dict(),
        "spectra_by_fold": pd.Series(rec_fold).value_counts().sort_index().to_dict(),
        "pack_sizes_mb": {
            "structures_5fold.parquet": round(structs_path.stat().st_size / 1e6, 2),
            "struct_fp10119_packed.npz": round(fp_pack_path.stat().st_size / 1e6, 2),
            "train_spectra_csr.npz": round(spec_pack_path.stat().st_size / 1e6, 2),
            "cv_queries_csr.npz": round(cv_q_path.stat().st_size / 1e6, 2),
        },
    }
    sum_path = out_dir / "training_pack_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for p, note in [
        (structs_path, "274,195 v13 structures with Murcko-grouped leak-free 5-fold train_fold"),
        (fp_pack_path, "Packed 10,119-bit + Morgan-4096 RDKit 2026.03.3 fingerprints & OOF fold priors"),
        (spec_pack_path, "CSR float32 aligned MS/MS spectra + chimeric downweighting for 5-fold training"),
        (cv_q_path, "CSR float32 aligned query spectra across all 4 CASMI-Unified-CV panels"),
        (sum_path, "Training pack build summary"),
    ]:
        record_artifact(
            p,
            builder_module="casmi_v2.training_pack",
            command_args={"workers": workers},
            input_sources=[
                "competition_train",
                "artifacts/cv/train_structures_v13.parquet",
                "artifacts/fingerprints/selected_fp_bits.npy",
            ],
            holdout_verified=True,
            notes=note,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "cv")
    ap.add_argument("--fp-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "fingerprints")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "training_pack")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    summary = build_training_pack(args.cv_dir, args.fp_dir, args.out_dir, args.workers)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
