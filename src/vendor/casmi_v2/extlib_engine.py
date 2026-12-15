"""Clean-room NIST-Purged Multi-Library External MS/MS Matcher powered by Rust (`match_extlib_bipartite_rs`).

Loads and consolidates clean open/CC0 external MS/MS libraries directly from Kaggle or local `artifacts/external_permitted/`:
  1. `taeyangg4/casmi26-extlib-gnps-full` (GNPS2 CC0, explicitly filtering out any NIST-tagged rows!)
  2. `samartalwar/casmi-2026-spectral-library-massbankharmonized` (Harmonized MassBank, NIST-filtered + `is_casmi_subset`-purged!)
  3. `takumuhata/casmi26-extlib` (optional fallback ONLY if `gnps_full` is absent, NIST-filtered!)

NOTE (Smoking Gun #3 Fix):
  - Noisy `nakhun/casmi26-extlib2` is explicitly DROPPED (cost `-0.014` LB in public ablations!).
  - Valid `train.parquet` keys are NOT purged by default (`exclude_v13_keys=None`), restoring clean cross-adduct /
    new-CE experimental reference hits (`taeyangg4` `+0.006` LB clean `TAU=0.80, k>=4` rule) while STILL strictly
    purging all NIST-tagged spectra and `is_casmi_subset` rows!

Runs exact `±10 ppm` precursor binary search + greedy bipartite sqrt-cosine (`0.01 Da / 20 ppm`) with a heavy-fragment
guard (`n_frag >= 4` and `n_heavy >= 2`) via `casmi_rust_core.match_extlib_bipartite_rs` in `< 0.5 seconds`.
"""

from __future__ import annotations

import time
from pathlib import Path

import casmi_rust_core as rc
import numpy as np
import pandas as pd

from .chem import canonicalize_smiles_to_ik14, has_synthetic_isotope_label

_EXTLIB_E_MASS = 0.000548579909065
_EXTLIB_PROTON = 1.007276466621
_EXTLIB_ADDUCT_OFFSET: dict[str, float] = {
    "[M+H]+": _EXTLIB_PROTON,
    "[M-H]-": -_EXTLIB_PROTON,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": _EXTLIB_PROTON - 18.010565,
    "[M+H-H2O]+": _EXTLIB_PROTON - 18.010565,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M-H2O-H]-": -_EXTLIB_PROTON - 18.010565,
    "[M-H-H2O]-": -_EXTLIB_PROTON - 18.010565,
    "[M+Hac-H]-": 59.013851,
    "[M]+": -_EXTLIB_E_MASS,
    "[M]-": _EXTLIB_E_MASS,
}


def _is_nist_str(val: object) -> bool:
    if not isinstance(val, str):
        return False
    return "nist" in val.lower()


def _mode_to_i8(val: object, adduct: object = "") -> int:
    s = str(val).lower().strip()
    if s in ("positive", "pos", "1", "+1", "+"):
        return 1
    if s in ("negative", "neg", "-1", "-"):
        return -1
    ad = str(adduct).strip()
    if ad.endswith("+"):
        return 1
    if ad.endswith("-"):
        return -1
    return 0


class CleanExternalLibraryIndex:
    """In-memory mass-sorted CSR index of NIST-purged external MS/MS reference spectra."""

    def __init__(
        self,
        prec_f64: np.ndarray,
        mode_i8: np.ndarray,
        indptr_i64: np.ndarray,
        mz_f32: np.ndarray,
        it_f32: np.ndarray,
        struct_id_i32: np.ndarray,
        struct_v13: list[str],
        struct_smiles: list[str],
        source_counts: dict[str, int],
    ):
        self.prec_f64 = np.ascontiguousarray(prec_f64, dtype=np.float64)
        self.mode_i8 = np.ascontiguousarray(mode_i8, dtype=np.int8)
        self.indptr_i64 = np.ascontiguousarray(indptr_i64, dtype=np.int64)
        self.mz_f32 = np.ascontiguousarray(mz_f32, dtype=np.float32)
        self.it_f32 = np.ascontiguousarray(it_f32, dtype=np.float32)
        self.struct_id_i32 = np.ascontiguousarray(struct_id_i32, dtype=np.int32)
        self.struct_v13 = struct_v13
        self.struct_smiles = struct_smiles
        self.source_counts = source_counts

    @classmethod
    def load_from_roots(
        cls,
        gnps_full_dir: Path | None = None,
        massbank_dir: Path | None = None,
        extlib2_dir: Path | None = None,
        takumuhata_dir: Path | None = None,
        exclude_v13_keys: set[str] | None = None,
    ) -> CleanExternalLibraryIndex:
        t0 = time.time()
        key_to_sid: dict[str, int] = {}
        struct_v13: list[str] = []
        struct_smiles: list[str] = []

        def get_sid(ik14: str, smi: str) -> int:
            if not ik14 or len(ik14) < 14 or not smi or has_synthetic_isotope_label(smi):
                return -1
            k = ik14[:14]
            if exclude_v13_keys and k in exclude_v13_keys:
                return -1
            sid = key_to_sid.get(k)
            if sid is None:
                sid = len(struct_v13)
                key_to_sid[k] = sid
                struct_v13.append(k)
                struct_smiles.append(smi)
            return sid

        all_prec: list[np.ndarray] = []
        all_mode: list[np.ndarray] = []
        all_sid: list[np.ndarray] = []
        all_mz_chunks: list[np.ndarray] = []
        all_it_chunks: list[np.ndarray] = []
        all_lens: list[np.ndarray] = []
        src_counts: dict[str, int] = {}

        def _append_fixed_2d(name: str, meta: pd.DataFrame, mz2d: np.ndarray, it2d: np.ndarray, ik_col: str, smi_col: str, mode_col: str, nist_cols: list[str]) -> None:
            keep_mask = np.ones(len(meta), dtype=bool)
            for nc in nist_cols:
                if nc in meta.columns:
                    keep_mask &= ~meta[nc].astype(str).str.contains("nist", case=False, na=False).to_numpy()
            pmz_arr = meta["precursor_mz"].to_numpy(dtype=np.float64)
            keep_mask &= np.isfinite(pmz_arr) & (pmz_arr > 30.0)
            idxs = np.flatnonzero(keep_mask)
            if len(idxs) == 0:
                return
            p_list, m_list, s_list, len_list = [], [], [], []
            mz_flat, it_flat = [], []
            iks = meta[ik_col].astype(str).to_numpy()
            smis = meta[smi_col].astype(str).to_numpy()
            precs = meta["precursor_mz"].to_numpy(dtype=np.float64)
            modes = meta[mode_col].to_numpy()
            adducts = meta["adduct"].to_numpy() if "adduct" in meta.columns else np.full(len(meta), "", dtype=object)

            for i in idxs:
                sid = get_sid(iks[i], smis[i])
                if sid < 0:
                    continue
                md = _mode_to_i8(modes[i], adducts[i])
                if md == 0:
                    continue
                row_m = mz2d[i]
                row_w = it2d[i]
                v = (row_m > 0.0) & (row_w > 0.0) & np.isfinite(row_m) & np.isfinite(row_w)
                cnt = int(v.sum())
                if cnt < 3:
                    continue
                p_list.append(precs[i])
                m_list.append(md)
                s_list.append(sid)
                len_list.append(cnt)
                mz_flat.append(row_m[v].astype(np.float32, copy=False))
                it_flat.append(row_w[v].astype(np.float32, copy=False))
            if p_list:
                all_prec.append(np.asarray(p_list, dtype=np.float64))
                all_mode.append(np.asarray(m_list, dtype=np.int8))
                all_sid.append(np.asarray(s_list, dtype=np.int32))
                all_lens.append(np.asarray(len_list, dtype=np.int64))
                all_mz_chunks.append(np.concatenate(mz_flat))
                all_it_chunks.append(np.concatenate(it_flat))
                src_counts[name] = len(p_list)

        # 1. taeyangg4/casmi26-extlib-gnps-full (NIST-purged! Retains valid train cross-adduct / new-CE hits unless exclude_v13_keys passed)
        if gnps_full_dir and (gnps_full_dir / "ext_meta.parquet").is_file():
            meta = pd.read_parquet(gnps_full_dir / "ext_meta.parquet")
            mz2d = np.load(gnps_full_dir / "ext_mz.npy", mmap_mode="r")
            it2d = np.load(gnps_full_dir / "ext_in.npy", mmap_mode="r")
            _append_fixed_2d(
                "gnps_full", meta, mz2d, it2d,
                "inchikey14", "normalized_smiles", "ionization_mode",
                ["source_library", "source_id", "licence", "license", "spectrum_id", "name"],
            )

        # 2. samartalwar/massbankharmonized (NIST-purged + drop is_casmi_subset + rescue NaN precursor_mz via exact_mass+adduct!)
        if massbank_dir and (massbank_dir / "spectra.parquet").is_file():
            import pyarrow.parquet as _pq
            mb_pq = massbank_dir / "spectra.parquet"
            mb_avail = set(_pq.read_schema(mb_pq).names)
            mb_cols = [
                c for c in (
                    "inchikey", "smiles", "precursor_mz", "exact_mass", "adduct",
                    "ion_mode", "mzs", "intensities", "source", "source_institution",
                    "license", "is_casmi_subset",
                )
                if c in mb_avail
            ]
            meta = pd.read_parquet(mb_pq, columns=mb_cols)
            keep_mask = ~meta["is_casmi_subset"].fillna(False).astype(bool).to_numpy()
            for nc in ["source", "source_institution", "license"]:
                if nc in meta.columns:
                    keep_mask &= ~meta[nc].astype(str).str.contains("nist", case=False, na=False).to_numpy()
            has_em_col = "exact_mass" in meta.columns
            p_list, m_list, s_list, len_list, mz_flat, it_flat = [], [], [], [], [], []
            n_mb_rescued = 0
            for row in meta.loc[keep_mask].itertuples(index=False):
                md = _mode_to_i8(row.ion_mode, row.adduct)
                if md == 0:
                    continue
                pmz = float(row.precursor_mz) if row.precursor_mz is not None else np.nan
                was_rescued = False
                if (not np.isfinite(pmz) or pmz <= 30.0) and has_em_col:
                    em_v = float(row.exact_mass) if row.exact_mass is not None else np.nan
                    if np.isfinite(em_v) and em_v > 30.0:
                        ad_s = str(row.adduct or "").strip()
                        off_v = _EXTLIB_ADDUCT_OFFSET.get(ad_s, _EXTLIB_PROTON * md)
                        pmz = em_v + off_v
                        was_rescued = True
                if not np.isfinite(pmz) or pmz <= 30.0:
                    continue
                sid = get_sid(str(row.inchikey or ""), str(row.smiles or ""))
                if sid < 0:
                    continue
                rm = np.asarray(row.mzs, dtype=np.float32)
                rw = np.asarray(row.intensities, dtype=np.float32)
                if len(rm) != len(rw) or len(rm) < 3:
                    continue
                v = (rm > 0.0) & (rw > 0.0) & np.isfinite(rm) & np.isfinite(rw)
                cnt = int(v.sum())
                if cnt < 3:
                    continue
                if was_rescued:
                    n_mb_rescued += 1
                p_list.append(pmz)
                m_list.append(md)
                s_list.append(sid)
                len_list.append(cnt)
                mz_flat.append(rm[v])
                it_flat.append(rw[v])
            if p_list:
                all_prec.append(np.asarray(p_list, dtype=np.float64))
                all_mode.append(np.asarray(m_list, dtype=np.int8))
                all_sid.append(np.asarray(s_list, dtype=np.int32))
                all_lens.append(np.asarray(len_list, dtype=np.int64))
                all_mz_chunks.append(np.concatenate(mz_flat))
                all_it_chunks.append(np.concatenate(it_flat))
                src_counts["massbank_harmonized"] = len(p_list)
                if n_mb_rescued > 0:
                    src_counts["massbank_rescued_nan_pmz"] = n_mb_rescued

        # 3. Smoking Gun #3 Fix: DROP noisy `nakhun/casmi26-extlib2` (cost -0.014 LB in public ablations!).
        # Clean `gnps_full + massbank_harmonized` ONLY.
        if extlib2_dir is not None:
            print("[ExtLib] Ignoring extlib2_dir (dropped: noisy extlib2 cost -0.014 LB; using clean gnps_full + massbank_harmonized ONLY)", flush=True)

        # 4. takumuhata/casmi26-extlib (optional fallback if gnps_full not attached; NIST-filtered)
        if takumuhata_dir and not gnps_full_dir and (takumuhata_dir / "ext_meta.parquet").is_file():
            meta = pd.read_parquet(takumuhata_dir / "ext_meta.parquet")
            mz2d = np.load(takumuhata_dir / "ext_mz.npy", mmap_mode="r")
            it2d = np.load(takumuhata_dir / "ext_in.npy", mmap_mode="r")
            _append_fixed_2d(
                "takumuhata_extlib", meta, mz2d, it2d,
                "inchikey14", "normalized_smiles", "ionization_mode",
                ["source_library", "source_id", "source", "licence", "license"],
            )

        if not all_prec:
            return cls(
                np.zeros(0, np.float64), np.zeros(0, np.int8), np.zeros(1, np.int64),
                np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32),
                [], [], {},
            )

        prec_cat = np.concatenate(all_prec)
        mode_cat = np.concatenate(all_mode)
        sid_cat = np.concatenate(all_sid)
        lens_cat = np.concatenate(all_lens)
        mz_cat = np.concatenate(all_mz_chunks)
        it_cat = np.concatenate(all_it_chunks)

        # Reorder spectra by precursor_mz ascending for O(log N) Rust binary search
        n_spec = len(prec_cat)
        raw_ptr = np.zeros(n_spec + 1, dtype=np.int64)
        np.cumsum(lens_cat, out=raw_ptr[1:])
        order = np.argsort(prec_cat, kind="mergesort")

        sorted_prec = prec_cat[order]
        sorted_mode = mode_cat[order]
        sorted_sid = sid_cat[order]
        sorted_lens = lens_cat[order]
        sorted_ptr = np.zeros(n_spec + 1, dtype=np.int64)
        np.cumsum(sorted_lens, out=sorted_ptr[1:])

        sorted_mz = np.empty_like(mz_cat)
        sorted_it = np.empty_like(it_cat)
        for new_i, old_i in enumerate(order):
            os_, oe_ = int(raw_ptr[old_i]), int(raw_ptr[old_i + 1])
            ns_, ne_ = int(sorted_ptr[new_i]), int(sorted_ptr[new_i + 1])
            sorted_mz[ns_:ne_] = mz_cat[os_:oe_]
            sorted_it[ns_:ne_] = it_cat[os_:oe_]

        print(
            f"[ExtLib] Loaded {n_spec:,} NIST-purged spectra across {len(struct_v13):,} structures "
            f"({src_counts}) in {time.time()-t0:.1f}s",
            flush=True,
        )
        return cls(
            sorted_prec, sorted_mode, sorted_ptr, sorted_mz, sorted_it, sorted_sid,
            struct_v13, struct_smiles, src_counts,
        )

    def query_spectra(
        self,
        q_prec: np.ndarray,
        q_mode: np.ndarray,
        q_indptr: np.ndarray,
        q_mz: np.ndarray,
        q_it: np.ndarray,
        ppm_tol: float = 10.0,
        min_da: float = 0.01,
        peak_tol_da: float = 0.01,
        peak_ppm: float = 20.0,
        min_matched: int = 4,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Query all spectra in parallel via Rust `match_extlib_bipartite_rs`."""
        n_q = len(q_prec)
        if n_q == 0 or len(self.prec_f64) == 0:
            return (
                np.full((n_q, top_k), -1, np.int32),
                np.zeros((n_q, top_k), np.float32),
                np.zeros((n_q, top_k), np.int32),
                np.zeros((n_q, top_k), np.int32),
            )
        sid_b, cos_b, nm_b, nh_b = rc.match_extlib_bipartite_rs(
            np.ascontiguousarray(q_prec, np.float64).tobytes(),
            np.ascontiguousarray(q_mode, np.int8).tobytes(),
            np.ascontiguousarray(q_indptr, np.int64).tobytes(),
            np.ascontiguousarray(q_mz, np.float32).tobytes(),
            np.ascontiguousarray(q_it, np.float32).tobytes(),
            self.prec_f64.tobytes(),
            self.mode_i8.tobytes(),
            self.indptr_i64.tobytes(),
            self.mz_f32.tobytes(),
            self.it_f32.tobytes(),
            self.struct_id_i32.tobytes(),
            float(ppm_tol),
            float(min_da),
            float(peak_tol_da),
            float(peak_ppm),
            int(min_matched),
            int(top_k),
        )
        return (
            np.frombuffer(sid_b, np.int32).reshape(n_q, top_k).copy(),
            np.frombuffer(cos_b, np.float32).reshape(n_q, top_k).copy(),
            np.frombuffer(nm_b, np.int32).reshape(n_q, top_k).copy(),
            np.frombuffer(nh_b, np.int32).reshape(n_q, top_k).copy(),
        )

    def resolve_v13_and_smiles(self, sid: int) -> tuple[str, str] | None:
        if sid < 0 or sid >= len(self.struct_smiles):
            return None
        smi = self.struct_smiles[sid]
        v13 = canonicalize_smiles_to_ik14(smi)
        return (v13, smi) if v13 else (self.struct_v13[sid], smi)
