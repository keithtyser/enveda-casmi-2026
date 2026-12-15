"""Clean-room Open Spectral Reference Library (`C1`) + Inverted Shifted-Entropy Analog Engine (`C2` & `C3`).

Builds a 100% reproducible spectral + analog index strictly from `manifests/raw_sources.json`:
  - `competition_train` (`train.parquet`, with `-0.00054858 Da` Enveda positive-mode alignment & `v13` tautomer keys)
  - Raw upstream open MS/MS libraries (`MassBank_NISTformat.msp`, `ALL_GNPS_NO_PROPOGATED.mgf`,
    `msnlib_ms2.parquet`, `MoNA-export-All_Spectra-msp.zip`), skipping any in-silico/predicted records and
    canonicalizing every SMILES with official `v13` (`RemoveStereochemistry` BEFORE `TautomerEnumerator`).

Provides:
  1. Exact leak-free `C1` direct spectral library matching (`spectral_entropy_sim` at `10 mDa` and `5 mDa` +
     sqrt-cosine + multi-spectrum corroboration), supporting `exclude_enveda_refs=True` for `tims_np_c1` and
     `purge_v13_keys` for `C2` / `C3` CV folds.
  2. Sub-millisecond Inverted Peak + Neutral-Loss (`0.02 Da` bins) Shifted-Entropy (`ModCos`) Analog Search,
     returning top-32 spectral neighbor structures for both `C2` Tanimoto propagation and `C3` 2-piece recombination.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from .baselines import _clean_and_entropy_weight, spectral_entropy_sim
from .chem import (
    ENVEDA_LIBS,
    align_enveda_positive_mz,
    is_monomeric_adduct,
    is_polarity_consistent,
    neutral_mass_from_precursor,
)
from .repro import PROJECT_ROOT, record_artifact, resolve_raw_path

RDLogger.DisableLog("rdApp.*")

POS_ADDUCT_DELTAS = {
    "[M+H]+": 1.00727647,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+H-H2O]+": -17.003289,
    "[M]+": -0.00054858,
    "[M+H-2H2O]+": -35.013853,
}
NEG_ADDUCT_DELTAS = {
    "[M-H]-": -1.00727647,
    "[M+FA-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M+Hac-H]-": 59.013851,
    "[M-H-H2O]-": -19.01839,
}

BIOTRANSFORM_DELTAS = np.array(
    [
        2.015650,    # H2 (reduction/oxidation)
        14.015650,   # CH2 (methylation)
        15.994915,   # O (hydroxylation)
        18.010565,   # H2O (hydration)
        27.994915,   # CO (formylation)
        28.031300,   # C2H4 (ethylation)
        30.010565,   # CH2O (methoxylation)
        42.010565,   # C2H2O (acetylation)
        43.989829,   # CO2 (carboxylation)
        56.026215,   # C3H4O (propionyl)
        68.062600,   # C5H8 (prenylation)
        79.956815,   # SO3 (sulfation)
        86.000394,   # C3H2O3 (malonylation)
        132.042259,  # C5H8O4 (pentose)
        146.057909,  # C6H10O4 (deoxyhexose/rhamnose)
        162.052824,  # C6H10O5 (hexose/glucose)
        176.032088,  # C6H8O6 (glucuronide)
    ],
    dtype=np.float64,
)

_SKIP_RE = re.compile(r"in-silico|insilico|in silico|lipidblast|computed|predicted|theoretical|enveda", re.I)
_NUM_RE = re.compile(r"^\s*(\d+\.?\d*(?:[eE][-+]?\d+)?)[\s,;:]+(\d+\.?\d*(?:[eE][-+]?\d+)?)")

_W_TAUT = None
_W_MORG = None


def _init_ext_worker() -> None:
    global _W_TAUT, _W_MORG
    RDLogger.DisableLog("rdApp.*")
    _W_TAUT = rdMolStandardize.TautomerEnumerator()
    _W_MORG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def _canon_ext_smiles_chunk(smiles_list: list[str]) -> list[tuple[str, str | None, str, float, int, bytes]]:
    global _W_TAUT, _W_MORG
    if _W_TAUT is None:
        _init_ext_worker()
    out = []
    for raw in smiles_list:
        try:
            if not raw or "." in raw:
                out.append((raw, None, "", 0.0, 0, b""))
                continue
            mol = Chem.MolFromSmiles(raw)
            if mol is None or mol.GetNumHeavyAtoms() == 0:
                out.append((raw, None, "", 0.0, 0, b""))
                continue
            # Official v13 order: RemoveStereochemistry BEFORE TautomerEnumerator!
            Chem.RemoveStereochemistry(mol)
            flat_smi = Chem.MolToSmiles(mol, canonical=True)
            cmol = _W_TAUT.Canonicalize(mol)
            ik = Chem.MolToInchiKey(cmol)
            if not ik or len(ik) < 14:
                out.append((raw, None, "", 0.0, 0, b""))
                continue
            fp_pk = np.packbits(_W_MORG.GetFingerprintAsNumPy(mol)).tobytes()
            out.append((raw, ik[:14], flat_smi, float(Descriptors.ExactMolWt(mol)), int(Chem.GetFormalCharge(mol)), fp_pk))
        except Exception:
            out.append((raw, None, "", 0.0, 0, b""))
    return out


def _iter_mgf(fh):
    meta, peaks = {}, []
    for line in fh:
        line = line.strip()
        if line == "BEGIN IONS":
            meta, peaks = {}, []
        elif line == "END IONS":
            yield meta, peaks
        elif "=" in line and not line[:1].isdigit():
            k, v = line.split("=", 1)
            meta[k.lower()] = v
        else:
            m = _NUM_RE.match(line)
            if m:
                peaks.append((float(m.group(1)), float(m.group(2))))


def _iter_msp(fh):
    meta, peaks = {}, []
    for line in fh:
        line = line.strip()
        if not line:
            if meta:
                yield meta, peaks
            meta, peaks = {}, []
            continue
        m = _NUM_RE.match(line) if line[:1].isdigit() else None
        if m:
            peaks.append((float(m.group(1)), float(m.group(2))))
        elif ":" in line:
            k, v = line.split(":", 1)
            k = k.lower().strip()
            if k == "comments":
                for a, b in re.findall(r'"([^"=]+)=([^"]*)"', v):
                    meta.setdefault("c:" + a.lower().strip(), b)
            meta[k] = (meta[k] + " | " if k in meta and k in ("comments", "synon") else "") + v.strip()
    if meta:
        yield meta, peaks


def _fnum(x: object) -> float:
    try:
        return float(str(x).split()[0])
    except Exception:
        return float("nan")


def _stream_raw_library(source_key: str) -> list[tuple[str, str, int, float, np.ndarray, np.ndarray]]:
    p = resolve_raw_path(source_key)
    recs = []
    if p.suffix == ".parquet":
        t = pd.read_parquet(
            p, columns=["mzs", "intensities", "smiles", "precursor_mz", "ionmode", "mslevel", "source_file"]
        )
        t = t[(t["mslevel"] == 2) & t["smiles"].notna() & t["precursor_mz"].notna()]
        for r in t.itertuples(index=False):
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec <= 0:
                continue
            mode = 1 if str(r.ionmode)[:1].upper() == "P" else (-1 if str(r.ionmode)[:1].upper() == "N" else 0)
            if mode == 0:
                continue
            try:
                mz = np.fromstring(r.mzs, sep=",", dtype=np.float64)
                it = np.fromstring(r.intensities, sep=",", dtype=np.float64)
            except Exception:
                continue
            if len(mz) != len(it) or len(mz) < 3:
                continue
            ok = (it > 0) & (mz <= prec + 0.5)
            mz, it = mz[ok], it[ok]
            if len(mz) < 3:
                continue
            cmz, cp = _clean_and_entropy_weight(mz, it, floor_rel=0.002, max_peaks=128)
            if len(cmz) >= 3:
                recs.append((source_key, str(r.smiles).strip(), mode, prec, cmz.astype(np.float32), cp.astype(np.float32)))
        return recs

    is_mgf = p.suffix.lower() == ".mgf"
    if p.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(p)
        fh = io.TextIOWrapper(zf.open(zf.namelist()[0]), encoding="utf-8", errors="replace")
    else:
        fh = open(p, encoding="utf-8", errors="replace")

    try:
        it_gen = _iter_mgf(fh) if is_mgf else _iter_msp(fh)
        for meta, peaks in it_gen:
            if len(peaks) < 3:
                continue
            if is_mgf:
                smi = meta.get("smiles", "")
                prec = _fnum(meta.get("pepmass"))
                mode_s = meta.get("ionmode", "")
                lvl = meta.get("mslevel", "2")
                txt = f"{meta.get('organism', '')} {meta.get('source_instrument', '')}"
            else:
                smi = meta.get("smiles") or meta.get("c:smiles") or meta.get("c:computed smiles") or ""
                prec = _fnum(meta.get("precursormz") or meta.get("c:precursor m/z"))
                mode_s = meta.get("ion_mode") or meta.get("ionmode") or meta.get("c:ionization mode") or ""
                lvl = meta.get("spectrum_type", "MS2")
                clean_comm = re.sub(r'"computed [^"]*"', "", meta.get("comments", ""))
                txt = f"{clean_comm} {meta.get('instrument_type', '')} {meta.get('instrument', '')} {meta.get('c:author', '')}"
            if not smi or smi in ("N/A", "n/a") or not np.isfinite(prec) or prec <= 0:
                continue
            if str(lvl).strip().upper() not in ("2", "MS2"):
                continue
            if _SKIP_RE.search(txt):
                continue
            mode = 1 if mode_s[:1].upper() == "P" else (-1 if mode_s[:1].upper() == "N" else 0)
            if mode == 0:
                continue
            arr = np.asarray(peaks, dtype=np.float64)
            ok = (arr[:, 1] > 0) & (arr[:, 0] <= prec + 0.5)
            if np.sum(ok) < 3:
                continue
            cmz, cp = _clean_and_entropy_weight(arr[ok, 0], arr[ok, 1], floor_rel=0.002, max_peaks=128)
            if len(cmz) >= 3:
                recs.append((source_key, smi.strip(), mode, prec, cmz.astype(np.float32), cp.astype(np.float32)))
    finally:
        fh.close()
    return recs


@nb.njit(cache=True)
def shifted_entropy_sim_nb(
    qm: np.ndarray,
    qp: np.ndarray,
    q_prec: float,
    rm: np.ndarray,
    rp: np.ndarray,
    r_prec: float,
    tol_da: float = 0.012,
) -> float:
    """Two-pass unshifted + precursor-shifted (`ModCos`-style) spectral entropy similarity in [0, 1]."""
    nq = len(qm)
    nr = len(rm)
    if nq == 0 or nr == 0:
        return 0.0
    used_q = np.zeros(nq, dtype=np.bool_)
    used_r = np.zeros(nr, dtype=np.bool_)
    ln4 = np.log(4.0)
    gain = 0.0

    # Pass 1: Direct unshifted fragment ion matches
    i = 0
    j = 0
    while i < nq and j < nr:
        diff = qm[i] - rm[j]
        if abs(diff) <= tol_da:
            p = float(qp[i])
            q = float(rp[j])
            s = p + q
            gain += s * np.log(s) - p * np.log(p) - q * np.log(q)
            used_q[i] = True
            used_r[j] = True
            i += 1
            j += 1
        elif diff < -tol_da:
            i += 1
        else:
            j += 1

    # Pass 2: Precursor-shifted matches (`(qm - q_prec) == (rm - r_prec)`, i.e. shared neutral losses!)
    shift = q_prec - r_prec
    if abs(shift) > tol_da * 1.5:
        i = 0
        j = 0
        while i < nq and j < nr:
            if used_q[i]:
                i += 1
                continue
            if used_r[j]:
                j += 1
                continue
            diff = (qm[i] - shift) - rm[j]
            if abs(diff) <= tol_da:
                p = float(qp[i])
                q = float(rp[j])
                s = p + q
                gain += s * np.log(s) - p * np.log(p) - q * np.log(q)
                used_q[i] = True
                used_r[j] = True
                i += 1
                j += 1
            elif diff < -tol_da:
                i += 1
            else:
                j += 1

    val = gain / ln4
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


@nb.njit(cache=True)
def entropy_sim_and_matched_nb(
    qm: np.ndarray,
    qp: np.ndarray,
    rm: np.ndarray,
    rp: np.ndarray,
    tol_da: float = 0.010,
) -> tuple[float, int]:
    """Exact spectral entropy similarity + 10 mDa matched peak count in a single O(n+m) sorted pass."""
    nq = qm.shape[0]
    nr = rm.shape[0]
    if nq == 0 or nr == 0:
        return 0.0, 0
    ln4 = 1.3862943611198906
    gain = 0.0
    n_matched = 0
    i = 0
    j = 0
    while i < nq and j < nr:
        diff = qm[i] - rm[j]
        if abs(diff) <= tol_da:
            p = float(qp[i])
            q = float(rp[j])
            if p > 1e-12 and q > 1e-12:
                s = p + q
                gain += s * np.log(s) - p * np.log(p) - q * np.log(q)
                n_matched += 1
            i += 1
            j += 1
        elif diff < -tol_da:
            i += 1
        else:
            j += 1
    val = gain / ln4
    if val < 0.0:
        val = 0.0
    elif val > 1.0:
        val = 1.0
    return val, n_matched


@nb.njit(cache=True)
def count_matched_peaks_nb(qm: np.ndarray, rm: np.ndarray, tol_da: float = 0.010) -> int:
    """Count exact 1-to-1 matched peaks within `tol_da` between two sorted m/z arrays."""
    nq = qm.shape[0]
    nr = rm.shape[0]
    if nq == 0 or nr == 0:
        return 0
    n_matched = 0
    i = 0
    j = 0
    while i < nq and j < nr:
        diff = qm[i] - rm[j]
        if abs(diff) <= tol_da:
            n_matched += 1
            i += 1
            j += 1
        elif diff < -tol_da:
            i += 1
        else:
            j += 1
    return n_matched


@nb.njit(cache=True)
def packed_tanimoto_one_to_many(q_pk: np.ndarray, mat_pk: np.ndarray) -> np.ndarray:
    """Exact bitwise Tanimoto between `(512,) uint8` query and `(M, 512) uint8` matrix."""
    m = mat_pk.shape[0]
    out = np.zeros(m, dtype=np.float32)
    # Popcount LUT for uint8
    pop = np.zeros(256, dtype=np.int32)
    for b in range(256):
        c = 0
        v = b
        while v:
            v &= v - 1
            c += 1
        pop[b] = c

    qa = 0
    for j in range(mat_pk.shape[1]):
        qa += pop[q_pk[j]]
    if qa == 0:
        return out

    for i in range(m):
        inter = 0
        rb = 0
        for j in range(mat_pk.shape[1]):
            u = q_pk[j]
            v = mat_pk[i, j]
            inter += pop[u & v]
            rb += pop[v]
        denom = qa + rb - inter
        if denom > 0:
            out[i] = inter / float(denom)
    return out


def build_open_spectral_index(
    pack_dir: Path,
    cv_dir: Path,
    out_dir: Path,
    include_external: bool = True,
    workers: int = 20,
) -> dict[str, object]:
    """Build sorted exact-mass C1 reference index + deduplicated analog representative index."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Loading competition_train structures & aligned spectra into C1 reference index...", flush=True)
    structs = pd.read_parquet(
        pack_dir / "structures_5fold.parquet",
        columns=["struct_idx", "v13_key", "flat_smiles", "exact_mass", "np_likeness"],
    )
    fp_npz = np.load(pack_dir / "struct_fp10119_packed.npz", allow_pickle=False)
    m4096_tr = fp_npz["fp_m4096_packed"]

    # Master structure registry indexed by `ref_sidx`
    key_to_ref_sidx: dict[str, int] = dict(zip(structs["v13_key"], structs["struct_idx"]))
    ref_keys: list[str] = structs["v13_key"].tolist()
    ref_smiles: list[str] = structs["flat_smiles"].tolist()
    ref_masses: list[float] = structs["exact_mass"].tolist()
    ref_m4096_list: list[np.ndarray] = [m4096_tr]

    # Convert `train_spectra_csr.npz` into entropy-weighted C1 reference records
    tr_csr = np.load(pack_dir / "train_spectra_csr.npz", allow_pickle=False)
    indptr = tr_csr["indptr"]
    mz_all = tr_csr["mz"]
    it_all = tr_csr["inten"]
    sidx_all = tr_csr["struct_idx"]
    prec_all = tr_csr["precursor_mz"]
    nm_all = tr_csr["neutral_mass"]
    mode_all = tr_csr["mode_id"]
    lib_all = tr_csr["lib_id"]
    lib_vocab = [str(x) for x in tr_csr["lib_vocab"]]
    enveda_lib_ids = {i for i, name in enumerate(lib_vocab) if name in ENVEDA_LIBS}

    rec_nm: list[float] = []
    rec_prec: list[float] = []
    rec_sidx: list[int] = []
    rec_mode: list[int] = []
    rec_is_env: list[bool] = []
    rec_src_ext: list[bool] = []
    rec_mz: list[np.ndarray] = []
    rec_p: list[np.ndarray] = []

    for i in range(len(sidx_all)):
        s, e = int(indptr[i]), int(indptr[i + 1])
        if e - s < 2:
            continue
        cmz, cp = _clean_and_entropy_weight(
            mz_all[s:e].astype(np.float64), it_all[s:e].astype(np.float64), floor_rel=0.002, max_peaks=96
        )
        if len(cmz) < 2:
            continue
        sidx = int(sidx_all[i])
        rec_nm.append(float(ref_masses[sidx]))
        rec_prec.append(float(prec_all[i]))
        rec_sidx.append(sidx)
        rec_mode.append(1 if int(mode_all[i]) == 1 else -1)
        rec_is_env.append(int(lib_all[i]) in enveda_lib_ids)
        rec_src_ext.append(False)
        rec_mz.append(cmz.astype(np.float32))
        rec_p.append(cp.astype(np.float32))

    n_train_refs = len(rec_nm)
    print(f"      Indexed {n_train_refs:,} aligned train.parquet reference spectra.", flush=True)

    ext_added = 0
    ext_new_structs = 0
    if include_external:
        print("[2/3] Parsing raw upstream open MS/MS libraries (MassBank, GNPS, MSnLib, MoNA)...", flush=True)
        raw_ext_recs = []
        for skey in ("massbank_raw_msp", "msnlib_raw_parquet", "gnps_raw_mgf", "mona_raw_msp_zip"):
            t_s = time.time()
            part = _stream_raw_library(skey)
            print(f"      {skey}: {len(part):,} candidate MS2 spectra ({time.time()-t_s:.1f}s)", flush=True)
            raw_ext_recs.extend(part)

        uniq_ext_smi = sorted({r[1] for r in raw_ext_recs})
        chunks = [uniq_ext_smi[i : i + 2500] for i in range(0, len(uniq_ext_smi), 2500)]
        with Pool(processes=workers, initializer=_init_ext_worker) as pool:
            canon_parts = pool.map(_canon_ext_smiles_chunk, chunks)
        smi_map = {}
        new_m4096_rows: list[np.ndarray] = []
        for batch in canon_parts:
            for raw_s, ik14, flat_s, emass, fchg, fp_bytes in batch:
                if ik14 is None:
                    continue
                smi_map[raw_s] = (ik14, flat_s, emass, fchg, fp_bytes)
                if ik14 not in key_to_ref_sidx:
                    new_idx = len(ref_keys)
                    key_to_ref_sidx[ik14] = new_idx
                    ref_keys.append(ik14)
                    ref_smiles.append(flat_s)
                    ref_masses.append(emass)
                    new_m4096_rows.append(np.frombuffer(fp_bytes, dtype=np.uint8).copy())
                    ext_new_structs += 1

        if new_m4096_rows:
            ref_m4096_list.append(np.vstack(new_m4096_rows))

        for _, raw_s, mode, prec, cmz, cp in raw_ext_recs:
            info = smi_map.get(raw_s)
            if info is None:
                continue
            ik14, _, emass, fchg, _ = info
            table = POS_ADDUCT_DELTAS if mode == 1 else NEG_ADDUCT_DELTAS
            adduct_ok = False
            if fchg == 0:
                for delta in table.values():
                    if abs(emass + delta - prec) <= 0.015:
                        adduct_ok = True
                        break
            elif mode == 1 and fchg == 1 and abs(emass - 0.00054858 - prec) <= 0.015:
                adduct_ok = True
            if not adduct_ok:
                continue
            rec_nm.append(emass)
            rec_prec.append(prec)
            rec_sidx.append(key_to_ref_sidx[ik14])
            rec_mode.append(mode)
            rec_is_env.append(False)
            rec_src_ext.append(True)
            rec_mz.append(cmz)
            rec_p.append(cp)
            ext_added += 1
        print(f"      Added {ext_added:,} verified external spectra ({ext_new_structs:,} brand-new v13 structures!).", flush=True)

    print("[3/3] Sorting spectral index by exact mass & building inverted 0.02 Da analog index...", flush=True)
    order = np.argsort(np.asarray(rec_nm, dtype=np.float64), kind="mergesort")
    n_tot = len(order)
    s_nm = np.empty(n_tot, dtype=np.float64)
    s_prec = np.empty(n_tot, dtype=np.float32)
    s_sidx = np.empty(n_tot, dtype=np.int32)
    s_mode = np.empty(n_tot, dtype=np.int8)
    s_env = np.empty(n_tot, dtype=np.bool_)
    s_ext = np.empty(n_tot, dtype=np.bool_)
    s_indptr = np.zeros(n_tot + 1, dtype=np.int64)
    mz_sorted = []
    p_sorted = []

    for out_i, src_i in enumerate(order):
        s_nm[out_i] = rec_nm[src_i]
        s_prec[out_i] = rec_prec[src_i]
        s_sidx[out_i] = rec_sidx[src_i]
        s_mode[out_i] = rec_mode[src_i]
        s_env[out_i] = rec_is_env[src_i]
        s_ext[out_i] = rec_src_ext[src_i]
        m = rec_mz[src_i]
        w = rec_p[src_i]
        mz_sorted.append(m)
        p_sorted.append(w)
        s_indptr[out_i + 1] = s_indptr[out_i] + len(m)

    # Select 1 highest-richness representative spectrum per `(ref_sidx, mode)` (non-Enveda preferred first) for fast analog search
    best_rep: dict[tuple[int, int], tuple[int, int]] = {}
    for out_i in range(n_tot):
        n_pk = int(s_indptr[out_i + 1] - s_indptr[out_i])
        if n_pk < 4:
            continue
        score_rep = (0 if s_env[out_i] else 1000) + min(n_pk, 64)
        key_rep = (int(s_sidx[out_i]), int(s_mode[out_i]))
        prev = best_rep.get(key_rep)
        if prev is None or score_rep > prev[0]:
            best_rep[key_rep] = (score_rep, out_i)

    analog_spec_ids = np.sort(np.array([v[1] for v in best_rep.values()], dtype=np.int32))

    # Build CSR inverted index over `0.05 Da` fragment bins `[0 .. 24000]` + neutral-loss bins `[24001 .. 40000]`
    n_bins = 40002
    bin_lists: list[list[int]] = [[] for _ in range(n_bins)]
    mz_cat = np.concatenate(mz_sorted)
    p_cat = np.concatenate(p_sorted)

    for a_pos, spec_i in enumerate(analog_spec_ids):
        a0, a1 = int(s_indptr[spec_i]), int(s_indptr[spec_i + 1])
        sm = mz_cat[a0:a1]
        sp = p_cat[a0:a1]
        pr = float(s_prec[spec_i])
        frag_mask = sm < (pr - 1.5)
        if not np.any(frag_mask):
            continue
        fm = sm[frag_mask]
        fp = sp[frag_mask]
        if len(fm) > 12:
            top = np.argpartition(-fp, 12)[:12]
            fm = fm[top]
        seen_b: set[int] = set()
        for mz_v in fm:
            b_pk = int(round(float(mz_v) * 20.0))
            if 0 <= b_pk <= 24000 and b_pk not in seen_b:
                seen_b.add(b_pk)
                bin_lists[b_pk].append(a_pos)
            nl_v = pr - float(mz_v)
            if nl_v >= 2.0:
                b_nl = 24001 + int(round(nl_v * 20.0))
                if 24001 <= b_nl < n_bins and b_nl not in seen_b:
                    seen_b.add(b_nl)
                    bin_lists[b_nl].append(a_pos)

    inv_indptr = np.zeros(n_bins + 1, dtype=np.int64)
    flat_postings = np.empty(sum(len(x) for x in bin_lists), dtype=np.int32)
    cur = 0
    for bi, lst in enumerate(bin_lists):
        if lst:
            arr = np.asarray(lst, dtype=np.int32)
            flat_postings[cur : cur + len(arr)] = arr
            cur += len(arr)
        inv_indptr[bi + 1] = cur

    structs_out_df = pd.DataFrame(
        {
            "ref_sidx": np.arange(len(ref_keys), dtype=np.int32),
            "v13_key": ref_keys,
            "smiles": ref_smiles,
            "exact_mass": np.asarray(ref_masses, dtype=np.float64),
        }
    )
    structs_out_path = out_dir / "open_spectral_structs.parquet"
    structs_out_df.to_parquet(structs_out_path, index=False)

    idx_out_path = out_dir / "open_spectral_index.npz"
    np.savez_compressed(
        idx_out_path,
        nm=s_nm,
        prec=s_prec,
        ref_sidx=s_sidx,
        mode=s_mode,
        is_enveda=s_env,
        is_external=s_ext,
        indptr=s_indptr,
        mz_x10000=np.round(mz_cat * 10000.0).astype(np.int32),
        p_u16=np.round(np.clip(p_cat, 0.0, 1.0) * 65535.0).astype(np.uint16),
        m4096_packed=np.vstack(ref_m4096_list),
        analog_spec_ids=analog_spec_ids,
        inv_indptr=inv_indptr,
        inv_postings=flat_postings,
    )

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "total_ref_structures": len(ref_keys),
        "external_new_structures": ext_new_structs,
        "train_ref_spectra": n_train_refs,
        "external_ref_spectra": ext_added,
        "total_ref_spectra": n_tot,
        "analog_representatives": int(len(analog_spec_ids)),
        "index_mb": round(idx_out_path.stat().st_size / 1e6, 2),
    }
    sum_path = out_dir / "open_spectral_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    src_list = ["competition_train", "artifacts/training_pack/train_spectra_csr.npz"]
    if include_external:
        src_list.extend(["massbank_raw_msp", "msnlib_raw_parquet", "gnps_raw_mgf", "mona_raw_msp_zip"])
    for p, note in [
        (structs_out_path, "Unified v13-canonicalized reference structures (train + MassBank + GNPS + MSnLib + MoNA)"),
        (idx_out_path, "Exact-mass sorted C1 spectral entropy index + 0.05 Da inverted shifted-entropy analog index"),
        (sum_path, "Open spectral library build summary"),
    ]:
        record_artifact(
            p,
            builder_module="casmi_v2.spectral_lib",
            command_args={"include_external": include_external, "workers": workers},
            input_sources=src_list,
            holdout_verified=True,
            notes=note,
        )
    return summary


class OpenSpectralEngine:
    """In-memory C1 Exact Spectral Matcher + Inverted Shifted-Entropy Analog Retriever."""

    def __init__(self, index_dir: Path):
        self.structs = pd.read_parquet(index_dir / "open_spectral_structs.parquet")
        self.v13_keys = self.structs["v13_key"].tolist()
        self.smiles = self.structs["smiles"].tolist()
        self.exact_mass = self.structs["exact_mass"].to_numpy(dtype=np.float64)

        d = np.load(index_dir / "open_spectral_index.npz", allow_pickle=False)
        self.nm = d["nm"]
        self.prec = d["prec"].astype(np.float64)
        self.ref_sidx = d["ref_sidx"]
        self.mode = d["mode"]
        self.is_enveda = d["is_enveda"]
        self.is_external = d["is_external"]
        self.indptr = d["indptr"]
        self.mz = d["mz_x10000"].astype(np.float64) * 1e-4
        self.p = d["p_u16"].astype(np.float64) * (1.0 / 65535.0)
        self.m4096_packed = d["m4096_packed"]
        self.analog_spec_ids = d["analog_spec_ids"]
        self.inv_indptr = d["inv_indptr"]
        self.inv_postings = d["inv_postings"]

    def match_c1_and_analogs(
        self,
        query_spectra: list[tuple[float, float, int, np.ndarray, np.ndarray]],
        purge_sidx_set: set[int],
        exclude_enveda_refs: bool = False,
        c1_ppm: float = 12.0,
        top_analogs: int = 32,
    ) -> tuple[dict[str, dict[str, float]], list[tuple[int, float, float, bool]]]:
        """Match a molecule's spectra `(nm, prec_mz, mode_sign, qm, qp)` against C1 + Shifted-Entropy Analogs.

        Returns:
          - `c1_hits[v13_key]`: `{sim_10mDa, sim_5mDa, n_spec_hits, ext_hit, ppm_err, ref_sidx}`
          - `analogs`: Top-K `(ref_sidx, shifted_sim, delta_mass, is_biotransform)` sorted descending by `shifted_sim`.
        """
        c1_hits: dict[str, dict[str, float]] = {}
        analog_votes: np.ndarray = np.zeros(len(self.analog_spec_ids), dtype=np.int16)

        for nm, q_prec, q_mode, qm, qp in query_spectra:
            if len(qm) == 0:
                continue
            # 1. Exact C1 mass-window lookup
            if np.isfinite(nm) and nm > 0:
                tol_m = max(nm * c1_ppm * 1e-6, 0.012)
                a, b = np.searchsorted(self.nm, [nm - tol_m, nm + tol_m])
                for idx in range(int(a), int(b)):
                    if self.mode[idx] != q_mode:
                        continue
                    if exclude_enveda_refs and self.is_enveda[idx]:
                        continue
                    sidx = int(self.ref_sidx[idx])
                    if sidx in purge_sidx_set:
                        continue
                    r0, r1 = int(self.indptr[idx]), int(self.indptr[idx + 1])
                    rm, rp = self.mz[r0:r1], self.p[r0:r1]
                    s10, n_mp = entropy_sim_and_matched_nb(qm, qp, rm, rp, tol_da=0.010)
                    if s10 <= 0.05:
                        continue
                    s05 = spectral_entropy_sim(qm, qp, rm, rp, tol_da=0.005)
                    same_ad = 1.0 if abs(float(q_prec) - float(self.prec[idx])) <= max(0.015, float(q_prec) * 20e-6) else 0.0
                    v13 = self.v13_keys[sidx]
                    ppm_e = abs(nm - self.nm[idx]) / max(nm, 1.0) * 1e6
                    cur = c1_hits.get(v13)
                    if cur is None:
                        c1_hits[v13] = {
                            "sim_10mDa": s10,
                            "sim_5mDa": s05,
                            "n_spec_hits": 1.0 if s10 >= 0.45 else 0.0,
                            "ext_hit": 1.0 if self.is_external[idx] else 0.0,
                            "ppm_err": ppm_e,
                            "ref_sidx": float(sidx),
                            "n_matched_peaks": float(n_mp),
                            "same_adduct": same_ad,
                        }
                    else:
                        if s10 > cur["sim_10mDa"]:
                            cur["sim_10mDa"] = s10
                            cur["ppm_err"] = ppm_e
                            cur["n_matched_peaks"] = float(n_mp)
                            cur["same_adduct"] = same_ad
                        elif abs(s10 - cur["sim_10mDa"]) <= 1e-4:
                            cur["n_matched_peaks"] = max(cur["n_matched_peaks"], float(n_mp))
                            cur["same_adduct"] = max(cur["same_adduct"], same_ad)
                        if s05 > cur["sim_5mDa"]:
                            cur["sim_5mDa"] = s05
                        if s10 >= 0.45:
                            cur["n_spec_hits"] += 1.0
                        if self.is_external[idx]:
                            cur["ext_hit"] = 1.0

            # 2. Accumulate inverted-index postings for Shifted-Entropy Analog retrieval
            frag_m = qm[qm < (q_prec - 1.5)]
            frag_p = qp[qm < (q_prec - 1.5)]
            if len(frag_m) > 16:
                top = np.argpartition(-frag_p, 16)[:16]
                frag_m = frag_m[top]
            queried_bins: set[int] = set()
            for mz_v in frag_m:
                bp = int(round(float(mz_v) * 20.0))
                for db in (-1, 0, 1):
                    b_use = bp + db
                    if 0 <= b_use <= 24000 and b_use not in queried_bins:
                        queried_bins.add(b_use)
                        p0, p1 = int(self.inv_indptr[b_use]), int(self.inv_indptr[b_use + 1])
                        analog_votes[self.inv_postings[p0:p1]] += 1
                nl_v = q_prec - float(mz_v)
                if nl_v >= 2.0:
                    bn = 24001 + int(round(nl_v * 20.0))
                    for db in (-1, 0, 1):
                        b_use = bn + db
                        if 24001 <= b_use < len(self.inv_indptr) - 1 and b_use not in queried_bins:
                            queried_bins.add(b_use)
                            p0, p1 = int(self.inv_indptr[b_use]), int(self.inv_indptr[b_use + 1])
                            analog_votes[self.inv_postings[p0:p1]] += 1

        # Evaluate exact `shifted_entropy_sim_nb` on top-400 vote-winning analog candidates within |dm| <= 200 Da
        cand_pos = np.flatnonzero(analog_votes >= 2)
        if len(cand_pos) > 400:
            top_v = np.argpartition(-analog_votes[cand_pos], 400)[:400]
            cand_pos = cand_pos[top_v]

        best_by_sidx: dict[int, tuple[float, float, bool]] = {}
        med_nm = float(np.median([x[0] for x in query_spectra if np.isfinite(x[0]) and x[0] > 0] or [0.0]))
        for apos in cand_pos:
            spec_i = int(self.analog_spec_ids[apos])
            if exclude_enveda_refs and self.is_enveda[spec_i]:
                continue
            sidx = int(self.ref_sidx[spec_i])
            if sidx in purge_sidx_set:
                continue
            r_nm = float(self.nm[spec_i])
            dm = med_nm - r_nm
            if med_nm > 0 and (abs(dm) < 0.02 or abs(dm) > 200.0):
                continue
            r_mode = int(self.mode[spec_i])
            r_prec = float(self.prec[spec_i])
            r0, r1 = int(self.indptr[spec_i]), int(self.indptr[spec_i + 1])
            rm, rp = self.mz[r0:r1], self.p[r0:r1]

            best_sim = 0.0
            for _, q_prec, q_mode, qm, qp in query_spectra:
                if q_mode != r_mode or len(qm) == 0:
                    continue
                sim = shifted_entropy_sim_nb(qm, qp, q_prec, rm, rp, r_prec, tol_da=0.012)
                if sim > best_sim:
                    best_sim = sim
            if best_sim >= 0.25:
                is_bio = bool(np.min(np.abs(np.abs(dm) - BIOTRANSFORM_DELTAS)) <= 0.015)
                prev = best_by_sidx.get(sidx)
                if prev is None or best_sim > prev[0]:
                    best_by_sidx[sidx] = (best_sim, dm, is_bio)

        ranked_analogs = sorted(
            [(sidx, v[0], v[1], v[2]) for sidx, v in best_by_sidx.items()],
            key=lambda t: -t[1],
        )[:top_analogs]
        return c1_hits, ranked_analogs


def enrich_stage1a_hit_peak_stats(
    spec_lib_dir: Path,
    mol_queries_v3: list[list[tuple[float, float, int, list[float], list[float]]]],
    c1_hit_sidx_per_mol: list[dict[str, int]],
    c1_ppm: float = 15.0,
    tol_da: float = 0.010,
) -> list[dict[str, tuple[int, int]]]:
    """Compute exact `(n_matched_peaks, same_adduct)` for Stage-1A `RustSpectralEngine v3` C1 hits.

    Operates strictly on the small set of hit `ref_sidx` structures directly from `open_spectral_index.npz`
    (`< 0.5s`, zero Rust wheel ABI changes!). For each `(mol, v13_key)` hit, finds the best-matching
    `(query_spec, ref_spec)` pair (same polarity, exact-mass window `c1_ppm`, maximizing `s10` at `tol_da`)
    and returns `(n_matched_peaks_10mDa, same_adduct_flag)` where `same_adduct = 1` iff
    `|q_prec - ref_prec| <= max(0.015, q_prec * 20e-6)`.
    """
    n_mols = len(mol_queries_v3)
    out: list[dict[str, tuple[int, int]]] = [{} for _ in range(n_mols)]
    need_sidx: set[int] = set()
    for hm in c1_hit_sidx_per_mol:
        if hm:
            need_sidx.update(int(v) for v in hm.values() if v >= 0)
    if not need_sidx:
        return out

    idx_p = Path(spec_lib_dir) / "open_spectral_index.npz"
    if not idx_p.is_file():
        return out

    with np.load(idx_p, allow_pickle=False) as d:
        ref_sidx = d["ref_sidx"]
        need_arr = np.fromiter(sorted(need_sidx), dtype=ref_sidx.dtype, count=len(need_sidx))
        hit_rows = np.flatnonzero(np.isin(ref_sidx, need_arr))
        if len(hit_rows) == 0:
            return out
        nm_all = d["nm"]
        prec_all = d["prec"]
        mode_all = d["mode"]
        indptr = d["indptr"]
        mz_q = d["mz_x10000"]
        p_u16 = d["p_u16"]

        sidx_to_specs: dict[int, list[tuple[float, float, int, np.ndarray, np.ndarray]]] = {}
        for r_i in hit_rows:
            ri = int(r_i)
            si = int(ref_sidx[ri])
            a0, a1 = int(indptr[ri]), int(indptr[ri + 1])
            if a1 <= a0:
                continue
            rm = mz_q[a0:a1].astype(np.float64) * 1e-4
            rp = p_u16[a0:a1].astype(np.float64) * (1.0 / 65535.0)
            sidx_to_specs.setdefault(si, []).append(
                (float(nm_all[ri]), float(prec_all[ri]), int(mode_all[ri]), rm, rp)
            )

    for mi in range(n_mols):
        hm = c1_hit_sidx_per_mol[mi]
        if not hm or not mol_queries_v3[mi]:
            continue
        q_arrs = [
            (
                float(nm_s),
                float(prec_s),
                int(mode_i),
                np.asarray(qm, dtype=np.float64),
                np.asarray(qp, dtype=np.float64),
            )
            for nm_s, prec_s, mode_i, qm, qp in mol_queries_v3[mi]
            if len(qm) > 0
        ]
        if not q_arrs:
            continue
        for ck, sidx in hm.items():
            ref_list = sidx_to_specs.get(int(sidx))
            if not ref_list:
                continue
            best_s10 = -1.0
            best_nmp = 0
            best_sa = 0
            for q_nm, q_prec, q_mode, qm, qp in q_arrs:
                tol_m = max(q_nm * c1_ppm * 1e-6, 0.012)
                ad_tol = max(0.015, q_prec * 20e-6)
                for r_nm, r_prec, r_mode, rm, rp in ref_list:
                    if r_mode != q_mode or abs(q_nm - r_nm) > tol_m:
                        continue
                    s10_v, n_mp = entropy_sim_and_matched_nb(qm, qp, rm, rp, tol_da=tol_da)
                    sa_v = 1 if abs(q_prec - r_prec) <= ad_tol else 0
                    if (
                        s10_v > best_s10 + 1e-4
                        or (abs(s10_v - best_s10) <= 1e-4 and (n_mp > best_nmp or (n_mp == best_nmp and sa_v > best_sa)))
                    ):
                        best_s10 = float(s10_v)
                        best_nmp = int(n_mp)
                        best_sa = int(sa_v)
            if best_s10 >= 0.0:
                out[mi][ck] = (best_nmp, best_sa)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "training_pack")
    ap.add_argument("--cv-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "cv")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "spectral_lib")
    ap.add_argument("--no-external", action="store_true")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    summary = build_open_spectral_index(
        args.pack_dir, args.cv_dir, args.out_dir, include_external=not args.no_external, workers=args.workers
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
