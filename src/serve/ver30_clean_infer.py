#!/usr/bin/env python3
"""Pure-MIT Clean-Room `VER30` Unified Kaggle Inference Engine (`ver30_clean_infer.py`).

100% Clean-Room, Prize-Eligible ONLY (Zero-Base64, Zero Hardcoded Windows Paths, Zero Public
`0.509`/`0.512` Fork, Zero NIST, Zero `FPNet-v10`, Zero `FPNet-v9-PeakTF`, Zero `e180_solo_tail`!).

100% Feature-Schema & Checkpoint Parity with `score_ver30_gpu_shards_anchorcv.py` + `ranker_artifacts/`!

Pipeline Stages (N=2,000 projected ~3.39h / 5.50h hard cap on Kaggle 2xT4):
  - Stage 0: Hard compliance audit (`BANNED_MODEL_TOKENS`), RDKit 2026.03.3 check, dual-mount Kaggle resolver.
  - Stage 1: `enveda_physics_v1` + self-calibrating `calibrate_batch_ppm_offsets` (polarity-split timsTOF bias).
  - Stage 2: Stage-A Pure-MIT 411k spectrum encoders (`FPNet-v7-411k`, `FPNet-v8-MultiSpec`, `DreaMS-v4-411k`, `FormulaCF-411k`).
  - Stage 3: Core Candidate Recall (`CleanPubChemRecallV2` 105.88M ±13.5 ppm + Dark-NP quota + `tier1_v30_pure_bio.parquet`
             1.135M BioPool + 0-NIST `CleanExtLibCrossAdduct` + `OmniAdductN1c` + `TrainSpectralDL1` +
             `compute_dual_mode_sync_features` + R1-unlocked `CleanAPrior411k`).
  - Stage 4: `ver30_c3_analog_v2` Novel-Structure Generator (4-Gram Full-Window 44.4M `VirtualNP` +
             `SuperchargedStage4EWrapper` + `NonLocalTransacylAnd2StepEngine`), deduped on Official
             `RDKit 2026.03.3 TautomerEnumerator(1000,1000)` `v13_key` -> blind `top_gpu_cap <= 112` cands/mol!
  - Stage 5: Stage-B (`MIST-timsTOF`, `SpecCandNet-v2`, `FRNetClean`, `SpecPred-HR`, `FragSubstruct-CrossEnc`,
             `SpecGPT-Storyteller`, `SpecPred-GINE` on `<= 112/mol`) + Stage-C (`GLACIER-411k` + `ICEBERG-T` on Top-32).
  - Stage 6: Auto-loaded monotone-safe (`+1`) `ranker_artifacts/` ensemble + `GlobalHungarianUniqueness` +
             hard-audited Kaggle `submission.csv` (`25` unique valid canonical SMILES/mol, `0` errors!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
_KAGGLE_IN = Path("/kaggle/input")

# Purely relative / portable sys.path bootstrap (works identically in `/tmp/ver30_overlay` & local dev!)
for _cand_dir in (
    _THIS_DIR,
    _THIS_DIR / "dz_code",
    _THIS_DIR / "ranker_artifacts_v2",
    _THIS_DIR / "ranker_artifacts_v3",
    _PARENT_DIR / "ver30_clean_core",
    _PARENT_DIR / "oracle_055_audit",
    _PARENT_DIR / "public_bench_oracle/ds_ver26_reborn_staging",
    _PARENT_DIR / "public_bench_oracle/ver25_v23_champ_kaggle_commit_out/_src_ver25",
    _PARENT_DIR / "casmi26-v2/src",
    _PARENT_DIR / "rocm_casmi_site",
    _PARENT_DIR / "realbio_lb_cal_v1/_ver20_site",
):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

# Graceful optional Rust shim on CPU-only test hosts
try:
    import casmi_rust_core  # noqa: F401
except ModuleNotFoundError:
    sys.modules["casmi_rust_core"] = types.ModuleType("casmi_rust_core")

import enveda_physics_v1 as epv1  # noqa: E402
from ver30_gpu_plugins import (  # noqa: E402
    Ver30GPUPluginRunner,
    _fp_cos_bce,
    _zscore_per_mol,
    assert_clean_path,
    discover_ver30_clean_models,
)

# =============================================================================
# Spawn-Safe Official RDKit 2026.03.3 TautomerEnumerator(1000,1000)
# =============================================================================
_W_TE1000: Any = None


def _init_te1000_worker() -> None:
    global _W_TE1000
    from rdkit import RDLogger as _RL
    from rdkit.Chem.MolStandardize import rdMolStandardize as _MS
    _RL.DisableLog("rdApp.*")
    te = _MS.TautomerEnumerator()
    te.SetMaxTautomers(1000)
    te.SetMaxTransforms(1000)
    _W_TE1000 = te


def _te1000_chunk(smis: list[str]) -> list[tuple[str, str]]:
    global _W_TE1000
    if _W_TE1000 is None:
        _init_te1000_worker()
    from rdkit import Chem as _C
    from rdkit.Chem.inchi import MolToInchiKey as _MIK
    out: list[tuple[str, str]] = []
    te = _W_TE1000
    for s in smis:
        if not s or s == "nan":
            out.append((s, ""))
            continue
        m = _C.MolFromSmiles(s)
        if m is None:
            out.append((s, ""))
            continue
        try:
            _C.RemoveStereochemistry(m)
            tm = te.Canonicalize(m)
            out.append((s, _MIK(tm)[:14].upper()))
        except Exception:
            try:
                out.append((s, _MIK(m)[:14].upper()))
            except Exception:
                out.append((s, ""))
    return out


def parallel_official_taut1000(smis: Sequence[str], cache: dict[str, str], workers: int = 4) -> int:
    missing = sorted({s for s in smis if s and s not in cache})
    if not missing:
        return 0
    if workers <= 1 or len(missing) < 256:
        for s, k in _te1000_chunk(missing):
            cache[s] = k
        return len(missing)
    chunks = [missing[i:i + 256] for i in range(0, len(missing), 256)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_te1000_worker) as ex:
        for res in ex.map(_te1000_chunk, chunks):
            for s, k in res:
                cache[s] = k
    return len(missing)


def _epv1_chem_chunk(smis: list[str]) -> dict[str, epv1.CandChemProps]:
    return epv1.featurize_candidate_smiles(smis)


def parallel_epv1_featurize(
    smis: Sequence[str], cache: dict[str, epv1.CandChemProps], workers: int = 4
) -> int:
    missing = sorted({s for s in smis if s and s not in cache})
    if not missing:
        return 0
    if workers <= 1 or len(missing) < 256:
        epv1.featurize_candidate_smiles(missing, cache=cache)
        return len(missing)
    chunks = [missing[i:i + 512] for i in range(0, len(missing), 512)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_epv1_chem_chunk, chunks):
            cache.update(res)
    return len(missing)


def _zclip(arr: np.ndarray, clip: float = 4.0) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float64)
    fin = np.isfinite(arr)
    if fin.sum() >= 2:
        sd = float(np.std(arr[fin]))
        if sd > 1e-8:
            out[fin] = np.clip((arr[fin] - float(np.mean(arr[fin]))) / sd, -clip, clip)
    return out


def _canon_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    try:
        return Chem.MolToSmiles(m, canonical=True)
    except Exception:
        return ""


# =============================================================================
# Portable Dual-Mount Kaggle Linux / Local Dev Path Resolver
# =============================================================================
def _kaggle_ds(owner: str, slug: str) -> Path | None:
    """Resolve BOTH `/kaggle/input/<slug>` and `/kaggle/input/datasets/<owner>/<slug>`."""
    for p in (
        _KAGGLE_IN / slug,
        _KAGGLE_IN / "datasets" / owner / slug,
        _KAGGLE_IN / f"{owner}-{slug}",
    ):
        if p.exists():
            assert_clean_path(p, context=f"kaggle_mount:{slug}")
            return p
    return None


def resolve_ver30_paths() -> dict[str, Any]:
    """Locate ALL Pure-MIT data, code & model roots cleanly on Kaggle Linux OR local dev host."""
    on_kaggle = _KAGGLE_IN.is_dir() and (os.name != "nt")

    def _first(cands: Sequence[Path | None]) -> Path | None:
        for p in cands:
            if p is not None and p.exists():
                assert_clean_path(p, context="resolved_asset_path")
                return p
        return None

    if on_kaggle:
        pubchem_dir = _kaggle_ds("dmitriigluzdov", "casmi26-pubchem-popularity-prior")
        sov_dir = _kaggle_ds("keithtyser", "casmi26-v2-sovereign-wheel")
        vnp_dir = _kaggle_ds("keithtyser", "casmi26-v2-virtual-np-compact")
        atlas_dir = _kaggle_ds("keithtyser", "casmi26-v2-iceberg-atlas-dict512-v30")
        gl_repo = _kaggle_ds("ahmedberatozer", "casmi26-glacier")
        ice_repo = _kaggle_ds("ahmedberatozer", "casmi26-iceberg")
        frigid_src = _kaggle_ds("xhhuang", "casmi26-frigid-clean-src")
        v24_unpacked = Path("/tmp/ver24_unpacked")
        if not v24_unpacked.is_dir():
            v24_unpacked = Path("/kaggle/working/_ver24_unpacked")
        ice_py_site = Path("/tmp/ice_py_site") if Path("/tmp/ice_py_site").is_dir() else None

        # Ensure `dz_shared_min/code` is on sys.path for DreaMS/FPNet model definitions
        if sov_dir is not None and (sov_dir / "dz_shared_min/code").is_dir():
            dzc = str(sov_dir / "dz_shared_min/code")
            if dzc not in sys.path:
                sys.path.insert(0, dzc)

        tier1_pq = _first([
            (sov_dir / "tier1_v30/tier1_v30_pure_bio.parquet") if sov_dir else None,
            (sov_dir / "tier1_v30/tier1_expanded_v30.parquet") if sov_dir else None,
        ])
        extlib_npz = _first([(sov_dir / "extlib_v2/clean_extlib_v2.npz") if sov_dir else None])
        speclib_dir = _first([
            (sov_dir / "spectral_lib_trainonly") if sov_dir else None,
            (sov_dir / "spectral_lib") if sov_dir else None,
        ])
        fp_bits = _first([(sov_dir / "dz_shared_min/fp_bits.npy") if sov_dir else None])
        aprior_dir = _first([(sov_dir / "models_aprior_v2") if sov_dir else None])
        aprior_py = _first([
            _THIS_DIR / "casmi_v2/aprior_v2.py",
            (sov_dir / "src/casmi_v2/aprior_v2.py") if sov_dir else None,
        ])
        model_roots = [
            p for p in [
                v24_unpacked,
                sov_dir,
                _kaggle_ds("keithtyser", "casmi26-v2-dreams-v4-411k"),
                _kaggle_ds("keithtyser", "casmi26-v2-dreams-v4-411k-part2"),
                _kaggle_ds("keithtyser", "casmi26-v2-dreams-v4-411k-f4"),
                _kaggle_ds("keithtyser", "casmi26-v2-vast-runs-backup-nov25"),
                atlas_dir,
                _THIS_DIR,
            ] if p is not None and p.exists()
        ]
    else:
        # Local dev root resolved purely from environment or `_PARENT_DIR` (ZERO hardcoded C:\!)
        dev_root = Path(os.environ.get("CASMI_SCRATCH_ROOT", str(_PARENT_DIR)))
        art = dev_root / "casmi26-v2/artifacts"
        ext_perm = art / "external_permitted"
        if (art / "kaggle_phase4_sidecar/dz_shared_min/code").is_dir():
            dzc = str(art / "kaggle_phase4_sidecar/dz_shared_min/code")
            if dzc not in sys.path:
                sys.path.insert(0, dzc)
        pubchem_dir = _first([dev_root / "pubchem_105m_local"])
        vnp_dir = _first([dev_root / "virtual_np_compact"])
        tier1_pq = _first([
            art / "tier1_v30/tier1_v30_pure_bio.parquet",
            art / "tier1_v30/tier1_expanded_v30.parquet",
        ])
        extlib_npz = _first([art / "extlib_v2/clean_extlib_v2.npz"])
        speclib_dir = _first([art / "spectral_lib_trainonly", art / "spectral_lib"])
        fp_bits = _first([art / "kaggle_phase4_sidecar/dz_shared_min/fp_bits.npy"])
        aprior_dir = _first([art / "kaggle_phase4_sidecar/models_aprior_v2", art / "aprior_v2"])
        aprior_py = _first([_THIS_DIR / "casmi_v2/aprior_v2.py", dev_root / "casmi26-v2/src/casmi_v2/aprior_v2.py"])
        gl_repo = _first([ext_perm / "ahmedberatozer__casmi26-glacier"])
        ice_repo = _first([ext_perm / "ahmedberatozer__casmi26-iceberg"])
        frigid_src = _first([ext_perm / "xhhuang__casmi26-frigid-clean-src"])
        ice_py_site = _first([art / "ice_py_site"])
        model_roots = [
            p for p in [
                dev_root / "models_411k_local",
                art / "models",
                art / "kaggle_phase4_sidecar",
                art / "iceberg_atlas_dict512_v30",
            ] if p.exists()
        ]

    return {
        "on_kaggle": on_kaggle,
        "pubchem_dir": pubchem_dir,
        "vnp_dir": vnp_dir,
        "tier1_pq": tier1_pq,
        "extlib_npz": extlib_npz,
        "speclib_dir": speclib_dir,
        "fp_bits": fp_bits,
        "aprior_dir": aprior_dir,
        "aprior_py": aprior_py,
        "glacier_repo": gl_repo,
        "iceberg_repo": ice_repo,
        "frigid_src": frigid_src,
        "ice_py_site": ice_py_site,
        "model_roots": model_roots,
    }


# =============================================================================
# Fast Tier-1 1.135M BioPool Mass-Indexed Retriever (`tier1_v30_pure_bio.parquet`)
# =============================================================================
class CleanTier1Retriever:
    """Fast `searchsorted` mass-indexed retriever over `1.135M` `tier1_v30_pure_bio.parquet`."""

    def __init__(self, tier1_pq: Path, *, bio_prior_mode: str = "d8_legacy", drop_train_only: bool = False):
        self.bio_prior_mode = str(bio_prior_mode).strip().lower()
        df = pd.read_parquet(tier1_pq)
        cols = set(df.columns)
        mass_col = "exact_mass" if "exact_mass" in cols else "monoisotopic_mass"
        smi_col = "smiles" if "smiles" in cols else "canonical_smiles"
        vk_col = "v13_key" if "v13_key" in cols else "inchikey14"
        df = df[df[mass_col].notna() & df[smi_col].notna()].copy()
        if drop_train_only and "in_train" in cols:
            _bio_cols = [c for c in ("in_open_np", "in_coconut", "in_npatlas", "in_lipidmaps", "in_chebi", "in_lotus", "in_pubchemlite") if c in cols]
            if _bio_cols:
                _bio_any = np.zeros(len(df), dtype=np.bool_)
                for _bc in _bio_cols:
                    _bio_any |= (pd.to_numeric(df[_bc], errors="coerce").fillna(0.0).to_numpy(np.float32) > 0.0)
                _in_tr = pd.to_numeric(df["in_train"], errors="coerce").fillna(0.0).to_numpy(np.float32) > 0.0
                _n_before = len(df)
                df = df.loc[~(_in_tr & (~_bio_any))].copy()
                print(f"  [Tier1 pure-bio] drop_train_only=True: {_n_before:,} -> {len(df):,} rows (dropped {_n_before - len(df):,} TRAIN_ONLY rows)", flush=True)
        df = df.sort_values(mass_col, kind="mergesort").reset_index(drop=True)
        self.mass = df[mass_col].to_numpy(np.float64)
        self.smi = df[smi_col].astype(str).to_numpy()
        self.v13 = df[vk_col].astype(str).to_numpy() if vk_col in cols else np.full(len(df), "", dtype=object)

        def _col_f(name: str, default: float = 0.0) -> np.ndarray:
            if name in cols:
                a = pd.to_numeric(df[name], errors="coerce").to_numpy(np.float32)
                return np.where(np.isfinite(a), a, default).astype(np.float32)
            return np.full(len(df), default, dtype=np.float32)

        self.in_open_np = _col_f("in_open_np", 0.0)
        self.np_like = _col_f("np_likeness", 0.0)
        self.n_ref = np.log1p(np.maximum(_col_f("n_references", 0.0), 0.0))
        self.n_org = np.log1p(np.maximum(_col_f("n_organisms", 0.0), 0.0))
        in_lotus = _col_f("in_lotus", 0.0)
        in_coco = _col_f("in_coconut", 0.0)
        self.by_v13: dict[str, int] = {}
        if self.bio_prior_mode == "v2_fame":
            l_sid = _col_f("log1p_sid", 0.0)
            l_pmid = _col_f("log1p_pmid", 0.0)
            l_pat = _col_f("log1p_patent", 0.0)
            # EXACT bit-for-bit match to `run_ver30_anchor_cv_v1.py:432-441` (range [0, ~31], med ~4.55)
            self.bio_prior = (
                l_sid
                + l_pmid
                + 0.35 * l_pat
                + 1.00 * self.in_open_np
                + 0.50 * self.n_ref
                + 0.30 * self.n_org
                + 0.35 * in_lotus
                + 0.25 * in_coco
            ).astype(np.float32)
            # Full-table O(1) `v13_key` index for zero-truncation Bio-attribute attachment across the unified pool
            v13_norm = pd.Series(self.v13).astype(str).str.strip().str.upper().str.slice(0, 14).to_numpy()
            self.v13 = v13_norm
            for idx_r, vk_r in enumerate(v13_norm):
                if not vk_r:
                    continue
                prev_i = self.by_v13.get(vk_r)
                if prev_i is None or self.bio_prior[idx_r] > self.bio_prior[prev_i]:
                    self.by_v13[vk_r] = idx_r
        else:
            # EXACT archived D8-Sub2 (0.477 PB) biological natural-product prior (NO PubChem fame!)
            in_chebi = _col_f("in_chebi", 0.0)
            in_lm = _col_f("in_lipidmaps", 0.0)
            self.bio_prior = (
                0.40 * self.in_open_np
                + 0.25 * in_lotus
                + 0.20 * in_coco
                + 0.15 * np.maximum(in_chebi, in_lm)
                + 0.12 * self.n_ref
                + 0.10 * self.n_org
                + 0.05 * np.clip(self.np_like, -2.0, 3.0)
            ).astype(np.float32)
        self.last_window_raw_count = 0

    def lookup_v13(self, v13_key: str) -> dict[str, float] | None:
        if not self.by_v13:
            return None
        vk = str(v13_key or "").strip().upper()[:14]
        idx = self.by_v13.get(vk)
        if idx is None:
            return None
        return {
            "in_t1": 1,
            "t1_bio_prior": float(self.bio_prior[idx]),
            "t1_in_open_np": float(self.in_open_np[idx]),
            "t1_np_likeness": float(self.np_like[idx]),
            "t1_log1p_refs": float(self.n_ref[idx]),
            "t1_log1p_orgs": float(self.n_org[idx]),
        }

    def search_molecule(self, nm: float, *, ppm: float = 15.0, top_k: int = 75) -> list[dict[str, Any]]:
        self.last_window_raw_count = 0
        if not math.isfinite(nm) or nm < 50.0:
            return []
        tol = nm * ppm * 1e-6
        i0 = int(np.searchsorted(self.mass, nm - tol, side="left"))
        i1 = int(np.searchsorted(self.mass, nm + tol, side="right"))
        if i1 <= i0:
            return []
        sl = np.arange(i0, i1, dtype=np.int64)
        self.last_window_raw_count = len(sl)
        if len(sl) > top_k:
            sc = self.bio_prior[sl] - 0.02 * np.abs(self.mass[sl] - nm) / nm * 1e6
            sl = sl[np.argsort(-sc, kind="mergesort")[:top_k]]
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for idx in sl:
            s = str(self.smi[int(idx)])
            if not s or s in seen:
                continue
            seen.add(s)
            out.append({
                "smiles": s,
                "v13_key_fast": str(self.v13[int(idx)]),
                "exact_mass": float(self.mass[int(idx)]),
                "in_t1": 1,
                "t1_bio_prior": float(self.bio_prior[int(idx)]),
                "t1_in_open_np": float(self.in_open_np[int(idx)]),
                "t1_np_likeness": float(self.np_like[int(idx)]),
                "t1_log1p_refs": float(self.n_ref[int(idx)]),
                "t1_log1p_orgs": float(self.n_org[int(idx)]),
            })
        return out


# =============================================================================
# Spectrum Loader (Exact Competition `test.parquet` + All 13 GPU Model Fields!)
# =============================================================================
def load_test_spectra(
    test_pq: Path, *, max_mols: int | None = None
) -> tuple[pd.DataFrame, list[str], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    te = pd.read_parquet(test_pq)
    all_mids = te["molecule_id"].astype(str).drop_duplicates().tolist()
    if max_mols is not None and max_mols > 0:
        all_mids = all_mids[:max_mols]
        te = te[te["molecule_id"].astype(str).isin(set(all_mids))].copy().reset_index(drop=True)

    raw_specs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    model_specs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    try:
        from casmi_v2.kaggle_infer_v4 import encode_adduct_id, neutral_mass_from_precursor, parse_ce_stats
    except Exception:
        encode_adduct_id = None
        neutral_mass_from_precursor = None
        parse_ce_stats = None

    sp_idx = 0
    for row in te.itertuples(index=False):
        mid = str(row.molecule_id)
        pmz = float(row.precursor_mz) if np.isfinite(float(row.precursor_mz)) and float(row.precursor_mz) > 0 else 100.0
        ad = str(getattr(row, "adduct", "") or "").strip()
        imode = str(getattr(row, "ionization_mode", "") or "").lower()
        mode_pos = ("pos" in imode or imode == "1" or ad.endswith("+")) and not ("neg" in imode or ad.endswith("-"))
        mode_i = 1 if mode_pos else -1
        mzs_raw = np.asarray(row.ms2_mzs, dtype=np.float32)
        its_raw = np.asarray(row.ms2_normalized_intensities, dtype=np.float32)
        bpi_raw = getattr(row, "base_peak_intensity", None)
        try:
            bpi_v = float(bpi_raw) if bpi_raw is not None else float("nan")
        except Exception:
            bpi_v = float("nan")

        raw_specs[mid].append({
            "molecule_id": mid, "precursor_mz": pmz, "prec": pmz,
            "adduct": ad, "ionization_mode": imode, "mode": mode_i,
            "instrument_type": str(getattr(row, "instrument_type", "timsTOF") or "timsTOF"),
            "collision_energy_ev": getattr(row, "collision_energy_ev", None),
            "collision_energy_orig": getattr(row, "collision_energy_orig", None),
            "base_peak_intensity": bpi_v, "bpi": bpi_v,
            "ms2_mzs": mzs_raw, "ms2_normalized_intensities": its_raw,
            "mz": mzs_raw, "it": its_raw,
        })

        valid_p = np.isfinite(mzs_raw) & np.isfinite(its_raw) & (mzs_raw > 0.0) & (its_raw > 0.0) & (mzs_raw <= pmz + 2.0)
        mzs, its = mzs_raw[valid_p], its_raw[valid_p]
        if len(its) > 0 and float(its.max()) > 0:
            its = its / float(its.max())
        if parse_ce_stats is not None:
            ce_m, ce_lo, ce_hi = parse_ce_stats(getattr(row, "collision_energy_ev", None))
        else:
            ce_m, ce_lo, ce_hi = -1.0, -1.0, -1.0
        ce_m = float(np.clip(ce_m, 0.0, 500.0)) if (np.isfinite(ce_m) and ce_m >= 0.0) else -1.0
        ce_lo = float(np.clip(ce_lo, 0.0, 500.0)) if (np.isfinite(ce_lo) and ce_lo >= 0.0) else -1.0
        ce_hi = float(np.clip(ce_hi, 0.0, 500.0)) if (np.isfinite(ce_hi) and ce_hi >= 0.0) else -1.0
        nm_f = float(neutral_mass_from_precursor(pmz, ad) or 0.0) if neutral_mass_from_precursor else 0.0
        if (not np.isfinite(nm_f)) or nm_f <= 0.0:
            nm_f = max(pmz - 1.007276 if mode_pos else pmz + 1.007276, 1.0)
        ad_id = int(np.clip(int(encode_adduct_id(ad, mode_pos)), 0, 23)) if encode_adduct_id else (0 if mode_pos else 1)

        # Provide BOTH key aliases (`adduct_id`/`ad_id`, `ce_min`/`ce_lo`, `ce_max`/`ce_hi`) for 100% 13-model parity!
        model_specs[mid].append({
            "sp_idx": sp_idx, "mol_idx": 0, "prec": pmz, "nmass": nm_f,
            "adduct": ad, "adduct_id": ad_id, "ad_id": ad_id,
            "mode_pos": mode_pos, "mode": mode_i,
            "ce_mean": ce_m, "ce_min": ce_lo, "ce_max": ce_hi, "ce_lo": ce_lo, "ce_hi": ce_hi,
            "mz": mzs, "it": its, "bpi": bpi_v,
        })
        sp_idx += 1

    return te, all_mids, raw_specs, model_specs


# =============================================================================
# Auto-Loaded Multi-Objective Monotone-Safe Ranker Ensemble (`ranker_artifacts/`)
# Supports: LGBM (BinLogLoss & ListNet-fobj), XGBoost 3.4.1, Pure-NumPy Monotone MLP,
# Pure-NumPy Monotone PLE-GAM, Pure-NumPy Monotone LogReg/Linear, 2-Stage Refiner, & Opt-In S1 Lock!
# =============================================================================
def _extract_checked_X(pool: pd.DataFrame, fnames: Sequence[str], tag: str) -> np.ndarray:
    missing_cols = [fn for fn in fnames if fn not in pool.columns]
    assert not missing_cols, f"FATAL RANKER PARITY ERROR [{tag}]: missing {len(missing_cols)} cols: {missing_cols}"
    X_mat = np.zeros((len(pool), len(fnames)), dtype=np.float32)
    nan_by_col: dict[str, int] = {}
    for j, fn in enumerate(fnames):
        v = pool[fn].to_numpy(dtype=np.float32)
        n_bad = int((~np.isfinite(v)).sum())
        if n_bad > 0:
            nan_by_col[fn] = n_bad
        X_mat[:, j] = np.where(np.isfinite(v), v, 0.0)
    if nan_by_col:
        print(f"  [RANKER NAN DIAG:{tag}] non-finite columns: {nan_by_col}", flush=True)
    assert not nan_by_col, f"FATAL RANKER PARITY ERROR [{tag}]: non-finite values in {nan_by_col}!"
    return X_mat


def _score_mono_mlp_file(pool: pd.DataFrame, p: Path, default_fnames: Sequence[str]) -> tuple[np.ndarray, int]:
    """Pure-NumPy `< 2ms` inference matching `MonotoneContextResMLP.eval()` to `< 1e-5`."""
    from scipy.special import expit

    assert_clean_path(p, context="mono_mlp_model")
    d = np.load(p, allow_pickle=False)
    fnames = [str(x) for x in d["feature_names"].tolist()] if "feature_names" in d else list(default_fnames)
    X_raw = _extract_checked_X(pool, fnames, p.name)
    mu = d["mu"].astype(np.float32)
    sd = np.maximum(d["sd"].astype(np.float32), 1e-5)
    mono_idx = d["mono_idx"].astype(np.int64)
    mono_signs = d["mono_signs"].astype(np.float32)
    ctx_idx = d["ctx_idx"].astype(np.int64) if "ctx_idx" in d else np.zeros(0, dtype=np.int64)

    Z = np.clip((X_raw - mu) / sd, -6.0, 6.0)
    z_mono = Z[:, mono_idx] * mono_signs[None, :]
    z_ctx = Z[:, ctx_idx] if len(ctx_idx) > 0 else np.zeros((len(X_raw), 1), dtype=np.float32)
    s_lin = z_mono @ d["w_lin"].astype(np.float32) + float(np.asarray(d["bias"]).reshape(-1)[0])
    if len(ctx_idx) > 0 and "w_ctx_lin" in d:
        s_lin = s_lin + z_ctx @ d["w_ctx_lin"].astype(np.float32)
    h1_in = z_mono @ d["W1"].astype(np.float32) + d["b1"].astype(np.float32)
    if len(ctx_idx) > 0 and "U1_ctx" in d:
        h1_in = h1_in + z_ctx @ d["U1_ctx"].astype(np.float32)
        g1 = 2.0 * expit(z_ctx @ d["G1_ctx"].astype(np.float32) + d["bg1"].astype(np.float32))
    else:
        g1 = 1.0
    h1 = np.tanh(h1_in) * g1
    h2 = np.tanh(h1 @ d["W2"].astype(np.float32) + d["b2"].astype(np.float32))
    s_mlp = h2 @ d["w_out"].astype(np.float32)
    alpha = float(np.asarray(d["alpha"]).reshape(-1)[0])
    return (s_lin + alpha * s_mlp).astype(np.float64), len(fnames)


def _score_mono_ple_file(pool: pd.DataFrame, p: Path, default_fnames: Sequence[str]) -> tuple[np.ndarray, int]:
    """Pure-NumPy `< 3ms` inference matching `MonotonePLEModel.eval()` to `< 1e-5`."""
    from scipy.special import expit

    assert_clean_path(p, context="mono_ple_model")
    d = np.load(p, allow_pickle=False)
    fnames = [str(x) for x in d["feature_names"].tolist()] if "feature_names" in d else list(default_fnames)
    X_raw = _extract_checked_X(pool, fnames, p.name)
    signs = d["signs"].astype(np.int32)
    edges = d["edges"].astype(np.float32)
    med = d["med"].astype(np.float32)
    iqr = np.maximum(d["iqr"].astype(np.float32), 1e-5)
    mono_cols = np.where(signs != 0)[0]
    ctx_cols = np.where(signs == 0)[0]
    N, D = X_raw.shape
    B = edges.shape[1] - 1
    ple = np.empty((N, D, B + 1), dtype=np.float32)
    for j in range(D):
        col = X_raw[:, j]
        if signs[j] < 0:
            col = -col
        e = edges[j]
        w = np.maximum(e[1:] - e[:-1], 1e-6)
        ple[:, j, :B] = np.clip((col[:, None] - e[:-1][None, :]) / w[None, :], 0.0, 1.0)
        ple[:, j, B] = np.arcsinh((col - med[j]) / iqr[j]) * 0.25
    xm = ple[:, mono_cols, :].reshape(N, len(mono_cols) * (B + 1))
    xc = ple[:, ctx_cols, :].reshape(N, len(ctx_cols) * (B + 1)) if len(ctx_cols) > 0 else np.zeros((N, 1), dtype=np.float32)
    s = xm @ d["w_gam"].astype(np.float32) + float(np.asarray(d["bias"]).reshape(-1)[0])
    if len(ctx_cols) > 0 and "w_ctx_gam" in d:
        s = s + xc @ d["w_ctx_gam"].astype(np.float32)
    if int(np.asarray(d["use_mlp"]).reshape(-1)[0]) == 0:
        return s.astype(np.float64), len(fnames)
    h1_in = xm @ d["W1"].astype(np.float32) + d["b1"].astype(np.float32)
    if len(ctx_cols) > 0 and "U1_ctx" in d:
        h1_in = h1_in + xc @ d["U1_ctx"].astype(np.float32)
        g1 = 2.0 * expit(xc @ d["G1_ctx"].astype(np.float32) + d["bg1"].astype(np.float32))
    else:
        g1 = 1.0
    h1 = np.tanh(h1_in) * g1
    h2 = np.tanh(h1 @ d["W2"].astype(np.float32) + d["b2"].astype(np.float32))
    alpha = float(np.asarray(d["alpha"]).reshape(-1)[0])
    return (s + alpha * (h2 @ d["w_out"].astype(np.float32))).astype(np.float64), len(fnames)


def _score_mono_linear_file(pool: pd.DataFrame, p: Path, default_fnames: Sequence[str]) -> tuple[np.ndarray, int]:
    """Pure-NumPy `< 1ms` inference for Monotone LogReg / Monotone Linear ListNet (`.json` or `.npz`)."""
    assert_clean_path(p, context="mono_linear_model")
    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        fnames = list(obj.get("feature_names", default_fnames))
        w = np.asarray(obj["weights"], dtype=np.float64)
        mu = np.asarray(obj.get("mu", np.zeros(len(fnames))), dtype=np.float64)
        sd = np.maximum(np.asarray(obj.get("sd", np.ones(len(fnames))), dtype=np.float64), 1e-5)
        b = float(obj.get("bias", 0.0))
        clip_z = float(obj.get("clip_z", 8.0))
    else:
        d = np.load(p, allow_pickle=False)
        fnames = [str(x) for x in d["feature_names"].tolist()] if "feature_names" in d else list(default_fnames)
        w = d["weights"].astype(np.float64)
        mu = d["mu"].astype(np.float64) if "mu" in d else np.zeros(len(fnames), dtype=np.float64)
        sd = np.maximum(d["sd"].astype(np.float64), 1e-5) if "sd" in d else np.ones(len(fnames), dtype=np.float64)
        b = float(np.asarray(d["bias"]).reshape(-1)[0]) if "bias" in d else 0.0
        clip_z = float(np.asarray(d["clip_z"]).reshape(-1)[0]) if "clip_z" in d else 8.0
    X_raw = _extract_checked_X(pool, fnames, p.name).astype(np.float64)
    Z = np.clip((X_raw - mu) / sd, -clip_z, clip_z)
    return (Z @ w + b).astype(np.float64), len(fnames)


def _transform_family_scores(mids_arr: np.ndarray, raw_sc: np.ndarray, mode: str) -> np.ndarray:
    """Normalize family output for clean cross-family ensembling (`raw`, `prob_to_logit`, `logit_z`, `zscore`, `softmax`, `rrf`)."""
    sc = np.asarray(raw_sc, dtype=np.float64)
    m = str(mode or "zscore").lower()
    if m == "raw":
        return sc
    if m == "prob_to_logit":
        pc = np.clip(sc, 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc))
    if m == "logit_z":
        pc = np.clip(sc, 1e-6, 1.0 - 1e-6)
        return _zscore_per_mol(mids_arr, np.log(pc / (1.0 - pc)), clip=20.0)
    if m == "softmax":
        from scipy.special import logsumexp

        out = np.zeros_like(sc)
        for m_id in dict.fromkeys(mids_arr.tolist()):
            ii = np.where(mids_arr == m_id)[0]
            if len(ii) > 0:
                out[ii] = np.exp(sc[ii] - float(logsumexp(sc[ii])))
        return out
    if m == "rrf":
        out = np.zeros_like(sc)
        for m_id in dict.fromkeys(mids_arr.tolist()):
            ii = np.where(mids_arr == m_id)[0]
            if len(ii) > 0:
                ord_i = np.argsort(-sc[ii], kind="mergesort")
                rk = np.empty(len(ii), dtype=np.float64)
                rk[ord_i] = np.arange(1.0, len(ii) + 1.0)
                out[ii] = 1.0 / (5.0 + rk)
        return out
    return _zscore_per_mol(mids_arr, sc, clip=20.0)


def score_monotone_ranker(
    pool: pd.DataFrame,
    cfg: Mapping[str, Any],
    *,
    ranker_dir: Path | None = None,
    allow_trees: bool = True,
    formulas_by_smi: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply JSON-configured zero-fit + auto-discovered multi-family monotone-safe (`+1`) ensemble."""
    zf_w = cfg.get("zero_fit_weights", {})
    zf_sc = np.zeros(len(pool), dtype=np.float64)
    for col, w in zf_w.items():
        if col in pool.columns and float(w) != 0.0:
            v = pool[col].to_numpy(dtype=np.float64)
            v = np.where(np.isfinite(v), v, 0.0)
            zf_sc += float(w) * v
    if "only_c3_row" in pool.columns:
        zf_sc += float(cfg.get("c3_only_prior_offset", -0.15)) * pool["only_c3_row"].to_numpy(dtype=np.float64)

    info: dict[str, Any] = {"lgb_models": 0, "xgb_models": 0, "mlp_models": 0, "ple_models": 0, "linear_models": 0, "ranker_manifest": None}
    if not allow_trees:
        return zf_sc, info

    rdir = ranker_dir if (ranker_dir is not None and ranker_dir.is_dir()) else (_THIS_DIR / "ranker_artifacts")
    rman: dict[str, Any] = {}
    if rdir.is_dir():
        man_p = rdir / "ver30_ranker_manifest.json"
        if man_p.is_file():
            rman = json.loads(man_p.read_text(encoding="utf-8"))
            info["ranker_manifest"] = str(man_p.name)

    mids_arr = pool["molecule_id"].astype(str).to_numpy()
    default_fnames = list(rman.get("feature_names", []))

    # Mode V3: Official `ver30_v3_ranker_manifest_*` Champions (`v3_timstof_40nt` / `v3_balanced_40nt`)
    if str(rman.get("manifest_version", "")).startswith("ver30_v3_ranker_manifest"):
        import lightgbm as lgb
        import xgboost as xgb

        if str(rdir.parent) not in sys.path:
            sys.path.insert(0, str(rdir.parent))
        from ver30_v3_ranker_runtime import add_ver30_v3_features, score_ver30_v3_ranker_dir

        fnames_v3_top = list(rman.get("feature_names", []))
        assert len(fnames_v3_top) > 0, "ver30_v3 manifest missing feature_names!"
        # Collect full union of features referenced across manifest + all components (incl. e.g. mol_max_train_c1!)
        all_fnames_v3: list[str] = list(fnames_v3_top)
        seen_fn_v3 = set(all_fnames_v3)
        lgbm_cnt = et_cnt = xgb_cnt = film_cnt = conj_cnt = ple_mlp_cnt = ple_lr_cnt = 0
        for comp in rman["components"]:
            ct = str(comp["type"])
            cn = str(comp["name"])
            for cf_n in comp.get("feature_names", []):
                if cf_n not in seen_fn_v3:
                    seen_fn_v3.add(cf_n)
                    all_fnames_v3.append(cf_n)
            if ct in ("lgbm_bin", "xgb_bin"):
                cfiles = list(comp.get("files", []))
                assert len(cfiles) > 0, f"v3 component {cn} has 0 files!"
                for fn in cfiles:
                    fp = rdir / fn
                    assert fp.is_file(), f"Missing v3 model artifact: {fp}"
                    assert_clean_path(fp, context=f"v3_{ct}")
                if ct == "lgbm_bin":
                    lgbm_cnt += len(cfiles)
                    if "_et" in cn.lower():
                        et_cnt += len(cfiles)
                elif ct == "xgb_bin":
                    xgb_cnt += len(cfiles)
            elif ct in ("film_monople", "monoconj_film", "monople_mlp_v3", "monople_linear_bce", "monople_linear_listnet"):
                fp = rdir / comp["file"]
                assert fp.is_file(), f"Missing v3 NPZ artifact: {fp}"
                assert_clean_path(fp, context=f"v3_{ct}")
                with np.load(fp, allow_pickle=False) as z_chk:
                    nm_npz = int(z_chk["n_models"].item())
                if ct == "film_monople":
                    film_cnt += nm_npz
                elif ct == "monoconj_film":
                    conj_cnt += nm_npz
                elif ct == "monople_mlp_v3":
                    ple_mlp_cnt += nm_npz
                else:
                    ple_lr_cnt += nm_npz
            else:
                raise ValueError(f"Unknown v3 component type: {ct}")

        df_chk_v3 = add_ver30_v3_features(pool, formulas_by_smi=formulas_by_smi)
        _ = _extract_checked_X(df_chk_v3, all_fnames_v3, str(rman.get("submission_target", "ver30_v3")))

        v3_scores, v3_info = score_ver30_v3_ranker_dir(
            df_chk_v3, rdir, _skip_feature_recompute=True, formulas_by_smi=formulas_by_smi
        )
        assert np.isfinite(v3_scores).all(), (
            f"FATAL: ver30_v3 ranker produced {int((~np.isfinite(v3_scores)).sum())} non-finite scores!"
        )

        s1_cfg = rman.get("s1_train_c1_lock", {})
        s1_lock_hits = 0
        if bool(s1_cfg.get("enabled", True)) and "train_c1_max_cos" in df_chk_v3.columns and "train_c1_max_cos_m2" in df_chk_v3.columns:
            tr_c = pd.to_numeric(df_chk_v3["train_c1_max_cos"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            tr_m2 = pd.to_numeric(df_chk_v3["train_c1_max_cos_m2"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            s1_lock_hits = int(
                ((tr_c >= float(s1_cfg.get("cos_thresh", 0.95))) & (tr_m2 >= float(s1_cfg.get("m2_thresh", 0.03)))).sum()
            )

        info.update({
            "manifest_version": rman.get("manifest_version", "ver30_v3_ranker_manifest_v1"),
            "submission_target": rman.get("submission_target"),
            "n_features": len(all_fnames_v3),
            "n_features_base": len(fnames_v3_top),
            "missing_features": 0,
            "nan_features": 0,
            "lgb_models": lgbm_cnt,
            "lgbm_models": lgbm_cnt,
            "et_models": et_cnt,
            "xgb_models": xgb_cnt,
            "film_models": film_cnt,
            "conj_models": conj_cnt,
            "ple_mlp_models": ple_mlp_cnt,
            "ple_logreg_models": ple_lr_cnt,
            "ple_models": film_cnt + conj_cnt + ple_mlp_cnt + ple_lr_cnt,
            "non_tree_weight_fraction": rman.get("non_tree_weight_fraction"),
            "blend_space": v3_info.get("blend_space"),
            "s1_lock_hits": s1_lock_hits,
            "s1_train_c1_lock": s1_cfg,
            "enable_global_hungarian_uniqueness": bool(rman.get("enable_global_hungarian_uniqueness", False)),
            "components": v3_info.get("components", {}),
            "elapsed_sec": v3_info.get("elapsed_sec", 0.0),
            "lightgbm_version": getattr(lgb, "__version__", "unknown"),
            "xgboost_version": getattr(xgb, "__version__", "unknown"),
            "ranker_error": None,
        })
        return v3_scores.astype(np.float64), info

    # Mode V2: Official `ver30_v2_ranker_manifest_v2` Champions (`sub2_timstof_s1lock` / `sub3_multiobj_ens`)
    if rman.get("manifest_version") == "ver30_v2_ranker_manifest_v2" or (
        isinstance(rman.get("components"), list) and len(rman["components"]) > 0
    ):
        import lightgbm as lgb
        import xgboost as xgb
        from ver30_v2_ranker_runtime import (
            add_ver30_biomarg79_clean_features,
            add_ver30_biomarg100_features,
            score_ver30_v2_ranker_dir,
        )

        fnames_v2 = list(rman["feature_names"])
        assert len(fnames_v2) > 0, "ver30_v2 manifest missing feature_names!"
        # Hard-audit every component artifact path & enforce 0 missing / 0 NaN features BEFORE scoring!
        lgbm_cnt = et_cnt = xgb_cnt = listnet_cnt = ple_lr_cnt = ple_mlp_cnt = 0
        for comp in rman["components"]:
            ct = str(comp["type"])
            cn = str(comp["name"])
            if ct in ("lgbm_bin", "lgbm_listnet", "xgb_bin"):
                cfiles = list(comp.get("files", []))
                assert len(cfiles) > 0, f"Component {cn} has 0 files!"
                for fn in cfiles:
                    fp = rdir / fn
                    assert fp.is_file(), f"Missing v2 model artifact: {fp}"
                    assert_clean_path(fp, context=f"v2_{ct}")
                if ct == "lgbm_bin":
                    lgbm_cnt += len(cfiles)
                    if "_et" in cn.lower():
                        et_cnt += len(cfiles)
                elif ct == "lgbm_listnet":
                    listnet_cnt += len(cfiles)
                elif ct == "xgb_bin":
                    xgb_cnt += len(cfiles)
            elif ct in ("monople_logreg", "monople_mlp"):
                fp = rdir / comp["file"]
                assert fp.is_file(), f"Missing v2 NPZ artifact: {fp}"
                assert_clean_path(fp, context=f"v2_{ct}")
                with np.load(fp, allow_pickle=False) as z_chk:
                    nm_npz = int(z_chk["n_models"].item())
                if ct == "monople_logreg":
                    ple_lr_cnt += nm_npz
                else:
                    ple_mlp_cnt += nm_npz
            elif ct == "monotone_listnet":
                fp = rdir / comp["file"]
                assert fp.is_file(), f"Missing v2 monotone_listnet NPZ artifact: {fp}"
                assert_clean_path(fp, context=f"v2_{ct}")
                with np.load(fp, allow_pickle=False) as z_chk:
                    for rk in ("weights", "folds", "col_indices", "clip_val"):
                        assert rk in z_chk.files, f"monotone_listnet NPZ missing key {rk}"
                    w_chk = z_chk["weights"].astype(np.float64)
                    assert np.isfinite(w_chk).all() and (w_chk >= -1e-12).all(), "Non-monotone ListNet weights!"
                    listnet_cnt += int(len(z_chk["folds"]))
            else:
                raise ValueError(f"Unknown v2 component type: {ct}")

        df_chk = (
            add_ver30_biomarg79_clean_features(pool)
            if bool(rman.get("requires_biomarg79_clean_features", False))
            else add_ver30_biomarg100_features(pool)
        )
        _ = _extract_checked_X(df_chk, fnames_v2, str(rman.get("submission_target", "ver30_v2")))

        v2_scores, v2_info = score_ver30_v2_ranker_dir(pool, rdir)
        assert np.isfinite(v2_scores).all(), (
            f"FATAL: ver30_v2 ranker produced {int((~np.isfinite(v2_scores)).sum())} non-finite scores!"
        )

        s1_cfg = rman.get("s1_train_c1_lock", {})
        s1_lock_hits = 0
        if bool(s1_cfg.get("enabled", True)) and "train_c1_max_cos" in df_chk.columns and "train_c1_max_cos_m2" in df_chk.columns:
            tr_c = pd.to_numeric(df_chk["train_c1_max_cos"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            tr_m2 = pd.to_numeric(df_chk["train_c1_max_cos_m2"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            s1_lock_hits = int(
                ((tr_c >= float(s1_cfg.get("cos_thresh", 0.95))) & (tr_m2 >= float(s1_cfg.get("m2_thresh", 0.03)))).sum()
            )

        info.update({
            "manifest_version": rman.get("manifest_version", "ver30_v2_ranker_manifest_v2"),
            "submission_target": rman.get("submission_target"),
            "n_features": len(fnames_v2),
            "missing_features": 0,
            "nan_features": 0,
            "lgb_models": lgbm_cnt + listnet_cnt,
            "lgbm_models": lgbm_cnt,
            "et_models": et_cnt,
            "xgb_models": xgb_cnt,
            "listnet_models": listnet_cnt,
            "ple_logreg_models": ple_lr_cnt,
            "ple_mlp_models": ple_mlp_cnt,
            "ple_models": ple_lr_cnt + ple_mlp_cnt,
            "s1_lock_hits": s1_lock_hits,
            "s1_train_c1_lock": s1_cfg,
            "enable_global_hungarian_uniqueness": bool(rman.get("enable_global_hungarian_uniqueness", False)),
            "components": v2_info.get("components", {}),
            "elapsed_sec": v2_info.get("elapsed_sec", 0.0),
            "lightgbm_version": getattr(lgb, "__version__", "unknown"),
            "xgboost_version": getattr(xgb, "__version__", "unknown"),
            "ranker_error": None,
        })
        return v2_scores.astype(np.float64), info

    def _score_lgb_list(paths_l: list[Path]) -> tuple[np.ndarray, int]:
        import lightgbm as lgb

        preds = np.zeros(len(pool), dtype=np.float64)
        nf = 0
        for mp in paths_l:
            assert_clean_path(mp, context="lgbm_ranker_model")
            bst = lgb.Booster(model_file=str(mp))
            fnames = bst.feature_name()
            if nf == 0:
                nf = len(fnames)
            X_mat = _extract_checked_X(pool, fnames, mp.name)
            preds += bst.predict(X_mat)
        return preds / float(len(paths_l)), nf

    def _score_xgb_list(paths_x: list[Path]) -> tuple[np.ndarray, int]:
        import xgboost as xgb

        preds_x = np.zeros(len(pool), dtype=np.float64)
        nf = 0
        for xp in paths_x:
            assert_clean_path(xp, context="xgb_ranker_model")
            bst_x = xgb.Booster()
            bst_x.load_model(str(xp))
            fnames = bst_x.feature_names or default_fnames
            assert fnames, f"XGBoost booster {xp.name} missing feature_names!"
            if nf == 0:
                nf = len(fnames)
            X_mat = _extract_checked_X(pool, fnames, xp.name)
            preds_x += bst_x.predict(xgb.DMatrix(X_mat, feature_names=fnames))
        return preds_x / float(len(paths_x)), nf

    # Mode A: Explicit Multi-Family / Multi-Objective Manifest (`model_families` list!)
    if isinstance(rman.get("model_families"), list) and len(rman["model_families"]) > 0:
        bl = np.zeros(len(pool), dtype=np.float64)
        tot_w = 0.0
        fam_summary: dict[str, Any] = {}
        max_nf = 0
        for fam in rman["model_families"]:
            fname = str(fam.get("name", fam.get("type", "fam")))
            ftype = str(fam.get("type", "lgbm")).lower()
            fw = float(fam.get("weight", 1.0))
            if fw <= 0.0:
                continue
            fmode = str(fam.get("transform", rman.get("ensemble_mode", "zscore")))
            fpaths = [rdir / rel for rel in fam.get("models", fam.get("paths", [])) if (rdir / rel).is_file()]
            assert fpaths, f"Manifest family '{fname}' ({ftype}) resolved 0 model files in {rdir}!"
            if ftype in ("lgbm", "lgb", "lgbm_listnet", "lgbm_bin"):
                raw_s, nf = _score_lgb_list(fpaths)
                info["lgb_models"] += len(fpaths)
            elif ftype in ("xgb", "xgboost", "xgb_listnet"):
                raw_s, nf = _score_xgb_list(fpaths)
                info["xgb_models"] += len(fpaths)
            elif ftype in ("mono_mlp", "mlp"):
                acc = np.zeros(len(pool), dtype=np.float64); nf = 0
                for mp in fpaths:
                    s_i, nf_i = _score_mono_mlp_file(pool, mp, default_fnames)
                    acc += s_i; nf = max(nf, nf_i)
                raw_s = acc / float(len(fpaths))
                info["mlp_models"] += len(fpaths)
            elif ftype in ("mono_ple", "ple", "ple_gam"):
                acc = np.zeros(len(pool), dtype=np.float64); nf = 0
                for mp in fpaths:
                    s_i, nf_i = _score_mono_ple_file(pool, mp, default_fnames)
                    acc += s_i; nf = max(nf, nf_i)
                raw_s = acc / float(len(fpaths))
                info["ple_models"] += len(fpaths)
            elif ftype in ("mono_linear", "logreg", "linear"):
                acc = np.zeros(len(pool), dtype=np.float64); nf = 0
                for mp in fpaths:
                    s_i, nf_i = _score_mono_linear_file(pool, mp, default_fnames)
                    acc += s_i; nf = max(nf, nf_i)
                raw_s = acc / float(len(fpaths))
                info["linear_models"] += len(fpaths)
            else:
                raise ValueError(f"Unsupported monotone family type '{ftype}' in manifest!")
            max_nf = max(max_nf, nf)
            bl += fw * _transform_family_scores(mids_arr, raw_s, fmode)
            tot_w += fw
            fam_summary[fname] = {"type": ftype, "n_models": len(fpaths), "weight": fw, "n_features": nf, "transform": fmode}
        w_zf = float(rman.get("zero_fit_blend_weight", 0.0))
        if w_zf > 0.0:
            bl += w_zf * _zscore_per_mol(mids_arr, zf_sc)
            tot_w += w_zf
        s1_out = bl / max(tot_w, 1e-6)
        info["families"] = fam_summary
        info["n_features"] = max_nf
        info["missing_features"] = 0
        info["nan_features"] = 0

        # Optional Stage-2 Nested-OOF Listwise Refiner (`stage2_refiner_models`!)
        s2_rels = rman.get("stage2_refiner_models", [])
        s2_paths = [rdir / rel for rel in s2_rels if (rdir / rel).is_file()]
        if s2_paths:
            from ver30_margin_features import add_stage1_listwise_context_inplace

            add_stage1_listwise_context_inplace(pool, s1_out, formulas_by_smi=formulas_by_smi)
            s2_raw, s2_nf = _score_lgb_list(s2_paths)
            w_s2 = float(rman.get("stage2_blend_weight", 1.0))
            info["stage2_models"] = len(s2_paths)
            info["stage2_n_features"] = s2_nf
            if w_s2 >= 0.999:
                s1_out = s2_raw
            else:
                s1_out = (1.0 - w_s2) * _zscore_per_mol(mids_arr, s1_out, clip=20.0) + w_s2 * _zscore_per_mol(mids_arr, s2_raw, clip=20.0)

        if bool(cfg.get("enable_s1_lib_lock", False)):
            from ver30_margin_features import apply_high_conf_s1_lib_lock

            s1_out, n_lck = apply_high_conf_s1_lib_lock(
                pool, s1_out,
                cos_min=float(cfg.get("s1_lock_cos_min", 0.90)),
                margin_min=float(cfg.get("s1_lock_margin_min", 0.15)),
            )
            info["s1_lib_locked_rows"] = n_lck
        return s1_out, info

    # Mode B: Standard Flat Manifest (`lgbm_models` + optional `xgb_models` / `mono_mlp_models` / `mono_ple_models` / `mono_linear_models`)
    lgb_paths: list[Path] = []
    xgb_paths: list[Path] = []
    mlp_paths: list[Path] = []
    ple_paths: list[Path] = []
    lin_paths: list[Path] = []
    w_lgb = float(rman.get("lgbm_blend_weight", cfg.get("lgbm_blend_weight", 0.70)))
    w_xgb = float(rman.get("xgb_blend_weight", cfg.get("xgb_blend_weight", 0.0)))
    w_mlp = float(rman.get("mono_mlp_blend_weight", 0.0))
    w_ple = float(rman.get("mono_ple_blend_weight", 0.0))
    w_lin = float(rman.get("mono_linear_blend_weight", 0.0))
    w_zf = float(rman.get("zero_fit_blend_weight", cfg.get("zero_fit_blend_weight", 0.30)))

    if rdir.is_dir():
        for rel in rman.get("lgbm_models", []):
            p = rdir / rel
            if p.is_file():
                lgb_paths.append(p)
        for rel in rman.get("xgb_models", []):
            p = rdir / rel
            if p.is_file():
                xgb_paths.append(p)
        for rel in rman.get("mono_mlp_models", []):
            p = rdir / rel
            if p.is_file():
                mlp_paths.append(p)
        for rel in rman.get("mono_ple_models", []):
            p = rdir / rel
            if p.is_file():
                ple_paths.append(p)
        for rel in rman.get("mono_linear_models", []):
            p = rdir / rel
            if p.is_file():
                lin_paths.append(p)
        if not lgb_paths and not rman.get("lgbm_models"):
            lgb_paths = sorted(rdir.glob("*.txt"))
        if not xgb_paths and not rman.get("xgb_models"):
            xgb_paths = sorted(rdir.glob("*.ubj"))

    for cp in cfg.get("lgbm_model_paths", []):
        p = Path(cp)
        if p.is_file() and p not in lgb_paths:
            lgb_paths.append(p)

    if not (lgb_paths or xgb_paths or mlp_paths or ple_paths or lin_paths):
        return zf_sc, info

    bl = np.zeros(len(pool), dtype=np.float64)
    tot_w = 0.0
    max_nf = 0
    has_multi = bool(xgb_paths or mlp_paths or ple_paths or lin_paths)

    if lgb_paths:
        lgb_sc, nf = _score_lgb_list(lgb_paths)
        max_nf = max(max_nf, nf)
        info["lgb_models"] = len(lgb_paths)
        info["n_features"] = max_nf
        info["missing_features"] = 0
        info["nan_features"] = 0
        # Exact `D8-Sub1` bit-identical path: pure LGBM with w_zf<=0 returns raw probabilities directly (NO tie-crush)!
        if w_zf <= 0.0 and not has_multi:
            if bool(cfg.get("enable_s1_lib_lock", False)):
                from ver30_margin_features import apply_high_conf_s1_lib_lock

                lgb_sc, n_lck = apply_high_conf_s1_lib_lock(
                    pool, lgb_sc,
                    cos_min=float(cfg.get("s1_lock_cos_min", 0.90)),
                    margin_min=float(cfg.get("s1_lock_margin_min", 0.15)),
                )
                info["s1_lib_locked_rows"] = n_lck
            return lgb_sc, info
        bl += w_lgb * _transform_family_scores(mids_arr, lgb_sc, "logit_z")
        tot_w += w_lgb

    if xgb_paths:
        xgb_sc, nf = _score_xgb_list(xgb_paths)
        max_nf = max(max_nf, nf)
        wx = w_xgb if w_xgb > 0 else 0.30
        info["xgb_models"] = len(xgb_paths)
        bl += wx * _transform_family_scores(mids_arr, xgb_sc, "logit_z")
        tot_w += wx

    if mlp_paths:
        acc = np.zeros(len(pool), dtype=np.float64)
        for mp in mlp_paths:
            s_i, nf = _score_mono_mlp_file(pool, mp, default_fnames)
            acc += s_i; max_nf = max(max_nf, nf)
        wm = w_mlp if w_mlp > 0 else 0.20
        info["mlp_models"] = len(mlp_paths)
        bl += wm * _transform_family_scores(mids_arr, acc / float(len(mlp_paths)), "zscore")
        tot_w += wm

    if ple_paths:
        acc = np.zeros(len(pool), dtype=np.float64)
        for mp in ple_paths:
            s_i, nf = _score_mono_ple_file(pool, mp, default_fnames)
            acc += s_i; max_nf = max(max_nf, nf)
        wp = w_ple if w_ple > 0 else 0.20
        info["ple_models"] = len(ple_paths)
        bl += wp * _transform_family_scores(mids_arr, acc / float(len(ple_paths)), "zscore")
        tot_w += wp

    if lin_paths:
        acc = np.zeros(len(pool), dtype=np.float64)
        for mp in lin_paths:
            s_i, nf = _score_mono_linear_file(pool, mp, default_fnames)
            acc += s_i; max_nf = max(max_nf, nf)
        wl = w_lin if w_lin > 0 else 0.15
        info["linear_models"] = len(lin_paths)
        bl += wl * _transform_family_scores(mids_arr, acc / float(len(lin_paths)), "zscore")
        tot_w += wl

    if w_zf > 0:
        bl += w_zf * _zscore_per_mol(mids_arr, zf_sc)
        tot_w += w_zf

    info["n_features"] = max_nf
    info["missing_features"] = 0
    info["nan_features"] = 0
    out_sc = bl / max(tot_w, 1e-6)
    if bool(cfg.get("enable_s1_lib_lock", False)):
        from ver30_margin_features import apply_high_conf_s1_lib_lock

        out_sc, n_lck = apply_high_conf_s1_lib_lock(
            pool, out_sc,
            cos_min=float(cfg.get("s1_lock_cos_min", 0.90)),
            margin_min=float(cfg.get("s1_lock_margin_min", 0.15)),
        )
        info["s1_lib_locked_rows"] = n_lck
    return out_sc, info


def write_and_audit_submission(
    mids: Sequence[str],
    ranked_rows_by_mid: Mapping[str, list[tuple[str, str]]],
    out_csv: Path,
    *,
    scored_mids: set[str] | None = None,
    sample_sub_path: Path | None = None,
    fallback_smiles_pool: Sequence[str] = (
        "CC(=O)O", "CCO", "c1ccccc1O", "O=C(O)c1ccccc1", "OCc1ccccc1",
        "CCC(=O)O", "CCCC(=O)O", "CC(=O)Oc1ccccc1C(=O)O", "c1ccc(O)cc1O", "COc1ccccc1",
        "CC(C)CC(=O)O", "O=C(O)CC(=O)O", "O=C(O)CCC(=O)O", "NCC(=O)O", "CC(N)C(=O)O",
        "O=C(O)c1ccc(O)cc1", "COc1ccc(O)cc1", "CC(=O)c1ccccc1", "Oc1ccc2ccccc2c1", "c1ccc2[nH]ccc2c1",
        "O=C(O)C=Cc1ccccc1", "O=C(O)c1cc(O)c(O)c(O)c1", "COc1cc(C=O)ccc1O", "CC(C)=CCC/C(C)=C/CO", "O=C1OC(=O)c2ccccc21",
        "c1ccc2ncccc2c1", "O=C(O)C(O)C(O)C(=O)O", "Cc1ccccc1O", "CC(=O)Nc1ccc(O)cc1",
    ),
) -> dict[str, Any]:
    """Write exact official CASMI26 Kaggle format (`1` row/mol, `25` `;`-joined unique valid SMILES) + zero-trust audit!"""
    rows: list[tuple[str, str]] = []
    n_fallback_mols = 0
    n_scored_fallback_mols = 0
    for m in mids:
        picked: list[str] = []
        seen_vk: set[str] = set()
        seen_cs: set[str] = set()
        for vk, smi in ranked_rows_by_mid.get(m, []):
            cs = _canon_smiles(smi)
            if not cs or (";" in cs) or ("," in cs) or any(ch.isspace() for ch in cs):
                continue
            key = vk or cs
            if key in seen_vk or cs in seen_cs:
                continue
            seen_vk.add(key)
            seen_cs.add(cs)
            picked.append(cs)
            if len(picked) >= 25:
                break
        if len(picked) < 25:
            n_fallback_mols += 1
            if scored_mids is None or m in scored_mids:
                n_scored_fallback_mols += 1
            for fs in fallback_smiles_pool:
                cs = _canon_smiles(fs)
                if cs and (";" not in cs) and ("," not in cs) and (not any(ch.isspace() for ch in cs)) and (cs not in seen_cs):
                    seen_cs.add(cs)
                    picked.append(cs)
                    if len(picked) >= 25:
                        break
        assert len(picked) == 25, f"Molecule {m} has {len(picked)} != 25 predictions!"
        rows.append((str(m), ";".join(picked)))

    sub_df = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_csv, index=False)

    chk = pd.read_csv(out_csv)
    assert list(chk.columns) == ["molecule_id", "smiles"], f"Bad columns: {list(chk.columns)}"
    assert len(chk) == len(mids), f"Row count mismatch (must be 1 row/mol): {len(chk)} vs {len(mids)}"
    assert chk["molecule_id"].notna().all() and chk["smiles"].notna().all(), "NaN in submission!"
    assert chk["molecule_id"].nunique() == len(chk), "Duplicate molecule_id rows in submission!"
    assert chk["molecule_id"].astype(str).tolist() == [str(m) for m in mids], "molecule_id order mismatch!"

    sample_aligned = False
    if sample_sub_path is not None and sample_sub_path.is_file():
        ss_df = pd.read_csv(sample_sub_path)
        assert chk["molecule_id"].astype(str).tolist() == ss_df["molecule_id"].astype(str).tolist(), (
            "molecule_id order does not match sample_submission.csv!"
        )
        sample_aligned = True

    n_invalid_smi = 0
    n_dup_within = 0
    n_bad_len = 0
    n_bad_char = 0
    for s_row in chk["smiles"].astype(str).tolist():
        if not s_row.strip():
            n_bad_len += 1
            continue
        toks = s_row.split(";")
        if len(toks) != 25:
            n_bad_len += 1
        if len(set(toks)) != len(toks):
            n_dup_within += (len(toks) - len(set(toks)))
        for t in toks:
            if (not t) or ("," in t) or any(ch.isspace() for ch in t):
                n_bad_char += 1
            if Chem.MolFromSmiles(t) is None:
                n_invalid_smi += 1
    assert n_bad_len == 0, f"Rows with != 25 semicolon-separated SMILES: {n_bad_len}!"
    assert n_bad_char == 0, f"Tokens with whitespace/comma/empty: {n_bad_char}!"
    assert n_invalid_smi == 0, f"Invalid SMILES in submission: {n_invalid_smi}!"
    assert n_dup_within == 0, f"Duplicate SMILES within molecule row: {n_dup_within}!"

    return {
        "out_csv": str(out_csv),
        "format": "wide_semicolon_25",
        "n_mols": len(mids),
        "n_rows": len(chk),
        "n_total_smiles": len(chk) * 25,
        "sample_sub_aligned": sample_aligned,
        "n_invalid_smiles": n_invalid_smi,
        "n_duplicate_within_mol": n_dup_within,
        "n_fallback_padded_mols": n_fallback_mols,
        "n_scored_fallback_mols": n_scored_fallback_mols,
        "audit_pass": bool(n_scored_fallback_mols == 0),
    }


# =============================================================================
# Main Pure-MIT `VER30` Orchestrator
# =============================================================================
def run_ver30_clean_inference(
    test_parquet: Path,
    out_csv: Path,
    *,
    config_path: Path = _THIS_DIR / "ver30_ranker_config.json",
    ranker_dir: Path | None = None,
    device: str = "cuda",
    mock_gpu: bool = False,
    workers: int = 4,
    max_mols: int | None = None,
    visible_commit_cap: int | None = None,
    hard_deadline_hours: float = 8.2,
    save_pool_parquet: Path | None = None,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    deadline_ts = time.time() + hard_deadline_hours * 3600.0
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    # Merge authoritative overrides from `ranker_artifacts/ver30_ranker_manifest.json` if present!
    _rdir_chk = ranker_dir if (ranker_dir is not None and ranker_dir.is_dir()) else (_THIS_DIR / "ranker_artifacts")
    _rman_p = _rdir_chk / "ver30_ranker_manifest.json"
    if _rman_p.is_file():
        _rman = json.loads(_rman_p.read_text(encoding="utf-8"))
        for _k in (
            "enable_stage_c_sim", "stage_c_heavy_phys_top_k", "stage_c_run_glacier", "stage_c_run_iceberg",
            "enable_glacier_top16", "enable_iceberg_atlas", "enable_magma_e2a", "enable_denovo_v4",
            "enable_global_hungarian_uniqueness", "enable_s1_lib_lock", "s1_lock_cos_min", "s1_lock_margin_min",
            "enable_v2_margin_features", "lgbm_blend_weight", "xgb_blend_weight", "zero_fit_blend_weight",
        ):
            if _k in _rman:
                cfg[_k] = _rman[_k]

    from clean_extlib_crossadduct import CleanExtLibConfig, CleanExtLibCrossAdduct
    from clean_pubchem_recall_v2 import CleanPubChemRecallConfig, CleanPubChemRecallV2, fuse_clean_fp_logits
    from clean_transductive_v2 import (
        NP_BIO_DELTAS_23,
        CleanAPrior411k,
        OmniAdductN1c,
        TrainSpectralDL1,
        compute_dual_mode_sync_features,
        compute_ps_all_and_transductive_features,
        solve_global_hungarian_uniqueness,
        solve_uniq11_soft_logodds,
    )
    from ver30_c3_analog_v2 import (
        FullWindowVirtualNPScanner,
        NonLocalTransacylAnd2StepEngine,
        SuperchargedStage4EWrapper,
    )
    from casmi_v2.formula_cf import score_candidate_formulas
    from casmi_v2.kaggle_infer_v4 import _featurize_fp10226_subset_batch

    # Stage 0: Compliance & Path Audit
    paths = resolve_ver30_paths()
    model_assets = discover_ver30_clean_models(
        paths["model_roots"],
        glacier_repo_dir=paths["glacier_repo"],
        iceberg_repo_dir=paths["iceberg_repo"],
        frigid_src_dir=paths["frigid_src"],
        ice_py_site=paths["ice_py_site"],
    )
    print("=" * 100, flush=True)
    print(f"[VER30 PURE-MIT CLEAN-ROOM INFERENCE] RDKit={rdkit.__version__} | on_kaggle={paths['on_kaggle']} | device={device} | mock_gpu={mock_gpu}", flush=True)
    print("  0 NIST | 0 FPNet-v10 | 0 FPNet-v9-PeakTF | 0 e180_solo | 0 Public-0.509/0.512 Fork | 0 Base64", flush=True)
    print(f"  Data Mounts: pubchem={paths['pubchem_dir'] is not None} | tier1={paths['tier1_pq'].name if paths['tier1_pq'] else None} | extlib={paths['extlib_npz'] is not None} | speclib={paths['speclib_dir'] is not None} | vnp={paths['vnp_dir'] is not None}", flush=True)
    print(f"  Discovered 411k Clean Models: {model_assets.summary()}", flush=True)
    print("=" * 100, flush=True)

    # Stage 1: Load Spectra + Align Exact `sample_submission.csv` Order + `enveda_physics_v1` + Self-Calibrating PPM!
    t1 = time.perf_counter()
    te_df, all_test_mids, raw_specs_all, model_specs_all = load_test_spectra(test_parquet, max_mols=max_mols)
    sample_sub_p = test_parquet.parent / "sample_submission.csv"
    sample_sub_active: Path | None = None
    if sample_sub_p.is_file() and max_mols is None:
        ss_mids = pd.read_csv(sample_sub_p)["molecule_id"].astype(str).tolist()
        if set(ss_mids) == set(all_test_mids):
            all_test_mids = ss_mids
            sample_sub_active = sample_sub_p
            print(f"[Stage 1] Aligned exact molecule_id order to {sample_sub_p.name} ({len(all_test_mids)} mols)", flush=True)
        else:
            raise AssertionError(
                f"sample_submission.csv molecule_id set ({len(ss_mids)}) != test.parquet ({len(all_test_mids)})!"
            )
    is_rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    if visible_commit_cap is not None and visible_commit_cap > 0 and (not is_rerun) and len(all_test_mids) > visible_commit_cap:
        # Visible commit fast-verification mode: run 100% REAL VER30 pipeline on first `visible_commit_cap` mols
        # (emitting full valid 25-row predictions for ALL `all_test_mids`); hidden rerun scores 100.0% of all mols!
        mids = list(all_test_mids[:visible_commit_cap])
        raw_specs = {m: raw_specs_all[m] for m in mids}
        model_specs = {m: model_specs_all[m] for m in mids}
        te_df_eval = te_df[te_df["molecule_id"].astype(str).isin(set(mids))].copy()
        print(
            f"[Stage 1] Loaded {len(all_test_mids)} visible test molecules ({len(te_df)} spectra) | "
            f"IS_RERUN={is_rerun} -> scoring first {len(mids)} mols ({len(te_df_eval)} spectra) end-to-end!",
            flush=True,
        )
    else:
        mids = list(all_test_mids)
        raw_specs = raw_specs_all
        model_specs = model_specs_all
        te_df_eval = te_df
        print(
            f"[Stage 1] Loaded {len(mids)} test molecules ({len(te_df)} spectra) from {test_parquet.name} (IS_RERUN={is_rerun})",
            flush=True,
        )

    # Explicit isolated D8-vs-Day9 runtime flags (ALL default to exact archived D8-Sub2 0.477 PB!)
    bio_prior_mode = str(cfg.get("bio_prior_mode", "d8_legacy")).strip().lower()
    t1_top_k_cfg = int(cfg.get("stage3_tier1_top_k", 75))
    extlib_dedup_main = bool(cfg.get("extlib_dedup_multi_v13", False))
    enable_ppm_selfcal = bool(cfg.get("enable_ppm_selfcal", False))
    enable_fix_cd_parity = bool(cfg.get("enable_fix_cd_parity", False))
    enable_fix_b_postcap_z = bool(cfg.get("enable_fix_b_postcap_z", False))
    secondary_extlib_lock_mode = str(cfg.get("secondary_extlib_lock_mode", "off")).strip().lower()

    # Configure exact archived D8-Sub2 adduct/offset tables vs extended Day-9 tables
    if hasattr(epv1, "set_d8_legacy_adduct_mode"):
        epv1.set_d8_legacy_adduct_mode(not enable_ppm_selfcal)
    else:
        epv1.TIMSTOF_PPM_OFFSET_POS = 2.200
        epv1.TIMSTOF_PPM_OFFSET_NEG = 0.740

    qp_init = {m: epv1.extract_query_physics(m, raw_specs[m]) for m in mids}
    ext_cfg = CleanExtLibConfig(nm_ppm=14.0, max_hits_per_mol=20)
    extlib_eng: CleanExtLibCrossAdduct | None = None
    dl1_eng: TrainSpectralDL1 | None = None
    anchor_masses: dict[str, float] = {}
    ppm_offsets: dict[tuple[Any, Any], float] = {}
    ppm_applied_by_adduct: dict[str, float] = {}
    extlib_n_raw = extlib_n_dedup_dropped = extlib_n_clean = 0
    if paths["extlib_npz"] is not None:
        extlib_eng = CleanExtLibCrossAdduct(
            paths["extlib_npz"],
            exclude_enveda180_source=True,
            build_analog_inv_index=True,
            dedup_multi_v13=extlib_dedup_main,
        )
        extlib_n_raw = int(getattr(extlib_eng, "extlib_n_raw", 0))
        extlib_n_dedup_dropped = int(getattr(extlib_eng, "extlib_n_dedup_dropped", 0))
        extlib_n_clean = int(getattr(extlib_eng, "extlib_n_clean", 0))

    if enable_ppm_selfcal:
        dl1_eng = TrainSpectralDL1(paths["speclib_dir"], train_only=True) if paths["speclib_dir"] is not None else None
        if extlib_eng is not None:
            for m in mids:
                eh = extlib_eng.query_molecule(raw_specs[m], qp_init[m].nm_cal, cfg=ext_cfg).get("hits", [])
                if (
                    eh
                    and int(eh[0].get("extlib_is_cross", 1)) == 0
                    and float(eh[0].get("extlib_cos", 0.0)) >= 0.85
                    and int(eh[0].get("extlib_n_peaks", 0)) >= 6
                    and int(eh[0].get("extlib_n_heavy", 0)) >= 4
                ):
                    ma = Chem.MolFromSmiles(str(eh[0].get("smiles", "")))
                    if ma is not None:
                        anchor_masses[m] = float(Descriptors.ExactMolWt(ma))
        if dl1_eng is not None:
            for m in mids:
                if m in anchor_masses:
                    continue
                tc_init = dl1_eng.query_same_mass(raw_specs[m], qp_init[m].nm_cal, nm_ppm=14.0, min_cos=0.90)
                if tc_init:
                    top_tc_i = max(tc_init.values(), key=lambda x: float(x.get("train_c1_cos", 0.0)))
                    if float(top_tc_i.get("train_c1_cos", 0.0)) >= 0.90:
                        ma = Chem.MolFromSmiles(str(top_tc_i.get("smiles", "")))
                        if ma is not None:
                            anchor_masses[m] = float(Descriptors.ExactMolWt(ma))

        # P5 Bugfix #1: `calibrate_batch_ppm_offsets` returns `(pmode, adduct)` keys (NOT instrument_type)!
        ppm_offsets = epv1.calibrate_batch_ppm_offsets(te_df_eval, anchor_exact_masses=anchor_masses or None, min_anchors=8)
        has_timstof_batch = any(qp.is_timstof for qp in qp_init.values())
        if has_timstof_batch and ppm_offsets:
            pos_fallback_vals: list[float] = []
            neg_fallback_vals: list[float] = []
            for (pmode, padduct), off_v in ppm_offsets.items():
                clamped = float(np.clip(float(off_v), -8.0, 8.0))
                ad_str = str(padduct).strip()
                if ad_str:
                    epv1.TIMSTOF_PPM_OFFSET_BY_ADDUCT[ad_str] = clamped
                    ppm_applied_by_adduct[ad_str] = round(clamped, 3)
                if ad_str == "[M+H]+":
                    epv1.TIMSTOF_PPM_OFFSET_POS = clamped
                elif ad_str == "[M-H]-":
                    epv1.TIMSTOF_PPM_OFFSET_NEG = clamped
                elif int(pmode) > 0:
                    pos_fallback_vals.append(clamped)
                elif int(pmode) < 0:
                    neg_fallback_vals.append(clamped)
            if "[M+H]+" not in ppm_applied_by_adduct and pos_fallback_vals:
                epv1.TIMSTOF_PPM_OFFSET_POS = float(np.median(pos_fallback_vals))
            if "[M-H]-" not in ppm_applied_by_adduct and neg_fallback_vals:
                epv1.TIMSTOF_PPM_OFFSET_NEG = float(np.median(neg_fallback_vals))
        qp_by_mid = {m: epv1.extract_query_physics(m, raw_specs[m]) for m in mids}
    else:
        # Exact archived D8-Sub2 (0.477 PB) behavior: keep enveda-180 baseline timsTOF offsets unchanged!
        qp_by_mid = qp_init

    ppm_applied_pos = round(float(epv1.TIMSTOF_PPM_OFFSET_POS), 3)
    ppm_applied_neg = round(float(epv1.TIMSTOF_PPM_OFFSET_NEG), 3)
    nm_by_mid = {m: qp_by_mid[m].nm_cal for m in mids}
    t_s1 = time.perf_counter() - t1
    print(
        f"  Stage 1 done in {t_s1:.2f}s | flags(bio={bio_prior_mode},t1k={t1_top_k_cfg},dedup={int(extlib_dedup_main)},"
        f"ppm={int(enable_ppm_selfcal)},fixCD={int(enable_fix_cd_parity)},fixB={int(enable_fix_b_postcap_z)},secLock={secondary_extlib_lock_mode}) "
        f"| extlib={extlib_n_raw}->{extlib_n_clean} (dropped={extlib_n_dedup_dropped}) "
        f"| ppm_anchors={len(anchor_masses)} | applied_pos={ppm_applied_pos} | applied_neg={ppm_applied_neg}",
        flush=True,
    )

    # Clean 7-of-11 hard provenance guard (drops 4 fp_bits.npy families + fp_bits.npy + open_fp_part_*.zst)
    clean_7of11_mode = bool(cfg.get("clean_7of11_mode", False))
    if clean_7of11_mode:
        model_assets.fpnet_v7_411k = []
        model_assets.fpnet_v8_multispec = []
        model_assets.dreams_v4_411k = []
        model_assets.speccand_v2 = []
        model_assets.denovo_v4_ckpt = None
        paths["fp_bits"] = None
        assert not (
            model_assets.fpnet_v7_411k or model_assets.fpnet_v8_multispec
            or model_assets.dreams_v4_411k or model_assets.speccand_v2
        ), "clean_7of11_mode refused: fp_bits neural family still present"

    # Stage 2: Stage-A Neural Spectrum Encoders (FPNet-v7-411k, FPNet-v8-MultiSpec, DreaMS-v4-411k, FormulaCF-411k)
    gpu_runner = Ver30GPUPluginRunner(
        model_assets, device=device, mock_gpu=mock_gpu, hard_deadline_ts=deadline_ts
    )
    if clean_7of11_mode:
        gpu_runner.telemetry["clean_7of11_mode"] = True
        gpu_runner.telemetry["clean_7of11_dropped_families"] = [
            "FPNet-v7-411k", "FPNet-v8-MultiSpec", "DreaMS-v4-411k", "SpecCandNet-v2",
        ]
    enc = gpu_runner.run_stage_a_encoders(mids, model_specs)
    fp7_map = enc["fp7_logits"]
    fp8_map = enc["fp8_logits"]
    dm4_map = enc["dreams_logits"]
    cf_map = enc["formula_cf_lp"]
    fused_fp_map: dict[str, np.ndarray] = {}
    for m in mids:
        banks: list[tuple[np.ndarray, float]] = [(fp7_map[m], 1.00)]
        if m in fp8_map:
            banks.append((fp8_map[m], 0.90))
        if m in dm4_map:
            banks.append((dm4_map[m], 1.05))
        z_comb, _ = fuse_clean_fp_logits(banks)
        fused_fp_map[m] = z_comb
    print(f"[Stage 2] Stage-A encoders done in {gpu_runner.telemetry['stage_timings_sec']['stage_a']:.2f}s | active={gpu_runner.telemetry['active_models']}", flush=True)

    # Stage 3: Core Candidate Recall (PubChem 105.88M + Tier-1 1.135M + ExtLibV2 + TrainDL1 + N1c)
    t3 = time.perf_counter()
    fp_bits_10226 = np.load(paths["fp_bits"]) if paths["fp_bits"] is not None else None
    t1_ret = (
        CleanTier1Retriever(
            paths["tier1_pq"],
            bio_prior_mode=bio_prior_mode,
            drop_train_only=bool(cfg.get("tier1_drop_train_only", False)),
        )
        if paths["tier1_pq"] is not None else None
    )
    pc_ret = (
        CleanPubChemRecallV2(paths["pubchem_dir"], fp_bits_10226=fp_bits_10226, cache_parts=8)
        if paths["pubchem_dir"] is not None else None
    )
    if clean_7of11_mode:
        assert fp_bits_10226 is None, "clean_7of11_mode refused: fp_bits_10226 loaded"
        if pc_ret is not None:
            assert getattr(pc_ret, "fp_free_mode", False), "clean_7of11_mode refused: PubChem FP index active"
        gpu_runner.telemetry["clean_7of11_pubchem_fp_free"] = bool(getattr(pc_ret, "fp_free_mode", True))
    pc_cfg = CleanPubChemRecallConfig(
        ppm=float(cfg.get("stage3_pubchem_ppm", 13.5)),
        top_k=int(cfg.get("stage3_pubchem_top_k", 85)),
        dark_quota=int(cfg.get("stage3_pubchem_dark_quota", 28)),
    )
    if dl1_eng is None and paths["speclib_dir"] is not None:
        dl1_eng = TrainSpectralDL1(paths["speclib_dir"], train_only=True)
    n1c_eng = OmniAdductN1c()
    n1c_net = n1c_eng.build_network(mids, raw_specs, qp_by_mid)

    core_by_mid: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in mids}
    spec_pars_by_mid: dict[str, list[dict[str, Any]]] = {m: [] for m in mids}
    tr_pars_by_mid: dict[str, list[dict[str, Any]]] = {m: [] for m in mids}
    ext_pars_by_mid: dict[str, list[dict[str, Any]]] = {m: [] for m in mids}
    ext_top_hit_by_mid: dict[str, dict[str, Any]] = {}
    init_anchor_by_mid: dict[str, tuple[str, float, float]] = {}
    t1_truncated_mols = 0

    # Zero-drift speedup: iterate molecules in ascending `nm_cal` order so PubChem reads sequentially!
    mids_mass_sorted = sorted(mids, key=lambda x: float(qp_by_mid[x].nm_cal))

    # Optional beam-guided DB-only recall pinning (strictly intersects existing PubChem/Tier-1 mass window;
    # NEVER inserts novel/non-DB structures into D9 candidate pool; no-op unless configured!)
    pin_ik_str_by_mid: dict[str, set[str]] = {}
    pin_ik_bytes_by_mid: dict[str, list[bytes]] = {}
    _pin_json = str(cfg.get("clean_7of11_pin_beams_json", "") or os.environ.get("CASMI_PIN_BEAMS_JSON", "")).strip()
    if _pin_json and Path(_pin_json).is_file():
        _pin_k = int(cfg.get("clean_7of11_pin_top_k", 24))
        _pj_obj = json.loads(Path(_pin_json).read_bytes())
        _pj_mols = _pj_obj.get("molecules", _pj_obj) if isinstance(_pj_obj, dict) else {}
        for _pm in mids:
            _row = _pj_mols.get(_pm)
            _smis = ((_row or {}).get("ranked_both") or [])[:_pin_k] if isinstance(_row, dict) else (list(_row)[:_pin_k] if isinstance(_row, list) else [])
            _ks: set[str] = set()
            for _s in _smis:
                _ml = Chem.MolFromSmiles(str(_s).strip()) if _s else None
                if _ml is not None:
                    try:
                        _ik = Chem.MolToInchiKey(_ml)[:14].upper()
                        if len(_ik) == 14:
                            _ks.add(_ik)
                    except Exception:
                        pass
            if _ks:
                pin_ik_str_by_mid[_pm] = _ks
                pin_ik_bytes_by_mid[_pm] = sorted(x.encode("ascii", "ignore") for x in _ks)
        print(f"  [Stage3 pin] loaded DB-intersection IK14 pins for {len(pin_ik_str_by_mid)}/{len(mids)} mols (top_k={_pin_k})", flush=True)

    # Clean Option A+ live Morgan-r2-4096 predictors (zero fp_bits.npy, zero open_fp_part_*.zst!)
    cfp_prob_map: dict[str, np.ndarray] = {}
    cfpv3_prob_map: dict[str, np.ndarray] = {}
    pkfp_prob_map: dict[str, np.ndarray] = {}
    mist_s3_by_mf: dict[tuple[str, str], np.ndarray] = {}
    if clean_7of11_mode and (not mock_gpu) and bool(cfg.get("clean_7of11_live_m4k_recall", True)):
        t_m4 = time.perf_counter()
        cfp_ckpts = list(paths.get("clean_fp4096_ckpts") or [])
        if not cfp_ckpts:
            seen_cp: set[str] = set()
            for r_d in list(paths.get("model_roots", [])) + [_THIS_DIR / "clean_fp4096"]:
                rp = Path(r_d)
                if not rp.is_dir():
                    continue
                for cp in sorted(rp.glob("**/clean_fp4096_fold*.pt")):
                    nm_l = cp.name.lower()
                    if any(b in nm_l for b in ("_last_", "deploy", "full")):
                        continue
                    key_c = str(cp.resolve())
                    if key_c not in seen_cp:
                        seen_cp.add(key_c)
                        cfp_ckpts.append(cp)
        if cfp_ckpts:
            from clean_fp4096_infer import predict_clean_fp4096_batch
            cfp_prob_map = predict_clean_fp4096_batch(cfp_ckpts, model_specs, nm_by_mid, mids_mass_sorted, device=device)
            gpu_runner.telemetry["active_models"].append(f"CleanFP-4096({len(cfp_ckpts)}f)")
            gpu_runner.telemetry["clean_fp4096_ckpts"] = [Path(p).name for p in cfp_ckpts]
        pkfp_ckpts = list(paths.get("clean_peakfp_ckpts") or [])
        if not pkfp_ckpts and bool(cfg.get("clean_peakfp_enabled", False)):
            seen_pk: set[str] = set()
            pk_tag = str(cfg.get("clean_peakfp_tag", "last")).lower()
            for r_d in list(paths.get("model_roots", [])) + [_THIS_DIR / "clean_peakfp"]:
                rp = Path(r_d)
                if not rp.is_dir():
                    continue
                for cp in sorted(rp.glob(f"**/clean_peakfp_fold*_{pk_tag}_*.pt")):
                    nm_l = cp.name.lower()
                    if any(b in nm_l for b in ("deploy", "full")):
                        continue
                    key_c = str(cp.resolve())
                    if key_c not in seen_pk:
                        seen_pk.add(key_c)
                        pkfp_ckpts.append(cp)
        if pkfp_ckpts:
            from clean_peakfp_infer import predict_clean_peakfp_batch, blend_cfp_and_peakfp_probs
            pk_temp = cfg.get("clean_peakfp_temp", None)
            pk_w = float(cfg.get("clean_peakfp_weight", 0.55))
            pkfp_prob_map = predict_clean_peakfp_batch(
                pkfp_ckpts, model_specs, nm_by_mid, mids_mass_sorted, device=device,
                logit_temp=(float(pk_temp) if pk_temp is not None else None),
            )
            gpu_runner.telemetry["active_models"].append(f"CleanPeakFP-v1({len(pkfp_ckpts)}f,w={pk_w:.2f})")
            gpu_runner.telemetry["clean_peakfp_ckpts"] = [Path(p).name for p in pkfp_ckpts]
            gpu_runner.telemetry["clean_peakfp_weight"] = pk_w
            if cfp_prob_map:
                cfpv3_prob_map = dict(cfp_prob_map)
                cfp_prob_map = blend_cfp_and_peakfp_probs(cfpv3_prob_map, pkfp_prob_map, w_pkfp=pk_w)
            else:
                cfp_prob_map = dict(pkfp_prob_map)
        s3_mist_topf = int(cfg.get("clean_7of11_s3_mist_topf", 5))
        if pc_ret is not None and model_assets.mist_timstof and s3_mist_topf > 0:
            s3_forms: dict[str, list[str]] = {}
            for m_i in mids_mass_sorted:
                if not any(int(sp.get("mode", 1)) > 0 for sp in model_specs.get(m_i, ())):
                    continue
                qp_i = qp_by_mid[m_i]
                cf_i = (lambda forms, mass_v, lp=cf_map[m_i]: np.asarray(score_candidate_formulas(lp, forms, mass_v)["physics_ll"], dtype=np.float64)) if len(cf_map[m_i]) == 351 else None
                fms_i = pc_ret.top_formulas_fp_free(qp_i.nm_cal, qp_i, pc_cfg, formula_cf_fn=cf_i, top_f=s3_mist_topf)
                if fms_i:
                    s3_forms[m_i] = fms_i
            if s3_forms:
                mist_s3_by_mf = gpu_runner.predict_mist_formula_fps(model_specs, s3_forms)
        gpu_runner.telemetry["stage_timings_sec"]["stage3_m4k_pred"] = round(time.perf_counter() - t_m4, 2)
        print(
            f"  [Clean Option A+] Live M4096 predictors ready in {time.perf_counter()-t_m4:.2f}s | "
            f"cfp={len(cfp_prob_map)} mols ({len(cfp_ckpts)}f) | mist_s3={len(mist_s3_by_mf)} (mol,form) pairs",
            flush=True,
        )

    # Opt-in Pure-Bayes 6,311-bit families (CleanPeakFP-PB-v1, CleanFPNet-PB-v2, CleanDreaMS-v1):
    # Stage-3 uses `pb_ens[m][:4096]` inside the SAME GetOnBits() loop (zero extra RDKit!) and Stage-5f scores all 6,311 bits!
    pb_per_fam: dict[str, dict[str, np.ndarray]] = {}
    pb_ens_map: dict[str, np.ndarray] = {}
    pb_info: dict[str, Any] = {}
    pb_s3_w = float(cfg.get("clean_pb6311_s3_w_pb", 0.70))
    if clean_7of11_mode and (not mock_gpu) and bool(cfg.get("clean_pb6311_enabled", False)):
        t_pb = time.perf_counter()
        from clean_pb6311_infer import discover_pb6311_dir, predict_pb6311_families_batch
        import ver30_common as _vc_pb

        _pb_tag = str(cfg.get("clean_pb6311_tag", "best"))
        _pb_fold = cfg.get("clean_pb6311_fold_only", None)
        _pb_fold = int(_pb_fold) if _pb_fold is not None else None
        _pb_roots = list(paths.get("model_roots", []))
        _pk_d = discover_pb6311_dir("pkpb", cfg.get("clean_pb6311_pkpb_dir"), tag=_pb_tag, extra_roots=_pb_roots) if bool(cfg.get("clean_pb6311_use_pkpb", True)) else None
        _fp_d = discover_pb6311_dir("fpnet_pb2", cfg.get("clean_pb6311_fpnet_pb2_dir"), tag=_pb_tag, extra_roots=_pb_roots) if bool(cfg.get("clean_pb6311_use_fpnet_pb2", True)) else None
        _dr_d = discover_pb6311_dir("dreams", cfg.get("clean_pb6311_dreams_dir"), tag=_pb_tag, extra_roots=_pb_roots) if bool(cfg.get("clean_pb6311_use_dreams", True)) else None
        import torch as _torch_pb
        _pb_dev = _torch_pb.device(device if (str(device) != "cuda" or _torch_pb.cuda.is_available()) else "cpu")
        pb_per_fam, pb_ens_map, pb_info = predict_pb6311_families_batch(
            raw_specs,
            mids_mass_sorted,
            _vc_pb,
            _pb_dev,
            pkpb_dir=_pk_d,
            fpnet_pb2_dir=_fp_d,
            dreams_dir=_dr_d,
            tag=_pb_tag,
            fold_only=_pb_fold,
            weights=cfg.get("clean_pb6311_weights"),
            batch_size=int(cfg.get("clean_pb6311_batch_size", 64)),
        )
        if bool(cfg.get("clean_pb6311_require_5f", False)):
            for _fn, _fi in pb_info.items():
                assert int(_fi["n_models"]) == 5, f"Expected 5 folds for PB family {_fn}, got {_fi['folds']}"
        assert pb_ens_map, f"clean_pb6311_enabled=True but 0 Pure-Bayes families loaded! dirs={(_pk_d, _fp_d, _dr_d)}"
        _pb_wall = round(time.perf_counter() - t_pb, 2)
        gpu_runner.telemetry["pb6311_info"] = pb_info
        gpu_runner.telemetry["pb6311_s3_w_pb"] = pb_s3_w
        gpu_runner.telemetry["stage_timings_sec"]["stage3_pb6311_pred"] = _pb_wall
        for _fn, _fi in pb_info.items():
            gpu_runner.telemetry["active_models"].append(f"PB6311-{_fn}({_fi['n_models']}f)")
        print(
            f"  [Clean PB6311] Ready in {_pb_wall:.2f}s | s3_w_pb={pb_s3_w:.2f} | "
            f"ens={len(pb_ens_map)} mols | families={pb_info}",
            flush=True,
        )

    mist_s3_by_mid: dict[str, dict[str, np.ndarray]] = {}
    for (mk_i, fm_i), pv_i in mist_s3_by_mf.items():
        mist_s3_by_mid.setdefault(mk_i, {})[fm_i] = pv_i

    for m in mids_mass_sorted:
        qp = qp_by_mid[m]
        nm = qp.nm_cal
        acc = core_by_mid[m]

        def _reg(smi: str, mass: float, updates: dict[str, Any]) -> None:
            cs = _canon_smiles(smi)
            if not cs:
                return
            rec = acc.get(cs)
            if rec is None:
                rec = {
                    "molecule_id": m, "smiles": cs, "exact_mass": float(mass),
                    "in_t1": 0, "in_pc_v2": 0, "in_extlib": 0, "in_train_c1": 0,
                    "t1_bio_prior": 0.0, "t1_in_open_np": 0.0, "t1_np_likeness": 0.0,
                    "t1_log1p_refs": 0.0, "t1_log1p_orgs": 0.0,
                    "pc_pop_log": 0.0, "pc_rank_s": 99.0, "pc_rank_dark": 99.0,
                    "extlib_exact_max_cos": 0.0, "extlib_cos": 0.0, "extlib_ent": 0.0,
                    "extlib_n_peaks": 0, "extlib_n_heavy": 0, "extlib_is_cross": 1, "extlib_clean_m2": 0.0,
                    "train_c1_max_cos": 0.0, "n1c_max_cos": 0.0,
                }
                acc[cs] = rec
            for k, v in updates.items():
                if k in ("pc_rank_s", "pc_rank_dark", "extlib_is_cross"):
                    rec[k] = min(rec[k], float(v)) if k != "extlib_is_cross" else min(int(rec[k]), int(v))
                elif k == "extlib_clean_m2":
                    rec[k] = max(float(rec.get(k, 0.0)), float(v))
                elif isinstance(v, (int, float)):
                    rec[k] = max(rec.get(k, 0.0), v)

        if t1_ret is not None:
            t1_hits = t1_ret.search_molecule(nm, ppm=float(cfg.get("stage3_tier1_ppm", 15.0)), top_k=t1_top_k_cfg)
            if t1_ret.last_window_raw_count > t1_top_k_cfg:
                t1_truncated_mols += 1
            for h in t1_hits:
                _reg(h["smiles"], h["exact_mass"], {
                    "in_t1": 1, "t1_bio_prior": h["t1_bio_prior"], "t1_in_open_np": h["t1_in_open_np"],
                    "t1_np_likeness": h["t1_np_likeness"], "t1_log1p_refs": h["t1_log1p_refs"], "t1_log1p_orgs": h["t1_log1p_orgs"],
                })

        pc_hits: list[dict[str, Any]] = []
        if pc_ret is not None:
            cf_fn = (lambda forms, mass_v, lp=cf_map[m]: np.asarray(score_candidate_formulas(lp, forms, mass_v)["physics_ll"], dtype=np.float64)) if len(cf_map[m]) == 351 else None
            _pb_z_m = pb_ens_map.get(m) if (clean_7of11_mode and pb_s3_w > 0.0) else None
            pc_hits, _ = pc_ret.search_molecule(
                qp, [(fused_fp_map[m], 1.0)], cfg=pc_cfg, formula_cf_fn=cf_fn,
                cfp_prob=cfp_prob_map.get(m) if clean_7of11_mode else None,
                mist_prob_by_form=mist_s3_by_mid.get(m) if clean_7of11_mode else None,
                live_top_formulas=int(cfg.get("clean_7of11_pc_live_topf", 10)),
                live_max_cands=int(cfg.get("clean_7of11_pc_live_max_cands", 24000)),
                live_w_mist=float(cfg.get("clean_7of11_pc_live_w_mist", 0.55)),
                pin_ik14=pin_ik_bytes_by_mid.get(m) if clean_7of11_mode else None,
                pb4096_z=(_pb_z_m[:4096] if _pb_z_m is not None else None),
                live_w_pb=pb_s3_w,
            )
            for h in pc_hits:
                # Fix #1 (CRITICAL #6 gain feature!): read `pc_pop_clean` returned by CleanPubChemRecallV2!
                _reg(str(h.get("smiles", "")), float(h.get("exact_mass", nm)), {
                    "in_pc_v2": 1,
                    "pc_pop_log": float(h.get("pc_pop_clean", h.get("pc_pop_log", 0.0))),
                    "pc_rank_s": float(h.get("pc_rank_s", 99.0)),
                    "pc_rank_dark": float(h.get("pc_rank_dark", 99.0)),
                })

        ext_pars: list[dict[str, Any]] = []
        tr_pars: list[dict[str, Any]] = []
        best_smi, best_conf = "", 0.0
        if extlib_eng is not None:
            eh_hits = extlib_eng.query_molecule(raw_specs[m], nm, cfg=ext_cfg).get("hits", [])
            h0_cos_v = float(eh_hits[0].get("extlib_cos", 0.0)) if eh_hits else 0.0
            h1_cos_v = float(eh_hits[1].get("extlib_cos", 0.0)) if len(eh_hits) >= 2 else 0.0
            for hi_idx, h in enumerate(eh_hits):
                h_cos = float(h.get("extlib_cos", 0.0))
                h_m2 = (h0_cos_v - h1_cos_v) if hi_idx == 0 else (h_cos - h0_cos_v)
                _reg(str(h["smiles"]), float(h.get("exact_mass", nm)), {
                    "in_extlib": 1,
                    "extlib_exact_max_cos": float(h.get("extlib_eff_cos", h.get("cos", 0.0))),
                    "extlib_cos": h_cos,
                    "extlib_ent": float(h.get("extlib_ent", 0.0)),
                    "extlib_n_peaks": int(h.get("extlib_n_peaks", 0)),
                    "extlib_n_heavy": int(h.get("extlib_n_heavy", 0)),
                    "extlib_is_cross": int(h.get("extlib_is_cross", 1)),
                    "extlib_clean_m2": float(h_m2),
                })
            if eh_hits:
                ext_top_hit_by_mid[m] = {
                    "smiles": _canon_smiles(str(eh_hits[0]["smiles"])),
                    "v13_key_ref": str(eh_hits[0].get("v13_key", "")),
                    "extlib_cos": h0_cos_v,
                    "extlib_eff_cos": float(eh_hits[0].get("extlib_eff_cos", 0.0)),
                    "extlib_ent": float(eh_hits[0].get("extlib_ent", 0.0)),
                    "extlib_n_peaks": int(eh_hits[0].get("extlib_n_peaks", 0)),
                    "extlib_n_heavy": int(eh_hits[0].get("extlib_n_heavy", 0)),
                    "extlib_is_cross": int(eh_hits[0].get("extlib_is_cross", 1)),
                    "extlib_clean_m2": float(h0_cos_v - h1_cos_v),
                }
            if eh_hits and float(eh_hits[0].get("extlib_eff_cos", 0.0)) >= 0.78 and int(eh_hits[0].get("extlib_n_peaks", 0)) >= 4:
                best_smi, best_conf = str(eh_hits[0]["smiles"]), min(0.98, float(eh_hits[0]["extlib_eff_cos"]))
            ext_pars.extend(extlib_eng.query_analog_parents(raw_specs[m], nm, max_mass_diff=230.0, min_modcos=0.35, min_peaks=4, top_k=20))
            ext_pars.extend(extlib_eng.query_bio_delta_parents(raw_specs[m], nm, bio_deltas=NP_BIO_DELTAS_23, nm_ppm=20.0, min_modcos=0.28, min_peaks=3, max_refs_per_delta=25, top_k=18))
        if dl1_eng is not None:
            tc_hits = dl1_eng.query_same_mass(raw_specs[m], nm, nm_ppm=14.0, min_cos=0.35)
            for h in tc_hits.values():
                _reg(str(h["smiles"]), float(h.get("exact_mass", nm)), {
                    "in_train_c1": 1, "train_c1_max_cos": float(h.get("train_c1_cos", h.get("cos", 0.0))),
                })
            if tc_hits:
                top_tc = max(tc_hits.values(), key=lambda x: float(x.get("train_c1_cos", 0.0)))
                if float(top_tc.get("train_c1_cos", 0.0)) >= 0.78 and float(top_tc.get("train_c1_cos", 0.0)) > best_conf:
                    best_smi, best_conf = str(top_tc["smiles"]), min(0.98, float(top_tc["train_c1_cos"]))
            tr_pars.extend(dl1_eng.query_analog_parents(raw_specs[m], nm, max_mass_diff=230.0, min_modcos=0.35, min_peaks=4, top_k=20))
            tr_pars.extend(dl1_eng.query_bio_delta_parents(raw_specs[m], nm, bio_deltas=NP_BIO_DELTAS_23, nm_ppm=20.0, min_modcos=0.28, min_peaks=3, max_refs_per_delta=25, top_k=18))
        if not best_smi and pc_hits and float(pc_hits[0].get("pc_z_spec", 0.0)) >= 2.5:
            best_smi, best_conf = str(pc_hits[0]["smiles"]), 0.60
        if best_smi:
            ma = Chem.MolFromSmiles(best_smi)
            em_a = float(Descriptors.ExactMolWt(ma)) if ma is not None else nm
            init_anchor_by_mid[m] = (best_smi, em_a, best_conf)

        def _dedup_pars(pl: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
            by_k: dict[str, dict[str, Any]] = {}
            for p in pl:
                vk_p = str(p.get("v13_key") or p.get("smiles") or "")
                if vk_p and (vk_p not in by_k or float(p.get("modcos", 0.0)) > float(by_k[vk_p].get("modcos", 0.0))):
                    by_k[vk_p] = p
            return sorted(by_k.values(), key=lambda x: -float(x.get("modcos", 0.0)))[:cap]

        ext_pars_by_mid[m] = _dedup_pars(ext_pars, 30)
        tr_pars_by_mid[m] = _dedup_pars(tr_pars, 32)
        spec_pars_by_mid[m] = _dedup_pars(ext_pars + tr_pars, 32)

    # Propagate confident test-batch anchors through Omni-Adduct N-1c spectral network!
    n1c_pars_by_mid: dict[str, list[dict[str, Any]]] = {}
    for m in mids:
        plist: list[dict[str, Any]] = []
        for nb in n1c_net.get(m, ()):
            anc = init_anchor_by_mid.get(str(nb["neighbor_mid"]))
            if anc is None:
                continue
            plist.append({
                "smiles": anc[0], "exact_mass": anc[1], "anchor_conf": anc[2],
                "modcos": float(nb["modcos"]), "n_matched": int(nb["n_matched"]),
                "is_bio_delta": bool(nb.get("is_bio_delta", False)), "delta_mass": float(nb.get("delta_mass", 0.0)),
                "source": "test_n1c",
            })
        n1c_pars_by_mid[m] = plist

    t_s3 = time.perf_counter() - t3
    avg_core = float(np.mean([len(v) for v in core_by_mid.values()])) if mids else 0.0
    print(f"[Stage 3] Core Recall done in {t_s3:.2f}s | avg_core={avg_core:.1f} cands/mol", flush=True)

    # Stage 4: `ver30_c3_analog_v2` Novel-Structure Generator (4-Gram 44.4M VNP + Stage 4E + Non-Local TransAcyl/1s/2s)
    t4 = time.perf_counter()
    c3_by_mid: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in mids}
    morgan_cache: dict[str, np.ndarray | None] = {}
    if bool(cfg.get("stage4_c3_enable", True)):
        vnp_scan = FullWindowVirtualNPScanner(paths["vnp_dir"]) if paths["vnp_dir"] is not None else None
        trans2s = NonLocalTransacylAnd2StepEngine()
        s4e = (
            SuperchargedStage4EWrapper(
                spec_lib_dir=paths["speclib_dir"],
                extlib_v2_npz=paths["extlib_npz"],
                tier1_bio_parquet=paths["tier1_pq"],
                train_only_spec=True,
                drop_train_only=bool(cfg.get("tier1_drop_train_only", False)),
            )
            if (paths["speclib_dir"] and paths["extlib_npz"] and paths["tier1_pq"]) else None
        )
        for m in mids:
            qp = qp_by_mid[m]
            nm = qp.nm_cal
            core_list = sorted(
                core_by_mid[m].values(),
                key=lambda x: -(2.0 * x["extlib_exact_max_cos"] + 1.5 * x["train_c1_max_cos"] + x["t1_bio_prior"] + 0.08 * x["pc_pop_log"]),
            )
            s4_seeds = [r["smiles"] for r in core_list[:20]]
            f_cnt: dict[str, float] = {}
            for ri, r in enumerate(core_list[:30]):
                mo = Chem.MolFromSmiles(r["smiles"])
                if mo is not None:
                    fm = rdMolDescriptors.CalcMolFormula(mo)
                    f_cnt[fm] = f_cnt.get(fm, 0.0) + 1.0 / (ri + 1.5)
            t_forms = sorted(f_cnt.keys(), key=lambda x: -f_cnt[x])[:6]

            sp_pars = spec_pars_by_mid[m]
            c_vnp = (
                vnp_scan.scan_molecule(nm, t_forms, sp_pars, morgan_cache, stage4_parents=s4_seeds, ppm=14.0, max_morgan_eval=400, max_return=56)
                if vnp_scan is not None else []
            )
            c_s4e, _ = (
                s4e.generate_for_molecule(raw_specs[m], nm, s4_seeds, exclude_parent_v13=frozenset(), block_dup_same_mass=False, max_ppm=15.0, top_k=64, per_mol_budget_sec=0.22)
                if s4e is not None else ([], {})
            )
            c_2s = trans2s.generate_for_molecule(nm, t_forms, s4_seeds, sp_pars, ppm_tol=15.0, max_transacyl_parents=20, max_2step_parents=24, budget_sec=0.18)

            acc3 = c3_by_mid[m]
            for lst in (c_vnp, c_s4e, c_2s):
                for c in lst:
                    cs = _canon_smiles(str(c.get("smiles", "")))
                    if not cs:
                        continue
                    rec = acc3.get(cs)
                    if rec is None:
                        rec = {
                            "molecule_id": m, "smiles": cs, "exact_mass": float(c.get("exact_mass", nm)),
                            "c3_in_vnp44m": 0, "c3_vnp_npar": 0.0, "c3_in_s4e": 0,
                            "c3_s4e_score": 0.0, "c3_s4e_loc_score": 0.0, "c3_s4e_mod_cos": 0.0,
                            "c3_s4e_n_parents": 0.0, "c3_in_transacyl": 0, "c3_in_2step": 0,
                            "c3_parent_modcos": 0.0, "c3_n_paths": 0.0,
                        }
                        acc3[cs] = rec
                    for fk in ("c3_in_vnp44m", "c3_in_s4e", "c3_in_transacyl", "c3_in_2step"):
                        if fk in c:
                            rec[fk] = max(rec[fk], int(c[fk]))
                    for mk in ("c3_vnp_npar", "c3_s4e_score", "c3_s4e_loc_score", "c3_s4e_mod_cos", "c3_s4e_n_parents", "c3_parent_modcos", "c3_n_paths"):
                        if mk in c:
                            rec[mk] = max(rec[mk], float(c[mk]))

    # Pre-initialize `fp10k_cache` before Stage 4b so Core SMILES featurized for dark-mol gating are reused with 0 waste!
    fp10k_cache: dict[str, np.ndarray] = {}

    # Stage 4b (Optional Opt-In): Selective Pure-MIT `DeNovo-v4` FusedProb C3 Beam Injection (`enable_denovo_v4`)
    if bool(cfg.get("enable_denovo_v4", False)):
        t_dn = time.perf_counter()
        try:
            from ver30_denovo_v4_plugin import (
                DeNovoV4PluginConfig,
                compute_stage_a_fused_prob_softfp,
                generate_selective_denovo_v4_candidates,
                resolve_denovo_v4_ckpt,
                run_selective_denovo_v4_stage4b,
            )

            dn_ckpt = resolve_denovo_v4_ckpt(model_assets.denovo_v4_ckpt)
            dn_cfg = DeNovoV4PluginConfig(
                gate_mode=str(cfg.get("denovo_v4_gate_mode", "calibrated_c3")),
                max_mols=int(cfg.get("denovo_v4_max_mols", 500)),
                max_frac=float(cfg.get("denovo_v4_max_frac", 0.25)),
                max_wall_s=float(cfg.get("denovo_v4_max_wall_s", 1500.0)),
                beam_size=int(cfg.get("denovo_v4_beam_size", 16)),
                batch_size=int(cfg.get("denovo_v4_batch_size", 16)),
                score_s2p=False,
            )
            if mock_gpu:
                gpu_runner.telemetry["denovo_v4_ckpt"] = dn_ckpt.name if dn_ckpt is not None else None
                gpu_runner.telemetry["denovo_v4_mols_triggered"] = 0
                gpu_runner.telemetry["denovo_v4_mols_decoded"] = 0
                gpu_runner.telemetry["denovo_v4_cands_generated"] = 0
                gpu_runner.telemetry["denovo_v4_cands_injected"] = 0
                gpu_runner.telemetry["denovo_v4_cands_matched_existing"] = 0
                gpu_runner.telemetry["denovo_v4_wall_s"] = 0.0
                gpu_runner.telemetry["denovo_v4_visible_smoke_forced"] = False
                gpu_runner.telemetry["denovo_v4_error"] = None
                gpu_runner.telemetry["skipped_models"].append("DeNovo-v4-411k(mock_gpu)")
            else:
                if dn_ckpt is None:
                    raise FileNotFoundError(
                        "enable_denovo_v4=True but Pure-MIT denovo_prefixlm_v4_411k_best_int8.pt was not found!"
                    )
                dn_res = run_selective_denovo_v4_stage4b(
                    mids=mids,
                    core_by_mid=core_by_mid,
                    c3_by_mid=c3_by_mid,
                    model_specs=model_specs,
                    nm_by_mid=nm_by_mid,
                    fp7_map=fp7_map,
                    fp8_map=fp8_map,
                    dm4_map=dm4_map,
                    fp_bits_10226=fp_bits_10226,
                    fp10k_cache=fp10k_cache,
                    ckpt_path=dn_ckpt,
                    device=device,
                    workers=workers,
                    cfg=dn_cfg,
                )
                n_trig = int(dn_res.get("gate", {}).get("n_selected", 0))
                n_dec = int(dn_res.get("gen", {}).get("n_decoded_mols", 0))
                n_gen = int(dn_res.get("gen", {}).get("n_total_unique_cands", 0))
                n_ins = int(dn_res.get("n_inserted_new", 0))
                n_mat = int(dn_res.get("n_matched_existing", 0))
                vis_forced = False

                # STRICTLY visible pre-commit (`not is_rerun`) ONLY: ensure >=1 darkest mol live-exercises
                # int8 checkpoint load + fp16 beam=16 decode + RDKit canonicalization + C3 injection!
                # NEVER fires on hidden competition rerun (`is_rerun=True`).
                if (not is_rerun) and (n_dec == 0) and len(mids) > 0:
                    dark_rank: list[tuple[float, str]] = []
                    for m_k in mids:
                        cd_m = core_by_mid.get(m_k, {})
                        tr1 = max((float(r.get("train_c1_max_cos", 0.0)) for r in cd_m.values()), default=0.0)
                        sm_m = list(cd_m.keys())
                        t1_fl = np.array([float(cd_m[s].get("in_t1", 0.0)) > 0.5 for s in sm_m], dtype=np.bool_)
                        cf8 = tf8 = 0.0
                        if sm_m and (m_k in fp8_map) and fp10k_cache:
                            cm_m = np.stack([fp10k_cache.get(s, np.zeros(10226, dtype=np.uint8)) for s in sm_m], axis=0)
                            c8_m, _ = _fp_cos_bce(fp8_map[m_k], cm_m)
                            if len(c8_m) > 0:
                                cf8 = float(np.max(c8_m))
                                if t1_fl.any():
                                    tf8 = float(np.max(c8_m[t1_fl]))
                        dark_rank.append((0.55 * tf8 + 0.45 * cf8 + 0.20 * tr1, m_k))
                    dark_rank.sort(key=lambda t: (t[0], t[1]))
                    dark_mid = dark_rank[0][1]
                    sfp_1 = compute_stage_a_fused_prob_softfp(
                        [dark_mid], fp7_map, fp8_map, dm4_map,
                        w_fp7=dn_cfg.w_fp7, w_fp8=dn_cfg.w_fp8, w_dm4=dn_cfg.w_dm4,
                    )
                    cands_1, gen_1 = generate_selective_denovo_v4_candidates(
                        [dark_mid], model_specs, nm_by_mid, {dark_mid: sfp_1[0]},
                        ckpt_path=dn_ckpt, device=device, cfg=dn_cfg,
                    )
                    acc3_1 = c3_by_mid[dark_mid]
                    cd_1 = core_by_mid.get(dark_mid, {})
                    for c_1 in cands_1.get(dark_mid, []):
                        cs_1 = str(c_1["smiles"])
                        if cs_1 in cd_1 or cs_1 in acc3_1:
                            n_mat += 1
                            if cs_1 in acc3_1:
                                acc3_1[cs_1]["c3_in_denovo_v4"] = 1
                            continue
                        acc3_1[cs_1] = {
                            "molecule_id": dark_mid,
                            "smiles": cs_1,
                            "exact_mass": float(c_1["exact_mass"]),
                            "c3_in_vnp44m": 0, "c3_vnp_npar": 0.0, "c3_in_s4e": 0,
                            "c3_s4e_score": 0.0, "c3_s4e_loc_score": 0.0, "c3_s4e_mod_cos": 0.0,
                            "c3_s4e_n_parents": 0.0, "c3_in_transacyl": 0, "c3_in_2step": 0,
                            "c3_parent_modcos": 0.0, "c3_n_paths": 0.0, "c3_in_denovo_v4": 1,
                        }
                        n_ins += 1
                    n_dec += int(gen_1.get("n_decoded_mols", 0))
                    n_gen += int(gen_1.get("n_total_unique_cands", 0))
                    vis_forced = True

                dn_wall = round(time.perf_counter() - t_dn, 2)
                gpu_runner.telemetry["denovo_v4_ckpt"] = dn_ckpt.name
                gpu_runner.telemetry["denovo_v4_gate"] = dn_res.get("gate", {})
                gpu_runner.telemetry["denovo_v4_mols_triggered"] = n_trig
                gpu_runner.telemetry["denovo_v4_mols_decoded"] = n_dec
                gpu_runner.telemetry["denovo_v4_cands_generated"] = n_gen
                gpu_runner.telemetry["denovo_v4_cands_injected"] = n_ins
                gpu_runner.telemetry["denovo_v4_cands_matched_existing"] = n_mat
                gpu_runner.telemetry["denovo_v4_wall_s"] = dn_wall
                gpu_runner.telemetry["denovo_v4_visible_smoke_forced"] = vis_forced
                gpu_runner.telemetry["denovo_v4_error"] = None
                gpu_runner.telemetry["stage_timings_sec"]["stage4b_denovo_v4"] = dn_wall
                gpu_runner.telemetry["active_models"].append(
                    f"DeNovo-v4-411k(dec={n_dec},new={n_ins},gen={n_gen})"
                )
                print(
                    f"[Stage 4b] DeNovo-v4 done in {dn_wall:.2f}s | triggered={n_trig} | decoded={n_dec} "
                    f"| gen={n_gen} | inserted_new={n_ins} | matched_existing={n_mat} | vis_forced={vis_forced}",
                    flush=True,
                )
        except Exception as exc:
            gpu_runner.telemetry["denovo_v4_error"] = f"{exc.__class__.__name__}: {exc}"
            print(f"  [STAGE 4b ERROR] DeNovo-v4: {exc!r}", flush=True)
            raise

    t_s4 = time.perf_counter() - t4
    avg_c3 = float(np.mean([len(v) for v in c3_by_mid.values()])) if mids else 0.0
    print(f"[Stage 4] C3 Analog v2 done in {t_s4:.2f}s | avg_c3={avg_c3:.1f} cands/mol", flush=True)

    # Outer-join Core U C3, Official RDKit 2026.03.3 TautomerEnumerator(1000,1000) dedup, & Unified Feature Matrix!
    t_feat = time.perf_counter()
    all_smis = sorted({s for m in mids for s in (list(core_by_mid[m].keys()) + list(c3_by_mid[m].keys()))})
    _tf0 = time.perf_counter()
    taut_cache: dict[str, str] = {}
    parallel_official_taut1000(all_smis, taut_cache, workers=workers)
    _dt_taut = time.perf_counter() - _tf0

    _tf1 = time.perf_counter()
    if fp_bits_10226 is not None and all_smis:
        miss_fp_smis = [s for s in all_smis if s not in fp10k_cache]
        if miss_fp_smis:
            _featurize_fp10226_subset_batch(miss_fp_smis, fp_bits_10226, workers=workers, cache=fp10k_cache)
    _dt_fp10k = time.perf_counter() - _tf1

    _tf2 = time.perf_counter()
    chem_cache: dict[str, epv1.CandChemProps] = {}
    parallel_epv1_featurize(all_smis, chem_cache, workers=workers)
    fm_by_smi = {s: (chem_cache[s].formula_str if s in chem_cache else "") for s in all_smis}
    em_by_smi = {s: (float(chem_cache[s].exact_mass) if s in chem_cache else 0.0) for s in all_smis}
    _dt_epv1 = time.perf_counter() - _tf2

    _tf3 = time.perf_counter()
    aprior_by_mid: dict[str, dict[str, np.ndarray]] = {}
    aprior_smis_by_mid: dict[str, list[str]] = {}
    if paths["aprior_dir"] is not None and paths["aprior_py"] is not None:
        try:
            ap_eng = CleanAPrior411k(paths["aprior_dir"], paths["aprior_py"], fold=None)
            if enable_fix_cd_parity:
                aprior_smis_by_mid = {m: sorted(core_by_mid[m].keys()) for m in mids}
            else:
                aprior_smis_by_mid = {m: sorted(set(core_by_mid[m].keys()) | set(c3_by_mid[m].keys())) for m in mids}
            aprior_by_mid = ap_eng.score_batch(mids, aprior_smis_by_mid, raw_specs)
        except Exception as exc:
            print(f"  [WARN] APRIOR v2 skipped: {exc}", flush=True)
    _dt_aprior = time.perf_counter() - _tf3
    print(f"  [Feat Breakdown] n_smis={len(all_smis):,} | taut={_dt_taut:.1f}s | fp10k={_dt_fp10k:.1f}s | epv1={_dt_epv1:.1f}s | aprior={_dt_aprior:.1f}s", flush=True)

    pool_rows: list[dict[str, Any]] = []
    t1_v13_backfill_rows = 0
    for m in mids:
        qp = qp_by_mid[m]
        by_vk: dict[str, dict[str, Any]] = {}
        for src_tag, src_dict in (("core", core_by_mid[m]), ("c3", c3_by_mid[m])):
            for cs, rec in src_dict.items():
                vk = taut_cache.get(cs, "")
                if not vk:
                    continue
                cur = by_vk.get(vk)
                if cur is None:
                    cur = {
                        "molecule_id": m, "v13_key": vk, "smiles": cs,
                        "exact_mass": float(rec.get("exact_mass", qp.nm_cal)),
                        "in_core_shard": 0, "in_c3_shard": 0, "only_c3_row": 0,
                        "in_t1": 0, "in_pc_v2": 0, "in_extlib": 0, "in_train_c1": 0,
                        "t1_bio_prior": 0.0, "t1_in_open_np": 0.0, "t1_np_likeness": 0.0,
                        "t1_log1p_refs": 0.0, "t1_log1p_orgs": 0.0,
                        "pc_pop_log": 0.0, "pc_rank_s": 99.0, "pc_rank_dark": 99.0,
                        "extlib_exact_max_cos": 0.0, "extlib_cos": 0.0, "extlib_ent": 0.0,
                        "extlib_n_peaks": 0, "extlib_n_heavy": 0, "extlib_is_cross": 1, "extlib_clean_m2": 0.0,
                        "train_c1_max_cos": 0.0, "n1c_max_cos": 0.0,
                        "c3_in_vnp44m": 0, "c3_vnp_npar": 0.0, "c3_in_s4e": 0,
                        "c3_s4e_score": 0.0, "c3_s4e_loc_score": 0.0, "c3_s4e_mod_cos": 0.0,
                        "c3_s4e_n_parents": 0.0, "c3_in_transacyl": 0, "c3_in_2step": 0,
                        "c3_parent_modcos": 0.0, "c3_n_paths": 0.0, "c3_in_denovo_v4": 0,
                    }
                    by_vk[vk] = cur
                if src_tag == "core":
                    cur["in_core_shard"] = 1
                else:
                    cur["in_c3_shard"] = 1
                for k, v in rec.items():
                    if k in ("molecule_id", "smiles", "exact_mass"):
                        continue
                    if k in ("pc_rank_s", "pc_rank_dark", "extlib_is_cross"):
                        cur[k] = min(cur[k], float(v)) if k != "extlib_is_cross" else min(int(cur[k]), int(v))
                    elif k == "extlib_clean_m2":
                        if float(v) != 0.0 and cur[k] == 0.0:
                            cur[k] = float(v)
                    elif isinstance(v, (int, float)):
                        cur[k] = max(cur.get(k, 0.0), float(v))

        # Full-pool exact `v13_key` Tier-1 Bio-attribute join (ONLY active in `v2_fame` mode!)
        if t1_ret is not None and bio_prior_mode == "v2_fame":
            for vk_cur, cur_rec in by_vk.items():
                if int(cur_rec["in_t1"]) == 0:
                    t1_attr = t1_ret.lookup_v13(vk_cur)
                    if t1_attr is not None:
                        cur_rec["in_t1"] = 1
                        cur_rec["t1_bio_prior"] = float(t1_attr["t1_bio_prior"])
                        cur_rec["t1_in_open_np"] = float(t1_attr["t1_in_open_np"])
                        cur_rec["t1_np_likeness"] = float(t1_attr["t1_np_likeness"])
                        cur_rec["t1_log1p_refs"] = float(t1_attr["t1_log1p_refs"])
                        cur_rec["t1_log1p_orgs"] = float(t1_attr["t1_log1p_orgs"])
                        t1_v13_backfill_rows += 1

        cands = list(by_vk.values())
        if not cands:
            continue
        smis = [c["smiles"] for c in cands]
        vks = [c["v13_key"] for c in cands]
        masses = np.array([c["exact_mass"] for c in cands], dtype=np.float64)

        # Stage-A FP scoring matching `ver30_gpu_fp_shard.parquet` exact columns (`fpv7_*`, `fpv8m_*`, `dm4_*`)!
        if fp10k_cache:
            cmat = np.stack([fp10k_cache.get(s, np.zeros(10226, dtype=np.uint8)) for s in smis], axis=0)
            c7, b7 = _fp_cos_bce(fp7_map[m], cmat)
            c8, b8 = _fp_cos_bce(fp8_map[m], cmat) if m in fp8_map else (np.zeros(len(cands)), np.zeros(len(cands)))
            cd, bd = _fp_cos_bce(dm4_map[m], cmat) if m in dm4_map else (np.zeros(len(cands)), np.zeros(len(cands)))
            cf_c, cf_b = _fp_cos_bce(fused_fp_map[m], cmat)
            fp_blend_z = 0.5 * _zclip(cf_c) + 0.5 * _zclip(cf_b)
        else:
            c7 = b7 = c8 = b8 = cd = bd = fp_blend_z = np.zeros(len(cands), dtype=np.float64)

        forms = [fm_by_smi.get(s, "") for s in smis]
        if len(cf_map[m]) == 351:
            cfr = score_candidate_formulas(cf_map[m], forms, qp.nm_cal)
            cf_ll_raw = np.asarray(cfr["physics_ll"], dtype=np.float64)
            cf_raw_raw = np.asarray(cfr["raw_ll"], dtype=np.float64)
            cf_ll = np.where(np.isfinite(cf_ll_raw), cf_ll_raw, -20.0)
            cf_raw = np.where(np.isfinite(cf_raw_raw), cf_raw_raw, -20.0)
            cf_z = _zclip(cf_ll)
        else:
            cf_ll_raw = cf_raw_raw = np.zeros(len(cands), dtype=np.float64)
            cf_ll = cf_raw = cf_z = np.zeros(len(cands), dtype=np.float64)

        phys_d = epv1.score_molecule_candidates(qp, smis, chem_cache)
        if enable_fix_cd_parity:
            # Split Core vs C3-only phys_v1_z parity (`build_ver30_full_union_pool.py:95`)
            phys_raw = np.asarray(phys_d["phys_v1_score"], dtype=np.float64)
            phys_z = np.zeros(len(cands), dtype=np.float64)
            _core_idx = [i for i, c_i in enumerate(cands) if int(c_i["in_core_shard"]) == 1]
            _c3o_idx = [i for i, c_i in enumerate(cands) if int(c_i["in_core_shard"]) == 0]
            if _core_idx:
                phys_z[_core_idx] = _zclip(phys_raw[_core_idx], clip=4.0)
            if _c3o_idx:
                phys_z[_c3o_idx] = _zclip(phys_raw[_c3o_idx], clip=4.0)
        else:
            phys_z = np.asarray(phys_d["phys_v1_score_z"], dtype=np.float64)
        dual_d = compute_dual_mode_sync_features(qp, masses, strict_ppm=3.0)
        # Fix #4: Exact train_parents / extlib_parents / test_n1c_parents parity with `ver30_full_union_pool.parquet`!
        ps_d = compute_ps_all_and_transductive_features(
            smis, vks, tr_pars_by_mid[m], ext_pars_by_mid[m], n1c_pars_by_mid[m], {}, morgan_cache
        )

        # Fix #5: Exact `aprior_adduct_ll_z` / `aprior_bpi_ll_z` keys returned by `CleanAPrior411k.score_batch`!
        ap_ad = np.zeros(len(cands), dtype=np.float64)
        ap_bpi = np.zeros(len(cands), dtype=np.float64)
        if m in aprior_by_mid:
            ap_m = aprior_by_mid[m]
            ap_smis = aprior_smis_by_mid.get(
                m,
                sorted(core_by_mid[m].keys()) if enable_fix_cd_parity else sorted(set(core_by_mid[m].keys()) | set(c3_by_mid[m].keys())),
            )
            pos_map = {s: idx for idx, s in enumerate(ap_smis)}
            ad_arr = ap_m.get("aprior_adduct_ll_z", ap_m.get("aprior_adduct_z"))
            bpi_arr = ap_m.get("aprior_bpi_ll_z", ap_m.get("aprior_bpi_z"))
            for i, s in enumerate(smis):
                if enable_fix_cd_parity and int(cands[i]["in_core_shard"]) != 1:
                    continue
                pi = pos_map.get(s)
                if pi is not None:
                    if ad_arr is not None:
                        ap_ad[i] = float(ad_arr[pi])
                    if bpi_arr is not None:
                        ap_bpi[i] = float(bpi_arr[pi])

        if enable_fix_cd_parity:
            dual_sync_arr = dual_d.get("dual_sync_ll", dual_d.get("dual_sync_bonus", np.zeros(len(cands))))
        else:
            dual_sync_arr = dual_d.get("dual_sync_bonus", np.zeros(len(cands)))
        dual_wppm_arr = dual_d.get("dual_worst_ppm", np.zeros(len(cands)))
        dl1_tw_arr = ps_d.get("dl1_tani_weighted", np.zeros(len(cands)))
        n1c_mc_arr = ps_d.get("n1c_max_modcos", np.zeros(len(cands)))
        for i, c in enumerate(cands):
            c["only_c3_row"] = int(c["in_core_shard"] == 0 and c["in_c3_shard"] == 1)
            c["fpv7_cos"] = float(c7[i]); c["fpv7_bce"] = float(b7[i])
            c["fp7_cos"] = float(c7[i]); c["fp7_bce"] = float(b7[i])
            c["fpv8m_cos"] = float(c8[i]); c["fpv8m_bce"] = float(b8[i])
            c["dm4_cos"] = float(cd[i]); c["dm4_bce"] = float(bd[i])
            c["fp_blend_z"] = float(fp_blend_z[i])
            c["fcf_phys_ll"] = float(cf_ll[i]); c["fcf_raw_ll"] = float(cf_raw[i])
            c["_fcf_phys_fin"] = float(cf_ll_raw[i]); c["_fcf_raw_fin"] = float(cf_raw_raw[i])
            c["cf_phys_ll"] = float(cf_ll[i]); c["cf_z"] = float(cf_z[i])
            c["phys_v1_z"] = float(phys_z[i])
            c["f1_ll_m1"] = float(phys_d["f1_ll_m1"][i])
            c["f2_ll_m2"] = float(phys_d["f2_ll_m2"][i])
            c["f3_ll_ppm"] = (
                float(max(float(phys_d["f3_ll_ppm_huber"][i]), -25.0))
                if enable_fix_cd_parity else float(phys_d["f3_ll_ppm_huber"][i])
            )
            c["f5_occam"] = float(phys_d["f5_net_int_frac"][i])
            c["dual_sync_bonus"] = float(dual_sync_arr[i])
            c["dual_worst_ppm"] = (
                float(min(float(dual_wppm_arr[i]), 50.0))
                if enable_fix_cd_parity else float(dual_wppm_arr[i])
            )
            c["ps_best_modcos"] = float(ps_d["ps_best_modcos"][i])
            c["ps_tani_max"] = float(ps_d["ps_tani_max"][i])
            c["ps_tani_weighted"] = float(ps_d["ps_tani_weighted"][i])
            c["dl1_tani_weighted"] = (
                (0.0 if c["only_c3_row"] == 1 else float(dl1_tw_arr[i]))
                if enable_fix_cd_parity else float(dl1_tw_arr[i])
            )
            c["n1c_max_cos"] = max(float(c.get("n1c_max_cos", 0.0)), float(n1c_mc_arr[i]))
            c["aprior_adduct_z"] = float(ap_ad[i])
            c["aprior_bpi_z"] = float(ap_bpi[i])
            pool_rows.append(c)

    pool_df = pd.DataFrame(pool_rows)
    # Add per-mol z-scores for Stage-A shard columns (exact match with `ver30_gpu_fp_shard.parquet`!)
    mids_p = pool_df["molecule_id"].astype(str).to_numpy()
    for zc in ("fpv7_cos", "fpv7_bce", "fpv8m_cos", "fpv8m_bce", "dm4_cos", "dm4_bce", "fcf_phys_ll", "fcf_raw_ll"):
        pool_df[f"{zc}_z"] = _zscore_per_mol(mids_p, pool_df[zc].to_numpy(np.float32))

    pre_mist_cache: tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]] | None = None
    if clean_7of11_mode and (not mock_gpu) and model_assets.mist_timstof:
        t_pm = time.perf_counter()
        pool_df["_pre_mist_rank"] = (
            pool_df["fcf_phys_ll_z"].to_numpy(np.float64)
            + pool_df["phys_v1_z"].to_numpy(np.float64)
            + 0.25 * pool_df["t1_bio_prior"].to_numpy(np.float64)
            + 0.15 * pool_df["pc_pop_log"].to_numpy(np.float64)
        )
        try:
            mb_p, ms_p = gpu_runner.score_mist_timstof_pool(
                pool_df, model_specs, fm_by_smi, order_col="_pre_mist_rank", top_formulas=12,
                precomputed_by_mf=mist_s3_by_mf if mist_s3_by_mf else None,
            )
            pre_mist_cache = (mb_p, ms_p)
            sm_p = pool_df["smiles"].astype(str).to_numpy()
            mb_arr = np.array([mb_p.get((m_i, s_i), np.nan) for m_i, s_i in zip(mids_p, sm_p)], dtype=np.float32)
            ms_arr = np.array([ms_p.get((m_i, s_i), np.nan) for m_i, s_i in zip(mids_p, sm_p)], dtype=np.float32)
            pool_df["mist_bce_z"] = _zscore_per_mol(mids_p, mb_arr)
            pool_df["mist_stan_z"] = _zscore_per_mol(mids_p, ms_arr)
            gpu_runner.telemetry["stage_timings_sec"]["pre_cap_mist"] = round(time.perf_counter() - t_pm, 2)
            print(f"  [Clean 7-of-11] Pre-cap MIST-timsTOF done in {time.perf_counter()-t_pm:.2f}s | scored={len(mb_p):,}", flush=True)
        except Exception as exc:
            gpu_runner.telemetry["pre_cap_mist_error"] = f"{exc.__class__.__name__}: {exc}"
            print(f"  [Clean 7-of-11 WARN] pre-cap MIST failed (falling back to Stage-B): {exc!r}", flush=True)
            pre_mist_cache = None
        pool_df.drop(columns=["_pre_mist_rank"], inplace=True, errors="ignore")

    if clean_7of11_mode and cfp_prob_map:
        from clean_fp4096_infer import score_smis_live_morgan4096
        t_cp = time.perf_counter()
        sm_all = pool_df["smiles"].astype(str).to_numpy()
        cf_b = np.full(len(pool_df), np.nan, dtype=np.float32)
        cf_c = np.full(len(pool_df), np.nan, dtype=np.float32)
        ob_cache: dict[str, tuple[int, ...] | None] = {}
        rows_m: dict[str, list[int]] = {}
        for ri_p, mi_p in enumerate(mids_p.tolist()):
            rows_m.setdefault(mi_p, []).append(ri_p)
        for mi_p, ridxs in rows_m.items():
            cp_v = cfp_prob_map.get(mi_p)
            if cp_v is None:
                continue
            sm_sub = [sm_all[j] for j in ridxs]
            fm_sub = [""] * len(ridxs)
            _, b_sub, c_sub, ok_sub = score_smis_live_morgan4096(sm_sub, fm_sub, cp_v, None, onbits_cache=ob_cache)
            for lj, rj in enumerate(ridxs):
                if ok_sub[lj]:
                    cf_b[rj] = float(b_sub[lj])
                    cf_c[rj] = float(c_sub[lj])
        pool_df["cfp_bce"] = cf_b
        pool_df["cfp_cos"] = cf_c
        pool_df["cfp_bce_z"] = _zscore_per_mol(mids_p, cf_b)
        pool_df["cfp_cos_z"] = _zscore_per_mol(mids_p, cf_c)
        if pkfp_prob_map:
            for pfx, pmap in (("pkfp", pkfp_prob_map), ("cfpv3", cfpv3_prob_map)):
                if not pmap:
                    continue
                xb = np.full(len(pool_df), np.nan, dtype=np.float32)
                xc = np.full(len(pool_df), np.nan, dtype=np.float32)
                for mi_p, ridxs in rows_m.items():
                    pv_m = pmap.get(mi_p)
                    if pv_m is None:
                        continue
                    sm_sub = [sm_all[j] for j in ridxs]
                    fm_sub = [""] * len(ridxs)
                    _, b_sub, c_sub, ok_sub = score_smis_live_morgan4096(sm_sub, fm_sub, pv_m, None, onbits_cache=ob_cache)
                    for lj, rj in enumerate(ridxs):
                        if ok_sub[lj]:
                            xb[rj] = float(b_sub[lj])
                            xc[rj] = float(c_sub[lj])
                pool_df[f"{pfx}_bce"] = xb
                pool_df[f"{pfx}_cos"] = xc
                pool_df[f"{pfx}_bce_z"] = _zscore_per_mol(mids_p, xb)
                pool_df[f"{pfx}_cos_z"] = _zscore_per_mol(mids_p, xc)
        gpu_runner.telemetry["stage_timings_sec"]["pre_cap_cfp4096"] = round(time.perf_counter() - t_cp, 2)
        print(f"  [Clean Option A+] Pre-cap CleanFP-4096 done in {time.perf_counter()-t_cp:.2f}s | cache={len(ob_cache):,} | pkfp={bool(pkfp_prob_map)}", flush=True)

    pre_scores, _ = score_monotone_ranker(pool_df, cfg, allow_trees=False)
    if clean_7of11_mode and "mist_bce_z" in pool_df.columns:
        # Boost clean MIST neural FP signal during pre-cap pruning to replace dropped 1.0836 fp_bits weights
        extra_mw = float(cfg.get("clean_7of11_precap_mist_boost", 0.55))
        pre_scores = pre_scores + extra_mw * np.nan_to_num(pool_df["mist_bce_z"].to_numpy(np.float64), nan=0.0)
    if clean_7of11_mode and "cfp_bce_z" in pool_df.columns:
        extra_cw = float(cfg.get("clean_7of11_precap_cfp_boost", 0.45))
        pre_scores = pre_scores + extra_cw * np.nan_to_num(pool_df["cfp_bce_z"].to_numpy(np.float64), nan=0.0)
    pool_df["pre_gpu_score"] = pre_scores.astype(np.float32)

    # Blind `top_gpu_cap <= 112` cands/mol (80 top union + 32 diverse C3 sub-engine slots!)
    cap_k = int(cfg.get("top_gpu_cap_per_mol", 112))
    keep_idx: list[int] = []
    for m, g in pool_df.groupby("molecule_id", sort=False):
        ord_u = g.sort_values("pre_gpu_score", ascending=False, kind="mergesort")
        chosen = ord_u.index[: min(80, cap_k)].tolist()
        seen_i = set(chosen)
        _pks = pin_ik_str_by_mid.get(str(m))
        if _pks and "v13_key" in ord_u.columns:
            for ri in ord_u[ord_u["v13_key"].astype(str).str.upper().str[:14].isin(_pks)].index.tolist():
                if len(chosen) >= cap_k:
                    break
                if ri not in seen_i:
                    seen_i.add(ri)
                    chosen.append(ri)
        # Always protect top-3 direct train_c1, top-2 ExtLib, and top-5 Tier-1 bio candidates regardless of bio_prior_mode
        for pcol, pquota in (("in_train_c1", 3), ("in_extlib", 2), ("in_t1", 5)):
            if pcol in ord_u.columns:
                pcnt = 0
                for ri in ord_u[ord_u[pcol] > 0].index.tolist():
                    if len(chosen) >= cap_k or pcnt >= pquota:
                        break
                    pcnt += 1
                    if ri not in seen_i:
                        seen_i.add(ri)
                        chosen.append(ri)
        g_c3 = g[g["in_c3_shard"] == 1].sort_values("pre_gpu_score", ascending=False, kind="mergesort")
        for fk, q in (("c3_in_denovo_v4", 16), ("c3_in_vnp44m", 8), ("c3_in_s4e", 8), ("c3_in_transacyl", 8), ("c3_in_2step", 8)):
            if fk not in g_c3.columns:
                continue
            cnt = 0
            for ri in g_c3[g_c3[fk] > 0].index.tolist():
                if len(chosen) >= cap_k:
                    break
                if ri not in seen_i:
                    seen_i.add(ri)
                    chosen.append(ri)
                    cnt += 1
                    if cnt >= q:
                        break
        for ri in ord_u.index[min(80, cap_k):].tolist():
            if len(chosen) >= cap_k:
                break
            if ri not in seen_i:
                seen_i.add(ri)
                chosen.append(ri)
        keep_idx.extend(chosen)

    capped_df = pool_df.iloc[keep_idx].reset_index(drop=True).copy()
    if enable_fix_b_postcap_z:
        # Fix B (Isolated Live-vs-Training Parity): recompute the 8 Stage-A per-mol z-scores (excluding
        # nonfinite `-20.0` `fcf` sentinels to match `score_ver30_gpu_shards_anchorcv.py:104`) + `fp_blend_z`
        # strictly on the `<= 112` capped rows!
        mids_c = capped_df["molecule_id"].astype(str).to_numpy()
        for zc in ("fpv7_cos", "fpv7_bce", "fpv8m_cos", "fpv8m_bce", "dm4_cos", "dm4_bce"):
            capped_df[f"{zc}_z"] = _zscore_per_mol(mids_c, capped_df[zc].to_numpy(np.float32))
        capped_df["fcf_phys_ll_z"] = _zscore_per_mol(mids_c, capped_df["_fcf_phys_fin"].to_numpy(np.float64))
        capped_df["fcf_raw_ll_z"] = _zscore_per_mol(mids_c, capped_df["_fcf_raw_fin"].to_numpy(np.float64))
        _v7_c = 0.5 * capped_df["fpv7_bce_z"].to_numpy(np.float64) + 0.5 * capped_df["fpv7_cos_z"].to_numpy(np.float64)
        _v8_c = 0.5 * capped_df["fpv8m_bce_z"].to_numpy(np.float64) + 0.5 * capped_df["fpv8m_cos_z"].to_numpy(np.float64)
        _dm_c = 0.5 * capped_df["dm4_bce_z"].to_numpy(np.float64) + 0.5 * capped_df["dm4_cos_z"].to_numpy(np.float64)
        capped_df["fp_blend_z"] = _zscore_per_mol(mids_c, (1.00 * _v7_c + 0.90 * _v8_c + 0.95 * _dm_c) / 2.85).astype(np.float32)
    capped_df.drop(columns=["_fcf_phys_fin", "_fcf_raw_fin", "mist_bce", "mist_stan", "mist_bce_z", "mist_stan_z"], inplace=True, errors="ignore")
    print(f"  Unified pool: {len(pool_df):,} -> blind `top_gpu_cap<={cap_k}`: {len(capped_df):,} rows ({len(capped_df)/max(len(mids),1):.1f}/mol) in {time.perf_counter()-t_feat:.1f}s", flush=True)

    # Stage 5: Stage-B (`MIST` + 6 pairwise 411k models) & Optional Stage-C (Fast11 cleanly skips Stage-C!)
    sb_cols = gpu_runner.run_stage_b_pair_rerankers(
        capped_df, model_specs, fp10k_cache, fm_by_smi, em_by_smi, nm_by_mid,
        precomputed_mist=pre_mist_cache,
    )
    capped_df = pd.concat([capped_df, pd.DataFrame(sb_cols)], axis=1)
    _sb_errs = {k: v for k, v in gpu_runner.telemetry.items() if k.endswith("_error")}
    print(
        f"[Stage 5] Stage-B done in {gpu_runner.telemetry['stage_timings_sec'].get('stage_b', 0.0):.2f}s | "
        f"active={gpu_runner.telemetry['active_models']} | errors={_sb_errs}",
        flush=True,
    )
    # Stage 5b (Optional Opt-In): O(1) ~4s `ICEBERG Dict512 Atlas` Lookup (`enable_iceberg_atlas`)
    if bool(cfg.get("enable_iceberg_atlas", False)):
        at_cols = gpu_runner.run_iceberg_dict512_atlas(capped_df, model_specs, fm_by_smi)
        capped_df = pd.concat([capped_df, pd.DataFrame(at_cols)], axis=1)
        print(
            f"[Stage 5b] ICEBERG Dict512 Atlas done in {gpu_runner.telemetry['stage_timings_sec'].get('stage_b_atlas', 0.0):.2f}s | "
            f"hits={int(at_cols['atlas_has_hit'].sum())}/{len(capped_df)}",
            flush=True,
        )

    # Stage 5c (Optional Opt-In): `ver30_magma_e2a_plugin.py` (`enable_magma_e2a`)
    if bool(cfg.get("enable_magma_e2a", False)):
        t_mg = time.perf_counter()
        try:
            import ver30_magma_e2a_plugin as _mg_mod

            if hasattr(_mg_mod, "score_ver30_magma_e2a"):
                mg_cols = _mg_mod.score_ver30_magma_e2a(
                    capped_df, raw_specs=raw_specs, model_specs=model_specs, nm_by_mid=nm_by_mid, paths=paths, workers=workers
                )
            elif hasattr(_mg_mod, "run_magma_e2a_plugin"):
                mg_cols = _mg_mod.run_magma_e2a_plugin(capped_df, raw_specs, model_specs, nm_by_mid, paths)
            else:
                raise AttributeError("ver30_magma_e2a_plugin missing score_ver30_magma_e2a / run_magma_e2a_plugin")
            if isinstance(mg_cols, pd.DataFrame):
                mg_dict = {c: np.nan_to_num(mg_cols[c].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for c in mg_cols.columns if c not in ("molecule_id", "v13_key", "smiles")}
            else:
                mg_dict = {k: np.nan_to_num(np.asarray(v, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k, v in mg_cols.items()}
            capped_df = pd.concat([capped_df, pd.DataFrame(mg_dict)], axis=1)
            mg_wall = round(time.perf_counter() - t_mg, 2)
            gpu_runner.telemetry["active_models"].append(f"MAGMA-E2A({len(mg_dict)}cols)")
            gpu_runner.telemetry["magma_e2a_wall_s"] = mg_wall
            gpu_runner.telemetry["magma_e2a_error"] = None
            gpu_runner.telemetry["stage_timings_sec"]["stage_b_magma_e2a"] = mg_wall
            print(f"[Stage 5c] MAGMA-E2A plugin done in {mg_wall:.2f}s | cols={len(mg_dict)}", flush=True)
        except Exception as exc:
            gpu_runner.telemetry["magma_e2a_error"] = f"{exc.__class__.__name__}: {exc}"
            print(f"  [STAGE 5c ERROR] MAGMA-E2A: {exc!r}", flush=True)
            raise

    # Stage 5d (Optional Opt-In): Stage-C Heavy Forward Simulators (`enable_glacier_top16` or `enable_stage_c_sim`)
    enable_gl16 = bool(cfg.get("enable_glacier_top16", False))
    enable_sc = bool(cfg.get("enable_stage_c_sim", False)) or enable_gl16
    stage_c_k = int(cfg.get("stage_c_heavy_phys_top_k", 16 if enable_gl16 else 0))
    if enable_sc and stage_c_k > 0:
        run_gl = bool(cfg.get("stage_c_run_glacier", True))
        run_ice = bool(cfg.get("stage_c_run_iceberg", not enable_gl16))
        mid_scores, _ = score_monotone_ranker(capped_df, cfg, allow_trees=False)
        sc_cols = gpu_runner.run_stage_c_heavy_physics_top32(
            capped_df, mid_scores, model_specs, nm_by_mid,
            top_k=stage_c_k,
            run_glacier=run_gl,
            run_iceberg=run_ice,
            casmi_pkg_root=_THIS_DIR,
        )
        capped_df = pd.concat([capped_df, pd.DataFrame(sc_cols)], axis=1)
    else:
        gpu_runner.telemetry["skipped_models"].append("Stage-C(Fast11:enable_stage_c_sim=False)")
        gpu_runner.telemetry["stage_timings_sec"]["stage_c"] = 0.0

    # Stage 5e (Optional Opt-In): Clean-Room FIORA-v2 Bond-Cleavage Forward-Spectrum Scorer
    if bool(cfg.get("clean_fiora_v2_enabled", False)):
        if mock_gpu:
            for _fc in (
                "fiora_wcos", "fiora_ent", "fiora_cov", "fiora_blend",
                "fiora_wcos_z", "fiora_ent_z", "fiora_cov_z", "fiora_blend_z",
                "fiora_blend_z_m2", "sf_z_fiora", "sf_m2_fiora",
            ):
                if _fc not in capped_df.columns:
                    capped_df[_fc] = np.zeros(len(capped_df), dtype=np.float32)
            gpu_runner.telemetry["active_models"].append("FIORA-v2(mock_gpu)")
            gpu_runner.telemetry["stage_timings_sec"]["stage_b_fiora_v2"] = 0.0
        else:
            from clean_fiora_v2_infer import discover_fiora_v2_dir, score_fiora_v2_pool

            _fv_tag = str(cfg.get("clean_fiora_v2_tag", "best"))
            _fv_dir = discover_fiora_v2_dir(cfg.get("clean_fiora_v2_dir"), tag=_fv_tag)
            if _fv_dir is None:
                raise FileNotFoundError(f"clean_fiora_v2_enabled=True but no FIORA-v2 ckpts (*_{_fv_tag}_fp16.pt) found")
            _fv_folds = cfg.get("clean_fiora_v2_folds")
            if _fv_folds is not None:
                _fv_folds = [int(x) for x in _fv_folds]
            _fv_cols, _fv_info = score_fiora_v2_pool(
                capped_df,
                raw_specs,
                ckpt_dir=_fv_dir,
                device=device,
                tag=_fv_tag,
                folds=_fv_folds,
                batch_size=int(cfg.get("clean_fiora_v2_batch_size", 256)),
                max_specs=int(cfg.get("clean_fiora_v2_max_specs", 12)),
                formulas_by_smi=fm_by_smi,
            )
            if bool(cfg.get("clean_fiora_v2_require_5f", False)):
                assert int(_fv_info["n_models"]) == 5, f"Expected 5 FIORA-v2 folds, loaded {_fv_info['folds']}"
            _drop_ex = [c for c in _fv_cols if c in capped_df.columns]
            if _drop_ex:
                capped_df = capped_df.drop(columns=_drop_ex)
            capped_df = pd.concat([capped_df, pd.DataFrame(_fv_cols)], axis=1)
            gpu_runner.telemetry["active_models"].append(f"FIORA-v2({_fv_info['n_models']}f,{_fv_tag})")
            gpu_runner.telemetry["fiora_v2_info"] = _fv_info
            gpu_runner.telemetry["stage_timings_sec"]["stage_b_fiora_v2"] = _fv_info["wall_sec"]
            print(
                f"[Stage 5e] FIORA-v2 done in {_fv_info['wall_sec']:.2f}s | folds={_fv_info['folds']} "
                f"pairs={_fv_info['n_unique_pairs']:,} std_bl_z={_fv_info['std_blend_z']:.4f} nz={_fv_info['nz_blend']:.4f}",
                flush=True,
            )

    # Stage 5f (Optional Opt-In): Clean-Room Pure-Bayes 6,311-bit Candidate Scorer
    if bool(cfg.get("clean_pb6311_enabled", False)) and bool(cfg.get("clean_pb6311_stage5_enabled", True)):
        if mock_gpu:
            for _pc in (
                "pkpb_63", "pkpb_63_z", "pkpb_63_m2",
                "fpnet_pb2_63", "fpnet_pb2_63_z", "fpnet_pb2_63_m2",
                "dreams_63", "dreams_63_z", "dreams_63_m2",
                "pb_ens_63", "pb_ens_63_z", "pb_ens_63_m2",
                "sf_z_pb_ens", "sf_m2_pb_ens",
            ):
                if _pc not in capped_df.columns:
                    capped_df[_pc] = np.zeros(len(capped_df), dtype=np.float32)
            gpu_runner.telemetry["stage_timings_sec"]["stage_b_pb6311_pool"] = 0.0
        elif pb_ens_map:
            from clean_pb6311_infer import score_pb6311_pool

            _pb_cols, _pb_pool_info = score_pb6311_pool(
                capped_df, pb_per_fam, pb_ens_map, formulas_by_smi=fm_by_smi,
            )
            _drop_ex = [c for c in _pb_cols if c in capped_df.columns]
            if _drop_ex:
                capped_df = capped_df.drop(columns=_drop_ex)
            capped_df = pd.concat([capped_df, pd.DataFrame(_pb_cols)], axis=1)
            gpu_runner.telemetry["pb6311_pool_info"] = _pb_pool_info
            gpu_runner.telemetry["stage_timings_sec"]["stage_b_pb6311_pool"] = _pb_pool_info["wall_sec"]
            print(
                f"[Stage 5f] PB6311 pool done in {_pb_pool_info['wall_sec']:.2f}s | "
                f"fams={_pb_pool_info['families_active']} pairs={_pb_pool_info['n_unique_pairs']:,} "
                f"std_ens_z={_pb_pool_info['std_pb_ens_z']:.4f}",
                flush=True,
            )

    # Stage 6: Within-Molecule Monotone Margin Features (v1+v2) + Multi-Objective Ranker Ensemble + Audit!
    t6 = time.perf_counter()
    from ver30_margin_features import add_ver30_margin_features_inplace
    add_ver30_margin_features_inplace(
        capped_df,
        include_sim=bool(enable_sc and stage_c_k > 0),
        enable_v2_features=bool(cfg.get("enable_v2_margin_features", True)),
        formulas_by_smi=fm_by_smi,
    )
    final_scores, ranker_info = score_monotone_ranker(
        capped_df, cfg, ranker_dir=ranker_dir, allow_trees=True, formulas_by_smi=fm_by_smi
    )
    capped_df["final_score"] = final_scores.astype(np.float32)
    if save_pool_parquet is not None:
        save_pool_parquet.parent.mkdir(parents=True, exist_ok=True)
        capped_df.to_parquet(save_pool_parquet, index=False)

    # Identify S1 `train_c1` hard-locked molecules (NEVER overridden by ExtLib lock or UNIQ 1.1!)
    s1_lock_cfg = ranker_info.get("s1_train_c1_lock") or {"enabled": True, "cos_thresh": 0.95, "m2_thresh": 0.03}
    s1_locked_mids: set[str] = set()
    if bool(s1_lock_cfg.get("enabled", True)) and "train_c1_max_cos" in capped_df.columns and "train_c1_max_cos_m2" in capped_df.columns:
        tr_c_s = pd.to_numeric(capped_df["train_c1_max_cos"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        tr_m2_s = pd.to_numeric(capped_df["train_c1_max_cos_m2"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        lck_mask = (tr_c_s >= float(s1_lock_cfg.get("cos_thresh", 0.95))) & (tr_m2_s >= float(s1_lock_cfg.get("m2_thresh", 0.03)))
        s1_locked_mids = set(capped_df.loc[lck_mask, "molecule_id"].astype(str).tolist())

    vk_to_smi: dict[tuple[str, str], str] = {}
    cands_for_hung: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in capped_df.itertuples(index=False):
        ms = str(r.molecule_id)
        vk = str(r.v13_key)
        vk_to_smi[(ms, vk)] = str(r.smiles)
        cands_for_hung[ms].append((vk, float(r.final_score)))

    # P1: Opt-in 2-Tier Zero-FP `ExtLib` Lock (`off`, `g9_strict`, `g1_balanced`)!
    # Pin rule: promote c* to Rank 1 & pin previous Rank 1 strictly at Rank 2; NEVER override an S1 train_c1 lock!
    extlib_lock_mode = str(cfg.get("extlib_lock_mode", "off")).strip().lower()
    extlib_lock_hits = 0
    extlib_lock_r1_flips = 0
    extlib_locked_mids: set[str] = set()
    if extlib_lock_mode in ("g9_strict", "g1_balanced"):
        for m in mids:
            if m in s1_locked_mids:
                continue
            eh0 = ext_top_hit_by_mid.get(m)
            if not eh0:
                continue
            is_x = int(eh0.get("extlib_is_cross", 1))
            cos_v = float(eh0.get("extlib_cos", 0.0))
            ent_v = float(eh0.get("extlib_ent", 0.0))
            pk_v = int(eh0.get("extlib_n_peaks", 0))
            hv_v = int(eh0.get("extlib_n_heavy", 0))
            m2_v = float(eh0.get("extlib_clean_m2", 0.0))
            if extlib_lock_mode == "g9_strict":
                passed = (is_x == 0) and (cos_v >= 0.95) and (pk_v >= 6) and (hv_v >= 4) and (ent_v >= 0.80) and (m2_v >= 0.05)
            else:
                passed = (is_x == 0) and (cos_v >= 0.85) and (pk_v >= 6) and (hv_v >= 4) and (m2_v >= 0.03)
            if not passed:
                continue
            # Resolve exact official taut1000 v13_key matching capped_df!
            target_vk = taut_cache.get(eh0.get("smiles", ""), "") or str(eh0.get("v13_key_ref", ""))
            mlist = cands_for_hung.get(m, [])
            if not mlist or not target_vk:
                continue
            idx_hit = next((i for i, (vk_i, _) in enumerate(mlist) if vk_i == target_vk), None)
            if idx_hit is None:
                continue
            extlib_lock_hits += 1
            extlib_locked_mids.add(m)
            cur_top_idx = max(range(len(mlist)), key=lambda i: mlist[i][1])
            s_max = float(mlist[cur_top_idx][1])
            if cur_top_idx != idx_hit:
                extlib_lock_r1_flips += 1
                # Setting ONLY c*'s score strictly above s_max guarantees c* -> Rank 1 and old Rank 1 -> Rank 2!
                mlist[idx_hit] = (target_vk, s_max + 1.50 * cos_v)

    # Standalone Secondary Direct-Match `ExtLib` Lock (`secondary_extlib_lock_mode == "single_pair_strict"`):
    # Runs AFTER `sub3` finishes scoring using a 100% SEPARATE `B_DEDUP` (`520,399`-spec) CleanExtLibCrossAdduct!
    # Leaves main D8 ExtLib, analog parents, candidate pool, and pre-lock `sub3` scores BIT-EXACT UNCHANGED.
    sec_extlib_n_raw = sec_extlib_n_dedup_dropped = sec_extlib_n_clean = 0
    sec_extlib_lock_hits = 0
    sec_extlib_lock_in_pool = 0
    sec_extlib_lock_r1_flips = 0
    sec_extlib_locked_mids: set[str] = set()
    sec_extlib_thresholds: dict[str, Any] = {}
    if secondary_extlib_lock_mode == "single_pair_strict" and paths["extlib_npz"] is not None:
        sec_min_cos = float(cfg.get("secondary_extlib_min_cos", 0.95))
        sec_min_ent = float(cfg.get("secondary_extlib_min_ent", 0.80))
        sec_min_peaks = int(cfg.get("secondary_extlib_min_peaks", 6))
        sec_min_heavy = int(cfg.get("secondary_extlib_min_heavy", 4))
        sec_min_margin = float(cfg.get("secondary_extlib_min_margin", 0.05))
        sec_extlib_thresholds = {
            "min_cos": sec_min_cos,
            "min_ent": sec_min_ent,
            "min_peaks": sec_min_peaks,
            "min_heavy": sec_min_heavy,
            "min_margin": sec_min_margin,
        }
        t_secl = time.perf_counter()
        sec_ext_eng = CleanExtLibCrossAdduct(
            paths["extlib_npz"],
            exclude_enveda180_source=True,
            build_analog_inv_index=False,
            dedup_multi_v13=True,
        )
        sec_extlib_n_raw = int(getattr(sec_ext_eng, "extlib_n_raw", 0))
        sec_extlib_n_dedup_dropped = int(getattr(sec_ext_eng, "extlib_n_dedup_dropped", 0))
        sec_extlib_n_clean = int(getattr(sec_ext_eng, "extlib_n_clean", 0))
        for m in mids:
            if m in s1_locked_mids:
                continue
            hit = sec_ext_eng.query_direct_single_pair_lock(
                raw_specs[m],
                qp_by_mid[m].nm_cal,
                nm_ppm=14.0,
                min_cos=sec_min_cos,
                min_ent=sec_min_ent,
                min_peaks=sec_min_peaks,
                min_heavy=sec_min_heavy,
                min_margin=sec_min_margin,
            )
            if hit is None:
                continue
            sec_extlib_lock_hits += 1
            hit_cs = _canon_smiles(str(hit.get("smiles", "")))
            target_vk = taut_cache.get(hit_cs, "") or str(hit.get("v13_key", ""))
            mlist = cands_for_hung.get(m, [])
            if not mlist or not target_vk:
                continue
            idx_hit = next((i for i, (vk_i, _) in enumerate(mlist) if vk_i == target_vk), None)
            if idx_hit is None:
                # Strictly promote ONLY an already-capped candidate key (never inject unranked keys!)
                continue
            sec_extlib_lock_in_pool += 1
            sec_extlib_locked_mids.add(m)
            cur_top_idx = max(range(len(mlist)), key=lambda i: mlist[i][1])
            s_max = float(mlist[cur_top_idx][1])
            if cur_top_idx != idx_hit:
                sec_extlib_lock_r1_flips += 1
                # Promote c* strictly above s_max -> c* becomes Rank 1 and old Rank 1 is pinned strictly at Rank 2!
                mlist[idx_hit] = (target_vk, s_max + 1.50 * float(hit["d_cos"]))
        print(
            f"[Stage 6b] Secondary B_DEDUP ExtLib lock ({secondary_extlib_lock_mode}) done in {time.perf_counter()-t_secl:.2f}s | "
            f"specs={sec_extlib_n_raw}->{sec_extlib_n_clean} (dropped={sec_extlib_n_dedup_dropped}) | "
            f"hits={sec_extlib_lock_hits} | in_pool={sec_extlib_lock_in_pool} | r1_flips={sec_extlib_lock_r1_flips} | "
            f"thr={sec_extlib_thresholds}",
            flush=True,
        )

    hard_owner_mids = s1_locked_mids | extlib_locked_mids | sec_extlib_locked_mids
    if save_pool_parquet is not None:
        capped_df["hard_locked"] = capped_df["molecule_id"].astype(str).isin(hard_owner_mids)
        if extlib_lock_r1_flips > 0 or sec_extlib_lock_r1_flips > 0:
            _lck_scores: dict[tuple[str, str], float] = {}
            for _lm in (extlib_locked_mids | sec_extlib_locked_mids):
                for _vk_l, _sc_l in cands_for_hung.get(_lm, ()):
                    _lck_scores[(_lm, _vk_l)] = float(_sc_l)
            _m_col = capped_df["molecule_id"].astype(str).tolist()
            _v_col = capped_df["v13_key"].astype(str).tolist()
            _f_arr = capped_df["final_score"].to_numpy(dtype=np.float32, copy=True)
            for _ri, (_mm, _vv) in enumerate(zip(_m_col, _v_col)):
                _nv = _lck_scores.get((_mm, _vv))
                if _nv is not None:
                    _f_arr[_ri] = np.float32(_nv)
            capped_df["final_score"] = _f_arr
        _tmp_pq = save_pool_parquet.with_name(save_pool_parquet.name + ".tmp")
        capped_df.to_parquet(_tmp_pq, index=False)
        _tmp_pq.replace(save_pool_parquet)
        if hard_owner_mids:
            _lck_p = save_pool_parquet.parent / "locked_ids.json"
            _lck_tmp = _lck_p.with_name(_lck_p.name + ".tmp")
            _lck_tmp.write_text(json.dumps({"locked_ids": sorted(hard_owner_mids)}) + "\n", encoding="utf-8")
            _lck_tmp.replace(_lck_p)
    uniq_mode = str(cfg.get("uniq_mode", "off")).strip().lower()
    uniq11_stats: dict[str, Any] = {
        "uniq_mode": uniq_mode,
        "uniq11_r1_swaps": 0,
        "uniq11_collisions_before": 0,
        "uniq11_collisions_after": 0,
    }
    use_hung = bool(ranker_info.get("enable_global_hungarian_uniqueness", cfg.get("enable_global_hungarian_uniqueness", False)))
    if uniq_mode == "uniq11" and len(mids) >= 2:
        u11_keys, uniq11_stats = solve_uniq11_soft_logodds(
            mids, cands_for_hung,
            tau_own=float(cfg.get("uniq11_tau_own", 0.60)),
            delta_min=float(cfg.get("uniq11_delta_min", 0.05)),
            self_shield=float(cfg.get("uniq11_self_shield", 0.85)),
            beta=float(cfg.get("uniq11_beta", 15.0)),
            n_rounds=int(cfg.get("uniq11_n_rounds", 3)),
            hard_owner_mids=hard_owner_mids,
        )
        n_swapped = int(uniq11_stats["uniq11_r1_swaps"])
        ranked_by_mid = {
            m: [(vk, vk_to_smi.get((m, vk), "")) for vk in u11_keys[m]]
            for m in mids
        }
    elif use_hung and len(mids) >= 2:
        ures = solve_global_hungarian_uniqueness(
            mids, cands_for_hung,
            temperature=float(cfg.get("hungarian_temperature", 0.80)),
            top_k_assign=int(cfg.get("hungarian_top_k_assign", 8)),
        )
        n_swapped = sum(1 for m in mids if ures[m]["swapped_r1"])
        ranked_by_mid = {
            m: [(vk, vk_to_smi.get((m, vk), "")) for vk in ures[m]["reranked_keys"]]
            for m in mids
        }
    else:
        n_swapped = 0
        ranked_by_mid = {
            m: [
                (vk, vk_to_smi.get((m, vk), ""))
                for vk, _ in sorted(cands_for_hung[m], key=lambda x: -x[1])
            ]
            for m in mids
        }

    audit = write_and_audit_submission(
        all_test_mids, ranked_by_mid, out_csv, scored_mids=set(mids), sample_sub_path=sample_sub_active
    )
    t_s6 = time.perf_counter() - t6
    wall_s = time.perf_counter() - t_all
    feat_diag = {
        k: {
            "nonzero": int((np.nan_to_num(capped_df[k].to_numpy(dtype=np.float64), nan=0.0) != 0.0).sum()),
            "nan": int(np.isnan(capped_df[k].to_numpy(dtype=np.float64)).sum()),
        }
        for k in ("pc_pop_log", "t1_bio_prior", "in_t1", "dual_sync_bonus", "aprior_adduct_z", "aprior_bpi_z", "fpv7_bce_z", "fpv8m_bce_z", "dm4_bce_z",
                  "fp_blend_z", "fcf_phys_ll_z", "mist_bce", "mist_stan", "mist_bce_z", "sc2_score_z", "frnet_score_z",
                  "sphr_total_z", "fsub_list_z", "sgpt_total_z", "spgine_blend_z", "neural_mean_z",
                  "neural_mean_z_m2", "spec_lib_max_cos_m2", "cand_vs_core_fp8", "mist_bce_z_m2",
                  "extlib_exact_max_cos", "extlib_cos", "extlib_ent", "extlib_clean_m2",
                  "atlas_comb_z", "struct10_mean_z", "rrf_k5", "gl411_comb_z",
                  "e2a_score_z", "e2a_score_z_m2", "e2a_lib", "e2a_lib_m2", "e2a_lib_shift",
                  "e2a_spec_lib_max", "e2a_spec_lib_max_m2", "e2a_apol_z", "magma_bde_score", "magma_adduct_feas",
                  "pkpb_63_z", "fpnet_pb2_63_z", "dreams_63_z", "pb_ens_63_z", "sf_z_pb_ens",
                  "final_score")
        if k in capped_df.columns
    }
    t1_bp_vals = pd.to_numeric(capped_df["t1_bio_prior"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    t1_bp_pos = t1_bp_vals[t1_bp_vals > 0.0]
    telemetry = {
        "engine": "VER30_PURE_MIT_CLEANROOM_FAST11_MARGINS",
        "rdkit_version": rdkit.__version__,
        "on_kaggle": bool(paths["on_kaggle"]),
        "is_rerun": bool(is_rerun),
        "n_mols_total": len(all_test_mids),
        "n_mols_scored": len(mids),
        "n_mols": len(mids),
        "n_spectra": len(te_df_eval),
        "pool_rows_raw": int(len(pool_df)),
        "pool_rows_gpu_cap": int(len(capped_df)),
        "avg_cands_gpu_cap": round(float(len(capped_df) / max(len(mids), 1)), 2),
        "ranker_info": ranker_info,
        "feature_diagnostics": feat_diag,
        "extlib_n_raw": extlib_n_raw,
        "extlib_n_dedup_dropped": extlib_n_dedup_dropped,
        "extlib_n_clean": extlib_n_clean,
        "extlib_lock_mode": extlib_lock_mode,
        "extlib_lock_hits": int(extlib_lock_hits),
        "extlib_lock_r1_flips": int(extlib_lock_r1_flips),
        "secondary_extlib_lock_mode": secondary_extlib_lock_mode,
        "secondary_extlib_n_raw": sec_extlib_n_raw,
        "secondary_extlib_n_dedup_dropped": sec_extlib_n_dedup_dropped,
        "secondary_extlib_n_clean": sec_extlib_n_clean,
        "secondary_extlib_lock_hits": int(sec_extlib_lock_hits),
        "secondary_extlib_lock_in_pool": int(sec_extlib_lock_in_pool),
        "secondary_extlib_lock_r1_flips": int(sec_extlib_lock_r1_flips),
        "secondary_extlib_thresholds": sec_extlib_thresholds,
        "isolated_flags": {
            "bio_prior_mode": bio_prior_mode,
            "stage3_tier1_top_k": int(t1_top_k_cfg),
            "extlib_dedup_multi_v13": bool(extlib_dedup_main),
            "enable_ppm_selfcal": bool(enable_ppm_selfcal),
            "enable_fix_cd_parity": bool(enable_fix_cd_parity),
            "enable_fix_b_postcap_z": bool(enable_fix_b_postcap_z),
            "secondary_extlib_lock_mode": secondary_extlib_lock_mode,
            "extlib_lock_mode": extlib_lock_mode,
            "uniq_mode": uniq_mode,
        },
        "t1_top_k": int(t1_top_k_cfg),
        "t1_truncated_mols": int(t1_truncated_mols),
        "t1_v13_backfill_rows": int(t1_v13_backfill_rows),
        "t1_bio_prior_p50_pos": round(float(np.median(t1_bp_pos)), 3) if len(t1_bp_pos) > 0 else 0.0,
        "t1_bio_prior_p90_pos": round(float(np.percentile(t1_bp_pos, 90)), 3) if len(t1_bp_pos) > 0 else 0.0,
        "t1_bio_prior_max": round(float(np.max(t1_bp_vals)), 3) if len(t1_bp_vals) > 0 else 0.0,
        "hungarian_r1_swaps": int(n_swapped),
        "uniq11_r1_swaps": int(uniq11_stats.get("uniq11_r1_swaps", 0)),
        "uniq11_collisions_before": int(uniq11_stats.get("uniq11_collisions_before", 0)),
        "uniq11_collisions_after": int(uniq11_stats.get("uniq11_collisions_after", 0)),
        "uniq11_stats": uniq11_stats,
        "ppm_anchors_count": len(anchor_masses),
        "ppm_calibrated_offsets": {f"{k[0]}_{k[1]}": round(float(v), 3) for k, v in ppm_offsets.items()},
        "ppm_applied_pos": ppm_applied_pos,
        "ppm_applied_neg": ppm_applied_neg,
        "ppm_applied_by_adduct": ppm_applied_by_adduct,
        "gpu_telemetry": gpu_runner.telemetry,
        "stage_timings_sec": {
            "stage1_physics": round(t_s1, 2),
            "stage2_encoders": gpu_runner.telemetry["stage_timings_sec"].get("stage_a", 0.0),
            "stage3_core_recall": round(t_s3, 2),
            "stage4_c3_analog": round(t_s4, 2),
            "stage5_gpu_b": gpu_runner.telemetry["stage_timings_sec"].get("stage_b", 0.0),
            "stage5_gpu_c": gpu_runner.telemetry["stage_timings_sec"].get("stage_c", 0.0),
            "stage6_rank_hungarian_write": round(t_s6, 2),
            "total_wall_sec": round(wall_s, 2),
        },
        "submission_audit": audit,
    }
    telem_p = out_csv.with_suffix(".telemetry.json")
    telem_p.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print("=" * 100, flush=True)
    print(f"[VER30 DONE] {audit['n_mols']} mols x 25 = {audit['n_rows']} rows | 0 invalid | 0 dup | swaps={n_swapped} | ranker={ranker_info} | wall={wall_s:.1f}s", flush=True)
    print(f"  Submission: {out_csv}", flush=True)
    print(f"  Telemetry:  {telem_p}", flush=True)
    print("=" * 100, flush=True)
    return telemetry


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-MIT Clean-Room VER30 Kaggle Inference Engine")
    ap.add_argument("--test-parquet", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, default=Path("submission.csv"))
    ap.add_argument("--config", type=Path, default=_THIS_DIR / "ver30_ranker_config.json")
    ap.add_argument("--ranker-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--mock-gpu", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-mols", type=int, default=None)
    ap.add_argument("--hard-deadline-hours", type=float, default=8.2)
    args = ap.parse_args()

    run_ver30_clean_inference(
        test_parquet=args.test_parquet,
        out_csv=args.out_csv,
        config_path=args.config,
        ranker_dir=args.ranker_dir,
        device=args.device,
        mock_gpu=args.mock_gpu,
        workers=args.workers,
        max_mols=args.max_mols,
        hard_deadline_hours=args.hard_deadline_hours,
    )


if __name__ == "__main__":
    main()
