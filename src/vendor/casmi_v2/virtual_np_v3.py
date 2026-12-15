#!/usr/bin/env python3
"""Clean-Room MIT `Virtual NP v3` — `Δm`-Directed Biosynthetic Synthesis from `2.5M` Open Spectra + `1.13M` Known NPs.

Combines three synergistic clean-room channels to crack World-3 (`C3_NOVEL`, brand-new natural products
absent from ALL databases) in `< 0.4s/mol` on CPU (0 extra Kaggle disk space!):

  1. **Channel 1 — Spectral Analog Retrieval over `2.49M` Open Spectra (`open_spectral_index.npz`):**
     - Queries the existing `368,197`-representative inverted peak + neutral-loss index (`|Δm| <= 350 Da` —
       widened from `200 Da` to capture dihexosides `+324.11`, rutinosides `+308.11`, malonyl-hexosides `+248.05`,
       and sinapoyl `+206.06`!).
     - Scores exact Numba Modified Cosine + Neutral-Loss Cosine and passes BOTH reference & query MS2 peaks
       into `EnzymaticDeltaEngine.synthesize_directed` for **first-principles fragment-shift regioisomer localization**!
  2. **Channel 2 — Mass-Bridging Structural Neighbor Retrieval over `1.135M` Known NPs (`tier1_v30_pure_bio.parquet`):**
     - Binary-searches the mass-sorted `1.135M` Pure-Bio catalog at all exact `M_query - Δm_r` enzymatic shifts
       (`< 1.5 ms/mol` via `np.searchsorted`), ranking candidate parents by:
         (a) Optional `DreaMS-v4` / `FPNet` predicted fingerprint cosine (`score_parents_fn`), AND/OR
         (b) Structural Morgan2048 Tanimoto to the top Channel-1 spectral analogs (bridging unmeasured
             COCONUT/LOTUS/NPAtlas intermediates that sit 1 enzymatic step away from the brand-new C3 target!)
         + biological NP popularity prior!
  3. **Channel 3 — Optional Test-Time `PathwayNet` Candidate Fusion:**
     - Cleanly fuses `PathwayNet` test-set biosynthetic neighbors with multi-source consensus triangulation
       (when independent library analogs, bio-pool intermediates, AND test-set cousins converge on the same `ik14`!).

License: MIT (100% clean-room Path-A Sovereign implementation; ZERO import-time GPU side effects).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from .enzymatic_delta_v3 import (
    DirectedProduct,
    EnzymaticDeltaEngine,
    RXN120_BY_ID,
    align_unshifted_and_shifted_peaks_nb,
)
from .pathway_net import (
    PathwayCandidate,
    _merge_mol_mode_spectra,
    neutral_loss_cosine_nb,
    prep_modcos_peaks_nb,
)

RDLogger.DisableLog("rdApp.*")

_MORGAN2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ---------------------------------------------------------------------------
# 1. Data Structures
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class SpectralAnalogHit:
    ref_sidx: int
    v13_key: str
    smiles: str
    exact_mass: float
    dm: float                 # target_nm - ref_nm
    mod_cos: float
    nl_cos: float
    n_matched: int
    mode: int
    is_1step: bool
    is_2step: bool
    ref_mz: np.ndarray
    ref_w: np.ndarray
    ref_prec: float


@dataclass(slots=True)
class BioParentHit:
    v13_key: str
    smiles: str
    exact_mass: float
    dm: float
    sim_score: float          # FP cosine or max Tanimoto to spectral analogs
    bio_prior: float          # log popularity / NP-likeness score
    rank_score: float


@dataclass(slots=True)
class VirtualNPV3Candidate:
    smiles: str
    ik14: str
    exact_mass: float
    ppm_err: float
    score: float
    best_mod_cos: float
    best_loc_score: float
    best_rxn_prior: float
    best_diag_bonus: float
    best_bio_sim: float
    n_spec_parents: int
    n_bio_parents: int
    n_pathway_parents: int
    sources: tuple[str, ...]
    rxn_names: tuple[str, ...]


@dataclass
class VirtualNPV3MolResult:
    candidates: list[VirtualNPV3Candidate]
    n_spec_analogs: int
    n_bio_parents: int
    n_pathway_cands: int
    elapsed_sec: float
    stage_ms: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 2. Channel 1: Fast Open Spectral Analog Retriever (`2.49M` Open Spectra!)
# ---------------------------------------------------------------------------
class OpenSpectralAnalogRetriever:
    """Queries existing `open_spectral_index.npz` (`368,197` analog reps) in ~10-25 ms/mol with `|Δm| <= 350 Da`."""

    def __init__(
        self,
        spec_lib_dir: str | Path,
        *,
        engine: EnzymaticDeltaEngine | None = None,
    ) -> None:
        sd = Path(spec_lib_dir)
        idx_p = sd / "open_spectral_index.npz"
        st_p = sd / "open_spectral_structs.parquet"
        assert idx_p.is_file(), f"Missing open_spectral_index.npz at {idx_p}"
        assert st_p.is_file(), f"Missing open_spectral_structs.parquet at {st_p}"

        self.engine = engine if engine is not None else EnzymaticDeltaEngine(enable_2step=True)
        st = pd.read_parquet(st_p)
        self.sidx_v13: list[str] = [str(k).strip().upper()[:14] for k in st["v13_key"].tolist()]
        self.sidx_smiles: list[str] = [str(s) for s in st["smiles"].tolist()]
        self.sidx_mass: np.ndarray = st["exact_mass"].to_numpy(dtype=np.float64)

        with np.load(idx_p, allow_pickle=False) as z:
            self.analog_spec_ids = np.asarray(z["analog_spec_ids"], dtype=np.int32)
            self.inv_indptr = np.asarray(z["inv_indptr"], dtype=np.int64)
            self.inv_postings = np.asarray(z["inv_postings"], dtype=np.int32)
            # Slice per-analog metadata directly (compact RAM!)
            asids = self.analog_spec_ids
            self.a_ref_sidx = np.asarray(z["ref_sidx"][asids], dtype=np.int32)
            self.a_nm = np.asarray(z["nm"][asids], dtype=np.float64)
            self.a_prec = np.asarray(z["prec"][asids], dtype=np.float64)
            self.a_mode = np.asarray(z["mode"][asids], dtype=np.int8)
            self.indptr = np.asarray(z["indptr"], dtype=np.int64)
            self.mz_x10000 = np.asarray(z["mz_x10000"], dtype=np.int32)
            self.p_u16 = np.asarray(z["p_u16"], dtype=np.uint16)

        self._spec_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def _get_ref_spec(self, apos: int) -> tuple[np.ndarray, np.ndarray, float]:
        ent = self._spec_cache.get(apos)
        if ent is None:
            sid = int(self.analog_spec_ids[apos])
            p0, p1 = int(self.indptr[sid]), int(self.indptr[sid + 1])
            rm = self.mz_x10000[p0:p1].astype(np.float64) * 1e-4
            rp = self.p_u16[p0:p1].astype(np.float64) * (1.0 / 65535.0)
            rprec = float(self.a_prec[apos])
            r_nm = float(self.a_nm[apos])
            r_md = int(self.a_mode[apos])
            cm, cw = prep_modcos_peaks_nb(rm, rp, rprec, max_peaks=48)
            eff_prec = (r_nm + (1.007276466812 if r_md > 0 else -1.007276466812)) if r_nm > 20.0 else rprec
            ent = (cm, cw, eff_prec)
            if len(self._spec_cache) > 50_000:
                self._spec_cache.clear()
            self._spec_cache[apos] = ent
        return ent

    def query_analogs(
        self,
        mol_nm: float,
        mode_specs: dict[int, tuple[np.ndarray, np.ndarray, float]],
        *,
        exclude_v13: set[str] | frozenset[str] | None = None,
        max_abs_dm: float = 350.0,
        shortlist_k: int = 350,
        top_k: int = 50,
        min_mod_cos: float = 0.28,
        min_matched: int = 3,
        tol_da: float = 0.015,
        bio_dm_tol_da: float = 0.010,
    ) -> list[SpectralAnalogHit]:
        """Retrieve top-K shifted spectral analogs (with reference MS2 peaks for fragment-shift localization!)."""
        if mol_nm <= 20.0 or not mode_specs:
            return []
        excl = exclude_v13 or frozenset()
        n_a = len(self.analog_spec_ids)
        votes = np.zeros(n_a, dtype=np.int16)
        n_bins = len(self.inv_indptr) - 1

        for md, (qm, qw, qprec) in mode_specs.items():
            if len(qm) == 0:
                continue
            top_i = np.argsort(-qw)[:18] if len(qw) > 18 else np.arange(len(qw))
            queried: set[int] = set()
            for ti in top_i:
                mv = float(qm[ti])
                bp = int(round(mv * 20.0))
                for db in (-1, 0, 1):
                    bu = bp + db
                    if 0 <= bu <= 24000 and bu not in queried:
                        queried.add(bu)
                        p0, p1 = int(self.inv_indptr[bu]), int(self.inv_indptr[bu + 1])
                        if p1 > p0:
                            votes[self.inv_postings[p0:p1]] += 1
                nlv = qprec - mv
                if nlv >= 2.0:
                    bn = 24001 + int(round(nlv * 20.0))
                    for db in (-1, 0, 1):
                        bu = bn + db
                        if 24001 <= bu < n_bins and bu not in queried:
                            queried.add(bu)
                            p0, p1 = int(self.inv_indptr[bu]), int(self.inv_indptr[bu + 1])
                            if p1 > p0:
                                votes[self.inv_postings[p0:p1]] += 1

        cand_pos = np.flatnonzero(votes >= 2)
        if len(cand_pos) == 0:
            return []
        # Pre-filter by |Δm| <= max_abs_dm BEFORE sorting top-shortlist_k so high-mass-shift analogs aren't evicted!
        dm_arr = mol_nm - self.a_nm[cand_pos]
        dm_ok = np.abs(dm_arr) <= max_abs_dm
        cand_pos = cand_pos[dm_ok]
        if len(cand_pos) == 0:
            return []

        if len(cand_pos) > shortlist_k:
            # Slight vote boost for exact 1-step enzymatic Δm analogs so they always make the shortlist!
            v_sc = votes[cand_pos].astype(np.float32)
            dm_sub = mol_nm - self.a_nm[cand_pos]
            # Vectorized fast 1-step Δm check against unique 1-step deltas
            d_uniq = self.engine.unique_step1_deltas
            idx_n = np.clip(np.searchsorted(d_uniq, dm_sub), 0, len(d_uniq) - 1)
            idx_p = np.clip(idx_n - 1, 0, len(d_uniq) - 1)
            near_1s = (np.abs(dm_sub - d_uniq[idx_n]) <= bio_dm_tol_da) | (np.abs(dm_sub - d_uniq[idx_p]) <= bio_dm_tol_da)
            v_sc = v_sc + np.where(near_1s, 3.5, 0.0)
            top_v = np.argpartition(-v_sc, shortlist_k)[:shortlist_k]
            cand_pos = cand_pos[top_v]

        best_by_v13: dict[str, SpectralAnalogHit] = {}
        for apos_i in cand_pos.tolist():
            r_md = int(self.a_mode[apos_i])
            q_ent = mode_specs.get(r_md)
            if q_ent is None:
                continue
            sidx = int(self.a_ref_sidx[apos_i])
            if sidx < 0 or sidx >= len(self.sidx_v13):
                continue
            vk = self.sidx_v13[sidx]
            if vk in excl:
                continue
            rm, rw, rprec = self._get_ref_spec(apos_i)
            if len(rm) < 3:
                continue
            qm, qw, qprec = q_ent
            mcos, n_m, _, _, _, _ = align_unshifted_and_shifted_peaks_nb(
                rm, rw, rprec, qm, qw, qprec, tol_da=tol_da,
            )
            if mcos < min_mod_cos or n_m < min_matched:
                continue
            nlcos, _ = neutral_loss_cosine_nb(rm, rw, rprec, qm, qw, qprec, tol_da=tol_da)
            r_nm = float(self.sidx_mass[sidx])
            dm = mol_nm - r_nm
            is_1s = self.engine.is_enzymatic_delta(dm, tol_da=bio_dm_tol_da, include_2step=False)
            is_2s = (not is_1s) and self.engine.is_enzymatic_delta(dm, tol_da=bio_dm_tol_da, include_2step=True)
            hit = SpectralAnalogHit(
                ref_sidx=sidx,
                v13_key=vk,
                smiles=self.sidx_smiles[sidx],
                exact_mass=r_nm,
                dm=dm,
                mod_cos=round(float(mcos), 4),
                nl_cos=round(float(nlcos), 4),
                n_matched=int(n_m),
                mode=r_md,
                is_1step=is_1s,
                is_2step=is_2s,
                ref_mz=rm,
                ref_w=rw,
                ref_prec=rprec,
            )
            prev = best_by_v13.get(vk)
            if prev is None or hit.mod_cos > prev.mod_cos:
                best_by_v13[vk] = hit

        # Prioritize analogs with exact enzymatic Δm + high modified cosine!
        ranked = sorted(
            best_by_v13.values(),
            key=lambda h: -(h.mod_cos + 0.15 * h.nl_cos + (0.14 if h.is_1step else (0.06 if h.is_2step else 0.0))),
        )
        return ranked[:top_k]


# ---------------------------------------------------------------------------
# 3. Channel 2: Mass-Bridging Known-NP Structural Neighbor Retriever (`1.135M` Pure-Bio!)
# ---------------------------------------------------------------------------
class BioPoolDeltaNeighborRetriever:
    """O(log N) mass-bridging parent retriever over `1.135M` known NPs (`tier1_v30_pure_bio.parquet`)."""

    def __init__(
        self,
        tier1_bio_parquet: str | Path,
        *,
        engine: EnzymaticDeltaEngine | None = None,
        drop_train_only: bool = False,
    ) -> None:
        p = Path(tier1_bio_parquet)
        assert p.is_file(), f"Missing Tier-1 pure-bio parquet: {p}"
        self.engine = engine if engine is not None else EnzymaticDeltaEngine(enable_2step=True)

        cols_want = ["v13_key", "smiles", "exact_mass", "in_open_np", "in_lotus", "in_coconut", "n_organisms", "log1p_sid"]
        df = pd.read_parquet(p)
        avail = set(df.columns)
        if drop_train_only and "in_train" in avail:
            bcols = [c for c in ("in_open_np", "in_coconut", "in_npatlas", "in_lipidmaps", "in_chebi", "in_lotus", "in_pubchemlite") if c in avail]
            if bcols:
                n_raw = len(df)
                keep = ~((df["in_train"].to_numpy() == 1) & (df[bcols].to_numpy().sum(axis=1) == 0))
                df = df.loc[keep].reset_index(drop=True)
                print(f"  [BioPoolDelta] drop_train_only=True: {n_raw:,} -> {len(df):,} rows (dropped {n_raw - len(df):,} TRAIN_ONLY)", flush=True)
        mass = df["exact_mass"].to_numpy(dtype=np.float64)
        ord_m = np.argsort(mass, kind="mergesort")
        self.mass = mass[ord_m]
        self.v13 = [str(k).strip().upper()[:14] for k in df["v13_key"].iloc[ord_m].tolist()]
        self.smiles = [str(s) for s in df["smiles"].iloc[ord_m].tolist()]

        # Pure biological NP richness prior (0% train/holdout leakage!)
        bio_pr = np.zeros(len(ord_m), dtype=np.float32)
        if "in_open_np" in avail:
            bio_pr += 0.45 * df["in_open_np"].to_numpy(dtype=np.float32)[ord_m]
        if "in_lotus" in avail:
            bio_pr += 0.40 * df["in_lotus"].to_numpy(dtype=np.float32)[ord_m]
        if "in_coconut" in avail:
            bio_pr += 0.30 * df["in_coconut"].to_numpy(dtype=np.float32)[ord_m]
        if "n_organisms" in avail:
            bio_pr += 0.25 * np.log1p(np.maximum(df["n_organisms"].to_numpy(dtype=np.float32)[ord_m], 0.0))
        if "log1p_sid" in avail:
            bio_pr += 0.12 * np.maximum(df["log1p_sid"].to_numpy(dtype=np.float32)[ord_m], 0.0)
        self.bio_prior = bio_pr

        # Select top high-prior 1-step exact-mass deltas (covers all major plant shifts within |Δm| <= 350 Da)
        delta_best_pr: dict[int, tuple[float, float]] = {}
        for rid, _, _, _, d in RXN120_BY_ID.values():
            if abs(d) > 350.0:
                continue
            key = int(round(d * 200.0))  # 0.005 Da bucket
            pr = float(self.engine.rxn_priors[rid])
            prev = delta_best_pr.get(key)
            if prev is None or pr > prev[1]:
                delta_best_pr[key] = (float(d), pr)
        # Keep top 48 highest-prior distinct 1-step plant deltas (always including 0.0 for isomer swaps!)
        ranked_d = sorted(delta_best_pr.values(), key=lambda x: -x[1])[:48]
        self.bridge_deltas = np.array([0.0] + [x[0] for x in ranked_d], dtype=np.float64)
        self._fp_cache: dict[str, Any] = {}

    def _get_fp(self, smi: str):
        fp = self._fp_cache.get(smi)
        if fp is None and smi not in self._fp_cache:
            m = Chem.MolFromSmiles(smi) if smi else None
            if m is not None:
                Chem.RemoveStereochemistry(m)
                fp = _MORGAN2048.GetFingerprint(m)
            if len(self._fp_cache) > 80_000:
                self._fp_cache.clear()
            self._fp_cache[smi] = fp
        return fp

    def query_mass_bridging_parents(
        self,
        mol_nm: float,
        *,
        anchor_smiles: Sequence[str] = (),
        exclude_v13: set[str] | frozenset[str] | None = None,
        ppm_tol: float = 12.0,
        max_raw_per_delta: int = 45,
        max_total_raw: int = 950,
        top_k: int = 44,
        score_parents_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> list[BioParentHit]:
        """Binary-search `1.135M` NPs at `M_query - Δm_r` and return Top-K highest-similarity parent structures!"""
        if mol_nm <= 20.0:
            return []
        excl = exclude_v13 or frozenset()
        seen_idx: dict[int, float] = {}
        # Round-robin / per-delta balanced collection so rare large-shift deltas (+162, +68, +176) aren't crowded out!
        per_delta_lists: list[list[int]] = []

        for dm in self.bridge_deltas:
            p_mass = mol_nm - float(dm)
            if p_mass < 60.0 or p_mass > 1450.0:
                continue
            da_tol = max(0.004, p_mass * ppm_tol * 1e-6)
            lo = int(np.searchsorted(self.mass, p_mass - da_tol, side="left"))
            hi = int(np.searchsorted(self.mass, p_mass + da_tol, side="right"))
            if hi <= lo:
                continue
            idxs = np.arange(lo, hi, dtype=np.int32)
            sub_pr = self.bio_prior[idxs]
            if len(idxs) > max_raw_per_delta:
                top_sub = np.argpartition(-sub_pr, max_raw_per_delta)[:max_raw_per_delta]
                idxs = idxs[top_sub]
                sub_pr = sub_pr[top_sub]
            ord_d = np.argsort(-sub_pr)
            d_keep: list[int] = []
            for idx_i in idxs[ord_d].tolist():
                if self.v13[idx_i] in excl:
                    continue
                if idx_i not in seen_idx:
                    seen_idx[idx_i] = float(mol_nm - self.mass[idx_i])
                    d_keep.append(idx_i)
            if d_keep:
                per_delta_lists.append(d_keep)

        if not seen_idx:
            return []

        if len(seen_idx) <= max_total_raw:
            raw_idxs = list(seen_idx.keys())
        else:
            # Interleave top-ranked parents across all matched enzymatic deltas so EVERY shift reaches Tanimoto scoring!
            raw_idxs = []
            rank_pos = 0
            while len(raw_idxs) < max_total_raw:
                added = False
                for dl in per_delta_lists:
                    if rank_pos < len(dl):
                        raw_idxs.append(dl[rank_pos])
                        added = True
                        if len(raw_idxs) >= max_total_raw:
                            break
                if not added:
                    break
                rank_pos += 1

        raw_smis = [self.smiles[ii] for ii in raw_idxs]
        sims = np.zeros(len(raw_idxs), dtype=np.float64)

        # 1. Optional neural FPNet / DreaMS-v4 predicted fingerprint scorer (instant GPU/CPU dot product!)
        if score_parents_fn is not None:
            try:
                ext = np.asarray(score_parents_fn(raw_smis), dtype=np.float64)
                if len(ext) == len(raw_idxs) and np.isfinite(ext).all():
                    sims = ext
            except Exception:
                pass

        # 2. Structural Tanimoto bridge to top Channel-1 spectral analogs (works 100% pure CPU with ZERO neural models!)
        anchor_fps = [fp for fp in (self._get_fp(s) for s in anchor_smiles[:12]) if fp is not None]
        if anchor_fps:
            for k_i, smi in enumerate(raw_smis):
                pfp = self._get_fp(smi)
                if pfp is None:
                    continue
                tans = DataStructs.BulkTanimotoSimilarity(pfp, anchor_fps)
                max_tan = float(max(tans)) if tans else 0.0
                if score_parents_fn is not None:
                    sims[k_i] = 0.65 * sims[k_i] + 0.35 * max_tan
                else:
                    sims[k_i] = max_tan

        hits: list[BioParentHit] = []
        for k_i, ii in enumerate(raw_idxs):
            bp = float(self.bio_prior[ii])
            sm = float(sims[k_i])
            # Filter pure-noise low-Tanimoto parents when anchor_fps exist
            if anchor_fps and score_parents_fn is None and sm < 0.22:
                continue
            r_sc = 1.60 * sm + 0.18 * bp
            hits.append(
                BioParentHit(
                    v13_key=self.v13[ii],
                    smiles=raw_smis[k_i],
                    exact_mass=float(self.mass[ii]),
                    dm=seen_idx[ii],
                    sim_score=round(sm, 4),
                    bio_prior=round(bp, 4),
                    rank_score=round(r_sc, 4),
                )
            )
        hits.sort(key=lambda h: -h.rank_score)
        return hits[:top_k]


# ---------------------------------------------------------------------------
# 4. Unified `VirtualNPV3Engine` (Channel 1 + Channel 2 + PathwayNet Fusion!)
# ---------------------------------------------------------------------------
class VirtualNPV3Engine:
    """Unified `Δm`-directed plant biosynthetic synthesis engine (`< 0.4s/mol` CPU target!)."""

    def __init__(
        self,
        *,
        spec_lib_dir: str | Path | None = None,
        tier1_bio_parquet: str | Path | None = None,
        bundle_dir: str | Path | None = None,
        external_roots: Sequence[str | Path] = (),
        engine: EnzymaticDeltaEngine | None = None,
        spec_retriever: OpenSpectralAnalogRetriever | None = None,
        bio_retriever: BioPoolDeltaNeighborRetriever | None = None,
    ) -> None:
        self.engine = engine if engine is not None else EnzymaticDeltaEngine(
            bundle_dir=bundle_dir, external_roots=external_roots, enable_2step=True,
        )
        self.spec_retriever = spec_retriever or (
            OpenSpectralAnalogRetriever(spec_lib_dir, engine=self.engine) if spec_lib_dir is not None else None
        )
        self.bio_retriever = bio_retriever or (
            BioPoolDeltaNeighborRetriever(tier1_bio_parquet, engine=self.engine) if tier1_bio_parquet is not None else None
        )

    def synthesize_for_mol(
        self,
        mol_specs: Sequence[dict[str, Any]],
        *,
        target_nm_override: float | None = None,
        exclude_v13: set[str] | frozenset[str] | None = None,
        exclude_output_ik14: set[str] | frozenset[str] | None = None,
        pathway_cands: Sequence[PathwayCandidate] = (),
        top_spec_analogs: int = 44,
        synth_spec_top: int = 24,
        top_bio_parents: int = 36,
        synth_bio_top: int = 22,
        max_candidates: int = 256,
        max_ppm: float = 12.0,
        include_2step_spec: bool = True,
        score_bio_parents_fn: Callable[[list[str]], np.ndarray] | None = None,
        rescore_cands_fn: Callable[[list[str]], np.ndarray] | None = None,
        per_mol_budget_sec: float = 2.0,
    ) -> VirtualNPV3MolResult:
        """Generate up to `max_candidates` exact-mass novel natural products via `Δm`-directed synthesis."""
        t0 = time.perf_counter()
        stage_ms: dict[str, float] = {}
        excl_db = exclude_v13 or frozenset()
        excl_out = exclude_output_ik14 or frozenset()

        mol_nm, mode_specs = _merge_mol_mode_spectra(mol_specs, max_peaks=48)
        if target_nm_override is not None and target_nm_override > 20.0:
            mol_nm = float(target_nm_override)
        if mol_nm <= 20.0:
            return VirtualNPV3MolResult([], 0, 0, 0, round(time.perf_counter() - t0, 4), stage_ms)

        acc: dict[str, dict[str, Any]] = {}

        def _merge_prod(
            pr: DirectedProduct,
            *,
            src_tag: str,
            parent_weight: float,
            mod_cos: float = 0.0,
            bio_sim: float = 0.0,
        ) -> None:
            if pr.ik14 in excl_out:
                return
            rec = acc.get(pr.ik14)
            if rec is None:
                acc[pr.ik14] = {
                    "smiles": pr.smiles,
                    "ik14": pr.ik14,
                    "exact_mass": pr.exact_mass,
                    "ppm_err": pr.ppm_err,
                    "best_score": parent_weight + 0.55 * pr.composite_score,
                    "best_mod_cos": mod_cos,
                    "best_loc_score": pr.loc_score,
                    "best_rxn_prior": pr.rxn_prior,
                    "best_diag_bonus": pr.diag_ion_bonus,
                    "best_bio_sim": bio_sim,
                    "n_spec": 1 if src_tag == "spec" else 0,
                    "n_bio": 1 if src_tag == "bio" else 0,
                    "n_pw": 0,
                    "sources": {src_tag},
                    "rxn_names": pr.rxn_names,
                }
            else:
                rec["sources"].add(src_tag)
                if src_tag == "spec":
                    rec["n_spec"] += 1
                elif src_tag == "bio":
                    rec["n_bio"] += 1
                sc = parent_weight + 0.55 * pr.composite_score
                if sc > rec["best_score"]:
                    rec["best_score"] = sc
                    rec["smiles"] = pr.smiles
                    rec["ppm_err"] = pr.ppm_err
                    rec["rxn_names"] = pr.rxn_names
                if mod_cos > rec["best_mod_cos"]:
                    rec["best_mod_cos"] = mod_cos
                if pr.loc_score > rec["best_loc_score"]:
                    rec["best_loc_score"] = pr.loc_score
                if pr.rxn_prior > rec["best_rxn_prior"]:
                    rec["best_rxn_prior"] = pr.rxn_prior
                if pr.diag_ion_bonus > rec["best_diag_bonus"]:
                    rec["best_diag_bonus"] = pr.diag_ion_bonus
                if bio_sim > rec["best_bio_sim"]:
                    rec["best_bio_sim"] = bio_sim

        # ---- Channel 1: Spectral Analogs from 2.49M Open Spectra + Fragment-Shift Localization! ----
        t_c1 = time.perf_counter()
        spec_hits: list[SpectralAnalogHit] = []
        if self.spec_retriever is not None and mode_specs:
            spec_hits = self.spec_retriever.query_analogs(
                mol_nm, mode_specs, exclude_v13=excl_db, top_k=top_spec_analogs,
            )
            n_syn = 0
            for h in spec_hits:
                if n_syn >= synth_spec_top or (time.perf_counter() - t0) > per_mol_budget_sec * 0.55:
                    break
                if not (h.is_1step or (include_2step_spec and h.is_2step)):
                    continue
                n_syn += 1
                q_sp = mode_specs.get(h.mode)
                prods = self.engine.synthesize_directed(
                    h.smiles,
                    mol_nm,
                    max_ppm=max_ppm,
                    include_2step=(include_2step_spec and not h.is_1step),
                    max_products_total=20,
                    spec_parent=(h.ref_mz, h.ref_w, h.ref_prec),
                    spec_query=q_sp,
                    mode=h.mode,
                    exclude_ik14=excl_out,
                )
                pw = 1.45 * h.mod_cos + 0.25 * h.nl_cos + (0.20 if h.is_1step else 0.0)
                for pr in prods:
                    _merge_prod(pr, src_tag="spec", parent_weight=pw, mod_cos=h.mod_cos)
        stage_ms["ch1_spec_ms"] = round((time.perf_counter() - t_c1) * 1000.0, 2)

        # ---- Channel 2: Mass-Bridging Known NPs from 1.135M Pure-Bio Pool! ----
        t_c2 = time.perf_counter()
        bio_hits: list[BioParentHit] = []
        if self.bio_retriever is not None and (time.perf_counter() - t0) < per_mol_budget_sec * 0.85:
            anchor_smis = [h.smiles for h in spec_hits[:12]]
            bio_hits = self.bio_retriever.query_mass_bridging_parents(
                mol_nm,
                anchor_smiles=anchor_smis,
                exclude_v13=excl_db,
                ppm_tol=max_ppm,
                top_k=top_bio_parents,
                score_parents_fn=score_bio_parents_fn,
            )
            # Pick best query spectrum for diagnostic substituent-ion tie-breaking (e.g. coumaroyl m/z 147 vs rhamnose!)
            q_sp_any = mode_specs.get(1) or mode_specs.get(-1)
            q_md_any = 1 if 1 in mode_specs else -1
            for bh in bio_hits[:synth_bio_top]:
                if (time.perf_counter() - t0) > per_mol_budget_sec * 0.92:
                    break
                prods = self.engine.synthesize_directed(
                    bh.smiles,
                    mol_nm,
                    max_ppm=max_ppm,
                    include_2step=(abs(bh.dm) <= 0.008),  # Exact 1-step + Δm≈0 isomer swaps!
                    max_products_total=16,
                    spec_parent=None,
                    spec_query=q_sp_any,
                    mode=q_md_any,
                    exclude_ik14=excl_out,
                )
                pw = 1.15 * bh.sim_score + 0.14 * bh.bio_prior
                for pr in prods:
                    _merge_prod(pr, src_tag="bio", parent_weight=pw, bio_sim=bh.sim_score)
        stage_ms["ch2_bio_ms"] = round((time.perf_counter() - t_c2) * 1000.0, 2)

        # ---- Channel 3: Fuse Test-Time PathwayNet Candidates ----
        for pc in pathway_cands:
            if pc.ik14 in excl_out:
                continue
            rec = acc.get(pc.ik14)
            if rec is None:
                acc[pc.ik14] = {
                    "smiles": pc.smiles,
                    "ik14": pc.ik14,
                    "exact_mass": pc.exact_mass,
                    "ppm_err": pc.ppm_err,
                    "best_score": 1.10 * pc.pathway_score,
                    "best_mod_cos": pc.best_mod_cos,
                    "best_loc_score": pc.best_loc_score,
                    "best_rxn_prior": pc.best_rxn_prior,
                    "best_diag_bonus": pc.best_diag_bonus,
                    "best_bio_sim": 0.0,
                    "n_spec": 0,
                    "n_bio": 0,
                    "n_pw": max(pc.n_anchors_agree, 1),
                    "sources": {"pathway"},
                    "rxn_names": pc.rxn_names,
                }
            else:
                rec["sources"].add("pathway")
                rec["n_pw"] += max(pc.n_anchors_agree, 1)
                if 1.10 * pc.pathway_score > rec["best_score"]:
                    rec["best_score"] = 1.10 * pc.pathway_score
                if pc.best_mod_cos > rec["best_mod_cos"]:
                    rec["best_mod_cos"] = pc.best_mod_cos
                if pc.best_loc_score > rec["best_loc_score"]:
                    rec["best_loc_score"] = pc.best_loc_score

        if not acc:
            return VirtualNPV3MolResult([], len(spec_hits), len(bio_hits), len(pathway_cands), round(time.perf_counter() - t0, 4), stage_ms)

        # ---- Final Multi-Source Consensus Ranking (+ Optional Neural / MAGMA Rescoring!) ----
        rows = list(acc.values())
        scores = np.empty(len(rows), dtype=np.float64)
        for i, r in enumerate(rows):
            n_tot_p = r["n_spec"] + r["n_bio"] + r["n_pw"]
            n_src = len(r["sources"])
            # Consensus bonus for multiple independent parents & cross-channel triangulation!
            cons_b = 0.28 * math.log1p(max(n_tot_p - 1, 0)) + 0.35 * max(n_src - 1, 0)
            scores[i] = float(r["best_score"]) + cons_b

        if rescore_cands_fn is not None and len(rows) > 1:
            try:
                ext_s = np.asarray(rescore_cands_fn([r["smiles"] for r in rows]), dtype=np.float64)
                if len(ext_s) == len(rows) and np.isfinite(ext_s).all():
                    sd = float(np.std(ext_s))
                    if sd > 1e-8:
                        scores = scores + 0.90 * ((ext_s - float(np.mean(ext_s))) / sd)
            except Exception:
                pass

        ord_i = np.argsort(-scores)[:max_candidates]
        out_cands: list[VirtualNPV3Candidate] = []
        for idx in ord_i:
            r = rows[int(idx)]
            out_cands.append(
                VirtualNPV3Candidate(
                    smiles=r["smiles"],
                    ik14=r["ik14"],
                    exact_mass=float(r["exact_mass"]),
                    ppm_err=float(r["ppm_err"]),
                    score=round(float(scores[int(idx)]), 4),
                    best_mod_cos=float(r["best_mod_cos"]),
                    best_loc_score=float(r["best_loc_score"]),
                    best_rxn_prior=float(r["best_rxn_prior"]),
                    best_diag_bonus=float(r["best_diag_bonus"]),
                    best_bio_sim=float(r["best_bio_sim"]),
                    n_spec_parents=int(r["n_spec"]),
                    n_bio_parents=int(r["n_bio"]),
                    n_pathway_parents=int(r["n_pw"]),
                    sources=tuple(sorted(r["sources"])),
                    rxn_names=tuple(r["rxn_names"]),
                )
            )
        return VirtualNPV3MolResult(
            candidates=out_cands,
            n_spec_analogs=len(spec_hits),
            n_bio_parents=len(bio_hits),
            n_pathway_cands=len(pathway_cands),
            elapsed_sec=round(time.perf_counter() - t0, 4),
            stage_ms=stage_ms,
        )
