"""Standalone Clean-Room Engine for `ExtLib v2` (`clean_extlib_v2.npz`) & `AnalytiCon MEGx` Prior.

Provides zero-pickle loading, Rust bipartite precursor/fragment matching (`top_k=15`),
ExactMolWt <= 15 ppm mass-collision filtering, Li et al. (2021) Nature Methods dynamic
spectral entropy similarity (`entropy_sim`), post-Stage-5 soft tie-breaking + MEGx NP prior,
Stage-9 guarded promotion (`hard_tau`, `agree_tau`, `glt_veto`, Rank-2 soft insertion),
and dynamic Tier-1 MEGx addendum merging.

Verified zero-leak benchmarks (Stage-5 v3.2 baseline -> `13_STACK`):
  - `NP250_WithPop`  : 0.9395 -> 0.9495 (+0.0100)
  - `NP250_DarkPop0` : 0.7950 -> 0.9199 (+0.1250)
  - `NPF1`           : 0.7036 -> 0.8529 (+0.1492)
  - `F0_ALL`         : 0.5143 -> 0.7710 (+0.2566)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Callable, Mapping, Sequence

import casmi_rust_core as rc
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

_LN2 = math.log(2.0)
_LN4 = math.log(4.0)


# ---------------------------------------------------------------------------
# Li et al. (2021) Dynamic Spectral Entropy Similarity (Exact, Zero-NaN)
# ---------------------------------------------------------------------------
def greedy_bipartite_pairs(
    mz_q: np.ndarray,
    it_q: np.ndarray,
    mz_r: np.ndarray,
    it_r: np.ndarray,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
) -> list[tuple[int, int]]:
    """Greedy maximum-intensity-product bipartite matching for sorted m/z arrays."""
    nq = len(mz_q)
    nr = len(mz_r)
    if nq == 0 or nr == 0:
        return []
    edges: list[tuple[float, int, int]] = []
    j0 = 0
    for i in range(nq):
        mq = float(mz_q[i])
        iq = float(it_q[i])
        if not math.isfinite(mq) or not math.isfinite(iq) or iq <= 0.0:
            continue
        tol = max(tol_da, mq * tol_ppm * 1e-6)
        lo = mq - tol
        hi = mq + tol
        while j0 < nr and float(mz_r[j0]) < lo:
            j0 += 1
        j = j0
        while j < nr and float(mz_r[j]) <= hi:
            ir = float(it_r[j])
            if math.isfinite(ir) and ir > 0.0:
                edges.append((iq * ir, i, j))
            j += 1
    if not edges:
        return []
    edges.sort(key=lambda x: -x[0])
    used_q: set[int] = set()
    used_r: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, i, j in edges:
        if i not in used_q and j not in used_r:
            used_q.add(i)
            used_r.add(j)
            pairs.append((i, j))
    return pairs


def _spectral_entropy(p: np.ndarray) -> float:
    pos = p[p > 0.0]
    if len(pos) == 0:
        return 0.0
    return float(-np.sum(pos * np.log(pos)))


def _li_dynamic_weights(it: np.ndarray) -> np.ndarray:
    """Li et al. (2021) Nature Methods dynamic intensity weighting for spectral entropy."""
    clean = np.where(np.isfinite(it) & (it > 0.0), it.astype(np.float64), 0.0)
    s = float(np.sum(clean))
    if s <= 0.0:
        return np.zeros(len(clean), dtype=np.float64)
    p = clean / s
    h_val = _spectral_entropy(p)
    if h_val < 3.0:
        w = 0.25 + 0.25 * h_val
        p = np.power(p, w)
        ps = float(np.sum(p))
        if ps > 0.0:
            p /= ps
    return p


def _ensure_sorted_spectrum(mz: np.ndarray, it: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mz_a = np.asarray(mz, dtype=np.float32)
    it_a = np.asarray(it, dtype=np.float32)
    if len(mz_a) != len(it_a) or len(mz_a) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    valid = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
    if not np.all(valid):
        mz_a = mz_a[valid]
        it_a = it_a[valid]
    if len(mz_a) > 1 and np.any(np.diff(mz_a) < 0.0):
        ord_i = np.argsort(mz_a, kind="mergesort")
        mz_a = mz_a[ord_i]
        it_a = it_a[ord_i]
    return mz_a, it_a


def compute_li_entropy_sim(
    mz_q: np.ndarray,
    it_q: np.ndarray,
    mz_r: np.ndarray,
    it_r: np.ndarray,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
    heavy_mz: float = 60.0,
    assume_sorted: bool = False,
) -> tuple[float, int, int]:
    """Compute exact Li et al. (2021) dynamic spectral entropy similarity.

    Returns:
        (entropy_sim in [0.0, 1.0], n_matched_peaks, n_heavy_matched_peaks)
    """
    if not assume_sorted:
        mz_q, it_q = _ensure_sorted_spectrum(mz_q, it_q)
        mz_r, it_r = _ensure_sorted_spectrum(mz_r, it_r)
    if len(mz_q) == 0 or len(mz_r) == 0:
        return 0.0, 0, 0
    pairs = greedy_bipartite_pairs(mz_q, it_q, mz_r, it_r, tol_da=tol_da, tol_ppm=tol_ppm)
    if not pairs:
        return 0.0, 0, 0
    pq = _li_dynamic_weights(it_q)
    pr = _li_dynamic_weights(it_r)
    qi = np.fromiter((p[0] for p in pairs), dtype=np.int32)
    ri = np.fromiter((p[1] for p in pairs), dtype=np.int32)
    pq_m = np.maximum(pq[qi], 1e-15)
    pr_m = np.maximum(pr[ri], 1e-15)
    pm = 0.5 * (pq_m + pr_m)
    unmatched_mass = max(0.0, 2.0 - float(np.sum(pq_m)) - float(np.sum(pr_m)))
    js2 = float(
        np.sum(-(pq_m + pr_m) * np.log(pm) + pq_m * np.log(pq_m) + pr_m * np.log(pr_m))
        + _LN2 * unmatched_mass
    )
    sim = float(np.clip(1.0 - js2 / _LN4, 0.0, 1.0))
    if not math.isfinite(sim):
        sim = 0.0
    n_heavy = int(np.sum(mz_q[qi] >= heavy_mz))
    return sim, len(pairs), n_heavy


# ---------------------------------------------------------------------------
# Compact Zero-Pickle `clean_extlib_v2.npz` Loader & Matcher
# ---------------------------------------------------------------------------
@dataclass
class ExtLibV2QueryResult:
    """Per-molecule outputs from `ExtLibV2Index.query_molecules`."""

    # Exact Stage-9 tuple: (v13_key, smiles, cos, n_frag, n_heavy, margin) or None
    ext_best_mol: list[tuple[str, str, float, int, int, float] | None]
    # Per-molecule soft maps (v13_key -> best score) for post-Stage-5 tie-breaking
    ext_cos_soft_mol: list[dict[str, float]]
    ext_ent_soft_mol: list[dict[str, float]]
    # Resolved canonical SMILES for every matched v13_key per molecule
    ext_smiles_by_vk: list[dict[str, str]]
    # Timing diagnostics
    rust_sec: float
    entropy_sec: float
    n_query_spectra: int


class ExtLibV2Index:
    """Fast zero-pickle CSR index for `clean_extlib_v2.npz` with Rust matching + Li entropy."""

    def __init__(
        self,
        prec_f64: np.ndarray,
        mode_i8: np.ndarray,
        indptr_i64: np.ndarray,
        mz_f32: np.ndarray,
        it_f32: np.ndarray,
        struct_id_i32: np.ndarray,
        source_id_u8: np.ndarray,
        struct_v13: list[str],
        struct_smiles: list[str],
        source_names: list[str],
    ) -> None:
        self.prec_f64 = np.ascontiguousarray(prec_f64, dtype=np.float64)
        self.mode_i8 = np.ascontiguousarray(mode_i8, dtype=np.int8)
        self.indptr_i64 = np.ascontiguousarray(indptr_i64, dtype=np.int64)
        self.mz_f32 = np.ascontiguousarray(mz_f32, dtype=np.float32)
        self.it_f32 = np.ascontiguousarray(it_f32, dtype=np.float32)
        self.struct_id_i32 = np.ascontiguousarray(struct_id_i32, dtype=np.int32)
        self.source_id_u8 = np.ascontiguousarray(source_id_u8, dtype=np.uint8)
        self.struct_v13 = struct_v13
        self.struct_smiles = struct_smiles
        self.source_names = source_names
        self.source_counts: dict[str, int] = {
            source_names[i]: int(np.sum(self.source_id_u8 == i)) for i in range(len(source_names))
        }

        # Build compact CSR map: struct_id -> ref spectrum indices (O(N), ~0.04s, low RAM)
        n_structs = len(struct_v13)
        counts = np.bincount(self.struct_id_i32, minlength=n_structs) if len(self.struct_id_i32) else np.zeros(n_structs, dtype=np.int64)
        self._sid_indptr = np.zeros(n_structs + 1, dtype=np.int32)
        if n_structs > 0:
            np.cumsum(counts, out=self._sid_indptr[1:])
        self._sid_spec_idx = np.argsort(self.struct_id_i32, kind="mergesort").astype(np.int32)
        self._em_cache: dict[int, float] = {}

    @property
    def n_spectra(self) -> int:
        return int(len(self.prec_f64))

    @property
    def n_structs(self) -> int:
        return int(len(self.struct_v13))

    @classmethod
    def load_npz(cls, path: Path | str) -> "ExtLibV2Index":
        """Load compact zero-pickle `clean_extlib_v2.npz` (~0.7s)."""
        p = Path(path)
        z = np.load(p, allow_pickle=False)
        prec_f64 = z["prec_f64"]
        mode_i8 = z["mode_i8"]
        indptr_i64 = z["indptr_i64"]
        mz_f32 = z["mz_q_u32"].astype(np.float32) * np.float32(1e-4)
        it_f32 = z["it_q_u16"].astype(np.float32) * np.float32(1.0 / 65535.0)
        struct_id_i32 = z["struct_id_i32"]
        source_id_u8 = z["source_id_u8"]
        struct_v13 = [b.decode("ascii") for b in z["struct_v13"]]

        smi_bytes = z["smiles_bytes"].tobytes()
        smi_ptr = z["smiles_ptr"]
        struct_smiles = [
            smi_bytes[int(smi_ptr[i]) : int(smi_ptr[i + 1])].decode("utf-8")
            for i in range(len(smi_ptr) - 1)
        ]

        src_bytes = z["source_bytes"].tobytes()
        src_ptr = z["source_ptr"]
        source_names = [
            src_bytes[int(src_ptr[i]) : int(src_ptr[i + 1])].decode("utf-8")
            for i in range(len(src_ptr) - 1)
        ]
        return cls(
            prec_f64=prec_f64,
            mode_i8=mode_i8,
            indptr_i64=indptr_i64,
            mz_f32=mz_f32,
            it_f32=it_f32,
            struct_id_i32=struct_id_i32,
            source_id_u8=source_id_u8,
            struct_v13=struct_v13,
            struct_smiles=struct_smiles,
            source_names=source_names,
        )

    def get_struct_exact_mass(self, sid: int) -> float:
        """Lazy RDKit ExactMolWt lookup for ExactMolWt <= 15 ppm guard."""
        v = self._em_cache.get(sid)
        if v is None:
            if 0 <= sid < len(self.struct_smiles):
                m = Chem.MolFromSmiles(self.struct_smiles[sid])
                v = float(Descriptors.ExactMolWt(m)) if m is not None else -1.0
            else:
                v = -1.0
            self._em_cache[sid] = v
        return v

    def query_spectra_raw(
        self,
        q_prec: np.ndarray,
        q_mode: np.ndarray,
        q_indptr: np.ndarray,
        q_mz: np.ndarray,
        q_it: np.ndarray,
        ppm_tol: float = 10.0,
        min_da: float = 0.01,
        peak_tol_da: float = 0.015,
        peak_ppm: float = 20.0,
        min_matched: int = 3,
        top_k: int = 15,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run parallel Rust `match_extlib_bipartite_rs` returning (sids, coss, nms, nhs)."""
        n_q = int(len(q_prec))
        if n_q == 0 or len(self.prec_f64) == 0:
            return (
                np.full((n_q, top_k), -1, dtype=np.int32),
                np.zeros((n_q, top_k), dtype=np.float32),
                np.zeros((n_q, top_k), dtype=np.int32),
                np.zeros((n_q, top_k), dtype=np.int32),
            )
        sid_b, cos_b, nm_b, nh_b = rc.match_extlib_bipartite_rs(
            np.ascontiguousarray(q_prec, dtype=np.float64).tobytes(),
            np.ascontiguousarray(q_mode, dtype=np.int8).tobytes(),
            np.ascontiguousarray(q_indptr, dtype=np.int64).tobytes(),
            np.ascontiguousarray(q_mz, dtype=np.float32).tobytes(),
            np.ascontiguousarray(q_it, dtype=np.float32).tobytes(),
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
            np.frombuffer(sid_b, dtype=np.int32).reshape(n_q, top_k).copy(),
            np.frombuffer(cos_b, dtype=np.float32).reshape(n_q, top_k).copy(),
            np.frombuffer(nm_b, dtype=np.int32).reshape(n_q, top_k).copy(),
            np.frombuffer(nh_b, dtype=np.int32).reshape(n_q, top_k).copy(),
        )

    def query_molecules(
        self,
        mol_specs: Sequence[Sequence[Mapping[str, object]]],
        mol_primary_nm: Sequence[float] | np.ndarray,
        ppm_tol: float = 10.0,
        min_da: float = 0.01,
        peak_tol_da: float = 0.015,
        peak_ppm: float = 20.0,
        em_ppm_tol: float = 15.0,
        rust_min_matched: int = 3,
        rust_top_k: int = 15,
        soft_min_cos: float = 0.55,
        soft_min_heavy: int = 2,
        hard_min_frag: int = 4,
        hard_min_heavy: int = 2,
        compute_entropy: bool = True,
    ) -> ExtLibV2QueryResult:
        """Query all molecules in batch via Rust (`top_k=15`), ExactMolWt<=15ppm, & Li entropy."""
        n_mols = len(mol_specs)
        ext_best_mol: list[tuple[str, str, float, int, int, float] | None] = [None] * n_mols
        ext_cos_soft_mol: list[dict[str, float]] = [{} for _ in range(n_mols)]
        ext_ent_soft_mol: list[dict[str, float]] = [{} for _ in range(n_mols)]
        ext_smiles_by_vk: list[dict[str, str]] = [{} for _ in range(n_mols)]

        if n_mols == 0 or len(self.prec_f64) == 0:
            return ExtLibV2QueryResult(ext_best_mol, ext_cos_soft_mol, ext_ent_soft_mol, ext_smiles_by_vk, 0.0, 0.0, 0)

        q_p: list[float] = []
        q_m: list[int] = []
        q_ptr: list[int] = [0]
        q_mz_l: list[np.ndarray] = []
        q_it_l: list[np.ndarray] = []
        q_mi: list[int] = []
        q_sp_sorted: list[tuple[np.ndarray, np.ndarray, float, int]] = []

        for mi, sps in enumerate(mol_specs):
            for sp in sps:
                mz_a, it_a = _ensure_sorted_spectrum(sp["mz"], sp["it"])  # type: ignore[arg-type]
                if len(mz_a) < rust_min_matched:
                    continue
                prec = float(sp["prec"])  # type: ignore[arg-type]
                mode = int(sp["mode"])  # type: ignore[arg-type]
                if not math.isfinite(prec) or prec <= 0.0 or mode == 0:
                    continue
                q_p.append(prec)
                q_m.append(mode)
                q_mz_l.append(mz_a)
                q_it_l.append(it_a)
                q_ptr.append(q_ptr[-1] + len(mz_a))
                q_mi.append(mi)
                q_sp_sorted.append((mz_a, it_a, prec, mode))

        if not q_p:
            return ExtLibV2QueryResult(ext_best_mol, ext_cos_soft_mol, ext_ent_soft_mol, ext_smiles_by_vk, 0.0, 0.0, 0)

        t_rust = time.time()
        sids, coss, nms, nhs = self.query_spectra_raw(
            np.asarray(q_p, dtype=np.float64),
            np.asarray(q_m, dtype=np.int8),
            np.asarray(q_ptr, dtype=np.int64),
            np.concatenate(q_mz_l),
            np.concatenate(q_it_l),
            ppm_tol=ppm_tol,
            min_da=min_da,
            peak_tol_da=peak_tol_da,
            peak_ppm=peak_ppm,
            min_matched=rust_min_matched,
            top_k=rust_top_k,
        )
        rust_sec = time.time() - t_rust

        t_ent = time.time()
        hard_hits_mol: list[dict[str, tuple[float, str, int, int]]] = [{} for _ in range(n_mols)]
        for qi, mi in enumerate(q_mi):
            q_nm = float(mol_primary_nm[mi]) if mi < len(mol_primary_nm) else 0.0
            qmz, qit, qprec, qmode = q_sp_sorted[qi]
            ptol = max(min_da, qprec * ppm_tol * 1e-6)
            for k in range(sids.shape[1]):
                sid = int(sids[qi, k])
                if sid < 0:
                    break
                c_v = float(coss[qi, k])
                nf = int(nms[qi, k])
                nh = int(nhs[qi, k])
                if not math.isfinite(c_v) or c_v < soft_min_cos or nh < soft_min_heavy:
                    continue
                if em_ppm_tol > 0.0 and q_nm > 10.0:
                    em_s = self.get_struct_exact_mass(sid)
                    if em_s <= 0.0 or abs(em_s - q_nm) / q_nm * 1e6 > em_ppm_tol:
                        continue
                vk = self.struct_v13[sid]
                smi = self.struct_smiles[sid]
                if vk not in ext_smiles_by_vk[mi]:
                    ext_smiles_by_vk[mi][vk] = smi
                if c_v > ext_cos_soft_mol[mi].get(vk, 0.0):
                    ext_cos_soft_mol[mi][vk] = c_v
                if nf >= hard_min_frag and nh >= hard_min_heavy:
                    prev = hard_hits_mol[mi].get(vk)
                    if prev is None or c_v > prev[0]:
                        hard_hits_mol[mi][vk] = (c_v, smi, nf, nh)
                if compute_entropy:
                    best_ent = ext_ent_soft_mol[mi].get(vk, 0.0)
                    s0 = int(self._sid_indptr[sid])
                    s1 = int(self._sid_indptr[sid + 1])
                    for pos in range(s0, s1):
                        rsi = int(self._sid_spec_idx[pos])
                        if int(self.mode_i8[rsi]) != qmode:
                            continue
                        if abs(float(self.prec_f64[rsi]) - qprec) > ptol:
                            continue
                        p0 = int(self.indptr_i64[rsi])
                        p1 = int(self.indptr_i64[rsi + 1])
                        e_sim, e_nm, e_nh = compute_li_entropy_sim(
                            qmz,
                            qit,
                            self.mz_f32[p0:p1],
                            self.it_f32[p0:p1],
                            tol_da=peak_tol_da,
                            tol_ppm=peak_ppm,
                            assume_sorted=True,
                        )
                        if e_nm >= rust_min_matched and e_nh >= soft_min_heavy and e_sim > best_ent:
                            best_ent = e_sim
                    if best_ent > ext_ent_soft_mol[mi].get(vk, 0.0):
                        ext_ent_soft_mol[mi][vk] = best_ent

        for mi in range(n_mols):
            if hard_hits_mol[mi]:
                ranked = sorted(hard_hits_mol[mi].items(), key=lambda kv: -kv[1][0])
                vk0, (c0, s0, nf0, nh0) = ranked[0]
                c1 = ranked[1][1][0] if len(ranked) >= 2 else 0.0
                ext_best_mol[mi] = (vk0, s0, float(c0), int(nf0), int(nh0), float(c0 - c1))

        entropy_sec = time.time() - t_ent
        return ExtLibV2QueryResult(
            ext_best_mol=ext_best_mol,
            ext_cos_soft_mol=ext_cos_soft_mol,
            ext_ent_soft_mol=ext_ent_soft_mol,
            ext_smiles_by_vk=ext_smiles_by_vk,
            rust_sec=rust_sec,
            entropy_sec=entropy_sec,
            n_query_spectra=len(q_p),
        )


# ---------------------------------------------------------------------------
# MEGx Key Loader & Dynamic Tier-1 Addendum Merger
# ---------------------------------------------------------------------------
def load_megx_v13_keys(path: Path | str) -> frozenset[str]:
    """Load canonical 14-char `v13_key` set from `megx_v13_keys.npy` (~86 KB) or parquet."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
        if arr.dtype.kind == "S":
            return frozenset(x.decode("ascii") for x in arr)
        return frozenset(str(x) for x in arr)
    df = pd.read_parquet(p, columns=["v13_key"])
    return frozenset(df["v13_key"].astype(str).tolist())


def merge_tier1_with_megx_addendum(
    t1_df: pd.DataFrame,
    addendum_path: Path | str,
    key_col: str = "v13_key",
) -> tuple[pd.DataFrame, int]:
    """Dynamically append missing real AnalytiCon MEGx NPs onto `t1_df` (<0.05s, exact schema).

    Preserves all existing columns and dtypes of `t1_df` without touching precomputed FP banks
    (Stage 3 computes FPs on the fly; `FP6930Bank` falls back to RDKit automatically by key).
    """
    p = Path(addendum_path)
    if not p.is_file() or len(t1_df) == 0:
        return t1_df, 0
    add_df = pd.read_parquet(p)
    if len(add_df) == 0 or key_col not in add_df.columns:
        return t1_df, 0
    # Fast O(N) membership against the tiny addendum set (avoids allocating a 1.1M Python set!)
    add_keys_set = set(add_df[key_col].astype(str).tolist())
    overlap_mask = t1_df[key_col].isin(add_keys_set)
    overlap_keys = set(t1_df.loc[overlap_mask, key_col].astype(str).tolist()) if bool(overlap_mask.any()) else set()
    add_new = add_df[~add_df[key_col].astype(str).isin(overlap_keys)].copy()
    if len(add_new) == 0:
        return t1_df, 0
    # Align strictly to t1_df's columns & dtypes
    aligned = pd.DataFrame(index=add_new.index)
    for col in t1_df.columns:
        if col in add_new.columns:
            aligned[col] = add_new[col].astype(t1_df[col].dtype)
        else:
            dt = t1_df[col].dtype
            if np.issubdtype(dt, np.floating):
                aligned[col] = np.zeros(len(add_new), dtype=dt)
            elif np.issubdtype(dt, np.integer):
                aligned[col] = np.zeros(len(add_new), dtype=dt)
            else:
                aligned[col] = ""
    merged = pd.concat([t1_df, aligned], ignore_index=True)
    return merged, int(len(aligned))


# ---------------------------------------------------------------------------
# Post-Stage-5 Soft Boost (`softEnt` / `softCos`) + `is_megx` Prior (`13_STACK`)
# ---------------------------------------------------------------------------
def apply_extlib_v2_soft_and_megx(
    vks: Sequence[str],
    scores: np.ndarray,
    *,
    is_c1_anchor: bool = False,
    s10_max: float = 0.0,
    ext_ent_map: Mapping[str, float] | None = None,
    ext_cos_map: Mapping[str, float] | None = None,
    megx_keys: AbstractSet[str] | None = None,
    soft_mode: str = "ent",
    soft_lo: float = 0.60,
    soft_slope: float = 2.5,
    w_megx: float = 0.25,
    lib_lock_tau: float = 0.90,
) -> np.ndarray:
    """Apply verified `13_STACK` post-Stage-5 tie-breaking (`softEnt(0.60,2.5)` + `is_megx w=0.25`).

    Strictly finite & zero-NaN safe:
      - Returns a copy untouched when `is_c1_anchor` is True or `len(scores) < 2`.
      - Applies `is_megx` bonus (`w_megx * sd_sc`) when `not is_c1_anchor`.
      - Applies soft ExtLib v2 boost (`soft_slope * max(sim - soft_lo, 0) * sd_sc`)
        when `not is_c1_anchor` and `s10_max < lib_lock_tau`.
    """
    sc_in = np.asarray(scores, dtype=np.float64)
    n = len(sc_in)
    if n == 0:
        return sc_in.copy()
    finite_mask = np.isfinite(sc_in)
    if not np.all(finite_mask):
        fill_v = float(np.min(sc_in[finite_mask])) - 1.0 if np.any(finite_mask) else 0.0
        sc_out = np.where(finite_mask, sc_in, fill_v)
    else:
        sc_out = sc_in.copy()

    if is_c1_anchor or n < 2 or len(vks) != n:
        return sc_out

    sd_sc = max(float(np.std(sc_out)), 1e-4)

    if megx_keys and w_megx > 0.0:
        megx_bonus = w_megx * sd_sc
        for j, vk in enumerate(vks):
            if vk in megx_keys:
                sc_out[j] += megx_bonus

    if soft_mode != "none" and soft_slope > 0.0 and float(s10_max) < float(lib_lock_tau):
        if soft_mode == "ent" and ext_ent_map:
            for j, vk in enumerate(vks):
                sv = float(ext_ent_map.get(vk, 0.0))
                if math.isfinite(sv) and sv > soft_lo:
                    sc_out[j] += soft_slope * (sv - soft_lo) * sd_sc
        elif soft_mode == "cos" and ext_cos_map:
            for j, vk in enumerate(vks):
                sv = float(ext_cos_map.get(vk, 0.0))
                if math.isfinite(sv) and sv > soft_lo:
                    sc_out[j] += soft_slope * (sv - soft_lo) * sd_sc
        elif soft_mode == "mix" and (ext_ent_map or ext_cos_map):
            em = ext_ent_map or {}
            cm = ext_cos_map or {}
            for j, vk in enumerate(vks):
                sv = 0.5 * float(em.get(vk, 0.0)) + 0.5 * float(cm.get(vk, 0.0))
                if math.isfinite(sv) and sv > soft_lo:
                    sc_out[j] += soft_slope * (sv - soft_lo) * sd_sc

    return sc_out


# ---------------------------------------------------------------------------
# Stage-9 Guarded Promotion (`hard_tau`, `agree_tau`, `glt_veto`, Rank-2 Insert)
# ---------------------------------------------------------------------------
def apply_stage9_extlib_v2_guard(
    ordered_items: Sequence[str],
    ext_best: tuple[str, str, float, int, int, float] | None,
    *,
    is_c1_anchor: bool = False,
    s10_max: float = 0.0,
    item_is_smiles: bool = False,
    item_to_vk: Callable[[str], str] | None = None,
    glt_maps: Sequence[Mapping[str, float]] = (),
    hard_tau: float = 0.85,
    agree_tau: float = 0.78,
    agree_k: int = 5,
    marg_tau: float = 0.02,
    min_frag: int = 4,
    min_heavy: int = 2,
    lib_lock_tau: float = 0.90,
    glt_veto_delta: float = -1.0,
    glt_veto_cos_cap: float = 0.94,
    rank2_lo: float = 0.75,
    rank2_marg_tau: float = 0.02,
    rank2_min_frag: int | None = None,
    rank2_use_glt_veto: bool = False,
) -> tuple[list[str], str]:
    """Apply Stage-9 margin-guarded ExtLib v2 promotion with GLACIER-T veto & Rank-2 insert.

    Works identically on either:
      - `ordered_items` = list of `v13_key`s (`item_is_smiles=False`, default), OR
      - `ordered_items` = list of canonical SMILES (`item_is_smiles=True`, matching `kaggle_infer_v4.py`).

    Supports BOTH legacy `v25` single-`min_frag` mode (`rank2_min_frag=None, rank2_use_glt_veto=False`)
    and `v26` Two-Tier `04_2Tier` mode (`hard_tau=0.94, agree_tau=9.0, marg_tau=0.05, min_frag=5,
    glt_veto_cos_cap=0.98, rank2_lo=0.84, rank2_marg_tau=0.03, rank2_min_frag=4, rank2_use_glt_veto=True`).

    Note on `glt_veto_delta`:
      - Pass `glt_veto_delta = -1.0` when `glt_maps` contains z-scored GLACIER-T/GLACIER scores.
      - Pass `glt_veto_delta = -0.18` when `glt_maps` contains raw GLACIER-T cosine scores (as in `kaggle_infer_v4.py`).

    Returns:
        (updated_order, action) where `action` is one of:
        {"none", "r1_hard", "r1_agree", "r2_glt_veto", "r2_soft"}.
    """
    out = list(ordered_items)
    if ext_best is None or is_c1_anchor or float(s10_max) >= float(lib_lock_tau):
        return out, "none"

    e_vk, e_smi, e_cos, e_nf, e_nh, e_marg = ext_best
    if not (math.isfinite(e_cos) and math.isfinite(e_marg)):
        return out, "none"
    if int(e_nh) < int(min_heavy):
        return out, "none"

    r1_frag_ok = int(e_nf) >= int(min_frag)
    r2_frag_ok = int(e_nf) >= int(min_frag if rank2_min_frag is None else rank2_min_frag)
    if not r1_frag_ok and not r2_frag_ok:
        return out, "none"

    target_item = e_smi if item_is_smiles else e_vk
    if not target_item:
        return out, "none"

    if item_is_smiles:
        if item_to_vk is not None:
            top_vks = [item_to_vk(x) for x in out[:agree_k]]
            lead_vk = item_to_vk(out[0]) if out else ""
        else:
            top_vks = list(out[:agree_k])
            lead_vk = out[0] if out else ""
        in_topK = (e_vk in top_vks) or (e_smi in out[:agree_k])
        already_r1 = bool(out) and (out[0] == e_smi or lead_vk == e_vk)
    else:
        in_topK = e_vk in out[:agree_k]
        already_r1 = bool(out) and (out[0] == e_vk)

    hard_ok = r1_frag_ok and (e_cos >= hard_tau) and (e_marg >= marg_tau)
    agree_ok = r1_frag_ok and (e_cos >= agree_tau) and in_topK and (e_marg >= min(0.02, marg_tau))

    def _dedup_drop(seq: list[str]) -> list[str]:
        if not item_is_smiles or item_to_vk is None:
            return [x for x in seq if x != target_item]
        return [x for x in seq if x != target_item and item_to_vk(x) != e_vk]

    vetoed = False
    if glt_maps and e_cos < glt_veto_cos_cap and out and not already_r1:
        lead_item = out[0]
        for gm in glt_maps:
            if lead_item in gm and target_item in gm:
                lv = float(gm[lead_item])
                tv = float(gm[target_item])
                if math.isfinite(lv) and math.isfinite(tv) and (tv - lv) <= glt_veto_delta:
                    vetoed = True
                    break

    if hard_ok or agree_ok:
        if already_r1:
            return out, ("r1_hard" if hard_ok else "r1_agree")
        if vetoed:
            if rank2_use_glt_veto:
                return out, "none"
            new_ord = [out[0], target_item] + _dedup_drop(out[1:])
            return new_ord, "r2_glt_veto"
        new_ord = [target_item] + _dedup_drop(out)
        return new_ord, ("r1_hard" if hard_ok else "r1_agree")

    if r2_frag_ok and (e_cos >= rank2_lo) and (e_marg >= rank2_marg_tau):
        if rank2_use_glt_veto and vetoed:
            return out, "none"
        if not out:
            return [target_item], "r2_soft"
        if not already_r1:
            new_ord = [out[0], target_item] + _dedup_drop(out[1:])
            return new_ord, "r2_soft"

    return out, "none"
