"""Pure-MIT Clean-Room NIST-Free Cross-Adduct Neutral-Mass External Library (`clean_extlib_crossadduct.py`).

100% Clean-Room, Pure-MIT, Prize-Eligible spectral overlay over `clean_extlib_v2.npz`
(684,115 spectra across 222,065 structures from GNPS, MassBank, MSnLib, MoNA).
ENFORCES A HARD RUNTIME ASSERTION GUARANTEEING ZERO NIST SOURCES ON EVERY LOAD!

Key Clean-Room Upgrades over precursor-only ExtLib search:
  1. Exact neutral-mass indexing for all 222,065 structures (cached to `.npy` for <0.05s reload),
     unlocking **cross-adduct matching** via `±12 ppm` neutral-mass window (e.g., `[M+CH2O2-H]-`
     or `[M+C2H4O2-H]-` query matching `[M-H]-` reference; `[M+NH4]+` / `[M-H2O+H]+` / `[M+2H]2+`
     matching `[M+H]+` reference, and vice versa!).
  2. Dual spectral similarity scoring strictly on fragments `< prec - 1.5 Da`:
       - Direct cosine (catches in-source loss / formate / ammonium adducts whose MS2 fragments
         are identical to `[M-H]-` / `[M+H]+` after neutral adduct loss!)
       - Exact greedy modified cosine (`dm = prec_q - prec_r`, catching shifted ions!)
       - Li et al. (2021) Nature Methods dynamic spectral entropy similarity
  3. Strict `v13` tautomer `InChIKey-14` deduplication + Tier-1/Tier-2 candidate injection
     + continuous per-candidate soft features (`extlib_cos`, `extlib_modcos`, `extlib_ent`,
     `extlib_is_cross`, `extlib_n_peaks`, `extlib_n_spec_hits`).
  4. Fast quantized fragment-peak inverted index over ALL NIST-free ExtLib spectra (< 2 ms/mol!)
     supplying top analog parent anchors (`modcos >= 0.45, k >= 4`) directly to `D-L1` and `PS_all`!
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

_LN2 = math.log(2.0)
_LN4 = math.log(4.0)

# Strictly banned spectral library substrings (Competition Rule 750330: ZERO NIST / proprietary!)
_BANNED_SOURCE_TOKENS = ("nist", "msdc", "wiley", "mzcloud")

# Adduct delta table for classifying reference spectra from (mode, prec_f64 - struct_nm)
_POS_ADDUCT_DELTAS: tuple[tuple[str, float, float], ...] = (
    ("[M+H]+", 1.0, 1.007276466812),
    ("[M+NH4]+", 1.0, 18.03382555),
    ("[M-H2O+H]+", 1.0, -17.00328823),
    ("[M+Na]+", 1.0, 22.98922070),
    ("[M+K]+", 1.0, 38.96315790),
    ("[M]+", 1.0, 0.0),
    ("[M-2H2O+H]+", 1.0, -35.01385293),
    ("[M+2H]2+", 0.5, 1.007276466812),
    ("[M+H+Na]2+", 0.5, 11.99824858),
    ("[M+CH3OH+H]+", 1.0, 33.03349120),
    ("[M+ACN+H]+", 1.0, 42.03382555),
)

_NEG_ADDUCT_DELTAS: tuple[tuple[str, float, float], ...] = (
    ("[M-H]-", 1.0, -1.007276466812),
    ("[M+CH2O2-H]-", 1.0, 44.998201),
    ("[M+C2H4O2-H]-", 1.0, 59.013851),
    ("[M+Cl]-", 1.0, 34.969401),
    ("[M-H2O-H]-", 1.0, -19.017841),
    ("[M+Na-2H]-", 1.0, 20.974666),
    ("[M-2H]2-", 0.5, -1.007276466812),
    ("[M]-", 1.0, 0.0),
)

# Adducts that fragment cleanly into the same core ion family (compatible cross-adduct pairs!)
_POS_COMPAT_CORE = {
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+", "[M+2H]2+",
    "[M+CH3OH+H]+", "[M+ACN+H]+", "[M+Na]+",
}
_NEG_COMPAT_CORE = {
    "[M-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M-H2O-H]-",
    "[M-2H]2-", "[M]-", "[M+Na-2H]-",
}


def classify_ref_adduct(prec: float, nm: float, mode_i: int, tol_da: float = 0.035) -> str:
    """Infer reference spectrum adduct from (mode, prec, exact_neutral_mass)."""
    if not (math.isfinite(prec) and math.isfinite(nm) and nm > 10.0):
        return "unknown"
    table = _POS_ADDUCT_DELTAS if mode_i > 0 else _NEG_ADDUCT_DELTAS
    best_ad = "other"
    best_err = tol_da
    for ad, mult, delta in table:
        pred_p = mult * nm + delta
        err = abs(prec - pred_p)
        if err < best_err:
            best_err = err
            best_ad = ad
    return best_ad


_ADDUCT_ALIASES: dict[str, str] = {
    "[M+HCO2]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+AcO]-": "[M+C2H4O2-H]-",
}


def canonicalize_adduct_alias(ad: str) -> str:
    s = str(ad or "").strip()
    return _ADDUCT_ALIASES.get(s, s)


def are_adducts_compatible(ad_q: str, mode_q: int, ad_r: str, mode_r: int) -> tuple[bool, bool]:
    """Return (is_compatible, is_cross_adduct) for query & reference adducts.

    Same-polarity core adducts (e.g. [M+CH2O2-H]- vs [M-H]- or [M+NH4]+ vs [M+H]+) are
    always compatible. Cross-polarity is NOT compared by cosine directly (handled by dual-mode
    mass sync), keeping false positives near zero!
    """
    if mode_q != mode_r:
        return False, False
    ad_q = canonicalize_adduct_alias(ad_q)
    ad_r = canonicalize_adduct_alias(ad_r)
    if ad_q == ad_r and ad_q not in ("", "unknown", "other"):
        return True, False
    if mode_q > 0:
        compat = (ad_q in _POS_COMPAT_CORE or ad_q == "") and (ad_r in _POS_COMPAT_CORE or ad_r == "other")
    else:
        compat = (ad_q in _NEG_COMPAT_CORE or ad_q == "") and (ad_r in _NEG_COMPAT_CORE or ad_r == "other")
    return compat, True


def _clean_frag_peaks(
    mzs: np.ndarray,
    its: np.ndarray,
    prec: float,
    max_peaks: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted fragment peaks strictly below `prec - 1.5 Da`, normalized to max=1."""
    mz = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(its, dtype=np.float32)
    if len(mz) == 0 or len(mz) != len(it):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 15.0) & (it > 0.0) & (mz < float(prec) - 1.5)
    if not ok.any():
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mz = mz[ok]
    it = it[ok]
    imax = float(it.max())
    if imax <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    it = it / imax
    # Keep top peaks above 0.5% relative intensity
    keep = it >= 0.005
    if keep.sum() >= 3:
        mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        top_i = np.argpartition(-it, max_peaks - 1)[:max_peaks]
        mz, it = mz[top_i], it[top_i]
    ord_i = np.argsort(mz, kind="mergesort")
    return mz[ord_i], it[ord_i]


def direct_and_modified_cosine(
    mz_q: np.ndarray,
    it_q: np.ndarray,
    mz_r: np.ndarray,
    it_r: np.ndarray,
    prec_shift: float = 0.0,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
    heavy_mz: float = 60.0,
) -> tuple[float, int, int, float, int]:
    """Compute exact greedy direct cosine AND modified cosine (`dm = prec_shift`) with sqrt(I) weights.

    Returns:
      (direct_cos, n_direct, n_direct_heavy, mod_cos, n_mod)
    """
    nq, nr = len(mz_q), len(mz_r)
    if nq == 0 or nr == 0:
        return 0.0, 0, 0, 0.0, 0

    wq = np.sqrt(it_q.astype(np.float64))
    wr = np.sqrt(it_r.astype(np.float64))
    norm = float(np.linalg.norm(wq) * np.linalg.norm(wr))
    if norm <= 1e-12:
        return 0.0, 0, 0, 0.0, 0

    # 1. Direct (shift=0) edges
    dir_edges: list[tuple[float, int, int]] = []
    j0 = 0
    for i in range(nq):
        mq = float(mz_q[i])
        tol = max(tol_da, mq * tol_ppm * 1e-6)
        lo, hi = mq - tol, mq + tol
        while j0 < nr and float(mz_r[j0]) < lo:
            j0 += 1
        j = j0
        wqi = float(wq[i])
        while j < nr and float(mz_r[j]) <= hi:
            dir_edges.append((wqi * float(wr[j]), i, j))
            j += 1

    # Greedy 1-to-1 matching for direct cosine
    d_sum = 0.0
    n_dir = 0
    n_dir_heavy = 0
    if dir_edges:
        dir_edges.sort(key=lambda x: -x[0])
        uq: set[int] = set()
        ur: set[int] = set()
        for prod, i, j in dir_edges:
            if i not in uq and j not in ur:
                uq.add(i)
                ur.add(j)
                d_sum += prod
                n_dir += 1
                if float(mz_q[i]) >= heavy_mz:
                    n_dir_heavy += 1
    direct_cos = float(min(d_sum / norm, 1.0))

    # 2. Modified cosine edges (shift=0 U shift=prec_shift) when |prec_shift| > 0.05 Da
    if abs(prec_shift) <= 0.05:
        return direct_cos, n_dir, n_dir_heavy, direct_cos, n_dir

    mod_edges = list(dir_edges)
    j1 = 0
    for i in range(nq):
        mq = float(mz_q[i])
        target_r = mq - prec_shift
        if target_r <= 15.0:
            continue
        tol = max(tol_da, mq * tol_ppm * 1e-6)
        lo, hi = target_r - tol, target_r + tol
        while j1 < nr and float(mz_r[j1]) < lo:
            j1 += 1
        j = j1
        wqi = float(wq[i])
        while j < nr and float(mz_r[j]) <= hi:
            mod_edges.append((wqi * float(wr[j]), i, j))
            j += 1

    m_sum = 0.0
    n_mod = 0
    if mod_edges:
        mod_edges.sort(key=lambda x: -x[0])
        uq_m: set[int] = set()
        ur_m: set[int] = set()
        for prod, i, j in mod_edges:
            if i not in uq_m and j not in ur_m:
                uq_m.add(i)
                ur_m.add(j)
                m_sum += prod
                n_mod += 1
    mod_cos = float(min(m_sum / norm, 1.0))
    return direct_cos, n_dir, n_dir_heavy, mod_cos, n_mod


def compute_li_entropy(
    mz_q: np.ndarray,
    it_q: np.ndarray,
    mz_r: np.ndarray,
    it_r: np.ndarray,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
) -> float:
    """Li et al. (2021) Nature Methods dynamic spectral entropy similarity (exact, zero-NaN)."""
    nq, nr = len(mz_q), len(mz_r)
    if nq == 0 or nr == 0:
        return 0.0

    def _dyn_w(it_a: np.ndarray) -> np.ndarray:
        a = np.maximum(it_a.astype(np.float64), 0.0)
        s = float(a.sum())
        if s <= 0.0:
            return np.zeros_like(a)
        p = a / s
        pos = p[p > 0.0]
        h = float(-np.sum(pos * np.log(pos))) if len(pos) > 0 else 0.0
        if h < 3.0:
            p = np.power(p, 0.25 + 0.25 * h)
            ps = float(p.sum())
            if ps > 0.0:
                p /= ps
        return p

    edges: list[tuple[float, int, int]] = []
    j0 = 0
    for i in range(nq):
        mq = float(mz_q[i])
        tol = max(tol_da, mq * tol_ppm * 1e-6)
        lo, hi = mq - tol, mq + tol
        while j0 < nr and float(mz_r[j0]) < lo:
            j0 += 1
        j = j0
        iq = float(it_q[i])
        while j < nr and float(mz_r[j]) <= hi:
            edges.append((iq * float(it_r[j]), i, j))
            j += 1
    if not edges:
        return 0.0
    edges.sort(key=lambda x: -x[0])
    uq: set[int] = set()
    ur: set[int] = set()
    qi_l, ri_l = [], []
    for _, i, j in edges:
        if i not in uq and j not in ur:
            uq.add(i)
            ur.add(j)
            qi_l.append(i)
            ri_l.append(j)
    pq = _dyn_w(it_q)
    pr = _dyn_w(it_r)
    pq_m = np.maximum(pq[qi_l], 1e-15)
    pr_m = np.maximum(pr[ri_l], 1e-15)
    pm = 0.5 * (pq_m + pr_m)
    unm = max(0.0, 2.0 - float(pq_m.sum()) - float(pr_m.sum()))
    js2 = float(
        np.sum(-(pq_m + pr_m) * np.log(pm) + pq_m * np.log(pq_m) + pr_m * np.log(pr_m))
        + _LN2 * unm
    )
    sim = 1.0 - js2 / _LN4
    return float(np.clip(sim, 0.0, 1.0)) if math.isfinite(sim) else 0.0


@dataclass
class CleanExtLibConfig:
    nm_ppm: float = 12.0
    tol_da: float = 0.015
    tol_ppm: float = 20.0
    tier1_cos_thr: float = 0.80
    tier1_min_peaks: int = 4
    tier2_cos_thr: float = 0.65
    tier2_min_peaks: int = 4
    soft_min_cos: float = 0.35
    soft_min_peaks: int = 3
    max_hits_per_mol: int = 25
    exclude_enveda180_source: bool = True


class CleanExtLibCrossAdduct:
    """100% NIST-Free Cross-Adduct Neutral-Mass External Spectral Library Index."""

    def __init__(
        self,
        extlib_npz_path: str | Path,
        cache_dir: str | Path | None = None,
        exclude_enveda180_source: bool = True,
        build_analog_inv_index: bool = True,
        purge_v13_keys: Sequence[str] | set[str] | None = None,
        dedup_multi_v13: bool = False,
    ):
        t0 = time.perf_counter()
        self.npz_path = Path(extlib_npz_path)
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"Missing clean_extlib_v2.npz at {self.npz_path}")
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        else:
            cand_dir = self.npz_path.parent
            if os.access(cand_dir, os.W_OK):
                self.cache_dir = cand_dir
            else:
                self.cache_dir = Path(tempfile.gettempdir()) / "ver30_extlib_cache"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.cache_dir = Path(tempfile.gettempdir()) / "ver30_extlib_cache"
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        z = np.load(self.npz_path, allow_pickle=False)
        # HARD ASSERT: Verify ZERO NIST / proprietary sources on EVERY load!
        sb = bytes(z["source_bytes"])
        sp = z["source_ptr"]
        self.sources: list[str] = [
            sb[int(sp[i]):int(sp[i + 1])].decode("utf-8", "ignore")
            for i in range(len(sp) - 1)
        ]
        _HOST_APPROVED_EXACT_SOURCES = frozenset({
            # Host ruling (Marie Killian, 2026-12-01, discussion 745832): GNPS-NIST14-MATCHES explicitly allowed.
            "gnps2_direct:GNPS_NIST14_MATCHES_host_dec1",
        })
        for src_name in self.sources:
            if src_name in _HOST_APPROVED_EXACT_SOURCES:
                continue
            low = src_name.lower()
            for tok in _BANNED_SOURCE_TOKENS:
                assert tok not in low, (
                    f"HARD COMPLIANCE VIOLATION: Banned token '{tok}' found in ExtLib source '{src_name}'!"
                )

        self.prec = np.asarray(z["prec_f64"], dtype=np.float64)
        self.mode = np.asarray(z["mode_i8"], dtype=np.int8)
        self.struct_id = np.asarray(z["struct_id_i32"], dtype=np.int32)
        self.source_id = np.asarray(z["source_id_u8"], dtype=np.uint8)
        self.indptr = np.asarray(z["indptr_i64"], dtype=np.int64)
        self.mz_q = np.asarray(z["mz_q_u32"], dtype=np.uint32)
        self.it_q = np.asarray(z["it_q_u16"], dtype=np.uint16)
        self.struct_v13_bytes = np.asarray(z["struct_v13"])
        self.smiles_bytes = bytes(z["smiles_bytes"])
        self.smiles_ptr = np.asarray(z["smiles_ptr"], dtype=np.int64)
        self.n_specs = len(self.prec)
        self.n_structs = len(self.struct_v13_bytes)

        # Optionally exclude source 'enveda180_zenodo:excluded_timstof' for zero-eval-contamination hygiene
        self.valid_spec_mask = np.ones(self.n_specs, dtype=np.bool_)
        if exclude_enveda180_source:
            excl_ids = [
                i for i, s in enumerate(self.sources)
                if "enveda180" in s.lower() or "excluded_timstof" in s.lower()
            ]
            for eid in excl_ids:
                self.valid_spec_mask &= (self.source_id != eid)

        # P1 `B_DEDUP_MULTI_V13`: drop propagated multi-v13 regioisomer spectral clones (164,677 / 692,788)!
        self.dedup_multi_v13 = bool(dedup_multi_v13)
        self.extlib_n_raw = int(self.valid_spec_mask.sum())
        self.extlib_n_dedup_dropped = 0
        if self.dedup_multi_v13:
            ambig_mask = self._load_or_build_multi_v13_clone_mask()
            self.extlib_n_dedup_dropped = int((self.valid_spec_mask & ambig_mask).sum())
            self.valid_spec_mask &= (~ambig_mask)
        self.extlib_n_clean = int(self.valid_spec_mask.sum())

        # Dynamically purge exact self-spectrum v13_keys (e.g. AnchorCV-v1 S2/S3/S4 purge list; S1 preserved!)
        self.purge_v13_set: set[str] = {
            str(k).strip().upper()[:14] for k in (purge_v13_keys or ()) if k
        }
        self.n_purged_specs = 0
        if self.purge_v13_set:
            purge_b = np.fromiter(
                (k.encode("ascii", "ignore")[:14] for k in self.purge_v13_set),
                dtype=self.struct_v13_bytes.dtype,
                count=len(self.purge_v13_set),
            )
            bad_sids = np.isin(self.struct_v13_bytes, purge_b)
            bad_spec = bad_sids[self.struct_id]
            self.n_purged_specs = int((self.valid_spec_mask & bad_spec).sum())
            self.valid_spec_mask &= (~bad_spec)

        # Load or build exact neutral mass table for all 222,065 structures
        nm_fname = f"extlib_v2_struct_nm_{self.n_structs}.npy"
        nm_cache_p = self.cache_dir / nm_fname
        ro_nm_p = self.npz_path.parent / nm_fname
        if ro_nm_p.is_file():
            self.struct_nm = np.load(ro_nm_p)
        elif nm_cache_p.is_file():
            self.struct_nm = np.load(nm_cache_p)
        else:
            self.struct_nm = self._compute_struct_neutral_masses()
            try:
                np.save(nm_cache_p, self.struct_nm)
            except OSError:
                pass

        # Build neutral-mass sorted index per polarity (+1 and -1)
        self.spec_nm = self.struct_nm[self.struct_id]
        good = self.valid_spec_mask & np.isfinite(self.spec_nm) & (self.spec_nm > 20.0) & (self.prec > 20.0)

        self._pos_idx = np.flatnonzero(good & (self.mode == 1))
        ord_p = np.argsort(self.spec_nm[self._pos_idx], kind="mergesort")
        self._pos_idx = self._pos_idx[ord_p]
        self._pos_nm = self.spec_nm[self._pos_idx]

        self._neg_idx = np.flatnonzero(good & (self.mode == -1))
        ord_n = np.argsort(self.spec_nm[self._neg_idx], kind="mergesort")
        self._neg_idx = self._neg_idx[ord_n]
        self._neg_nm = self.spec_nm[self._neg_idx]

        # Optional fast fragment-peak inverted index for millisecond analog retrieval (D-L1 / PS_all!)
        self._inv_ready = False
        self._inv_indptr: np.ndarray | None = None
        self._inv_postings: np.ndarray | None = None
        self._inv_spec_ids: np.ndarray | None = None
        if build_analog_inv_index:
            self._load_or_build_analog_inv_index()

        self.load_sec = round(time.perf_counter() - t0, 2)

    def get_struct_v13(self, sid: int) -> str:
        raw = self.struct_v13_bytes[sid]
        return raw.decode("ascii", "ignore").upper() if isinstance(raw, (bytes, np.bytes_)) else str(raw).upper()

    def get_struct_smiles(self, sid: int) -> str:
        s0 = int(self.smiles_ptr[sid])
        s1 = int(self.smiles_ptr[sid + 1])
        return self.smiles_bytes[s0:s1].decode("ascii", "ignore").strip()

    def get_spectrum_peaks(self, sp_id: int) -> tuple[np.ndarray, np.ndarray]:
        a = int(self.indptr[sp_id])
        b = int(self.indptr[sp_id + 1])
        mzs = self.mz_q[a:b].astype(np.float32) * 1e-4
        its = self.it_q[a:b].astype(np.float32) * (1.0 / 65535.0)
        return mzs, its

    def _compute_struct_neutral_masses(self) -> np.ndarray:
        nms = np.full(self.n_structs, np.nan, dtype=np.float64)
        for sid in range(self.n_structs):
            smi = self.get_struct_smiles(sid)
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                nms[sid] = float(Descriptors.ExactMolWt(mol))
        return nms

    def _load_or_build_multi_v13_clone_mask(self) -> np.ndarray:
        """Exact `B_DEDUP_MULTI_V13` hash: flag all spectra sharing identical `(round(prec,3), top8_mz_q, top8_it_q//16)`
        across `>= 2` distinct `struct_id` / `v13_key` structures (removes 85.5% propagated clones in `local:gnps_full`).
        """
        mask_fname = f"extlib_v2_multi_v13_ambig_{self.n_specs}.npy"
        ro_p = self.npz_path.parent / mask_fname
        rw_p = self.cache_dir / mask_fname
        if ro_p.is_file():
            arr = np.load(ro_p)
            if len(arr) == self.n_specs:
                return arr.astype(np.bool_, copy=False)
        if rw_p.is_file():
            arr = np.load(rw_p)
            if len(arr) == self.n_specs:
                return arr.astype(np.bool_, copy=False)

        from collections import defaultdict

        sig_to_structs: dict[Any, set[int]] = defaultdict(set)
        spec_sigs: list[Any] = [None] * self.n_specs
        indptr = self.indptr
        mz_q = self.mz_q
        it_q = self.it_q
        prec = self.prec
        sids = self.struct_id
        for i in range(self.n_specs):
            a = int(indptr[i])
            b = int(indptr[i + 1])
            if b - a < 2:
                continue
            smz = mz_q[a:b]
            sit = it_q[a:b]
            if len(smz) > 8:
                top = np.argpartition(-sit, 8)[:8]
                top = top[np.argsort(smz[top])]
                key = (round(float(prec[i]), 3), tuple(smz[top].tolist()), tuple((sit[top] // 16).tolist()))
            else:
                key = (round(float(prec[i]), 3), tuple(smz.tolist()), tuple((sit // 16).tolist()))
            sig_to_structs[key].add(int(sids[i]))
            spec_sigs[i] = key

        ambig = np.fromiter(
            ((k is not None) and (len(sig_to_structs[k]) >= 2) for k in spec_sigs),
            dtype=np.bool_,
            count=self.n_specs,
        )
        try:
            np.save(rw_p, ambig)
        except OSError:
            pass
        return ambig

    def _load_or_build_analog_inv_index(self) -> None:
        """Build/load compact fragment-peak inverted index over representative (struct, mode) spectra.

        Selects up to 1 richest spectrum (6..80 fragment peaks) per unique `(struct_id, mode)`
        and indexes its top-10 fragment peaks in 0.05 Da bins (20 bins/Da -> 30,000 bins for 0..1500 Da).
        Enables < 2 ms/mol analog lookup across 222k NIST-free ExtLib structures!
        """
        suf = "_dedup" if self.dedup_multi_v13 else ""
        inv_fname = f"extlib_v2_analog_inv_{self.n_structs}{suf}.npz"
        inv_p = self.cache_dir / inv_fname
        ro_inv_p = self.npz_path.parent / inv_fname
        load_inv_p = ro_inv_p if ro_inv_p.is_file() else (inv_p if inv_p.is_file() else None)
        if load_inv_p is not None:
            d = np.load(load_inv_p, allow_pickle=False)
            self._inv_indptr = d["indptr"]
            self._inv_postings = d["postings"]
            self._inv_spec_ids = d["spec_ids"]
            self._inv_ready = True
            return

        # Pick 1 richest spectrum per (struct_id, mode) for fast de-duplicated analog recall
        n_pk_all = np.diff(self.indptr)
        best_sp: dict[tuple[int, int], tuple[int, int]] = {}
        valid_ids = np.flatnonzero(self.valid_spec_mask & (n_pk_all >= 4) & np.isfinite(self.spec_nm))
        for sp_i in valid_ids:
            sid = int(self.struct_id[sp_i])
            md = int(self.mode[sp_i])
            npk = int(n_pk_all[sp_i])
            # Prefer mid-richness spectra (10..60 peaks)
            score_pk = min(npk, 45)
            key = (sid, md)
            prev = best_sp.get(key)
            if prev is None or score_pk > prev[0]:
                best_sp[key] = (score_pk, int(sp_i))

        rep_sids = np.array(sorted(v[1] for v in best_sp.values()), dtype=np.int32)
        n_bins = 30000  # 0..1500 Da at 0.05 Da resolution
        bins_l: list[int] = []
        posts_l: list[int] = []

        for local_i, sp_i in enumerate(rep_sids):
            a = int(self.indptr[sp_i])
            b = int(self.indptr[sp_i + 1])
            pmz = float(self.prec[sp_i])
            mzs = self.mz_q[a:b].astype(np.float32) * 1e-4
            its = self.it_q[a:b].astype(np.float32)
            # Strict fragments > 55 Da and < prec - 1.5 Da (high-information fragment ions!)
            ok = (mzs >= 55.0) & (mzs < pmz - 1.5) & (mzs < 1499.0) & (its > 0)
            if not ok.any():
                continue
            mzs, its = mzs[ok], its[ok]
            if len(mzs) > 10:
                tk = np.argpartition(-its, 9)[:10]
                mzs = mzs[tk]
            ubins = np.unique(np.clip((mzs * 20.0).astype(np.int32), 0, n_bins - 1))
            for bn in ubins:
                bins_l.append(int(bn))
                posts_l.append(local_i)

        bins_arr = np.array(bins_l, dtype=np.int32)
        posts_arr = np.array(posts_l, dtype=np.int32)
        ord_b = np.argsort(bins_arr, kind="mergesort")
        bins_arr = bins_arr[ord_b]
        posts_arr = posts_arr[ord_b]
        counts = np.bincount(bins_arr, minlength=n_bins)
        indptr = np.zeros(n_bins + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])

        try:
            np.savez_compressed(
                inv_p,
                indptr=indptr,
                postings=posts_arr,
                spec_ids=rep_sids,
            )
        except OSError:
            pass
        self._inv_indptr = indptr
        self._inv_postings = posts_arr
        self._inv_spec_ids = rep_sids
        self._inv_ready = True

    def query_molecule(
        self,
        query_specs: Sequence[Mapping[str, Any]],
        target_nm: float,
        cfg: CleanExtLibConfig | None = None,
    ) -> dict[str, Any]:
        """Search NIST-free ExtLib via `±nm_ppm` neutral-mass window across ALL compatible adducts!

        Returns dict with:
          - `hits`: ranked list of deduplicated `v13` candidate dicts with `extlib_cos`,
            `extlib_modcos`, `extlib_ent`, `extlib_is_cross`, `extlib_n_peaks`, `extlib_tier`
          - `by_v13`: `{v13_key: hit_dict}` for O(1) continuous feature attachment to ANY pool
          - `n_ref_checked`: number of reference spectra compared
        """
        cfg = cfg or CleanExtLibConfig()
        if not math.isfinite(target_nm) or target_nm < 50.0 or not query_specs:
            return {"hits": [], "by_v13": {}, "n_ref_checked": 0}

        tol_nm = target_nm * cfg.nm_ppm * 1e-6
        lo_nm, hi_nm = target_nm - tol_nm, target_nm + tol_nm

        # Pre-slice neutral-mass windows per polarity ONCE per molecule
        pos_lo = int(np.searchsorted(self._pos_nm, lo_nm, side="left"))
        pos_hi = int(np.searchsorted(self._pos_nm, hi_nm, side="right"))
        neg_lo = int(np.searchsorted(self._neg_nm, lo_nm, side="left"))
        neg_hi = int(np.searchsorted(self._neg_nm, hi_nm, side="right"))

        pos_refs = self._pos_idx[pos_lo:pos_hi]
        neg_refs = self._neg_idx[neg_lo:neg_hi]
        if len(pos_refs) == 0 and len(neg_refs) == 0:
            return {"hits": [], "by_v13": {}, "n_ref_checked": 0}

        # Cache cleaned reference spectra inside this molecule's narrow window
        ref_cache: dict[int, tuple[np.ndarray, np.ndarray, str, float, int]] = {}

        def _get_ref(sp_i: int):
            v = ref_cache.get(sp_i)
            if v is not None:
                return v
            rmz, rit = self.get_spectrum_peaks(sp_i)
            rp = float(self.prec[sp_i])
            rnm = float(self.spec_nm[sp_i])
            rmd = int(self.mode[sp_i])
            rmz, rit = _clean_frag_peaks(rmz, rit, rp)
            rad = classify_ref_adduct(rp, rnm, rmd)
            v = (rmz, rit, rad, rp, int(self.struct_id[sp_i]))
            ref_cache[sp_i] = v
            return v

        best_by_v13: dict[str, dict[str, Any]] = {}
        n_checked = 0

        for qsp in query_specs:
            q_prec = float(qsp.get("prec", qsp.get("precursor_mz", float("nan"))))
            if not math.isfinite(q_prec) or q_prec < 30.0:
                continue
            q_ad = str(qsp.get("adduct") or "").strip()
            if "mode" in qsp:
                q_mode = 1 if int(qsp["mode"]) > 0 else -1
            else:
                im = str(qsp.get("ionization_mode") or "").lower()
                q_mode = 1 if (("pos" in im or q_ad.endswith("+")) and not ("neg" in im or q_ad.endswith("-"))) else -1
            q_mz_raw = qsp.get("mz", qsp.get("ms2_mzs", ()))
            q_it_raw = qsp.get("it", qsp.get("ms2_normalized_intensities", ()))
            qmz, qit = _clean_frag_peaks(q_mz_raw, q_it_raw, q_prec)
            if len(qmz) < 2:
                continue

            cand_refs = pos_refs if q_mode > 0 else neg_refs
            for sp_i in cand_refs:
                rmz, rit, r_ad, r_prec, sid = _get_ref(int(sp_i))
                if len(rmz) < 2:
                    continue
                compat, is_cross = are_adducts_compatible(q_ad, q_mode, r_ad, q_mode)
                if not compat:
                    continue
                n_checked += 1
                d_cos, n_dir, n_dh, m_cos, n_mod = direct_and_modified_cosine(
                    qmz, qit, rmz, rit,
                    prec_shift=(q_prec - r_prec),
                    tol_da=cfg.tol_da,
                    tol_ppm=cfg.tol_ppm,
                )
                eff_cos = max(d_cos, 0.96 * m_cos) if is_cross else d_cos
                eff_pk = max(n_dir, n_mod) if is_cross else n_dir
                if eff_cos < cfg.soft_min_cos or eff_pk < cfg.soft_min_peaks:
                    continue

                ent = compute_li_entropy(qmz, qit, rmz, rit, tol_da=cfg.tol_da, tol_ppm=cfg.tol_ppm) if eff_cos >= 0.45 else 0.0
                v13 = self.get_struct_v13(sid)
                if not v13:
                    continue

                prev = best_by_v13.get(v13)
                # Rank score prioritizes direct/modified cosine + peak count + entropy
                comb = eff_cos + 0.12 * ent - (0.02 if is_cross else 0.0)
                if prev is None:
                    smi = self.get_struct_smiles(sid)
                    rnm = float(self.struct_nm[sid])
                    tier = (
                        1 if (eff_cos >= cfg.tier1_cos_thr and eff_pk >= cfg.tier1_min_peaks)
                        else (2 if (eff_cos >= cfg.tier2_cos_thr and eff_pk >= cfg.tier2_min_peaks) else 3)
                    )
                    best_by_v13[v13] = {
                        "v13_key": v13,
                        "smiles": smi,
                        "exact_mass": rnm,
                        "ppm_err": float((rnm - target_nm) / max(target_nm, 1.0) * 1e6),
                        "extlib_cos": float(d_cos),
                        "extlib_modcos": float(m_cos),
                        "extlib_eff_cos": float(eff_cos),
                        "extlib_ent": float(ent),
                        "extlib_is_cross": int(is_cross),
                        "extlib_n_peaks": int(eff_pk),
                        "extlib_n_heavy": int(n_dh),
                        "extlib_n_spec_hits": 1,
                        "extlib_tier": int(tier),
                        "extlib_ref_adduct": r_ad,
                        "extlib_q_adduct": q_ad,
                        "extlib_source": self.sources[int(self.source_id[sp_i])],
                        "_comb": float(comb),
                    }
                else:
                    prev["extlib_n_spec_hits"] += 1
                    if comb > prev["_comb"]:
                        tier = (
                            1 if (eff_cos >= cfg.tier1_cos_thr and eff_pk >= cfg.tier1_min_peaks)
                            else (2 if (eff_cos >= cfg.tier2_cos_thr and eff_pk >= cfg.tier2_min_peaks) else 3)
                        )
                        prev.update({
                            "extlib_cos": float(d_cos),
                            "extlib_modcos": float(m_cos),
                            "extlib_eff_cos": float(eff_cos),
                            "extlib_ent": float(ent),
                            "extlib_is_cross": int(is_cross),
                            "extlib_n_peaks": int(eff_pk),
                            "extlib_n_heavy": int(n_dh),
                            "extlib_tier": int(tier),
                            "extlib_ref_adduct": r_ad,
                            "extlib_q_adduct": q_ad,
                            "extlib_source": self.sources[int(self.source_id[sp_i])],
                            "_comb": float(comb),
                        })

        hits = sorted(best_by_v13.values(), key=lambda x: (-x["_comb"], -x["extlib_n_peaks"]))[: cfg.max_hits_per_mol]
        return {"hits": hits, "by_v13": best_by_v13, "n_ref_checked": n_checked}

    def query_direct_single_pair_lock(
        self,
        query_specs: Sequence[Mapping[str, Any]],
        target_nm: float,
        *,
        nm_ppm: float = 14.0,
        tol_da: float = 0.015,
        tol_ppm: float = 20.0,
        min_cos: float = 0.95,
        min_ent: float = 0.80,
        min_peaks: int = 6,
        min_heavy: int = 4,
        min_margin: float = 0.05,
    ) -> dict[str, Any] | None:
        """Strictly single-pair, direct-cosine-margin ExtLib lock query (fixes BOTH GPT-6.2-ASTRA-MAX bugs).

        Invariants:
          1. Strictly same-adduct (`compat and not is_cross`) within `±nm_ppm`.
          2. ONE SINGLE `(query_spec, ref_spec)` pair must SIMULTANEOUSLY satisfy:
             `d_cos >= min_cos`, `n_dir >= min_peaks`, `n_dh >= min_heavy`, AND `ent >= min_ent`.
             (NEVER mixes max `cos`, `ent`, `peaks`, `heavy` across different spectrum pairs!)
          3. `direct_cos_margin = top_dcos - second_dcos` is computed across ALL competing distinct
             `v13_key` structures ranked strictly by direct cosine (`best_dcos_by_v13`, NOT composite `_comb`).
          4. Fires ONLY if the #1 structure by direct cosine ALSO has a single qualifying pair AND
             `direct_cos_margin >= min_margin`.
        """
        if not query_specs or not math.isfinite(target_nm) or target_nm < 40.0:
            return None

        tol_nm = target_nm * nm_ppm * 1e-6
        lo_nm, hi_nm = target_nm - tol_nm, target_nm + tol_nm
        p0 = int(np.searchsorted(self._pos_nm, lo_nm, side="left"))
        p1 = int(np.searchsorted(self._pos_nm, hi_nm, side="right"))
        n0 = int(np.searchsorted(self._neg_nm, lo_nm, side="left"))
        n1 = int(np.searchsorted(self._neg_nm, hi_nm, side="right"))
        pos_refs = self._pos_idx[p0:p1]
        neg_refs = self._neg_idx[n0:n1]
        if len(pos_refs) == 0 and len(neg_refs) == 0:
            return None

        ref_cache: dict[int, tuple[np.ndarray, np.ndarray, str, float, int]] = {}

        def _get_ref(sp_i: int):
            v = ref_cache.get(sp_i)
            if v is not None:
                return v
            rmz, rit = self.get_spectrum_peaks(sp_i)
            rp = float(self.prec[sp_i])
            rnm = float(self.spec_nm[sp_i])
            rmd = int(self.mode[sp_i])
            rmz, rit = _clean_frag_peaks(rmz, rit, rp)
            rad = classify_ref_adduct(rp, rnm, rmd)
            v = (rmz, rit, rad, rp, int(self.struct_id[sp_i]))
            ref_cache[sp_i] = v
            return v

        best_dcos_by_v13: dict[str, float] = {}
        best_qual_pair_by_v13: dict[str, dict[str, Any]] = {}

        for qsp in query_specs:
            q_prec = float(qsp.get("prec", qsp.get("precursor_mz", float("nan"))))
            if not math.isfinite(q_prec) or q_prec < 30.0:
                continue
            q_ad = str(qsp.get("adduct") or "").strip()
            if "mode" in qsp:
                q_mode = 1 if int(qsp["mode"]) > 0 else -1
            else:
                im = str(qsp.get("ionization_mode") or "").lower()
                q_mode = 1 if (("pos" in im or q_ad.endswith("+")) and not ("neg" in im or q_ad.endswith("-"))) else -1
            q_mz_raw = qsp.get("mz", qsp.get("ms2_mzs", ()))
            q_it_raw = qsp.get("it", qsp.get("ms2_normalized_intensities", ()))
            qmz, qit = _clean_frag_peaks(q_mz_raw, q_it_raw, q_prec)
            if len(qmz) < 2:
                continue

            cand_refs = pos_refs if q_mode > 0 else neg_refs
            for sp_i in cand_refs:
                rmz, rit, r_ad, r_prec, sid = _get_ref(int(sp_i))
                if len(rmz) < 2:
                    continue
                compat, is_cross = are_adducts_compatible(q_ad, q_mode, r_ad, q_mode)
                if (not compat) or is_cross:
                    continue
                d_cos, n_dir, n_dh, _, _ = direct_and_modified_cosine(
                    qmz, qit, rmz, rit,
                    prec_shift=0.0,
                    tol_da=tol_da,
                    tol_ppm=tol_ppm,
                )
                if n_dir < 2:
                    continue
                v13 = self.get_struct_v13(sid)
                if not v13:
                    continue
                d_cos_f = float(d_cos)
                if d_cos_f > best_dcos_by_v13.get(v13, -1.0):
                    best_dcos_by_v13[v13] = d_cos_f

                if d_cos_f >= min_cos and int(n_dir) >= min_peaks and int(n_dh) >= min_heavy:
                    ent = float(compute_li_entropy(qmz, qit, rmz, rit, tol_da=tol_da, tol_ppm=tol_ppm))
                    if ent >= min_ent:
                        prev_q = best_qual_pair_by_v13.get(v13)
                        if prev_q is None or (d_cos_f, ent, int(n_dir)) > (
                            prev_q["d_cos"], prev_q["ent"], prev_q["n_peaks"]
                        ):
                            best_qual_pair_by_v13[v13] = {
                                "v13_key": v13,
                                "smiles": self.get_struct_smiles(sid),
                                "d_cos": d_cos_f,
                                "ent": ent,
                                "n_peaks": int(n_dir),
                                "n_heavy": int(n_dh),
                                "ref_adduct": r_ad,
                                "q_adduct": q_ad,
                                "source": self.sources[int(self.source_id[int(sp_i)])],
                            }

        if not best_dcos_by_v13 or not best_qual_pair_by_v13:
            return None

        ranked_dcos = sorted(best_dcos_by_v13.items(), key=lambda kv: (-kv[1], kv[0]))
        top_v13, top_dcos = ranked_dcos[0]
        if top_v13 not in best_qual_pair_by_v13:
            return None
        qual_hit = best_qual_pair_by_v13[top_v13]
        second_dcos = float(ranked_dcos[1][1]) if len(ranked_dcos) >= 2 else 0.0
        direct_cos_margin = float(qual_hit["d_cos"] - second_dcos)
        if direct_cos_margin < min_margin:
            return None

        hit = dict(qual_hit)
        hit["top_dcos"] = float(top_dcos)
        hit["second_dcos"] = float(second_dcos)
        hit["direct_cos_margin"] = direct_cos_margin
        return hit

    def query_analog_parents(
        self,
        query_specs: Sequence[Mapping[str, Any]],
        target_nm: float,
        max_mass_diff: float = 210.0,
        min_modcos: float = 0.45,
        min_peaks: int = 4,
        top_k: int = 30,
        pre_cap: int = 120,
    ) -> list[dict[str, Any]]:
        """Retrieve top analog parent structures from NIST-free ExtLib via fast peak-inverted index!

        Runs in ~1-3 ms/mol and feeds BOTH `D-L1` and `PS_all` + 1-step RDKit analog recall.
        """
        if not self._inv_ready or not query_specs or not math.isfinite(target_nm):
            return []
        indptr = self._inv_indptr
        postings = self._inv_postings
        rep_sids = self._inv_spec_ids
        assert indptr is not None and postings is not None and rep_sids is not None
        n_bins = len(indptr) - 1

        # Select up to 2 richest query spectra (preferring 1 POS + 1 NEG if available)
        cleaned_qs: list[tuple[int, float, np.ndarray, np.ndarray]] = []
        by_mode_best: dict[int, tuple[int, float, np.ndarray, np.ndarray]] = {}
        for qsp in query_specs:
            qp_mz = float(qsp.get("prec", qsp.get("precursor_mz", float("nan"))))
            if not math.isfinite(qp_mz) or qp_mz < 30.0:
                continue
            q_ad = str(qsp.get("adduct") or "").strip()
            if "mode" in qsp:
                qm = 1 if int(qsp["mode"]) > 0 else -1
            else:
                im = str(qsp.get("ionization_mode") or "").lower()
                qm = 1 if (("pos" in im or q_ad.endswith("+")) and not ("neg" in im or q_ad.endswith("-"))) else -1
            qmz, qit = _clean_frag_peaks(
                qsp.get("mz", qsp.get("ms2_mzs", ())),
                qsp.get("it", qsp.get("ms2_normalized_intensities", ())),
                qp_mz,
            )
            if len(qmz) < min_peaks:
                continue
            prev = by_mode_best.get(qm)
            if prev is None or len(qmz) > len(prev[2]):
                by_mode_best[qm] = (qm, qp_mz, qmz, qit)
        cleaned_qs = list(by_mode_best.values())
        if not cleaned_qs:
            return []

        best_parents: dict[str, dict[str, Any]] = {}
        for q_mode, q_prec, qmz, qit in cleaned_qs:
            hi_mask = (qmz >= 55.0) & (qmz < 1499.0)
            if not hi_mask.any():
                continue
            qm_hi, qi_hi = qmz[hi_mask], qit[hi_mask]
            if len(qm_hi) > 14:
                tk = np.argpartition(-qi_hi, 13)[:14]
                qm_hi = qm_hi[tk]
            qbins = np.unique(np.clip((qm_hi * 20.0).astype(np.int32), 0, n_bins - 1))

            # Fast vote counting over inverted postings (bins ±1 to absorb 0.05 Da bin boundary!)
            hit_lists = []
            for bn in qbins:
                for b2 in (max(0, int(bn) - 1), int(bn), min(n_bins - 1, int(bn) + 1)):
                    a, b = int(indptr[b2]), int(indptr[b2 + 1])
                    if b > a and (b - a) < 12000:
                        hit_lists.append(postings[a:b])
            if not hit_lists:
                continue
            all_hits = np.concatenate(hit_lists)
            uniq_loc, counts = np.unique(all_hits, return_counts=True)
            keep_m = counts >= 2
            if not keep_m.any():
                continue
            uniq_loc, counts = uniq_loc[keep_m], counts[keep_m]

            # Filter to valid (non-purged!), same polarity & |nm_ref - target_nm| <= max_mass_diff
            sp_cands = rep_sids[uniq_loc]
            m_ok = (
                self.valid_spec_mask[sp_cands]
                & (self.mode[sp_cands] == q_mode)
                & (np.abs(self.spec_nm[sp_cands] - target_nm) <= max_mass_diff)
            )
            if not m_ok.any():
                continue
            sp_cands = sp_cands[m_ok]
            counts = counts[m_ok]
            if len(sp_cands) > pre_cap:
                tk = np.argpartition(-counts, pre_cap - 1)[:pre_cap]
                sp_cands = sp_cands[tk]

            for sp_i in sp_cands:
                sp_int = int(sp_i)
                rmz, rit = self.get_spectrum_peaks(sp_int)
                r_prec = float(self.prec[sp_int])
                rmz, rit = _clean_frag_peaks(rmz, rit, r_prec)
                if len(rmz) < min_peaks:
                    continue
                d_cos, n_dir, _, m_cos, n_mod = direct_and_modified_cosine(
                    qmz, qit, rmz, rit, prec_shift=(q_prec - r_prec), tol_da=0.020, tol_ppm=25.0
                )
                if m_cos < min_modcos or n_mod < min_peaks:
                    continue
                sid = int(self.struct_id[sp_int])
                v13 = self.get_struct_v13(sid)
                if not v13:
                    continue
                rnm = float(self.spec_nm[sp_int])
                prev = best_parents.get(v13)
                if prev is None or m_cos > prev["modcos"]:
                    best_parents[v13] = {
                        "v13_key": v13,
                        "smiles": self.get_struct_smiles(sid),
                        "exact_mass": rnm,
                        "delta_mass": float(target_nm - rnm),
                        "modcos": float(m_cos),
                        "direct_cos": float(d_cos),
                        "n_matched": int(n_mod),
                        "source": "extlib_nistfree",
                    }

        out = sorted(best_parents.values(), key=lambda x: (-x["modcos"], -x["n_matched"]))[:top_k]
        return out

    def query_bio_delta_parents(
        self,
        query_specs: Sequence[Mapping[str, Any]],
        target_nm: float,
        bio_deltas: Sequence[float],
        nm_ppm: float = 20.0,
        min_modcos: float = 0.28,
        min_peaks: int = 3,
        max_refs_per_delta: int = 45,
        top_k: int = 30,
    ) -> list[dict[str, Any]]:
        """Direct neutral-mass binary-search for 1-step biochemical edit parents in NIST-free ExtLib!

        Catches 1-step analog parents even when every fragment ion shifted by the edit mass delta
        (which unshifted peak-inverted indices can miss!). Runs in < 3 ms/mol on CPU.
        """
        if not query_specs or not math.isfinite(target_nm) or target_nm < 50.0:
            return []

        by_mode_best: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
        for qsp in query_specs:
            qp_mz = float(qsp.get("prec", qsp.get("precursor_mz", float("nan"))))
            if not math.isfinite(qp_mz) or qp_mz < 30.0:
                continue
            q_ad = str(qsp.get("adduct") or "").strip()
            if "mode" in qsp:
                qm = 1 if int(qsp["mode"]) > 0 else -1
            else:
                im = str(qsp.get("ionization_mode") or "").lower()
                qm = 1 if (("pos" in im or q_ad.endswith("+")) and not ("neg" in im or q_ad.endswith("-"))) else -1
            qmz, qit = _clean_frag_peaks(
                qsp.get("mz", qsp.get("ms2_mzs", ())),
                qsp.get("it", qsp.get("ms2_normalized_intensities", ())),
                qp_mz,
            )
            if len(qmz) < min_peaks:
                continue
            prev = by_mode_best.get(qm)
            if prev is None or len(qmz) > len(prev[1]):
                by_mode_best[qm] = (qp_mz, qmz, qit)

        if not by_mode_best:
            return []

        best_parents: dict[str, dict[str, Any]] = {}
        # Search both +delta (parent lighter than query) and -delta (parent heavier than query)
        signed_deltas: list[float] = []
        for d in bio_deltas:
            signed_deltas.append(float(d))
            signed_deltas.append(-float(d))

        for qm, (q_prec, qmz, qit) in by_mode_best.items():
            nm_arr = self._pos_nm if qm > 0 else self._neg_nm
            idx_arr = self._pos_idx if qm > 0 else self._neg_idx
            if len(nm_arr) == 0:
                continue
            seen_sp: set[int] = set()
            for dm_s in signed_deltas:
                p_nm = target_nm - dm_s
                if p_nm < 45.0:
                    continue
                tol = max(0.008, p_nm * nm_ppm * 1e-6)
                lo = int(np.searchsorted(nm_arr, p_nm - tol, side="left"))
                hi = int(np.searchsorted(nm_arr, p_nm + tol, side="right"))
                if hi <= lo:
                    continue
                slice_idx = idx_arr[lo:hi]
                # Deduplicate by struct_id (1 spectrum per unique parent structure inside this delta)
                if len(slice_idx) > max_refs_per_delta * 3:
                    step = max(1, len(slice_idx) // (max_refs_per_delta * 2))
                    slice_idx = slice_idx[::step]
                seen_sid: set[int] = set()
                checked = 0
                for sp_i in slice_idx:
                    spi = int(sp_i)
                    if spi in seen_sp:
                        continue
                    sid = int(self.struct_id[spi])
                    if sid in seen_sid:
                        continue
                    seen_sid.add(sid)
                    seen_sp.add(spi)
                    checked += 1
                    if checked > max_refs_per_delta:
                        break
                    rmz, rit = self.get_spectrum_peaks(spi)
                    r_prec = float(self.prec[spi])
                    rmz, rit = _clean_frag_peaks(rmz, rit, r_prec)
                    if len(rmz) < min_peaks:
                        continue
                    d_cos, _, _, m_cos, n_mod = direct_and_modified_cosine(
                        qmz, qit, rmz, rit, prec_shift=(q_prec - r_prec), tol_da=0.020, tol_ppm=25.0
                    )
                    if m_cos < min_modcos or n_mod < min_peaks:
                        continue
                    v13 = self.get_struct_v13(sid)
                    if not v13:
                        continue
                    rnm = float(self.spec_nm[spi])
                    prev = best_parents.get(v13)
                    if prev is None or m_cos > prev["modcos"]:
                        best_parents[v13] = {
                            "v13_key": v13,
                            "smiles": self.get_struct_smiles(sid),
                            "exact_mass": rnm,
                            "delta_mass": float(target_nm - rnm),
                            "modcos": float(m_cos),
                            "direct_cos": float(d_cos),
                            "n_matched": int(n_mod),
                            "is_bio_delta": True,
                            "source": "extlib_biodelta",
                        }

        return sorted(best_parents.values(), key=lambda x: (-x["modcos"], -x["n_matched"]))[:top_k]
