"""Pure-MIT Clean-Room Transductive, Analog Recall, APRIOR-411k & Global Uniqueness Suite (`clean_transductive_v2.py`).

100% Clean-Room, Pure-MIT, Prize-Eligible ONLY!
ZERO public 0.509/0.512 code/weights, ZERO NIST, ZERO runtime `.fit()`.

Components:
  1. `OmniAdductN1c`: Within-test omni-adduct modified-cosine spectral network across ALL adducts
     (`tau=0.58-0.60`, `(cos^4)*(1+anchor_conf)` weights, polarity-split timsTOF mass guard).
  2. `TrainSpectralDL1`: Fast inverted-index 2-step analog parent retrieval & same-mass lookup over
     purged `open_spectral_index.npz` (`2.49M` train spectra, `368k` analog reps) + 23-delta NP
     biochemical edit-mass plausibility.
  3. `PolarityDualModeSync`: Polarity-split `enveda_physics_v1` `nm_pos_cal`/`nm_neg_cal` dual-mode
     mass agreement features (`<= 3.0 ppm` continuous soft feature + Rank-2..25 violation penalty).
  4. `CleanVirtualNPRecall` + `UniversalPSAllAndAnalogRecall`:
     - Binary-search retrieval over our 44.4M Clean-Room `virtual_np_compact` (`±12 ppm`).
     - Delta-mass-gated 1-step RDKit biochemical edit recall (64 Pure-MIT NP SMIRKS transforms)
       fired ONLY when `|(nm_query - nm_parent) - rxn_dm| <= max(0.015, nm * 15e-6)` from top
       spectral parents (`purged train` + `NIST-free ExtLib` + `confident test N-1c neighbors`)!
     - Universal `PS_all` parent-spectrum evidence computed for EVERY candidate regardless of source.
  5. `CleanAPrior411k` (R1 UNLOCKED!): Continuous `aprior_ll` & `aprior_ll_z` for ALL ranks
     (including Rank-1!) using our Pure-MIT offline LightGBM `APriorV2Ensemble` (strict `fold=0` OOF
     support for `B0ne`, `deploy` for `A_NP250` & test).
  6. `GlobalHungarianUniqueness`: Exact global expected-MRR uniqueness assignment via
     `scipy.optimize.linear_sum_assignment` over `(molecules x competing v13 InChIKey-14s)`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
for _d in (_THIS_DIR, _THIS_DIR.parent / "oracle_055_audit"):
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import enveda_physics_v1 as epv1  # noqa: E402
from clean_extlib_crossadduct import (  # noqa: E402
    _clean_frag_peaks,
    direct_and_modified_cosine,
)

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(128)
_TAUT_ENUM.SetMaxTransforms(256)
_MORGAN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# 23 canonical NP biochemical edit mass deltas (exact monoisotopic Da)
NP_BIO_DELTAS_23 = np.array(
    [
        0.984016,    # NH <-> O (amidation / deamidation)
        2.015650,    # H2 (hydrogenation / dehydrogenation)
        13.979265,   # +O -H2 (ketone / aldehyde from CH2)
        14.015650,   # CH2 (methylation)
        15.994915,   # O (hydroxylation / epoxidation)
        18.010565,   # H2O (hydration / dehydration)
        27.994915,   # CO (formylation)
        28.031300,   # C2H4 (ethylation / chain +/-2C)
        29.974179,   # +O2 -H2 (CH3 -> COOH)
        30.010565,   # CH2O (methoxylation)
        33.961028,   # Cl - H (chlorination)
        42.010565,   # C2H2O (acetylation)
        43.989829,   # CO2 (carboxylation)
        57.021464,   # C2H3NO (glycine conjugation)
        68.062600,   # C5H8 (prenylation)
        79.956815,   # SO3 (sulfation)
        79.966331,   # HPO3 (phosphorylation)
        86.000394,   # C3H2O3 (malonylation)
        132.042259,  # C5H8O4 (pentose)
        146.057909,  # C6H10O4 (deoxyhexose / rhamnose)
        162.052824,  # C6H10O5 (hexose / glucose)
        176.032088,  # C6H8O6 (glucuronide)
        176.047344,  # C10H8O3 (feruloyl)
    ],
    dtype=np.float64,
)

# Extra biochemical transforms complementing vt_meta.json (pure-MIT RDKit SMIRKS)
_EXTRA_BIO_TRANSFORMS: tuple[tuple[str, float, str], ...] = (
    ("chloro_arom", 33.961028, "[c;H1:1]>>[c:1]Cl"),
    ("phospho_O", 79.966331, "[O;H1;!$(OC=O):1]>>[O:1]P(=O)(O)O"),
    ("dephospho_O", -79.966331, "[O:1]P(=O)([OH])[OH]>>[O:1]"),
    ("formyl_O", 27.994915, "[O;H1;!$(OC=O):1]>>[O:1]C=O"),
    ("formyl_N", 27.994915, "[N;H1,H2;!$(NC=O):1]>>[N:1]C=O"),
    ("deformyl_ON", -27.994915, "[O,N:1][CH1]=O>>[O,N:1]"),
    ("amino_arom", 15.010899, "[c;H1:1]>>[c:1]N"),
    ("deamino_all", -15.010899, "[c,C:1][NH2]>>[c,C:1]"),
    ("OH_to_NH2", -0.984016, "[c,C:1][OH]>>[c,C:1]N"),
    ("NH2_to_OH", 0.984016, "[c,C:1][NH2]>>[c,C:1]O"),
    ("chain_plus_CH2", 14.015650, "[C;H2;!R:1][C;H2;!R:2]>>[C:1]C[C:2]"),
    ("chain_plus_C2H4", 28.031300, "[C;H2;!R:1][C;H2;!R:2]>>[C:1]CC[C:2]"),
    ("demethyl_ester", -14.015650, "[C:1](=O)O[CH3]>>[C:1](=O)O"),
    ("propyl_O", 42.046950, "[O;H1;!$(OC=O):1]>>[O:1]CCC"),
    ("butyl_O", 56.062600, "[O;H1;!$(OC=O):1]>>[O:1]CCCC"),
    ("methyl_S", 14.015650, "[S;H1:1]>>[S:1]C"),
    ("sulfoxide_S", 15.994915, "[S;D2;H0:1]>>[S:1]=O"),
    ("desulfoxide_S", -15.994915, "[S;D3:1]=O>>[S:1]"),
    ("n_oxide", 15.994915, "[N,n;H0;D3,D2;!$(N=O):1]>>[*:1]=O"),
)


def _smiles_to_v13(smi: str, cache: dict[str, str] | None = None) -> str:
    s = str(smi or "").strip()
    if not s:
        return ""
    if cache is not None and s in cache:
        return cache[s]
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        k = ""
    else:
        Chem.RemoveStereochemistry(mol)
        try:
            k = Chem.MolToInchiKey(_TAUT_ENUM.Canonicalize(mol))[:14].upper()
        except Exception:
            k = Chem.MolToInchiKey(mol)[:14].upper()
    if cache is not None:
        cache[s] = k
    return k


def _get_morgan_packed(smi: str, fp_cache: dict[str, np.ndarray | None]) -> np.ndarray | None:
    if smi in fp_cache:
        return fp_cache[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        fp_cache[smi] = None
        return None
    bits = _MORGAN_2048.GetFingerprintAsNumPy(mol).astype(np.uint8)
    pk = np.packbits(bits)
    fp_cache[smi] = pk
    return pk


_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def tanimoto_packed_one_vs_many(fp_q: np.ndarray, fps_mat: np.ndarray) -> np.ndarray:
    """Fast exact Tanimoto between 1 packed uint8 fingerprint and N packed fingerprints."""
    if len(fps_mat) == 0:
        return np.empty(0, dtype=np.float32)
    inter = _POPCNT_LUT[np.bitwise_and(fps_mat, fp_q[None, :])].sum(axis=1)
    union = _POPCNT_LUT[np.bitwise_or(fps_mat, fp_q[None, :])].sum(axis=1)
    return (inter / np.maximum(union, 1)).astype(np.float32)


def is_bio_edit_delta(delta_mass: float, tol_da: float = 0.015) -> tuple[bool, float]:
    """Check whether `|delta_mass|` matches one of the 23 canonical NP biochemical edits."""
    adm = abs(float(delta_mass))
    if adm <= tol_da:
        return True, 0.0  # exact isomer / same mass!
    errs = np.abs(adm - NP_BIO_DELTAS_23)
    m_err = float(np.min(errs))
    return (m_err <= tol_da), m_err


# =============================================================================
# 1. Omni-Adduct N-1c Within-Test Spectral Network
# =============================================================================
class OmniAdductN1c:
    """All-pairs within-test modified-cosine spectral network across ALL test adducts.

    Uses a fast quantized fragment-peak inverted index so N=2,000 test molecules complete
    in ~1-2 seconds on CPU (O(N * avg_postings) instead of O(N^2) brute-force!).
    """

    def __init__(
        self,
        tau_edge: float = 0.55,
        tau_high: float = 0.60,
        min_peaks: int = 5,
        min_peaks_high: int = 6,
        max_mass_diff: float = 210.0,
        tol_da: float = 0.020,
        tol_ppm: float = 25.0,
    ):
        self.tau_edge = float(tau_edge)
        self.tau_high = float(tau_high)
        self.min_peaks = int(min_peaks)
        self.min_peaks_high = int(min_peaks_high)
        self.max_mass_diff = float(max_mass_diff)
        self.tol_da = float(tol_da)
        self.tol_ppm = float(tol_ppm)

    def build_network(
        self,
        mids: Sequence[str],
        specs_by_mid: Mapping[str, Sequence[Mapping[str, Any]]],
        qp_by_mid: Mapping[str, epv1.QueryPhysics],
    ) -> dict[str, list[dict[str, Any]]]:
        """Build undirected omni-adduct within-test neighbor graph `{mid: [neighbor_dicts]}`."""
        n_m = len(mids)
        mid_to_i = {m: i for i, m in enumerate(mids)}

        # Collect up to 2 best spectra per molecule (1 POS + 1 NEG if available)
        spec_list: list[tuple[int, int, float, float, str, np.ndarray, np.ndarray]] = []
        bin_map: dict[tuple[int, int], list[int]] = defaultdict(list)

        for mi, mid in enumerate(mids):
            qp = qp_by_mid.get(mid)
            nm = float(qp.nm_cal) if (qp is not None and math.isfinite(qp.nm_cal)) else float("nan")
            best_by_mode: dict[int, tuple[float, str, np.ndarray, np.ndarray]] = {}
            for sp in specs_by_mid.get(mid, ()):
                pmz = float(sp.get("prec", sp.get("precursor_mz", float("nan"))))
                if not math.isfinite(pmz) or pmz < 30.0:
                    continue
                ad = str(sp.get("adduct") or "").strip()
                if "mode" in sp:
                    md = 1 if int(sp["mode"]) > 0 else -1
                else:
                    im = str(sp.get("ionization_mode") or "").lower()
                    md = 1 if (("pos" in im or ad.endswith("+")) and not ("neg" in im or ad.endswith("-"))) else -1
                qmz, qit = _clean_frag_peaks(
                    sp.get("mz", sp.get("ms2_mzs", ())),
                    sp.get("it", sp.get("ms2_normalized_intensities", ())),
                    pmz,
                )
                if len(qmz) < self.min_peaks:
                    continue
                prev = best_by_mode.get(md)
                if prev is None or len(qmz) > len(prev[2]):
                    best_by_mode[md] = (pmz, ad, qmz, qit)

            for md, (pmz, ad, qmz, qit) in best_by_mode.items():
                s_idx = len(spec_list)
                spec_list.append((mi, md, pmz, nm, ad, qmz, qit))
                # Index top-12 fragment peaks >= 55 Da in 0.05 Da bins
                hi = qmz >= 55.0
                if hi.any():
                    mh, ih = qmz[hi], qit[hi]
                    if len(mh) > 12:
                        tk = np.argpartition(-ih, 11)[:12]
                        mh = mh[tk]
                    for b in np.unique((mh * 20.0).astype(np.int32)):
                        bin_map[(md, int(b))].append(s_idx)

        # Pairwise candidate generation via shared fragment bins + same-mass / bio-delta guard
        pair_best: dict[tuple[int, int], dict[str, Any]] = {}
        n_s = len(spec_list)
        for si in range(n_s):
            mi, md, pi, nmi, adi, mzi, iti = spec_list[si]
            # Collect candidate partner spectra sharing >= 2 bins (or small N -> compare all same-mode)
            if n_s <= 2000:
                cands = [sj for sj in range(si + 1, n_s) if spec_list[sj][1] == md and spec_list[sj][0] != mi]
            else:
                votes: dict[int, int] = defaultdict(int)
                hi = mzi >= 55.0
                if hi.any():
                    mh, ih = mzi[hi], iti[hi]
                    if len(mh) > 12:
                        mh = mh[np.argpartition(-ih, 11)[:12]]
                    for b in np.unique((mh * 20.0).astype(np.int32)):
                        for db in (-1, 0, 1):
                            for sj in bin_map.get((md, int(b) + db), ()):
                                if sj > si:
                                    votes[sj] += 1
                cands = [sj for sj, v in votes.items() if v >= 2 and spec_list[sj][0] != mi]

            for sj in cands:
                mj, _, pj, nmj, adj, mzj, itj = spec_list[sj]
                if math.isfinite(nmi) and math.isfinite(nmj):
                    dm = nmi - nmj
                    if abs(dm) > self.max_mass_diff:
                        continue
                else:
                    dm = pi - pj
                d_cos, n_dir, _, m_cos, n_mod = direct_and_modified_cosine(
                    mzi, iti, mzj, itj,
                    prec_shift=(pi - pj),
                    tol_da=self.tol_da,
                    tol_ppm=self.tol_ppm,
                )
                eff_cos = max(d_cos, m_cos)
                eff_pk = max(n_dir, n_mod)
                if eff_cos < self.tau_edge or eff_pk < self.min_peaks:
                    continue
                is_bio, _ = is_bio_edit_delta(dm, tol_da=0.015)
                key = (min(mi, mj), max(mi, mj))
                prev = pair_best.get(key)
                if prev is None or eff_cos > prev["modcos"]:
                    pair_best[key] = {
                        "mi": key[0],
                        "mj": key[1],
                        "modcos": float(eff_cos),
                        "direct_cos": float(d_cos),
                        "n_matched": int(eff_pk),
                        "is_high": bool(eff_cos >= self.tau_high and eff_pk >= self.min_peaks_high),
                        "is_cross_adduct": bool(adi != adj),
                        "is_bio_delta": bool(is_bio),
                        "dm_i_minus_j": float(
                            (float(qp_by_mid[mids[key[0]]].nm_cal) - float(qp_by_mid[mids[key[1]]].nm_cal))
                            if (key[0] < n_m and key[1] < n_m) else dm
                        ),
                    }

        neighbors: dict[str, list[dict[str, Any]]] = {m: [] for m in mids}
        for rec in pair_best.values():
            mi, mj = rec["mi"], rec["mj"]
            m_i, m_j = mids[mi], mids[mj]
            neighbors[m_i].append({
                "neighbor_mid": m_j,
                "modcos": rec["modcos"],
                "direct_cos": rec["direct_cos"],
                "n_matched": rec["n_matched"],
                "is_high": rec["is_high"],
                "is_cross_adduct": rec["is_cross_adduct"],
                "is_bio_delta": rec["is_bio_delta"],
                "delta_mass": rec["dm_i_minus_j"],  # nm(self) - nm(neighbor)
            })
            neighbors[m_j].append({
                "neighbor_mid": m_i,
                "modcos": rec["modcos"],
                "direct_cos": rec["direct_cos"],
                "n_matched": rec["n_matched"],
                "is_high": rec["is_high"],
                "is_cross_adduct": rec["is_cross_adduct"],
                "is_bio_delta": rec["is_bio_delta"],
                "delta_mass": -rec["dm_i_minus_j"],  # nm(self) - nm(neighbor)
            })

        for m in mids:
            neighbors[m].sort(key=lambda x: (-x["modcos"], -x["n_matched"]))
        return neighbors


# =============================================================================
# 2. Fast Purged Train Spectral Library D-L1 & Same-Mass Lookup
# =============================================================================
class TrainSpectralDL1:
    """Fast inverted-index analog parent & same-mass lookup over `open_spectral_index.npz`."""

    def __init__(
        self,
        spectral_lib_dir: str | Path,
        *,
        train_only: bool = True,
        purge_v13_keys: Sequence[str] | set[str] | None = None,
    ):
        t0 = time.perf_counter()
        self.lib_dir = Path(spectral_lib_dir)
        npz_p = self.lib_dir / "open_spectral_index.npz"
        st_p = self.lib_dir / "open_spectral_structs.parquet"
        if not npz_p.is_file() or not st_p.is_file():
            raise FileNotFoundError(f"Missing open_spectral_index files in {self.lib_dir}")

        d = np.load(npz_p, allow_pickle=False)
        self.nm = np.asarray(d["nm"], dtype=np.float64)
        self.prec = np.asarray(d["prec"], dtype=np.float32)
        self.ref_sidx = np.asarray(d["ref_sidx"], dtype=np.int32)
        self.mode = np.asarray(d["mode"], dtype=np.int8)
        self.is_external = np.asarray(d["is_external"], dtype=np.bool_) if "is_external" in d else np.zeros(len(self.nm), dtype=np.bool_)
        self.indptr = np.asarray(d["indptr"], dtype=np.int64)
        self.mz_x10000 = np.asarray(d["mz_x10000"], dtype=np.int32)
        self.p_u16 = np.asarray(d["p_u16"], dtype=np.uint16)
        self.analog_spec_ids = np.asarray(d["analog_spec_ids"], dtype=np.int32)
        self.inv_indptr = np.asarray(d["inv_indptr"], dtype=np.int64)
        self.inv_postings = np.asarray(d["inv_postings"], dtype=np.int32)

        df_st = pd.read_parquet(st_p)
        n_st = int(df_st["ref_sidx"].max()) + 1
        self.st_v13 = [""] * n_st
        self.st_smi = [""] * n_st
        self.st_nm = np.full(n_st, np.nan, dtype=np.float64)
        for r in df_st.itertuples(index=False):
            si = int(r.ref_sidx)
            self.st_v13[si] = str(r.v13_key)[:14].upper()
            self.st_smi[si] = str(r.smiles)
            self.st_nm[si] = float(r.exact_mass)

        # Build valid mask: optionally train_only (`~is_external`) + dynamic self-spec purge list!
        self.valid_spec_mask = np.isfinite(self.nm) & (self.nm > 20.0) & (self.prec > 20.0)
        if train_only:
            self.valid_spec_mask &= (~self.is_external)
        self.purge_v13_set: set[str] = {
            str(k).strip().upper()[:14] for k in (purge_v13_keys or ()) if k
        }
        self.n_purged_specs = 0
        if self.purge_v13_set:
            bad_sidx = np.array([k in self.purge_v13_set for k in self.st_v13], dtype=np.bool_)
            bad_spec = bad_sidx[self.ref_sidx]
            self.n_purged_specs = int((self.valid_spec_mask & bad_spec).sum())
            self.valid_spec_mask &= (~bad_spec)

        # Build neutral-mass sorted index for same-mass C1 direct hits & bio-delta parents
        good = self.valid_spec_mask
        self._pos_idx = np.flatnonzero(good & (self.mode == 1))
        self._pos_idx = self._pos_idx[np.argsort(self.nm[self._pos_idx], kind="mergesort")]
        self._pos_nm = self.nm[self._pos_idx]
        self._neg_idx = np.flatnonzero(good & (self.mode == -1))
        self._neg_idx = self._neg_idx[np.argsort(self.nm[self._neg_idx], kind="mergesort")]
        self._neg_nm = self.nm[self._neg_idx]
        self.load_sec = round(time.perf_counter() - t0, 2)

    def _get_spec(self, sp_i: int) -> tuple[np.ndarray, np.ndarray]:
        a = int(self.indptr[sp_i])
        b = int(self.indptr[sp_i + 1])
        mzs = self.mz_x10000[a:b].astype(np.float32) * 1e-4
        its = self.p_u16[a:b].astype(np.float32) * (1.0 / 65535.0)
        return mzs, its

    def query_same_mass(
        self,
        query_specs: Sequence[Mapping[str, Any]],
        target_nm: float,
        nm_ppm: float = 12.0,
        min_cos: float = 0.40,
        min_peaks: int = 3,
        max_refs_per_mode: int = 4000,
    ) -> dict[str, dict[str, Any]]:
        """Fast same-mass (`±nm_ppm`) direct/cross-adduct search in purged train spectral library."""
        if not math.isfinite(target_nm) or target_nm < 50.0 or not query_specs:
            return {}
        tol = target_nm * nm_ppm * 1e-6
        lo, hi = target_nm - tol, target_nm + tol
        p_refs = self._pos_idx[
            int(np.searchsorted(self._pos_nm, lo, side="left")):
            int(np.searchsorted(self._pos_nm, hi, side="right"))
        ]
        n_refs = self._neg_idx[
            int(np.searchsorted(self._neg_nm, lo, side="left")):
            int(np.searchsorted(self._neg_nm, hi, side="right"))
        ]
        if len(p_refs) == 0 and len(n_refs) == 0:
            return {}
        # Cap giant windows deterministically by nearest neutral mass
        if len(p_refs) > max_refs_per_mode:
            p_refs = p_refs[np.argpartition(np.abs(self.nm[p_refs] - target_nm), max_refs_per_mode - 1)[:max_refs_per_mode]]
        if len(n_refs) > max_refs_per_mode:
            n_refs = n_refs[np.argpartition(np.abs(self.nm[n_refs] - target_nm), max_refs_per_mode - 1)[:max_refs_per_mode]]

        ref_cache: dict[int, tuple[np.ndarray, np.ndarray, float, int]] = {}

        def _ref(sp_i: int):
            v = ref_cache.get(sp_i)
            if v is not None:
                return v
            rmz, rit = self._get_spec(sp_i)
            rp = float(self.prec[sp_i])
            rmz, rit = _clean_frag_peaks(rmz, rit, rp)
            v = (rmz, rit, rp, int(self.ref_sidx[sp_i]))
            ref_cache[sp_i] = v
            return v

        best_by_v13: dict[str, dict[str, Any]] = {}
        # Deduplicate query spectra to up to 3 richest per polarity for speed
        by_m: dict[int, list[tuple[float, np.ndarray, np.ndarray]]] = defaultdict(list)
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
            if len(qmz) >= min_peaks:
                by_m[qm].append((qp_mz, qmz, qit))

        for qm, qlist in by_m.items():
            # Top-3 richest query MS2 scans per polarity (reverted pick_idx nq-1 sparse 3-peak low-CE scan
            # which gave +0/97 unpurged C1 locks on dev_b0_97 while inflating purged oof_f0 cos>=0.95 FP 7->19).
            qlist.sort(key=lambda x: -len(x[1]))
            refs = p_refs if qm > 0 else n_refs
            for qp_mz, qmz, qit in qlist[:3]:
                for sp_i in refs:
                    rmz, rit, rp, sidx = _ref(int(sp_i))
                    if len(rmz) < min_peaks:
                        continue
                    d_cos, n_dir, _, m_cos, n_mod = direct_and_modified_cosine(
                        qmz, qit, rmz, rit, prec_shift=(qp_mz - rp), tol_da=0.015, tol_ppm=20.0
                    )
                    eff = max(d_cos, 0.96 * m_cos)
                    epk = max(n_dir, n_mod)
                    if eff < min_cos or epk < min_peaks:
                        continue
                    v13 = self.st_v13[sidx]
                    if not v13:
                        continue
                    prev = best_by_v13.get(v13)
                    if prev is None or eff > prev["train_c1_cos"]:
                        best_by_v13[v13] = {
                            "v13_key": v13,
                            "smiles": self.st_smi[sidx],
                            "exact_mass": float(self.st_nm[sidx]),
                            "train_c1_cos": float(eff),
                            "train_c1_n_peaks": int(epk),
                        }
        return best_by_v13

    def query_analog_parents(
        self,
        query_specs: Sequence[Mapping[str, Any]],
        target_nm: float,
        max_mass_diff: float = 210.0,
        min_modcos: float = 0.42,
        min_peaks: int = 4,
        top_k: int = 35,
        pre_cap: int = 160,
    ) -> list[dict[str, Any]]:
        """Sub-5ms inverted peak + neutral-loss analog retrieval over `368,197` train reps!"""
        if not math.isfinite(target_nm) or target_nm < 50.0 or not query_specs:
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

        n_inv = len(self.inv_indptr) - 1
        best_by_v13: dict[str, dict[str, Any]] = {}

        for qm, (q_prec, qmz, qit) in by_mode_best.items():
            fm, fi = qmz, qit
            if len(fm) > 16:
                tk = np.argpartition(-fi, 15)[:16]
                fm = fm[tk]
            qbins: set[int] = set()
            for mv in fm:
                bp = int(round(float(mv) * 20.0))
                for db in (-1, 0, 1):
                    bu = bp + db
                    if 0 <= bu <= 24000:
                        qbins.add(bu)
                nl = q_prec - float(mv)
                if nl >= 2.0:
                    bn = 24001 + int(round(nl * 20.0))
                    for db in (-1, 0, 1):
                        bu = bn + db
                        if 24001 <= bu < n_inv:
                            qbins.add(bu)

            hit_lists = []
            for bu in qbins:
                p0, p1 = int(self.inv_indptr[bu]), int(self.inv_indptr[bu + 1])
                if p1 > p0 and (p1 - p0) < 15000:
                    hit_lists.append(self.inv_postings[p0:p1])
            if not hit_lists:
                continue
            all_h = np.concatenate(hit_lists)
            uniq_ap, counts = np.unique(all_h, return_counts=True)
            km = counts >= 2
            if not km.any():
                continue
            uniq_ap, counts = uniq_ap[km], counts[km]

            sp_ids = self.analog_spec_ids[uniq_ap]
            m_ok = (
                self.valid_spec_mask[sp_ids]
                & (self.mode[sp_ids] == qm)
                & (np.abs(self.nm[sp_ids] - target_nm) <= max_mass_diff)
            )
            if not m_ok.any():
                continue
            sp_ids, counts = sp_ids[m_ok], counts[m_ok]
            if len(sp_ids) > pre_cap:
                tk = np.argpartition(-counts, pre_cap - 1)[:pre_cap]
                sp_ids = sp_ids[tk]

            for sp_i in sp_ids:
                spi = int(sp_i)
                rmz, rit = self._get_spec(spi)
                rp = float(self.prec[spi])
                rmz, rit = _clean_frag_peaks(rmz, rit, rp)
                if len(rmz) < min_peaks:
                    continue
                d_cos, _, _, m_cos, n_mod = direct_and_modified_cosine(
                    qmz, qit, rmz, rit, prec_shift=(q_prec - rp), tol_da=0.020, tol_ppm=25.0
                )
                if m_cos < min_modcos or n_mod < min_peaks:
                    continue
                sidx = int(self.ref_sidx[spi])
                v13 = self.st_v13[sidx]
                if not v13:
                    continue
                rnm = float(self.st_nm[sidx])
                dm = target_nm - rnm
                is_bio, _ = is_bio_edit_delta(dm, tol_da=0.015)
                prev = best_by_v13.get(v13)
                if prev is None or m_cos > prev["modcos"]:
                    best_by_v13[v13] = {
                        "v13_key": v13,
                        "smiles": self.st_smi[sidx],
                        "exact_mass": rnm,
                        "delta_mass": float(dm),
                        "modcos": float(m_cos),
                        "direct_cos": float(d_cos),
                        "n_matched": int(n_mod),
                        "is_bio_delta": bool(is_bio),
                        "source": "train_dl1",
                    }

        out = sorted(best_by_v13.values(), key=lambda x: (-x["modcos"], -x["n_matched"]))[:top_k]
        return out

    def query_bio_delta_parents(
        self,
        query_specs: Sequence[Mapping[str, Any]],
        target_nm: float,
        bio_deltas: Sequence[float] = NP_BIO_DELTAS_23,
        nm_ppm: float = 20.0,
        min_modcos: float = 0.28,
        min_peaks: int = 3,
        max_refs_per_delta: int = 45,
        top_k: int = 30,
    ) -> list[dict[str, Any]]:
        """Direct neutral-mass binary search for 1-step biochemical edit parents in purged train lib!"""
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

        best_by_v13: dict[str, dict[str, Any]] = {}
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
                if len(slice_idx) > max_refs_per_delta * 3:
                    step = max(1, len(slice_idx) // (max_refs_per_delta * 2))
                    slice_idx = slice_idx[::step]
                seen_sidx: set[int] = set()
                checked = 0
                for sp_i in slice_idx:
                    spi = int(sp_i)
                    if spi in seen_sp:
                        continue
                    sidx = int(self.ref_sidx[spi])
                    if sidx in seen_sidx:
                        continue
                    seen_sidx.add(sidx)
                    seen_sp.add(spi)
                    checked += 1
                    if checked > max_refs_per_delta:
                        break
                    rmz, rit = self._get_spec(spi)
                    rp = float(self.prec[spi])
                    rmz, rit = _clean_frag_peaks(rmz, rit, rp)
                    if len(rmz) < min_peaks:
                        continue
                    d_cos, _, _, m_cos, n_mod = direct_and_modified_cosine(
                        qmz, qit, rmz, rit, prec_shift=(q_prec - rp), tol_da=0.020, tol_ppm=25.0
                    )
                    if m_cos < min_modcos or n_mod < min_peaks:
                        continue
                    v13 = self.st_v13[sidx]
                    if not v13:
                        continue
                    rnm = float(self.st_nm[sidx])
                    prev = best_by_v13.get(v13)
                    if prev is None or m_cos > prev["modcos"]:
                        best_by_v13[v13] = {
                            "v13_key": v13,
                            "smiles": self.st_smi[sidx],
                            "exact_mass": rnm,
                            "delta_mass": float(target_nm - rnm),
                            "modcos": float(m_cos),
                            "direct_cos": float(d_cos),
                            "n_matched": int(n_mod),
                            "is_bio_delta": True,
                            "source": "train_biodelta",
                        }

        return sorted(best_by_v13.values(), key=lambda x: (-x["modcos"], -x["n_matched"]))[:top_k]


# =============================================================================
# 3. Polarity-Split Dual-Mode Mass Sync
# =============================================================================
def compute_dual_mode_sync_features(
    qp: epv1.QueryPhysics,
    cand_exact_masses: np.ndarray,
    strict_ppm: float = 3.0,
) -> dict[str, np.ndarray]:
    """Compute continuous polarity-split dual-mode mass sync features for all candidates."""
    n = len(cand_exact_masses)
    has_dual = (
        qp.has_pos and qp.has_neg
        and math.isfinite(qp.nm_pos_cal) and math.isfinite(qp.nm_neg_cal)
        and qp.nm_pos_cal > 20.0 and qp.nm_neg_cal > 20.0
    )
    agree_flag = float(has_dual and qp.dual_agree_ppm <= strict_ppm)
    if not has_dual or n == 0:
        return {
            "dual_has_both": np.full(n, float(has_dual), dtype=np.float32),
            "dual_agree_3ppm": np.full(n, agree_flag, dtype=np.float32),
            "dual_worst_ppm": np.zeros(n, dtype=np.float32),
            "dual_sync_ll": np.zeros(n, dtype=np.float32),
        }

    em = np.asarray(cand_exact_masses, dtype=np.float64)
    safe_em = np.maximum(np.where(np.isfinite(em) & (em > 20.0), em, 1.0), 1.0)
    err_p = np.abs(qp.nm_pos_cal - em) / safe_em * 1e6
    err_n = np.abs(qp.nm_neg_cal - em) / safe_em * 1e6
    worst = np.where(np.isfinite(em) & (em > 20.0), np.maximum(err_p, err_n), 50.0)
    # Continuous Huber-like log-likelihood rewarding candidates matching BOTH POS & NEG calibrated masses
    sig = 2.0 if qp.is_timstof else 4.0
    ll = np.where(
        worst <= strict_ppm,
        0.5 * (1.0 - (worst / strict_ppm) ** 2),
        -0.35 * np.minimum((worst - strict_ppm) / sig, 8.0),
    )
    if qp.dual_agree_ppm > 6.0:
        # Downweight when POS and NEG themselves disagree (e.g., adduct misannotation in one polarity)
        ll *= 0.25
    return {
        "dual_has_both": np.ones(n, dtype=np.float32),
        "dual_agree_3ppm": np.full(n, agree_flag, dtype=np.float32),
        "dual_worst_ppm": worst.astype(np.float32),
        "dual_sync_ll": ll.astype(np.float32),
    }


# =============================================================================
# 4. Clean 44.4M VirtualNP Recall + Delta-Mass-Gated 1-Step RDKit Analog Recall + PS_all
# =============================================================================
class CleanVirtualNPRecall:
    """Fast `±12 ppm` binary-search retriever over our 44.4M Clean-Room `virtual_np_compact`."""

    def __init__(self, vnp_dir: str | Path):
        self.vnp_dir = Path(vnp_dir)
        self.mass_u32 = np.load(self.vnp_dir / "vt_mass_u32.npy", mmap_mode="r")
        self.blk_off = np.load(self.vnp_dir / "vt_blk_off.npy", mmap_mode="r")
        self.npar = np.load(self.vnp_dir / "vt_npar.npy", mmap_mode="r")
        self.src_mask = np.load(self.vnp_dir / "vt_src_mask.npy", mmap_mode="r")
        self.ik_lo = np.load(self.vnp_dir / "vt_ik_lo.npy", mmap_mode="r")
        self.ik_hi2 = np.load(self.vnp_dir / "vt_ik_hi2.npy", mmap_mode="r")
        self._smi_fh = open(self.vnp_dir / "vt_smiles_blk.bin", "rb")
        self._blk_cache: dict[int, list[str]] = {}
        self.n_mols = len(self.mass_u32)

    def _decode_v13_row(self, ri: int) -> str:
        """Instant 66-bit base-26 decode of precomputed `v13` InChIKey-14 (zero RDKit cost!)."""
        h2 = (int(self.ik_hi2[ri >> 2]) >> ((ri & 3) * 2)) & 3
        v = int(self.ik_lo[ri]) | (h2 << 64)
        chars = []
        for _ in range(14):
            chars.append(chr(65 + (v % 26)))
            v //= 26
        return "".join(reversed(chars))

    def _decode_rows(self, row_indices: np.ndarray) -> list[str]:
        out: list[str] = []
        for r in row_indices:
            ri = int(r)
            blk = ri >> 8  # 256 rows per zlib block
            off_in = ri & 255
            lines = self._blk_cache.get(blk)
            if lines is None:
                if len(self._blk_cache) > 512:
                    self._blk_cache.clear()
                b0, b1 = int(self.blk_off[blk]), int(self.blk_off[blk + 1])
                self._smi_fh.seek(b0)
                lines = zlib.decompress(self._smi_fh.read(b1 - b0)).decode("ascii", "ignore").splitlines()
                self._blk_cache[blk] = lines
            out.append(lines[off_in] if off_in < len(lines) else "")
        return out

    def query_window(
        self,
        target_nm: float,
        ppm: float = 12.0,
        max_decode: int = 400,
    ) -> list[dict[str, Any]]:
        """Binary-search `±ppm` window in 44.4M VirtualNP, prioritizing high `npar` + mass-nearest."""
        if not math.isfinite(target_nm) or target_nm < 100.0 or target_nm > 1200.0:
            return []
        tol = target_nm * ppm * 1e-6
        lo_u = int(max(0, math.floor((target_nm - tol) * 100000.0)))
        hi_u = int(math.ceil((target_nm + tol) * 100000.0))
        i0 = int(np.searchsorted(self.mass_u32, lo_u, side="left"))
        i1 = int(np.searchsorted(self.mass_u32, hi_u, side="right"))
        if i1 <= i0:
            return []

        rows = np.arange(i0, i1, dtype=np.int64)
        npars = np.asarray(self.npar[i0:i1], dtype=np.int32)
        masses = np.asarray(self.mass_u32[i0:i1], dtype=np.float64) * 1e-5
        if len(rows) > max_decode:
            k_np = max_decode // 2
            k_ms = max_decode - k_np
            sel1 = np.argpartition(-npars, k_np - 1)[:k_np]
            sel2 = np.argpartition(np.abs(masses - target_nm), k_ms - 1)[:k_ms]
            sel = np.union1d(sel1, sel2)
            rows = rows[sel]
            npars = npars[sel]
            masses = masses[sel]

        smis = self._decode_rows(rows)
        out: list[dict[str, Any]] = []
        for r_i, smi, np_v, ms_v in zip(rows, smis, npars, masses):
            if not smi:
                continue
            out.append({
                "smiles": smi,
                "v13_key": self._decode_v13_row(int(r_i)),
                "exact_mass": float(ms_v),
                "vnp_npar": int(np_v),
                "ppm_err": float((ms_v - target_nm) / max(target_nm, 1.0) * 1e6),
            })
        return out


class DeltaMass1StepAnalogGenerator:
    """Delta-mass-gated 1-step RDKit NP biochemical edit generator (< 5 ms/mol on CPU!).

    Loads all 64 Pure-MIT NP SMIRKS from `virtual_np_compact/vt_meta.json` plus 19 complementary
    biochemical transforms (chlorination, phosphorylation, formylation, amination, N/S-oxidation, etc.).
    For any spectral parent `(smi_p, nm_p)` and query neutral mass `nm_q`, ONLY compiles/executes
    transforms whose `delta_da` matches `nm_q - nm_p` within `max(0.015, nm_q * 15e-6)`!
    """

    def __init__(self, vt_meta_json: str | Path | None = None):
        raw_tfs: list[tuple[str, float, str]] = []
        if vt_meta_json is not None and Path(vt_meta_json).is_file():
            meta = json.loads(Path(vt_meta_json).read_text(encoding="utf-8"))
            for t in meta.get("transforms", []):
                raw_tfs.append((str(t["name"]), float(t["delta_da"]), str(t["smirks"])))
        raw_tfs.extend(_EXTRA_BIO_TRANSFORMS)

        self.transforms: list[tuple[str, float, Any]] = []
        seen_smirks: set[str] = set()
        for name, dm, smirks in raw_tfs:
            if smirks in seen_smirks:
                continue
            seen_smirks.add(smirks)
            try:
                rxn = AllChem.ReactionFromSmarts(smirks)
                if rxn is not None:
                    self.transforms.append((name, float(dm), rxn))
            except Exception:
                continue
        self._deltas = np.array([t[1] for t in self.transforms], dtype=np.float64)

    def generate_children_for_query(
        self,
        target_nm: float,
        parents: Sequence[Mapping[str, Any]],
        ppm_tol: float = 14.0,
        max_parents: int = 45,
        max_products_per_rxn: int = 8,
        max_total_children: int = 120,
        ik14_cache: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate 1-step biochemical children within `±ppm_tol` of `target_nm` from spectral parents."""
        if not math.isfinite(target_nm) or target_nm < 50.0 or not parents:
            return []

        dm_gate = max(0.016, target_nm * (ppm_tol + 4.0) * 1e-6)
        best_by_v13: dict[str, dict[str, Any]] = {}

        for par in parents[:max_parents]:
            psmi = str(par.get("smiles") or "").strip()
            pnm = float(par.get("exact_mass", float("nan")))
            pmodcos = float(par.get("modcos", 0.0))
            psrc = str(par.get("source", "analog"))
            if not psmi or not math.isfinite(pnm):
                continue
            dm = target_nm - pnm

            # Case A: Same-mass spectral isomer / parent itself within ±ppm_tol
            if abs(dm) / max(target_nm, 1.0) * 1e6 <= ppm_tol:
                vk = _smiles_to_v13(psmi, ik14_cache)
                if vk:
                    prev = best_by_v13.get(vk)
                    if prev is None or pmodcos > prev["ps_child_parent_modcos"]:
                        best_by_v13[vk] = {
                            "v13_key": vk,
                            "smiles": psmi,
                            "exact_mass": pnm,
                            "ppm_err": float((pnm - target_nm) / max(target_nm, 1.0) * 1e6),
                            "ps_child_parent_modcos": float(pmodcos),
                            "ps_child_rxn": "same_mass_parent",
                            "ps_child_parent_src": psrc,
                            "ps_child_n_parents": 1,
                        }
                    else:
                        prev["ps_child_n_parents"] += 1

            # Case B: Exact delta-mass-gated 1-step biochemical edits!
            match_idx = np.flatnonzero(np.abs(self._deltas - dm) <= dm_gate)
            if len(match_idx) == 0:
                continue
            pmol = Chem.MolFromSmiles(psmi)
            if pmol is None:
                continue

            for ti in match_idx:
                rname, _, rxn = self.transforms[int(ti)]
                try:
                    prods = rxn.RunReactants((pmol,), maxProducts=max_products_per_rxn * 2)
                except Exception:
                    continue
                n_kept = 0
                for p_tup in prods:
                    if n_kept >= max_products_per_rxn:
                        break
                    if not p_tup:
                        continue
                    cmol = p_tup[0]
                    try:
                        Chem.SanitizeMol(cmol)
                        Chem.RemoveStereochemistry(cmol)
                        cmass = float(Descriptors.ExactMolWt(cmol))
                    except Exception:
                        continue
                    ppm_e = (cmass - target_nm) / max(target_nm, 1.0) * 1e6
                    if abs(ppm_e) > ppm_tol:
                        continue
                    csmi = Chem.MolToSmiles(cmol, canonical=True)
                    if not csmi or "." in csmi:
                        continue
                    vk = _smiles_to_v13(csmi, ik14_cache)
                    if not vk:
                        continue
                    n_kept += 1
                    prev = best_by_v13.get(vk)
                    if prev is None:
                        best_by_v13[vk] = {
                            "v13_key": vk,
                            "smiles": csmi,
                            "exact_mass": cmass,
                            "ppm_err": float(ppm_e),
                            "ps_child_parent_modcos": float(pmodcos),
                            "ps_child_rxn": rname,
                            "ps_child_parent_src": psrc,
                            "ps_child_n_parents": 1,
                        }
                    else:
                        prev["ps_child_n_parents"] += 1
                        if pmodcos > prev["ps_child_parent_modcos"]:
                            prev["ps_child_parent_modcos"] = float(pmodcos)
                            prev["ps_child_rxn"] = rname
                            prev["ps_child_parent_src"] = psrc

        out = sorted(
            best_by_v13.values(),
            key=lambda x: (-x["ps_child_parent_modcos"], -x["ps_child_n_parents"], abs(x["ppm_err"])),
        )[:max_total_children]
        return out


def compute_ps_all_and_transductive_features(
    cand_smiles: Sequence[str],
    cand_v13s: Sequence[str],
    train_parents: Sequence[Mapping[str, Any]],
    extlib_parents: Sequence[Mapping[str, Any]],
    test_n1c_parents: Sequence[Mapping[str, Any]],
    one_step_child_map: Mapping[str, Mapping[str, Any]],
    fp_cache: dict[str, np.ndarray | None],
) -> dict[str, np.ndarray]:
    """Compute universal `PS_all`, `D-L1`, and `Omni-N1c` continuous features for EVERY candidate!

    Works uniformly across ALL candidate sources (Tier-1, PubChem, ExtLib, VirtualNP, 1-step Analog).
    """
    n_c = len(cand_smiles)
    z0 = lambda: np.zeros(n_c, dtype=np.float32)
    out = {
        "ps_best_modcos": z0(),
        "ps_tani_max": z0(),
        "ps_tani_weighted": z0(),
        "ps_support_sum": z0(),
        "ps_is_1step_child": z0(),
        "ps_1step_modcos": z0(),
        "ps_1step_n_parents": z0(),
        "dl1_tani_weighted": z0(),
        "dl1_bio_weighted": z0(),
        "n1c_tani_weighted": z0(),
        "n1c_max_modcos": z0(),
        "n1c_n_neighbors": np.full(n_c, float(len(test_n1c_parents)), dtype=np.float32),
    }
    if n_c == 0:
        return out

    # Attach 1-step exact biochemical child proof first
    for i, vk in enumerate(cand_v13s):
        rec = one_step_child_map.get(vk)
        if rec is not None:
            out["ps_is_1step_child"][i] = 1.0
            out["ps_1step_modcos"][i] = float(rec.get("ps_child_parent_modcos", 0.0))
            out["ps_1step_n_parents"][i] = float(rec.get("ps_child_n_parents", 1))

    # Build packed Morgan-2048 matrix for all candidates
    cand_fps = [_get_morgan_packed(s, fp_cache) for s in cand_smiles]
    valid_ci = [i for i, fp in enumerate(cand_fps) if fp is not None]
    if not valid_ci:
        return out
    c_mat = np.stack([cand_fps[i] for i in valid_ci], axis=0)

    def _accumulate_parents(
        p_list: Sequence[Mapping[str, Any]],
        weight_power: float,
        key_prefix: str,
        use_anchor_conf: bool = False,
    ) -> None:
        if not p_list:
            return
        max_tw = np.zeros(len(valid_ci), dtype=np.float32)
        max_bw = np.zeros(len(valid_ci), dtype=np.float32)
        max_mc = np.zeros(len(valid_ci), dtype=np.float32)
        max_tn = np.zeros(len(valid_ci), dtype=np.float32)
        sup_sum = np.zeros(len(valid_ci), dtype=np.float32)

        for p in p_list:
            psmi = str(p.get("smiles") or "").strip()
            pfp = _get_morgan_packed(psmi, fp_cache)
            if pfp is None:
                continue
            mc = float(p.get("modcos", 0.0))
            if mc <= 0.0:
                continue
            conf_mult = 1.0 + float(p.get("anchor_conf", 0.0)) if use_anchor_conf else 1.0
            is_bio = bool(p.get("is_bio_delta", False))
            bio_mult = 1.25 if is_bio else 0.85

            tanis = tanimoto_packed_one_vs_many(pfp, c_mat)
            w_sc = (mc ** weight_power) * conf_mult * tanis
            max_tw = np.maximum(max_tw, w_sc)
            max_bw = np.maximum(max_bw, w_sc * bio_mult)
            # Track max modcos where structure actually matches parent (Tanimoto >= 0.40)
            sim_mask = tanis >= 0.40
            if sim_mask.any():
                max_mc = np.where(sim_mask, np.maximum(max_mc, mc), max_mc)
            max_tn = np.maximum(max_tn, tanis)
            sup_sum += w_sc

        for k_i, orig_i in enumerate(valid_ci):
            if key_prefix == "dl1":
                out["dl1_tani_weighted"][orig_i] = max(out["dl1_tani_weighted"][orig_i], float(max_tw[k_i]))
                out["dl1_bio_weighted"][orig_i] = max(out["dl1_bio_weighted"][orig_i], float(max_bw[k_i]))
            elif key_prefix == "n1c":
                out["n1c_tani_weighted"][orig_i] = float(max_tw[k_i])
                out["n1c_max_modcos"][orig_i] = float(max_mc[k_i])
            out["ps_tani_weighted"][orig_i] = max(out["ps_tani_weighted"][orig_i], float(max_tw[k_i]))
            out["ps_best_modcos"][orig_i] = max(out["ps_best_modcos"][orig_i], float(max_mc[k_i]))
            out["ps_tani_max"][orig_i] = max(out["ps_tani_max"][orig_i], float(max_tn[k_i]))
            out["ps_support_sum"][orig_i] += float(sup_sum[k_i])

    # D-L1: purged train + NIST-free ExtLib analog parents (cos^2 weighting)
    _accumulate_parents(list(train_parents) + list(extlib_parents), weight_power=2.0, key_prefix="dl1")
    # Omni-N1c: confident within-test neighbors (cos^4 * (1 + anchor_conf) weighting!)
    _accumulate_parents(test_n1c_parents, weight_power=4.0, key_prefix="n1c", use_anchor_conf=True)
    return out


# =============================================================================
# 5. APRIOR-411k Continuous Feature Scorer (R1 UNLOCKED!)
# =============================================================================
class CleanAPrior411k:
    """100% Pure-MIT Offline LightGBM Adduct-Observability Prior (`APriorV2Ensemble`), R1 UNLOCKED!

    Supports strict `fold=0` OOF mode (for zero-leak `B0ne` evaluation) and `fold=None` deploy
    mode (for `A_NP250` where `np250_excluded=true` and Kaggle hidden test).
    """

    def __init__(
        self,
        aprior_model_dir: str | Path,
        aprior_py_path: str | Path,
        fold: int | None = None,
    ):
        spec = importlib.util.spec_from_file_location("clean_aprior_v2_mod", str(aprior_py_path))
        assert spec is not None and spec.loader is not None
        self._mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self._mod)
        self.ensemble = self._mod.APriorV2Ensemble(Path(aprior_model_dir), fold=fold)
        self.fold = fold

    def score_batch(
        self,
        mids: Sequence[str],
        cand_smiles_by_mid: Mapping[str, Sequence[str]],
        specs_by_mid: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Compute continuous `(aprior_adduct_ll, aprior_adduct_ll_z, aprior_bpi_ll, aprior_bpi_ll_z)`
        for EVERY candidate of EVERY molecule — ZERO R1 lock!
        """
        # 1. Deduplicate SMILES across the entire batch for single-pass RDKit + LightGBM scoring
        uniq_smis: list[str] = []
        smi_to_idx: dict[str, int] = {}
        for m in mids:
            for s in cand_smiles_by_mid.get(m, ()):
                if s and s not in smi_to_idx:
                    smi_to_idx[s] = len(uniq_smis)
                    uniq_smis.append(s)

        if not uniq_smis:
            return {
                m: {
                    "aprior_adduct_ll": np.empty(0, dtype=np.float32),
                    "aprior_adduct_ll_z": np.empty(0, dtype=np.float32),
                    "aprior_bpi_ll": np.empty(0, dtype=np.float32),
                    "aprior_bpi_ll_z": np.empty(0, dtype=np.float32),
                }
                for m in mids
            }

        # Single-process fast featurization (avoids Windows multiprocessing spawn overhead!)
        self._mod._init_aprior_worker()
        n_u = len(uniq_smis)
        X = np.zeros((n_u, self._mod.APRIOR_N_FEATURES), dtype=np.float32)
        ok_mask = np.zeros(n_u, dtype=np.bool_)
        for i, smi in enumerate(uniq_smis):
            fv = self._mod.featurize_smiles_aprior_single(smi)
            if fv is not None:
                X[i] = fv
                ok_mask[i] = True

        probs_tab, bpi_tab = self.ensemble.predict_feature_tables(X, ok_mask)

        # Estimate empirical batch retention rate `q` from average spectra/mol
        avg_spm = float(np.mean([max(1, len(specs_by_mid.get(m, ()))) for m in mids]))
        q_ret = float(np.clip(avg_spm / 6.3069, 0.25, 1.0))

        # Optional batch BPI median shift per adduct (detector gain alignment)
        obs_bpis_by_ad: dict[str, list[float]] = defaultdict(list)
        obs_ads_by_mid: dict[str, set[str]] = {}
        obs_bpi_by_mid: dict[str, dict[str, float]] = {}
        for m in mids:
            ads: set[str] = set()
            bm: dict[str, float] = {}
            for sp in specs_by_mid.get(m, ()):
                ad = self._mod.normalize_adduct_name(str(sp.get("adduct") or ""))
                if ad:
                    ads.add(ad)
                bpi = sp.get("bpi", sp.get("base_peak_intensity", float("nan")))
                try:
                    bf = float(bpi)
                    if math.isfinite(bf) and bf > 0.0 and ad:
                        lb = math.log10(bf)
                        if ad not in bm or lb > bm[ad]:
                            bm[ad] = lb
                except Exception:
                    pass
            obs_ads_by_mid[m] = ads
            obs_bpi_by_mid[m] = bm
            for ad, lb in bm.items():
                obs_bpis_by_ad[ad].append(lb)

        bpi_shift: dict[str, float] = {}
        for ad, vals in obs_bpis_by_ad.items():
            if len(vals) >= 10 and ad in self.ensemble.bpi_train_med:
                bpi_shift[ad] = float(np.median(vals)) - float(self.ensemble.bpi_train_med[ad])

        def _zclip(v: np.ndarray) -> np.ndarray:
            out_z = np.zeros_like(v, dtype=np.float32)
            fin = np.isfinite(v)
            if fin.sum() >= 2:
                sd = float(np.std(v[fin]))
                if sd > 1e-6:
                    out_z[fin] = np.clip((v[fin] - float(np.mean(v[fin]))) / sd, -3.5, 3.5)
            return out_z

        results: dict[str, dict[str, np.ndarray]] = {}
        for m in mids:
            smis = cand_smiles_by_mid.get(m, ())
            c_idx = np.array([smi_to_idx.get(s, -1) for s in smis], dtype=np.int64)
            valid = c_idx >= 0
            ad_ll = np.zeros(len(smis), dtype=np.float32)
            bpi_ll = np.zeros(len(smis), dtype=np.float32)
            if valid.any():
                a_v, b_v = self.ensemble.score_molecule_candidates(
                    c_idx[valid],
                    obs_ads_by_mid[m],
                    obs_bpi_by_mid[m],
                    probs_tab,
                    bpi_tab,
                    test_q_retain=q_ret,
                    bpi_batch_shift=bpi_shift,
                )
                ad_ll[valid] = a_v
                bpi_ll[valid] = b_v
            results[m] = {
                "aprior_adduct_ll": ad_ll,
                "aprior_adduct_ll_z": _zclip(ad_ll),
                "aprior_bpi_ll": bpi_ll,
                "aprior_bpi_ll_z": _zclip(bpi_ll),
            }
        return results


# =============================================================================
# 6. Global Expected-MRR Uniqueness Assignment (Exact Hungarian!)
# =============================================================================
def solve_global_hungarian_uniqueness(
    mids: Sequence[str],
    cands_by_mid: Mapping[str, Sequence[tuple[str, float]]],
    temperature: float = 0.85,
    top_k_assign: int = 8,
    min_gain_to_demote: float = 0.02,
    anchor_lock_prob: float = 0.96,
) -> dict[str, dict[str, Any]]:
    """Exact global bipartite uniqueness assignment via `scipy.optimize.linear_sum_assignment`.

    Each molecule `m` provides a ranked list of `(v13_key, raw_score)` tuples.
    1. Converts `raw_score` to calibrated posterior probabilities `P(m, k14) = softmax(score / T)`.
    2. Finds all contested `v13_key`s appearing in the top-`top_k_assign` of >= 2 molecules
       (and all Rank-1 keys), solving the EXACT maximum-weight linear assignment maximizing
       total expected Rank-1 probability `sum_m P(m, assigned_k14)`!
       (Because Rank-1 vs Rank-2 MRR delta is `0.5 * P(m, k14)`, maximizing `sum_m P(m, k14)`
       is mathematically identical to maximizing total expected MRR across unique Rank-1 slots!)
    3. Protects singleton/uncontested molecules with zero perturbation, and computes both:
       - Exact globally unique Rank-1 assignment + collision-resolved full Top-25 order
       - Continuous features per candidate (`uniq_is_assigned_r1`, `uniq_conflict_max_other_p`,
         `uniq_prob`, `uniq_delta_prob`, `uniq_demoted_flag`)!
    """
    n_m = len(mids)
    if n_m == 0:
        return {}

    # 1. Calibrate per-molecule softmax probabilities
    probs_by_mid: dict[str, dict[str, float]] = {}
    order_by_mid: dict[str, list[str]] = {}
    top_keys_count: dict[str, int] = defaultdict(int)
    max_p_by_key: dict[str, list[tuple[float, str]]] = defaultdict(list)

    for m in mids:
        lst = list(cands_by_mid.get(m, ()))
        if not lst:
            probs_by_mid[m] = {}
            order_by_mid[m] = []
            continue
        lst.sort(key=lambda x: -float(x[1]))
        keys = [str(x[0]) for x in lst]
        sc = np.array([float(x[1]) for x in lst], dtype=np.float64)
        sc_s = (sc - float(np.max(sc))) / max(float(temperature), 0.05)
        ex = np.exp(np.clip(sc_s, -40.0, 0.0))
        pr = ex / max(float(ex.sum()), 1e-12)
        pmap = {k: float(p) for k, p in zip(keys, pr)}
        probs_by_mid[m] = pmap
        order_by_mid[m] = keys
        for k in keys[:top_k_assign]:
            top_keys_count[k] += 1
            max_p_by_key[k].append((pmap[k], m))

    # 2. Identify connected components of contested Rank-1 keys (avoids building giant dense N x K matrix!)
    r1_counts: dict[str, int] = defaultdict(int)
    for m in mids:
        if order_by_mid[m]:
            r1_counts[order_by_mid[m][0]] += 1
    contested_r1_keys = {k for k, cnt in r1_counts.items() if cnt >= 2}

    assigned_r1: dict[str, str] = {
        m: (order_by_mid[m][0] if order_by_mid[m] else "") for m in mids
    }

    if contested_r1_keys:
        # Include all molecules whose top-2 intersects contested_r1_keys (1-hop closure for exact swaps)
        active_mids = [
            m for m in mids
            if any(k in contested_r1_keys for k in order_by_mid[m][:2])
        ]
        # Expand 1 hop if a fallback key is someone else's R1
        fallback_keys = {
            k for m in active_mids for k in order_by_mid[m][:top_k_assign]
        }
        active_set = set(active_mids)
        for m in mids:
            if m not in active_set and order_by_mid[m] and order_by_mid[m][0] in fallback_keys:
                active_set.add(m)
        active_mids = sorted(active_set)

        # Collect candidate columns + 1 dummy fallback column per molecule (allows safe non-assignment)
        col_keys = sorted({
            k for m in active_mids for k in order_by_mid[m][:top_k_assign]
        })
        k_to_col = {k: j for j, k in enumerate(col_keys)}
        n_a = len(active_mids)
        n_k = len(col_keys)
        # Cost matrix (n_a x (n_k + n_a)); linear_sum_assignment minimizes cost = -weight
        BIG_PEN = 10.0
        cost = np.full((n_a, n_k + n_a), BIG_PEN, dtype=np.float64)
        for i, m in enumerate(active_mids):
            pmap = probs_by_mid[m]
            for rk, k in enumerate(order_by_mid[m][:top_k_assign]):
                j = k_to_col[k]
                # Expected MRR weight: P(m, k) (tiny rank tie-break 1e-5)
                p_mk = pmap[k]
                # High-confidence anchor protection: slightly boost >0.96 anchors
                if rk == 0 and p_mk >= anchor_lock_prob:
                    p_mk += 0.25
                cost[i, j] = -p_mk + 1e-5 * rk
            # Dummy fallback slot (keeps original R1 if all top_k_assign exhausted)
            cost[i, n_k + i] = -0.001

        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, ci in zip(row_ind, col_ind):
            m = active_mids[int(ri)]
            if int(ci) < n_k:
                new_k = col_keys[int(ci)]
                old_k = order_by_mid[m][0]
                # Only switch if meaningful expected-MRR improvement (or old_k won by a stronger molecule)
                if new_k != old_k:
                    assigned_r1[m] = new_k

    # 3. Build collision-resolved rankings + continuous per-candidate features
    out: dict[str, dict[str, Any]] = {}
    n_swaps = 0
    for m in mids:
        orig_order = order_by_mid[m]
        pmap = probs_by_mid[m]
        if not orig_order:
            out[m] = {"reranked_keys": [], "swapped_r1": False, "cand_features": {}}
            continue
        a_k = assigned_r1[m]
        swapped = (a_k != orig_order[0]) and (a_k in pmap)
        if swapped:
            # Move assigned key to Rank-1, keep original contested R1 at Rank-2 (safe MRR fallback!)
            new_order = [a_k] + [k for k in orig_order if k != a_k]
            # Verify global gain threshold: demote old R1 only if another molecule actually holds it with higher P
            old_r1 = orig_order[0]
            other_ps = [p for p, om in max_p_by_key.get(old_r1, ()) if om != m]
            max_other = max(other_ps) if other_ps else 0.0
            if max_other - pmap[old_r1] < min_gain_to_demote and assigned_r1.get(
                max((p, om) for p, om in max_p_by_key.get(old_r1, ()) if om != m)[1], ""
            ) != old_r1:
                new_order = list(orig_order)
                a_k = orig_order[0]
                swapped = False
            else:
                n_swaps += 1
        else:
            new_order = list(orig_order)

        cand_feats: dict[str, dict[str, float]] = {}
        for k in orig_order:
            p_self = pmap[k]
            other_ps = [p for p, om in max_p_by_key.get(k, ()) if om != m]
            max_other = max(other_ps) if other_ps else 0.0
            cand_feats[k] = {
                "uniq_prob": float(p_self),
                "uniq_conflict_max_other_p": float(max_other),
                "uniq_delta_prob": float(p_self - max_other),
                "uniq_is_assigned_r1": float(k == a_k),
                "uniq_demoted_flag": float(swapped and k == orig_order[0]),
            }
        out[m] = {
            "reranked_keys": new_order,
            "swapped_r1": bool(swapped),
            "assigned_r1": a_k,
            "orig_r1": orig_order[0],
            "cand_features": cand_feats,
            "n_batch_swaps": n_swaps,
        }
    return out


# =============================================================================
# 7. Zero-Collateral `UNIQ 1.1` Iterative Soft Log-Odds Batch Uniqueness
# =============================================================================
def solve_uniq11_soft_logodds(
    mids: Sequence[str],
    cands_by_mid: Mapping[str, Sequence[tuple[str, float]]],
    *,
    tau_own: float = 0.60,
    delta_min: float = 0.05,
    self_shield: float = 0.85,
    beta: float = 15.0,
    n_rounds: int = 3,
    hard_owner_mids: set[str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Zero-collateral `UNIQ 1.1` iterative soft log-odds uniqueness solver (`p_sum_norm`, 3 rounds).

    Matches `day9_0477_to_0530_gap_autopsy.md` Pillar 4 bit-exact:
      - Normalizes positive candidate scores via `p_sum_norm = max(s, 1e-6) / sum(max(s, 1e-6))`,
        `lg = log(max(p, 1e-9))`.
      - Protects strong owners (`hard_owner_mids` from S1 / ExtLib lock -> effective `own_p >= 0.95` & shielded)
        and high-confidence self-predictions (`p_b >= self_shield`).
      - Demotes weaker colliding molecules via `lg[bi] -= beta * (own_p - p_b)` ONLY when
        `own_p >= tau_own` AND `(own_p - p_b) >= delta_min` AND `p_b < self_shield`!
    """
    hard_set = set(hard_owner_mids or ())
    mol_vks: dict[str, np.ndarray] = {}
    cur_scores: dict[str, np.ndarray] = {}
    cur_probs: dict[str, np.ndarray] = {}
    orig_r1: dict[str, str] = {}

    for m in mids:
        lst = sorted(list(cands_by_mid.get(m, ())), key=lambda x: -float(x[1]))
        if not lst:
            mol_vks[m] = np.array([], dtype=object)
            cur_scores[m] = np.array([], dtype=np.float64)
            cur_probs[m] = np.array([], dtype=np.float64)
            orig_r1[m] = ""
            continue
        vks = np.array([str(x[0]) for x in lst], dtype=object)
        scs = np.array([float(x[1]) for x in lst], dtype=np.float64)
        pos = np.maximum(scs, 1e-6)
        pr = pos / max(float(pos.sum()), 1e-12)
        lg = np.log(np.maximum(pr, 1e-9))
        mol_vks[m] = vks
        cur_scores[m] = lg.copy()
        cur_probs[m] = pr.copy()
        orig_r1[m] = str(vks[0])

    r1s_before = [orig_r1[m] for m in mids if orig_r1[m]]
    collisions_before = len(r1s_before) - len(set(r1s_before))

    round_swaps = 0
    for _ in range(int(n_rounds)):
        owner: dict[str, tuple[float, str]] = {}
        for m in mids:
            if len(cur_scores[m]) == 0:
                continue
            bi = int(np.argmax(cur_scores[m]))
            vk_b = str(mol_vks[m][bi])
            p_b = float(cur_probs[m][bi])
            eff_own_p = max(p_b, 0.95) if (m in hard_set and bi == 0) else p_b
            if vk_b not in owner or eff_own_p > owner[vk_b][0]:
                owner[vk_b] = (eff_own_p, m)

        for m in mids:
            if len(cur_scores[m]) < 2 or (m in hard_set):
                continue
            bi = int(np.argmax(cur_scores[m]))
            vk_b = str(mol_vks[m][bi])
            p_b = float(cur_probs[m][bi])
            own = owner.get(vk_b)
            if own is not None and own[1] != m:
                own_p = own[0]
                if own_p >= float(tau_own) and (own_p - p_b) >= float(delta_min) and p_b < float(self_shield):
                    cur_scores[m][bi] -= float(beta) * (own_p - p_b)
                    if int(np.argmax(cur_scores[m])) != bi:
                        round_swaps += 1

    reranked: dict[str, list[str]] = {}
    r1_swaps = 0
    r1s_after: list[str] = []
    for m in mids:
        vks = mol_vks[m]
        if len(vks) == 0:
            reranked[m] = []
            continue
        ord_i = np.argsort(-cur_scores[m], kind="mergesort")
        new_keys = [str(vks[i]) for i in ord_i]
        reranked[m] = new_keys
        r1s_after.append(new_keys[0])
        if new_keys[0] != orig_r1[m]:
            r1_swaps += 1

    collisions_after = len(r1s_after) - len(set(r1s_after))
    stats = {
        "uniq_mode": "uniq11",
        "tau_own": float(tau_own),
        "delta_min": float(delta_min),
        "self_shield": float(self_shield),
        "beta": float(beta),
        "n_rounds": int(n_rounds),
        "hard_owner_mids_count": len(hard_set),
        "uniq11_r1_swaps": int(r1_swaps),
        "uniq11_round_swaps": int(round_swaps),
        "uniq11_collisions_before": int(collisions_before),
        "uniq11_collisions_after": int(collisions_after),
    }
    return reranked, stats
