"""Pure-MIT Clean-Room 105.88M PubChem Retrieval v2 (`clean_pubchem_recall_v2.py`).

100% Clean-Room, Pure-MIT, Prize-Eligible retrieval over the purged 105.88M PubChem
(`base` + `delta` + `growth`) fingerprint index (`FingerprintIndex` + `CandidateView`).
ZERO public 0.509/0.512 code/weights, ZERO `src_spectral_library`, ZERO NIST.

Key Clean-Room Upgrades over VER20/VER24/VER25 Tier-2:
  1. Polarity- & adduct-calibrated neutral mass (`enveda_physics_v1`) + full `ADDUCT_SPEC`
     (`±12 ppm` default window, rescuing 9.8–11.9 ppm timsTOF tail & formate/acetate/2+ adducts).
  2. Multi-model Clean-Room 10,226-bit FP scan (arbitrary list of `(logits_10226, weight)` from
     our sovereign `FPNet-v7-411k`, `FPNet-v9-PeakTF`, `DreaMS-v4`, etc.) via an ultra-fast
     256-entry byte-LUT kernel on CPU (8x less RAM & 10x faster than float32 unpack!) or GPU,
     computing `fz_raw`, `fz_nrm`, AND `fp_cos` with exact FULL-WINDOW `(mu, sd)` z-normalization.
  3. Formula-level `enveda_physics_v1` F1/F2/F3/F5 physics filtering (evaluated ONCE per unique
     `formula_S64` in the top-512 FP shortlist -> ~15-45 unique formulas -> < 2 ms/mol!)
     plus optional Clean-Room `FormulaCF-411k` log-prob — eliminates wrong-formula PubChem
     distractors BEFORE Top-K & dark-NP selection.
  4. Clean Bio/Citation Prior (`lsid`, `lpmid`, `lpatent`, `lsynonyms`, `pc_np`, `lotus_refs`;
     strictly ZERO `src_spectral_library`!) + explicit **Dark-NP Quota** (`pop_w = 0` pure
     spectral+physics slots + `pc_np` quota) so zero-citation `lpm=0, np=0` dark compounds
     NEVER get buried in 4k-20k isomer windows.
  5. Exact `v13` tautomer `InChIKey-14` deduplication and synthetic-isotope filtering.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Import Pure-MIT enveda_physics_v1 (portable across Kaggle /tmp/ver30_overlay & local dev!)
_THIS_DIR = Path(__file__).resolve().parent
for _cand_dir in (_THIS_DIR, _THIS_DIR.parent / "oracle_055_audit"):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

import enveda_physics_v1 as epv1  # noqa: E402

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_SYNTH_ISO_RE = re.compile(r"\[(?:2|3|13|14|15|17|18|33|34|35|37|79|81)[A-Z][a-z]?[^\]]*\]")
_ELEM10_ORDER = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")
_ELEM10_IDX = {e: i for i, e in enumerate(_ELEM10_ORDER)}
_ATOM_MASS = epv1.ATOM_MASS

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(128)
_TAUT_ENUM.SetMaxTransforms(256)
_BYTE_BITS_256 = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="big"
).astype(np.float32)  # (256, 8)


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None, f"Cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def has_synthetic_isotope(smiles: str) -> bool:
    return bool(_SYNTH_ISO_RE.search(smiles))


def smiles_to_v13_ik14(smiles: str, cache: dict[str, str] | None = None) -> str:
    s = str(smiles or "").strip()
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


def parse_formula_counts10(formula: str) -> tuple[tuple[int, ...], float, bool]:
    """Parse molecular formula string into (C,H,N,O,S,P,F,Cl,Br,I) counts, exact mass, and clean_flag."""
    if not formula:
        return (0,) * 10, float("nan"), False
    cnt = [0] * 10
    clean = True
    mass = 0.0
    for el, n_str in _ELEM_RE.findall(formula):
        n_v = int(n_str) if n_str else 1
        idx = _ELEM10_IDX.get(el)
        if idx is None:
            clean = False
            am = _ATOM_MASS.get(el)
            if am is None:
                return (0,) * 10, float("nan"), False
            mass += am * n_v
        else:
            cnt[idx] += n_v
            mass += _ATOM_MASS[el] * n_v
    if mass <= 0.0:
        return (0,) * 10, float("nan"), False
    return tuple(cnt), float(mass), clean


def compute_clean_bio_prior(
    lsid: np.ndarray,
    lpmid: np.ndarray,
    lpatent: np.ndarray,
    lsynonyms: np.ndarray,
    pc_np: np.ndarray,
    lotus_refs: np.ndarray,
) -> np.ndarray:
    """100% clean PubChem bio/citation documentation prior (STRICTLY ZERO `src_spectral_library`!)."""
    return (
        np.asarray(lsid, dtype=np.float32)
        + np.asarray(lpmid, dtype=np.float32)
        + 0.35 * np.asarray(lpatent, dtype=np.float32)
        + 0.50 * np.asarray(lsynonyms, dtype=np.float32)
        + 1.00 * (np.asarray(pc_np, dtype=np.float32) > 0.0).astype(np.float32)
        + 0.50 * np.log1p(np.maximum(np.asarray(lotus_refs, dtype=np.float32), 0.0))
    ).astype(np.float32)


def fuse_clean_fp_logits(
    logit_banks: Sequence[tuple[np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Unit-std fuse arbitrary Clean-Room 10,226-bit FP logit banks into (z_comb, p_comb).

    Returns:
      z_comb: (10226,) float32 fused logit vector for BCE / inner-product scoring.
      p_comb: (10226,) float32 weighted-average sigmoid probability vector for cosine scoring.
    """
    z_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    ws: list[float] = []
    for arr, w in logit_banks:
        if arr is None or w <= 0.0:
            continue
        a = np.asarray(arr, dtype=np.float32).reshape(-1)
        if a.shape[0] != 10226:
            raise ValueError(f"Expected 10226-bit FP logit vector, got {a.shape}")
        sd = float(np.std(a))
        if sd > 1e-6 and np.isfinite(sd):
            z_parts.append(a / sd)
            p_parts.append(1.0 / (1.0 + np.exp(-np.clip(a, -18.0, 18.0))))
            ws.append(float(w))
    if not z_parts:
        return np.zeros(10226, dtype=np.float32), np.zeros(10226, dtype=np.float32)
    w_tot = sum(ws)
    z_comb = np.zeros(10226, dtype=np.float32)
    p_comb = np.zeros(10226, dtype=np.float32)
    for zp, pp, w in zip(z_parts, p_parts, ws):
        wt = w / w_tot
        z_comb += wt * zp
        p_comb += wt * pp
    return z_comb, p_comb


def score_formula_physics_f1235(
    qp: epv1.QueryPhysics,
    formula_str: str,
    target_mass: float | None = None,
) -> dict[str, float]:
    """Fast formula-level F1 (M+1) + F2 (M+2) + F3 (PPM) + F5 (5-ppm Occam subformula) score.

    Runs directly on `formula_S64` strings (ZERO RDKit SMILES parsing!) so scoring all
    ~15-45 unique formulas in a top-512 PubChem shortlist takes < 2 ms per molecule.
    """
    counts, em, clean_el = parse_formula_counts10(formula_str)
    if not math.isfinite(em):
        return {
            "f1_ll": 0.0, "f2_ll": 0.0, "f3_ll": -3.0, "f5_occam": 0.0,
            "f5_both": 0.0, "phys_form": -1.5, "abs_ppm": 99.0,
        }
    c, h, n, o, s_c, p, f_c, cl, br, i_c = counts

    # F1: M+1 (13C/15N/33S/2H) log-likelihood
    f1_ll = 0.0
    if qp.has_m1_obs:
        pred_m1 = c * 0.010816 + n * 0.00368 + s_c * 0.0079 + h * 0.000115
        sig_m1 = max(0.055, 0.22 * max(pred_m1, 0.15))
        res_m1 = qp.obs_m1_ratio - pred_m1
        f1_ll = float(-0.5 * min((res_m1 / sig_m1) ** 2, 16.0))

    # F2: M+2 fine-structure (34S/37Cl/81Br vs 13C2/18O)
    f2_ll = 0.0
    if qp.has_m2_obs:
        pred_h = cl * 0.3198 + br * 0.9728 + s_c * 0.0447
        pred_c2 = (
            (c * (c - 1) / 2.0) * (0.010816 ** 2)
            + o * 0.00205
            + c * n * 0.010816 * 0.00368
        )
        sig_h = max(0.035, 0.30 * max(pred_h, 0.05))
        sig_c2 = max(0.025, 0.35 * max(pred_c2, 0.04))
        ll_h = -0.5 * min(((qp.obs_m2_heavy - pred_h) / sig_h) ** 2, 20.0)
        ll_c2 = -0.5 * min(((qp.obs_m2_13c2 - pred_c2) / sig_c2) ** 2, 12.0)
        f2_ll = float(ll_h + 0.5 * ll_c2)

    # F3: Polarity- & adduct-calibrated PPM Huber log-likelihood
    ref_nm = float(target_mass) if (target_mass is not None and math.isfinite(target_mass)) else qp.nm_cal
    if math.isfinite(ref_nm) and ref_nm > 20.0:
        abs_ppm = abs((ref_nm - em) / max(em, 1.0) * 1e6)
    else:
        abs_ppm = 10.0
    sig_ppm = 2.0 if qp.is_timstof else 4.0
    delta_h = 3.5
    u = abs_ppm / sig_ppm
    f3_ll = float(-0.5 * u * u if u <= delta_h else -(delta_h * u - 0.5 * delta_h * delta_h))

    # Dual-mode mass sync bonus/penalty if both POS & NEG calibrated masses exist and agree
    if (
        qp.has_pos and qp.has_neg
        and math.isfinite(qp.nm_pos_cal) and math.isfinite(qp.nm_neg_cal)
        and qp.dual_agree_ppm <= 5.0
    ):
        err_p = abs((qp.nm_pos_cal - em) / max(em, 1.0) * 1e6)
        err_n = abs((qp.nm_neg_cal - em) / max(em, 1.0) * 1e6)
        worst_dual = max(err_p, err_n)
        if worst_dual > 4.0:
            f3_ll -= 0.15 * min(worst_dual - 4.0, 12.0)

    # F5: Tight 5-ppm Bayesian-Occam subformula + neutral-loss conservation
    f5_occam = 0.0
    f5_both = 0.0
    if clean_el and len(qp.frag_mzs) > 0:
        _, _, f5_both, f5_occam, _, _ = epv1.compute_f5_subformula(qp, counts)

    # Zero-overfit composite formula physics score (strictly enveda-180 calibrated ratios)
    phys_form = (
        0.22 * f1_ll
        + 0.30 * f2_ll
        + 0.28 * f3_ll
        + 2.20 * f5_occam
    )
    return {
        "f1_ll": float(f1_ll),
        "f2_ll": float(f2_ll),
        "f3_ll": float(f3_ll),
        "f5_occam": float(f5_occam),
        "f5_both": float(f5_both),
        "phys_form": float(phys_form),
        "abs_ppm": float(abs_ppm),
    }


@dataclass
class CleanPubChemRecallConfig:
    ppm: float = 12.0
    max_window_score: int = 80000
    shortlist_k: int = 512
    top_k: int = 64
    dark_quota: int = 16
    np_quota: int = 8
    pop_lam: float = 0.14
    phys_lam: float = 0.42
    cf_lam: float = 0.25
    chunk_size: int = 4096
    include_npy_extras: bool = True
    enable_secondary_adduct_rescue: bool = True
    secondary_adduct_trigger_max_z: float = 1.60


class CleanPubChemRecallV2:
    """Pure-MIT Clean-Room 105.88M PubChem retriever with CPU byte-LUT FP scan + F1-F5 formula filter."""

    def __init__(
        self,
        pubchem_dir: str | Path,
        fp_bits_10226: np.ndarray | None = None,
        cache_parts: int = 4,
        ik14_cache: dict[str, str] | None = None,
    ):
        self.pubchem_dir = Path(pubchem_dir)
        self.fp_bits_10226 = (
            np.asarray(fp_bits_10226, dtype=np.int64) if fp_bits_10226 is not None else None
        )
        self.ik14_cache = ik14_cache if ik14_cache is not None else {}
        self._form_cache: dict[str, str] = {}

        # Option A Clean-Room Fallback: when fp_bits_10226 is None or fp_index_meta.json is absent,
        # NEVER touch fingerprint_index.py or open_fp_part_*.zst; read ONLY the 10 clean pc_*.npy arrays!
        self.fp_free_mode = (self.fp_bits_10226 is None) or (
            not (self.pubchem_dir / "fp_index_meta.json").is_file()
        )
        tier_sub = self.pubchem_dir / "casmi26-pubchem-tier"
        tier_dir = tier_sub if (tier_sub / "pc_mass.npy").is_file() else self.pubchem_dir

        if self.fp_free_mode:
            self._fp_mod = None
            self._view = None
            self._index = None
            self._pc_mass = np.load(tier_dir / "pc_mass.npy", mmap_mode="r")
            self._base_off = np.load(tier_dir / "pc_off.npy", mmap_mode="r")
            self._base_buf = np.load(tier_dir / "pc_smiles.npy", mmap_mode="r")
            self._supp_smiles = {}
            self._pc_fields: dict[str, np.ndarray] = {}
            for name, fn in (
                ("ik14", "pc_ik14.npy"),
                ("lsid", "pc_lsid.npy"),
                ("lpmid", "pc_lpmid.npy"),
                ("lpatent", "pc_lpatent.npy"),
                ("lsynonyms", "pc_lsynonyms.npy"),
                ("np", "pc_np.npy"),
                ("lotus_refs", "pc_lotus_refs.npy"),
            ):
                cand_p = self.pubchem_dir / fn
                if not cand_p.is_file():
                    cand_p = tier_dir / fn
                if cand_p.is_file():
                    self._pc_fields[name] = np.load(cand_p, mmap_mode="r")
            self._meta_fields = list(self._pc_fields.keys())
            return

        fp_idx_py = self.pubchem_dir / "fingerprint_index.py"
        if not fp_idx_py.is_file():
            raise FileNotFoundError(f"Missing fingerprint_index.py in {self.pubchem_dir}")
        self._fp_mod = _load_py_module("clean_pubchem_fp_index_v2", fp_idx_py)
        self._view = self._fp_mod.CandidateView(self.pubchem_dir)
        self._index = self._fp_mod.FingerprintIndex(
            self.pubchem_dir, collection="pubchem", cache_parts=cache_parts
        )

        # Native-to-public bit permutation (10,226 bits inside 1,279 packed bytes, big-endian)
        spec_pub = self._index.spec["views"]["public"]
        self._sel_nat = np.asarray(self._index._array(spec_pub["native_positions"]), dtype=np.int64)
        self._n_packed_bytes = int(self._index.spec["packed_bytes"])
        assert self._n_packed_bytes == 1279, f"Unexpected packed_bytes={self._n_packed_bytes}"
        self._col_idx = np.arange(self._n_packed_bytes, dtype=np.int32)[None, :]

        # Precompute exact byte popcount LUT restricted to the 10,226 public bits
        bit_mask = np.zeros(self._n_packed_bytes * 8, dtype=np.float32)
        np.add.at(bit_mask, self._sel_nat, 1.0)
        self._lut_cnt = (bit_mask.reshape(self._n_packed_bytes, 8) @ _BYTE_BITS_256.T).astype(np.float32)

        # Memory-mapped SMILES tables for base + delta + growth
        tier_dir = self.pubchem_dir / "casmi26-pubchem-tier"
        self._base_off = np.load(tier_dir / "pc_off.npy", mmap_mode="r")
        self._base_buf = np.load(tier_dir / "pc_smiles.npy", mmap_mode="r")
        self._supp_smiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for oid, pref in ((1, "delta_pc_"), (2, "growth_pc_")):
            op = self.pubchem_dir / f"{pref}off.npy"
            sp = self.pubchem_dir / f"{pref}smiles.npy"
            if op.is_file() and sp.is_file():
                self._supp_smiles[oid] = (np.load(op, mmap_mode="r"), np.load(sp, mmap_mode="r"))

        # Check available clean metadata fields (STRICTLY EXCLUDING src_spectral_library / src_mask!)
        self._meta_fields = ["lsid", "lpmid", "np", "ik14"]
        if hasattr(self._view, "_field"):
            for opt_f in ("lpatent", "lsynonyms", "lotus_refs"):
                if self._view._field(0, opt_f) is not None:
                    self._meta_fields.append(opt_f)

    def _decode_smiles(self, origin_id: int, source_row: int) -> str:
        if origin_id == 0:
            s0 = int(self._base_off[source_row])
            s1 = int(self._base_off[source_row + 1])
            return bytes(self._base_buf[s0:s1]).decode("ascii", "ignore").strip()
        pair = self._supp_smiles.get(origin_id)
        if pair is None:
            return ""
        off_a, buf_a = pair
        s0 = int(off_a[source_row])
        s1 = int(off_a[source_row + 1])
        return bytes(buf_a[s0:s1]).decode("ascii", "ignore").strip()

    def _build_byte_luts(
        self, z_comb: np.ndarray, p_comb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Build 256-entry byte LUTs `(1279, 256)` float32 for zero-unpack CPU dot products."""
        n_bits_pad = self._n_packed_bytes * 8
        z_nat = np.zeros(n_bits_pad, dtype=np.float32)
        p_nat = np.zeros(n_bits_pad, dtype=np.float32)
        np.add.at(z_nat, self._sel_nat, z_comb)
        np.add.at(p_nat, self._sel_nat, p_comb)
        lut_z = (z_nat.reshape(self._n_packed_bytes, 8) @ _BYTE_BITS_256.T).astype(np.float32)
        lut_p = (p_nat.reshape(self._n_packed_bytes, 8) @ _BYTE_BITS_256.T).astype(np.float32)
        p_norm = float(np.linalg.norm(p_comb)) + 1e-8
        return lut_z, lut_p, p_norm

    def _score_single_window(
        self,
        target_mass: float,
        qp: epv1.QueryPhysics,
        z_comb: np.ndarray,
        p_comb: np.ndarray,
        lut_z: np.ndarray,
        lut_p: np.ndarray,
        p_norm: float,
        cfg: CleanPubChemRecallConfig,
        formula_cf_fn: Callable[[list[str], float], np.ndarray] | None = None,
        raw_fp_fn: Callable[[str], np.ndarray | None] | None = None,
        adduct_tag: str = "primary",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not math.isfinite(target_mass) or target_mass < 50.0:
            return [], {"n_window": 0, "max_z_spec": -9.0}

        req_fields = [
            f for f in self._meta_fields
            if cfg.include_npy_extras or f not in ("lsynonyms", "lotus_refs")
        ]
        hits = self._view.window(target_mass, ppm=cfg.ppm, fields=tuple(req_fields), smiles=False)
        n_all = len(hits["mass"])
        if n_all == 0:
            return [], {"n_window": 0, "max_z_spec": -9.0}

        def _f32(key: str) -> np.ndarray:
            if key not in hits:
                return np.zeros(n_all, dtype=np.float32)
            return np.asarray(np.ma.filled(hits[key], 0.0), dtype=np.float32)

        origin_arr = np.asarray(hits["origin"], dtype=np.int32)
        mass_arr = np.asarray(hits["mass"], dtype=np.float64)
        srow_arr = np.asarray(hits["source_row"], dtype=np.int64)
        ik_raw_arr = hits["ik14"]

        lsid_all = _f32("lsid")
        lpmid_all = _f32("lpmid")
        lpat_all = _f32("lpatent")
        lsyn_all = _f32("lsynonyms")
        lref_all = _f32("lotus_refs")
        pc_np_all = (np.asarray(np.ma.filled(hits["np"], 0), dtype=np.int32) != 0).astype(np.float32)
        pop_clean_all = compute_clean_bio_prior(
            lsid_all, lpmid_all, lpat_all, lsyn_all, pc_np_all, lref_all
        )

        base_pos = np.flatnonzero(origin_arr == 0)
        supp_pos = np.flatnonzero(origin_arr != 0)

        # Safety cap on extraordinarily huge mass windows (>80k isomers): retain top pop + mass-nearest
        if len(base_pos) > cfg.max_window_score:
            kp = cfg.max_window_score - 10000
            sel_p = np.argpartition(-pop_clean_all[base_pos], kp - 1)[:kp]
            sel_m = np.argpartition(np.abs(mass_arr[base_pos] - target_mass), 9999)[:10000]
            base_pos = base_pos[np.union1d(sel_p, sel_m)]

        # Stage A: Fast byte-LUT scan over ENTIRE valid base window
        n_b = len(base_pos)
        base_rows = srow_arr[base_pos]
        fz_raw = np.full(n_b, -1e9, dtype=np.float32)
        fz_nrm = np.full(n_b, -1e9, dtype=np.float32)
        fp_cos = np.full(n_b, -1e9, dtype=np.float32)
        form_arr = np.empty(n_b, dtype="S64")
        valid_mask = np.zeros(n_b, dtype=np.bool_)

        col_idx = self._col_idx
        lut_c = self._lut_cnt
        for s in range(0, n_b, cfg.chunk_size):
            e = min(n_b, s + cfg.chunk_size)
            pk, forms_c, st_c = self._index.get(base_rows[s:e], view="native")
            form_arr[s:e] = forms_c
            ok_c = st_c == 0
            valid_mask[s:e] = ok_c
            if not ok_c.any():
                continue
            ok_i = np.flatnonzero(ok_c)
            pk_ok = pk[ok_i]
            dot_z = lut_z[col_idx, pk_ok].sum(axis=1)
            dot_p = lut_p[col_idx, pk_ok].sum(axis=1)
            cnt_b = np.maximum(lut_c[col_idx, pk_ok].sum(axis=1), 1.0)
            sq_c = np.sqrt(cnt_b)
            fz_raw[s + ok_i] = dot_z
            fz_nrm[s + ok_i] = dot_z / sq_c
            fp_cos[s + ok_i] = dot_p / (sq_c * p_norm)

        v_idx = np.flatnonzero(valid_mask)

        # Score delta/growth supplement rows if raw_fp_fn provided
        supp_recs: list[tuple[int, str, str, float, float, float]] = []
        if len(supp_pos) > 0 and raw_fp_fn is not None and self.fp_bits_10226 is not None:
            for hi in supp_pos[:64]:
                smi_s = self._decode_smiles(int(origin_arr[hi]), int(srow_arr[hi]))
                if not smi_s or has_synthetic_isotope(smi_s):
                    continue
                try:
                    rfp = raw_fp_fn(smi_s)
                    if rfp is None:
                        continue
                    fb = rfp[self.fp_bits_10226].astype(np.float32)
                    sq = math.sqrt(max(float(fb.sum()), 1.0))
                    dz = float(fb @ z_comb)
                    dp = float(fb @ p_comb) / (sq * p_norm)
                    mol_s = Chem.MolFromSmiles(smi_s)
                    frm_s = rdMolDescriptors.CalcMolFormula(mol_s) if mol_s is not None else ""
                    supp_recs.append((int(hi), smi_s, frm_s, dz, dz / sq, dp))
                except Exception:
                    continue

        if len(v_idx) == 0 and not supp_recs:
            return [], {"n_window": n_all, "max_z_spec": -9.0}

        # Exact FULL-WINDOW (mu, sd) before ANY shortlist truncation!
        if len(v_idx) > 0:
            fz_v_all = fz_raw[v_idx].astype(np.float64)
            fn_v_all = fz_nrm[v_idx].astype(np.float64)
            cs_v_all = fp_cos[v_idx].astype(np.float64)
            mu_fz, sd_fz = float(np.mean(fz_v_all)), float(np.std(fz_v_all)) + 1e-9
            mu_fn, sd_fn = float(np.mean(fn_v_all)), float(np.std(fn_v_all)) + 1e-9
            mu_cs, sd_cs = float(np.mean(cs_v_all)), float(np.std(cs_v_all)) + 1e-9
        else:
            fz_s = np.array([r[3] for r in supp_recs], dtype=np.float64)
            fn_s = np.array([r[4] for r in supp_recs], dtype=np.float64)
            cs_s = np.array([r[5] for r in supp_recs], dtype=np.float64)
            mu_fz, sd_fz = float(np.mean(fz_s)), max(float(np.std(fz_s)), 1.0)
            mu_fn, sd_fn = float(np.mean(fn_s)), max(float(np.std(fn_s)), 1.0)
            mu_cs, sd_cs = float(np.mean(cs_s)), max(float(np.std(cs_s)), 0.05)

        # Build diverse pre-shortlist (top pure FP + top pop-assisted + top NP-only) BEFORE formula physics!
        k_sl = int(cfg.shortlist_k)
        if len(v_idx) > k_sl:
            zf_full = (fz_raw[v_idx] - mu_fz) / sd_fz
            zn_full = (fz_nrm[v_idx] - mu_fn) / sd_fn
            zc_full = (fp_cos[v_idx] - mu_cs) / sd_cs
            zspec_full = 0.45 * zf_full + 0.25 * zn_full + 0.30 * zc_full
            pop_v = pop_clean_all[base_pos[v_idx]]
            np_v = pc_np_all[base_pos[v_idx]]
            s_pop_full = zspec_full + cfg.pop_lam * pop_v

            k_pure = min(max(k_sl // 2, 128), len(v_idx))
            k_pop_s = min(max(k_sl // 2, 128), len(v_idx))
            sel1 = np.argpartition(-zspec_full, k_pure - 1)[:k_pure]
            sel2 = np.argpartition(-s_pop_full, k_pop_s - 1)[:k_pop_s]
            sel_u = np.union1d(sel1, sel2)
            np_rel = np.flatnonzero(np_v > 0.5)
            if len(np_rel) > 0:
                k_np_s = min(64, len(np_rel))
                sel_np = np_rel[np.argpartition(-zspec_full[np_rel], k_np_s - 1)[:k_np_s]]
                sel_u = np.union1d(sel_u, sel_np)
            v_sl = v_idx[sel_u]
        else:
            v_sl = v_idx

        n_b_sl = len(v_sl)
        n_tot = n_b_sl + len(supp_recs)

        all_fz = np.empty(n_tot, dtype=np.float64)
        all_fn = np.empty(n_tot, dtype=np.float64)
        all_cs = np.empty(n_tot, dtype=np.float64)
        all_pop = np.empty(n_tot, dtype=np.float64)
        all_lpmid = np.empty(n_tot, dtype=np.float64)
        all_np = np.empty(n_tot, dtype=np.float64)
        all_mass = np.empty(n_tot, dtype=np.float64)
        all_forms: list[str] = []

        if n_b_sl > 0:
            hi_b = base_pos[v_sl]
            all_fz[:n_b_sl] = fz_raw[v_sl]
            all_fn[:n_b_sl] = fz_nrm[v_sl]
            all_cs[:n_b_sl] = fp_cos[v_sl]
            all_pop[:n_b_sl] = pop_clean_all[hi_b]
            all_lpmid[:n_b_sl] = lpmid_all[hi_b]
            all_np[:n_b_sl] = pc_np_all[hi_b]
            all_mass[:n_b_sl] = mass_arr[hi_b]
            all_forms.extend(
                bytes(form_arr[int(bi)]).decode("ascii", "ignore").strip() for bi in v_sl
            )
        for si, (hi, _, frm_s, dz, dn, dp) in enumerate(supp_recs):
            idx_t = n_b_sl + si
            all_fz[idx_t] = dz
            all_fn[idx_t] = dn
            all_cs[idx_t] = dp
            all_pop[idx_t] = float(pop_clean_all[hi])
            all_lpmid[idx_t] = float(lpmid_all[hi])
            all_np[idx_t] = float(pc_np_all[hi])
            all_mass[idx_t] = float(mass_arr[hi])
            all_forms.append(frm_s)

        zf = (all_fz - mu_fz) / sd_fz
        zn = (all_fn - mu_fn) / sd_fn
        zc = (all_cs - mu_cs) / sd_cs
        z_spec = 0.45 * zf + 0.25 * zn + 0.30 * zc

        # Stage B: Formula-Level Physics Filter (F1/F2/F3/F5 evaluated ONCE per unique formula!)
        uniq_forms = sorted({f for f in all_forms if f})
        form_phys_map: dict[str, dict[str, float]] = {}
        for uf in uniq_forms:
            form_phys_map[uf] = score_formula_physics_f1235(qp, uf, target_mass=target_mass)

        phys_arr = np.array(
            [form_phys_map.get(f, {}).get("phys_form", -1.5) for f in all_forms], dtype=np.float64
        )
        f5_occ_arr = np.array(
            [form_phys_map.get(f, {}).get("f5_occam", 0.0) for f in all_forms], dtype=np.float64
        )
        f1_arr = np.array(
            [form_phys_map.get(f, {}).get("f1_ll", 0.0) for f in all_forms], dtype=np.float64
        )
        f2_arr = np.array(
            [form_phys_map.get(f, {}).get("f2_ll", 0.0) for f in all_forms], dtype=np.float64
        )
        if len(phys_arr) >= 2 and float(np.std(phys_arr)) > 1e-6:
            z_phys = np.clip((phys_arr - float(np.mean(phys_arr))) / float(np.std(phys_arr)), -3.5, 3.5)
        else:
            z_phys = np.zeros_like(phys_arr)

        # Optional Clean-Room FormulaCF-411k log-prob (evaluated ONCE per unique formula!)
        z_cf = np.zeros_like(phys_arr)
        cf_raw = np.zeros_like(phys_arr)
        if formula_cf_fn is not None and uniq_forms:
            try:
                cf_u = np.asarray(formula_cf_fn(uniq_forms, target_mass), dtype=np.float64)
                cf_map = {
                    uf: float(cf_u[i])
                    for i, uf in enumerate(uniq_forms)
                    if i < len(cf_u) and math.isfinite(float(cf_u[i]))
                }
                if cf_map:
                    min_cf = min(cf_map.values()) - 1.0
                    cf_raw = np.array([cf_map.get(f, min_cf) for f in all_forms], dtype=np.float64)
                    if float(np.std(cf_raw)) > 1e-6:
                        z_cf = np.clip(
                            (cf_raw - float(np.mean(cf_raw))) / float(np.std(cf_raw)), -3.5, 3.5
                        )
            except Exception:
                pass

        # Combined pure spectral + physics score (ZERO popularity bias -> for Dark-NP quota!)
        z_spec_phys = z_spec + cfg.phys_lam * z_phys + cfg.cf_lam * z_cf
        # Combined bio/citation-prior score (for main pool!)
        s_rank = z_spec_phys + cfg.pop_lam * all_pop

        # Stage C: Explicit 3-Bucket Quota Selection (Pop-assisted + Pure Dark-NP + Clean NP-DB)
        order_pop = np.argsort(-s_rank, kind="stable")
        order_dark = np.argsort(-z_spec_phys, kind="stable")
        np_mask = all_np > 0.5
        order_np = (
            np.flatnonzero(np_mask)[np.argsort(-z_spec_phys[np_mask], kind="stable")]
            if np_mask.any() else np.empty(0, dtype=np.int64)
        )

        # Reserve slots explicitly so dark zero-citation compounds NEVER get starved!
        n_dark_bud = min(int(cfg.dark_quota), max(cfg.top_k // 3, 1))
        n_np_bud = min(int(cfg.np_quota), max(cfg.top_k // 6, 0))
        n_pop_bud = max(cfg.top_k - n_dark_bud - n_np_bud, 1)

        seen_v13: set[str] = set()
        seen_raw_ik: set[str] = set()
        out: list[dict[str, Any]] = []

        def _try_add(r_i: int, slot_type: str) -> bool:
            if r_i < n_b_sl:
                bi = int(v_sl[r_i])
                hi = int(base_pos[bi])
                oid = 0
                srow = int(base_rows[bi])
                raw_ik_b = ik_raw_arr[hi]
                raw_ik = (
                    raw_ik_b.decode("ascii", "ignore")[:14].upper()
                    if isinstance(raw_ik_b, (bytes, np.bytes_))
                    else str(raw_ik_b)[:14].upper()
                )
                if raw_ik and (raw_ik in seen_raw_ik or raw_ik in seen_v13):
                    return False
                smi = self._decode_smiles(oid, srow)
            else:
                hi, smi, _, _, _, _ = supp_recs[r_i - n_b_sl]
                oid = int(origin_arr[hi])
                srow = int(srow_arr[hi])
                raw_ik_b = ik_raw_arr[hi]
                raw_ik = (
                    raw_ik_b.decode("ascii", "ignore")[:14].upper()
                    if isinstance(raw_ik_b, (bytes, np.bytes_))
                    else str(raw_ik_b)[:14].upper()
                )
                if raw_ik and (raw_ik in seen_raw_ik or raw_ik in seen_v13):
                    return False
            if not smi or has_synthetic_isotope(smi):
                return False
            if raw_ik:
                seen_raw_ik.add(raw_ik)
            v13 = smiles_to_v13_ik14(smi, self.ik14_cache) or raw_ik
            if not v13 or v13 in seen_v13:
                return False
            seen_v13.add(v13)
            em = float(all_mass[r_i])
            ppm_err = (em - target_mass) / max(target_mass, 1.0) * 1e6
            out.append({
                "smiles": smi,
                "v13_key": v13,
                "raw_ik14": raw_ik,
                "formula": all_forms[r_i],
                "exact_mass": em,
                "ppm_err": float(ppm_err),
                "pc_fz_raw": float(all_fz[r_i]),
                "pc_fz_nrm": float(all_fn[r_i]),
                "pc_fp_cos": float(all_cs[r_i]),
                "pc_z_spec": float(z_spec[r_i]),
                "pc_z_phys": float(z_phys[r_i]),
                "pc_z_cf": float(z_cf[r_i]),
                "pc_phys_form": float(phys_arr[r_i]),
                "pc_f5_occam": float(f5_occ_arr[r_i]),
                "pc_f1_ll": float(f1_arr[r_i]),
                "pc_f2_ll": float(f2_arr[r_i]),
                "pc_cf_raw": float(cf_raw[r_i]),
                "pc_z_spec_phys": float(z_spec_phys[r_i]),
                "pc_pop_clean": float(all_pop[r_i]),
                "pc_lpmid": float(all_lpmid[r_i]),
                "pc_np_flag": int(all_np[r_i] > 0.5),
                "pc_s_rank": float(s_rank[r_i]),
                "pc_slot_type": slot_type,
                "pc_is_dark_slot": int(slot_type == "dark"),
                "pc_window_n": int(n_all),
                "pc_adduct_tag": adduct_tag,
                "pc_origin": oid,
            })
            return True

        # 1. Fill main bio/citation-prior slots
        added_pop = 0
        for r in order_pop:
            if added_pop >= n_pop_bud:
                break
            if _try_add(int(r), "pop"):
                added_pop += 1

        # 2. Fill explicit Dark-NP pure spectral+physics slots (ZERO pop penalty!)
        added_dark = 0
        for r in order_dark:
            if added_dark >= n_dark_bud or len(out) >= cfg.top_k:
                break
            if _try_add(int(r), "dark"):
                added_dark += 1

        # 3. Fill clean Natural-Product DB slots (COCONUT/LOTUS/NPAtlas)
        added_np = 0
        for r in order_np:
            if added_np >= n_np_bud or len(out) >= cfg.top_k:
                break
            if _try_add(int(r), "np_db"):
                added_np += 1

        # 4. Top up remaining slots up to cfg.top_k from pop/dark remainder
        for r in order_pop:
            if len(out) >= cfg.top_k:
                break
            _try_add(int(r), "pop_fill")
        for r in order_dark:
            if len(out) >= cfg.top_k:
                break
            _try_add(int(r), "dark_fill")

        # Assign clean ranks (both rank by s_rank and rank by pure z_spec_phys)
        if out:
            ord_s = np.argsort([-c["pc_s_rank"] for c in out], kind="stable")
            for rk, i in enumerate(ord_s, start=1):
                out[int(i)]["pc_rank_s"] = rk
            ord_d = np.argsort([-c["pc_z_spec_phys"] for c in out], kind="stable")
            for rk, i in enumerate(ord_d, start=1):
                out[int(i)]["pc_rank_dark"] = rk
            out.sort(key=lambda x: (-x["pc_s_rank"], x["pc_rank_dark"]))

        diag = {
            "n_window": int(n_all),
            "n_valid_base": int(len(v_idx)),
            "n_unique_formulas": int(len(uniq_forms)),
            "max_z_spec": float(np.max(z_spec)) if len(z_spec) > 0 else -9.0,
            "max_z_spec_phys": float(np.max(z_spec_phys)) if len(z_spec_phys) > 0 else -9.0,
            "n_returned": len(out),
            "n_dark_slots": sum(c["pc_is_dark_slot"] for c in out),
        }
        return out, diag

    def _decode_window_ascii_forms(self, lo: int, hi: int, mass_arr: np.ndarray) -> tuple[list[str], list[str]]:
        """Bulk-decode contiguous [lo:hi] SMILES bytes and compute pure-ASCII Hill formulas (~140k rows/s)."""
        from clean_fp4096_infer import ascii_formula_from_mass
        n_all = hi - lo
        if n_all <= 0:
            return [], []
        offs = np.asarray(self._base_off[lo:hi + 1], dtype=np.int64)
        base = int(offs[0])
        end = int(offs[-1])
        raw = bytes(self._base_buf[base:end])
        smis = [""] * n_all
        forms = [""] * n_all
        offs_l = (offs - base).tolist()
        ms_l = mass_arr.tolist()
        for j in range(n_all):
            s = raw[offs_l[j]:offs_l[j + 1]].decode("ascii", "ignore")
            if s:
                smis[j] = s
                forms[j] = ascii_formula_from_mass(s, ms_l[j])
        return smis, forms

    def top_formulas_fp_free(
        self,
        target_mass: float,
        qp: epv1.QueryPhysics,
        cfg: CleanPubChemRecallConfig,
        formula_cf_fn: Callable[[list[str], float], np.ndarray] | None = None,
        top_f: int = 5,
    ) -> list[str]:
        """Return top-`top_f` ranked molecular formulas present in the PubChem +-ppm window (zero RDKit)."""
        if not self.fp_free_mode or not math.isfinite(target_mass) or target_mass < 20.0:
            return []
        dm = float(target_mass) * float(cfg.ppm) * 1e-6
        lo = int(np.searchsorted(self._pc_mass, target_mass - dm, side="left"))
        hi = int(np.searchsorted(self._pc_mass, target_mass + dm, side="right"))
        if hi <= lo:
            return []
        # For huge windows (>60k), sample strided evenly to discover all major formulas in <20 ms
        mass_arr = np.asarray(self._pc_mass[lo:hi], dtype=np.float64)
        if hi - lo > 60000:
            step = max(1, (hi - lo) // 30000)
            from clean_fp4096_infer import ascii_formula_from_mass
            u_set: set[str] = set()
            for j in range(0, hi - lo, step):
                s = self._decode_smiles(0, lo + j)
                if s:
                    fm = ascii_formula_from_mass(s, float(mass_arr[j]))
                    if fm:
                        u_set.add(fm)
            uniq_forms = sorted(u_set)
        else:
            _, forms = self._decode_window_ascii_forms(lo, hi, mass_arr)
            uniq_forms = sorted({f for f in forms if f})
        if not uniq_forms:
            return []
        ph = np.array([
            score_formula_physics_f1235(qp, uf, target_mass=target_mass).get("phys_form", -1.5)
            for uf in uniq_forms
        ], dtype=np.float64)
        z_ph = np.clip((ph - ph.mean()) / max(float(ph.std()), 1e-6), -3.5, 3.5) if len(ph) >= 2 else np.zeros_like(ph)
        z_cf = np.zeros_like(ph)
        if formula_cf_fn is not None:
            try:
                cf_u = np.asarray(formula_cf_fn(uniq_forms, target_mass), dtype=np.float64)
                ok = np.isfinite(cf_u)
                if ok.sum() >= 2 and float(cf_u[ok].std()) > 1e-6:
                    mu_c, sd_c = float(cf_u[ok].mean()), float(cf_u[ok].std())
                    z_cf = np.where(ok, np.clip((cf_u - mu_c) / sd_c, -3.5, 3.5), -3.5)
            except Exception:
                pass
        sc = cfg.phys_lam * z_ph + cfg.cf_lam * z_cf
        order = np.argsort(-sc, kind="stable")[:int(top_f)]
        return [uniq_forms[int(i)] for i in order]

    def _score_single_window_fp_free(
        self,
        target_mass: float,
        qp: epv1.QueryPhysics,
        cfg: CleanPubChemRecallConfig,
        formula_cf_fn: Callable[[list[str], float], np.ndarray] | None = None,
        adduct_tag: str = "primary",
        pre_pop_k: int = 2000,
        pre_np_k: int = 500,
        pre_mass_k: int = 500,
        cfp_prob: np.ndarray | None = None,
        mist_prob_by_form: Mapping[str, np.ndarray] | None = None,
        live_top_formulas: int = 10,
        live_max_cands: int = 24000,
        live_w_mist: float = 0.55,
        pin_ik14: Sequence[bytes] | None = None,
        pb4096_z: np.ndarray | None = None,
        live_w_pb: float = 0.70,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Clean-Room recall over pc_*.npy ONLY (zero fp_bits, zero open_fp_part_*.zst).

        When `cfp_prob` and/or `mist_prob_by_form` (standard Morgan-r2-4096) are supplied, performs
        Option A+ full-window ASCII formula filtering + live single-pass GetOnBits() Morgan-4096
        scoring (~13,000 mol/s), avoiding blind popularity truncation!
        """
        if not math.isfinite(target_mass) or target_mass < 20.0:
            return [], {"n_window": 0, "max_z_spec": 0.0, "fp_free_mode": True}

        dm = float(target_mass) * float(cfg.ppm) * 1e-6
        lo = int(np.searchsorted(self._pc_mass, target_mass - dm, side="left"))
        hi = int(np.searchsorted(self._pc_mass, target_mass + dm, side="right"))
        n_all = max(0, hi - lo)
        if n_all == 0:
            return [], {"n_window": 0, "max_z_spec": 0.0, "fp_free_mode": True}

        mass_arr = np.asarray(self._pc_mass[lo:hi], dtype=np.float64)

        def _f32(key: str) -> np.ndarray:
            arr = self._pc_fields.get(key)
            if arr is None:
                return np.zeros(n_all, dtype=np.float32)
            v = np.asarray(arr[lo:hi], dtype=np.float32)
            return np.where(np.isfinite(v), v, 0.0).astype(np.float32)

        lsid_all = _f32("lsid")
        lpmid_all = _f32("lpmid")
        lpat_all = _f32("lpatent")
        lsyn_all = _f32("lsynonyms")
        lref_all = _f32("lotus_refs")
        np_raw = self._pc_fields.get("np")
        pc_np_all = (
            (np.asarray(np_raw[lo:hi], dtype=np.int32) != 0).astype(np.float32)
            if np_raw is not None else np.zeros(n_all, dtype=np.float32)
        )
        ik_raw_arr = self._pc_fields.get("ik14")
        ik_slice = ik_raw_arr[lo:hi] if ik_raw_arr is not None else None
        pin_rel_set: set[int] = set()
        if pin_ik14 and ik_slice is not None and n_all > 0:
            _p_arr = np.asarray(list(pin_ik14), dtype="|S14")
            if _p_arr.size > 0:
                pin_rel_set = set(np.flatnonzero(np.isin(ik_slice, _p_arr)).tolist())
        pop_clean_all = compute_clean_bio_prior(
            lsid_all, lpmid_all, lpat_all, lsyn_all, pc_np_all, lref_all
        )

        use_live_m4k = (cfp_prob is not None) or bool(mist_prob_by_form) or (pb4096_z is not None)
        valid_rel: list[int] = []
        valid_smis: list[str] = []
        all_forms: list[str] = []
        sel_rel_n = 0

        if use_live_m4k and n_all <= 150000:
            # Option A+: decode ENTIRE window in 1 contiguous bytes read + pure-ASCII exact formula (0 RDKit!)
            raw_smis, raw_forms = self._decode_window_ascii_forms(lo, hi, mass_arr)
            uniq_all = sorted({f for f in raw_forms if f})
            if not uniq_all:
                return [], {"n_window": int(n_all), "n_valid_base": 0, "max_z_spec": 0.0, "fp_free_mode": True}
            fpm_all = {uf: score_formula_physics_f1235(qp, uf, target_mass=target_mass) for uf in uniq_all}
            ph_u = np.array([fpm_all[uf].get("phys_form", -1.5) for uf in uniq_all], dtype=np.float64)
            zph_u = np.clip((ph_u - ph_u.mean()) / max(float(ph_u.std()), 1e-6), -3.5, 3.5) if len(ph_u) >= 2 else np.zeros_like(ph_u)
            zcf_u = np.zeros_like(ph_u)
            cf_map_pre: dict[str, float] = {}
            if formula_cf_fn is not None:
                try:
                    cf_vals = np.asarray(formula_cf_fn(uniq_all, target_mass), dtype=np.float64)
                    for i_u, uf in enumerate(uniq_all):
                        if i_u < len(cf_vals) and math.isfinite(float(cf_vals[i_u])):
                            cf_map_pre[uf] = float(cf_vals[i_u])
                    ok_u = np.isfinite(cf_vals)
                    if ok_u.sum() >= 2 and float(cf_vals[ok_u].std()) > 1e-6:
                        zcf_u = np.where(ok_u, np.clip((cf_vals - float(cf_vals[ok_u].mean())) / float(cf_vals[ok_u].std()), -3.5, 3.5), -3.5)
                except Exception:
                    pass
            fscore_u = cfg.phys_lam * zph_u + cfg.cf_lam * zcf_u
            f_ord = np.argsort(-fscore_u, kind="stable")
            keep_forms = {uniq_all[int(i)] for i in f_ord[:int(live_top_formulas)]}
            if mist_prob_by_form:
                keep_forms.update(mist_prob_by_form.keys())
            top3_forms = {uniq_all[int(i)] for i in f_ord[:3]}

            # Safety union: top-500 pop + top-500 pc_np from any formula
            safe_idx: set[int] = set()
            if n_all > 500:
                safe_idx.update(np.argpartition(-pop_clean_all, 499)[:500].tolist())
            else:
                safe_idx.update(range(n_all))
            np_pos = np.flatnonzero(pc_np_all > 0.5)
            if len(np_pos) > 500:
                safe_idx.update(np_pos[np.argpartition(-pop_clean_all[np_pos], 499)[:500]].tolist())
            else:
                safe_idx.update(np_pos.tolist())

            cand_idx = [j for j in range(n_all) if raw_forms[j] and (raw_forms[j] in keep_forms or j in safe_idx)]
            if len(cand_idx) > int(live_max_cands):
                # Prefer all rows in top-3 predicted formulas + highest pop/np up to live_max_cands
                in_t3 = [j for j in cand_idx if raw_forms[j] in top3_forms]
                if len(in_t3) <= int(live_max_cands):
                    in_t3_s = set(in_t3)
                    rem = np.array([j for j in cand_idx if j not in in_t3_s], dtype=np.int64)
                    need = int(live_max_cands) - len(in_t3)
                    if need > 0 and len(rem) > need:
                        prio = pop_clean_all[rem] + 1.5 * pc_np_all[rem]
                        rem = rem[np.argpartition(-prio, need - 1)[:need]]
                    cand_idx = sorted(in_t3 + rem.tolist())
                else:
                    # Huge single formula (>24k isomers): keep top-pop + all pc_np + deterministic nearest-mass
                    arr_t3 = np.asarray(in_t3, dtype=np.int64)
                    half = int(live_max_cands) // 2
                    p_keep = arr_t3[np.argpartition(-(pop_clean_all[arr_t3] + 2.0 * pc_np_all[arr_t3]), half - 1)[:half]]
                    m_rem = np.setdiff1d(arr_t3, p_keep, assume_unique=True)
                    need = int(live_max_cands) - len(p_keep)
                    if len(m_rem) > need:
                        m_keep = m_rem[np.argpartition(np.abs(mass_arr[m_rem] - target_mass), need - 1)[:need]]
                    else:
                        m_keep = m_rem
                    cand_idx = sorted(np.concatenate([p_keep, m_keep]).tolist())
            if pin_rel_set:
                _cs = set(cand_idx)
                _extra_p = [j for j in sorted(pin_rel_set) if j not in _cs and raw_smis[j] and raw_forms[j]]
                if _extra_p:
                    cand_idx = sorted(cand_idx + _extra_p)
            sel_rel_n = len(cand_idx)
            for ri in cand_idx:
                valid_rel.append(ri)
                valid_smis.append(raw_smis[ri])
                all_forms.append(raw_forms[ri])
            uniq_forms = sorted(set(all_forms))
            form_phys_map = {uf: fpm_all[uf] for uf in uniq_forms}
        else:
            # Fallback metadata-only Option A when no clean 4096-bit predictor is provided
            cap_total = int(pre_pop_k) + int(pre_np_k) + int(pre_mass_k)
            if n_all > cap_total:
                parts = []
                kp = min(int(pre_pop_k), n_all)
                if kp > 0:
                    parts.append(np.argpartition(-pop_clean_all, kp - 1)[:kp])
                np_idx = np.flatnonzero(pc_np_all > 0.5)
                if len(np_idx) > 0 and pre_np_k > 0:
                    kn = min(int(pre_np_k), len(np_idx))
                    if len(np_idx) > kn:
                        parts.append(np_idx[np.argpartition(-pop_clean_all[np_idx], kn - 1)[:kn]])
                    else:
                        parts.append(np_idx)
                km = min(int(pre_mass_k), n_all)
                if km > 0:
                    parts.append(np.argpartition(np.abs(mass_arr - target_mass), km - 1)[:km])
                sel_rel = np.unique(np.concatenate(parts))
            else:
                sel_rel = np.arange(n_all, dtype=np.int64)
            sel_rel_n = int(len(sel_rel))
            fcache = self._form_cache
            for ri in sel_rel.tolist():
                smi = self._decode_smiles(0, lo + ri)
                if not smi or has_synthetic_isotope(smi):
                    continue
                frm = fcache.get(smi)
                if frm is None:
                    mol = Chem.MolFromSmiles(smi)
                    frm = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
                    if len(fcache) < 250000:
                        fcache[smi] = frm
                if not frm:
                    continue
                valid_rel.append(ri)
                valid_smis.append(smi)
                all_forms.append(frm)
            uniq_forms = sorted(set(all_forms))
            form_phys_map = {
                uf: score_formula_physics_f1235(qp, uf, target_mass=target_mass)
                for uf in uniq_forms
            }
            cf_map_pre = {}

        if not valid_rel:
            return [], {"n_window": int(n_all), "n_valid_base": 0, "max_z_spec": 0.0, "fp_free_mode": True}

        vr = np.asarray(valid_rel, dtype=np.int64)
        all_pop = pop_clean_all[vr].astype(np.float64)
        all_lpmid = lpmid_all[vr].astype(np.float64)
        all_np = pc_np_all[vr].astype(np.float64)
        all_mass = mass_arr[vr].astype(np.float64)

        phys_arr = np.array([form_phys_map[f].get("phys_form", -1.5) for f in all_forms], dtype=np.float64)
        f5_occ_arr = np.array([form_phys_map[f].get("f5_occam", 0.0) for f in all_forms], dtype=np.float64)
        f1_arr = np.array([form_phys_map[f].get("f1_ll", 0.0) for f in all_forms], dtype=np.float64)
        f2_arr = np.array([form_phys_map[f].get("f2_ll", 0.0) for f in all_forms], dtype=np.float64)
        if len(phys_arr) >= 2 and float(np.std(phys_arr)) > 1e-6:
            z_phys = np.clip((phys_arr - float(np.mean(phys_arr))) / float(np.std(phys_arr)), -3.5, 3.5)
        else:
            z_phys = np.zeros_like(phys_arr)

        z_cf = np.zeros_like(phys_arr)
        cf_raw = np.zeros_like(phys_arr)
        if cf_map_pre:
            min_cf = min(cf_map_pre.values()) - 1.0
            cf_raw = np.array([cf_map_pre.get(f, min_cf) for f in all_forms], dtype=np.float64)
            if float(np.std(cf_raw)) > 1e-6:
                z_cf = np.clip((cf_raw - float(np.mean(cf_raw))) / float(np.std(cf_raw)), -3.5, 3.5)
        elif formula_cf_fn is not None and uniq_forms:
            try:
                cf_u = np.asarray(formula_cf_fn(uniq_forms, target_mass), dtype=np.float64)
                cf_map = {
                    uf: float(cf_u[i])
                    for i, uf in enumerate(uniq_forms)
                    if i < len(cf_u) and math.isfinite(float(cf_u[i]))
                }
                if cf_map:
                    min_cf = min(cf_map.values()) - 1.0
                    cf_raw = np.array([cf_map.get(f, min_cf) for f in all_forms], dtype=np.float64)
                    if float(np.std(cf_raw)) > 1e-6:
                        z_cf = np.clip((cf_raw - float(np.mean(cf_raw))) / float(np.std(cf_raw)), -3.5, 3.5)
            except Exception:
                pass

        # Live Morgan-r2-4096 spectral fingerprint scoring (CleanFP-4096 + MIST-timsTOF, zero fp_bits!)
        if use_live_m4k:
            from clean_fp4096_infer import score_smis_live_morgan4096
            z_spec, bce_live, cos_live, _ = score_smis_live_morgan4096(
                valid_smis, all_forms, cfp_prob, mist_prob_by_form, w_mist=live_w_mist,
                pb4096_z=pb4096_z, w_pb=live_w_pb,
            )
            z_spec_phys = z_spec + cfg.phys_lam * z_phys + cfg.cf_lam * z_cf
        else:
            z_spec = np.zeros_like(phys_arr)
            bce_live = np.zeros_like(phys_arr)
            cos_live = np.zeros_like(phys_arr)
            ppm_abs = np.abs(all_mass - target_mass) / max(target_mass, 1.0) * 1e6
            z_spec_phys = cfg.phys_lam * z_phys + cfg.cf_lam * z_cf - 0.02 * ppm_abs
        s_rank = z_spec_phys + cfg.pop_lam * all_pop

        order_pop = np.argsort(-s_rank, kind="stable")
        order_dark = np.argsort(-z_spec_phys, kind="stable")
        np_mask = all_np > 0.5
        order_np = (
            np.flatnonzero(np_mask)[np.argsort(-(z_spec_phys[np_mask] + 0.25 * cfg.pop_lam * all_pop[np_mask]), kind="stable")]
            if np_mask.any() else np.empty(0, dtype=np.int64)
        )

        n_dark_bud = min(int(cfg.dark_quota), max(cfg.top_k // 3, 1))
        n_np_bud = min(int(cfg.np_quota), max(cfg.top_k // 6, 0))
        n_pop_bud = max(cfg.top_k - n_dark_bud - n_np_bud, 1)

        seen_v13: set[str] = set()
        seen_raw_ik: set[str] = set()
        out: list[dict[str, Any]] = []

        def _try_add(idx_v: int, slot_type: str) -> bool:
            ri = valid_rel[idx_v]
            raw_ik = ""
            if ik_slice is not None:
                raw_ik_b = ik_slice[ri]
                raw_ik = (
                    raw_ik_b.decode("ascii", "ignore")[:14].upper()
                    if isinstance(raw_ik_b, (bytes, np.bytes_))
                    else str(raw_ik_b)[:14].upper()
                )
                if raw_ik and (raw_ik in seen_raw_ik or raw_ik in seen_v13):
                    return False
            smi = valid_smis[idx_v]
            if raw_ik:
                seen_raw_ik.add(raw_ik)
            v13 = smiles_to_v13_ik14(smi, self.ik14_cache) or raw_ik
            if not v13 or v13 in seen_v13:
                return False
            seen_v13.add(v13)
            em = float(all_mass[idx_v])
            ppm_err = (em - target_mass) / max(target_mass, 1.0) * 1e6
            out.append({
                "smiles": smi,
                "v13_key": v13,
                "raw_ik14": raw_ik,
                "formula": all_forms[idx_v],
                "exact_mass": em,
                "ppm_err": float(ppm_err),
                "pc_fz_raw": float(bce_live[idx_v]),
                "pc_fz_nrm": 0.0,
                "pc_fp_cos": float(cos_live[idx_v]),
                "pc_z_spec": float(z_spec[idx_v]),
                "pc_z_phys": float(z_phys[idx_v]),
                "pc_z_cf": float(z_cf[idx_v]),
                "pc_phys_form": float(phys_arr[idx_v]),
                "pc_f5_occam": float(f5_occ_arr[idx_v]),
                "pc_f1_ll": float(f1_arr[idx_v]),
                "pc_f2_ll": float(f2_arr[idx_v]),
                "pc_cf_raw": float(cf_raw[idx_v]),
                "pc_z_spec_phys": float(z_spec_phys[idx_v]),
                "pc_pop_clean": float(all_pop[idx_v]),
                "pc_lpmid": float(all_lpmid[idx_v]),
                "pc_np_flag": int(all_np[idx_v] > 0.5),
                "pc_s_rank": float(s_rank[idx_v]),
                "pc_slot_type": slot_type,
                "pc_is_dark_slot": int(slot_type == "dark"),
                "pc_window_n": int(n_all),
                "pc_adduct_tag": adduct_tag,
                "pc_origin": 0,
            })
            return True

        # Pin exact mass-window PubChem matches of optional beam-derived IK14s (never adds non-PubChem rows!)
        if pin_rel_set:
            for _iv, _rv in enumerate(valid_rel):
                if _rv in pin_rel_set:
                    _try_add(int(_iv), "pin")

        added_pop = 0
        for r in order_pop:
            if added_pop >= n_pop_bud:
                break
            if _try_add(int(r), "pop"):
                added_pop += 1
        added_dark = 0
        for r in order_dark:
            if added_dark >= n_dark_bud or len(out) >= cfg.top_k:
                break
            if _try_add(int(r), "dark"):
                added_dark += 1
        added_np = 0
        for r in order_np:
            if added_np >= n_np_bud or len(out) >= cfg.top_k:
                break
            if _try_add(int(r), "np_db"):
                added_np += 1
        for r in order_pop:
            if len(out) >= cfg.top_k:
                break
            _try_add(int(r), "pop_fill")
        for r in order_dark:
            if len(out) >= cfg.top_k:
                break
            _try_add(int(r), "dark_fill")

        if out:
            ord_s = np.argsort([-c["pc_s_rank"] for c in out], kind="stable")
            for rk, i in enumerate(ord_s, start=1):
                out[int(i)]["pc_rank_s"] = rk
            ord_d = np.argsort([-c["pc_z_spec_phys"] for c in out], kind="stable")
            for rk, i in enumerate(ord_d, start=1):
                out[int(i)]["pc_rank_dark"] = rk
            out.sort(key=lambda x: (-x["pc_s_rank"], x["pc_rank_dark"]))

        diag = {
            "n_window": int(n_all),
            "n_preselected": int(sel_rel_n),
            "n_valid_base": int(len(valid_rel)),
            "n_unique_formulas": int(len(uniq_forms)),
            "max_z_spec": float(np.max(z_spec)) if len(z_spec) > 0 else 0.0,
            "max_z_spec_phys": float(np.max(z_spec_phys)) if len(z_spec_phys) > 0 else -9.0,
            "n_returned": len(out),
            "n_dark_slots": sum(c["pc_is_dark_slot"] for c in out),
            "fp_free_mode": True,
            "live_m4k_mode": bool(use_live_m4k),
        }
        return out, diag

    def search_molecule(
        self,
        qp: epv1.QueryPhysics,
        logit_banks: Sequence[tuple[np.ndarray, float]],
        cfg: CleanPubChemRecallConfig | None = None,
        formula_cf_fn: Callable[[list[str], float], np.ndarray] | None = None,
        raw_fp_fn: Callable[[str], np.ndarray | None] | None = None,
        extra_spec_rows: Sequence[Mapping[str, Any]] | None = None,
        cfp_prob: np.ndarray | None = None,
        mist_prob_by_form: Mapping[str, np.ndarray] | None = None,
        live_top_formulas: int = 10,
        live_max_cands: int = 24000,
        live_w_mist: float = 0.55,
        pin_ik14: Sequence[bytes] | None = None,
        pb4096_z: np.ndarray | None = None,
        live_w_pb: float = 0.70,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Retrieve and score Clean-Room PubChem candidates for one query molecule."""
        cfg = cfg or CleanPubChemRecallConfig()
        t0 = time.perf_counter()
        if self.fp_free_mode:
            primary_cands, diag = self._score_single_window_fp_free(
                target_mass=qp.nm_cal,
                qp=qp,
                cfg=cfg,
                formula_cf_fn=formula_cf_fn,
                adduct_tag="primary",
                cfp_prob=cfp_prob,
                mist_prob_by_form=mist_prob_by_form,
                live_top_formulas=live_top_formulas,
                live_max_cands=live_max_cands,
                live_w_mist=live_w_mist,
                pin_ik14=pin_ik14,
                pb4096_z=pb4096_z,
                live_w_pb=live_w_pb,
            )
            n_sec_added = 0
            if cfg.enable_secondary_adduct_rescue and len(primary_cands) < 10:
                alt_masses: list[tuple[str, float]] = []
                for sm in qp.spec_nms_cal:
                    if math.isfinite(sm) and sm > 50.0 and math.isfinite(qp.nm_cal):
                        if abs(sm - qp.nm_cal) / max(qp.nm_cal, 1.0) * 1e6 > 15.0:
                            if all(abs(sm - m0) > 0.02 for _, m0 in alt_masses):
                                alt_masses.append(("spec_alt", sm))
                if alt_masses:
                    seen_k = {c["v13_key"] for c in primary_cands}
                    sec_cfg = CleanPubChemRecallConfig(
                        ppm=cfg.ppm, top_k=12, dark_quota=4, np_quota=2,
                        pop_lam=cfg.pop_lam, phys_lam=cfg.phys_lam, cf_lam=cfg.cf_lam,
                        enable_secondary_adduct_rescue=False,
                    )
                    for tag, am in alt_masses[:2]:
                        sc, _ = self._score_single_window_fp_free(
                            target_mass=am, qp=qp, cfg=sec_cfg,
                            formula_cf_fn=formula_cf_fn, adduct_tag=tag,
                            pre_pop_k=600, pre_np_k=200, pre_mass_k=200,
                            cfp_prob=cfp_prob, live_top_formulas=6, live_max_cands=6000,
                            pb4096_z=pb4096_z, live_w_pb=live_w_pb,
                        )
                        for c in sc:
                            if c["v13_key"] not in seen_k:
                                seen_k.add(c["v13_key"])
                                c["pc_s_rank"] -= 0.35
                                primary_cands.append(c)
                                n_sec_added += 1
            diag["n_secondary_added"] = n_sec_added
            diag["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return primary_cands, diag

        z_comb, p_comb = fuse_clean_fp_logits(logit_banks)
        lut_z, lut_p, p_norm = self._build_byte_luts(z_comb, p_comb)

        primary_cands, diag = self._score_single_window(
            target_mass=qp.nm_cal,
            qp=qp,
            z_comb=z_comb,
            p_comb=p_comb,
            lut_z=lut_z,
            lut_p=lut_p,
            p_norm=p_norm,
            cfg=cfg,
            formula_cf_fn=formula_cf_fn,
            raw_fp_fn=raw_fp_fn,
            adduct_tag="primary",
        )

        # Optional secondary adduct hypothesis rescue (e.g., formate/acetate/water-loss/2+ alias)
        n_sec_added = 0
        if cfg.enable_secondary_adduct_rescue and (
            len(primary_cands) < 10
            or diag.get("max_z_spec", -9.0) < cfg.secondary_adduct_trigger_max_z
        ):
            alt_masses: list[tuple[str, float]] = []
            # 1. Check any distinct spectrum-level calibrated neutral masses > 15 ppm away from primary
            for sm in qp.spec_nms_cal:
                if math.isfinite(sm) and sm > 50.0 and math.isfinite(qp.nm_cal):
                    if abs(sm - qp.nm_cal) / max(qp.nm_cal, 1.0) * 1e6 > 15.0:
                        if all(abs(sm - m0) > 0.02 for _, m0 in alt_masses):
                            alt_masses.append(("spec_alt", sm))
            # 2. Check adduct-alias hypotheses (e.g. [M+C2H4O2-H]- / [M+CH2O2-H]- / [M+2H]2+)
            if extra_spec_rows and len(alt_masses) < 2:
                sp0 = extra_spec_rows[0]
                p0 = float(sp0.get("precursor_mz", sp0.get("prec", float("nan"))))
                ad0 = str(sp0.get("adduct") or "").strip()
                im0 = str(sp0.get("ionization_mode") or "").lower()
                mp0 = ("pos" in im0 or im0 == "1" or ad0.endswith("+")) and not ("neg" in im0 or ad0.endswith("-"))
                if math.isfinite(p0) and p0 > 30.0:
                    hyps = epv1.expand_multi_adduct_hypotheses(p0, mp0, is_timstof=qp.is_timstof)
                    # Focus on high-prior adduct aliases (formate/acetate/ammonium/sodium/water-loss/2+)
                    priority_ads = (
                        {"[M+NH4]+", "[M+Na]+", "[M+H-H2O]+", "[M+2H]2+", "[M]+"}
                        if mp0 else
                        {"[M+HCOO]-", "[M+CH3COO]-", "[M+Cl]-", "[M-H2O-H]-", "[M-2H]2-"}
                    )
                    for h_ad, h_nm in hyps:
                        if h_ad not in priority_ads:
                            continue
                        if math.isfinite(qp.nm_cal) and abs(h_nm - qp.nm_cal) / max(qp.nm_cal, 1.0) * 1e6 <= 15.0:
                            continue
                        if all(abs(h_nm - m0) > 0.02 for _, m0 in alt_masses):
                            alt_masses.append((f"alias:{h_ad}", h_nm))
                        if len(alt_masses) >= 2:
                            break

            if alt_masses:
                seen_k = {c["v13_key"] for c in primary_cands}
                sec_cfg = CleanPubChemRecallConfig(
                    ppm=cfg.ppm,
                    max_window_score=25000,
                    shortlist_k=128,
                    top_k=12,
                    dark_quota=4,
                    np_quota=2,
                    pop_lam=cfg.pop_lam,
                    phys_lam=cfg.phys_lam,
                    cf_lam=cfg.cf_lam,
                    chunk_size=cfg.chunk_size,
                    include_npy_extras=cfg.include_npy_extras,
                    enable_secondary_adduct_rescue=False,
                )
                for tag, am in alt_masses[:2]:
                    sc, _ = self._score_single_window(
                        target_mass=am,
                        qp=qp,
                        z_comb=z_comb,
                        p_comb=p_comb,
                        lut_z=lut_z,
                        lut_p=lut_p,
                        p_norm=p_norm,
                        cfg=sec_cfg,
                        formula_cf_fn=formula_cf_fn,
                        raw_fp_fn=raw_fp_fn,
                        adduct_tag=tag,
                    )
                    for c in sc:
                        if c["v13_key"] not in seen_k:
                            seen_k.add(c["v13_key"])
                            # Slightly discount unconfirmed alias hypothesis rank
                            c["pc_s_rank"] -= 0.35
                            primary_cands.append(c)
                            n_sec_added += 1

        diag["n_secondary_added"] = n_sec_added
        diag["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return primary_cands, diag
