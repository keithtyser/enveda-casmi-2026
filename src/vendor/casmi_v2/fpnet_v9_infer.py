"""Clean-Room Path-A MIT Kaggle T4 Inference Module for `FPNet-v9-411k` (`10,226`-Bit `PeakTF-20NL-RBF`).

100% Kaggle Tesla T4 (`sm_75`) `fp16` SDPA safe (pure `F.scaled_dot_product_attention`, ZERO `flex_attention`
or Triton, `< 400 MB` VRAM, `~30.7 MB` fp16 / `~15.4 MB` int8 per fold) with exact bit/numerical parity
against `scripts/train_fpnet_v9_411k_ddp.py` and `scripts/pack_denovo_v4_data.py`:

  - `discover_fpnet_v9_ckpts(...)`: Fail-closed checkpoint discovery with strict `allowed_folds` zero-leak
    filtering (never falls back to disallowed folds!) and per-fold deduplication.
  - `load_fpnet_v9_models(...)`: Loads `fp32` / `fp16` / `int8` checkpoints via `int8_storage.load_checkpoint_auto`,
    restoring exact `fp32` Fourier & 20-canonical-NL RBF buffers + calibrated `bit_log_temp`.
  - `predict_fpnet_v9_batch(...)`: Dual-view (`normal` + `<UNK>` inst/CE) multi-acquisition ensemble inference
    returning `(prob_10226 [N, 10226] float32, logits_10226 [N, 10226] float32, elem10_pred [N, 10] float32)`.

License: MIT (100% clean-room Path-A Sovereign implementation).
"""
from __future__ import annotations

import math
import os
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 1. Exact Shared Constants & Encoders (Bit-Parity with Trainer & Pack)
# ===========================================================================
N_FP_BITS: int = 10226
N_FP_BYTES: int = (N_FP_BITS + 7) // 8  # 1279 (big-endian packed, matching kaggle_infer_v4 & PubChem)
N_ELEM_DIMS: int = 10

NUM_ADDUCTS: int = 24
NUM_INSTRUMENTS: int = 8
MODE_NEG: int = 0
MODE_POS: int = 1
MODE_UNK: int = 2

INST_UNK: int = 0
INST_TIMSTOF: int = 1
INST_ORBITRAP: int = 2
INST_QTOF: int = 3
INST_FTICR: int = 4
INST_IONTRAP: int = 5
INST_QQQ: int = 6
INST_OTHER: int = 7

ADDUCT_SPEC: list[tuple[str, int, int, float, int]] = [
    ("[M+H]+", 1, 1, +1.00727645232, MODE_POS),
    ("[M+Na]+", 1, 1, +22.9892207021, MODE_POS),
    ("[M+K]+", 1, 1, +38.9631579065, MODE_POS),
    ("[M+NH4]+", 1, 1, +18.0338255535, MODE_POS),
    ("[M-H2O+H]+", 1, 1, -17.0032882317, MODE_POS),
    ("[M-2H2O+H]+", 1, 1, -35.0138529157, MODE_POS),
    ("[M]+", 1, 1, -0.00054857991, MODE_POS),
    ("[M+2H]2+", 1, 2, +2.01455290464, MODE_POS),
    ("[2M+H]+", 2, 1, +1.00727645232, MODE_POS),
    ("[2M+Na]+", 2, 1, +22.9892207021, MODE_POS),
    ("[M-H]-", 1, 1, -1.00727645232, MODE_NEG),
    ("[M+CH2O2-H]-", 1, 1, +44.9982028518, MODE_NEG),
    ("[M+Cl]-", 1, 1, +34.9694012619, MODE_NEG),
    ("[M+C2H4O2-H]-", 1, 1, +59.0138529158, MODE_NEG),
    ("[M-H2O-H]-", 1, 1, -19.0178411363, MODE_NEG),
    ("[M-CO2-H]-", 1, 1, -44.9971056915, MODE_NEG),
    ("[M-2H]2-", 1, 2, -2.01455290464, MODE_NEG),
    ("[2M-H]-", 2, 1, -1.00727645232, MODE_NEG),
    ("[M+CH4O+H]+", 1, 1, +33.0334912008, MODE_POS),
    ("[M+C2H3N+H]+", 1, 1, +42.0338255535, MODE_POS),
    ("[M+Na-2H]-", 1, 1, +20.9746677974, MODE_NEG),
    ("[2M+CH2O2-H]-", 2, 1, +44.9982028518, MODE_NEG),
    ("<UNK_POS>", 1, 1, +1.00727645232, MODE_POS),
    ("<UNK_NEG>", 1, 1, -1.00727645232, MODE_NEG),
]
ADDUCT_TO_ID: dict[str, int] = {row[0]: i for i, row in enumerate(ADDUCT_SPEC)}
ADDUCT_UNK_POS: int = 22
ADDUCT_UNK_NEG: int = 23

# Exact 24-entry remap from `denovo_v4_pack` (`ADDUCT_SPEC`, 0..23) -> `FPNetV7MultiSpec` (`ADDUCT_VOCAB`, 0..19):
# IDs 0..17 are 100.00% identical; 18 ([M+CH4O+H]+), 19 ([M+C2H3N+H]+), 22 (<UNK_POS>) -> 18 (OTHER_POS);
# 20 ([M+Na-2H]-), 21 ([2M+CH2O2-H]-), 23 (<UNK_NEG>) -> 19 (OTHER_NEG).
V4_TO_V7_ADDUCT_LUT: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17,
    18, 18, 19, 19, 18, 19,
)

ADDUCT_ALIASES: dict[str, str] = {
    "[M+H]+": "[M+H]+",
    "M+H": "[M+H]+",
    "[M+H]1+": "[M+H]+",
    "[M+Na]+": "[M+Na]+",
    "M+Na": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    "M+K": "[M+K]+",
    "[M+NH4]+": "[M+NH4]+",
    "M+NH4": "[M+NH4]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-2H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M]+": "[M]+",
    "[M]+.": "[M]+",
    "[M+2H]2+": "[M+2H]2+",
    "[2M+H]+": "[2M+H]+",
    "[2M+Na]+": "[2M+Na]+",
    "[M-H]-": "[M-H]-",
    "M-H": "[M-H]-",
    "[M-H]1-": "[M-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+CH2O2-H]-": "[M+CH2O2-H]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M+C2H4O2-H]-": "[M+C2H4O2-H]-",
    "[M+HAc-H]-": "[M+C2H4O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+AcOH-H]-": "[M+C2H4O2-H]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-CO2-H]-": "[M-CO2-H]-",
    "[M-H-CO2]-": "[M-CO2-H]-",
    "[M-2H]2-": "[M-2H]2-",
    "[2M-H]-": "[2M-H]-",
    "[M+CH3OH+H]+": "[M+CH4O+H]+",
    "[M+CH4O+H]+": "[M+CH4O+H]+",
    "[M+MeOH+H]+": "[M+CH4O+H]+",
    "[M+ACN+H]+": "[M+C2H3N+H]+",
    "[M+C2H3N+H]+": "[M+C2H3N+H]+",
    "[M+Na-2H]-": "[M+Na-2H]-",
    "[2M+FA-H]-": "[2M+CH2O2-H]-",
    "[2M+CH2O2-H]-": "[2M+CH2O2-H]-",
}

CANONICAL_NL_DA: tuple[float, ...] = (
    14.01565,   # CH2
    15.02348,   # CH3
    17.02655,   # NH3
    18.01056,   # H2O
    27.99491,   # CO
    28.03130,   # C2H4
    32.02621,   # CH3OH
    36.02113,   # 2 H2O
    42.01056,   # C2H2O (ketene/acetyl)
    43.98983,   # CO2
    46.00548,   # HCOOH
    60.02113,   # CH3COOH
    79.95681,   # SO3
    79.96633,   # HPO3
    97.97690,   # H3PO4
    132.04226,  # Pentose
    146.05791,  # Deoxyhexose / Rhamnose
    162.05282,  # Hexose
    176.03209,  # Glucuronic acid
    180.06339,  # Hexose + H2O
)

_LOG101: float = math.log(101.0)
_BYTE_TO_BITS_BIG_LUT: np.ndarray = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="big"
)
_FOLD_TAG_RE = re.compile(r"fold([0-9]+|full)", re.IGNORECASE)


def encode_mode_v9(val: Any) -> int:
    """Canonical polarity encoding matching `pack_denovo_v4_data.py`: 0=NEG, 1=POS, 2=UNK."""
    if val is None:
        return MODE_UNK
    if isinstance(val, (int, np.integer)):
        return MODE_POS if int(val) > 0 else MODE_NEG
    s = str(val).strip().lower()
    if s.startswith("pos") or s in ("+", "1"):
        return MODE_POS
    if s.startswith("neg") or s in ("-", "-1", "0"):
        return MODE_NEG
    return MODE_UNK


def encode_adduct_v9(adduct: Any, mode_id: Any) -> int:
    """Canonical 24-class adduct ID matching `pack_denovo_v4_data.py` & `train_fpnet_v9_411k_ddp.py`."""
    s = str(adduct or "").strip()
    if s:
        canon = ADDUCT_ALIASES.get(s, s)
        aid = ADDUCT_TO_ID.get(canon)
        if aid is not None:
            return aid
    mid = encode_mode_v9(mode_id)
    return ADDUCT_UNK_POS if mid != MODE_NEG else ADDUCT_UNK_NEG


def encode_instrument_v9(inst: Any, source_hint: str = "") -> int:
    """Canonical 8-class instrument ID matching `pack_denovo_v4_data.py`."""
    s = (str(inst or "") + " " + str(source_hint or "")).strip().lower()
    if not s:
        return INST_UNK
    if "timstof" in s or "enveda" in s:
        return INST_TIMSTOF
    if "orbitrap" in s or "qft" in s or "itft" in s or "exploris" in s or "lumos" in s or "exactive" in s or "velos" in s or "msnlib:" in s:
        return INST_ORBITRAP
    if "qtof" in s or "q-tof" in s or "tof" in s or "synapt" in s or "tripletof" in s:
        return INST_QTOF
    if "fticr" in s or "ft-icr" in s or "hybrid ft" in s or "ftms" in s:
        return INST_FTICR
    if "ion trap" in s or "iontrap" in s or "it-ms" in s or "ltq" in s:
        return INST_IONTRAP
    if "qqq" in s or "esi-qq" in s or "triple quad" in s:
        return INST_QQQ
    return INST_OTHER if inst else INST_UNK


def _parse_ce_from_spec(sp: dict[str, Any]) -> tuple[float, int]:
    """Extract `(ce_ev, is_ramp)` from either `kaggle_infer_v4` or raw parquet spectrum dicts."""
    if "ce_ev" in sp and sp["ce_ev"] is not None:
        ce_v = float(sp["ce_ev"])
        is_r = int(bool(sp.get("is_ramp", 0)))
        return (ce_v if (math.isfinite(ce_v) and ce_v >= 0.0) else -1.0), is_r

    ce_m = sp.get("ce_mean")
    if ce_m is not None:
        try:
            cm_f = float(ce_m)
            if math.isfinite(cm_f) and cm_f >= 0.0:
                lo = float(sp.get("ce_min", cm_f))
                hi = float(sp.get("ce_max", cm_f))
                is_r = 1 if (math.isfinite(lo) and math.isfinite(hi) and abs(hi - lo) > 1e-3) else int(bool(sp.get("is_ramp", 0)))
                return cm_f, is_r
        except Exception:
            pass

    ce_raw = sp.get("collision_energy_ev")
    if ce_raw is not None:
        cs = str(ce_raw).strip()
        if "-" in cs and not cs.startswith("-"):
            parts = []
            for x in cs.split("-"):
                try:
                    parts.append(float(x.strip()))
                except Exception:
                    pass
            if parts:
                return float(np.mean(parts)), 1
        try:
            v = float(cs)
            if math.isfinite(v) and v >= 0.0:
                return v, 0
        except Exception:
            pass
    return -1.0, 0


# ===========================================================================
# 2. Spectrum Peak/Meta Encoder (Bit-Exact Parity with Trainer)
# ===========================================================================
def encode_single_spectrum_v9(
    mzs: np.ndarray,
    rel_its: np.ndarray,
    prec_mz: float,
    mode_id: int,
    adduct_id: int,
    inst_id: int,
    ce_ev: float,
    is_ramp: int,
    *,
    max_peaks: int = 96,
    drop_inst_ce: bool = False,
) -> tuple[np.ndarray, int, np.ndarray, int, int]:
    """Encode one MS/MS spectrum -> `(peaks[P,4], n_pk, meta[5], adduct_id, inst_id)`."""
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(rel_its, dtype=np.float64)
    pmz = float(prec_mz)

    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.5) & (it > 0.0)
    mz = mz[ok]
    it = it[ok]

    out_pk = np.zeros((max_peaks, 4), dtype=np.float32)
    n_pk = len(mz)
    if n_pk > 0:
        mx = float(it.max())
        if mx > 0.0:
            it = it / mx
        if n_pk > max_peaks:
            top_i = np.argpartition(it, -max_peaks)[-max_peaks:]
            mz = mz[top_i]
            it = it[top_i]
            n_pk = max_peaks
        ord_i = np.argsort(mz, kind="mergesort")
        mz = mz[ord_i]
        it = it[ord_i]
        out_pk[:n_pk, 0] = (mz / 1000.0).astype(np.float32)
        out_pk[:n_pk, 1] = np.sqrt(np.clip(it, 0.0, 1.0)).astype(np.float32)
        out_pk[:n_pk, 2] = (np.log1p(100.0 * np.clip(it, 0.0, 1.0)) / _LOG101).astype(np.float32)
        out_pk[:n_pk, 3] = ((pmz - mz) / 1000.0).astype(np.float32)

    if drop_inst_ce:
        inst_use = INST_UNK
        ce_use = 0.0
        ce_known = 0.0
        ramp_use = 0.0
    else:
        inst_use = int(inst_id) if 0 <= int(inst_id) < NUM_INSTRUMENTS else INST_UNK
        if ce_ev >= 0.0 and math.isfinite(ce_ev):
            ce_use = float(np.clip(ce_ev, 0.0, 200.0)) / 100.0
            ce_known = 1.0
            ramp_use = float(1 if is_ramp else 0)
        else:
            ce_use = 0.0
            ce_known = 0.0
            ramp_use = 0.0

    pol = 1.0 if int(mode_id) == MODE_POS else (-1.0 if int(mode_id) == MODE_NEG else 0.0)
    meta = np.array([pmz / 1000.0, ce_use, ce_known, pol, ramp_use], dtype=np.float32)
    aid_use = int(adduct_id) if 0 <= int(adduct_id) < NUM_ADDUCTS else ADDUCT_UNK_POS
    return out_pk, n_pk, meta, aid_use, inst_use


def pack_mol_specs_v9(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    *,
    max_acqs: int = 6,
    max_peaks: int = 96,
    drop_inst_ce: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack a list of per-molecule spectrum lists into `[N, K, P, 4]` tensors (interleaving Pos + Neg richest first)."""
    nq = len(mol_specs)
    peaks_q = np.zeros((nq, max_acqs, max_peaks, 4), dtype=np.float32)
    lens_q = np.zeros((nq, max_acqs), dtype=np.int64)
    meta_q = np.zeros((nq, max_acqs, 5), dtype=np.float32)
    add_q = np.full((nq, max_acqs), ADDUCT_UNK_POS, dtype=np.int64)
    inst_q = np.zeros((nq, max_acqs), dtype=np.int64)
    val_q = np.zeros((nq, max_acqs), dtype=np.bool_)

    for qi, sps in enumerate(mol_specs):
        if not sps:
            continue
        parsed: list[tuple[int, int, dict[str, Any]]] = []
        for sp in sps:
            mzs = sp.get("mz", sp.get("mzs", sp.get("ms2_mzs", ())))
            n_raw = len(mzs) if mzs is not None else 0
            if "mode" in sp and sp["mode"] is not None:
                md = encode_mode_v9(sp["mode"])
            else:
                md = encode_mode_v9(sp.get("ionization_mode"))
            parsed.append((md, n_raw, sp))

        pos_s = [t for t in parsed if t[0] == MODE_POS]
        neg_s = [t for t in parsed if t[0] != MODE_POS]
        pos_s.sort(key=lambda t: -t[1])
        neg_s.sort(key=lambda t: -t[1])

        chosen: list[tuple[int, dict[str, Any]]] = []
        pi = ni = 0
        while len(chosen) < max_acqs and (pi < len(pos_s) or ni < len(neg_s)):
            if pi < len(pos_s):
                chosen.append((pos_s[pi][0], pos_s[pi][2]))
                pi += 1
            if len(chosen) < max_acqs and ni < len(neg_s):
                chosen.append((neg_s[ni][0], neg_s[ni][2]))
                ni += 1

        for ki, (md, sp) in enumerate(chosen):
            mzs = sp.get("mz", sp.get("mzs", sp.get("ms2_mzs", ())))
            its = sp.get("it", sp.get("its", sp.get("ms2_normalized_intensities", ())))
            pmz = float(sp.get("prec", sp.get("precursor_mz", 0.0)))
            if "v4_adduct_id" in sp and sp["v4_adduct_id"] is not None:
                aid = int(sp["v4_adduct_id"])
            elif "adduct" in sp and sp["adduct"] is not None and str(sp["adduct"]).strip():
                aid = encode_adduct_v9(sp["adduct"], md)
            elif "adduct_id" in sp and sp["adduct_id"] is not None and 0 <= int(sp["adduct_id"]) < NUM_ADDUCTS:
                aid = int(sp["adduct_id"])
            else:
                aid = ADDUCT_UNK_POS if md != MODE_NEG else ADDUCT_UNK_NEG

            if "inst" in sp or "instrument_type" in sp:
                inst_raw = sp.get("inst", sp.get("instrument_type", ""))
                inst_id = encode_instrument_v9(inst_raw)
            elif "inst_id" in sp and sp["inst_id"] is not None and 0 <= int(sp["inst_id"]) < NUM_INSTRUMENTS:
                inst_id = int(sp["inst_id"])
            else:
                inst_id = INST_UNK

            ce_ev, is_ramp = _parse_ce_from_spec(sp)
            pk, ln, mt, ad_u, in_u = encode_single_spectrum_v9(
                np.asarray(mzs, dtype=np.float64),
                np.asarray(its, dtype=np.float64),
                pmz, md, aid, inst_id, ce_ev, is_ramp,
                max_peaks=max_peaks, drop_inst_ce=drop_inst_ce,
            )
            peaks_q[qi, ki] = pk
            lens_q[qi, ki] = ln
            meta_q[qi, ki] = mt
            add_q[qi, ki] = ad_u
            inst_q[qi, ki] = in_u
            val_q[qi, ki] = True

    return peaks_q, lens_q, meta_q, add_q, inst_q, val_q


def _resolve_v7_adduct_and_nmass(sp: dict[str, Any], md_v7: int, pmz: float) -> tuple[int, float]:
    """Resolve `(v7_adduct_id, neutral_mass)` with exact parity against `kaggle_infer_v4` & `denovo_v4_pack`."""
    v4_aid: int | None = None
    if "v4_adduct_id" in sp and sp["v4_adduct_id"] is not None:
        v4_aid = max(0, min(NUM_ADDUCTS - 1, int(sp["v4_adduct_id"])))
        v7_aid = V4_TO_V7_ADDUCT_LUT[v4_aid]
    elif "adduct_id" in sp and sp["adduct_id"] is not None:
        # Standard `kaggle_infer_v4` / `stage10c` dicts ALREADY store V7 `ADDUCT_VOCAB` IDs (0..20)!
        v7_aid = max(0, min(NUM_ADDUCTS - 1, int(sp["adduct_id"])))
        if v7_aid < 18:
            v4_aid = v7_aid
    elif "adduct" in sp and sp["adduct"] is not None and str(sp["adduct"]).strip():
        v4_aid = encode_adduct_v9(sp["adduct"], MODE_POS if md_v7 == 1 else MODE_NEG)
        v7_aid = V4_TO_V7_ADDUCT_LUT[v4_aid]
    else:
        v7_aid = 18 if md_v7 == 1 else 19

    nm_raw = sp.get("nmass")
    if nm_raw is not None:
        try:
            nm_f = float(nm_raw)
            if math.isfinite(nm_f) and nm_f > 0.0:
                return v7_aid, nm_f
        except Exception:
            pass

    if v4_aid is not None and 0 <= v4_aid < len(ADDUCT_SPEC):
        _, mult, chg, delta, _ = ADDUCT_SPEC[v4_aid]
        nm_f = (pmz * float(chg) - float(delta)) / float(max(1, mult))
        if math.isfinite(nm_f) and nm_f > 0.0:
            return v7_aid, nm_f
    return v7_aid, max(0.0, pmz - 1.00727645232 if md_v7 == 1 else pmz + 1.00727645232)


def _resolve_v7_ce4(sp: dict[str, Any]) -> tuple[float, float, float, float]:
    """Build exact 4-dim CE feature `[has_ce, ce_m/100, ce_lo/100, (ce_hi-ce_lo)/100]` matching `FPNetV7MultiSpec`."""
    if "ce_mean" in sp and sp["ce_mean"] is not None:
        try:
            cm = float(sp["ce_mean"])
            clo = float(sp.get("ce_min", cm))
            chi = float(sp.get("ce_max", cm))
            if math.isfinite(cm) and cm >= 0.0:
                clo_ok = clo if (math.isfinite(clo) and clo >= 0.0) else cm
                chi_ok = chi if (math.isfinite(chi) and chi >= 0.0) else cm
                return (1.0, cm / 100.0, clo_ok / 100.0, max(0.0, chi_ok - clo_ok) / 100.0)
            return (0.0, 0.0, 0.0, 0.0)
        except Exception:
            pass

    ce_ev, is_ramp = _parse_ce_from_spec(sp)
    if ce_ev >= 0.0 and math.isfinite(ce_ev):
        ce_c = float(np.clip(ce_ev, 0.0, 200.0))
        if is_ramp:
            lo = max(0.0, ce_c - 10.0)
            hi = ce_c + 10.0
            return (1.0, ce_c / 100.0, lo / 100.0, (hi - lo) / 100.0)
        return (1.0, ce_c / 100.0, ce_c / 100.0, 0.0)
    return (0.0, 0.0, 0.0, 0.0)


def pack_mol_specs_v7(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    *,
    max_slots: int = 4,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Pack `mol_specs` into exact `FPNetV7MultiSpec` tensors (bit-exact parity with `kaggle_infer_v4` Stage 4B-3)."""
    from .colab_multispec_blocks import MAX_PK_TOTAL, SINGLE_SPEC_PEAKS, select_topk_peaks_v7

    nq = len(mol_specs)
    pk_mz = np.zeros((nq, MAX_PK_TOTAL), dtype=np.float32)
    pk_nl = np.zeros((nq, MAX_PK_TOTAL), dtype=np.float32)
    pk_it = np.zeros((nq, MAX_PK_TOTAL), dtype=np.float32)
    pk_rf = np.zeros((nq, MAX_PK_TOTAL), dtype=np.float32)
    pk_sl = np.zeros((nq, MAX_PK_TOTAL), dtype=np.int64)
    pk_mk = np.zeros((nq, MAX_PK_TOTAL), dtype=np.bool_)

    sp_pr = np.zeros((nq, max_slots), dtype=np.float32)
    sp_nm = np.zeros((nq, max_slots), dtype=np.float32)
    sp_ad = np.zeros((nq, max_slots), dtype=np.int64)
    sp_md = np.zeros((nq, max_slots), dtype=np.int64)
    sp_ce = np.zeros((nq, max_slots, 4), dtype=np.float32)
    sp_np = np.zeros((nq, max_slots), dtype=np.float32)
    sp_mk = np.zeros((nq, max_slots), dtype=np.bool_)

    for mi, sps_raw in enumerate(mol_specs):
        if not sps_raw:
            continue
        parsed_sps: list[tuple[int, int, int, float, float, dict[str, Any], np.ndarray, np.ndarray]] = []
        for sp in sps_raw:
            mzs_raw = sp.get("mz", sp.get("mzs", sp.get("ms2_mzs", ())))
            its_raw = sp.get("it", sp.get("its", sp.get("ms2_normalized_intensities", ())))
            mz_a = np.asarray(mzs_raw if mzs_raw is not None else (), dtype=np.float32)
            it_a = np.asarray(its_raw if its_raw is not None else (), dtype=np.float32)
            pmz = float(sp.get("prec", sp.get("precursor_mz", 0.0)))
            if "mode" in sp and sp["mode"] is not None:
                md_v7 = 1 if encode_mode_v9(sp["mode"]) != MODE_NEG else 0
            else:
                md_v7 = 1 if encode_mode_v9(sp.get("ionization_mode")) != MODE_NEG else 0
            v7_aid, nm_f = _resolve_v7_adduct_and_nmass(sp, md_v7, pmz)
            parsed_sps.append((len(mz_a), v7_aid, md_v7, pmz, nm_f, sp, mz_a, it_a))

        # Sort richest peaks first (stable sort matches `kaggle_infer_v4.py:6500`!)
        parsed_sps.sort(key=lambda t: -t[0])
        chosen_idx: list[int] = []
        seen_ads: set[int] = set()
        for idx_s, tup in enumerate(parsed_sps):
            if tup[1] not in seen_ads:
                seen_ads.add(tup[1])
                chosen_idx.append(idx_s)
                if len(chosen_idx) >= max_slots:
                    break
        if len(chosen_idx) < max_slots:
            cset = set(chosen_idx)
            for idx_s in range(len(parsed_sps)):
                if idx_s not in cset:
                    chosen_idx.append(idx_s)
                    if len(chosen_idx) >= max_slots:
                        break

        n_s = len(chosen_idx)
        if n_s == 0:
            continue
        per_sp = SINGLE_SPEC_PEAKS if n_s == 1 else (MAX_PK_TOTAL // n_s)
        p_cur = 0
        for si, idx_s in enumerate(chosen_idx):
            raw_n, v7_aid, md_v7, pmz, nm_f, sp, mz_a, it_a = parsed_sps[idx_s]
            sp_pr[mi, si] = pmz
            sp_nm[mi, si] = nm_f
            sp_ad[mi, si] = v7_aid
            sp_md[mi, si] = md_v7
            sp_ce[mi, si] = _resolve_v7_ce4(sp)
            sp_np[mi, si] = float(raw_n)
            sp_mk[mi, si] = True
            sm, sw, srf, cnt = select_topk_peaks_v7(mz_a, it_a, pmz, per_sp)
            for k_i in range(cnt):
                if p_cur >= MAX_PK_TOTAL:
                    break
                pk_mz[mi, p_cur] = sm[k_i]
                nl_v = pmz - float(sm[k_i])
                pk_nl[mi, p_cur] = nl_v if nl_v > 0.0 else 0.0
                pk_it[mi, p_cur] = sw[k_i]
                pk_rf[mi, p_cur] = srf[k_i]
                pk_sl[mi, p_cur] = si
                pk_mk[mi, p_cur] = True
                p_cur += 1

    return pk_mz, pk_nl, pk_it, pk_rf, pk_sl, pk_mk, sp_pr, sp_nm, sp_ad, sp_md, sp_ce, sp_np, sp_mk


# ===========================================================================
# 3. Model: `FPNetV9PeakTF` (Pure PyTorch SDPA, Kaggle T4 `sm_75` fp16-Safe!)
# ===========================================================================
@dataclass
class FPNetV9Config:
    n_bits: int = N_FP_BITS
    n_elem: int = N_ELEM_DIMS
    max_peaks: int = 96
    max_acqs: int = 6
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1536
    n_fourier_octaves: int = 10
    n_nl_fourier_octaves: int = 6
    nl_rbf_sigma_da: float = 0.030
    dropout: float = 0.10

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FPNetV9Config":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class NeutralLossPairEncoder(nn.Module):
    """Pairwise 20-canonical-NL RBF + 6-octave Δm/z Fourier encoder (100% fp16-safe on T4!)."""

    def __init__(self, d_model: int, n_heads: int, n_nl_octaves: int = 6, sigma_da: float = 0.030) -> None:
        super().__init__()
        self.register_buffer("nl_centers", torch.tensor(CANONICAL_NL_DA, dtype=torch.float32))
        self.register_buffer("nl_freq", (2.0 ** torch.arange(n_nl_octaves, dtype=torch.float32)) * math.pi)
        self.inv_2sig2 = 0.5 / (float(sigma_da) ** 2)
        n_rbf = len(CANONICAL_NL_DA)
        pair_dim = 2 + 2 * n_nl_octaves + n_rbf
        self.pair_to_bias = nn.Sequential(
            nn.Linear(pair_dim, 64),
            nn.GELU(),
            nn.Linear(64, n_heads),
        )
        self.nl_ctx_proj = nn.Linear(n_rbf * 2, d_model)

    def forward(self, peaks: torch.Tensor, peak_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, P, _ = peaks.shape
        mz_kda = peaks[:, :, 0].float()
        it_sq = peaks[:, :, 1].float()
        dmz_kda = mz_kda[:, :, None] - mz_kda[:, None, :]
        admz_kda = dmz_kda.abs()
        admz_da = admz_kda * 1000.0

        diff_c = admz_da.unsqueeze(-1) - self.nl_centers.float()
        rbf = torch.exp(-(diff_c * diff_c) * self.inv_2sig2)

        pair_valid = peak_valid[:, :, None] & peak_valid[:, None, :]
        eye = torch.eye(P, device=peaks.device, dtype=torch.bool).unsqueeze(0)
        pair_nondiag = pair_valid & (~eye)

        w_j = it_sq[:, None, :] * pair_nondiag.float()
        ctx_loss = (rbf * (w_j * (dmz_kda > 0.0005).float()).unsqueeze(-1)).sum(dim=2).clamp_max(4.0)
        ctx_gain = (rbf * (w_j * (dmz_kda < -0.0005).float()).unsqueeze(-1)).sum(dim=2).clamp_max(4.0)
        nl_ctx = self.nl_ctx_proj(torch.cat([ctx_loss, ctx_gain], dim=-1).to(peaks.dtype))

        ang = admz_kda.unsqueeze(-1) * self.nl_freq.float()
        p_feat = torch.cat([dmz_kda.unsqueeze(-1), admz_kda.unsqueeze(-1), ang.sin(), ang.cos(), rbf], dim=-1).to(peaks.dtype)
        bias = self.pair_to_bias(p_feat).permute(0, 3, 1, 2).contiguous()
        bias = bias.masked_fill(~pair_valid[:, None, :, :], 0.0)
        return nl_ctx, bias


class SDPABiasedTransformerBlock(nn.Module):
    """Pre-LN Transformer block with additive pair-bias using pure `F.scaled_dot_product_attention` (T4 fp16 safe!)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.bias_scale = nn.Parameter(torch.ones(1, n_heads, 1, 1) * 0.25)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor, pair_bias: torch.Tensor | None = None) -> torch.Tensor:
        N, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(N, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if pair_bias is not None:
            neg_inf = -1e4 if q.dtype in (torch.float16, torch.bfloat16) else -1e9
            attn_mask = (pair_bias * self.bias_scale).to(q.dtype).clamp(-50.0, 50.0)
            attn_mask = attn_mask.masked_fill(~key_valid_mask[:, None, None, :], neg_inf)
        else:
            attn_mask = key_valid_mask[:, None, None, :]

        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(N, T, D)
        x = x + self.drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


class FPNetV9PeakTF(nn.Module):
    """Inference-ready Clean-Room MIT `FPNet-v9-411k` (`10,226`-bit calibrated FP + `elem10`)."""

    def __init__(self, cfg: FPNetV9Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.register_buffer("fourier_freq", (2.0 ** torch.arange(cfg.n_fourier_octaves, dtype=torch.float32)) * math.pi)
        self.peak_proj = nn.Linear(4 + 4 * cfg.n_fourier_octaves, d)
        self.nl_pair_enc = NeutralLossPairEncoder(d, cfg.n_heads, cfg.n_nl_fourier_octaves, cfg.nl_rbf_sigma_da)
        self.meta_mlp = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.inst_emb = nn.Embedding(NUM_INSTRUMENTS, d)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls_tok, std=0.02)

        self.blocks = nn.ModuleList(
            [SDPABiasedTransformerBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.spec_norm = nn.LayerNorm(d)

        self.acq_gate = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.mol_fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.mol_spec_norm = nn.LayerNorm(d)

        self.fp_head = nn.Linear(d, cfg.n_bits)
        self.bit_log_temp = nn.Parameter(torch.zeros(cfg.n_bits, dtype=torch.float32))
        self.elem_head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, cfg.n_elem))
        self.register_buffer("bit_lut", torch.from_numpy(_BYTE_TO_BITS_BIG_LUT.astype(np.float32)), persistent=False)

    def encode_single_spectra(
        self,
        peaks: torch.Tensor,
        peak_lens: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        inst: torch.Tensor,
    ) -> torch.Tensor:
        N, P, _ = peaks.shape
        mz_nl = peaks[:, :, [0, 3]].float().unsqueeze(-1) * self.fourier_freq.float()
        fourier = torch.cat([mz_nl.sin().flatten(2), mz_nl.cos().flatten(2)], dim=-1).to(peaks.dtype)
        p_tok = self.peak_proj(torch.cat([peaks, fourier], dim=-1))

        pos_p = torch.arange(P, device=peaks.device)[None, :]
        pk_valid = pos_p < peak_lens[:, None]
        nl_ctx, nl_bias = self.nl_pair_enc(peaks, pk_valid)
        p_tok = p_tok + nl_ctx

        cls = (
            self.cls_tok.expand(N, -1, -1)
            + self.meta_mlp(meta).unsqueeze(1)
            + self.adduct_emb(adduct.clamp(0, NUM_ADDUCTS - 1)).unsqueeze(1)
            + self.inst_emb(inst.clamp(0, NUM_INSTRUMENTS - 1)).unsqueeze(1)
        )
        x = torch.cat([cls, p_tok], dim=1)
        pos = torch.arange(P + 1, device=peaks.device)[None, :]
        key_valid = pos <= peak_lens[:, None]

        full_bias = F.pad(nl_bias, (1, 0, 1, 0), value=0.0)
        for blk in self.blocks:
            x = blk(x, key_valid, full_bias)
        return self.spec_norm(x[:, 0])

    def predict_fp_and_elem(
        self,
        peaks: torch.Tensor,
        peak_lens: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        inst: torch.Tensor,
        acq_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, K, P, 4]` multi-spectrum acquisitions -> `(fp_logits_cal [B, 10226], elem_pred [B, 10])`."""
        B, K, P, _ = peaks.shape
        flat_valid = acq_valid.reshape(B * K)
        if bool(flat_valid.all()):
            h_k = self.encode_single_spectra(
                peaks.reshape(B * K, P, 4), peak_lens.reshape(B * K),
                meta.reshape(B * K, 5), adduct.reshape(B * K), inst.reshape(B * K),
            ).view(B, K, -1)
        else:
            idx = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                h_k = torch.zeros((B, K, self.cfg.d_model), device=peaks.device, dtype=peaks.dtype)
            else:
                h_sub = self.encode_single_spectra(
                    peaks.reshape(B * K, P, 4).index_select(0, idx),
                    peak_lens.reshape(B * K).index_select(0, idx),
                    meta.reshape(B * K, 5).index_select(0, idx),
                    adduct.reshape(B * K).index_select(0, idx),
                    inst.reshape(B * K).index_select(0, idx),
                )
                h_k = torch.zeros((B * K, h_sub.shape[-1]), device=peaks.device, dtype=h_sub.dtype)
                h_k.index_copy_(0, idx, h_sub)
                h_k = h_k.view(B, K, -1)

        scores = self.acq_gate(h_k).squeeze(-1).float()
        scores = scores.masked_fill(~acq_valid, -1e9)
        w = torch.softmax(scores, dim=-1)
        w = torch.where(acq_valid.any(dim=-1, keepdim=True), w, torch.zeros_like(w)).to(h_k.dtype)
        h_attn = (h_k * w.unsqueeze(-1)).sum(dim=1)
        cnt = acq_valid.sum(dim=1, keepdim=True).clamp_min(1).to(h_k.dtype)
        h_mean = (h_k * acq_valid.unsqueeze(-1).to(h_k.dtype)).sum(dim=1) / cnt

        h_mol = self.mol_spec_norm(0.5 * (h_attn + h_mean) + self.mol_fuse(torch.cat([h_attn, h_mean], dim=-1)))
        raw_logits = self.fp_head(h_mol)
        temp = torch.exp(self.bit_log_temp.float().clamp(-1.5, 1.5))
        logits_cal = (raw_logits.float() * temp).to(raw_logits.dtype)
        elem_pred = self.elem_head(h_mol)
        return logits_cal, elem_pred


# ===========================================================================
# 4. Fail-Closed Fold Discovery, Safe Loading & Dual-View Ensemble Inference
# ===========================================================================
def _parse_fold_tag(path: Path) -> str:
    m = _FOLD_TAG_RE.search(path.name)
    return m.group(1).lower() if m else ""


def _parse_allowed_folds(allowed_folds: Sequence[str | int] | str | None) -> set[str] | None:
    if allowed_folds is None:
        return None
    if isinstance(allowed_folds, str):
        toks = [t.strip().lower() for t in allowed_folds.split(",") if t.strip()]
        return set(toks) if toks else set()
    return {str(t).strip().lower() for t in allowed_folds if str(t).strip()}


def _dedup_per_fold(paths: list[Path]) -> list[Path]:
    """Keep at most one checkpoint per fold tag, preferring `fpnet_v7_411k` calibrated final over legacy/best/last."""
    by_tag: dict[str, list[Path]] = {}
    for p in paths:
        tag = _parse_fold_tag(p) or p.name
        by_tag.setdefault(tag, []).append(p)

    def _priority(p: Path) -> tuple[int, int, int, str]:
        nm = p.name.lower()
        is_best = 1 if "_best" in nm else 0
        is_last = 2 if "_last" in nm else 0
        # Prefer v7_411k (0) over legacy v9_411k (1) if both exist in the same directory;
        # and prefer calibrated final (0) over _best (1) over _last (2), and fp16/int8 cleanly sorted.
        arch_pri = 0 if nm.startswith("fpnet_v7_411k_") else 1
        return (arch_pri, is_best + is_last, 0 if "fp16" in nm else 1, nm)

    out: list[Path] = []
    for tag in sorted(by_tag.keys()):
        out.append(sorted(by_tag[tag], key=_priority)[0])
    return out


def _glob_411k_fpnet_ckpts(d: Path) -> list[Path]:
    """Match both `fpnet_v7_411k_*.pt` (`FPNetV7MultiSpec`) and `fpnet_v9_411k_*.pt` (`FPNetV9PeakTF`)."""
    found: list[Path] = []
    found.extend(sorted(d.glob("fpnet_v7_411k_*.pt")))
    found.extend(sorted(d.glob("fpnet_v9_411k_*.pt")))
    return found


def discover_fpnet_v9_ckpts(
    bundle_dir: Path | str,
    *,
    external_roots: Sequence[Path | str] = (),
    explicit_dir: Path | str | None = None,
    allowed_folds: Sequence[str | int] | str | None = None,
) -> list[Path]:
    """Fail-closed discovery of `fpnet_v7_411k_*.pt` / `fpnet_v9_411k_*.pt` checkpoints with strict `allowed_folds`.

    When `allowed_folds` is provided, ONLY checkpoints whose `fold<tag>` matches `allowed_folds` are ever returned
    (returns `[]` instead of leaking a disallowed fold!).
    """
    fold_set = _parse_allowed_folds(allowed_folds)
    env_dir = str(os.environ.get("CASMI_FPNET_V9_DIR", "") or "").strip()

    def _filter_list(pts: list[Path]) -> list[Path]:
        clean = [
            p for p in pts
            if p.is_file() and not any(bad in p.name.lower() for bad in ("dry", "tmp"))
        ]
        deduped = _dedup_per_fold(sorted(clean))
        if fold_set is not None:
            return [p for p in deduped if _parse_fold_tag(p) in fold_set]
        return deduped

    cand_dirs: list[Path] = []
    if explicit_dir and str(explicit_dir).strip():
        p_exp = Path(str(explicit_dir).strip())
        if p_exp.is_file():
            return _filter_list([p_exp])
        cand_dirs.append(p_exp)
    if env_dir:
        p_env = Path(env_dir)
        if p_env.is_file():
            return _filter_list([p_env])
        cand_dirs.append(p_env)

    bdir = Path(bundle_dir)
    cand_dirs.extend([
        bdir / "models_fpnet_v9",
        bdir / "artifacts" / "models" / "fpnet_v9",
        bdir / "models_fpnet_v7_411k",
        bdir / "artifacts" / "models" / "fpnet_v7_411k",
        bdir / "models_fp" / "fpnet_v9_411k",
        bdir / "models_fpnet_v9_411k",
        bdir / "fpnet_v9_411k",
        bdir / "fpnet_v7_411k",
        bdir / "artifacts" / "models" / "fpnet_v9_411k",
    ])
    for er in external_roots:
        ep = Path(er)
        cand_dirs.extend([
            ep / "models_fpnet_v9",
            ep / "casmi26-v2-sovereign-wheel" / "models_fpnet_v9",
            ep / "artifacts" / "models" / "fpnet_v9",
            ep / "models_fpnet_v7_411k",
            ep / "casmi26-v2-sovereign-wheel" / "models_fpnet_v7_411k",
            ep / "artifacts" / "models" / "fpnet_v7_411k",
            ep / "models_fp" / "fpnet_v9_411k",
            ep / "models_fpnet_v9_411k",
            ep / "fpnet_v9_411k",
            ep / "fpnet_v7_411k",
            ep / "artifacts" / "models" / "fpnet_v9_411k",
        ])
        if ep.is_dir():
            for child in sorted(ep.iterdir()):
                if child.is_dir():
                    for sub_nm in ("models_fpnet_v9", "models_fpnet_v7_411k", "models_fpnet_v9_411k"):
                        cand_sub = child / sub_nm
                        if cand_sub.is_dir() and cand_sub not in cand_dirs:
                            cand_dirs.append(cand_sub)

    for d in cand_dirs:
        if not d.is_dir():
            continue
        raw_pts = _glob_411k_fpnet_ckpts(d)
        if not raw_pts:
            continue
        # Fail-closed: once a matching directory is found, filter strictly by allowed_folds (never fall through!)
        return _filter_list(raw_pts)
    return []


def _is_v7_multispec_model(model: nn.Module) -> bool:
    return hasattr(model, "spec_tok_proj") and hasattr(model, "mz_emb")


def load_fpnet_v9_model(
    ckpt_path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load one `FPNet-v7-411k` (`FPNetV7MultiSpec`) or `FPNet-v9-411k` (`FPNetV9PeakTF`) checkpoint onto `device`.

    Transparently handles `fp32` / `fp16` / `int8_g64` checkpoints via `int8_storage.load_checkpoint_auto`,
    restoring exact `fp32` analytic Fourier / `SinEmbV7` `.inv` buffers!
    """
    from .int8_storage import load_checkpoint_auto

    dev = torch.device(device)
    ck = load_checkpoint_auto(Path(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"Invalid FPNet-411k checkpoint format: {ckpt_path}")

    arch_str = str(ck.get("arch", "") or "").strip()
    is_v7 = (arch_str == "FPNetV7MultiSpec") or (
        "d_model" in ck and "n_layers" in ck and "model" in ck and "cfg" not in ck
    )
    if is_v7:
        from .colab_multispec_blocks import FPNetV7MultiSpec

        sd = ck.get("model") or ck.get("state_dict") or ck.get("model_state_dict")
        if not isinstance(sd, dict):
            raise ValueError(f"Missing model state_dict in FPNetV7MultiSpec checkpoint: {ckpt_path}")
        model_v7 = FPNetV7MultiSpec(
            n_bits=int(ck.get("n_bits", N_FP_BITS)),
            d_model=int(ck.get("d_model", 512)),
            n_layers=int(ck.get("n_layers", 10)),
            n_heads=int(ck.get("n_heads", 8)),
            ff_hidden=int(ck.get("ff_hidden", 1408)),
            dropout=0.0,
            n_adducts=int(ck.get("n_adducts", NUM_ADDUCTS)),
            n_elem=int(ck.get("n_elem", N_ELEM_DIMS)),
            max_slots=int(ck.get("max_slots", 4)),
        )
        ref_sd = model_v7.state_dict()
        sd_clean = {
            k: (
                ref_sd[k].detach().clone()
                if k.endswith(".inv") and k in ref_sd
                else (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
            )
            for k, v in sd.items()
        }
        model_v7.load_state_dict(sd_clean, strict=True)
        model_v7.to(dev)
        model_v7.eval()
        return model_v7

    cfg_d = ck.get("cfg") or ck.get("config") or {}
    cfg = FPNetV9Config.from_dict(cfg_d)
    sd = ck.get("state_dict") or ck.get("model_state_dict") or ck.get("model")
    if not isinstance(sd, dict):
        raise ValueError(f"Missing state_dict in FPNet-v9 checkpoint: {ckpt_path}")

    model = FPNetV9PeakTF(cfg)
    sd_clean = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd_clean, strict=True)

    # Restore exact fp32 analytic Fourier & 20-NL-RBF buffers (zero fp16 rounding drift!)
    with torch.no_grad():
        model.fourier_freq.copy_((2.0 ** torch.arange(cfg.n_fourier_octaves, dtype=torch.float32)) * math.pi)
        model.nl_pair_enc.nl_centers.copy_(torch.tensor(CANONICAL_NL_DA, dtype=torch.float32))
        model.nl_pair_enc.nl_freq.copy_((2.0 ** torch.arange(cfg.n_nl_fourier_octaves, dtype=torch.float32)) * math.pi)

    model.to(dev)
    model.eval()
    return model


def load_fpnet_v9_models(
    ckpt_paths: Sequence[Path | str],
    *,
    device: str | torch.device = "cpu",
) -> list[nn.Module]:
    """Load a list of `FPNet-v7-411k` / `FPNet-v9-411k` fold checkpoints onto `device`."""
    return [load_fpnet_v9_model(p, device=device) for p in ckpt_paths]


@torch.no_grad()
def predict_fpnet_v9_batch(
    models: Sequence[nn.Module],
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    max_peaks: int = 96,
    batch_size: int = 64,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run dual-view (`w_norm` + `w_unk`) multi-acquisition inference across `FPNet-v7-411k` / `FPNet-v9-411k` models.

    Returns:
      - `prob_10226`   : `[N, 10226]` float32 calibrated fingerprint probabilities (`mean_m sigmoid(z_m)`)
      - `logits_10226` : `[N, 10226]` float32 calibrated logits (`mean_m (w_norm * z_norm + w_unk * z_unk)`)
      - `elem10_pred`  : `[N, 10]`    float32 predicted `log1p([C,H,N,O,P,S,F,Cl,Br,I])`
    """
    nq = len(mol_specs)
    if nq == 0:
        return (
            np.zeros((0, N_FP_BITS), dtype=np.float32),
            np.zeros((0, N_FP_BITS), dtype=np.float32),
            np.zeros((0, N_ELEM_DIMS), dtype=np.float32),
        )
    if not models:
        raise ValueError("predict_fpnet_v9_batch requires at least one loaded FPNet-411k model")

    wn = max(0.0, float(w_norm))
    wu = max(0.0, float(w_unk))
    wt = wn + wu
    if wt <= 0.0:
        raise ValueError(f"w_norm + w_unk must be > 0, got ({w_norm}, {w_unk})")
    wn /= wt
    wu /= wt

    dev = torch.device(device)
    use_cuda_amp = bool(use_amp and dev.type == "cuda")
    if use_cuda_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_ctx = lambda: torch.amp.autocast("cuda", dtype=amp_dtype)
    else:
        amp_ctx = nullcontext

    any_v7 = any(_is_v7_multispec_model(m) for m in models)
    any_v9 = any(not _is_v7_multispec_model(m) for m in models)

    v7_packed: tuple[np.ndarray, ...] | None = None
    if any_v7:
        max_slots_v7 = max(int(getattr(m, "max_slots", 4)) for m in models if _is_v7_multispec_model(m))
        v7_packed = pack_mol_specs_v7(mol_specs, max_slots=max_slots_v7)

    views_v9: list[tuple[float, tuple[np.ndarray, ...]]] = []
    if any_v9:
        if wn > 0.0:
            views_v9.append((wn, pack_mol_specs_v9(mol_specs, max_acqs=max_acqs, max_peaks=max_peaks, drop_inst_ce=False)))
        if wu > 0.0:
            views_v9.append((wu, pack_mol_specs_v9(mol_specs, max_acqs=max_acqs, max_peaks=max_peaks, drop_inst_ce=True)))

    logits_ens = np.zeros((nq, N_FP_BITS), dtype=np.float64)
    prob_ens = np.zeros((nq, N_FP_BITS), dtype=np.float64)
    elem_ens = np.zeros((nq, N_ELEM_DIMS), dtype=np.float64)

    n_models = len(models)
    for m in models:
        m.eval()
        m_logits = np.zeros((nq, N_FP_BITS), dtype=np.float32)
        m_elem = np.zeros((nq, N_ELEM_DIMS), dtype=np.float32)
        if _is_v7_multispec_model(m):
            assert v7_packed is not None
            pk_mz, pk_nl, pk_it, pk_rf, pk_sl, pk_mk, sp_pr, sp_nm, sp_ad, sp_md, sp_ce, sp_np, sp_mk = v7_packed
            for s in range(0, nq, batch_size):
                e = min(nq, s + batch_size)
                t_pmz = torch.from_numpy(pk_mz[s:e]).to(dev)
                t_pnl = torch.from_numpy(pk_nl[s:e]).to(dev)
                t_pit = torch.from_numpy(pk_it[s:e]).to(dev)
                t_prf = torch.from_numpy(pk_rf[s:e]).to(dev)
                t_psl = torch.from_numpy(pk_sl[s:e]).to(dev)
                t_pmk = torch.from_numpy(pk_mk[s:e]).to(dev)
                t_spr = torch.from_numpy(sp_pr[s:e]).to(dev)
                t_snm = torch.from_numpy(sp_nm[s:e]).to(dev)
                t_sad = torch.from_numpy(sp_ad[s:e]).to(dev)
                t_smd = torch.from_numpy(sp_md[s:e]).to(dev)
                t_sce = torch.from_numpy(sp_ce[s:e]).to(dev)
                t_snp = torch.from_numpy(sp_np[s:e]).to(dev)
                t_smk = torch.from_numpy(sp_mk[s:e]).to(dev)
                with amp_ctx():
                    if wn > 0.0:
                        z1, e1 = m(t_pmz, t_pnl, t_pit, t_prf, t_psl, t_pmk, t_spr, t_snm, t_sad, t_smd, t_sce, t_snp, t_smk)
                        m_logits[s:e] += float(wn) * z1.float().cpu().numpy()
                        m_elem[s:e] += float(wn) * e1.float().cpu().numpy()
                    if wu > 0.0:
                        z2, e2 = m(
                            t_pmz, t_pnl, t_pit, t_prf, t_psl, t_pmk,
                            t_spr, t_snm, t_sad, t_smd, torch.zeros_like(t_sce), t_snp, t_smk,
                        )
                        m_logits[s:e] += float(wu) * z2.float().cpu().numpy()
                        m_elem[s:e] += float(wu) * e2.float().cpu().numpy()
        else:
            for w_v, (pk_a, ln_a, mt_a, ad_a, in_a, va_a) in views_v9:
                for s in range(0, nq, batch_size):
                    e = min(nq, s + batch_size)
                    with amp_ctx():
                        z_b, el_b = m.predict_fp_and_elem(
                            torch.from_numpy(pk_a[s:e]).to(dev),
                            torch.from_numpy(ln_a[s:e]).to(dev),
                            torch.from_numpy(mt_a[s:e]).to(dev),
                            torch.from_numpy(ad_a[s:e]).to(dev),
                            torch.from_numpy(in_a[s:e]).to(dev),
                            torch.from_numpy(va_a[s:e]).to(dev),
                        )
                    m_logits[s:e] += float(w_v) * z_b.float().cpu().numpy()
                    m_elem[s:e] += float(w_v) * el_b.float().cpu().numpy()

        # Stable sigmoid in float32 -> float64 accumulation across fold models
        z_clip = np.clip(m_logits, -30.0, 30.0)
        m_prob = (1.0 / (1.0 + np.exp(-z_clip))).astype(np.float64)
        logits_ens += m_logits.astype(np.float64)
        prob_ens += m_prob
        elem_ens += m_elem.astype(np.float64)

    inv_m = 1.0 / float(n_models)
    return (
        (prob_ens * inv_m).astype(np.float32),
        (logits_ens * inv_m).astype(np.float32),
        (elem_ens * inv_m).astype(np.float32),
    )
