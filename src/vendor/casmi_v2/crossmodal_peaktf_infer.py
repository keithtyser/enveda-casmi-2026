"""Clean-Room MIT Sovereign `CrossModalPeakTFv1` T4 Inference & Leader-Safe Asymmetric RRF (`casmi26-v2`).

100% Kaggle Tesla T4 (`sm_75`) fp16-safe (`F.scaled_dot_product_attention`, ZERO `flex_attention` / Triton,
`< 500 MB` VRAM, `< 15s` for 400 molecules across all 6 folds) with bit-exact parity vs
`scripts/train_crossmodal_peaktf_ddp.py` and `scripts/pack_denovo_v4_data.py`:

  - Spectrum Tower  : 10-octave continuous Fourier peak encoding (`[mz/1000, sqrt(it), log1p(100*it)/log(101),
                      (prec-mz)/1000]` + 40 sin/cos waves = 44d) + `[prec/1000, ce/100, ce_known, pol, is_ramp]`
                      + adduct(24) + instrument(8) embeddings -> 4L x 256d x 8H Pre-LN SDPA Transformer
                      -> Attentive + Mean Multi-Spectrum Pooling (up to 6 diverse Pos+Neg acquisitions)
                      -> L2-normalized 256d contrastive embedding + 4263-bit auxiliary FP BCE head.
  - Molecule Tower  : Stereo-free RDKit 4263-bit binary FP (`2048` Morgan r=2 + `2048` Morgan r=3 + `167` MACCS)
                      -> Residual MLP (`4263 -> 1024 -> 512 -> Res(512) -> 256` L2-norm).
  - Dual-View Scoring: Evaluates BOTH `normal` (`drop_inst_ce=False`) and `<UNK>`-masked (`drop_inst_ce=True`)
                      views (`0.50 * norm + 0.50 * unk`), defaulting to `alpha_fp = 0.0` (pure contrastive
                      cosine `0.5 * cos_norm + 0.5 * cos_unk`, which beats `cos + 0.5 * fp_cos` by `+0.052`
                      MRR on zero-leak `A_NP250`) while keeping `alpha_fp` configurable and returning all three
                      per-molecule candidate maps `(cm_blend_mol, cm_cos_mol, cm_fp_cos_mol)`.
  - Leader-Safe RRF : Asymmetric Reciprocal Rank Fusion (`w_top=0.25`, `w_mid=0.75`, `k_rrf=10.0`,
                      `r1_margin_guard=0.35`) with slot-preserving score reassignment that protects confident
                      Stage-5 / ExtLib / hC1 / C1-anchor Rank-1 leaders while lifting true Rank #2-#5 isomers.

License: MIT (100% clean-room Path-A Sovereign implementation).
"""
from __future__ import annotations

import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    HAS_RDKIT = False


# ===========================================================================
# 1. Exact Shared Constants & Encoders (Bit-Parity with Trainer & Pack)
# ===========================================================================
FP_MORGAN2_BITS: int = 2048
FP_MORGAN3_BITS: int = 2048
FP_MACCS_BITS: int = 167
FP_TOTAL_BITS: int = FP_MORGAN2_BITS + FP_MORGAN3_BITS + FP_MACCS_BITS  # 4263
FP_PACKED_BYTES: int = (FP_TOTAL_BITS + 7) // 8  # 533 bytes/mol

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

_LOG101: float = math.log(101.0)
_BYTE_TO_BITS_LUT: np.ndarray = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
)
_FOLD_TAG_RE = re.compile(r"fold([0-9]+|full)", re.IGNORECASE)


def encode_mode_cm(val: Any) -> int:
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


def encode_adduct_cm(adduct: Any, mode_id: Any) -> int:
    """Canonical 24-class adduct ID matching `pack_denovo_v4_data.py` & `train_crossmodal_peaktf_ddp.py`."""
    s = str(adduct or "").strip()
    if s:
        canon = ADDUCT_ALIASES.get(s, s)
        aid = ADDUCT_TO_ID.get(canon)
        if aid is not None:
            return aid
    mid = encode_mode_cm(mode_id)
    return ADDUCT_UNK_POS if mid != MODE_NEG else ADDUCT_UNK_NEG


def encode_instrument_cm(inst: Any, source_hint: str = "") -> int:
    """Canonical 8-class instrument ID matching `pack_denovo_v4_data.py`."""
    s = (str(inst or "") + " " + str(source_hint or "")).strip().lower()
    if not s:
        return INST_UNK
    if "timstof" in s or "enveda" in s:
        return INST_TIMSTOF
    if "orbitrap" in s or "qft" in s or "itft" in s or "exploris" in s or "lumos" in s or "msnlib:" in s:
        return INST_ORBITRAP
    if "qtof" in s or "q-tof" in s or "tof" in s:
        return INST_QTOF
    if "fticr" in s or "ft-icr" in s or "hybrid ft" in s or "ftms" in s:
        return INST_FTICR
    if "ion trap" in s or "iontrap" in s or "it-ms" in s or "ltq" in s:
        return INST_IONTRAP
    if "qqq" in s or "esi-qq" in s or "triple quad" in s:
        return INST_QQQ
    return INST_OTHER if inst else INST_UNK


# ===========================================================================
# 2. Thread-Safe Stereo-Free 4263-Bit Fingerprint Engine (2048 M2 + 2048 M3 + 167 MACCS)
# ===========================================================================
_TLS = threading.local()


def _get_fp_gens() -> tuple[Any, Any]:
    gens = getattr(_TLS, "cm_fp_gens", None)
    if gens is None:
        if not HAS_RDKIT:
            raise RuntimeError("RDKit is required for CrossModalPeakTFv1 4263-bit FP featurization!")
        RDLogger.DisableLog("rdApp.*")
        g_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_MORGAN2_BITS)
        g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP_MORGAN3_BITS)
        gens = (g_m2, g_m3)
        _TLS.cm_fp_gens = gens
    return gens


def compute_fp4263_single(smi: str) -> np.ndarray:
    """Compute exact stereo-free 4263-bit uint8 binary FP (`2048` M2 + `2048` M3 + `167` MACCS)."""
    g_m2, g_m3 = _get_fp_gens()
    out = np.zeros(FP_TOTAL_BITS, dtype=np.uint8)
    if not smi:
        return out
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return out
    Chem.RemoveStereochemistry(mol)
    out[:FP_MORGAN2_BITS] = g_m2.GetFingerprintAsNumPy(mol)
    out[FP_MORGAN2_BITS : FP_MORGAN2_BITS + FP_MORGAN3_BITS] = g_m3.GetFingerprintAsNumPy(mol)
    maccs_arr = np.zeros((FP_MACCS_BITS,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs_arr)
    out[FP_MORGAN2_BITS + FP_MORGAN3_BITS :] = (maccs_arr > 0).astype(np.uint8)
    return out


def _pack_fp4263_chunk(smiles_list: list[str]) -> np.ndarray:
    g_m2, g_m3 = _get_fp_gens()
    n = len(smiles_list)
    packed = np.zeros((n, FP_PACKED_BYTES), dtype=np.uint8)
    buf = np.zeros(FP_TOTAL_BITS, dtype=np.uint8)
    maccs_arr = np.zeros((FP_MACCS_BITS,), dtype=np.int8)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        buf[:FP_MORGAN2_BITS] = g_m2.GetFingerprintAsNumPy(mol)
        buf[FP_MORGAN2_BITS : FP_MORGAN2_BITS + FP_MORGAN3_BITS] = g_m3.GetFingerprintAsNumPy(mol)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs_arr)
        buf[FP_MORGAN2_BITS + FP_MORGAN3_BITS :] = (maccs_arr > 0).astype(np.uint8)
        packed[i] = np.packbits(buf, bitorder="little")
    return packed


def compute_fp4263_packed_batch(
    smiles_list: Sequence[str],
    *,
    workers: int = 4,
    fp_cache: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute `[N, 533]` uint8 little-endian bit-packed 4263-bit FPs (deduplicated + cached)."""
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, FP_PACKED_BYTES), dtype=np.uint8)
    cache = fp_cache if fp_cache is not None else {}
    missing: list[str] = []
    seen_miss: set[str] = set()
    for s in smiles_list:
        ss = str(s or "")
        if ss not in cache and ss not in seen_miss:
            seen_miss.add(ss)
            missing.append(ss)

    if missing:
        eff_w = max(1, int(workers))
        if eff_w == 1 or len(missing) < 256:
            pk_miss = _pack_fp4263_chunk(missing)
        else:
            n_chunks = min(len(missing), eff_w * 4)
            bounds = np.linspace(0, len(missing), n_chunks + 1, dtype=np.int64)
            chunks = [missing[int(bounds[i]) : int(bounds[i + 1])] for i in range(n_chunks)]
            with ThreadPoolExecutor(max_workers=eff_w) as ex:
                parts = list(ex.map(_pack_fp4263_chunk, chunks))
            pk_miss = np.concatenate(parts, axis=0)
        for ss, row in zip(missing, pk_miss):
            cache[ss] = row

    out = np.empty((n, FP_PACKED_BYTES), dtype=np.uint8)
    for i, s in enumerate(smiles_list):
        out[i] = cache[str(s or "")]
    return out


def unpack_fp4263_torch(packed_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Unpack `[..., 533]` uint8 tensor -> `[..., 4263]` float32/fp16 using 256x8 LUT."""
    orig_shape = packed_u8.shape[:-1]
    bits = lut[packed_u8.to(torch.long)]
    return bits.reshape(*orig_shape, FP_PACKED_BYTES * 8)[..., :FP_TOTAL_BITS]


# ===========================================================================
# 3. Spectrum Peak/Meta Featurizer (Exact Parity with Trainer)
# ===========================================================================
def encode_single_spectrum_features(
    mzs: np.ndarray,
    rel_its: np.ndarray,
    prec_mz: float,
    mode_id: int,
    adduct_id: int,
    inst_id: int,
    ce_ev: float,
    is_ramp: int,
    max_peaks: int = 96,
    drop_inst_ce: bool = False,
) -> tuple[np.ndarray, int, np.ndarray, int, int]:
    """Build exact `[max_peaks, 4]` peak tensor + length + `[5]` meta + `(adduct_id, inst_id)`."""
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


def _select_diverse_acquisitions(specs: Sequence[dict[str, Any]], max_acqs: int = 6) -> list[dict[str, Any]]:
    """Interleave positive & negative acquisitions up to `max_acqs` matching `evaluate_np250_tier1`."""
    pos_s: list[dict[str, Any]] = []
    neg_s: list[dict[str, Any]] = []
    oth_s: list[dict[str, Any]] = []
    for sp in specs:
        mid = encode_mode_cm(sp.get("mode", sp.get("ion_mode", sp.get("ionization_mode", MODE_POS))))
        if mid == MODE_POS:
            pos_s.append(sp)
        elif mid == MODE_NEG:
            neg_s.append(sp)
        else:
            oth_s.append(sp)
    chosen: list[dict[str, Any]] = []
    pi = ni = 0
    while len(chosen) < max_acqs and (pi < len(pos_s) or ni < len(neg_s)):
        if pi < len(pos_s):
            chosen.append(pos_s[pi])
            pi += 1
        if len(chosen) < max_acqs and ni < len(neg_s):
            chosen.append(neg_s[ni])
            ni += 1
    for sp in oth_s:
        if len(chosen) >= max_acqs:
            break
        chosen.append(sp)
    return chosen


def prepare_molecule_spectra_tensors(
    mol_specs_list: Sequence[Sequence[dict[str, Any]]],
    *,
    max_acqs: int = 6,
    max_peaks: int = 96,
    drop_inst_ce: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert `kaggle_infer_v4.py`-style `mol_specs` records into dense numpy batch tensors."""
    n_q = len(mol_specs_list)
    peaks_q = np.zeros((n_q, max_acqs, max_peaks, 4), dtype=np.float32)
    lens_q = np.zeros((n_q, max_acqs), dtype=np.int64)
    meta_q = np.zeros((n_q, max_acqs, 5), dtype=np.float32)
    add_q = np.zeros((n_q, max_acqs), dtype=np.int64)
    inst_q = np.zeros((n_q, max_acqs), dtype=np.int64)
    val_q = np.zeros((n_q, max_acqs), dtype=np.bool_)

    for qi, specs in enumerate(mol_specs_list):
        if not specs:
            continue
        chosen = _select_diverse_acquisitions(specs, max_acqs=max_acqs)
        for ki, sp in enumerate(chosen[:max_acqs]):
            mzs = sp.get("mz", sp.get("mzs", sp.get("ms2_mzs", ())))
            its = sp.get("it", sp.get("ints", sp.get("intensities", sp.get("ms2_normalized_intensities", ()))))
            pmz = float(sp.get("prec", sp.get("prec_mz", sp.get("precursor_mz", 0.0))))
            mode_id = encode_mode_cm(sp.get("mode", sp.get("ion_mode", sp.get("ionization_mode", MODE_POS))))
            # Always encode adduct string via exact 24-class CrossModalPeakTFv1 table (never rely on foreign vocab IDs!)
            ad_str = sp.get("adduct", "")
            aid = encode_adduct_cm(ad_str, mode_id)
            inst_raw = sp.get("inst", sp.get("instrument", sp.get("instrument_type", "")))
            inst_id = encode_instrument_cm(inst_raw)

            ce_m = float(sp.get("ce_mean", sp.get("ce_ev", sp.get("ce", -1.0))))
            if not math.isfinite(ce_m):
                ce_m = -1.0
            ce_lo = float(sp.get("ce_min", ce_m))
            ce_hi = float(sp.get("ce_max", ce_m))
            if "is_ramp" in sp:
                is_ramp = int(bool(sp["is_ramp"]))
            else:
                is_ramp = (
                    1
                    if (ce_m >= 0.0 and math.isfinite(ce_lo) and math.isfinite(ce_hi) and (ce_hi - ce_lo) > 1e-3)
                    else 0
                )

            pk_a, npk, m_a, aid_u, inst_u = encode_single_spectrum_features(
                mzs,
                its,
                pmz,
                mode_id,
                aid,
                inst_id,
                ce_m,
                is_ramp,
                max_peaks=max_peaks,
                drop_inst_ce=drop_inst_ce,
            )
            peaks_q[qi, ki] = pk_a
            lens_q[qi, ki] = npk
            meta_q[qi, ki] = m_a
            add_q[qi, ki] = aid_u
            inst_q[qi, ki] = inst_u
            val_q[qi, ki] = True

    return peaks_q, lens_q, meta_q, add_q, inst_q, val_q


# ===========================================================================
# 4. Model: `CrossModalPeakTFv1` (Pure SDPA, ZERO flex_attention / Triton!)
# ===========================================================================
@dataclass
class CrossModalPeakTFConfig:
    fp_bits: int = FP_TOTAL_BITS
    max_peaks: int = 96
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    embed_dim: int = 256
    mol_h1: int = 1024
    mol_h2: int = 512
    dropout: float = 0.10
    n_fourier_octaves: int = 10
    tau: float = 0.07
    aux_bce_weight: float = 0.50

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CrossModalPeakTFConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class SDPATransformerBlock(nn.Module):
    """Pre-LN Transformer block using pure `F.scaled_dot_product_attention` (100% T4 sm_75 fp16-safe!)."""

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
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        n_b, t_len, d_m = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(n_b, t_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = key_valid_mask[:, None, None, :]
        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(n_b, t_len, d_m)
        x = x + self.drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


class MoleculeResidualMLP(nn.Module):
    """Molecule tower: `4263 -> 1024 -> 512 -> Res(512) -> 256` L2-normalized embedding."""

    def __init__(self, fp_bits: int, h1: int, h2: int, embed_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(fp_bits, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.res_ln = nn.LayerNorm(h2)
        self.res_fc1 = nn.Linear(h2, h2 // 2)
        self.res_fc2 = nn.Linear(h2 // 2, h2)
        nn.init.zeros_(self.res_fc2.weight)
        nn.init.zeros_(self.res_fc2.bias)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(h2, embed_dim)

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.ln1(self.fc1(fp))))
        h = self.drop(F.gelu(self.ln2(self.fc2(h))))
        h = h + self.drop(self.res_fc2(F.gelu(self.res_fc1(self.res_ln(h)))))
        return F.normalize(self.out_proj(h).float(), dim=-1).to(h.dtype)


class CrossModalPeakTFv1(nn.Module):
    """Inference-ready Clean-Room MIT `CrossModalPeakTFv1` (bit-exact match to DDP trainer)."""

    def __init__(self, cfg: CrossModalPeakTFConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.register_buffer(
            "fourier_freq", (2.0 ** torch.arange(cfg.n_fourier_octaves, dtype=torch.float32)) * math.pi
        )
        peak_in_dim = 4 + 4 * cfg.n_fourier_octaves  # 44
        self.peak_proj = nn.Linear(peak_in_dim, d)
        self.meta_mlp = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.inst_emb = nn.Embedding(NUM_INSTRUMENTS, d)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls_tok, std=0.02)

        self.blocks = nn.ModuleList(
            [SDPATransformerBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.spec_norm = nn.LayerNorm(d)

        self.acq_gate = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.mol_spec_norm = nn.LayerNorm(d)

        self.spec_proj = nn.Linear(d, cfg.embed_dim)
        self.fp_head = nn.Linear(d, cfg.fp_bits)

        self.mol_tower = MoleculeResidualMLP(cfg.fp_bits, cfg.mol_h1, cfg.mol_h2, cfg.embed_dim, cfg.dropout)
        self.register_buffer("bit_lut", torch.from_numpy(_BYTE_TO_BITS_LUT.astype(np.float32)), persistent=False)

    def encode_single_spectra(
        self,
        peaks: torch.Tensor,
        peak_lens: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        inst: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `[N, P, 4]` spectra -> `[N, D]` CLS representations."""
        n_b, p_len, _ = peaks.shape
        mz_nl = peaks[:, :, [0, 3]].float().unsqueeze(-1) * self.fourier_freq.float()
        fourier = torch.cat([mz_nl.sin().flatten(2), mz_nl.cos().flatten(2)], dim=-1).to(peaks.dtype)
        p_in = torch.cat([peaks, fourier], dim=-1)
        p_tok = self.peak_proj(p_in)

        cls = (
            self.cls_tok.expand(n_b, -1, -1)
            + self.meta_mlp(meta).unsqueeze(1)
            + self.adduct_emb(adduct.clamp(0, NUM_ADDUCTS - 1)).unsqueeze(1)
            + self.inst_emb(inst.clamp(0, NUM_INSTRUMENTS - 1)).unsqueeze(1)
        )
        x = torch.cat([cls, p_tok], dim=1)
        pos = torch.arange(p_len + 1, device=peaks.device)[None, :]
        key_valid = pos <= peak_lens[:, None]

        for blk in self.blocks:
            x = blk(x, key_valid)
        return self.spec_norm(x[:, 0])

    def encode_molecule_spectra(
        self,
        peaks: torch.Tensor,
        peak_lens: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        inst: torch.Tensor,
        acq_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate `[B, K, P, 4]` multi-spectrum acquisitions -> `(spec_emb [B, E], fp_logits [B, 4263])`."""
        b_sz, k_sz, p_len, _ = peaks.shape
        flat_valid = acq_valid.reshape(b_sz * k_sz)
        if bool(flat_valid.all()):
            h_flat = self.encode_single_spectra(
                peaks.reshape(b_sz * k_sz, p_len, 4),
                peak_lens.reshape(b_sz * k_sz),
                meta.reshape(b_sz * k_sz, 5),
                adduct.reshape(b_sz * k_sz),
                inst.reshape(b_sz * k_sz),
            )
            h_k = h_flat.view(b_sz, k_sz, -1)
        else:
            idx = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                h_k = torch.zeros((b_sz, k_sz, self.cfg.d_model), device=peaks.device, dtype=peaks.dtype)
            else:
                h_sub = self.encode_single_spectra(
                    peaks.reshape(b_sz * k_sz, p_len, 4).index_select(0, idx),
                    peak_lens.reshape(b_sz * k_sz).index_select(0, idx),
                    meta.reshape(b_sz * k_sz, 5).index_select(0, idx),
                    adduct.reshape(b_sz * k_sz).index_select(0, idx),
                    inst.reshape(b_sz * k_sz).index_select(0, idx),
                )
                h_k = torch.zeros((b_sz * k_sz, h_sub.shape[-1]), device=peaks.device, dtype=h_sub.dtype)
                h_k.index_copy_(0, idx, h_sub)
                h_k = h_k.view(b_sz, k_sz, -1)

        scores = self.acq_gate(h_k).squeeze(-1).float()
        scores = scores.masked_fill(~acq_valid, -1e9)
        w = torch.softmax(scores, dim=-1).to(h_k.dtype)
        h_attn = (h_k * w.unsqueeze(-1)).sum(dim=1)
        cnt = acq_valid.sum(dim=1, keepdim=True).clamp_min(1).to(h_k.dtype)
        h_mean = (h_k * acq_valid.unsqueeze(-1).to(h_k.dtype)).sum(dim=1) / cnt
        h_agg = self.mol_spec_norm(0.5 * (h_attn + h_mean))

        spec_emb = F.normalize(self.spec_proj(h_agg).float(), dim=-1).to(h_agg.dtype)
        fp_logits = self.fp_head(h_agg)
        return spec_emb, fp_logits

    def encode_molecules(self, fp: torch.Tensor) -> torch.Tensor:
        return self.mol_tower(fp)

    def unpack_fp(self, fp_u8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return unpack_fp4263_torch(fp_u8, self.bit_lut).to(dtype)


# ===========================================================================
# 5. Checkpoint Discovery, Loading & Dual-View Ensemble Batch Scoring
# ===========================================================================
def _parse_fold_tag(path: Path) -> str:
    m = _FOLD_TAG_RE.search(path.name)
    return m.group(1).lower() if m else ""


def _parse_allowed_folds(allowed_folds: Sequence[str | int] | str | None) -> set[str] | None:
    if allowed_folds is None:
        return None
    if isinstance(allowed_folds, str):
        toks = [t.strip().lower() for t in allowed_folds.split(",") if t.strip()]
        return set(toks) if toks else None
    toks = [str(t).strip().lower() for t in allowed_folds if str(t).strip()]
    return set(toks) if toks else None


def discover_crossmodal_peaktf_ckpts(
    bundle_dir: Path | str,
    *,
    external_roots: Sequence[Path | str] = (),
    explicit_dir: Path | str | None = None,
    allowed_folds: Sequence[str | int] | str | None = None,
) -> list[Path]:
    """Auto-discover `crossmodal_peaktf_v1_*_fp16.pt` checkpoints with optional strict fold filtering."""
    env_dir = str(os.environ.get("CASMI_CROSSMODAL_PEAKTF_DIR", "") or "").strip()
    cand_dirs: list[Path] = []
    if explicit_dir and str(explicit_dir).strip():
        p_exp = Path(str(explicit_dir).strip())
        if p_exp.is_file():
            return [p_exp]
        cand_dirs.append(p_exp)
    if env_dir:
        p_env = Path(env_dir)
        if p_env.is_file():
            return [p_env]
        cand_dirs.append(p_env)

    bdir = Path(bundle_dir)
    cand_dirs.extend(
        [
            bdir / "artifacts" / "models" / "crossmodal_peaktf",
            bdir / "models_crossmodal_peaktf",
            bdir / "crossmodal_peaktf",
            bdir / "artifacts" / "models" / "crossmodal_peaktf_v1",
        ]
    )
    for er in external_roots:
        ep = Path(er)
        cand_dirs.extend(
            [
                ep / "models_crossmodal_peaktf",
                ep / "crossmodal_peaktf",
                ep / "artifacts" / "models" / "crossmodal_peaktf",
            ]
        )

    fold_set = _parse_allowed_folds(allowed_folds)
    for d in cand_dirs:
        if not d.is_dir():
            continue
        all_pts = sorted(
            p
            for p in d.glob("crossmodal_peaktf_v1_*.pt")
            if p.is_file() and not any(bad in p.name.lower() for bad in ("dry", "tmp"))
        )
        if not all_pts:
            continue
        best_pts = [p for p in all_pts if "_last" not in p.name.lower()]
        use_pts = best_pts if best_pts else all_pts
        if fold_set is not None:
            filtered = [p for p in use_pts if _parse_fold_tag(p) in fold_set]
            return filtered
        return use_pts
    return []


def load_crossmodal_peaktf_model(
    ckpt_path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> CrossModalPeakTFv1:
    """Load one `CrossModalPeakTFv1` fp16/fp32/int8 checkpoint cleanly onto `device`."""
    from .int8_storage import load_checkpoint_auto

    dev = torch.device(device)
    ck = load_checkpoint_auto(Path(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"Invalid CrossModalPeakTFv1 checkpoint format: {ckpt_path}")
    cfg_d = ck.get("config") or {}
    cfg = CrossModalPeakTFConfig.from_dict(cfg_d)
    sd = ck.get("model_state_dict") or ck.get("model") or ck.get("state_dict")
    if not isinstance(sd, dict):
        raise ValueError(f"Missing model_state_dict in {ckpt_path}")

    model = CrossModalPeakTFv1(cfg)
    # Upcast fp16 checkpoint weights cleanly to fp32 master parameters (CUDA runs under fp16/bf16 autocast!)
    sd_clean = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd_clean, strict=True)
    # Guarantee exact fp32 Fourier frequencies (prevents tiny fp16 rounding drift from save_fp16_checkpoint)
    model.fourier_freq.copy_(
        (2.0 ** torch.arange(cfg.n_fourier_octaves, dtype=torch.float32)) * math.pi
    )
    model.to(dev)
    model.eval()
    return model


def load_crossmodal_peaktf_models(
    ckpt_paths: Sequence[Path | str],
    *,
    device: str | torch.device = "cpu",
) -> list[CrossModalPeakTFv1]:
    return [load_crossmodal_peaktf_model(p, device=device) for p in ckpt_paths]


@torch.inference_mode()
def score_crossmodal_peaktf_batch(
    models: Sequence[CrossModalPeakTFv1],
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    *,
    device: str | torch.device = "cpu",
    alpha_fp: float = 0.0,
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    cand_chunk: int = 1024,
    mol_chunk: int = 64,
    workers: int = 4,
    fp_cache: dict[str, np.ndarray] | None = None,
) -> tuple[list[dict[str, float]], list[dict[str, float]], list[dict[str, float]]]:
    """Batch-score molecules & Tier-1/Tier-2 candidate SMILES lists across a 1..6 model ensemble.

    Scores BOTH `normal` (`drop_inst_ce=False`) and `<UNK>`-masked (`drop_inst_ce=True`) views
    (`w_norm * norm + w_unk * unk`), defaulting to `alpha_fp = 0.0` (pure contrastive cosine)
    while returning all three per-molecule dicts `(cm_blend_mol, cm_cos_mol, cm_fp_cos_mol)`.
    """
    n_mols = len(mol_specs)
    blend_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    cos_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    fp_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    if not models or n_mols == 0:
        return blend_out, cos_out, fp_out

    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported()))
        else torch.float16
    )

    active_mols: list[int] = []
    mol_uniq_smis: list[list[str]] = [[] for _ in range(n_mols)]
    uniq_smis: list[str] = []
    smi_to_u: dict[str, int] = {}

    for mi in range(n_mols):
        if not mol_specs[mi] or not mol_cand_smis[mi]:
            continue
        seen_m: set[str] = set()
        lst_m: list[str] = []
        for s in mol_cand_smis[mi]:
            ss = str(s or "").strip()
            if not ss or ss in seen_m:
                continue
            seen_m.add(ss)
            lst_m.append(ss)
            if ss not in smi_to_u:
                smi_to_u[ss] = len(uniq_smis)
                uniq_smis.append(ss)
        if lst_m:
            mol_uniq_smis[mi] = lst_m
            active_mols.append(mi)

    if not active_mols or not uniq_smis:
        return blend_out, cos_out, fp_out

    # 1. Compute 4263-bit stereo-free packed FPs ONCE for all unique candidates
    uniq_fp_u8 = compute_fp4263_packed_batch(uniq_smis, workers=workers, fp_cache=fp_cache)  # [U, 533]
    n_u = len(uniq_smis)
    n_act = len(active_mols)
    mol_uids = [np.asarray([smi_to_u[s] for s in mol_uniq_smis[mi]], dtype=np.int64) for mi in active_mols]

    # Precompute L2-normalized candidate binary FPs once on CPU for aux fp_cos head
    fp_bits_all = np.unpackbits(uniq_fp_u8, axis=-1, bitorder="little")[..., :FP_TOTAL_BITS].astype(np.float32)
    fp_norms = np.linalg.norm(fp_bits_all, axis=-1, keepdims=True)
    u_fp_norm_cpu = torch.from_numpy(fp_bits_all / np.maximum(fp_norms, 1e-6))  # [U, 4263]
    del fp_bits_all, fp_norms

    # 2. Prepare both normal & <UNK>-masked spectrum tensors ONCE across all models
    max_peaks = int(models[0].cfg.max_peaks)
    act_specs = [mol_specs[mi] for mi in active_mols]
    views: list[tuple[float, tuple[np.ndarray, ...]]] = []
    w_sum = 0.0
    if float(w_norm) > 0.0:
        views.append(
            (
                float(w_norm),
                prepare_molecule_spectra_tensors(
                    act_specs, max_acqs=max_acqs, max_peaks=max_peaks, drop_inst_ce=False
                ),
            )
        )
        w_sum += float(w_norm)
    if float(w_unk) > 0.0:
        views.append(
            (
                float(w_unk),
                prepare_molecule_spectra_tensors(
                    act_specs, max_acqs=max_acqs, max_peaks=max_peaks, drop_inst_ce=True
                ),
            )
        )
        w_sum += float(w_unk)
    if w_sum <= 0.0:
        views.append(
            (
                1.0,
                prepare_molecule_spectra_tensors(
                    act_specs, max_acqs=max_acqs, max_peaks=max_peaks, drop_inst_ce=False
                ),
            )
        )
        w_sum = 1.0

    acc_blend = [np.zeros(len(mol_uids[ai]), dtype=np.float64) for ai in range(n_act)]
    acc_cos = [np.zeros(len(mol_uids[ai]), dtype=np.float64) for ai in range(n_act)]
    acc_fp = [np.zeros(len(mol_uids[ai]), dtype=np.float64) for ai in range(n_act)]

    # 3. Evaluate each fold model in ensemble (encoding unique candidates ONCE per model!)
    for mdl in models:
        mdl.eval()
        # Encode all unique candidate molecules in chunks
        u_emb_parts: list[torch.Tensor] = []
        for s in range(0, n_u, cand_chunk):
            c_u8 = torch.from_numpy(uniq_fp_u8[s : s + cand_chunk]).to(dev)
            ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
            with ctx:
                fp_t = mdl.unpack_fp(c_u8, amp_dtype if use_amp else torch.float32)
                emb = mdl.encode_molecules(fp_t).float()
            u_emb_parts.append(emb.cpu())
        u_emb_cpu = torch.cat(u_emb_parts, dim=0)  # [U, E] float32

        # Encode spectra for each view (`norm` and/or `<UNK>`)
        view_se: list[tuple[float, torch.Tensor, torch.Tensor]] = []
        for vw, (pk_q, ln_q, mt_q, ad_q, in_q, vl_q) in views:
            se_parts: list[torch.Tensor] = []
            fp_parts: list[torch.Tensor] = []
            for s in range(0, n_act, mol_chunk):
                e = min(n_act, s + mol_chunk)
                ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
                with ctx:
                    se_b, fpl_b = mdl.encode_molecule_spectra(
                        torch.from_numpy(pk_q[s:e]).to(dev),
                        torch.from_numpy(ln_q[s:e]).to(dev),
                        torch.from_numpy(mt_q[s:e]).to(dev),
                        torch.from_numpy(ad_q[s:e]).to(dev),
                        torch.from_numpy(in_q[s:e]).to(dev),
                        torch.from_numpy(vl_q[s:e]).to(dev),
                    )
                se_parts.append(se_b.float().cpu())
                fp_prob = torch.sigmoid(fpl_b.float().cpu())
                fp_pn = fp_prob / fp_prob.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                fp_parts.append(fp_pn)
            view_se.append((vw / w_sum, torch.cat(se_parts, dim=0), torch.cat(fp_parts, dim=0)))

        # Score each molecule's candidates under this model
        for ai in range(n_act):
            uids = mol_uids[ai]
            c_emb = u_emb_cpu[uids]
            c_fpn = u_fp_norm_cpu[uids]
            sc_cos_m = np.zeros(len(uids), dtype=np.float64)
            sc_fp_m = np.zeros(len(uids), dtype=np.float64)
            for v_weight, se_all, fpp_all in view_se:
                sc_cos_m += v_weight * (c_emb @ se_all[ai]).numpy().astype(np.float64)
                sc_fp_m += v_weight * (c_fpn @ fpp_all[ai]).numpy().astype(np.float64)

            if float(alpha_fp) == 0.0:
                sc_bl_m = sc_cos_m
            elif len(uids) > 1:
                zc = (sc_cos_m - sc_cos_m.mean()) / max(float(sc_cos_m.std()), 1e-8)
                zf = (sc_fp_m - sc_fp_m.mean()) / max(float(sc_fp_m.std()), 1e-8)
                sc_bl_m = zc + float(alpha_fp) * zf
            else:
                sc_bl_m = sc_cos_m + float(alpha_fp) * sc_fp_m

            acc_cos[ai] += sc_cos_m
            acc_fp[ai] += sc_fp_m
            acc_blend[ai] += sc_bl_m

    inv_m = 1.0 / float(len(models))
    for ai, mi in enumerate(active_mols):
        smis_m = mol_uniq_smis[mi]
        bl_arr = acc_blend[ai] * inv_m
        cs_arr = acc_cos[ai] * inv_m
        fp_arr = acc_fp[ai] * inv_m
        blend_out[mi] = {s: float(v) for s, v in zip(smis_m, bl_arr) if math.isfinite(float(v))}
        cos_out[mi] = {s: float(v) for s, v in zip(smis_m, cs_arr) if math.isfinite(float(v))}
        fp_out[mi] = {s: float(v) for s, v in zip(smis_m, fp_arr) if math.isfinite(float(v))}

    return blend_out, cos_out, fp_out


# ===========================================================================
# 6. Leader-Safe Asymmetric RRF (`w_top=0.25 / w_mid=0.75`, Variant-M Style)
# ===========================================================================
def apply_crossmodal_leader_safe_rrf(
    base_scores: np.ndarray,
    cm_scores: np.ndarray,
    *,
    is_locked_r1: bool = False,
    w_top: float = 0.25,
    w_mid: float = 0.75,
    k_rrf: float = 10.0,
    r1_margin_guard: float = 0.35,
) -> tuple[np.ndarray, list[int], dict[str, Any]]:
    """Apply Leader-Safe Asymmetric RRF preserving confident Rank-1 while lifting true #2-#5 isomers.

    - Hard-locks Rank #1 whenever `is_locked_r1=True` (C1 anchor / `s10 >= lib_lock_tau` / `hc1_protect`)
      or `w_top <= 0.0`.
    - For Rank #1 competition, uses conservative top weight `w_top` (`0.25`) AND `r1_margin_guard` (`0.35` SD):
      a challenger `c_best` swaps into Rank #1 ONLY if `rrf_top[c_best] > rrf_top[leader]` AND EITHER:
        (a) `base_margin_z < r1_margin_guard` (Stage-5 / E2-Ortho leader margin is small/uncertain), OR
        (b) `base_rank[c_best] == 2` AND `cm_rank[c_best] == 1` AND
            `(cm_z[c_best] - cm_z[leader]) >= max(1.5, 4.0 * r1_margin_guard)` AND `base_margin_z < 1.5`
            (CrossModal strongly promotes base Rank #2 to #1 with overwhelming z-margin).
    - For Ranks `#2..#N`, applies stronger mid-rank RRF weight `w_mid` (`0.75`):
      `rrf_mid[i] = 1/(k_rrf + r_base[i]) + w_mid/(k_rrf + r_cm[i])`.
    - Reassigns the exact sorted `base_scores` multiset (`slots = sort(base_scores)[::-1]`) onto `new_ord`
      so downstream Stage-10A / Stage-9 / C3-judge margin distributions stay 100% scale-invariant.
    """
    sc = np.asarray(base_scores, dtype=np.float32)
    cm = np.asarray(cm_scores, dtype=np.float64)
    n = len(sc)
    base_ord = [int(i) for i in np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="stable")]
    diag: dict[str, Any] = {
        "applied": False,
        "r1_swapped": False,
        "n_rank_changes": 0,
        "base_margin_z": 0.0,
        "cm_z_margin": 0.0,
    }
    if n < 2:
        return sc.copy(), base_ord, diag

    fin_b = np.isfinite(sc)
    fin_c = np.isfinite(cm)
    if int(fin_b.sum()) < 2 or int(fin_c.sum()) < 2:
        return sc.copy(), base_ord, diag
    cm_std = float(np.std(cm[fin_c]))
    if cm_std <= 1e-8:
        return sc.copy(), base_ord, diag

    k = max(float(k_rrf), 1.0)
    base_scale = max(float(np.std(sc[fin_b])), 1e-4)
    i0 = base_ord[0]
    i1 = base_ord[1]
    base_margin_z = float(sc[i0] - sc[i1]) / base_scale

    # 1-based base ranks and CrossModal ranks (missing CM candidates sink to rank n)
    r_base = np.empty(n, dtype=np.int32)
    for rk, idx in enumerate(base_ord, 1):
        r_base[idx] = rk

    cm_ord = [int(i) for i in np.argsort(-np.where(fin_c, cm, -1e18), kind="stable")]
    r_cm = np.empty(n, dtype=np.int32)
    for rk, idx in enumerate(cm_ord, 1):
        r_cm[idx] = rk if fin_c[idx] else n

    cm_mean = float(np.mean(cm[fin_c]))
    cm_z = np.where(fin_c, (cm - cm_mean) / cm_std, -3.0)

    # 1. Leader-safe Rank-1 decision using conservative `w_top` + `r1_margin_guard`
    r1_idx = i0
    best_cm_z_margin = 0.0
    if (not is_locked_r1) and float(w_top) > 0.0:
        rrf_top = (1.0 / (k + r_base)) + (float(w_top) / (k + r_cm))
        # Find best non-leader challenger under rrf_top (tie-break by better base rank)
        c_best = max(
            (i for i in range(n) if i != i0),
            key=lambda i: (float(rrf_top[i]), -int(r_base[i])),
        )
        best_cm_z_margin = float(cm_z[c_best] - cm_z[i0])
        if float(rrf_top[c_best]) > float(rrf_top[i0]) + 1e-12:
            guard = float(r1_margin_guard)
            small_base_margin = (guard <= 0.0) or (base_margin_z < guard)
            strong_r2_override = (
                int(r_base[c_best]) == 2
                and int(r_cm[c_best]) == 1
                and best_cm_z_margin >= max(1.5, 4.0 * max(guard, 0.0))
                and base_margin_z < 1.5
            )
            if small_base_margin or strong_r2_override:
                r1_idx = c_best

    # 2. Asymmetric mid-rank RRF (`w_mid`) on remaining Ranks #2..#N
    rem_idxs = [i for i in base_ord if i != r1_idx]
    w_m = max(float(w_mid), 0.0)
    rrf_mid = (1.0 / (k + r_base)) + (w_m / (k + r_cm))
    rem_idxs.sort(key=lambda i: (-float(rrf_mid[i]), int(r_base[i])))
    new_ord = [r1_idx] + rem_idxs

    # 3. Slot-preserving score reassignment (exact sorted multiset preserved!)
    slots = np.sort(np.where(fin_b, sc, -1e9))[::-1].astype(np.float32)
    out = sc.copy()
    for pos_i, orig_idx in enumerate(new_ord):
        out[orig_idx] = slots[pos_i]

    diag["applied"] = True
    diag["r1_swapped"] = bool(r1_idx != i0)
    diag["n_rank_changes"] = int(sum(1 for a, b in zip(base_ord, new_ord) if a != b))
    diag["base_margin_z"] = float(base_margin_z)
    diag["cm_z_margin"] = float(best_cm_z_margin)
    return out, new_ord, diag


__all__ = [
    "ADDUCT_ALIASES",
    "ADDUCT_SPEC",
    "ADDUCT_TO_ID",
    "ADDUCT_UNK_NEG",
    "ADDUCT_UNK_POS",
    "CrossModalPeakTFConfig",
    "CrossModalPeakTFv1",
    "FP_MACCS_BITS",
    "FP_MORGAN2_BITS",
    "FP_MORGAN3_BITS",
    "FP_PACKED_BYTES",
    "FP_TOTAL_BITS",
    "INST_UNK",
    "MODE_NEG",
    "MODE_POS",
    "MODE_UNK",
    "MoleculeResidualMLP",
    "NUM_ADDUCTS",
    "NUM_INSTRUMENTS",
    "SDPATransformerBlock",
    "apply_crossmodal_leader_safe_rrf",
    "compute_fp4263_packed_batch",
    "compute_fp4263_single",
    "discover_crossmodal_peaktf_ckpts",
    "encode_adduct_cm",
    "encode_instrument_cm",
    "encode_mode_cm",
    "encode_single_spectrum_features",
    "load_crossmodal_peaktf_model",
    "load_crossmodal_peaktf_models",
    "prepare_molecule_spectra_tensors",
    "score_crossmodal_peaktf_batch",
    "unpack_fp4263_torch",
]
