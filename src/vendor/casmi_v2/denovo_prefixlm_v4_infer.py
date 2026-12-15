"""Kaggle T4 (`sm_75`) Safe Inference Module for Clean-Room MIT `DeNovo-PrefixLM-V4` (~84.1M).

Design & Safety Guarantees:
  - **Zero `flex_attention` / Triton runtime dependency**: ALWAYS uses eager
    `F.scaled_dot_product_attention` with explicit boolean Prefix-LM attention masks
    (bidirectional over spectrum prefix `[0, prefix_end)`, strictly causal over target
    tokens `[prefix_end, L)`) — mathematically identical (`< 1e-5` fp32 logit parity) to
    the `flex_attention` training backbone in `scripts/train_denovo_prefixlm_v4_ddp.py`.
  - **Kaggle T4 (`sm_75`) + Ampere/Blackwell (`sm_80+`) + CPU Safe**:
    - Auto-selects `fp16` on CUDA `sm_75` (`capability[0] < 8`), `bf16` on CUDA `sm_80+` /
      ROCm HIP, and `fp32` on CPU (`resolve_v4_infer_dtype`).
    - All `RMSNorm`, `RoPE` phase arithmetic, `log_softmax`, and beam-search score
      accumulation run in `fp32` (never overflowing `fp16`).
    - All inference runs under `torch.no_grad()`.
  - **Transparent `int8` Storage Loading**:
    - Loads uncompressed full training checkpoints (stripping training-only `nextlat.*`
      keys), lightweight `bf16`/`fp16` inference checkpoints, AND `__int8_storage_v1__`
      packed `~90 MB` checkpoints via `load_checkpoint_maybe_int8`.
  - **Fast Cached-Prefix Decoding & Union Cross-Scoring**:
    - `build_v4_prefixes_from_spectra(...)`: exact 136-dim peak physics + neutral losses +
      cross-CE breakdown curves + polar/monomer acquisition ordering + `mask_inst_ce=True`
      `<UNK>` view freebie directly from Kaggle/CASMI spectrum dicts or `test.parquet`.
    - `generate_v4_beams(...)`: batched KV-cached beam search (normal + `<UNK>` views),
      canonical neutral single-component SMILES + `20 ppm / 0.005 Da` precursor mass gate.
    - `score_v4_union(...)`: `~20×` faster prefix-KV-cached teacher-forced `p2s` (normal +
      `<UNK>` views) AND `s2p` reverse scoring on ANY union candidate pool (`v4 ∪ l11 ∪ dv3 ∪ his[m]`).

License: MIT (100% clean-room Path-A Sovereign implementation).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .int8_storage import load_checkpoint_maybe_int8

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    Chem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    rdMolStandardize = None  # type: ignore[assignment]
    HAS_RDKIT = False


# ===========================================================================
# 1. Unified Vocabulary & Chemistry / Adduct Constants (VOCAB_SIZE = 3200)
#    Bit-exact parity with `scripts/train_denovo_prefixlm_v4_ddp.py` &
#    `scripts/pack_denovo_v4_data.py`.
# ===========================================================================
VOCAB_SIZE: int = 3200  # 50 * 64 (Tensor Core aligned)

TOK_PAD: int = 0
TOK_BOS: int = 1
TOK_EOS: int = 2
TOK_UNK: int = 3
TOK_SEP: int = 4
TOK_ACQ: int = 5
TOK_PK: int = 6
TOK_P2S: int = 7
TOK_S2P: int = 8
TOK_PRIOR: int = 9
TOK_MASS: int = 10
TOK_FORM: int = 11
TOK_BAR: int = 12
TOK_RAMP: int = 13
TOK_SOFTFP: int = 14

ASCII_BASE: int = 16  # 16..110 (95 printable ASCII 32..126)
ADDUCT_BASE: int = 111  # 111..134 (24 adducts)
INST_BASE: int = 135  # 135..142 (8 instruments: 0=UNK .. 7=OTHER)
MODE_BASE: int = 143  # 143..145 (0=NEG, 1=POS, 2=UNK)
CE_BASE: int = 146  # 146..187 (0=UNK, 1..41 = 0..200 eV in 5 eV steps)
IT_BASE: int = 188  # 188..195 (8 log2 intensity bins: 0 weakest .. 7 base peak)
WHOLE_BASE: int = 196  # 196..1695 (0..1499 Da & single-token formula counts)
MILLI_BASE: int = 1696  # 1696..2695 (0..999 mDa)

ELECTRON_MASS_DA: float = 0.00054857990907
ENVEDA_POS_MZ_SHIFT_DA: float = -ELECTRON_MASS_DA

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
    "[M+CH2O2-H]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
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

ADDUCT_ORDER_RANK: tuple[int, ...] = (
    0, 2, 5, 3, 4, 6, 7, 8, 10, 11,  # pos (0=[M+H]+ best)
    0, 2, 3, 4, 5, 6, 8, 10,          # neg (10=[M-H]- best)
    7, 7, 6, 11, 9, 9,
)

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_CE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def encode_mode(val: Any) -> int:
    if val is None:
        return MODE_UNK
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv > 0:
            return MODE_POS
        if iv <= 0:
            return MODE_NEG
    s = str(val).strip().lower()
    if s.startswith("pos") or s in ("+", "1"):
        return MODE_POS
    if s.startswith("neg") or s in ("-", "-1", "0"):
        return MODE_NEG
    return MODE_UNK


def encode_instrument(inst: Any, source_hint: str = "") -> int:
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


def encode_adduct(adduct: Any, mode_id: int) -> int:
    s = str(adduct or "").strip()
    if s:
        canon = ADDUCT_ALIASES.get(s, s)
        aid = ADDUCT_TO_ID.get(canon)
        if aid is not None:
            return aid
    return ADDUCT_UNK_POS if mode_id != MODE_NEG else ADDUCT_UNK_NEG


def parse_ce(ce_ev_list: Any, ce_orig: Any = None, ce_units: Any = None) -> tuple[float, int]:
    """Return `(mean_ce_ev_or_-1.0, is_ramp_0_or_1)` matching `pack_denovo_v4_data.py`."""
    vals: list[float] = []
    if ce_ev_list is not None:
        if isinstance(ce_ev_list, (list, tuple, np.ndarray)):
            for x in ce_ev_list:
                try:
                    fx = float(x)
                    if math.isfinite(fx) and 0.0 <= fx <= 500.0:
                        vals.append(fx)
                except (TypeError, ValueError):
                    pass
        else:
            try:
                fx = float(ce_ev_list)
                if math.isfinite(fx) and 0.0 <= fx <= 500.0:
                    vals.append(fx)
            except (TypeError, ValueError):
                pass
    if not vals and ce_orig is not None:
        units = str(ce_units or "").strip().lower()
        s = str(ce_orig).strip()
        if s and (units in ("ev", "v", "") or "ev" in s.lower()):
            if "%" not in s and "nce" not in units and "nce" not in s.lower():
                for m in _CE_NUM_RE.findall(s):
                    fx = float(m)
                    if 0.0 <= fx <= 500.0:
                        vals.append(fx)
    if not vals:
        return -1.0, 0
    is_ramp = 1 if (len(vals) > 1 and (max(vals) - min(vals)) > 1e-3) else 0
    mean_ev = float(np.clip(np.mean(vals), 0.0, 200.0))
    return mean_ev, is_ramp


def clean_and_quantize_peaks(
    mzs: np.ndarray | Sequence[float] | None,
    its: np.ndarray | Sequence[float] | None,
    *,
    mz_shift: float = 0.0,
    max_peaks: int = 128,
    min_rel_it: float = 1e-4,
    min_peaks: int = 3,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Filter, shift, base-peak normalize, keep top-K, sort by m/z, quantize to `(u32, u16)`."""
    if mzs is None or its is None or len(mzs) == 0 or len(mzs) != len(its):
        return None
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    if mz_shift != 0.0:
        mz = mz + mz_shift
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.5) & (mz < 1499.5) & (it > 0.0)
    if int(ok.sum()) < min_peaks:
        return None
    mz = mz[ok]
    it = it[ok]
    max_it = float(it.max())
    if max_it <= 0.0:
        return None
    rel = it / max_it
    keep = rel >= min_rel_it
    if int(keep.sum()) < min_peaks:
        return None
    mz = mz[keep]
    rel = rel[keep]
    if len(mz) > max_peaks:
        top_idx = np.argpartition(rel, -max_peaks)[-max_peaks:]
        mz = mz[top_idx]
        rel = rel[top_idx]
    order = np.argsort(mz, kind="mergesort")
    mz = mz[order]
    rel = rel[order]
    mz_q = np.clip(np.rint(mz * 10000.0), 1, 14_995_000).astype(np.uint32)
    it_q = np.clip(np.rint(rel * 65535.0), 1, 65535).astype(np.uint16)
    return mz_q, it_q


def implied_neutral_mass(prec_mz: float, adduct_id: int) -> float:
    aid = int(adduct_id) if 0 <= int(adduct_id) < len(ADDUCT_SPEC) else ADDUCT_UNK_POS
    _, mult_n, charge_z, dm, _ = ADDUCT_SPEC[aid]
    return (charge_z * float(prec_mz) - dm) / mult_n


def encode_mass_pair(val: float) -> tuple[int, int]:
    v = max(0.0, min(1499.999, float(val)))
    w = int(v)
    m = int(round((v - w) * 1000.0))
    if m >= 1000:
        w = min(w + 1, 1499)
        m = 0
    return WHOLE_BASE + w, MILLI_BASE + m


def encode_ce_token(ce_ev: float) -> int:
    if ce_ev < 0.0 or not math.isfinite(ce_ev):
        return CE_BASE  # UNK
    b = int(round(max(0.0, min(200.0, float(ce_ev))) / 5.0))
    return CE_BASE + 1 + min(b, 40)


def encode_it_token(rel_it: float) -> int:
    b = int(math.floor(7.0 + math.log2(max(float(rel_it), 1e-4))))
    return IT_BASE + max(0, min(7, b))


def encode_ascii_tokens(s: str) -> list[int]:
    out: list[int] = []
    for ch in s:
        o = ord(ch)
        if 32 <= o <= 126:
            out.append(ASCII_BASE + (o - 32))
        else:
            out.append(TOK_UNK)
    return out


def encode_formula_tokens(formula: str) -> list[int]:
    """Encode Hill formula using single WHOLE tokens for element counts."""
    out: list[int] = []
    for elem, cnt_s in _FORMULA_TOKEN_RE.findall(formula):
        for ch in elem:
            out.append(ASCII_BASE + (ord(ch) - 32))
        cnt = int(cnt_s) if cnt_s else 1
        out.append(WHOLE_BASE + min(max(cnt, 0), 1499))
    return out


def encode_struct_target(formula: str, canon_smiles: str) -> list[int]:
    return [TOK_FORM] + encode_formula_tokens(formula) + [TOK_BAR] + encode_ascii_tokens(canon_smiles) + [TOK_EOS]


def encode_smiles_only_target(canon_smiles: str) -> list[int]:
    """Encode SMILES-only causal target `[<SMILES> EOS]` used when formula is conditioned in prefix."""
    return encode_ascii_tokens(canon_smiles) + [TOK_EOS]


def decode_struct_target(toks: Sequence[int], *, formula_in_prefix: bool = False) -> tuple[str, str]:
    """Decode generated causal target `[FORM ... BAR <SMILES> EOS]` OR `[<SMILES> EOS]` -> `(formula_str, smiles_str)`."""
    form_parts: list[str] = []
    smi_chars: list[str] = []
    has_bar = any(int(t) == TOK_BAR for t in toks)
    in_smiles = bool(formula_in_prefix and not has_bar)
    for t_raw in toks:
        t = int(t_raw)
        if t == TOK_EOS:
            break
        if t in (TOK_PAD, TOK_BOS, TOK_SEP, TOK_FORM):
            continue
        if t == TOK_BAR:
            in_smiles = True
            continue
        if not in_smiles:
            if ASCII_BASE <= t < ASCII_BASE + 95:
                form_parts.append(chr(32 + (t - ASCII_BASE)))
            elif WHOLE_BASE <= t < WHOLE_BASE + 1500:
                cnt = t - WHOLE_BASE
                if cnt != 1:
                    form_parts.append(str(cnt))
        else:
            if ASCII_BASE <= t < ASCII_BASE + 95:
                smi_chars.append(chr(32 + (t - ASCII_BASE)))
    return "".join(form_parts), "".join(smi_chars)


# ===========================================================================
# 2. On-the-Fly Continuous Peak Physics Features (PHYS_DIM = 136)
# ===========================================================================
PHYS_DIM: int = 136

_MZ_PERIODS: np.ndarray = np.geomspace(0.002, 5000.0, 16).astype(np.float64)
_NL_PERIODS: np.ndarray = np.geomspace(0.002, 1000.0, 12).astype(np.float64)
_GAP_PERIODS: np.ndarray = np.geomspace(0.002, 200.0, 8).astype(np.float64)
_TWO_PI: float = 2.0 * math.pi

_COMMON_NL_DA: np.ndarray = np.array(
    [
        14.015650, 15.994915, 16.031300, 17.026549, 18.010565,
        26.015650, 27.010899, 27.994915, 28.031300, 30.010565,
        32.026215, 42.010565, 43.989829, 46.005479, 162.052823,
    ],
    dtype=np.float64,
)
_NL_SIGMA_DA: float = 0.008
_ISO_13C: float = 1.003355
_ISO_34S: float = 1.995796
_ISO_37CL: float = 1.997050
_ISO_81BR: float = 1.997954
_ISO_TOL: float = 0.008


def _fourier_encode(x: np.ndarray, periods: np.ndarray) -> np.ndarray:
    phase = (_TWO_PI * x[..., None]) / periods[None, :]
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=-1).astype(np.float32)


def _fill_mass_only_physics(
    vals: np.ndarray,
    valid: np.ndarray,
    positions: list[int],
    mass_val: float,
    role_idx: int,
    summary_4: tuple[float, float, float, float] | None = None,
) -> None:
    if not positions:
        return
    m_arr = np.array([mass_val], dtype=np.float64)
    fw = _fourier_encode(m_arr, _MZ_PERIODS)[0]
    md = mass_val - round(mass_val)
    md_per = md / max(mass_val, 1.0)
    k_val = mass_val * (14.0 / 14.015650)
    k_def = k_val - round(k_val)
    lm = math.log1p(max(mass_val, 0.0)) / 7.0
    parity = float(int(round(mass_val)) & 1)

    for p in positions:
        vals[p, 0:32] = fw
        valid[p, 0:32] = True
        vals[p, 102] = md
        vals[p, 103] = md_per
        vals[p, 104] = k_def
        vals[p, 105] = lm
        vals[p, 106] = parity
        vals[p, 107 + role_idx] = 1.0
        valid[p, 102:110] = True
        if summary_4 is not None:
            vals[p, 124:128] = summary_4
            valid[p, 124:128] = True


def compute_acq_peak_physics(
    mzs: np.ndarray,
    rel_its: np.ndarray,
    prec_mz: float,
    n_acqs: int,
    block_idx: int,
    has_both_pols: bool,
    ce_ev: float,
    prev_blocks: list[tuple[np.ndarray, np.ndarray, float, int]],
    mode_id: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Vectorized `[P, 136]` continuous physics features + valid mask for one acquisition block."""
    P = len(mzs)
    vals = np.zeros((P, PHYS_DIM), dtype=np.float32)
    valid = np.zeros((P, PHYS_DIM), dtype=np.bool_)
    if P == 0:
        return vals, valid, (0.0, 0.0, 0.0, math.log1p(n_acqs) / 2.5)

    # 1. m/z Fourier [0:32]
    vals[:, 0:32] = _fourier_encode(mzs, _MZ_PERIODS)
    valid[:, 0:32] = True

    # 2. Neutral loss (prec - mz) Fourier [32:56]
    nl = prec_mz - mzs
    vals[:, 32:56] = _fourier_encode(nl, _NL_PERIODS)
    valid[:, 32:56] = True

    # 3. Adjacent peak gap Fourier [56:72]
    gaps = np.empty(P, dtype=np.float64)
    gaps[0] = 0.0
    if P > 1:
        gaps[1:] = mzs[1:] - mzs[:-1]
    vals[:, 56:72] = _fourier_encode(gaps, _GAP_PERIODS)
    valid[:, 56:72] = True
    valid[0, 56:72] = False

    # 4. 15 common NL indicators from precursor [72:87]
    nl_diff = np.abs(nl[:, None] - _COMMON_NL_DA[None, :])
    vals[:, 72:87] = np.exp(-0.5 * (nl_diff / _NL_SIGMA_DA) ** 2).astype(np.float32)
    valid[:, 72:87] = True

    # 5. Pairwise peak diffs for earlier-peak NL counts [87:102] & isotopes [110:118]
    diff_mat = mzs[:, None] - mzs[None, :]
    lower_mask = np.tril(np.ones((P, P), dtype=np.bool_), k=-1)
    pos_diffs = np.where(lower_mask, diff_mat, -1e6)
    for k_nl, d_nl in enumerate(_COMMON_NL_DA):
        hits = np.abs(pos_diffs - d_nl) <= _NL_SIGMA_DA
        vals[:, 87 + k_nl] = (np.log1p(hits.sum(axis=1)) / 2.0).astype(np.float32)
    valid[:, 87:102] = True

    # 6. Exact mass defect, Kendrick CH2, log mass, N-rule, role=peak [102:110]
    rnd = np.rint(mzs)
    md = mzs - rnd
    k_val = mzs * (14.0 / 14.015650)
    k_def = k_val - np.rint(k_val)
    vals[:, 102] = md.astype(np.float32)
    vals[:, 103] = (md / np.maximum(mzs, 1.0)).astype(np.float32)
    vals[:, 104] = k_def.astype(np.float32)
    vals[:, 105] = (np.log1p(mzs) / 7.0).astype(np.float32)
    vals[:, 106] = (rnd.astype(np.int64) & 1).astype(np.float32)
    vals[:, 107] = 1.0
    valid[:, 102:110] = True

    # 7. Isotope cluster features [110:118]
    fwd_diff = -diff_mat
    upper_mask = np.triu(np.ones((P, P), dtype=np.bool_), k=1)
    fwd_pos = np.where(upper_mask, fwd_diff, -1e6)

    m1_hits = np.abs(fwd_pos - _ISO_13C) <= _ISO_TOL
    has_m1 = m1_hits.any(axis=1)
    m1_it = np.where(m1_hits, rel_its[None, :], 0.0).max(axis=1)
    m1_ratio = np.where(has_m1, m1_it / np.maximum(rel_its, 1e-4), 0.0)
    implied_c = np.clip(m1_ratio / 0.0107, 0.0, 60.0) / 60.0

    is_m1_sat = (np.abs(pos_diffs - _ISO_13C) <= _ISO_TOL).any(axis=1)

    s34_hits = np.abs(fwd_pos - _ISO_34S) <= _ISO_TOL
    cl37_hits = np.abs(fwd_pos - _ISO_37CL) <= _ISO_TOL
    br81_hits = np.abs(fwd_pos - _ISO_81BR) <= _ISO_TOL
    m2_hits = s34_hits | cl37_hits | br81_hits
    m2_it = np.where(m2_hits, rel_its[None, :], 0.0).max(axis=1)
    m2_ratio = np.where(m2_hits.any(axis=1), np.log1p(m2_it / np.maximum(rel_its, 1e-4)), 0.0)

    vals[:, 110] = has_m1.astype(np.float32)
    vals[:, 111] = np.log1p(np.clip(m1_ratio, 0.0, 10.0)).astype(np.float32)
    vals[:, 112] = implied_c.astype(np.float32)
    vals[:, 113] = is_m1_sat.astype(np.float32)
    vals[:, 114] = s34_hits.any(axis=1).astype(np.float32)
    vals[:, 115] = cl37_hits.any(axis=1).astype(np.float32)
    vals[:, 116] = br81_hits.any(axis=1).astype(np.float32)
    vals[:, 117] = m2_ratio.astype(np.float32)
    valid[:, 110:118] = True

    # 8. Intensity & Spectral Summary [118:128]
    tic = float(rel_its.sum()) + 1e-12
    probs = rel_its / tic
    entropy = float(-(probs * np.log(np.maximum(probs, 1e-12))).sum())
    share_hi = float(probs[mzs >= 0.5 * prec_mz].sum())
    log_p = math.log1p(P) / 5.0
    log_acqs = math.log1p(n_acqs) / 2.5

    order_it = np.argsort(-rel_its)
    rank_norm = np.empty(P, dtype=np.float32)
    rank_norm[order_it] = np.arange(P, dtype=np.float32) / max(P, 1)
    stronger = np.zeros(P, dtype=np.float32)
    sorted_p = probs[order_it]
    cum_strong = np.cumsum(sorted_p) - sorted_p
    stronger[order_it] = cum_strong.astype(np.float32)

    vals[:, 118] = rel_its.astype(np.float32)
    vals[:, 119] = (np.log1p(100.0 * rel_its) / 5.0).astype(np.float32)
    vals[:, 120] = rank_norm
    vals[:, 121] = stronger
    vals[:, 122] = np.cumsum(probs).astype(np.float32)
    vals[:, 123] = np.clip(mzs / max(prec_mz, 1.0), 0.0, 2.0).astype(np.float32)
    vals[:, 124] = entropy / 5.0
    vals[:, 125] = log_p
    vals[:, 126] = share_hi
    vals[:, 127] = log_acqs
    valid[:, 118:128] = True

    # 9. Cross-Acquisition CE Breakdown Curve [128:136]
    prev_match = np.zeros(P, dtype=np.float32)
    prev_it_last = np.zeros(P, dtype=np.float32)
    prev_ratio = np.zeros(P, dtype=np.float32)
    prev_dce = np.zeros(P, dtype=np.float32)
    match_cnt = np.zeros(P, dtype=np.float32)
    max_it_all = rel_its.astype(np.float32).copy()
    has_prev_ce = np.zeros(P, dtype=np.bool_)

    for pb_mzs, pb_its, pb_ce, pb_mode in prev_blocks:
        if pb_mode != mode_id or len(pb_mzs) == 0:
            continue
        idx = np.searchsorted(pb_mzs, mzs)
        idx_l = np.clip(idx - 1, 0, len(pb_mzs) - 1)
        idx_r = np.clip(idx, 0, len(pb_mzs) - 1)
        dl = np.abs(pb_mzs[idx_l] - mzs)
        dr = np.abs(pb_mzs[idx_r] - mzs)
        best_i = np.where(dl <= dr, idx_l, idx_r)
        best_d = np.minimum(dl, dr)
        hit = best_d <= 0.01
        if hit.any():
            hit_its = pb_its[best_i]
            prev_match[hit] = 1.0
            prev_it_last[hit] = hit_its[hit].astype(np.float32)
            prev_ratio[hit] = np.log((rel_its[hit] + 1e-3) / (hit_its[hit] + 1e-3)).astype(np.float32)
            match_cnt[hit] += 1.0
            max_it_all[hit] = np.maximum(max_it_all[hit], hit_its[hit].astype(np.float32))
            if ce_ev >= 0.0 and pb_ce >= 0.0:
                prev_dce[hit] = float(np.clip((ce_ev - pb_ce) / 50.0, -3.0, 3.0))
                has_prev_ce[hit] = True

    vals[:, 128] = prev_match
    vals[:, 129] = prev_it_last
    vals[:, 130] = prev_ratio
    vals[:, 131] = prev_dce
    vals[:, 132] = match_cnt / 9.0
    vals[:, 133] = max_it_all
    vals[:, 134] = 1.0 if has_both_pols else 0.0
    vals[:, 135] = float(block_idx) / max(n_acqs, 1)
    valid[:, 128:136] = True
    valid[:, 131] = has_prev_ce

    return vals, valid, (entropy / 5.0, log_p, share_hi, log_acqs)


# ===========================================================================
# 3. Acquisition Selector & Sequence Builders (P2S / S2P)
# ===========================================================================
def select_acquisitions(
    sp_indices: np.ndarray | Sequence[int],
    spec_mode: np.ndarray | Sequence[int],
    spec_adduct_id: np.ndarray | Sequence[int],
    spec_ce_ev: np.ndarray | Sequence[float],
    max_acqs: int = 9,
) -> list[int]:
    """Deterministic polar/monomer acquisition selector matching `train_denovo_prefixlm_v4_ddp.py`."""
    sp_arr = [int(i) for i in sp_indices]
    if not sp_arr:
        return []

    pos_idx = [i for i in sp_arr if int(spec_mode[i]) == MODE_POS]
    neg_idx = [i for i in sp_arr if int(spec_mode[i]) == MODE_NEG]
    unk_idx = [i for i in sp_arr if int(spec_mode[i]) not in (MODE_POS, MODE_NEG)]

    def _rank_list(idxs: list[int]) -> list[int]:
        if len(idxs) <= 1:
            return idxs
        idxs_sorted = sorted(
            idxs,
            key=lambda i: (
                ADDUCT_ORDER_RANK[int(spec_adduct_id[i])] if 0 <= int(spec_adduct_id[i]) < len(ADDUCT_ORDER_RANK) else 9,
                0 if float(spec_ce_ev[i]) >= 0.0 else 1,
                float(spec_ce_ev[i]),
            ),
        )
        if len(idxs_sorted) <= 3:
            return idxs_sorted
        spread: list[int] = []
        lo, hi = 0, len(idxs_sorted) - 1
        pick_lo = True
        while lo <= hi:
            if pick_lo:
                spread.append(idxs_sorted[lo])
                lo += 1
            else:
                spread.append(idxs_sorted[hi])
                hi -= 1
            pick_lo = not pick_lo
        return spread

    pos_r = _rank_list(pos_idx)
    neg_r = _rank_list(neg_idx)

    out: list[int] = []
    pi = ni = 0
    while len(out) < max_acqs and (pi < len(pos_r) or ni < len(neg_r)):
        if pi < len(pos_r):
            out.append(pos_r[pi])
            pi += 1
        if len(out) < max_acqs and ni < len(neg_r):
            out.append(neg_r[ni])
            ni += 1
        if len(out) < max_acqs and pi < len(pos_r) and (ni >= len(neg_r) or (len(out) % 3 != 0)):
            out.append(pos_r[pi])
            pi += 1
    for u in unk_idx:
        if len(out) >= max_acqs:
            break
        out.append(u)
    return out[:max_acqs]


def build_p2s_sequence(
    acqs: list[dict[str, Any]],
    neutral_mass: float,
    target_tokens: list[int] | None,
    max_seq_len: int = 1664,
    drop_inst_ce: bool = False,
    n_softfp_slots: int = 0,
    prefix_formula: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Deterministic inference P2S Prefix-LM sequence builder (exact match to training).

    When `prefix_formula` is non-empty (FormulaCF-411k guided mode), places `[FORM, <formula>, BAR]`
    inside the bidirectional prefix right before `SEP` so the model generates `[<SMILES>, EOS]` directly!
    """
    pf_toks = ([TOK_FORM] + encode_formula_tokens(prefix_formula) + [TOK_BAR]) if prefix_formula else []
    tgt = target_tokens if target_tokens is not None else []
    tgt_reserve = len(tgt) if target_tokens is not None else 260
    prefix_budget = max(64, max_seq_len - tgt_reserve - 4 - len(pf_toks))
    n_acqs = len(acqs)
    header_overhead = 2 + n_softfp_slots + n_acqs * 8
    avail_peak_toks = max(0, prefix_budget - header_overhead)
    max_peaks_per_acq = max(6, min(128, avail_peak_toks // max(1, 3 * n_acqs)))

    has_pos = any(int(a["mode"]) == MODE_POS for a in acqs)
    has_neg = any(int(a["mode"]) == MODE_NEG for a in acqs)
    has_both_pols = has_pos and has_neg

    toks: list[int] = [TOK_BOS, TOK_P2S]
    if n_softfp_slots > 0:
        toks.extend([TOK_SOFTFP] * n_softfp_slots)

    phys_vals = np.zeros((max_seq_len, PHYS_DIM), dtype=np.float32)
    phys_valid = np.zeros((max_seq_len, PHYS_DIM), dtype=np.bool_)

    prev_blocks: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    summaries: list[tuple[float, float, float, float]] = []

    for b_idx, acq in enumerate(acqs):
        mode = int(acq["mode"])
        aid = int(acq["adduct_id"])
        inst = INST_UNK if drop_inst_ce else int(acq["inst_id"])
        ce_ev_tok = -1.0 if drop_inst_ce else float(acq["ce_ev"])
        is_ramp = 0 if drop_inst_ce else int(acq["is_ramp"])
        prec_mz = float(acq["prec_mz"])

        mzs = np.asarray(acq["mzs"], dtype=np.float64).copy()
        its = np.asarray(acq["its"], dtype=np.float64).copy()

        rem_toks = prefix_budget - len(toks) - (n_acqs - b_idx - 1) * 14 - 8
        block_peak_cap = max(0, min(max_peaks_per_acq, rem_toks // 3))
        if len(mzs) > block_peak_cap and block_peak_cap > 0:
            top_i = np.argpartition(its, -block_peak_cap)[-block_peak_cap:]
            mzs = mzs[top_i]
            its = its[top_i]
        if len(mzs) > 1:
            ord_i = np.argsort(mzs, kind="mergesort")
            mzs = mzs[ord_i]
            its = its[ord_i]

        pw, pm = encode_mass_pair(prec_mz)
        hdr = [
            TOK_ACQ,
            MODE_BASE + (mode if 0 <= mode <= 2 else MODE_UNK),
            ADDUCT_BASE + (aid if 0 <= aid < 24 else ADDUCT_UNK_POS),
            INST_BASE + (inst if 0 <= inst < 8 else INST_UNK),
            encode_ce_token(ce_ev_tok),
        ]
        if is_ramp:
            hdr.append(TOK_RAMP)
        prec_pos_start = len(toks) + len(hdr)
        hdr.extend([pw, pm])
        if len(toks) + len(hdr) > prefix_budget:
            break
        toks.extend(hdr)
        _fill_mass_only_physics(
            phys_vals, phys_valid, [prec_pos_start, prec_pos_start + 1], prec_mz, role_idx=1
        )

        if len(mzs) > 0 and len(toks) + 3 <= prefix_budget:
            n_fit = min(len(mzs), (prefix_budget - len(toks)) // 3)
            if n_fit < len(mzs):
                top_i = np.argpartition(its, -n_fit)[-n_fit:]
                top_i = top_i[np.argsort(mzs[top_i], kind="mergesort")]
                mzs = mzs[top_i]
                its = its[top_i]
            p_vals, p_valid, summ = compute_acq_peak_physics(
                mzs, its, prec_mz, n_acqs, b_idx, has_both_pols, ce_ev_tok, prev_blocks, mode
            )
            summaries.append(summ)
            prev_blocks.append((mzs, its, ce_ev_tok, mode))
            for pk_i in range(len(mzs)):
                w_tok, m_tok = encode_mass_pair(float(mzs[pk_i]))
                it_tok = encode_it_token(float(its[pk_i]))
                p0 = len(toks)
                toks.extend((w_tok, m_tok, it_tok))
                phys_vals[p0 : p0 + 3] = p_vals[pk_i]
                phys_valid[p0 : p0 + 3] = p_valid[pk_i]

    nm_w, nm_m = encode_mass_pair(neutral_mass)
    mass_pos = len(toks)
    if pf_toks:
        toks.extend((TOK_MASS, nm_w, nm_m))
        toks.extend(pf_toks)
        toks.append(TOK_SEP)
    else:
        toks.extend((TOK_MASS, nm_w, nm_m, TOK_SEP))
    prefix_end = len(toks)

    if summaries:
        mean_summ = tuple(float(np.mean([s[j] for s in summaries])) for j in range(4))
    else:
        mean_summ = (0.0, 0.0, 0.0, math.log1p(n_acqs) / 2.5)
    _fill_mass_only_physics(
        phys_vals,
        phys_valid,
        [mass_pos, mass_pos + 1, mass_pos + 2, prefix_end - 1],
        neutral_mass,
        role_idx=2,
        summary_4=mean_summ,  # type: ignore[arg-type]
    )

    if tgt:
        avail_tgt = max_seq_len - len(toks)
        toks.extend(tgt[:avail_tgt])
    valid_len = len(toks)

    tok_arr = np.full(max_seq_len, TOK_PAD, dtype=np.int64)
    tok_arr[:valid_len] = toks

    loss_w = np.zeros(max_seq_len, dtype=np.float32)
    if valid_len > prefix_end:
        loss_w[prefix_end - 1 : valid_len - 1] = 1.0

    return tok_arr, loss_w, phys_vals, phys_valid, prefix_end, valid_len


def build_s2p_sequence(
    formula: str,
    canon_smiles: str,
    neutral_mass: float,
    acq: dict[str, Any],
    max_seq_len: int = 640,
    drop_inst_ce: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Build one S2P Prefix-LM sequence (bidirectional on structure+header, causal on peaks)."""
    mode = int(acq["mode"])
    aid = int(acq["adduct_id"])
    inst = INST_UNK if drop_inst_ce else int(acq["inst_id"])
    ce_ev = -1.0 if drop_inst_ce else float(acq["ce_ev"])
    is_ramp = 0 if drop_inst_ce else int(acq["is_ramp"])
    prec_mz = float(acq["prec_mz"])

    toks: list[int] = [TOK_BOS, TOK_S2P, TOK_FORM]
    toks.extend(encode_formula_tokens(formula))
    toks.append(TOK_BAR)
    toks.extend(encode_ascii_tokens(canon_smiles))

    phys_vals = np.zeros((max_seq_len, PHYS_DIM), dtype=np.float32)
    phys_valid = np.zeros((max_seq_len, PHYS_DIM), dtype=np.bool_)

    nm_w, nm_m = encode_mass_pair(neutral_mass)
    mass_pos = len(toks)
    toks.extend((TOK_MASS, nm_w, nm_m))

    pw, pm = encode_mass_pair(prec_mz)
    hdr = [
        TOK_ACQ,
        MODE_BASE + (mode if 0 <= mode <= 2 else MODE_UNK),
        ADDUCT_BASE + (aid if 0 <= aid < 24 else ADDUCT_UNK_POS),
        INST_BASE + (inst if 0 <= inst < 8 else INST_UNK),
        encode_ce_token(ce_ev),
    ]
    if is_ramp:
        hdr.append(TOK_RAMP)
    prec_pos = len(toks) + len(hdr)
    hdr.extend([pw, pm, TOK_SEP])
    toks.extend(hdr)

    prefix_end = min(len(toks), max_seq_len - 4)
    toks = toks[:prefix_end]
    if mass_pos + 2 < prefix_end:
        _fill_mass_only_physics(phys_vals, phys_valid, [mass_pos, mass_pos + 1, mass_pos + 2], neutral_mass, role_idx=2)
    if prec_pos + 1 < prefix_end:
        _fill_mass_only_physics(phys_vals, phys_valid, [prec_pos, prec_pos + 1], prec_mz, role_idx=1)

    mzs = np.asarray(acq["mzs"], dtype=np.float64)
    its = np.asarray(acq["its"], dtype=np.float64)
    n_fit = max(0, (max_seq_len - 1 - len(toks)) // 3)
    if len(mzs) > n_fit and n_fit > 0:
        top_i = np.argpartition(its, -n_fit)[-n_fit:]
        top_i = top_i[np.argsort(mzs[top_i], kind="mergesort")]
        mzs = mzs[top_i]
        its = its[top_i]
    for i in range(min(len(mzs), n_fit)):
        w_tok, m_tok = encode_mass_pair(float(mzs[i]))
        toks.extend((w_tok, m_tok, encode_it_token(float(its[i]))))
    if len(toks) < max_seq_len:
        toks.append(TOK_EOS)

    valid_len = len(toks)
    tok_arr = np.full(max_seq_len, TOK_PAD, dtype=np.int64)
    tok_arr[:valid_len] = toks
    loss_w = np.zeros(max_seq_len, dtype=np.float32)
    if valid_len > prefix_end:
        loss_w[prefix_end - 1 : valid_len - 1] = 1.0
    return tok_arr, loss_w, phys_vals, phys_valid, prefix_end, valid_len


# ===========================================================================
# 4. Eager SDPA Inference Model (`DeNovoPrefixLMv4Infer`) — Zero FlexAttention!
# ===========================================================================
@dataclass
class PrefixLMv4Config:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 1920
    max_seq_len: int = 1664
    dropout: float = 0.0
    rope_theta: float = 10000.0
    phys_dim: int = PHYS_DIM
    use_nextlat: bool = False
    nextlat_l1_w: float = 0.0
    nextlat_kl_w: float = 0.0
    use_softfp: bool = False
    softfp_dim: int = 20452
    softfp_slots: int = 16
    use_flex_attn: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embedding in fp32 for T4 fp16 numerical safety."""
    half = q.shape[-1] // 2
    q_f = q.float()
    k_f = k.float()
    c_f = cos.float()
    s_f = sin.float()
    q1, q2 = q_f[..., :half], q_f[..., half:]
    k1, k2 = k_f[..., :half], k_f[..., half:]
    q_out = torch.cat([q1 * c_f - q2 * s_f, q1 * s_f + q2 * c_f], dim=-1)
    k_out = torch.cat([k1 * c_f - k2 * s_f, k1 * s_f + k2 * c_f], dim=-1)
    return q_out.to(q.dtype), k_out.to(k.dtype)


class PrefixLMAttention(nn.Module):
    """Eager `F.scaled_dot_product_attention` Prefix-LM attention (Kaggle T4 `sm_75` safe)."""

    def __init__(self, cfg: PrefixLMv4Config) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} must be divisible by n_heads={cfg.n_heads}")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        qkv = self.qkv_proj(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, T, H, D]
        q = self.q_norm(q).transpose(1, 2)  # [B, H, T, D]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        new_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev.to(k.dtype), k], dim=2)
            v = torch.cat([v_prev.to(v.dtype), v], dim=2)
            new_cache = (k, v)

        # Always eager SDPA with explicit boolean Prefix-LM mask (ZERO flex_attention!)
        out = F.scaled_dot_product_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.o_proj(out)
        return out, new_cache

    def forward_shared_prefix(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_prefix: tuple[torch.Tensor, torch.Tensor],
        prefix_valid: torch.Tensor,
        kv_gen: tuple[torch.Tensor, torch.Tensor] | None,
        b_q: int,
        k_beams: int,
        has_prefix_pad: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Single-step beam attention sharing `[B_q, H, P, D]` prefix KV across all `K` beams (ZERO Kx prefix copy!)."""
        B, T, C = x.shape
        qkv = self.qkv_proj(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, 1, H, D]
        q = self.q_norm(q).transpose(1, 2)  # [B, H, 1, D]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if kv_gen is None:
            k_g, v_g = k, v
        else:
            k_g = torch.cat([kv_gen[0], k], dim=2)
            v_g = torch.cat([kv_gen[1], v], dim=2)
        t_g = k_g.shape[2]

        k_p, v_p = kv_prefix  # [B_q, H, P, D]
        p_len = k_p.shape[2]
        scale = 1.0 / math.sqrt(self.head_dim)

        # 1. Attend K beams per query to SHARED prefix KV via single Tensor-Core GEMM (no Kx repeat!)
        q_b = q.view(b_q, k_beams, self.n_heads, self.head_dim).transpose(1, 2)  # [B_q, H, K, D]
        sc_p = torch.matmul(q_b, k_p.transpose(-2, -1)) * scale  # [B_q, H, K, P]
        if has_prefix_pad:
            sc_p = sc_p.masked_fill(~prefix_valid[:, None, None, :], float("-inf"))

        # 2. Attend each beam to its short generated KV [B, H, T_g, D]
        sc_g = (torch.matmul(q, k_g.transpose(-2, -1)) * scale).view(b_q, k_beams, self.n_heads, t_g).transpose(1, 2)

        # 3. Exact fp32 softmax over [prefix || generated] keys
        probs = F.softmax(torch.cat([sc_p.float(), sc_g.float()], dim=-1), dim=-1).to(q.dtype)
        p_p = probs[..., :p_len]  # [B_q, H, K, P]
        p_g = probs[..., p_len:].transpose(1, 2).contiguous().view(B, self.n_heads, 1, t_g)

        out_p = torch.matmul(p_p, v_p).transpose(1, 2).contiguous().view(B, self.n_heads, 1, self.head_dim)
        out_g = torch.matmul(p_g, v_g)
        out = (out_p + out_g).transpose(1, 2).contiguous().view(B, 1, C)
        return self.o_proj(out), (k_g, v_g)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, cfg: PrefixLMv4Config) -> None:
        super().__init__()
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: PrefixLMv4Config) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = PrefixLMAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUFeedForward(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h_a, new_cache = self.attn(self.norm1(x), cos, sin, attn_mask=attn_mask, kv_cache=kv_cache)
        x = x + h_a
        x = x + self.mlp(self.norm2(x))
        return x, new_cache

    def forward_shared_prefix(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_prefix: tuple[torch.Tensor, torch.Tensor],
        prefix_valid: torch.Tensor,
        kv_gen: tuple[torch.Tensor, torch.Tensor] | None,
        b_q: int,
        k_beams: int,
        has_prefix_pad: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h_a, new_gen = self.attn.forward_shared_prefix(
            self.norm1(x), cos, sin, kv_prefix, prefix_valid, kv_gen, b_q, k_beams, has_prefix_pad
        )
        x = x + h_a
        x = x + self.mlp(self.norm2(x))
        return x, new_gen


class SoftFPResidualEncoder(nn.Module):
    """Optional Stage-2 zero-init residual Soft-FP prefix encoder (16 bidirectional prefix slots)."""

    def __init__(self, fp_dim: int, d_model: int, n_slots: int = 16) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.d_model = d_model
        self.fc1 = nn.Linear(fp_dim, d_model, bias=False)
        self.norm = RMSNorm(d_model)
        self.fc2 = nn.Linear(d_model, n_slots * d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)
        self.null_slots = nn.Parameter(torch.zeros(1, n_slots, d_model))

    def forward(self, softfp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B = softfp.shape[0]
        h = self.fc2(F.silu(self.norm(self.fc1(softfp.to(self.fc1.weight.dtype))))).view(B, self.n_slots, self.d_model)
        null = self.null_slots.expand(B, -1, -1).to(h.dtype)
        m = valid.view(B, 1, 1)
        return torch.where(m, h, null)


class DeNovoPrefixLMv4Infer(nn.Module):
    """Kaggle T4 (`sm_75`) Safe Inference Backbone for `DeNovo-PrefixLM-V4` (~84.08M)."""

    def __init__(self, cfg: PrefixLMv4Config) -> None:
        super().__init__()
        # Force inference-safe flags (ZERO flex_attention, ZERO training-only nextlat, ZERO dropout)
        cfg_clean = dataclasses.replace(cfg, use_flex_attn=False, use_nextlat=False, dropout=0.0)
        self.cfg = cfg_clean
        self.tok_emb = nn.Embedding(cfg_clean.vocab_size, cfg_clean.d_model)
        self.phys_proj = nn.Linear(2 * cfg_clean.phys_dim, cfg_clean.d_model, bias=False)
        self.blocks = nn.ModuleList([TransformerBlock(cfg_clean) for _ in range(cfg_clean.n_layers)])
        self.final_norm = RMSNorm(cfg_clean.d_model)
        self.softfp_enc = (
            SoftFPResidualEncoder(cfg_clean.softfp_dim, cfg_clean.d_model, cfg_clean.softfp_slots)
            if cfg_clean.use_softfp
            else None
        )
        self.ckpt_meta: dict[str, Any] = {}

        # Precompute RoPE table in fp32
        self._build_rope_buffers(cfg_clean.max_seq_len + 512, device=torch.device("cpu"))
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * max(self.cfg.n_layers, 1))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        nn.init.zeros_(self.phys_proj.weight)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv_proj.weight, mean=0.0, std=std)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.mlp.w12.weight, mean=0.0, std=std)
            nn.init.normal_(blk.mlp.w3.weight, mean=0.0, std=resid_std)

    def _build_rope_buffers(self, max_pos: int, device: torch.device) -> None:
        head_dim = self.cfg.d_model // self.cfg.n_heads
        inv_freq = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        t = torch.arange(max_pos, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs), persistent=False)

    def _ensure_rope_len(self, needed_len: int, device: torch.device) -> None:
        if self.rope_cos.shape[0] < needed_len or self.rope_cos.device != device or self.rope_cos.dtype != torch.float32:
            self._build_rope_buffers(max(int(needed_len) + 128, int(self.rope_cos.shape[0])), device=device)

    def _embed_inputs(
        self,
        tokens: torch.Tensor,
        phys_vals: torch.Tensor | None = None,
        phys_valid: torch.Tensor | None = None,
        softfp: torch.Tensor | None = None,
        softfp_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.tok_emb(tokens)
        if phys_vals is not None and phys_valid is not None:
            w_dtype = self.phys_proj.weight.dtype
            pv = phys_vals.to(w_dtype)
            valid = phys_valid.bool()
            has_any = valid.any(dim=-1, keepdim=True)
            eff_f = valid.to(w_dtype)
            not_given = (~valid).to(w_dtype)
            phys_in = torch.cat([pv * eff_f, not_given], dim=-1)
            phys_delta = self.phys_proj(phys_in).to(x.dtype) * has_any.to(x.dtype)
            x = x + phys_delta

        if self.softfp_enc is not None:
            s_len = self.cfg.softfp_slots
            if x.shape[1] >= 2 + s_len:
                is_slot = (tokens[:, 2 : 2 + s_len] == TOK_SOFTFP).unsqueeze(-1)
                if bool(is_slot.any()):
                    B = tokens.shape[0]
                    if softfp is not None:
                        sfp_t = softfp.to(device=x.device, dtype=torch.float32)
                        if sfp_t.ndim == 1:
                            sfp_t = sfp_t.unsqueeze(0).expand(B, -1)
                        if sfp_t.shape[-1] != self.cfg.softfp_dim:
                            raise ValueError(
                                f"SoftFP dim mismatch: got {sfp_t.shape[-1]}, expected {self.cfg.softfp_dim}"
                            )
                        finite_row = torch.isfinite(sfp_t).all(dim=-1)
                        if softfp_valid is None:
                            sfpv_t = finite_row
                        else:
                            sfpv_t = softfp_valid.to(device=x.device, dtype=torch.bool)
                            if sfpv_t.ndim == 0:
                                sfpv_t = sfpv_t.unsqueeze(0).expand(B)
                            sfpv_t = sfpv_t & finite_row
                        sfp_clean = torch.where(
                            sfpv_t.unsqueeze(-1),
                            torch.nan_to_num(sfp_t, nan=0.0, posinf=0.0, neginf=0.0),
                            torch.zeros_like(sfp_t),
                        ).to(x.dtype)
                    else:
                        sfp_clean = torch.zeros((B, self.cfg.softfp_dim), device=x.device, dtype=x.dtype)
                        sfpv_t = torch.zeros(B, device=x.device, dtype=torch.bool)
                    slots = self.softfp_enc(sfp_clean, sfpv_t).to(x.dtype)
                    x = torch.cat(
                        [
                            x[:, :2],
                            x[:, 2 : 2 + s_len] + torch.where(is_slot, slots, torch.zeros_like(slots)),
                            x[:, 2 + s_len :],
                        ],
                        dim=1,
                    )
        return x

    @staticmethod
    def build_prefix_lm_mask(prefix_end: torch.Tensor, seq_len: int, device: torch.device) -> torch.Tensor:
        """Build explicit boolean Prefix-LM attention mask `[B, 1, L, L]`.

        Position `q` attends to `kv` iff:
          - `(q >= kv)` (standard causal mask), OR
          - `(q < prefix_end[b]) & (kv < prefix_end[b])` (bidirectional over prefix).
        """
        idx = torch.arange(seq_len, device=device)
        q_idx = idx[:, None]
        kv_idx = idx[None, :]
        pe = prefix_end.to(device=device)[:, None, None]
        causal = q_idx >= kv_idx
        bidir = (q_idx < pe) & (kv_idx < pe)
        return (causal[None, :, :] | bidir).unsqueeze(1)

    @torch.no_grad()
    def forward_backbone(
        self,
        tokens: torch.Tensor,
        prefix_end: torch.Tensor,
        phys_vals: torch.Tensor | None = None,
        phys_valid: torch.Tensor | None = None,
        softfp: torch.Tensor | None = None,
        softfp_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, L = tokens.shape
        device = tokens.device
        self._ensure_rope_len(L, device)
        x = self._embed_inputs(tokens, phys_vals, phys_valid, softfp, softfp_valid)
        cos = self.rope_cos[:L].view(1, 1, L, -1)
        sin = self.rope_sin[:L].view(1, 1, L, -1)
        amask = self.build_prefix_lm_mask(prefix_end, L, device)
        for blk in self.blocks:
            x, _ = blk(x, cos, sin, attn_mask=amask)
        return self.final_norm(x)

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h.to(self.tok_emb.weight.dtype), self.tok_emb.weight)

    @torch.no_grad()
    def forward(
        self,
        tokens: torch.Tensor,
        prefix_end: torch.Tensor,
        phys_vals: torch.Tensor | None = None,
        phys_valid: torch.Tensor | None = None,
        softfp: torch.Tensor | None = None,
        softfp_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.forward_backbone(tokens, prefix_end, phys_vals, phys_valid, softfp, softfp_valid)
        return self.project_logits(h)

    @torch.no_grad()
    def prefill_kv(
        self,
        tokens: torch.Tensor,
        prefix_lens: torch.Tensor,
        phys_vals: torch.Tensor | None = None,
        phys_valid: torch.Tensor | None = None,
        softfp: torch.Tensor | None = None,
        softfp_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Bidirectional Prefix-LM prefill for right-padded prompts `[B, P_max]`.

        Returns:
          - `last_logits`: `[B, V]` logits at each sample's `SEP` (`prefix_lens[b] - 1`)
          - `kv_caches`: list of `(k, v)` `[B, H, P_max, D]` per layer
          - `cache_valid`: `[B, P_max]` bool mask of valid prefix positions
        """
        B, P = tokens.shape
        device = tokens.device
        self._ensure_rope_len(P + 1, device)
        pos = torch.arange(P, device=device)[None, :].expand(B, P)
        cache_valid = pos < prefix_lens[:, None]
        safe_pos = torch.where(cache_valid, pos, torch.zeros_like(pos))
        cos = self.rope_cos[safe_pos].unsqueeze(1)  # [B, 1, P, head_dim//2]
        sin = self.rope_sin[safe_pos].unsqueeze(1)

        # Full bidirectional attention among valid prefix keys
        attn_mask = cache_valid[:, None, None, :]  # [B, 1, 1, P]

        x = self._embed_inputs(tokens, phys_vals, phys_valid, softfp, softfp_valid)
        head_dim = self.cfg.d_model // self.cfg.n_heads
        caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in self.blocks:
            empty = torch.empty((B, self.cfg.n_heads, 0, head_dim), device=device, dtype=x.dtype)
            x, new_kv = blk(x, cos, sin, attn_mask=attn_mask, kv_cache=(empty, empty))
            assert new_kv is not None
            caches.append(new_kv)
        h = self.final_norm(x)
        last_idx = (prefix_lens - 1).clamp_min(0)
        h_last = h[torch.arange(B, device=device), last_idx]
        return self.project_logits(h_last), caches, cache_valid

    @torch.no_grad()
    def step_kv(
        self,
        next_tok: torch.Tensor,
        pos_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]],
        cache_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Single-step causal decode attending to all valid prefix + generated keys."""
        B = next_tok.shape[0]
        device = next_tok.device
        max_pos_needed = int(pos_ids.max().item()) + 2
        self._ensure_rope_len(max_pos_needed, device)

        x = self.tok_emb(next_tok)  # [B, 1, D] (zero continuous physics on causal target tokens)
        cos = self.rope_cos[pos_ids].unsqueeze(1)  # [B, 1, 1, head_dim//2]
        sin = self.rope_sin[pos_ids].unsqueeze(1)
        new_valid = torch.cat([cache_valid, torch.ones((B, 1), device=device, dtype=torch.bool)], dim=1)
        attn_mask = new_valid[:, None, None, :]  # [B, 1, 1, S+1]

        next_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            x, new_kv = blk(x, cos, sin, attn_mask=attn_mask, kv_cache=kv_caches[i])
            assert new_kv is not None
            next_caches.append(new_kv)
        h = self.final_norm(x[:, 0])
        return self.project_logits(h), next_caches, new_valid

    @torch.no_grad()
    def step_kv_shared_prefix(
        self,
        next_tok: torch.Tensor,
        pos_ids: torch.Tensor,
        kv_prefix: list[tuple[torch.Tensor, torch.Tensor]],
        prefix_valid: torch.Tensor,
        kv_gen: list[tuple[torch.Tensor, torch.Tensor]] | None,
        b_q: int,
        k_beams: int,
        has_prefix_pad: bool,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Single-step beam decode sharing `[B_q, H, P, D]` prefix KV across all `K` beams (~17x less VRAM!)."""
        device = next_tok.device
        max_pos_needed = int(pos_ids.max().item()) + 2
        self._ensure_rope_len(max_pos_needed, device)

        x = self.tok_emb(next_tok)  # [B_q*K, 1, D]
        cos = self.rope_cos[pos_ids].unsqueeze(1)
        sin = self.rope_sin[pos_ids].unsqueeze(1)

        next_gen: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            g_i = kv_gen[i] if kv_gen is not None else None
            x, new_g = blk.forward_shared_prefix(
                x, cos, sin, kv_prefix[i], prefix_valid, g_i, b_q, k_beams, has_prefix_pad
            )
            next_gen.append(new_g)
        h = self.final_norm(x[:, 0])
        return self.project_logits(h), next_gen

    @torch.no_grad()
    def forward_suffix_kv(
        self,
        suffix_tokens: torch.Tensor,
        start_pos: int,
        kv_prefix: list[tuple[torch.Tensor, torch.Tensor]],
        prefix_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-token causal forward pass over `suffix_tokens [B_c, T_s]` given a shared prefix KV cache.

        Mathematically identical (`< 1e-5`) to running `forward_backbone` on `[prefix || suffix]`,
        while ~20x faster when teacher-force scoring `C` union candidates against the same spectrum!
        """
        B_c, T_s = suffix_tokens.shape
        device = suffix_tokens.device
        if T_s == 0:
            return torch.empty((B_c, 0, self.cfg.vocab_size), device=device, dtype=self.tok_emb.weight.dtype)

        P = int(prefix_valid.shape[1])
        self._ensure_rope_len(start_pos + T_s + 2, device)
        x = self.tok_emb(suffix_tokens)  # [B_c, T_s, D]
        cos = self.rope_cos[start_pos : start_pos + T_s].view(1, 1, T_s, -1)
        sin = self.rope_sin[start_pos : start_pos + T_s].view(1, 1, T_s, -1)

        # Boolean mask [B_c, 1, T_s, P + T_s]: attend to all valid prefix keys + causal suffix keys
        if prefix_valid.shape[0] == 1 and B_c > 1:
            pref_m = prefix_valid.expand(B_c, P)
        else:
            pref_m = prefix_valid
        pref_mask = pref_m[:, None, None, :].expand(B_c, 1, T_s, P)
        idx = torch.arange(T_s, device=device)
        causal_suf = (idx[:, None] >= idx[None, :]).view(1, 1, T_s, T_s).expand(B_c, 1, T_s, T_s)
        attn_mask = torch.cat([pref_mask, causal_suf], dim=-1)

        for i, blk in enumerate(self.blocks):
            k_p, v_p = kv_prefix[i]
            if k_p.shape[0] == 1 and B_c > 1:
                k_p = k_p.expand(B_c, -1, -1, -1)
                v_p = v_p.expand(B_c, -1, -1, -1)
            x, _ = blk(x, cos, sin, attn_mask=attn_mask, kv_cache=(k_p, v_p))

        h = self.final_norm(x)
        return self.project_logits(h)


DeNovoPrefixLMv4 = DeNovoPrefixLMv4Infer


# ===========================================================================
# 5. Dtype Resolution & Transparent `int8`-Aware Checkpoint Loader
# ===========================================================================
def resolve_v4_infer_dtype(
    device: torch.device | str,
    dtype: torch.dtype | str = "auto",
    *,
    capability: tuple[int, int] | None = None,
) -> torch.dtype:
    """Resolve safe inference dtype: T4 `sm_75` -> `fp16`, `sm_80+` -> `bf16`, CPU -> `fp32`."""
    if isinstance(dtype, torch.dtype):
        return dtype
    s = str(dtype or "auto").strip().lower()
    if s in ("fp16", "float16", "half"):
        return torch.float16
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp32", "float32", "float"):
        return torch.float32
    if s != "auto":
        raise ValueError(f"Unsupported V4 inference dtype={dtype!r}")

    dev = torch.device(device)
    if dev.type != "cuda":
        return torch.float32
    if capability is not None:
        return torch.bfloat16 if int(capability[0]) >= 8 else torch.float16
    if not torch.cuda.is_available():
        return torch.float32
    if getattr(torch.version, "hip", None) is not None:
        return torch.bfloat16
    dev_idx = dev.index if dev.index is not None else 0
    cap = torch.cuda.get_device_capability(dev_idx)
    return torch.bfloat16 if cap[0] >= 8 else torch.float16


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None or str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _autocast_ctx(device: torch.device, infer_dtype: torch.dtype):
    if device.type == "cuda" and infer_dtype in (torch.float16, torch.bfloat16):
        return torch.amp.autocast("cuda", dtype=infer_dtype)
    return contextlib.nullcontext()


def _extract_state_dict_and_cfg(ckpt: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict, got {type(ckpt).__name__}")
    raw_cfg = ckpt.get("config") or ckpt.get("cfg") or {}
    if dataclasses.is_dataclass(raw_cfg):
        cfg_dict = dataclasses.asdict(raw_cfg)
    elif isinstance(raw_cfg, dict):
        cfg_dict = dict(raw_cfg)
    else:
        cfg_dict = {}

    sd: dict[str, torch.Tensor] | None = None
    for k in ("model_state_dict", "model", "state_dict"):
        cand = ckpt.get(k)
        if isinstance(cand, dict) and any(isinstance(v, torch.Tensor) for v in cand.values()):
            sd = cand
            break
    if sd is None:
        if any(isinstance(v, torch.Tensor) for v in ckpt.values()):
            sd = {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
        else:
            raise ValueError(f"Could not locate model state_dict in checkpoint (keys={list(ckpt.keys())})")
    return sd, cfg_dict


def load_denovo_prefixlm_v4(
    ckpt_path: str | Path,
    *,
    device: torch.device | str = "auto",
    dtype: torch.dtype | str = "auto",
) -> DeNovoPrefixLMv4Infer:
    """Load `DeNovo-PrefixLM-V4` checkpoint transparently (raw `.pt`, bf16 infer `.pt`, OR `int8`-packed `.pt`).

    - Dequantizes `__int8_storage_v1__` checkpoints automatically via `load_checkpoint_maybe_int8`.
    - Strips `_orig_mod.` compile prefixes and training-only `nextlat.*` weights cleanly.
    - Forces `use_flex_attn=False, use_nextlat=False, dropout=0.0` (100% T4 `sm_75` safe).
    - Casts parameters to target `infer_dtype` while keeping `rope_cos`/`rope_sin` in `fp32`.
    """
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"DeNovo-PrefixLM-V4 checkpoint not found: {p}")

    ckpt = load_checkpoint_maybe_int8(p, map_location="cpu", weights_only=False)

    sd_raw, cfg_dict = _extract_state_dict_and_cfg(ckpt)
    clean_sd: dict[str, torch.Tensor] = {}
    dropped_nextlat = 0
    for k, v in sd_raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k[10:] if k.startswith("_orig_mod.") else k
        if nk.startswith("module."):
            nk = nk[7:]
        if nk.startswith("nextlat."):
            dropped_nextlat += 1
            continue
        if nk in ("rope_cos", "rope_sin"):
            continue
        clean_sd[nk] = v

    valid_fields = {f.name for f in dataclasses.fields(PrefixLMv4Config)}
    filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_fields}
    filtered_cfg["use_flex_attn"] = False
    filtered_cfg["use_nextlat"] = False
    filtered_cfg["dropout"] = 0.0
    if "softfp_enc.fc1.weight" in clean_sd:
        filtered_cfg["use_softfp"] = True
        filtered_cfg["softfp_dim"] = int(clean_sd["softfp_enc.fc1.weight"].shape[1])
        if "softfp_enc.null_slots" in clean_sd:
            filtered_cfg["softfp_slots"] = int(clean_sd["softfp_enc.null_slots"].shape[1])
    else:
        filtered_cfg["use_softfp"] = False

    cfg = PrefixLMv4Config(**filtered_cfg)
    model = DeNovoPrefixLMv4Infer(cfg)
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    missing_real = [k for k in missing if k not in ("rope_cos", "rope_sin")]
    if missing_real or unexpected:
        raise RuntimeError(
            f"[DeNovo-PrefixLM-V4] State-dict mismatch loading {p}: "
            f"missing={missing_real[:10]}, unexpected={unexpected[:10]}"
        )

    dev = _resolve_device(device)
    infer_dt = resolve_v4_infer_dtype(dev, dtype=dtype)
    model = model.to(device=dev, dtype=infer_dt).eval()
    # Keep RoPE tables crisp in fp32 even when model weights are fp16/bf16
    model._build_rope_buffers(cfg.max_seq_len + 512, device=dev)
    model.ckpt_meta = {
        "ckpt_path": str(p),
        "step": int(ckpt.get("step", -1)) if isinstance(ckpt, dict) else -1,
        "tokens_seen": int(ckpt.get("tokens_seen", -1)) if isinstance(ckpt, dict) else -1,
        "best_mrr": float(ckpt.get("best_mrr", float("nan"))) if isinstance(ckpt, dict) else float("nan"),
        "dropped_nextlat_tensors": int(dropped_nextlat),
        "use_softfp": bool(cfg.use_softfp),
        "softfp_dim": int(cfg.softfp_dim) if cfg.use_softfp else 0,
        "softfp_slots": int(cfg.softfp_slots) if cfg.use_softfp else 0,
        "infer_dtype": str(infer_dt),
        "device": str(dev),
    }
    return model


# ===========================================================================
# 6. Spectrum -> Prefix Builder (`build_v4_prefixes_from_spectra`)
# ===========================================================================
@dataclass
class V4PrefixPrompt:
    """Single-molecule Prefix-LM prompt ready for KV-cached decoding or teacher-forced scoring."""

    tokens: np.ndarray  # [max_seq_len] int64
    phys_vals: np.ndarray  # [max_seq_len, 136] float32
    phys_valid: np.ndarray  # [max_seq_len, 136] bool
    prefix_len: int
    neutral_mass: float
    acqs: list[dict[str, Any]]
    mask_inst_ce: bool = False

    def as_prompt_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        return (self.tokens, self.phys_vals, self.phys_valid, int(self.prefix_len))


def normalize_spectrum_dict(
    sp: dict[str, Any],
    *,
    quantize_peaks: bool = True,
    apply_enveda_pos_shift: bool = False,
    min_peaks: int = 1,
) -> dict[str, Any] | None:
    """Normalize any CASMI/Kaggle/V4 spectrum dict into canonical V4 acquisition format.

    Supports:
      1. Native V4 packed acq dicts (`prec_mz`, `mode` in `{0,1,2}`, `adduct_id`, `inst_id`, `ce_ev`, `is_ramp`, `mzs`, `its`).
      2. `stage10c_c3_beam_reranker._parse_active_queries` dicts (`prec`, `adduct`, `mode` in `{1,-1}`, `ce_mean`, `ce_min`, `ce_max`, `inst`/`instrument`, `mz`, `it`).
      3. Raw `test.parquet` row dicts (`precursor_mz`, `adduct`, `ionization_mode`, `instrument_type`, `collision_energy_ev`, `ms2_mzs`, `ms2_normalized_intensities`).
    """
    is_native_v4 = (
        "prec_mz" in sp
        and "inst_id" in sp
        and "ce_ev" in sp
        and "mzs" in sp
        and "its" in sp
        and "adduct" not in sp
    )
    if is_native_v4:
        mode_id = int(sp["mode"])
        if mode_id not in (MODE_NEG, MODE_POS, MODE_UNK):
            mode_id = encode_mode(mode_id)
        return {
            "prec_mz": float(sp["prec_mz"]),
            "mode": mode_id,
            "adduct_id": int(sp["adduct_id"]),
            "inst_id": int(sp["inst_id"]),
            "ce_ev": float(sp["ce_ev"]),
            "is_ramp": int(sp.get("is_ramp", 0)),
            "mzs": np.asarray(sp["mzs"], dtype=np.float64),
            "its": np.asarray(sp["its"], dtype=np.float64),
        }

    prec_raw = sp.get("prec_mz", sp.get("prec", sp.get("precursor_mz")))
    if prec_raw is None:
        return None
    prec_mz = float(prec_raw)
    if not math.isfinite(prec_mz) or prec_mz <= 0.0:
        return None

    # Mode encoding: strictly 0=NEG, 1=POS, 2=UNK (handles both +1/-1 and "pos"/"neg")
    raw_mode = sp.get("ionization_mode", sp.get("mode"))
    adduct_raw = sp.get("adduct")
    if raw_mode is None and adduct_raw is not None:
        ad_s = str(adduct_raw).strip()
        if ad_s.endswith("+"):
            mode_id = MODE_POS
        elif ad_s.endswith("-"):
            mode_id = MODE_NEG
        else:
            mode_id = MODE_UNK
    else:
        mode_id = encode_mode(raw_mode)

    # CRITICAL: Always map raw adduct string through V4's 24-adduct table (NOT kaggle_infer_v4's adduct_id!)
    if adduct_raw is not None and str(adduct_raw).strip():
        adduct_id = encode_adduct(adduct_raw, mode_id)
    elif "adduct_id" in sp and sp.get("adduct") is None:
        aid_raw = int(sp["adduct_id"])
        adduct_id = aid_raw if 0 <= aid_raw < len(ADDUCT_SPEC) else (ADDUCT_UNK_POS if mode_id != MODE_NEG else ADDUCT_UNK_NEG)
    else:
        adduct_id = ADDUCT_UNK_POS if mode_id != MODE_NEG else ADDUCT_UNK_NEG

    if "inst_id" in sp and sp.get("inst") is None and sp.get("instrument") is None and sp.get("instrument_type") is None:
        inst_id = int(sp["inst_id"])
    else:
        inst_raw = sp.get("instrument_type", sp.get("instrument", sp.get("inst", "")))
        source_hint = str(sp.get("source_hint", sp.get("library", "")) or "")
        inst_id = encode_instrument(inst_raw, source_hint=source_hint)

    # Collision energy + ramp detection
    if "collision_energy_ev" in sp:
        ce_ev, is_ramp = parse_ce(
            sp.get("collision_energy_ev"),
            sp.get("collision_energy_orig"),
            sp.get("collision_energy_orig_units"),
        )
    elif "ce_ev" in sp:
        ce_val = float(sp["ce_ev"])
        ce_ev = float(np.clip(ce_val, 0.0, 200.0)) if (math.isfinite(ce_val) and ce_val >= 0.0) else -1.0
        is_ramp = int(sp.get("is_ramp", 0))
    else:
        ce_m = sp.get("ce_mean", sp.get("ce", -1.0))
        try:
            ce_f = float(ce_m)
        except (TypeError, ValueError):
            ce_f = -1.0
        ce_ev = float(np.clip(ce_f, 0.0, 200.0)) if (math.isfinite(ce_f) and ce_f >= 0.0) else -1.0
        ce_lo = sp.get("ce_min", -1.0)
        ce_hi = sp.get("ce_max", -1.0)
        try:
            lo_f, hi_f = float(ce_lo), float(ce_hi)
            is_ramp = 1 if (math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f >= 0.0 and (hi_f - lo_f) > 1e-3) else 0
        except (TypeError, ValueError):
            is_ramp = int(sp.get("is_ramp", 0))

    mz_shift = ENVEDA_POS_MZ_SHIFT_DA if (apply_enveda_pos_shift and mode_id == MODE_POS) else 0.0
    if mz_shift != 0.0:
        prec_mz = prec_mz + mz_shift

    raw_mzs = sp.get("mzs", sp.get("mz", sp.get("ms2_mzs")))
    raw_its = sp.get("its", sp.get("it", sp.get("ms2_normalized_intensities")))
    if raw_mzs is None or raw_its is None:
        mzs_arr = np.zeros(0, dtype=np.float64)
        its_arr = np.zeros(0, dtype=np.float64)
    elif quantize_peaks:
        q_res = clean_and_quantize_peaks(raw_mzs, raw_its, mz_shift=mz_shift, max_peaks=128, min_rel_it=1e-4, min_peaks=min_peaks)
        if q_res is None:
            mzs_arr = np.zeros(0, dtype=np.float64)
            its_arr = np.zeros(0, dtype=np.float64)
        else:
            mz_q, it_q = q_res
            mzs_arr = mz_q.astype(np.float64) * 1e-4
            its_arr = it_q.astype(np.float64) / 65535.0
    else:
        mz_a = np.asarray(raw_mzs, dtype=np.float64) + mz_shift
        it_a = np.asarray(raw_its, dtype=np.float64)
        ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.5) & (mz_a < 1499.5) & (it_a > 0.0)
        mz_a, it_a = mz_a[ok], it_a[ok]
        if len(it_a) > 0:
            mx = float(it_a.max())
            if mx > 0.0:
                it_a = it_a / mx
            keep = it_a >= 1e-4
            mz_a, it_a = mz_a[keep], it_a[keep]
            if len(mz_a) > 128:
                top_i = np.argpartition(it_a, -128)[-128:]
                mz_a, it_a = mz_a[top_i], it_a[top_i]
            ord_i = np.argsort(mz_a, kind="mergesort")
            mz_a, it_a = mz_a[ord_i], it_a[ord_i]
        mzs_arr, its_arr = mz_a, it_a

    return {
        "prec_mz": float(prec_mz),
        "mode": int(mode_id),
        "adduct_id": int(adduct_id),
        "inst_id": int(inst_id),
        "ce_ev": float(ce_ev),
        "is_ramp": int(is_ramp),
        "mzs": mzs_arr,
        "its": its_arr,
    }


def build_v4_prefixes_from_spectra(
    mol_spectra: Sequence[Sequence[dict[str, Any]]],
    *,
    neutral_masses: Sequence[float] | np.ndarray | None = None,
    prefix_formulas: Sequence[str | None] | None = None,
    mask_inst_ce: bool = False,
    max_seq_len: int = 1664,
    max_acqs: int = 9,
    n_softfp_slots: int = 0,
    quantize_peaks: bool = True,
    apply_enveda_pos_shift: bool = False,
) -> list[V4PrefixPrompt]:
    """Build deterministic Prefix-LM prompts directly from Kaggle/CASMI test molecule spectra.

    Matches `pack_denovo_v4_data.py` + `train_denovo_prefixlm_v4_ddp.py` peak featurization,
    neutral losses, isotope clusters, cross-CE breakdown curves, and polar/monomer ordering.
    Setting `mask_inst_ce=True` replaces every acquisition's instrument/CE/ramp tokens with
    `<UNK>` (`INST_UNK`, `CE_BASE`, `is_ramp=0`) for the zero-cost multi-view TTA freebie.
    """
    prompts: list[V4PrefixPrompt] = []
    for mi, raw_specs in enumerate(mol_spectra):
        acqs_all: list[dict[str, Any]] = []
        for sp in raw_specs:
            norm = normalize_spectrum_dict(
                sp,
                quantize_peaks=quantize_peaks,
                apply_enveda_pos_shift=apply_enveda_pos_shift,
                min_peaks=1,
            )
            if norm is not None:
                acqs_all.append(norm)

        # Prefer acquisitions with >=3 peaks when available (matches packer), keeping >=1 peak fallback
        rich = [a for a in acqs_all if len(a["mzs"]) >= 3]
        pool_acqs = rich if rich else acqs_all

        if pool_acqs:
            sp_idx = np.arange(len(pool_acqs), dtype=np.int64)
            sp_mode = np.array([a["mode"] for a in pool_acqs], dtype=np.int8)
            sp_add = np.array([a["adduct_id"] for a in pool_acqs], dtype=np.int16)
            sp_ce = np.array([a["ce_ev"] for a in pool_acqs], dtype=np.float32)
            chosen_idx = select_acquisitions(sp_idx, sp_mode, sp_add, sp_ce, max_acqs=max_acqs)
            chosen_acqs = [pool_acqs[i] for i in chosen_idx]
        else:
            chosen_acqs = []

        if neutral_masses is not None and mi < len(neutral_masses) and math.isfinite(float(neutral_masses[mi])) and float(neutral_masses[mi]) > 0.0:
            meas_nm = float(neutral_masses[mi])
        elif chosen_acqs:
            meas_nm = float(np.median([implied_neutral_mass(a["prec_mz"], a["adduct_id"]) for a in chosen_acqs]))
        else:
            meas_nm = 0.0

        pf_mi = (
            str(prefix_formulas[mi]).strip()
            if (prefix_formulas is not None and mi < len(prefix_formulas) and prefix_formulas[mi])
            else None
        )
        tok_arr, _, pv, pvl, pe, _ = build_p2s_sequence(
            acqs=chosen_acqs,
            neutral_mass=meas_nm,
            target_tokens=None,
            max_seq_len=max_seq_len,
            drop_inst_ce=bool(mask_inst_ce),
            n_softfp_slots=int(n_softfp_slots),
            prefix_formula=pf_mi,
        )
        prompts.append(
            V4PrefixPrompt(
                tokens=tok_arr,
                phys_vals=pv,
                phys_valid=pvl,
                prefix_len=int(pe),
                neutral_mass=float(meas_nm),
                acqs=chosen_acqs,
                mask_inst_ce=bool(mask_inst_ce),
            )
        )
    return prompts


def build_v4_prefixes_from_parquet(
    test_parquet: str | Path,
    molecule_ids: Sequence[str] | None = None,
    *,
    mask_inst_ce: bool = False,
    max_seq_len: int = 1664,
    max_acqs: int = 9,
    n_softfp_slots: int = 0,
) -> tuple[list[str], list[V4PrefixPrompt]]:
    """Convenience loader building V4 prefixes directly from a Kaggle `test.parquet` file."""
    import pandas as pd

    df = pd.read_parquet(test_parquet)
    if molecule_ids is not None:
        ordered_ids = [str(m) for m in molecule_ids]
        id_set = set(ordered_ids)
        df = df[df["molecule_id"].astype(str).isin(id_set)]
    else:
        ordered_ids = list(dict.fromkeys(df["molecule_id"].astype(str).tolist()))

    m2i = {m: i for i, m in enumerate(ordered_ids)}
    mol_specs: list[list[dict[str, Any]]] = [[] for _ in ordered_ids]
    for row in df.to_dict(orient="records"):
        mid = str(row["molecule_id"])
        if mid in m2i:
            mol_specs[m2i[mid]].append(row)

    prompts = build_v4_prefixes_from_spectra(
        mol_specs,
        mask_inst_ce=mask_inst_ce,
        max_seq_len=max_seq_len,
        max_acqs=max_acqs,
        n_softfp_slots=n_softfp_slots,
    )
    return ordered_ids, prompts


# ===========================================================================
# 7. Canonical SMILES + Exact `20 ppm / 0.005 Da` Mass Gate
# ===========================================================================
_TAUT_ENUM: Any = None


def _get_taut_enum() -> Any:
    global _TAUT_ENUM
    if _TAUT_ENUM is None and HAS_RDKIT and rdMolStandardize is not None:
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(128)
        te.SetMaxTransforms(256)
        _TAUT_ENUM = te
    return _TAUT_ENUM


def canonicalize_v4_smiles(
    smi: str,
    *,
    min_heavy_atoms: int = 4,
    require_neutral: bool = True,
) -> tuple[str, str, str, float, str] | None:
    """Validate & canonicalize a generated SMILES -> `(v13_key, raw_ik14, canon_smiles, exact_mass, formula)`."""
    if not HAS_RDKIT or Chem is None or not smi:
        return None
    s = str(smi).strip()
    if not s or "." in s:
        return None
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        if mol.GetNumHeavyAtoms() < min_heavy_atoms:
            return None
        if require_neutral and Chem.GetFormalCharge(mol) != 0:
            return None
        Chem.RemoveStereochemistry(mol)
        csmi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        if not csmi or "." in csmi:
            return None
        mass = float(Descriptors.ExactMolWt(mol))
        frm = str(rdMolDescriptors.CalcMolFormula(mol))
        raw_ik = Chem.MolToInchiKey(mol)
        if not raw_ik or len(raw_ik) < 14:
            return None
        raw14 = raw_ik[:14]
        try:
            te = _get_taut_enum()
            taut = te.Canonicalize(mol) if te is not None else mol
            v13_ik = Chem.MolToInchiKey(taut)
            v13 = v13_ik[:14] if (v13_ik and len(v13_ik) >= 14) else raw14
        except Exception:
            v13 = raw14
        return v13, raw14, csmi, mass, frm
    except Exception:
        return None


def passes_mass_gate(
    cand_exact_mass: float,
    meas_neutral_mass: float,
    *,
    mass_ppm_tol: float = 20.0,
    mass_da_tol: float = 0.005,
) -> tuple[bool, float]:
    """Check whether `cand_exact_mass` passes the `20 ppm / 0.005 Da` precursor neutral mass gate.

    Returns `(is_valid, ppm_err)`.
    """
    if not math.isfinite(cand_exact_mass) or cand_exact_mass <= 0.0:
        return False, float("inf")
    if not math.isfinite(meas_neutral_mass) or meas_neutral_mass <= 0.0:
        return True, 0.0
    diff_da = abs(float(cand_exact_mass) - float(meas_neutral_mass))
    ppm_err = diff_da / max(float(meas_neutral_mass), 1.0) * 1e6
    eff_da = max(float(mass_da_tol), float(meas_neutral_mass) * float(mass_ppm_tol) * 1e-6)
    return (diff_da <= eff_da), float(ppm_err)


# ===========================================================================
# 8. Batched KV-Cached Beam Decoding (`beam_decode_batch`, `generate_v4_beams`)
# ===========================================================================
def prepare_softfp_inputs(
    model: DeNovoPrefixLMv4Infer,
    n_mols: int,
    *,
    softfp: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
    softfp_vec: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
    softfp_valid: np.ndarray | torch.Tensor | Sequence[bool] | None = None,
) -> tuple[int, torch.Tensor | None, torch.Tensor | None]:
    """Resolve opt-in Stage-2 Soft-FP conditioning tensors cleanly & fail-closed.

    - For Stage-1 checkpoints (`model.cfg.use_softfp == False`): ALWAYS returns `(0, None, None)`
      (100% backward-compatible).
    - For Stage-2 checkpoints (`model.cfg.use_softfp == True`):
      - ALWAYS returns `n_softfp_slots = model.cfg.softfp_slots` so prompts include the exact
        `TOK_SOFTFP` prefix slots used during training.
      - When `softfp_vec`/`softfp` is `None`: returns `(n_slots, zeros, all_False)` so
        `SoftFPResidualEncoder` emits `null_slots` (matching Stage-2's spectrum-only arm bit-for-bit).
      - When `softfp_vec`/`softfp` is provided (`uint8` auto-scaled `/255.0`, or float `[0, 1]`,
        1D `[D]` when `n_mols == 1`, 2D `[n_mols, D]`, or per-mol sequence with optional `None`):
        validates exact `D == model.cfg.softfp_dim`, defaults `softfp_valid` from row presence &
        finiteness when omitted, and zeroes invalid rows so `fc1` never encounters NaN/Inf.
    """
    if softfp is not None and softfp_vec is not None:
        raise ValueError("Pass only one of `softfp` or `softfp_vec`, not both.")
    raw = softfp_vec if softfp_vec is not None else softfp

    if not model.cfg.use_softfp or model.softfp_enc is None:
        return 0, None, None

    n_slots = int(model.cfg.softfp_slots)
    dim = int(model.cfg.softfp_dim)
    if n_mols == 0:
        return n_slots, torch.zeros((0, dim), dtype=torch.float32), torch.zeros(0, dtype=torch.bool)

    if raw is None:
        return n_slots, torch.zeros((n_mols, dim), dtype=torch.float32), torch.zeros(n_mols, dtype=torch.bool)

    def _to_fp32_1d(item: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(item, torch.Tensor):
            t = item.detach().cpu()
            t = t.float() / 255.0 if t.dtype == torch.uint8 else t.float()
        else:
            arr = np.asarray(item)
            t = torch.from_numpy(arr.astype(np.float32) / 255.0) if arr.dtype == np.uint8 else torch.from_numpy(arr.astype(np.float32))
        return t

    if isinstance(raw, (list, tuple)) and (len(raw) == 0 or raw[0] is None or isinstance(raw[0], (np.ndarray, torch.Tensor))):
        if len(raw) != n_mols:
            raise ValueError(f"softfp sequence length {len(raw)} != n_mols {n_mols}")
        sfp_t = torch.zeros((n_mols, dim), dtype=torch.float32)
        inferred_valid = torch.zeros(n_mols, dtype=torch.bool)
        for i, item in enumerate(raw):
            if item is None:
                continue
            v = _to_fp32_1d(item)
            if v.ndim != 1 or int(v.shape[0]) != dim:
                raise ValueError(f"softfp_vec[{i}] shape {tuple(v.shape)} != ({dim},)")
            if bool(torch.isfinite(v).all()):
                sfp_t[i] = v
                inferred_valid[i] = True
    else:
        t = _to_fp32_1d(raw) if isinstance(raw, (np.ndarray, torch.Tensor)) else _to_fp32_1d(np.asarray(raw))
        if t.ndim == 1:
            if n_mols != 1:
                raise ValueError(f"1D softfp_vec of shape {tuple(t.shape)} requires n_mols==1 (got {n_mols})")
            t = t.unsqueeze(0)
        if t.ndim != 2 or int(t.shape[0]) != n_mols or int(t.shape[1]) != dim:
            raise ValueError(f"softfp_vec shape {tuple(t.shape)} != ({n_mols}, {dim})")
        inferred_valid = torch.isfinite(t).all(dim=-1)
        sfp_t = torch.where(
            inferred_valid.unsqueeze(-1),
            torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(t),
        )

    if softfp_valid is not None:
        v_user = torch.as_tensor(softfp_valid, dtype=torch.bool).cpu()
        if v_user.ndim == 0 and n_mols == 1:
            v_user = v_user.unsqueeze(0)
        if v_user.ndim != 1 or int(v_user.shape[0]) != n_mols:
            raise ValueError(f"softfp_valid shape {tuple(v_user.shape)} != ({n_mols},)")
        eff_valid = v_user & inferred_valid
        sfp_t = torch.where(eff_valid.unsqueeze(-1), sfp_t, torch.zeros_like(sfp_t))
    else:
        eff_valid = inferred_valid

    return n_slots, sfp_t, eff_valid


@torch.no_grad()
def beam_decode_batch(
    model: DeNovoPrefixLMv4Infer,
    prompts: Sequence[V4PrefixPrompt | tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    *,
    beam_size: int = 64,
    max_new_tokens: int = 256,
    device: torch.device | str | None = None,
    dtype: torch.dtype | str | None = None,
    softfp: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
    softfp_valid: np.ndarray | torch.Tensor | Sequence[bool] | None = None,
    softfp_vec: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
) -> list[list[tuple[list[int], float]]]:
    """Batched Prefix-LM KV-cached beam search (100% T4 `sm_75` fp16 & CPU fp32 safe).

    All `log_softmax` and beam-score accumulations execute in `fp32` to prevent `fp16`
    underflow/overflow on Kaggle T4.
    """
    B_q = len(prompts)
    if B_q == 0:
        return []
    K = max(1, int(beam_size))
    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    infer_dt = (
        resolve_v4_infer_dtype(dev, dtype=dtype)
        if dtype is not None
        else next(model.parameters()).dtype
    )

    tuples = [p.as_prompt_tuple() if isinstance(p, V4PrefixPrompt) else p for p in prompts]
    P_max = max(int(p[3]) for p in tuples)
    tok_pad = np.full((B_q, P_max), TOK_PAD, dtype=np.int64)
    pv_pad = np.zeros((B_q, P_max, model.cfg.phys_dim), dtype=np.float32)
    pvl_pad = np.zeros((B_q, P_max, model.cfg.phys_dim), dtype=np.bool_)
    p_lens = np.zeros(B_q, dtype=np.int64)
    for i, (t, pv, pvl, pl) in enumerate(tuples):
        pl_i = int(pl)
        tok_pad[i, :pl_i] = t[:pl_i]
        pv_pad[i, :pl_i] = pv[:pl_i]
        pvl_pad[i, :pl_i] = pvl[:pl_i]
        p_lens[i] = pl_i

    tok_t = torch.from_numpy(tok_pad).to(dev)
    pv_t = torch.from_numpy(pv_pad).to(dev)
    pvl_t = torch.from_numpy(pvl_pad).to(dev)
    pl_t = torch.from_numpy(p_lens).to(dev)
    _, sfp_cpu, sfpv_cpu = prepare_softfp_inputs(
        model, B_q, softfp=softfp, softfp_vec=softfp_vec, softfp_valid=softfp_valid
    )
    sfp_t = sfp_cpu.to(dev) if sfp_cpu is not None else None
    sfpv_t = sfpv_cpu.to(dev) if sfpv_cpu is not None else None

    with _autocast_ctx(dev, infer_dt):
        logits0, kv_caches, cache_valid = model.prefill_kv(tok_t, pl_t, pv_t, pvl_t, sfp_t, sfpv_t)

    V = model.cfg.vocab_size
    K_eff = min(K, V)
    logp0 = F.log_softmax(logits0.float(), dim=-1)  # [B_q, V] in fp32
    top_lp, top_tok = torch.topk(logp0, k=K_eff, dim=-1)  # [B_q, K_eff]

    # Share `[B_q, H, P_max, D]` prefix KV across all K_eff beams (ZERO K_eff-x prefix duplication -> <1 GB VRAM!)
    has_prefix_pad = bool((p_lens < P_max).any())
    kv_gen: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    pos_exp = pl_t.repeat_interleave(K_eff).unsqueeze(1)  # exact next RoPE position = P_b

    beam_scores = top_lp.clone()  # [B_q, K_eff] fp32
    seqs = top_tok.unsqueeze(-1)  # [B_q, K_eff, 1]
    finished = top_tok == TOK_EOS

    for _ in range(1, max(1, int(max_new_tokens))):
        if bool(finished.all()):
            break
        cur_tok = seqs[:, :, -1].reshape(B_q * K_eff, 1)
        with _autocast_ctx(dev, infer_dt):
            logits, kv_gen = model.step_kv_shared_prefix(
                cur_tok, pos_exp, kv_caches, cache_valid, kv_gen, B_q, K_eff, has_prefix_pad
            )
        pos_exp = pos_exp + 1

        step_lp = F.log_softmax(logits.float(), dim=-1).view(B_q, K_eff, V)  # fp32
        if bool(finished.any()):
            fin_mask = finished.unsqueeze(-1)
            frozen_lp = torch.full_like(step_lp, -1e9)
            frozen_lp[:, :, TOK_PAD] = 0.0
            step_lp = torch.where(fin_mask, frozen_lp, step_lp)

        cand_scores = beam_scores.unsqueeze(-1) + step_lp  # [B_q, K_eff, V]
        flat_scores = cand_scores.view(B_q, K_eff * V)
        best_scores, best_idx = torch.topk(flat_scores, k=K_eff, dim=-1)

        parent_beam = best_idx // V
        next_tok = best_idx % V

        seqs = torch.gather(seqs, 1, parent_beam.unsqueeze(-1).expand(-1, -1, seqs.shape[-1]))
        seqs = torch.cat([seqs, next_tok.unsqueeze(-1)], dim=-1)
        finished = torch.gather(finished, 1, parent_beam) | (next_tok == TOK_EOS)
        beam_scores = best_scores

        base_off = (torch.arange(B_q, device=dev) * K_eff).unsqueeze(1)
        gather_flat = (base_off + parent_beam).reshape(B_q * K_eff)
        kv_gen = [(k_g.index_select(0, gather_flat), v_g.index_select(0, gather_flat)) for k_g, v_g in kv_gen]

    seqs_np = seqs.cpu().numpy()
    scores_np = beam_scores.cpu().numpy()
    results: list[list[tuple[list[int], float]]] = []
    for qi in range(B_q):
        q_out: list[tuple[list[int], float]] = []
        for bi in range(K_eff):
            tok_list = seqs_np[qi, bi].tolist()
            if TOK_EOS in tok_list:
                tok_list = tok_list[: tok_list.index(TOK_EOS) + 1]
            q_out.append((tok_list, float(scores_np[qi, bi])))
        results.append(q_out)
    return results


def _logsumexp_pair(a: float, b: float) -> float:
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


@torch.no_grad()
def generate_v4_beams(
    model: DeNovoPrefixLMv4Infer,
    mol_spectra: Sequence[Sequence[dict[str, Any]]],
    *,
    neutral_masses: Sequence[float] | np.ndarray | None = None,
    beam_size: int = 64,
    max_new_tokens: int = 256,
    batch_size: int | None = None,
    include_unk_view: bool = True,
    mass_ppm_tol: float = 20.0,
    mass_da_tol: float = 0.005,
    apply_mass_gate: bool = True,
    score_s2p: bool = False,
    s2p_top_k: int = 32,
    s2p_weight: float = 0.15,
    max_acqs: int = 9,
    device: torch.device | str | None = None,
    dtype: torch.dtype | str | None = None,
    softfp: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
    softfp_valid: np.ndarray | torch.Tensor | Sequence[bool] | None = None,
    softfp_vec: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
    prefix_formulas: Sequence[str | None] | None = None,
) -> list[list[dict[str, Any]]]:
    """Generate canonical mass-gated SMILES candidates from `DeNovo-PrefixLM-V4` (normal + `<UNK>` views).

    Returns one list of candidate dicts per molecule, sorted by fused score, each containing:
      - `v13_key`, `raw_ik14`, `smiles`, `formula`, `exact_mass`, `ppm_err`, `mass_valid`
      - `v4_p2s_norm`, `v4_p2s_unk`, `v4_p2s_fused`, `v4_s2p_norm`
      - `v4_rank_norm`, `v4_rank_unk`, `v4_rank`
      - `in_v4_norm`, `in_v4_unk`
    """
    n_mols = len(mol_spectra)
    if n_mols == 0:
        return []

    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    infer_dt = (
        resolve_v4_infer_dtype(dev, dtype=dtype)
        if dtype is not None
        else next(model.parameters()).dtype
    )
    # Keep KV-cache VRAM strictly inside T4 15 GB budget when beam_size=64
    eff_bs = int(batch_size) if batch_size is not None else (2 if int(beam_size) >= 48 else 4)
    eff_bs = max(1, eff_bs)

    n_sfp, sfp_all, sfpv_all = prepare_softfp_inputs(
        model, n_mols, softfp=softfp, softfp_vec=softfp_vec, softfp_valid=softfp_valid
    )
    prompts_norm = build_v4_prefixes_from_spectra(
        mol_spectra,
        neutral_masses=neutral_masses,
        prefix_formulas=prefix_formulas,
        mask_inst_ce=False,
        max_seq_len=model.cfg.max_seq_len,
        max_acqs=max_acqs,
        n_softfp_slots=n_sfp,
    )
    prompts_unk = (
        build_v4_prefixes_from_spectra(
            mol_spectra,
            neutral_masses=neutral_masses,
            prefix_formulas=prefix_formulas,
            mask_inst_ce=True,
            max_seq_len=model.cfg.max_seq_len,
            max_acqs=max_acqs,
            n_softfp_slots=n_sfp,
        )
        if include_unk_view
        else None
    )

    def _run_view(p_list: list[V4PrefixPrompt]) -> list[list[tuple[list[int], float]]]:
        out_v: list[list[tuple[list[int], float]]] = []
        for s in range(0, n_mols, eff_bs):
            e = min(n_mols, s + eff_bs)
            sfp_ch = sfp_all[s:e] if sfp_all is not None else None
            sfpv_ch = sfpv_all[s:e] if sfpv_all is not None else None
            out_v.extend(
                beam_decode_batch(
                    model,
                    p_list[s:e],
                    beam_size=beam_size,
                    max_new_tokens=max_new_tokens,
                    device=dev,
                    dtype=infer_dt,
                    softfp=sfp_ch,
                    softfp_valid=sfpv_ch,
                )
            )
        return out_v

    beams_norm = _run_view(prompts_norm)
    beams_unk = _run_view(prompts_unk) if prompts_unk is not None else [[] for _ in range(n_mols)]

    all_out: list[list[dict[str, Any]]] = []
    for mi in range(n_mols):
        meas_nm = float(prompts_norm[mi].neutral_mass)

        has_pf_mi = bool(prefix_formulas is not None and mi < len(prefix_formulas) and prefix_formulas[mi])

        def _parse_view(beam_list: list[tuple[list[int], float]]) -> dict[str, dict[str, Any]]:
            by_v13: dict[str, dict[str, Any]] = {}
            for tok_seq, lp in beam_list:
                _, smi = decode_struct_target(tok_seq, formula_in_prefix=has_pf_mi)
                parsed = canonicalize_v4_smiles(smi)
                if parsed is None:
                    continue
                v13, raw14, csmi, mass, frm = parsed
                is_ok, ppm_err = passes_mass_gate(
                    mass, meas_nm, mass_ppm_tol=mass_ppm_tol, mass_da_tol=mass_da_tol
                )
                if apply_mass_gate and not is_ok:
                    continue
                prev = by_v13.get(v13)
                if prev is None or float(lp) > float(prev["lp"]):
                    by_v13[v13] = {
                        "v13_key": v13,
                        "raw_ik14": raw14,
                        "smiles": csmi,
                        "formula": frm,
                        "exact_mass": mass,
                        "ppm_err": ppm_err,
                        "mass_valid": bool(is_ok),
                        "lp": float(lp),
                    }
            # Assign 1-indexed ranks within this view
            ordered = sorted(by_v13.values(), key=lambda c: (0 if c["mass_valid"] else 1, -c["lp"]))
            for rk, c in enumerate(ordered, start=1):
                c["rank"] = rk
            return by_v13

        c_norm = _parse_view(beams_norm[mi])
        c_unk = _parse_view(beams_unk[mi])

        merged: dict[str, dict[str, Any]] = {}
        for v13 in set(c_norm.keys()) | set(c_unk.keys()):
            rn = c_norm.get(v13)
            ru = c_unk.get(v13)
            base = rn if rn is not None else ru
            assert base is not None
            lp_n = float(rn["lp"]) if rn is not None else float("nan")
            lp_u = float(ru["lp"]) if ru is not None else float("nan")
            if rn is not None and ru is not None:
                fused = _logsumexp_pair(lp_n, lp_u)
            elif rn is not None:
                fused = lp_n
            else:
                fused = lp_u
            merged[v13] = {
                "v13_key": base["v13_key"],
                "raw_ik14": base["raw_ik14"],
                "smiles": base["smiles"],
                "formula": base["formula"],
                "exact_mass": float(base["exact_mass"]),
                "ppm_err": float(base["ppm_err"]),
                "mass_valid": bool(base["mass_valid"]),
                "in_v4_norm": 1 if rn is not None else 0,
                "in_v4_unk": 1 if ru is not None else 0,
                "v4_p2s_norm": lp_n,
                "v4_p2s_unk": lp_u,
                "v4_p2s_fused": float(fused),
                "v4_s2p_norm": float("nan"),
                "v4_rank_norm": int(rn["rank"]) if rn is not None else 999,
                "v4_rank_unk": int(ru["rank"]) if ru is not None else 999,
                "v4_rank": 999,
            }

        ordered_m = sorted(merged.values(), key=lambda c: (0 if c["mass_valid"] else 1, -c["v4_p2s_fused"]))
        if score_s2p and ordered_m and prompts_norm[mi].acqs:
            top_c = ordered_m[: max(1, int(s2p_top_k))]
            s2p_arr = score_s2p_candidates(
                model,
                [(c["formula"], c["smiles"], c["exact_mass"]) for c in top_c],
                prompts_norm[mi].acqs,
                device=dev,
                dtype=infer_dt,
            )
            p2s_arr = np.array([c["v4_p2s_fused"] for c in top_c], dtype=np.float64)
            p2s_sd = float(np.std(p2s_arr))
            s2p_sd = float(np.std(s2p_arr))
            p2s_z = (p2s_arr - float(np.mean(p2s_arr))) / p2s_sd if p2s_sd > 1e-8 else np.zeros_like(p2s_arr)
            s2p_z = (s2p_arr - float(np.mean(s2p_arr))) / s2p_sd if s2p_sd > 1e-8 else np.zeros_like(s2p_arr)
            for idx_c, c in enumerate(top_c):
                c["v4_s2p_norm"] = float(s2p_arr[idx_c])
                c["_s2p_sort"] = (100.0 if c["mass_valid"] else 0.0) + float(p2s_z[idx_c]) + float(s2p_weight) * float(s2p_z[idx_c])
            top_c.sort(key=lambda c: -float(c.pop("_s2p_sort")))
            ordered_m = top_c + ordered_m[len(top_c) :]

        for rk, c in enumerate(ordered_m, start=1):
            c["v4_rank"] = rk
        all_out.append(ordered_m)

    return all_out


# ===========================================================================
# 9. Fast Prefix-KV-Cached `p2s` & Reverse `s2p` Union Cross-Scoring
# ===========================================================================
@torch.no_grad()
def score_p2s_from_kv(
    model: DeNovoPrefixLMv4Infer,
    prompt: V4PrefixPrompt,
    candidates: Sequence[tuple[str, str]],
    *,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    dtype: torch.dtype | str | None = None,
    softfp_1: np.ndarray | torch.Tensor | None = None,
    softfp_valid_1: np.ndarray | torch.Tensor | bool | None = None,
    softfp_vec: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Teacher-forced sum log-likelihood `sum log P([FORM..BAR..SMILES..EOS] | prefix)` via cached prefix KV.

    Args:
      prompt: single-molecule `V4PrefixPrompt`.
      candidates: sequence of `(formula, canon_smiles)` pairs (`("", "")` -> `nan`).
    Returns:
      `float64[len(candidates)]` exact sum log-probs matching `beam_decode_batch` & `forward_backbone` (`< 1e-5`).
    """
    n_c = len(candidates)
    out = np.full(n_c, np.nan, dtype=np.float64)
    if n_c == 0:
        return out

    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    infer_dt = (
        resolve_v4_infer_dtype(dev, dtype=dtype)
        if dtype is not None
        else next(model.parameters()).dtype
    )

    P = int(prompt.prefix_len)
    max_tgt = max(1, int(model.cfg.max_seq_len) - P)
    valid_idxs: list[int] = []
    tgt_seqs: list[list[int]] = []
    for ci, (frm, smi) in enumerate(candidates):
        if not frm or not smi:
            continue
        seq = encode_struct_target(frm, smi)[:max_tgt]
        if not seq:
            continue
        valid_idxs.append(ci)
        tgt_seqs.append(seq)

    if not valid_idxs:
        return out

    # 1. Prefill spectrum prefix ONCE ([1, P])
    tok_1 = torch.from_numpy(prompt.tokens[:P][None, :]).to(dev)
    pv_1 = torch.from_numpy(prompt.phys_vals[:P][None, :, :]).to(dev)
    pvl_1 = torch.from_numpy(prompt.phys_valid[:P][None, :, :]).to(dev)
    pl_1 = torch.tensor([P], dtype=torch.long, device=dev)
    _, sfp_cpu, sfpv_cpu = prepare_softfp_inputs(
        model, 1, softfp=softfp_1, softfp_vec=softfp_vec, softfp_valid=softfp_valid_1
    )
    sfp_1 = sfp_cpu.to(dev) if sfp_cpu is not None else None
    sfpv_1 = sfpv_cpu.to(dev) if sfpv_cpu is not None else None

    with _autocast_ctx(dev, infer_dt):
        logits0, kv_prefix, pref_valid = model.prefill_kv(tok_1, pl_1, pv_1, pvl_1, sfp_1, sfpv_1)
    logp0_f = F.log_softmax(logits0.float(), dim=-1).double()  # [1, V] fp64 for ULP-exact sum

    # 2. Score candidate suffixes in chunks reusing `kv_prefix` (~20x faster on T4!)
    bs = max(1, int(batch_size))
    for st in range(0, len(valid_idxs), bs):
        en = min(len(valid_idxs), st + bs)
        chunk = tgt_seqs[st:en]
        B_c = len(chunk)
        lens = [len(s) for s in chunk]
        T_max = max(lens)

        # First token logp comes directly from `logits0` (at SEP position P-1)
        first_toks = torch.tensor([s[0] for s in chunk], dtype=torch.long, device=dev)
        scores_b = logp0_f[0].index_select(0, first_toks)  # [B_c] fp64

        if T_max > 1:
            T_in = T_max - 1
            x_in = torch.full((B_c, T_in), TOK_PAD, dtype=torch.long, device=dev)
            y_tgt = torch.full((B_c, T_in), TOK_PAD, dtype=torch.long, device=dev)
            mask = torch.zeros((B_c, T_in), dtype=torch.float64, device=dev)
            for bi, s in enumerate(chunk):
                L_i = len(s) - 1
                if L_i > 0:
                    x_in[bi, :L_i] = torch.tensor(s[:L_i], dtype=torch.long, device=dev)
                    y_tgt[bi, :L_i] = torch.tensor(s[1 : L_i + 1], dtype=torch.long, device=dev)
                    mask[bi, :L_i] = 1.0

            with _autocast_ctx(dev, infer_dt):
                suf_logits = model.forward_suffix_kv(x_in, start_pos=P, kv_prefix=kv_prefix, prefix_valid=pref_valid)
            suf_lp = F.log_softmax(suf_logits.float(), dim=-1).double()
            tok_lp = suf_lp.gather(-1, y_tgt.unsqueeze(-1)).squeeze(-1)
            scores_b = scores_b + (tok_lp * mask).sum(dim=1)

        scores_np = scores_b.cpu().numpy()
        for bi, orig_ci in enumerate(valid_idxs[st:en]):
            out[orig_ci] = float(scores_np[bi])

    return out


@torch.no_grad()
def score_s2p_candidates(
    model: DeNovoPrefixLMv4Infer,
    candidates: Sequence[tuple[str, str, float]],
    acqs: Sequence[dict[str, Any]],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | str | None = None,
    max_acqs: int = 4,
    max_seq_len: int = 640,
    batch_size: int = 32,
) -> np.ndarray:
    """Score `(formula, canon_smiles, exact_mass)` candidates via V4's reverse `S2P` mean token log-likelihood."""
    n_cand = len(candidates)
    out = np.full(n_cand, np.nan, dtype=np.float64)
    if n_cand == 0 or not acqs:
        return out

    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    infer_dt = (
        resolve_v4_infer_dtype(dev, dtype=dtype)
        if dtype is not None
        else next(model.parameters()).dtype
    )

    use_acqs = list(acqs)[: max(1, int(max_acqs))]
    eff_len = min(int(max_seq_len), int(model.cfg.max_seq_len))
    rows: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    for ci, (frm, smi, mass) in enumerate(candidates):
        if not frm or not smi or not math.isfinite(float(mass)):
            continue
        for acq in use_acqs:
            if len(acq.get("mzs", ())) == 0:
                continue
            t_arr, lw_arr, pv, pvl, pe, vlen = build_s2p_sequence(
                frm, smi, float(mass), acq, max_seq_len=eff_len, drop_inst_ce=False
            )
            if vlen > pe:
                rows.append((ci, t_arr, lw_arr, pv, pvl, pe, vlen))

    if not rows:
        return out

    sums = np.zeros(n_cand, dtype=np.float64)
    cnts = np.zeros(n_cand, dtype=np.float64)
    bs = max(1, int(batch_size))

    for start in range(0, len(rows), bs):
        chunk = rows[start : start + bs]
        # Trim batch sequence length to max valid_len in chunk for faster T4 throughput!
        L_trim = max(r[6] for r in chunk)
        toks = torch.from_numpy(np.stack([r[1][:L_trim] for r in chunk])).to(dev)
        lw = torch.from_numpy(np.stack([r[2][:L_trim] for r in chunk])).to(dev)
        pv = torch.from_numpy(np.stack([r[3][:L_trim] for r in chunk])).to(dev)
        pvl = torch.from_numpy(np.stack([r[4][:L_trim] for r in chunk])).to(dev)
        pe = torch.tensor([r[5] for r in chunk], device=dev, dtype=torch.int32)

        with _autocast_ctx(dev, infer_dt):
            h = model.forward_backbone(toks, pe, pv, pvl)
            logits = model.project_logits(h[:, :-1])
        logp = F.log_softmax(logits.float(), dim=-1)
        tgt = toks[:, 1:].unsqueeze(-1)
        tok_lp = torch.gather(logp, -1, tgt).squeeze(-1)
        w = lw[:, :-1]
        seq_lp = (tok_lp * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        seq_np = seq_lp.cpu().numpy()
        for j, r in enumerate(chunk):
            sums[r[0]] += float(seq_np[j])
            cnts[r[0]] += 1.0

    for ci in range(n_cand):
        if cnts[ci] > 0.0:
            out[ci] = sums[ci] / cnts[ci]
    return out


def _coerce_candidate_tuple(
    cand: str | dict[str, Any] | tuple[str, str, float],
    parse_cache: dict[str, tuple[str, str, float] | None],
) -> tuple[str, str, float] | None:
    if isinstance(cand, tuple) and len(cand) == 3:
        frm, smi, mass = str(cand[0]), str(cand[1]), float(cand[2])
        return (frm, smi, mass) if (frm and smi and math.isfinite(mass)) else None
    if isinstance(cand, dict):
        smi = str(cand.get("smiles") or "").strip()
        frm = str(cand.get("formula") or "").strip()
        mass_raw = cand.get("exact_mass", cand.get("mass"))
        if smi and frm and mass_raw is not None and math.isfinite(float(mass_raw)):
            return (frm, smi, float(mass_raw))
        cand_s = smi
    else:
        cand_s = str(cand or "").strip()
    if not cand_s:
        return None
    if cand_s in parse_cache:
        return parse_cache[cand_s]
    parsed = canonicalize_v4_smiles(cand_s, min_heavy_atoms=1, require_neutral=False)
    res = (parsed[4], parsed[2], parsed[3]) if parsed is not None else None
    parse_cache[cand_s] = res
    return res


@torch.no_grad()
def score_v4_union(
    model: DeNovoPrefixLMv4Infer,
    mol_spectra: Sequence[Sequence[dict[str, Any]]],
    mol_candidates: Sequence[Sequence[str | dict[str, Any] | tuple[str, str, float]]],
    *,
    neutral_masses: Sequence[float] | np.ndarray | None = None,
    include_unk_view: bool = True,
    score_s2p: bool = True,
    s2p_max_acqs: int = 4,
    s2p_max_seq_len: int = 640,
    cand_batch_size: int = 32,
    max_acqs: int = 9,
    device: torch.device | str | None = None,
    dtype: torch.dtype | str | None = None,
    softfp: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
    softfp_valid: np.ndarray | torch.Tensor | Sequence[bool] | None = None,
    softfp_vec: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor | None] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Teacher-forced cross-scoring of ANY union candidate pool (`v4 ∪ l11 ∪ dv3 ∪ his[m]`).

    Computes per molecule:
      - `v4_p2s_norm`: exact prefix-KV-cached teacher-forced `p2s` sum log-prob (normal view)
      - `v4_p2s_unk`: exact prefix-KV-cached teacher-forced `p2s` sum log-prob (`<UNK>` inst/CE view)
      - `v4_s2p_norm`: exact reverse `s2p` mean peak log-prob (if `score_s2p=True`, else `nan`)
    """
    n_mols = len(mol_spectra)
    if len(mol_candidates) != n_mols:
        raise ValueError(f"mol_spectra ({n_mols}) and mol_candidates ({len(mol_candidates)}) length mismatch")
    if n_mols == 0:
        return []

    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    infer_dt = (
        resolve_v4_infer_dtype(dev, dtype=dtype)
        if dtype is not None
        else next(model.parameters()).dtype
    )

    n_sfp, sfp_all, sfpv_all = prepare_softfp_inputs(
        model, n_mols, softfp=softfp, softfp_vec=softfp_vec, softfp_valid=softfp_valid
    )
    prompts_norm = build_v4_prefixes_from_spectra(
        mol_spectra,
        neutral_masses=neutral_masses,
        prefix_formulas=prefix_formulas,
        mask_inst_ce=False,
        max_seq_len=model.cfg.max_seq_len,
        max_acqs=max_acqs,
        n_softfp_slots=n_sfp,
    )
    prompts_unk = (
        build_v4_prefixes_from_spectra(
            mol_spectra,
            neutral_masses=neutral_masses,
            prefix_formulas=prefix_formulas,
            mask_inst_ce=True,
            max_seq_len=model.cfg.max_seq_len,
            max_acqs=max_acqs,
            n_softfp_slots=n_sfp,
        )
        if include_unk_view
        else None
    )

    parse_cache: dict[str, tuple[str, str, float] | None] = {}
    results: list[dict[str, np.ndarray]] = []

    for mi in range(n_mols):
        cands_raw = mol_candidates[mi]
        n_c = len(cands_raw)
        if n_c == 0:
            results.append(
                {
                    "v4_p2s_norm": np.empty(0, dtype=np.float64),
                    "v4_p2s_unk": np.empty(0, dtype=np.float64),
                    "v4_s2p_norm": np.empty(0, dtype=np.float64),
                }
            )
            continue

        coerced = [_coerce_candidate_tuple(c, parse_cache) for c in cands_raw]
        p2s_pairs = [(t[0], t[1]) if t is not None else ("", "") for t in coerced]
        s2p_triples = [t if t is not None else ("", "", float("nan")) for t in coerced]

        sfp_1 = sfp_all[mi : mi + 1] if sfp_all is not None else None
        sfpv_1 = sfpv_all[mi : mi + 1] if sfpv_all is not None else None

        p2s_n = score_p2s_from_kv(
            model,
            prompts_norm[mi],
            p2s_pairs,
            batch_size=cand_batch_size,
            device=dev,
            dtype=infer_dt,
            softfp_1=sfp_1,
            softfp_valid_1=sfpv_1,
        )
        if prompts_unk is not None:
            p2s_u = score_p2s_from_kv(
                model,
                prompts_unk[mi],
                p2s_pairs,
                batch_size=cand_batch_size,
                device=dev,
                dtype=infer_dt,
                softfp_1=sfp_1,
                softfp_valid_1=sfpv_1,
            )
        else:
            p2s_u = np.full(n_c, np.nan, dtype=np.float64)

        if score_s2p:
            s2p_n = score_s2p_candidates(
                model,
                s2p_triples,
                prompts_norm[mi].acqs,
                device=dev,
                dtype=infer_dt,
                max_acqs=s2p_max_acqs,
                max_seq_len=s2p_max_seq_len,
                batch_size=cand_batch_size,
            )
        else:
            s2p_n = np.full(n_c, np.nan, dtype=np.float64)

        results.append(
            {
                "v4_p2s_norm": p2s_n,
                "v4_p2s_unk": p2s_u,
                "v4_s2p_norm": s2p_n,
            }
        )

    return results


__all__ = [
    "ADDUCT_ALIASES",
    "ADDUCT_BASE",
    "ADDUCT_ORDER_RANK",
    "ADDUCT_SPEC",
    "ADDUCT_TO_ID",
    "ADDUCT_UNK_NEG",
    "ADDUCT_UNK_POS",
    "ASCII_BASE",
    "CE_BASE",
    "DeNovoPrefixLMv4",
    "DeNovoPrefixLMv4Infer",
    "INST_BASE",
    "INST_FTICR",
    "INST_IONTRAP",
    "INST_ORBITRAP",
    "INST_OTHER",
    "INST_QQQ",
    "INST_QTOF",
    "INST_TIMSTOF",
    "INST_UNK",
    "IT_BASE",
    "MILLI_BASE",
    "MODE_BASE",
    "MODE_NEG",
    "MODE_POS",
    "MODE_UNK",
    "PHYS_DIM",
    "PrefixLMAttention",
    "PrefixLMv4Config",
    "RMSNorm",
    "SoftFPResidualEncoder",
    "SwiGLUFeedForward",
    "TOK_ACQ",
    "TOK_BAR",
    "TOK_BOS",
    "TOK_EOS",
    "TOK_FORM",
    "TOK_MASS",
    "TOK_P2S",
    "TOK_PAD",
    "TOK_PK",
    "TOK_PRIOR",
    "TOK_RAMP",
    "TOK_S2P",
    "TOK_SEP",
    "TOK_SOFTFP",
    "TOK_UNK",
    "TransformerBlock",
    "V4PrefixPrompt",
    "VOCAB_SIZE",
    "WHOLE_BASE",
    "apply_rope",
    "beam_decode_batch",
    "build_p2s_sequence",
    "build_s2p_sequence",
    "build_v4_prefixes_from_parquet",
    "build_v4_prefixes_from_spectra",
    "canonicalize_v4_smiles",
    "clean_and_quantize_peaks",
    "compute_acq_peak_physics",
    "decode_struct_target",
    "encode_adduct",
    "encode_ascii_tokens",
    "encode_ce_token",
    "encode_formula_tokens",
    "encode_instrument",
    "encode_it_token",
    "encode_mass_pair",
    "encode_mode",
    "encode_struct_target",
    "generate_v4_beams",
    "implied_neutral_mass",
    "load_denovo_prefixlm_v4",
    "normalize_spectrum_dict",
    "parse_ce",
    "passes_mass_gate",
    "prepare_softfp_inputs",
    "resolve_v4_infer_dtype",
    "score_p2s_from_kv",
    "score_s2p_candidates",
    "score_v4_union",
    "select_acquisitions",
]
