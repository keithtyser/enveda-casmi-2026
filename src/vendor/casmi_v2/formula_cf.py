"""Clean-Room 100% Instrument-Blind Discrete Formula Composition Ranker (`FormulaCF`, `MIST-CF`-style).

Designed to eliminate the `timsTOF` synthetic chemistry confound (`FACTS.md:192-204`: declaring QTOF vs
timsTOF jumped discrete formula Top-1 from `69.6% -> 91.2%`) and power BOTH:
  1. `Stage 4D` `107M` PubChem candidate retrieval (replacing continuous `log1p` L1 with exact calibrated
     discrete composition log-likelihood `sum_k log P(c_k | MS1+MS2)` + `ppm` + Nitrogen-rule/RDBE physics), AND
  2. Class-3 *De Novo* formula conditioning (`DeNovo-RoPE`, `FRIGID`, `TTES`).

Key Architectural Properties:
  - **100% Provably Instrument-Blind:** `forward(...)` and `featurize_mol_specs_for_cf(...)` physically
    NEVER accept or read `inst_id`, `instrument_type`, `inst`, or `ingest_lib` -> `score(timsTOF) == score(QTOF)`
    to exact `0.000e+00` bit-level identity!
  - **Multi-Spectrum Cross-Adduct / Cross-Polarity (`Pos + Neg`) / Multi-CE Attention (`S <= 4` slots):**
    Reuses `FPNetV7MultiSpec`'s proven `SwiGLUQKBlock`, `RMSNorm`, `SinEmbV7` (extended down to `1 mDa`
    `lo=-3.0`), and `select_topk_peaks_v7` with zero code duplication.
  - **Explicit MS1 Mass-Defect & MS2 Subformula-Physics Features:**
    Injects exact fp32 MS1 fractional mass defect, Kendrick mass defects (`CH2, O, N, H2, S, F-H, Cl-H`),
    Nitrogen-rule nominal-mass parity, and a 28-dim Numba-vectorized diagnostic neutral-loss / heteroatom
    reporter-ion match bank (`H2O, NH3, CO, CO2, SO3, H3PO4, HF, HCl, HBr, HI, hexose, PO3-, SO3-, ...`).
  - **11 Calibrated Discrete Composition Heads (`351` logits):**
    `C(0..75), H(0..130), N(0..20), O(0..35), P(0..5), S(0..6), F(0..12), Cl(0..8), Br(0..5), I(0..4), RDBE(0..40)`
    trained jointly with ordinal-smoothed / focal discrete CE + `±10 ppm` same-mass contrastive formula CE
    + auxiliary `log1p(elem10)` SmoothL1.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numba as nb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .colab_multispec_blocks import (
    MAX_PK_TOTAL,
    MAX_SLOTS,
    RMSNorm,
    SINGLE_SPEC_PEAKS,
    SinEmbV7,
    SwiGLUQKBlock,
    select_topk_peaks_v7,
)

# ---------------------------------------------------------------------------
# 11 Discrete Composition Head Specifications (351 Total Classes)
# ---------------------------------------------------------------------------
# Each tuple is `(head_name, n_classes)` representing discrete counts `0 .. (n_classes - 1)`,
# where the final bin `n_classes - 1` acts as an explicit `>= (n_classes - 1)` overflow bin.
FORMULA_HEAD_SPECS: tuple[tuple[str, int], ...] = (
    ("C", 76),      # 0..75   (99.92% unclipped on train, 100% on NP250)
    ("H", 131),     # 0..130  (99.95% unclipped on train, 100% on NP250)
    ("N", 21),      # 0..20   (99.97% unclipped on train, 100% on NP250)
    ("O", 36),      # 0..35   (99.91% unclipped on train, 100% on NP250)
    ("P", 6),       # 0..5    (>99.99% unclipped)
    ("S", 7),       # 0..6    (>99.99% unclipped)
    ("F", 13),      # 0..12   (99.95% unclipped)
    ("Cl", 9),      # 0..8    (>99.99% unclipped)
    ("Br", 6),      # 0..5    (>99.99% unclipped)
    ("I", 5),       # 0..4    (>99.99% unclipped)
    ("RDBE", 41),   # 0..40   (99.97% unclipped on train, 100% on NP250)
)
FORMULA_HEAD_NAMES: tuple[str, ...] = tuple(nm for nm, _ in FORMULA_HEAD_SPECS)
FORMULA_HEAD_SIZES: tuple[int, ...] = tuple(sz for _, sz in FORMULA_HEAD_SPECS)
FORMULA_HEAD_MAX: np.ndarray = np.array([sz - 1 for _, sz in FORMULA_HEAD_SPECS], dtype=np.int64)
FORMULA_TOTAL_LOGITS: int = int(sum(FORMULA_HEAD_SIZES))

_HEAD_OFFSETS: list[int] = [0]
for _sz in FORMULA_HEAD_SIZES:
    _HEAD_OFFSETS.append(_HEAD_OFFSETS[-1] + _sz)
FORMULA_HEAD_SLICES: tuple[tuple[int, int], ...] = tuple(
    (_HEAD_OFFSETS[i], _HEAD_OFFSETS[i + 1]) for i in range(len(FORMULA_HEAD_SPECS))
)
FORMULA_HEAD_OFFSETS_NP: np.ndarray = np.array(_HEAD_OFFSETS[:-1], dtype=np.int64)

# Heads using mild ordinal smoothing (large integer counts) vs focal crisp CE (rare diagnostic heteroatoms)
ORDINAL_HEAD_IDXS: tuple[int, ...] = (0, 1, 2, 3, 10)          # C, H, N, O, RDBE
HETERO_FOCAL_HEAD_IDXS: tuple[int, ...] = (4, 5, 6, 7, 8, 9)   # P, S, F, Cl, Br, I

# Exact IUPAC monoisotopic atomic masses (Da)
_ATOMIC_MASS: dict[str, float] = {
    "C": 12.0,
    "H": 1.00782503223,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "F": 18.99840316273,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "I": 126.9044719,
    "B": 11.00930536,
    "Si": 27.97692653465,
    "Se": 79.9165218,
    "As": 74.92159457,
    "Na": 22.9897692820,
    "K": 38.9637064864,
    "Fe": 55.93493633,
    "Mg": 23.985041697,
    "Ca": 39.962590863,
    "Zn": 63.92914201,
    "Cu": 62.92959772,
    "Al": 26.98153853,
    "Sn": 119.90220163,
    "Ge": 73.921177761,
    "Co": 58.93319429,
    "Mn": 54.93804391,
    "Ni": 57.93534241,
    "Cr": 51.94050623,
    "Mo": 97.90540482,
    "Hg": 201.97064340,
    "Pb": 207.9766525,
    "Li": 7.0160034366,
    "Ti": 47.94794198,
    "V": 50.94395704,
    "Ag": 106.9050916,
    "Au": 196.96656879,
    "Pt": 194.9647917,
    "Pd": 105.9034804,
    "Ru": 101.9043441,
    "Rh": 102.9054980,
    "Bi": 208.9803991,
    "Sb": 120.9038120,
    "Te": 129.906222748,
    "Ga": 68.9255735,
    "In": 114.903878776,
    "Cd": 113.90336509,
    "Ba": 137.90524700,
    "Sr": 87.9056125,
    "Cs": 132.9054519610,
    "Rb": 84.9117897379,
    "Zr": 89.9046977,
    "W": 183.95093092,
    "Re": 186.9557501,
    "Ir": 192.9629216,
    "Os": 191.9614770,
    "Ta": 180.9479958,
    "Nb": 92.9063730,
    "Y": 88.9058403,
    "La": 138.9063563,
    "Ce": 139.9054431,
    "Gd": 157.9241123,
    "Eu": 152.9212380,
    "Tb": 158.9253547,
    "Dy": 163.9291819,
    "Yb": 173.9388664,
    "Lu": 174.9407752,
    "U": 238.0507884,
    "Th": 232.0380558,
    "D": 2.01410177812,
    "T": 3.0160492779,
}
_ELEM10 = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
_ELEM10_IDX = {e: i for i, e in enumerate(_ELEM10)}
_FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_CHARGE_TAIL_RE = re.compile(r"[+-]\d*$")


# ---------------------------------------------------------------------------
# Formula Parsing & Vectorized Target Construction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FormulaCFInfo:
    formula: str
    bins11: np.ndarray          # int64 (11,) clamped discrete class indices
    flat_idx11: np.ndarray      # int64 (11,) flattened indices into 351-dim log_probs
    elem10_log: np.ndarray      # float32 (10,) log1p(counts)
    exact_mass: float           # neutral monoisotopic exact mass (Da), NaN if unparseable
    nrule_ok: bool              # Nitrogen rule + RDBE >= 0 neutral closed-shell check
    chnops_hal_only: bool       # True iff formula contains ONLY C,H,N,O,P,S,F,Cl,Br,I
    rdbe: float                 # exact RDBE


_FORMULA_CF_CACHE: dict[str, FormulaCFInfo] = {}


def parse_formula_to_cf_targets(formula: str) -> FormulaCFInfo:
    """Parse any chemical formula into discrete 11-head bins + exact mass + Nitrogen-rule/RDBE flags."""
    hit = _FORMULA_CF_CACHE.get(formula)
    if hit is not None:
        return hit

    counts = np.zeros(10, dtype=np.int64)
    if not isinstance(formula, str) or not formula.strip():
        bins = np.zeros(11, dtype=np.int64)
        res = FormulaCFInfo(
            formula="",
            bins11=bins,
            flat_idx11=FORMULA_HEAD_OFFSETS_NP + bins,
            elem10_log=np.zeros(10, dtype=np.float32),
            exact_mass=float("nan"),
            nrule_ok=False,
            chnops_hal_only=False,
            rdbe=-99.0,
        )
        _FORMULA_CF_CACHE[formula] = res
        return res

    raw_s = formula.strip()
    has_net_charge = bool(_CHARGE_TAIL_RE.search(raw_s))
    s = _CHARGE_TAIL_RE.sub("", raw_s).strip()
    if not s or "." in s or " " in s:
        bins = np.zeros(11, dtype=np.int64)
        res = FormulaCFInfo(
            formula=raw_s,
            bins11=bins,
            flat_idx11=FORMULA_HEAD_OFFSETS_NP + bins,
            elem10_log=np.zeros(10, dtype=np.float32),
            exact_mass=float("nan"),
            nrule_ok=False,
            chnops_hal_only=False,
            rdbe=-99.0,
        )
        _FORMULA_CF_CACHE[formula] = res
        return res

    mass = 0.0
    only10 = True
    mass_ok = True
    pos = 0
    for m in _FORM_RE.finditer(s):
        if m.start() != pos:
            mass_ok = False
            break
        pos = m.end()
        el = m.group(1)
        cnt = int(m.group(2)) if m.group(2) else 1
        idx = _ELEM10_IDX.get(el)
        if idx is not None:
            counts[idx] += cnt
        else:
            only10 = False
        am = _ATOMIC_MASS.get(el)
        if am is None:
            mass_ok = False
        else:
            mass += am * cnt
    if pos != len(s) or not mass_ok:
        mass = float("nan")

    # Exact RDBE = C - (H + F + Cl + Br + I)/2 + (N + P)/2 + 1
    c, h, n, o, p, s_c, f, cl, br, i_c = [int(x) for x in counts]
    rdbe2 = 2 * c - (h + f + cl + br + i_c) + (n + p) + 2
    rdbe = 0.5 * rdbe2
    if has_net_charge:
        nrule_ok = False
    elif only10:
        nrule_ok = (rdbe2 % 2 == 0) and (rdbe2 >= 0) and (c >= 1)
    else:
        nrule_ok = (c >= 1) and (rdbe2 >= -4)

    rdbe_bin = int(max(0, min(int(FORMULA_HEAD_MAX[10]), int(round(rdbe)))))
    bins = np.empty(11, dtype=np.int64)
    bins[:10] = np.minimum(np.maximum(counts, 0), FORMULA_HEAD_MAX[:10])
    bins[10] = rdbe_bin
    flat_idx = (FORMULA_HEAD_OFFSETS_NP + bins).astype(np.int64)
    e10_log = np.log1p(counts.astype(np.float32))

    res = FormulaCFInfo(
        formula=raw_s,
        bins11=bins,
        flat_idx11=flat_idx,
        elem10_log=e10_log,
        exact_mass=float(mass),
        nrule_ok=bool(nrule_ok),
        chnops_hal_only=bool(only10),
        rdbe=float(rdbe),
    )
    _FORMULA_CF_CACHE[formula] = res
    return res


def elem10_array_to_cf_targets(elem10: np.ndarray) -> np.ndarray:
    """Vectorized exact `(N, 11)` int64 discrete targets from `(N, 10)` `struct_elem10` (safe against `uint16` underflow!)."""
    e = np.asarray(elem10, dtype=np.int64)
    if e.ndim != 2 or e.shape[1] != 10:
        raise ValueError(f"Expected elem10 shape (N, 10), got {e.shape}")
    # Cast to signed int64 BEFORE computing 2*RDBE so negative/salt edge cases never underflow uint16!
    rdbe2 = 2 * e[:, 0] - (e[:, 1] + e[:, 6] + e[:, 7] + e[:, 8] + e[:, 9]) + (e[:, 2] + e[:, 4]) + 2
    rdbe_bin = np.clip(np.rint(0.5 * rdbe2).astype(np.int64), 0, int(FORMULA_HEAD_MAX[10]))
    out = np.empty((len(e), 11), dtype=np.int64)
    out[:, :10] = np.clip(e, 0, FORMULA_HEAD_MAX[:10][None, :])
    out[:, 10] = rdbe_bin
    return out


# ---------------------------------------------------------------------------
# MS1 Exact Mass-Defect Harmonics & MS2 Diagnostic Subformula-Physics Bank
# ---------------------------------------------------------------------------
# 20 diagnostic neutral losses (Da) strongly signaling O, N, S, P, F, Cl, Br, I, glycosides
DIAGNOSTIC_NL_MASSES: np.ndarray = np.array(
    [
        18.010565,   # H2O          (O)
        17.026549,   # NH3          (N)
        27.994915,   # CO           (O)
        43.989829,   # CO2          (O>=2)
        46.005479,   # HCOOH        (O>=2)
        30.010565,   # CH2O         (O)
        42.010565,   # C2H2O ketene (O, acetyl)
        28.031300,   # C2H4         (alkyl)
        32.026215,   # CH4O         (methoxy O)
        33.987721,   # H2S          (S)
        63.961900,   # SO2          (S, O>=2)
        79.956815,   # SO3          (sulfate S, O>=3)
        48.003371,   # CH4S         (S)
        79.966331,   # HPO3         (P, O>=3)
        97.976895,   # H3PO4        (phosphate P, O>=4)
        20.006228,   # HF           (F)
        35.976678,   # HCl          (Cl)
        79.926163,   # HBr          (Br)
        127.912297,  # HI           (I)
        162.052823,  # C6H10O5      (hexose O>=5)
    ],
    dtype=np.float32,
)

# 8 diagnostic low-m/z reporter fragment ions (Da) strongly signaling P, S, N, Cl, Br, I
DIAGNOSTIC_FRAG_MASSES: np.ndarray = np.array(
    [
        78.959050,   # PO3-          (P, neg)
        79.957363,   # SO3-          (S, neg)
        96.960103,   # HSO4-         (S, neg)
        96.969615,   # H2PO4-        (P, neg)
        184.073321,  # C5H15NO4P+    (phosphocholine P+N, pos)
        34.969402,   # Cl-           (Cl, neg)
        78.918885,   # Br-           (Br, neg)
        126.905021,  # I-            (I, neg)
    ],
    dtype=np.float32,
)
N_DIAG_PHYS_FEATS: int = int(len(DIAGNOSTIC_NL_MASSES) + len(DIAGNOSTIC_FRAG_MASSES))  # 28

# Kendrick mass defect reference bases (exact mass, nominal mass) -> 7 KMD channels
_KMD_BASES: tuple[tuple[float, float], ...] = (
    (14.015650064, 14.0),  # CH2
    (15.994914620, 16.0),  # O
    (14.003074004, 14.0),  # N
    (2.015650064, 2.0),    # H2
    (31.972071174, 32.0),  # S
    (17.990578131, 18.0),  # F-H
    (33.961027650, 34.0),  # Cl-H
)
N_MS1_DEFECT_FEATS: int = 24


@nb.njit(parallel=True, cache=False)
def compute_diagnostic_nl_frag_feats_nb(
    pk_mz: np.ndarray,       # (B, P) float32
    pk_nl: np.ndarray,       # (B, P) float32
    pk_it: np.ndarray,       # (B, P) float32 (sqrt-norm intensity in [0, 1])
    pk_mask: np.ndarray,     # (B, P) bool
    nl_refs: np.ndarray,     # (20,) float32
    fr_refs: np.ndarray,     # (8,) float32
    tol_da: float = 0.015,
) -> np.ndarray:
    """Compute `(B, 28)` max-intensity exact-mass hit bank for diagnostic heteroatom neutral losses & reporter ions."""
    b, p_len = pk_mz.shape
    n_nl = len(nl_refs)
    n_fr = len(fr_refs)
    out = np.zeros((b, n_nl + n_fr), dtype=np.float32)
    for i in nb.prange(b):
        for j in range(p_len):
            if not pk_mask[i, j]:
                continue
            mz = pk_mz[i, j]
            nl = pk_nl[i, j]
            it = pk_it[i, j]
            if it <= 0.0:
                continue
            for k in range(n_nl):
                if abs(nl - nl_refs[k]) <= tol_da:
                    if it > out[i, k]:
                        out[i, k] = it
            for k in range(n_fr):
                if abs(mz - fr_refs[k]) <= tol_da:
                    if it > out[i, n_nl + k]:
                        out[i, n_nl + k] = it
    return out


def compute_ms1_mass_defect_feats(mol_nm: torch.Tensor) -> torch.Tensor:
    """Compute `(B, 24)` fp32 exact MS1 mass-defect, Kendrick mass-defect, & Nitrogen-rule parity features.

    Strictly instrument-blind: depends ONLY on neutral exact mass `mol_nm`!
    """
    nm = mol_nm.float().clamp(min=0.0)
    two_pi = 2.0 * math.pi
    feats: list[torch.Tensor] = []

    # 1. Exact fractional mass defect harmonics (k=1, 2, 4) -> 6 dims
    frac = nm - torch.floor(nm)
    for k in (1.0, 2.0, 4.0):
        ang = (two_pi * k) * frac
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))

    # 2. Nitrogen-rule nominal-mass parity (even vs odd round(nm) -> even vs odd N!) -> 2 dims
    nom = torch.round(nm)
    feats.append(torch.sin(math.pi * nom))
    feats.append(torch.cos(math.pi * nom))

    # 3. 7 Kendrick mass defect harmonics (sin, cos) -> 14 dims
    for exact_b, nom_b in _KMD_BASES:
        km = nm * (nom_b / exact_b)
        kmd = km - torch.round(km)
        ang = two_pi * kmd
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))

    # 4. Smooth mass scale -> 2 dims (total = 6 + 2 + 14 + 2 = 24 dims)
    feats.append(torch.log1p(nm) / 10.0)
    feats.append(nm / 1000.0)
    return torch.stack(feats, dim=-1)


# ---------------------------------------------------------------------------
# Instrument-Blind Multi-Spectrum FormulaCF Transformer Architecture
# ---------------------------------------------------------------------------
class FormulaCFModel(nn.Module):
    """100% Instrument-Blind Multi-Spectrum Transformer predicting 11 Discrete Formula Count Distributions."""

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 8,
        ff_hidden: int = 1024,
        dropout: float = 0.10,
        n_adducts: int = 24,
        max_slots: int = MAX_SLOTS,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.ff_hidden = int(ff_hidden)
        self.dropout_p = float(dropout)
        self.n_adducts = int(n_adducts)
        self.max_slots = int(max_slots)

        # High-precision fp32 multi-scale sinusoidal encoders down to 1 mDa (`lo=-3.0`)!
        self.mz_emb = SinEmbV7(d_model, lo=-3.0, hi=3.4)
        self.nl_emb = SinEmbV7(d_model, lo=-3.0, hi=3.4)
        self.int_emb = nn.Linear(3, d_model)
        self.pk_proj = nn.Linear(3 * d_model, d_model)

        # Spectrum-slot encoders (STRICTLY instrument-blind: prec, nmass, adduct, mode, CE, peak count ONLY!)
        self.prec_emb = SinEmbV7(d_model // 2, lo=-3.0, hi=3.4)
        self.nm_emb = SinEmbV7(d_model // 2, lo=-3.0, hi=3.4)
        self.ce_emb = SinEmbV7(d_model // 4, lo=0.0, hi=2.2)
        self.adduct_emb = nn.Embedding(n_adducts, d_model // 2)
        self.mode_emb = nn.Embedding(2, d_model // 4)
        self.slot_emb = nn.Embedding(max_slots, d_model // 4)

        spec_in_dim = (d_model // 2) * 3 + (d_model // 4) * 3 + 6
        self.spec_tok_proj = nn.Linear(spec_in_dim, d_model)
        self.spec_to_pk = nn.Linear(d_model, d_model)

        # Global CLS token conditioned on neutral mass, MS1 mass-defect harmonics, and polarity flags
        self.cls_base = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cls_proj = nn.Linear(d_model // 2 + N_MS1_DEFECT_FEATS + 4, d_model)

        self.blocks = nn.ModuleList(
            [SwiGLUQKBlock(d_model, n_heads, ff_hidden, dropout) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.spec_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

        # Quad-pooling + explicit MS1 mass-defect (24) + MS2 diagnostic NL/frag physics (28)
        h_in = 4 * d_model + N_MS1_DEFECT_FEATS + N_DIAG_PHYS_FEATS
        self.trunk = nn.Sequential(
            nn.Linear(h_in, 1024),
            RMSNorm(1024),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 768),
            RMSNorm(768),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # 11 discrete composition heads packed into one fast GEMM (351 logits)
        self.discrete_head = nn.Linear(768, FORMULA_TOTAL_LOGITS)
        # Auxiliary continuous log1p(elem10) regression head (10 dims)
        self.aux_elem_head = nn.Linear(768, 10)

        # Register diagnostic mass tables as buffers for clean GPU/CPU inference
        self.register_buffer("_nl_refs", torch.from_numpy(DIAGNOSTIC_NL_MASSES.copy()))
        self.register_buffer("_fr_refs", torch.from_numpy(DIAGNOSTIC_FRAG_MASSES.copy()))

    def _compute_diag_feats_torch(
        self,
        pk_mz: torch.Tensor,
        pk_nl: torch.Tensor,
        pk_it: torch.Tensor,
        pk_mask: torch.Tensor,
        tol_da: float = 0.015,
    ) -> torch.Tensor:
        """Pure-PyTorch vectorized `(B, 28)` diagnostic heteroatom NL + reporter-ion match bank (GPU & CPU!)."""
        it_v = torch.where(pk_mask, pk_it.float(), torch.zeros_like(pk_it, dtype=torch.float32))  # (B, P)
        # Neutral-loss hits: (B, P, 20) -> max over P -> (B, 20)
        nl_hit = (pk_nl.float().unsqueeze(-1) - self._nl_refs.float().view(1, 1, -1)).abs() <= tol_da
        nl_sc = (it_v.unsqueeze(-1) * nl_hit.float()).amax(dim=1)
        # Fragment reporter hits: (B, P, 8) -> max over P -> (B, 8)
        fr_hit = (pk_mz.float().unsqueeze(-1) - self._fr_refs.float().view(1, 1, -1)).abs() <= tol_da
        fr_sc = (it_v.unsqueeze(-1) * fr_hit.float()).amax(dim=1)
        return torch.cat([nl_sc, fr_sc], dim=-1)

    def forward(
        self,
        pk_mz: torch.Tensor,         # (B, P) float32
        pk_nl: torch.Tensor,         # (B, P) float32 prec_s - mz (>=0)
        pk_it: torch.Tensor,         # (B, P) float32 sqrt-norm intensity
        pk_rf: torch.Tensor,         # (B, P) float32 within-spectrum rank frac in [0,1]
        pk_slot: torch.Tensor,       # (B, P) long in [0..max_slots-1]
        pk_mask: torch.Tensor,       # (B, P) bool True=valid peak
        sp_prec: torch.Tensor,       # (B, S) float32
        sp_nmass: torch.Tensor,      # (B, S) float32
        sp_adduct: torch.Tensor,     # (B, S) long
        sp_mode: torch.Tensor,       # (B, S) long 0=neg, 1=pos
        sp_ce: torch.Tensor,         # (B, S, 4) float32
        sp_npk: torch.Tensor,        # (B, S) float32 raw peak count
        sp_mask: torch.Tensor,       # (B, S) bool True=valid spectrum slot
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass -> `(discrete_logits[B, 351], aux_elem10_log[B, 10])` (100% instrument-blind!)."""
        b, p_len = pk_mz.shape
        s_len = sp_prec.shape[1]

        slot_ids = torch.arange(s_len, device=pk_mz.device).unsqueeze(0).expand(b, s_len)
        sp_feat = torch.cat(
            [
                self.prec_emb(sp_prec),
                self.nm_emb(sp_nmass),
                self.adduct_emb(sp_adduct.clamp(0, self.adduct_emb.num_embeddings - 1)),
                self.mode_emb(sp_mode.clamp(0, 1)),
                self.ce_emb(sp_ce[..., 1] * 100.0),
                self.slot_emb(slot_ids),
                sp_ce,
                torch.log1p(sp_npk.clamp(min=0.0)).unsqueeze(-1) / 6.0,
                (sp_mode.float() * 2.0 - 1.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        sp_tok = self.spec_tok_proj(sp_feat)
        sp_pk_cond = self.spec_to_pk(sp_tok)

        gather_idx = pk_slot.clamp(0, s_len - 1).unsqueeze(-1).expand(b, p_len, self.d_model)
        pk_cond = torch.gather(sp_pk_cond, 1, gather_idx)

        it_f = torch.stack([pk_it, torch.log1p(10.0 * pk_it * pk_it), pk_rf], dim=-1)
        pk_tok = self.pk_proj(
            torch.cat([self.mz_emb(pk_mz), self.nl_emb(pk_nl.clamp(min=0.0)), self.int_emb(it_f)], dim=-1)
        )
        pk_tok = pk_tok + pk_cond

        sp_vf = sp_mask.float()
        n_sp = sp_vf.sum(dim=1).clamp(min=1.0)
        mol_nm = (sp_nmass * sp_vf).sum(dim=1) / n_sp
        ms1_def = compute_ms1_mass_defect_feats(mol_nm).to(pk_tok.dtype)
        has_pos = ((sp_mode == 1) & sp_mask).any(dim=1).float()
        has_neg = ((sp_mode == 0) & sp_mask).any(dim=1).float()
        has_both = has_pos * has_neg

        cls_in = torch.cat(
            [
                self.nm_emb(mol_nm),
                ms1_def,
                (n_sp / float(s_len)).unsqueeze(-1).to(pk_tok.dtype),
                has_pos.unsqueeze(-1).to(pk_tok.dtype),
                has_neg.unsqueeze(-1).to(pk_tok.dtype),
                has_both.unsqueeze(-1).to(pk_tok.dtype),
            ],
            dim=-1,
        )
        cls_tok = self.cls_base.expand(b, 1, self.d_model) + self.cls_proj(cls_in).unsqueeze(1)

        x = torch.cat([cls_tok, sp_tok, pk_tok], dim=1)
        cls_valid = torch.ones((b, 1), dtype=torch.bool, device=pk_mz.device)
        key_valid = torch.cat([cls_valid, sp_mask, pk_mask], dim=1)

        for blk in self.blocks:
            x = blk(x, key_valid)
        x = self.norm(x)

        h_cls = x[:, 0, :]
        h_sp = x[:, 1 : 1 + s_len, :]
        h_pk = x[:, 1 + s_len :, :]

        sl_a = self.spec_pool(h_sp).squeeze(-1).float().masked_fill(~sp_mask, -1e4)
        sw_a = torch.softmax(sl_a, dim=-1).to(h_sp.dtype).unsqueeze(-1)
        h_sp_attn = (h_sp * sw_a).sum(dim=1)

        has_pk = pk_mask.any(dim=1, keepdim=True)
        pl_a = self.attn_pool(h_pk).squeeze(-1).float().masked_fill(~pk_mask, -1e4)
        pl_a = torch.where(has_pk, pl_a, torch.zeros_like(pl_a))
        pw_a = torch.softmax(pl_a, dim=-1).to(h_pk.dtype).unsqueeze(-1)
        h_pk_attn = torch.where(has_pk, (h_pk * pw_a).sum(dim=1), h_cls)
        pk_vf = pk_mask.float().unsqueeze(-1)
        h_pk_mean = torch.where(has_pk, (h_pk * pk_vf).sum(dim=1) / pk_vf.sum(dim=1).clamp(min=1.0), h_cls)

        diag_phys = self._compute_diag_feats_torch(pk_mz, pk_nl, pk_it, pk_mask).to(h_cls.dtype)
        h = torch.cat([h_cls, h_sp_attn, h_pk_attn, h_pk_mean, ms1_def, diag_phys], dim=-1)
        z_tr = self.trunk(h)
        return self.discrete_head(z_tr).float(), self.aux_elem_head(z_tr).float()


# ---------------------------------------------------------------------------
# Calibrated Log-Probability & Joint Training Loss
# ---------------------------------------------------------------------------
def logits_to_head_log_probs(logits_351: torch.Tensor) -> torch.Tensor:
    """Apply exact per-head `log_softmax` over all 11 discrete slices -> `(..., 351)` float32."""
    x = logits_351.float()
    parts = [F.log_softmax(x[..., s:e], dim=-1) for s, e in FORMULA_HEAD_SLICES]
    return torch.cat(parts, dim=-1)


def compute_formula_cf_loss(
    logits_351: torch.Tensor,              # (B, 351) float32
    aux_elem_pred: torch.Tensor,           # (B, 10) float32
    target_bins11: torch.Tensor,           # (B, 11) int64
    target_elem10_log: torch.Tensor,       # (B, 10) float32
    *,
    cand_flat_idx11: torch.Tensor | None = None,   # (B, K, 11) int64 (slot 0 = true formula, 1..K-1 = ±10ppm rivals)
    cand_valid_mask: torch.Tensor | None = None,   # (B, K) bool
    ordinal_neighbor_mass: float = 0.05,
    hetero_focal_gamma: float = 1.0,
    hetero_label_smooth: float = 0.01,
    w_contrast: float = 0.50,
    contrast_tau: float = 1.0,
    w_aux_elem: float = 0.10,
    return_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint calibrated discrete CE (ordinal + focal heteroatoms) + ±10 ppm contrastive formula CE + aux SmoothL1."""
    b = logits_351.shape[0]
    log_p_all = logits_to_head_log_probs(logits_351)  # (B, 351)
    ar = torch.arange(b, device=logits_351.device)

    loss_ord = logits_351.new_tensor(0.0)
    for h_i in ORDINAL_HEAD_IDXS:
        s, e = FORMULA_HEAD_SLICES[h_i]
        c_sz = e - s
        lp = log_p_all[:, s:e]
        tgt = target_bins11[:, h_i].clamp(0, c_sz - 1)
        # Mild ordinal Gaussian smoothing: 0.90 center + 0.05 left + 0.05 right (boundary mass folded cleanly!)
        t_left = (tgt - 1).clamp(min=0)
        t_right = (tgt + 1).clamp(max=c_sz - 1)
        w_nb = ordinal_neighbor_mass
        w_c = 1.0 - 2.0 * w_nb
        l_h = -(w_c * lp[ar, tgt] + w_nb * lp[ar, t_left] + w_nb * lp[ar, t_right]).mean()
        loss_ord = loss_ord + l_h
    loss_ord = loss_ord / float(len(ORDINAL_HEAD_IDXS))

    loss_het = logits_351.new_tensor(0.0)
    for h_i in HETERO_FOCAL_HEAD_IDXS:
        s, e = FORMULA_HEAD_SLICES[h_i]
        c_sz = e - s
        lp = log_p_all[:, s:e]
        tgt = target_bins11[:, h_i].clamp(0, c_sz - 1)
        log_pt = lp[ar, tgt]
        pt = log_pt.exp().clamp(1e-6, 1.0)
        focal_w = (1.0 - pt).pow(hetero_focal_gamma)
        # Crisp label-smoothed NLL weighted by focal factor (boosts rare P/S/F/Cl/Br/I without destabilizing!)
        nll = -((1.0 - hetero_label_smooth) * log_pt + hetero_label_smooth * lp.mean(dim=-1))
        loss_het = loss_het + (focal_w * nll).mean()
    loss_het = loss_het / float(len(HETERO_FOCAL_HEAD_IDXS))

    loss_disc = 0.65 * loss_ord + 0.35 * loss_het

    # ±10 ppm Same-Mass Contrastive Formula CE Loss (100% GPU-sync-free!): directly calibrates sum_k log P(c_k | spec)
    loss_ctr = logits_351.new_tensor(0.0)
    if w_contrast > 0.0 and cand_flat_idx11 is not None and cand_valid_mask is not None:
        bs_c, k_c, _ = cand_flat_idx11.shape
        gathered = torch.gather(
            log_p_all.unsqueeze(1).expand(bs_c, k_c, FORMULA_TOTAL_LOGITS),
            2,
            cand_flat_idx11.clamp(0, FORMULA_TOTAL_LOGITS - 1),
        )
        cand_scores = gathered.sum(dim=-1) / max(float(contrast_tau), 1e-4)  # (B, K)
        cand_scores = cand_scores.masked_fill(~cand_valid_mask, -1e4)
        rival_w = (cand_valid_mask.sum(dim=-1) >= 2).float()
        zeros = torch.zeros(bs_c, dtype=torch.long, device=logits_351.device)
        per_row_ctr = F.cross_entropy(cand_scores, zeros, reduction="none")
        loss_ctr = (per_row_ctr * rival_w).sum() / rival_w.sum().clamp(min=1.0)

    loss_aux = F.smooth_l1_loss(aux_elem_pred.float(), target_elem10_log.float())
    total = loss_disc + w_contrast * loss_ctr + w_aux_elem * loss_aux

    if not return_stats:
        return total, {}
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_ord": float(loss_ord.detach().item()),
        "loss_het": float(loss_het.detach().item()),
        "loss_ctr": float(loss_ctr.detach().item()),
        "loss_aux": float(loss_aux.detach().item()),
    }


# ---------------------------------------------------------------------------
# Instrument-Blind Featurization, Checkpoint I/O & Candidate Formula Scoring
# ---------------------------------------------------------------------------
def featurize_mol_specs_for_cf(
    mol_specs: Sequence[Sequence[Mapping[str, Any]]],
    max_slots: int = MAX_SLOTS,
) -> dict[str, np.ndarray]:
    """Build exact instrument-blind multi-spectrum tensors matching `FormulaCFModel.forward(...)`.

    Explicitly IGNORES `inst`, `inst_id`, `instrument_type`, and `ingest_lib` so predictions are
    provably invariant (`0.000e+00` diff) to instrument metadata!
    """
    n_m = len(mol_specs)
    pk_mz = np.zeros((n_m, MAX_PK_TOTAL), dtype=np.float32)
    pk_nl = np.zeros((n_m, MAX_PK_TOTAL), dtype=np.float32)
    pk_it = np.zeros((n_m, MAX_PK_TOTAL), dtype=np.float32)
    pk_rf = np.zeros((n_m, MAX_PK_TOTAL), dtype=np.float32)
    pk_sl = np.zeros((n_m, MAX_PK_TOTAL), dtype=np.int64)
    pk_mk = np.zeros((n_m, MAX_PK_TOTAL), dtype=np.bool_)

    sp_pr = np.zeros((n_m, max_slots), dtype=np.float32)
    sp_nm = np.zeros((n_m, max_slots), dtype=np.float32)
    sp_ad = np.zeros((n_m, max_slots), dtype=np.int64)
    sp_md = np.zeros((n_m, max_slots), dtype=np.int64)
    sp_ce = np.zeros((n_m, max_slots, 4), dtype=np.float32)
    sp_np = np.zeros((n_m, max_slots), dtype=np.float32)
    sp_mk = np.zeros((n_m, max_slots), dtype=np.bool_)

    for mi, sps in enumerate(mol_specs):
        if not sps:
            continue
        # Richest spectra first, prioritizing distinct adducts/polarities (matches FPNet-v7 slot selection!)
        sps_ord = sorted(sps, key=lambda x: -len(x["mz"]))
        chosen_idx: list[int] = []
        seen_ads: set[int] = set()
        for idx_s, sp in enumerate(sps_ord):
            ad_id = int(sp.get("adduct_id", 0))
            if ad_id not in seen_ads:
                seen_ads.add(ad_id)
                chosen_idx.append(idx_s)
                if len(chosen_idx) >= max_slots:
                    break
        if len(chosen_idx) < max_slots:
            chosen_set = set(chosen_idx)
            for idx_s in range(len(sps_ord)):
                if idx_s not in chosen_set:
                    chosen_idx.append(idx_s)
                    if len(chosen_idx) >= max_slots:
                        break
        chosen = [sps_ord[idx_s] for idx_s in chosen_idx]
        k_sl = len(chosen)
        per_sp = SINGLE_SPEC_PEAKS if k_sl == 1 else (MAX_PK_TOTAL // k_sl)
        off = 0
        for sl, sp in enumerate(chosen):
            pmz = float(sp["prec"])
            sp_pr[mi, sl] = pmz
            sp_nm[mi, sl] = float(sp["nmass"])
            sp_ad[mi, sl] = int(sp.get("adduct_id", 0))
            sp_md[mi, sl] = 1 if int(sp.get("mode", 1)) > 0 else 0
            cm = float(sp.get("ce_mean", -1.0))
            clo = float(sp.get("ce_min", cm))
            chi = float(sp.get("ce_max", cm))
            sp_ce[mi, sl] = [
                1.0 if cm >= 0.0 else 0.0,
                cm / 100.0 if cm >= 0.0 else 0.0,
                clo / 100.0 if clo >= 0.0 else 0.0,
                (chi - clo) / 100.0 if (cm >= 0.0 and chi >= clo) else 0.0,
            ]
            mz_a = np.asarray(sp["mz"], dtype=np.float32)
            it_a = np.asarray(sp["it"], dtype=np.float32)
            sp_np[mi, sl] = float(len(mz_a))
            sp_mk[mi, sl] = True
            sm, sw, srf, cnt = select_topk_peaks_v7(mz_a, it_a, pmz, per_sp)
            if off + cnt > MAX_PK_TOTAL:
                cnt = max(0, MAX_PK_TOTAL - off)
            if cnt > 0:
                pk_mz[mi, off : off + cnt] = sm[:cnt]
                pk_nl[mi, off : off + cnt] = np.maximum(pmz - sm[:cnt], 0.0)
                pk_it[mi, off : off + cnt] = sw[:cnt]
                pk_rf[mi, off : off + cnt] = srf[:cnt]
                pk_sl[mi, off : off + cnt] = sl
                pk_mk[mi, off : off + cnt] = True
                off += cnt

    return {
        "pk_mz": pk_mz,
        "pk_nl": pk_nl,
        "pk_it": pk_it,
        "pk_rf": pk_rf,
        "pk_sl": pk_sl,
        "pk_mk": pk_mk,
        "sp_pr": sp_pr,
        "sp_nm": sp_nm,
        "sp_ad": sp_ad,
        "sp_md": sp_md,
        "sp_ce": sp_ce,
        "sp_np": sp_np,
        "sp_mk": sp_mk,
    }


def pack_formula_cf_state_dict_fp16(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pack checkpoint weights to compact fp16 while keeping fp32 sinusoidal `inv` & diagnostic mass buffers exact!"""
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.endswith(".inv") or k.endswith("_nl_refs") or k.endswith("_fr_refs"):
            out[k] = v.detach().to(torch.float32).cpu()
        elif v.is_floating_point():
            out[k] = v.detach().to(torch.float16).cpu()
        else:
            out[k] = v.detach().cpu()
    return out


def load_formula_cf_model(ckpt_path: str | Path, device: str | torch.device = "cpu") -> FormulaCFModel:
    """Load a serialized `FormulaCFModel` checkpoint with `strict=True` and fp32 sinusoidal parity."""
    from .int8_storage import load_checkpoint_auto

    ck = load_checkpoint_auto(ckpt_path, map_location="cpu", weights_only=False)
    model = FormulaCFModel(
        d_model=int(ck.get("d_model", 384)),
        n_layers=int(ck.get("n_layers", 8)),
        n_heads=int(ck.get("n_heads", 8)),
        ff_hidden=int(ck.get("ff_hidden", 1024)),
        dropout=0.0,
        n_adducts=int(ck.get("n_adducts", 24)),
        max_slots=int(ck.get("max_slots", MAX_SLOTS)),
    )
    sd_raw = ck.get("model", ck.get("state_dict", ck))
    sd_cur = model.state_dict()
    sd_clean = {}
    for k, v in sd_raw.items():
        if k.endswith(".inv"):
            sd_clean[k] = sd_cur[k].clone()
        elif v.is_floating_point():
            sd_clean[k] = v.float()
        else:
            sd_clean[k] = v
    model.load_state_dict(sd_clean, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_formula_cf_log_probs(
    models: Sequence[FormulaCFModel],
    mol_specs: Sequence[Sequence[Mapping[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    unk_ce_alpha: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 100% instrument-blind inference across 1+ `FormulaCFModel`s -> `(log_probs[N, 351], aux_elem[N, 10])`.

    Ensembles multiple models (e.g. `cv012 + cv234`) via proper Bayesian probability averaging per head:
    `log_p_ens = log(mean_m exp(log_p_m))` in fp32 (strictly normalized per head!).
    """
    n_m = len(mol_specs)
    if n_m == 0 or not models:
        return np.zeros((n_m, FORMULA_TOTAL_LOGITS), dtype=np.float32), np.zeros((n_m, 10), dtype=np.float32)

    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    amp_dt = (
        torch.bfloat16
        if (use_amp and (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported()))
        else (torch.float16 if use_amp else torch.float32)
    )
    feats = featurize_mol_specs_for_cf(mol_specs, max_slots=models[0].max_slots)

    prob_acc = np.zeros((n_m, FORMULA_TOTAL_LOGITS), dtype=np.float64)
    aux_acc = np.zeros((n_m, 10), dtype=np.float64)
    inv_m = 1.0 / float(len(models))

    for m in models:
        m.eval()
        for s in range(0, n_m, batch_size):
            e = min(n_m, s + batch_size)
            t_pmz = torch.from_numpy(feats["pk_mz"][s:e]).to(dev)
            t_pnl = torch.from_numpy(feats["pk_nl"][s:e]).to(dev)
            t_pit = torch.from_numpy(feats["pk_it"][s:e]).to(dev)
            t_prf = torch.from_numpy(feats["pk_rf"][s:e]).to(dev)
            t_psl = torch.from_numpy(feats["pk_sl"][s:e]).to(dev)
            t_pmk = torch.from_numpy(feats["pk_mk"][s:e]).to(dev)
            t_spr = torch.from_numpy(feats["sp_pr"][s:e]).to(dev)
            t_snm = torch.from_numpy(feats["sp_nm"][s:e]).to(dev)
            t_sad = torch.from_numpy(feats["sp_ad"][s:e]).to(dev)
            t_smd = torch.from_numpy(feats["sp_md"][s:e]).to(dev)
            t_sce = torch.from_numpy(feats["sp_ce"][s:e]).to(dev)
            t_snp = torch.from_numpy(feats["sp_np"][s:e]).to(dev)
            t_smk = torch.from_numpy(feats["sp_mk"][s:e]).to(dev)

            with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=use_amp):
                lg1, ae1 = m(t_pmz, t_pnl, t_pit, t_prf, t_psl, t_pmk, t_spr, t_snm, t_sad, t_smd, t_sce, t_snp, t_smk)
                if unk_ce_alpha > 0.0:
                    lg2, ae2 = m(
                        t_pmz, t_pnl, t_pit, t_prf, t_psl, t_pmk, t_spr, t_snm, t_sad, t_smd,
                        torch.zeros_like(t_sce), t_snp, t_smk,
                    )
                    lg = (1.0 - unk_ce_alpha) * lg1.float() + unk_ce_alpha * lg2.float()
                    ae = (1.0 - unk_ce_alpha) * ae1.float() + unk_ce_alpha * ae2.float()
                else:
                    lg = lg1.float()
                    ae = ae1.float()

            lp = logits_to_head_log_probs(lg).exp().cpu().numpy().astype(np.float64)
            prob_acc[s:e] += lp * inv_m
            aux_acc[s:e] += ae.cpu().numpy().astype(np.float64) * inv_m

    # Re-normalize each head strictly to sum=1.0 and take log
    log_probs = np.empty((n_m, FORMULA_TOTAL_LOGITS), dtype=np.float32)
    for s_h, e_h in FORMULA_HEAD_SLICES:
        p_h = np.maximum(prob_acc[:, s_h:e_h], 1e-12)
        p_h /= p_h.sum(axis=-1, keepdims=True)
        log_probs[:, s_h:e_h] = np.log(p_h).astype(np.float32)

    return log_probs, aux_acc.astype(np.float32)


def score_candidate_formulas(
    log_probs_351: np.ndarray,
    candidate_formulas: Sequence[str],
    target_mass: float,
    *,
    w_ppm: float = 0.80,
    quad_ppm: float = 0.08,
    ppm_deadzone: float = 0.0,
    nrule_pen: float = 4.0,
    exotic_pen: float = 2.0,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Score candidate formulas `[f_1..f_M]` by exact `sum_k log P(c_k | spec)` + MS1/valence physics.

    Returns dict with:
      - `raw_ll`          : float64 (M,) pure `sum_k log P(c_k | MS1+MS2)`
      - `physics_ll`      : float64 (M,) `raw_ll - ppm_pen - nrule_pen - exotic_pen`
      - `posterior_probs` : float64 (M,) calibrated `softmax(physics_ll / temperature)`
      - `order`           : int64 (M,) descending rank indices by `physics_ll`
      - `top_formulas`    : list[str] candidate formulas sorted descending by `physics_ll`
    """
    m = len(candidate_formulas)
    if m == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "raw_ll": empty_f,
            "physics_ll": empty_f,
            "posterior_probs": empty_f,
            "order": np.empty(0, dtype=np.int64),
            "top_formulas": [],
        }

    lp = np.asarray(log_probs_351, dtype=np.float64)
    if lp.shape != (FORMULA_TOTAL_LOGITS,):
        raise ValueError(f"Expected log_probs shape ({FORMULA_TOTAL_LOGITS},), got {lp.shape}")

    raw_ll = np.full(m, -1e9, dtype=np.float64)
    phys_ll = np.full(m, -1e9, dtype=np.float64)
    inv_m = 1e6 / max(float(target_mass), 1.0)

    for i, f in enumerate(candidate_formulas):
        info = parse_formula_to_cf_targets(f)
        if not info.formula:
            continue
        ll = float(lp[info.flat_idx11].sum())
        raw_ll[i] = ll
        sc = ll
        if (w_ppm > 0.0 or quad_ppm > 0.0) and math.isfinite(info.exact_mass):
            ppm_e = abs(info.exact_mass - float(target_mass)) * inv_m
            eff_ppm = max(0.0, ppm_e - ppm_deadzone) if ppm_deadzone > 0.0 else ppm_e
            eff_ppm = min(eff_ppm, 50.0)
            sc -= w_ppm * eff_ppm + quad_ppm * (eff_ppm * eff_ppm)
        if nrule_pen > 0.0 and not info.nrule_ok:
            sc -= nrule_pen
        if exotic_pen > 0.0 and not info.chnops_hal_only:
            sc -= exotic_pen
        phys_ll[i] = sc

    order = np.argsort(-phys_ll, kind="stable").astype(np.int64)
    t_eff = max(float(temperature), 1e-4)
    z = (phys_ll - float(np.max(phys_ll))) / t_eff
    ez = np.exp(np.clip(z, -60.0, 0.0))
    probs = ez / max(float(ez.sum()), 1e-30)

    return {
        "raw_ll": raw_ll,
        "physics_ll": phys_ll,
        "posterior_probs": probs,
        "order": order,
        "top_formulas": [str(candidate_formulas[int(idx)]) for idx in order],
    }
