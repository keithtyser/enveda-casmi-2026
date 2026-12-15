#!/usr/bin/env python3
"""Clean-Room Pure-MIT `FragSubstruct-CrossEnc-411k` Inference & Model Module (STREAM 2 — Model 2B).

100% FROM-SCRATCH, ZERO GNN, ZERO FPNet, ZERO warm-starting, 100% Kaggle Tesla T4 (`sm_75`) fp16-safe!
Physics-Informed Neural-Symbolic Fragmentation Cross-Encoder over Mass-Matched Theoretical Fragments.

Architecture (impossible for any GNN or FPNet to replicate):
  1. **Fast RDKit / MAGMA-v2 Graph-Cut + BRICS/Murcko Tokenizer (`smiles_to_fragsubstruct`):**
       - Numba-accelerated union-find enumerator for ALL exact **1-cut, 2-cut, and Retro-Diels-Alder (RDA)**
         bond cleavages with exact chemical BDE energies (`1.0..6.5`), 10-element composition, aromatic/ring
         flags, and element-conserving primary cascade daughters (`-H2O, -CO, -CO2, -NH3, -CH3OH, -HCOOH,
         -C2H2O, -SO3, -HPO3, -H3PO4, -HCl, -HF, -CH3`).
       - Extracts top `F_max=80` unique-mass theoretical fragment tokens + `S_sub=16` **BRICS / Murcko
         scaffold substructure hash tokens** + `20` ionization/adduct/fragmentability physics descriptors.
  2. **Multi-CE Peak Self-Attention Encoder (`3L x 256d x 8H`):**
       - Packs up to `M_max=48` observed peaks across diverse CEs & both polarities retaining exact `fp32`
         `(peak_mz, peak_nl, charge_base, ce_ev, pol, sqrt_i)`.
       - 12-octave `fp32` continuous Fourier `m/z` & neutral-loss embeddings + pairwise `|Δm/z|` NL bias.
  3. **Direct `|mz_obs - mz_frag| < 15 ppm` Gaussian Mass-Match Cross-Attention (`2L x 256d x 8H`):**
       - Vectorized `fp32` mass matching across all `5` H-shifts `dH in {-2,-1,0,+1,+2}` -> multi-scale
         Gaussian kernels (`5 ppm`, `15 ppm`, `35 ppm`), exact `< 15 ppm` indicator, `< 15 ppm` neutral-loss
         match, BDE cleavage ease, and CE-vs-BDE breakdown alignment injected as per-head attention bias!
       - Explicit **Unexplained-Peak Mass-Match Stats** AND **Unmatched-Labile-1-Cut Specificity Penalty**!
  4. **Dual (Neural + Symbolic-Physics) Per-Peak Competitive Attribution + Listwise Set-Attention (`2L x 256d x 8H`):**
       - Compares across `K` competing exact-formula isomers which structure uniquely explains each peak
         both neurally AND symbolically (`< 15 ppm` low-BDE lock), then runs permutation-equivariant
         masked Set-Attention -> `list_scores [B, K]`.

Public Inference API:
  - `load_fragsubstruct_crossenc_models(ckpt_paths, device="cuda", use_fp16=True)`
  - `score_fragsubstruct_crossenc_batch(models, mol_specs, mol_cand_smis, ...)`

License: MIT (100% clean-room implementation).
"""
from __future__ import annotations

import hashlib
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import numba as nb

    HAS_NUMBA = True
except Exception:
    nb = None  # type: ignore[assignment]
    HAS_NUMBA = False

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import BRICS, Descriptors, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    Chem = None  # type: ignore[assignment]
    BRICS = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    MurckoScaffold = None  # type: ignore[assignment]
    HAS_RDKIT = False


# ===========================================================================
# 1. Exact Physical Constants, Adducts & Cascade Table
# ===========================================================================
H_MASS: float = 1.00782503207
PROTON_MASS: float = 1.007276466812
ELECTRON_MASS: float = 0.000548579909
NA_PLUS_MASS: float = 22.98976928 - ELECTRON_MASS
K_PLUS_MASS: float = 38.96370649 - ELECTRON_MASS
_LOG101: float = math.log(101.0)

MODE_NEG: int = 0
MODE_POS: int = 1
INST_UNK: int = 7
NUM_INSTRUMENTS: int = 8
NUM_ADDUCTS: int = 24

MAX_FRAGS: int = 64
N_FRAG_FEATS: int = 16
MAX_SUBSTRUCTS: int = 16
FRAG_HASH_VOCAB: int = 4096
SUBSTRUCT_VOCAB: int = 8192
N_MOL_PHYS: int = 20
_FP32_EXACT_BUFFERS: tuple[str, ...] = ("fourier_freq", "nl_centers", "nl_freq", "dh_shifts")

ADDUCT_SPEC: tuple[tuple[str, float], ...] = (
    ("[M+H]+", PROTON_MASS),
    ("[M-H]-", -PROTON_MASS),
    ("[M+Na]+", NA_PLUS_MASS),
    ("[M+NH4]+", PROTON_MASS),
    ("[M+H-H2O]+", PROTON_MASS),
    ("[M+HCOO]-", -PROTON_MASS),
    ("[M+Cl]-", -PROTON_MASS),
    ("[M+CH3COO]-", -PROTON_MASS),
    ("[M+K]+", K_PLUS_MASS),
    ("[M-H-H2O]-", -PROTON_MASS),
    ("[M+H-2H2O]+", PROTON_MASS),
    ("[M+2H]2+", PROTON_MASS),
    ("[M+H+Na]2+", PROTON_MASS),
    ("[M+CH3OH+H]+", PROTON_MASS),
    ("[M+ACN+H]+", PROTON_MASS),
    ("[M+ACN+Na]+", NA_PLUS_MASS),
    ("[2M+H]+", PROTON_MASS),
    ("[2M+Na]+", NA_PLUS_MASS),
    ("[2M-H]-", -PROTON_MASS),
    ("[M]+", 0.0),
    ("[M]-", 0.0),
    ("[M+FA-H]-", -PROTON_MASS),
    ("<UNK_POS>", PROTON_MASS),
    ("<UNK_NEG>", -PROTON_MASS),
)
ADDUCT_CHARGE_BASE: tuple[float, ...] = tuple(b for _, b in ADDUCT_SPEC)
_ADDUCT_STR_TO_ID: dict[str, int] = {a: i for i, (a, _) in enumerate(ADDUCT_SPEC)}
_ADDUCT_ALIASES: dict[str, int] = {
    "M+H": 0, "[M+H]": 0, "[M+H]+": 0, "[M+H]1+": 0,
    "M-H": 1, "[M-H]": 1, "[M-H]-": 1, "[M-H]1-": 1,
    "M+Na": 2, "[M+Na]+": 2, "[M+Na]1+": 2,
    "M+NH4": 3, "[M+NH4]+": 3, "[M+NH4]1+": 3,
    "[M+H-H2O]+": 4, "[M-H2O+H]+": 4, "M-H2O+H": 4,
    "[M+HCOO]-": 5, "[M+CHO2]-": 5, "[M+FA-H]-": 21, "[M+HCOOH-H]-": 5,
    "[M+Cl]-": 6, "[M+Cl]1-": 6,
    "[M+CH3COO]-": 7, "[M+HAc-H]-": 7, "[M+C2H3O2]-": 7,
    "[M+K]+": 8, "[M-H-H2O]-": 9, "[M-H2O-H]-": 9,
    "[M+H-2H2O]+": 10, "[M-2H2O+H]+": 10,
    "[M+2H]2+": 11, "[M+H+Na]2+": 12,
    "[M+CH3OH+H]+": 13, "[M+ACN+H]+": 14, "[M+ACN+Na]+": 15,
    "[2M+H]+": 16, "[2M+Na]+": 17, "[2M-H]-": 18,
    "[M]+": 19, "[M]-": 20,
}

CANONICAL_NL_DA: tuple[float, ...] = (
    14.01565, 15.02348, 17.02655, 18.01056, 27.99491,
    28.03130, 32.02621, 36.02113, 42.01056, 43.98983,
    46.00548, 60.02113, 79.95681, 79.96633, 97.97690,
    132.04226, 146.05791, 162.05282, 176.03209, 180.06339,
)

# Element-conserving primary cascade losses: (mass_da, bde_add, req_C, req_H, req_N, req_O, req_P, req_S, req_F, req_Cl)
CASCADE_LOSSES = np.array(
    [
        [18.0105647, 0.90, 0, 2, 0, 1, 0, 0, 0, 0],  # -H2O
        [36.0211294, 1.80, 0, 4, 0, 2, 0, 0, 0, 0],  # -2H2O
        [27.9949146, 1.30, 1, 0, 0, 1, 0, 0, 0, 0],  # -CO
        [43.9898292, 1.10, 1, 0, 0, 2, 0, 0, 0, 0],  # -CO2
        [17.0265491, 1.00, 0, 3, 1, 0, 0, 0, 0, 0],  # -NH3
        [32.0262147, 1.20, 1, 4, 0, 1, 0, 0, 0, 0],  # -CH3OH
        [46.0054793, 1.25, 1, 2, 0, 2, 0, 0, 0, 0],  # -HCOOH
        [42.0105647, 1.30, 2, 2, 0, 1, 0, 0, 0, 0],  # -C2H2O
        [79.9568149, 1.00, 0, 0, 0, 3, 0, 1, 0, 0],  # -SO3
        [79.9663309, 1.00, 0, 0, 0, 3, 1, 0, 0, 0],  # -HPO3
        [97.9768956, 1.10, 0, 3, 0, 4, 1, 0, 0, 0],  # -H3PO4
        [35.9766777, 1.10, 0, 1, 0, 0, 0, 0, 0, 1],  # -HCl
        [20.0062283, 1.20, 0, 1, 0, 0, 0, 0, 1, 0],  # -HF
        [15.0234751, 1.60, 1, 3, 0, 0, 0, 0, 0, 0],  # -CH3
    ],
    dtype=np.float64,
)

_Z_TO_E10: dict[int, int] = {6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}
_ZOBRIST = np.random.default_rng(20261129).integers(1, (1 << 63) - 1, size=512, dtype=np.uint64)
_PT = Chem.GetPeriodicTable() if HAS_RDKIT and Chem is not None else None

_SMARTS_ACIDIC = []
_SMARTS_BASIC_N = []
_SMARTS_ALIPH_OH = None
_SMARTS_OXY = None
_SMARTS_LABILE = []
if HAS_RDKIT and Chem is not None:
    _SMARTS_ACIDIC = [
        Chem.MolFromSmarts(s)
        for s in (
            "[CX3](=O)[OX2H1]", "[OX2H][cX3]:[c]", "[SX4](=O)(=O)[OX2H1]",
            "[PX4](=O)([OX2H1])", "[SX4](=O)(=O)[NX3H1,H2]", "[OX2H][CX3]=[CX3]",
        )
    ]
    _SMARTS_BASIC_N = [
        Chem.MolFromSmarts(s)
        for s in (
            "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=O)]", "[nX2]", "[CX3](=[NX2])[NX3]",
        )
    ]
    _SMARTS_ALIPH_OH = Chem.MolFromSmarts("[CX4][OX2H]")
    _SMARTS_OXY = Chem.MolFromSmarts("[#8;!$([O-]);!$([O+])]")
    _SMARTS_LABILE = [
        Chem.MolFromSmarts(s)
        for s in ("[CX4]([OX2])[OX2][CX4]", "[CX3](=O)[OX2][#6]", "[CX3](=O)[NX3][#6]")
    ]


def encode_mode_fs(mode: Any, adduct: str = "") -> int:
    if isinstance(mode, (int, np.integer)):
        if int(mode) == 1:
            return MODE_POS
        if int(mode) <= 0:
            return MODE_NEG
    s = str(mode or "").strip().lower()
    if "neg" in s or s == "-":
        return MODE_NEG
    if "pos" in s or s == "+":
        return MODE_POS
    return MODE_NEG if str(adduct or "").strip().endswith("-") else MODE_POS


def encode_adduct_fs(adduct: Any, mode_id: int) -> int:
    s = str(adduct or "").strip()
    if s in _ADDUCT_STR_TO_ID:
        return _ADDUCT_STR_TO_ID[s]
    if s in _ADDUCT_ALIASES:
        return _ADDUCT_ALIASES[s]
    return 22 if mode_id != MODE_NEG else 23


def encode_instrument_fs(inst: Any) -> int:
    if isinstance(inst, (int, np.integer)):
        iv = int(inst)
        return iv if 0 <= iv < NUM_INSTRUMENTS else INST_UNK
    s = str(inst or "").strip().lower()
    if not s or s in ("unknown", "unk", "none", "nan"):
        return INST_UNK
    if any(k in s for k in ("orbitrap", "q-exactive", "exploris", "lumos", "fusion")):
        return 0
    if "tims" in s:
        return 1
    if any(k in s for k in ("qtof", "q-tof", "tof", "synapt", "impact")):
        return 2
    if any(k in s for k in ("fticr", "ft-icr", "ftms")):
        return 3
    if "astral" in s:
        return 4
    if "ion trap" in s or "iontrap" in s:
        return 5
    if "qqq" in s or "triple quad" in s:
        return 6
    return INST_UNK


def _parse_ce_fs(sp: dict[str, Any]) -> tuple[float, int]:
    for key in ("ce_ev", "ce_mean", "ce", "collision_energy"):
        v = sp.get(key)
        if v is None:
            continue
        try:
            fv = float(v)
            if math.isfinite(fv) and fv >= 0.0:
                return fv, int(bool(sp.get("is_ramp", 0)))
        except Exception:
            pass
    return -1.0, 0


# ===========================================================================
# 2. Fast Numba MAGMA-v2 Graph-Cut + RDA + Cascade Fragment Token Enumerator
# ===========================================================================
if HAS_NUMBA:

    @nb.njit(cache=True)
    def _uf_find_fs(parent: np.ndarray, x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    @nb.njit(cache=True)
    def _enumerate_frag_tokens_nb(
        n_atoms: int,
        exact_mass: float,
        amass: np.ndarray,       # [A] float64
        atom_e10: np.ndarray,    # [A, 10] int16
        atom_arom: np.ndarray,   # [A] uint8
        e_idx: np.ndarray,       # [B, 2] int32
        b_bde: np.ndarray,       # [B] float32
        b_ring_id: np.ndarray,   # [B] int32
        b_is_labile_het: np.ndarray,  # [B] uint8
        zobrist: np.ndarray,
        cascades: np.ndarray,
        max_frags: int = MAX_FRAGS,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Enumerate top `max_frags` deduplicated 1-cut / RDA / 2-cut + cascade fragment tokens!

        Returns:
          `(f_mass [F], f_nl [F], f_feat [F, 16], f_hash [F], f_valid [F], counts_3 [3])`
          where `counts_3 = (n_unique_1cut, n_unique_rda, n_unique_2cut)`.
        """
        f_mass = np.zeros(max_frags, dtype=np.float32)
        f_nl = np.zeros(max_frags, dtype=np.float32)
        f_feat = np.zeros((max_frags, 16), dtype=np.float32)
        f_hash = np.zeros(max_frags, dtype=np.int32)
        f_valid = np.zeros(max_frags, dtype=np.bool_)
        counts_3 = np.zeros(3, dtype=np.int32)

        n_bonds = e_idx.shape[0]
        if n_atoms <= 1 or n_bonds == 0:
            return f_mass, f_nl, f_feat, f_hash, f_valid, counts_3

        max_cuts = 2 if n_bonds <= 75 else 1
        cap = 4096
        ht_size = 16384
        ht_mask = np.int64(ht_size - 1)
        ht_mask_u = np.uint64(ht_size - 1)
        ht_key = np.zeros(ht_size, dtype=np.uint64)
        ht_idx = np.full(ht_size, -1, dtype=np.int32)

        o_mass = np.empty(cap, dtype=np.float64)
        o_bde = np.empty(cap, dtype=np.float32)
        o_ctype = np.empty(cap, dtype=np.int8)   # 1=1cut, 2=2cut, 3=RDA
        o_cnt = np.empty(cap, dtype=np.int16)
        o_arom = np.empty(cap, dtype=np.int16)
        o_ring_brk = np.empty(cap, dtype=np.uint8)
        o_lab_het = np.empty(cap, dtype=np.uint8)
        o_e10 = np.zeros((cap, 10), dtype=np.int16)
        n_raw = 0

        parent = np.empty(n_atoms, dtype=np.int32)
        root_id = np.empty(n_atoms, dtype=np.int32)
        comp_hash = np.empty(n_atoms, dtype=np.uint64)
        comp_mass = np.empty(n_atoms, dtype=np.float64)
        comp_cnt = np.empty(n_atoms, dtype=np.int16)
        comp_arom = np.empty(n_atoms, dtype=np.int16)
        comp_e10 = np.zeros((n_atoms, 10), dtype=np.int16)

        n_tasks = n_bonds + (n_bonds * (n_bonds - 1) // 2 if max_cuts == 2 else 0)
        cut_a = np.empty(n_tasks, dtype=np.int32)
        cut_b = np.empty(n_tasks, dtype=np.int32)
        p = 0
        for i in range(n_bonds):
            cut_a[p] = i
            cut_b[p] = -1
            p += 1
        if max_cuts == 2:
            skip_da = n_bonds > 38
            for i in range(n_bonds):
                bi_ar = b_bde[i] >= 5.0
                for j in range(i + 1, n_bonds):
                    if skip_da and bi_ar and (b_bde[j] >= 5.0):
                        continue
                    cut_a[p] = i
                    cut_b[p] = j
                    p += 1
        n_tasks = p

        for t in range(n_tasks):
            b1 = cut_a[t]
            b2 = cut_b[t]
            is_rda = 0
            if b2 < 0:
                ctype = 1
                cut_bde = float(b_bde[b1])
                ring_brk = 1 if b_ring_id[b1] >= 0 else 0
                lab_het = int(b_is_labile_het[b1])
            else:
                cut_bde = float(b_bde[b1] + b_bde[b2])
                r1 = int(b_ring_id[b1])
                r2 = int(b_ring_id[b2])
                ring_brk = 1 if (r1 >= 0 or r2 >= 0) else 0
                lab_het = 1 if (b_is_labile_het[b1] != 0 or b_is_labile_het[b2] != 0) else 0
                if r1 >= 0 and r1 == r2 and b_bde[b1] < 5.0 and b_bde[b2] < 5.0:
                    cut_bde *= 0.80
                    is_rda = 1
                    ctype = 3
                else:
                    ctype = 2

            for a in range(n_atoms):
                parent[a] = a
            for bi in range(n_bonds):
                if bi == b1 or bi == b2:
                    continue
                ru = _uf_find_fs(parent, e_idx[bi, 0])
                rv = _uf_find_fs(parent, e_idx[bi, 1])
                if ru != rv:
                    parent[rv] = ru

            n_comp = 0
            for a in range(n_atoms):
                root_id[a] = -1
            for a in range(n_atoms):
                r = _uf_find_fs(parent, a)
                cid = root_id[r]
                if cid < 0:
                    cid = n_comp
                    root_id[r] = cid
                    comp_hash[cid] = np.uint64(0)
                    comp_mass[cid] = 0.0
                    comp_cnt[cid] = 0
                    comp_arom[cid] = 0
                    for e in range(10):
                        comp_e10[cid, e] = 0
                    n_comp += 1
                comp_hash[cid] ^= zobrist[a]
                comp_mass[cid] += amass[a]
                comp_cnt[cid] += 1
                comp_arom[cid] += int(atom_arom[a])
                for e in range(10):
                    comp_e10[cid, e] += atom_e10[a, e]

            if n_comp < 2:
                continue

            for cid in range(n_comp):
                cnt = int(comp_cnt[cid])
                if cnt <= 0 or cnt >= n_atoms:
                    continue
                cm = comp_mass[cid]
                if cm < 25.0:
                    continue
                h = comp_hash[cid]
                if h == np.uint64(0):
                    h = np.uint64(1)
                slot = np.int64(h & ht_mask_u)
                found = -1
                while ht_key[slot] != np.uint64(0):
                    if ht_key[slot] == h:
                        found = ht_idx[slot]
                        break
                    slot = (slot + np.int64(1)) & ht_mask
                if found >= 0:
                    if cut_bde < o_bde[found]:
                        o_bde[found] = np.float32(cut_bde)
                        o_ctype[found] = ctype
                        o_ring_brk[found] = ring_brk
                        o_lab_het[found] = lab_het
                    continue
                if n_raw >= cap - 1:
                    continue
                ht_key[slot] = h
                ht_idx[slot] = n_raw
                o_mass[n_raw] = cm
                o_bde[n_raw] = np.float32(cut_bde)
                o_ctype[n_raw] = ctype
                o_cnt[n_raw] = cnt
                o_arom[n_raw] = comp_arom[cid]
                o_ring_brk[n_raw] = ring_brk
                o_lab_het[n_raw] = lab_het
                for e in range(10):
                    o_e10[n_raw, e] = comp_e10[cid, e]
                n_raw += 1

        # Count raw 1-cut / RDA / 2-cut totals before truncating
        for i in range(n_raw):
            ct = int(o_ctype[i])
            if ct == 1:
                counts_3[0] += 1
            elif ct == 3:
                counts_3[1] += 1
            else:
                counts_3[2] += 1

        if n_raw == 0:
            return f_mass, f_nl, f_feat, f_hash, f_valid, counts_3

        # Priority score for direct fragments: favor 1-cuts & RDA & lowest BDE
        prio = np.empty(n_raw, dtype=np.float32)
        for i in range(n_raw):
            ct = int(o_ctype[i])
            bonus = -1.2 if ct == 1 else (-0.6 if ct == 3 else 0.0)
            prio[i] = o_bde[i] + np.float32(bonus)
        order = np.argsort(prio)

        # Keep up to (max_frags - 16) unique-mass (within 1 mDa) direct fragments
        direct_cap = max_frags - 16
        sel_masses = np.empty(max_frags, dtype=np.float64)
        n_sel = 0
        # Remember top 12 direct fragments (or parent) to spawn element-conserving cascades!
        src_idx = np.empty(12, dtype=np.int32)
        n_src = 0
        inv_na = 1.0 / float(max(1, n_atoms))

        for oi in range(n_raw):
            if n_sel >= direct_cap:
                break
            idx = order[oi]
            m_cur = o_mass[idx]
            dup = False
            for j in range(n_sel):
                if abs(sel_masses[j] - m_cur) < 0.001:
                    dup = True
                    break
            if dup:
                continue
            sel_masses[n_sel] = m_cur
            f_mass[n_sel] = np.float32(m_cur)
            f_nl[n_sel] = np.float32(max(0.0, exact_mass - m_cur))
            ct = int(o_ctype[idx])
            f_feat[n_sel, 0] = min(o_bde[idx], np.float32(10.0)) / np.float32(8.0)
            f_feat[n_sel, 1] = 1.0 if ct == 1 else 0.0
            f_feat[n_sel, 2] = 1.0 if ct == 2 else 0.0
            f_feat[n_sel, 3] = 1.0 if ct == 3 else 0.0
            f_feat[n_sel, 4] = 0.0  # direct (not cascade)
            f_feat[n_sel, 5] = float(o_cnt[idx]) * inv_na
            f_feat[n_sel, 6] = float(o_arom[idx]) / float(max(1, int(o_cnt[idx])))
            f_feat[n_sel, 7] = float(o_ring_brk[idx])
            f_feat[n_sel, 8] = float(o_lab_het[idx])
            f_feat[n_sel, 9] = min(float(o_e10[idx, 0]), 30.0) / 30.0
            f_feat[n_sel, 10] = min(float(o_e10[idx, 1]), 60.0) / 60.0
            f_feat[n_sel, 11] = min(float(o_e10[idx, 2]), 10.0) / 10.0
            f_feat[n_sel, 12] = min(float(o_e10[idx, 3]), 15.0) / 15.0
            f_feat[n_sel, 13] = min(float(o_e10[idx, 4]), 4.0) / 4.0
            f_feat[n_sel, 14] = min(float(o_e10[idx, 5]), 4.0) / 4.0
            hal = float(o_e10[idx, 6] + o_e10[idx, 7] + o_e10[idx, 8] + o_e10[idx, 9])
            f_feat[n_sel, 15] = min(hal, 6.0) / 6.0
            # Deterministic formula+cut chemical hash in 1..FRAG_HASH_VOCAB-1
            fh = (
                int(o_e10[idx, 0]) * 131
                + int(o_e10[idx, 1]) * 17
                + int(o_e10[idx, 2]) * 521
                + int(o_e10[idx, 3]) * 997
                + int(o_e10[idx, 4]) * 1601
                + int(o_e10[idx, 5]) * 2027
                + int(hal) * 2671
                + ct * 31
                + int(o_ring_brk[idx]) * 7
            )
            f_hash[n_sel] = (abs(fh) % (FRAG_HASH_VOCAB - 1)) + 1
            f_valid[n_sel] = True
            if n_src < 12:
                src_idx[n_src] = idx
                n_src += 1
            n_sel += 1

        # Add up to 16 element-conserving cascade daughters (first from intact parent, then top low-BDE frags)
        tot_e10 = np.zeros(10, dtype=np.int16)
        tot_arom = 0
        for a in range(n_atoms):
            tot_arom += int(atom_arom[a])
            for e in range(10):
                tot_e10[e] += atom_e10[a, e]

        n_casc = cascades.shape[0]
        # 1) Intact parent cascade losses (M - H2O, M - CO, M - CO2, etc.)
        for ci in range(n_casc):
            if n_sel >= max_frags:
                break
            c_loss = cascades[ci, 0]
            c_bde = cascades[ci, 1]
            ok = True
            for e in range(8):
                if tot_e10[e] < cascades[ci, 2 + e]:
                    ok = False
                    break
            if not ok:
                continue
            dm = exact_mass - c_loss
            if dm < 25.0:
                continue
            dup = False
            for j in range(n_sel):
                if abs(sel_masses[j] - dm) < 0.002:
                    dup = True
                    break
            if dup:
                continue
            sel_masses[n_sel] = dm
            f_mass[n_sel] = np.float32(dm)
            f_nl[n_sel] = np.float32(c_loss)
            f_feat[n_sel, 0] = min(float(c_bde), 10.0) / 8.0
            f_feat[n_sel, 4] = 1.0  # cascade flag
            f_feat[n_sel, 5] = 0.95
            f_feat[n_sel, 6] = float(tot_arom) * inv_na
            for e in range(6):
                rem = max(0.0, float(tot_e10[e]) - cascades[ci, 2 + e])
                scale = (30.0, 60.0, 10.0, 15.0, 4.0, 4.0)[e]
                f_feat[n_sel, 9 + e] = min(rem, scale) / scale
            f_hash[n_sel] = ((ci + 1) * 97 + int(tot_e10[0]) * 13) % (FRAG_HASH_VOCAB - 1) + 1
            f_valid[n_sel] = True
            n_sel += 1

        # 2) Secondary cascades from top low-BDE 1-cut / RDA fragments
        for si in range(n_src):
            if n_sel >= max_frags:
                break
            idx = src_idx[si]
            for ci in range(min(8, n_casc)):
                if n_sel >= max_frags:
                    break
                c_loss = cascades[ci, 0]
                c_bde = cascades[ci, 1]
                ok = True
                for e in range(8):
                    if o_e10[idx, e] < cascades[ci, 2 + e]:
                        ok = False
                        break
                if not ok:
                    continue
                dm = o_mass[idx] - c_loss
                if dm < 25.0:
                    continue
                dup = False
                for j in range(n_sel):
                    if abs(sel_masses[j] - dm) < 0.002:
                        dup = True
                        break
                if dup:
                    continue
                sel_masses[n_sel] = dm
                f_mass[n_sel] = np.float32(dm)
                f_nl[n_sel] = np.float32(max(0.0, exact_mass - dm))
                f_feat[n_sel, 0] = min(float(o_bde[idx]) + float(c_bde), 10.0) / 8.0
                f_feat[n_sel, 4] = 1.0
                f_feat[n_sel, 5] = float(o_cnt[idx]) * inv_na
                f_feat[n_sel, 6] = float(o_arom[idx]) / float(max(1, int(o_cnt[idx])))
                f_feat[n_sel, 7] = float(o_ring_brk[idx])
                f_feat[n_sel, 8] = float(o_lab_het[idx])
                for e in range(6):
                    rem = max(0.0, float(o_e10[idx, e]) - cascades[ci, 2 + e])
                    scale = (30.0, 60.0, 10.0, 15.0, 4.0, 4.0)[e]
                    f_feat[n_sel, 9 + e] = min(rem, scale) / scale
                f_hash[n_sel] = ((ci + 17) * 193 + int(o_e10[idx, 0]) * 29 + int(o_e10[idx, 3]) * 53) % (FRAG_HASH_VOCAB - 1) + 1
                f_valid[n_sel] = True
                n_sel += 1

        return f_mass, f_nl, f_feat, f_hash, f_valid, counts_3


def _hash_substruct_token(prefix: str, text: str) -> int:
    h = hashlib.blake2b(f"{prefix}:{text}".encode("utf-8"), digest_size=4).digest()
    return (int.from_bytes(h, "little") % (SUBSTRUCT_VOCAB - 1)) + 1


def smiles_to_fragsubstruct(smi: str, max_frags: int = MAX_FRAGS, max_subs: int = MAX_SUBSTRUCTS) -> dict[str, np.ndarray]:
    """ZERO-GNN, ZERO-FPNet RDKit + MAGMA-v2 theoretical fragment & BRICS/Murcko substructure tokenizer."""
    dummy = {
        "frag_mass": np.zeros(max_frags, dtype=np.float32),
        "frag_nl": np.zeros(max_frags, dtype=np.float32),
        "frag_feat": np.zeros((max_frags, N_FRAG_FEATS), dtype=np.float32),
        "frag_hash": np.zeros(max_frags, dtype=np.int32),
        "frag_valid": np.zeros(max_frags, dtype=np.bool_),
        "sub_ids": np.zeros(max_subs, dtype=np.int32),
        "sub_valid": np.zeros(max_subs, dtype=np.bool_),
        "mol_phys": np.zeros(N_MOL_PHYS, dtype=np.float32),
    }
    if not HAS_RDKIT or Chem is None or _PT is None or not smi:
        return dummy

    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return dummy
    Chem.RemoveStereochemistry(mol)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())

    n_a = mol.GetNumAtoms()
    if n_a == 0 or n_a > 160:
        return dummy

    exact_mass = float(Descriptors.ExactMolWt(mol))
    amass = np.empty(n_a, dtype=np.float64)
    atom_e10 = np.zeros((n_a, 10), dtype=np.int16)
    atom_z = np.empty(n_a, dtype=np.int32)
    atom_arom = np.zeros(n_a, dtype=np.uint8)
    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        atom_z[i] = z
        atom_arom[i] = 1 if atom.GetIsAromatic() else 0
        iso = atom.GetIsotope()
        base_m = _PT.GetMassForIsotope(z, iso) if iso > 0 else _PT.GetMostCommonIsotopeMass(z)
        nh = int(atom.GetTotalNumHs())
        amass[i] = base_m + nh * H_MASS
        e10 = _Z_TO_E10.get(z, -1)
        if e10 >= 0:
            atom_e10[i, e10] += 1
        atom_e10[i, 1] += nh

    ri = mol.GetRingInfo()
    n_b = mol.GetNumBonds()
    b_ring_id = np.full(n_b, -1, dtype=np.int32)
    for r_idx, b_tuple in enumerate(ri.BondRings()):
        for bi in b_tuple:
            if b_ring_id[bi] < 0:
                b_ring_id[bi] = r_idx

    adj_het_or_pi = np.zeros(n_a, dtype=np.bool_)
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        if atom_z[u] != 6 or atom_arom[u] or bt != Chem.rdchem.BondType.SINGLE:
            adj_het_or_pi[v] = True
        if atom_z[v] != 6 or atom_arom[v] or bt != Chem.rdchem.BondType.SINGLE:
            adj_het_or_pi[u] = True

    e_idx = np.empty((n_b, 2), dtype=np.int32)
    b_bde = np.empty(n_b, dtype=np.float32)
    b_lab_het = np.zeros(n_b, dtype=np.uint8)
    n_labile_1cut = 0
    for bi, bond in enumerate(mol.GetBonds()):
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        e_idx[bi, 0] = u
        e_idx[bi, 1] = v
        bt = bond.GetBondType()
        in_r = bond.IsInRing()
        is_het = (atom_z[u] != 6) or (atom_z[v] != 6)
        if bond.GetIsAromatic():
            bde = 5.5
        elif bt == Chem.rdchem.BondType.TRIPLE:
            bde = 6.5
        elif bt == Chem.rdchem.BondType.DOUBLE:
            bde = 4.2 if in_r else 3.8
        else:
            if not in_r:
                if is_het:
                    bde = 1.0
                    b_lab_het[bi] = 1
                    n_labile_1cut += 1
                elif adj_het_or_pi[u] or adj_het_or_pi[v]:
                    bde = 1.5
                    n_labile_1cut += 1
                else:
                    bde = 2.0
            else:
                bde = 2.2 if is_het else 3.0
        b_bde[bi] = np.float32(bde)

    if HAS_NUMBA:
        f_mass, f_nl, f_feat, f_hash, f_valid, c3 = _enumerate_frag_tokens_nb(
            n_a, exact_mass, amass, atom_e10, atom_arom, e_idx, b_bde, b_ring_id,
            b_lab_het, _ZOBRIST, CASCADE_LOSSES, max_frags,
        )
    else:
        f_mass, f_nl, f_feat, f_hash, f_valid = (
            dummy["frag_mass"].copy(), dummy["frag_nl"].copy(), dummy["frag_feat"].copy(),
            dummy["frag_hash"].copy(), dummy["frag_valid"].copy(),
        )
        c3 = np.zeros(3, dtype=np.int32)

    # BRICS + Murcko Substructure Hash Tokens (fast, non-combinatorial O(bonds) fragmentation!)
    sub_tokens: list[int] = []
    seen_s: set[int] = set()
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and scaf.GetNumAtoms() > 0:
            sc_smi = Chem.MolToSmiles(scaf, isomericSmiles=False, canonical=True)
            tid = _hash_substruct_token("MSC", sc_smi)
            if tid not in seen_s:
                seen_s.add(tid)
                sub_tokens.append(tid)
            gsc = MurckoScaffold.MakeScaffoldGeneric(scaf)
            if gsc is not None and gsc.GetNumAtoms() > 0:
                g_smi = Chem.MolToSmiles(gsc, isomericSmiles=False, canonical=True)
                tid2 = _hash_substruct_token("GSC", g_smi)
                if tid2 not in seen_s:
                    seen_s.add(tid2)
                    sub_tokens.append(tid2)
    except Exception:
        pass

    try:
        brics_mol = BRICS.BreakBRICSBonds(mol)
        b_frags = Chem.GetMolFrags(brics_mol, asMols=True, sanitizeFrags=False)
        b_smis = sorted({Chem.MolToSmiles(bf, isomericSmiles=False, canonical=True) for bf in b_frags})
        for bs in b_smis:
            tid = _hash_substruct_token("BRC", bs)
            if tid not in seen_s:
                seen_s.add(tid)
                sub_tokens.append(tid)
                if len(sub_tokens) >= max_subs:
                    break
    except Exception:
        pass

    # Add ring-system signature tokens if room remains
    if len(sub_tokens) < max_subs:
        r_sizes = sorted(len(r) for r in ri.AtomRings())
        if r_sizes:
            tid = _hash_substruct_token("RNG", ",".join(str(x) for x in r_sizes[:8]))
            if tid not in seen_s:
                seen_s.add(tid)
                sub_tokens.append(tid)

    sub_ids = np.zeros(max_subs, dtype=np.int32)
    sub_valid = np.zeros(max_subs, dtype=np.bool_)
    n_sub = min(len(sub_tokens), max_subs)
    if n_sub > 0:
        sub_ids[:n_sub] = sub_tokens[:n_sub]
        sub_valid[:n_sub] = True

    # 20-dim Ionization / Adduct / Fragmentability Physics Vector
    has_acidic = sum(1 for p in _SMARTS_ACIDIC if p is not None and mol.HasSubstructMatch(p))
    has_basic = sum(1 for p in _SMARTS_BASIC_N if p is not None and mol.HasSubstructMatch(p))
    n_aliph_oh = len(mol.GetSubstructMatches(_SMARTS_ALIPH_OH)) if _SMARTS_ALIPH_OH is not None else 0
    n_oxy = len(mol.GetSubstructMatches(_SMARTS_OXY)) if _SMARTS_OXY is not None else 0
    n_lab_smarts = sum(len(mol.GetSubstructMatches(p)) for p in _SMARTS_LABILE if p is not None)
    n_hba = int(rdMolDescriptors.CalcNumHBA(mol))
    n_hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    n_arom_r = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_aliph_r = int(rdMolDescriptors.CalcNumAliphaticRings(mol))
    n_het_r = int(rdMolDescriptors.CalcNumHeterocycles(mol))
    f_csp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    tot_c = float(atom_e10[:, 0].sum())
    tot_h = float(atom_e10[:, 1].sum())
    tot_n = float(atom_e10[:, 2].sum())
    tot_hal = float(atom_e10[:, 6:10].sum())
    dbe = max(0.0, tot_c - 0.5 * (tot_h + tot_hal) + 0.5 * tot_n + 1.0)

    mol_phys = np.array(
        [
            exact_mass / 1000.0,
            float(n_a) / 60.0,
            min(has_acidic, 5) / 5.0,
            min(has_basic, 5) / 5.0,
            min(n_aliph_oh, 8) / 8.0,
            min(n_oxy, 15) / 15.0,
            min(n_lab_smarts, 8) / 8.0,
            min(n_hba, 15) / 15.0,
            min(n_hbd, 10) / 10.0,
            min(n_rot, 15) / 15.0,
            min(n_arom_r, 6) / 6.0,
            min(n_aliph_r, 6) / 6.0,
            min(n_het_r, 6) / 6.0,
            f_csp3,
            min(tpsa, 250.0) / 250.0,
            min(dbe, 25.0) / 25.0,
            math.log1p(float(c3[0])) / 5.0,
            math.log1p(float(c3[1])) / 5.0,
            math.log1p(float(c3[2])) / 7.0,
            float(n_labile_1cut) / float(max(1, n_b)),
        ],
        dtype=np.float32,
    )

    return {
        "frag_mass": f_mass,
        "frag_nl": f_nl,
        "frag_feat": f_feat,
        "frag_hash": f_hash,
        "frag_valid": f_valid,
        "sub_ids": sub_ids,
        "sub_valid": sub_valid,
        "mol_phys": mol_phys,
    }


def collate_fragsubstruct_batch(items: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack `G` fixed-size fragment/substructure token dicts into batch arrays."""
    return {
        "frag_mass": np.stack([it["frag_mass"] for it in items], axis=0),
        "frag_nl": np.stack([it["frag_nl"] for it in items], axis=0),
        "frag_feat": np.stack([it["frag_feat"] for it in items], axis=0),
        "frag_hash": np.stack([it["frag_hash"] for it in items], axis=0).astype(np.int64),
        "frag_valid": np.stack([it["frag_valid"] for it in items], axis=0),
        "sub_ids": np.stack([it["sub_ids"] for it in items], axis=0).astype(np.int64),
        "sub_valid": np.stack([it["sub_valid"] for it in items], axis=0),
        "mol_phys": np.stack([it["mol_phys"] for it in items], axis=0),
    }


# ===========================================================================
# 3. Multi-CE / Dual-Polarity Observed Peak Packer (Exact fp32 Physics Coords)
# ===========================================================================
def pack_mol_peaks_fs(
    spectra: Sequence[dict[str, Any]],
    *,
    max_peaks_total: int = 32,
    max_specs: int = 4,
    drop_inst_ce: bool = False,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Pack top `max_peaks_total` peaks across up to `max_specs` diverse CE/polarity spectra of 1 molecule."""
    pk_mz = np.zeros(max_peaks_total, dtype=np.float32)
    pk_nl = np.zeros(max_peaks_total, dtype=np.float32)
    pk_base = np.full(max_peaks_total, PROTON_MASS, dtype=np.float32)
    pk_feat = np.zeros((max_peaks_total, 7), dtype=np.float32)  # [sqrt_i, log_i, ce, ce_known, pol, ramp, prec/1000]
    pk_add = np.full(max_peaks_total, 22, dtype=np.int64)
    pk_inst = np.full(max_peaks_total, INST_UNK, dtype=np.int64)
    pk_valid = np.zeros(max_peaks_total, dtype=np.bool_)

    if not spectra:
        return {
            "pk_mz": pk_mz, "pk_nl": pk_nl, "pk_base": pk_base, "pk_feat": pk_feat,
            "pk_add": pk_add, "pk_inst": pk_inst, "pk_valid": pk_valid,
        }

    # Choose up to max_specs diverse spectra (prefer both polarities + CE spread)
    parsed = []
    for sp in spectra:
        mz = np.asarray(sp.get("mz", sp.get("mzs", sp.get("ms2_mzs", ()))), dtype=np.float64)
        it = np.asarray(sp.get("it", sp.get("ints", sp.get("intensities", sp.get("ms2_normalized_intensities", ())))), dtype=np.float64)
        pmz = float(sp.get("prec", sp.get("prec_mz", sp.get("precursor_mz", 300.0))) or 300.0)
        ad_str = str(sp.get("adduct", "") or "")
        m_id = encode_mode_fs(sp.get("mode", sp.get("ionization_mode", 1)), ad_str)
        a_id = encode_adduct_fs(ad_str, m_id)
        i_id = encode_instrument_fs(sp.get("inst", sp.get("instrument", INST_UNK)))
        ce_v, ramp_v = _parse_ce_fs(sp)
        parsed.append((mz, it, pmz, m_id, a_id, i_id, ce_v, ramp_v))

    if len(parsed) > max_specs:
        by_pol: dict[int, list[int]] = {}
        for i, tup in enumerate(parsed):
            by_pol.setdefault(tup[3], []).append(i)
        sel: list[int] = []
        for pol in sorted(by_pol.keys(), reverse=True):
            sel.append(max(by_pol[pol], key=lambda i: len(parsed[i][0])))
            if len(sel) >= max_specs:
                break
        rem = [i for i in range(len(parsed)) if i not in sel]
        rem.sort(key=lambda i: (parsed[i][6] if parsed[i][6] >= 0 else 35.0, -len(parsed[i][0])))
        need = max_specs - len(sel)
        for k in range(min(need, len(rem))):
            pos = int(round(k * (len(rem) - 1) / max(1, need - 1))) if need > 1 else len(rem) // 2
            if rem[pos] not in sel:
                sel.append(rem[pos])
        for i in rem:
            if len(sel) >= max_specs:
                break
            if i not in sel:
                sel.append(i)
        parsed = [parsed[i] for i in sel[:max_specs]]

    # Allocate peak budget fairly across selected spectra
    per_sp_cap = max(8, max_peaks_total // max(1, len(parsed)))
    rows: list[tuple[float, float, float, float, float, float, float, float, float, float, int, int]] = []
    for mz, it, pmz, m_id, a_id, i_id, ce_v, ramp_v in parsed:
        if augment and rng is not None and len(mz) > 0:
            pmz = max(40.0, min(1499.5, pmz + float(rng.normal(0.0, 0.0008))))
            mz = np.clip(mz + rng.normal(0.0, 0.0010, size=len(mz)), 0.5, 1499.5)
            it = it * np.exp(rng.normal(0.0, 0.22, size=len(it)))
            if len(mz) > 8:
                keep = (it >= 0.10 * it.max()) | (rng.random(len(mz)) >= float(rng.uniform(0.05, 0.14)))
                if int(keep.sum()) >= 3:
                    mz, it = mz[keep], it[keep]

        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (it > 0.0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        mx = float(it.max())
        if mx > 0.0:
            it = it / mx
        if len(mz) > per_sp_cap:
            ti = np.argpartition(it, -per_sp_cap)[-per_sp_cap:]
            mz, it = mz[ti], it[ti]

        base = float(ADDUCT_CHARGE_BASE[a_id]) if 0 <= a_id < NUM_ADDUCTS else (PROTON_MASS if m_id == MODE_POS else -PROTON_MASS)
        pol_f = 1.0 if m_id == MODE_POS else -1.0
        if drop_inst_ce:
            inst_u = INST_UNK
            ce_u, ce_k, ramp_u = 0.0, 0.0, 0.0
        else:
            inst_u = i_id
            if ce_v >= 0.0 and math.isfinite(ce_v):
                ce_u = float(np.clip(ce_v, 0.0, 200.0)) / 100.0
                ce_k = 1.0
                ramp_u = float(ramp_v)
            else:
                ce_u, ce_k, ramp_u = 0.0, 0.0, 0.0

        for m_val, i_val in zip(mz.tolist(), it.tolist()):
            sq = math.sqrt(max(0.0, min(1.0, i_val)))
            lg = math.log1p(100.0 * max(0.0, min(1.0, i_val))) / _LOG101
            rows.append((m_val, max(0.0, pmz - m_val), base, sq, lg, ce_u, ce_k, pol_f, ramp_u, pmz / 1000.0, a_id, inst_u))

    if len(rows) > max_peaks_total:
        rows.sort(key=lambda r: r[3], reverse=True)
        rows = rows[:max_peaks_total]
    rows.sort(key=lambda r: (r[0], r[5], r[7]))  # deterministic sort by (m/z, CE, polarity)

    for i, r in enumerate(rows):
        pk_mz[i] = r[0]
        pk_nl[i] = r[1]
        pk_base[i] = r[2]
        pk_feat[i, 0] = r[3]
        pk_feat[i, 1] = r[4]
        pk_feat[i, 2] = r[5]
        pk_feat[i, 3] = r[6]
        pk_feat[i, 4] = r[7]
        pk_feat[i, 5] = r[8]
        pk_feat[i, 6] = r[9]
        pk_add[i] = r[10]
        pk_inst[i] = r[11]
        pk_valid[i] = True

    return {
        "pk_mz": pk_mz, "pk_nl": pk_nl, "pk_base": pk_base, "pk_feat": pk_feat,
        "pk_add": pk_add, "pk_inst": pk_inst, "pk_valid": pk_valid,
    }


def prepare_mol_peaks_batch_fs(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    *,
    max_peaks_total: int = 32,
    max_specs: int = 4,
    drop_inst_ce: bool = False,
) -> dict[str, torch.Tensor]:
    items = [
        pack_mol_peaks_fs(sps, max_peaks_total=max_peaks_total, max_specs=max_specs, drop_inst_ce=drop_inst_ce)
        for sps in mol_specs
    ]
    return {k: torch.from_numpy(np.stack([it[k] for it in items], axis=0)) for k in items[0]}


# ===========================================================================
# 4. Physics-Informed Peak-to-Theoretical-Fragment Cross-Encoder (ZERO GNN!)
# ===========================================================================
@dataclass
class FragSubstructCrossEncConfig:
    d_model: int = 256
    n_heads: int = 8
    n_peak_layers: int = 3
    n_frag_layers: int = 2
    n_cross_layers: int = 2
    n_list_layers: int = 2
    d_ff: int = 768
    max_peaks_total: int = 32
    max_specs: int = 4
    max_frags: int = MAX_FRAGS
    max_subs: int = MAX_SUBSTRUCTS
    n_fourier_freqs: int = 12
    n_nl_freqs: int = 6
    dropout: float = 0.10
    comp_tau_init: float = 1.0


class _FSSDPAEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        n, s_len, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(n, s_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        safe = key_valid.clone()
        empty = ~safe.any(dim=-1)
        if empty.any():
            safe[empty, 0] = True
        if attn_bias is not None:
            mask = attn_bias.to(dtype=q.dtype).masked_fill(~safe[:, None, None, :], -1e4)
        else:
            mask = safe[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.proj(out.transpose(1, 2).contiguous().view(n, s_len, d)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.norm2(x)))))
        return x


class _FSSDPACrossBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(
        self, q_in: torch.Tensor, kv_in: torch.Tensor, kv_valid: torch.Tensor, attn_bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        n, m_len, d = q_in.shape
        t_len = kv_in.shape[1]
        q = self.q_proj(self.norm_q(q_in)).view(n, m_len, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(kv_in)).view(n, t_len, 2, self.n_heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        safe = kv_valid.clone()
        empty = ~safe.any(dim=-1)
        if empty.any():
            safe[empty, 0] = True
        if attn_bias is not None:
            mask = attn_bias.to(dtype=q.dtype).masked_fill(~safe[:, None, None, :], -1e4)
        else:
            mask = safe[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop.p if self.training else 0.0)
        x = q_in + self.drop(self.out_proj(out.transpose(1, 2).contiguous().view(n, m_len, d)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.norm_ff(x)))))
        return x


def _linear_fp32(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x.float(), layer.weight.float(), layer.bias.float() if layer.bias is not None else None)


class FragSubstructCrossEncoder(nn.Module):
    """ZERO-GNN, ZERO-FPNet Physics-Informed Neural-Symbolic Fragmentation Cross-Encoder."""

    def __init__(self, cfg: FragSubstructCrossEncConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FragSubstructCrossEncConfig()
        d = self.cfg.d_model
        nf = self.cfg.n_fourier_freqs

        # Exact fp32 physical buffers
        freqs = [2.0 * math.pi * (2.0 ** k) for k in range(-2, -2 + nf)]
        self.register_buffer("fourier_freq", torch.tensor(freqs, dtype=torch.float32))
        self.register_buffer("nl_centers", torch.tensor(CANONICAL_NL_DA, dtype=torch.float32))
        self.register_buffer(
            "nl_freq",
            torch.tensor([2.0 * math.pi * (2.0 ** k) / 500.0 for k in range(self.cfg.n_nl_freqs)], dtype=torch.float32),
        )
        self.register_buffer("dh_shifts", torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32) * H_MASS)

        # 1. Observed Multi-CE Peak Encoder
        pk_in_dim = 2 + 4 * nf + 7  # mz/1000, nl/1000, 4*nf fourier, 7 pk_feat
        self.pk_in = nn.Sequential(nn.Linear(pk_in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.inst_emb = nn.Embedding(NUM_INSTRUMENTS, d)
        self.nl_pair_proj = nn.Linear(len(CANONICAL_NL_DA) + 2 * self.cfg.n_nl_freqs + 1, self.cfg.n_heads)
        nn.init.zeros_(self.nl_pair_proj.weight)
        nn.init.zeros_(self.nl_pair_proj.bias)
        self.peak_blocks = nn.ModuleList(
            [_FSSDPAEncoderBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout) for _ in range(self.cfg.n_peak_layers)]
        )
        self.peak_norm = nn.LayerNorm(d)
        self.peak_imp_head = nn.Linear(d, 1)

        # 2. Theoretical Fragment + BRICS/Murcko Substructure Encoder (ZERO GNN!)
        frag_in_dim = 2 + 4 * nf + N_FRAG_FEATS + 64
        self.frag_hash_emb = nn.Embedding(FRAG_HASH_VOCAB, 64, padding_idx=0)
        self.frag_in = nn.Sequential(nn.Linear(frag_in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.sub_emb = nn.Embedding(SUBSTRUCT_VOCAB, 128, padding_idx=0)
        self.sub_proj = nn.Linear(128, d)
        self.mol_phys_proj = nn.Sequential(nn.Linear(N_MOL_PHYS, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.frag_type_emb = nn.Embedding(3, d)  # 0=frag, 1=BRICS/Murcko sub, 2=mol_phys
        self.frag_blocks = nn.ModuleList(
            [_FSSDPAEncoderBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout) for _ in range(self.cfg.n_frag_layers)]
        )
        self.frag_norm = nn.LayerNorm(d)

        # 3. Direct |mz_obs - mz_frag| < 15 ppm Gaussian Mass-Match Cross-Attention
        # 8 physics channels: [g5, g15, g35, hit15, g15_nl, bde_ease, ce_bde_align, dh_penalty]
        self.mass_match_bias_proj = nn.Linear(8, self.cfg.n_heads)
        nn.init.normal_(self.mass_match_bias_proj.weight, mean=0.0, std=0.15)
        nn.init.zeros_(self.mass_match_bias_proj.bias)
        self.cross_blocks = nn.ModuleList(
            [_FSSDPACrossBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout) for _ in range(self.cfg.n_cross_layers)]
        )
        self.cross_norm = nn.LayerNorm(d)
        self.per_peak_head = nn.Sequential(nn.Linear(2 * d + 5, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.log_comp_tau = nn.Parameter(torch.tensor(math.log(self.cfg.comp_tau_init), dtype=torch.float32))

        # 4. Dual Competitive Attribution + Listwise Candidate Set-Attention (2L x 256d x 8H)
        self.comp_neural_proj = nn.Sequential(nn.Linear(6, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 48))
        self.comp_phys_proj = nn.Sequential(nn.Linear(6, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 32))

        # Symbolic physics summary: 12 features (8 peak-explained + 4 unmatched-labile)
        cand_in_dim = 2 * d + 2 * d + 24 + N_MOL_PHYS + 48 + 32 + 2
        self.cand_in_proj = nn.Sequential(nn.Linear(cand_in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.list_blocks = nn.ModuleList(
            [_FSSDPAEncoderBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout) for _ in range(self.cfg.n_list_layers)]
        )
        self.list_norm = nn.LayerNorm(d)
        self.list_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.skip_match_w = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.skip_phys_w = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def encode_peaks(
        self,
        pk_mz: torch.Tensor,      # [B, M] float32 Da
        pk_nl: torch.Tensor,      # [B, M] float32 Da
        pk_feat: torch.Tensor,    # [B, M, 7]
        pk_add: torch.Tensor,     # [B, M] long
        pk_inst: torch.Tensor,    # [B, M] long
        pk_valid: torch.Tensor,   # [B, M] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(pk_ctx [B, M, D], pk_w [B, M] fp32)`."""
        with torch.amp.autocast(device_type=pk_mz.device.type, enabled=False):
            mz_k = (pk_mz.float() / 1000.0).unsqueeze(-1)
            nl_k = (pk_nl.float() / 1000.0).unsqueeze(-1)
            am = mz_k * self.fourier_freq.view(1, 1, -1)
            an = nl_k * self.fourier_freq.view(1, 1, -1)
            raw_f = torch.cat([mz_k, nl_k, torch.sin(am), torch.cos(am), torch.sin(an), torch.cos(an), pk_feat.float()], dim=-1)

            dmz = torch.abs(pk_mz.float()[:, :, None] - pk_mz.float()[:, None, :])
            diff = dmz.unsqueeze(-1) - self.nl_centers.view(1, 1, 1, -1)
            rbf = torch.exp(-0.5 * (diff / 0.025).clamp(-10.0, 10.0) ** 2)
            ang = dmz.unsqueeze(-1) * self.nl_freq.view(1, 1, 1, -1)
            pair_f = torch.cat([rbf, torch.sin(ang), torch.cos(ang), (dmz / 500.0).clamp(0.0, 4.0).unsqueeze(-1)], dim=-1)
            nl_bias = _linear_fp32(self.nl_pair_proj, pair_f).permute(0, 3, 1, 2).contiguous()

        dt = self.pk_in[0].weight.dtype
        x = self.pk_in(raw_f.to(dtype=dt)) + self.adduct_emb(pk_add) + self.inst_emb(pk_inst)
        for blk in self.peak_blocks:
            x = blk(x, pk_valid, attn_bias=nl_bias)
        x = self.peak_norm(x)

        with torch.amp.autocast(device_type=pk_mz.device.type, enabled=False):
            imp = _linear_fp32(self.peak_imp_head, x).squeeze(-1) + 1.5 * pk_feat[:, :, 0].float()
            imp = imp.masked_fill(~pk_valid, -1e4)
            any_p = pk_valid.any(dim=-1, keepdim=True)
            pk_w = torch.softmax(torch.where(any_p, imp, torch.zeros_like(imp)), dim=-1) * pk_valid.float()
            pk_w = pk_w / pk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return x, pk_w

    def encode_candidates(
        self,
        frag_batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode unique candidates' theoretical fragments + BRICS/Murcko substructures (ZERO GNN!).

        Returns `(kv_tok [G, F+S+1, D], kv_valid [G, F+S+1], sub_pool [G, D] fp32)`.
        """
        f_mass = frag_batch["frag_mass"]
        f_nl = frag_batch["frag_nl"]
        f_feat = frag_batch["frag_feat"]
        f_hash = frag_batch["frag_hash"]
        f_valid = frag_batch["frag_valid"]
        sub_ids = frag_batch["sub_ids"]
        sub_valid = frag_batch["sub_valid"]
        mol_phys = frag_batch["mol_phys"]
        g_n = f_mass.shape[0]
        d = self.cfg.d_model

        with torch.amp.autocast(device_type=f_mass.device.type, enabled=False):
            mk = (f_mass.float() / 1000.0).unsqueeze(-1)
            nk = (f_nl.float() / 1000.0).unsqueeze(-1)
            am = mk * self.fourier_freq.view(1, 1, -1)
            an = nk * self.fourier_freq.view(1, 1, -1)
            f_cont = torch.cat([mk, nk, torch.sin(am), torch.cos(am), torch.sin(an), torch.cos(an), f_feat.float()], dim=-1)

        dt = self.frag_in[0].weight.dtype
        fh_e = self.frag_hash_emb(f_hash.clamp(0, FRAG_HASH_VOCAB - 1))
        t_frag = self.frag_in(torch.cat([f_cont.to(dtype=dt), fh_e], dim=-1)) + self.frag_type_emb.weight[0].view(1, 1, d)
        t_sub = self.sub_proj(self.sub_emb(sub_ids.clamp(0, SUBSTRUCT_VOCAB - 1))) + self.frag_type_emb.weight[1].view(1, 1, d)
        t_phys = self.mol_phys_proj(mol_phys.to(dtype=dt)).unsqueeze(1) + self.frag_type_emb.weight[2].view(1, 1, d)

        seq = torch.cat([t_frag, t_sub, t_phys], dim=1)  # [G, F+S+1, D]
        valid = torch.cat(
            [f_valid, sub_valid, torch.ones((g_n, 1), device=f_mass.device, dtype=torch.bool)],
            dim=1,
        )
        for blk in self.frag_blocks:
            seq = blk(seq, valid, attn_bias=None)
        seq = self.frag_norm(seq)

        # Pool substructure + mol_phys summary tokens
        n_f = f_mass.shape[1]
        sub_part = seq[:, n_f:, :]
        sub_v = valid[:, n_f:].float()
        sub_pool = (sub_part.float() * sub_v.unsqueeze(-1)).sum(dim=1) / sub_v.sum(dim=1, keepdim=True).clamp(min=1.0)
        return seq, valid, sub_pool

    def score_listwise_from_encoded(
        self,
        pk_ctx: torch.Tensor,         # [B, M, D]
        pk_w: torch.Tensor,           # [B, M] fp32
        pk_mz: torch.Tensor,          # [B, M] fp32
        pk_nl: torch.Tensor,          # [B, M] fp32
        pk_base: torch.Tensor,        # [B, M] fp32
        pk_feat: torch.Tensor,        # [B, M, 7]
        pk_valid: torch.Tensor,       # [B, M] bool
        cand_kv: torch.Tensor,        # [B, K, T, D] where T = F + S + 1
        cand_kv_valid: torch.Tensor,  # [B, K, T] bool
        cand_sub_pool: torch.Tensor,  # [B, K, D] fp32
        cand_f_mass: torch.Tensor,    # [B, K, F] fp32
        cand_f_nl: torch.Tensor,      # [B, K, F] fp32
        cand_f_feat: torch.Tensor,    # [B, K, F, 16] fp32
        cand_f_valid: torch.Tensor,   # [B, K, F] bool
        cand_mol_phys: torch.Tensor,  # [B, K, 20] fp32
        cand_mask: torch.Tensor,      # [B, K] bool
    ) -> dict[str, torch.Tensor]:
        """Exact fp32 `< 15 ppm` Gaussian mass-match cross-attention + listwise isomer comparison."""
        bsz, k_n, t_len, d = cand_kv.shape
        m_len = pk_ctx.shape[1]
        f_len = cand_f_mass.shape[2]
        bk = bsz * k_n
        device = pk_ctx.device

        # 1. DIRECT |mz_obs - mz_frag| < 15 ppm GAUSSIAN MASS-MATCH ENGINE (Strict fp32!)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            mz_q = pk_mz.float().unsqueeze(1).expand(bsz, k_n, m_len).reshape(bk, m_len, 1)
            nl_q = pk_nl.float().unsqueeze(1).expand(bsz, k_n, m_len).reshape(bk, m_len, 1)
            base_q = pk_base.float().unsqueeze(1).expand(bsz, k_n, m_len).reshape(bk, m_len, 1)
            ce_q = pk_feat[:, :, 2].float().unsqueeze(1).expand(bsz, k_n, m_len).reshape(bk, m_len, 1)
            sq_q = pk_feat[:, :, 0].float().unsqueeze(1).expand(bsz, k_n, m_len).reshape(bk, m_len)
            pv_q = pk_valid.unsqueeze(1).expand(bsz, k_n, m_len).reshape(bk, m_len)

            fm = cand_f_mass.float().reshape(bk, 1, f_len)
            fnl = cand_f_nl.float().reshape(bk, 1, f_len)
            fv = cand_f_valid.reshape(bk, 1, f_len)
            ff = cand_f_feat.float().reshape(bk, f_len, N_FRAG_FEATS)
            f_bde = ff[:, :, 0].unsqueeze(1) * 8.0        # [BK, 1, F] BDE in [0, 10]
            f_is1 = ff[:, :, 1].unsqueeze(1)
            f_isrda = ff[:, :, 3].unsqueeze(1)
            f_iscasc = ff[:, :, 4].unsqueeze(1)
            f_lab = ff[:, :, 8].unsqueeze(1)

            # Exact closed-form O(1) evaluation across all 5 H-shifts dh in {-2, -1, 0, +1, +2}!
            # Since H_MASS > 0 and shifts are consecutive integers, round(diff / H_MASS).clamp(-2, 2)
            # is mathematically identical to exhaustive min over {-2, -1, 0, +1, +2} with 5x less traffic!
            raw_diff = mz_q - (fm + base_q)
            best_dh = torch.round(raw_diff * (1.0 / H_MASS)).clamp(-2.0, 2.0)
            best_err_da = torch.abs(raw_diff - best_dh * H_MASS)
            best_abs_dh = torch.abs(best_dh)

            # Exact ppm error (with m/z >= 100 floor so low-mass peaks keep realistic ~1.5 mDa tolerance)
            denom_mz = mz_q.clamp(min=100.0)
            err_ppm = (best_err_da / denom_mz) * 1e6
            # Also neutral-loss exact ppm error (closed-form dh in {-1, 0, +1})
            raw_nl = nl_q - fnl
            nl_dh = torch.round(raw_nl * (1.0 / H_MASS)).clamp(-1.0, 1.0)
            nl_err_ppm = (torch.abs(raw_nl - nl_dh * H_MASS) / nl_q.clamp(min=100.0)) * 1e6

            fv_f = fv.float()
            g5 = torch.exp(-0.5 * (err_ppm / 5.0).clamp(0.0, 15.0) ** 2) * fv_f
            g15 = torch.exp(-0.5 * (err_ppm / 15.0).clamp(0.0, 15.0) ** 2) * fv_f
            g35 = torch.exp(-0.5 * (err_ppm / 35.0).clamp(0.0, 15.0) ** 2) * fv_f
            hit15 = ((err_ppm <= 15.0) & fv).float()
            g15_nl = torch.exp(-0.5 * (nl_err_ppm / 15.0).clamp(0.0, 15.0) ** 2) * fv_f
            bde_ease = (torch.exp(-0.28 * f_bde) * fv_f).expand(bk, m_len, f_len)
            ce_bde_align = g15 * ce_q * (f_bde / 6.0)
            dh_pen = (1.0 - 0.18 * best_abs_dh).clamp(0.4, 1.0) * fv_f

            # Additive per-head cross-attention bias on fragment slots [BK, H, M, T]
            mm_ch = torch.stack([g5, g15, g35, hit15, g15_nl, bde_ease, ce_bde_align, dh_pen], dim=-1)  # [BK, M, F, 8]
            frag_bias = _linear_fp32(self.mass_match_bias_proj, mm_ch).permute(0, 3, 1, 2).contiguous()  # [BK, H, M, F]
            if t_len > f_len:
                full_bias = F.pad(frag_bias, (0, t_len - f_len), value=0.0)
            else:
                full_bias = frag_bias

            # Explicit per-peak symbolic match features [BK, M, 5]
            phys_mat = g15 * bde_ease * dh_pen
            pk_max_g5 = g5.max(dim=-1).values
            pk_max_g15 = g15.max(dim=-1).values
            pk_max_g35 = g35.max(dim=-1).values
            pk_max_nl = g15_nl.max(dim=-1).values
            pk_phys_best = phys_mat.max(dim=-1).values
            pk_sym_5 = torch.stack([pk_max_g5, pk_max_g15, pk_max_g35, pk_max_nl, pk_phys_best], dim=-1)  # [BK, M, 5]

            # Symbolic Candidate-Level Unexplained-Peak & Unmatched-Labile-1-Cut Physics Stats [B, K, 12]
            pv_f = pv_q.float()
            sq_w = (sq_q * pv_f)
            sq_sum = sq_w.sum(dim=-1).clamp(min=1e-6)
            exp_g5 = (pk_max_g5 * sq_w).sum(dim=-1) / sq_sum
            exp_g15 = (pk_max_g15 * sq_w).sum(dim=-1) / sq_sum
            exp_g35 = (pk_max_g35 * sq_w).sum(dim=-1) / sq_sum
            exp_phys = (pk_phys_best * sq_w).sum(dim=-1) / sq_sum
            exp_1cut = ((phys_mat * f_is1).max(dim=-1).values * sq_w).sum(dim=-1) / sq_sum
            exp_rda = ((phys_mat * f_isrda).max(dim=-1).values * sq_w).sum(dim=-1) / sq_sum
            exp_casc = ((phys_mat * f_iscasc).max(dim=-1).values * sq_w).sum(dim=-1) / sq_sum
            exp_nl = (pk_max_nl * sq_w).sum(dim=-1) / sq_sum

            # Unmatched labile 1-cut rate (fragments that SHOULD appear if structure is right!)
            frag_hit_any = (g15 * pv_f.unsqueeze(-1)).max(dim=1).values  # [BK, F]
            easy_1cut = ((f_is1.squeeze(1) > 0.5) & (f_bde.squeeze(1) <= 2.3) & fv.squeeze(1)).float()
            lab_het_1cut = ((f_lab.squeeze(1) > 0.5) & fv.squeeze(1)).float()
            unmatched_easy = ((1.0 - frag_hit_any) * easy_1cut).sum(dim=-1) / easy_1cut.sum(dim=-1).clamp(min=1.0)
            unmatched_lab = ((1.0 - frag_hit_any) * lab_het_1cut).sum(dim=-1) / lab_het_1cut.sum(dim=-1).clamp(min=1.0)
            frag_cov = (frag_hit_any * fv.squeeze(1).float()).sum(dim=-1) / fv.squeeze(1).float().sum(dim=-1).clamp(min=1.0)
            unexp_peak_frac = ((1.0 - pk_max_g15) * pv_f).sum(dim=-1) / pv_f.sum(dim=-1).clamp(min=1.0)

            phys_summary = torch.stack(
                [exp_g5, exp_g15, exp_g35, exp_phys, exp_1cut, exp_rda, exp_casc, exp_nl,
                 unmatched_easy, unmatched_lab, frag_cov, unexp_peak_frac],
                dim=-1,
            ).view(bsz, k_n, 12)
            sym_phys_score = (1.5 * exp_phys + 0.5 * exp_g5 + 0.3 * exp_1cut - 0.3 * unmatched_easy).view(bsz, k_n)

        # 2. Peak-to-Theoretical-Fragment Cross-Attention Transformer (2L x 256d x 8H)
        q_exp = pk_ctx.unsqueeze(1).expand(bsz, k_n, m_len, d).reshape(bk, m_len, d)
        kv_flat = cand_kv.reshape(bk, t_len, d)
        kv_val_flat = cand_kv_valid.reshape(bk, t_len)

        h_cross = q_exp
        for blk in self.cross_blocks:
            h_cross = blk(h_cross, kv_flat, kv_val_flat, attn_bias=full_bias)
        h_cross = self.cross_norm(h_cross)

        pk_pair = torch.cat([q_exp, h_cross, pk_sym_5.to(dtype=q_exp.dtype)], dim=-1)
        per_peak_scores = self.per_peak_head(pk_pair).squeeze(-1).view(bsz, k_n, m_len).float()

        with torch.amp.autocast(device_type=device.type, enabled=False):
            frag_match_score = torch.sum(per_peak_scores * pk_w.unsqueeze(1), dim=-1)  # [B, K]
            cross_cand = torch.sum(
                h_cross.float().view(bsz, k_n, m_len, d) * pk_w.view(bsz, 1, m_len, 1),
                dim=2,
            )  # [B, K, D]

            # 3. Dual (Neural + Symbolic Physics) Per-Peak Competitive Attribution across K isomers
            tau_p = torch.exp(self.log_comp_tau.float()).clamp(0.15, 5.0)
            pk_phys_3d = pk_phys_best.view(bsz, k_n, m_len)

            def _comp_stats(ps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                mps = ps.masked_fill(~cand_mask.unsqueeze(-1), -1e4)
                cprob = torch.softmax(mps / tau_p, dim=1) * cand_mask.float().unsqueeze(-1)
                if k_n > 1:
                    t2v, t2i = torch.topk(mps, k=2, dim=1)
                    ka = torch.arange(k_n, device=device).view(1, k_n, 1)
                    mo = torch.where(t2i[:, 0:1, :] == ka, t2v[:, 1:2, :], t2v[:, 0:1, :])
                    nvk = cand_mask.float().sum(dim=1, keepdim=True).unsqueeze(-1)
                    pm = torch.where(nvk > 1.5, ps - mo, torch.zeros_like(ps))
                else:
                    pm = torch.zeros_like(ps)
                pm = pm.clamp(-10.0, 10.0) * cand_mask.float().unsqueeze(-1)
                wm = pk_w.unsqueeze(1)
                own = torch.sum(cprob * wm, dim=-1)
                mw = torch.sum(pm * wm, dim=-1)
                pos_m = torch.sum(F.relu(pm) * wm, dim=-1)
                neg_m = torch.sum(F.relu(-pm) * wm, dim=-1)
                mx_m = torch.where(
                    pk_valid.any(dim=-1, keepdim=True),
                    pm.masked_fill(~pk_valid.unsqueeze(1), -10.0).max(dim=-1).values,
                    torch.zeros_like(mw),
                )
                mn_m = torch.where(
                    pk_valid.any(dim=-1, keepdim=True),
                    pm.masked_fill(~pk_valid.unsqueeze(1), 10.0).min(dim=-1).values,
                    torch.zeros_like(mw),
                )
                return torch.stack([own, mw, pos_m, neg_m, mx_m, mn_m], dim=-1), mw

            cn_raw, comp_margin_n = _comp_stats(per_peak_scores)
            cp_raw, _ = _comp_stats(pk_phys_3d * 4.0)
            cn_feat = self.comp_neural_proj(cn_raw.to(dtype=self.comp_neural_proj[0].weight.dtype)).float()
            cp_feat = self.comp_phys_proj(cp_raw.to(dtype=self.comp_phys_proj[0].weight.dtype)).float()

            # Group-mean isomer difference features (masked strictly by cand_mask)
            cm_f = cand_mask.float().unsqueeze(-1)
            cm_cnt = cm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            cross_mean = torch.sum(cross_cand * cm_f, dim=1, keepdim=True) / cm_cnt
            sub_mean = torch.sum(cand_sub_pool.float() * cm_f, dim=1, keepdim=True) / cm_cnt
            phys_mean = torch.sum(phys_summary * cm_f, dim=1, keepdim=True) / cm_cnt

            cand_in = torch.cat(
                [
                    cross_cand,
                    cross_cand - cross_mean,
                    cand_sub_pool.float(),
                    cand_sub_pool.float() - sub_mean,
                    phys_summary,
                    phys_summary - phys_mean,
                    cand_mol_phys.float(),
                    cn_feat,
                    cp_feat,
                    frag_match_score.unsqueeze(-1),
                    sym_phys_score.unsqueeze(-1),
                ],
                dim=-1,
            )

        # 4. Permutation-Equivariant Listwise Set-Attention across K isomers
        h_list = self.cand_in_proj(cand_in.to(dtype=pk_ctx.dtype))
        for blk in self.list_blocks:
            h_list = blk(h_list, cand_mask, attn_bias=None)
        h_list = self.list_norm(h_list)
        delta_list = self.list_head(h_list).squeeze(-1).float()

        list_scores = delta_list + self.skip_match_w.float() * frag_match_score + self.skip_phys_w.float() * sym_phys_score
        return {
            "list_scores": list_scores,
            "frag_match_score": frag_match_score,
            "sym_phys_score": sym_phys_score,
            "comp_margin": comp_margin_n,
        }

    def forward(
        self,
        pk_mz: torch.Tensor,
        pk_nl: torch.Tensor,
        pk_base: torch.Tensor,
        pk_feat: torch.Tensor,
        pk_add: torch.Tensor,
        pk_inst: torch.Tensor,
        pk_valid: torch.Tensor,
        unique_frags: dict[str, torch.Tensor],
        cand_u_idx: torch.Tensor,   # [B, K] long
        cand_mask: torch.Tensor,    # [B, K] bool
    ) -> dict[str, torch.Tensor]:
        pk_ctx, pk_w = self.encode_peaks(pk_mz, pk_nl, pk_feat, pk_add, pk_inst, pk_valid)
        u_kv, u_kv_val, u_sub_pool = self.encode_candidates(unique_frags)

        bsz, k_n = cand_u_idx.shape
        fi = cand_u_idx.clamp(0, u_kv.shape[0] - 1).reshape(-1)
        t_len, d = u_kv.shape[1], u_kv.shape[2]
        f_len = unique_frags["frag_mass"].shape[1]

        return self.score_listwise_from_encoded(
            pk_ctx, pk_w, pk_mz, pk_nl, pk_base, pk_feat, pk_valid,
            u_kv[fi].view(bsz, k_n, t_len, d),
            u_kv_val[fi].view(bsz, k_n, t_len),
            u_sub_pool[fi].view(bsz, k_n, d),
            unique_frags["frag_mass"][fi].view(bsz, k_n, f_len),
            unique_frags["frag_nl"][fi].view(bsz, k_n, f_len),
            unique_frags["frag_feat"][fi].view(bsz, k_n, f_len, N_FRAG_FEATS),
            unique_frags["frag_valid"][fi].view(bsz, k_n, f_len),
            unique_frags["mol_phys"][fi].view(bsz, k_n, N_MOL_PHYS),
            cand_mask,
        )


def compute_fragsubstruct_loss(
    out: dict[str, torch.Tensor],
    target_idx: torch.Tensor,
    cand_mask: torch.Tensor,
    *,
    w_listnet: float = 1.0,
    w_margin: float = 0.5,
    margin: float = 0.5,
    w_softrank: float = 0.4,
    w_aux: float = 0.30,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Strict fp32 ListNet + Pairwise/Hardest-Neg Margin + Soft-Rank + Aux Fragment-Match CE."""
    list_s = out["list_scores"].float()
    fm_s = out["frag_match_score"].float()
    bsz = list_s.shape[0]
    row = torch.arange(bsz, device=list_s.device)

    l_list = F.cross_entropy(list_s.masked_fill(~cand_mask, -1e4), target_idx)
    s_pos = list_s[row, target_idx]
    neg_mask = cand_mask.clone()
    neg_mask[row, target_idx] = False
    has_neg = neg_mask.any(dim=-1)

    pair_h = (F.relu(margin - (s_pos.unsqueeze(1) - list_s)) * neg_mask.float()).sum(dim=-1) / neg_mask.float().sum(dim=-1).clamp(min=1.0)
    hard_h = F.relu(margin - (s_pos - list_s.masked_fill(~neg_mask, -1e4).max(dim=-1).values))
    l_margin = torch.where(has_neg, 0.5 * pair_h + 0.5 * hard_h, torch.zeros_like(s_pos)).mean()

    sr = torch.sigmoid((list_s - s_pos.unsqueeze(1)) / 0.25) * neg_mask.float()
    l_sr = torch.where(has_neg, torch.log1p(sr.sum(dim=-1)), torch.zeros_like(s_pos)).mean()
    l_aux = F.cross_entropy(fm_s.masked_fill(~cand_mask, -1e4), target_idx)

    tot = w_listnet * l_list + w_margin * l_margin + w_softrank * l_sr + w_aux * l_aux
    return tot, {
        "loss": float(tot.detach().item()),
        "l_list": float(l_list.detach().item()),
        "l_margin": float(l_margin.detach().item()),
        "l_sr": float(l_sr.detach().item()),
        "l_aux": float(l_aux.detach().item()),
    }


# ===========================================================================
# 5. Compact FP16 Checkpoint I/O & Fast T4-Safe Batched Inference API
# ===========================================================================
def save_fragsubstruct_fp16_ckpt(
    model: FragSubstructCrossEncoder,
    path: str | Path,
    *,
    fold: int,
    step: int,
    metrics: dict[str, Any] | None = None,
) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sd_fp16 = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point() and not any(buf in k for buf in _FP32_EXACT_BUFFERS):
            sd_fp16[k] = t.half()
        else:
            sd_fp16[k] = t.float() if t.is_floating_point() else t
    tmp = out_p.with_suffix(".tmp.pt")
    torch.save(
        {
            "arch": "FragSubstructCrossEnc-411k",
            "license": "MIT",
            "fold": int(fold),
            "step": int(step),
            "config": asdict(model.cfg),
            "state_dict": sd_fp16,
            "metrics": metrics or {},
        },
        tmp,
    )
    tmp.replace(out_p)
    return out_p


def load_fragsubstruct_crossenc_models(
    ckpt_paths: Sequence[str | Path],
    *,
    device: str | torch.device = "cuda",
    use_fp16: bool = True,
) -> list[FragSubstructCrossEncoder]:
    dev = torch.device(device if (torch.cuda.is_available() or str(device) == "cpu") else "cpu")
    models: list[FragSubstructCrossEncoder] = []
    for p in ckpt_paths:
        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        cfg = FragSubstructCrossEncConfig(**raw["config"])
        m = FragSubstructCrossEncoder(cfg)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in raw["state_dict"].items()}, strict=True)
        m.eval().to(dev)
        if use_fp16 and dev.type == "cuda":
            m.half()
            for name, buf in m.named_buffers():
                if any(b in name for b in _FP32_EXACT_BUFFERS):
                    buf.data = buf.data.float()
        models.append(m)
    return models


@torch.no_grad()
def score_fragsubstruct_crossenc_batch(
    models: Sequence[FragSubstructCrossEncoder],
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    *,
    max_cands: int = 40,
    mol_batch_size: int = 8,
    cand_chunk_size: int = 256,
    dual_view: bool = True,
    amp_dtype: torch.dtype | None = None,
    frag_cache: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Score `(mol_specs, mol_cand_smis)` with `< 500 MB` VRAM & `0.00e+00` candidate-order invariance."""
    n_mols = len(mol_specs)
    out_list = [np.zeros(len(cs), dtype=np.float32) for cs in mol_cand_smis]
    out_fm = [np.zeros(len(cs), dtype=np.float32) for cs in mol_cand_smis]
    out_sym = [np.zeros(len(cs), dtype=np.float32) for cs in mol_cand_smis]
    out_cm = [np.zeros(len(cs), dtype=np.float32) for cs in mol_cand_smis]
    if n_mols == 0 or not models:
        return {"list_score": out_list, "frag_match": out_fm, "sym_phys": out_sym, "comp_margin": out_cm}

    cfg = models[0].cfg
    device = next(models[0].parameters()).device
    if amp_dtype is None:
        if device.type == "cuda":
            amp_dtype = torch.float16 if next(models[0].parameters()).dtype == torch.float16 else torch.bfloat16
        else:
            amp_dtype = torch.float32

    cache = frag_cache if frag_cache is not None else {}
    uniq_smis = sorted({str(s or "") for cs in mol_cand_smis for s in cs[:max_cands]})
    smi_to_uid = {s: i for i, s in enumerate(uniq_smis)}
    for s in uniq_smis:
        if s not in cache:
            cache[s] = smiles_to_fragsubstruct(s, max_frags=cfg.max_frags, max_subs=cfg.max_subs)

    n_u = len(uniq_smis)
    all_fb_np = collate_fragsubstruct_batch([cache[s] for s in uniq_smis])
    views = (False, True) if dual_view else (False,)
    vw = 1.0 / float(len(views) * len(models))
    t_len = cfg.max_frags + cfg.max_subs + 1
    store_dt = amp_dtype if device.type == "cuda" else torch.float32
    # Keep encoded unique candidates GPU-resident when compact (< 128 MB) to eliminate PCIe round-trips!
    keep_on_gpu = (device.type == "cuda") and (n_u * t_len * cfg.d_model * 2 < 128_000_000)
    store_dev = device if keep_on_gpu else torch.device("cpu")

    u_fmass = torch.from_numpy(all_fb_np["frag_mass"]).to(store_dev)
    u_fnl = torch.from_numpy(all_fb_np["frag_nl"]).to(store_dev)
    u_ffeat = torch.from_numpy(all_fb_np["frag_feat"]).to(store_dev)
    u_fval = torch.from_numpy(all_fb_np["frag_valid"]).to(store_dev)
    u_mphys = torch.from_numpy(all_fb_np["mol_phys"]).to(store_dev)

    # Pre-build view spectrum tensors once across models (fast CPU pass)
    view_spec_batches = [
        [
            prepare_mol_peaks_batch_fs(
                mol_specs[b0 : min(n_mols, b0 + mol_batch_size)],
                max_peaks_total=cfg.max_peaks_total, max_specs=cfg.max_specs, drop_inst_ce=drop_ic,
            )
            for b0 in range(0, n_mols, mol_batch_size)
        ]
        for drop_ic in views
    ]

    for m in models:
        m.eval()
        u_kv_all = torch.zeros((n_u, t_len, cfg.d_model), dtype=store_dt, device=store_dev)
        u_kvv_all = torch.zeros((n_u, t_len), dtype=torch.bool, device=store_dev)
        u_sub_all = torch.zeros((n_u, cfg.d_model), dtype=torch.float32, device=store_dev)

        for c0 in range(0, n_u, cand_chunk_size):
            c1 = min(n_u, c0 + cand_chunk_size)
            fb_g = {k: torch.from_numpy(v[c0:c1]).to(device, non_blocking=True) for k, v in all_fb_np.items()}
            ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
            with ctx:
                kv, kvv, sp = m.encode_candidates(fb_g)
            u_kv_all[c0:c1] = kv.to(dtype=store_dt, device=store_dev)
            u_kvv_all[c0:c1] = kvv.to(device=store_dev)
            u_sub_all[c0:c1] = sp.float().to(device=store_dev)

        for bi_idx, b0 in enumerate(range(0, n_mols, mol_batch_size)):
            b1 = min(n_mols, b0 + mol_batch_size)
            cn = b1 - b0
            k_max_b = max(1, max(min(len(mol_cand_smis[i]), max_cands) for i in range(b0, b1)))
            cand_uids = np.zeros((cn, k_max_b), dtype=np.int64)
            cand_mask_np = np.zeros((cn, k_max_b), dtype=np.bool_)
            smaps: list[list[tuple[int, int]]] = []
            for li, mi in enumerate(range(b0, b1)):
                cs = mol_cand_smis[mi][:max_cands]
                pairs = sorted((smi_to_uid[str(s or "")], oi) for oi, s in enumerate(cs))
                sm = []
                for slot, (uid, oi) in enumerate(pairs):
                    cand_uids[li, slot] = uid
                    cand_mask_np[li, slot] = True
                    sm.append((oi, slot))
                smaps.append(sm)

            fu = torch.from_numpy(cand_uids.reshape(-1)).to(store_dev)
            c_kv = u_kv_all[fu].view(cn, k_max_b, t_len, cfg.d_model).to(device, non_blocking=True)
            c_kvv = u_kvv_all[fu].view(cn, k_max_b, t_len).to(device, non_blocking=True)
            c_sub = u_sub_all[fu].view(cn, k_max_b, cfg.d_model).to(device, non_blocking=True)
            c_fm = u_fmass[fu].view(cn, k_max_b, cfg.max_frags).to(device, non_blocking=True)
            c_fnl = u_fnl[fu].view(cn, k_max_b, cfg.max_frags).to(device, non_blocking=True)
            c_ff = u_ffeat[fu].view(cn, k_max_b, cfg.max_frags, N_FRAG_FEATS).to(device, non_blocking=True)
            c_fv = u_fval[fu].view(cn, k_max_b, cfg.max_frags).to(device, non_blocking=True)
            c_mp = u_mphys[fu].view(cn, k_max_b, N_MOL_PHYS).to(device, non_blocking=True)
            c_mask = torch.from_numpy(cand_mask_np).to(device, non_blocking=True)

            for v_i in range(len(views)):
                pk_g = {k: v.to(device, non_blocking=True) for k, v in view_spec_batches[v_i][bi_idx].items()}
                ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
                with ctx:
                    pk_ctx, pk_w = m.encode_peaks(
                        pk_g["pk_mz"], pk_g["pk_nl"], pk_g["pk_feat"],
                        pk_g["pk_add"], pk_g["pk_inst"], pk_g["pk_valid"],
                    )
                    res = m.score_listwise_from_encoded(
                        pk_ctx, pk_w, pk_g["pk_mz"], pk_g["pk_nl"], pk_g["pk_base"], pk_g["pk_feat"], pk_g["pk_valid"],
                        c_kv, c_kvv, c_sub, c_fm, c_fnl, c_ff, c_fv, c_mp, c_mask,
                    )

                ls = res["list_scores"].float().cpu().numpy()
                fm = res["frag_match_score"].float().cpu().numpy()
                sy = res["sym_phys_score"].float().cpu().numpy()
                cm = res["comp_margin"].float().cpu().numpy()
                for li, mi in enumerate(range(b0, b1)):
                    for oi, slot in smaps[li]:
                        out_list[mi][oi] += vw * ls[li, slot]
                        out_fm[mi][oi] += vw * fm[li, slot]
                        out_sym[mi][oi] += vw * sy[li, slot]
                        out_cm[mi][oi] += vw * cm[li, slot]

    return {"list_score": out_list, "frag_match": out_fm, "sym_phys": out_sym, "comp_margin": out_cm}
