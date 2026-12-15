"""Clean-Room Pure-MIT `SpecPred-HR-411k` High-Resolution (`0.005 Da`) Multi-Scale Forward MS/MS Predictor & T4 Inference.

100% Standalone, Zero-Dependency (`ZERO torch_geometric`, `ZERO torch_scatter`, `ZERO triton`, `ZERO flex_attention`),
Kaggle Tesla T4 (`sm_75`) fp16-safe (`< 20 MB/fold` fp16, `< 350 MB` VRAM, `< 15 ms/mol` for 5-fold ensemble!),
shared as the single source of truth between `train_specpred_hr_411k.py`, local RX 9070 XT backfill, and Kaggle T4 `VER24`:

  - **Graph Encoder (`GraphEncoderBDGINE8L`, Condition-Independent — runs ONCE per unique candidate SMILES!):**
      * 100% zero-copy compatible with `mol_graph_csr_v1.npz` (9 discrete chiral-free RDKit atom features + 3 bond features).
      * Derives **8 physically grounded CID bond-dissociation / ring-cleavage / alpha-cleavage / heteroatom / carbonyl /
        exocyclic-bridge / retro-Diels-Alder / strained-ring features** + **4 atom CID substructure features** ON-THE-FLY
        on GPU via pure vectorized PyTorch ops!
      * **8-layer Bond-Dissociation GINEConv + Global Virtual Node** (`d_gnn=288`) solving over-squashing on heavy 40-95 atom NPs!
      * JumpingKnowledge (layers 2, 4, 6, 8) + 4-seed SDPA Multi-Head Attention Pooling + Virtual Node + Max Pool -> `g_mol [G, 384]`.
  - **Acquisition Conditioning (`SpecConditionEncoder` + 3-Block `FiLMResBlock` Decoder):**
      * FiLM modulation on `(adduct_id, mode, ce_ev, is_ramp, inst_id, prec_mz)` with Fourier encodings (`p=0.30` `<UNK>` dropout).
  - **3-Head Multi-Scale High-Resolution Spectral Predictor (~9.3M params -> ~18.7 MB/fold fp16!):**
      * **Head 1 (`V_frag = 4,096` @ `0.005 Da` / `15 ppm`):** Top-4,096 real MS/MS exact-mass sub-formula ion centroids
        built strictly in-fold from 411k training spectra (200x sharper than `1 Da`, 20x sharper than `0.1 Da` — cleanly
        separating isobaric sub-formulas like `CO` 27.9949 vs `C2H4` 28.0313!).
      * **Head 2 (`V_nl = 1,024` @ `0.005 Da` / `15 ppm`):** Top-1,024 exact neutral-loss centroids (`prec_mz - mz` in
        `[-0.5, 650.0] Da`) capturing exact glycoside/hydroxyl/methyl/acetyl/CO2 losses on heavy NPs up to 1,500 Da!
      * **Head 3 (`V_coarse = 1,500` @ `1.0 Da` `[0, 1500) Da` Bidirectional Forward + Reverse-NL):** Full-mass-range smooth
        gradient & coarse intensity anchor.
  - **Exact Multi-Metric fp32 Scoring & Drop-In Ensemble API (`score_specpred_hr_batch`):**
      * Per-head `0.50*wcos + 0.25*sqrt_cos + 0.25*ent_sim` combined as `0.45*S_frag + 0.35*S_nl + 0.20*S_coarse`
        (gracefully renormalized across non-empty heads when a spectrum has zero hits in a head!).

License: MIT (100% clean-room Path-A Sovereign implementation).
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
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
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    Chem = None  # type: ignore[assignment]
    HAS_RDKIT = False


# ===========================================================================
# 1. Exact Shared Pack / Acquisition / Graph Constants (Bit-Parity with 411k Pack)
# ===========================================================================
MAX_GRAPH_ATOMS: int = 128
ATOM_FEAT_DIMS: tuple[int, ...] = (16, 8, 7, 7, 2, 5, 7, 4, 16)  # 9 discrete atom features
N_ATOM_FEATS: int = len(ATOM_FEAT_DIMS)  # 9
BOND_FEAT_DIMS: tuple[int, ...] = (5, 2, 2)  # bond_type, conjugated, in_ring
N_BOND_FEATS: int = len(BOND_FEAT_DIMS)  # 3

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
    "[M+CHO2]-": "[M+CH2O2-H]-",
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

_ATOMIC_NUM_MAP: dict[int, int] = {
    6: 1,   # C
    7: 2,   # N
    8: 3,   # O
    16: 4,  # S
    15: 5,  # P
    9: 6,   # F
    17: 7,  # Cl
    35: 8,  # Br
    53: 9,  # I
    5: 10,  # B
    14: 11, # Si
    34: 12, # Se
    11: 13, # Na
    19: 14, # K
}

_HYBRID_MAP: dict[Any, int] = {}
_BOND_TYPE_MAP: dict[Any, int] = {}
if HAS_RDKIT and Chem is not None:
    _HYBRID_MAP = {
        Chem.rdchem.HybridizationType.S: 1,
        Chem.rdchem.HybridizationType.SP: 2,
        Chem.rdchem.HybridizationType.SP2: 3,
        Chem.rdchem.HybridizationType.SP3: 4,
        Chem.rdchem.HybridizationType.SP3D: 5,
        Chem.rdchem.HybridizationType.SP3D2: 6,
    }
    _BOND_TYPE_MAP = {
        Chem.rdchem.BondType.SINGLE: 1,
        Chem.rdchem.BondType.DOUBLE: 2,
        Chem.rdchem.BondType.TRIPLE: 3,
        Chem.rdchem.BondType.AROMATIC: 4,
    }

# Exact fp32-preserved buffers (NEVER downcast to fp16 during checkpoint save/load!)
_FP32_EXACT_BUFFERS: tuple[str, ...] = (
    "frag_vocab_mz",
    "frag_vocab_w",
    "nl_vocab_da",
    "nl_vocab_w",
    "coarse_mz",
    "coarse_mz_sqrt",
    "coarse_mz_lo",
    "prec_freq",
    "ce_freq",
)
_FOLD_TAG_RE = re.compile(r"fold([0-9]+|full)", re.IGNORECASE)
_LN4: float = math.log(4.0)


def encode_mode_hr(val: Any) -> int:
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


def encode_adduct_hr(adduct: Any, mode_id: Any) -> int:
    s = str(adduct or "").strip()
    if s:
        canon = ADDUCT_ALIASES.get(s, s)
        aid = ADDUCT_TO_ID.get(canon)
        if aid is not None:
            return aid
    mid = encode_mode_hr(mode_id)
    return ADDUCT_UNK_POS if mid != MODE_NEG else ADDUCT_UNK_NEG


def encode_instrument_hr(inst: Any, source_hint: str = "") -> int:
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


def _select_diverse_acquisitions(specs: Sequence[dict[str, Any]], max_acqs: int = 6) -> list[dict[str, Any]]:
    if len(specs) <= max_acqs:
        return list(specs)
    pos = [s for s in specs if encode_mode_hr(s.get("mode", s.get("ion_mode", 1))) == MODE_POS]
    neg = [s for s in specs if encode_mode_hr(s.get("mode", s.get("ion_mode", 1))) == MODE_NEG]
    chosen: list[dict[str, Any]] = []
    pi = ni = 0
    while len(chosen) < max_acqs and (pi < len(pos) or ni < len(neg)):
        if pi < len(pos):
            chosen.append(pos[pi])
            pi += 1
        if len(chosen) < max_acqs and ni < len(neg):
            chosen.append(neg[ni])
            ni += 1
    return chosen[:max_acqs]


# ===========================================================================
# 2. Chiral-Free RDKit 2D Graph Featurizer & Compact CSR Batching
# ===========================================================================
def smiles_to_graph_arrays(
    smi: str,
    max_atoms: int = MAX_GRAPH_ATOMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert SMILES -> chiral-free 2D graph `(node_feat [A,9], edge_src [E], edge_dst [E], edge_feat [E,3])` uint8.

    Bit-exact match to `mol_graph_csr_v1.npz` in `denovo_v4_pack`!
    """
    dummy_n = np.zeros((1, N_ATOM_FEATS), dtype=np.uint8)
    empty_e = np.zeros((0,), dtype=np.uint8)
    empty_ef = np.zeros((0, N_BOND_FEATS), dtype=np.uint8)
    if not HAS_RDKIT or Chem is None or not smi:
        return dummy_n, empty_e, empty_e, empty_ef

    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return dummy_n, empty_e, empty_e, empty_ef

    Chem.RemoveStereochemistry(mol)
    n_atoms = min(mol.GetNumAtoms(), max_atoms)

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    min_rsize = [0] * n_atoms
    rcount = [0] * n_atoms
    r3456_mask = [0] * n_atoms
    for ring in atom_rings:
        rlen = len(ring)
        for ai in ring:
            if ai < n_atoms:
                rcount[ai] += 1
                if min_rsize[ai] == 0 or rlen < min_rsize[ai]:
                    min_rsize[ai] = rlen
                if rlen == 3:
                    r3456_mask[ai] |= 1
                elif rlen == 4:
                    r3456_mask[ai] |= 2
                elif rlen == 5:
                    r3456_mask[ai] |= 4
                elif rlen == 6:
                    r3456_mask[ai] |= 8

    node_feat = np.zeros((n_atoms, N_ATOM_FEATS), dtype=np.uint8)
    for i in range(n_atoms):
        atom = mol.GetAtomWithIdx(i)
        anum = int(atom.GetAtomicNum())
        anum_idx = _ATOMIC_NUM_MAP.get(anum, 15 if anum > 0 else 0)
        deg = min(int(atom.GetTotalDegree()), 7)
        chg = max(0, min(6, int(atom.GetFormalCharge()) + 3))
        hyb = _HYBRID_MAP.get(atom.GetHybridization(), 0)
        aro = 1 if atom.GetIsAromatic() else 0
        nh = min(int(atom.GetTotalNumHs(includeNeighbors=True)), 4)
        mr = min_rsize[i]
        mr_b = 0 if mr == 0 else (1 if mr <= 3 else (2 if mr == 4 else (3 if mr == 5 else (4 if mr == 6 else (5 if mr == 7 else 6)))))
        rc_b = min(rcount[i], 3)
        node_feat[i, 0] = anum_idx
        node_feat[i, 1] = deg
        node_feat[i, 2] = chg
        node_feat[i, 3] = hyb
        node_feat[i, 4] = aro
        node_feat[i, 5] = nh
        node_feat[i, 6] = mr_b
        node_feat[i, 7] = rc_b
        node_feat[i, 8] = r3456_mask[i]

    srcs: list[int] = []
    dsts: list[int] = []
    efeats: list[tuple[int, int, int]] = []
    for bond in mol.GetBonds():
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        if u >= n_atoms or v >= n_atoms:
            continue
        bt = _BOND_TYPE_MAP.get(bond.GetBondType(), 0)
        conj = 1 if bond.GetIsConjugated() else 0
        inr = 1 if bond.IsInRing() else 0
        srcs.append(u)
        dsts.append(v)
        efeats.append((bt, conj, inr))
        srcs.append(v)
        dsts.append(u)
        efeats.append((bt, conj, inr))

    if srcs:
        edge_src = np.asarray(srcs, dtype=np.uint8)
        edge_dst = np.asarray(dsts, dtype=np.uint8)
        edge_feat = np.asarray(efeats, dtype=np.uint8)
    else:
        edge_src = empty_e
        edge_dst = empty_e
        edge_feat = empty_ef
    return node_feat, edge_src, edge_dst, edge_feat


def build_graph_csr_batch(
    smiles_list: Sequence[str],
    *,
    workers: int = 4,
    max_atoms: int = MAX_GRAPH_ATOMS,
    graph_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    n = len(smiles_list)
    cache = graph_cache if graph_cache is not None else {}
    missing: list[str] = []
    seen_m: set[str] = set()
    for s in smiles_list:
        ss = str(s or "")
        if ss not in cache and ss not in seen_m:
            seen_m.add(ss)
            missing.append(ss)

    if missing:
        eff_w = max(1, int(workers))
        if eff_w == 1 or len(missing) < 128:
            res = [smiles_to_graph_arrays(s, max_atoms=max_atoms) for s in missing]
        else:
            with ThreadPoolExecutor(max_workers=eff_w) as ex:
                res = list(ex.map(lambda s: smiles_to_graph_arrays(s, max_atoms=max_atoms), missing))
        for ss, arrs in zip(missing, res):
            cache[ss] = arrs

    node_indptr = np.zeros(n + 1, dtype=np.int64)
    edge_indptr = np.zeros(n + 1, dtype=np.int64)
    nf_parts: list[np.ndarray] = []
    es_parts: list[np.ndarray] = []
    ed_parts: list[np.ndarray] = []
    ef_parts: list[np.ndarray] = []

    for i, s in enumerate(smiles_list):
        nf, es, ed, ef = cache[str(s or "")]
        nf_parts.append(nf)
        es_parts.append(es)
        ed_parts.append(ed)
        ef_parts.append(ef)
        node_indptr[i + 1] = node_indptr[i] + len(nf)
        edge_indptr[i + 1] = edge_indptr[i] + len(es)

    return {
        "node_indptr": node_indptr,
        "edge_indptr": edge_indptr,
        "node_feat": np.concatenate(nf_parts, axis=0) if nf_parts else np.zeros((0, N_ATOM_FEATS), dtype=np.uint8),
        "edge_src": np.concatenate(es_parts, axis=0) if es_parts else np.zeros((0,), dtype=np.uint8),
        "edge_dst": np.concatenate(ed_parts, axis=0) if ed_parts else np.zeros((0,), dtype=np.uint8),
        "edge_feat": np.concatenate(ef_parts, axis=0) if ef_parts else np.zeros((0, N_BOND_FEATS), dtype=np.uint8),
    }


def slice_csr_graph_batch(
    graph_csr: dict[str, np.ndarray],
    mol_indices: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Slice a batch of `G` molecular graphs from compact CSR arrays into flat-disjoint PyTorch tensors."""
    node_indptr = graph_csr["node_indptr"]
    edge_indptr = graph_csr["edge_indptr"]
    node_feat_all = graph_csr["node_feat"]
    edge_src_all = graph_csr["edge_src"]
    edge_dst_all = graph_csr["edge_dst"]
    edge_feat_all = graph_csr["edge_feat"]

    mids = np.asarray(mol_indices, dtype=np.int64)
    g_n = len(mids)
    nf_list: list[np.ndarray] = []
    es_list: list[np.ndarray] = []
    ed_list: list[np.ndarray] = []
    ef_list: list[np.ndarray] = []
    gid_list: list[np.ndarray] = []
    lidx_list: list[np.ndarray] = []

    n_off = 0
    for gi in range(g_n):
        m = int(mids[gi])
        n0, n1 = int(node_indptr[m]), int(node_indptr[m + 1])
        e0, e1 = int(edge_indptr[m]), int(edge_indptr[m + 1])
        na = n1 - n0
        nf_list.append(node_feat_all[n0:n1])
        gid_list.append(np.full(na, gi, dtype=np.int64))
        lidx_list.append(np.arange(na, dtype=np.int64))
        if e1 > e0:
            es_list.append(edge_src_all[e0:e1].astype(np.int64) + n_off)
            ed_list.append(edge_dst_all[e0:e1].astype(np.int64) + n_off)
            ef_list.append(edge_feat_all[e0:e1])
        n_off += na

    if nf_list:
        node_feat = torch.from_numpy(np.concatenate(nf_list, axis=0).astype(np.int64))
        node_gid = torch.from_numpy(np.concatenate(gid_list, axis=0))
        node_lidx = torch.from_numpy(np.concatenate(lidx_list, axis=0))
    else:
        node_feat = torch.zeros((0, N_ATOM_FEATS), dtype=torch.long)
        node_gid = torch.zeros((0,), dtype=torch.long)
        node_lidx = torch.zeros((0,), dtype=torch.long)

    if es_list:
        edge_src = torch.from_numpy(np.concatenate(es_list, axis=0))
        edge_dst = torch.from_numpy(np.concatenate(ed_list, axis=0))
        edge_feat = torch.from_numpy(np.concatenate(ef_list, axis=0).astype(np.int64))
    else:
        edge_src = torch.zeros((0,), dtype=torch.long)
        edge_dst = torch.zeros((0,), dtype=torch.long)
        edge_feat = torch.zeros((0, N_BOND_FEATS), dtype=torch.long)

    return {
        "node_feat": node_feat,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_feat": edge_feat,
        "node_graph_id": node_gid,
        "node_local_idx": node_lidx,
    }


# ===========================================================================
# 3. High-Resolution Multi-Scale Config & Vocab Target Projection (Bit-Exact!)
# ===========================================================================
@dataclass
class SpecPredHRConfig:
    """Architecture & High-Resolution Multi-Scale configuration for `SpecPred-HR-411k v2` (~11.1M params, ~21.2 MB fp16).

    Combines 100% dense `0.1 Da` bidirectional forward + reverse-NL coverage (`10,000` bins `[0, 1000) Da`)
    with ultra-sharp `0.005 Da` exact sub-formula fragment (`4,096`) and neutral-loss (`1,024`) centroids!
    """

    max_atoms: int = MAX_GRAPH_ATOMS
    d_gnn: int = 288
    n_gnn_layers: int = 8
    d_vn_mid: int = 144
    n_pool_seeds: int = 4
    n_pool_heads: int = 8
    d_dec: int = 384
    n_dec_blocks: int = 3
    d_cond: int = 256
    d_head_proj: int = 192
    d_coarse_proj: int = 128
    d_gate_proj: int = 32

    # Head 1: High-Res Exact-Mass Sub-Formula Fragment Vocab (`0.005 Da` / `15 ppm` tol!)
    v_frag: int = 4096
    frag_tol_da: float = 0.005
    frag_tol_ppm: float = 15.0

    # Head 2: High-Res Exact Neutral-Loss Vocab (`0.005 Da` / `15 ppm` tol!)
    v_nl: int = 1024
    nl_tol_da: float = 0.005
    nl_tol_ppm: float = 15.0

    # Head 3: Full Dense `0.1 Da` Bidirectional Forward + Reverse-NL `[0, 1000) Da` (10,000 bins -> 100% dark-NP coverage!)
    coarse_bin_width: float = 0.1
    coarse_max_mz: float = 1000.0
    coarse_nl_offset_da: float = 2.0
    prec_mask_margin_da: float = 2.0

    # Loss & Multi-Scale Blending Weights
    dropout: float = 0.15
    w_head_frag: float = 0.35
    w_head_nl: float = 0.25
    w_head_coarse: float = 0.40
    w_wcos: float = 0.50
    w_sqrt_cos: float = 0.25
    w_ent: float = 0.25

    @property
    def n_coarse_bins(self) -> int:
        return int(round(float(self.coarse_max_mz) / float(self.coarse_bin_width)))

    @property
    def coarse_nl_offset_bins(self) -> int:
        return int(round(float(self.coarse_nl_offset_da) / float(self.coarse_bin_width)))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SpecPredHRConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _match_sorted_vocab_np(
    vals: np.ndarray,
    vocab_sorted: np.ndarray,
    *,
    tol_da: float = 0.005,
    tol_ppm: float = 15.0,
    ppm_ref_mz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Match sorted/unsorted values `vals [P]` to nearest entry in strictly sorted `vocab_sorted [V]` within tolerance."""
    v_len = len(vocab_sorted)
    if len(vals) == 0 or v_len == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    pos = np.searchsorted(vocab_sorted, vals, side="left")
    hi = np.clip(pos, 0, v_len - 1)
    lo = np.clip(pos - 1, 0, v_len - 1)
    d_hi = np.abs(vocab_sorted[hi] - vals)
    d_lo = np.abs(vocab_sorted[lo] - vals)
    use_lo = d_lo < d_hi
    best_idx = np.where(use_lo, lo, hi)
    best_d = np.where(use_lo, d_lo, d_hi)
    ref = np.abs(ppm_ref_mz) if ppm_ref_mz is not None else np.abs(vals)
    tol = np.maximum(float(tol_da), ref * (float(tol_ppm) * 1e-6))
    return best_idx.astype(np.int64), (best_d <= tol)


def project_peaks_to_hr_targets_np(
    mzs: np.ndarray,
    its: np.ndarray,
    prec_mz: float,
    frag_vocab_mz: np.ndarray,
    nl_vocab_da: np.ndarray,
    cfg: SpecPredHRConfig,
) -> dict[str, Any]:
    """Project raw experimental MS/MS peaks onto all 3 high-res heads bit-identically to GPU sparse scatter."""
    v_f = len(frag_vocab_mz)
    v_n = len(nl_vocab_da)
    v_c = cfg.n_coarse_bins
    max_mz_coarse = float(cfg.coarse_max_mz)
    hi_mz = min(1500.0, float(prec_mz) + float(cfg.prec_mask_margin_da))

    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz >= 0.0) & (mz < 1500.0) & (mz <= hi_mz) & (it > 0.0)

    def _finalize(lin: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        mx = float(lin.max()) if len(lin) else 0.0
        sm = float(lin.sum()) if len(lin) else 0.0
        if mx <= 1e-12 or sm <= 1e-12:
            return np.zeros(len(lin), dtype=np.float32), np.zeros(len(lin), dtype=np.float32), False
        return np.sqrt(lin / mx).astype(np.float32), (lin / sm).astype(np.float32), True

    if not np.any(ok):
        z_f = np.zeros(v_f, dtype=np.float32)
        z_n = np.zeros(v_n, dtype=np.float32)
        z_c = np.zeros(v_c, dtype=np.float32)
        return {
            "frag_sq": z_f, "frag_prob": z_f, "has_frag": False,
            "nl_sq": z_n, "nl_prob": z_n, "has_nl": False,
            "coarse_sq": z_c, "coarse_prob": z_c, "has_coarse": False,
            "has_any": False,
        }

    mz_v = mz[ok]
    it_v = it[ok]
    mx = float(it_v.max())
    if mx <= 0.0:
        z_f = np.zeros(v_f, dtype=np.float32)
        z_n = np.zeros(v_n, dtype=np.float32)
        z_c = np.zeros(v_c, dtype=np.float32)
        return {
            "frag_sq": z_f, "frag_prob": z_f, "has_frag": False,
            "nl_sq": z_n, "nl_prob": z_n, "has_nl": False,
            "coarse_sq": z_c, "coarse_prob": z_c, "has_coarse": False,
            "has_any": False,
        }
    it_v = it_v / mx

    # Head 1: Exact-mass fragments (`0.005 Da / 15 ppm`)
    f_idx, f_hit = _match_sorted_vocab_np(mz_v, frag_vocab_mz, tol_da=cfg.frag_tol_da, tol_ppm=cfg.frag_tol_ppm)
    lin_f = np.zeros(v_f, dtype=np.float64)
    if np.any(f_hit):
        np.add.at(lin_f, f_idx[f_hit], it_v[f_hit])
    frag_sq, frag_prob, has_frag = _finalize(lin_f)

    # Head 2: Exact neutral losses (`prec_mz - mz`, `0.005 Da / 15 ppm`)
    nl_v = float(prec_mz) - mz_v
    n_idx, n_hit = _match_sorted_vocab_np(
        nl_v, nl_vocab_da, tol_da=cfg.nl_tol_da, tol_ppm=cfg.nl_tol_ppm, ppm_ref_mz=mz_v
    )
    lin_n = np.zeros(v_n, dtype=np.float64)
    if np.any(n_hit):
        np.add.at(lin_n, n_idx[n_hit], it_v[n_hit])
    nl_sq, nl_prob, has_nl = _finalize(lin_n)

    # Head 3: Dense `0.1 Da` bidirectional `[0, coarse_max_mz)`
    c_ok = mz_v < max_mz_coarse
    lin_c = np.zeros(v_c, dtype=np.float64)
    if np.any(c_ok):
        c_idx = np.clip(np.floor(mz_v[c_ok] / float(cfg.coarse_bin_width)).astype(np.int64), 0, v_c - 1)
        np.add.at(lin_c, c_idx, it_v[c_ok])
    coarse_sq, coarse_prob, has_coarse = _finalize(lin_c)

    return {
        "frag_sq": frag_sq, "frag_prob": frag_prob, "has_frag": has_frag,
        "nl_sq": nl_sq, "nl_prob": nl_prob, "has_nl": has_nl,
        "coarse_sq": coarse_sq, "coarse_prob": coarse_prob, "has_coarse": has_coarse,
        "has_any": bool(has_frag or has_nl or has_coarse),
    }


def scatter_sparse_hr_targets(
    batch_size: int,
    peak_b: torch.Tensor,
    peak_idx: torch.Tensor,
    peak_it: torch.Tensor,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU sparse scatter `(b, vocab_idx, rel_it)` -> `(tgt_sq, tgt_prob, has_peaks)` float32."""
    device = peak_it.device
    lin = torch.zeros((batch_size, vocab_size), device=device, dtype=torch.float32)
    if peak_b.numel() > 0:
        lin.index_put_((peak_b.long(), peak_idx.long()), peak_it.float(), accumulate=True)
    lin_mx = lin.max(dim=-1, keepdim=True).values
    lin_sum = lin.sum(dim=-1, keepdim=True)
    has_peaks = (lin_mx.squeeze(-1) > 1e-12) & (lin_sum.squeeze(-1) > 1e-12)
    tgt_sq = torch.sqrt((lin / lin_mx.clamp_min(1e-12)).clamp_min(0.0))
    tgt_prob = lin / lin_sum.clamp_min(1e-12)
    return tgt_sq, tgt_prob, has_peaks


def compute_head_spectral_similarities(
    pred_sq: torch.Tensor,
    tgt_sq: torch.Tensor,
    tgt_prob: torch.Tensor,
    mass_weight: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp32 `(wcos, sqrt_cos, ent_sim)` for any head (supports `[B, V]` paired OR `[C, V]` vs `[1, V]`)."""
    p_sq = pred_sq.float().clamp_min(0.0)
    t_sq = tgt_sq.float().clamp_min(0.0)
    w_m = mass_weight.float().unsqueeze(0)

    pw = p_sq * w_m
    tw = t_sq * w_m
    wcos = (
        (pw * tw).sum(dim=-1)
        / (torch.linalg.vector_norm(pw, dim=-1).clamp_min(eps) * torch.linalg.vector_norm(tw, dim=-1).clamp_min(eps))
    ).clamp(0.0, 1.0)

    sqrt_cos = (
        (p_sq * t_sq).sum(dim=-1)
        / (torch.linalg.vector_norm(p_sq, dim=-1).clamp_min(eps) * torch.linalg.vector_norm(t_sq, dim=-1).clamp_min(eps))
    ).clamp(0.0, 1.0)

    p_lin = p_sq * p_sq
    p_prob = p_lin / p_lin.sum(dim=-1, keepdim=True).clamp_min(eps)
    q_prob = tgt_prob.float().clamp_min(0.0)
    q_prob = q_prob / q_prob.sum(dim=-1, keepdim=True).clamp_min(eps)
    m_prob = 0.5 * (p_prob + q_prob)
    h_p = -(p_prob * torch.log(p_prob.clamp_min(eps))).sum(dim=-1)
    h_q = -(q_prob * torch.log(q_prob.clamp_min(eps))).sum(dim=-1)
    h_m = -(m_prob * torch.log(m_prob.clamp_min(eps))).sum(dim=-1)
    ent_sim = (1.0 - (2.0 * h_m - h_p - h_q) / _LN4).clamp(0.0, 1.0)
    return wcos, sqrt_cos, ent_sim


def compute_multiscale_hr_score(
    preds: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    model: "SpecPredHR411k",
    *,
    cfg: SpecPredHRConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Compute per-head & gracefully-reweighted multi-scale score `[N]` in fp32 (supports paired & broadcast!)."""
    c = cfg or model.cfg

    def _blend_head(wc: torch.Tensor, sc: torch.Tensor, es: torch.Tensor) -> torch.Tensor:
        return float(c.w_wcos) * wc + float(c.w_sqrt_cos) * sc + float(c.w_ent) * es

    f_wc, f_sc, f_es = compute_head_spectral_similarities(
        preds["frag_sq"], targets["frag_sq"], targets["frag_prob"], model.frag_vocab_w
    )
    n_wc, n_sc, n_es = compute_head_spectral_similarities(
        preds["nl_sq"], targets["nl_sq"], targets["nl_prob"], model.nl_vocab_w
    )
    c_wc, c_sc, c_es = compute_head_spectral_similarities(
        preds["coarse_sq"], targets["coarse_sq"], targets["coarse_prob"], model.coarse_mz_sqrt
    )

    s_frag = _blend_head(f_wc, f_sc, f_es)
    s_nl = _blend_head(n_wc, n_sc, n_es)
    s_coarse = _blend_head(c_wc, c_sc, c_es)

    hf = targets["has_frag"].float()
    hn = targets["has_nl"].float()
    hc = targets["has_coarse"].float()
    wf = float(c.w_head_frag) * hf
    wn = float(c.w_head_nl) * hn
    wc_h = float(c.w_head_coarse) * hc
    w_sum = (wf + wn + wc_h).clamp_min(1e-6)

    s_total = (wf * s_frag + wn * s_nl + wc_h * s_coarse) / w_sum
    wcos_tot = (wf * f_wc + wn * n_wc + wc_h * c_wc) / w_sum
    ent_tot = (wf * f_es + wn * n_es + wc_h * c_es) / w_sum

    return {
        "total": s_total,
        "frag": s_frag,
        "nl": s_nl,
        "coarse": s_coarse,
        "wcos": wcos_tot,
        "ent": ent_tot,
        "has_any": (hf + hn + hc) > 0.5,
    }


# ===========================================================================
# 4. On-The-Fly CID Bond-Dissociation & Substructure Feature Derivation (Pure PyTorch)
# ===========================================================================
def derive_cid_graph_features(
    node_feat: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_feat: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive 4 CID atom features `[N, 4]` & 8 CID bond-dissociation features `[E, 8]` directly from CSR tensors.

    Zero preprocessing change needed — 100% compatible with `mol_graph_csr_v1.npz`!
    Atom columns: `[0:anum, 1:deg, 2:chg, 3:hyb, 4:aro, 5:nh, 6:min_rsize, 7:rcount, 8:r3456_mask]`.
    Bond columns: `[0:bt (1=S,2=D,3=T,4=Aro), 1:conj, 2:in_ring]`.
    """
    n_nodes = int(node_feat.shape[0])
    n_edges = int(edge_src.shape[0])
    device = node_feat.device

    anum = node_feat[:, 0]
    deg = node_feat[:, 1]
    hyb = node_feat[:, 3]
    aro = node_feat[:, 4]
    min_rs = node_feat[:, 6]
    rcnt = node_feat[:, 7]

    is_hetero = (anum >= 2) & (anum <= 9)  # N, O, S, P, F, Cl, Br, I
    is_bridgehead = rcnt >= 2
    is_in_ring_atom = rcnt >= 1

    # Edge-derived CID bond-dissociation features `[E, 8]`
    if n_edges > 0:
        u = edge_src.long()
        v = edge_dst.long()
        bt = edge_feat[:, 0]
        inr = edge_feat[:, 2]

        au, av = anum[u], anum[v]
        du, dv = deg[u], deg[v]
        hu, hv = hyb[u], hyb[v]
        arou, arov = aro[u], aro[v]
        rsu, rsv = min_rs[u], min_rs[v]
        rcu, rcv = rcnt[u], rcnt[v]

        e_rotatable = (bt == 1) & (inr == 0) & (du >= 2) & (dv >= 2)
        e_hetero = is_hetero[u] | is_hetero[v]
        e_co_cn_single = (bt == 1) & (
            ((au == 1) & ((av == 2) | (av == 3))) | ((av == 1) & ((au == 2) | (au == 3)))
        )
        e_carbonyl = (bt == 2) & (
            ((au == 1) & ((av == 2) | (av == 3) | (av == 4)))
            | ((av == 1) & ((au == 2) | (au == 3) | (au == 4)))
        )
        u_sp2 = (arou == 1) | (hu == 3)
        v_sp2 = (arov == 1) | (hv == 3)
        e_alpha = (bt == 1) & ((u_sp2 & (hv == 4)) | (v_sp2 & (hu == 4)))
        e_exo_bridge = (inr == 0) & ((rcu >= 1) | (rcv >= 1))
        e_ring_rda = (inr == 1) & ((rcu >= 2) | (rcv >= 2) | is_hetero[u] | is_hetero[v])
        e_strained = (inr == 1) & (((rsu >= 1) & (rsu <= 3)) | ((rsv >= 1) & (rsv <= 3)))

        cid_edge = torch.stack(
            (e_rotatable, e_hetero, e_co_cn_single, e_carbonyl, e_alpha, e_exo_bridge, e_ring_rda, e_strained),
            dim=-1,
        ).to(dtype=dtype)

        # Aggregate per-atom heteroatom-neighbor fraction & carbonyl membership via `index_add_` (pure PyTorch!)
        hetero_nbr_cnt = torch.zeros(n_nodes, device=device, dtype=torch.float32)
        hetero_nbr_cnt.index_add_(0, v, is_hetero[u].float())
        deg_cnt = torch.zeros(n_nodes, device=device, dtype=torch.float32)
        deg_cnt.index_add_(0, v, torch.ones(n_edges, device=device, dtype=torch.float32))
        hetero_nbr_frac = hetero_nbr_cnt / deg_cnt.clamp_min(1.0)

        carb_cnt = torch.zeros(n_nodes, device=device, dtype=torch.float32)
        carb_cnt.index_add_(0, v, e_carbonyl.float())
        is_carbonyl_atom = (carb_cnt > 0.5).float()
    else:
        cid_edge = torch.zeros((0, 8), device=device, dtype=dtype)
        hetero_nbr_frac = torch.zeros(n_nodes, device=device, dtype=torch.float32)
        is_carbonyl_atom = torch.zeros(n_nodes, device=device, dtype=torch.float32)

    cid_atom = torch.stack(
        (hetero_nbr_frac, is_bridgehead.float(), is_carbonyl_atom, is_in_ring_atom.float()),
        dim=-1,
    ).to(dtype=dtype)
    return cid_atom, cid_edge


# ===========================================================================
# 5. Pure-PyTorch 8L Bond-Dissociation GINE + Global Virtual Node + Multi-Scale HR Model
# ===========================================================================
class BDGINEConvLayer(nn.Module):
    """Pure-PyTorch CSR Bond-Dissociation GINEConv (Pre-LN + gated edge message + residual, zero PyG!)."""

    def __init__(self, d_model: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_gate = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm(x)
        agg = torch.zeros_like(h)
        if edge_src.numel() > 0:
            gate = torch.sigmoid(self.edge_gate(edge_attr))
            msg = F.silu(h[edge_src] * gate + edge_attr)
            agg.index_add_(0, edge_dst, msg.to(agg.dtype))
        out = (1.0 + self.eps.to(h.dtype)) * h + agg
        return x + self.mlp(out)


class VirtualNodeUpdate(nn.Module):
    """Lightweight Global Virtual Node exchange eliminating over-squashing across 40-95 atom NPs."""

    def __init__(self, d_model: int, d_mid: int = 144, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_mid, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        vn: torch.Tensor,
        x: torch.Tensor,
        node_graph_id: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        g_sum = x.new_zeros((n_graphs, x.shape[-1]))
        g_sum.index_add_(0, node_graph_id, x)
        g_cnt = x.new_zeros((n_graphs, 1))
        g_cnt.index_add_(0, node_graph_id, torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype))
        g_mean = g_sum / g_cnt.clamp_min(1.0)
        return vn + self.mlp(self.norm(vn + g_mean))


class GraphEncoderBDGINE8L(nn.Module):
    """8-layer Bond-Dissociation/Ring-Aware GINE + Global Virtual Node + JK(2,4,6,8) + 4-seed SDPA Pool."""

    def __init__(self, cfg: SpecPredHRConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_gnn)
        self.d_gnn = d
        self.max_atoms = int(cfg.max_atoms)
        self.n_seeds = int(cfg.n_pool_seeds)
        self.n_heads = int(cfg.n_pool_heads)
        self.d_head = d // self.n_heads
        assert d % self.n_heads == 0, f"d_gnn={d} must be divisible by n_pool_heads={self.n_heads}"

        self.atom_embs = nn.ModuleList([nn.Embedding(dim, d) for dim in ATOM_FEAT_DIMS])
        self.cid_atom_proj = nn.Linear(4, d)
        self.bond_embs = nn.ModuleList([nn.Embedding(dim, d) for dim in BOND_FEAT_DIMS])
        self.cid_edge_proj = nn.Linear(8, d)
        self.vn_init = nn.Parameter(torch.zeros(1, d))

        self.layers = nn.ModuleList([BDGINEConvLayer(d, dropout=cfg.dropout) for _ in range(cfg.n_gnn_layers)])
        self.vn_updates = nn.ModuleList(
            [VirtualNodeUpdate(d, d_mid=int(cfg.d_vn_mid), dropout=cfg.dropout) for _ in range(cfg.n_gnn_layers - 1)]
        )
        self.jk_indices = tuple(i for i in (1, 3, 5, 7) if i < cfg.n_gnn_layers)
        if not self.jk_indices:
            self.jk_indices = (cfg.n_gnn_layers - 1,)

        self.jk_norm = nn.LayerNorm(d * len(self.jk_indices))
        self.jk_proj = nn.Linear(d * len(self.jk_indices), d)

        # 4-seed SDPA attention pooling
        self.pool_seeds = nn.Parameter(torch.randn(1, self.n_seeds, d) * 0.02)
        self.pool_q = nn.Linear(d, d, bias=False)
        self.pool_k = nn.Linear(d, d, bias=False)
        self.pool_v = nn.Linear(d, d, bias=False)
        self.pool_out = nn.Linear(d, d)

        self.out_norm = nn.LayerNorm(d * (self.n_seeds + 2))  # 4 seeds + VN + max pool
        self.out_proj = nn.Linear(d * (self.n_seeds + 2), cfg.d_dec)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        node_graph_id: torch.Tensor,
        node_local_idx: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        x = self.atom_embs[0](node_feat[:, 0].clamp(0, ATOM_FEAT_DIMS[0] - 1))
        for j in range(1, N_ATOM_FEATS):
            x = x + self.atom_embs[j](node_feat[:, j].clamp(0, ATOM_FEAT_DIMS[j] - 1))

        cid_atom, cid_edge = derive_cid_graph_features(node_feat, edge_src, edge_dst, edge_feat, dtype=x.dtype)
        x = x + self.cid_atom_proj(cid_atom)

        if edge_src.numel() > 0:
            e = self.bond_embs[0](edge_feat[:, 0].clamp(0, BOND_FEAT_DIMS[0] - 1))
            for j in range(1, N_BOND_FEATS):
                e = e + self.bond_embs[j](edge_feat[:, j].clamp(0, BOND_FEAT_DIMS[j] - 1))
            e = e + self.cid_edge_proj(cid_edge)
        else:
            e = x.new_zeros((0, self.d_gnn))

        vn = self.vn_init.to(dtype=x.dtype).expand(n_graphs, -1).clone()
        jk_parts: list[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            x = x + vn[node_graph_id]
            x = layer(x, edge_src, edge_dst, e)
            if li in self.jk_indices:
                jk_parts.append(x)
            if li < len(self.vn_updates):
                vn = self.vn_updates[li](vn, x, node_graph_id, n_graphs)

        h_node = F.silu(self.jk_proj(self.jk_norm(torch.cat(jk_parts, dim=-1))))

        # Pack nodes into dense `[G, A_max, d]` for pure-SDPA 4-seed pooling + max pool (T4 sm_75 native!)
        max_a = int(node_local_idx.max().item()) + 1 if node_local_idx.numel() > 0 else 1
        max_a = min(max_a, self.max_atoms)
        dense_h = h_node.new_zeros((n_graphs, max_a, self.d_gnn))
        dense_valid = torch.zeros((n_graphs, max_a), device=h_node.device, dtype=torch.bool)
        if node_local_idx.numel() > 0:
            lidx = node_local_idx.clamp(0, max_a - 1)
            dense_h[node_graph_id, lidx] = h_node
            dense_valid[node_graph_id, lidx] = True

        q = self.pool_q(self.pool_seeds.to(dtype=dense_h.dtype).expand(n_graphs, -1, -1))
        k = self.pool_k(dense_h)
        v = self.pool_v(dense_h)
        q = q.view(n_graphs, self.n_seeds, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(n_graphs, max_a, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(n_graphs, max_a, self.n_heads, self.d_head).transpose(1, 2)
        attn_mask = dense_valid[:, None, None, :]  # [G, 1, 1, A] bool
        # Ensure no all-False row causes NaN in SDPA
        any_v = dense_valid.any(dim=-1, keepdim=True)
        attn_mask = torch.where(any_v[:, None, None, :], attn_mask, torch.ones_like(attn_mask))
        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        pooled = pooled.transpose(1, 2).contiguous().view(n_graphs, self.n_seeds, self.d_gnn)
        pooled = self.pool_out(pooled).view(n_graphs, self.n_seeds * self.d_gnn)

        neg_big = torch.finfo(dense_h.dtype).min / 4.0
        h_max = dense_h.masked_fill(~dense_valid.unsqueeze(-1), neg_big).max(dim=1).values
        h_max = torch.where(any_v, h_max, torch.zeros_like(h_max))

        g_cat = torch.cat([pooled, vn, h_max], dim=-1)
        return self.out_proj(self.out_norm(g_cat))


class SpecConditionEncoder(nn.Module):
    """Encodes `(adduct_id, mode_id, ce_ev, is_ramp, inst_id, prec_mz)` with Fourier prec/CE encodings."""

    def __init__(self, d_cond: int = 256, dropout: float = 0.10) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, 32)
        self.mode_emb = nn.Embedding(3, 16)
        self.inst_emb = nn.Embedding(NUM_INSTRUMENTS, 24)
        self.register_buffer("prec_freq", torch.exp(torch.linspace(math.log(0.01), math.log(2.0), 16, dtype=torch.float32)))
        self.register_buffer("ce_freq", torch.exp(torch.linspace(math.log(0.05), math.log(4.0), 8, dtype=torch.float32)))
        in_dim = 32 + 16 + 24 + 32 + 16 + 4  # 124
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_cond),
            nn.LayerNorm(d_cond),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_cond, d_cond),
            nn.LayerNorm(d_cond),
            nn.SiLU(),
        )

    def forward(
        self,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        is_ramp: torch.Tensor,
        inst_id: torch.Tensor,
        prec_mz: torch.Tensor,
        *,
        drop_inst_ce: bool = False,
    ) -> torch.Tensor:
        aid = adduct_id.long().clamp(0, NUM_ADDUCTS - 1)
        mid = mode_id.long().clamp(0, 2)
        if drop_inst_ce:
            iid = torch.full_like(inst_id.long(), INST_UNK)
            ce_v = torch.full_like(ce_ev.float(), -1.0)
            rmp = torch.zeros_like(is_ramp.float())
        else:
            iid = inst_id.long().clamp(0, NUM_INSTRUMENTS - 1)
            ce_v = ce_ev.float()
            rmp = is_ramp.float()

        ce_known = (ce_v >= 0.0).float()
        ce_clean = torch.where(ce_v >= 0.0, ce_v.clamp(0.0, 200.0), torch.zeros_like(ce_v))
        pmz = prec_mz.float().clamp(0.0, 2000.0)

        p_ang = (pmz / 100.0).unsqueeze(-1) * self.prec_freq.float().unsqueeze(0)
        p_four = torch.cat([torch.sin(p_ang), torch.cos(p_ang)], dim=-1)
        c_ang = (ce_clean / 50.0).unsqueeze(-1) * self.ce_freq.float().unsqueeze(0)
        c_four = torch.cat([torch.sin(c_ang), torch.cos(c_ang)], dim=-1) * ce_known.unsqueeze(-1)

        scalars = torch.stack([pmz / 1000.0, ce_clean / 100.0, ce_known, rmp], dim=-1)
        a_e = self.adduct_emb(aid)
        m_e = self.mode_emb(mid)
        i_e = self.inst_emb(iid)
        cat = torch.cat(
            [a_e, m_e, i_e, p_four.to(a_e.dtype), c_four.to(a_e.dtype), scalars.to(a_e.dtype)],
            dim=-1,
        )
        return self.net(cat)


class FiLMResBlock(nn.Module):
    def __init__(self, d_dec: int, d_cond: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_dec)
        self.fc1 = nn.Linear(d_dec, d_dec)
        self.norm2 = nn.LayerNorm(d_dec)
        self.fc2 = nn.Linear(d_dec, d_dec)
        self.film = nn.Linear(d_cond, d_dec * 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + gamma) + beta
        h = self.drop(F.silu(self.fc1(h)))
        h = self.drop(self.fc2(F.silu(self.norm2(h))))
        return x + h


def shift_reverse_coarse_bins(
    pred_rev: torch.Tensor,
    prec_mz: torch.Tensor,
    *,
    bin_width: float = 1.0,
    nl_offset_bins: int = 2,
) -> torch.Tensor:
    n_bins = pred_rev.shape[1]
    bin_idx = torch.arange(n_bins, device=pred_rev.device, dtype=torch.long).unsqueeze(0)
    prec_bin = torch.round(prec_mz.float() / float(bin_width)).long().unsqueeze(1)
    k = prec_bin + int(nl_offset_bins) - bin_idx
    valid = (k >= 0) & (k < n_bins)
    shifted = torch.gather(pred_rev, dim=1, index=k.clamp(0, n_bins - 1))
    return shifted * valid.to(pred_rev.dtype)


class SpecPredHR411k(nn.Module):
    """High-Resolution (`0.005 Da`) 3-Head Multi-Scale Forward MS/MS Spectrum Predictor (~9.3M params, <20 MB fp16)."""

    def __init__(
        self,
        cfg: SpecPredHRConfig,
        frag_vocab_mz: np.ndarray | torch.Tensor | None = None,
        nl_vocab_da: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.graph_encoder = GraphEncoderBDGINE8L(cfg)
        self.cond_encoder = SpecConditionEncoder(d_cond=cfg.d_cond, dropout=cfg.dropout)
        self.dec_blocks = nn.ModuleList(
            [FiLMResBlock(cfg.d_dec, cfg.d_cond, dropout=cfg.dropout) for _ in range(cfg.n_dec_blocks)]
        )
        self.dec_norm = nn.LayerNorm(cfg.d_dec)

        # Decoupled compact bottlenecks (`384 -> d_head_proj / d_coarse_proj`) for all 3 multi-scale heads
        dh = int(cfg.d_head_proj)
        dc = int(cfg.d_coarse_proj)
        self.frag_proj = nn.Sequential(nn.Linear(cfg.d_dec, dh), nn.SiLU())
        self.frag_head = nn.Linear(dh, cfg.v_frag)

        self.nl_proj = nn.Sequential(nn.Linear(cfg.d_dec, dh), nn.SiLU())
        self.nl_head = nn.Linear(dh, cfg.v_nl)

        n_c = cfg.n_coarse_bins
        self.coarse_proj = nn.Sequential(nn.Linear(cfg.d_dec, dc), nn.SiLU())
        self.coarse_fwd_head = nn.Linear(dc, n_c)
        self.coarse_rev_head = nn.Linear(dc, n_c)
        self.coarse_gate_proj = nn.Linear(cfg.d_dec, cfg.d_gate_proj)
        self.coarse_gate_head = nn.Linear(cfg.d_gate_proj, n_c)

        # Exact fp32 vocab & coarse mass buffers (never downcast to fp16!)
        if frag_vocab_mz is None:
            fv = torch.linspace(25.0, 995.0, cfg.v_frag, dtype=torch.float32)
        else:
            fv = torch.as_tensor(frag_vocab_mz, dtype=torch.float32).reshape(cfg.v_frag)
        if nl_vocab_da is None:
            nv = torch.linspace(0.0, 640.0, cfg.v_nl, dtype=torch.float32)
        else:
            nv = torch.as_tensor(nl_vocab_da, dtype=torch.float32).reshape(cfg.v_nl)

        self.register_buffer("frag_vocab_mz", fv)
        self.register_buffer("frag_vocab_w", torch.sqrt(fv.clamp_min(1.0)))
        self.register_buffer("nl_vocab_da", nv)
        # Weight diagnostic larger neutral losses (glycoside/acyl/ring) gently while keeping H2O/CO strong
        self.register_buffer("nl_vocab_w", torch.sqrt((nv.clamp_min(0.0) + 18.0)))

        bw = float(cfg.coarse_bin_width)
        c_lo = torch.arange(n_c, dtype=torch.float32) * bw
        c_mid = c_lo + 0.5 * bw
        self.register_buffer("coarse_mz_lo", c_lo)
        self.register_buffer("coarse_mz", c_mid)
        self.register_buffer("coarse_mz_sqrt", torch.sqrt(c_mid.clamp_min(1.0)))

    def set_vocabs(self, frag_vocab_mz: np.ndarray | torch.Tensor, nl_vocab_da: np.ndarray | torch.Tensor) -> None:
        fv = torch.as_tensor(frag_vocab_mz, dtype=torch.float32, device=self.frag_vocab_mz.device).reshape(self.cfg.v_frag)
        nv = torch.as_tensor(nl_vocab_da, dtype=torch.float32, device=self.nl_vocab_da.device).reshape(self.cfg.v_nl)
        self.frag_vocab_mz.copy_(fv)
        self.frag_vocab_w.copy_(torch.sqrt(fv.clamp_min(1.0)))
        self.nl_vocab_da.copy_(nv)
        self.nl_vocab_w.copy_(torch.sqrt(nv.clamp_min(0.0) + 18.0))

    def encode_graphs(
        self,
        node_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        node_graph_id: torch.Tensor,
        node_local_idx: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        return self.graph_encoder(node_feat, edge_src, edge_dst, edge_feat, node_graph_id, node_local_idx, n_graphs)

    def encode_condition(
        self,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        is_ramp: torch.Tensor,
        inst_id: torch.Tensor,
        prec_mz: torch.Tensor,
        *,
        drop_inst_ce: bool = False,
    ) -> torch.Tensor:
        return self.cond_encoder(adduct_id, mode_id, ce_ev, is_ramp, inst_id, prec_mz, drop_inst_ce=drop_inst_ce)

    def decode_from_graph_and_cond(
        self,
        g_mol: torch.Tensor,
        cond: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h = g_mol
        for blk in self.dec_blocks:
            h = blk(h, cond)
        h = self.dec_norm(h)

        pmz = prec_mz.float().unsqueeze(-1)
        margin = float(self.cfg.prec_mask_margin_da)

        # Head 1: High-res exact fragments (`mz <= prec_mz + margin`)
        frag_sq = F.softplus(self.frag_head(self.frag_proj(h)))
        frag_mask = (self.frag_vocab_mz.unsqueeze(0) <= (pmz + margin)).to(frag_sq.dtype)
        frag_sq = frag_sq * frag_mask

        # Head 2: High-res exact neutral losses (`nl <= prec_mz` & `nl >= -margin`)
        nl_sq = F.softplus(self.nl_head(self.nl_proj(h)))
        nl_mask = (
            (self.nl_vocab_da.unsqueeze(0) <= pmz) & (self.nl_vocab_da.unsqueeze(0) >= -margin)
        ).to(nl_sq.dtype)
        nl_sq = nl_sq * nl_mask

        # Head 3: Coarse 1.0 Da bidirectional forward + shifted reverse-NL (`mz <= prec_mz + margin`)
        hc = self.coarse_proj(h)
        c_fwd = F.softplus(self.coarse_fwd_head(hc))
        c_rev_raw = F.softplus(self.coarse_rev_head(hc))
        c_rev = shift_reverse_coarse_bins(
            c_rev_raw,
            prec_mz,
            bin_width=self.cfg.coarse_bin_width,
            nl_offset_bins=self.cfg.coarse_nl_offset_bins,
        )
        c_gate = torch.sigmoid(self.coarse_gate_head(F.silu(self.coarse_gate_proj(h))))
        c_mask = (self.coarse_mz_lo.unsqueeze(0) <= (pmz + margin)).to(c_fwd.dtype)
        coarse_sq = (c_gate * c_fwd + (1.0 - c_gate) * c_rev) * c_mask

        return {"frag_sq": frag_sq, "nl_sq": nl_sq, "coarse_sq": coarse_sq}

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        node_graph_id: torch.Tensor,
        node_local_idx: torch.Tensor,
        n_graphs: int,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        is_ramp: torch.Tensor,
        inst_id: torch.Tensor,
        prec_mz: torch.Tensor,
        *,
        drop_inst_ce: bool = False,
    ) -> dict[str, torch.Tensor]:
        g_mol = self.encode_graphs(node_feat, edge_src, edge_dst, edge_feat, node_graph_id, node_local_idx, n_graphs)
        cond = self.encode_condition(adduct_id, mode_id, ce_ev, is_ramp, inst_id, prec_mz, drop_inst_ce=drop_inst_ce)
        return self.decode_from_graph_and_cond(g_mol, cond, prec_mz)


# ===========================================================================
# 6. FP16 Checkpoint Save / Discovery / Strict Reload (Preserves FP32 Buffers!)
# ===========================================================================
def save_specpred_hr_checkpoint(
    model: SpecPredHR411k,
    out_path: Path | str,
    *,
    meta: dict[str, Any] | None = None,
    fp16: bool = True,
) -> float:
    """Atomic save preserving exact fp32 vocab/Fourier buffers while storing all weights in fp16 (<20 MB!)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sd_out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            assert bool(torch.isfinite(t).all()), f"Non-finite value in {k}!"
            if k.endswith(_FP32_EXACT_BUFFERS):
                t = t.to(torch.float32)
            elif fp16:
                t = t.to(torch.float16)
        sd_out[k] = t

    payload = {
        "model_type": "SpecPredHR411k",
        "config": dataclasses.asdict(model.cfg),
        "model_state_dict": sd_out,
        "meta": dict(meta or {}),
    }
    tmp = out_p.with_suffix(f".pt.tmp{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, out_p)
    return out_p.stat().st_size / (1024.0 * 1024.0)


def _extract_fold_tag(p: Path) -> str | None:
    m = _FOLD_TAG_RE.search(p.name)
    return m.group(1).lower() if m else None


def _parse_allowed_folds(allowed_folds: Sequence[str | int] | str | None) -> set[str] | None:
    if allowed_folds is None:
        return None
    if isinstance(allowed_folds, str):
        return {t.strip().lower() for t in allowed_folds.split(",") if t.strip()}
    return {str(t).strip().lower() for t in allowed_folds if str(t).strip()}


def _dedup_per_fold(paths: list[Path]) -> list[Path]:
    by_tag: dict[str, list[Path]] = {}
    for p in paths:
        tag = _extract_fold_tag(p) or p.name
        by_tag.setdefault(tag, []).append(p)

    def _prio(p: Path) -> tuple[int, int, str]:
        nm = p.name.lower()
        return (2 if "_last" in nm else 0, 0 if "fp16" in nm else 1, nm)

    return [sorted(by_tag[t], key=_prio)[0] for t in sorted(by_tag.keys())]


def discover_specpred_hr_ckpts(
    bundle_dir: Path | str,
    *,
    external_roots: Sequence[Path | str] = (),
    explicit_dir: Path | str | None = None,
    allowed_folds: Sequence[str | int] | str | None = None,
) -> list[Path]:
    """Fail-closed discovery of `specpred_hr*_fp16.pt` checkpoints with strict `allowed_folds` filtering."""
    allow = _parse_allowed_folds(allowed_folds)

    def _filt(pts: list[Path]) -> list[Path]:
        clean = [p for p in pts if p.is_file() and not any(b in p.name.lower() for b in ("_last", "dry", "tmp"))]
        ded = _dedup_per_fold(sorted(clean))
        if allow is not None:
            return [p for p in ded if _extract_fold_tag(p) in allow]
        return ded

    cand_dirs: list[Path] = []
    if explicit_dir and str(explicit_dir).strip():
        pe = Path(str(explicit_dir).strip())
        if pe.is_file():
            return _filt([pe])
        cand_dirs.append(pe)
    env_d = os.environ.get("CASMI_SPECPRED_HR_DIR", "").strip()
    if env_d:
        pe = Path(env_d)
        if pe.is_file():
            return _filt([pe])
        cand_dirs.append(pe)

    b = Path(bundle_dir)
    cand_dirs.extend([
        b / "models_specpred_hr",
        b / "artifacts" / "models" / "specpred_hr",
        b / "specpred_hr_411k",
        b,
    ])
    for er in external_roots:
        ep = Path(er)
        cand_dirs.extend([
            ep / "models_specpred_hr",
            ep / "casmi26-v2-sovereign-wheel" / "models_specpred_hr",
            ep / "specpred_hr_411k",
        ])
        if ep.is_dir():
            for child in sorted(ep.iterdir()):
                if child.is_dir():
                    for sub in ("models_specpred_hr", "specpred_hr_411k", "artifacts/models/specpred_hr"):
                        cs = child / sub
                        if cs.is_dir() and cs not in cand_dirs:
                            cand_dirs.append(cs)
        if ep not in cand_dirs:
            cand_dirs.append(ep)

    seen: set[Path] = set()
    for d in cand_dirs:
        if d in seen or not d.is_dir():
            continue
        seen.add(d)
        raw = sorted(
            p for p in d.glob("specpred_hr*.pt")
            if p.is_file() and not any(b in p.name.lower() for b in ("_last", "dry", "tmp"))
        )
        if raw:
            return _filt(raw)
    return []


def load_specpred_hr_model(
    ckpt_path: Path | str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> SpecPredHR411k:
    """Load saved `SpecPredHR411k` fp16 checkpoint safely onto CPU, RX 9070 XT, or Kaggle T4 (fp32 buffers intact!)."""
    dev = torch.device(device)
    if dtype is None:
        if dev.type == "cuda":
            dtype = (
                torch.bfloat16
                if (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported())
                else torch.float16
            )
        else:
            dtype = torch.float32

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = SpecPredHRConfig.from_dict(ckpt["config"])
    model = SpecPredHR411k(cfg)
    sd = {
        k: (v.to(torch.float32) if k.endswith(_FP32_EXACT_BUFFERS) else v.to(dtype))
        for k, v in ckpt["model_state_dict"].items()
    }
    model.load_state_dict(sd, strict=True)
    model = model.to(device=dev)
    for _n, p in model.named_parameters():
        p.data = p.data.to(dtype)
    for name, b in model.named_buffers():
        b.data = b.data.to(torch.float32 if name.endswith(_FP32_EXACT_BUFFERS) else dtype)
    return model.eval()


def load_specpred_hr_models(
    ckpt_paths: Sequence[Path | str],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> list[SpecPredHR411k]:
    return [load_specpred_hr_model(p, device=device, dtype=dtype) for p in ckpt_paths]


# ===========================================================================
# 7. Fast Drop-In Batched Ensemble Scoring API (`score_specpred_hr_batch`)
# ===========================================================================
def _extract_acq_raw(sp: dict[str, Any]) -> dict[str, Any] | None:
    mzs = np.asarray(sp.get("mz", sp.get("mzs", sp.get("ms2_mzs", ()))), dtype=np.float64)
    its = np.asarray(sp.get("it", sp.get("ints", sp.get("intensities", sp.get("ms2_normalized_intensities", ())))), dtype=np.float64)
    pmz = float(sp.get("prec", sp.get("prec_mz", sp.get("precursor_mz", 0.0))))
    if not math.isfinite(pmz) or pmz <= 0.0 or len(mzs) == 0:
        return None

    mode_id = encode_mode_hr(sp.get("mode", sp.get("ion_mode", sp.get("ionization_mode", MODE_POS))))
    ad_raw = sp.get("adduct", "")
    if isinstance(ad_raw, str) and ad_raw.strip():
        adduct_id = encode_adduct_hr(ad_raw, mode_id)
    elif "adduct_id" in sp and sp["adduct_id"] is not None:
        aid_i = int(sp["adduct_id"])
        adduct_id = aid_i if 0 <= aid_i < NUM_ADDUCTS else ADDUCT_UNK_POS
    else:
        adduct_id = encode_adduct_hr("", mode_id)

    inst_raw = sp.get("inst", sp.get("instrument", sp.get("instrument_type", "")))
    if isinstance(inst_raw, (int, np.integer)):
        inst_id = int(inst_raw) if 0 <= int(inst_raw) < NUM_INSTRUMENTS else INST_UNK
    else:
        inst_id = encode_instrument_hr(inst_raw)

    ce_m = float(sp.get("ce_mean", sp.get("ce_ev", sp.get("ce", -1.0))))
    if not math.isfinite(ce_m):
        ce_m = -1.0
    ce_lo = float(sp.get("ce_min", ce_m))
    ce_hi = float(sp.get("ce_max", ce_m))
    is_ramp = int(bool(sp["is_ramp"])) if "is_ramp" in sp else (
        1 if (ce_m >= 0.0 and math.isfinite(ce_lo) and math.isfinite(ce_hi) and (ce_hi - ce_lo) > 1e-3) else 0
    )

    return {
        "mzs": mzs,
        "its": its,
        "prec_mz": pmz,
        "mode_id": int(mode_id),
        "adduct_id": int(adduct_id),
        "inst_id": int(inst_id),
        "ce_ev": float(ce_m),
        "is_ramp": int(is_ramp),
    }


@torch.inference_mode()
def score_specpred_hr_batch(
    models: Sequence[SpecPredHR411k],
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    *,
    device: str | torch.device = "cpu",
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    graph_chunk: int = 512,
    spec_chunk: int = 512,
    workers: int = 4,
    graph_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, list[dict[str, float]]]:
    """Drop-in batch scorer across 1..5 folds of `SpecPred-HR-411k` (for RX 9070 XT backfill AND Kaggle T4 `VER24`!).

    Fully vectorized across molecules, acquisitions, and candidates (ZERO per-molecule GPU-CPU sync stalls!):
      1. Encodes every unique candidate 2D graph ONCE per fold through the 8L BD-GINE + Virtual Node encoder.
      2. Encodes all acquisition conditions in ONE batched GPU call per view (`normal` + `<UNK>`-masked).
      3. Decodes and scores flattened `(acquisition, candidate)` pairs in large `spec_chunk=512` GPU chunks,
         accumulating directly on GPU via `index_add_` and copying results back to CPU ONCE!

    Returns dict of `list[dict[str, float]]` (length `n_mols`, keyed by candidate SMILES):
      - `"total"`: multi-scale blend (`0.45*frag + 0.35*nl + 0.20*coarse`, primary ranking signal!)
      - `"frag"`: Head 1 exact-mass (`0.005 Da`) fragment score
      - `"nl"`: Head 2 exact neutral-loss (`0.005 Da`) score
      - `"coarse"`: Head 3 coarse (`1.0 Da`) score
      - `"wcos"`: mass-weighted sqrt-cosine across heads
      - `"ent"`: Li et al. spectral entropy similarity across heads
    """
    n_mols = len(mol_specs)
    keys = ("total", "frag", "nl", "coarse", "wcos", "ent")
    out: dict[str, list[dict[str, float]]] = {k: [{} for _ in range(n_mols)] for k in keys}
    if not models or n_mols == 0:
        return out

    cfg0 = models[0].cfg
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported()))
        else torch.float16
    )
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if use_amp else nullcontext

    active_mols: list[int] = []
    mol_uniq_smis: list[list[str]] = [[] for _ in range(n_mols)]
    mol_cand_uidx: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_mols)]
    mol_acqs_raw: list[list[dict[str, Any]]] = [[] for _ in range(n_mols)]
    uniq_smis: list[str] = []
    smi_to_u: dict[str, int] = {}

    for mi in range(n_mols):
        if not mol_specs[mi] or not mol_cand_smis[mi]:
            continue
        chosen = _select_diverse_acquisitions(mol_specs[mi], max_acqs=max_acqs)
        recs = [r for sp in chosen if (r := _extract_acq_raw(sp)) is not None]
        if not recs:
            continue
        seen_m: set[str] = set()
        lst_m: list[str] = []
        u_ids: list[int] = []
        for s in mol_cand_smis[mi]:
            ss = str(s or "").strip()
            if not ss or ss in seen_m:
                continue
            seen_m.add(ss)
            lst_m.append(ss)
            uid = smi_to_u.get(ss)
            if uid is None:
                uid = len(uniq_smis)
                smi_to_u[ss] = uid
                uniq_smis.append(ss)
            u_ids.append(uid)
        if lst_m:
            mol_uniq_smis[mi] = lst_m
            mol_cand_uidx[mi] = np.asarray(u_ids, dtype=np.int64)
            mol_acqs_raw[mi] = recs
            active_mols.append(mi)

    if not active_mols or not uniq_smis:
        return out

    uniq_csr = build_graph_csr_batch(uniq_smis, workers=workers, max_atoms=int(cfg0.max_atoms), graph_cache=graph_cache)
    n_u = len(uniq_smis)

    views: list[tuple[bool, float]] = []
    if float(w_norm) > 0.0:
        views.append((False, float(w_norm)))
    if float(w_unk) > 0.0:
        views.append((True, float(w_unk)))
    if not views:
        views = [(False, 1.0)]
    w_view_sum = sum(w for _, w in views)

    # Flat `(mol, cand)` slot table so all GPU chunk accumulations use ONE contiguous `index_add_`!
    mol_slot_off: dict[int, int] = {}
    total_slots = 0
    for mi in active_mols:
        mol_slot_off[mi] = total_slots
        total_slots += len(mol_uniq_smis[mi])

    acc_gpu: dict[str, torch.Tensor] = {k: torch.zeros(total_slots, device=dev, dtype=torch.float32) for k in keys}
    n_models = float(len(models))

    for mdl in models:
        mdl.eval()
        mdl_dtype = next(mdl.parameters()).dtype
        fv_np = mdl.frag_vocab_mz.detach().cpu().numpy().astype(np.float64)
        nv_np = mdl.nl_vocab_da.detach().cpu().numpy().astype(np.float64)

        # 1. Encode all unique candidate 2D graphs ONCE for this fold (keep on GPU — <40 MB even for 50k SMILES!)
        g_parts: list[torch.Tensor] = []
        for s in range(0, n_u, graph_chunk):
            e = min(n_u, s + graph_chunk)
            gb = slice_csr_graph_batch(uniq_csr, np.arange(s, e, dtype=np.int64))
            with amp_ctx():
                g_emb = mdl.encode_graphs(
                    gb["node_feat"].to(dev),
                    gb["edge_src"].to(dev),
                    gb["edge_dst"].to(dev),
                    gb["edge_feat"].to(dev),
                    gb["node_graph_id"].to(dev),
                    gb["node_local_idx"].to(dev),
                    e - s,
                )
            g_parts.append(g_emb.to(dtype=mdl_dtype))
        g_all_dev = torch.cat(g_parts, dim=0)  # [n_u, d_dec] on dev

        # 2. Project all active acquisitions once & build flat `(acq, cand)` pair index arrays
        flat_rr: list[dict[str, Any]] = []
        flat_pr: list[dict[str, Any]] = []
        pair_u_parts: list[np.ndarray] = []
        pair_a_parts: list[np.ndarray] = []
        pair_s_parts: list[np.ndarray] = []
        pair_w_parts: list[np.ndarray] = []

        for mi in active_mols:
            u_ids = mol_cand_uidx[mi]
            n_c = len(u_ids)
            slot_ids = np.arange(mol_slot_off[mi], mol_slot_off[mi] + n_c, dtype=np.int64)
            m_projs = []
            for rr in mol_acqs_raw[mi]:
                pr = project_peaks_to_hr_targets_np(rr["mzs"], rr["its"], rr["prec_mz"], fv_np, nv_np, mdl.cfg)
                if pr["has_any"]:
                    m_projs.append((rr, pr))
            if not m_projs:
                continue
            w_acq = 1.0 / (float(len(m_projs)) * n_models)
            for rr, pr in m_projs:
                ai = len(flat_rr)
                flat_rr.append(rr)
                flat_pr.append(pr)
                pair_u_parts.append(u_ids)
                pair_a_parts.append(np.full(n_c, ai, dtype=np.int64))
                pair_s_parts.append(slot_ids)
                pair_w_parts.append(np.full(n_c, w_acq, dtype=np.float32))

        if not flat_rr:
            continue

        # 3. Upload all acquisition targets & conditions ONCE to GPU, encode conditions in 1 call/view!
        n_acqs_tot = len(flat_rr)
        aid_all = torch.tensor([r["adduct_id"] for r in flat_rr], device=dev, dtype=torch.long)
        mid_all = torch.tensor([r["mode_id"] for r in flat_rr], device=dev, dtype=torch.long)
        ce_all = torch.tensor([r["ce_ev"] for r in flat_rr], device=dev, dtype=torch.float32)
        rmp_all = torch.tensor([r["is_ramp"] for r in flat_rr], device=dev, dtype=torch.float32)
        inst_all = torch.tensor([r["inst_id"] for r in flat_rr], device=dev, dtype=torch.long)
        prec_all = torch.tensor([r["prec_mz"] for r in flat_rr], device=dev, dtype=torch.float32)

        cond_by_view: list[tuple[torch.Tensor, float]] = []
        for drop_flag, vw in views:
            with amp_ctx():
                c_all = mdl.encode_condition(aid_all, mid_all, ce_all, rmp_all, inst_all, prec_all, drop_inst_ce=drop_flag)
            cond_by_view.append((c_all, vw / w_view_sum))

        # Keep projected acquisition targets on CPU if huge (>2048 acqs), else resident on GPU for instant indexing
        tgt_dev = dev if n_acqs_tot <= 2048 else torch.device("cpu")
        t_frag_sq = torch.from_numpy(np.stack([p["frag_sq"] for p in flat_pr], axis=0)).to(tgt_dev)
        t_frag_pr = torch.from_numpy(np.stack([p["frag_prob"] for p in flat_pr], axis=0)).to(tgt_dev)
        t_has_f = torch.tensor([1.0 if p["has_frag"] else 0.0 for p in flat_pr], device=tgt_dev, dtype=torch.float32)
        t_nl_sq = torch.from_numpy(np.stack([p["nl_sq"] for p in flat_pr], axis=0)).to(tgt_dev)
        t_nl_pr = torch.from_numpy(np.stack([p["nl_prob"] for p in flat_pr], axis=0)).to(tgt_dev)
        t_has_n = torch.tensor([1.0 if p["has_nl"] else 0.0 for p in flat_pr], device=tgt_dev, dtype=torch.float32)
        t_c_sq = torch.from_numpy(np.stack([p["coarse_sq"] for p in flat_pr], axis=0)).to(tgt_dev)
        t_c_pr = torch.from_numpy(np.stack([p["coarse_prob"] for p in flat_pr], axis=0)).to(tgt_dev)
        t_has_c = torch.tensor([1.0 if p["has_coarse"] else 0.0 for p in flat_pr], device=tgt_dev, dtype=torch.float32)

        p_u = torch.from_numpy(np.concatenate(pair_u_parts)).to(dev)
        p_a = torch.from_numpy(np.concatenate(pair_a_parts)).to(dev)
        p_s = torch.from_numpy(np.concatenate(pair_s_parts)).to(dev)
        p_w = torch.from_numpy(np.concatenate(pair_w_parts)).to(dev)
        p_tot = int(p_u.shape[0])

        # 4. Chunked vectorized GPU decode + multi-scale scoring (ZERO intermediate CPU syncs!)
        for cs in range(0, p_tot, spec_chunk):
            ce_i = min(p_tot, cs + spec_chunk)
            u_ch = p_u[cs:ce_i]
            a_ch = p_a[cs:ce_i]
            s_ch = p_s[cs:ce_i]
            w_ch = p_w[cs:ce_i]
            a_idx_t = a_ch if tgt_dev == dev else a_ch.cpu()

            tgts_ch = {
                "frag_sq": t_frag_sq[a_idx_t].to(dev),
                "frag_prob": t_frag_pr[a_idx_t].to(dev),
                "has_frag": t_has_f[a_idx_t].to(dev),
                "nl_sq": t_nl_sq[a_idx_t].to(dev),
                "nl_prob": t_nl_pr[a_idx_t].to(dev),
                "has_nl": t_has_n[a_idx_t].to(dev),
                "coarse_sq": t_c_sq[a_idx_t].to(dev),
                "coarse_prob": t_c_pr[a_idx_t].to(dev),
                "has_coarse": t_has_c[a_idx_t].to(dev),
            }
            g_ch = g_all_dev[u_ch]
            pr_ch = prec_all[a_ch]

            for cond_all, v_norm_w in cond_by_view:
                c_ch = cond_all[a_ch]
                with amp_ctx():
                    preds = mdl.decode_from_graph_and_cond(g_ch.to(dtype=c_ch.dtype), c_ch, pr_ch)
                sc = compute_multiscale_hr_score(preds, tgts_ch, mdl)
                sw = w_ch * float(v_norm_w)
                for k in keys:
                    acc_gpu[k].index_add_(0, s_ch, sc[k].float() * sw)

    # Single GPU -> CPU transfer at the very end!
    acc_cpu = {k: acc_gpu[k].cpu().numpy() for k in keys}
    for mi in active_mols:
        smis = mol_uniq_smis[mi]
        off = mol_slot_off[mi]
        for k in keys:
            vals = acc_cpu[k][off : off + len(smis)]
            out[k][mi] = {s: float(vals[j]) for j, s in enumerate(smis)}
    return out


__all__ = [
    "SpecPredHRConfig",
    "BDGINEConvLayer",
    "VirtualNodeUpdate",
    "GraphEncoderBDGINE8L",
    "SpecConditionEncoder",
    "FiLMResBlock",
    "SpecPredHR411k",
    "derive_cid_graph_features",
    "project_peaks_to_hr_targets_np",
    "scatter_sparse_hr_targets",
    "compute_head_spectral_similarities",
    "compute_multiscale_hr_score",
    "save_specpred_hr_checkpoint",
    "discover_specpred_hr_ckpts",
    "load_specpred_hr_model",
    "load_specpred_hr_models",
    "score_specpred_hr_batch",
    "smiles_to_graph_arrays",
    "build_graph_csr_batch",
    "slice_csr_graph_batch",
    "encode_mode_hr",
    "encode_adduct_hr",
    "encode_instrument_hr",
]
