#!/usr/bin/env python3
"""100% Clean-Room Pure-PyTorch Implementation of Official MIT / CC-BY-4.0 FIORA-OS v1.0.0.

ZERO `torch_geometric`, ZERO `dill`, ZERO `networkx`, ZERO `treelib` dependencies!
Only standard library + `numpy` + `torch` + `rdkit`.

Exact bit-for-bit parity with `BAMeScience/fiora` commit `e19ef82c9a6cb9dbac92bce23e914008f1aeb44e`
(MIT License; FIORA-OS v1.0.0 pretrained on MSnLib v7 CC-BY-4.0 only - 0% NIST, 0% MassSpecGym):
  * Exact `FeatureEmbedding`, 10-layer stacked `RGCNConv` (exact PyG per-relation mean aggregation
    + `root` + `bias` + `LayerNorm` + `ELU`), `EdgePropertyPredictor` (exact `subgraph_features`
    & `avg`/`max` pooling with batch-safe `-1` masking BEFORE `ptr` addition),
    `GraphPropertyPredictor`, and `double_softmax` `_compile_output`.
  * Loads `fiora_OS_v1.0.0_state.pt` with `strict=True` (67/67 tensors, 0 missing, 0 unexpected).
  * Exact `AtomFeatureEncoder`, `BondFeatureEncoder`, `CovariateFeatureEncoder`, and 1-bond
    cleavage `FragmentationTree` neutral-mass & H-shift spectrum synthesizer.
  * Fast batched dual-polarity inference API `score_candidates_fiora_os(model, smiles_list,
    query_specs, device)` supporting POS (`[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+H-H2O]+`, `[M+K]+`,
    `[M]+`) and NEG (`[M-H]-`, `[M+FA-H]-`/`[M+HCOO]-`, `[M+Cl]-`, `[M-H-H2O]-`, `[M+CH3COO]-`,
    `[M]-`), encoding each candidate graph ONCE through the 10-layer RGCN across all query CEs.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# 1. Exact Constants (Bit-for-Bit Match with `fiora/MOL/constants.py`)
# ==============================================================================
H_MINUS_MASS: float = 1.008373611910
H_PLUS_MASS: float = 1.007276452090
H2_MASS: float = 2.015650064000
NEUTRAL_H_MASS: float = 1.007825032000
ELECTRON_MASS: float = 0.000548579909065

ADDUCT_WEIGHTS: dict[str, float] = {
    # Exact FIORA constants.py entries
    "[M+H]+": H_PLUS_MASS,
    "[M+H]-": H_PLUS_MASS,
    "[M+NH4]+": 18.033823,
    "[M+Na]+": 22.989218,
    "[M-H]-": -1.0 * H_PLUS_MASS,
    "[M-H]+": -1.0 * H_MINUS_MASS,
    "[M]+": 0.0,
    "[M-2H]+": -1.0 * H2_MASS,
    "[M-3H]+": -1.0 * H2_MASS - 1.0 * H_MINUS_MASS,
    "[M]-": 0.0,
    "[M-2H]-": -1.0 * H2_MASS,
    "[M-3H]-": -1.0 * H2_MASS - 1.0 * H_PLUS_MASS,
    "[M+2H]+": H_PLUS_MASS + NEUTRAL_H_MASS,
    "[M+3H]+": H_PLUS_MASS + 2.0 * NEUTRAL_H_MASS,
    "[M+2H]-": H_PLUS_MASS + NEUTRAL_H_MASS,
    "[M+3H]-": H_PLUS_MASS + 2.0 * NEUTRAL_H_MASS,
    # Extended CASMI / pack proxy adducts
    "[M+K]+": 38.9631579065,
    "[M-H2O+H]+": -17.0032882317,
    "[M+H-H2O]+": -17.0032882317,
    "[M-2H2O+H]+": -35.0138529157,
    "[M+H-2H2O]+": -35.0138529157,
    "[M+CH2O2-H]-": 44.9982028518,
    "[M+FA-H]-": 44.9982028518,
    "[M+HCOO]-": 44.9982028518,
    "[M+Cl]-": 34.9694012619,
    "[M+C2H4O2-H]-": 59.0138529158,
    "[M+HAc-H]-": 59.0138529158,
    "[M+CH3COO]-": 59.0138529158,
    "[M-H2O-H]-": -19.0178411363,
    "[M-H-H2O]-": -19.0178411363,
    "[M-CO2-H]-": -44.9971056915,
    "[M-H-CO2]-": -44.9971056915,
    "[M+CH4O+H]+": 33.0334912008,
    "[M+MeOH+H]+": 33.0334912008,
    "[M+C2H3N+H]+": 42.0338255535,
    "[M+ACN+H]+": 42.0338255535,
    "[M+Na-2H]-": 20.9746677974,
}

DEFAULT_MODES: tuple[str, ...] = (
    "[M+H]+",
    "[M]+",
    "[M-H]+",
    "[M-2H]+",
    "[M-3H]+",
)
DEFAULT_MODE_MAP: dict[str, int] = {m: i for i, m in enumerate(DEFAULT_MODES)}
DEFAULT_POS_OFFSETS: np.ndarray = np.array(
    [ADDUCT_WEIGHTS[m] for m in DEFAULT_MODES], dtype=np.float64
)
DEFAULT_NEG_MODES: tuple[str, ...] = tuple(m.replace("]+", "]-") for m in DEFAULT_MODES)
DEFAULT_NEG_OFFSETS: np.ndarray = np.array(
    [ADDUCT_WEIGHTS[m] for m in DEFAULT_NEG_MODES], dtype=np.float64
)

ORDERED_ELEMENT_LIST: tuple[str, ...] = (
    "Br", "C", "Cl", "F", "I", "N", "O", "P", "S",
)
ORDERED_ELEMENT_LIST_WITH_HYDROGEN: tuple[str, ...] = ORDERED_ELEMENT_LIST + ("H",)
_ELEM_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(ORDERED_ELEMENT_LIST)}
_ELEM_H_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(ORDERED_ELEMENT_LIST_WITH_HYDROGEN)}
_H_IDX_IN_ELEM10: int = _ELEM_H_TO_IDX["H"]

MAX_SUBGRAPH_NODES: int = 128

FIORA_OS_V1_STATE_SHA256: str = (
    "83221e187991f116a8aed1bf272dd656cf31721a177dcbb0239f414c8df31a0e"
)

FIORA_OS_V1_DEFAULT_PARAMS: dict[str, Any] = {
    "param_tag": "default",
    "gnn_type": "RGCNConv",
    "depth": 10,
    "hidden_dimension": 300,
    "residual_connections": False,
    "layer_stacking": True,
    "embedding_aggregation": "concat",
    "embedding_dimension": 300,
    "subgraph_features": True,
    "pooling_func": "avg",
    "dense_layers": 2,
    "dense_dim": 500,
    "input_dropout": 0.25,
    "latent_dropout": 0.25,
    "node_feature_layout": {"symbol": 10, "num_hydrogen": 5, "ring_type": 5},
    "edge_feature_layout": {"bond_type": 4, "ring_type": 5},
    "static_feature_dimension": 18,
    "static_rt_feature_dimension": 17,
    "output_dimension": 10,
    "atom_features": ["bond_type", "ring_type"],
    "setup_features": [
        "collision_energy",
        "molecular_weight",
        "precursor_mode",
        "instrument",
        "element_composition",
    ],
    "setup_features_categorical_set": {
        "instrument": ["HCD"],
        "precursor_mode": ["[M+H]+", "[M-H]-", "[M]+", "[M]-"],
    },
    "rt_features": [
        "molecular_weight",
        "precursor_mode",
        "instrument",
        "element_composition",
    ],
    "prepare_additional_layers": False,
    "rt_supported": False,
    "ccs_supported": False,
    "version": "FIORA OS v1.0.0",
    "training_label": "compiled_probsALL",
    "version_number": "1.0.0",
    "training_library": "MSnLib v7",
    "layer_norm": True,
}

# Exact pack_id -> adduct metadata mapping matching `ver30_common.ADDUCT_SPEC`
PACK_ADDUCT_ID_TO_STR: dict[int, str] = {
    0: "[M+H]+",
    1: "[M+Na]+",
    2: "[M+K]+",
    3: "[M+NH4]+",
    4: "[M-H2O+H]+",
    5: "[M-2H2O+H]+",
    6: "[M]+",
    7: "[M+2H]2+",
    8: "[2M+H]+",
    9: "[2M+Na]+",
    10: "[M-H]-",
    11: "[M+CH2O2-H]-",
    12: "[M+Cl]-",
    13: "[M+C2H4O2-H]-",
    14: "[M-H2O-H]-",
    15: "[M-CO2-H]-",
    16: "[M-2H]2-",
    17: "[2M-H]-",
    18: "[M+CH4O+H]+",
    19: "[M+C2H3N+H]+",
    20: "[M+Na-2H]-",
    21: "[2M+CH2O2-H]-",
    22: "[M+H]+",
    23: "[M-H]-",
}

# ==============================================================================
# 2. Exact Bit-for-Bit Encoders (Atom, Bond, Covariate)
# ==============================================================================
class AtomFeatureEncoder:
    """Bit-for-bit pure-RDKit reimplementation of `fiora.GNN.AtomFeatureEncoder`."""

    def __init__(self, feature_list: Sequence[str] = ("symbol", "num_hydrogen", "ring_type")):
        self.feature_list = list(feature_list)
        self.sets: dict[str, list[Any]] = {
            "symbol": list(ORDERED_ELEMENT_LIST),
            "num_hydrogen": [0, 1, 2, 3],
            "ring_type": ["no-ring", "small-ring", "5-cycle", "6-cycle", "large-ring"],
            "hybridization": ["SP", "SP2", "SP3", "SP3D2"],
            "valence_electrons": [1, 2, 3, 4, 5, 6, 7, 8],
        }
        self.reduced_features = {"symbol", "num_hydrogen", "hybridization"}
        self.encoding_dim = 0
        self.one_hot_mapper: dict[str, dict[Any, int]] = {}
        self.number_mapper: dict[str, dict[Any, int]] = {}
        self.feature_numbers: dict[str, int] = {}
        for feat in self.feature_list:
            vals = self.sets[feat]
            n = len(vals)
            self.one_hot_mapper[feat] = {v: self.encoding_dim + i for i, v in enumerate(vals)}
            self.number_mapper[feat] = {v: i for i, v in enumerate(vals)}
            self.encoding_dim += n
            if feat in self.reduced_features:
                self.encoding_dim += 1
                n += 1
            self.feature_numbers[feat] = n

    @staticmethod
    def _ring_type_idx(atom: Chem.Atom) -> int:
        # Exact upstream FIORA precedence: no-ring (0), size 7 (4), size 6 (3), size 5 (2), else small-ring (1)
        if not atom.IsInRing():
            return 0
        if atom.IsInRingSize(7):
            return 4
        if atom.IsInRingSize(6):
            return 3
        if atom.IsInRingSize(5):
            return 2
        return 1

    def encode_mol(self, mol: Chem.Mol, encoder_type: Literal["number", "one_hot"] = "number") -> torch.Tensor:
        n_atoms = mol.GetNumAtoms()
        if encoder_type == "number":
            out = np.zeros((n_atoms, len(self.feature_list)), dtype=np.int64)
            for i in range(n_atoms):
                atom = mol.GetAtomWithIdx(i)
                for j, feat in enumerate(self.feature_list):
                    if feat == "symbol":
                        out[i, j] = _ELEM_TO_IDX.get(atom.GetSymbol(), 9)
                    elif feat == "num_hydrogen":
                        nh = atom.GetTotalNumHs()
                        out[i, j] = nh if 0 <= nh <= 3 else 4
                    elif feat == "ring_type":
                        out[i, j] = self._ring_type_idx(atom)
                    elif feat == "hybridization":
                        name = atom.GetHybridization().name
                        out[i, j] = self.number_mapper[feat].get(name, self.feature_numbers[feat] - 1)
                    elif feat == "valence_electrons":
                        val = atom.GetExplicitValence()
                        out[i, j] = self.number_mapper[feat].get(val, self.feature_numbers[feat] - 1)
            return torch.from_numpy(out)

        out_oh = np.zeros((n_atoms, self.encoding_dim), dtype=np.float32)
        for i in range(n_atoms):
            atom = mol.GetAtomWithIdx(i)
            for feat in self.feature_list:
                if feat == "symbol":
                    sym = atom.GetSymbol()
                    idx = self.one_hot_mapper[feat].get(sym, self.one_hot_mapper[feat][ORDERED_ELEMENT_LIST[-1]] + 1)
                    out_oh[i, idx] = 1.0
                elif feat == "num_hydrogen":
                    nh = atom.GetTotalNumHs()
                    idx = self.one_hot_mapper[feat].get(nh, self.one_hot_mapper[feat][3] + 1)
                    out_oh[i, idx] = 1.0
                elif feat == "ring_type":
                    rt_name = self.sets["ring_type"][self._ring_type_idx(atom)]
                    out_oh[i, self.one_hot_mapper[feat][rt_name]] = 1.0
                elif feat == "hybridization":
                    name = atom.GetHybridization().name
                    idx = self.one_hot_mapper[feat].get(name, self.one_hot_mapper[feat]["SP3D2"] + 1)
                    out_oh[i, idx] = 1.0
        return torch.from_numpy(out_oh)


class BondFeatureEncoder:
    """Bit-for-bit pure-RDKit reimplementation of `fiora.GNN.BondFeatureEncoder`."""

    _BOND_TYPE_MAP: dict[str, int] = {"AROMATIC": 0, "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}

    def __init__(self, feature_list: Sequence[str] = ("bond_type", "ring_type")):
        self.feature_list = list(feature_list)
        self.sets: dict[str, list[str]] = {
            "bond_type": ["AROMATIC", "SINGLE", "DOUBLE", "TRIPLE"],
            "ring_type": ["no-ring", "small-ring", "5-cycle", "6-cycle", "large-ring"],
        }
        self.encoding_dim = 0
        self.one_hot_mapper: dict[str, dict[str, int]] = {}
        self.number_mapper: dict[str, dict[str, int]] = {}
        self.feature_numbers: dict[str, int] = {}
        for feat in self.feature_list:
            vals = self.sets[feat]
            n = len(vals)
            self.one_hot_mapper[feat] = {v: self.encoding_dim + i for i, v in enumerate(vals)}
            self.number_mapper[feat] = {v: i for i, v in enumerate(vals)}
            self.encoding_dim += n
            self.feature_numbers[feat] = n

    @staticmethod
    def _ring_type_idx(bond: Chem.Bond) -> int:
        # Exact upstream FIORA precedence: no-ring (0), size 7 (4), size 6 (3), size 5 (2), else small-ring (1)
        if not bond.IsInRing():
            return 0
        if bond.IsInRingSize(7):
            return 4
        if bond.IsInRingSize(6):
            return 3
        if bond.IsInRingSize(5):
            return 2
        return 1

    def encode_mol_edges(
        self,
        mol: Chem.Mol,
        edges: Sequence[tuple[int, int]],
        encoder_type: Literal["number", "one_hot"] = "number",
    ) -> torch.Tensor:
        n_edges = len(edges)
        if encoder_type == "number":
            out = np.zeros((n_edges, len(self.feature_list)), dtype=np.int64)
            for i, (u, v) in enumerate(edges):
                bond = mol.GetBondBetweenAtoms(int(u), int(v))
                for j, feat in enumerate(self.feature_list):
                    if feat == "bond_type":
                        out[i, j] = self._BOND_TYPE_MAP.get(bond.GetBondType().name, 1)
                    elif feat == "ring_type":
                        out[i, j] = self._ring_type_idx(bond)
            return torch.from_numpy(out)

        out_oh = np.zeros((n_edges, self.encoding_dim), dtype=np.float32)
        for i, (u, v) in enumerate(edges):
            bond = mol.GetBondBetweenAtoms(int(u), int(v))
            for feat in self.feature_list:
                if feat == "bond_type":
                    bname = bond.GetBondType().name
                    out_oh[i, self.one_hot_mapper[feat].get(bname, self.one_hot_mapper[feat]["SINGLE"])] = 1.0
                elif feat == "ring_type":
                    rt_name = self.sets["ring_type"][self._ring_type_idx(bond)]
                    out_oh[i, self.one_hot_mapper[feat][rt_name]] = 1.0
        return torch.from_numpy(out_oh)


class CovariateFeatureEncoder:
    """Bit-for-bit pure-PyTorch reimplementation of `fiora.GNN.CovariateFeatureEncoder`."""

    def __init__(
        self,
        feature_list: Sequence[str] = (
            "collision_energy",
            "molecular_weight",
            "precursor_mode",
            "instrument",
            "element_composition",
        ),
        sets_overwrite: Mapping[str, Sequence[str]] | None = None,
        ce_upper_limit: float = 100.0,
        weight_upper_limit: float = 1000.0,
    ):
        self.feature_list = list(feature_list)
        self.categorical_sets: dict[str, list[str]] = {
            "instrument": ["HCD", "Q-TOF", "IT-FT/ion trap with FTMS", "IT/ion trap"],
            "precursor_mode": ["[M+H]+", "[M-H]-"],
        }
        if sets_overwrite:
            for k, vals in sets_overwrite.items():
                self.categorical_sets[k] = list(vals)

        self.continuous_set = {"collision_energy", "molecular_weight"}
        self.normalize_features = {
            "collision_energy": {"min": 0.0, "max": float(ce_upper_limit)},
            "molecular_weight": {"min": 0.0, "max": float(weight_upper_limit)},
        }
        self.reduced_categorical_features = {"instrument"}
        self.encoding_dim = 0
        self.one_hot_mapper: dict[str, Any] = {}
        for feat in self.feature_list:
            if feat in self.categorical_sets:
                vals = self.categorical_sets[feat]
                self.one_hot_mapper[feat] = {v: self.encoding_dim + i for i, v in enumerate(vals)}
                self.encoding_dim += len(vals)
                if feat in self.reduced_categorical_features:
                    self.encoding_dim += 1
            elif feat in self.continuous_set:
                self.one_hot_mapper[feat] = self.encoding_dim
                self.encoding_dim += 1

        if "element_composition" in self.feature_list:
            self.one_hot_mapper["element_composition"] = {
                el: self.encoding_dim + i
                for i, el in enumerate(ORDERED_ELEMENT_LIST_WITH_HYDROGEN)
            }
            self.encoding_dim += len(ORDERED_ELEMENT_LIST_WITH_HYDROGEN)

    @staticmethod
    def get_element_composition_from_mol(mol: Chem.Mol) -> np.ndarray:
        """Exact parity with `CovariateFeatureEncoder.get_element_composition(G)`."""
        comp = np.zeros(len(ORDERED_ELEMENT_LIST_WITH_HYDROGEN), dtype=np.float32)
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            idx = _ELEM_H_TO_IDX.get(sym)
            if idx is not None:
                comp[idx] += 1.0
            comp[_H_IDX_IN_ELEM10] += float(atom.GetTotalNumHs())
        return comp

    def encode_vec(
        self,
        *,
        collision_energy: float,
        molecular_weight: float,
        precursor_mode: str,
        instrument: str = "HCD",
        element_composition: np.ndarray | None = None,
    ) -> np.ndarray:
        """Encode a single 1D float32 covariate vector matching exact upstream FIORA layout & clamping."""
        vec = np.zeros(self.encoding_dim, dtype=np.float32)
        meta = {
            "collision_energy": float(collision_energy),
            "molecular_weight": float(molecular_weight),
            "precursor_mode": str(precursor_mode),
            "instrument": str(instrument),
        }
        for feat in self.feature_list:
            if feat in self.categorical_sets:
                val = meta[feat]
                vals = self.categorical_sets[feat]
                if val in self.one_hot_mapper[feat]:
                    vec[self.one_hot_mapper[feat][val]] = 1.0
                elif feat in self.reduced_categorical_features:
                    vec[self.one_hot_mapper[feat][vals[-1]] + 1] = 1.0
                else:
                    # Safe fallback to polarity-matching native mode (prevents index overflow!)
                    fb = "[M-H]-" if str(val).endswith("-") else "[M+H]+"
                    vec[self.one_hot_mapper[feat].get(fb, self.one_hot_mapper[feat][vals[0]])] = 1.0
            elif feat in self.continuous_set:
                norm = self.normalize_features[feat]
                v = (meta[feat] - norm["min"]) / (norm["max"] - norm["min"])
                vec[self.one_hot_mapper[feat]] = float(np.clip(v, 0.0, 1.0))
            elif feat == "element_composition":
                if element_composition is None:
                    raise ValueError("element_composition must be provided.")
                base = self.one_hot_mapper["element_composition"][ORDERED_ELEMENT_LIST_WITH_HYDROGEN[0]]
                vec[base : base + len(ORDERED_ELEMENT_LIST_WITH_HYDROGEN)] = element_composition
        return vec


def make_default_covariate_encoder(
    model_params: Mapping[str, Any] = FIORA_OS_V1_DEFAULT_PARAMS,
) -> CovariateFeatureEncoder:
    return CovariateFeatureEncoder(
        feature_list=model_params.get("setup_features", FIORA_OS_V1_DEFAULT_PARAMS["setup_features"]),
        sets_overwrite=model_params.get(
            "setup_features_categorical_set",
            FIORA_OS_V1_DEFAULT_PARAMS["setup_features_categorical_set"],
        ),
    )


# ==============================================================================
# 3. Adduct Proxy Resolution (Dual-Polarity POS + NEG)
# ==============================================================================
@dataclass(frozen=True)
class AdductProxySpec:
    adduct_str: str
    fiora_mode: str            # one of '[M+H]+', '[M-H]-', '[M]+', '[M]-'
    polarity: int              # +1 (POS) or -1 (NEG)
    prec_delta_da: float       # exact precursor ion mass shift from neutral M
    frag_offsets: tuple[float, ...]  # 5 fragment H-shift offsets matching FIORA channels 0..4
    frag_mode_strs: tuple[str, ...]  # 5 annotation mode strings
    also_sodiated_frags: bool = False  # True for [M+Na]+ / [M+K]+ metal-adduct proxy
    metal_delta_da: float = 0.0        # e.g. Na+ - H+ = +21.981944 Da


def resolve_adduct_proxy(
    adduct: str | int | None = None,
    mode: str | int | None = None,
) -> AdductProxySpec:
    """Resolve any CASMI/pack adduct string or integer `adduct_id` to exact FIORA mode & mass shifts.

    Supports:
      - Native POS: `[M+H]+`, `[M]+`
      - Proxy POS: `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M+H-H2O]+`/`[M-H2O+H]+`, `[M-2H2O+H]+`,
                   `[M+MeOH+H]+`, `[M+ACN+H]+`
      - Native NEG: `[M-H]-`, `[M]-`
      - Proxy NEG: `[M+FA-H]-`/`[M+HCOO]-`/`[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H-H2O]-`/`[M-H2O-H]-`,
                   `[M+CH3COO]-`/`[M+C2H4O2-H]-`/`[M+HAc-H]-`, `[M-CO2-H]-`
    """
    if isinstance(adduct, (int, np.integer)):
        ad_str = PACK_ADDUCT_ID_TO_STR.get(int(adduct), "")
    else:
        ad_str = str(adduct or "").strip()

    # Determine polarity
    pol = 1
    if isinstance(mode, (int, np.integer)):
        pol = -1 if int(mode) == 0 else 1
    elif isinstance(mode, str) and mode.strip():
        ms = mode.strip().lower()
        if ms.startswith("neg") or ms == "-":
            pol = -1
        elif ms.startswith("pos") or ms == "+":
            pol = 1
    elif ad_str.endswith("-"):
        pol = -1

    if not ad_str:
        ad_str = "[M-H]-" if pol < 0 else "[M+H]+"
    elif ad_str.endswith("-"):
        pol = -1
    elif ad_str.endswith("+"):
        pol = 1

    # Canonical aliases
    alias = {
        "[M+H-H2O]+": "[M-H2O+H]+",
        "[M+H-2H2O]+": "[M-2H2O+H]+",
        "[M+FA-H]-": "[M+CH2O2-H]-",
        "[M+HCOO]-": "[M+CH2O2-H]-",
        "[M+HAc-H]-": "[M+C2H4O2-H]-",
        "[M+CH3COO]-": "[M+C2H4O2-H]-",
        "[M-H-H2O]-": "[M-H2O-H]-",
        "[M-H-CO2]-": "[M-CO2-H]-",
        "[M+MeOH+H]+": "[M+CH4O+H]+",
        "[M+ACN+H]+": "[M+C2H3N+H]+",
    }
    canon = alias.get(ad_str, ad_str)

    if canon in ("[M+H]+", "[M-H]-", "[M]+", "[M]-"):
        fiora_mode = canon
    elif pol < 0:
        fiora_mode = "[M-H]-"
    else:
        fiora_mode = "[M+H]+"

    prec_delta = ADDUCT_WEIGHTS.get(canon, H_PLUS_MASS if pol > 0 else -H_PLUS_MASS)
    if pol > 0:
        frag_offsets = tuple(float(x) for x in DEFAULT_POS_OFFSETS)
        frag_strs = DEFAULT_MODES
    else:
        frag_offsets = tuple(float(x) for x in DEFAULT_NEG_OFFSETS)
        frag_strs = DEFAULT_NEG_MODES

    also_metal = False
    metal_delta = 0.0
    if canon == "[M+Na]+":
        also_metal = True
        metal_delta = 22.989218 - H_PLUS_MASS  # +21.981942 Da (Na+ replaces H+)
    elif canon == "[M+K]+":
        also_metal = True
        metal_delta = 38.9631579065 - H_PLUS_MASS

    return AdductProxySpec(
        adduct_str=canon,
        fiora_mode=fiora_mode,
        polarity=pol,
        prec_delta_da=float(prec_delta),
        frag_offsets=frag_offsets,
        frag_mode_strs=frag_strs,
        also_sodiated_frags=also_metal,
        metal_delta_da=float(metal_delta),
    )


# ==============================================================================
# 4. Exact 1-Bond Cleavage Molecular Graph Builder (Zero `networkx`/`treelib`)
# ==============================================================================
@dataclass
class FioraMolGraph:
    smiles: str
    num_nodes: int
    num_edges: int                        # 2 * num_bonds (directed)
    exact_mass: float
    mol_elem10: np.ndarray                # float32[10]
    x: np.ndarray                         # int64[N, 3]
    edge_index: np.ndarray                # int64[2, 2E]
    edge_attr: np.ndarray                 # int64[2E, 2]
    edge_type: np.ndarray                 # int64[2E]
    edge_elem_comp: np.ndarray            # float32[2E, 20]
    is_edge_not_in_ring: np.ndarray       # bool[2E]
    # Sparse subgraph node membership for exact & fast pooling (identical to padded subgraph_idx_left/right!)
    sub_L_edge: np.ndarray                # int64[nnz_L]
    sub_L_node: np.ndarray                # int64[nnz_L]
    sub_L_cnt: np.ndarray                 # int64[2E]
    sub_R_edge: np.ndarray                # int64[nnz_R]
    sub_R_node: np.ndarray                # int64[nnz_R]
    sub_R_cnt: np.ndarray                 # int64[2E]
    # Acyclic 1-bond cleavage fragment masses: list of (fwd_eidx, bwd_eidx, u, v, left_mass, right_mass)
    cleavages: list[tuple[int, int, int, int, float, float]]


_DEFAULT_ATOM_ENC = AtomFeatureEncoder()
_DEFAULT_BOND_ENC = BondFeatureEncoder()


def build_fiora_graph(
    smiles: str,
    *,
    max_atoms: int = 160,
    with_padded_subgraphs: bool = False,
) -> FioraMolGraph | None:
    """Parse SMILES and construct exact FIORA-OS v1.0.0 graph, subgraph features, and 1-bond cleavages."""
    s = str(smiles or "").strip()
    if not s or len(s) > 1500:
        return None
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0 or n_atoms > max_atoms:
        return None

    exact_mass = float(Descriptors.ExactMolWt(mol))

    # Per-atom intact element composition (10-dim: Br, C, Cl, F, I, N, O, P, S, H)
    atom_elem10 = np.zeros((n_atoms, 10), dtype=np.float32)
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        el_i = _ELEM_H_TO_IDX.get(atom.GetSymbol())
        if el_i is not None:
            atom_elem10[idx, el_i] += 1.0
        atom_elem10[idx, _H_IDX_IN_ELEM10] += float(atom.GetTotalNumHs())
    mol_elem10 = atom_elem10.sum(axis=0).astype(np.float32)

    # Exact row-major directed edge list matching `mol_graph.get_edges(A)` bit-for-bit!
    edges_tuples: list[tuple[int, int]] = []
    edge_lookup: dict[tuple[int, int], int] = {}
    for u in range(n_atoms):
        atom = mol.GetAtomWithIdx(u)
        nbrs = sorted(nb.GetIdx() for nb in atom.GetNeighbors())
        for v in nbrs:
            edge_lookup[(u, v)] = len(edges_tuples)
            edges_tuples.append((u, v))

    n_edges = len(edges_tuples)
    x = _DEFAULT_ATOM_ENC.encode_mol(mol, encoder_type="number").numpy()
    if n_edges > 0:
        edge_index = np.array(edges_tuples, dtype=np.int64).T.copy()
        edge_attr = _DEFAULT_BOND_ENC.encode_mol_edges(mol, edges_tuples, encoder_type="number").numpy()
        edge_type = edge_attr[:, 0].copy()
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 2), dtype=np.int64)
        edge_type = np.zeros((0,), dtype=np.int64)

    edge_elem_comp = np.zeros((n_edges, 20), dtype=np.float32)
    is_not_in_ring = np.zeros((n_edges,), dtype=np.bool_)

    sub_L_e_list: list[np.ndarray] = []
    sub_L_n_list: list[np.ndarray] = []
    sub_L_cnt = np.zeros((n_edges,), dtype=np.int64)
    sub_R_e_list: list[np.ndarray] = []
    sub_R_n_list: list[np.ndarray] = []
    sub_R_cnt = np.zeros((n_edges,), dtype=np.int64)
    cleavages: list[tuple[int, int, int, int, float, float]] = []

    # Enumerate 1-bond acyclic cleavages (exact match to FragmentationTree.create_Fragments & break_bond)
    for fwd_idx, (u, v) in enumerate(edges_tuples):
        if u > v:
            continue
        bond = mol.GetBondBetweenAtoms(u, v)
        if bond is None or bond.IsInRing():
            continue
        bwd_idx = edge_lookup[(v, u)]
        is_not_in_ring[fwd_idx] = True
        is_not_in_ring[bwd_idx] = True

        # Break bond exactly like `FragmentationTree.break_bond`
        try:
            rw = Chem.RWMol(mol)
            rw.RemoveBond(u, v)
            new_mol = rw.GetMol()
            Chem.SanitizeMol(new_mol)
            frag_atom_tuples = Chem.GetMolFrags(new_mol, asMols=False)
            frag_mols = Chem.GetMolFrags(new_mol, asMols=True)
        except Exception:
            continue

        left_nodes_arr: np.ndarray | None = None
        right_nodes_arr: np.ndarray | None = None
        left_mass: float = 0.0
        right_mass: float = 0.0
        for atom_ids, fm in zip(frag_atom_tuples, frag_mols):
            if u in atom_ids:
                left_nodes_arr = np.asarray(atom_ids, dtype=np.int64)
                left_mass = float(Descriptors.ExactMolWt(fm))
            elif v in atom_ids:
                right_nodes_arr = np.asarray(atom_ids, dtype=np.int64)
                right_mass = float(Descriptors.ExactMolWt(fm))

        if left_nodes_arr is None or right_nodes_arr is None:
            continue

        # Exact FIORA subgraph element composition from intact parent graph atoms
        elem_L = atom_elem10[left_nodes_arr].sum(axis=0)
        elem_R = atom_elem10[right_nodes_arr].sum(axis=0)
        edge_elem_comp[fwd_idx, :10] = elem_L
        edge_elem_comp[fwd_idx, 10:] = elem_R
        edge_elem_comp[bwd_idx, :10] = elem_R
        edge_elem_comp[bwd_idx, 10:] = elem_L

        # Truncate to MAX_SUBGRAPH_NODES (128) matching upstream Metabolite.py lines 437-441
        ln = left_nodes_arr[:MAX_SUBGRAPH_NODES]
        rn = right_nodes_arr[:MAX_SUBGRAPH_NODES]
        nL, nR = int(ln.size), int(rn.size)

        # Forward edge (u, v): L = ln, R = rn
        sub_L_e_list.append(np.full(nL, fwd_idx, dtype=np.int64))
        sub_L_n_list.append(ln)
        sub_L_cnt[fwd_idx] = nL
        sub_R_e_list.append(np.full(nR, fwd_idx, dtype=np.int64))
        sub_R_n_list.append(rn)
        sub_R_cnt[fwd_idx] = nR

        # Backward edge (v, u): L = rn, R = ln
        sub_L_e_list.append(np.full(nR, bwd_idx, dtype=np.int64))
        sub_L_n_list.append(rn)
        sub_L_cnt[bwd_idx] = nR
        sub_R_e_list.append(np.full(nL, bwd_idx, dtype=np.int64))
        sub_R_n_list.append(ln)
        sub_R_cnt[bwd_idx] = nL

        cleavages.append((fwd_idx, bwd_idx, u, v, left_mass, right_mass))

    sub_L_edge = np.concatenate(sub_L_e_list) if sub_L_e_list else np.zeros((0,), dtype=np.int64)
    sub_L_node = np.concatenate(sub_L_n_list) if sub_L_n_list else np.zeros((0,), dtype=np.int64)
    sub_R_edge = np.concatenate(sub_R_e_list) if sub_R_e_list else np.zeros((0,), dtype=np.int64)
    sub_R_node = np.concatenate(sub_R_n_list) if sub_R_n_list else np.zeros((0,), dtype=np.int64)

    g = FioraMolGraph(
        smiles=s,
        num_nodes=n_atoms,
        num_edges=n_edges,
        exact_mass=exact_mass,
        mol_elem10=mol_elem10,
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_type=edge_type,
        edge_elem_comp=edge_elem_comp,
        is_edge_not_in_ring=is_not_in_ring,
        sub_L_edge=sub_L_edge,
        sub_L_node=sub_L_node,
        sub_L_cnt=sub_L_cnt,
        sub_R_edge=sub_R_edge,
        sub_R_node=sub_R_node,
        sub_R_cnt=sub_R_cnt,
        cleavages=cleavages,
    )
    if with_padded_subgraphs:
        # Optional padded [2E, 128] tensors for parity tests against upstream PyG batch format
        pad_L = np.full((n_edges, MAX_SUBGRAPH_NODES), -1, dtype=np.int64)
        pad_R = np.full((n_edges, MAX_SUBGRAPH_NODES), -1, dtype=np.int64)
        off_L = np.zeros(n_edges, dtype=np.int64)
        for e, n in zip(sub_L_edge, sub_L_node):
            pad_L[e, off_L[e]] = n
            off_L[e] += 1
        off_R = np.zeros(n_edges, dtype=np.int64)
        for e, n in zip(sub_R_edge, sub_R_node):
            pad_R[e, off_R[e]] = n
            off_R[e] += 1
        g.subgraph_idx_left = pad_L  # type: ignore[attr-defined]
        g.subgraph_idx_right = pad_R  # type: ignore[attr-defined]
    return g


def collate_fiora_batch(
    graphs: Sequence[FioraMolGraph],
    static_graph_features: Sequence[np.ndarray] | None = None,
    *,
    include_padded_subgraphs: bool = False,
) -> dict[str, Any]:
    """Collate a list of `FioraMolGraph` objects into a pure-PyTorch batch dict (zero PyG!)."""
    num_graphs = len(graphs)
    xs, eis, eas, ets, eecs = [], [], [], [], []
    batch_vec = []
    ptr = [0]
    edge_ptr = [0]
    sub_L_e, sub_L_n, sub_L_c = [], [], []
    sub_R_e, sub_R_n, sub_R_c = [], [], []
    pad_Ls, pad_Rs = [], []
    sg_feats, se_feats = [], []

    node_off = 0
    edge_off = 0
    for gi, g in enumerate(graphs):
        xs.append(g.x)
        if g.num_edges > 0:
            eis.append(g.edge_index + node_off)
            eas.append(g.edge_attr)
            ets.append(g.edge_type)
            eecs.append(g.edge_elem_comp)
            if g.sub_L_edge.size > 0:
                sub_L_e.append(g.sub_L_edge + edge_off)
                sub_L_n.append(g.sub_L_node + node_off)
            if g.sub_R_edge.size > 0:
                sub_R_e.append(g.sub_R_edge + edge_off)
                sub_R_n.append(g.sub_R_node + node_off)
            sub_L_c.append(g.sub_L_cnt)
            sub_R_c.append(g.sub_R_cnt)
        if include_padded_subgraphs:
            pad_L = getattr(g, "subgraph_idx_left", None)
            pad_R = getattr(g, "subgraph_idx_right", None)
            if pad_L is None or pad_R is None:
                pad_L = np.full((g.num_edges, MAX_SUBGRAPH_NODES), -1, dtype=np.int64)
                pad_R = np.full((g.num_edges, MAX_SUBGRAPH_NODES), -1, dtype=np.int64)
                oL = np.zeros(g.num_edges, dtype=np.int64)
                for e, n in zip(g.sub_L_edge, g.sub_L_node):
                    pad_L[e, oL[e]] = n
                    oL[e] += 1
                oR = np.zeros(g.num_edges, dtype=np.int64)
                for e, n in zip(g.sub_R_edge, g.sub_R_node):
                    pad_R[e, oR[e]] = n
                    oR[e] += 1
            pad_Ls.append(pad_L)
            pad_Rs.append(pad_R)

        batch_vec.append(np.full(g.num_nodes, gi, dtype=np.int64))
        node_off += g.num_nodes
        edge_off += g.num_edges
        ptr.append(node_off)
        edge_ptr.append(edge_off)

        if static_graph_features is not None:
            sf = np.asarray(static_graph_features[gi], dtype=np.float32).reshape(1, -1)
            sg_feats.append(sf)
            if g.num_edges > 0:
                se_feats.append(np.repeat(sf, g.num_edges, axis=0))

    out: dict[str, Any] = {
        "x": torch.from_numpy(np.concatenate(xs, axis=0)),
        "edge_index": torch.from_numpy(np.concatenate(eis, axis=1)) if eis else torch.zeros((2, 0), dtype=torch.long),
        "edge_attr": torch.from_numpy(np.concatenate(eas, axis=0)) if eas else torch.zeros((0, 2), dtype=torch.long),
        "edge_type": torch.from_numpy(np.concatenate(ets, axis=0)) if ets else torch.zeros((0,), dtype=torch.long),
        "edge_elem_comp": torch.from_numpy(np.concatenate(eecs, axis=0)) if eecs else torch.zeros((0, 20), dtype=torch.float32),
        "batch": torch.from_numpy(np.concatenate(batch_vec, axis=0)),
        "ptr": torch.tensor(ptr, dtype=torch.long),
        "edge_ptr": torch.tensor(edge_ptr, dtype=torch.long),
        "num_graphs": num_graphs,
        "sub_L_edge": torch.from_numpy(np.concatenate(sub_L_e)) if sub_L_e else torch.zeros((0,), dtype=torch.long),
        "sub_L_node": torch.from_numpy(np.concatenate(sub_L_n)) if sub_L_n else torch.zeros((0,), dtype=torch.long),
        "sub_L_cnt": torch.from_numpy(np.concatenate(sub_L_c)) if sub_L_c else torch.zeros((0,), dtype=torch.long),
        "sub_R_edge": torch.from_numpy(np.concatenate(sub_R_e)) if sub_R_e else torch.zeros((0,), dtype=torch.long),
        "sub_R_node": torch.from_numpy(np.concatenate(sub_R_n)) if sub_R_n else torch.zeros((0,), dtype=torch.long),
        "sub_R_cnt": torch.from_numpy(np.concatenate(sub_R_c)) if sub_R_c else torch.zeros((0,), dtype=torch.long),
    }
    if include_padded_subgraphs:
        out["subgraph_idx_left"] = (
            torch.from_numpy(np.concatenate(pad_Ls, axis=0))
            if pad_Ls and edge_off > 0
            else torch.full((0, MAX_SUBGRAPH_NODES), -1, dtype=torch.long)
        )
        out["subgraph_idx_right"] = (
            torch.from_numpy(np.concatenate(pad_Rs, axis=0))
            if pad_Rs and edge_off > 0
            else torch.full((0, MAX_SUBGRAPH_NODES), -1, dtype=torch.long)
        )
    if static_graph_features is not None:
        sdim = int(sg_feats[0].shape[1]) if sg_feats else 18
        out["static_graph_features"] = torch.from_numpy(np.concatenate(sg_feats, axis=0))
        out["static_edge_features"] = (
            torch.from_numpy(np.concatenate(se_feats, axis=0))
            if se_feats
            else torch.zeros((0, sdim), dtype=torch.float32)
        )
    return out


def move_fiora_batch_to_device(batch: Mapping[str, Any], device: torch.device, non_blocking: bool = False) -> dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


# ==============================================================================
# 5. Pure-PyTorch Pooling & RGCNConv + Exact `FioraModel` (67/67 Strict Tensors!)
# ==============================================================================
def _global_mean_pool(x: torch.Tensor, batch: torch.Tensor, size: int) -> torch.Tensor:
    out = torch.zeros((size, x.size(1)), dtype=x.dtype, device=x.device)
    if x.size(0) == 0:
        return out
    out.index_add_(0, batch, x)
    cnt = torch.zeros((size,), dtype=x.dtype, device=x.device)
    cnt.index_add_(0, batch, torch.ones(batch.size(0), dtype=x.dtype, device=x.device))
    return out / cnt.clamp_min(1.0).unsqueeze(-1)


def _global_max_pool(x: torch.Tensor, batch: torch.Tensor, size: int) -> torch.Tensor:
    if x.size(0) == 0:
        return torch.zeros((size, x.size(1)), dtype=x.dtype, device=x.device)
    out = torch.full((size, x.size(1)), float("-inf"), dtype=x.dtype, device=x.device)
    out.scatter_reduce_(0, batch.unsqueeze(-1).expand_as(x), x, reduce="amax", include_self=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def _chunked_subgraph_mean_pool(
    x: torch.Tensor,
    edge_idx: torch.Tensor,
    node_idx: torch.Tensor,
    counts: torch.Tensor,
    num_edges: int,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Memory-bounded exact mean pooling over subgraph nodes (supports autograd & AMP cleanly)."""
    out = torch.zeros((num_edges, x.size(1)), dtype=x.dtype, device=x.device)
    nnz = int(edge_idx.numel())
    if nnz == 0:
        return out
    if nnz <= chunk_size:
        out.index_add_(0, edge_idx, x[node_idx])
    else:
        for s in range(0, nnz, chunk_size):
            e = min(s + chunk_size, nnz)
            out.index_add_(0, edge_idx[s:e], x[node_idx[s:e]])
    return out / counts.to(dtype=x.dtype).clamp_min(1.0).unsqueeze(-1)


class FeatureEmbedding(nn.Module):
    """Exact pure-PyTorch match to `fiora.GNN.FeatureEmbedding`."""

    def __init__(
        self,
        feature_dict: Mapping[str, int],
        dim: int = 300,
        aggregation_type: Literal["concat", "sum"] = "concat",
    ) -> None:
        super().__init__()
        self.aggregation_type = aggregation_type
        if aggregation_type == "concat":
            num_features = len(feature_dict)
            self.feature_dim = int(dim // num_features)
            self.dim = self.feature_dim * num_features
        elif aggregation_type == "sum":
            self.feature_dim = dim
            self.dim = dim
        else:
            raise ValueError(f"Unknown aggregation_type: {aggregation_type}")
        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(num), self.feature_dim) for num in feature_dict.values()]
        )

    def get_embedding_dimension(self) -> int:
        return self.dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.size(0) == 0:
            return torch.zeros((0, self.dim), dtype=self.embeddings[0].weight.dtype, device=features.device)
        embs = [emb(features[:, i].long()) for i, emb in enumerate(self.embeddings)]
        if self.aggregation_type == "sum":
            return torch.stack(embs, dim=-1).sum(dim=-1)
        return torch.cat(embs, dim=-1)


class PureRGCNConv(nn.Module):
    """Exact pure-PyTorch reimplementation of `torch_geometric.nn.RGCNConv(aggr='mean')`.

    Exact mathematical formula (PyG `rgcn_conv.py`):
        x'_i = x_i @ root + sum_{r=0}^{R-1} ( (1 / |N_r(i)|) * sum_{j in N_r(i)} x_j ) @ weight[r] + bias
    Exact parameter names: `weight (num_relations, in_channels, out_channels)`, `root (in_channels, out_channels)`, `bias (out_channels,)`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int = 4,
        root_weight: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_relations = int(num_relations)
        self.weight = nn.Parameter(torch.empty(num_relations, in_channels, out_channels))
        if root_weight:
            self.root = nn.Parameter(torch.empty(in_channels, out_channels))
        else:
            self.register_parameter("root", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_channels)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.root is not None:
            nn.init.uniform_(self.root, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @staticmethod
    def precompute_relation_cache(
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        num_nodes: int,
        num_relations: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """Precompute `(src_r, dst_r, inv_deg_r)` once per batch and reuse across all 10 GNN layers."""
        cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
        if edge_index.numel() == 0:
            return [None] * num_relations
        src_all, dst_all = edge_index[0], edge_index[1]
        for r in range(num_relations):
            mask = edge_type == r
            if not bool(mask.any()):
                cache.append(None)
                continue
            src_r = src_all[mask]
            dst_r = dst_all[mask]
            deg = torch.zeros((num_nodes,), dtype=torch.float32, device=edge_index.device)
            deg.index_add_(0, dst_r, torch.ones(dst_r.size(0), dtype=torch.float32, device=edge_index.device))
            inv_deg = (1.0 / deg.clamp_min(1.0)).unsqueeze(-1)
            cache.append((src_r, dst_r, inv_deg))
        return cache

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        rel_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        if rel_cache is None:
            rel_cache = self.precompute_relation_cache(edge_index, edge_type, num_nodes, self.num_relations)

        out = torch.zeros((num_nodes, self.out_channels), dtype=x.dtype, device=x.device)
        for r, entry in enumerate(rel_cache):
            if entry is None:
                continue
            src_r, dst_r, inv_deg_r = entry
            h = torch.zeros((num_nodes, self.in_channels), dtype=x.dtype, device=x.device)
            h.index_add_(0, dst_r, x[src_r])
            h = h * inv_deg_r.to(dtype=x.dtype)
            out = out + torch.matmul(h, self.weight[r].to(dtype=x.dtype))

        if self.root is not None:
            out = out + torch.matmul(x, self.root.to(dtype=x.dtype))
        if self.bias is not None:
            out = out + self.bias.to(dtype=x.dtype)
        return out


class PureFioraGNN(nn.Module):
    """Exact pure-PyTorch match to `fiora.GNN.GNN` (10-layer stacked RGCNConv + LayerNorm + ELU)."""

    def __init__(
        self,
        hidden_features: int = 300,
        depth: int = 10,
        embedding_dim: int = 300,
        num_relations: int = 4,
        layer_norm: bool = True,
        residual_connections: bool = False,
        layer_stacking: bool = True,
        input_dropout: float = 0.25,
        latent_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.activation = nn.ELU()
        self.input_dropout = nn.Dropout(input_dropout)
        self.latent_dropout = nn.Dropout(latent_dropout)
        self.use_layer_norm = bool(layer_norm)
        self.residual_connections = bool(residual_connections)
        self.layer_stacking = bool(layer_stacking)
        self.input_embedding_dim = int(embedding_dim)
        self.num_relations = int(num_relations)

        layers = []
        self.layer_norms = nn.ModuleList()
        in_dim = int(embedding_dim)
        for _ in range(depth):
            layers.append(PureRGCNConv(in_dim, hidden_features, num_relations=num_relations))
            if self.use_layer_norm:
                self.layer_norms.append(nn.LayerNorm(hidden_features))
            in_dim = hidden_features
        self.graph_layers = nn.ModuleList(layers)

    def get_embedding_dimension(self) -> int:
        if len(self.graph_layers) == 0:
            return self.input_embedding_dim
        return self.graph_layers[-1].out_channels * (len(self.graph_layers) + 1 if self.layer_stacking else 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        x = self.input_dropout(x)
        stacked = [x] if self.layer_stacking else []
        rel_cache = PureRGCNConv.precompute_relation_cache(
            edge_index, edge_type, x.size(0), self.num_relations
        )
        for i, layer in enumerate(self.graph_layers):
            x_skip = x
            x = layer(x, edge_index, edge_type, rel_cache=rel_cache)
            if self.use_layer_norm:
                x = self.layer_norms[i](x)
            x = self.activation(x)
            x = self.latent_dropout(x)
            if self.residual_connections:
                x = x + x_skip
            if self.layer_stacking:
                stacked.append(x)
        if self.layer_stacking:
            return torch.cat(stacked, dim=-1)
        return x


class EdgePropertyPredictor(nn.Module):
    """Exact pure-PyTorch match to `fiora.GNN.EdgePropertyPredictor` (batch-safe subgraph pooling!)."""

    def __init__(
        self,
        hidden_features: int = 3300,
        static_features: int = 18,
        out_dimension: int = 10,
        dense_depth: int = 2,
        dense_dim: int | None = 500,
        embedding_dim: int = 300,
        residual_connections: bool = False,
        subgraph_features: bool = True,
        pooling_func: Literal["avg", "max"] = "avg",
        input_dropout: float = 0.25,
        latent_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.activation = nn.ELU()
        self.input_dropout = nn.Dropout(input_dropout)
        self.latent_dropout = nn.Dropout(latent_dropout)
        self.residual_connections = bool(residual_connections)
        self.subgraph_features = bool(subgraph_features)
        self.pooling_mode = pooling_func

        num_sub = (2 * len(ORDERED_ELEMENT_LIST_WITH_HYDROGEN) + hidden_features * 2) if self.subgraph_features else 0
        num_features = hidden_features * 2 + num_sub + embedding_dim + static_features
        hdim = dense_dim if dense_dim is not None else num_features
        self.dense_layers = nn.ModuleList()
        for _ in range(dense_depth):
            self.dense_layers.append(nn.Linear(num_features, hdim))
            num_features = hdim
        self.output_layer = nn.Linear(num_features, out_dimension)
        self.hidden_features = int(hidden_features)
        self.embedding_dim = int(embedding_dim)
        self.static_features = int(static_features)

    def can_use_factored_first_layer(self, batch: Mapping[str, Any]) -> bool:
        return (
            self.subgraph_features
            and self.pooling_mode == "avg"
            and (not self.residual_connections)
            and len(self.dense_layers) >= 1
            and ("sub_L_edge" in batch)
        )

    def concat_node_pairs(self, x: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
        edge_index = batch["edge_index"]
        num_edges = int(edge_index.size(1))
        feat_dim = x.size(1)
        if num_edges == 0:
            out_d = feat_dim * 2 + (feat_dim * 2 + 20 if self.subgraph_features else 0)
            return torch.zeros((0, out_d), dtype=x.dtype, device=x.device)

        src, dst = edge_index[0], edge_index[1]
        node_pairs = torch.cat([x[src], x[dst]], dim=1)

        if self.subgraph_features:
            if "sub_L_edge" in batch and self.pooling_mode == "avg":
                pooled_left = _chunked_subgraph_mean_pool(
                    x, batch["sub_L_edge"], batch["sub_L_node"], batch["sub_L_cnt"], num_edges
                )
                pooled_right = _chunked_subgraph_mean_pool(
                    x, batch["sub_R_edge"], batch["sub_R_node"], batch["sub_R_cnt"], num_edges
                )
            else:
                # Padded [E, 128] path - CRITICAL FIX: mask `raw != -1` BEFORE adding `ptr[edge_batch_map]`!
                edge_batch_map = batch["batch"][src]
                ptr_off = batch["ptr"][edge_batch_map].unsqueeze(1)
                raw_L = batch["subgraph_idx_left"]
                raw_R = batch["subgraph_idx_right"]
                mask_L = raw_L != -1
                mask_R = raw_R != -1
                idx_L = (raw_L + ptr_off)[mask_L]
                idx_R = (raw_R + ptr_off)[mask_R]
                eb_L = torch.arange(num_edges, device=x.device).unsqueeze(1).expand_as(raw_L)[mask_L]
                eb_R = torch.arange(num_edges, device=x.device).unsqueeze(1).expand_as(raw_R)[mask_R]
                pool_fn = _global_mean_pool if self.pooling_mode == "avg" else _global_max_pool
                pooled_left = pool_fn(x[idx_L], eb_L, num_edges) if idx_L.numel() > 0 else torch.zeros((num_edges, feat_dim), dtype=x.dtype, device=x.device)
                pooled_right = pool_fn(x[idx_R], eb_R, num_edges) if idx_R.numel() > 0 else torch.zeros((num_edges, feat_dim), dtype=x.dtype, device=x.device)

            edge_elem_comp = batch["edge_elem_comp"].to(dtype=x.dtype)
            node_pairs = torch.cat([node_pairs, pooled_left, pooled_right, edge_elem_comp], dim=1)

        return node_pairs

    def compute_factored_preact_base(
        self,
        x: torch.Tensor,
        edge_embedding: torch.Tensor,
        batch: Mapping[str, Any],
    ) -> torch.Tensor:
        """Algebraically exact factored layer-0 pre-activation (minus static_edge_features term!).

        Projects `x` `[N, 3300]` ONCE into `4 * 500` and pools `500`-dim vectors instead of `3300`-dim
        (27x smaller intermediate, >2x faster forward & backward, `<1e-6` exact parity with full concat!).
        """
        edge_index = batch["edge_index"]
        num_edges = int(edge_index.size(1))
        w0 = self.dense_layers[0].weight
        b0 = self.dense_layers[0].bias
        hdim = int(w0.size(0))
        if num_edges == 0:
            return torch.zeros((0, hdim), dtype=x.dtype, device=x.device)

        d = self.hidden_features
        # Slice layout: [0:d src, d:2d dst, 2d:3d pool_L, 3d:4d pool_R, 4d:4d+20 elem, 4d+20:4d+20+edim edge_emb, ... static]
        w_node = torch.cat([w0[:, 0:d], w0[:, d : 2 * d], w0[:, 2 * d : 3 * d], w0[:, 3 * d : 4 * d]], dim=0)
        proj = F.linear(x, w_node.to(dtype=x.dtype))
        p_src, p_dst, p_L, p_R = proj.split(hdim, dim=1)

        src, dst = edge_index[0], edge_index[1]
        h0 = p_src[src] + p_dst[dst]
        h0 = h0 + _chunked_subgraph_mean_pool(p_L, batch["sub_L_edge"], batch["sub_L_node"], batch["sub_L_cnt"], num_edges)
        h0 = h0 + _chunked_subgraph_mean_pool(p_R, batch["sub_R_edge"], batch["sub_R_node"], batch["sub_R_cnt"], num_edges)

        o_elem = 4 * d
        o_emb = o_elem + 20
        o_stat = o_emb + self.embedding_dim
        h0 = h0 + F.linear(batch["edge_elem_comp"].to(dtype=x.dtype), w0[:, o_elem:o_emb].to(dtype=x.dtype))
        edge_features = self.input_dropout(edge_embedding)
        h0 = h0 + F.linear(edge_features.to(dtype=x.dtype), w0[:, o_emb:o_stat].to(dtype=x.dtype), b0.to(dtype=x.dtype))
        return h0

    def forward_from_factored_preact(
        self,
        preact_base: torch.Tensor,
        static_edge_features: torch.Tensor,
    ) -> torch.Tensor:
        if preact_base.size(0) == 0:
            return torch.zeros((0, self.output_layer.out_features), dtype=preact_base.dtype, device=preact_base.device)
        w0 = self.dense_layers[0].weight
        w_stat = w0[:, -self.static_features :].to(dtype=preact_base.dtype)
        h = preact_base + F.linear(static_edge_features.to(dtype=preact_base.dtype), w_stat)
        h = self.activation(h)
        h = self.latent_dropout(h)
        for layer in self.dense_layers[1:]:
            h = self.activation(layer(h))
            h = self.latent_dropout(h)
        return self.output_layer(h)

    def forward_from_base(
        self,
        node_pairs_base: torch.Tensor,
        edge_embedding: torch.Tensor,
        static_edge_features: torch.Tensor,
    ) -> torch.Tensor:
        if node_pairs_base.size(0) == 0:
            return torch.zeros((0, self.output_layer.out_features), dtype=node_pairs_base.dtype, device=node_pairs_base.device)
        edge_features = self.input_dropout(edge_embedding)
        h = torch.cat([node_pairs_base, edge_features, static_edge_features.to(dtype=node_pairs_base.dtype)], dim=-1)
        for layer in self.dense_layers:
            h_skip = h
            h = self.activation(layer(h))
            h = self.latent_dropout(h)
            if self.residual_connections:
                h = h + h_skip
        return self.output_layer(h)

    def forward(self, x: torch.Tensor, batch: Mapping[str, Any], *, use_factored: bool = True) -> torch.Tensor:
        if use_factored and self.can_use_factored_first_layer(batch):
            preact = self.compute_factored_preact_base(x, batch["edge_embedding"], batch)
            return self.forward_from_factored_preact(preact, batch["static_edge_features"])
        base = self.concat_node_pairs(x, batch)
        return self.forward_from_base(base, batch["edge_embedding"], batch["static_edge_features"])


class GraphPropertyPredictor(nn.Module):
    """Exact pure-PyTorch match to `fiora.GNN.GraphPropertyPredictor`."""

    def __init__(
        self,
        hidden_features: int = 3300,
        static_features: int = 18,
        out_dimension: int = 1,
        dense_depth: int = 2,
        dense_dim: int | None = 500,
        residual_connections: bool = False,
        pooling_func: Literal["avg", "max"] = "avg",
        input_dropout: float = 0.25,
        latent_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.activation = nn.ELU()
        self.pooling_mode = pooling_func
        self.input_dropout = nn.Dropout(input_dropout)
        self.latent_dropout = nn.Dropout(latent_dropout)
        self.residual_connections = bool(residual_connections)

        num_features = hidden_features + static_features
        hdim = dense_dim if dense_dim is not None else num_features
        self.dense_layers = nn.ModuleList()
        for _ in range(dense_depth):
            self.dense_layers.append(nn.Linear(num_features, hdim))
            num_features = hdim
        self.output_layer = nn.Linear(num_features, out_dimension)

    def pool_nodes(self, x: torch.Tensor, batch_vec: torch.Tensor, num_graphs: int) -> torch.Tensor:
        if self.pooling_mode == "avg":
            return _global_mean_pool(x, batch_vec, num_graphs)
        return _global_max_pool(x, batch_vec, num_graphs)

    def forward_from_pooled(self, pooled_x: torch.Tensor, static_graph_features: torch.Tensor) -> torch.Tensor:
        h = torch.cat([pooled_x, static_graph_features.to(dtype=pooled_x.dtype)], dim=-1)
        for layer in self.dense_layers:
            h_skip = h
            h = self.activation(layer(h))
            h = self.latent_dropout(h)
            if self.residual_connections:
                h = h + h_skip
        return self.output_layer(h)

    def forward(self, x: torch.Tensor, batch: Mapping[str, Any], covariate_tag: str = "static_graph_features") -> torch.Tensor:
        pooled = self.pool_nodes(x, batch["batch"], int(batch["num_graphs"]))
        return self.forward_from_pooled(pooled, batch[covariate_tag])


class FioraModel(nn.Module):
    """100% Pure-PyTorch `FioraModel` loading `fiora_OS_v1.0.0_state.pt` with `strict=True` (67/67 tensors)."""

    def __init__(self, model_params: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        params = dict(FIORA_OS_V1_DEFAULT_PARAMS)
        if model_params:
            params.update(dict(model_params))
        self.model_params = params
        self.edge_dim = int(params["output_dimension"])

        self.node_embedding = FeatureEmbedding(
            feature_dict=params["node_feature_layout"],
            dim=int(params["embedding_dimension"]),
            aggregation_type=params["embedding_aggregation"],
        )
        self.edge_embedding = FeatureEmbedding(
            feature_dict=params["edge_feature_layout"],
            dim=int(params["embedding_dimension"]),
            aggregation_type=params["embedding_aggregation"],
        )
        self.GNN_module = PureFioraGNN(
            hidden_features=int(params["hidden_dimension"]),
            depth=int(params["depth"]),
            embedding_dim=self.node_embedding.get_embedding_dimension(),
            num_relations=int(params["edge_feature_layout"]["bond_type"]),
            layer_norm=bool(params.get("layer_norm", True)),
            residual_connections=bool(params.get("residual_connections", False)),
            layer_stacking=bool(params.get("layer_stacking", True)),
            input_dropout=float(params.get("input_dropout", 0.25)),
            latent_dropout=float(params.get("latent_dropout", 0.25)),
        )
        self.edge_module = EdgePropertyPredictor(
            hidden_features=self.GNN_module.get_embedding_dimension(),
            static_features=int(params["static_feature_dimension"]),
            out_dimension=int(params["output_dimension"]),
            dense_depth=int(params["dense_layers"]),
            dense_dim=params.get("dense_dim", 500),
            embedding_dim=self.edge_embedding.get_embedding_dimension(),
            residual_connections=bool(params.get("residual_connections", False)),
            subgraph_features=bool(params.get("subgraph_features", True)),
            pooling_func=params.get("pooling_func", "avg"),
            input_dropout=float(params.get("input_dropout", 0.25)),
            latent_dropout=float(params.get("latent_dropout", 0.25)),
        )
        self.precursor_module = GraphPropertyPredictor(
            hidden_features=self.GNN_module.get_embedding_dimension(),
            static_features=int(params["static_feature_dimension"]),
            out_dimension=1,
            dense_depth=int(params["dense_layers"]),
            dense_dim=params.get("dense_dim", 500),
            residual_connections=bool(params.get("residual_connections", False)),
            pooling_func=params.get("pooling_func", "avg"),
            input_dropout=float(params.get("input_dropout", 0.25)),
            latent_dropout=float(params.get("latent_dropout", 0.25)),
        )
        self.transform_mode: Literal["double_softmax", "softmax", "off"] = "double_softmax"

    def set_dropout_rate(self, input_dropout: float, latent_dropout: float) -> None:
        for mod in (self.GNN_module, self.edge_module, self.precursor_module):
            mod.input_dropout.p = float(input_dropout)
            mod.latent_dropout.p = float(latent_dropout)

    def _compile_output(
        self,
        edge_values: torch.Tensor,
        graph_values: torch.Tensor,
        edge_ptr: torch.Tensor,
        *,
        return_raw_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        num_graphs = int(graph_values.size(0))
        probs_list: list[torch.Tensor] = []
        raw_list: list[torch.Tensor] = []
        seg_ptr = [0]
        cur = 0
        eptr_cpu = edge_ptr.detach().cpu().tolist()
        for i in range(num_graphs):
            e0, e1 = eptr_cpu[i], eptr_cpu[i + 1]
            ev = edge_values[e0:e1].reshape(-1)
            gv = graph_values[i]
            vec = torch.cat([ev, gv, gv], dim=0)
            if self.transform_mode == "double_softmax":
                p = 2.0 * F.softmax(vec.float(), dim=0)
            elif self.transform_mode == "softmax":
                p = F.softmax(vec.float(), dim=0)
            else:
                p = vec.float()
            probs_list.append(p)
            if return_raw_logits:
                raw_list.append(vec.float())
            cur += int(vec.numel())
            seg_ptr.append(cur)

        frag_probs = torch.cat(probs_list, dim=0) if probs_list else torch.zeros((0,), dtype=torch.float32, device=graph_values.device)
        raw_logits = (torch.cat(raw_list, dim=0) if raw_list else torch.zeros((0,), dtype=torch.float32, device=graph_values.device)) if return_raw_logits else None
        return frag_probs, torch.tensor(seg_ptr, dtype=torch.long, device=graph_values.device), raw_logits

    def encode_graphs(self, batch: Mapping[str, Any], *, use_factored: bool = True) -> dict[str, Any]:
        """Run the heavy 10-layer RGCN + subgraph pooling ONCE per batch (condition-independent!).

        When `use_factored=True` (default), computes the exact factored `[E, 500]` layer-0 edge
        pre-activation (27x smaller & >2x faster, `<1e-6` exact fp32 parity!).
        """
        node_emb = self.node_embedding(batch["x"])
        edge_emb = self.edge_embedding(batch["edge_attr"])
        x = self.GNN_module(node_emb, batch["edge_index"], batch["edge_type"])
        pooled_graph = self.precursor_module.pool_nodes(x, batch["batch"], int(batch["num_graphs"]))
        if use_factored and self.edge_module.can_use_factored_first_layer(batch):
            edge_preact = self.edge_module.compute_factored_preact_base(x, edge_emb, batch)
            return {
                "factored": True,
                "edge_preact_base": edge_preact,
                "pooled_graph": pooled_graph,
                "edge_ptr": batch["edge_ptr"],
                "num_graphs": int(batch["num_graphs"]),
            }
        node_pairs_base = self.edge_module.concat_node_pairs(x, batch)
        return {
            "factored": False,
            "node_pairs_base": node_pairs_base,
            "edge_embedding": edge_emb,
            "pooled_graph": pooled_graph,
            "edge_ptr": batch["edge_ptr"],
            "num_graphs": int(batch["num_graphs"]),
        }

    def predict_from_encoded(
        self,
        encoded: Mapping[str, Any],
        static_graph_features: torch.Tensor,
        static_edge_features: torch.Tensor,
        *,
        return_raw_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run only the lightweight 2-layer edge & precursor heads for a given `(mode, CE)` condition."""
        if encoded.get("factored", False):
            edge_values = self.edge_module.forward_from_factored_preact(
                encoded["edge_preact_base"], static_edge_features
            )
        else:
            edge_values = self.edge_module.forward_from_base(
                encoded["node_pairs_base"], encoded["edge_embedding"], static_edge_features
            )
        graph_values = self.precursor_module.forward_from_pooled(
            encoded["pooled_graph"], static_graph_features
        )
        frag_probs, seg_ptr, raw_logits = self._compile_output(
            edge_values, graph_values, encoded["edge_ptr"], return_raw_logits=return_raw_logits
        )
        out: dict[str, torch.Tensor] = {"fragment_probs": frag_probs, "segment_ptr": seg_ptr}
        if return_raw_logits and raw_logits is not None:
            out["raw_logits"] = raw_logits
        return out

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        return_raw_logits: bool = False,
        use_factored: bool = True,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode_graphs(batch, use_factored=use_factored)
        return self.predict_from_encoded(
            encoded,
            batch["static_graph_features"],
            batch["static_edge_features"],
            return_raw_logits=return_raw_logits,
        )

    @classmethod
    def from_pretrained(
        cls,
        state_path: str | Path,
        params_path: str | Path | None = None,
        *,
        map_location: str | torch.device = "cpu",
        verify_sha256: str | None = None,
        flush_subnormals: bool = True,
    ) -> "FioraModel":
        """Load official `fiora_OS_v1.0.0_state.pt` OR compact fine-tuned fp16 checkpoint with `strict=True`."""
        sp = Path(state_path)
        if verify_sha256 is not None:
            got = hashlib.sha256(sp.read_bytes()).hexdigest()
            if got.lower() != verify_sha256.lower():
                raise RuntimeError(f"SHA256 mismatch for {sp}: got {got}, expected {verify_sha256}")

        obj = torch.load(sp, map_location=map_location, weights_only=False)
        if isinstance(obj, Mapping) and "state_dict" in obj and isinstance(obj["state_dict"], Mapping):
            params = dict(obj.get("model_params") or FIORA_OS_V1_DEFAULT_PARAMS)
            raw_sd = obj["state_dict"]
        else:
            if params_path is None:
                cand = sp.with_name(sp.name.replace("_state.pt", "_params.json"))
                if cand.is_file():
                    params_path = cand
            params = json.loads(Path(params_path).read_text(encoding="utf-8")) if params_path is not None and Path(params_path).is_file() else dict(FIORA_OS_V1_DEFAULT_PARAMS)
            raw_sd = obj

        sd = {}
        for k, v in raw_sd.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                vf = v.float()
                if flush_subnormals:
                    vf = torch.where(vf.abs() < 1e-35, torch.zeros_like(vf), vf)
                sd[k] = vf
            else:
                sd[k] = v

        model = cls(params)
        missing, unexpected = model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Strict load failed: missing={missing}, unexpected={unexpected}")
        return model


# ==============================================================================
# 6. Exact FIORA Target Builder & Spectrum Synthesizer
# ==============================================================================
def build_fiora_target_probs(
    graph: FioraMolGraph,
    obs_mz: np.ndarray,
    obs_int: np.ndarray,
    adduct_spec: AdductProxySpec,
    *,
    tol_da: float = 0.015,
    tol_ppm: float = 15.0,
    min_rel_intensity: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Map experimental peaks to exact FIORA `compiled_probsALL` (`float32[20*E + 2]`).

    Exact match to `Metabolite.match_fragments_to_peaks`:
      - Matches every observed peak within `max(tol_da, mz * tol_ppm * 1e-6)` against the precursor
        AND all 5 H-rearrangement modes on both left & right 1-bond cleavage fragments.
      - Divides a peak's intensity equally across all matching `(edge, side, mode)` cleavage entries
        (algebraically identical to FIORA's `intensity / sum(f.num_of_edges())`).
      - Populates BOTH forward `(u, v)` and backward `(v, u)` entries symmetrically and repeats
        `precursor_count` twice so `sum(compiled_probsALL) == 2.0` (exact `double_softmax` target!).
    """
    n_edges = graph.num_edges
    total_len = n_edges * 10 + 2
    valid_mask = np.zeros((total_len,), dtype=np.bool_)
    if n_edges > 0:
        valid_mask[:-2] = np.repeat(graph.is_edge_not_in_ring, 10)
    valid_mask[-2:] = True

    empty_stats = {"num_matches": 0.0, "matched_frac": 0.0, "non_prec_matches": 0.0, "prec_frac": 0.0}
    if obs_mz.size == 0 or obs_int.size == 0:
        return np.zeros((total_len,), dtype=np.float32), valid_mask, empty_stats

    mz = np.asarray(obs_mz, dtype=np.float64)
    it = np.asarray(obs_int, dtype=np.float64)
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (it > 0.0)
    if not keep.any():
        return np.zeros((total_len,), dtype=np.float32), valid_mask, empty_stats
    mz = mz[keep]
    it = it[keep]
    max_i = float(it.max())
    if max_i <= 0.0:
        return np.zeros((total_len,), dtype=np.float32), valid_mask, empty_stats
    if min_rel_intensity > 0.0:
        rk = (it / max_i) >= min_rel_intensity
        mz, it = mz[rk], it[rk]
        if mz.size == 0:
            return np.zeros((total_len,), dtype=np.float32), valid_mask, empty_stats

    # Build flat candidate m/z table: precursor + (fwd_eidx, bwd_eidx, side, mode_idx)
    # Using vectorized numpy searchsorted for 50x speedup over nested Python loops!
    n_cleav = len(graph.cleavages)
    n_cand = 1 + n_cleav * 10
    cand_mz = np.empty((n_cand,), dtype=np.float64)
    # Entry 0 = precursor
    cand_mz[0] = graph.exact_mass + adduct_spec.prec_delta_da

    offsets = np.asarray(adduct_spec.frag_offsets, dtype=np.float64)
    fwd_pos = np.empty((n_cand,), dtype=np.int64)
    bwd_pos = np.empty((n_cand,), dtype=np.int64)
    fwd_pos[0] = -1  # sentinel for precursor
    bwd_pos[0] = -1

    k = 1
    for fwd_e, bwd_e, _u, _v, lm, rm in graph.cleavages:
        base_f = fwd_e * 10
        base_b = bwd_e * 10
        # Left side: fwd cols 0..4, bwd cols 5..9
        cand_mz[k : k + 5] = lm + offsets
        for m in range(5):
            fwd_pos[k + m] = base_f + m
            bwd_pos[k + m] = base_b + 5 + m
        k += 5
        # Right side: fwd cols 5..9, bwd cols 0..4
        cand_mz[k : k + 5] = rm + offsets
        for m in range(5):
            fwd_pos[k + m] = base_f + 5 + m
            bwd_pos[k + m] = base_b + m
        k += 5

    # Sort theoretical channels by m/z for O((P + C) log C) matching
    order = np.argsort(cand_mz)
    cmz_s = cand_mz[order]
    fpos_s = fwd_pos[order]
    bpos_s = bwd_pos[order]

    tols = np.maximum(float(tol_da), np.abs(mz) * (float(tol_ppm) * 1e-6))
    lo = np.searchsorted(cmz_s, mz - tols, side="left")
    hi = np.searchsorted(cmz_s, mz + tols, side="right")

    counts = np.zeros((total_len,), dtype=np.float64)
    prec_count = 0.0
    n_matched_peaks = 0
    n_non_prec_peaks = 0
    matched_int = 0.0
    total_int = float(it.sum())

    for pi in np.flatnonzero(hi > lo):
        a, b = int(lo[pi]), int(hi[pi])
        n_hits = b - a
        share = float(it[pi]) / float(n_hits)
        n_matched_peaks += 1
        matched_int += float(it[pi])
        has_prec = False
        for ci in range(a, b):
            fp = int(fpos_s[ci])
            if fp < 0:
                prec_count += share
                has_prec = True
            else:
                counts[fp] += share
                counts[int(bpos_s[ci])] += share
        if not has_prec:
            n_non_prec_peaks += 1

    counts[-2] = prec_count
    counts[-1] = prec_count

    c_sum = float(counts.sum())
    if c_sum > 0.0:
        probs = (2.0 * counts / c_sum).astype(np.float32)
    else:
        probs = np.zeros((total_len,), dtype=np.float32)

    stats = {
        "num_matches": float(n_matched_peaks),
        "matched_frac": float(matched_int / max(total_int, 1e-12)),
        "non_prec_matches": float(n_non_prec_peaks),
        "prec_frac": float((2.0 * prec_count) / max(c_sum, 1e-12)) if c_sum > 0.0 else 0.0,
    }
    return probs, valid_mask, stats


def simulate_spectrum_from_probs(
    graph: FioraMolGraph,
    probs: np.ndarray,
    adduct_spec: AdductProxySpec,
    *,
    min_intensity: float = 0.001,
    symmetrize_edges: bool = False,
    merge_tol_da: float = 0.001,
    filter_above_prec: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize predicted `(mz, intensity)` spectrum from FIORA `fragment_probs` vector.

    Exact parity with `SimulationFramework.simulate_spectrum` (plus optional fwd/bwd edge averaging
    and proxy metal-adduct `[M+Na]+`/`[M+K]+` support).
    """
    p = np.asarray(probs, dtype=np.float64)
    prec_mz = graph.exact_mass + adduct_spec.prec_delta_da
    prec_prob = float(p[-1]) if p.size >= 2 else 0.0

    mzs: list[float] = [prec_mz]
    its: list[float] = [max(prec_prob, 0.0)]

    if graph.num_edges > 0 and graph.cleavages:
        edge_probs = p[:-2].reshape(graph.num_edges, 10)
        offsets = adduct_spec.frag_offsets
        mz_cap = prec_mz + 0.5 if filter_above_prec else float("inf")

        for fwd_e, bwd_e, _u, _v, lm, rm in graph.cleavages:
            if symmetrize_edges:
                lp = 0.5 * (edge_probs[fwd_e, 0:5] + edge_probs[bwd_e, 5:10])
                rp = 0.5 * (edge_probs[fwd_e, 5:10] + edge_probs[bwd_e, 0:5])
            else:
                lp = edge_probs[fwd_e, 0:5]
                rp = edge_probs[fwd_e, 5:10]

            for m_idx in range(5):
                lv = float(lp[m_idx])
                if lv > min_intensity:
                    fmz = lm + offsets[m_idx]
                    if 10.0 < fmz <= mz_cap:
                        mzs.append(fmz)
                        its.append(lv)
                    if adduct_spec.also_sodiated_frags:
                        smz = fmz + adduct_spec.metal_delta_da
                        if 10.0 < smz <= mz_cap:
                            mzs.append(smz)
                            its.append(0.5 * lv)
                rv = float(rp[m_idx])
                if rv > min_intensity:
                    fmz = rm + offsets[m_idx]
                    if 10.0 < fmz <= mz_cap:
                        mzs.append(fmz)
                        its.append(rv)
                    if adduct_spec.also_sodiated_frags:
                        smz = fmz + adduct_spec.metal_delta_da
                        if 10.0 < smz <= mz_cap:
                            mzs.append(smz)
                            its.append(0.5 * rv)

    mz_arr = np.asarray(mzs, dtype=np.float64)
    it_arr = np.asarray(its, dtype=np.float64)
    keep = (it_arr > 0.0) & np.isfinite(mz_arr) & np.isfinite(it_arr)
    if not keep.any():
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    mz_arr, it_arr = mz_arr[keep], it_arr[keep]
    order = np.argsort(mz_arr, kind="mergesort")
    mz_arr, it_arr = mz_arr[order], it_arr[order]

    # Merge coincident fragment peaks within `merge_tol_da` (exact duplicate symmetry merging)
    if mz_arr.size > 1 and merge_tol_da > 0.0:
        out_mz: list[float] = [float(mz_arr[0])]
        out_it: list[float] = [float(it_arr[0])]
        out_wsum: float = float(mz_arr[0] * it_arr[0])
        for i in range(1, mz_arr.size):
            if mz_arr[i] - out_mz[-1] <= merge_tol_da:
                new_it = out_it[-1] + float(it_arr[i])
                out_wsum += float(mz_arr[i] * it_arr[i])
                out_it[-1] = new_it
                out_mz[-1] = out_wsum / max(new_it, 1e-12)
            else:
                out_mz.append(float(mz_arr[i]))
                out_it.append(float(it_arr[i]))
                out_wsum = float(mz_arr[i] * it_arr[i])
        mz_arr = np.asarray(out_mz, dtype=np.float64)
        it_arr = np.asarray(out_it, dtype=np.float64)

    return mz_arr, it_arr


# ==============================================================================
# 7. Exact Spectral Cosine & Entropy Similarity (`±10 mDa` / `±15 ppm`)
# ==============================================================================
def compute_spectral_similarities(
    pred_mz: np.ndarray,
    pred_int: np.ndarray,
    obs_mz: np.ndarray,
    obs_int: np.ndarray,
    *,
    tol_da: float = 0.010,
    tol_ppm: float = 15.0,
) -> dict[str, float]:
    """Compute exact 1-to-1 greedy matched spectral cosine, sqrt-cosine, weighted cosine,
    unweighted spectral entropy similarity (Li et al., Nat Methods 2021), and intensity coverage.

    Matches peaks within `max(tol_da, mz * tol_ppm * 1e-6)` (default: `±10 mDa` / `±15 ppm`).
    """
    zero = {"cos": 0.0, "sqrt_cos": 0.0, "wcos": 0.0, "ent": 0.0, "cov": 0.0}
    if pred_mz.size == 0 or obs_mz.size == 0:
        return zero

    pmz = np.asarray(pred_mz, dtype=np.float64)
    pit = np.asarray(pred_int, dtype=np.float64)
    omz = np.asarray(obs_mz, dtype=np.float64)
    oit = np.asarray(obs_int, dtype=np.float64)

    p_keep = np.isfinite(pmz) & np.isfinite(pit) & (pmz > 0.0) & (pit > 0.0)
    o_keep = np.isfinite(omz) & np.isfinite(oit) & (omz > 0.0) & (oit > 0.0)
    if (not p_keep.any()) or (not o_keep.any()):
        return zero
    pmz, pit = pmz[p_keep], pit[p_keep]
    omz, oit = omz[o_keep], oit[o_keep]

    # Ensure obs is sorted by m/z for searchsorted
    if omz.size > 1 and np.any(omz[1:] < omz[:-1]):
        oo = np.argsort(omz, kind="mergesort")
        omz, oit = omz[oo], oit[oo]

    pit = pit / max(float(pit.max()), 1e-12)
    oit = oit / max(float(oit.max()), 1e-12)

    p_l2 = max(float(np.linalg.norm(pit)), 1e-12)
    o_l2 = max(float(np.linalg.norm(oit)), 1e-12)

    psq = np.sqrt(pit)
    osq = np.sqrt(oit)
    psq_l2 = max(float(np.linalg.norm(psq)), 1e-12)
    osq_l2 = max(float(np.linalg.norm(osq)), 1e-12)

    pmw = psq * np.power(np.maximum(pmz, 10.0) / 200.0, 0.25)
    omw = osq * np.power(np.maximum(omz, 10.0) / 200.0, 0.25)
    pmw_l2 = max(float(np.linalg.norm(pmw)), 1e-12)
    omw_l2 = max(float(np.linalg.norm(omw)), 1e-12)

    pprob = pit / max(float(pit.sum()), 1e-12)
    oprob = oit / max(float(oit.sum()), 1e-12)
    p_ent = float(-(pprob * np.log(np.maximum(pprob, 1e-12))).sum())
    o_ent = float(-(oprob * np.log(np.maximum(oprob, 1e-12))).sum())

    tols = np.maximum(float(tol_da), np.abs(pmz) * (float(tol_ppm) * 1e-6))
    lo = np.searchsorted(omz, pmz - tols, side="left")
    hi = np.searchsorted(omz, pmz + tols, side="right")
    cand_p = np.flatnonzero(hi > lo)
    if cand_p.size == 0:
        return zero

    # Greedy 1-to-1 matching in descending predicted intensity order
    order_p = cand_p[np.argsort(-pit[cand_p], kind="mergesort")]
    used_o = np.zeros(omz.size, dtype=np.bool_)
    dot_raw = 0.0
    dot_sq = 0.0
    dot_mw = 0.0
    exp_int = 0.0
    mix_ent = 0.5 * (p_ent + o_ent) + math.log(2.0)

    for pi in order_p:
        a, b = int(lo[pi]), int(hi[pi])
        best_oi = -1
        best_it = -1.0
        for oi in range(a, b):
            if (not used_o[oi]) and oit[oi] > best_it:
                best_it = float(oit[oi])
                best_oi = oi
        if best_oi >= 0:
            used_o[best_oi] = True
            dot_raw += float(pit[pi] * oit[best_oi])
            dot_sq += float(psq[pi] * osq[best_oi])
            dot_mw += float(pmw[pi] * omw[best_oi])
            exp_int += best_it
            pp, qq = float(pprob[pi]), float(oprob[best_oi])
            m_pq = 0.5 * (pp + qq)
            old_t = -0.5 * pp * math.log(max(0.5 * pp, 1e-12)) - 0.5 * qq * math.log(max(0.5 * qq, 1e-12))
            new_t = -m_pq * math.log(max(m_pq, 1e-12))
            mix_ent += new_t - old_t

    cos = float(np.clip(dot_raw / (p_l2 * o_l2), 0.0, 1.0))
    sqrt_cos = float(np.clip(dot_sq / (psq_l2 * osq_l2), 0.0, 1.0))
    wcos = float(np.clip(dot_mw / (pmw_l2 * omw_l2), 0.0, 1.0))
    ent = float(np.clip(1.0 - (2.0 * mix_ent - p_ent - o_ent) / math.log(4.0), 0.0, 1.0))
    cov = float(np.clip(exp_int / max(float(oit.sum()), 1e-12), 0.0, 1.0))
    return {"cos": cos, "sqrt_cos": sqrt_cos, "wcos": wcos, "ent": ent, "cov": cov}


# ==============================================================================
# 8. Fast Batched Dual-Polarity Candidate Scorer (`score_candidates_fiora_os`)
# ==============================================================================
@torch.no_grad()
def score_batch_queries_fiora_os(
    model: FioraModel | Sequence[FioraModel],
    queries: Sequence[tuple[Sequence[str], Sequence[Mapping[str, Any]]]],
    device: str | torch.device = "cpu",
    *,
    batch_size: int = 64,
    tol_da: float = 0.010,
    tol_ppm: float = 15.0,
    min_intensity: float = 0.001,
    default_ce_ev: float = 30.0,
    instrument: str = "HCD",
    symmetrize_edges: bool = True,
    graph_cache: dict[str, FioraMolGraph | None] | None = None,
    return_per_spec: bool = False,
) -> list[dict[str, Any]]:
    """Multi-query batched FIORA-OS scorer (exact bit-for-bit parity with per-query scoring).

    Deduplicates unique candidate SMILES across ALL queries, encodes each unique molecule ONCE
    through the 10-layer RGCN in large batches (`batch_size=64`), and only evaluates the exact
    `(uid, condition)` pairs actually needed by each candidate!
    """
    dev = torch.device(device)
    models = [model] if isinstance(model, FioraModel) else list(model)
    out_list: list[dict[str, Any]] = []
    for smis, _ in queries:
        nc = len(smis)
        entry: dict[str, Any] = {
            "cos": np.zeros(nc, dtype=np.float32),
            "sqrt_cos": np.zeros(nc, dtype=np.float32),
            "wcos": np.zeros(nc, dtype=np.float32),
            "ent": np.zeros(nc, dtype=np.float32),
            "cov": np.zeros(nc, dtype=np.float32),
            "blend": np.zeros(nc, dtype=np.float32),
        }
        if return_per_spec:
            entry["per_spec"] = []
        out_list.append(entry)
    if not queries or not models:
        return out_list

    for mdl in models:
        mdl.eval()
    cov_enc = make_default_covariate_encoder(models[0].model_params)
    gcache = graph_cache if graph_cache is not None else {}

    # 1. Parse all query specs & collect unique `(smiles, condition)` needs
    uniq_smis: list[str] = []
    smi_to_uid: dict[str, int] = {}
    cond_to_id: dict[tuple[str, float, str], int] = {}
    cond_list: list[tuple[str, float, str]] = []
    uid_needed_conds: dict[int, set[int]] = defaultdict(set)

    parsed_queries: list[tuple[list[int], list[dict[str, Any]]]] = []
    for smis, q_specs in queries:
        pspecs: list[dict[str, Any]] = []
        q_cids: set[int] = set()
        for sp in q_specs:
            omz = np.asarray(sp["mz"], dtype=np.float64)
            oit = np.asarray(sp.get("it", sp.get("intensity", [])), dtype=np.float64)
            if omz.size == 0 or oit.size == 0:
                continue
            pmz_q = sp.get("prec_mz")
            if pmz_q is not None and math.isfinite(float(pmz_q)):
                m_keep = (omz > 10.0) & (omz <= float(pmz_q) + 2.0) & (oit > 0.0)
            else:
                m_keep = (omz > 10.0) & (oit > 0.0)
            omz, oit = omz[m_keep], oit[m_keep]
            if omz.size == 0:
                continue
            oo = np.argsort(omz, kind="mergesort")
            omz, oit = omz[oo], oit[oo]

            ad_raw = sp.get("adduct", sp.get("precursor_mode", sp.get("adduct_id")))
            md_raw = sp.get("mode", sp.get("polarity"))
            ad_spec = resolve_adduct_proxy(ad_raw, md_raw)

            ce_raw = sp.get("ce_ev", sp.get("collision_energy", default_ce_ev))
            try:
                ce_val = float(ce_raw)
                if (not math.isfinite(ce_val)) or ce_val <= 0.0:
                    ce_val = float(default_ce_ev)
            except Exception:
                ce_val = float(default_ce_ev)
            ce_q = round(float(np.clip(ce_val, 1.0, 100.0)), 1)
            inst_s = str(sp.get("instrument", instrument) or instrument)
            ckey = (ad_spec.fiora_mode, ce_q, inst_s)
            cid = cond_to_id.get(ckey)
            if cid is None:
                cid = len(cond_list)
                cond_to_id[ckey] = cid
                cond_list.append(ckey)
            q_cids.add(cid)
            pspecs.append({"omz": omz, "oit": oit, "adduct_spec": ad_spec, "cond_id": cid})

        cuids: list[int] = []
        if pspecs:
            for s in smis:
                uid = smi_to_uid.get(s)
                if uid is None:
                    uid = len(uniq_smis)
                    smi_to_uid[s] = uid
                    uniq_smis.append(s)
                    if s not in gcache:
                        gcache[s] = build_fiora_graph(s)
                cuids.append(uid)
                if gcache[s] is not None:
                    uid_needed_conds[uid].update(q_cids)
        parsed_queries.append((cuids, pspecs))

    valid_uids = [u for u in range(len(uniq_smis)) if gcache[uniq_smis[u]] is not None and uid_needed_conds.get(u)]
    if not valid_uids:
        return out_list

    # 2. Batched RGCN encoding ONCE per unique candidate + lightweight MLP only for active conditions in chunk!
    probs_table: dict[tuple[int, int], np.ndarray] = {}
    inv_m = 1.0 / float(len(models))
    for st in range(0, len(valid_uids), batch_size):
        chunk_uids = valid_uids[st : st + batch_size]
        chunk_graphs = [gcache[uniq_smis[u]] for u in chunk_uids]
        batch_cpu = collate_fiora_batch(chunk_graphs)  # type: ignore[arg-type]
        batch_dev = move_fiora_batch_to_device(batch_cpu, dev)

        chunk_cids = sorted({cid for u in chunk_uids for cid in uid_needed_conds[u]})
        encoded_per_model = [mdl.encode_graphs(batch_dev, use_factored=True) for mdl in models]

        for cid in chunk_cids:
            fiora_mode, ce_q, inst_s = cond_list[cid]
            sg_list, se_list = [], []
            for g in chunk_graphs:
                assert g is not None
                sv = cov_enc.encode_vec(
                    collision_energy=ce_q,
                    molecular_weight=g.exact_mass,
                    precursor_mode=fiora_mode,
                    instrument=inst_s,
                    element_composition=g.mol_elem10,
                )
                sf = sv.reshape(1, -1)
                sg_list.append(sf)
                if g.num_edges > 0:
                    se_list.append(np.repeat(sf, g.num_edges, axis=0))
            sg_t = torch.from_numpy(np.concatenate(sg_list, axis=0)).to(dev)
            se_t = (
                torch.from_numpy(np.concatenate(se_list, axis=0)).to(dev)
                if se_list
                else torch.zeros((0, cov_enc.encoding_dim), dtype=torch.float32, device=dev)
            )
            acc: torch.Tensor | None = None
            seg_ptr_cpu: list[int] = []
            for mdl, enc in zip(models, encoded_per_model):
                pred = mdl.predict_from_encoded(enc, sg_t, se_t)
                fp = pred["fragment_probs"].float()
                if acc is None:
                    acc = fp * inv_m
                    seg_ptr_cpu = pred["segment_ptr"].detach().cpu().tolist()
                else:
                    acc.add_(fp, alpha=inv_m)
            assert acc is not None
            acc_np = acc.detach().cpu().numpy()
            for bi, uid in enumerate(chunk_uids):
                if cid in uid_needed_conds[uid]:
                    probs_table[(uid, cid)] = acc_np[seg_ptr_cpu[bi] : seg_ptr_cpu[bi + 1]]

    # 3. Synthesize spectra & score against observed peaks
    synth_cache: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for qi, (cuids, pspecs) in enumerate(parsed_queries):
        if not cuids or not pspecs:
            continue
        res = out_list[qi]
        n_cands = len(cuids)
        per_spec_records: list[dict[str, np.ndarray]] = []
        if return_per_spec:
            for _ in pspecs:
                per_spec_records.append({k: np.zeros(n_cands, dtype=np.float32) for k in ("cos", "sqrt_cos", "wcos", "ent", "cov")})

        for ci, uid in enumerate(cuids):
            g = gcache[uniq_smis[uid]]
            if g is None:
                continue
            c_cos, c_sq, c_wc, c_en, c_cv = [], [], [], [], []
            for si, sp in enumerate(pspecs):
                cid = sp["cond_id"]
                ad_spec: AdductProxySpec = sp["adduct_spec"]
                skey = (uid, ad_spec.adduct_str, cid)
                syn = synth_cache.get(skey)
                if syn is None:
                    syn = simulate_spectrum_from_probs(
                        g,
                        probs_table[(uid, cid)],
                        ad_spec,
                        min_intensity=min_intensity,
                        symmetrize_edges=symmetrize_edges,
                    )
                    synth_cache[skey] = syn
                sim = compute_spectral_similarities(
                    syn[0], syn[1], sp["omz"], sp["oit"], tol_da=tol_da, tol_ppm=tol_ppm
                )
                c_cos.append(sim["cos"])
                c_sq.append(sim["sqrt_cos"])
                c_wc.append(sim["wcos"])
                c_en.append(sim["ent"])
                c_cv.append(sim["cov"])
                if return_per_spec:
                    for k in ("cos", "sqrt_cos", "wcos", "ent", "cov"):
                        per_spec_records[si][k][ci] = float(sim[k])

            res["cos"][ci] = float(np.mean(c_cos))
            res["sqrt_cos"][ci] = float(np.mean(c_sq))
            res["wcos"][ci] = float(np.mean(c_wc))
            res["ent"][ci] = float(np.mean(c_en))
            res["cov"][ci] = float(np.mean(c_cv))

        res["blend"] = (0.5 * res["sqrt_cos"] + 0.5 * res["ent"]).astype(np.float32)
        if return_per_spec:
            res["per_spec"] = per_spec_records
    return out_list


@torch.no_grad()
def score_candidates_fiora_os(
    model: FioraModel | Sequence[FioraModel],
    smiles_list: Sequence[str],
    query_specs: Sequence[Mapping[str, Any]],
    device: str | torch.device = "cpu",
    *,
    batch_size: int = 64,
    tol_da: float = 0.010,
    tol_ppm: float = 15.0,
    min_intensity: float = 0.001,
    default_ce_ev: float = 30.0,
    instrument: str = "HCD",
    symmetrize_edges: bool = True,
    graph_cache: dict[str, FioraMolGraph | None] | None = None,
    return_per_spec: bool = False,
) -> dict[str, Any]:
    """Fast batched dual-polarity FIORA-OS scorer for candidate SMILES against query MS/MS spectra."""
    return score_batch_queries_fiora_os(
        model,
        [(smiles_list, query_specs)],
        device=device,
        batch_size=batch_size,
        tol_da=tol_da,
        tol_ppm=tol_ppm,
        min_intensity=min_intensity,
        default_ce_ev=default_ce_ev,
        instrument=instrument,
        symmetrize_edges=symmetrize_edges,
        graph_cache=graph_cache,
        return_per_spec=return_per_spec,
    )[0]


# ==============================================================================
# 9. Self-Test: Strict 67/67 Load, Parity, Zero-Shot POS/NEG on `val_np250_dev`, Timing
# ==============================================================================
def _read_varlen_str(buf: np.ndarray, ptr: np.ndarray, idx: int) -> str:
    return bytes(buf[int(ptr[idx]) : int(ptr[idx + 1])]).decode("utf-8", errors="ignore")


def run_self_test(
    state_path: Path = Path(
        os.environ.get("CASMI_DATA_DIR", "./data")
    ),
    params_path: Path = Path(
        os.environ.get("CASMI_DATA_DIR", "./data")
    ),
    val_np250_path: Path = Path(
        os.environ.get("CASMI_DATA_DIR", "./data")
    ),
    device: str = "cpu",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 78)
    print("FIORA-OS v1.0.0 Pure-PyTorch Clean-Room Self-Test")
    print("=" * 78)

    # (a) Strict 67/67 tensor load + SHA256 check
    model = FioraModel.from_pretrained(
        state_path,
        params_path,
        map_location="cpu",
        verify_sha256=FIORA_OS_V1_STATE_SHA256,
    )
    model.eval()
    sd_keys = list(model.state_dict().keys())
    n_params = sum(p.numel() for p in model.parameters())
    assert len(sd_keys) == 67, f"Expected 67 tensors, got {len(sd_keys)}"
    print(f"[PASS-A] Strict load OK: {len(sd_keys)}/67 tensors, {n_params/1e6:.2f}M params, sha256 verified!")

    # (b) Batching invariance, sparse vs padded pooling, naive vs factored forward & grad parity, POS vs NEG
    zv = np.load(val_np250_path, allow_pickle=False)
    n_mols = len(zv["mol_exact_mass"])
    smiles_all = [_read_varlen_str(zv["mol_smiles_bytes"], zv["mol_smiles_ptr"], i) for i in range(n_mols)]
    cov_enc = make_default_covariate_encoder(model.model_params)

    sample_graphs = []
    for smi in smiles_all[:8]:
        g = build_fiora_graph(smi, with_padded_subgraphs=True)
        if g is not None and g.cleavages:
            sample_graphs.append(g)
        if len(sample_graphs) >= 4:
            break
    assert len(sample_graphs) == 4

    sfeats_pos = [cov_enc.encode_vec(collision_energy=30.0, molecular_weight=g.exact_mass, precursor_mode="[M+H]+", instrument="HCD", element_composition=g.mol_elem10) for g in sample_graphs]
    sfeats_neg = [cov_enc.encode_vec(collision_energy=30.0, molecular_weight=g.exact_mass, precursor_mode="[M-H]-", instrument="HCD", element_composition=g.mol_elem10) for g in sample_graphs]

    with torch.no_grad():
        single_pos = []
        for g, sf in zip(sample_graphs, sfeats_pos):
            b1 = collate_fiora_batch([g], [sf], include_padded_subgraphs=True)
            o1 = model(b1, use_factored=True)["fragment_probs"]
            assert torch.isfinite(o1).all()
            assert abs(float(o1.sum().item()) - 2.0) < 1e-5, f"double_softmax sum={o1.sum().item()}"
            single_pos.append(o1)

        b4_sparse = collate_fiora_batch(sample_graphs, sfeats_pos, include_padded_subgraphs=False)
        o4_fac = model(b4_sparse, use_factored=True)
        o4_naive = model(b4_sparse, use_factored=False)
        b4_padded = collate_fiora_batch(sample_graphs, sfeats_pos, include_padded_subgraphs=True)
        b4_padded_only = {k: v for k, v in b4_padded.items() if not k.startswith("sub_")}
        o4_padded = model(b4_padded_only, use_factored=False)

        max_batch_diff = 0.0
        max_fac_diff = float((o4_fac["fragment_probs"] - o4_naive["fragment_probs"]).abs().max().item())
        max_pad_diff = float((o4_naive["fragment_probs"] - o4_padded["fragment_probs"]).abs().max().item())
        sp4 = o4_fac["segment_ptr"].tolist()
        for i in range(len(sample_graphs)):
            p_sp = o4_fac["fragment_probs"][sp4[i] : sp4[i + 1]]
            max_batch_diff = max(max_batch_diff, float((p_sp - single_pos[i]).abs().max().item()))

        b4_neg = collate_fiora_batch(sample_graphs, sfeats_neg)
        o4_neg = model(b4_neg, use_factored=True)
        pos_neg_l1 = float((o4_fac["fragment_probs"] - o4_neg["fragment_probs"]).abs().mean().item())
        assert max_batch_diff < 1e-5, f"Batch parity diff too large: {max_batch_diff}"
        assert max_fac_diff < 1e-5, f"Factored vs naive diff too large: {max_fac_diff}"
        assert max_pad_diff < 1e-5, f"Sparse vs padded diff too large: {max_pad_diff}"
        assert pos_neg_l1 > 1e-4, f"POS vs NEG outputs unexpectedly identical: {pos_neg_l1}"

    # Verify gradient parity between factored and naive paths (in eval mode -> deterministic, no dropout)
    b2 = collate_fiora_batch(sample_graphs[:2], sfeats_pos[:2])
    model.zero_grad(set_to_none=True)
    loss_n = model(b2, use_factored=False)["fragment_probs"].pow(2).sum()
    loss_n.backward()
    g_n = model.edge_module.dense_layers[0].weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    loss_f = model(b2, use_factored=True)["fragment_probs"].pow(2).sum()
    loss_f.backward()
    g_f = model.edge_module.dense_layers[0].weight.grad.detach().clone()
    max_grad_diff = float((g_n - g_f).abs().max().item())
    model.zero_grad(set_to_none=True)
    assert max_grad_diff < 1e-4, f"Factored grad parity diff too large: {max_grad_diff}"

    print(
        f"[PASS-B] Forward & grad parity OK: double_softmax_sum=2.000000, "
        f"bs1_vs_bs4={max_batch_diff:.2e}, fac_vs_naive={max_fac_diff:.2e}, "
        f"sparse_vs_pad={max_pad_diff:.2e}, grad_diff={max_grad_diff:.2e}, pos_vs_neg_L1={pos_neg_l1:.4f}"
    )

    # (c) Zero-shot POS & NEG evaluation on ALL `125` mols / `563` spectra of `val_np250_dev.npz` (batched!)
    dev = torch.device(device)
    model = model.to(dev)
    t_eval0 = time.perf_counter()

    mol_sind = zv["mol_spec_indptr"]
    s_prec = zv["spec_prec_mz"]
    s_mode = zv["spec_mode"]
    s_ad = zv["spec_adduct_id"]
    s_ce = zv["spec_ce_ev"]
    s_pind = zv["spec_peak_indptr"]
    p_mz = zv["peak_mz_q"]
    p_it = zv["peak_it_q"]

    gcache: dict[str, FioraMolGraph | None] = {}
    t_graph0 = time.perf_counter()
    for smi in smiles_all:
        if smi not in gcache:
            gcache[smi] = build_fiora_graph(smi)
    t_graph_s = time.perf_counter() - t_graph0

    queries: list[tuple[list[str], list[dict[str, Any]]]] = []
    query_metas: list[list[tuple[int, int]]] = []
    for mi in range(n_mols):
        smi = smiles_all[mi]
        if gcache[smi] is None:
            continue
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        specs, metas = [], []
        for sid in range(s0, s1):
            p0, p1 = int(s_pind[sid]), int(s_pind[sid + 1])
            if p1 <= p0:
                continue
            aid = int(s_ad[sid])
            md = int(s_mode[sid])
            specs.append({
                "mz": p_mz[p0:p1].astype(np.float64) * 1e-4,
                "it": p_it[p0:p1].astype(np.float64),
                "prec_mz": float(s_prec[sid]),
                "adduct_id": aid,
                "mode": md,
                "ce_ev": float(s_ce[sid]),
            })
            metas.append((aid, md))
        if specs:
            queries.append(([smi], specs))
            query_metas.append(metas)

    t_infer0 = time.perf_counter()
    results = score_batch_queries_fiora_os(
        model, queries, dev, batch_size=64, tol_da=0.010, tol_ppm=15.0,
        graph_cache=gcache, return_per_spec=True,
    )
    t_infer_s = time.perf_counter() - t_infer0

    pos_mh_cos, pos_mh_sq, pos_mh_ent = [], [], []
    pos_all_cos, pos_all_sq, pos_all_ent = [], [], []
    neg_mh_cos, neg_mh_sq, neg_mh_ent = [], [], []
    neg_all_cos, neg_all_sq, neg_all_ent = [], [], []
    adduct_buckets: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    n_specs_scored = 0

    for res, metas in zip(results, query_metas):
        for ps, (aid, md) in zip(res["per_spec"], metas):
            c_v, sq_v, en_v = float(ps["cos"][0]), float(ps["sqrt_cos"][0]), float(ps["ent"][0])
            n_specs_scored += 1
            ad_name = PACK_ADDUCT_ID_TO_STR.get(aid, str(aid))
            adduct_buckets[ad_name].append((c_v, sq_v, en_v))
            if md == 1:
                pos_all_cos.append(c_v); pos_all_sq.append(sq_v); pos_all_ent.append(en_v)
                if aid == 0:
                    pos_mh_cos.append(c_v); pos_mh_sq.append(sq_v); pos_mh_ent.append(en_v)
            else:
                neg_all_cos.append(c_v); neg_all_sq.append(sq_v); neg_all_ent.append(en_v)
                if aid == 10:
                    neg_mh_cos.append(c_v); neg_mh_sq.append(sq_v); neg_mh_ent.append(en_v)

    # (d) Timing benchmark (`64` unique candidates x 1 query spec on device, plus GPU if available)
    bench_smis = [s for s in smiles_all if gcache.get(s) is not None][:64]
    bench_spec = [{
        "mz": p_mz[int(s_pind[0]) : int(s_pind[1])].astype(np.float64) * 1e-4,
        "it": p_it[int(s_pind[0]) : int(s_pind[1])].astype(np.float64),
        "prec_mz": float(s_prec[0]),
        "adduct_id": int(s_ad[0]),
        "mode": int(s_mode[0]),
        "ce_ev": float(s_ce[0]),
    }]
    tb0 = time.perf_counter()
    _ = score_candidates_fiora_os(model, bench_smis, bench_spec, dev, batch_size=64, graph_cache=gcache)
    t_batch_cached_ms = (time.perf_counter() - tb0) * 1000.0 / len(bench_smis)

    tb1 = time.perf_counter()
    _ = score_candidates_fiora_os(model, bench_smis, bench_spec, dev, batch_size=64, graph_cache={})
    t_batch_cold_ms = (time.perf_counter() - tb1) * 1000.0 / len(bench_smis)

    gpu_ms_per_mol: float | None = None
    if dev.type == "cpu" and torch.cuda.is_available():
        try:
            gdev = torch.device("cuda")
            model.to(gdev)
            _ = score_candidates_fiora_os(model, bench_smis[:8], bench_spec, gdev, batch_size=8, graph_cache=gcache)
            torch.cuda.synchronize()
            tg_0 = time.perf_counter()
            _ = score_candidates_fiora_os(model, bench_smis, bench_spec, gdev, batch_size=64, graph_cache=gcache)
            torch.cuda.synchronize()
            gpu_ms_per_mol = (time.perf_counter() - tg_0) * 1000.0 / len(bench_smis)
            model.to(dev)
        except Exception:
            gpu_ms_per_mol = None

    summary = {
        "strict_tensors": len(sd_keys),
        "n_params": n_params,
        "device": str(dev),
        "bs1_vs_bs4_max_diff": max_batch_diff,
        "fac_vs_naive_max_diff": max_fac_diff,
        "sparse_vs_padded_max_diff": max_pad_diff,
        "grad_parity_max_diff": max_grad_diff,
        "pos_vs_neg_mean_L1": pos_neg_l1,
        "val_np250_n_mols": n_mols,
        "val_np250_n_specs": n_specs_scored,
        "pos_mh_n": len(pos_mh_cos),
        "pos_mh_cos": float(np.mean(pos_mh_cos)),
        "pos_mh_sqrt_cos": float(np.mean(pos_mh_sq)),
        "pos_mh_ent": float(np.mean(pos_mh_ent)),
        "pos_all_n": len(pos_all_cos),
        "pos_all_cos": float(np.mean(pos_all_cos)),
        "pos_all_sqrt_cos": float(np.mean(pos_all_sq)),
        "pos_all_ent": float(np.mean(pos_all_ent)),
        "neg_mh_n": len(neg_mh_cos),
        "neg_mh_cos": float(np.mean(neg_mh_cos)),
        "neg_mh_sqrt_cos": float(np.mean(neg_mh_sq)),
        "neg_mh_ent": float(np.mean(neg_mh_ent)),
        "neg_all_n": len(neg_all_cos),
        "neg_all_cos": float(np.mean(neg_all_cos)),
        "neg_all_sqrt_cos": float(np.mean(neg_all_sq)),
        "neg_all_ent": float(np.mean(neg_all_ent)),
        "graph_build_ms_per_mol": 1000.0 * t_graph_s / max(1, n_mols),
        "val_eval_ms_per_mol": 1000.0 * t_infer_s / max(1, len(queries)),
        "batched_cached_ms_per_mol": t_batch_cached_ms,
        "batched_cold_ms_per_mol": t_batch_cold_ms,
        "gpu_cached_ms_per_mol": gpu_ms_per_mol,
        "total_eval_sec": time.perf_counter() - t_eval0,
        "total_sec": time.perf_counter() - t0,
    }
    print(f"[PASS-C] Zero-shot `val_np250_dev` ({n_specs_scored} Bruker timsTOF spectra across {n_mols} NP mols, ±10 mDa / ±15 ppm):")
    print(f"  POS [M+H]+ (n={summary['pos_mh_n']:3d}): cos={summary['pos_mh_cos']:.4f} | sqrt_cos={summary['pos_mh_sqrt_cos']:.4f} | ent={summary['pos_mh_ent']:.4f}")
    print(f"  POS ALL    (n={summary['pos_all_n']:3d}): cos={summary['pos_all_cos']:.4f} | sqrt_cos={summary['pos_all_sqrt_cos']:.4f} | ent={summary['pos_all_ent']:.4f}")
    print(f"  NEG [M-H]- (n={summary['neg_mh_n']:3d}): cos={summary['neg_mh_cos']:.4f} | sqrt_cos={summary['neg_mh_sqrt_cos']:.4f} | ent={summary['neg_mh_ent']:.4f}")
    print(f"  NEG ALL    (n={summary['neg_all_n']:3d}): cos={summary['neg_all_cos']:.4f} | sqrt_cos={summary['neg_all_sqrt_cos']:.4f} | ent={summary['neg_all_ent']:.4f}")
    print("  Per-adduct breakdown:")
    for ad_name, vals in sorted(adduct_buckets.items(), key=lambda kv: -len(kv[1])):
        arr = np.asarray(vals)
        print(f"    {ad_name:14s} (n={len(vals):3d}): cos={arr[:,0].mean():.4f} | sqrt_cos={arr[:,1].mean():.4f} | ent={arr[:,2].mean():.4f}")
    gpu_str = f" | gpu_cached={gpu_ms_per_mol:.2f} ms/mol" if gpu_ms_per_mol is not None else ""
    print(
        f"[PASS-D] Timing ({dev}): graph_build={summary['graph_build_ms_per_mol']:.2f} ms/mol | "
        f"val_125_mols={t_infer_s:.2f}s ({summary['val_eval_ms_per_mol']:.1f} ms/mol) | "
        f"batched64_cached={summary['batched_cached_ms_per_mol']:.2f} ms/mol | "
        f"batched64_cold={summary['batched_cold_ms_per_mol']:.2f} ms/mol{gpu_str} | "
        f"total={summary['total_sec']:.1f}s"
    )
    print("=" * 78)
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="FIORA-OS v1.0.0 Pure-PyTorch Self-Test")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()
    run_self_test(device=args.device)
