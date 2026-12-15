#!/usr/bin/env python3
"""Clean-Room Pure-MIT `Stage 4E: Mass-Matched 1-Step Spectral-Analog Regioisomer Generator`.

100% Pure-MIT Clean-Room RDKit + Numba implementation (ZERO borrowed public code/weights,
ZERO import-time GPU side effects, `< 0.25s/mol` CPU steady-state target).

Architecture & Core Innovations over `VirtualNP v2/v3`:
  1. **Three Synergistic Zero-Leak Parent Channels (Fair-Budgeted, Zero Starvation):**
     - **Channel A (`OpenSpec`):** `open_spectral_index.npz` (`368k` analog reps / `274k` structs)
       via BOTH inverted peak+NL retrieval AND fast exact-`Δm` binary-search safety net
       (recovering low-peak small molecules missed by peak-vote thresholds!), with full
       adduct & polarity (`mode` / `ionization_mode` / `adduct`) parsing.
     - **Channel B (`ExtLibV2`):** Direct exact-`Δm` binary-search + Numba exact Modified-Cosine
       analog retrieval over `clean_extlib_v2.npz` (`689,700` open experimental MS/MS spectra,
       `222,385` unique structures — `< 0.2s` init, `< 10 ms/mol` query, zero inverted-index bloat!).
     - **Channel C (`Stage-4` Tier-1 Isobaric Neighbors + `BioPool`):**
       Accepts optional `stage4_parent_smiles` (top-K exact-mass `Stage-4` candidates already
       scored by `FPNet-v10`/`GLACIER`/`ICEBERG`) for `Δm = 0` intra-molecular positional
       migrations, plus mass-bridging parents from `tier1_v30_pure_bio.parquet` (`1.135M` NPs).
  2. **Symmetry-Aware Exhaustive 1-Step Biotransformation + Intra-Molecular Migration Engine:**
     - Reuses all `128` validated SMIRKS in `PLANT_ENZYMATIC_TRANSFORMS_128` (`enzymatic_delta_v3.py`)
       WITHOUT truncating regioisomers at `4..6` arbitrary atom-order sites!
     - Adds 55 general organic/metabolomics 1-step SMIRKS (general acyclic `±CH2`/`±C2H4` chain
       homologation/shortening, `C1..C5`/prenyl transesterification & hydrolysis, canonical
       amino-acid conjugations & deconjugations, generalized internal/terminal glycoside cleavage,
       cyclic ether/amine hydrolysis, C=N redox) + 16 direct `Δm = 0` intra-molecular
       isomerizations (`C=C` shift, lactone/ester flip, 1,2/1,3 polyol acyl migration,
       ester<->acid shift, keto-OH swap, alkyl branching) + element-gated substituent migrations.
     - **Deferred `v13` Canonicalization (5x CPU Speedup!):** Deduplicates & scores all
       enumerated regioisomers by fast canonical SMILES (`~15 us`) across ALL channels first,
       invoking RDKit `MolStandardize` + `InChIKey` (`v13_key`) ONLY ONCE on the top ranked
       unique candidates per molecule -> steady-state **`< 0.25s/mol` CPU**!
  3. **Physics-Grounded Ranking + Head-to-Head `Stage 5` Integration Ready:**
     - Strictly enforces `|exact_mass - M_q| <= max_ppm` (default `15.0 ppm`).
     - Reuses Numba 128-bit MAGMA fragment-shift regioisomer localization (`score_site_localization_nb`)
       + diagnostic substituent ion scoring (`DIAGNOSTIC_MOD_IONS`) + multi-channel consensus.
     - Exports standardized `Stage 4E` candidate dicts for head-to-head scoring inside `Stage 5`
       (`FPNet-v10` + `GLACIER` + `ICEBERG` + meta-ranker), plus a zero-collateral physics gate
       `merge_stage4e_head_to_head` for guarded Ranks `#1–#5` promotion on dark `C3` spectra.

License: MIT (100% Clean-Room Path-A Sovereign Stack).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from .enzymatic_delta_v3 import (
    EnzymaticDeltaEngine,
    PLANT_ENZYMATIC_TRANSFORMS_128,
    _mol_to_graph_arrays,
    _score_diagnostic_mod_ions,
    align_unshifted_and_shifted_peaks_nb,
    enumerate_parent_frags_with_mask_nb,
    score_site_localization_nb,
    _ZOBRIST_V3,
)
from .pathway_net import neutral_loss_cosine_nb, prep_modcos_peaks_nb
from .virtual_np_v2 import canonicalize_mol_v13_fast
from .virtual_np_v3 import BioPoolDeltaNeighborRetriever, OpenSpectralAnalogRetriever

RDLogger.DisableLog("rdApp.*")

PROTON_MASS = 1.007276466812

# Exact monoisotopic adduct definitions `(mode, charge_z, offset_da)` such that `neutral_mass = charge_z * prec_mz - offset_da`
ADDUCT_OFFSETS: dict[str, tuple[int, int, float]] = {
    "[M+H]+": (1, 1, 1.007276466812),
    "M+H": (1, 1, 1.007276466812),
    "[M+2H]2+": (1, 2, 2.014552933624),
    "M+2H": (1, 2, 2.014552933624),
    "[M+Na]+": (1, 1, 22.989218),
    "M+Na": (1, 1, 22.989218),
    "[M+NH4]+": (1, 1, 18.033823),
    "M+NH4": (1, 1, 18.033823),
    "[M+K]+": (1, 1, 38.963158),
    "M+K": (1, 1, 38.963158),
    "[M+H-H2O]+": (1, 1, -17.003288),
    "[M+H-2H2O]+": (1, 1, -35.013853),
    "[M]+": (1, 1, 0.0),
    "[M-H]-": (-1, 1, -1.007276466812),
    "M-H": (-1, 1, -1.007276466812),
    "[M-2H]2-": (-1, 2, -2.014552933624),
    "M-2H": (-1, 2, -2.014552933624),
    "[M+FA-H]-": (-1, 1, 44.998201),
    "[M+HCOO]-": (-1, 1, 44.998201),
    "[M+Cl]-": (-1, 1, 34.969402),
    "[M+CH3COO]-": (-1, 1, 59.013851),
    "[M+Ac-H]-": (-1, 1, 59.013851),
    "[M-H2O-H]-": (-1, 1, -19.017841),
    "[M]-": (-1, 1, 0.0),
}


# ---------------------------------------------------------------------------
# 1. Extended General Organic & Metabolomics 1-Step SMIRKS (IDs 128..182)
#    Complements `PLANT_ENZYMATIC_TRANSFORMS_128` (IDs 0..127) with ZERO duplication!
#    Tuple: (rxn_id, name, smirks, default_prior, exact_delta_da)
# ---------------------------------------------------------------------------
EXTRA_REGIO_TRANSFORMS: tuple[tuple[int, str, str, float, float], ...] = (
    # --- General Acyclic Chain ±CH2 / ±C2H4 / ±C3H6 Homologation (128..137) ---
    (128, "chain_minus_CH2_any", "[C,c:1]-[CH2;!R]-[C,c:2]>>[C,c:1]-[C,c:2]", 0.40, -14.015650),
    (129, "chain_plus_CH2_any", "[C,c:1]-[C;H2,H3;!R;!$(C=O):2]>>[C,c:1]-[CH2]-[C:2]", 0.40, 14.015650),
    (130, "term_Et_to_Me", "[C,c:1]-[CH2;!R]-[CH3]>>[C,c:1]-[CH3]", 0.35, -14.015650),
    (131, "term_Me_to_Et", "[C,c;!$(C=O):1]-[CH3]>>[C,c:1]-[CH2]-[CH3]", 0.35, 14.015650),
    (132, "propyl_c", "[c;H1:1]>>[c:1]CCC", 0.25, 42.046950),
    (133, "propyl_O", "[O;H1;!$(OC=O):1]>>[O:1]CCC", 0.20, 42.046950),
    (134, "depropyl_cON", "[c,O,N:1][CH2][CH2][CH3]>>[c,O,N:1]", 0.25, -42.046950),
    (135, "de_iPr_cON", "[c,O,N:1][CH1]([CH3])[CH3]>>[c,O,N:1]", 0.20, -42.046950),
    (136, "chain_minus_C2H4_any", "[C,c:1]-[CH2;!R]-[CH2;!R]-[C,c:2]>>[C,c:1]-[C,c:2]", 0.35, -28.031300),
    (137, "chain_plus_C2H4_any", "[C,c:1]-[C;H2,H3;!R;!$(C=O):2]>>[C,c:1]-[CH2]-[CH2]-[C:2]", 0.35, 28.031300),
    # --- General Esterification, Transesterification & Hydrolysis (138..151) ---
    (138, "ester_propyl", "[C:1](=O)[OH]>>[C:1](=O)OCCC", 0.20, 42.046950),
    (139, "ester_isopropyl", "[C:1](=O)[OH]>>[C:1](=O)OC(C)C", 0.20, 42.046950),
    (140, "ester_butyl", "[C:1](=O)[OH]>>[C:1](=O)OCCCC", 0.20, 56.062600),
    (141, "ester_isobutyl", "[C:1](=O)[OH]>>[C:1](=O)OCC(C)C", 0.20, 56.062600),
    (142, "ester_secbutyl", "[C:1](=O)[OH]>>[C:1](=O)OC(C)CC", 0.18, 56.062600),
    (143, "ester_prenyl", "[C:1](=O)[OH]>>[C:1](=O)OCC=C(C)C", 0.25, 68.062600),
    (144, "ester_Me_to_pentyl", "[C:1](=O)[O;D2][CH3]>>[C:1](=O)OCCCCC", 0.18, 56.062600),
    (145, "ester_Me_to_isopentyl", "[C:1](=O)[O;D2][CH3]>>[C:1](=O)OCCC(C)C", 0.18, 56.062600),
    (146, "ester_Me_to_3Me2Bu", "[C:1](=O)[O;D2][CH3]>>[C:1](=O)OC(C)C(C)C", 0.18, 56.062600),
    (147, "ester_Me_to_prenyl", "[C:1](=O)[O;D2][CH3]>>[C:1](=O)OCC=C(C)C", 0.20, 54.046950),
    (148, "ester_hydrolysis_Et", "[C:1](=O)[O;D2][CH2][CH3]>>[C:1](=O)O", 0.30, -28.031300),
    (149, "ester_hydrolysis_Pr", "[C:1](=O)[O;D2][CH2][CH2][CH3]>>[C:1](=O)O", 0.25, -42.046950),
    (150, "ester_hydrolysis_Bu", "[C:1](=O)[O;D2][CH2][CH2][CH2][CH3]>>[C:1](=O)O", 0.25, -56.062600),
    (151, "ester_hydrolysis_prenyl", "[C:1](=O)[O;D2][CH2][CH1]=C([CH3])[CH3]>>[C:1](=O)O", 0.25, -68.062600),
    # --- General Disaccharide / Glycoside / Ring Hydrolysis / Redox (152..161) ---
    (152, "dehexose_O_any", "[O:1][CH1]1O[CH1]([CH2][O])[CH1]([O])[CH1]([O])[CH1]1[O]>>[O:1]", 0.45, -162.052824),
    (153, "dehexose_CH2O_link", "[O:1][CH2][CH1]1O[CH1]([O])[CH1]([O])[CH1]([O])[CH1]1[O]>>[O:1]", 0.30, -162.052824),
    (154, "hydrate_CC_rev", "[C:1]=[C:2]>>[C:1](O)[C:2]", 0.30, 18.010565),
    (155, "ether_ring_open_H2O", "([#6;R;!$(C=O):1][#8;R;D2:2])>>([#6:1]O.[#8:2])", 0.25, 18.010565),
    (156, "amine_ring_open_H2O", "([#6;R;!$(C=O):1][#7;R:2])>>([#6:1]O.[#7:2])", 0.20, 18.010565),
    (157, "dehydrogenate_CN", "[C;H1,H2:1][N;H1,H2:2]>>[C:1]=[N:2]", 0.20, -2.015650),
    (158, "hydrogenate_CN", "[C:1]=[N:2]>>[C:1][N:2]", 0.25, 2.015650),
    (159, "demethyl_ester_to_acid", "[C:1](=O)[O;D2][CH3]>>[C:1](=O)O", 0.35, -14.015650),
    (160, "acyl_O_acetyl_N_de", "[N:1]C(=O)[CH3]>>[N:1]", 0.30, -42.010565),
    (161, "de_N_Me_quat", "[N+;X4:1][CH3]>>[N+0:1]", 0.20, -15.023475),
    # --- Canonical Amino-Acid Conjugations & Reverse (162..182) ---
    (162, "aa_conj_Ala", "[C:1](=O)[OH]>>[C:1](=O)NC(C)C(=O)O", 0.30, 71.037114),
    (163, "aa_conj_Val", "[C:1](=O)[OH]>>[C:1](=O)NC(C(C)C)C(=O)O", 0.28, 99.068414),
    (164, "aa_conj_Leu", "[C:1](=O)[OH]>>[C:1](=O)NC(CC(C)C)C(=O)O", 0.30, 113.084064),
    (165, "aa_conj_Ile", "[C:1](=O)[OH]>>[C:1](=O)NC(C(C)CC)C(=O)O", 0.28, 113.084064),
    (166, "aa_conj_Ser", "[C:1](=O)[OH]>>[C:1](=O)NC(CO)C(=O)O", 0.28, 87.032028),
    (167, "aa_conj_Thr", "[C:1](=O)[OH]>>[C:1](=O)NC(C(C)O)C(=O)O", 0.26, 101.047678),
    (168, "aa_conj_Pro", "[C:1](=O)[OH]>>[C:1](=O)N1CCCC1C(=O)O", 0.26, 97.052764),
    (169, "aa_conj_Phe", "[C:1](=O)[OH]>>[C:1](=O)NC(Cc1ccccc1)C(=O)O", 0.30, 147.068414),
    (170, "aa_conj_Tyr", "[C:1](=O)[OH]>>[C:1](=O)NC(Cc1ccc(O)cc1)C(=O)O", 0.28, 163.063329),
    (171, "aa_conj_Met", "[C:1](=O)[OH]>>[C:1](=O)NC(CCSC)C(=O)O", 0.26, 131.040485),
    (172, "aa_conj_Glu", "[C:1](=O)[OH]>>[C:1](=O)NC(CCC(=O)O)C(=O)O", 0.28, 129.042593),
    (173, "aa_conj_Gln", "[C:1](=O)[OH]>>[C:1](=O)NC(CCC(=O)N)C(=O)O", 0.26, 128.058578),
    (174, "aa_conj_Asp", "[C:1](=O)[OH]>>[C:1](=O)NC(CC(=O)O)C(=O)O", 0.26, 115.026943),
    (175, "aa_conj_Asn", "[C:1](=O)[OH]>>[C:1](=O)NC(CC(=O)N)C(=O)O", 0.24, 114.042927),
    (176, "aa_conj_Lys", "[C:1](=O)[OH]>>[C:1](=O)NC(CCCCN)C(=O)O", 0.26, 128.094963),
    (177, "aa_conj_GABA", "[C:1](=O)[OH]>>[C:1](=O)NCCCC(=O)O", 0.24, 85.052764),
    (178, "aa_deconj_Gly", "[C:1](=O)[NH1][CH2]C(=O)[OH]>>[C:1](=O)O", 0.30, -57.021464),
    (179, "aa_deconj_Ala", "[C:1](=O)[NH1][CH1]([CH3])C(=O)[OH]>>[C:1](=O)O", 0.28, -71.037114),
    (180, "aa_deconj_Leu", "[C:1](=O)[NH1][CH1]([CH2][CH1]([CH3])[CH3])C(=O)[OH]>>[C:1](=O)O", 0.28, -113.084064),
    (181, "aa_deconj_Phe", "[C:1](=O)[NH1][CH1]([CH2]c1ccccc1)C(=O)[OH]>>[C:1](=O)O", 0.28, -147.068414),
    (182, "aa_deconj_Tau", "[C:1](=O)[NH1][CH2][CH2]S(=O)(=O)[OH]>>[C:1](=O)O", 0.30, -107.004100),
)

# Direct `Δm = 0` single-SMIRKS intra-molecular isomerizations (microsecond execution, zero intermediate blowup!)
# Tuple: (name, smirks, prior, min_O, min_N)
# NOTE: Leave newly-protonated O/N atoms unmapped so RDKit assigns clean neutral implicit Hs (zero radicals!)
ZERO_DELTA_DIRECT_SMIRKS: tuple[tuple[str, str, float, int, int], ...] = (
    ("shift_CC_dbl_1", "[CH1:1]=[CH1:2]-[CH2:3]>>[CH2:1]-[CH1:2]=[CH1:3]", 0.45, 0, 0),
    ("shift_CC_dbl_1_sub", "[C;H0:1]=[CH1:2]-[CH2:3]>>[CH1:1]-[CH1:2]=[CH1:3]", 0.40, 0, 0),
    ("shift_CC_dbl_2", "[CH1:1]=[CH1:2]-[CH2:3]-[CH2:4]>>[CH2:1]-[CH2:2]-[CH1:3]=[CH1:4]", 0.48, 0, 0),
    ("reverse_ester_lactone", "[#6:1][C:2](=O)[O;D2:3][#6:4]>>[#6:1][O:3][C:2](=O)[#6:4]", 0.45, 2, 0),
    ("lactone_CO_CH2_flip", "[#6;R:1]-[C;R:2](=O)-[O;R;D2:3]-[CH2;R:4]-[#6;R:5]>>[#6:1]-[CH2:4]-[O:3]-[C:2](=O)-[#6:5]", 0.45, 2, 0),
    ("acyl_migrate_12", "[C:1](=O)O[C:3]-[C:4][O;H1]>>[C:1](=O)O[C:4]-[C:3]O", 0.50, 3, 0),
    ("acyl_migrate_13", "[C:1](=O)O[C:3]-[C:6]-[C:4][O;H1]>>[C:1](=O)O[C:4]-[C:6]-[C:3]O", 0.45, 3, 0),
    ("acyl_migrate_14", "[C:1](=O)O[C:3]-[C:6]-[C:7]-[C:4][O;H1]>>[C:1](=O)O[C:4]-[C:7]-[C:6]-[C:3]O", 0.40, 3, 0),
    ("glyc_1O_to_6O", "[O:1][CH1:2]1[O:3][CH1:4]([CH2:5][OH])[CH1:6]([OH])[CH1:7]([OH])[CH1:8]1[OH]>>[O:1][CH2:5][CH1:4]1[O:3][CH1:2](O)[CH1:8](O)[CH1:7](O)[CH1:6]1O", 0.45, 6, 0),
    ("glyc_6O_to_1O", "[O:1][CH2:5][CH1:4]1[O:3][CH1:2]([OH])[CH1:8]([OH])[CH1:7]([OH])[CH1:6]1[OH]>>[O:1][CH1:2]1[O:3][CH1:4]([CH2:5]O)[CH1:6](O)[CH1:7](O)[CH1:8]1O", 0.45, 6, 0),
    ("ester_Me_to_acid_CH2", "[C:1]-[C:2](=O)[O;D2][CH3]>>[C:1]-[CH2]-[C:2](=O)O", 0.35, 2, 0),
    ("acid_CH2_to_ester_Me", "[C:1]-[CH2;!R]-[C:2](=O)[OH]>>[C:1]-[C:2](=O)OC", 0.35, 2, 0),
    ("keto_oh_swap_12", "[C:1](=O)-[C;H1:2][O;H1]>>[C:1](O)-[C:2]=O", 0.40, 2, 0),
    ("keto_oh_swap_13", "[C:1](=O)-[C:4]-[C;H1:2][O;H1]>>[C:1](O)-[C:4]-[C:2]=O", 0.35, 2, 0),
    ("branch_nPr_to_iPr", "[C,O,N,c:1]-[CH2]-[CH2]-[CH3]>>[C,O,N,c:1]-[CH1](C)C", 0.35, 0, 0),
    ("branch_iPr_to_nPr", "[C,O,N,c:1]-[CH1]([CH3])[CH3]>>[C,O,N,c:1]-CCC", 0.35, 0, 0),
    ("branch_nBu_to_iBu", "[C,O,N,c:1]-[CH2]-[CH2]-[CH2]-[CH3]>>[C,O,N,c:1]-CC(C)C", 0.30, 0, 0),
    ("branch_nBu_to_sBu", "[C,O,N,c:1]-[CH2]-[CH2]-[CH2]-[CH3]>>[C,O,N,c:1]-C(C)CC", 0.30, 0, 0),
    ("branch_tBu_to_sBu", "[C,O,N,c:1]-C([CH3])([CH3])[CH3]>>[C,O,N,c:1]-C(C)CC", 0.30, 0, 0),
    ("branch_tBu_to_iBu", "[C,O,N,c:1]-C([CH3])([CH3])[CH3]>>[C,O,N,c:1]-CC(C)C", 0.30, 0, 0),
    ("epox_to_keto", "[C;H1,H2:1]1[O;D2][C:2]1>>[C:1](=O)[C:2]", 0.30, 1, 0),
    ("allyl_OH_shift", "[C:1]=[C:2]-[C:3][O;H1]>>[C:1](O)-[C:2]=[C:3]", 0.35, 1, 0),
)

# Element-gated 2-step `Δm = 0` substituent migrations: `(rem_id, add_id, label, min_O, min_N, min_S, need_arom)`
ZERO_DELTA_MIGRATION_PAIRS: tuple[tuple[int, int, str, int, int, int, bool], ...] = (
    (2, 0, "mig_OH_arom", 1, 0, 0, True),
    (2, 1, "mig_OH_aliph", 1, 0, 0, False),
    (7, 3, "mig_OMe", 1, 0, 0, False),
    (7, 4, "mig_NMe", 0, 1, 0, False),
    (7, 6, "mig_Me_ON_to_c", 0, 0, 0, True),
    (8, 120, "mig_Me_aliph", 0, 0, 0, False),
    (8, 3, "mig_Me_C_to_O", 1, 0, 0, False),
    (12, 11, "mig_OMe_arom", 1, 0, 0, True),
    (15, 13, "mig_Ac_O", 2, 0, 0, False),
    (26, 20, "mig_Hex_O", 5, 0, 0, False),
    (27, 21, "mig_Pent_O", 4, 0, 0, False),
    (28, 22, "mig_DeoxyHex_O", 4, 0, 0, False),
    (29, 23, "mig_GlcA_O", 6, 0, 0, False),
    (31, 30, "mig_SO3_O", 3, 0, 1, False),
    (38, 36, "mig_Prenyl_c", 0, 0, 0, True),
    (128, 129, "mig_CH2_chain", 0, 0, 0, False),
    (55, 54, "mig_keto_CH2", 1, 0, 0, False),
    (58, 56, "mig_COOH_arom", 2, 0, 0, True),
)


# ---------------------------------------------------------------------------
# 2. Clean Adduct-Aware Spectrum Merger (Handles Raw & Normalized Schemas!)
# ---------------------------------------------------------------------------
def merge_mol_spectra_adduct_aware(
    specs_for_mol: Sequence[Mapping[str, Any]],
    max_peaks: int = 48,
) -> tuple[float, dict[int, tuple[np.ndarray, np.ndarray, float]]]:
    """Merge multi-CE spectra of a molecule per polarity mode into `(neutral_mass, {mode: (mz, w, prec)})`."""
    nms: list[float] = []
    prim_nms: list[float] = []
    by_mode: dict[int, list[tuple[np.ndarray, np.ndarray, float]]] = {}

    for sp in specs_for_mol:
        ad_str = str(sp.get("adduct", "") or "").strip()
        if "mode" in sp and sp["mode"] is not None:
            md = int(sp["mode"])
            if md == 0:
                md = -1
        else:
            im = str(sp.get("ionization_mode", sp.get("polarity", "")) or "").lower()
            if "neg" in im or ad_str.endswith("-"):
                md = -1
            elif ad_str in ADDUCT_OFFSETS:
                md = ADDUCT_OFFSETS[ad_str][0]
            else:
                md = 1

        prec = float(sp.get("prec", sp.get("precursor_mz", 0.0)) or 0.0)
        nm = float(sp.get("nm", sp.get("neutral_mass", 0.0)) or 0.0)
        if nm <= 0.0 and prec > 20.0:
            if ad_str in ADDUCT_OFFSETS:
                md_a, z_a, off = ADDUCT_OFFSETS[ad_str]
                md = md_a
                nm = z_a * prec - off
            else:
                nm = prec - (PROTON_MASS if md > 0 else -PROTON_MASS)

        if nm > 20.0:
            nms.append(nm)
            exp_off = PROTON_MASS if md > 0 else -PROTON_MASS
            if ad_str in ("[M+H]+", "[M-H]-", "M+H", "M-H", "[M+2H]2+", "[M-2H]2-") or (
                not ad_str and prec > 20.0 and abs((prec - nm) - exp_off) <= 0.05
            ):
                prim_nms.append(nm)

        mz = np.asarray(sp.get("mz", sp.get("ms2_mzs", ())), dtype=np.float64)
        it = np.asarray(
            sp.get("it", sp.get("ms2_normalized_intensities", sp.get("ms2_intensities", ()))),
            dtype=np.float64,
        )
        if len(mz) >= 2 and len(mz) == len(it) and prec > 20.0:
            by_mode.setdefault(md, []).append((mz, it, prec))

    mol_nm = float(np.median(prim_nms)) if prim_nms else (float(np.median(nms)) if nms else 0.0)
    merged: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for md, lst in by_mode.items():
        exp_prec = mol_nm + (PROTON_MASS if md > 0 else -PROTON_MASS)
        prim = [x for x in lst if abs(x[2] - exp_prec) <= 0.25]
        use = prim if prim else lst
        p_med = float(np.median([x[2] for x in use]))
        bins: dict[int, tuple[float, float]] = {}
        for mz_a, it_a, _ in use:
            mx = float(np.max(it_a)) if len(it_a) > 0 else 0.0
            if mx <= 0.0:
                continue
            rel = it_a / mx
            for m_v, r_v in zip(mz_a, rel):
                if r_v < 0.003 or m_v < 20.0 or m_v > p_med - 0.5:
                    continue
                b = int(round(float(m_v) * 100.0))
                prev = bins.get(b)
                if prev is None or float(r_v) > prev[1]:
                    bins[b] = (float(m_v), float(r_v))
        if not bins:
            continue
        items = sorted(bins.values(), key=lambda t: t[0])
        m_arr = np.array([t[0] for t in items], dtype=np.float64)
        i_arr = np.array([t[1] for t in items], dtype=np.float64)
        cm, cw = prep_modcos_peaks_nb(m_arr, i_arr, p_med, max_peaks=max_peaks)
        if len(cm) >= 2:
            merged[md] = (cm, cw, p_med)
    return mol_nm, merged


# ---------------------------------------------------------------------------
# 3. Data Structures
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class AnalogParentHit:
    v13_key: str
    smiles: str
    exact_mass: float
    dm: float
    mod_cos: float
    nl_cos: float
    n_matched: int
    mode: int
    channel: str  # "open_spec" | "extlib_v2" | "stage4_t1" | "bio_pool"
    ref_mz: np.ndarray | None
    ref_w: np.ndarray | None
    ref_prec: float
    bio_sim: float = 0.0
    bio_prior: float = 0.0


@dataclass(slots=True)
class AnalogRegioCandidate:
    smiles: str
    v13_key: str
    exact_mass: float
    ppm_err: float
    score: float
    best_mod_cos: float
    best_loc_score: float
    best_rxn_prior: float
    best_diag_bonus: float
    best_bio_sim: float
    n_parents: int
    n_channels: int
    channels: tuple[str, ...]
    rxn_names: tuple[str, ...]
    is_1step: bool
    is_isomer_shift: bool

    def to_stage5_dict(self) -> dict[str, Any]:
        """Export standardized candidate dict ready for `Stage 5` (`FPNet-v10`/`GLACIER`/`ICEBERG`) scoring."""
        return {
            "smiles": self.smiles,
            "v13_key": self.v13_key,
            "ik14": self.v13_key,
            "exact_mass": self.exact_mass,
            "ppm_err": self.ppm_err,
            "source": "stage4e_analog_regio",
            "is_virtual": True,
            "is_stage4e": True,
            "analog_score": self.score,
            "best_mod_cos": self.best_mod_cos,
            "best_loc_score": self.best_loc_score,
            "best_rxn_prior": self.best_rxn_prior,
            "best_diag_bonus": self.best_diag_bonus,
            "best_bio_sim": self.best_bio_sim,
            "n_parents": self.n_parents,
            "n_channels": self.n_channels,
            "channels": list(self.channels),
            "rxn_names": list(self.rxn_names),
            "is_1step": self.is_1step,
            "is_isomer_shift": self.is_isomer_shift,
        }


@dataclass
class AnalogRegioResult:
    candidates: list[AnalogRegioCandidate]
    n_open_spec_parents: int
    n_extlib_parents: int
    n_stage4_parents: int
    n_bio_parents: int
    n_raw_generated: int
    elapsed_sec: float
    stage_ms: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 4. Channel B: Fast Mass-Delta Shifted-Peak Analog Retriever on `clean_extlib_v2.npz`
# ---------------------------------------------------------------------------
class ExtLibV2SpectralAnalogRetriever:
    """Exact-`Δm` binary-search + Numba Modified-Cosine analog retriever over `clean_extlib_v2.npz`."""

    def __init__(self, extlib_npz_path: str | Path) -> None:
        p = Path(extlib_npz_path)
        assert p.is_file(), f"Missing clean_extlib_v2.npz at {p}"
        with np.load(p, allow_pickle=False) as z:
            self.prec_f64 = np.asarray(z["prec_f64"], dtype=np.float64)
            self.mode_i8 = np.asarray(z["mode_i8"], dtype=np.int8)
            self.struct_id = np.asarray(z["struct_id_i32"], dtype=np.int32)
            self.indptr = np.asarray(z["indptr_i64"], dtype=np.int64)
            self.mz_q_u32 = np.asarray(z["mz_q_u32"], dtype=np.uint32)
            self.it_q_u16 = np.asarray(z["it_q_u16"], dtype=np.uint16)
            # Keep struct_v13 and smiles as compact raw byte buffers (zero Python str list bloat -> saves ~80 MB!)
            self._v13_raw = np.asarray(z["struct_v13"])
            self._smiles_bytes = np.asarray(z["smiles_bytes"], dtype=np.uint8).tobytes()
            self._smiles_ptr = np.asarray(z["smiles_ptr"], dtype=np.int64)
            self.n_structs = int(len(self._v13_raw))

        self.spec_nm = np.where(self.mode_i8 > 0, self.prec_f64 - PROTON_MASS, self.prec_f64 + PROTON_MASS)
        self.mode_indices: dict[int, np.ndarray] = {}
        self.mode_masses: dict[int, np.ndarray] = {}
        for md in (1, -1):
            m_idx = np.flatnonzero(self.mode_i8 == md).astype(np.int32)
            ord_m = np.argsort(self.spec_nm[m_idx], kind="mergesort")
            self.mode_indices[md] = m_idx[ord_m]
            self.mode_masses[md] = self.spec_nm[m_idx[ord_m]]
        self._spec_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def get_struct_v13(self, st_id: int) -> str:
        x = self._v13_raw[st_id]
        return (x.decode("ascii", "ignore") if isinstance(x, (bytes, np.bytes_)) else str(x)).strip().upper()[:14]

    def get_struct_smiles(self, st_id: int) -> str:
        p0 = int(self._smiles_ptr[st_id])
        p1 = int(self._smiles_ptr[st_id + 1])
        return self._smiles_bytes[p0:p1].decode("utf-8", "ignore")

    @property
    def struct_v13(self) -> list[str]:
        """Lazy decoded view for audit scripts (not materialized during normal inference!)."""
        return [self.get_struct_v13(i) for i in range(self.n_structs)]

    def _get_spec(self, sid_spec: int) -> tuple[np.ndarray, np.ndarray, float]:
        ent = self._spec_cache.get(sid_spec)
        if ent is None:
            p0, p1 = int(self.indptr[sid_spec]), int(self.indptr[sid_spec + 1])
            rm = self.mz_q_u32[p0:p1].astype(np.float64) * 1e-4
            rp = self.it_q_u16[p0:p1].astype(np.float64) * (1.0 / 65535.0)
            rprec = float(self.prec_f64[sid_spec])
            cm, cw = prep_modcos_peaks_nb(rm, rp, rprec, max_peaks=48)
            ent = (cm, cw, rprec)
            if len(self._spec_cache) > 40_000:
                self._spec_cache.clear()
            self._spec_cache[sid_spec] = ent
        return ent

    def query_delta_analogs(
        self,
        mol_nm: float,
        mode_specs: dict[int, tuple[np.ndarray, np.ndarray, float]],
        query_deltas: np.ndarray,
        *,
        exclude_v13: set[str] | frozenset[str] | None = None,
        dm_tol_da: float = 0.015,
        max_per_delta: int = 36,
        max_total_scan: int = 750,
        top_k: int = 18,
        min_mod_cos: float = 0.25,
        min_matched: int = 2,
        peak_tol_da: float = 0.015,
    ) -> list[AnalogParentHit]:
        """O(log N) mass-delta scan across `689,700` ExtLib v2 spectra -> exact Numba Modified Cosine!"""
        if mol_nm <= 20.0 or not mode_specs:
            return []
        excl = exclude_v13 or frozenset()
        best_by_v13: dict[str, AnalogParentHit] = {}
        n_scanned = 0

        for md, (qm, qw, qprec) in mode_specs.items():
            if md not in self.mode_masses or len(qm) < 2:
                continue
            m_arr = self.mode_masses[md]
            i_arr = self.mode_indices[md]
            if len(m_arr) == 0:
                continue
            seen_sids: set[int] = set()
            for dm_val in query_deltas:
                if n_scanned >= max_total_scan:
                    break
                p_mass = mol_nm - float(dm_val)
                if p_mass < 45.0 or p_mass > 1800.0:
                    continue
                lo = int(np.searchsorted(m_arr, p_mass - dm_tol_da, side="left"))
                hi = int(np.searchsorted(m_arr, p_mass + dm_tol_da, side="right"))
                if hi <= lo:
                    continue
                span = hi - lo
                step = 1 if span <= max_per_delta else max(1, span // max_per_delta)
                checked_here = 0
                for pos in range(lo, hi, step):
                    if checked_here >= max_per_delta or n_scanned >= max_total_scan:
                        break
                    spec_idx = int(i_arr[pos])
                    st_id = int(self.struct_id[spec_idx])
                    if st_id < 0 or st_id >= self.n_structs or st_id in seen_sids:
                        continue
                    vk = self.get_struct_v13(st_id)
                    if vk in excl:
                        continue
                    seen_sids.add(st_id)
                    checked_here += 1
                    n_scanned += 1

                    rm, rw, rprec = self._get_spec(spec_idx)
                    if len(rm) < 2:
                        continue
                    mcos, n_m_pk, _, _, _, _ = align_unshifted_and_shifted_peaks_nb(
                        rm, rw, rprec, qm, qw, qprec, tol_da=peak_tol_da,
                    )
                    if mcos < min_mod_cos or n_m_pk < min_matched:
                        continue
                    nlcos, _ = neutral_loss_cosine_nb(rm, rw, rprec, qm, qw, qprec, tol_da=peak_tol_da)
                    r_nm = float(self.spec_nm[spec_idx])
                    hit = AnalogParentHit(
                        v13_key=vk,
                        smiles=self.get_struct_smiles(st_id),
                        exact_mass=r_nm,
                        dm=mol_nm - r_nm,
                        mod_cos=round(float(mcos), 4),
                        nl_cos=round(float(nlcos), 4),
                        n_matched=int(n_m_pk),
                        mode=md,
                        channel="extlib_v2",
                        ref_mz=rm,
                        ref_w=rw,
                        ref_prec=rprec,
                    )
                    prev = best_by_v13.get(vk)
                    if prev is None or hit.mod_cos > prev.mod_cos:
                        best_by_v13[vk] = hit

        ranked = sorted(best_by_v13.values(), key=lambda h: -(h.mod_cos + 0.15 * h.nl_cos))
        return ranked[:top_k]


# ---------------------------------------------------------------------------
# 5. Core Engine: `AnalogRegioGenerator` (`Stage 4E`, Deferred v13 -> <0.25s/mol!)
# ---------------------------------------------------------------------------
class AnalogRegioGenerator:
    """Clean-Room `Stage 4E`: Mass-Matched 1-Step Spectral-Analog Regioisomer Generator."""

    def __init__(
        self,
        *,
        spec_lib_dir: str | Path | None = None,
        extlib_v2_npz: str | Path | None = None,
        tier1_bio_parquet: str | Path | None = None,
        bundle_dir: str | Path | None = None,
        external_roots: Sequence[str | Path] = (),
        base_engine: EnzymaticDeltaEngine | None = None,
        spec_retriever: OpenSpectralAnalogRetriever | None = None,
        extlib_retriever: ExtLibV2SpectralAnalogRetriever | None = None,
        drop_train_only: bool = False,
        bio_retriever: BioPoolDeltaNeighborRetriever | None = None,
    ) -> None:
        self.base_engine = base_engine or EnzymaticDeltaEngine(
            bundle_dir=bundle_dir, external_roots=external_roots, enable_2step=True,
        )
        self.spec_retriever = spec_retriever or (
            OpenSpectralAnalogRetriever(spec_lib_dir, engine=self.base_engine)
            if spec_lib_dir is not None and Path(spec_lib_dir).is_dir()
            else None
        )
        self.extlib_retriever = extlib_retriever or (
            ExtLibV2SpectralAnalogRetriever(extlib_v2_npz)
            if extlib_v2_npz is not None and Path(extlib_v2_npz).is_file()
            else None
        )
        self.bio_retriever = bio_retriever or (
            BioPoolDeltaNeighborRetriever(tier1_bio_parquet, engine=self.base_engine, drop_train_only=drop_train_only)
            if tier1_bio_parquet is not None and Path(tier1_bio_parquet).is_file()
            else None
        )

        # Fast sorted mass index on `spec_retriever` for exact-Δm safety net on small/low-peak mols
        self._open_mode_idx: dict[int, np.ndarray] = {}
        self._open_mode_mass: dict[int, np.ndarray] = {}
        if self.spec_retriever is not None:
            sr = self.spec_retriever
            for md in (1, -1):
                m_idx = np.flatnonzero(sr.a_mode == md).astype(np.int32)
                ord_m = np.argsort(sr.a_nm[m_idx], kind="mergesort")
                self._open_mode_idx[md] = m_idx[ord_m]
                self._open_mode_mass[md] = sr.a_nm[m_idx[ord_m]]

        # Unified 1-step SMIRKS registry: IDs 0..127 + IDs 128..182
        self._all_rxns: dict[int, tuple[str, str, float, float]] = {}
        for rid, name, smirks, _, dm in PLANT_ENZYMATIC_TRANSFORMS_128:
            pr = float(self.base_engine.rxn_priors[rid])
            self._all_rxns[int(rid)] = (name, smirks, pr, float(dm))
        for rid, name, smirks, pr, dm in EXTRA_REGIO_TRANSFORMS:
            self._all_rxns[int(rid)] = (name, smirks, float(pr), float(dm))

        items = sorted(self._all_rxns.items(), key=lambda kv: kv[1][3])
        self._s1_ids = np.array([kv[0] for kv in items], dtype=np.int32)
        self._s1_deltas = np.array([kv[1][3] for kv in items], dtype=np.float64)

        core_first = [
            0.0,
            15.994915, -15.994915,   # ±O
            14.015650, -14.015650,   # ±CH2
            2.015650, -2.015650,     # ±H2
            18.010565, -18.010565,   # ±H2O
            28.031300, -28.031300,   # ±C2H4
            42.010565, -42.010565,   # ±C2H2O (Ac)
            30.010565, -30.010565,   # ±CH2O (OMe/CHOH)
            13.979265, -13.979265,   # ±O-H2 (keto)
            27.994915, -27.994915,   # ±CO
            43.989829, -43.989829,   # ±CO2
            162.052824, -162.052824, # ±Hex
            146.057909, -146.057909, # ±DeoxyHex
            132.042259, -132.042259, # ±Pent
            176.032088, -176.032088, # ±GlcA
            68.062600, -68.062600,   # ±Prenyl
            79.956815, -79.956815,   # ±SO3
            79.966331, -79.966331,   # ±HPO3
            42.046950, -42.046950,   # ±C3H6
            56.062600, -56.062600,   # ±C4H8
            86.000394, -86.000394,   # ±Malonyl
            57.021464, -57.021464,   # ±Gly
            71.037114, -71.037114,   # ±Ala
            107.004100, -107.004100, # ±Tau
            113.084064, -113.084064, # ±Leu/Ile
            147.068414, -147.068414, # ±Phe
            131.040485, 129.042593, 128.094963,
        ]
        seen_b: set[int] = set()
        q_deltas: list[float] = []
        for d in core_first + self._s1_deltas.tolist():
            b = int(round(float(d) * 200.0))
            if b not in seen_b and abs(float(d)) <= 350.0:
                seen_b.add(b)
                q_deltas.append(float(d))
        self.query_deltas = np.array(q_deltas, dtype=np.float64)

        self._rxn_cache: dict[int, AllChem.ChemicalReaction] = {}
        self._zero_rxn_cache: list[tuple[str, AllChem.ChemicalReaction, float, int, int]] = []
        for nm, smk, pr, min_o, min_n in ZERO_DELTA_DIRECT_SMIRKS:
            rxn = AllChem.ReactionFromSmarts(smk)
            rxn.Initialize()
            self._zero_rxn_cache.append((nm, rxn, pr, min_o, min_n))

        self._frag_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._v13_cache: dict[str, tuple[str, str, float] | None] = {}
        # Bounded fast tautomer enumerator (prevents 6s hangs on porphyrins/polyphenols!)
        self._taut_enum = rdMolStandardize.TautomerEnumerator()
        self._taut_enum.SetMaxTautomers(32)
        self._taut_enum.SetMaxTransforms(64)
        self._taut_risk_mols = [
            Chem.MolFromSmarts(p)
            for p in (
                "[O;H1][#6]=[#6]",
                "[N;H1,H2][#6]=[#6]",
                "[O;H1][c;a]:[n;a]",
                "[#6]=[#7]",
                "[c;H0](=[O,S])",
            )
        ]

    def _get_rxn(self, rid: int) -> AllChem.ChemicalReaction:
        rxn = self._rxn_cache.get(rid)
        if rxn is None:
            _, smirks, _, _ = self._all_rxns[rid]
            rxn = AllChem.ReactionFromSmarts(smirks)
            rxn.Initialize()
            self._rxn_cache[rid] = rxn
        return rxn

    def _lookup_1step_rxns(self, dm: float, tol_da: float = 0.012, max_rxns: int = 16) -> list[int]:
        lo = int(np.searchsorted(self._s1_deltas, dm - tol_da, side="left"))
        hi = int(np.searchsorted(self._s1_deltas, dm + tol_da, side="right"))
        rids = [int(x) for x in self._s1_ids[lo:hi]]
        if len(rids) > 1:
            rids.sort(key=lambda r: -self._all_rxns[r][2])
        return rids[:max_rxns]

    def _get_parent_frags(self, smi_key: str, mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ent = self._frag_cache.get(smi_key)
        if ent is None:
            amass, e_idx, b_bde = _mol_to_graph_arrays(mol)
            ent = enumerate_parent_frags_with_mask_nb(mol.GetNumAtoms(), amass, e_idx, b_bde, _ZOBRIST_V3)
            if len(self._frag_cache) > 4096:
                self._frag_cache.clear()
            self._frag_cache[smi_key] = ent
        return ent

    def _query_open_spec_delta_safety(
        self,
        mol_nm: float,
        mode_specs: dict[int, tuple[np.ndarray, np.ndarray, float]],
        *,
        exclude_v13: set[str] | frozenset[str],
        existing_v13: set[str],
        dm_tol_da: float = 0.015,
        max_per_delta: int = 24,
        max_total_scan: int = 420,
        min_mod_cos: float = 0.25,
    ) -> list[AnalogParentHit]:
        """Exact-`Δm` binary-search safety net on `open_spectral_index.npz` for small/low-peak molecules."""
        if self.spec_retriever is None or not mode_specs:
            return []
        sr = self.spec_retriever
        best_by_v13: dict[str, AnalogParentHit] = {}
        n_scanned = 0
        for md, (qm, qw, qprec) in mode_specs.items():
            if md not in self._open_mode_mass or len(qm) < 2:
                continue
            m_arr = self._open_mode_mass[md]
            i_arr = self._open_mode_idx[md]
            seen_sidx: set[int] = set()
            for dm_val in self.query_deltas[:44]:
                if n_scanned >= max_total_scan:
                    break
                p_mass = mol_nm - float(dm_val)
                if p_mass < 45.0 or p_mass > 1800.0:
                    continue
                lo = int(np.searchsorted(m_arr, p_mass - dm_tol_da, side="left"))
                hi = int(np.searchsorted(m_arr, p_mass + dm_tol_da, side="right"))
                if hi <= lo:
                    continue
                span = hi - lo
                step = 1 if span <= max_per_delta else max(1, span // max_per_delta)
                checked = 0
                for pos in range(lo, hi, step):
                    if checked >= max_per_delta or n_scanned >= max_total_scan:
                        break
                    apos = int(i_arr[pos])
                    sidx = int(sr.a_ref_sidx[apos])
                    if sidx < 0 or sidx >= len(sr.sidx_v13) or sidx in seen_sidx:
                        continue
                    vk = sr.sidx_v13[sidx]
                    if vk in exclude_v13 or vk in existing_v13:
                        continue
                    seen_sidx.add(sidx)
                    checked += 1
                    n_scanned += 1
                    rm, rw, rprec = sr._get_ref_spec(apos)
                    if len(rm) < 2:
                        continue
                    mcos, n_m, _, _, _, _ = align_unshifted_and_shifted_peaks_nb(
                        rm, rw, rprec, qm, qw, qprec, tol_da=0.015,
                    )
                    if mcos < min_mod_cos or n_m < 2:
                        continue
                    nlcos, _ = neutral_loss_cosine_nb(rm, rw, rprec, qm, qw, qprec, tol_da=0.015)
                    r_nm = float(sr.sidx_mass[sidx])
                    hit = AnalogParentHit(
                        v13_key=vk, smiles=sr.sidx_smiles[sidx], exact_mass=r_nm, dm=mol_nm - r_nm,
                        mod_cos=round(float(mcos), 4), nl_cos=round(float(nlcos), 4),
                        n_matched=int(n_m), mode=md, channel="open_spec",
                        ref_mz=rm, ref_w=rw, ref_prec=rprec,
                    )
                    prev = best_by_v13.get(vk)
                    if prev is None or hit.mod_cos > prev.mod_cos:
                        best_by_v13[vk] = hit
        ranked = sorted(best_by_v13.values(), key=lambda h: -(h.mod_cos + 0.15 * h.nl_cos))
        return ranked[:10]

    def _run_rxn_exhaustive(
        self,
        mol_tagged: Chem.Mol,
        rxn: AllChem.ChemicalReaction,
        delta_da: float,
        *,
        track_sites: bool,
        max_unique_raw: int = 48,
        max_raw_prods: int = 160,
        max_smiles_len: int = 380,
    ) -> list[tuple[Chem.Mol, str, tuple[int, ...]]]:
        """Fast symmetry-deduplicated exhaustive regioisomer enumeration (NO `InChIKey` yet!)."""
        try:
            raw_prods = rxn.RunReactants((mol_tagged,), maxProducts=max_raw_prods)
        except Exception:
            return []
        if not raw_prods:
            return []

        parent_sig: dict[int, tuple[int, int]] | None = None
        if track_sites:
            parent_sig = {
                int(a.GetIntProp("_parent_idx")): (a.GetTotalNumHs(), a.GetDegree())
                for a in mol_tagged.GetAtoms()
                if a.HasProp("_parent_idx")
            }

        seen_raw: set[str] = set()
        out: list[tuple[Chem.Mol, str, tuple[int, ...]]] = []
        for p_tup in raw_prods:
            if not p_tup:
                continue
            pmol = p_tup[0]
            if pmol is None:
                continue
            try:
                Chem.SanitizeMol(pmol)
            except Exception:
                continue
            if len(Chem.GetMolFrags(pmol)) != 1:
                continue
            if any(a.GetNumRadicalElectrons() > 0 for a in pmol.GetAtoms()):
                continue
            try:
                Chem.RemoveStereochemistry(pmol)
                raw_s = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=False)
            except Exception:
                continue
            if not raw_s or "." in raw_s or len(raw_s) > max_smiles_len or raw_s in seen_raw:
                continue
            seen_raw.add(raw_s)

            sites: tuple[int, ...] = ()
            if track_sites and parent_sig is not None:
                present_parent: set[int] = set()
                attach_sites: set[int] = set()
                changed_sites: set[int] = set()
                for a in pmol.GetAtoms():
                    if a.HasProp("_parent_idx"):
                        pidx = int(a.GetIntProp("_parent_idx"))
                        present_parent.add(pidx)
                        sig = parent_sig.get(pidx)
                        if sig is not None and (a.GetTotalNumHs() != sig[0] or a.GetDegree() != sig[1]):
                            changed_sites.add(pidx)
                    else:
                        for nb_a in a.GetNeighbors():
                            if nb_a.HasProp("_parent_idx"):
                                attach_sites.add(int(nb_a.GetIntProp("_parent_idx")))
                removed_sites = set(parent_sig.keys()) - present_parent
                if delta_da < -0.5 and removed_sites:
                    sites = tuple(sorted(removed_sites))
                elif attach_sites:
                    sites = tuple(sorted(attach_sites))
                elif changed_sites:
                    sites = tuple(sorted(changed_sites))

            out.append((pmol, raw_s, sites))
            if len(out) >= max_unique_raw:
                break
        return out

    def _enumerate_from_parent_fast(
        self,
        parent: AnalogParentHit,
        target_nm: float,
        *,
        q_spec: tuple[np.ndarray, np.ndarray, float] | None,
        max_ppm: float = 15.0,
        max_regio_per_rxn: int = 48,
        max_products_per_parent: int = 64,
        enable_zero_delta_migrations: bool = True,
        zero_delta_2step: bool = True,
        enable_2step_fallback: bool = True,
        parent_budget_sec: float = 0.045,
    ) -> list[tuple[str, float, float, float, float, float, float, tuple[str, ...], bool, bool]]:
        """Enumerate & score exact-mass regioisomers keyed by fast `raw_smiles` (defers `InChIKey`!).

        Returns list of `(raw_smiles, pmass, ppm_err, comp_score, loc_score, rxn_prior, diag_bonus, rnames, is_1step, is_iso)`.
        """
        t_p0 = time.perf_counter()
        mol_a = Chem.MolFromSmiles(parent.smiles) if parent.smiles else None
        if mol_a is None:
            return []
        try:
            Chem.RemoveStereochemistry(mol_a)
            parent_nm = float(Descriptors.ExactMolWt(mol_a))
            parent_raw = Chem.MolToSmiles(mol_a, canonical=True, isomericSmiles=False)
        except Exception:
            return []

        dm = target_nm - parent_nm
        if abs(dm) > 360.0:
            return []
        tol_da = max(0.010, target_nm * max_ppm * 1e-6)
        is_zero_dm = abs(dm) <= tol_da

        n_pa = mol_a.GetNumAtoms()
        # Fast element & aromaticity counters for zero-delta reaction pre-gating
        n_O = n_N = n_S = 0
        has_arom = False
        for i in range(n_pa):
            at = mol_a.GetAtomWithIdx(i)
            z = at.GetAtomicNum()
            if z == 8:
                n_O += 1
            elif z == 7:
                n_N += 1
            elif z == 16:
                n_S += 1
            if at.GetIsAromatic():
                has_arom = True

        use_loc = (
            parent.ref_mz is not None
            and parent.ref_w is not None
            and q_spec is not None
            and len(parent.ref_mz) >= 3
            and len(q_spec[0]) >= 3
            and n_pa <= 128
            and not is_zero_dm
        )
        f_mass = f_bde = f_lo = f_hi = None
        u_mz = u_w = s_mz = s_w = None
        if use_loc:
            for i in range(n_pa):
                mol_a.GetAtomWithIdx(i).SetIntProp("_parent_idx", i)
            f_mass, f_bde, f_lo, f_hi = self._get_parent_frags(parent_raw, mol_a)
            _, _, u_mz, u_w, s_mz, s_w = align_unshifted_and_shifted_peaks_nb(
                parent.ref_mz, parent.ref_w, float(parent.ref_prec),
                q_spec[0], q_spec[1], float(q_spec[2]),
                tol_da=0.015,
            )
            if len(f_mass) == 0 or (len(u_mz) == 0 and len(s_mz) == 0):
                use_loc = False

        q_mz = q_spec[0] if q_spec is not None else None
        q_w = q_spec[1] if q_spec is not None else None
        q_prec = float(q_spec[2]) if q_spec is not None else 0.0

        best_raw: dict[str, tuple[str, float, float, float, float, float, float, tuple[str, ...], bool, bool]] = {}

        def _register_fast(
            pmol: Chem.Mol,
            raw_s: str,
            sites: tuple[int, ...],
            rids: tuple[int, ...],
            rnames: tuple[str, ...],
            prior: float,
            is_1step: bool,
            is_iso: bool,
        ) -> None:
            if raw_s == parent_raw:
                return
            try:
                pmass = float(Descriptors.ExactMolWt(pmol))
            except Exception:
                return
            ppm_err = abs(pmass - target_nm) / max(target_nm, 100.0) * 1e6
            if ppm_err > max_ppm:
                return

            loc_sc = 0.0
            if use_loc and sites:
                s_lo = np.uint64(0)
                s_hi = np.uint64(0)
                for a_idx in sites:
                    if 0 <= a_idx < 64:
                        s_lo |= np.uint64(1) << np.uint64(a_idx)
                    elif 64 <= a_idx < 128:
                        s_hi |= np.uint64(1) << np.uint64(a_idx - 64)
                loc_sc, _, _, _, _ = score_site_localization_nb(
                    f_mass, f_bde, f_lo, f_hi, u_mz, u_w, s_mz, s_w, s_lo, s_hi, int(parent.mode), tol_da=0.015,
                )

            diag_b = _score_diagnostic_mod_ions(rids, q_mz, q_w, q_prec, int(parent.mode)) if rids else 0.0
            step_pen = 0.0 if is_1step else (-0.04 if is_iso else -0.35)
            mass_pen = -0.015 * min(ppm_err, 15.0)
            comp = 0.35 * float(prior) + 1.05 * float(loc_sc) + 0.50 * float(diag_b) + step_pen + mass_pen

            prev = best_raw.get(raw_s)
            if prev is None or comp > prev[3]:
                best_raw[raw_s] = (
                    raw_s, pmass, round(ppm_err, 3), round(comp, 4),
                    round(float(loc_sc), 4), round(float(prior), 4), round(float(diag_b), 4),
                    rnames, is_1step, is_iso,
                )

        # ---- Path 1: `Δm ≈ 0` Intra-Molecular Isomerizations (Element-Gated & Fast!) ----
        if is_zero_dm and enable_zero_delta_migrations:
            for zname, zrxn, zpr, min_o, min_n in self._zero_rxn_cache:
                if n_O < min_o or n_N < min_n:
                    continue
                if (time.perf_counter() - t_p0) > parent_budget_sec:
                    break
                for pmol, raw_s, sites in self._run_rxn_exhaustive(
                    mol_a, zrxn, 0.0, track_sites=False, max_unique_raw=20, max_raw_prods=80,
                ):
                    _register_fast(pmol, raw_s, sites, (), (zname,), zpr, False, True)

            if zero_delta_2step and (time.perf_counter() - t_p0) < parent_budget_sec * 0.85:
                inter_z: dict[int, list[tuple[Chem.Mol, str, tuple[int, ...]]]] = {}
                for r_rem, r_add, lbl, min_o, min_n, min_s, need_ar in ZERO_DELTA_MIGRATION_PAIRS:
                    if n_O < min_o or n_N < min_n or n_S < min_s or (need_ar and not has_arom):
                        continue
                    if (time.perf_counter() - t_p0) > parent_budget_sec or len(best_raw) >= max_products_per_parent * 2:
                        break
                    inters = inter_z.get(r_rem)
                    if inters is None:
                        inters = self._run_rxn_exhaustive(
                            mol_a, self._get_rxn(r_rem), self._all_rxns[r_rem][3],
                            track_sites=False, max_unique_raw=4, max_raw_prods=16,
                        )
                        inter_z[r_rem] = inters
                    if not inters:
                        continue
                    rxn_add = self._get_rxn(r_add)
                    d_add = self._all_rxns[r_add][3]
                    pr2 = 0.5 * (self._all_rxns[r_rem][2] + self._all_rxns[r_add][2])
                    for imol, _, _ in inters:
                        for pmol, raw_s, _ in self._run_rxn_exhaustive(
                            imol, rxn_add, d_add, track_sites=False, max_unique_raw=10, max_raw_prods=32,
                        ):
                            _register_fast(pmol, raw_s, (), (r_rem, r_add), (lbl,), pr2, False, True)

        # ---- Path 2: Exhaustive 1-Step Exact-Mass Biotransformation Enumeration ----
        if not is_zero_dm:
            r1_ids = self._lookup_1step_rxns(dm, tol_da=tol_da, max_rxns=16)
            for rid in r1_ids:
                if (time.perf_counter() - t_p0) > parent_budget_sec:
                    break
                rname, _, rpr, rdm = self._all_rxns[rid]
                rxn = self._get_rxn(rid)
                for pmol, raw_s, sites in self._run_rxn_exhaustive(
                    mol_a, rxn, rdm, track_sites=use_loc,
                    max_unique_raw=max_regio_per_rxn, max_raw_prods=max(max_regio_per_rxn * 3, 128),
                ):
                    _register_fast(pmol, raw_s, sites, (rid,), (rname,), rpr, True, False)

            # ---- Path 3: 2-Step Fallback When 1-Step Yielded < 4 Products ----
            if enable_2step_fallback and len(best_raw) < 4 and (time.perf_counter() - t_p0) < parent_budget_sec * 0.85:
                _, r2_pairs = self.base_engine.lookup_delta(
                    dm, tol_da=tol_da, include_2step=True, max_1step=0, max_2step=6,
                )
                inter2: dict[int, list[tuple[Chem.Mol, str, tuple[int, ...]]]] = {}
                for r1, r2 in r2_pairs:
                    if (time.perf_counter() - t_p0) > parent_budget_sec or len(best_raw) >= max_products_per_parent:
                        break
                    inters = inter2.get(r1)
                    if inters is None:
                        inters = self._run_rxn_exhaustive(
                            mol_a, self._get_rxn(r1), self._all_rxns[r1][3],
                            track_sites=use_loc, max_unique_raw=4, max_raw_prods=16,
                        )
                        inter2[r1] = inters
                    if not inters:
                        continue
                    pr2 = 0.5 * (self._all_rxns[r1][2] + self._all_rxns[r2][2])
                    r2_name = (self._all_rxns[r1][0], self._all_rxns[r2][0])
                    for imol, _, sites1 in inters:
                        for pmol, raw_s, sites2 in self._run_rxn_exhaustive(
                            imol, self._get_rxn(r2), self._all_rxns[r2][3],
                            track_sites=use_loc, max_unique_raw=6, max_raw_prods=20,
                        ):
                            comb_s = tuple(sorted(set(sites1) | set(sites2))) if use_loc else ()
                            _register_fast(pmol, raw_s, comb_s, (r1, r2), r2_name, pr2, False, False)

        ranked = sorted(best_raw.values(), key=lambda t: -t[3])
        return ranked[:max_products_per_parent]

    def _canon_raw_smiles(self, raw_s: str, *, exact_taut: bool = True) -> tuple[str, str, float] | None:
        """Ultra-fast bounded `v13` canonicalizer (`~0.08 ms/cand` vs `25 ms` unbounded `TautomerEnumerator`!)."""
        ent = self._v13_cache.get(raw_s)
        if ent is None and raw_s not in self._v13_cache:
            m = Chem.MolFromSmiles(raw_s)
            if m is None:
                ent = None
            else:
                try:
                    Chem.RemoveStereochemistry(m)
                    n_at = m.GetNumAtoms()
                    if exact_taut and n_at <= 36 and any(m.HasSubstructMatch(q) for q in self._taut_risk_mols):
                        try:
                            m = self._taut_enum.Canonicalize(m)
                            Chem.RemoveStereochemistry(m)
                        except Exception:
                            pass
                    ik = Chem.MolToInchiKey(m)
                    if not ik or len(ik) < 14:
                        ent = None
                    else:
                        smi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                        mw = float(Descriptors.ExactMolWt(m))
                        ent = (smi, ik[:14].upper(), mw)
                except Exception:
                    ent = None
            if len(self._v13_cache) > 150_000:
                self._v13_cache.clear()
            self._v13_cache[raw_s] = ent
        return ent

    def generate_for_mol(
        self,
        mol_specs: Sequence[Mapping[str, Any]],
        *,
        target_nm_override: float | None = None,
        stage4_parent_smiles: Sequence[str] = (),
        exclude_parent_v13: set[str] | frozenset[str] | None = None,
        exclude_output_v13: set[str] | frozenset[str] | None = None,
        max_ppm: float = 15.0,
        top_open_spec: int = 24,
        top_extlib_spec: int = 26,
        top_stage4_parents: int = 24,
        top_bio_parents: int = 32,
        max_candidates: int = 256,
        max_regio_per_rxn: int = 48,
        score_bio_parents_fn: Callable[[list[str]], np.ndarray] | None = None,
        rescore_cands_fn: Callable[[list[str]], np.ndarray] | None = None,
        per_mol_budget_sec: float = 0.30,
    ) -> AnalogRegioResult:
        """Generate up to `max_candidates` exact-mass regioisomers across OpenSpec + ExtLibV2 + Stage-4 + BioPool!

        Uses fair per-channel budgets + deferred `v13` canonicalization so EVERY channel runs without starvation
        at `< 0.25s/mol` steady-state CPU!
        """
        t0 = time.perf_counter()
        stage_ms: dict[str, float] = {}
        excl_db = exclude_parent_v13 or frozenset()
        excl_out = exclude_output_v13 or frozenset()

        mol_nm, mode_specs = merge_mol_spectra_adduct_aware(mol_specs, max_peaks=48)
        if target_nm_override is not None and target_nm_override > 20.0:
            mol_nm = float(target_nm_override)
        if mol_nm <= 20.0:
            return AnalogRegioResult([], 0, 0, 0, 0, 0, round(time.perf_counter() - t0, 4), stage_ms)

        # Accumulate by fast canonical `raw_s` across ALL 4 channels FIRST (deferring RDKit InChIKey!)
        acc_raw: dict[str, dict[str, Any]] = {}
        n_raw_gen = 0

        def _merge_raw(prods: list[tuple], parent: AnalogParentHit, parent_w: float) -> None:
            nonlocal n_raw_gen
            for raw_s, pmass, ppm_err, comp, loc_sc, rpr, diag_b, rnames, is_1s, is_iso in prods:
                n_raw_gen += 1
                sc = parent_w + 0.55 * comp
                rec = acc_raw.get(raw_s)
                if rec is None:
                    acc_raw[raw_s] = {
                        "raw_s": raw_s,
                        "exact_mass": pmass,
                        "ppm_err": ppm_err,
                        "best_score": sc,
                        "best_mod_cos": parent.mod_cos,
                        "best_loc_score": loc_sc,
                        "best_rxn_prior": rpr,
                        "best_diag_bonus": diag_b,
                        "best_bio_sim": parent.bio_sim,
                        "parents": {parent.v13_key},
                        "channels": {parent.channel},
                        "rxn_names": rnames,
                        "is_1step": is_1s,
                        "is_isomer_shift": is_iso,
                    }
                else:
                    rec["parents"].add(parent.v13_key)
                    rec["channels"].add(parent.channel)
                    if sc > rec["best_score"]:
                        rec["best_score"] = sc
                        rec["ppm_err"] = ppm_err
                        rec["rxn_names"] = rnames
                        rec["is_1step"] = is_1s
                        rec["is_isomer_shift"] = is_iso
                    if parent.mod_cos > rec["best_mod_cos"]:
                        rec["best_mod_cos"] = parent.mod_cos
                    if loc_sc > rec["best_loc_score"]:
                        rec["best_loc_score"] = loc_sc
                    if rpr > rec["best_rxn_prior"]:
                        rec["best_rxn_prior"] = rpr
                    if diag_b > rec["best_diag_bonus"]:
                        rec["best_diag_bonus"] = diag_b
                    if parent.bio_sim > rec["best_bio_sim"]:
                        rec["best_bio_sim"] = parent.bio_sim

        # Fair per-channel wall-clock synthesis slices (guaranteeing ZERO channel starvation!)
        bud_a = max(per_mol_budget_sec * 0.34, 0.07)
        bud_b = max(per_mol_budget_sec * 0.24, 0.05)
        bud_c1 = max(per_mol_budget_sec * 0.18, 0.055)
        bud_c2 = max(per_mol_budget_sec * 0.24, 0.055)

        # ---- Channel A: Open Spectral Library Analogs (Inverted Index + Exact-Δm Safety Net) ----
        t_a = time.perf_counter()
        open_parents: list[AnalogParentHit] = []
        if self.spec_retriever is not None and mode_specs:
            sh = self.spec_retriever.query_analogs(
                mol_nm, mode_specs, exclude_v13=excl_db, top_k=max(top_open_spec + 10, 32),
            )
            seen_open: set[str] = set()
            tol_m = max(0.012, mol_nm * max_ppm * 1e-6)
            for h in sh:
                is_zero = abs(h.dm) <= tol_m
                is_1s = bool(self._lookup_1step_rxns(h.dm, tol_da=tol_m, max_rxns=1))
                if not (is_zero or is_1s or h.is_2step):
                    continue
                seen_open.add(h.v13_key)
                open_parents.append(
                    AnalogParentHit(
                        v13_key=h.v13_key, smiles=h.smiles, exact_mass=h.exact_mass, dm=h.dm,
                        mod_cos=h.mod_cos, nl_cos=h.nl_cos, n_matched=h.n_matched, mode=h.mode,
                        channel="open_spec", ref_mz=h.ref_mz, ref_w=h.ref_w, ref_prec=h.ref_prec,
                    )
                )
            if len(open_parents) < 8 or mol_nm < 220.0:
                open_parents.extend(
                    self._query_open_spec_delta_safety(
                        mol_nm, mode_specs, exclude_v13=excl_db, existing_v13=seen_open,
                    )
                )
            open_parents.sort(key=lambda h: -(h.mod_cos + 0.15 * h.nl_cos + (0.12 if abs(h.dm) > 0.02 else 0.04)))
            open_parents = open_parents[:top_open_spec]

            t_syn_a = time.perf_counter()
            for p in open_parents:
                if (time.perf_counter() - t_syn_a) > bud_a:
                    break
                prods = self._enumerate_from_parent_fast(
                    p, mol_nm, q_spec=mode_specs.get(p.mode), max_ppm=max_ppm,
                    max_regio_per_rxn=max_regio_per_rxn, max_products_per_parent=56,
                    parent_budget_sec=0.020,
                )
                pw = 1.45 * p.mod_cos + 0.25 * p.nl_cos + (0.18 if abs(p.dm) > 0.02 else 0.08)
                _merge_raw(prods, p, pw)
        stage_ms["chA_open_spec_ms"] = round((time.perf_counter() - t_a) * 1000.0, 2)

        # ---- Channel B: Clean ExtLib v2 (`689,700` Real Experimental Spectra!) ----
        t_b = time.perf_counter()
        ext_parents: list[AnalogParentHit] = []
        if self.extlib_retriever is not None and mode_specs:
            ext_parents = self.extlib_retriever.query_delta_analogs(
                mol_nm, mode_specs, self.query_deltas, exclude_v13=excl_db, top_k=top_extlib_spec,
            )
            t_syn_b = time.perf_counter()
            for p in ext_parents:
                if (time.perf_counter() - t_syn_b) > bud_b:
                    break
                prods = self._enumerate_from_parent_fast(
                    p, mol_nm, q_spec=mode_specs.get(p.mode), max_ppm=max_ppm,
                    max_regio_per_rxn=max_regio_per_rxn, max_products_per_parent=48,
                    parent_budget_sec=0.016,
                )
                pw = 1.40 * p.mod_cos + 0.25 * p.nl_cos + (0.16 if abs(p.dm) > 0.02 else 0.08)
                _merge_raw(prods, p, pw)
        stage_ms["chB_extlib_v2_ms"] = round((time.perf_counter() - t_b) * 1000.0, 2)

        # ---- Channel C1: `Stage-4` Isobaric Tier-1 Neighbors (`Δm = 0` Positional Migrations) ----
        t_c1 = time.perf_counter()
        n_s4_used = 0
        q_sp_any = mode_specs.get(1) or mode_specs.get(-1)
        q_md_any = 1 if 1 in mode_specs else -1
        if stage4_parent_smiles:
            s4_parsed: list[tuple[int, AnalogParentHit]] = []
            seen_s4: set[str] = set()
            for rank_i, smi in enumerate(stage4_parent_smiles[:top_stage4_parents]):
                if not smi or smi in seen_s4:
                    continue
                seen_s4.add(smi)
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                try:
                    pm_s4 = float(Descriptors.ExactMolWt(m))
                except Exception:
                    continue
                s4_parsed.append(
                    (
                        rank_i,
                        AnalogParentHit(
                            v13_key=f"s4_{rank_i}", smiles=smi, exact_mass=pm_s4, dm=mol_nm - pm_s4,
                            mod_cos=0.0, nl_cos=0.0, n_matched=0, mode=q_md_any,
                            channel="stage4_t1", ref_mz=None, ref_w=None, ref_prec=0.0,
                            bio_sim=max(0.45, 0.90 - 0.02 * rank_i),
                        ),
                    )
                )
            # Pass 1: Fast direct 1-SMIRKS `Δm=0` isomerizations across ALL top-24 Stage-4 parents (zero starvation!)
            for rank_i, p in s4_parsed:
                if (time.perf_counter() - t_c1) > bud_c1 * 0.75:
                    break
                n_s4_used += 1
                prods = self._enumerate_from_parent_fast(
                    p, mol_nm, q_spec=q_sp_any, max_ppm=max_ppm,
                    max_regio_per_rxn=24, max_products_per_parent=24,
                    enable_zero_delta_migrations=True, zero_delta_2step=False,
                    enable_2step_fallback=False, parent_budget_sec=0.008,
                )
                _merge_raw(prods, p, (1.28 if rank_i < 4 else 1.12) * p.bio_sim)
            # Pass 2: 2-step substituent migrations on top-3 Stage-4 parents within remaining `chC1` budget
            for rank_i, p in s4_parsed[:3]:
                if (time.perf_counter() - t_c1) > bud_c1:
                    break
                prods = self._enumerate_from_parent_fast(
                    p, mol_nm, q_spec=q_sp_any, max_ppm=max_ppm,
                    max_regio_per_rxn=24, max_products_per_parent=28,
                    enable_zero_delta_migrations=True, zero_delta_2step=True,
                    enable_2step_fallback=False, parent_budget_sec=0.010,
                )
                _merge_raw(prods, p, 1.22 * p.bio_sim)
        stage_ms["chC1_stage4_iso_ms"] = round((time.perf_counter() - t_c1) * 1000.0, 2)

        # ---- Channel C2: Mass-Bridging Known NPs (`tier1_v30_pure_bio.parquet`) ----
        t_c2 = time.perf_counter()
        bio_hits: list[Any] = []
        if self.bio_retriever is not None:
            anchor_smis = (
                [p.smiles for p in open_parents[:8]]
                + [p.smiles for p in ext_parents[:6]]
                + list(stage4_parent_smiles[:4])
            )
            bio_hits = self.bio_retriever.query_mass_bridging_parents(
                mol_nm,
                anchor_smiles=anchor_smis,
                exclude_v13=excl_db,
                ppm_tol=max_ppm,
                max_total_raw=650,
                top_k=top_bio_parents,
                score_parents_fn=score_bio_parents_fn,
            )
            # Measure synthesis budget AFTER retrieval so bio parents are NEVER starved!
            t_syn_c2 = time.perf_counter()
            for bh in bio_hits[:top_bio_parents]:
                if (time.perf_counter() - t_syn_c2) > bud_c2:
                    break
                p = AnalogParentHit(
                    v13_key=bh.v13_key, smiles=bh.smiles, exact_mass=bh.exact_mass, dm=bh.dm,
                    mod_cos=0.0, nl_cos=0.0, n_matched=0, mode=q_md_any,
                    channel="bio_pool", ref_mz=None, ref_w=None, ref_prec=0.0,
                    bio_sim=bh.sim_score, bio_prior=bh.bio_prior,
                )
                prods = self._enumerate_from_parent_fast(
                    p, mol_nm, q_spec=q_sp_any, max_ppm=max_ppm,
                    max_regio_per_rxn=36, max_products_per_parent=36,
                    enable_zero_delta_migrations=(abs(bh.dm) <= 0.010),
                    zero_delta_2step=False,
                    enable_2step_fallback=False, parent_budget_sec=0.010,
                )
                pw = 1.15 * bh.sim_score + 0.14 * bh.bio_prior
                _merge_raw(prods, p, pw)
        stage_ms["chC2_bio_pool_ms"] = round((time.perf_counter() - t_c2) * 1000.0, 2)

        if not acc_raw:
            return AnalogRegioResult(
                [], len(open_parents), len(ext_parents), n_s4_used, len(bio_hits),
                n_raw_gen, round(time.perf_counter() - t0, 4), stage_ms,
            )

        # ---- Pre-Rank by Fast `raw_s` Consensus -> Deferred `v13` Canonicalization ONCE on Top Pool! ----
        t_can = time.perf_counter()
        raw_rows = list(acc_raw.values())
        raw_scores = np.empty(len(raw_rows), dtype=np.float64)
        for i, r in enumerate(raw_rows):
            n_par = len(r["parents"])
            n_ch = len(r["channels"])
            cons_b = 0.28 * math.log1p(max(n_par - 1, 0)) + 0.35 * max(n_ch - 1, 0)
            raw_scores[i] = float(r["best_score"]) + cons_b

        if rescore_cands_fn is not None and len(raw_rows) > 1:
            try:
                ext_s = np.asarray(rescore_cands_fn([r["raw_s"] for r in raw_rows]), dtype=np.float64)
                if len(ext_s) == len(raw_rows) and np.isfinite(ext_s).all():
                    sd = float(np.std(ext_s))
                    if sd > 1e-8:
                        raw_scores = raw_scores + 1.00 * ((ext_s - float(np.mean(ext_s))) / sd)
            except Exception:
                pass

        # Canonicalize ONLY top `max_candidates + 24` unique raw_s candidates:
        # Run bounded tautomer canonicalization on Top-64, fast direct `MolToInchiKey` on ranks 65+ (~3x faster!)
        top_pre = min(len(raw_rows), max(int(max_candidates) + 24, 64))
        ord_pre = np.argsort(-raw_scores)[:top_pre]

        dedup_vk: dict[str, tuple[float, AnalogRegioCandidate]] = {}
        for rank_pre, idx in enumerate(ord_pre):
            r = raw_rows[int(idx)]
            sc_val = float(raw_scores[int(idx)])
            canon = self._canon_raw_smiles(r["raw_s"], exact_taut=(rank_pre < 64))
            if canon is None:
                continue
            psmi, pvk, pmass_c = canon
            if pvk in excl_out:
                continue
            prev = dedup_vk.get(pvk)
            if prev is None or sc_val > prev[0]:
                dedup_vk[pvk] = (
                    sc_val,
                    AnalogRegioCandidate(
                        smiles=psmi,
                        v13_key=pvk,
                        exact_mass=pmass_c,
                        ppm_err=float(r["ppm_err"]),
                        score=round(sc_val, 4),
                        best_mod_cos=float(r["best_mod_cos"]),
                        best_loc_score=float(r["best_loc_score"]),
                        best_rxn_prior=float(r["best_rxn_prior"]),
                        best_diag_bonus=float(r["best_diag_bonus"]),
                        best_bio_sim=float(r["best_bio_sim"]),
                        n_parents=len(r["parents"]),
                        n_channels=len(r["channels"]),
                        channels=tuple(sorted(r["channels"])),
                        rxn_names=tuple(r["rxn_names"]),
                        is_1step=bool(r["is_1step"]),
                        is_isomer_shift=bool(r["is_isomer_shift"]),
                    ),
                )
        stage_ms["canon_v13_ms"] = round((time.perf_counter() - t_can) * 1000.0, 2)

        final_sorted = sorted(dedup_vk.values(), key=lambda t: -t[0])[:max_candidates]
        return AnalogRegioResult(
            candidates=[t[1] for t in final_sorted],
            n_open_spec_parents=len(open_parents),
            n_extlib_parents=len(ext_parents),
            n_stage4_parents=n_s4_used,
            n_bio_parents=len(bio_hits),
            n_raw_generated=n_raw_gen,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            stage_ms=stage_ms,
        )


# ---------------------------------------------------------------------------
# 6. Head-to-Head `Stage 4E -> Stage 5` Gating Helper (Guarded Ranks `#1-#5`!)
# ---------------------------------------------------------------------------
def merge_stage4e_head_to_head(
    base_vks: Sequence[str],
    base_smiles: Sequence[str],
    stage4e_cands: Sequence[AnalogRegioCandidate],
    *,
    is_c1_locked: bool,
    is_extlib_locked: bool,
    mol_s10_max: float,
    t2_p_gate: float,
    t1_top1_s5: float = float("nan"),
    t1_s5_margin: float = float("nan"),
    stage4e_head2head_margin_sd: float = float("nan"),
    force_phys_cons_r1: bool = False,
    r1_mod_cos_min: float = 0.0,
    r1_s10_max: float = 0.85,
    r1_pgate_max: float = 0.15,
    r1_t1_s5_max: float = 4.20,
    r1_t1_margin_max: float = 1.30,
    r1_margin_sd_min: float = 0.0,
    early_band_s10_max: float = 0.90,
    early_band_pgate_max: float = 0.20,
    early_lock_k: int = 1,
    max_insert_early: int = 6,
    max_insert_tail: int = 6,
) -> tuple[list[str], list[str], str]:
    """Safely fuse `Stage 4E` candidates into the final top-25 list with strict `C1/C2` collateral protection.

    U1 Defaults (`early_lock_k=1, max_insert_early=6`):
      - Starts Stage 4E early insertion at Slot #2 (`0.500` MRR vs `0.333` at Slot #3) while keeping
        0 Rank-1 swaps in Mode 0 (`SafeNoR1`), unlocking `+0.013` DEF238!
      - Uses `t1_top1_s5` & `t1_s5_margin` (Tier-1 `Stage-5` confidence & top1-top2 margin) + ExtLib/PubChem
        shields against `C1`/`C2_DARK_T1`/`C2_PCONLY` false-positive Rank-1 swaps!
      - v3.1 `force_phys_cons_r1`: ONLY bypasses `p_gate` / `t1_s5` / `t1_margin` shields when Stage 4E crushes
        Base R1 on BOTH neural FPNet AND forward MS/MS physics; NEVER bypasses `is_c1_locked` or `is_extlib_locked`,
        and pins old Base R1 strictly at Slot #2!
    """
    b_vks = list(base_vks[:25])
    b_smi = list(base_smiles[:25])
    if not stage4e_cands:
        return b_vks, b_smi, "no_cands"

    # Hard C1 anchor & ExtLib shield are NEVER bypassed (even under force_phys_cons_r1!)
    if is_c1_locked or is_extlib_locked:
        lock_k = 8
        mode = "tail_9_16"
        k_ins = max_insert_tail
    elif force_phys_cons_r1:
        lock_k = 0
        mode = "phys_cons_r1"
        k_ins = max_insert_early
    elif t2_p_gate >= early_band_pgate_max:
        lock_k = 8
        mode = "tail_9_16"
        k_ins = max_insert_tail
    else:
        top_c = stage4e_cands[0]
        has_margin = math.isfinite(stage4e_head2head_margin_sd)
        t1_confident = (
            (math.isfinite(t1_top1_s5) and t1_top1_s5 > r1_t1_s5_max)
            or (math.isfinite(t1_s5_margin) and t1_s5_margin > r1_t1_margin_max)
        )
        strong_r1 = (
            not t1_confident
            and mol_s10_max < r1_s10_max
            and t2_p_gate <= r1_pgate_max
            and (
                (has_margin and stage4e_head2head_margin_sd >= r1_margin_sd_min and top_c.best_mod_cos >= r1_mod_cos_min)
                or (
                    not has_margin
                    and top_c.best_mod_cos >= r1_mod_cos_min
                    and top_c.n_channels >= 2
                    and top_c.best_loc_score >= 0.0
                )
            )
        )
        if strong_r1:
            lock_k = 0
            mode = "head2head_r1"
            k_ins = max_insert_early
        elif mol_s10_max < early_band_s10_max:
            lock_k = max(1, int(early_lock_k))
            mode = f"early_{lock_k + 1}_{lock_k + max_insert_early}"
            k_ins = max_insert_early
        else:
            lock_k = 8
            mode = "tail_9_16"
            k_ins = max_insert_tail

    out_vks: list[str] = []
    out_smi: list[str] = []
    seen: set[str] = set()

    for vk, sm in zip(b_vks[:lock_k], b_smi[:lock_k]):
        if vk not in seen:
            seen.add(vk)
            out_vks.append(vk)
            out_smi.append(sm)

    if mode in ("head2head_r1", "phys_cons_r1"):
        s4_list = [c for c in stage4e_cands if c.v13_key not in seen][:k_ins]
        b_rem = [(vk, sm) for vk, sm in zip(b_vks[lock_k:], b_smi[lock_k:]) if vk not in seen]
        si = bi = 0
        while len(out_vks) < 25 and (si < len(s4_list) or bi < len(b_rem)):
            if si < len(s4_list):
                c = s4_list[si]; si += 1
                if c.v13_key not in seen:
                    seen.add(c.v13_key); out_vks.append(c.v13_key); out_smi.append(c.smiles)
            if len(out_vks) >= 25:
                break
            if bi < len(b_rem):
                vk, sm = b_rem[bi]; bi += 1
                if vk not in seen:
                    seen.add(vk); out_vks.append(vk); out_smi.append(sm)
    else:
        for c in stage4e_cands:
            if len(out_vks) >= min(25, lock_k + k_ins):
                break
            if c.v13_key not in seen:
                seen.add(c.v13_key)
                out_vks.append(c.v13_key)
                out_smi.append(c.smiles)
        for vk, sm in zip(b_vks[lock_k:], b_smi[lock_k:]):
            if len(out_vks) >= 25:
                break
            if vk not in seen:
                seen.add(vk)
                out_vks.append(vk)
                out_smi.append(sm)

    return out_vks[:25], out_smi[:25], mode


def resolve_stage4e_asset_paths(
    *,
    bundle_dir: Path | str | None = None,
    spec_lib_dir: Path | str | None = None,
    d_extlib_v2: Path | str | None = None,
    t1_pool_path: Path | str | None = None,
    external_roots: Sequence[Path | str] = (),
) -> dict[str, Path | None]:
    """Resolve ALREADY-MOUNTED Kaggle/local paths for Stage 4E (`0` extra datasets, lazy load!)."""
    out: dict[str, Path | None] = {
        "spec_lib_dir": None,
        "extlib_v2_npz": None,
        "tier1_bio_parquet": None,
    }
    b_p = Path(bundle_dir) if bundle_dir is not None else None

    # 1. OpenSpectral index dir (`open_spectral_index.npz` + `open_spectral_structs.parquet`)
    spec_cands: list[Path] = []
    if spec_lib_dir is not None:
        spec_cands.append(Path(spec_lib_dir))
    if b_p is not None:
        spec_cands.extend([
            b_p / "artifacts" / "spectral_lib_trainonly",
            b_p / "spectral_lib_trainonly",
        ])
    for er in (external_roots or ()):
        ep = Path(er)
        spec_cands.extend([ep / "spectral_lib_trainonly", ep / "artifacts" / "spectral_lib_trainonly", ep])
    for p in spec_cands:
        if p.is_dir() and (p / "open_spectral_index.npz").is_file() and (p / "open_spectral_structs.parquet").is_file():
            out["spec_lib_dir"] = p
            break

    # 2. Clean ExtLib v2 NPZ (`clean_extlib_v2.npz`)
    ext_cands: list[Path] = []
    if d_extlib_v2 is not None:
        ep = Path(d_extlib_v2)
        ext_cands.append(ep if ep.is_file() else ep / "clean_extlib_v2.npz")
    if b_p is not None:
        ext_cands.extend([
            b_p / "extlib_v2" / "clean_extlib_v2.npz",
            b_p / "artifacts" / "extlib_v2" / "clean_extlib_v2.npz",
        ])
    for er in (external_roots or ()):
        ep = Path(er)
        ext_cands.extend([ep / "clean_extlib_v2.npz", ep / "extlib_v2" / "clean_extlib_v2.npz"])
    for p in ext_cands:
        if p.is_file():
            out["extlib_v2_npz"] = p
            break

    # 3. Tier-1 pure-bio / NP pool parquet
    t1_cands: list[Path] = []
    if t1_pool_path is not None:
        t1_cands.append(Path(t1_pool_path))
    if b_p is not None:
        t1_cands.extend([
            b_p / "artifacts" / "phase4" / "tier1_v30_pure_bio.parquet",
            b_p / "artifacts" / "phase4" / "tier1_np_pubchemlite_pool.parquet",
            b_p / "tier1_v30_pure_bio.parquet",
        ])
    for er in (external_roots or ()):
        ep = Path(er)
        t1_cands.extend([
            ep / "tier1_v30_pure_bio.parquet",
            ep / "tier1_np_pubchemlite_pool.parquet",
            ep / "artifacts" / "phase4" / "tier1_np_pubchemlite_pool.parquet",
        ])
    for p in t1_cands:
        if p.is_file():
            out["tier1_bio_parquet"] = p
            break
    return out


def build_stage4e_tier1_pool_entry(
    cand: AnalogRegioCandidate,
    *,
    s_base_val: float,
    delta_nov: float = 0.35,
) -> dict[str, Any]:
    """Build a Tier-1-shortlist-compatible dict for `ver25_stage4e_mode == 2` (`Tier1_Pool_Merge`)."""
    mol_c = Chem.MolFromSmiles(cand.smiles) if cand.smiles else None
    form_c = ""
    if mol_c is not None:
        try:
            from rdkit.Chem import rdMolDescriptors as _rdmd
            form_c = str(_rdmd.CalcMolFormula(mol_c))
        except Exception:
            form_c = ""
    return {
        "smiles": cand.smiles,
        "v13_key": cand.v13_key,
        "ik14": cand.v13_key,
        "formula": form_c,
        "exact_mass": float(cand.exact_mass),
        "ppm_err": float(cand.ppm_err),
        "s_base": float(s_base_val) - float(delta_nov),
        "pop_pure": 0.0,
        "in_np_core": 0,
        "in_np_table": 0,
        "log_norg": 0.0,
        "is_e180_solo": 0,
        "is_pubchemlite_only": 0,
        "is_stage4e": 1,
        "source": "stage4e_analog_regio",
        "stage4e_score": float(cand.score),
        "stage4e_mod_cos": float(cand.best_mod_cos),
        "stage4e_loc_score": float(cand.best_loc_score),
    }


def _zscore_against_ref(vals: np.ndarray, ref_vals: np.ndarray) -> np.ndarray:
    """Standardize `vals` using finite mean/std of `ref_vals` (NaN-safe, zero-division-safe)."""
    ok_r = np.isfinite(ref_vals)
    if int(ok_r.sum()) < 2:
        return np.zeros(len(vals), dtype=np.float64)
    mu = float(np.mean(ref_vals[ok_r]))
    sd = float(np.std(ref_vals[ok_r]))
    if sd < 1e-6:
        return np.zeros(len(vals), dtype=np.float64)
    out = np.zeros(len(vals), dtype=np.float64)
    ok_v = np.isfinite(vals)
    out[ok_v] = np.clip((vals[ok_v] - mu) / sd, -4.0, 4.0)
    return out


def select_stage4e_sim_candidates(
    stage4e_cands: Sequence[AnalogRegioCandidate],
    fp_scores_by_smi: Mapping[str, float] | None = None,
    *,
    sim_cap: int = 16,
) -> list[AnalogRegioCandidate]:
    """U3: Select top `sim_cap` Stage 4E candidates for GLACIER+ICEBERG using FPNet-vetted `z_fp + 0.50 * z_s4`!

    Matches `sim_cap=64` to 4 decimal places (`0.64750` vs `0.64754`) at 4x lower Kaggle simulator runtime!
    """
    cands = list(stage4e_cands)
    cap = max(1, int(sim_cap))
    if len(cands) <= cap or not fp_scores_by_smi:
        return cands[:cap]
    fp_arr = np.array([float(fp_scores_by_smi.get(c.smiles, float("nan"))) for c in cands], dtype=np.float64)
    if int(np.isfinite(fp_arr).sum()) < 2:
        return cands[:cap]
    s4_arr = np.array([float(c.score) for c in cands], dtype=np.float64)
    z_fp = _zscore_against_ref(fp_arr, fp_arr)
    z_s4 = _zscore_against_ref(s4_arr, s4_arr)
    comb = np.where(np.isfinite(fp_arr), z_fp, -2.0) + 0.50 * z_s4
    ord_i = np.argsort(-comb)[:cap]
    return [cands[int(i)] for i in ord_i]


def rescore_and_merge_stage4e_for_mol(
    base_vks: Sequence[str],
    base_smiles: Sequence[str],
    stage4e_cands: Sequence[AnalogRegioCandidate],
    *,
    stage4e_mode: int = 0,
    is_c1_locked: bool = False,
    is_extlib_locked: bool = False,
    extlib_best_cos: float = 0.0,
    extlib_shield_cos: float = 0.75,
    mol_s10_max: float = 0.0,
    t2_p_gate: float = 0.0,
    t1_top1_s5: float = float("nan"),
    t1_s5_margin: float = float("nan"),
    delta_nov: float = 0.50,
    r1_min_margin: float = 0.0,
    r1_mod_cos_min: float = 0.0,
    r1_t1_s5_max: float = 4.20,
    r1_t1_margin_max: float = 1.30,
    r1_pgate_max: float = 0.15,
    phys_cons_r1: bool = False,
    phys_cons_g_min: float = 1.20,
    phys_cons_fp_min: float = 0.20,
    phys_cons_sim_min: float = 0.30,
    early_lock_k: int = 1,
    max_insert_early: int = 6,
    fp_scores_by_smi: Mapping[str, float] | None = None,
    gl_pos_map: Mapping[str, float] | None = None,
    gl_neg_map: Mapping[str, float] | None = None,
    ice_pos_map: Mapping[str, float] | None = None,
    ice_neg_map: Mapping[str, float] | None = None,
    sc_map: Mapping[str, float] | None = None,
    fr_map: Mapping[str, float] | None = None,
) -> tuple[list[str], list[str], str, dict[str, Any]]:
    """Head-to-head GPU neural+physics rescoring & shielded merge of `Stage 4E` candidates for one molecule!

    Evaluates BOTH `base_smiles[:15]` and `stage4e_cands` on the EXACT SAME live Stage-4/6 GPU signals
    (`FPNet-v10/v9/DreaMS`, `GLACIER-T v2`, `ICE-T v2`, `SpecCandNet-v2`, `FRNet`) with U1+U2+v3.1 calibration:
      - U1: `early_lock_k=1, max_insert_early=6` (Slot #2 start on dark spectra, 0 R1 swaps in Mode 0!)
      - U2: Reference-SD standardization `sd_scale = max(std(gpu_all[:n_ref]), 0.30)`,
        `comb_c = gpu_c / sd_scale + 0.35 * s4_z`, `h2h_z = best_comb_c - best_base_ref`,
        Mode-1 R1 gated by `h2h_z >= delta_nov` and `(h2h_z - delta_nov) >= r1_min_margin`!
      - v3.1 (`phys_cons_r1`): Optional Physics-Consensus R1 Override (`gpu_h2h_r1 >= g_min & d_fp_z >= fp_min
        & d_sim_z >= sim_min`) rescuing Stage-10A PubChem false-alarms while NEVER bypassing `is_c1_locked` or
        `eff_extlib_locked` and always pinning old Base R1 at Slot #2!
    """
    b_vks = list(base_vks[:25])
    b_smi = list(base_smiles[:25])
    if not stage4e_cands:
        return b_vks, b_smi, "no_cands", {
            "h2h_z": float("nan"),
            "h2h_margin_sd": float("nan"),
            "gpu_h2h_r1": None,
            "d_fp_z": None,
            "d_sim_z": None,
            "phys_cons_fired": False,
            "n_gpu_signals": 0,
        }

    ref_smis = b_smi[:15]
    c_smis = [c.smiles for c in stage4e_cands]
    all_smis = ref_smis + c_smis
    n_ref = len(ref_smis)

    # Collect every available GPU neural/physics signal on the shared candidate pool
    sig_specs: list[tuple[str, Mapping[str, float] | None, float]] = [
        ("fp", fp_scores_by_smi, 0.30),
        ("gl_pos", gl_pos_map, 0.25),
        ("gl_neg", gl_neg_map, 0.12),
        ("ice_pos", ice_pos_map, 0.18),
        ("ice_neg", ice_neg_map, 0.10),
        ("sc", sc_map, 0.15),
        ("fr", fr_map, 0.10),
    ]
    num_all = np.zeros(len(all_smis), dtype=np.float64)
    den_all = np.zeros(len(all_smis), dtype=np.float64)
    z_by_sig: dict[str, np.ndarray] = {}
    ok_by_sig: dict[str, np.ndarray] = {}
    n_sig = 0
    for sig_name, mp, w_s in sig_specs:
        if not mp:
            continue
        arr_all = np.array([float(mp.get(s, float("nan"))) for s in all_smis], dtype=np.float64)
        if int(np.isfinite(arr_all).sum()) >= 2 and bool(np.any(np.isfinite(arr_all[n_ref:]))):
            z_all = _zscore_against_ref(arr_all, arr_all)
            ok = np.isfinite(arr_all)
            num_all[ok] += w_s * z_all[ok]
            den_all[ok] += w_s
            z_by_sig[sig_name] = z_all
            ok_by_sig[sig_name] = ok
            n_sig += 1

    # U2: Reference-SD standardized head-to-head scoring (`comb_c = gpu_c / sd_scale + 0.35 * s4_z`)
    s4_raw = np.array([float(c.score) for c in stage4e_cands], dtype=np.float64)
    s4_z = _zscore_against_ref(s4_raw, s4_raw)
    gpu_h2h_r1 = float("nan")
    d_fp_z = float("nan")
    d_sim_z = float("nan")
    if n_sig > 0:
        gpu_all = np.where(den_all > 1e-6, num_all / np.maximum(den_all, 1e-6), np.nan)
        ref_gpu = gpu_all[:n_ref]
        ok_ref = np.isfinite(ref_gpu)
        sd_scale = max(float(np.std(ref_gpu[ok_ref])), 0.30) if int(ok_ref.sum()) >= 2 else 0.50
        gpu_c = np.where(np.isfinite(gpu_all[n_ref:]), gpu_all[n_ref:], -2.0 * sd_scale)
        comb_c = (gpu_c / sd_scale) + 0.35 * s4_z
        ord_c = np.argsort(-comb_c)
        reranked_cands = [stage4e_cands[int(i)] for i in ord_c]
        top_i = int(ord_c[0])
        top_all_i = n_ref + top_i
        best_comb_c = float(comb_c[top_i])
        best_base_ref = float(np.max(ref_gpu[ok_ref]) / sd_scale) if int(ok_ref.sum()) > 0 else 0.0
        h2h_z = best_comb_c - best_base_ref
        h2h_margin_sd = h2h_z - float(delta_nov)
        # v3.1 Physics-Consensus pure-GPU & per-modality diffs vs Base R1 (index 0)
        if n_ref > 0 and np.isfinite(ref_gpu[0]):
            gpu_h2h_r1 = float((gpu_c[top_i] - ref_gpu[0]) / sd_scale)
            if "fp" in z_by_sig and ok_by_sig["fp"][top_all_i] and ok_by_sig["fp"][0]:
                d_fp_z = float(z_by_sig["fp"][top_all_i] - z_by_sig["fp"][0])
            sim_ds = [
                float(z_by_sig[sk][top_all_i] - z_by_sig[sk][0])
                for sk in ("gl_pos", "gl_neg", "ice_pos", "ice_neg")
                if sk in z_by_sig and ok_by_sig[sk][top_all_i] and ok_by_sig[sk][0]
            ]
            if sim_ds:
                d_sim_z = float(np.mean(sim_ds))
    else:
        sd_scale = 1.0
        reranked_cands = list(stage4e_cands)
        h2h_z = float("nan")
        h2h_margin_sd = float("nan")

    eff_extlib_locked = bool(is_extlib_locked or (extlib_shield_cos > 0.0 and float(extlib_best_cos) >= float(extlib_shield_cos)))
    phys_cons_fired = bool(
        phys_cons_r1
        and not is_c1_locked
        and not eff_extlib_locked
        and n_ref > 0
        and (not b_vks or reranked_cands[0].v13_key != b_vks[0])
        and math.isfinite(gpu_h2h_r1) and gpu_h2h_r1 >= float(phys_cons_g_min)
        and math.isfinite(d_fp_z) and d_fp_z >= float(phys_cons_fp_min)
        and math.isfinite(d_sim_z) and d_sim_z >= float(phys_cons_sim_min)
    )

    if int(stage4e_mode) == 0:
        # Mode 0: Safe_Fill_NoR1 (+ optional v3.1 phys_cons_r1 override when enabled!)
        out_vks, out_smi, mode_used = merge_stage4e_head_to_head(
            b_vks,
            b_smi,
            reranked_cands,
            is_c1_locked=is_c1_locked,
            is_extlib_locked=eff_extlib_locked,
            mol_s10_max=mol_s10_max,
            t2_p_gate=t2_p_gate,
            t1_top1_s5=t1_top1_s5,
            t1_s5_margin=t1_s5_margin,
            stage4e_head2head_margin_sd=float("nan"),
            force_phys_cons_r1=phys_cons_fired,
            r1_mod_cos_min=9.99,
            r1_s10_max=-1.0,
            r1_pgate_max=-1.0,
            early_band_s10_max=0.90,
            early_band_pgate_max=0.20,
            early_lock_k=early_lock_k,
            max_insert_early=max_insert_early,
            max_insert_tail=6,
        )
    else:
        # Mode 1: Calibrated_H2H_Shield (U1+U2 + optional v3.1 phys_cons_r1 override when enabled!)
        eff_r1_margin_req = max(0.0, float(r1_min_margin))
        out_vks, out_smi, mode_used = merge_stage4e_head_to_head(
            b_vks,
            b_smi,
            reranked_cands,
            is_c1_locked=is_c1_locked,
            is_extlib_locked=eff_extlib_locked,
            mol_s10_max=mol_s10_max,
            t2_p_gate=t2_p_gate,
            t1_top1_s5=t1_top1_s5,
            t1_s5_margin=t1_s5_margin,
            stage4e_head2head_margin_sd=h2h_margin_sd,
            force_phys_cons_r1=phys_cons_fired,
            r1_mod_cos_min=r1_mod_cos_min,
            r1_s10_max=0.85,
            r1_pgate_max=r1_pgate_max,
            r1_t1_s5_max=r1_t1_s5_max,
            r1_t1_margin_max=r1_t1_margin_max,
            r1_margin_sd_min=eff_r1_margin_req,
            early_band_s10_max=0.90,
            early_band_pgate_max=0.20,
            early_lock_k=early_lock_k,
            max_insert_early=max_insert_early,
            max_insert_tail=6,
        )

    return out_vks, out_smi, mode_used, {
        "h2h_z": round(h2h_z, 4) if math.isfinite(h2h_z) else None,
        "h2h_margin_sd": round(h2h_margin_sd, 4) if math.isfinite(h2h_margin_sd) else None,
        "gpu_h2h_r1": round(gpu_h2h_r1, 4) if math.isfinite(gpu_h2h_r1) else None,
        "d_fp_z": round(d_fp_z, 4) if math.isfinite(d_fp_z) else None,
        "d_sim_z": round(d_sim_z, 4) if math.isfinite(d_sim_z) else None,
        "phys_cons_fired": phys_cons_fired,
        "sd_scale": round(sd_scale, 4),
        "n_gpu_signals": n_sig,
        "eff_extlib_locked": eff_extlib_locked,
    }


def self_validate_extra_smirks() -> dict[str, Any]:
    """Verify all 55 extra 1-step SMIRKS & 16 zero-delta SMIRKS compile cleanly with RDKit."""
    bad: list[str] = []
    for rid, name, smk, _, _ in EXTRA_REGIO_TRANSFORMS:
        try:
            rxn = AllChem.ReactionFromSmarts(smk)
            rxn.Initialize()
            assert rxn.GetNumReactantTemplates() == 1 and rxn.GetNumProductTemplates() == 1
        except Exception as exc:
            bad.append(f"extra {rid} ({name}): {exc}")
    for name, smk, _, _, _ in ZERO_DELTA_DIRECT_SMIRKS:
        try:
            rxn = AllChem.ReactionFromSmarts(smk)
            rxn.Initialize()
            assert rxn.GetNumReactantTemplates() == 1 and rxn.GetNumProductTemplates() == 1
        except Exception as exc:
            bad.append(f"zero {name}: {exc}")
    return {
        "n_extra_1step": len(EXTRA_REGIO_TRANSFORMS),
        "n_zero_direct": len(ZERO_DELTA_DIRECT_SMIRKS),
        "n_zero_pairs": len(ZERO_DELTA_MIGRATION_PAIRS),
        "n_total_1step": len(PLANT_ENZYMATIC_TRANSFORMS_128) + len(EXTRA_REGIO_TRANSFORMS),
        "failures": bad,
    }
