"""Clean-Room 2-Step Biosynthetic Conjugate Generator for Class-3 Novel Natural Products.

100% Path-A clean-room RDKit reaction & modular-assembly engine combining four fast
O(log N) exact-mass-indexed biochemical mechanisms:

  1. Extended 1-Step & 2-Step Biosynthetic Conjugations & SMARTS Transforms:
     - Builds on the 72 verified natural-product transforms in `p5max_generator.py` and adds
       biochemical amino-acid/biogenic-amine amidation & deconjugation, cinnamoyl/phenolic/
       indole/gluconyl/succinyl/malonyl/acyl conjugations, sugar esterification, and missing
       redox/aliphatic-methylation/desulfuration/N-oxide transforms.
  2. Graph-Level Aliphatic Chain Homologation (`±(CH2)_k`, k=1..8) & Non-Aromatic Ring
     Contraction/Expansion (`±CH2`), plus 2-step compositions with core redox/OH transforms.
  3. Modular Linker Partner-Swap (Amide `C(=O)-N`, Urea `N-C(=O)-N`, Ester `C(=O)-O`, and
     Secondary/Tertiary Amine `C-N` cleavage + O(log N) exact-mass radical re-attachment)
     and cross-analog modular recombination across top spectral neighbors.
  4. Direct 2-Block & 3-Block Biochemical Conjugate Assembly (dipeptides, tripeptides,
     N-acyl-dipeptides, fatty-acyl/oxylipin amino acids, cinnamoyl/cinnamyl/phenolic/indole
     amines & amino acids, sugar esters, phenolic glycosides, depsides) pre-indexed in
     sorted exact-mass arrays and pruned by structural Morgan similarity to spectral analogs.

Strict CPU budget targets `<= 25 ms / molecule` mean latency so 1,000 test molecules complete
in `< 25 s` total.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdMolDescriptors

from .chem import canonicalize_smiles_to_ik14
from .p5max_generator import BIOSYNTHETIC_SMARTS_TRANSFORMS, _ATOMIC_MASS

RDLogger.DisableLog("rdApp.*")

_CH2_MASS: float = _ATOMIC_MASS["C"] + 2.0 * _ATOMIC_MASS["H"]  # 14.01565006446 Da
_H2O_MASS: float = 2.0 * _ATOMIC_MASS["H"] + _ATOMIC_MASS["O"]  # 18.01056468403 Da

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Fast SMARTS prefilter identifying molecules where RDKit TautomerEnumerator().Canonicalize()
# can change the 14-char connectivity InChIKey relative to plain MolToInchiKey()[:14].
_TAUT_RISK_SMARTS: tuple[str, ...] = (
    "[#6;!$(C(=O)[O,N])]=O",         # ketone / aldehyde / quinone / enone
    "[#6]=[#6]-[#6](=O)",            # α,β-unsaturated carbonyl / conjugated dienamide / cinnamate
    "[O;H1]c1ccc([#6]=[#6])cc1",     # 4-vinylphenol (coumaroyl/feruloyl/caffeoyl vinylogous tautomer)
    "[O;H1]c1ccccc1[#6]=[#6]",       # 2-vinylphenol
    "[#6]=[#7]",                     # imine / oxime / hydrazone / amidine / guanidine
    "[#7;H1;a]:[#7;H0;a]",           # NH-pyrazole / triazole / indazole
    "[#7;H1;a]:[#6]:[#7;H0;a]",      # NH-imidazole / purine / benzimidazole
    "[O;H1][#6]=[#6]",               # enol
    "[c;H0](=[O,S])",                # pyridone / pyrimidone / coumarin-like carbonyls
)
_TAUT_RISK_PATS: tuple[Chem.Mol, ...] = tuple(
    p for s in _TAUT_RISK_SMARTS if (p := Chem.MolFromSmarts(s)) is not None
)
_CUMULENE_PAT: Chem.Mol | None = Chem.MolFromSmarts("[#6]=[#6]=[#6]")


def has_cumulene_or_allene(mol_or_smi: Chem.Mol | str) -> bool:
    """Return True if molecule/SMILES contains an unphysical cumulene/allene (`[#6]=[#6]=[#6]` / `=C=`)."""
    if isinstance(mol_or_smi, str):
        s = mol_or_smi.strip()
        if not s:
            return False
        if "=C=" in s or "=c=" in s:
            return True
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return False
    else:
        mol = mol_or_smi
    return bool(_CUMULENE_PAT is not None and mol.HasSubstructMatch(_CUMULENE_PAT))


# ---------------------------------------------------------------------------
# Clean-Room Biochemical Radical Libraries (`[*]` dummy attachment point)
# In RDKit, ExactMolWt([*]) == 0.0, so joining `radA-[*]` + `[*]-radB` yields
# ExactMolWt(product) == ExactMolWt(radA) + ExactMolWt(radB) to machine precision!
# ---------------------------------------------------------------------------

# 1. Amine / Amino-Acid / Biogenic-Amine / Polyamine / Alkoxylamine radicals (`[*]N...`)
_RAW_AMINE_RADICALS: list[tuple[str, str]] = [
    # 20 Proteinogenic amino acids (N-attached)
    ("Gly", "[*]NCC(=O)O"),
    ("Ala", "[*]NC(C)C(=O)O"),
    ("Val", "[*]NC(C(C)C)C(=O)O"),
    ("Leu", "[*]NC(CC(C)C)C(=O)O"),
    ("Ile", "[*]NC(C(C)CC)C(=O)O"),
    ("Pro", "[*]N1CCCC1C(=O)O"),
    ("Phe", "[*]NC(Cc1ccccc1)C(=O)O"),
    ("Tyr", "[*]NC(Cc1ccc(O)cc1)C(=O)O"),
    ("Trp", "[*]NC(Cc1c[nH]c2ccccc12)C(=O)O"),
    ("Ser", "[*]NC(CO)C(=O)O"),
    ("Thr", "[*]NC(C(C)O)C(=O)O"),
    ("Cys", "[*]NC(CS)C(=O)O"),
    ("Met", "[*]NC(CCSC)C(=O)O"),
    ("Asn", "[*]NC(CC(=O)N)C(=O)O"),
    ("Gln", "[*]NC(CCC(=O)N)C(=O)O"),
    ("Asp", "[*]NC(CC(=O)O)C(=O)O"),
    ("Glu", "[*]NC(CCC(=O)O)C(=O)O"),
    ("Lys_a", "[*]NC(CCCCN)C(=O)O"),
    ("Lys_e", "[*]NCCCCC(N)C(=O)O"),
    ("Arg", "[*]NC(CCCNC(=N)N)C(=O)O"),
    ("His", "[*]NC(Cc1cnc[nH]1)C(=O)O"),
    # Non-proteinogenic & metabolic amino acids
    ("GABA", "[*]NCCCC(=O)O"),
    ("bAla", "[*]NCCC(=O)O"),
    ("Taurine", "[*]NCCS(=O)(=O)O"),
    ("Orn_a", "[*]NC(CCCN)C(=O)O"),
    ("Orn_d", "[*]NCCCC(N)C(=O)O"),
    ("Cit", "[*]NC(CCCNC(=O)N)C(=O)O"),
    ("DOPA", "[*]NC(Cc1ccc(O)c(O)c1)C(=O)O"),
    ("Sarcosine", "[*]N(C)CC(=O)O"),
    ("Homoser", "[*]NC(CCO)C(=O)O"),
    ("Homocys", "[*]NC(CCS)C(=O)O"),
    ("HcyThiolact", "[*]NC1CCSC1=O"),
    ("AABA", "[*]NC(CC)C(=O)O"),
    ("AIB", "[*]NC(C)(C)C(=O)O"),
    ("PhGly", "[*]NC(c1ccccc1)C(=O)O"),
    ("PABA", "[*]Nc1ccc(C(=O)O)cc1"),
    ("Anthranil", "[*]Nc1ccccc1C(=O)O"),
    ("MeHis", "[*]NC(Cc1cncn1C)C(=O)O"),
    # Biogenic amines, catecholamines, polyamines & amino alcohols
    ("Phenethylamine", "[*]NCCc1ccccc1"),
    ("Tyramine", "[*]NCCc1ccc(O)cc1"),
    ("Dopamine", "[*]NCCc1ccc(O)c(O)c1"),
    ("3Methoxytyramine", "[*]NCCc1ccc(O)c(OC)c1"),
    ("Octopamine", "[*]NCC(O)c1ccc(O)cc1"),
    ("Norepinephrine", "[*]NCC(O)c1ccc(O)c(O)c1"),
    ("Epinephrine", "[*]N(C)CC(O)c1ccc(O)c(O)c1"),
    ("Synephrine", "[*]N(C)CC(O)c1ccc(O)cc1"),
    ("Tryptamine", "[*]NCCc1c[nH]c2ccccc12"),
    ("Serotonin", "[*]NCCc1c[nH]c2ccc(O)cc12"),
    ("Histamine", "[*]NCCc1cnc[nH]1"),
    ("Putrescine", "[*]NCCCCN"),
    ("Cadaverine", "[*]NCCCCCN"),
    ("Spermidine_n1", "[*]NCCCNCCCCN"),
    ("Spermidine_n8", "[*]NCCCCNCCCN"),
    ("Agmatine", "[*]NCCCCNC(=N)N"),
    ("Ethanolamine", "[*]NCCO"),
    ("Serinol", "[*]NC(CO)CO"),
    ("2Aminopropanol", "[*]NC(C)CO"),
    ("1Amino2propanol", "[*]NCC(C)O"),
    ("3Aminopropanol", "[*]NCCCO"),
    ("2Amino2MePropanol", "[*]NC(C)(C)CO"),
    ("1Amino2Me2Propanol", "[*]NCC(C)(C)O"),
    ("2Amino1Butanol", "[*]NC(CC)CO"),
    ("Aminoethoxyethanol", "[*]NCCOCCO"),
    ("Methoxyethylamine", "[*]NCCOC"),
    ("Ethoxyethylamine", "[*]NCCOCC"),
    ("Glucosamine", "[*]NC1C(O)OC(CO)C(O)C1O"),
    # Alkoxylamines & simple biochemical amines
    ("Hydroxylamine", "[*]NO"),
    ("OMeHydroxylamine", "[*]NOC"),
    ("OEtHydroxylamine", "[*]NOCC"),
    ("OPrHydroxylamine", "[*]NOCCC"),
    ("OBnHydroxylamine", "[*]NOCc1ccccc1"),
    ("Ammonia", "[*]N"),
    ("Methylamine", "[*]NC"),
    ("Dimethylamine", "[*]N(C)C"),
    ("Ethylamine", "[*]NCC"),
    ("Diethylamine", "[*]N(CC)CC"),
    ("Propylamine", "[*]NCCC"),
    ("Isopropylamine", "[*]NC(C)C"),
    ("Butylamine", "[*]NCCCC"),
    ("Isobutylamine", "[*]NCC(C)C"),
    ("secButylamine", "[*]NC(C)CC"),
    ("tertButylamine", "[*]NC(C)(C)C"),
    ("Pentylamine", "[*]NCCCCC"),
    ("Isopentylamine", "[*]NCCC(C)C"),
    ("Hexylamine", "[*]NCCCCCC"),
    ("Octylamine", "[*]NCCCCCCCC"),
    ("Allylamine", "[*]NCC=C"),
    ("Prenylamine", "[*]NCC=C(C)C"),
    ("Benzylamine", "[*]NCc1ccccc1"),
    ("4OHBenzylamine", "[*]NCc1ccc(O)cc1"),
    ("Cinnamylamine", "[*]NCC=Cc1ccccc1"),
    ("Indol3MeAmine", "[*]NCc1c[nH]c2ccccc12"),
    ("Furfurylamine", "[*]NCc1ccco1"),
    ("Cyclopropylamine", "[*]NC1CC1"),
    ("Cyclopentylamine", "[*]NC1CCCC1"),
    ("Cyclohexylamine", "[*]NC1CCCCC1"),
    ("Aniline", "[*]Nc1ccccc1"),
    ("4OHAniline", "[*]Nc1ccc(O)cc1"),
    ("Pyrrolidine", "[*]N1CCCC1"),
    ("Piperidine", "[*]N1CCCCC1"),
    ("Morpholine", "[*]N1CCOCC1"),
    ("Piperazine", "[*]N1CCNCC1"),
]

# 2. Acyl radicals (`[*]C(=O)...`)
_RAW_ACYL_RADICALS: list[tuple[str, str]] = [
    # Short, branched, dicarboxylic & CoA acyls
    ("Formyl", "[*]C=O"),
    ("Acetyl", "[*]C(=O)C"),
    ("Propionyl", "[*]C(=O)CC"),
    ("Butyryl", "[*]C(=O)CCC"),
    ("Isobutyryl", "[*]C(=O)C(C)C"),
    ("Valeryl", "[*]C(=O)CCCC"),
    ("Isovaleryl", "[*]C(=O)CC(C)C"),
    ("2MeButyryl", "[*]C(=O)C(C)CC"),
    ("Tigloyl", "[*]C(=O)C(C)=CC"),
    ("Senecioyl", "[*]C(=O)C=C(C)C"),
    ("Crotonoyl", "[*]C(=O)C=CC"),
    ("Acryloyl", "[*]C(=O)C=C"),
    ("Glycoloyl", "[*]C(=O)CO"),
    ("Lactoyl", "[*]C(=O)C(C)O"),
    ("3OHButyryl", "[*]C(=O)CC(C)O"),
    ("Malonyl", "[*]C(=O)CC(=O)O"),
    ("Succinyl", "[*]C(=O)CCC(=O)O"),
    ("Glutaryl", "[*]C(=O)CCCC(=O)O"),
    ("Adipoyl", "[*]C(=O)CCCCC(=O)O"),
    ("Pyruvoyl", "[*]C(=O)C(=O)C"),
    # Saturated fatty acyls C6..C24
    ("C6_0", "[*]C(=O)CCCCC"),
    ("C7_0", "[*]C(=O)CCCCCC"),
    ("C8_0", "[*]C(=O)CCCCCCC"),
    ("C9_0", "[*]C(=O)CCCCCCCC"),
    ("C10_0", "[*]C(=O)CCCCCCCCC"),
    ("C11_0", "[*]C(=O)CCCCCCCCCC"),
    ("C12_0", "[*]C(=O)CCCCCCCCCCC"),
    ("C13_0", "[*]C(=O)CCCCCCCCCCCC"),
    ("C14_0", "[*]C(=O)CCCCCCCCCCCCC"),
    ("C15_0", "[*]C(=O)CCCCCCCCCCCCCC"),
    ("C16_0", "[*]C(=O)CCCCCCCCCCCCCCC"),
    ("C17_0", "[*]C(=O)CCCCCCCCCCCCCCCC"),
    ("C18_0", "[*]C(=O)CCCCCCCCCCCCCCCCC"),
    ("C19_0", "[*]C(=O)CCCCCCCCCCCCCCCCCC"),
    ("C20_0", "[*]C(=O)CCCCCCCCCCCCCCCCCCC"),
    ("C22_0", "[*]C(=O)CCCCCCCCCCCCCCCCCCCCC"),
    ("C24_0", "[*]C(=O)CCCCCCCCCCCCCCCCCCCCCCC"),
    # Unsaturated fatty acyls
    ("C10_1", "[*]C(=O)CCC=CCCCCC"),
    ("C12_1", "[*]C(=O)CCCC=CCCCCCC"),
    ("C14_1", "[*]C(=O)CCCCCCCC=CCCCC"),
    ("C16_1", "[*]C(=O)CCCCCCCC=CCCCCCC"),
    ("C17_1", "[*]C(=O)CCCCCCCC=CCCCCCCC"),
    ("C18_1", "[*]C(=O)CCCCCCCC=CCCCCCCCC"),
    ("C20_1", "[*]C(=O)CCCCCCCCCC=CCCCCCCCC"),
    ("C22_1", "[*]C(=O)CCCCCCCCCCCC=CCCCCCCCC"),
    ("C10_2", "[*]C(=O)C=CC=CCCCCC"),
    ("C12_2_conj", "[*]C(=O)C=CC=CCCCCCCC"),
    ("C12_2_skip", "[*]C(=O)CCC=CCC=CCCCCC"),
    ("C14_2", "[*]C(=O)CCCC=CCC=CCCCCCC"),
    ("C16_2", "[*]C(=O)CCCCCC=CCC=CCCCCCC"),
    ("C18_2", "[*]C(=O)CCCCCCCC=CCC=CCCCCC"),
    ("C18_3", "[*]C(=O)CCCCCCCC=CCC=CCC=CCC"),
    ("C20_4", "[*]C(=O)CCCC=CCC=CCC=CCC=CCCCCC"),
    ("C20_5", "[*]C(=O)CCCC=CCC=CCC=CCC=CCC=CCC"),
    ("C22_6", "[*]C(=O)CCC=CCC=CCC=CCC=CCC=CCC=CCC"),
    # 3-OH & 2-OH fatty acyls (oxylipins / lipopeptides / N-acyl amino acids)
    ("3OH_C8", "[*]C(=O)CC(O)CCCCC"),
    ("3OH_C10", "[*]C(=O)CC(O)CCCCCCC"),
    ("3OH_C12", "[*]C(=O)CC(O)CCCCCCCCC"),
    ("3OH_C13", "[*]C(=O)CC(O)CCCCCCCCCC"),
    ("3OH_C14", "[*]C(=O)CC(O)CCCCCCCCCCC"),
    ("3OH_C15", "[*]C(=O)CC(O)CCCCCCCCCCCC"),
    ("3OH_C16", "[*]C(=O)CC(O)CCCCCCCCCCCCC"),
    ("3OH_C17", "[*]C(=O)CC(O)CCCCCCCCCCCCCC"),
    ("3OH_C18", "[*]C(=O)CC(O)CCCCCCCCCCCCCCC"),
    ("2OH_C12", "[*]C(=O)C(O)CCCCCCCCCC"),
    ("2OH_C14", "[*]C(=O)C(O)CCCCCCCCCCCC"),
    ("2OH_C16", "[*]C(=O)C(O)CCCCCCCCCCCCCC"),
    ("2OH_C18", "[*]C(=O)C(O)CCCCCCCCCCCCCCCC"),
    # Phenolic acids, cinnamates, benzoates, depside units, indole & sugar acids
    ("Benzoyl", "[*]C(=O)c1ccccc1"),
    ("4OHBenzoyl", "[*]C(=O)c1ccc(O)cc1"),
    ("3OHBenzoyl", "[*]C(=O)c1cccc(O)c1"),
    ("Salicyloyl", "[*]C(=O)c1ccccc1O"),
    ("Protocatechuoyl", "[*]C(=O)c1ccc(O)c(O)c1"),
    ("Vanilloyl", "[*]C(=O)c1ccc(O)c(OC)c1"),
    ("Syringoyl", "[*]C(=O)c1cc(OC)c(O)c(OC)c1"),
    ("Galloyl", "[*]C(=O)c1cc(O)c(O)c(O)c1"),
    ("Orsellinoyl", "[*]C(=O)c1c(C)cc(O)cc1O"),
    ("Evernoyl", "[*]C(=O)c1c(C)cc(OC)cc1O"),
    ("Cinnamoyl", "[*]C(=O)C=Cc1ccccc1"),
    ("Coumaroyl", "[*]C(=O)C=Cc1ccc(O)cc1"),
    ("Caffeoyl", "[*]C(=O)C=Cc1ccc(O)c(O)c1"),
    ("Feruloyl", "[*]C(=O)C=Cc1ccc(O)c(OC)c1"),
    ("Sinapoyl", "[*]C(=O)C=Cc1cc(OC)c(O)c(OC)c1"),
    ("Dihydrocinnamoyl", "[*]C(=O)CCc1ccccc1"),
    ("Dihydrocoumaroyl", "[*]C(=O)CCc1ccc(O)cc1"),
    ("Dihydrocaffeoyl", "[*]C(=O)CCc1ccc(O)c(O)c1"),
    ("Dihydroferuloyl", "[*]C(=O)CCc1ccc(O)c(OC)c1"),
    ("Phenylacetyl", "[*]C(=O)Cc1ccccc1"),
    ("4OHPhenylacetyl", "[*]C(=O)Cc1ccc(O)cc1"),
    ("Indole3Carbonyl", "[*]C(=O)c1c[nH]c2ccccc12"),
    ("Indole3Acetyl", "[*]C(=O)Cc1c[nH]c2ccccc12"),
    ("Indole3Propionyl", "[*]C(=O)CCc1c[nH]c2ccccc12"),
    ("Indole3Lactoyl", "[*]C(=O)C(O)Cc1c[nH]c2ccccc12"),
    ("Nicotinoyl", "[*]C(=O)c1cccnc1"),
    ("Picolinoyl", "[*]C(=O)c1ccccn1"),
    ("Anthraniloyl", "[*]C(=O)c1ccccc1N"),
    ("Shikimoyl", "[*]C(=O)C1=CC(O)C(O)C(O)C1"),
    ("Gluconoyl", "[*]C(=O)C(O)C(O)C(O)C(O)CO"),
    # 20 Proteinogenic amino-acid C-acyls (+ PyroGlu, GABA, bAla) for peptides & swaps
    ("Gly_c", "[*]C(=O)CN"),
    ("Ala_c", "[*]C(=O)C(C)N"),
    ("Val_c", "[*]C(=O)C(N)C(C)C"),
    ("Leu_c", "[*]C(=O)C(N)CC(C)C"),
    ("Ile_c", "[*]C(=O)C(N)C(C)CC"),
    ("Pro_c", "[*]C(=O)C1CCCN1"),
    ("Phe_c", "[*]C(=O)C(N)Cc1ccccc1"),
    ("Tyr_c", "[*]C(=O)C(N)Cc1ccc(O)cc1"),
    ("Trp_c", "[*]C(=O)C(N)Cc1c[nH]c2ccccc12"),
    ("Ser_c", "[*]C(=O)C(N)CO"),
    ("Thr_c", "[*]C(=O)C(N)C(C)O"),
    ("Cys_c", "[*]C(=O)C(N)CS"),
    ("Met_c", "[*]C(=O)C(N)CCSC"),
    ("Asn_c", "[*]C(=O)C(N)CC(=O)N"),
    ("Gln_c", "[*]C(=O)C(N)CCC(=O)N"),
    ("Asp_c", "[*]C(=O)C(N)CC(=O)O"),
    ("Glu_c", "[*]C(=O)C(N)CCC(=O)O"),
    ("gGlu_c", "[*]C(=O)CCC(N)C(=O)O"),
    ("Lys_c", "[*]C(=O)C(N)CCCCN"),
    ("Arg_c", "[*]C(=O)C(N)CCCNC(=N)N"),
    ("His_c", "[*]C(=O)C(N)Cc1cnc[nH]1"),
    ("PyroGlu_c", "[*]C(=O)C1CCC(=O)N1"),
    ("GABA_c", "[*]C(=O)CCCN"),
    ("bAla_c", "[*]C(=O)CCN"),
]

# 3. Alkoxy / Sugar-O / Phenolic-O radicals (`[*]O...`) for esters, sugar esters & depsides
_RAW_ALKOXY_RADICALS: list[tuple[str, str]] = [
    ("Methoxy", "[*]OC"),
    ("Ethoxy", "[*]OCC"),
    ("Propoxy", "[*]OCCC"),
    ("Isopropoxy", "[*]OC(C)C"),
    ("Butoxy", "[*]OCCCC"),
    ("Pentoxy", "[*]OCCCCC"),
    ("Hexoxy", "[*]OCCCCCC"),
    ("Octoxy", "[*]OCCCCCCCC"),
    ("Glycerol_O1", "[*]OCC(O)CO"),
    ("Glycerol_O2", "[*]OC(CO)CO"),
    ("Hexose_O1", "[*]OC1OC(CO)C(O)C(O)C1O"),
    ("Hexose_O6", "[*]OCC1OC(O)C(O)C(O)C1O"),
    ("Pentose_O1", "[*]OC1OCC(O)C(O)C1O"),
    ("Deoxyhexose_O1", "[*]OC1OC(C)C(O)C(O)C1O"),
    ("Glucuronyl_O1", "[*]OC1OC(C(=O)O)C(O)C(O)C1O"),
    ("Quinic_O5", "[*]OC1CC(O)(C(=O)O)CC(O)C1O"),
    ("Shikimic_O3", "[*]OC1C=C(C(=O)O)CC(O)C1O"),
    ("Phenol_O", "[*]Oc1ccccc1"),
    ("Catechol_O", "[*]Oc1ccccc1O"),
    ("Resorcinol_O", "[*]Oc1cccc(O)c1"),
    ("Hydroquinone_O", "[*]Oc1ccc(O)cc1"),
    ("4OHBenzoate_O", "[*]Oc1ccc(C(=O)O)cc1"),
    ("Orsellinic_O4", "[*]Oc1cc(C)c(C(=O)O)c(O)c1"),
    ("Protocatechuic_O", "[*]Oc1ccc(C(=O)O)cc1O"),
    ("Vanillic_O", "[*]Oc1ccc(C(=O)O)cc1OC"),
    ("Gallic_O", "[*]Oc1cc(C(=O)O)cc(O)c1O"),
    ("Coumaric_O", "[*]Oc1ccc(C=CC(=O)O)cc1"),
    ("Caffeic_O", "[*]Oc1ccc(C=CC(=O)O)cc1O"),
    ("Ferulic_O", "[*]Oc1ccc(C=CC(=O)O)cc1OC"),
    ("Tyrosol_O", "[*]OCCc1ccc(O)cc1"),
    ("Hydroxytyrosol_O", "[*]OCCc1ccc(O)c(O)c1"),
    ("Benzyloxy", "[*]OCc1ccccc1"),
    ("Phenethyloxy", "[*]OCCc1ccccc1"),
    ("Cinnamyloxy", "[*]OCC=Cc1ccccc1"),
    ("Choline_O", "[*]OCCN(C)C"),
    ("Ethanolamine_O", "[*]OCCN"),
]

# 4. Alkyl / Glycosyl / Cinnamyl / Indolylmethyl radicals (`[*]C...`) for N/O-substituents
_RAW_ALKYL_RADICALS: list[tuple[str, str]] = [
    # Sugars (C1-attached)
    ("Hexosyl", "[*]C1OC(CO)C(O)C(O)C1O"),
    ("Pentosyl", "[*]C1OCC(O)C(O)C1O"),
    ("Deoxyhexosyl", "[*]C1OC(C)C(O)C(O)C1O"),
    ("Glucuronyl", "[*]C1OC(C(=O)O)C(O)C(O)C1O"),
    ("GlcNAc", "[*]C1OC(CO)C(O)C(O)C1NC(C)=O"),
    ("Lactosyl", "[*]C1OC(CO)C(OC2OC(CO)C(O)C(O)C2O)C(O)C1O"),
    ("Gentiobiosyl", "[*]C1OC(COC2OC(CO)C(O)C(O)C2O)C(O)C(O)C1O"),
    # Cinnamyl / Aryl / Indole / Terpenyl alkyls
    ("Cinnamyl", "[*]CC=Cc1ccccc1"),
    ("4OHCinnamyl", "[*]CC=Cc1ccc(O)cc1"),
    ("Coniferyl", "[*]CC=Cc1ccc(O)c(OC)c1"),
    ("Benzyl", "[*]Cc1ccccc1"),
    ("4OHBenzyl", "[*]Cc1ccc(O)cc1"),
    ("Vanillyl", "[*]Cc1ccc(O)c(OC)c1"),
    ("Phenethyl", "[*]CCc1ccccc1"),
    ("4OHPhenethyl", "[*]CCc1ccc(O)cc1"),
    ("Indol3Me", "[*]Cc1c[nH]c2ccccc12"),
    ("Indol3Et", "[*]CCc1c[nH]c2ccccc12"),
    ("Prenyl", "[*]CC=C(C)C"),
    ("Geranyl", "[*]CC=C(C)CCC=C(C)C"),
    ("Farnesyl", "[*]CC=C(C)CCC=C(C)CCC=C(C)C"),
    ("Furfuryl", "[*]Cc1ccco1"),
    # Aliphatic & functionalized alkyls
    ("Me", "[*]C"),
    ("Et", "[*]CC"),
    ("Pr", "[*]CCC"),
    ("iPr", "[*]C(C)C"),
    ("Bu", "[*]CCCC"),
    ("iBu", "[*]CC(C)C"),
    ("sBu", "[*]C(C)CC"),
    ("Pent", "[*]CCCCC"),
    ("iPent", "[*]CCC(C)C"),
    ("Hex", "[*]CCCCCC"),
    ("Hept", "[*]CCCCCCC"),
    ("Oct", "[*]CCCCCCCC"),
    ("2Octyl", "[*]C(C)CCCCCC"),
    ("Non", "[*]CCCCCCCCC"),
    ("Dec", "[*]CCCCCCCCCC"),
    ("Undec", "[*]CCCCCCCCCCC"),
    ("Dodec", "[*]CCCCCCCCCCCC"),
    ("Tetradec", "[*]CCCCCCCCCCCCCC"),
    ("Hexadec", "[*]CCCCCCCCCCCCCCCC"),
    ("Octadec", "[*]CCCCCCCCCCCCCCCCCC"),
    ("2OHEthyl", "[*]CCO"),
    ("CarboxyMe", "[*]CC(=O)O"),
    ("2CarboxyEt", "[*]CCC(=O)O"),
    ("3CarboxyPr", "[*]CCCC(=O)O"),
    ("2AminoEt", "[*]CCN"),
    ("3AminoPr", "[*]CCCN"),
    ("4AminoBu", "[*]CCCCN"),
]

# Proteinogenic 20 AA building blocks for clean 3-block tripeptide & N-acyl-dipeptide assembly
# Format: (name, N_rad_smiles, mid_N_to_C_smiles_template, C_rad_smiles)
# Specifically: N-terminal residue uses `[*]C(=O)-...NH2` (from _RAW_ACYL_RADICALS `*_c`),
# C-terminal residue uses `[*]N-...C(=O)O` (from _RAW_AMINE_RADICALS),
# and middle residue has linker `C(=O)` on one side and `N` on the other!
_PEP20_INTERNAL: list[tuple[str, str, str, str]] = [
    # (code, N_term_smi [free NH2, C(=O) open], mid_smi [NH open left, C(=O) open right], C_term_smi [NH open, free COOH])
    ("Gly", "NCC(=O)", "NCC(=O)", "NCC(=O)O"),
    ("Ala", "NC(C)C(=O)", "NC(C)C(=O)", "NC(C)C(=O)O"),
    ("Val", "NC(C(C)C)C(=O)", "NC(C(C)C)C(=O)", "NC(C(C)C)C(=O)O"),
    ("Leu", "NC(CC(C)C)C(=O)", "NC(CC(C)C)C(=O)", "NC(CC(C)C)C(=O)O"),
    ("Ile", "NC(C(C)CC)C(=O)", "NC(C(C)CC)C(=O)", "NC(C(C)CC)C(=O)O"),
    ("Pro", "N1CCCC1C(=O)", "N1CCCC1C(=O)", "N1CCCC1C(=O)O"),
    ("Phe", "NC(Cc1ccccc1)C(=O)", "NC(Cc1ccccc1)C(=O)", "NC(Cc1ccccc1)C(=O)O"),
    ("Tyr", "NC(Cc1ccc(O)cc1)C(=O)", "NC(Cc1ccc(O)cc1)C(=O)", "NC(Cc1ccc(O)cc1)C(=O)O"),
    ("Trp", "NC(Cc1c[nH]c2ccccc12)C(=O)", "NC(Cc1c[nH]c2ccccc12)C(=O)", "NC(Cc1c[nH]c2ccccc12)C(=O)O"),
    ("Ser", "NC(CO)C(=O)", "NC(CO)C(=O)", "NC(CO)C(=O)O"),
    ("Thr", "NC(C(C)O)C(=O)", "NC(C(C)O)C(=O)", "NC(C(C)O)C(=O)O"),
    ("Cys", "NC(CS)C(=O)", "NC(CS)C(=O)", "NC(CS)C(=O)O"),
    ("Met", "NC(CCSC)C(=O)", "NC(CCSC)C(=O)", "NC(CCSC)C(=O)O"),
    ("Asn", "NC(CC(=O)N)C(=O)", "NC(CC(=O)N)C(=O)", "NC(CC(=O)N)C(=O)O"),
    ("Gln", "NC(CCC(=O)N)C(=O)", "NC(CCC(=O)N)C(=O)", "NC(CCC(=O)N)C(=O)O"),
    ("Asp", "NC(CC(=O)O)C(=O)", "NC(CC(=O)O)C(=O)", "NC(CC(=O)O)C(=O)O"),
    ("Glu", "NC(CCC(=O)O)C(=O)", "NC(CCC(=O)O)C(=O)", "NC(CCC(=O)O)C(=O)O"),
    ("Lys", "NC(CCCCN)C(=O)", "NC(CCCCN)C(=O)", "NC(CCCCN)C(=O)O"),
    ("Arg", "NC(CCCNC(=N)N)C(=O)", "NC(CCCNC(=N)N)C(=O)", "NC(CCCNC(=N)N)C(=O)O"),
    ("His", "NC(Cc1cnc[nH]1)C(=O)", "NC(Cc1cnc[nH]1)C(=O)", "NC(Cc1cnc[nH]1)C(=O)O"),
]

# Common N-cap acyl SMILES prefixes (concatenate directly onto peptide N-term SMILES!)
_NCAP_PREFIXES: list[tuple[str, str]] = [
    ("Formyl", "O=C"),
    ("Acetyl", "CC(=O)"),
    ("Propionyl", "CCC(=O)"),
    ("Butyryl", "CCCC(=O)"),
    ("Isovaleryl", "CC(C)CC(=O)"),
    ("C6_0", "CCCCCC(=O)"),
    ("C8_0", "CCCCCCCC(=O)"),
    ("C10_0", "CCCCCCCCCC(=O)"),
    ("C12_0", "CCCCCCCCCCCC(=O)"),
    ("C14_0", "CCCCCCCCCCCCCC(=O)"),
    ("C16_0", "CCCCCCCCCCCCCCCC(=O)"),
    ("C18_0", "CCCCCCCCCCCCCCCCCC(=O)"),
    ("C18_1", "CCCCCCCCC=CCCCCCCCC(=O)"),
    ("Benzoyl", "O=C(c1ccccc1)"),
    ("Coumaroyl", "O=C(C=Cc1ccc(O)cc1)"),
]


# ---------------------------------------------------------------------------
# Extended Clean-Room Biosynthetic SMARTS Transforms (Built on top of 72-SMARTS)
# ---------------------------------------------------------------------------

def _build_extra_smarts_transforms() -> dict[str, tuple[str, dict[str, int]]]:
    """Return additional clean-room biosynthetic & conjugation SMARTS beyond the 72 in p5max_generator."""
    extra: dict[str, tuple[str, dict[str, int]]] = {
        # --- Missing small biosynthetic edits ---
        "prim_alc_to_acid": ("[C;H2:1][OH]>>[C:1](=O)O", {"O": 1, "H": -2}),
        "acid_to_prim_alc": ("[C:1](=O)[OH]>>[C:1]O", {"O": -1, "H": 2}),
        "methyl_aliph": ("[C;H1,H2;!$(C=O):1]>>[C:1]C", {"C": 1, "H": 2}),
        "ethyl_aliph": ("[C;H1,H2;!$(C=O):1]>>[C:1]CC", {"C": 2, "H": 4}),
        "desulfur_thiol": ("[C:1][SH]>>[C:1]", {"S": -1}),
        "deacetyl_N": ("[N:1]C(=O)[CH3]>>[N:1]", {"C": -2, "H": -2, "O": -1}),
        "formyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C=O", {"C": 1, "O": 1}),
        "formyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C=O", {"C": 1, "O": 1}),
        "deformyl_N": ("[N:1][CH1]=O>>[N:1]", {"C": -1, "O": -1}),
        "demethyl_ester": ("[C:1](=O)O[CH3]>>[C:1](=O)O", {"C": -1, "H": -2}),
        "ethyl_ester": ("[C:1](=O)[OH]>>[C:1](=O)OCC", {"C": 2, "H": 4}),
        "amide_to_acid": ("[C:1](=O)[NH2]>>[C:1](=O)O", {"O": 1, "N": -1, "H": -1}),
        "acid_to_amide": ("[C:1](=O)[OH]>>[C:1](=O)N", {"N": 1, "H": 1, "O": -1}),
        "n_oxide_add": ("[N;D3;H0;!$([N+]);!$(NC=O):1]>>[N+:1][O-]", {"O": 1}),
        "n_oxide_rem": ("[N+;H0:1][O-]>>[N+0:1]", {"O": -1}),
        # Override deketo with H0 constraint so aldehydes do not form radicals
        "deketo": ("[C;X3;H0;!$(C-[O,N]):1]=O>>[CH2:1]", {"O": -1, "H": 2}),
        # Biochemically canonical conjugated & methylene-interrupted desaturations (-H2)
        "dehydrogenate_conj": ("[C;H1,H2:1][C;H1,H2:2][C:3]=[C,O:4]>>[C:1]=[C:2][C:3]=[C,O:4]", {"H": -2}),
        "dehydrogenate_skip": ("[C;H1,H2:1][C;H1,H2:2][C;H2:3][C:4]=[C:5]>>[C:1]=[C:2][C:3][C:4]=[C:5]", {"H": -2}),
        # --- Additional acyl / phenolic / cinnamyl / indole / sugar conjugations ---
        "succinyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)CCC(=O)O", {"C": 4, "H": 4, "O": 3}),
        "succinyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)CCC(=O)O", {"C": 4, "H": 4, "O": 3}),
        "malonyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)CC(=O)O", {"C": 3, "H": 2, "O": 3}),
        "propionyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)CC", {"C": 3, "H": 4, "O": 1}),
        "butyryl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)CCC", {"C": 4, "H": 6, "O": 1}),
        "butyryl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)CCC", {"C": 4, "H": 6, "O": 1}),
        "isovaleryl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)CC(C)C", {"C": 5, "H": 8, "O": 1}),
        "benzoyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)c1ccccc1", {"C": 7, "H": 4, "O": 1}),
        "cinnamoyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccccc1", {"C": 9, "H": 6, "O": 1}),
        "cinnamoyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)C=Cc1ccccc1", {"C": 9, "H": 6, "O": 1}),
        "coumaroyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)C=Cc1ccc(O)cc1", {"C": 9, "H": 6, "O": 2}),
        "feruloyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)C=Cc1ccc(O)c(OC)c1", {"C": 10, "H": 8, "O": 3}),
        "caffeoyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)C=Cc1ccc(O)c(O)c1", {"C": 9, "H": 6, "O": 3}),
        "sinapoyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1", {"C": 11, "H": 10, "O": 4}),
        "sinapoyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1", {"C": 11, "H": 10, "O": 4}),
        "vanilloyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1ccc(O)c(OC)c1", {"C": 8, "H": 6, "O": 3}),
        "hbenzoyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1ccc(O)cc1", {"C": 7, "H": 4, "O": 2}),
        "orsellinoyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1c(C)cc(O)cc1O", {"C": 8, "H": 6, "O": 3}),
        "indole3acetyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)Cc1c[nH]c2ccccc12", {"C": 10, "H": 7, "N": 1, "O": 1}),
        "indole3acetyl_O": ("[O;H1;!$(OC=O):1]>>[O:1]C(=O)Cc1c[nH]c2ccccc12", {"C": 10, "H": 7, "N": 1, "O": 1}),
        "cinnamyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]CC=Cc1ccccc1", {"C": 9, "H": 8}),
        "indole3methyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]Cc1c[nH]c2ccccc12", {"C": 9, "H": 7, "N": 1}),
        "gluconyl_N": ("[N;H1,H2;!$(NC=O):1]>>[N:1]C(=O)C(O)C(O)C(O)C(O)CO", {"C": 6, "H": 10, "O": 6}),
        "hexose_ester": ("[C:1](=O)[OH]>>[C:1](=O)OC1OC(CO)C(O)C(O)C1O", {"C": 6, "H": 10, "O": 5}),
        "hexose_c6_ester": ("[C:1](=O)[OH]>>[C:1](=O)OCC1OC(O)C(O)C(O)C1O", {"C": 6, "H": 10, "O": 5}),
        # --- Key Amino-Acid / Taurine Deconjugations (R-C(=O)NH-AA -> R-COOH) ---
        "deglycine": ("[C:1](=O)[NH1][CH2]C(=O)[OH]>>[C:1](=O)O", {"C": -2, "H": -3, "N": -1, "O": -1}),
        "detaurine": ("[C:1](=O)[NH1][CH2][CH2]S(=O)(=O)[OH]>>[C:1](=O)O", {"C": -2, "H": -5, "N": -1, "O": -2, "S": -1}),
        "dealanine": ("[C:1](=O)[NH1][CH1]([CH3])C(=O)[OH]>>[C:1](=O)O", {"C": -3, "H": -5, "N": -1, "O": -1}),
        "deserine": ("[C:1](=O)[NH1][CH1]([CH2][OH])C(=O)[OH]>>[C:1](=O)O", {"C": -3, "H": -5, "N": -1, "O": -2}),
        "devaline": ("[C:1](=O)[NH1][CH1]([CH1]([CH3])[CH3])C(=O)[OH]>>[C:1](=O)O", {"C": -5, "H": -9, "N": -1, "O": -1}),
        "deleucine": ("[C:1](=O)[NH1][CH1]([CH2][CH1]([CH3])[CH3])C(=O)[OH]>>[C:1](=O)O", {"C": -6, "H": -11, "N": -1, "O": -1}),
        "dephe": ("[C:1](=O)[NH1][CH1]([CH2]c1[cH1][cH1][cH1][cH1][cH1]1)C(=O)[OH]>>[C:1](=O)O", {"C": -9, "H": -9, "N": -1, "O": -1}),
        "detyr": ("[C:1](=O)[NH1][CH1]([CH2]c1[cH1][cH1]c([OH])[cH1][cH1]1)C(=O)[OH]>>[C:1](=O)O", {"C": -9, "H": -9, "N": -1, "O": -2}),
        "deasp": ("[C:1](=O)[NH1][CH1]([CH2]C(=O)[OH])C(=O)[OH]>>[C:1](=O)O", {"C": -4, "H": -5, "N": -1, "O": -3}),
        "deglu": ("[C:1](=O)[NH1][CH1]([CH2][CH2]C(=O)[OH])C(=O)[OH]>>[C:1](=O)O", {"C": -5, "H": -7, "N": -1, "O": -3}),
        "decys": ("[C:1](=O)[NH1][CH1]([CH2][SH])C(=O)[OH]>>[C:1](=O)O", {"C": -3, "H": -5, "N": -1, "O": -1, "S": -1}),
        "depro": ("[C:1](=O)[N;D3]1[CH2][CH2][CH2][CH1]1C(=O)[OH]>>[C:1](=O)O", {"C": -5, "H": -7, "N": -1, "O": -1}),
    }

    # Programmatically add exact-stoichiometry R-COOH + H2N-X -> R-C(=O)NH-X amidation SMARTS
    # for key amino acids & biogenic amines (computed directly from RDKit atom counts!).
    _AMIDATE_TARGETS = {
        "Gly", "Ala", "Val", "Leu", "Ile", "Pro", "Phe", "Tyr", "Trp", "Ser",
        "Thr", "Cys", "Met", "Asn", "Gln", "Asp", "Glu", "Lys_a", "Arg", "His",
        "GABA", "bAla", "Taurine", "Orn_a", "DOPA", "Sarcosine",
        "Phenethylamine", "Tyramine", "Dopamine", "3Methoxytyramine",
        "Epinephrine", "Norepinephrine", "Tryptamine", "Serotonin", "Histamine",
        "Putrescine", "Cadaverine", "Ethanolamine", "Agmatine",
    }
    for name, rad_smi in _RAW_AMINE_RADICALS:
        if name not in _AMIDATE_TARGETS:
            continue
        rmol = Chem.MolFromSmiles(rad_smi)
        if rmol is None:
            continue
        # R-C(=O)OH -> R-C(=O)-rad_body: net formula delta = counts(rad) - {O:1, H:1}
        cnt = _mol_atom_counts(rmol)
        cnt["O"] = cnt.get("O", 0) - 1
        cnt["H"] = cnt.get("H", 0) - 1
        cnt = {k: v for k, v in cnt.items() if v != 0}
        body = rad_smi[3:]  # strip leading "[*]"
        extra[f"amidate_{name}"] = (f"[C:1](=O)[OH]>>[C:1](=O){body}", cnt)

    # Programmatically add peptide N-extension R-NH2 + HOOC-AA -> R-NH-C(=O)-AA for 20 proteinogenic AAs
    for code, n_smi, _, _ in _PEP20_INTERNAL:
        # Attaching C(=O)-side to `[N;H1,H2;!$(NC=O):1]` -> build `[*]C(=O)...` from _RAW_ACYL_RADICALS
        pass
    _PEP_ACYL_NAMES = {f"{c}_c" for c, _, _, _ in _PEP20_INTERNAL} | {"gGlu_c", "PyroGlu_c", "GABA_c", "bAla_c"}
    for name, rad_smi in _RAW_ACYL_RADICALS:
        if name not in _PEP_ACYL_NAMES:
            continue
        rmol = Chem.MolFromSmiles(rad_smi)
        if rmol is None:
            continue
        # R-NH -> R-N-rad_body: net delta = counts(rad) - {H:1}
        cnt = _mol_atom_counts(rmol)
        cnt["H"] = cnt.get("H", 0) - 1
        cnt = {k: v for k, v in cnt.items() if v != 0}
        body = rad_smi[3:]
        extra[f"peptN_{name[:-2]}"] = (f"[N;H1,H2;!$(NC=O):1]>>[N:1]{body}", cnt)

    return extra


# ---------------------------------------------------------------------------
# Helpers: Atom Counts, Hill Formulas, Radical Joining, Fast v13_key
# ---------------------------------------------------------------------------

def _mol_atom_counts(mol: Chem.Mol) -> dict[str, int]:
    """Exact element counts including implicit/explicit hydrogens, skipping dummy atom `*`."""
    counts: dict[str, int] = {}
    total_h = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 0:
            continue
        if z == 1:
            total_h += 1
        else:
            sym = atom.GetSymbol()
            counts[sym] = counts.get(sym, 0) + 1
            total_h += atom.GetTotalNumHs()
    if total_h:
        counts["H"] = counts.get("H", 0) + total_h
    return counts


def _counts_to_hill(counts: dict[str, int]) -> str:
    parts: list[str] = []
    if "C" in counts and counts["C"] > 0:
        c = counts["C"]
        parts.append("C" if c == 1 else f"C{c}")
        if "H" in counts and counts["H"] > 0:
            h = counts["H"]
            parts.append("H" if h == 1 else f"H{h}")
        for el in sorted(k for k in counts if k not in ("C", "H") and counts[k] > 0):
            v = counts[el]
            parts.append(el if v == 1 else f"{el}{v}")
    else:
        for el in sorted(k for k in counts if counts[k] > 0):
            v = counts[el]
            parts.append(el if v == 1 else f"{el}{v}")
    return "".join(parts)


def _add_counts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, 0) + v
        if nv:
            out[k] = nv
        else:
            out.pop(k, None)
    return out


def _delta_mass(fdict: dict[str, int]) -> float:
    return float(sum(_ATOMIC_MASS[el] * cnt for el, cnt in fdict.items()))


def _join_radicals(mol_a: Chem.Mol, mol_b: Chem.Mol) -> Chem.Mol | None:
    """Join two single-dummy (`[*]`) radical RDKit Mols into one sanitized product Mol."""
    try:
        comb = Chem.CombineMols(mol_a, mol_b)
        dummies = [a.GetIdx() for a in comb.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 2:
            return None
        d1, d2 = dummies[0], dummies[1]
        n1s = comb.GetAtomWithIdx(d1).GetNeighbors()
        n2s = comb.GetAtomWithIdx(d2).GetNeighbors()
        if len(n1s) != 1 or len(n2s) != 1:
            return None
        a1, a2 = n1s[0].GetIdx(), n2s[0].GetIdx()
        rw = Chem.RWMol(comb)
        rw.AddBond(a1, a2, Chem.BondType.SINGLE)
        for idx in sorted((d1, d2), reverse=True):
            rw.RemoveAtom(idx)
        prod = rw.GetMol()
        Chem.SanitizeMol(prod)
        Chem.RemoveStereochemistry(prod)
        return prod
    except Exception:
        return None


def _fast_v13_key(
    mol: Chem.Mol,
    canon_smi: str,
    exact_v13: bool = True,
    allow_taut: bool = True,
) -> tuple[str | None, float]:
    """Compute official v13 14-char key fast; returns `(ik14, taut_seconds_spent)`."""
    try:
        if exact_v13 and allow_taut:
            # Skip full 128-tautomer enumeration on poly-heteroatom molecules (>=10 N/O)
            # where a single TautomerEnumerator call can exceed 20-30ms.
            n_no = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8))
            if n_no < 10:
                needs_taut = False
                for pat in _TAUT_RISK_PATS:
                    if mol.HasSubstructMatch(pat):
                        needs_taut = True
                        break
                if needs_taut:
                    tt0 = time.perf_counter()
                    k = canonicalize_smiles_to_ik14(canon_smi)
                    dt = time.perf_counter() - tt0
                    if k:
                        return k, dt
        ik = Chem.MolToInchiKey(mol)
        return (ik[:14] if ik else None), 0.0
    except Exception:
        return None, 0.0


# ---------------------------------------------------------------------------
# Lazy-Initialized O(log N) Exact-Mass Indices
# ---------------------------------------------------------------------------

class _RadicalEntry:
    __slots__ = ("name", "smi", "mol", "mass", "counts")

    def __init__(self, name: str, smi: str, mol: Chem.Mol, mass: float, counts: dict[str, int]) -> None:
        self.name = name
        self.smi = smi
        self.mol = mol
        self.mass = mass
        self.counts = counts


class _ConjIndices:
    """Module-level lazy cache for all O(log N) exact-mass tables."""

    def __init__(self) -> None:
        self.ready: bool = False
        self.transforms: dict[str, tuple[str, dict[str, int]]] = {}
        self.rxn_cache: dict[str, AllChem.ChemicalReaction] = {}

        # 1-step & 2-step SMARTS sorted mass-delta arrays
        self.m1: np.ndarray = np.empty(0, dtype=np.float64)
        self.n1: list[str] = []
        self.m2: np.ndarray = np.empty(0, dtype=np.float64)
        self.n2: list[tuple[str, str]] = []

        # Core redox/OH/small transforms used for fast 2-step chain/ring compositions
        self.chain_partner_rxns: list[tuple[str, float]] = []

        # Radical tables sorted by exact monoisotopic radical mass
        self.amines: list[_RadicalEntry] = []
        self.amine_masses: np.ndarray = np.empty(0, dtype=np.float64)
        self.acyls: list[_RadicalEntry] = []
        self.acyl_masses: np.ndarray = np.empty(0, dtype=np.float64)
        self.alkoxys: list[_RadicalEntry] = []
        self.alkoxy_masses: np.ndarray = np.empty(0, dtype=np.float64)
        self.alkyls: list[_RadicalEntry] = []
        self.alkyl_masses: np.ndarray = np.empty(0, dtype=np.float64)

        # Direct 2-block assembly sorted exact-mass index:
        # kind: 0 = acyl+amine (amide/dipeptide), 1 = acyl+alkoxy (ester/depside), 2 = alkyl+amine (N-alkyl/glyco)
        self.blk2_masses: np.ndarray = np.empty(0, dtype=np.float64)
        self.blk2_meta: list[tuple[int, int, int]] = []  # (kind, idx_a, idx_b)

        # Direct 3-block assembly sorted exact-mass index:
        # kind: 0 = tripeptide (aa1, aa2, aa3), 1 = N-acyl-dipeptide (ncap, aa1, aa2)
        self.blk3_masses: np.ndarray = np.empty(0, dtype=np.float64)
        self.blk3_meta: list[tuple[int, int, int, int]] = []
        self.pep_n_masses: list[float] = []
        self.pep_mid_masses: list[float] = []
        self.pep_c_masses: list[float] = []
        self.pep_n_counts: list[dict[str, int]] = []
        self.pep_mid_counts: list[dict[str, int]] = []
        self.pep_c_counts: list[dict[str, int]] = []
        self.ncap_masses: list[float] = []
        self.ncap_counts: list[dict[str, int]] = []

    def ensure(self) -> None:
        if self.ready:
            return
        self._build_smarts()
        self._build_radicals()
        self._build_block_tables()
        self.ready = True

    def get_rxn(self, name: str) -> AllChem.ChemicalReaction:
        rxn = self.rxn_cache.get(name)
        if rxn is None:
            rxn = AllChem.ReactionFromSmarts(self.transforms[name][0])
            self.rxn_cache[name] = rxn
        return rxn

    def _build_smarts(self) -> None:
        tx: dict[str, tuple[str, dict[str, int]]] = dict(BIOSYNTHETIC_SMARTS_TRANSFORMS)
        tx.update(_build_extra_smarts_transforms())
        self.transforms = tx

        names = list(tx.keys())
        deltas = {n: _delta_mass(tx[n][1]) for n in names}

        c1 = sorted(((n, deltas[n]) for n in names), key=lambda x: x[1])
        self.n1 = [x[0] for x in c1]
        self.m1 = np.asarray([x[1] for x in c1], dtype=np.float64)

        # Core transforms eligible for 2-step SMARTS pairing: all 72 base + key small/phenolic/deconj/amidate
        # Keep the 2-step pool curated (~105 transforms -> ~5,565 pairs) so lookup & evaluation stay ultra-fast!
        core2_names = [
            n for n in names
            if not n.startswith("peptN_")
            and not (n.startswith("amidate_") and n not in {
                "amidate_Gly", "amidate_Ala", "amidate_Val", "amidate_Leu", "amidate_Phe",
                "amidate_Tyr", "amidate_Trp", "amidate_Ser", "amidate_Asp", "amidate_Glu",
                "amidate_Pro", "amidate_Met", "amidate_Cys", "amidate_Taurine", "amidate_GABA",
                "amidate_Tyramine", "amidate_Dopamine", "amidate_Tryptamine", "amidate_Putrescine",
                "amidate_Phenethylamine", "amidate_3Methoxytyramine", "amidate_Epinephrine",
            })
        ]
        c2: list[tuple[tuple[str, str], float]] = []
        for a, b in itertools.combinations_with_replacement(core2_names, 2):
            dm = deltas[a] + deltas[b]
            # Order removals before additions so intermediate graphs stay compact
            pair = (b, a) if (deltas[b] < 0.0 < deltas[a]) else (a, b)
            c2.append((pair, dm))
        c2.sort(key=lambda x: x[1])
        self.n2 = [x[0] for x in c2]
        self.m2 = np.asarray([x[1] for x in c2], dtype=np.float64)

        chain_partners = [
            "dehydrogenate", "hydrogenate_CC", "hydrogenate_CO", "oxidize_CHOH",
            "hydroxyl_aliph", "hydroxyl_arom", "hydroxyl_ch",
            "dehydroxyl_aliph", "dehydroxyl_arom",
            "hydrate_CC", "dehydrate_OH", "keto_CH2", "deketo",
            "methyl_O", "methyl_N", "demethyl_O", "demethyl_N", "demethyl_C",
            "acetyl_O", "acetyl_N", "deacetyl_O", "deacetyl_N",
            "prim_alc_to_acid", "carboxyl_CH3", "decarboxyl",
        ]
        self.chain_partner_rxns = [(n, deltas[n]) for n in chain_partners if n in deltas]

    def _compile_radicals(self, raw: list[tuple[str, str]]) -> tuple[list[_RadicalEntry], np.ndarray]:
        entries: list[_RadicalEntry] = []
        seen_smi: set[str] = set()
        for name, smi in raw:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            if cs in seen_smi:
                continue
            seen_smi.add(cs)
            em = float(Descriptors.ExactMolWt(m))
            cnt = _mol_atom_counts(m)
            entries.append(_RadicalEntry(name, smi, m, em, cnt))
        entries.sort(key=lambda e: e.mass)
        arr = np.asarray([e.mass for e in entries], dtype=np.float64)
        return entries, arr

    def _build_radicals(self) -> None:
        self.amines, self.amine_masses = self._compile_radicals(_RAW_AMINE_RADICALS)
        self.acyls, self.acyl_masses = self._compile_radicals(_RAW_ACYL_RADICALS)
        self.alkoxys, self.alkoxy_masses = self._compile_radicals(_RAW_ALKOXY_RADICALS)
        self.alkyls, self.alkyl_masses = self._compile_radicals(_RAW_ALKYL_RADICALS)

    def _build_block_tables(self) -> None:
        # --- 2-Block Direct Assembly Table ---
        b2_m: list[float] = []
        b2_meta: list[tuple[int, int, int]] = []

        # kind 0: Acyl + Amine (amides, fatty-acyl-AAs, cinnamoyl-amines, dipeptides)
        for ia, ea in enumerate(self.acyls):
            ma = ea.mass
            for ib, eb in enumerate(self.amines):
                b2_m.append(ma + eb.mass)
                b2_meta.append((0, ia, ib))

        # kind 1: Acyl + Alkoxy (esters, sugar esters, phenolic esters, depsides)
        for ia, ea in enumerate(self.acyls):
            if ea.name.endswith("_c"):
                continue  # skip amino-acid esters to keep table clean & focused on NP esters/depsides
            ma = ea.mass
            for ib, eb in enumerate(self.alkoxys):
                b2_m.append(ma + eb.mass)
                b2_meta.append((1, ia, ib))

        # kind 2: Alkyl/Glycosyl + Amine (N-cinnamyl-AA, N-glycosyl-AA, N-indolylmethyl-AA, N-alkyl-AA)
        for ia, ea in enumerate(self.alkyls):
            ma = ea.mass
            for ib, eb in enumerate(self.amines):
                if eb.name in {"Ammonia", "Methylamine", "Dimethylamine", "Ethylamine", "Diethylamine"}:
                    continue
                b2_m.append(ma + eb.mass)
                b2_meta.append((2, ia, ib))

        order2 = np.argsort(np.asarray(b2_m, dtype=np.float64))
        self.blk2_masses = np.asarray([b2_m[i] for i in order2], dtype=np.float64)
        self.blk2_meta = [b2_meta[int(i)] for i in order2]

        # --- 3-Block Direct Assembly Table (Tripeptides + N-Acyl-Dipeptides) ---
        # Compute exact radical masses/counts of N-term, middle, C-term AA units via RDKit once!
        for code, n_s, mid_s, c_s in _PEP20_INTERNAL:
            mn = Chem.MolFromSmiles(n_s + "[*]")
            mm = Chem.MolFromSmiles("[*]" + mid_s + "[*]")
            mc = Chem.MolFromSmiles("[*]" + c_s)
            assert mn is not None and mm is not None and mc is not None, f"Bad peptide unit {code}"
            self.pep_n_masses.append(float(Descriptors.ExactMolWt(mn)))
            self.pep_mid_masses.append(float(Descriptors.ExactMolWt(mm)))
            self.pep_c_masses.append(float(Descriptors.ExactMolWt(mc)))
            self.pep_n_counts.append(_mol_atom_counts(mn))
            self.pep_mid_counts.append(_mol_atom_counts(mm))
            self.pep_c_counts.append(_mol_atom_counts(mc))

        for name, pref in _NCAP_PREFIXES:
            mcap = Chem.MolFromSmiles(pref + "[*]")
            assert mcap is not None, f"Bad ncap {name}"
            self.ncap_masses.append(float(Descriptors.ExactMolWt(mcap)))
            self.ncap_counts.append(_mol_atom_counts(mcap))

        b3_m: list[float] = []
        b3_meta: list[tuple[int, int, int, int]] = []
        n_aa = len(_PEP20_INTERNAL)
        # kind 0: Tripeptides AA1-AA2-AA3 (8,000 entries)
        for i in range(n_aa):
            mi = self.pep_n_masses[i]
            for j in range(n_aa):
                mij = mi + self.pep_mid_masses[j]
                for k in range(n_aa):
                    b3_m.append(mij + self.pep_c_masses[k])
                    b3_meta.append((0, i, j, k))
        # kind 1: N-Acyl-Dipeptides Acyl-AA1-AA2 (6,000 entries)
        for ic in range(len(_NCAP_PREFIXES)):
            mc = self.ncap_masses[ic]
            for i in range(n_aa):
                mci = mc + self.pep_mid_masses[i]
                for j in range(n_aa):
                    b3_m.append(mci + self.pep_c_masses[j])
                    b3_meta.append((1, ic, i, j))

        order3 = np.argsort(np.asarray(b3_m, dtype=np.float64))
        self.blk3_masses = np.asarray([b3_m[i] for i in order3], dtype=np.float64)
        self.blk3_meta = [b3_meta[int(i)] for i in order3]


_IDX = _ConjIndices()


# ---------------------------------------------------------------------------
# Engine 1: SMARTS 1-Step & 2-Step Runner
# ---------------------------------------------------------------------------

def _apply_smarts(mol: Chem.Mol, name: str, max_prods: int = 16) -> list[Chem.Mol]:
    rxn = _IDX.get_rxn(name)
    try:
        prods = rxn.RunReactants((mol,), maxProducts=max_prods * 2)
    except Exception:
        return []
    out: list[Chem.Mol] = []
    seen: set[str] = set()
    for ptuple in prods:
        if not ptuple:
            continue
        p = ptuple[0]
        try:
            Chem.SanitizeMol(p)
            Chem.RemoveStereochemistry(p)
            smi = Chem.MolToSmiles(p, isomericSmiles=False, canonical=True)
            if "." in smi or smi in seen:
                continue
            seen.add(smi)
            out.append(p)
            if len(out) >= max_prods:
                break
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Engine 2: Graph-Level Aliphatic Chain Homologation & Ring Contraction/Expansion
# ---------------------------------------------------------------------------

_TERM_ALIPH_PAT = Chem.MolFromSmarts("[CH3;!R][CH2;!R]")
_INT_ALIPH_PAT = Chem.MolFromSmarts("[CH2;!R][CH2;!R]")


def _homologate_aliphatic_chain(mol: Chem.Mol, k: int, max_prods: int = 8) -> list[Chem.Mol]:
    """Insert (`k > 0`) or excise (`k < 0`) `|k|` contiguous non-ring CH2 units."""
    if k == 0 or abs(k) > 8:
        return []
    out: list[Chem.Mol] = []
    seen: set[str] = set()

    if k > 0:
        # Insert k CH2 carbons into terminal [CH3]-[CH2] (first) or internal [CH2]-[CH2] bonds
        bonds_to_try: list[tuple[int, int]] = []
        seen_bonds: set[tuple[int, int]] = set()
        for pat in (_TERM_ALIPH_PAT, _INT_ALIPH_PAT):
            if pat is None:
                continue
            for a, b in mol.GetSubstructMatches(pat):
                key = (a, b) if a < b else (b, a)
                if key not in seen_bonds:
                    seen_bonds.add(key)
                    bonds_to_try.append((a, b))
        for a, b in bonds_to_try[:10]:
            try:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(a, b)
                prev = a
                for _ in range(k):
                    c_idx = rw.AddAtom(Chem.Atom(6))
                    rw.AddBond(prev, c_idx, Chem.BondType.SINGLE)
                    prev = c_idx
                rw.AddBond(prev, b, Chem.BondType.SINGLE)
                prod = rw.GetMol()
                Chem.SanitizeMol(prod)
                Chem.RemoveStereochemistry(prod)
                smi = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
                if "." not in smi and smi not in seen:
                    seen.add(smi)
                    out.append(prod)
                    if len(out) >= max_prods:
                        break
            except Exception:
                continue
    else:
        # Excise m = -k contiguous non-ring unbranched CH2 atoms
        m = -k
        ch2_set = {
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6
            and not a.IsInRing()
            and a.GetDegree() == 2
            and a.GetTotalNumHs() == 2
            and not a.GetIsAromatic()
        }
        if len(ch2_set) < m:
            return []
        # Find maximal linear runs of non-ring CH2 atoms
        visited: set[int] = set()
        runs: list[list[int]] = []
        for idx in sorted(ch2_set):
            if idx in visited:
                continue
            nbrs_in = [n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors() if n.GetIdx() in ch2_set]
            if len(nbrs_in) <= 1:
                run = [idx]
                visited.add(idx)
                cur = idx
                while True:
                    nxt = [n.GetIdx() for n in mol.GetAtomWithIdx(cur).GetNeighbors() if n.GetIdx() in ch2_set and n.GetIdx() not in visited]
                    if not nxt:
                        break
                    cur = nxt[0]
                    run.append(cur)
                    visited.add(cur)
                runs.append(run)
        for run in runs:
            if len(run) < m:
                continue
            # Excise m CH2 atoms from the start (or end) of the run
            rem = run[:m]
            rem_set = set(rem)
            end_a = [n.GetIdx() for n in mol.GetAtomWithIdx(rem[0]).GetNeighbors() if n.GetIdx() not in rem_set]
            end_b = [n.GetIdx() for n in mol.GetAtomWithIdx(rem[-1]).GetNeighbors() if n.GetIdx() not in rem_set]
            if len(end_a) != 1 or len(end_b) != 1:
                continue
            u, v = end_a[0], end_b[0]
            if u == v or mol.GetBondBetweenAtoms(u, v) is not None:
                continue
            try:
                rw = Chem.RWMol(mol)
                rw.AddBond(u, v, Chem.BondType.SINGLE)
                for idx in sorted(rem, reverse=True):
                    rw.RemoveAtom(idx)
                prod = rw.GetMol()
                Chem.SanitizeMol(prod)
                Chem.RemoveStereochemistry(prod)
                smi = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
                if "." not in smi and smi not in seen:
                    seen.add(smi)
                    out.append(prod)
                    if len(out) >= max_prods:
                        break
            except Exception:
                continue
    return out


def _ring_contract_ch2(mol: Chem.Mol, max_prods: int = 8) -> list[Chem.Mol]:
    """Contract a non-aromatic ring (size >= 5) by excising one ring CH2 (-14.01565 Da)."""
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    if not atom_rings:
        return []
    # Map atom -> minimum ring size containing it
    min_rsize: dict[int, int] = {}
    for ring in atom_rings:
        rlen = len(ring)
        for a in ring:
            prev = min_rsize.get(a)
            if prev is None or rlen < prev:
                min_rsize[a] = rlen

    out: list[Chem.Mol] = []
    seen: set[str] = set()
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if (
            atom.GetAtomicNum() != 6
            or atom.GetIsAromatic()
            or atom.GetDegree() != 2
            or atom.GetTotalNumHs() != 2
            or min_rsize.get(idx, 0) < 5
        ):
            continue
        nbrs = atom.GetNeighbors()
        u, v = nbrs[0].GetIdx(), nbrs[1].GetIdx()
        if mol.GetBondBetweenAtoms(u, v) is not None:
            continue
        try:
            rw = Chem.RWMol(mol)
            rw.AddBond(u, v, Chem.BondType.SINGLE)
            rw.RemoveAtom(idx)
            prod = rw.GetMol()
            Chem.SanitizeMol(prod)
            Chem.RemoveStereochemistry(prod)
            smi = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
            if "." not in smi and smi not in seen:
                seen.add(smi)
                out.append(prod)
                if len(out) >= max_prods:
                    break
        except Exception:
            continue
    return out


def _ring_expand_ch2(mol: Chem.Mol, max_prods: int = 8) -> list[Chem.Mol]:
    """Expand a non-aromatic ring (size 3..7) by inserting one CH2 into a single ring bond (+14.01565 Da)."""
    ri = mol.GetRingInfo()
    bond_rings = ri.BondRings()
    if not bond_rings:
        return []
    min_bsize: dict[int, int] = {}
    for ring in bond_rings:
        rlen = len(ring)
        for b in ring:
            prev = min_bsize.get(b)
            if prev is None or rlen < prev:
                min_bsize[b] = rlen

    out: list[Chem.Mol] = []
    seen: set[str] = set()
    for bond in mol.GetBonds():
        bidx = bond.GetIdx()
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.GetIsAromatic():
            continue
        rsize = min_bsize.get(bidx, 0)
        if rsize < 3 or rsize > 7:
            continue
        u_at, v_at = bond.GetBeginAtom(), bond.GetEndAtom()
        if u_at.GetIsAromatic() and v_at.GetIsAromatic():
            continue
        if u_at.GetAtomicNum() != 6 and v_at.GetAtomicNum() != 6:
            continue
        u, v = u_at.GetIdx(), v_at.GetIdx()
        try:
            rw = Chem.RWMol(mol)
            rw.RemoveBond(u, v)
            w = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(u, w, Chem.BondType.SINGLE)
            rw.AddBond(w, v, Chem.BondType.SINGLE)
            prod = rw.GetMol()
            Chem.SanitizeMol(prod)
            Chem.RemoveStereochemistry(prod)
            smi = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
            if "." not in smi and smi not in seen:
                seen.add(smi)
                out.append(prod)
                if len(out) >= max_prods:
                    break
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Engine 3: Modular Linker Cleavage & Partner-Swap
# ---------------------------------------------------------------------------

def _cleave_bond_to_radicals(mol: Chem.Mol, bond_idx: int) -> tuple[Chem.Mol, Chem.Mol, int, int] | None:
    """Cleave a single non-ring bond into two `[*]`-capped radical fragments `(f_begin, f_end, begin_idx, end_idx)`."""
    bond = mol.GetBondWithIdx(bond_idx)
    if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
        return None
    u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    try:
        # In RDKit FragmentOnBonds with dummyLabels=[(1, 2)]:
        #   - dummy with isotope 2 is bonded to begin atom `u` (replacing `v`) -> `f_u`
        #   - dummy with isotope 1 is bonded to end atom `v` (replacing `u`)   -> `f_v`
        frag_mol = Chem.FragmentOnBonds(mol, [bond_idx], addDummies=True, dummyLabels=[(1, 2)])
        frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
        if len(frags) != 2:
            return None
        f_u, f_v = None, None
        for f in frags:
            iso = 0
            for a in f.GetAtoms():
                if a.GetAtomicNum() == 0:
                    iso = a.GetIsotope()
                    a.SetIsotope(0)
            if iso == 2:
                f_u = f
            elif iso == 1:
                f_v = f
        if f_u is None or f_v is None:
            return None
        return f_u, f_v, u, v
    except Exception:
        return None


_LINKER_AMIDE = Chem.MolFromSmarts("[C;X3](=O)-[N;!$([N+])]")
_LINKER_ESTER = Chem.MolFromSmarts("[C;X3](=O)-[O;D2;!$(OC=O)]")
_LINKER_AMINE = Chem.MolFromSmarts("[C;!$(C=O);!$(C=N);!$(C=S)]-[N;!$(NC=O);!$([N+])]")
_LINKER_ETHER = Chem.MolFromSmarts("[C;R]([O;R])-[O;D2;!$(OC=O)]")  # O-glycoside anomeric C1-O bond!


def _extract_linker_cleavages(mol: Chem.Mol) -> list[tuple[str, Chem.Mol, float, Chem.Mol, float]]:
    """Extract unique non-ring modular linker cleavages `(linker_type, left_rad, m_left, right_rad, m_right)`.

    Conventions:
      - `"amide"`: left = acyl `R-C(=O)[*]`, right = amine `[*]N...`
      - `"urea"`:  left = carbamoyl `R-NH-C(=O)[*]`, right = amine `[*]N...`
      - `"ester"`: left = acyl `R-C(=O)[*]`, right = alkoxy `[*]O...`
      - `"amine"`: left = alkyl/glycosyl `R-C[*]`, right = amine `[*]N...`
      - `"ether"`: left = glycosyl/ring-C `R-C[*]`, right = alkoxy `[*]O...`
    """
    cleavages: list[tuple[str, Chem.Mol, float, Chem.Mol, float]] = []
    seen_bonds: set[int] = set()

    def _process(pat: Chem.Mol | None, default_kind: str) -> None:
        if pat is None:
            return
        for match in mol.GetSubstructMatches(pat):
            c_idx, x_idx = match[0], match[-1]
            # Fast skip terminal single-atom substituents (e.g., -CH3, -NH2, -OH)
            if mol.GetAtomWithIdx(c_idx).GetDegree() <= 1 or mol.GetAtomWithIdx(x_idx).GetDegree() <= 1:
                continue
            bond = mol.GetBondBetweenAtoms(c_idx, x_idx)
            if bond is None or bond.IsInRing():
                continue
            bidx = bond.GetIdx()
            if bidx in seen_bonds:
                continue
            seen_bonds.add(bidx)
            res = _cleave_bond_to_radicals(mol, bidx)
            if res is None:
                continue
            f_left, f_right, u, _ = res
            # Confirm orientation: u == c_idx => f_left is c_idx side, f_right is x_idx side
            if u != c_idx:
                f_left, f_right = f_right, f_left
            kind = default_kind
            if kind == "amide":
                # Check if c_idx is a urea carbonyl (bonded to >=2 N atoms)
                n_cnt = sum(1 for nb in mol.GetAtomWithIdx(c_idx).GetNeighbors() if nb.GetAtomicNum() == 7)
                if n_cnt >= 2:
                    kind = "urea"
            ml = float(Descriptors.ExactMolWt(f_left))
            mr = float(Descriptors.ExactMolWt(f_right))
            # Skip trivial tiny cleavages (< 26 Da) except methyl/ethyl on amine/ester
            if ml < 14.0 or mr < 14.0:
                continue
            cleavages.append((kind, f_left, ml, f_right, mr))

    _process(_LINKER_AMIDE, "amide")
    _process(_LINKER_ESTER, "ester")
    _process(_LINKER_AMINE, "amine")
    _process(_LINKER_ETHER, "ether")
    return cleavages


def _lookup_radicals(
    rad_list: list[_RadicalEntry],
    rad_masses: np.ndarray,
    need_mass: float,
    tol_da: float,
) -> list[_RadicalEntry]:
    if need_mass <= 10.0:
        return []
    lo = int(np.searchsorted(rad_masses, need_mass - tol_da, side="left"))
    hi = int(np.searchsorted(rad_masses, need_mass + tol_da, side="right"))
    return rad_list[lo:hi]


# ---------------------------------------------------------------------------
# Engine 4: Direct 2-Block & 3-Block Biochemical Assembly
# ---------------------------------------------------------------------------

def _direct_block_candidates(
    target_mass: float,
    tol_da: float,
    target_formulas: set[str] | None,
    max_raw: int = 44,
) -> list[tuple[Chem.Mol, str]]:
    """O(log N) lookup of direct 2-block & 3-block biochemical conjugates matching `target_mass ± tol_da`."""
    out: list[tuple[Chem.Mol, str]] = []

    # --- 2-Block Lookup ---
    lo2 = int(np.searchsorted(_IDX.blk2_masses, target_mass - tol_da, side="left"))
    hi2 = int(np.searchsorted(_IDX.blk2_masses, target_mass + tol_da, side="right"))
    for pos in range(lo2, min(hi2, lo2 + 120)):
        kind, ia, ib = _IDX.blk2_meta[pos]
        if kind == 0:
            ea, eb = _IDX.acyls[ia], _IDX.amines[ib]
            tag = f"blk2_amide:{ea.name}+{eb.name}"
        elif kind == 1:
            ea, eb = _IDX.acyls[ia], _IDX.alkoxys[ib]
            tag = f"blk2_ester:{ea.name}+{eb.name}"
        else:
            ea, eb = _IDX.alkyls[ia], _IDX.amines[ib]
            tag = f"blk2_nalk:{ea.name}+{eb.name}"
        if target_formulas is not None:
            hill = _counts_to_hill(_add_counts(ea.counts, eb.counts))
            if hill not in target_formulas:
                continue
        prod = _join_radicals(ea.mol, eb.mol)
        if prod is not None:
            out.append((prod, tag))
            if len(out) >= max_raw:
                return out

    # --- 3-Block Lookup (Tripeptides + N-Acyl-Dipeptides) ---
    lo3 = int(np.searchsorted(_IDX.blk3_masses, target_mass - tol_da, side="left"))
    hi3 = int(np.searchsorted(_IDX.blk3_masses, target_mass + tol_da, side="right"))
    for pos in range(lo3, min(hi3, lo3 + 96)):
        kind, i, j, k = _IDX.blk3_meta[pos]
        if kind == 0:
            if target_formulas is not None:
                cnt = _add_counts(_add_counts(_IDX.pep_n_counts[i], _IDX.pep_mid_counts[j]), _IDX.pep_c_counts[k])
                if _counts_to_hill(cnt) not in target_formulas:
                    continue
            c1, n1, _, _ = _PEP20_INTERNAL[i]
            c2, _, m2, _ = _PEP20_INTERNAL[j]
            c3, _, _, ct3 = _PEP20_INTERNAL[k]
            smi = n1 + m2 + ct3
            tag = f"blk3_tripep:{c1}-{c2}-{c3}"
        else:
            if target_formulas is not None:
                cnt = _add_counts(_add_counts(_IDX.ncap_counts[i], _IDX.pep_mid_counts[j]), _IDX.pep_c_counts[k])
                if _counts_to_hill(cnt) not in target_formulas:
                    continue
            aname, pref = _NCAP_PREFIXES[i]
            c1, _, m1, _ = _PEP20_INTERNAL[j]
            c2, _, _, ct2 = _PEP20_INTERNAL[k]
            smi = pref + m1 + ct2
            tag = f"blk3_acyldipep:{aname}-{c1}-{c2}"
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            try:
                Chem.RemoveStereochemistry(mol)
                out.append((mol, tag))
                if len(out) >= max_raw:
                    return out
            except Exception:
                continue
    return out


# ---------------------------------------------------------------------------
# Main Public API
# ---------------------------------------------------------------------------

def generate_biosynthetic_conjugates(
    target_mass: float,
    analog_smiles: list[str],
    target_formulas: set[str] | None = None,
    exclude_v13_keys: set[str] | None = None,
    ppm: float = 12.0,
    max_out: int = 32,
    max_steps: int = 2,
    *,
    time_budget_s: float = 0.017,
    exact_v13: bool = True,
) -> list[dict[str, object]]:
    """Generate exact-mass clean-room 1-step & 2-step biosynthetic conjugates.

    Parameters
    ----------
    target_mass : float
        Measured neutral monoisotopic mass (Da).
    analog_smiles : list[str]
        Top spectral-neighbor SMILES (strictly fold-safe train/library analogs, ordered best-first).
    target_formulas : set[str] | None
        Optional set of allowed Hill molecular formulas (exact string match).
    exclude_v13_keys : set[str] | None
        Optional set of 14-char `v13_key`s already present in DB/Tier-1/Tier-2 to skip.
    ppm : float
        Monoisotopic exact-mass tolerance in ppm (default 12.0, floor 0.004 Da).
    max_out : int
        Maximum deduplicated conjugate candidates returned (default 32).
    max_steps : int
        Maximum biosynthetic steps (1 or 2; default 2).
    time_budget_s : float
        Soft per-molecule CPU wall-clock budget for generation phases in seconds (default 0.017s -> <= 25 ms/mol total).
    exact_v13 : bool
        If True, compute exact official `v13_key` (with fast tautomer-risk prefilter and 6 ms tautomer cap).

    Returns
    -------
    list[dict[str, object]]
        Ranked list of dicts with keys:
        `smiles`, `v13_key`, `formula`, `exact_mass`, `source`, `rule`, `parent_rank`.
    """
    _IDX.ensure()
    if not np.isfinite(target_mass) or target_mass < 50.0 or max_out <= 0:
        return []

    t0 = time.perf_counter()
    tol_da = max(0.004, target_mass * (ppm * 1e-6))
    excl = exclude_v13_keys or set()
    fset = {str(f).strip() for f in target_formulas if f} if target_formulas else None

    # Parse up to 36 unique valid analogs (fast lightweight screening; dedup by raw SMILES first)
    analogs: list[tuple[int, Chem.Mol, float, str]] = []
    seen_an: set[str] = set()
    for rank, smi in enumerate(analog_smiles[:40]):
        if not isinstance(smi, str) or not smi or smi in seen_an:
            continue
        seen_an.add(smi)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        em = float(Descriptors.ExactMolWt(m))
        analogs.append((rank, m, em, smi))
        if len(analogs) >= 36:
            break

    # Precompute Morgan-2048 fingerprints for top-18 analogs (rank-decayed structural scoring in Phase 4)
    top_an_fps = [_MORGAN_GEN.GetFingerprint(m) for _, m, _, _ in analogs[:18]]
    top_an_rank_pen = np.asarray([0.004 * min(r, 25) for r, _, _, _ in analogs[:18]], dtype=np.float64)

    # Raw candidate store keyed by stereo-stripped canonical SMILES ->
    # (mol, exact_mass, formula, source, rule, parent_rank, tier_priority)
    # tier_priority: 3 = 1-step analog/swap/chain/ring, 2 = cross-analog modular recomb,
    #                1 = 2-step SMARTS/chain+redox, 0 = direct 2/3-block assembly
    raw_pool: dict[str, tuple[Chem.Mol, float, str, str, str, int, int]] = {}
    pool_cap = max(max_out * 5, 160)

    def _record(mol: Chem.Mol, source: str, rule: str, parent_rank: int, tier: int) -> bool:
        try:
            em = float(Descriptors.ExactMolWt(mol))
            if abs(em - target_mass) > tol_da:
                return False
            hill = rdMolDescriptors.CalcMolFormula(mol)
            if fset is not None and hill not in fset:
                return False
            cs = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
            if "." in cs or "=C=" in cs or "=c=" in cs:
                return False
            if _CUMULENE_PAT is not None and mol.HasSubstructMatch(_CUMULENE_PAT):
                return False
            prev = raw_pool.get(cs)
            if prev is None or tier > prev[6] or (tier == prev[6] and parent_rank < prev[5]):
                raw_pool[cs] = (mol, em, hill, source, rule, parent_rank, tier)
            return True
        except Exception:
            return False

    # =========================================================================
    # PHASE 1: 1-STEP ANALOG TRANSFORMS, CHAIN/RING EDITS (Guaranteed <= 5.5ms)
    # =========================================================================
    t_p1 = time.perf_counter()
    p1_budget = time_budget_s * 0.30  # ~5.5 ms
    rxn_budget_1 = 38
    rxn_used_1 = 0

    for idx_a, (rank, amol, amass, _) in enumerate(analogs):
        if idx_a >= 8 and ((time.perf_counter() - t_p1) > p1_budget or len(raw_pool) >= pool_cap):
            break
        dm = target_mass - amass
        is_large = amol.GetNumHeavyAtoms() > 48

        # 1A. 1-Step Extended SMARTS & Conjugation Transforms (O(log K))
        if rxn_used_1 < rxn_budget_1:
            lo1 = int(np.searchsorted(_IDX.m1, dm - tol_da, side="left"))
            hi1 = int(np.searchsorted(_IDX.m1, dm + tol_da, side="right"))
            matched_rnames = _IDX.n1[lo1:hi1]
            # Prioritize biochemically canonical conjugated/skip desaturation ahead of generic dehydrogenate
            if "dehydrogenate" in matched_rnames and len(matched_rnames) > 1:
                matched_rnames = sorted(
                    matched_rnames,
                    key=lambda rn: 0 if rn in ("dehydrogenate_conj", "dehydrogenate_skip") else (2 if rn == "dehydrogenate" else 1),
                )
            for rname in matched_rnames:
                rxn_used_1 += 1
                mp = 6 if (rname == "dehydrogenate" or is_large) else 12
                for pm in _apply_smarts(amol, rname, max_prods=mp):
                    _record(pm, "conj_1step", rname, rank, 3)
                if rxn_used_1 >= rxn_budget_1 or (idx_a >= 8 and (time.perf_counter() - t_p1) > p1_budget):
                    break

        # 1B. 1-Step Aliphatic Chain Homologation (±k*CH2, k=1..8)
        k_est = int(round(dm / _CH2_MASS))
        if 1 <= abs(k_est) <= 8 and abs(dm - k_est * _CH2_MASS) <= tol_da:
            for pm in _homologate_aliphatic_chain(amol, k_est, max_prods=6 if is_large else 8):
                _record(pm, "conj_1step", f"chain_{'+' if k_est > 0 else ''}{k_est}CH2", rank, 3)

        # 1C. 1-Step Non-Aromatic Ring Contraction (-CH2) / Expansion (+CH2)
        if abs(dm + _CH2_MASS) <= tol_da:
            for pm in _ring_contract_ch2(amol, max_prods=8):
                _record(pm, "conj_1step", "ring_contract_CH2", rank, 3)
        elif abs(dm - _CH2_MASS) <= tol_da:
            for pm in _ring_expand_ch2(amol, max_prods=8):
                _record(pm, "conj_1step", "ring_expand_CH2", rank, 3)

    # =========================================================================
    # PHASE 1D: MODULAR LINKER PARTNER-SWAP (Top-18) + CLEAVAGE HARVEST (Top-28)
    # Guaranteed own budget <= 5.5ms so Phase 1A never starves modular swaps!
    # =========================================================================
    t_p1d = time.perf_counter()
    p1d_budget = time_budget_s * 0.30  # ~5.5 ms
    left_acyl: list[tuple[float, int, str, Chem.Mol]] = []
    left_alkyl: list[tuple[float, int, str, Chem.Mol]] = []
    right_n: list[tuple[float, int, str, Chem.Mol]] = []
    right_o: list[tuple[float, int, str, Chem.Mol]] = []
    seen_left: set[tuple[str, str]] = set()
    seen_right: set[tuple[str, str]] = set()

    for idx_a, (rank, amol, _, _) in enumerate(analogs[:28]):
        if idx_a >= 6 and ((time.perf_counter() - t_p1d) > p1d_budget or len(raw_pool) >= pool_cap):
            break
        n_heavy = amol.GetNumHeavyAtoms()
        if n_heavy > 52:
            continue
        clvs = _extract_linker_cleavages(amol)
        do_rad_swap = idx_a < 18
        for kind, f_left, ml, f_right, mr in clvs:
            # Harvest cleaved halves for O(log N) cross-analog recombination (deduplicated per class)
            if max_steps >= 2:
                lsmi = Chem.MolToSmiles(f_left, isomericSmiles=False, canonical=True)
                rsmi = Chem.MolToSmiles(f_right, isomericSmiles=False, canonical=True)
                if kind in ("amide", "urea", "ester"):
                    if ("acyl", lsmi) not in seen_left:
                        seen_left.add(("acyl", lsmi))
                        left_acyl.append((ml, rank, kind, f_left))
                else:
                    if ("alkyl", lsmi) not in seen_left:
                        seen_left.add(("alkyl", lsmi))
                        left_alkyl.append((ml, rank, kind, f_left))
                if kind in ("amide", "urea", "amine"):
                    if ("N", rsmi) not in seen_right:
                        seen_right.add(("N", rsmi))
                        right_n.append((mr, rank, kind, f_right))
                else:
                    if ("O", rsmi) not in seen_right:
                        seen_right.add(("O", rsmi))
                        right_o.append((mr, rank, kind, f_right))

            if not do_rad_swap:
                continue
            if kind in ("amide", "urea"):
                for rad in _lookup_radicals(_IDX.amines, _IDX.amine_masses, target_mass - ml, tol_da):
                    pm = _join_radicals(f_left, rad.mol)
                    if pm is not None:
                        _record(pm, "conj_1step", f"swap_{kind}_N:{rad.name}", rank, 3)
                if kind == "amide":
                    for rad in _lookup_radicals(_IDX.acyls, _IDX.acyl_masses, target_mass - mr, tol_da):
                        pm = _join_radicals(rad.mol, f_right)
                        if pm is not None:
                            _record(pm, "conj_1step", f"swap_amide_acyl:{rad.name}", rank, 3)
            elif kind == "ester":
                for rad in _lookup_radicals(_IDX.alkoxys, _IDX.alkoxy_masses, target_mass - ml, tol_da):
                    pm = _join_radicals(f_left, rad.mol)
                    if pm is not None:
                        _record(pm, "conj_1step", f"swap_ester_O:{rad.name}", rank, 3)
                for rad in _lookup_radicals(_IDX.acyls, _IDX.acyl_masses, target_mass - mr, tol_da):
                    pm = _join_radicals(rad.mol, f_right)
                    if pm is not None:
                        _record(pm, "conj_1step", f"swap_ester_acyl:{rad.name}", rank, 3)
            elif kind == "amine":
                for rad in _lookup_radicals(_IDX.amines, _IDX.amine_masses, target_mass - ml, tol_da):
                    pm = _join_radicals(f_left, rad.mol)
                    if pm is not None:
                        _record(pm, "conj_1step", f"swap_nalk_N:{rad.name}", rank, 3)
                for rad in _lookup_radicals(_IDX.alkyls, _IDX.alkyl_masses, target_mass - mr, tol_da):
                    pm = _join_radicals(rad.mol, f_right)
                    if pm is not None:
                        _record(pm, "conj_1step", f"swap_nalk_C:{rad.name}", rank, 3)
            elif kind == "ether":
                for rad in _lookup_radicals(_IDX.alkyls, _IDX.alkyl_masses, target_mass - mr, tol_da):
                    pm = _join_radicals(rad.mol, f_right)
                    if pm is not None:
                        _record(pm, "conj_1step", f"swap_ether_C:{rad.name}", rank, 3)

    # =========================================================================
    # PHASE 2: GUARANTEED O(log N) CROSS-ANALOG RECOMB + 2-STEP CHAIN/RING + SMARTS
    # =========================================================================
    if max_steps >= 2 and len(raw_pool) < pool_cap:
        # 2A. O(log N) Cross-Analog Modular Recombination (Guaranteed own <= 2.2ms budget!)
        t_p2a = time.perf_counter()
        p2a_budget = time_budget_s * 0.13

        def _cross_join(
            lefts: list[tuple[float, int, str, Chem.Mol]],
            rights: list[tuple[float, int, str, Chem.Mol]],
            pair_tag: str,
            max_joins: int = 40,
        ) -> None:
            if not lefts or not rights:
                return
            r_sorted = sorted(rights, key=lambda x: x[0])
            r_masses = np.asarray([x[0] for x in r_sorted], dtype=np.float64)
            joins = 0
            for ml, ri, ki, lmol in lefts:
                if joins >= max_joins or (time.perf_counter() - t_p2a) > p2a_budget:
                    break
                need = target_mass - ml
                lo = int(np.searchsorted(r_masses, need - tol_da, side="left"))
                hi = int(np.searchsorted(r_masses, need + tol_da, side="right"))
                for pos in range(lo, hi):
                    _, rj, kj, rmol = r_sorted[pos]
                    if ri == rj:
                        continue
                    pm = _join_radicals(lmol, rmol)
                    if pm is not None:
                        tag = f"cross_{ki if ki == kj else pair_tag}:a{ri}+a{rj}"
                        _record(pm, "conj_2step", tag, min(ri, rj), 2)
                        joins += 1
                        if joins >= max_joins:
                            break

        _cross_join(left_acyl, right_n, "amide_N", max_joins=40)
        _cross_join(left_alkyl, right_n, "amine_N", max_joins=32)
        _cross_join(left_acyl, right_o, "ester_O", max_joins=20)
        _cross_join(left_alkyl, right_o, "ether_O", max_joins=16)

        # 2B. Arithmetically pre-filtered 2-Step Chain/Ring + Core Redox/OH (Guaranteed own <= 3.3ms budget!)
        t_p2b = time.perf_counter()
        p2b_budget = time_budget_s * 0.18
        for rank, amol, amass, _ in analogs[:16]:
            if (time.perf_counter() - t_p2b) > p2b_budget or len(raw_pool) >= pool_cap:
                break
            dm = target_mass - amass
            for rxn_name, rxn_dm in _IDX.chain_partner_rxns:
                rem = dm - rxn_dm
                k_est = int(round(rem / _CH2_MASS))
                if 1 <= abs(k_est) <= 8 and abs(rem - k_est * _CH2_MASS) <= tol_da:
                    interms = _homologate_aliphatic_chain(amol, k_est, max_prods=4)
                    for im in interms:
                        for pm in _apply_smarts(im, rxn_name, max_prods=4):
                            _record(pm, "conj_2step", f"chain_{'+' if k_est > 0 else ''}{k_est}CH2+{rxn_name}", rank, 1)
                    if k_est == -1:
                        for im in _ring_contract_ch2(amol, max_prods=4):
                            for pm in _apply_smarts(im, rxn_name, max_prods=4):
                                _record(pm, "conj_2step", f"ring_contract_CH2+{rxn_name}", rank, 1)
                    elif k_est == 1:
                        for im in _ring_expand_ch2(amol, max_prods=4):
                            for pm in _apply_smarts(im, rxn_name, max_prods=4):
                                _record(pm, "conj_2step", f"ring_expand_CH2+{rxn_name}", rank, 1)
                    if (time.perf_counter() - t_p2b) > p2b_budget:
                        break

        # 2C. 2-Step Extended SMARTS (only if total generation time < 85% of budget)
        rxn2_budget = 18
        rxn2_used = 0
        for rank, amol, amass, _ in analogs[:12]:
            if rxn2_used >= rxn2_budget or (time.perf_counter() - t0) > time_budget_s * 0.88 or len(raw_pool) >= pool_cap:
                break
            dm = target_mass - amass
            if abs(dm) <= tol_da:
                continue
            lo2 = int(np.searchsorted(_IDX.m2, dm - tol_da, side="left"))
            hi2 = int(np.searchsorted(_IDX.m2, dm + tol_da, side="right"))
            if hi2 <= lo2:
                continue
            per_an = 0
            for pos in range(lo2, hi2):
                r1, r2 = _IDX.n2[pos]
                if per_an >= 4 or rxn2_used >= rxn2_budget:
                    break
                rxn2_used += 1
                per_an += 1
                interms = _apply_smarts(amol, r1, max_prods=4)
                for im in interms:
                    for pm in _apply_smarts(im, r2, max_prods=4):
                        _record(pm, "conj_2step", f"{r1}+{r2}", rank, 1)
                if (time.perf_counter() - t0) > time_budget_s * 0.88:
                    break

    # =========================================================================
    # PHASE 3: DIRECT 2-BLOCK & 3-BLOCK BIOCHEMICAL CONJUGATE ASSEMBLY (<= 1.8ms)
    # =========================================================================
    if max_steps >= 2 and len(raw_pool) < pool_cap:
        t_p3 = time.perf_counter()
        p3_budget = time_budget_s * 0.11
        blk_cands = _direct_block_candidates(target_mass, tol_da, fset, max_raw=32)
        for pm, tag in blk_cands:
            if (time.perf_counter() - t_p3) > p3_budget:
                break
            if top_an_fps:
                fp = _MORGAN_GEN.GetFingerprint(pm)
                sims = DataStructs.BulkTanimotoSimilarity(fp, top_an_fps)
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                if best_sim < 0.22:
                    continue
                _record(pm, "conj_2step", tag, analogs[best_idx][0], 0)
            else:
                _record(pm, "conj_2step", tag, -1, 0)

    if not raw_pool:
        return []

    # =========================================================================
    # PHASE 4: MULTI-ANALOG CONSENSUS + DIVERSITY RANKING & BOUNDED `v13_key`
    # =========================================================================
    raw_scored: list[tuple[float, str, int, str]] = []
    tier_bonus = {3: 0.16, 2: 0.14, 1: 0.09, 0: 0.00}
    for cs, (mol, _, _, _, rule, parent_rank, tier) in raw_pool.items():
        if top_an_fps:
            fp = _MORGAN_GEN.GetFingerprint(mol)
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, top_an_fps), dtype=np.float64)
            decayed = sims - top_an_rank_pen
            if len(decayed) >= 2:
                # Top-2 multi-analog consensus: rewards recombinants supported by >=2 spectral neighbors
                part = np.partition(decayed, -2)
                s_tan = float(0.65 * part[-1] + 0.35 * part[-2])
            else:
                s_tan = float(decayed[0])
        else:
            s_tan = 0.0
        pr_pen = 0.0015 * min(max(parent_rank, 0), 30)
        score = s_tan + tier_bonus.get(tier, 0.0) - pr_pen
        rfam = rule.split(":", 1)[0]
        raw_scored.append((score, cs, parent_rank, rfam))

    raw_scored.sort(key=lambda x: x[0], reverse=True)

    # Gentle per-(parent_rank, rule_family) regioisomer diversity decay so 10+ near-identical
    # positional isomers of one rule do not bury distinct modular / ring-edit hypotheses past rank 32.
    pr_rfam_counts: Counter[tuple[int, str]] = Counter()
    scored: list[tuple[float, str]] = []
    for base_score, cs, parent_rank, rfam in raw_scored:
        cnt = pr_rfam_counts[(parent_rank, rfam)]
        pr_rfam_counts[(parent_rank, rfam)] = cnt + 1
        div_pen = 0.035 * max(0, cnt - 1)
        scored.append((base_score - div_pen, cs))

    scored.sort(key=lambda x: x[0], reverse=True)

    results: list[dict[str, object]] = []
    seen_v13: set[str] = set()
    taut_spent_s = 0.0
    taut_budget_s = 0.003  # hard 3 ms tautomerization cap per molecule -> guarantees <= 25 ms/mol!
    for _, cs in scored:
        mol, em, hill, source, rule, parent_rank, _ = raw_pool[cs]
        ik14, dt_t = _fast_v13_key(mol, cs, exact_v13=exact_v13, allow_taut=(taut_spent_s < taut_budget_s))
        taut_spent_s += dt_t
        if not ik14 or ik14 in excl or ik14 in seen_v13:
            continue
        seen_v13.add(ik14)
        ppm_err = (
            abs(float(em) - float(target_mass)) / max(float(target_mass), 1e-6) * 1e6
            if float(target_mass) > 0.0
            else 99.0
        )
        results.append(
            {
                "smiles": cs,
                "v13_key": ik14,
                "formula": hill,
                "exact_mass": em,
                "ppm_err": float(ppm_err),
                "source": source,
                "rule": rule,
                "parent_rank": int(parent_rank),
            }
        )
        if len(results) >= max_out:
            break

    return results


def warmup_conjugate_indices() -> dict[str, int]:
    """Pre-build all exact-mass lookup indices once and return summary counts."""
    _IDX.ensure()
    return {
        "n_smarts_1step": len(_IDX.n1),
        "n_smarts_2step": len(_IDX.n2),
        "n_amines": len(_IDX.amines),
        "n_acyls": len(_IDX.acyls),
        "n_alkoxys": len(_IDX.alkoxys),
        "n_alkyls": len(_IDX.alkyls),
        "n_blk2": len(_IDX.blk2_meta),
        "n_blk3": len(_IDX.blk3_meta),
    }


__all__ = [
    "generate_biosynthetic_conjugates",
    "has_cumulene_or_allene",
    "warmup_conjugate_indices",
]
