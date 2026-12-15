"""Plan tokens of the latent1 run (owner, 2026-11-24: "lets do ALL of those"; docs/representations.md S301).

A structure is written as `<formula head> <plan span> | <SMILES>`, where the plan span is what a chemist works out
before drawing the structure:

    PLAN  <class>  (<substituent> <count>)*  <core formula>  <code1> <code2>

class        one of CLASSES by SMARTS rules, first match wins ('other' when none matches)
substituent  counts of glycosyl and acyl units (SUBSTITUENTS) found on the structure, zero counts omitted
core formula the formula minus the units' residues (exact): the aglycone of a glycoside, the deacylated core of an
             ester; written like a formula head (element characters, one count token). Omitted when a unit is not one
             clean residue bound at one point (core_of), so the arithmetic always holds where a core is written
codes        two-level k-means codes (64 x 16) of the whole-molecule Murcko scaffold's Morgan fingerprint (2,048 bits,
             radius 2; sugar rings stay in it), fitted on training structures only (tools/build_latent_rows.py);
             acyclic structures get CODE*_ACYCLIC

Everything is a deterministic function of the stereo-free canonical structure, so two spellings of one structure get
one plan. The codes are lossy (many scaffolds share a code). New token ids are appended after the scheme-1 vocabulary
(casmi.spectrum_likelihood.VOCAB); element characters and counts reuse the existing tokens. The span holds no '|'."""
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from casmi import spectrum_likelihood as sl

CLASSES = ('isoflavonoid', 'flavonoid', 'coumarin', 'chromone', 'xanthone', 'anthraquinone', 'stilbene',
           'phenylpropanoid', 'steroid', 'peptide', 'alkaloid', 'terpenoid', 'macrolide', 'lipid', 'other')
SUBSTITUENTS = ('hexose', 'deoxyhexose', 'pentose', 'uronic', 'acetyl', 'malonyl', 'methoxy', 'hydroxycinnamoyl',
                'sulfate', 'phosphate')
LEVEL1, LEVEL2 = 64, 16

PLAN = sl.VOCAB
CLASS0 = PLAN + 1
SUB0 = CLASS0 + len(CLASSES)
CODE10 = SUB0 + len(SUBSTITUENTS)                 # LEVEL1 codes, then CODE1_ACYCLIC
CODE1_ACYCLIC = CODE10 + LEVEL1
CODE20 = CODE1_ACYCLIC + 1                       # LEVEL2 codes, then CODE2_ACYCLIC
CODE2_ACYCLIC = CODE20 + LEVEL2
VOCAB = CODE2_ACYCLIC + 1

CODES_PATH = Path(os.environ.get('CASMI_PLAN_CODES', 'var/lean/latent1/codes.npz'))
BAR = sl.BYTE0 + ord('|') - 32

# Class rules: SMARTS that must all be absent (None) or a callable; order matters (first match wins).
_PYRAN = '[#8]1~[#6]~[#6]~[#6]~c2ccccc21'                                   # chromane-like ring fused to a benzene
_CLASS_SMARTS = {
    'isoflavonoid': ['[#8]1~[#6]~[#6](-c3ccccc3)~[#6]~c2ccccc21'],         # 3-aryl chromane (isoflavone, isoflavan)
    'flavonoid': ['[#8]1~[#6](-c3ccccc3)~[#6]~[#6]~c2ccccc21',               # 2-aryl chromane (flavone, flavanone, flavylium)
                  '[CX3](=O)(-c1ccccc1)-[CH]=[CH]-c1ccccc1',                 # chalcone
                  '[#8]1~[#6](=[CH]-c3ccccc3)~[#6](=O)~c2ccccc21'],          # aurone
    'coumarin': ['[#8]=[#6]1~[#6]~[#6]~c2ccccc2~[#8]1'],
    'xanthone': ['[#6]1(=[#8])~c2ccccc2~[#8]~c2ccccc12'],                   # before chromone, which it contains
    'chromone': ['[#8]1~[#6]~[#6]~[#6](=[#8])~c2ccccc21'],
    'anthraquinone': ['[#6]1(=[#8])~c2ccccc2~[#6](=[#8])~c2ccccc12'],
    'stilbene': ['c-[CH;!R]=[CH;!R]-c'],
    'phenylpropanoid': ['c-[CH;!R]=[CH;!R]-[CX3]=O', 'c-[CH2;!R]-[CH2;!R]-[CX3]=O', 'c-[CH;!R]=[CH;!R]-[CH2;!R]-[OX2]'],
    'steroid': ['[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2'],
    'peptide': ['[NX3]-[CX4]-[CX3](=O)-[NX3]-[CX4]-[CX3](=O)'],
    'alkaloid': ['[#7;R;!$([#7]-[#6]=[#8]);!$([#7]~[#8]);!$([#7]-[#6]=[#16])]'],
}
_LIPID = '[CH2][CH2][CH2][CH2][CH2][CH2][CH2][CH2]'
_GEM = '[CH3]-[#6](-[CH3])'

# Substituents: the atoms of the unit (unmapped) and its attachment (map number 1, kept). Units are cut in this order;
# a match that touches atoms already cut is skipped. Residues are formula changes per unit (unit atoms minus one H).
_SUB_SMARTS = {
    'hexose': '[#6,#8,#7:1]-[C;R1]1[O;R1][C;R1]([CH2][OX2])[C;R1]([OX2])[C;R1]([OX2])[C;R1]1[OX2]',
    'uronic': '[#6,#8,#7:1]-[C;R1]1[O;R1][C;R1]([CX3](=O)[OX2,OX1-])[C;R1]([OX2])[C;R1]([OX2])[C;R1]1[OX2]',
    'deoxyhexose': '[#6,#8,#7:1]-[C;R1]1[O;R1][C;R1]([CH3])[C;R1]([OX2])[C;R1]([OX2])[C;R1]1[OX2]',
    'pentose': '[#6,#8,#7:1]-[C;R1]1[O;R1][CH2;R1][C;R1]([OX2])[C;R1]([OX2])[C;R1]1[OX2]',
    'pentofuranose': '[#6,#8,#7:1]-[C;R1]1[O;R1][C;R1]([CH2][OX2])[C;R1]([OX2])[C;R1]1[OX2]',
    'hydroxycinnamoyl': '[OX2,NX3:1]-[CX3](=O)-[CH]=[CH]-c1ccc([OX2])cc1',
    'malonyl': '[OX2,NX3:1]-[CX3](=O)-[CH2]-[CX3](=O)-[OX2H1,OX1-]',
    'acetyl': '[OX2,NX3:1]-[CX3](=O)-[CH3]',
    'sulfate': '[OX2;$(O[#6]):1]-[SX4](=O)(=O)-[OX2H1,OX1-]',
    'phosphate': '[OX2;$(O[#6]):1]-[PX4](=O)(-[OX2H1,OX1-])-[OX2H1,OX1-]',
    'methoxy': '[OX2;$(O[#6;!$([#6]=[#8])]):1]-[CH3]',
}
_SUB_TYPE = {'pentofuranose': 'pentose'}                    # extra patterns counted under a listed type
RESIDUES = {'hexose': 'C6H10O5', 'deoxyhexose': 'C6H10O4', 'pentose': 'C5H8O4', 'uronic': 'C6H8O6',
            'acetyl': 'C2H2O1', 'malonyl': 'C3H2O3', 'methoxy': 'C1H2', 'sulfate': 'O3S1', 'phosphate': 'H1O3P1'}
# methoxy: the unit is O-CH3 replaced by OH, i.e. CH2 (the O stays); hydroxycinnamoyl varies (coumaroyl, caffeoyl,
# feruloyl, sinapoyl) and is checked against its actual atoms.


@lru_cache(maxsize=1)
def _compiled():
    from rdkit import Chem
    classes = [(name, [Chem.MolFromSmarts(s) for s in pats]) for name, pats in _CLASS_SMARTS.items()]
    subs = [(name, Chem.MolFromSmarts(s)) for name, s in _SUB_SMARTS.items()]
    extra = {'lipid': Chem.MolFromSmarts(_LIPID), 'gem': Chem.MolFromSmarts(_GEM)}
    for _, pats in classes:
        assert all(p is not None for p in pats)
    assert all(p is not None for _, p in subs) and all(extra.values())
    return classes, subs, extra


def canonical(smiles):
    """(mol, canonical stereo-free SMILES) or (None, None)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None, None
    Chem.RemoveStereochemistry(mol)
    text = Chem.MolToSmiles(mol, isomericSmiles=False)
    return Chem.MolFromSmiles(text), text


def np_class(mol):
    from rdkit.Chem import rdMolDescriptors
    classes, _, extra = _compiled()
    for name, pats in classes:
        if any(mol.HasSubstructMatch(p) for p in pats):
            return name
    symbols = {a.GetSymbol() for a in mol.GetAtoms()}
    carbons = sum(a.GetSymbol() == 'C' for a in mol.GetAtoms())
    ri = mol.GetRingInfo()
    lactone_ring = any(len(r) >= 12 for r in ri.AtomRings()) and mol.HasSubstructMatch(_lactone())
    if lactone_ring:
        return 'macrolide'
    if (carbons >= 10 and symbols <= {'C', 'O'} and rdMolDescriptors.CalcNumAromaticRings(mol) == 0
            and mol.HasSubstructMatch(extra['gem'])):
        return 'terpenoid'
    if mol.HasSubstructMatch(extra['lipid']):
        return 'lipid'
    return 'other'


@lru_cache(maxsize=1)
def _lactone():
    from rdkit import Chem
    return Chem.MolFromSmarts('[#6;R](=O)[#8;R]')


def substituents(mol):
    """(counts by SUBSTITUENTS, set of cut atom indices, number of cut bonds to kept atoms, hydroxycinnamoyl atoms)."""
    _, subs, _ = _compiled()
    counts = dict.fromkeys(SUBSTITUENTS, 0)
    cut, hca = set(), []
    for name, patt in subs:
        unit_idx = [a.GetIdx() for a in patt.GetAtoms() if a.GetAtomMapNum() != 1]
        anchor_idx = [a.GetIdx() for a in patt.GetAtoms() if a.GetAtomMapNum() == 1]
        for match in mol.GetSubstructMatches(patt, uniquify=True):
            unit = {match[i] for i in unit_idx}
            if unit & cut:
                continue
            if name == 'hydroxycinnamoyl':                       # take the ring's own O-substituents with it (OH, OMe)
                unit |= _ring_hangers(mol, unit, skip={match[i] for i in anchor_idx}) - cut
            cut |= unit
            counts[_SUB_TYPE.get(name, name)] += 1
            if name == 'hydroxycinnamoyl':
                hca.append(unit)
    bonds = sum(1 for b in mol.GetBonds() if (b.GetBeginAtomIdx() in cut) != (b.GetEndAtomIdx() in cut))
    return counts, cut, bonds, hca


def _ring_hangers(mol, unit, skip=(), most=4):
    """Small acyclic pieces (at most `most` heavy atoms, no ring atom) whose only contact with the rest of the molecule
    is `unit`: an aryl OH or OMe of a hydroxycinnamoyl goes with it."""
    out = set()
    for start in {n.GetIdx() for i in unit for n in mol.GetAtomWithIdx(i).GetNeighbors()} - unit - set(skip):
        if start in out:
            continue
        piece, todo, ok = {start}, [start], True
        while todo and ok:
            a = mol.GetAtomWithIdx(todo.pop())
            if a.IsInRing() or len(piece) > most:
                ok = False
                break
            for n in a.GetNeighbors():
                j = n.GetIdx()
                if j in skip:
                    ok = False
                    break
                if j not in unit and j not in piece:
                    piece.add(j)
                    todo.append(j)
        if ok and len(piece) <= most:
            out |= piece
    return out


def _counts_of(mol, atoms=None):
    counts = {}
    for a in (mol.GetAtoms() if atoms is None else (mol.GetAtomWithIdx(i) for i in atoms)):
        counts[a.GetSymbol()] = counts.get(a.GetSymbol(), 0) + 1
        counts['H'] = counts.get('H', 0) + a.GetTotalNumHs()
    return counts


def _text(counts):
    order = [e for e in ('C', 'H') if counts.get(e)] + sorted(e for e in counts if e not in ('C', 'H') and counts[e])
    return ''.join(f'{e}{counts[e]}' for e in order)


def _parse(text):
    import re
    return {e: int(n) for e, n in re.findall(r'([A-Z][a-z]?)(\d+)', text)}


def core_counts(mol, cut, bonds):
    """The structural aglycone: the kept atoms plus one H per cut bond."""
    keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in cut]
    counts = _counts_of(mol, keep)
    counts['H'] = counts.get('H', 0) + bonds
    return counts


def _residue_total(substituents, hydroxycinnamoyl):
    total = {}
    for name, n in substituents.items():
        if name == 'hydroxycinnamoyl':
            continue
        for e, c in _parse(RESIDUES[name]).items():
            total[e] = total.get(e, 0) + n * c
    for unit in hydroxycinnamoyl:
        for e, c in _parse(unit).items():
            total[e] = total.get(e, 0) + c
        total['H'] = total.get('H', 0) - 1
    return total


def core_of(formula, substituents, hydroxycinnamoyl, aglycone):
    """The core formula text: the structure's formula minus its units' residues, so the plan arithmetic holds by
    construction. None (no core in the span) when a count goes negative or the structural aglycone disagrees, i.e. a
    unit is not one clean residue bound at one point (a sugar bound at two points, a bridging phosphate, an ionised
    sulfate)."""
    want, total = _parse(formula), _residue_total(substituents, hydroxycinnamoyl)
    core = {e: want.get(e, 0) - total.get(e, 0) for e in set(want) | set(total)}
    if any(v < 0 for v in core.values()):
        return None
    if {e: v for e, v in aglycone.items() if v} != {e: v for e, v in core.items() if v}:
        return None
    return _text(core)


@lru_cache(maxsize=1)
def _codes():
    data = np.load(CODES_PATH)
    return data['level1'].astype(np.float64), data['level2'].astype(np.float64), data['level2_size'].astype(np.int64)


def codes_sha256(path=None):
    return hashlib.sha256(Path(path or CODES_PATH).read_bytes()).hexdigest()


def scaffold_bits(mol):
    """2,048-bit Morgan (radius 2) fingerprint of the Murcko scaffold as float64, or None for an acyclic structure."""
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    if mol.GetRingInfo().NumRings() == 0:
        return None
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    if scaf is None or scaf.GetNumAtoms() == 0:
        return None
    fp = _morgan().GetFingerprint(scaf)
    arr = np.zeros(2048, np.float64)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


@lru_cache(maxsize=1)
def _morgan():
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def assign(bits, level1, level2, level2_size):
    """(code1, code2) of fingerprint rows `bits` [n, 2048] by nearest centroid (squared Euclidean, first on ties)."""
    bits = np.atleast_2d(np.asarray(bits, np.float64))
    d1 = (bits ** 2).sum(1)[:, None] - 2 * bits @ level1.T + (level1 ** 2).sum(1)[None]
    c1 = np.argmin(d1, 1)
    c2 = np.empty(len(bits), np.int64)
    for i, k in enumerate(c1):
        cent = level2[k, :level2_size[k]]
        c2[i] = int(np.argmin(((cent - bits[i]) ** 2).sum(1)))
    return c1, c2


def plan_of(smiles):
    """The plan of a structure as a dict, or None when it does not parse."""
    mol, text = canonical(smiles)
    if mol is None:
        return None
    counts, cut, bonds, hca = substituents(mol)
    subs, units, formula = {k: v for k, v in counts.items() if v}, [_text(_counts_of(mol, u)) for u in hca], _text(_counts_of(mol))
    bits = scaffold_bits(mol)
    if bits is None:
        code1, code2 = None, None
    else:
        c1, c2 = assign(bits, *_codes())
        code1, code2 = int(c1[0]), int(c2[0])
    return dict(smiles=text, np_class=np_class(mol), substituents=subs, core=core_of(formula, subs, units, core_counts(mol, cut, bonds)),
                formula=formula, code1=code1, code2=code2, hydroxycinnamoyl=units)


def _formula_tokens(counts_text):
    out = []
    for e, n in _parse(counts_text).items():
        if n >= sl.WHOLE:
            return None
        out += [sl.BYTE0 + ord(c) - 32 for c in e] + [sl.WHOLE0 + n]
    return out


def tokens_of(plan):
    """The plan span of a plan dict (see the module text)."""
    out = [PLAN, CLASS0 + CLASSES.index(plan['np_class'])]
    for i, name in enumerate(SUBSTITUENTS):
        n = plan['substituents'].get(name, 0)
        if n:
            out += [SUB0 + i, sl.WHOLE0 + min(n, sl.WHOLE - 1)]
    core = _formula_tokens(plan['core']) if plan['core'] else []
    if core is None:
        return None
    out += core
    out += [CODE1_ACYCLIC, CODE2_ACYCLIC] if plan['code1'] is None else [CODE10 + plan['code1'], CODE20 + plan['code2']]
    return out


def tokens_for(smiles):
    """The whole plan span of a structure (list of token ids), or None when it does not parse. Goes right before the
    formula head's '|' in a row; contains no '|' and no EOS."""
    plan = plan_of(smiles)
    return tokens_of(plan) if plan is not None else None


def verify(plan):
    """The plan's formula arithmetic: core + sum of unit residues equals the structure's formula, and no count is
    negative. Hydroxycinnamoyl units use their actual atoms (their residue varies). A plan without a core claims none."""
    if plan['core'] is None:
        return True
    total = _residue_total(plan['substituents'], plan.get('hydroxycinnamoyl', []))
    core = _parse(plan['core'])
    for e, c in core.items():
        total[e] = total.get(e, 0) + c
    want = _parse(plan['formula'])
    if any(v < 0 for v in core.values()):
        return False
    return {e: v for e, v in total.items() if v} == {e: v for e, v in want.items() if v}


def strip(tokens):
    """Structure tokens without their plan span (everything from PLAN up to, not including, the next '|')."""
    tokens = list(tokens)
    if PLAN not in tokens:
        return tokens
    i = tokens.index(PLAN)
    j = tokens.index(BAR, i)
    return tokens[:i] + tokens[j:]


def describe_vocabulary():
    names = {PLAN: 'PLAN'}
    names.update({CLASS0 + i: f'CLASS_{c}' for i, c in enumerate(CLASSES)})
    names.update({SUB0 + i: f'SUB_{s}' for i, s in enumerate(SUBSTITUENTS)})
    names.update({CODE10 + i: f'CODE1_{i}' for i in range(LEVEL1)})
    names[CODE1_ACYCLIC] = 'CODE1_ACYCLIC'
    names.update({CODE20 + i: f'CODE2_{i}' for i in range(LEVEL2)})
    names[CODE2_ACYCLIC] = 'CODE2_ACYCLIC'
    return dict(base=sl.VOCAB, vocab=VOCAB, tokens={v: k for k, v in names.items()})
