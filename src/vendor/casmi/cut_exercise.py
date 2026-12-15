"""Cut compositions: a structure exercise for the token model (owner's tree papers; layout from Astra, 2026-11-12; S228).

Given a structure and one or two of its breakable bonds, write the formulas of the parts the cuts leave. A breakable
bond is what casmi.tree_text cuts: a single bond outside rings, so every cut separates the molecule and k cuts leave
k + 1 parts. A part keeps the hydrogens its atoms have in the molecule and nothing is added at a cut: the parts'
formulas add up to the molecule's. A bond is named by the places of its two atoms in the structure's own text (the
first atom is 1), the lower first; parts are listed by their earliest atom.

    4-phenylbutylamine   C10H15N1|NCCCCc1ccccc1   cut 5-6          ->   C4H10N1|C6H5
                                                  cuts 1-2, 5-6    ->   H2N1|C4H8|C6H5

The row (existing vocabulary only; the layout of a structure-only row with the characters CUT after the peak):

    BOS SEP UNK UNK <precursor> [M+H]+ <unknown> <unknown> PK <precursor peak> C U T SEP <mass> <formula | structure>
        SEP <place> <place> [<place> <place>] SEP || <part formulas, '|' between them> EOS

Everything up to the last SEP is given; the part formulas and EOS are scored. A place and a count are one whole-number
token each. These are graph exercises: nothing here says a spectrum shows such a part.

Path boxes (S229; the owner's "one path and a summary per box"): two atoms are named instead of bonds, the breakable
bonds on the way from the first to the second are cut, and the parts are listed in the order the path meets them. A
box is a stretch of the path with everything that hangs off it. Same row with the characters PATH and two places.

    isobutylbenzene   C10H14|CC(C)Cc1ccccc1   path 1 5   ->   C1H3|C2H4|C1H2|C6H5      (the second box carries the other methyl)
"""
import numpy as np

from casmi import spectrum_likelihood as sl

PROTON = 1.007276466
MARKER = 'CUT'


def read(smiles):
    """(text 'formula|structure', molecule whose atom order is the order of the atoms in that text), or None."""
    from rdkit import Chem
    text = sl.structure_text(smiles, 'smiles:formula')
    if text is None:
        return None
    mol = Chem.MolFromSmiles(text.split('|', 1)[1])
    return (text, mol) if mol is not None and len(Chem.GetMolFrags(mol)) == 1 else None


def breakable(mol):
    """Single bonds outside rings as (lower atom index, higher atom index), in the order of the text."""
    from rdkit import Chem
    return sorted(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
                  if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing())


def parts(mol, cuts):
    """Formulas of the connected parts left when the bonds `cuts` (atom index pairs) are removed, by earliest atom."""
    cut = {tuple(sorted(c)) for c in cuts}
    seen, out = set(), []
    for first in range(mol.GetNumAtoms()):
        if first in seen:
            continue
        part, queue = [], [first]
        seen.add(first)
        while queue:
            at = queue.pop()
            part.append(at)
            for other in mol.GetAtomWithIdx(at).GetNeighbors():
                k = other.GetIdx()
                if k not in seen and tuple(sorted((at, k))) not in cut:
                    seen.add(k); queue.append(k)
        out.append(sl.formula_head(mol, part))
    return out


def exercises(smiles, rng, one=1, two=1):
    """Up to `one` one-cut and `two` two-cut exercises of a structure: [(text, cuts as places from 1, answer)]. A
    structure without a breakable bond has none; one with a single breakable bond has no two-cut exercise."""
    got = read(smiles)
    if got is None:
        return []
    text, mol = got
    bonds = breakable(mol)
    out = []
    for k in rng.permutation(len(bonds))[:one]:
        out.append((bonds[int(k)],))
    for _ in range(two if len(bonds) > 1 else 0):
        a, b = sorted(int(k) for k in rng.choice(len(bonds), 2, replace=False))
        out.append((bonds[a], bonds[b]))
    return [(text, tuple((i + 1, j + 1) for i, j in cuts), '|'.join(parts(mol, cuts))) for cuts in dict.fromkeys(out)]


def path_boxes(mol, first, last):
    """Formulas of the boxes on the way from atom `first` to atom `last` (atom indices): the breakable bonds of the
    path are cut and each part is named where the path passes it. Breakable bonds are bridges, so every path between
    the two atoms crosses the same ones in the same order. One box when no breakable bond lies between them."""
    from rdkit import Chem
    path = [first] if first == last else list(Chem.GetShortestPath(mol, first, last))
    bonds = set(breakable(mol))
    cuts = [tuple(sorted(pair)) for pair in zip(path, path[1:]) if tuple(sorted(pair)) in bonds]
    cut, out, seen = set(cuts), [], set()
    for start in [first] + [b if path.index(a) < path.index(b) else a for a, b in cuts]:      # the atom on the far side of each cut
        part, queue = [], [start]
        seen.add(start)
        while queue:
            at = queue.pop()
            part.append(at)
            for other in mol.GetAtomWithIdx(at).GetNeighbors():
                k = other.GetIdx()
                if k not in seen and tuple(sorted((at, k))) not in cut:
                    seen.add(k); queue.append(k)
        out.append(sl.formula_head(mol, part))
    return out


def path_exercises(smiles, rng, count=1, tries=8):
    """Up to `count` path exercises of a structure: [(text, ((first place, last place),), answer)], the lower place
    first. Pairs of atoms are drawn at random; a pair with no breakable bond between them is not an exercise."""
    got = read(smiles)
    if got is None or got[1].GetNumAtoms() < 2:
        return []
    text, mol = got
    out = {}
    for _ in range(count * tries):
        if len(out) >= count:
            break
        a, b = sorted(int(k) for k in rng.choice(mol.GetNumAtoms(), 2, replace=False))
        boxes = path_boxes(mol, a, b)
        if len(boxes) > 1:
            out.setdefault((a + 1, b + 1), '|'.join(boxes))
    return [(text, (pair,), answer) for pair, answer in out.items()]


def formula_tokens(answer):
    """Tokens of 'C4H10N1|C6H5': element letters as characters, every count one whole-number token, '|' between parts."""
    import re
    out = []
    for n, head in enumerate(answer.split('|')):
        if not re.fullmatch(r'(?:[A-Z][a-z]?\d+)+', head):
            return None
        if n:
            out.append(sl.BYTE0 + ord('|') - 32)
        for symbol, count in re.findall(r'([A-Z][a-z]?)(\d+)', head):
            if int(count) >= sl.WHOLE:
                return None
            out += [sl.BYTE0 + ord(c) - 32 for c in symbol] + [sl.WHOLE0 + int(count)]
    return out


def encode(text, cuts, answer, adduct, *, max_peaks=sl.MAX_PEAKS, marker=MARKER):
    """(tokens, start) of one exercise, start at the first scored token; None when it cannot be written. marker: CUT
    for bonds to cut, PATH for the two ends of a path."""
    written, target, mass = sl.structure_tokens(text), formula_tokens(answer), sl.neutral_mass_of(text)
    if not written or len(written) > sl.MAX_STRUCTURE or not target or not mass:
        return None
    places = [p for bond in cuts for p in bond]
    if max(places) >= sl.WHOLE:
        return None
    head = sl.prefix_tokens2(None, None, mass + PROTON, adduct, None, float('nan'))
    peak = sl.peak_tokens([mass + PROTON], [1.], max_peaks=max_peaks)
    if not peak:
        return None
    tokens = (head + peak + [sl.BYTE0 + ord(c) - 32 for c in marker] + [sl.SEP, *sl.milli_pair(mass)] + written
              + [sl.SEP] + [sl.WHOLE0 + p for p in places] + [sl.SEP] + target + [sl.EOS])
    if len(tokens) > sl.context_for2(max_peaks):
        return None
    return np.asarray(tokens, np.int16), len(tokens) - len(target) - 1
