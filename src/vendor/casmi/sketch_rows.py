"""Sketch first: the molecule's longest path as a row of summarised boxes, written before its SMILES (S235).

The owner's picture of a tree (2026-11-12): one path, and at every vertex of the path a box that summarises what hangs
there. Astra's audit (2026-11-13) found that this had only been given to the model as an exercise computed from a
supplied SMILES; here the model has to commit to the path picture of a structure before it writes the atoms. A sketch
row is a spectrum-first row whose answer is

    ... PK <peaks> S K T SEP <mass> <formula> | <sketch> | <SMILES> EOS

The sketch of a structure text (atoms in the order of its SMILES):
  path    from one to the other of the two atoms farthest apart (bonds between them; among equal pairs the one
          earliest in the text, lower atom first);
  boxes   the path's breakable bonds (single, outside rings: casmi.cut_exercise.breakable) are cut; a box is a stretch
          of the path with everything that hangs off it, written as its formula with the hydrogens its atoms carry.
          Breakable bonds are bridges, so the boxes do not depend on which shortest path is taken and their formulas
          add up to the molecule's;
  ports   a box of more than one heavy atom is followed by '@' and the elements of its atoms that hold the path's
          bonds (entering, then leaving), unless all of them are carbon;
  runs    equal neighbouring boxes are written once with 'x' and their number.

    4-phenylbutylamine   C10H15N1|NCCCCc1ccccc1    H2N1-C1H2x4-C6H5
    isobutylbenzene      C10H14|CC(C)Cc1ccccc1     C1H3-C2H4-C1H2-C6H5       (the second box carries the other methyl)
    N-phenylpiperidine   C11H15N1|c1ccc(N2CCCCC2)cc1   C6H5-C5H10N1@N

Every count is one whole-number token, the tokens the formula head and the peaks use. The sketch is a function of the
structure: it adds no information to a row, only an order of commitment, and many structures share a sketch. Two atoms
equally far apart in a symmetric molecule give the same sketch or its mirror; the text order decides, so the sketch of
a written SMILES is read in that SMILES's own atom order.

Sketch only (S242): the same row with the marker SKO and the answer cut after the sketch,

    ... PK <peaks> S K O SEP <mass> <formula> | <sketch> EOS

The sketch as an exercise next to the ordinary rows: the model is asked for the path picture of the structure behind
a spectrum and never for a structure after it, so reading stays the ordinary formula|SMILES. The row does not
determine the structure (many structures share a sketch); it determines the formula, the path's length in boxes,
each box's formula and the elements at its ports.
"""
import re

import numpy as np

from casmi import cut_exercise, joint_rows
from casmi import spectrum_likelihood as sl

MARKER = 'SKT'
MARKER_ONLY = 'SKO'
_MARK = [sl.BYTE0 + ord(c) - 32 for c in MARKER]
_MARK_ONLY = [sl.BYTE0 + ord(c) - 32 for c in MARKER_ONLY]
_COUNT = re.compile(r'([A-Z][a-z]?|x)(\d+)')


def path_ends(mol):
    """The two atoms farthest apart, the pair earliest in the text among equals, lower index first."""
    from rdkit import Chem
    far = np.triu(Chem.GetDistanceMatrix(mol))
    return divmod(int(np.argmax(far)), mol.GetNumAtoms())


def boxes(mol):
    """[(atom indices, entering path atom or None, leaving path atom or None)] along the path between `path_ends`."""
    from rdkit import Chem
    first, last = path_ends(mol)
    path = [first] if first == last else list(Chem.GetShortestPath(mol, first, last))
    bridges = set(cut_exercise.breakable(mol))
    cuts = [(a, b) for a, b in zip(path, path[1:]) if tuple(sorted((a, b))) in bridges]
    cut, seen, out = {tuple(sorted(c)) for c in cuts}, set(), []
    for k, start in enumerate([first] + [b for _, b in cuts]):
        part, queue = [], [start]
        seen.add(start)
        while queue:
            at = queue.pop()
            part.append(at)
            for other in mol.GetAtomWithIdx(at).GetNeighbors():
                j = other.GetIdx()
                if j not in seen and tuple(sorted((at, j))) not in cut:
                    seen.add(j); queue.append(j)
        out.append((part, start if k else None, cuts[k][0] if k < len(cuts) else None))
    return out


def sketch(text):
    """The sketch of a structure text 'formula|SMILES' (or of a SMILES), or None when it does not parse to one molecule."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(text.rsplit('|', 1)[-1])
    if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        return None
    written = []
    for atoms, enter, leave in boxes(mol):
        box = sl.formula_head(mol, atoms)
        ports = [mol.GetAtomWithIdx(a).GetSymbol() for a in (enter, leave) if a is not None]
        if len(atoms) > 1 and any(p != 'C' for p in ports):
            box += '@' + ''.join(ports)
        if written and written[-1][0] == box:
            written[-1][1] += 1
        else:
            written.append([box, 1])
    return '-'.join(box if count == 1 else f'{box}x{count}' for box, count in written)


def sketch_text(text):
    """'formula|sketch|SMILES' of 'formula|SMILES', or None."""
    head, bar, smiles = text.rpartition('|')
    made = sketch(smiles) if bar and '|' not in head else None
    return f'{head}|{made}|{smiles}' if made else None


def consistent(text):
    """True when a written 'formula|sketch|SMILES' carries the sketch of its own SMILES."""
    parts = text.split('|')
    return len(parts) == 3 and sketch(parts[2]) == parts[1]


def only_tokens_of(text):
    """Tokens of 'formula|sketch' with nothing after the sketch: the formula head as
    casmi.spectrum_likelihood.structure_tokens writes it, every count of the sketch as one whole-number token, the
    rest characters. None when it cannot be written. `sl.text_of` gives the text back."""
    parts = text.split('|')
    if len(parts) != 2:
        return None
    out = sl.structure_tokens(parts[0] + '|')
    if out is None or not parts[1] or any(ord(c) < 32 or ord(c) > 126 for c in parts[1]):
        return None
    at = 0
    for m in _COUNT.finditer(parts[1]):
        if int(m[2]) >= sl.WHOLE:
            return None
        out += [sl.BYTE0 + ord(c) - 32 for c in parts[1][at:m.start()] + m[1]] + [sl.WHOLE0 + int(m[2])]
        at = m.end()
    return out + [sl.BYTE0 + ord(c) - 32 for c in parts[1][at:]]


def tokens_of(text):
    """Tokens of 'formula|sketch|SMILES': those of 'formula|sketch' (`only_tokens_of`), a bar, the SMILES as
    casmi.spectrum_likelihood.structure_tokens writes it. None when it cannot be written. `sl.text_of` gives the text
    back."""
    parts = text.split('|')
    if len(parts) != 3:
        return None
    head, smiles = only_tokens_of(parts[0] + '|' + parts[1]), sl.structure_tokens(parts[2])
    if head is None or smiles is None:
        return None
    return head + [sl.BYTE0 + ord('|') - 32] + smiles


def sketch_row(tokens, start, *, context=654):
    """(tokens, start) of the marked row with the sketch between formula and SMILES, or None (the structure does not
    parse, or the answer is too long for the structure limit or the context: no peak is dropped to make room)."""
    head, peaks, tail = joint_rows.split(tokens, start)
    text = sl.text_of([int(t) for t in tokens[start:-1]])
    other = sketch_text(text) if text else None
    written = tokens_of(other) if other else None
    if not written or len(written) > sl.MAX_STRUCTURE:
        return None
    out = list(head) + peaks.reshape(-1).tolist() + _MARK + [int(t) for t in tail[:3]] + written + [sl.EOS]
    if len(out) > context:
        return None
    return np.asarray(out, np.asarray(tokens).dtype), len(head) + peaks.size + len(_MARK) + 3


def sketch_only_row(tokens, start, *, context=654):
    """(tokens, start) of the row marked SKO whose answer is the formula and the sketch and nothing after (S242), or
    None (the structure does not parse or cannot be written, or the row is too long for the context: no peak is
    dropped to make room)."""
    head, peaks, tail = joint_rows.split(tokens, start)
    text = sl.text_of([int(t) for t in tokens[start:-1]])
    other = sketch_text(text) if text else None
    written = only_tokens_of(other.rsplit('|', 1)[0]) if other else None
    if not written or len(written) > sl.MAX_STRUCTURE:
        return None
    out = list(head) + peaks.reshape(-1).tolist() + _MARK_ONLY + [int(t) for t in tail[:3]] + written + [sl.EOS]
    if len(out) > context:
        return None
    return np.asarray(out, np.asarray(tokens).dtype), len(head) + peaks.size + len(_MARK_ONLY) + 3
