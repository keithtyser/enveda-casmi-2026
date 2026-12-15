"""Fragment spelling (S266): a SMILES written as its ring systems and the pieces between them, each piece contiguous.

The molecule (read from its canonical text without stereochemistry, so the spelling is a function of the molecule) is
cut at every acyclic single bond that joins two ring systems, or joins a ring system to an acyclic piece of at least two
heavy atoms. Rings and fused, spiro or bridged ring systems are never cut; one-atom substituents (methyl, hydroxy, halogen,
amino) stay on their ring; chains between two cuts stay whole. Each piece is written as RDKit's canonical text of that
piece with its attachment points, pieces are joined by '.', and each cut bond is written as one ring-closure number on
both of its atoms (with '-' when both atoms are aromatic, so the bond reads back as single). The text is ordinary SMILES:
it parses to the same molecule, connected.

Order: pieces by ring atoms, then heavy atoms (both descending), then text; attachment numbers start above the largest
ring-closure number used inside any piece and are given in order of first appearance, so no number is open twice. A
molecule with no such bond is its canonical text. Why these cuts and not BRICS: the target is the assembly of ring
systems (the far answers' ring systems are in training, the model fails to put them together), so each ring system is
one contiguous unit in every molecule that holds it; BRICS cuts by retrosynthetic rules that also split chains and leave
many ring-to-chain bonds whole.

Information: none lost beyond what the canonical text already drops (stereochemistry, isotope labels). Identity rule as
casmi.rooted_smiles: a spelling is accepted only when it reads back to the same canonical SMILES.
"""
import re

_TOKEN = re.compile(r'(\[[^\]]+\]|Br|Cl|B|C|N|O|S|P|F|I|b|c|n|o|s|p|\*|%[0-9]{2}|[0-9]|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\$)')
_ATOM = re.compile(r'^(\[[^\]]+\]|Br|Cl|B|C|N|O|S|P|F|I|b|c|n|o|s|p|\*)$')
_RING = re.compile(r'^(%[0-9]{2}|[0-9])$')
_BOND = frozenset('-=#:~/\\$')


def _canonical(mol):
    from rdkit import Chem
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def ring_systems(mol):
    """atom index -> ring system number (rings sharing an atom are one system)."""
    systems = []
    for ring in mol.GetRingInfo().AtomRings():
        joined = set(ring)
        for s in [s for s in systems if s & joined]:
            joined |= s
            systems.remove(s)
        systems.append(joined)
    return {a: k for k, s in enumerate(systems) for a in s}


def _side(mol, start, avoid, need):
    """Heavy atoms reachable from `start` without stepping onto `avoid`, counted up to `need`."""
    seen, stack = {start, avoid}, [start]
    count = 0
    while stack:
        i = stack.pop()
        count += mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        if count >= need:
            return count
        for n in mol.GetAtomWithIdx(i).GetNeighbors():
            j = n.GetIdx()
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return count


def cut_bonds(mol):
    """Indices of the bonds the fragment spelling cuts (see the module text)."""
    from rdkit import Chem
    system = ring_systems(mol)
    out = []
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a in system and c in system:
            out.append(b.GetIdx())
        elif (a in system) != (c in system):
            chain = c if a in system else a
            if _side(mol, chain, a if chain == c else c, 2) >= 2:
                out.append(b.GetIdx())
    return out


def _tokens(text):
    tokens = _TOKEN.findall(text)
    return tokens if ''.join(tokens) == text else None


def _order(piece):
    return [int(x) for x in piece.GetProp('_smilesAtomOutputOrder').strip('[]').split(',') if x.strip()]


def _piece(piece, dummies, cut_of):
    """[tokens] of one piece (its own molecule; `dummies` and `cut_of` in its atom numbering): its canonical text with
    every dummy removed and a ('cut', k, bond) placeholder written right after the atom it hung from, or None."""
    from rdkit import Chem
    frag = piece
    text = Chem.MolToSmiles(piece, isomericSmiles=False, canonical=True)
    order = _order(piece)
    if order and order[0] in dummies:
        root = piece.GetAtomWithIdx(order[0]).GetNeighbors()[0].GetIdx()
        text = Chem.MolToSmiles(piece, isomericSmiles=False, canonical=True, rootedAtAtom=root)
        order = _order(piece)
    tokens = _tokens(text)
    if tokens is None:
        return None
    where, k = {}, 0
    for i, t in enumerate(tokens):
        if _ATOM.match(t):
            where[i] = order[k]
            k += 1
    if k != len(order):
        return None
    at = {atom: i for i, atom in where.items()}
    labels = {}                                                  # token index of the atom a dummy hung from -> [placeholders]
    drop = set()
    for i, atom in where.items():
        if atom not in dummies:
            continue
        neighbour = frag.GetAtomWithIdx(atom).GetNeighbors()[0].GetIdx()
        j = i - 1
        lo = j if j >= 0 and tokens[j] in _BOND else i
        if lo - 1 >= 0 and tokens[lo - 1] == '(' and i + 1 < len(tokens) and tokens[i + 1] == ')':
            drop.update(range(lo - 1, i + 2))
        else:
            drop.update(range(lo, i + 1))
        labels.setdefault(at[neighbour], []).append(cut_of[atom])
    out = []
    for i, t in enumerate(tokens):
        if i in drop:
            continue
        out.append(t)
        if i in labels:
            following = i + 1                                    # ring bonds already written on this atom come first
            while following < len(tokens) and following not in drop and (_RING.match(tokens[following]) or (tokens[following] in _BOND and following + 1 < len(tokens) and _RING.match(tokens[following + 1]))):
                out.append(tokens[following])
                drop.add(following)
                following += 1
            out += [('cut',) + c for c in labels[i]]
    return out


def safe(smiles):
    """The fragment spelling of a SMILES, or None when the text does not parse, the spelling needs a ring-closure number
    above 99, or it does not read back to the same molecule."""
    return spell(smiles)[0]


def spell(smiles):
    """(fragment spelling or None, '' or the reason it is None: 'no parse', 'number above 99', 'piece text', 'reads back
    otherwise', 'error: ...')."""
    try:
        return _spell(smiles)
    except (RuntimeError, ValueError, IndexError, KeyError) as e:
        return None, f'error: {type(e).__name__}'


def _spell(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms():
        return None, 'no parse'
    own = _canonical(mol)
    mol = Chem.MolFromSmiles(own)
    if mol is None:
        return None, 'no parse'
    bonds = cut_bonds(mol)
    if not bonds:
        return own, ''
    aromatic = {}
    for k, b in enumerate(bonds):
        bond = mol.GetBondWithIdx(b)
        aromatic[k] = bond.GetBeginAtom().GetIsAromatic() and bond.GetEndAtom().GetIsAromatic()
    frag = Chem.FragmentOnBonds(mol, bonds, addDummies=True, dummyLabels=[(k + 1, k + 1) for k in range(len(bonds))])
    cut_of, dummies = {}, set()
    for atom in frag.GetAtoms():
        if atom.GetAtomicNum() == 0:
            k = atom.GetIsotope() - 1
            cut_of[atom.GetIdx()] = (k, '-' if aromatic[k] else '')
            dummies.add(atom.GetIdx())
            atom.SetIsotope(0)
    pieces, mapping = [], []
    for piece, atoms in zip(Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=mapping), mapping):
        local = {i for i, a in enumerate(atoms) if a in dummies}
        tokens = _piece(piece, local, {i: cut_of[a] for i, a in enumerate(atoms) if a in dummies})
        if tokens is None:
            return None, 'piece text'
        rings = sum(mol.GetAtomWithIdx(a).IsInRing() for a in atoms if a not in dummies)
        heavy = sum(1 for a in atoms if a not in dummies)
        plain = ''.join(t if isinstance(t, str) else '*' for t in tokens)
        pieces.append((-rings, -heavy, plain, tokens))
    pieces.sort(key=lambda p: p[:3])
    used = [int(t.lstrip('%')) for p in pieces for t in p[3] if isinstance(t, str) and _RING.match(t)]
    number, given = (max(used) + 1 if used else 1), {}
    parts = []
    for _, _, _, tokens in pieces:
        text = []
        for t in tokens:
            if isinstance(t, str):
                text.append(t)
                continue
            _, k, bond = t
            if k not in given:
                given[k] = number
                number += 1
            n = given[k]
            if n > 99:
                return None, 'number above 99'
            text.append(bond + (str(n) if n < 10 else f'%{n}'))
        parts.append(''.join(text))
    out = '.'.join(parts)
    back = Chem.MolFromSmiles(out)
    if back is None or _canonical(back) != own or len(Chem.GetMolFrags(back)) != len(Chem.GetMolFrags(mol)):
        return None, 'reads back otherwise'
    return out, ''


def pieces(text):
    """The pieces of a fragment spelling (the text split at '.')."""
    return text.split('.') if text else []
