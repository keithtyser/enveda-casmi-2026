"""A molecule written as an S-expression of its block tree (owner, 2026-11-12: "instead of smiles, should we consider
representing the molecules in a (lisp) structure that mirrors the trees and molecules themselves?"; S218).

Cut every single bond outside rings. What remains are blocks: ring systems (with what multiple bonds hold onto them),
groups held by multiple bonds, single atoms. The blocks form a tree. The text is

    node  := '(' [mass ' '] block { ['@' k] node } ')'
    block := the block's own SMILES, written from the atom that joins it to its parent, with its inner branches in
             '{' '}' and, when it has several atoms, a '*' after every atom that carries a child

Every '(' ... ')' is one pendant part of the molecule: what leaves if the bond above it breaks. `k` says which starred
atom a child hangs on (1 for the first star); it is left out when the block has one star. `mass` is the part's
monoisotopic mass in whole millidaltons, hydrogens as they sit in the molecule and nothing added at the cut, so a
node's mass is its block plus its children.

Order (root): 'heaviest' starts at the heaviest block and lists the parts under every node heaviest first (owner: "base
the tree at its heaviest part", "the 2nd highest ... in relation to the first"): the first block outweighs every later
one and sibling parts never grow. 'spine' is the same start with, at every node on the way to the second heaviest
block, the part that leads there first (owner: "we take that path"). 'balanced' starts at the block that splits the
mass most evenly: no part hanging off it holds more than half the molecule (owner: "it commits to the part that splits
the most"; the mass-weighted centre of the tree), parts in falling mass. 'branching' starts at the block with the most
parts attached. 'centre' starts at the block of the centre atom and lists parts by where they hang.

The leading mass of a text is the whole molecule's; a block's own mass is its node's minus its children's. Part masses
fall from parent to child under every root; what 'heaviest' adds is that no later block outweighs the first.

    4-phenylbutylamine   NCCCCc1ccccc1   ->   (c1ccc*cc1(C(C(C(C(N))))))
    with masses                               (149120 c1ccc*cc1(72081 C(58066 C(44050 C(30034 C(16019 N))))))
                                              72081 is what leaves with the side chain; 30034 is CH2NH2
    o-xylene, m-xylene                        (c1ccc*c*c1@1(C)@2(C))   (c1cc*cc*c1@1(C)@2(C))

`to_smiles` compiles the text back into one SMILES string (each child becomes a branch on its atom, ring-closure numbers
renumbered so no two blocks share one); RDKit then reads it as usual.
"""
import re

HYDROGEN = 1.00782503207
ROOTS = ('heaviest', 'spine', 'balanced', 'branching', 'centre')
_ATOM = r'\[[^\]]*\]|Cl|Br|[BCNOPSFI]|[bcnops]'
_TOKEN = re.compile(rf'({_ATOM})|(%\d\d|\d)|([-=#:/\\~])|([(){{}}])|(\*)')


def _prepared(smiles):
    """The molecule without stereo, atoms renumbered by canonical rank; None when unreadable or in several pieces."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        return None
    Chem.RemoveStereochemistry(mol)
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    return Chem.RenumberAtoms(mol, sorted(range(mol.GetNumAtoms()), key=lambda a: rank[a]))


def tree_text(smiles, *, masses=False, root='heaviest'):
    """The S-expression of a structure, or None when it cannot be written (unreadable, or more than one component)."""
    from rdkit import Chem
    if root not in ROOTS:
        raise ValueError(f'root is one of {ROOTS}')
    mol = _prepared(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    table = Chem.GetPeriodicTable()
    group = list(range(n))

    def find(a):
        while group[a] != a:
            group[a] = group[group[a]]
            a = group[a]
        return a
    links = {}                                                    # atom -> atoms across a cut bond
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bond.GetBondType() == Chem.BondType.SINGLE and not bond.IsInRing() and not bond.GetIsAromatic():
            links.setdefault(a, []).append(b); links.setdefault(b, []).append(a)
        else:
            group[find(a)] = find(b)
    members = {}
    for a in range(n):
        members.setdefault(find(a), []).append(a)
    weight = [table.GetMostCommonIsotopeMass(atom.GetAtomicNum()) + HYDROGEN * atom.GetTotalNumHs() for atom in mol.GetAtoms()]
    block_mass = {r: round(sum(weight[a] for a in atoms), 6) for r, atoms in members.items()}
    toward = set()                                                # blocks on the way from the first block to the second heaviest
    if root == 'centre':
        d = Chem.GetDistanceMatrix(mol) if n > 1 else [[0.]]
        start = min(range(n), key=lambda a: (sum(d[a]), max(d[a]), a))
    else:
        degree = {r: sum(len(links.get(a, [])) for a in atoms) for r, atoms in members.items()}
        key = (lambda r: (-degree[r], -block_mass[r], members[r][0])) if root == 'branching' else (lambda r: (-block_mass[r], members[r][0]))
        if root == 'balanced':                                    # the block whose largest hanging part is smallest
            any_root = next(iter(members))
            parent, order = {any_root: None}, [any_root]
            for r in order:
                for a in members[r]:
                    for b in links.get(a, []):
                        if find(b) not in parent:
                            parent[find(b)] = r; order.append(find(b))
            below = dict(block_mass)
            for r in reversed(order):
                if parent[r] is not None:
                    below[parent[r]] += below[r]
            total = below[any_root]
            largest = {r: max([total - below[r]] + [below[c] for c in order if parent[c] == r]) for r in order}
            key = lambda r: (round(largest[r], 6), -block_mass[r], members[r][0])
        first = min(members, key=key)
        start = members[first][0]                                 # the block's lowest canonical atom
        if root == 'spine' and len(members) > 1:
            second = min((r for r in members if r != first), key=lambda r: (-block_mass[r], members[r][0]))
            came, queue = {first: None}, [first]
            for r in queue:
                for a in members[r]:
                    for b in links.get(a, []):
                        if find(b) not in came:
                            came[find(b)] = r; queue.append(find(b))
            while second is not None:
                toward.add(second); second = came[second]

    def write(entry, parent):
        """(text, mass) of the part entered at `entry`, coming from atom `parent` (None at the root)."""
        atoms = members[find(entry)]
        inside = set(atoms)
        bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in inside and b.GetEndAtomIdx() in inside]
        text = Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, bondsToUse=bonds, rootedAtAtom=entry, canonical=False, isomericSmiles=False)
        order = [a for a in mol.GetPropsAsDict(includePrivate=True, includeComputed=True)['_smilesAtomOutputOrder'] if a in inside] if len(atoms) > 1 else atoms
        carriers = [a for a in order if any(b != parent for b in links.get(a, []))]
        star = {a: k for k, a in enumerate(carriers, 1)} if len(atoms) > 1 else {}      # a single atom needs no mark
        mass, children = block_mass[find(entry)], []
        for a in carriers:
            for b in sorted(links[a]):
                if b != parent:
                    child, below = write(b, a)
                    mass += below
                    children.append((0 if find(b) in toward else 1, -round(below, 6) if root != 'centre' else 0., star.get(a, 1), b,
                                     (f'@{star[a]}' if len(star) > 1 else '') + child))
        children.sort(key=lambda c: c[:4])
        tokens, seen, written = [], 0, []
        for m in _TOKEN.finditer(text):
            atom, _, _, paren, _ = m.groups()
            if atom:
                written.append(atom + ('*' if order[seen] in star else '')); seen += 1
            else:
                written.append({'(': '{', ')': '}'}.get(paren, m.group(0)) if paren else m.group(0))
        if seen != len(order) or ''.join(m.group(0) for m in _TOKEN.finditer(text)) != text:
            raise ValueError(f'block not understood: {text!r}')
        return f"({'%d ' % round(mass * 1000) if masses else ''}{''.join(written)}{''.join(c[4] for c in children)})", mass
    try:
        return write(start, None)[0]
    except (KeyError, RuntimeError, ValueError):
        return None


def parse(text):
    """The text as nested (block, mass in millidaltons or None, [(k, child), ...]); ValueError when it is not well formed."""
    at = 0

    def node():
        nonlocal at
        if at >= len(text) or text[at] != '(':
            raise ValueError('a node starts with (')
        at += 1
        mass = None
        m = re.match(r'(\d+) ', text[at:])
        if m:
            mass, at = int(m[1]), at + len(m[0])
        start = at
        while at < len(text) and text[at] not in '()@':
            at = text.find(']', at) + 1 if text[at] == '[' else at + 1
            if at == 0:
                raise ValueError('unclosed [')
        block = text[start:at]
        if not block:
            raise ValueError('empty block')
        children = []
        while at < len(text) and text[at] != ')':
            k = 1
            if text[at] == '@':
                m = re.match(r'@(\d+)\(', text[at:])
                if not m:
                    raise ValueError('@ needs a number and a node')
                k, at = int(m[1]), at + len(m[0]) - 1
            children.append((k, node()))
        if at >= len(text):
            raise ValueError('unclosed node')
        at += 1
        return block, mass, children
    out = node()
    if at != len(text):
        raise ValueError('text after the root node')
    return out


def check(text, *, root='heaviest'):
    """The canonical SMILES the text stands for. ValueError unless the text is exactly what `tree_text` writes for that
    structure under `root`: well formed, a valid molecule, cut where the writer cuts, in the writer's order, and with
    every written mass equal to its part's (masses are checked when the text carries them). A text that only compiles is
    not enough: '(CC)' compiles to ethane and '(1 C(999999 N))' to methylamine, and neither is what the writer writes."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(to_smiles(text))
    if mol is None:
        raise ValueError('the text does not compile to a molecule')
    smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
    if tree_text(smiles, masses=parse(text)[1] is not None, root=root) != text:
        raise ValueError('not the text of that structure under this root')
    return smiles


def to_smiles(text):
    """One SMILES string for the text (not canonical); ValueError when the text is not well formed."""
    counter = [0]

    def label():
        counter[0] += 1
        if counter[0] > 99:
            raise ValueError('more than 99 ring closures')
        return str(counter[0]) if counter[0] < 10 else f'%{counter[0]}'

    def compile_node(node):
        block, _, children = node
        tokens, names, stars, last = [], {}, [], None
        for m in _TOKEN.finditer(block):
            atom, ring, bond, paren, star = m.groups()
            if atom:
                last = len(tokens); tokens.append(atom)
            elif ring:
                if ring in names:
                    tokens.append(names.pop(ring))
                else:
                    names[ring] = label(); tokens.append(names[ring])
            elif star:
                if last is None or (stars and stars[-1] == last):
                    raise ValueError('a star follows an atom')
                stars.append(last)
            else:
                tokens.append(bond or {'{': '(', '}': ')'}.get(paren, paren))
        if ''.join(m.group(0) for m in _TOKEN.finditer(block)) != block or last is None or names or '(' in block or ')' in block:
            raise ValueError(f'block is not understood: {block!r}')
        if children and not stars:
            if sum(1 for m in _TOKEN.finditer(block) if m.group(1)) != 1:
                raise ValueError('children need a starred atom')
            stars = [last]                                        # a single atom carries its children unmarked
        inserts = {}
        for k, child in children:
            if not 1 <= k <= len(stars):
                raise ValueError('no such starred atom')
            at = stars[k - 1] + 1                                 # after the atom and its ring closures (each may carry a bond symbol)
            while at < len(tokens) and (tokens[at][0].isdigit() or tokens[at][0] == '%' or
                                        (tokens[at] in '-=#:/\\~' and at + 1 < len(tokens) and (tokens[at + 1][0].isdigit() or tokens[at + 1][0] == '%'))):
                at += 1
            inserts.setdefault(at, []).append('(-' + compile_node(child) + ')')
        out = []
        for at, token in enumerate(tokens):
            out += inserts.get(at, []); out.append(token)
        return ''.join(out + inserts.get(len(tokens), []))
    return compile_node(parse(text))
