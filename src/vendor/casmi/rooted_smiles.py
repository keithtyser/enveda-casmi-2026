"""Where a SMILES starts: root conventions, rooted spellings and spelling rows (S256 to S258).

The rows write RDKit's canonical SMILES without stereochemistry; which atom that text starts at is RDKit's choice and
says nothing chemical. A rooted spelling is the same molecule written from a stated atom, branches in RDKit's canonical
order: `Chem.MolToSmiles(mol, rootedAtAtom=root, isomericSmiles=False)`. A convention is a rule that names the root from
the graph alone, so the text is a function of the molecule and not of the atom order it was read in.

Identity rule (the writer's, tools/write_structures.py): two texts are the same molecule when their canonical SMILES
without stereochemistry are equal. A rooted spelling is another text of the same molecule; equal texts are never taken
as proof of anything but themselves, and two molecules never share a text (a SMILES parses to one graph).

Conventions (`root_atom`), each with the number of candidates its own criterion leaves before canonical rank breaks
the tie (candidates that are images of each other under a symmetry of the molecule count once: they give one text):

  canonical   RDKit's own start (no root given).
  heavy       an atom of the highest atomic number.
  heavyfar    among those, the one of largest eccentricity (farthest from the graph's centre).
  pathend     an end of a longest shortest path (eccentricity equal to the diameter); of highest atomic number.
  endgroup    a heteroatom of the largest ring-free end group (a component of non-ring atoms bonded to ring atoms
              through one bond; the whole molecule when it has no ring): highest atomic number, then farthest from
              the attachment. Falls back to the group's farthest atom when it holds no heteroatom, and to `heavy`
              when the molecule has no end group.
  random      an atom drawn from a seed (no convention).

Rows:
  rooted_row    S256: a spectrum-first row (a structure-only row is one) with its SMILES respelled under a
                convention and the convention's marker after the peaks. The formula is unchanged.
  root_spellings  S257: up to K distinct rooted spellings of a molecule, for a bank a loader draws from at every visit.
  spell_row     S258: a structure-only row turned into a spelling-to-spelling exercise (no spectrum), four kinds.
"""
import numpy as np

from casmi import spectrum_likelihood as sl

RULES = ('canonical', 'heavy', 'heavyfar', 'pathend', 'endgroup', 'random')
MARKERS = dict(heavy='HVY', heavyfar='HVF', pathend='PTE', endgroup='EGR', random='RND',      # RND: S232's marker, the same meaning
               safe='SAF')                                       # S266: not a root rule; the fragment spelling of casmi.safe_smiles
SAFE_TEXT = 'S266: fragment spelling, ring systems as contiguous pieces joined by ring-closure numbers (casmi.safe_smiles)'
KINDS = dict(canonical='SPC', convention='SPV', rooted='SPR', several='SPK')                  # S258
SEVERAL = 3
_BAR = sl.BYTE0 + ord('|') - 32
_SPACE = sl.BYTE0


def _chars(text):
    return [sl.BYTE0 + ord(c) - 32 for c in text]


def canonical(mol):
    from rdkit import Chem
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def same_molecule(a, b):
    """The identity rule: both texts parse and have the same canonical SMILES without stereochemistry."""
    from rdkit import Chem
    x, y = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    return x is not None and y is not None and canonical(x) == canonical(y)


def _graph(mol):
    from rdkit import Chem
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    classes = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    distance = Chem.GetDistanceMatrix(mol)
    distance = np.where(distance > 1e6, 0, distance)             # another fragment: not on any path
    return ranks, classes, distance


def _pick(candidates, ranks, classes):
    """(the candidate of lowest canonical rank, how many symmetry classes the candidates span)."""
    return min(candidates, key=lambda i: ranks[i]), len({classes[i] for i in candidates})


def end_groups(mol):
    """[(atoms of the group, the atom it hangs from or None)]: components of non-ring atoms bonded to ring atoms through
    exactly one bond; the whole molecule (None) when it has no ring atom."""
    ring = [a.IsInRing() for a in mol.GetAtoms()]
    if not any(ring):
        return [(list(range(mol.GetNumAtoms())), None)]
    seen, out = set(), []
    for a in range(mol.GetNumAtoms()):
        if ring[a] or a in seen:
            continue
        group, stack, joins = [], [a], []
        seen.add(a)
        while stack:
            i = stack.pop()
            group.append(i)
            for n in mol.GetAtomWithIdx(i).GetNeighbors():
                j = n.GetIdx()
                if ring[j]:
                    joins.append((i, j))
                elif j not in seen:
                    seen.add(j); stack.append(j)
        if len(joins) == 1:
            out.append((sorted(group), joins[0][0]))
    return out


def root_atom(mol, rule, seed=0):
    """(root atom index or None for RDKit's own start, candidates left by the rule's own criterion, fallback used or '')."""
    if rule == 'canonical':
        return None, 1, ''
    n = mol.GetNumAtoms()
    ranks, classes, distance = _graph(mol)
    number = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if rule == 'random':
        return int(np.random.default_rng([int(seed) & 0x7FFFFFFF, n, sum(number)]).integers(n)), len(set(classes)), ''
    eccentricity = distance.max(1)
    fallback = ''
    if rule == 'endgroup':
        groups = end_groups(mol)
        if not groups:
            rule, fallback = 'heavy', 'no end group'
        else:
            size = max(len(g) for g, _ in groups)
            largest = [(g, at) for g, at in groups if len(g) == size]
            best = []
            for group, at in largest:
                hetero = [i for i in group if number[i] not in (1, 6)]
                pool = hetero or group
                far = distance[at] if at is not None else eccentricity
                top = max((number[i] if hetero else 0, far[i]) for i in pool)
                best += [(top, i) for i in pool if (number[i] if hetero else 0, far[i]) == top]
            top = max(k for k, _ in best)
            return (*_pick([i for k, i in best if k == top], ranks, classes), '' if top[0] else 'no heteroatom in the group')
    heaviest = [i for i in range(n) if number[i] == max(number)]
    if rule == 'heavy':
        return (*_pick(heaviest, ranks, classes), fallback)
    if rule == 'heavyfar':
        far = max(eccentricity[i] for i in heaviest)
        return (*_pick([i for i in heaviest if eccentricity[i] == far], ranks, classes), fallback)
    if rule == 'pathend':
        ends = [i for i in range(n) if eccentricity[i] == eccentricity.max()]
        top = max(number[i] for i in ends)
        return (*_pick([i for i in ends if number[i] == top], ranks, classes), fallback)
    raise ValueError(f'rule is one of {RULES}')


def rooted_at(mol, root):
    from rdkit import Chem
    return canonical(mol) if root is None else Chem.MolToSmiles(mol, rootedAtAtom=int(root), isomericSmiles=False)


def rooted(smiles, rule, seed=0):
    """The molecule's text under a convention, or None when the text does not parse or the result does not read back to
    the same molecule. The molecule is read from its canonical text first, so the answer does not depend on the atom
    order of the text given. Rule 'safe': the fragment spelling (casmi.safe_smiles, S266)."""
    from rdkit import Chem
    if rule == 'safe':
        from casmi import safe_smiles
        return safe_smiles.safe(smiles)
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms():
        return None
    own = canonical(mol)
    mol = Chem.MolFromSmiles(own)
    if mol is None:
        return None
    text = rooted_at(mol, root_atom(mol, rule, seed)[0])
    back = Chem.MolFromSmiles(text)
    return text if back is not None and canonical(back) == own else None


def text_stats(smiles):
    """(characters, branches opened, ring-closure digits, deepest nesting) of a SMILES text."""
    depth = deepest = digits = 0
    inside = False
    for c in smiles:
        if c == '[':
            inside = True
        elif c == ']':
            inside = False
        elif not inside:
            if c == '(':
                depth += 1; deepest = max(deepest, depth)
            elif c == ')':
                depth -= 1
            elif c.isdigit():
                digits += 1
    return len(smiles), smiles.count('('), digits, deepest


def root_spellings(smiles, most, seed=0):
    """Up to `most` distinct texts of the molecule, each rooted at another atom (one per symmetry class, in an order
    drawn from `seed` and the canonical text, so a rebuilt bank is the same bank). Each reads back to the molecule. The
    canonical text is among them when its own start is drawn."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms():
        return []
    own = canonical(mol)
    mol = Chem.MolFromSmiles(own)
    if mol is None:
        return []
    classes = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    first = {}
    for i, c in enumerate(classes):
        first.setdefault(c, i)
    roots = [first[c] for c in sorted(first)]
    order = np.random.default_rng([int(seed) & 0x7FFFFFFF, len(own), sum(map(ord, own))]).permutation(len(roots))
    out = []
    for k in order:
        text = Chem.MolToSmiles(mol, rootedAtAtom=int(roots[k]), isomericSmiles=False)
        if text not in out:
            back = Chem.MolFromSmiles(text)
            if back is not None and canonical(back) == own:
                out.append(text)
                if len(out) == most:
                    break
    return out


def _split(tokens, start):
    """(tokens before SEP, SEP and mass, formula tokens with their bar, SMILES text) of a spectrum-first formula|SMILES
    row, or None."""
    answer = [int(t) & sl.TOKEN_MASK for t in tokens[start:-1]]
    if _BAR not in answer:
        return None
    cut = answer.index(_BAR) + 1
    rest = answer[cut:]
    if not rest or any(not sl.BYTE0 <= t < sl.BYTE0 + sl.BYTES for t in rest):
        return None
    tokens = np.asarray(tokens)
    return tokens[:start - 3].tolist(), tokens[start - 3:start].tolist(), answer[:cut], ''.join(chr(t - sl.BYTE0 + 32) for t in rest)


def rooted_row(tokens, start, rule, *, seed=0, context=654, text=None, marker=True):
    """(tokens, start) of the row with its SMILES written under `rule` and the rule's marker after the peaks, or None
    (not a formula|SMILES row, a text that does not read back, a text too long for the structure limit or the
    context). `text`: the respelled SMILES when the caller has it already (one molecule, many rows). marker=False: no
    marker, for a row set in which every structure text follows the rule."""
    parts = _split(tokens, start)
    if parts is None or rule not in MARKERS:
        return None
    before, mass, formula, smiles = parts
    text = text or rooted(smiles, rule, seed)
    if text is None or len(formula) + len(text) > sl.MAX_STRUCTURE:
        return None
    mark = _chars(MARKERS[rule]) if marker else []
    out = before + mark + mass + formula + _chars(text) + [sl.EOS]
    if len(out) > context:
        return None
    return np.asarray(out, np.asarray(tokens).dtype), start + len(mark)


def structure_of2(tokens, start):
    """(formula tokens with their bar, SMILES text) of a structure-first row (BOS, the structure, then the PREFIX2 tokens
    from SEP to PK), or None."""
    structure = [int(t) & sl.TOKEN_MASK for t in tokens[1:start - sl.PREFIX2]]
    if _BAR not in structure:
        return None
    cut = structure.index(_BAR) + 1
    rest = structure[cut:]
    if not rest or any(not sl.BYTE0 <= t < sl.BYTE0 + sl.BYTES for t in rest):
        return None
    return structure[:cut], ''.join(chr(t - sl.BYTE0 + 32) for t in rest)


def rooted_row2(tokens, start, rule, *, seed=0, context=654, text=None):
    """(tokens, start) of a structure-first row with the structure it is given written under `rule` (no marker: the
    structure is read there, not written), or None. Everything from SEP on is the source row's."""
    parts = structure_of2(tokens, start)
    if parts is None or rule not in MARKERS:
        return None
    formula, smiles = parts
    text = text or rooted(smiles, rule, seed)
    if text is None or len(formula) + len(text) > sl.MAX_STRUCTURE:
        return None
    tokens = np.asarray(tokens)
    out = [int(tokens[0])] + formula + _chars(text) + tokens[start - sl.PREFIX2:].tolist()
    if len(out) > context:
        return None
    return np.asarray(out, tokens.dtype), 1 + len(formula) + len(text) + sl.PREFIX2


def wanted_start(mol, atom):
    """How an exercise names a start: (element symbol, its ordinal, counted from 1, among the atoms of that element in
    the order of the text the molecule was read from)."""
    symbol = mol.GetAtomWithIdx(int(atom)).GetSymbol()
    return symbol, 1 + sum(1 for a in mol.GetAtoms() if a.GetIdx() < atom and a.GetSymbol() == symbol)


def atom_of(mol, symbol, ordinal):
    """The atom a stated start names, or None."""
    same = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == symbol]
    return same[ordinal - 1] if 0 < ordinal <= len(same) else None


def exercise(smiles, kind, *, rule='heavy', seed=0):
    """(input text, statement or None, [target texts]) of a spelling exercise on a molecule, or None when the kind has
    none for it. Kinds (S258):
      canonical    a text rooted at a drawn atom in, the canonical text out (the input is not the canonical text);
      convention   the canonical text in, the text under `rule` out (it may be the input: the canonical start can be
                   the rule's);
      rooted       the canonical text in with a start stated as (element, ordinal among that element's atoms in the
                   input), the text rooted there out (the start is drawn among those whose text is not the input);
      several      a text rooted at a drawn atom in, SEVERAL other texts out: those rooted at the input's atoms at a
                   quarter, a half and three quarters of its length (atom positions in the input, each moved on to the
                   next atom while its text is the input or one already taken), in that order."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    own = canonical(mol)
    mol = Chem.MolFromSmiles(own)                                # atoms in the canonical text's order
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, len(own), sum(map(ord, own))])
    if kind == 'convention':
        return own, None, [rooted_at(mol, root_atom(mol, rule, seed)[0])]
    if kind == 'rooted':
        for atom in rng.permutation(n)[:8]:
            text = rooted_at(mol, int(atom))
            if text != own:
                return own, wanted_start(mol, int(atom)), [text]
        return None
    given = next((t for t in (rooted_at(mol, int(a)) for a in rng.permutation(n)[:8]) if t != own), None)
    if given is None:
        return None
    if kind == 'canonical':
        return given, None, [own]
    if kind == 'several':
        taken = exercise_several(given)
        return (given, None, taken) if taken is not None and all(same_molecule(own, x) for x in taken) else None
    raise ValueError(f'kind is one of {tuple(KINDS)}')


def exercise_ok(kind, given, statement, targets, *, rule='heavy'):
    """Whether targets answer the exercise: every text is the input's molecule (the identity rule), and it is the text
    asked for, never the input again where another spelling was asked and never the same text twice."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(given) if given else None
    if mol is None or not targets or any(not same_molecule(given, t) for t in targets):
        return False
    own = canonical(mol)
    if kind == 'canonical':
        return targets == [own] and given != own
    if kind == 'convention':
        return given == own and targets == [rooted(own, rule)]
    if kind == 'rooted':
        atom = atom_of(mol, *statement) if statement else None
        return given == own and atom is not None and targets == [rooted_at(mol, atom)] and targets[0] != given
    if kind == 'several':
        made = exercise_several(given)
        return made is not None and targets == made
    return False


def exercise_several(given):
    """The targets of a 'several' exercise from its input text alone (how a reader checks an answer)."""
    from rdkit import Chem
    read = Chem.MolFromSmiles(given)
    if read is None:
        return None
    n, taken = read.GetNumAtoms(), []
    for quarter in (1, 2, 3):
        at = (quarter * n) // 4
        for step in range(n):
            text = Chem.MolToSmiles(read, rootedAtAtom=(at + step) % n, isomericSmiles=False)
            if text != given and text not in taken:
                taken.append(text)
                break
    return taken if len(taken) == SEVERAL else None


def spell_row(tokens, start, kind, *, rule='heavy', seed=0, context=654):
    """(tokens, start) of the exercise row made from a structure-only row (a spectrum-first row whose spectrum is the
    precursor peak), or None:

        ... PK <precursor peak> <S P C|S P V|S P R|S P K> <input SMILES> [space <element> <ordinal>] SEP <mass>
            <formula> | <target> [space <target> space <target>] EOS

    The formula and mass are the source row's; only what follows SEP and the mass is the scored answer."""
    parts = _split(tokens, start)
    if parts is None:
        return None
    before, mass, formula, smiles = parts
    made = exercise(smiles, kind, rule=rule, seed=seed)
    if made is None:
        return None
    given, statement, targets = made
    asked = _chars(KINDS[kind]) + _chars(given)
    if statement is not None:
        if statement[1] >= sl.WHOLE:
            return None
        asked += [_SPACE] + _chars(statement[0]) + [sl.WHOLE0 + statement[1]]
    answer = formula + _chars(' '.join(targets))
    if len(answer) > sl.MAX_STRUCTURE:
        return None
    out = before + asked + mass + answer + [sl.EOS]
    if len(out) > context:
        return None
    return np.asarray(out, np.asarray(tokens).dtype), len(before) + len(asked) + 3


def read_spell_row(tokens, start):
    """(kind, input text, statement or None, [target texts]) of an exercise row, or None when it is not one. The marker
    is the first characters after the peaks (a head and its peaks hold no character token)."""
    tokens = [int(t) & sl.TOKEN_MASK for t in tokens]
    answer, body = tokens[start:-1], tokens[:start - 3]
    is_char = lambda t: sl.BYTE0 <= t < sl.BYTE0 + sl.BYTES
    at = next((i for i in range(10, len(body)) if is_char(body[i])), None)
    if _BAR not in answer or at is None:
        return None
    kind = next((k for k, mark in KINDS.items() if body[at:at + len(mark)] == _chars(mark)), None)
    asked = body[at + 3:]
    if kind is None or not asked:
        return None
    statement = None
    if sl.WHOLE0 <= asked[-1] < sl.WHOLE0 + sl.WHOLE:
        if _SPACE not in asked:
            return None
        cut = len(asked) - 1 - asked[::-1].index(_SPACE)
        statement, asked = (''.join(chr(t - sl.BYTE0 + 32) for t in asked[cut + 1:-1]), asked[-1] - sl.WHOLE0), asked[:cut]
    rest = answer[answer.index(_BAR) + 1:]
    if not asked or not all(is_char(t) for t in asked) or not all(is_char(t) for t in rest):
        return None
    return kind, ''.join(chr(t - sl.BYTE0 + 32) for t in asked), statement, ''.join(chr(t - sl.BYTE0 + 32) for t in rest).split(' ')
