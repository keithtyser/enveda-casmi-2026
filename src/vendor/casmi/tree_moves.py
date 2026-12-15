"""The exchange move of the owner's tree papers on molecules, in its half form: prune a pendant part at a single bond
outside rings and reattach it, by the same atom, to another atom of the rest that has a hydrogen (roadmap 2026-11-12).
The formula is kept by construction: the old attachment atom gains the hydrogen the new one gives up. Two structures one
move apart have the same parts in another arrangement; they are the rivals our scores separate worst."""


def moves(mol):
    """Every (stay, move, to): cut the single acyclic bond stay-move and bond `move` to `to`, an atom with a hydrogen on
    the side of `stay`."""
    from rdkit import Chem
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing() or bond.GetIsAromatic():
            continue
        ends = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        cut = Chem.RWMol(mol)
        cut.RemoveBond(*ends)
        parts = Chem.GetMolFrags(cut)
        if len(parts) != 2:
            continue
        side = {a: i for i, part in enumerate(parts) for a in part}
        for stay, move in (ends, ends[::-1]):
            for atom in mol.GetAtoms():
                to = atom.GetIdx()
                if side[to] == side[stay] and to != stay and atom.GetTotalNumHs() >= 1:
                    yield stay, move, to


def apply(mol, stay, move, to, formula=None):
    """Canonical stereo-free SMILES after one move, or None when the result is not a valid structure of the same formula."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    new = Chem.RWMol(mol)
    new.RemoveBond(stay, move)
    new.AddBond(move, to, Chem.BondType.SINGLE)
    gives, takes = new.GetAtomWithIdx(to), new.GetAtomWithIdx(stay)
    if gives.GetNumExplicitHs() > 0:
        gives.SetNumExplicitHs(gives.GetNumExplicitHs() - 1)
    if takes.GetNoImplicit():
        takes.SetNumExplicitHs(takes.GetNumExplicitHs() + 1)
    try:
        Chem.SanitizeMol(new)
        if CalcMolFormula(new) != (formula or CalcMolFormula(mol)):
            return None
        return Chem.MolToSmiles(new, isomericSmiles=False)
    except Exception:
        return None


def neighbours(mol):
    """Canonical stereo-free SMILES of every structure one move from the molecule (the molecule itself can be among
    them when a move lands on an equivalent atom)."""
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    formula = CalcMolFormula(mol)
    return {s for s in (apply(mol, *m, formula=formula) for m in moves(mol)) if s}


def sample_neighbours(mol, count, seed=0):
    """Up to `count` distinct structures one move from the molecule, other than the molecule itself, drawn evenly from
    its moves (a fixed draw for a seed)."""
    import random
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    own, formula = Chem.MolToSmiles(mol, isomericSmiles=False), CalcMolFormula(mol)
    found = list(moves(mol))
    random.Random(seed).shuffle(found)
    out = []
    for m in found:
        if len(out) >= count:
            break
        s = apply(mol, *m, formula=formula)
        if s and s != own and s not in out:
            out.append(s)
    return out
