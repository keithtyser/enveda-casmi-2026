"""The panels no fit may hold; every row builder, packer and checker refuses their metric keys (each reads
<pack>/<name>/molecules.json). NP-250 and c3a are the evaluation panels; xeval is the evaluation-only panel of sources
barred from training (tools/build_eval_only_panel.py). dev1000, dev300, dev700, far1 and far1x were released into the
fit on 2026-11-18 (owner); far-dev (600 of far1x-np, tools/build_holdouts_20261120.py) stays held as the far evaluation
panel (coordinator, 2026-11-20); far1-npt (far1's 72 NP-like), far1-dt200 (200 drug-like timsTOF far1 below 0.5) and
metasci-held (unfitted MetaSci standards) are the timsTOF held panels of the drift audit (2026-11-20). np-unexposed
holds the 11 NP-like timsTOF structures no lineage ever fitted (panel audit, owner 2026-11-24: "hold the 11 out").
SEALED is c3b's packed roster: its keys and structures are read only to leave them out (as wrong arrangements too); its
answers are never opened except once for the pre-registered final contrasts (roadmap, owner 2026-11-24)."""
from pathlib import Path

NAMES = ('np250', 'c3a', 'xeval', 'far-dev', 'far1-npt', 'far1-dt200', 'metasci-held', 'np-unexposed')
SEALED = Path('var/lean/class3/panels/c3b/packed')


def plain_block(text):
    """The plain InChIKey first block (stereo removed) of a SMILES or a 'head|SMILES' text, or None."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(text.rsplit('|', 1)[-1]) if text else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToInchiKey(mol)[:14] or None


def answer_blocks(pack='var/lean/e2e-v1'):
    """{plain block: panel name} of every held answer (NAMES under the pack, and 'sealed' for c3b's roster)."""
    import json
    rosters = [(n, Path(pack) / n / 'molecules.json') for n in NAMES] + [('sealed', SEALED / 'molecules.json')]
    out = {}
    for name, roster in rosters:
        for m in json.loads(roster.read_text()):
            block = plain_block(m['source'])
            if block:
                out[block] = name
    return out
