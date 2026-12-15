"""Source-preserving targets and explicit atom/bond actions for a generation pilot."""
from __future__ import annotations

from collections import Counter
from itertools import islice
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS,rdMolDescriptors

from .metric import metric_key,heavy_composition,require_version
from .native_chemistry import _parse,_inventory

VERSION='casmi-generation-codec-v1'
PAD,BOS,EOS=0,1,2


def identity(smiles):
    return metric_key(smiles),heavy_composition(smiles)


def composition(smiles):
    return np.asarray(_inventory(_parse(smiles))[0],np.int32)


def encode_bytes(source, *, max_length=512):
    _parse(source)
    result=[BOS,*[v+3 for v in source.encode('utf-8')],EOS]
    if len(result)>max_length:raise ValueError('Overlong exact source; never truncate a target')
    return result


def decode_bytes(tokens):
    ids=list(map(int,tokens))
    if ids and ids[0]==BOS:ids=ids[1:]
    if EOS not in ids:raise ValueError('Incomplete SMILES emission')
    ids=ids[:ids.index(EOS)]
    if not ids or any(i<3 or i>258 for i in ids):raise ValueError('Invalid source byte token')
    try:return bytes(i-3 for i in ids).decode('utf-8')
    except UnicodeDecodeError as exc:raise ValueError('Invalid UTF8 emission') from exc


def graph_actions(source):
    mol=_parse(source);result=[]
    for atom in mol.GetAtoms():
        i=atom.GetIdx()
        state=[atom.GetAtomicNum(),atom.GetIsotope(),atom.GetFormalCharge(),atom.GetNumExplicitHs(),
               int(atom.GetNoImplicit()),atom.GetNumRadicalElectrons(),int(atom.GetIsAromatic())]
        result.append('A|'+'|'.join(map(str,state)))
        for neighbor in sorted((a.GetIdx() for a in atom.GetNeighbors() if a.GetIdx()<i)):
            bond=mol.GetBondBetweenAtoms(i,neighbor);kind=str(bond.GetBondType())
            reverse=int(kind=='DATIVE' and bond.GetBeginAtomIdx()==i)
            result.extend([f'B|{kind}|{reverse}',f'R|{neighbor}'])
        result.append('E')
    return result+['STOP']


def decode_graph(actions):
    mol=Chem.RWMol();state='atom';pending=None;attached=set();stopped=False
    for token in actions:
        if stopped:raise ValueError('Trailing graph emission after STOP')
        if state=='atom':
            if token=='STOP' and mol.GetNumAtoms():stopped=True;continue
            if not token.startswith('A|'):raise ValueError('Expected graph atom')
            try:z,isotope,charge,h,noimplicit,radical,aromatic=map(int,token.split('|')[1:])
            except (ValueError,TypeError) as exc:raise ValueError('Invalid atom state') from exc
            if not 1<=z<=118 or not 0<=isotope<=65535 or not -128<=charge<=127 or not 0<=h<=255 or noimplicit not in (0,1) or aromatic not in (0,1) or radical<0:
                raise ValueError('Unsupported concrete atom state')
            atom=Chem.Atom(z);atom.SetIsotope(isotope);atom.SetFormalCharge(charge);atom.SetNumExplicitHs(h)
            atom.SetNoImplicit(bool(noimplicit));atom.SetNumRadicalElectrons(radical);atom.SetIsAromatic(bool(aromatic))
            mol.AddAtom(atom);state='bond';attached=set()
        elif state=='bond':
            if token=='E':state='atom';continue
            if not token.startswith('B|'):raise ValueError('Expected bond or row end')
            _,kind,direction=token.split('|')
            if not hasattr(Chem.BondType,kind) or direction not in ('0','1'):raise ValueError('Unsupported bond')
            pending=(getattr(Chem.BondType,kind),direction=='1');state='reference'
        else:
            if not token.startswith('R|'):raise ValueError('Expected previous-atom reference')
            j=int(token.split('|')[1]);i=mol.GetNumAtoms()-1
            if not 0<=j<i or j in attached:raise ValueError('Invalid or repeated atom reference')
            kind,reverse=pending
            mol.AddBond(i if reverse else j,j if reverse else i,kind)
            attached.add(j);state='bond'
    if not stopped or state!='atom':raise ValueError('Incomplete graph emission')
    try:
        result=mol.GetMol();Chem.SanitizeMol(result)
        return Chem.MolToSmiles(result,canonical=False,isomericSmiles=True)
    except (ValueError,RuntimeError) as exc:raise ValueError('Chemically invalid graph emission') from exc


def fragment_pieces(source):
    mol=_parse(source)
    broken=BRICS.BreakBRICSBonds(mol)
    pieces=sorted(Chem.MolToSmiles(part,isomericSmiles=True) for part in Chem.GetMolFrags(broken,asMols=True))
    # Whole training molecules are not a fragment-assembly vocabulary.
    return pieces if len(pieces)>1 and all('*' in p for p in pieces) else []


def assemble(pieces, *, max_depth=3,max_results=1):
    if not pieces or len(pieces)>6 or not 1<=max_results<=128 or not 0<=max_depth<=5:
        raise ValueError('Bounded fragment assembly required')
    mols=[Chem.MolFromSmiles(p) for p in pieces]
    if any(m is None or not any(a.GetAtomicNum()==0 for a in m.GetAtoms()) for m in mols):
        raise ValueError('Assembly requires parsed fragments with attachment points')
    generator=BRICS.BRICSBuild(mols,onlyCompleteMols=True,seeds=[mols[0]],uniquify=True,
                               scrambleReagents=False,maxDepth=max_depth)
    result=[]
    for mol in islice(generator,max_results):
        try:
            Chem.SanitizeMol(mol);text=Chem.MolToSmiles(mol,isomericSmiles=True)
            if '*' not in text:result.append(text)
        except (ValueError,RuntimeError):continue
    return result


def target_record(source, *, max_graph_tokens=512,max_smiles_tokens=512,max_atoms=128):
    require_version();mol=_parse(source);key=identity(source)
    counts=composition(source);actions=graph_actions(source)
    graph_emission=None;graph_error=None
    try:
        if len(actions)+1>max_graph_tokens or mol.GetNumAtoms()>max_atoms:raise ValueError('graph budget exceeded')
        graph_emission=decode_graph(actions)
        if identity(graph_emission)!=key:raise ValueError('source/emission metric class differs')
    except (ValueError,RuntimeError) as exc:graph_error=str(exc)
    try:smiles_tokens=encode_bytes(source,max_length=max_smiles_tokens);smiles_error=None
    except ValueError as exc:smiles_tokens=[];smiles_error=str(exc)
    try:fragments=fragment_pieces(source);assembly_error=None
    except (ValueError,RuntimeError) as exc:fragments=[];assembly_error=str(exc)
    return dict(source_smiles=source,identity=key,counts=counts.tolist(),
        net_charge=sum(a.GetFormalCharge() for a in mol.GetAtoms()),formula=rdMolDescriptors.CalcMolFormula(mol),
        exact_mass=rdMolDescriptors.CalcExactMolWt(mol),atom_count=mol.GetNumAtoms(),
        smiles_tokens=smiles_tokens,smiles_qualified=not smiles_error,smiles_error=smiles_error,
        graph_actions=actions if not graph_error else [],graph_emission=graph_emission,
        graph_qualified=not graph_error,graph_error=graph_error,fragments=fragments,assembly_error=assembly_error)
