"""Molecular metadata, explicit adduct algebra and candidate-side auxiliary features."""
import re
import math
from collections import Counter
from functools import lru_cache
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, rdPartialCharges
from rdkit.Chem.EState.EState import EStateIndices
from rdkit.Chem.Scaffolds import MurckoScaffold
from .metric import ENUMERATOR, require_version

ELECTRON_MASS = 0.000548579909065
PT = Chem.GetPeriodicTable()


def apply_enveda_mz_shift(row, *, dataset, fields):
    """Opt-in host alignment for uncorrected Enveda-180 positive m/z (thread 748882).

    Field scope must be chosen explicitly: the reply says 'm/z values' without
    naming Parquet columns. This calibration is separate from ion mass algebra.
    Returns a copy; never apply to hidden test, other libraries, or an already
    shifted record. A raw file with corrections stripped of metadata is unsafe.
    """
    if dataset not in {'competition_train', 'enveda180_release'}:
        raise ValueError('Unsupported dataset for Enveda-180 correction')
    fields=tuple(fields)
    if not fields or len(set(fields))!=len(fields) or set(fields)-{'precursor_mz','ms2_mzs'}:
        raise ValueError('Choose explicit unique m/z fields')
    if '_casmi_mz_shift' in row:
        raise ValueError('Record already has a mass correction')
    result=dict(row)
    if dataset=='competition_train' and row.get('ingest_lib')!='enveda-180':
        return result
    if row.get('ionization_mode')!='positive':
        return result
    for field in fields:
        values=np.asarray(row[field],dtype=np.float64)
        if not np.isfinite(values).all() or (values<=0.000548).any():
            raise ValueError('Invalid m/z for correction')
        if values.ndim!=(1 if field=='ms2_mzs' else 0):
            raise ValueError('Unexpected m/z shape')
        result[field]=(values-0.000548).tolist()
    result['_casmi_mz_shift']={'policy':'host-748882-enveda180-positive-v1',
                             'dataset':dataset,'delta_da':-0.000548,'fields':list(fields)}
    return result


@lru_cache(maxsize=1024)
def parse_adduct(text):
    raw = re.sub(r'\s+', '', text) if isinstance(text, str) else ''
    match = re.fullmatch(r'\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])', raw)
    if not match:
        raise ValueError(f'Unsupported adduct: {text!r}')
    mult = int(match[1] or 1)
    charge = int(match[3] or 1) * (1 if match[4] == '+' else -1)
    if mult < 1 or charge == 0:
        raise ValueError('Invalid molecule multiplicity or charge')
    composition = Counter()
    for sign, term in re.findall(r'([+-])([^+-]+)', match[2]):
        coefficient = re.match(r'(\d*)(.*)', term)
        factor = int(coefficient[1] or 1) * (1 if sign == '+' else -1)
        formula = coefficient[2]
        parts = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
        if ''.join(e+n for e,n in parts) != formula or not parts:
            raise ValueError(f'Unsupported formula: {formula}')
        for element, count in parts:
            try:
                if PT.GetAtomicNumber(element) == 0:
                    raise ValueError(element)
            except RuntimeError as e:
                raise ValueError(f'Unsupported element: {element}') from e
            composition[element] += factor * int(count or 1)
    composition = {e:n for e,n in sorted(composition.items()) if n}
    delta = sum(PT.GetMostCommonIsotopeMass(e)*n for e,n in composition.items())
    return {'raw': text, 'canonical': raw, 'multiplicity': mult, 'charge': charge,
            'composition': composition, 'mass_delta': delta}


def neutral_mass(precursor_mz, adduct):
    a = parse_adduct(adduct)
    if not math.isfinite(precursor_mz) or precursor_mz <= 0:
        raise ValueError('Precursor must be finite and positive')
    mass = (precursor_mz*abs(a['charge']) - a['mass_delta'] + a['charge']*ELECTRON_MASS)/a['multiplicity']
    if mass <= 0:
        raise ValueError('Nonpositive inferred neutral mass')
    return mass


def describe_structure(smiles):
    require_version()
    result = {'smiles': smiles, 'metric_key': None, 'canonical_smiles': None,
              'formula': None, 'exact_mass': None, 'scaffold': None, 'status': 'parse_failed'}
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            return result
        result['status'] = 'canonicalization_failed'
        Chem.RemoveStereochemistry(mol)
        mol = ENUMERATOR.Canonicalize(mol)
        result['canonical_smiles'] = Chem.MolToSmiles(mol)
        result['status'] = 'inchi_failed'
        key = Chem.MolToInchiKey(mol)
        if not key:
            return result
        result.update(metric_key=key[:14], formula=rdMolDescriptors.CalcMolFormula(mol),
                      exact_mass=rdMolDescriptors.CalcExactMolWt(mol),
                      scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol), status='ok')
    except (ValueError, RuntimeError, TypeError):
        pass
    return result


def molecular_features(smiles):
    """Graph descriptors on a connected hydrogen-suppressed candidate; no spectrum inputs."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or not mol.GetNumAtoms():
        raise ValueError('Features require a valid connected molecule')
    mol = Chem.RemoveHs(mol)
    distance = Chem.GetDistanceMatrix(mol)
    masses = np.array([a.GetMass() for a in mol.GetAtoms()])
    i,j = np.triu_indices(len(masses),1)
    weights = masses[i]*masses[j]
    estate = EStateIndices(mol)
    out = {'heavy_atoms': mol.GetNumHeavyAtoms(), 'exact_mass': rdMolDescriptors.CalcExactMolWt(mol),
           'wiener': float(distance[i,j].sum()), 'mean_graph_distance': float(distance[i,j].mean()) if len(i) else 0.,
           'mass_weighted_distance': float(np.dot(weights,distance[i,j])/weights.sum()) if len(i) else 0.,
           'rings': rdMolDescriptors.CalcNumRings(mol), 'tpsa': rdMolDescriptors.CalcTPSA(mol),
           'formal_charge': sum(a.GetFormalCharge() for a in mol.GetAtoms()),
           'radical_electrons': sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()),
           'estate_min': float(min(estate)), 'estate_max': float(max(estate)), 'estate_sum': float(sum(estate))}
    rdPartialCharges.ComputeGasteigerCharges(mol, throwOnParamFailure=True)
    q = np.array([a.GetDoubleProp('_GasteigerCharge') for a in mol.GetAtoms()])
    qh = np.array([a.GetDoubleProp('_GasteigerHCharge') for a in mol.GetAtoms()])
    if not np.isfinite(q).all() or not np.isfinite(qh).all():
        raise ValueError('Unsupported partial-charge calculation')
    out.update(charge_min=float(q.min()),charge_max=float(q.max()),charge_sum=float(q.sum()),
               implicit_h_charge_sum=float(qh.sum()))
    for shell in range(1,6):
        mask = distance[i,j] == shell if shell < 5 else distance[i,j] >= 5
        for label, pairmask in [('pp',(q[i]>0)&(q[j]>0)),('nn',(q[i]<0)&(q[j]<0)),('pn',q[i]*q[j]<0)]:
            out[f'charge_distance_{shell}_{label}'] = float((q[i]*q[j])[mask&pairmask].sum())
    return out
