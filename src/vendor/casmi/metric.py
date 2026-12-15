"""CASMI normalization and rank semantics, matched to the saved official notebook."""
from functools import lru_cache
import math
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

EXPECTED_RDKIT = '2026.03.3'
RDLogger.DisableLog('rdApp.*')
ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def require_version():
    if rdkit.__version__ != EXPECTED_RDKIT:
        raise RuntimeError(f'RDKit {EXPECTED_RDKIT} required, found {rdkit.__version__}')


@lru_cache(maxsize=400_000)
def metric_key(smiles):
    require_version()
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(ENUMERATOR.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=400_000)
def heavy_composition(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    from collections import Counter
    return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != 'H').items()))


def validate_submission(rows, expected_ids=None, max_rank=25):
    if not isinstance(max_rank, int) or max_rank < 1:
        raise ValueError('max_rank must be a positive integer')
    if not rows:
        raise ValueError('Submission is empty')
    parsed = {}
    for row in rows:
        if not {'molecule_id', 'smiles'} <= row.keys():
            raise ValueError('Missing molecule_id or smiles column')
        ident, raw = row['molecule_id'], row['smiles']
        if ident is None or raw is None or any(isinstance(v, float) and math.isnan(v) for v in (ident, raw)):
            raise ValueError('Null in required columns')
        if ident in parsed:
            raise ValueError('Each molecule_id must appear exactly once')
        guesses = [s.strip() for s in str(raw).split(';') if s.strip()]
        if not guesses or len(guesses) > max_rank:
            raise ValueError(f'Expected 1–{max_rank} guesses for {ident}')
        parsed[ident] = guesses
    if expected_ids is not None and set(parsed) != set(expected_ids):
        raise ValueError('Submission IDs differ from expected molecule IDs')
    return parsed


def score_rows(solution, submission, max_rank=25):
    """Official permissive ID semantics: missing predictions score zero; extras are ignored."""
    predictions = validate_submission(submission, max_rank=max_rank)
    answers = {}
    for row in solution:
        ident = row['molecule_id']
        raw = row.get('smiles')
        candidates = [s for s in raw.split(',') if s] if isinstance(raw, str) else []
        keys = {metric_key(s) for s in candidates} - {None}
        compositions = {heavy_composition(s) for s in candidates} - {None}
        if not keys or not compositions:
            raise ValueError(f'Invalid answer SMILES for {ident}: {raw!r}')
        answers[ident] = keys, compositions
    if not answers:
        raise ValueError('Empty answer set')
    per_molecule = []
    for ident, (keys, compositions) in answers.items():
        hit = first_rank(predictions.get(ident, []), keys, compositions)
        per_molecule.append({'molecule_id': ident, 'rank': hit, 'rr': 1/hit if hit else 0.})
    n = len(per_molecule)
    return {f'mrr{max_rank}': sum(r['rr'] for r in per_molecule)/n,
            **{f'hit{k}': sum(r['rank'] is not None and r['rank'] <= k for r in per_molecule)/n
               for k in [1,5,max_rank]}, 'molecules': n, 'per_molecule': per_molecule,
            'unknown_ids': sorted(set(predictions)-set(answers))}


def answer_identity(raw, key=None, composition=None):
    """(metric keys, heavy compositions) of an answer field ('a' or 'a,b' for several accepted structures)."""
    key, composition = key or metric_key, composition or heavy_composition
    candidates = [s for s in raw.split(',') if s] if isinstance(raw, str) else []
    return {key(s) for s in candidates} - {None}, {composition(s) for s in candidates} - {None}


def first_rank(guesses, keys, compositions, max_rank=None, key=None, composition=None):
    """1-based position of the first guess the host counts as the answer (metric key AND heavy-element composition
    among the answer's), positions counted in the list exactly as given (the host does not compact); None when no
    guess within max_rank (None: the whole list) is the answer. `key` and `composition` can be precomputed lookups."""
    key, composition = key or metric_key, composition or heavy_composition
    for i, s in enumerate(guesses if max_rank is None else guesses[:max_rank], 1):
        if composition(s) in compositions and key(s) in keys:
            return i
    return None


def compact_candidates(smiles, limit=25, key=None):
    """Packaging only: never compact a submitted list before measuring its raw rank. The first candidate of each
    metric key, in order, until `limit` (None: all); a candidate without a key is dropped."""
    key = key or metric_key
    seen, result = set(), []
    for s in smiles:
        k = key(s)
        if k and k not in seen:
            seen.add(k)
            result.append(s)
            if limit is not None and len(result) == limit:
                break
    return result


def submitted_candidates(smiles, limit=25, key=None):
    """The list the token kernel submits from a ranked list (tools/predict_token_submission.py): compact_candidates,
    so a later text of an identity already listed (a tautomer, another stereo form) never takes a slot and the list
    refills from further down; only when no candidate has a key, the parseable ones (stereo-free repeats skipped) so
    the row is not empty. A list that runs short stays short."""
    kept = compact_candidates(smiles, limit, key)
    return kept or stereo_free_unique(smiles, limit)


def stereo_free_unique(smiles, limit=25):
    """The token kernel's packaging up to November 14 2026 (candidate G): parseable texts in order, a repeat of an
    earlier one once stereo is removed skipped; different texts of one host identity (tautomers) were all kept, so a
    repeat took a slot and pushed later candidates down. Kept to score what was submitted then."""
    seen, result = set(), []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        flat = Chem.MolToSmiles(mol)
        if flat in seen:
            continue
        seen.add(flat)
        result.append(s)
        if limit is not None and len(result) == limit:
            break
    return result


def host_place(ranked, answer, packaging='keys', key=None, composition=None):
    """(place, length): where the host would count the answer if the packager made its list from `ranked`, the list
    taken whole (a place above 25 is supply beyond what is submitted); None when it is not in the list at all.
    packaging 'keys' = submitted_candidates (today's packager), 'text' = stereo_free_unique (candidate G's)."""
    keys, compositions = answer if isinstance(answer, tuple) else answer_identity(answer, key, composition)
    listed = submitted_candidates(ranked, None, key) if packaging == 'keys' else stereo_free_unique(ranked, None)
    return first_rank(listed, keys, compositions, key=key, composition=composition), len(listed)


def keys_of(smiles, workers=1):
    """{smiles: (metric key, heavy composition)} for many structures, in `workers` processes (about 3 ms each)."""
    unique = sorted({s for s in smiles if isinstance(s, str)})
    if workers > 1 and len(unique) > 2000:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            values = pool.map(_key_and_composition, unique, chunksize=500)
    else:
        values = [_key_and_composition(s) for s in unique]
    return dict(zip(unique, values))


def _key_and_composition(s):
    return metric_key(s), heavy_composition(s)
