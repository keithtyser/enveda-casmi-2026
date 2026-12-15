"""WS56 metric identities and stable D9 pool ordering. No truth data enters scoring."""
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


ENUMERATOR = rdMolStandardize.TautomerEnumerator()
ENUMERATOR.SetMaxTautomers(1000)
ENUMERATOR.SetMaxTransforms(1000)
POOL_FIELDS = ("molecule_id", "smiles", "his_rank", "ver30_score", "final_score", "his_score", "rank")


def check_rdkit():
    if rdkit.__version__ != "2026.03.3":
        raise RuntimeError(f"RDKit 2026.03.3 required, found {rdkit.__version__}")


@lru_cache(maxsize=400_000)
def identity(smiles):
    check_rdkit()
    if not isinstance(smiles, str):
        return None, None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            counts = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "H")
            composition = ",".join(f"{a}={n}" for a, n in sorted(counts.items()))
            Chem.RemoveStereochemistry(mol)
            key = Chem.MolToInchiKey(ENUMERATOR.Canonicalize(mol))[:14] or None
            return key, composition
    except (ValueError, RuntimeError, TypeError):
        pass
    return None, None


def t1000_key(smiles):
    return identity(smiles)[0]


@lru_cache(maxsize=1)
def _np_model():
    from rdkit.Contrib.NP_Score import npscorer
    return npscorer, npscorer.readNPModel()


@lru_cache(maxsize=100_000)
def ertl_score(smiles):
    scorer, model = _np_model()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.
    Chem.RemoveStereochemistry(mol)
    return float(scorer.scoreMol(mol, model))


def read_pool(path):
    names = pq.read_schema(path).names
    return pd.read_parquet(path, columns=[k for k in POOL_FIELDS if k in names])


def ranked_pools(pool):
    """Retain one-based raw ranks before excluding invalid or duplicate guesses."""
    score = next((c for c in ("ver30_score", "final_score", "his_score") if c in pool), None)
    rank = "his_rank" if "his_rank" in pool else ("rank" if not score and "rank" in pool else None)
    if not (score or rank):
        raise ValueError("HIS pool needs ver30_score, final_score, his_score or a rank")
    if pool["molecule_id"].isna().any():
        raise ValueError("Null HIS molecule ID")
    ids = pool["molecule_id"].astype(str)
    scores = pool[score].to_numpy(float) if score else np.full(len(pool), np.nan)
    if score and not np.isfinite(scores).all():
        raise ValueError(f"Non-finite HIS {score}")
    ranks = pool[rank].to_numpy(float) if rank else None
    if rank and (not np.isfinite(ranks).all() or (ranks < 1).any() or (ranks % 1).any()):
        raise ValueError("Expected positive one-based integer HIS ranks")
    smiles = pool["smiles"].to_numpy()
    by_id = {}
    for mid, pos in ids.groupby(ids, sort=False).indices.items():
        pos = pos[np.argsort(ranks[pos] if rank else -scores[pos], kind="stable")]
        r = ranks[pos].astype(int) if rank else np.arange(1, len(pos) + 1)
        if rank and (np.diff(r) == 0).any():
            raise ValueError(f"Ambiguous HIS rank for {mid}")
        by_id[mid] = (smiles[pos], r, scores[pos])
    return by_id


def build_candidates(slates, his_pool, his_extra_k=40):
    check_rdkit()
    if his_extra_k < 0:
        raise ValueError("his_extra_k must be nonnegative")
    pools = ranked_pools(his_pool)
    if set(pools) != set(slates):
        raise ValueError("HIS pool and WS56 slate rosters differ")
    rows = []
    for mid, s in slates.items():
        smiles = list(s["smiles"])
        db = np.asarray(s["in_db"], bool)
        if not smiles or db.shape != (len(smiles),):
            raise ValueError(f"Bad slate shape for {mid}")
        keys = [t1000_key(sm) for sm in smiles]
        if None in keys or len(set(keys)) != len(keys):
            raise ValueError(f"WS56 slate has invalid or repeated T1000 keys for {mid}")
        seen = set(keys)
        ranked, extras = {}, []
        # Resolve original DB ranks even if their representative changed SMILES.
        needed = {k for k, flag in zip(keys, db) if flag}
        for sm, rank, score in zip(*pools[mid]):
            if len(extras) == his_extra_k and not needed:
                break
            key = t1000_key(sm)
            if not key or key in ranked:
                continue
            ranked[key] = (rank, score)
            needed.discard(key)
            if key not in seen and len(extras) < his_extra_k:
                extras.append(sm)
                seen.add(key)
        n = len(smiles)
        for i, sm in enumerate(smiles + extras):
            key, composition = identity(sm)
            rank, score = ranked.get(key, (np.nan, np.nan))
            ertl = s["ertl_scores"][i] if i < n and "ertl_scores" in s else ertl_score(sm)
            rows.append((mid, i, sm, key, i < n, i >= n, bool(db[i]) if i < n else True,
                         rank, score, composition, ertl))
    return pd.DataFrame.from_records(rows, columns=[
        "molecule_id", "slate_idx", "smiles", "t1000_key", "is_v11e2", "is_his_extra",
        "in_db", "his_rank", "his_score", "heavy_composition", "ertl_score"])
