#!/usr/bin/env python3
"""Deterministic team-owned reconstruction of the 5-fold identity-disjoint split from train.parquet.

Reconstructs the exact 277,566-structure identity-disjoint and scaffold-disjoint
5-fold partitions directly from the raw competition `train.parquet`, eliminating any
runtime or training-build dependency on third-party precomputed fold tables while
preserving 100% membership parity with our frozen cross-validated checkpoints.

Attribution & methodology note:
  The grouping specification (linking distinct `(normalized_smiles, inchikey14)` rows
  that share either stored `inchikey14` or RDKit 2026.03.3 `TautomerEnumerator`
  canonical InChIKey14, stratifying by presence of `enveda*` spectra, and greedily
  assigning shuffled whole groups in descending size order to the smallest fold under
  seed `20260930`) reproduces the public identity-disjoint validation protocol
  originally published by Dmitrii Gluzdov (`casmi26-identity-disjoint-validation-folds`)
  using our own standalone implementation strictly from competition `train.parquet`.
  Note: unlike the official competition scorer (`docs/representations.md` M03/M04),
  the historical fold-identity key calls `TautomerEnumerator().Canonicalize(mol)`
  directly without prior `RemoveStereochemistry`; both stored `inchikey14` and the
  tautomer key are linked into connected components so no alias crosses folds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DEFAULT_SEED = 20260930
DEFAULT_K = 5
EXPECTED_TRAIN_SHA256 = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
EXPECTED_FOLD_IDENTITY_SHA256 = "54a1ea3cf4b7a4995138ee7481c7595fed32e050dee3e17d233487daa5cc1c5e"


def sha256_file(path: Path, chunk_bytes: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(blk)
    return h.hexdigest()


def _featurize_smiles_chunk(smiles_chunk: Sequence[str]) -> list[tuple[str, str, str, float, int]]:
    """Compute historical tautomer key, Murcko scaffold, formula, exact mass, heavy count."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    taut_enum = rdMolStandardize.TautomerEnumerator()
    rows: list[tuple[str, str, str, float, int]] = []
    for smi in smiles_chunk:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            rows.append(("", "", "", float("nan"), 0))
            continue
        try:
            canon_mol = taut_enum.Canonicalize(mol)
            taut_key = Chem.MolToInchiKey(canon_mol)[:14]
        except Exception:
            canon_mol = mol
            taut_key = ""
        try:
            scaf_mol = MurckoScaffold.GetScaffoldForMol(canon_mol)
            scaf_smi = Chem.MolToSmiles(scaf_mol, isomericSmiles=False) if scaf_mol.GetNumAtoms() > 0 else ""
        except Exception:
            scaf_smi = ""
        rows.append((
            taut_key,
            scaf_smi,
            rdMolDescriptors.CalcMolFormula(mol),
            float(Descriptors.ExactMolWt(mol)),
            int(mol.GetNumHeavyAtoms()),
        ))
    return rows


class _DisjointSet:
    """Deterministic union-find linking equal-root components to the smallest index."""

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = int(p[x])
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def connected_component_groups(*label_arrays: Sequence[str]) -> np.ndarray:
    """Return compact deterministic component IDs linking rows that share any non-empty label."""
    if not label_arrays:
        return np.zeros(0, dtype=np.int64)
    n = len(label_arrays[0])
    dsu = _DisjointSet(n)
    for labels in label_arrays:
        if len(labels) != n:
            raise ValueError(f"Mismatched label array length: {len(labels)} != {n}")
        first_seen: dict[str, int] = {}
        for idx, val in enumerate(labels):
            if val is None or val == "":
                continue
            prev = first_seen.setdefault(str(val), idx)
            if prev != idx:
                dsu.union(idx, prev)
    roots = np.fromiter((dsu.find(i) for i in range(n)), dtype=np.int64, count=n)
    _, comp_ids = np.unique(roots, return_inverse=True)
    return comp_ids.astype(np.int64, copy=False)


def stratified_balanced_group_folds(
    group_ids: np.ndarray,
    weights: np.ndarray,
    strata: np.ndarray,
    rng: np.random.Generator,
    n_folds: int = DEFAULT_K,
) -> np.ndarray:
    """Greedily assign whole groups to balanced folds within each stratum."""
    gdf = (
        pd.DataFrame({"g": group_ids, "w": weights, "s": strata})
        .groupby("g", sort=True)
        .agg(w=("w", "sum"), s=("s", "max"))
    )
    g_folds = np.zeros(len(gdf), dtype=np.int8)
    w_vals = gdf["w"].to_numpy(dtype=np.float64)
    for _, idx_arr in gdf.groupby("s", sort=True).indices.items():
        perm = idx_arr[rng.permutation(len(idx_arr))]
        ordered = perm[np.argsort(-w_vals[perm], kind="stable")]
        loads = np.zeros(n_folds, dtype=np.float64)
        for gi in ordered:
            target_f = int(np.argmin(loads))
            g_folds[gi] = target_f
            loads[target_f] += w_vals[gi]
    return pd.Series(g_folds, index=gdf.index).reindex(group_ids).to_numpy(dtype=np.int8)


def rebuild_identity_folds_from_df(
    train_df: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    n_folds: int = DEFAULT_K,
    workers: int = 1,
    chunk_size: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build `(structures_df, spectra_folds_df, summary)` deterministically from `train_df`."""
    req_cols = ("ingest_lib", "normalized_smiles", "inchikey14", "ionization_mode")
    missing = [c for c in req_cols if c not in train_df.columns]
    if missing:
        raise ValueError(f"Missing required columns in train_df: {missing}")

    df = train_df.loc[:, list(req_cols)].copy()
    is_enveda = df["ingest_lib"].fillna("").astype(str).str.startswith("enveda")
    df["_enveda"] = is_enveda

    st = (
        df.groupby(["normalized_smiles", "inchikey14"], sort=False)
        .agg(
            n_spectra=("ingest_lib", "size"),
            n_enveda_spectra=("_enveda", "sum"),
            n_pos=("ionization_mode", lambda x: int((x == "positive").sum())),
            libs=("ingest_lib", lambda x: ";".join(sorted(set(x.dropna().astype(str))))),
        )
        .reset_index()
    )

    smi_list = st["normalized_smiles"].astype(str).tolist()
    chunks = [smi_list[i : i + chunk_size] for i in range(0, len(smi_list), chunk_size)]
    if workers > 1 and len(chunks) > 1:
        with mp.get_context("fork").Pool(processes=int(workers)) as pool:
            chem_rows = [row for blk in pool.imap(_featurize_smiles_chunk, chunks, chunksize=2) for row in blk]
    else:
        chem_rows = [row for blk in chunks for row in _featurize_smiles_chunk(blk)]

    st["scorer_key"] = [r[0] for r in chem_rows]
    st["scaffold"] = [r[1] for r in chem_rows]
    st["formula"] = [r[2] for r in chem_rows]
    st["mono_mass"] = [r[3] for r in chem_rows]
    st["n_heavy"] = [r[4] for r in chem_rows]
    st["scorer_key"] = np.where(st["scorer_key"] == "", st["inchikey14"].astype(str), st["scorer_key"])
    st["alias"] = st["scorer_key"] != st["inchikey14"].astype(str)

    st["identity_group"] = connected_component_groups(
        st["scorer_key"].to_numpy(),
        st["inchikey14"].astype(str).to_numpy(),
    )
    st["scaffold_group"] = connected_component_groups(
        st["scorer_key"].to_numpy(),
        st["inchikey14"].astype(str).to_numpy(),
        st["scaffold"].to_numpy(),
    )

    rng = np.random.default_rng(int(seed))
    id_strata = (st.groupby("identity_group")["n_enveda_spectra"].transform("sum") > 0).astype(int).to_numpy()
    st["fold_identity"] = stratified_balanced_group_folds(
        st["identity_group"].to_numpy(),
        np.ones(len(st), dtype=np.float64),
        id_strata,
        rng,
        n_folds=n_folds,
    )
    scaf_strata = (st.groupby("scaffold_group")["n_enveda_spectra"].transform("sum") > 0).astype(int).to_numpy()
    st["fold_scaffold"] = stratified_balanced_group_folds(
        st["scaffold_group"].to_numpy(),
        np.ones(len(st), dtype=np.float64),
        scaf_strata,
        rng,
        n_folds=n_folds,
    )

    # Hard leakage assertions
    for key_col, fold_col in (
        ("scorer_key", "fold_identity"),
        ("inchikey14", "fold_identity"),
        ("scorer_key", "fold_scaffold"),
        ("inchikey14", "fold_scaffold"),
        ("scaffold", "fold_scaffold"),
    ):
        sub = st[st[key_col] != ""] if key_col == "scaffold" else st
        if len(sub) > 0:
            max_nf = int(sub.groupby(key_col)[fold_col].nunique().max())
            if max_nf != 1:
                raise AssertionError(f"Leakage detected: {key_col} crosses {max_nf} folds in {fold_col}")

    st = st.rename(columns={"normalized_smiles": "smiles"})
    st = st[
        [
            "inchikey14", "scorer_key", "alias", "smiles", "formula", "mono_mass", "n_heavy",
            "scaffold", "identity_group", "scaffold_group", "fold_identity", "fold_scaffold",
            "n_spectra", "n_enveda_spectra", "n_pos", "libs",
        ]
    ]

    key_idx = st.drop_duplicates("inchikey14").set_index("inchikey14")
    ik_series = df["inchikey14"].astype(str)
    spectra_folds = pd.DataFrame(
        {
            "row": np.arange(len(df), dtype=np.int32),
            "inchikey14": ik_series.to_numpy(),
            "identity_group": key_idx["identity_group"].reindex(ik_series).to_numpy(dtype=np.int32),
            "fold_identity": key_idx["fold_identity"].reindex(ik_series).to_numpy(dtype=np.int8),
            "fold_scaffold": key_idx["fold_scaffold"].reindex(ik_series).to_numpy(dtype=np.int8),
        }
    )

    fold_id_sha = hashlib.sha256(
        np.ascontiguousarray(st["fold_identity"].to_numpy(dtype=np.int8)).tobytes()
    ).hexdigest()
    fold_sc_sha = hashlib.sha256(
        np.ascontiguousarray(st["fold_scaffold"].to_numpy(dtype=np.int8)).tobytes()
    ).hexdigest()

    import rdkit

    summary = {
        "train_rows": int(len(df)),
        "structures": int(len(st)),
        "scorer_identities": int(st["scorer_key"].nunique()),
        "stored_keys": int(st["inchikey14"].nunique()),
        "identity_groups": int(st["identity_group"].nunique()),
        "scaffold_groups": int(st["scaffold_group"].nunique()),
        "alias_rows": int(st["alias"].sum()),
        "seed": int(seed),
        "folds": int(n_folds),
        "rdkit": str(rdkit.__version__),
        "fold_identity_sha256": fold_id_sha,
        "fold_scaffold_sha256": fold_sc_sha,
        "fold_identity": {
            str(f): {
                "structures": int((st["fold_identity"] == f).sum()),
                "spectra": int((spectra_folds["fold_identity"] == f).sum()),
                "enveda_structures": int(((st["fold_identity"] == f) & (st["n_enveda_spectra"] > 0)).sum()),
            }
            for f in range(n_folds)
        },
        "fold_scaffold": {
            str(f): {
                "structures": int((st["fold_scaffold"] == f).sum()),
                "spectra": int((spectra_folds["fold_scaffold"] == f).sum()),
                "enveda_structures": int(((st["fold_scaffold"] == f) & (st["n_enveda_spectra"] > 0)).sum()),
            }
            for f in range(n_folds)
        },
    }
    return st, spectra_folds, summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rebuild deterministic 5-fold identity/scaffold split strictly from train.parquet.")
    ap.add_argument("--train-parquet", type=Path, default=Path("data/raw/train.parquet"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4))))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--folds", type=int, default=DEFAULT_K)
    ap.add_argument("--verify-expected-sha", action="store_true", help="Assert exact SHA-256 match for raw train.parquet and reconstructed fold_identity.")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    train_sha = sha256_file(args.train_parquet)
    if args.verify_expected_sha and train_sha != EXPECTED_TRAIN_SHA256:
        raise AssertionError(f"train.parquet SHA mismatch: {train_sha} != {EXPECTED_TRAIN_SHA256}")

    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "ionization_mode"]
    train_df = pq.read_table(args.train_parquet, columns=cols).to_pandas()
    st, sp, summary = rebuild_identity_folds_from_df(
        train_df, seed=args.seed, n_folds=args.folds, workers=args.workers
    )
    summary["train_sha256"] = train_sha
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)

    if args.verify_expected_sha:
        got = summary["fold_identity_sha256"]
        if got != EXPECTED_FOLD_IDENTITY_SHA256:
            raise AssertionError(f"fold_identity SHA mismatch: {got} != {EXPECTED_FOLD_IDENTITY_SHA256}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    st.to_parquet(args.out_dir / "structures.parquet", index=False)
    sp.to_parquet(args.out_dir / "spectra_folds.parquet", index=False)
    (args.out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
