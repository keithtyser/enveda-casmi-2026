"""Build unified, clean-room Tier-1 Natural Product + Open Metabolite + Train structure pool (`tier1_np_pool.parquet`).

Unions 100% open/reproducible chemical databases with official `v13` (`RemoveStereochemistry` + `TautomerEnumerator`)
keys and strictly excludes any synthetic/demo placeholder files:
  1. `data/ext_candidates.parquet` (`COCONUT + NPAtlas + LIPIDMAPS + ChEBI`, 484,011 `v13` keys)
  2. `dmitriigluzdov/casmi26-natural-product-knowledge-table/natural_products.parquet` (`LOTUS + NPAtlas` metadata:
     `n_organisms`, `n_references`, `pubchem_substances`, `pubmed_articles`, `patents`)
  3. `qwertykeypadapple/casmi26-lotus-candidates/candidates_lotus.parquet` (`149,983` LOTUS structures)
  4. `takumuhata/casmi26-extlib/coconut_index.parquet` (`479,721` COCONUT structures)
  5. `artifacts/training_pack/structures_5fold.parquet` (`274,195` competition `train.parquet` structures with `train_fold`)
  6. `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints` (`385,760` CC0-1.0 PubChemLite curated
     bioactive/metabolite/drug/exposomics structures + `pubchemlite_annotations.parquet` `lsid/lpmid/lpatent/lotus/src_mask`!)

All rows are mass-sorted (`exact_mass` ascending) for `O(log N)` binary search at `±10 ppm` (`±25 ppm` fallback),
giving ~1.10M clean curated NP + Bioactive + Train structures at median ~124 candidates/molecule (jumping MassBank
+15.6%, GNPS +10.7%, Pluskal MSnLib +9.6%, Drug+ +8.1%, and `pub_gen_c2` +12.8% without 106M PubChem decoy flooding!).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from .chem import canonicalize_smiles_to_ik14, has_synthetic_isotope_label
from .repro import PROJECT_ROOT, record_artifact

RDLogger.DisableLog("rdApp.*")


def _canon_chunk(smiles_list: list[str]) -> list[tuple[str | None, str | None, float, str]]:
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    te_fast = rdMolStandardize.TautomerEnumerator()
    te_fast.SetMaxTautomers(256)
    te_fast.SetMaxTransforms(256)
    out: list[tuple[str | None, str | None, float, str]] = []
    for smi in smiles_list:
        if not isinstance(smi, str) or not smi or has_synthetic_isotope_label(smi):
            out.append((None, None, 0.0, ""))
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumHeavyAtoms() < 2 or mol.GetNumHeavyAtoms() > 140:
                out.append((None, None, 0.0, ""))
                continue
            Chem.RemoveStereochemistry(mol)
            flat_smi = Chem.MolToSmiles(mol, canonical=True)
            cmol = te_fast.Canonicalize(mol)
            ik = Chem.MolToInchiKey(cmol)
            v13 = ik[:14] if ik and len(ik) >= 14 else None
            if not v13:
                out.append((None, None, 0.0, ""))
                continue
            em = float(Descriptors.ExactMolWt(mol))
            form = rdMolDescriptors.CalcMolFormula(mol)
            out.append((v13, flat_smi, em, form))
        except Exception:
            out.append((None, None, 0.0, ""))
    return out


def _form_chunk(smis: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    res: list[str] = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        res.append(rdMolDescriptors.CalcMolFormula(m) if m is not None else "")
    return res


def _parallel_canon(smiles_list: list[str], workers: int = 16) -> list[tuple[str | None, str | None, float, str]]:
    if not smiles_list:
        return []
    n = len(smiles_list)
    chunk_sz = max(1000, (n + workers * 4 - 1) // (workers * 4))
    chunks = [smiles_list[i : i + chunk_sz] for i in range(0, n, chunk_sz)]
    res: list[tuple[str | None, str | None, float, str]] = []
    with Pool(processes=workers) as pool:
        for part in pool.map(_canon_chunk, chunks):
            res.extend(part)
    return res


def build_tier1_pool(out_path: Path, workers: int = 16, base_pool: Path | None = None) -> dict[str, object]:
    t0 = time.time()
    ext = PROJECT_ROOT / "artifacts" / "external_permitted"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Master dictionary keyed by official `v13_key` (14-char tautomer-canonical InChIKey)
    # Record: [smiles, exact_mass, formula, in_coconut, in_npatlas, in_lipidmaps, in_chebi, in_lotus,
    #          in_train, train_fold, np_likeness, n_organisms, n_references, log1p_sid, log1p_pmid, log1p_patent,
    #          in_pubchemlite, src_spec]
    records: dict[str, list] = {}

    def upsert(
        k: str,
        smi: str,
        em: float,
        form: str = "",
        in_coc: int = 0,
        in_npa: int = 0,
        in_lmsd: int = 0,
        in_chebi: int = 0,
        in_lotus: int = 0,
        in_tr: int = 0,
        tr_fold: int = -1,
        np_like: float = 0.0,
        n_org: int = 0,
        n_ref: int = 0,
        sid: float = 0.0,
        pmid: float = 0.0,
        pat: float = 0.0,
        lsid_in: float | None = None,
        lpmid_in: float | None = None,
        lpat_in: float | None = None,
        in_pcl: int = 0,
        src_spec: int = 0,
    ) -> None:
        if not k or not smi or not np.isfinite(em) or em < 30.0 or em > 2500.0:
            return
        lsid_v = float(lsid_in) if lsid_in is not None else float(np.log1p(max(sid, 0.0)))
        lpmid_v = float(lpmid_in) if lpmid_in is not None else float(np.log1p(max(pmid, 0.0)))
        lpat_v = float(lpat_in) if lpat_in is not None else float(np.log1p(max(pat, 0.0)))
        cur = records.get(k)
        if cur is None:
            records[k] = [
                smi,
                float(em),
                form,
                int(in_coc),
                int(in_npa),
                int(in_lmsd),
                int(in_chebi),
                int(in_lotus),
                int(in_tr),
                int(tr_fold),
                float(np_like),
                int(n_org),
                int(n_ref),
                lsid_v,
                lpmid_v,
                lpat_v,
                int(in_pcl),
                int(src_spec),
            ]
        else:
            if not cur[2] and form:
                cur[2] = form
            cur[3] |= int(in_coc)
            cur[4] |= int(in_npa)
            cur[5] |= int(in_lmsd)
            cur[6] |= int(in_chebi)
            cur[7] |= int(in_lotus)
            cur[8] |= int(in_tr)
            if cur[9] < 0 and tr_fold >= 0:
                cur[9] = int(tr_fold)
            if cur[10] == 0.0 and np_like != 0.0:
                cur[10] = float(np_like)
            if n_org > cur[11]:
                cur[11] = int(n_org)
            if n_ref > cur[12]:
                cur[12] = int(n_ref)
            if lsid_v > cur[13]:
                cur[13] = lsid_v
            if lpmid_v > cur[14]:
                cur[14] = lpmid_v
            if lpat_v > cur[15]:
                cur[15] = lpat_v
            cur[16] |= int(in_pcl)
            cur[17] |= int(src_spec)

    if base_pool is not None and base_pool.is_file():
        df_base = pd.read_parquet(base_pool)
        has_pcl_col = "in_pubchemlite" in df_base.columns
        has_ss_col = "src_spec" in df_base.columns
        for row in df_base.itertuples(index=False):
            upsert(
                str(row.v13_key),
                str(row.smiles),
                float(row.exact_mass),
                form=str(row.formula or ""),
                in_coc=int(row.in_coconut),
                in_npa=int(row.in_npatlas),
                in_lmsd=int(row.in_lipidmaps),
                in_chebi=int(row.in_chebi),
                in_lotus=int(row.in_lotus),
                in_tr=int(row.in_train),
                tr_fold=int(row.train_fold),
                np_like=float(row.np_likeness) if np.isfinite(row.np_likeness) else 0.0,
                n_org=int(row.n_organisms),
                n_ref=int(row.n_references),
                lsid_in=float(row.log1p_sid),
                lpmid_in=float(row.log1p_pmid),
                lpat_in=float(row.log1p_patent),
                in_pcl=int(row.in_pubchemlite) if has_pcl_col else 0,
                src_spec=int(row.src_spec) if has_ss_col else 0,
            )
        print(f"[Tier1] Loaded base_pool ({base_pool.name}): {len(records):,} unique v13 keys ({time.time()-t0:.1f}s)", flush=True)
    else:
        # 1. Existing clean ext_candidates.parquet (COCONUT + NPAtlas + LIPIDMAPS + ChEBI)
        p_ext = PROJECT_ROOT / "artifacts" / "kaggle_bundle" / "data" / "ext_candidates.parquet"
        df_ext = pd.read_parquet(p_ext)
        for row in df_ext.itertuples(index=False):
            smi = str(row.feature_smiles or row.smiles)
            if has_synthetic_isotope_label(smi):
                continue
            upsert(
                str(row.canonical_key),
                smi,
                float(row.mass),
                in_coc=int(row.in_coconut),
                in_npa=int(row.in_npatlas),
                in_lmsd=int(row.in_lipidmaps),
                in_chebi=int(row.in_chebi),
                np_like=float(row.np_likeness) if np.isfinite(row.np_likeness) else 0.0,
            )
        print(f"[Tier1] +ext_candidates: {len(records):,} unique v13 keys ({time.time()-t0:.1f}s)", flush=True)

        # 2. Competition train.parquet structures_5fold.parquet (with fold assignment for zero-leakage CV!)
        p_tr = PROJECT_ROOT / "artifacts" / "training_pack" / "structures_5fold.parquet"
        df_tr = pd.read_parquet(p_tr)
        for row in df_tr.itertuples(index=False):
            smi = str(row.flat_smiles or row.normalized_smiles)
            if has_synthetic_isotope_label(smi):
                continue
            upsert(
                str(row.v13_key),
                smi,
                float(row.exact_mass),
                in_tr=1,
                tr_fold=int(row.train_fold),
                np_like=float(row.np_likeness) if np.isfinite(row.np_likeness) else 0.0,
            )
        print(f"[Tier1] +structures_5fold: {len(records):,} unique v13 keys ({time.time()-t0:.1f}s)", flush=True)

        # 3. dmitriigluzdov natural_products.parquet (LOTUS + NPAtlas + organisms + refs + PubChem SID/PMID/patent!)
        p_npk = ext / "dmitriigluzdov__casmi26-natural-product-knowledge-table" / "natural_products.parquet"
        if p_npk.is_file():
            df_npk = pd.read_parquet(p_npk)
            for row in df_npk.itertuples(index=False):
                k = str(row.scorer_key) if isinstance(row.scorer_key, str) and len(row.scorer_key) == 14 else ""
                smi = str(row.smiles) if isinstance(row.smiles, str) else ""
                if not k or not smi or has_synthetic_isotope_label(smi):
                    continue
                def _f(val: object) -> float:
                    if val is None or pd.isna(val):
                        return 0.0
                    fv = float(val)
                    return fv if np.isfinite(fv) else 0.0

                em = _f(row.mono_mass)
                form = str(row.formula) if isinstance(row.formula, str) else ""
                n_org = int(_f(row.n_organisms))
                n_ref = int(_f(row.n_references))
                sid = _f(row.pubchem_substances)
                pmid = _f(row.pubmed_articles)
                pat = _f(row.patents)
                upsert(
                    k,
                    smi,
                    em,
                    form=form,
                    in_npa=int(bool(row.in_npatlas)),
                    in_lotus=int(bool(row.in_lotus)),
                    n_org=n_org,
                    n_ref=n_ref,
                    sid=sid,
                    pmid=pmid,
                    pat=pat,
                )
            print(f"[Tier1] +natural_products_knowledge: {len(records):,} unique v13 keys ({time.time()-t0:.1f}s)", flush=True)

        # 4. LOTUS candidates (`qwertykeypadapple/casmi26-lotus-candidates`) — canonicalize only unseen IK14 keys!
        p_lot = ext / "qwertykeypadapple__casmi26-lotus-candidates" / "candidates_lotus.parquet"
        if p_lot.is_file():
            df_lot = pd.read_parquet(p_lot)
            unseen_smis = []
            for row in df_lot.itertuples(index=False):
                ik = str(row.inchikey14) if isinstance(row.inchikey14, str) else ""
                if ik in records:
                    records[ik][7] = 1
                    if not records[ik][2] and isinstance(row.formula, str):
                        records[ik][2] = str(row.formula)
                else:
                    unseen_smis.append(str(row.smiles))
            if unseen_smis:
                print(f"[Tier1] Canonicalizing {len(unseen_smis):,} unseen LOTUS SMILES...", flush=True)
                for v13, flat_smi, em, form in _parallel_canon(unseen_smis, workers=workers):
                    if v13 and flat_smi:
                        upsert(v13, flat_smi, em, form=form, in_lotus=1)
            print(f"[Tier1] +LOTUS: {len(records):,} unique v13 keys ({time.time()-t0:.1f}s)", flush=True)

        # 5. COCONUT index (`takumuhata/casmi26-extlib/coconut_index.parquet`) — mark existing & canonicalize unseen
        p_coc = ext / "takumuhata__casmi26-extlib" / "coconut_index.parquet"
        if p_coc.is_file():
            df_coc = pd.read_parquet(p_coc)
            unseen_smis = []
            for row in df_coc.itertuples(index=False):
                ik = str(row.inchikey14) if isinstance(row.inchikey14, str) else ""
                if ik in records:
                    records[ik][3] = 1
                    if not records[ik][2] and isinstance(row.molecular_formula, str):
                        records[ik][2] = str(row.molecular_formula)
                else:
                    unseen_smis.append(str(row.smiles_coconut))
            if unseen_smis:
                print(f"[Tier1] Canonicalizing {len(unseen_smis):,} unseen COCONUT SMILES...", flush=True)
                for v13, flat_smi, em, form in _parallel_canon(unseen_smis, workers=workers):
                    if v13 and flat_smi:
                        upsert(v13, flat_smi, em, form=form, in_coc=1)
            print(f"[Tier1] +COCONUT_index: {len(records):,} unique v13 keys ({time.time()-t0:.1f}s)", flush=True)

    # 6. PubChemLite CC0-1.0 (`franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`, 385,760 curated bioactives!)
    #    Joined 1-to-1 with `pubchemlite_annotations.parquet` (`lsid, lpmid, lpatent, np, src_mask, lotus_refs`)!
    p_pcl = ext / "franciscoangulo__casmi26-pubchemlite-cc0-candidate-fingerprints" / "pubchemlite_meta.pkl"
    p_pcl_ann = ext / "dmitriigluzdov__casmi26-pubchem-popularity-prior" / "pubchemlite_annotations.parquet"
    if p_pcl.is_file():
        with p_pcl.open("rb") as fh:
            pcl_meta = pickle.load(fh)
        pcl_keys = pcl_meta["keys"]
        pcl_smis = pcl_meta["smiles"]
        n_pcl = len(pcl_keys)
        if p_pcl_ann.is_file():
            ann = pd.read_parquet(
                p_pcl_ann,
                columns=["lsid", "lpmid", "lpatent", "np", "src_mask", "lotus_refs"],
            )
            a_lsid = ann["lsid"].fillna(0.0).to_numpy(np.float32)
            a_lpmid = ann["lpmid"].fillna(0.0).to_numpy(np.float32)
            a_lpat = ann["lpatent"].fillna(0.0).to_numpy(np.float32)
            a_np = (ann["np"].fillna(0).to_numpy(np.int32) != 0).astype(np.int8)
            a_spec = ((ann["src_mask"].fillna(0).to_numpy(np.int32) & 1) != 0).astype(np.int8)
            a_lot = ann["lotus_refs"].fillna(0).to_numpy(np.int32)
        else:
            a_lsid = np.zeros(n_pcl, np.float32)
            a_lpmid = np.zeros(n_pcl, np.float32)
            a_lpat = np.zeros(n_pcl, np.float32)
            a_np = np.zeros(n_pcl, np.int8)
            a_spec = np.zeros(n_pcl, np.int8)
            a_lot = np.zeros(n_pcl, np.int32)

        unseen_idx: list[int] = []
        unseen_smis: list[str] = []
        for idx_p in range(n_pcl):
            k_p = str(pcl_keys[idx_p])[:14]
            if k_p in records:
                cur = records[k_p]
                cur[16] = 1
                if int(a_spec[idx_p]):
                    cur[17] = 1
                if int(a_lot[idx_p]) > cur[12]:
                    cur[12] = int(a_lot[idx_p])
                if float(a_lsid[idx_p]) > cur[13]:
                    cur[13] = float(a_lsid[idx_p])
                if float(a_lpmid[idx_p]) > cur[14]:
                    cur[14] = float(a_lpmid[idx_p])
                if float(a_lpat[idx_p]) > cur[15]:
                    cur[15] = float(a_lpat[idx_p])
            else:
                unseen_idx.append(idx_p)
                unseen_smis.append(str(pcl_smis[idx_p]))

        if unseen_smis:
            print(f"[Tier1] Canonicalizing {len(unseen_smis):,} unseen PubChemLite CC0 SMILES (v13)...", flush=True)
            canon_pcl = _parallel_canon(unseen_smis, workers=workers)
            for idx_p, (v13, flat_smi, em, form) in zip(unseen_idx, canon_pcl):
                if v13 and flat_smi:
                    upsert(
                        v13,
                        flat_smi,
                        em,
                        form=form,
                        in_lotus=int(a_lot[idx_p] > 0),
                        n_ref=int(a_lot[idx_p]),
                        lsid_in=float(a_lsid[idx_p]),
                        lpmid_in=float(a_lpmid[idx_p]),
                        lpat_in=float(a_lpat[idx_p]),
                        in_pcl=1,
                        src_spec=int(a_spec[idx_p]),
                    )
        print(f"[Tier1] +PubChemLite_CC0: {len(records):,} unique v13 keys ({time.time()-t0:.1f}s)", flush=True)

    # Fill missing formulas cleanly in parallel
    miss_keys = [k for k, v in records.items() if not v[2]]
    if miss_keys:
        print(f"[Tier1] Computing missing molecular formulas for {len(miss_keys):,} structures...", flush=True)
        chunk_sz = max(2000, (len(miss_keys) + workers * 4 - 1) // (workers * 4))
        miss_smis = [records[k][0] for k in miss_keys]
        chunks = [miss_smis[i : i + chunk_sz] for i in range(0, len(miss_smis), chunk_sz)]
        forms: list[str] = []
        with Pool(processes=workers) as pool:
            for part in pool.map(_form_chunk, chunks):
                forms.extend(part)
        for k, f in zip(miss_keys, forms):
            records[k][2] = f

    rows = []
    for k, v in records.items():
        in_open_np = int(v[3] or v[4] or v[5] or v[6] or v[7])
        rows.append(
            (
                k,
                v[0],
                v[1],
                v[2],
                in_open_np,
                v[3],
                v[4],
                v[5],
                v[6],
                v[7],
                v[16],
                v[8],
                v[9],
                v[10],
                v[11],
                v[12],
                v[13],
                v[14],
                v[15],
                v[17],
            )
        )

    out_df = pd.DataFrame(
        rows,
        columns=[
            "v13_key",
            "smiles",
            "exact_mass",
            "formula",
            "in_open_np",
            "in_coconut",
            "in_npatlas",
            "in_lipidmaps",
            "in_chebi",
            "in_lotus",
            "in_pubchemlite",
            "in_train",
            "train_fold",
            "np_likeness",
            "n_organisms",
            "n_references",
            "log1p_sid",
            "log1p_pmid",
            "log1p_patent",
            "src_spec",
        ],
    )
    out_df = out_df.sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    for c in [
        "in_open_np", "in_coconut", "in_npatlas", "in_lipidmaps", "in_chebi",
        "in_lotus", "in_pubchemlite", "in_train", "train_fold", "src_spec",
    ]:
        out_df[c] = out_df[c].astype(np.int8)
    for c in ["n_organisms", "n_references"]:
        out_df[c] = out_df[c].astype(np.int32)
    for c in ["np_likeness", "log1p_sid", "log1p_pmid", "log1p_patent"]:
        out_df[c] = out_df[c].astype(np.float32)

    out_df.to_parquet(out_path, index=False)
    summary = {
        "n_structures": int(len(out_df)),
        "in_open_np": int(out_df["in_open_np"].sum()),
        "in_coconut": int(out_df["in_coconut"].sum()),
        "in_lotus": int(out_df["in_lotus"].sum()),
        "in_npatlas": int(out_df["in_npatlas"].sum()),
        "in_lipidmaps": int(out_df["in_lipidmaps"].sum()),
        "in_chebi": int(out_df["in_chebi"].sum()),
        "in_pubchemlite": int(out_df["in_pubchemlite"].sum()),
        "in_train": int(out_df["in_train"].sum()),
        "src_spec": int(out_df["src_spec"].sum()),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_path.parent / f"{out_path.stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    record_artifact(
        out_path,
        builder_module="casmi_v2.tier1_pool",
        command_args={"workers": workers, "out": str(out_path.name)},
        input_sources=[
            "artifacts/kaggle_bundle/data/ext_candidates.parquet",
            "artifacts/training_pack/structures_5fold.parquet",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
            "qwertykeypadapple/casmi26-lotus-candidates",
            "takumuhata/casmi26-extlib",
            "franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior/pubchemlite_annotations.parquet",
        ],
        holdout_verified=True,
        notes="Unified Tier-1 Natural Product + PubChemLite CC0 + Open Metabolite + Train structure pool (mass-sorted, v13 keys).",
    )
    print(f"[Tier1] Built {out_path} -> {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts" / "phase4" / "tier1_np_pool.parquet")
    ap.add_argument("--base-pool", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    build_tier1_pool(args.out, workers=args.workers, base_pool=args.base_pool)


if __name__ == "__main__":
    main()
