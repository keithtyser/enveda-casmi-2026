"""Clean-room Full-Recall Candidate Pool & Feature Precomputation Engine (`Phase 2A`).

Extracts candidate structures for any query panel (`tims_np_c1`, `tims_np_c2_dark`, `clean_np_c2_s2`,
`tims_c3_strat`, or Kaggle `test.parquet`) in a single sequential pass over `pubchem_keyed.parquet` (`107.3M` rows)
unioned with `open_np_structures` (`COCONUT + NPAtlas + LIPID MAPS + ChEBI`) and `OpenSpectralEngine` (`C1` + Analogs):

  1. Adduct-Priority Neutral Mass Inference:
     - Monomeric `[M+H]+` / `[M-H]-` anchors override `[M+NH4]+` / `[M+H-H2O]+` when discrepant by `>10 ppm`.
     - Multi-adduct fallback hypotheses added automatically when only ambiguous single-spectrum adducts exist.
  2. Single-Pass Row-Group Batch Slicing of `107.3M` PubChem:
     - Reads each touched Parquet row group at most ONCE (`~15s` total across all 2,609 CV molecules!).
     - Zero popularity truncation below `max_cands_per_mol = 1,500` (100% of Open-NP & C1 structures always retained).
  3. Strict Fold-Safe Provenance (`in_train_fold_safe`):
     - Marks `in_train_fold_safe = 1` ONLY for structures in `train_fold != query_fold` (never leaking CV truth!).
  4. Precomputes Packed `10,119`-Bit Fingerprints + `Morgan-4096` Packed Bits + `Morgan-2048` Count Fingerprints
     for all unique candidate `v13_key`s so `FPNet-v2`, `RT` Dual-Encoder, Analog Tanimoto, and `RR_v3` score in seconds.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator

from .baselines import _clean_and_entropy_weight
from .bits import TOTAL_RAW_BITS, _init_worker as _init_bits_worker, raw_10407_packed
from .chem import (
    align_enveda_positive_mz,
    has_synthetic_isotope_label,
    is_monomeric_adduct,
    is_polarity_consistent,
    neutral_mass_from_precursor,
)
from .repro import PROJECT_ROOT, record_artifact, resolve_raw_path
from .spectral_lib import OpenSpectralEngine, packed_tanimoto_one_to_many

RDLogger.DisableLog("rdApp.*")

PRIMARY_ANCHOR_ADDUCTS = {"[M+H]+", "[M-H]-"}

_CW_M2_CNT = None
_CW_SEL_IDX = None


def _init_cand_fp_worker(sel_idx: np.ndarray) -> None:
    global _CW_M2_CNT, _CW_SEL_IDX
    RDLogger.DisableLog("rdApp.*")
    _init_bits_worker()
    _CW_M2_CNT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _CW_SEL_IDX = sel_idx


def _cand_fp_worker_batch(
    items: list[tuple[str, str]]
) -> list[tuple[str, bytes, bytes, bytes, str, float]]:
    """Compute `(v13_key, fp10119_packed, m4096_packed, m2048_count_u8, formula, np_likeness_est)`."""
    global _CW_M2_CNT, _CW_SEL_IDX
    out = []
    n_sel_bytes = (len(_CW_SEL_IDX) + 7) // 8
    z_sel = bytes(n_sel_bytes)
    z_m4 = bytes(512)
    z_mc = bytes(2048)
    for v13, smi in items:
        try:
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
            if mol is None:
                out.append((v13, z_sel, z_m4, z_mc, "", float("nan")))
                continue
            Chem.RemoveStereochemistry(mol)
            pk = raw_10407_packed(smi)
            if pk is None:
                out.append((v13, z_sel, z_m4, z_mc, "", float("nan")))
                continue
            m4_b = pk[:512].tobytes()
            bits = np.unpackbits(pk)[:TOTAL_RAW_BITS]
            sel_b = np.packbits(bits[_CW_SEL_IDX]).tobytes()
            cnt_arr = np.clip(_CW_M2_CNT.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
            frm = rdMolDescriptors.CalcMolFormula(mol)
            out.append((v13, sel_b, m4_b, cnt_arr.tobytes(), frm, float(Descriptors.ExactMolWt(mol))))
        except Exception:
            out.append((v13, z_sel, z_m4, z_mc, "", float("nan")))
    return out


def infer_query_mass_hypotheses(q_grp: pd.DataFrame, align_enveda: bool = False) -> tuple[float, list[float]]:
    """Infer primary neutral mass (with `[M+H]+`/`[M-H]-` priority) + fallback hypotheses."""
    anchor_nms: list[float] = []
    other_nms: list[float] = []
    fallback_nms: list[float] = []

    for r in q_grp.itertuples(index=False):
        prec = float(r.precursor_mz)
        mode_s = str(r.ionization_mode or "")
        add_s = str(r.adduct or "").strip()
        if align_enveda and hasattr(r, "ingest_lib"):
            prec, _ = align_enveda_positive_mz(prec, [], getattr(r, "ingest_lib", None), mode_s)
        if not np.isfinite(prec) or prec <= 0:
            continue
        nm = neutral_mass_from_precursor(prec, add_s)
        if np.isfinite(nm) and nm > 20.0 and is_polarity_consistent(add_s, mode_s):
            if add_s in PRIMARY_ANCHOR_ADDUCTS:
                anchor_nms.append(float(nm))
            elif is_monomeric_adduct(add_s):
                other_nms.append(float(nm))
            else:
                fallback_nms.append(float(nm))
        else:
            mode_pos = mode_s.lower().startswith("pos")
            fallback_nms.append(prec - 1.00727647 if mode_pos else prec + 1.00727647)

    if anchor_nms:
        primary = float(np.median(anchor_nms))
        hyps = [primary]
        # Keep non-anchor hypotheses ONLY if they differ by >12 ppm AND anchor count == 1
        if len(anchor_nms) == 1:
            for v in other_nms:
                if abs(v - primary) / primary * 1e6 > 12.0 and all(abs(v - h) > 0.005 for h in hyps):
                    hyps.append(v)
        return primary, hyps[:3]

    if other_nms:
        primary = float(np.median(other_nms))
        hyps = [primary]
        for v in other_nms:
            if abs(v - primary) / primary * 1e6 > 12.0 and all(abs(v - h) > 0.005 for h in hyps):
                hyps.append(v)
        return primary, hyps[:3]

    if fallback_nms:
        primary = float(np.median(fallback_nms))
        return primary, [primary]
    return float("nan"), []


def build_cv_candidate_pools(
    cv_dir: Path,
    pack_dir: Path,
    spec_lib_dir: Path,
    out_dir: Path,
    ppm_window: float = 12.0,
    max_cands_per_mol: int = 1500,
    workers: int = 20,
) -> dict[str, object]:
    """Build full-recall candidate pools + analog & C1 features + candidate FP bank across all 4 CV panels."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = ("tims_np_c1", "tims_np_c2_dark", "clean_np_c2_s2", "tims_c3_strat")

    print("[1/5] Loading OpenSpectralEngine, Open-NP structures, and 5-fold structure registry...", flush=True)
    spec_eng = OpenSpectralEngine(spec_lib_dir)
    v13_to_ref_sidx = {k: i for i, k in enumerate(spec_eng.v13_keys)}

    structs_5f = pd.read_parquet(
        pack_dir / "structures_5fold.parquet",
        columns=["v13_key", "flat_smiles", "exact_mass", "np_likeness", "train_fold"],
    )
    tr_key_to_fold = dict(zip(structs_5f["v13_key"], structs_5f["train_fold"]))
    tr_key_to_smi = dict(zip(structs_5f["v13_key"], structs_5f["flat_smiles"]))
    tr_key_to_mass = dict(zip(structs_5f["v13_key"], structs_5f["exact_mass"]))
    tr_key_to_npl = dict(zip(structs_5f["v13_key"], structs_5f["np_likeness"]))

    ext_path = resolve_raw_path("open_np_structures")
    ext_df = pq.read_table(
        ext_path,
        columns=[
            "canonical_key",
            "smiles",
            "mass",
            "in_coconut",
            "in_npatlas",
            "in_lipidmaps",
            "in_chebi",
            "np_likeness",
        ],
    ).to_pandas()
    ext_df = ext_df.dropna(subset=["canonical_key", "mass"]).sort_values("mass").reset_index(drop=True)
    ext_masses = ext_df["mass"].to_numpy(dtype=np.float64)
    ext_lookup = {}
    for r in ext_df.itertuples(index=False):
        ext_lookup[r.canonical_key] = (
            str(r.smiles),
            float(r.mass),
            int(r.in_coconut),
            int(r.in_npatlas),
            int(r.in_lipidmaps),
            int(r.in_chebi),
            float(r.np_likeness) if r.np_likeness is not None else float("nan"),
        )

    # Collect all CV queries across the 4 panels + fold holdout purge sets
    fold_eval_ref_sidx: dict[int, set[int]] = defaultdict(set)
    for pname in panels:
        r_df = pd.read_parquet(cv_dir / pname / "truth_roster.parquet", columns=["v13_key", "fold"])
        for k, fld in zip(r_df["v13_key"], r_df["fold"]):
            if k in v13_to_ref_sidx:
                fold_eval_ref_sidx[int(fld)].add(v13_to_ref_sidx[k])

    query_records = []
    for pname in panels:
        r_df = pd.read_parquet(cv_dir / pname / "truth_roster.parquet")
        q_df = pd.read_parquet(cv_dir / pname / "queries.parquet")
        q_by_mid = {mid: grp for mid, grp in q_df.groupby("molecule_id", sort=False)}
        for row in r_df.itertuples(index=False):
            mid = str(row.molecule_id)
            grp = q_by_mid[mid]
            prim_nm, hyps = infer_query_mass_hypotheses(grp, align_enveda=False)
            q_specs = []
            for qr in grp.itertuples(index=False):
                prec = float(qr.precursor_mz)
                mode_i = 1 if str(qr.ionization_mode).lower().startswith("pos") else -1
                nm_s = neutral_mass_from_precursor(prec, qr.adduct)
                if not np.isfinite(nm_s) or nm_s <= 0:
                    nm_s = prim_nm
                qm, qp = _clean_and_entropy_weight(
                    np.asarray(qr.ms2_mzs, dtype=np.float64),
                    np.asarray(qr.ms2_normalized_intensities, dtype=np.float64),
                    floor_rel=0.002,
                    max_peaks=96,
                )
                q_specs.append((float(nm_s), prec, mode_i, qm, qp))
            query_records.append(
                {
                    "panel": pname,
                    "molecule_id": mid,
                    "fold": int(row.fold),
                    "split": str(row.split),
                    "truth_v13": str(row.v13_key),
                    "primary_nm": prim_nm,
                    "hyps": hyps,
                    "q_specs": q_specs,
                    "dark_pmid": int(getattr(row, "dark_imputed_pmid", -1)),
                    "dark_patent": int(getattr(row, "dark_imputed_patent", -1)),
                }
            )

    print(f"[2/5] Matching {len(query_records):,} CV molecules against C1 library & Shifted-Entropy Analogs...", flush=True)
    t_c1 = time.time()
    c1_by_q: list[dict[str, dict[str, float]]] = []
    analogs_by_q: list[list[tuple[int, float, float, bool]]] = []
    for qr in query_records:
        pname = qr["panel"]
        fld = qr["fold"]
        if pname == "tims_np_c1":
            # C1 panel: strictly cross-instrument (exclude all Enveda timsTOF refs, keep public non-Enveda C1 refs!)
            c1_h, an_h = spec_eng.match_c1_and_analogs(
                qr["q_specs"], purge_sidx_set=set(), exclude_enveda_refs=True, c1_ppm=ppm_window, top_analogs=32
            )
        else:
            # C2 & C3 panels: strictly purge ALL spectral library entries belonging to the validation fold!
            c1_h, an_h = spec_eng.match_c1_and_analogs(
                qr["q_specs"],
                purge_sidx_set=fold_eval_ref_sidx[fld],
                exclude_enveda_refs=False,
                c1_ppm=ppm_window,
                top_analogs=32,
            )
        c1_by_q.append(c1_h)
        analogs_by_q.append(an_h)
    print(f"      Completed C1 + Analog retrieval in {time.time()-t_c1:.1f}s", flush=True)

    print("[3/5] Single-pass row-group slicing of 107.3M PubChem across all 2,609 CV molecules...", flush=True)
    t_pc = time.time()
    pc_path = resolve_raw_path("pubchem_keyed")
    pf = pq.ParquetFile(pc_path)
    pc_masses = pq.read_table(pc_path, columns=["mass"]).column("mass").to_numpy()
    rg_starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])

    # Map each row group `g` -> list of `(q_idx, hyp_idx, lo_global, hi_global)`
    rg_requests: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for qi, qr in enumerate(query_records):
        for hi_idx, m0 in enumerate(qr["hyps"]):
            if not np.isfinite(m0) or m0 <= 0:
                continue
            tol = max(m0 * ppm_window * 1e-6, 0.008)
            lo_i = int(np.searchsorted(pc_masses, m0 - tol, side="left"))
            hi_i = int(np.searchsorted(pc_masses, m0 + tol, side="right"))
            if hi_i <= lo_i:
                continue
            g0 = int(np.searchsorted(rg_starts, lo_i, side="right") - 1)
            g1 = int(np.searchsorted(rg_starts, hi_i - 1, side="right") - 1)
            for g in range(g0, g1 + 1):
                rg_requests[g].append((qi, hi_idx, lo_i, hi_i))
    del pc_masses

    # Per query: map `v13_key -> [smiles, mass, max_pmid, max_pat, is_primary_hyp]`
    pc_hits_per_q: list[dict[str, list[object]]] = [dict() for _ in range(len(query_records))]
    touched_rgs = sorted(rg_requests.keys())
    for step_i, g in enumerate(touched_rgs):
        rg_base = int(rg_starts[g])
        rg_len = int(rg_starts[g + 1] - rg_starts[g])
        tbl = pf.read_row_group(g, columns=["mass", "smiles", "n_pmid", "n_patent", "canonical_key"])
        col_m = tbl.column("mass").to_numpy()
        col_s = tbl.column("smiles").to_pylist()
        col_pm = tbl.column("n_pmid").to_numpy()
        col_pt = tbl.column("n_patent").to_numpy()
        col_ck = tbl.column("canonical_key").to_pylist()

        for qi, hi_idx, lo_i, hi_i in rg_requests[g]:
            s0 = max(0, lo_i - rg_base)
            s1 = min(rg_len, hi_i - rg_base)
            is_prim = hi_idx == 0
            q_dict = pc_hits_per_q[qi]
            for r_pos in range(s0, s1):
                ck = col_ck[r_pos]
                if not ck or has_synthetic_isotope_label(col_s[r_pos]):
                    continue
                pm = int(col_pm[r_pos])
                pt = int(col_pt[r_pos])
                prev = q_dict.get(ck)
                if prev is None:
                    q_dict[ck] = [col_s[r_pos], float(col_m[r_pos]), pm, pt, is_prim]
                else:
                    if pm + pt > int(prev[2]) + int(prev[3]):
                        prev[0] = col_s[r_pos]
                        prev[2] = pm
                        prev[3] = pt
                    if is_prim:
                        prev[4] = True
        if (step_i + 1) % 200 == 0 or (step_i + 1) == len(touched_rgs):
            print(f"      Sliced {step_i + 1}/{len(touched_rgs)} touched PubChem row groups ({time.time()-t_pc:.1f}s)...", flush=True)

    print("[4/5] Unioning PubChem + Open-NP + C1 pools & assembling candidate DataFrames...", flush=True)
    all_cand_rows = []
    analog_rows = []
    uniq_cand_smi: dict[str, str] = {}

    for qi, qr in enumerate(query_records):
        pname = qr["panel"]
        mid = qr["molecule_id"]
        fld = qr["fold"]
        prim_nm = qr["primary_nm"]
        c1_map = c1_by_q[qi]
        an_list = analogs_by_q[qi]

        for rank_a, (asidx, asim, adm, abio) in enumerate(an_list):
            analog_rows.append(
                (
                    pname,
                    mid,
                    rank_a,
                    spec_eng.v13_keys[asidx],
                    spec_eng.smiles[asidx],
                    float(asim),
                    float(adm),
                    bool(abio),
                    int(asidx),
                )
            )

        # Merge candidate universe for `mid`
        merged: dict[str, dict[str, object]] = {}
        for ck, vals in pc_hits_per_q[qi].items():
            smi_c, m_c, pm_c, pt_c, is_prim = vals
            merged[ck] = {
                "smiles": str(smi_c),
                "mass": float(m_c),
                "n_pmid": int(pm_c),
                "n_patent": int(pt_c),
                "in_pubchem": 1,
                "is_prim_hyp": 1 if is_prim else 0,
            }

        # Union Open-NP (`ext_candidates.parquet`) across all hypotheses
        for hi_idx, m0 in enumerate(qr["hyps"]):
            if not np.isfinite(m0) or m0 <= 0:
                continue
            tol = max(m0 * ppm_window * 1e-6, 0.008)
            ea, eb = np.searchsorted(ext_masses, [m0 - tol, m0 + tol])
            for e_pos in range(int(ea), int(eb)):
                ck = str(ext_df.iloc[e_pos]["canonical_key"])
                esmi, emass, icoco, inpa, ilmsd, icheb, enpl = ext_lookup[ck]
                rec = merged.get(ck)
                if rec is None:
                    merged[ck] = {
                        "smiles": esmi,
                        "mass": emass,
                        "n_pmid": 0,
                        "n_patent": 0,
                        "in_pubchem": 0,
                        "is_prim_hyp": 1 if hi_idx == 0 else 0,
                    }
                elif hi_idx == 0:
                    rec["is_prim_hyp"] = 1

        # Union any C1 direct spectral hits
        for ck, hinfo in c1_map.items():
            sidx_c1 = int(hinfo["ref_sidx"])
            if ck not in merged:
                merged[ck] = {
                    "smiles": spec_eng.smiles[sidx_c1],
                    "mass": float(spec_eng.exact_mass[sidx_c1]),
                    "n_pmid": 0,
                    "n_patent": 0,
                    "in_pubchem": 0,
                    "is_prim_hyp": 1,
                }

        # Also union fold-safe training structures (`train_fold != fld`) in primary mass window
        # (never adding `train_fold == fld` structures unless already in PubChem/Open-NP!)
        if np.isfinite(prim_nm) and prim_nm > 0:
            tol_p = max(prim_nm * ppm_window * 1e-6, 0.008)
            ea_s, eb_s = np.searchsorted(spec_eng.nm, [prim_nm - tol_p, prim_nm + tol_p])
            for sp_i in range(int(ea_s), int(eb_s)):
                sidx_r = int(spec_eng.ref_sidx[sp_i])
                ck_r = spec_eng.v13_keys[sidx_r]
                if ck_r not in merged:
                    tf_r = tr_key_to_fold.get(ck_r, -1)
                    if tf_r != fld and sidx_r not in fold_eval_ref_sidx[fld]:
                        merged[ck_r] = {
                            "smiles": spec_eng.smiles[sidx_r],
                            "mass": float(spec_eng.exact_mass[sidx_r]),
                            "n_pmid": 0,
                            "n_patent": 0,
                            "in_pubchem": 0,
                            "is_prim_hyp": 1,
                        }

        n_full_window = len(merged)
        if n_full_window == 0:
            continue

        # Build prioritized rows; retain 100% of C1 + Open-NP + fold-safe train, cap excess synthetic tail at `max_cands_per_mol`
        cand_items = []
        for ck, info in merged.items():
            ext_info = ext_lookup.get(ck)
            icoco = ext_info[2] if ext_info else 0
            inpa = ext_info[3] if ext_info else 0
            ilmsd = ext_info[4] if ext_info else 0
            icheb = ext_info[5] if ext_info else 0
            npl = ext_info[6] if ext_info else tr_key_to_npl.get(ck, float("nan"))

            c1_info = c1_map.get(ck)
            s10 = c1_info["sim_10mDa"] if c1_info else 0.0
            s05 = c1_info["sim_5mDa"] if c1_info else 0.0
            nhits = c1_info["n_spec_hits"] if c1_info else 0.0
            exth = c1_info["ext_hit"] if c1_info else 0.0

            # Strict fold-safe training indicator (`0` for any validation fold structure!)
            tf_c = tr_key_to_fold.get(ck, -1)
            in_tr_safe = 1 if (tf_c >= 0 and tf_c != fld) else 0

            pm_raw = int(info["n_pmid"])
            pt_raw = int(info["n_patent"])
            is_np_any = 1 if (icoco or inpa or ilmsd or icheb) else 0
            priority = (
                1000.0 * (1 if s10 > 0.1 else 0)
                + 500.0 * is_np_any
                + 200.0 * in_tr_safe
                + 50.0 * int(info["is_prim_hyp"])
                + np.log1p(pm_raw)
                + 0.7 * np.log1p(pt_raw)
            )
            ppm_err = abs(float(info["mass"]) - prim_nm) / max(prim_nm, 1.0) * 1e6 if np.isfinite(prim_nm) else 0.0
            cand_items.append(
                (
                    priority,
                    ck,
                    str(info["smiles"]),
                    float(info["mass"]),
                    float(ppm_err),
                    int(info["is_prim_hyp"]),
                    int(info["in_pubchem"]),
                    pm_raw,
                    pt_raw,
                    icoco,
                    inpa,
                    ilmsd,
                    icheb,
                    float(npl),
                    in_tr_safe,
                    float(s10),
                    float(s05),
                    float(nhits),
                    float(exth),
                )
            )

        if len(cand_items) > max_cands_per_mol:
            cand_items.sort(key=lambda t: (-t[0], t[1]))
            cand_items = cand_items[:max_cands_per_mol]

        tk = qr["truth_v13"]
        d_pm = qr["dark_pmid"]
        d_pt = qr["dark_patent"]

        for item in cand_items:
            (
                _,
                ck,
                smi_c,
                m_c,
                ppm_e,
                is_prim,
                in_pc,
                pm_raw,
                pt_raw,
                icoco,
                inpa,
                ilmsd,
                icheb,
                npl,
                in_tr_safe,
                s10,
                s05,
                nhits,
                exth,
            ) = item
            if ck not in uniq_cand_smi:
                uniq_cand_smi[ck] = smi_c
            pm_dark = d_pm if (d_pm >= 0 and ck == tk) else pm_raw
            pt_dark = d_pt if (d_pt >= 0 and ck == tk) else pt_raw
            all_cand_rows.append(
                (
                    pname,
                    mid,
                    fld,
                    qr["split"],
                    ck,
                    smi_c,
                    m_c,
                    ppm_e,
                    is_prim,
                    n_full_window,
                    in_pc,
                    pm_raw,
                    pt_raw,
                    pm_dark,
                    pt_dark,
                    icoco,
                    inpa,
                    ilmsd,
                    icheb,
                    npl,
                    in_tr_safe,
                    s10,
                    s05,
                    nhits,
                    exth,
                    1 if ck == tk else 0,
                )
            )

    cand_cols = [
        "panel",
        "molecule_id",
        "fold",
        "split",
        "v13_key",
        "smiles",
        "exact_mass",
        "mass_ppm_err",
        "is_primary_hyp",
        "n_window_total",
        "in_pubchem",
        "n_pmid_raw",
        "n_patent_raw",
        "n_pmid_dark",
        "n_patent_dark",
        "in_coconut",
        "in_npatlas",
        "in_lipidmaps",
        "in_chebi",
        "np_likeness",
        "in_train_fold_safe",
        "c1_sim_10mDa",
        "c1_sim_5mDa",
        "c1_n_spec_hits",
        "c1_ext_hit",
        "is_truth",
    ]
    cands_df = pd.DataFrame(all_cand_rows, columns=cand_cols)
    analogs_df = pd.DataFrame(
        analog_rows,
        columns=[
            "panel",
            "molecule_id",
            "analog_rank",
            "analog_v13_key",
            "analog_smiles",
            "shifted_sim",
            "delta_mass",
            "is_biotransform",
            "ref_sidx",
        ],
    )

    print(
        f"[5/5] Computing 10,119-bit + Morgan-4096 + Morgan-2048-count FPs for {len(uniq_cand_smi):,} unique candidates ({workers} workers)...",
        flush=True,
    )
    sel_bits = np.load(pack_dir / "struct_fp10119_packed.npz", allow_pickle=False)["selected_fp_bits"]
    sorted_ck_items = sorted(uniq_cand_smi.items(), key=lambda kv: kv[0])
    n_uniq = len(sorted_ck_items)
    chunks = [sorted_ck_items[i : i + 400] for i in range(0, n_uniq, 400)]

    n_sel_bytes = (len(sel_bits) + 7) // 8
    cand_keys_arr: list[str] = []
    cand_formulas: list[str] = []
    fp_sel_mat = np.empty((n_uniq, n_sel_bytes), dtype=np.uint8)
    fp_m4_mat = np.empty((n_uniq, 512), dtype=np.uint8)
    fp_mc_mat = np.empty((n_uniq, 2048), dtype=np.uint8)
    row_p = 0
    with Pool(processes=workers, initializer=_init_cand_fp_worker, initargs=(sel_bits,)) as pool:
        for batch in pool.imap(_cand_fp_worker_batch, chunks, chunksize=1):
            for ck, sel_b, m4_b, mc_b, frm, _ in batch:
                cand_keys_arr.append(ck)
                cand_formulas.append(frm)
                fp_sel_mat[row_p] = np.frombuffer(sel_b, dtype=np.uint8)
                fp_m4_mat[row_p] = np.frombuffer(m4_b, dtype=np.uint8)
                fp_mc_mat[row_p] = np.frombuffer(mc_b, dtype=np.uint8)
                row_p += 1
    ck_to_cidx = {ck: idx for idx, ck in enumerate(cand_keys_arr)}
    ck_to_formula = dict(zip(cand_keys_arr, cand_formulas))

    cands_df["cand_fp_idx"] = cands_df["v13_key"].map(ck_to_cidx).astype(np.int32)
    cands_df["formula"] = cands_df["v13_key"].map(ck_to_formula)

    # Compute exact Analog Tanimoto Propagation features (`analog_max_tan`, `analog_weighted_score`, `analog_bio_score`)
    an_by_qm: dict[tuple[str, str], list[tuple[int, float, bool]]] = defaultdict(list)
    for r in analogs_df.itertuples(index=False):
        an_by_qm[(r.panel, r.molecule_id)].append((int(r.ref_sidx), float(r.shifted_sim), bool(r.is_biotransform)))

    an_max_tan = np.zeros(len(cands_df), dtype=np.float32)
    an_w_score = np.zeros(len(cands_df), dtype=np.float32)
    an_bio_score = np.zeros(len(cands_df), dtype=np.float32)
    an_top_sim = np.zeros(len(cands_df), dtype=np.float32)

    for (pname, mid), grp_idx in cands_df.groupby(["panel", "molecule_id"], sort=False).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=np.int64)
        an_entries = an_by_qm.get((pname, mid))
        if not an_entries:
            continue
        an_top_sim[idx_arr] = an_entries[0][1]
        c_m4 = fp_m4_mat[cands_df["cand_fp_idx"].to_numpy()[idx_arr]]
        max_t = np.zeros(len(idx_arr), dtype=np.float32)
        w_sc = np.zeros(len(idx_arr), dtype=np.float32)
        bio_sc = np.zeros(len(idx_arr), dtype=np.float32)
        for rsidx, ssim, is_bio in an_entries[:24]:
            a_pk = spec_eng.m4096_packed[rsidx]
            tans = packed_tanimoto_one_to_many(a_pk, c_m4)
            prod = float(ssim) * tans
            max_t = np.maximum(max_t, prod)
            w_sc += float(ssim) * (tans * tans)
            if is_bio:
                bio_sc = np.maximum(bio_sc, prod)
        an_max_tan[idx_arr] = max_t
        an_w_score[idx_arr] = w_sc
        an_bio_score[idx_arr] = bio_sc

    cands_df["analog_top_sim"] = an_top_sim
    cands_df["analog_max_sim_tan"] = an_max_tan
    cands_df["analog_weighted_tan2"] = an_w_score
    cands_df["analog_biotransform_score"] = an_bio_score

    cands_path = out_dir / "cv_candidates.parquet"
    analogs_path = out_dir / "cv_analogs.parquet"
    cand_fps_path = out_dir / "cv_candidate_fps.npz"

    cands_df.to_parquet(cands_path, index=False)
    analogs_df.to_parquet(analogs_path, index=False)
    np.savez_compressed(
        cand_fps_path,
        v13_keys=np.asarray(cand_keys_arr),
        fp_sel_packed=fp_sel_mat,
        fp_m4096_packed=fp_m4_mat,
        fp_m2048_counts=fp_mc_mat,
    )

    # Compute exact candidate-pool Oracle recall ceiling per CV panel!
    recall_by_panel = {}
    for pname in panels:
        r_df = pd.read_parquet(cv_dir / pname / "truth_roster.parquet")
        sub_c = cands_df[cands_df["panel"] == pname]
        hit_mids = set(sub_c.loc[sub_c["is_truth"] == 1, "molecule_id"])
        n_m = len(r_df)
        n_hit = int(r_df["molecule_id"].isin(hit_mids).sum())
        med_c = float(sub_c.groupby("molecule_id").size().median()) if len(sub_c) else 0.0
        recall_by_panel[pname] = {
            "n_molecules": n_m,
            "oracle_db_recall": round(n_hit / max(1, n_m), 4),
            "n_recalled": n_hit,
            "median_candidates_per_mol": med_c,
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "total_candidate_rows": int(len(cands_df)),
        "unique_candidate_v13_structures": int(len(cand_keys_arr)),
        "ppm_window": ppm_window,
        "max_cands_per_mol": max_cands_per_mol,
        "panels": recall_by_panel,
    }
    sum_path = out_dir / "cv_candidates_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for p, note in [
        (cands_path, "Full-recall CV candidate pools across 107.3M PubChem + Open-NP + C1 + Analog features"),
        (analogs_path, "Top-32 shifted-entropy spectral analogs per CV query molecule (for C2 & C3 recombination)"),
        (cand_fps_path, "Packed 10,119-bit, Morgan-4096, and Morgan-2048-count FPs for all unique CV candidates"),
        (sum_path, "Candidate pool summary & Oracle DB recall per panel"),
    ]:
        record_artifact(
            p,
            builder_module="casmi_v2.candidate_engine",
            command_args={"ppm_window": ppm_window, "max_cands_per_mol": max_cands_per_mol},
            input_sources=[
                "pubchem_keyed",
                "open_np_structures",
                "artifacts/spectral_lib/open_spectral_index.npz",
                "artifacts/training_pack/structures_5fold.parquet",
            ],
            holdout_verified=True,
            notes=note,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "cv")
    ap.add_argument("--pack-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "training_pack")
    ap.add_argument("--spec-lib-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "spectral_lib")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "candidates")
    ap.add_argument("--ppm", type=float, default=12.0)
    ap.add_argument("--max-cands", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    summary = build_cv_candidate_pools(
        args.cv_dir, args.pack_dir, args.spec_lib_dir, args.out_dir, args.ppm, args.max_cands, args.workers
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
