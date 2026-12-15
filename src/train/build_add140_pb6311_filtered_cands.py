#!/usr/bin/env python3
"""Addendum 140 Stage-2: Build PB6311 + Beam-RRF filtered multi-FM de novo candidate pool across all 4 OOF folds.

Reads top-64 beams from:
  - 2m: npspec_2600k + long10_3296k (ALREADY in v10-assets-v1, ZERO extra weights)
  - 3m: npspec_2600k + long10_3296k + t7 (r316/teacher.pt, ALREADY mounted, ZERO extra weights)
  - 4m: npspec_2600k + long10_3296k + t7 + long9_1950k

Deduplicates against existing v8_v7pb3_oof961.parquet C3 union using official tautomer-canonicalized v13_key,
ranks new candidates using strictly held-out fold-k PB6311 (pb6311_z_oof961_4f.npz) + multi-model beam RRF,
prints exact STRICT_UNSEEN_558 recall survival at K=8/12/16/20/24/all, and writes:
  add140_new_cands_oof961_4f.parquet
Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
PDIR = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/oof_bench/panels"
BDIR = C7 / "add140_beams_4f"
V9B_DIR = C7 / "kaggle_stage/ds_casmi_clean_v9b_assets_v1"

for _p in (str(V9B_DIR), str(C7 / "ver30_clean7"), str(C7)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v9_unified_cell3 as v9c  # noqa: E402
import ver30_clean_infer as vi  # noqa: E402

FOLDS = (0, 1, 3, 4)
ALL_MODELS = ("npspec", "long10", "t7", "long9")
SUBSETS = {
    "2m": ("npspec", "long10"),
    "3m": ("npspec", "long10", "t7"),
    "4m": ("npspec", "long10", "t7", "long9"),
}


def _z_arr(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return a
    fin = np.isfinite(a)
    if not fin.any():
        return np.zeros_like(a)
    mu = float(np.mean(a[fin]))
    sd = float(np.std(a[fin]))
    if sd < 1e-9:
        return np.zeros_like(a)
    out = np.where(fin, (a - mu) / sd, 0.0)
    return np.clip(out, -4.0, 4.0)


def main() -> int:
    t0 = time.perf_counter()
    for mod in ALL_MODELS:
        for fk in FOLDS:
            p = BDIR / f"{mod}_b64_f{fk}.json"
            assert p.is_file(), f"Missing beam json: {p}"

    f3d = set(json.loads((C7 / "l11_f3fold3d_seen_keys.json").read_text()))
    ans_k: dict[str, str] = {}
    tmap: dict[str, str] = {}
    fmap: dict[str, int] = {}
    umids: set[str] = set()
    for fk in FOLDS:
        for r in pd.read_csv(PDIR / f"joint_oof_tims_f{fk}_answers.csv").itertuples(index=False):
            m = str(r.molecule_id)
            tmap[m] = str(r.source_tag)
            fmap[m] = fk
            k14 = str(getattr(r, "v13_key", None) or getattr(r, "inchikey14", "")).strip().upper()[:14]
            ans_k[m] = k14
            if k14 not in f3d:
                umids.add(m)

    v8 = pd.read_parquet(C7 / "v8_v7pb3_oof961.parquet", columns=["fold", "regime", "molecule_id", "v13_key", "y"])
    v8c = v8[v8["regime"] == "C3"]
    base_hit: set[str] = set()
    exist_keys_by_m: dict[str, set[str]] = {}
    for (_, m), g in v8c.groupby(["fold", "molecule_id"], sort=False):
        ms = str(m)
        if g["y"].max() > 0.5:
            base_hit.add(ms)
        exist_keys_by_m[ms] = {str(k).upper()[:14] for k in g["v13_key"].tolist()}

    # Load strictly held-out fold-k PB6311 vectors
    pbz = np.load(C7 / "pb6311_z_oof961_4f.npz", allow_pickle=True)
    pb_ens_vec: dict[str, np.ndarray] = {}
    for i, m in enumerate(pbz["molecule_id"].tolist()):
        z_e = (
            pbz["z_pk"][i].astype(np.float32)
            + pbz["z_dr"][i].astype(np.float32)
            + pbz["z_fp2"][i].astype(np.float32)
        ) / 3.0
        pb_ens_vec[str(m)] = z_e
    print(f"[load] ans={len(ans_k)} unseen={len(umids)} pb_vecs={len(pb_ens_vec)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Load all beam JSONs and gather unique SMILES
    # raw_beams[mod][m] = list of (rank_1based, smi) up to 64
    raw_beams: dict[str, dict[str, list[tuple[int, str]]]] = {mod: {} for mod in ALL_MODELS}
    all_raw_smis: set[str] = set()
    for mod in ALL_MODELS:
        for fk in FOLDS:
            obj = json.loads((BDIR / f"{mod}_b64_f{fk}.json").read_text())
            mols = obj.get("molecules") or obj
            for m, rec in mols.items():
                ms = str(m)
                if ms not in ans_k:
                    continue
                lst = []
                for idx, s in enumerate((rec.get("ranked") or [])[:64], start=1):
                    if isinstance(s, str) and s.strip():
                        ss = s.strip()
                        lst.append((idx, ss))
                        all_raw_smis.add(ss)
                raw_beams[mod][ms] = lst
    print(f"[beams] loaded 4 models x 4 folds, unique raw SMILES={len(all_raw_smis):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Canonicalize all unique SMILES once with official tautomer-canonicalized v13_key
    v13_cache: dict[str, str] = {}
    vi.parallel_official_taut1000(sorted(all_raw_smis), v13_cache, workers=8)
    valid_v13 = sum(1 for v in v13_cache.values() if v)
    print(f"[taut1000] canonicalized {valid_v13:,}/{len(all_raw_smis):,} valid v13_keys ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Build per-molecule deduplicated new candidate pools across ALL 4 models
    # mol_new[ms][vk14] = {"smi": best_smi, "ranks": {mod: best_rank_in_mod}}
    mol_new: dict[str, dict[str, dict]] = {}
    unique_new_smis: set[str] = set()
    for ms in ans_k:
        ex = exist_keys_by_m.get(ms, set())
        d: dict[str, dict] = {}
        for mod in ALL_MODELS:
            seen_mod: set[str] = set()
            for rk, smi in raw_beams[mod].get(ms, []):
                vk = v13_cache.get(smi, "")
                if not vk:
                    continue
                vk14 = vk.upper()[:14]
                if vk14 in ex or vk14 in seen_mod:
                    continue
                seen_mod.add(vk14)
                ent = d.get(vk14)
                if ent is None:
                    d[vk14] = {"vk": vk, "smi": smi, "best_rk_any": rk, "ranks": {mod: rk}}
                else:
                    ent["ranks"][mod] = rk
                    if rk < ent["best_rk_any"]:
                        ent["best_rk_any"] = rk
                        ent["smi"] = smi
        mol_new[ms] = d
        for ent in d.values():
            unique_new_smis.add(ent["smi"])

    tot_new_4m = sum(len(d) for d in mol_new.values())
    print(f"[dedup] total new unique (mol, v13_key) across 4m = {tot_new_4m:,} (unique SMILES={len(unique_new_smis):,}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Compute FP6311 once for all unique new representative SMILES
    smi_list = sorted(unique_new_smis)
    fp_mat, fp_ok = v9c._compute_fp6311_from_smiles(smi_list)
    smi_to_fp = {s: fp_mat[i].astype(np.float32) for i, s in enumerate(smi_list) if fp_ok[i]}
    print(f"[fp6311] computed {len(smi_to_fp):,}/{len(smi_list):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Score every new candidate per molecule with strictly held-out fold-k PB6311_ens
    # and rank within each subset (2m, 3m, 4m)
    bu = base_hit & umids
    out_rows: list[dict] = []

    # Track hits for recall audit: hits[sub_name][method][K] = set of newly hit unseen mids
    ks_audit = (8, 12, 16, 20, 24, 9999)
    methods = ("rrf", "pb", "pb_rrf06")
    audit_hits = {sn: {mt: {k: set() for k in ks_audit} for mt in methods} for sn in SUBSETS}

    for ms in sorted(ans_k.keys()):
        fk = fmap[ms]
        tgt = ans_k[ms]
        is_u = ms in umids
        d = mol_new[ms]
        if not d:
            continue
        vks = list(d.keys())
        z_v = pb_ens_vec[ms]
        B = np.zeros((len(vks), 6311), dtype=np.float32)
        for i, vk14 in enumerate(vks):
            fv = smi_to_fp.get(d[vk14]["smi"])
            if fv is not None:
                B[i] = fv
        pb_scores = (B @ z_v).astype(np.float64)
        pb_map = {vk14: float(pb_scores[i]) for i, vk14 in enumerate(vks)}

        # Compute per-subset ranks
        sub_ranks: dict[str, dict[str, dict[str, int]]] = {}
        sub_meta: dict[str, dict[str, tuple[int, int]]] = {}
        for sn, mods in SUBSETS.items():
            cand_vks = [vk14 for vk14 in vks if any(m in d[vk14]["ranks"] for m in mods)]
            if not cand_vks:
                sub_ranks[sn] = {mt: {} for mt in methods}
                sub_meta[sn] = {}
                continue
            pb_a = np.array([pb_map[vk14] for vk14 in cand_vks], dtype=np.float64)
            rrf_a = np.array(
                [sum(1.0 / (d[vk14]["ranks"][m] + 6.0) for m in mods if m in d[vk14]["ranks"]) for vk14 in cand_vks],
                dtype=np.float64,
            )
            sel_a = _z_arr(pb_a) + 0.6 * _z_arr(rrf_a)
            ord_rrf = np.argsort(-rrf_a, kind="stable")
            ord_pb = np.argsort(-pb_a, kind="stable")
            ord_sel = np.argsort(-sel_a, kind="stable")
            rk_rrf = {cand_vks[i]: r for r, i in enumerate(ord_rrf, start=1)}
            rk_pb = {cand_vks[i]: r for r, i in enumerate(ord_pb, start=1)}
            rk_sel = {cand_vks[i]: r for r, i in enumerate(ord_sel, start=1)}
            sub_ranks[sn] = {"rrf": rk_rrf, "pb": rk_pb, "pb_rrf06": rk_sel}
            sub_meta[sn] = {
                vk14: (
                    sum(1 for m in mods if m in d[vk14]["ranks"]),
                    min(d[vk14]["ranks"][m] for m in mods if m in d[vk14]["ranks"]),
                )
                for vk14 in cand_vks
            }
            if is_u and tgt in d and any(m in d[tgt]["ranks"] for m in mods):
                for mt, rk_d in (("rrf", rk_rrf), ("pb", rk_pb), ("pb_rrf06", rk_sel)):
                    r_t = rk_d[tgt]
                    for k in ks_audit:
                        if r_t <= k:
                            audit_hits[sn][mt][k].add(ms)

        # Keep union of (rk_sel <= 16 or rk_rrf <= 12) across 2m, 3m, 4m
        for vk14 in vks:
            r2p = sub_ranks["2m"]["pb_rrf06"].get(vk14, 9999)
            r3p = sub_ranks["3m"]["pb_rrf06"].get(vk14, 9999)
            r4p = sub_ranks["4m"]["pb_rrf06"].get(vk14, 9999)
            r2r = sub_ranks["2m"]["rrf"].get(vk14, 9999)
            r3r = sub_ranks["3m"]["rrf"].get(vk14, 9999)
            r4r = sub_ranks["4m"]["rrf"].get(vk14, 9999)
            if min(r2p, r3p, r4p) > 16 and min(r2r, r3r, r4r) > 12:
                continue
            n2, b2 = sub_meta["2m"].get(vk14, (0, 9999))
            n3, b3 = sub_meta["3m"].get(vk14, (0, 9999))
            n4, b4 = sub_meta["4m"].get(vk14, (0, 9999))
            out_rows.append({
                "fold": int(fk),
                "molecule_id": ms,
                "smiles": d[vk14]["smi"],
                "v13_key": d[vk14]["vk"],
                "y": 1 if (vk14 == tgt and tgt != "") else 0,
                "rk_2m_sel": int(r2p), "rk_3m_sel": int(r3p), "rk_4m_sel": int(r4p),
                "rk_2m_rrf": int(r2r), "rk_3m_rrf": int(r3r), "rk_4m_rrf": int(r4r),
                "rk_2m_pb": int(sub_ranks["2m"]["pb"].get(vk14, 9999)),
                "rk_3m_pb": int(sub_ranks["3m"]["pb"].get(vk14, 9999)),
                "rk_4m_pb": int(sub_ranks["4m"]["pb"].get(vk14, 9999)),
                "n_mod_2m": int(n2), "n_mod_3m": int(n3), "n_mod_4m": int(n4),
                "best_bm_rk_2m": int(b2), "best_bm_rk_3m": int(b3), "best_bm_rk_4m": int(b4),
                "pb_ens_new": float(pb_map[vk14]),
            })

    odf = pd.DataFrame(out_rows)
    out_p = C7 / "add140_new_cands_oof961_4f.parquet"
    odf.to_parquet(out_p, index=False)

    print(f"\n=== STRICT_UNSEEN_558 (n={len(umids)}) RECALL AUDIT (base l11+big316 = {len(bu)}/{len(umids)} = {len(bu)/len(umids):.4f}) ===", flush=True)
    for sn in ("2m", "3m", "4m"):
        print(f"\n--- Subset {sn} {SUBSETS[sn]} ---", flush=True)
        for mt in ("rrf", "pb", "pb_rrf06"):
            parts = []
            for k in ks_audit:
                hs = audit_hits[sn][mt][k] - bu
                tot = len(bu) + len(hs)
                lbl = "ALL" if k == 9999 else f"K={k:2d}"
                parts.append(f"{lbl}:{tot/len(umids):.4f}(+{len(hs):2d})")
            print(f"  {mt:9s} | " + " | ".join(parts), flush=True)
        # Slice & fold breakdown for pb_rrf06 K=16 and ALL
        for k in (12, 16, 9999):
            hs = audit_hits[sn]["pb_rrf06"][k] - bu
            f_br = " ".join(f"f{fk}:+{len(hs & {m for m in umids if fmap[m]==fk})}" for fk in FOLDS)
            by_t = {}
            for x in hs:
                by_t[tmap[x]] = by_t.get(tmap[x], 0) + 1
            lbl = "ALL" if k == 9999 else f"K={k:2d}"
            print(f"  [pb_rrf06 {lbl}] +{len(hs):2d} ({len(hs)/len(umids):+.4f}) | {f_br} | {by_t}", flush=True)

    print(
        f"\n[DONE] wrote {len(odf):,} union rows ({len(odf)/len(ans_k):.1f}/mol, y=1: {int(odf['y'].sum())}, "
        f"unseen y=1: {int(odf[odf['molecule_id'].isin(umids)]['y'].sum())}) to {out_p} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
