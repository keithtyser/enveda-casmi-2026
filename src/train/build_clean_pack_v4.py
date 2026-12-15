#!/usr/bin/env python3
"""Build 100% clean-room, reproducible `clean_pack_v4/` matching the exact 19-array schema of
`train_fiora_v2_bondcleave.py` & `train_isocross_v1_set_isomer.py` (ZERO `denovo_v4_pack` gap!):

Sources (100% competition train + direct licensed public libraries):
  1. `spectral_lib_trainonly/open_spectral_index.npz` + `open_spectral_structs.parquet`
     (274,195 pure competition `train.parquet` structs, 2,492,878 spectra, is_external==0,
      already electron-mass aligned — verified env_pos med +0.000173 Da, do NOT double-shift!).
  2. `extlib_v4_clean/clean_extlib_v4_strict_direct.npz`
     (100% direct public spectral libs: MSnLib, MassBank 2026.11, MoNA, BMDMS-scrubbed GNPS2,
      MULTIPLEX-SYNTHESIS-FILTERED, N-ACYL-DIPEPTIDES, LEAFBOT, REFRAME, ELIXDB, Ion Mobility,
      PHENOLICSDB, XANTHONES-DB, Endo Metabolites, ExpoLib 1.0, MultiMS2, non-GNPS Spectraverse).
  3. `npdb-bank-lotus260413-coconut202610.tsv` (pure LOTUS CC0 + COCONUT 2026-10 CC0 `mol_np_flag`).

Zero-leak guarantees:
  - Uses exact `DMITRII_PQ` 5-fold identity-disjoint assignment (+ `blake2b % 5` fallback),
    merging any `v13_key` / `raw_ik14` connected component to a single fold (0 cross-fold leaks!).
  - Masks `mol_fpnet_v9_folds = -1` for ALL `zero_leak_forbidden_keys.csv` + `oof_bench` alias-
    expanded `gban` (`ban_np250`, `ban_fardev`, `nonnp97_dev_half`) — note: `oof_961` folds
    `f{0,1,3,4}` stay assigned to their exact held-out fold `{0,1,3,4}` so fold `k` NEVER sees
    fold `k` molecules!
  - Prints aggregate counts ONLY (zero molecule IDs, zero InChIKeys, zero SMILES).
"""
from __future__ import annotations
import os

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
SW = ROOT / "team-mounts-20261205/casmi26-v2-sovereign-wheel"
EXT_V4 = NIGHT / "extlib_v4_clean/clean_extlib_v4_strict_direct.npz"
EXT_V3 = NIGHT / "extlib_v3_clean/clean_extlib_v3_strict_direct.npz"
NPDB_TSV = ROOT / "prodgate-20261203/npdb-bank-lotus260413-coconut202610.tsv"
TEAM_FOLDS_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "var/rebuilt_identity_folds_v1/structures.parquet"  # rebuilt deterministically from data/raw/train.parquet via tools/rebuild_identity_folds.py
DMITRII_PQ = TEAM_FOLDS_PQ
FORBID_CSV = C7 / "frontier_src/zero_leak_forbidden_keys.csv"
PANELS = NIGHT / "oof_bench/panels"
OUT_DIR = C7 / "clean_pack_v4"

sys.path.insert(0, str(C7 / "frontier_src"))
sys.path.insert(0, str(C7))
from ver30_common import ADDUCT_SPEC, MODE_NEG, MODE_POS  # noqa: E402

# Precompute adduct lookup tables split by mode (+1 -> MODE_POS=1, -1 -> MODE_NEG=0)
POS_ADDUCTS = [(i, m, z, dm) for i, (_s, m, z, dm, md) in enumerate(ADDUCT_SPEC) if md == MODE_POS and i < 22]
NEG_ADDUCTS = [(i, m, z, dm) for i, (_s, m, z, dm, md) in enumerate(ADDUCT_SPEC) if md == MODE_NEG and i < 22]


def _pack_strings(strs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    enc = [s.encode("utf-8") for s in strs]
    ptr = np.zeros(len(enc) + 1, dtype=np.int64)
    for i, b in enumerate(enc):
        ptr[i + 1] = ptr[i] + len(b)
    return np.frombuffer(b"".join(enc), dtype=np.uint8).copy(), ptr


def _featurize_mol_chunk(smis: list[str]) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Compute (raw_ik14, formula, exact_mass, fp4263_packed_little[N, 533])."""
    RDLogger.DisableLog("rdApp.*")
    g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    g3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    n = len(smis)
    raws = [""] * n
    forms = [""] * n
    masses = np.zeros(n, dtype=np.float64)
    fps = np.zeros((n, 533), dtype=np.uint8)
    bits = np.zeros(4263, dtype=np.uint8)
    ma = np.zeros(167, dtype=np.int8)
    for i, s in enumerate(smis):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            masses[i] = float(Descriptors.ExactMolWt(m))
            forms[i] = rdMolDescriptors.CalcMolFormula(m)
            Chem.RemoveStereochemistry(m)
            ik = Chem.MolToInchiKey(m)
            raws[i] = ik[:14].upper() if ik and len(ik) >= 14 else ""
            bits.fill(0)
            bits[:2048] = g2.GetFingerprintAsNumPy(m)
            bits[2048:4096] = g3.GetFingerprintAsNumPy(m)
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), ma)
            bits[4096:] = (ma > 0).astype(np.uint8)
            fps[i] = np.packbits(bits, bitorder="little")
        except Exception:
            pass
    return raws, forms, masses, fps


def _infer_adduct_ids(prec: np.ndarray, em: np.ndarray, mode_sign: np.ndarray, tol_da: float = 0.025) -> np.ndarray:
    """Vectorized exact-mass adduct inference matching ver30_common.ADDUCT_SPEC."""
    n = len(prec)
    out = np.where(mode_sign < 0, 23, 22).astype(np.int8)  # <UNK_NEG>=23, <UNK_POS>=22
    best_err = np.full(n, tol_da, dtype=np.float64)
    for is_neg, tab in ((False, POS_ADDUCTS), (True, NEG_ADDUCTS)):
        mask = (mode_sign < 0) if is_neg else (mode_sign > 0)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        p_s = prec[idx].astype(np.float64)
        e_s = em[idx].astype(np.float64)
        be = best_err[idx]
        ba = out[idx]
        for aid, mult, z, dm in tab:
            theo = (mult * e_s + dm) / float(z)
            err = np.abs(p_s - theo)
            hit = err < be
            if hit.any():
                be = np.where(hit, err, be)
                ba = np.where(hit, aid, ba)
        out[idx] = ba
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extlib", type=Path, default=EXT_V4)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-peaks-per-spec", type=int, default=64)
    a = ap.parse_args()

    t0 = time.time()
    ext_p = a.extlib if a.extlib.is_file() else EXT_V3
    assert ext_p.is_file(), f"Missing extlib: {ext_p}"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[CleanPackV4] Starting with extlib={ext_p.name}, workers={a.workers}", flush=True)

    # 1. Load pure competition train structures & spectra (is_external == 0 hard assert)
    st_tr = pd.read_parquet(SW / "spectral_lib_trainonly/open_spectral_structs.parquet")
    zt = np.load(SW / "spectral_lib_trainonly/open_spectral_index.npz", allow_pickle=False)
    assert int(zt["is_external"].sum()) == 0, "open_spectral_index.npz contains external rows!"

    tr_vks = [str(x).strip().upper()[:14] for x in st_tr["v13_key"].tolist()]
    tr_smis = [str(x).strip() for x in st_tr["smiles"].tolist()]
    vk_to_gid: dict[str, int] = {}
    mol_vks: list[str] = []
    mol_smis: list[str] = []
    tr_remap = np.empty(len(tr_vks), dtype=np.int32)
    for i, (vk, sm) in enumerate(zip(tr_vks, tr_smis)):
        g = vk_to_gid.get(vk)
        if g is None:
            g = len(mol_vks)
            vk_to_gid[vk] = g
            mol_vks.append(vk)
            mol_smis.append(sm)
        tr_remap[i] = g
    n_tr_structs = len(mol_vks)

    # 2. Load clean direct ExtLib v4 structures & remap
    ze = np.load(ext_p, allow_pickle=False)
    sb_e = ze["source_bytes"].tobytes(); sp_e = ze["source_ptr"]
    src_names_e = [sb_e[int(sp_e[i]):int(sp_e[i + 1])].decode("utf-8", "ignore") for i in range(len(sp_e) - 1)]
    bad_src = [nm for nm in src_names_e if ("bmdms" in nm.lower() and "no_bmdms" not in nm.lower()) or "enveda180" in nm.lower()]
    assert not bad_src, f"Forbidden extlib source: {bad_src}"

    ev_raw = [x.decode("ascii", "ignore").strip().upper()[:14] for x in ze["struct_v13"]]
    smb_e = ze["smiles_bytes"].tobytes(); smp_e = ze["smiles_ptr"]
    ext_remap = np.empty(len(ev_raw), dtype=np.int32)
    for i, vk in enumerate(ev_raw):
        g = vk_to_gid.get(vk)
        if g is None:
            g = len(mol_vks)
            vk_to_gid[vk] = g
            mol_vks.append(vk)
            mol_smis.append(smb_e[int(smp_e[i]):int(smp_e[i + 1])].decode("utf-8", "ignore"))
        ext_remap[i] = g
    n_mols = len(mol_vks)
    print(f"[{time.time()-t0:.1f}s] Unified structs: {n_tr_structs:,} train + {n_mols-n_tr_structs:,} extlib_new = {n_mols:,}", flush=True)

    # 3. Compute raw_ik14, formula, exact_mass, fp4263_packed (little-endian, bit-exact with train_isocross_v1)
    chunk_sz = 2000
    chunks = [mol_smis[i:i + chunk_sz] for i in range(0, n_mols, chunk_sz)]
    mol_raws: list[str] = []
    mol_forms: list[str] = []
    mass_parts: list[np.ndarray] = []
    fp_parts: list[np.ndarray] = []
    with mp.Pool(processes=a.workers) as pool:
        for raws_c, forms_c, ms_c, fp_c in pool.imap(_featurize_mol_chunk, chunks, chunksize=1):
            mol_raws.extend(raws_c)
            mol_forms.extend(forms_c)
            mass_parts.append(ms_c)
            fp_parts.append(fp_c)
    mol_exact_mass = np.concatenate(mass_parts).astype(np.float64)
    mol_fp4263 = np.vstack(fp_parts).astype(np.uint8)
    # Fallback raw_ik14 to v13_key if RDKit InChI failed
    mol_raws = [r if len(r) == 14 else v for r, v in zip(mol_raws, mol_vks)]
    print(f"[{time.time()-t0:.1f}s] Featurized {n_mols:,} mols (valid_mass={(mol_exact_mass>0).sum():,}, fp4263={mol_fp4263.shape})", flush=True)

    # 4. Pure LOTUS+COCONUT CC0 NP flag
    np_keys = set(pd.read_csv(NPDB_TSV, sep="\t", usecols=["key"])["key"].dropna().astype(str).str.upper().str[:14])
    mol_np_flag = np.array([1 if (v in np_keys or r in np_keys) else 0 for v, r in zip(mol_vks, mol_raws)], dtype=np.uint8)

    # 5. Assemble spectra sorted by molecule_id (`mol_spec_indptr`)
    tr_mid = tr_remap[zt["ref_sidx"]]
    tr_prec = zt["prec"].astype(np.float64)
    tr_msgn = zt["mode"].astype(np.int8)
    tr_env = zt["is_enveda"].astype(np.uint8)
    tr_ip = zt["indptr"].astype(np.int64)
    tr_mz = np.clip(zt["mz_x10000"], 0, 2**32 - 1).astype(np.uint32)
    tr_it = zt["p_u16"].astype(np.uint16)
    tr_len = np.diff(tr_ip).astype(np.int32)
    ok_t = (tr_len >= 2) & (tr_prec >= 30.0) & (tr_prec < 4000.0) & (mol_exact_mass[tr_mid] > 25.0)
    idx_t = np.flatnonzero(ok_t)

    ex_mid = ext_remap[ze["struct_id_i32"]]
    ex_prec = ze["prec_f64"].astype(np.float64)
    ex_msgn = ze["mode_i8"].astype(np.int8)
    ex_env = np.zeros(len(ex_prec), dtype=np.uint8)
    ex_ip = ze["indptr_i64"].astype(np.int64)
    ex_mz = ze["mz_q_u32"].astype(np.uint32)
    ex_it = ze["it_q_u16"].astype(np.uint16)
    ex_len = np.diff(ex_ip).astype(np.int32)
    ok_e = (ex_len >= 2) & (ex_prec >= 30.0) & (ex_prec < 4000.0) & (mol_exact_mass[ex_mid] > 25.0)
    idx_e = np.flatnonzero(ok_e)

    n_st, n_se = len(idx_t), len(idx_e)
    n_spec = n_st + n_se
    all_mid = np.concatenate([tr_mid[idx_t], ex_mid[idx_e]])
    all_prec = np.concatenate([tr_prec[idx_t], ex_prec[idx_e]])
    all_msgn = np.concatenate([tr_msgn[idx_t], ex_msgn[idx_e]])
    all_env = np.concatenate([tr_env[idx_t], ex_env[idx_e]])
    all_src_flag = np.concatenate([np.zeros(n_st, dtype=np.uint8), np.ones(n_se, dtype=np.uint8)])
    all_orig_i = np.concatenate([idx_t.astype(np.int64), idx_e.astype(np.int64)])
    all_len = np.concatenate([tr_len[idx_t], ex_len[idx_e]]).astype(np.int64)

    # Sort spectra by global molecule id so mol_spec_indptr is contiguous
    ord_s = np.argsort(all_mid, kind="mergesort")
    all_mid = all_mid[ord_s]
    all_prec = all_prec[ord_s]
    all_msgn = all_msgn[ord_s]
    all_env = all_env[ord_s]
    all_src_flag = all_src_flag[ord_s]
    all_orig_i = all_orig_i[ord_s]
    all_len = all_len[ord_s]

    mol_cnts = np.bincount(all_mid, minlength=n_mols).astype(np.int64)
    mol_spec_indptr = np.zeros(n_mols + 1, dtype=np.int64)
    np.cumsum(mol_cnts, out=mol_spec_indptr[1:])

    spec_mode = np.where(all_msgn < 0, MODE_NEG, MODE_POS).astype(np.uint8)
    spec_adduct_id = _infer_adduct_ids(all_prec, mol_exact_mass[all_mid], all_msgn, tol_da=0.025)
    spec_ce_ev = np.zeros(n_spec, dtype=np.float32)
    spec_is_ramp = np.zeros(n_spec, dtype=np.uint8)

    # Materialize contiguous peak arrays cleanly via fast offset copy
    tot_peaks = int(all_len.sum())
    spec_peak_indptr = np.zeros(n_spec + 1, dtype=np.int64)
    np.cumsum(all_len, out=spec_peak_indptr[1:])
    print(f"[{time.time()-t0:.1f}s] Packing {n_spec:,} spectra ({n_st:,} train + {n_se:,} extlib), {tot_peaks:,} peaks...", flush=True)

    # Write peak_mz_q / peak_it_q via memmap directly on disk to minimize RAM!
    pmz_mm = np.lib.format.open_memmap(a.out_dir / "peak_mz_q.npy", mode="w+", dtype=np.uint32, shape=(tot_peaks,))
    pit_mm = np.lib.format.open_memmap(a.out_dir / "peak_it_q.npy", mode="w+", dtype=np.uint16, shape=(tot_peaks,))
    blk = 200_000
    for b0 in range(0, n_spec, blk):
        b1 = min(n_spec, b0 + blk)
        p_out0 = int(spec_peak_indptr[b0])
        p_out1 = int(spec_peak_indptr[b1])
        m_buf = np.empty(p_out1 - p_out0, dtype=np.uint32)
        i_buf = np.empty(p_out1 - p_out0, dtype=np.uint16)
        cur = 0
        sf_b = all_src_flag[b0:b1].tolist()
        oi_b = all_orig_i[b0:b1].tolist()
        for sf, oi in zip(sf_b, oi_b):
            if sf == 0:
                a0, a1 = int(tr_ip[oi]), int(tr_ip[oi + 1])
                ln = a1 - a0
                m_buf[cur:cur + ln] = tr_mz[a0:a1]
                i_buf[cur:cur + ln] = tr_it[a0:a1]
            else:
                a0, a1 = int(ex_ip[oi]), int(ex_ip[oi + 1])
                ln = a1 - a0
                m_buf[cur:cur + ln] = ex_mz[a0:a1]
                i_buf[cur:cur + ln] = ex_it[a0:a1]
            cur += ln
        pmz_mm[p_out0:p_out1] = m_buf
        pit_mm[p_out0:p_out1] = i_buf
    pmz_mm.flush(); pit_mm.flush()
    del pmz_mm, pit_mm

    # 6. Exact identity-disjoint 5-fold assignment + zero-leak masking (NEVER cross-leaks v13_key or raw_ik14)
    ddf = pd.read_parquet(DMITRII_PQ, columns=["inchikey14", "scorer_key", "fold_identity"])
    d_col = "scorer_key"
    f_col = "fold_identity"
    sk_to_fid = {str(k).strip().upper()[:14]: int(fv) for k, fv in zip(ddf[d_col], ddf[f_col]) if int(fv) in (0, 1, 2, 3, 4)}
    for ik_k, fv in zip(ddf["inchikey14"], ddf[f_col]):
        if int(fv) in (0, 1, 2, 3, 4):
            sk_to_fid.setdefault(str(ik_k).strip().upper()[:14], int(fv))
    # Also pin exact oof_961 panel answers to their own fold k!
    for fk in (0, 1, 3, 4):
        ap_f = PANELS / f"joint_oof_tims_f{fk}_answers.csv"
        if ap_f.is_file():
            adf = pd.read_csv(ap_f)
            for col in ("v13_key", "inchikey14"):
                if col in adf.columns:
                    for x in adf[col].dropna().astype(str):
                        xx = x.strip().upper()[:14]
                        if len(xx) == 14:
                            sk_to_fid[xx] = fk

    # Collect forbidden keys (zero_leak_forbidden_keys.csv + ban_np250 + ban_fardev + nonnp97_dev_half + non-e180 oof_961)
    forbid: set[str] = set()
    if FORBID_CSV.is_file():
        with FORBID_CSV.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for col in ("v13_key", "inchikey14", "ik14", "raw_ik14"):
                    v = (row.get(col) or "").strip().upper()[:14]
                    if len(v) == 14:
                        forbid.add(v)
    for bf in (NIGHT / "inputs/ban_np250.json", NIGHT / "inputs/ban_fardev.json"):
        if bf.is_file():
            for x in json.loads(bf.read_text(encoding="utf-8")):
                xx = str(x or "").strip().upper()[:14]
                if len(xx) == 14:
                    forbid.add(xx)
    n97_p = NIGHT / "inputs/nonnp97_dev_half_truth.csv"
    if n97_p.is_file():
        sys.path.insert(0, str(ROOT / "fusion-20261204/code/runtime/source"))
        from casmi.metric import metric_key as _mk
        n97 = pd.read_csv(n97_p)
        assert set(n97["half"].astype(str).unique()) == {"dev_half"}
        for sm in n97["smiles"].dropna().astype(str).tolist():
            mk = _mk(sm)
            if mk and len(mk) >= 14:
                forbid.add(mk[:14].upper())
    for fk in (0, 1, 3, 4):
        ap_f = PANELS / f"joint_oof_tims_f{fk}_answers.csv"
        if ap_f.is_file():
            adf = pd.read_csv(ap_f)
            ne = adf[adf["source_tag"].astype(str) != "train_enveda180_shifted_minus_e"]
            for col in ("v13_key", "inchikey14"):
                if col in ne.columns:
                    for x in ne[col].dropna().astype(str):
                        xx = x.strip().upper()[:14]
                        if len(xx) == 14:
                            forbid.add(xx)
    # Alias-expand forbid using DMITRII_PQ inchikey14 <-> metric/v13_key (always retaining k itself!)
    if "inchikey14" in ddf.columns and d_col != "inchikey14":
        al_map: dict[str, set[str]] = {}
        for a_k, b_k in zip(ddf[d_col], ddf["inchikey14"]):
            sa = str(a_k or "").strip().upper()[:14]
            sb = str(b_k or "").strip().upper()[:14]
            if len(sa) == 14 and len(sb) == 14:
                al_map.setdefault(sa, {sa}).add(sb)
                al_map.setdefault(sb, {sb}).add(sa)
        for k_i in list(forbid):
            forbid.update(al_map.get(k_i, set()) | {k_i})
    print(f"[{time.time()-t0:.1f}s] Alias-expanded forbidden key count: {len(forbid):,}", flush=True)
    # Remove any oof_961 panel key ONLY if we want oof_961 f0/1/3/4 evaluated cleanly?
    # NO! Keep ALL zero_leak_forbidden_keys masked to -1 (incl. lockbox_half, val_enveda_c3, etc.)!
    # Also ensure raw_ik14 -> single fold via union-find so verify_and_mask_zero_leak_v2 passes 0 cross-fold leak!
    parent = list(range(n_mols))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
    by_raw: dict[str, int] = {}
    for i, r in enumerate(mol_raws):
        prev = by_raw.get(r)
        if prev is not None:
            union(prev, i)
        else:
            by_raw[r] = i
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n_mols):
        comps[find(i)].append(i)

    mol_folds = np.empty(n_mols, dtype=np.int8)
    n_masked = 0
    for mems in comps.values():
        keys_c = set()
        for mi in mems:
            keys_c.add(mol_vks[mi]); keys_c.add(mol_raws[mi])
        if keys_c & forbid:
            fv = -1
            n_masked += len(mems)
        else:
            fvs = [sk_to_fid[k] for k in keys_c if k in sk_to_fid]
            if fvs:
                fv = int(min(fvs))
            else:
                rep_k = min(mol_vks[mi] for mi in mems)
                fv = int.from_bytes(hashlib.blake2b(rep_k.encode("ascii"), digest_size=4).digest(), "little") % 5
        for mi in mems:
            mol_folds[mi] = np.int8(fv)

    # Save all remaining 17 .npy arrays
    np.save(a.out_dir / "mol_v13_key.npy", np.array([k.encode("ascii")[:14] for k in mol_vks], dtype="|S14"))
    np.save(a.out_dir / "mol_raw_ik14.npy", np.array([k.encode("ascii")[:14] for k in mol_raws], dtype="|S14"))
    sb, sp = _pack_strings(mol_smis)
    np.save(a.out_dir / "mol_smiles_bytes.npy", sb)
    np.save(a.out_dir / "mol_smiles_ptr.npy", sp)
    fb, fp = _pack_strings(mol_forms)
    np.save(a.out_dir / "mol_formula_bytes.npy", fb)
    np.save(a.out_dir / "mol_formula_ptr.npy", fp)
    np.save(a.out_dir / "mol_exact_mass.npy", mol_exact_mass)
    np.save(a.out_dir / "mol_np_flag.npy", mol_np_flag)
    np.save(a.out_dir / "mol_spec_indptr.npy", mol_spec_indptr)
    np.save(a.out_dir / "mol_fp4263_packed.npy", mol_fp4263)
    np.save(a.out_dir / "mol_fpnet_v9_folds.npy", mol_folds)
    np.save(a.out_dir / "spec_prec_mz.npy", all_prec.astype(np.float64))
    np.save(a.out_dir / "spec_adduct_id.npy", spec_adduct_id)
    np.save(a.out_dir / "spec_mode.npy", spec_mode)
    np.save(a.out_dir / "spec_is_enveda.npy", all_env)
    np.save(a.out_dir / "spec_ce_ev.npy", spec_ce_ev)
    np.save(a.out_dir / "spec_is_ramp.npy", spec_is_ramp)
    np.save(a.out_dir / "spec_peak_indptr.npy", spec_peak_indptr)

    # Adduct summary & fold breakdown
    ad_unk = int(((spec_adduct_id == 22) | (spec_adduct_id == 23)).sum())
    man = {
        "schema": "casmi.clean_pack_v4.v1",
        "elapsed_s": round(time.time() - t0, 1),
        "extlib_source": str(ext_p),
        "n_mols": n_mols,
        "n_train_structs": n_tr_structs,
        "n_extlib_new_structs": n_mols - n_tr_structs,
        "n_np_flagged": int(mol_np_flag.sum()),
        "n_masked_forbidden": n_masked,
        "fold_counts": {str(f): int((mol_folds == f).sum()) for f in (-1, 0, 1, 2, 3, 4)},
        "n_specs": n_spec,
        "n_specs_train": n_st,
        "n_specs_extlib": n_se,
        "n_specs_enveda": int(all_env.sum()),
        "n_specs_pos": int((spec_mode == MODE_POS).sum()),
        "n_specs_neg": int((spec_mode == MODE_NEG).sum()),
        "n_specs_known_adduct": n_spec - ad_unk,
        "n_specs_unk_adduct": ad_unk,
        "tot_peaks": tot_peaks,
    }
    (a.out_dir / "pack_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"CLEAN_PACK_V4_DONE in {man['elapsed_s']}s | mols={n_mols:,} (np={man['n_np_flagged']:,}, masked={n_masked:,}) | specs={n_spec:,} (known_adduct={100*(n_spec-ad_unk)/n_spec:.1f}%) | peaks={tot_peaks:,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
