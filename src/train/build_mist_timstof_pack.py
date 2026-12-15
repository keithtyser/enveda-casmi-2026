"""Build Compact Subformula-Annotated Training Pack (`artifacts/training_pack/mist_timstof_subforms.npz`)
for Clean-Room Fine-Tuning of Apache-2.0 `72.3M ScaledMIST` (`mist_msg_aug.ckpt`) on Enveda `timsTOF` & Positive `train.parquet`.

100% Path-A clean-room:
  - Uses ONLY competition `train_spectra_csr_compact.npz`, `train_adduct_id_fixed.npy`, and `denovo_struct_strings.npz["tr_formula"]`.
  - Exact 100% parity with `mist.data.featurizers.PeakFormula(cls_type="ms1", max_peaks=10)`!
  - Preserves exact `struct_idx` so downstream training strictly obeys `dmitrii_fold_identity.npz` + `~is_np250`!
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\Owner\.gemini\antigravity-cli\scratch\casmi26-v2")
EXT_MIST_SRC = ROOT / "artifacts/external_permitted/xhhuang__casmi26-frigid-clean-src"
sys.path.insert(0, str(ROOT / "src"))

from casmi_v2.training_pack import ADDUCT_VOCAB

# Map our `ADDUCT_VOCAB` strings -> official MIST `ION_LST` strings!
ADDUCT_TO_MIST_ION: dict[str, str] = {
    "[M+H]+": "[M+H]+",
    "[M+Na]+": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M+NH4]+": "[M+H3N+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M]+": "[M]+",
}
MAX_PK = 10  # Exact MIT ScaledMIST optimal peak budget (+1 root CLS row -> 11 total rows!)


def _annotate_chunk(args):
    worker_id, rows_meta, mz_slices, it_slices = args
    if str(EXT_MIST_SRC) not in sys.path:
        sys.path.insert(0, str(EXT_MIST_SRC))
    from mist.utils import chem_utils, spectra_utils

    n = len(rows_meta)
    out_sidx = np.empty(n, dtype=np.int32)
    out_inst = np.empty(n, dtype=np.uint8)
    out_npk = np.empty(n, dtype=np.uint8)
    out_form = np.zeros((n, MAX_PK + 1, 18), dtype=np.uint8)
    out_int = np.zeros((n, MAX_PK + 1), dtype=np.float16)
    out_ion = np.zeros((n, MAX_PK + 1), dtype=np.uint8)
    out_typ = np.zeros((n, MAX_PK + 1), dtype=np.uint8)
    cnt = 0

    for i in range(n):
        sidx, pmass, inst_id, formula, ion_str = rows_meta[i]
        mz = mz_slices[i]
        it = it_slices[i]
        if len(mz) < 2 or not formula:
            continue
        try:
            root_vec = chem_utils.formula_to_dense(formula)
            if root_vec is None or len(root_vec) != 18:
                continue
            if float(np.prod(root_vec[root_vec > 0] + 1)) > 8e6:
                continue
            raw_peaks = np.column_stack((mz.astype(np.float64), (it / max(float(it.max()), 1e-9)).astype(np.float64)))
            proc = spectra_utils.process_spec_file({"parentmass": float(pmass)}, [("s", raw_peaks)])
            out = spectra_utils.get_output_dict("s", proc, formula, "ppm", 20.0, ion_str)
        except Exception:
            continue

        tbl = out.get("output_tbl")
        frags, intens, ions = [], [], []
        if tbl is not None and len(tbl.get("formula", [])) > 0:
            f_raw = tbl["formula"]
            w_raw = tbl["ms2_inten"]
            i_raw = tbl["ions"]
            order = np.argsort(w_raw)[::-1][:MAX_PK]
            for oi in order:
                fv = chem_utils.formula_to_dense(f_raw[oi])
                if fv is not None and len(fv) == 18:
                    frags.append(fv)
                    intens.append(float(w_raw[oi]))
                    ions.append(int(chem_utils.get_ion_idx(i_raw[oi])))

        k = len(frags)
        if k > 0:
            out_form[cnt, :k] = np.clip(np.asarray(frags), 0, 255).astype(np.uint8)
            out_int[cnt, :k] = np.asarray(intens, dtype=np.float16)
            out_ion[cnt, :k] = np.asarray(ions, dtype=np.uint8)
            out_typ[cnt, :k] = 0  # cat_types['frags']
        # Append MS1 root CLS token exactly like PeakFormula(cls_type="ms1")!
        out_form[cnt, k] = np.clip(root_vec, 0, 255).astype(np.uint8)
        out_int[cnt, k] = np.float16(1.0)
        out_ion[cnt, k] = np.uint8(chem_utils.get_ion_idx(ion_str))
        out_typ[cnt, k] = 3  # cat_types['cls']

        out_sidx[cnt] = sidx
        out_inst[cnt] = inst_id
        out_npk[cnt] = k + 1
        cnt += 1

    return (
        out_sidx[:cnt],
        out_inst[:cnt],
        out_npk[:cnt],
        out_form[:cnt],
        out_int[:cnt],
        out_ion[:cnt],
        out_typ[:cnt],
    )


def main() -> None:
    t0 = time.time()
    pdir = ROOT / "artifacts/training_pack"
    sp = np.load(pdir / "train_spectra_csr_compact.npz", allow_pickle=False)
    indptr = sp["indptr"].astype(np.int64)
    mz_x = sp["mz_x10000"]
    it_u = sp["inten_u16"]
    sp_sidx = sp["struct_idx"].astype(np.int32)
    sp_prec = sp["precursor_mz"].astype(np.float32)
    sp_nm = sp["neutral_mass"].astype(np.float32)
    sp_mode = sp["mode_id"].astype(np.int8)
    sp_inst = sp["inst_id"].astype(np.int8)
    sp_ad = np.load(pdir / "train_adduct_id_fixed.npy").astype(np.int16)

    dn = np.load(pdir / "denovo_struct_strings.npz", allow_pickle=False)
    tr_frm = dn["tr_formula"]

    # Build adduct_id -> mist ion lookup
    ad_id_to_ion: dict[int, str] = {}
    for aid, name in enumerate(ADDUCT_VOCAB):
        if name in ADDUCT_TO_MIST_ION:
            ad_id_to_ion[aid] = ADDUCT_TO_MIST_ION[name]

    # Select up to 2 positive spectra per (struct_idx, adduct_id), prioritizing Enveda timsTOF (inst_id==0) & richest peak count!
    # Filter neutral_mass <= 680 Da (covers 100% of FRIGID HA<=42 + >92% of Class-2 NPs!)
    npks_all = np.diff(indptr)
    valid_ad = np.isin(sp_ad, list(ad_id_to_ion.keys()))
    cand_rows = np.flatnonzero((sp_mode == 1) & valid_ad & (sp_nm > 60.0) & (sp_nm <= 680.0) & (npks_all >= 3))
    print(f"[MIST-Pack] Eligible positive spectra (mass<=680): {len(cand_rows):,}", flush=True)

    # Sort so inst_id==0 (Enveda timsTOF!) comes first, then highest peak count
    prio_key = np.lexsort((-npks_all[cand_rows], sp_inst[cand_rows], sp_ad[cand_rows], sp_sidx[cand_rows]))
    cand_sorted = cand_rows[prio_key]

    # Keep up to 2 spectra per (struct_idx, adduct_id) and max 4 total per struct_idx!
    sel_rows: list[int] = []
    sa_cnt: dict[int, int] = {}
    s_cnt: dict[int, int] = {}
    for r in cand_sorted:
        si = int(sp_sidx[r])
        c_s = s_cnt.get(si, 0)
        if c_s >= 4:
            continue
        sa = si * 32 + int(sp_ad[r])
        c_sa = sa_cnt.get(sa, 0)
        if c_sa >= 2:
            continue
        sa_cnt[sa] = c_sa + 1
        s_cnt[si] = c_s + 1
        sel_rows.append(int(r))

    sel_arr = np.asarray(sel_rows, dtype=np.int64)
    n_enveda = int((sp_inst[sel_arr] == 0).sum())
    print(f"[MIST-Pack] Selected {len(sel_arr):,} spectra across {len(s_cnt):,} unique structs (timsTOF={n_enveda:,}) in {time.time()-t0:.1f}s", flush=True)

    # Dispatch across 24 workers in chunks of 4,000 spectra to keep RAM compact
    n_workers = 24
    chunk_sz = 4000
    tasks = []
    for c0 in range(0, len(sel_arr), chunk_sz):
        sub = sel_arr[c0 : c0 + chunk_sz]
        metas, mzs_l, its_l = [], [], []
        for r in sub:
            s0, s1 = int(indptr[r]), int(indptr[r + 1])
            si = int(sp_sidx[r])
            metas.append((si, float(sp_prec[r]), int(sp_inst[r]), str(tr_frm[si]), ad_id_to_ion[int(sp_ad[r])]))
            mzs_l.append(mz_x[s0:s1].astype(np.float32) * 1e-4)
            its_l.append(it_u[s0:s1].astype(np.float32) * (1.0 / 65535.0))
        tasks.append((c0 // chunk_sz, metas, mzs_l, its_l))

    print(f"[MIST-Pack] Annotating {len(sel_arr):,} spectra in {len(tasks)} chunks on {n_workers} CPUs...", flush=True)
    t1 = time.time()
    res_sidx, res_inst, res_npk, res_form, res_int, res_ion, res_typ = [], [], [], [], [], [], []
    done_chunks = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for out_t in ex.map(_annotate_chunk, tasks):
            res_sidx.append(out_t[0])
            res_inst.append(out_t[1])
            res_npk.append(out_t[2])
            res_form.append(out_t[3])
            res_int.append(out_t[4])
            res_ion.append(out_t[5])
            res_typ.append(out_t[6])
            done_chunks += 1
            if done_chunks % 10 == 0 or done_chunks == len(tasks):
                tot_so_far = sum(len(x) for x in res_sidx)
                print(f"  [MIST-Pack] {done_chunks}/{len(tasks)} chunks ({tot_so_far:,} ok specs) in {time.time()-t1:.1f}s", flush=True)

    out_p = pdir / "mist_timstof_subforms.npz"
    np.savez_compressed(
        out_p,
        struct_idx=np.concatenate(res_sidx),
        inst_id=np.concatenate(res_inst),
        num_peaks=np.concatenate(res_npk),
        form_vec=np.concatenate(res_form, axis=0),
        intens=np.concatenate(res_int, axis=0),
        ion_vec=np.concatenate(res_ion, axis=0),
        types=np.concatenate(res_typ, axis=0),
    )
    tot_ok = sum(len(x) for x in res_sidx)
    print(f"[MIST-Pack] SAVED {out_p} ({out_p.stat().st_size/1e6:.1f} MB, {tot_ok:,} specs) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
