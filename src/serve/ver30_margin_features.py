#!/usr/bin/env python3
"""Drop-in CPU Within-Molecule Monotone Margin, Same-Formula & 3-Family RRF Feature Generator (`VER30` v1+v2).

100% Pure-MIT Clean-Room, strictly per-molecule (zero cross-molecule leakage), `< 150ms` CPU!
Backwards-compatible with `D8-Sub1` (`89` features — bit-identical v1 columns!) AND computes ALL
v2 feature groups (`G1` Atlas margins, `G2` same-formula isomer margins + cross-formula consensus,
`G3` 3-family orthogonal consensus + RRF@k=5 + MoE/PoE, `G4` live Stage-B raw sub-heads + Core/T1
context, `G5` extra `_m2` margins, `struct10` trimmed consensus, and 2-stage listwise context).
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy.special import logsumexp


def _group_m2(vals: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Margin vs best OTHER candidate in each group (strictly +1 monotone!). Singleton -> 0.0."""
    out = np.zeros(len(vals), dtype=np.float32)
    for ii in groups:
        if len(ii) < 2:
            continue
        v = vals[ii]
        p2 = np.argpartition(-v, 1)[:2]
        t1 = p2[0] if v[p2[0]] >= v[p2[1]] else p2[1]
        t2 = p2[1] if t1 == p2[0] else p2[0]
        v1, v2 = v[t1], v[t2]
        out[ii] = (v - v1).astype(np.float32)
        out[ii[t1]] = float(v1 - v2)
    return out


def _group_m3(vals: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Margin vs 3rd-best candidate in each group (strictly +1 monotone!)."""
    out = np.zeros(len(vals), dtype=np.float32)
    for ii in groups:
        if len(ii) < 3:
            continue
        v = vals[ii]
        v3 = float(np.sort(v)[-3])
        out[ii] = (v - v3).astype(np.float32)
    return out


def _group_z(vals: np.ndarray, groups: list[np.ndarray], clip: float = 3.5) -> np.ndarray:
    """Zero-mean unit-std z-score inside each group (strictly +1 monotone!)."""
    out = np.zeros(len(vals), dtype=np.float32)
    for ii in groups:
        if len(ii) < 2:
            continue
        v = vals[ii]
        sd = float(np.std(v))
        if sd > 1e-7:
            out[ii] = np.clip((v - float(np.mean(v))) / sd, -clip, clip).astype(np.float32)
    return out


def _group_ranks_desc(vals: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """1-based descending ranks inside each group."""
    out = np.ones(len(vals), dtype=np.float64)
    for ii in groups:
        if len(ii) <= 1:
            continue
        order = np.argsort(-vals[ii], kind="mergesort")
        rk = np.empty(len(ii), dtype=np.float64)
        rk[order] = np.arange(1.0, len(ii) + 1.0)
        out[ii] = rk
    return out


def _group_softmax_and_logsoftmax(
    vals: np.ndarray, groups: list[np.ndarray], temp: float = 0.7
) -> tuple[np.ndarray, np.ndarray]:
    p_out = np.zeros(len(vals), dtype=np.float64)
    lp_out = np.zeros(len(vals), dtype=np.float64)
    inv_t = 1.0 / float(temp)
    for ii in groups:
        if len(ii) == 1:
            p_out[ii] = 1.0
            lp_out[ii] = 0.0
            continue
        z = vals[ii] * inv_t
        lp = z - float(logsumexp(z))
        lp_out[ii] = lp
        p_out[ii] = np.exp(lp)
    return p_out, lp_out


def add_ver30_margin_features_inplace(
    df: pd.DataFrame,
    *,
    include_sim: bool = False,
    enable_v2_features: bool = True,
    formulas_by_smi: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Compute v1 (`D8-Sub1` 19-feature exact!) + optional v2 within-molecule/same-formula/3-family RRF features."""

    def _col(name: str, default: float = 0.0) -> np.ndarray:
        if name not in df.columns:
            return np.full(len(df), default, dtype=np.float64)
        v = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(v), v, default)

    n = len(df)
    spec_lib = np.maximum(_col("extlib_exact_max_cos", 0.0), _col("train_c1_max_cos", 0.0))
    df["spec_lib_max_cos"] = spec_lib.astype(np.float32)

    neural_cols = [
        "fp_blend_z", "fpv8m_bce_z", "mist_bce_z", "sc2_score_z", "frnet_score_z",
        "sphr_total_z", "fsub_list_z", "sgpt_total_z", "spgine_blend_z", "fcf_phys_ll_z",
    ]
    n_mat = np.column_stack([_col(c, 0.0) for c in neural_cols])
    nm = np.mean(n_mat, axis=1)
    df["neural_mean_z"] = nm.astype(np.float32)
    df["neural_std_z"] = np.std(n_mat, axis=1).astype(np.float32)
    df["neural_min_top5"] = np.sort(n_mat, axis=1)[:, -5].astype(np.float32)

    margin_cols = [
        "spec_lib_max_cos", "extlib_exact_max_cos", "train_c1_max_cos", "neural_mean_z",
        "fp_blend_z", "sc2_score_z", "sphr_total_z", "spgine_blend_z", "fsub_list_z", "mist_bce_z",
    ]

    if include_sim and "gl411_comb_z" in df.columns and "ice_comb_z" in df.columns:
        gl_z = _col("gl411_comb_z", 0.0)
        ic_z = _col("ice_comb_z", 0.0)
        df["sim_mean_z"] = (0.50 * gl_z + 0.50 * ic_z).astype(np.float32)
        df["sim_min_z"] = np.minimum(gl_z, ic_z).astype(np.float32)
        df["neural_plus_sim_z"] = (0.70 * nm + 0.30 * (0.50 * gl_z + 0.50 * ic_z)).astype(np.float32)
        margin_cols.extend(["gl411_comb_z", "ice_comb_z", "sim_mean_z", "neural_plus_sim_z"])
    elif include_sim and "gl411_comb_z" in df.columns:
        margin_cols.append("gl411_comb_z")

    mol_groups = [np.asarray(idx, dtype=np.int64) for idx in df.groupby("molecule_id", sort=False).groups.values()]

    for mc in margin_cols:
        df[f"{mc}_m2"] = _group_m2(_col(mc, 0.0), mol_groups)

    sc2_raw = _col("sc2_raw_cos", 0.0)
    fp8_raw = _col("fpv8m_cos", 0.0)
    fp_v = _col("fp_blend_z", 0.0)
    is_core = _col("in_core_shard", 0.0) > 0.5
    is_t1 = _col("in_t1", 0.0) > 0.5

    mol_max_lib = np.zeros(n, dtype=np.float32)
    mol_max_core_fp8 = np.zeros(n, dtype=np.float32)
    cand_vs_core_fp8 = np.zeros(n, dtype=np.float32)
    cand_vs_t1_fp8 = np.zeros(n, dtype=np.float32)
    cand_vs_core_sc2 = np.zeros(n, dtype=np.float32)
    mol_max_core_nm = np.zeros(n, dtype=np.float32)
    cand_vs_core_nm = np.zeros(n, dtype=np.float32)
    nm_inv_rk = np.zeros(n, dtype=np.float32)
    fp_inv_rk = np.zeros(n, dtype=np.float32)

    for ii in mol_groups:
        mol_max_lib[ii] = float(np.max(spec_lib[ii]))
        cm = is_core[ii]
        tm = is_t1[ii]
        c_fp8 = float(np.max(fp8_raw[ii[cm]])) if cm.any() else 0.0
        t_fp8 = float(np.max(fp8_raw[ii[tm]])) if tm.any() else 0.0
        c_sc2 = float(np.max(sc2_raw[ii[cm]])) if cm.any() else 0.0
        c_nm = float(np.max(nm[ii[cm]])) if cm.any() else 0.0
        mol_max_core_fp8[ii] = c_fp8
        cand_vs_core_fp8[ii] = (fp8_raw[ii] - c_fp8).astype(np.float32)
        cand_vs_t1_fp8[ii] = (fp8_raw[ii] - t_fp8).astype(np.float32)
        cand_vs_core_sc2[ii] = (sc2_raw[ii] - c_sc2).astype(np.float32)
        mol_max_core_nm[ii] = c_nm
        cand_vs_core_nm[ii] = (nm[ii] - c_nm).astype(np.float32)
        ord_n = np.argsort(-nm[ii], kind="mergesort")
        rk_n = np.empty(len(ii), dtype=np.float32)
        rk_n[ord_n] = 1.0 / (np.arange(len(ii), dtype=np.float32) + 1.0)
        nm_inv_rk[ii] = rk_n
        ord_f = np.argsort(-fp_v[ii], kind="mergesort")
        rk_f = np.empty(len(ii), dtype=np.float32)
        rk_f[ord_f] = 1.0 / (np.arange(len(ii), dtype=np.float32) + 1.0)
        fp_inv_rk[ii] = rk_f

    df["mol_max_lib"] = mol_max_lib
    df["mol_max_core_fp8"] = mol_max_core_fp8
    df["cand_vs_core_fp8"] = cand_vs_core_fp8
    df["cand_vs_t1_fp8"] = cand_vs_t1_fp8
    df["cand_vs_core_sc2"] = cand_vs_core_sc2
    df["mol_max_core_nm"] = mol_max_core_nm
    df["cand_vs_core_nm"] = cand_vs_core_nm
    df["nm_inv_rk"] = nm_inv_rk
    df["fp_inv_rk"] = fp_inv_rk

    if not enable_v2_features:
        return df

    # =========================================================================
    # VER30 v2 Features (`G1` Atlas, `G2` Same-Formula, `G3` 3-Family RRF/PoE,
    # `G4` Live Raw/CoreCtx, `G5` Extra `_m2`, `struct10` Trimmed Consensus)
    # =========================================================================
    if formulas_by_smi is not None and "smiles" in df.columns:
        formulas = np.array([str(formulas_by_smi.get(str(s), "")) for s in df["smiles"].astype(str)], dtype=object)
    elif "_cand_formula" in df.columns:
        formulas = df["_cand_formula"].astype(str).to_numpy(dtype=object)
    elif "smiles" in df.columns:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        u_smis = set(df["smiles"].astype(str).tolist())
        fmap = {}
        for s in u_smis:
            mol = Chem.MolFromSmiles(s)
            fmap[s] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
        formulas = np.array([fmap.get(str(s), "") for s in df["smiles"].astype(str)], dtype=object)
    else:
        formulas = np.full(n, "", dtype=object)

    # Build (molecule_id, formula) groups without mutating df columns unnecessarily
    sf_map: dict[tuple[str, str], list[int]] = {}
    for row_i, (m_id, f_str) in enumerate(zip(df["molecule_id"].astype(str).tolist(), formulas.tolist())):
        sf_map.setdefault((m_id, str(f_str)), []).append(row_i)
    sf_groups = [np.asarray(idxs, dtype=np.int64) for idxs in sf_map.values()]

    new_cols: dict[str, np.ndarray] = {}

    # G1: ICEBERG Dict512 Atlas margins (0.0-safe if Atlas disabled)
    for c in ("atlas_comb", "atlas_wcos", "atlas_ent", "atlas_comb_z", "atlas_wcos_z", "atlas_ent_z", "atlas_has_hit"):
        new_cols[c] = _col(c, 0.0).astype(np.float32)
    ac_z = new_cols["atlas_comb_z"].astype(np.float64)
    new_cols["atlas_comb_z_m2"] = _group_m2(ac_z, mol_groups)
    new_cols["sf_m2_atlas_comb_z"] = _group_m2(ac_z, sf_groups)
    np_at = 0.85 * nm + 0.15 * ac_z
    new_cols["neural_plus_atlas_z"] = np_at.astype(np.float32)
    new_cols["neural_plus_atlas_z_m2"] = _group_m2(np_at, mol_groups)

    # G2a & G2b: Same-Formula Isomer Margins & Within-Formula Z-Scores
    for src, dst in (
        ("neural_mean_z", "sf_m2_nm"), ("fp_blend_z", "sf_m2_fp"), ("fpv8m_bce_z", "sf_m2_fp8"),
        ("mist_bce_z", "sf_m2_mist"), ("sc2_score_z", "sf_m2_sc2"), ("frnet_score_z", "sf_m2_frnet"),
        ("sphr_total_z", "sf_m2_sphr"), ("fsub_list_z", "sf_m2_fsub"), ("sgpt_total_z", "sf_m2_sgpt"),
        ("spgine_blend_z", "sf_m2_spgine"),
    ):
        new_cols[dst] = _group_m2(_col(src, 0.0), sf_groups)

    for src, dst in (
        ("neural_mean_z", "sf_z_nm"), ("fp_blend_z", "sf_z_fp"), ("mist_bce_z", "sf_z_mist"),
        ("sc2_score_z", "sf_z_sc2"), ("sphr_total_z", "sf_z_sphr"), ("fsub_list_z", "sf_z_fsub"),
        ("spgine_blend_z", "sf_z_spgine"), ("sgpt_total_z", "sf_z_sgpt"),
    ):
        new_cols[dst] = _group_z(_col(src, 0.0), sf_groups)

    # G2c: Cross-Formula Margin vs Best OTHER Formula in the Same Molecule
    fcf_v = _col("fcf_phys_ll", 0.0)
    phys_v = _col("phys_v1_z", 0.0)
    form_fcf_m2 = np.zeros(n, dtype=np.float32)
    form_phys_m2 = np.zeros(n, dtype=np.float32)
    form_nm_max_m2 = np.zeros(n, dtype=np.float32)
    form_spec_max_m2 = np.zeros(n, dtype=np.float32)
    cand_minus_form_mean_nm = np.zeros(n, dtype=np.float32)

    for ii in mol_groups:
        uniq_f: dict[str, list[int]] = {}
        for local_i, fstr in enumerate(formulas[ii]):
            uniq_f.setdefault(str(fstr), []).append(int(ii[local_i]))
        f_idxs = [np.asarray(v, dtype=np.int64) for v in uniq_f.values()]
        for idxs_f in f_idxs:
            if len(idxs_f) >= 2:
                cand_minus_form_mean_nm[idxs_f] = (nm[idxs_f] - float(np.mean(nm[idxs_f]))).astype(np.float32)
        if len(f_idxs) >= 2:
            for src_arr, dst_arr in (
                (fcf_v, form_fcf_m2), (phys_v, form_phys_m2), (nm, form_nm_max_m2), (spec_lib, form_spec_max_m2),
            ):
                f_max = np.array([float(np.max(src_arr[idxs_f])) for idxs_f in f_idxs], dtype=np.float64)
                p2 = np.argpartition(-f_max, 1)[:2]
                t1 = p2[0] if f_max[p2[0]] >= f_max[p2[1]] else p2[1]
                t2 = p2[1] if t1 == p2[0] else p2[0]
                v1, v2 = f_max[t1], f_max[t2]
                for fi_k, idxs_f in enumerate(f_idxs):
                    dst_arr[idxs_f] = float(v1 - v2) if fi_k == t1 else float(f_max[fi_k] - v1)

    new_cols["form_fcf_m2"] = form_fcf_m2
    new_cols["form_phys_m2"] = form_phys_m2
    new_cols["form_nm_max_m2"] = form_nm_max_m2
    new_cols["form_spec_max_m2"] = form_spec_max_m2
    new_cols["cand_minus_form_mean_nm"] = cand_minus_form_mean_nm

    # G3a: 3 Orthogonal Model Families (`F_FP`, `F_CROSS`, `F_GRAPH`) — auto-clean when 4 fp_bits cols are absent/zero
    _fp_bits_absent = all(
        float(np.max(np.abs(_col(mc, 0.0)))) == 0.0
        for mc in ("fpv7_bce_z", "fpv8m_bce_z", "dm4_bce_z", "sc2_score_z")
    ) if n > 0 else False
    if _fp_bits_absent:
        fam_fp = _col("mist_bce_z")
        fam_cross = (_col("sphr_total_z") + _col("spgine_blend_z") + _col("fsub_list_z") + _col("sgpt_total_z")) / 4.0
        fam_graph = _col("frnet_score_z")
    else:
        fam_fp = (_col("fpv7_bce_z") + _col("fpv8m_bce_z") + _col("dm4_bce_z") + _col("mist_bce_z")) / 4.0
        fam_cross = (_col("sphr_total_z") + _col("spgine_blend_z") + _col("fsub_list_z") + _col("sgpt_total_z")) / 4.0
        fam_graph = (_col("sc2_score_z") + _col("frnet_score_z")) / 2.0
    fam_mat = np.column_stack([fam_fp, fam_cross, fam_graph])
    fam_mean = np.mean(fam_mat, axis=1)
    fam_min = np.min(fam_mat, axis=1)
    fam_med = np.median(fam_mat, axis=1)
    rk_fp = _group_ranks_desc(fam_fp, mol_groups)
    rk_cr = _group_ranks_desc(fam_cross, mol_groups)
    rk_gr = _group_ranks_desc(fam_graph, mol_groups)
    new_cols["fam_fp_z"] = fam_fp.astype(np.float32)
    new_cols["fam_cross_z"] = fam_cross.astype(np.float32)
    new_cols["fam_graph_z"] = fam_graph.astype(np.float32)
    new_cols["fam_mean_z"] = fam_mean.astype(np.float32)
    new_cols["fam_min_z"] = fam_min.astype(np.float32)
    new_cols["fam_med_z"] = fam_med.astype(np.float32)
    new_cols["fam_m2_fp"] = _group_m2(fam_fp, mol_groups)
    new_cols["fam_m2_cross"] = _group_m2(fam_cross, mol_groups)
    new_cols["fam_m2_graph"] = _group_m2(fam_graph, mol_groups)
    new_cols["fam_m2_min"] = _group_m2(fam_min, mol_groups)
    new_cols["fam_m2_mean"] = _group_m2(fam_mean, mol_groups)
    new_cols["fam_sf_m2_mean"] = _group_m2(fam_mean, sf_groups)
    new_cols["fam_sf_m2_min"] = _group_m2(fam_min, sf_groups)
    new_cols["fam_top1_votes"] = (
        (rk_fp <= 1.5).astype(np.float32) + (rk_cr <= 1.5).astype(np.float32) + (rk_gr <= 1.5).astype(np.float32)
    )
    new_cols["fam_top3_votes"] = (
        (rk_fp <= 3.5).astype(np.float32) + (rk_cr <= 3.5).astype(np.float32) + (rk_gr <= 3.5).astype(np.float32)
    )

    # G3b: Reciprocal Rank Fusion (RRF@k=5) + Smooth Softmax MoE & Log-Softmax PoE + `struct10` trimmed consensus!
    if _fp_bits_absent:
        ten_models = [
            "mist_bce_z", "frnet_score_z",
            "sphr_total_z", "fsub_list_z", "sgpt_total_z", "spgine_blend_z",
        ]
    else:
        ten_models = [
            "fpv7_bce_z", "fpv8m_bce_z", "dm4_bce_z", "mist_bce_z",
            "sc2_score_z", "frnet_score_z",
            "sphr_total_z", "fsub_list_z", "sgpt_total_z", "spgine_blend_z",
        ]
    s10_mat = np.column_stack([_col(mc, 0.0) for mc in ten_models])
    s10_mean = np.mean(s10_mat, axis=1)
    s10_trim = np.mean(np.sort(s10_mat, axis=1)[:, 1:-1], axis=1)
    new_cols["struct10_mean_z"] = s10_mean.astype(np.float32)
    new_cols["struct10_mean_z_m2"] = _group_m2(s10_mean, mol_groups)
    new_cols["struct10_trim_z"] = s10_trim.astype(np.float32)
    new_cols["struct10_trim_z_m2"] = _group_m2(s10_trim, mol_groups)
    new_cols["neural_min_top5_m2"] = _group_m2(df["neural_min_top5"].to_numpy(np.float64), mol_groups)

    c_vs_core_s10 = np.zeros(n, dtype=np.float32)
    c_vs_t1_s10 = np.zeros(n, dtype=np.float32)
    for ii in mol_groups:
        cm = is_core[ii]
        tm = is_t1[ii]
        c_vs_core_s10[ii] = (s10_mean[ii] - (float(np.max(s10_mean[ii[cm]])) if cm.any() else 0.0)).astype(np.float32)
        c_vs_t1_s10[ii] = (s10_mean[ii] - (float(np.max(s10_mean[ii[tm]])) if tm.any() else 0.0)).astype(np.float32)
    new_cols["cand_vs_core_struct10"] = c_vs_core_s10
    new_cols["cand_vs_t1_struct10"] = c_vs_t1_s10

    rrf5 = np.zeros(n, dtype=np.float64)
    sf_rrf3 = np.zeros(n, dtype=np.float64)
    top3_cnt = np.zeros(n, dtype=np.float64)
    moe_p07 = np.zeros(n, dtype=np.float64)
    poe_lp07 = np.zeros(n, dtype=np.float64)
    moe_p12 = np.zeros(n, dtype=np.float64)
    sf_moe_p07 = np.zeros(n, dtype=np.float64)
    sf_poe_lp07 = np.zeros(n, dtype=np.float64)

    for j_m, mc in enumerate(ten_models):
        v = s10_mat[:, j_m]
        rk = _group_ranks_desc(v, mol_groups)
        rrf5 += 1.0 / (5.0 + rk)
        top3_cnt += (rk <= 3.5).astype(np.float64)
        sf_rk = _group_ranks_desc(v, sf_groups)
        sf_rrf3 += 1.0 / (3.0 + sf_rk)
        p07, lp07 = _group_softmax_and_logsoftmax(v, mol_groups, temp=0.7)
        p12, _ = _group_softmax_and_logsoftmax(v, mol_groups, temp=1.2)
        moe_p07 += p07
        poe_lp07 += lp07
        moe_p12 += p12
        sp07, slp07 = _group_softmax_and_logsoftmax(v, sf_groups, temp=0.7)
        sf_moe_p07 += sp07
        sf_poe_lp07 += slp07

    inv_nm = 1.0 / float(len(ten_models))
    moe_p07 *= inv_nm; poe_lp07 *= inv_nm; moe_p12 *= inv_nm
    sf_moe_p07 *= inv_nm; sf_poe_lp07 *= inv_nm
    new_cols["rrf_k5"] = rrf5.astype(np.float32)
    new_cols["rrf_k5_m2"] = _group_m2(rrf5, mol_groups)
    new_cols["sf_rrf_k3"] = sf_rrf3.astype(np.float32)
    new_cols["sf_rrf_k3_m2"] = _group_m2(sf_rrf3, sf_groups)
    new_cols["model_top3_count"] = top3_cnt.astype(np.float32)
    new_cols["moe_prob_t07"] = moe_p07.astype(np.float32)
    new_cols["moe_prob_t07_m2"] = _group_m2(moe_p07, mol_groups)
    new_cols["poe_logp_t07"] = poe_lp07.astype(np.float32)
    new_cols["poe_logp_t07_m2"] = _group_m2(poe_lp07, mol_groups)
    new_cols["moe_prob_t12"] = moe_p12.astype(np.float32)
    new_cols["sf_moe_prob_t07"] = sf_moe_p07.astype(np.float32)
    new_cols["sf_poe_logp_t07"] = sf_poe_lp07.astype(np.float32)
    new_cols["sf_poe_logp_t07_m2"] = _group_m2(sf_poe_lp07, sf_groups)

    # G4a: Live Stage-B raw sub-head z-scores
    for subc in ("sphr_ent", "fsub_match", "sgpt_dual"):
        new_cols[f"{subc}_z"] = _group_z(_col(subc, 0.0), mol_groups, clip=4.0)

    # G4b: Multi-Model Core-vs-C3 & T1-vs-C3 Raw Context
    for src, tag in (
        ("sphr_total", "sphr"), ("spgine_blend", "spgine"), ("fsub_list", "fsub"),
        ("sgpt_total", "sgpt"), ("mist_bce", "mist"), ("neural_mean_z", "nm"),
    ):
        arr = _col(src, 0.0)
        c_diff = np.zeros(n, dtype=np.float32)
        t_diff = np.zeros(n, dtype=np.float32)
        c_max_arr = np.zeros(n, dtype=np.float32)
        for ii in mol_groups:
            cm = is_core[ii]
            tm = is_t1[ii]
            cm_v = float(np.max(arr[ii[cm]])) if cm.any() else 0.0
            tm_v = float(np.max(arr[ii[tm]])) if tm.any() else 0.0
            c_max_arr[ii] = cm_v
            c_diff[ii] = (arr[ii] - cm_v).astype(np.float32)
            t_diff[ii] = (arr[ii] - tm_v).astype(np.float32)
        if tag != "nm":  # v1 already computed cand_vs_core_nm bit-identically
            new_cols[f"cand_vs_core_{tag}"] = c_diff
        new_cols[f"cand_vs_t1_{tag}"] = t_diff
        if tag in ("sphr", "spgine", "fsub"):
            new_cols[f"mol_max_core_{tag}"] = c_max_arr

    # G5: Remaining `_m2` margins
    for mc in (
        "frnet_score_z", "sgpt_total_z", "fpv7_bce_z", "fpv8m_bce_z", "dm4_bce_z",
        "fcf_phys_ll_z", "phys_v1_z", "ps_tani_weighted", "n1c_max_cos",
    ):
        new_cols[f"{mc}_m2"] = _group_m2(_col(mc, 0.0), mol_groups)

    # Single clean assignment (silence pandas fragmentation warnings cleanly across pandas 2.x/3.x)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        for ck, cv in new_cols.items():
            if ck not in df.columns:
                df[ck] = cv
    return df


def add_stage1_listwise_context_inplace(
    df: pd.DataFrame,
    s1_logit: np.ndarray,
    *,
    formulas_by_smi: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Compute the exact 10 listwise competition features from Stage-1 logits for a Stage-2 monotone refiner."""
    n = len(df)
    s1 = np.asarray(s1_logit, dtype=np.float64)
    s1 = np.where(np.isfinite(s1), s1, 0.0)
    mol_groups = [np.asarray(idx, dtype=np.int64) for idx in df.groupby("molecule_id", sort=False).groups.values()]

    if formulas_by_smi is not None and "smiles" in df.columns:
        formulas = [str(formulas_by_smi.get(str(s), "")) for s in df["smiles"].astype(str)]
    else:
        formulas = [""] * n
    sf_map: dict[tuple[str, str], list[int]] = {}
    for row_i, (m_id, f_str) in enumerate(zip(df["molecule_id"].astype(str).tolist(), formulas)):
        sf_map.setdefault((m_id, f_str), []).append(row_i)
    sf_groups = [np.asarray(idxs, dtype=np.int64) for idxs in sf_map.values()]

    p_sm, _ = _group_softmax_and_logsoftmax(s1, mol_groups, temp=1.0)
    is_core = (pd.to_numeric(df["in_core_shard"], errors="coerce").to_numpy(np.float64) > 0.5) if "in_core_shard" in df.columns else np.zeros(n, dtype=bool)
    is_t1 = (pd.to_numeric(df["in_t1"], errors="coerce").to_numpy(np.float64) > 0.5) if "in_t1" in df.columns else np.zeros(n, dtype=bool)

    s1_vs_core = np.zeros(n, dtype=np.float32)
    s1_vs_t1 = np.zeros(n, dtype=np.float32)
    s1_max_core = np.zeros(n, dtype=np.float32)
    s1_ent = np.zeros(n, dtype=np.float32)
    for ii in mol_groups:
        cm = is_core[ii]
        tm = is_t1[ii]
        mc = float(np.max(s1[ii[cm]])) if cm.any() else 0.0
        mt = float(np.max(s1[ii[tm]])) if tm.any() else 0.0
        s1_max_core[ii] = mc
        s1_vs_core[ii] = (s1[ii] - mc).astype(np.float32)
        s1_vs_t1[ii] = (s1[ii] - mt).astype(np.float32)
        pp = np.clip(p_sm[ii], 1e-9, 1.0)
        s1_ent[ii] = float(-(pp * np.log(pp)).sum())

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        df["s1_logit"] = s1.astype(np.float32)
        df["s1_logit_m2"] = _group_m2(s1, mol_groups)
        df["s1_logit_m3"] = _group_m3(s1, mol_groups)
        df["s1_softmax_p"] = p_sm.astype(np.float32)
        df["s1_softmax_p_m2"] = _group_m2(p_sm, mol_groups)
        df["s1_cand_vs_core"] = s1_vs_core
        df["s1_cand_vs_t1"] = s1_vs_t1
        df["s1_mol_max_core"] = s1_max_core
        df["s1_mol_entropy"] = s1_ent
        df["s1_sf_m2"] = _group_m2(s1, sf_groups)
    return df


def apply_high_conf_s1_lib_lock(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    cos_min: float = 0.90,
    margin_min: float = 0.15,
    lock_boost: float = 5.0,
) -> tuple[np.ndarray, int]:
    """Optional S1 spectral-library top-lock (strictly opt-in; OFF by default!)."""
    out = np.asarray(scores, dtype=np.float64).copy()
    if "spec_lib_max_cos" not in df.columns or "spec_lib_max_cos_m2" not in df.columns:
        return out, 0
    sl = pd.to_numeric(df["spec_lib_max_cos"], errors="coerce").to_numpy(np.float64)
    sl_m2 = pd.to_numeric(df["spec_lib_max_cos_m2"], errors="coerce").to_numpy(np.float64)
    locked = np.isfinite(sl) & np.isfinite(sl_m2) & (sl >= float(cos_min)) & (sl_m2 >= float(margin_min))
    n_locked = int(locked.sum())
    if n_locked > 0:
        out[locked] += float(lock_boost)
    return out, n_locked
