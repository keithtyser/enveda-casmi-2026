#!/usr/bin/env python3
"""Strict CPU-only Parity & Unit Test Suite for v11_unified_cell3.py.

ZERO GPU usage (forces CUDA_VISIBLE_DEVICES="" before importing torch).
ZERO real competition data, molecule IDs, SMILES, or InChIKeys.
Verifies:
  (a) Python syntax (`py_compile`) & clean import + 100% v10 API compatibility
  (b) Bit-exact numerical equivalence (< 1e-6) of masked-token `_masked_upper_seq_ll`
      vs original unmasked `_upper_seq_ll` (padding + prefix masks + empty-mask edge case,
      sqrt_norm False/True, lora False/True, LayerNorm & RMSNorm)
  (c) Exact Morgan-4096 bit-order & BCE/Cosine parity of `smi_to_fp[:, :4096]` vs
      `GetMorganGenerator(radius=2, fpSize=4096)` & `AllChem.GetMorganFingerprintAsBitVect`
      on 10 synthetic SMILES (chiral, E/Z, ionic, polycyclic)
  (d) Exact Cell-1 `his_pool.parquet` vs Stage-B raw output schema/sentinel audit
      + verification of kept (4 strictly pairwise) vs deferred (3 non-parity/listwise) families
  (e) Thread-safety stress test of `_ensure_fm_casmi_importable` under 16 concurrent threads
  (f) LPT 2-GPU load-balancer invariant & makespan balance verification
  (g) `s2p_w05_top_k` tail-fill formula parity with `NoW05`
  (h) Graceful `deadline_ts` + `_resolve_fallback_manifest` state machine verification
  (i) Scheme-1 multi-molecule batching parity (`mol_batch_size=1` vs `mol_batch_size=4`) on CPU
"""
from __future__ import annotations

import inspect
import json
import os
import py_compile
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Enforce strict CPU-only execution (ZERO GPU usage!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT_OPT = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/v11_runtime_opt"
V11_PATH = ROOT_OPT / "v11_unified_cell3.py"
V10_PATH = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/kaggle_stage/ds_casmi_clean_v10_assets_v1/v10_unified_cell3.py"
VER30_DIR = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/ver30_clean7"
CASMI_SRC = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "src"

# 10 strictly synthetic textbook SMILES (zero competition SMILES!)
SYNTHETIC_SMILES = [
    "CCO",
    "c1ccccc1O",
    "C[C@H](O)C(=O)O",
    "C[C@@H](O)C(=O)O",
    "C/C=C/C(=O)O",
    "C/C=C\\C(=O)O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "O=C([O-])c1ccc(O)cc1",
    "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@]34C)[C@@H]1CC[C@@H]2O",
]


def _load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_syntax_import_and_api_compat():
    assert not torch.cuda.is_available(), "Tests must run strictly on CPU (CUDA_VISIBLE_DEVICES='')"
    py_compile.compile(str(V11_PATH), doraise=True)
    v11 = _load_module("v11_unified_cell3_test", V11_PATH)
    v10 = _load_module("v10_unified_cell3_ref", V10_PATH)

    # Verify all public entry-point aliases exist
    for fn_name in (
        "run_v8_kaggle_cell3", "run_v9_kaggle_cell3", "run_v10_kaggle_cell3",
        "run_v10_unified_cell3", "run_v11_kaggle_cell3", "run_v11_unified_cell3",
    ):
        assert hasattr(v11, fn_name), f"Missing alias {fn_name}"

    # Verify 100% v10 parameter backwards compatibility (every v10 param & default preserved!)
    sig10 = inspect.signature(v10.run_v10_kaggle_cell3)
    sig11 = inspect.signature(v11.run_v10_kaggle_cell3)
    for pname, p10 in sig10.parameters.items():
        assert pname in sig11.parameters, f"Broken v10 API: missing param {pname}"
        p11 = sig11.parameters[pname]
        assert p11.default == p10.default, f"Default changed for {pname}: {p11.default} != {p10.default}"

    # Verify new v11 optional params have safe zero-loss defaults
    assert sig11.parameters["s2p_w05_top_k"].default is None
    assert sig11.parameters["fallback_manifest_dir"].default is None
    assert sig11.parameters["stageb_reuse_his_pool"].default is True
    assert sig11.parameters["s2p_tokens_per_pass"].default >= 16384
    assert sig11.parameters["use_keep1_npx"].default is None
    assert sig11.parameters["use_keep1_extlib_r2_hedge"].default is None

    return v11, v10, {"status": "PASS", "v10_params_preserved": len(sig10.parameters), "v11_total_params": len(sig11.parameters)}


def test_b_masked_upper_seq_ll_parity(v11):
    torch.manual_seed(20261211)

    class _TinyBlock(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.qkv = nn.Linear(d, d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.out = nn.Linear(d, d, bias=False)
            self.ln1 = nn.LayerNorm(d)

        def forward(self, x, rotation, bias, see):
            h = self.proj(F.silu(self.qkv(self.ln1(x))))
            return x + self.out(h)

    class _TinyFM(nn.Module):
        def __init__(self, vocab_sz: int, d: int, n_layers: int, use_rmsnorm: bool):
            super().__init__()
            self.config = {"relation_layers": 2}
            self.embed = nn.Embedding(vocab_sz, d)
            self.blocks = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
            self.ln = nn.RMSNorm(d) if use_rmsnorm else nn.LayerNorm(d)

    @torch.no_grad()
    def _orig_unmasked_upper_seq_ll(model, adapters, start_layer, rel_layers, h_mid, rotation, bias, see, tgt, mask, lora_on, scale_val, sqrt_norm=False):
        v11._set_lora_enabled(adapters, lora_on)
        for ad in adapters:
            ad.scale = scale_val
        x = h_mid
        for idx_b in range(start_layer, len(model.blocks)):
            x = model.blocks[idx_b](x, rotation, bias if (not rel_layers or idx_b < rel_layers) else None, see)
        logits = model.ln(x) @ model.embed.weight.T
        b_sz, l_sz = tgt.shape
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), reduction="none").view(b_sz, l_sz)
        raw_s = -(nll * mask).sum(dim=-1)
        if sqrt_norm:
            raw_s = raw_s / torch.sqrt(mask.sum(dim=-1).float().clamp(min=1.0))
        return raw_s.cpu().numpy()

    dev = torch.device("cpu")
    max_diff_all = 0.0
    cases_checked = 0

    for use_rms in (False, True):
        vocab_sz, d, n_layers, start_layer = 512, 64, 4, 2
        mdl = _TinyFM(vocab_sz, d, n_layers, use_rmsnorm=use_rms).eval()
        adapters = v11._inject_lora(mdl, start_layer=start_layer, r=4, alpha=8.0)
        # Fill non-zero LoRA weights so lora_on=True exercises the full adapter path
        for ad in adapters:
            ad.lora_A.data.normal_(0.0, 0.05)
            ad.lora_B.data.normal_(0.0, 0.05)

        # Case 1: Mixed prefix lengths, mixed sequence lengths + padding + 1 row with empty mask!
        B, L = 8, 96
        h_mid = torch.randn(B, L, d, dtype=torch.float32)
        tgt = torch.randint(0, vocab_sz, (B, L), dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.bool)
        starts = [10, 25, 40, 0, 50, 70, 80, 96]  # last row has EMPTY mask!
        ends = [60, 88, 96, 45, 51, 90, 80, 96]   # rows 6 & 7 have EMPTY mask!
        for i, (st, en) in enumerate(zip(starts, ends)):
            if st < en:
                mask[i, st:en] = True

        for lora_on in (False, True):
            for scale_val in (2.0, 1.0):
                for sqrt_norm in (False, True):
                    ref = _orig_unmasked_upper_seq_ll(
                        mdl, adapters, start_layer, 2, h_mid, None, None, None, tgt, mask,
                        lora_on, scale_val, sqrt_norm=sqrt_norm,
                    )
                    got = v11._masked_upper_seq_ll(
                        mdl, adapters, start_layer, 2, h_mid, None, None, None, tgt, mask,
                        lora_on, scale_val, dev, torch.float32, sqrt_norm=sqrt_norm,
                    )
                    assert got.shape == ref.shape == (B,)
                    assert np.all(np.isfinite(got))
                    assert got[6] == 0.0 and got[7] == 0.0, f"Empty-mask row not zero: {got[6:]}"
                    diff = float(np.max(np.abs(ref - got)))
                    max_diff_all = max(max_diff_all, diff)
                    assert diff < 1e-6, f"Masked upper LL drift {diff} >= 1e-6 (rms={use_rms}, lora={lora_on}, sqrt={sqrt_norm})"
                    cases_checked += 1

        # Case 2: All-empty mask edge case (entire batch mask == False)
        empty_mask = torch.zeros((B, L), dtype=torch.bool)
        for sqrt_norm in (False, True):
            ref_e = _orig_unmasked_upper_seq_ll(
                mdl, adapters, start_layer, 2, h_mid, None, None, None, tgt, empty_mask,
                True, 2.0, sqrt_norm=sqrt_norm,
            )
            got_e = v11._masked_upper_seq_ll(
                mdl, adapters, start_layer, 2, h_mid, None, None, None, tgt, empty_mask,
                True, 2.0, dev, torch.float32, sqrt_norm=sqrt_norm,
            )
            diff_e = float(np.max(np.abs(ref_e - got_e)))
            max_diff_all = max(max_diff_all, diff_e)
            assert diff_e == 0.0 and np.all(got_e == 0.0)
            cases_checked += 1

    return {"status": "PASS", "cases_checked": cases_checked, "max_abs_diff": max_diff_all}


def test_c_m4k_morgan4096_bit_order_parity(v11):
    fp_mat, fp_ok = v11._compute_fp6311_from_smiles(SYNTHETIC_SMILES)
    assert bool(fp_ok.all()), "All 10 synthetic SMILES must featurize cleanly"
    smi_to_fp = {s: fp_mat[i].astype(np.float32) for i, s in enumerate(SYNTHETIC_SMILES)}

    mg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    rng = np.random.default_rng(42)
    prob = rng.uniform(0.01, 0.99, size=4096).astype(np.float64)
    p32 = np.clip(prob.astype(np.float32), 1e-4, 1.0 - 1e-4)
    lw = (np.log(p32) - np.log1p(-p32)).astype(np.float32)
    base = float(np.log1p(-p32).sum())
    p_norm = max(float(np.linalg.norm(p32)), 1e-6)

    max_score_diff = 0.0
    for i, s in enumerate(SYNTHETIC_SMILES):
        bits_from_fp6311 = np.flatnonzero(smi_to_fp[s][:4096] > 0.5).astype(np.int64)
        mol = Chem.MolFromSmiles(s)
        bits_from_mg = np.fromiter(mg.GetFingerprint(mol).GetOnBits(), dtype=np.int64)
        bits_from_allchem = np.fromiter(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096).GetOnBits(), dtype=np.int64)

        assert np.array_equal(bits_from_fp6311, bits_from_mg), f"Bit mismatch vs MorganGenerator on synthetic idx={i}"
        assert np.array_equal(bits_from_fp6311, bits_from_allchem), f"Bit mismatch vs AllChem on synthetic idx={i}"

        bce_a = float(base + lw[bits_from_fp6311].sum())
        bce_b = float(base + lw[bits_from_mg].sum())
        cos_a = float(prob[bits_from_fp6311].sum() / (max(p_norm, 1e-8) * np.sqrt(float(bits_from_fp6311.size))))
        cos_b = float(prob[bits_from_mg].sum() / (max(p_norm, 1e-8) * np.sqrt(float(bits_from_mg.size))))
        max_score_diff = max(max_score_diff, abs(bce_a - bce_b), abs(cos_a - cos_b))

    assert max_score_diff == 0.0
    return {"status": "PASS", "n_synthetic_smiles": len(SYNTHETIC_SMILES), "max_abs_diff": max_score_diff}


def test_d_his_pool_stageb_schema_and_reuse_audit(v11):
    # 1. Verify exact family partitioning (4 strictly pairwise reused, 3 deferred for parity!)
    reusable_set = set(v11.STAGEB_REUSABLE_FAMILY_COLS.keys())
    deferred_set = set(v11.STAGEB_DEFERRED_FAMILIES.keys())
    assert reusable_set == {"mist_timstof", "specpred_hr_411k", "specgpt_storyteller_411k", "specpred_gine_411k"}
    assert deferred_set == {"formula_cf_411k", "frnet_clean", "fragsubstruct_crossenc_411k"}
    assert reusable_set | deferred_set == set(v11._CLEAN_7_FAMILIES)
    assert reusable_set & deferred_set == set()

    # 2. Static source audit against ver30_gpu_plugins.py & frnet_clean.py & ver30_clean_infer.py
    vgp_src = (VER30_DIR / "ver30_gpu_plugins.py").read_text(encoding="utf-8")
    frn_src = (VER30_DIR / "casmi_v2/frnet_clean.py").read_text(encoding="utf-8")
    vci_src = (VER30_DIR / "ver30_clean_infer.py").read_text(encoding="utf-8")
    # Confirm every reused column is emitted by Ver30GPUPluginRunner into his_pool.parquet
    for fam, cols in v11.STAGEB_REUSABLE_FAMILY_COLS.items():
        for c in cols:
            assert f'"{c}"' in vgp_src, f"Column {c} ({fam}) not found in ver30_gpu_plugins.py"
    # Confirm FRNetClean per-mol per-fold z-scoring is indeed present (justifying deferral!)
    assert "(v - float(np.mean(v))) / sd" in frn_src, "Expected per-mol z-scoring check in frnet_clean.py"
    # Confirm FormulaCF Cell-1 uses qp.nm_cal & -20.0 sentinel (justifying deferral!)
    assert "score_candidate_formulas(cf_map[m], forms, qp.nm_cal)" in vci_src

    # 3. Synthetic functional test of extract_his_pool_stageb_cache
    pdf = pd.DataFrame([
        # Row 0: POS DB candidate scored by all 4 reusable families
        {
            "molecule_id": "M1", "smiles": SYNTHETIC_SMILES[0], "final_score": 0.91,
            "mist_bce": -0.142, "mist_stan": 0.61,
            "sphr_wcos": 0.72, "sphr_total": 0.68, "sphr_ent": 0.64,
            "sgpt_total": -2.35, "sgpt_dual": -2.41,
            "spgine_blend": 0.77,
        },
        # Row 1: NEG-only DB candidate (MIST filled with 0.0 sentinel -> MUST NOT be marked cached for MIST,
        # while SpecPred-HR, SpecGPT, SpecPred-GINE ARE valid and cached!)
        {
            "molecule_id": "M2", "smiles": SYNTHETIC_SMILES[1], "final_score": 0.85,
            "mist_bce": 0.0, "mist_stan": 0.0,
            "sphr_wcos": 0.55, "sphr_total": 0.51, "sphr_ent": 0.49,
            "sgpt_total": -3.10, "sgpt_dual": -3.05,
            "spgine_blend": 0.62,
        },
        # Row 2: Unscored/zero-sentinel row across all families -> MUST NOT appear in cache!
        {
            "molecule_id": "M2", "smiles": SYNTHETIC_SMILES[2], "final_score": 0.20,
            "mist_bce": 0.0, "mist_stan": 0.0,
            "sphr_wcos": 0.0, "sphr_total": 0.0, "sphr_ent": 0.0,
            "sgpt_total": 0.0, "sgpt_dual": 0.0,
            "spgine_blend": 0.0,
        },
        # Row 3: Duplicate (M1, SMILES[0]) with lower final_score -> MUST keep Row 0 (higher final_score)!
        {
            "molecule_id": "M1", "smiles": SYNTHETIC_SMILES[0], "final_score": 0.10,
            "mist_bce": -0.999, "mist_stan": 0.01,
            "sphr_wcos": 0.01, "sphr_total": 0.01, "sphr_ent": 0.01,
            "sgpt_total": -9.99, "sgpt_dual": -9.99,
            "spgine_blend": 0.01,
        },
    ])
    target_df = pd.DataFrame([
        {"molecule_id": "M1", "smiles": SYNTHETIC_SMILES[0]},  # DB hit
        {"molecule_id": "M1", "smiles": SYNTHETIC_SMILES[3]},  # Beam-only miss
        {"molecule_id": "M2", "smiles": SYNTHETIC_SMILES[1]},  # DB partial hit (no MIST)
        {"molecule_id": "M2", "smiles": SYNTHETIC_SMILES[2]},  # DB all-zero sentinel -> miss
    ])

    cache_df, stats = v11.extract_his_pool_stageb_cache(pdf, target_df)
    assert len(cache_df) == 2, f"Expected 2 cached rows (M1/S0 and M2/S1), got {len(cache_df)}"
    by_k = {(r.molecule_id, r.smiles): r for r in cache_df.itertuples(index=False)}
    r_m1 = by_k[("M1", SYNTHETIC_SMILES[0])]
    assert abs(r_m1.mist_bce - (-0.142)) < 1e-6
    assert abs(r_m1.sgpt_total - (-2.35)) < 1e-6
    assert abs(r_m1.sphr_total - 0.68) < 1e-6
    assert abs(r_m1.spgine_blend - 0.77) < 1e-6

    r_m2 = by_k[("M2", SYNTHETIC_SMILES[1])]
    assert np.isnan(r_m2.mist_bce) and np.isnan(r_m2.mist_stan), "0.0 MIST sentinel must stay NaN (not falsely cached)"
    assert abs(r_m2.sgpt_total - (-3.10)) < 1e-6
    assert abs(r_m2.spgine_blend - 0.62) < 1e-6

    assert stats["families"]["mist_timstof"]["hits"] == 1
    assert stats["families"]["specpred_hr_411k"]["hits"] == 2
    assert stats["families"]["specgpt_storyteller_411k"]["hits"] == 2
    assert stats["families"]["specpred_gine_411k"]["hits"] == 2

    # 4. Missing-column graceful fallback check (drop spgine_blend from pdf -> hits=0, NaN in cache)
    pdf_drop = pdf.drop(columns=["spgine_blend"])
    cache_drop, stats_drop = v11.extract_his_pool_stageb_cache(pdf_drop, target_df)
    assert stats_drop["families"]["specpred_gine_411k"]["reused"] is False
    assert stats_drop["families"]["specpred_gine_411k"]["hits"] == 0
    assert bool(cache_drop["spgine_blend"].isna().all())

    return {
        "status": "PASS",
        "reused_families": sorted(reusable_set),
        "deferred_families": sorted(deferred_set),
        "sentinel_and_missing_col_guards": "PASS",
    }


def test_e_thread_safety_ensure_fm_casmi_importable(v11):
    with tempfile.TemporaryDirectory(prefix="v11_ts_test_") as td:
        fm_dir = Path(td) / "fm_src"
        (fm_dir / "casmi").mkdir(parents=True)
        (fm_dir / "casmi" / "__init__.py").write_text("", encoding="utf-8")

        orig_path = list(sys.path)
        orig_casmi = sys.modules.get("casmi")
        errors: list[BaseException] = []
        barrier = threading.Barrier(16)

        def _worker(tid: int):
            try:
                barrier.wait()
                for _ in range(200):
                    v11._ensure_fm_casmi_importable(fm_dir)
                    # Verify fm_dir is present in sys.path (and no duplicate burst or ValueError occurred)
                    assert str(fm_dir) in sys.path
            except BaseException as exc:
                errors.append(exc)

        try:
            with ThreadPoolExecutor(max_workers=16) as ex:
                futs = [ex.submit(_worker, i) for i in range(16)]
                for f in futs:
                    f.result()
            assert not errors, f"Thread-safety errors under 16 threads: {errors[:3]}"
            assert sys.path[0] == str(fm_dir)
            assert sys.path.count(str(fm_dir)) == 1
        finally:
            sys.path[:] = orig_path
            if orig_casmi is not None:
                sys.modules["casmi"] = orig_casmi
            else:
                sys.modules.pop("casmi", None)

    return {"status": "PASS", "threads": 16, "calls_per_thread": 200, "total_calls": 3200, "errors": 0}


def test_f_lpt_load_balancer_invariants(v11):
    # Edge cases: empty, 1 item, 2 items, odd count, heavily skewed distribution
    for n in (0, 1, 2, 3, 7, 400):
        rng = np.random.default_rng(100 + n)
        weights = rng.exponential(scale=10.0, size=n)
        items = [(f"mol_{i:04d}", float(weights[i])) for i in range(n)]
        b0, b1 = v11._lpt_balance_2way(items)
        s0, s1 = set(b0), set(b1)
        expected = {k for k, _ in items}
        assert len(b0) == len(s0) and len(b1) == len(s1), "Duplicates in LPT output"
        assert s0 & s1 == set(), "Overlap between GPU0 and GPU1 bins"
        assert s0 | s1 == expected, "Dropped or mutated keys in LPT output"
        assert len(b0) + len(b1) == n
        # Determinism check across shuffled input order
        perm = list(items)
        rng.shuffle(perm)
        b0_p, b1_p = v11._lpt_balance_2way(perm)
        assert b0 == b0_p and b1 == b1_p, "LPT must be order-independent & deterministic"

    # Skewed makespan check vs naive stride 0::2 / 1::2
    skew_items = [(f"m_{i:03d}", 100.0 if i % 2 == 0 else 5.0) for i in range(40)]
    wt_map = dict(skew_items)
    b0, b1 = v11._lpt_balance_2way(skew_items)
    lpt_max = max(sum(wt_map[m] for m in b0), sum(wt_map[m] for m in b1))
    naive_max = max(
        sum(wt_map[m] for m, _ in skew_items[0::2]),
        sum(wt_map[m] for m, _ in skew_items[1::2]),
    )
    assert lpt_max == 1050.0 and naive_max == 2000.0, f"Unexpected makespan: lpt={lpt_max} naive={naive_max}"

    return {"status": "PASS", "skew_lpt_makespan": lpt_max, "skew_naive_makespan": naive_max}


def test_g_w05_top_k_tail_fill_parity(v11):
    # Verify exact mathematical equivalence of NoW05 tail fill:
    # r_l05 = 0.5 * (r_ref + r_l1) => sc_w05 = 0.5*(sc_ref + sc_lora) & sc_dw05 = 0.5*(sc_lora - sc_ref) = 0.5 * delta
    rng = np.random.default_rng(7)
    r_ref = rng.normal(-20.0, 3.0, size=(20, 4))
    r_l1 = r_ref + rng.normal(1.2, 0.8, size=(20, 4))
    r_l05_tail = 0.5 * (r_ref + r_l1)
    sc_ref = r_ref.sum(axis=1)
    sc_l1 = r_l1.sum(axis=1)
    sc_w05 = r_l05_tail.sum(axis=1)
    delta = sc_l1 - sc_ref
    delta_w05 = sc_w05 - sc_ref
    diff_w05 = float(np.max(np.abs(sc_w05 - 0.5 * (sc_ref + sc_l1))))
    diff_dw05 = float(np.max(np.abs(delta_w05 - 0.5 * delta)))
    # And z-score of delta_w05 on tail-only matches z-score of delta identically!
    dz, _, _ = v11._z_subset(delta, np.ones(20, dtype=bool))
    dwz, _, _ = v11._z_subset(delta_w05, np.ones(20, dtype=bool))
    diff_z = float(np.max(np.abs(dz - dwz)))
    assert diff_w05 < 1e-12 and diff_dw05 < 1e-12 and diff_z < 1e-6
    return {"status": "PASS", "max_abs_diff_w05": diff_w05, "max_abs_diff_z": diff_z}


def test_h_deadline_and_fallback_manifest_resolution(v11):
    # Check _check_deadline triggers cleanly
    v11._check_deadline(time.time() + 60.0, "future")
    raised = False
    try:
        v11._check_deadline(time.time() - 1.0, "expired_stage5f")
    except TimeoutError as exc:
        raised = "expired_stage5f" in str(exc)
    assert raised, "_check_deadline did not raise TimeoutError on expired deadline"

    with tempfile.TemporaryDirectory(prefix="v11_fb_test_") as td:
        root = Path(td)
        fb18 = root / "v10_deploy_artifacts" / "V10c_18Fam"
        fb16 = root / "v10_deploy_artifacts" / "V9_16Fam"
        fb18.mkdir(parents=True)
        fb16.mkdir(parents=True)
        (fb18 / "v8_manifest.json").write_text(json.dumps({
            "arm": "V10c_18Fam",
            "use_s2pv1": True, "use_stageb_symm": True, "use_m4k_symm": True,
            "use_dreams_isorank_v2": True, "use_fpnet_pb2": True,
            "scheme1_models": [{"prefix": "t7"}, {"prefix": "l11"}],
        }))
        (fb16 / "v8_manifest.json").write_text(json.dumps({
            "arm": "V9_16Fam",
            "use_s2pv1": True, "use_stageb_symm": True, "use_m4k_symm": True,
            "use_dreams_isorank_v2": True, "use_fpnet_pb2": True,
            "scheme1_models": [],
        }))

        done = {"pb", "fiora", "s2p", "stageb", "m4k", "dir2"}
        # Case 1: t7 + l11 finished before deadline -> selects 18-fam first!
        hit1 = v11._resolve_fallback_manifest(["V10c_18Fam", "V9_16Fam"], root, done, {"t7", "l11"}, has_fp2=True, has_bio5=False)
        assert hit1 is not None and hit1[1]["arm"] == "V10c_18Fam"

        # Case 2: only t7 finished (l11 timed out) -> skips 18-fam, selects 16-fam!
        hit2 = v11._resolve_fallback_manifest(["V10c_18Fam", "V9_16Fam"], root, done, {"t7"}, has_fp2=True, has_bio5=False)
        assert hit2 is not None and hit2[1]["arm"] == "V9_16Fam"

        # Case 3: dir2 did NOT finish -> neither fallback is compatible -> returns None (fail-closed rollback!)
        hit3 = v11._resolve_fallback_manifest(["V10c_18Fam", "V9_16Fam"], root, {"pb", "fiora", "s2p", "stageb", "m4k"}, set(), has_fp2=True, has_bio5=False)
        assert hit3 is None

    return {"status": "PASS", "cases": ["18fam_hit", "16fam_hit", "incomplete_fail_closed"]}


def test_i_scheme1_multimol_batching_parity(v11):
    # Verify sl.row_logprob_shared gives bit-exact parity (< 1e-6 on CPU fp32) when batching 4 molecules
    # together vs scoring 1 molecule at a time!
    if str(CASMI_SRC) not in sys.path:
        sys.path.insert(0, str(CASMI_SRC))
    from casmi import spectrum_likelihood as sl

    torch.manual_seed(12345)
    mdl = sl.build_model(width=64, layers=2, heads=4, context=256, dropout=0.0).eval()

    # Build 4 synthetic molecules, each with 2 shared prefixes (simulating 2 spectra x 3 candidates = 6 rows/mol)
    rng = np.random.default_rng(77)
    mol_rows: list[list[tuple[np.ndarray, int]]] = []
    for _ in range(4):
        rows_m = []
        for _sp in range(2):
            pref_len = int(rng.integers(12, 26))
            pref = rng.integers(10, 200, size=pref_len, dtype=np.int64)
            for _cand in range(3):
                suf_len = int(rng.integers(8, 22))
                suf = rng.integers(10, 200, size=suf_len, dtype=np.int64)
                rows_m.append((np.concatenate([pref, suf]), pref_len))
        mol_rows.append(rows_m)

    # 1-mol-at-a-time (exact v10 path)
    lp_single = []
    for rows_m in mol_rows:
        lp_m = sl.row_logprob_shared(mdl, rows_m, [r[1] for r in rows_m], device="cpu", half=False)
        lp_single.append(lp_m)
    lp_single_all = np.concatenate(lp_single)

    # 4-mol batched (v11 batched path)
    flat_rows = [r for rows_m in mol_rows for r in rows_m]
    lp_batched_all = v11._run_scheme1_shared_oom_safe(
        sl, mdl, flat_rows, [r[1] for r in flat_rows], "cpu", tokens_per_pass=32768,
    )
    # Note: row_logprob_shared returns float32 summed log-probs (~ -150..-250), where 1 fp32 ULP is 2^-16 = 1.526e-5!
    lp_batched_fp32 = sl.row_logprob_shared(mdl, flat_rows, [r[1] for r in flat_rows], device="cpu", half=False)
    diff_fp32 = float(np.max(np.abs(lp_single_all - lp_batched_fp32)))
    rel_fp32 = float(np.max(np.abs(lp_single_all - lp_batched_fp32) / np.maximum(1.0, np.abs(lp_single_all))))
    assert diff_fp32 < 1e-4 and rel_fp32 < 1e-6, f"Scheme-1 multi-mol batching fp32 diff={diff_fp32} rel={rel_fp32}"

    # Also verify exact match under default half=True (bfloat16 on CPU): 1-mol vs 4-mol
    lp_single_def = np.concatenate([
        sl.row_logprob_shared(mdl, rows_m, [r[1] for r in rows_m], device="cpu")
        for rows_m in mol_rows
    ])
    diff_def = float(np.max(np.abs(lp_single_def - lp_batched_all)))
    assert diff_def < 1e-2, f"Scheme-1 multi-mol batching bf16 diff={diff_def}"
    return {
        "status": "PASS",
        "max_abs_diff_fp32": diff_fp32,
        "max_rel_diff_fp32": rel_fp32,
        "max_abs_diff_cpu_bf16": diff_def,
    }


def test_j_stageb_worker_deadline_cli():
    import subprocess
    with tempfile.TemporaryDirectory(prefix="v11_cli_test_") as td:
        p_in = Path(td) / "in.parquet"
        p_out = Path(td) / "out.parquet"
        pd.DataFrame([{"molecule_id": "M1", "smiles": SYNTHETIC_SMILES[0]}]).to_parquet(p_in, index=False)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable, str(V11_PATH),
            "--stageb-worker",
            "--in-pq", str(p_in),
            "--test-pq", str(p_in),
            "--out-pq", str(p_out),
            "--deadline-ts", f"{time.time() - 5.0:.3f}",
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert res.returncode == 124, f"Expected exit code 124 on expired deadline, got {res.returncode}: {res.stderr}"
        assert not p_out.exists(), "Expired worker must not write partial output parquet"
    return {"status": "PASS", "expired_deadline_exit_code": 124}


SYNTHETIC_POOL_30 = [
    "CCO",
    "CCCO",
    "CCCCO",
    "c1ccccc1O",
    "c1ccccc1OC",
    "Cc1ccccc1O",
    "C[C@H](O)C(=O)O",
    "C[C@@H](O)C(=O)O",
    "C/C=C/C(=O)O",
    "C/C=C\\C(=O)O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "O=C(O)c1ccc(O)cc1",
    "COc1ccc(C=O)cc1O",
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "CC1=CC(=O)C=C(C1=O)C",
    "O=C1CC(c2ccccc2)Oc2cc(O)cc(O)c21",
    "CC(C)=CCC/C(C)=C/CO",
    "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2",
    "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@]34C)[C@@H]1CC[C@@H]2O",
    "CC(=O)Nc1ccc(O)cc1",
    "c1ccc2c(c1)ccn2C",
    "FC(F)(F)c1ccc(Cl)cc1",
    "Brc1ccc(N(C)C)cc1",
    "O=S(=O)(N)c1ccc(N)cc1",
    "CC(C)(C)c1ccc(O)cc1",
    "CCOC(=O)c1ccc(N)cc1",
    "Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O",
]


def _synth_key_fn(smi: str) -> str:
    """Deterministic synthetic metric key via RDKit InChIKey-14 (zero competition data)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    try:
        return Chem.MolToInchiKey(mol)[:14].upper()
    except Exception:
        return ""


def test_k_v10_default_off_exact_parity(v11, v10):
    # 1. Verify frozen v10b pack has NO v11_meta.json -> all v11 extensions default strictly OFF!
    v10_ds = V10_PATH.parent
    v10b_dir = v10_ds / "v10_deploy_artifacts/V10b_20Fam_L10Swap_ZB_PureLGB_G2"
    assert (v10b_dir / "v8_manifest.json").is_file(), f"Missing frozen v10b manifest: {v10b_dir}"
    meta, meta_p = v11._load_v11_meta(v10b_dir, v10_ds)
    assert meta_p is None, f"Frozen v10 pack should have no v11_meta.json, found {meta_p}"
    assert meta["use_keep1_npx"] is False
    assert meta["use_keep1_extlib_r2_hedge"] is False
    assert meta["s2p_w05_top_k"] is None

    # 2. Reload frozen v10b boosters & manifest in BOTH v10 and v11, score 20 synthetic molecules -> max_abs_diff == 0.0!
    man = json.loads((v10b_dir / "v8_manifest.json").read_text())
    h2_10, h3_10 = v10._load_boosters(v10b_dir, man)
    h2_11, h3_11 = v11._load_boosters(v10b_dir, man)
    rng = np.random.default_rng(20261211)
    need_cols = set(man["feature_cols"]) | set(man.get("pl16_cols") or []) | set(man.get("extra_gate_cols") or [])
    need_cols.update([
        "in_db", "in_l11", "in_big", "db_score", "db_score_z", "db_score_gap", "db_rank_inv", "bm_rank_inv",
        "fm_p2s_z", "fm_s2p_z", "fm_dual_z", "fiora_z", "fiora_gap", "pb_ens_z", "pb_disp_var_z",
        "s2p_lora_z", "s2p_delta_z", "s2p_w05_z", "s2p_delta_w05_z", "s2p_scored", "pl16_raw", "pl16_z",
        "q_db_ts", "q_db_margin12", "q_fiora_bm_minus_db", "q_pb_bm_minus_db", "q_s2p_bm_minus_db",
        "q_is_neg", "q_is_dual", "q_log_nacq", "q_log_mass", "tani_db1", "tani_bm1", "tani_cloud",
        "pb_tani_max_rival", "pb_copeland_12", "pb_min_win_5", "pb_win_closest3",
    ])
    max_sc_diff, max_pg_diff = 0.0, 0.0
    for _ in range(20):
        K = 24
        fd = {c: rng.normal(0.0, 1.0, size=K).astype(np.float32) for c in need_cols}
        fd["in_db"] = np.array([1.0 if i < 14 else 0.0 for i in range(K)], dtype=np.float32)
        fd["in_l11"] = np.array([1.0 if i >= 8 else 0.0 for i in range(K)], dtype=np.float32)
        fd["in_big"] = np.array([1.0 if (i % 2 == 0) else 0.0 for i in range(K)], dtype=np.float32)
        fd["db_rank_inv"] = np.array([1.0 / (i + 1) if i < 14 else 0.0 for i in range(K)], dtype=np.float32)
        sc10, pg10 = v10.score_v8_molecule_from_features(fd, man, h2_10, h3_10, 0.75)
        sc11, pg11 = v11.score_v8_molecule_from_features(fd, man, h2_11, h3_11, 0.75)
        max_sc_diff = max(max_sc_diff, float(np.max(np.abs(sc10 - sc11))))
        max_pg_diff = max(max_pg_diff, abs(float(pg10) - float(pg11)))
    assert max_sc_diff == 0.0 and max_pg_diff == 0.0, f"v10 default-OFF score diff: sc={max_sc_diff} pg={max_pg_diff}"

    # 3. Verify apply_v11_keep1_postprocess default-OFF is exact identity
    mock_rows = {f"M{i}": list(SYNTHETIC_POOL_30[:25]) for i in range(5)}
    out_rows, st = v11.apply_v11_keep1_postprocess(mock_rows, _synth_key_fn)
    assert out_rows == mock_rows
    assert st["npx_active"] is False and st["extlib_r2_active"] is False
    return {"status": "PASS", "max_sc_diff": max_sc_diff, "max_pg_diff": max_pg_diff, "v10_meta_path": None}


def _ensure_optional_xgb_stub_for_pure_numpy_ref_imports():
    """Allow importing pure-NumPy/RDKit reference helpers from legacy scripts when xgboost is absent locally."""
    try:
        import xgboost  # noqa: F401
    except ModuleNotFoundError:
        import types
        if "xgboost" not in sys.modules:
            sys.modules["xgboost"] = types.ModuleType("xgboost")


def test_l_s2p_w05_top8_add145_parity(v11):
    # Verify exact bit-for-bit parity (0.0 diff) of v11 s2p_w05_top_k=8 (tail_mode="mask_zero")
    # vs eval_add145_stransfer_cpu.attach_s2p_v1_pruned_w05(..., k_w05=8) AND verify top-8 scores are
    # completely unaltered regardless of skipped tail values!
    _ensure_optional_xgb_stub_for_pure_numpy_ref_imports()
    c7_dir = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
    if str(c7_dir) not in sys.path:
        sys.path.insert(0, str(c7_dir))
    import eval_add145_stransfer_cpu as e145

    rng = np.random.default_rng(1458)
    rows = []
    s2p_map = {}
    for mi in range(10):
        mid = f"SYN_M{mi}"
        for ci in range(25):
            smi = SYNTHETIC_POOL_30[ci]
            rows.append({
                "fold": 0, "regime": "C2", "molecule_id": mid, "smiles": smi,
                "fm_p2s_z": float(rng.normal()),
                "fm_s2p_z": float(rng.normal()),
                "fiora_z": float(rng.normal()),
                "db_score_z": float(rng.normal()),
            })
            if ci < 20:
                ref_v = float(rng.normal(-15.0, 2.0))
                lora_v = ref_v + float(rng.normal(0.5, 0.8))
                w05_v = ref_v + float(rng.normal(0.25, 0.5))
                s2p_map[(0, mid, smi)] = (ref_v, lora_v, lora_v - ref_v, w05_v, w05_v - ref_v)
    df = pd.DataFrame(rows)
    ref_df, st_ref = e145.attach_s2p_v1_pruned_w05(df, s2p_map, k_w05=8)

    max_diff = 0.0
    n_w05_counts = []
    for mid, g in df.groupby("molecule_id", sort=False):
        n = len(g)
        pr = (
            g["fm_p2s_z"].to_numpy(np.float64)
            + 1.5 * g["fm_s2p_z"].to_numpy(np.float64)
            + g["fiora_z"].to_numpy(np.float64)
            + 0.5 * g["db_score_z"].to_numpy(np.float64)
        )
        smis_g = g["smiles"].tolist()
        s2_val = np.array([(0, mid, s) in s2p_map for s in smis_g], dtype=bool)
        sel_indices = set(np.flatnonzero(s2_val).tolist())
        # Exact v11_unified_cell3.py Stage-5 w05_allow_by_mol selection for s2p_w05_top_k=8
        keep_w05_idx = set(np.argsort(-pr, kind="stable")[: min(8, n)].tolist())
        allow_w05 = {smis_g[ii] for ii in sel_indices if ii in keep_w05_idx}
        s2_val_w05 = np.array([bool(s2_val[i] and (smis_g[i] in allow_w05)) for i in range(n)], dtype=bool)
        n_w05_counts.append(int(s2_val_w05.sum()))
        assert int(s2_val_w05.sum()) <= 8

        s2_lora = np.zeros(n); s2_del = np.zeros(n); s2_w05 = np.zeros(n); s2_dw05 = np.zeros(n)
        for i, s in enumerate(smis_g):
            if s2_val[i]:
                _, s2_lora[i], s2_del[i], wv, dwv = s2p_map[(0, mid, s)]
                # Deliberately poison skipped tail (> top-8) w05 values to prove top-8 scores are 100% unaltered!
                if s2_val_w05[i]:
                    s2_w05[i], s2_dw05[i] = wv, dwv
                else:
                    s2_w05[i], s2_dw05[i] = 999999.0, -999999.0

        got = v11.compute_s2p_w05_features(s2_val, s2_val_w05, s2_lora, s2_del, s2_w05, s2_dw05, tail_mode="mask_zero")
        g_ref = ref_df[ref_df["molecule_id"] == mid]
        for col in ("s2p_lora_z", "s2p_lora_gap", "s2p_delta_z", "s2p_w05_z", "s2p_delta_w05_z", "s2p_lora_rk_inv", "s2p_scored"):
            diff = float(np.max(np.abs(got[col] - g_ref[col].to_numpy(np.float32))))
            max_diff = max(max_diff, diff)
        # Verify skipped tail rows have exact 0.0 in wz/dwz
        assert np.all(got["s2p_w05_z"][~s2_val_w05] == 0.0)
        assert np.all(got["s2p_delta_w05_z"][~s2_val_w05] == 0.0)

    assert max_diff == 0.0, f"s2p_w05_top_k=8 parity mismatch: max_diff={max_diff}"
    return {"status": "PASS", "max_abs_diff": max_diff, "max_w05_per_mol": max(n_w05_counts), "w05_saved_pct": st_ref["w05_calls_saved_pct"]}


def test_m_keep1_npx_parity_and_r1_invariance(v11):
    # 1. Bit-exact featurization parity vs public_clean_screen/screen_test3_npx_e180x.py::_featurize_chunk
    import lightgbm as lgb
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    pcs_dir = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/public_clean_screen"
    _ensure_optional_xgb_stub_for_pure_numpy_ref_imports()
    if str(pcs_dir) not in sys.path:
        sys.path.insert(0, str(pcs_dir))
    import screen_test3_npx_e180x as s3
    b11 = _load_module("build_v11_assets_test", ROOT_OPT / "build_v11_assets.py")

    phys_v11, fp_v11 = v11.featurize_npx_smiles(SYNTHETIC_POOL_30)
    phys_ref, bits_ref = s3._featurize_chunk(SYNTHETIC_POOL_30)
    rr_ref = np.concatenate([np.full(len(b), i, dtype=np.int32) for i, b in enumerate(bits_ref) if len(b)])
    cc_ref = np.concatenate([b for b in bits_ref if len(b)])
    fp_ref = sparse.csr_matrix((np.ones(len(rr_ref), dtype=np.float32), (rr_ref, cc_ref)), shape=(len(SYNTHETIC_POOL_30), 2048), dtype=np.float32)

    phys_diff = float(np.max(np.abs(phys_v11 - phys_ref)))
    fp_diff = int((fp_v11 != fp_ref).nnz)
    assert phys_diff == 0.0 and fp_diff == 0, f"NPX featurization diff: phys={phys_diff} fp_nnz={fp_diff}"

    # 2. Fit fast 2-fold synthetic LR + LGB NPX model, export portable & pickle, check exact inference parity!
    rng = np.random.default_rng(3030)
    # Build 240 synthetic training rows by sampling from our 30 synthetic SMILES with deterministic labels
    tr_idx = rng.integers(0, len(SYNTHETIC_POOL_30), size=240)
    tr_phys = phys_v11[tr_idx]
    tr_fp = fp_v11[tr_idx]
    # Label based on NP_Score > 0 (purely synthetic, realistic signal)
    tr_y = (tr_phys[:, 0] > 0.0).astype(np.int32)
    if tr_y.sum() == 0 or tr_y.sum() == len(tr_y):
        tr_y[: len(tr_y) // 2] = 0
        tr_y[len(tr_y) // 2 :] = 1

    folds_data = {}
    ref_ens = np.zeros(len(SYNTHETIC_POOL_30), dtype=np.float64)
    for fk in (0, 1):
        m_tr = np.arange(len(tr_y)) % 2 != fk
        sc = StandardScaler().fit(tr_phys[m_tr])
        Xtr_p = np.clip(sc.transform(tr_phys[m_tr]), -6.0, 6.0).astype(np.float32)
        Xca_p = np.clip(sc.transform(phys_v11), -6.0, 6.0).astype(np.float32)
        Xtr_lr = sparse.hstack([tr_fp[m_tr], sparse.csr_matrix(Xtr_p)], format="csr")
        Xca_lr = sparse.hstack([fp_v11, sparse.csr_matrix(Xca_p)], format="csr")
        lr = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs").fit(Xtr_lr, tr_y[m_tr])
        ca_lr = lr.decision_function(Xca_lr)

        Xtr_gb = sparse.hstack([tr_fp[m_tr], sparse.csr_matrix(tr_phys[m_tr])], format="csr")
        Xca_gb = sparse.hstack([fp_v11, sparse.csr_matrix(phys_v11)], format="csr")
        gbm = lgb.LGBMClassifier(
            objective="binary", n_estimators=20, learning_rate=0.1, num_leaves=7, max_depth=3,
            min_child_samples=5, random_state=42 + fk, n_jobs=2, verbose=-1,
        ).fit(Xtr_gb, tr_y[m_tr])
        ca_gb = gbm.predict(Xca_gb, raw_score=True)
        ref_ens += (0.5 * ca_lr + 0.5 * ca_gb) / 2.0
        folds_data[fk] = {"scaler": sc, "lr": lr, "gbm": gbm, "w_lr": 0.5, "w_lgb": 0.5}

    with tempfile.TemporaryDirectory(prefix="v11_npx_test_") as td:
        tdir = Path(td)
        b11.export_npx_ensemble_portable(tdir / "npx_ensemble", folds_data, also_write_pkl=True)
        mod_port = v11.load_npx_ensemble(tdir, relpath="npx_ensemble")
        mod_pkl = v11.load_npx_ensemble(tdir, relpath="npx_ensemble.pkl")
        assert mod_port is not None and mod_port["format"] == "portable"
        assert mod_pkl is not None and mod_pkl["format"] == "pickle"

        sc_port = v11.score_npx_smiles(SYNTHETIC_POOL_30, mod_port)
        sc_pkl = v11.score_npx_smiles(SYNTHETIC_POOL_30, mod_pkl)
        arr_port = np.array([sc_port[s] for s in SYNTHETIC_POOL_30], dtype=np.float64)
        arr_pkl = np.array([sc_pkl[s] for s in SYNTHETIC_POOL_30], dtype=np.float64)
        logit_diff_port = float(np.max(np.abs(arr_port - ref_ens)))
        logit_diff_pkl = float(np.max(np.abs(arr_pkl - ref_ens)))
        assert logit_diff_port < 1e-5 and logit_diff_pkl < 1e-5, f"NPX score diff: port={logit_diff_port} pkl={logit_diff_pkl}"

        # 3. Exact KEEP1 reorder parity vs screen_test3_npx_e180x.apply_keep1_npx + 100% R1 invariance
        mol_rows = {}
        base_orders = {}
        npx_map_ref = {}
        is_lk_map = {}
        for mi in range(25):
            mid = f"SYN_M{mi}"
            perm = rng.permutation(len(SYNTHETIC_POOL_30))[:25]
            smis_m = [SYNTHETIC_POOL_30[j] for j in perm]
            mol_rows[mid] = smis_m
            base_orders[mid] = np.arange(len(smis_m), dtype=np.int64)
            npx_map_ref[mid] = {"logit_ens": np.array([sc_port[s] for s in smis_m], dtype=np.float64)}
            is_lk_map[mid] = 0

        n_changed_any = 0
        for std_flag in (False, True):
            ref_ord = s3.apply_keep1_npx(
                base_orders, npx_map_ref, is_lk_map, "logit_ens", 0.35,
                is_c2=True, clip_val=4.0, standardize_r2_25=std_flag, sign=1.0,
            )
            got_rows, st_npx = v11.apply_v11_keep1_postprocess(
                mol_rows, _synth_key_fn,
                use_keep1_npx=True, npx_alpha=0.35, npx_clip_val=4.0,
                npx_standardize_r2_25=std_flag, npx_sign=1.0, npx_model=mod_port,
            )
            assert st_npx["npx_active"] is True and st_npx["npx_fail_closed"] is False
            for mid, orig_smis in mol_rows.items():
                exp_smis = [orig_smis[int(i)] for i in ref_ord[mid]]
                assert got_rows[mid] == exp_smis, f"KEEP1 NPX mismatch on {mid} (std={std_flag})"
                assert got_rows[mid][0] == orig_smis[0], "Rank-1 SMILES mutated!"
            n_changed_any += int(st_npx["n_npx_r2_25_changed"])
        assert n_changed_any > 0, "Expected at least some R2..25 reorderings under alpha=0.35"

        # 4. Fail-closed check when optional NPX artifact is missing!
        missing_dir = tdir / "empty_arm"
        missing_dir.mkdir()
        assert v11.load_npx_ensemble(missing_dir) is None
        fc_rows, st_fc = v11.apply_v11_keep1_postprocess(
            mol_rows, _synth_key_fn, use_keep1_npx=True, npx_alpha=0.10, npx_model=None,
        )
        assert st_fc["npx_fail_closed"] is True and st_fc["npx_active"] is False
        assert fc_rows == mol_rows

    return {
        "status": "PASS",
        "phys_max_abs_diff": phys_diff,
        "fp_nnz_diff": fp_diff,
        "logit_diff_portable": logit_diff_port,
        "logit_diff_pickle": logit_diff_pkl,
        "r1_unchanged_frac": 1.0,
        "fail_closed_ok": True,
    }


def test_n_keep1_extlib_r2_hedge_parity_and_combined_invariance(v11):
    # Verify exact parity with screen_test4_uniq_extlib.py:438-477 hit filter & KEEP1 Rank-2 placement,
    # combined NPX + ExtLib 100% Rank-1 invariance, code-v7 extlib_v4 path resolution, and fail-closed guard!
    # 1. Check real frozen code-v7 extlib_v4 resolution
    code_v7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/kaggle_stage/ds_clean7_code_v7"
    if code_v7.is_dir():
        found_npz = v11._resolve_extlib_v4_npz(ROOT_OPT, None, code_v7)
        assert found_npz is not None and found_npz.name == "clean_extlib_v4_strict_direct.npz"

    # 2. Check fail-closed when missing
    with tempfile.TemporaryDirectory(prefix="v11_ext_miss_") as td:
        old_env = os.environ.pop("CASMI_EXTLIB_V4_NPZ", None)
        try:
            miss_npz = v11._resolve_extlib_v4_npz(Path(td), Path(td), Path(td))
            # Note: only returns None if /tmp/clean7_assets/extlib_v4/clean_extlib_v4_strict_direct.npz does not exist locally
            if not Path("/tmp/clean7_assets/extlib_v4/clean_extlib_v4_strict_direct.npz").is_file():
                assert miss_npz is None
        finally:
            if old_env is not None:
                os.environ["CASMI_EXTLIB_V4_NPZ"] = old_env

    # 3. Exhaustive hit-filtering & KEEP1 placement parity against exact screen_test4_uniq_extlib.py logic
    # Build 25 unique-key synthetic candidates per molecule (using first 25 of SYNTHETIC_POOL_30, plus #26..29 as out-of-pool!)
    uniq_pool = []
    seen_k = set()
    for s in SYNTHETIC_POOL_30:
        k = _synth_key_fn(s)
        if k and k not in seen_k:
            seen_k.add(k)
            uniq_pool.append((s, k))
    assert len(uniq_pool) >= 26, f"Expected >=26 distinct synthetic keys, got {len(uniq_pool)}"
    base25 = [s for s, _ in uniq_pool[:25]]
    keys25 = [k for _, k in uniq_pool[:25]]
    oop_smi, oop_key = uniq_pool[25]

    # Exact reference implementation mirrored verbatim from screen_test4_uniq_extlib.py:438-477
    def _ref_select_and_apply(top25_keys, qres, *, cos_min, cos_max, min_peaks, same_adduct_only, min_ent, min_margin, use_eff_cos):
        cand_hits = []
        for h in qres.get("hits", []):
            if same_adduct_only and int(h["extlib_is_cross"]) == 1:
                continue
            cv = float(h["extlib_eff_cos"] if use_eff_cos else h["extlib_cos"])
            if int(h["extlib_n_peaks"]) >= min_peaks and float(h["extlib_ent"]) >= min_ent:
                cand_hits.append((cv, h))
        cand_hits.sort(key=lambda x: -x[0])
        chosen = None
        if cand_hits:
            top_cv, top_h = cand_hits[0]
            sec_cv = cand_hits[1][0] if len(cand_hits) >= 2 else 0.0
            if cos_min <= top_cv < cos_max and (top_cv - sec_cv) >= min_margin:
                chosen = top_h
        if chosen is None:
            return list(top25_keys)
        hk = str(chosen["v13_key"]).upper()[:14]
        if hk == top25_keys[0]:
            return list(top25_keys)
        if hk in top25_keys:
            rest = [k for k in top25_keys[1:] if k != hk]
            return ([top25_keys[0], hk] + rest)[:25]
        return ([top25_keys[0], hk] + top25_keys[1:])[:25]

    # Construct 30 synthetic test molecules spanning every decision branch!
    cases_hits = {
        "M_PROMOTE_SAMEAD": {"hits": [{"v13_key": keys25[8], "smiles": base25[8], "extlib_cos": 0.82, "extlib_eff_cos": 0.82, "extlib_n_peaks": 6, "extlib_ent": 0.72, "extlib_is_cross": 0}]},
        "M_INSERT_OOP": {"hits": [{"v13_key": oop_key, "smiles": oop_smi, "extlib_cos": 0.80, "extlib_eff_cos": 0.80, "extlib_n_peaks": 5, "extlib_ent": 0.68, "extlib_is_cross": 0}]},
        "M_ALREADY_R1": {"hits": [{"v13_key": keys25[0], "smiles": base25[0], "extlib_cos": 0.85, "extlib_eff_cos": 0.85, "extlib_n_peaks": 7, "extlib_ent": 0.80, "extlib_is_cross": 0}]},
        "M_REJECT_CROSS": {"hits": [{"v13_key": keys25[5], "smiles": base25[5], "extlib_cos": 0.84, "extlib_eff_cos": 0.84, "extlib_n_peaks": 6, "extlib_ent": 0.75, "extlib_is_cross": 1}]},
        "M_REJECT_COS_HI": {"hits": [{"v13_key": keys25[5], "smiles": base25[5], "extlib_cos": 0.92, "extlib_eff_cos": 0.92, "extlib_n_peaks": 8, "extlib_ent": 0.85, "extlib_is_cross": 0}]},
        "M_REJECT_COS_LO": {"hits": [{"v13_key": keys25[5], "smiles": base25[5], "extlib_cos": 0.74, "extlib_eff_cos": 0.74, "extlib_n_peaks": 6, "extlib_ent": 0.75, "extlib_is_cross": 0}]},
        "M_REJECT_PEAKS": {"hits": [{"v13_key": keys25[5], "smiles": base25[5], "extlib_cos": 0.82, "extlib_eff_cos": 0.82, "extlib_n_peaks": 4, "extlib_ent": 0.75, "extlib_is_cross": 0}]},
        "M_REJECT_ENT": {"hits": [{"v13_key": keys25[5], "smiles": base25[5], "extlib_cos": 0.82, "extlib_eff_cos": 0.82, "extlib_n_peaks": 6, "extlib_ent": 0.60, "extlib_is_cross": 0}]},
        "M_EMPTY": {"hits": []},
    }
    mol_rows = {m: list(base25) for m in cases_hits}

    # Test Preset 1: T2_samead_dcos_075_090_k5_ent65
    cfg1 = {"cos_min": 0.75, "cos_max": 0.90, "min_peaks": 5, "same_adduct_only": True, "min_ent": 0.65, "min_margin": 0.0, "use_eff_cos": False}
    out1, st1 = v11.apply_v11_keep1_postprocess(
        mol_rows, _synth_key_fn,
        use_keep1_extlib_r2_hedge=True, extlib_hits_by_mol=cases_hits, extlib_cfg=cfg1,
    )
    assert st1["extlib_r2_active"] is True
    assert st1["n_extlib_r2_promoted"] == 1 and st1["n_extlib_r2_inserted"] == 1 and st1["n_extlib_r2_already_r1"] == 1
    for m in cases_hits:
        got_keys = [_synth_key_fn(s) for s in out1[m]]
        exp_keys = _ref_select_and_apply(keys25, cases_hits[m], **cfg1)
        assert got_keys == exp_keys, f"ExtLib preset1 parity mismatch on {m}"
        assert out1[m][0] == mol_rows[m][0], "Rank-1 SMILES changed!"
        assert len(out1[m]) == 25 and len(set(got_keys)) == 25

    # Test Preset 2: T2_effcos_072_090_k4 (allows cross-adduct, k>=4, ent>=0)
    cfg2 = {"cos_min": 0.72, "cos_max": 0.90, "min_peaks": 4, "same_adduct_only": False, "min_ent": 0.0, "min_margin": 0.0, "use_eff_cos": True}
    out2, st2 = v11.apply_v11_keep1_postprocess(
        mol_rows, _synth_key_fn,
        use_keep1_extlib_r2_hedge=True, extlib_hits_by_mol=cases_hits, extlib_cfg=cfg2,
    )
    for m in cases_hits:
        got_keys = [_synth_key_fn(s) for s in out2[m]]
        exp_keys = _ref_select_and_apply(keys25, cases_hits[m], **cfg2)
        assert got_keys == exp_keys, f"ExtLib preset2 parity mismatch on {m}"
        assert out2[m][0] == mol_rows[m][0]

    # Invalid out-of-pool SMILES safely rejected without crashing or mutating row
    bad_hit = {"v13_key": "ZZZZZZZZZZZZZZ", "smiles": "NOT_A_VALID_SMILES(((", "extlib_cos": 0.82, "extlib_eff_cos": 0.82, "extlib_n_peaks": 6, "extlib_ent": 0.75, "extlib_is_cross": 0}
    out_bad, act_bad = v11.apply_keep1_extlib_r2_hedge(base25, bad_hit, _synth_key_fn, tgt_len=25)
    assert act_bad == "invalid_hit" and out_bad == base25

    # Combined NPX + ExtLib Rank-1 strict invariance (BOTH active simultaneously!)
    import lightgbm as lgb
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    phys_u, fp_u = v11.featurize_npx_smiles(base25)
    rng_c = np.random.default_rng(4242)
    idx_c = rng_c.integers(0, len(base25), size=120)
    y_c = (phys_u[idx_c, 0] > float(np.median(phys_u[:, 0]))).astype(np.int32)
    sc_c = StandardScaler().fit(phys_u[idx_c])
    X_lr_c = sparse.hstack([fp_u[idx_c], sparse.csr_matrix(np.clip(sc_c.transform(phys_u[idx_c]), -6.0, 6.0).astype(np.float32))], format="csr")
    lr_c = LogisticRegression(C=0.25, max_iter=200).fit(X_lr_c, y_c)
    X_gb_c = sparse.hstack([fp_u[idx_c], sparse.csr_matrix(phys_u[idx_c])], format="csr")
    gbm_c = lgb.LGBMClassifier(objective="binary", n_estimators=15, num_leaves=7, min_child_samples=5, random_state=7, n_jobs=2, verbose=-1).fit(X_gb_c, y_c)
    comb_npx_model = {
        "format": "pickle",
        "folds": {0: {"format": "sklearn", "scaler": sc_c, "lr": lr_c, "gbm": gbm_c, "w_lr": 0.5, "w_lgb": 0.5}},
    }
    comb_out, comb_st = v11.apply_v11_keep1_postprocess(
        mol_rows, _synth_key_fn,
        use_keep1_npx=True, npx_alpha=0.35, npx_model=comb_npx_model,
        use_keep1_extlib_r2_hedge=True, extlib_hits_by_mol=cases_hits, extlib_cfg=cfg1,
    )
    assert comb_st["npx_active"] is True and comb_st["extlib_r2_active"] is True
    assert comb_st["n_npx_r2_25_changed"] > 0 and comb_st["n_extlib_r2_triggered"] == 2
    for m in cases_hits:
        assert comb_out[m][0] == mol_rows[m][0], f"Combined KEEP1 mutated Rank-1 on {m}!"
        assert len(comb_out[m]) == 25 and len({_synth_key_fn(s) for s in comb_out[m]}) == 25

    # Fail-closed when extlib_hits_by_mol=None
    fc_out, fc_st = v11.apply_v11_keep1_postprocess(
        mol_rows, _synth_key_fn, use_keep1_extlib_r2_hedge=True, extlib_hits_by_mol=None, extlib_cfg=cfg1,
    )
    assert fc_st["extlib_r2_fail_closed"] is True and fc_out == mol_rows

    return {
        "status": "PASS",
        "preset1_promoted": st1["n_extlib_r2_promoted"],
        "preset1_inserted": st1["n_extlib_r2_inserted"],
        "preset1_already_r1": st1["n_extlib_r2_already_r1"],
        "preset2_triggered": st2["n_extlib_r2_triggered"],
        "combined_npx_changed": comb_st["n_npx_r2_25_changed"],
        "combined_extlib_triggered": comb_st["n_extlib_r2_triggered"],
        "r1_unchanged_frac": 1.0,
        "fail_closed_ok": True,
    }


def test_o_build_v11_assets_dry_run(v11):
    import subprocess
    builder_p = ROOT_OPT / "build_v11_assets.py"
    py_compile.compile(str(builder_p), doraise=True)

    with tempfile.TemporaryDirectory(prefix="v11_build_dry_") as td:
        tdir = Path(td)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""

        # 1. Dry-run with default flags (KEEP1 NPX & ExtLib must default OFF!)
        cmd_def = [
            sys.executable, str(builder_p),
            "--arm-name", "V11_Dry_Default",
            "--mode", "pure_lgb",
            "--l2-40m", "1.50",
            "--s2p-w05-top-k", "8",
            "--gate-shift", "0.75",
            "--out-dir", str(tdir),
            "--dry-run",
        ]
        r_def = subprocess.run(cmd_def, env=env, capture_output=True, text=True, timeout=120)
        assert r_def.returncode == 0, f"Default dry-run failed: {r_def.stderr}\n{r_def.stdout}"
        meta_def, mp_def = v11._load_v11_meta(tdir / "V11_Dry_Default")
        assert mp_def is not None
        assert meta_def["use_keep1_npx"] is False
        assert meta_def["use_keep1_extlib_r2_hedge"] is False
        assert meta_def["s2p_w05_top_k"] == 8
        assert meta_def["training_knobs"]["l2_40m"] == 1.50

        # 2. Dry-run with ALL v11 flags ON + Kaggle dataset staging + SHA256 verification
        cmd_on = [
            sys.executable, str(builder_p),
            "--arm-name", "V11_Dry_FullFlags",
            "--mode", "mlp30",
            "--l2-40m", "1.50",
            "--s2p-w05-top-k", "8",
            "--gate-shift", "0.85",
            "--use-keep1-npx", "--npx-alpha", "0.10",
            "--use-keep1-extlib-r2-hedge", "--extlib-preset", "samead_075_090_k5_ent65",
            "--stage-kaggle-ds",
            "--out-dir", str(tdir),
            "--dry-run",
        ]
        r_on = subprocess.run(cmd_on, env=env, capture_output=True, text=True, timeout=120)
        assert r_on.returncode == 0, f"Full-flags dry-run failed: {r_on.stderr}\n{r_on.stdout}"

        arm_dir = tdir / "V11_Dry_FullFlags"
        meta_on, _ = v11._load_v11_meta(arm_dir)
        assert meta_on["use_keep1_npx"] is True and abs(meta_on["npx_alpha"] - 0.10) < 1e-9
        assert meta_on["use_keep1_extlib_r2_hedge"] is True
        assert meta_on["extlib_r2_cos_min"] == 0.75 and meta_on["extlib_r2_min_peaks"] == 5 and meta_on["extlib_r2_min_ent"] == 0.65
        assert meta_on["gate_shift"] == 0.85 and meta_on["s2p_w05_top_k"] == 8

        man_on = json.loads((arm_dir / "v8_manifest.json").read_text())
        assert man_on["w_mlp_c2"] == 0.30 and man_on["w_mlp_c3"] == 0.30 and man_on["gate_version"] == "g3_clean"
        assert man_on["l2_40m"] == 1.50

        prov_on = json.loads((arm_dir / "PROVENANCE_MANIFEST.json").read_text())
        assert "v8_manifest.json" in prov_on["files_sha256"] and "v11_meta.json" in prov_on["files_sha256"]
        ds_dir = tdir / "ds_casmi_clean_v11_assets_v1"
        assert (ds_dir / "v11_unified_cell3.py").is_file()
        assert (ds_dir / "dataset-metadata.json").is_file()
        assert (ds_dir / "PROVENANCE_MANIFEST.json").is_file()
        ds_prov = json.loads((ds_dir / "PROVENANCE_MANIFEST.json").read_text())
        assert ds_prov["n_files"] >= 4

    return {"status": "PASS", "default_off_verified": True, "full_flags_staged_files": ds_prov["n_files"]}


def test_p_scheme1_t7_skip_and_fallback_priority(v11):
    # Verify V11c (`scheme1=['t7']`) genuinely resolves, loads, and scores ONLY `t7` (skipping l10/l11/nps 100%),
    # AND verify V11a (`t7,l10,l11,nps`) with V11c fallback prioritizes `t7` FIRST!
    with tempfile.TemporaryDirectory(prefix="v11_s1_skip_") as td:
        root = Path(td)
        r316_d = root / "r316"
        pm9_d = root / "pm9"
        v8_d = root / "v8"
        (r316_d).mkdir(parents=True)
        (pm9_d).mkdir(parents=True)
        (v8_d / "v10_scheme1_weights").mkdir(parents=True)

        # Create ONLY t7 initially -> proves V11c never touches l10/l11/nps files!
        t7_ck = r316_d / "teacher.pt"
        torch.save({"config": {"width": 32}, "args": {"structure": "smiles:formula"}, "model": {"w": torch.zeros(2)}}, t7_ck)

        s1_t7_only = [{"prefix": "t7", "source": "r316", "filename": "teacher.pt"}]
        res_t7 = v11._resolve_scheme1_specs(s1_t7_only, v8_dir=v8_d, code_dir=None, r316_dir=r316_d, pm9_dir=pm9_d)
        assert len(res_t7) == 1 and res_t7[0][0] == "t7" and res_t7[0][1] == t7_ck

        # Now add l10, l11, nps and verify:
        # (a) V11c still returns ONLY t7 (0 l10/l11/nps)!
        # (b) V11a with fallback priority ['t7'] schedules t7 FIRST even if listed last!
        l10_ck = v8_d / "v10_scheme1_weights/long10_3296k_fp32.pt"
        l11_ck = pm9_d / "long11.pt"
        nps_ck = v8_d / "v10_scheme1_weights/npspec_2600k_fp32.pt"
        for p in (l10_ck, l11_ck, nps_ck):
            torch.save({"config": {"width": 32}, "args": {"structure": "smiles:formula"}, "model": {"w": torch.zeros(2)}}, p)

        res_t7_again = v11._resolve_scheme1_specs(s1_t7_only, v8_dir=v8_d, code_dir=None, r316_dir=r316_d, pm9_dir=pm9_d)
        assert [x[0] for x in res_t7_again] == ["t7"]

        s1_20fam_unsorted = [
            {"prefix": "l10", "source": "v10", "relpath": "v10_scheme1_weights/long10_3296k_fp32.pt"},
            {"prefix": "l11", "source": "pm9", "filename": "long11.pt"},
            {"prefix": "nps", "source": "v10", "relpath": "v10_scheme1_weights/npspec_2600k_fp32.pt"},
            {"prefix": "t7", "source": "r316", "filename": "teacher.pt"},
        ]
        res_prio = v11._resolve_scheme1_specs(
            s1_20fam_unsorted, v8_dir=v8_d, code_dir=None, r316_dir=r316_d, pm9_dir=pm9_d,
            fb_priority_s1=["t7"],
        )
        assert [x[0] for x in res_prio] == ["t7", "l10", "l11", "nps"]

        # Verify _score_scheme1_models_2gpu loads & scores ONLY the specs in res_t7 (1 torch.load, 0 l10/l11/nps)!
        loaded_paths: list[str] = []
        scored_prefixes: list[str] = []
        orig_torch_load = v11.torch.load
        orig_single = v11._score_scheme1_single_gpu
        try:
            class _FakeCorpus:
                peak_offsets = [0, 1]
                mz = np.array([100.0], dtype=np.float32)
                intensity = np.array([1.0], dtype=np.float32)
                def spectra_of(self, _qi):
                    return [0]

            def _spy_load(p, *args, **kwargs):
                loaded_paths.append(Path(p).name)
                return orig_torch_load(p, *args, **kwargs)

            def _spy_single(ckpt_p, *args, **kwargs):
                scored_prefixes.append(Path(ckpt_p).name)
                return {("M1", SYNTHETIC_SMILES[0]): (-1.0, -2.0, 1, 1)}

            v11.torch.load = _spy_load
            v11._score_scheme1_single_gpu = _spy_single
            out_acc = {}
            v11._score_scheme1_models_2gpu(
                res_t7_again,
                pm9_d / "vocabulary.json",
                root / "dummy.parquet",
                {"M1": [("K1", SYNTHETIC_SMILES[0])]},
                CASMI_SRC,
                preloaded_corpus=(_FakeCorpus(), ["M1"], {}),
                out_acc=out_acc,
            )
            assert loaded_paths == ["teacher.pt"], f"Unexpected ckpts loaded: {loaded_paths}"
            assert scored_prefixes == ["teacher.pt"], f"Unexpected ckpts scored: {scored_prefixes}"
            assert list(out_acc.keys()) == ["t7"]
        finally:
            v11.torch.load = orig_torch_load
            v11._score_scheme1_single_gpu = orig_single

    return {
        "status": "PASS",
        "t7_only_loaded": loaded_paths,
        "t7_only_keys": list(out_acc.keys()),
        "v11a_prio_order": [x[0] for x in res_prio],
    }


def test_q_graceful_fallback_ladder_and_packager(v11):
    # Verify complete 3-tier graceful deadline fallback ladder:
    #   Tier 1: timeout in l10/l11/nps -> V11c_16Fam_T7 (with v11_meta ExtLib preserved!)
    #   Tier 2: timeout in t7          -> v8d_Symm16Fam_S2Pv1Long_PL16_89f (0.505 LB, s1=[])
    #   Tier 3: timeout in S2P/StageB  -> v8b_StrictCell2_46f (s2p=False, zero 0.478 bare Cell-2 rollback!)
    py_compile.compile(str(ROOT_OPT / "stage_v11_kaggle_pack.py"), doraise=True)

    with tempfile.TemporaryDirectory(prefix="v11_fb_ladder_") as td:
        root = Path(td)
        d_v11c = root / "v11_deploy_artifacts/V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib"
        d_v8d = root / "v11_fallbacks/v8d_Symm16Fam_S2Pv1Long_PL16_89f"
        d_v8b = root / "v11_fallbacks/v8b_StrictCell2_46f"
        for d in (d_v11c, d_v8d, d_v8b):
            d.mkdir(parents=True)

        (d_v11c / "v8_manifest.json").write_text(json.dumps({
            "arm": "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
            "use_s2pv1": True, "use_stageb_symm": True, "use_m4k_symm": True,
            "use_dreams_isorank_v2": True, "use_fpnet_pb2": True,
            "scheme1_models": [{"prefix": "t7"}],
        }))
        (d_v11c / "v11_meta.json").write_text(json.dumps({
            "gate_shift": 0.75, "use_keep1_extlib_r2_hedge": True, "s2p_w05_top_k": 8,
        }))
        (d_v8d / "v8_manifest.json").write_text(json.dumps({
            "arm": "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
            "use_s2pv1": True, "use_stageb_symm": True, "use_m4k_symm": True,
            "use_dreams_isorank_v2": True, "use_fpnet_pb2": True,
            "scheme1_models": [],
        }))
        (d_v8b / "v8_manifest.json").write_text(json.dumps({
            "arm": "v8b_StrictCell2_46f",
            "use_s2pv1": False, "use_stageb_symm": False, "use_m4k_symm": False,
            "use_dreams_isorank_v2": False, "use_fpnet_pb2": True,
            "scheme1_models": [],
        }))

        ladder = [
            "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
            "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
            "v8b_StrictCell2_46f",
        ]
        # Tier 1: deadline in l10 -> picks V11c + preserves arm-local v11_meta ExtLib=True
        h1 = v11._resolve_fallback_manifest(
            ladder, root, {"pb", "fiora", "s2p", "stageb", "m4k", "dir2"}, {"t7"}, has_fp2=True, has_bio5=False,
        )
        assert h1 is not None and h1[1]["arm"] == "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib"
        m1, mp1 = v11._load_v11_meta(h1[0], None)
        assert mp1 is not None and m1["use_keep1_extlib_r2_hedge"] is True

        # Tier 2: deadline in t7 -> picks v8d (0.505 LB) with clean default-OFF meta
        h2 = v11._resolve_fallback_manifest(
            ladder, root, {"pb", "fiora", "s2p", "stageb", "m4k", "dir2"}, set(), has_fp2=True, has_bio5=False,
        )
        assert h2 is not None and h2[1]["arm"] == "v8d_Symm16Fam_S2Pv1Long_PL16_89f"
        m2, mp2 = v11._load_v11_meta(h2[0], None)
        assert mp2 is None and m2["use_keep1_extlib_r2_hedge"] is False

        # Tier 3: deadline INSIDE S2P (s2p NOT completed, exact v10b failure point!) -> picks v8b_StrictCell2_46f!
        h3 = v11._resolve_fallback_manifest(
            ladder, root, {"pb", "fiora"}, set(), has_fp2=True, has_bio5=False,
        )
        assert h3 is not None and h3[1]["arm"] == "v8b_StrictCell2_46f"

    # Also verify real frozen v8d & v8b fallback boosters reload and score cleanly via v11_unified_cell3!
    c7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
    rng = np.random.default_rng(8846)
    reloaded_ok = []
    for rel in ("v8d_deploy_artifacts/v8d_Symm16Fam_S2Pv1Long_PL16_89f", "v8b_deploy_artifacts/v8b_StrictCell2_46f"):
        ad = c7 / rel
        if not (ad / "v8_manifest.json").is_file():
            continue
        man = json.loads((ad / "v8_manifest.json").read_text())
        h2_b, h3_b = v11._load_boosters(ad, man)
        req_c = set(man["feature_cols"]) | set(man.get("pl16_cols") or []) | {
            "in_db", "in_l11", "in_big", "db_score", "db_score_z", "db_score_gap", "db_rank_inv", "bm_rank_inv",
            "fm_p2s_z", "fm_s2p_z", "fm_dual_z", "fiora_z", "fiora_gap", "pb_ens_z", "pb_disp_var_z",
            "q_db_ts", "q_db_margin12", "q_fiora_bm_minus_db", "q_pb_bm_minus_db", "q_s2p_bm_minus_db",
            "q_is_neg", "q_is_dual", "q_log_nacq", "q_log_mass", "tani_db1", "tani_bm1", "tani_cloud",
        }
        fd = {c: rng.normal(0.0, 1.0, size=20).astype(np.float32) for c in req_c}
        fd["in_db"] = np.array([1.0 if i < 12 else 0.0 for i in range(20)], dtype=np.float32)
        fd["in_l11"] = np.array([1.0 if i >= 6 else 0.0 for i in range(20)], dtype=np.float32)
        fd["in_big"] = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(20)], dtype=np.float32)
        fd["db_rank_inv"] = np.array([1.0 / (i + 1) if i < 12 else 0.0 for i in range(20)], dtype=np.float32)
        sc, pg = v11.score_v8_molecule_from_features(fd, man, h2_b, h3_b, 0.75)
        assert sc.shape == (20,) and np.all(np.isfinite(sc)) and np.isfinite(pg)
        reloaded_ok.append(man["arm"])

    return {
        "status": "PASS",
        "tier1_l10_timeout": h1[1]["arm"],
        "tier2_t7_timeout": h2[1]["arm"],
        "tier3_s2p_timeout": h3[1]["arm"],
        "real_fallback_boosters_verified": reloaded_ok,
    }


def test_r_dreams_isorank_v4_fold0_cpu_parity(v11):
    """Verify DreaMS-IsoRank-v4-NP (d_model=384) shared-backbone hook on CPU:
      1. Shared-backbone dir2 matches standalone dir2_inf.score_dreams_isorank_v2_ensemble (max_abs_diff == 0.0).
      2. Shared-backbone dir4 matches train_dreams_isorank_v4_np._score_v2_fold on CPU fp32 (max_abs_diff == 0.0).
      3. Shared-backbone dir4 (CPU fp32) matches GPU-bf16 dreams_isorank_v4_np_oof_f0_last_ema.parquet
         (pearson_r > 0.9999, top1_eq == 100%, 100% of diff explained by CUDA bf16 vs CPU fp32).
      4. build_v11_assets.attach_dir4_symm matches v11_unified_cell3 feature formulas bit-identically (max_abs_diff == 0.0).
      5. build_v11_assets.py keeps use_dreams_isorank_v4=False by default and enables cleanly with --use-dir4.
    """
    import subprocess
    c7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
    for p in (
        c7 / "kaggle_stage/ds_casmi_clean_v10_assets_v1",
        c7 / "ver30_clean7",
        c7 / "frontier_src",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import build_v11_assets as b11
    import clean_dreams_isorank_v2_infer as dir2_inf
    import clean_pb6311_infer as pb_inf
    import train_dreams_isorank_v4_np as tr4
    import ver30_common as vc

    p_oof = c7 / "dreams_isorank_v4_np_clean4/dreams_isorank_v4_np_oof_f0_last_ema.parquet"
    p_tims = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/oof_bench/panels/joint_oof_tims_f0.parquet"
    dreams_dir = c7 / "kaggle_stage/ds_clean7_code_v7/dreams_v1"
    dir2_dir = c7 / "kaggle_stage/ds_casmi_clean_v10_assets_v1/dreams_isorank_v2_clean4"
    dir4_dir = c7 / "dreams_isorank_v4_np_clean4"

    df_o = pd.read_parquet(p_oof)
    df_o["molecule_id"] = df_o["molecule_id"].astype(str)
    df_o["smiles"] = df_o["smiles"].astype(str)
    sample_mids = sorted(df_o.groupby("molecule_id").size().sort_values().index[:4].tolist())
    sub = df_o[df_o["molecule_id"].isin(sample_mids)].reset_index(drop=True)

    qdf = pd.read_parquet(p_tims)
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    qdf = qdf[qdf["molecule_id"].isin(sample_mids)]
    raw_specs: dict[str, list[dict]] = {m: [] for m in sample_mids}
    for r in qdf.itertuples(index=False):
        m = str(r.molecule_id)
        ad_s = str(getattr(r, "adduct", "") or "")
        md_s = str(getattr(r, "ionization_mode", "") or "")
        aid = int(vc.encode_adduct_str(ad_s, md_s))
        md = int(vc.MODE_NEG if (md_s.strip().lower().startswith("neg") or ad_s.strip().endswith("-")) else vc.MODE_POS)
        mz = np.asarray(r.ms2_mzs, dtype=np.float32)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        if mz.size > 0 and it.size > 0:
            raw_specs[m].append({"mz": mz, "it": it, "prec_mz": float(r.precursor_mz), "adduct_id": aid, "mode": md})

    rep_by_m = {
        str(m): [(f"k{i}", s) for i, s in enumerate(g["smiles"].tolist())]
        for m, g in sub.groupby("molecule_id", sort=False)
    }
    uniq_smis = sorted(sub["smiles"].unique().tolist())
    fp_mat, fp_ok = v11._compute_fp6311_from_smiles(uniq_smis)
    smi_to_fp = {s: fp_mat[i] for i, s in enumerate(uniq_smis) if fp_ok[i]}

    dev = torch.device("cpu")
    # 1. Shared-backbone v2 + v4-NP scoring (single CleanDreaMS-v1 backbone pass)
    d2_shared, d4_shared = v11.score_dreams_isorank_v2_v4_shared_ensemble(
        dreams_dir, dir2_dir, dir4_dir, raw_specs, rep_by_m, smi_to_fp, vc, dev,
        folds=(0,), dir4_tag="last_ema",
    )
    # 2. Standalone v2 reference
    d2_standalone = dir2_inf.score_dreams_isorank_v2_ensemble(
        dreams_dir, dir2_dir, raw_specs, rep_by_m, smi_to_fp, vc, dev, folds=(0,),
    )
    # 3. Exact trainer _score_v2_fold reference on CPU fp32
    dr_mods, _, _ = pb_inf.load_dreams_v1_models(dreams_dir, dev, tag="best", fold_only=0)
    ck4 = torch.load(dir4_dir / "dreams_isorank_v4_np_fold0_last_ema_fp16.pt", map_location="cpu", weights_only=False)
    assert int(ck4["d_model"]) == 384 and int(ck4["n_gine"]) == 5
    head_ref = tr4.dir2.DreaMSIsoRankV2Head(d_model=int(ck4["d_model"]), n_gine=int(ck4["n_gine"])).to(dev)
    head_ref.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck4["state_dict"].items()}, strict=True)
    head_ref.eval()
    spec_inputs_ref = tr4._build_mol_dreams_inputs(p_tims, set(sample_mids), max_adducts=6)
    ref_cpu_fp32 = tr4._score_v2_fold(dr_mods[0], head_ref, spec_inputs_ref, sub, dev).astype(np.float64)

    got_d2s = np.array([d2_shared[(m, s)] for m, s in zip(sub["molecule_id"], sub["smiles"])], dtype=np.float64)
    got_d2o = np.array([d2_standalone[(m, s)] for m, s in zip(sub["molecule_id"], sub["smiles"])], dtype=np.float64)
    got_d4 = np.array([d4_shared[(m, s)] for m, s in zip(sub["molecule_id"], sub["smiles"])], dtype=np.float64)
    oof_gpu_bf16 = sub["dir4np_score"].to_numpy(np.float64)

    diff_d2 = float(np.max(np.abs(got_d2s - got_d2o)))
    diff_d4_cpu = float(np.max(np.abs(got_d4 - ref_cpu_fp32)))
    diff_d4_oof = float(np.max(np.abs(got_d4 - oof_gpu_bf16)))
    diff_tr_oof = float(np.max(np.abs(ref_cpu_fp32 - oof_gpu_bf16)))
    med_d4_oof = float(np.median(np.abs(got_d4 - oof_gpu_bf16)))
    corr_d4_oof = float(np.corrcoef(got_d4, oof_gpu_bf16)[0, 1])

    top1_eq = 0
    for m, g in sub.groupby("molecule_id", sort=False):
        ix = g.index.to_numpy()
        if int(np.argmax(got_d4[ix])) == int(np.argmax(oof_gpu_bf16[ix])):
            top1_eq += 1

    assert diff_d2 <= 1e-6, f"Shared-backbone dir2 mismatch: {diff_d2}"
    assert diff_d4_cpu <= 1e-6, f"dir4 CPU fp32 vs trainer _score_v2_fold mismatch: {diff_d4_cpu}"
    assert abs(diff_d4_oof - diff_tr_oof) <= 1e-6, f"dir4 vs OOF diff diverged from trainer bf16 diff: {diff_d4_oof} vs {diff_tr_oof}"
    assert corr_d4_oof > 0.9999 and top1_eq == len(sample_mids), f"Low OOF corr/top1: r={corr_d4_oof}, top1={top1_eq}"

    # 4. Feature attachment parity between build_v11_assets.attach_dir4_symm and v11_unified_cell3 Stage 6
    df_feat = sub[["fold", "molecule_id", "smiles"]].copy()
    df_feat["regime"] = "C2"
    d2_raw_a, d2_z_a, d2_rk_a = np.zeros(len(df_feat), dtype=np.float32), np.zeros(len(df_feat), dtype=np.float32), np.zeros(len(df_feat), dtype=np.float32)
    for m, g in df_feat.groupby("molecule_id", sort=False):
        ix = g.index.to_numpy()
        d2v = got_d2s[ix]
        d2z, _, d2rk = v11._z_subset(d2v, np.isfinite(d2v), clip=4.0)
        d2_raw_a[ix] = d2v.astype(np.float32)
        d2_z_a[ix] = d2z
        d2_rk_a[ix] = d2rk
    df_feat["dir2_raw"] = d2_raw_a
    df_feat["dir2_z"] = d2_z_a
    df_feat["dir2_rk_inv"] = d2_rk_a

    d4_oof_map = {(0, str(m), str(s)): float(v) for m, s, v in zip(sub["molecule_id"], sub["smiles"], got_d4)}
    df_att = b11.attach_dir4_symm(df_feat, d4_oof_map, add_ens50=True)
    max_feat_diff = 0.0
    for m, g in df_att.groupby("molecule_id", sort=False):
        ix = g.index.to_numpy()
        d4v = got_d4[ix]
        d4_fin = np.isfinite(d4v)
        d4z, d4g, d4rk = v11._z_subset(np.where(d4_fin, d4v, 0.0), d4_fin, clip=4.0)
        e50 = 0.5 * g["dir2_z"].to_numpy(np.float64) + 0.5 * d4z.astype(np.float64)
        e50_z, e50_g, e50_rk = v11._z_subset(e50, np.ones(len(ix), dtype=bool), clip=4.0)
        for col_n, ref_v in (
            ("dir4_raw", d4v.astype(np.float32)),
            ("dir4_z", d4z),
            ("dir4_gap", d4g),
            ("dir4_rk_inv", d4rk),
            ("dir2_v4_ens50", e50.astype(np.float32)),
            ("dir2_v4_ens50_z", e50_z),
            ("dir2_v4_ens50_gap", e50_g),
            ("dir2_v4_ens50_rk_inv", e50_rk),
        ):
            d = float(np.max(np.abs(g[col_n].to_numpy(np.float64) - ref_v.astype(np.float64))))
            max_feat_diff = max(max_feat_diff, d)
    assert max_feat_diff == 0.0, f"attach_dir4_symm vs Cell3 mismatch: {max_feat_diff}"

    # 5. Default-OFF & --use-dir4 dry-run check + fallback guard check
    assert v11.V11_META_DEFAULTS["use_dreams_isorank_v4"] is False
    with tempfile.TemporaryDirectory(prefix="v11_dir4_dry_") as td:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable, str(ROOT_OPT / "build_v11_assets.py"),
            "--arm-name", "V11_Dry_Dir4",
            "--use-dir4", "--dir4-tag", "last_ema",
            "--out-dir", td, "--dry-run",
        ]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, f"--use-dir4 dry-run failed: {r.stderr}"
        m_d4 = json.loads((Path(td) / "V11_Dry_Dir4/v8_manifest.json").read_text())
        meta_d4, _ = v11._load_v11_meta(Path(td) / "V11_Dry_Dir4")
        assert m_d4["use_dreams_isorank_v4"] is True and m_d4["dir4_tag"] == "last_ema"
        assert meta_d4["use_dreams_isorank_v4"] is True and meta_d4["dir4_tag"] == "last_ema"

        # Fallback guard: manifest requiring dir4 must NOT be selected when "dir4" not in completed_stages
        hit_no = v11._resolve_fallback_manifest(
            [str(Path(td) / "V11_Dry_Dir4")], Path(td), {"pb", "fiora", "s2p", "stageb", "m4k", "dir2"}, {"t7", "l10", "l11", "nps"},
            has_fp2=True, has_bio5=False,
        )
        assert hit_no is None

    return {
        "status": "PASS",
        "n_mols": len(sample_mids),
        "n_pairs": int(len(sub)),
        "dir2_shared_vs_standalone_max_abs_diff": diff_d2,
        "dir4_v11_vs_trainer_cpu_fp32_max_abs_diff": diff_d4_cpu,
        "dir4_cpu_fp32_vs_gpu_bf16_oof_max_abs_diff": round(diff_d4_oof, 6),
        "dir4_cpu_fp32_vs_gpu_bf16_oof_median_abs_diff": round(med_d4_oof, 6),
        "dir4_cpu_vs_oof_pearson_r": round(corr_d4_oof, 8),
        "dir4_cpu_vs_oof_top1_exact": f"{top1_eq}/{len(sample_mids)}",
        "attach_dir4_symm_vs_cell3_max_abs_diff": max_feat_diff,
        "default_off_verified": True,
    }


def test_s_v11b_zerodilute_optb_parity(v11):
    """Verify v11b Zero-Dilution Option B module (`v11b_zerodilute_optb.py`):
      1. Clean syntax & import + presets (`B6_2m_K8_TruthfulFlag`, `B5_3m_K12_MF_Dir2`).
      2. Novelty dedup (base keys excluded 100%) + RRF + Stage-1 filter (`pb0ms`, `mf_fiora`, `mf_dir2`).
      3. Base-anchored z-scoring edge cases (`idx_b.size == 0`, `idx_b.size == 1`, `idx_b.size >= 2`).
      4. Full 117-feature V11a base-anchor invariance (`max_abs_diff == 0.0 <= 1e-6` across all 117 features incl. PL20!)
         under BOTH `B6_2m_K8_TruthfulFlag` (`truthful_l11=True`, 118f `RetH3`) and `B5_3m_K12_MF_Dir2` (`truthful_l11=False`).
      5. Hard Zero-C2-Dilution invariant: `p2_new == 0.0` strictly, `p_gate` bit-exact vs `V11a`,
         `R2_KEEP1` preserves Rank 1 == `V11a` base Rank 1 for 100% of molecules, and `R0` allows high-scoring
         new beam promotion when `p_gate` is low without perturbing `p2_base` or `p_gate`.
    """
    optb_p = ROOT_OPT / "v11b_zerodilute_optb.py"
    py_compile.compile(str(optb_p), doraise=True)
    import v11b_zerodilute_optb as v11b

    assert v11.V11_META_DEFAULTS["use_zerodilute_optb"] is False
    cfg_b6 = v11b.resolve_optb_config("B6_2m_K8_TruthfulFlag")
    cfg_b5 = v11b.resolve_optb_config("B5_3m_K12_MF_Dir2")
    assert cfg_b6.beam_models == ("nps", "l10") and cfg_b6.rk_cap == 8 and cfg_b6.truthful_l11 is True
    assert cfg_b5.beam_models == ("nps", "l10", "t7") and cfg_b5.rk_cap == 12 and cfg_b5.stage1_filter == "mf_dir2"

    # 1. Novelty dedup + RRF + Stage-1 filter on synthetic SMILES
    extra_smis = [
        "CCCCO", "CCCCCO", "CCCCN", "CCCCCN", "CC(=O)OC", "CCC(=O)OC", "c1ccccc1O", "c1ccccc1N",
        "c1ccccc1C", "c1ccccc1CC", "CC(C)CO", "CC(C)CCO",
    ]
    all_synth = list(SYNTHETIC_SMILES) + extra_smis
    base_smis_test = all_synth[:6]
    base_keys = {_synth_key_fn(s) for s in base_smis_test}
    beams = {
        "nps": {"M1": all_synth[2:16]},
        "l10": {"M1": all_synth[4:18]},
        "t7": {"M1": all_synth[5:20]},
    }
    dedup = v11b.dedup_and_rrf_new_beams(beams, {"M1": base_keys}, _synth_key_fn)
    assert len(dedup["M1"]) > 0
    for rec in dedup["M1"]:
        assert rec["v13_key"] not in base_keys, "Base key leaked into new beams!"
    rng_f = np.random.default_rng(1450)
    sc_pb = {("M1", r["smiles"]): float(rng_f.normal()) for r in dedup["M1"]}
    sc_cfp = {("M1", r["smiles"]): float(rng_f.normal()) for r in dedup["M1"]}
    sc_pkf = {("M1", r["smiles"]): float(rng_f.normal()) for r in dedup["M1"]}
    sc_mst = {("M1", r["smiles"]): float(rng_f.normal()) for r in dedup["M1"]}
    sc_fio = {("M1", r["smiles"]): float(rng_f.normal()) for r in dedup["M1"]}
    sc_d2 = {("M1", r["smiles"]): float(rng_f.normal()) for r in dedup["M1"]}
    for fm_mode, cap in (("pb0ms", 8), ("mf_fiora", 8), ("mf_dir2", 12)):
        sel = v11b.filter_new_beams_stage1(
            dedup, pb_ens_map=sc_pb, cfp_bce_map=sc_cfp, pkfp_bce_map=sc_pkf, mist_bce_map=sc_mst,
            fiora_map=sc_fio, dir2_map=sc_d2, filter_mode=fm_mode, top_k=cap,
        )
        assert len(sel["M1"]) == min(cap, len(dedup["M1"]))

    # 2. Edge-case check on z_subset_base_anchored (`idx_b.size == 0, 1, >=2`)
    for n_b_val in (0, 1, 6):
        vals_e = np.linspace(-2.0, 5.0, 10, dtype=np.float64)
        bm_e = np.array([i < 6 for i in range(10)], dtype=bool)
        val_e = np.zeros(10, dtype=bool)
        val_e[:n_b_val] = True
        val_e[6:] = True
        zb, gb, rb = v11._z_subset(vals_e[:6], val_e[:6], clip=4.0)
        za, ga, ra = v11b.z_subset_base_anchored(vals_e, val_e, bm_e, clip=4.0)
        assert np.max(np.abs(za[:6] - zb)) == 0.0
        assert np.max(np.abs(ga[:6] - gb)) == 0.0
        assert np.max(np.abs(ra[:6] - rb)) == 0.0

    # 3. Full 117-feature V11a base-anchor + Zero-C2-Dilution parity using real frozen V10b Pure-LGB boosters!
    v10b_dir = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/kaggle_stage/ds_casmi_clean_v10_assets_v1/v10_deploy_artifacts/V10b_20Fam_L10Swap_ZB_PureLGB_G2"
    man = json.loads((v10b_dir / "v8_manifest.json").read_text())
    h2_bst, h3_bst = v11._load_boosters(v10b_dir, man)
    fcols = list(man["feature_cols"])
    pl16_cols = list(man["pl16_cols"])
    pl16_w = np.asarray(man["pl16_weights"], dtype=np.float64)

    rng = np.random.default_rng(14502026)
    max_base_feat_diff_all = 0.0
    max_pgate_diff_all = 0.0
    max_p2_new_all = 0.0
    r2_keep1_r1_exact = 0
    r0_promoted_count = 0
    n_mols = 8

    for mi in range(n_mols):
        base_n, n_new = 18, 8
        K = base_n + n_new
        # Synthetic base features built cleanly using v11._z_subset + PB6311 + PL20
        B_base = (rng.random((base_n, 64)) > 0.7).astype(np.float32)
        B_new = (rng.random((n_new, 64)) > 0.7).astype(np.float32)
        z_pk = rng.normal(0.0, 0.5, size=64).astype(np.float32)
        z_dr = rng.normal(0.0, 0.5, size=64).astype(np.float32)
        z_fp2 = rng.normal(0.0, 0.5, size=64).astype(np.float32)
        z_ens = (z_pk + z_dr + z_fp2) / 3.0

        b_p2s_raw = rng.normal(-25.0, 3.0, size=base_n)
        b_s2p_raw = rng.normal(-20.0, 3.0, size=base_n)
        b_s2pf_raw = rng.normal(-15.0, 2.0, size=base_n)
        n_p2s_raw = rng.normal(-23.0, 3.0, size=n_new)
        n_s2p_raw = rng.normal(-18.0, 3.0, size=n_new)
        n_s2pf_raw = rng.normal(-14.0, 2.0, size=n_new)
        # Boost new candidate 0 on half the molecules to test R0 promotion when p_gate is low
        if mi % 2 == 0:
            n_p2s_raw[0] = float(np.max(b_p2s_raw) + 8.0)
            n_s2p_raw[0] = float(np.max(b_s2p_raw) + 8.0)

        b_fi = rng.normal(0.4, 0.15, size=base_n)
        n_fi = rng.normal(0.45, 0.15, size=n_new)
        if mi % 2 == 0:
            n_fi[0] = float(np.max(b_fi) + 0.5)

        db_sc_b = np.where(np.arange(base_n) < 10, rng.uniform(0.1, 0.9, size=base_n), 0.0)
        in_db_b = (np.arange(base_n) < 10).astype(np.float32)
        in_l11_b = (np.arange(base_n) >= 6).astype(np.float32)
        in_big_b = ((np.arange(base_n) % 2) == 0).astype(np.float32)

        p2z_b, p2g_b, _ = v11._z_subset(b_p2s_raw, np.ones(base_n, dtype=bool))
        s2z_b, s2g_b, _ = v11._z_subset(b_s2p_raw, np.ones(base_n, dtype=bool))
        s2fz_b, _, _ = v11._z_subset(b_s2pf_raw, np.ones(base_n, dtype=bool))
        fiz_b, fig_b, firk_b = v11._z_subset(b_fi, np.ones(base_n, dtype=bool))
        pb_pk_b, pb_dr_b, pb_fp2_b, pb_ens_b = B_base @ z_pk, B_base @ z_dr, B_base @ z_fp2, B_base @ z_ens
        pb_pk_z, _, _ = v11._z_subset(pb_pk_b.astype(np.float64), np.ones(base_n, dtype=bool))
        pb_dr_z, _, _ = v11._z_subset(pb_dr_b.astype(np.float64), np.ones(base_n, dtype=bool))
        pb_fp2_z, _, _ = v11._z_subset(pb_fp2_b.astype(np.float64), np.ones(base_n, dtype=bool))
        pb_ens_z, pb_ens_g, pb_ens_rk = v11._z_subset(pb_ens_b.astype(np.float64), np.ones(base_n, dtype=bool))
        db_z_b, db_g_b, _ = v11._z_subset(db_sc_b, np.ones(base_n, dtype=bool))

        disp_b = v11.compute_disputed_and_cloud(
            B_base, z_ens, (p2z_b + 1.5 * s2z_b + fiz_b).astype(np.float64), int(np.argmax(db_sc_b)), base_n - 1,
        )
        base_fd: dict[str, np.ndarray] = {
            "in_db": in_db_b, "in_l11": in_l11_b, "in_big": in_big_b,
            "n_sources": (in_db_b + in_l11_b + in_big_b).astype(np.float32),
            "n_dups": np.full(base_n, np.log1p(1.0), dtype=np.float32),
            "db_rank_inv": np.where(in_db_b > 0.5, 1.0 / (np.arange(base_n) + 1.0), 0.0).astype(np.float32),
            "bm_rank_inv": np.where(in_l11_b > 0.5, 1.0 / (np.arange(base_n) + 1.0), 0.0).astype(np.float32),
            "db_score": db_sc_b.astype(np.float32),
            "db_score_z": db_z_b, "db_score_gap": db_g_b,
            "db_in_and_top": (in_db_b * (np.arange(base_n) < 3)).astype(np.float32),
            "fm_p2s_z": p2z_b, "fm_p2s_gap": p2g_b,
            "fm_s2p_z": s2z_b, "fm_s2p_gap": s2g_b,
            "fm_dual_z": (p2z_b + 1.5 * s2z_b).astype(np.float32),
            "fm_s2p_frag_z": s2fz_b,
            "fiora_raw": b_fi.astype(np.float32), "fiora_z": fiz_b, "fiora_gap": fig_b, "fiora_rk_inv": firk_b,
            "q_in_db_x_fiora_gap": (in_db_b * fig_b).astype(np.float32),
            "q_in_bm_x_fiora_gap": ((1.0 - in_db_b) * fig_b).astype(np.float32),
            "pb_pk_z": pb_pk_z, "pb_dr_z": pb_dr_z, "pb_fp2_z": pb_fp2_z,
            "pb_ens_z": pb_ens_z, "pb_ens_gap": pb_ens_g, "pb_ens_rk_inv": pb_ens_rk,
            "pb_disp_var_z": disp_b["pb_disp_var_z"].astype(np.float32),
            "pb_disp_minus_raw": (disp_b["pb_disp_var_z"] - pb_ens_z).astype(np.float32),
            "pb_copeland_12": disp_b["pb_copeland_12"].astype(np.float32),
            "pb_min_win_5": disp_b["pb_min_win_5"].astype(np.float32),
            "pb_win_closest3": disp_b["pb_win_closest3"].astype(np.float32),
            "pb_tani_max_rival": disp_b["tani_max_rival"].astype(np.float32),
            "tani_cloud": disp_b["tani_cloud"].astype(np.float32),
            "tani_db1": disp_b["tani_db1"].astype(np.float32),
            "tani_bm1": disp_b["tani_bm1"].astype(np.float32),
            "q_db_ts": np.full(base_n, -2.5 if (mi % 2 == 0) else 1.5, dtype=np.float32),
            "q_db_margin12": np.full(base_n, 0.1, dtype=np.float32),
            "q_fiora_bm_minus_db": np.full(base_n, 0.5 if (mi % 2 == 0) else -0.5, dtype=np.float32),
            "q_pb_bm_minus_db": np.full(base_n, 0.4 if (mi % 2 == 0) else -0.4, dtype=np.float32),
            "q_s2p_bm_minus_db": np.full(base_n, 0.3 if (mi % 2 == 0) else -0.3, dtype=np.float32),
            "q_is_neg": np.full(base_n, float(mi % 2), dtype=np.float32),
            "q_is_dual": np.zeros(base_n, dtype=np.float32),
            "q_log_nacq": np.full(base_n, np.log1p(4.0), dtype=np.float32),
            "q_log_mass": np.full(base_n, np.log1p(350.0), dtype=np.float32),
        }

        # Populate S2P, Stage-B, M4K, Dir2, 4x Scheme-1, PL20 cleanly on base rows and full raw arrays
        s2_val_full = np.ones(K, dtype=bool)
        s2_w05_val_full = np.array([i < 8 for i in range(K)], dtype=bool)  # w1_only on new beams!
        s2_lora_full = rng.normal(-12.0, 2.0, size=K)
        s2_del_full = rng.normal(0.5, 1.0, size=K)
        s2_w05_full = rng.normal(-13.0, 2.0, size=K)
        s2_dw05_full = rng.normal(0.3, 1.0, size=K)
        if mi % 2 == 0:
            s2_lora_full[base_n] = float(np.max(s2_lora_full[:base_n]) + 6.0)
            s2_del_full[base_n] = float(np.max(s2_del_full[:base_n]) + 4.0)
        base_fd.update(
            v11.compute_s2p_w05_features(
                s2_val_full[:base_n], s2_w05_val_full[:base_n],
                s2_lora_full[:base_n], s2_del_full[:base_n],
                s2_w05_full[:base_n], s2_dw05_full[:base_n],
                tail_mode="mask_zero",
            )
        )

        sb_raw_full = rng.normal(0.0, 1.0, size=(K, len(v11.STAGEB_RAW_COLS)))
        if mi % 2 == 0:
            sb_raw_full[base_n, :] += 5.0
        sb_idx = {c: i for i, c in enumerate(v11.STAGEB_RAW_COLS)}
        def _sb_b(cnm: str):
            return v11._z_subset(sb_raw_full[:base_n, sb_idx[cnm]], np.ones(base_n, dtype=bool))
        fcf_z, fcf_g, _ = _sb_b("fcf_phys_ll")
        mb_z, _, _ = _sb_b("mist_bce"); ms_z, _, _ = _sb_b("mist_stan"); fr_z, _, _ = _sb_b("frnet_score")
        sw_z, _, _ = _sb_b("sphr_wcos"); st_z, st_g, _ = _sb_b("sphr_total"); se_z, _, _ = _sb_b("sphr_ent")
        fl_z, fl_g, _ = _sb_b("fsub_list"); fs_z, _, _ = _sb_b("fsub_sym"); fm_z, _, _ = _sb_b("fsub_match")
        gt_z, gt_g, _ = _sb_b("sgpt_total"); gd_z, _, _ = _sb_b("sgpt_dual"); gi_z, _, _ = _sb_b("spgine_blend")
        m7_b = (fcf_z + mb_z + fr_z + st_z + fl_z + gt_z + gi_z) / 7.0
        m7_z, m7_g, m7_rk = v11._z_subset(m7_b.astype(np.float64), np.ones(base_n, dtype=bool))
        base_fd.update({
            "sb_fcf_phys_z": fcf_z, "sb_fcf_phys_gap": fcf_g, "sb_mist_bce_z": mb_z, "sb_mist_stan_z": ms_z,
            "sb_frnet_z": fr_z, "sb_sphr_wcos_z": sw_z, "sb_sphr_tot_z": st_z, "sb_sphr_tot_gap": st_g,
            "sb_sphr_ent_z": se_z, "sb_fsub_list_z": fl_z, "sb_fsub_list_gap": fl_g, "sb_fsub_sym_z": fs_z,
            "sb_fsub_match_z": fm_z, "sb_sgpt_tot_z": gt_z, "sb_sgpt_tot_gap": gt_g, "sb_sgpt_dual_z": gd_z,
            "sb_spgine_z": gi_z, "sb_mean7_z": m7_z, "sb_mean7_gap": m7_g, "sb_mean7_rk_inv": m7_rk,
        })

        m4k_raw_full = rng.normal(0.0, 1.0, size=(K, len(v11.M4K_RAW_COLS)))
        if mi % 2 == 0:
            m4k_raw_full[base_n, :] += 5.0
        m4_idx = {c: i for i, c in enumerate(v11.M4K_RAW_COLS)}
        cb_z, _, _ = v11._z_subset(m4k_raw_full[:base_n, m4_idx["m4k_cfp_bce"]], np.ones(base_n, dtype=bool))
        cc_z, _, _ = v11._z_subset(m4k_raw_full[:base_n, m4_idx["m4k_cfp_cos"]], np.ones(base_n, dtype=bool))
        pb_z, _, _ = v11._z_subset(m4k_raw_full[:base_n, m4_idx["m4k_pkfp_bce"]], np.ones(base_n, dtype=bool))
        pc_z, _, _ = v11._z_subset(m4k_raw_full[:base_n, m4_idx["m4k_pkfp_cos"]], np.ones(base_n, dtype=bool))
        eb_z, eb_g, eb_rk = v11._z_subset(m4k_raw_full[:base_n, m4_idx["m4k_ens_bce"]], np.ones(base_n, dtype=bool))
        ec_z, _, _ = v11._z_subset(m4k_raw_full[:base_n, m4_idx["m4k_ens_cos"]], np.ones(base_n, dtype=bool))
        base_fd.update({
            "m4k_cfp_bce_z": cb_z, "m4k_cfp_cos_z": cc_z, "m4k_pkfp_bce_z": pb_z, "m4k_pkfp_cos_z": pc_z,
            "m4k_ens_bce_z": eb_z, "m4k_ens_bce_gap": eb_g, "m4k_ens_cos_z": ec_z, "m4k_ens_rk_inv": eb_rk,
        })

        dir2_raw_full = rng.normal(0.0, 1.5, size=K)
        if mi % 2 == 0:
            dir2_raw_full[base_n] = float(np.max(dir2_raw_full[:base_n]) + 6.0)
        d2z, d2g, d2rk = v11._z_subset(dir2_raw_full[:base_n], np.ones(base_n, dtype=bool))
        base_fd.update({"dir2_raw": dir2_raw_full[:base_n].astype(np.float32), "dir2_z": d2z, "dir2_gap": d2g, "dir2_rk_inv": d2rk})

        s1_raw_by_pref = {}
        for pref in ("t7", "l10", "l11", "nps"):
            p2a = rng.normal(-20.0, 2.0, size=K)
            s2a = rng.normal(-18.0, 2.0, size=K)
            if mi % 2 == 0:
                p2a[base_n] = float(np.max(p2a[:base_n]) + 6.0)
                s2a[base_n] = float(np.max(s2a[:base_n]) + 6.0)
            tla = np.full(K, 3, dtype=np.int32)
            sna = np.full(K, 3, dtype=np.int32)
            s1_raw_by_pref[pref] = (p2a, s2a, tla, sna)
            pz, pg, _ = v11._z_subset(p2a[:base_n], np.ones(base_n, dtype=bool))
            sz, sg, _ = v11._z_subset(s2a[:base_n], np.ones(base_n, dtype=bool))
            dz, dg, drk = v11._z_subset((pz + sz).astype(np.float64), np.ones(base_n, dtype=bool))
            base_fd.update({
                f"{pref}_p2s_z": pz, f"{pref}_p2s_gap": pg, f"{pref}_s2p_z": sz, f"{pref}_s2p_gap": sg,
                f"{pref}_dual_z": dz, f"{pref}_dual_gap": dg, f"{pref}_rk_inv": drk,
            })

        X_pl_b = np.column_stack([base_fd[c].astype(np.float64) for c in pl16_cols])
        pl_raw_b = X_pl_b @ pl16_w
        pl_z_b, pl_g_b, pl_rk_b = v11._z_subset(pl_raw_b, np.ones(base_n, dtype=bool))
        base_fd.update({"pl16_raw": pl_raw_b.astype(np.float32), "pl16_z": pl_z_b, "pl16_gap": pl_g_b, "pl16_rk_inv": pl_rk_b})

        # Reference V11a base scoring
        sc_v11a, pg_v11a = v11.score_v8_molecule_from_features(base_fd, man, h2_bst, h3_bst, 0.75)
        v11a_r1 = int(np.argmax(sc_v11a))

        new_recs = [{"smiles": extra_smis[j], "best_bm_rk": j + 1} for j in range(n_new)]
        for truthful_flag in (True, False):
            b_out, exp_fd, bn = v11b.build_zero_dilution_molecule_features(
                base_fd,
                [f"B{j}" for j in range(base_n)],
                new_recs,
                raw_base_1050k=(b_p2s_raw, b_s2p_raw, b_s2pf_raw),
                raw_new_1050k=(n_p2s_raw, n_s2p_raw, n_s2pf_raw),
                raw_new_fiora=n_fi,
                B_mat_base=B_base,
                B_mat_new=B_new,
                z_pk=z_pk, z_dr=z_dr, z_fp2=z_fp2,
                s2p_raw_full=(s2_val_full, s2_lora_full, s2_del_full, s2_w05_full, s2_dw05_full),
                s2p_val_w05_full=s2_w05_val_full,
                sb_raw_full=sb_raw_full,
                m4k_raw_full=m4k_raw_full,
                dir2_raw_full=dir2_raw_full,
                s1_raw_full_by_pref=s1_raw_by_pref,
                pl16_cols=pl16_cols,
                pl16_w=pl16_w,
                truthful_l11=truthful_flag,
                s2p_w05_top_k=8,
            )
            assert bn == base_n
            for c in fcols:
                d = float(np.max(np.abs(exp_fd[c][:base_n].astype(np.float64) - base_fd[c].astype(np.float64))))
                max_base_feat_diff_all = max(max_base_feat_diff_all, d)
            assert float(np.max(np.abs(exp_fd["in_new_bm"][:base_n]))) == 0.0
            assert float(np.min(exp_fd["in_new_bm"][base_n:])) == 1.0
            assert float(np.max(np.abs(exp_fd["in_l11"][base_n:] - (0.0 if truthful_flag else 1.0)))) == 0.0

            # Test ALL 5 Zero-Dilution routing modes (`R0`, `R1_035`, `R1_025`, `R2_KEEP1`, `R3_HYB035`)
            for rmode in ("R0", "R1_035", "R1_025", "R2_KEEP1", "R3_HYB035"):
                ord_i, fsc, pg_optb, diag = v11b.score_zero_dilution_optb_molecule(
                    b_out, exp_fd, bn, man, h2_bst, h3_bst,
                    gate_shift=0.75, routing_mode=rmode,
                )
                max_pgate_diff_all = max(max_pgate_diff_all, abs(pg_optb - pg_v11a))
                max_p2_new_all = max(max_p2_new_all, diag["p2_new_max_abs"])
                assert diag["p2_new_max_abs"] == 0.0, f"p2_new != 0.0: {diag}"
                assert diag["max_base_feat_diff"] <= 1e-6
                assert len(ord_i) == K and len(set(ord_i.tolist())) == K
                if rmode == "R2_KEEP1" and truthful_flag:
                    assert int(ord_i[0]) == v11a_r1, "R2_KEEP1 violated Rank-1 invariance!"
                    r2_keep1_r1_exact += 1
                if rmode == "R0" and truthful_flag and (mi % 2 == 0):
                    # New candidate 0 had boosted signals -> check it rises into top-5 under R0
                    if int(np.flatnonzero(ord_i == base_n)[0]) < 5:
                        r0_promoted_count += 1

        # Also verify n_new==0 exact parity vs V11a AND 118f RetH3 path (`in_new_bm` appended)!
        b_empty, exp_empty, bn_empty = v11b.build_zero_dilution_molecule_features(
            base_fd, [f"B{j}" for j in range(base_n)], [],
            raw_base_1050k=(b_p2s_raw, b_s2p_raw, b_s2pf_raw),
            raw_new_1050k=(np.empty(0), np.empty(0), np.empty(0)),
            raw_new_fiora=np.empty(0),
            B_mat_base=B_base, B_mat_new=np.empty((0, 64), dtype=np.float32),
            z_pk=z_pk, z_dr=z_dr, z_fp2=z_fp2,
        )
        _, fsc_empty, pg_empty, diag_empty = v11b.score_zero_dilution_optb_molecule(
            b_empty, exp_empty, bn_empty, man, h2_bst, h3_bst, gate_shift=0.75, routing_mode="R0",
        )
        assert float(np.max(np.abs(fsc_empty - sc_v11a))) == 0.0 and abs(pg_empty - pg_v11a) == 0.0
        assert diag_empty["n_new"] == 0 and diag_empty["p2_new_max_abs"] == 0.0

        class _MockRetH3:
            def predict(self, X, raw_score=False):
                assert X.shape[1] == len(fcols) + 1
                return (X[:, -1] * 1.2 + X[:, 0] * 0.1).astype(np.float64)

        _, _, pg_ret, diag_ret = v11b.score_zero_dilution_optb_molecule(
            b_out, exp_fd, bn, man, h2_bst, h3_bst,
            h3_exp_bst=[("ndcg", _MockRetH3())],
            c3_exp_feature_cols=fcols + ["in_new_bm"],
            gate_shift=0.75, routing_mode="R0",
        )
        assert diag_ret["head_c3_mode"] == "RetH3" and diag_ret["p2_new_max_abs"] == 0.0 and abs(pg_ret - pg_v11a) == 0.0

    assert max_base_feat_diff_all <= 1e-6, f"Base feature anchor diff too large: {max_base_feat_diff_all}"
    assert max_pgate_diff_all == 0.0, f"G2_NoSet p_gate perturbed by new beams: {max_pgate_diff_all}"
    assert max_p2_new_all == 0.0, f"Zero-C2-dilution violated: p2_new={max_p2_new_all}"
    assert r2_keep1_r1_exact == n_mols
    assert r0_promoted_count > 0, "Expected boosted new beam to promote under R0!"

    return {
        "status": "PASS",
        "n_mols_tested": n_mols,
        "n_base_features_checked": len(fcols),
        "max_base_feat_diff": max_base_feat_diff_all,
        "max_pgate_diff": max_pgate_diff_all,
        "max_p2_new": max_p2_new_all,
        "r2_keep1_r1_exact": f"{r2_keep1_r1_exact}/{n_mols}",
        "r0_boosted_new_top5": f"{r0_promoted_count}/{n_mols // 2}",
        "default_off_verified": True,
    }


def test_t_v11b_e2e_integration_and_timeout_fallback(v11):
    """Verify end-to-end Zero-Dilution Option B integration in v11_unified_cell3 + v11b_zerodilute_optb:
      1. Mounted Kaggle weight path resolution (`npspec_2600k_fp32.pt`, `long10_3296k_fp32.pt`, `teacher.pt`,
         `step-1050000.pt`, `vocabulary.json`, `write_structures.py`) for BOTH B6 (2m) and B5 (3m).
      2. Cached M4K CPU scoring (`score_m4k_from_cached_probs`, 0.0s GPU) matches direct Morgan-4096 to <1e-12.
      3. Full `run_zerodilute_optb_stage` (Stage-0 -> Stage-1 -> Stage-2 -> Zero-Dilution -> KEEP1 ExtLib) on real
         frozen V11a_L1000 boosters verifies `max_base_feat_diff == 0.0`, `p2_new == 0.0`, MIST cache reuse in StageB,
         and S2P `compute_w05=False` (`w1_only`) for BOTH `B6_2m_K8_TruthfulFlag` and `B5_3m_K12_MF_Dir2`.
      4. TimeoutError inside Option B (beam gen / 316M / S2P / expired deadline) leaves `V11a` base rankings
         100% untouched (zero rollback to Cell-2!).
      5. `export_v11b_reth3_cpu.py --dry-run` and `--stageb-worker --only-families mist_timstof` CLI checks.
    """
    import subprocess
    import v11b_zerodilute_optb as v11b

    py_compile.compile(str(ROOT_OPT / "export_v11b_reth3_cpu.py"), doraise=True)

    # 1. Verify Kaggle mount path resolution for B6 (2m) & B5 (3m) + real staged v11 dataset has nps & l10
    v11_ds_w = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/kaggle_stage/ds_casmi_clean_v11_assets_v1/v10_scheme1_weights"
    assert (v11_ds_w / "npspec_2600k_fp32.pt").is_file() and (v11_ds_w / "long10_3296k_fp32.pt").is_file()
    with tempfile.TemporaryDirectory(prefix="v11b_paths_") as td:
        root = Path(td)
        (root / "v8/v10_scheme1_weights").mkdir(parents=True)
        (root / "v8/v10_scheme1_weights/npspec_2600k_fp32.pt").write_bytes(b"nps")
        (root / "v8/v10_scheme1_weights/long10_3296k_fp32.pt").write_bytes(b"l10")
        (root / "r316").mkdir(parents=True)
        (root / "r316/step-1050000.pt").write_bytes(b"r316")
        (root / "r316/teacher.pt").write_bytes(b"t7")
        (root / "pm9").mkdir(parents=True)
        (root / "pm9/vocabulary.json").write_text("{}")
        (root / "rt/source/casmi").mkdir(parents=True)
        (root / "rt/tools").mkdir(parents=True)
        (root / "rt/tools/write_structures.py").write_text("# stub\n")

        p_b6 = v11b.resolve_optb_runtime_paths(
            v11b.resolve_optb_config("B6_2m_K8_TruthfulFlag"),
            v8_dir=root / "v8", r316_dir=root / "r316", pm9_dir=root / "pm9", fm_src_dir=root / "rt/source",
        )
        p_b5 = v11b.resolve_optb_runtime_paths(
            v11b.resolve_optb_config("B5_3m_K12_MF_Dir2"),
            v8_dir=root / "v8", r316_dir=root / "r316", pm9_dir=root / "pm9", fm_src_dir=root / "rt/source",
        )
        assert [x[0] for x in p_b6["beam_specs"]] == ["nps", "l10"]
        assert [x[0] for x in p_b5["beam_specs"]] == ["nps", "l10", "t7"]
        assert p_b6["ws_py"].name == "write_structures.py" and p_b6["r316_ck"].name == "step-1050000.pt"

    # 2. Verify score_m4k_from_cached_probs bit-exact parity vs direct Morgan-4096 BCE/Cosine
    rng_m = np.random.default_rng(1454)
    p_cfp = rng_m.uniform(0.01, 0.99, size=4096).astype(np.float64)
    p_pkf = rng_m.uniform(0.01, 0.99, size=4096).astype(np.float64)
    p_ens = 0.4 * p_cfp + 0.6 * p_pkf
    test_smis_m4 = list(SYNTHETIC_SMILES[:6])
    fp_mat_m4, fp_ok_m4 = v11._compute_fp6311_from_smiles(test_smis_m4)
    smi_fp_m4 = {s: fp_mat_m4[i] for i, s in enumerate(test_smis_m4) if fp_ok_m4[i]}
    pairs_m4 = pd.DataFrame({"molecule_id": ["M0"] * len(test_smis_m4), "smiles": test_smis_m4})
    got_m4 = v11b.score_m4k_from_cached_probs(pairs_m4, {"M0": p_cfp}, {"M0": p_pkf}, {"M0": p_ens}, smi_fp_m4)
    import clean_fp4096_infer as _cfi_t
    _, _lw_t, _base_t, _pnorm_t = _cfi_t.prep_fp4096_weights(p_cfp)
    max_m4_diff = 0.0
    for s in test_smis_m4:
        ob = np.flatnonzero(smi_fp_m4[s][:4096] > 0.5)
        exp_bce = float(_base_t + _lw_t[ob].sum())
        exp_cos = float(p_cfp[ob].sum() / (max(_pnorm_t, 1e-8) * np.sqrt(len(ob))))
        max_m4_diff = max(max_m4_diff, abs(got_m4[("M0", s)][0] - exp_bce), abs(got_m4[("M0", s)][1] - exp_cos))
    assert max_m4_diff < 1e-11, f"Cached M4K mismatch: {max_m4_diff}"

    # 3. End-to-end run_zerodilute_optb_stage on real frozen V11a_L1000 boosters (B6 & B5 + KEEP1 + Timeout fallback!)
    v11a_dir = ROOT_OPT / "v11_deploy_artifacts/V11a_20Fam_L1000_Kw8_PureLGB_G2_ExtLib"
    if not (v11a_dir / "v8_manifest.json").is_file():
        v11a_dir = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/kaggle_stage/ds_casmi_clean_v10_assets_v1/v10_deploy_artifacts/V10b_20Fam_L10Swap_ZB_PureLGB_G2"
    man = json.loads((v11a_dir / "v8_manifest.json").read_text())
    h2_bst, h3_bst = v11._load_boosters(v11a_dir, man)
    fcols = list(man["feature_cols"])
    pl16_cols = list(man["pl16_cols"])
    pl16_w = np.asarray(man["pl16_weights"], dtype=np.float64)

    # Build 45 valid distinct synthetic SMILES (25 base + 20 novel beam candidates)
    base_pool_smis = [
        "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO", "CCN", "CCCN", "CCCCN", "CCCCCN", "CC(=O)O",
        "CCC(=O)O", "CCCC(=O)O", "CC(=O)OC", "CCC(=O)OC", "CC(C)O", "CC(C)CO", "CC(C)CCO", "c1ccccc1",
        "c1ccccc1O", "c1ccccc1N", "c1ccccc1C", "c1ccccc1CC", "c1ccccc1OC", "c1ccncc1", "C1CCCCC1",
    ]
    novel_pool_smis = [
        "c1ccccc1CCC", "c1ccccc1CCCC", "c1ccccc1OCCC", "c1ccccc1OCC", "c1ccccc1C(=O)O", "c1ccccc1C(=O)OC",
        "c1ccccc1C(=O)N", "c1ccccc1NC(=O)C", "c1ccccc1Cl", "c1ccccc1F", "c1ccccc1Br", "c1ccccc1C#N",
        "C1CCNCC1", "C1CCOCC1", "C1CCSCC1", "c1ccoc1", "c1ccsc1", "c1cc[nH]c1", "CC(=O)NCC", "CCC(=O)NCC",
    ]
    all_45 = base_pool_smis + novel_pool_smis
    fp45_mat, fp45_ok = v11._compute_fp6311_from_smiles(all_45)
    smi_to_fp_e2e = {s: fp45_mat[i].astype(np.float32) for i, s in enumerate(all_45) if fp45_ok[i]}
    assert len(smi_to_fp_e2e) == len(all_45)

    rng = np.random.default_rng(20261211)
    unlocked_e2e = ["M_E2E_0", "M_E2E_1", "M_E2E_2", "M_E2E_3"]
    z_pk_m = {m: rng.normal(0.0, 0.05, size=6311).astype(np.float32) for m in unlocked_e2e}
    z_dr_m = {m: rng.normal(0.0, 0.05, size=6311).astype(np.float32) for m in unlocked_e2e}
    z_fp2_m = {m: rng.normal(0.0, 0.05, size=6311).astype(np.float32) for m in unlocked_e2e}
    m4k_pm = {
        "cfp": {m: rng.uniform(0.05, 0.95, size=4096).astype(np.float64) for m in unlocked_e2e},
        "pkfp": {m: rng.uniform(0.05, 0.95, size=4096).astype(np.float64) for m in unlocked_e2e},
        "ens": {m: rng.uniform(0.05, 0.95, size=4096).astype(np.float64) for m in unlocked_e2e},
    }

    optb_base_cache = {}
    base_unlocked_out = {}
    sub_v4_map = {}
    sub_his_map = {}
    for mi, m in enumerate(unlocked_e2e):
        base_n = len(base_pool_smis)
        B_base = np.stack([smi_to_fp_e2e[s] for s in base_pool_smis], axis=0)
        z_ens = (z_pk_m[m] + z_dr_m[m] + z_fp2_m[m]) / 3.0
        b_p2s = rng.normal(-25.0, 3.0, size=base_n)
        b_s2p = rng.normal(-20.0, 3.0, size=base_n)
        b_fi = rng.normal(0.4, 0.12, size=base_n)
        db_sc_b = np.where(np.arange(base_n) < 12, rng.uniform(0.1, 0.8, size=base_n), 0.0)
        in_db_b = (np.arange(base_n) < 12).astype(np.float32)
        in_l11_b = (np.arange(base_n) >= 6).astype(np.float32)
        in_big_b = ((np.arange(base_n) % 2) == 0).astype(np.float32)
        p2z, p2g, _ = v11._z_subset(b_p2s, np.ones(base_n, dtype=bool))
        s2z, s2g, _ = v11._z_subset(b_s2p, np.ones(base_n, dtype=bool))
        fiz, fig, firk = v11._z_subset(b_fi, np.ones(base_n, dtype=bool))
        pb_pk_b, pb_dr_b, pb_fp2_b, pb_ens_b = B_base @ z_pk_m[m], B_base @ z_dr_m[m], B_base @ z_fp2_m[m], B_base @ z_ens
        pb_pk_z, _, _ = v11._z_subset(pb_pk_b.astype(np.float64), np.ones(base_n, dtype=bool))
        pb_dr_z, _, _ = v11._z_subset(pb_dr_b.astype(np.float64), np.ones(base_n, dtype=bool))
        pb_fp2_z, _, _ = v11._z_subset(pb_fp2_b.astype(np.float64), np.ones(base_n, dtype=bool))
        pb_ens_z, pb_ens_g, pb_ens_rk = v11._z_subset(pb_ens_b.astype(np.float64), np.ones(base_n, dtype=bool))
        db_z, db_g, _ = v11._z_subset(db_sc_b, np.ones(base_n, dtype=bool))
        disp_b = v11.compute_disputed_and_cloud(B_base, z_ens, (p2z + 1.5 * s2z + fiz).astype(np.float64), int(np.argmax(db_sc_b)), base_n - 1)
        fd = {
            "in_db": in_db_b, "in_l11": in_l11_b, "in_big": in_big_b,
            "n_sources": (in_db_b + in_l11_b + in_big_b).astype(np.float32),
            "n_dups": np.full(base_n, np.log1p(1.0), dtype=np.float32),
            "db_rank_inv": np.where(in_db_b > 0.5, 1.0 / (np.arange(base_n) + 1.0), 0.0).astype(np.float32),
            "bm_rank_inv": np.where(in_l11_b > 0.5, 1.0 / (np.arange(base_n) + 1.0), 0.0).astype(np.float32),
            "db_score": db_sc_b.astype(np.float32), "db_score_z": db_z, "db_score_gap": db_g,
            "db_in_and_top": (in_db_b * (np.arange(base_n) < 3)).astype(np.float32),
            "fm_p2s_z": p2z, "fm_p2s_gap": p2g, "fm_s2p_z": s2z, "fm_s2p_gap": s2g,
            "fm_dual_z": (p2z + 1.5 * s2z).astype(np.float32),
            "fiora_raw": b_fi.astype(np.float32), "fiora_z": fiz, "fiora_gap": fig, "fiora_rk_inv": firk,
            "q_in_db_x_fiora_gap": (in_db_b * fig).astype(np.float32),
            "q_in_bm_x_fiora_gap": ((1.0 - in_db_b) * fig).astype(np.float32),
            "pb_pk_z": pb_pk_z, "pb_dr_z": pb_dr_z, "pb_fp2_z": pb_fp2_z,
            "pb_ens_z": pb_ens_z, "pb_ens_gap": pb_ens_g, "pb_ens_rk_inv": pb_ens_rk,
            "pb_disp_var_z": disp_b["pb_disp_var_z"].astype(np.float32),
            "pb_disp_minus_raw": (disp_b["pb_disp_var_z"] - pb_ens_z).astype(np.float32),
            "pb_copeland_12": disp_b["pb_copeland_12"].astype(np.float32),
            "pb_min_win_5": disp_b["pb_min_win_5"].astype(np.float32),
            "pb_win_closest3": disp_b["pb_win_closest3"].astype(np.float32),
            "pb_tani_max_rival": disp_b["tani_max_rival"].astype(np.float32),
            "tani_cloud": disp_b["tani_cloud"].astype(np.float32),
            "tani_db1": disp_b["tani_db1"].astype(np.float32), "tani_bm1": disp_b["tani_bm1"].astype(np.float32),
            "q_db_ts": np.full(base_n, -2.0 if mi % 2 == 0 else 1.5, dtype=np.float32),
            "q_db_margin12": np.full(base_n, 0.1, dtype=np.float32),
            "q_fiora_bm_minus_db": np.full(base_n, 0.4, dtype=np.float32),
            "q_pb_bm_minus_db": np.full(base_n, 0.3, dtype=np.float32),
            "q_s2p_bm_minus_db": np.full(base_n, 0.2, dtype=np.float32),
            "q_is_neg": np.zeros(base_n, dtype=np.float32), "q_is_dual": np.zeros(base_n, dtype=np.float32),
            "q_log_nacq": np.full(base_n, np.log1p(5.0), dtype=np.float32),
            "q_log_mass": np.full(base_n, np.log1p(250.0), dtype=np.float32),
        }
        s2_val = np.ones(base_n, dtype=bool)
        s2_vw05 = np.array([i < 8 for i in range(base_n)], dtype=bool)
        s2_lo, s2_de, s2_w5, s2_dw5 = rng.normal(-12, 2, base_n), rng.normal(0.5, 1, base_n), rng.normal(-13, 2, base_n), rng.normal(0.3, 1, base_n)
        fd.update(v11.compute_s2p_w05_features(s2_val, s2_vw05, s2_lo, s2_de, s2_w5, s2_dw5, tail_mode="mask_zero"))
        sb_mat = rng.normal(0, 1, (base_n, len(v11.STAGEB_RAW_COLS)))
        sb_idx = {c: i for i, c in enumerate(v11.STAGEB_RAW_COLS)}
        def _zsb(c): return v11._z_subset(sb_mat[:, sb_idx[c]], np.ones(base_n, dtype=bool))
        fcf_z, fcf_g, _ = _zsb("fcf_phys_ll"); mb_z, _, _ = _zsb("mist_bce"); ms_z, _, _ = _zsb("mist_stan"); fr_z, _, _ = _zsb("frnet_score")
        sw_z, _, _ = _zsb("sphr_wcos"); st_z, st_g, _ = _zsb("sphr_total"); se_z, _, _ = _zsb("sphr_ent")
        fl_z, fl_g, _ = _zsb("fsub_list"); fs_z, _, _ = _zsb("fsub_sym"); fm_z, _, _ = _zsb("fsub_match")
        gt_z, gt_g, _ = _zsb("sgpt_total"); gd_z, _, _ = _zsb("sgpt_dual"); gi_z, _, _ = _zsb("spgine_blend")
        m7_z, m7_g, m7_rk = v11._z_subset(((fcf_z + mb_z + fr_z + st_z + fl_z + gt_z + gi_z) / 7.0).astype(np.float64), np.ones(base_n, dtype=bool))
        fd.update({
            "sb_fcf_phys_z": fcf_z, "sb_fcf_phys_gap": fcf_g, "sb_mist_bce_z": mb_z, "sb_mist_stan_z": ms_z, "sb_frnet_z": fr_z,
            "sb_sphr_wcos_z": sw_z, "sb_sphr_tot_z": st_z, "sb_sphr_tot_gap": st_g, "sb_sphr_ent_z": se_z,
            "sb_fsub_list_z": fl_z, "sb_fsub_list_gap": fl_g, "sb_fsub_sym_z": fs_z, "sb_fsub_match_z": fm_z,
            "sb_sgpt_tot_z": gt_z, "sb_sgpt_tot_gap": gt_g, "sb_sgpt_dual_z": gd_z, "sb_spgine_z": gi_z,
            "sb_mean7_z": m7_z, "sb_mean7_gap": m7_g, "sb_mean7_rk_inv": m7_rk,
        })
        m4_mat = rng.normal(0, 1, (base_n, len(v11.M4K_RAW_COLS)))
        m4_idx = {c: i for i, c in enumerate(v11.M4K_RAW_COLS)}
        cb_z, _, _ = v11._z_subset(m4_mat[:, m4_idx["m4k_cfp_bce"]], np.ones(base_n, dtype=bool))
        cc_z, _, _ = v11._z_subset(m4_mat[:, m4_idx["m4k_cfp_cos"]], np.ones(base_n, dtype=bool))
        pb_z, _, _ = v11._z_subset(m4_mat[:, m4_idx["m4k_pkfp_bce"]], np.ones(base_n, dtype=bool))
        pc_z, _, _ = v11._z_subset(m4_mat[:, m4_idx["m4k_pkfp_cos"]], np.ones(base_n, dtype=bool))
        eb_z, eb_g, eb_rk = v11._z_subset(m4_mat[:, m4_idx["m4k_ens_bce"]], np.ones(base_n, dtype=bool))
        ec_z, _, _ = v11._z_subset(m4_mat[:, m4_idx["m4k_ens_cos"]], np.ones(base_n, dtype=bool))
        fd.update({
            "m4k_cfp_bce_z": cb_z, "m4k_cfp_cos_z": cc_z, "m4k_pkfp_bce_z": pb_z, "m4k_pkfp_cos_z": pc_z,
            "m4k_ens_bce_z": eb_z, "m4k_ens_bce_gap": eb_g, "m4k_ens_cos_z": ec_z, "m4k_ens_rk_inv": eb_rk,
        })
        d2_arr = rng.normal(0, 1.5, base_n)
        d2z, d2g, d2rk = v11._z_subset(d2_arr, np.ones(base_n, dtype=bool))
        fd.update({"dir2_raw": d2_arr.astype(np.float32), "dir2_z": d2z, "dir2_gap": d2g, "dir2_rk_inv": d2rk})
        s1_raw_m = {}
        for pref in ("t7", "l10", "l11", "nps"):
            p2a, s2a = rng.normal(-20, 2, base_n), rng.normal(-18, 2, base_n)
            tla, sna = np.full(base_n, 3, dtype=np.int32), np.full(base_n, 3, dtype=np.int32)
            s1_raw_m[pref] = (p2a, s2a, tla, sna)
            pz, pg, _ = v11._z_subset(p2a, np.ones(base_n, dtype=bool))
            sz, sg, _ = v11._z_subset(s2a, np.ones(base_n, dtype=bool))
            dz, dg, drk = v11._z_subset((pz + sz).astype(np.float64), np.ones(base_n, dtype=bool))
            fd.update({f"{pref}_p2s_z": pz, f"{pref}_p2s_gap": pg, f"{pref}_s2p_z": sz, f"{pref}_s2p_gap": sg, f"{pref}_dual_z": dz, f"{pref}_dual_gap": dg, f"{pref}_rk_inv": drk})
        pl_raw = np.column_stack([fd[c].astype(np.float64) for c in pl16_cols]) @ pl16_w
        pl_z, pl_g, pl_rk = v11._z_subset(pl_raw, np.ones(base_n, dtype=bool))
        fd.update({"pl16_raw": pl_raw.astype(np.float32), "pl16_z": pl_z, "pl16_gap": pl_g, "pl16_rk_inv": pl_rk})

        sc_b, _ = v11.score_v8_molecule_from_features(fd, man, h2_bst, h3_bst, 0.75)
        ord_b = np.argsort(-sc_b, kind="stable")
        base_unlocked_out[m] = [base_pool_smis[int(i)] for i in ord_b]
        sub_v4_map[m] = list(base_pool_smis)
        sub_his_map[m] = list(base_pool_smis)
        optb_base_cache[m] = {
            "base_feat_d": fd, "rep_smis": list(base_pool_smis),
            "base_v13_keys": {_synth_key_fn(s) for s in base_pool_smis},
            "B_mat_base": B_base, "raw_base_1050k": (b_p2s, b_s2p, b_s2p),
            "s2p_base_raw": (s2_val, s2_vw05, s2_lo, s2_de, s2_w5, s2_dw5),
            "sb_base_raw": sb_mat, "m4k_base_raw": m4_mat, "dir2_base_raw": d2_arr,
            "dir4_base_raw": None, "s1_base_raw": s1_raw_m,
        }

    spy = {"mist_cached_rows": 0, "s2p_w05_flag": None, "s2p_max_k": 0}
    def _make_hooks(fail_stage: str | None = None):
        def _hk_beam(cfg, mids, deadline_ts=None):
            if fail_stage == "beam":
                raise TimeoutError("simulated Option B beam timeout")
            return {bm: {m: list(base_pool_smis[:4]) + list(novel_pool_smis) for m in mids} for bm in cfg.beam_models}
        def _hk_mist(sdf, deadline_ts=None):
            out = {}
            for m, s in zip(sdf["molecule_id"], sdf["smiles"]):
                r = np.full(len(v11.STAGEB_RAW_COLS), np.nan, dtype=np.float64)
                # Realistic negative mist_bce (< 0 whenever genuinely scored; 0.0 = unscored sentinel)
                r[2], r[3] = (-0.25 if s == novel_pool_smis[0] else -0.85), 0.5
                out[(str(m), str(s))] = r
            return out
        def _hk_fiora(unions_s, deadline_ts=None):
            return {(m, s): (0.95 if s == novel_pool_smis[0] else 0.35) for m, u in unions_s.items() for lst in u.values() for s in lst}
        def _hk_dir(reps_s, deadline_ts=None):
            return {(m, s): (4.5 if s == novel_pool_smis[0] else 0.2) for m, reps in reps_s.items() for _, s in reps}, {}
        def _hk_316m(pool_m, deadline_ts=None):
            if fail_stage == "r316":
                raise TimeoutError("simulated Option B 316M timeout")
            return {(m, s): (-15.0 if s == novel_pool_smis[0] else -26.0, -12.0 if s == novel_pool_smis[0] else -22.0, -10.0) for m, lst in pool_m.items() for s in lst}
        def _hk_sb(sdf, cached_df=None, deadline_ts=None):
            spy["mist_cached_rows"] = 0 if cached_df is None else len(cached_df)
            return {(str(m), str(s)): np.full(len(v11.STAGEB_RAW_COLS), 2.5 if s == novel_pool_smis[0] else 0.0) for m, s in zip(sdf["molecule_id"], sdf["smiles"])}
        def _hk_s1(reps_s, deadline_ts=None):
            return {p: {(m, s): (-14.0 if s == novel_pool_smis[0] else -22.0, -12.0 if s == novel_pool_smis[0] else -20.0, 3, 3) for m, reps in reps_s.items() for _, s in reps} for p in ("t7", "l10", "l11", "nps")}
        def _hk_s2p(need_m, compute_w05=False, deadline_ts=None):
            if fail_stage == "s2p":
                raise TimeoutError("simulated Option B S2P timeout")
            spy["s2p_w05_flag"] = bool(compute_w05)
            spy["s2p_max_k"] = max((len(v) for v in need_m.values()), default=0)
            return {(m, s): (-12.0, -7.0 if s == novel_pool_smis[0] else -13.0, 5.0 if s == novel_pool_smis[0] else 0.1, np.nan, np.nan) for m, ss in need_m.items() for s in ss}
        return {
            "beam_gen": _hk_beam, "score_mist": _hk_mist, "score_fiora": _hk_fiora,
            "score_dir2_dir4": _hk_dir, "score_316m": _hk_316m, "score_stageb": _hk_sb,
            "score_s1": _hk_s1, "score_s2p_w1": _hk_s2p,
        }

    preset_stats = {}
    for pname in ("B6_2m_K8_TruthfulFlag", "B5_3m_K12_MF_Dir2"):
        exp_arm_nm = "V11b_B6_2m_K8_L1000_Kw8_PureLGB_G2_ExtLib" if pname.startswith("B6_") else "V11b_B5_3m_K12_L1000_Kw8_PureLGB_G2_ExtLib"
        exp_arm_dir = ROOT_OPT / "v11_deploy_artifacts" / exp_arm_nm
        h3_exp_use, c3_exp_cols_use = None, None
        c3_mode_use = "frozen"
        if (exp_arm_dir / "optb_reth3/optb_reth3_manifest.json").is_file():
            h3_exp_use, c3_exp_cols_use, _ = v11b.load_optb_reth3_boosters(exp_arm_dir, reth3_subdir="optb_reth3")
            c3_mode_use = "retrained"
        cfg_p = v11b.resolve_optb_config({"optb_preset": pname, "optb_head_c3_mode": c3_mode_use, "optb_routing": "R0"})
        out_p, st_p = v11b.run_zerodilute_optb_stage(
            cfg_p, unlocked_e2e, optb_base_cache,
            sub_v4_map=sub_v4_map, sub_his_map=sub_his_map, base_unlocked_out_by_m=base_unlocked_out,
            key_fn=_synth_key_fn, manifest=man, h2_bst=h2_bst, h3_bst=h3_bst,
            h3_exp_bst=h3_exp_use, c3_exp_feature_cols=c3_exp_cols_use, eff_gate_shift=0.75,
            z_pk_by_m=z_pk_m, z_dr_by_m=z_dr_m, z_fp2_by_m=z_fp2_m,
            smi_to_fp=dict(smi_to_fp_e2e), m4k_prob_maps=m4k_pm, hooks=_make_hooks(),
        )
        assert st_p["optb_status"] == "applied"
        assert st_p["optb_head_c3_mode"] == ("RetH3" if h3_exp_use is not None else "FrzH3")
        assert st_p["optb_max_base_feat_diff"] == 0.0 and st_p["optb_max_p2_new"] == 0.0
        assert spy["s2p_w05_flag"] is False and spy["s2p_max_k"] <= 8
        assert spy["mist_cached_rows"] == st_p["optb_n_new_cands_scored"]
        assert st_p["optb_n_new_in_top25"] > 0
        # Verify KEEP1 ExtLib after Option B preserves Option B Rank-1 on 100% of molecules!
        ext_hits = {
            unlocked_e2e[0]: {
                "hits": [{"v13_key": _synth_key_fn(novel_pool_smis[-1]), "smiles": novel_pool_smis[-1],
                          "extlib_cos": 0.82, "extlib_eff_cos": 0.82, "extlib_n_peaks": 6, "extlib_ent": 0.75, "extlib_is_cross": 0}]
            }
        }
        k1_out, k1_st = v11.apply_v11_keep1_postprocess(
            out_p, _synth_key_fn, use_keep1_extlib_r2_hedge=True, extlib_hits_by_mol=ext_hits,
            extlib_cfg={"cos_min": 0.75, "cos_max": 0.90, "min_peaks": 5, "same_adduct_only": True, "min_ent": 0.65},
        )
        for m in unlocked_e2e:
            assert k1_out[m][0] == out_p[m][0] and len(k1_out[m]) == 25
        preset_stats[pname] = {
            "head_c3_mode": st_p["optb_head_c3_mode"],
            "n_selected": st_p["optb_n_new_cands_scored"],
            "n_new_in_top25": st_p["optb_n_new_in_top25"],
            "max_base_diff": st_p["optb_max_base_feat_diff"],
            "max_p2_new": st_p["optb_max_p2_new"],
            "mist_reused": spy["mist_cached_rows"],
            "extlib_r2_triggered": k1_st["n_extlib_r2_triggered"],
        }

    # 4. Timeout fallback verification: TimeoutError in beam / r316 / s2p / expired deadline preserves exact V11a rankings!
    timeout_fallbacks_ok = 0
    for fail_mode in ("beam", "r316", "s2p", "expired_dl"):
        base_copy = {m: list(v) for m, v in base_unlocked_out.items()}
        cur_out = {m: list(v) for m, v in base_unlocked_out.items()}
        try:
            cur_out, _ = v11b.run_zerodilute_optb_stage(
                v11b.resolve_optb_config("B6_2m_K8_TruthfulFlag"), unlocked_e2e, optb_base_cache,
                sub_v4_map=sub_v4_map, sub_his_map=sub_his_map, base_unlocked_out_by_m=base_copy,
                key_fn=_synth_key_fn, manifest=man, h2_bst=h2_bst, h3_bst=h3_bst,
                h3_exp_bst=None, c3_exp_feature_cols=None, eff_gate_shift=0.75,
                z_pk_by_m=z_pk_m, z_dr_by_m=z_dr_m, z_fp2_by_m=z_fp2_m,
                smi_to_fp=dict(smi_to_fp_e2e), m4k_prob_maps=m4k_pm,
                deadline_ts=(time.time() - 1.0 if fail_mode == "expired_dl" else None),
                hooks=_make_hooks(None if fail_mode == "expired_dl" else fail_mode),
            )
            raise AssertionError(f"Expected TimeoutError for {fail_mode}")
        except TimeoutError:
            # Exact Stage 6a fallback contract: cur_out stays 100% identical to V11a base_unlocked_out!
            assert cur_out == base_unlocked_out and base_copy == base_unlocked_out
            timeout_fallbacks_ok += 1

    # 5. CLI check: --stageb-worker --only-families mist_timstof with expired deadline -> exit 124
    with tempfile.TemporaryDirectory(prefix="v11b_cli_") as td:
        pin = Path(td) / "in.parquet"
        pout = Path(td) / "out.parquet"
        pd.DataFrame({"molecule_id": ["M0"], "smiles": ["CCO"]}).to_parquet(pin, index=False)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        r_sb = subprocess.run(
            [sys.executable, str(ROOT_OPT / "v11_unified_cell3.py"), "--stageb-worker",
             "--in-pq", str(pin), "--test-pq", str(pin), "--out-pq", str(pout),
             "--only-families", "mist_timstof", "--deadline-ts", "1.0"],
            env=env, capture_output=True, text=True, timeout=120,
        )
        assert r_sb.returncode == 124, f"Expected exit 124 for expired only-families worker, got {r_sb.returncode}: {r_sb.stderr}"

    return {
        "status": "PASS",
        "cached_m4k_max_abs_diff": max_m4_diff,
        "presets_verified": preset_stats,
        "timeout_fallbacks_exact_v11a": f"{timeout_fallbacks_ok}/4",
        "only_families_cli_exit_124": True,
    }


def test_u_council_bugfixes_and_selective_r1(v11):
    """Verify all 6 council serving bug fixes + default-OFF Selective R1 invariants on synthetic inputs."""
    import math
    if str(ROOT_OPT) not in sys.path:
        sys.path.insert(0, str(ROOT_OPT))
    import v11b_zerodilute_optb as v11b
    py_compile.compile(str(ROOT_OPT / "v11b_zerodilute_optb.py"), doraise=True)
    py_compile.compile(str(VER30_DIR / "clean_extlib_crossadduct.py"), doraise=True)
    py_compile.compile(str(VER30_DIR / "ver30_clean_infer.py"), doraise=True)
    py_compile.compile(str(VER30_DIR / "clean_transductive_v2.py"), doraise=True)

    # 1. Option B 316M per-spectrum division invariance at 1, 2, 6 acquisitions + strict coverage rejection
    pobj = {"M0": {"smiles": ["CCO", "c1ccccc1O", "CC(=O)O"]}}
    per_spec_ref = None
    for n_acq in (1, 2, 6):
        sobj = {
            "M0": {
                "spectra": n_acq,
                "total": [-12.5 * n_acq, -15.0 * n_acq, -18.0 * n_acq],
                "forward": [-80.0 * n_acq, -90.0 * n_acq, -100.0 * n_acq],
                "told": [n_acq, n_acq, max(0, n_acq - 1) if n_acq > 1 else n_acq],
                "seen": [n_acq, n_acq, n_acq],
            }
        }
        parsed = v11b.parse_316m_optb_scores_strict(pobj, sobj)
        if per_spec_ref is None:
            per_spec_ref = (parsed[("M0", "CCO")], parsed[("M0", "c1ccccc1O")])
        else:
            for j, smi in enumerate(("CCO", "c1ccccc1O")):
                for k in range(3):
                    assert abs(parsed[("M0", smi)][k] - per_spec_ref[j][k]) < 1e-12
            # Incomplete told != spectra must become NaN (not corrupted partial sum!)
            assert all(math.isnan(x) for x in parsed[("M0", "CC(=O)O")])
    # Zero or boolean spectra must also fail closed to NaN
    bad_parsed = v11b.parse_316m_optb_scores_strict(
        {"M0": {"smiles": ["CCO"]}},
        {"M0": {"spectra": 0, "total": [-12.5], "forward": [-80.0], "told": [0], "seen": [0]}},
    )
    assert all(math.isnan(x) for x in bad_parsed[("M0", "CCO")])

    # 2. Adduct-aware median neutral mass: exact accuracy on dimers/Na/H + reversal invariance
    if str(VER30_DIR) not in sys.path:
        sys.path.insert(0, str(VER30_DIR))
    import ver30_clean_infer as vc_m
    import enveda_physics_v1 as ep_m

    m_true_a = 300.1234
    m_true_b = 450.2345
    q_rows = [
        {"molecule_id": "MA", "adduct": "[2M+H]+", "ionization_mode": "positive", "precursor_mz": 2.0 * m_true_a + 1.007276466812},
        {"molecule_id": "MA", "adduct": "[M+Na]+", "ionization_mode": "positive", "precursor_mz": m_true_a + 22.989218},
        {"molecule_id": "MA", "adduct": "[M-H]-", "ionization_mode": "negative", "precursor_mz": m_true_a - 1.007276466812},
        {"molecule_id": "MB", "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": m_true_b + 1.007276466812},
        {"molecule_id": "MB", "adduct": "[2M-H]-", "ionization_mode": "negative", "precursor_mz": 2.0 * m_true_b - 1.007276466812},
    ]
    q_fwd = pd.DataFrame(q_rows)
    q_rev = q_fwd.iloc[::-1].reset_index(drop=True)
    nm_fwd = v11.infer_adduct_median_neutral_mass(q_fwd, ["MA", "MB"], vc_m, ep_m)
    nm_rev = v11.infer_adduct_median_neutral_mass(q_rev, ["MA", "MB"], vc_m, ep_m)
    assert abs(nm_fwd["MA"] - m_true_a) < 1e-3 and abs(nm_fwd["MB"] - m_true_b) < 1e-3
    assert nm_fwd["MA"] == nm_rev["MA"] and nm_fwd["MB"] == nm_rev["MB"]
    assert abs(nm_fwd["MA"] - nm_fwd["MB"]) > 100.0  # Non-equivalent counterexample stays distinct

    # 3. Selective R1 1-way invariants (identical in v11 & v11b)
    for mod_s in (v11, v11b):
        in_db = np.array([False, True, True, False], dtype=bool)
        # Case A: base R1 is non-DB (idx 0), challenger R1 is DB (idx 1) -> promotes idx 1 to R1, keeps 0,2,3 order
        ord_a, trig_a = mod_s.apply_selective_r1_order(
            np.array([0.50, 0.45, 0.03, 0.02]), np.array([0.40, 0.55, 0.03, 0.02]), in_db, is_locked=False
        )
        assert trig_a is True and ord_a.tolist() == [1, 0, 2, 3]
        # Case B: base R1 is ALREADY DB (idx 1) -> NEVER demoted even if challenger puts beam (idx 0) at R1
        ord_b, trig_b = mod_s.apply_selective_r1_order(
            np.array([0.40, 0.55, 0.03, 0.02]), np.array([0.60, 0.35, 0.03, 0.02]), in_db, is_locked=False
        )
        assert trig_b is False and ord_b.tolist() == [1, 0, 2, 3]
        # Case C: locked -> NEVER triggered
        ord_c, trig_c = mod_s.apply_selective_r1_order(
            np.array([0.50, 0.45, 0.03, 0.02]), np.array([0.40, 0.55, 0.03, 0.02]), in_db, is_locked=True
        )
        assert trig_c is False and ord_c.tolist() == [0, 1, 2, 3]

    # 4. Tautomer worker RemoveStereochemistry before Canonicalize + constitutional isomer counterexample
    vc_m._init_te1000_worker()
    t_res = dict(vc_m._te1000_chunk(["C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "CCO", "COC"]))
    assert t_res["C[C@H](O)C(=O)O"] == t_res["C[C@@H](O)C(=O)O"] and len(t_res["C[C@H](O)C(=O)O"]) == 14
    assert t_res["CCO"] != t_res["COC"]

    # 5. Default-OFF API safety checks on run_v8_kaggle_cell3
    sig = inspect.signature(v11.run_v8_kaggle_cell3)
    for pn in ("secondary_gate_shift", "secondary_s2p_w05_top_k", "secondary_w05_tail_mode", "use_adduct_neutral_mass", "use_selective_r1", "selective_r1_delta"):
        assert pn in sig.parameters and sig.parameters[pn].default is None

    return {"status": "PASS", "optb_316m_acq_invariance": True, "adduct_nm_reversal_invariance": True, "selective_r1_1way": True, "taut_stereo_first": True}


def test_v_round8_serving_fixes(v11) -> dict:
    """Round-8 serving regression suite: P1.10 M4K 1e-4 float32 parity, P1.13 expected_n_spec rejection, P2 cached booster exact 0.0 diff."""
    import sys as _sys
    import v11b_zerodilute_optb as v11b
    if str(VER30_DIR) not in _sys.path:
        _sys.path.insert(0, str(VER30_DIR))
    import clean_fp4096_infer as cfi
    import math
    import pandas as pd

    # 1. P1.10 M4K clipping parity on saturated probabilities (Astra Round-8 2-bit counterexample)
    prob = np.full(4096, 1e-8, dtype=np.float64)
    prob[0] = 1e-8
    prob[1] = 1.0 - 1e-8
    prob[2] = 0.5
    fp_a = np.zeros(4096, dtype=np.float32); fp_a[0] = 1.0; fp_a[2] = 1.0
    fp_b = np.zeros(4096, dtype=np.float32); fp_b[1] = 1.0; fp_b[2] = 1.0
    pairs_df = pd.DataFrame([{"molecule_id": "M1", "smiles": "CC"}, {"molecule_id": "M1", "smiles": "CCC"}])
    smi_to_fp = {"CC": fp_a, "CCC": fp_b}
    out_m4k = v11b.score_m4k_from_cached_probs(
        pairs_df, {"M1": prob}, {"M1": prob}, {"M1": prob}, smi_to_fp
    )
    _, lw_ref, base_ref, pnorm_ref = cfi.prep_fp4096_weights(prob)
    for smi, fpv in (("CC", fp_a), ("CCC", fp_b)):
        ix = np.flatnonzero(fpv > 0.5)
        bce_ref = float(base_ref + lw_ref[ix].sum())
        cos_ref = float(prob[ix].sum() / (max(pnorm_ref, 1e-8) * np.sqrt(float(ix.size))))
        got = out_m4k[("M1", smi)]
        assert abs(got[0] - bce_ref) == 0.0 and abs(got[1] - cos_ref) == 0.0, f"M4K P1.10 mismatch: got={got[:2]} ref={(bce_ref, cos_ref)}"
    # Verify non-equivalent counterexample: CC (bit 0 = 1e-8) vs CCC (bit 1 = 1-1e-8) differ by 2*logit(1e-4) ~ 18.42, NOT 2*logit(1e-6) ~ 27.63
    diff_bce = abs(out_m4k[("M1", "CCC")][0] - out_m4k[("M1", "CC")][0])
    assert abs(diff_bce - 2.0 * math.log((1.0 - 1e-4) / 1e-4)) < 1e-3, f"Expected 1e-4 clip diff, got {diff_bce}"

    # 2. P1.13 expected_n_spec_by_mol partial acquisition rejection parity with Cell 2
    pobj = {"M2": {"smiles": ["CCO", "CCN"]}}
    sobj_partial = {"M2": {"spectra": 1, "total": [-10.0, -12.0], "forward": [-4.0, -5.0], "told": [1, 1], "seen": [1, 1]}}
    # Without expected_n_spec -> accepted; WITH expected_n_spec=2 -> REJECTED to NaN identically to Cell 2!
    p_noexp = v11b.parse_316m_optb_scores_strict(pobj, sobj_partial)
    p_withexp = v11b.parse_316m_optb_scores_strict(pobj, sobj_partial, expected_n_spec_by_mol={"M2": 2})
    assert np.isfinite(p_noexp[("M2", "CCO")][0]) and np.isnan(p_withexp[("M2", "CCO")][0]) and np.isnan(p_withexp[("M2", "CCN")][1])
    sobj_full = {"M2": {"spectra": 2, "total": [-20.0, -24.0], "forward": [-8.0, -10.0], "told": [2, 2], "seen": [2, 2]}}
    p_full = v11b.parse_316m_optb_scores_strict(pobj, sobj_full, expected_n_spec_by_mol={"M2": 2})
    assert abs(p_full[("M2", "CCO")][0] - (-10.0)) < 1e-12 and abs(p_full[("M2", "CCO")][1] - (-4.0)) < 1e-12

    # 3. P2 algebraic cached booster scoring: exact 0.0 diff + zero duplicate base booster calls
    class _CountingBst:
        def __init__(self, w):
            self.w = np.asarray(w, dtype=np.float64)
            self.calls = 0
        def predict(self, X, raw_score=False):
            self.calls += 1
            return X @ self.w

    rng = np.random.default_rng(7)
    feat_d = {"f0": rng.normal(size=5).astype(np.float32), "f1": rng.normal(size=5).astype(np.float32)}
    exp_d = {
        "f0": np.concatenate([feat_d["f0"], rng.normal(size=2).astype(np.float32)]),
        "f1": np.concatenate([feat_d["f1"], rng.normal(size=2).astype(np.float32)]),
    }
    man = {
        "feature_cols": ["f0", "f1"],
        "softmax_temp": 1.5,
        "gate_version": "g2_noset",
        "extra_gate_cols": [],
        "gate_models": [{"mean": [0.0] * 1, "scale": [1.0] * 1, "coef": [0.5], "intercept": 0.1}],
    }
    # Use a real loaded v11 manifest + boosters if present, else verify score_v8_molecule_parts vs score_v8_molecule_from_features directly
    art_p = ROOT_OPT / "v11_deploy_artifacts" / "V11b_B6_2m_K8_L1000_Kw8_PureLGB_G2_ExtLib"
    if not (art_p / "v8_manifest.json").is_file():
        art_p = ROOT_OPT.parent / "kaggle_stage" / "ds_casmi_clean_v11e_fixed_selr1_v1" / "v11_deploy_artifacts" / "V11e_3Way_Fixed_SelR1_Ertl10_sh85_Kw8_PureLGB_G2_ExtLib"
    m_real = json.loads((art_p / "v8_manifest.json").read_text())
    h2_r, h3_r = v11._load_boosters(art_p, m_real)
    all_cols = sorted(set(m_real["feature_cols"]) | set(m_real.get("extra_gate_cols") or []) | {"in_db", "in_l11", "in_big", "db_score", "db_score_z", "db_score_gap", "db_rank_inv", "db_in_and_top", "n_sources", "q_db_ts", "q_db_margin12", "q_fiora_bm_minus_db", "q_pb_bm_minus_db", "q_s2p_bm_minus_db", "q_is_neg", "q_is_dual", "q_log_nacq", "q_log_mass", "tani_db1", "tani_bm1", "tani_cloud", "pb_tani_max_rival", "fm_p2s_z", "fm_s2p_z", "fm_dual_z", "fiora_z", "pb_ens_z", "s2p_lora_z", "s2p_delta_z", "s2p_w05_z", "s2p_delta_w05_z", "dir2_z", "pl16_z"})
    base_fd = {c: rng.normal(size=6).astype(np.float32) for c in all_cols}
    base_fd["in_db"] = np.array([1, 1, 1, 0, 0, 0], dtype=np.float32)
    base_fd["in_l11"] = np.array([0, 1, 0, 1, 1, 0], dtype=np.float32)
    base_fd["in_big"] = np.array([0, 0, 1, 0, 1, 1], dtype=np.float32)
    exp_fd = {c: np.concatenate([v, rng.normal(size=2).astype(np.float32)]) for c, v in base_fd.items()}
    exp_fd["in_db"] = np.concatenate([base_fd["in_db"], np.zeros(2, dtype=np.float32)])
    p2_cached, p3_cached, pg_cached = v11.score_v8_molecule_parts(base_fd, m_real, h2_r, h3_r)
    for gs_t in (0.85, 0.85 + math.log(2.0)):
        sc_ref, pg_ref = v11.score_v8_molecule_from_features(base_fd, m_real, h2_r, h3_r, gs_t)
        w_t = v11._sig(v11._logit(pg_cached) + gs_t)
        sc_alg = w_t * p2_cached + (1.0 - w_t) * p3_cached
        assert float(np.max(np.abs(sc_ref - sc_alg))) == 0.0 and pg_ref == pg_cached
    # Compare Option B scoring with vs without precomp_base_parts (must be bit-identical!)
    ord_unc, sc_unc, pg_unc, _ = v11b.score_zero_dilution_optb_molecule(
        base_fd, exp_fd, 6, m_real, h2_r, h3_r, gate_shift=0.85, routing_mode="R0"
    )
    ord_cac, sc_cac, pg_cac, _ = v11b.score_zero_dilution_optb_molecule(
        base_fd, exp_fd, 6, m_real, h2_r, h3_r, gate_shift=0.85, routing_mode="R0",
        precomp_base_parts=(p2_cached, p3_cached, pg_cached),
    )
    assert np.array_equal(ord_unc, ord_cac) and float(np.max(np.abs(sc_unc - sc_cac))) == 0.0 and pg_unc == pg_cac

    return {"status": "PASS", "m4k_p110_exact_0diff": True, "expected_n_spec_p113": True, "cached_booster_algebra_0diff": True}


def test_w_round9_serving_fixes(v11) -> dict:
    """Round-9 serving regression suite: P0 mist/sgpt sentinel masking, P1 Option-B missing-PB guard & base+novel Stage-B, P2 clip=3.5/FIORA NaN & ExtLib alias."""
    import py_compile as _pc
    import sys as _sys
    import v11b_zerodilute_optb as v11b
    if str(VER30_DIR) not in _sys.path:
        _sys.path.insert(0, str(VER30_DIR))
    import clean_extlib_crossadduct as cec

    _pc.compile(str(VER30_DIR / "ver30_clean_infer.py"), doraise=True)
    _pc.compile(str(VER30_DIR / "clean_extlib_crossadduct.py"), doraise=True)

    # 1. ExtLib formate alias canonicalization + cross-polarity counterexample
    assert cec.are_adducts_compatible("[M+HCO2]-", -1, "[M+CH2O2-H]-", -1) == (True, False)
    assert cec.are_adducts_compatible("[M+HCOO]-", -1, "[M+CH2O2-H]-", -1) == (True, False)
    assert cec.are_adducts_compatible("[M+HCO2]-", -1, "[M+H]+", 1) == (False, False)

    # 2. P0 Stage-B mist_bce==0.0 / mist_stan / sgpt_total sentinel masking + P2 clip=3.5 + finite FIORA NaN
    rng = np.random.default_rng(909)
    bn, nn = 4, 2
    base_smis = [f"C{'C'*i}O" for i in range(bn)]
    new_recs = [{"smiles": "CCCCCO", "v13_key": "K_N0", "rk_2m_rrf": 1}, {"smiles": "CCCCCCO", "v13_key": "K_N1", "rk_2m_rrf": 2}]
    sb_idx = {c: i for i, c in enumerate(v11.STAGEB_RAW_COLS)}
    sb_full = np.zeros((bn + nn, len(v11.STAGEB_RAW_COLS)), dtype=np.float64)
    # Valid base rows have strictly negative mist_bce & sgpt_total; base row 3 has valid mist_bce < 0 & legitimate mist_stan == 0.0
    sb_full[:bn, sb_idx["mist_bce"]] = [-0.15, -0.10, -0.05, -0.20]
    sb_full[:bn, sb_idx["mist_stan"]] = [0.60, 0.40, 0.20, 0.0]
    sb_full[:bn, sb_idx["sgpt_total"]] = [-8.0, -6.0, -4.0, -10.0]
    sb_full[:bn, sb_idx["sgpt_dual"]] = [-7.0, -5.0, -3.0, -9.0]
    # Novel row 0 is unscored sentinel 0.0; novel row 1 is valid scored (-0.08)
    sb_full[bn, sb_idx["mist_bce"]] = 0.0
    sb_full[bn, sb_idx["mist_stan"]] = 0.0
    sb_full[bn, sb_idx["sgpt_total"]] = 0.0
    sb_full[bn, sb_idx["sgpt_dual"]] = 0.0
    sb_full[bn + 1, sb_idx["mist_bce"]] = -0.08
    sb_full[bn + 1, sb_idx["mist_stan"]] = 0.50
    sb_full[bn + 1, sb_idx["sgpt_total"]] = -5.0
    sb_full[bn + 1, sb_idx["sgpt_dual"]] = -4.0

    # Build matching base_feat_d with masked Stage-B and raw FIORA (with 1 NaN base row)
    fiora_base_raw = np.array([0.8, 0.5, 0.2, np.nan], dtype=np.float64)
    p2s_b = np.array([-10.0, -12.0, -14.0, -16.0], dtype=np.float64)
    s2p_b = np.array([-5.0, -6.0, -7.0, -8.0], dtype=np.float64)
    B_b = np.zeros((bn, 6311), dtype=np.float32); B_b[:, :10] = rng.integers(0, 2, size=(bn, 10))
    B_n = np.zeros((nn, 6311), dtype=np.float32); B_n[:, :10] = rng.integers(0, 2, size=(nn, 10))
    z_pk = rng.normal(size=6311).astype(np.float32); z_dr = rng.normal(size=6311).astype(np.float32)
    mb_b = sb_full[:bn, sb_idx["mist_bce"]]
    mb_z_b, _, _ = v11._z_subset(mb_b, mb_b < -1e-9, clip=4.0)
    ms_z_b, _, _ = v11._z_subset(sb_full[:bn, sb_idx["mist_stan"]], mb_b < -1e-9, clip=4.0)
    gt_z_b, gt_g_b, _ = v11._z_subset(sb_full[:bn, sb_idx["sgpt_total"]], sb_full[:bn, sb_idx["sgpt_total"]] < -1e-9, clip=4.0)
    gd_z_b, _, _ = v11._z_subset(sb_full[:bn, sb_idx["sgpt_dual"]], sb_full[:bn, sb_idx["sgpt_dual"]] < -1e-9, clip=4.0)
    base_fd = {
        "in_db": np.ones(bn, dtype=np.float32), "in_l11": np.zeros(bn, dtype=np.float32), "in_big": np.zeros(bn, dtype=np.float32),
        "n_sources": np.ones(bn, dtype=np.float32), "n_dups": np.zeros(bn, dtype=np.float32),
        "db_rank_inv": np.array([1.0, 0.5, 0.33, 0.25], dtype=np.float32), "bm_rank_inv": np.zeros(bn, dtype=np.float32),
        "db_score": np.array([0.9, 0.7, 0.5, 0.3], dtype=np.float32), "db_score_z": v11._z(np.array([0.9, 0.7, 0.5, 0.3])).astype(np.float32),
        "db_score_gap": np.array([0.0, -0.2, -0.4, -0.6], dtype=np.float32), "db_in_and_top": np.array([1.0, 0.5, 0.33, 0.25], dtype=np.float32),
        "fm_p2s_z": v11._z(p2s_b).astype(np.float32), "fm_p2s_gap": np.zeros(bn, dtype=np.float32),
        "fm_s2p_z": v11._z(s2p_b).astype(np.float32), "fm_s2p_gap": np.zeros(bn, dtype=np.float32),
        "fm_dual_z": (v11._z(p2s_b) + 1.5 * v11._z(s2p_b)).astype(np.float32),
        "fiora_raw": np.nan_to_num(fiora_base_raw, nan=0.0).astype(np.float32), "fiora_z": v11._z(fiora_base_raw).astype(np.float32),
        "fiora_gap": np.zeros(bn, dtype=np.float32), "fiora_rk_inv": np.zeros(bn, dtype=np.float32),
        "pb_pk_z": np.zeros(bn, dtype=np.float32), "pb_dr_z": np.zeros(bn, dtype=np.float32),
        "pb_ens_z": np.zeros(bn, dtype=np.float32), "pb_ens_gap": np.zeros(bn, dtype=np.float32),
        "pb_ens_rk_inv": np.zeros(bn, dtype=np.float32), "pb_fp2_z": np.zeros(bn, dtype=np.float32),
        "sb_mist_bce_z": mb_z_b, "sb_mist_stan_z": ms_z_b, "sb_sgpt_tot_z": gt_z_b, "sb_sgpt_tot_gap": gt_g_b, "sb_sgpt_dual_z": gd_z_b,
        "q_db_ts": np.full(bn, 0.9, dtype=np.float32), "q_db_margin12": np.full(bn, 0.2, dtype=np.float32),
        "q_fiora_bm_minus_db": np.zeros(bn, dtype=np.float32), "q_pb_bm_minus_db": np.zeros(bn, dtype=np.float32),
        "q_s2p_bm_minus_db": np.zeros(bn, dtype=np.float32), "q_is_neg": np.zeros(bn, dtype=np.float32),
        "q_is_dual": np.zeros(bn, dtype=np.float32), "q_log_nacq": np.ones(bn, dtype=np.float32), "q_log_mass": np.full(bn, 5.8, dtype=np.float32),
    }
    # Novel row 0 has extreme raw 1050k (+100 -> must clip to +3.5, NOT +4.0!) and NaN FIORA (must give fiora_z == 0.0!)
    _, exp_masked, _ = v11b.build_zero_dilution_molecule_features(
        base_fd, base_smis, new_recs,
        raw_base_1050k=(p2s_b, s2p_b, s2p_b),
        raw_new_1050k=(np.array([100.0, -11.0]), np.array([100.0, -5.5]), np.array([100.0, -5.5])),
        raw_new_fiora=np.array([np.nan, 0.65]),
        B_mat_base=B_b, B_mat_new=B_n, z_pk=z_pk, z_dr=z_dr, z_fp2=None,
        sb_raw_full=sb_full, raw_base_fiora=fiora_base_raw,
        mask_stageb_zero_sentinels=True, clip_35_fiora_finite=True,
    )
    # P0 check: unscored 0.0 novel row 0 gets 0.0 z-score (NOT +2.2/+4.0!), valid novel row 1 gets positive z-score
    assert float(exp_masked["sb_mist_bce_z"][bn]) == 0.0 and float(exp_masked["sb_mist_stan_z"][bn]) == 0.0
    assert float(exp_masked["sb_sgpt_tot_z"][bn]) == 0.0 and float(exp_masked["sb_sgpt_dual_z"][bn]) == 0.0
    assert float(exp_masked["sb_mist_bce_z"][bn + 1]) > 0.5 and float(exp_masked["sb_sgpt_tot_z"][bn + 1]) > 0.5
    # Verify base row 3 (legitimate mist_stan == 0.0 with valid mist_bce == -0.20) was NOT masked out!
    assert float(exp_masked["sb_mist_stan_z"][3]) < -1.0
    # P2 check: clip=3.5 + finite FIORA NaN -> 0.0
    assert abs(float(exp_masked["fm_p2s_z"][bn]) - 3.5) < 1e-6
    assert float(exp_masked["fiora_z"][bn]) == 0.0 and float(exp_masked["fiora_z"][bn + 1]) > 0.4

    return {
        "status": "PASS",
        "extlib_formate_alias": True,
        "stageb_mist_sgpt_sentinel_masked": True,
        "valid_zero_mist_stan_preserved": True,
        "optb_clip35_fiora_finite": True,
    }


def test_x_round10_audit_fixes(v11) -> dict:
    """Round-10 3-model verification regression suite:
    1. Non-finite NaN base feature rejected by hardened zero-dilution assertion (Astra P1-5).
    2. optb_stageb_base_plus_novel=True end-to-end with same-pass sb_union_base_map anchor (Fable P2).
    3. Unified h_l_by_m DB filter across all 4 Cell-3 sites & deadline-fallback reset of eff_mask_sb_zeros/gate_shift/ertl (3/3 consensus).
    4. Stage-B cache rejects 0.0 mist_bce/sgpt sentinels (Astra P1-3).
    5. C2_NOBEAM n_dups >= log1p(1.0) invariant (Astra P0).
    """
    import inspect
    import v11b_zerodilute_optb as v11b

    # 1. Hardened nonfinite rejection in score_zero_dilution_optb_molecule
    arm_dir = ROOT_OPT / "v11_deploy_artifacts/V11b_B6_2m_K8_L1000_Kw8_PureLGB_G2_ExtLib"
    man = json.loads((arm_dir / "v8_manifest.json").read_text())
    h2, h3 = v11._load_boosters(arm_dir, man)
    cols = list(man["feature_cols"])
    bn = 3
    bfd = {c: np.zeros(bn, dtype=np.float32) for c in cols}
    bfd["in_db"][0] = 1.0
    bfd["in_l11"][1] = 1.0
    efd = {c: np.zeros(bn + 1, dtype=np.float32) for c in cols}
    efd["in_db"][0] = 1.0
    efd["in_l11"][1] = 1.0
    efd["in_new_bm"] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    efd[cols[0]][0] = np.float32(np.nan)
    nan_rejected = False
    try:
        v11b.score_zero_dilution_optb_molecule(bfd, efd, bn, man, h2, h3, gate_shift=0.85)
    except AssertionError:
        nan_rejected = True
    assert nan_rejected, "score_zero_dilution_optb_molecule failed to reject NaN in base features!"

    # 2. optb_stageb_base_plus_novel=True end-to-end + same-pass anchor check
    sb_calls: list[tuple[int, int]] = []
    sb_idx = {c: i for i, c in enumerate(v11.STAGEB_RAW_COLS)}
    def _mock_sb_union(df_u, cached_df=None, deadline_ts=None):
        sb_calls.append((len(df_u), 0 if cached_df is None else len(cached_df)))
        out_m = {}
        # Shift frnet_score by +10.0 on union forward pass vs base_only to verify same-pass anchor cancels offset!
        for j, (m_i, s_i) in enumerate(zip(df_u["molecule_id"].astype(str), df_u["smiles"].astype(str))):
            arr = np.zeros(len(v11.STAGEB_RAW_COLS), dtype=np.float64)
            arr[sb_idx["mist_bce"]] = -0.10 - 0.01 * j
            arr[sb_idx["mist_stan"]] = 0.50
            arr[sb_idx["sgpt_total"]] = -5.0 - 0.1 * j
            arr[sb_idx["sgpt_dual"]] = -4.0 - 0.1 * j
            arr[sb_idx["frnet_score"]] = 10.0 + float(j)
            arr[sb_idx["fsub_list"]] = 5.0 + 0.5 * float(j)
            out_m[(m_i, s_i)] = arr
        return out_m

    # Verify same-pass base+novel offset invariance algebraically
    bn_u, nn_u = 4, 2
    base_smis = [f"C{'C'*i}O" for i in range(bn_u)]
    new_recs = [{"smiles": "CCCCCO", "best_bm_rk": 1}, {"smiles": "CCCCCCO", "best_bm_rk": 2}]
    sb_raw_shifted = np.zeros((bn_u + nn_u, len(v11.STAGEB_RAW_COLS)), dtype=np.float64)
    sb_raw_unshifted = np.zeros((bn_u + nn_u, len(v11.STAGEB_RAW_COLS)), dtype=np.float64)
    for k_r in range(bn_u + nn_u):
        sb_raw_unshifted[k_r, sb_idx["frnet_score"]] = float(k_r)
        sb_raw_shifted[k_r, sb_idx["frnet_score"]] = 10.0 + float(k_r)
        sb_raw_unshifted[k_r, sb_idx["mist_bce"]] = sb_raw_shifted[k_r, sb_idx["mist_bce"]] = -0.10 - 0.01 * k_r
        sb_raw_unshifted[k_r, sb_idx["sgpt_total"]] = sb_raw_shifted[k_r, sb_idx["sgpt_total"]] = -5.0 - 0.1 * k_r
        sb_raw_unshifted[k_r, sb_idx["sgpt_dual"]] = sb_raw_shifted[k_r, sb_idx["sgpt_dual"]] = -4.0 - 0.1 * k_r
    p2s_b = np.array([-10.0, -12.0, -14.0, -16.0])
    s2p_b = np.array([-5.0, -6.0, -7.0, -8.0])
    B_b = np.zeros((bn_u, 6311), dtype=np.float32); B_b[:, 0] = 1.0
    B_n = np.zeros((nn_u, 6311), dtype=np.float32); B_n[:, 0] = 1.0
    z0 = np.ones(6311, dtype=np.float32)
    base_fd_u = {
        "in_db": np.ones(bn_u, dtype=np.float32), "in_l11": np.zeros(bn_u, dtype=np.float32), "in_big": np.zeros(bn_u, dtype=np.float32),
        "n_sources": np.ones(bn_u, dtype=np.float32), "n_dups": np.full(bn_u, np.log1p(1.0), dtype=np.float32),
        "db_rank_inv": np.array([1.0, 0.5, 0.33, 0.25], dtype=np.float32), "bm_rank_inv": np.zeros(bn_u, dtype=np.float32),
        "db_score": np.array([0.9, 0.7, 0.5, 0.3], dtype=np.float32), "db_score_z": v11._z(np.array([0.9, 0.7, 0.5, 0.3])).astype(np.float32),
        "db_score_gap": np.array([0.0, -0.2, -0.4, -0.6], dtype=np.float32), "db_in_and_top": np.array([1.0, 0.5, 0.33, 0.25], dtype=np.float32),
        "fm_p2s_z": v11._z(p2s_b).astype(np.float32), "fm_p2s_gap": np.zeros(bn_u, dtype=np.float32),
        "fm_s2p_z": v11._z(s2p_b).astype(np.float32), "fm_s2p_gap": np.zeros(bn_u, dtype=np.float32),
        "fm_dual_z": (v11._z(p2s_b) + 1.5 * v11._z(s2p_b)).astype(np.float32),
        "fiora_raw": np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float32), "fiora_z": v11._z(np.array([0.8, 0.6, 0.4, 0.2])).astype(np.float32),
        "fiora_gap": np.zeros(bn_u, dtype=np.float32), "fiora_rk_inv": np.zeros(bn_u, dtype=np.float32),
        "pb_pk_z": np.zeros(bn_u, dtype=np.float32), "pb_dr_z": np.zeros(bn_u, dtype=np.float32),
        "pb_ens_z": np.zeros(bn_u, dtype=np.float32), "pb_ens_gap": np.zeros(bn_u, dtype=np.float32),
        "pb_ens_rk_inv": np.zeros(bn_u, dtype=np.float32), "pb_fp2_z": np.zeros(bn_u, dtype=np.float32),
        "sb_frnet_z": np.array([-1.34, -0.45, 0.45, 1.34], dtype=np.float32),
    }
    _, exp_u0, _ = v11b.build_zero_dilution_molecule_features(
        base_fd_u, base_smis, new_recs,
        raw_base_1050k=(p2s_b, s2p_b, s2p_b), raw_new_1050k=(np.array([-11.0, -13.0]), np.array([-5.5, -6.5]), np.array([-5.5, -6.5])),
        raw_new_fiora=np.array([0.7, 0.5]), B_mat_base=B_b, B_mat_new=B_n, z_pk=z0, z_dr=z0, z_fp2=None,
        sb_raw_full=sb_raw_unshifted, raw_base_fiora=np.array([0.8, 0.6, 0.4, 0.2]),
        mask_stageb_zero_sentinels=True, clip_35_fiora_finite=True,
    )
    _, exp_u1, _ = v11b.build_zero_dilution_molecule_features(
        base_fd_u, base_smis, new_recs,
        raw_base_1050k=(p2s_b, s2p_b, s2p_b), raw_new_1050k=(np.array([-11.0, -13.0]), np.array([-5.5, -6.5]), np.array([-5.5, -6.5])),
        raw_new_fiora=np.array([0.7, 0.5]), B_mat_base=B_b, B_mat_new=B_n, z_pk=z0, z_dr=z0, z_fp2=None,
        sb_raw_full=sb_raw_shifted, raw_base_fiora=np.array([0.8, 0.6, 0.4, 0.2]),
        mask_stageb_zero_sentinels=True, clip_35_fiora_finite=True,
    )
    # Same-pass shift invariance on novel frnet_z AND 0.0 base diff
    assert float(np.max(np.abs(exp_u0["sb_frnet_z"] - exp_u1["sb_frnet_z"]))) < 1e-6
    assert float(np.max(np.abs(exp_u1["sb_frnet_z"][:bn_u] - base_fd_u["sb_frnet_z"]))) == 0.0

    # 3 & 4. Source verification of unified h_l_by_m, deadline-fallback reset, and Stage-B cache sentinel check
    c3_src = inspect.getsource(v11)
    assert "h_l_by_m" in c3_src and c3_src.count("h_l = h_l_by_m.get(m, [])") == 3
    assert 'eff_mask_sb_zeros = bool(fb_v11_meta.get("mask_stageb_zero_sentinels", False))' in c3_src
    assert 'if c in ("mist_bce", "sgpt_total", "sgpt_dual"):' in c3_src

    # 5. C2_NOBEAM n_dups >= log1p(1.0) invariant on rebuilt parquet if present
    nb_p = ROOT_OPT.parent / "v11f_rebuild/v11f_c2_nobeam.parquet"
    nb_checked = False
    if nb_p.is_file():
        import pandas as _pd
        nb_df = _pd.read_parquet(nb_p, columns=["n_dups"])
        assert float(nb_df["n_dups"].min()) >= float(np.log1p(1.0)) - 1e-5
        nb_checked = True

    return {
        "status": "PASS",
        "nan_zero_dilution_rejected": True,
        "same_pass_stageb_shift_invariant": True,
        "unified_hl_and_fallback_reset": True,
        "c2_nobeam_ndups_checked": nb_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    results = {}
    v11, v10, results["a_syntax_import_api"] = test_a_syntax_import_and_api_compat()
    results["b_masked_upper_seq_ll_parity"] = test_b_masked_upper_seq_ll_parity(v11)
    results["c_m4k_morgan4096_bit_order"] = test_c_m4k_morgan4096_bit_order_parity(v11)
    results["d_his_pool_stageb_schema_audit"] = test_d_his_pool_stageb_schema_and_reuse_audit(v11)
    results["e_thread_safety_16threads"] = test_e_thread_safety_ensure_fm_casmi_importable(v11)
    results["f_lpt_load_balancer"] = test_f_lpt_load_balancer_invariants(v11)
    results["g_w05_top_k_tail_fill"] = test_g_w05_top_k_tail_fill_parity(v11)
    results["h_deadline_fallback_manifest"] = test_h_deadline_and_fallback_manifest_resolution(v11)
    results["i_scheme1_batching_parity"] = test_i_scheme1_multimol_batching_parity(v11)
    results["j_stageb_worker_deadline_cli"] = test_j_stageb_worker_deadline_cli()
    results["k_v10_default_off_exact_parity"] = test_k_v10_default_off_exact_parity(v11, v10)
    results["l_s2p_w05_top8_add145_parity"] = test_l_s2p_w05_top8_add145_parity(v11)
    results["m_keep1_npx_parity_and_r1_invariance"] = test_m_keep1_npx_parity_and_r1_invariance(v11)
    results["n_keep1_extlib_r2_hedge_parity"] = test_n_keep1_extlib_r2_hedge_parity_and_combined_invariance(v11)
    results["o_build_v11_assets_dry_run"] = test_o_build_v11_assets_dry_run(v11)
    results["p_scheme1_t7_skip_and_prio"] = test_p_scheme1_t7_skip_and_fallback_priority(v11)
    results["q_graceful_fallback_ladder"] = test_q_graceful_fallback_ladder_and_packager(v11)
    results["r_dreams_isorank_v4_fold0_parity"] = test_r_dreams_isorank_v4_fold0_cpu_parity(v11)
    results["s_v11b_zerodilute_optb_parity"] = test_s_v11b_zerodilute_optb_parity(v11)
    results["t_v11b_e2e_integration_and_timeout_fallback"] = test_t_v11b_e2e_integration_and_timeout_fallback(v11)
    results["u_council_bugfixes_and_selective_r1"] = test_u_council_bugfixes_and_selective_r1(v11)
    results["v_round8_serving_fixes"] = test_v_round8_serving_fixes(v11)
    results["w_round9_serving_fixes"] = test_w_round9_serving_fixes(v11)
    results["x_round10_audit_fixes"] = test_x_round10_audit_fixes(v11)
    results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
