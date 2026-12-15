#!/usr/bin/env python3
"""Clean-Room v11b Zero-Dilution Option B Runtime Module (`v11b_zerodilute_optb.py`).

Implements exact Addendum 145d Zero-Dilution Option B (`B6_2m_K8_TruthfulFlag` and
`B5_3m_K12_MF_Dir2`) for Kaggle 2x T4 Cell-3 inference (strictly default-OFF in `v11_unified_cell3.py`):

  1. Multi-FM de novo beam generation across 2 GPUs (`2m`: `npspec + long10`, or `3m`: `+ t7`;
     `beams=64, group=4, --joint all --joint-order polar --write-only`, matching `kagglectl_add144_bench/main.py`).
  2. Strict novelty deduplication (keep ONLY structures whose `v13_key` is absent from base pool) + RRF +
     Stage-1 filter (`mf_fiora` / `mf_dir2` / `pb0ms`, top-K `K=8` or `K=12` per molecule, exact Add.145c formula).
  3. Symmetric scoring of the `K` new candidates with exact `1050k` `316M` (`r316_optB`), `4x Scheme-1`,
     `PB6311`, `FIORA-v2`, `DreaMS-IsoRank-v2` (+ optional `v4-NP`), `StageB`, `M4K`, and `S2P-v1-Long`
     (`w1_only` on top `min(8, K)` new candidates -> matches `37.98m` measured 2x T4 Option B benchmark!).
  4. **Base-anchored z-scoring** (`z_subset_base_anchored`): computes `(mu_base, sd_base, max_base, rank_vs_base)`
     STRICTLY over `is_new_bm == False` (original `V11a` base pool rows) so EVERY base row keeps
     `max_abs_diff == 0.0` (verified `<= 1e-6`) vs `V11a` across ALL features including `PL20`.
  5. **Zero-C2-dilution routing**: `Head-C2` and `G2_NoSet` Meta-Gate evaluate STRICTLY on base rows
     (`p2_new == 0.0` hard-asserted); new beam rows enter ONLY `Head-C3` (`RetH3` or `FrzH3`) under
     `R0` / `R1_035` / `R1_025` / `R2_KEEP1` / `R3_HYB035`.

Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import v11_unified_cell3 as v11c  # noqa: E402

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class OptBConfig:
    name: str = "B6_2m_K8_TruthfulFlag"
    beam_models: tuple[str, ...] = ("nps", "l10")
    beams: int = 64
    group: int = 4
    stage1_filter: str = "mf_fiora"  # "mf_fiora" | "mf_fiora_norrf" | "mf_dir2" | "pb0ms"
    rk_cap: int = 8
    s2p_new_k: int = 8
    s2p_new_w1_only: bool = True
    s2p_new_w05_thresh_match: bool = False
    truthful_l11: bool = True
    routing_mode: str = "R0"  # "R0" | "R1_035" | "R1_025" | "R2_KEEP1" | "R3_HYB035"
    head_c3_mode: str = "RetH3"  # "RetH3" | "FrzH3"
    s2p_w05_top_k: int | None = 8
    peracq_models: tuple[str, ...] = ()
    peracq_beams: int = 32
    peracq_acquisitions: int = 6
    peracq_keep: int = 128
    peracq_stage0_pb_cap: int = 16


OPTB_PRESETS: dict[str, OptBConfig] = {
    "B6_2m_K8_TruthfulFlag": OptBConfig(
        name="B6_2m_K8_TruthfulFlag",
        beam_models=("nps", "l10"),
        stage1_filter="mf_fiora",
        rk_cap=8,
        s2p_new_k=8,
        s2p_new_w1_only=True,
        truthful_l11=True,
        routing_mode="R0",
        head_c3_mode="RetH3",
        s2p_w05_top_k=8,
    ),
    "V12_PerAcq_NL11_NoRRF_K8": OptBConfig(
        name="V12_PerAcq_NL11_NoRRF_K8",
        beam_models=("nps", "l10"),
        stage1_filter="mf_fiora_norrf",
        rk_cap=8,
        s2p_new_k=8,
        s2p_new_w1_only=True,
        truthful_l11=True,
        routing_mode="R0",
        head_c3_mode="RetH3",
        s2p_w05_top_k=8,
        peracq_models=("nps", "l11"),
        peracq_beams=32,
        peracq_acquisitions=6,
        peracq_keep=128,
        peracq_stage0_pb_cap=16,
    ),
    "B5_3m_K12_MF_Dir2": OptBConfig(
        name="B5_3m_K12_MF_Dir2",
        beam_models=("nps", "l10", "t7"),
        stage1_filter="mf_dir2",
        rk_cap=12,
        s2p_new_k=8,
        s2p_new_w1_only=True,
        truthful_l11=False,
        routing_mode="R0",
        head_c3_mode="RetH3",
        s2p_w05_top_k=8,
    ),
}


def _norm_head_c3_mode(val: str) -> str:
    s = str(val or "RetH3").strip().lower()
    if s in ("retrained", "reth3", "ret", "retrain"):
        return "RetH3"
    if s in ("frozen", "frzh3", "frz", "freeze"):
        return "FrzH3"
    raise ValueError(f"Unknown optb_head_c3_mode: {val}")


def resolve_optb_config(spec: str | Mapping[str, Any] | OptBConfig | None = None) -> OptBConfig:
    """Resolve OptBConfig from preset name, v11_meta dict, or OptBConfig instance."""
    if isinstance(spec, OptBConfig):
        return spec
    if isinstance(spec, str):
        assert spec in OPTB_PRESETS, f"Unknown Option B preset: {spec}"
        return OPTB_PRESETS[spec]
    if isinstance(spec, Mapping):
        preset = str(spec.get("optb_preset") or spec.get("name") or "B6_2m_K8_TruthfulFlag")
        base = OPTB_PRESETS.get(preset, OPTB_PRESETS["B6_2m_K8_TruthfulFlag"])
        raw_c3 = spec.get("optb_head_c3_mode", spec.get("head_c3_mode", base.head_c3_mode))
        raw_rt = spec.get("optb_routing", spec.get("routing_mode", base.routing_mode))
        raw_pa = spec.get("optb_peracq_models", spec.get("peracq_models", base.peracq_models))
        kw = {
            "name": str(spec.get("optb_preset", spec.get("name", base.name))),
            "beam_models": tuple(spec.get("optb_beam_models", spec.get("beam_models", base.beam_models))),
            "beams": int(spec.get("optb_beams", spec.get("beams", base.beams))),
            "group": int(spec.get("optb_group", spec.get("group", base.group))),
            "stage1_filter": str(spec.get("optb_stage1_filter", spec.get("stage1_filter", base.stage1_filter))),
            "rk_cap": int(spec.get("optb_rk_cap", spec.get("rk_cap", base.rk_cap))),
            "s2p_new_k": int(spec.get("optb_s2p_new_k", spec.get("s2p_new_k", base.s2p_new_k))),
            "s2p_new_w1_only": bool(spec.get("optb_s2p_new_w1_only", spec.get("s2p_new_w1_only", base.s2p_new_w1_only))),
            "s2p_new_w05_thresh_match": bool(
                spec.get("optb_s2p_new_w05_thresh_match", spec.get("s2p_new_w05_thresh_match", base.s2p_new_w05_thresh_match))
            ),
            "truthful_l11": bool(spec.get("optb_truthful_l11", spec.get("truthful_l11", base.truthful_l11))),
            "routing_mode": str(raw_rt),
            "head_c3_mode": _norm_head_c3_mode(str(raw_c3)),
            "s2p_w05_top_k": spec.get("s2p_w05_top_k", base.s2p_w05_top_k),
            "peracq_models": tuple(str(x) for x in (raw_pa or ())),
            "peracq_beams": int(spec.get("optb_peracq_beams", spec.get("peracq_beams", base.peracq_beams))),
            "peracq_acquisitions": int(
                spec.get("optb_peracq_acquisitions", spec.get("peracq_acquisitions", base.peracq_acquisitions))
            ),
            "peracq_keep": int(spec.get("optb_peracq_keep", spec.get("peracq_keep", base.peracq_keep))),
            "peracq_stage0_pb_cap": int(
                spec.get("optb_peracq_stage0_pb_cap", spec.get("peracq_stage0_pb_cap", base.peracq_stage0_pb_cap))
            ),
        }
        return OptBConfig(**kw)
    return OPTB_PRESETS["B6_2m_K8_TruthfulFlag"]


def resolve_optb_runtime_paths(
    cfg: OptBConfig,
    *,
    v8_dir: Path,
    r316_dir: Path,
    pm9_dir: Path,
    fm_src_dir: Path,
    code_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve all Option B checkpoints & scripts strictly from already-mounted Kaggle datasets (0 new weight uploads)."""
    ws_py = next(
        (
            p
            for p in (
                fm_src_dir.parent / "tools/write_structures.py",
                Path("/kaggle/tmp/fusion/pm9/runtime/tools/write_structures.py"),
                Path("/tmp/v8_fm_src/runtime/tools/write_structures.py"),
                Path("/tmp/v8_fm_src/tools/write_structures.py"),
            )
            if p.is_file()
        ),
        None,
    )
    assert ws_py is not None, f"Could not locate write_structures.py near fm_src_dir={fm_src_dir}"

    vocab_p = next(pm9_dir.rglob("vocabulary.json"), None)
    assert vocab_p is not None and vocab_p.is_file(), f"Missing vocabulary.json in {pm9_dir}"

    r316_ck = next((p for nm in ("ckpt.pt", "step-1050000.pt") for p in r316_dir.rglob(nm)), None)
    tchr_ck = next((p for nm in ("teacher.pt", "step-1200000.pt") for p in r316_dir.rglob(nm)), None)
    assert r316_ck is not None and tchr_ck is not None, f"Missing 316M/teacher ckpt in {r316_dir}: r316={r316_ck} tchr={tchr_ck}"

    def _find_v10_w(rel: str) -> Path:
        cands = [v8_dir / rel]
        if code_dir is not None:
            cands.append(code_dir / rel)
        for p in cands:
            if p.is_file():
                return p
        raise FileNotFoundError(f"Missing Option B beam checkpoint {rel} in {[str(c) for c in cands]}")

    def _resolve_bm_ckpt(bm: str) -> Path:
        if bm == "nps":
            return _find_v10_w("v10_scheme1_weights/npspec_2600k_fp32.pt")
        if bm == "l10":
            return _find_v10_w("v10_scheme1_weights/long10_3296k_fp32.pt")
        if bm == "t7":
            return tchr_ck
        if bm == "l11":
            l11_ck = next(pm9_dir.rglob("long11.pt"), None)
            assert l11_ck is not None and l11_ck.is_file(), f"Missing long11.pt in {pm9_dir}"
            return l11_ck
        raise ValueError(f"Unsupported Option B beam model: {bm}")

    beam_specs: list[tuple[str, Path]] = [(bm, _resolve_bm_ckpt(bm)) for bm in cfg.beam_models]
    peracq_specs: list[tuple[str, Path]] = [(bm, _resolve_bm_ckpt(bm)) for bm in cfg.peracq_models]

    return {
        "ws_py": ws_py,
        "vocab_p": vocab_p,
        "r316_ck": r316_ck,
        "tchr_ck": tchr_ck,
        "beam_specs": beam_specs,
        "peracq_specs": peracq_specs,
    }


def load_optb_reth3_boosters(
    art_dir: Path,
    *,
    reth3_subdir: str = "optb_reth3",
) -> tuple[list[tuple[str, Any]], list[str], dict[str, Any]]:
    """Load exported 4-fold Zero-Dilution Option B RetH3 LightGBM boosters + feature column list."""
    import lightgbm as lgb

    rdir = Path(art_dir) / reth3_subdir
    mp = rdir / "optb_reth3_manifest.json"
    assert mp.is_file(), f"Missing Option B RetH3 manifest: {mp}"
    rman = json.loads(mp.read_text(encoding="utf-8"))
    h3_exp: list[tuple[str, Any]] = []
    for fk in rman["folds"]:
        for sd in rman["seeds"]:
            for hd in rman["heads"]:
                p3 = rdir / f"head_c3_f{fk}_{hd}_s{sd}.txt"
                assert p3.is_file(), f"Missing Option B RetH3 booster: {p3}"
                h3_exp.append((str(hd), lgb.Booster(model_file=str(p3))))
    cols_h3 = list(rman["c3_exp_feature_cols"])
    assert len(h3_exp) > 0 and len(cols_h3) > 0
    return h3_exp, cols_h3, rman


def load_optb_ensemble_arm(
    arm_dir: Path,
    weight: float,
    *,
    reth3_subdir: str = "optb_reth3",
) -> dict[str, Any]:
    """Load an additional Option-B ensemble member arm (base manifest, H2/H3 boosters, RetH3 boosters)."""
    ad = Path(arm_dir)
    mp = ad / "v8_manifest.json"
    assert mp.is_file(), f"Missing ensemble arm manifest: {mp}"
    man = json.loads(mp.read_text(encoding="utf-8"))
    h2_b, h3_b = v11c._load_boosters(ad, man)
    h3_exp, c3_exp_cols, _ = load_optb_reth3_boosters(ad, reth3_subdir=reth3_subdir)
    pl_cols = list(man.get("pl16_cols") or []) if bool(man.get("use_pl16", False)) else []
    pl_w = np.asarray(man.get("pl16_weights") or [], dtype=np.float64) if pl_cols else None
    return {
        "arm_name": ad.name,
        "weight": float(weight),
        "manifest": man,
        "h2_bst": h2_b,
        "h3_bst": h3_b,
        "h3_exp_bst": h3_exp,
        "c3_exp_feature_cols": c3_exp_cols,
        "pl16_cols": pl_cols,
        "pl16_w": pl_w,
    }


def _recompute_pl_base_anchored(
    base_fd: Mapping[str, np.ndarray],
    exp_fd: Mapping[str, np.ndarray],
    base_n: int,
    pl_cols: Sequence[str] | None,
    pl_w: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return shallow copies of (base_fd, exp_fd) with base-anchored PL features recomputed for an ensemble member."""
    b_copy = dict(base_fd)
    e_copy = dict(exp_fd)
    if not pl_cols or pl_w is None or len(pl_w) != len(pl_cols):
        return b_copy, e_copy
    K = len(e_copy[pl_cols[0]])
    bm = np.zeros(K, dtype=bool)
    bm[:base_n] = True
    X_pl = np.column_stack([np.nan_to_num(np.asarray(e_copy[c], dtype=np.float64), nan=0.0) for c in pl_cols])
    pl_raw = X_pl @ np.asarray(pl_w, dtype=np.float64)
    pl_z, pl_gap, pl_rk = z_subset_base_anchored(pl_raw, np.ones(K, dtype=bool), bm, clip=4.0)
    pl_raw32 = pl_raw.astype(np.float32)
    for nm_c, vals_c in (
        ("pl16_raw", pl_raw32),
        ("pl16_z", pl_z),
        ("pl16_gap", pl_gap),
        ("pl16_rk_inv", pl_rk),
    ):
        e_copy[nm_c] = vals_c
        b_copy[nm_c] = vals_c[:base_n].copy()
    return b_copy, e_copy


def _compute_ertl_npscore_map(smiles_list: Sequence[str]) -> tuple[dict[str, float], bool]:
    """Compute pure zero-weight RDKit Ertl 2008 NPScore (RemoveStereochemistry) for unique SMILES; fail-closed."""
    try:
        nps_mod, fscore, _ = v11c._get_npx_rdkit_tools()
    except Exception as exc:
        print(f"[v11d-ErtlNP WARN] RDKit NP_Score unavailable ({type(exc).__name__}: {exc}); fail-closed to no-op", flush=True)
        return {}, False
    out: dict[str, float] = {}
    for s in smiles_list:
        ss = str(s)
        if ss in out:
            continue
        mol = Chem.MolFromSmiles(ss)
        if mol is None:
            out[ss] = 0.0
            continue
        try:
            Chem.RemoveStereochemistry(mol)
            out[ss] = float(nps_mod.scoreMol(mol, fscore))
        except Exception:
            out[ss] = 0.0
    return out, True


def apply_keep1_ertl_logp_order(
    ord_i: np.ndarray,
    final_sc: np.ndarray,
    all_smis: Sequence[str],
    ertl_map: Mapping[str, float],
    alpha: float,
    *,
    clip_val: float = 4.0,
) -> tuple[np.ndarray, bool]:
    """Strict Rank-1-invariant log-probability-anchored KEEP1 Ertl NPScore reorder on Ranks 2..min(25, len).

    Matches eval_add159_optb_gate_and_keep1_audit_cpu.py::apply_keep1_logp bit-for-bit:
      sc = log(clip(final_sc[idx], 1e-9)) + alpha * clip(z(ErtlNP[idx]), -clip_val, clip_val)
    """
    if float(alpha) == 0.0 or len(ord_i) <= 2 or not ertl_map:
        return ord_i, False
    top_n = min(25, len(ord_i))
    idx = ord_i[1:top_n]
    raw = np.array([float(ertl_map.get(str(all_smis[int(j)]), 0.0)) for j in idx], dtype=np.float64)
    raw = np.nan_to_num(raw, nan=0.0, posinf=float(clip_val), neginf=-float(clip_val))
    sd = float(np.std(raw))
    sig = np.clip((raw - float(np.mean(raw))) / sd, -float(clip_val), float(clip_val)) if sd > 1e-9 else np.zeros_like(raw)
    anc = np.log(np.clip(np.asarray(final_sc[idx], dtype=np.float64), 1e-9, None))
    sub_o = np.argsort(-(anc + float(alpha) * sig), kind="stable")
    new_ord = ord_i.copy()
    new_ord[1:top_n] = idx[sub_o]
    assert int(new_ord[0]) == int(ord_i[0]), "KEEP1 ErtlNP invariant violated: Rank-1 index changed!"
    changed = not bool(np.array_equal(new_ord[1:top_n], ord_i[1:top_n]))
    return new_ord, changed


# ---------------------------------------------------------------------------
# 1. 2-GPU Multi-FM Beam Generation & Exact 1050k 316M Scoring (kagglectl_add144_bench exact)
# ---------------------------------------------------------------------------
def split_queries_parquet_lpt(
    test_pq: Path,
    unlocked_mids: Sequence[str],
    pol_meta: Mapping[str, tuple[float, float, float, float]],
    work_dir: Path,
) -> tuple[Path, Path, list[str], list[str]]:
    """Split unlocked molecules into 2 LPT-balanced query parquets for 2x T4 subprocesses."""
    work_dir.mkdir(parents=True, exist_ok=True)
    lpt_items = [(str(m), float(max(1, int((pol_meta.get(str(m)) or (0, 0, 0, 1))[3])))) for m in unlocked_mids]
    b0, b1 = v11c._lpt_balance_2way(lpt_items)
    qdf = pd.read_parquet(test_pq)
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    q0 = work_dir / "optb_queries_g0.parquet"
    q1 = work_dir / "optb_queries_g1.parquet"
    qdf[qdf["molecule_id"].isin(set(b0))].to_parquet(q0, index=False)
    qdf[qdf["molecule_id"].isin(set(b1))].to_parquet(q1, index=False)
    return q0, q1, b0, b1


def generate_optb_beams_2gpu(
    beam_specs: Sequence[tuple[str, Path]],
    vocab_p: Path,
    ws_py: Path,
    src_dir: Path,
    q0: Path,
    q1: Path,
    n_gpus: int,
    work_dir: Path,
    *,
    beams: int = 64,
    group: int = 4,
    mode: str = "joint",
    acquisitions: int = 6,
    keep: int | None = None,
    deadline_ts: float | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Run multi-FM de novo beams across 2x T4 via write_structures.py (`joint` all-spectra or `peracq` --joint 0)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = f"{src_dir}:{env_base.get('PYTHONPATH', '')}"
    out_by_model: dict[str, dict[str, list[str]]] = {}
    assert mode in ("joint", "peracq"), f"Unsupported beam generation mode: {mode}"
    keep_n = int(keep) if keep is not None else (128 if mode == "peracq" else int(beams))
    tag_pref = "optb_peracq" if mode == "peracq" else "optb_beam"

    for name, ckpt in beam_specs:
        v11c._check_deadline(deadline_ts, f"optb:{tag_pref}:{name}")
        o0 = work_dir / f"{tag_pref}_{name}_g0.json"
        o1 = work_dir / f"{tag_pref}_{name}_g1.json"

        def _run_one(q_p: Path, o_p: Path, gpu_id: int) -> None:
            if len(pd.read_parquet(q_p, columns=["molecule_id"])) == 0:
                o_p.write_text(json.dumps({"molecules": {}}))
                return
            env = dict(env_base)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            cmd = [
                sys.executable, "-u", str(ws_py),
                "--checkpoint", str(ckpt),
                "--vocabulary", str(vocab_p),
                "--queries", str(q_p),
            ]
            if mode == "peracq":
                cmd.extend([
                    "--joint", "0",
                    "--acquisitions", str(int(acquisitions)),
                    "--beams", str(int(beams)),
                    "--group", str(int(group)),
                    "--keep", str(int(keep_n)),
                    "--write-only",
                    "--out", str(o_p),
                ])
            else:
                cmd.extend([
                    "--joint", "all", "--joint-order", "polar",
                    "--beams", str(int(beams)), "--group", str(int(group)), "--write-only",
                    "--out", str(o_p),
                ])
            rem = (deadline_ts - time.time()) if deadline_ts is not None else None
            if rem is not None and rem <= 0.0:
                raise TimeoutError(f"v11b OptB hit deadline before {tag_pref} {name} gpu{gpu_id}")
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=(max(1.0, rem) if rem is not None else None))
            if r.returncode != 0:
                raise RuntimeError(f"OptB {tag_pref} {name} gpu{gpu_id} failed rc={r.returncode}: {r.stderr[-400:]}")

        if n_gpus >= 2:
            with ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(_run_one, q0, o0, 0)
                f1 = ex.submit(_run_one, q1, o1, 1)
                f0.result()
                f1.result()
        else:
            _run_one(q0, o0, 0)
            _run_one(q1, o1, 0)

        merged: dict[str, list[str]] = {}
        for op in (o0, o1):
            if not op.is_file():
                continue
            obj = json.loads(op.read_text(encoding="utf-8"))
            mols = obj.get("molecules") or obj
            for m, rec in mols.items():
                ranked = (rec.get("ranked") or []) if isinstance(rec, dict) else []
                merged[str(m)] = [str(s).strip() for s in ranked[:keep_n] if isinstance(s, str) and s.strip()]
        out_by_model[name] = merged
    return out_by_model


def _exact_pos_int(v: Any) -> int | None:
    """Return exact positive integer count (rejecting bools/None/fractional/<=0), matching Cell-2 fusion."""
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    iv = int(round(fv))
    if iv <= 0 or abs(fv - float(iv)) > 1e-9:
        return None
    return iv


def parse_316m_optb_scores_strict(
    pobj: Mapping[str, Any],
    sobj: Mapping[str, Any],
    *,
    expected_n_spec_by_mol: Mapping[str, int] | None = None,
) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Parse `write_structures.py --score-pool` output to exact per-spectrum `(p2s, s2p, s2p_frag)`.

    Matches `fused_d9s3_step_v4.parse_blend_scores_strict`:
      - Requires `spectra` to be an exact positive integer `req > 0` (and equal to `expected_n_spec_by_mol[m]` when supplied, Round-8 P1.13).
      - Requires exact full acquisition coverage `told[idx] == req and seen[idx] == req`.
      - Divides summed `total`, `forward`, and optional `fwd_s2p_frag` by `req` so multi-acquisition
        molecules are on identical per-spectrum units as Cell-2 base candidates.
      - Any incomplete or non-finite row returns `(nan, nan, nan)` instead of corrupted raw sums.
    """
    out_scores: dict[tuple[str, str], tuple[float, float, float]] = {}
    for m, pent in pobj.items():
        smis = list((pent or {}).get("smiles") or [])
        srec = sobj.get(m) or {}
        req = _exact_pos_int(srec.get("spectra"))
        if req is not None and expected_n_spec_by_mol is not None:
            exp_raw = expected_n_spec_by_mol.get(str(m))
            if exp_raw is not None:
                exp_i = _exact_pos_int(exp_raw)
                if exp_i is None or req != exp_i:
                    req = None
        t_p2s = srec.get("total")
        if t_p2s is None:
            t_p2s = srec.get("total_p2s") or srec.get("p2s") or []
        f_s2p = srec.get("forward")
        if f_s2p is None:
            f_s2p = srec.get("fwd_s2p_all") or srec.get("s2p") or []
        f_frg = srec.get("fwd_s2p_frag")
        if f_frg is None:
            f_frg = f_s2p
        told = srec.get("told") or []
        seen = srec.get("seen") or []
        for idx, smi in enumerate(smis):
            key = (str(m), str(smi))
            if req is None or idx >= len(t_p2s) or idx >= len(f_s2p) or idx >= len(told) or idx >= len(seen):
                out_scores[key] = (float("nan"), float("nan"), float("nan"))
                continue
            tli = _exact_pos_int(told[idx])
            sni = _exact_pos_int(seen[idx])
            if tli != req or sni != req:
                out_scores[key] = (float("nan"), float("nan"), float("nan"))
                continue
            tv, fv = t_p2s[idx], f_s2p[idx]
            if tv is None or fv is None or isinstance(tv, bool) or isinstance(fv, bool):
                out_scores[key] = (float("nan"), float("nan"), float("nan"))
                continue
            try:
                p2_sum, s2_sum = float(tv), float(fv)
            except (TypeError, ValueError):
                out_scores[key] = (float("nan"), float("nan"), float("nan"))
                continue
            if not (math.isfinite(p2_sum) and math.isfinite(s2_sum)):
                out_scores[key] = (float("nan"), float("nan"), float("nan"))
                continue
            p2 = p2_sum / float(req)
            s2 = s2_sum / float(req)
            sf = s2
            if idx < len(f_frg) and f_frg[idx] is not None and not isinstance(f_frg[idx], bool):
                try:
                    sf_sum = float(f_frg[idx])
                    if math.isfinite(sf_sum):
                        sf = sf_sum / float(req)
                except (TypeError, ValueError):
                    pass
            out_scores[key] = (p2, s2, sf)
    return out_scores


def score_316m_exact_1050k_2gpu(
    r316_ck: Path,
    tchr_ck: Path,
    vocab_p: Path,
    ws_py: Path,
    src_dir: Path,
    q0: Path,
    q1: Path,
    pool_by_m: Mapping[str, Sequence[str]],
    n_gpus: int,
    work_dir: Path,
    *,
    deadline_ts: float | None = None,
    expected_n_spec_by_mol: Mapping[str, int] | None = None,
) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Score Option B new candidates with exact 1050k 316M (--score-pool + CASMI_TEACHER) across 2x T4."""
    v11c._check_deadline(deadline_ts, "optb:r316_1050k")
    work_dir.mkdir(parents=True, exist_ok=True)
    m0_set = set(pd.read_parquet(q0, columns=["molecule_id"])["molecule_id"].astype(str).unique())
    m1_set = set(pd.read_parquet(q1, columns=["molecule_id"])["molecule_id"].astype(str).unique())
    p0 = work_dir / "optb_pool316_g0.json"
    p1 = work_dir / "optb_pool316_g1.json"
    o0 = work_dir / "optb_sc316_g0.json"
    o1 = work_dir / "optb_sc316_g1.json"
    p0.write_text(json.dumps({m: {"smiles": list(pool_by_m[m])} for m in sorted(m0_set) if pool_by_m.get(m)}))
    p1.write_text(json.dumps({m: {"smiles": list(pool_by_m[m])} for m in sorted(m1_set) if pool_by_m.get(m)}))

    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = f"{src_dir}:{env_base.get('PYTHONPATH', '')}"
    env_base["CASMI_TEACHER"] = str(tchr_ck)

    def _run_one(q_p: Path, p_p: Path, o_p: Path, gpu_id: int) -> None:
        if len(json.loads(p_p.read_text())) == 0:
            o_p.write_text(json.dumps({"molecules": {}}))
            return
        env = dict(env_base)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            sys.executable, "-u", str(ws_py),
            "--checkpoint", str(r316_ck),
            "--vocabulary", str(vocab_p),
            "--queries", str(q_p),
            "--score-pool", str(p_p),
            "--out", str(o_p),
        ]
        rem = (deadline_ts - time.time()) if deadline_ts is not None else None
        if rem is not None and rem <= 0.0:
            raise TimeoutError(f"v11b OptB hit deadline before 316M scoring gpu{gpu_id}")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=(max(1.0, rem) if rem is not None else None))
        if r.returncode != 0:
            raise RuntimeError(f"OptB 316M scoring gpu{gpu_id} failed rc={r.returncode}: {r.stderr[-400:]}")

    if n_gpus >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_run_one, q0, p0, o0, 0)
            f1 = ex.submit(_run_one, q1, p1, o1, 1)
            f0.result()
            f1.result()
    else:
        _run_one(q0, p0, o0, 0)
        _run_one(q1, p1, o1, 0)

    out_scores: dict[tuple[str, str], tuple[float, float, float]] = {}
    for shard_idx, (pp, op) in enumerate(((p0, o0), (p1, o1))):
        pobj = json.loads(pp.read_text(encoding="utf-8"))
        if not pobj:
            continue
        if not op.is_file():
            raise RuntimeError(f"OptB 316M scoring shard {shard_idx} missing output file {op} for {len(pobj)} requested molecules!")
        raw_out = json.loads(op.read_text(encoding="utf-8"))
        sobj = raw_out.get("molecules") if isinstance(raw_out, dict) else None
        if not isinstance(sobj, dict):
            raise RuntimeError(f"OptB 316M scoring shard {shard_idx} returned malformed molecules dict!")
        missing_mols = sorted(str(m) for m in pobj if str(m) not in sobj)
        if missing_mols:
            raise RuntimeError(
                f"OptB 316M scoring shard {shard_idx} missing {len(missing_mols)}/{len(pobj)} requested molecules (e.g. {missing_mols[:3]})!"
            )
        shard_scores = parse_316m_optb_scores_strict(
            pobj, sobj, expected_n_spec_by_mol=expected_n_spec_by_mol
        )
        n_req = sum(len((v or {}).get("smiles") or []) for v in pobj.values())
        n_fin_sh = sum(1 for v in shard_scores.values() if np.isfinite(v[0]) and np.isfinite(v[1]))
        if n_req > 0 and n_fin_sh == 0:
            raise RuntimeError(f"OptB 316M scoring shard {shard_idx} parsed 0/{n_req} finite full-coverage per-spec (total, forward) scores!")
        if n_req >= 10 and n_fin_sh < int(math.ceil(0.80 * n_req)):
            raise RuntimeError(
                f"OptB 316M scoring shard {shard_idx} degraded coverage: only {n_fin_sh}/{n_req} ({100.0*n_fin_sh/n_req:.1f}%) finite full-coverage pairs!"
            )
        out_scores.update(shard_scores)
    return out_scores


# ---------------------------------------------------------------------------
# 2. Novelty Deduplication, RRF & Exact Add.145c Stage-1 Filter
# ---------------------------------------------------------------------------
def _z4(vals: np.ndarray) -> np.ndarray:
    a = np.asarray(vals, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2:
        sd = float(np.std(a[fin]))
        if sd > 1e-8:
            out[fin] = np.clip((a[fin] - float(np.mean(a[fin]))) / sd, -4.0, 4.0)
    return out


def dedup_and_rrf_new_beams(
    beams_by_model: Mapping[str, Mapping[str, Sequence[str]]],
    base_v13_by_mol: Mapping[str, set[str]],
    key_fn: Callable[[str], str],
    *,
    rrf_k: float = 6.0,
) -> dict[str, list[dict[str, Any]]]:
    """Extract ONLY genuinely new candidates (v13_key absent from base pool), deduplicated with RRF(k=6.0) & best rank."""
    mids = sorted({str(m) for mm in beams_by_model.values() for m in mm.keys()})
    out: dict[str, list[dict[str, Any]]] = {}
    for m in mids:
        base_keys = {str(k).strip().upper()[:14] for k in (base_v13_by_mol.get(m) or ())}
        by_vk: dict[str, dict[str, Any]] = {}
        for mname, mol_map in beams_by_model.items():
            seen_m_vk: set[str] = set()
            rk_valid = 0
            for smi in mol_map.get(m) or ():
                if not smi or Chem.MolFromSmiles(smi) is None:
                    continue
                vk = str(key_fn(smi) or "").strip().upper()[:14]
                if not vk or vk in seen_m_vk:
                    continue
                rk_valid += 1
                seen_m_vk.add(vk)
                if vk in base_keys:
                    continue
                rec = by_vk.get(vk)
                if rec is None:
                    by_vk[vk] = {
                        "v13_key": vk,
                        "smiles": smi,
                        "rrf_score": 1.0 / (rrf_k + float(rk_valid)),
                        "best_bm_rk": int(rk_valid),
                        "n_mod": 1,
                        "sources": [mname],
                    }
                else:
                    rec["rrf_score"] += 1.0 / (rrf_k + float(rk_valid))
                    rec["best_bm_rk"] = min(rec["best_bm_rk"], int(rk_valid))
                    rec["n_mod"] += 1
                    rec["sources"].append(mname)
        cands = sorted(by_vk.values(), key=lambda r: (-float(r["rrf_score"]), int(r["best_bm_rk"]), r["v13_key"]))
        for idx, rec in enumerate(cands):
            rec["rk_rrf"] = idx + 1
        out[m] = cands
    return out


def shortlist_new_beams_stage0(
    dedup_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    pb_ens_map: Mapping[tuple[str, str], float],
    *,
    sel_cap: int = 16,
    rrf_cap: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    """Exact build_add140_pb6311_filtered_cands Stage-0 0.0s-GPU shortlist (`rk_sel <= 16 or rk_rrf <= 12`)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for m, cands in dedup_by_mol.items():
        if not cands:
            out[m] = []
            continue
        pb_a = np.array([pb_ens_map.get((m, str(c["smiles"])), 0.0) for c in cands], dtype=np.float64)
        rrf_a = np.array([float(c["rrf_score"]) for c in cands], dtype=np.float64)
        sel_a = _z4(pb_a) + 0.6 * _z4(rrf_a)
        ord_sel = np.argsort(-sel_a, kind="stable")
        rk_sel = np.empty(len(cands), dtype=np.int32)
        rk_sel[ord_sel] = np.arange(1, len(cands) + 1, dtype=np.int32)
        kept = []
        for idx, c in enumerate(cands):
            r_s = int(rk_sel[idx])
            r_r = int(c["rk_rrf"])
            if r_s <= int(sel_cap) or r_r <= int(rrf_cap):
                rec = dict(c)
                rec["rk_sel"] = r_s
                rec["pb_ens_new"] = float(pb_a[idx])
                kept.append(rec)
        kept.sort(key=lambda r: (int(r["rk_sel"]), int(r["rk_rrf"]), str(r["v13_key"])))
        out[m] = kept
    return out


def merge_stage0_with_peracq(
    shortlist_joint: Mapping[str, Sequence[Mapping[str, Any]]],
    dedup_joint: Mapping[str, Sequence[Mapping[str, Any]]],
    dedup_pa: Mapping[str, Sequence[Mapping[str, Any]]],
    pb_ens_map: Mapping[tuple[str, str], float],
    active_mids: Sequence[str],
    *,
    pb_cap: int = 16,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Addendum 162 Stage-0 union: joint shortlist + pure-PB6311 top-`pb_cap` per-acq candidates (ZERO RRF on per-acq).

    Preserves joint representative SMILES whenever a v13_key appears in `dedup_joint`, and sets
    `best_bm_rk = min(joint_rk, peracq_rk)` to match `eval_add162_peracq_optb_cpu.py::bmrk_*_comb`.
    """
    merged: dict[str, list[dict[str, Any]]] = {}
    n_pa_added = 0
    for m in active_mids:
        j_all_by_vk = {str(r["v13_key"]): r for r in (dedup_joint.get(m) or ())}
        pa_list = list(dedup_pa.get(m) or ())
        pa_all_by_vk = {str(r["v13_key"]): r for r in pa_list}

        kept_by_vk: dict[str, dict[str, Any]] = {}
        order_vks: list[str] = []
        for r in (shortlist_joint.get(m) or ()):
            vk = str(r["v13_key"])
            rec = dict(r)
            rec["from_joint"] = True
            pa_match = pa_all_by_vk.get(vk)
            if pa_match is not None:
                rec["from_peracq"] = True
                rec["best_bm_rk"] = min(int(rec["best_bm_rk"]), int(pa_match["best_bm_rk"]))
            else:
                rec["from_peracq"] = False
            kept_by_vk[vk] = rec
            order_vks.append(vk)

        if pa_list and int(pb_cap) > 0:
            pb_a = np.array([pb_ens_map.get((m, str(c["smiles"])), 0.0) for c in pa_list], dtype=np.float64)
            ord_pb = np.argsort(-pb_a, kind="stable")
            for rk_pb, idx in enumerate(ord_pb[: min(int(pb_cap), len(pa_list))], start=1):
                c = pa_list[int(idx)]
                vk = str(c["v13_key"])
                if vk in kept_by_vk:
                    kept_by_vk[vk]["rk_pa_pb"] = int(rk_pb)
                    continue
                rec = dict(c)
                j_match = j_all_by_vk.get(vk)
                if j_match is not None:
                    rec["smiles"] = str(j_match["smiles"])
                    rec["best_bm_rk"] = min(int(rec["best_bm_rk"]), int(j_match["best_bm_rk"]))
                rec["rk_rrf"] = 9999
                rec["rk_sel"] = 9999
                rec["rk_pa_pb"] = int(rk_pb)
                rec["pb_ens_new"] = float(pb_a[int(idx)])
                rec["from_joint"] = False
                rec["from_peracq"] = True
                kept_by_vk[vk] = rec
                order_vks.append(vk)
                n_pa_added += 1

        merged[m] = [kept_by_vk[vk] for vk in order_vks]
    return merged, n_pa_added


def score_m4k_from_cached_probs(
    pairs_df: pd.DataFrame,
    cfp_map: Mapping[str, np.ndarray],
    pkfp_map: Mapping[str, np.ndarray],
    ens_map: Mapping[str, np.ndarray],
    smi_to_fp: Mapping[str, np.ndarray],
) -> dict[tuple[str, str], np.ndarray]:
    """Score novel (molecule_id, smiles) rows with Stage-5c cached M4K prob vectors in ~0.1s CPU (0.0s GPU!)."""
    if len(pairs_df) == 0:
        return {}
    from rdkit.Chem import rdFingerprintGenerator

    def _prep_w(p: np.ndarray) -> tuple[np.ndarray, float, float]:
        # Exact parity with clean_fp4096_infer.prep_fp4096_weights & v11_unified_cell3 base M4K (Round-8 P1.10).
        try:
            import clean_fp4096_infer as _cfi
            _, lw, base, p_norm = _cfi.prep_fp4096_weights(p)
            return lw, float(base), float(p_norm)
        except Exception:
            p32 = np.clip(np.asarray(p, dtype=np.float32), 1e-4, 1.0 - 1e-4)
            lp = np.log(p32)
            l1mp = np.log1p(-p32)
            return (lp - l1mp).astype(np.float32), float(l1mp.sum()), max(float(np.linalg.norm(p32)), 1e-6)

    mg = None
    ob_cache: dict[str, np.ndarray | None] = {}
    for s in sorted(pairs_df["smiles"].astype(str).unique().tolist()):
        fpv = smi_to_fp.get(s)
        if fpv is not None and len(fpv) >= 4096:
            ob_cache[s] = np.flatnonzero(fpv[:4096] > 0.5).astype(np.int64)
        else:
            if mg is None:
                mg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
            ml = Chem.MolFromSmiles(s) if s else None
            ob_cache[s] = np.fromiter(mg.GetFingerprint(ml).GetOnBits(), dtype=np.int64) if ml is not None else None

    def _sc(prob: np.ndarray, obs: list[np.ndarray | None]) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(prob, dtype=np.float64)
        lw, base, p_norm = _prep_w(p)
        bce = np.full(len(obs), np.nan, dtype=np.float64)
        cos = np.full(len(obs), np.nan, dtype=np.float64)
        for i, ix in enumerate(obs):
            if ix is not None and ix.size > 0:
                bce[i] = float(base + lw[ix].sum())
                cos[i] = float(p[ix].sum() / (max(p_norm, 1e-8) * np.sqrt(float(ix.size))))
        return bce, cos

    out_map: dict[tuple[str, str], np.ndarray] = {}
    for m, g in pairs_df.groupby(pairs_df["molecule_id"].astype(str), sort=False):
        smis = g["smiles"].astype(str).tolist()
        obs = [ob_cache.get(s) for s in smis]
        cb, cc = _sc(cfp_map[m], obs) if m in cfp_map else (np.full(len(smis), np.nan), np.full(len(smis), np.nan))
        pb, pc = _sc(pkfp_map[m], obs) if m in pkfp_map else (np.full(len(smis), np.nan), np.full(len(smis), np.nan))
        eb, ec = _sc(ens_map[m], obs) if m in ens_map else (np.full(len(smis), np.nan), np.full(len(smis), np.nan))
        for i, s in enumerate(smis):
            out_map[(str(m), s)] = np.array([cb[i], cc[i], pb[i], pc[i], eb[i], ec[i]], dtype=np.float64)
    return out_map


def filter_new_beams_stage1(
    new_cands_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    pb_ens_map: Mapping[tuple[str, str], float],
    cfp_bce_map: Mapping[tuple[str, str], float],
    pkfp_bce_map: Mapping[tuple[str, str], float],
    mist_bce_map: Mapping[tuple[str, str], float],
    fiora_map: Mapping[tuple[str, str], float] | None = None,
    dir2_map: Mapping[tuple[str, str], float] | None = None,
    filter_mode: str = "mf_fiora",
    top_k: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Exact Addendum 145c Stage-1 beam filter (`pb0ms` | `mf_fiora` | `mf_dir2`) returning top-K per molecule."""
    out: dict[str, list[dict[str, Any]]] = {}
    for m, cands in new_cands_by_mol.items():
        if not cands:
            out[m] = []
            continue
        pb_z = _z4(np.array([pb_ens_map.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
        rrf_z = _z4(np.array([-np.log1p(float(c["rk_rrf"])) for c in cands], dtype=np.float64))
        cfp_z = _z4(np.array([cfp_bce_map.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
        pkf_z = _z4(np.array([pkfp_bce_map.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
        mist_z = _z4(np.array([mist_bce_map.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
        if filter_mode == "pb0ms":
            sc = pb_z + 0.5 * rrf_z + 0.5 * cfp_z + 0.5 * pkf_z + 0.8 * mist_z
        elif filter_mode == "mf_fiora":
            fi_m = fiora_map or {}
            fi_z = _z4(np.array([fi_m.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
            sc = pb_z + 0.5 * rrf_z + 0.4 * cfp_z + 0.4 * pkf_z + 0.7 * mist_z + 0.9 * fi_z
        elif filter_mode == "mf_fiora_norrf":
            fi_m = fiora_map or {}
            fi_z = _z4(np.array([fi_m.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
            sc = pb_z + 0.4 * cfp_z + 0.4 * pkf_z + 0.7 * mist_z + 0.9 * fi_z
        elif filter_mode == "mf_dir2":
            fi_m = fiora_map or {}
            d2_m = dir2_map or {}
            fi_z = _z4(np.array([fi_m.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
            d2_z = _z4(np.array([d2_m.get((m, str(c["smiles"])), np.nan) for c in cands], dtype=np.float64))
            sc = pb_z + 0.4 * rrf_z + 0.4 * cfp_z + 0.4 * pkf_z + 0.7 * mist_z + 0.9 * fi_z + 0.5 * d2_z
        else:
            raise ValueError(f"Unknown Stage-1 filter_mode: {filter_mode}")

        ord_i = np.argsort(-sc, kind="stable")[: min(int(top_k), len(cands))]
        sel = []
        for rk_s1, idx in enumerate(ord_i, start=1):
            rec = dict(cands[int(idx)])
            rec["stage1_rank"] = rk_s1
            rec["stage1_score"] = float(sc[int(idx)])
            sel.append(rec)
        out[m] = sel
    return out


# ---------------------------------------------------------------------------
# 3. Exact Base-Anchored Z-Scoring & Feature Assembly (max_abs_diff == 0.0 on base rows!)
# ---------------------------------------------------------------------------
def z_subset_base_anchored(
    vals: np.ndarray,
    valid: np.ndarray,
    base_mask: np.ndarray,
    clip: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-identical to v11c._z_subset on base_mask rows; standardizes new rows strictly vs base (mu, sd, max, rank)."""
    n = len(vals)
    z = np.zeros(n, dtype=np.float32)
    gap = np.full(n, -4.0, dtype=np.float32)
    rk_inv = np.zeros(n, dtype=np.float32)
    idx_b = np.flatnonzero(valid & base_mask)
    idx_all = np.flatnonzero(valid)
    if idx_b.size < 2:
        return z, gap, rk_inv
    vb = vals[idx_b]
    mu, sd = float(np.mean(vb)), float(np.std(vb))
    if sd > 1e-8:
        zvb = np.clip((vb - mu) / sd, -clip, clip)
        max_zvb = float(np.max(zvb))
        zv_all = np.clip((vals[idx_all] - mu) / sd, -clip, clip)
        z[idx_all] = zv_all.astype(np.float32)
        gap[idx_all] = (zv_all - max_zvb).astype(np.float32)
        # Preserve exact float32 bit-equality on base rows & invalid gap fill vs v11c._z_subset
        z[idx_b] = zvb.astype(np.float32)
        gap[idx_b] = (zvb - max_zvb).astype(np.float32)
        gap[~valid] = float(np.min(gap[idx_b])) - 0.5

    ord_b = np.argsort(-vb, kind="stable")
    for r, ii in enumerate(ord_b):
        rk_inv[idx_b[ii]] = 1.0 / (r + 1.0)
    idx_n = np.flatnonzero(valid & (~base_mask))
    for i in idx_n:
        n_better = int(np.sum(vb > vals[i]))
        rk_inv[i] = 1.0 / (n_better + 1.0)
    return z, gap, rk_inv


def anchor_1050k_to_base_z(
    b_raw: np.ndarray,
    b_orig_z: np.ndarray,
    n_raw: np.ndarray,
    clip: float = 4.0,
) -> np.ndarray:
    """Exact Add.145d `_anchor_1050k`: anchor new-candidate 316M raw scores onto base pool (mu, sd)."""
    fin_b = np.isfinite(b_raw)
    if fin_b.sum() >= 3:
        mu_b = float(np.mean(b_raw[fin_b]))
        sd_b = float(np.std(b_raw[fin_b]))
        if sd_b > 1e-6:
            b_full = b_raw.copy()
            for bi in range(len(b_full)):
                if not np.isfinite(b_full[bi]) and abs(float(b_orig_z[bi])) > 1e-9:
                    b_full[bi] = mu_b + float(b_orig_z[bi]) * sd_b
            fin2 = np.isfinite(b_full)
            mu2, sd2 = float(np.mean(b_full[fin2])), float(np.std(b_full[fin2]))
            if sd2 > 1e-6:
                return np.where(np.isfinite(n_raw), np.clip((n_raw - mu2) / sd2, -clip, clip), 0.0)
    return np.zeros(len(n_raw), dtype=np.float64)


def build_zero_dilution_molecule_features(
    base_feat_d: Mapping[str, np.ndarray],
    base_smis: Sequence[str],
    new_recs: Sequence[Mapping[str, Any]],
    *,
    raw_base_1050k: tuple[np.ndarray, np.ndarray, np.ndarray],
    raw_new_1050k: tuple[np.ndarray, np.ndarray, np.ndarray],
    raw_new_fiora: np.ndarray,
    B_mat_base: np.ndarray,
    B_mat_new: np.ndarray,
    z_pk: np.ndarray,
    z_dr: np.ndarray,
    z_fp2: np.ndarray | None,
    s2p_raw_full: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    s2p_val_w05_full: np.ndarray | None = None,
    sb_raw_full: np.ndarray | None = None,
    m4k_raw_full: np.ndarray | None = None,
    dir2_raw_full: np.ndarray | None = None,
    dir4_raw_full: np.ndarray | None = None,
    s1_raw_full_by_pref: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    pl16_cols: Sequence[str] | None = None,
    pl16_w: np.ndarray | None = None,
    truthful_l11: bool = True,
    s2p_w05_top_k: int | None = 8,
    raw_base_fiora: np.ndarray | None = None,
    mask_stageb_zero_sentinels: bool = False,
    clip_35_fiora_finite: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """Construct expanded base-anchored feature dict `exp_feat_d` (`base_n + n_new` rows).

    GUARANTEE: For EVERY column `c` present in `base_feat_d`, `exp_feat_d[c][:base_n]` is
    bit-identical (`max_abs_diff == 0.0`) to `base_feat_d[c]`.
    """
    base_n = len(base_smis)
    n_new = len(new_recs)
    base_out = {c: np.asarray(v, dtype=np.float32).copy() for c, v in base_feat_d.items()}
    base_out.setdefault("in_new_bm", np.zeros(base_n, dtype=np.float32))
    if n_new == 0:
        return base_out, {c: v.copy() for c, v in base_out.items()}, base_n

    K = base_n + n_new
    bm = np.zeros(K, dtype=bool)
    bm[:base_n] = True

    exp: dict[str, np.ndarray] = {}
    for c, bv in base_out.items():
        arr = np.zeros(K, dtype=np.float32)
        arr[:base_n] = bv
        exp[c] = arr

    # 1. Source flags & DB columns on new rows (base rows stay verbatim!)
    in_l11_v = 0.0 if truthful_l11 else 1.0
    n_src_v = float(in_l11_v + (1.0 if truthful_l11 else 0.0))
    b_db_sc = base_out["db_score"].astype(np.float64)
    db_mu, db_sd = float(np.mean(b_db_sc)), float(np.std(b_db_sc))
    n_db_sc_z = float(np.clip((0.0 - db_mu) / db_sd, -4.0, 4.0)) if db_sd > 1e-9 else 0.0
    db_sc_min_gap = -float(np.max(b_db_sc)) if b_db_sc.size else 0.0

    exp["in_db"][base_n:] = 0.0
    exp["in_l11"][base_n:] = in_l11_v
    exp["in_big"][base_n:] = 0.0
    exp["in_new_bm"][:base_n] = 0.0
    exp["in_new_bm"][base_n:] = 1.0
    exp["n_sources"][base_n:] = n_src_v
    exp["n_dups"][base_n:] = np.float32(np.log1p(1.0))
    exp["db_rank_inv"][base_n:] = 0.0
    exp["bm_rank_inv"][base_n:] = np.array(
        [1.0 / float(max(1, int(r.get("best_bm_rk", r.get("brk", 16))))) for r in new_recs],
        dtype=np.float32,
    )
    exp["db_score"][base_n:] = 0.0
    exp["db_score_z"][base_n:] = np.float32(n_db_sc_z)
    exp["db_score_gap"][base_n:] = np.float32(db_sc_min_gap)
    exp["db_in_and_top"][base_n:] = 0.0

    # Copy query-level features identically from base row 0
    for qcol in (
        "q_db_ts", "q_db_margin12", "q_fiora_bm_minus_db", "q_pb_bm_minus_db",
        "q_s2p_bm_minus_db", "q_is_neg", "q_is_dual", "q_log_nacq", "q_log_mass",
    ):
        if qcol in exp and base_n > 0:
            exp[qcol][base_n:] = base_out[qcol][0]

    # 2. Exact 1050k 316M anchored to base rows
    clip_base = 3.5 if clip_35_fiora_finite else 4.0
    b_p2s_raw, b_s2p_raw, b_s2pf_raw = raw_base_1050k
    n_p2s_raw, n_s2p_raw, n_s2pf_raw = raw_new_1050k
    b_p2s_z = base_out["fm_p2s_z"].astype(np.float64)
    b_s2p_z = base_out["fm_s2p_z"].astype(np.float64)
    n_p2s_z = anchor_1050k_to_base_z(b_p2s_raw, b_p2s_z, n_p2s_raw, clip=clip_base)
    n_s2p_z = anchor_1050k_to_base_z(b_s2p_raw, b_s2p_z, n_s2p_raw, clip=clip_base)
    n_dual_z = n_p2s_z + 1.5 * n_s2p_z
    exp["fm_p2s_z"][base_n:] = n_p2s_z.astype(np.float32)
    exp["fm_p2s_gap"][base_n:] = (n_p2s_z - (float(np.max(b_p2s_z)) if base_n else 0.0)).astype(np.float32)
    exp["fm_s2p_z"][base_n:] = n_s2p_z.astype(np.float32)
    exp["fm_s2p_gap"][base_n:] = (n_s2p_z - (float(np.max(b_s2p_z)) if base_n else 0.0)).astype(np.float32)
    exp["fm_dual_z"][base_n:] = n_dual_z.astype(np.float32)
    if "fm_s2p_frag_z" in exp:
        b_s2pf_z = base_out["fm_s2p_frag_z"].astype(np.float64)
        exp["fm_s2p_frag_z"][base_n:] = anchor_1050k_to_base_z(b_s2pf_raw, b_s2pf_z, n_s2pf_raw, clip=clip_base).astype(np.float32)

    # 3. FIORA-v2 anchored strictly to base rows
    if clip_35_fiora_finite:
        b_fi_raw = np.asarray(raw_base_fiora, dtype=np.float64) if raw_base_fiora is not None else base_out["fiora_raw"].astype(np.float64)
        n_fi_raw_v = np.asarray(raw_new_fiora, dtype=np.float64)
        b_fin = np.isfinite(b_fi_raw)
        n_fin = np.isfinite(n_fi_raw_v)
        b_vals = b_fi_raw[b_fin]
        fi_mu = float(np.mean(b_vals)) if b_vals.size else 0.0
        fi_sd = float(np.std(b_vals)) if b_vals.size else 0.0
        b_max_fi = float(np.max(b_vals)) if b_vals.size else 0.0
        n_fi_z = np.zeros(n_new, dtype=np.float64)
        if fi_sd > 1e-9 and n_fin.any():
            n_fi_z[n_fin] = np.clip((n_fi_raw_v[n_fin] - fi_mu) / fi_sd, -3.5, 3.5)
        n_fi_gap = np.where(n_fin, n_fi_raw_v - b_max_fi, -4.0)
        b_cmp = np.where(b_fin, b_fi_raw, -1e9)
        n_cmp = np.where(n_fin, n_fi_raw_v, -1e9)
        n_fi_rk = np.array([1.0 / (1.0 + int(np.sum(b_cmp > v))) for v in n_cmp], dtype=np.float64)
        n_fi = np.nan_to_num(n_fi_raw_v, nan=0.0)
    else:
        b_fi = base_out["fiora_raw"].astype(np.float64)
        n_fi = np.nan_to_num(np.asarray(raw_new_fiora, dtype=np.float64), nan=0.0)
        fi_mu, fi_sd = float(np.mean(b_fi)), float(np.std(b_fi))
        n_fi_z = np.clip((n_fi - fi_mu) / fi_sd, -4.0, 4.0) if fi_sd > 1e-9 else np.zeros(n_new, dtype=np.float64)
        n_fi_gap = n_fi - (float(np.max(b_fi)) if base_n else 0.0)
        n_fi_rk = np.array([1.0 / (1.0 + int(np.sum(b_fi > v))) for v in n_fi], dtype=np.float64)
    exp["fiora_raw"][base_n:] = n_fi.astype(np.float32)
    exp["fiora_z"][base_n:] = n_fi_z.astype(np.float32)
    exp["fiora_gap"][base_n:] = n_fi_gap.astype(np.float32)
    exp["fiora_rk_inv"][base_n:] = n_fi_rk.astype(np.float32)
    if "q_in_db_x_fiora_gap" in exp:
        exp["q_in_db_x_fiora_gap"][base_n:] = 0.0
    if "q_in_bm_x_fiora_gap" in exp:
        exp["q_in_bm_x_fiora_gap"][base_n:] = n_fi_gap.astype(np.float32)

    # 4. PB6311 + Disputed/Cloud anchored strictly to base rows
    B_full = np.vstack([B_mat_base, B_mat_new]).astype(np.float32)
    z_ens = (z_pk + z_dr + z_fp2) / 3.0 if z_fp2 is not None else 0.5 * (z_pk + z_dr)
    pb_pk = (B_full @ z_pk).astype(np.float64)
    pb_dr = (B_full @ z_dr).astype(np.float64)
    pb_ens = (B_full @ z_ens).astype(np.float64)
    pb_fp2 = (B_full @ z_fp2).astype(np.float64) if z_fp2 is not None else np.zeros(K, dtype=np.float64)

    def _anchor_pb(arr: np.ndarray) -> np.ndarray:
        vb = arr[:base_n]
        mu, sd = float(np.mean(vb)), float(np.std(vb))
        return np.clip((arr[base_n:] - mu) / sd, -clip_base, clip_base) if sd > 1e-9 else np.zeros(n_new, dtype=np.float64)

    n_pb_ens_z = _anchor_pb(pb_ens)
    b_pb_ens_z = base_out["pb_ens_z"].astype(np.float64)
    exp["pb_pk_z"][base_n:] = _anchor_pb(pb_pk).astype(np.float32)
    exp["pb_dr_z"][base_n:] = _anchor_pb(pb_dr).astype(np.float32)
    exp["pb_fp2_z"][base_n:] = (_anchor_pb(pb_fp2) if z_fp2 is not None else np.zeros(n_new)).astype(np.float32)
    exp["pb_ens_z"][base_n:] = n_pb_ens_z.astype(np.float32)
    exp["pb_ens_gap"][base_n:] = (n_pb_ens_z - (float(np.max(b_pb_ens_z)) if base_n else 0.0)).astype(np.float32)
    exp["pb_ens_rk_inv"][base_n:] = np.array(
        [1.0 / (1.0 + int(np.sum(pb_ens[:base_n] > v))) for v in pb_ens[base_n:]], dtype=np.float32,
    )

    all_dual_z = exp["fm_dual_z"].astype(np.float64)
    all_fi_z = exp["fiora_z"].astype(np.float64)
    b_in_db = base_out["in_db"] > 0.5
    idx_db1 = int(np.argmax(b_db_sc)) if b_in_db.any() else -1
    all_bm = np.concatenate([
        (base_out["in_l11"] > 0.5) | (base_out["in_big"] > 0.5),
        np.ones(n_new, dtype=bool),
    ])
    idx_bm1 = int(np.argmax(np.where(all_bm, all_dual_z + all_fi_z, -1e9))) if all_bm.any() else -1
    disp = v11c.compute_disputed_and_cloud(B_full, z_ens, all_dual_z + all_fi_z, idx_db1, idx_bm1)
    for k_d, d_col in (
        ("pb_disp_var_z", "pb_disp_var_z"),
        ("pb_copeland_12", "pb_copeland_12"),
        ("pb_min_win_5", "pb_min_win_5"),
        ("pb_win_closest3", "pb_win_closest3"),
        ("tani_max_rival", "pb_tani_max_rival"),
        ("tani_cloud", "tani_cloud"),
        ("tani_db1", "tani_db1"),
        ("tani_bm1", "tani_bm1"),
    ):
        if d_col in exp:
            exp[d_col][base_n:] = disp[k_d][base_n:].astype(np.float32)
    if "pb_disp_minus_raw" in exp:
        exp["pb_disp_minus_raw"][base_n:] = (disp["pb_disp_var_z"][base_n:] - n_pb_ens_z).astype(np.float32)

    # 5. S2P base-anchored (with w=0.5 threshold check on new rows matching Add.145d:261-279)
    if s2p_raw_full is not None:
        s2_val, s2_lora, s2_del, s2_w05, s2_dw05 = s2p_raw_full
        if s2p_val_w05_full is not None:
            valid_w05 = np.asarray(s2p_val_w05_full, dtype=bool)
        elif s2p_w05_top_k is None:
            valid_w05 = s2_val
        elif int(s2p_w05_top_k) <= 0:
            valid_w05 = np.zeros(K, dtype=bool)
        else:
            pr = (
                exp["fm_p2s_z"].astype(np.float64)
                + 1.5 * exp["fm_s2p_z"].astype(np.float64)
                + exp["fiora_z"].astype(np.float64)
                + 0.5 * exp["db_score_z"].astype(np.float64)
            )
            keep_mask = np.zeros(K, dtype=bool)
            if base_n > 0:
                kb = min(int(s2p_w05_top_k), base_n)
                ord_b = np.argsort(-pr[:base_n], kind="stable")[:kb]
                keep_mask[ord_b] = True
                thresh = float(pr[ord_b[-1]])
                for j in range(base_n, K):
                    if pr[j] >= thresh:
                        keep_mask[j] = True
            valid_w05 = s2_val & keep_mask

        lz, lgap, lrk = z_subset_base_anchored(s2_lora, s2_val, bm, clip=4.0)
        dz, _, _ = z_subset_base_anchored(s2_del, s2_val, bm, clip=4.0)
        wz, _, _ = z_subset_base_anchored(s2_w05, valid_w05, bm, clip=4.0)
        dwz, _, _ = z_subset_base_anchored(s2_dw05, valid_w05, bm, clip=4.0)
        for nm_c, vals_c in (
            ("s2p_lora_z", lz), ("s2p_lora_gap", lgap), ("s2p_delta_z", dz),
            ("s2p_w05_z", wz), ("s2p_delta_w05_z", dwz), ("s2p_lora_rk_inv", lrk),
            ("s2p_scored", s2_val.astype(np.float32)),
        ):
            if nm_c not in exp:
                exp[nm_c] = vals_c
            else:
                exp[nm_c][base_n:] = vals_c[base_n:]

    # 6. Stage-B base-anchored
    if sb_raw_full is not None:
        sb_idx = {c: i for i, c in enumerate(v11c.STAGEB_RAW_COLS)}
        mb_raw = sb_raw_full[:, sb_idx["mist_bce"]]
        def _zg_sb(cnm: str):
            v = sb_raw_full[:, sb_idx[cnm]]
            fin = np.isfinite(v)
            if mask_stageb_zero_sentinels:
                # Round-9 P0: real mist_bce and sgpt_{total,dual} are strictly negative; 0.0 is unscored sentinel!
                if cnm in ("mist_bce", "sgpt_total", "sgpt_dual"):
                    fin = fin & (v < -1e-9)
                elif cnm == "mist_stan":
                    fin = fin & np.isfinite(mb_raw) & (mb_raw < -1e-9)
            return z_subset_base_anchored(np.where(fin, v, 0.0), fin, bm, clip=4.0)
        fcf_z, fcf_g, _ = _zg_sb("fcf_phys_ll")
        mb_z, _, _ = _zg_sb("mist_bce")
        ms_z, _, _ = _zg_sb("mist_stan")
        fr_z, _, _ = _zg_sb("frnet_score")
        sw_z, _, _ = _zg_sb("sphr_wcos")
        st_z, st_g, _ = _zg_sb("sphr_total")
        se_z, _, _ = _zg_sb("sphr_ent")
        fl_z, fl_g, _ = _zg_sb("fsub_list")
        fs_z, _, _ = _zg_sb("fsub_sym")
        fm_z, _, _ = _zg_sb("fsub_match")
        gt_z, gt_g, _ = _zg_sb("sgpt_total")
        gd_z, _, _ = _zg_sb("sgpt_dual")
        gi_z, _, _ = _zg_sb("spgine_blend")
        m7_raw = (fcf_z + mb_z + fr_z + st_z + fl_z + gt_z + gi_z) / 7.0
        m7_z, m7_g, m7_rk = z_subset_base_anchored(m7_raw.astype(np.float64), np.ones(K, dtype=bool), bm, clip=4.0)
        for nm_c, vals_c in (
            ("sb_fcf_phys_z", fcf_z), ("sb_fcf_phys_gap", fcf_g), ("sb_mist_bce_z", mb_z),
            ("sb_mist_stan_z", ms_z), ("sb_frnet_z", fr_z), ("sb_sphr_wcos_z", sw_z),
            ("sb_sphr_tot_z", st_z), ("sb_sphr_tot_gap", st_g), ("sb_sphr_ent_z", se_z),
            ("sb_fsub_list_z", fl_z), ("sb_fsub_list_gap", fl_g), ("sb_fsub_sym_z", fs_z),
            ("sb_fsub_match_z", fm_z), ("sb_sgpt_tot_z", gt_z), ("sb_sgpt_tot_gap", gt_g),
            ("sb_sgpt_dual_z", gd_z), ("sb_spgine_z", gi_z),
            ("sb_mean7_z", m7_z), ("sb_mean7_gap", m7_g), ("sb_mean7_rk_inv", m7_rk),
        ):
            if nm_c not in exp:
                exp[nm_c] = vals_c
            else:
                exp[nm_c][base_n:] = vals_c[base_n:]

    # 7. M4K base-anchored
    if m4k_raw_full is not None:
        m4_idx = {c: i for i, c in enumerate(v11c.M4K_RAW_COLS)}
        def _zg_m4(cnm: str):
            v = m4k_raw_full[:, m4_idx[cnm]]
            fin = np.isfinite(v)
            return z_subset_base_anchored(np.where(fin, v, 0.0), fin, bm, clip=4.0)
        cb_z, _, _ = _zg_m4("m4k_cfp_bce")
        cc_z, _, _ = _zg_m4("m4k_cfp_cos")
        pb_z, _, _ = _zg_m4("m4k_pkfp_bce")
        pc_z, _, _ = _zg_m4("m4k_pkfp_cos")
        eb_z, eb_g, eb_rk = _zg_m4("m4k_ens_bce")
        ec_z, _, _ = _zg_m4("m4k_ens_cos")
        for nm_c, vals_c in (
            ("m4k_cfp_bce_z", cb_z), ("m4k_cfp_cos_z", cc_z), ("m4k_pkfp_bce_z", pb_z),
            ("m4k_pkfp_cos_z", pc_z), ("m4k_ens_bce_z", eb_z), ("m4k_ens_bce_gap", eb_g),
            ("m4k_ens_cos_z", ec_z), ("m4k_ens_rk_inv", eb_rk),
        ):
            if nm_c not in exp:
                exp[nm_c] = vals_c
            else:
                exp[nm_c][base_n:] = vals_c[base_n:]

    # 8. DreaMS-IsoRank-v2 (+ optional v4-NP) base-anchored
    d2_fin_full = None
    if dir2_raw_full is not None:
        d2_fin_full = np.isfinite(dir2_raw_full)
        d2_z, d2_g, d2_rk = z_subset_base_anchored(np.where(d2_fin_full, dir2_raw_full, 0.0), d2_fin_full, bm, clip=4.0)
        for nm_c, vals_c in (
            ("dir2_raw", np.where(d2_fin_full, dir2_raw_full, 0.0).astype(np.float32)),
            ("dir2_z", d2_z), ("dir2_gap", d2_g), ("dir2_rk_inv", d2_rk),
        ):
            if nm_c not in exp:
                exp[nm_c] = vals_c
            else:
                exp[nm_c][base_n:] = vals_c[base_n:]

    if dir4_raw_full is not None:
        d4_fin = np.isfinite(dir4_raw_full)
        d4_z, d4_g, d4_rk = z_subset_base_anchored(np.where(d4_fin, dir4_raw_full, 0.0), d4_fin, bm, clip=4.0)
        for nm_c, vals_c in (
            ("dir4_raw", np.where(d4_fin, dir4_raw_full, 0.0).astype(np.float32)),
            ("dir4_z", d4_z), ("dir4_gap", d4_g), ("dir4_rk_inv", d4_rk),
        ):
            if nm_c not in exp:
                exp[nm_c] = vals_c
            else:
                exp[nm_c][base_n:] = vals_c[base_n:]
        if d2_fin_full is not None and "dir2_z" in exp:
            e50 = 0.5 * exp["dir2_z"].astype(np.float64) + 0.5 * d4_z.astype(np.float64)
            ez, eg, erk = z_subset_base_anchored(e50, d2_fin_full | d4_fin, bm, clip=4.0)
            for nm_c, vals_c in (
                ("dir2_v4_ens50", e50.astype(np.float32)),
                ("dir2_v4_ens50_z", ez), ("dir2_v4_ens50_gap", eg), ("dir2_v4_ens50_rk_inv", erk),
            ):
                if nm_c not in exp:
                    exp[nm_c] = vals_c
                else:
                    exp[nm_c][base_n:] = vals_c[base_n:]

    # 9. Scheme-1 base-anchored (anchor max_t / max_s strictly to base rows!)
    if s1_raw_full_by_pref:
        for pref, (p2_a, s2_a, tl_a, sn_a) in s1_raw_full_by_pref.items():
            max_t = int(tl_a[:base_n].max()) if base_n > 0 else (int(tl_a.max()) if K else 0)
            max_s = int(sn_a[:base_n].max()) if base_n > 0 else (int(sn_a.max()) if K else 0)
            ok_p = np.isfinite(p2_a) & (tl_a == max_t) & (max_t > 0)
            ok_s = np.isfinite(s2_a) & (sn_a == max_s) & (max_s > 0)
            pz, pgap, _ = z_subset_base_anchored(np.where(ok_p, p2_a, 0.0), ok_p, bm, clip=4.0)
            sz, sgap, _ = z_subset_base_anchored(np.where(ok_s, s2_a, 0.0), ok_s, bm, clip=4.0)
            both_ok = ok_p & ok_s
            dual_raw = np.where(both_ok, pz + sz, np.where(ok_p, pz, np.where(ok_s, sz, 0.0)))
            dz, dgap, drk = z_subset_base_anchored(dual_raw.astype(np.float64), ok_p | ok_s, bm, clip=4.0)
            for nm_c, vals_c in (
                (f"{pref}_p2s_z", pz), (f"{pref}_p2s_gap", pgap),
                (f"{pref}_s2p_z", sz), (f"{pref}_s2p_gap", sgap),
                (f"{pref}_dual_z", dz), (f"{pref}_dual_gap", dgap), (f"{pref}_rk_inv", drk),
            ):
                if nm_c not in exp:
                    exp[nm_c] = vals_c
                else:
                    exp[nm_c][base_n:] = vals_c[base_n:]

    # 10. PL20 base-anchored (strictly preserves base pl16_* bit-identically!)
    if pl16_cols and pl16_w is not None and len(pl16_w) == len(pl16_cols):
        X_pl = np.column_stack([np.nan_to_num(exp[c].astype(np.float64), nan=0.0) for c in pl16_cols])
        pl_raw = X_pl @ np.asarray(pl16_w, dtype=np.float64)
        pl_z, pl_gap, pl_rk = z_subset_base_anchored(pl_raw, np.ones(K, dtype=bool), bm, clip=4.0)
        for nm_c, vals_c in (
            ("pl16_raw", pl_raw.astype(np.float32)),
            ("pl16_z", pl_z), ("pl16_gap", pl_gap), ("pl16_rk_inv", pl_rk),
        ):
            if nm_c not in exp:
                exp[nm_c] = vals_c
            else:
                exp[nm_c][base_n:] = vals_c[base_n:]

    return base_out, exp, base_n


# ---------------------------------------------------------------------------
# 4. Exact Zero-C2-Dilution Scoring & Routing (p2_new == 0.0 hard-asserted!)
# ---------------------------------------------------------------------------
def _predict_head_raw(
    feat_d: Mapping[str, np.ndarray],
    cols: Sequence[str],
    boosters: Sequence[Any],
    *,
    w_mlp: float = 0.0,
    w_xgb: float = 0.0,
) -> np.ndarray:
    """Predict raw head logits matching v11_unified_cell3.score_v8_molecule_from_features bit-for-bit."""
    X_in = np.column_stack([np.asarray(feat_d[c], dtype=np.float32) for c in cols]).astype(np.float32)
    lgb_acc = np.zeros(X_in.shape[0], dtype=np.float64)
    xgb_acc = np.zeros(X_in.shape[0], dtype=np.float64)
    mlp_acc = np.zeros(X_in.shape[0], dtype=np.float64)
    n_lgb, n_xgb, n_mlp = 0, 0, 0
    dm_x = None
    for item in boosters:
        if isinstance(item, tuple) and len(item) == 2:
            head_t, bst = str(item[0]), item[1]
        else:
            head_t, bst = "ndcg", item
        if head_t.startswith("xgb_"):
            if dm_x is None:
                import xgboost as _xgb
                dm_x = _xgb.DMatrix(X_in)
            xgb_acc += bst.predict(dm_x, output_margin=True)
            n_xgb += 1
        elif head_t == "mlp":
            if w_mlp > 0.0:
                mlp_acc += v11c._predict_listnet_mlp_numpy(X_in, bst)
                n_mlp += 1
        else:
            lgb_acc += bst.predict(X_in, raw_score=(head_t == "bin"))
            n_lgb += 1
    out = lgb_acc / float(max(1, n_lgb))
    if n_xgb > 0 and w_xgb > 0.0:
        out = (1.0 - float(w_xgb)) * out + float(w_xgb) * (xgb_acc / float(n_xgb))
    if n_mlp > 0 and w_mlp > 0.0:
        out = (1.0 - float(w_mlp)) * out + float(w_mlp) * (mlp_acc / float(n_mlp))
    return out


def score_zero_dilution_optb_molecule(
    base_feat_d: Mapping[str, np.ndarray],
    exp_feat_d: Mapping[str, np.ndarray],
    base_n: int,
    base_manifest: Mapping[str, Any],
    h2_base_bst: Sequence[Any],
    h3_base_bst: Sequence[Any],
    *,
    h3_exp_bst: Sequence[Any] | None = None,
    c3_exp_feature_cols: Sequence[str] | None = None,
    gate_shift: float = 0.75,
    routing_mode: str = "R0",
    precomp_base_parts: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Evaluate exact Add.145d Zero-C2-Dilution Option B routing on a single unlocked molecule.

    Invariants enforced on EVERY call:
      1. Every base feature in `exp_feat_d` matches `base_feat_d` within `1e-6` (`max_abs_diff == 0.0`).
      2. `Head-C2` and `G2_NoSet` Meta-Gate evaluate STRICTLY on `base_feat_d` (`base_n` rows ONLY).
      3. `p2_full[base_n:] == 0.0` (exact zero C2 mass on new beams!).
      4. New beam rows enter ONLY `Head-C3` (`RetH3` if `h3_exp_bst` provided, else frozen `FrzH3` = `h3_base_bst`).
    """
    c2_cols = list(base_manifest.get("c2_feature_cols") or base_manifest["feature_cols"])
    c3_base_cols = list(base_manifest.get("c3_feature_cols") or base_manifest["feature_cols"])
    c3_exp_cols = list(c3_exp_feature_cols) if c3_exp_feature_cols is not None else c3_base_cols
    temp = float(base_manifest.get("softmax_temp", 1.5))
    use_mlp = bool(base_manifest.get("use_mlp_heads", False))
    w_xgb = float(base_manifest.get("xgb_weight", 0.0)) if bool(base_manifest.get("use_xgb_heads", False)) else 0.0
    w_mlp_c2 = float(base_manifest.get("w_mlp_c2", 0.0)) if use_mlp else 0.0
    w_mlp_c3 = float(base_manifest.get("w_mlp_c3", 0.0)) if use_mlp else 0.0

    tot_n = len(exp_feat_d[c2_cols[0]])
    assert 0 < base_n <= tot_n, f"Invalid base_n={base_n} vs tot_n={tot_n}"

    # Hard invariant 1: base features finite and strictly unperturbed by new beams!
    max_base_diff = 0.0
    for c in c2_cols:
        e_arr = np.asarray(exp_feat_d[c][:base_n], dtype=np.float64)
        b_arr = np.asarray(base_feat_d[c], dtype=np.float64)
        assert np.all(np.isfinite(e_arr)) and np.all(np.isfinite(b_arr)), f"Non-finite base feature in zero-dilution check: {c}"
        diff = float(np.max(np.abs(e_arr - b_arr)))
        if diff > max_base_diff:
            max_base_diff = diff
    assert np.isfinite(max_base_diff) and max_base_diff <= 1e-6, f"Zero-Dilution base-anchor invariant violated: max_base_diff={max_base_diff}"

    # Hard invariant 2: Exact V11a base score & G2_NoSet gate strictly on base_feat_d (`base_n` rows)!
    # Reuse precomputed `(p2_base, p3_base, p_gate)` when available (0 redundant base booster calls, Round-8 P2),
    # otherwise compute ONCE via `score_v8_molecule_parts` (never running `h2_base_bst` twice).
    if (
        precomp_base_parts is not None
        and len(precomp_base_parts[0]) == base_n
        and len(precomp_base_parts[1]) == base_n
    ):
        p2_base = np.asarray(precomp_base_parts[0], dtype=np.float64)
        p3_base = np.asarray(precomp_base_parts[1], dtype=np.float64)
        p_gate = float(precomp_base_parts[2])
    else:
        p2_base, p3_base, p_gate = v11c.score_v8_molecule_parts(
            base_feat_d, base_manifest, h2_base_bst, h3_base_bst,
        )
    assert np.all(np.isfinite(p2_base)) and np.all(np.isfinite(p3_base)) and np.isfinite(p_gate), "Non-finite base score/gate in Option B!"
    w = v11c._sig(v11c._logit(float(p_gate)) + float(gate_shift))
    sc_v11a_base = w * p2_base + (1.0 - w) * p3_base

    # Hard invariant 3: p2_full = [p2_base, 0_new] -> p2_new == 0.0 strictly!
    p2_full = np.zeros(tot_n, dtype=np.float64)
    p2_full[:base_n] = p2_base
    if tot_n > base_n:
        assert np.all(np.isfinite(p2_full)) and float(np.max(np.abs(p2_full[base_n:]))) == 0.0, "Zero-C2-dilution violated: p2_new != 0.0!"

    # Hard invariant 4: New beams enter ONLY Head-C3 (`RetH3` or `FrzH3`)!
    use_h3 = h3_exp_bst if h3_exp_bst is not None else h3_base_bst
    l3_exp = _predict_head_raw(
        exp_feat_d, c3_exp_cols, use_h3,
        w_mlp=(0.0 if h3_exp_bst is not None else w_mlp_c3),
        w_xgb=(0.0 if h3_exp_bst is not None else w_xgb),
    )
    p3_full = v11c._sm(l3_exp, temp)

    sc_r0 = w * p2_full + (1.0 - w) * p3_full

    sc_v11a_pad = np.full(tot_n, -1e9, dtype=np.float64)
    sc_v11a_pad[:base_n] = sc_v11a_base

    if routing_mode == "R0":
        ord_idx = np.argsort(-sc_r0, kind="stable")
        final_sc = sc_r0
    elif routing_mode == "R1_035":
        final_sc = sc_r0 if p_gate < 0.35 else sc_v11a_pad
        ord_idx = np.argsort(-final_sc, kind="stable")
    elif routing_mode == "R1_025":
        final_sc = sc_r0 if p_gate < 0.25 else sc_v11a_pad
        ord_idx = np.argsort(-final_sc, kind="stable")
    elif routing_mode == "R2_KEEP1":
        base_ord = np.argsort(-sc_v11a_pad, kind="stable")
        r1 = int(base_ord[0])
        r0_ord = np.argsort(-sc_r0, kind="stable")
        ord_idx = np.asarray([r1] + [int(i) for i in r0_ord if int(i) != r1], dtype=np.int64)
        final_sc = sc_r0
    elif routing_mode == "R3_HYB035":
        if p_gate < 0.35:
            ord_idx = np.argsort(-sc_r0, kind="stable")
            final_sc = sc_r0
        else:
            base_ord = np.argsort(-sc_v11a_pad, kind="stable")
            r1 = int(base_ord[0])
            r0_ord = np.argsort(-sc_r0, kind="stable")
            ord_idx = np.asarray([r1] + [int(i) for i in r0_ord if int(i) != r1], dtype=np.int64)
            final_sc = sc_r0
    else:
        raise ValueError(f"Unknown Zero-Dilution routing_mode: {routing_mode}")

    diag = {
        "base_n": int(base_n),
        "n_new": int(tot_n - base_n),
        "p_gate": float(p_gate),
        "w_c2": float(w),
        "p2_full": p2_full,
        "p3_full": p3_full,
        "max_base_feat_diff": float(max_base_diff),
        "p2_new_max_abs": float(np.max(np.abs(p2_full[base_n:]))) if tot_n > base_n else 0.0,
        "head_c3_mode": "RetH3" if h3_exp_bst is not None else "FrzH3",
        "routing_mode": str(routing_mode),
    }
    return ord_idx, final_sc, float(p_gate), diag


# ---------------------------------------------------------------------------
# 5. End-to-End Stage 6a Orchestrator (Kaggle 2x T4 + Injectable CPU Hooks)
# ---------------------------------------------------------------------------
def apply_selective_r1_order(
    base_scores: np.ndarray,
    challenger_scores: np.ndarray,
    in_db_mask: np.ndarray,
    *,
    is_locked: bool = False,
) -> tuple[np.ndarray, bool]:
    """Asymmetric 1-way Beam-to-DB Rank-1 correction (default-OFF, Add.166).

    Triggers ONLY when `base_scores` puts a non-DB beam at rank 1 (`not in_db[i]`)
    while the higher-C2-prior `challenger_scores` (`sh + delta`, typically `delta = ln(2)`)
    selects a DB candidate at rank 1 (`in_db[j]`). Promotes `j` to rank 1 and preserves
    the base ordering of ranks 2..K. Never promotes a beam over a DB candidate.
    """
    b_sc = np.asarray(base_scores, dtype=np.float64)
    ord0 = np.argsort(-b_sc, kind="stable")
    if is_locked or len(ord0) < 2:
        return ord0, False
    ch_sc = np.asarray(challenger_scores, dtype=np.float64)
    db_m = np.asarray(in_db_mask, dtype=bool)
    i = int(ord0[0])
    j = int(np.argsort(-ch_sc, kind="stable")[0])
    if (not bool(db_m[i])) and bool(db_m[j]) and (j != i):
        ord1 = np.asarray([j] + [int(x) for x in ord0 if int(x) != j], dtype=np.int64)
        return ord1, True
    return ord0, False


def run_zerodilute_optb_stage(
    cfg: OptBConfig,
    unlocked: Sequence[str],
    optb_base_cache: Mapping[str, Mapping[str, Any]],
    *,
    sub_v4_map: Mapping[str, Sequence[str]],
    sub_his_map: Mapping[str, Sequence[str]],
    base_unlocked_out_by_m: Mapping[str, Sequence[str]],
    key_fn: Callable[[str], str],
    manifest: Mapping[str, Any],
    h2_bst: Sequence[Any],
    h3_bst: Sequence[Any],
    h3_exp_bst: Sequence[Any] | None,
    c3_exp_feature_cols: Sequence[str] | None,
    eff_gate_shift: float,
    z_pk_by_m: Mapping[str, np.ndarray],
    z_dr_by_m: Mapping[str, np.ndarray],
    z_fp2_by_m: Mapping[str, np.ndarray] | None,
    smi_to_fp: dict[str, np.ndarray],
    m4k_prob_maps: Mapping[str, Mapping[str, np.ndarray]] | None,
    test_pq: Path | None = None,
    pol_meta: Mapping[str, tuple[float, float, float, float]] | None = None,
    raw_specs: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    masses: Mapping[str, float] | None = None,
    vc_mod: Any = None,
    fiora_inf: Any = None,
    fv_mod: Any = None,
    fiora_use: Path | None = None,
    dreams_use: Path | None = None,
    dir2_use: Path | None = None,
    dir4_use: Path | None = None,
    dir4_tag: str = "last_ema",
    resolved_s1: Sequence[tuple[str, Path]] | None = None,
    s2p_lora_ckpts: Sequence[Path] | None = None,
    optb_paths: Mapping[str, Any] | None = None,
    fm_src_dir: Path | None = None,
    extra_sb_sys_paths: Sequence[str] | None = None,
    shared_fm_corpus: tuple[Any, list[str], dict[str, int]] | None = None,
    s2p_tokens_per_pass: int = 20480,
    s2p_max_batch: int = 16,
    scheme1_mol_batch_size: int = 4,
    deadline_ts: float | None = None,
    work_dir: Path | None = None,
    hooks: Mapping[str, Callable[..., Any]] | None = None,
    optb_ensemble_specs: Sequence[Mapping[str, Any]] | None = None,
    optb_keep1_ertl_alpha: float = 0.0,
    optb_keep1_ertl_clip: float = 4.0,
    optb_art_root: Path | None = None,
    optb_reth3_subdir: str = "optb_reth3",
    optb_use_selective_r1: bool = False,
    optb_selective_r1_delta: float = math.log(2.0),
    expected_n_spec_by_mol: Mapping[str, int] | None = None,
    mask_stageb_zero_sentinels: bool = False,
    optb_stageb_base_plus_novel: bool = False,
    optb_clip_35_fiora_finite: bool = False,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Run full Zero-Dilution Option B stage (beam -> Stage-0 -> Stage-1 -> Stage-2 -> C3-only routing).

    Caller wraps this in `try ... except (TimeoutError, Exception)` so any timeout/failure leaves
    `base_unlocked_out_by_m` (exact V11a rankings) 100% untouched.
    """
    import torch

    t0 = time.perf_counter()
    hk = dict(hooks or {})
    wdir = Path(work_dir) if work_dir is not None else Path("/tmp/v11b_optb_work")
    wdir.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    active_mids = [str(m) for m in unlocked if str(m) in optb_base_cache]
    if not active_mids:
        return {m: list(v) for m, v in base_unlocked_out_by_m.items()}, {
            "optb_status": "noop_empty",
            "optb_preset": cfg.name,
            "optb_dt_s": 0.0,
        }

    # 1. Generate 2m (nps+l10) or 3m (+t7) de novo beams across 2 GPUs
    v11c._check_deadline(deadline_ts, "optb:stage1_beams")
    t_bm = time.perf_counter()
    q0_p: Path | None = None
    q1_p: Path | None = None
    if "beam_gen" in hk:
        beams_by_model = hk["beam_gen"](cfg, active_mids, deadline_ts=deadline_ts)
    else:
        assert test_pq is not None and optb_paths is not None and fm_src_dir is not None
        q0_p, q1_p, _, _ = split_queries_parquet_lpt(test_pq, active_mids, pol_meta or {}, wdir)
        beams_by_model = generate_optb_beams_2gpu(
            optb_paths["beam_specs"],
            optb_paths["vocab_p"],
            optb_paths["ws_py"],
            fm_src_dir,
            q0_p,
            q1_p,
            n_gpus,
            wdir,
            beams=cfg.beams,
            group=cfg.group,
            deadline_ts=deadline_ts,
        )
    dt_beams = time.perf_counter() - t_bm

    # 1b. Optional Addendum 162 Per-Acquisition 40M beams (--joint 0 --acquisitions 6 --beams 32)
    peracq_by_model: dict[str, dict[str, list[str]]] = {}
    dt_pa_beams = 0.0
    if cfg.peracq_models:
        v11c._check_deadline(deadline_ts, "optb:stage1_peracq_beams")
        t_pa = time.perf_counter()
        if "peracq_beam_gen" in hk:
            peracq_by_model = hk["peracq_beam_gen"](cfg, active_mids, deadline_ts=deadline_ts)
        else:
            assert test_pq is not None and optb_paths is not None and fm_src_dir is not None
            assert q0_p is not None and q1_p is not None
            peracq_by_model = generate_optb_beams_2gpu(
                optb_paths["peracq_specs"],
                optb_paths["vocab_p"],
                optb_paths["ws_py"],
                fm_src_dir,
                q0_p,
                q1_p,
                n_gpus,
                wdir,
                beams=cfg.peracq_beams,
                group=cfg.group,
                mode="peracq",
                acquisitions=cfg.peracq_acquisitions,
                keep=cfg.peracq_keep,
                deadline_ts=deadline_ts,
            )
        dt_pa_beams = time.perf_counter() - t_pa

    # 2. Strict novelty deduplication (base v13_keys excluded!) + Stage-0 0.0s-GPU PB6311(+RRF joint / pure-PB per-acq) shortlist
    v11c._check_deadline(deadline_ts, "optb:stage0_shortlist")
    base_v13_by_mol = {m: set(optb_base_cache[m]["base_v13_keys"]) for m in active_mids}
    dedup_by_mol = dedup_and_rrf_new_beams(beams_by_model, base_v13_by_mol, key_fn, rrf_k=6.0)
    dedup_pa_by_mol: dict[str, list[dict[str, Any]]] = {}
    if peracq_by_model:
        dedup_pa_by_mol = dedup_and_rrf_new_beams(peracq_by_model, base_v13_by_mol, key_fn, rrf_k=10.0)
        # Preserve exact joint representative SMILES when a v13_key exists in both joint and per-acq
        for m in active_mids:
            j_smi_by_vk = {str(c["v13_key"]): str(c["smiles"]) for c in (dedup_by_mol.get(m) or ())}
            for c in (dedup_pa_by_mol.get(m) or ()):
                vk_c = str(c["v13_key"])
                if vk_c in j_smi_by_vk:
                    c["smiles"] = j_smi_by_vk[vk_c]

    # Extend smi_to_fp ONLY for novel beam SMILES missing from base cache
    missing_smis = sorted({
        str(c["smiles"])
        for src_d in (dedup_by_mol, dedup_pa_by_mol)
        for cands in src_d.values()
        for c in cands
        if str(c["smiles"]) not in smi_to_fp
    })
    if missing_smis:
        fp_new_mat, fp_new_ok = v11c._compute_fp6311_from_smiles(missing_smis)
        for idx_s, s_nm in enumerate(missing_smis):
            if fp_new_ok[idx_s]:
                smi_to_fp[s_nm] = fp_new_mat[idx_s].astype(np.float32)

    pb_ens_map: dict[tuple[str, str], float] = {}
    for m in active_mids:
        seen_pb_s: set[str] = set()
        smis_m: list[str] = []
        for src_d in (dedup_by_mol, dedup_pa_by_mol):
            for c in (src_d.get(m) or ()):
                s_c = str(c["smiles"])
                if s_c not in seen_pb_s:
                    seen_pb_s.add(s_c)
                    smis_m.append(s_c)
        if not smis_m or m not in z_pk_by_m or m not in z_dr_by_m:
            continue
        zp = z_pk_by_m[m]
        zd = z_dr_by_m[m]
        zf2 = z_fp2_by_m.get(m) if z_fp2_by_m else None
        z_ens = (zp + zd + zf2) / 3.0 if zf2 is not None else 0.5 * (zp + zd)
        B_d = np.zeros((len(smis_m), len(z_ens)), dtype=np.float32)
        for j, s_c in enumerate(smis_m):
            fpv = smi_to_fp.get(s_c)
            if fpv is not None and len(fpv) == len(z_ens):
                B_d[j] = fpv
        sc_pb = (B_d @ z_ens).astype(np.float64)
        for j, s_c in enumerate(smis_m):
            pb_ens_map[(m, s_c)] = float(sc_pb[j])

    shortlist_by_mol = shortlist_new_beams_stage0(dedup_by_mol, pb_ens_map, sel_cap=16, rrf_cap=12)
    n_pa_shortlist_added = 0
    if dedup_pa_by_mol:
        shortlist_by_mol, n_pa_shortlist_added = merge_stage0_with_peracq(
            shortlist_by_mol,
            dedup_by_mol,
            dedup_pa_by_mol,
            pb_ens_map,
            active_mids,
            pb_cap=cfg.peracq_stage0_pb_cap,
        )
    short_rows = [
        {"molecule_id": m, "smiles": str(c["smiles"])}
        for m in active_mids
        for c in (shortlist_by_mol.get(m) or [])
    ]
    short_df = pd.DataFrame(short_rows, columns=["molecule_id", "smiles"]).drop_duplicates().reset_index(drop=True)
    n_shortlist = int(len(short_df))

    if n_shortlist == 0:
        return {m: list(v) for m, v in base_unlocked_out_by_m.items()}, {
            "optb_status": "noop_zero_novel",
            "optb_preset": cfg.name,
            "optb_dt_s": round(time.perf_counter() - t0, 2),
        }

    # 3. Stage-1 Scoring on ONLY the ~21-cand/mol Stage-0 shortlist
    v11c._check_deadline(deadline_ts, "optb:stage1_filter")
    t_s1f = time.perf_counter()

    # 3a. M4K on shortlist in ~0.1s CPU (0.0s GPU!) using Stage-5c cached prob vectors
    m4k_short_map: dict[tuple[str, str], np.ndarray] = {}
    if m4k_prob_maps and m4k_prob_maps.get("cfp") and m4k_prob_maps.get("pkfp") and m4k_prob_maps.get("ens"):
        m4k_short_map = score_m4k_from_cached_probs(
            short_df, m4k_prob_maps["cfp"], m4k_prob_maps["pkfp"], m4k_prob_maps["ens"], smi_to_fp,
        )
    elif "score_m4k" in hk:
        m4k_short_map = hk["score_m4k"](short_df, deadline_ts=deadline_ts)
    m4_idx = {c: i for i, c in enumerate(v11c.M4K_RAW_COLS)}
    cfp_bce_map = {k: float(v[m4_idx["m4k_cfp_bce"]]) for k, v in m4k_short_map.items()}
    pkfp_bce_map = {k: float(v[m4_idx["m4k_pkfp_bce"]]) for k, v in m4k_short_map.items()}

    # 3b. MIST-only on shortlist (reused via cached_df in Stage-2 Stage-B so MIST runs ONCE!)
    if "score_mist" in hk:
        mist_sb_map = hk["score_mist"](short_df, deadline_ts=deadline_ts)
    else:
        assert test_pq is not None
        mist_sb_map = v11c._score_stageb_symm_5fold(
            short_df,
            test_pq,
            list(extra_sb_sys_paths or []),
            require_5f=True,
            deadline_ts=deadline_ts,
            only_families=("mist_timstof",),
        )
    sb_idx = {c: i for i, c in enumerate(v11c.STAGEB_RAW_COLS)}
    # Guard MIST 0.0 unscored sentinel (MIST BCE is strictly < 0 whenever genuinely scored!)
    mist_bce_map = {
        k: (
            float(v[sb_idx["mist_bce"]])
            if (np.isfinite(v[sb_idx["mist_bce"]]) and float(v[sb_idx["mist_bce"]]) < -1e-9)
            else float("nan")
        )
        for k, v in mist_sb_map.items()
    }

    # 3c. FIORA-v2 on shortlist (for mf_fiora, mf_fiora_norrf & mf_dir2)
    fiora_new_map: dict[tuple[str, str], float] = {}
    if cfg.stage1_filter in ("mf_fiora", "mf_fiora_norrf", "mf_dir2"):
        short_unions = {
            m: {str(c["v13_key"]): [str(c["smiles"])] for c in (shortlist_by_mol.get(m) or [])}
            for m in active_mids
            if shortlist_by_mol.get(m)
        }
        if "score_fiora" in hk:
            fiora_new_map = hk["score_fiora"](short_unions, deadline_ts=deadline_ts)
        else:
            assert fiora_inf is not None and fv_mod is not None and fiora_use is not None and raw_specs is not None
            fiora_new_map = v11c._score_fiora_2gpu(
                fiora_inf, fv_mod, fiora_use, dict(raw_specs), short_unions, sorted(short_unions.keys()),
                max_specs=12, deadline_ts=deadline_ts,
            )

    # 3d. Dir2 (+ optional Dir4) on shortlist ONLY when stage1_filter == "mf_dir2" (`B5`)
    dir2_new_map: dict[tuple[str, str], float] = {}
    dir4_new_map: dict[tuple[str, str], float] = {}
    use_dir2 = bool(manifest.get("use_dreams_isorank_v2", False))
    use_dir4 = bool(manifest.get("use_dreams_isorank_v4", False))
    if cfg.stage1_filter == "mf_dir2" and (use_dir2 or use_dir4):
        short_reps = {
            m: [(str(c["v13_key"]), str(c["smiles"])) for c in (shortlist_by_mol.get(m) or [])]
            for m in active_mids
            if shortlist_by_mol.get(m)
        }
        if "score_dir2_dir4" in hk:
            dir2_new_map, dir4_new_map = hk["score_dir2_dir4"](short_reps, deadline_ts=deadline_ts)
        elif use_dir4:
            assert dreams_use is not None and dir4_use is not None and raw_specs is not None
            dir2_new_map, dir4_new_map = v11c._score_dir2_dir4_shared_2gpu(
                dreams_use, (dir2_use if use_dir2 else None), dir4_use,
                raw_specs, short_reps, smi_to_fp, vc_mod,
                folds=(0, 1, 2, 3, 4), dir4_tag=dir4_tag, deadline_ts=deadline_ts,
            )
        else:
            import clean_dreams_isorank_v2_infer as dir2_inf
            assert dreams_use is not None and dir2_use is not None and raw_specs is not None
            dir2_new_map = v11c._score_dir_ensemble_2gpu(
                dir2_inf.score_dreams_isorank_v2_ensemble,
                dreams_use, dir2_use, dict(raw_specs), short_reps, smi_to_fp, vc_mod,
                folds=(0, 1, 2, 3, 4), deadline_ts=deadline_ts, stage_name="optb_dir2",
            )

    sel_by_mol = filter_new_beams_stage1(
        shortlist_by_mol,
        pb_ens_map=pb_ens_map,
        cfp_bce_map=cfp_bce_map,
        pkfp_bce_map=pkfp_bce_map,
        mist_bce_map=mist_bce_map,
        fiora_map=fiora_new_map,
        dir2_map=dir2_new_map,
        filter_mode=cfg.stage1_filter,
        top_k=cfg.rk_cap,
    )
    dt_stage1 = time.perf_counter() - t_s1f

    sel_rows = [
        {"molecule_id": m, "smiles": str(c["smiles"])}
        for m in active_mids
        for c in (sel_by_mol.get(m) or [])
    ]
    sel_df = pd.DataFrame(sel_rows, columns=["molecule_id", "smiles"]).drop_duplicates().reset_index(drop=True)
    sel_reps = {
        m: [(str(c["v13_key"]), str(c["smiles"])) for c in (sel_by_mol.get(m) or [])]
        for m in active_mids
        if sel_by_mol.get(m)
    }
    pool_new_by_m = {m: [str(c["smiles"]) for c in (sel_by_mol.get(m) or [])] for m in active_mids if sel_by_mol.get(m)}
    n_selected = int(len(sel_df))

    # 4. Stage-2 Full Symmetric Scoring on ONLY top-K (`K=8` B6, `K=12` B5) new beams
    v11c._check_deadline(deadline_ts, "optb:stage2_r316")
    t_s2 = time.perf_counter()

    # 4a. Exact 1050k full 316M scoring
    if "score_316m" in hk:
        exact_1050k_new = hk["score_316m"](pool_new_by_m, deadline_ts=deadline_ts)
    else:
        assert optb_paths is not None and fm_src_dir is not None and q0_p is not None and q1_p is not None
        exact_1050k_new = score_316m_exact_1050k_2gpu(
            optb_paths["r316_ck"],
            optb_paths["tchr_ck"],
            optb_paths["vocab_p"],
            optb_paths["ws_py"],
            fm_src_dir,
            q0_p,
            q1_p,
            pool_new_by_m,
            n_gpus,
            wdir,
            deadline_ts=deadline_ts,
            expected_n_spec_by_mol=expected_n_spec_by_mol,
        )

    # 4b. FIORA-v2 on top-K if Stage-1 was pb0ms
    if not fiora_new_map and sel_reps:
        sel_unions = {m: {vk: [s] for vk, s in reps} for m, reps in sel_reps.items()}
        if "score_fiora" in hk:
            fiora_new_map = hk["score_fiora"](sel_unions, deadline_ts=deadline_ts)
        else:
            assert fiora_inf is not None and fv_mod is not None and fiora_use is not None and raw_specs is not None
            fiora_new_map = v11c._score_fiora_2gpu(
                fiora_inf, fv_mod, fiora_use, dict(raw_specs), sel_unions, sorted(sel_unions.keys()),
                max_specs=12, deadline_ts=deadline_ts,
            )

    # 4c. Dir2 (+ optional Dir4) on top-K if not yet scored in Stage-1 (`B6` scores Dir2 on ONLY K=8!)
    if (use_dir2 or use_dir4) and sel_reps and (not dir2_new_map and not dir4_new_map):
        v11c._check_deadline(deadline_ts, "optb:stage2_dir2")
        if "score_dir2_dir4" in hk:
            dir2_new_map, dir4_new_map = hk["score_dir2_dir4"](sel_reps, deadline_ts=deadline_ts)
        elif use_dir4:
            assert dreams_use is not None and dir4_use is not None and raw_specs is not None
            dir2_new_map, dir4_new_map = v11c._score_dir2_dir4_shared_2gpu(
                dreams_use, (dir2_use if use_dir2 else None), dir4_use,
                raw_specs, sel_reps, smi_to_fp, vc_mod,
                folds=(0, 1, 2, 3, 4), dir4_tag=dir4_tag, deadline_ts=deadline_ts,
            )
        else:
            import clean_dreams_isorank_v2_infer as dir2_inf
            assert dreams_use is not None and dir2_use is not None and raw_specs is not None
            dir2_new_map = v11c._score_dir_ensemble_2gpu(
                dir2_inf.score_dreams_isorank_v2_ensemble,
                dreams_use, dir2_use, dict(raw_specs), sel_reps, smi_to_fp, vc_mod,
                folds=(0, 1, 2, 3, 4), deadline_ts=deadline_ts, stage_name="optb_dir2",
            )

    # 4d. Stage-B on top-K new beams (reusing MIST from Stage-1 via cached_df; optional base+novel joint FRNet/FragSubstruct!)
    sb_new_map: dict[tuple[str, str], np.ndarray] = {}
    sb_union_base_map: dict[tuple[str, str], np.ndarray] = {}
    use_stageb = bool(manifest.get("use_stageb_symm", False))
    if use_stageb and n_selected > 0:
        v11c._check_deadline(deadline_ts, "optb:stage2_stageb")
        if optb_stageb_base_plus_novel:
            # Round-9 P1 (deeper P1.11): run listwise FRNetClean + FragSubstruct-CrossEnc on base + novel together,
            # reusing all 4 pairwise Stage-B families on base rows + MIST on novel rows via cached_df, then slice novel!
            union_rows: list[dict[str, str]] = []
            cache_rows: list[dict[str, Any]] = []
            reusable_cols = [c for fcols in v11c.STAGEB_REUSABLE_FAMILY_COLS.values() for c in fcols]
            for m_u in active_mids:
                recs_u = sel_by_mol.get(m_u) or []
                if not recs_u:
                    continue
                bc_u = optb_base_cache[m_u]
                b_smis_u = list(bc_u["rep_smis"])
                b_sb_u = bc_u.get("sb_base_raw")
                seen_ms: set[str] = set()
                for bi, bs in enumerate(b_smis_u):
                    if bs in seen_ms:
                        continue
                    seen_ms.add(bs)
                    union_rows.append({"molecule_id": m_u, "smiles": bs})
                    if b_sb_u is not None and bi < len(b_sb_u):
                        crow: dict[str, Any] = {"molecule_id": m_u, "smiles": bs}
                        for rc in reusable_cols:
                            crow[rc] = float(b_sb_u[bi, sb_idx[rc]])
                        cache_rows.append(crow)
                for r_n in recs_u:
                    ns = str(r_n["smiles"])
                    if ns in seen_ms:
                        continue
                    seen_ms.add(ns)
                    union_rows.append({"molecule_id": m_u, "smiles": ns})
                    rv = mist_sb_map.get((m_u, ns))
                    if (
                        rv is not None
                        and np.isfinite(rv[sb_idx["mist_bce"]])
                        and float(rv[sb_idx["mist_bce"]]) < -1e-9
                        and np.isfinite(rv[sb_idx["mist_stan"]])
                    ):
                        crow_n: dict[str, Any] = {rc: float("nan") for rc in reusable_cols}
                        crow_n["molecule_id"] = m_u
                        crow_n["smiles"] = ns
                        crow_n["mist_bce"] = float(rv[sb_idx["mist_bce"]])
                        crow_n["mist_stan"] = float(rv[sb_idx["mist_stan"]])
                        cache_rows.append(crow_n)
            sb_union_df = pd.DataFrame(union_rows, columns=["molecule_id", "smiles"])
            sb_cache_df = pd.DataFrame(cache_rows) if cache_rows else None
            if "score_stageb" in hk:
                sb_all_map = hk["score_stageb"](sb_union_df, cached_df=sb_cache_df, deadline_ts=deadline_ts)
            else:
                assert test_pq is not None
                sb_all_map = v11c._score_stageb_symm_5fold(
                    sb_union_df, test_pq, list(extra_sb_sys_paths or []),
                    require_5f=True, deadline_ts=deadline_ts, cached_df=sb_cache_df,
                )
            sb_union_base_map = sb_all_map
            for m_s, s_s in zip(sel_df["molecule_id"].astype(str), sel_df["smiles"].astype(str)):
                if (m_s, s_s) in sb_all_map:
                    sb_new_map[(m_s, s_s)] = sb_all_map[(m_s, s_s)]
        else:
            mist_cache_rows = []
            for m, s in zip(sel_df["molecule_id"].astype(str), sel_df["smiles"].astype(str)):
                rv = mist_sb_map.get((m, s))
                if (
                    rv is not None
                    and np.isfinite(rv[sb_idx["mist_bce"]])
                    and float(rv[sb_idx["mist_bce"]]) < -1e-9
                    and np.isfinite(rv[sb_idx["mist_stan"]])
                ):
                    mist_cache_rows.append({
                        "molecule_id": m, "smiles": s,
                        "mist_bce": float(rv[sb_idx["mist_bce"]]),
                        "mist_stan": float(rv[sb_idx["mist_stan"]]),
                    })
            mist_cache_df = pd.DataFrame(mist_cache_rows) if mist_cache_rows else None
            if "score_stageb" in hk:
                sb_new_map = hk["score_stageb"](sel_df, cached_df=mist_cache_df, deadline_ts=deadline_ts)
            else:
                assert test_pq is not None
                sb_new_map = v11c._score_stageb_symm_5fold(
                    sel_df, test_pq, list(extra_sb_sys_paths or []),
                    require_5f=True, deadline_ts=deadline_ts, cached_df=mist_cache_df,
                )

    # 4e. 4x Scheme-1 on top-K new beams
    s1_new_maps: dict[str, dict[tuple[str, str], tuple[float, float, int, int]]] = {}
    scheme1_cfg = list(manifest.get("scheme1_models") or [])
    if scheme1_cfg and sel_reps:
        v11c._check_deadline(deadline_ts, "optb:stage2_scheme1")
        if "score_s1" in hk:
            s1_new_maps = hk["score_s1"](sel_reps, deadline_ts=deadline_ts)
        else:
            assert resolved_s1 and optb_paths is not None and test_pq is not None and fm_src_dir is not None
            v11c._score_scheme1_models_2gpu(
                list(resolved_s1),
                optb_paths["vocab_p"],
                test_pq,
                sel_reps,
                fm_src_dir,
                deadline_ts=deadline_ts,
                preloaded_corpus=shared_fm_corpus,
                mol_batch_size=int(scheme1_mol_batch_size),
                out_acc=s1_new_maps,
            )

    # 4f. S2P-v1-Long on top min(s2p_new_k, K) new beams
    #     Supports: (a) w1_only (`compute_w05=False`), (b) full w05 on all new beams,
    #     or (c) training-faithful threshold-matched w05 (`s2p_new_w05_thresh_match=True`, Add.145d:261-279)
    #     which runs w05 ONLY on new beams whose base-anchored prelim reaches the base top-K threshold!
    s2p_new_map: dict[tuple[str, str], tuple[float, ...]] = {}
    s2p_w05_allow_new: dict[str, set[str]] | None = None
    n_s2p_w05_new_qual = 0
    use_s2p = bool(manifest.get("use_s2pv1", False))
    if use_s2p and sel_by_mol:
        v11c._check_deadline(deadline_ts, "optb:stage2_s2p")
        need_s2p_new = {
            m: {str(c["smiles"]) for c in (sel_by_mol.get(m) or [])[: int(cfg.s2p_new_k)]}
            for m in active_mids
            if sel_by_mol.get(m)
        }
        want_w05_new = not cfg.s2p_new_w1_only
        if want_w05_new and cfg.s2p_new_w05_thresh_match and cfg.s2p_w05_top_k is not None:
            s2p_w05_allow_new = {}
            k_thr = int(cfg.s2p_w05_top_k)
            for m_w, smis_w in need_s2p_new.items():
                bc_w = optb_base_cache[m_w]
                bf_w = bc_w["base_feat_d"]
                bn_w = len(bc_w["rep_smis"])
                if bn_w <= 0 or k_thr <= 0:
                    s2p_w05_allow_new[m_w] = set()
                    continue
                b_p2, b_s2, _ = bc_w["raw_base_1050k"]
                smis_l = sorted(smis_w)
                n_p2_w = np.array([exact_1050k_new.get((m_w, s), (np.nan, np.nan, np.nan))[0] for s in smis_l], dtype=np.float64)
                n_s2_w = np.array([exact_1050k_new.get((m_w, s), (np.nan, np.nan, np.nan))[1] for s in smis_l], dtype=np.float64)
                n_fi_w = np.nan_to_num(np.array([fiora_new_map.get((m_w, s), 0.0) for s in smis_l], dtype=np.float64), nan=0.0)
                # Exact expanded-feature parity (Astra Round-7 P1.5 + Neon Round-9 P2 clip=3.5/FIORA NaN):
                clip_w = 3.5 if optb_clip_35_fiora_finite else 4.0
                b_p2z_w = np.asarray(bf_w["fm_p2s_z"], dtype=np.float64)
                b_s2z_w = np.asarray(bf_w["fm_s2p_z"], dtype=np.float64)
                b_fiz_w = np.asarray(bf_w["fiora_z"], dtype=np.float64)
                b_dbz_w = np.asarray(bf_w["db_score_z"], dtype=np.float64)
                n_p2z_w = anchor_1050k_to_base_z(b_p2, b_p2z_w, n_p2_w, clip=clip_w)
                n_s2z_w = anchor_1050k_to_base_z(b_s2, b_s2z_w, n_s2_w, clip=clip_w)
                if optb_clip_35_fiora_finite:
                    b_fi_w = np.asarray(bc_w.get("fiora_base_raw") if bc_w.get("fiora_base_raw") is not None else bf_w["fiora_raw"], dtype=np.float64)
                    n_fi_raw_w = np.array([fiora_new_map.get((m_w, s), np.nan) for s in smis_l], dtype=np.float64)
                    b_fin_w = np.isfinite(b_fi_w)
                    n_fin_w = np.isfinite(n_fi_raw_w)
                    fi_mu_w = float(np.mean(b_fi_w[b_fin_w])) if b_fin_w.any() else 0.0
                    fi_sd_w = float(np.std(b_fi_w[b_fin_w])) if b_fin_w.any() else 0.0
                    n_fiz_w = np.zeros(len(smis_l), dtype=np.float64)
                    if fi_sd_w > 1e-9 and n_fin_w.any():
                        n_fiz_w[n_fin_w] = np.clip((n_fi_raw_w[n_fin_w] - fi_mu_w) / fi_sd_w, -3.5, 3.5)
                else:
                    b_fi_w = np.asarray(bf_w["fiora_raw"], dtype=np.float64)
                    fi_mu_w, fi_sd_w = float(np.mean(b_fi_w)), float(np.std(b_fi_w))
                    n_fiz_w = np.clip((n_fi_w - fi_mu_w) / fi_sd_w, -4.0, 4.0) if fi_sd_w > 1e-9 else np.zeros(len(smis_l), dtype=np.float64)
                b_db_w = np.asarray(bf_w["db_score"], dtype=np.float64)
                db_mu_w, db_sd_w = float(np.mean(b_db_w)), float(np.std(b_db_w))
                n_dbz_w = np.clip((np.zeros(len(smis_l), dtype=np.float64) - db_mu_w) / db_sd_w, -4.0, 4.0) if db_sd_w > 1e-9 else np.zeros(len(smis_l), dtype=np.float64)
                pr_b_w = b_p2z_w + 1.5 * b_s2z_w + b_fiz_w + 0.5 * b_dbz_w
                pr_n_w = n_p2z_w + 1.5 * n_s2z_w + n_fiz_w + 0.5 * n_dbz_w
                ord_bw = np.argsort(-pr_b_w, kind="stable")[: min(k_thr, bn_w)]
                thr_w = float(pr_b_w[ord_bw[-1]])
                qual = {smis_l[jj] for jj in range(len(smis_l)) if float(pr_n_w[jj]) >= thr_w}
                s2p_w05_allow_new[m_w] = qual
                n_s2p_w05_new_qual += len(qual)
            if n_s2p_w05_new_qual == 0:
                want_w05_new = False
        if "score_s2p_w1" in hk:
            try:
                s2p_new_map = hk["score_s2p_w1"](
                    need_s2p_new, compute_w05=want_w05_new, w05_allow_by_mol=s2p_w05_allow_new, deadline_ts=deadline_ts
                )
            except TypeError:
                s2p_new_map = hk["score_s2p_w1"](need_s2p_new, compute_w05=want_w05_new, deadline_ts=deadline_ts)
        else:
            assert optb_paths is not None and s2p_lora_ckpts and test_pq is not None and fm_src_dir is not None
            from casmi import spectrum_likelihood as _sl_s2p, tokens2 as _t2_s2p
            s2p_tc: dict[str, tuple[str | None, float | None]] = {}
            for smi in sorted({s for ss_m in need_s2p_new.values() for s in ss_m}):
                mol = Chem.MolFromSmiles(smi)
                flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else ""
                txt = _sl_s2p.structure_text(flat, "smiles:formula") if flat else None
                mass = _sl_s2p.neutral_mass_of(txt) if txt else None
                if not txt or _t2_s2p.structure_tokens(txt) is None or mass is None:
                    txt, mass = None, None
                s2p_tc[smi] = (txt, mass)
            fm_kw = dict(
                max_acq=6,
                compute_w05=want_w05_new,
                w05_allow_by_mol=s2p_w05_allow_new,
                tokens_per_pass=int(s2p_tokens_per_pass),
                max_batch=int(s2p_max_batch),
                p2s_lora_ckpts=None,
                masses_fallback=dict(masses or {}),
                deadline_ts=deadline_ts,
                preloaded_corpus=shared_fm_corpus,
                text_cache=s2p_tc,
            )
            if n_gpus >= 2 and len(need_s2p_new) >= 2:
                lpt_s2p = [
                    (m, float(len(ss_m)) * float(min(6, max(1, int((pol_meta or {}).get(m, (0, 0, 0, 1))[3])))))
                    for m, ss_m in need_s2p_new.items()
                ]
                b0, b1 = v11c._lpt_balance_2way(lpt_s2p)
                m0 = {m: need_s2p_new[m] for m in b0}
                m1 = {m: need_s2p_new[m] for m in b1}
                with ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(
                        v11c._score_s2p_5fold_gpu,
                        optb_paths["r316_ck"], optb_paths["tchr_ck"], optb_paths["vocab_p"],
                        list(s2p_lora_ckpts), test_pq, m0, fm_src_dir, device_str="cuda:0", **fm_kw,
                    )
                    f1 = ex.submit(
                        v11c._score_s2p_5fold_gpu,
                        optb_paths["r316_ck"], optb_paths["tchr_ck"], optb_paths["vocab_p"],
                        list(s2p_lora_ckpts), test_pq, m1, fm_src_dir, device_str="cuda:1", **fm_kw,
                    )
                    s0, _ = f0.result()
                    s1, _ = f1.result()
                    s2p_new_map.update(s0)
                    s2p_new_map.update(s1)
            else:
                s2p_new_map, _ = v11c._score_s2p_5fold_gpu(
                    optb_paths["r316_ck"], optb_paths["tchr_ck"], optb_paths["vocab_p"],
                    list(s2p_lora_ckpts), test_pq, need_s2p_new, fm_src_dir,
                    device_str=("cuda:0" if torch.cuda.is_available() else "cpu"), **fm_kw,
                )
    dt_stage2 = time.perf_counter() - t_s2

    # 5. Per-molecule Base-Anchored Features + Zero-C2-Dilution Routing (+ Optional Zero-GPU Multi-Arm Ensemble & KEEP1 ErtlNP)
    v11c._check_deadline(deadline_ts, "optb:stage5_scoring")
    pl16_cols = list(manifest.get("pl16_cols") or []) if bool(manifest.get("use_pl16", False)) else None
    pl16_w = np.asarray(manifest.get("pl16_weights") or [], dtype=np.float64) if pl16_cols else None
    use_h3_exp = h3_exp_bst if (cfg.head_c3_mode == "RetH3" and h3_exp_bst is not None) else None
    use_c3_cols = c3_exp_feature_cols if use_h3_exp is not None else None

    primary_w = 1.0
    extra_ens_arms: list[dict[str, Any]] = []
    if optb_ensemble_specs:
        assert optb_art_root is not None, "optb_art_root required when optb_ensemble_specs is set"
        prim_name = str(manifest.get("arm") or manifest.get("name") or "")
        w_sum = 0.0
        found_prim = False
        for sp_i, sp in enumerate(optb_ensemble_specs):
            anm = str(sp["arm"])
            wt = float(sp["weight"])
            w_sum += wt
            if (not found_prim) and (sp_i == 0 or anm == prim_name):
                primary_w = wt
                found_prim = True
            else:
                extra_ens_arms.append(
                    load_optb_ensemble_arm(Path(optb_art_root) / anm, wt, reth3_subdir=optb_reth3_subdir)
                )
        assert abs(w_sum - 1.0) < 1e-5, f"optb_ensemble_arms weights must sum to 1.0, got {w_sum}"
        print(
            f"[v11d-OptB-Ens] Loaded {1 + len(extra_ens_arms)}-way Option B ensemble: "
            f"primary={primary_w:.2f} + {[(a['arm_name'], a['weight']) for a in extra_ens_arms]}",
            flush=True,
        )

    ertl_alpha = float(optb_keep1_ertl_alpha)
    ertl_clip = float(optb_keep1_ertl_clip)
    ertl_active = False
    ertl_map: dict[str, float] = {}
    if ertl_alpha != 0.0:
        t_er = time.perf_counter()
        all_er_smis: set[str] = set()
        for m_er in active_mids:
            all_er_smis.update(str(s) for s in optb_base_cache[m_er]["rep_smis"])
            for r_er in (sel_by_mol.get(m_er) or []):
                all_er_smis.add(str(r_er["smiles"]))
        ertl_map, ertl_active = _compute_ertl_npscore_map(sorted(all_er_smis))
        print(
            f"[v11d-ErtlNP] active={ertl_active} alpha={ertl_alpha:+.2f} scored={len(ertl_map)} unique SMILES in {time.perf_counter()-t_er:.2f}s",
            flush=True,
        )

    optb_out_by_m: dict[str, list[str]] = {m: list(v) for m, v in base_unlocked_out_by_m.items()}
    max_base_diff_all = 0.0
    max_p2_new_all = 0.0
    n_mols_with_new = 0
    n_mols_changed = 0
    n_r1_changed = 0
    n_new_in_top25 = 0
    n_pa_selected = sum(
        1 for m_s in active_mids for c_s in (sel_by_mol.get(m_s) or ())
        if bool(c_s.get("from_peracq", False)) and not bool(c_s.get("from_joint", True))
    )
    n_pa_in_top25 = 0
    n_ertl_changed = 0
    ertl_r1_ok = True
    n_sel_r1_triggered = 0
    sel_r1_active = bool(optb_use_selective_r1) and float(optb_selective_r1_delta) > 0.0
    score_all_mols = bool(extra_ens_arms) or (ertl_active and ertl_alpha != 0.0) or sel_r1_active

    for mol_idx_s5, m in enumerate(active_mids):
        if (mol_idx_s5 & 15) == 0:
            v11c._check_deadline(deadline_ts, "optb:stage5_emit")
        new_recs = sel_by_mol.get(m) or []
        if (not new_recs) and (not score_all_mols):
            continue
        bc = optb_base_cache[m]
        base_smis = list(bc["rep_smis"])
        base_n = len(base_smis)
        if not new_recs:
            new_smis = []
            b_out = dict(bc["base_feat_d"])
            exp_fd = dict(bc["base_feat_d"])
            exp_fd["in_new_bm"] = np.zeros(base_n, dtype=np.float32)
            bn = base_n
        else:
            n_mols_with_new += 1
            n_new = len(new_recs)
            new_smis = [str(r["smiles"]) for r in new_recs]
            K_tot = base_n + n_new

            n_p2s_raw = np.array([exact_1050k_new.get((m, s), (np.nan, np.nan, np.nan))[0] for s in new_smis], dtype=np.float64)
            n_s2p_raw = np.array([exact_1050k_new.get((m, s), (np.nan, np.nan, np.nan))[1] for s in new_smis], dtype=np.float64)
            n_s2pf_raw = np.array([exact_1050k_new.get((m, s), (np.nan, np.nan, np.nan))[2] for s in new_smis], dtype=np.float64)
            n_fi_raw = np.array([fiora_new_map.get((m, s), 0.0) for s in new_smis], dtype=np.float64)

            fp_dim = bc["B_mat_base"].shape[1]
            B_new = np.zeros((n_new, fp_dim), dtype=np.float32)
            for j, s in enumerate(new_smis):
                fpv = smi_to_fp.get(s)
                if fpv is not None and len(fpv) == fp_dim:
                    B_new[j] = fpv

            # Concatenate base + new raw arrays for S2P, Stage-B, M4K, Dir2, Dir4, Scheme-1
            s2p_full_tup = None
            s2p_val_w05_full = None
            if use_s2p and bc.get("s2p_base_raw") is not None:
                b_val, b_vw05, b_lora, b_del, b_w05, b_dw05 = bc["s2p_base_raw"]
                n_val = np.zeros(n_new, dtype=bool)
                n_vw05 = np.zeros(n_new, dtype=bool)
                n_lora = np.zeros(n_new, dtype=np.float64)
                n_del = np.zeros(n_new, dtype=np.float64)
                n_w05 = np.zeros(n_new, dtype=np.float64)
                n_dw05 = np.zeros(n_new, dtype=np.float64)
                for j, s in enumerate(new_smis):
                    tv = s2p_new_map.get((m, s))
                    if tv is None:
                        continue
                    if len(tv) == 5:
                        _, v_lora, v_del, v_w05, v_dw05 = tv
                    else:
                        v_lora, v_del, v_w05, v_dw05 = tv
                    if np.isfinite(v_lora) and np.isfinite(v_del):
                        n_val[j] = True
                        n_lora[j], n_del[j] = float(v_lora), float(v_del)
                        allow_w05_j = (s2p_w05_allow_new is None) or (s in s2p_w05_allow_new.get(m, ()))
                        if (not cfg.s2p_new_w1_only) and allow_w05_j and np.isfinite(v_w05) and np.isfinite(v_dw05):
                            n_vw05[j] = True
                            n_w05[j], n_dw05[j] = float(v_w05), float(v_dw05)
                s2p_full_tup = (
                    np.concatenate([b_val, n_val]),
                    np.concatenate([b_lora, n_lora]),
                    np.concatenate([b_del, n_del]),
                    np.concatenate([b_w05, n_w05]),
                    np.concatenate([b_dw05, n_dw05]),
                )
                s2p_val_w05_full = np.concatenate([b_vw05, n_vw05])

            sb_full = None
            if use_stageb and bc.get("sb_base_raw") is not None:
                b_sb_anc = np.asarray(bc["sb_base_raw"], dtype=np.float64).copy()
                if optb_stageb_base_plus_novel and sb_union_base_map:
                    for bi, bs in enumerate(base_smis):
                        rv_b = sb_union_base_map.get((m, bs))
                        if rv_b is not None:
                            for _lc in ("frnet_score", "fsub_list", "fsub_sym", "fsub_match"):
                                _li = sb_idx[_lc]
                                if np.isfinite(rv_b[_li]):
                                    b_sb_anc[bi, _li] = float(rv_b[_li])
                n_sb = np.full((n_new, len(v11c.STAGEB_RAW_COLS)), np.nan, dtype=np.float64)
                for j, s in enumerate(new_smis):
                    rv = sb_new_map.get((m, s))
                    if rv is not None:
                        n_sb[j] = rv
                sb_full = np.vstack([b_sb_anc, n_sb])

            m4k_full = None
            if bool(manifest.get("use_m4k_symm", False)) and bc.get("m4k_base_raw") is not None:
                n_m4 = np.full((n_new, len(v11c.M4K_RAW_COLS)), np.nan, dtype=np.float64)
                for j, s in enumerate(new_smis):
                    rv = m4k_short_map.get((m, s))
                    if rv is not None:
                        n_m4[j] = rv
                m4k_full = np.vstack([bc["m4k_base_raw"], n_m4])

            dir2_full = None
            if use_dir2 and bc.get("dir2_base_raw") is not None:
                n_d2 = np.array([dir2_new_map.get((m, s), np.nan) for s in new_smis], dtype=np.float64)
                dir2_full = np.concatenate([bc["dir2_base_raw"], n_d2])

            dir4_full = None
            if use_dir4 and bc.get("dir4_base_raw") is not None:
                n_d4 = np.array([dir4_new_map.get((m, s), np.nan) for s in new_smis], dtype=np.float64)
                dir4_full = np.concatenate([bc["dir4_base_raw"], n_d4])

            s1_full_by_pref = None
            if scheme1_cfg and bc.get("s1_base_raw") is not None:
                s1_full_by_pref = {}
                for ent in scheme1_cfg:
                    pref = str(ent["prefix"])
                    bp2, bs2, btl, bsn = bc["s1_base_raw"][pref]
                    sm_p = s1_new_maps.get(pref) or {}
                    np2 = np.full(n_new, np.nan, dtype=np.float64)
                    ns2 = np.full(n_new, np.nan, dtype=np.float64)
                    ntl = np.zeros(n_new, dtype=np.int32)
                    nsn = np.zeros(n_new, dtype=np.int32)
                    for j, s in enumerate(new_smis):
                        v1 = sm_p.get((m, s))
                        if v1 is not None:
                            np2[j], ns2[j], ntl[j], nsn[j] = v1
                    s1_full_by_pref[pref] = (
                        np.concatenate([bp2, np2]),
                        np.concatenate([bs2, ns2]),
                        np.concatenate([btl, ntl]),
                        np.concatenate([bsn, nsn]),
                    )

            b_out, exp_fd, bn = build_zero_dilution_molecule_features(
                bc["base_feat_d"],
                base_smis,
                new_recs,
                raw_base_1050k=bc["raw_base_1050k"],
                raw_new_1050k=(n_p2s_raw, n_s2p_raw, n_s2pf_raw),
                raw_new_fiora=(
                    np.array([fiora_new_map.get((m, s), np.nan) for s in new_smis], dtype=np.float64)
                    if optb_clip_35_fiora_finite else n_fi_raw
                ),
                B_mat_base=bc["B_mat_base"],
                B_mat_new=B_new,
                z_pk=z_pk_by_m.get(m, np.zeros(6311, dtype=np.float32)),
                z_dr=z_dr_by_m.get(m, np.zeros(6311, dtype=np.float32)),
                z_fp2=(z_fp2_by_m.get(m) if z_fp2_by_m else None),
                s2p_raw_full=s2p_full_tup,
                s2p_val_w05_full=s2p_val_w05_full,
                sb_raw_full=sb_full,
                m4k_raw_full=m4k_full,
                dir2_raw_full=dir2_full,
                dir4_raw_full=dir4_full,
                s1_raw_full_by_pref=s1_full_by_pref,
                pl16_cols=pl16_cols,
                pl16_w=pl16_w,
                truthful_l11=cfg.truthful_l11,
                s2p_w05_top_k=cfg.s2p_w05_top_k,
                raw_base_fiora=bc.get("fiora_base_raw"),
                mask_stageb_zero_sentinels=bool(mask_stageb_zero_sentinels),
                clip_35_fiora_finite=bool(optb_clip_35_fiora_finite),
            )

        precomp_map = bc.get("precomp_base_parts") or {}
        ord_i, sc_prim, _, diag = score_zero_dilution_optb_molecule(
            b_out, exp_fd, bn, manifest, h2_bst, h3_bst,
            h3_exp_bst=use_h3_exp,
            c3_exp_feature_cols=use_c3_cols,
            gate_shift=eff_gate_shift,
            routing_mode=cfg.routing_mode,
            precomp_base_parts=precomp_map.get("__primary__"),
        )
        max_base_diff_all = max(max_base_diff_all, float(diag["max_base_feat_diff"]))
        max_p2_new_all = max(max_p2_new_all, float(diag["p2_new_max_abs"]))

        arm_diags_for_r1: list[tuple[float, dict[str, Any]]] = [(primary_w if extra_ens_arms else 1.0, diag)]
        if extra_ens_arms:
            blended_sc = primary_w * np.asarray(sc_prim, dtype=np.float64)
            for arm_e in extra_ens_arms:
                be_fd, ee_fd = _recompute_pl_base_anchored(b_out, exp_fd, bn, arm_e["pl16_cols"], arm_e["pl16_w"])
                _, sc_e, _, diag_e = score_zero_dilution_optb_molecule(
                    be_fd, ee_fd, bn, arm_e["manifest"], arm_e["h2_bst"], arm_e["h3_bst"],
                    h3_exp_bst=arm_e["h3_exp_bst"],
                    c3_exp_feature_cols=arm_e["c3_exp_feature_cols"],
                    gate_shift=eff_gate_shift,
                    routing_mode=cfg.routing_mode,
                    precomp_base_parts=precomp_map.get(str(arm_e["arm_name"])),
                )
                max_base_diff_all = max(max_base_diff_all, float(diag_e["max_base_feat_diff"]))
                max_p2_new_all = max(max_p2_new_all, float(diag_e["p2_new_max_abs"]))
                blended_sc = blended_sc + float(arm_e["weight"]) * np.asarray(sc_e, dtype=np.float64)
                arm_diags_for_r1.append((float(arm_e["weight"]), diag_e))
            ord_i = np.argsort(-blended_sc, kind="stable")
            final_sc = blended_sc
        else:
            final_sc = np.asarray(sc_prim, dtype=np.float64)

        if sel_r1_active:
            ch_gs = float(eff_gate_shift) + float(optb_selective_r1_delta)
            if cfg.routing_mode == "R0":
                # Zero duplicate LightGBM inference: reuse exact cached p2_full, p3_full, p_gate per arm!
                ch_sc = np.zeros_like(final_sc, dtype=np.float64)
                for w_arm, d_arm in arm_diags_for_r1:
                    w_ch = v11c._sig(v11c._logit(float(d_arm["p_gate"])) + ch_gs)
                    ch_sc += float(w_arm) * (w_ch * np.asarray(d_arm["p2_full"], dtype=np.float64) + (1.0 - w_ch) * np.asarray(d_arm["p3_full"], dtype=np.float64))
            else:
                _, sc_prim_ch, _, _ = score_zero_dilution_optb_molecule(
                    b_out, exp_fd, bn, manifest, h2_bst, h3_bst,
                    h3_exp_bst=use_h3_exp,
                    c3_exp_feature_cols=use_c3_cols,
                    gate_shift=ch_gs,
                    routing_mode=cfg.routing_mode,
                )
                if extra_ens_arms:
                    blended_ch = primary_w * np.asarray(sc_prim_ch, dtype=np.float64)
                    for arm_e in extra_ens_arms:
                        be_fd, ee_fd = _recompute_pl_base_anchored(b_out, exp_fd, bn, arm_e["pl16_cols"], arm_e["pl16_w"])
                        _, sc_e_ch, _, _ = score_zero_dilution_optb_molecule(
                            be_fd, ee_fd, bn, arm_e["manifest"], arm_e["h2_bst"], arm_e["h3_bst"],
                            h3_exp_bst=arm_e["h3_exp_bst"],
                            c3_exp_feature_cols=arm_e["c3_exp_feature_cols"],
                            gate_shift=ch_gs,
                            routing_mode=cfg.routing_mode,
                        )
                        blended_ch = blended_ch + float(arm_e["weight"]) * np.asarray(sc_e_ch, dtype=np.float64)
                    ch_sc = blended_ch
                else:
                    ch_sc = np.asarray(sc_prim_ch, dtype=np.float64)
            in_db_full = np.asarray(exp_fd["in_db"], dtype=np.float64) > 0.5
            ord_i, trig_r1 = apply_selective_r1_order(final_sc, ch_sc, in_db_full, is_locked=False)
            if trig_r1:
                n_sel_r1_triggered += 1

        all_smis = base_smis + new_smis
        if ertl_active and ertl_alpha != 0.0:
            r1_before = int(ord_i[0]) if len(ord_i) else -1
            ord_i, ch_er = apply_keep1_ertl_logp_order(ord_i, final_sc, all_smis, ertl_map, ertl_alpha, clip_val=ertl_clip)
            if len(ord_i) and int(ord_i[0]) != r1_before:
                ertl_r1_ok = False
            if ch_er:
                n_ertl_changed += 1

        ranked = [all_smis[int(i)] for i in ord_i]
        tgt_len = len(sub_v4_map[m])
        cand_stream = ranked + list(sub_v4_map[m]) + list(sub_his_map.get(m, []))
        out_smis, seen_s, seen_mk = [], set(), set()
        for s in cand_stream:
            if not s or s in seen_s or Chem.MolFromSmiles(s) is None:
                continue
            mk_s = str(key_fn(s) or "").strip().upper()[:14]
            if mk_s and mk_s in seen_mk:
                continue
            seen_s.add(s)
            if mk_s:
                seen_mk.add(mk_s)
            out_smis.append(s)
            if len(out_smis) == tgt_len:
                break
        if len(out_smis) < tgt_len:
            for s in cand_stream:
                if s and s not in seen_s and Chem.MolFromSmiles(s) is not None:
                    seen_s.add(s)
                    out_smis.append(s)
                    if len(out_smis) == tgt_len:
                        break
        assert len(out_smis) == tgt_len and 1 <= len(out_smis) <= 25
        assert all(tok.strip() and ";" not in tok for tok in out_smis)

        base_out_m = list(base_unlocked_out_by_m[m])
        if out_smis != base_out_m:
            n_mols_changed += 1
        if out_smis[0] != base_out_m[0]:
            n_r1_changed += 1
        new_smi_set = set(new_smis)
        n_new_in_top25 += sum(1 for s in out_smis if s in new_smi_set)
        pa_only_smis = {
            str(r["smiles"]) for r in new_recs
            if bool(r.get("from_peracq", False)) and not bool(r.get("from_joint", True))
        }
        n_pa_in_top25 += sum(1 for s in out_smis if s in pa_only_smis)
        optb_out_by_m[m] = out_smis

    stats = {
        "optb_status": "applied",
        "optb_preset": cfg.name,
        "optb_stage1_filter": str(cfg.stage1_filter),
        "optb_peracq_models": list(cfg.peracq_models),
        "optb_routing": cfg.routing_mode,
        "optb_head_c3_mode": "RetH3" if use_h3_exp is not None else "FrzH3",
        "optb_n_shortlist": n_shortlist,
        "optb_n_peracq_shortlist_added": int(n_pa_shortlist_added),
        "optb_n_new_cands_scored": n_selected,
        "optb_n_peracq_selected": int(n_pa_selected),
        "optb_n_mols_with_new": n_mols_with_new,
        "optb_n_mols_changed": n_mols_changed,
        "optb_n_r1_changed": n_r1_changed,
        "optb_n_new_in_top25": n_new_in_top25,
        "optb_n_peracq_in_top25": int(n_pa_in_top25),
        "optb_max_base_feat_diff": max_base_diff_all,
        "optb_max_p2_new": max_p2_new_all,
        "optb_n_ens_arms": int(1 + len(extra_ens_arms)),
        "optb_ens_weights": [round(primary_w, 4)] + [round(float(a["weight"]), 4) for a in extra_ens_arms],
        "optb_ertl_active": bool(ertl_active and ertl_alpha != 0.0),
        "optb_ertl_alpha": float(ertl_alpha),
        "optb_n_ertl_r2_25_changed": int(n_ertl_changed),
        "optb_ertl_r1_invariance_ok": bool(ertl_r1_ok),
        "optb_selective_r1_active": bool(sel_r1_active),
        "optb_selective_r1_delta": float(optb_selective_r1_delta) if sel_r1_active else 0.0,
        "optb_n_selective_r1_triggered": int(n_sel_r1_triggered),
        "optb_s2p_w05_new_qual": int(n_s2p_w05_new_qual),
        "optb_dt_beams_s": round(dt_beams, 2),
        "optb_dt_peracq_beams_s": round(dt_pa_beams, 2),
        "optb_dt_stage1_s": round(dt_stage1, 2),
        "optb_dt_stage2_s": round(dt_stage2, 2),
        "optb_dt_s": round(time.perf_counter() - t0, 2),
    }
    return optb_out_by_m, stats
