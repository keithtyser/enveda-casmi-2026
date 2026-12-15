#!/usr/bin/env python3
"""Clean-room 5-fold FIORA-v2 bond-cleavage forward-spectrum inference adapter.

Matches `score_fiora_v2_oof961.py` bit-for-bit (<1e-6):
  - Exact fp32 buffer restoration when loading fp16 checkpoints (`fiora_v2_fold*_best_fp16.pt`).
  - Train-matched CE (`ce_ev=-1.0, is_ramp=False`) matching `clean_pack_v4` (`spec_ce_ev=0, spec_is_ramp=0`).
  - Emits exact 11 float32 columns aligned 1:1 with `capped_df` row order:
      fiora_wcos, fiora_ent, fiora_cov, fiora_blend,
      fiora_wcos_z, fiora_ent_z, fiora_cov_z, fiora_blend_z,
      fiora_blend_z_m2, sf_z_fiora, sf_m2_fiora.
  - Zero molecule IDs, InChIKeys, or SMILES printed.
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def _z_arr(x: np.ndarray, clip: float = 3.5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    out = np.zeros(len(x), dtype=np.float32)
    if ok.sum() >= 2:
        sd = float(np.std(x[ok]))
        if sd > 1e-8:
            out[ok] = np.clip((x[ok] - float(np.mean(x[ok]))) / sd, -clip, clip).astype(np.float32)
    return out


def _m2_arr(z: np.ndarray, keys: Sequence[str] | None = None) -> np.ndarray:
    """Margin vs best other row (distinct key when supplied)."""
    n = len(z)
    out = np.zeros(n, dtype=np.float32)
    if n < 2:
        return out
    zf = np.asarray(z, dtype=np.float64)
    ord_i = np.argsort(-zf, kind="stable")
    if keys is None:
        top0, top1 = int(ord_i[0]), int(ord_i[1])
        v0, v1 = zf[top0], zf[top1]
        for i in range(n):
            out[i] = float(zf[i] - (v1 if i == top0 else v0))
        return out
    top_k = keys[int(ord_i[0])]
    v0 = zf[int(ord_i[0])]
    v_other = v0
    found = False
    for idx in ord_i[1:]:
        if keys[int(idx)] != top_k:
            v_other = zf[int(idx)]
            found = True
            break
    if not found:
        return out
    for i in range(n):
        out[i] = float(zf[i] - (v_other if keys[i] == top_k else v0))
    return out


def discover_fiora_v2_dir(explicit: Path | str | None = None, tag: str = "best") -> Path | None:
    """Locate directory holding `fiora_v2_fold[0-4]_{tag}_fp16.pt`."""
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_d = os.environ.get("CASMI_FIORA_V2_DIR", "").strip()
    if env_d:
        cands.append(Path(env_d))
    cands.extend([
        _THIS_DIR / "fiora_v2",
        _THIS_DIR.parent / "fiora_v2",
    ])
    for root in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
        if root.is_dir():
            for sub in sorted(root.glob("**/fiora_v2")):
                if sub.is_dir():
                    cands.append(sub)
    seen: set[str] = set()
    for d in cands:
        ds = str(d)
        if ds in seen:
            continue
        seen.add(ds)
        if d.is_dir() and list(d.glob(f"fiora_v2_fold[0-4]_{tag}_fp16.pt")):
            return d
    return None


def load_fiora_v2_models(
    ckpt_dir: Path | str,
    device: torch.device,
    *,
    tag: str = "best",
    folds: Sequence[int] | None = None,
) -> tuple[list[Any], list[int]]:
    """Load clean-room FIORA-v2 checkpoints with exact fp32 buffer restoration."""
    import clean_fiora_v2_model as fv

    cdir = Path(ckpt_dir)
    want = list(folds) if folds is not None else [0, 1, 2, 3, 4]
    models: list[Any] = []
    loaded_folds: list[int] = []
    for fk in want:
        p = cdir / f"fiora_v2_fold{fk}_{tag}_fp16.pt"
        if not p.is_file():
            if folds is not None:
                raise FileNotFoundError(f"Missing required FIORA-v2 checkpoint: {p}")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        meta = ck.get("meta", {})
        mf = int(meta.get("fold", -1))
        assert mf == int(fk), f"FIORA-v2 fold mismatch on {p.name}: meta={mf} != {fk}"
        cfg = fv.FIORAv2Config(**ck["cfg"])
        model = fv.FIORAv2BondCleaveNet(cfg)
        cur_bufs = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
        sd = {
            k: (cur_bufs[k] if (k in cur_bufs and v.dtype == torch.float16) else (v.float() if v.is_floating_point() else v))
            for k, v in ck["state_dict"].items()
        }
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        models.append(model)
        loaded_folds.append(int(fk))
    if not models:
        raise FileNotFoundError(f"No FIORA-v2 checkpoints (*_{tag}_fp16.pt) found in {cdir}")
    return models, loaded_folds


def _qspecs_from_raw(raw_list: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sr in raw_list:
        rows.append({
            "adduct": str(sr["adduct"]),
            "ionization_mode": str(sr["ionization_mode"]),
            "prec_mz": float(sr.get("precursor_mz", sr.get("prec", 0.0))),
            "mz": sr.get("ms2_mzs", sr.get("mz")),
            "it": sr.get("ms2_normalized_intensities", sr.get("it")),
            "ce_ev": -1.0,
            "is_ramp": False,
        })
    return rows


def score_fiora_v2_pool(
    capped_df: pd.DataFrame,
    raw_specs: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    ckpt_dir: Path | str,
    device: torch.device | str = "cuda",
    tag: str = "best",
    folds: Sequence[int] | None = None,
    batch_size: int = 256,
    max_specs: int = 12,
    formulas_by_smi: Mapping[str, str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Score `capped_df` rows with clean-room FIORA-v2 ensemble and return 11 feature arrays."""
    import clean_fiora_v2_model as fv

    t0 = time.perf_counter()
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    models, loaded_folds = load_fiora_v2_models(ckpt_dir, dev, tag=tag, folds=folds)

    n = len(capped_df)
    wc = np.zeros(n, dtype=np.float32)
    en = np.zeros(n, dtype=np.float32)
    cv = np.zeros(n, dtype=np.float32)
    bl = np.zeros(n, dtype=np.float32)
    wc_z = np.zeros(n, dtype=np.float32)
    en_z = np.zeros(n, dtype=np.float32)
    cv_z = np.zeros(n, dtype=np.float32)
    bl_z = np.zeros(n, dtype=np.float32)
    bl_m2 = np.zeros(n, dtype=np.float32)
    sf_z = np.zeros(n, dtype=np.float32)
    sf_m2 = np.zeros(n, dtype=np.float32)

    mids_col = capped_df["molecule_id"].astype(str).to_numpy()
    smis_col = capped_df["smiles"].astype(str).to_numpy()
    keys_col = (
        capped_df["v13_key"].astype(str).str.upper().str.slice(0, 14).to_numpy()
        if "v13_key" in capped_df.columns else None
    )
    fms_col = (
        capped_df["formula"].astype(str).to_numpy()
        if "formula" in capped_df.columns else None
    )

    fm_cache: dict[str, str] = {}
    if formulas_by_smi:
        fm_cache.update({str(k): str(v) for k, v in formulas_by_smi.items() if v})

    def _fm(s: str) -> str:
        v = fm_cache.get(s)
        if v is None:
            ml = Chem.MolFromSmiles(s)
            v = rdMolDescriptors.CalcMolFormula(ml) if ml is not None else ""
            fm_cache[s] = v
        return v

    by_m: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(mids_col):
        by_m[m].append(i)

    cleav_cache: dict[str, Any] = {}
    n_pairs = 0
    try:
        mol_items = list(by_m.items())
        for mi, (m, idxs) in enumerate(mol_items):
            rlist = raw_specs.get(m)
            if not rlist:
                continue
            sps = _qspecs_from_raw(rlist)
            uniq_s: list[str] = []
            s_pos: dict[str, int] = {}
            for r_i in idxs:
                s = smis_col[r_i]
                if s not in s_pos:
                    s_pos[s] = len(uniq_s)
                    uniq_s.append(s)
            n_pairs += len(uniq_s)
            res = fv.score_fiora_v2_candidates(
                models, sps, uniq_s, dev,
                cleav_cache=cleav_cache, batch_size=int(batch_size), max_specs=int(max_specs),
            )
            ix_arr = np.asarray(idxs, dtype=np.int64)
            loc = np.array([s_pos[smis_col[r_i]] for r_i in idxs], dtype=np.int64)
            w_m = res["wcos"][loc]
            e_m = res["ent"][loc]
            c_m = res["cov"][loc]
            b_m = res["blend"][loc]
            wc[ix_arr] = w_m
            en[ix_arr] = e_m
            cv[ix_arr] = c_m
            bl[ix_arr] = b_m
            wz = _z_arr(w_m)
            ez = _z_arr(e_m)
            cz = _z_arr(c_m)
            bz = _z_arr(b_m)
            wc_z[ix_arr] = wz
            en_z[ix_arr] = ez
            cv_z[ix_arr] = cz
            bl_z[ix_arr] = bz
            k_m = [str(keys_col[r_i]) for r_i in idxs] if keys_col is not None else None
            bl_m2[ix_arr] = _m2_arr(bz, k_m)

            grp_f: dict[str, list[int]] = defaultdict(list)
            for lj, r_i in enumerate(idxs):
                fs = str(fms_col[r_i]) if fms_col is not None else _fm(smis_col[r_i])
                if fs and fs != "nan":
                    grp_f[fs].append(lj)
            sfz_m = np.zeros(len(idxs), dtype=np.float32)
            sfm_m = np.zeros(len(idxs), dtype=np.float32)
            for _fs, ljs in grp_f.items():
                if len(ljs) < 2:
                    continue
                larr = np.asarray(ljs, dtype=np.int64)
                zsub = _z_arr(b_m[larr])
                ksub = [k_m[x] for x in ljs] if k_m is not None else None
                sfz_m[larr] = zsub
                sfm_m[larr] = _m2_arr(zsub, ksub)
            sf_z[ix_arr] = sfz_m
            sf_m2[ix_arr] = sfm_m
            if (mi + 1) % 100 == 0 or (mi + 1) == len(mol_items):
                print(
                    f"  [FIORA-v2] {mi+1}/{len(mol_items)} mols ({len(models)}f, "
                    f"{len(cleav_cache):,} cached smis) in {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        del models
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    cols = {
        "fiora_wcos": wc,
        "fiora_ent": en,
        "fiora_cov": cv,
        "fiora_blend": bl,
        "fiora_wcos_z": wc_z,
        "fiora_ent_z": en_z,
        "fiora_cov_z": cv_z,
        "fiora_blend_z": bl_z,
        "fiora_blend_z_m2": bl_m2,
        "sf_z_fiora": sf_z,
        "sf_m2_fiora": sf_m2,
    }
    info = {
        "n_models": len(loaded_folds),
        "folds": loaded_folds,
        "tag": str(tag),
        "n_rows": int(n),
        "n_mols": len(by_m),
        "n_unique_pairs": int(n_pairs),
        "cached_smis": len(cleav_cache),
        "std_blend_z": round(float(bl_z.std()), 4) if n else 0.0,
        "nz_blend": round(float((bl > 0).mean()), 4) if n else 0.0,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "device": str(dev),
    }
    return cols, info
