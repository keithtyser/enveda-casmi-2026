#!/usr/bin/env python3
"""Stage Clean-Room Companion Private Kaggle v11e2 Dataset (`russcore/casmi-clean-v11e2-fixed-v1`)
and Paired `SelR1` + `NoSelR1` Control Notebooks.

Combines our proven frozen `v11e` 3-way boosters (`50% L1000 + 35% L150 + 15% T7` + `RetH3_R0` + `Ertl10`,
ZERO retrain risk) with ALL verified Round-7/8/9/10 serving & packaging fixes (`24/24` CPU parity PASS):
  - Round 7: Option B 316M per-spectrum division + shard coverage + expanded `clip=4.0` w05 threshold parity;
             Cell-2 6.75h deadline cap; pre-Option-B base retention; post-CSV rollback guard; native-only BF16.
  - Round 8/9: `score_v8_molecule_parts` booster caching (`864 -> 360` LGB calls/query, `0.0` diff);
               `P1.10` M4K fp32/`1e-4`; `P1.12` `gpu_w05_exact_by_mol` fallback guard; `P1.13` `expected_acqs`;
               Base Scheme-1 `max_t`; Stage-5 `.get()` guard; S2P usable-acq filtering before `[:max_acq]`;
               `ver30_clean_infer.py` `nm_f <= 0`; `clean_extlib_crossadduct.py` formate/acetate canonicalization;
               tar-only mount fallback in Cells 1 & 3; nested `PROVENANCE_MANIFEST.json` regen; zero `.pyc`.
  - Round 10: Deadline-fallback flag reset (`eff_mask_sb_zeros`, `eff_optb_sb_base_plus_novel`,
              `eff_optb_clip_35_fiora`, `eff_use_keep1_ertl_np`, `eff_gate_shift`); unified `h_l_by_m` across
              all 4 Cell-3 sites; Stage-B cache sentinel-zero rejection; finite zero-dilution assertions;
              strict Cell-3 `assert _ov_dst.is_dir()`.
  - Serving feature toggles (`mask_stageb_zero_sentinels`, `optb_stageb_base_plus_novel`,
    `optb_clip_35_fiora_finite`, `gate_shift`) explicitly set via CLI from Add.169 CPU ablation.

Mounts alongside frozen `russcore/casmi-clean-v11-assets-v1` (ZERO re-upload of 615 MB neural weights).
NEVER modifies frozen v8/v9/v10/v11/v11b/v11c/v11d/v11e/v11f datasets or notebooks.
NEVER uploads or submits to Kaggle.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import stage_v11_kaggle_pack as sv11
import stage_v11f_kaggle_pack as sv11f

THIS_DIR = Path(__file__).resolve().parent
C7_DIR = THIS_DIR.parent
VER30_SRC = C7_DIR / "ver30_clean7"
STAGE = sv11.STAGE
V10B_NB = sv11.V10B_NB
V10B_META = sv11.V10B_META

PRIMARY_SRC_ARM = "V11b_B6_2m_K8_L1000_Kw8_PureLGB_G2_ExtLib"
V11E2_PRIMARY_ARM = "V11e2_3Way_FixedR10_Ertl10_Kw8_PureLGB_G2_ExtLib"
EXTRA_ARMS: tuple[tuple[str, float], ...] = (
    ("V11b_B6_2m_K8_L150_Kw8_PureLGB_G2_ExtLib", 0.35),
    ("V11b_B6_2m_K8_T7_Kw8_PureLGB_G2_ExtLib", 0.15),
)
OVERLAY_FILES: tuple[str, ...] = sv11f.OVERLAY_FILES
LN2 = float(math.log(2.0))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rebuild_nested_provenance(arm_dir: Path, version_tag: str = "v11e2") -> str:
    sv11f._strip_pycache(arm_dir)
    entries: dict[str, dict[str, Any]] = {}
    agg = hashlib.sha256()
    for p in sorted(arm_dir.rglob("*")):
        if not p.is_file() or p.name == "PROVENANCE_MANIFEST.json":
            continue
        rel = p.relative_to(arm_dir).as_posix()
        sh = _sha256_file(p)
        entries[rel] = {"sha256": sh, "bytes": int(p.stat().st_size)}
        agg.update(f"{rel}:{sh}\n".encode("utf-8"))
    sha16 = agg.hexdigest()[:16]
    sv11._write_clean_json(
        arm_dir / "PROVENANCE_MANIFEST.json",
        {
            "arm": arm_dir.name,
            "version": version_tag,
            "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sha16": sha16,
            "n_files": len(entries),
            "files_sha256": entries,
        },
    )
    return sha16


def _build_v11e2_cell3_source(
    *,
    v11_ds_slug: str,
    v11e2_ds_name: str,
    arm_name: str,
    gate_shift: float,
    use_selective_r1: bool,
    role: str,
    deadline_hours: float,
    s2p_top_k: int,
    s2p_w05_top_k: int,
    overlay_shas: dict[str, str],
) -> list[str]:
    fb_repr = repr([
        "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
        "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
        "v8b_StrictCell2_46f",
    ])
    lines = [
        f"# Cell 3: Clean-Room v11e2 Frozen-Booster + Round-7..10 Serving Fixes (SelR1={use_selective_r1}, {arm_name}, sh={gate_shift:+.2f})\n",
        f"# Role: {role}\n",
        f"# Mounts frozen {v11_ds_slug} (weights/fallbacks) + private companion {v11e2_ds_name}\n",
        "import hashlib as _v11hl, shutil as _v11sh, sys as _v11sys, tarfile as _v11tf\n",
        "from pathlib import Path as _V11Path\n",
        "_v11e2_in = None\n",
        "for _b in (_V11Path('/kaggle/input'), _V11Path('/kaggle/input/datasets')):\n",
        f"    for _c in (_b / '{v11e2_ds_name}', _b / 'russcore' / '{v11e2_ds_name}'):\n",
        "        if _c.is_dir():\n",
        "            _v11e2_in = _c\n",
        "            break\n",
        "    if _v11e2_in is not None:\n",
        "        break\n",
        f"assert _v11e2_in is not None, 'Missing {v11e2_ds_name} companion dataset'\n",
        "if not (_v11e2_in / 'v11_unified_cell3.py').is_file():\n",
        "    _tars = sorted(list(_v11e2_in.glob('*.tar')) + list(_v11e2_in.glob('*.tar.gz')) + list(_v11e2_in.glob('*.tgz')))\n",
        "    if _tars:\n",
        f"        _unp = _V11Path('/tmp/{v11e2_ds_name}_unpacked')\n",
        "        if not (_unp / 'v11_unified_cell3.py').is_file():\n",
        "            _unp.mkdir(parents=True, exist_ok=True)\n",
        "            with _v11tf.open(_tars[0], 'r:*') as _tf:\n",
        "                _tf.extractall(_unp)\n",
        "        _v11e2_in = _unp\n",
        "_ov_dst = _V11Path('/tmp/ver30_clean7')\n",
        f"_ov_exp = {overlay_shas!r}\n",
        "assert _ov_dst.is_dir(), 'Cell-3 missing /tmp/ver30_clean7 overlay target directory'\n",
        "for _fn, _sha in _ov_exp.items():\n",
        "    _dst_f = _ov_dst / _fn\n",
        "    if (not _dst_f.is_file()) or _v11hl.sha256(_dst_f.read_bytes()).hexdigest() != _sha:\n",
        "        _v11sh.copy2(_v11e2_in / 'ver30_overlay' / _fn, _dst_f)\n",
        "    assert _v11hl.sha256(_dst_f.read_bytes()).hexdigest() == _sha, f'Cell-3 ver30_overlay SHA fail: {_fn}'\n",
        "if str(_v11e2_in) in _v11sys.path:\n",
        "    _v11sys.path.remove(str(_v11e2_in))\n",
        "_v11sys.path.insert(0, str(_v11e2_in))\n",
        "import v11_unified_cell3 as _v11c3\n",
        f"_v11e2_arm_dir = str((_v11e2_in / 'v11_deploy_artifacts' / '{arm_name}').resolve())\n",
        "_v11_rec = _v11c3.run_v11_kaggle_cell3(\n",
        f"    v8_assets_slug='{v11_ds_slug}',\n",
        "    code_ds_slug='russcore/casmi-clean-d9-7of11-code-v7',\n",
        "    pkpb_ds_slug='',\n",
        "    fusion_ds_slug='russcore/casmi-fusion-d9s3-v4',\n",
        "    r316_ds_slug='russcore/casmi-r316-weights',\n",
        "    pm9_ds_slug='russcore/casmi-token-submission-s12-pm9',\n",
        "    arm_subdir=_v11e2_arm_dir,\n",
        f"    gate_shift={float(gate_shift)},\n",
        f"    s2p_top_k={int(s2p_top_k)},\n",
        f"    s2p_w05_top_k={int(s2p_w05_top_k)},\n",
        "    use_adduct_neutral_mass=True,\n",
        f"    use_selective_r1={bool(use_selective_r1)!r},\n",
        f"    selective_r1_delta={LN2!r},\n",
        "    use_keep1_ertl_np=True,\n",
        "    ertl_np_alpha=0.10,\n",
        "    use_keep1_extlib_r2_hedge=True,\n",
        f"    fallback_manifest_dir={fb_repr},\n",
        f"    deadline_hours={float(deadline_hours)},\n",
        ")\n",
    ]
    ast.parse("".join(lines))
    return lines


def stage_v11e2_pack(
    *,
    artifacts_root: Path = THIS_DIR / "v11_deploy_artifacts",
    stage_root: Path = STAGE,
    v11_ds_slug: str = "russcore/casmi-clean-v11-assets-v1",
    v11e2_ds_slug: str = "russcore/casmi-clean-v11e2-fixed-v1",
    v11e2_ds_title: str = "CASMI Clean v11e2 FixedR10 3Way Companion v1",
    gate_shift: float = 0.85,
    mask_stageb_zero_sentinels: bool = False,
    optb_stageb_base_plus_novel: bool = True,
    optb_clip_35_fiora_finite: bool = True,
    cell2_deadline_hours: float = 6.75,
    deadline_hours: float = 8.55,
    s2p_top_k: int = 20,
    s2p_w05_top_k: int = 8,
) -> dict[str, Any]:
    assert V10B_NB.is_file() and V10B_META.is_file(), f"Missing frozen v10b notebook: {V10B_NB}"
    frozen_dirs = [
        stage_root / "ds_casmi_clean_v11_assets_v1",
        stage_root / "ds_casmi_clean_v11b_optb_v2",
        stage_root / "ds_casmi_clean_v11c_ertl_v1",
        stage_root / "ds_casmi_clean_v11d_3way_ertl_v1",
        stage_root / "ds_casmi_clean_v11e_fixed_selr1_v1",
        stage_root / "ds_casmi_clean_v11f_faithful_v1",
        sv11.V10_DS,
    ]
    assert frozen_dirs[0].is_dir(), f"Missing frozen v11 dataset dir: {frozen_dirs[0]}"

    src_arms = [PRIMARY_SRC_ARM] + [a for a, _ in EXTRA_ARMS]
    for arm in src_arms:
        ad = artifacts_root / arm
        ok, reason, man = sv11._verify_exported_arm(ad, require_v11_meta=True)
        assert ok, f"Incomplete v11e2 source arm {arm}: {reason}"
        sv11f._verify_optb_reth3(ad, min_cols=90)
        meta_obj = json.loads((ad / "v11_meta.json").read_text(encoding="utf-8"))
        assert bool(meta_obj.get("use_zerodilute_optb", False)), f"{arm} must have use_zerodilute_optb=True"
        assert not bool(man.get("use_bio5_c2", False)), f"{arm} must be Zero-Bio!"

    ds_name = v11e2_ds_slug.split("/")[-1]
    ds_dir = stage_root / f"ds_{ds_name.replace('-', '_')}"
    for forb in frozen_dirs:
        if forb.exists():
            assert ds_dir.resolve() != forb.resolve(), f"Refusing to overwrite frozen dataset {forb}!"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)

    # Copy current 24/24 PASS runtime modules to companion root
    shutil.copy2(THIS_DIR / "v11_unified_cell3.py", ds_dir / "v11_unified_cell3.py")
    shutil.copy2(THIS_DIR / "v11b_zerodilute_optb.py", ds_dir / "v11b_zerodilute_optb.py")
    shutil.copy2(VER30_SRC / "clean_dreams_isorank_v2_infer.py", ds_dir / "clean_dreams_isorank_v2_infer.py")

    # Copy & hash 4-file ver30_overlay
    ov_dir = ds_dir / "ver30_overlay"
    ov_dir.mkdir(parents=True)
    overlay_shas: dict[str, str] = {}
    for fn in OVERLAY_FILES:
        src_f = VER30_SRC / fn
        assert src_f.is_file(), f"Missing patched overlay source: {src_f}"
        dst_f = ov_dir / fn
        shutil.copy2(src_f, dst_f)
        overlay_shas[fn] = _sha256_file(dst_f)
    sv11._write_clean_json(ds_dir / "ver30_overlay_sha256.json", overlay_shas)

    # Copy primary frozen booster arm under V11E2_PRIMARY_ARM and write explicit self-consistent v11_meta.json
    dst_prim = ds_dir / "v11_deploy_artifacts" / V11E2_PRIMARY_ARM
    shutil.copytree(artifacts_root / PRIMARY_SRC_ARM, dst_prim, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    meta_prim = json.loads((dst_prim / "v11_meta.json").read_text(encoding="utf-8"))
    meta_prim.update({
        "arm": V11E2_PRIMARY_ARM,
        "version": "v11e2",
        "gate_shift": float(gate_shift),
        "s2p_top_k": int(s2p_top_k),
        "s2p_w05_top_k": int(s2p_w05_top_k),
        "use_adduct_neutral_mass": True,
        "use_selective_r1": False,
        "selective_r1_delta": LN2,
        "use_keep1_ertl_np": True,
        "ertl_np_alpha": 0.10,
        "ertl_np_clip_val": 4.0,
        "use_keep1_extlib_r2_hedge": True,
        "use_zerodilute_optb": True,
        "optb_s2p_new_w1_only": False,
        "optb_s2p_new_w05_thresh_match": True,
        "optb_keep1_ertl_alpha": 0.10,
        "optb_keep1_ertl_clip": 4.0,
        "mask_stageb_zero_sentinels": bool(mask_stageb_zero_sentinels),
        "optb_stageb_base_plus_novel": bool(optb_stageb_base_plus_novel),
        "optb_clip_35_fiora_finite": bool(optb_clip_35_fiora_finite),
        "optb_ensemble_arms": [
            {"arm": V11E2_PRIMARY_ARM, "weight": 0.50},
            {"arm": EXTRA_ARMS[0][0], "weight": EXTRA_ARMS[0][1]},
            {"arm": EXTRA_ARMS[1][0], "weight": EXTRA_ARMS[1][1]},
        ],
    })
    sv11._write_clean_json(dst_prim / "v11_meta.json", meta_prim)
    prim_sha16 = _rebuild_nested_provenance(dst_prim, version_tag="v11e2")

    for arm, _ in EXTRA_ARMS:
        dst_ex = ds_dir / "v11_deploy_artifacts" / arm
        shutil.copytree(artifacts_root / arm, dst_ex, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        _rebuild_nested_provenance(dst_ex, version_tag="v11e2")

    sv11f._strip_pycache(ds_dir)
    assert not list(ds_dir.rglob("*.pyc")), "Found stray .pyc file in staged v11e2 dataset!"

    sha16, files_sha256, tot_bytes = sv11._scan_and_hash_tree(ds_dir)
    sv11._write_clean_json(
        ds_dir / "dataset-metadata.json",
        {"title": v11e2_ds_title, "id": v11e2_ds_slug, "licenses": [{"name": "MIT"}]},
    )
    prov = {
        "dataset": v11e2_ds_slug,
        "companion_to": v11_ds_slug,
        "is_private": True,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha16": sha16,
        "primary_arm_sha16": prim_sha16,
        "provenance": "100% clean-room MIT v11e2 Frozen 3-Way Boosters + ALL Round-7..10 Serving Fixes (24/24 parity PASS, 0 new weights/boosters)",
        "ensemble_arms": meta_prim["optb_ensemble_arms"],
        "ver30_overlay_sha256": overlay_shas,
        "cell2_deadline_hours": float(cell2_deadline_hours),
        "cell3_deadline_hours": float(deadline_hours),
        "gate_shift": float(gate_shift),
        "mask_stageb_zero_sentinels": bool(mask_stageb_zero_sentinels),
        "optb_stageb_base_plus_novel": bool(optb_stageb_base_plus_novel),
        "optb_clip_35_fiora_finite": bool(optb_clip_35_fiora_finite),
        "use_adduct_neutral_mass": True,
        "n_files": len(files_sha256),
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / 1e6, 2),
        "files_sha256": files_sha256,
    }
    sv11._write_clean_json(ds_dir / "PROVENANCE_MANIFEST.json", prov)

    nb_specs = (
        {
            "nb_slug": "russcore/casmi-clean7-v11e2-selr1-20261212",
            "nb_title": "CASMI Clean7 v11e2 FixedR10 3Way OptB SelR1 Ertl10 20261212",
            "arm_name": V11E2_PRIMARY_ARM,
            "gate_shift": float(gate_shift),
            "use_selective_r1": True,
            "role": f"v11e2 Frozen 3-Way OptB (50/35/15, sh={gate_shift:+.2f}, Round-7..10 24/24 fixes, mask_sb={mask_stageb_zero_sentinels}, sb_union={optb_stageb_base_plus_novel}, clip_fi={optb_clip_35_fiora_finite}) + Selective R1 (ln2) + Ertl10 + ExtLib v4",
        },
        {
            "nb_slug": "russcore/casmi-clean7-v11e2-noselr1-20261212",
            "nb_title": "CASMI Clean7 v11e2 FixedR10 3Way OptB NoSelR1 Ctrl 20261212",
            "arm_name": V11E2_PRIMARY_ARM,
            "gate_shift": float(gate_shift),
            "use_selective_r1": False,
            "role": f"v11e2 Matched Control (identical Frozen 3-Way OptB + Round-7..10 24/24 fixes sh={gate_shift:+.2f}, Selective R1 OFF)",
        },
    )

    base_meta = json.loads(V10B_META.read_text(encoding="utf-8"))
    staged_nbs: list[dict[str, Any]] = []
    for spec in nb_specs:
        nb_slug = str(spec["nb_slug"])
        nb_short = nb_slug.split("/")[-1]
        arm_name = str(spec["arm_name"])
        nb_dir = stage_root / f"nb_{nb_short}"
        if nb_dir.exists():
            shutil.rmtree(nb_dir)
        nb_dir.mkdir(parents=True)

        nb = json.loads(V10B_NB.read_text(encoding="utf-8"))
        assert len(nb["cells"]) == 4, f"Expected 4 cells in V10B_NB, got {len(nb['cells'])}"
        nb["cells"][0]["source"] = [
            "import time\n",
            "from pathlib import Path\n",
            "Path('/kaggle/working').mkdir(parents=True, exist_ok=True)\n",
            "Path('/kaggle/working/.t0').write_text(str(time.time()))\n",
            f"print('clean 7-of-11 fused d9s3 + v11e2 ({nb_slug}): start', flush=True)\n",
        ]
        nb["cells"][1]["source"] = sv11f._patch_cell1_for_overlay(nb["cells"][1]["source"], ds_name, overlay_shas)
        nb["cells"][2]["source"] = sv11f._patch_cell2_deadline(nb["cells"][2]["source"], cell2_deadline_hours)
        nb["cells"][3]["source"] = _build_v11e2_cell3_source(
            v11_ds_slug=v11_ds_slug,
            v11e2_ds_name=ds_name,
            arm_name=arm_name,
            gate_shift=float(spec["gate_shift"]),
            use_selective_r1=bool(spec["use_selective_r1"]),
            role=str(spec["role"]),
            deadline_hours=deadline_hours,
            s2p_top_k=s2p_top_k,
            s2p_w05_top_k=s2p_w05_top_k,
            overlay_shas=overlay_shas,
        )
        for c in nb["cells"]:
            ast.parse("".join(c["source"]))

        nb_file = nb_dir / f"{nb_short}.ipynb"
        nb_file.write_text(json.dumps(nb, indent=1), encoding="utf-8")

        meta = dict(base_meta)
        meta["id"] = nb_slug
        meta["title"] = str(spec["nb_title"])
        meta["code_file"] = nb_file.name
        meta["is_private"] = True
        meta["enable_gpu"] = True
        meta["enable_tpu"] = False
        meta["enable_internet"] = False
        meta.pop("machine_shape", None)
        meta["dataset_sources"] = [
            ds for ds in base_meta["dataset_sources"] if ds != "russcore/casmi-clean-v10-assets-v1"
        ] + [v11_ds_slug, v11e2_ds_slug]
        assert meta["is_private"] is True and meta["enable_internet"] is False and meta["enable_gpu"] is True
        assert "machine_shape" not in meta
        sv11._write_clean_json(nb_dir / "kernel-metadata.json", meta)

        staged_nbs.append({
            "nb_dir": str(nb_dir),
            "id": nb_slug,
            "arm": arm_name,
            "gate_shift": float(spec["gate_shift"]),
            "use_selective_r1": bool(spec["use_selective_r1"]),
            "mask_stageb_zero_sentinels": bool(mask_stageb_zero_sentinels),
            "optb_stageb_base_plus_novel": bool(optb_stageb_base_plus_novel),
            "optb_clip_35_fiora_finite": bool(optb_clip_35_fiora_finite),
            "n_datasets": len(meta["dataset_sources"]),
        })

    return {
        "ds_dir": str(ds_dir),
        "ds_slug": v11e2_ds_slug,
        "sha16": sha16,
        "primary_arm_sha16": prim_sha16,
        "overlay_shas": overlay_shas,
        "n_files": len(files_sha256),
        "total_mb": round(tot_bytes / 1e6, 2),
        "notebooks": staged_nbs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v11e2-ds-slug", type=str, default="russcore/casmi-clean-v11e2-fixed-v1")
    ap.add_argument("--gate-shift", type=float, default=0.85)
    ap.add_argument("--mask-sb-zeros", type=int, choices=(0, 1), default=0)
    ap.add_argument("--optb-sb-base-plus-novel", type=int, choices=(0, 1), default=1)
    ap.add_argument("--optb-clip-35-fiora", type=int, choices=(0, 1), default=1)
    ap.add_argument("--cell2-deadline-hours", type=float, default=6.75)
    ap.add_argument("--cell3-deadline-hours", type=float, default=8.55)
    a = ap.parse_args()
    out = stage_v11e2_pack(
        v11e2_ds_slug=a.v11e2_ds_slug,
        gate_shift=a.gate_shift,
        mask_stageb_zero_sentinels=bool(a.mask_sb_zeros),
        optb_stageb_base_plus_novel=bool(a.optb_sb_base_plus_novel),
        optb_clip_35_fiora_finite=bool(a.optb_clip_35_fiora),
        cell2_deadline_hours=a.cell2_deadline_hours,
        deadline_hours=a.cell3_deadline_hours,
    )
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
