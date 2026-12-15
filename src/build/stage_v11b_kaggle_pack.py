#!/usr/bin/env python3
"""Stage Clean-Room Companion Private Kaggle v11b Dataset (`russcore/casmi-clean-v11b-optb-v1`, ~70 MB)
and Dec-11 Zero-Dilution Option B Submission Notebooks (Cells 0..2 byte-identical to frozen v10b).

Mounts alongside frozen `russcore/casmi-clean-v11-assets-v1` (ZERO re-upload of 615 MB neural weights).
NEVER modifies frozen v8/v9/v10/v11 datasets or notebooks.
NEVER uploads or submits to Kaggle.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import stage_v11_kaggle_pack as sv11

THIS_DIR = Path(__file__).resolve().parent
C7 = sv11.C7
STAGE = sv11.STAGE
V10B_NB_DIR = sv11.V10B_NB_DIR
V10B_NB = sv11.V10B_NB
V10B_META = sv11.V10B_META

V11B_ARMS: tuple[str, ...] = (
    "V11b_B6_2m_K8_L1000_Kw8_PureLGB_G2_ExtLib",
    "V11b_B5_3m_K12_L1000_Kw8_PureLGB_G2_ExtLib",
)

V11B_NOTEBOOK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "nb_slug": "russcore/casmi-clean7-v11b-optb-b6-l10-20261211",
        "nb_title": "CASMI Clean7 v11b OptB B6 L10 sh075 20261211",
        "arm_name": "V11b_B6_2m_K8_L1000_Kw8_PureLGB_G2_ExtLib",
        "gate_shift": 0.75,
        "role": "Core #2 (V11a L1000 + Zero-Dilution Option B B6_2m_K8 RetH3_R0 sh=+0.75, 4/4f S=0.81765 m65=0.75947, V11a timeout fallback)",
    },
    {
        "nb_slug": "russcore/casmi-clean7-v11b-optb-b6-sh85-20261211",
        "nb_title": "CASMI Clean7 v11b OptB B6 L10 sh085 20261211",
        "arm_name": "V11b_B6_2m_K8_L1000_Kw8_PureLGB_G2_ExtLib",
        "gate_shift": 0.85,
        "role": "Backup (V11a L1000 + Zero-Dilution Option B B6_2m_K8 RetH3_R0 sh=+0.85, 4/4f S=0.81774 CI [+0.00089,+0.00790], V11a timeout fallback)",
    },
)


def _verify_optb_reth3(arm_dir: Path) -> None:
    import v11b_zerodilute_optb as v11b
    bsts, feat_cols, meta = v11b.load_optb_reth3_boosters(arm_dir, reth3_subdir="optb_reth3")
    n_tot = len(bsts) if isinstance(bsts, (list, tuple)) else sum(len(v) for v in bsts.values())
    assert n_tot == 36, f"Expected 36 optb_reth3 boosters in {arm_dir}, got {n_tot}"
    assert feat_cols and len(feat_cols) >= 100, f"Unexpected optb_reth3 feat_cols in {arm_dir}: {len(feat_cols or [])}"
    assert meta, f"Empty optb_reth3 meta in {arm_dir}"


def _build_v11b_cell3_source(
    *,
    v11_ds_slug: str,
    v11b_ds_name: str,
    arm_name: str,
    gate_shift: float,
    role: str,
    deadline_hours: float,
    s2p_top_k: int,
    s2p_w05_top_k: int,
) -> list[str]:
    fb_repr = repr([
        "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
        "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
        "v8b_StrictCell2_46f",
    ])
    return [
        f"# Cell 3: Clean-Room v11b Zero-Dilution Option B ({arm_name}, sh={gate_shift:+.2f})\n",
        f"# Role: {role}\n",
        "# Mounts frozen casmi-clean-v11-assets-v1 (weights/fallbacks) + tiny companion casmi-clean-v11b-optb-v1 (OptB code + RetH3)\n",
        "import sys as _v11sys\n",
        "from pathlib import Path as _V11Path\n",
        "_v11b_in = None\n",
        "for _b in (_V11Path('/kaggle/input'), _V11Path('/kaggle/input/datasets')):\n",
        f"    for _c in (_b / '{v11b_ds_name}', _b / 'russcore' / '{v11b_ds_name}'):\n",
        "        if _c.is_dir():\n",
        "            _v11b_in = _c\n",
        "            break\n",
        "    if _v11b_in is not None:\n",
        "        break\n",
        f"assert _v11b_in is not None, 'Missing {v11b_ds_name} companion dataset'\n",
        "if str(_v11b_in) not in _v11sys.path:\n",
        "    _v11sys.path.insert(0, str(_v11b_in))\n",
        "import v11_unified_cell3 as _v11c3\n",
        f"_v11b_arm_dir = str((_v11b_in / 'v11_deploy_artifacts' / '{arm_name}').resolve())\n",
        "_v11_rec = _v11c3.run_v11_kaggle_cell3(\n",
        f"    v8_assets_slug='{v11_ds_slug}',\n",
        "    code_ds_slug='russcore/casmi-clean-d9-7of11-code-v7',\n",
        "    pkpb_ds_slug='',\n",
        "    fusion_ds_slug='russcore/casmi-fusion-d9s3-v4',\n",
        "    r316_ds_slug='russcore/casmi-r316-weights',\n",
        "    pm9_ds_slug='russcore/casmi-token-submission-s12-pm9',\n",
        "    arm_subdir=_v11b_arm_dir,\n",
        f"    gate_shift={float(gate_shift)},\n",
        f"    s2p_top_k={int(s2p_top_k)},\n",
        f"    s2p_w05_top_k={int(s2p_w05_top_k)},\n",
        f"    fallback_manifest_dir={fb_repr},\n",
        f"    deadline_hours={float(deadline_hours)},\n",
        ")\n",
    ]


def stage_v11b_pack(
    *,
    artifacts_root: Path = THIS_DIR / "v11_deploy_artifacts",
    stage_root: Path = STAGE,
    v11_ds_slug: str = "russcore/casmi-clean-v11-assets-v1",
    v11b_ds_slug: str = "russcore/casmi-clean-v11b-optb-v2",
    v11b_ds_title: str = "CASMI Clean v11b OptB Companion v2",
    deadline_hours: float = 8.55,
    s2p_top_k: int = 20,
    s2p_w05_top_k: int = 8,
) -> dict[str, Any]:
    assert V10B_NB.is_file() and V10B_META.is_file(), f"Missing frozen v10b notebook: {V10B_NB_DIR}"
    frozen_v11 = stage_root / "ds_casmi_clean_v11_assets_v1"
    assert frozen_v11.is_dir(), f"Missing frozen v11 dataset dir: {frozen_v11}"

    ready_arms: dict[str, tuple[Path, dict[str, Any]]] = {}
    for arm in V11B_ARMS:
        ad = artifacts_root / arm
        ok, reason, man = sv11._verify_exported_arm(ad, require_v11_meta=True)
        assert ok, f"Incomplete v11b arm {arm}: {reason}"
        _verify_optb_reth3(ad)
        meta_obj = json.loads((ad / "v11_meta.json").read_text(encoding="utf-8"))
        assert bool(meta_obj.get("use_zerodilute_optb", False)), f"{arm} must have use_zerodilute_optb=True"
        assert not bool(man.get("use_bio5_c2", False)), f"{arm} must be Zero-Bio!"
        ready_arms[arm] = (ad, man)

    ds_name = v11b_ds_slug.split("/")[-1]
    ds_dir = stage_root / f"ds_{ds_name.replace('-', '_')}"
    assert ds_dir.resolve() != frozen_v11.resolve(), "Refusing to overwrite frozen v11 dataset!"
    assert ds_dir.resolve() != sv11.V10_DS.resolve(), "Refusing to overwrite frozen v10 dataset!"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)

    # Copy updated v11b runtime modules (zero re-upload of 615 MB weights!)
    shutil.copy2(THIS_DIR / "v11_unified_cell3.py", ds_dir / "v11_unified_cell3.py")
    shutil.copy2(THIS_DIR / "v11b_zerodilute_optb.py", ds_dir / "v11b_zerodilute_optb.py")

    arms_summary: dict[str, Any] = {}
    for arm, (ad, man) in ready_arms.items():
        shutil.copytree(ad, ds_dir / "v11_deploy_artifacts" / arm)
        meta_obj = json.loads((ad / "v11_meta.json").read_text(encoding="utf-8"))
        arms_summary[arm] = {
            "base_v11a_arm": meta_obj.get("base_v11a_arm"),
            "optb_preset": meta_obj.get("optb_preset"),
            "optb_routing": meta_obj.get("optb_routing"),
            "optb_head_c3_mode": meta_obj.get("optb_head_c3_mode"),
            "optb_s2p_new_k": meta_obj.get("optb_s2p_new_k"),
            "optb_s2p_new_w1_only": meta_obj.get("optb_s2p_new_w1_only"),
            "use_keep1_extlib_r2_hedge": bool(meta_obj.get("use_keep1_extlib_r2_hedge", False)),
            "s2p_w05_top_k": meta_obj.get("s2p_w05_top_k"),
        }

    sha16, files_sha256, tot_bytes = sv11._scan_and_hash_tree(ds_dir)
    sv11._write_clean_json(
        ds_dir / "dataset-metadata.json",
        {"title": v11b_ds_title, "id": v11b_ds_slug, "licenses": [{"name": "MIT"}]},
    )
    prov = {
        "dataset": v11b_ds_slug,
        "companion_to": v11_ds_slug,
        "is_private": True,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha16": sha16,
        "provenance": "100% clean-room MIT Zero-Dilution Option B companion pack (zero new neural weights; reuses frozen v11-assets-v1 + r316 + pm9)",
        "staged_arms": sorted(ready_arms.keys()),
        "arms_summary": arms_summary,
        "n_files": len(files_sha256),
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / 1e6, 2),
        "files_sha256": files_sha256,
    }
    sv11._write_clean_json(ds_dir / "PROVENANCE_MANIFEST.json", prov)

    # Stage notebooks cloning Cells 0..2 byte-identically from frozen v10b
    base_nb = json.loads(V10B_NB.read_text(encoding="utf-8"))
    base_cells_prefix_bytes = json.dumps(base_nb["cells"][:-1], sort_keys=True).encode("utf-8")
    base_meta = json.loads(V10B_META.read_text(encoding="utf-8"))

    staged_nbs: list[dict[str, Any]] = []
    for spec in V11B_NOTEBOOK_SPECS:
        nb_slug = str(spec["nb_slug"])
        nb_short = nb_slug.split("/")[-1]
        arm_name = str(spec["arm_name"])
        nb_dir = stage_root / f"nb_{nb_short}"
        assert nb_dir.resolve() != V10B_NB_DIR.resolve()
        if nb_dir.exists():
            shutil.rmtree(nb_dir)
        nb_dir.mkdir(parents=True)

        nb = json.loads(V10B_NB.read_text(encoding="utf-8"))
        nb["cells"][-1]["source"] = _build_v11b_cell3_source(
            v11_ds_slug=v11_ds_slug,
            v11b_ds_name=ds_name,
            arm_name=arm_name,
            gate_shift=float(spec["gate_shift"]),
            role=str(spec["role"]),
            deadline_hours=deadline_hours,
            s2p_top_k=s2p_top_k,
            s2p_w05_top_k=s2p_w05_top_k,
        )
        assert json.dumps(nb["cells"][:-1], sort_keys=True).encode("utf-8") == base_cells_prefix_bytes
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
        ] + [v11_ds_slug, v11b_ds_slug]
        assert meta["is_private"] is True and meta["enable_internet"] is False and meta["enable_gpu"] is True
        assert "machine_shape" not in meta
        sv11._write_clean_json(nb_dir / "kernel-metadata.json", meta)

        staged_nbs.append({
            "nb_dir": str(nb_dir),
            "id": nb_slug,
            "arm": arm_name,
            "gate_shift": float(spec["gate_shift"]),
            "n_datasets": len(meta["dataset_sources"]),
        })

    return {
        "ds_dir": str(ds_dir),
        "ds_slug": v11b_ds_slug,
        "sha16": sha16,
        "n_files": len(files_sha256),
        "total_mb": round(tot_bytes / 1e6, 2),
        "staged_arms": sorted(ready_arms.keys()),
        "notebooks": staged_nbs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deadline-hours", type=float, default=8.55)
    a = ap.parse_args(argv)
    print(json.dumps(stage_v11b_pack(deadline_hours=a.deadline_hours), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
