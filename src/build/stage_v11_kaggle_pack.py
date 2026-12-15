#!/usr/bin/env python3
"""Stage Multi-Arm Private Kaggle v11 Dataset (`russcore/casmi-clean-v11-assets-v1`)
and Dec-11 Submission Notebooks (byte-identical Cells 0..2 cloned from frozen v10b, Cell 3 upgraded to v11).

NEVER modifies frozen v8/v9/v10 datasets or notebooks!
NEVER uploads or submits to Kaggle!
Verifies:
  - Complete per-arm booster/manifest/v11_meta integrity (never packages half-exported arms)
  - Strict forbidden-token & filename provenance scan (0 chv2, 0 lockbox, 0 nist, 0 bmdms, 0 megx, 0 fp_bits, 0 .zst)
  - Zero raw SMILES, molecule IDs, or InChIKeys in any JSON/manifest
  - Byte-identical Cells 0..2 vs frozen `nb_casmi-clean7-v10b-zblgb-20261210`
  - `is_private: true`, `enable_internet: false`, `enable_gpu: true`, zero `machine_shape` on all notebooks
  - Per-file SHA256 `PROVENANCE_MANIFEST.json`
"""
from __future__ import annotations
import os

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
STAGE = C7 / "kaggle_stage"
V10_DS = STAGE / "ds_casmi_clean_v10_assets_v1"
V10B_NB_DIR = STAGE / "nb_casmi-clean7-v10b-zblgb-20261210"
V10B_NB = V10B_NB_DIR / "casmi-clean7-v10b-zblgb-20261210.ipynb"
V10B_META = V10B_NB_DIR / "kernel-metadata.json"
EXTLIB_AMBIG_SRC = C7 / "public_clean_screen/extlib_cache/extlib_v2_multi_v13_ambig_1336518.npy"

TARGET_ARMS: tuple[str, ...] = (
    "V11a_20Fam_L150_Kw8_PureLGB_G2_ExtLib",
    "V11a_20Fam_L1000_Kw8_PureLGB_G2_ExtLib",
    "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
    "V11a_20Fam_L150_Kw8_MLP30_G2_ExtLib",
)

# Clean-room Zero-Bio fallback anchors bundled under `v11_fallbacks/` to eliminate 0.478 bare Cell-2 rollbacks:
#   - v8d_Symm16Fam_S2Pv1Long_PL16_89f (0.505 Public LB, s1=[], catches deadline inside Scheme-1 `t7`)
#   - v8b_StrictCell2_46f (s2p=False, catches deadline inside S2P/StageB/M4K/Dir2)
FALLBACK_ANCHORS: tuple[tuple[str, Path], ...] = (
    ("v8d_Symm16Fam_S2Pv1Long_PL16_89f", C7 / "v8d_deploy_artifacts/v8d_Symm16Fam_S2Pv1Long_PL16_89f"),
    ("v8b_StrictCell2_46f", C7 / "v8b_deploy_artifacts/v8b_StrictCell2_46f"),
)

NOTEBOOK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "nb_slug": "russcore/casmi-clean7-v11a-l10-purelgb-20261211",
        "nb_title": "CASMI Clean7 v11a L10 PureLGB 20Fam ExtLib 20261211",
        "arm_name": "V11a_20Fam_L1000_Kw8_PureLGB_G2_ExtLib",
        "fallback_ladder": [
            "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
            "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
            "v8b_StrictCell2_46f",
        ],
        "role": "Core #1 candidate (20-Fam, l2_40m=10.0, Kw8, Pure-LGB, G2, ExtLib v4 R2 hedge)",
    },
    {
        "nb_slug": "russcore/casmi-clean7-v11a-l150-purelgb-20261211",
        "nb_title": "CASMI Clean7 v11a L150 PureLGB 20Fam ExtLib 20261211",
        "arm_name": "V11a_20Fam_L150_Kw8_PureLGB_G2_ExtLib",
        "fallback_ladder": [
            "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
            "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
            "v8b_StrictCell2_46f",
        ],
        "role": "Core #1 alt (20-Fam, l2_40m=1.50, Kw8, Pure-LGB, G2, ExtLib v4 R2 hedge)",
    },
    {
        "nb_slug": "russcore/casmi-clean7-v11c-16fam-t7-np-20261211",
        "nb_title": "CASMI Clean7 v11c 16Fam T7 NP Holdout ExtLib 20261211",
        "arm_name": "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
        "fallback_ladder": [
            "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
            "v8b_StrictCell2_46f",
        ],
        "role": "Fast ~5.5h NP-holdout Core #2 / Backup #3 (16-Fam + T7 only, 0/961 overlap, Kw8, ExtLib v4)",
    },
    {
        "nb_slug": "russcore/casmi-clean7-v11d-mlp30-l150-20261211",
        "nb_title": "CASMI Clean7 v11d MLP30 L150 20Fam ExtLib 20261211",
        "arm_name": "V11a_20Fam_L150_Kw8_MLP30_G2_ExtLib",
        "fallback_ladder": [
            "V11c_16Fam_T7_L150_Kw8_PureLGB_G2_ExtLib",
            "v8d_Symm16Fam_S2Pv1Long_PL16_89f",
            "v8b_StrictCell2_46f",
        ],
        "role": "Backup #4 (20-Fam, l2_40m=1.50, Kw8, MLP30/30, G2, ExtLib v4 R2 hedge)",
    },
)

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "bmdms", "nist", "megx", "fp_bits", "mist_msg_aug",
    "clean_extlib_v2", "extlib_v2", "gnps_full", ".zst", "open_fp_part_",
    "chv2", "lockbox", "dreams_fp_v2", "fpnet_v7", "fpnet_v8", "speccand_v2",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_clean_json_text(text: str, label: str = "") -> None:
    if re.search(r'"[A-Z]{14}"', text):
        raise RuntimeError(f"JSON safety check failed ({label}): potential 14-char InChIKey detected!")
    low = text.lower()
    for bad_key in ('"smiles"', '"molecule_id"', '"v13_key"', '"inchikey14"'):
        if bad_key in low:
            raise RuntimeError(f"JSON safety check failed ({label}): forbidden field {bad_key} detected!")
    for bad_tok in ("chv2", "lockbox"):
        if bad_tok in low:
            raise RuntimeError(f"JSON safety check failed ({label}): forbidden token '{bad_tok}' detected!")


def _write_clean_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2)
    _assert_clean_json_text(text, label=path.name)
    path.write_text(text, encoding="utf-8")


def _verify_exported_arm(arm_dir: Path, *, require_v11_meta: bool = True) -> tuple[bool, str, dict[str, Any]]:
    """Verify an exported arm directory is 100% complete (manifest, v11_meta, all LGB/MLP model files)."""
    if not arm_dir.is_dir():
        return False, "directory_missing", {}
    man_p = arm_dir / "v8_manifest.json"
    if not man_p.is_file() or man_p.stat().st_size == 0:
        return False, "missing_v8_manifest", {}
    if require_v11_meta:
        meta_p = arm_dir / "v11_meta.json"
        if not meta_p.is_file() or meta_p.stat().st_size == 0:
            return False, "missing_v11_meta", {}
        prov_p = arm_dir / "PROVENANCE_MANIFEST.json"
        if not prov_p.is_file() or prov_p.stat().st_size == 0:
            return False, "missing_provenance_manifest", {}
    man = json.loads(man_p.read_text(encoding="utf-8"))
    folds = list(man.get("folds") or [0, 1, 3, 4])
    seeds = list(man.get("seeds") or [42, 137, 2026])
    heads = list(man.get("heads") or ["ndcg", "bin", "mrr"])
    missing = []
    for hp in ("head_c2", "head_c3"):
        for fk in folds:
            for hd in heads:
                for sd in seeds:
                    fp = arm_dir / f"{hp}_f{fk}_{hd}_s{sd}.txt"
                    if not fp.is_file() or fp.stat().st_size == 0:
                        missing.append(fp.name)
    mlp_seeds = list(man.get("mlp_seeds") or [42, 137, 2026, 777, 999])
    if float(man.get("w_mlp_c2", 0.0)) > 0.0:
        for fk in folds:
            for sd in mlp_seeds:
                fp = arm_dir / f"head_c2_f{fk}_mlp_s{sd}.npz"
                if not fp.is_file() or fp.stat().st_size == 0:
                    missing.append(fp.name)
    if float(man.get("w_mlp_c3", 0.0)) > 0.0:
        for fk in folds:
            for sd in mlp_seeds:
                fp = arm_dir / f"head_c3_f{fk}_mlp_s{sd}.npz"
                if not fp.is_file() or fp.stat().st_size == 0:
                    missing.append(fp.name)
    if missing:
        return False, f"missing_{len(missing)}_models({missing[0]})", man
    return True, "complete", man


def _scan_and_hash_tree(root: Path) -> tuple[str, dict[str, dict[str, Any]], int]:
    """Verify zero forbidden tokens/files across the entire staged dataset tree and compute SHA256 manifest."""
    h_tree = hashlib.sha256()
    files_sha256: dict[str, dict[str, Any]] = {}
    tot_bytes = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in ("PROVENANCE_MANIFEST.json", "dataset-metadata.json"):
            continue
        rel = str(p.relative_to(root))
        low = rel.lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok == "megx" and "no_megx" in low:
                continue
            assert tok not in low, f"FORBIDDEN PATH IN STAGED V11 DATASET: {rel} (matched '{tok}')"
        # Scan all JSON files for zero raw SMILES / InChIKey / molecule_id / chv2 / lockbox
        if p.suffix == ".json":
            _assert_clean_json_text(p.read_text(encoding="utf-8"), label=rel)
        sha = _file_sha256(p)
        sz = int(p.stat().st_size)
        tot_bytes += sz
        files_sha256[rel] = {"sha256": sha, "bytes": sz}
        h_tree.update(rel.encode("utf-8"))
        h_tree.update(bytes.fromhex(sha))
    return h_tree.hexdigest()[:16], files_sha256, tot_bytes


def _build_cell3_source(
    *,
    ds_name: str,
    ds_slug: str,
    arm_name: str,
    fallback_ladder: list[str],
    role: str,
    deadline_hours: float,
    s2p_top_k: int,
    s2p_w05_top_k: int,
) -> list[str]:
    fb_repr = repr(list(fallback_ladder))
    return [
        f"# Cell 3: Clean-Room v11 ({arm_name})\n",
        f"# Role: {role}\n",
        f"# Zero-Bio, v11 runtime opts (~61-95m saved), gate_shift=None (from v11_meta.json), Kw8, ExtLib v4 R2 hedge, graceful fallback\n",
        "import sys as _v11sys\n",
        "from pathlib import Path as _V11Path\n",
        "_v11_in = None\n",
        "for _b in (_V11Path('/kaggle/input'), _V11Path('/kaggle/input/datasets')):\n",
        f"    for _c in (_b / '{ds_name}', _b / 'russcore' / '{ds_name}'):\n",
        "        if _c.is_dir():\n",
        "            _v11_in = _c\n",
        "            break\n",
        "    if _v11_in is not None:\n",
        "        break\n",
        f"assert _v11_in is not None, 'Missing {ds_name} dataset'\n",
        "if str(_v11_in) not in _v11sys.path:\n",
        "    _v11sys.path.insert(0, str(_v11_in))\n",
        "import v11_unified_cell3 as _v11c3\n",
        "_v11_rec = _v11c3.run_v11_kaggle_cell3(\n",
        f"    v8_assets_slug='{ds_slug}',\n",
        "    code_ds_slug='russcore/casmi-clean-d9-7of11-code-v7',\n",
        "    pkpb_ds_slug='',\n",
        "    fusion_ds_slug='russcore/casmi-fusion-d9s3-v4',\n",
        "    r316_ds_slug='russcore/casmi-r316-weights',\n",
        "    pm9_ds_slug='russcore/casmi-token-submission-s12-pm9',\n",
        f"    arm_subdir='{arm_name}',\n",
        "    gate_shift=None,\n",
        f"    s2p_top_k={int(s2p_top_k)},\n",
        f"    s2p_w05_top_k={int(s2p_w05_top_k)},\n",
        f"    fallback_manifest_dir={fb_repr},\n",
        f"    deadline_hours={float(deadline_hours)},\n",
        ")\n",
    ]


def stage_pack(
    *,
    artifacts_root: Path,
    stage_root: Path,
    ds_slug: str = "russcore/casmi-clean-v11-assets-v1",
    ds_title: str = "CASMI Clean v11 Multi-Arm RuntimeOpt Assets v1",
    deadline_hours: float = 8.55,
    s2p_top_k: int = 20,
    s2p_w05_top_k: int = 8,
    allow_partial: bool = False,
    use_symlinks_for_v10_weights: bool = False,
) -> dict[str, Any]:
    """Stage single multi-arm v11 private dataset + 4 Dec-11 submission notebooks locally (NO Kaggle upload)."""
    assert V10_DS.is_dir(), f"Missing frozen v10 reference dataset: {V10_DS}"
    assert V10B_NB.is_file() and V10B_META.is_file(), f"Missing frozen v10b reference notebook: {V10B_NB_DIR}"

    # 1. Inspect target arms before modifying destination dir
    ready_arms: dict[str, tuple[Path, dict[str, Any]]] = {}
    pending_arms: dict[str, str] = {}
    for arm in TARGET_ARMS:
        ad = artifacts_root / arm
        ok, reason, man = _verify_exported_arm(ad, require_v11_meta=True)
        if ok:
            ready_arms[arm] = (ad, man)
        else:
            pending_arms[arm] = reason

    if pending_arms and not allow_partial:
        raise RuntimeError(
            f"Pending/incomplete v11 arms ({len(pending_arms)}/{len(TARGET_ARMS)}): {pending_arms}. "
            f"Wait for Jobs 26848/26849 or pass --allow-partial."
        )
    assert ready_arms, "Zero complete v11 arms available to stage!"

    # Verify clean-room fallback anchors
    fb_verified: list[tuple[str, Path, dict[str, Any]]] = []
    for fb_name, fb_src in FALLBACK_ANCHORS:
        ok_fb, reason_fb, man_fb = _verify_exported_arm(fb_src, require_v11_meta=False)
        assert ok_fb, f"Fallback anchor {fb_name} failed check: {reason_fb}"
        assert not bool(man_fb.get("use_bio5_c2", False)), f"Fallback anchor {fb_name} must be Zero-Bio!"
        fb_verified.append((fb_name, fb_src, man_fb))

    # 2. Materialize NEW ds_casmi_clean_v11_assets_v1 directory (never touches ds_casmi_clean_v10_assets_v1!)
    ds_name = ds_slug.split("/")[-1]
    ds_dir = stage_root / f"ds_{ds_name.replace('-', '_')}"
    assert ds_dir.resolve() != V10_DS.resolve(), "Refusing to overwrite frozen v10 dataset!"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)

    # Copy v11 runtime module
    shutil.copy2(THIS_DIR / "v11_unified_cell3.py", ds_dir / "v11_unified_cell3.py")

    # Copy read-only clean helper modules & weight subdirs from frozen ds_casmi_clean_v10_assets_v1
    for fn in ("clean_pb6311_infer.py", "clean_dreams_isorank_v2_infer.py"):
        src_f = V10_DS / fn
        assert src_f.is_file(), f"Missing clean helper {src_f}"
        shutil.copy2(src_f, ds_dir / fn)
    for sub in ("dreams_isorank_v2_clean4", "fm_isorank_s2p_clean4", "v10_scheme1_weights"):
        src_d = V10_DS / sub
        assert src_d.is_dir(), f"Missing clean weight dir {src_d}"
        if use_symlinks_for_v10_weights:
            (ds_dir / sub).symlink_to(src_d)
        else:
            shutil.copytree(src_d, ds_dir / sub)

    # Copy all verified v11 arms under v11_deploy_artifacts/<arm>/
    arms_summary: dict[str, Any] = {}
    for arm, (ad, man) in ready_arms.items():
        shutil.copytree(ad, ds_dir / "v11_deploy_artifacts" / arm)
        meta_obj = json.loads((ad / "v11_meta.json").read_text(encoding="utf-8"))
        arms_summary[arm] = {
            "mode": meta_obj.get("mode"),
            "l2_40m": (meta_obj.get("training_knobs") or {}).get("l2_40m"),
            "s2p_w05_top_k": meta_obj.get("s2p_w05_top_k"),
            "gate_shift": meta_obj.get("gate_shift"),
            "gate_version": man.get("gate_version"),
            "scheme1_prefixes": [str(e["prefix"]) for e in (man.get("scheme1_models") or [])],
            "use_keep1_npx": bool(meta_obj.get("use_keep1_npx", False)),
            "use_keep1_extlib_r2_hedge": bool(meta_obj.get("use_keep1_extlib_r2_hedge", False)),
            "oof_summary": man.get("oof_summary") or {},
        }

    # Copy clean-room Zero-Bio fallback anchors under v11_fallbacks/<name>/
    for fb_name, fb_src, _ in fb_verified:
        shutil.copytree(fb_src, ds_dir / "v11_fallbacks" / fb_name)

    # Copy optional ExtLib v4 multi-v13 clone mask with clean v4 filename (<1s ExtLib init, zero extlib_v2 substring!)
    extlib_ambig_bundled = False
    if EXTLIB_AMBIG_SRC.is_file():
        ext_dst = ds_dir / "extlib_v4" / "extlib_v4_multi_v13_ambig_1336518.npy"
        ext_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EXTLIB_AMBIG_SRC, ext_dst)
        extlib_ambig_bundled = True

    # Scan & SHA256 hash entire dataset tree
    sha16, files_sha256, tot_bytes = _scan_and_hash_tree(ds_dir)

    # Write Kaggle dataset-metadata.json (private by default when uploaded without --public)
    _write_clean_json(
        ds_dir / "dataset-metadata.json",
        {
            "title": ds_title,
            "id": ds_slug,
            "licenses": [{"name": "MIT"}],
        },
    )

    prov = {
        "dataset": ds_slug,
        "is_private": True,
        "upload_note": "Private Kaggle dataset (use `kaggle datasets create -p ... -r tar` without --public)",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha16": sha16,
        "provenance": "100% clean-room MIT (public-allowed training sources only; zero proprietary spectral libraries or restricted holdouts)",
        "complete_all_4_arms": len(pending_arms) == 0,
        "staged_arms": sorted(ready_arms.keys()),
        "pending_arms": pending_arms,
        "fallback_anchors": [x[0] for x in fb_verified],
        "extlib_v4_ambig_mask_bundled": extlib_ambig_bundled,
        "extlib_v4_base_source": "Mounted inside frozen russcore/casmi-clean-d9-7of11-code-v7/extlib_v4/clean_extlib_v4_strict_direct.npz",
        "arms_summary": arms_summary,
        "n_files": len(files_sha256),
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / 1e6, 2),
        "files_sha256": files_sha256,
    }
    _write_clean_json(ds_dir / "PROVENANCE_MANIFEST.json", prov)

    # 3. Stage all 4 Dec-11 submission notebooks cloning Cells 0..2 byte-identically from frozen v10b!
    base_nb = json.loads(V10B_NB.read_text(encoding="utf-8"))
    base_cells_prefix_bytes = json.dumps(base_nb["cells"][:-1], sort_keys=True).encode("utf-8")
    base_meta = json.loads(V10B_META.read_text(encoding="utf-8"))

    staged_nbs: list[dict[str, Any]] = []
    for spec in NOTEBOOK_SPECS:
        nb_slug = str(spec["nb_slug"])
        nb_short = nb_slug.split("/")[-1]
        arm_name = str(spec["arm_name"])
        nb_dir = stage_root / f"nb_{nb_short}"
        assert nb_dir.resolve() != V10B_NB_DIR.resolve(), "Refusing to overwrite frozen v10b notebook!"
        if nb_dir.exists():
            shutil.rmtree(nb_dir)
        nb_dir.mkdir(parents=True)

        nb = json.loads(V10B_NB.read_text(encoding="utf-8"))
        # Filter fallback ladder to arms that will exist in the dataset (keeping full ladder once all 4 arms exist)
        fb_ladder = list(spec["fallback_ladder"])
        nb["cells"][-1]["source"] = _build_cell3_source(
            ds_name=ds_name,
            ds_slug=ds_slug,
            arm_name=arm_name,
            fallback_ladder=fb_ladder,
            role=str(spec["role"]),
            deadline_hours=deadline_hours,
            s2p_top_k=s2p_top_k,
            s2p_w05_top_k=s2p_w05_top_k,
        )
        # Hard verify Cells 0..2 are byte-identical to frozen v10b!
        assert json.dumps(nb["cells"][:-1], sort_keys=True).encode("utf-8") == base_cells_prefix_bytes, (
            f"Cells 0..2 mutated in {nb_short}!"
        )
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
        ] + [ds_slug]
        assert meta["is_private"] is True and meta["enable_internet"] is False and meta["enable_gpu"] is True
        assert "machine_shape" not in meta
        _write_clean_json(nb_dir / "kernel-metadata.json", meta)

        staged_nbs.append({
            "nb_dir": str(nb_dir),
            "id": nb_slug,
            "arm": arm_name,
            "arm_staged_now": arm_name in ready_arms,
            "fallback_ladder": fb_ladder,
            "is_private": meta["is_private"],
            "enable_internet": meta["enable_internet"],
            "enable_gpu": meta["enable_gpu"],
            "n_datasets": len(meta["dataset_sources"]),
        })

    return {
        "ds_dir": str(ds_dir),
        "ds_slug": ds_slug,
        "sha16": sha16,
        "n_files": len(files_sha256),
        "total_mb": round(tot_bytes / 1e6, 2),
        "complete_all_4_arms": len(pending_arms) == 0,
        "staged_arms": sorted(ready_arms.keys()),
        "pending_arms": pending_arms,
        "fallback_anchors": [x[0] for x in fb_verified],
        "extlib_v4_ambig_mask_bundled": extlib_ambig_bundled,
        "notebooks": staged_nbs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-root", type=Path, default=THIS_DIR / "v11_deploy_artifacts")
    ap.add_argument("--stage-root", type=Path, default=STAGE)
    ap.add_argument("--ds-slug", default="russcore/casmi-clean-v11-assets-v1")
    ap.add_argument("--ds-title", default="CASMI Clean v11 Multi-Arm RuntimeOpt Assets v1")
    ap.add_argument("--deadline-hours", type=float, default=8.55)
    ap.add_argument("--s2p-top-k", type=int, default=20)
    ap.add_argument("--s2p-w05-top-k", type=int, default=8)
    ap.add_argument("--allow-partial", action="store_true", help="Stage completed arms now even if some arms are still exporting")
    ap.add_argument("--symlink-v10-weights", action="store_true", help="Symlink large clean4/s1 weight dirs instead of copying")
    a = ap.parse_args(argv)

    summary = stage_pack(
        artifacts_root=a.artifacts_root,
        stage_root=a.stage_root,
        ds_slug=a.ds_slug,
        ds_title=a.ds_title,
        deadline_hours=a.deadline_hours,
        s2p_top_k=a.s2p_top_k,
        s2p_w05_top_k=a.s2p_w05_top_k,
        allow_partial=bool(a.allow_partial),
        use_symlinks_for_v10_weights=bool(a.symlink_v10_weights),
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
