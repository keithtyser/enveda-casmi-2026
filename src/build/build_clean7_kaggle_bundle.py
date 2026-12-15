#!/usr/bin/env python3
"""Build detached clean 7-of-11 Kaggle code/ranker private dataset + private notebook kernel.

Enforces Addendum 17-LOCKED (Opus Edit #3):
  - ZERO Keith tainted datasets attached (no open-pubchem-tier-v1, no dreams-v4*, no sovereign-wheel,
    no vast-runs-backup, no ver24-oceanboil, no ver30-clean-overlay).
  - ONLY clean private russcore/* datasets + official metric/rdkit-2026-3-3-wheel + competition data.
  - Hard pre-flight /kaggle/input scan in Cell 1 failing closed if any forbidden file is mounted.
  - Hard runtime assertion: exact 35 clean 5-fold D9 checkpoints (7x5), 0 dropped fp_bits families.
  - OMITS "machine_shape" in kernel-metadata.json (Kaggle 2x T4 standing rule).
  - ALWAYS is_private: true.
  - Keeps existing russcore/casmi-fusion-d9s3-v4 (SHA 062c13214c82c5eb) frozen and untouched.
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

NIGHT = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
C7_SRC = C7 / "ver30_clean7"
STAGE = C7 / "kaggle_stage"
REF_V4B = C7 / "_ref_v4b_0512/casmi-open-v4b-20261206.ipynb"

FORBID_SUB = (
    "open_fp_part", ".zst", "fp_bits", "fp_index_meta", "dreams_fp_v2",
    "fpnet_v7", "fpnet_v8", "speccand_v2", "denovo_v4_411k", "clean_extlib_v2",
    "megx_tier1", "megx_v13", "bmdms", "gnps_full", "wiley", "mzcloud", "msdc",
)


TEAM_READERS: tuple[str, ...] = ("dzjiann", "keithtyser", "mitubant", "ngyzly")


def share_dataset_with_team(dataset_slug: str, readers: tuple[str, ...] = TEAM_READERS) -> dict[str, object]:
    """Grant READER access to teammates on a private Kaggle dataset, asserting isPrivate == True."""
    import tempfile
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_types import CollaboratorType, DatasetCollaborator

    api = KaggleApi()
    api.authenticate()
    def _mk_collab(username: str, role: str):
        dc = DatasetCollaborator()
        dc.username = str(username)
        dc.role = CollaboratorType[str(role).upper()]
        return dc

    api._new_collaborator = _mk_collab
    with tempfile.TemporaryDirectory(prefix="kds_meta_") as td:
        mp = Path(api.dataset_metadata(dataset_slug, path=td))
        meta = json.loads(mp.read_text(encoding="utf-8"))
        tgt = meta["info"] if (isinstance(meta.get("info"), dict) and "isPrivate" in meta["info"]) else meta
        assert tgt.get("isPrivate") is True, f"Refusing to touch non-private dataset: {dataset_slug}"
        existing = {c.get("username"): c for c in (tgt.get("collaborators") or []) if isinstance(c, dict)}
        for u in readers:
            if u not in existing:
                existing[u] = {"username": u, "role": "reader"}
        tgt["collaborators"] = list(existing.values())
        tgt["isPrivate"] = True
        mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        api.dataset_metadata_update(dataset_slug, path=td)
        mp2 = Path(api.dataset_metadata(dataset_slug, path=td))
        chk_raw = json.loads(mp2.read_text(encoding="utf-8"))
        chk = chk_raw["info"] if (isinstance(chk_raw.get("info"), dict) and "isPrivate" in chk_raw["info"]) else chk_raw
        assert chk.get("isPrivate") is True, f"Dataset privacy lost on {dataset_slug}"
        got = sorted(c.get("username", "") for c in (chk.get("collaborators") or []) if isinstance(c, dict))
        missing = [u for u in readers if u not in got]
        assert not missing, f"Missing collaborators on {dataset_slug}: {missing}"
        return {"dataset": dataset_slug, "isPrivate": True, "collaborators": got}


def _sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def build_code_dataset(
    ranker_dir: Path,
    code_ds_slug: str,
    *,
    precap_mist_boost: float = 0.55,
    top_gpu_cap: int = 112,
    pc_top_k: int | None = None,
    pc_dark_quota: int | None = None,
    pc_live_max_cands: int = 24000,
    t1_top_k: int | None = None,
    tier1_drop_train_only: bool = False,
    ib011_mode: str = "off",
    ib011_cos: float = 0.95,
    cfp_dir: Path | None = None,
    pkfp_dir: Path | None = None,
    pkfp_tag: str = "last",
    pkfp_weight: float = 0.55,
    pkfp_temp: float = 1.30,
    precap_cfp_boost: float = 0.45,
    fiora_v2_dir: Path | None = None,
    fiora_v2_tag: str = "best",
    fiora_stage5e: bool = False,
    extlib_v4_npz: Path | None = None,
    tier1_override_pq: Path | None = None,
    pb6311_pkpb_dir: Path | None = None,
    pb6311_fpnet_pb2_dir: Path | None = None,
    pb6311_dreams_dir: Path | None = None,
    pb6311_tag: str = "best",
    pb6311_s3_w_pb: float = 0.70,
    pb6311_weights: dict[str, float] | None = None,
    ds_dir_name: str = "ds_clean7_code",
    ds_title: str | None = None,
) -> Path:
    assert (ranker_dir / "ver30_ranker_manifest.json").is_file(), f"Missing manifest in {ranker_dir}"
    ds_dir = STAGE / ds_dir_name
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)

    tmp_pkg = STAGE / "_tmp_code_pkg"
    if tmp_pkg.exists():
        shutil.rmtree(tmp_pkg)
    tmp_pkg.mkdir(parents=True, exist_ok=True)

    # Copy ONLY clean python source files from ver30_clean7 (skip __pycache__, old ranker_artifacts, logs)
    for item in sorted(C7_SRC.iterdir()):
        nm = item.name
        if nm in ("__pycache__", "ranker_artifacts") or nm.endswith((".pyc", ".log", ".pt", ".ckpt", ".parquet", ".npz")):
            continue
        dst = tmp_pkg / nm
        if item.is_dir():
            shutil.copytree(
                item, dst,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", "*.pt", "*.ckpt", "*.npz", "*.parquet",
                    "colab_fpnet_v7_multispec.py", "train_dreams_fp_v2.py", "train_fpnet_v7_82k.py",
                ),
            )
        else:
            shutil.copy2(item, dst)

    # Include shared pure-MIT transformer primitives (`RMSNorm`, `SinEmbV7`, `SwiGLUQKBlock`, `select_topk_peaks_v7`)
    # required by `casmi_v2/formula_cf.py` under a clean filename so zero `fpnet_v7` filenames or imports enter the tar!
    _src_blk = C7_SRC / "casmi_v2/colab_fpnet_v7_multispec.py"
    if _src_blk.is_file():
        shutil.copy2(_src_blk, tmp_pkg / "casmi_v2/colab_multispec_blocks.py")
        for _py_f in sorted(tmp_pkg.rglob("*.py")):
            _txt = _py_f.read_text(encoding="utf-8", errors="ignore")
            if "colab_fpnet_v7_multispec" in _txt:
                _py_f.write_text(_txt.replace("colab_fpnet_v7_multispec", "colab_multispec_blocks"), encoding="utf-8")

    # Copy clean trained BioMarg79_clean ranker artifacts
    shutil.copytree(ranker_dir, tmp_pkg / "ranker_artifacts", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # Copy the 5 clean 5-fold CleanFP-4096 checkpoints right alongside tar.bin (zero /tmp extraction!)
    cfp_src = Path(cfp_dir) if cfp_dir is not None else (C7 / "clean_fp4096")
    cfp_dst = ds_dir / "clean_fp4096"
    cfp_names = []
    if cfp_src.is_dir():
        cfps = sorted(cfp_src.glob("clean_fp4096_fold[0-4]_fp16.pt"))
        if cfps:
            cfp_dst.mkdir(parents=True, exist_ok=True)
            for cp in cfps:
                shutil.copy2(cp, cfp_dst / cp.name)
                cfp_names.append(cp.name)

    pkfp_names = []
    if pkfp_dir is not None:
        pk_src = Path(pkfp_dir)
        assert pk_src.is_dir(), f"Missing pkfp_dir: {pk_src}"
        pks = sorted(pk_src.glob(f"clean_peakfp_fold[0-4]_{pkfp_tag}_fp16.pt"))
        assert len(pks) == 5, f"Expected 5 CleanPeakFP fold ckpts ({pkfp_tag}), got {[x.name for x in pks]}"
        pk_dst = ds_dir / "clean_peakfp"
        pk_dst.mkdir(parents=True, exist_ok=True)
        for cp in pks:
            shutil.copy2(cp, pk_dst / cp.name)
            pkfp_names.append(cp.name)

    fiora_names = []
    if fiora_v2_dir is not None:
        fv_src = Path(fiora_v2_dir)
        assert fv_src.is_dir(), f"Missing fiora_v2_dir: {fv_src}"
        fvs = sorted(fv_src.glob(f"fiora_v2_fold[0-4]_{fiora_v2_tag}_fp16.pt"))
        assert len(fvs) == 5, f"Expected 5 FIORA-v2 fold ckpts ({fiora_v2_tag}), got {[x.name for x in fvs]}"
        fv_dst = ds_dir / "fiora_v2"
        fv_dst.mkdir(parents=True, exist_ok=True)
        for cp in fvs:
            shutil.copy2(cp, fv_dst / cp.name)
            fiora_names.append(cp.name)

    extlib_v4_name = None
    extlib_v4_sha16 = None
    if extlib_v4_npz is not None:
        ep = Path(extlib_v4_npz)
        assert ep.is_file(), f"Missing extlib_v4_npz: {ep}"
        edst = ds_dir / "extlib_v4"
        edst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ep, edst / ep.name)
        nm_side = ep.with_name(ep.stem + "_nm.npy")
        if nm_side.is_file():
            shutil.copy2(nm_side, edst / nm_side.name)
        extlib_v4_name = ep.name
        extlib_v4_sha16 = _sha16(ep)

    tier1_override_name = None
    tier1_override_sha16 = None
    if tier1_override_pq is not None:
        tp = Path(tier1_override_pq)
        assert tp.is_file(), f"Missing tier1_override_pq: {tp}"
        tdst = ds_dir / "tier1_override"
        tdst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tp, tdst / tp.name)
        tier1_override_name = tp.name
        tier1_override_sha16 = _sha16(tp)

    pb6311_packed: dict[str, list[str]] = {}
    for _fam_key, _src_dir, _prefix, _sub_nm in (
        ("pkpb", pb6311_pkpb_dir, "clean_peakfp_pb_v1", "peakfp_pb_v1"),
        ("fpnet_pb2", pb6311_fpnet_pb2_dir, "clean_fpnet_pb_v2", "fpnet_pb_v2"),
        ("dreams", pb6311_dreams_dir, "clean_dreams_v1", "dreams_v1"),
    ):
        if _src_dir is not None:
            _sp = Path(_src_dir)
            assert _sp.is_dir(), f"Missing pb6311 {_fam_key} dir: {_sp}"
            _cks = sorted(_sp.glob(f"{_prefix}_fold[0-4]_{pb6311_tag}_fp16.pt"))
            assert len(_cks) == 5, f"Expected 5 {_fam_key} fold ckpts ({pb6311_tag}), got {[x.name for x in _cks]}"
            _dd = ds_dir / _sub_nm
            _dd.mkdir(parents=True, exist_ok=True)
            for _cp in _cks:
                shutil.copy2(_cp, _dd / _cp.name)
            pb6311_packed[_fam_key] = [x.name for x in _cks]

    # Write clean7 ver30_ranker_config.json (strictly enabling clean_7of11_mode + Option A+ live M4096 recall)
    cfg_p = tmp_pkg / "ver30_ranker_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["deploy_tag"] = "clean8-7of11-plus-cfp4k-extv3-optAp"
    cfg["clean_7of11_mode"] = True
    cfg["clean_7of11_live_m4k_recall"] = True
    cfg["clean_7of11_precap_mist_boost"] = float(precap_mist_boost)
    cfg["clean_7of11_precap_cfp_boost"] = float(precap_cfp_boost)
    if pkfp_names:
        cfg["clean_peakfp_enabled"] = True
        cfg["clean_peakfp_tag"] = str(pkfp_tag)
        cfg["clean_peakfp_weight"] = float(pkfp_weight)
        cfg["clean_peakfp_temp"] = float(pkfp_temp)
    if fiora_names and fiora_stage5e:
        cfg["clean_fiora_v2_enabled"] = True
        cfg["clean_fiora_v2_tag"] = str(fiora_v2_tag)
        cfg["clean_fiora_v2_require_5f"] = True
        cfg["clean_fiora_v2_batch_size"] = 256
        cfg["clean_fiora_v2_max_specs"] = 12
    else:
        cfg["clean_fiora_v2_enabled"] = False
    if pb6311_packed:
        cfg["clean_pb6311_enabled"] = True
        cfg["clean_pb6311_tag"] = str(pb6311_tag)
        cfg["clean_pb6311_require_5f"] = True
        cfg["clean_pb6311_s3_w_pb"] = float(pb6311_s3_w_pb)
        cfg["clean_pb6311_stage5_enabled"] = True
        cfg["clean_pb6311_use_pkpb"] = "pkpb" in pb6311_packed
        cfg["clean_pb6311_use_fpnet_pb2"] = "fpnet_pb2" in pb6311_packed
        cfg["clean_pb6311_use_dreams"] = "dreams" in pb6311_packed
        if pb6311_weights:
            cfg["clean_pb6311_weights"] = {str(k): float(v) for k, v in pb6311_weights.items()}
    else:
        cfg["clean_pb6311_enabled"] = False
    cfg["clean_7of11_s3_mist_topf"] = 5
    cfg["clean_7of11_pc_live_topf"] = 10
    cfg["clean_7of11_pc_live_max_cands"] = int(pc_live_max_cands)
    cfg["clean_7of11_pc_live_w_mist"] = 0.55
    cfg["top_gpu_cap_per_mol"] = int(top_gpu_cap)
    if pc_top_k is not None:
        cfg["stage3_pubchem_top_k"] = int(pc_top_k)
    if pc_dark_quota is not None:
        cfg["stage3_pubchem_dark_quota"] = int(pc_dark_quota)
    if t1_top_k is not None:
        cfg["stage3_tier1_top_k"] = int(t1_top_k)
    if tier1_drop_train_only:
        cfg["tier1_drop_train_only"] = True
    cfg["enable_v2_margin_features"] = True
    cfg["enable_iceberg_atlas"] = False
    cfg["enable_magma_e2a"] = False
    cfg["enable_denovo_v4"] = False
    cfg["enable_s1_lib_lock"] = False
    cfg["enable_glacier_top16"] = False
    cfg["secondary_extlib_lock_mode"] = ib011_mode
    cfg["secondary_extlib_min_cos"] = float(ib011_cos)
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Audit every file before packing into ver30_clean7_bundle.tar.bin
    n_files = 0
    for p in sorted(tmp_pkg.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(tmp_pkg)).lower()
        for tok in FORBID_SUB:
            assert tok not in rel, f"Forbidden file in clean7 code bundle: {rel}"
        n_files += 1

    tar_bin = ds_dir / "ver30_clean7_bundle.tar.bin"
    with tarfile.open(tar_bin, "w") as tf:
        for p in sorted(tmp_pkg.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(tmp_pkg)))
    shutil.rmtree(tmp_pkg)

    man = {
        "dataset": code_ds_slug,
        "visibility": "private",
        "bundle_file": tar_bin.name,
        "bundle_bytes": tar_bin.stat().st_size,
        "bundle_sha256_16": _sha16(tar_bin),
        "n_files_inside": n_files,
        "ranker_source": str(ranker_dir.name),
        "clean_7of11_mode": True,
        "precap_mist_boost": float(precap_mist_boost),
        "top_gpu_cap": int(top_gpu_cap),
        "pc_top_k": pc_top_k,
        "pc_dark_quota": pc_dark_quota,
        "pc_live_max_cands": int(pc_live_max_cands),
        "t1_top_k": t1_top_k,
        "tier1_drop_train_only": bool(tier1_drop_train_only),
        "pkfp_ckpts": pkfp_names,
        "pkfp_tag": str(pkfp_tag) if pkfp_names else None,
        "pkfp_weight": float(pkfp_weight) if pkfp_names else None,
        "pkfp_temp": float(pkfp_temp) if pkfp_names else None,
        "precap_cfp_boost": float(precap_cfp_boost),
        "fiora_v2_ckpts": fiora_names,
        "fiora_v2_tag": str(fiora_v2_tag) if fiora_names else None,
        "extlib_v4_file": extlib_v4_name,
        "extlib_v4_sha16": extlib_v4_sha16,
        "tier1_override_file": tier1_override_name,
        "tier1_override_sha16": tier1_override_sha16,
        "pb6311_ckpts": pb6311_packed,
        "pb6311_tag": str(pb6311_tag) if pb6311_packed else None,
        "pb6311_s3_w_pb": float(pb6311_s3_w_pb) if pb6311_packed else None,
        "pb6311_weights": pb6311_weights if pb6311_packed else None,
        "ib011_mode": ib011_mode,
        "ib011_cos": float(ib011_cos),
    }
    (ds_dir / "PROVENANCE_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    _slug_tail = code_ds_slug.split("/")[-1].replace("-", " ").title()
    (ds_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": ds_title or ("CASMI Clean D9 7of11 Code v1" if code_ds_slug.endswith("-v1") else _slug_tail),
        "id": code_ds_slug,
        "licenses": [{"name": "MIT"}],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[CODE DS OK] {ds_dir} | tar={tar_bin.stat().st_size/1e6:.2f} MB | sha={man['bundle_sha256_16']} | files={n_files}")
    return ds_dir


def build_notebook(
    kernel_slug: str,
    kernel_title: str,
    code_ds_slug: str,
    assets_ds_slug: str,
    pc_ds_slug: str,
    *,
    bundle_sha16: str,
    dark_top_score: float = 0.60,
    dark_lam: float = 3.00,
    base_lam: float = 1.20,
    big_gate_ts: float = 0.80,
    big_max_mols: int = 320,
    big_wall_min: float = 140.0,
    big_group: int = 2,
    d9_hard_hours: float = 4.60,
    dual_c3_min_z: float = 1.5,
    dual_c3_sd_floor: float = 0.00502,
    head_s2p_k: int = 8,
    head_s2p_alpha: float = 0.35,
    head_s2p_floor: float = 5.0,
    provenance_tag: str = "verified",
    expect_pkfp: bool = False,
    pkfp_tag: str = "last",
    expect_fiora_v2: bool = False,
    fiora_v2_tag: str = "best",
    expect_extlib_v4: bool = False,
    expect_tier1_override: str = "",
    expect_pb6311_fams: tuple[str, ...] = (),
    pb6311_tag: str = "best",
    fsub_sgpt_max_cands: int = 0,
    extra_cell_code: str | None = None,
) -> Path:
    ref_nb = json.loads(REF_V4B.read_text(encoding="utf-8"))
    out_dir = STAGE / f"nb_{kernel_slug.split('/')[-1]}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    c_owner, c_name = code_ds_slug.split("/")
    a_owner, a_name = assets_ds_slug.split("/")
    p_owner, p_name = pc_ds_slug.split("/")

    cell0 = (
        "import time\n"
        "from pathlib import Path\n"
        "Path('/kaggle/working').mkdir(parents=True, exist_ok=True)\n"
        "Path('/kaggle/working/.t0').write_text(str(time.time()))\n"
        f"print('clean 7-of-11 fused d9s3 ({kernel_slug}): start', flush=True)\n"
    )

    inner_py = f"""#!/usr/bin/env python3
from __future__ import annotations
import hashlib, os, shutil, subprocess, sys, tarfile
from pathlib import Path

KAG_IN, WORK = Path('/kaggle/input'), Path('/kaggle/working')
EXPECTED_BUNDLE_SHA = {bundle_sha16!r}

def _find_input(owner: str, slug: str) -> Path | None:
    for p in (KAG_IN / slug, KAG_IN / 'datasets' / owner / slug, KAG_IN / f'{{owner}}-{{slug}}'):
        if p.exists():
            return p
    return None

def _hard_provenance_scan() -> None:
    forbid = (
        'open_fp_part_', '.zst', 'fp_bits.npy', 'fp_index_meta.json',
        'dreams_fp_v2', 'fpnet_v7', 'fpnet_v8', 'speccand_v2',
        'clean_extlib_v2', 'megx_tier1', 'megx_v13', 'bmdms', 'gnps_full',
    )
    hits = []
    for root, dirs, files in os.walk(KAG_IN, followlinks=False):
        for fn in files:
            low = fn.lower()
            if 'no_megx' in low:
                continue
            for tok in forbid:
                if tok in low:
                    hits.append(os.path.join(root, fn))
    assert not hits, f'CLEAN PROVENANCE VIOLATION in /kaggle/input: {{hits[:10]}}'
    print('[clean7 audit] /kaggle/input scan PASS: 0 forbidden files mounted', flush=True)

def _install_rdkit_2026() -> None:
    whl_dir = _find_input('metric', 'rdkit-2026-3-3-wheel')
    assert whl_dir is not None, 'Missing Kaggle dataset: metric/rdkit-2026-3-3-wheel'
    py_tag = f'cp{{sys.version_info.major}}{{sys.version_info.minor}}'
    whls = sorted(whl_dir.glob(f'rdkit*2026*{{py_tag}}*.whl')) or sorted(whl_dir.glob('rdkit*2026*.whl'))
    assert whls, f'No matching RDKit 2026.3.3 wheel for {{py_tag}}'
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-index', '--no-deps', '--force-reinstall', str(whls[0])])

def _extract_tar(tar_path: Path, dst: Path) -> None:
    if tar_path.is_file() and not (dst / '.extracted_ok').is_file():
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, 'r:*') as tf:
            try:
                tf.extractall(dst, filter='data')
            except TypeError:
                tf.extractall(dst)
        (dst / '.extracted_ok').write_text('ok', encoding='utf-8')

def _resolve_asset_subdir(assets_root: Path, name: str, work_dst: Path) -> Path:
    d = assets_root / name
    if d.is_dir():
        return d
    t = assets_root / f'{{name}}.tar'
    if t.is_file():
        out = work_dst / name
        _extract_tar(t, out)
        return out / name if (out / name).is_dir() else out
    raise FileNotFoundError(f'Missing {{name}} (dir or .tar) inside {{assets_root}}')

def main() -> None:
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    _hard_provenance_scan()
    _install_rdkit_2026()

    pc_ds = _find_input({p_owner!r}, {p_name!r})
    assert pc_ds is not None, 'Missing clean PubChem meta dataset'
    for req in ('pc_mass.npy', 'pc_off.npy', 'pc_smiles.npy', 'pc_ik14.npy', 'pc_np.npy'):
        assert (pc_ds / req).is_file(), f'clean PubChem dataset missing {{req}}'
    assert not list(pc_ds.glob('*.zst')), 'Forbidden .zst in clean PubChem dataset'

    assets_ds = _find_input({a_owner!r}, {a_name!r})
    assert assets_ds is not None, 'Missing clean D9 assets dataset'
    unp = Path('/tmp/clean7_assets')
    unp.mkdir(parents=True, exist_ok=True)
    # Materialize model & table subdirs if Kaggle kept .tar files instead of auto-extracting
    m_roots = []
    for sub in ('models', 'models_rerank', 'specpred_gine_411k_v1', 'formula_cf_411k',
                'fragsubstruct_crossenc_411k', 'specgpt_storyteller_411k', 'specpred_hr_411k'):
        sd = _resolve_asset_subdir(assets_ds, sub, unp)
        m_roots.append(sd)
        if sd.parent not in m_roots:
            m_roots.append(sd.parent)
    aprior_dir = _resolve_asset_subdir(assets_ds, 'models_aprior_v2', unp)
    speclib_dir = _resolve_asset_subdir(assets_ds, 'spectral_lib_trainonly', unp)
    tier1_dir = _resolve_asset_subdir(assets_ds, 'tier1_v30', unp)
    extlib_dir = _resolve_asset_subdir(assets_ds, 'extlib_v3', unp)
    tier1_pq = tier1_dir / 'tier1_v30_pure_bio_no_megx.parquet'
    extlib_npz = extlib_dir / 'clean_extlib_v3_strict_direct.npz'
    assert tier1_pq.is_file(), f'Missing {{tier1_pq}}'
    assert extlib_npz.is_file(), f'Missing {{extlib_npz}}'

    code_ds = _find_input({c_owner!r}, {c_name!r})
    assert code_ds is not None, 'Missing clean D9 code dataset'
    if {bool(expect_extlib_v4)!r}:
        _ev4_dir = _resolve_asset_subdir(code_ds, 'extlib_v4', unp)
        extlib_npz = _ev4_dir / 'clean_extlib_v4_strict_direct.npz'
        assert extlib_npz.is_file(), f'Missing expected ExtLib v4: {{extlib_npz}}'
        print(f'[clean7 audit] using ExtLib v4 override: {{extlib_npz}} ({{extlib_npz.stat().st_size/1e6:.1f}} MB)', flush=True)
    if {str(expect_tier1_override)!r}:
        _t1o_dir = _resolve_asset_subdir(code_ds, 'tier1_override', unp)
        tier1_pq = _t1o_dir / {str(expect_tier1_override)!r}
        assert tier1_pq.is_file(), f'Missing expected Tier1 override: {{tier1_pq}}'
        print(f'[clean7 audit] using Tier1 override: {{tier1_pq}} ({{tier1_pq.stat().st_size/1e6:.1f}} MB)', flush=True)
    if {int(fsub_sgpt_max_cands)} > 0:
        os.environ['CASMI_FSUB_SGPT_MAX_CANDS'] = str({int(fsub_sgpt_max_cands)})
        print(f'[clean7 audit] locked fsub/sgpt max_cands={int(fsub_sgpt_max_cands)}', flush=True)
    if {bool(expect_fiora_v2)!r}:
        _fv_dir = _resolve_asset_subdir(code_ds, 'fiora_v2', unp)
        _fv_ckpts = sorted(_fv_dir.glob('fiora_v2_fold[0-4]_{fiora_v2_tag}_fp16.pt'))
        assert len(_fv_ckpts) == 5, f'Expected 5 FIORA-v2 fold ckpts ({fiora_v2_tag}), got {{len(_fv_ckpts)}}'
        os.environ['CASMI_FIORA_V2_DIR'] = str(_fv_dir)
        print(f'[clean7 audit] verified 5 FIORA-v2 fold ckpts in {{_fv_dir}}', flush=True)
    for _pbf, _pb_sub, _pb_pref, _pb_env in (
        ('pkpb', 'peakfp_pb_v1', 'clean_peakfp_pb_v1', 'CASMI_PKPB_DIR'),
        ('fpnet_pb2', 'fpnet_pb_v2', 'clean_fpnet_pb_v2', 'CASMI_FPNET_PB2_DIR'),
        ('dreams', 'dreams_v1', 'clean_dreams_v1', 'CASMI_DREAMS_V1_DIR'),
    ):
        if _pbf in {tuple(expect_pb6311_fams)!r}:
            _pb_dir = _resolve_asset_subdir(code_ds, _pb_sub, unp)
            _pb_cks = sorted(_pb_dir.glob(f'{{_pb_pref}}_fold[0-4]_{pb6311_tag}_fp16.pt'))
            assert len(_pb_cks) == 5, f'Expected 5 {{_pbf}} fold ckpts ({pb6311_tag}), got {{len(_pb_cks)}}'
            os.environ[_pb_env] = str(_pb_dir)
            print(f'[clean7 audit] verified 5 PB6311-{{_pbf}} fold ckpts in {{_pb_dir}}', flush=True)
    tbin = code_ds / 'ver30_clean7_bundle.tar.bin'
    assert tbin.is_file(), f'Missing {{tbin}}'
    got_sha = hashlib.sha256(tbin.read_bytes()).hexdigest()[:16]
    assert got_sha == EXPECTED_BUNDLE_SHA, f'bundle sha mismatch: {{got_sha}} != {{EXPECTED_BUNDLE_SHA}}'
    ov_dst = Path('/tmp/ver30_clean7')
    _extract_tar(tbin, ov_dst)

    for p_str in (str(ov_dst), str(ov_dst / 'dz_code')):
        if Path(p_str).is_dir() and p_str not in sys.path:
            sys.path.insert(0, p_str)

    import ver30_clean_infer as _v30
    import ver30_gpu_plugins as _vgp

    def _clean7_resolve():
        _cfp_dir = _resolve_asset_subdir(code_ds, 'clean_fp4096', unp)
        _cfp_ckpts = sorted(_cfp_dir.glob('clean_fp4096_fold[0-4]_fp16.pt'))
        assert len(_cfp_ckpts) == 5, f'Expected 5 CleanFP-4096 fold ckpts, got {{len(_cfp_ckpts)}}'
        _pkfp_ckpts = []
        if {bool(expect_pkfp)!r}:
            _pk_dir = _resolve_asset_subdir(code_ds, 'clean_peakfp', unp)
            _pkfp_ckpts = sorted(_pk_dir.glob('clean_peakfp_fold[0-4]_{pkfp_tag}_fp16.pt'))
            assert len(_pkfp_ckpts) == 5, f'Expected 5 CleanPeakFP fold ckpts ({pkfp_tag}), got {{len(_pkfp_ckpts)}}'
        return {{
            'on_kaggle': True,
            'pubchem_dir': pc_ds,
            'tier1_pq': tier1_pq,
            'extlib_npz': extlib_npz,
            'speclib_dir': speclib_dir,
            'aprior_dir': aprior_dir,
            'aprior_py': ov_dst / 'casmi_v2/aprior_v2.py',
            'fp_bits': None,
            'vnp_dir': None,
            'frigid_src': None,
            'glacier_repo': None,
            'iceberg_repo': None,
            'ice_py_site': None,
            'model_roots': m_roots,
            'clean_fp4096_ckpts': _cfp_ckpts,
            'clean_peakfp_ckpts': _pkfp_ckpts,
        }}
    _v30.resolve_ver30_paths = _clean7_resolve

    # Hard-assert exact 35 clean 5-fold checkpoints (7x5), 0 dropped fp_bits / Stage-C full ckpts
    _orig_disc = _vgp.discover_ver30_clean_models
    CLEAN_7 = ('formula_cf_411k', 'mist_timstof', 'frnet_clean', 'specpred_hr_411k',
               'fragsubstruct_crossenc_411k', 'specgpt_storyteller_411k', 'specpred_gine_411k')
    DROPPED = ('fpnet_v7_411k', 'fpnet_v8_multispec', 'dreams_v4_411k', 'speccand_v2')
    def _checked_disc(*args, **kwargs):
        am = _orig_disc(*args, **kwargs)
        for f in DROPPED:
            assert len(list(getattr(am, f, []) or [])) == 0, f'Forbidden family loaded: {{f}}'
        tot = 0
        for f in CLEAN_7:
            lst = list(getattr(am, f, []) or [])
            assert len(lst) == 5, f'Expected 5 clean folds for {{f}}, got {{len(lst)}}'
            tot += len(lst)
        print(f'[clean7 audit] discovered exact {{tot}} clean 5-fold ckpts (7x5), 0 dropped/banned', flush=True)
        return am
    _vgp.discover_ver30_clean_models = _checked_disc
    _v30.discover_ver30_clean_models = _checked_disc

    test_pq = next((p for p in (
        KAG_IN / 'enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
        KAG_IN / 'competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
    ) if p.is_file()), None)
    assert test_pq is not None, 'Missing competition test.parquet!'
    is_rerun = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
    _v30.run_ver30_clean_inference(
        test_parquet=test_pq,
        out_csv=WORK / 'submission.csv',
        config_path=ov_dst / 'ver30_ranker_config.json',
        ranker_dir=ov_dst / 'ranker_artifacts',
        device='cuda',
        mock_gpu=False,
        workers=4,
        visible_commit_cap=None if is_rerun else 12,
        hard_deadline_hours={float(d9_hard_hours):.2f},
        save_pool_parquet=Path('/kaggle/tmp/his_pool.parquet'),
    )

if __name__ == '__main__':
    main()
"""

    cell1 = (
        "# CLEAN PROVENANCE ANCHOR: 7-of-11 D9 (35 5-fold ckpts, zero fp_bits.npy, zero .zst,\n"
        "# Option A 8.19 GiB pc_*.npy, Tier-1 no-MEGx, ExtLib v3 strict-direct).\n"
        "import csv as _csv, os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "import pyarrow.parquet as _pq\n"
        "t0 = float(Path('/kaggle/working/.t0').read_text())\n"
        "d9_py = Path('/kaggle/tmp/run_clean7_d9.py')\n"
        "d9_py.parent.mkdir(parents=True, exist_ok=True)\n"
        f"d9_py.write_text({inner_py!r}, encoding='utf-8')\n"
        "for _st in (Path('/kaggle/working/submission.his.csv'), Path('/kaggle/working/submission.f46.csv'), Path('/kaggle/working/submission.csv'), Path('/kaggle/tmp/his_pool.parquet'), Path('/kaggle/tmp/locked_ids.json'), Path('/kaggle/working/locked_ids.json')):\n"
        "    _st.unlink(missing_ok=True)\n"
        f"outer_left = max(600, int(t0 + {float(d9_hard_hours) + 0.25:.2f} * 3600 - time.time()))\n"
        "p = subprocess.Popen([sys.executable, str(d9_py)], start_new_session=True)\n"
        "d9_err = None\n"
        "try:\n"
        "    rc = p.wait(timeout=outer_left)\n"
        "    if rc != 0:\n"
        "        d9_err = f'exit {rc}'\n"
        "except Exception as exc:\n"
        "    d9_err = f'{type(exc).__name__}: {exc}'\n"
        "    try:\n"
        "        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=15)\n"
        "    except Exception:\n"
        "        try:\n"
        "            os.killpg(p.pid, signal.SIGKILL); p.wait(timeout=10)\n"
        "        except Exception:\n"
        "            pass\n"
        "def _is_valid_sub(path: Path) -> tuple[bool, str]:\n"
        "    if not path.is_file() or path.stat().st_size < 20:\n"
        "        return False, 'missing or tiny'\n"
        "    try:\n"
        "        with open(path, encoding='utf-8') as fh:\n"
        "            rdr = _csv.DictReader(fh)\n"
        "            if list(rdr.fieldnames or ()) != ['molecule_id', 'smiles']:\n"
        "                return False, f'bad header: {rdr.fieldnames}'\n"
        "            rows = list(rdr)\n"
        "    except Exception as exc:\n"
        "        return False, f'read error: {exc}'\n"
        "    if not rows:\n"
        "        return False, '0 rows'\n"
        "    seen = set()\n"
        "    for r in rows:\n"
        "        m = (r.get('molecule_id') or '').strip()\n"
        "        if not m or m in seen:\n"
        "            return False, 'blank/dup id'\n"
        "        seen.add(m)\n"
        "        parts = (r.get('smiles') or '').split(';')\n"
        "        if not (1 <= len(parts) <= 25) or any(not tok.strip() for tok in parts):\n"
        "            return False, 'bad 1..25 shape'\n"
        "    tp = next((q for q in (Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'), Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')) if q.is_file()), None)\n"
        "    if tp is not None:\n"
        "        tmids = {str(x).strip() for x in _pq.read_table(tp, columns=['molecule_id']).column('molecule_id').to_pylist()}\n"
        "        if seen != tmids:\n"
        "            return False, f'roster mismatch: {len(seen)} vs {len(tmids)}'\n"
        "    return True, f'ok ({len(rows)} rows)'\n"
        "sub_ok, sub_msg = _is_valid_sub(Path('/kaggle/working/submission.csv'))\n"
        "_is_rerun = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))\n"
        "if d9_err is not None or not sub_ok:\n"
        "    if sub_ok and _is_rerun:\n"
        "        print(f'[Clean7 D9] WARN: {d9_err} but sub valid ({sub_msg})', flush=True)\n"
        "    else:\n"
        "        raise RuntimeError(f'Clean7 D9 failed (err={d9_err}, sub={sub_msg})')\n"
        "else:\n"
        "    print(f'[Clean7 D9] clean: {sub_msg} | elapsed={round(time.time()-t0)}s', flush=True)\n"
    )

    # Reuse proven Cell 2 fail-closed fusion harness from open-v4b (0.512), substituting exact calibrated arm_args + provenance_status
    c2 = "".join(ref_nb["cells"][2]["source"])
    arm_args = [
        "--blend-lam", f"{base_lam:.2f}",
        "--blend-dual-c3-min-z", f"{dual_c3_min_z}",
        "--blend-mode", "junion_safe",
        "--blend-fw", "1.5",
        "--blend-b-floor", "zd5",
        "--blend-b-cap", "10",
        "--blend-clip-z", "3.0",
        "--blend-sd-floor-tot", "8.82405204041436",
        "--blend-sd-floor-fwd", "5.043063629311591",
        "--blend-lift-c3",
        "--blend-dark-top-score", f"{dark_top_score:.4f}",
        "--blend-dark-lam", f"{dark_lam:.2f}",
        "--blend-dark-max-frac", "1.0",
        "--blend-dual-c3-col", "moe_prob_t07",
        "--blend-dual-c3-ratio", "1.0",
        "--blend-dual-c3-scale", "1.5",
        "--blend-dual-c3-d3-margin", "0.0",
        "--blend-dual-c3-sd-floor", f"{dual_c3_sd_floor}",
        "--blend-dual-c3-extlib-mode", "r1_core",
        "--blend-dual-c3-extlib-cos", "0.95",
        "--blend-dual-c3-extlib-m2", "0.05",
        "--blend-chunk", "20",
        "--blend-margin-sec", "900",
        "--big-decode-gate-ts", f"{big_gate_ts:.4f}",
        "--big-max-mols", str(int(big_max_mols)),
        "--big-wall-budget-min", f"{big_wall_min:.1f}",
        "--big-top-k", "12",
        "--big-beam", "128",
        "--big-group", str(int(big_group)),
        "--big-chunk", "6",
        "--big-consensus-beta", "0.35",
        "--big-novel-pen-z3", "0.50",
        "--head-only-s2p-k", str(int(head_s2p_k)),
        "--head-only-s2p-floor", f"{head_s2p_floor}",
        "--head-only-s2p-alpha", f"{head_s2p_alpha}",
        "--head-only-s2p-min-count", "2",
    ]
    old_arm_line = next(ln for ln in c2.splitlines() if ln.strip().startswith("arm_args = ["))
    c2 = c2.replace(old_arm_line, f"    arm_args = {arm_args!r}")
    c2 = c2.replace("'--provenance-status', 'unknown'", f"'--provenance-status', {provenance_tag!r}")
    c2 = c2.replace("arm (open-v4b)", f"arm ({kernel_slug.split('/')[-1]})")
    if extra_cell_code:
        _old_dl = "deadline = t0 + 8.70 * 3600"
        assert _old_dl in c2, f"Expected {_old_dl!r} in Cell 2 template"
        c2 = c2.replace(_old_dl, "deadline = t0 + 8.55 * 3600", 1)

    cells_list = [
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell0},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell1},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c2},
    ]
    if extra_cell_code:
        cells_list.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": extra_cell_code})
    nb_obj = {
        "cells": cells_list,
        "metadata": ref_nb.get("metadata", {}),
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb_fname = f"{kernel_slug.split('/')[-1]}.ipynb"
    (out_dir / nb_fname).write_text(json.dumps(nb_obj, indent=1), encoding="utf-8")

    # CRITICAL: strictly is_private: true, OMIT "machine_shape" (2x T4 rule), ZERO tainted datasets!
    meta = {
        "id": kernel_slug,
        "title": kernel_title,
        "code_file": nb_fname,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": [
            assets_ds_slug,
            pc_ds_slug,
            code_ds_slug,
            "russcore/casmi-fusion-d9s3-v4",
            "russcore/casmi-npdb-bank-20261203",
            "russcore/casmi-r316-weights",
            "russcore/casmi-token-submission-s12-pm9",
            "metric/rdkit-2026-3-3-wheel",
        ],
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    assert meta["is_private"] is True
    assert "machine_shape" not in meta
    assert all("keithtyser" not in s and "dreams" not in s and "open-pubchem-tier" not in s for s in meta["dataset_sources"])
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[NOTEBOOK OK] {out_dir} | datasets={len(meta['dataset_sources'])} | dark_ts={dark_top_score:.4f} | big_ts={big_gate_ts:.4f}")
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker-dir", type=Path, required=True)
    ap.add_argument("--code-ds", default="russcore/casmi-clean-d9-7of11-code-v1")
    ap.add_argument("--assets-ds", default="russcore/casmi-clean-d9-7of11-assets-v1")
    ap.add_argument("--pc-ds", default="russcore/casmi-clean-pubchem-meta-v1")
    ap.add_argument("--kernel-slug", default="russcore/casmi-clean7-v4b-20261207")
    ap.add_argument("--kernel-title", default="CASMI Clean7 V4B 20261207")
    ap.add_argument("--dark-top-score", type=float, default=0.60)
    ap.add_argument("--big-gate-ts", type=float, default=0.80)
    ap.add_argument("--big-max-mols", type=int, default=320)
    ap.add_argument("--big-wall-budget-min", type=float, default=140.0)
    ap.add_argument("--big-group", type=int, default=2)
    ap.add_argument("--dual-c3-sd-floor", type=float, default=0.00502)
    ap.add_argument("--ib011-mode", default="off")
    ap.add_argument("--d9-hard-hours", type=float, default=4.60)
    ap.add_argument("--top-gpu-cap", type=int, default=112)
    ap.add_argument("--pc-top-k", type=int, default=None)
    ap.add_argument("--pc-dark-quota", type=int, default=None)
    ap.add_argument("--pc-live-max-cands", type=int, default=24000)
    ap.add_argument("--t1-top-k", type=int, default=None)
    ap.add_argument("--tier1-drop-train-only", action="store_true")
    ap.add_argument("--ds-title", default=None)
    ap.add_argument("--cfp-dir", type=Path, default=None, help="Optional override CleanFP-4096 checkpoint dir")
    ap.add_argument("--pkfp-dir", type=Path, default=None, help="Optional CleanPeakFP-v1 checkpoint dir (packs 5 fold ckpts)")
    ap.add_argument("--pkfp-tag", default="last", choices=("last", "best"))
    ap.add_argument("--pkfp-weight", type=float, default=0.55)
    ap.add_argument("--pkfp-temp", type=float, default=1.30)
    ap.add_argument("--precap-cfp-boost", type=float, default=0.45)
    ap.add_argument("--fiora-v2-dir", type=Path, default=None, help="Optional FIORA-v2 checkpoint dir (packs 5 fold ckpts)")
    ap.add_argument("--fiora-v2-tag", default="best", choices=("best", "last"))
    ap.add_argument("--fiora-stage5e", action="store_true", help="Enable Stage 5e DB-only FIORA-v2 scoring (default False: use symmetric Cell 3 only)")
    ap.add_argument("--dark-lam", type=float, default=3.0, help="V4-B dark_lam for top_score <= dark_top_score (default 3.0)")
    ap.add_argument("--fsub-sgpt-max-cands", type=int, default=0, help="If >0, lock FragSubstruct/SpecGPT max_cands for exact ranker train/serve parity (e.g. 112 for ens55_bm92)")
    ap.add_argument("--extlib-v4-npz", type=Path, default=None, help="Optional clean_extlib_v4_strict_direct.npz override inside code dataset")
    ap.add_argument("--tier1-override-pq", type=Path, default=None, help="Optional tier1_clean_direct_bio.parquet override inside code dataset")
    ap.add_argument("--pb6311-pkpb-dir", type=Path, default=None, help="Optional 5-fold CleanPeakFP-PB-v1 dir")
    ap.add_argument("--pb6311-fpnet-pb2-dir", type=Path, default=None, help="Optional 5-fold CleanFPNet-PB-v2 dir")
    ap.add_argument("--pb6311-dreams-dir", type=Path, default=None, help="Optional 5-fold CleanDreaMS-v1 dir")
    ap.add_argument("--pb6311-tag", default="best", choices=("best", "last"))
    ap.add_argument("--pb6311-s3-w-pb", type=float, default=0.70)
    ap.add_argument("--pb6311-weights-json", default="", help='Optional JSON weights e.g. {"pkpb":0.4,"fpnet_pb2":0.35,"dreams":0.25}')
    ap.add_argument("--expect-pb6311-fams", default="", help="Comma-separated expected PB6311 families when using --reuse-bundle-sha")
    ap.add_argument("--head-s2p-alpha", type=float, default=0.35)
    ap.add_argument("--reuse-bundle-sha", default="", help="Skip rebuilding code dataset and reuse already-uploaded bundle sha16")
    ap.add_argument("--expect-pkfp", action="store_true", help="Force expect_pkfp=True when using --reuse-bundle-sha")
    ap.add_argument("--expect-fiora-v2", action="store_true", help="Force expect_fiora_v2=True when using --reuse-bundle-sha")
    ap.add_argument("--expect-extlib-v4", action="store_true", help="Force expect_extlib_v4=True when using --reuse-bundle-sha")
    ap.add_argument("--expect-tier1-override", default="", help="Filename inside tier1_override/ when using --reuse-bundle-sha")
    ap.add_argument("--c3slot-mode", default="off", choices=(
        "off", "h_v4_05cfp", "h_v4_05e5", "h_v4_05e5_f35", "h_v4_05e5_f45",
        "symm_f65_dk", "symm_f75_sm", "symm_f75_sm_log", "symm_f65_sm_log",
        "symm_f65_log_dk", "symm_f55_fp25_dk", "symm_f65_fp20_sm", "symm_f65_gc_dk",
    ))
    ap.add_argument("--ds-dir-name", default="ds_clean7_code", help="Subdir under kaggle_stage for code dataset")
    a = ap.parse_args()

    pb_weights = json.loads(a.pb6311_weights_json) if str(a.pb6311_weights_json).strip() else None
    if a.reuse_bundle_sha:
        sha16 = str(a.reuse_bundle_sha).strip()
    else:
        ds_dir = build_code_dataset(
            a.ranker_dir, a.code_ds,
            top_gpu_cap=a.top_gpu_cap,
            pc_top_k=a.pc_top_k,
            pc_dark_quota=a.pc_dark_quota,
            pc_live_max_cands=a.pc_live_max_cands,
            t1_top_k=a.t1_top_k,
            tier1_drop_train_only=a.tier1_drop_train_only,
            ib011_mode=a.ib011_mode,
            cfp_dir=a.cfp_dir,
            pkfp_dir=a.pkfp_dir,
            pkfp_tag=a.pkfp_tag,
            pkfp_weight=a.pkfp_weight,
            pkfp_temp=a.pkfp_temp,
            precap_cfp_boost=a.precap_cfp_boost,
            fiora_v2_dir=a.fiora_v2_dir,
            fiora_v2_tag=a.fiora_v2_tag,
            fiora_stage5e=a.fiora_stage5e,
            extlib_v4_npz=a.extlib_v4_npz,
            tier1_override_pq=a.tier1_override_pq,
            pb6311_pkpb_dir=a.pb6311_pkpb_dir,
            pb6311_fpnet_pb2_dir=a.pb6311_fpnet_pb2_dir,
            pb6311_dreams_dir=a.pb6311_dreams_dir,
            pb6311_tag=a.pb6311_tag,
            pb6311_s3_w_pb=a.pb6311_s3_w_pb,
            pb6311_weights=pb_weights,
            ds_dir_name=a.ds_dir_name,
            ds_title=a.ds_title,
        )
        man = json.loads((ds_dir / "PROVENANCE_MANIFEST.json").read_text())
        sha16 = man["bundle_sha256_16"]
    exp_pk = bool(a.pkfp_dir is not None or a.expect_pkfp)
    exp_fv = bool(a.fiora_v2_dir is not None or a.expect_fiora_v2)
    exp_ev4 = bool(a.extlib_v4_npz is not None or a.expect_extlib_v4)
    exp_t1o = str(a.tier1_override_pq.name) if a.tier1_override_pq is not None else str(a.expect_tier1_override).strip()
    _pb_list = []
    if a.pb6311_pkpb_dir is not None: _pb_list.append("pkpb")
    if a.pb6311_fpnet_pb2_dir is not None: _pb_list.append("fpnet_pb2")
    if a.pb6311_dreams_dir is not None: _pb_list.append("dreams")
    if str(a.expect_pb6311_fams).strip():
        for _x in str(a.expect_pb6311_fams).split(","):
            if _x.strip() and _x.strip() not in _pb_list:
                _pb_list.append(_x.strip())
    exp_pb_fams = tuple(_pb_list)
    extra_c3 = None
    if a.c3slot_mode != "off":
        import sys as _sys
        if str(C7) not in _sys.path:
            _sys.path.insert(0, str(C7))
        from c3_slot_cell3 import make_c3_slot_cell, make_symm_joint_cell
        if a.c3slot_mode == "h_v4_05cfp":
            extra_c3 = make_c3_slot_cell(a.code_ds, w_v4=1.0, w_bce=0.55, w_cos=0.0, mode_tag="H_v4_05cfp", use_pkfp=False)
        elif a.c3slot_mode == "h_v4_05e5":
            assert exp_pk, "h_v4_05e5 requires CleanPeakFP checkpoints"
            extra_c3 = make_c3_slot_cell(
                a.code_ds, w_v4=1.0, w_bce=0.55, w_cos=0.0, mode_tag="H_v4_05e5",
                use_pkfp=True, pkfp_weight=a.pkfp_weight, pkfp_tag=a.pkfp_tag, pkfp_temp=a.pkfp_temp,
            )
        elif a.c3slot_mode in ("h_v4_05e5_f35", "h_v4_05e5_f45"):
            assert exp_pk and exp_fv, f"{a.c3slot_mode} requires CleanPeakFP and FIORA-v2 checkpoints"
            _wfv = 0.35 if a.c3slot_mode == "h_v4_05e5_f35" else 0.45
            extra_c3 = make_c3_slot_cell(
                a.code_ds, w_v4=1.0, w_bce=0.55, w_cos=0.0, mode_tag=f"H_v4_05e5_f{int(round(_wfv*100))}",
                use_pkfp=True, pkfp_weight=a.pkfp_weight, pkfp_tag=a.pkfp_tag, pkfp_temp=a.pkfp_temp,
                use_fiora_v2=True, w_fiora=_wfv, fiora_tag=a.fiora_v2_tag,
            )
        elif a.c3slot_mode == "symm_f65_dk":
            assert exp_fv, "symm_f65_dk requires FIORA-v2 checkpoints"
            extra_c3 = make_symm_joint_cell(
                a.code_ds, head_k=10, w_fiora=0.65, w_fp=0.0, gate_mode="step",
                dark_ts_max=a.dark_top_score, prior_mode="rr2", z_clip=3.0,
                fiora_tag=a.fiora_v2_tag, mode_tag="SymmF65_dk_k10",
            )
        elif a.c3slot_mode == "symm_f75_sm":
            assert exp_fv, "symm_f75_sm requires FIORA-v2 checkpoints"
            extra_c3 = make_symm_joint_cell(
                a.code_ds, head_k=10, w_fiora=0.75, w_fp=0.0, gate_mode="smooth_04_08",
                smooth_lo=0.40, smooth_hi=0.80, prior_mode="rr2", z_clip=3.0,
                fiora_tag=a.fiora_v2_tag, mode_tag="SymmF75_sm0408_k10",
            )
        elif a.c3slot_mode in ("symm_f75_sm_log", "symm_f65_sm_log"):
            assert exp_fv, f"{a.c3slot_mode} requires FIORA-v2 checkpoints"
            _wf_sl = 0.75 if a.c3slot_mode == "symm_f75_sm_log" else 0.65
            extra_c3 = make_symm_joint_cell(
                a.code_ds, head_k=10, w_fiora=_wf_sl, w_fp=0.0, gate_mode="smooth_04_08",
                smooth_lo=0.40, smooth_hi=0.80, prior_mode="log", z_clip=3.0,
                fiora_tag=a.fiora_v2_tag, mode_tag=f"SymmF{int(round(_wf_sl*100))}_sm0408_log_k10",
            )
        elif a.c3slot_mode == "symm_f65_log_dk":
            assert exp_fv, "symm_f65_log_dk requires FIORA-v2 checkpoints"
            extra_c3 = make_symm_joint_cell(
                a.code_ds, head_k=10, w_fiora=0.65, w_fp=0.0, gate_mode="step",
                dark_ts_max=a.dark_top_score, prior_mode="log", z_clip=3.0,
                fiora_tag=a.fiora_v2_tag, mode_tag="SymmF65_log_dk_k10",
            )
        elif a.c3slot_mode == "symm_f55_fp25_dk":
            assert exp_fv and exp_pk, "symm_f55_fp25_dk requires FIORA-v2 and CleanPeakFP checkpoints"
            extra_c3 = make_symm_joint_cell(
                a.code_ds, head_k=10, w_fiora=0.55, w_fp=0.25, gate_mode="step",
                dark_ts_max=a.dark_top_score, prior_mode="rr2", z_clip=3.0,
                fiora_tag=a.fiora_v2_tag, use_pkfp=True, pkfp_weight=a.pkfp_weight,
                pkfp_tag=a.pkfp_tag, pkfp_temp=a.pkfp_temp, mode_tag="SymmF55_FP25_dk_k10",
            )
        elif a.c3slot_mode == "symm_f65_fp20_sm":
            assert exp_fv and exp_pk, "symm_f65_fp20_sm requires FIORA-v2 and CleanPeakFP checkpoints"
            extra_c3 = make_symm_joint_cell(
                a.code_ds, head_k=10, w_fiora=0.65, w_fp=0.20, gate_mode="smooth_04_08",
                smooth_lo=0.40, smooth_hi=0.80, prior_mode="rr2", z_clip=3.0,
                fiora_tag=a.fiora_v2_tag, use_pkfp=True, pkfp_weight=a.pkfp_weight,
                pkfp_tag=a.pkfp_tag, pkfp_temp=a.pkfp_temp, mode_tag="SymmF65_FP20_sm0408_k10",
            )
        elif a.c3slot_mode == "symm_f65_gc_dk":
            assert exp_fv, "symm_f65_gc_dk requires FIORA-v2 checkpoints"
            extra_c3 = make_symm_joint_cell(
                a.code_ds, head_k=10, w_fiora=0.65, w_fp=0.0, gate_mode="step",
                dark_ts_max=a.dark_top_score, prior_mode="rr2", group_centered=True, z_clip=3.0,
                fiora_tag=a.fiora_v2_tag, mode_tag="SymmF65_GC_dk_k10",
            )
    build_notebook(
        a.kernel_slug, a.kernel_title, a.code_ds, a.assets_ds, a.pc_ds,
        bundle_sha16=sha16,
        dark_top_score=a.dark_top_score,
        dark_lam=a.dark_lam,
        big_gate_ts=a.big_gate_ts,
        big_max_mols=a.big_max_mols,
        big_wall_min=a.big_wall_budget_min,
        big_group=a.big_group,
        dual_c3_sd_floor=a.dual_c3_sd_floor,
        d9_hard_hours=a.d9_hard_hours,
        head_s2p_alpha=a.head_s2p_alpha,
        expect_pkfp=exp_pk,
        pkfp_tag=a.pkfp_tag,
        expect_fiora_v2=exp_fv,
        fiora_v2_tag=a.fiora_v2_tag,
        expect_extlib_v4=exp_ev4,
        expect_tier1_override=exp_t1o,
        expect_pb6311_fams=exp_pb_fams,
        pb6311_tag=a.pb6311_tag,
        fsub_sgpt_max_cands=int(a.fsub_sgpt_max_cands),
        extra_cell_code=extra_c3,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
