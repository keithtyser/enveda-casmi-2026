"""Build a new, local Model /6 directory on CPU.

Run beside the WS63 runtime files. Pass --selection-json a seven-slot mapping
or the WS62 ablation report. Use --dry-run to check paths without writing files.
The parent FM checkpoints are the exact Model /3 bytes used by WS62. The two
parent XXL readers come from the V20 polish runs.
"""
from __future__ import annotations
import os

import argparse
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import zlib

import torch

import v18_supergraft_overlay as overlay

BASE = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
ROOT = Path(__file__).resolve().parent
MANIFEST = overlay.V18_MANIFEST
METADATA = "model-instance-metadata.json"
SLOTS = overlay.MODEL6_SLOTS
MIST, ISO = "v19_mist_xxl", "v19_isocross_xxl"
MIN_COS = 0.9999
INDEX_SHA256 = "fa44ce5b52a6a3f81fd518b71199efc5ea73845c0976f15c187b511049a442c8"
CHOICES = ("parent", "v21_pure", "v21_soup")
ARCH = {
    "r316_soup50": "r316", "nps_v14_soup50": "npspec", "l11_v14_hard16": "long11",
    "l10_v15": "long10", "t7_v15": "t7",
}
WS62 = {slot.split("_", 1)[0]: slot for slot in ARCH}
WS62.update(mist_xxl=MIST, isocross_xxl=ISO)
READERS = {
    MIST: ("v20_mist_xxl_polish", "v21_mist_xxl_instdrop", "v19_mist_xxl_synth"),
    ISO: ("v20_isocross_xxl_polish", "v21_isocross_xxl_full80", "v19_isocross_xxl"),
}


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key {name!r}")
        result[name] = value
    return result


def _read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object)


def _write_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def read_selection(path: Path, include_slots=None) -> dict[str, str]:
    """Resolve a canonical selection or the per-slot winner records from WS62."""
    names = SLOTS if include_slots is None else tuple(include_slots)
    if not names or len(set(names)) != len(names) or not set(names) <= set(SLOTS):
        raise ValueError(f"Expected distinct --include-slots from {SLOTS}")
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object with slot choices")
    picks = raw.get("model6_recommendation", raw)
    if not isinstance(picks, dict):
        raise ValueError("Invalid model6_recommendation")
    if picks.keys() == WS62.keys():
        result = {}
        for short, slot in WS62.items():
            item = picks[short]
            parent = "V18" if slot in ARCH else "V20"
            options = {parent: "parent", "V21-pure": "v21_pure", "V21-soup": "v21_soup"}
            if (not isinstance(item, dict) or item.get("parent") != parent
                    or not isinstance(item.get("winner"), str) or item["winner"] not in options):
                raise ValueError(f"Invalid WS62 recommendation for {short}")
            result[slot] = options[item["winner"]]
        picks = result
    if set(picks) not in (set(SLOTS), set(names)) or any(v not in CHOICES for v in picks.values()):
        raise ValueError(f"Expected one choice from {CHOICES} per slot in {names}")
    return {slot: picks[slot] for slot in SLOTS if slot in names}


def checkpoint_path(base: Path, slot: str, choice: str, fold: int) -> Path:
    """Use the same exact filenames as WS62. Never substitute an available variant."""
    if slot not in SLOTS or choice not in CHOICES or type(fold) is not int or fold not in range(5):
        raise ValueError(f"Invalid checkpoint choice {slot} {choice} {fold}")
    runs = base / "runs"
    subdir = "soup_0.5" if choice == "v21_soup" else ""
    if slot in ARCH:
        if choice == "parent":
            return runs / "ws39_pkg/casmi26-v18-assets-v1-m3" / slot / f"fold{fold}.pt"
        arch = ARCH[slot]
        return (runs / "ws60_v21_fm_instdrop" / arch / subdir
                / f"v21_instdrop_{arch}_fold{fold}_best_fp16.pt")
    parent, upgraded, stem = READERS[slot]
    return runs / (parent if choice == "parent" else upgraded) / subdir / f"{stem}_fold{fold}_best_q8.pt"


def reference_path(src: Path, slot: str) -> Path:
    suffix = {MIST: ".pt", ISO: "_fp16.pt"}[slot]
    return src.with_name(src.name.removesuffix("_q8.pt") + suffix)


def _record(path, **fields):
    return dict(fields, bytes=path.stat().st_size, sha256=overlay._v18_sha256(path))


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _load_reference(path):
    # Bind the digest to the bytes actually used for the comparison.
    raw = path.read_bytes()
    return _load(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()


def _cosine(original, decoded):
    if (original.shape != decoded.shape or not original.numel()
            or not torch.isfinite(original).all() or not torch.isfinite(decoded).all()):
        raise ValueError("Invalid Q8 comparison shape or nonfinite values")
    x, y = original.flatten().double(), decoded.flatten().double()
    norm = x.norm() * y.norm()
    return float((x.dot(y) / norm).clamp(-1, 1)) if norm else float(torch.equal(x, y))


def _quantize(tensor):
    """Try Model /5 row scales first, then its smaller groups for outlier rows."""
    x = tensor.detach().float()
    width = x.shape[1]
    best = -1.
    for group in dict.fromkeys((width, 32, 8)):
        if group > width:
            continue
        blocks = torch.nn.functional.pad(x, (0, -width % group)).view(len(x), -1, group)
        scales = (blocks.abs().amax(2) / 127).clamp_min(2. ** -24).half()
        q = (blocks / scales.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        entry = dict(__q8__=True, q=q.flatten(1)[:, :width].contiguous(), s=scales)
        if group == width:
            entry["s"] = scales[:, 0]
        else:
            entry["group"] = group
        cosine = _cosine(x, overlay.dequant_q8(entry))
        if cosine > best:
            chosen, best = entry, cosine
        if best >= .99995:
            break
    if best < MIN_COS:
        raise ValueError(f"LoRA Q8 cosine {best:.8f} below {MIN_COS}")
    return chosen


def _quality(cosines, path):
    if not cosines:
        raise ValueError(f"No Q8 matrices in {path}")
    worst = min(cosines, key=cosines.get)
    if not MIN_COS <= cosines[worst] <= 1:
        raise ValueError(f"Q8 cosine below {MIN_COS} on {path} {worst}")
    return dict(n_q8=len(cosines), min_cos=cosines[worst], worst_factor=worst)


def _adapter(src, dst, slot, choice, fold, parent_files):
    rank, alpha = overlay.model6_lora_config(slot, choice)
    arch = ARCH[slot]
    inherited = choice == "parent"
    if inherited:
        # WS62 scored these Q8 bytes. Retain their audited per-fold minimum.
        rel = f"{slot}/fold{fold}.pt"
        old = parent_files.get(rel, {})
        shutil.copyfile(src, dst)
        if (_record(dst, **old) != old or old.get("family") != slot
                or type(old.get("fold")) is not int or old["fold"] != fold
                or old.get("backbone", arch) != arch or (old.get("rank"), old.get("alpha")) != (rank, alpha)
                or type(old.get("min_cos")) not in (float, int) or not MIN_COS <= old["min_cos"] <= 1):
            raise ValueError(f"Parent SHA-256, bytes or metadata mismatch for {src}")
        ck = _load(dst)
    else:
        ck, digest = _load_reference(src)
    cfg, meta, state = ck["config"], ck["meta"], ck["lora_state"]
    if (ck["backbone"] != arch or meta.get("arch", arch) != arch
            or type(meta.get("fold")) is not int or meta["fold"] != fold or ck.get("fold", fold) != fold
            or type(cfg.get("r")) is not int or cfg.get("rank", rank) != rank
            or (cfg["r"], cfg["alpha"]) != (rank, alpha)):
        raise ValueError(f"Wrong LoRA architecture, fold, rank or alpha in {src}")
    if not inherited:
        soup = choice == "v21_soup"
        stage = "v21_instdrop_soup" if soup else "v21_instdrop"
        if meta.get("stage") != stage or meta.get("soup_alpha") != (.5 if soup else None):
            raise ValueError(f"Wrong WS60 variant in {src}")
    layers = {key[:-7] for key in state if key.endswith(".lora_A")}
    if not layers or set(state) != {f"{name}.lora_{ab}" for name in layers for ab in "AB"}:
        raise ValueError(f"Missing LoRA factor pair in {src}")
    packed, layout = {}, {}
    for key, value in sorted(state.items()):
        if inherited:
            if not isinstance(value, dict) or value.get("__q8__") is not True:
                raise ValueError(f"Invalid parent Q8 factor in {src} {key}")
            value = overlay.dequant_q8(value)
        elif not torch.is_tensor(value) or value.dtype != torch.float16:
            raise ValueError(f"Expected FP16 LoRA factor in {src} {key}")
        axis = 0 if key.endswith(".lora_A") else 1
        if (value.ndim != 2 or not value.numel() or value.shape[axis] != rank
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid LoRA shape or values in {src} {key}")
        layout[key] = tuple(value.shape)
        if not inherited:
            packed[key] = _quantize(value)
    identity = (layout, cfg, meta.get("base_sha256"))
    if inherited:
        if old.get("n_q8") != len(layout):
            raise ValueError(f"Wrong parent factor count in {src}")
        return old, identity
    torch.save(dict(lora_state=packed, backbone=arch, config=cfg, meta=meta), dst)
    restored = _load(dst)["lora_state"]
    cosines = {k: _cosine(v, overlay.dequant_q8(restored[k])) for k, v in state.items()}
    return _record(dst, **_quality(cosines, src), rank=rank, alpha=alpha, backbone=arch,
                   provenance=meta, reference_sha256=digest), identity


def _reader(src, dst, slot, choice, fold):
    shutil.copyfile(src, dst)
    ck = _load(dst)
    ref, digest = _load_reference(reference_path(src, slot))
    expected_format = "fp32" if slot == MIST else "fp16"
    if (ck["format"] != "q8" or ref["format"] != expected_format
            or ck["model"] != ref["model"] or ck["model"] != READERS[slot][2]
            or ck["cfg"] != ref["cfg"] or ck["meta"] != ref["meta"]
            or any(type(i) is not int or i != fold for i in (ck["fold"], ref["fold"], ck["meta"]["fold"]))
            or ("inst_drop_prob" in ck["meta"]) != (choice != "parent")
            or ck["meta"].get("soup_alpha") != (.5 if choice == "v21_soup" else None)):
        raise ValueError(f"Reader identity, format, fold or variant mismatch in {src}")
    actual, expected = ck["state_dict"], ref["state_dict"]
    if actual.keys() != expected.keys():
        raise ValueError(f"Different Q8 and reference keys in {src}")
    cosines = {}
    for key, x in expected.items():
        value = actual[key]
        if not torch.is_tensor(x) or x.dtype != (torch.float32 if slot == MIST else torch.float16):
            raise ValueError(f"Invalid {expected_format} reference tensor {key} in {src}")
        if x.ndim == 2:
            if not isinstance(value, dict) or value.get("__q8__") is not True:
                raise ValueError(f"Missing Q8 matrix {key} in {src}")
            cosines[key] = _cosine(x, overlay.dequant_q8(value))
        elif not torch.isfinite(x).all() or not torch.equal(x, value):
            raise ValueError(f"Changed unquantized parameter {key} in {src}")
    if slot == MIST and any(not torch.equal(ck[k], ref[k]) for k in ("q_m4k", "q_v1")):
        raise ValueError(f"Changed MIST priors in {src}")
    return _record(dst, **_quality(cosines, src), provenance=ck["meta"], reference_sha256=digest)


def _plan(args):
    selection = read_selection(args.selection_json, args.include_slots)
    paths = {}
    inputs = [ROOT / name for name in overlay.MODEL6_RUNTIME]
    for slot, choice in selection.items():
        folds = [checkpoint_path(args.base, slot, choice, i) for i in range(5)]
        paths[slot] = [str(p) for p in folds]
        inputs.extend(folds)
        if slot in READERS:
            inputs.extend(reference_path(p, slot) for p in folds)
        elif choice == "parent":
            inputs.append(folds[0].parent.parent / MANIFEST)
    for path in inputs:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty input: {path}")
    return dict(selection=selection, checkpoints=paths)


def _stage(dst, plan):
    selection = plan["selection"]
    files = {}
    for name in overlay.MODEL6_RUNTIME:
        path = dst / name
        shutil.copyfile(ROOT / name, path)
        if path.suffix == ".py":
            compile(path.read_bytes(), name, "exec")
        files[name] = _record(path)

    # workstation packs bytes without enumerating molecules. The regio worker
    # enforces the exact RDKit release again when it runs on Kaggle.
    index = zlib.decompress((dst / "regio_t1000.json.zlib").read_bytes())
    if hashlib.sha256(index).hexdigest() != INDEX_SHA256 or json.loads(index)["rdkit"] != "2026.03.3":
        raise ValueError("Wrong regio T1000 index or RDKit version")

    parent_files = None
    for slot, choice in selection.items():
        (dst / slot).mkdir()
        first = None
        for fold, source in enumerate(plan["checkpoints"][slot]):
            src = Path(source)
            rel = f"{slot}/fold{fold}.pt"
            if slot in ARCH:
                if choice == "parent" and parent_files is None:
                    parent = _read_json(src.parent.parent / MANIFEST)
                    if parent["schema"] != 1 or parent["dataset"] != overlay.V18_DATASET:
                        raise ValueError("Unexpected Model /3 manifest")
                    parent_files = parent["files"]
                entry, layout = _adapter(src, dst / rel, slot, choice, fold, parent_files)
                if first is not None and first != layout:
                    raise ValueError(f"Inconsistent LoRA layout or backbone across {slot} folds")
                first = layout
            else:
                entry = _reader(src, dst / rel, slot, choice, fold)
            files[rel] = dict(entry, family=slot, fold=fold)
        if slot in READERS:
            # Load the staged bytes through the inference loader, including its audit checks.
            loader = "load_folds" if slot == MIST else "load_ensemble"
            runtime = runpy.run_path(str(dst / f"{slot}_runtime.py"))
            runtime[loader](overlay.v18_model_paths(dst, slot), "cpu")

    payload = sum(entry["bytes"] for entry in files.values())
    manifest = dict(schema=1, dataset=overlay.V18_DATASET, model_version="6",
                    selection=selection, thresholds=dict.fromkeys(selection, MIN_COS),
                    ws57_prefixes={s: overlay.model6_prefix(s, c) for s, c in selection.items()},
                    files=files, payload_bytes=payload)
    _write_json(dst / MANIFEST, manifest)
    _write_json(dst / METADATA, dict(ownerSlug="keithtyser", modelSlug="casmi26-v18-assets-v1",
                                     instanceSlug="v18-supergraft", framework="PyTorch"))
    if payload + sum((dst / name).stat().st_size for name in (MANIFEST, METADATA)) >= overlay.V18_MAX_BYTES:
        raise ValueError("Model /6 exceeds the 1.5 GB budget")
    staged = runpy.run_path(str(dst / "v18_supergraft_overlay.py"))
    return staged["verify_v18_manifest"](dst, require_mist15=False)


def build(args):
    dst = args.dst.absolute()
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Choose a fresh --dst to preserve {dst}")
    plan = _plan(args)
    if args.dry_run:
        print(json.dumps(plan, sort_keys=True, indent=2))
        return plan
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ws63-", dir=dst.parent) as temp:
        stage = Path(temp) / "payload"
        stage.mkdir()
        old_bytecode, threads = sys.dont_write_bytecode, torch.get_num_threads()
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(stage))
        try:
            torch.set_num_threads(1)
            manifest = _stage(stage, plan)
        finally:
            torch.set_num_threads(threads)
            del sys.path[0]
            sys.dont_write_bytecode = old_bytecode
        stage.rename(dst)
    print(f"Verified {dst}  {manifest['payload_bytes']:,} B  manifest_sha256={overlay._v18_sha256(dst / MANIFEST)}")
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-json", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=BASE, help="workstation project root containing runs/")
    parser.add_argument("--dst", "--out-dir", type=Path, help="Fresh Model /6 output directory")
    parser.add_argument("--include-slots", nargs="+", help="Subset of slots, separated by spaces or commas")
    parser.add_argument("--dry-run", action="store_true", help="Check input paths only and print the plan")
    args = parser.parse_args(argv)
    if args.dst is None:
        args.dst = args.base / "runs/ws39_pkg/casmi26-v18-assets-v1-m6"
    if args.include_slots:
        args.include_slots = [s for field in args.include_slots for s in field.split(",")]
    return args


if __name__ == "__main__":
    build(parse_args())
