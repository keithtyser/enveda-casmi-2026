"""Build Model /5 locally on workstation from /4 and WS49, WS51 and WS52 exports.

Unpack the WS58 runtime next to this script. Point each swap flag at a folder
with five folds. Supply the floating reference alongside each Q8 reader.
The builder verifies a fresh staging directory before publishing it locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy
import shutil
import sys
import tempfile

import torch


BASE = Path("./data/runs/ws39_pkg")
SRC_M4 = BASE / "casmi26-v18-assets-v1-m4"
DST_M5 = BASE / "casmi26-v18-assets-v1-m5"
WS58_RT = Path(__file__).resolve().parent
MANIFEST = "v18_supergraft_manifest.json"
METADATA = "model-instance-metadata.json"
MIN_COS = .9999
MIST, ISO = "v19_mist_xxl", "v19_isocross_xxl_synth"
LORAS = {
    "r316": ("r316_soup50", "r316"),
    "r316-s2p": ("r316_s2p", "r316"),
    "nps": ("nps_v14_soup50", "npspec"),
    "l11": ("l11_v14_hard16", "long11"),
    "l10": ("v18_synth_long10_soup50", "long10"),
    "t7": ("v18_synth_t7_hard16", "t7"),
}
# /4's optional synthetic adapters were not the WS57 baseline. Keep those
# names distinct so a fit for the original reader cannot silently use them.
M4_PREFIXES = {
    "mist15": "m15", MIST: "m19", "v19_isocross_xxl": "xxl19", ISO: "xxl19_synth",
    "v18_synth_t7_hard16": "v18_synth", "v18_synth_long10_soup50": "v18_synth",
    "r316_soup50": "v18", "nps_v14_soup50": "v18", "l11_v14_hard16": "v18",
    "t7_v15": "v18", "l10_v15": "v18",
}


def sha256_file(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path, **fields):
    return dict(fields, bytes=path.stat().st_size, sha256=sha256_file(path))


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _cosine(x, y):
    if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Incompatible shapes or nonfinite Q8 comparison")
    x, y = x.flatten().double(), y.flatten().double()
    den = x.norm() * y.norm()
    return float((x.dot(y) / den).clamp(-1., 1.)) if den else float(torch.equal(x, y))


def _quantize(x, decode):
    """Use row scales when possible, then progressively finer groups."""
    x = x.detach().float()
    width = x.shape[1]
    best = -1.
    for group in (None, 32, 8):
        if group and group >= width:
            continue
        size = group or width
        blocks = torch.nn.functional.pad(x, (0, -width % size)).view(len(x), -1, size)
        scales = (blocks.abs().amax(2) / 127).clamp_min(2. ** -24).half()
        q = (blocks / scales.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        entry = dict(__q8__=True, q=q.flatten(1)[:, :width].contiguous(), s=scales)
        if group:
            entry["group"] = group
        else:
            entry["s"] = scales[:, 0]
        cosine = _cosine(x, decode(entry))
        if cosine > best:
            best, chosen = cosine, entry
        if best >= .99995:
            break
    if best < MIN_COS:
        raise ValueError(f"LoRA Q8 cosine {best:.8f} below {MIN_COS}")
    return chosen, best


def _lora_fold(src, dst, arch, fold, decode):
    ck = _load(src)
    cfg, meta, state = ck["config"], ck["meta"], ck["lora_state"]
    rank, alpha = cfg["r"], cfg["alpha"]
    if (ck["backbone"] != arch or meta.get("arch", arch) != arch
            or type(meta["fold"]) is not int or meta["fold"] != fold
            or (rank, alpha) not in ((64, 128), (128, 256))):
        raise ValueError(f"Wrong backbone, fold or LoRA configuration in {src}")
    layers = {key[:-7] for key in state if key.endswith(".lora_A")}
    if not layers or set(state) != {f"{name}.lora_{ab}" for name in layers for ab in "AB"}:
        raise ValueError(f"Missing LoRA factor pair in {src}")
    packed, cosines, layout = {}, {}, {}
    for key, value in sorted(state.items()):
        axis = 0 if key.endswith(".lora_A") else 1
        if (not torch.is_tensor(value) or value.dtype != torch.float16 or value.ndim != 2
                or not value.numel() or value.shape[axis] != rank
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid FP16 LoRA factor {src} {key}")
        layout[key] = tuple(value.shape)
        packed[key], cosines[key] = _quantize(value, decode)
    torch.save(dict(lora_state=packed, backbone=arch, config=cfg, meta=meta), dst)
    worst = min(cosines, key=cosines.get)
    return _record(dst, n_q8=len(packed), min_cos=cosines[worst], worst_factor=worst,
                   rank=rank, alpha=alpha, backbone=arch, provenance=meta), layout


def _reader_fold(src, dst, family, fold, decode):
    # WS51 saves an FP32 *_best.pt. WS52 uses a paired *_best_fp16.pt.
    stem = src.name.removesuffix("_q8.pt")
    refs = [src.with_name(stem + suffix) for suffix in (".pt", "_fp16.pt", "_fp32.pt")]
    ref_path = next((p for p in refs if p.is_file()), None)
    if ref_path is None:
        raise FileNotFoundError(f"No floating reference for {src}")
    shutil.copyfile(src, dst)
    ck, ref = _load(dst), _load(ref_path)
    if (ck["format"] != "q8" or ref["format"] not in ("fp32", "fp16")
            or ck["model"] != ref["model"] or ck["cfg"] != ref["cfg"]
            or any(obj["fold"] != fold or obj["meta"]["fold"] != fold for obj in (ck, ref))):
        raise ValueError(f"Reader identity, format or fold mismatch in {src}")
    actual, expected = ck["state_dict"], ref["state_dict"]
    if actual.keys() != expected.keys():
        raise ValueError(f"Different Q8 and reference keys in {src}")
    cosines = {}
    for key, x in expected.items():
        value = actual[key]
        if x.ndim == 2:
            if not isinstance(value, dict) or value.get("__q8__") is not True:
                raise ValueError(f"Missing Q8 matrix {key} in {src}")
            cosines[key] = _cosine(x, decode(value))
        elif not torch.isfinite(x).all() or not torch.equal(x, value):
            raise ValueError(f"Changed unquantized parameter {key} in {src}")
    if not cosines or min(cosines.values()) < MIN_COS:
        raise ValueError(f"Reader Q8 cosine below {MIN_COS} or no matrices in {src}")
    if family == MIST and any(not torch.equal(ck[k], ref[k]) for k in ("q_m4k", "q_v1")):
        raise ValueError(f"Changed MIST priors in {src}")
    worst = min(cosines, key=cosines.get)
    return _record(dst, n_q8=len(cosines), min_cos=cosines[worst], worst_factor=worst,
                   provenance=ck["meta"], reference_sha256=sha256_file(ref_path))


def _find(folder, fold, suffix):
    matches = sorted(folder.glob(f"*fold{fold}_best_{suffix}.pt"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one fold{fold} {suffix} export in {folder}, got {matches}")
    return matches[0]


def _write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def _build(args, dst):
    inherited = json.loads((args.src / MANIFEST).read_bytes())
    if inherited["schema"] != 1 or inherited["dataset"] != "keithtyser/casmi26-v18-assets-v1":
        raise ValueError("Unexpected source model")
    swaps = {family: (getattr(args, flag.replace("-", "_") + "_dir"), arch)
             for flag, (family, arch) in LORAS.items()}
    swaps.update({MIST: (args.mist_xxl_dir, None), ISO: (args.xxl_synth_dir, None)})
    swaps = {family: pair for family, pair in swaps.items() if pair[0] is not None}
    skip = set(swaps)
    if args.drop_mist15:
        skip.add("mist15")
    if args.drop_old_xxl:
        skip.add("v19_isocross_xxl")
    if args.drop_extra_gens:
        skip.update(("v16_long11_gen", "v18_npspec_gen_v2"))
    if args.l10_dir:
        skip.add("l10_v15")
    if args.t7_dir:
        skip.add("t7_v15")

    files = {}
    for rel, old in sorted(inherited["files"].items()):
        if "/" not in rel:
            continue
        if not re.fullmatch(r"[a-z0-9_]+/fold[0-4]\.pt", rel):
            raise ValueError(f"Unexpected model path {rel!r}")
        if rel.split("/")[0] in skip:
            continue
        target = dst / rel
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(args.src / rel, target)
        entry = _record(target, **old)
        if entry != old:
            raise ValueError(f"Inherited size or SHA-256 mismatch for {rel}")
        files[rel] = entry

    families = set(swaps) | {rel.split("/")[0] for rel in files}
    runtimes = ["v18_supergraft_overlay.py", "fast_fm_kvcache.py", "v15_subform_utils.py",
                "v19_isocross_xxl_runtime.py", "regio_local_search_v19.py", "regio_t1000.json.zlib"]
    if MIST in families:
        runtimes.append("v19_mist_xxl_runtime.py")
    if "specgnn_xxl" in families:
        runtimes.append("v20_specgnn_runtime.py")
    for rel in runtimes:
        shutil.copyfile(args.ws58_runtime / rel, dst / rel)
        files[rel] = _record(dst / rel)

    # Run the staged files, even if the calling process has imported an older overlay.
    overlay = runpy.run_path(str(dst / "v18_supergraft_overlay.py"))
    labels = {**M4_PREFIXES, **inherited.get("ws57_prefixes", {})}
    prefixes = {k: v for k, v in labels.items() if k in families}
    for family, (folder, arch) in swaps.items():
        (dst / family).mkdir()
        prefixes[family] = {ISO: "xxl20", MIST: "m20"}.get(family, "v20")
        first = None
        for fold in range(5):
            rel = f"{family}/fold{fold}.pt"
            src = _find(folder, fold, "fp16" if arch else "q8")
            if arch:
                entry, layout = _lora_fold(src, dst / rel, arch, fold, overlay["dequant_q8"])
                if first is not None and layout != first:
                    raise ValueError(f"Inconsistent factor layout for {family}")
                first = layout
            else:
                entry = _reader_fold(src, dst / rel, family, fold, overlay["dequant_q8"])
            files[rel] = dict(entry, family=family, fold=fold)
            print(f"{rel}  {entry['bytes']:,} B  min_cos={entry['min_cos']:.8f}", flush=True)
        if not arch:
            # Verify architecture, audit metadata, priors and cross-fold agreement on CPU.
            module, loader = (("v19_mist_xxl_runtime.py", "load_folds") if family == MIST
                              else ("v19_isocross_xxl_runtime.py", "load_ensemble"))
            runpy.run_path(str(dst / module))[loader](overlay["v18_model_paths"](dst, family), "cpu")

    thresholds = {k: overlay["_v18_min_cos"](k) for k in families}
    payload = sum(entry["bytes"] for entry in files.values())
    manifest = dict(schema=1, dataset=inherited["dataset"], files=files, thresholds=thresholds,
                    payload_bytes=payload, ws57_prefixes=prefixes)
    _write_json(dst / MANIFEST, manifest)
    _write_json(dst / METADATA, json.loads((args.src / METADATA).read_bytes()))
    if payload + sum((dst / name).stat().st_size for name in (MANIFEST, METADATA)) >= overlay["V18_MAX_BYTES"]:
        raise ValueError("Model /5 exceeds the 1.5 GB budget")
    return overlay["verify_v18_manifest"](dst, require_mist15=not args.drop_mist15)


def build(args):
    dst = args.dst.absolute()
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Choose a fresh --dst to preserve {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ws58-", dir=dst.parent) as temp:
        stage = Path(temp) / "payload"
        stage.mkdir()
        # The MIST reader imports the bundled subformula helpers.
        old = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(stage))
        try:
            manifest = _build(args, stage)
        finally:
            del sys.path[0]
            sys.dont_write_bytecode = old
        stage.rename(dst)
    print(f"Verified {dst}  {manifest['payload_bytes']:,} B  manifest_sha256={sha256_file(dst / MANIFEST)}")
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=SRC_M4)
    parser.add_argument("--dst", type=Path, default=DST_M5, help="New Model /5 directory")
    parser.add_argument("--ws58-runtime", type=Path, default=WS58_RT)
    for flag, (family, _) in LORAS.items():
        parser.add_argument(f"--{flag}-dir", type=Path, help=f"FP16 LoRA exports for {family}")
    parser.add_argument("--mist-xxl-dir", type=Path, help="WS51 Q8 and FP32 exports")
    parser.add_argument("--xxl-synth-dir", type=Path, help="WS52 Q8 and FP16 exports")
    parser.add_argument("--drop-mist15", action="store_true")
    parser.add_argument("--drop-old-xxl", action="store_true")
    parser.add_argument("--drop-extra-gens", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    build(parse_args())
