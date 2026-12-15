"""Score WS60 adapters on the same PM9 inputs and reductions as WS57."""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SHORT = {"r316": "r316", "npspec": "nps", "long11": "l11", "long10": "l10", "t7": "t7"}
_BASES = {
    "r316": "r316_weights/ckpt.pt",
    "npspec": "v10_assets/v10_scheme1_weights/npspec_2600k_fp32.pt",
    "long11": "s12_pm9/long11.pt",
    "long10": "v10_assets/v10_scheme1_weights/long10_3296k_fp32.pt",
    "t7": "r316_weights/teacher.pt",
}


def fm_inputs(base: Path, assets: Path, arches: tuple[str, ...],
              include_baseline: bool) -> dict[str, list[Path]]:
    """List PM9 inputs for hashing, including the teacher used by PM9 configs."""
    if not arches and not include_baseline:
        return {}
    data = base / "data"
    paths = {"vocab": [data / "s12_pm9/vocabulary.json"]}
    for arch, filename in _BASES.items():
        if include_baseline or arch in arches or arch == "t7":
            paths[f"base_{arch}"] = [data / filename]
    if include_baseline:
        from ws57_fm import FAMILIES
        for slot, short, _, _ in FAMILIES:
            paths[f"v18fm_{short}"] = [assets / slot / f"fold{i}.pt" for i in range(5)]
    return paths


def merge_v21_lora(model_or_state: Any, paths: Sequence[Path], arch: str,
                   base_sha256: str | None = None) -> Any:
    """Validate all WS60 exports before WS57 applies its FP32 mean of B @ A."""
    import torch
    from ws57_fm import _factors, merge_lora

    paths = [Path(p) for p in paths]
    if arch not in SHORT or len(paths) != 5 or len({p.parent for p in paths}) != 1:
        raise ValueError("Expected five WS60 folds from one architecture and variant")
    is_soup = paths[0].parent.name == "soup_0.5"
    stage = "v21_instdrop_soup" if is_soup else "v21_instdrop"
    state = model_or_state.state_dict() if isinstance(model_or_state, torch.nn.Module) else model_or_state
    layout = None
    for fold, path in enumerate(paths):
        if path.name != f"v21_instdrop_{arch}_fold{fold}_best_fp16.pt":
            raise ValueError(f"Wrong WS60 architecture or fold in {path}")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg, meta = ck.get("config", {}), ck.get("meta", {})
        rank, alpha = cfg.get("r", cfg.get("rank")), cfg.get("alpha")
        if (type(rank) is not int or rank != 128 or cfg.get("rank", rank) != rank
                or type(alpha) not in (int, float) or alpha != 256):
            raise ValueError(f"Invalid WS60 LoRA rank or alpha in {path}")
        if (type(meta.get("fold")) is not int or meta["fold"] != fold
                or ck.get("fold", fold) != fold or ck.get("backbone", arch) != arch
                or meta.get("arch", arch) != arch or meta.get("stage", stage) != stage
                or (is_soup and meta.get("soup_alpha", 0.5) != 0.5)
                or (not is_soup and meta.get("soup_alpha") is not None)):
            raise ValueError(f"Wrong WS60 fold, backbone or variant in {path}")
        if base_sha256 is None:
            base_sha256 = meta.get("base_sha256")
        if meta.get("base_sha256") != base_sha256:
            raise ValueError(f"Wrong PM9 base SHA-256 in {path}")
        factors, layers = _factors(ck)
        current = (layers, cfg.get("start_layer"), cfg.get("targets"))
        if layout is not None and current != layout:
            raise ValueError(f"LoRA layers differ across folds in {path}")
        layout = current
        for layer in layers:
            weight = state.get(layer + ".weight")
            if weight is None or weight.ndim != 2 or not weight.is_floating_point():
                raise ValueError(f"Missing or invalid PM9 target {layer} in {path}")
            for key, shape in (("A", (rank, weight.shape[1])), ("B", (weight.shape[0], rank))):
                value = factors[f"{layer}.lora_{key}"]
                if (not torch.is_tensor(value) or value.dtype != torch.float16
                        or value.shape != shape or not np.isfinite(value.detach().numpy()).all()):
                    raise ValueError(f"Invalid FP16 LoRA shape or values for {layer}.{key} in {path}")
        del ck, factors, value
    return merge_lora(model_or_state, paths, rank=rank, alpha=alpha)


def _pm9(base: Path, assets: Path) -> tuple[Any, ...]:
    source = base / "code/fm_src/runtime/source"
    sys.path[:0] = [str(source), str(assets)]
    from casmi import joint_rows, spectrum_likelihood as sl, tokens2
    from casmi.spectrum_queries import instrument_class, load_queries

    if not Path(sl.__file__).resolve().is_relative_to(source.resolve()):
        raise ImportError(f"Unexpected PM9 source {sl.__file__}")
    if (instrument_class("timsTOF"), instrument_class("QTOF")) != (1, 3):
        raise ValueError("Unexpected PM9 instrument vocabulary")
    return joint_rows, sl, tokens2, load_queries


def score_fms(overlay: Any, queries: list[dict], assets: Path, base: Path, device: Any,
              checkpoints: dict[str, list[Path]], hashes: dict[str, list[str]],
              include_baseline: bool) -> dict[str, dict[str, np.ndarray]]:
    """Use WS57's native DB reference medians, even with HIS and regio rows."""
    import torch
    from rdkit import Chem
    from ws57_fm import FAMILIES, _instrument_queries

    os.environ.update(CASMI_TEACHER=str(checkpoints["base_t7"][0]), CASMI_TEACHER_DTYPE="fp16")
    joint, sl, tokens2, load_queries = _pm9(base, assets)
    dev = torch.device(device)
    vocab = json.loads(checkpoints["vocab"][0].read_text(encoding="utf-8"))
    corpora = {}
    for key, instrument in (("tims", "timsTOF"), ("qtof", "QTOF")):
        rows = _instrument_queries(queries, instrument)
        corpora[key] = (rows, *overlay._fm_corpus(rows, vocab, load_queries))
    texts = {}
    for smi in sorted({s for q in queries for s in q["smis"]}):
        mol = Chem.MolFromSmiles(smi)
        flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None
        text = sl.structure_text(flat, "smiles:formula") if flat else None
        texts[smi] = (text, sl.neutral_mass_of(text) if text else None)

    out = {q["mid"]: {} for q in queries}
    slots = {short: slot for slot, short, _, _ in FAMILIES}
    for arch, short in SHORT.items():
        slot, scheme1 = slots[short], arch != "r316"
        jobs = [f"v18fm_{short}"] if include_baseline else []
        jobs.extend(key for key in (f"v21fm_pure_{short}", f"v21fm_soup_{short}") if key in checkpoints)
        if not jobs:
            continue
        state = overlay._fm_load_base(checkpoints[f"base_{arch}"][0])
        cfg, args = state["config"], state.get("args") or {}
        for job in jobs:
            # Start each variant from unmodified FP32 weights, as in WS57.
            model = overlay._fm_build(sl, cfg).float().eval()
            model.load_state_dict(state["model"], strict=True)
            model.to(dev)
            baseline = job.startswith("v18fm_")
            if baseline:
                overlay._fm_merge(model, assets, slot)
            else:
                merge_v21_lora(model, checkpoints[job], arch, hashes[f"base_{arch}"][0])
            if dev.type == "cuda":
                for layer in model.modules():
                    if isinstance(layer, torch.nn.Linear):
                        layer.half()
                del layer
            for instrument, (rows, corpus, index) in corpora.items():
                if baseline:
                    prefix = ("v18q" if instrument == "qtof" else "v18") + "_" + short
                    columns = (f"{prefix}_p2s", f"{prefix}_s2p")
                elif instrument == "tims":
                    columns = (f"{job}_p2s_tims", f"{job}_s2p")
                else:
                    columns = (f"{job}_p2s_qtof",)
                for offset in range(0, len(rows), 16):
                    group = rows[offset:offset + 16]
                    pairs = overlay._fm_encode(group, corpus, index, vocab, joint, sl, tokens2,
                                               scheme1, cfg, args, texts)
                    with torch.inference_mode():
                        for i, column in enumerate(columns):
                            encoded, owners = pairs[i]
                            label = slot + ("-P2S", "-S2P")[i]
                            scores = overlay._fm_read(label, model, encoded, scheme1, dev, sl, tokens2)
                            values = overlay._fm_reduce(group, owners, scores, scheme1)
                            for q, vec in zip(group, values, strict=True):
                                out[q["mid"]][column] = vec
                    del pairs, encoded, owners
            print(f"[WS62] {job} scored {len(queries)} molecules", flush=True)
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del state
    return out
