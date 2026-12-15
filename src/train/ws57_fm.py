"""Full-slate likelihoods with the WS42 PM9 encoder, reader and reduction."""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np


# WS42 slot, output abbreviation, WS49 architecture, WS49 compatibility directory.
FAMILIES = (
    ("r316_soup50", "r316", "r316", "r316_s2p"),
    ("nps_v14_soup50", "nps", "npspec", "npspec"),
    ("l11_v14_hard16", "l11", "long11", "long11"),
    ("l10_v15", "l10", "long10", "long10"),
    ("t7_v15", "t7", None, None),
)


def _decode(value):
    """WS42 row, packed-row and grouped Q8 layouts, or plain floating factors."""
    import torch
    if torch.is_tensor(value) and value.is_floating_point():
        return value.float()
    if not isinstance(value, dict) or value.get("__q8__") is not True:
        raise ValueError("Expected a floating LoRA tensor or Q8 payload")
    q, scale = value["q"], value["s"]
    if (q.dtype != torch.int8 or q.ndim != 2 or not q.numel()
            or scale.dtype != torch.float16 or not torch.isfinite(scale).all()
            or not (scale > 0).all()):
        raise ValueError("Invalid Q8 data or scales")
    if "group" in value:
        group = value["group"]
        if (not 1 <= group <= q.shape[1]
                or scale.shape != (len(q), math.ceil(q.shape[1] / group))):
            raise ValueError("Invalid Q8 group")
        return q.float() * scale.float().repeat_interleave(group, dim=1)[:, :q.shape[1]]
    if scale.shape != (len(q),):
        raise ValueError("Invalid Q8 row scales")
    decoded = q.float() * scale.float()[:, None]
    return decoded.reshape(value["shape"]) if "shape" in value else decoded


def _factors(ck):
    raw = ck.get("lora_state", ck.get("state_dict", ck))
    # Support raw torch parameters and LoRA modules whose factors end in .weight.
    pairs = {k.removesuffix(".weight"): v for k, v in raw.items()
             if k.removesuffix(".weight").endswith((".lora_A", ".lora_B"))}
    layers = sorted(k[:-7] for k in pairs if k.endswith(".lora_A"))
    if (not layers or set(pairs) != {f"{layer}.lora_{ab}" for layer in layers for ab in "AB"}
            or sum(".lora_" in k for k in raw) != len(pairs)):
        raise ValueError("Missing, duplicate or unrecognized LoRA factors")
    return pairs, layers


def merge_lora(model_or_state, paths, *, rank, alpha):
    """Apply the FP32 mean of five B @ A deltas, rounding the merged weight once."""
    import torch
    paths = list(paths)
    if len(paths) != 5 or rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected five folds with positive rank and alpha")
    folds = []
    for i, path in enumerate(paths):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg, meta = ck.get("config", {}), ck.get("meta", {})
        if (cfg.get("r", cfg.get("rank", rank)) != rank or cfg.get("alpha", alpha) != alpha
                or meta.get("fold", i) != i):
            raise ValueError(f"Incorrect LoRA rank, alpha or fold in {path}")
        factors, layers = _factors(ck)
        if folds and factors.keys() != folds[0].keys():
            raise ValueError(f"LoRA layers differ in {path}")
        folds.append(factors)
    state = model_or_state.state_dict() if isinstance(model_or_state, torch.nn.Module) else model_or_state
    scale = alpha / rank / len(folds)
    with torch.no_grad():
        for layer in layers:
            weight = state[layer + ".weight"]
            if weight.ndim != 2 or not weight.is_floating_point():
                raise ValueError(f"Bad LoRA target {layer}")
            delta = torch.zeros_like(weight, dtype=torch.float32)
            for fold in folds:
                a = _decode(fold[layer + ".lora_A"]).to(weight.device)
                b = _decode(fold[layer + ".lora_B"]).to(weight.device)
                if a.shape != (rank, weight.shape[1]) or b.shape != (weight.shape[0], rank):
                    raise ValueError(f"Wrong LoRA shape for {layer}")
                delta += (b @ a) * scale
            merged = (weight.float() + delta).to(weight.dtype)
            if not torch.isfinite(merged).all():
                raise ValueError(f"Nonfinite LoRA result for {layer}")
            weight.copy_(merged)
    return model_or_state


def _wave4(base, arch, directory):
    import torch
    folder = base / "runs/ws49_wave4" / ("v18_compat_" + directory)
    files = [folder / f"v18_synth_{arch}_hard16_fold{i}_best_fp16.pt" for i in range(5)]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    ck = torch.load(files[0], map_location="cpu", weights_only=True)
    if ck.get("backbone", arch) != arch:
        raise ValueError(f"Wrong backbone for {arch} in {folder}")
    factors, layers = _factors(ck)
    rank = _decode(factors[layers[0] + ".lora_A"]).shape[0]
    # All WS49 runs use alpha/r = 2 unless the checkpoint specifies otherwise.
    return files, rank, ck.get("config", {}).get("alpha", 2 * rank)


def _instrument_queries(queries, instrument):
    """Keep the original DB reference medians when scoring new HIS rows."""
    result = []
    for q in queries:
        db = np.array(q["in_db"], dtype=bool, copy=True)
        db[q.get("n_v11e2", len(db)):] = False
        if db.shape != (len(q["smis"]),):
            raise ValueError(f"Misaligned FM mask for {q['mid']}")
        specs = [dict(scan, instrument_type=instrument) for scan in q["specs"]]
        result.append(dict(q, specs=specs, in_db=db))
    return result


def score_fms(overlay, queries, assets, base, device, include_v20, include_qtof):
    """Load each adapted model once for both instruments. Preserve WS42 missing values."""
    import torch
    from rdkit import Chem

    base, assets = Path(base), Path(assets)
    data = base / "data"
    paths = dict(r316_soup50=data / "r316_weights/ckpt.pt",
                 nps_v14_soup50=data / "v10_assets/v10_scheme1_weights/npspec_2600k_fp32.pt",
                 l11_v14_hard16=data / "s12_pm9/long11.pt",
                 l10_v15=data / "v10_assets/v10_scheme1_weights/long10_3296k_fp32.pt",
                 t7_v15=data / "r316_weights/teacher.pt",
                 vocab=data / "s12_pm9/vocabulary.json")
    os.environ.update(CASMI_TEACHER=str(paths["t7_v15"]), CASMI_TEACHER_DTYPE="fp16")
    source = base / "code/fm_src/runtime/source"
    sys.path[:0] = [str(source), str(assets)]
    from casmi import joint_rows, spectrum_likelihood as sl, tokens2
    from casmi.spectrum_queries import instrument_class, load_queries

    if not Path(sl.__file__).resolve().is_relative_to(source.resolve()):
        raise ImportError(f"Unexpected PM9 source {sl.__file__}")
    if (instrument_class("timsTOF"), instrument_class("QTOF")) != (1, 3):
        raise ValueError("Unexpected PM9 instrument vocabulary")
    dev = torch.device(device)
    vocab = json.loads(paths["vocab"].read_text(encoding="utf-8"))
    corpora = {}
    for suffix, instrument in [("", "timsTOF"), ("q", "QTOF")][:1 + int(include_qtof)]:
        rows = _instrument_queries(queries, instrument)
        corpus, index = overlay._fm_corpus(rows, vocab, load_queries)
        corpora[suffix] = rows, corpus, index
    texts = {}
    for smi in sorted({s for q in queries for s in q["smis"]}):
        mol = Chem.MolFromSmiles(smi)
        flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None
        text = sl.structure_text(flat, "smiles:formula") if flat else None
        texts[smi] = (text, sl.neutral_mass_of(text) if text else None)
    out = {q["mid"]: {} for q in queries}
    wave4 = {name: _wave4(base, arch, directory)
             for name, _, arch, directory in FAMILIES if include_v20 and arch}
    for name, short, _, _ in FAMILIES:
        scheme1 = name != "r316_soup50"
        state = overlay._fm_load_base(paths[name])
        cfg, args = state["config"], state.get("args") or {}
        for version in (("v18", "v20") if name in wave4 else ("v18",)):
            start = time.perf_counter()
            model = overlay._fm_build(sl, cfg).float().eval()
            model.load_state_dict(state["model"], strict=True)
            model.to(dev)
            tag = short
            if version == "v18":
                overlay._fm_merge(model, assets, name)
            else:
                files, rank, alpha = wave4[name]
                merge_lora(model, files, rank=rank, alpha=alpha)
                if short == "r316":
                    tag = "r316s2p"
            if dev.type == "cuda":
                for layer in model.modules():
                    if isinstance(layer, torch.nn.Linear):
                        layer.half()
                del layer
            for suffix, (rows, corpus, index) in corpora.items():
                prefix = f"{version}{suffix}_{tag}"
                counts = [0, 0]
                for offset in range(0, len(rows), 16):
                    group = rows[offset:offset + 16]
                    pairs = overlay._fm_encode(group, corpus, index, vocab, joint_rows, sl,
                                               tokens2, scheme1, cfg, args, texts)
                    with torch.inference_mode():
                        for i, (encoded, owners) in enumerate(pairs):
                            direction = ("P2S", "S2P")[i]
                            scores = overlay._fm_read(f"{name}-{direction}", model, encoded,
                                                      scheme1, dev, sl, tokens2)
                            values = overlay._fm_reduce(group, owners, scores, scheme1)
                            for q, vec in zip(group, values, strict=True):
                                out[q["mid"]][f"{prefix}_{direction.lower()}"] = vec
                            counts[i] += len(encoded)
                    del pairs, encoded, owners
                print(f"[{prefix}] P2S={counts[0]} S2P={counts[1]} "
                      f"elapsed={time.perf_counter() - start:.1f}s", flush=True)
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del state
    return out
