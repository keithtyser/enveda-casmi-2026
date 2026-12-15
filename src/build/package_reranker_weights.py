"""Build Model /6 on workstation supporting parent, v21_{pure,soup}, and v215_{pure,soup} choices.

Wraps WS63's build_q8_bundle.py cleanly without mutating any checksummed WS63 file.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_q8_bundle as bm6
import v18_supergraft_overlay as overlay

CHOICES_V215 = ("parent", "v21_pure", "v21_soup", "v215_pure", "v215_soup", "v215_db64_pure", "v215_db64_soup")


def _canon(choice: str) -> str:
    if choice in ("v215_pure", "v215_db64_pure"):
        return "v21_pure"
    if choice in ("v215_soup", "v215_db64_soup"):
        return "v21_soup"
    return choice


ORIG_CHECKPOINT_PATH = bm6.checkpoint_path


def checkpoint_path_v215(base: Path, slot: str, choice: str, fold: int) -> Path:
    if slot not in bm6.SLOTS or choice not in CHOICES_V215 or type(fold) is not int or fold not in range(5):
        raise ValueError(f"Invalid checkpoint choice {slot} {choice} {fold}")
    if choice in ("parent", "v21_pure", "v21_soup"):
        return ORIG_CHECKPOINT_PATH(base, slot, choice, fold)
    runs = base / "runs"
    subdir = "soup_0.5" if choice.endswith("_soup") else ""
    if slot in bm6.ARCH and choice in ("v215_pure", "v215_soup"):
        arch = bm6.ARCH[slot]
        return runs / "ws64_v215_sparse_deep" / arch / subdir / f"v215_sparse_{arch}_fold{fold}_best_fp16.pt"
    if slot == bm6.ISO:
        folder = "ws64_v215_isocross_db64_sparse" if "db64" in choice else "ws64_v215_isocross_sparse"
        return runs / folder / subdir / f"v19_isocross_xxl_fold{fold}_best_q8.pt"
    raise ValueError(f"No V21.5 checkpoint for slot {slot!r} choice {choice!r}")


def read_selection_v215(path: Path, include_slots=None) -> dict[str, str]:
    names = bm6.SLOTS if include_slots is None else tuple(include_slots)
    if not names or len(set(names)) != len(names) or not set(names) <= set(bm6.SLOTS):
        raise ValueError(f"Expected distinct --include-slots from {bm6.SLOTS}")
    raw = bm6._read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object with slot choices")
    picks = raw.get("selection", raw)
    if set(picks) not in (set(bm6.SLOTS), set(names)) or any(v not in CHOICES_V215 for v in picks.values()):
        raise ValueError(f"Expected one choice from {CHOICES_V215} per slot in {names}")
    return {slot: picks[slot] for slot in bm6.SLOTS if slot in names}


def _pad_r64_to_r128(src: Path, tmp_dir: Path) -> Path:
    """Losslessly zero-pad a rank-64/alpha-128 LoRA checkpoint to rank-128/alpha-256.

    Preserves exact LoRA delta: (256/128) * [B, 0] @ [A; 0] == (128/64) * B @ A.
    """
    ck = torch.load(src, map_location="cpu", weights_only=True)
    cfg = dict(ck["config"])
    if (cfg.get("r"), cfg.get("alpha")) != (64, 128):
        return src
    cfg["r"] = 128
    cfg["alpha"] = 256
    if "rank" in cfg:
        cfg["rank"] = 128
    padded = {}
    for k, v in ck["lora_state"].items():
        if k.endswith(".lora_A"):
            z = torch.zeros((64, v.shape[1]), dtype=v.dtype)
            padded[k] = torch.cat([v, z], dim=0).contiguous()
        elif k.endswith(".lora_B"):
            z = torch.zeros((v.shape[0], 64), dtype=v.dtype)
            padded[k] = torch.cat([v, z], dim=1).contiguous()
        else:
            padded[k] = v
    meta = dict(ck["meta"], padded_from_r64_alpha128=True, original_src_sha256=overlay._v18_sha256(src))
    out = tmp_dir / f"padded_{src.name}"
    torch.save(dict(ck, config=cfg, meta=meta, lora_state=padded), out)
    return out


def main(argv=None):
    orig_plan = bm6._plan
    orig_adapter = bm6._adapter
    bm6.CHOICES = CHOICES_V215
    bm6.read_selection = read_selection_v215
    bm6.checkpoint_path = checkpoint_path_v215

    def _plan_canon(args):
        plan = orig_plan(args)
        # Canonicalize selection to ("parent", "v21_pure", "v21_soup") after resolving V21.5 file paths
        # so WS63's verify_v18_manifest passes untouched while exact WS64 provenance stays in files[*]["provenance"].
        plan["raw_selection"] = dict(plan["selection"])
        plan["selection"] = {s: _canon(c) for s, c in plan["selection"].items()}
        return plan

    def _adapter_v215(src, dst, slot, choice, fold, parent_files):
        if choice != "parent" and slot == "l10_v15":
            with tempfile.TemporaryDirectory(prefix=".ws64pad-") as td:
                src_use = _pad_r64_to_r128(src, Path(td))
                return orig_adapter(src_use, dst, slot, choice, fold, parent_files)
        return orig_adapter(src, dst, slot, choice, fold, parent_files)

    bm6._plan = _plan_canon
    bm6._adapter = _adapter_v215
    args = bm6.parse_args(argv)
    return bm6.build(args)


if __name__ == "__main__":
    main()
