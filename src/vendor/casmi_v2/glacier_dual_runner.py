#!/usr/bin/env python
"""Dual-Head `GLACIER + GLACIER-T` Subprocess Runner (Zero Extra Featurization + Fast Shared Cache + Daemon Mode!).

Imports `ahmedberatozer/casmi26-glacier/gl_runner.py` cleanly, loads BOTH:
  1. Official academic MIT `GLACIER` (`glacier.pt`, legacy MassSpecGym)
  2. Our Bruker `timsTOF` + NP Contrastive Fine-Tuned `GLACIER-T` (`glacier_t_full.pt` or `glacier_t_dev.pt`)
  3. Optional Negative-Mode `GLACIER-T-Neg` (`glacier_t_neg_full.pt`)

Lossless speedups (0.000000 score drift vs legacy path):
  - Shared `FastSharedFeaturizer` keyed by `smi_c` ONLY (reuses RDKit + Graphormer Floyd-Warshall across ALL
    adducts AND across Pos -> Neg passes; only swaps the 2-float `adduct_mass_shift` in O(1)!).
  - Direct `_forward_spec_only(...)` bypassing unused `out_frag` `repeat_interleave` allocation and transferring
    the entire batch `output` + `fragment_count` in 2 GPU->CPU transfers instead of 2*B per-mol syncs!
  - Single-thread background prefetch queue overlapping CPU Graphormer featurization + collation with GPU compute!
  - Global canonical deduplication + length-sorted dynamic batching across larger molecule chunks (`chunk_sz=128`).
  - Optional `--daemon` persistent JSON-lines mode (keeps all models + featurizer + prediction caches warm across
    multiple TTES generations with 1 startup instead of 3!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import importlib.util
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def _configure_isolated_ms_pred_cache(cache_dir: str | None = None) -> str:
    """Isolate `tempfile.gettempdir()` & `ms_pred` tautomer cache per-process (`--cache-dir`/`TMPDIR` + PID).

    Prevents concurrent `T4x2` `use_5050` subprocesses from racing on non-atomic writes to
    `/tmp/ice_ms_pred_cache/ms-pred/tautomer_transform_rdkit*.txt` inside `chem_utils._get_tautomer_enumerator()`.
    """
    import tempfile

    base = (
        str(cache_dir).strip()
        if cache_dir and str(cache_dir).strip()
        else (os.environ.get("TMPDIR") or os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir())
    )
    iso_root = os.path.join(os.path.abspath(base), f"ms_pred_pid_{os.getpid()}")
    os.makedirs(iso_root, exist_ok=True)
    os.environ["TMPDIR"] = iso_root
    os.environ["TEMP"] = iso_root
    os.environ["TMP"] = iso_root
    tempfile.tempdir = iso_root
    return iso_root


def _load_gl_runner(pkg_dir: Path):
    spec = importlib.util.spec_from_file_location("gl_runner_mod", str(pkg_dir / "gl_runner.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_patch_torch_load_int8_auto():
    try:
        from casmi_v2.int8_storage import patch_torch_load_int8_auto
        return patch_torch_load_int8_auto
    except Exception:
        sib = Path(__file__).resolve().parent / "int8_storage.py"
        if sib.is_file():
            spec = importlib.util.spec_from_file_location("_casmi_int8_storage", str(sib))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.patch_torch_load_int8_auto
    import contextlib
    return contextlib.nullcontext


def _estimate_tree_bytes(obj: Any) -> int:
    """Exact byte footprint of a cached GLACIER Graphormer featurization dict (tensors + ndarrays)."""
    if hasattr(obj, "numel") and hasattr(obj, "element_size"):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_estimate_tree_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_tree_bytes(v) for v in obj)
    return 0


def _compress_tree_in_place(base: dict) -> dict:
    """Losslessly compress 0/1 one-hot `graphormer_input['edge_input']` from int64 -> uint8 (8x smaller, 0.0 drift!).

    In `ms_pred.glacier.dataset.IntenDataset.collate_fn`, `edge_input` is copied directly into a
    `torch.float32` `edge_input_batch`, so storing `edge_input` as `torch.uint8` in `base_cache`
    produces 0.0e+00 bit-exact predictions while cutting per-SMILES cache RAM ~5.4x-7.5x!
    """
    gf = base.get("graphormer_input")
    if isinstance(gf, dict):
        ei = gf.get("edge_input")
        if ei is not None and hasattr(ei, "dtype") and hasattr(ei, "to") and hasattr(ei, "numel"):
            try:
                import torch as _t

                if isinstance(ei, _t.Tensor) and ei.dtype != _t.uint8:
                    if ei.numel() == 0 or (int(ei.min().item()) >= 0 and int(ei.max().item()) <= 255):
                        gf["edge_input"] = ei.to(_t.uint8)
            except Exception:
                pass
    return base


class FastSharedFeaturizer:
    """Adduct-agnostic, byte-budgeted Graphormer `TreeProcessor` cache keyed strictly by `smi_c`!

    In `ms_pred.glacier.dataset.TreeProcessor.featurize_tree`, ONLY `adduct_mass_shift` (2 floats) and
    `collision_energy` depend on the ion/CE — `FragmentEngine`, `atom_form_vecs`, `adj_matrix`, and
    `create_graphormer_input` depend ONLY on `root_canonical_smiles`.
    Lossless RAM hardening (prevents Linux OOM-killer `SIGKILL -9` on 29 GiB Kaggle VMs under `use_5050`):
      - Compresses `edge_input` (`(N,N,10,28)`) from `int64` -> `uint8` (`0.0e+00` bit-exact!).
      - Enforces a strict byte-budgeted LRU (`max_cache_bytes`, default `512 MiB` per subprocess ->
        `<= 1.0 GiB` combined across 2 `use_5050` subprocesses vs `49.7 GiB` uncapped `int64`!).
    """

    def __init__(self, model, cache_cap: int = 32768, max_cache_mb: float = 512.0):
        from ms_pred.glacier import dataset as gl_ds
        import ms_pred.common as common

        self.common = common
        self.tp = gl_ds.TreeProcessor(
            pe_embed_k=model.pe_embed_k,
            root_encode="graphormer",
            embed_elem_group=model.embed_elem_group,
            multi_hop_max_dist=model.multi_hop_max_dist,
        )
        self.base_cache: OrderedDict[str, dict] = OrderedDict()
        self.cap = int(cache_cap)
        self.max_cache_bytes = int(max(0.0, float(max_cache_mb)) * 1024.0 * 1024.0)
        self._entry_bytes: dict[str, int] = {}
        self._cache_bytes: int = 0
        self._shift_cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _adduct_shift(self, adduct: str) -> np.ndarray:
        arr = self._shift_cache.get(adduct)
        if arr is None:
            common = self.common
            arr = np.array(
                [
                    common.ion2mass[adduct],
                    -common.ELECTRON_MASS if common.is_positive_adduct(adduct) else common.ELECTRON_MASS,
                ]
            )
            self._shift_cache[adduct] = arr
        return arr

    def item(self, smi_c: str, adduct: str, ce: float, instr: str, name: str = "") -> dict:
        common = self.common
        with self._lock:
            entry_bytes = getattr(self, "_entry_bytes", None)
            if entry_bytes is None:
                entry_bytes = {}
                self._entry_bytes = entry_bytes
                self._cache_bytes = 0
            max_b = int(getattr(self, "max_cache_bytes", 0))

            base = self.base_cache.get(smi_c)
            if base is None:
                tree = {"root_canonical_smiles": smi_c, "adduct": adduct, "collision_energy": float(ce)}
                base = self.tp.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
                base = _compress_tree_in_place(base)
                nb = _estimate_tree_bytes(base)
                if self.cap > 0 and (max_b <= 0 or nb <= max_b):
                    self.base_cache[smi_c] = base
                    entry_bytes[smi_c] = nb
                    self._cache_bytes = int(getattr(self, "_cache_bytes", 0)) + nb
                    while len(self.base_cache) > self.cap or (
                        max_b > 0 and self._cache_bytes > max_b and len(self.base_cache) > 0
                    ):
                        old_k, _ = self.base_cache.popitem(last=False)
                        self._cache_bytes = max(0, self._cache_bytes - entry_bytes.pop(old_k, 0))
            else:
                self.base_cache.move_to_end(smi_c)
            shift_arr = self._adduct_shift(adduct)
            feat = dict(base)

        feat["adduct_mass_shift"] = shift_arr
        feat["collision_energy"] = float(ce)
        it = {
            "name": name,
            "adduct": common.ion2onehot_pos[adduct],
            "precursor": 0.0,
            "instrument": common.instrument2onehot_pos.get(
                instr, common.instrument2onehot_pos.get("Orbitrap", 0)
            ),
        }
        it.update(feat)
        return it


def _exec_dynamic_prefetched_batches(
    keys: list[tuple],
    heavy_map: dict[tuple, int],
    bs_box: list[int],
    n_models_active: int,
    batch_size_fn: Callable[[int, int, int], int],
    prep_fn: Callable[[list[tuple]], Any],
    exec_fn: Callable[[list[tuple], Any], tuple],
    empty_result_fn: Callable[[], tuple],
    pf_ex: concurrent.futures.ThreadPoolExecutor,
    deadline_ts: float,
    on_error: Callable[[Exception, list[tuple]], None],
    on_batch_done: Callable[[list[tuple], tuple], None],
) -> None:
    """Execute dynamic live-`bs_box[0]` prefetched batches with strict prefetch-drain before any OOM split.

    Guarantees:
      1. Live `bs_box[0]` is re-read for every single slice (never pre-slicing an entire 128-mol chunk at stale `bs=32`!).
      2. Whenever `exec_fn` raises (e.g. T4 15 GB CUDA OOM), any in-flight `next_fut` is ALWAYS drained BEFORE
         recursive sub-splitting calls `prep_fn` on the main thread (ZERO concurrent CPU prep race!).
      3. If `bs_box[0]` shrank during `on_error`, the next slice is immediately re-sliced with the smaller `bs_box[0]`!
    """
    n_tot = len(keys)
    if n_tot == 0:
        return

    def _slice_end(start_idx: int) -> int:
        cur_max = max(1, int(bs_box[0]))
        L = max(heavy_map[k] for k in keys[start_idx : start_idx + cur_max])
        bs = max(1, int(batch_size_fn(L, cur_max, n_models_active)))
        return min(n_tot, start_idx + bs)

    def _safe_split_seq(sub_keys: list[tuple]) -> tuple:
        try:
            prepped_s = prep_fn(sub_keys)
            return exec_fn(sub_keys, prepped_s)
        except Exception as exc_s:
            on_error(exc_s, sub_keys)
        if len(sub_keys) <= 1:
            return empty_result_fn()
        acc: list[list] | None = None
        cs = max(1, len(sub_keys) // 4)
        for c0 in range(0, len(sub_keys), cs):
            part = _safe_split_seq(sub_keys[c0 : c0 + cs])
            if acc is None:
                acc = [list(x) for x in part]
            else:
                for ai, x in enumerate(part):
                    acc[ai].extend(x)
        return tuple(acc) if acc is not None else empty_result_fn()

    i = 0
    end_cur = _slice_end(0)
    cur_sub = keys[0:end_cur]
    cur_fut: concurrent.futures.Future | None = pf_ex.submit(prep_fn, cur_sub)

    while i < n_tot:
        if time.time() > deadline_ts:
            if cur_fut is not None:
                try:
                    cur_fut.result()
                except Exception:
                    pass
            break

        prepped = cur_fut.result() if cur_fut is not None else prep_fn(cur_sub)
        next_i = end_cur
        next_end = next_i
        next_sub: list[tuple] = []
        next_bs_snap = int(bs_box[0])
        next_fut: concurrent.futures.Future | None = None
        if next_i < n_tot:
            next_end = _slice_end(next_i)
            next_sub = keys[next_i:next_end]
            next_fut = pf_ex.submit(prep_fn, next_sub)

        try:
            res = exec_fn(cur_sub, prepped)
        except Exception as exc:
            # CRITICAL: Always drain any in-flight background prefetch BEFORE recursive main-thread prep!
            drained_next_prepped = None
            drained_ok = False
            if next_fut is not None:
                try:
                    drained_next_prepped = next_fut.result()
                    drained_ok = True
                except Exception:
                    drained_next_prepped = None
                    drained_ok = False
                next_fut = None

            on_error(exc, cur_sub)

            if len(cur_sub) <= 1:
                res = empty_result_fn()
            else:
                acc_top: list[list] | None = None
                cs = max(1, len(cur_sub) // 4)
                for c0 in range(0, len(cur_sub), cs):
                    part = _safe_split_seq(cur_sub[c0 : c0 + cs])
                    if acc_top is None:
                        acc_top = [list(x) for x in part]
                    else:
                        for ai, x in enumerate(part):
                            acc_top[ai].extend(x)
                res = tuple(acc_top) if acc_top is not None else empty_result_fn()

            # Re-slice `next_sub` using updated live `bs_box[0]` if OOM shrank batch size!
            if next_i < n_tot:
                if int(bs_box[0]) < next_bs_snap or not drained_ok:
                    next_end = _slice_end(next_i)
                    next_sub = keys[next_i:next_end]
                    next_fut = pf_ex.submit(prep_fn, next_sub)
                else:
                    # Reuse already-completed CPU prep without re-featurizing!
                    done_f: concurrent.futures.Future = concurrent.futures.Future()
                    done_f.set_result(drained_next_prepped)
                    next_fut = done_f

        on_batch_done(cur_sub, res)
        i = next_i
        end_cur = next_end
        cur_sub = next_sub
        cur_fut = next_fut


def _forward_spec_batch_fast(model, batch) -> tuple[np.ndarray, np.ndarray, int]:
    """Run GLACIER forward and return `(output_np [B,R,2], frag_count_np [B], num_shifts)` in 2 host syncs!

    100% bit-for-bit identical to `model.predict_inten_frag_batch(batch)["spec"]`, while skipping unused
    `out_frag` `repeat_interleave` allocations and eliminating `2*B` per-molecule CUDA stream syncs!
    """
    pred = model.forward(
        batch["graphormer_input"],
        batch["num_atoms"],
        batch["adducts"],
        batch["collision_engs"],
        root_form_vecs=batch["root_form_vecs"],
        masses=batch["masses"],
        adduct_mass_shifts=batch["adduct_mass_shifts"],
        atom_form_vecs=batch["atom_form_vecs"],
        adj_matrices=batch["adj_matrices"],
        atom_hs=batch["atom_hs"],
        total_hs=batch["total_hs"],
        instruments=batch["instruments"] if model.embed_instrument else None,
    )
    output = pred["inten_pred_end_to_end"]["output"]
    fc = pred["frags_pred"]["fragment_count"]
    num_shifts = int(batch["adduct_mass_shifts"].shape[1]) * int(model.output_size)
    return output.float().cpu().numpy(), fc.cpu().numpy(), num_shifts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pkg_dir", type=Path)
    ap.add_argument("in_json", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--glt-ckpt", type=Path, required=True)
    ap.add_argument("--glt-ckpt2", type=Path, default=None, help="Optional secondary Pos GLACIER-T ckpt to blend.")
    ap.add_argument("--glt-blend-w2", type=float, default=0.0, help="Blend weight on --glt-ckpt2 in [0, 1].")
    ap.add_argument("--glt-neg-ckpt", type=Path, default=None)
    ap.add_argument("--glt-neg-ckpt2", type=Path, default=None, help="Optional secondary Neg GLACIER-T ckpt (e.g. v2_neg tims).")
    ap.add_argument("--glt-neg-ckpt3", type=Path, default=None, help="Optional tertiary Neg GLACIER-T ckpt (e.g. v2_neg_broad) blended with ckpt2.")
    ap.add_argument("--glt-neg-blend-w2", type=float, default=0.0, help="Blend weight on v2 Neg (ckpt2/ckpt3) vs v1 Neg in 'glt_neg' [0, 1].")
    ap.add_argument("--glt-neg-v2-subw", type=float, default=0.50, help="Blend weight on ckpt3 inside v2_neg = (1-subw)*ckpt2 + subw*ckpt3 [0, 1].")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--budget", type=float, default=3600.0)
    ap.add_argument("--site", type=str, default="none")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument(
        "--max-atoms",
        type=int,
        default=int(os.environ.get("CASMI_MAX_ATOMS", "95")),
        help="Heavy-atom cap (<=100; default CASMI_MAX_ATOMS=95 covering <=1,250 Da).",
    )
    ap.add_argument(
        "--pos-adducts",
        choices=["all7", "legacy"],
        default=str(os.environ.get("CASMI_GL_POS_ADDUCTS", "all7")),
        help="Positive adduct routing: 'all7' (all 7 native GLACIER Pos adducts) or 'legacy' (gl_runner.COV).",
    )
    ap.add_argument("--sum-ce-alpha", type=float, default=0.50)
    ap.add_argument("--sum-ce-mode", choices=["always", "smart", "off"], default="smart")
    ap.add_argument(
        "--keep-legacy-s5-v1",
        action="store_true",
        help="Keep 'orig'/'glt' (and 'glt_neg' unless --neg-in-s5 is set) on legacy v1 spectra (<=100 atoms matching gl_runner.py, [M+H]+/N1A + 4 Neg adducts; ZERO Stage-5 shift!) while emitting full <=95-atom all-12-adduct 'glt_v2'/'glt_v2_neg'/'glt_v1v2'/'glt_v1v2_neg'.",
    )
    ap.add_argument(
        "--neg-in-s5",
        action="store_true",
        help="When --keep-legacy-s5-v1 is set, keep legacy v1 strictly for Pos while emitting full <=max_atoms all-5-adduct blended Neg in 'glt_neg' (Stage-5 Neg upgrade with ZERO Pos Stage-5 shift!).",
    )
    ap.add_argument("--legacy-max-atoms", type=int, default=100, help="Heavy-atom cap for legacy v1 Stage-5 outputs when --keep-legacy-s5-v1 is set (default 100 matching gl_runner.py).")
    ap.add_argument("--max-cache-mb", type=float, default=512.0, help="Hard byte-budgeted LRU ceiling in MiB for FastSharedFeaturizer.base_cache (default 512 MiB; <=1 GiB across 2 use_5050 procs!).")
    ap.add_argument("--cache-dir", type=str, default=None, help="Optional isolated cache directory for ms_pred tautomer files (defaults to TMPDIR + per-PID dir).")
    ap.add_argument("--any-rdkit", action="store_true")
    ap.add_argument("--daemon", action="store_true", help="Keep models & caches alive across JSONL stdin requests.")
    args = ap.parse_args()

    _iso_cache_root = _configure_isolated_ms_pred_cache(args.cache_dir)
    gl = _load_gl_runner(args.pkg_dir)
    log = gl.Log(quiet=bool(args.daemon))

    import types as _types

    paths = [str(args.pkg_dir / "shim"), str(args.pkg_dir / "src")]
    if args.site != "none" and os.path.isdir(args.site):
        paths.append(os.path.abspath(args.site))
    for p in reversed(paths):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    for name in ("ms_pred.common.plot_utils", "ms_pred.nn_utils.tune_utils", "ms_pred.nn_utils.base_hyperopt"):
        sys.modules[name] = _types.ModuleType(name)
    for fn_n in ("plot_mol_as_vector", "plot_compare_ms", "plot_ms"):
        setattr(sys.modules["ms_pred.common.plot_utils"], fn_n, lambda *x, **k: None)
    sys.meta_path.insert(0, gl._StubFinder(["pygmtools", "h5py", "multiprocess", "platformdirs"]))

    import torch
    import ms_pred.common as common

    dev = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    max_atoms = int(max(1, min(100, args.max_atoms)))
    w2_pos = float(max(0.0, min(1.0, args.glt_blend_w2)))
    has_glt2 = bool(args.glt_ckpt2 is not None and args.glt_ckpt2.is_file())
    has_neg_pass = bool(args.glt_neg_ckpt is not None and args.glt_neg_ckpt.is_file())
    w2_neg = float(max(0.0, min(1.0, args.glt_neg_blend_w2)))
    subw_neg = float(max(0.0, min(1.0, args.glt_neg_v2_subw)))
    has_neg2 = bool(has_neg_pass and args.glt_neg_ckpt2 is not None and args.glt_neg_ckpt2.is_file())
    has_neg3 = bool(has_neg2 and args.glt_neg_ckpt3 is not None and args.glt_neg_ckpt3.is_file())

    _int8_load_ctx = _get_patch_torch_load_int8_auto()
    with _int8_load_ctx():
        m_orig = gl.load_model(str(args.pkg_dir), dev, log)
        m_glt = gl.load_model(str(args.pkg_dir), dev, log, ckpt=str(args.glt_ckpt))
        m_glt2 = gl.load_model(str(args.pkg_dir), dev, log, ckpt=str(args.glt_ckpt2)) if has_glt2 else None
    m_neg = None
    m_neg2 = None
    m_neg3 = None

    def _move_models_to(models_seq, target_dev: str) -> bool:
        if dev == "cpu":
            return False
        moved = False
        t_dev = torch.device(target_dev)
        for m_obj in models_seq:
            if m_obj is None:
                continue
            try:
                p0 = next(m_obj.parameters())
                if p0.device != t_dev:
                    m_obj.to(t_dev)
                    moved = True
            except StopIteration:
                pass
        return moved

    if has_neg_pass and args.daemon:
        # Keep Neg models resident in CPU RAM at startup so T4 15 GB VRAM NEVER holds 4-6 Graphormer models at once!
        neg_init_dev = "cpu" if dev != "cpu" else dev
        with _int8_load_ctx():
            m_neg = gl.load_model(str(args.pkg_dir), neg_init_dev, log, ckpt=str(args.glt_neg_ckpt))
            if has_neg2:
                m_neg2 = gl.load_model(str(args.pkg_dir), neg_init_dev, log, ckpt=str(args.glt_neg_ckpt2))
            if has_neg3:
                m_neg3 = gl.load_model(str(args.pkg_dir), neg_init_dev, log, ckpt=str(args.glt_neg_ckpt3))
    blend_pos_tag = f"+{args.glt_ckpt2.name}@{w2_pos:.2f}" if has_glt2 and args.glt_ckpt2 is not None else ""
    log(
        f"Dual-Head GLACIER + GLACIER-T ({args.glt_ckpt.name}{blend_pos_tag}, max_atoms={max_atoms}, "
        f"pos_adducts={args.pos_adducts}, sum_ce_alpha={args.sum_ce_alpha:.2f}, max_cache_mb={float(args.max_cache_mb):.0f}, "
        f"daemon={args.daemon}) loaded on {dev}"
    )

    from ms_pred.glacier import dataset as gl_ds

    collate = gl_ds.IntenDataset.collate_fn
    fz = FastSharedFeaturizer(m_orig, cache_cap=32768, max_cache_mb=float(args.max_cache_mb))
    sum_ce_alpha = float(max(0.0, min(1.0, args.sum_ce_alpha)))
    sum_ce_mode = str(args.sum_ce_mode)
    err_logged = [0]

    # Persistent prediction caches (reused across chunks AND across daemon requests!)
    cache_orig: dict[tuple, tuple | None] = {}
    cache_glt: dict[tuple, tuple | None] = {}
    cache_glt2: dict[tuple, tuple | None] = {}
    pcache_orig: dict[tuple, tuple | None] = {}
    pcache_glt: dict[tuple, tuple | None] = {}
    pcache_glt2: dict[tuple, tuple | None] = {}
    cache_neg: dict[tuple, tuple | None] = {}
    cache_neg2: dict[tuple, tuple | None] = {}
    cache_neg3: dict[tuple, tuple | None] = {}
    pcache_neg: dict[tuple, tuple | None] = {}
    pcache_neg2: dict[tuple, tuple | None] = {}
    pcache_neg3: dict[tuple, tuple | None] = {}

    # Native GLACIER Pos (all 7 native adducts) & Neg (all 5 native adducts) maps — dynamically verified against ms_pred!
    _RAW_POS_ALL7 = {
        "[M+H]+": "[M+H]+",
        "[M+H]1+": "[M+H]+",
        "[M+Na]+": "[M+Na]+",
        "[M+Na]1+": "[M+Na]+",
        "[M+K]+": "[M+K]+",
        "[M+K]1+": "[M+K]+",
        "[M+NH4]+": "[M+NH4]+",
        "[M+NH4]1+": "[M+NH4]+",
        "[M+H3N+H]+": "[M+NH4]+",
        "[M+H-H2O]+": "[M+H-H2O]+",
        "[M-H2O+H]+": "[M+H-H2O]+",
        "[M+H-2H2O]+": "[M+H-2H2O]+",
        "[M-2H2O+H]+": "[M+H-2H2O]+",
        "[M-H4O2+H]+": "[M+H-2H2O]+",
        "[M]+": "[M]+",
        "[M]1+": "[M]+",
    }
    _POS_AD_MAP = {
        k: v
        for k, v in _RAW_POS_ALL7.items()
        if v in common.ion2onehot_pos and v in common.ion2mass
    }
    _RAW_NEG_ALL5 = {
        "[M-H]-": "[M-H]-",
        "[M-H]1-": "[M-H]-",
        "[M+FA-H]-": "[M+CHO2]-",
        "[M+CH2O2-H]-": "[M+CHO2]-",
        "[M+CHO2]-": "[M+CHO2]-",
        "[M+HCOO]-": "[M+CHO2]-",
        "[M+Cl]-": "[M+Cl]-",
        "[M+Cl]1-": "[M+Cl]-",
        "[M-H2O-H]-": "[M-H2O-H]-",
        "[M-H-H2O]-": "[M-H2O-H]-",
        "[M-H-CO2]-": "[M-H-CO2]-",
        "[M-CO2-H]-": "[M-H-CO2]-",
    }
    _NEG_AD_MAP = {
        k: v
        for k, v in _RAW_NEG_ALL5.items()
        if v in common.ion2onehot_pos and v in common.ion2mass
    }

    def _smiles_ok_capped(smi: str, cap: int | None = None) -> bool:
        ok, _ = gl.smiles_ok(smi)
        if not ok:
            return False
        rec = gl._CANON.get(smi)
        lim = max_atoms if cap is None else int(cap)
        return rec is not None and rec[0] is not None and int(rec[1]) <= lim

    keep_legacy_v1_pos = bool(args.keep_legacy_s5_v1)
    keep_legacy_v1_neg = bool(args.keep_legacy_s5_v1 and not args.neg_in_s5)
    legacy_max_atoms = int(max(1, min(100, args.legacy_max_atoms)))

    def _safe_batch_size_for(L: int, bs_max: int, n_models_active: int) -> int:
        bs = gl.batch_size_for(L, bs_max, bs_max * gl.ATOM_BUDGET_PER_BS)
        # Models execute sequentially under torch.inference_mode() (only 1 model's activations in VRAM at once,
        # +60 MB static weights per extra model) and _safe_dual/_safe_neg auto-halve on OOM. Keep full v25 batch
        # throughput for L<=65 and only guard extreme heavy molecules (L>65 -> <=8, L>75 -> <=4)!
        if L > 75:
            bs = min(bs, 4)
        elif L > 65:
            bs = min(bs, 8)
        return int(max(1, bs))

    def _blend_score_dicts(
        d1: dict[str, float | None],
        d2: dict[str, float | None],
        w2: float,
    ) -> dict[str, float | None]:
        out_b: dict[str, float | None] = {}
        w1 = 1.0 - float(w2)
        for c, v1 in d1.items():
            v2 = d2.get(c)
            if v1 is not None and v2 is not None and np.isfinite(v1) and np.isfinite(v2):
                out_b[c] = float(w1 * v1 + w2 * v2)
            elif v1 is not None and np.isfinite(v1):
                out_b[c] = float(v1)
            elif v2 is not None and np.isfinite(v2):
                out_b[c] = float(v2)
            else:
                out_b[c] = None
        return out_b

    def _pos_plan(mol_d: dict, scope_filter: str = "all") -> list[tuple]:
        if args.pos_adducts == "legacy" and scope_filter == "all":
            return gl.molecule_plan(mol_d)
        pl_p = []
        for sp in mol_d.get("spectra") or []:
            sc_sp = str(sp.get("scope", "both") or "both")
            if scope_filter == "v1" and sc_sp not in ("both", "v1"):
                continue
            if scope_filter == "v2" and sc_sp not in ("both", "v2"):
                continue
            md = sp.get("mode")
            is_pos = (md == 1) or (isinstance(md, str) and md.lower() in ("positive", "pos", "+", "1"))
            if not is_pos:
                continue
            ad_raw = str(sp.get("adduct") or "").strip()
            if scope_filter == "v1":
                if ad_raw not in ("[M+H]+", "[M+H]1+"):
                    continue
                ad_p = "[M+H]+"
            else:
                ad_p = _POS_AD_MAP.get(ad_raw)
                if not ad_p:
                    continue
            qm, qp = gl.prep_spectrum(sp)
            pl_p.append((qm, qp, ad_p, gl.instr_token(sp), gl.ce_bucket(gl.spectrum_ce(sp))))
        return pl_p

    def _plan_uses_sum_ce(plan: list[tuple]) -> bool:
        if sum_ce_alpha <= 0.0 or sum_ce_mode == "off":
            return False
        if sum_ce_mode == "always":
            return True
        return (len(plan) >= 2) or any(not np.isfinite(ceb) for _, _, _, _, ceb in plan)

    def _jobs_with_sum_ce(plan: list[tuple], cands: list[str]) -> set[tuple]:
        jobs_s = gl.molecule_jobs(plan, cands)
        if _plan_uses_sum_ce(plan):
            for _, _, ad, ins, _ in plan:
                for c in cands:
                    for ce_s in gl.SUM_CE:
                        jobs_s.add((c, ad, ins, float(ce_s)))
        return jobs_s

    def _score_with_sum_ce(plan: list[tuple], cands: list[str], cache: dict) -> dict[str, float | None]:
        if not _plan_uses_sum_ce(plan):
            return gl.score_molecule(plan, cands, cache)
        res = {}
        prep_cache: dict[tuple, tuple | None] = {}
        sum_cache: dict[tuple, tuple | None] = {}

        def _get_prep(key: tuple):
            if key not in prep_cache:
                pr = cache.get(key)
                prep_cache[key] = (
                    gl.prep_query(pr[0], pr[1], gl.FLOOR, gl.TOPK, gl.POWER, gl.ENTW)
                    if pr is not None
                    else None
                )
            return prep_cache[key]

        def _get_sum_prep(c: str, ad: str, ins: str):
            sk = (c, ad, ins)
            if sk not in sum_cache:
                parts = [cache.get((c, ad, ins, float(ce_s))) for ce_s in gl.SUM_CE]
                if all(p is not None for p in parts):
                    mg = gl.merge(parts)
                    sum_cache[sk] = gl.prep_query(mg[0], mg[1], gl.FLOOR, gl.TOPK, gl.POWER, gl.ENTW)
                else:
                    sum_cache[sk] = None
            return sum_cache[sk]

        for c in cands:
            sims = []
            for qm, qp, ad, ins, ceb in plan:
                p_sum = _get_sum_prep(c, ad, ins)
                p_single = _get_prep((c, ad, ins, float(ceb))) if np.isfinite(ceb) else p_sum
                s1 = gl.entropy_sim(qm, qp, p_single[0], p_single[1], gl.TOL, gl.PPM) if p_single is not None else np.nan
                s2 = gl.entropy_sim(qm, qp, p_sum[0], p_sum[1], gl.TOL, gl.PPM) if p_sum is not None else np.nan
                if np.isfinite(s1) and np.isfinite(s2):
                    s = (1.0 - sum_ce_alpha) * s1 + sum_ce_alpha * s2
                elif np.isfinite(s1):
                    s = s1
                else:
                    s = s2
                if np.isfinite(s):
                    sims.append(float(s))
            res[c] = float(np.mean(sims)) if sims else None
        return res

    prep_err_lock = threading.Lock()
    prep_err_stats = {"count": 0, "first_err": ""}

    def _prep_cpu_batch(keys: list[tuple]) -> tuple[list[int], dict | None]:
        items, idx = [], []
        for n, (c, ad, ins, ce) in enumerate(keys):
            try:
                items.append(fz.item(c, ad, float(ce), ins))
                idx.append(n)
            except Exception as exc:
                with prep_err_lock:
                    prep_err_stats["count"] += 1
                    cnt_e = prep_err_stats["count"]
                    if not prep_err_stats["first_err"]:
                        prep_err_stats["first_err"] = f"{str(c)[:48]}|{ad}: {exc!r}"
                if cnt_e <= 3:
                    msg = f"WARNING _prep_cpu_batch error #{cnt_e} (smi={str(c)[:48]}, ad={ad}): {exc!r}"
                    log(msg)
                    print(msg, file=sys.stderr, flush=True)
        if not items:
            return idx, None
        return idx, collate(items)

    def _run_dual_prepped(
        n_keys: int, idx: list[int], cpu_batch: dict | None, run_orig: bool = True
    ) -> tuple[list, list, list]:
        oo = [None] * n_keys
        og = [None] * n_keys
        og2 = [None] * n_keys
        if cpu_batch is not None:
            batch = gl._batch_to_device(cpu_batch, dev)
            with torch.inference_mode():
                if run_orig:
                    out_o, fc_o, ns_o = _forward_spec_batch_fast(m_orig, batch)
                else:
                    out_o = fc_o = ns_o = None
                out_g, fc_g, ns_g = _forward_spec_batch_fast(m_glt, batch)
                if m_glt2 is not None:
                    out_g2, fc_g2, ns_g2 = _forward_spec_batch_fast(m_glt2, batch)
                else:
                    out_g2 = fc_g2 = ns_g2 = None
            for bi, n in enumerate(idx):
                if out_o is not None:
                    nr_o = int(fc_o[bi]) * ns_o
                    oo[n] = gl.post(out_o[bi, :nr_o, :])
                nr_g = int(fc_g[bi]) * ns_g
                og[n] = gl.post(out_g[bi, :nr_g, :])
                if out_g2 is not None:
                    nr_g2 = int(fc_g2[bi]) * ns_g2
                    og2[n] = gl.post(out_g2[bi, :nr_g2, :])
        return oo, og, og2

    def _run_dual(keys: list[tuple], run_orig: bool = True) -> tuple[list, list, list]:
        idx, cpu_batch = _prep_cpu_batch(keys)
        return _run_dual_prepped(len(keys), idx, cpu_batch, run_orig=run_orig)

    def _safe_dual(
        keys: list[tuple],
        bs_box: list[int],
        prepped: tuple[list[int], dict | None] | None = None,
        run_orig: bool = True,
    ) -> tuple[list, list, list]:
        try:
            if prepped is not None:
                return _run_dual_prepped(len(keys), prepped[0], prepped[1], run_orig=run_orig)
            return _run_dual(keys, run_orig=run_orig)
        except Exception as exc:
            if err_logged[0] < 3:
                log(f"WARNING _run_dual error (n={len(keys)}): {exc!r}")
                err_logged[0] += 1
            if dev != "cpu":
                torch.cuda.empty_cache()
            if "out of memory" in str(exc).lower() and len(keys) > 4:
                bs_box[0] = max(4, len(keys) // 2)
        if len(keys) == 1:
            return [None], [None], [None]
        ao, ag, ag2 = [], [], []
        cs = max(1, len(keys) // 4)
        for c0 in range(0, len(keys), cs):
            xo, xg, xg2 = _safe_dual(keys[c0 : c0 + cs], bs_box, run_orig=run_orig)
            ao.extend(xo)
            ag.extend(xg)
            ag2.extend(xg2)
        return ao, ag, ag2

    _NEG_V1_ADDUCTS = {
        "[M-H]-", "[M-H]1-",
        "[M+FA-H]-", "[M+CH2O2-H]-", "[M+CHO2]-", "[M+HCOO]-",
        "[M+Cl]-", "[M+Cl]1-",
        "[M-H2O-H]-", "[M-H-H2O]-",
    }

    def _neg_plan(mol_d: dict, scope_filter: str = "all") -> list[tuple]:
        pl_n = []
        for sp in mol_d.get("spectra") or []:
            sc_sp = str(sp.get("scope", "both") or "both")
            if scope_filter == "v1" and sc_sp not in ("both", "v1"):
                continue
            if scope_filter == "v2" and sc_sp not in ("both", "v2"):
                continue
            md = sp.get("mode")
            is_neg = (md == -1) or (md == 0) or (isinstance(md, str) and md.lower() in ("negative", "neg", "-", "-1", "0"))
            if not is_neg:
                continue
            ad_raw = str(sp.get("adduct") or "").strip()
            if scope_filter == "v1" and ad_raw not in _NEG_V1_ADDUCTS:
                continue
            ad_n = _NEG_AD_MAP.get(ad_raw)
            if not ad_n:
                continue
            qm, qp = gl.prep_spectrum(sp)
            pl_n.append((qm, qp, ad_n, gl.instr_token(sp), gl.ce_bucket(gl.spectrum_ce(sp))))
        return pl_n

    def _process_request(in_path: Path, out_path: Path, budget_sec: float, is_daemon_req: bool) -> int:
        nonlocal m_orig, m_glt, m_glt2, m_neg, m_neg2, m_neg3
        t0 = time.time()
        deadline = t0 + float(budget_sec)
        pos_deadline = t0 + float(budget_sec) * (0.70 if has_neg_pass else 1.0)
        with prep_err_lock:
            prep_err_before = prep_err_stats["count"]

        if is_daemon_req and dev != "cpu":
            # Offload Neg models to CPU while Pos runs so 15 GB T4 VRAM never holds Pos + Neg simultaneously!
            moved_n = _move_models_to((m_neg, m_neg2, m_neg3), "cpu")
            if moved_n:
                torch.cuda.empty_cache()
            _move_models_to((m_orig, m_glt, m_glt2), dev)

        mols = json.loads(in_path.read_text(encoding="utf-8"))
        out_orig = {m["mid"]: {c: None for c in m["cands"]} for m in mols}
        out_glt = {m["mid"]: {c: None for c in m["cands"]} for m in mols}
        out_glt_v2 = {m["mid"]: {c: None for c in m["cands"]} for m in mols}
        out_glt_v1v2 = {m["mid"]: {c: None for c in m["cands"]} for m in mols}
        out_glt_neg = {m["mid"]: {c: None for c in m["cands"]} for m in mols}
        out_glt_v2_neg = {m["mid"]: {c: None for c in m["cands"]} for m in mols}
        out_glt_v1v2_neg = {m["mid"]: {c: None for c in m["cands"]} for m in mols}

        def _payload_dict() -> dict:
            return {
                "orig": out_orig,
                "glt": out_glt,
                "glt_v2": out_glt_v2,
                "glt_v1v2": out_glt_v1v2,
                "glt_neg": out_glt_neg,
                "glt_v2_neg": out_glt_v2_neg,
                "glt_v1v2_neg": out_glt_v1v2_neg,
            }

        gl.write_json(str(out_path), _payload_dict())

        bs_box = [int(args.bs)]
        n_pos_models = 3 if has_glt2 else 2
        n_cov = 0
        # Exact v25 checkpoint granularity (32 mols) so out.json flushes frequently & working set stays compact!
        chunk_sz = 32

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pf_ex:
            for ch0 in range(0, len(mols), chunk_sz):
                if time.time() > pos_deadline:
                    break
                chunk = mols[ch0 : ch0 + chunk_sz]
                plans = []
                jobs = set()
                for m in chunk:
                    if keep_legacy_v1_pos:
                        pl_v1 = _pos_plan(m, "v1")
                        cands_v1 = [c for c in m["cands"] if _smiles_ok_capped(c, legacy_max_atoms)]
                        pl_v2 = _pos_plan(m, "v2")
                        cands_v2 = [c for c in m["cands"] if _smiles_ok_capped(c)]
                        plans.append((m, pl_v1, cands_v1, pl_v2, cands_v2))
                        if pl_v1 and cands_v1:
                            jobs |= _jobs_with_sum_ce(pl_v1, cands_v1)
                        if pl_v2 and cands_v2:
                            jobs |= _jobs_with_sum_ce(pl_v2, cands_v2)
                    else:
                        pl = _pos_plan(m, "all")
                        cands_ok = [c for c in m["cands"] if _smiles_ok_capped(c)]
                        plans.append((m, pl, cands_ok, pl, cands_ok))
                        if pl and cands_ok:
                            jobs |= _jobs_with_sum_ce(pl, cands_ok)

                todo = sorted(j for j in jobs if j not in cache_orig)
                need: dict[tuple, list[tuple]] = {}
                for smi, ad, ins, ce in todo:
                    c = gl._CANON.get(smi, (None,))[0]
                    if c is None:
                        cache_orig[(smi, ad, ins, ce)] = None
                        cache_glt[(smi, ad, ins, ce)] = None
                        if has_glt2:
                            cache_glt2[(smi, ad, ins, ce)] = None
                        continue
                    k = (c, ad, ins, float(ce))
                    if k in pcache_orig:
                        cache_orig[(smi, ad, ins, ce)] = pcache_orig[k]
                        cache_glt[(smi, ad, ins, ce)] = pcache_glt[k]
                        if has_glt2:
                            cache_glt2[(smi, ad, ins, ce)] = pcache_glt2.get(k)
                        continue
                    need.setdefault(k, []).append((smi, ad, ins, ce))

                heavy = {k: gl._CANON[v[0][0]][1] for k, v in need.items()}
                if keep_legacy_v1_pos:
                    keys = sorted(need, key=lambda k: (0 if k[1] == "[M+H]+" else 1, heavy[k], k[0], k[1], k[2], k[3]))
                else:
                    keys = sorted(need, key=lambda k: (heavy[k], k[0], k[1], k[2], k[3]))

                # Dynamic live-`bs_box[0]` prefetched execution with strict prefetch-drain on OOM!
                def _pos_exec_one(sub_k: list[tuple], prepped_k: tuple[list[int], dict | None]) -> tuple[list, list, list]:
                    run_orig_b = (not keep_legacy_v1_pos) or any(k[1] == "[M+H]+" for k in sub_k)
                    return _run_dual_prepped(len(sub_k), prepped_k[0], prepped_k[1], run_orig=run_orig_b)

                def _pos_on_err(exc: Exception, sub_k: list[tuple]) -> None:
                    if err_logged[0] < 3:
                        msg = f"WARNING _run_dual error (n={len(sub_k)}): {exc!r}"
                        log(msg)
                        print(msg, file=sys.stderr, flush=True)
                        err_logged[0] += 1
                    if dev != "cpu":
                        torch.cuda.empty_cache()
                    if "out of memory" in str(exc).lower() and len(sub_k) > 4:
                        bs_box[0] = max(4, min(bs_box[0], len(sub_k) // 2))

                def _pos_on_done(sub_k: list[tuple], res_t: tuple) -> None:
                    oo, og, og2 = res_t
                    for k, vo, vg, vg2 in zip(sub_k, oo, og, og2):
                        po = (vo[0].astype(np.float64), vo[1].astype(np.float64)) if (vo is not None and len(vo[0]) > 0) else None
                        pg = (vg[0].astype(np.float64), vg[1].astype(np.float64)) if (vg is not None and len(vg[0]) > 0) else None
                        pcache_orig[k] = po
                        pcache_glt[k] = pg
                        if has_glt2:
                            pg2 = (vg2[0].astype(np.float64), vg2[1].astype(np.float64)) if (vg2 is not None and len(vg2[0]) > 0) else None
                            pcache_glt2[k] = pg2
                        for j in need[k]:
                            cache_orig[j] = po
                            cache_glt[j] = pg
                            if has_glt2:
                                cache_glt2[j] = pg2

                _exec_dynamic_prefetched_batches(
                    keys=keys,
                    heavy_map=heavy,
                    bs_box=bs_box,
                    n_models_active=n_pos_models,
                    batch_size_fn=_safe_batch_size_for,
                    prep_fn=_prep_cpu_batch,
                    exec_fn=_pos_exec_one,
                    empty_result_fn=lambda: ([None], [None], [None]),
                    pf_ex=pf_ex,
                    deadline_ts=pos_deadline,
                    on_error=_pos_on_err,
                    on_batch_done=_pos_on_done,
                )

                for m, pl_v1, cands_v1, pl_v2, cands_v2 in plans:
                    cov_m = False
                    if pl_v1 and cands_v1:
                        ro = _score_with_sum_ce(pl_v1, cands_v1, cache_orig)
                        rg_v1 = _score_with_sum_ce(pl_v1, cands_v1, cache_glt)
                        if (not keep_legacy_v1_pos) and has_glt2 and w2_pos > 0.0:
                            rg2_v1 = _score_with_sum_ce(pl_v1, cands_v1, cache_glt2)
                            rg_v1 = _blend_score_dicts(rg_v1, rg2_v1, w2_pos)
                        for c, v in ro.items():
                            out_orig[m["mid"]][c] = v
                        for c, v in rg_v1.items():
                            out_glt[m["mid"]][c] = v
                        if any(v is not None for v in ro.values()):
                            cov_m = True
                    if pl_v2 and cands_v2:
                        rg_new95 = _score_with_sum_ce(pl_v2, cands_v2, cache_glt)
                        if has_glt2:
                            rg2_new95 = _score_with_sum_ce(pl_v2, cands_v2, cache_glt2)
                            for c, v in rg2_new95.items():
                                out_glt_v2[m["mid"]][c] = v
                            rg_v1v2 = _blend_score_dicts(rg_new95, rg2_new95, 0.50)
                            for c, v in rg_v1v2.items():
                                out_glt_v1v2[m["mid"]][c] = v
                            if any(v is not None for v in rg2_new95.values()):
                                cov_m = True
                        else:
                            for c, v in rg_new95.items():
                                out_glt_v1v2[m["mid"]][c] = v
                    if cov_m:
                        n_cov += 1
                gl.write_json(str(out_path), _payload_dict())

            log(f"Dual-Head GLACIER + GLACIER-T DONE: {n_cov}/{len(mols)} covered mols in {time.time()-t0:.1f}s")

            # Pass 2: Negative-Mode `GLACIER-T-Neg` (REUSES `fz` Graphormer base_cache from Pos pass!)
            if has_neg_pass and time.time() < deadline - 30.0:
                neg_mols_plans = []
                for m in mols:
                    if keep_legacy_v1_neg:
                        pln_v1 = _neg_plan(m, "v1")
                        cands_v1 = [c for c in m["cands"] if _smiles_ok_capped(c, legacy_max_atoms)]
                        pln_v2 = _neg_plan(m, "v2")
                        cands_v2 = [c for c in m["cands"] if _smiles_ok_capped(c)]
                        if (pln_v1 and cands_v1) or (pln_v2 and cands_v2):
                            neg_mols_plans.append((m, pln_v1, cands_v1, pln_v2, cands_v2))
                    else:
                        pln = _neg_plan(m, "all")
                        cands_ok = [c for c in m["cands"] if _smiles_ok_capped(c)]
                        if pln and cands_ok:
                            neg_mols_plans.append((m, pln, cands_ok, pln, cands_ok))

                if neg_mols_plans:
                    t_neg = time.time()
                    if is_daemon_req and dev != "cpu":
                        # Offload Pos models to CPU while Neg runs so T4 15 GB VRAM stays roomy!
                        moved_p = _move_models_to((m_orig, m_glt, m_glt2), "cpu")
                        if moved_p:
                            torch.cuda.empty_cache()
                    if m_neg is None:
                        if not is_daemon_req:
                            del m_orig, m_glt, m_glt2
                            m_orig = None
                            m_glt = None
                            m_glt2 = None
                            gc.collect()
                            if dev != "cpu":
                                torch.cuda.empty_cache()
                        with _int8_load_ctx():
                            m_neg = gl.load_model(str(args.pkg_dir), dev, log, ckpt=str(args.glt_neg_ckpt))
                            if has_neg2 and args.glt_neg_ckpt2 is not None:
                                m_neg2 = gl.load_model(str(args.pkg_dir), dev, log, ckpt=str(args.glt_neg_ckpt2))
                            if has_neg3 and args.glt_neg_ckpt3 is not None:
                                m_neg3 = gl.load_model(str(args.pkg_dir), dev, log, ckpt=str(args.glt_neg_ckpt3))
                        neg_tag = ""
                        if has_neg2 and args.glt_neg_ckpt2 is not None:
                            neg_tag += f"+{args.glt_neg_ckpt2.name}"
                            if has_neg3 and args.glt_neg_ckpt3 is not None:
                                neg_tag += f"/{args.glt_neg_ckpt3.name}(subw={subw_neg:.2f})"
                            neg_tag += f"@{w2_neg:.2f}"
                        log(f"GLACIER-T-Neg ({args.glt_neg_ckpt.name}{neg_tag}) loaded for {len(neg_mols_plans)} neg-covered mols on {dev}")
                    elif is_daemon_req and dev != "cpu":
                        _move_models_to((m_neg, m_neg2, m_neg3), dev)

                    def _run_neg_prepped(n_keys: int, idx: list[int], cpu_batch: dict | None) -> tuple[list, list, list]:
                        on = [None] * n_keys
                        on2 = [None] * n_keys
                        on3 = [None] * n_keys
                        if cpu_batch is not None:
                            batch = gl._batch_to_device(cpu_batch, dev)
                            with torch.inference_mode():
                                out_n, fc_n, ns_n = _forward_spec_batch_fast(m_neg, batch)
                                if m_neg2 is not None:
                                    out_n2, fc_n2, ns_n2 = _forward_spec_batch_fast(m_neg2, batch)
                                else:
                                    out_n2 = fc_n2 = ns_n2 = None
                                if m_neg3 is not None:
                                    out_n3, fc_n3, ns_n3 = _forward_spec_batch_fast(m_neg3, batch)
                                else:
                                    out_n3 = fc_n3 = ns_n3 = None
                            for bi, n in enumerate(idx):
                                nr_n = int(fc_n[bi]) * ns_n
                                on[n] = gl.post(out_n[bi, :nr_n, :])
                                if out_n2 is not None:
                                    nr_n2 = int(fc_n2[bi]) * ns_n2
                                    on2[n] = gl.post(out_n2[bi, :nr_n2, :])
                                if out_n3 is not None:
                                    nr_n3 = int(fc_n3[bi]) * ns_n3
                                    on3[n] = gl.post(out_n3[bi, :nr_n3, :])
                        return on, on2, on3

                    def _safe_neg(keys_s: list[tuple], bs_b: list[int], prepped: tuple[list[int], dict | None] | None = None) -> tuple[list, list, list]:
                        try:
                            if prepped is not None:
                                return _run_neg_prepped(len(keys_s), prepped[0], prepped[1])
                            idx_l, cb_l = _prep_cpu_batch(keys_s)
                            return _run_neg_prepped(len(keys_s), idx_l, cb_l)
                        except Exception as exc:
                            if err_logged[0] < 6:
                                log(f"WARNING _run_neg error (n={len(keys_s)}): {exc!r}")
                                err_logged[0] += 1
                            if dev != "cpu":
                                torch.cuda.empty_cache()
                            if "out of memory" in str(exc).lower() and len(keys_s) > 4:
                                bs_b[0] = max(4, len(keys_s) // 2)
                        if len(keys_s) == 1:
                            return [None], [None], [None]
                        an, an2, an3 = [], [], []
                        cs = max(1, len(keys_s) // 4)
                        for c0 in range(0, len(keys_s), cs):
                            xn, xn2, xn3 = _safe_neg(keys_s[c0 : c0 + cs], bs_b)
                            an.extend(xn)
                            an2.extend(xn2)
                            an3.extend(xn3)
                        return an, an2, an3

                    n_neg_models = 1 + int(has_neg2) + int(has_neg3)
                    n_neg_cov = 0
                    for ch0 in range(0, len(neg_mols_plans), chunk_sz):
                        if time.time() > deadline:
                            break
                        ch_n = neg_mols_plans[ch0 : ch0 + chunk_sz]
                        jobs_n = set()
                        for _, pln_v1, cands_v1, pln_v2, cands_v2 in ch_n:
                            if pln_v1 and cands_v1:
                                jobs_n |= _jobs_with_sum_ce(pln_v1, cands_v1)
                            if pln_v2 and cands_v2:
                                jobs_n |= _jobs_with_sum_ce(pln_v2, cands_v2)
                        todo_n = sorted(j for j in jobs_n if j not in cache_neg)
                        need_n: dict[tuple, list[tuple]] = {}
                        for smi, ad, ins, ce in todo_n:
                            c = gl._CANON.get(smi, (None,))[0]
                            if c is None:
                                cache_neg[(smi, ad, ins, ce)] = None
                                if has_neg2:
                                    cache_neg2[(smi, ad, ins, ce)] = None
                                if has_neg3:
                                    cache_neg3[(smi, ad, ins, ce)] = None
                                continue
                            k = (c, ad, ins, float(ce))
                            if k in pcache_neg:
                                cache_neg[(smi, ad, ins, ce)] = pcache_neg[k]
                                if has_neg2:
                                    cache_neg2[(smi, ad, ins, ce)] = pcache_neg2.get(k)
                                if has_neg3:
                                    cache_neg3[(smi, ad, ins, ce)] = pcache_neg3.get(k)
                                continue
                            need_n.setdefault(k, []).append((smi, ad, ins, ce))
                        heavy_n = {k: gl._CANON[v[0][0]][1] for k, v in need_n.items()}
                        keys_n = sorted(need_n, key=lambda k: (heavy_n[k], k[0], k[1], k[2], k[3]))

                        def _neg_exec_one(sub_k: list[tuple], prepped_k: tuple[list[int], dict | None]) -> tuple[list, list, list]:
                            return _run_neg_prepped(len(sub_k), prepped_k[0], prepped_k[1])

                        def _neg_on_err(exc: Exception, sub_k: list[tuple]) -> None:
                            if err_logged[0] < 6:
                                msg = f"WARNING _run_neg error (n={len(sub_k)}): {exc!r}"
                                log(msg)
                                print(msg, file=sys.stderr, flush=True)
                                err_logged[0] += 1
                            if dev != "cpu":
                                torch.cuda.empty_cache()
                            if "out of memory" in str(exc).lower() and len(sub_k) > 4:
                                bs_box[0] = max(4, min(bs_box[0], len(sub_k) // 2))

                        def _neg_on_done(sub_k: list[tuple], res_t: tuple) -> None:
                            on, on2, on3 = res_t
                            for k, vn, vn2, vn3 in zip(sub_k, on, on2, on3):
                                pn = (vn[0].astype(np.float64), vn[1].astype(np.float64)) if (vn is not None and len(vn[0]) > 0) else None
                                pcache_neg[k] = pn
                                if has_neg2:
                                    pn2 = (vn2[0].astype(np.float64), vn2[1].astype(np.float64)) if (vn2 is not None and len(vn2[0]) > 0) else None
                                    pcache_neg2[k] = pn2
                                if has_neg3:
                                    pn3 = (vn3[0].astype(np.float64), vn3[1].astype(np.float64)) if (vn3 is not None and len(vn3[0]) > 0) else None
                                    pcache_neg3[k] = pn3
                                for j in need_n[k]:
                                    cache_neg[j] = pn
                                    if has_neg2:
                                        cache_neg2[j] = pn2
                                    if has_neg3:
                                        cache_neg3[j] = pn3

                        _exec_dynamic_prefetched_batches(
                            keys=keys_n,
                            heavy_map=heavy_n,
                            bs_box=bs_box,
                            n_models_active=n_neg_models,
                            batch_size_fn=_safe_batch_size_for,
                            prep_fn=_prep_cpu_batch,
                            exec_fn=_neg_exec_one,
                            empty_result_fn=lambda: ([None], [None], [None]),
                            pf_ex=pf_ex,
                            deadline_ts=deadline,
                            on_error=_neg_on_err,
                            on_batch_done=_neg_on_done,
                        )
                        for m, pln_v1, cands_v1, pln_v2, cands_v2 in ch_n:
                            cov_n = False
                            same_neg_plan = (not keep_legacy_v1_neg) and (pln_v1 is pln_v2) and (cands_v1 is cands_v2)
                            rn_v1_raw = None
                            rn2_v1_raw = None
                            if pln_v1 and cands_v1:
                                rn_v1_raw = _score_with_sum_ce(pln_v1, cands_v1, cache_neg)
                                if (not keep_legacy_v1_neg) and has_neg2 and w2_neg > 0.0:
                                    rn2_v1_raw = _score_with_sum_ce(pln_v1, cands_v1, cache_neg2)
                                    if has_neg3:
                                        rn3_v1 = _score_with_sum_ce(pln_v1, cands_v1, cache_neg3)
                                        rn2_v1_raw = _blend_score_dicts(rn2_v1_raw, rn3_v1, subw_neg)
                                    rn_v1_out = _blend_score_dicts(rn_v1_raw, rn2_v1_raw, w2_neg)
                                else:
                                    rn_v1_out = rn_v1_raw
                                for c, v in rn_v1_out.items():
                                    out_glt_neg[m["mid"]][c] = v
                                if any(v is not None for v in rn_v1_out.values()):
                                    cov_n = True
                            if pln_v2 and cands_v2:
                                rn_new95 = rn_v1_raw if (same_neg_plan and rn_v1_raw is not None) else _score_with_sum_ce(pln_v2, cands_v2, cache_neg)
                                if has_neg2:
                                    if same_neg_plan and rn2_v1_raw is not None:
                                        rn_v2_5050 = rn2_v1_raw
                                    else:
                                        rn2_new95 = _score_with_sum_ce(pln_v2, cands_v2, cache_neg2)
                                        if has_neg3:
                                            rn3_new95 = _score_with_sum_ce(pln_v2, cands_v2, cache_neg3)
                                            rn_v2_5050 = _blend_score_dicts(rn2_new95, rn3_new95, subw_neg)
                                        else:
                                            rn_v2_5050 = rn2_new95
                                    for c, v in rn_v2_5050.items():
                                        out_glt_v2_neg[m["mid"]][c] = v
                                    w2_post_n = w2_neg if (not keep_legacy_v1_neg and w2_neg > 0.0) else 0.50
                                    rn_v1v2 = _blend_score_dicts(rn_new95, rn_v2_5050, w2_post_n)
                                    for c, v in rn_v1v2.items():
                                        out_glt_v1v2_neg[m["mid"]][c] = v
                                    if any(v is not None for v in rn_v2_5050.values()):
                                        cov_n = True
                                else:
                                    for c, v in rn_new95.items():
                                        out_glt_v1v2_neg[m["mid"]][c] = v
                            if cov_n:
                                n_neg_cov += 1
                        gl.write_json(str(out_path), _payload_dict())
                    log(f"GLACIER-T-Neg DONE: {n_neg_cov}/{len(neg_mols_plans)} neg-covered mols in {time.time()-t_neg:.1f}s")
        with prep_err_lock:
            n_req_prep_err = prep_err_stats["count"] - prep_err_before
            first_prep_err = prep_err_stats["first_err"]
        if n_req_prep_err > 0:
            msg = f"WARNING _prep_cpu_batch dropped {n_req_prep_err} candidate-key(s) (first_err={first_prep_err})"
            log(msg)
            print(msg, file=sys.stderr, flush=True)
        return n_cov

    if not args.daemon:
        _process_request(args.in_json, args.out_json, float(args.budget), is_daemon_req=False)
        return

    # Persistent Daemon Mode: serve arbitrary JSON-lines requests without reloading checkpoints!
    print("__DAEMON_READY__", flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            print("__DAEMON_RESP__" + json.dumps({"status": "error", "error": repr(exc)}), flush=True)
            continue
        if req.get("cmd") == "quit":
            print("__DAEMON_RESP__" + json.dumps({"status": "bye"}), flush=True)
            break
        t_req = time.time()
        try:
            n_c = _process_request(
                Path(req["in_json"]),
                Path(req["out_json"]),
                float(req.get("budget", args.budget)),
                is_daemon_req=True,
            )
            print("__DAEMON_RESP__" + json.dumps({"status": "ok", "n_cov": int(n_c), "elapsed": round(time.time() - t_req, 2)}), flush=True)
        except Exception as exc:
            print("__DAEMON_RESP__" + json.dumps({"status": "error", "error": repr(exc)}), flush=True)


if __name__ == "__main__":
    main()
