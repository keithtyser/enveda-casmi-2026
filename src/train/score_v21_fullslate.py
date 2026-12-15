#!/usr/bin/env python3
"""Score a trusted WS56 capture with the WS57 readers. Use a new output path."""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import pickle
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ws62_common import BASE, SIBLINGS, WS57, WS61, load_overlay, load_ws57, require_rdkit, sha256
from ws62_scoring_fm import SHORT, fm_inputs, merge_v21_lora as merge_v21_lora, score_fms

FAMILIES = ("v21_mist", "v21_iso", "v21_fm")
VARIANTS = ("pure", "soup")
SPECTRA = ("molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
           "adduct", "ionization_mode", "instrument_type", "collision_energy_ev",
           "collision_energy_orig")
WS56_FIELDS = {*SPECTRA, "spectrum_id", "base_peak_intensity", "collision_energy_orig_units"}
Query = dict[str, Any]
Paths = dict[str, list[Path]]
Scores = dict[str, dict[str, np.ndarray]]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--out-parquet", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--his-extra-k", type=int, default=40)
    parser.add_argument("--include-v18-v20", action="store_true")
    parser.add_argument("--include-regio", action="store_true")
    parser.add_argument("--skip-missing-v21-fms", action="store_true")
    parser.add_argument("--ws57-dir", type=Path, default=WS57)
    parser.add_argument("--ws61-dir", type=Path, default=WS61)
    choices = {"families": FAMILIES, "fm_arches": tuple(SHORT), "variants": VARIANTS}
    for name, allowed in choices.items():
        default = ",".join(allowed)
        parser.add_argument("--" + name.replace("_", "-"), default=default,
                            help=f"Comma-separated subset of {default}")
    args = parser.parse_args(argv)
    if args.his_extra_k < 0:
        parser.error("--his-extra-k must be nonnegative")
    for name, allowed in choices.items():
        values = tuple(v.strip() for v in getattr(args, name).split(","))
        if set(values) - set(allowed) or len(set(values)) != len(values):
            parser.error(f"Choose distinct {name} from {', '.join(allowed)}")
        setattr(args, name, values)
    return args


def _check_path(path: Path) -> None:
    for p in (path, path.resolve()):
        name = p.name.casefold()
        if ("truth" in name or name.startswith(("answers.", "labels."))
                or any(part.casefold() in {"truth", "truth_all"} for part in p.parts)):
            raise ValueError(f"Forbidden truth path: {path}")


def _inputs(args: argparse.Namespace) -> dict[str, Path]:
    work = args.run_dir / "working"
    return {"v11e2_slates.pkl": work / "v11e2_slates.pkl",
            "his_pool.parquet": work / "his_pool.parquet", "test.parquet": args.test_parquet}


def guard_paths(args: argparse.Namespace) -> None:
    """Reject ambiguous inputs and collisions before loading a replay or reserving CUDA."""
    out = args.out_parquet
    inputs = _inputs(args)
    for path in (*inputs.values(), out, args.run_dir, args.ws57_dir, args.ws61_dir, args.base):
        _check_path(path)
    if not all(p.suffix.lower() == ".parquet" for p in
               (out, args.test_parquet, args.test_parquet.resolve())):
        raise ValueError("Use .parquet files for spectra and scores")
    reserved = {"fullslate_neural_scores.parquet", *inputs}
    if (out.name.casefold() in reserved or out.resolve().name.casefold() in reserved
            or out.resolve() in {p.resolve() for p in inputs.values()}):
        raise ValueError(f"Refusing to overwrite a replay input or WS57 scores: {out}")
    for final in (out, out.with_suffix(".timing.json")):
        for path in (final, final.with_name(final.name + ".partial")):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Use a new output path: {path}")


def discover_v21(args: argparse.Namespace) -> tuple[Paths, list[str]]:
    paths: Paths = {}
    skipped = []
    runs = args.base / "runs"
    for variant in args.variants:
        subdir = "soup_0.5" if variant == "soup" else ""
        for family, label, folder, stem in (
            ("v21_mist", "v21m", "v21_mist_xxl_instdrop", "v19_mist_xxl_synth"),
            ("v21_iso", "v21xxl", "v21_isocross_xxl_full80", "v19_isocross_xxl"),
        ):
            if family in args.families:
                paths[f"{label}_{variant}"] = [
                    runs / folder / subdir / f"{stem}_fold{i}_best_q8.pt" for i in range(5)]
        if "v21_fm" in args.families:
            for arch in args.fm_arches:
                folder = runs / "ws60_v21_fm_instdrop" / arch / subdir
                paths[f"v21fm_{variant}_{SHORT[arch]}"] = [
                    folder / f"v21_instdrop_{arch}_fold{i}_best_fp16.pt" for i in range(5)]
    for label, folds in list(paths.items()):
        for path in folds:
            _check_path(path)
        missing = [p for p in folds if not p.is_file()]
        if missing:
            if not (label.startswith("v21fm_") and args.skip_missing_v21_fms):
                raise FileNotFoundError(f"{label} needs all five folds. Missing: {missing}")
            skipped.append(label)
            del paths[label]
    return paths, skipped


def append_regio(candidates: pd.DataFrame, slates: dict, overlay: ModuleType,
                 regio: ModuleType, pool: ModuleType) -> pd.DataFrame:
    """Run the WS61 worker's deterministic search without the notebook wall-clock limit."""
    records = []
    index = regio._index()
    for mid, group in candidates.groupby("molecule_id", sort=False):
        slate = slates[mid]
        order = np.argsort(-np.asarray(slate["final_sc"]), kind="stable")[:6]
        seeds = [slate["smiles"][i] for i in order]
        records.extend(group.assign(is_regio_extra=False).to_dict("records"))
        seen = set(group.t1000_key)
        proposals = regio.search_query(seeds, seen, max_per_seed=24, max_total_per_query=24)
        extras = overlay._cell5_candidates((r["smiles"] for r in proposals), seen, "regio", 24, index)
        for i, extra in enumerate(extras, len(group)):
            smi = extra["smiles"]
            key, composition = pool.identity(smi)
            if not key or key != extra["v13_key"]:
                raise ValueError(f"WS57 and WS61 identities differ for {mid} at {i}")
            records.append(dict(molecule_id=mid, slate_idx=i, smiles=smi, t1000_key=key,
                                is_v11e2=False, is_his_extra=False, is_regio_extra=True,
                                in_db=False, his_rank=np.nan, his_score=np.nan,
                                heavy_composition=composition, ertl_score=pool.ertl_score(smi)))
    return pd.DataFrame.from_records(records)


def make_queries(overlay: ModuleType, frame: pd.DataFrame, slates: dict,
                 candidates: pd.DataFrame) -> list[Query]:
    """Calibrate on every scan first. Keep the WS57 anchor set independent of both tails."""
    parsed = overlay.parse_v18_spectra(frame)
    groups = candidates.groupby("molecule_id", sort=False)
    if list(groups.indices) != list(slates) or not set(slates) <= parsed.keys():
        raise ValueError("WS56 candidate or scan roster mismatch")
    queries = []
    for mid, group in groups:
        s = slates[mid]
        n, size = len(s["smiles"]), len(group)
        idx = np.arange(size)
        db = np.asarray(s["in_db"], bool)
        hi = group.is_his_extra.to_numpy(bool)
        reg = group.is_regio_extra.to_numpy(bool)
        names = group.smiles.tolist()
        if (s["mol_id"] != mid or names[:n] != list(s["smiles"])
                or not np.array_equal(group.slate_idx, idx)
                or not np.array_equal(group.is_v11e2, idx < n)
                or not np.array_equal(hi, (idx >= n) & (idx < n + hi.sum()))
                or not np.array_equal(reg, idx >= n + hi.sum())
                or not np.array_equal(group.in_db, np.r_[db, hi[n:]])):
            raise ValueError(f"WS56 candidate alignment error for {mid}")
        active = overlay.select_active_slate(s["final_sc"], db)
        anchors = np.zeros(size, bool)
        anchors[active[db[active]]] = True
        sources = list(s["sources"]) + [{"regio" if b else "his"} for b in reg[n:]]
        q = dict(parsed[mid], mid=mid, n_v11e2=n, smis=names, in_db=anchors, active=idx,
                 his_db=group.in_db.to_numpy(bool), is_regio_extra=reg, sources=sources,
                 base_scores=np.pad(s["final_sc"], (0, size - n)))
        if "his_rank" in group:
            q["his_tail"] = hi & group.his_rank.between(25, 64).to_numpy(bool)
        queries.append(q)
    return queries


def iso_masks(q: Query, include_regio: bool) -> dict[str, np.ndarray]:
    original = np.arange(len(q["smis"])) < q["n_v11e2"]
    regio = np.asarray(q["is_regio_extra"], bool)
    masks = {"db": np.asarray(q["in_db"], bool) & original & ~regio,
             "all": original & ~regio, "his64": np.asarray(q["his_db"], bool) & ~regio}
    if "his_tail" in q:
        # WS61 scores HIS entrants alongside all incumbents, including novel rows.
        masks["allhis"] = (original | q["his_tail"]) & ~regio
    if include_regio:
        masks["all_plus_regio"] = original | regio
    return masks


def _iso_name(prefix: str, context: str) -> str:
    return prefix + "_" + ("allregio" if context == "all_plus_regio" else context)


def score_iso(runtime: ModuleType, queries: list[Query], paths: list[Path], device: Any,
              prefix: str, include_regio: bool) -> Scores:
    """Run joint set attention separately for each context. Never slice full-set logits."""
    models = runtime.load_ensemble(paths, device)
    scores: Scores = {}
    for q in queries:
        row = scores[q["mid"]] = {}
        for label, mask in iso_masks(q, include_regio).items():
            values = runtime.score_db_query(dict(q, in_db=mask), models, device)
            if values.shape != mask.shape or not np.isnan(values[~mask]).all():
                raise ValueError(f"Invalid {prefix}/{label} context for {q['mid']}")
            row[_iso_name(prefix, label)] = values
    return scores


def score_mist_models(ws57: ModuleType, overlay: ModuleType, mist: ModuleType,
                      queries: list[Query], paths: Paths, device: Any, timing: Any) -> Scores:
    scores = {q["mid"]: {} for q in queries}
    if "m15" in paths:
        with timing("m15"):
            variants = [q for _, iid, label in ws57.INSTRUMENTS
                        for q in ws57.mist_queries(queries, iid, label)]
            raw = overlay.score_mist(variants, paths["m15"], device)
            for (tag, _, _), offset in zip(ws57.INSTRUMENTS, range(0, len(raw), len(queries)), strict=True):
                for q, arr in zip(queries, raw[offset:offset + len(queries)], strict=True):
                    scores[q["mid"]][f"m15_{tag}"] = arr
    with timing("prepare_mist_xxl"):
        masks, batches = mist.prepare_queries(queries)
    for family, folds in paths.items():
        if family not in ("m19", "m20") and not family.startswith("v21m_"):
            continue
        with timing(family):
            models = mist.load_folds(folds, device)
            for tag, iid, _ in ws57.INSTRUMENTS:
                for scans, *_ in batches:
                    scans["inst_id"] = scans["scan_mask"].long() * iid
                result = mist.score_prepared((masks, batches), models)
                for q, row in zip(queries, result, strict=True):
                    scores[q["mid"]][f"{family}_{tag}"] = row["m19_ens"]
            del models
    return scores


def _runtime(name: str, *directories: Path) -> ModuleType:
    """Use the same runtime search order as WS57 and reject stale imports."""
    paths = [d / (name + ".py") for d in directories]
    expected = next((p for p in paths if p.is_file()), None)
    if expected is None:
        raise FileNotFoundError(f"Missing {name} in {directories}")
    _check_path(expected)
    sys.path[:0] = [str(d) for d in directories]
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != expected.resolve():
        raise ImportError(f"Expected {expected}, found {module.__file__}")
    return module


def _replay_hashes(args: argparse.Namespace, inputs: dict[str, Path]) -> dict[str, str]:
    done = args.run_dir / "working/done.json"
    _check_path(done)
    hashes = {name: sha256(path) for name, path in inputs.items()}
    if done.is_file():
        record = json.loads(done.read_text(encoding="utf-8"))
        for name, digest in hashes.items():
            expected = record["query_sha256"] if name == "test.parquet" else record["sha256"][name]
            if digest != expected:
                raise ValueError(f"WS56 done.json SHA-256 mismatch for {name}")
        hashes[done.name] = sha256(done)
    elif done.with_name("d9-check.json").exists():
        raise ValueError(f"WS56 replay incomplete, missing {done}")
    return hashes


def _read_spectra(path: Path) -> pd.DataFrame:
    _check_path(path)
    names = pq.read_schema(path).names
    if set(SPECTRA[:4]) - set(names) or set(names) - WS56_FIELDS or len(set(names)) != len(names):
        raise ValueError("Expected an unlabeled WS56 spectra parquet")
    return pd.read_parquet(path, columns=[name for name in SPECTRA if name in names])


def coverage_stats(outputs: dict[str, np.ndarray], queries: list[Query],
                   iso_prefixes: list[str], include_regio: bool) -> dict[str, dict[str, int]]:
    """Count unavoidable reader gaps separately from deliberately masked positions."""
    contexts = {}
    for q in queries:
        for name, mask in iso_masks(q, include_regio).items():
            contexts[name] = contexts.get(name, 0) + int(mask.sum())
    sizes = {_iso_name(p, name): n for p in iso_prefixes for name, n in contexts.items()}
    stats = {}
    for name, values in outputs.items():
        eligible = sizes.get(name, len(values))
        finite = int(np.isfinite(values).sum())
        if (eligible and not finite) or finite > eligible:
            raise ValueError(f"{name}: {finite} finite values for {eligible} eligible rows")
        stats[name] = dict(eligible=eligible, finite=finite, missing=eligible - finite,
                           masked=len(values) - eligible)
    return stats


def write_outputs(out: Path, frame: pd.DataFrame, receipt: dict[str, Any]) -> None:
    """Stage both files before publication. A hard link fails if the target now exists."""
    sidecar = out.with_suffix(".timing.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    data_tmp = out.with_name(out.name + ".partial")
    json_tmp = sidecar.with_name(sidecar.name + ".partial")
    created = []
    begin = time.perf_counter()
    try:
        with data_tmp.open("xb") as stream:
            created.append(data_tmp)
            frame.to_parquet(stream, index=False)
        receipt["sha256"][out.name] = sha256(data_tmp)
        if "seconds" in receipt:
            receipt["seconds"]["write"] = round(time.perf_counter() - begin, 4)
            receipt["total_seconds"] = round(receipt["total_seconds"] + receipt["seconds"]["write"], 4)
        with json_tmp.open("x", encoding="utf-8") as stream:
            created.append(json_tmp)
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if sidecar.exists() or sidecar.is_symlink():
            raise FileExistsError(sidecar)
        os.link(data_tmp, out)
        try:
            os.link(json_tmp, sidecar)
        except OSError:
            if out.exists() and out.samefile(data_tmp):
                out.unlink()
            raise
    finally:
        for temporary in created:
            temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> None:
    guard_paths(args)
    version = require_rdkit()
    start = time.perf_counter()
    paths, skipped = discover_v21(args)
    if not paths and not args.include_v18_v20:
        raise ValueError(f"No complete readers remain after skipping {skipped}")
    inputs = _inputs(args)
    frame = _read_spectra(inputs["test.parquet"])
    hashes = _replay_hashes(args, inputs)
    ws57 = load_ws57(args.ws57_dir, "score_replay_fullslate")
    pool = load_ws57(args.ws57_dir, "ws57_pool")
    pool.check_rdkit()
    assets = args.base / "runs/ws39_pkg/casmi26-v18-assets-v1-m3"
    staging = args.base / "code/astra_staging"
    overlay = _runtime("v18_supergraft_overlay", assets)
    sources = [sys.modules["ws62_common"], sys.modules["ws62_scoring_fm"], ws57, pool, overlay]
    if args.include_v18_v20:
        paths.update(ws57.model_paths(overlay, assets, args.base))
    fm_arches = tuple(a for a in args.fm_arches if any(
        f"v21fm_{v}_{SHORT[a]}" in paths for v in args.variants))
    if fm_arches or args.include_v18_v20:
        sources.append(load_ws57(args.ws57_dir, "ws57_fm"))
        paths.update(fm_inputs(args.base, assets, fm_arches, args.include_v18_v20))
    iso_prefixes = [name for name in paths if name.startswith(("xxl", "v21xxl_"))]
    for group in paths.values():
        for path in group:
            _check_path(path)
    weights = {name: [sha256(path) for path in group] for name, group in paths.items()}
    manifest = assets / overlay.V18_MANIFEST
    if manifest.is_file():
        _check_path(manifest)
        overlay.verify_v18_manifest(assets)
        hashes[manifest.name] = sha256(manifest)
    seconds = {"preflight": round(time.perf_counter() - start, 4)}

    import torch
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Use --device cuda:N for the full neural scorer")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    @contextmanager
    def timing(stage: str) -> Iterator[None]:
        print(f"[WS62] {stage} started", flush=True)
        begin = time.perf_counter()
        yield
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        seconds[stage] = round(time.perf_counter() - begin, 4)
        print(f"[WS62] {stage} finished in {seconds[stage]} s", flush=True)

    with timing("candidates"):
        with inputs["v11e2_slates.pkl"].open("rb") as stream:
            slates = pickle.load(stream)
        if not slates:
            raise ValueError("Empty WS56 capture")
        candidates = pool.build_candidates(slates, pool.read_pool(inputs["his_pool.parquet"]),
                                           args.his_extra_k)
        if args.include_regio:
            cell5 = load_overlay(args.ws61_dir)
            regio = _runtime("regio_local_search_v19", Path(cell5.__file__).parent,
                             staging / "ws58", SIBLINGS / "ws58_v21_0_engine", assets)
            sources.extend([cell5, regio])
            index = Path(regio.__file__).with_name("regio_t1000.json.zlib")
            if index.is_file():
                _check_path(index)
                hashes[index.name] = sha256(index)
            candidates = append_regio(candidates, slates, cell5, regio, pool)
        else:
            candidates["is_regio_extra"] = False
        queries = make_queries(overlay, frame, slates, candidates)

    outputs: dict[str, np.ndarray] = {}
    if fm_arches or args.include_v18_v20:
        with timing("fm"):
            result = score_fms(overlay, queries, assets, args.base, device,
                               paths, weights, args.include_v18_v20)
            ws57.add_scores(outputs, queries, result)
            del result
    if args.include_v18_v20 or "v21_mist" in args.families:
        mist = _runtime("v19_mist_xxl_runtime", assets, staging / "ws51")
        sources.append(mist)
        ws57.add_scores(outputs, queries, score_mist_models(ws57, overlay, mist, queries,
                                                          paths, device, timing))
    if iso_prefixes:
        iso = _runtime("v19_isocross_xxl_runtime", assets)
        sources.append(iso)
        for family in iso_prefixes:
            with timing(family):
                ws57.add_scores(outputs, queries, score_iso(iso, queries, paths[family], device,
                                                          family, args.include_regio))
    coverage = coverage_stats(outputs, queries, iso_prefixes, args.include_regio)
    source_paths = {Path(__file__), *(Path(module.__file__) for module in sources)}
    receipt = dict(sha256=hashes, checkpoint_sha256=weights, skipped_families=skipped,
                   checkpoint_paths={key: list(map(str, group)) for key, group in paths.items()},
                   source_sha256={str(p): sha256(p) for p in sorted(source_paths)},
                   seconds=seconds, total_seconds=round(time.perf_counter() - start, 4),
                   molecules=len(queries), rows=len(candidates), scans=len(frame),
                   his_extras=int(candidates.is_his_extra.sum()),
                   regio_extras=int(candidates.is_regio_extra.sum()),
                   coverage=coverage, rdkit=version, torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(device),
                   peak_memory_bytes=torch.cuda.max_memory_allocated(device),
                   **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    write_outputs(args.out_parquet, pd.concat([candidates, pd.DataFrame(outputs)], axis=1), receipt)
    print(f"[WS62] Wrote {args.out_parquet} and its timing receipt", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
