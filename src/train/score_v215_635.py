#!/usr/bin/env python3
"""Score the original v11e2 slates on CUDA. Run --eval-only separately on CPU.

Only evaluation reads labels and older score columns. Use --skip-missing to omit
incomplete reader/variant pairs. Each scored model still uses all five folds.
"""
from __future__ import annotations
import os

import argparse
import json
import pickle
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
ARCHES = {"r316": "r316", "npspec": "nps", "long11": "l11", "long10": "l10"}
VARIANTS = ("pure", "soup")
RUNS = {"A1": "run_A1_NP250", "B0aB1a": "run_B0a_B1a", "B0bB1b": "run_B0b_B1b"}
COUNTS = {"A1": 152, "B0aB1a": 301, "B0bB1b": 182}
OUTPUT = "v215_neural_scores.parquet"
META = {"molecule_id", "slate_idx", "smiles", "t1000_key", "heavy_composition",
        "is_v11e2", "is_his_extra", "is_regio_extra", "in_db", "his_rank", "his_score", "ertl_score"}
FM_CHANNELS = ("s2p", "p2s_tims", "p2s_qtof")
ISO_CHANNELS = ("db", "all")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--device", default="cuda:0", help="GPU for scoring, ignored by --eval-only")
    ap.add_argument("--skip-missing", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--truth-csv", type=Path, help="CPU evaluation only")
    ap.add_argument("--out-json", type=Path, help="Optional new CPU report path")
    for ws in (57, 62, 63):
        ap.add_argument(f"--ws{ws}-dir", type=Path)
    args = ap.parse_args(argv)
    if not args.eval_only and (args.truth_csv or args.out_json):
        ap.error("--truth-csv and --out-json require --eval-only")
    if not args.eval_only and not re.fullmatch(r"cuda:\d+", args.device):
        ap.error("Use --device cuda:N for GPU scoring")
    if args.out_json and args.out_json.suffix.lower() != ".json":
        ap.error("--out-json requires a .json path")
    replay = args.base / "runs/v11e2_real_replay"
    args.runs = {k: replay / d for k, d in RUNS.items()}
    staging = args.base / "code/astra_staging"
    for key, default, sibling in (
            ("ws57_dir", replay / "ws57", "ws57_fullslate_supergraft_lab"),
            ("ws62_dir", staging / "ws62", "ws62_v21_635_eval"),
            ("ws63_dir", staging / "ws63", "ws63_cell5_speed_and_model6")):
        local = Path(__file__).resolve().parent.parent / sibling
        if getattr(args, key) is None:
            setattr(args, key, local if not default.exists() and local.is_dir() else default)
    return args


def checkpoint_paths(base):
    runs, paths = Path(base) / "runs", {}
    for variant in VARIANTS:
        subdir = "soup_0.5" if variant == "soup" else ""
        for arch, short in ARCHES.items():
            folder = runs / "ws64_v215_sparse_deep" / arch / subdir
            paths[f"v215fm_{variant}_{short}"] = [
                folder / f"v215_sparse_{arch}_fold{i}_best_fp16.pt" for i in range(5)]
        folder = runs / "ws64_v215_isocross_sparse" / subdir
        paths[f"v215xxl_{variant}"] = [
            folder / f"v19_isocross_xxl_fold{i}_best_q8.pt" for i in range(5)]
    return paths


def spectrum_path(args, tag):
    """Use the exact WS56 scan files. The two merged cohorts live beside their runs."""
    if tag == "A1":
        return args.base / "data/clean_holdout_v2/cohorts/A1_NP250_tf012/test.parquet"
    cohort = {"B0aB1a": "B0a_B1a_tf012", "B0bB1b": "B0b_B1b_tf34"}[tag]
    return args.base / "runs/v11e2_real_replay/cohorts" / cohort / "test.parquet"


def discover_v215(args):
    paths, skipped = {}, []
    for name, folds in checkpoint_paths(args.base).items():
        missing = [p for p in folds if not p.is_file()]
        if missing and not args.skip_missing:
            raise FileNotFoundError(f"{name} needs all five folds. Missing {missing}")
        if missing:
            skipped.append(name)
        else:
            paths[name] = folds
    return paths, skipped


def output_columns(prefixes=None):
    available = checkpoint_paths(BASE)
    selected = tuple(available if prefixes is None else prefixes)
    if not selected or len(set(selected)) != len(selected) or set(selected) - available.keys():
        raise ValueError(f"Expected distinct WS64 readers, got {selected}")
    return tuple(f"{name}_{channel}" for name in selected
                 for channel in (FM_CHANNELS if name.startswith("v215fm_") else ISO_CHANNELS))


def validate_scores(frame, prefixes):
    fields = output_columns(prefixes)
    expected = META.union(fields)
    if frame.empty or not frame.columns.is_unique or set(frame) != expected:
        raise ValueError(f"Empty or incorrect V21.5 score columns: {expected.symmetric_difference(frame)}")
    if (not frame.is_v11e2.all() or frame.is_his_extra.any() or frame.is_regio_extra.any()
            or frame.duplicated(["molecule_id", "slate_idx"]).any()
            or frame.duplicated(["molecule_id", "t1000_key"]).any()):
        raise ValueError("Expected unique v11e2 incumbents")
    for name in fields:
        scores = frame[name].to_numpy(float)
        eligible = frame.in_db.to_numpy(bool) if name.endswith("_db") else np.ones(len(scores), bool)
        if (np.isinf(scores).any() or np.isfinite(scores[~eligible]).any()
                or (eligible.any() and not np.isfinite(scores).any())):
            raise ValueError(f"Invalid scores or mask for {name}")


def _score_fms(ref, overlay, queries, assets, base, device, paths, inputs, weights):
    """WS62 checks the old basename and soup parent before validating each fold.

    Local temporary aliases let that reader check every tensor, base SHA-256,
    rank, fold and variant unchanged. Receipts use only the real WS64 paths.
    """
    import torch

    with tempfile.TemporaryDirectory(prefix="ws64_fm_") as temp:
        adapted = dict(inputs)
        for name, folds in paths.items():
            if not name.startswith("v215fm_"):
                continue
            alias = name.replace("v215fm_", "v21fm_", 1)
            directory = Path(temp) / name / folds[0].parent.name
            directory.mkdir(parents=True)
            adapted[alias] = []
            for path in folds:
                meta = torch.load(path, map_location="meta", weights_only=True, mmap=True)["meta"]
                if meta.get("run") != "ws64_v215_sparse_deep":
                    raise ValueError(f"Wrong WS64 export provenance in {path}")
                link = directory / path.name.replace("v215_sparse_", "v21_instdrop_", 1)
                link.symlink_to(path.resolve(strict=True))
                adapted[alias].append(link)
        scores = ref.score_fms(overlay, queries, assets, base, device, adapted, weights, False)
    return {mid: {k.replace("v21fm_", "v215fm_", 1): v for k, v in row.items()}
            for mid, row in scores.items()}


def _check_iso(folds, prefix, hashes):
    """WS59 exports share these basenames, so require the WS64 augmentation receipt."""
    for i, path in enumerate(folds):
        receipt = path.with_name(f"v21_isocross_xxl_fold{i}_receipt.json")
        record = json.loads(receipt.read_bytes())
        soup = prefix.endswith("_soup")
        if (record["files"]["q8"]["sha256"] != hashes[i] or record["fold"] != i
                or not {"sparse_peak_prob", "sparse_k_min", "sparse_k_max", "int_jitter"} <= record.keys()
                or record["kind"] != ("soup" if soup else "polish")
                or (soup and record["soup_alpha"] != .5)):
            raise ValueError(f"Wrong IsoCross fold, variant or SHA-256 in {receipt}")


def _score_iso(ref, runtime, queries, folds, device, prefix):
    """WS62 DB and full-slate attention require two independent passes."""
    models = runtime.load_ensemble(folds, device)
    out = {}
    for q in queries:
        masks = ref.iso_masks(q, False)
        row = out[q["mid"]] = {}
        for context in ISO_CHANNELS:
            mask = masks[context]
            scores = runtime.score_db_query(dict(q, in_db=mask), models, device)
            if scores.shape != mask.shape or not np.isnan(scores[~mask]).all():
                raise ValueError(f"Invalid {prefix}/{context} mask for {q['mid']}")
            row[f"{prefix}_{context}"] = scores
    return out


def candidate_metadata(ref, pool, files, slates, hashes):
    """Reuse only verified WS62 identity columns, avoiding a second T1000 enumeration."""
    cache = files["v11e2_slates.pkl"].with_name("v21_neural_scores.parquet")
    receipt = cache.with_suffix(".timing.json")
    if not cache.exists() or not receipt.exists():
        frame = pool.build_candidates(slates, pool.read_pool(files["his_pool.parquet"]), 0)
        return frame.assign(is_regio_extra=False)
    for path in (cache, receipt):
        ref._check_path(path)
    record = json.loads(receipt.read_bytes())
    prior = record["sha256"]
    if (record["rdkit"] != ref.require_rdkit() or prior[cache.name] != ref.sha256(cache)
            or any(prior[name] != hashes[name] for name in files)):
        raise ValueError(f"WS62 metadata provenance mismatch in {cache}")
    hashes.update({cache.name: prior[cache.name], receipt.name: ref.sha256(receipt)})
    frame = pd.read_parquet(cache, columns=sorted(META))
    # make_queries checks exact WS56 SMILES, DB membership, order and indices.
    return frame.loc[frame.is_v11e2].reset_index(drop=True)


def score(args):
    import score_v21_fullslate as ref

    start = time.monotonic()
    jobs = {}
    for tag, run in args.runs.items():
        job = argparse.Namespace(base=args.base, run_dir=run, test_parquet=spectrum_path(args, tag),
                                 out_parquet=run / "working" / OUTPUT,
                                 ws57_dir=args.ws57_dir, ws61_dir=args.ws63_dir)
        ref.guard_paths(job)
        jobs[tag] = job
    paths, skipped = discover_v215(args)
    if not paths:
        raise ValueError("No complete V21.5 readers")
    if skipped:
        print("Skipped incomplete readers:", ", ".join(skipped), flush=True)
    rdkit = ref.require_rdkit()
    ws57 = ref.load_ws57(args.ws57_dir, "score_replay_fullslate")
    pool = ref.load_ws57(args.ws57_dir, "ws57_pool")
    assets = args.base / "runs/ws39_pkg/casmi26-v18-assets-v1-m3"
    overlay = ref._runtime("v18_supergraft_overlay", assets)
    if (assets / overlay.V18_MANIFEST).is_file():
        overlay.verify_v18_manifest(assets)
    arches = tuple(a for a, short in ARCHES.items()
                   if any(f"v215fm_{v}_{short}" in paths for v in VARIANTS))
    sources = [ref, ws57, pool, overlay, sys.modules["ws62_common"]]
    if arches:
        sources.extend([ref.load_ws57(args.ws57_dir, "ws57_fm"), sys.modules["ws62_scoring_fm"]])
    iso = [p for p in paths if p.startswith("v215xxl_")]
    if iso:
        runtime = ref._runtime("v19_isocross_xxl_runtime", assets)
        sources.append(runtime)
    inputs = ref.fm_inputs(args.base, assets, arches, False)
    all_files = {**paths, **inputs}
    for folds in all_files.values():
        for path in folds:
            ref._check_path(path)
    weights = {name: [ref.sha256(p) for p in group] for name, group in all_files.items()}
    for name in iso:
        _check_iso(paths[name], name, weights[name])
    # Calibrate on each run's scans separately. Pool queries only after calibration
    # so we can load and merge each five-fold reader once across all three runs.
    chunks, queries, roster = [], [], set()
    for tag, job in jobs.items():
        files = ref._inputs(job)
        hashes = ref._replay_hashes(job, files)
        frame = ref._read_spectra(files["test.parquet"])
        with files["v11e2_slates.pkl"].open("rb") as stream:
            slates = pickle.load(stream)
        ids = set(frame.molecule_id)
        if len(ids) != COUNTS[tag] or not slates or not slates.keys() <= ids or ids & roster:
            raise ValueError(f"Wrong or overlapping {tag} capture or spectrum roster")
        roster.update(ids)
        candidates = candidate_metadata(ref, pool, files, slates, hashes)
        group = ref.make_queries(overlay, frame, slates, candidates)
        queries.extend(group)
        chunks.append((job, candidates, group, hashes, len(frame)))
        print(f"{tag}: {len(group)} captured, {len(ids) - len(group)} passthrough", flush=True)

    import torch
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    outputs = {}
    if arches:
        result = _score_fms(ref, overlay, queries, assets, args.base, device, paths, inputs, weights)
        ws57.add_scores(outputs, queries, result)
        del result
    for name in iso:
        print(f"Scoring {name}", flush=True)
        ws57.add_scores(outputs, queries, _score_iso(ref, runtime, queries, paths[name], device, name))
    source_hashes = {str(p): ref.sha256(p) for p in [Path(__file__), *(Path(s.__file__) for s in sources)]}
    staged, offset = [], 0
    for job, candidates, group, hashes, scans in chunks:
        end = offset + len(candidates)
        values = {k: v[offset:end] for k, v in outputs.items()}
        coverage = ref.coverage_stats(values, group, iso, False)
        result = pd.concat([candidates.reset_index(drop=True), pd.DataFrame(values)], axis=1)
        validate_scores(result, paths)
        receipt = dict(sha256=hashes, checkpoint_sha256=weights, skipped_families=skipped,
                       checkpoint_paths={k: list(map(str, v)) for k, v in all_files.items()},
                       source_sha256=source_hashes, readers=list(paths), coverage=coverage,
                       rows=len(result), molecules=len(group), scans=scans, rdkit=rdkit,
                       torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
                       peak_memory_bytes=torch.cuda.max_memory_allocated(device),
                       all_runs_seconds=round(time.monotonic() - start, 3))
        staged.append((job.out_parquet, result, receipt))
        offset = end
    for path, result, receipt in staged:
        ref.write_outputs(path, result, receipt)
        print(f"Wrote {path} and timing receipt", flush=True)


def _attach_scores(args, rows, audit, engine):
    """Check hashes, candidate order and DB masks before attaching any new reader."""
    from ws62_common import require_rdkit, sha256
    from ws62_data import POOL, SLATES, _ordered

    weights = None
    for tag, run in args.runs.items():
        prior = audit["runs"][tag]
        if prior["n"] != COUNTS[tag]:
            raise ValueError(f"Expected {COUNTS[tag]} pristine rows in {tag}")
        path = run / "working" / OUTPUT
        receipt = path.with_suffix(".timing.json")
        info = json.loads(receipt.read_bytes())
        expected = info["sha256"]
        if (expected[OUTPUT] != sha256(path) or info["rdkit"] != require_rdkit()
                or any(expected[k] != prior["sha256"][k] for k in (SLATES, POOL))
                or (prior["query_sha256"] and expected["test.parquet"] != prior["query_sha256"])):
            raise ValueError(f"V21.5 replay or score SHA-256 mismatch in {tag}")
        if weights is not None and weights != info["checkpoint_sha256"]:
            raise ValueError(f"Different V21.5 weights across cohorts at {tag}")
        weights = info["checkpoint_sha256"]
        prefixes = info["readers"]
        if any(len(weights[p]) != 5 for p in prefixes):
            raise ValueError(f"Incomplete V21.5 fold hashes in {tag}")
        df = _ordered(pd.read_parquet(path), legacy=False)
        validate_scores(df, prefixes)
        fields = output_columns(prefixes)
        groups = df.groupby("molecule_id", sort=False).indices
        captured = {r["molecule_id"]: r for r in rows if r["run"] == tag and r["slate"] is not None}
        if groups.keys() != captured.keys() or len(df) != info["rows"] or len(groups) != info["molecules"]:
            raise ValueError(f"Wrong V21.5 roster or size in {tag}")
        for mid, row in captured.items():
            p = groups[mid]
            block, s = df.iloc[p[0]:p[-1]+1], row["slate"]
            n = len(s["smiles"])
            if (list(s["smiles"]) != block.smiles.tolist()
                    or not np.array_equal(block.in_db, s["in_db"])
                    or not np.array_equal(block.t1000_key, row["keys"][:n])
                    or not np.array_equal(block.ertl_score, row["ertl_score"][:n])
                    or set(fields).intersection(row["cols"])):
                raise ValueError(f"V21.5 identity, order or column collision for {mid}")
            active = engine.replay.select_active_slate(s["final_sc"], s["in_db"])
            allowed = np.zeros(n, bool)
            allowed[active] = np.asarray(s["in_db"])[active]
            for name in fields:
                values = block[name].to_numpy(float)
                if name.endswith("_db") and np.isfinite(values[~allowed]).any():
                    raise ValueError(f"Wrong {name} DB anchors for {mid}")
                row["cols"][name] = values
        prior["sha256"].update({OUTPUT: expected[OUTPUT], receipt.name: sha256(receipt)})
    audit["v215_checkpoint_sha256"] = weights


ISO = "isocross_xxl"
SLOTS = (*ARCHES.values(), ISO)
VERSIONS = ("V18/V20", "V21-pure", "V21-soup", "V21.5-pure", "V21.5-soup")
FM_WEIGHTS = {"r316": .27, "nps": .25, "l11": .25, "l10": .23, "t7": 0.}
# Fixed settings from v21_635_sniper_sweep.py. Never select against the replay labels.
SNIPERS = {
    "4FM": dict(iso_weight=0., w_graft_c2=1.20, w_graft_c2_hi=None, w_graft_c3=2.),
    "4FM+IsoDB": dict(iso_weight=.15, w_graft_c2=.15, w_graft_c2_hi=1.20, w_graft_c3=1.80),
}


def _channels(slot, version):
    from ws62_fusion import PARENTS, columns_for

    if version.startswith("V21.5-"):
        variant = version.removeprefix("V21.5-")
        prefix = f"v215xxl_{variant}" if slot == ISO else f"v215fm_{variant}_{slot}"
        return output_columns([prefix])
    names = columns_for(slot, PARENTS[slot] if version == "V18/V20" else version)
    return names[:2] if slot == ISO else names


def _standalone(row, fields):
    from ws62_fusion import incumbent_rr

    s = row["slate"]
    n = len(s["smiles"])
    values = np.mean([row["cols"][f][:n] for f in fields], axis=0)
    if fields[0].endswith("_db"):
        values = np.where(s["in_db"], values, np.nan)  # Sim-C3 removes DB credit.
    order = np.argsort(-np.where(np.isfinite(values), values, -np.inf), kind="stable")
    return incumbent_rr(row, order[None, :])[0]


def _sniper(engine, row, channels, *, iso_weight, **graft):
    from ws62_fusion import FM_NAMES, _capture, incumbent_rr

    s, cols = row["slate"], row["cols"]
    n = len(s["smiles"])
    fm = {}
    for slot in ARCHES.values():
        s2p, tims, qtof = channels[slot]
        fm[FM_NAMES[slot]] = (.5 * (cols[tims][:n] + cols[qtof][:n]), cols[s2p][:n])
    iso = cols[channels[ISO][0]][:n] if iso_weight else None
    ov = engine.overlay
    blend = ov.combine_v18_scores(
        s["in_db"], list(s["sources"]), fm, None, iso, incumbent_n=n,
        w_fm=1. - iso_weight, w_m15=0., w_xxl_db=iso_weight, w_xxl_nov=0.,
        fm_weights={FM_NAMES[k]: v for k, v in FM_WEIGHTS.items()}, fm_dir_weights=(.5, .5))
    original = _capture(row)
    updated = ov.update_v18_probabilities(
        original, np.arange(n), blend["raw"], w_graft=graft["w_graft_c3"], **graft,
        gate_gamma=0., preserve_head_var=True, enable_rrf_expand=False, z_fm=blend["z_fm"],
        scored=blend.get("scored"))
    if ov._v19_measure_p2(original, updated) != [0., 0., 0.]:
        raise ValueError(f"Novel P2 drift for {row['molecule_id']}")
    order = engine.replay.order(s, updated["final_sc"], updated["ch_sc"])
    return incumbent_rr(row, order[None, :])[0]


def compare(engine, rows, *, skip_missing=False):
    """Keep every passthrough and retrieval miss. Sim-C3 is a label-assisted diagnostic."""
    from ws62_fusion import incumbent_rr, simulate_c3

    simulated = [s for r in rows if (s := simulate_c3(r)) is not None]
    panel = rows + simulated
    real = np.arange(len(panel)) < len(rows)
    masks = {"ALL635": real, **{k: real & [r["run"] == k for r in panel] for k in RUNS},
             "HNE0": real & [not r["has_non_env_lib"] for r in panel],
             "C3_NOVEL": real & [r["true_cls"] == "C3_NOVEL" for r in panel], "Sim-C3": ~real}
    baseline = np.array([r["baseline"] for r in panel], float)
    for i, row in enumerate(simulated, len(rows)):
        s = row["slate"]
        order = engine.replay.order(s, s["final_sc"], s["ch_sc"])
        baseline[i] = incumbent_rr(row, order[None, :])[0]
    table, skipped = {}, []
    counts = {k: int(mask.sum()) for k, mask in masks.items()}
    print("MRR@25".ljust(48), *(f"{key:>10}" for key in masks))
    print("n".ljust(48), *(f"{n:10d}" for n in counts.values()))

    def record(label, scorer=None):
        scores = baseline.copy()
        if scorer:
            for i, row in enumerate(panel):
                if row["slate"] is not None:
                    scores[i] = scorer(row)
        mrr = {k: float(scores[m].mean()) if counts[k] else None for k, m in masks.items()}
        change = scores - baseline
        delta = {k: float(change[m].mean()) if counts[k] else None for k, m in masks.items()}
        table[label] = dict(mrr25=mrr, delta_vs_v11e2=delta,
                            wins=int((change[real] > 0).sum()), losses=int((change[real] < 0).sum()))
        print(label.ljust(48), *(f"{v:10.6f}" if v is not None else "         -" for v in mrr.values()),
              flush=True)

    record("v11e2")
    available = set.intersection(*(set(r["cols"]) for r in rows if r["slate"] is not None))
    readers = {}
    for slot in SLOTS:
        for version in VERSIONS:
            fields = _channels(slot, version)
            missing = set(fields) - available
            if missing:
                if not skip_missing or len(missing) != len(fields):
                    raise ValueError(f"Missing {slot} {version} channels: {sorted(missing)}")
                skipped.append(f"{slot}:{version}")
                continue
            readers[slot, version] = fields
            tags = ISO_CHANNELS if slot == ISO else FM_CHANNELS
            channels = {key: (field,) for key, field in zip(tags, fields, strict=True)}
            if slot != ISO:
                channels["p2s_tta"] = fields[1:]
            for name, names in channels.items():
                record(f"{slot}:{version}:{name}", lambda row: _standalone(row, names))

    for name, params in SNIPERS.items():
        slots = SLOTS if params["iso_weight"] else SLOTS[:-1]
        cases = {v: dict.fromkeys(slots, v) for v in VERSIONS}
        # Single-slot substitutions also evaluate partial WS64 runs without
        # labeling an incomplete or mixed ensemble as a full V21.5 upgrade.
        for variant in VARIANTS:
            for slot in slots:
                cases[f"V21-{variant}+{slot}=V21.5-{variant}"] = {
                    **dict.fromkeys(slots, f"V21-{variant}"), slot: f"V21.5-{variant}"}
        for label, versions in cases.items():
            if any(pair not in readers for pair in versions.items()):
                skipped.append(f"{name}:{label}")
                continue
            channels = {slot: readers[slot, v] for slot, v in versions.items()}
            record(f"{name}:{label}", lambda row: _sniper(engine, row, channels, **params))
    if skipped:
        print("Skipped:", ", ".join(skipped))
    return dict(counts=counts, fm_weights=FM_WEIGHTS, snipers=SNIPERS, table=table, skipped=skipped,
                sim_c3="Generator-supported hits with truth DB membership and C2 credit removed. "
                       "The Sim-C3 delta uses the corresponding masked v11e2 baseline.")


def evaluate(args):
    from ws62_data import load_runs
    from ws62_fusion import Engine

    if args.out_json and (args.out_json.exists() or args.out_json.is_symlink()):
        raise FileExistsError(args.out_json)
    truth = args.truth_csv or args.base / "data/clean_holdout_v2/truth_all.csv"
    engine = Engine(args.ws57_dir, args.ws63_dir)
    rows, audit = load_runs(args.runs, truth, args.ws57_dir)
    _attach_scores(args, rows, audit, engine)
    report = compare(engine, rows, skip_missing=args.skip_missing)
    if args.out_json:
        content = json.dumps(dict(inputs=audit, **report), indent=2, allow_nan=False)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("x", encoding="utf-8") as stream:
            stream.write(content + "\n")


def configure_runtime(args):
    # WS62 pins its replay chemistry independently of the trainer's RDKit.
    sys.dont_write_bytecode = True
    paths = (args.ws62_dir, args.base / "codex16/runner/deps",
             args.base / "runs/v11e2_real_replay/ws56")
    sys.path[:0] = [str(p.resolve()) for p in paths if p.is_dir()]
    import ws62_common
    if Path(ws62_common.__file__).resolve() != (args.ws62_dir / "ws62_common.py").resolve():
        raise ImportError(f"Unexpected WS62 import from {ws62_common.__file__}")
    ws62_common.require_rdkit()


def main(argv=None):
    args = parse_args(argv)
    configure_runtime(args)
    if args.eval_only:
        evaluate(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
