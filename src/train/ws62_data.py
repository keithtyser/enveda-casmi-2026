"""Read trusted WS56 captures, check both score tables, then attach evaluation labels."""
from __future__ import annotations

import csv
import json
import pickle
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from ws62_common import WS57, load_ws57, require_rdkit, sha256

KEY = ("molecule_id", "slate_idx", "smiles")
FLAGS = ("is_v11e2", "is_his_extra", "is_regio_extra", "in_db")
META = {*KEY, *FLAGS, "t1000_key", "heavy_composition", "his_rank", "his_score", "ertl_score"}
SLATES = "v11e2_slates.pkl"
PRISTINE = "submission.v11e2_pristine.csv"
POOL = "his_pool.parquet"
OLD = "fullslate_neural_scores.parquet"
NEW = "v21_neural_scores.parquet"
COHORTS = {"A1": {"A1"}, "B0aB1a": {"B0a", "B1a", "B0aB1a"},
           "B0bB1b": {"B0b", "B1b", "B0bB1b"}}
Record = dict[str, Any]


def _ordered(frame: pd.DataFrame, *, legacy: bool) -> pd.DataFrame:
    if legacy and "is_regio_extra" not in frame:
        frame = frame.assign(is_regio_extra=False)
    missing = {*KEY, *FLAGS}.difference(frame.columns)
    if frame.empty or missing or not frame.columns.is_unique:
        raise ValueError(f"Empty or malformed score table, missing {sorted(missing)}")
    if (frame[list(KEY) + list(FLAGS)].isna().any().any()
            or not pd.api.types.is_integer_dtype(frame.slate_idx)
            or not all(pd.api.types.is_bool_dtype(frame[f]) for f in FLAGS)
            or any(not isinstance(s, str) or not s.strip() for k in ("molecule_id", "smiles")
                   for s in frame[k])):
        raise ValueError("Invalid score keys or provenance types")
    out = frame.sort_values(list(KEY[:2]), ignore_index=True)
    if not np.array_equal(out.slate_idx, out.groupby("molecule_id", sort=False).cumcount()):
        raise ValueError("Duplicate or non-contiguous slate_idx")
    if (out.duplicated(["molecule_id", "smiles"]).any()
            or (legacy and out.is_regio_extra.any())
            or not (out[list(FLAGS[:3])].sum(axis=1) == 1).all()
            or (out.is_regio_extra & out.in_db).any() or (out.is_his_extra & ~out.in_db).any()):
        raise ValueError("Duplicate candidates or invalid score provenance")
    return out


def merge_scores(v21: pd.DataFrame, baseline: pd.DataFrame | None = None) -> pd.DataFrame:
    """Align by exact keys. WS62 owns re-scored columns, including the regio context."""
    new = _ordered(v21, legacy=False)
    new.attrs = {"ws57_only_unscored_regio": {}, "rescored_differences": {}}
    if baseline is None:
        return new
    prior = _ordered(baseline, legacy=True)
    shared = ~new.is_regio_extra.to_numpy(bool)
    current = new.loc[shared].reset_index(drop=True)
    if not np.array_equal(current[list(KEY)].to_numpy(), prior[list(KEY)].to_numpy()):
        raise ValueError("WS57/WS62 key mismatch on (molecule_id, slate_idx, smiles)")
    for field in prior.columns.intersection(current.columns):
        a, b = prior[field], current[field]
        if not np.array_equal(a.isna(), b.isna()):
            raise ValueError(f"WS57/WS62 missing-value mismatch for {field}")
        mismatch = int(a.ne(b).where(a.notna(), False).sum())
        if mismatch:
            if field in META:
                raise ValueError(f"WS57/WS62 candidate metadata mismatch for {field}")
            new.attrs["rescored_differences"][field] = mismatch

    for field in prior.columns.difference(new.columns):
        if shared.all():
            new[field] = prior[field].to_numpy()
        elif field not in META:
            # An old-only reader never saw a regio row. Make the absent context
            # explicit and let the audit reject it if the selected model needs it.
            values = np.full(len(new), np.nan)
            values[shared] = prior[field].to_numpy(float)
            new[field] = values
            new.attrs["ws57_only_unscored_regio"][field] = int((~shared).sum())
        else:
            raise ValueError(f"WS62 regio table lacks candidate metadata {field}")
    return new


def _read_truth(path: Path, roster: set[str], pool: ModuleType) -> tuple[dict[str, Record], int]:
    """The combined truth CSV also contains A2. Only parse labels for requested rows."""
    labels: dict[str, Record] = {}
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"molecule_id", "smiles", "subcohort", "true_cls", "has_non_env_lib"}
        names = reader.fieldnames or []
        if required.difference(names) or len(set(names)) != len(names):
            raise ValueError(f"Missing or duplicate truth columns: {sorted(required.difference(names))}")
        for row in reader:
            mid = row["molecule_id"]
            if not mid or not mid.strip() or mid in seen:
                raise ValueError(f"Empty or duplicate truth molecule_id {mid!r}")
            seen.add(mid)
            if mid not in roster:
                continue
            if any(not (row[k] or "").strip() for k in required):
                raise ValueError(f"Missing truth labels for {mid}")
            cls = re.fullmatch(r"C?([123])(?:_.*)?", row["true_cls"].strip().upper())
            lib = row["has_non_env_lib"].strip().lower()
            if not cls or lib not in {"0", "1", "true", "false"}:
                raise ValueError(f"Invalid truth stratum for {mid}")
            label = {"1": "C1_LIB", "2": "C2_DARK_T1", "3": "C3_NOVEL"}[cls[1]]
            answers = [pool.identity(s.strip()) for s in row["smiles"].split(",") if s.strip()]
            if not answers or not all(k and c for k, c in answers):
                raise ValueError(f"Invalid answer SMILES for {mid}")
            keys = frozenset(k for k, _ in answers)
            explicit = [(row.get(k) or "").strip().upper() for k in ("v13_key", "truth_v13")]
            if any(k and not re.fullmatch(r"[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?", k) for k in explicit):
                raise ValueError(f"Malformed truth key for {mid}")
            aliases = [k[:14] for k in explicit if k]
            labels[mid] = dict(molecule_id=mid, answer_keys=keys,
                               compositions=frozenset(c for _, c in answers),
                               v13_key=aliases[0] if aliases else min(keys),
                               v13_keys=keys.union(aliases), true_cls=label,
                               subcohort=row["subcohort"].strip(), has_non_env_lib=lib in {"1", "true"})
    if set(labels) != roster:
        raise ValueError(f"Missing truth for {sorted(roster - labels.keys())[:5]}")
    _group_truth(labels)
    return labels, len(seen) - len(labels)


def _group_truth(labels: dict[str, Record]) -> None:
    """Coalesce linked multi-answer and explicit keys for paired resampling."""
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in labels.values():
        for key in row["v13_keys"]:
            a, b = root(key), root(row["v13_key"])
            parent[max(a, b)] = min(a, b)
    for row in labels.values():
        row["truth"] = root(row["v13_key"])


def _artifacts(work: Path) -> Record:
    """Cross-check optional WS56, WS57 and WS62 receipts before opening the pickle."""
    files = [SLATES, PRISTINE, NEW]
    files.extend(f for f in (OLD, POOL, "submission.v4b_pre_v8.csv", "submission.his.csv")
                 if (work / f).is_file())
    hashes = {name: sha256(work / name) for name in files}
    done_path = work / "done.json"
    query, pool = None, hashes.get(POOL)
    if done_path.is_file():
        done = json.loads(done_path.read_bytes())
        query = done["query_sha256"]
        pool = done["sha256"].get(POOL, pool)
        for name in set(files) - {NEW, OLD}:
            if hashes[name] != done["sha256"].get(name):
                raise ValueError(f"WS56 SHA-256 mismatch for {name} in {work}")
    elif (work / "d9-check.json").exists():
        raise ValueError(f"WS56 replay incomplete, missing {done_path}")
    receipts, options = {}, {}
    for name in (NEW, OLD):
        receipt = (work / name).with_suffix(".timing.json")
        if name not in hashes or not receipt.is_file():
            continue
        data = json.loads(receipt.read_bytes())
        expected = data["sha256"]
        for key in {name, SLATES, POOL}.intersection(hashes):
            if hashes[key] != expected.get(key):
                raise ValueError(f"Score receipt SHA-256 mismatch for {key} in {work}")
        if ((query and query != expected.get("test.parquet")) or (pool and pool != expected.get(POOL))
                or data.get("rdkit") != require_rdkit()):
            raise ValueError(f"Query, pool or RDKit mismatch in {receipt}")
        query, pool = expected["test.parquet"], expected[POOL]
        receipts[name] = sha256(receipt)
        if name == NEW:
            options = {key: data[key] for key in ("his_extra_k", "include_regio", "include_v18_v20",
                       "skipped_families", "rows", "molecules", "his_extras", "regio_extras") if key in data}
    return dict(work=str(work), sha256=hashes, verified_receipts=receipts, query_sha256=query,
                scorer_options=options)


def _check_his(mid: str, smiles: list[str], rank: np.ndarray, score: np.ndarray,
               his: np.ndarray, pools: dict | None) -> None:
    selected = rank[his]
    if (not np.isfinite(selected).all() or (selected < 1).any()
            or (selected % 1).any() or (np.diff(selected) <= 0).any()):
        raise ValueError(f"Invalid HIS ranks for {mid}")
    if pools is None:
        return
    hs, hr, hv = pools[mid]
    pos = np.searchsorted(hr, selected)
    if ((pos >= len(hr)).any() or not np.array_equal(hr[pos], selected)
            or not np.array_equal(hs[pos], np.asarray(smiles)[his])
            or not np.array_equal(hv[pos], score[his], equal_nan=True)):
        raise ValueError(f"HIS extras differ from D9 ranks, names or scores for {mid}")


def _capture(row: Record, frame: pd.DataFrame, pool: ModuleType, replay: ModuleType,
             pools: dict | None, fields: list[str], trusted: bool) -> np.ndarray:
    """Check provenance and return the WS57 anchor mask for reader coverage checks."""
    mid, slate = row["molecule_id"], row["slate"]
    names, n = frame.smiles.tolist(), len(slate["smiles"])
    db = frame.in_db.to_numpy(bool)
    his, regio = frame.is_his_extra.to_numpy(bool), frame.is_regio_extra.to_numpy(bool)
    if (names[:n] != list(slate["smiles"]) or not np.array_equal(db[:n], slate["in_db"])
            or not np.array_equal(frame.is_v11e2, np.arange(len(names)) < n)
            or not np.array_equal(regio, np.arange(len(names)) >= n + his.sum())):
        raise ValueError(f"WS56 candidate order or provenance mismatch for {mid}")
    if trusted and {"t1000_key", "heavy_composition"} <= set(frame):
        keys, comps = frame.t1000_key.to_numpy(), frame.heavy_composition.to_numpy()
    else:
        keys, comps = map(np.asarray, zip(*(pool.identity(s) for s in names)))
        for field, values in (("t1000_key", keys), ("heavy_composition", comps)):
            if field in frame and not np.array_equal(frame[field], values):
                raise ValueError(f"Stale {field} for {mid}")
    if (not all(isinstance(k, str) and len(k) == 14 for k in keys)
            or len(set(keys)) != len(names) or not all(isinstance(c, str) and c for c in comps)):
        raise ValueError(f"Invalid or duplicate metric identity for {mid}")
    rank, score, ertl = (frame[k].to_numpy(float) for k in ("his_rank", "his_score", "ertl_score"))
    _check_his(mid, names, rank, score, his, pools)
    if not np.array_equal(ertl[:n], slate["ertl_scores"]) or not np.isfinite(ertl).all():
        raise ValueError(f"Invalid Ertl scores for {mid}")
    hits = np.array([_hit(row, k, c) for k, c in zip(keys, comps)])
    row.update(smiles=names, keys=keys, hits=hits, in_db=db, is_his_extra=his,
               is_regio_extra=regio, his_rank=rank, his_score=score, ertl_score=ertl,
               cols={k: frame[k].to_numpy(float) for k in fields})
    active = replay.select_active_slate(slate["final_sc"], db[:n])
    anchors = np.zeros(len(db), bool)
    anchors[active] = db[active]
    return anchors


def _hit(row: Record, key: str | None, composition: str | None) -> bool:
    return key in row["answer_keys"] and composition in row["compositions"]


def _coverage(df: pd.DataFrame, fields: list[str], anchors: np.ndarray) -> dict[str, Record]:
    incumbent = df.is_v11e2.to_numpy(bool)
    regio = df.is_regio_extra.to_numpy(bool)
    masks = dict(db=anchors, all=incumbent, his64=df.in_db.to_numpy(bool),
                 allregio=incumbent | regio,
                 allhis=incumbent | (df.is_his_extra & df.his_rank.between(25, 64)).to_numpy(bool))
    coverage = {}
    for name in fields:
        values = df[name].to_numpy(float)
        eligible = np.ones(len(df), bool)
        if name.startswith(("xxl", "v21xxl_")):
            eligible = masks[name.rsplit("_", 1)[-1]].copy()
        if name in df.attrs["ws57_only_unscored_regio"]:
            eligible &= ~regio
        finite = np.isfinite(values)
        if np.isinf(values).any() or (finite & ~eligible).any() or (eligible.any() and not finite.any()):
            raise ValueError(f"Invalid scores or wrong reader context for {name}")
        coverage[name] = dict(eligible=int(eligible.sum()), finite=int(finite.sum()),
                              missing=int((eligible & ~finite).sum()))
    return coverage


def load_runs(runs: dict[str, Path], truth_csv: Path, ws57_dir: Path = WS57
              ) -> tuple[list[Record], Record]:
    """Preserve every pristine row, including uncaptured, byte-verified passthroughs."""
    require_rdkit()
    if not runs:
        raise ValueError("Expected at least one replay")
    replay, pool = (load_ws57(ws57_dir, mod) for mod in ("ws57_replay", "ws57_pool"))
    checked, roster, audits = {}, set(), {}
    for run, directory in runs.items():
        work = directory / "working" if (directory / "working").is_dir() else directory
        audit = audits[run] = _artifacts(work)
        with (work / SLATES).open("rb") as stream:
            slates = pickle.load(stream)
        pristine = replay.verify_pristine(slates, work / PRISTINE)
        overlap = roster.intersection(pristine)
        if overlap:
            raise ValueError(f"Duplicate molecule_id across runs: {sorted(overlap)[:5]}")
        roster.update(pristine)
        checked[run] = (work, slates, pristine)
        audit.update(n=len(pristine), n_captured=len(slates), n_passthrough=len(pristine)-len(slates),
                     byte_identical=True)
    labels, unused = _read_truth(truth_csv, roster, pool)
    records = []
    for run, (work, slates, pristine) in checked.items():
        audit = audits[run]
        old = pd.read_parquet(work / OLD) if OLD in audit["sha256"] else None
        df = merge_scores(pd.read_parquet(work / NEW), old)
        fields = [c for c in df if c not in META]
        if not fields or not {"his_rank", "his_score", "ertl_score"} <= set(df):
            raise ValueError(f"Missing reader scores or WS57 candidate metadata in {run}")
        pools = pool.ranked_pools(pool.read_pool(work / POOL)) if POOL in audit["sha256"] else None
        groups = df.groupby("molecule_id", sort=False).indices
        if set(groups) != set(slates) or (pools is not None and set(pools) != set(slates)):
            raise ValueError(f"Score, HIS pool or WS56 roster mismatch in {run}")
        trusted = NEW in audit["verified_receipts"]
        anchors = np.zeros(len(df), bool)
        padded = any(len(s["smiles"]) < len(pristine[mid]) for mid, s in slates.items())
        fusion, his = {}, {}
        if padded:
            fusion = replay._csv_rows((work / "submission.v4b_pre_v8.csv").read_bytes())
            his = replay._csv_rows((work / "submission.his.csv").read_bytes())
        for mid, pred in pristine.items():
            row, slate = labels[mid], slates.get(mid)
            if run in COHORTS and row["subcohort"].split("_")[0] not in COHORTS[run]:
                raise ValueError(f"Truth subcohort {row['subcohort']} disagrees with {run} for {mid}")
            n = len(slate["smiles"]) if slate is not None else 0
            row.update(run=run, slate=slate, pristine=pred, limit=len(pred),
                       fusion_padding=fusion.get(mid, []), his_padding=his.get(mid, []),
                       ws57_only=frozenset(df.attrs["ws57_only_unscored_regio"]))
            hits = np.empty(len(pred), dtype=bool)
            if slate is not None:
                pos = groups[mid]
                anchors[pos] = _capture(row, df.iloc[pos[0]:pos[-1]+1], pool, replay, pools, fields, trusted)
                # verify_pristine checked this exact prefix against the CSV bytes.
                hits[:n] = row["hits"][slate["ertl_order"][:len(pred)]]
            hits[n:] = [_hit(row, *pool.identity(s)) for s in pred[n:]]
            row.update(padding_hits=hits,
                       baseline=next((1./i for i, hit in enumerate(hits, 1) if hit), 0.),
                       padding_rr=next((1./i for i, hit in enumerate(hits[n:], n+1) if hit), 0.))
            records.append(row)
        audit.update(df.attrs, coverage=_coverage(df, fields, anchors), rows=len(df),
                     his_extras=int(df.is_his_extra.sum()), regio_extras=int(df.is_regio_extra.sum()))
        options = audit["scorer_options"]
        observed = {k: audit[k] for k in ("rows", "his_extras", "regio_extras")}
        observed["molecules"] = audit["n_captured"]
        if any(k in options and options[k] != v for k, v in observed.items()):
            raise ValueError(f"WS62 receipt count mismatch in {run}")
        if options.get("include_regio") is False and audit["regio_extras"]:
            raise ValueError(f"Unexpected regio rows in {run}")
    return records, dict(runs=audits, truth_csv=str(truth_csv), truth_sha256=sha256(truth_csv),
                         n=len(records), truth_covered=len(labels), unused_truth_rows=unused,
                         truth_groups=len({r["truth"] for r in records}))
