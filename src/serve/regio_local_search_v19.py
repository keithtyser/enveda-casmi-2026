#!/usr/bin/env python3
"""One-step, exact-formula edits for CASMI. Requires RDKit 2026.03.3.

search_query(seeds, pool_keys) returns novel rows in deterministic round-robin
order. Give it the original top five in rank order and the whole pool's T1000
keys. enumerate_regioisomers(smiles) returns just the new SMILES for one seed.

--bench-panel reads JSONL rows with molecule_id, truth_smiles, ranked (ordered
SMILES) and optional pool_keys or pool.smiles. It also reads PM9 writer JSON
with --truth-csv (molecule_id,smiles). The CLI prints JSON to stdout.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import multiprocessing as mp
from pathlib import Path
import re
import statistics
import time
import zlib

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors as md
from rdkit.Chem.MolStandardize import rdMolStandardize

VERSION = "2026.03.3"
if rdBase.rdkitVersion != VERSION:
    raise RuntimeError(f"Need RDKit {VERSION}, got {rdBase.rdkitVersion}")

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
TERMINALS = {
    "OH": "[O;H1;D1;+0]",
    "OCH3": "[O;D2;+0]-[C;H3;D1;+0]",
    "CH3": "[C;H3;D1;+0]",
    "NH2": "[N;H2;D1;+0]",
    "F": "[F;D1;+0]",
    "Cl": "[Cl;D1;+0]",
    "Br": "[Br;D1;+0]",
    "COCH3": "[C;D3;+0](=[O;D1])-[C;H3;D1]",
    "COOH": "[C;D3;+0](=[O;D1])-[O;H1;D1;+0]",
    "CN": "[C;D2;+0]#[N;D1]",
    "NO2": "[N+;D3](=[O;D1])-[O-;D1]",
}
_PATTERNS = [(name, Chem.MolFromSmarts("[!#1]-" + s)) for name, s in TERMINALS.items()]
_ESTER = Chem.MolFromSmarts("[#6]-[C;D3](=[O;D1])-[O;D2;+0]-[#6]")
_KEY = re.compile(r"[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?")


def _key14(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    key = str(value).strip().upper()
    if not _KEY.fullmatch(key):
        raise ValueError(f"Invalid pool InChIKey {value!r}")
    return key[:14]


def _enumerator():
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(1000)
    te.SetMaxTransforms(1000)
    te.SetReassignStereo(False)
    return te


_TE = _enumerator()


def _parse(smiles, *, seed=True):
    if not isinstance(smiles, str) or not smiles.strip() or (seed and "." in smiles):
        raise ValueError("Expected a single nonempty SMILES")
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(smiles)
    if not m or not m.GetNumHeavyAtoms() or (seed and any(
            a.GetAtomicNum() < 2 or a.GetNumRadicalElectrons() or a.GetIsotope()
            for a in m.GetAtoms())):
        raise ValueError(f"Invalid, radical, dummy or isotope-labelled seed {smiles!r}")
    Chem.RemoveStereochemistry(m)
    for a in m.GetAtoms():
        if a.GetAtomMapNum():
            a.SetAtomMapNum(0)
    return m


def _canonical_key(s):
    # Canonical SMILES round trip matches the new-row path in V6, including
    # the atom order handed to RDKit when enumeration hits the transform cap.
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(s)
        if m is None:
            raise ValueError(f"Cannot parse edited structure {s!r}")
        return _key14(Chem.MolToInchiKey(_TE.Canonicalize(m)))


@lru_cache(maxsize=1)
def _index():
    path = Path(__file__).with_name("regio_t1000.json.zlib")
    if not path.is_file():
        return {}
    raw = zlib.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != "fa44ce5b52a6a3f81fd518b71199efc5ea73845c0976f15c187b511049a442c8":
        raise ValueError("Unexpected T1000 index checksum")
    obj = json.loads(raw)
    if obj["rdkit"] != VERSION:
        raise ValueError("Wrong RDKit release for T1000 index")
    return obj["keys"]


@lru_cache(maxsize=65536)
def _key(s):
    return _index().get(s) or _canonical_key(s)


def t1000_key(smiles):
    """Canonical, stereo-free T1000 InChIKey-14. Never fall back to a raw key."""
    return _key(Chem.MolToSmiles(_parse(smiles, seed=False), isomericSmiles=False))


def _proposals(m):
    """Describe each edit against the immutable seed. Short moves rank first."""
    atoms = list(m.GetAtoms())
    nbrs = [[b.GetIdx() for b in a.GetNeighbors()] for a in atoms]
    z = [a.GetAtomicNum() for a in atoms]
    h = [a.GetTotalNumHs() for a in atoms]
    ar = [a.GetIsAromatic() for a in atoms]
    rings = m.GetRingInfo().AtomRings()
    ring = [set().union(*(r for r in rings if i in r)) for i in range(len(atoms))]
    dist = Chem.GetDistanceMatrix(m)
    targets = [j for j, n in enumerate(h) if n]
    moves = []

    def move(cost, kind, cut=(), add=(), swap=None):
        moves.append((cost, kind, cut, add, swap))

    terminals = set()
    for name, pattern in _PATTERNS:
        for i, a, *rest in m.GetSubstructMatches(pattern, uniquify=False):
            terminals.add((i, a))
            for j in targets:
                if j == i or j == a or j in rest:
                    continue
                # Prefer the same ring and the same attaching element. Still
                # try every H-bearing site, including heteroatoms, before caps.
                cost = dist[i, j] + (j not in ring[i] and bool(ring[i])) * 3
                # A change from an alkyl to an aryl site (or C to O/N)
                # changes functional class and can introduce many tautomers.
                cost += 4 * (z[i] != z[j]) + 4 * (ar[i] != ar[j])
                move(cost, name, ((i, a),), ((j, a, SINGLE),))

    # A single bond outside the ring can also carry a larger branch. Keep
    # those moves within one ring. Two occupied sites can exchange branches.
    branches = []
    for i, sites in enumerate(ring):
        if not sites:
            continue
        for a in nbrs[i]:
            bond = m.GetBondBetweenAtoms(i, a)
            if bond.IsInRing() or bond.GetBondType() != SINGLE:
                continue
            branches.append((i, a))
            if (i, a) not in terminals:
                for j in sorted(sites):
                    if i != j and j in targets:
                        move(1 + dist[i, j], "ring_move", ((i, a),), ((j, a, SINGLE),))
    for (i, a), (j, b) in combinations(branches, 2):
        if i != j and j in ring[i] and a != b and a != j and b != i:
            move(2 + dist[i, j], "ring_swap", ((i, a), (j, b)), ((i, b, SINGLE), (j, a, SINGLE)))

    edges = []
    for bond in m.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bond.GetBondType() == SINGLE and z[i] == z[j] == 6:
            edges.append((i, j))
        if bond.GetBondType() != DOUBLE:
            continue
        if z[i] == 8:
            i, j = j, i
        if z[i] == 6 and z[j] == 8 and len(nbrs[j]) == 1:
            for k in targets:
                if z[k] != 6 or ar[i] != ar[k]:
                    continue
                if (ar[i] and k in ring[i]) or (not ar[i] and h[k] >= 2):
                    move(1 + dist[i, k], "carbonyl", ((i, j),), ((k, j, DOUBLE),))
        if z[i] == z[j] == 6:
            for a, b in ((i, j), (j, i)):
                for k in nbrs[b]:
                    if z[k] == 6 and h[k] and not ar[k] and m.GetBondBetweenAtoms(b, k).GetBondType() == SINGLE:
                        move(1, "double", ((a, b), (b, k)), ((a, b, SINGLE), (b, k, DOUBLE)))

    for a, c, _, o, b in m.GetSubstructMatches(_ESTER):
        move(1, "ester_flip", ((a, c), (o, b)), ((a, o, SINGLE), (c, b, SINGLE)))

    for o, adj in enumerate(nbrs):
        if z[o] != 8 or len(adj) != 2 or ar[o] or atoms[o].GetFormalCharge():
            continue
        a, b = adj
        if z[a] != 6 or z[b] != 6 or m.GetBondBetweenAtoms(a, b) is not None:
            continue
        if any(m.GetBondBetweenAtoms(o, k).GetBondType() != SINGLE for k in adj):
            continue
        for i, j in edges:
            move(2 + min(dist[o, i], dist[o, j]), "ether_shift", ((a, o), (o, b), (i, j)),
                 ((a, b, SINGLE), (i, o, SINGLE), (o, j, SINGLE)))

    for i, j in combinations(range(len(atoms)), 2):
        if z[i] == z[j] or not {z[i], z[j]} <= {6, 7, 8} or ar[i] != ar[j]:
            continue
        if atoms[i].GetFormalCharge() or atoms[j].GetFormalCharge():
            continue
        if ar[i] and j not in ring[i]:
            continue
        if z[i] == 6 and len(nbrs[i]) > (2 if z[j] == 8 else 3):
            continue
        if z[j] == 6 and len(nbrs[j]) > (2 if z[i] == 8 else 3):
            continue
        move((1 if z[i] + z[j] == 15 else 3) + dist[i, j], "atom_swap", swap=(i, j))

    return sorted(moves, key=lambda x: x[0])


def _apply(m, cut, add, swap):
    r = Chem.RWMol(m)
    for i, j in cut:
        r.RemoveBond(i, j)
    for i, j, bond in add:
        if i == j or r.GetBondBetweenAtoms(i, j) is not None:
            return None
        r.AddBond(i, j, bond)
    if swap:
        i, j = swap
        for x, y in ((i, j), (j, i)):
            atom = Chem.Atom(m.GetAtomWithIdx(y))
            r.ReplaceAtom(x, atom)
    else:
        # Bracketed ammonium atoms and pyrrolic N need explicit H updates.
        for i in {v for pair in cut for v in pair} | {v for a, b, _ in add for v in (a, b)}:
            a = r.GetAtomWithIdx(i)
            if (a.GetAtomicNum() == 7 and a.GetIsAromatic()) or a.GetFormalCharge():
                delta = m.GetAtomWithIdx(i).GetDegree() - a.GetDegree()
                if delta:
                    a.SetNumExplicitHs(max(0, m.GetAtomWithIdx(i).GetTotalNumHs() + delta))
    if Chem.SanitizeMol(r, catchErrors=True) or len(Chem.GetMolFrags(r)) != 1:
        return None
    return r


def _edits(m, original):
    formula = md.CalcMolFormula(m)
    aromatic = tuple(a.GetIsAromatic() for a in m.GetAtoms())
    seen = {original}
    for _, kind, cut, add, swap in _proposals(m):
        with rdBase.BlockLogs():
            r = _apply(m, cut, add, swap)
        if r is None or md.CalcMolFormula(r) != formula:
            continue
        if any(a.GetIsAromatic() != aromatic[i] or a.GetNumRadicalElectrons()
               for i, a in enumerate(r.GetAtoms())):
            continue
        text = Chem.MolToSmiles(r, isomericSmiles=False)
        if text not in seen:
            seen.add(text)
            yield kind, text


def _start_worker(barrier):
    _index()
    barrier.wait(timeout=60)


@contextmanager
def key_workers(workers=1):
    """Start once per CPU service, outside the query loop. One means serial."""
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    if workers == 1:
        yield None
        return
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_start_worker,
                             initargs=(ctx.Barrier(workers),)) as pool:
        list(pool.map(_key, ["CO"] * workers))
        yield pool


def search_query(seeds, pool_keys=(), *, max_per_seed=48, max_total_per_query=96,
                 executor=None):
    """Return new rows only. The first seed that contributes a key owns it."""
    if any(type(n) is not int or n < 0 for n in (max_per_seed, max_total_per_query)):
        raise ValueError("Caps must be nonnegative integers")
    if not max_per_seed or not max_total_per_query:
        return []
    if isinstance(seeds, str):
        seeds = [seeds]
    blocked = {_key14(k) for k in pool_keys}
    streams, originals, futures = [], set(), {}
    for rank, seed in enumerate(seeds, 1):
        text = Chem.MolToSmiles(_parse(seed), isomericSmiles=False)
        if text in originals:
            continue
        originals.add(text)
        if executor:
            futures[text] = executor.submit(_key, text)
        else:
            blocked.add(_key(text))
        m = Chem.MolFromSmiles(text)
        streams.append((rank, md.CalcMolFormula(m), _edits(m, text), deque()))
    rows, visited = [], originals.copy()
    counts = {}

    def fill(stream, slots=1):
        rank, _, edits, pending = stream
        while len(pending) < min(slots, max_per_seed - counts.get(rank, 0)):
            item = next(edits, None)
            if item is None:
                break
            kind, s = item
            pending.append((kind, s))

    if executor and streams:
        # Queue an initial round of independent keys. Run polyphenols and
        # anilines early because their tautomer enumeration can dominate a batch.
        weight = sum(2 if r <= 2 else 1 for r, *_ in streams)
        rounds = (max_total_per_query + weight - 1) // weight
        todo = {}
        for stream in streams:
            fill(stream, min(max_total_per_query, rounds * (2 if stream[0] <= 2 else 1)))
            for _, s in stream[-1]:
                if s not in originals and s not in _index():
                    groups = re.findall(r"c[1-9]?\(?([ON])(?![a-zA-Z0-9])", s)
                    cost = len(groups) + groups.count("N")
                    if cost >= 3 and s not in futures:
                        futures[s] = executor.submit(_key, s)
                    elif s not in futures:
                        todo[s] = cost
        for s in sorted(todo, key=todo.get, reverse=True):
            futures[s] = executor.submit(_key, s)
        blocked.update(futures[s].result() for s in originals)

    # Spend two slots on each of the first two seeds per round and one on
    # each remaining seed. Commit in rank order regardless of worker speed.
    while streams:
        active = []
        for stream in streams:
            rank, formula, _, pending = stream
            goal = min(max_per_seed, counts.get(rank, 0) + (2 if rank <= 2 else 1))
            while counts.get(rank, 0) < goal:
                if not pending:
                    fill(stream)
                if not pending:
                    break
                kind, s = pending.popleft()
                if s in visited:
                    continue
                visited.add(s)
                key = futures[s].result() if s in futures else _key(s)
                if key in blocked:
                    continue
                blocked.add(key)
                rows.append(dict(smiles=s, v13_key=key, formula=formula, seed_rank=rank, edit=kind))
                counts[rank] = counts.get(rank, 0) + 1
                if len(rows) == max_total_per_query:
                    for f in futures.values():
                        f.cancel()
                    return rows
            if counts.get(rank, 0) == goal and goal < max_per_seed:
                active.append(stream)
        streams = active
    return rows


def enumerate_regioisomers(seed_smiles, pool_keys=(), *, max_per_seed=48):
    """Return novel, sanitized, stereo-free SMILES for a single seed."""
    return [row["smiles"] for row in search_query(
        [seed_smiles], pool_keys, max_per_seed=max_per_seed, max_total_per_query=max_per_seed)]


def _panel(path, truth_csv=None, prefix=""):
    labels = {}
    if truth_csv:
        with truth_csv.open(newline="", encoding="utf-8-sig") as f:
            for record in csv.DictReader(f):
                mid = record["molecule_id"]
                if not mid.startswith(prefix):
                    continue
                if mid in labels:
                    raise ValueError(f"Duplicate truth ID {mid}")
                labels[mid] = record["smiles"]
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        records = json.loads(text)
        if isinstance(records, dict):
            records = [dict(rec, molecule_id=mid) for mid, rec in records["molecules"].items()]
    seen = set()
    for rec in records:
        mid = str(rec["molecule_id"])
        if not mid.startswith(prefix):
            continue
        if mid in seen:
            raise ValueError(f"Duplicate panel ID {mid}")
        seen.add(mid)
        truth = labels[mid] if truth_csv else rec["truth_smiles"]
        ranked = rec.get("ranked_both") or rec["ranked"]
        if not isinstance(ranked, list) or len(ranked) < 25:
            raise ValueError(f"{mid} needs at least 25 original ranks to test a top-25 miss")
        yield mid, truth, ranked, (rec.get("pool") or {}).get("smiles", []), rec.get("pool_keys", [])
    if not seen:
        raise ValueError("No matching queries")
    if truth_csv and seen != labels.keys():
        raise ValueError("Panel and truth IDs differ")


def _timings(values):
    if not values:
        return None
    return dict(count=len(values), mean=statistics.mean(values), median=statistics.median(values),
                p95=sorted(values)[(95 * len(values) + 99) // 100 - 1], maximum=max(values),
                below_150=sum(ms < 150 for ms in values))


def benchmark(records, *, workers=1, max_per_seed=48, max_total_per_query=96):
    """Measure marginal recall. An exact match below 25 already in the pool adds no hit."""
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    details = []
    total = similar = 0
    start = time.perf_counter()
    with key_workers(workers) as executor:
        startup = 1000 * (time.perf_counter() - start)
        for mid, truth, ranked, extra, keys in records:
            total += 1
            seeds = ranked[:5]
            sim = max(DataStructs.BulkTanimotoSimilarity(
                fp.GetFingerprint(_parse(truth)), [fp.GetFingerprint(_parse(s)) for s in seeds]))
            if sim < 0.70:
                continue
            similar += 1
            target = t1000_key(truth)
            if any(t1000_key(s) == target for s in ranked[:25]):
                continue
            rank_keys = [t1000_key(s) for s in ranked]
            rank = rank_keys.index(target) + 1 if target in rank_keys else None
            pool = set(rank_keys).union(map(t1000_key, extra), map(_key14, keys))
            # Neither the labels nor the ranking's SMILES-to-key cache can help search.
            _key.cache_clear()
            tic = time.perf_counter()
            rows = search_query(seeds, pool, max_per_seed=max_per_seed,
                                max_total_per_query=max_total_per_query, executor=executor)
            ms = 1000 * (time.perf_counter() - tic)
            hit = next((r for r in rows if r["v13_key"] == target), None)
            details.append(dict(molecule_id=mid, tanimoto=sim, exact_rank=rank,
                                in_pool=target in pool, n_added=len(rows), recovered=bool(hit),
                                seed_rank=hit["seed_rank"] if hit else None,
                                edit=hit["edit"] if hit else None, query_ms=ms,
                                amortized_ms_per_seed=ms / len(seeds)))
    missing = sum(not d["in_pool"] for d in details)
    found = sum(d["recovered"] for d in details)
    return dict(rdkit=VERSION, fingerprint="Morgan r2 2048 bits, no chirality",
                threshold=0.70, total=total, similar_top5=similar, near_misses=len(details),
                already_in_pool=len(details) - missing, absent=missing, recovered=found,
                new_recall_on_absent=found / missing if missing else None, workers=workers,
                startup_ms=startup, query_ms=_timings([d["query_ms"] for d in details]),
                amortized_ms_per_seed=_timings([d["amortized_ms_per_seed"] for d in details]),
                max_per_seed=max_per_seed, max_total_per_query=max_total_per_query,
                index_entries=len(_index()), details=details)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench-panel", type=Path, help="Ordered JSON, JSONL or PM9 molecules file")
    mode.add_argument("--seed", action="append", help="Repeat in rank order to search a single query")
    p.add_argument("--truth-csv", type=Path, help="External molecule_id,smiles CSV for the panel")
    p.add_argument("--id-prefix", default="", help="Restrict both panel and labels to this ID prefix")
    p.add_argument("--pool-key", action="append", default=[], help="Existing T1000 key for --seed")
    p.add_argument("--max-per-seed", type=int, default=48)
    p.add_argument("--max-total-per-query", type=int, default=96)
    p.add_argument("--workers", type=int, default=1, help="Persistent T1000 processes, 1 runs serially")
    args = p.parse_args(argv)
    if min(args.max_per_seed, args.max_total_per_query) < 0 or args.workers < 1:
        p.error("Use nonnegative caps and a positive worker count")
    if (args.seed and (args.truth_csv or args.id_prefix)) or (args.bench_panel and args.pool_key):
        p.error("Use --truth-csv/--id-prefix with --bench-panel and --pool-key with --seed")
    caps = dict(max_per_seed=args.max_per_seed, max_total_per_query=args.max_total_per_query)
    if args.bench_panel:
        result = benchmark(_panel(args.bench_panel, args.truth_csv, args.id_prefix),
                           workers=args.workers, **caps)
        result["id_prefix"] = args.id_prefix
        result["input_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in (args.bench_panel, args.truth_csv) if path}
    else:
        with key_workers(args.workers) as executor:
            result = search_query(args.seed, args.pool_key, executor=executor, **caps)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
