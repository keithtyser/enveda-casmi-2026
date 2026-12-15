"""Reconstruct the deployed LOTUS/COCONUT TSV without evaluation panels.

The source selection follows EB-005 prep.py. The bank rule follows the
archived build_db_extra.bank(). A missing metric key is fatal because
the original run had zero misses. No external services are used.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import pickle
import sys
import tempfile
import zipfile
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_db_extra as original

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
from casmi import metric

LOTUS = "09885dcfb3bc0e6d700fefcd5778e91446a1f9d5d2fbbcbf00eb5d2e83b68844"
COCONUT = "95a0525b11a334389ceebb941d0a8ee9446892fccf4f8ff78d2184efc1c974ea"
EXPORTS = (
    ("lotus-260413-structures.csv", "6fdf62d5eaee7f9f9046d93a04209ce30b5d0eb992d6fb1ba82c947b2561cbf6"),
    ("coconut-csv-10-2026-structures.csv", "f920175f523c09f61dda2249841aac6f6ac9dadd37d8e0b938c9807a928dcb6a"),
)
CACHE = "6fa9df71005b828204cfa3ed6cb1db090ba4d0ec734c68393b142259a627f28f"
EXPECTED = "d4b73fb98837a78b13e2e56acdb49766db30a5be170b9b1562bf6bb574ea815b"


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual}")


def extract(lotus: Path, coconut: Path, output: Path) -> None:
    verify(lotus, LOTUS)
    verify(coconut, COCONUT)
    csv.field_size_limit(1 << 30)
    seen = set()
    with gzip.open(lotus, "rt", encoding="utf-8", newline="") as f, \
            (output / EXPORTS[0][0]).open("x", encoding="utf-8", newline="") as g:
        w = csv.writer(g)
        w.writerow(["source_id", "smiles"])
        for row in csv.DictReader(f):
            s = (row["structure_smiles"] or "").strip()
            if s and s not in seen:
                w.writerow([row["structure_wikidata"], s])
                seen.add(s)
    with zipfile.ZipFile(coconut) as archive, archive.open("coconut_csv-10-2026.csv") as src, \
            (output / EXPORTS[1][0]).open("x", encoding="utf-8", newline="") as g:
        w = csv.writer(g)
        w.writerow(["source_id", "smiles"])
        for row in csv.DictReader(io.TextIOWrapper(src, encoding="utf-8", newline="")):
            w.writerow([row["identifier"], row["canonical_smiles"]])
    for name, expected in EXPORTS:
        verify(output / name, expected)


def strings(directory: Path):
    for name, expected in EXPORTS:
        verify(directory / name, expected)
        with (directory / name).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["smiles"]:
                    yield row["smiles"]


class PlainData(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("The historical lookup contains plain data only")


def read_lookup(path: Path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CACHE:
            raise ValueError("Expected the original EB-005 metric cache")
        f.seek(0)
        meta = PlainData(f).load()
    verify(Path(metric.__file__), meta["metric_sha256"])
    if meta["rdkit"] != metric.EXPECTED_RDKIT:
        raise ValueError("Metric cache version mismatch")
    return meta["cache"]


def recompute(s: str):
    pair = original.mass_of(s)
    if pair is None:
        return None
    # Identity is calculated on the original source string before fragment selection.
    return pair, metric.metric_key(s)


def collect(raw, workers: int, cache: Path | None):
    # Deduplicating identical source strings here preserves first-seen order.
    source = list(dict.fromkeys(raw))
    with Pool(workers) as pool:
        if cache:
            pairs = pool.map(original.mass_of, source, chunksize=512)
        else:
            calculated = pool.map(recompute, source, chunksize=8)
    by_key = {}
    if cache:
        lookup = read_lookup(cache)
    for i, s in enumerate(source):
        if cache:
            pair = pairs[i]
            if pair is None:
                continue
            info = lookup.get(s) or lookup.get(pair[1])
            key = info[0] if info is not None else None
        else:
            if calculated[i] is None:
                continue
            pair, key = calculated[i]
        if not key:
            raise ValueError(f"Missing metric identity at unique input row {i}")
        by_key.setdefault(key, pair)
    return sorted((mass, key, smiles) for key, (mass, smiles) in by_key.items())


def write_bank(rows, target: Path) -> None:
    if len(rows) != 476092:
        raise ValueError(f"Unexpected unique row count {len(rows)}")
    with target.open("x", encoding="utf-8", newline="") as f:
        f.write("mass\tsmiles\tkey\n")
        for mass, key, smiles in rows:
            f.write(f"{mass}\t{smiles}\t{key}\n")
    verify(target, EXPECTED)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lotus-gz", required=True, type=Path)
    ap.add_argument("--coconut-zip", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", default=min(8, os.cpu_count() or 1), type=int)
    ap.add_argument("--historical-cache", type=Path, help="Optional pinned local EB-005 cache")
    args = ap.parse_args()
    if args.workers < 1 or args.out.exists():
        ap.error("Use at least one worker and a new output path")
    metric.require_version()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        directory = Path(tmp)
        extract(args.lotus_gz, args.coconut_zip, directory)
        print("Both raw archives and both CSV digests verified", flush=True)
        raw = list(strings(directory))
        if len(raw) != 966088:
            raise ValueError(f"Unexpected nonempty input row count {len(raw)}")
        records = collect(raw, args.workers, args.historical_cache)
        target = directory / "bank.tsv"
        write_bank(records, target)
        os.link(target, args.out)
    print(f"Verified {len(records):,} rows, SHA-256 {EXPECTED}")


if __name__ == "__main__":
    main()
