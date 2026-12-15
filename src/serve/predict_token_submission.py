#!/usr/bin/env python3
"""Contest-format spectra -> submission.csv with the token model's reading (tools/write_structures.py), nothing else.

The reader is run unchanged with the options given after `--`; this tool only turns its JSON into rows: per molecule the
first 25 of the list the panels are scored on (`ranked_both`, else `ranked`: tools written-compare.py), one candidate
per host identity (casmi.metric.submitted_candidates: the first text of each metric key, so a tautomer or another
stereo form of a listed structure never takes a slot; the host counts submitted positions without compacting), topped
up from further down the same list; a list runs short only when the reader wrote fewer than 25 identities (its
--mass-ppm gate moves misfits behind, it drops none). A molecule with nothing written gets the placeholder. No database, library or candidate file is opened: the inputs are the checkpoint, the vocabulary and the
test spectra.

  python tools/predict_token_submission.py --test test.parquet --checkpoint m.pt --vocabulary vocabulary.json \
      --out part.csv [--keep-json part.json] -- --joint 3 --beams 128 --group 4 [--joint-order monomer] [--mass-ppm 20]

--first-pass '<reader options>' runs the reader twice: first a write-only pass with those options (every distinct
structure kept: --write-only --keep 100000, beside --out as <out>.pool.json), then the pass after `--` with that pool
added (--extra <pool> --extra-depth 0), so one ranking orders the structures of both beams. The adopted reading of
November 14 2026: --first-pass '--joint 3 --joint-order polar --beams 512 --group 4' -- --joint 3 --joint-order polar
--beams 128 --group 8.
"""
import argparse
import csv
import json
import runpy
import sys
import time
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

PLACEHOLDER = 'C'


def rows_of(molecules, ids, most=25):
    """[(molecule_id, 'a;b;...')] for every id, in the order of `ids`; counts of what was skipped."""
    from casmi.metric import metric_key, submitted_candidates
    out, counts = [], dict(placeholder=0, unparseable=0, repeats=0, short=0, without_key=0)
    for m in ids:
        v = molecules.get(str(m)) or {}
        ranked = v.get('ranked_both') or v.get('ranked') or []
        kept = submitted_candidates(ranked, most)
        if kept:
            last = ranked.index(kept[-1]) + 1                    # what was looked at to fill the row
            keys = [metric_key(s) for s in ranked[:last]]
            counts['without_key'] += keys.count(None)
            counts['repeats'] += len(keys) - keys.count(None) - len(set(keys) - {None})
            counts['unparseable'] += sum(metric_key(s) is None and Chem.MolFromSmiles(s) is None for s in ranked[:last])
        counts['placeholder'] += not kept
        counts['short'] += 0 < len(kept) < most
        out.append((m, ';'.join(kept) if kept else PLACEHOLDER))
    return out, counts


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--test', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--vocabulary', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--keep-json', default='', help='where the reader writes its JSON (default: beside --out)')
    p.add_argument('--tool', default=str(Path(__file__).with_name('write_structures.py')))
    p.add_argument('--first-pass', default='', help='reader options of a first, write-only pass whose structures join the second pass (see above)')
    a = p.parse_args(argv[:argv.index('--')] if '--' in argv else argv)
    import pyarrow.parquet as pq
    ids = list(dict.fromkeys(pq.read_table(a.test, columns=['molecule_id']).column('molecule_id').to_pylist()))
    written = a.keep_json or a.out + '.json'
    started = time.time()
    common = [a.tool, '--checkpoint', a.checkpoint, '--queries', a.test, '--vocabulary', a.vocabulary]
    if a.first_pass:
        pool = a.out + '.pool.json'
        sys.argv = common + ['--out', pool] + a.first_pass.split() + ['--write-only', '--keep', '100000']
        print('reader options, first pass', sys.argv[1:], flush=True)
        runpy.run_path(a.tool, run_name='__main__')
        extra = extra + ['--extra', pool, '--extra-depth', '0']
    sys.argv = common + ['--out', written] + extra
    print('reader options', sys.argv[1:], flush=True)
    runpy.run_path(a.tool, run_name='__main__')
    made = json.loads(Path(written).read_text())
    rows, counts = rows_of(made['molecules'], ids)
    staged = Path(a.out + '.tmp')
    with open(staged, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['molecule_id', 'smiles'])
        w.writerows(rows)
    staged.replace(a.out)
    import torch                                                 # the reader ran in this process, so its peak is this process's peak
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None
    print(json.dumps(dict(molecules=len(ids), seconds=round(time.time() - started, 1), seconds_per_molecule=round((time.time() - started) / max(1, len(ids)), 2), peak_gpu_gb=peak, **counts)), flush=True)


if __name__ == '__main__':
    main()
