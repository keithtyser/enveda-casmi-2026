"""Assembling submission.csv in the submission kernel from the part files each GPU writes.

Every test molecule appears exactly once. A molecule takes its list from the first source that has a usable row for it
(judged parts before stage-one parts); a placeholder row is not a list. merge() writes the placeholder guess for a
molecule no source answers; merge_strict() refuses to write then. The result passes the contest validator before it
replaces the file.
"""
import csv
import io
import shutil
from pathlib import Path

from .metric import validate_submission

PLACEHOLDER = 'C'


def split_molecules(ids, parts):
    """Molecule ids dealt round robin over `parts` groups in sorted order, so each GPU gets a similar share."""
    ordered = sorted(set(ids))
    return [ordered[i::parts] for i in range(parts)]


def _parses(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    return Chem.MolFromSmiles(smiles) is not None


def guesses(raw, max_rank=25):
    """The row's guesses that RDKit parses, or [] when the row has none or more than max_rank."""
    got = [s.strip() for s in str(raw or '').split(';') if s.strip()]
    return [s for s in got if _parses(s)] if len(got) <= max_rank else []


def usable(raw, max_rank=25):
    """At least one guess RDKit parses (at most max_rank given), and not the lone placeholder (a reader writes it for a
    molecule it could not answer)."""
    kept = guesses(raw, max_rank)
    return bool(kept) and kept != [PLACEHOLDER]


def answered(path, expected=()):
    """A part file counts only when it has rows, every row is usable, and it holds every id in `expected`."""
    rows = read_part(path)
    return bool(rows) and all(usable(v) for v in rows.values()) and set(expected) <= set(rows)


def file_sha256(path):
    import hashlib
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def receipt(log, out, code, **meta):
    """Append one attempt's receipt to the JSONL file `log`: the file it was to write, its exit code and the sha256 of
    what it left (None when it left nothing). The merge reads only files a receipt vouches for."""
    import json
    digest = file_sha256(out) if Path(out).is_file() else None
    with open(log, 'a') as f:
        f.write(json.dumps(dict(meta, out=str(out), exit=int(code), sha256=digest)) + '\n')
        f.flush()


def accepted(records):
    """The receipts the merge may use, in the order given: for each file its last receipt, kept only when that attempt
    exited 0, left a file, and the file still has the recorded sha256. A file with no receipt (a stale one from an
    earlier run), a nonzero exit (even after writing a valid file) or a file changed since is never read."""
    last = {}
    for r in records:
        last[r['out']] = r
    keep = []
    for r in records:
        if last[r['out']] is not r or r.get('exit') != 0 or not r.get('sha256'):
            continue
        if Path(r['out']).is_file() and file_sha256(r['out']) == r['sha256']:
            keep.append(r)
    return keep


def merge_strict(ids, sources, out, staged):
    """merge() into `staged`; `out` is written only when every molecule took a real list (fail closed: a molecule
    without one raises, and no placeholder submission is left behind)."""
    report = merge(ids, sources, staged)
    if report['placeholder']:
        raise RuntimeError(f"{report['placeholder']} of {report['molecules']} molecules have no list; nothing written")
    out = Path(out)
    near = out.with_name(out.name + '.tmp')             # staged beside `out`: a rename across filesystems fails (EXDEV)
    try:
        shutil.copyfile(staged, near)
        near.replace(out)
    except BaseException:
        near.unlink(missing_ok=True)
        raise
    Path(staged).unlink()
    return report


def read_part(path):
    """{molecule id: smiles field} of a part file, or {} when it is missing, unreadable, cut short (no final newline)
    or names a molecule twice."""
    try:
        data = Path(path).read_bytes()
        if not data.endswith(b'\n'):
            return {}
        rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')))
        found = {r['molecule_id']: r['smiles'] for r in rows}
        return found if len(found) == len(rows) else {}
    except (OSError, KeyError, csv.Error, TypeError, UnicodeDecodeError):
        return {}


def merge(ids, sources, out):
    """Write `out` (atomically) with one row per id; returns how many rows came from each source and how many kept the
    placeholder."""
    ids = sorted(set(ids))
    wanted, chosen, counts = set(ids), {}, []
    for path in sources:
        taken = 0
        for molecule, raw in read_part(path).items() if path else ():
            if molecule in wanted and molecule not in chosen and usable(raw):
                chosen[molecule] = ';'.join(guesses(raw))
                taken += 1
        counts.append(taken)
    rows = [{'molecule_id': m, 'smiles': chosen.get(m, PLACEHOLDER)} for m in ids]
    validate_submission(rows, expected_ids=ids)
    out = Path(out)
    staged = out.with_name(out.name + '.tmp')
    with open(staged, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['molecule_id', 'smiles'])
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(out)
    return dict(sources=counts, placeholder=len(ids) - len(chosen), molecules=len(ids))
