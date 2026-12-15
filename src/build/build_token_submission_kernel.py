#!/usr/bin/env python3
"""The private Kaggle dataset and notebooks that run the token model's reading on the competition test; never uploads,
pushes or submits (those are separate, owner-approved commands).

  dataset   var/kaggle/token-submission/dataset: code.bin (src/casmi, tools/write_structures.py,
            tools/predict_token_submission.py, the offline wheels, a manifest of sha256), vocabulary.json and the named
            checkpoints without their optimizer state (config, args, model, step: what the reader loads).
  kernel    one notebook per variant: the same code, its settings (checkpoint file and reader options) written at the top.

The notebook checks every input against its sha256, installs the wheels without network, stops if RDKit is not the
version the metric keys need, deals the test molecules round robin to the GPUs and then in chunks, runs
tools/predict_token_submission.py on each chunk (a finished chunk is kept if the deadline stops the rest), and merges
the chunk files (casmi.submission_merge.merge_strict), validated. Every attempt leaves a receipt (exit code, sha256 of
its file) in a fresh run folder; the merge reads only files whose attempt exited 0 and still match that sha256, never a
file found by name or glob. It fails closed: submission.csv is written only when
every molecule has a real list, so a failed run errors instead of submitting placeholders. --baseline attaches the
teammate's submission (checked by sha256) to fill molecules we could not answer. No database, library or candidate file
is opened otherwise: inputs are the checkpoint, the vocabulary and the test spectra.

  python tools/build_token_submission_kernel.py dataset --checkpoint m850=/path/step-850000.pt [--checkpoint ...]
  python tools/build_token_submission_kernel.py kernel --variant a --checkpoint-name m850 --note '850k joint3 w128 file order' -- --joint 3 --beams 128 --group 4

--base names the folder under var/kaggle and with it the dataset and notebook names (token-submission: the 40M model;
token-submission-big: the 316M model, packed by var/kaggle/token-submission-big/pack.sh). --commit takes the code from
that commit instead of the working tree; --stripped copies checkpoints that are already without optimizer state.
--teacher packs the frozen 40M a big300i checkpoint reads (teacher.pt, checked by sha256, CASMI_TEACHER in the notebook);
a checkpoint that names a teacher is refused without it.
"""
import argparse
import json
import math
import shlex
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
PRODUCTION_Z_WEIGHT = 0.3
BASES = ('token-submission', 'token-submission-big', 'token-submission-s12')         # folder under var/kaggle; 'casmi-<base>-' + the bundle's name is the dataset (a new bundle is a new dataset), + the variant the notebook


def places(name, base='token-submission'):
    """(dataset folder, sha256 file) of a bundle; v1 keeps the first build's plain names."""
    tag = '' if name == 'v1' else f'-{name}'
    return ROOT / 'var/kaggle' / base / f'dataset{tag}', ROOT / 'var/kaggle' / base / f'dataset-sha256{tag}.json'


def title(base, last):
    """'CASMI Token Submission Big B50': Kaggle derives the slug from it, so it has to spell the id."""
    return ' '.join(w.upper() if w == 'casmi' else w.capitalize() for w in f'casmi-{base}'.split('-')) + ' ' + last.upper()

TEMPLATE = r'''
import os, sys, pathlib, subprocess, hashlib, tarfile, json, time, signal, tempfile
started = time.time()
SETTINGS = __SETTINGS__
VISIBLE_SHA256 = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
DRIVER = """
import csv, json, os, subprocess, sys, time
import pyarrow.parquet as pq
from casmi.submission_merge import answered, read_part, receipt, usable
plan = json.load(open(sys.argv[1]))
def say(*a): print(*a, flush=True)
def run(test, out, options, **meta):
    t = time.time()
    first = plan.get('first', []) if meta['kind'] == 'chunk' else []
    r = subprocess.run(plan['command'] + ['--test', test, '--out', out] + first + ['--'] + options)
    receipt(plan['receipts'], out, r.returncode, gpu=plan['gpu'], **meta)     # the merge reads only what a receipt vouches for
    return r.returncode == 0 and os.path.exists(out), round(time.time() - t)
def placeholders(out, molecules):
    rows = read_part(out)                     # missing, cut short, duplicated, placeholder or unparseable: read again
    return [m for m in molecules if not usable(rows.get(m))]
for c in plan['chunks']:
    if time.time() > plan['stop_at']:
        say('chunk', c['k'], 'SKIPPED at the deadline'); continue
    say('chunk', c['k'], 'start', int(time.time()))
    ok, s = run(c['test'], c['out'], plan['options'], kind='chunk', k=c['k'])
    if ok:
        todo = placeholders(c['out'], c['molecules'])
        say('chunk', c['k'], 'done', int(time.time()), s, 's', 'placeholders', len(todo))
    else:
        todo = c['molecules']
        say('chunk', c['k'], 'FAILED', int(time.time()), s, 's', 'molecules', len(todo))
    if not todo:
        continue
    table = pq.read_table(c['test'])
    names = [str(x) for x in table.column('molecule_id').to_pylist()]
    for i, m in enumerate(todo):
        one = c['test'].replace('.parquet', f'-i{i:03d}.parquet')
        pq.write_table(table.take([j for j, x in enumerate(names) if x == m]), one)
        for n, options in enumerate(plan['fallbacks']):
            if time.time() > plan['stop_at']:
                say('fallback', c['k'], i, 'SKIPPED at the deadline'); break
            out = c['out'].replace('.csv', f'-i{i:03d}-f{n}.csv')
            ok, s = run(one, out, options, kind='fallback', k=c['k'], i=i, f=n)
            got = ok and answered(out, [m])
            say('fallback', c['k'], i, 'try', n, ' '.join(options), 'answered' if got else ('placeholder' if ok else 'FAILED'), s, 's')
            if got:
                break
"""
RECEIPT = """
import sys
from casmi.submission_merge import receipt
log, out, code, kind, gpu, k = sys.argv[1:7]
receipt(log, out, int(code), kind=kind, gpu=int(gpu), k=int(k))
"""
MERGE = """
import json, os, sys
from casmi.submission_merge import accepted, answered, merge_strict
ids_path, out, staged, baseline, *logs = sys.argv[1:]
records = []
for log in logs:
    if os.path.exists(log):
        records += [json.loads(line) for line in open(log) if line.strip()]
    else:
        print('no receipts from', log)
ok = accepted(records)
print('attempts', len(records), 'accepted', len(ok))
for r in records:
    if r not in ok:
        print('rejected', r['kind'], os.path.basename(r['out']), 'exit', r['exit'], 'left a file' if r['sha256'] else 'no file')
order = lambda r: (r.get('gpu', 0), r.get('k', 0), r.get('i', -1), r.get('f', -1))
rescued = [r['out'] for r in sorted((r for r in ok if r['kind'] == 'fallback'), key=order) if answered(r['out'])]
chunks = [r['out'] for r in sorted((r for r in ok if r['kind'] == 'chunk'), key=order)]
print('fallback files with candidates', len(rescued), 'chunk files', len(chunks))
print('merged', json.dumps(merge_strict(json.load(open(ids_path)), rescued + chunks + ([baseline] if baseline else []), out, staged)))
"""
deadline = started + SETTINGS['hours'] * 3600
inputs, work = pathlib.Path(os.environ.get('CASMI_INPUT', '/kaggle/input')), pathlib.Path(os.environ.get('CASMI_WORK', '/kaggle/working'))   # the overrides are for a local dry run
if (work / 'submission.csv').exists(): (work / 'submission.csv').unlink()   # fail closed, before any input is read: only a complete merge writes it
tests = list(inputs.rglob('test.parquet'))
if SETTINGS.get('test_from'):                            # a panel screen that also attaches the competition (its train.parquet is the library)
    tests = [p for p in tests if SETTINGS['test_from'] in p.parts]
if len(tests) != 1: raise RuntimeError('Expected one competition test.parquet')
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
table = pq.read_table(tests[0])
ids = sorted(set(table.column('molecule_id').to_pylist()))
print('settings', json.dumps(SETTINGS), flush=True)
print('test molecules', len(ids), 'spectra', table.num_rows, flush=True)

def checked(name):
    found = list(inputs.rglob(name))
    if len(found) != 1: raise RuntimeError('Attach exactly one ' + name)
    with found[0].open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SETTINGS['sha256'][name]: raise RuntimeError(name + ' checksum mismatch')
    return found[0]

base = pathlib.Path(os.environ.get('CASMI_SCRATCH', '/tmp/casmi')); base.mkdir(parents=True, exist_ok=True)
scratch = pathlib.Path(tempfile.mkdtemp(prefix='run-', dir=base))   # a fresh folder: nothing from an earlier run can be merged
with tarfile.open(checked('code.bin'), 'r:gz') as tar:
    tar.extractall(scratch, filter='data')
bundle = scratch / 'runtime'
for name, digest in json.loads((bundle / 'runtime-manifest.json').read_text())['files'].items():
    path = (bundle / name).resolve()
    if not path.is_relative_to(bundle.resolve()): raise RuntimeError('Invalid manifest path')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != digest: raise RuntimeError('Changed file: ' + name)
checkpoint, vocabulary = checked(SETTINGS['checkpoint']), checked('vocabulary.json')
baseline = checked(SETTINGS['baseline']) if SETTINGS.get('baseline') else None   # the teammate's list: fills a molecule we could not answer
others = [checked(n) for n in SETTINGS.get('others', [])]
wheel_dir = bundle / 'wheels' / f'cp{sys.version_info.major}{sys.version_info.minor}'
if not wheel_dir.is_dir(): raise RuntimeError('Unsupported Python ABI: ' + sys.version)
deps = scratch / 'deps'
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target', str(deps), *map(str, sorted(wheel_dir.glob('*.whl')))], check=True)
env = dict(os.environ, PYTHONPATH=str(bundle / 'source') + os.pathsep + str(deps), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
if SETTINGS.get('teacher'):                              # the 316M from big300i: the frozen 40M whose states its prompt reads (the checkpoint names a training path)
    env['CASMI_TEACHER'] = str(checked(SETTINGS['teacher']))
if SETTINGS.get('rescorer'):                             # a second checkpoint rescores each list's head (tools/predict_rescored_submission.py, E6)
    env['CASMI_RESCORER'] = str(checked(SETTINGS['rescorer']))
    env['CASMI_RESCORE_LAMBDA'] = str(SETTINGS['rescore_lambda'])
    env['CASMI_RESCORE_STANDARDIZE'] = SETTINGS.get('rescore_standardize', 'e6')
    env['CASMI_RESCORE_FW'] = str(SETTINGS.get('rescore_forward_weight', 0.3))
    env['CASMI_TEACHER'] = str(checked(SETTINGS['rescorer_teacher']))
# the metric keys need this RDKit; the reader's own structure keys are made with the same one
subprocess.run([sys.executable, '-c', 'from casmi.metric import require_version; require_version(); import rdkit; print("rdkit", rdkit.__version__)'], env=env, check=True)
if SETTINGS.get('db'):                                   # LOTUS U COCONUT candidates within 10 ppm (tools/db_candidates.py), written once; '@DB' in the reader options names the file
    db_json = scratch / 'db-candidates.json'
    db_started = time.time()
    subprocess.run([sys.executable, str(bundle / 'tools' / 'db_candidates.py'), '--test', str(tests[0]), '--vocabulary', str(vocabulary), '--bank', str(checked(SETTINGS['db'])), '--out', str(db_json)], env=env, check=True)
    print('db candidates written in', round(time.time() - db_started), 's', flush=True)
    SETTINGS['options'] = [str(db_json) if x == '@DB' else x for x in SETTINGS['options']]
    if SETTINGS.get('fallbacks'):
        SETTINGS['fallbacks'] = [[str(db_json) if x == '@DB' else x for x in f] for f in SETTINGS['fallbacks']]
if SETTINGS.get('library'):                              # class-1 library tier (tools/library_candidates.py): '@LIB' names its structures; any failure runs bundle B without it
    lib = SETTINGS['library']
    lib_extra, lib_hits, lib_gate = scratch / 'library-extra.json', scratch / 'library-hits.json', scratch / 'library-gate.json'
    try:
        lib_started = time.time()
        trains = list(inputs.rglob('train.parquet'))
        if len(trains) != 1: raise RuntimeError(f'expected one competition train.parquet, found {len(trains)}')
        with trains[0].open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != lib['train_sha256']: raise RuntimeError('train.parquet is not the file the library labels were built from')
        lib_gate.write_text(json.dumps(lib['gate']))
        subprocess.run([sys.executable, str(bundle / 'tools' / 'library_candidates.py'), '--test', str(tests[0]), '--train', str(trains[0]), '--labels', str(checked(lib['labels'])),
                        '--extra-out', str(lib_extra), '--hits-out', str(lib_hits), '--top', str(lib['top']), '--workers', str(lib['workers'])]
                       + (['--exclude-rows', str(checked(lib['exclude']))] if lib.get('exclude') else []), env=env, check=True, timeout=lib['timeout'])
        env['CASMI_LIBRARY_HITS'], env['CASMI_LIBRARY_GATE'] = str(lib_hits), str(lib_gate)
        lib_option = lambda x: [str(lib_extra) if y == '@LIB' else y for y in x]
        print('library candidates written in', round(time.time() - lib_started), 's', flush=True)
    except Exception as exc:
        print(f'LIBRARY FAILED ({type(exc).__name__}: {exc}): bundle B runs without it', flush=True)
        lib_option = lambda x: [y for y in x if y != '@LIB']
    SETTINGS['options'] = lib_option(SETTINGS['options'])
    if SETTINGS.get('fallbacks'):
        SETTINGS['fallbacks'] = [lib_option(f) for f in SETTINGS['fallbacks']]
def located(options):                                    # '@IN/<name>': the one attached file of that name, wherever Kaggle mounts it (the layout changed on Dec 3)
    out = []
    for x in options:
        if x.startswith('@IN/'):
            found = list(inputs.rglob(x[4:]))
            if len(found) != 1: raise RuntimeError('Attach exactly one ' + x[4:])
            x = str(found[0])
        out.append(x)
    return out
SETTINGS['options'] = located(SETTINGS['options'])
if SETTINGS.get('fallbacks'):
    SETTINGS['fallbacks'] = [located(f) for f in SETTINGS['fallbacks']]

import torch
gpus = max(1, torch.cuda.device_count())
print('python', sys.version.split()[0], 'torch', torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'unpacked in', round(time.time() - started), 's', flush=True)
tool = bundle / 'tools' / (SETTINGS.get('tool') or {'ensemble': 'predict_ensemble_submission.py', 'fusion': 'predict_fusion_submission.py'}.get(SETTINGS.get('driver'), 'predict_token_submission.py'))
import shlex
# All subprocesses (including reader calls made inside ensemble/fusion wrappers)
# inherit the same setting. Token wrapper's documented reader argv also carries it.
# Settings written before the weight existed carry none: run them exactly as built.
Z_WEIGHT = SETTINGS.get('z_weight')
if Z_WEIGHT is not None:
    env['CASMI_Z_WEIGHT'] = str(Z_WEIGHT)
    subprocess.run([sys.executable, '-c', 'from casmi.union_rank import fusion_weight; print("fusion weight", fusion_weight())'], env=env, check=True)
def weighted_options(options):
    return list(options) + (['--z-weight', str(Z_WEIGHT)] if Z_WEIGHT is not None else []) + (['--anchor', 'own', '--score-batches', 'isolated'] if SETTINGS.get('anchor_own_isolated') else [])
env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
deal = ids
if SETTINGS.get('fast_visible'):
    with open(tests[0], 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() == VISIBLE_SHA256:     # the visible train-derived dummy: check the pipeline on 2 molecules; the hidden test reads all
            deal = ids[:2]; print('visible test: fast validation on', len(deal), 'molecules', flush=True)
processes, parts = [], []
(scratch / 'receipt.py').write_text(RECEIPT)
if SETTINGS.get('fallbacks') and SETTINGS.get('driver', 'token') == 'token':
    # One Python driver a GPU: each chunk at the primary options; a failed chunk, and every molecule a finished chunk left as
    # the placeholder, is read again one molecule at a time with each fallback in turn until it has candidates.
    (scratch / 'driver.py').write_text(DRIVER)
    stop_at = deadline - 600
    for gpu in range(gpus):
        group, chunks = deal[gpu::gpus], []
        for k in range(0, len(group), SETTINGS['chunk']):
            part, out = scratch / f'test-gpu{gpu}-{k:06d}.parquet', scratch / f'part-gpu{gpu}-{k:06d}.csv'
            pq.write_table(table.filter(pc.is_in(table.column('molecule_id'), value_set=pa.array(group[k:k + SETTINGS['chunk']]))), part)
            parts.append(out)
            chunks.append(dict(k=k, test=str(part), out=str(out), molecules=[str(m) for m in group[k:k + SETTINGS['chunk']]]))
        plan = dict(command=[sys.executable, str(tool), '--checkpoint', str(checkpoint), '--vocabulary', str(vocabulary)],
                    first=['--first-pass', ' '.join(weighted_options(SETTINGS['first']))] if SETTINGS.get('first') else [],
                    options=weighted_options(SETTINGS['options']), fallbacks=[weighted_options(f) for f in SETTINGS['fallbacks']], chunks=chunks, stop_at=stop_at,
                    gpu=gpu, receipts=str(scratch / f'receipts-gpu{gpu}.jsonl'))
        (scratch / f'plan-gpu{gpu}.json').write_text(json.dumps(plan))
        log = open(work / f'gpu{gpu}.log', 'w')
        processes.append(subprocess.Popen([sys.executable, str(scratch / 'driver.py'), str(scratch / f'plan-gpu{gpu}.json')], env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)),
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        print('gpu', gpu, 'molecules', len(group), 'chunks', len(chunks), flush=True)
for gpu in range(gpus if not processes else 0):
    group, lines = deal[gpu::gpus], []
    for k in range(0, len(group), SETTINGS['chunk']):
        part, out = scratch / f'test-gpu{gpu}-{k:06d}.parquet', scratch / f'part-gpu{gpu}-{k:06d}.csv'
        pq.write_table(table.filter(pc.is_in(table.column('molecule_id'), value_set=pa.array(group[k:k + SETTINGS['chunk']]))), part)
        parts.append(out)
        if SETTINGS.get('driver') in ('ensemble', 'fusion'):   # predict_ensemble_submission.py / predict_fusion_submission.py: their own passes and fallbacks
            command = (f"{sys.executable} {tool} --test {part} --vocabulary {vocabulary} --main {checkpoint} --out {out} --work {scratch / f'work-gpu{gpu}-{k:06d}'}"
                       f" --workers {SETTINGS.get('workers', 2)}" + (' --others ' + ','.join(map(str, others)) if others else '') + ' ' + ' '.join(map(shlex.quote, SETTINGS['options'])))
        else:
            command = (f"{sys.executable} {tool} --test {part} --checkpoint {checkpoint} --vocabulary {vocabulary} --out {out}"
                       + (" --first-pass '" + ' '.join(weighted_options(SETTINGS['first'])) + "'" if SETTINGS.get('first') else '') + " -- " + ' '.join(map(shlex.quote, weighted_options(SETTINGS['options']))))
        lines.append(f"echo chunk {k} start $(date +%s); {command}; rc=$?; {sys.executable} {scratch / 'receipt.py'} {scratch / f'receipts-gpu{gpu}.jsonl'} {out} $rc chunk {gpu} {k}; "
                     f"if [ $rc -eq 0 ]; then echo chunk {k} done $(date +%s); else echo chunk {k} FAILED $(date +%s); fi")
    script = scratch / f'gpu{gpu}.sh'
    script.write_text('#!/bin/bash\n' + '\n'.join(lines) + '\n')
    log = open(work / f'gpu{gpu}.log', 'w')
    processes.append(subprocess.Popen(['bash', str(script)], env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
    print('gpu', gpu, 'molecules', len(group), 'chunks', len(lines), flush=True)
while any(p.poll() is None for p in processes) and time.time() < deadline:
    time.sleep(20)
for gpu, p in enumerate(processes):
    if p.poll() is None:
        print('deadline: stopping gpu', gpu, flush=True)
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
for gpu in range(len(processes)):
    text = open(work / f'gpu{gpu}.log').readlines()
    print(f'--- gpu{gpu} (exit {processes[gpu].returncode})'); print(''.join(l for l in text if l.startswith(('chunk', 'fallback', '{"molecules"')))[-6000:]); print(''.join(text[-4:])[-1500:], flush=True)
(scratch / 'ids.json').write_text(json.dumps(deal))     # the fast visible check merges the molecules it read
(scratch / 'merge.py').write_text(MERGE)
receipts = [str(scratch / f'receipts-gpu{gpu}.jsonl') for gpu in range(len(processes))]
# only attempts a receipt vouches for (exit 0, same sha256 now as at exit): answered fallbacks, then chunk files, then the teammate's list
result = subprocess.run([sys.executable, str(scratch / 'merge.py'), str(scratch / 'ids.json'), str(work / 'submission.csv'), str(scratch / 'merged.csv'), str(baseline or ''), *receipts], env=env)
print('merge exit', result.returncode, flush=True)
if result.returncode != 0 or not (work / 'submission.csv').exists():
    raise RuntimeError('merge failed: no submission.csv written (a molecule without a list, or an invalid file); see the gpu logs above')
if len(deal) < len(ids):     # the fast visible check: unread visible molecules get the placeholder row, the shape of the saved runs Kaggle accepted
    (scratch / 'visible-ids.json').write_text(json.dumps(ids))
    subprocess.run([sys.executable, '-c', 'import json, sys; from casmi.submission_merge import merge; print("visible placeholders", json.dumps(merge(json.load(open(sys.argv[1])), [sys.argv[2]], sys.argv[3])))',
                    str(scratch / 'visible-ids.json'), str(work / 'submission.csv'), str(scratch / 'visible.csv')], env=env, check=True)
    (work / 'submission.csv').write_bytes((scratch / 'visible.csv').read_bytes())
seconds = time.time() - started
print('total seconds', round(seconds), 'T4-seconds per molecule', round(seconds * gpus / max(1, len(deal)), 2), 'submission bytes', (work / 'submission.csv').stat().st_size, flush=True)
'''


OPTIONAL_TOOLS = ('db_candidates.py', 'predict_rescored_submission.py', 'library_candidates.py', 'predict_library_submission.py')   # packed when the commit has them; a kernel needing one checks the bundle


def missing_tools(tools, root=None, here=None):
    """Sibling modules of tools/ (or of `here`) that the packed tools import or name as a script, but that are not packed
    (they would be missing on Kaggle)."""
    import ast
    here = Path(here) if here else (root or ROOT) / 'tools'
    siblings = {p.stem for p in here.glob('*.py')}
    packed = {Path(t).stem for t in tools}
    needed = set()
    for t in tools:
        tree = ast.parse((here / t).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                needed |= {a.name.split('.')[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                needed.add(node.module.split('.')[0])
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith('.py'):
                needed.add(Path(node.value).stem)
    return sorted((needed & siblings) - packed)


ROUTER = ('keith_router.py', 'router_model.py')


def router_dataset(out, models, runtime_from='', here=None):
    """The class-3 router's dataset folder: keith_router.py, its loader router_model.py and the learned router models
    (router_model.Trees JSON, each checked to reproduce its own training predictions), plus the reader runtime
    (code.bin, vocabulary.json, the checkpoint) copied from an earlier router dataset. Nothing is uploaded."""
    import importlib.util
    here = Path(here) if here else ROOT / 'var/review/team-cv-20261123'
    out = Path(out)
    if out.exists():
        raise SystemExit(f'{out} exists: use a fresh folder (move the old one aside)')
    if missing_tools(ROUTER, here=here):
        raise SystemExit(f'the router imports {missing_tools(ROUTER, here=here)}, which would not be packed: add them to ROUTER')
    spec = importlib.util.spec_from_file_location('router_model', here / 'router_model.py')
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    checked = []
    for m in models:
        spec_ = json.loads(Path(m).read_text())
        trees = rm.Trees(spec_)
        if trees.names != rm.NAMES or not spec_.get('check'):
            raise SystemExit(f'{m}: features differ from router_model.NAMES or no check block')
        got = [trees.predict(x) for x in spec_['check']['x']]
        if max(abs(g - e) for g, e in zip(got, spec_['check']['prediction'])) > 1e-9:
            raise SystemExit(f'{m}: the packed loader does not reproduce its training predictions')
        checked.append(Path(m))
    runtime = []
    if runtime_from:
        src = Path(runtime_from)
        runtime = [src / 'code.bin', src / 'vocabulary.json', *sorted(src.glob('*.pt'))]
        if not all(p.exists() for p in runtime[:2]) or len(runtime) < 3:
            raise SystemExit(f'{src} lacks code.bin, vocabulary.json or a checkpoint')
    out.mkdir(parents=True)
    for f in ROUTER:
        shutil.copy2(here / f, out / f)
    for f in checked + runtime:
        shutil.copy2(f, out / f.name)
    files = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / 'router-manifest.json').write_text(json.dumps({'files': files}, indent=1) + '\n')
    return files


def sha256(path):
    import hashlib
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dataset(checkpoints, owner, name='v1', base='token-submission', commit='', stripped=False, teacher=''):
    import torch
    out, record = places(name, base)
    named = set()                                            # the teachers the checkpoints name (their configs hold a training path)
    for item in checkpoints:
        config = torch.load(item.split('=', 1)[1], map_location='cpu', weights_only=False, mmap=True)['config']
        if config.get('teacher'):
            named.add(config['teacher']['path'])
    if named and not teacher:
        raise SystemExit(f'the checkpoints read the states of {sorted(named)}: give it as --teacher (packed as teacher.pt, CASMI_TEACHER in the notebook)')
    if teacher and len(named) != 1:
        raise SystemExit(f'--teacher given, but the checkpoints name {sorted(named) or "no teacher"}')
    source = {}
    if teacher:                                              # the file the checkpoints were fitted with, when that path is here
        source = dict(teacher_source=str(teacher), teacher_source_sha256=sha256(teacher))
        trained = next(iter(named))
        if Path(trained).exists() and Path(trained).resolve() != Path(teacher).resolve() and sha256(trained) != source['teacher_source_sha256']:
            raise SystemExit(f'{teacher} is not the file the checkpoints were fitted with ({trained})')
    if out.exists():
        raise SystemExit(f'{out} exists: use a fresh folder (move the old one aside)')
    bundle = out.parent / 'bundle'
    shutil.rmtree(bundle, ignore_errors=True)
    (bundle / 'tools').mkdir(parents=True)
    tools = ('write_structures.py', 'predict_token_submission.py', 'predict_ensemble_submission.py', 'predict_fusion_submission.py', 'db_candidates.py', 'predict_rescored_submission.py',
             'library_candidates.py', 'predict_library_submission.py')
    if missing_tools(tools):
        raise SystemExit(f'the packed tools import or run {missing_tools(tools)}, which would not be packed: add them to `tools`')
    if commit:                                               # the code of one commit, not whatever is being edited in the checkout
        commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', commit], check=True, capture_output=True, text=True).stdout.strip()
        tools = tuple(x for x in tools if x not in OPTIONAL_TOOLS or subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{commit}:tools/{x}'], capture_output=True).returncode == 0)   # older commits predate them
        packed = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', commit, 'src/casmi', *(f'tools/{t}' for t in tools)], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
            tar.extractall(bundle / '.tree', filter='data')
        (bundle / 'source').mkdir()
        (bundle / '.tree/src/casmi').rename(bundle / 'source/casmi')
        for tool in tools:
            (bundle / '.tree/tools' / tool).rename(bundle / 'tools' / tool)
            size = int(subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-s', f'{commit}:tools/{tool}'], check=True, capture_output=True, text=True).stdout)
            if (bundle / 'tools' / tool).stat().st_size != size:
                raise SystemExit(f'{tool}: packed {(bundle / "tools" / tool).stat().st_size} bytes, the commit has {size}')
        shutil.rmtree(bundle / '.tree')
    else:
        shutil.copytree(ROOT / 'src/casmi', bundle / 'source/casmi', ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
        for tool in tools:
            shutil.copy2(ROOT / 'tools' / tool, bundle / 'tools' / tool)
    gridded = sorted(item.split('=', 1)[0] for item in checkpoints
                     if (torch.load(item.split('=', 1)[1], map_location='cpu', weights_only=False, mmap=True).get('args') or {}).get('mz_grid') not in (None, '', 'none'))
    if gridded and not (bundle / 'source/casmi/mz_grid.py').exists():     # an older reader would read them off their grid, silently
        raise SystemExit(f'{gridded} were fitted on an m/z grid (S294) and the packed code cannot read on it: pack a commit with casmi/mz_grid.py')
    shutil.copytree(ROOT / 'data/derived/wheels', bundle / 'wheels')
    files = {str(p.relative_to(bundle)): sha256(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
    (bundle / 'runtime-manifest.json').write_text(json.dumps({'files': files}, indent=1) + '\n')
    out.mkdir(parents=True)
    with tarfile.open(out / 'code.bin', 'w:gz', compresslevel=1) as tar:      # .bin: no server-side extraction
        tar.add(bundle, arcname='runtime')
    shutil.copy2(ROOT / 'var/lean/e2e-v1/vocabulary.json', out / 'vocabulary.json')
    steps = {}
    for item in checkpoints:
        short, path = item.split('=', 1)
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=stripped)
        if stripped:                                         # already without optimizer state (var/lean/class3/far1-run/strip.py): the file as it is
            if any(k != 'model' and isinstance(v, dict) and any(torch.is_tensor(x) for x in v.values()) for k, v in state.items()):
                raise SystemExit(f'{path} still holds tensors besides the model: strip it first')
            shutil.copy2(path, out / f'{short}.pt')
        else:
            torch.save({k: state[k] for k in ('config', 'args', 'model', 'step')}, out / f'{short}.pt')
        steps[f'{short}.pt'] = int(state['step'])
        del state
    if teacher:                                              # the frozen 40M without its optimizer state: what casmi.teacher_states.load reads
        state = torch.load(teacher, map_location='cpu', weights_only=False, mmap=True)
        torch.save({k: state[k] for k in ('config', 'args', 'model', 'step') if k in state}, out / 'teacher.pt')
        steps['teacher.pt'] = int(state['step'])
        del state
    digests = {p.name: sha256(p) for p in sorted(out.iterdir())}
    record.write_text(json.dumps(dict(sha256=digests, steps=steps, tools=list(tools), **source, **(dict(commit=commit) if commit else {})), indent=1) + '\n')
    (out / 'dataset-metadata.json').write_text(json.dumps({'id': f'{owner}/casmi-{base}-{name}', 'title': title(base, name), 'licenses': [{'name': 'other'}],
                                                           'description': 'Private. Token model reading: source, offline wheels, vocabulary and checkpoints for the competition notebook.'}, indent=2) + '\n')
    print(json.dumps(dict(folder=str(out), files=digests, steps=steps), indent=1))


def isolated_fallbacks(primary, fallbacks, strict=True):
    """Keep the explicitly selected merge policy across token-reader retries (strict: conflicts and fixed fusion fail).

    Beam and other search options remain independent per attempt. Read only
    the writer flags involved in donor admission, mass placement and fusion.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument('--extra', nargs='*')
    parser.add_argument('--extra-depth', type=int)
    parser.add_argument('--keep', type=int)
    parser.add_argument('--mass-ppm', type=float)
    parser.add_argument('--dedup', choices=('key', 'off'))
    parser.add_argument('--fuse', choices=('fixed', 'z'))
    parser.add_argument('--forward', action='store_true')
    defaults = dict(extra=[], extra_depth=64, keep=64, mass_ppm=0., dedup='off', fuse='z', forward=False)
    owned = {'--' + name.replace('_', '-') for name in defaults} | {
        '--anchor', '--score-batches', '--z-weight', '--write-only', '--dump-hidden'}

    def selected(options):
        for token in options:
            flag = token.split('=', 1)[0]
            if flag.startswith('--') and flag not in owned and any(k.startswith(flag) for k in owned):
                raise SystemExit(f'spell out isolated merge option {flag!r}')
        values = vars(parser.parse_known_args(options)[0])
        if strict and values.get('fuse', 'z') != 'z':
            raise SystemExit('--anchor-own-isolated requires z fusion in every read')
        return values

    declared = selected(primary)
    effective = defaults | declared
    result = []
    for options in fallbacks:
        given = selected(options)
        for name, value in given.items():
            if strict and value != effective[name]:
                raise SystemExit(f'isolated fallback --{name.replace("_", "-")}={value!r} differs '
                                 f'from primary {effective[name]!r}')
        options = list(options)
        for name, value in declared.items():
            if name in given:
                continue
            options.append('--' + name.replace('_', '-'))
            if name == 'extra':
                options.extend(value)
            elif name != 'forward':
                options.append(str(value))
        result.append(options)
    return result


def kernel(variant, checkpoint_name, options, note, hours, chunk, owner, test_dataset='', bundle='v1', base='token-submission', first='', driver='token', others='', workers=2,
           fallbacks=(), fast_visible=False, baseline='', baseline_dataset='', z_weight=PRODUCTION_Z_WEIGHT, anchor_own_isolated=False, db='', db_dataset='',
           rescorer='', rescorer_teacher='', rescorer_dataset='', rescore_lambda=0.5, rescore_standardize='e6', rescore_forward_weight=0.3,
           library='', library_dataset='', library_gate='', library_exclude='', library_top=10, library_workers=4):
    if not math.isfinite(z_weight) or z_weight < 0:
        raise SystemExit('--z-weight must be finite and nonnegative')
    if driver != 'token' and (first or fallbacks):
        raise SystemExit('builder --first-pass/--fallback are token-only; use wrapper-specific options after --')
    if anchor_own_isolated and (driver != 'token' or first):
        raise SystemExit('--anchor-own-isolated requires token driver without --first-pass (first-pass provenance is not audited)')
    if anchor_own_isolated and z_weight <= 0:
        raise SystemExit('--anchor-own-isolated requires positive --z-weight')
    # The builder owns the setting; avoid a second, possibly conflicting flag.
    # Wrapper-specific opaque strings still have the runtime conflict guard.
    fallback_options = [shlex.split(f) if anchor_own_isolated else f.split() for f in fallbacks]
    for opts in (options, first.split(), *fallback_options):
        if anchor_own_isolated and any(x.split('=', 1)[0] in ('--anchor', '--score-batches', '--write-only', '--dump-hidden') for x in opts):
            raise SystemExit('--anchor-own-isolated owns scored reader anchor/batch flags; no write-only/dump-hidden')
        if any(x == '--z-weight' or x.startswith('--z-weight=') for x in opts):
            raise SystemExit('set --z-weight on the kernel builder, before the reader -- separator')
    # A retry that drops the primary's donors or mass gate silently changes the list (PM-003), so inherit in every mode.
    fallback_options = isolated_fallbacks(options, fallback_options, strict=anchor_own_isolated)
    if bool(db) != bool(db_dataset):
        raise SystemExit('--db (a local copy of the bank, for its sha256) and --db-dataset (the private dataset that holds it) go together')
    if bool(db) != ('@DB' in options) or (db and driver != 'token'):
        raise SystemExit("--db needs the token driver and '--extra @DB' in the reader options (and '@DB' needs --db)")
    if bool(baseline) != bool(baseline_dataset):
        raise SystemExit('--baseline (a local copy of the file, for its sha256) and --baseline-dataset (the private dataset that holds it) go together')
    if variant == bundle:
        raise SystemExit(f'the notebook cannot be named {variant} like its dataset: Kaggle refuses the push (409 Conflict); pack.sh names it {variant}run')
    known = json.loads(places(bundle, base)[1].read_text())
    if db and 'db_candidates.py' not in known.get('tools', []):
        raise SystemExit(f'bundle {bundle} does not pack tools/db_candidates.py: rebuild it before using --db')
    if rescorer:
        if not (rescorer_teacher and rescorer_dataset):
            raise SystemExit('--rescorer needs --rescorer-teacher and --rescorer-dataset (local copies for their sha256, and the private dataset that holds them)')
        if driver != 'token' or not anchor_own_isolated or '--pool' not in options or first:
            raise SystemExit('--rescorer needs the token driver, --anchor-own-isolated, --pool in the reader options and no first pass')
        if 'predict_rescored_submission.py' not in known.get('tools', []):
            raise SystemExit(f'bundle {bundle} does not pack tools/predict_rescored_submission.py: rebuild it before using --rescorer')
        if not math.isfinite(rescore_lambda) or rescore_lambda < 0 or not math.isfinite(rescore_forward_weight) or rescore_forward_weight < 0:
            raise SystemExit('--rescore-lambda and --rescore-forward-weight must be finite and nonnegative')
        if rescore_standardize not in ('e6', 'consistent'):
            raise SystemExit('--rescore-standardize: e6 or consistent')
    library_settings = {}
    if library or library_dataset or library_gate or library_exclude or '@LIB' in options:
        if not (library and library_dataset and library_gate):
            raise SystemExit('--library (a local copy of library.parquet, for its sha256), --library-dataset (the private dataset that holds it) and --library-gate go together')
        if '@LIB' not in options or '--extra' not in options:
            raise SystemExit("--library needs '--extra ... @LIB' in the reader options (the library's structures join each list as supplied rows)")
        if not rescorer:
            raise SystemExit('--library is bundle C: B (--rescorer) plus the library tier')
        if not all(t in known.get('tools', []) for t in ('library_candidates.py', 'predict_library_submission.py')):
            raise SystemExit(f'bundle {bundle} does not pack tools/library_candidates.py and tools/predict_library_submission.py: rebuild it before using --library')
        gate = json.loads(Path(library_gate).read_text())
        missing = [k for k in ('features', 'mean', 'scale', 'coef', 'intercept', 't1', 't2', 'min_matched', 'min_gap', 'hi_sim', 'e6_top', 'acq_share_min') if k not in gate]
        if missing:
            raise SystemExit(f'{library_gate}: not a library gate (missing {missing})')
        from casmi.spectral_library import FEATURES
        if tuple(gate['features']) != FEATURES or not (len(gate['mean']) == len(gate['scale']) == len(gate['coef']) == len(FEATURES)):
            raise SystemExit(f'{library_gate}: its features differ from casmi.spectral_library.FEATURES')
        info = json.loads(Path(library).with_suffix('.json').read_text())          # tools/dbaug_kaggle_db.py library writes it beside the labels
        library_settings = dict(library=dict(labels=Path(library).name, gate={k: gate[k] for k in ('features', 'mean', 'scale', 'coef', 'intercept', 't1', 't2', 'min_matched', 'min_gap', 'hi_sim', 'e6_top', 'acq_share_min')},
                                             train_sha256=info['train_sha256'], top=int(library_top), workers=int(library_workers), timeout=3600,
                                             **(dict(exclude=Path(library_exclude).name) if library_exclude else {})),
                                **(dict(test_from=test_dataset.split('/')[-1]) if test_dataset else {}))
    name = f'{checkpoint_name}.pt'
    if name not in known['sha256']:
        raise SystemExit(f'{name} is not in the built dataset: {sorted(known["sha256"])}')
    extra = [f'{x}.pt' for x in others.split(',') if x]
    for x in extra:
        if x not in known['sha256']:
            raise SystemExit(f'{x} is not in the built dataset: {sorted(known["sha256"])}')
    teacher = ['teacher.pt'] if 'teacher.pt' in known['sha256'] else []
    settings = dict(variant=variant, note=note, bundle=bundle, checkpoint=name, step=known['steps'][name], z_weight=float(z_weight), **(dict(anchor_own_isolated=True) if anchor_own_isolated else {}), options=options, **(dict(first=first.split()) if first else {}), hours=float(hours), chunk=int(chunk),
                    **(dict(fallbacks=fallback_options) if fallback_options else {}), **(dict(fast_visible=True) if fast_visible else {}),
                    **(dict(driver=driver, others=extra, workers=int(workers), steps={x: known['steps'][x] for x in extra}) if driver in ('ensemble', 'fusion') else {}),
                    **(dict(teacher='teacher.pt', teacher_step=known['steps']['teacher.pt']) if teacher else {}),
                    **(dict(baseline=Path(baseline).name) if baseline else {}),
                    **(dict(db=Path(db).name) if db else {}),
                    **(dict(tool='predict_rescored_submission.py', rescorer=Path(rescorer).name, rescorer_teacher=Path(rescorer_teacher).name,
                            rescore_lambda=float(rescore_lambda), rescore_standardize=rescore_standardize, rescore_forward_weight=float(rescore_forward_weight)) if rescorer else {}),
                    **library_settings,
                    sha256={k: known['sha256'][k] for k in ('code.bin', 'vocabulary.json', name, *extra, *teacher)} | ({Path(baseline).name: sha256(baseline)} if baseline else {})
                    | ({Path(db).name: sha256(db)} if db else {})
                    | ({Path(rescorer).name: sha256(rescorer), Path(rescorer_teacher).name: sha256(rescorer_teacher)} if rescorer else {})
                    | ({Path(library).name: sha256(library)} if library else {}) | ({Path(library_exclude).name: sha256(library_exclude)} if library_exclude else {}))
    if library_settings:                                     # C runs B's tool inside tools/predict_library_submission.py
        settings['tool'] = 'predict_library_submission.py'
    source = TEMPLATE.replace('__SETTINGS__', repr(settings))
    compile(source, 'token-submission-kernel', 'exec')
    out = ROOT / 'var/kaggle' / base / f'kernel-{variant}'
    out.mkdir(parents=True, exist_ok=True)
    name_ = title(base, variant)
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'cells': [{'cell_type': 'markdown', 'metadata': {}, 'id': 'overview',
                           'source': [f'# {name_}\n', f'Token model reading, de novo: {note}. ' + ('Known structures (LOTUS U COCONUT bank) join each list as candidates.\n' if db else 'No database is opened.\n')]},
                          {'cell_type': 'code', 'metadata': {}, 'id': 'offline-inference', 'execution_count': None, 'outputs': [],
                           'source': source.strip('\n').splitlines(True)}]}
    (out / 'notebook.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    metadata = {'id': f'{owner}/casmi-{base}-{variant}', 'title': name_, 'code_file': 'notebook.ipynb', 'language': 'python',
                'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_internet': False, 'machine_shape': 'NvidiaTeslaT4',
                'dataset_sources': [f'{owner}/casmi-{base}-{bundle}'] + ([test_dataset] if test_dataset else []) + ([baseline_dataset] if baseline_dataset else []) + ([db_dataset] if db_dataset else []) + ([rescorer_dataset] if rescorer_dataset else []) + ([library_dataset] if library_dataset else []),
                'competition_sources': [] if test_dataset and not library else [COMPETITION], 'kernel_sources': []}
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n')
    (out / 'settings.json').write_text(json.dumps(settings, indent=1) + '\n')
    print(out, json.dumps(settings))


if __name__ == '__main__':
    argv = sys.argv[1:]
    options = argv[argv.index('--') + 1:] if '--' in argv else []
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='what', required=True)
    d = sub.add_parser('dataset')
    d.add_argument('--checkpoint', action='append', required=True, help='name=path, e.g. m850=/path/step-850000.pt')
    d.add_argument('--owner', default='russcore')
    d.add_argument('--name', default='v1', help='bundle name; a rebuilt bundle gets a new name and so a new private dataset')
    d.add_argument('--commit', default='', help='take src/casmi and the two tools from this commit (default: the working tree)')
    d.add_argument('--stripped', action='store_true', help='the checkpoints are already without optimizer state: copy them unchanged')
    d.add_argument('--teacher', default='', help='the frozen 40M checkpoint whose states the checkpoints read (the 316M from big300i: long7 1,200,000); packed as teacher.pt, set as CASMI_TEACHER in the notebook')
    k = sub.add_parser('kernel')
    k.add_argument('--variant', required=True)
    k.add_argument('--checkpoint-name', required=True)
    k.add_argument('--note', required=True)
    k.add_argument('--anchor-own-isolated', action='store_true', help='experimental token mode: isolated own scores; fallbacks inherit merge flags from the primary read; requires positive weight, no first pass')
    k.add_argument('--z-weight', type=float, default=PRODUCTION_Z_WEIGHT, help='forward z-score weight for every reader and union ranker (production 0.3; 1 reproduces legacy weight)')
    k.add_argument('--hours', type=float, default=8.5)
    k.add_argument('--first-pass', default='', help="reader options of a write-only first pass (tools/predict_token_submission.py --first-pass), e.g. '--joint 3 --joint-order polar --beams 512 --group 4'")
    k.add_argument('--chunk', type=int, default=100)
    k.add_argument('--driver', default='token', choices=('token', 'ensemble', 'fusion'), help='ensemble: tools/predict_ensemble_submission.py, fusion: tools/predict_fusion_submission.py, with the options after --')
    k.add_argument('--others', default='', help='with --driver ensemble: comma list of other checkpoint names in the dataset')
    k.add_argument('--workers', type=int, default=2, help='with --driver ensemble: CPU processes per GPU for the candidate edits')
    k.add_argument('--fallback', action='append', default=[], help="reader options for a failed chunk's molecules, read one at a time; repeat for each further try, e.g. '--joint 3 --beams 64 --group 1'")
    k.add_argument('--fast-visible', action='store_true', help='on the visible train-derived dummy test read only 2 molecules (a pipeline check before a submission; the hidden test reads all)')
    k.add_argument('--baseline', default='', help="a local copy of the teammate's submission.csv: fills molecules we could not answer (never the placeholder); its sha256 is checked in the notebook")
    k.add_argument('--baseline-dataset', default='', help='the private dataset that holds --baseline, attached to the notebook')
    k.add_argument('--db', default='', help="a local copy of the structure bank (tools/db_candidates.py format): written into each list as '--extra @DB' candidates; its sha256 is checked in the notebook")
    k.add_argument('--db-dataset', default='', help='the private dataset that holds --db, attached to the notebook')
    k.add_argument('--rescorer', default='', help='a local copy of a scheme-2 checkpoint that rescores the head of every list in both directions (tools/predict_rescored_submission.py, E6); its sha256 is checked in the notebook')
    k.add_argument('--rescorer-teacher', default='', help="a local copy of the teacher the rescorer reads (CASMI_TEACHER)")
    k.add_argument('--rescorer-dataset', default='', help='the private dataset that holds the rescorer and its teacher, attached to the notebook')
    k.add_argument('--rescore-lambda', type=float, default=0.5, help='z_40M + lambda z_rescorer (E6: 0.5)')
    k.add_argument('--rescore-standardize', default='e6', choices=('e6', 'consistent'), help="consistent: z_40M restandardized on the rescorer's reference rows (B')")
    k.add_argument('--rescore-forward-weight', type=float, default=0.3, help="forward weight inside z_rescorer (B': 1.5)")
    k.add_argument('--library', default='', help="a local copy of library.parquet (tools/dbaug_kaggle_db.py library: metric key and SMILES of every training row; its .json beside it names the train.parquet sha256): bundle C's class-1 library tier, '@LIB' in the reader options; its sha256 is checked in the notebook")
    k.add_argument('--library-dataset', default='', help='the private dataset that holds --library (and --library-exclude), attached to the notebook with the competition (train.parquet is the library)')
    k.add_argument('--library-gate', default='', help='the fitted two-tier gate (library-kernel-20261203/gate.json), written into the notebook settings')
    k.add_argument('--library-exclude', default='', help='screens only: a .npy of training rows left out of the library (the panel identities), in --library-dataset')
    k.add_argument('--library-top', type=int, default=10, help='library structures a molecule supplied to the reader')
    k.add_argument('--owner', default='russcore')
    k.add_argument('--bundle', default='v1', help='which built bundle the notebook attaches and checks against')
    r = sub.add_parser('router')
    r.add_argument('--out', required=True, help='a new folder for the router dataset')
    r.add_argument('--model', action='append', default=[], help='learned router JSON (detector/deploy/router-model-*.json); repeat')
    r.add_argument('--runtime-from', default='', help='an earlier router dataset whose code.bin, vocabulary.json and checkpoint are copied')
    for q in (d, k):
        q.add_argument('--base', default='token-submission', choices=BASES, help='folder under var/kaggle; also names the dataset and the notebooks')
    k.add_argument('--test-dataset', default='', help='a private dataset that holds test.parquet, in place of the competition (parity runs on panel queries; never submitted)')
    a = p.parse_args(argv[:argv.index('--')] if '--' in argv else argv)
    if a.what == 'dataset':
        dataset(a.checkpoint, a.owner, a.name, a.base, a.commit, a.stripped, a.teacher)
    elif a.what == 'router':
        print(json.dumps(router_dataset(a.out, a.model, a.runtime_from), indent=1))
    else:
        kernel(a.variant, a.checkpoint_name, options, a.note, a.hours, a.chunk, a.owner, a.test_dataset, a.bundle, a.base, a.first_pass, a.driver, a.others, a.workers, a.fallback, a.fast_visible,
               a.baseline, a.baseline_dataset, a.z_weight, a.anchor_own_isolated, a.db, a.db_dataset, a.rescorer, a.rescorer_teacher, a.rescorer_dataset, a.rescore_lambda,
               a.rescore_standardize, a.rescore_forward_weight, a.library, a.library_dataset, a.library_gate, a.library_exclude, a.library_top)
