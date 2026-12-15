#!/usr/bin/env python3
"""Our step after Keith's D9-Sub3 pipeline in the fused notebook (Dec 4-6 2026; FUSION-RETRIEVAL v4).

Derived from frozen V3 tools/fused_d9s3_step.py (SHA 4e2b6f3f8bf6503042a2aef3371e40a7bcb3c141cd1b05b40aa1487f6bb36e59).
All V4 extensions (--dark-cap alias, --big-decode-gate-ts IB-045 gated big300i B128 decode + bias-repaired
comb_bp consensus/novel-penalty fusion, and --head-only-s2p-k IB-052 pre-insert_preserve D9 head-only S2P
isomer tie-breaker) are strictly opt-in and default-OFF so flag-off matches frozen V3 bit-for-bit.

His run writes submission.csv and, with save_pool_parquet, his scored candidate pool. Per molecule his pipeline scored:
  lock   his S1 train-library lock (train_c1_max_cos >= 0.95 and train_c1_max_cos_m2 >= 0.03 on any row, plus optional
         hard_locked column or --locked-ids export of final Stage-6 hard_owner_mids): his list stays byte-identical
  judge  optional (--judge-mode off|beams1|beams128, default off): p_c3 >= --tau (score mass on his only_c3_row candidates):
         his 25 reordered by our 40M (keith_router.reorder, w 0.3), capped by --max-judged-share
  insert every other unlocked molecule: his first --protect ranks (3: ranks 4-6, INSERT-DEPTH and both Dec 4 mix reviews;
         2 = 3-5 as an option), our first 3 B' keys, his tail (cut at len(h[:25])); --r1 skips our keys already in his pool
B' = tools/predict_rescored_submission.py with the pm9b2 settings, run in chunks per GPU (--bprime-chunk) on unlocked
molecules only, with deadlock-free SIGTERM handling, full process-group cleanup even if a leader exits early,
single-molecule poison-ID retry, strict per-candidate 316M sidecar binding + expected spectrum-coverage check
(never silent unrescored 40M, partially scored molecules, or methane 'C' placeholders), and pre-replacement raw 1-25
contest contract verification. Every failure, timeout or missing input atomically restores his submission.csv unchanged
(a copy stays as submission.his.csv). A record of what fired goes to <work>/fusion-record.json.

  python fused_d9s3_step.py --submission /kaggle/working/submission.csv --pool /kaggle/working/his_pool.parquet \
      --test test.parquet --pm9 <dir with code.bin, long11.pt, vocabulary.json> --bank <npdb bank tsv> \
      --r316 <dir with ckpt.pt, teacher.pt> --fusion <dir with fuse_retrieval.py, keith_router.py> --deadline-ts T"""
import argparse
import atexit
import csv
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter
from pathlib import Path

JUDGE_WEIGHT = 0.3                  # FUSION-W: 0.3 on NP-250 (0.1 was chosen on fitted twins); B' already reads at 0.3
READER = ['--joint', 'all', '--joint-order', 'polar', '--group', '4', '--forward', '--pool', '--beams', '128', '--mass-ppm', '20',
          '--dedup', 'off', '--z-weight', '0.3', '--anchor', 'own', '--score-batches', 'isolated']
JUDGE_READER_BEAMS1 = ['--joint', 'all', '--joint-order', 'polar', '--group', '4', '--forward', '--pool', '--beams', '1', '--mass-ppm', '20',
                       '--dedup', 'off', '--z-weight', '0.3', '--anchor', 'off', '--score-batches', 'mixed']
POISON_RE = re.compile(r'ValueError:\s+([^\s:]+):\s+(?:anchor own|nonfinite |invalid forward coverage)')
GPU_TAG_RE = re.compile(r'^bprime-(\d+)(?:-c\d+(?:r\d+)?)?$')

_PROC_LOCK = threading.Lock()
_ACTIVE_PROCS = set()
_STOP_EVENT = threading.Event()
_STOP_SIGNUM = 0


def _atomic_copy(src, dst):
    """Atomically replace `dst` with a copy of `src` via a temp file in `dst.parent`."""
    src, dst = Path(src), Path(dst)
    tmp = dst.with_name(dst.name + f'.restore.{os.getpid()}.tmp')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def _load_locked_ids(path):
    """Load optional external locked molecule IDs (JSON list/dict or newline-delimited txt)."""
    if not path:
        return set()
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f'missing --locked-ids file: {path}')
    txt = p.read_text(encoding='utf-8').strip()
    if not txt:
        return set()
    if p.suffix.lower() == '.json' or txt[0] in '[{':
        obj = json.loads(txt)
        if isinstance(obj, dict):
            if 'locked_ids' in obj:
                obj = obj['locked_ids']
            elif 'hard_owner_mids' in obj:
                obj = obj['hard_owner_mids']
            else:
                raise RuntimeError(f'unrecognized --locked-ids dict schema in {path}')
        if not isinstance(obj, list):
            raise RuntimeError(f'--locked-ids JSON must resolve to a list in {path}')
        return {str(x).strip() for x in obj if str(x).strip()}
    return {line.strip() for line in txt.splitlines() if line.strip() and not line.lstrip().startswith('#')}


def signals_of(pool_path, score_scale='auto', locked_ids=None):
    """{mid: dict(lock, p_c3, keys, mass_kind, neg_frac, hard_locked_col)} from his scored pool.

    score_scale:
      'raw':     non-negative scores clipped at 0 (D9-Sub3: 0..2.5); neg_frac recorded for judge safety.
      'sigmoid': logit scores mapped via sigmoid.
      'auto':    raw unless >5% of finite scores are negative or the 5th percentile < -0.05 (prevents a single
                 negative outlier from flipping the whole table to sigmoid).
    """
    import numpy as np
    import pandas as pd
    cols = ['molecule_id', 'v13_key', 'final_score', 'only_c3_row', 'train_c1_max_cos', 'train_c1_max_cos_m2']
    p = pd.read_parquet(pool_path)
    miss = [c for c in cols if c not in p.columns]
    if miss:
        raise RuntimeError(f'his pool lacks {miss}')
    s = pd.to_numeric(p['final_score'], errors='coerce').to_numpy(np.float64)
    fin = np.isfinite(s)
    neg_frac = float((s[fin] < -1e-6).mean()) if fin.any() else 0.0
    if score_scale == 'raw':
        raw = True
    elif score_scale == 'sigmoid':
        raw = False
    elif score_scale == 'auto':
        raw = bool(fin.any()) and neg_frac <= 0.05 and float(np.quantile(s[fin], 0.05)) >= -0.05
    else:
        raise ValueError(f'unknown score_scale: {score_scale}')
    mass = np.where(fin, np.clip(s, 0.0, None) if raw else 1.0 / (1.0 + np.exp(-np.clip(s, -50.0, 50.0))), 0.0)
    base_lock = (
        (pd.to_numeric(p['train_c1_max_cos'], errors='coerce').fillna(0) >= 0.95)
        & (pd.to_numeric(p['train_c1_max_cos_m2'], errors='coerce').fillna(0) >= 0.03)
    )
    has_hard_col = 'hard_locked' in p.columns
    if has_hard_col:
        hl = p['hard_locked']
        if hl.dtype == bool:
            hard_mask = hl.fillna(False).to_numpy(bool)
        else:
            def _to_bool(v):
                if isinstance(v, bool):
                    return v
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return False
                if isinstance(v, (int, float)):
                    return v != 0
                return str(v).strip().lower() in ('1', 'true', 'yes', 't')
            hard_mask = np.asarray([_to_bool(v) for v in hl.tolist()], dtype=bool)
        base_lock = base_lock | hard_mask
    ext_locked = {str(x) for x in (locked_ids or ())}
    has_smiles = 'smiles' in p.columns
    spec_cols = [c for c in ('moe_prob_t07', 'struct10_mean_z', 'neural_mean_z', 'fam_mean_z') if c in p.columns]
    has_extlib_cols = ('extlib_exact_max_cos' in p.columns) and ('extlib_clean_m2' in p.columns)
    c3_raw = pd.to_numeric(p['only_c3_row'], errors='coerce').to_numpy(np.float64)
    c3_valid = np.isfinite(c3_raw) & ((c3_raw == 0.0) | (c3_raw == 1.0))
    assign_kw = dict(_mass=mass, _c3=(np.isfinite(c3_raw) & (c3_raw == 1.0)), _c3_ok=c3_valid,
                     _lock=base_lock, _raw_s=s, _fin=fin)
    for sc in spec_cols:
        assign_kw[f'_sp_{sc}'] = pd.to_numeric(p[sc], errors='coerce').to_numpy(np.float64)
    if has_extlib_cols:
        assign_kw['_ext_cos'] = pd.to_numeric(p['extlib_exact_max_cos'], errors='coerce').to_numpy(np.float64)
        assign_kw['_ext_m2'] = pd.to_numeric(p['extlib_clean_m2'], errors='coerce').to_numpy(np.float64)
    p = p.assign(**assign_kw)
    out = {}
    for m, g in p.groupby('molecule_id', sort=False):
        ms = str(m)
        tot = float(g['_mass'].sum())
        rs = g['_raw_s'].to_numpy(np.float64)
        rf = g['_fin'].to_numpy(bool)
        fin_s = np.sort(rs[rf])[::-1] if rf.any() else np.zeros(0, dtype=np.float64)
        top_sc = float(fin_s[0]) if len(fin_s) >= 1 else None
        margin_sc = float(fin_s[0] - fin_s[1]) if len(fin_s) >= 2 else None
        sd25 = float(np.std(fin_s[:25])) if len(fin_s) >= 2 else 0.0
        zgap12 = float((fin_s[0] - fin_s[1]) / sd25) if (len(fin_s) >= 2 and sd25 > 1e-8) else None
        s_by_smi = {}
        c3_by_smi = {}
        spec_by_smi = {sc: {} for sc in spec_cols}
        ext_by_smi = {}
        ambig_smi = set()
        invalid_c3_smi = set()
        if has_smiles:
            smis_l = g['smiles'].tolist()
            rs_l = rs.tolist()
            rf_l = rf.tolist()
            c3_l = g['_c3'].tolist()
            c3ok_l = g['_c3_ok'].tolist()
            sp_lists = {sc: g[f'_sp_{sc}'].tolist() for sc in spec_cols}
            ec_l = g['_ext_cos'].tolist() if has_extlib_cols else None
            em_l = g['_ext_m2'].tolist() if has_extlib_cols else None
            sig_tup = {}
            for idx_r, (smi_v, sc_v, ok_v, c3_v, c3ok_v) in enumerate(zip(smis_l, rs_l, rf_l, c3_l, c3ok_l)):
                if not ok_v or not isinstance(smi_v, str) or not smi_v:
                    continue
                fsc = float(sc_v)
                c3_i = 1 if bool(c3_v) else 0
                c3_ok_b = bool(c3ok_v)
                sp_vals = tuple(
                    (float(sp_lists[sc][idx_r]) if math.isfinite(float(sp_lists[sc][idx_r])) else None)
                    for sc in spec_cols
                )
                if has_extlib_cols:
                    ec_v = float(ec_l[idx_r])
                    em_v = float(em_l[idx_r])
                    ext_t = (ec_v if math.isfinite(ec_v) else None, em_v if math.isfinite(em_v) else None)
                else:
                    ext_t = None
                row_sig = (c3_ok_b, c3_i, ext_t, sp_vals)
                prev = s_by_smi.get(smi_v)
                if prev is None or fsc > prev:
                    s_by_smi[smi_v] = fsc
                    c3_by_smi[smi_v] = c3_i
                    for sc, sv_i in zip(spec_cols, sp_vals):
                        spec_by_smi[sc][smi_v] = sv_i
                    if has_extlib_cols:
                        ext_by_smi[smi_v] = ext_t
                    sig_tup[smi_v] = row_sig
                    ambig_smi.discard(smi_v)
                    if c3_ok_b:
                        invalid_c3_smi.discard(smi_v)
                    else:
                        invalid_c3_smi.add(smi_v)
                elif fsc == prev and sig_tup.get(smi_v) != row_sig:
                    ambig_smi.add(smi_v)
        out[ms] = dict(lock=bool(g['_lock'].any()) or (ms in ext_locked),
                       p_c3=float(g.loc[g['_c3'], '_mass'].sum() / tot) if tot > 0 else None,
                       top_score=top_sc,
                       margin=margin_sc,
                       z_gap12=zgap12,
                       scores_by_smi=s_by_smi,
                       c3_by_smi=c3_by_smi,
                       spec_by_smi=spec_by_smi,
                       ext_by_smi=ext_by_smi,
                       has_extlib_cols=has_extlib_cols,
                       dual_cols_present=list(spec_cols),
                       ambig_smi=ambig_smi,
                       invalid_c3_smi=invalid_c3_smi,
                       keys=sorted(set(g['v13_key'].astype(str))),
                       mass_kind='raw' if raw else 'sigmoid',
                       neg_frac=round(neg_frac, 6),
                       hard_locked_col=has_hard_col)
    return out


def _kill_proc_group(p, grace=2.0):
    """Terminate a child process and its ENTIRE process group (even if the leader already exited) so no orphans survive."""
    if p is None:
        return
    pgid = p.pid
    # Always signal the process group even if p.poll() is not None: a leader can exit leaving living grandchildren.
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        try:
            p.wait(timeout=1)
        except Exception:
            pass
        return
    except Exception:
        try:
            p.terminate()
        except Exception:
            pass
    if grace and grace > 0:
        end = time.monotonic() + grace
        while time.monotonic() < end:
            if p.poll() is None:
                try:
                    p.wait(timeout=min(0.2, max(0.05, end - time.monotonic())))
                except Exception:
                    pass
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            except Exception:
                break
            time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    try:
        p.wait(timeout=15)
    except Exception:
        pass


def _cleanup_active_procs(grace=1.0):
    """Kill every tracked child process group (safe to call from supervisor thread / atexit; never from signal handler)."""
    with _PROC_LOCK:
        procs = list(_ACTIVE_PROCS)
    for p in procs:
        _kill_proc_group(p, grace=grace)


atexit.register(_cleanup_active_procs)


def _parse_rescore_summary(log_path):
    """Return the last JSON summary line containing 'rescored' from a B' log, or None."""
    if not log_path.is_file():
        return None
    for line in reversed(log_path.read_text(errors='ignore').splitlines()):
        line = line.strip()
        if not line.startswith('{') or '"rescored"' not in line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and 'rescored' in obj:
                return obj
        except Exception:
            continue
    return None


def _verified_rescore_mask(entry, expected_acqs=None):
    """Return boolean mask of candidates with verified finite, full-coverage 316M scores, or None if molecule failed.

    Prefers `entry['spectra']` (the exact scorable spectrum count written by `write_structures.py --score-pool`
    after `block(s) is not None` filtering) so molecules with an unusable spectrum are not dropped, while still
    requiring `1 <= spectra <= expected_acqs` when `expected_acqs` is supplied. Falls back to `expected_acqs`
    when `'spectra'` is absent from legacy JSON.
    """
    import numpy as np
    if not isinstance(entry, dict) or not entry.get('total'):
        return None
    t = entry['total']
    f_raw = entry.get('forward')
    if not isinstance(f_raw, list) or len(f_raw) != len(t):
        return None
    told_raw = entry.get('told')
    seen_raw = entry.get('seen')
    if not isinstance(told_raw, list) or not isinstance(seen_raw, list) or len(told_raw) != len(t) or len(seen_raw) != len(t):
        return None
    ok_t = np.asarray([x is not None and math.isfinite(float(x)) for x in t], bool)
    ok_f = np.asarray([x is not None and math.isfinite(float(x)) for x in f_raw], bool)
    ok = ok_t & ok_f
    if not ok.any():
        return None
    told = np.asarray([int(x) if x is not None else 0 for x in told_raw], int)
    seen = np.asarray([int(x) if x is not None else 0 for x in seen_raw], int)
    spec_raw = entry.get('spectra')
    if spec_raw is not None:
        try:
            spec_n = int(spec_raw)
        except Exception:
            return None
        if spec_n <= 0:
            return None
        if expected_acqs is not None and int(expected_acqs) > 0 and spec_n > int(expected_acqs):
            return None
        req_t = req_s = spec_n
    elif expected_acqs is not None and int(expected_acqs) > 0:
        req_t = req_s = int(expected_acqs)
    else:
        req_t = int(told[ok].max())
        req_s = int(seen[ok].max())
    if req_t <= 0 or req_s <= 0:
        return None
    whole = ok & (told == req_t) & (seen == req_s)
    n_whole = int(whole.sum())
    if len(t) == 1 and n_whole == 1:
        return whole
    if n_whole < 2:
        return None
    tot = np.asarray([float(x) if ok_t[i] else 0.0 for i, x in enumerate(t)], float)
    fwd = np.asarray([float(x) if ok_f[i] else 0.0 for i, x in enumerate(f_raw)], float)
    if not (tot[whole].std() > 0.0 or fwd[whole].std() > 0.0):
        return None
    return whole


def _has_real_rescore(entry, expected_acqs=None):
    """True iff 316M rescorer output `entry` for one molecule has verified finite scores."""
    return _verified_rescore_mask(entry, expected_acqs=expected_acqs) is not None


def is_rescored_bprime(out, require_pool=False):
    """True iff `out` produced a completed 316M-rescored B' CSV (never a silent unrescored 40M fallback)."""
    base = Path(str(out))
    csv_path = Path(str(base) + '.csv')
    rescored_path = Path(str(base) + '.csv.rescored.json')
    pool_path = Path(str(base) + '.csv.rescore-pool.json')
    log_path = Path(str(base) + '.log')
    if not csv_path.is_file() or not rescored_path.is_file():
        return False
    if require_pool:
        if not pool_path.is_file() or not log_path.is_file():
            return False
    if log_path.is_file():
        txt = log_path.read_text(errors='ignore')
        if 'RESCORE FAILED' in txt:
            return False
        summary = _parse_rescore_summary(log_path)
        if require_pool and summary is None:
            return False
        if summary is not None and int(summary.get('rescored', 0)) <= 0:
            return False
    return True


def load_rescored_bprime(out, require_pool=False, expected_acqs=None):
    """Load verified per-molecule 316M-rescored B' lists from chunk `out`.

    Returns (ours_dict, stats_dict). Molecules absent from `.csv.rescored.json`, with partial/degenerate/NaN
    316M rescorer scores, or with placeholder-only ['C'] rows are dropped individually. When `.csv.rescore-pool.json`
    is present (or `require_pool=True`), every retained candidate SMILES must bind directly to a verified finite
    full-coverage entry in `.csv.rescore-pool.json` + `.csv.rescored.json` (and match `expected_acqs[m]` when
    supplied), dropping unverified/tail/NaN candidates per candidate.
    """
    stats = dict(accepted=0, dropped_unrescored=0, dropped_placeholder=0, dropped_unverified_cands=0)
    if not is_rescored_bprime(out, require_pool=require_pool):
        return {}, stats
    base = Path(str(out))
    csv_path = Path(str(base) + '.csv')
    rescored_path = Path(str(base) + '.csv.rescored.json')
    pool_path = Path(str(base) + '.csv.rescore-pool.json')
    try:
        raw_res = json.loads(rescored_path.read_text())
        got = raw_res.get('molecules') if isinstance(raw_res, dict) else None
        if not isinstance(got, dict):
            return {}, stats
    except Exception:
        return {}, stats
    pool_map = None
    if pool_path.is_file():
        try:
            raw_pool = json.loads(pool_path.read_text())
            if not isinstance(raw_pool, dict):
                return {}, stats
            if 'molecules' in raw_pool:
                pool_map = raw_pool['molecules']
            else:
                pool_map = raw_pool
            if not isinstance(pool_map, dict):
                return {}, stats
        except Exception:
            return {}, stats
    elif require_pool:
        return {}, stats
    ours = {}
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            m = str(r['molecule_id'])
            smiles = [s for s in (r.get('smiles') or '').split(';') if s]
            if not smiles or smiles == ['C']:
                stats['dropped_placeholder'] += 1
                continue
            exp_n = expected_acqs.get(m) if expected_acqs else None
            mask = _verified_rescore_mask(got.get(m), expected_acqs=exp_n)
            if mask is None:
                stats['dropped_unrescored'] += 1
                continue
            if pool_map is not None:
                pe = pool_map.get(m)
                pool_smiles = pe.get('smiles') if isinstance(pe, dict) else None
                if not isinstance(pool_smiles, list) or len(pool_smiles) != len(mask):
                    stats['dropped_unrescored'] += 1
                    continue
                verified_set = {s for s, ok_i in zip(pool_smiles, mask) if ok_i}
                filtered = [s for s in smiles if s in verified_set]
                stats['dropped_unverified_cands'] += len(smiles) - len(filtered)
                if not filtered:
                    stats['dropped_unrescored'] += 1
                    continue
                smiles = filtered
            ours[m] = smiles
            stats['accepted'] += 1
    return ours, stats


def _extract_poison_id(log_path, chunk_mids):
    """If a chunk failed from a single molecule's `anchor own`/nonfinite ValueError, return that molecule_id."""
    if not log_path.is_file():
        return None
    mset = set(chunk_mids)
    for m in POISON_RE.findall(log_path.read_text(errors='ignore')):
        if m in mset:
            return m
    return None


def _run_one_part(cmd, env, log_path, timeout):
    """Run one subprocess in its own process group; kill the whole group on timeout or cancellation signal."""
    with _PROC_LOCK:
        if _STOP_EVENT.is_set():
            return -15
        log = open(log_path, 'w')
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        _ACTIVE_PROCS.add(p)
    end_mono = time.monotonic() + max(1.0, float(timeout))
    try:
        while True:
            rc = p.poll()
            if rc is not None:
                return rc
            if _STOP_EVENT.is_set() or time.monotonic() >= end_mono:
                _kill_proc_group(p, grace=1.5)
                return p.returncode if p.returncode is not None else -15
            time.sleep(min(0.2, max(0.02, end_mono - time.monotonic())))
    except BaseException:
        _kill_proc_group(p, grace=1.0)
        raise
    finally:
        # Always reap any surviving grandchildren in the process group even after normal/crash leader exit
        _kill_proc_group(p, grace=0)
        with _PROC_LOCK:
            _ACTIVE_PROCS.discard(p)
        log.close()


def run_parts(cmd_of, mids, test, work, gpus, timeout, env, tag):
    """Split `mids` over the GPUs, one subprocess each (in its own process group); returns only parts that exited 0."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(test)
    procs, outs = [], []
    for g in range(gpus):
        part = mids[g::gpus]
        if not part or _STOP_EVENT.is_set():
            continue
        q = work / f'{tag}-q{g}.parquet'
        pq.write_table(table.filter(pc.is_in(table.column('molecule_id'), value_set=pa.array(part))), q)
        out = work / f'{tag}-{g}'
        with _PROC_LOCK:
            if _STOP_EVENT.is_set():
                break
            log = open(work / f'{tag}-{g}.log', 'w')
            p = subprocess.Popen(cmd_of(q, out), env=dict(env, CUDA_VISIBLE_DEVICES=str(g)),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            _ACTIVE_PROCS.add(p)
        procs.append((p, out, log))
    end_mono = time.monotonic() + max(1.0, float(timeout))
    try:
        while procs:
            still = []
            for p, out, log in procs:
                rc = p.poll()
                if rc is not None:
                    _kill_proc_group(p, grace=0)
                    with _PROC_LOCK:
                        _ACTIVE_PROCS.discard(p)
                    log.close()
                    if rc == 0:
                        outs.append(out)
                elif _STOP_EVENT.is_set() or time.monotonic() >= end_mono:
                    _kill_proc_group(p, grace=1.5)
                    with _PROC_LOCK:
                        _ACTIVE_PROCS.discard(p)
                    log.close()
                else:
                    still.append((p, out, log))
            procs = still
            if procs:
                time.sleep(0.2)
    except BaseException:
        for p, _, log in procs:
            _kill_proc_group(p, grace=1.0)
            with _PROC_LOCK:
                _ACTIVE_PROCS.discard(p)
            log.close()
        raise
    return outs


def run_chunked_parts(cmd_of, mids, test, work, gpus, deadline_ts, env, tag, chunk_size=50, min_launch_sec=None,
                      chunk_timeout_sec=None, require_pool=False):
    """Run `mids` in chunks across `gpus` worker threads against `deadline_ts` (tracked monotonically).

    Uses actual chunk-size-aware launch floors and per-chunk timeouts so one hung chunk never starves a GPU's
    queue. When tight on remaining time (auto mode), each free GPU shrinks ONLY its own popped chunk without
    wiping out other idle GPUs' queue slices, and records skipped molecule IDs. On poison-ID ValueError,
    drops the single failing molecule and retries up to 3 times. Returns (good_outs, info_dict).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    deadline_mono = time.monotonic() + (float(deadline_ts) - time.time())
    table = pq.read_table(test)
    for old in list(work.glob(f'{tag}-*.csv')) + list(work.glob(f'{tag}-*.log')) + list(work.glob(f'{tag}-*.json')):
        old.unlink(missing_ok=True)
    pinned_mode = (chunk_size <= 0 or len(mids) <= max(1, gpus) * 2)
    if pinned_mode:
        chunks = [mids[g::gpus] for g in range(gpus) if mids[g::gpus]]
        per_gpu_q = {g: [(g, mids[g::gpus], False)] for g in range(gpus) if mids[g::gpus]}
        queue = []
    else:
        chunks = [mids[i:i + chunk_size] for i in range(0, len(mids), chunk_size)]
        per_gpu_q = {}
        queue = [(ci, part, False) for ci, part in enumerate(chunks)]
    next_ci = [len(chunks)]
    lock = threading.Lock()
    outs = []
    info = dict(chunks_total=len(chunks), chunks_ok=0, chunks_failed=0, rescore_failed=0,
                chunks_skipped_deadline=0, chunks_shrunk=0, dropped_mols=[], skipped_mols=[], worker_errors=[])

    def _need_launch(n_mols):
        if min_launch_sec is not None:
            return float(min_launch_sec)
        return min(900.0, max(60.0, n_mols * 18.0)) if n_mols >= 4 else 60.0

    def _chunk_timeout(n_mols):
        if chunk_timeout_sec is not None:
            return float(chunk_timeout_sec)
        return max(300.0, max(1, n_mols) * 36.0)

    def worker(g):
        try:
            while not _STOP_EVENT.is_set():
                with lock:
                    if pinned_mode:
                        gq = per_gpu_q.get(g)
                        if not gq:
                            return
                        ci, part, was_shrunk = gq.pop(0)
                    else:
                        if not queue:
                            return
                        ci, part, was_shrunk = queue.pop(0)
                    now_left = deadline_mono - time.monotonic()
                    need_l = _need_launch(len(part))
                    if now_left < need_l:
                        if min_launch_sec is None and now_left >= 90.0:
                            fit_n = max(1, min(len(part), int((now_left - 45.0) / 18.0)))
                            if fit_n < len(part):
                                tail = part[fit_n:]
                                if (not pinned_mode) and gpus > 1 and (not was_shrunk) and len(queue) == 0:
                                    # Hand shrunk remainder once to an idle peer GPU instead of discarding it
                                    rem_ci = next_ci[0]
                                    next_ci[0] += 1
                                    queue.append((rem_ci, tail, True))
                                else:
                                    info['skipped_mols'].extend(tail)
                                part = part[:fit_n]
                                info['chunks_shrunk'] += 1
                        else:
                            info['chunks_skipped_deadline'] += 1
                            info['skipped_mols'].extend(part)
                            continue
                sub_part = list(part)
                for attempt in range(4):
                    if _STOP_EVENT.is_set():
                        return
                    min_after_stage = max(30.0, min(120.0, len(sub_part) * 10.0)) if min_launch_sec is None else 30.0
                    if deadline_mono - time.monotonic() < min_after_stage:
                        with lock:
                            info['chunks_skipped_deadline'] += 1
                            info['skipped_mols'].extend(sub_part)
                        break
                    suffix = '' if attempt == 0 else f'r{attempt}'
                    q = work / f'{tag}-q{g}-c{ci}{suffix}.parquet'
                    with lock:
                        sub_tbl = table.filter(pc.is_in(table.column('molecule_id'), value_set=pa.array(sub_part)))
                        pq.write_table(sub_tbl, q)
                    left = deadline_mono - time.monotonic()
                    if left < min_after_stage or _STOP_EVENT.is_set():
                        with lock:
                            info['chunks_skipped_deadline'] += 1
                            info['skipped_mols'].extend(sub_part)
                        break
                    out = work / f'{tag}-{g}-c{ci}{suffix}'
                    log_path = work / f'{tag}-{g}-c{ci}{suffix}.log'
                    rc = _run_one_part(cmd_of(q, out), dict(env, CUDA_VISIBLE_DEVICES=str(g)), log_path,
                                       min(left, _chunk_timeout(len(sub_part))))
                    if rc == 0:
                        if tag == 'bprime' and not is_rescored_bprime(out, require_pool=require_pool):
                            with lock:
                                info['rescore_failed'] += 1
                            break
                        with lock:
                            outs.append(out)
                            info['chunks_ok'] += 1
                        break
                    poison = _extract_poison_id(log_path, sub_part) if attempt < 3 and len(sub_part) > 1 else None
                    if poison is not None:
                        # Remove stale failed-attempt CSV/sidecars so recovered retries don't trip unrescored_chunks
                        for ext in ('.csv', '.csv.rescored.json', '.csv.rescore-pool.json'):
                            Path(str(out) + ext).unlink(missing_ok=True)
                        sub_part = [m for m in sub_part if m != poison]
                        with lock:
                            info['dropped_mols'].append(poison)
                        continue
                    with lock:
                        info['chunks_failed'] += 1
                    break
        except Exception as exc:
            with lock:
                info['worker_errors'].append(f'gpu{g}: {type(exc).__name__}: {str(exc)[:160]}')

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(outs, key=lambda p: p.name), info


def select_judged(unlocked, sig, tau, max_judged_share=0.30):
    """Select unlocked molecules with p_c3 >= tau; cap share at max_judged_share by raising effective tau."""
    cands = [(m, sig[m]['p_c3']) for m in unlocked if sig[m]['p_c3'] is not None]
    above = [(m, p) for m, p in cands if p >= tau]
    eff_tau = tau
    capped = False
    max_n = int(math.floor(len(unlocked) * max_judged_share)) if (max_judged_share and unlocked) else len(unlocked)
    if max_judged_share and len(above) > max_n and max_n >= 0:
        above.sort(key=lambda x: (-x[1], x[0]))
        above = above[:max_n]
        eff_tau = round(float(above[-1][1]), 6) if above else 1.0
        capped = True
    return [m for m, _ in above], eff_tau, capped


def fuse_one_molecule(h, ours_m, re_, sig_m, key, opts):
    """Fuse one unlocked molecule, preserving raw protected ranks 1..protect and exact filtered length len(h)."""
    from fuse_retrieval import fuse
    head = list(h[:25])
    tail = list(h[25:])
    protect = int(opts.get('protect', 3))
    judge_active = opts.get('judge_tau') is not None and re_ is not None
    new = fuse(head, ours_m, dict(p_c3=sig_m['p_c3'], anchor=0, c1_anchor=0), key, opts, re_)
    if not judge_active and protect > 0 and len(head) >= protect and new[:protect] != head[:protect]:
        taken = {key(x) for x in head[:protect]} - {None}
        skip = opts.get('skip')
        picks = []
        for s in ours_m:
            k = key(s)
            if k is None or k in taken or (skip is not None and skip(s)):
                continue
            taken.add(k)
            picks.append(s)
            if len(picks) == int(opts.get('insert_n', 3)):
                break
        rest = []
        for s in head[protect:]:
            k = key(s)
            if k is not None and k in taken:
                continue
            if k is not None:
                taken.add(k)
            rest.append(s)
        new = list(head[:protect]) + picks + rest
    if len(new) < len(head):
        seen = {key(x) for x in new} - {None}
        new = list(new)
        for x in head:
            if len(new) >= len(head):
                break
            k = key(x)
            if x in new or (k is not None and k in seen):
                continue
            if k is not None:
                seen.add(k)
            new.append(x)
    if len(new) < len(head):
        new = list(new) + [x for x in head if x not in new][:len(head) - len(new)]
    new = list(new[:len(head)]) + tail
    if not new or len(new) != len(h):
        return list(h), True
    return new, False


def _exact_int_count(v):
    """Return exact integer value for non-bool integral numbers/strings, or None on fractional/invalid inputs."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return int(v)
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    iv = int(round(fv))
    if abs(fv - float(iv)) > 1e-9:
        return None
    return iv


def parse_blend_scores_strict(pool_entry, score_entry, expected_acqs=None):
    """Exact-string `{smiles: (total_per_spec, fwd_per_spec)}` for verified full-coverage rows only.

    Requires `score_entry['spectra']` to be a positive exact integer (rejecting bools/fractional counts)
    equal to `expected_acqs` when `expected_acqs` is given, and keeps ONLY candidates with exact integral
    `told == seen == spectra` and finite scores. Never falls back to observed maxima below declared spectra.
    """
    if not isinstance(pool_entry, dict) or not isinstance(score_entry, dict):
        return {}, 0
    psmis = pool_entry.get('smiles') or []
    tot = score_entry.get('total') or []
    fwd = score_entry.get('forward') or []
    told = score_entry.get('told') or []
    seen = score_entry.get('seen') or []
    if not (len(psmis) == len(tot) == len(fwd) == len(told) == len(seen) > 0):
        return {}, len(psmis)
    req = _exact_int_count(score_entry.get('spectra'))
    if req is None or req <= 0:
        return {}, len(psmis)
    if expected_acqs is not None:
        exp_i = _exact_int_count(expected_acqs)
        if exp_i is None or (exp_i > 0 and req != exp_i):
            return {}, len(psmis)
    out = {}
    oov = 0
    for s, t, f, tl, sn in zip(psmis, tot, fwd, told, seen):
        if not isinstance(s, str) or not s:
            oov += 1
            continue
        if t is None or f is None or isinstance(t, bool) or isinstance(f, bool):
            oov += 1
            continue
        tli = _exact_int_count(tl)
        sni = _exact_int_count(sn)
        if tli is None or sni is None:
            oov += 1
            continue
        try:
            tf, ff = float(t), float(f)
        except (TypeError, ValueError):
            oov += 1
            continue
        if not (math.isfinite(tf) and math.isfinite(ff)) or tli != req or sni != req:
            oov += 1
            continue
        out[s] = (tf / req, ff / req)
    return out, oov


def _dual_z_frozen_ref(tots, fwds, ref_n, fw=1.5, sd_floor_t=0.0, sd_floor_f=0.0, clip_z=0.0):
    """Standardize `(tots, fwds)` strictly using `[:ref_n]` (D9 head) mean/std; None if degenerate."""
    import numpy as np
    rt, rf = tots[:ref_n], fwds[:ref_n]
    if ref_n < 2 or not (np.all(np.isfinite(rt)) and np.all(np.isfinite(rf))):
        return None
    st = max(float(np.std(rt)), float(sd_floor_t))
    sf = max(float(np.std(rf)), float(sd_floor_f))
    if st < 1e-6 or sf < 1e-6:
        return None
    zt = (tots - float(np.mean(rt))) / st
    zf = (fwds - float(np.mean(rf))) / sf
    z = (zt + float(fw) * zf) / (1.0 + float(fw)) if fw > 0.0 else zt
    if clip_z and float(clip_z) > 0.0:
        z = np.clip(z, -float(clip_z), float(clip_z))
    return z


def _exact_d9_head_scores(head, sig_m):
    """Exact-string D9 `final_score` array for every candidate in `head`, or None if any row is missing/non-finite."""
    smap = (sig_m or {}).get('scores_by_smi') or {}
    vals = []
    for s in head:
        v = smap.get(s)
        if v is None or not math.isfinite(float(v)):
            return None
        vals.append(float(v))
    return vals


def _fuse_insert_preserve(h, b, key, protect=3, insert_n=3):
    """Insert up to `insert_n` novel distinct keys from `b` after raw `h[:protect]`, preserving length & duplicates."""
    if not b:
        return list(h)
    head = list(h[:25])
    tail = list(h[25:])
    p = min(max(0, int(protect)), len(head))
    taken = {key(x) for x in head[:p]} - {None}
    picks = []
    for s in b:
        k = key(s)
        if k is None or k in taken:
            continue
        taken.add(k)
        picks.append(s)
        if len(picks) == int(insert_n):
            break
    if not picks:
        return list(h)
    rest = []
    for s in head[p:]:
        k = key(s)
        if k is not None and k in taken:
            continue
        if k is not None:
            taken.add(k)
        rest.append(s)
    new = (list(head[:p]) + picks + rest)[:len(head)]
    if len(new) < len(head):
        seen_k = {key(x) for x in new} - {None}
        new += [x for x in head if key(x) not in seen_k and x not in new][:len(head) - len(new)]
    if len(new) < len(head):
        ch, cn = Counter(head), Counter(new)
        for x in head:
            if len(new) == len(head):
                break
            if cn[x] < ch[x]:
                new.append(x)
                cn[x] += 1
    return (new + tail) if len(new) == len(head) else list(h)


def blend_soft_reorder_d9(h, sig_m, by_smi, lam, fw=1.5, protect_r1=False,
                          sd_floor_t=0.0, sd_floor_f=0.0, clip_z=0.0):
    """Fail-closed source-blind soft reranking of D9 top-25; exact `(list(h), False)` on `lam==0` or incomplete coverage."""
    import numpy as np
    head = list(h[:25])
    tail = list(h[25:])
    if float(lam) == 0.0 or len(head) <= 1 or not by_smi:
        return list(h), False
    d9_vals = _exact_d9_head_scores(head, sig_m)
    if d9_vals is None:
        return list(h), False
    d9 = np.asarray(d9_vals, dtype=np.float64)
    d9_sd = float(np.std(d9))
    if d9_sd < 1e-8:
        return list(h), False
    zd = (d9 - float(np.mean(d9))) / d9_sd
    tots = np.empty(len(head), dtype=np.float64)
    fwds = np.empty(len(head), dtype=np.float64)
    for i, s in enumerate(head):
        v = by_smi.get(s)
        if v is None:
            return list(h), False
        tots[i], fwds[i] = v
    z3 = _dual_z_frozen_ref(tots, fwds, len(head), fw=fw, sd_floor_t=sd_floor_t, sd_floor_f=sd_floor_f, clip_z=clip_z)
    if z3 is None:
        return list(h), False
    comb = zd + float(lam) * z3
    if protect_r1:
        order = np.concatenate(([0], np.argsort(-comb[1:], kind='stable') + 1))
    else:
        order = np.argsort(-comb, kind='stable')
    return [head[int(i)] for i in order] + tail, True


def select_dark_lam_mids(sig, unlocked_set, thresh, max_frac=0.20):
    """Select unlocked molecules with finite `top_score <= thresh`, capped to bottom `max_frac` quantile.

    Returns `(selected_set, effective_cutoff_or_none)`. Independent of `--dark-protect` / `--dark-top-score`.
    """
    if float(thresh) < 0.0 or not unlocked_set:
        return set(), None
    all_fin = []
    for m in unlocked_set:
        tv = (sig.get(m) or {}).get('top_score')
        if tv is not None and math.isfinite(float(tv)):
            all_fin.append((float(tv), str(m)))
    if not all_fin:
        return set(), None
    all_fin.sort(key=lambda x: (x[0], x[1]))
    elig = [(v, m) for v, m in all_fin if v <= float(thresh)]
    if not elig:
        return set(), None
    mf = float(max_frac)
    if 0.0 < mf < 1.0:
        cap_n = max(1, int(math.floor(len(all_fin) * mf))) if len(all_fin) < 5 else int(math.floor(len(all_fin) * mf))
        elig = elig[:cap_n]
    if not elig:
        return set(), None
    return {m for _, m in elig}, float(elig[-1][0])


def select_big_decode_mids(sig, candidate_mids, gate_ts, max_mols=220):
    """Deterministically select unlocked queries with finite `top_score <= gate_ts` for IB-045 big300i decode.

    Orders strictly by ascending `(top_score, molecule_id)` so results are invariant to input row order
    and any `--big-max-mols` truncation retains the lowest-`top_score` (darkest) molecules first.
    Returns `(selected_list, n_eligible, truncated_bool)`.
    """
    if gate_ts is None:
        return [], 0, False
    try:
        gt = float(gate_ts)
    except (TypeError, ValueError):
        return [], 0, False
    if not math.isfinite(gt):
        return [], 0, False
    elig = []
    seen = set()
    for m in candidate_mids:
        ms = str(m)
        if ms in seen:
            continue
        seen.add(ms)
        sm = sig.get(ms) or {}
        if sm.get('lock'):
            continue
        tv = sm.get('top_score')
        if tv is None:
            continue
        fv = float(tv)
        if math.isfinite(fv) and fv <= gt:
            elig.append((fv, ms))
    elig.sort(key=lambda x: (x[0], x[1]))
    n_elig = len(elig)
    truncated = False
    if max_mols is not None:
        mm = int(max_mols)
        if mm >= 0 and n_elig > mm:
            elig = elig[:mm]
            truncated = True
    return [ms for _, ms in elig], n_elig, truncated


def build_big_decode_cmd(tools_dir, big_ckpt, q_path, vocab, out_path, *, beams=128, group=4):
    """Build exact `write_structures.py` scheme-2 `j3polar` decode CLI matching offline IB-045 validation.

    Reads the exact pre-filtered/already-aligned test parquet directly; never applies any extra m/z shift.
    """
    return [
        sys.executable,
        str(Path(tools_dir) / 'write_structures.py'),
        '--checkpoint', str(big_ckpt),
        '--queries', str(q_path),
        '--vocabulary', str(vocab),
        '--joint', '3',
        '--joint-order', 'polar',
        '--beams', str(int(beams)),
        '--group', str(int(group)),
        '--z-weight', '1.0',
        '--out', str(out_path),
    ]


def parse_big_decode_json(json_path, expected_mids, top_k=12):
    """Fail-closed parser for scheme-2 `write_structures.py` JSON output (`ranked_both[:top_k]`)."""
    p = Path(json_path)
    if not p.is_file() or p.stat().st_size <= 2:
        return {}
    try:
        obj = json.loads(p.read_text())
        mols = obj.get('molecules') if isinstance(obj, dict) else None
        if not isinstance(mols, dict):
            return {}
    except Exception:
        return {}
    exp = {str(m) for m in expected_mids}
    tk = max(0, int(top_k))
    out = {}
    for m, v in mols.items():
        ms = str(m)
        if ms not in exp or not isinstance(v, dict):
            continue
        rb = v.get('ranked_both')
        if not isinstance(rb, list):
            continue
        clean = [s for s in rb if isinstance(s, str) and s][:tk]
        if clean:
            out[ms] = clean
    return out


def run_big_decode_chunks(tools_dir, big_ckpt, vocab, mids, test_pq, work, gpus, wall_budget_min,
                          hard_deadline_mono, env, *, beams=128, top_k=12, group=4, chunk_size=10,
                          runner=None, clock=None, min_launch_sec=15.0):
    """Run gated IB-045 `big300i` B128 beam decode in chunks across `gpus` with strict wall-clock cap.

    Fails closed per chunk/molecule: any exceeded wall budget or subprocess error keeps already-decoded
    molecules intact and leaves remaining molecules absent so caller falls back to `long11`-only.
    Emits strictly leak-free integer/boolean telemetry (zero molecule IDs, InChIKeys, or SMILES).
    """
    clk = clock if clock is not None else time.monotonic
    run_fn = runner if runner is not None else _run_one_part
    t_start = float(clk())
    work = Path(work)
    mids_l = [str(m) for m in mids]
    info = dict(
        chunks_total=0,
        chunks_ok=0,
        chunks_failed=0,
        chunks_retried_g2=0,
        chunks_skipped_budget=0,
        mols_skipped_budget=0,
        stopped_by_wall_budget=False,
        elapsed_sec=0.0,
        extra_mz_shift_applied=False,
        n_errors=0,
    )
    if not mids_l:
        return {}, info
    wb_sec = float(wall_budget_min) * 60.0
    if not math.isfinite(wb_sec) or wb_sec <= 0.0:
        info['stopped_by_wall_budget'] = True
        info['mols_skipped_budget'] = len(mids_l)
        info['elapsed_sec'] = round(max(0.0, float(clk()) - t_start), 2)
        return {}, info

    stop_mono = min(t_start + wb_sec, float(hard_deadline_mono))
    eff_cs = max(1, int(chunk_size))
    chunks = [mids_l[i:i + eff_cs] for i in range(0, len(mids_l), eff_cs)]
    info['chunks_total'] = len(chunks)
    if stop_mono - float(clk()) < float(min_launch_sec):
        info['stopped_by_wall_budget'] = True
        info['chunks_skipped_budget'] = len(chunks)
        info['mols_skipped_budget'] = len(mids_l)
        info['elapsed_sec'] = round(max(0.0, float(clk()) - t_start), 2)
        return {}, info

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(test_pq)
    for old in list(work.glob('bigdec-*.json')) + list(work.glob('bigdec-*.log')) + list(work.glob('bigdec-*.parquet')):
        old.unlink(missing_ok=True)

    # Deliberately unset CASMI_Z_WEIGHT so scheme-2 decode uses explicit `--z-weight 1.0` (matches j3polar128).
    base_env = {k: v for k, v in env.items() if k != 'CASMI_Z_WEIGHT'}
    grp_seq = [max(1, int(group))]
    if grp_seq[0] > 2:
        grp_seq.append(2)

    queue = list(enumerate(chunks))
    lock = threading.Lock()
    decoded = {}
    n_gpus = max(1, int(gpus))

    def worker(g):
        try:
            while not _STOP_EVENT.is_set():
                with lock:
                    if not queue:
                        return
                    ci, part = queue.pop(0)
                    left = stop_mono - float(clk())
                    if left < float(min_launch_sec):
                        info['stopped_by_wall_budget'] = True
                        info['chunks_skipped_budget'] += 1
                        info['mols_skipped_budget'] += len(part)
                        continue
                tag = f'bigdec-{g}-c{ci}'
                q_p = work / f'{tag}.parquet'
                out_p = work / f'{tag}.json'
                log_p = work / f'{tag}.log'
                try:
                    with lock:
                        sub_t = table.filter(pc.is_in(table.column('molecule_id'), value_set=pa.array(part)))
                        pq.write_table(sub_t, q_p)
                    chunk_ok = False
                    budget_hit = False
                    for ai, grp_use in enumerate(grp_seq):
                        if _STOP_EVENT.is_set():
                            break
                        rem = stop_mono - float(clk())
                        if rem < float(min_launch_sec):
                            budget_hit = True
                            break
                        if ai > 0:
                            with lock:
                                info['chunks_retried_g2'] += 1
                        out_p.unlink(missing_ok=True)
                        cmd = build_big_decode_cmd(
                            tools_dir, big_ckpt, q_p, vocab, out_p, beams=beams, group=grp_use,
                        )
                        rc = run_fn(cmd, dict(base_env, CUDA_VISIBLE_DEVICES=str(g)), log_p, rem)
                        if rc == 0:
                            got = parse_big_decode_json(out_p, part, top_k=top_k)
                            if got:
                                with lock:
                                    decoded.update(got)
                                    info['chunks_ok'] += 1
                                chunk_ok = True
                                break
                        # If process ended right at/after budget deadline, treat as wall-budget stop (not crash retry).
                        if (stop_mono - float(clk())) < float(min_launch_sec):
                            budget_hit = True
                            break
                    if not chunk_ok:
                        out_p.unlink(missing_ok=True)
                        with lock:
                            if budget_hit:
                                info['stopped_by_wall_budget'] = True
                                info['chunks_skipped_budget'] += 1
                                info['mols_skipped_budget'] += len(part)
                            else:
                                info['chunks_failed'] += 1
                finally:
                    q_p.unlink(missing_ok=True)
        except Exception:
            with lock:
                info['n_errors'] += 1

    ts = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(n_gpus)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    info['elapsed_sec'] = round(max(0.0, float(clk()) - t_start), 2)
    assert info['extra_mz_shift_applied'] is False
    return decoded, info


def apply_head_only_s2p_tiebreak(kept, kept_is_head, kept_comb, kept_fwd, *,
                                 lam, k=8, floor=5.0, alpha=0.35, min_count=2, start_slot=0):
    """Per-molecule pre-insert_preserve local top-K D9 head-only S2P isomer tie-breaker (IB-052).

    Identifies slots inside `kept[start_slot:min(k, len(kept))]` occupied by D9 head candidates
    (`kept_is_head[j] == True`, strictly excluding `bp_novel` and `big_novel`). Fails closed unchanged if
    fewer than `min_count` head slots qualify or if ANY head slot in that window has a nonfinite `comb` or
    per-acquisition `fwd_s2p_all` score. Standardizes `fwd_s2p_all` using population mean/std (`ddof=0`)
    strictly over those head slots with soft-shrinkage std floor `floor`, clips z to `[-3, +3]`, adds
    `lam * alpha * z`, and permutes ONLY those occupied head slot indices with deterministic stable
    tie-break by original slot index `j`. Every non-head slot remains locked at its exact index.

    Returns `(new_kept, applied_bool, swapped_bool)`. Guarantees `alpha == 0.0` -> exact `(list(kept), False, False)`.
    """
    import numpy as np
    n = len(kept)
    if not (len(kept_is_head) == len(kept_comb) == len(kept_fwd) == n):
        raise ValueError('apply_head_only_s2p_tiebreak length mismatch')
    k_i = int(k)
    mc_i = max(2, int(min_count))
    s0 = max(0, int(start_slot))
    if k_i <= s0 or n == 0:
        return list(kept), False, False
    a_f = float(alpha)
    fl_f = float(floor)
    lam_f = float(lam)
    if not (math.isfinite(a_f) and math.isfinite(fl_f) and math.isfinite(lam_f)) or fl_f < 0.0:
        return list(kept), False, False
    if a_f == 0.0 or lam_f == 0.0:
        return list(kept), False, False
    hi = min(k_i, n)
    slots = [j for j in range(s0, hi) if bool(kept_is_head[j])]
    if len(slots) < mc_i:
        return list(kept), False, False
    fwd_vals = []
    comb_vals = []
    for j in slots:
        fv = float(kept_fwd[j])
        cv = float(kept_comb[j])
        if not (math.isfinite(fv) and math.isfinite(cv)):
            return list(kept), False, False
        fwd_vals.append(fv)
        comb_vals.append(cv)
    va = np.asarray(fwd_vals, dtype=np.float64)
    mu = float(np.mean(va))
    sd = float(np.std(va))  # population ddof=0 (exact match to Round 23 v4_headonly_stack_check.py)
    denom = max(sd, fl_f)
    if denom <= 1e-12:
        return list(kept), False, False
    zp = np.clip((va - mu) / denom, -3.0, 3.0)
    adj = {j: comb_vals[ti] + lam_f * a_f * float(zp[ti]) for ti, j in enumerate(slots)}
    ranked_slots = sorted(slots, key=lambda j: (-adj[j], j))
    swapped = ranked_slots != slots
    kept_perm = list(kept)
    for dst_j, src_j in zip(slots, ranked_slots):
        kept_perm[dst_j] = kept[src_j]
    # Hard invariant: non-head and protected prefix slots never move.
    for jj in range(n):
        if jj < s0 or not bool(kept_is_head[jj]):
            if kept_perm[jj] != kept[jj]:
                raise AssertionError(f'head_only_s2p moved locked/non-head slot {jj}')
    return kept_perm, True, swapped


def blend_joint_union(h, f46_row, sig_m, b_smis, by_smi, key, lam,
                      b_floor='-0.5', fw=1.5, b_cap=10, protect_r1=False,
                      sd_floor_t=0.0, sd_floor_f=0.0, clip_z=0.0, safe_f46_floor=True,
                      lift_c3_rows=False, stats_out=None,
                      dual_c3_col='', dual_c3_ratio=1.0, dual_c3_scale=1.5,
                      dual_c3_d3_margin=0.0, dual_c3_min_z=0.0, dual_c3_sd_floor=0.0,
                      dual_c3_extlib_mode='r1_core', dual_c3_extlib_cos=0.95,
                      dual_c3_extlib_m2=0.05,
                      big_smis=None, big_top_k=12, big_consensus_beta=0.0, big_novel_pen_z3=0.0,
                      head_only_s2p_k=0, head_only_s2p_floor=5.0, head_only_s2p_alpha=0.35,
                      head_only_s2p_min_count=2):
    """Fail-closed source-blind union ranker over `[D9 top-25 U B' top-b_cap]`.

    Never fills missing scores with `-10`; any missing exact-string score on D9 head or considered B'
    rows fails closed to `list(f46_row), False`. When `lift_c3_rows=True`, D9 head candidates marked
    `only_c3_row == 1` (from the exact winning `final_score` row in `sig_m['c3_by_smi']`) have their
    D9 z-prior lifted to `max(zd, b_floor)`. When `dual_c3_col` is non-empty, additionally lifts an
    `only_c3_row == 1` head candidate to `max(c_zd, dual_c3_scale * z_head(col))` (z clipped to +-3)
    ONLY when it strictly exceeds `dual_c3_ratio * max_core(col)` AND strictly exceeds
    `max_core(z3) + dual_c3_d3_margin` (and optional `z_head >= dual_c3_min_z`); any missing/ambiguous/
    invalid/degenerate/vetoed head abstains cleanly to the exact V2 `c_zd` vector.
    """
    import numpy as np
    head = list(h[:25])
    tail = list(h[25:])
    if float(lam) == 0.0 or len(head) <= 1 or not b_smis or not by_smi:
        return list(f46_row), False
    d9_vals = _exact_d9_head_scores(head, sig_m)
    if d9_vals is None:
        return list(f46_row), False
    d9 = np.asarray(d9_vals, dtype=np.float64)
    d9_sd = float(np.std(d9))
    if d9_sd < 1e-8:
        return list(f46_row), False
    zd = (d9 - float(np.mean(d9))) / d9_sd
    bf_s = str(b_floor).strip().lower()
    if bf_s == 'zd5':
        bf_val = float(zd[min(5, len(zd) - 1)])
    elif bf_s == 'zd3':
        bf_val = float(zd[min(3, len(zd) - 1)])
    else:
        bf_val = float(b_floor)
    cands = list(head)
    c3_map = (sig_m or {}).get('c3_by_smi') or {}
    lifted_n = 0
    c_zd = []
    for s, x in zip(head, zd):
        xv = float(x)
        if lift_c3_rows and c3_map.get(s, 0) == 1 and bf_val > xv:
            xv = bf_val
            lifted_n += 1
        c_zd.append(xv)
    seen_k = {key(s) for s in head} - {None}
    bp_slice = list(b_smis[:int(b_cap)])
    for s in bp_slice:
        k = key(s)
        if k is None or k in seen_k:
            continue
        seen_k.add(k)
        cands.append(s)
        c_zd.append(bf_val)
    n_head = len(head)
    n_core_union = len(cands)
    big_active = big_smis is not None
    is_head_flags = [i < n_head for i in range(n_core_union)]
    is_big_novel_flags = [False] * n_core_union
    in_bp10_flags = []
    in_big12_flags = []
    if big_active:
        big_slice = [s for s in big_smis[:max(0, int(big_top_k))] if isinstance(s, str) and s]
        bp10_keys = {k for s in bp_slice if (k := key(s)) is not None}
        big12_keys = {k for s in big_slice if (k := key(s)) is not None}
        for i, s in enumerate(cands):
            k_i = key(s)
            in_bp10_flags.append(True if i >= n_head else (k_i is not None and k_i in bp10_keys))
            in_big12_flags.append(k_i is not None and k_i in big12_keys)
        big_seen = set()
        for s in big_slice:
            k_b = key(s)
            if k_b is None or k_b in big_seen:
                continue
            big_seen.add(k_b)
            if k_b in seen_k or s not in by_smi:
                continue
            seen_k.add(k_b)
            cands.append(s)
            c_zd.append(bf_val)
            is_head_flags.append(False)
            is_big_novel_flags.append(True)
            in_bp10_flags.append(False)
            in_big12_flags.append(True)
    tots = np.empty(len(cands), dtype=np.float64)
    fwds = np.empty(len(cands), dtype=np.float64)
    for i, s in enumerate(cands):
        v = by_smi.get(s)
        if v is None:
            return list(f46_row), False
        tots[i], fwds[i] = v
    z3 = _dual_z_frozen_ref(tots, fwds, n_head, fw=fw, sd_floor_t=sd_floor_t, sd_floor_f=sd_floor_f, clip_z=clip_z)
    if z3 is None:
        return list(f46_row), False

    dual_col = str(dual_c3_col or '').strip()
    dual_lifted_n = 0
    dual_reason = 'off'
    if dual_col:
        ext_mode = str(dual_c3_extlib_mode or 'off').strip().lower()
        if ext_mode not in ('off', 'r1_core', 'any_core'):
            raise ValueError(f'unknown dual_c3_extlib_mode: {dual_c3_extlib_mode}')
        ambig = (sig_m or {}).get('ambig_smi') or set()
        inv_c3 = (sig_m or {}).get('invalid_c3_smi') or set()
        col_map = ((sig_m or {}).get('spec_by_smi') or {}).get(dual_col)
        if len(head) < 2 or len(set(head)) != len(head):
            dual_reason = 'short_or_dup_head'
        elif any(s in ambig for s in head):
            dual_reason = 'ambig_dup_row'
        elif any((s in inv_c3) or (s not in c3_map) or (c3_map.get(s) not in (0, 1)) for s in head):
            dual_reason = 'invalid_c3_flag'
        elif not isinstance(col_map, dict) or any((col_map.get(s) is None) or (not math.isfinite(float(col_map[s]))) for s in head):
            dual_reason = 'missing_col'
        else:
            core_idx = [i for i, s in enumerate(head) if c3_map[s] == 0]
            c3_idx = [i for i, s in enumerate(head) if c3_map[s] == 1]
            if not core_idx or not c3_idx:
                dual_reason = 'empty_subset'
            else:
                veto_state = None
                if ext_mode in ('r1_core', 'any_core'):
                    if not bool((sig_m or {}).get('has_extlib_cols', False)):
                        veto_state = 'missing_extlib'
                    else:
                        ext_map = (sig_m or {}).get('ext_by_smi') or {}
                        check_idxs = ([0] if c3_map[head[0]] == 0 else []) if ext_mode == 'r1_core' else core_idx
                        for ci in check_idxs:
                            et = ext_map.get(head[ci])
                            if not isinstance(et, tuple) or len(et) != 2 or et[0] is None or et[1] is None:
                                veto_state = 'missing_extlib'
                                break
                            ec_v, em_v = float(et[0]), float(et[1])
                            if not (math.isfinite(ec_v) and math.isfinite(em_v)):
                                veto_state = 'missing_extlib'
                                break
                            if ec_v >= float(dual_c3_extlib_cos) and em_v >= float(dual_c3_extlib_m2):
                                veto_state = 'vetoed_extlib'
                                break
                if veto_state is not None:
                    dual_reason = veto_state
                else:
                    sv = np.asarray([float(col_map[s]) for s in head], dtype=np.float64)
                    core_max = float(np.max(sv[core_idx]))
                    raw_sd = float(np.std(sv))
                    if raw_sd <= 1e-8 or core_max <= 0.0:
                        dual_reason = 'degenerate_spec'
                    else:
                        sd_eff = max(raw_sd, max(0.0, float(dual_c3_sd_floor)))
                        zm = np.clip((sv - float(np.mean(sv))) / sd_eff, -3.0, 3.0)
                        core_max_z3 = float(np.max(z3[core_idx]))
                        min_z = float(dual_c3_min_z)
                        for ci in c3_idx:
                            if (
                                sv[ci] > float(dual_c3_ratio) * core_max
                                and float(z3[ci]) > core_max_z3 + float(dual_c3_d3_margin)
                                and (min_z <= 0.0 or float(zm[ci]) >= min_z)
                            ):
                                cand_v = float(dual_c3_scale) * float(zm[ci])
                                if cand_v > c_zd[ci]:
                                    c_zd[ci] = cand_v
                                    dual_lifted_n += 1
                        dual_reason = 'fired' if dual_lifted_n > 0 else 'eligible_nofire'

    comb = np.asarray(c_zd, dtype=np.float64) + float(lam) * z3
    big_cons_hits = 0
    big_novel_used = 0
    if big_active:
        beta_v = float(big_consensus_beta)
        pen_v = float(big_novel_pen_z3)
        for ci in range(len(cands)):
            if is_big_novel_flags[ci]:
                big_novel_used += 1
                if pen_v != 0.0:
                    comb[ci] = float(c_zd[ci]) + float(lam) * (float(z3[ci]) - pen_v)
            elif beta_v != 0.0 and in_bp10_flags[ci] and in_big12_flags[ci]:
                comb[ci] = float(comb[ci]) + beta_v
                big_cons_hits += 1
    p = 1 if protect_r1 else 0
    kept = list(head[:p])
    kept_is_head = [True] * p
    kept_comb = [float(comb[j]) for j in range(p)]
    kept_fwd = [float(fwds[j]) for j in range(p)]
    taken = {key(x) for x in kept} - {None}
    for idx in np.argsort(-comb, kind='stable'):
        ii = int(idx)
        s = cands[ii]
        k = key(s)
        if k is not None and k in taken:
            continue
        if k is not None:
            taken.add(k)
        kept.append(s)
        kept_is_head.append(is_head_flags[ii])
        kept_comb.append(float(comb[ii]))
        kept_fwd.append(float(fwds[ii]))
        if len(kept) == len(head):
            break
    if len(kept) != len(head):
        return list(f46_row), False
    ho_applied = False
    ho_swapped = False
    if int(head_only_s2p_k) > 0:
        kept, ho_applied, ho_swapped = apply_head_only_s2p_tiebreak(
            kept, kept_is_head, kept_comb, kept_fwd,
            lam=float(lam),
            k=int(head_only_s2p_k),
            floor=float(head_only_s2p_floor),
            alpha=float(head_only_s2p_alpha),
            min_count=int(head_only_s2p_min_count),
            start_slot=p,
        )
    out = kept + tail
    if safe_f46_floor:
        out = _fuse_insert_preserve(out, b_smis, key, protect=3, insert_n=3)
    if len(out) != len(h):
        return list(f46_row), False
    if stats_out is not None:
        stats_out['rows_lifted'] = lifted_n
        stats_out['dual_c3_rows_lifted'] = dual_lifted_n
        stats_out['dual_c3_reason'] = dual_reason
        stats_out['big_active'] = big_active
        stats_out['big_novel_used'] = big_novel_used
        stats_out['big_consensus_hits'] = big_cons_hits
        stats_out['head_only_s2p_applied'] = ho_applied
        stats_out['head_only_s2p_swapped'] = ho_swapped
    return out, True


def run_blend_score_pool(tools_dir, rescorer_ck, vocab, union_pools, mids, test_pq, expected_acqs,
                         work, gpus, stop_admit_mono, hard_kill_mono, env, chunk_size=20, smoke_verify=False,
                         req_smis_by_mid=None):
    """Run source-blind 316M `--score-pool` chunks across `gpus` with darkest-first ordering & adaptive timeout.

    Requires complete exact-string full-coverage (`told == seen == expected_acqs`) for ALL required
    candidates of a molecule (`req_smis_by_mid[m]`, defaulting to `union_pools[m]['smiles']`) before
    counting that molecule as verified or crediting the GPU. A chunk yielding 0 full-coverage molecules
    is treated as failed and triggers 1x half-split retry.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(test_pq)
    for old in list(work.glob('blend-*.json')) + list(work.glob('blend-*.log')) + list(work.glob('blend-*.parquet')):
        old.unlink(missing_ok=True)
    eff_cs = max(1, int(chunk_size))
    if smoke_verify and gpus > 1 and len(mids) >= gpus:
        eff_cs = min(eff_cs, max(1, math.ceil(len(mids) / gpus)))
    pinned = bool(smoke_verify and gpus > 1 and len(mids) >= gpus and len(mids) <= max(1, gpus) * eff_cs)
    if pinned:
        per_gpu_q = {g: [(g, mids[g::gpus], False)] for g in range(gpus) if mids[g::gpus]}
        queue = []
        n_init = len(per_gpu_q)
    else:
        chunks = [mids[i:i + eff_cs] for i in range(0, len(mids), eff_cs)]
        per_gpu_q = {}
        queue = [(ci, part, False) for ci, part in enumerate(chunks)]
        n_init = len(chunks)
    next_ci = [n_init]
    lock = threading.Lock()
    scored_mols = {}
    verified_gpus = set()
    est_spca = [0.06]  # conservative initial seconds per (candidate * acquisition) on T4 fp16
    tot_ca, tot_sec = [0], [0.0]
    info = dict(chunks_total=n_init, chunks_ok=0, chunks_failed=0, chunks_split=0,
                chunks_skipped_deadline=0, oov_cands=0, partial_mols=0, full_cov_mols=0,
                skipped_mols=[], worker_errors=[])

    def _work_units(part):
        return max(1, sum(len((union_pools.get(m) or {}).get('smiles') or ()) * max(1, int(expected_acqs.get(m, 1))) for m in part))

    def worker(g):
        try:
            while not _STOP_EVENT.is_set():
                with lock:
                    if pinned:
                        gq = per_gpu_q.get(g)
                        if not gq:
                            return
                        ci, part, was_split = gq.pop(0)
                    else:
                        if not queue:
                            return
                        ci, part, was_split = queue.pop(0)
                    now = time.monotonic()
                    left_admit = stop_admit_mono - now
                    wu = _work_units(part)
                    est_t = 35.0 + wu * est_spca[0]
                    if (not smoke_verify) and left_admit < max(45.0, min(600.0, est_t * 0.6)):
                        info['chunks_skipped_deadline'] += 1
                        info['skipped_mols'].extend(part)
                        continue
                tag = f'blend-{g}-c{ci}'
                q_p = work / f'{tag}.parquet'
                pool_p = work / f'{tag}.pool.json'
                out_p = work / f'{tag}.scored.json'
                log_p = work / f'{tag}.log'
                sub_t = table.filter(pc.is_in(table['molecule_id'], value_set=pa.array(part)))
                pq.write_table(sub_t, q_p)
                pool_sub = {m: union_pools[m] for m in part if m in union_pools}
                pool_p.write_text(json.dumps(pool_sub))
                left_hard = hard_kill_mono - time.monotonic()
                if left_hard < 30.0:
                    with lock:
                        info['chunks_skipped_deadline'] += 1
                        info['skipped_mols'].extend(part)
                    continue
                t_lim = min(left_hard, max(240.0, 90.0 + wu * est_spca[0] * 3.0))
                cmd = [sys.executable, str(tools_dir / 'write_structures.py'),
                       '--checkpoint', str(rescorer_ck), '--queries', str(q_p),
                       '--vocabulary', str(vocab), '--score-pool', str(pool_p), '--out', str(out_p)]
                ts0 = time.monotonic()
                rc = _run_one_part(cmd, dict(env, CUDA_VISIBLE_DEVICES=str(g)), log_p, t_lim)
                dt = time.monotonic() - ts0
                ok_chunk = False
                if rc == 0 and out_p.is_file() and out_p.stat().st_size > 10:
                    try:
                        mobj = json.loads(out_p.read_text()).get('molecules') or {}
                        got_full = 0
                        got_partial = 0
                        chunk_oov = 0
                        parsed_chunk = {}
                        for m in part:
                            mp, mo = parse_blend_scores_strict(pool_sub.get(m), mobj.get(m), expected_acqs=expected_acqs.get(m))
                            chunk_oov += mo
                            req = (req_smis_by_mid.get(m) if req_smis_by_mid is not None else None)
                            if req is None:
                                req = (pool_sub.get(m) or {}).get('smiles') or ()
                            if req and all(s in mp for s in req):
                                parsed_chunk[m] = mp
                                got_full += 1
                            elif mp:
                                got_partial += 1
                        if got_full > 0:
                            with lock:
                                scored_mols.update(parsed_chunk)
                                info['oov_cands'] += chunk_oov
                                info['full_cov_mols'] = len(scored_mols)
                                info['partial_mols'] += got_partial
                                verified_gpus.add(g)
                                info['chunks_ok'] += 1
                                tot_ca[0] += wu
                                tot_sec[0] += max(0.1, dt - 15.0)
                                if tot_ca[0] > 0:
                                    est_spca[0] = max(0.002, min(1.0, tot_sec[0] / tot_ca[0]))
                            ok_chunk = True
                        else:
                            with lock:
                                info['oov_cands'] += chunk_oov
                                info['partial_mols'] += got_partial
                                info['worker_errors'].append(f'{tag}: zero full-coverage molecules (part={len(part)}, partial={got_partial}, oov={chunk_oov})')
                    except Exception as exc:
                        with lock:
                            info['worker_errors'].append(f'{tag}: parse {type(exc).__name__}: {str(exc)[:100]}')
                if not ok_chunk:
                    out_p.unlink(missing_ok=True)
                    with lock:
                        if (not was_split) and len(part) >= 2 and (stop_admit_mono - time.monotonic()) > 90.0:
                            mid_i = len(part) // 2
                            c1, c2 = next_ci[0], next_ci[0] + 1
                            next_ci[0] += 2
                            if pinned:
                                per_gpu_q[g].insert(0, (c2, part[mid_i:], True))
                                per_gpu_q[g].insert(0, (c1, part[:mid_i], True))
                            else:
                                queue.insert(0, (c2, part[mid_i:], True))
                                queue.insert(0, (c1, part[:mid_i], True))
                            info['chunks_split'] += 1
                        else:
                            info['chunks_failed'] += 1
                            info['skipped_mols'].extend(part)
                q_p.unlink(missing_ok=True)
        except Exception as exc:
            with lock:
                info['worker_errors'].append(f'gpu{g}: {type(exc).__name__}: {str(exc)[:120]}')

    ts = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(gpus)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    info['sec_per_cand_acq'] = round(tot_sec[0] / tot_ca[0], 5) if tot_ca[0] > 0 else None
    info['verified_gpus'] = sorted(verified_gpus)
    return scored_mols, info


def validate_fused_rows(chk, rows, unlocked_set, actually_judged_set, protect, protect_map=None):
    """Verify strict contest (1..25 raw candidates) and fusion invariants before atomic replacement of submission.csv.

    Raises RuntimeError if:
      - row count, molecule_id uniqueness, or exact molecule_id order changed;
      - any locked/unscored molecule differs byte-for-byte from baseline;
      - ANY row (locked or unlocked) is empty, has empty slots, changes length vs baseline, or violates 1..25 contract;
      - any unlocked molecule NOT in `actually_judged_set` modified raw protected ranks 1..p_req
        (where `p_req = protect_map.get(m, protect)` when `protect_map` is provided, else `protect`).
    """
    if len(chk) != len(rows):
        raise RuntimeError(f'row count mismatch: {len(chk)} vs {len(rows)}')
    seen_ids = set()
    for x, y in zip(chk, rows):
        m = str(y['molecule_id'])
        if str(x['molecule_id']) != m or m in seen_ids:
            raise RuntimeError(f'molecule_id order/uniqueness mismatch at {m} vs {x["molecule_id"]}')
        seen_ids.add(m)
        raw_new = (x.get('smiles') or '')
        raw_old = (y.get('smiles') or '')
        if m not in unlocked_set and raw_new != raw_old:
            raise RuntimeError(f'locked/unscored molecule {m} modified')
        old_s = [s for s in raw_old.split(';') if s]
        new_s = [s for s in raw_new.split(';') if s]
        if not new_s or len(new_s) != len(old_s) or any(not tok.strip() for tok in raw_new.split(';')):
            raise RuntimeError(f'shape/empty-slot mismatch on {m}: {len(new_s)} vs {len(old_s)}')
        if not (1 <= len(new_s) <= 25):
            raise RuntimeError(f'contest 1..25 contract violated on {m}: len={len(new_s)}')
        p_req = int(protect_map.get(m, protect)) if protect_map is not None else int(protect)
        if m in unlocked_set and m not in actually_judged_set and p_req > 0:
            p_eff = min(p_req, len(old_s))
            if new_s[:p_eff] != old_s[:p_eff]:
                raise RuntimeError(f'protected ranks 1..{p_eff} altered on {m}')
    return 0


def _gpu_id_of_out(out_path):
    """Parse GPU index integer from `bprime-<g>...`, or None."""
    m = GPU_TAG_RE.match(Path(str(out_path)).name)
    return int(m.group(1)) if m else None


def main():
    global _STOP_SIGNUM
    _STOP_EVENT.clear()
    _STOP_SIGNUM = 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--submission', required=True)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--pm9', required=True)
    ap.add_argument('--bank', required=True)
    ap.add_argument('--r316', required=True)
    ap.add_argument('--fusion', required=True)
    ap.add_argument('--deadline-ts', type=float, required=True)
    ap.add_argument('--work', default='/kaggle/tmp/fusion')
    ap.add_argument('--tau', type=float, default=0.85)
    ap.add_argument('--judge-mode', choices=('off', 'beams1', 'beams128'), default='off',
                    help='40M judge mode for p_c3 >= --tau: off (default, pure 4-6 B-prime insertion), beams1 (guarded --anchor off), or beams128 (legacy)')
    ap.add_argument('--max-judged-share', type=float, default=0.30,
                    help='cap judged share of unlocked molecules (0: uncapped); prevents Clean-D9 p_c3 shift from over-judging class 2')
    ap.add_argument('--score-scale', choices=('raw', 'sigmoid', 'auto'), default='raw',
                    help='his_pool final_score scale; raw disables judge if >0.5%% finite scores are negative')
    ap.add_argument('--locked-ids', default='', help='optional JSON/txt file of exact hard-locked molecule_ids (Stage-6 hard_owner_mids)')
    ap.add_argument('--bprime-chunk', type=int, default=50, help='molecules per B-prime subprocess chunk (0: 1 part/GPU)')
    ap.add_argument('--margin-sec', type=float, default=900.)
    ap.add_argument('--protect', type=int, default=3, help='his ranks kept before ours: 3 = ranks 4-6 (default); 2 = 3-5')
    ap.add_argument('--alt-protect', type=int, nargs='*', default=[], help='also write submission.alt-protect<P>.csv (offline scoring)')
    ap.add_argument('--r1', action='store_true')
    ap.add_argument('--bprime-all', action='store_true', help='read B\' for locked molecules too (worst-case timing); fusion still locks')
    ap.add_argument('--smoke-verify', action='store_true',
                    help='visible smoke assertion: require every active GPU & target verified, exiting nonzero on failure')
    ap.add_argument('--provenance-status', default='unknown',
                    help='provenance tag recorded in fusion-record.json (e.g. verified | unknown)')
    ap.add_argument('--blend-mode', choices=('off', 'dark_p1', 'soft25', 'junion_safe'), default='off',
                    help='optional Tier-2 upgrade after verified F46 atomic commit (fails closed to F46, never bare D9)')
    ap.add_argument('--blend-lam', type=float, default=0.0, help='316M z-weight for soft25/junion_safe (0 = exact F46)')
    ap.add_argument('--blend-fw', type=float, default=1.5, help='316M forward weight for Tier-2 dual z-score')
    ap.add_argument('--blend-b-floor', default='-0.5', help='junion_safe D9 z-prior floor for novel B-prime rows (float, zd5, or zd3)')
    ap.add_argument('--blend-b-cap', type=int, default=10, help='max top B-prime rows included in source-blind union pool')
    ap.add_argument('--blend-clip-z', type=float, default=0.0, help='winsorize dual z_316M at +-clip (0 = off)')
    ap.add_argument('--blend-sd-floor-tot', default='0', help='min SD floor for 316M total/spec (float or batch_median)')
    ap.add_argument('--blend-sd-floor-fwd', default='0', help='min SD floor for 316M forward/spec (float or batch_median)')
    ap.add_argument('--blend-protect-r1', action='store_true', help='keep D9 rank 1 inviolate inside soft25/junion_safe')
    ap.add_argument('--blend-lift-c3', action='store_true',
                    help='inside junion_safe, lift D9 head rows with exact-row only_c3_row==1 to max(zd, b_floor)')
    ap.add_argument('--blend-dual-c3-col', default='',
                    help='optional V3 pure-spectral D9 column (e.g. moe_prob_t07) for guarded dual-independent C3 lift')
    ap.add_argument('--blend-dual-c3-ratio', type=float, default=1.0,
                    help='strict ratio threshold: col[c3] > ratio * max_core(col)')
    ap.add_argument('--blend-dual-c3-scale', type=float, default=1.5,
                    help='multiplier on clipped head z-score when dual C3 lift fires')
    ap.add_argument('--blend-dual-c3-d3-margin', type=float, default=0.0,
                    help='strict 316M agreement margin: z3[c3] > max_core(z3) + margin')
    ap.add_argument('--blend-dual-c3-min-z', type=float, default=0.0,
                    help='optional minimum head z-score (e.g. 1.5) required for dual C3 lift (<=0: off)')
    ap.add_argument('--blend-dual-c3-sd-floor', type=float, default=0.0,
                    help='optional frozen FP64 SD floor for dual C3 spectral column (raw SD <=1e-8 still abstains)')
    ap.add_argument('--blend-dual-c3-extlib-mode', choices=('off', 'r1_core', 'any_core'), default='r1_core',
                    help='veto extra dual C3 lift when bound core row has strong exact extlib match (default: r1_core)')
    ap.add_argument('--blend-dual-c3-extlib-cos', type=float, default=0.95,
                    help='extlib_exact_max_cos threshold for dual C3 lift veto')
    ap.add_argument('--blend-dual-c3-extlib-m2', type=float, default=0.05,
                    help='extlib_clean_m2 threshold (same bound core row) for dual C3 lift veto')
    ap.add_argument('--blend-dark-top-score', type=float, default=-1.0,
                    help='if >= 0 with --blend-dark-lam > 0, escalate junion_safe lam on unlocked rows with top_score <= threshold (independent of --dark-protect)')
    ap.add_argument('--blend-dark-lam', type=float, default=-1.0,
                    help='escalated junion_safe 316M z-weight for molecules selected by --blend-dark-top-score (<=0: off)')
    ap.add_argument('--blend-dark-max-frac', '--dark-cap', dest='blend_dark_max_frac', type=float, default=0.20,
                    help='self-enforcing bottom-quantile cap on fraction of unlocked molecules receiving --blend-dark-lam (1.0 = uncapped per-molecule nc_1.2_3.0_ts0.60; computed over FULL unlocked roster before chunking)')
    ap.add_argument('--big-decode-gate-ts', type=float, default=None,
                    help='opt-in IB-045: if set (e.g. 0.80), decode big300i B128 for unlocked queries with top_score <= gate_ts (default: disabled)')
    ap.add_argument('--big-max-mols', type=int, default=220,
                    help='IB-045 max molecules to decode with big300i (deterministic ascending (top_score, molecule_id) truncation)')
    ap.add_argument('--big-wall-budget-min', type=float, default=95.0,
                    help='IB-045 fail-closed wall-clock cap (minutes) for big300i chunk decoding; excess falls back to long11-only')
    ap.add_argument('--big-top-k', type=int, default=12,
                    help='IB-045 max top ranked_both big300i candidates considered per molecule (default: 12)')
    ap.add_argument('--big-beam', type=int, default=128,
                    help='IB-045 beam width for scheme-2 big300i write_structures.py decoding (default: 128)')
    ap.add_argument('--big-group', type=int, default=4,
                    help='IB-045 batch --group for scheme-2 big300i decoding, with automatic retry at 2 (default: 4)')
    ap.add_argument('--big-chunk', type=int, default=10,
                    help='IB-045 molecules per big300i decode subprocess chunk (default: 10)')
    ap.add_argument('--big-ckpt', default='',
                    help='IB-045 checkpoint path for big300i decoding (default: reuse <r316>/ckpt.pt)')
    ap.add_argument('--big-consensus-beta', type=float, default=0.0,
                    help='IB-045 comb_bp consensus boost added to head/bp_novel candidates present in both bp[:b_cap] and big[:big_top_k] (v4: 0.35)')
    ap.add_argument('--big-novel-pen-z3', type=float, default=0.0,
                    help='IB-045 z3 penalty subtracted from clipped z3 for novel big300i candidates before scaling by lam (v4: 0.50)')
    ap.add_argument('--head-only-s2p-k', type=int, default=0,
                    help='opt-in IB-052: if > 0 (e.g. 8), permute D9 head slots inside pre-insert_preserve kept[:K] via local S2P z-score (default: 0 = disabled)')
    ap.add_argument('--head-only-s2p-floor', type=float, default=5.0,
                    help='IB-052 soft-shrinkage std floor (per-acquisition nats, default: 5.0)')
    ap.add_argument('--head-only-s2p-alpha', type=float, default=0.35,
                    help='IB-052 tie-breaker multiplier on lam * clipped local S2P z-score (default: 0.35; 0.0 = exact identity)')
    ap.add_argument('--head-only-s2p-min-count', type=int, default=2,
                    help='IB-052 minimum number of D9 head slots inside kept[:K] required to fire (default: 2)')
    ap.add_argument('--blend-chunk', type=int, default=20, help='molecules per Tier-2 source-blind 316M score-pool chunk')
    ap.add_argument('--blend-margin-sec', type=float, default=900., help='stop admitting Tier-2 chunks this many s before deadline')
    ap.add_argument('--dark-top-score', type=float, default=-1.0,
                    help='if >= 0, unlocked molecules with exact finite top_score <= threshold get --dark-protect instead of --protect')
    ap.add_argument('--dark-protect', type=int, default=1, help='protected prefix length on dark molecules (1 = insert at 2-4)')
    ap.add_argument('--force-fail', action='store_true', help='raise after the signals (tests fallback to D9)')
    ap.add_argument('--force-fail-blend', action='store_true', help='raise inside Tier-2 blend (tests fallback to F46, not D9)')
    a = ap.parse_args()
    t0_mono = time.monotonic()
    deadline_mono = t0_mono + (a.deadline_ts - time.time())
    sub, work = Path(a.submission), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    his_copy = sub.with_name('submission.his.csv')
    f46_copy = sub.with_name('submission.f46.csv')
    f46_copy.unlink(missing_ok=True)
    fallback_ref = [his_copy]
    rec_path = work / 'fusion-record.json'
    if (not his_copy.is_file()) or (rec_path.is_file() and sub.stat().st_mtime > rec_path.stat().st_mtime):
        _atomic_copy(sub, his_copy)
    else:
        # Preserve immutable baseline when re-running fusion step on an already-fused submission.csv (even with fresh --work)
        _atomic_copy(his_copy, sub.with_name('submission.his.snapshot.csv'))
    tool_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    baseline_sha256 = hashlib.sha256(his_copy.read_bytes()).hexdigest()[:16]
    record = dict(status='started', tool_sha256=tool_sha256, baseline_sha256=baseline_sha256,
                  provenance_status=a.provenance_status, tau=a.tau, judge_mode=a.judge_mode,
                  score_scale=a.score_scale, bprime_chunk=a.bprime_chunk, protect=a.protect,
                  r1=a.r1, bprime_all=a.bprime_all, smoke_verify=a.smoke_verify,
                  blend_mode=a.blend_mode, blend_lam=a.blend_lam, blend_b_floor=str(a.blend_b_floor),
                  blend_clip_z=a.blend_clip_z, dark_top_score=a.dark_top_score, dark_protect=a.dark_protect,
                  v4_flags=dict(
                      dark_cap=a.blend_dark_max_frac,
                      big_decode_gate_ts=a.big_decode_gate_ts,
                      big_max_mols=a.big_max_mols,
                      big_wall_budget_min=a.big_wall_budget_min,
                      big_top_k=a.big_top_k,
                      big_beam=a.big_beam,
                      big_group=a.big_group,
                      big_chunk=a.big_chunk,
                      big_ckpt_custom=bool(str(a.big_ckpt or '').strip()),
                      big_consensus_beta=a.big_consensus_beta,
                      big_novel_pen_z3=a.big_novel_pen_z3,
                      head_only_s2p_k=a.head_only_s2p_k,
                      head_only_s2p_floor=a.head_only_s2p_floor,
                      head_only_s2p_alpha=a.head_only_s2p_alpha,
                      head_only_s2p_min_count=a.head_only_s2p_min_count,
                  ),
                  big_decode_extra_mz_shift_applied=False)

    def done(status, exit_code=0):
        record.update(status=status, seconds=round(time.monotonic() - t0_mono, 1))
        tmp_rec = work / 'fusion-record.json.tmp'
        tmp_rec.write_text(json.dumps(record, indent=1))
        tmp_rec.replace(work / 'fusion-record.json')
        print('[fusion]', json.dumps(record), flush=True)
        if exit_code:
            sys.exit(exit_code)

    def _check_cancelled():
        if _STOP_EVENT.is_set():
            _cleanup_active_procs(grace=1.5)
            _atomic_copy(fallback_ref[0], sub)
            if a.smoke_verify:
                record['smoke_verify_ok'] = False
            fb_lbl = 'f46' if fallback_ref[0] == f46_copy else 'his'
            done(f'terminated (signal {_STOP_SIGNUM}); {fb_lbl} lists stay', exit_code=128 + (_STOP_SIGNUM or 15))

    def _on_signal(signum, _frame):
        # Signal-safe: ONLY set cancellation flag; supervisor thread owns process reaping & atomic restore.
        global _STOP_SIGNUM
        _STOP_SIGNUM = signum
        _STOP_EVENT.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        rows = list(csv.DictReader(open(his_copy)))
        his = {r['molecule_id']: [s for s in r['smiles'].split(';') if s] for r in rows}
        ext_locked = _load_locked_ids(a.locked_ids) if a.locked_ids else set()
        sig = signals_of(a.pool, score_scale=a.score_scale, locked_ids=ext_locked)
        scored = [m for m in his if m in sig]
        locked = [m for m in scored if sig[m]['lock']]
        unlocked = [m for m in scored if not sig[m]['lock']]
        neg_frac = next(iter(sig.values()))['neg_frac'] if sig else 0.0
        mass_kind = next(iter(sig.values()))['mass_kind'] if sig else None
        judge_active = a.judge_mode != 'off'
        if judge_active and mass_kind == 'raw' and neg_frac > 0.005:
            judge_active = False
            record['judge_disabled_reason'] = f'neg_frac={neg_frac:.4f} > 0.005 under raw scale'
        if judge_active:
            judged, eff_tau, capped = select_judged(unlocked, sig, a.tau, a.max_judged_share)
            if capped:
                record['judge_capped_tau'] = eff_tau
        else:
            judged, eff_tau = [], a.tau
        record.update(molecules=len(his), scored=len(scored), locked=len(locked), unlocked=len(unlocked), judged=len(judged),
                      p_c3_mass=mass_kind, neg_frac=neg_frac, external_locked_ids=len(ext_locked),
                      hard_locked_col=bool(sig and next(iter(sig.values()))['hard_locked_col']))
        if a.force_fail:
            raise RuntimeError('forced failure (--force-fail)')
        left = deadline_mono - time.monotonic() - a.margin_sec
        if not scored:
            if a.smoke_verify:
                record['smoke_verify_ok'] = False
                return done('smoke_verify_failed: no scored molecules; his lists stay', exit_code=2)
            return done('no scored molecules; his lists stay')
        if not unlocked and not a.bprime_all:
            if a.smoke_verify:
                record['smoke_verify_ok'] = False
                return done('smoke_verify_failed: nothing to run (all locked and --bprime-all unset); his lists stay', exit_code=2)
            return done('nothing to change; his lists stay')
        if left < 600:
            if a.smoke_verify:
                record['smoke_verify_ok'] = False
                return done(f'smoke_verify_failed: only {left:.0f} s left; his lists stay', exit_code=2)
            return done(f'only {left:.0f} s left; his lists stay')
        code = work / 'pm9'
        if not (code / 'runtime').is_dir():
            with tarfile.open(Path(a.pm9) / 'code.bin', 'r:gz') as tar:
                tar.extractall(code, filter='data')
        tools, src = code / 'runtime' / 'tools', code / 'runtime' / 'source'
        env = dict(os.environ, PYTHONPATH=f'{src}:{a.fusion}:{os.environ.get("PYTHONPATH", "")}', PYTHONUNBUFFERED='1', CASMI_Z_WEIGHT='0.3',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', CASMI_TEACHER=str(Path(a.r316) / 'teacher.pt'))
        sys.path[:0] = [str(src), a.fusion]
        import pyarrow.parquet as pq
        import torch
        test_mids = [str(x) for x in pq.read_table(a.test, columns=['molecule_id']).column('molecule_id').to_pylist()]
        expected_acqs = dict(Counter(test_mids))
        gpus = max(1, torch.cuda.device_count())
        record['gpus'] = gpus
        if torch.cuda.is_available():
            try:
                record['gpu_free_gb'] = [round(torch.cuda.mem_get_info(g)[0] / 2 ** 30, 2) for g in range(gpus)]
            except Exception:
                pass
        vocab, ck = Path(a.pm9) / 'vocabulary.json', Path(a.pm9) / 'long11.pt'
        db = work / 'db.json'
        db_rc = _run_one_part(
            [sys.executable, str(tools / 'db_candidates.py'), '--test', a.test, '--vocabulary', str(vocab), '--bank', a.bank, '--out', str(db)],
            env, work / 'db.log', max(60.0, left * 0.1),
        )
        _check_cancelled()
        if db_rc != 0 or not db.is_file():
            raise RuntimeError(f'db_candidates failed rc={db_rc}')
        if judged:
            (work / 'his25.json').write_text(json.dumps({'molecules': {m: {'ranked': his[m][:25]} for m in judged}}))
            j_reader = JUDGE_READER_BEAMS1 if a.judge_mode == 'beams1' else READER
            jouts = run_parts(lambda q, out: [sys.executable, str(tools / 'write_structures.py'), '--checkpoint', str(ck), '--queries', str(q),
                                              '--vocabulary', str(vocab), '--out', str(out) + '.json', *j_reader, '--extra-depth', '25',
                                              '--extra', str(work / 'his25.json')], judged, a.test, work, gpus,
                              max(60.0, (deadline_mono - time.monotonic() - a.margin_sec) * 0.25), env, 'judge')
            _check_cancelled()
        else:
            jouts = []
        rescorer_ck, teacher_ck = Path(a.r316) / 'ckpt.pt', Path(a.r316) / 'teacher.pt'
        bprime_targets = scored if a.bprime_all else unlocked
        eff_chunk = a.bprime_chunk
        if a.smoke_verify and gpus > 1 and len(bprime_targets) >= gpus:
            # Explicit per-device smoke work plan: guarantee every GPU receives a chunk even for small visible sets
            eff_chunk = min(eff_chunk if eff_chunk > 0 else len(bprime_targets), max(1, math.ceil(len(bprime_targets) / gpus)))
        if rescorer_ck.is_file() and teacher_ck.is_file():
            bouts, binfo = run_chunked_parts(
                lambda q, out: [sys.executable, str(tools / 'predict_rescored_submission.py'), '--test', str(q), '--checkpoint', str(ck),
                                '--vocabulary', str(vocab), '--out', str(out) + '.csv', '--rescorer', str(rescorer_ck),
                                '--rescore-lambda', '1.0', '--standardize', 'consistent', '--rescore-forward-weight', '1.5', '--',
                                *READER, '--extra-depth', '0', '--extra', str(db)],
                bprime_targets, a.test, work, gpus, time.time() + (deadline_mono - time.monotonic() - a.margin_sec),
                env, 'bprime', chunk_size=eff_chunk, require_pool=True,
            )
            _check_cancelled()
            record['bprime_chunks'] = binfo
        else:
            bouts, binfo = [], {}
            record['bprime_skipped'] = 'missing 316M rescorer checkpoint or teacher'
        record['bprime_seconds'] = round(time.monotonic() - t0_mono, 1)
        ours, good_bouts = {}, {Path(str(o) + '.csv'): o for o in bouts if is_rescored_bprime(o, require_pool=True)}
        unrescored_chunks, dropped_mols, dropped_ph, dropped_cands = 0, 0, 0, 0
        verified_gpus = set()
        for f in sorted(work.glob('bprime-*.csv')):
            if f in good_bouts:
                out_base = good_bouts[f]
                part_ours, st = load_rescored_bprime(out_base, require_pool=True, expected_acqs=expected_acqs)
                if part_ours:
                    gid = _gpu_id_of_out(out_base)
                    if gid is not None:
                        verified_gpus.add(gid)
                ours.update(part_ours)
                dropped_mols += st['dropped_unrescored']
                dropped_ph += st['dropped_placeholder']
                dropped_cands += st['dropped_unverified_cands']
            else:
                f.replace(f.with_name(f'unrescored-{f.name}.bad'))
                unrescored_chunks += 1
        if unrescored_chunks:
            record['bprime_unrescored_dropped'] = unrescored_chunks
        if dropped_mols:
            record['bprime_unrescored_mols_dropped'] = dropped_mols
        if dropped_ph:
            record['bprime_placeholder_dropped'] = dropped_ph
        if dropped_cands:
            record['bprime_unverified_cands_dropped'] = dropped_cands
        pools = {}
        for out in jouts:
            f = Path(str(out) + '.json')
            if f.exists():
                pools.update(json.loads(f.read_text())['molecules'])
        record['bprime_verified_mols'] = len(ours)
        record['bprime_gpus_verified'] = sorted(verified_gpus)
        if a.smoke_verify:
            need_gpus = min(gpus, len(bprime_targets)) if bprime_targets else 0
            target_set = set(bprime_targets)
            dropped_poison = list(binfo.get('dropped_mols', []))
            missing_targets = sorted(target_set - set(ours))
            smoke_ok = (
                bool(target_set)
                and (not missing_targets)
                and (not dropped_poison)
                and (sorted(verified_gpus) == list(range(need_gpus)))
                and (unrescored_chunks == 0)
            )
            record['smoke_verify_ok'] = smoke_ok
            if missing_targets:
                record['smoke_missing_targets'] = len(missing_targets)
            if not smoke_ok:
                _atomic_copy(his_copy, sub)
                return done(
                    f'smoke_verify_failed (verified_mols={len(target_set) - len(missing_targets)}/{len(target_set)}, dropped={len(dropped_poison)}, verified_gpus={sorted(verified_gpus)}/{list(range(need_gpus))}); his lists stay',
                    exit_code=2,
                )
        if not unlocked:
            return done('smoke_bprime_only_all_locked; his lists stay')
        if not ours and not pools:
            return done('baseline_only_no_verified_bprime; his lists stay')
        from casmi.metric import keys_of
        from keith_router import reorder
        judged_set = set(judged)
        unlocked_set = set(unlocked)
        kc = keys_of(sorted({s for m in unlocked for s in his[m] + ours.get(m, [])} | {s for v in pools.values() for s in v['pool']['smiles']}), workers=4)
        key = lambda s: kc[s][0] if s in kc else None

        def build(protect):
            fired, new_rows, actually_judged = dict(inserted=0, judge=0, judge_changed=0, changed=0, no_bprime=0, reverted_shape=0, reverted_exc=0), [], set()
            for r in rows:
                m = r['molecule_id']
                h = his[m]
                if m in unlocked_set:
                    try:
                        pk = set(sig[m]['keys'])
                        re_ = reorder(h[:25], pools[m]['pool'], key, JUDGE_WEIGHT) if (judge_active and m in judged_set and m in pools) else None
                        if re_ is not None and (len(re_) != len(h[:25]) or set(re_) != set(h[:25])):
                            re_ = None
                        fired['no_bprime'] += int(m not in ours)
                        opts = dict(lock=True, insert_margin=math.inf, insert_all=True,
                                    judge_tau=0.0 if (re_ is not None) else None,
                                    protect=protect, insert_n=3,
                                    skip=(lambda x, pk=pk: key(x) in pk) if a.r1 else None)
                        new, reverted = fuse_one_molecule(h, ours.get(m, []), re_, sig[m], key, opts)
                        fired['reverted_shape'] += int(reverted)
                        if not reverted and re_ is not None:
                            actually_judged.add(m)
                            fired['judge'] += 1
                            fired['judge_changed'] += int(re_ != h[:25])
                        fired['inserted'] += int(not reverted and m in ours and new[:25] != (re_ or h[:25]))
                        fired['changed'] += int(new != h)
                        r = dict(r, smiles=';'.join(new))
                    except Exception:
                        fired['reverted_exc'] += 1
                new_rows.append(r)
            return new_rows, fired, actually_judged

        new_rows, fired, actually_judged = build(a.protect)
        record.update(fired)
        if a.smoke_verify and (fired['reverted_shape'] > 0 or fired['reverted_exc'] > 0):
            record['smoke_verify_ok'] = False
            _atomic_copy(his_copy, sub)
            return done(f'smoke_verify_failed (reverted_shape={fired["reverted_shape"]}, reverted_exc={fired["reverted_exc"]}); his lists stay', exit_code=2)
        staged = sub.with_name(sub.name + '.fused.tmp')
        with open(staged, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(new_rows)
        chk = list(csv.DictReader(open(staged)))
        validate_fused_rows(chk, rows, unlocked_set, actually_judged, a.protect)
        _check_cancelled()
        staged.replace(sub)
        _atomic_copy(sub, f46_copy)
        fallback_ref[0] = f46_copy
        record['f46_committed'] = True
        record['f46_sha256'] = hashlib.sha256(f46_copy.read_bytes()).hexdigest()[:16]

        # --- Tier-2 optional upgrade (strictly nested: any failure restores verified F46, NEVER bare D9!) ---
        tier2_active = (a.blend_mode != 'off') or (a.dark_top_score >= 0.0)
        if tier2_active:
            t2_mono = time.monotonic()
            try:
                if a.force_fail_blend:
                    raise RuntimeError('forced Tier-2 failure (--force-fail-blend)')
                f46_map = {r['molecule_id']: [s for s in r['smiles'].split(';') if s] for r in new_rows}
                # Compute dark-lambda quantile over the FULL unlocked query roster BEFORE any chunking or scoring.
                dark_lam_set, dark_lam_cut = (
                    select_dark_lam_mids(sig, unlocked_set, a.blend_dark_top_score, max_frac=a.blend_dark_max_frac)
                    if (a.blend_mode == 'junion_safe' and a.blend_dark_top_score >= 0.0 and a.blend_dark_lam > 0.0)
                    else (set(), None)
                )
                blend_scores = {}
                big_decoded = {}
                big_n_eligible = 0
                big_n_eligible_all_unlocked = 0
                big_n_selected = 0
                big_truncated = False
                big_n_novel_queued = 0
                big_n_novel_scored = 0
                big_stopped_by_wall_budget = False
                big_elapsed_sec = 0.0
                big_chunks_info = None
                big_novel_by_mid = {}
                needs_316_pool = (a.blend_mode in ('soft25', 'junion_safe')) and (a.blend_lam != 0.0 or a.smoke_verify)
                if needs_316_pool:
                    if not (rescorer_ck.is_file() and teacher_ck.is_file()):
                        raise RuntimeError('missing 316M checkpoint for Tier-2 score-pool')
                    bt_cands = list(bprime_targets) if a.smoke_verify else [m for m in unlocked if m in ours or a.blend_mode == 'soft25']
                    # Optional opt-in IB-045 gated big300i B128 decode (strictly fail-closed to long11-only).
                    if a.blend_mode == 'junion_safe' and a.big_decode_gate_ts is not None and a.blend_lam != 0.0:
                        try:
                            _, big_n_eligible_all_unlocked, _ = select_big_decode_mids(
                                sig, unlocked, a.big_decode_gate_ts, max_mols=None,
                            )
                            big_pool_cands = [m for m in unlocked if m in ours]
                            big_sel, big_n_eligible, big_truncated = select_big_decode_mids(
                                sig, big_pool_cands, a.big_decode_gate_ts, max_mols=a.big_max_mols,
                            )
                            big_n_selected = len(big_sel)
                            big_ck_path = Path(str(a.big_ckpt).strip()) if str(a.big_ckpt or '').strip() else rescorer_ck
                            if big_sel:
                                if not big_ck_path.is_file():
                                    big_chunks_info = dict(skipped='missing_big_ckpt', extra_mz_shift_applied=False)
                                else:
                                    big_hard_dl = deadline_mono - max(900.0, float(a.blend_margin_sec) + 300.0)
                                    big_decoded, big_chunks_info = run_big_decode_chunks(
                                        tools, big_ck_path, vocab, big_sel, a.test, work, gpus,
                                        a.big_wall_budget_min, big_hard_dl, env,
                                        beams=a.big_beam, top_k=a.big_top_k,
                                        group=a.big_group, chunk_size=a.big_chunk,
                                    )
                                    _check_cancelled()
                                    big_stopped_by_wall_budget = bool(big_chunks_info.get('stopped_by_wall_budget', False))
                                    big_elapsed_sec = float(big_chunks_info.get('elapsed_sec', 0.0))
                                    assert big_chunks_info.get('extra_mz_shift_applied') is False
                                    new_big_smis = sorted({
                                        s for v in big_decoded.values()
                                        for s in v[:max(0, int(a.big_top_k))]
                                        if isinstance(s, str) and s and s not in kc
                                    })
                                    if new_big_smis:
                                        kc.update(keys_of(new_big_smis, workers=4))
                        except Exception as big_exc:
                            # Fail closed strictly to long11-only (never drop Tier-2 or D9 due to big300i decode).
                            big_decoded = {}
                            big_chunks_info = dict(
                                fallback='long11_only',
                                error_type=type(big_exc).__name__,
                                extra_mz_shift_applied=False,
                            )
                    # Schedule darkest-first so any deadline cut drops confident C2 rows first
                    bt_cands.sort(key=lambda m: (
                        float(sig[m]['top_score']) if sig[m].get('top_score') is not None else 1e9,
                        float(sig[m]['z_gap12']) if sig[m].get('z_gap12') is not None else 1e9,
                        m,
                    ))
                    union_pools = {}
                    req_smis = {}
                    for m in bt_cands:
                        head_m = [s for s in his[m][:25] if isinstance(s, str) and s]
                        big_part = []
                        if a.blend_mode == 'junion_safe':
                            b_part = []
                            sk = {key(s) for s in head_m} - {None}
                            for s in ours.get(m, [])[:int(a.blend_b_cap)]:
                                if not isinstance(s, str) or not s:
                                    continue
                                km = key(s)
                                if km is None or km in sk:
                                    continue
                                sk.add(km)
                                b_part.append(s)
                            if m in big_decoded:
                                big_seen_m = set()
                                for s in big_decoded[m][:max(0, int(a.big_top_k))]:
                                    if not isinstance(s, str) or not s:
                                        continue
                                    km = key(s)
                                    if km is None or km in big_seen_m:
                                        continue
                                    big_seen_m.add(km)
                                    if km in sk:
                                        continue
                                    sk.add(km)
                                    big_part.append(s)
                                if big_part:
                                    big_novel_by_mid[m] = list(big_part)
                                    big_n_novel_queued += len(big_part)
                        else:
                            b_part = []
                        req_u = sorted(set(head_m) | set(b_part))
                        smis_u = sorted(set(req_u) | set(big_part)) if big_part else req_u
                        if smis_u:
                            union_pools[m] = {'smiles': smis_u}
                            req_smis[m] = tuple(req_u)
                    stop_admit = deadline_mono - max(600.0, float(a.blend_margin_sec))
                    hard_kill = deadline_mono - 180.0
                    blend_scores, bl_info = run_blend_score_pool(
                        tools, rescorer_ck, vocab, union_pools, list(union_pools.keys()),
                        a.test, expected_acqs, work, gpus, stop_admit, hard_kill, env,
                        chunk_size=a.blend_chunk, smoke_verify=a.smoke_verify,
                        req_smis_by_mid=req_smis,
                    )
                    _check_cancelled()
                    big_n_novel_scored = sum(
                        1 for m_b, bp_l in big_novel_by_mid.items()
                        if m_b in blend_scores
                        for s_b in bp_l if s_b in blend_scores[m_b]
                    )
                    record['blend_chunks'] = bl_info
                    record['blend_targets'] = len(union_pools)
                    record['blend_full_cov_mols'] = len(blend_scores)
                    record['blend_verified_mols'] = len(blend_scores)
                    record['blend_gpus_verified'] = bl_info.get('verified_gpus', [])
                    record['blend_oov_d9_smiles'] = int(bl_info.get('oov_cands', 0))
                    record['blend_sec_per_cand_acq'] = bl_info.get('sec_per_cand_acq')
                    if a.smoke_verify:
                        need_bg = min(gpus, len(union_pools)) if union_pools else 0
                        miss_bm = len(set(union_pools) - set(blend_scores))
                        if (len(union_pools) == 0) or miss_bm > 0 or sorted(bl_info.get('verified_gpus', [])) != list(range(need_bg)) or bl_info.get('chunks_failed', 0) > 0:
                            raise RuntimeError(f'blend smoke verify failed (targets={len(union_pools)}, full_cov={len(blend_scores)}, miss={miss_bm}, gpus={bl_info.get("verified_gpus")}/{list(range(need_bg))}, failed={bl_info.get("chunks_failed")})')

                # Resolve optional SD floors (fixed float or batch_median over fully-scored D9 heads)
                import numpy as _np
                def _resolve_sd_floor(spec_s, col_i):
                    sv = str(spec_s).strip().lower()
                    if sv == 'batch_median':
                        sds = []
                        for m, mp in blend_scores.items():
                            if m not in unlocked_set and not a.smoke_verify:
                                continue
                            vs = [mp.get(s) for s in his[m][:25]]
                            if len(vs) >= 2 and all(v is not None for v in vs):
                                sds.append(float(_np.std([v[col_i] for v in vs])))
                        return float(_np.median(sds)) if sds else 0.0
                    return max(0.0, float(spec_s))
                sdf_t = _resolve_sd_floor(a.blend_sd_floor_tot, 0) if blend_scores else 0.0
                sdf_f = _resolve_sd_floor(a.blend_sd_floor_fwd, 1) if blend_scores else 0.0
                record['blend_sd_floor_used'] = [round(sdf_t, 4), round(sdf_f, 4)]

                t2_rows, protect_map = [], {}
                t2_eligible, t2_applied, t2_changed, t2_fallback, t2_dark_fb, t2_dark, t2_r1f = 0, 0, 0, 0, 0, 0, 0
                c3lift_rows_tot, c3lift_mols_tot, dark_lam_fired = 0, 0, 0
                big_applied_mols, big_consensus_hits_tot, big_novel_used_tot = 0, 0, 0
                head_only_s2p_n_applied, head_only_s2p_n_swapped = 0, 0
                dual_c3_rows_tot, dual_c3_fired_tot, dual_c3_elig_tot = 0, 0, 0
                dual_c3_reasons = Counter()
                any_sig = next(iter(sig.values()), {})
                dual_col_req = str(a.blend_dual_c3_col or '').strip()
                dual_col_present = (dual_col_req in (any_sig.get('dual_cols_present') or ())) if dual_col_req else False
                dual_ext_present = bool(any_sig.get('has_extlib_cols', False))
                band_cov = {b: {'eligible': 0, 'full_cov': 0, 'applied': 0} for b in ('le_060', '060_080', 'gt_080', 'missing')}
                def _band(v):
                    if v is None or not math.isfinite(float(v)):
                        return 'missing'
                    fv = float(v)
                    return 'le_060' if fv <= 0.60 else ('060_080' if fv <= 0.80 else 'gt_080')
                for r in rows:
                    m = r['molecule_id']
                    if m not in unlocked_set:
                        t2_rows.append(r)
                        continue
                    h = his[m]
                    f46_r = f46_map[m]
                    ts_v = sig[m].get('top_score')
                    bnd = _band(ts_v)
                    is_dark = (a.dark_top_score >= 0.0) and (ts_v is not None) and math.isfinite(float(ts_v)) and (float(ts_v) <= float(a.dark_top_score))
                    if a.blend_mode == 'junion_safe' and a.blend_lam != 0.0:
                        if ours.get(m):
                            t2_eligible += 1
                            band_cov[bnd]['eligible'] += 1
                            if m in blend_scores:
                                band_cov[bnd]['full_cov'] += 1
                        use_dark_lam = m in dark_lam_set
                        lam_m = float(a.blend_dark_lam) if use_dark_lam else float(a.blend_lam)
                        st_m = {}
                        out_m, ap_m = blend_joint_union(
                            h, f46_r, sig[m], ours.get(m, []), blend_scores.get(m), key,
                            lam=lam_m, b_floor=a.blend_b_floor, fw=a.blend_fw,
                            b_cap=a.blend_b_cap, protect_r1=a.blend_protect_r1,
                            sd_floor_t=sdf_t, sd_floor_f=sdf_f, clip_z=a.blend_clip_z,
                            safe_f46_floor=True, lift_c3_rows=bool(a.blend_lift_c3), stats_out=st_m,
                            dual_c3_col=dual_col_req,
                            dual_c3_ratio=a.blend_dual_c3_ratio,
                            dual_c3_scale=a.blend_dual_c3_scale,
                            dual_c3_d3_margin=a.blend_dual_c3_d3_margin,
                            dual_c3_min_z=a.blend_dual_c3_min_z,
                            dual_c3_sd_floor=a.blend_dual_c3_sd_floor,
                            dual_c3_extlib_mode=a.blend_dual_c3_extlib_mode,
                            dual_c3_extlib_cos=a.blend_dual_c3_extlib_cos,
                            dual_c3_extlib_m2=a.blend_dual_c3_extlib_m2,
                            big_smis=(big_decoded.get(m) if (a.big_decode_gate_ts is not None and m in big_decoded) else None),
                            big_top_k=a.big_top_k,
                            big_consensus_beta=a.big_consensus_beta,
                            big_novel_pen_z3=a.big_novel_pen_z3,
                            head_only_s2p_k=a.head_only_s2p_k,
                            head_only_s2p_floor=a.head_only_s2p_floor,
                            head_only_s2p_alpha=a.head_only_s2p_alpha,
                            head_only_s2p_min_count=a.head_only_s2p_min_count,
                        )
                        if ap_m:
                            t2_applied += 1
                            band_cov[bnd]['applied'] += 1
                            if use_dark_lam:
                                dark_lam_fired += 1
                            if st_m.get('big_active'):
                                big_applied_mols += 1
                                big_consensus_hits_tot += int(st_m.get('big_consensus_hits', 0))
                                big_novel_used_tot += int(st_m.get('big_novel_used', 0))
                            if st_m.get('head_only_s2p_applied'):
                                head_only_s2p_n_applied += 1
                            if st_m.get('head_only_s2p_swapped'):
                                head_only_s2p_n_swapped += 1
                            rl_n = int(st_m.get('rows_lifted', 0))
                            if rl_n > 0:
                                c3lift_rows_tot += rl_n
                                c3lift_mols_tot += 1
                            if dual_col_req:
                                dr = str(st_m.get('dual_c3_reason', 'unknown'))
                                dual_c3_reasons[dr] += 1
                                if dr in ('fired', 'eligible_nofire'):
                                    dual_c3_elig_tot += 1
                                drl = int(st_m.get('dual_c3_rows_lifted', 0))
                                if drl > 0:
                                    dual_c3_rows_tot += drl
                                    dual_c3_fired_tot += 1
                            protect_map[m] = 1 if a.blend_protect_r1 else 0
                        else:
                            t2_fallback += 1
                            out_m = f46_r
                            protect_map[m] = a.protect
                    elif a.blend_mode == 'soft25' and a.blend_lam != 0.0:
                        t2_eligible += 1
                        band_cov[bnd]['eligible'] += 1
                        if m in blend_scores:
                            band_cov[bnd]['full_cov'] += 1
                        re_h, ap_m = blend_soft_reorder_d9(
                            h, sig[m], blend_scores.get(m), lam=a.blend_lam, fw=a.blend_fw,
                            protect_r1=a.blend_protect_r1, sd_floor_t=sdf_t, sd_floor_f=sdf_f,
                            clip_z=a.blend_clip_z,
                        )
                        p_use = int(a.dark_protect) if is_dark else int(a.protect)
                        if is_dark:
                            t2_dark += 1
                        if ap_m:
                            out_m = _fuse_insert_preserve(re_h, ours.get(m, []), key, protect=p_use, insert_n=3)
                            t2_applied += 1
                            band_cov[bnd]['applied'] += 1
                            protect_map[m] = 1 if a.blend_protect_r1 else 0
                        elif is_dark:
                            out_m = _fuse_insert_preserve(h, ours.get(m, []), key, protect=p_use, insert_n=3)
                            t2_dark_fb += 1
                            protect_map[m] = p_use
                        else:
                            out_m = f46_r
                            t2_fallback += 1
                            protect_map[m] = a.protect
                    elif is_dark:
                        t2_eligible += 1
                        band_cov[bnd]['eligible'] += 1
                        p_use = int(a.dark_protect)
                        out_m = _fuse_insert_preserve(h, ours.get(m, []), key, protect=p_use, insert_n=3)
                        t2_dark += 1
                        t2_applied += 1
                        band_cov[bnd]['applied'] += 1
                        protect_map[m] = p_use
                    else:
                        out_m = f46_r
                        protect_map[m] = a.protect
                    if out_m != f46_r:
                        t2_changed += 1
                    if out_m and h and out_m[0] != h[0]:
                        t2_r1f += 1
                    t2_rows.append(dict(r, smiles=';'.join(out_m)))

                t2_staged = sub.with_name(sub.name + '.blend.tmp')
                with open(t2_staged, 'w', newline='') as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(t2_rows)
                t2_chk = list(csv.DictReader(open(t2_staged)))
                validate_fused_rows(t2_chk, rows, unlocked_set, actually_judged, a.protect, protect_map=protect_map)
                if a.blend_lam == 0.0 and a.dark_top_score < 0.0:
                    if t2_staged.read_bytes() != f46_copy.read_bytes():
                        raise RuntimeError('lam=0 exact byte parity with F46 violated')
                    b_status = 'parity_noop'
                elif t2_applied > 0:
                    b_status = 'applied'
                elif t2_eligible == 0:
                    b_status = 'noop_no_eligible'
                else:
                    b_status = 'noop_zero_applied'
                if a.smoke_verify and b_status == 'noop_zero_applied':
                    raise RuntimeError(f'blend smoke verify failed: 0/{t2_eligible} eligible molecules applied (fallback={t2_fallback})')
                if a.smoke_verify and dual_col_req:
                    if not dual_col_present:
                        raise RuntimeError(f'dual_c3 smoke verify failed: required column {dual_col_req!r} missing from pool parquet')
                    if str(a.blend_dual_c3_extlib_mode) != 'off' and not dual_ext_present:
                        raise RuntimeError('dual_c3 smoke verify failed: extlib guard columns missing from pool parquet')
                _check_cancelled()
                t2_staged.replace(sub)
                record.update(blend_status=b_status, blend_eligible_mols=t2_eligible,
                              blend_applied_mols=t2_applied, blend_changed_mols=t2_changed,
                              blend_fallback_f46_mols=t2_fallback, blend_dark_only_fallback_mols=t2_dark_fb,
                              dark_p1_fired=t2_dark, blend_r1_flips=t2_r1f,
                              c3lift_enabled=bool(a.blend_lift_c3), c3lift_rows_lifted=c3lift_rows_tot,
                              c3lift_mols=c3lift_mols_tot,
                              dual_c3_col=dual_col_req, dual_c3_col_present=dual_col_present,
                              dual_c3_extlib_cols_present=dual_ext_present,
                              dual_c3_extlib_mode=(str(a.blend_dual_c3_extlib_mode) if dual_col_req else 'off'),
                              dual_c3_eligible_mols=dual_c3_elig_tot, dual_c3_fired_mols=dual_c3_fired_tot,
                              dual_c3_rows_lifted=dual_c3_rows_tot,
                              dual_c3_vetoed_extlib=int(dual_c3_reasons.get('vetoed_extlib', 0)),
                              dual_c3_reasons=dict(sorted(dual_c3_reasons.items())),
                              dark_lam_selected_mols=len(dark_lam_set), dark_lam_fired_mols=dark_lam_fired,
                              dark_lam_fire_rate=round(dark_lam_fired / max(1, len(unlocked_set)), 4) if dark_lam_set else 0.0,
                              dark_lam_cap_cutoff=(round(dark_lam_cut, 4) if dark_lam_cut is not None else None),
                              n_dark=len(dark_lam_set),
                              dark_cut_ts=(round(dark_lam_cut, 6) if dark_lam_cut is not None else None),
                              big_n_eligible=big_n_eligible,
                              big_n_eligible_all_unlocked=big_n_eligible_all_unlocked,
                              big_n_selected=big_n_selected,
                              big_truncated_by_max_mols=big_truncated,
                              big_n_decoded=len(big_decoded),
                              big_n_applied_mols=big_applied_mols,
                              big_n_novel_queued=big_n_novel_queued,
                              big_n_novel_scored=big_n_novel_scored,
                              big_n_novel_used=big_novel_used_tot,
                              big_n_consensus_hits=big_consensus_hits_tot,
                              big_stopped_by_wall_budget=big_stopped_by_wall_budget,
                              big_elapsed_sec=round(big_elapsed_sec, 2),
                              big_chunks=big_chunks_info,
                              big_decode_extra_mz_shift_applied=False,
                              head_only_s2p_n_applied=head_only_s2p_n_applied,
                              head_only_s2p_n_swapped=head_only_s2p_n_swapped,
                              blend_cov_by_band=band_cov,
                              blend_seconds=round(time.monotonic() - t2_mono, 1))
                assert record['big_decode_extra_mz_shift_applied'] is False
            except Exception as t2_exc:
                _cleanup_active_procs(grace=1.0)
                _atomic_copy(f46_copy, sub)
                record.update(blend_status='fallback_f46', blend_error=f'{type(t2_exc).__name__}: {str(t2_exc)[:200]}',
                              blend_seconds=round(time.monotonic() - t2_mono, 1))
                if a.smoke_verify:
                    record['smoke_verify_ok'] = False
                    return done(f'blend_smoke_failed ({type(t2_exc).__name__}: {str(t2_exc)[:160]}); f46 lists stay', exit_code=2)
                return done('fused_f46_fallback')

        for p_alt in a.alt_protect:                   # offline comparison only: runs AFTER production commit, isolated
            try:
                alt_rows, alt_fired, alt_judged = build(p_alt)
                alt_staged = sub.with_name(f'submission.alt-protect{p_alt}.csv.tmp')
                with open(alt_staged, 'w', newline='') as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(alt_rows)
                alt_chk = list(csv.DictReader(open(alt_staged)))
                validate_fused_rows(alt_chk, rows, unlocked_set, alt_judged, p_alt)
                alt_staged.replace(sub.with_name(f'submission.alt-protect{p_alt}.csv'))
                record[f'alt_protect{p_alt}'] = alt_fired
            except Exception as alt_exc:
                record[f'alt_protect{p_alt}_error'] = f'{type(alt_exc).__name__}: {str(alt_exc)[:160]}'
        return done('fused_blended' if tier2_active else 'fused')
    except Exception as exc:
        _cleanup_active_procs(grace=1.0)
        _atomic_copy(fallback_ref[0], sub)
        fb_lbl = 'f46' if fallback_ref[0] == f46_copy else 'his'
        if a.smoke_verify:
            record['smoke_verify_ok'] = False
            return done(f'failed ({type(exc).__name__}: {str(exc)[:200]}); {fb_lbl} lists stay', exit_code=2)
        return done(f'failed ({type(exc).__name__}: {str(exc)[:200]}); {fb_lbl} lists stay')


if __name__ == '__main__':
    main()
