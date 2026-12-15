"""MIT ICEBERG PubChem Atlas (91.4M Precomputed MS/MS Spectra) Compact Binary Retrieval & Reranking Index.

Host-approved (`[745134]`) reproducible retriever, compact 5-byte/peak multi-CE binary indexer, and
Numba-accelerated Pos + Neg + Non-canonical-adduct spectral cosine / modified-cosine / spectral-entropy
reranker built directly from MIT Coley Lab's public HTTP bulk MGF endpoint:

    GET https://iceberg-ms.mit.edu/download_mgf?formula=<HILL_FORMULA>&adduct=[M+H]+  (or [M-H]-)

Key design properties:
  1. Polite, resumable HTTP streaming client (`urllib3` keep-alive pool, adaptive backoff & global cooldown
     on 429/5xx, strict `text/plain` MGF validation to reject HTML not-found pages immediately, SQLite manifest).
  2. Exact streaming MGF parser:
     - Merges duplicate fragment m/z peaks within `0.1 mDa` (`uint32` `round(mz * 10000)` grid).
     - Numerically sorts all collision-energy blocks per structure (MIT emits lexicographic CE order!).
     - Extracts 4 compact spectral channels x Top-32 peaks (`uint32` mz_q + `uint8` `round(sqrt(it/max)*255)` = `5 B/peak`):
         * Slot 0: Low CE  (~NCE 20%)
         * Slot 1: Med CE  (~NCE 50%)
         * Slot 2: High CE (~NCE 80%)
         * Slot 3: Merged Stepped-CE (L1-normalized average across NCE 15%..90%, ideal for stepped/ramped timsTOF!)
     - Canonicalizes every unique molecule ONCE to official CASMI `v13_key` (RDKit stereo-stripped tautomer IK14),
       reusing a thread-safe `raw_ik14 -> v13_key` cache across `[M+H]+` and `[M-H]-`.
  3. Sharded + consolidated memory-mapped binary index (`v13_key`, `raw_ik14`, `formula`, `exact_mass`) supporting
     O(log N) lookups by `v13_key`, `formula`, or neutral `exact_mass` window (`±ppm`).
  4. Blazing-fast `@nb.njit` spectral scorer (`score_atlas_candidates`) computing:
     - Sqrt-Cosine (`cos`), Stein-Scott Mass-Weighted Cosine (`wcos`), Modified/Shifted Cosine (`modcos` for
       non-`[M+H]+` / non-`[M-H]-` adducts like `[M+NH4]+`, `[M+Na]+`, `[M+CH2O2-H]-`), and Li et al. (2021)
       Dynamic Spectral Entropy Similarity (`entropy`), with CE-matched + merged + best-slot aggregation.
"""

from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numba as nb
import numpy as np
import urllib3
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from .chem import (
    ELECTRON_MASS_DA,
    ENVEDA_LIBS,
    PROTON_MASS_DA,
    canonicalize_smiles_to_ik14,
)

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Constants & Canonical Hill Formula Utilities
# ---------------------------------------------------------------------------

ICEBERG_ATLAS_BASE_URL = "https://iceberg-ms.mit.edu/download_mgf"
ADDUCT_POS = "[M+H]+"
ADDUCT_NEG = "[M-H]-"
VALID_ADDUCTS = (ADDUCT_POS, ADDUCT_NEG)

N_CE_SLOTS = 4          # 0=Low(~NCE20), 1=Med(~NCE50), 2=High(~NCE80), 3=Merged stepped-CE
MAX_PEAKS = 32          # Top-32 peaks per slot
MZ_SCALE = 10000.0      # 0.1 mDa quantization (uint32)
INV_MZ_SCALE = 1.0 / MZ_SCALE
IT_SCALE = 255.0        # sqrt(it/max) quantization (uint8)
INV_IT_SCALE = 1.0 / IT_SCALE

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_CHARGE_SUFFIX_RE = re.compile(r"[+-]\d*$")


def canonicalize_hill_formula(formula: str) -> str:
    """Return exact IUPAC Hill-system neutral chemical formula (C, then H, then alphabetical)."""
    if not isinstance(formula, str):
        return ""
    s = formula.strip()
    if not s:
        return ""
    # Strip trailing net-charge marker if present (e.g. C15H11O6+ -> C15H11O6)
    s = _CHARGE_SUFFIX_RE.sub("", s).strip()
    if not s or any(ch in s for ch in " .+-()[]"):
        return ""
    counts: dict[str, int] = {}
    pos = 0
    for m in _FORMULA_TOKEN_RE.finditer(s):
        if m.start() != pos:
            return ""
        pos = m.end()
        elem = m.group(1)
        cnt = int(m.group(2)) if m.group(2) else 1
        if cnt > 0:
            counts[elem] = counts.get(elem, 0) + cnt
    if pos != len(s) or not counts:
        return ""

    parts: list[str] = []
    if "C" in counts:
        c_cnt = counts.pop("C")
        parts.append("C" if c_cnt == 1 else f"C{c_cnt}")
        if "H" in counts:
            h_cnt = counts.pop("H")
            parts.append("H" if h_cnt == 1 else f"H{h_cnt}")
    for elem in sorted(counts):
        cnt = counts[elem]
        parts.append(elem if cnt == 1 else f"{elem}{cnt}")
    return "".join(parts)


def formula_from_smiles(smiles: str) -> str:
    """Compute canonical Hill formula from SMILES via RDKit."""
    if not isinstance(smiles, str) or not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        return canonicalize_hill_formula(rdMolDescriptors.CalcMolFormula(mol))
    except Exception:
        return ""


def smiles_to_raw_ik14(smiles: str) -> str:
    """Compute stereo-stripped InChIKey14 (without TautomerEnumerator) matching MIT Atlas `INCHIKEY[:14]`.

    Empirical Phase-1 pilot proof: matching strictly on exact `raw_ik14` prevents rare non-NIST'23 PubChem
    tautomers from impersonating NIST'23-gated structures under `v13` tautomer collapse (+0.232 Pos MRR@25!).
    """
    if not isinstance(smiles, str) or not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        Chem.RemoveStereochemistry(mol)
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if ik and len(ik) >= 14 else ""
    except Exception:
        return ""


def adduct_subdir(adduct: str) -> str:
    if adduct == ADDUCT_POS:
        return "pos"
    if adduct == ADDUCT_NEG:
        return "neg"
    raise ValueError(f"Unsupported Atlas adduct: {adduct!r}; expected one of {VALID_ADDUCTS}")


# ---------------------------------------------------------------------------
# Numba C-Speed Peak Merging, Quantization & Spectral Similarity Kernels
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _merge_and_quantize_peaks_nb(
    raw_mz_q: np.ndarray,
    raw_it: np.ndarray,
    max_peaks: int = MAX_PEAKS,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge peaks within 0.1 mDa (<=1 unit on 1e4 grid), take Top-K by intensity, quantize & sort by m/z.

    Returns fixed-length `(mz_q[max_peaks]: uint32, it_q[max_peaks]: uint8)` with valid peaks sorted
    strictly ascending in `0..k-1` and zeros in `k..max_peaks-1`.
    """
    out_mz = np.zeros(max_peaks, dtype=np.uint32)
    out_it = np.zeros(max_peaks, dtype=np.uint8)
    n = len(raw_mz_q)
    if n == 0:
        return out_mz, out_it

    order = np.argsort(raw_mz_q)
    # Pass 1: merge peaks within <= 1 quantized unit (0.1 mDa)
    m_mz = np.empty(n, dtype=np.uint32)
    m_it = np.empty(n, dtype=np.float64)
    m_cnt = 0

    cur_mz = raw_mz_q[order[0]]
    cur_it = raw_it[order[0]]
    cur_best_it = cur_it
    cur_best_mz = cur_mz

    for idx in range(1, n):
        q = raw_mz_q[order[idx]]
        v = raw_it[order[idx]]
        if v <= 0.0:
            continue
        if cur_it <= 0.0:
            cur_mz = q
            cur_it = v
            cur_best_it = v
            cur_best_mz = q
            continue
        if q - cur_mz <= 1:
            cur_it += v
            if v > cur_best_it:
                cur_best_it = v
                cur_best_mz = q
        else:
            m_mz[m_cnt] = cur_best_mz
            m_it[m_cnt] = cur_it
            m_cnt += 1
            cur_mz = q
            cur_it = v
            cur_best_it = v
            cur_best_mz = q

    if cur_it > 0.0:
        m_mz[m_cnt] = cur_best_mz
        m_it[m_cnt] = cur_it
        m_cnt += 1

    if m_cnt == 0:
        return out_mz, out_it

    max_v = 0.0
    for i in range(m_cnt):
        if m_it[i] > max_v:
            max_v = m_it[i]
    if max_v <= 0.0:
        return out_mz, out_it

    # Select Top-max_peaks by intensity
    if m_cnt > max_peaks:
        top_idx = np.argsort(-m_it[:m_cnt])[:max_peaks]
        k = max_peaks
        sel_mz = np.empty(k, dtype=np.uint32)
        sel_it = np.empty(k, dtype=np.float64)
        for i in range(k):
            j = top_idx[i]
            sel_mz[i] = m_mz[j]
            sel_it[i] = m_it[j]
    else:
        k = m_cnt
        sel_mz = m_mz[:k].copy()
        sel_it = m_it[:k].copy()

    # Sort selected peaks ascending by mz_q and quantize sqrt(it/max)*255
    s_ord = np.argsort(sel_mz)
    w_pos = 0
    for i in range(k):
        j = s_ord[i]
        rel = sel_it[j] / max_v
        if rel <= 0.0:
            continue
        q_it = int(np.rint(np.sqrt(rel) * IT_SCALE))
        if q_it < 1:
            continue
        if q_it > 255:
            q_it = 255
        out_mz[w_pos] = sel_mz[j]
        out_it[w_pos] = np.uint8(q_it)
        w_pos += 1

    return out_mz, out_it


@nb.njit(cache=True)
def _prep_query_spectrum_nb(
    mz: np.ndarray,
    inten: np.ndarray,
    prec_mz: float,
    max_peaks: int = 128,
    floor_rel: float = 0.001,
    mask_prec_da: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clean query spectrum and precompute `(mz_asc, sqrt_unit, wsqrt_unit, ent_prob)` arrays."""
    empty = np.empty(0, dtype=np.float64)
    n = len(mz)
    if n == 0:
        return empty, empty, empty, empty

    mz_cap = prec_mz - mask_prec_da if mask_prec_da > 0.0 else prec_mz + 1.5
    imax = 0.0
    for i in range(n):
        if mz[i] > 0.0 and mz[i] <= mz_cap and inten[i] > imax:
            imax = inten[i]
    if imax <= 0.0:
        return empty, empty, empty, empty

    # Keep peaks above floor and within m/z cap
    cnt = 0
    thresh = floor_rel * imax
    for i in range(n):
        if mz[i] > 0.0 and mz[i] <= mz_cap and inten[i] >= thresh:
            cnt += 1
    if cnt == 0:
        return empty, empty, empty, empty

    kmz = np.empty(cnt, dtype=np.float64)
    kit = np.empty(cnt, dtype=np.float64)
    p = 0
    for i in range(n):
        if mz[i] > 0.0 and mz[i] <= mz_cap and inten[i] >= thresh:
            kmz[p] = mz[i]
            kit[p] = inten[i]
            p += 1

    # Merge query peaks within 0.005 Da (5 mDa) to avoid split-centroid double matching
    ord_m = np.argsort(kmz)
    mmz = np.empty(cnt, dtype=np.float64)
    mit = np.empty(cnt, dtype=np.float64)
    mc = 0
    cm = kmz[ord_m[0]]
    ci = kit[ord_m[0]]
    bm = cm
    bi = ci
    for idx in range(1, cnt):
        m = kmz[ord_m[idx]]
        v = kit[ord_m[idx]]
        if m - cm <= 0.005:
            ci += v
            if v > bi:
                bi = v
                bm = m
        else:
            mmz[mc] = bm
            mit[mc] = ci
            mc += 1
            cm = m
            ci = v
            bm = m
            bi = v
    mmz[mc] = bm
    mit[mc] = ci
    mc += 1

    if mc > max_peaks:
        top = np.argsort(-mit[:mc])[:max_peaks]
        fmz = np.empty(max_peaks, dtype=np.float64)
        fit = np.empty(max_peaks, dtype=np.float64)
        for i in range(max_peaks):
            fmz[i] = mmz[top[i]]
            fit[i] = mit[top[i]]
        o2 = np.argsort(fmz)
        fmz = fmz[o2]
        fit = fit[o2]
        mc = max_peaks
    else:
        fmz = mmz[:mc]
        fit = mit[:mc]

    # 1) Sqrt-cosine unit vector
    q_sqrt = np.sqrt(fit)
    n_s = np.sqrt(np.sum(q_sqrt * q_sqrt))
    if n_s > 0.0:
        q_sqrt /= n_s

    # 2) Stein-Scott mass-weighted sqrt-cosine unit vector: mz^0.5 * it^0.5
    q_wsqrt = np.sqrt(fmz) * np.sqrt(fit)
    n_w = np.sqrt(np.sum(q_wsqrt * q_wsqrt))
    if n_w > 0.0:
        q_wsqrt /= n_w

    # 3) Li et al. (2021) dynamic entropy-weighted probabilities
    q_ent = fit / np.sum(fit)
    h = 0.0
    for i in range(mc):
        x = q_ent[i]
        if x > 1e-12:
            h -= x * np.log(x)
    if h < 3.0:
        pw = 0.25 + 0.25 * h
        s_e = 0.0
        for i in range(mc):
            q_ent[i] = q_ent[i] ** pw
            s_e += q_ent[i]
        if s_e > 0.0:
            q_ent /= s_e

    return fmz, q_sqrt, q_wsqrt, q_ent


@nb.njit(cache=True)
def _score_one_ref_slot_nb(
    q_mz: np.ndarray,
    q_sqrt: np.ndarray,
    q_wsqrt: np.ndarray,
    q_ent: np.ndarray,
    q_prec: float,
    r_mz_q: np.ndarray,
    r_it_q: np.ndarray,
    r_prec: float,
    tol_da: float,
    tol_ppm: float,
    mask_prec_da: float,
    compute_modcos: bool,
) -> tuple[float, float, float, float]:
    """Score one query spectrum against one quantized reference slot -> `(cos, wcos, modcos, entropy)`."""
    nq = len(q_mz)
    if nq == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Decode reference peaks (stopping at first 0 padding)
    mz_cap = r_prec - mask_prec_da if mask_prec_da > 0.0 else 1e9
    r_cap = len(r_mz_q) if len(r_mz_q) <= len(r_it_q) else len(r_it_q)
    nr = 0
    rmz = np.empty(r_cap, dtype=np.float64)
    rsq = np.empty(r_cap, dtype=np.float64)
    rlin = np.empty(r_cap, dtype=np.float64)
    for k in range(r_cap):
        mq = r_mz_q[k]
        iq = r_it_q[k]
        if mq == 0 or iq == 0:
            break
        m_val = mq * INV_MZ_SCALE
        if m_val > mz_cap:
            continue
        sq_val = iq * INV_IT_SCALE
        rmz[nr] = m_val
        rsq[nr] = sq_val
        rlin[nr] = sq_val * sq_val
        nr += 1

    if nr == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Reference unit vectors & entropy probabilities
    n_rs = 0.0
    n_rw = 0.0
    s_lin = 0.0
    rwsq = np.empty(nr, dtype=np.float64)
    for j in range(nr):
        n_rs += rsq[j] * rsq[j]
        w_v = np.sqrt(rmz[j]) * rsq[j]
        rwsq[j] = w_v
        n_rw += w_v * w_v
        s_lin += rlin[j]
    if n_rs <= 0.0 or n_rw <= 0.0 or s_lin <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    inv_rs = 1.0 / np.sqrt(n_rs)
    inv_rw = 1.0 / np.sqrt(n_rw)

    rent = np.empty(nr, dtype=np.float64)
    h = 0.0
    for j in range(nr):
        p = rlin[j] / s_lin
        rent[j] = p
        if p > 1e-12:
            h -= p * np.log(p)
    if h < 3.0:
        pw = 0.25 + 0.25 * h
        se = 0.0
        for j in range(nr):
            rent[j] = rent[j] ** pw
            se += rent[j]
        if se > 0.0:
            for j in range(nr):
                rent[j] /= se

    # Two-pointer direct match for cos, wcos, entropy
    cos_val = 0.0
    wcos_val = 0.0
    ent_gain = 0.0
    ln4 = np.log(4.0)
    i = 0
    j = 0
    while i < nq and j < nr:
        qm = q_mz[i]
        rm = rmz[j]
        tol = tol_da
        ppm_t = qm * tol_ppm * 1e-6
        if ppm_t > tol:
            tol = ppm_t
        diff = qm - rm
        if abs(diff) <= tol:
            # Check if next j or next i is closer (tie-break to closest m/z)
            if j + 1 < nr and abs(qm - rmz[j + 1]) < abs(diff):
                j += 1
                continue
            if i + 1 < nq and abs(q_mz[i + 1] - rm) < abs(diff):
                i += 1
                continue
            cos_val += q_sqrt[i] * (rsq[j] * inv_rs)
            wcos_val += q_wsqrt[i] * (rwsq[j] * inv_rw)
            p = q_ent[i]
            q = rent[j]
            pq = p + q
            ent_gain += pq * np.log(pq) - p * np.log(p) - q * np.log(q)
            i += 1
            j += 1
        elif diff < -tol:
            i += 1
        else:
            j += 1

    ent_val = ent_gain / ln4
    if ent_val < 0.0:
        ent_val = 0.0
    elif ent_val > 1.0:
        ent_val = 1.0

    # Modified / shifted cosine (only when delta_prec != 0 and requested)
    delta = q_prec - r_prec
    if (not compute_modcos) or abs(delta) <= tol_da:
        return cos_val, wcos_val, cos_val, ent_val

    # Greedy optimal 1-to-1 matching over direct (shift=0) + shifted (shift=delta) pairs
    # Collect candidate pairs (score, qi, rj)
    max_pairs = 4 * (nq + nr)
    p_sc = np.empty(max_pairs, dtype=np.float64)
    p_qi = np.empty(max_pairs, dtype=np.int32)
    p_rj = np.empty(max_pairs, dtype=np.int32)
    npairs = 0

    for shift_mode in range(2):
        sh = 0.0 if shift_mode == 0 else delta
        ii = 0
        jj = 0
        while ii < nq and jj < nr:
            qm = q_mz[ii]
            rm_s = rmz[jj] + sh
            tol = tol_da
            ppm_t = qm * tol_ppm * 1e-6
            if ppm_t > tol:
                tol = ppm_t
            diff = qm - rm_s
            if abs(diff) <= tol:
                # Emit all matches within tol around jj
                k = jj
                while k < nr and abs(qm - (rmz[k] + sh)) <= tol:
                    if npairs < max_pairs:
                        p_sc[npairs] = q_sqrt[ii] * (rsq[k] * inv_rs)
                        p_qi[npairs] = ii
                        p_rj[npairs] = k
                        npairs += 1
                    k += 1
                ii += 1
            elif diff < -tol:
                ii += 1
            else:
                jj += 1

    if npairs == 0:
        return cos_val, wcos_val, 0.0, ent_val

    ord_p = np.argsort(-p_sc[:npairs])
    used_q = np.zeros(nq, dtype=np.uint8)
    used_r = np.zeros(nr, dtype=np.uint8)
    modcos_val = 0.0
    for idx in range(npairs):
        t = ord_p[idx]
        qi = p_qi[t]
        rj = p_rj[t]
        if used_q[qi] == 0 and used_r[rj] == 0:
            used_q[qi] = 1
            used_r[rj] = 1
            modcos_val += p_sc[t]

    return cos_val, wcos_val, modcos_val, ent_val


@nb.njit(cache=True)
def _score_batch_candidates_nb(
    q_mz: np.ndarray,
    q_sqrt: np.ndarray,
    q_wsqrt: np.ndarray,
    q_ent: np.ndarray,
    q_prec: float,
    q_ce_ev: float,          # <0 if stepped/ramped/unknown -> match against Merged slot 3
    cand_rows: np.ndarray,   # int64 (M,), -1 if absent from Atlas
    atlas_mz_q: np.ndarray,  # uint32 (N, 4, K)
    atlas_it_q: np.ndarray,  # uint8  (N, 4, K)
    atlas_mass: np.ndarray,  # float64 (N,) neutral exact mass
    atlas_fidx: np.ndarray,  # uint32 (N,)
    atlas_ce3: np.ndarray,   # float32 (F, 3)
    adduct_mass_shift: float,# +PROTON_MASS_DA for pos, -PROTON_MASS_DA for neg
    tol_da: float,
    tol_ppm: float,
    mask_prec_da: float,
    compute_modcos: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Numba scorer for ONE query spectrum against M candidate rows in the Atlas.

    Returns 6 float32 arrays of length M:
      - `ce_cos`, `ce_wcos`, `ce_modcos`, `ce_ent`: similarity against CE-matched slot (or Merged if stepped/unknown)
      - `merged_ent`: similarity against Slot 3 (Merged Stepped-CE)
      - `best_ent`: max spectral entropy similarity across all 4 slots (Low/Med/High/Merged)
    """
    m = len(cand_rows)
    out_cos = np.zeros(m, dtype=np.float32)
    out_wcos = np.zeros(m, dtype=np.float32)
    out_mcos = np.zeros(m, dtype=np.float32)
    out_ent = np.zeros(m, dtype=np.float32)
    out_ment = np.zeros(m, dtype=np.float32)
    out_bent = np.zeros(m, dtype=np.float32)

    if len(q_mz) == 0:
        return out_cos, out_wcos, out_mcos, out_ent, out_ment, out_bent

    for ci in range(m):
        ridx = cand_rows[ci]
        if ridx < 0:
            continue
        r_prec = atlas_mass[ridx] + adduct_mass_shift

        # Pick CE-matched slot
        if q_ce_ev >= 0.0:
            fi = atlas_fidx[ridx]
            d0 = abs(q_ce_ev - float(atlas_ce3[fi, 0]))
            d1 = abs(q_ce_ev - float(atlas_ce3[fi, 1]))
            d2 = abs(q_ce_ev - float(atlas_ce3[fi, 2]))
            if d0 <= d1 and d0 <= d2:
                ce_slot = 0
            elif d1 <= d2:
                ce_slot = 1
            else:
                ce_slot = 2
        else:
            ce_slot = 3

        best_e = 0.0
        for slot in range(N_CE_SLOTS):
            c_v, w_v, mc_v, e_v = _score_one_ref_slot_nb(
                q_mz, q_sqrt, q_wsqrt, q_ent, q_prec,
                atlas_mz_q[ridx, slot], atlas_it_q[ridx, slot], r_prec,
                tol_da, tol_ppm, mask_prec_da,
                compute_modcos and (slot == ce_slot or slot == 3),
            )
            if e_v > best_e:
                best_e = e_v
            if slot == ce_slot:
                out_cos[ci] = np.float32(c_v)
                out_wcos[ci] = np.float32(w_v)
                out_mcos[ci] = np.float32(mc_v)
                out_ent[ci] = np.float32(e_v)
            if slot == 3:
                out_ment[ci] = np.float32(e_v)
                # For non-canonical adducts or stepped queries, allow best modcos between ce_slot and merged
                if compute_modcos and mc_v > out_mcos[ci]:
                    out_mcos[ci] = np.float32(mc_v)
        out_bent[ci] = np.float32(best_e)

    return out_cos, out_wcos, out_mcos, out_ent, out_ment, out_bent


# ---------------------------------------------------------------------------
# Streaming MGF Parser -> Compact 4-Slot Quantized Formula Bundle
# ---------------------------------------------------------------------------

@dataclass
class FormulaAtlasBatch:
    formula: str
    adduct: str
    v13_keys: np.ndarray      # S14 (N,)
    raw_ik14: np.ndarray      # S14 (N,)
    exact_mass: np.ndarray    # float64 (N,)
    mz_q: np.ndarray          # uint32 (N, 4, 32)
    it_q: np.ndarray          # uint8  (N, 4, 32)
    ce3: np.ndarray           # float32 (3,) median [ce_low, ce_med, ce_high]
    n_raw_spectra: int
    n_unique_raw_ik14: int


def _extract_4slot_for_molecule(
    ce_list: list[float],
    mz_list: list[np.ndarray],
    it_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """From a molecule's M CE spectra, extract `(mz_q[4,32], it_q[4,32], (ce_low, ce_med, ce_high))`."""
    m = len(ce_list)
    order = np.argsort(np.asarray(ce_list, dtype=np.float64))
    idx_low = int(order[int(round(0.16 * (m - 1)))])
    idx_med = int(order[int(round(0.47 * (m - 1)))])
    idx_high = int(order[int(round(0.79 * (m - 1)))])

    mz4 = np.zeros((N_CE_SLOTS, MAX_PEAKS), dtype=np.uint32)
    it4 = np.zeros((N_CE_SLOTS, MAX_PEAKS), dtype=np.uint8)

    for slot, idx in enumerate((idx_low, idx_med, idx_high)):
        mq, iq = _merge_and_quantize_peaks_nb(mz_list[idx], it_list[idx], MAX_PEAKS)
        mz4[slot] = mq
        it4[slot] = iq

    # Slot 3: Merged Stepped-CE across NCE ~15%..90% (or all M if M < 8), L1-normalized per CE
    lo_r = 2 if m >= 10 else 0
    hi_r = m - 1 if m >= 10 else m
    sel_orders = order[lo_r:hi_r]
    total_len = 0
    for oi in sel_orders:
        total_len += len(mz_list[int(oi)])
    if total_len > 0:
        cat_mz = np.empty(total_len, dtype=np.uint32)
        cat_it = np.empty(total_len, dtype=np.float64)
        pos = 0
        for oi in sel_orders:
            ii = int(oi)
            arr_m = mz_list[ii]
            arr_i = it_list[ii]
            ln = len(arr_m)
            if ln == 0:
                continue
            s = float(np.sum(arr_i))
            if s <= 0.0:
                continue
            cat_mz[pos : pos + ln] = arr_m
            cat_it[pos : pos + ln] = arr_i / s
            pos += ln
        if pos > 0:
            mq, iq = _merge_and_quantize_peaks_nb(cat_mz[:pos], cat_it[:pos], MAX_PEAKS)
            mz4[3] = mq
            it4[3] = iq

    ce3 = (float(ce_list[idx_low]), float(ce_list[idx_med]), float(ce_list[idx_high]))
    return mz4, it4, ce3


def parse_mgf_lines_to_batch(
    lines_iter: Iterable[str],
    formula: str,
    adduct: str,
    ik14_to_v13_cache: dict[str, str] | None = None,
    cache_lock: threading.Lock | None = None,
    keep_v13_whitelist: set[str] | None = None,
    keep_raw_ik14_whitelist: set[str] | None = None,
    compute_v13: bool = False,
) -> FormulaAtlasBatch:
    """Stream-parse an MIT ICEBERG Atlas MGF stream into a compact `FormulaAtlasBatch`.

    - Runs in O(1) memory per molecule while reading contiguous molecule blocks.
    - Keyed & deduplicated strictly by exact `raw_ik14` (MIT `INCHIKEY[:14]`) to prevent tautomer impersonation
      and avoid RDKit GIL bottlenecks during bulk streaming (`compute_v13=False` sets `v13_keys = raw_ik14`
      unless `compute_v13=True` or `keep_v13_whitelist` is provided).
    """
    adduct_shift = PROTON_MASS_DA if adduct == ADDUCT_POS else -PROTON_MASS_DA
    need_v13 = bool(compute_v13 or keep_v13_whitelist is not None)

    n_raw_spectra = 0
    seen_raw_ik: set[str] = set()
    # Dedup strictly by exact raw_ik14: raw_ik14 -> (v13_key, neutral_mass, mz4, it4)
    rik_records: dict[str, tuple[str, float, np.ndarray, np.ndarray]] = {}
    ce3_samples: list[tuple[float, float, float]] = []

    # Current contiguous molecule buffer
    mol_ik: str | None = None
    mol_smi: str = ""
    mol_pepmass: float = float("nan")
    mol_ces: list[float] = []
    mol_mzs: list[np.ndarray] = []
    mol_its: list[np.ndarray] = []

    def _resolve_v13(raw_ik: str, smi: str) -> str | None:
        if not need_v13:
            return raw_ik
        if ik14_to_v13_cache is not None:
            if cache_lock is not None:
                with cache_lock:
                    hit = ik14_to_v13_cache.get(raw_ik)
            else:
                hit = ik14_to_v13_cache.get(raw_ik)
            if hit is not None:
                return hit if hit else None
        v13 = canonicalize_smiles_to_ik14(smi) if smi else None
        if not v13 and len(raw_ik) == 14:
            v13 = raw_ik
        if ik14_to_v13_cache is not None:
            val = v13 or ""
            if cache_lock is not None:
                with cache_lock:
                    ik14_to_v13_cache[raw_ik] = val
            else:
                ik14_to_v13_cache[raw_ik] = val
        return v13

    def _flush_molecule() -> None:
        nonlocal mol_ik, mol_smi, mol_pepmass, mol_ces, mol_mzs, mol_its
        if not mol_ik or not mol_ces or len(mol_ik) != 14:
            mol_ik = None
            mol_smi = ""
            mol_ces = []
            mol_mzs = []
            mol_its = []
            return
        seen_raw_ik.add(mol_ik)
        if mol_ik not in rik_records:
            if keep_raw_ik14_whitelist is None or mol_ik in keep_raw_ik14_whitelist:
                v13 = _resolve_v13(mol_ik, mol_smi)
                if v13 and len(v13) == 14:
                    if keep_v13_whitelist is None or v13 in keep_v13_whitelist:
                        mz4, it4, ce3 = _extract_4slot_for_molecule(mol_ces, mol_mzs, mol_its)
                        nm = float(mol_pepmass - adduct_shift) if np.isfinite(mol_pepmass) else float("nan")
                        rik_records[mol_ik] = (v13, nm, mz4, it4)
                        if len(ce3_samples) < 64:
                            ce3_samples.append(ce3)
        mol_ik = None
        mol_smi = ""
        mol_pepmass = float("nan")
        mol_ces = []
        mol_mzs = []
        mol_its = []

    # Per-block temporary buffers
    in_block = False
    blk_ik = ""
    blk_smi = ""
    blk_pep = float("nan")
    blk_ce = 0.0
    blk_mz_q: list[int] = []
    blk_it: list[float] = []

    for raw_line in lines_iter:
        ln = raw_line.strip()
        if not ln:
            continue
        c0 = ln[0]
        if c0 == "B" and ln == "BEGIN IONS":
            in_block = True
            blk_ik = ""
            blk_smi = ""
            blk_pep = float("nan")
            blk_ce = 0.0
            blk_mz_q = []
            blk_it = []
            continue
        if not in_block:
            continue
        if c0 == "E" and ln == "END IONS":
            in_block = False
            n_raw_spectra += 1
            if blk_ik and blk_mz_q:
                if mol_ik is not None and blk_ik != mol_ik:
                    _flush_molecule()
                if mol_ik is None:
                    mol_ik = blk_ik
                    mol_smi = blk_smi
                    mol_pepmass = blk_pep
                elif not mol_smi and blk_smi:
                    mol_smi = blk_smi
                mol_ces.append(blk_ce)
                mol_mzs.append(np.asarray(blk_mz_q, dtype=np.uint32))
                mol_its.append(np.asarray(blk_it, dtype=np.float64))
            continue

        # Fast-path numeric peak lines (`55.0178 0.0001`)
        if "0" <= c0 <= "9":
            sp = ln.find(" ")
            if sp > 0:
                try:
                    mv = float(ln[:sp])
                    iv = float(ln[sp + 1 :])
                    if mv > 0.0 and iv > 0.0:
                        blk_mz_q.append(int(round(mv * MZ_SCALE)))
                        blk_it.append(iv)
                except ValueError:
                    pass
            continue

        # Fast-path header lines (skip huge FRAGS= immediately!)
        if c0 == "F":
            continue
        if ln.startswith("INCHIKEY="):
            blk_ik = ln[9:].strip()[:14]
        elif ln.startswith("SMILES="):
            blk_smi = ln[7:].strip()
        elif ln.startswith("COLLISION_ENERGY="):
            try:
                blk_ce = float(ln[17:].strip().split()[0])
            except ValueError:
                blk_ce = 0.0
        elif ln.startswith("PEPMASS="):
            try:
                blk_pep = float(ln[8:].strip().split()[0])
            except ValueError:
                blk_pep = float("nan")

    _flush_molecule()

    n_out = len(rik_records)
    if n_out == 0:
        return FormulaAtlasBatch(
            formula=formula,
            adduct=adduct,
            v13_keys=np.empty(0, dtype="S14"),
            raw_ik14=np.empty(0, dtype="S14"),
            exact_mass=np.empty(0, dtype=np.float64),
            mz_q=np.empty((0, N_CE_SLOTS, MAX_PEAKS), dtype=np.uint32),
            it_q=np.empty((0, N_CE_SLOTS, MAX_PEAKS), dtype=np.uint8),
            ce3=np.array([20.0, 45.0, 75.0], dtype=np.float32),
            n_raw_spectra=n_raw_spectra,
            n_unique_raw_ik14=len(seen_raw_ik),
        )

    sorted_rik = sorted(rik_records.keys())
    raw_arr = np.asarray([k.encode("ascii") for k in sorted_rik], dtype="S14")
    v13_arr = np.empty(n_out, dtype="S14")
    mass_arr = np.empty(n_out, dtype=np.float64)
    mz_arr = np.empty((n_out, N_CE_SLOTS, MAX_PEAKS), dtype=np.uint32)
    it_arr = np.empty((n_out, N_CE_SLOTS, MAX_PEAKS), dtype=np.uint8)
    for idx, rik in enumerate(sorted_rik):
        v13k, nm, mz4, it4 = rik_records[rik]
        v13_arr[idx] = v13k.encode("ascii")
        mass_arr[idx] = nm
        mz_arr[idx] = mz4
        it_arr[idx] = it4

    ce3_med = (
        np.median(np.asarray(ce3_samples, dtype=np.float32), axis=0)
        if ce3_samples
        else np.array([20.0, 45.0, 75.0], dtype=np.float32)
    )
    return FormulaAtlasBatch(
        formula=formula,
        adduct=adduct,
        v13_keys=v13_arr,
        raw_ik14=raw_arr,
        exact_mass=mass_arr,
        mz_q=mz_arr,
        it_q=it_arr,
        ce3=ce3_med.astype(np.float32),
        n_raw_spectra=n_raw_spectra,
        n_unique_raw_ik14=len(seen_raw_ik),
    )


# ---------------------------------------------------------------------------
# Polite HTTP Retriever + Resumable SQLite Manifest & Sharded Builder
# ---------------------------------------------------------------------------

class _PoliteThrottle:
    """Thread-safe AIMD polite spacing & adaptive global cooldown when server signals throttling."""

    def __init__(self, min_interval_sec: float = 0.45, max_interval_sec: float = 3.0):
        self._lock = threading.Lock()
        self._base_interval = float(min_interval_sec)
        self._min_interval = float(min_interval_sec)
        self._max_interval = float(max_interval_sec)
        self._next_ok = 0.0
        self._cooldown_until = 0.0

    def wait_slot(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                target = max(self._next_ok, self._cooldown_until)
                if now >= target:
                    self._next_ok = now + self._min_interval
                    return
                sleep_s = target - now
            time.sleep(min(sleep_s, 2.0))

    def on_success(self) -> None:
        with self._lock:
            if self._min_interval > self._base_interval:
                self._min_interval = max(self._base_interval, self._min_interval * 0.97)

    def trigger_cooldown(self, seconds: float) -> None:
        with self._lock:
            now = time.monotonic()
            self._cooldown_until = max(self._cooldown_until, now + seconds)
            self._min_interval = min(self._max_interval, max(self._min_interval * 1.35, self._base_interval + 0.25))


class IcebergAtlasClient:
    """Polite, reproducible HTTP streaming client for MIT's ICEBERG PubChem Atlas `/download_mgf`."""

    def __init__(
        self,
        base_url: str = ICEBERG_ATLAS_BASE_URL,
        max_pool_size: int = 8,
        timeout_sec: float = 120.0,
        max_retries: int = 6,
        min_request_interval_sec: float = 0.45,
        user_agent: str = "casmi26-iceberg-atlas-retriever/1.1 (academic-benchmark)",
    ) -> None:
        self.base_url = base_url
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.user_agent = user_agent
        self._throttle = _PoliteThrottle(min_interval_sec=min_request_interval_sec)
        self._pool_lock = threading.Lock()
        self._http = urllib3.PoolManager(
            num_pools=4,
            maxsize=max(4, max_pool_size),
            timeout=urllib3.Timeout(connect=25.0, read=self.timeout_sec),
            retries=False,
        )

    def fetch_and_parse_formula(
        self,
        formula: str,
        adduct: str,
        ik14_to_v13_cache: dict[str, str] | None = None,
        cache_lock: threading.Lock | None = None,
        keep_v13_whitelist: set[str] | None = None,
        keep_raw_ik14_whitelist: set[str] | None = None,
        compute_v13: bool = False,
    ) -> tuple[str, FormulaAtlasBatch | None, int, float, str]:
        """Fetch `(formula, adduct)` politely and stream-parse directly into `FormulaAtlasBatch`.

        Returns `(status, batch_or_none, raw_bytes, elapsed_sec, error_msg)` where status is one of:
          - `"ok"`: MGF fetched & parsed cleanly
          - `"not_found"`: formula not present in MIT Atlas (server returned HTML page or 302/404)
          - `"error"`: persistent network/server error after retries
        """
        hill = canonicalize_hill_formula(formula)
        if not hill:
            return "not_found", None, 0, 0.0, "invalid_formula"
        if adduct not in VALID_ADDUCTS:
            raise ValueError(f"Unsupported adduct {adduct!r}")

        qs = urllib.parse.urlencode({"formula": hill, "adduct": adduct})
        url = f"{self.base_url}?{qs}"
        headers = {"User-Agent": self.user_agent}
        t0 = time.perf_counter()
        last_err = ""

        for attempt in range(self.max_retries):
            self._throttle.wait_slot()
            resp = None
            try:
                resp = self._http.request(
                    "GET",
                    url,
                    headers=headers,
                    preload_content=False,
                    decode_content=True,
                )
                status = int(resp.status)
                ct = (resp.headers.get("Content-Type") or "").lower()

                if status in (301, 302, 303, 307, 308, 404):
                    resp.release_conn()
                    self._throttle.on_success()
                    return "not_found", None, 0, time.perf_counter() - t0, f"http_{status}"

                if status in (429, 500, 502, 503, 504):
                    ra = resp.headers.get("Retry-After")
                    resp.release_conn()
                    ra_sec = 0.0
                    if ra:
                        try:
                            ra_sec = float(ra)
                        except ValueError:
                            ra_sec = 0.0
                    wait_s = min(90.0, max(ra_sec, (4.0 * (2**attempt)) + random.uniform(0.5, 2.5)))
                    if status in (429, 503):
                        self._throttle.trigger_cooldown(wait_s)
                    last_err = f"http_{status}"
                    time.sleep(wait_s)
                    continue

                if status != 200:
                    resp.release_conn()
                    return "error", None, 0, time.perf_counter() - t0, f"http_{status}"

                # MIT returns HTTP 200 text/html homepage for missing formulas!
                if "text/html" in ct or ("text/plain" not in ct and "mgf" not in (resp.headers.get("Content-Disposition") or "").lower()):
                    resp.close()
                    resp.release_conn()
                    self._throttle.on_success()
                    return "not_found", None, 0, time.perf_counter() - t0, "html_not_found"

                raw_bytes_box = [0]

                def _line_gen():
                    buf = b""
                    first_checked = False
                    for chunk in resp.stream(262_144):
                        if not chunk:
                            continue
                        raw_bytes_box[0] += len(chunk)
                        buf += chunk
                        if not first_checked:
                            first_checked = True
                            if buf.lstrip()[:1] == b"<":
                                raise ValueError("HTML_BODY_FALLBACK")
                        parts = buf.split(b"\n")
                        buf = parts.pop()
                        for p in parts:
                            yield p.decode("utf-8", errors="replace")
                    if buf:
                        yield buf.decode("utf-8", errors="replace")

                try:
                    batch = parse_mgf_lines_to_batch(
                        _line_gen(),
                        formula=hill,
                        adduct=adduct,
                        ik14_to_v13_cache=ik14_to_v13_cache,
                        cache_lock=cache_lock,
                        keep_v13_whitelist=keep_v13_whitelist,
                        keep_raw_ik14_whitelist=keep_raw_ik14_whitelist,
                        compute_v13=compute_v13,
                    )
                except ValueError as ve:
                    if str(ve) == "HTML_BODY_FALLBACK":
                        resp.close()
                        resp.release_conn()
                        return "not_found", None, raw_bytes_box[0], time.perf_counter() - t0, "html_body"
                    raise
                finally:
                    resp.release_conn()

                dt = time.perf_counter() - t0
                self._throttle.on_success()
                if batch.n_raw_spectra == 0:
                    return "not_found", None, raw_bytes_box[0], dt, "empty_mgf"
                return "ok", batch, raw_bytes_box[0], dt, ""

            except Exception as exc:
                if resp is not None:
                    try:
                        resp.close()
                        resp.release_conn()
                    except Exception:
                        pass
                # Drop any half-closed keep-alive sockets cleanly on ProtocolError / ResponseNotReady
                if "ProtocolError" in type(exc).__name__ or "ResponseNotReady" in str(exc) or "IncompleteRead" in str(exc):
                    with self._pool_lock:
                        try:
                            self._http.clear()
                        except Exception:
                            pass
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                wait_s = min(60.0, (3.0 * (2**attempt)) + random.uniform(0.3, 1.8))
                time.sleep(wait_s)

        return "error", None, 0, time.perf_counter() - t0, last_err


class IcebergAtlasBuilder:
    """Resumable multi-worker builder storing compact shards + SQLite manifest + mmapable index."""

    def __init__(
        self,
        out_dir: str | Path,
        workers: int = 3,
        shard_mol_target: int = 100_000,
        shard_formula_target: int = 200,
        min_request_interval_sec: float = 0.45,
        keep_v13_whitelist: set[str] | None = None,
        keep_raw_ik14_whitelist: set[str] | None = None,
        compute_v13: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "shards" / "pos").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "shards" / "neg").mkdir(parents=True, exist_ok=True)

        self.workers = int(workers)
        self.shard_mol_target = int(shard_mol_target)
        self.shard_formula_target = int(shard_formula_target)
        self.keep_v13_whitelist = keep_v13_whitelist
        self.keep_raw_ik14_whitelist = keep_raw_ik14_whitelist
        self.compute_v13 = bool(compute_v13)
        self.manifest_path = self.out_dir / "manifest.sqlite"
        self.client = IcebergAtlasClient(
            max_pool_size=max(6, self.workers + 3),
            min_request_interval_sec=min_request_interval_sec,
        )
        self._db_lock = threading.Lock()
        self._ik_cache_lock = threading.Lock()
        self._ik14_to_v13_cache: dict[str, str] = {}
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.manifest_path) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS fetched_formulas (
                    formula TEXT NOT NULL,
                    adduct TEXT NOT NULL,
                    status TEXT NOT NULL,
                    n_raw_spectra INTEGER DEFAULT 0,
                    n_unique_mols INTEGER DEFAULT 0,
                    n_v13_mols INTEGER DEFAULT 0,
                    raw_bytes INTEGER DEFAULT 0,
                    shard_id INTEGER DEFAULT -1,
                    elapsed_sec REAL DEFAULT 0.0,
                    ce_low REAL DEFAULT 0.0,
                    ce_med REAL DEFAULT 0.0,
                    ce_high REAL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    error_msg TEXT DEFAULT '',
                    PRIMARY KEY (formula, adduct)
                )
                """
            )
            con.commit()

    def preload_ik14_cache(self, mapping: dict[str, str]) -> None:
        with self._ik_cache_lock:
            self._ik14_to_v13_cache.update(mapping)

    def completed_pairs(self, retry_errors: bool = True) -> set[tuple[str, str]]:
        with sqlite3.connect(self.manifest_path) as con:
            if retry_errors:
                rows = con.execute(
                    "SELECT formula, adduct FROM fetched_formulas WHERE status IN ('ok', 'not_found')"
                ).fetchall()
            else:
                rows = con.execute("SELECT formula, adduct FROM fetched_formulas").fetchall()
        return {(r[0], r[1]) for r in rows}

    def _next_shard_id(self, adduct: str) -> int:
        sdir = self.out_dir / "shards" / adduct_subdir(adduct)
        existing = sorted(sdir.glob("shard_*.npz"))
        if not existing:
            return 0
        last_num = max(int(p.stem.split("_")[-1]) for p in existing)
        return last_num + 1

    def _flush_shard(self, adduct: str, batches: list[FormulaAtlasBatch]) -> tuple[int, Path]:
        sid = self._next_shard_id(adduct)
        sdir = self.out_dir / "shards" / adduct_subdir(adduct)
        out_path = sdir / f"shard_{sid:05d}.npz"
        tmp_path = sdir / f".shard_{sid:05d}.tmp.npz"

        non_empty = [b for b in batches if len(b.v13_keys) > 0]
        if not non_empty:
            return -1, out_path

        formulas = np.asarray([b.formula for b in non_empty], dtype="U48")
        ce3 = np.stack([b.ce3 for b in non_empty], axis=0).astype(np.float32)
        v13 = np.concatenate([b.v13_keys for b in non_empty], axis=0)
        rik = np.concatenate([b.raw_ik14 for b in non_empty], axis=0)
        mass = np.concatenate([b.exact_mass for b in non_empty], axis=0)
        mz_q = np.concatenate([b.mz_q for b in non_empty], axis=0)
        it_q = np.concatenate([b.it_q for b in non_empty], axis=0)
        fidx = np.concatenate(
            [np.full(len(b.v13_keys), i, dtype=np.uint32) for i, b in enumerate(non_empty)],
            axis=0,
        )

        # Deduplicate globally within shard by exact raw_ik14 (never collapses distinct tautomers!)
        order = np.argsort(rik, kind="mergesort")
        rik_s = rik[order]
        keep = np.ones(len(rik_s), dtype=np.bool_)
        if len(rik_s) > 1:
            keep[1:] = rik_s[1:] != rik_s[:-1]
        sel = order[keep]

        np.savez(
            tmp_path,
            v13_keys=v13[sel],
            raw_ik14=rik_s[keep],
            exact_mass=mass[sel],
            formula_idx=fidx[sel],
            formulas=formulas,
            formula_ce3=ce3,
            mz_q=mz_q[sel],
            it_q=it_q[sel],
        )
        os.replace(tmp_path, out_path)
        return sid, out_path

    def _record_manifest_rows(self, rows: list[tuple]) -> None:
        with self._db_lock, sqlite3.connect(self.manifest_path) as con:
            con.executemany(
                """
                INSERT OR REPLACE INTO fetched_formulas
                (formula, adduct, status, n_raw_spectra, n_unique_mols, n_v13_mols,
                 raw_bytes, shard_id, elapsed_sec, ce_low, ce_med, ce_high, updated_at, error_msg)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            con.commit()

    def build_formulas(
        self,
        formulas: Sequence[str],
        adducts: Sequence[str] = (ADDUCT_POS, ADDUCT_NEG),
        retry_errors: bool = True,
        progress_every: int = 25,
    ) -> dict[str, object]:
        """Download & compact-index all `(formula, adduct)` pairs not already completed in manifest.

        Runs `[M+H]+` BEFORE `[M-H]-` per batch wave so `[M-H]-` reuses the `raw_ik14 -> v13_key` cache!
        """
        t_start = time.perf_counter()
        canon_formulas: list[str] = []
        seen_f: set[str] = set()
        for f in formulas:
            hf = canonicalize_hill_formula(f)
            if hf and hf not in seen_f:
                seen_f.add(hf)
                canon_formulas.append(hf)

        done = self.completed_pairs(retry_errors=retry_errors)
        stats: dict[str, object] = {
            "requested_formulas": len(canon_formulas),
            "adducts": list(adducts),
            "per_adduct": {},
        }

        for adduct in adducts:
            todo = [f for f in canon_formulas if (f, adduct) not in done]
            t_ad = time.perf_counter()
            n_ok = 0
            n_nf = 0
            n_err = 0
            tot_bytes = 0
            tot_v13 = 0
            tot_raw_spec = 0
            shards_written: list[int] = []

            pending_batches: list[FormulaAtlasBatch] = []
            pending_manifest: list[tuple] = []
            pending_mols = 0

            def _commit_pending() -> None:
                nonlocal pending_batches, pending_manifest, pending_mols
                if not pending_batches and not pending_manifest:
                    return
                sid = -1
                if pending_batches:
                    sid, _ = self._flush_shard(adduct, pending_batches)
                    if sid >= 0:
                        shards_written.append(sid)
                updated_rows = []
                for row in pending_manifest:
                    # patch shard_id for ok rows
                    if row[2] == "ok":
                        updated_rows.append(row[:7] + (sid,) + row[8:])
                    else:
                        updated_rows.append(row)
                self._record_manifest_rows(updated_rows)
                pending_batches = []
                pending_manifest = []
                pending_mols = 0

            if todo:
                with ThreadPoolExecutor(max_workers=self.workers) as ex:
                    futs = {
                        ex.submit(
                            self.client.fetch_and_parse_formula,
                            f,
                            adduct,
                            self._ik14_to_v13_cache,
                            self._ik_cache_lock,
                            self.keep_v13_whitelist,
                            self.keep_raw_ik14_whitelist,
                            self.compute_v13,
                        ): f
                        for f in todo
                    }
                    completed_cnt = 0
                    for fut in as_completed(futs):
                        f = futs[fut]
                        completed_cnt += 1
                        try:
                            status, batch, rbytes, dt, err = fut.result()
                        except Exception as exc:
                            status, batch, rbytes, dt, err = "error", None, 0, 0.0, f"{type(exc).__name__}: {exc}"

                        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        tot_bytes += rbytes
                        if status == "ok" and batch is not None:
                            n_ok += 1
                            tot_raw_spec += batch.n_raw_spectra
                            tot_v13 += len(batch.v13_keys)
                            pending_batches.append(batch)
                            pending_mols += len(batch.v13_keys)
                            pending_manifest.append(
                                (
                                    f,
                                    adduct,
                                    "ok",
                                    int(batch.n_raw_spectra),
                                    int(batch.n_unique_raw_ik14),
                                    int(len(batch.v13_keys)),
                                    int(rbytes),
                                    -1,
                                    float(dt),
                                    float(batch.ce3[0]),
                                    float(batch.ce3[1]),
                                    float(batch.ce3[2]),
                                    now_iso,
                                    "",
                                )
                            )
                        elif status == "not_found":
                            n_nf += 1
                            pending_manifest.append(
                                (f, adduct, "not_found", 0, 0, 0, int(rbytes), -1, float(dt), 0.0, 0.0, 0.0, now_iso, err)
                            )
                        else:
                            n_err += 1
                            pending_manifest.append(
                                (f, adduct, "error", 0, 0, 0, int(rbytes), -1, float(dt), 0.0, 0.0, 0.0, now_iso, err)
                            )

                        if (
                            pending_mols >= self.shard_mol_target
                            or len(pending_batches) >= self.shard_formula_target
                            or len(pending_manifest) >= self.shard_formula_target * 2
                        ):
                            _commit_pending()

                        if progress_every > 0 and (completed_cnt % progress_every == 0 or completed_cnt == len(todo)):
                            el = time.perf_counter() - t_ad
                            fpm = completed_cnt / max(el / 60.0, 1e-6)
                            mb_s = (tot_bytes / 1e6) / max(el, 1e-6)
                            print(
                                f"[IcebergAtlas {adduct}] {completed_cnt}/{len(todo)} "
                                f"(ok={n_ok}, nf={n_nf}, err={n_err}) | "
                                f"v13_mols={tot_v13:,} | {tot_bytes/1e6:.1f} MB ({mb_s:.2f} MB/s) | "
                                f"{fpm:.1f} form/min | elapsed={el:.1f}s",
                                flush=True,
                            )

                _commit_pending()

            dt_ad = time.perf_counter() - t_ad
            stats["per_adduct"][adduct] = {
                "skipped_done": len(canon_formulas) - len(todo),
                "attempted": len(todo),
                "ok": n_ok,
                "not_found": n_nf,
                "error": n_err,
                "raw_spectra": tot_raw_spec,
                "v13_mols_added": tot_v13,
                "raw_bytes": tot_bytes,
                "elapsed_sec": round(dt_ad, 2),
                "formulas_per_min": round(len(todo) / max(dt_ad / 60.0, 1e-6), 2) if todo else 0.0,
                "shards_written": shards_written,
            }

        stats["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
        return stats

    def consolidate_to_mmap(self, adducts: Sequence[str] = (ADDUCT_POS, ADDUCT_NEG)) -> dict[str, object]:
        """Merge all shards per adduct into globally sorted memory-mapped `.npy` index directories.

        Uses 2-pass out-of-core streaming `open_memmap` for heavy spectral arrays (`mz_q`, `it_q`),
        keeping peak RAM `< ~1.5 GB` even at 30M+ structures so sibling GPU/CPU jobs are never crowded.
        """
        import gc

        summary: dict[str, object] = {}
        for adduct in adducts:
            sub = adduct_subdir(adduct)
            shard_paths = sorted((self.out_dir / "shards" / sub).glob("shard_*.npz"))
            idx_dir = self.out_dir / f"index_{sub}"
            idx_dir.mkdir(parents=True, exist_ok=True)

            if not shard_paths:
                summary[adduct] = {"n_mols": 0, "n_formulas": 0, "shards": 0}
                continue

            # Pass 1: Metadata-only scan across shards (never loads heavy mz_q / it_q!)
            v13_l, rik_l, mass_l, fidx_l, sid_l, lrow_l = [], [], [], [], [], []
            form_map: dict[str, int] = {}
            forms_list: list[str] = []
            ce3_list: list[np.ndarray] = []

            for si, sp in enumerate(shard_paths):
                with np.load(sp) as z:
                    n = len(z["v13_keys"])
                    if n == 0:
                        continue
                    s_forms = z["formulas"]
                    s_ce3 = z["formula_ce3"]
                    local_to_global = np.empty(len(s_forms), dtype=np.uint32)
                    for i, fm in enumerate(s_forms):
                        f_str = str(fm)
                        gid = form_map.get(f_str)
                        if gid is None:
                            gid = len(forms_list)
                            form_map[f_str] = gid
                            forms_list.append(f_str)
                            ce3_list.append(s_ce3[i].astype(np.float32))
                        local_to_global[i] = gid

                    v13_l.append(z["v13_keys"])
                    rik_l.append(z["raw_ik14"])
                    mass_l.append(z["exact_mass"])
                    fidx_l.append(local_to_global[z["formula_idx"]])
                    sid_l.append(np.full(n, si, dtype=np.int32))
                    lrow_l.append(np.arange(n, dtype=np.int32))

            if not v13_l:
                summary[adduct] = {"n_mols": 0, "n_formulas": 0, "shards": len(shard_paths)}
                continue

            v13_all = np.concatenate(v13_l, axis=0)
            rik_all = np.concatenate(rik_l, axis=0)
            mass_all = np.concatenate(mass_l, axis=0)
            fidx_all = np.concatenate(fidx_l, axis=0)
            sid_all = np.concatenate(sid_l, axis=0)
            lrow_all = np.concatenate(lrow_l, axis=0)
            del v13_l, rik_l, mass_l, fidx_l, sid_l, lrow_l

            # Global dedup by exact raw_ik14 (preserving every MIT structure without tautomer collision!),
            # then sort primary arrays by v13_key while keeping raw_ik14_order for O(log N) exact raw_ik14 lookup!
            r_ord = np.argsort(rik_all, kind="mergesort")
            r_s = rik_all[r_ord]
            r_keep = np.ones(len(r_s), dtype=np.bool_)
            if len(r_s) > 1:
                r_keep[1:] = r_s[1:] != r_s[:-1]
            u_idx = r_ord[r_keep]
            del r_ord, r_s, r_keep

            v13_u0 = v13_all[u_idx]
            order = np.argsort(v13_u0, kind="mergesort")
            sel = u_idx[order]
            del u_idx, v13_u0, order

            v13_u = v13_all[sel]
            rik_u = rik_all[sel]
            mass_u = mass_all[sel]
            fidx_u = fidx_all[sel]
            kept_sid = sid_all[sel]
            kept_lrow = lrow_all[sel]
            del v13_all, rik_all, mass_all, fidx_all, sid_all, lrow_all, sel

            n_u = int(len(v13_u))
            n_forms = len(forms_list)

            # Secondary lookup structures
            rik_order = np.argsort(rik_u, kind="mergesort").astype(np.uint32)
            mass_order = np.argsort(mass_u, kind="mergesort").astype(np.uint32)
            form_order = np.argsort(fidx_u, kind="mergesort").astype(np.uint32)
            form_counts = np.bincount(fidx_u, minlength=n_forms)
            form_offsets = np.zeros(n_forms + 1, dtype=np.uint32)
            np.cumsum(form_counts, out=form_offsets[1:])

            formulas_arr = np.asarray(forms_list, dtype="U48")
            formula_ce3_arr = np.stack(ce3_list, axis=0).astype(np.float32)

            # Atomic per-file replacement so concurrent snapshotters never observe torn arrays
            def _save_atomic(fname: str, arr: np.ndarray) -> None:
                dst = idx_dir / fname
                tmp = idx_dir / f".{fname}.tmp"
                with open(tmp, "wb") as fh:
                    np.save(fh, arr)
                os.replace(tmp, dst)

            _save_atomic("v13_keys.npy", v13_u)
            _save_atomic("raw_ik14.npy", rik_u)
            _save_atomic("raw_ik14_order.npy", rik_order)
            _save_atomic("exact_mass.npy", mass_u)
            _save_atomic("mass_order.npy", mass_order)
            _save_atomic("formula_idx.npy", fidx_u)
            _save_atomic("formulas.npy", formulas_arr)
            _save_atomic("formula_ce3.npy", formula_ce3_arr)
            _save_atomic("formula_order.npy", form_order)
            _save_atomic("formula_offsets.npy", form_offsets)
            del v13_u, rik_u, rik_order, mass_u, mass_order, fidx_u, form_order, form_counts, form_offsets
            gc.collect()

            # Pass 2: Out-of-core shard-by-shard memmap scatter for heavy (N, 4, 32) spectral arrays
            n_shards = len(shard_paths)
            s_ord = np.argsort(kept_sid, kind="mergesort")
            s_counts = np.bincount(kept_sid, minlength=n_shards)
            s_offs = np.zeros(n_shards + 1, dtype=np.int64)
            np.cumsum(s_counts, out=s_offs[1:])

            tmp_mz = idx_dir / ".mz_q.npy.tmp"
            tmp_it = idx_dir / ".it_q.npy.tmp"
            out_mz = np.lib.format.open_memmap(
                tmp_mz, mode="w+", dtype=np.uint32, shape=(n_u, N_CE_SLOTS, MAX_PEAKS)
            )
            out_it = np.lib.format.open_memmap(
                tmp_it, mode="w+", dtype=np.uint8, shape=(n_u, N_CE_SLOTS, MAX_PEAKS)
            )
            try:
                for si, sp in enumerate(shard_paths):
                    p0 = int(s_offs[si])
                    p1 = int(s_offs[si + 1])
                    if p1 <= p0:
                        continue
                    dest_idx = s_ord[p0:p1]
                    src_idx = kept_lrow[dest_idx]
                    with np.load(sp) as z:
                        out_mz[dest_idx] = z["mz_q"][src_idx]
                        out_it[dest_idx] = z["it_q"][src_idx]
                out_mz.flush()
                out_it.flush()
            finally:
                # Release Windows mmap handles explicitly before os.replace!
                del out_mz
                del out_it
                gc.collect()

            os.replace(tmp_mz, idx_dir / "mz_q.npy")
            os.replace(tmp_it, idx_dir / "it_q.npy")
            del kept_sid, kept_lrow, s_ord, s_counts, s_offs
            gc.collect()

            total_disk = sum(p.stat().st_size for p in idx_dir.glob("*.npy"))
            meta = {
                "adduct": adduct,
                "n_mols": n_u,
                "n_formulas": int(n_forms),
                "n_shards": int(n_shards),
                "n_ce_slots": N_CE_SLOTS,
                "max_peaks": MAX_PEAKS,
                "disk_bytes": int(total_disk),
                "bytes_per_mol": round(total_disk / max(n_u, 1), 2),
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            tmp_meta = idx_dir / ".meta.json.tmp"
            tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.replace(tmp_meta, idx_dir / "meta.json")
            summary[adduct] = meta

        return summary


# ---------------------------------------------------------------------------
# Fast Memory-Mapped Retrieval & Reranking Engine (`IcebergAtlasIndex`)
# ---------------------------------------------------------------------------

class _ChunkedMmapArray:
    """Zero-bloat, read-only axis-0 chunked mmap wrapper for `.npy` arrays split <= 1.2 GiB per part.

    Used when Kaggle's `-r zip` auto-extractor requires every dataset member to stay strictly `< 2 GiB`
    (e.g., `mz_q_part00.npy`, `mz_q_part01.npy`, ... alongside `mz_q_chunks.json`).
    Supports `len()`, `.shape`, `.dtype`, `.ndim`, `.gather(row_indices)`, `__getitem__`, and `np.asarray`.
    """

    def __init__(self, parts: list[np.ndarray]) -> None:
        if not parts:
            raise ValueError("_ChunkedMmapArray requires at least one part array")
        self.parts = parts
        self.dtype = parts[0].dtype
        self._tail_shape = parts[0].shape[1:]
        offs = [0]
        for p in parts:
            if p.shape[1:] != self._tail_shape or p.dtype != self.dtype:
                raise ValueError(
                    f"Chunk mismatch: expected tail={self._tail_shape} dtype={self.dtype}, "
                    f"got shape={p.shape} dtype={p.dtype}"
                )
            offs.append(offs[-1] + int(p.shape[0]))
        self.offsets = np.asarray(offs, dtype=np.int64)
        self.total_rows = int(offs[-1])
        self.shape = (self.total_rows, *self._tail_shape)
        self.ndim = len(self.shape)

    def __len__(self) -> int:
        return self.total_rows

    def gather(self, row_indices: np.ndarray) -> np.ndarray:
        """Gather a 1D integer array of axis-0 row indices into a contiguous dense `np.ndarray`."""
        idx = np.asarray(row_indices, dtype=np.int64)
        n = len(idx)
        out = np.empty((n, *self._tail_shape), dtype=self.dtype)
        if n == 0:
            return out
        if int(idx.min()) < 0:
            idx = np.where(idx < 0, idx + self.total_rows, idx)
        for ci, part in enumerate(self.parts):
            lo = int(self.offsets[ci])
            hi = int(self.offsets[ci + 1])
            mask = (idx >= lo) & (idx < hi)
            if mask.any():
                out[mask] = part[idx[mask] - lo]
        return out

    def _slice_axis0(self, sl: slice) -> np.ndarray:
        start, stop, step = sl.indices(self.total_rows)
        if step == 1:
            if stop <= start:
                return np.empty((0, *self._tail_shape), dtype=self.dtype)
            pieces: list[np.ndarray] = []
            for ci, part in enumerate(self.parts):
                lo = int(self.offsets[ci])
                hi = int(self.offsets[ci + 1])
                a = max(start, lo)
                b = min(stop, hi)
                if b > a:
                    pieces.append(np.asarray(part[a - lo : b - lo]))
            if len(pieces) == 1:
                return pieces[0]
            return np.concatenate(pieces, axis=0) if pieces else np.empty((0, *self._tail_shape), dtype=self.dtype)
        return self.gather(np.arange(start, stop, step, dtype=np.int64))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if not key:
                return np.asarray(self)
            k0, rest = key[0], key[1:]
            sub = self[k0]
            return sub[rest] if rest else sub
        if isinstance(key, (int, np.integer)):
            r = int(key)
            if r < 0:
                r += self.total_rows
            if r < 0 or r >= self.total_rows:
                raise IndexError(f"Row index {key} out of bounds for length {self.total_rows}")
            ci = int(np.searchsorted(self.offsets, r, side="right")) - 1
            return self.parts[ci][r - int(self.offsets[ci])]
        if isinstance(key, slice):
            return self._slice_axis0(key)
        idx = np.asarray(key)
        if idx.dtype == np.bool_:
            idx = np.flatnonzero(idx)
        return self.gather(idx)

    def __array__(self, dtype=None) -> np.ndarray:
        arr = np.concatenate(self.parts, axis=0)
        return arr.astype(dtype, copy=False) if dtype is not None else arr


def _has_npy_or_chunks(idx_dir: Path, stem: str) -> bool:
    return (
        (idx_dir / f"{stem}.npy").is_file()
        or (idx_dir / f"{stem}_chunks.json").is_file()
        or any(idx_dir.glob(f"{stem}_part*.npy"))
    )


def _load_maybe_chunked_npy(
    idx_dir: Path,
    stem: str,
    mmap_mode: str | None = "r",
) -> np.ndarray | _ChunkedMmapArray:
    """Load standard single `{stem}.npy` if present, else transparently mmap chunked `{stem}_part*.npy`."""
    single = idx_dir / f"{stem}.npy"
    if single.is_file():
        return np.load(single, mmap_mode=mmap_mode)
    manifest_p = idx_dir / f"{stem}_chunks.json"
    part_paths: list[Path] = []
    if manifest_p.is_file():
        info = json.loads(manifest_p.read_text(encoding="utf-8"))
        for fname in info.get("parts", []):
            pp = idx_dir / str(fname)
            if not pp.is_file():
                raise FileNotFoundError(f"Missing Atlas chunk listed in {manifest_p}: {pp}")
            part_paths.append(pp)
    if not part_paths:
        part_paths = sorted(idx_dir.glob(f"{stem}_part*.npy"))
    if not part_paths:
        raise FileNotFoundError(f"Missing Atlas array `{stem}.npy` (and no `{stem}_part*.npy` chunks) in {idx_dir}")
    parts = [np.load(pp, mmap_mode=mmap_mode) for pp in part_paths]
    if len(parts) == 1:
        return parts[0]
    return _ChunkedMmapArray(parts)


class _AdductStore:
    """Memory-mapped single-adduct Atlas index (supports both single `.npy` and chunked `*_part*.npy`)."""

    def __init__(self, idx_dir: Path, mmap: bool = True) -> None:
        self.idx_dir = idx_dir
        mm = "r" if mmap else None
        self.has_v13_keys: bool = _has_npy_or_chunks(idx_dir, "v13_keys")
        if self.has_v13_keys:
            v13_raw = _load_maybe_chunked_npy(idx_dir, "v13_keys", mmap_mode=mm)
            self.v13_keys: np.ndarray | None = v13_raw if isinstance(v13_raw, np.ndarray) else np.asarray(v13_raw)
        else:
            self.v13_keys = None
        self.raw_ik14 = _load_maybe_chunked_npy(idx_dir, "raw_ik14", mmap_mode=mm)
        self.raw_ik14_order = _load_maybe_chunked_npy(idx_dir, "raw_ik14_order", mmap_mode=mm)
        # Copy sequentially into RAM before random-order gather so Kaggle GCS FUSE never does 18M random 4KB page faults (~878s -> ~3s)
        _raw_ik14_ram = np.array(self.raw_ik14, copy=True)
        _raw_ik14_ord_ram = np.array(self.raw_ik14_order, copy=True)
        self.raw_ik14_sorted: np.ndarray = _raw_ik14_ram[_raw_ik14_ord_ram]
        del _raw_ik14_ram, _raw_ik14_ord_ram
        self.exact_mass = _load_maybe_chunked_npy(idx_dir, "exact_mass", mmap_mode=mm)
        self.mass_order = _load_maybe_chunked_npy(idx_dir, "mass_order", mmap_mode=mm)
        self._mass_sorted_cache: np.ndarray | None = None
        self.formula_idx = _load_maybe_chunked_npy(idx_dir, "formula_idx", mmap_mode=mm)
        self.formulas: np.ndarray = np.load(idx_dir / "formulas.npy")
        self.formula_ce3: np.ndarray = np.load(idx_dir / "formula_ce3.npy")
        self.formula_order = _load_maybe_chunked_npy(idx_dir, "formula_order", mmap_mode=mm)
        self.formula_offsets: np.ndarray = np.load(idx_dir / "formula_offsets.npy")
        if _has_npy_or_chunks(idx_dir, "mz_q_u24"):
            self.mz_q = _load_maybe_chunked_npy(idx_dir, "mz_q_u24", mmap_mode=mm)
            self.is_mz_u24: bool = True
        else:
            self.mz_q = _load_maybe_chunked_npy(idx_dir, "mz_q", mmap_mode=mm)
            self.is_mz_u24 = False
        self.it_q = _load_maybe_chunked_npy(idx_dir, "it_q", mmap_mode=mm)
        self.max_peaks: int = int(self.it_q.shape[2]) if self.it_q.ndim >= 3 else MAX_PEAKS
        self.formula_to_id: dict[str, int] = {str(f): i for i, f in enumerate(self.formulas)}
        self.meta: dict = json.loads((idx_dir / "meta.json").read_text(encoding="utf-8"))

    @property
    def n_mols(self) -> int:
        return int(len(self.raw_ik14))

    @property
    def mass_sorted(self) -> np.ndarray:
        if self._mass_sorted_cache is None:
            _em = np.array(self.exact_mass, copy=True)
            _mo = np.array(self.mass_order, copy=True)
            self._mass_sorted_cache = _em[_mo]
        return self._mass_sorted_cache

    def prepare_numba_batch(
        self,
        cand_rows: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return concrete `(rows, mz_q, it_q, exact_mass, formula_idx)` `np.ndarray`s for Numba.

        - Unchunked `uint32` `.npy` index: zero-copy direct passthrough!
        - Chunked `*_part*.npy` or `uint24` (`mz_q_u24`) index: gathers ONLY the tiny subset of valid candidate rows
          (`K <= len(cand_rows)`) into dense contiguous arrays (decoding `uint24 -> uint32` on the `1e4` grid when
          needed) -> zero memory bloat, identical speed!
        """
        if (
            not self.is_mz_u24
            and isinstance(self.mz_q, np.ndarray)
            and isinstance(self.it_q, np.ndarray)
            and isinstance(self.exact_mass, np.ndarray)
            and isinstance(self.formula_idx, np.ndarray)
        ):
            return cand_rows, self.mz_q, self.it_q, self.exact_mass, self.formula_idx

        m = len(cand_rows)
        valid_pos = np.nonzero(cand_rows >= 0)[0]
        local_rows = np.full(m, -1, dtype=np.int64)
        k = len(valid_pos)
        if k == 0:
            return (
                local_rows,
                np.empty((0, N_CE_SLOTS, self.max_peaks), dtype=np.uint32),
                np.empty((0, N_CE_SLOTS, self.max_peaks), dtype=np.uint8),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.uint32),
            )
        valid_rows = cand_rows[valid_pos]
        local_rows[valid_pos] = np.arange(k, dtype=np.int64)
        mz_sub = (
            self.mz_q.gather(valid_rows)
            if isinstance(self.mz_q, _ChunkedMmapArray)
            else np.ascontiguousarray(self.mz_q[valid_rows])
        )
        if self.is_mz_u24:
            # Decode little-endian 3-byte uint24 (MZ_SCALE=5000, 0.2 mDa) -> uint32 (MZ_SCALE=10000, 0.1 mDa)
            mz_sub = (
                mz_sub[..., 0].astype(np.uint32)
                | (mz_sub[..., 1].astype(np.uint32) << np.uint32(8))
                | (mz_sub[..., 2].astype(np.uint32) << np.uint32(16))
            ) << np.uint32(1)
        it_sub = (
            self.it_q.gather(valid_rows)
            if isinstance(self.it_q, _ChunkedMmapArray)
            else np.ascontiguousarray(self.it_q[valid_rows])
        )
        mass_sub = (
            self.exact_mass.gather(valid_rows)
            if isinstance(self.exact_mass, _ChunkedMmapArray)
            else np.ascontiguousarray(self.exact_mass[valid_rows])
        )
        fidx_sub = (
            self.formula_idx.gather(valid_rows)
            if isinstance(self.formula_idx, _ChunkedMmapArray)
            else np.ascontiguousarray(self.formula_idx[valid_rows])
        )
        return local_rows, mz_sub, it_sub, mass_sub, fidx_sub

    def lookup_raw_ik14_rows(self, keys: Sequence[str]) -> np.ndarray:
        """Exact O(K log N) lookup on MIT `raw_ik14` (ZERO tautomer impersonators!)."""
        k = len(keys)
        if k == 0 or self.n_mols == 0:
            return np.full(k, -1, dtype=np.int64)
        q_arr = np.asarray(
            [(s[:14] if isinstance(s, str) else "").encode("ascii", errors="ignore") for s in keys],
            dtype="S14",
        )
        pos = np.searchsorted(self.raw_ik14_sorted, q_arr)
        valid = (pos < self.n_mols) & (q_arr != b"")
        rows = np.full(k, -1, dtype=np.int64)
        v_idx = np.nonzero(valid)[0]
        if len(v_idx) > 0:
            hits = self.raw_ik14_sorted[pos[v_idx]] == q_arr[v_idx]
            rows[v_idx[hits]] = self.raw_ik14_order[pos[v_idx[hits]]].astype(np.int64)
        return rows

    def lookup_v13_rows(self, keys: Sequence[str], fallback_raw_ik14: bool = True, exact_raw_ik14_only: bool = False) -> np.ndarray:
        """Vectorized O(K log N) lookup returning int64 row indices (`-1` if absent).

        Set `exact_raw_ik14_only=True` (recommended when querying exact stereo-stripped IK14 keys) to strictly
        prevent rare PubChem tautomers from impersonating NIST'23-gated structures.
        """
        if exact_raw_ik14_only:
            return self.lookup_raw_ik14_rows(keys)
        k = len(keys)
        if k == 0 or self.n_mols == 0:
            return np.full(k, -1, dtype=np.int64)
        q_arr = np.asarray(
            [(s[:14] if isinstance(s, str) else "").encode("ascii", errors="ignore") for s in keys],
            dtype="S14",
        )
        # Prefer exact raw_ik14 match first (eliminates tautomer impersonation whenever exact structure exists!)
        rows = self.lookup_raw_ik14_rows(keys)
        if not fallback_raw_ik14:
            return rows
        miss = np.nonzero((rows < 0) & (q_arr != b""))[0]
        if len(miss) > 0 and self.v13_keys is not None:
            pos = np.searchsorted(self.v13_keys, q_arr[miss])
            valid = pos < self.n_mols
            m2 = miss[valid]
            if len(m2) > 0:
                hits = self.v13_keys[pos[valid]] == q_arr[m2]
                rows[m2[hits]] = pos[valid][hits]
        return rows

    def lookup_formula_rows(self, formula: str) -> np.ndarray:
        """O(1) slice of all Atlas row indices matching canonical Hill `formula`."""
        hf = canonicalize_hill_formula(formula)
        fid = self.formula_to_id.get(hf)
        if fid is None:
            return np.empty(0, dtype=np.int64)
        lo = int(self.formula_offsets[fid])
        hi = int(self.formula_offsets[fid + 1])
        return self.formula_order[lo:hi].astype(np.int64)

    def lookup_mass_window_rows(self, neutral_mass: float, ppm: float = 10.0) -> np.ndarray:
        """O(log N) binary search returning all Atlas row indices within `±ppm` of `neutral_mass`."""
        if not np.isfinite(neutral_mass) or neutral_mass <= 0.0 or self.n_mols == 0:
            return np.empty(0, dtype=np.int64)
        dm = neutral_mass * ppm * 1e-6
        lo = int(np.searchsorted(self.mass_sorted, neutral_mass - dm, side="left"))
        hi = int(np.searchsorted(self.mass_sorted, neutral_mass + dm, side="right"))
        if hi <= lo:
            return np.empty(0, dtype=np.int64)
        return self.mass_order[lo:hi].astype(np.int64)


def _parse_single_ce_ev(ce_val: object) -> float:
    """Return single collision energy in eV if unambiguous, else `-1.0` (stepped/ramped/unknown -> Merged slot)."""
    if ce_val is None:
        return -1.0
    if isinstance(ce_val, (int, float, np.floating, np.integer)):
        v = float(ce_val)
        return v if (np.isfinite(v) and v >= 0.0) else -1.0
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        vals = [float(x) for x in ce_val if x is not None and np.isfinite(float(x))]
        if len(vals) == 1 and vals[0] >= 0.0:
            return vals[0]
        return -1.0
    return -1.0


class IcebergAtlasIndex:
    """Unified Pos (`[M+H]+`) + Neg (`[M-H]-`) ICEBERG PubChem Atlas Retrieval & Spectral Reranking Index."""

    def __init__(self, index_root: str | Path, mmap: bool = True) -> None:
        self.root = Path(index_root)
        self.stores: dict[str, _AdductStore] = {}
        for adduct, sub in ((ADDUCT_POS, "index_pos"), (ADDUCT_NEG, "index_neg")):
            d = self.root / sub
            if d.is_dir() and (_has_npy_or_chunks(d, "raw_ik14") or _has_npy_or_chunks(d, "v13_keys")):
                self.stores[adduct] = _AdductStore(d, mmap=mmap)

    @property
    def has_pos(self) -> bool:
        return ADDUCT_POS in self.stores

    @property
    def has_neg(self) -> bool:
        return ADDUCT_NEG in self.stores

    def lookup_v13_keys(
        self,
        candidate_v13_keys: Sequence[str],
        adduct: str = ADDUCT_POS,
        exact_raw_ik14_only: bool = True,
    ) -> np.ndarray:
        store = self.stores.get(adduct)
        if store is None:
            return np.full(len(candidate_v13_keys), -1, dtype=np.int64)
        return store.lookup_v13_rows(candidate_v13_keys, exact_raw_ik14_only=exact_raw_ik14_only)

    def lookup_raw_ik14_keys(self, candidate_raw_ik14: Sequence[str], adduct: str = ADDUCT_POS) -> np.ndarray:
        store = self.stores.get(adduct)
        if store is None:
            return np.full(len(candidate_raw_ik14), -1, dtype=np.int64)
        return store.lookup_raw_ik14_rows(candidate_raw_ik14)

    def lookup_formula(self, formula: str, adduct: str = ADDUCT_POS) -> tuple[np.ndarray, np.ndarray]:
        """Return `(row_indices, keys_str)` for all Atlas isomers of `formula`."""
        store = self.stores.get(adduct)
        if store is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype="U14")
        rows = store.lookup_formula_rows(formula)
        key_arr = store.v13_keys if store.v13_keys is not None else store.raw_ik14
        keys = np.asarray([k.decode("ascii") for k in key_arr[rows]], dtype="U14")
        return rows, keys

    def lookup_mass_window(self, neutral_mass: float, ppm: float = 10.0, adduct: str = ADDUCT_POS) -> tuple[np.ndarray, np.ndarray]:
        store = self.stores.get(adduct)
        if store is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype="U14")
        rows = store.lookup_mass_window_rows(neutral_mass, ppm=ppm)
        key_arr = store.v13_keys if store.v13_keys is not None else store.raw_ik14
        keys = np.asarray([k.decode("ascii") for k in key_arr[rows]], dtype="U14")
        return rows, keys

    def score_atlas_candidates(
        self,
        query_specs: Sequence[dict],
        candidate_v13_keys: Sequence[str],
        formula: str | None = None,
        candidate_raw_ik14: Sequence[str] | None = None,
        candidate_smiles: Sequence[str] | None = None,
        exact_raw_ik14_only: bool = True,
        tol_da: float = 0.010,
        tol_ppm: float = 10.0,
        mask_prec_da: float = 0.0,
        apply_enveda_pos_electron_fix: bool = False,
    ) -> dict[str, np.ndarray]:
        """Score `candidate_v13_keys` against all `query_specs` (Pos `[M+H]+`, Neg `[M-H]-`, & non-canonical adducts).

        Pass `candidate_raw_ik14` or `candidate_smiles` with `exact_raw_ik14_only=True` (default) to strictly
        match MIT `raw_ik14` and eliminate tautomer impersonators on NIST'23-gated molecules (+0.232 Pos MRR@25!).
        """
        m = len(candidate_v13_keys)
        if candidate_raw_ik14 is not None:
            lookup_keys = candidate_raw_ik14
        elif candidate_smiles is not None:
            lookup_keys = [smiles_to_raw_ik14(s) or k for s, k in zip(candidate_smiles, candidate_v13_keys)]
        else:
            lookup_keys = candidate_v13_keys

        rows_pos = self.lookup_v13_keys(lookup_keys, ADDUCT_POS, exact_raw_ik14_only=exact_raw_ik14_only)
        rows_neg = self.lookup_v13_keys(lookup_keys, ADDUCT_NEG, exact_raw_ik14_only=exact_raw_ik14_only)
        in_pos = rows_pos >= 0
        in_neg = rows_neg >= 0

        # Accumulators (sums across spectra, then averaged; plus max trackers)
        def _zeros() -> np.ndarray:
            return np.zeros(m, dtype=np.float64)

        pos_mh_cos, pos_mh_wcos, pos_mh_ent, pos_mh_ment, pos_mh_bent = _zeros(), _zeros(), _zeros(), _zeros(), _zeros()
        pos_nm_cos, pos_nm_mcos, pos_nm_ent = _zeros(), _zeros(), _zeros()
        neg_mh_cos, neg_mh_wcos, neg_mh_ent, neg_mh_ment, neg_mh_bent = _zeros(), _zeros(), _zeros(), _zeros(), _zeros()
        neg_nm_cos, neg_nm_mcos, neg_nm_ent = _zeros(), _zeros(), _zeros()

        cnt_pos_mh = 0
        cnt_pos_nm = 0
        cnt_neg_mh = 0
        cnt_neg_nm = 0

        pos_store = self.stores.get(ADDUCT_POS)
        neg_store = self.stores.get(ADDUCT_NEG)
        pos_nb_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        neg_nb_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        for spec in query_specs:
            mode_s = str(spec.get("ionization_mode", "")).strip().lower()
            is_pos = mode_s.startswith("pos")
            is_neg = mode_s.startswith("neg")
            if not (is_pos or is_neg):
                continue

            adduct = str(spec.get("adduct", "")).strip()
            prec = float(spec.get("precursor_mz", float("nan")))
            if not np.isfinite(prec) or prec <= 0.0:
                continue

            raw_mz = np.asarray(spec["ms2_mzs"], dtype=np.float64)
            raw_it = np.asarray(
                spec.get("ms2_normalized_intensities", spec.get("ms2_intensities", [])),
                dtype=np.float64,
            )
            if len(raw_mz) == 0 or len(raw_mz) != len(raw_it):
                continue

            # Enveda timsTOF positive-mode electron-mass calibration fix (local CV ONLY!)
            if apply_enveda_pos_electron_fix and is_pos:
                lib = spec.get("ingest_lib", None)
                if lib is None or lib in ENVEDA_LIBS:
                    prec = prec - ELECTRON_MASS_DA
                    raw_mz = raw_mz - ELECTRON_MASS_DA

            q_ce = _parse_single_ce_ev(spec.get("collision_energy_ev", None))
            q_mz, q_sqrt, q_wsqrt, q_ent = _prep_query_spectrum_nb(
                raw_mz, raw_it, prec, max_peaks=128, floor_rel=0.001, mask_prec_da=mask_prec_da
            )
            if len(q_mz) == 0:
                continue

            if is_pos and pos_store is not None:
                if pos_nb_batch is None:
                    pos_nb_batch = pos_store.prepare_numba_batch(rows_pos)
                nb_rows_p, nb_mz_p, nb_it_p, nb_mass_p, nb_fidx_p = pos_nb_batch
                is_canonical = adduct == ADDUCT_POS
                c_v, w_v, mc_v, e_v, me_v, be_v = _score_batch_candidates_nb(
                    q_mz, q_sqrt, q_wsqrt, q_ent, prec, q_ce,
                    nb_rows_p, nb_mz_p, nb_it_p, nb_mass_p,
                    nb_fidx_p, pos_store.formula_ce3,
                    PROTON_MASS_DA, tol_da, tol_ppm, mask_prec_da,
                    compute_modcos=(not is_canonical),
                )
                if is_canonical:
                    pos_mh_cos += c_v
                    pos_mh_wcos += w_v
                    pos_mh_ent += e_v
                    pos_mh_ment += me_v
                    pos_mh_bent += be_v
                    cnt_pos_mh += 1
                else:
                    pos_nm_cos += c_v
                    pos_nm_mcos += mc_v
                    pos_nm_ent += e_v
                    cnt_pos_nm += 1

            elif is_neg and neg_store is not None:
                if neg_nb_batch is None:
                    neg_nb_batch = neg_store.prepare_numba_batch(rows_neg)
                nb_rows_n, nb_mz_n, nb_it_n, nb_mass_n, nb_fidx_n = neg_nb_batch
                is_canonical = adduct == ADDUCT_NEG
                c_v, w_v, mc_v, e_v, me_v, be_v = _score_batch_candidates_nb(
                    q_mz, q_sqrt, q_wsqrt, q_ent, prec, q_ce,
                    nb_rows_n, nb_mz_n, nb_it_n, nb_mass_n,
                    nb_fidx_n, neg_store.formula_ce3,
                    -PROTON_MASS_DA, tol_da, tol_ppm, mask_prec_da,
                    compute_modcos=(not is_canonical),
                )
                if is_canonical:
                    neg_mh_cos += c_v
                    neg_mh_wcos += w_v
                    neg_mh_ent += e_v
                    neg_mh_ment += me_v
                    neg_mh_bent += be_v
                    cnt_neg_mh += 1
                else:
                    neg_nm_cos += c_v
                    neg_nm_mcos += mc_v
                    neg_nm_ent += e_v
                    cnt_neg_nm += 1

        # Normalize sums by spectrum counts (keep NaN when that channel has 0 spectra or candidate not in Atlas!)
        nan_arr = np.full(m, np.nan, dtype=np.float32)

        def _fin(acc: np.ndarray, cnt: int, mask_in: np.ndarray) -> np.ndarray:
            if cnt == 0:
                return nan_arr.copy()
            out = (acc / float(cnt)).astype(np.float32)
            out[~mask_in] = np.nan
            return out

        res: dict[str, np.ndarray] = {
            "in_atlas_pos": in_pos,
            "in_atlas_neg": in_neg,
            "pos_mh_cos": _fin(pos_mh_cos, cnt_pos_mh, in_pos),
            "pos_mh_wcos": _fin(pos_mh_wcos, cnt_pos_mh, in_pos),
            "pos_mh_ent": _fin(pos_mh_ent, cnt_pos_mh, in_pos),
            "pos_mh_merged_ent": _fin(pos_mh_ment, cnt_pos_mh, in_pos),
            "pos_mh_best_ent": _fin(pos_mh_bent, cnt_pos_mh, in_pos),
            "pos_nonmh_cos": _fin(pos_nm_cos, cnt_pos_nm, in_pos),
            "pos_nonmh_modcos": _fin(pos_nm_mcos, cnt_pos_nm, in_pos),
            "pos_nonmh_ent": _fin(pos_nm_ent, cnt_pos_nm, in_pos),
            "neg_mnh_cos": _fin(neg_mh_cos, cnt_neg_mh, in_neg),
            "neg_mnh_wcos": _fin(neg_mh_wcos, cnt_neg_mh, in_neg),
            "neg_mnh_ent": _fin(neg_mh_ent, cnt_neg_mh, in_neg),
            "neg_mnh_merged_ent": _fin(neg_mh_ment, cnt_neg_mh, in_neg),
            "neg_mnh_best_ent": _fin(neg_mh_bent, cnt_neg_mh, in_neg),
            "neg_nonmnh_cos": _fin(neg_nm_cos, cnt_neg_nm, in_neg),
            "neg_nonmnh_modcos": _fin(neg_nm_mcos, cnt_neg_nm, in_neg),
            "neg_nonmnh_ent": _fin(neg_nm_ent, cnt_neg_nm, in_neg),
        }

        # Clean composite per-polarity & combined spectral scores
        def _blend_pos() -> np.ndarray:
            num = np.zeros(m, dtype=np.float64)
            den = np.zeros(m, dtype=np.float64)
            if cnt_pos_mh > 0:
                # Blend CE-matched entropy + merged entropy + mass-weighted cosine
                s_mh = 0.45 * res["pos_mh_ent"] + 0.25 * res["pos_mh_merged_ent"] + 0.30 * res["pos_mh_wcos"]
                ok = np.isfinite(s_mh)
                num[ok] += 1.0 * s_mh[ok]
                den[ok] += 1.0
            if cnt_pos_nm > 0:
                s_nm = 0.55 * res["pos_nonmh_modcos"] + 0.45 * res["pos_nonmh_ent"]
                w_nm = 0.35 if cnt_pos_mh > 0 else 1.0
                ok = np.isfinite(s_nm)
                num[ok] += w_nm * s_nm[ok]
                den[ok] += w_nm
            out = np.full(m, np.nan, dtype=np.float32)
            ok = den > 0.0
            out[ok] = (num[ok] / den[ok]).astype(np.float32)
            return out

        def _blend_neg() -> np.ndarray:
            num = np.zeros(m, dtype=np.float64)
            den = np.zeros(m, dtype=np.float64)
            if cnt_neg_mh > 0:
                s_mh = 0.45 * res["neg_mnh_ent"] + 0.25 * res["neg_mnh_merged_ent"] + 0.30 * res["neg_mnh_wcos"]
                ok = np.isfinite(s_mh)
                num[ok] += 1.0 * s_mh[ok]
                den[ok] += 1.0
            if cnt_neg_nm > 0:
                s_nm = 0.55 * res["neg_nonmnh_modcos"] + 0.45 * res["neg_nonmnh_ent"]
                w_nm = 0.35 if cnt_neg_mh > 0 else 1.0
                ok = np.isfinite(s_nm)
                num[ok] += w_nm * s_nm[ok]
                den[ok] += w_nm
            out = np.full(m, np.nan, dtype=np.float32)
            ok = den > 0.0
            out[ok] = (num[ok] / den[ok]).astype(np.float32)
            return out

        pos_any = _blend_pos()
        neg_any = _blend_neg()
        comb = np.full(m, np.nan, dtype=np.float32)
        ok_p = np.isfinite(pos_any)
        ok_n = np.isfinite(neg_any)
        both = ok_p & ok_n
        comb[ok_p & ~ok_n] = pos_any[ok_p & ~ok_n]
        comb[ok_n & ~ok_p] = neg_any[ok_n & ~ok_p]
        comb[both] = (0.55 * pos_any[both] + 0.45 * neg_any[both]).astype(np.float32)

        res["pos_any_score"] = pos_any
        res["neg_any_score"] = neg_any
        res["combined_score"] = comb
        return res
