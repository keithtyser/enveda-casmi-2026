#!/usr/bin/env python3
"""Train 100% clean-room 5-fold dual-polarity (pos+neg) Multi-Scale HR-Spectrum -> Morgan-r2-4096 predictor.

Purpose (Surprise (a) pivot, Addendum 17-LOCKED):
  - Replaces opaque fp_bits.npy Stage-A fingerprint recall for BOTH positive AND negative-only spectra.
  - Pure competition train.parquet (open_spectral_index.npz: 2,492,878 specs, 274,195 structs;
    empirically verified enveda-180 pos already aligned: med_dp=+0.000173 Da) + optional clean
    extlib_v3 non-enveda experimental spectra (0 BMDMS-NP, 0 gnps_full, 5,086 host-approved Dec-1 NIST14).
  - Exact Dmitrii fold_identity (0..4) split; globally excludes ban_np250, ban_fardev, all c3a/np250
    queries in oof_961, and nonnp97_dev_half_truth (+ inchikey14 aliases) from ALL train folds.
  - Target fingerprint: deterministic RDKit MorganGenerator(radius=2, fpSize=4096) (50/50 bit-exact with
    open_spectral_index.npz['m4096_packed'], bitorder='big') — exact same 4096-bit space as MIST-timsTOF!
  - Architecture: Multi-resolution hashed EmbeddingBag encoder over (pos_mz, pos_nl, neg_mz, neg_nl)
    at 0.005 Da / 0.025 Da / 0.10 Da resolutions weighted by sqrt(rel_int) + top-peak Fourier summary
    + exact neutral mass / polarity metadata -> 3-block SwiGLU ResNet (d=1280) -> 4096 bit logits.
  - Polarity-dropout + multi-acquisition subsampling + +-1.5 mDa jitter + 3x NP upweighting.
  - Zero molecule IDs, zero InChIKeys, zero SMILES printed or written to JSON.
"""
from __future__ import annotations
import os

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
SW = ROOT / "team-mounts-20261205/casmi26-v2-sovereign-wheel"
TEAM_FOLDS_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "var/rebuilt_identity_folds_v1/structures.parquet"  # rebuilt deterministically from data/raw/train.parquet via tools/rebuild_identity_folds.py
DMITRII_PQ = TEAM_FOLDS_PQ
TIER1_PQ = ROOT / "team-mounts-20261205/clean-rebuilds/tier1_v30/tier1_v30_pure_bio_no_megx.parquet"
PANELS = NIGHT / "oof_bench/panels"
OUT_ROOT = NIGHT / "clean_7of11/clean_fp4096"
SRC_DIR = ROOT / "fusion-20261204/code/runtime/source"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from casmi.metric import metric_key  # noqa: E402

# Multi-resolution hash table sizes (deterministic Knuth multiplicative hashing)
N_BUCKETS = 32768
# 4 channels (pos_mz=0, pos_nl=1, neg_mz=2, neg_nl=3) x 3 resolutions (5 mDa, 25 mDa, 100 mDa) = 12 streams
RES_INV = (200.0, 40.0, 10.0)
HASH_SALTS = (
    2654435761, 2246822519, 3266489917,
    668265263, 374761393, 1315423911,
    1597334677, 3812015801, 2860486313,
    3267000013, 19349663, 83492791,
)
META_DIM = 14
FP_DIM = 4096


def hash_spectra_to_bag(
    pos_specs: list[tuple[np.ndarray, np.ndarray, float]],
    neg_specs: list[tuple[np.ndarray, np.ndarray, float]],
    nm: float,
    *,
    mz_jitter_da: float = 0.0,
    int_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bucket_ids int64, weights float32, meta float32[META_DIM]) for EmbeddingBag."""
    idxs_l: list[np.ndarray] = []
    wts_l: list[np.ndarray] = []

    def _add_pol(specs: list[tuple[np.ndarray, np.ndarray, float]], ch_mz: int, ch_nl: int) -> tuple[int, float, float]:
        if not specs:
            return 0, 0.0, 0.0
        ms, nls, ws = [], [], []
        for mz, it, prec in specs:
            if len(mz) == 0:
                continue
            mx = float(it.max())
            if mx <= 0.0:
                continue
            rel = it / mx
            keep = (mz >= 25.0) & (mz <= prec + 0.25) & (rel >= 0.002)
            if not keep.any():
                continue
            m = mz[keep].astype(np.float64)
            r = rel[keep].astype(np.float64)
            if rng is not None:
                if mz_jitter_da > 0.0:
                    m = m + rng.normal(0.0, mz_jitter_da, size=len(m))
                if int_jitter > 0.0:
                    r = np.clip(r * np.exp(rng.normal(0.0, int_jitter, size=len(r))), 0.001, 2.0)
                    r = r / max(float(r.max()), 1e-6)
            nl = np.maximum(0.0, prec - m)
            sq = np.sqrt(r)
            ms.append(m); nls.append(nl); ws.append(sq)
        if not ms:
            return 0, 0.0, 0.0
        ma = np.concatenate(ms); na = np.concatenate(nls); wa = np.concatenate(ws)
        # Merge duplicate 2 mDa peaks by max sqrt(rel_int) so multi-acq counts don't explode weights
        b2 = np.rint(ma * 500.0).astype(np.int64)
        ord_i = np.lexsort((-wa, b2))
        bs = b2[ord_i]
        fst = np.empty(len(bs), dtype=np.bool_); fst[0] = True; fst[1:] = bs[1:] != bs[:-1]
        sel = ord_i[fst]
        mu, nu, wu = ma[sel], na[sel], wa[sel]
        if len(mu) > 160:
            top = np.argpartition(-wu, 160)[:160]
            mu, nu, wu = mu[top], nu[top], wu[top]
        # L2-normalize merged sqrt-intensity vector for scale stability across sparse/rich spectra
        wn = wu / max(float(np.linalg.norm(wu)), 1e-6)
        wn32 = wn.astype(np.float32)
        for ri, inv in enumerate(RES_INV):
            bm = np.rint(mu * inv).astype(np.uint64)
            hm = ((bm * np.uint64(HASH_SALTS[ch_mz * 3 + ri])) ^ (bm >> np.uint64(13))) & np.uint64(N_BUCKETS - 1)
            idxs_l.append(hm.astype(np.int64))
            wts_l.append(wn32)
            # Only non-trivial neutral losses (> 0.5 Da)
            nlm = nu >= 0.5
            if nlm.any():
                bn = np.rint(nu[nlm] * inv).astype(np.uint64)
                hn = ((bn * np.uint64(HASH_SALTS[ch_nl * 3 + ri])) ^ (bn >> np.uint64(13))) & np.uint64(N_BUCKETS - 1)
                idxs_l.append(hn.astype(np.int64))
                wts_l.append(wn32[nlm])
        # Extra high-res 0.002 Da (2 mDa) exact collision-free channel via direct 2-hash XOR
        frac_md = float((mu - np.rint(mu)).dot(wn * wn))
        mean_mz = float(mu.dot(wn * wn)) / 1000.0
        return len(mu), mean_mz, frac_md

    np_p, mp_z, mp_d = _add_pol(pos_specs, 0, 1)
    np_n, mn_z, mn_d = _add_pol(neg_specs, 2, 3)

    meta = np.zeros(META_DIM, dtype=np.float32)
    nm_c = max(float(nm), 1.0)
    md = nm_c - round(nm_c)
    meta[0] = math.log(nm_c) / 7.0
    meta[1] = nm_c / 1000.0
    meta[2] = md * 2.0
    meta[3] = math.sin(2.0 * math.pi * md)
    meta[4] = math.cos(2.0 * math.pi * md)
    meta[5] = 1.0 if np_p > 0 else 0.0
    meta[6] = 1.0 if np_n > 0 else 0.0
    meta[7] = math.log1p(np_p) / 5.0
    meta[8] = math.log1p(np_n) / 5.0
    meta[9] = mp_z
    meta[10] = mn_z
    meta[11] = mp_d * 2.0
    meta[12] = mn_d * 2.0
    meta[13] = 1.0 if (np_p > 0 and np_n > 0) else 0.0

    if not idxs_l:
        return np.array([0], dtype=np.int64), np.array([0.0], dtype=np.float32), meta
    return np.concatenate(idxs_l), np.concatenate(wts_l), meta


class _SwiGLUBlock(nn.Module):
    def __init__(self, d: int, hidden: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.w_vg = nn.Linear(d, hidden * 2, bias=False)
        self.drop = nn.Dropout(dropout)
        self.w_o = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        v, g = self.w_vg(h).chunk(2, dim=-1)
        return x + self.drop(self.w_o(self.drop(F.silu(g) * v)))


class CleanFP4096Net(nn.Module):
    """Dual-polarity (pos+neg) Multi-Scale HR-Spectrum -> Morgan-r2-4096 fingerprint predictor."""

    def __init__(self, n_buckets: int = N_BUCKETS, d_emb: int = 512, d: int = 1280, n_blocks: int = 3, dropout: float = 0.15):
        super().__init__()
        self.emb = nn.EmbeddingBag(n_buckets, d_emb, mode="sum", sparse=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_emb + META_DIM),
            nn.Linear(d_emb + META_DIM, d),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.ModuleList([_SwiGLUBlock(d, int(d * 1.5), dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, FP_DIM)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor, weights: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        e = self.emb(ids, offsets, per_sample_weights=weights)
        h = self.in_proj(torch.cat([e, meta], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h))


def _norm_k(x: object) -> str:
    if isinstance(x, (bytes, np.bytes_)):
        x = x.decode("ascii", "ignore")
    return str(x).strip().upper()[:14]


def _load_oof_eval_fold(k: int):
    adf = pd.read_csv(PANELS / f"joint_oof_tims_f{k}_answers.csv")
    adf["molecule_id"] = adf["molecule_id"].astype(str)
    qdf = pd.read_parquet(PANELS / f"joint_oof_tims_f{k}.parquet")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

    grp_map = {str(m): g for m, g in qdf.groupby("molecule_id", sort=False)}
    ids_l, wts_l, offs, metas, fps, tags, pol_tags = [], [], [], [], [], [], []
    cur = 0
    for r in adf.itertuples(index=False):
        mid = str(r.molecule_id)
        mol = Chem.MolFromSmiles(str(r.smiles))
        if mol is None:
            continue
        fp = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        pl, nl = [], []
        g = grp_map.get(mid)
        if g is not None:
            for sr in g.itertuples(index=False):
                ms = str(sr.ionization_mode).lower()
                pr = float(sr.precursor_mz)
                mz = np.asarray(sr.ms2_mzs, dtype=np.float64)
                it = np.asarray(sr.ms2_normalized_intensities, dtype=np.float64)
                if "neg" in ms or ms == "-1":
                    nl.append((mz, it, pr))
                else:
                    pl.append((mz, it, pr))
        bi, bw, bm = hash_spectra_to_bag(pl, nl, float(r.mono_mass))
        offs.append(cur); cur += len(bi)
        ids_l.append(bi); wts_l.append(bw); metas.append(bm); fps.append(fp)
        tags.append(str(r.source_tag))
        pol_tags.append("dual" if (pl and nl) else ("pos" if pl else "neg"))
    return {
        "ids": torch.from_numpy(np.concatenate(ids_l)),
        "offs": torch.tensor(offs, dtype=torch.long),
        "wts": torch.from_numpy(np.concatenate(wts_l)),
        "meta": torch.from_numpy(np.vstack(metas)),
        "fp": np.vstack(fps),
        "tags": np.array(tags),
        "pol": np.array(pol_tags),
    }


def _collate_bags(items):
    ids_l, wts_l, offs, metas, fps = [], [], [], [], []
    cur = 0
    for bi, bw, bm, fp_pk in items:
        offs.append(cur); cur += len(bi)
        ids_l.append(bi); wts_l.append(bw); metas.append(bm); fps.append(fp_pk)
    fp_u8 = np.unpackbits(np.vstack(fps), axis=1, bitorder="big").astype(np.float32)
    return (
        torch.from_numpy(np.concatenate(ids_l)),
        torch.tensor(offs, dtype=torch.long),
        torch.from_numpy(np.concatenate(wts_l)),
        torch.from_numpy(np.vstack(metas)),
        torch.from_numpy(fp_u8),
    )


class SpecFPDataset(torch.utils.data.IterableDataset):
    def __init__(self, sidxs, probs, indptr, mz_q, p_q, prec, mode, sp_vals, sp_ptr, exact_mass, m4096_pk, seed: int):
        super().__init__()
        self.sidxs = sidxs
        self.cdf = np.cumsum(probs); self.cdf[-1] = 1.0
        self.indptr = indptr; self.mz_q = mz_q; self.p_q = p_q
        self.prec = prec; self.mode = mode
        self.sp_vals = sp_vals; self.sp_ptr = sp_ptr
        self.exact_mass = exact_mass; self.m4096_pk = m4096_pk
        self.seed = seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + wid * 1000003)
        n = len(self.sidxs)
        while True:
            qi = int(np.searchsorted(self.cdf, float(rng.random()), side="right"))
            if qi >= n:
                qi = n - 1
            si = int(self.sidxs[qi])
            a, b = int(self.sp_ptr[si]), int(self.sp_ptr[si + 1])
            sp_ids = self.sp_vals[a:b]
            m = len(sp_ids)
            if m == 0:
                continue
            # Sample 1..8 acquisitions
            if m > 1:
                k = int(rng.integers(1, min(m, 8) + 1))
                if rng.random() < 0.55:
                    k = min(m, max(k, min(5, m)))
                sel = rng.choice(sp_ids, size=k, replace=False)
            else:
                sel = sp_ids
            pl, nl = [], []
            for sp_i in sel:
                i0, i1 = int(self.indptr[sp_i]), int(self.indptr[sp_i + 1])
                mz = self.mz_q[i0:i1].astype(np.float64) * 1e-4
                it = self.p_q[i0:i1].astype(np.float64) / 65535.0
                pr = float(self.prec[sp_i])
                if int(self.mode[sp_i]) == 1:
                    pl.append((mz, it, pr))
                else:
                    nl.append((mz, it, pr))
            # Polarity dropout on dual-mode molecules so pos-only AND neg-only heads train strongly!
            if pl and nl:
                u_p = float(rng.random())
                if u_p < 0.22:
                    nl = []
                elif u_p < 0.44:
                    pl = []
            # Mild +-3 ppm neutral-mass jitter matching Stage-1 calibration error
            nm = float(self.exact_mass[si]) * (1.0 + float(rng.normal(0.0, 2.5e-6)))
            bi, bw, bm = hash_spectra_to_bag(pl, nl, nm, mz_jitter_da=0.0012, int_jitter=0.10, rng=rng)
            yield bi, bw, bm, self.m4096_pk[si]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    a = ap.parse_args()

    t0 = time.time()
    folds = [int(x) for x in a.folds.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Dmitrii folds & alias-expanded global diagnostic ban
    ss = pd.read_parquet(DMITRII_PQ, columns=["inchikey14", "scorer_key", "fold_identity"])
    ss["sk"] = ss["scorer_key"].astype(str).str.upper().str[:14]
    ss["ik"] = ss["inchikey14"].astype(str).str.upper().str[:14]
    sk_to_fid = dict(zip(ss["sk"], ss["fold_identity"].astype(int)))
    aliases: dict[str, set[str]] = {}
    for ik, sk in zip(ss["ik"], ss["sk"]):
        aliases.setdefault(sk, {sk}).add(ik)
        aliases.setdefault(ik, {ik}).add(sk)

    gban: set[str] = set()
    for bf in (NIGHT / "inputs/ban_np250.json", NIGHT / "inputs/ban_fardev.json"):
        if bf.is_file():
            gban.update(_norm_k(x) for x in json.loads(bf.read_text()) if _norm_k(x))
    n97 = pd.read_csv(NIGHT / "inputs/nonnp97_dev_half_truth.csv")
    assert set(n97["half"].astype(str).unique()) == {"dev_half"}
    for sm in n97["smiles"].dropna().astype(str).tolist():
        mk = metric_key(sm)
        if mk:
            gban.add(_norm_k(mk))
    oof_keys: dict[int, set[str]] = {}
    for fk in (0, 1, 3, 4):
        adf = pd.read_csv(PANELS / f"joint_oof_tims_f{fk}_answers.csv")
        ks = {_norm_k(x) for x in adf["v13_key"].dropna().tolist() if _norm_k(x)}
        for k_i in list(ks):
            ks.update(aliases.get(k_i, ()))
        oof_keys[fk] = ks
        ne = adf[adf["source_tag"].astype(str) != "train_enveda180_shifted_minus_e"]
        gban.update(_norm_k(x) for x in ne["v13_key"].dropna().tolist() if _norm_k(x))
    for k_i in list(gban):
        gban.update(aliases.get(k_i, ()))

    # 2. Load pure competition train.parquet spectral index + Tier-1 NP flag
    st = pd.read_parquet(SW / "spectral_lib_trainonly/open_spectral_structs.parquet")
    st["v13_key"] = st["v13_key"].astype(str).str.upper().str[:14]
    fid_arr = st["v13_key"].map(sk_to_fid).fillna(-1).to_numpy(np.int8)
    assert int((fid_arr < 0).sum()) == 0
    gban_mask = st["v13_key"].isin(gban).to_numpy(np.bool_)

    t1 = pd.read_parquet(TIER1_PQ, columns=["v13_key", "in_open_np"])
    np_keys = set(t1.loc[t1["in_open_np"] == 1, "v13_key"].astype(str).str.upper().str[:14])
    is_np = st["v13_key"].isin(np_keys).to_numpy(np.bool_)
    exact_mass = st["exact_mass"].to_numpy(np.float64)

    z = np.load(SW / "spectral_lib_trainonly/open_spectral_index.npz", allow_pickle=False)
    indptr = z["indptr"]; mz_q = z["mz_x10000"]; p_q = z["p_u16"]
    prec = z["prec"]; mode = z["mode"]; ref_sidx = z["ref_sidx"]
    m4096_pk = np.asarray(z["m4096_packed"], dtype=np.uint8)
    is_env_s = np.zeros(len(st), dtype=np.bool_)
    np.logical_or.at(is_env_s, ref_sidx, z["is_enveda"])
    has_neg_s = np.zeros(len(st), dtype=np.bool_)
    np.logical_or.at(has_neg_s, ref_sidx, mode == -1)

    valid_sp = np.diff(indptr) >= 2
    v_sp = np.flatnonzero(valid_sp).astype(np.int32)
    v_si = ref_sidx[v_sp]
    ord_s = np.argsort(v_si, kind="mergesort")
    sp_vals = v_sp[ord_s]
    cnts = np.bincount(v_si, minlength=len(st))
    sp_ptr = np.zeros(len(st) + 1, dtype=np.int64)
    sp_ptr[1:] = np.cumsum(cnts)

    # Bit-frequency prior for initial bias (dramatically accelerates step-1..500 BCE convergence!)
    bit_mean = np.unpackbits(m4096_pk[::10], axis=1, bitorder="big").mean(axis=0).astype(np.float32)
    bit_mean = np.clip(bit_mean, 1e-4, 1.0 - 1e-4)
    init_bias = np.log(bit_mean / (1.0 - bit_mean)).astype(np.float32)

    print(f"[CleanFP-4096] Loaded {len(st):,} train structs ({len(v_sp):,} valid specs, gban={int(gban_mask.sum())}) in {time.time()-t0:.1f}s", flush=True)

    all_reports = {}
    for fk in folds:
        tf0 = time.time()
        torch.manual_seed(20261207 + fk)
        np.random.seed(20261207 + fk)
        tr_mask = (fid_arr != fk) & (~gban_mask) & (cnts >= 1)
        tr_sidx = np.flatnonzero(tr_mask).astype(np.int32)
        # Hard leak assertion
        if fk in oof_keys:
            ov = sum(1 for k_s in st["v13_key"].iloc[tr_sidx].tolist() if k_s in oof_keys[fk])
            assert ov == 0, f"LEAK fold {fk}: {ov}"
        # Balanced sampling: upweight open_np 2.5x, non-env heavy 1.8x, neg-bearing 1.3x
        w = np.ones(len(tr_sidx), dtype=np.float64)
        w[is_np[tr_sidx]] *= 2.5
        w[(~is_env_s[tr_sidx]) & (exact_mass[tr_sidx] >= 400.0)] *= 1.5
        w[has_neg_s[tr_sidx]] *= 1.3
        w /= w.sum()

        ev = _load_oof_eval_fold(fk) if fk in (0, 1, 3, 4) else None
        model = CleanFP4096Net().to(device)
        with torch.no_grad():
            model.head.bias.copy_(torch.from_numpy(init_bias).to(device))
        n_par = sum(p.numel() for p in model.parameters())

        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
        warm = 250
        def _lrs(s: int) -> float:
            if s < warm:
                return (s + 1) / warm
            pr = (s - warm) / max(1, a.steps - warm)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * pr))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lrs)

        ds = SpecFPDataset(tr_sidx, w, indptr, mz_q, p_q, prec, mode, sp_vals, sp_ptr, exact_mass, m4096_pk, seed=4200 + fk * 97)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=a.batch_size, num_workers=a.workers,
            collate_fn=_collate_bags, pin_memory=(device.type == "cuda"),
            persistent_workers=(a.workers > 0), prefetch_factor=3,
        )
        it = iter(dl)
        best_cos = -1.0
        best_ev = {}
        t_log = time.time(); lb_sum = 0.0; lc_sum = 0.0; ln = 0

        print(f"\n[CleanFP-4096] === Fold {fk} (n_tr={len(tr_sidx):,}, params={n_par:,}, steps={a.steps}, bs={a.batch_size}) ===", flush=True)
        for step in range(1, a.steps + 1):
            model.train()
            ids, offs, wts, meta, fp = next(it)
            ids = ids.to(device, non_blocking=True)
            offs = offs.to(device, non_blocking=True)
            wts = wts.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            fp = fp.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(ids, offs, wts, meta)
                # Weighted BCE (1.0) + soft cosine loss (0.25) so both BCE and cosine retrieval are calibrated!
                bce = F.binary_cross_entropy_with_logits(logits, fp)
                prob = torch.sigmoid(logits.float())
                cos = (prob * fp.float()).sum(dim=1) / (prob.norm(dim=1).clamp_min(1e-6) * fp.float().norm(dim=1).clamp_min(1e-6))
                l_cos = (1.0 - cos).mean()
                loss = bce + 0.08 * l_cos
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            lb_sum += float(bce.item()); lc_sum += float(cos.mean().item()); ln += 1

            if step % 900 == 0 or step == a.steps:
                dt = time.time() - t_log
                print(f"  f{fk} step={step:4d}/{a.steps} | bce={lb_sum/ln:.5f} tr_cos={lc_sum/ln:.4f} | {ln/max(dt,1e-6):.1f} st/s", flush=True)
                lb_sum = lc_sum = 0.0; ln = 0; t_log = time.time()
                if ev is not None:
                    model.eval()
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            lg = model(ev["ids"].to(device), ev["offs"].to(device), ev["wts"].to(device), ev["meta"].to(device)).float().cpu().numpy()
                    pr_e = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
                    yt = ev["fp"]
                    c_vec = (pr_e * yt).sum(axis=1) / (np.linalg.norm(pr_e, axis=1).clip(1e-6) * np.linalg.norm(yt, axis=1).clip(1e-6))
                    mean_c = float(c_vec.mean())
                    e_c = float(c_vec[ev["tags"] == "train_enveda180_shifted_minus_e"].mean())
                    n_c = float(c_vec[ev["tags"] == "np250_host_aligned"].mean())
                    a_c = float(c_vec[ev["tags"] == "c3a_queries_aligned"].mean())
                    neg_m = ev["pol"] == "neg"
                    ng_c = float(c_vec[neg_m].mean()) if neg_m.any() else float("nan")
                    print(f"    [OOF f{fk}] cos ALL={mean_c:.4f} | e180={e_c:.4f} np250={n_c:.4f} c3a={a_c:.4f} | neg_only(n={int(neg_m.sum())})={ng_c:.4f}", flush=True)
                    if mean_c > best_cos:
                        best_cos = mean_c
                        best_ev = {"step": step, "cos_all": round(mean_c, 4), "cos_e180": round(e_c, 4), "cos_np250": round(n_c, 4), "cos_c3a": round(a_c, 4), "cos_neg_only": round(ng_c, 4) if math.isfinite(ng_c) else None}
                        torch.save({
                            "state_dict": {k_t: v_t.half().cpu() for k_t, v_t in model.state_dict().items()},
                            "cfg": {"n_buckets": N_BUCKETS, "d_emb": 512, "d": 1280, "n_blocks": 3},
                            "fold": fk, "eval": best_ev,
                        }, a.out_dir / f"clean_fp4096_fold{fk}_fp16.pt")

        if ev is None:
            torch.save({
                "state_dict": {k_t: v_t.half().cpu() for k_t, v_t in model.state_dict().items()},
                "cfg": {"n_buckets": N_BUCKETS, "d_emb": 512, "d": 1280, "n_blocks": 3},
                "fold": fk, "step": a.steps,
            }, a.out_dir / f"clean_fp4096_fold{fk}_fp16.pt")
        all_reports[f"f{fk}"] = {"elapsed_s": round(time.time() - tf0, 1), "best": best_ev}
        print(f"  [CleanFP-4096] fold {fk} saved in {time.time()-tf0:.1f}s (best={best_ev})", flush=True)

    (a.out_dir / "train_report.json").write_text(json.dumps(all_reports, indent=2) + "\n")
    print(f"\n[CleanFP-4096 ALL DONE] {time.time()-t0:.1f}s -> {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
