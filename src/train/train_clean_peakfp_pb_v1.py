#!/usr/bin/env python3
"""Clean-Room 5-Fold `CleanPeakFP-PB-v1` — Dual-Polarity Multi-Spectrum Exact-Peak Fourier SDPA Transformer
trained with Dual-Scale Pure-Bayes Listwise CE + Calibrated BCE on `clean_pack_v4`.

Directly attacks BOTH halves of the clean7 vs 11-of-11 gap (attribution task-121 & task-152):
  1. Stage-3 PubChem recall (36/36 missed truths were scanned by live RDKit but ranked >160 by BCE-only FP):
     `[0:4096]` is exact `MorganGenerator(radius=2, fpSize=4096)` trained with direct `CE(cand_fp4096 @ z_4096, 0)`
     against K=127 exact-mass-window isomers -> ZERO extra RDKit cost in Stage 3!
  2. Stage-5 fixed-pool ranking (-0.027 on 902 shared mols):
     Full 6,311-bit (`4096 r=2 + 2048 r=3 + 167 MACCS`) Pure-Bayes dot + calibrated BCE + cosine,
     genuinely orthogonal to `CleanDreaMS-v1` (which uses 1 merged adduct spectrum per SSL Graphormer pass)
     because this model jointly attends over ALL positive + negative + multi-adduct peaks simultaneously!
  3. 100% Clean-Room Provenance: ZERO fp_bits.npy, ZERO BMDMS-NP, ZERO NIST, ZERO synthetic spectra,
     fail-closed `verify_and_mask_zero_leak_v2` (0/766 forbidden, 0 cross-fold leak), 0 bitorder errors.
"""
from __future__ import annotations
import os

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import RDLogger
from torch.utils.data import DataLoader, IterableDataset

RDLogger.DisableLog("rdApp.*")

C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
for _p in (str(C7 / "ver30_clean7"), str(C7 / "frontier_src")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import train_clean_dreams_v1 as dr1  # noqa: E402
import train_mist2026_v2_multispec_gine as m2mod  # noqa: E402
import ver30_common as vc  # noqa: E402

N_BITS_4096 = dr1.N_BITS_4096
N_BITS_6311 = dr1.N_BITS_6311
N_ELEM10 = dr1.N_ELEM10
DIMER_ADDUCT_IDS = dr1.DIMER_ADDUCT_IDS


def _merge_polarity_peaks(
    specs: Sequence[tuple[np.ndarray, np.ndarray, float, int]],
    k_limit: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Merge multi-scan same-polarity spectra (0.01 Da cluster max), return top-K (mz, nl, ad_dm, sq_it)."""
    if not specs:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, empty, 0
    m_parts, nl_parts, ad_parts, w_parts = [], [], [], []
    n_sp = 0
    for mz_i, it_i, prec_mz, aid in specs:
        ma = np.asarray(mz_i, dtype=np.float32)
        ia = np.asarray(it_i, dtype=np.float32)
        if ma.size == 0 or ia.size == 0 or not math.isfinite(prec_mz) or prec_mz <= 10.0:
            continue
        ok = (ma > 0.0) & (ma <= prec_mz + 2.5) & (ia > 0.0)
        if not ok.any():
            continue
        ma = ma[ok]
        ia = ia[ok]
        mx = float(ia.max())
        if mx <= 0.0:
            continue
        wn = ia * (1.0 / mx)
        keep = wn >= 0.001
        if not keep.any():
            continue
        ma = ma[keep]
        wn = wn[keep]
        nm = float(vc.implied_neutral_mass(prec_mz, int(aid)))
        ad_dm = float(prec_mz - nm)
        m_parts.append(ma)
        nl_parts.append((prec_mz - ma).astype(np.float32))
        ad_parts.append(np.full(ma.size, ad_dm, dtype=np.float32))
        w_parts.append(wn)
        n_sp += 1
    if not m_parts:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, empty, 0

    rm = np.concatenate(m_parts)
    rnl = np.concatenate(nl_parts)
    rad = np.concatenate(ad_parts)
    rw = np.concatenate(w_parts)

    if len(m_parts) > 1 and rm.size > 1:
        ord_m = np.argsort(rm, kind="mergesort")
        rm, rnl, rad, rw = rm[ord_m], rnl[ord_m], rad[ord_m], rw[ord_m]
        splits = np.flatnonzero(np.diff(rm) > 0.01) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [rm.size]))
        n_c = starts.size
        cm = np.empty(n_c, dtype=np.float32)
        cnl = np.empty(n_c, dtype=np.float32)
        cad = np.empty(n_c, dtype=np.float32)
        cw = np.empty(n_c, dtype=np.float32)
        for ci, (a, b) in enumerate(zip(starts, ends)):
            idx = a if (b - a == 1) else (a + int(np.argmax(rw[a:b])))
            cm[ci], cnl[ci], cad[ci], cw[ci] = rm[idx], rnl[idx], rad[idx], rw[idx]
        rm, rnl, rad, rw = cm, cnl, cad, cw

    if rm.size > k_limit:
        top = np.argpartition(-rw, k_limit)[:k_limit]
        rm, rnl, rad, rw = rm[top], rnl[top], rad[top], rw[top]
    ord_f = np.argsort(rm, kind="mergesort")
    return rm[ord_f], rnl[ord_f], rad[ord_f], np.sqrt(np.clip(rw[ord_f], 0.0, 1.0)), n_sp


def featurize_mol_peaks_pb(
    spectra: Sequence[dict[str, Any]],
    max_peaks: int = 127,
    rng: np.random.Generator | None = None,
    augment: bool = False,
) -> dict[str, np.ndarray] | None:
    """SINGLE canonical train-serve dual-polarity multi-spectrum peak featurizer (`1+127=128` tokens!)."""
    if not spectra:
        return None
    non_dimer = [s for s in spectra if int(s["adduct_id"]) not in DIMER_ADDUCT_IDS]
    use = non_dimer if non_dimer else list(spectra)

    # Training-only modality/scan dropout so pos-only, neg-only, dual, and low-scan queries stay calibrated!
    if augment and rng is not None and len(use) >= 2:
        pos_s = [s for s in use if int(s["mode"]) == 1]
        neg_s = [s for s in use if int(s["mode"]) == 0]
        if pos_s and neg_s:
            u = float(rng.random())
            if u < 0.15:
                use = pos_s
            elif u < 0.30:
                use = neg_s
        if len(use) > 4:
            k_sub = int(rng.integers(1, min(10, len(use)) + 1))
            pick = rng.choice(len(use), size=k_sub, replace=False)
            use = [use[int(i)] for i in pick]

    pos_in = [(s["mz"], s["it"], float(s["prec_mz"]), int(s["adduct_id"])) for s in use if int(s["mode"]) == 1]
    neg_in = [(s["mz"], s["it"], float(s["prec_mz"]), int(s["adduct_id"])) for s in use if int(s["mode"]) == 0]
    if len(pos_in) > 8:
        pos_in = pos_in[:8]
    if len(neg_in) > 8:
        neg_in = neg_in[:8]

    # Balanced polarity peak budget when dual; full max_peaks when single polarity!
    if pos_in and neg_in:
        k_pos = max_peaks // 2
        k_neg = max_peaks - k_pos
    else:
        k_pos = max_peaks
        k_neg = max_peaks

    pmz, pnl, pad, psq, n_sp_p = _merge_polarity_peaks(pos_in, k_pos)
    nmz, nnl, nad, nsq, n_sp_n = _merge_polarity_peaks(neg_in, k_neg)
    n_p, n_n = pmz.size, nmz.size
    if n_p + n_n == 0:
        return None

    nms = [float(vc.implied_neutral_mass(float(s["prec_mz"]), int(s["adduct_id"]))) for s in use if float(s["prec_mz"]) > 10.0]
    med_nm = float(np.median(nms)) if nms else 300.0

    t_mz = np.zeros(max_peaks, dtype=np.float32)
    t_nl = np.zeros(max_peaks, dtype=np.float32)
    t_ad = np.zeros(max_peaks, dtype=np.float32)
    t_sq = np.zeros(max_peaks, dtype=np.float32)
    t_ng = np.zeros(max_peaks, dtype=np.float32)
    t_vl = np.zeros(max_peaks, dtype=np.bool_)

    tot = min(max_peaks, n_p + n_n)
    if n_p > 0:
        k = min(n_p, max_peaks)
        t_mz[:k], t_nl[:k], t_ad[:k], t_sq[:k] = pmz[:k], pnl[:k], pad[:k], psq[:k]
        t_ng[:k] = 0.0
        t_vl[:k] = True
    if n_n > 0 and n_p < max_peaks:
        k2 = min(n_n, max_peaks - n_p)
        t_mz[n_p : n_p + k2], t_nl[n_p : n_p + k2], t_ad[n_p : n_p + k2], t_sq[n_p : n_p + k2] = nmz[:k2], nnl[:k2], nad[:k2], nsq[:k2]
        t_ng[n_p : n_p + k2] = 1.0
        t_vl[n_p : n_p + k2] = True

    has_p = 1.0 if n_sp_p > 0 else 0.0
    has_n = 1.0 if n_sp_n > 0 else 0.0
    frac_prec = float((np.abs(t_nl[:tot]) < 2.0).mean()) if tot > 0 else 0.0
    meta_sc = np.array([
        math.log1p(max(med_nm, 0.0)) / 10.0,
        has_p,
        has_n,
        has_p * has_n,
        math.log1p(float(n_sp_p)) / 3.0,
        math.log1p(float(n_sp_n)) / 3.0,
        math.log1p(float(n_p)) / 5.0,
        math.log1p(float(n_n)) / 5.0,
        frac_prec,
    ], dtype=np.float32)

    return {
        "t_mz": t_mz, "t_nl": t_nl, "t_ad": t_ad, "t_sq": t_sq, "t_ng": t_ng, "t_vl": t_vl,
        "nm": np.float32(med_nm), "meta_sc": meta_sc,
    }


# ==============================================================================
# Fast Dual-Polarity Fourier SDPA Peak Transformer (`1+127=128` tokens, ~19M params)
# ==============================================================================
class _FourierMass(nn.Module):
    def __init__(self, n_freq: int, p_min: float, p_max: float):
        super().__init__()
        freqs = (2.0 * math.pi) / torch.logspace(math.log10(p_min), math.log10(p_max), n_freq, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = x.float().unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _PeakBlock(nn.Module):
    def __init__(self, d: int = 512, n_heads: int = 8, mlp_mult: float = 2.5, dropout: float = 0.10):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.n1 = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = nn.RMSNorm(self.hd, eps=1e-6)
        self.kn = nn.RMSNorm(self.hd, eps=1e-6)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = nn.RMSNorm(d, eps=1e-6)
        h_dim = int(round(d * mlp_mult / 64.0)) * 64
        self.wvg = nn.Linear(d, 2 * h_dim, bias=False)
        self.w2 = nn.Linear(h_dim, d, bias=False)
        self.dp = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, amask: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = self.qn(q.view(b, l, self.nh, self.hd)).transpose(1, 2)
        k = self.kn(k.view(b, l, self.nh, self.hd)).transpose(1, 2)
        v = v.view(b, l, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=amask, dropout_p=0.0)
        x = x + self.dp(self.wo(y.transpose(1, 2).reshape(b, l, d)))
        u, g = self.wvg(self.n2(x)).chunk(2, dim=-1)
        return x + self.dp(self.w2(self.dp(F.silu(g) * u)))


class CleanPeakFPPBNet(nn.Module):
    def __init__(self, d: int = 512, n_layers: int = 6, n_heads: int = 8, max_peaks: int = 127, n_bits: int = N_BITS_6311, dropout: float = 0.10):
        super().__init__()
        self.cfg = {"d": d, "n_layers": n_layers, "n_heads": n_heads, "max_peaks": max_peaks, "n_bits": n_bits, "dropout": dropout}
        self.f_mz = _FourierMass(32, 0.0025, 1200.0)
        self.f_nl = _FourierMass(32, 0.0025, 1200.0)
        self.f_ad = _FourierMass(12, 0.0050, 120.0)
        self.f_nm = _FourierMass(24, 0.0025, 1500.0)
        self.pk_in = nn.Sequential(nn.Linear(64 + 64 + 24 + 9, d), nn.SiLU(), nn.Linear(d, d), nn.RMSNorm(d, eps=1e-6))
        self.cls_in = nn.Sequential(nn.Linear(48 + 9, d), nn.SiLU(), nn.Linear(d, d), nn.RMSNorm(d, eps=1e-6))
        self.blocks = nn.ModuleList([_PeakBlock(d=d, n_heads=n_heads, mlp_mult=2.5, dropout=dropout) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.pool_q = nn.Linear(d, 1, bias=False)
        self.readout = nn.Sequential(nn.Linear(3 * d, 1536), nn.SiLU(), nn.Dropout(dropout), nn.RMSNorm(1536, eps=1e-6))
        self.fp_head = nn.Linear(1536, n_bits)
        nn.init.normal_(self.fp_head.weight, std=0.005)
        nn.init.zeros_(self.fp_head.bias)  # Clean ~log(128) CE start; BCE calibrates log-odds smoothly!
        self.elem_head = nn.Sequential(nn.Linear(1536, 256), nn.SiLU(), nn.Linear(256, N_ELEM10))

    def forward(
        self,
        t_mz: torch.Tensor, t_nl: torch.Tensor, t_ad: torch.Tensor,
        t_sq: torch.Tensor, t_ng: torch.Tensor, t_vl: torch.Tensor,
        nm: torch.Tensor, meta_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = t_mz.shape[0]
        inv_nm = (1.0 / nm.clamp_min(40.0)).unsqueeze(1)
        it = t_sq.pow(2).clamp(0.0, 2.0)
        sc = torch.stack([
            t_sq,
            torch.log1p(it * 100.0) * (1.0 / 4.6),
            (t_mz * inv_nm).clamp(0.0, 2.0),
            (t_nl * inv_nm).clamp(-0.5, 2.0),
            t_ng,
            (t_nl.abs() < 2.0).float(),
            t_mz - torch.round(t_mz),
            t_nl - torch.round(t_nl),
            (t_ad * 0.02).clamp(-2.0, 2.0),
        ], dim=-1)
        pk_tok = self.pk_in(torch.cat([self.f_mz(t_mz), self.f_nl(t_nl), self.f_ad(t_ad), sc], dim=-1))
        cls_tok = self.cls_in(torch.cat([self.f_nm(nm), meta_sc.float()], dim=-1)).unsqueeze(1)
        x = torch.cat([cls_tok, pk_tok], dim=1)  # (B, 1+K, D)

        valid_all = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=t_vl.device), t_vl], dim=1)
        amask = torch.zeros((b, 1, 1, valid_all.shape[1]), dtype=x.dtype, device=t_vl.device)
        amask.masked_fill_(~valid_all[:, None, None, :], -1.0e4)
        for blk in self.blocks:
            x = blk(x, amask)
        xn = self.norm(x)
        cls_out = xn[:, 0, :]
        pk_out = xn[:, 1:, :]
        aw = self.pool_q(pk_out).squeeze(-1).float().masked_fill(~t_vl, -1e4)
        has_any = t_vl.any(dim=1, keepdim=True)
        ap = torch.softmax(torch.where(has_any, aw, torch.zeros_like(aw)), dim=-1).to(pk_out.dtype)
        pk_attn = torch.bmm(ap.unsqueeze(1), pk_out).squeeze(1) * has_any.to(pk_out.dtype)
        vf = t_vl.float().unsqueeze(-1)
        pk_mean = (pk_out.float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        h = self.readout(torch.cat([cls_out, pk_attn, pk_mean.to(cls_out.dtype)], dim=-1))
        return self.fp_head(h), self.elem_head(h)


class CleanPeakFPPBDataset(IterableDataset):
    def __init__(
        self,
        pack_dir: Path,
        legal_mols: np.ndarray,
        exact_mass: np.ndarray,
        mol_np_flag: np.ndarray,
        mol_spec_indptr: np.ndarray,
        spec_adduct_id: np.ndarray,
        spec_mode: np.ndarray,
        spec_prec_mz: np.ndarray,
        k_neg: int = 127,
        max_peaks: int = 127,
        seed: int = 20261208,
    ):
        super().__init__()
        self.pack_dir = pack_dir
        self.legal_mols = legal_mols
        self.k_neg = int(k_neg)
        self.max_peaks = int(max_peaks)
        self.seed = int(seed)
        self.mol_spec_indptr = mol_spec_indptr
        self.spec_adduct_id = spec_adduct_id
        self.spec_mode = spec_mode
        self.spec_prec_mz = spec_prec_mz

        ord_leg = np.argsort(exact_mass[legal_mols], kind="mergesort")
        self.legal_sorted_mols = legal_mols[ord_leg].astype(np.int64)
        self.legal_sorted_masses = exact_mass[self.legal_sorted_mols]
        tols = np.maximum(exact_mass * 10e-6, 0.005)
        self.neg_lo = np.searchsorted(self.legal_sorted_masses, exact_mass - tols, side="left").astype(np.int32)
        self.neg_hi = np.searchsorted(self.legal_sorted_masses, exact_mass + tols, side="right").astype(np.int32)

        # Weighted molecule sampling: 2.5x NP or >=500 Da, 1.8x has negative spectrum
        has_neg = np.zeros(len(exact_mass), dtype=np.bool_)
        for mi in legal_mols:
            s0, s1 = int(mol_spec_indptr[mi]), int(mol_spec_indptr[mi + 1])
            if (spec_mode[s0:s1] == 0).any():
                has_neg[mi] = True
        mw = np.ones(len(legal_mols), dtype=np.float64)
        mw[(mol_np_flag[legal_mols] > 0) | (exact_mass[legal_mols] >= 500.0)] *= 2.5
        mw[has_neg[legal_mols]] *= 1.8
        self.mol_cdf = np.cumsum(mw)
        self.mol_cdf /= self.mol_cdf[-1]

        self.v13_key = np.load(pack_dir / "mol_v13_key.npy")
        self.raw_ik14 = np.load(pack_dir / "mol_raw_ik14.npy")

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * wid)
        spec_peak_indptr = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        peak_mz_q = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        peak_it_q = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")
        n_leg = len(self.legal_mols)
        k_neg = self.k_neg

        while True:
            if rng.random() < 0.45:
                mi = int(self.legal_mols[int(rng.integers(0, n_leg))])
            else:
                g = int(np.searchsorted(self.mol_cdf, rng.random(), side="right"))
                mi = int(self.legal_mols[min(g, n_leg - 1)])

            s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
            sids = list(range(s0, s1))
            if len(sids) > 12:
                pick = rng.choice(len(sids), size=12, replace=False)
                sids = [sids[int(i)] for i in pick]
            sds = []
            for sid in sids:
                p0, p1 = int(spec_peak_indptr[sid]), int(spec_peak_indptr[sid + 1])
                if p1 > p0:
                    sds.append({
                        "mz": peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4),
                        "it": peak_it_q[p0:p1].astype(np.float32),
                        "prec_mz": float(self.spec_prec_mz[sid]),
                        "adduct_id": int(self.spec_adduct_id[sid]),
                        "mode": int(self.spec_mode[sid]),
                    })
            ft = featurize_mol_peaks_pb(sds, max_peaks=self.max_peaks, rng=rng, augment=True)
            if ft is None:
                continue

            cands = np.empty(1 + k_neg, dtype=np.int64)
            cands[0] = mi
            pv, pr = self.v13_key[mi], self.raw_ik14[mi]
            lo, hi = int(self.neg_lo[mi]), int(self.neg_hi[mi])
            wlen = hi - lo
            used = {mi}
            filled = 0
            if wlen > 1:
                n_try = min(wlen - 1, k_neg)
                if wlen - 1 <= k_neg:
                    for pos in range(lo, hi):
                        ns = int(self.legal_sorted_mols[pos])
                        if ns not in used and self.v13_key[ns] != pv and self.raw_ik14[ns] != pr:
                            used.add(ns); cands[1 + filled] = ns; filled += 1
                            if filled >= k_neg: break
                else:
                    for _ in range(n_try * 4):
                        if filled >= n_try: break
                        ns = int(self.legal_sorted_mols[lo + int(rng.integers(0, wlen))])
                        if ns not in used and self.v13_key[ns] != pv and self.raw_ik14[ns] != pr:
                            used.add(ns); cands[1 + filled] = ns; filled += 1
            while filled < k_neg:
                ns = int(self.legal_sorted_mols[int(rng.integers(0, len(self.legal_sorted_mols)))])
                if ns not in used and self.v13_key[ns] != pv and self.raw_ik14[ns] != pr:
                    used.add(ns); cands[1 + filled] = ns; filled += 1
            ft["cands"] = cands
            yield ft


def _collate_pb(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    out = {}
    for k in ("t_mz", "t_nl", "t_ad", "t_sq", "t_ng", "t_vl", "meta_sc", "cands"):
        if k in batch[0]:
            out[k] = torch.from_numpy(np.stack([x[k] for x in batch]))
    out["nm"] = torch.from_numpy(np.array([x["nm"] for x in batch], dtype=np.float32))
    return out


@torch.no_grad()
def eval_heldout_pb(
    model: CleanPeakFPPBNet,
    val_mols: np.ndarray,
    mol_spec_indptr: np.ndarray, spec_peak_indptr: np.ndarray,
    peak_mz_q: np.ndarray, peak_it_q: np.ndarray,
    spec_prec_mz: np.ndarray, spec_adduct_id: np.ndarray, spec_mode: np.ndarray,
    exact_mass: np.ndarray, all_mass_sorted: np.ndarray, all_ord: np.ndarray,
    fp6311_gpu: torch.Tensor, max_peaks: int, device: torch.device, amp_dtype: torch.dtype,
    require_neg: bool = False,
) -> dict[str, float]:
    model.eval()
    feats, valid_ms = [], []
    for mi in val_mols:
        s0, s1 = int(mol_spec_indptr[mi]), int(mol_spec_indptr[mi + 1])
        sds = []
        for sid in range(s0, s1):
            if require_neg and int(spec_mode[sid]) != 0:
                continue
            p0, p1 = int(spec_peak_indptr[sid]), int(spec_peak_indptr[sid + 1])
            if p1 > p0:
                sds.append({
                    "mz": peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4),
                    "it": peak_it_q[p0:p1].astype(np.float32),
                    "prec_mz": float(spec_prec_mz[sid]),
                    "adduct_id": int(spec_adduct_id[sid]),
                    "mode": int(spec_mode[sid]),
                })
        if not sds:
            continue
        ft = featurize_mol_peaks_pb(sds[:12], max_peaks=max_peaks, augment=False)
        if ft is not None:
            feats.append(ft)
            valid_ms.append(int(mi))
    if not feats:
        return {"mrr6311": 0.0, "mrr4096": 0.0, "bce4096": 0.0, "n": 0}
    n = len(feats)
    all_z = np.empty((n, N_BITS_6311), dtype=np.float32)
    for i0 in range(0, n, 128):
        ch = _collate_pb(feats[i0 : i0 + 128])
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            zf, _ = model(
                ch["t_mz"].to(device), ch["t_nl"].to(device), ch["t_ad"].to(device),
                ch["t_sq"].to(device), ch["t_ng"].to(device), ch["t_vl"].to(device),
                ch["nm"].to(device), ch["meta_sc"].to(device),
            )
        all_z[i0 : i0 + 128] = zf.float().cpu().numpy()

    m63 = m40 = mb40 = 0.0
    cnt = 0
    for i, mi in enumerate(valid_ms):
        m0 = float(exact_mass[mi])
        tol = max(m0 * 10e-6, 0.005)
        lo = int(np.searchsorted(all_mass_sorted, m0 - tol, side="left"))
        hi = int(np.searchsorted(all_mass_sorted, m0 + tol, side="right"))
        cands = all_ord[lo:hi]
        if len(cands) < 2 or mi not in cands:
            continue
        if len(cands) > 512:
            cands = np.concatenate([np.array([mi], dtype=np.int64), cands[cands != mi][:511]])
        c_gpu = torch.from_numpy(cands.astype(np.int64)).to(device)
        cfp = dr1.unpack_bits_little_gpu(fp6311_gpu[c_gpu], N_BITS_6311, out_dtype=torch.float32)
        z = torch.from_numpy(all_z[i]).to(device)
        sc63 = (cfp @ z).cpu().numpy()
        sc40 = (cfp[:, :4096] @ z[:4096]).cpu().numpy()
        lg4 = torch.clamp(z[:4096], -15.0, 15.0)
        ls1 = -F.softplus(-lg4)
        ls0 = -F.softplus(lg4)
        sb40 = (cfp[:, :4096] @ (ls1 - ls0) + ls0.sum()).cpu().numpy()
        tp = int(np.flatnonzero(cands == mi)[0])
        for sc, acc in ((sc63, 0), (sc40, 1), (sb40, 2)):
            rk = 1 + int(np.sum(sc > sc[tp]))
            if rk <= 25:
                if acc == 0: m63 += 1.0 / rk
                elif acc == 1: m40 += 1.0 / rk
                else: mb40 += 1.0 / rk
        cnt += 1
    return {"mrr6311": m63 / max(1, cnt), "mrr4096": m40 / max(1, cnt), "bce4096": mb40 / max(1, cnt), "n": cnt}


def save_pb_fp16(model: CleanPeakFPPBNet, sd: dict[str, torch.Tensor], path: Path, meta: dict[str, Any]) -> None:
    out_sd = {k: (v.detach().float().cpu() if "freqs" in k else (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())) for k, v in sd.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "CleanPeakFPPBNet_v1", "cfg": model.cfg, "model": out_sd, "meta": meta}, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, default=C7 / "clean_pack_v4")
    ap.add_argument("--out-dir", type=Path, default=C7 / "peakfp_pb_v1_clean4")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--k-neg", type=int, default=127)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--w-bce", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--sanity", action="store_true")
    a = ap.parse_args()

    t_global = time.time()
    device = torch.device("cpu") if a.sanity else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"[CleanPeakFP-PB-v1] device={device} amp={amp_dtype} d={a.d} L={a.layers} steps={a.max_steps} bs={a.batch_size} lr={a.lr} w_bce={a.w_bce}", flush=True)
    forbid_csv = C7 / "frontier_src/zero_leak_forbidden_keys.csv"
    folds_arr, audit = m2mod.verify_and_mask_zero_leak_v2(a.pack_dir, extra_exclude_csvs=([forbid_csv] if forbid_csv.is_file() else ()))
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)
    assert audit["forbidden_overlap"] == 0 and audit["cross_fold_leak"] == 0 and audit["synthetic_spectra_count"] == 0 and audit["n_forbidden_checked"] >= 700

    fp6311_packed = dr1.load_pack_fp6311_packed(a.pack_dir)
    dr1.verify_fp6311_bitorder(a.pack_dir, fp6311_packed, device, n_check=5)
    print(f"[FP6311 BITORDER PASS] shape={fp6311_packed.shape}", flush=True)

    fp6311_gpu = torch.from_numpy(fp6311_packed).to(device)
    elem10_gpu = torch.from_numpy(np.log1p(np.load(a.pack_dir / "mol_elem10.npy").astype(np.float32))).to(device)
    exact_mass = np.load(a.pack_dir / "mol_exact_mass.npy").astype(np.float64)
    mol_np_flag = np.load(a.pack_dir / "mol_np_flag.npy").astype(np.uint8)
    mol_spec_indptr = np.load(a.pack_dir / "mol_spec_indptr.npy").astype(np.int64)
    spec_peak_indptr = np.load(a.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
    peak_mz_q = np.load(a.pack_dir / "peak_mz_q.npy", mmap_mode="r")
    peak_it_q = np.load(a.pack_dir / "peak_it_q.npy", mmap_mode="r")
    spec_prec_mz = np.load(a.pack_dir / "spec_prec_mz.npy").astype(np.float64)
    spec_adduct_id = np.load(a.pack_dir / "spec_adduct_id.npy").astype(np.int64)
    spec_mode = np.load(a.pack_dir / "spec_mode.npy").astype(np.int64)
    all_ord = np.argsort(exact_mass, kind="mergesort").astype(np.int64)
    all_mass_sorted = exact_mass[all_ord]
    spec_counts = np.diff(mol_spec_indptr)

    fold_list = [0] if a.sanity else [int(x.strip()) for x in a.folds.split(",") if x.strip()]
    for fold in fold_list:
        t_f = time.time()
        rng = np.random.default_rng(a.seed + fold * 6151)
        torch.manual_seed(a.seed + fold * 6151)
        legal_mols = np.flatnonzero((folds_arr >= 0) & (folds_arr != fold) & (spec_counts > 0) & (exact_mass > 25.0)).astype(np.int32)
        val_all = np.flatnonzero((folds_arr == fold) & (spec_counts > 0) & (exact_mass > 25.0)).astype(np.int32)
        va_hold = rng.choice(val_all, size=min(1500, len(val_all)), replace=False)
        va_np = rng.choice(val_all[mol_np_flag[val_all] > 0], size=min(600, int((mol_np_flag[val_all] > 0).sum())), replace=False)
        va_hi = rng.choice(val_all[exact_mass[val_all] >= 500.0], size=min(500, int((exact_mass[val_all] >= 500.0).sum())), replace=False)
        va_neg = rng.choice(val_all, size=min(1500, len(val_all)), replace=False)

        ds = CleanPeakFPPBDataset(
            a.pack_dir, legal_mols, exact_mass, mol_np_flag, mol_spec_indptr,
            spec_adduct_id, spec_mode, spec_prec_mz, k_neg=a.k_neg, max_peaks=127, seed=a.seed + 100 * fold,
        )
        bs_now = 4 if a.sanity else int(a.batch_size)
        dl = DataLoader(ds, batch_size=bs_now, num_workers=(0 if a.sanity else a.workers), collate_fn=_collate_pb, pin_memory=(device.type == "cuda"), persistent_workers=((not a.sanity) and a.workers > 0))
        model = CleanPeakFPPBNet(d=a.d, n_layers=a.layers, n_heads=8, max_peaks=127, n_bits=N_BITS_6311, dropout=0.10).to(device)
        ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98), fused=(device.type == "cuda"))
        max_steps = 5 if a.sanity else int(a.max_steps)
        warmup = min(800, max(2, max_steps // 10))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: (st + 1) / warmup if st < warmup else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, max_steps - warmup))))
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
        zeros_lbl = torch.zeros(bs_now, dtype=torch.long, device=device)

        print(f"[CleanPeakFP-PB-v1 Fold {fold}] legal_mols={len(legal_mols):,} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
        it = iter(dl)
        best_sc = -1.0
        best_meta: dict[str, Any] = {}
        ckpt_best = a.out_dir / f"clean_peakfp_pb_v1_fold{fold}_best_fp16.pt"
        ckpt_last = a.out_dir / f"clean_peakfp_pb_v1_fold{fold}_last_fp16.pt"
        t_blk = time.time()
        rk63_a = rk40_a = bce_a = el_a = acc1_a = 0.0
        n_log = 0
        model.train()

        for step in range(1, max_steps + 1):
            b = next(it)
            t_mz = b["t_mz"].to(device, non_blocking=True)
            t_nl = b["t_nl"].to(device, non_blocking=True)
            t_ad = b["t_ad"].to(device, non_blocking=True)
            t_sq = b["t_sq"].to(device, non_blocking=True)
            t_ng = b["t_ng"].to(device, non_blocking=True)
            t_vl = b["t_vl"].to(device, non_blocking=True)
            nm = b["nm"].to(device, non_blocking=True)
            meta_sc = b["meta_sc"].to(device, non_blocking=True)
            cs_t = b["cands"].to(device, non_blocking=True)
            el_tgt = elem10_gpu[cs_t[:, 0]]

            # Gentle training jitter on peaks
            j_mz = torch.empty_like(t_mz).uniform_(-0.001, 0.001) * t_vl
            t_mz = (t_mz + j_mz).clamp(min=0.0)
            t_nl = t_nl - j_mz
            t_sq = (t_sq * torch.empty_like(t_sq).uniform_(0.92, 1.08)).clamp(0.0, 1.0) * t_vl
            drop_m = (torch.rand_like(t_sq) < 0.06) & (t_vl.sum(dim=1, keepdim=True) >= 12)
            t_vl = t_vl & (~drop_m)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_fp, z_el = model(t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, nm, meta_sc)
                cand_fp = dr1.unpack_bits_little_gpu(fp6311_gpu[cs_t], N_BITS_6311, out_dtype=(amp_dtype if device.type == "cuda" else torch.float32))
                true_fp = cand_fp[:, 0, :]
                sc_63 = torch.bmm(cand_fp, z_fp.to(cand_fp.dtype).unsqueeze(-1)).squeeze(-1).float()
                sc_40 = torch.bmm(cand_fp[:, :, :4096], z_fp[:, :4096].to(cand_fp.dtype).unsqueeze(-1)).squeeze(-1).float()
                l_rk63 = F.cross_entropy(sc_63, zeros_lbl)
                l_rk40 = F.cross_entropy(sc_40, zeros_lbl)
                l_bce = F.binary_cross_entropy_with_logits(z_fp.float(), true_fp.float())
                l_el = F.smooth_l1_loss(z_el.float(), el_tgt)
                loss = 0.60 * l_rk63 + 0.40 * l_rk40 + float(a.w_bce) * l_bce + 0.10 * l_el

            assert math.isfinite(float(loss.detach())), f"Non-finite loss at step {step}"
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()

            eff_d = min(0.999, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(eff_d).add_(v.detach().float(), alpha=1.0 - eff_d)
                    else:
                        ema_sd[k].copy_(v)

            rk63_a += float(l_rk63.detach()); rk40_a += float(l_rk40.detach()); bce_a += float(l_bce.detach()); el_a += float(l_el.detach())
            acc1_a += float((sc_63.detach().argmax(dim=1) == 0).float().mean()); n_log += 1

            if a.sanity or step in (100, 500) or (step % 1000 == 0):
                dt = time.time() - t_blk; sps = n_log / max(dt, 1e-3); eta_m = (max_steps - step) / max(sps, 1e-3) / 60.0
                print(f"[f={fold} step {step:5d}/{max_steps}] lr={sched.get_last_lr()[0]:.2e} rk63={rk63_a/n_log:.3f} rk40={rk40_a/n_log:.3f} bce={bce_a/n_log:.4f} el={el_a/n_log:.4f} acc1={acc1_a/n_log:.4f} ({sps:.2f} st/s, ETA {eta_m:.1f}m)", flush=True)
                rk63_a = rk40_a = bce_a = el_a = acc1_a = 0.0; n_log = 0; t_blk = time.time()

            if (not a.sanity) and ((step % a.eval_every == 0) or (step == max_steps)):
                t_ev = time.time()
                live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: v.to(live_sd[k].dtype) for k, v in ema_sd.items()}, strict=True)
                ev_h = eval_heldout_pb(model, va_hold, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 127, device, amp_dtype)
                ev_np = eval_heldout_pb(model, va_np, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 127, device, amp_dtype)
                ev_hi = eval_heldout_pb(model, va_hi, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 127, device, amp_dtype)
                ev_ng = eval_heldout_pb(model, va_neg, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 127, device, amp_dtype, require_neg=True)
                model.load_state_dict(live_sd, strict=True); model.train()
                sel = 0.40 * ev_h["mrr6311"] + 0.30 * ev_np["mrr6311"] + 0.15 * ev_hi["mrr6311"] + 0.15 * ev_ng["mrr6311"]
                meta_now = {"fold": fold, "step": step, "select": round(sel, 5), "hold": ev_h, "np": ev_np, "hi500": ev_hi, "neg": ev_ng, "audit": audit}
                mark = ""
                if sel > best_sc:
                    best_sc = sel; best_meta = meta_now; save_pb_fp16(model, ema_sd, ckpt_best, meta_now); mark = " *BEST*"
                if step == max_steps:
                    save_pb_fp16(model, ema_sd, ckpt_last, meta_now)
                print(
                    f"  [EVAL f={fold} step={step}] ({time.time()-t_ev:.1f}s) SEL={sel:.4f} | "
                    f"HOLD 63={ev_h['mrr6311']:.4f}/40={ev_h['mrr4096']:.4f}/b40={ev_h['bce4096']:.4f} | "
                    f"NP 63={ev_np['mrr6311']:.4f}/40={ev_np['mrr4096']:.4f} | HI500={ev_hi['mrr6311']:.4f} | NEG={ev_ng['mrr6311']:.4f}{mark}",
                    flush=True,
                )

        if a.sanity:
            print(f"[SANITY PASS] 5 steps + bitorder + zero-leak verified in {time.time()-t_f:.1f}s!", flush=True)
            return 0
        print(f"[Fold {fold} DONE] elapsed={(time.time()-t_f)/60:.1f}m best={json.dumps({k: v for k, v in best_meta.items() if k != 'audit'})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
