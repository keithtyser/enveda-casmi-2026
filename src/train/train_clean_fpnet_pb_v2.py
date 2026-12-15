#!/usr/bin/env python3
"""Clean-Room 5-Fold `CleanFPNet-PB-v2` — 10-Layer Pre-RMSNorm + QK-Norm + SwiGLU Single-Adduct/Multi-CE
Pure-Bayes 6,311-bit Fingerprint Transformer on `clean_pack_v4`.

Direct clean-room successor to `FPNet-v6-CleanBayes` (strongest scratch neural family in 11-of-11),
strictly orthogonal to BOTH `CleanPeakFP-PB-v1` (merged pos+neg 6L) and `CleanDreaMS-v1` (SSL Graphormer):
  1. 10-Layer Pre-RMSNorm + QK-Norm + SwiGLU (`d=512, L=10, H=8, ff=1408`) + Multi-Scale fp32 `SinEmbV6`
     on `(mz, NL, prec_mz, nmass)` + Triple Pooling (`CLS + Mean + LearnedAttnPool`).
  2. 50/50 Multi-View Sampling: 50% full-spectrum uniform passes across ALL legal spectra + 50%
     structure/NP/high-mass/negative-balanced sampling, with 40% random same-adduct multi-CE merging (2..4 scans).
  3. Dual-Scale Pure-Bayes Listwise CE + Calibrated BCE on standard RDKit `6,311`-bit multi-scale target:
     `0.60 * CE(cand_fp6311 @ z_6311, 0) + 0.40 * CE(cand_fp4096 @ z_4096, 0) + w_bce * BCE + 0.10 * SmoothL1(elem10)`.
  4. 100% Clean-Room & Zero-Numba: `verify_and_mask_zero_leak_v2`, `verify_fp6311_bitorder`, fp32 `SinEmbV6`,
     and fail-closed `bf16` vs `fp32` parity check in `--sanity`. Runs identically on G4, 3090, Spark, and Kaggle T4.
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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.10):
        super().__init__()
        self.w12 = nn.Linear(d_in, d_hidden * 2)
        self.w3 = nn.Linear(d_hidden, d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class SinEmbV6(nn.Module):
    """Multi-scale sinusoidal scalar embedding covering 0.005 Da to 2,000 Da, strictly fp32."""

    def __init__(self, dim: int, lo: float = -2.3, hi: float = 3.3):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, n) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            a = x.float().unsqueeze(-1) * self.inv.float()
            return torch.cat([torch.sin(a), torch.cos(a)], dim=-1).to(x.dtype)


class SwiGLUQKBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, ff_hidden: int = 1408, dropout: float = 0.10):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, ff_hidden, d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = self.q_norm(q)
        k = self.k_norm(k)
        attn_m = key_valid[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_m)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.n2(x)))


class CleanFPNetPBv2(nn.Module):
    """10-Layer Pre-RMSNorm + QK-Norm + SwiGLU + Triple-Pool Pure-Bayes 6,311-bit Transformer."""

    def __init__(
        self,
        n_bits: int = N_BITS_6311,
        d_model: int = 512,
        n_layers: int = 10,
        n_heads: int = 8,
        ff_hidden: int = 1408,
        max_peaks: int = 128,
        dropout: float = 0.10,
        n_adducts: int = 32,
        n_elem: int = N_ELEM10,
    ):
        super().__init__()
        self.cfg = {
            "n_bits": n_bits, "d_model": d_model, "n_layers": n_layers, "n_heads": n_heads,
            "ff_hidden": ff_hidden, "max_peaks": max_peaks, "dropout": dropout,
            "n_adducts": n_adducts, "n_elem": n_elem,
        }
        self.n_adducts = n_adducts
        self.mz_emb = SinEmbV6(d_model, lo=-2.3, hi=3.3)
        self.nl_emb = SinEmbV6(d_model, lo=-2.3, hi=3.3)
        self.int_emb = nn.Linear(3, d_model)
        self.pk_proj = nn.Linear(3 * d_model, d_model)

        self.prec_emb = SinEmbV6(d_model, lo=-2.3, hi=3.3)
        self.nm_emb = SinEmbV6(d_model // 2, lo=-2.3, hi=3.3)
        self.adduct_emb = nn.Embedding(n_adducts, d_model)
        self.mode_emb = nn.Embedding(2, d_model)
        self.meta_proj = nn.Linear(d_model + d_model // 2 + 4, d_model)

        self.blocks = nn.ModuleList([SwiGLUQKBlock(d_model, n_heads, ff_hidden, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.attn_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        h_dim = 3 * d_model
        self.fp_head = nn.Sequential(
            nn.Linear(h_dim, 2048),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2048, n_bits),
        )
        nn.init.normal_(self.fp_head[-1].weight, std=0.008)
        nn.init.zeros_(self.fp_head[-1].bias)
        self.elem_head = nn.Sequential(nn.Linear(h_dim, 256), nn.SiLU(), nn.Linear(256, n_elem))

    def forward(
        self,
        mz: torch.Tensor,
        it_sqrt: torch.Tensor,
        mask: torch.Tensor,
        prec_mz: torch.Tensor,
        nmass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        n_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = mz.shape[0]
        nl = (prec_mz[:, None] - mz).clamp(min=-2.5)
        it_raw = it_sqrt * it_sqrt
        mz_frac = (mz / prec_mz[:, None].clamp(min=50.0)).clamp(0.0, 1.2)
        it_feat = torch.stack([it_sqrt, it_raw, mz_frac], dim=-1)
        p_tok = self.pk_proj(torch.cat([self.mz_emb(mz), self.nl_emb(nl), self.int_emb(it_feat)], dim=-1))

        mode_sign = (mode_id.float() * 2.0 - 1.0).unsqueeze(-1)
        n_pks_f = torch.log1p(mask.float().sum(dim=1, keepdim=True)) / 5.0
        g_in = torch.cat([
            self.prec_emb(prec_mz),
            self.nm_emb(nmass),
            (n_merged / 4.0).unsqueeze(-1),
            mode_sign,
            torch.log1p(prec_mz.clamp(min=0.0)).unsqueeze(-1) / 10.0,
            n_pks_f,
        ], dim=-1)
        g_tok = self.meta_proj(g_in) + self.adduct_emb(adduct_id.clamp(0, self.n_adducts - 1)) + self.mode_emb(mode_id.clamp(0, 1))
        x = torch.cat([g_tok.unsqueeze(1), p_tok], dim=1)
        valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=mask.device), mask], dim=1)
        for blk in self.blocks:
            x = blk(x, valid)
        x = self.norm(x)
        cls_v = x[:, 0]
        pk_x = x[:, 1:]
        m_f = mask.float().unsqueeze(-1)
        mean_v = (pk_x.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        att_logits = self.attn_pool(pk_x).squeeze(-1).float().masked_fill(~mask, -1e4)
        has_any = mask.any(dim=1, keepdim=True)
        att_w = torch.softmax(torch.where(has_any, att_logits, torch.zeros_like(att_logits)), dim=1) * has_any.float()
        att_v = torch.bmm(att_w.unsqueeze(1).to(pk_x.dtype), pk_x).squeeze(1)
        h = torch.cat([cls_v, mean_v.to(cls_v.dtype), att_v], dim=-1)
        return self.fp_head(h), self.elem_head(h)


def featurize_fpnet_adduct_spectra(
    spectra: Sequence[tuple[np.ndarray, np.ndarray, float]],
    adduct_id: int,
    mode_id: int,
    max_peaks: int = 128,
) -> dict[str, Any]:
    """SINGLE canonical train-serve single-adduct/multi-CE peak featurizer -> `(mz, it_sqrt, mask, ...)`."""
    n_slots = len(spectra)
    assert n_slots >= 1
    pmz = float(spectra[0][2])
    nmass = float(vc.implied_neutral_mass(pmz, int(adduct_id)))
    m_parts, w_parts = [], []
    for mz_i, it_i, _ in spectra:
        ma = np.asarray(mz_i, dtype=np.float32)
        ia = np.asarray(it_i, dtype=np.float32)
        ok = (ma > 0.0) & (ma <= pmz + 2.5) & (ia > 0.0)
        if not ok.any():
            continue
        ma = ma[ok]; ia = ia[ok]
        mx = float(ia.max())
        if mx <= 0.0:
            continue
        wn = ia * (1.0 / mx)
        keep = wn >= 0.001
        if keep.any():
            m_parts.append(ma[keep]); w_parts.append(wn[keep])

    mz_out = np.zeros(max_peaks, dtype=np.float32)
    sq_out = np.zeros(max_peaks, dtype=np.float32)
    mk_out = np.zeros(max_peaks, dtype=np.bool_)
    if m_parts:
        rm = np.concatenate(m_parts) if len(m_parts) > 1 else m_parts[0]
        rw = np.concatenate(w_parts) if len(w_parts) > 1 else w_parts[0]
        ord_m = np.argsort(rm, kind="mergesort")
        rm, rw = rm[ord_m], rw[ord_m]
        if len(m_parts) > 1 and rm.size > 1:
            splits = np.flatnonzero(np.diff(rm) > 0.01) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [rm.size]))
            mm = np.empty(starts.size, dtype=np.float32)
            mw = np.empty(starts.size, dtype=np.float32)
            for ci, (a, b) in enumerate(zip(starts, ends)):
                if b - a == 1:
                    mm[ci], mw[ci] = rm[a], rw[a]
                else:
                    best = a + int(np.argmax(rw[a:b]))
                    mm[ci], mw[ci] = rm[best], rw[best]
            rm, rw = mm, mw
        if rm.size > max_peaks:
            top = np.argpartition(-rw, max_peaks)[:max_peaks]
            rm, rw = rm[top], rw[top]
            ord2 = np.argsort(rm, kind="mergesort")
            rm, rw = rm[ord2], rw[ord2]
        k = rm.size
        mz_out[:k] = rm
        sq_out[:k] = np.sqrt(np.clip(rw, 0.0, 1.0))
        mk_out[:k] = True

    return {
        "mz": mz_out, "it_sqrt": sq_out, "mask": mk_out,
        "prec_mz": np.float32(pmz), "nmass": np.float32(nmass),
        "adduct_id": np.int64(adduct_id), "mode_id": np.int64(mode_id),
        "n_merged": np.float32(min(8, n_slots)),
    }


def _collate_fpnet(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    out = {
        "mz": torch.from_numpy(np.stack([x["mz"] for x in batch])),
        "it_sqrt": torch.from_numpy(np.stack([x["it_sqrt"] for x in batch])),
        "mask": torch.from_numpy(np.stack([x["mask"] for x in batch])),
        "prec_mz": torch.from_numpy(np.array([x["prec_mz"] for x in batch], dtype=np.float32)),
        "nmass": torch.from_numpy(np.array([x["nmass"] for x in batch], dtype=np.float32)),
        "adduct_id": torch.from_numpy(np.array([x["adduct_id"] for x in batch], dtype=np.int64)),
        "mode_id": torch.from_numpy(np.array([x["mode_id"] for x in batch], dtype=np.int64)),
        "n_merged": torch.from_numpy(np.array([x["n_merged"] for x in batch], dtype=np.float32)),
    }
    if "cands" in batch[0]:
        out["cands"] = torch.from_numpy(np.stack([x["cands"] for x in batch]))
    return out


class CleanFPNetPBv2Dataset(IterableDataset):
    """50% full-spectrum uniform passes + 50% NP/high-mass/neg-balanced structure sampling + 40% multi-CE merge."""

    def __init__(
        self, pack_dir: Path, legal_mols: np.ndarray, exact_mass: np.ndarray, mol_np_flag: np.ndarray,
        mol_spec_indptr: np.ndarray, spec_adduct_id: np.ndarray, spec_mode: np.ndarray, spec_prec_mz: np.ndarray,
        k_neg: int = 127, max_peaks: int = 128, merge_prob: float = 0.40, seed: int = 20261208,
    ):
        super().__init__()
        self.pack_dir = pack_dir
        self.legal_mols = legal_mols
        self.k_neg = int(k_neg)
        self.max_peaks = int(max_peaks)
        self.merge_prob = float(merge_prob)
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

        # Build legal non-dimer spectrum index for Stream A (uniform over spectra)
        sids_all, smol_all = [], []
        has_neg = np.zeros(len(exact_mass), dtype=np.bool_)
        for mi in legal_mols:
            s0, s1 = int(mol_spec_indptr[mi]), int(mol_spec_indptr[mi + 1])
            for sid in range(s0, s1):
                if int(spec_adduct_id[sid]) not in DIMER_ADDUCT_IDS:
                    sids_all.append(sid)
                    smol_all.append(int(mi))
                    if int(spec_mode[sid]) == 0:
                        has_neg[mi] = True
        self.legal_sids = np.asarray(sids_all, dtype=np.int32)
        self.legal_sid_mol = np.asarray(smol_all, dtype=np.int32)

        # Stream B: NP/high-mass/negative balanced molecules
        mw = np.ones(len(legal_mols), dtype=np.float64)
        mw[(mol_np_flag[legal_mols] > 0) | (exact_mass[legal_mols] >= 500.0)] *= 2.5
        mw[has_neg[legal_mols]] *= 2.0
        self.mol_cdf = np.cumsum(mw); self.mol_cdf /= self.mol_cdf[-1]

        self.v13_key = np.load(pack_dir / "mol_v13_key.npy")
        self.raw_ik14 = np.load(pack_dir / "mol_raw_ik14.npy")

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 13159 * wid)
        spec_peak_indptr = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        peak_mz_q = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        peak_it_q = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")
        n_s = len(self.legal_sids)
        n_m = len(self.legal_mols)
        k_neg = self.k_neg

        while True:
            if rng.random() < 0.50:
                idx = int(rng.integers(0, n_s))
                sid0 = int(self.legal_sids[idx])
                mi = int(self.legal_sid_mol[idx])
            else:
                g = int(np.searchsorted(self.mol_cdf, rng.random(), side="right"))
                mi = int(self.legal_mols[min(g, n_m - 1)])
                s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
                cand_s = [s for s in range(s0, s1) if int(self.spec_adduct_id[s]) not in DIMER_ADDUCT_IDS]
                if not cand_s:
                    continue
                sid0 = cand_s[int(rng.integers(0, len(cand_s)))]

            ad0 = int(self.spec_adduct_id[sid0])
            md0 = int(self.spec_mode[sid0])
            s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
            same = [s for s in range(s0, s1) if int(self.spec_adduct_id[s]) == ad0]
            if len(same) > 1 and rng.random() < self.merge_prob:
                k_m = int(rng.integers(2, min(5, len(same)) + 1))
                pick = [int(same[int(i)]) for i in rng.choice(len(same), size=k_m, replace=False)]
            else:
                pick = [sid0]

            sp_t = []
            for sid in pick:
                p0, p1 = int(spec_peak_indptr[sid]), int(spec_peak_indptr[sid + 1])
                if p1 > p0:
                    sp_t.append((peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4), peak_it_q[p0:p1].astype(np.float32), float(self.spec_prec_mz[sid])))
            if not sp_t:
                continue
            ft = featurize_fpnet_adduct_spectra(sp_t, ad0, md0, max_peaks=self.max_peaks)

            cands = np.empty(1 + k_neg, dtype=np.int64)
            cands[0] = mi
            pv, pr = self.v13_key[mi], self.raw_ik14[mi]
            lo, hi = int(self.neg_lo[mi]), int(self.neg_hi[mi])
            wlen = hi - lo
            used = {mi}; filled = 0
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


@torch.no_grad()
def eval_heldout_fpnet(
    model: CleanFPNetPBv2, val_mols: np.ndarray,
    mol_spec_indptr: np.ndarray, spec_peak_indptr: np.ndarray, peak_mz_q: np.ndarray, peak_it_q: np.ndarray,
    spec_prec_mz: np.ndarray, spec_adduct_id: np.ndarray, spec_mode: np.ndarray,
    exact_mass: np.ndarray, all_mass_sorted: np.ndarray, all_ord: np.ndarray,
    fp6311_gpu: torch.Tensor, max_peaks: int, device: torch.device, amp_dtype: torch.dtype, require_neg: bool = False,
) -> dict[str, float]:
    model.eval()
    feats, valid_ms = [], []
    for mi in val_mols:
        s0, s1 = int(mol_spec_indptr[mi]), int(mol_spec_indptr[mi + 1])
        cands_s = [s for s in range(s0, s1) if (int(spec_adduct_id[s]) not in DIMER_ADDUCT_IDS) and ((not require_neg) or int(spec_mode[s]) == 0)]
        if not cands_s:
            continue
        ad0 = int(spec_adduct_id[cands_s[0]]); md0 = int(spec_mode[cands_s[0]])
        same = [s for s in cands_s if int(spec_adduct_id[s]) == ad0][:4]
        sp_t = []
        for sid in same:
            p0, p1 = int(spec_peak_indptr[sid]), int(spec_peak_indptr[sid + 1])
            if p1 > p0:
                sp_t.append((peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4), peak_it_q[p0:p1].astype(np.float32), float(spec_prec_mz[sid])))
        if sp_t:
            feats.append(featurize_fpnet_adduct_spectra(sp_t, ad0, md0, max_peaks=max_peaks))
            valid_ms.append(int(mi))
    if not feats:
        return {"mrr6311": 0.0, "mrr4096": 0.0, "n": 0}
    all_z = np.empty((len(feats), N_BITS_6311), dtype=np.float32)
    for i0 in range(0, len(feats), 128):
        ch = _collate_fpnet(feats[i0 : i0 + 128])
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            zf, _ = model(
                ch["mz"].to(device), ch["it_sqrt"].to(device), ch["mask"].to(device),
                ch["prec_mz"].to(device), ch["nmass"].to(device), ch["adduct_id"].to(device),
                ch["mode_id"].to(device), ch["n_merged"].to(device),
            )
        all_z[i0 : i0 + 128] = zf.float().cpu().numpy()
    m63 = m40 = 0.0; cnt = 0
    for i, mi in enumerate(valid_ms):
        m0 = float(exact_mass[mi]); tol = max(m0 * 10e-6, 0.005)
        cands = all_ord[int(np.searchsorted(all_mass_sorted, m0 - tol, side="left")) : int(np.searchsorted(all_mass_sorted, m0 + tol, side="right"))]
        if len(cands) < 2 or mi not in cands: continue
        if len(cands) > 512:
            cands = np.concatenate([np.array([mi], dtype=np.int64), cands[cands != mi][:511]])
        cfp = dr1.unpack_bits_little_gpu(fp6311_gpu[torch.from_numpy(cands.astype(np.int64)).to(device)], N_BITS_6311, out_dtype=torch.float32)
        z = torch.from_numpy(all_z[i]).to(device)
        sc63 = (cfp @ z).cpu().numpy(); sc40 = (cfp[:, :4096] @ z[:4096]).cpu().numpy()
        tp = int(np.flatnonzero(cands == mi)[0])
        r63 = 1 + int(np.sum(sc63 > sc63[tp])); r40 = 1 + int(np.sum(sc40 > sc40[tp]))
        if r63 <= 25: m63 += 1.0 / r63
        if r40 <= 25: m40 += 1.0 / r40
        cnt += 1
    return {"mrr6311": m63 / max(1, cnt), "mrr4096": m40 / max(1, cnt), "n": cnt}


def save_fpnet_fp16(model: CleanFPNetPBv2, sd: dict[str, torch.Tensor], path: Path, meta: dict[str, Any]) -> None:
    out_sd = {k: (v.detach().float().cpu() if k.endswith(".inv") else (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())) for k, v in sd.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "CleanFPNetPBv2", "cfg": model.cfg, "model": out_sd, "meta": meta}, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, default=C7 / "clean_pack_v4")
    ap.add_argument("--out-dir", type=Path, default=C7 / "fpnet_pb_v2_clean4")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--k-neg", type=int, default=127)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--w-bce", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--sanity", action="store_true")
    a = ap.parse_args()

    device = torch.device("cpu") if a.sanity else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"[CleanFPNet-PB-v2] device={device} amp={amp_dtype} steps={a.max_steps} bs={a.batch_size} lr={a.lr} w_bce={a.w_bce}", flush=True)
    forbid_csv = C7 / "frontier_src/zero_leak_forbidden_keys.csv"
    folds_arr, audit = m2mod.verify_and_mask_zero_leak_v2(a.pack_dir, extra_exclude_csvs=([forbid_csv] if forbid_csv.is_file() else ()))
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)
    assert audit["forbidden_overlap"] == 0 and audit["cross_fold_leak"] == 0 and audit["synthetic_spectra_count"] == 0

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
        rng = np.random.default_rng(a.seed + fold * 7919)
        torch.manual_seed(a.seed + fold * 7919)
        legal_mols = np.flatnonzero((folds_arr >= 0) & (folds_arr != fold) & (spec_counts > 0) & (exact_mass > 25.0)).astype(np.int32)
        val_all = np.flatnonzero((folds_arr == fold) & (spec_counts > 0) & (exact_mass > 25.0)).astype(np.int32)
        va_hold = rng.choice(val_all, size=min(1500, len(val_all)), replace=False)
        va_np = rng.choice(val_all[mol_np_flag[val_all] > 0], size=min(600, int((mol_np_flag[val_all] > 0).sum())), replace=False)
        va_hi = rng.choice(val_all[exact_mass[val_all] >= 500.0], size=min(500, int((exact_mass[val_all] >= 500.0).sum())), replace=False)
        va_neg = rng.choice(val_all, size=min(1500, len(val_all)), replace=False)

        ds = CleanFPNetPBv2Dataset(a.pack_dir, legal_mols, exact_mass, mol_np_flag, mol_spec_indptr, spec_adduct_id, spec_mode, spec_prec_mz, k_neg=a.k_neg, max_peaks=128, seed=a.seed + 100 * fold)
        bs_now = 4 if a.sanity else int(a.batch_size)
        dl = DataLoader(ds, batch_size=bs_now, num_workers=(0 if a.sanity else a.workers), collate_fn=_collate_fpnet, pin_memory=(device.type == "cuda"), persistent_workers=((not a.sanity) and a.workers > 0))
        model = CleanFPNetPBv2().to(device)
        ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        decay_p = [p for n, p in model.named_parameters() if p.ndim >= 2]
        nodecay_p = [p for n, p in model.named_parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay_p, "weight_decay": 0.01}, {"params": nodecay_p, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98), fused=(device.type == "cuda"))
        max_steps = 5 if a.sanity else int(a.max_steps)
        warmup = min(1500, max(2, max_steps // 20))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: (st + 1) / warmup if st < warmup else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, max_steps - warmup))))
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
        zeros_lbl = torch.zeros(bs_now, dtype=torch.long, device=device)

        print(f"[CleanFPNet-PB-v2 Fold {fold}] legal_mols={len(legal_mols):,} legal_specs={len(ds.legal_sids):,} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
        it = iter(dl)
        best_sc = -1.0; best_meta: dict[str, Any] = {}
        ckpt_best = a.out_dir / f"clean_fpnet_pb_v2_fold{fold}_best_fp16.pt"
        ckpt_last = a.out_dir / f"clean_fpnet_pb_v2_fold{fold}_last_fp16.pt"
        t_blk = time.time(); rk63_a = rk40_a = bce_a = el_a = acc1_a = 0.0; n_log = 0
        model.train()

        for step in range(1, max_steps + 1):
            b = next(it)
            mz = b["mz"].to(device, non_blocking=True)
            it_sq = b["it_sqrt"].to(device, non_blocking=True)
            msk = b["mask"].to(device, non_blocking=True)
            pmz = b["prec_mz"].to(device, non_blocking=True)
            nm = b["nmass"].to(device, non_blocking=True)
            aid = b["adduct_id"].to(device, non_blocking=True)
            mid = b["mode_id"].to(device, non_blocking=True)
            nmg = b["n_merged"].to(device, non_blocking=True)
            cs_t = b["cands"].to(device, non_blocking=True)

            # Physics peak jitter + 4% peak dropout
            mz = (mz + torch.empty_like(mz).uniform_(-0.001, 0.001) * msk).clamp(min=0.0)
            it_sq = (it_sq * torch.empty_like(it_sq).uniform_(0.92, 1.08)).clamp(0.0, 1.0) * msk
            drop_m = (torch.rand_like(it_sq) < 0.04) & (msk.sum(dim=1, keepdim=True) >= 10)
            msk = msk & (~drop_m)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_fp, z_el = model(mz, it_sq, msk, pmz, nm, aid, mid, nmg)
                cand_fp = dr1.unpack_bits_little_gpu(fp6311_gpu[cs_t], N_BITS_6311, out_dtype=(amp_dtype if device.type == "cuda" else torch.float32))
                true_fp = cand_fp[:, 0, :]
                sc_63 = torch.bmm(cand_fp, z_fp.to(cand_fp.dtype).unsqueeze(-1)).squeeze(-1).float()
                sc_40 = torch.bmm(cand_fp[:, :, :4096], z_fp[:, :4096].to(cand_fp.dtype).unsqueeze(-1)).squeeze(-1).float()
                l_rk63 = F.cross_entropy(sc_63, zeros_lbl)
                l_rk40 = F.cross_entropy(sc_40, zeros_lbl)
                l_bce = F.binary_cross_entropy_with_logits(z_fp.float(), true_fp.float())
                l_el = F.smooth_l1_loss(z_el.float(), elem10_gpu[cs_t[:, 0]])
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
                    if v.is_floating_point() and not k.endswith(".inv"):
                        ema_sd[k].mul_(eff_d).add_(v.detach().float(), alpha=1.0 - eff_d)
                    else:
                        ema_sd[k].copy_(v)

            rk63_a += float(l_rk63.detach()); rk40_a += float(l_rk40.detach()); bce_a += float(l_bce.detach()); el_a += float(l_el.detach())
            acc1_a += float((sc_63.detach().argmax(dim=1) == 0).float().mean()); n_log += 1

            if a.sanity or step in (200, 1000) or (step % 2000 == 0):
                dt = time.time() - t_blk; sps = n_log / max(dt, 1e-3); eta_m = (max_steps - step) / max(sps, 1e-3) / 60.0
                print(f"[f={fold} step {step:5d}/{max_steps}] lr={sched.get_last_lr()[0]:.2e} rk63={rk63_a/n_log:.3f} rk40={rk40_a/n_log:.3f} bce={bce_a/n_log:.4f} el={el_a/n_log:.4f} acc1={acc1_a/n_log:.4f} ({sps:.2f} st/s, ETA {eta_m:.1f}m)", flush=True)
                rk63_a = rk40_a = bce_a = el_a = acc1_a = 0.0; n_log = 0; t_blk = time.time()

            if (not a.sanity) and ((step % a.eval_every == 0) or (step == max_steps)):
                t_ev = time.time()
                live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: v.to(live_sd[k].dtype) for k, v in ema_sd.items()}, strict=True)
                ev_h = eval_heldout_fpnet(model, va_hold, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 128, device, amp_dtype)
                ev_np = eval_heldout_fpnet(model, va_np, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 128, device, amp_dtype)
                ev_hi = eval_heldout_fpnet(model, va_hi, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 128, device, amp_dtype)
                ev_ng = eval_heldout_fpnet(model, va_neg, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 128, device, amp_dtype, require_neg=True)
                model.load_state_dict(live_sd, strict=True); model.train()
                sel = 0.40 * ev_h["mrr6311"] + 0.30 * ev_np["mrr6311"] + 0.15 * ev_hi["mrr6311"] + 0.15 * ev_ng["mrr6311"]
                meta_now = {"fold": fold, "step": step, "select": round(sel, 5), "hold": ev_h, "np": ev_np, "hi500": ev_hi, "neg": ev_ng, "audit": audit}
                mark = ""
                if sel > best_sc:
                    best_sc = sel; best_meta = meta_now; save_fpnet_fp16(model, ema_sd, ckpt_best, meta_now); mark = " *BEST*"
                if step == max_steps:
                    save_fpnet_fp16(model, ema_sd, ckpt_last, meta_now)
                print(f"  [EVAL f={fold} step={step}] ({time.time()-t_ev:.1f}s) SEL={sel:.4f} | HOLD 63={ev_h['mrr6311']:.4f}/40={ev_h['mrr4096']:.4f} | NP 63={ev_np['mrr6311']:.4f} | HI500={ev_hi['mrr6311']:.4f} | NEG={ev_ng['mrr6311']:.4f}{mark}", flush=True)

        if a.sanity:
            ev_s = eval_heldout_fpnet(model, va_hold[:8], mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, 128, device, amp_dtype)
            model.eval()
            with torch.no_grad():
                z32, _ = model(mz, it_sq, msk, pmz, nm, aid, mid, nmg)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                    zbf, _ = model(mz, it_sq, msk, pmz, nm, aid, mid, nmg)
            d_bf = float((z32.float() - zbf.float()).abs().max())
            assert d_bf < 0.08, f"FAIL-CLOSED fp32 vs bf16 divergence: {d_bf}"
            tmp_p = Path("/tmp/_clean_fpnet_pb_v2_sanity.pt")
            save_fpnet_fp16(model, ema_sd, tmp_p, {"sanity": True})
            tmp_p.unlink(missing_ok=True)
            print(f"[SANITY PASS] 5 steps + eval ({ev_s}) + bf16_diff={d_bf:.4f} + save_fp16 verified in {time.time()-t_f:.1f}s!", flush=True)
            return 0
        print(f"[Fold {fold} DONE] elapsed={(time.time()-t_f)/60:.1f}m best={json.dumps({k: v for k, v in best_meta.items() if k != 'audit'})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
