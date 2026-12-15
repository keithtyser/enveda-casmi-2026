#!/usr/bin/env python3
"""Self-contained clean-room 5-fold inference module for ALL 3 Pure-Bayes 6,311-bit families:
  1. `CleanPeakFP-PB-v1` (merged pos+neg 6L Fourier SDPA Peak-Transformer)
  2. `CleanFPNet-PB-v2`  (single-adduct/multi-CE 10L Pre-RMSNorm + QK-Norm + SwiGLU Transformer)
  3. `CleanDreaMS-v1`    (fine-tuned official Zenodo #745604 SSL DreaMS backbone + ControlNet)

Zero dependency on training scripts, zero fp_bits.npy, zero BMDMS-NP, zero NIST, zero synthetic spectra.
Canonical target space (`6,311` bits, stereochem stripped):
  - `[0:4096]`    : `MorganGenerator(radius=2, fpSize=4096)` (Stage-3 `pb4096_z` drop-in!)
  - `[4096:6144]` : `MorganGenerator(radius=3, fpSize=2048)`
  - `[6144:6311]` : `MACCSkeys` (167 bits)

Supports BOTH `ver30_clean_infer.py`'s `raw_specs` (`precursor_mz`/`prec`, `mode in {-1, +1}`,
`adduct`/`ionization_mode`) AND `clean_pack_v4` / `oof_bench` raw dicts (`prec_mz`, `mode in {0, 1}`,
`adduct_id`). Always prefers `ver30_common.encode_adduct_str(adduct, ionization_mode)` whenever the
adduct string is present to prevent any foreign adduct_id table mismatch.
"""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

N_BITS_4096 = 4096
N_BITS_6311 = 6311
N_ELEM10 = 10
DIMER_ADDUCT_IDS = frozenset({8, 9, 17, 21})

# Official DreaMS constants (#745604)
DREAMS_N_LAYERS = 7
DREAMS_N_HEADS = 8
DREAMS_D_PEAK = 44
DREAMS_D_FOURIER = 980
DREAMS_D_MODEL = DREAMS_D_PEAK + DREAMS_D_FOURIER  # 1024
DREAMS_FF_FOURIER_D = 512
DREAMS_FF_FOURIER_DEPTH = 5
DREAMS_MAX_MZ_SCALE = 1000.0
DREAMS_FOURIER_X_MIN = 1e-4
DREAMS_FOURIER_X_MAX = 1000.0
DREAMS_PRECURSOR_INTENSITY = 1.1


def normalize_pb_raw_specs(raw_specs: Sequence[Mapping[str, Any]], vc_mod) -> list[dict[str, Any]]:
    """Canonicalize raw spectrum dicts into `{mz, it, prec_mz, adduct_id, mode}` (mode: 0=NEG, 1=POS)."""
    if not raw_specs:
        return []
    specs: list[dict[str, Any]] = []
    for s in raw_specs:
        ad_s = str(s.get("adduct", "") or "")
        md_s = str(s.get("ionization_mode", "") or "")
        # Prefer ver30_common.encode_adduct_str whenever adduct string is present!
        if ad_s:
            aid = int(vc_mod.encode_adduct_str(ad_s, md_s))
        elif "adduct_id" in s and s["adduct_id"] is not None:
            aid = int(s["adduct_id"])
        else:
            aid = int(vc_mod.encode_adduct_str("", md_s))

        if "mode" in s and s["mode"] is not None:
            mi = int(s["mode"])
            if mi in (0, 1):
                md = mi
            elif mi < 0:
                md = int(vc_mod.MODE_NEG)
            else:
                md = int(vc_mod.MODE_POS)
        else:
            md = int(vc_mod.MODE_NEG) if (md_s.strip().lower().startswith("neg") or ad_s.strip().endswith("-")) else int(vc_mod.MODE_POS)

        pmz_raw = s.get("prec_mz", s.get("precursor_mz", s.get("prec", 0.0)))
        pmz = float(pmz_raw) if pmz_raw is not None else 0.0
        mz_raw = s.get("mz", s.get("ms2_mzs", ()))
        it_raw = s.get("it", s.get("ms2_normalized_intensities", ()))
        mz = np.asarray(mz_raw, dtype=np.float32)
        it = np.asarray(it_raw, dtype=np.float32)
        if mz.size > 0 and it.size > 0 and math.isfinite(pmz) and pmz > 10.0:
            specs.append({"mz": mz, "it": it, "prec_mz": pmz, "adduct_id": aid, "mode": md})
    return specs


# ==============================================================================
# 1. CleanPeakFP-PB-v1 (Merged Dual-Polarity 6L Fourier SDPA Peak-Transformer)
# ==============================================================================
class _FourierMass(nn.Module):
    def __init__(self, n_freq: int, p_min: float, p_max: float):
        super().__init__()
        freqs = (2.0 * math.pi) / torch.logspace(math.log10(p_min), math.log10(p_max), n_freq, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            ang = x.float().unsqueeze(-1) * self.freqs.float()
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
        x = torch.cat([cls_tok, pk_tok], dim=1)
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


def _merge_polarity_peaks(specs: Sequence[tuple[np.ndarray, np.ndarray, float, int]], k_limit: int, vc_mod):
    if not specs:
        e = np.empty(0, dtype=np.float32)
        return e, e, e, e, 0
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
        ma, ia = ma[ok], ia[ok]
        mx = float(ia.max())
        if mx <= 0.0:
            continue
        wn = ia * (1.0 / mx)
        keep = wn >= 0.001
        if not keep.any():
            continue
        ma, wn = ma[keep], wn[keep]
        nm = float(vc_mod.implied_neutral_mass(prec_mz, int(aid)))
        ad_dm = float(prec_mz - nm)
        m_parts.append(ma)
        nl_parts.append((prec_mz - ma).astype(np.float32))
        ad_parts.append(np.full(ma.size, ad_dm, dtype=np.float32))
        w_parts.append(wn)
        n_sp += 1
    if not m_parts:
        e = np.empty(0, dtype=np.float32)
        return e, e, e, e, 0
    rm = np.concatenate(m_parts)
    rnl = np.concatenate(nl_parts)
    rad = np.concatenate(ad_parts)
    rw = np.concatenate(w_parts)
    ord_m = np.argsort(rm, kind="mergesort")
    rm, rnl, rad, rw = rm[ord_m], rnl[ord_m], rad[ord_m], rw[ord_m]
    if n_sp > 1 and rm.size > 1:
        splits = np.flatnonzero(np.diff(rm) > 0.01) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [rm.size]))
        mm = np.empty(starts.size, dtype=np.float32)
        mnl = np.empty(starts.size, dtype=np.float32)
        mad = np.empty(starts.size, dtype=np.float32)
        mw = np.empty(starts.size, dtype=np.float32)
        for ci, (a, b) in enumerate(zip(starts, ends)):
            if b - a == 1:
                mm[ci], mnl[ci], mad[ci], mw[ci] = rm[a], rnl[a], rad[a], rw[a]
            else:
                best = a + int(np.argmax(rw[a:b]))
                mm[ci], mnl[ci], mad[ci], mw[ci] = rm[best], rnl[best], rad[best], rw[best]
        rm, rnl, rad, rw = mm, mnl, mad, mw
    if rm.size > k_limit:
        top = np.argpartition(-rw, k_limit)[:k_limit]
        rm, rnl, rad, rw = rm[top], rnl[top], rad[top], rw[top]
    ord_f = np.argsort(rm, kind="mergesort")
    return rm[ord_f], rnl[ord_f], rad[ord_f], np.sqrt(np.clip(rw[ord_f], 0.0, 1.0)), n_sp


def featurize_mol_peaks_pb(raw_specs: Sequence[Mapping[str, Any]], vc_mod, max_peaks: int = 127) -> dict[str, np.ndarray] | None:
    specs = normalize_pb_raw_specs(raw_specs, vc_mod)
    if not specs:
        return None
    non_dimer = [s for s in specs if int(s["adduct_id"]) not in DIMER_ADDUCT_IDS]
    use = non_dimer if non_dimer else specs
    pos_in = [(s["mz"], s["it"], float(s["prec_mz"]), int(s["adduct_id"])) for s in use if int(s["mode"]) == 1][:8]
    neg_in = [(s["mz"], s["it"], float(s["prec_mz"]), int(s["adduct_id"])) for s in use if int(s["mode"]) == 0][:8]
    if pos_in and neg_in:
        k_pos = max_peaks // 2
        k_neg = max_peaks - k_pos
    else:
        k_pos = max_peaks
        k_neg = max_peaks
    pmz, pnl, pad, psq, n_sp_p = _merge_polarity_peaks(pos_in, k_pos, vc_mod)
    nmz, nnl, nad, nsq, n_sp_n = _merge_polarity_peaks(neg_in, k_neg, vc_mod)
    n_p, n_n = pmz.size, nmz.size
    if n_p + n_n == 0:
        return None
    nms = [float(vc_mod.implied_neutral_mass(float(s["prec_mz"]), int(s["adduct_id"]))) for s in use if float(s["prec_mz"]) > 10.0]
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
        math.log1p(max(med_nm, 0.0)) / 10.0, has_p, has_n, has_p * has_n,
        math.log1p(float(n_sp_p)) / 3.0, math.log1p(float(n_sp_n)) / 3.0,
        math.log1p(float(n_p)) / 5.0, math.log1p(float(n_n)) / 5.0, frac_prec,
    ], dtype=np.float32)
    return {"t_mz": t_mz, "t_nl": t_nl, "t_ad": t_ad, "t_sq": t_sq, "t_ng": t_ng, "t_vl": t_vl, "nm": np.float32(med_nm), "meta_sc": meta_sc}


def load_pkpb_v1_models(ckpt_dir: Path, device: torch.device, tag: str = "best", fold_only: int | None = None) -> tuple[list[CleanPeakFPPBNet], list[int]]:
    pattern = f"clean_peakfp_pb_v1_fold{fold_only}_{tag}_fp16.pt" if fold_only is not None else f"clean_peakfp_pb_v1_fold[0-4]_{tag}_fp16.pt"
    ckpts = sorted(Path(ckpt_dir).glob(pattern))
    models, folds = [], []
    for p in ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = CleanPeakFPPBNet(**ck["cfg"]).to(device)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}, strict=True)
        m.eval()
        models.append(m)
        folds.append(int((ck.get("meta") or {}).get("fold", len(folds))))
    return models, folds


@torch.no_grad()
def predict_pkpb_v1_batch(
    models: Sequence[CleanPeakFPPBNet],
    raw_specs_by_mid: Mapping[str, Sequence[Mapping[str, Any]]],
    mids: Sequence[str],
    vc_mod,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    if not models or not mids:
        return {}
    max_peaks = int(models[0].cfg.get("max_peaks", 127))
    feats, valid_mids = [], []
    for m in mids:
        f = featurize_mol_peaks_pb(raw_specs_by_mid.get(m, ()), vc_mod, max_peaks=max_peaks)
        if f is not None:
            feats.append(f)
            valid_mids.append(m)
    if not feats:
        return {}
    n = len(feats)
    z_sum = np.zeros((n, N_BITS_6311), dtype=np.float64)
    for i0 in range(0, n, batch_size):
        ch = feats[i0 : i0 + batch_size]
        t_mz = torch.from_numpy(np.stack([x["t_mz"] for x in ch])).to(device)
        t_nl = torch.from_numpy(np.stack([x["t_nl"] for x in ch])).to(device)
        t_ad = torch.from_numpy(np.stack([x["t_ad"] for x in ch])).to(device)
        t_sq = torch.from_numpy(np.stack([x["t_sq"] for x in ch])).to(device)
        t_ng = torch.from_numpy(np.stack([x["t_ng"] for x in ch])).to(device)
        t_vl = torch.from_numpy(np.stack([x["t_vl"] for x in ch])).to(device)
        nm = torch.from_numpy(np.array([x["nm"] for x in ch], dtype=np.float32)).to(device)
        meta_sc = torch.from_numpy(np.stack([x["meta_sc"] for x in ch])).to(device)
        for mod in models:
            zf, _ = mod(t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, nm, meta_sc)
            z_sum[i0 : i0 + len(ch)] += zf.float().cpu().numpy()
    z_avg = (z_sum / float(len(models))).astype(np.float32)
    return {m: z_avg[i] for i, m in enumerate(valid_mids)}


# ==============================================================================
# 2. CleanFPNet-PB-v2 (10L Pre-RMSNorm + QK-Norm + SwiGLU Single-Adduct/Multi-CE)
# ==============================================================================
class _FPNetRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class _FPNetSwiGLU(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.10):
        super().__init__()
        self.w12 = nn.Linear(d_in, d_hidden * 2)
        self.w3 = nn.Linear(d_hidden, d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class _SinEmbV6(nn.Module):
    def __init__(self, dim: int, lo: float = -2.3, hi: float = 3.3):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, n) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            a = x.float().unsqueeze(-1) * self.inv.float()
            return torch.cat([torch.sin(a), torch.cos(a)], dim=-1).to(x.dtype)


class _SwiGLUQKBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, ff_hidden: int = 1408, dropout: float = 0.10):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n1 = _FPNetRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = _FPNetRMSNorm(self.head_dim)
        self.k_norm = _FPNetRMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = _FPNetRMSNorm(d_model)
        self.ff = _FPNetSwiGLU(d_model, ff_hidden, d_model, dropout=dropout)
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
        self.mz_emb = _SinEmbV6(d_model, lo=-2.3, hi=3.3)
        self.nl_emb = _SinEmbV6(d_model, lo=-2.3, hi=3.3)
        self.int_emb = nn.Linear(3, d_model)
        self.pk_proj = nn.Linear(3 * d_model, d_model)
        self.prec_emb = _SinEmbV6(d_model, lo=-2.3, hi=3.3)
        self.nm_emb = _SinEmbV6(d_model // 2, lo=-2.3, hi=3.3)
        self.adduct_emb = nn.Embedding(n_adducts, d_model)
        self.mode_emb = nn.Embedding(2, d_model)
        self.meta_proj = nn.Linear(d_model + d_model // 2 + 4, d_model)
        self.blocks = nn.ModuleList([_SwiGLUQKBlock(d_model, n_heads, ff_hidden, dropout) for _ in range(n_layers)])
        self.norm = _FPNetRMSNorm(d_model)
        self.attn_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        h_dim = 3 * d_model
        self.fp_head = nn.Sequential(
            nn.Linear(h_dim, 2048),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2048, n_bits),
        )
        self.elem_head = nn.Sequential(nn.Linear(h_dim, 256), nn.SiLU(), nn.Linear(256, n_elem))

    def forward(
        self,
        mz: torch.Tensor, it_sqrt: torch.Tensor, mask: torch.Tensor,
        prec_mz: torch.Tensor, nmass: torch.Tensor, adduct_id: torch.Tensor,
        mode_id: torch.Tensor, n_merged: torch.Tensor,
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
    vc_mod,
    max_peaks: int = 128,
) -> dict[str, Any]:
    n_slots = len(spectra)
    pmz = float(spectra[0][2])
    nmass = float(vc_mod.implied_neutral_mass(pmz, int(adduct_id)))
    m_parts, w_parts = [], []
    for mz_i, it_i, _ in spectra:
        ma = np.asarray(mz_i, dtype=np.float32)
        ia = np.asarray(it_i, dtype=np.float32)
        ok = (ma > 0.0) & (ma <= pmz + 2.5) & (ia > 0.0)
        if not ok.any():
            continue
        ma, ia = ma[ok], ia[ok]
        mx = float(ia.max())
        if mx <= 0.0:
            continue
        wn = ia * (1.0 / mx)
        keep = wn >= 0.001
        if keep.any():
            m_parts.append(ma[keep])
            w_parts.append(wn[keep])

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


def load_fpnet_pb2_models(ckpt_dir: Path, device: torch.device, tag: str = "best", fold_only: int | None = None) -> tuple[list[CleanFPNetPBv2], list[int]]:
    pattern = f"clean_fpnet_pb_v2_fold{fold_only}_{tag}_fp16.pt" if fold_only is not None else f"clean_fpnet_pb_v2_fold[0-4]_{tag}_fp16.pt"
    ckpts = sorted(Path(ckpt_dir).glob(pattern))
    models, folds = [], []
    for p in ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = CleanFPNetPBv2(**ck["cfg"]).to(device)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}, strict=True)
        m.eval()
        models.append(m)
        folds.append(int((ck.get("meta") or {}).get("fold", len(folds))))
    return models, folds


@torch.no_grad()
def predict_fpnet_pb2_batch(
    models: Sequence[CleanFPNetPBv2],
    raw_specs_by_mid: Mapping[str, Sequence[Mapping[str, Any]]],
    mids: Sequence[str],
    vc_mod,
    device: torch.device,
    multi_adduct: bool = True,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    if not models or not mids:
        return {}
    max_peaks = int(models[0].cfg.get("max_peaks", 128))
    feats, feat_mids = [], []
    for m in mids:
        specs = normalize_pb_raw_specs(raw_specs_by_mid.get(m, ()), vc_mod)
        if not specs:
            continue
        non_dim = [s for s in specs if int(s["adduct_id"]) not in DIMER_ADDUCT_IDS]
        use = non_dim if non_dim else specs
        by_ad: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, float]]] = {}
        for s in use:
            by_ad.setdefault((int(s["adduct_id"]), int(s["mode"])), []).append((s["mz"], s["it"], float(s["prec_mz"])))
        keys = list(by_ad.keys()) if multi_adduct else list(by_ad.keys())[:1]
        for ad_id, md_id in keys:
            feats.append(featurize_fpnet_adduct_spectra(by_ad[(ad_id, md_id)][:4], ad_id, md_id, vc_mod, max_peaks=max_peaks))
            feat_mids.append(m)
    if not feats:
        return {}
    n = len(feats)
    z_sum = np.zeros((n, N_BITS_6311), dtype=np.float64)
    for i0 in range(0, n, batch_size):
        ch = feats[i0 : i0 + batch_size]
        mz = torch.from_numpy(np.stack([x["mz"] for x in ch])).to(device)
        it_sq = torch.from_numpy(np.stack([x["it_sqrt"] for x in ch])).to(device)
        mk = torch.from_numpy(np.stack([x["mask"] for x in ch])).to(device)
        pmz = torch.from_numpy(np.array([x["prec_mz"] for x in ch], dtype=np.float32)).to(device)
        nm = torch.from_numpy(np.array([x["nmass"] for x in ch], dtype=np.float32)).to(device)
        aid = torch.from_numpy(np.array([x["adduct_id"] for x in ch], dtype=np.int64)).to(device)
        mid_t = torch.from_numpy(np.array([x["mode_id"] for x in ch], dtype=np.int64)).to(device)
        nmrg = torch.from_numpy(np.array([x["n_merged"] for x in ch], dtype=np.float32)).to(device)
        for mod in models:
            zf, _ = mod(mz, it_sq, mk, pmz, nm, aid, mid_t, nmrg)
            z_sum[i0 : i0 + len(ch)] += zf.float().cpu().numpy()
    z_avg = (z_sum / float(len(models))).astype(np.float32)
    accum: dict[str, list[np.ndarray]] = {}
    for j, m in enumerate(feat_mids):
        accum.setdefault(m, []).append(z_avg[j])
    return {m: np.mean(vs, axis=0).astype(np.float32) for m, vs in accum.items()}


# ==============================================================================
# 3. CleanDreaMS-v1 (Official #745604 SSL DreaMS + ControlNet Metadata Residual)
# ==============================================================================
class _DenseFeedForward(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, depth: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(depth):
            d1 = in_dim if i == 0 else hidden_dim
            d2 = out_dim if i == depth - 1 else hidden_dim
            layers.append(nn.Linear(d1, d2, bias=bias))
            if i != depth - 1:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class _DreaMSFourierFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        b = [1.0 / (DREAMS_FOURIER_X_MIN * i) for i in range(2, math.ceil(1.0 / DREAMS_FOURIER_X_MIN), 2)] + [
            1.0 / i for i in range(2, math.ceil(DREAMS_FOURIER_X_MAX))
        ]
        self.b = nn.Parameter(torch.tensor(b, dtype=torch.float32).unsqueeze(0), requires_grad=False)

    @property
    def num_features(self) -> int:
        return 2 * int(self.b.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            ang = (2.0 * math.pi) * (xf @ self.b.float())
            return torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).to(x.dtype)


class _DreaMSMultiheadAttention(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.d_model = DREAMS_D_MODEL
        self.n_heads = DREAMS_N_HEADS
        self.dropout = dropout
        self.head_dim = self.d_model // self.n_heads
        self.scale = self.head_dim ** -0.5
        self.weights = nn.Parameter(torch.empty(4 * self.d_model, self.d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, att_bias: torch.Tensor | None) -> torch.Tensor:
        bs, n, _ = x.shape
        qkv = F.linear(x, self.weights[: 3 * self.d_model], bias=None)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        if att_bias is not None:
            att = att + att_bias.float()
        if mask is not None:
            att = att.masked_fill(mask.unsqueeze(1).unsqueeze(-1), -1e9)
        att = F.softmax(att, dim=-1).to(v.dtype)
        att = F.dropout(att, p=self.dropout, training=self.training)
        out = torch.matmul(att, v).transpose(1, 2).reshape(bs, n, self.d_model)
        return F.linear(out, self.weights[3 * self.d_model :], bias=None)


class _DreaMSTransformerFF(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        ff_dim = 4 * DREAMS_D_MODEL
        self.in_proj = nn.Linear(DREAMS_D_MODEL, ff_dim, bias=False)
        self.out_proj = nn.Linear(ff_dim, DREAMS_D_MODEL, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.in_proj(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.out_proj(x)


class _DreaMSTransformerEncoder(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = dropout
        self.atts = nn.ModuleList([_DreaMSMultiheadAttention(dropout) for _ in range(DREAMS_N_LAYERS)])
        self.ffs = nn.ModuleList([_DreaMSTransformerFF(dropout) for _ in range(DREAMS_N_LAYERS)])
        self.scales = nn.ModuleList([nn.LayerNorm(DREAMS_D_MODEL) for _ in range(2 * DREAMS_N_LAYERS + 1)])

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None, att_bias: torch.Tensor | None = None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        for i in range(DREAMS_N_LAYERS):
            residual = x
            x = self.scales[2 * i](x)
            x = self.atts[i](x, src_mask, att_bias)
            x = residual + F.dropout(x, p=self.dropout, training=self.training)
            residual = x
            x = self.scales[2 * i + 1](x)
            x = self.ffs[i](x)
            x = residual + F.dropout(x, p=self.dropout, training=self.training)
        return self.scales[-1](x)


class _DreaMSBackboneFast(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.ff_peak = _DenseFeedForward(2, DREAMS_D_PEAK, DREAMS_D_PEAK, depth=1, dropout=dropout, bias=True)
        self.fourier_enc = _DreaMSFourierFeatures()
        self.ff_fourier = _DenseFeedForward(
            self.fourier_enc.num_features,
            DREAMS_D_FOURIER,
            DREAMS_FF_FOURIER_D,
            depth=DREAMS_FF_FOURIER_DEPTH,
            dropout=dropout,
            bias=True,
        )
        self.transformer_encoder = _DreaMSTransformerEncoder(dropout=dropout)

    def forward(self, spec: torch.Tensor, meta_delta: torch.Tensor | None = None) -> torch.Tensor:
        padding_mask = spec[:, :, 0] == 0
        norm = spec.new_tensor([DREAMS_MAX_MZ_SCALE, 1.0])
        peak_embs = self.ff_peak(spec / norm)
        fourier_features = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = torch.cat([peak_embs, fourier_features], dim=-1)
        if meta_delta is not None:
            x = x.clone()
            x[:, 0, :] = x[:, 0, :] + meta_delta.to(x.dtype)
        f_sum = fourier_features.float().sum(dim=-1)
        att_bias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)
        return self.transformer_encoder(x, padding_mask, att_bias)


class CleanDreaMSNet(nn.Module):
    def __init__(self, n_bits: int = N_BITS_6311, n_adducts: int = 24, n_elem: int = N_ELEM10, dropout: float = 0.10):
        super().__init__()
        self.n_bits = n_bits
        self.cfg = {"n_bits": n_bits, "n_adducts": n_adducts, "n_elem": n_elem, "dropout": dropout}
        self.backbone = _DreaMSBackboneFast(dropout=dropout)
        self.head = nn.Linear(DREAMS_D_MODEL, DREAMS_D_MODEL, bias=True)
        self.adduct_emb = nn.Embedding(n_adducts, 128)
        self.mode_emb = nn.Embedding(2, 64)
        self.meta_mlp = nn.Sequential(
            nn.Linear(128 + 64 + 8, 256),
            nn.SiLU(),
            nn.Linear(256, DREAMS_D_MODEL),
        )
        self.attn_pool = nn.Sequential(
            nn.Linear(DREAMS_D_MODEL, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        h_dim = 4 * DREAMS_D_MODEL
        self.out_norm = nn.LayerNorm(h_dim)
        self.fp_head = nn.Sequential(
            nn.Linear(h_dim, 2048),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2048, n_bits),
        )
        self.elem_head = nn.Sequential(
            nn.Linear(h_dim, 256),
            nn.SiLU(),
            nn.Linear(256, n_elem),
        )

    def forward(
        self,
        spec: torch.Tensor, nmass: torch.Tensor, adduct_id: torch.Tensor,
        mode_id: torch.Tensor, ce_feats: torch.Tensor, n_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prec_mz = spec[:, 0, 0]
        ad_e = self.adduct_emb(adduct_id.clamp(0, self.adduct_emb.num_embeddings - 1))
        md_e = self.mode_emb(mode_id.clamp(0, 1))
        scalars = torch.cat([
            ce_feats,
            torch.log1p(prec_mz.clamp(min=0.0)).unsqueeze(-1) / 10.0,
            torch.log1p(nmass.clamp(min=0.0)).unsqueeze(-1) / 10.0,
            (mode_id.float() * 2.0 - 1.0).unsqueeze(-1),
            (n_merged.float().clamp(max=8.0) / 4.0).unsqueeze(-1),
        ], dim=-1)
        meta_delta = self.meta_mlp(torch.cat([ad_e, md_e, scalars], dim=-1))
        x = self.backbone(spec, meta_delta=meta_delta)
        h0 = x[:, 0, :]
        h_emb = self.head(h0)
        frags = x[:, 1:, :]
        valid_f = spec[:, 1:, 0] > 0.0
        vf_f = valid_f.float().unsqueeze(-1)
        h_mean = (frags * vf_f).sum(dim=1) / vf_f.sum(dim=1).clamp(min=1.0)
        logits_a = self.attn_pool(frags).squeeze(-1).float().masked_fill(~valid_f, -1e4)
        has_any = valid_f.any(dim=1, keepdim=True)
        logits_a = torch.where(has_any, logits_a, torch.zeros_like(logits_a))
        w_a = torch.softmax(logits_a, dim=-1).to(frags.dtype).unsqueeze(-1)
        h_attn = torch.where(has_any, (frags * w_a).sum(dim=1), h0)
        h = self.out_norm(torch.cat([h0, h_emb, h_attn, h_mean], dim=-1))
        return self.fp_head(h), self.elem_head(h)


def _select_dreams_peaks_np(mz_in: np.ndarray, it_in: np.ndarray, prec_mz: float, max_peaks: int = 100) -> tuple[np.ndarray, np.ndarray]:
    if mz_in.size == 0 or it_in.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mask = (mz_in > 0.0) & (mz_in <= prec_mz + 2.0) & (it_in > 0.0)
    if not mask.any():
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mz = mz_in[mask].astype(np.float32, copy=False)
    it = it_in[mask].astype(np.float32, copy=False)
    mx = float(it.max())
    if mx <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    it = it * (1.0 / mx)
    k_ok = it >= 0.001
    if not k_ok.any():
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mz, it = mz[k_ok], it[k_ok]
    if mz.size > max_peaks:
        top = np.argpartition(-it, max_peaks)[:max_peaks]
        mz, it = mz[top], it[top]
    ord_m = np.argsort(mz, kind="mergesort")
    return mz[ord_m], it[ord_m]


def featurize_dreams_adduct_spectra(
    spectra: Sequence[tuple[np.ndarray, np.ndarray, float]],
    adduct_id: int,
    mode_id: int,
    vc_mod,
    max_peaks: int = 100,
) -> dict[str, Any]:
    n_slots = len(spectra)
    pmz = float(spectra[0][2])
    nmass = float(vc_mod.implied_neutral_mass(pmz, int(adduct_id)))
    out = np.zeros((max_peaks + 1, 2), dtype=np.float32)
    out[0, 0] = pmz
    out[0, 1] = DREAMS_PRECURSOR_INTENSITY

    if n_slots == 1:
        mz0, it0, _ = spectra[0]
        sel_m, sel_w = _select_dreams_peaks_np(np.asarray(mz0, dtype=np.float32), np.asarray(it0, dtype=np.float32), pmz, max_peaks=max_peaks)
    else:
        m_parts, w_parts = [], []
        for mz_i, it_i, _ in spectra:
            ma = np.asarray(mz_i, dtype=np.float32)
            ia = np.asarray(it_i, dtype=np.float32)
            if ma.size == 0 or ia.size == 0:
                continue
            mx = float(ia.max())
            if mx <= 0.0:
                continue
            m_parts.append(ma)
            w_parts.append(ia * (1.0 / mx))
        if m_parts:
            raw_m = np.concatenate(m_parts)
            raw_w = np.concatenate(w_parts)
            ord_m = np.argsort(raw_m, kind="mergesort")
            rm, rw = raw_m[ord_m], raw_w[ord_m]
            if rm.size > 1:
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
                sel_m, sel_w = _select_dreams_peaks_np(mm, mw, pmz, max_peaks=max_peaks)
            else:
                sel_m, sel_w = _select_dreams_peaks_np(rm, rw, pmz, max_peaks=max_peaks)
        else:
            sel_m, sel_w = np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    n_sel = sel_m.size
    if n_sel > 0:
        out[1 : 1 + n_sel, 0] = sel_m
        out[1 : 1 + n_sel, 1] = sel_w
    return {
        "spec": out,
        "nmass": np.float32(nmass),
        "adduct_id": np.int64(adduct_id),
        "mode_id": np.int64(mode_id),
        "ce_feats": np.zeros(4, dtype=np.float32),
        "n_merged": np.float32(min(8, n_slots)),
    }


def load_dreams_v1_models(ckpt_dir: Path, device: torch.device, tag: str = "best", fold_only: int | None = None) -> tuple[list[CleanDreaMSNet], list[int], int]:
    pattern = f"clean_dreams_v1_fold{fold_only}_{tag}_fp16.pt" if fold_only is not None else f"clean_dreams_v1_fold[0-4]_{tag}_fp16.pt"
    ckpts = sorted(Path(ckpt_dir).glob(pattern))
    models, folds = [], []
    max_peaks = 100
    for p in ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg") or {"n_bits": int(ck.get("n_bits", N_BITS_6311))}
        max_peaks = int(ck.get("max_peaks", cfg.get("max_peaks", 100)))
        m = CleanDreaMSNet(**cfg).to(device)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}, strict=True)
        m.eval()
        models.append(m)
        folds.append(int((ck.get("meta") or {}).get("fold", len(folds))))
    return models, folds, max_peaks


@torch.no_grad()
def predict_dreams_v1_batch(
    models: Sequence[CleanDreaMSNet],
    raw_specs_by_mid: Mapping[str, Sequence[Mapping[str, Any]]],
    mids: Sequence[str],
    vc_mod,
    device: torch.device,
    max_peaks: int = 100,
    multi_adduct: bool = True,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    if not models or not mids:
        return {}
    feats, feat_mids = [], []
    for m in mids:
        specs = normalize_pb_raw_specs(raw_specs_by_mid.get(m, ()), vc_mod)
        if not specs:
            continue
        non_dim = [s for s in specs if int(s["adduct_id"]) not in DIMER_ADDUCT_IDS]
        use = non_dim if non_dim else specs
        by_ad: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, float]]] = {}
        for s in use:
            by_ad.setdefault((int(s["adduct_id"]), int(s["mode"])), []).append((s["mz"], s["it"], float(s["prec_mz"])))
        keys = list(by_ad.keys()) if multi_adduct else list(by_ad.keys())[:1]
        for ad_id, md_id in keys:
            feats.append(featurize_dreams_adduct_spectra(by_ad[(ad_id, md_id)][:4], ad_id, md_id, vc_mod, max_peaks=max_peaks))
            feat_mids.append(m)
    if not feats:
        return {}
    n = len(feats)
    z_sum = np.zeros((n, N_BITS_6311), dtype=np.float64)
    for i0 in range(0, n, batch_size):
        ch = feats[i0 : i0 + batch_size]
        sp = torch.from_numpy(np.stack([x["spec"] for x in ch])).to(device)
        nm = torch.from_numpy(np.array([x["nmass"] for x in ch], dtype=np.float32)).to(device)
        aid = torch.from_numpy(np.array([x["adduct_id"] for x in ch], dtype=np.int64)).to(device)
        mid_t = torch.from_numpy(np.array([x["mode_id"] for x in ch], dtype=np.int64)).to(device)
        ce = torch.from_numpy(np.stack([x["ce_feats"] for x in ch])).to(device)
        nmrg = torch.from_numpy(np.array([x["n_merged"] for x in ch], dtype=np.float32)).to(device)
        for mod in models:
            zf, _ = mod(sp, nm, aid, mid_t, ce, nmrg)
            z_sum[i0 : i0 + len(ch)] += zf.float().cpu().numpy()
    z_avg = (z_sum / float(len(models))).astype(np.float32)
    accum: dict[str, list[np.ndarray]] = {}
    for j, m in enumerate(feat_mids):
        accum.setdefault(m, []).append(z_avg[j])
    return {m: np.mean(vs, axis=0).astype(np.float32) for m, vs in accum.items()}


# ==============================================================================
# 4. Shared 6,311-bit Candidate Scorer & Multi-Family Ensemble Helper
# ==============================================================================
class FP6311Scorer:
    """Cached 6,311-bit RDKit FP generator (4096 Morgan r=2 + 2048 Morgan r=3 + 167 MACCS, stereochem stripped)."""

    def __init__(self) -> None:
        self.g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
        self.g3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
        self._ma = np.zeros(167, dtype=np.int8)
        self._cache: dict[str, np.ndarray | None] = {}

    def fp_for_smiles(self, smi: str) -> np.ndarray | None:
        if smi in self._cache:
            return self._cache[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            self._cache[smi] = None
            return None
        Chem.RemoveStereochemistry(mol)
        arr = np.empty(N_BITS_6311, dtype=np.float32)
        arr[:4096] = self.g2.GetFingerprintAsNumPy(mol)
        arr[4096:6144] = self.g3.GetFingerprintAsNumPy(mol)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), self._ma)
        arr[6144:] = (self._ma > 0).astype(np.float32)
        self._cache[smi] = arr
        return arr

    def score_candidates(self, cand_smis: Sequence[str], z6311: np.ndarray, n_bits: int = N_BITS_6311) -> np.ndarray:
        out = np.full(len(cand_smis), np.nan, dtype=np.float64)
        z_f = np.asarray(z6311, dtype=np.float32)[:n_bits]
        for i, s in enumerate(cand_smis):
            fp = self.fp_for_smiles(s)
            if fp is not None:
                v = float(np.dot(fp[:n_bits], z_f))
                if math.isfinite(v):
                    out[i] = v
        return out


def combine_pb6311_dicts(
    per_family: Mapping[str, Mapping[str, np.ndarray]],
    weights: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Weighted average of available Pure-Bayes 6,311-bit log-odds vectors per molecule."""
    mids: set[str] = set()
    for d in per_family.values():
        mids.update(d.keys())
    out: dict[str, np.ndarray] = {}
    for m in mids:
        acc = np.zeros(N_BITS_6311, dtype=np.float64)
        wsum = 0.0
        for fam, d in per_family.items():
            if m in d:
                w = float(weights.get(fam, 1.0)) if weights is not None else 1.0
                if w > 0.0:
                    acc += w * np.asarray(d[m], dtype=np.float64)
                    wsum += w
        if wsum > 0.0:
            out[m] = (acc / wsum).astype(np.float32)
    return out


def predict_pb6311_families_batch(
    raw_specs_by_mid: Mapping[str, Sequence[Mapping[str, Any]]],
    mids: Sequence[str],
    vc_mod,
    device: torch.device,
    *,
    pkpb_dir: Path | None = None,
    fpnet_pb2_dir: Path | None = None,
    dreams_dir: Path | None = None,
    tag: str = "best",
    fold_only: int | None = None,
    weights: Mapping[str, float] | None = None,
    batch_size: int = 64,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], dict[str, Any]]:
    """Run all configured Pure-Bayes 6,311-bit families sequentially (freeing GPU RAM between families)."""
    per_fam: dict[str, dict[str, np.ndarray]] = {}
    info: dict[str, Any] = {}
    if pkpb_dir is not None and Path(pkpb_dir).exists():
        mods, flds = load_pkpb_v1_models(Path(pkpb_dir), device=device, tag=tag, fold_only=fold_only)
        if mods:
            per_fam["pkpb"] = predict_pkpb_v1_batch(mods, raw_specs_by_mid, mids, vc_mod, device, batch_size=batch_size)
            info["pkpb"] = {"n_models": len(mods), "folds": flds, "n_mols": len(per_fam["pkpb"])}
        del mods
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if fpnet_pb2_dir is not None and Path(fpnet_pb2_dir).exists():
        mods, flds = load_fpnet_pb2_models(Path(fpnet_pb2_dir), device=device, tag=tag, fold_only=fold_only)
        if mods:
            per_fam["fpnet_pb2"] = predict_fpnet_pb2_batch(mods, raw_specs_by_mid, mids, vc_mod, device, batch_size=batch_size)
            info["fpnet_pb2"] = {"n_models": len(mods), "folds": flds, "n_mols": len(per_fam["fpnet_pb2"])}
        del mods
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if dreams_dir is not None and Path(dreams_dir).exists():
        mods, flds, mp = load_dreams_v1_models(Path(dreams_dir), device=device, tag=tag, fold_only=fold_only)
        if mods:
            per_fam["dreams"] = predict_dreams_v1_batch(mods, raw_specs_by_mid, mids, vc_mod, device, max_peaks=mp, batch_size=batch_size)
            info["dreams"] = {"n_models": len(mods), "folds": flds, "max_peaks": mp, "n_mols": len(per_fam["dreams"])}
        del mods
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens = combine_pb6311_dicts(per_fam, weights=weights)
    return per_fam, ens, info


def _z_arr(x: np.ndarray, clip: float = 3.5) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float32)
    if ok.sum() >= 2:
        sd = float(np.std(a[ok]))
        if sd > 1e-8:
            out[ok] = np.clip((a[ok] - float(np.mean(a[ok]))) / sd, -clip, clip).astype(np.float32)
    return out


def _m2_arr(z: np.ndarray, keys: Sequence[str] | None = None) -> np.ndarray:
    n = len(z)
    out = np.zeros(n, dtype=np.float32)
    if n < 2:
        return out
    zf = np.asarray(z, dtype=np.float64)
    ord_i = np.argsort(-zf, kind="stable")
    if keys is None:
        top0, top1 = int(ord_i[0]), int(ord_i[1])
        v0, v1 = zf[top0], zf[top1]
        for i in range(n):
            out[i] = float(zf[i] - (v1 if i == top0 else v0))
        return out
    top_k = keys[int(ord_i[0])]
    v0 = zf[int(ord_i[0])]
    v_other = v0
    found = False
    for idx in ord_i[1:]:
        if keys[int(idx)] != top_k:
            v_other = zf[int(idx)]
            found = True
            break
    if not found:
        return out
    for i in range(n):
        out[i] = float(zf[i] - (v_other if keys[i] == top_k else v0))
    return out


def discover_pb6311_dir(
    family: str,
    explicit: Path | str | None = None,
    *,
    tag: str = "best",
    extra_roots: Sequence[Path | str] = (),
) -> Path | None:
    """Locate checkpoint directory holding `{prefix}_fold[0-4]_{tag}_fp16.pt`."""
    prefix_map = {
        "pkpb": ("clean_peakfp_pb_v1", "CASMI_PKPB_DIR", ("peakfp_pb_v1", "peakfp_pb_v1_clean4", "casmi-clean-pkpb-v1-5f")),
        "fpnet_pb2": ("clean_fpnet_pb_v2", "CASMI_FPNET_PB2_DIR", ("fpnet_pb_v2", "fpnet_pb_v2_clean4", "casmi-clean-fpnet-pb2-5f")),
        "dreams": ("clean_dreams_v1", "CASMI_DREAMS_V1_DIR", ("dreams_v1", "dreams_v1_clean4", "casmi-clean-dreams-v1-5f")),
    }
    if family not in prefix_map:
        raise ValueError(f"Unknown Pure-Bayes family: {family}")
    pref, env_var, sub_names = prefix_map[family]
    pat = f"{pref}_fold[0-4]_{tag}_fp16.pt"
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_d = os.environ.get(env_var, "").strip()
    if env_d:
        cands.append(Path(env_d))
    here = Path(__file__).resolve().parent
    roots = [here, here.parent] + [Path(r) for r in extra_roots if r]
    for r in roots:
        if not r.is_dir():
            continue
        cands.append(r)
        for sn in sub_names:
            cands.append(r / sn)
    for kroot in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
        if kroot.is_dir():
            for sn in sub_names:
                for hit in sorted(kroot.glob(f"**/{sn}")):
                    if hit.is_dir():
                        cands.append(hit)
    seen: set[str] = set()
    for d in cands:
        ds = str(d)
        if ds in seen:
            continue
        seen.add(ds)
        if d.is_dir() and list(d.glob(pat)):
            return d
    return None


def score_pb6311_pool(
    capped_df: pd.DataFrame,
    per_family_z: Mapping[str, Mapping[str, np.ndarray]],
    ens_z: Mapping[str, np.ndarray],
    *,
    formulas_by_smi: Mapping[str, str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Score `capped_df` rows with Pure-Bayes 6,311-bit vectors -> raw, z-score, margin-to-2nd, and same-formula z/m2."""
    t0 = time.perf_counter()
    n = len(capped_df)
    fams = ("pkpb", "fpnet_pb2", "dreams")
    cols: dict[str, np.ndarray] = {}
    for fam in fams:
        cols[f"{fam}_63"] = np.zeros(n, dtype=np.float32)
        cols[f"{fam}_63_z"] = np.zeros(n, dtype=np.float32)
        cols[f"{fam}_63_m2"] = np.zeros(n, dtype=np.float32)
    cols["pb_ens_63"] = np.zeros(n, dtype=np.float32)
    cols["pb_ens_63_z"] = np.zeros(n, dtype=np.float32)
    cols["pb_ens_63_m2"] = np.zeros(n, dtype=np.float32)
    cols["sf_z_pb_ens"] = np.zeros(n, dtype=np.float32)
    cols["sf_m2_pb_ens"] = np.zeros(n, dtype=np.float32)

    mids_col = capped_df["molecule_id"].astype(str).to_numpy()
    smis_col = capped_df["smiles"].astype(str).to_numpy()
    keys_col = (
        capped_df["v13_key"].astype(str).str.upper().str.slice(0, 14).to_numpy()
        if "v13_key" in capped_df.columns else None
    )
    fms_col = capped_df["formula"].astype(str).to_numpy() if "formula" in capped_df.columns else None

    fm_cache: dict[str, str] = {}
    if formulas_by_smi:
        fm_cache.update({str(k): str(v) for k, v in formulas_by_smi.items() if v})

    def _fm(s: str) -> str:
        v = fm_cache.get(s)
        if v is None:
            ml = Chem.MolFromSmiles(s)
            v = rdMolDescriptors.CalcMolFormula(ml) if ml is not None else ""
            fm_cache[s] = v
        return v

    by_m: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(mids_col):
        by_m[m].append(i)

    scorer = FP6311Scorer()
    n_pairs = 0
    for m, idxs in by_m.items():
        uniq_s: list[str] = []
        s_pos: dict[str, int] = {}
        for r_i in idxs:
            s = smis_col[r_i]
            if s not in s_pos:
                s_pos[s] = len(uniq_s)
                uniq_s.append(s)
        n_pairs += len(uniq_s)
        ix_arr = np.asarray(idxs, dtype=np.int64)
        loc = np.array([s_pos[smis_col[r_i]] for r_i in idxs], dtype=np.int64)
        k_m = [str(keys_col[r_i]) for r_i in idxs] if keys_col is not None else None

        # Pre-compute FP matrix for unique SMILES once per molecule!
        fps = np.zeros((len(uniq_s), N_BITS_6311), dtype=np.float32)
        ok_u = np.zeros(len(uniq_s), dtype=np.bool_)
        for ui, s in enumerate(uniq_s):
            fp = scorer.fp_for_smiles(s)
            if fp is not None:
                fps[ui] = fp
                ok_u[ui] = True

        for fam in fams:
            zv = (per_family_z.get(fam) or {}).get(m)
            if zv is None:
                continue
            sc_u = fps @ np.asarray(zv, dtype=np.float32)
            sc_u = np.where(ok_u, sc_u, np.nan)
            sc_m = sc_u[loc]
            med = float(np.nanmedian(sc_m)) if np.isfinite(sc_m).any() else 0.0
            sc_f = np.where(np.isfinite(sc_m), sc_m, med).astype(np.float32)
            sc_z = _z_arr(sc_f)
            cols[f"{fam}_63"][ix_arr] = sc_f
            cols[f"{fam}_63_z"][ix_arr] = sc_z
            cols[f"{fam}_63_m2"][ix_arr] = _m2_arr(sc_z, k_m)

        ze = ens_z.get(m)
        if ze is not None:
            sc_u = fps @ np.asarray(ze, dtype=np.float32)
            sc_u = np.where(ok_u, sc_u, np.nan)
            sc_m = sc_u[loc]
            med = float(np.nanmedian(sc_m)) if np.isfinite(sc_m).any() else 0.0
            sc_f = np.where(np.isfinite(sc_m), sc_m, med).astype(np.float32)
            sc_z = _z_arr(sc_f)
            cols["pb_ens_63"][ix_arr] = sc_f
            cols["pb_ens_63_z"][ix_arr] = sc_z
            cols["pb_ens_63_m2"][ix_arr] = _m2_arr(sc_z, k_m)

            grp_f: dict[str, list[int]] = defaultdict(list)
            for j, r_i in enumerate(idxs):
                f_s = str(fms_col[r_i]) if (fms_col is not None and fms_col[r_i] and fms_col[r_i] != "nan") else _fm(smis_col[r_i])
                grp_f[f_s].append(j)
            sfz_m = np.zeros(len(idxs), dtype=np.float32)
            sfm2_m = np.zeros(len(idxs), dtype=np.float32)
            for flist in grp_f.values():
                if len(flist) < 2:
                    continue
                fl_a = np.asarray(flist, dtype=np.int64)
                fz = _z_arr(sc_f[fl_a])
                fk = [k_m[j] for j in flist] if k_m is not None else None
                sfz_m[fl_a] = fz
                sfm2_m[fl_a] = _m2_arr(fz, fk)
            cols["sf_z_pb_ens"][ix_arr] = sfz_m
            cols["sf_m2_pb_ens"][ix_arr] = sfm2_m

    wall = round(time.perf_counter() - t0, 2)
    info = {
        "wall_sec": wall,
        "n_rows": n,
        "n_unique_pairs": n_pairs,
        "families_active": [f for f in fams if per_family_z.get(f)],
        "n_ens_mols": len(ens_z),
        "std_pb_ens_z": round(float(np.std(cols["pb_ens_63_z"])), 4) if n > 0 else 0.0,
    }
    return cols, info

