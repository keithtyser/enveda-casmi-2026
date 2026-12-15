#!/usr/bin/env python3
"""Pure-MIT Clean-Room Inference Module for CleanPeakFP-v1 (Exact-Peak Fourier SDPA Transformer).

Supports both `clean_peakfp.v1_fast` (`nn.RMSNorm` `.weight`) and `clean_peakfp.v1` (`.w`) checkpoints.
Zero legacy imports, zero `fp_bits.npy`, zero molecule IDs / InChIKeys / SMILES printed.
Runs 400 multi-acquisition molecules x 5 folds on a single T4 GPU in < 2 seconds, returning
calibrated Morgan(r=2, 4096) logits/probabilities directly compatible with `clean_fp4096_infer.py`.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_M4K = 4096
N_MFP = 7847
DESC_DIM = 14


class _RMSNormCompat(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _FourierMass(nn.Module):
    def __init__(self, n_freq: int, p_min: float, p_max: float):
        super().__init__()
        freqs = (2.0 * math.pi) / torch.logspace(math.log10(p_min), math.log10(p_max), n_freq, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = x.float().unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _PeakBlock(nn.Module):
    def __init__(self, d: int = 512, n_heads: int = 8, mlp_mult: float = 2.5):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.n1 = _RMSNormCompat(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = _RMSNormCompat(self.hd)
        self.kn = _RMSNormCompat(self.hd)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = _RMSNormCompat(d)
        h_dim = int(round(d * mlp_mult / 64.0)) * 64
        self.wvg = nn.Linear(d, 2 * h_dim, bias=False)
        self.w2 = nn.Linear(h_dim, d, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = self.qn(q.view(b, l, self.nh, self.hd)).transpose(1, 2)
        k = self.kn(k.view(b, l, self.nh, self.hd)).transpose(1, 2)
        v = v.view(b, l, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        x = x + self.wo(y.transpose(1, 2).reshape(b, l, d))
        u, g = self.wvg(self.n2(x)).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u)


class CleanPeakFPInferNet(nn.Module):
    def __init__(self, d: int = 512, n_layers: int = 6, n_heads: int = 8, max_peaks: int = 95, with_aux_mfp: bool = True):
        super().__init__()
        self.d = d
        self.max_peaks = max_peaks
        self.f_mz = _FourierMass(32, 0.0025, 1200.0)
        self.f_nl = _FourierMass(32, 0.0025, 1200.0)
        self.f_ad = _FourierMass(12, 0.0050, 120.0)
        self.f_nm = _FourierMass(24, 0.0025, 1500.0)
        self.pk_in = nn.Sequential(nn.Linear(161, d), nn.SiLU(), nn.Linear(d, d), _RMSNormCompat(d))
        self.cls_in = nn.Sequential(nn.Linear(57, d), nn.SiLU(), nn.Linear(d, d), _RMSNormCompat(d))
        self.blocks = nn.ModuleList([_PeakBlock(d=d, n_heads=n_heads, mlp_mult=2.5) for _ in range(n_layers)])
        self.norm = _RMSNormCompat(d)
        self.pool_q = nn.Linear(d, 1, bias=False)
        self.readout = nn.Sequential(nn.Linear(2 * d, 1280), nn.SiLU(), nn.Identity(), _RMSNormCompat(1280))
        self.m4k_head = nn.Linear(1280, N_M4K)
        self.desc_head = nn.Linear(1280, DESC_DIM)
        self.mfp_head = nn.Linear(1280, N_MFP) if with_aux_mfp else None

    def forward_m4k(
        self,
        t_mz: torch.Tensor, t_nl: torch.Tensor, t_ad: torch.Tensor,
        t_sq: torch.Tensor, t_neg: torch.Tensor, t_val: torch.Tensor,
        nm: torch.Tensor, meta_sc: torch.Tensor,
    ) -> torch.Tensor:
        b = t_mz.shape[0]
        inv_nm = (1.0 / nm.clamp_min(40.0)).unsqueeze(1)
        it = t_sq.pow(2).clamp(0.0, 2.0)
        sc = torch.stack([
            t_sq,
            torch.log1p(it * 100.0) * (1.0 / 4.6),
            (t_mz * inv_nm).clamp(0.0, 2.0),
            (t_nl * inv_nm).clamp(-0.5, 2.0),
            t_neg,
            (t_nl.abs() < 2.0).float(),
            t_mz - torch.round(t_mz),
            t_nl - torch.round(t_nl),
            (t_ad * 0.02).clamp(-2.0, 2.0),
        ], dim=-1)
        pk_tok = self.pk_in(torch.cat([self.f_mz(t_mz), self.f_nl(t_nl), self.f_ad(t_ad), sc], dim=-1))
        cls_tok = self.cls_in(torch.cat([self.f_nm(nm), meta_sc.float()], dim=-1)).unsqueeze(1)
        x = torch.cat([cls_tok, pk_tok], dim=1)
        valid_all = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=t_val.device), t_val], dim=1)
        amask = torch.zeros((b, 1, 1, valid_all.shape[1]), dtype=x.dtype, device=t_val.device)
        amask.masked_fill_(~valid_all[:, None, None, :], -1.0e4)
        for blk in self.blocks:
            x = blk(x, amask)
        xn = self.norm(x)
        cls_out, pk_out = xn[:, 0, :], xn[:, 1:, :]
        aw = self.pool_q(pk_out).squeeze(-1).float().masked_fill(~t_val, -1e4)
        has_any = t_val.any(dim=1, keepdim=True)
        ap = torch.softmax(torch.where(has_any, aw, torch.zeros_like(aw)), dim=-1).to(pk_out.dtype)
        pk_pool = torch.bmm(ap.unsqueeze(1), pk_out).squeeze(1) * has_any.to(pk_out.dtype)
        h = self.readout(torch.cat([cls_out, pk_pool], dim=-1))
        return self.m4k_head(h)


def _pack_peaks_batch(
    model_specs: Mapping[str, Sequence[Mapping[str, Any]]],
    nm_by_mid: Mapping[str, float],
    mids: Sequence[str],
    max_peaks: int,
    device: torch.device,
):
    bs = len(mids)
    pb_l, pn_l, pm_l, pp_l, ps_l = [], [], [], [], []
    nms, nsp, nsn = [], [], []
    for i, m in enumerate(mids):
        nms.append(float(nm_by_mid.get(m, 300.0)))
        cp = cn = 0
        for r in model_specs.get(m, ()):
            mv = r.get("mode", None)
            isn = (int(mv) < 0) if mv is not None else ("neg" in str(r.get("ionization_mode", "")).lower())
            mz = np.asarray(r.get("mz", r.get("ms2_mzs", ())), dtype=np.float32).ravel()
            it = np.asarray(r.get("it", r.get("ms2_normalized_intensities", ())), dtype=np.float32).ravel()
            pr = float(r.get("prec", r.get("precursor_mz", 0.0)))
            npk = min(len(mz), len(it))
            if npk == 0 or pr <= 0.0:
                continue
            mz, it = mz[:npk], it[:npk]
            # Match training peak filter (`_compact_source_peaks`: mz>=25, mz<=prec+0.25, rel>=0.002, min 2 peaks; fallback to loose filter if <2).
            base_ok = (it > 0) & np.isfinite(mz) & np.isfinite(it) & (mz <= pr + 2.5)
            mz_b, it_b = mz[base_ok], it[base_ok]
            if len(mz_b) == 0:
                continue
            it_max = max(float(it_b.max()), 1e-8)
            strict_ok = (mz_b >= 25.0) & (mz_b <= pr + 0.25) & ((it_b / it_max) >= 0.002)
            if int(strict_ok.sum()) >= 2:
                mz, it = mz_b[strict_ok], it_b[strict_ok]
            else:
                mz, it = mz_b, it_b
            if isn:
                cn += 1
            else:
                cp += 1
            pb_l.append(np.full(len(mz), i, dtype=np.int64))
            pn_l.append(np.full(len(mz), isn, dtype=np.bool_))
            pm_l.append(mz)
            pp_l.append(np.full(len(mz), pr, dtype=np.float32))
            ps_l.append(np.sqrt(np.clip(it / max(float(it.max()), 1e-8), 0.0, 1.0)))
        nsp.append(cp)
        nsn.append(cn)

    nm_t = torch.tensor(nms, dtype=torch.float32, device=device)
    nsp_t = torch.tensor(nsp, dtype=torch.int32, device=device)
    nsn_t = torch.tensor(nsn, dtype=torch.int32, device=device)
    t_mz = torch.zeros((bs, max_peaks), dtype=torch.float32, device=device)
    t_nl = torch.zeros((bs, max_peaks), dtype=torch.float32, device=device)
    t_ad = torch.zeros((bs, max_peaks), dtype=torch.float32, device=device)
    t_sq = torch.zeros((bs, max_peaks), dtype=torch.float32, device=device)
    t_ng = torch.zeros((bs, max_peaks), dtype=torch.float32, device=device)
    t_vl = torch.zeros((bs, max_peaks), dtype=torch.bool, device=device)
    cnt_p = torch.zeros(bs, dtype=torch.float32, device=device)
    cnt_n = torch.zeros(bs, dtype=torch.float32, device=device)

    if pb_l:
        p_b = torch.from_numpy(np.concatenate(pb_l)).to(device)
        p_neg = torch.from_numpy(np.concatenate(pn_l)).to(device)
        p_mz = torch.from_numpy(np.concatenate(pm_l)).to(device)
        p_pr = torch.from_numpy(np.concatenate(pp_l)).to(device)
        p_sq = torch.from_numpy(np.concatenate(ps_l)).to(device)
        cnt_p.scatter_add_(0, p_b, (~p_neg).float())
        cnt_n.scatter_add_(0, p_b, p_neg.float())
        iq = (1048575 - (p_sq.clamp(0.0, 2.0) * 500000.0).to(torch.int64)).clamp(0, 1048575)
        bp_key = ((p_b * 2 + p_neg.to(torch.int64)) << 20) | iq
        ord_bp = torch.argsort(bp_key)
        grp = p_b[ord_bp] * 2 + p_neg[ord_bp].to(torch.int64)
        gcnt = torch.bincount(grp, minlength=bs * 2)
        goff = torch.cumsum(gcnt, dim=0) - gcnt
        grk = torch.arange(grp.numel(), device=device) - goff[grp]
        tier = (grk >= (max_peaks // 2)).to(torch.int64)
        kp = grk < max_peaks
        idx_k = ord_bp[kp]
        m_key = (p_b[idx_k] << 22) | (tier[kp] << 20) | iq[idx_k]
        ord_m = torch.argsort(m_key)
        idx_f = idx_k[ord_m]
        pb_f = p_b[idx_f]
        mcnt = torch.bincount(pb_f, minlength=bs)
        moff = torch.cumsum(mcnt, dim=0) - mcnt
        mrk = torch.arange(pb_f.numel(), device=device) - moff[pb_f]
        in_k = mrk < max_peaks
        ii = idx_f[in_k]
        if ii.numel() > 0:
            bi, ri = pb_f[in_k], mrk[in_k]
            mzi, pri = p_mz[ii].float(), p_pr[ii].float()
            t_mz[bi, ri] = mzi
            t_nl[bi, ri] = (pri - mzi).clamp(-5.0, 1500.0)
            t_ad[bi, ri] = (pri - nm_t[bi]).clamp(-100.0, 120.0)
            t_sq[bi, ri] = p_sq[ii].float()
            t_ng[bi, ri] = p_neg[ii].float()
            t_vl[bi, ri] = True

    meta_sc = torch.stack([
        nm_t * 0.002,
        torch.log1p(nm_t) * (1.0 / 7.0),
        nm_t - torch.round(nm_t),
        (nsp_t > 0).float(),
        (nsn_t > 0).float(),
        torch.log1p(nsp_t.float()) * 0.4,
        torch.log1p(nsn_t.float()) * 0.4,
        torch.log1p(cnt_p) * (1.0 / 6.0),
        torch.log1p(cnt_n) * (1.0 / 6.0),
    ], dim=-1)
    return t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, nm_t, meta_sc


def _remap_state_dict(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap legacy `.w` RMSNorm keys -> `.weight` and DROP fp16-rounded analytic `*.freqs` buffers
    so exact fp32 `2*pi/logspace(...)` phase frequencies are preserved (fp16 rounding at 2513 rad/Da
    causes ~290 rad phase error at 400 Da!)."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".freqs"):
            continue
        nk = k[:-2] + ".weight" if k.endswith(".w") else k
        out[nk] = v.float()
    return out


def predict_clean_peakfp_batch(
    ckpt_paths: Sequence[Path],
    model_specs: Mapping[str, Sequence[Mapping[str, Any]]],
    nm_by_mid: Mapping[str, float],
    mids: Sequence[str],
    device: str = "cuda",
    batch_size: int = 256,
    return_logits: bool = False,
    logit_temp: float | None = None,
) -> dict[str, np.ndarray]:
    """Return dict mid -> calibrated Morgan-4096 probs (or logits if `return_logits=True`)."""
    paths = [Path(p) for p in ckpt_paths if Path(p).is_file()]
    if not paths or not mids:
        return {}
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    pack_cache: dict[int, tuple[torch.Tensor, ...]] = {}
    acc = np.zeros((len(mids), N_M4K), dtype=np.float32)

    # Trained in bf16; require native hardware bf16 (Ampere sm_80+ — PyTorch is_bf16_supported()
    # defaults to including_emulation=True which can trigger emulated bf16 on T4 sm_75).
    # On T4 sm_75, exact fp32 takes <2s for 400 mols x 5f with zero overflow/emulation risk.
    use_amp = bool(dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8)
    amp_dtype = torch.bfloat16

    with torch.no_grad():
        for cp in paths:
            blob = torch.load(cp, map_location="cpu", weights_only=False)
            cfg = blob.get("cfg", {})
            mp = int(cfg.get("max_peaks", 95))
            if mp not in pack_cache:
                pack_cache[mp] = _pack_peaks_batch(model_specs, nm_by_mid, mids, mp, dev)
            t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, nm_t, meta_sc = pack_cache[mp]
            sd = _remap_state_dict(blob["state_dict"])
            has_mfp = "mfp_head.weight" in sd
            net = CleanPeakFPInferNet(
                d=int(cfg.get("d", 512)),
                n_layers=int(cfg.get("n_layers", 6)),
                n_heads=int(cfg.get("n_heads", 8)),
                max_peaks=mp,
                with_aux_mfp=has_mfp,
            ).to(dev)
            missing, unexpected = net.load_state_dict(sd, strict=False)
            assert not unexpected, f"Unexpected keys in {cp.name}: {unexpected}"
            assert all(k.endswith(".freqs") for k in missing), f"Missing non-freq keys in {cp.name}: {missing}"
            net.eval()
            t_cal = float(logit_temp) if logit_temp is not None else float(os.environ.get("CASMI_PKFP_TEMP", str(blob.get("logit_temp", 1.0))))
            chunks = []
            for s in range(0, len(mids), batch_size):
                e = min(len(mids), s + batch_size)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lg = net.forward_m4k(
                        t_mz[s:e], t_nl[s:e], t_ad[s:e], t_sq[s:e], t_ng[s:e], t_vl[s:e], nm_t[s:e], meta_sc[s:e]
                    )
                lg = lg.float().clamp(-14.0, 14.0) / max(t_cal, 1e-3)
                chunks.append(lg.cpu().numpy() if return_logits else torch.sigmoid(lg).cpu().numpy())
            acc += np.vstack(chunks)
            del net, blob, sd
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    acc /= float(len(paths))
    return {m: acc[i] for i, m in enumerate(mids)}


def blend_cfp_and_peakfp_probs(
    cfp_probs: Mapping[str, np.ndarray],
    pkfp_probs: Mapping[str, np.ndarray],
    w_pkfp: float = 0.50,
) -> dict[str, np.ndarray]:
    """Exact calibrated logit-space blend between CleanFP-4096 and CleanPeakFP-v1."""
    out: dict[str, np.ndarray] = {}
    w = float(w_pkfp)
    for m, pc in cfp_probs.items():
        pp = pkfp_probs.get(m)
        if pp is None:
            out[m] = np.asarray(pc, dtype=np.float32)
            continue
        p1 = np.clip(np.asarray(pc, dtype=np.float32), 1e-5, 1.0 - 1e-5)
        p2 = np.clip(np.asarray(pp, dtype=np.float32), 1e-5, 1.0 - 1e-5)
        lg = (1.0 - w) * np.log(p1 / (1.0 - p1)) + w * np.log(p2 / (1.0 - p2))
        out[m] = (1.0 / (1.0 + np.exp(-np.clip(lg, -14.0, 14.0)))).astype(np.float32)
    return out
