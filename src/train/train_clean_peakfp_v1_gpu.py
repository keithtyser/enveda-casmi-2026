#!/usr/bin/env python3
"""Pure-MIT Clean-Room Exact-Peak Fourier SDPA Transformer (CleanPeakFP-v1).

Compact (~29M params, ~58 MB fp16/fold, ~1.8-2.3h total 5 folds on gpu-spark GB10)
dual-polarity multi-adduct peak-set Transformer giving TRUE architectural diversity
vs hash-bag CleanFP-4096 v3 and CleanMultiFP-7848 v1 (zero discrete m/z hashing!):
  - Keeps top-K=96 highest-intensity exact peaks across sampled pos+neg acquisitions,
    preserving exact continuous `(m/z, prec - m/z, prec - neutral_mass, sqrt_it, log_it, is_neg)`
    via multi-scale log-spaced Fourier embeddings (0.0025 Da fine mass-defect to 1200 Da range).
  - Pre-RMSNorm + QK-RMSNorm + SwiGLU 6-layer 8-head Transformer (d=512, bf16 SDPA).
  - Primary head: standard RDKit Morgan(r=2, 4096) calibrated BCE + 0.15 cosine
    (direct logit-ensemble drop-in with CleanFP-4096 v3 & MIST in Stage 3 and Stage 5!).
  - Auxiliary heads: 7-family MultiFP-7847 BCE (0.25) + 14-d isomer descriptors SmoothL1 (0.05).
  - Live strict OOF logging (`f{0,1,3,4}`): standalone Morgan-4096 BCE/cosine/C3-MRR AND
    live 50/50 logit ensemble vs frozen CleanFP-4096 v3 (T=1.30)!

Strict provenance: ZERO fp_bits.npy, ZERO legacy ckpts, ZERO BMDMS-NP (hard assert),
strict fold-disjoint + alias-expanded gban + oof_keys[fk] exclusion.
Zero molecule IDs, InChIKeys, or SMILES printed or written.
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
SW = ROOT / "team-mounts-20261205/casmi26-v2-sovereign-wheel"
EXTLIB = NIGHT / "extlib_v3_clean/clean_extlib_v3_strict_direct.npz"
TEAM_FOLDS_PQ = Path(os.environ.get("CASMI_REPO_DIR", ".")) / "var/rebuilt_identity_folds_v1/structures.parquet"  # rebuilt deterministically from data/raw/train.parquet via tools/rebuild_identity_folds.py
DMITRII_PQ = TEAM_FOLDS_PQ
TIER1_PQ = ROOT / "team-mounts-20261205/clean-rebuilds/tier1_v30/tier1_v30_pure_bio_no_megx.parquet"
PANELS = NIGHT / "oof_bench/panels"
OO = NIGHT / "oof_bench/out"
V3_CKPT = C7 / "clean_fp4096_v3_t13"
SRC_DIR = ROOT / "fusion-20261204/code/runtime/source"
VER30 = C7 / "ver30_clean7"

for p in (str(C7), str(VER30), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import clean_fp4096_infer as cfi  # noqa: E402
import train_clean_fp4096_v3_gpu as t3  # noqa: E402
import train_clean_isoclip_gpu as tic  # noqa: E402
from casmi.metric import answer_identity, heavy_composition, metric_key  # noqa: E402

N_M4K = 4096
N_MFP = 7847
DESC_DIM = 14


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


class _FourierMass(nn.Module):
    """Fixed log-spaced continuous Fourier encoding from fine mass-defect `p_min` Da to `p_max` Da."""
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
        assert d % n_heads == 0
        self.nh = n_heads
        self.hd = d // n_heads
        self.n1 = _RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = _RMSNorm(self.hd)
        self.kn = _RMSNorm(self.hd)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = _RMSNorm(d)
        h_dim = int(round(d * mlp_mult / 64.0)) * 64
        self.wvg = nn.Linear(d, 2 * h_dim, bias=False)
        self.w2 = nn.Linear(h_dim, d, bias=False)
        self.drop = dropout
        self.dp = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = self.qn(q.view(b, l, self.nh, self.hd)).transpose(1, 2)
        k = self.kn(k.view(b, l, self.nh, self.hd)).transpose(1, 2)
        v = v.view(b, l, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=(self.drop if self.training else 0.0))
        x = x + self.dp(self.wo(y.transpose(1, 2).contiguous().view(b, l, d)))
        u, g = self.wvg(self.n2(x)).chunk(2, dim=-1)
        return x + self.dp(self.w2(self.dp(F.silu(g) * u)))


class CleanPeakFPNet(nn.Module):
    def __init__(self, d: int = 512, n_layers: int = 6, n_heads: int = 8, max_peaks: int = 96, dropout: float = 0.10, with_aux_mfp: bool = True):
        super().__init__()
        self.d = d; self.max_peaks = max_peaks; self.with_aux_mfp = with_aux_mfp
        self.f_mz = _FourierMass(32, 0.0025, 1200.0)     # 64
        self.f_nl = _FourierMass(32, 0.0025, 1200.0)     # 64
        self.f_ad = _FourierMass(12, 0.0050, 120.0)      # 24  (exact adduct shift prec - nm!)
        self.f_nm = _FourierMass(24, 0.0025, 1500.0)     # 48
        # Per-peak raw features: 64 + 64 + 24 + 9 scalars = 161
        self.pk_in = nn.Sequential(
            nn.Linear(64 + 64 + 24 + 9, d),
            nn.SiLU(),
            nn.Linear(d, d),
            _RMSNorm(d),
        )
        # CLS meta features: 48 (nm Fourier) + 9 scalars = 57
        self.cls_in = nn.Sequential(
            nn.Linear(48 + 9, d),
            nn.SiLU(),
            nn.Linear(d, d),
            _RMSNorm(d),
        )
        self.blocks = nn.ModuleList([_PeakBlock(d=d, n_heads=n_heads, mlp_mult=2.5, dropout=dropout) for _ in range(n_layers)])
        self.norm = _RMSNorm(d)
        self.pool_q = nn.Linear(d, 1, bias=False)
        self.readout = nn.Sequential(
            nn.Linear(2 * d, 1280),
            nn.SiLU(),
            nn.Dropout(dropout),
            _RMSNorm(1280),
        )
        self.m4k_head = nn.Linear(1280, N_M4K)
        self.desc_head = nn.Linear(1280, DESC_DIM)
        self.mfp_head = nn.Linear(1280, N_MFP) if with_aux_mfp else None

    def forward(
        self,
        t_mz: torch.Tensor,     # (B, K) f32
        t_nl: torch.Tensor,     # (B, K) f32
        t_ad: torch.Tensor,     # (B, K) f32  prec - nm
        t_sq: torch.Tensor,     # (B, K) f32  sqrt(norm_intensity)
        t_neg: torch.Tensor,    # (B, K) f32  0 pos, 1 neg
        t_val: torch.Tensor,    # (B, K) bool
        nm: torch.Tensor,       # (B,)   f32
        meta_sc: torch.Tensor,  # (B, 9) f32
    ):
        b, k = t_mz.shape
        it = t_sq.pow(2).clamp(0.0, 2.0)
        sc = torch.stack([
            t_sq,
            torch.log1p(it * 100.0) / 4.6,
            (t_mz / nm.clamp_min(40.0).unsqueeze(1)).clamp(0.0, 2.0),
            (t_nl / nm.clamp_min(40.0).unsqueeze(1)).clamp(-0.5, 2.0),
            t_neg,
            (t_nl.abs() < 2.0).float(),
            (t_mz - torch.round(t_mz)),
            (t_nl - torch.round(t_nl)),
            (t_ad / 50.0).clamp(-2.0, 2.0),
        ], dim=-1)
        pk_feat = torch.cat([self.f_mz(t_mz), self.f_nl(t_nl), self.f_ad(t_ad), sc], dim=-1)
        pk_tok = self.pk_in(pk_feat.to(self.pk_in[0].weight.dtype))
        cls_feat = torch.cat([self.f_nm(nm), meta_sc.float()], dim=-1)
        cls_tok = self.cls_in(cls_feat.to(self.cls_in[0].weight.dtype)).unsqueeze(1)
        x = torch.cat([cls_tok, pk_tok], dim=1)  # (B, 1+K, D)

        valid_all = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=t_val.device), t_val], dim=1)  # (B, 1+K)
        # SDPA boolean mask (True = attend) broadcast (B, 1, 1, 1+K)
        amask = valid_all[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, amask)
        xn = self.norm(x)
        cls_out = xn[:, 0, :]
        pk_out = xn[:, 1:, :]
        aw = self.pool_q(pk_out).squeeze(-1).float().masked_fill(~t_val, -1e4)
        # Fallback uniform weight if molecule had 0 valid peaks
        has_any = t_val.any(dim=1, keepdim=True)
        ap = torch.softmax(torch.where(has_any, aw, torch.zeros_like(aw)), dim=-1).to(pk_out.dtype)
        pk_pool = torch.bmm(ap.unsqueeze(1), pk_out).squeeze(1) * has_any.to(pk_out.dtype)
        h = self.readout(torch.cat([cls_out, pk_pool], dim=-1))
        m4k_lg = self.m4k_head(h)
        ds_out = self.desc_head(h)
        mfp_lg = self.mfp_head(h) if self.mfp_head is not None else None
        return m4k_lg, ds_out, mfp_lg


def pack_peaks_topk_gpu(
    p_b: torch.Tensor, p_neg: torch.Tensor, p_mz: torch.Tensor, p_pr: torch.Tensor, p_sq: torch.Tensor,
    nm: torch.Tensor, bs: int, max_peaks: int, n_sp_pos: torch.Tensor, n_sp_neg: torch.Tensor,
):
    """Exact vectorized integer-key GPU top-K peak packing (zero Python loops, O(P log P))."""
    dev = nm.device
    t_mz = torch.zeros((bs, max_peaks), dtype=torch.float32, device=dev)
    t_nl = torch.zeros((bs, max_peaks), dtype=torch.float32, device=dev)
    t_ad = torch.zeros((bs, max_peaks), dtype=torch.float32, device=dev)
    t_sq = torch.zeros((bs, max_peaks), dtype=torch.float32, device=dev)
    t_ng = torch.zeros((bs, max_peaks), dtype=torch.float32, device=dev)
    t_vl = torch.zeros((bs, max_peaks), dtype=torch.bool, device=dev)
    cnt_p = torch.zeros(bs, dtype=torch.float32, device=dev)
    cnt_n = torch.zeros(bs, dtype=torch.float32, device=dev)

    if p_b.numel() > 0:
        cnt_p.scatter_add_(0, p_b, (~p_neg).float())
        cnt_n.scatter_add_(0, p_b, p_neg.float())
        # Balance dual-polarity budgets: boost minority polarity rank? Keep top K//2 pos + top K//2 neg when dual!
        # Simple fast exact rule: sort within (mol, pol) to cap each polarity at max_peaks, then exact top-K
        # via reserving slight priority for top-32 of each polarity when dual-polarity!
        iq = (1048575 - (p_sq.clamp(0.0, 2.0) * 500000.0).to(torch.int64)).clamp(0, 1048575)
        bp_key = ((p_b * 2 + p_neg.to(torch.int64)) << 20) | iq
        ord_bp = torch.argsort(bp_key)
        pb_s = p_b[ord_bp]; pn_s = p_neg[ord_bp]
        grp = pb_s * 2 + pn_s.to(torch.int64)
        gcnt = torch.bincount(grp, minlength=bs * 2)
        goff = torch.cumsum(gcnt, dim=0) - gcnt
        grk = torch.arange(grp.numel(), device=dev) - goff[grp]
        # Give top-48 per polarity slot priority 0, overflow priority 1 (guarantees dual-pol sees >=48 of each!)
        half_k = max_peaks // 2
        tier = (grk >= half_k).to(torch.int64)
        keep_pre = grk < max_peaks
        idx_k = ord_bp[keep_pre]
        pb_k = p_b[idx_k]; tier_k = tier[keep_pre]; iq_k = iq[idx_k]
        m_key = (pb_k << 22) | (tier_k << 20) | iq_k
        ord_m = torch.argsort(m_key)
        idx_f = idx_k[ord_m]
        pb_f = p_b[idx_f]
        mcnt = torch.bincount(pb_f, minlength=bs)
        moff = torch.cumsum(mcnt, dim=0) - mcnt
        mrk = torch.arange(pb_f.numel(), device=dev) - moff[pb_f]
        in_k = mrk < max_peaks
        if bool(in_k.any().item()):
            ii = idx_f[in_k]; bi = pb_f[in_k]; ri = mrk[in_k]
            mz_i = p_mz[ii].float(); pr_i = p_pr[ii].float()
            t_mz[bi, ri] = mz_i
            t_nl[bi, ri] = (pr_i - mz_i).clamp(-5.0, 1500.0)
            t_ad[bi, ri] = (pr_i - nm[bi]).clamp(-100.0, 120.0)
            t_sq[bi, ri] = p_sq[ii].float()
            t_ng[bi, ri] = p_neg[ii].float()
            t_vl[bi, ri] = True

    meta_sc = torch.stack([
        nm / 500.0,
        torch.log1p(nm) / 7.0,
        nm - torch.round(nm),
        (n_sp_pos > 0).float(),
        (n_sp_neg > 0).float(),
        torch.log1p(n_sp_pos.float()) / 2.5,
        torch.log1p(n_sp_neg.float()) / 2.5,
        torch.log1p(cnt_p) / 6.0,
        torch.log1p(cnt_n) / 6.0,
    ], dim=-1)
    return t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, meta_sc


def _build_eval_fold_m4k(fk: int, max_peaks: int, device: torch.device) -> dict:
    adf = pd.read_csv(PANELS / f"joint_oof_tims_f{fk}_answers.csv"); adf["molecule_id"] = adf["molecule_id"].astype(str)
    qdf = pd.read_parquet(PANELS / f"joint_oof_tims_f{fk}.parquet"); qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    gq = {str(m): g for m, g in qdf.groupby("molecule_id", sort=False)}
    bp_raw = json.loads((OO / f"decode_f{fk}_long11_b128.json").read_bytes())["molecules"]
    mg_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

    pb_l, pn_l, pm_l, pp_l, ps_l = [], [], [], [], []
    nms, nsp, nsn, tags = [], [], [], []
    y_true = np.zeros((len(adf), N_M4K), dtype=np.float32)
    ms_for_v3 = {}; nm_map = {}; mids = []
    uniq_s: dict[str, int] = {}; smis: list[str] = []
    def _reg(s):
        ix = uniq_s.get(s)
        if ix is None: ix = len(smis); uniq_s[s] = ix; smis.append(s)
        return ix
    c3_cands, c3_truth = [], []
    for i, r in enumerate(adf.itertuples(index=False)):
        m = str(r.molecule_id); nm = float(r.mono_mass); mids.append(m); nm_map[m] = nm
        nms.append(nm); tags.append(str(r.source_tag))
        mt = Chem.MolFromSmiles(str(r.smiles))
        if mt is not None:
            y_true[i] = mg_gen.GetFingerprintAsNumPy(mt)
        tk, tc = answer_identity(str(r.smiles), key=None)
        cp = cn = 0; v3_rows = []
        g = gq.get(m)
        if g is not None:
            for sr in g.itertuples(index=False):
                isn = ("neg" in str(sr.ionization_mode).lower() or str(sr.ionization_mode) == "-1")
                mz = np.asarray(sr.ms2_mzs, dtype=np.float32).ravel()
                it = np.asarray(sr.ms2_normalized_intensities, dtype=np.float32).ravel()
                pr = float(sr.precursor_mz)
                npk = min(len(mz), len(it))
                if npk == 0 or pr <= 0: continue
                mz, it = mz[:npk], it[:npk]
                ok = (it > 0) & np.isfinite(mz) & np.isfinite(it) & (mz <= pr + 2.5)
                mz, it = mz[ok], it[ok]
                if len(mz) == 0: continue
                v3_rows.append({"mode": (-1 if isn else 1), "mz": mz.astype(np.float64), "it": it.astype(np.float64), "prec": pr})
                if isn: cn += 1
                else: cp += 1
                pb_l.append(np.full(len(mz), i, dtype=np.int64))
                pn_l.append(np.full(len(mz), isn, dtype=np.bool_))
                pm_l.append(mz); pp_l.append(np.full(len(mz), pr, dtype=np.float32))
                ps_l.append(np.sqrt(np.clip(it / max(float(it.max()), 1e-8), 0.0, 1.0)))
        ms_for_v3[m] = v3_rows; nsp.append(cp); nsn.append(cn)
        # long11[:24] deduped beam pool
        bs = []; seen = set()
        for s in ((bp_raw.get(m) or {}).get("ranked_both") or [])[:24]:
            if not s: continue
            kk, cc = metric_key(s), heavy_composition(s)
            if not kk or (kk, cc) in seen: continue
            seen.add((kk, cc)); bs.append((s, int(kk in tk and cc in tc)))
        c3_cands.append([_reg(x[0]) for x in bs])
        c3_truth.append([x[1] for x in bs])

    # Precompute packed Morgan-4096 for unique beam SMILES
    u_fp = np.zeros((len(smis), N_M4K), dtype=np.float16)
    for ii, s in enumerate(smis):
        ml = Chem.MolFromSmiles(s)
        if ml is not None: u_fp[ii] = mg_gen.GetFingerprintAsNumPy(ml).astype(np.float16)

    # Frozen CleanFP-4096 v3 (T=1.30) reference logits on the exact same fold-k!
    v3_p = V3_CKPT / f"clean_fp4096_fold{fk}_fp16.pt"
    v3_lg = None
    if v3_p.is_file():
        pm = cfi.predict_clean_fp4096_batch([v3_p], ms_for_v3, nm_map, mids, device=str(device))
        pa = np.clip(np.vstack([pm[m] for m in mids]), 1e-5, 1.0 - 1e-5)
        v3_lg = np.log(pa / (1.0 - pa)).astype(np.float32)

    t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, meta_sc = pack_peaks_topk_gpu(
        torch.from_numpy(np.concatenate(pb_l)).to(device),
        torch.from_numpy(np.concatenate(pn_l)).to(device),
        torch.from_numpy(np.concatenate(pm_l)).to(device),
        torch.from_numpy(np.concatenate(pp_l)).to(device),
        torch.from_numpy(np.concatenate(ps_l)).to(device),
        torch.tensor(nms, dtype=torch.float32, device=device),
        len(adf), max_peaks,
        torch.tensor(nsp, dtype=torch.int32, device=device),
        torch.tensor(nsn, dtype=torch.int32, device=device),
    )
    return {
        "t_mz": t_mz.cpu(), "t_nl": t_nl.cpu(), "t_ad": t_ad.cpu(), "t_sq": t_sq.cpu(),
        "t_ng": t_ng.cpu(), "t_vl": t_vl.cpu(), "nm": torch.tensor(nms, dtype=torch.float32),
        "meta_sc": meta_sc.cpu(), "y_true": torch.from_numpy(y_true),
        "tags": np.array(tags), "u_fp": torch.from_numpy(u_fp),
        "c3_cands": c3_cands, "c3_truth": c3_truth, "v3_lg": v3_lg,
    }


@torch.no_grad()
def _eval_peakfp(net: CleanPeakFPNet, ev: dict, device: torch.device) -> dict:
    net.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        lg_b, _, _ = net(
            ev["t_mz"].to(device), ev["t_nl"].to(device), ev["t_ad"].to(device),
            ev["t_sq"].to(device), ev["t_ng"].to(device), ev["t_vl"].to(device),
            ev["nm"].to(device), ev["meta_sc"].to(device),
        )
    lg = lg_b.float().clamp(-14.0, 14.0)
    yt = ev["y_true"].to(device)
    tags = ev["tags"]
    is_np = tags == "np250_host_aligned"; is_c3a = tags == "c3a_queries_aligned"
    best_T, best_bce = 1.0, 9.9
    for T in (1.0, 1.15, 1.30, 1.45):
        bv = float(F.binary_cross_entropy_with_logits(lg / T, yt).item())
        if bv < best_bce: best_bce, best_T = bv, T
    pt = torch.sigmoid(lg / best_T)
    cs = F.cosine_similarity(pt, yt, dim=-1).cpu().numpy()

    def _c3_mrr(w_mat: torch.Tensor):
        uf = ev["u_fp"].to(device)
        rr = np.zeros(len(tags))
        for i, (ci, ct) in enumerate(zip(ev["c3_cands"], ev["c3_truth"])):
            if not ci or not any(ct): continue
            sc = (uf[torch.tensor(ci, device=device)].float() @ w_mat[i]).cpu().numpy()
            oi = np.argsort(-sc, kind="stable")
            for rk, jj in enumerate(oi[:25], start=1):
                if ct[jj] == 1: rr[i] = 1.0 / rk; break
        return float(rr.mean()), float(rr[is_np].mean()), float(rr[is_c3a].mean())

    c3_a, c3_np, c3_c3a = _c3_mrr(lg / best_T)
    out = {
        "bce_t1": round(float(F.binary_cross_entropy_with_logits(lg, yt).item()), 5),
        "bce_best": round(best_bce, 5), "best_T": best_T, "lg_std": round(float(lg.std().item()), 3),
        "cos_all": round(float(cs.mean()), 4), "cos_np": round(float(cs[is_np].mean()), 4), "cos_c3a": round(float(cs[is_c3a].mean()), 4),
        "c3_all": round(c3_a, 4), "c3_np": round(c3_np, 4), "c3_c3a": round(c3_c3a, 4),
    }
    if ev["v3_lg"] is not None:
        vl = torch.from_numpy(ev["v3_lg"]).to(device)
        el = 0.5 * (lg / best_T) + 0.5 * vl
        pe = torch.sigmoid(el)
        cse = F.cosine_similarity(pe, yt, dim=-1).cpu().numpy()
        ec_a, ec_np, ec_c3 = _c3_mrr(el)
        vb = float(F.binary_cross_entropy_with_logits(vl, yt).item())
        eb = float(F.binary_cross_entropy_with_logits(el, yt).item())
        out["v3_bce"] = round(vb, 5); out["ens_bce"] = round(eb, 5)
        out["ens_cos"] = round(float(cse.mean()), 4); out["ens_cos_np"] = round(float(cse[is_np].mean()), 4)
        out["ens_c3_all"] = round(ec_a, 4); out["ens_c3_np"] = round(ec_np, 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--wd", type=float, default=1.5e-2)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--peak-drop", type=float, default=0.10)
    ap.add_argument("--w-cos", type=float, default=0.15)
    ap.add_argument("--w-mfp", type=float, default=0.25)
    ap.add_argument("--w-desc", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--fp-cache", type=Path, default=C7 / "extlib_v3_m4096_cache.npy")
    ap.add_argument("--mfp-cache", type=Path, default=C7 / "clean_isoclip/struct_multifp_7848.npz")
    ap.add_argument("--out-dir", type=Path, default=C7 / "clean_peakfp/v1")
    a = ap.parse_args()

    t0 = time.time()
    folds = [int(x) for x in a.folds.split(",") if x.strip()]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Quick self-test of integer-key GPU top-K peak packing (including empty mol & dual-polarity balance!)
    _pb = torch.tensor([0]*60 + [0]*60 + [2]*3, device=device)
    _pn = torch.tensor([False]*60 + [True]*60 + [True]*3, device=device)
    _pm = torch.linspace(50.0, 400.0, 123, device=device)
    _pp = torch.full((123,), 401.0, device=device)
    _ps = torch.cat([torch.linspace(0.9, 1.0, 60, device=device), torch.linspace(0.1, 0.2, 60, device=device), torch.tensor([0.5, 1.0, 0.2], device=device)])
    _tm, _, _, _ts, _tng, _tv, _ = pack_peaks_topk_gpu(_pb, _pn, _pm, _pp, _ps, torch.tensor([400.0, 300.0, 200.0], device=device), 3, 96, torch.tensor([1,0,0], device=device), torch.tensor([1,0,1], device=device))
    assert int(_tv[0].sum()) == 96 and int(_tng[0].sum()) == 48 and int(_tv[1].sum()) == 0 and int(_tv[2].sum()) == 3
    assert abs(float(_ts[2, 0]) - 1.0) < 1e-6
    print("[PeakFP] pack_peaks_topk_gpu self-test PASSED (dual-pol 48/48 balance + empty mol + sort order)", flush=True)

    # 1. Exact fold assignments + alias expansion + strict global/OOF bans
    ss = pd.read_parquet(DMITRII_PQ, columns=["inchikey14", "scorer_key", "fold_identity"])
    sk_to_fid: dict[str, int] = {}; aliases: dict[str, set[str]] = {}
    for ik_r, sk_r, fi_r in zip(ss["inchikey14"].tolist(), ss["scorer_key"].tolist(), ss["fold_identity"].tolist()):
        ik, sk = tic._norm_k(ik_r), tic._norm_k(sk_r); fi = int(fi_r)
        if ik: sk_to_fid[ik] = fi
        if sk: sk_to_fid[sk] = fi
        if ik and sk and ik != sk:
            aliases.setdefault(ik, set()).add(sk); aliases.setdefault(sk, set()).add(ik)
    del ss
    gban: set[str] = set(); oof_keys: dict[int, set[str]] = {}
    for fk in (0, 1, 3, 4):
        adf = pd.read_csv(PANELS / f"joint_oof_tims_f{fk}_answers.csv")
        ks = {tic._norm_k(x) for x in adf["v13_key"].dropna().tolist() if tic._norm_k(x)}
        for k_i in list(ks): ks.update(aliases.get(k_i, ()))
        oof_keys[fk] = ks
        ne = adf[adf["source_tag"].astype(str) != "train_enveda180_shifted_minus_e"]
        gban.update(tic._norm_k(x) for x in ne["v13_key"].dropna().tolist() if tic._norm_k(x))
    for k_i in list(gban): gban.update(aliases.get(k_i, ()))

    # 2. Load train.parquet + clean_extlib_v3 compact CSR spectra (0 BMDMS-NP hard assert!)
    st = pd.read_parquet(SW / "spectral_lib_trainonly/open_spectral_structs.parquet")
    tr_vks = st["v13_key"].astype(str).str.upper().str[:14].tolist()
    vk_to_gid = {k: i for i, k in enumerate(tr_vks)}
    fid_list = [int(sk_to_fid[k]) for k in tr_vks]
    gban_list = [k in gban for k in tr_vks]
    t1 = pd.read_parquet(TIER1_PQ, columns=["v13_key", "in_open_np"])
    np_keys = set(t1.loc[t1["in_open_np"] == 1, "v13_key"].astype(str).str.upper().str[:14]); del t1
    is_np_list = [k in np_keys for k in tr_vks]
    mass_list = st["exact_mass"].astype(np.float64).tolist()
    is_ext_only = [False] * len(tr_vks)

    z = np.load(SW / "spectral_lib_trainonly/open_spectral_index.npz", allow_pickle=False)
    m4k_tr = np.asarray(z["m4096_packed"], dtype=np.uint8)
    mz1, sq1, ptr1, pr1, md1, si1 = t3._compact_source_peaks(
        z["indptr"], z["mz_x10000"], z["p_u16"], z["prec"], z["mode"], z["ref_sidx"], min_peaks=2
    )
    del z

    ez = np.load(EXTLIB, allow_pickle=False)
    sb, sp_p = ez["source_bytes"].tobytes(), ez["source_ptr"]
    snames = [sb[sp_p[i]:sp_p[i + 1]].decode("utf-8", "ignore") for i in range(len(sp_p) - 1)]
    bmdms_ids = [i for i, s in enumerate(snames) if "bmdms" in s.lower() and "no_bmdms" not in s.lower()]
    assert int(sum((ez["source_id_u8"] == i).sum() for i in bmdms_ids)) == 0, "Forbidden BMDMS-NP present"

    e_sv = [x.decode("ascii", "ignore")[:14].upper() for x in ez["struct_v13"]]
    sm_b, sm_p = ez["smiles_bytes"].tobytes(), ez["smiles_ptr"]
    ext_map = np.empty(len(e_sv), dtype=np.int32)
    new_smis = []
    for i, vk in enumerate(e_sv):
        gid = vk_to_gid.get(vk)
        if gid is not None: ext_map[i] = gid
        else:
            gid = len(tr_vks); vk_to_gid[vk] = gid; tr_vks.append(vk); ext_map[i] = gid
            sm_s = sm_b[sm_p[i]:sm_p[i + 1]].decode("utf-8", "ignore")
            new_smis.append(sm_s)
            fv = sk_to_fid.get(vk, -1)
            if fv < 0:
                for al_k in aliases.get(vk, ()):
                    if al_k in sk_to_fid: fv = int(sk_to_fid[al_k]); break
            if fv < 0: fv = int(hashlib.sha1(vk.encode("ascii")).hexdigest()[:8], 16) % 5
            fid_list.append(int(fv))
            gban_list.append(bool(aliases.get(vk, {vk}).intersection(gban)))
            is_np_list.append(vk in np_keys)
            me = Chem.MolFromSmiles(sm_s) if sm_s else None
            mass_list.append(float(rdMolDescriptors.CalcExactMolWt(me)) if me is not None else 0.0)
            is_ext_only.append(True)

    if a.fp_cache.is_file():
        m_ext = np.load(a.fp_cache, allow_pickle=False)
        assert m_ext.shape == (len(new_smis), 512)
    else:
        mg_g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
        m_ext = np.zeros((len(new_smis), 512), dtype=np.uint8)
        for ii, sm_s in enumerate(new_smis):
            ml = Chem.MolFromSmiles(sm_s) if sm_s else None
            if ml is not None: m_ext[ii] = np.packbits(mg_g.GetFingerprintAsNumPy(ml), bitorder="big")
        np.save(a.fp_cache, m_ext)
    m4k_all = np.vstack([m4k_tr, m_ext]); del m4k_tr, m_ext, new_smis

    e_ref = ext_map[ez["struct_id_i32"]]
    mz2, sq2, ptr2, pr2, md2, si2 = t3._compact_source_peaks(
        ez["indptr_i64"], ez["mz_q_u32"], ez["it_q_u16"], ez["prec_f64"], ez["mode_i8"], e_ref, min_peaks=2
    )
    del ez

    n_st = len(tr_vks)
    cz = np.load(a.mfp_cache, allow_pickle=False)
    mfp_all = cz["fp_u8"]; ds_all = cz["ds_f16"]
    assert m4k_all.shape == (n_st, 512) and mfp_all.shape == (n_st, tic.MFP_BYTES)

    mz_all = np.concatenate([mz1, mz2]); sq_all = np.concatenate([sq1, sq2])
    len_all = np.concatenate([np.diff(ptr1).astype(np.int32), np.diff(ptr2).astype(np.int32)])
    pr_all = np.concatenate([pr1, pr2]); md_all = np.concatenate([md1, md2]); si_all = np.concatenate([si1, si2])
    ptr_all = np.zeros(len(len_all) + 1, dtype=np.int64); ptr_all[1:] = np.cumsum(len_all, dtype=np.int64)
    ord_sp = np.argsort(si_all, kind="mergesort")
    cnts_st = np.bincount(si_all, minlength=n_st).astype(np.int32)
    sp_ptr_np = np.zeros(n_st + 1, dtype=np.int64); sp_ptr_np[1:] = np.cumsum(cnts_st, dtype=np.int64)
    has_neg_all = np.zeros(n_st, dtype=np.bool_); np.logical_or.at(has_neg_all, si_all, md_all == -1)

    fid_arr = np.asarray(fid_list, dtype=np.int8); gban_arr = np.asarray(gban_list, dtype=np.bool_)
    is_np_arr = np.asarray(is_np_list, dtype=np.bool_); is_ext_arr = np.asarray(is_ext_only, dtype=np.bool_)
    mass_arr = np.asarray(mass_list, dtype=np.float64)

    mz_g = torch.from_numpy(mz_all).to(device); sq_g = torch.from_numpy(sq_all).to(device)
    ptr_g = torch.from_numpy(ptr_all).to(device); len_g = torch.from_numpy(len_all).to(device)
    pr_g = torch.from_numpy(pr_all).to(device); neg_g = torch.from_numpy(md_all == -1).to(device)
    sp_vals_g = torch.from_numpy(ord_sp.astype(np.int32)).to(device)
    sp_ptr_g = torch.from_numpy(sp_ptr_np).to(device); sp_cnt_g = torch.from_numpy(cnts_st).to(device)
    mass_g = torch.from_numpy(mass_arr.astype(np.float32)).to(device)
    m4k_g = torch.from_numpy(m4k_all).to(device); mfp_g = torch.from_numpy(mfp_all).to(device); ds_g = torch.from_numpy(ds_all).to(device)
    lut_g = t3._precompute_unpack_lut(device)

    bm4 = np.clip(np.unpackbits(m4k_all[::12], axis=1, bitorder="big").mean(axis=0).astype(np.float32), 1e-4, 1 - 1e-4)
    b_m4k = np.log(bm4 / (1 - bm4)).astype(np.float32)
    bmf = np.clip(np.unpackbits(mfp_all[::12], axis=1, bitorder="big")[:, :N_MFP].mean(axis=0).astype(np.float32), 1e-4, 1 - 1e-4)
    b_mfp = np.log(bmf / (1 - bmf)).astype(np.float32)
    print(f"[PeakFP] Resident on {device}: {n_st:,} structs, {len(pr_all):,} specs, {len(mz_all):,} peaks ({time.time()-t0:.1f}s)", flush=True)

    ev_cache = {fk: _build_eval_fold_m4k(fk, a.max_peaks, device) for fk in (0, 1, 3, 4) if fk in folds}
    print(f"[PeakFP] Built OOF eval caches for {sorted(ev_cache.keys())} ({time.time()-t0:.1f}s)", flush=True)

    def _gather(sidx: torch.Tensor):
        bs = sidx.numel()
        cnt = sp_cnt_g[sidx].clamp_min(1); max_k = cnt.clamp_max(8)
        k_draw = (torch.floor(torch.rand(bs, device=device) * max_k.float()).to(torch.int64) + 1)
        k_draw = torch.where(torch.rand(bs, device=device) < 0.55, torch.maximum(k_draw, cnt.clamp_max(5).to(torch.int64)), k_draw)
        slot = torch.arange(8, device=device).unsqueeze(0); vsl = slot < k_draw.unsqueeze(1)
        b_idx = torch.arange(bs, device=device).unsqueeze(1).expand(bs, 8)[vsl]
        s_base = sp_ptr_g[sidx].unsqueeze(1).expand(bs, 8)[vsl]
        c_exp = cnt.unsqueeze(1).expand(bs, 8)[vsl].float()
        r_start = torch.floor(torch.rand(bs, device=device) * cnt.float()).to(torch.int64).unsqueeze(1).expand(bs, 8)[vsl]
        sl_v = slot.expand(bs, 8)[vsl]
        sp_pos = s_base + torch.where(c_exp <= 8.0, (r_start + sl_v) % c_exp.to(torch.int64), torch.floor(torch.rand(b_idx.numel(), device=device) * c_exp).to(torch.int64))
        sp_id = sp_vals_g[sp_pos].to(torch.int64)

        sp_neg = neg_g[sp_id]
        hp = torch.zeros(bs, dtype=torch.bool, device=device); hn = torch.zeros(bs, dtype=torch.bool, device=device)
        hp.scatter_(0, b_idx[~sp_neg], True); hn.scatter_(0, b_idx[sp_neg], True)
        dual = hp & hn; up = torch.rand(bs, device=device)
        keep = ~((sp_neg & (dual & (up < 0.22))[b_idx]) | ((~sp_neg) & (dual & (up >= 0.22) & (up < 0.44))[b_idx]))
        sp_id = sp_id[keep]; b_idx = b_idx[keep]; sp_neg = sp_neg[keep]

        nsp = torch.bincount(b_idx[~sp_neg], minlength=bs).to(torch.int32)
        nsn = torch.bincount(b_idx[sp_neg], minlength=bs).to(torch.int32)
        nm_b = mass_g[sidx] * (1.0 + torch.randn(bs, device=device) * 2.5e-6)
        pk_lens = len_g[sp_id].to(torch.int64); pk_tot = int(pk_lens.sum().item())
        if pk_tot == 0:
            e_i = torch.empty(0, dtype=torch.int64, device=device); e_b = torch.empty(0, dtype=torch.bool, device=device); e_f = torch.empty(0, dtype=torch.float32, device=device)
            return (*pack_peaks_topk_gpu(e_i, e_b, e_f, e_f, e_f, nm_b, bs, a.max_peaks, nsp, nsn), nm_b)
        sp_starts = ptr_g[sp_id]
        out_starts = torch.zeros_like(pk_lens); out_starts[1:] = torch.cumsum(pk_lens[:-1], dim=0)
        rep = torch.repeat_interleave(torch.arange(sp_id.numel(), device=device), pk_lens)
        addr = sp_starts[rep] + (torch.arange(pk_tot, device=device) - out_starts[rep])
        p_mz = mz_g[addr] + torch.randn(pk_tot, device=device) * 0.0012
        p_sq = (sq_g[addr].float() * torch.exp(torch.randn(pk_tot, device=device) * 0.08)).clamp_(0.01, 1.5)
        p_pr = pr_g[sp_id][rep]; p_b = b_idx[rep]; p_n = sp_neg[rep]
        if a.peak_drop > 0.0:
            kp = (torch.rand(pk_tot, device=device) >= a.peak_drop) | (p_sq >= 0.90)
            p_b, p_n, p_mz, p_pr, p_sq = p_b[kp], p_n[kp], p_mz[kp], p_pr[kp], p_sq[kp]
        return (*pack_peaks_topk_gpu(p_b, p_n, p_mz, p_pr, p_sq, nm_b, bs, a.max_peaks, nsp, nsn), nm_b)

    rep_all = {}
    for fk in folds:
        tf0 = time.time()
        torch.manual_seed(20261209 + fk * 151); np.random.seed(20261209 + fk * 151)
        tr_mask = (fid_arr != fk) & (~gban_arr) & (cnts_st >= 1) & (mass_arr > 40.0)
        if fk in oof_keys:
            oks = oof_keys[fk]
            for ii in np.flatnonzero(tr_mask):
                if tr_vks[int(ii)] in oks: tr_mask[int(ii)] = False
        tr_idx = np.flatnonzero(tr_mask).astype(np.int32)
        w = np.ones(len(tr_idx), dtype=np.float64)
        w[is_np_arr[tr_idx]] *= 1.8; w[is_ext_arr[tr_idx]] *= 1.5
        w[has_neg_all[tr_idx]] *= 1.25; w[mass_arr[tr_idx] >= 400.0] *= 1.3
        cdf = np.cumsum(w / w.sum()); cdf[-1] = 1.0
        tr_g = torch.from_numpy(tr_idx).to(device, dtype=torch.int64)
        cdf_g = torch.from_numpy(cdf.astype(np.float32)).to(device)

        cfg = dict(d=a.d, n_layers=a.n_layers, n_heads=a.n_heads, max_peaks=a.max_peaks, dropout=a.dropout, with_aux_mfp=(a.w_mfp > 0))
        net = CleanPeakFPNet(**cfg).to(device)
        with torch.no_grad():
            net.m4k_head.bias.copy_(torch.from_numpy(b_m4k).to(device))
            if net.mfp_head is not None: net.mfp_head.bias.copy_(torch.from_numpy(b_mfp).to(device))
        n_par = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
        warm = 500
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm)))
        )
        print(f"\n[PeakFP] === Fold {fk} (n_tr={len(tr_idx):,}, params={n_par:,}, steps={a.steps}, bs={a.batch_size}, K={a.max_peaks}) ===", flush=True)
        best_bce = 9.9; best_sd = None; best_em = {}; last_em = {}
        ab = ac = am = 0.0; nl = 0; tw = time.time()

        for step in range(1, a.steps + 1):
            net.train()
            pos = torch.searchsorted(cdf_g, torch.rand(a.batch_size, device=device), right=True).clamp_max(len(tr_idx) - 1)
            sidx = tr_g[pos]
            t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, meta_sc, nm_b = _gather(sidx)
            y4 = lut_g[m4k_g[sidx].to(torch.long)].reshape(a.batch_size, N_M4K)
            yd = ds_g[sidx].float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg4, ds_o, lgm = net(t_mz, t_nl, t_ad, t_sq, t_ng, t_vl, nm_b, meta_sc)
            lg4_f = lg4.float().clamp(-16.0, 16.0)
            l_bce = F.binary_cross_entropy_with_logits(lg4_f, y4)
            l_cos = 1.0 - F.cosine_similarity(torch.sigmoid(lg4_f), y4, dim=-1, eps=1e-6).mean()
            l_ds = F.smooth_l1_loss(ds_o.float(), yd, beta=0.2)
            loss = l_bce + a.w_cos * l_cos + a.w_desc * l_ds
            if lgm is not None and a.w_mfp > 0:
                ym = lut_g[mfp_g[sidx].to(torch.long)].reshape(a.batch_size, tic.MFP_PAD)[:, :N_MFP]
                l_m = F.binary_cross_entropy_with_logits(lgm.float().clamp(-16.0, 16.0), ym)
                loss = loss + a.w_mfp * l_m; am += float(l_m.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step(); sched.step()
            ab += float(l_bce.item()); ac += float(l_cos.item()); nl += 1

            if step % a.eval_every == 0 or step == a.steps:
                dt = max(1e-6, time.time() - tw); sps = nl / dt
                print(f"  f{fk} step={step:5d}/{a.steps} | bce4k={ab/nl:.5f} cos_l={ac/nl:.4f} mfp={am/nl:.5f} | {sps:.2f} st/s ({sps*a.batch_size:,.0f} mols/s)", flush=True)
                ab = ac = am = 0.0; nl = 0; tw = time.time()
                if fk in ev_cache:
                    em = _eval_peakfp(net, ev_cache[fk], device); last_em = em
                    es = f" | ENS_w_v3 bce={em['ens_bce']:.5f}(v3={em['v3_bce']:.5f}) cos={em['ens_cos']:.4f}(np={em['ens_cos_np']:.4f}) c3={em['ens_c3_all']:.4f}(np={em['ens_c3_np']:.4f})" if "ens_bce" in em else ""
                    print(f"    [OOF f{fk}] bce={em['bce_best']:.5f}(T={em['best_T']:.2f}) cos={em['cos_all']:.4f}(np={em['cos_np']:.4f} c3a={em['cos_c3a']:.4f}) c3={em['c3_all']:.4f}(np={em['c3_np']:.4f}){es}", flush=True)
                    if em["bce_best"] < best_bce:
                        best_bce = em["bce_best"]; best_em = dict(em, step=step)
                        best_sd = {k: v.detach().half().cpu() for k, v in net.state_dict().items()}

        last_sd = {k: v.detach().half().cpu() for k, v in net.state_dict().items()}
        if best_sd is None: best_sd = last_sd; best_em = {"step": a.steps}
        torch.save({"schema": "clean_peakfp.v1", "fold": fk, "step": a.steps, "cfg": cfg, "metrics": last_em, "state_dict": last_sd}, a.out_dir / f"clean_peakfp_fold{fk}_last_fp16.pt")
        torch.save({"schema": "clean_peakfp.v1", "fold": fk, "step": best_em.get("step", a.steps), "cfg": cfg, "metrics": best_em, "state_dict": best_sd}, a.out_dir / f"clean_peakfp_fold{fk}_best_fp16.pt")
        rep_all[f"f{fk}"] = {"elapsed_s": round(time.time() - tf0, 1), "last": last_em, "best": best_em}
        print(f"  [PeakFP] fold {fk} saved in {(time.time()-tf0)/60:.2f} min", flush=True)
        del net, opt, sched, best_sd, last_sd; torch.cuda.empty_cache()

    (a.out_dir / "train_summary.json").write_text(json.dumps({"schema": "clean_peakfp.v1", "elapsed_min": round((time.time() - t0) / 60, 2), "folds": rep_all}, indent=2) + "\n")
    print(f"PEAKFP_V1_ALL_DONE in {(time.time()-t0)/60:.2f} min -> {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
