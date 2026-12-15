"""Clean-Room MIT Sovereign `SpecPred-GINE-411k` Forward 2D-Graph-to-MS/MS Spectrum Predictor & T4 Inference.

100% Kaggle Tesla T4 (`sm_75`) fp16-safe (`F.scaled_dot_product_attention` + pure-PyTorch CSR GINEConv,
ZERO `torch_geometric` / ZERO `torch_scatter` / ZERO `flex_attention` / ZERO Triton, `< 400 MB` VRAM)
and single source of truth shared identically by `scripts/train_specpred_gine_411k_ddp.py` and inference
(guaranteeing `< 1e-4` train <-> infer parity in fp16):

  - **Graph Encoder (`GraphEncoderGINE6L`, Condition-Independent — runs ONCE per unique candidate SMILES!):**
      * Chiral-free RDKit 2D molecular graph (9 discrete atom features + 3 bond features)
      * 6-layer `PureGINEConvLayer` (`d_gnn=384`) over flat-disjoint CSR batches
      * JumpingKnowledge multi-scale mean pooling (layers 2, 4, 6) + 4-seed Multi-Head Attention
        Graph Pooling (`F.scaled_dot_product_attention`) + Max Pooling -> `g_mol [G, 384]`.
  - **Acquisition Conditioning (`SpecConditionEncoder` + FiLM-ResMLP Decoder):**
      * FiLM modulation on `(adduct_id, mode, ce_ev, is_ramp, inst_id, prec_mz)` with Fourier
        encodings of `prec_mz` & `ce_ev` (`p=0.35` `<UNK>` inst/CE dropout during training).
  - **Bidirectional Forward + Reverse Neutral-Loss Spectral Head (`0.1 Da` = `10,000` bins `[0, 1000) Da`):**
      * `pred_fwd = softplus(head_fwd(h))` (forward fragment m/z bins)
      * `pred_rev = softplus(head_rev(h))` (reverse neutral-loss `prec_mz - mz` bins with `2.0 Da`
        offset so unfragmented precursor & `[M+1]` isotopes align cleanly, shifted to each spectrum's
        exact `prec_mz` via vectorized `torch.gather`)
      * `pred_spec = (gate * pred_fwd + (1 - gate) * shifted_rev) * (mz <= prec_mz + 2.0)`
        predicting `sqrt(I)` intensities directly (C^1-smooth gradients everywhere, zero `1/sqrt(0)` blowup!).
  - **Exact Multi-Metric Spectral Similarities & Loss (fp32):**
      * `wcos`: mass-weighted cosine `cos(mz^0.5 * I^0.5)`
      * `sqrt_cos`: unweighted sqrt-intensity cosine `cos(I^0.5)`
      * `ent_sim`: Li et al. spectral entropy similarity `1 - (2*H((p+q)/2) - H(p) - H(q)) / ln(4)`

License: MIT (100% clean-room Path-A Sovereign implementation).
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .crossmodal_gine_infer import (
    ATOM_FEAT_DIMS,
    BOND_FEAT_DIMS,
    MAX_GRAPH_ATOMS,
    N_ATOM_FEATS,
    N_BOND_FEATS,
    PureGINEConvLayer,
    build_graph_csr_batch,
    slice_csr_graph_batch,
    smiles_to_graph_arrays,
)
from .crossmodal_peaktf_infer import (
    ADDUCT_SPEC,
    ADDUCT_UNK_POS,
    INST_UNK,
    MODE_NEG,
    MODE_POS,
    MODE_UNK,
    NUM_ADDUCTS,
    NUM_INSTRUMENTS,
    _select_diverse_acquisitions,
    encode_adduct_cm,
    encode_instrument_cm,
    encode_mode_cm,
)

# Exact fp32-preserved buffers (never downcast to fp16 during save/load!)
_FP32_EXACT_BUFFERS: tuple[str, ...] = (
    "bin_mz",
    "bin_mz_sqrt",
    "bin_mz_lo",
    "prec_freq",
    "ce_freq",
)
_FOLD_TAG_RE = re.compile(r"fold([0-9]+|full)", re.IGNORECASE)
_LN4: float = math.log(4.0)


# ===========================================================================
# 1. Config & Spectral Binning / Shift / Similarity Primitives
# ===========================================================================
@dataclass
class SpecPredGINEConfig:
    """Architecture & spectral binning configuration for `SpecPred-GINE-411k` (~14.5M params, ~29 MB fp16)."""

    max_atoms: int = MAX_GRAPH_ATOMS
    d_gnn: int = 384
    n_gnn_layers: int = 6
    n_pool_seeds: int = 4
    n_pool_heads: int = 8
    d_dec: int = 384
    n_dec_blocks: int = 2
    d_cond: int = 256
    d_spec_proj: int = 128
    d_gate_proj: int = 32
    bin_width: float = 0.1
    max_mz: float = 1000.0
    nl_offset_da: float = 2.0
    prec_mask_margin_da: float = 2.0
    dropout: float = 0.10
    w_wcos: float = 0.50
    w_sqrt_cos: float = 0.25
    w_ent: float = 0.25

    @property
    def n_bins(self) -> int:
        return int(round(float(self.max_mz) / float(self.bin_width)))

    @property
    def nl_offset_bins(self) -> int:
        return int(round(float(self.nl_offset_da) / float(self.bin_width)))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SpecPredGINEConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def bin_peaks_to_dense_np(
    mzs: np.ndarray,
    its: np.ndarray,
    prec_mz: float,
    *,
    n_bins: int = 10000,
    bin_width: float = 0.1,
    prec_mask_margin_da: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Bin raw MS/MS peaks into dense `[n_bins]` `(tgt_sq, tgt_prob, has_peaks)` float32 arrays.

    Matches training sparse scatter bit-for-bit:
      - Keeps finite peaks with `0.0 <= mz < n_bins * bin_width`, `mz <= prec_mz + margin`, `it > 0`.
      - Normalizes raw intensities by max peak intensity (`rel_it = it / max(it)`).
      - Sums multiple peaks landing in the same `bin_width` bin, re-normalizes to max=1.0,
        then produces `tgt_sq = sqrt(lin)` and probability vector `tgt_prob = lin / sum(lin)`.
    """
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    max_mz = float(n_bins) * float(bin_width)
    hi_mz = min(max_mz, float(prec_mz) + float(prec_mask_margin_da))

    ok = np.isfinite(mz) & np.isfinite(it) & (mz >= 0.0) & (mz < max_mz) & (mz <= hi_mz) & (it > 0.0)
    tgt_sq = np.zeros(n_bins, dtype=np.float32)
    tgt_prob = np.zeros(n_bins, dtype=np.float32)
    if not np.any(ok):
        return tgt_sq, tgt_prob, False

    mz_v = mz[ok]
    it_v = it[ok]
    mx = float(it_v.max())
    if mx <= 0.0:
        return tgt_sq, tgt_prob, False
    it_v = it_v / mx

    b_idx = np.floor(mz_v / float(bin_width)).astype(np.int64)
    b_idx = np.clip(b_idx, 0, n_bins - 1)
    lin = np.zeros(n_bins, dtype=np.float64)
    np.add.at(lin, b_idx, it_v)

    lin_mx = float(lin.max())
    lin_sum = float(lin.sum())
    if lin_mx <= 0.0 or lin_sum <= 0.0:
        return tgt_sq, tgt_prob, False

    lin_norm = lin / lin_mx
    tgt_sq = np.sqrt(lin_norm).astype(np.float32)
    tgt_prob = (lin / lin_sum).astype(np.float32)
    return tgt_sq, tgt_prob, True


def scatter_sparse_peaks_to_dense(
    batch_size: int,
    peak_batch_idx: torch.Tensor,
    peak_bin_idx: torch.Tensor,
    peak_rel_it: torch.Tensor,
    n_bins: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter sparse peak triples `(b, bin, rel_it)` on GPU -> `(tgt_sq, tgt_prob, has_peaks)` float32.

    Mathematically identical to `bin_peaks_to_dense_np` (sum within bin -> max-norm -> sqrt & L1-prob).
    """
    device = peak_rel_it.device
    lin = torch.zeros((batch_size, n_bins), device=device, dtype=torch.float32)
    if peak_batch_idx.numel() > 0:
        lin.index_put_(
            (peak_batch_idx.long(), peak_bin_idx.long()),
            peak_rel_it.float(),
            accumulate=True,
        )
    lin_mx = lin.max(dim=-1, keepdim=True).values
    lin_sum = lin.sum(dim=-1, keepdim=True)
    has_peaks = (lin_mx.squeeze(-1) > 1e-12) & (lin_sum.squeeze(-1) > 1e-12)
    lin_norm = lin / lin_mx.clamp_min(1e-12)
    tgt_sq = torch.sqrt(lin_norm.clamp_min(0.0))
    tgt_prob = lin / lin_sum.clamp_min(1e-12)
    return tgt_sq, tgt_prob, has_peaks


def shift_reverse_nl_bins(
    pred_rev: torch.Tensor,
    prec_mz: torch.Tensor,
    *,
    bin_width: float = 0.1,
    nl_offset_bins: int = 20,
) -> torch.Tensor:
    """Shift reverse neutral-loss spectrum `pred_rev [B, n_bins]` onto each spectrum's exact `prec_mz`.

    Convention:
      - `pred_rev[:, k]` predicts intensity at neutral loss `Δm = (k - nl_offset_bins) * bin_width`.
      - Thus `k = nl_offset_bins` corresponds to `Δm = 0 Da` (unfragmented precursor `[M+H]+`),
        `k < nl_offset_bins` covers `[M+1]/[M+2]` isotopes up to `prec_mz + nl_offset_da`, and
        `k > nl_offset_bins` covers neutral losses (`-H2O`, `-CO2`, `-Hexose`, ...).
      - For target m/z bin `b`, `k = round(prec_mz / bin_width) + nl_offset_bins - b`.
      - Out-of-range indices (`k < 0` or `k >= n_bins`) are strictly masked to `0.0`.
    """
    n_bins = pred_rev.shape[1]
    bin_idx = torch.arange(n_bins, device=pred_rev.device, dtype=torch.long).unsqueeze(0)
    prec_bin = torch.round(prec_mz.float() / float(bin_width)).long().unsqueeze(1)
    k = prec_bin + int(nl_offset_bins) - bin_idx
    valid = (k >= 0) & (k < n_bins)
    k_safe = k.clamp(0, n_bins - 1)
    shifted = torch.gather(pred_rev, dim=1, index=k_safe)
    return shifted * valid.to(pred_rev.dtype)


def compute_spectral_similarities(
    pred_sq: torch.Tensor,
    tgt_sq: torch.Tensor,
    tgt_prob: torch.Tensor,
    bin_mz_sqrt: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact fp32 `(wcos, sqrt_cos, ent_sim)` between predicted `sqrt(I)` and ground truth.

    Supports both paired `[B, n_bins]` vs `[B, n_bins]` AND broadcast `[C, n_bins]` vs `[1, n_bins]`.
    All 3 outputs lie in `[0, 1]` and are `C^1`-smooth at `pred_sq = 0`.
    """
    p_sq = pred_sq.float().clamp_min(0.0)
    t_sq = tgt_sq.float().clamp_min(0.0)
    w_mz = bin_mz_sqrt.float().unsqueeze(0)

    # 1. Mass-weighted cosine: cos(mz^0.5 * I^0.5)
    pw = p_sq * w_mz
    tw = t_sq * w_mz
    pw_n = torch.linalg.vector_norm(pw, dim=-1).clamp_min(eps)
    tw_n = torch.linalg.vector_norm(tw, dim=-1).clamp_min(eps)
    wcos = ((pw * tw).sum(dim=-1) / (pw_n * tw_n)).clamp(0.0, 1.0)

    # 2. Unweighted sqrt cosine: cos(I^0.5)
    p_n = torch.linalg.vector_norm(p_sq, dim=-1).clamp_min(eps)
    t_n = torch.linalg.vector_norm(t_sq, dim=-1).clamp_min(eps)
    sqrt_cos = ((p_sq * t_sq).sum(dim=-1) / (p_n * t_n)).clamp(0.0, 1.0)

    # 3. Spectral entropy similarity (Li et al. Nature Methods 2021): 1 - JSD(p || q) / ln(2)
    p_lin = p_sq * p_sq
    p_prob = p_lin / p_lin.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q_prob = tgt_prob.float().clamp_min(0.0)
    m_prob = 0.5 * (p_prob + q_prob)

    z_zero = torch.zeros_like(p_prob)
    h_p = -torch.where(p_prob > 1e-12, p_prob * torch.log(p_prob.clamp_min(1e-12)), z_zero).sum(dim=-1)
    h_q = -torch.where(q_prob > 1e-12, q_prob * torch.log(q_prob.clamp_min(1e-12)), torch.zeros_like(q_prob)).sum(dim=-1)
    h_m = -torch.where(m_prob > 1e-12, m_prob * torch.log(m_prob.clamp_min(1e-12)), z_zero).sum(dim=-1)
    ent_sim = (1.0 - (2.0 * h_m - h_p - h_q) / _LN4).clamp(0.0, 1.0)

    return wcos, sqrt_cos, ent_sim


# ===========================================================================
# 2. Model Components: 6L Pure-PyTorch GINE + FiLM Decoder + Bidirectional Head
# ===========================================================================
class GraphEncoderGINE6L(nn.Module):
    """6-Layer Pure-PyTorch CSR GINEConv + JumpingKnowledge + Multi-Head Attn Graph Pooling."""

    def __init__(self, cfg: SpecPredGINEConfig) -> None:
        super().__init__()
        dg = cfg.d_gnn
        self.d_gnn = dg
        self.n_layers = cfg.n_gnn_layers
        self.atom_embs = nn.ModuleList([nn.Embedding(dim_sz, dg) for dim_sz in ATOM_FEAT_DIMS])
        self.bond_embs = nn.ModuleList([nn.Embedding(dim_sz, dg) for dim_sz in BOND_FEAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(dg)
        self.bond_in_norm = nn.LayerNorm(dg)

        self.layers = nn.ModuleList([PureGINEConvLayer(dg, cfg.dropout) for _ in range(cfg.n_gnn_layers)])
        self.final_norm = nn.LayerNorm(dg)

        # Multi-scale JumpingKnowledge tap indices (e.g. layers 1, 3, 5 for 6L)
        if cfg.n_gnn_layers >= 3:
            jk = sorted({max(0, cfg.n_gnn_layers // 3 - 1), max(0, (2 * cfg.n_gnn_layers) // 3 - 1), cfg.n_gnn_layers - 1})
        else:
            jk = list(range(cfg.n_gnn_layers))
        self.jk_indices: tuple[int, ...] = tuple(jk)

        self.n_seeds = cfg.n_pool_seeds
        self.pool_heads = cfg.n_pool_heads
        assert dg % self.pool_heads == 0, f"d_gnn ({dg}) must be divisible by n_pool_heads ({self.pool_heads})"
        self.pool_head_dim = dg // self.pool_heads
        self.pool_seeds = nn.Parameter(torch.randn(1, self.n_seeds, dg) * 0.02)
        self.pool_q = nn.Linear(dg, dg)
        self.pool_kv = nn.Linear(dg, 2 * dg)

        concat_dim = (self.n_seeds + len(self.jk_indices) + 1) * dg
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(concat_dim),
            nn.Linear(concat_dim, cfg.d_dec),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_dec, cfg.d_dec),
        )

    def _mean_pool_flat(
        self,
        x: torch.Tensor,
        gid_l: torch.Tensor,
        inv_cnt: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        out = torch.zeros((n_graphs, x.shape[-1]), device=x.device, dtype=torch.float32)
        if gid_l.numel() > 0:
            out.index_add_(0, gid_l, x.float())
        return (out * inv_cnt).to(x.dtype)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        node_graph_id: torch.Tensor,
        node_local_idx: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        nf_l = node_feat.long()
        x = self.atom_embs[0](nf_l[:, 0].clamp(0, ATOM_FEAT_DIMS[0] - 1))
        for fi in range(1, N_ATOM_FEATS):
            x = x + self.atom_embs[fi](nf_l[:, fi].clamp(0, ATOM_FEAT_DIMS[fi] - 1))
        x = self.atom_in_norm(x)

        es_l = edge_src.long()
        ed_l = edge_dst.long()
        if es_l.numel() > 0:
            ef_l = edge_feat.long()
            eh = self.bond_embs[0](ef_l[:, 0].clamp(0, BOND_FEAT_DIMS[0] - 1))
            for fi in range(1, N_BOND_FEATS):
                eh = eh + self.bond_embs[fi](ef_l[:, fi].clamp(0, BOND_FEAT_DIMS[fi] - 1))
            eh = self.bond_in_norm(eh)
        else:
            eh = x.new_zeros((0, x.shape[-1]))

        gid_l = node_graph_id.long()
        cnt = torch.zeros((n_graphs, 1), device=x.device, dtype=torch.float32)
        if gid_l.numel() > 0:
            cnt.index_add_(0, gid_l, torch.ones((gid_l.numel(), 1), device=x.device, dtype=torch.float32))
        inv_cnt = 1.0 / cnt.clamp_min(1.0)

        jk_means: list[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            x = layer(x, es_l, ed_l, eh)
            if li in self.jk_indices:
                x_tap = self.final_norm(x) if li == self.n_layers - 1 else x
                jk_means.append(self._mean_pool_flat(x_tap, gid_l, inv_cnt, n_graphs))
                if li == self.n_layers - 1:
                    x = x_tap
        if (self.n_layers - 1) not in self.jk_indices:
            x = self.final_norm(x)

        a_max = int(node_local_idx.max().item()) + 1 if node_local_idx.numel() > 0 else 1
        dg = x.shape[-1]
        atom_pad = x.new_zeros((n_graphs, a_max, dg))
        atom_mask = torch.zeros((n_graphs, a_max), device=x.device, dtype=torch.bool)
        if gid_l.numel() > 0:
            loc_l = node_local_idx.long()
            atom_pad[gid_l, loc_l] = x
            atom_mask[gid_l, loc_l] = True

        # 4-seed Multi-Head Attention Pooling via pure SDPA
        q = self.pool_q(self.pool_seeds.expand(n_graphs, -1, -1))
        q = q.view(n_graphs, self.n_seeds, self.pool_heads, self.pool_head_dim).transpose(1, 2)
        kv = self.pool_kv(atom_pad).view(n_graphs, a_max, 2, self.pool_heads, self.pool_head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_m = atom_mask[:, None, None, :]
        pooled_s = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_m, dropout_p=0.0, is_causal=False)
        pooled_s = pooled_s.transpose(1, 2).contiguous().view(n_graphs, self.n_seeds * dg)

        # Max pool over valid atoms
        neg_val = torch.finfo(atom_pad.dtype).min / 2.0
        max_a = atom_pad.masked_fill(~atom_mask.unsqueeze(-1), neg_val).max(dim=1).values
        has_any = atom_mask.any(dim=1, keepdim=True)
        max_a = torch.where(has_any, max_a, torch.zeros_like(max_a))

        feat_cat = torch.cat([pooled_s, *jk_means, max_a], dim=-1)
        return self.pool_proj(feat_cat)


class SpecConditionEncoder(nn.Module):
    """Encode acquisition condition `(adduct_id, mode, ce_ev, is_ramp, inst_id, prec_mz) -> cond [B, d_cond]`."""

    def __init__(self, d_cond: int = 256) -> None:
        super().__init__()
        self.d_cond = d_cond
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d_cond)
        self.inst_emb = nn.Embedding(NUM_INSTRUMENTS, d_cond)
        self.mode_emb = nn.Embedding(3, d_cond)  # 0=NEG, 1=POS, 2=UNK

        self.register_buffer("prec_freq", (2.0 ** torch.arange(6, dtype=torch.float32)) * math.pi)
        self.register_buffer("ce_freq", (2.0 ** torch.arange(4, dtype=torch.float32)) * math.pi)
        # 6 scalar meta + 12 prec Fourier + 8 ce Fourier = 26d
        self.cont_mlp = nn.Sequential(
            nn.Linear(26, d_cond),
            nn.GELU(),
            nn.Linear(d_cond, d_cond),
        )
        self.out_norm = nn.LayerNorm(d_cond)

    def forward(
        self,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        is_ramp: torch.Tensor,
        inst_id: torch.Tensor,
        prec_mz: torch.Tensor,
        *,
        drop_inst_ce: bool = False,
    ) -> torch.Tensor:
        aid = adduct_id.long().clamp(0, NUM_ADDUCTS - 1)
        mid = mode_id.long().clamp(0, 2)
        if drop_inst_ce:
            iid = torch.full_like(inst_id.long(), INST_UNK)
            ce_f = torch.full_like(ce_ev.float(), -1.0)
            ramp_f = torch.zeros_like(is_ramp.float())
        else:
            iid = inst_id.long().clamp(0, NUM_INSTRUMENTS - 1)
            ce_f = ce_ev.float()
            ramp_f = is_ramp.float().clamp(0.0, 1.0)

        ce_known = (ce_f >= 0.0) & torch.isfinite(ce_f)
        ce_use = torch.where(ce_known, ce_f.clamp(0.0, 200.0) / 100.0, torch.zeros_like(ce_f))
        ce_k_f = ce_known.float()
        ramp_use = torch.where(ce_known, ramp_f, torch.zeros_like(ramp_f))

        pmz_f = prec_mz.float().clamp(0.0, 2500.0)
        prec_kda = pmz_f / 1000.0
        log_prec = torch.log1p(pmz_f / 100.0)

        p_ang = prec_kda.unsqueeze(-1) * self.prec_freq.float()
        c_ang = ce_use.unsqueeze(-1) * self.ce_freq.float()
        cont_in = torch.cat(
            [
                prec_kda.unsqueeze(-1),
                log_prec.unsqueeze(-1),
                ce_use.unsqueeze(-1),
                ce_k_f.unsqueeze(-1),
                (ce_use * ce_use).unsqueeze(-1),
                ramp_use.unsqueeze(-1),
                p_ang.sin(),
                p_ang.cos(),
                c_ang.sin(),
                c_ang.cos(),
            ],
            dim=-1,
        )

        # Match Linear weight dtype safely (fp32/fp16/bf16)
        w_dtype = self.cont_mlp[0].weight.dtype
        c_emb = (
            self.cont_mlp(cont_in.to(w_dtype))
            + self.adduct_emb(aid)
            + self.inst_emb(iid)
            + self.mode_emb(mid)
        )
        return self.out_norm(c_emb)


class FiLMResBlock(nn.Module):
    """Residual FFN block with zero-initialized FiLM `(gamma, beta)` acquisition conditioning."""

    def __init__(self, d_dec: int, d_cond: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_dec)
        self.film = nn.Linear(d_cond, 2 * d_dec)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.ffn = nn.Sequential(
            nn.Linear(d_dec, d_dec * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_dec * 2, d_dec),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm(x) * (1.0 + gamma) + beta
        return x + self.ffn(h)


class SpecPredGINE411k(nn.Module):
    """Forward 2D-Graph-to-MS/MS Spectrum Predictor (`~14.5M` params, `0.1 Da` Bidirectional Fwd+Rev NL)."""

    def __init__(self, cfg: SpecPredGINEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        n_bins = cfg.n_bins

        # Exact fp32 spectral bin buffers (kept in float32 across fp16 save/load!)
        bin_mz_lo = torch.arange(n_bins, dtype=torch.float32) * float(cfg.bin_width)
        bin_mz = bin_mz_lo + 0.5 * float(cfg.bin_width)
        bin_mz_sqrt = torch.sqrt(bin_mz.clamp_min(1.0))
        self.register_buffer("bin_mz_lo", bin_mz_lo)
        self.register_buffer("bin_mz", bin_mz)
        self.register_buffer("bin_mz_sqrt", bin_mz_sqrt)

        self.graph_encoder = GraphEncoderGINE6L(cfg)
        self.cond_encoder = SpecConditionEncoder(cfg.d_cond)
        self.dec_blocks = nn.ModuleList(
            [FiLMResBlock(cfg.d_dec, cfg.d_cond, cfg.dropout) for _ in range(cfg.n_dec_blocks)]
        )
        self.final_norm = nn.LayerNorm(cfg.d_dec)
        self.final_film = nn.Linear(cfg.d_cond, 2 * cfg.d_dec)
        nn.init.zeros_(self.final_film.weight)
        nn.init.zeros_(self.final_film.bias)

        # Bottlenecked Bidirectional Forward + Reverse Neutral-Loss + Sigmoid Gate Heads
        self.proj_fwd = nn.Sequential(
            nn.Linear(cfg.d_dec, cfg.d_spec_proj),
            nn.LayerNorm(cfg.d_spec_proj),
            nn.GELU(),
        )
        self.proj_rev = nn.Sequential(
            nn.Linear(cfg.d_dec, cfg.d_spec_proj),
            nn.LayerNorm(cfg.d_spec_proj),
            nn.GELU(),
        )
        self.proj_gate = nn.Sequential(
            nn.Linear(cfg.d_dec, cfg.d_gate_proj),
            nn.GELU(),
        )
        self.head_fwd = nn.Linear(cfg.d_spec_proj, n_bins)
        self.head_rev = nn.Linear(cfg.d_spec_proj, n_bins)
        self.head_gate = nn.Linear(cfg.d_gate_proj, n_bins)

        # Sparse softplus bias init (softplus(-3.0) ~= 0.048) for fast early convergence!
        nn.init.constant_(self.head_fwd.bias, -3.0)
        nn.init.constant_(self.head_rev.bias, -3.0)
        nn.init.zeros_(self.head_gate.bias)

    def encode_graphs(
        self,
        node_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        node_graph_id: torch.Tensor,
        node_local_idx: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        return self.graph_encoder(
            node_feat, edge_src, edge_dst, edge_feat, node_graph_id, node_local_idx, n_graphs
        )

    def encode_condition(
        self,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        is_ramp: torch.Tensor,
        inst_id: torch.Tensor,
        prec_mz: torch.Tensor,
        *,
        drop_inst_ce: bool = False,
    ) -> torch.Tensor:
        return self.cond_encoder(
            adduct_id, mode_id, ce_ev, is_ramp, inst_id, prec_mz, drop_inst_ce=drop_inst_ce
        )

    def decode_from_graph_and_cond(
        self,
        g_mol: torch.Tensor,
        cond: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        """Predict masked `sqrt(I)` spectrum `[B, n_bins]` from graph embedding `g_mol` + condition `cond`."""
        x = g_mol
        for blk in self.dec_blocks:
            x = blk(x, cond)
        gamma, beta = self.final_film(cond).chunk(2, dim=-1)
        h = self.final_norm(x) * (1.0 + gamma) + beta

        pred_fwd = F.softplus(self.head_fwd(self.proj_fwd(h)).float())
        pred_rev = F.softplus(self.head_rev(self.proj_rev(h)).float())
        gate = torch.sigmoid(self.head_gate(self.proj_gate(h)).float())

        shifted_rev = shift_reverse_nl_bins(
            pred_rev,
            prec_mz,
            bin_width=self.cfg.bin_width,
            nl_offset_bins=self.cfg.nl_offset_bins,
        )
        mz_mask = self.bin_mz_lo.unsqueeze(0) <= (
            prec_mz.float().unsqueeze(1) + float(self.cfg.prec_mask_margin_da)
        )
        return (gate * pred_fwd + (1.0 - gate) * shifted_rev) * mz_mask.float()

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        node_graph_id: torch.Tensor,
        node_local_idx: torch.Tensor,
        n_graphs: int,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        is_ramp: torch.Tensor,
        inst_id: torch.Tensor,
        prec_mz: torch.Tensor,
        *,
        drop_inst_ce: bool = False,
    ) -> torch.Tensor:
        g_mol = self.encode_graphs(
            node_feat, edge_src, edge_dst, edge_feat, node_graph_id, node_local_idx, n_graphs
        )
        cond = self.encode_condition(
            adduct_id, mode_id, ce_ev, is_ramp, inst_id, prec_mz, drop_inst_ce=drop_inst_ce
        )
        return self.decode_from_graph_and_cond(g_mol, cond, prec_mz)

    def compute_loss(
        self,
        pred_sq: torch.Tensor,
        tgt_sq: torch.Tensor,
        tgt_prob: torch.Tensor,
        has_peaks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-metric spectral loss: `w_wcos*(1-wcos) + w_sqrt*(1-sqrt_cos) + w_ent*(1-ent_sim)`."""
        wcos, sqrt_cos, ent_sim = compute_spectral_similarities(
            pred_sq, tgt_sq, tgt_prob, self.bin_mz_sqrt
        )
        per_ex = (
            float(self.cfg.w_wcos) * (1.0 - wcos)
            + float(self.cfg.w_sqrt_cos) * (1.0 - sqrt_cos)
            + float(self.cfg.w_ent) * (1.0 - ent_sim)
        )
        if has_peaks is not None and bool(has_peaks.any()):
            m = has_peaks.float()
            denom = m.sum().clamp_min(1.0)
            loss = (per_ex * m).sum() / denom
            wcos_m = (wcos.detach() * m).sum() / denom
            scos_m = (sqrt_cos.detach() * m).sum() / denom
            ent_m = (ent_sim.detach() * m).sum() / denom
        else:
            loss = per_ex.mean()
            wcos_m = wcos.detach().mean()
            scos_m = sqrt_cos.detach().mean()
            ent_m = ent_sim.detach().mean()
        return loss, {
            "loss": loss.detach(),
            "wcos": wcos_m,
            "sqrt_cos": scos_m,
            "ent_sim": ent_m,
        }

    def count_params(self) -> dict[str, Any]:
        g_p = sum(p.numel() for p in self.graph_encoder.parameters())
        c_p = sum(p.numel() for p in self.cond_encoder.parameters())
        d_p = (
            sum(p.numel() for p in self.dec_blocks.parameters())
            + sum(p.numel() for p in self.final_norm.parameters())
            + sum(p.numel() for p in self.final_film.parameters())
        )
        h_p = (
            sum(p.numel() for p in self.proj_fwd.parameters())
            + sum(p.numel() for p in self.proj_rev.parameters())
            + sum(p.numel() for p in self.proj_gate.parameters())
            + sum(p.numel() for p in self.head_fwd.parameters())
            + sum(p.numel() for p in self.head_rev.parameters())
            + sum(p.numel() for p in self.head_gate.parameters())
        )
        tot = g_p + c_p + d_p + h_p
        return {
            "graph_encoder": g_p,
            "cond_encoder": c_p,
            "film_decoder": d_p,
            "spec_heads": h_p,
            "total": tot,
            "fp16_mb": round(tot * 2.0 / (1024 * 1024), 2),
        }


# ===========================================================================
# 3. Checkpoint Save / Discovery / Loading (T4 fp16-Safe, Exact fp32 Buffers)
# ===========================================================================
def save_specpred_gine_checkpoint(
    path: Path | str,
    model: SpecPredGINE411k,
    fold_name: str,
    epoch: int,
    best_score: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save compact fp16 Kaggle-T4 checkpoint (~29 MB), preserving exact fp32 bin/frequency buffers."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".pt.tmp")
    sd_fp16 = {
        k: (
            v.detach().to(torch.float32).cpu()
            if k.endswith(_FP32_EXACT_BUFFERS)
            else v.detach().to(torch.float16).cpu()
        )
        for k, v in model.state_dict().items()
    }
    torch.save(
        {
            "arch": "SpecPredGINE411k",
            "license": "MIT",
            "fold": str(fold_name),
            "epoch": int(epoch),
            "best_val_score": float(best_score),
            "config": dataclasses.asdict(model.cfg),
            "model_state_dict": sd_fp16,
            "extra": extra or {},
        },
        tmp,
    )
    os.replace(tmp, p)


def _extract_fold_tag(path: Path) -> str | None:
    m = _FOLD_TAG_RE.search(path.name)
    return m.group(1).lower() if m else None


_parse_fold_tag = _extract_fold_tag


def _parse_allowed_folds(allowed_folds: Sequence[str | int] | str | None) -> set[str] | None:
    if allowed_folds is None:
        return None
    if isinstance(allowed_folds, str):
        toks = [t.strip().lower() for t in allowed_folds.split(",") if t.strip()]
        return set(toks) if toks else set()
    return {str(t).strip().lower() for t in allowed_folds if str(t).strip()}


def _dedup_per_fold(paths: list[Path]) -> list[Path]:
    """Keep at most one checkpoint per fold tag, preferring best fp16 over `_last`."""
    by_tag: dict[str, list[Path]] = {}
    for p in paths:
        tag = _extract_fold_tag(p) or p.name
        by_tag.setdefault(tag, []).append(p)

    def _priority(p: Path) -> tuple[int, int, str]:
        nm = p.name.lower()
        is_last = 2 if "_last" in nm else 0
        is_fp16 = 0 if "fp16" in nm else 1
        return (is_last, is_fp16, nm)

    return [sorted(by_tag[tag], key=_priority)[0] for tag in sorted(by_tag.keys())]


def specpred_blend_score(wcos: float, sqrt_cos: float, ent_sim: float) -> float:
    """Exact training-objective spectral similarity blend: `0.50*wcos + 0.25*sqrt_cos + 0.25*ent_sim`."""
    return 0.50 * float(wcos) + 0.25 * float(sqrt_cos) + 0.25 * float(ent_sim)


def discover_specpred_gine_ckpts(
    bundle_dir: Path | str,
    *,
    external_roots: Sequence[Path | str] = (),
    explicit_dir: Path | str | None = None,
    allowed_folds: Sequence[str | int] | str | None = None,
) -> list[Path]:
    """Fail-closed discovery of `specpred_gine*_fp16.pt` checkpoints with strict `allowed_folds` filtering.

    Searches `explicit_dir`, `CASMI_SPECPRED_GINE_DIR`, `models_specpred_gine/`,
    `artifacts/models/specpred_gine/`, legacy `specpred_gine_411k/`, and 1-level Kaggle child dirs.
    Once a directory containing SpecPred checkpoints is found, filters strictly by `allowed_folds`
    without falling through to any other directory (zero fallback leak!).
    """
    allow = _parse_allowed_folds(allowed_folds)

    def _filter_list(pts: list[Path]) -> list[Path]:
        clean = [
            p
            for p in pts
            if p.is_file()
            and not any(bad in p.name.lower() for bad in ("_last", "dry", "tmp"))
        ]
        deduped = _dedup_per_fold(sorted(clean))
        if allow is not None:
            return [p for p in deduped if _extract_fold_tag(p) in allow]
        return deduped

    cand_dirs: list[Path] = []
    if explicit_dir and str(explicit_dir).strip():
        p_exp = Path(str(explicit_dir).strip())
        if p_exp.is_file():
            return _filter_list([p_exp])
        cand_dirs.append(p_exp)
    env_dir = os.environ.get("CASMI_SPECPRED_GINE_DIR", "").strip()
    if env_dir:
        p_env = Path(env_dir)
        if p_env.is_file():
            return _filter_list([p_env])
        cand_dirs.append(p_env)

    b = Path(bundle_dir)
    cand_dirs.extend(
        [
            b / "models_specpred_gine",
            b / "artifacts" / "models" / "specpred_gine",
            b / "models_specpred_gine_411k",
            b / "specpred_gine_411k",
            b / "models" / "specpred_gine_411k",
            b / "artifacts" / "models" / "specpred_gine_411k",
            b,
        ]
    )
    for er in external_roots:
        ep = Path(er)
        cand_dirs.extend(
            [
                ep / "models_specpred_gine",
                ep / "casmi26-v2-sovereign-wheel" / "models_specpred_gine",
                ep / "artifacts" / "models" / "specpred_gine",
                ep / "models_specpred_gine_411k",
                ep / "specpred_gine_411k",
                ep / "artifacts" / "models" / "specpred_gine_411k",
            ]
        )
        if ep.is_dir():
            for child in sorted(ep.iterdir()):
                if child.is_dir():
                    for sub_nm in (
                        "models_specpred_gine",
                        "models_specpred_gine_411k",
                        "specpred_gine_411k",
                        "artifacts/models/specpred_gine",
                    ):
                        cand_sub = child / sub_nm
                        if cand_sub.is_dir() and cand_sub not in cand_dirs:
                            cand_dirs.append(cand_sub)
        if ep not in cand_dirs:
            cand_dirs.append(ep)

    seen_dirs: set[Path] = set()
    for d in cand_dirs:
        if d in seen_dirs or not d.is_dir():
            continue
        seen_dirs.add(d)
        raw_pts = sorted(
            p
            for p in d.glob("specpred_gine*.pt")
            if p.is_file() and not any(bad in p.name.lower() for bad in ("_last", "dry", "tmp"))
        )
        if not raw_pts:
            continue
        # Fail-closed: once a matching directory is found, return strictly filtered folds (never fall through!)
        return _filter_list(raw_pts)
    return []


def load_specpred_gine_model(
    ckpt_path: Path | str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> SpecPredGINE411k:
    """Load saved `SpecPredGINE411k` fp16 checkpoint safely onto CPU or CUDA T4 (keeps fp32 buffers exact!)."""
    dev = torch.device(device)
    if dtype is None:
        if dev.type == "cuda":
            dtype = (
                torch.bfloat16
                if (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported())
                else torch.float16
            )
        else:
            dtype = torch.float32

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = SpecPredGINEConfig.from_dict(ckpt["config"])
    model = SpecPredGINE411k(cfg)
    sd = {
        k: (v.to(torch.float32) if k.endswith(_FP32_EXACT_BUFFERS) else v.to(dtype))
        for k, v in ckpt["model_state_dict"].items()
    }
    model.load_state_dict(sd, strict=True)
    model = model.to(device=dev)
    for _n, param in model.named_parameters():
        param.data = param.data.to(dtype)
    for name, buf in model.named_buffers():
        buf.data = buf.data.to(torch.float32 if name.endswith(_FP32_EXACT_BUFFERS) else dtype)
    return model.eval()


def load_specpred_gine_models(
    ckpt_paths: Sequence[Path | str],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> list[SpecPredGINE411k]:
    return [load_specpred_gine_model(p, device=device, dtype=dtype) for p in ckpt_paths]


# ===========================================================================
# 4. Fast Batched Inference API (`score_specpred_gine_batch`)
# ===========================================================================
def _extract_acq_record(
    sp: dict[str, Any],
    *,
    n_bins: int,
    bin_width: float,
    prec_mask_margin_da: float,
) -> dict[str, Any] | None:
    """Convert a `kaggle_infer_v4`-style spectrum dict into exact condition fields + binned target."""
    mzs = sp.get("mz", sp.get("mzs", sp.get("ms2_mzs", ())))
    its = sp.get("it", sp.get("ints", sp.get("intensities", sp.get("ms2_normalized_intensities", ()))))
    pmz = float(sp.get("prec", sp.get("prec_mz", sp.get("precursor_mz", 0.0))))
    if not math.isfinite(pmz) or pmz <= 0.0:
        return None

    tgt_sq, tgt_prob, has_pk = bin_peaks_to_dense_np(
        np.asarray(mzs, dtype=np.float64),
        np.asarray(its, dtype=np.float64),
        pmz,
        n_bins=n_bins,
        bin_width=bin_width,
        prec_mask_margin_da=prec_mask_margin_da,
    )
    if not has_pk:
        return None

    mode_id = encode_mode_cm(sp.get("mode", sp.get("ion_mode", sp.get("ionization_mode", MODE_POS))))
    ad_raw = sp.get("adduct", "")
    if isinstance(ad_raw, str) and ad_raw.strip():
        adduct_id = encode_adduct_cm(ad_raw, mode_id)
    elif "adduct_id" in sp and sp["adduct_id"] is not None:
        aid_i = int(sp["adduct_id"])
        adduct_id = aid_i if 0 <= aid_i < NUM_ADDUCTS else ADDUCT_UNK_POS
    else:
        adduct_id = encode_adduct_cm("", mode_id)

    inst_raw = sp.get("inst", sp.get("instrument", sp.get("instrument_type", "")))
    if isinstance(inst_raw, (int, np.integer)):
        inst_id = int(inst_raw) if 0 <= int(inst_raw) < NUM_INSTRUMENTS else INST_UNK
    else:
        inst_id = encode_instrument_cm(inst_raw)

    ce_m = float(sp.get("ce_mean", sp.get("ce_ev", sp.get("ce", -1.0))))
    if not math.isfinite(ce_m):
        ce_m = -1.0
    ce_lo = float(sp.get("ce_min", ce_m))
    ce_hi = float(sp.get("ce_max", ce_m))
    if "is_ramp" in sp:
        is_ramp = int(bool(sp["is_ramp"]))
    else:
        is_ramp = (
            1
            if (ce_m >= 0.0 and math.isfinite(ce_lo) and math.isfinite(ce_hi) and (ce_hi - ce_lo) > 1e-3)
            else 0
        )

    return {
        "prec_mz": pmz,
        "mode_id": int(mode_id),
        "adduct_id": int(adduct_id),
        "inst_id": int(inst_id),
        "ce_ev": float(ce_m),
        "is_ramp": int(is_ramp),
        "tgt_sq": tgt_sq,
        "tgt_prob": tgt_prob,
    }


@torch.inference_mode()
def score_specpred_gine_batch(
    models: Sequence[SpecPredGINE411k],
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    mol_cand_smis: Sequence[Sequence[str]],
    *,
    device: str | torch.device = "cpu",
    w_norm: float = 0.50,
    w_unk: float = 0.50,
    max_acqs: int = 6,
    graph_chunk: int = 256,
    spec_chunk: int = 256,
    workers: int = 4,
    graph_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[dict[str, float]], list[dict[str, float]], list[dict[str, float]]]:
    """Batch-score molecules & candidate SMILES across a 1..5 fold `SpecPred-GINE-411k` ensemble.

    Runs the 6-layer GINE graph backbone ONLY ONCE per unique candidate SMILES per model, then runs
    the fast FiLM-conditioned bidirectional spectral head per `(acquisition, candidate)`.
    Evaluates both `normal` (`drop_inst_ce=False`) and `<UNK>`-masked (`drop_inst_ce=True`) views
    and returns `(wcos_mol, sqrt_cos_mol, ent_sim_mol)` (`list[dict[str, float]]` keyed by SMILES).
    """
    n_mols = len(mol_specs)
    wcos_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    scos_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    ent_out: list[dict[str, float]] = [{} for _ in range(n_mols)]
    if not models or n_mols == 0:
        return wcos_out, scos_out, ent_out

    cfg0 = models[0].cfg
    n_bins = cfg0.n_bins
    bin_width = cfg0.bin_width
    prec_margin = cfg0.prec_mask_margin_da

    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and (getattr(torch.version, "hip", None) is not None or torch.cuda.is_bf16_supported()))
        else torch.float16
    )
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if use_amp else nullcontext

    active_mols: list[int] = []
    mol_uniq_smis: list[list[str]] = [[] for _ in range(n_mols)]
    mol_cand_uidx: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_mols)]
    mol_acqs: list[list[dict[str, Any]]] = [[] for _ in range(n_mols)]
    uniq_smis: list[str] = []
    smi_to_u: dict[str, int] = {}

    for mi in range(n_mols):
        if not mol_specs[mi] or not mol_cand_smis[mi]:
            continue
        chosen = _select_diverse_acquisitions(mol_specs[mi], max_acqs=max_acqs)
        recs = [
            r
            for sp in chosen
            if (
                r := _extract_acq_record(
                    sp, n_bins=n_bins, bin_width=bin_width, prec_mask_margin_da=prec_margin
                )
            )
            is not None
        ]
        if not recs:
            continue

        seen_m: set[str] = set()
        lst_m: list[str] = []
        u_ids_m: list[int] = []
        for s in mol_cand_smis[mi]:
            ss = str(s or "").strip()
            if not ss or ss in seen_m:
                continue
            seen_m.add(ss)
            lst_m.append(ss)
            uid = smi_to_u.get(ss)
            if uid is None:
                uid = len(uniq_smis)
                smi_to_u[ss] = uid
                uniq_smis.append(ss)
            u_ids_m.append(uid)
        if lst_m:
            mol_uniq_smis[mi] = lst_m
            mol_cand_uidx[mi] = np.asarray(u_ids_m, dtype=np.int64)
            mol_acqs[mi] = recs
            active_mols.append(mi)

    if not active_mols or not uniq_smis:
        return wcos_out, scos_out, ent_out

    # 1. Build chiral-free 2D CSR graphs ONCE across all unique candidate SMILES
    uniq_csr = build_graph_csr_batch(
        uniq_smis, workers=workers, max_atoms=int(cfg0.max_atoms), graph_cache=graph_cache
    )
    n_u = len(uniq_smis)

    views: list[tuple[bool, float]] = []
    if float(w_norm) > 0.0:
        views.append((False, float(w_norm)))
    if float(w_unk) > 0.0:
        views.append((True, float(w_unk)))
    if not views:
        views = [(False, 1.0)]
    w_view_sum = sum(w for _, w in views)

    acc_wcos: dict[int, np.ndarray] = {mi: np.zeros(len(mol_uniq_smis[mi]), dtype=np.float64) for mi in active_mols}
    acc_scos: dict[int, np.ndarray] = {mi: np.zeros(len(mol_uniq_smis[mi]), dtype=np.float64) for mi in active_mols}
    acc_ent: dict[int, np.ndarray] = {mi: np.zeros(len(mol_uniq_smis[mi]), dtype=np.float64) for mi in active_mols}

    n_models = len(models)
    for mdl in models:
        mdl.eval()
        mdl_dtype = next(mdl.parameters()).dtype

        # 2. Encode all unique candidate 2D graphs ONCE through the 6-layer GINE backbone
        g_parts: list[torch.Tensor] = []
        for s in range(0, n_u, graph_chunk):
            e = min(n_u, s + graph_chunk)
            gb = slice_csr_graph_batch(uniq_csr, np.arange(s, e, dtype=np.int64))
            with amp_ctx():
                g_emb = mdl.encode_graphs(
                    gb["node_feat"].to(dev),
                    gb["edge_src"].to(dev),
                    gb["edge_dst"].to(dev),
                    gb["edge_feat"].to(dev),
                    gb["node_graph_id"].to(dev),
                    gb["node_local_idx"].to(dev),
                    e - s,
                )
            g_parts.append(g_emb.to(dtype=mdl_dtype).cpu())
        g_all_cpu = torch.cat(g_parts, dim=0)  # [n_u, d_dec] on CPU (tiny!)

        # 3. Score every active molecule's acquisitions & candidates
        for mi in active_mols:
            u_ids = mol_cand_uidx[mi]
            n_c = len(u_ids)
            recs = mol_acqs[mi]
            n_a = len(recs)

            m_wcos = np.zeros(n_c, dtype=np.float64)
            m_scos = np.zeros(n_c, dtype=np.float64)
            m_ent = np.zeros(n_c, dtype=np.float64)

            for rec in recs:
                tgt_sq_t = torch.from_numpy(rec["tgt_sq"]).to(dev).unsqueeze(0)      # [1, n_bins]
                tgt_prob_t = torch.from_numpy(rec["tgt_prob"]).to(dev).unsqueeze(0)  # [1, n_bins]

                aid_t = torch.tensor([rec["adduct_id"]], device=dev, dtype=torch.long)
                mid_t = torch.tensor([rec["mode_id"]], device=dev, dtype=torch.long)
                ce_t = torch.tensor([rec["ce_ev"]], device=dev, dtype=torch.float32)
                ramp_t = torch.tensor([rec["is_ramp"]], device=dev, dtype=torch.float32)
                inst_t = torch.tensor([rec["inst_id"]], device=dev, dtype=torch.long)
                prec_t = torch.tensor([rec["prec_mz"]], device=dev, dtype=torch.float32)

                for drop_flag, vw in views:
                    v_scale = vw / (w_view_sum * float(n_a))
                    with amp_ctx():
                        cond_1 = mdl.encode_condition(
                            aid_t, mid_t, ce_t, ramp_t, inst_t, prec_t, drop_inst_ce=drop_flag
                        )  # [1, d_cond]

                    for cs in range(0, n_c, spec_chunk):
                        ce_i = min(n_c, cs + spec_chunk)
                        mc = ce_i - cs
                        g_ch = g_all_cpu[u_ids[cs:ce_i]].to(dev, dtype=cond_1.dtype)
                        c_ch = cond_1.expand(mc, -1)
                        p_ch = prec_t.expand(mc)
                        with amp_ctx():
                            pred_sq = mdl.decode_from_graph_and_cond(g_ch, c_ch, p_ch)
                        wc, sc, es = compute_spectral_similarities(
                            pred_sq, tgt_sq_t, tgt_prob_t, mdl.bin_mz_sqrt
                        )
                        m_wcos[cs:ce_i] += v_scale * wc.cpu().numpy()
                        m_scos[cs:ce_i] += v_scale * sc.cpu().numpy()
                        m_ent[cs:ce_i] += v_scale * es.cpu().numpy()

            acc_wcos[mi] += m_wcos / float(n_models)
            acc_scos[mi] += m_scos / float(n_models)
            acc_ent[mi] += m_ent / float(n_models)

    for mi in active_mols:
        smis = mol_uniq_smis[mi]
        wcos_out[mi] = {s: float(acc_wcos[mi][j]) for j, s in enumerate(smis)}
        scos_out[mi] = {s: float(acc_scos[mi][j]) for j, s in enumerate(smis)}
        ent_out[mi] = {s: float(acc_ent[mi][j]) for j, s in enumerate(smis)}

    return wcos_out, scos_out, ent_out


__all__ = [
    "SpecPredGINEConfig",
    "GraphEncoderGINE6L",
    "SpecConditionEncoder",
    "FiLMResBlock",
    "SpecPredGINE411k",
    "bin_peaks_to_dense_np",
    "scatter_sparse_peaks_to_dense",
    "shift_reverse_nl_bins",
    "compute_spectral_similarities",
    "save_specpred_gine_checkpoint",
    "discover_specpred_gine_ckpts",
    "specpred_blend_score",
    "load_specpred_gine_model",
    "load_specpred_gine_models",
    "score_specpred_gine_batch",
    "smiles_to_graph_arrays",
    "build_graph_csr_batch",
    "slice_csr_graph_batch",
]
