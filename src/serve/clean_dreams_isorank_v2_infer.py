#!/usr/bin/env python3
"""Offline Kaggle-Clean Inference Module for 5-Fold `DreaMS-IsoRank-v2` (Addendum 98).

Zero dependency on `frontier_src`: reuses `clean_pb6311_infer.py` (CleanDreaMSNet + featurize_dreams_adduct_spectra)
and already-computed `smi_to_fp` (FP6311) in `v8_unified_cell3.py`!
Evaluates paired `(clean_dreams_v1_fold{k}, dreams_isorank_v2_fold{k})` across all 5 folds and averages scores.
Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

import clean_pb6311_infer as pb_inf

RDLogger.DisableLog("rdApp.*")

ATOM_Z_LIST = (6, 7, 8, 16, 15, 9, 17, 35, 53, 5, 14)
HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
}
BOND_MAP = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}
ATOM_FEAT_DIM = 33
EDGE_FEAT_DIM = 10
MAX_ATOMS = 96
MAX_CUTS = 48
H_MASS = 1.007825032
DREAMS_D_MODEL = 1024
N_BITS_6311 = 6311


def featurize_mol_graph_cuts(smi: str) -> dict[str, np.ndarray] | None:
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n_a = mol.GetNumAtoms()
    if n_a == 0:
        return None
    n_a_use = min(n_a, MAX_ATOMS)

    pt = Chem.GetPeriodicTable()
    atom_mass = np.zeros(n_a, dtype=np.float64)
    ri = mol.GetRingInfo()
    a_feats = np.zeros((n_a_use, ATOM_FEAT_DIM), dtype=np.float32)
    for i in range(n_a):
        at = mol.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        nh = at.GetTotalNumHs()
        am = pt.GetMostCommonIsotopeMass(z) + nh * H_MASS
        atom_mass[i] = am
        if i >= n_a_use:
            continue
        zi = ATOM_Z_LIST.index(z) if z in ATOM_Z_LIST else len(ATOM_Z_LIST)
        a_feats[i, zi] = 1.0
        a_feats[i, 12 + min(at.GetDegree(), 5)] = 1.0
        fc = at.GetFormalCharge()
        a_feats[i, 18 + (0 if fc < 0 else (1 if fc == 0 else 2))] = 1.0
        a_feats[i, 21 + HYB_MAP.get(at.GetHybridization(), 3)] = 1.0
        a_feats[i, 25] = 1.0 if at.GetIsAromatic() else 0.0
        a_feats[i, 26] = min(nh, 4) / 4.0
        a_feats[i, 27] = 1.0 if at.IsInRing() else 0.0
        for k_rs, rs in enumerate((3, 4, 5, 6)):
            a_feats[i, 28 + k_rs] = 1.0 if ri.IsAtomInRingOfSize(i, rs) else 0.0
        a_feats[i, 32] = float(am / 100.0)

    total_mass = float(atom_mass.sum())
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_a)]
    bonds = list(mol.GetBonds())
    for bi, b in enumerate(bonds):
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append((v, bi))
        adj[v].append((u, bi))

    cut_masses_by_bond: dict[int, tuple[float, float]] = {}
    disc = [-1] * n_a
    low = [0] * n_a
    parent = [-1] * n_a
    parent_bond = [-1] * n_a
    sub_mass = atom_mass.copy()
    timer = 0
    order: list[int] = []
    comp_mass = np.zeros(n_a, dtype=np.float64)
    for root in range(n_a):
        if disc[root] != -1:
            continue
        comp_nodes = [root]
        stack = [(root, 0)]
        disc[root] = low[root] = timer
        timer += 1
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, idx + 1)
                v, bi = adj[u][idx]
                if disc[v] == -1:
                    parent[v] = u
                    parent_bond[v] = bi
                    disc[v] = low[v] = timer
                    timer += 1
                    comp_nodes.append(v)
                    stack.append((v, 0))
                elif bi != parent_bond[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                order.append(u)
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    sub_mass[p] += sub_mass[u]
        cm = float(sum(atom_mass[x] for x in comp_nodes))
        for x in comp_nodes:
            comp_mass[x] = cm
    for u in order:
        p = parent[u]
        if p != -1 and low[u] > disc[p]:
            m1 = float(sub_mass[u])
            m2 = float(max(0.0, comp_mass[u] - m1))
            if m1 > 12.0 and m2 > 12.0:
                cut_masses_by_bond[parent_bond[u]] = (min(m1, m2), max(m1, m2))

    e_src, e_dst, e_feat, cut_uv, cut_m12 = [], [], [], [], []
    for bi, b in enumerate(bonds):
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u >= n_a_use or v >= n_a_use:
            continue
        ef = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
        bt = BOND_MAP.get(b.GetBondType(), 0)
        ef[bt] = 1.0
        ef[4] = 1.0 if b.GetIsConjugated() else 0.0
        ef[5] = 1.0 if b.IsInRing() else 0.0
        is_rot = (bt == 0) and (not b.IsInRing()) and (mol.GetAtomWithIdx(u).GetDegree() > 1) and (mol.GetAtomWithIdx(v).GetDegree() > 1)
        ef[6] = 1.0 if is_rot else 0.0
        cm = cut_masses_by_bond.get(bi)
        if cm is not None:
            ef[7] = 1.0
            ef[8] = float(cm[0] / 1000.0)
            ef[9] = float(cm[1] / 1000.0)
            if len(cut_uv) < MAX_CUTS:
                cut_uv.append((u, v))
                cut_m12.append((cm[0], cm[1]))
        e_src.extend((u, v))
        e_dst.extend((v, u))
        e_feat.extend((ef, ef))

    return {
        "x": a_feats,
        "edge_index": np.asarray([e_src, e_dst], dtype=np.int64) if e_src else np.zeros((2, 0), dtype=np.int64),
        "edge_attr": np.asarray(e_feat, dtype=np.float32) if e_feat else np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
        "cut_uv": np.asarray(cut_uv, dtype=np.int64) if cut_uv else np.zeros((0, 2), dtype=np.int64),
        "cut_m12": np.asarray(cut_m12, dtype=np.float32) if cut_m12 else np.zeros((0, 2), dtype=np.float32),
        "n_atoms": np.int64(n_a_use),
        "exact_mass": np.float32(total_mass),
    }


def batch_graphs(graphs: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    n_m = len(graphs)
    max_a = max(1, max(int(g["n_atoms"]) for g in graphs))
    max_c = max(1, max(len(g["cut_uv"]) for g in graphs))
    x_list, ei_src, ei_dst, ea_list = [], [], [], []
    atom_ptr = np.zeros(n_m + 1, dtype=np.int64)
    cut_u = np.zeros((n_m, max_c), dtype=np.int64)
    cut_v = np.zeros((n_m, max_c), dtype=np.int64)
    cut_m12 = np.zeros((n_m, max_c, 2), dtype=np.float32)
    cut_mask = np.zeros((n_m, max_c), dtype=np.bool_)
    atom_mask = np.zeros((n_m, max_a), dtype=np.bool_)
    off = 0
    for i, g in enumerate(graphs):
        na = int(g["n_atoms"])
        x_list.append(g["x"])
        atom_ptr[i] = off
        atom_mask[i, :na] = True
        if g["edge_index"].shape[1] > 0:
            ei_src.append(g["edge_index"][0] + off)
            ei_dst.append(g["edge_index"][1] + off)
            ea_list.append(g["edge_attr"])
        nc = len(g["cut_uv"])
        if nc > 0:
            cut_u[i, :nc] = g["cut_uv"][:, 0] + off
            cut_v[i, :nc] = g["cut_uv"][:, 1] + off
            cut_m12[i, :nc] = g["cut_m12"]
            cut_mask[i, :nc] = True
        off += na
    atom_ptr[n_m] = off
    return {
        "x": torch.from_numpy(np.concatenate(x_list, axis=0)),
        "edge_src": torch.from_numpy(np.concatenate(ei_src)) if ei_src else torch.zeros(0, dtype=torch.long),
        "edge_dst": torch.from_numpy(np.concatenate(ei_dst)) if ei_dst else torch.zeros(0, dtype=torch.long),
        "edge_attr": torch.from_numpy(np.concatenate(ea_list, axis=0)) if ea_list else torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32),
        "atom_ptr": torch.from_numpy(atom_ptr),
        "atom_mask": torch.from_numpy(atom_mask),
        "cut_u": torch.from_numpy(cut_u),
        "cut_v": torch.from_numpy(cut_v),
        "cut_m12": torch.from_numpy(cut_m12),
        "cut_mask": torch.from_numpy(cut_mask),
    }


class _GINELayer(nn.Module):
    def __init__(self, d: int, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * 2, d))
        self.norm = nn.LayerNorm(d)
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        agg = torch.zeros_like(h)
        if src.numel() > 0:
            agg.index_add_(0, dst, F.silu(h[src] + e).to(agg.dtype))
        return self.norm(h + self.mlp((1.0 + self.eps) * h + agg))


class _MassBiasedCrossAttn(nn.Module):
    def __init__(self, d: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d, self.h, self.hd = d, n_heads, d // n_heads
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * 2, d))
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, kv_valid: torch.Tensor, mass_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Lq, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, Lk, self.h, self.hd).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Lk, self.h, self.hd).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
        if mass_bias is not None:
            logits = logits + mass_bias.to(logits.dtype)
        km = (~kv_valid).unsqueeze(1).unsqueeze(2)
        logits = logits.float().masked_fill(km, -1e4)
        logits = torch.where(km.all(dim=-1, keepdim=True), torch.zeros_like(logits), logits)
        att = self.drop(torch.softmax(logits, dim=-1).to(v.dtype))
        out = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, Lq, D)
        x = self.norm1(q_in + self.drop(self.o_proj(out)))
        return self.norm2(x + self.drop(self.ff(x)))


class DreaMSIsoRankV2Head(nn.Module):
    def __init__(self, d_model: int = 320, n_gine: int = 5, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d = d_model
        self.peak_proj = nn.Sequential(nn.Linear(DREAMS_D_MODEL + 3, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.spec_g_proj = nn.Sequential(nn.Linear(4 * DREAMS_D_MODEL, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.peak_refine = _MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.edge_in = nn.Sequential(nn.Linear(EDGE_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.gine_layers = nn.ModuleList([_GINELayer(d_model, dropout=dropout) for _ in range(n_gine)])
        self.cut_proj = nn.Sequential(nn.Linear(2 * d_model + 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.fp_proj = nn.Sequential(
            nn.Linear(N_BITS_6311, d_model * 2), nn.LayerNorm(d_model * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model),
        )
        self.tok_type_emb = nn.Embedding(3, d_model)
        self.mass_bias_p2m = nn.Linear(4, n_heads, bias=False)
        self.mass_bias_m2p = nn.Linear(4, n_heads, bias=False)
        self.ca_p2m_1 = _MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.ca_m2p_1 = _MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.ca_p2m_2 = _MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.ca_m2p_2 = _MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.pool_p = nn.Linear(d_model, 1)
        self.pool_m = nn.Linear(d_model, 1)
        self.mol_g_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model))
        self.score_head = nn.Sequential(
            nn.LayerNorm(5 * d_model + 7), nn.Linear(5 * d_model + 7, d_model),
            nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model, 1),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.25), dtype=torch.float32))

    def encode_specs(self, p_raw: torch.Tensor, g_raw: torch.Tensor, spec_raw: torch.Tensor):
        pmz = spec_raw[:, 0:1, 0].clamp(min=1.0)
        mz, it = spec_raw[:, :, 0], spec_raw[:, :, 1]
        valid = mz > 0.0
        nl = (pmz - mz).clamp(min=0.0)
        p_meta = torch.stack([mz / 1000.0, nl / 1000.0, it], dim=-1).to(p_raw.dtype)
        p_in = self.peak_proj(torch.cat([p_raw, p_meta], dim=-1))
        return self.peak_refine(p_in, p_in, valid), self.spec_g_proj(g_raw), valid, spec_raw

    def encode_mols(self, gb: dict[str, torch.Tensor], fp6311: torch.Tensor, dev: torch.device):
        h = self.atom_in(gb["x"].to(dev, non_blocking=True))
        src = gb["edge_src"].to(dev, non_blocking=True)
        dst = gb["edge_dst"].to(dev, non_blocking=True)
        ea = gb["edge_attr"].to(dev, non_blocking=True)
        e = self.edge_in(ea) if ea.shape[0] > 0 else torch.zeros((0, self.d), device=dev, dtype=h.dtype)
        for layer in self.gine_layers:
            h = layer(h, src, dst, e)
        ptr = gb["atom_ptr"].to(dev, non_blocking=True)
        a_mask = gb["atom_mask"].to(dev, non_blocking=True)
        c_mask = gb["cut_mask"].to(dev, non_blocking=True)
        c_u = gb["cut_u"].to(dev, non_blocking=True)
        c_v = gb["cut_v"].to(dev, non_blocking=True)
        c_m12 = gb["cut_m12"].to(dev, non_blocking=True)
        n_m, max_a = a_mask.shape
        a_pad = torch.zeros((n_m, max_a, self.d), device=dev, dtype=h.dtype)
        flat_idx = (ptr[:-1].unsqueeze(1) + torch.arange(max_a, device=dev).unsqueeze(0)).clamp(max=max(0, h.shape[0] - 1))
        a_pad[a_mask] = h[flat_idx[a_mask]]
        hu = h[c_u.clamp(max=max(0, h.shape[0] - 1))]
        hv = h[c_v.clamp(max=max(0, h.shape[0] - 1))]
        c_tok = self.cut_proj(torch.cat([hu + hv, (hu - hv).abs(), c_m12.to(h.dtype) / 1000.0], dim=-1)) * c_mask.unsqueeze(-1).to(h.dtype)
        af = a_mask.unsqueeze(-1).to(h.dtype)
        g_mol = self.mol_g_proj(torch.cat([(a_pad * af).sum(dim=1) / af.sum(dim=1).clamp(min=1.0), a_pad.masked_fill(~a_mask.unsqueeze(-1), -1e4).max(dim=1).values], dim=-1))
        g_fp = self.fp_proj(fp6311.to(dev, dtype=h.dtype, non_blocking=True))
        t0 = self.tok_type_emb(torch.zeros(1, dtype=torch.long, device=dev)).view(1, 1, self.d)
        t1 = self.tok_type_emb(torch.ones(1, dtype=torch.long, device=dev)).view(1, 1, self.d)
        t2 = self.tok_type_emb(torch.full((1,), 2, dtype=torch.long, device=dev)).view(1, 1, self.d)
        m_tok = torch.cat([a_pad + t0, g_fp.unsqueeze(1) + t2, c_tok + t1], dim=1)
        m_valid = torch.cat([a_mask, torch.ones((n_m, 1), dtype=torch.bool, device=dev), c_mask], dim=1)
        return m_tok, m_valid, g_mol, g_fp, c_m12, c_mask

    def score_pairs(self, p_tok, g_spec, p_valid, spec_raw, m_tok, m_valid, g_mol, g_fp, c_m12, c_mask) -> torch.Tensor:
        N, L_p, _ = p_tok.shape
        max_c = c_m12.shape[1]
        n_non_cut = m_tok.shape[1] - max_c
        mz, it = spec_raw[:, :, 0].float(), spec_raw[:, :, 1].float()
        nl = (spec_raw[:, 0:1, 0].float() - mz).clamp(min=0.0)
        frag_v = p_valid.clone(); frag_v[:, 0] = False
        m1, m2 = c_m12[:, :, 0].float().unsqueeze(1), c_m12[:, :, 1].float().unsqueeze(1)
        shifts = mz.new_tensor([-2.01565, -1.007825, 0.0, 1.007825, 2.01565])
        d_frag = torch.minimum(
            (mz.unsqueeze(2).unsqueeze(-1) - m1.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
            (mz.unsqueeze(2).unsqueeze(-1) - m2.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
        )
        d_nl = torch.minimum(
            (nl.unsqueeze(2).unsqueeze(-1) - m1.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
            (nl.unsqueeze(2).unsqueeze(-1) - m2.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
        )
        d_min = torch.minimum(d_frag, d_nl)
        pair_ok = (frag_v.unsqueeze(2) & c_mask.unsqueeze(1)).float()
        mf = torch.stack([
            torch.exp(-d_min / 0.005) * pair_ok,
            torch.exp(-d_min / 0.015) * pair_ok,
            torch.exp(-d_min / 0.050) * pair_ok,
            torch.exp(-d_nl / 0.015) * pair_ok,
        ], dim=-1)
        p_hit_15, p_hit_05, p_hit_nl = mf[:, :, :, 1].max(dim=2).values, mf[:, :, :, 0].max(dim=2).values, mf[:, :, :, 3].max(dim=2).values
        it_f = it * frag_v.float()
        it_sum = it_f.sum(dim=1).clamp(min=1e-6)
        phys7 = torch.stack([
            (p_hit_15 * it_f).sum(dim=1) / it_sum,
            (p_hit_05 * it_f).sum(dim=1) / it_sum,
            (p_hit_nl * it_f).sum(dim=1) / it_sum,
            p_hit_15.sum(dim=1) / frag_v.float().sum(dim=1).clamp(min=1.0),
            mf[:, :, :, 1].max(dim=1).values.sum(dim=1) / c_mask.float().sum(dim=1).clamp(min=1.0),
            F.cosine_similarity(g_spec.float(), g_mol.float(), dim=-1),
            F.cosine_similarity(g_spec.float(), g_fp.float(), dim=-1),
        ], dim=-1)
        b_p2m_c = self.mass_bias_p2m(mf.to(p_tok.dtype)).permute(0, 3, 1, 2)
        b_m2p_c = self.mass_bias_m2p(mf.to(p_tok.dtype)).permute(0, 3, 2, 1)
        b_p2m = torch.cat([torch.zeros((N, b_p2m_c.shape[1], L_p, n_non_cut), device=p_tok.device, dtype=p_tok.dtype), b_p2m_c], dim=-1)
        b_m2p = torch.cat([torch.zeros((N, b_m2p_c.shape[1], n_non_cut, L_p), device=p_tok.device, dtype=p_tok.dtype), b_m2p_c], dim=-2)
        p1 = self.ca_p2m_1(p_tok, m_tok, m_valid, mass_bias=b_p2m)
        m1_t = self.ca_m2p_1(m_tok, p_tok, p_valid, mass_bias=b_m2p)
        p2 = self.ca_p2m_2(p1, m1_t, m_valid, mass_bias=b_p2m)
        m2_t = self.ca_m2p_2(m1_t, p1, p_valid, mass_bias=b_m2p)
        wp = torch.softmax(self.pool_p(p2).squeeze(-1).float().masked_fill(~p_valid, -1e4), dim=-1).to(p2.dtype).unsqueeze(-1)
        wm = torch.softmax(self.pool_m(m2_t).squeeze(-1).float().masked_fill(~m_valid, -1e4), dim=-1).to(m2_t.dtype).unsqueeze(-1)
        u_p2m, u_m2p = (p2 * wp).sum(dim=1), (m2_t * wm).sum(dim=1)
        feat = torch.cat([u_p2m, u_m2p, u_p2m * u_m2p, g_spec * g_mol, g_spec * g_fp, phys7.to(p2.dtype)], dim=-1)
        return self.score_head(feat).squeeze(-1).float()


@torch.no_grad()
def _extract_dreams_tokens(dreams_net: pb_inf.CleanDreaMSNet, spec, nmass, aid, mid, ce_f, n_merged):
    prec_mz = spec[:, 0, 0]
    ad_e = dreams_net.adduct_emb(aid.clamp(0, dreams_net.adduct_emb.num_embeddings - 1))
    md_e = dreams_net.mode_emb(mid.clamp(0, 1))
    scalars = torch.cat([
        ce_f,
        torch.log1p(prec_mz.clamp(min=0.0)).unsqueeze(-1) / 10.0,
        torch.log1p(nmass.clamp(min=0.0)).unsqueeze(-1) / 10.0,
        (mid.float() * 2.0 - 1.0).unsqueeze(-1),
        (n_merged.float().clamp(max=8.0) / 4.0).unsqueeze(-1),
    ], dim=-1)
    x = dreams_net.backbone(spec, meta_delta=dreams_net.meta_mlp(torch.cat([ad_e, md_e, scalars], dim=-1)))
    h0, h_emb, frags = x[:, 0, :], dreams_net.head(x[:, 0, :]), x[:, 1:, :]
    vf = spec[:, 1:, 0] > 0.0
    h_mean = (frags * vf.float().unsqueeze(-1)).sum(dim=1) / vf.float().unsqueeze(-1).sum(dim=1).clamp(min=1.0)
    la = dreams_net.attn_pool(frags).squeeze(-1).float().masked_fill(~vf, -1e4)
    has_any = vf.any(dim=1, keepdim=True)
    la = torch.where(has_any, la, torch.zeros_like(la))
    h_attn = torch.where(has_any, (frags * torch.softmax(la, dim=-1).to(frags.dtype).unsqueeze(-1)).sum(dim=1), h0)
    g = dreams_net.out_norm(torch.cat([h0, h_emb, h_attn, h_mean], dim=-1))
    return x, g


@torch.no_grad()
def score_dreams_isorank_v2_ensemble(
    dreams_dir: Path,
    dir2_dir: Path,
    raw_specs: Mapping[str, Sequence[Mapping[str, Any]]],
    rep_by_m: Mapping[str, Sequence[tuple[str, str]]],
    smi_to_fp: Mapping[str, np.ndarray],
    vc_mod,
    device: torch.device,
    *,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    max_adducts: int = 6,
) -> dict[tuple[str, str], float]:
    """Score 5-fold paired (CleanDreaMS-v1_f{k} + DreaMS-IsoRank-v2_f{k}) over union (m, rep_smi) pairs."""
    mids_u = sorted(m for m, reps in rep_by_m.items() if reps)
    if not mids_u:
        return {}

    # 1. Build per-molecule adduct-merged DreaMS spectrum inputs once
    spec_inputs: dict[str, list[dict[str, Any]]] = {}
    for m in mids_u:
        by_ad: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
        for sp in raw_specs.get(m) or []:
            by_ad[(int(sp["adduct_id"]), int(sp["mode"]))].append((sp["mz"], sp["it"], float(sp["prec_mz"])))
        items = sorted(by_ad.items(), key=lambda kv: -len(kv[1]))[:max_adducts]
        spec_inputs[m] = [pb_inf.featurize_dreams_adduct_spectra(sps, aid, md, vc_mod, max_peaks=100) for (aid, md), sps in items]

    # 2. Precompute molecular graphs once across all unique rep SMILES
    uniq_smis = sorted({bs for reps in rep_by_m.values() for _, bs in reps})
    g_cache = {s: featurize_mol_graph_cuts(s) for s in uniq_smis}

    if device.type == "cuda":
        try:
            _native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            _native_bf16 = bool(torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(device)[0] >= 8)
        amp_dtype = torch.bfloat16 if _native_bf16 else torch.float16
    else:
        amp_dtype = torch.float16
    use_amp = device.type == "cuda"

    acc_sum: dict[tuple[str, str], float] = {}
    acc_cnt: dict[tuple[str, str], int] = {}

    for fk in folds:
        dr_mods, _, _ = pb_inf.load_dreams_v1_models(dreams_dir, device, tag="best", fold_only=fk)
        assert len(dr_mods) == 1, f"Missing CleanDreaMS-v1 fold {fk} in {dreams_dir}"
        dreams_net = dr_mods[0]

        ck_p = Path(dir2_dir) / f"dreams_isorank_v2_fold{fk}_best_fp16.pt"
        assert ck_p.is_file(), f"Missing DreaMS-IsoRank-v2 fold {fk} ckpt: {ck_p}"
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        head = DreaMSIsoRankV2Head(d_model=int(ck.get("d_model", 320)), n_gine=int(ck.get("n_gine", 5))).to(device)
        head.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
        head.eval()

        # Encode spectra once for this fold
        flat_fe, owners = [], []
        for m in mids_u:
            for fe in spec_inputs.get(m, []):
                flat_fe.append(fe); owners.append(m)
        sf_by_m: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for lo in range(0, len(flat_fe), 64):
            ch = flat_fe[lo : lo + 64]
            sp = torch.from_numpy(np.stack([x["spec"] for x in ch], axis=0)).to(device)
            nm = torch.tensor([float(x["nmass"]) for x in ch], dtype=torch.float32, device=device)
            aid = torch.tensor([int(x["adduct_id"]) for x in ch], dtype=torch.long, device=device)
            mid = torch.tensor([int(x["mode_id"]) for x in ch], dtype=torch.long, device=device)
            ce = torch.from_numpy(np.stack([x["ce_feats"] for x in ch], axis=0)).to(device)
            nmg = torch.tensor([float(x["n_merged"]) for x in ch], dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pr, gr = _extract_dreams_tokens(dreams_net, sp, nm, aid, mid, ce, nmg)
                pt, gs, pv, sr = head.encode_specs(pr, gr, sp)
            for j, m in enumerate(owners[lo : lo + 64]):
                sf_by_m.setdefault(m, []).append((pt[j : j + 1], gs[j : j + 1], pv[j : j + 1], sr[j : j + 1]))

        for m in mids_u:
            sfs = sf_by_m.get(m) or []
            if not sfs:
                continue
            smis_m = [bs for _, bs in rep_by_m[m]]
            v_smis, v_gs, v_fps = [], [], []
            for s in smis_m:
                gr = g_cache.get(s)
                fpv = smi_to_fp.get(s)
                if gr is not None and fpv is not None:
                    v_smis.append(s); v_gs.append(gr); v_fps.append(fpv)
            if not v_gs:
                continue
            gb = batch_graphs(v_gs)
            fp_t = torch.from_numpy(np.stack(v_fps, axis=0)).to(device, dtype=(amp_dtype if use_amp else torch.float32))
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mt, mv, gm, gfp, cm, cmk = head.encode_mols(gb, fp_t, device)
                K = len(v_gs)
                sc_acc = torch.zeros(K, dtype=torch.float32, device=device)
                for pt, gs, pv, sr in sfs:
                    sc_acc += head.score_pairs(
                        pt.expand(K, -1, -1), gs.expand(K, -1), pv.expand(K, -1), sr.expand(K, -1, -1),
                        mt, mv, gm, gfp, cm, cmk,
                    )
                sc_np = (sc_acc / float(len(sfs))).cpu().numpy()
            for s, v in zip(v_smis, sc_np):
                if np.isfinite(v):
                    acc_sum[(m, s)] = acc_sum.get((m, s), 0.0) + float(v)
                    acc_cnt[(m, s)] = acc_cnt.get((m, s), 0) + 1

        del dreams_net, head, sf_by_m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {k: acc_sum[k] / float(acc_cnt[k]) for k in acc_sum}
