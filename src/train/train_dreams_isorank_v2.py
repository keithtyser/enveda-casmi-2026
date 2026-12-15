#!/usr/bin/env python3
"""Addendum 98 — Clean-Room `DreaMS-IsoRank-v2`: GeMS-Pretrained (#745604) DreaMS Peak-Token x
(5L GINE + Exact 1-Cut Mass-Match Cross-Attn + Gated FP6311 Substructure Token) Hard-Isomer Reranker.

Upgrades over v1 (which beat CleanDreaMS-v1 FP by +0.0608 on enveda180 C2 and +0.0431 on enveda180 C3
and lifted v8c_Symm13Fam +0.00489 Pure_C3 zero-retrain in 12.6 min):
  1. MAX_ATOMS = 96, MAX_CUTS = 48 (covers large fused-ring natural products in np250).
  2. Appends a gated FP6311 substructure token `t_fp` (Morgan r2+r3 + MACCS, already computed in Cell 3!)
     into the molecular token sequence `[atoms; 1-cuts; t_fp]` + `g_spec * g_fp` bilinear interaction
     (ZERO standalone f(mol) path — keeps wrong_spec strictly at random!).
  3. Scaled capacity & hard-isomer training: d_model=320, n_gine=5, k_cands=10 (7 top-Tanimoto + 2 random
     same-formula hard isomers), 20,000 steps (~25-30m/fold on 3090, ~18m/fold on Spark).
  4. Still taps 100% frozen fold-k CleanDreaMS-v1 backbone (0.0s extra backbone compute in Cell 3, ~20 MB/fold!).
Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations
import os

import argparse
import importlib.util as _ilu
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, IterableDataset

RDLogger.DisableLog("rdApp.*")

C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
for _p in (str(C7 / "ver30_clean7"), str(C7), str(C7 / "frontier_src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_sp_dr1 = _ilu.spec_from_file_location("_dr1_frontier", str(C7 / "frontier_src/train_clean_dreams_v1.py"))
dr1 = _ilu.module_from_spec(_sp_dr1); _sp_dr1.loader.exec_module(dr1)  # noqa: E402
import train_dreams_isorank_v1 as dir1  # noqa: E402
import train_mist2026_v2_multispec_gine as m2mod  # noqa: E402

# Override MAX_ATOMS / MAX_CUTS in dir1 helper cleanly for v2
dir1.MAX_ATOMS = 96
dir1.MAX_CUTS = 48
POPCNT_LUT = dir1.POPCNT_LUT


class DreaMSIsoRankV2Head(nn.Module):
    """Peak-Token x (5L GINE + 1-Cut Mass-Match + Gated FP6311 Substructure Token) Cross-Attention Reranker."""

    def __init__(self, d_model: int = 320, n_gine: int = 5, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d = d_model
        self.peak_proj = nn.Sequential(nn.Linear(dr1.DREAMS_D_MODEL + 3, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.spec_g_proj = nn.Sequential(nn.Linear(4 * dr1.DREAMS_D_MODEL, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.peak_refine = dir1.MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)

        self.atom_in = nn.Sequential(nn.Linear(dir1.ATOM_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.edge_in = nn.Sequential(nn.Linear(dir1.EDGE_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.gine_layers = nn.ModuleList([dir1.GINELayer(d_model, dropout=dropout) for _ in range(n_gine)])
        self.cut_proj = nn.Sequential(nn.Linear(2 * d_model + 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        # FP6311 substructure encoder (covers fused polycyclic rings & glycosides in np250!)
        self.fp_proj = nn.Sequential(
            nn.Linear(dr1.N_BITS_6311, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.tok_type_emb = nn.Embedding(3, d_model)  # 0=atom, 1=1-cut bridge, 2=fp6311 substructure token

        self.mass_bias_p2m = nn.Linear(4, n_heads, bias=False)
        self.mass_bias_m2p = nn.Linear(4, n_heads, bias=False)
        nn.init.normal_(self.mass_bias_p2m.weight, mean=0.8, std=0.1)
        nn.init.normal_(self.mass_bias_m2p.weight, mean=0.8, std=0.1)

        self.ca_p2m_1 = dir1.MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.ca_m2p_1 = dir1.MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.ca_p2m_2 = dir1.MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)
        self.ca_m2p_2 = dir1.MassBiasedCrossAttn(d_model, n_heads=n_heads, dropout=dropout)

        self.pool_p = nn.Linear(d_model, 1)
        self.pool_m = nn.Linear(d_model, 1)
        self.mol_g_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model))

        # Strictly spectrum-conditioned fusion (ZERO standalone mol-only linear path!)
        # Inputs: [u_p2m(d), u_m2p(d), u_p2m*u_m2p(d), g_spec*g_mol(d), g_spec*g_fp(d), phys7(7)] -> 5*d + 7
        self.score_head = nn.Sequential(
            nn.LayerNorm(5 * d_model + 7),
            nn.Linear(5 * d_model + 7, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.25), dtype=torch.float32))

    def encode_specs(self, p_raw: torch.Tensor, g_raw: torch.Tensor, spec_raw: torch.Tensor):
        pmz = spec_raw[:, 0:1, 0].clamp(min=1.0)
        mz = spec_raw[:, :, 0]
        it = spec_raw[:, :, 1]
        valid = mz > 0.0
        nl = (pmz - mz).clamp(min=0.0)
        p_meta = torch.stack([mz / 1000.0, nl / 1000.0, it], dim=-1).to(p_raw.dtype)
        p = self.peak_proj(torch.cat([p_raw, p_meta], dim=-1))
        p = self.peak_refine(p, p, valid)
        g = self.spec_g_proj(g_raw)
        return p, g, valid, spec_raw

    def encode_mols(self, gb: dict[str, torch.Tensor], fp6311: torch.Tensor, dev: torch.device):
        x = gb["x"].to(dev, non_blocking=True)
        src = gb["edge_src"].to(dev, non_blocking=True)
        dst = gb["edge_dst"].to(dev, non_blocking=True)
        ea = gb["edge_attr"].to(dev, non_blocking=True)
        h = self.atom_in(x)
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
        idx_a = torch.arange(max_a, device=dev).unsqueeze(0).expand(n_m, max_a)
        flat_idx = (ptr[:-1].unsqueeze(1) + idx_a).clamp(max=max(0, h.shape[0] - 1))
        a_pad[a_mask] = h[flat_idx[a_mask]]

        hu = h[c_u.clamp(max=max(0, h.shape[0] - 1))]
        hv = h[c_v.clamp(max=max(0, h.shape[0] - 1))]
        c_in = torch.cat([hu + hv, (hu - hv).abs(), c_m12.to(h.dtype) / 1000.0], dim=-1)
        c_tok = self.cut_proj(c_in) * c_mask.unsqueeze(-1).to(h.dtype)

        af = a_mask.unsqueeze(-1).to(h.dtype)
        g_mean = (a_pad * af).sum(dim=1) / af.sum(dim=1).clamp(min=1.0)
        g_max = a_pad.masked_fill(~a_mask.unsqueeze(-1), -1e4).max(dim=1).values
        g_mol = self.mol_g_proj(torch.cat([g_mean, g_max], dim=-1))

        g_fp = self.fp_proj(fp6311.to(dev, dtype=h.dtype, non_blocking=True))
        fp_tok = g_fp.unsqueeze(1)
        fp_mask = torch.ones((n_m, 1), dtype=torch.bool, device=dev)

        t0 = self.tok_type_emb(torch.zeros(1, dtype=torch.long, device=dev)).view(1, 1, self.d)
        t1 = self.tok_type_emb(torch.ones(1, dtype=torch.long, device=dev)).view(1, 1, self.d)
        t2 = self.tok_type_emb(torch.full((1,), 2, dtype=torch.long, device=dev)).view(1, 1, self.d)
        # Order: [atoms (max_a), fp_tok (1), cuts (max_c)] so cuts stay cleanly at tail
        m_tok = torch.cat([a_pad + t0, fp_tok + t2, c_tok + t1], dim=1)
        m_valid = torch.cat([a_mask, fp_mask, c_mask], dim=1)
        return m_tok, m_valid, g_mol, g_fp, c_m12, c_mask

    def score_pairs(
        self,
        p_tok: torch.Tensor,
        g_spec: torch.Tensor,
        p_valid: torch.Tensor,
        spec_raw: torch.Tensor,
        m_tok: torch.Tensor,
        m_valid: torch.Tensor,
        g_mol: torch.Tensor,
        g_fp: torch.Tensor,
        c_m12: torch.Tensor,
        c_mask: torch.Tensor,
    ) -> torch.Tensor:
        N, L_p, _ = p_tok.shape
        L_m = m_tok.shape[1]
        max_c = c_m12.shape[1]
        n_non_cut = L_m - max_c  # max_a + 1

        with torch.no_grad():
            mz = spec_raw[:, :, 0].float()
            it = spec_raw[:, :, 1].float()
            pmz = spec_raw[:, 0:1, 0].float()
            nl = (pmz - mz).clamp(min=0.0)
            frag_v = p_valid.clone()
            frag_v[:, 0] = False

            m1 = c_m12[:, :, 0].float().unsqueeze(1)
            m2 = c_m12[:, :, 1].float().unsqueeze(1)
            mz_u = mz.unsqueeze(2)
            nl_u = nl.unsqueeze(2)
            shifts = mz.new_tensor([-2.01565, -1.007825, 0.0, 1.007825, 2.01565])
            d_frag = torch.minimum(
                (mz_u.unsqueeze(-1) - m1.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
                (mz_u.unsqueeze(-1) - m2.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
            )
            d_nl = torch.minimum(
                (nl_u.unsqueeze(-1) - m1.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
                (nl_u.unsqueeze(-1) - m2.unsqueeze(-1) - shifts).abs().min(dim=-1).values,
            )
            d_min = torch.minimum(d_frag, d_nl)
            pair_ok = (frag_v.unsqueeze(2) & c_mask.unsqueeze(1)).float()
            mf = torch.stack([
                torch.exp(-d_min / 0.005) * pair_ok,
                torch.exp(-d_min / 0.015) * pair_ok,
                torch.exp(-d_min / 0.050) * pair_ok,
                torch.exp(-d_nl / 0.015) * pair_ok,
            ], dim=-1)

            p_hit_15 = mf[:, :, :, 1].max(dim=2).values
            p_hit_05 = mf[:, :, :, 0].max(dim=2).values
            p_hit_nl = mf[:, :, :, 3].max(dim=2).values
            it_f = it * frag_v.float()
            it_sum = it_f.sum(dim=1).clamp(min=1e-6)
            cnt_f = frag_v.float().sum(dim=1).clamp(min=1.0)
            c_hit_15 = mf[:, :, :, 1].max(dim=1).values
            cnt_c = c_mask.float().sum(dim=1).clamp(min=1.0)
            phys7 = torch.stack([
                (p_hit_15 * it_f).sum(dim=1) / it_sum,
                (p_hit_05 * it_f).sum(dim=1) / it_sum,
                (p_hit_nl * it_f).sum(dim=1) / it_sum,
                p_hit_15.sum(dim=1) / cnt_f,
                c_hit_15.sum(dim=1) / cnt_c,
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

        lp = self.pool_p(p2).squeeze(-1).float().masked_fill(~p_valid, -1e4)
        wp = torch.softmax(lp, dim=-1).to(p2.dtype).unsqueeze(-1)
        u_p2m = (p2 * wp).sum(dim=1)

        lm = self.pool_m(m2_t).squeeze(-1).float().masked_fill(~m_valid, -1e4)
        wm = torch.softmax(lm, dim=-1).to(m2_t.dtype).unsqueeze(-1)
        u_m2p = (m2_t * wm).sum(dim=1)

        feat = torch.cat([u_p2m, u_m2p, u_p2m * u_m2p, g_spec * g_mol, g_spec * g_fp, phys7.to(p2.dtype)], dim=-1)
        return self.score_head(feat).squeeze(-1).float()


class HardIsomerSlateV2Dataset(IterableDataset):
    """Streams (DreaMS spec, K=10 same-formula hard isomers, packed fp6311 [K, 789]) strictly from clean_pack_v4."""

    def __init__(self, pack_dir: Path, train_mols: np.ndarray, fp6311_packed: np.ndarray, k_cands: int = 10, seed: int = 42):
        super().__init__()
        self.pack_dir = pack_dir
        self.k_cands = k_cands
        self.seed = seed
        self.fp6311_packed = fp6311_packed

        fb = np.load(pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        fp = np.load(pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        groups: dict[bytes, list[int]] = defaultdict(list)
        for mi in train_mols.tolist():
            f = bytes(fb[int(fp[mi]) : int(fp[mi + 1])])
            if f:
                groups[f].append(mi)
        self.elig_mols: list[int] = []
        self.mol_to_grp: dict[int, np.ndarray] = {}
        for f, lst in groups.items():
            if len(lst) >= 2:
                arr = np.asarray(lst, dtype=np.int32)
                for mi in lst:
                    self.elig_mols.append(mi)
                    self.mol_to_grp[mi] = arr
        self.elig_arr = np.asarray(self.elig_mols, dtype=np.int32)

        is_env = np.load(pack_dir / "spec_is_enveda.npy", mmap_mode="r")
        ms_ptr = np.load(pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        np_fl = np.load(pack_dir / "mol_np_flag.npy", mmap_mode="r")
        w = np.ones(len(self.elig_arr), dtype=np.float64)
        for idx, mi in enumerate(self.elig_arr.tolist()):
            s0, s1 = int(ms_ptr[mi]), int(ms_ptr[mi + 1])
            if s1 > s0 and np.any(is_env[s0:s1] > 0):
                w[idx] *= 2.0
            if int(np_fl[mi]) > 0:
                w[idx] *= 2.0  # balanced NP + Enveda emphasis!
        self.probs = w / w.sum()

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * wid + int(time.time() * 100) % 997)

        sb = np.load(self.pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        sp = np.load(self.pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        ms_ptr = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        pk_ptr = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        pk_mz = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        pk_it = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")
        ad_id = np.load(self.pack_dir / "spec_adduct_id.npy", mmap_mode="r")
        md_id = np.load(self.pack_dir / "spec_mode.npy", mmap_mode="r")
        pmz_a = np.load(self.pack_dir / "spec_prec_mz.npy", mmap_mode="r")

        graph_cache: dict[int, dict[str, np.ndarray] | None] = {}

        def _get_graph(mi: int):
            if mi not in graph_cache:
                if len(graph_cache) > 50000:
                    graph_cache.clear()
                s = bytes(sb[int(sp[mi]) : int(sp[mi + 1])]).decode("ascii", "ignore")
                graph_cache[mi] = dir1.featurize_mol_graph_cuts(s)
            return graph_cache[mi]

        while True:
            mi = int(self.elig_arr[int(rng.choice(len(self.elig_arr), p=self.probs))])
            s0, s1 = int(ms_ptr[mi]), int(ms_ptr[mi + 1])
            if s1 <= s0:
                continue
            g_pos = _get_graph(mi)
            if g_pos is None:
                continue

            si = int(rng.integers(s0, s1))
            aid, mid = int(ad_id[si]), int(md_id[si])
            same_a = [j for j in range(s0, s1) if int(ad_id[j]) == aid]
            n_pick = min(len(same_a), int(rng.choice([1, 1, 2, 3])))
            picks = rng.choice(same_a, size=n_pick, replace=False).tolist() if n_pick > 1 else [si]
            sp_list = []
            for j in picks:
                p0, p1 = int(pk_ptr[j]), int(pk_ptr[j + 1])
                sp_list.append((pk_mz[p0:p1].astype(np.float32) * 1e-4, pk_it[p0:p1].astype(np.float32) / 65535.0, float(pmz_a[j])))
            fe = dr1.featurize_dreams_adduct_spectra(sp_list, aid, mid, max_peaks=100)

            grp = self.mol_to_grp[mi]
            others = grp[grp != mi]
            need = self.k_cands - 1
            if len(others) > 24:
                pool = rng.choice(others, size=min(len(others), 64), replace=False)
                fp_pos = self.fp6311_packed[mi, :512]
                pos_cnt = int(POPCNT_LUT[fp_pos].sum())
                pool_fps = self.fp6311_packed[pool, :512]
                inter = POPCNT_LUT[np.bitwise_and(pool_fps, fp_pos[None, :])].sum(axis=1)
                union = POPCNT_LUT[pool_fps].sum(axis=1) + pos_cnt - inter
                ord_t = np.argsort(-(inter / np.maximum(union, 1)))
                n_hard = min(need - 2, len(ord_t))
                hard_sel = pool[ord_t[:n_hard]].tolist()
                rem = pool[ord_t[n_hard:]]
                rand_sel = rng.choice(rem, size=min(need - len(hard_sel), len(rem)), replace=False).tolist() if len(rem) else []
                neg_ids = hard_sel + rand_sel
            elif len(others) >= need:
                neg_ids = rng.choice(others, size=need, replace=False).tolist()
            else:
                neg_ids = rng.choice(others, size=need, replace=True).tolist()

            c_graphs, c_mids = [g_pos], [mi]
            for ni in neg_ids:
                gn = _get_graph(int(ni))
                if gn is not None:
                    c_graphs.append(gn); c_mids.append(int(ni))
            while len(c_graphs) < self.k_cands:
                ri = int(self.elig_arr[int(rng.integers(0, len(self.elig_arr)))])
                gr = _get_graph(ri)
                if gr is not None and ri != mi:
                    c_graphs.append(gr); c_mids.append(ri)
            fp_pk = self.fp6311_packed[np.asarray(c_mids[: self.k_cands], dtype=np.int64)].copy()
            yield fe, c_graphs[: self.k_cands], fp_pk


def collate_slates_v2(batch):
    B = len(batch)
    K = len(batch[0][1])
    spec = torch.from_numpy(np.stack([b[0]["spec"] for b in batch], axis=0))
    nmass = torch.tensor([float(b[0]["nmass"]) for b in batch], dtype=torch.float32)
    adduct_id = torch.tensor([int(b[0]["adduct_id"]) for b in batch], dtype=torch.long)
    mode_id = torch.tensor([int(b[0]["mode_id"]) for b in batch], dtype=torch.long)
    ce_feats = torch.from_numpy(np.stack([b[0]["ce_feats"] for b in batch], axis=0))
    n_merged = torch.tensor([float(b[0]["n_merged"]) for b in batch], dtype=torch.float32)
    flat_graphs = [g for _, gs, _ in batch for g in gs]
    gb = dir1.batch_graphs(flat_graphs)
    fp_pk = torch.from_numpy(np.concatenate([b[2] for b in batch], axis=0))  # [B*K, 789] uint8
    return spec, nmass, adduct_id, mode_id, ce_feats, n_merged, gb, fp_pk, B, K


def build_fixed_val_slates_v2(pack_dir: Path, val_mols: np.ndarray, fp6311_packed: np.ndarray, n_val: int = 256, k_cands: int = 10):
    rng = np.random.default_rng(20261209)
    fb = np.load(pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
    fp = np.load(pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
    sb = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
    sp = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
    ms_ptr = np.load(pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
    pk_ptr = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
    pk_mz = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
    pk_it = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")
    ad_id = np.load(pack_dir / "spec_adduct_id.npy", mmap_mode="r")
    md_id = np.load(pack_dir / "spec_mode.npy", mmap_mode="r")
    pmz_a = np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r")

    groups: dict[bytes, list[int]] = defaultdict(list)
    for mi in val_mols.tolist():
        f = bytes(fb[int(fp[mi]) : int(fp[mi + 1])])
        if f:
            groups[f].append(mi)
    elig = [mi for f, lst in groups.items() if len(lst) >= k_cands for mi in lst]
    rng.shuffle(elig)

    slates = []
    for mi in elig:
        s0, s1 = int(ms_ptr[mi]), int(ms_ptr[mi + 1])
        if s1 <= s0: continue
        f = bytes(fb[int(fp[mi]) : int(fp[mi + 1])])
        others = [x for x in groups[f] if x != mi]
        if len(others) < k_cands - 1: continue
        g_pos = dir1.featurize_mol_graph_cuts(bytes(sb[int(sp[mi]) : int(sp[mi + 1])]).decode("ascii", "ignore"))
        if g_pos is None: continue
        negs = rng.choice(others, size=k_cands - 1, replace=False).tolist()
        cgs, cmids = [g_pos], [mi]
        ok = True
        for ni in negs:
            gn = dir1.featurize_mol_graph_cuts(bytes(sb[int(sp[ni]) : int(sp[ni + 1])]).decode("ascii", "ignore"))
            if gn is None: ok = False; break
            cgs.append(gn); cmids.append(int(ni))
        if not ok: continue
        si = int(rng.integers(s0, s1))
        p0, p1 = int(pk_ptr[si]), int(pk_ptr[si + 1])
        fe = dr1.featurize_dreams_adduct_spectra([(pk_mz[p0:p1].astype(np.float32) * 1e-4, pk_it[p0:p1].astype(np.float32) / 65535.0, float(pmz_a[si]))], int(ad_id[si]), int(md_id[si]), max_peaks=100)
        slates.append((fe, cgs, fp6311_packed[np.asarray(cmids, dtype=np.int64)].copy()))
        if len(slates) >= n_val: break
    return slates


@torch.no_grad()
def eval_val_slates_v2(dreams_net, head: DreaMSIsoRankV2Head, slates, dev: torch.device) -> dict[str, float]:
    head.eval()
    mrrs, mrrs_shuf, acc1s = [], [], []
    for lo in range(0, len(slates), 16):
        spec, nmass, aid, mid, ce, nm, gb, fp_pk, B, K = collate_slates_v2(slates[lo : lo + 16])
        spec_d = spec.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            p_raw, g_raw = dir1.extract_dreams_tokens(dreams_net, spec_d, nmass.to(dev), aid.to(dev), mid.to(dev), ce.to(dev), nm.to(dev))
            p_t, g_s, p_v, sp_r = head.encode_specs(p_raw, g_raw, spec_d)
            fp_bits = dr1.unpack_bits_little_gpu(fp_pk.to(dev), dr1.N_BITS_6311, out_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)
            m_t, m_v, g_m, g_fp, cm, cmk = head.encode_mols(gb, fp_bits, dev)
            sc = head.score_pairs(
                p_t.repeat_interleave(K, 0), g_s.repeat_interleave(K, 0), p_v.repeat_interleave(K, 0), sp_r.repeat_interleave(K, 0),
                m_t, m_v, g_m, g_fp, cm, cmk,
            ).view(B, K).cpu().numpy()
            if B >= 2:
                sh = torch.roll(torch.arange(B, device=dev), shifts=1)
                sc_sh = head.score_pairs(
                    p_t[sh].repeat_interleave(K, 0), g_s[sh].repeat_interleave(K, 0), p_v[sh].repeat_interleave(K, 0), sp_r[sh].repeat_interleave(K, 0),
                    m_t, m_v, g_m, g_fp, cm, cmk,
                ).view(B, K).cpu().numpy()
            else:
                sc_sh = np.zeros_like(sc)
        for i in range(B):
            rk = int((sc[i] > sc[i, 0]).sum()) + 1
            mrrs.append(1.0 / rk); acc1s.append(float(rk == 1))
            if B >= 2:
                mrrs_shuf.append(1.0 / (int((sc_sh[i] > sc_sh[i, 0]).sum()) + 1))
    head.train()
    return {
        "mrr": float(np.mean(mrrs)), "acc1": float(np.mean(acc1s)),
        "wrong_spec_mrr": float(np.mean(mrrs_shuf)) if mrrs_shuf else 0.0,
        "spec_signal": float(np.mean(mrrs) - (np.mean(mrrs_shuf) if mrrs_shuf else 0.0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--pack-dir", type=Path, default=C7 / "clean_pack_v4")
    ap.add_argument("--dreams-dir", type=Path, default=C7 / "dreams_v1_clean4")
    ap.add_argument("--out-dir", type=Path, default=C7 / "dreams_isorank_v2_clean4")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--k-cands", type=int, default=10)
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--n-gine", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
    a = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    forbid_csv = C7 / "frontier_src/zero_leak_forbidden_keys.csv"
    folds_arr, leak_info = m2mod.verify_and_mask_zero_leak_v2(a.pack_dir, extra_exclude_csvs=([forbid_csv] if forbid_csv.is_file() else ()))
    assert leak_info["forbidden_overlap"] == 0 and leak_info["cross_fold_leak"] == 0 and leak_info["synthetic_spectra_count"] == 0 and leak_info["n_forbidden_checked"] >= 700
    tr_mols = np.flatnonzero((folds_arr >= 0) & (folds_arr != a.fold))
    va_mols = np.flatnonzero(folds_arr == a.fold)
    print(f"[DreaMS-IsoRank-v2 f{a.fold}] ZERO-LEAK PASS | train={len(tr_mols):,} val={len(va_mols):,}", flush=True)

    fp6311_packed = dr1.load_pack_fp6311_packed(a.pack_dir)
    dr1.verify_fp6311_bitorder(a.pack_dir, fp6311_packed, dev)

    dr_ckpt = a.dreams_dir / f"clean_dreams_v1_fold{a.fold}_best_fp16.pt"
    dreams_net = dr1.CleanDreaMSNet().to(dev)
    ck = torch.load(dr_ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck.get("state_dict", ck))
    dreams_net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    dreams_net.eval()
    for p in dreams_net.parameters():
        p.requires_grad_(False)

    head = DreaMSIsoRankV2Head(d_model=a.d_model, n_gine=a.n_gine, n_heads=8, dropout=0.10).to(dev)
    n_par = sum(p.numel() for p in head.parameters())
    print(f"[DreaMS-IsoRank-v2 f{a.fold}] Frozen CleanDreaMS-v1 loaded | Trainable head params={n_par:,} ({n_par*2/1e6:.1f} MB fp16)", flush=True)

    val_slates = build_fixed_val_slates_v2(a.pack_dir, va_mols, fp6311_packed, n_val=256, k_cands=a.k_cands)
    ds = HardIsomerSlateV2Dataset(a.pack_dir, tr_mols, fp6311_packed, k_cands=a.k_cands, seed=1042 + a.fold * 131)
    dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, collate_fn=collate_slates_v2, pin_memory=True, persistent_workers=(a.workers > 0))
    it_dl = iter(dl)

    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.06, anneal_strategy="cos")

    best_mrr = -1.0
    best_p = a.out_dir / f"dreams_isorank_v2_fold{a.fold}_best_fp16.pt"
    last_p = a.out_dir / f"dreams_isorank_v2_fold{a.fold}_last_fp16.pt"
    t_tr = time.perf_counter()
    ce_acc, bce_acc, n_log = 0.0, 0.0, 0

    head.train()
    for step in range(1, a.steps + 1):
        spec, nmass, aid, mid, ce_f, nm, gb, fp_pk, B, K = next(it_dl)
        spec_d = spec.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            p_raw, g_raw = dir1.extract_dreams_tokens(
                dreams_net, spec_d, nmass.to(dev, non_blocking=True), aid.to(dev, non_blocking=True),
                mid.to(dev, non_blocking=True), ce_f.to(dev, non_blocking=True), nm.to(dev, non_blocking=True),
            )
            p_t, g_s, p_v, sp_r = head.encode_specs(p_raw, g_raw, spec_d)
            fp_bits = dr1.unpack_bits_little_gpu(fp_pk.to(dev, non_blocking=True), dr1.N_BITS_6311, out_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)
            m_t, m_v, g_m, g_fp, cm, cmk = head.encode_mols(gb, fp_bits, dev)

            scores = head.score_pairs(
                p_t.repeat_interleave(K, 0), g_s.repeat_interleave(K, 0), p_v.repeat_interleave(K, 0), sp_r.repeat_interleave(K, 0),
                m_t, m_v, g_m, g_fp, cm, cmk,
            ).view(B, K)

            temp = head.log_temp.exp().clamp(0.05, 2.0)
            loss_ce = F.cross_entropy(scores / temp, torch.zeros(B, dtype=torch.long, device=dev))

            sh = torch.roll(torch.arange(B, device=dev), shifts=1)
            pos_idx = torch.arange(0, B * K, K, device=dev)
            sc_wrong = head.score_pairs(
                p_t[sh], g_s[sh], p_v[sh], sp_r[sh],
                m_t[pos_idx], m_v[pos_idx], g_m[pos_idx], g_fp[pos_idx], cm[pos_idx], cmk[pos_idx],
            )
            loss_bce = (
                0.50 * F.binary_cross_entropy_with_logits(scores[:, 0], torch.ones_like(scores[:, 0]))
                + 0.25 * F.binary_cross_entropy_with_logits(sc_wrong, torch.zeros_like(sc_wrong))
                + 0.25 * F.binary_cross_entropy_with_logits(scores[:, 1:].reshape(-1), torch.zeros_like(scores[:, 1:].reshape(-1)))
            )
            loss = loss_ce + 0.35 * loss_bce

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        ce_acc += float(loss_ce.item()); bce_acc += float(loss_bce.item()); n_log += 1
        if step % 500 == 0 or step == 1:
            sps = step / max(time.perf_counter() - t_tr, 1e-3)
            print(f"[v2 f{a.fold} step {step:5d}/{a.steps}] ce={ce_acc/n_log:.4f} bce={bce_acc/n_log:.4f} temp={float(temp.item()):.3f} ({sps:.2f} st/s, ETA {(a.steps-step)/max(sps,1e-3)/60:.1f}m)", flush=True)
            ce_acc, bce_acc, n_log = 0.0, 0.0, 0

        if step % a.eval_every == 0 or step == a.steps:
            ev = eval_val_slates_v2(dreams_net, head, val_slates, dev)
            print(f"  [VAL v2 f{a.fold} step={step}] mrr={ev['mrr']:.4f} acc1={ev['acc1']:.4f} | wrong_spec={ev['wrong_spec_mrr']:.4f} spec_signal={ev['spec_signal']:+.4f}", flush=True)
            if ev["mrr"] > best_mrr:
                best_mrr = ev["mrr"]
                torch.save({
                    "arch": "DreaMSIsoRankV2Head", "fold": a.fold, "step": step, "d_model": a.d_model, "n_gine": a.n_gine, "val": ev,
                    "state_dict": {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in head.state_dict().items()},
                }, best_p)

    torch.save({
        "arch": "DreaMSIsoRankV2Head", "fold": a.fold, "step": a.steps, "d_model": a.d_model, "n_gine": a.n_gine,
        "state_dict": {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in head.state_dict().items()},
    }, last_p)
    print(f"[DONE v2 f{a.fold}] best_mrr={best_mrr:.4f} -> {best_p} ({best_p.stat().st_size/1e6:.1f} MB) in {(time.perf_counter()-t0)/60:.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
