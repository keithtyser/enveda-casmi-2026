"""Offline five-fold IsoCross-XXL inference for active database candidates.

The structure, spectrum, match and network code follows WS37
train_v19_isocross_xxl.py (SHA-256 6c6f05359e214371f0f9bc0d9fe7b0553ab620020c14397230c2f6adc28c3711).
Scan normalization and per-query DB isolation follow score_v19_isocross_xxl_bench.py
(SHA-256 9fcbabe96e7c8c0a737db459ab65941f05eb475ffcd7beb2edfd8696cb7a7787).
No training data, benchmark routing, labels or base-model scores enter the network.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from torch import nn
from torch.nn import functional as F

RUN = "v19_isocross_xxl"
SYNTH_RUN = "v19_isocross_xxl_synth"
DEV = ("val_np250_dev", "val_c3_dev200")
K, NS, NP, NC = 32, 6, 48, 96  # candidates, acquisitions, peaks, directed cuts
H = 1.00782503223
PROTON = 1.00727645232
ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Na", "K")
PT = Chem.GetPeriodicTable()
MASS = np.array([PT.GetMostCommonIsotopeMass(e) for e in ELEMENTS])
EIDX = {PT.GetAtomicNumber(e): i for i, e in enumerate(ELEMENTS)}
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
# v5 pack IDs, not the compact MIST IDs. The pack already corrected Enveda m/z.
OFFSETS = (PROTON, 22.9892207021, 38.9631579065, 18.0338255535,
           -17.0032882317, -35.0138529157, -0.00054857991, 2 * PROTON,
           PROTON, 22.9892207021, -PROTON, 44.9982028518, 34.9694012619,
           59.0138529158, -19.0178411363, -44.9971056915, -2 * PROTON,
           -PROTON, 33.0334912008, 42.0338255535, 20.9746677974,
           44.9982028518, PROTON, -PROTON)
DIMERS = {8, 9, 17, 21}
NEG = {10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 23}
CUT_DIM = 36


@dataclass
class Structure:
    formula: str
    fp: np.ndarray
    cuts: np.ndarray
    mass: np.ndarray


@lru_cache(maxsize=16384)
def structure(smiles: str) -> Structure | None:
    """Make both oriented fragments of each cut, retaining the original H counts.

    A ring pair is valid only if removing both edges disconnects the graph.
    Deterministic ordering avoids wall-clock-dependent fragment sets.
    """
    if not smiles or len(smiles) > 1200 or "." in smiles:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 0 < mol.GetNumAtoms() <= 160:
        return None
    Chem.RemoveStereochemistry(mol)
    n = mol.GetNumAtoms()
    atom = np.zeros((n, 12), dtype=np.int16)
    context = np.zeros((n, 4), dtype=np.float32)
    adj = [[] for _ in range(n)]
    for a in mol.GetAtoms():
        i, z = a.GetIdx(), a.GetAtomicNum()
        if z not in EIDX or a.GetIsotope():
            return None
        atom[i, EIDX[z]] = 1
        atom[i, 1] += a.GetTotalNumHs()
        context[i] = (z != 6, a.GetIsAromatic(), a.GetDegree() / 4,
                      sum(b.GetAtomicNum() != 6 for b in a.GetNeighbors()) / 3)
    bonds, bridges, pairs = [], [], set()
    for b in mol.GetBonds():
        i, u, v = b.GetIdx(), b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append((v, i))
        adj[v].append((u, i))
        bonds.append((u, v, b.GetIsConjugated(), b.GetIsAromatic()))
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
            bridges.append((i, -1, 0))
    for ring in mol.GetRingInfo().BondRings():
        if 4 <= len(ring) <= 7:
            for i, j in combinations(ring, 2):
                if set(bonds[i][:2]).isdisjoint(bonds[j][:2]):
                    pairs.add((min(i, j), max(i, j), len(ring)))

    def priority(cut):
        i, j, size = cut
        het = sum(context[u, 0] for bi in (i, j) if bi >= 0 for u in bonds[bi][:2])
        return -het, size, i, j

    # Give ring and acyclic cuts space even for large, substituted structures.
    bridges.sort(key=priority)
    rings = sorted(pairs, key=priority)
    ordered = bridges[:16] + rings + bridges[16:]
    membership, local = [], []
    for i, j, size in ordered:
        u, v, conjugated, aromatic = bonds[i]
        left = {u}
        todo = [u]
        for node in todo:
            for other, bi in adj[node]:
                if bi != i and bi != j and other not in left:
                    left.add(other)
                    todo.append(other)
        if v in left:
            continue
        mask = np.zeros(n, dtype=bool)
        mask[list(left)] = True
        # For double cuts average the two local environments on each side.
        left_env, right_env = context[u], context[v]
        if j >= 0:
            w, x, cj, aj = bonds[j]
            if (w in left) == (x in left):
                continue
            if x in left:
                w, x = x, w
            left_env, right_env = (left_env + context[w]) * .5, (right_env + context[x]) * .5
            conjugated, aromatic = (conjugated + cj) * .5, (aromatic + aj) * .5
        membership.extend((mask, ~mask))
        local.extend(((size / 7, conjugated, aromatic, len(left) / n, *left_env, *right_env),
                      (size / 7, conjugated, aromatic, 1 - len(left) / n, *right_env, *left_env)))
        if len(local) == NC:
            break
    take = np.asarray(membership, dtype=np.int16).reshape(-1, n)
    frag = take @ atom
    loss = atom.sum(0) - frag
    forms = np.concatenate((frag, loss), axis=1)
    masses = np.stack((frag @ MASS, loss @ MASS), axis=1)
    cuts = np.concatenate((forms, np.asarray(local).reshape(-1, 12)), axis=1)
    return Structure(rdMolDescriptors.CalcMolFormula(mol),
                     MORGAN.GetFingerprintAsNumPy(mol), cuts.astype(np.float32),
                     masses.astype(np.float32))


def acquisitions(specs, rng=None):
    """Reserve a scan per (polarity, CE band) before filling spare slots."""
    groups = defaultdict(list)
    dimers = []
    for sp in specs:
        mode = int(sp["mode"])
        if mode not in (0, 1):
            continue
        aid = int(sp.get("adduct_id", 22 if mode else 23))
        if aid in DIMERS:
            dimers.append(dict(sp, adduct_id={8: 0, 9: 1, 17: 10, 21: 11}[aid],
                               prec_mz=(float(sp["prec_mz"]) + OFFSETS[aid]) / 2))
            continue
        if not 0 <= aid < len(OFFSETS) or (aid in NEG) != (mode == 0):
            aid = 22 if mode else 23
        prec = float(sp["prec_mz"])
        if not math.isfinite(prec) or prec < 10:
            continue
        root = prec * (2 if aid in (7, 16) else 1) - OFFSETS[aid]
        # Singly charged product, with Na/K/Cl retention for the metal/Cl modes.
        carrier = OFFSETS[aid] if aid in (1, 2, 6, 12) else (PROTON if mode else -PROTON)
        mz, it = (np.asarray(sp[key], dtype=np.float64) for key in ("mz", "it"))
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz >= 10) & (mz <= root + carrier + 1.5)
        if not ok.any():
            continue
        mz, it = mz[ok], it[ok]
        ce = float(sp.get("ce_ev") or 0)
        ce = min(ce, 180.) if math.isfinite(ce) and ce > 0 else 0.
        band = 3 if ce == 0 else (0 if ce < 20 else 1 if ce < 40 else 2)
        sel = np.lexsort((mz, -it))[:NP]
        it, mz = it[sel] / it.max(), mz[sel]
        if rng is not None:
            it = it * np.exp(rng.normal(0, .09, len(it)))
            it /= it.max()
            mz = mz * (1 + rng.normal(0, 1.e-6, len(mz)))
        groups[band, mode].append((mz, it, root, carrier, aid, ce, float(bool(sp.get("is_ramp")))))
    if not groups and dimers:
        return acquisitions(dimers, rng)
    for g in groups.values():
        if rng is None:
            g.sort(key=lambda x: (-len(x[0]), x[4], x[5], x[2]))
        else:
            rng.shuffle(g)
    chosen = []
    for j in range(NS):
        for band, mode in sorted(groups):
            g = groups[band, mode]
            if j < len(g) and len(chosen) < NS:
                chosen.append((band, mode, *g[j]))
    peaks = np.zeros((NS, NP, 5), np.float32)
    cond = np.zeros((NS, 5), np.float32)
    for s, (band, mode, mz, it, root, carrier, aid, ce, ramp) in enumerate(chosen):
        # observed m/z, neutral fragment, corrected neutral loss, relative I, log I
        peaks[s, :len(it)] = np.stack((mz, mz - carrier, root - (mz - carrier),
                                       it, np.log1p(100 * it) / math.log(101)), axis=1)
        cond[s] = (aid, mode, band, ce / 100, ramp)
    return {"peaks": peaks, "cond": cond}


def candidates(mols):
    k = len(mols)
    fp = np.zeros((k, 2048), np.uint8)
    cuts = np.zeros((k, NC, CUT_DIM), np.float32)
    mass = np.zeros((k, NC, 2), np.float32)
    valid = np.zeros(k, bool)
    for i, m in enumerate(mols):
        if m is not None:
            valid[i] = True
            fp[i] = m.fp
            cuts[i, :len(m.cuts)] = m.cuts
            mass[i, :len(m.mass)] = m.mass
    return {"fp": fp, "cuts": cuts, "mass": mass, "valid": valid}


def collate(items):
    return {key: torch.from_numpy(np.stack([it[key] for it in items])) for key in items[0]}


def move(batch, device):
    return {k: x.to(device, non_blocking=True) for k, x in batch.items()}


def match_geometry(mass, cuts, peaks):
    """[B,S,2,K*C,P] for fragment and loss heads. Keep mass arithmetic in fp32.

    For each direction independently choose the nearest feasible H transfer.
    A positive delta on the fragment removes that many H from the loss.
    """
    target = mass.float().flatten(1, 2).transpose(1, 2)[:, None, :, :, None]
    obs = peaks[..., 1:3].float().transpose(2, 3).unsqueeze(-2)
    err = obs - target
    dh = (err / H).round()
    atoms = cuts[..., [1, 13]].float().flatten(1, 2).transpose(1, 2)[:, None, :, :, None]
    delta = err - dh * H
    expected = target + dh * H
    tol = (expected * 20.e-6).clamp_min(.005)
    hit = ((dh.abs() <= 2) & (dh >= -atoms) & (dh <= atoms.flip(2))
           & (target > 0) & (obs > 0) & (expected > 0) & (delta.abs() <= tol)
           & (peaks[:, :, None, None, :, 3] > 0))
    ppm = (delta * 1.e6 / expected.clamp_min(1.)).clamp(-100., 100.)
    # A signed ppm channel, absolute error bias and log-intensity prior.
    bias = (1.5 * peaks[:, :, None, None, :, 4] - .05 * ppm.abs()
            - .25 * dh.abs()).masked_fill(~hit, -1.e4)
    return bias, ppm / 20., dh.clamp(-2, 2) / 2., hit


def match_features(batch):
    """Share all model-independent FP32 evidence across folds for one chunk."""
    peaks, cuts, mass = batch["peaks"], batch["cuts"], batch["mass"]
    b, k, c, _ = cuts.shape
    s, n = peaks.shape[1:3]
    with torch.autocast(peaks.device.type, enabled=False):
        bias, ppm, dh, hit = match_geometry(mass, cuts, peaks)
        # Preserve per-scan evidence as well as joint attention across scans.
        weights = bias.softmax(-1) * hit
        has_hit = hit.any(-1).float()
        log_i = (weights * peaks[:, :, None, None, :, 4]).sum(-1)
        obs_ppm = (weights * ppm).sum(-1)
        obs_h = (weights * dh).sum(-1)
        attn_bias = bias.permute(0, 2, 3, 1, 4).reshape(b * 2, 1, k * c, s * n)
        active = has_hit.any(1).reshape(b * 2, 1, k * c, 1)
    return attn_bias, active, has_hit, log_i, obs_ppm, obs_h


@dataclass(frozen=True)
class XXLConfig:
    d: int = 384
    heads: int = 6
    dropout: float = .10
    peak_layers: int = 2
    ce_layers: int = 3
    cross_layers: int = 4
    set_layers: int = 4


class Block(nn.Module):
    """Pre-norm set attention. Padding never participates as a key."""
    def __init__(self, d, heads, drop):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
                                nn.Dropout(drop), nn.Linear(4 * d, d))

    def forward(self, x, valid):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, -1).transpose(1, 3).unbind(2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(x))


class PeakToCut(nn.Module):
    """Update directed cuts from peak keys and values within each query."""

    def __init__(self, d, heads, drop):
        super().__init__()
        if heads % 2 or d % heads:
            raise ValueError("Need equal fragment and loss groups of attention heads")
        self.heads = heads
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.peak_kv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(drop)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(),
                                nn.Dropout(drop), nn.Linear(2 * d, d))

    def group(self, x):
        # Split directions into batch rows, never into the token axis.
        b, length, d = x.shape
        h = self.heads
        return x.reshape(b, length, h, d // h).transpose(1, 2).reshape(
            b * 2, h // 2, length, d // h)

    def encode_peaks(self, peaks):
        key, value = self.peak_kv(peaks).chunk(2, dim=-1)
        return self.group(key), self.group(value)

    def forward(self, cut, kv, bias, active):
        b, length, d = cut.shape
        h = self.heads
        q = self.group(self.query(cut))
        out = F.scaled_dot_product_attention(q, *kv, attn_mask=bias)
        out = (out * active).reshape(b, h, length, d // h).transpose(1, 2)
        cut = cut + self.drop(self.proj(out.reshape(b, length, d)))
        return cut + self.drop(self.ff(cut))


class IsoCrossXXLNet(nn.Module):
    """Separate peak sequences, oriented cleavage queries and a full-slate head."""
    def __init__(self, cfg=XXLConfig()):
        super().__init__()
        self.cfg = cfg
        d, h, p = cfg.d, cfg.heads, cfg.dropout
        self.register_buffer("wavelengths", torch.logspace(-2.5, 3, 12), persistent=False)
        self.adduct = nn.Embedding(24, d)
        self.mode = nn.Embedding(2, d)
        self.energy = nn.Embedding(4, d)
        self.continuous_ce = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        self.peak_in = nn.Sequential(nn.Linear(53, d), nn.LayerNorm(d), nn.GELU())
        self.peak_blocks = nn.ModuleList(Block(d, h, p) for _ in range(cfg.peak_layers))
        self.graph = nn.Sequential(nn.Linear(2048, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.cut_in = nn.Sequential(nn.Linear(CUT_DIM, 128), nn.LayerNorm(128), nn.GELU())
        self.cut_block = Block(128, 4, p)
        self.to_cut = nn.Linear(128, d)
        self.cross_blocks = nn.ModuleList(PeakToCut(d, h, p) for _ in range(cfg.cross_layers))
        self.cut_emb = nn.Linear(d, 64)
        self.scan_emb = nn.Linear(d, 64)
        self.forward_intensity = nn.Sequential(nn.GELU(), nn.Linear(64, 2))
        # Feed scan-specific fragment and loss measurements alongside the cut state.
        self.evidence = nn.Sequential(nn.Linear(64 + 10, 64), nn.GELU(), nn.Linear(64, 64))
        self.pool = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))
        self.scan_fuse = nn.Sequential(nn.Linear(128 + 4 + d, d), nn.LayerNorm(d), nn.GELU())
        self.ce_blocks = nn.ModuleList(Block(d, h, p) for _ in range(cfg.ce_layers))
        self.slate_blocks = nn.ModuleList(Block(d, h, p) for _ in range(cfg.set_layers))
        self.score = nn.Sequential(nn.LayerNorm(d * 3), nn.Linear(d * 3, d),
                                   nn.GELU(), nn.Dropout(p), nn.Linear(d, 1))

    def encode_scans(self, peaks, cond):
        b, s, n, _ = peaks.shape
        valid = peaks[..., 3] > 0
        with torch.autocast(peaks.device.type, enabled=False):
            m = peaks[..., [0, 2]].float().unsqueeze(-1)
            phase = (torch.remainder(m, self.wavelengths) / self.wavelengths * (2 * math.pi)).flatten(-2)
            x = torch.cat([peaks[..., :3] / 1000, peaks[..., 3:], phase.sin(), phase.cos()], dim=-1)
        meta = (self.adduct(cond[..., 0].long()) + self.mode(cond[..., 1].long())
                + self.energy(cond[..., 2].long()) + self.continuous_ce(cond[..., 3:]))
        x = self.peak_in(x)
        meta = meta.to(x.dtype)
        x = torch.cat([meta.unsqueeze(2), x + meta.unsqueeze(2)], 2).reshape(b * s, n + 1, -1)
        mask = F.pad(valid.flatten(0, 1), (1, 0), value=True)
        for block in self.peak_blocks:
            x = block(x, mask)
        x = x.reshape(b, s, n + 1, -1)
        # Reuse each layer's keys and values for every chunk of this query.
        pk = x[:, :, 1:].flatten(1, 2)
        return x[:, :, 0], [block.encode_peaks(pk) for block in self.cross_blocks], valid.any(2)

    def encode_candidates(self, batch, scans=None, geometry=None):
        peaks, cuts, mass = batch["peaks"], batch["cuts"], batch["mass"]
        b, k, c, _ = cuts.shape
        s = peaks.shape[1]
        meta, pk, scan_ok = self.encode_scans(peaks, batch["cond"]) if scans is None else scans
        root = self.graph(batch["fp"].float())
        cut_ok = mass[..., 0] > 0
        cut = self.cut_in(torch.cat([torch.log1p(cuts[..., :24]), cuts[..., 24:]], -1))
        # A permanent zero token keeps even a molecule with no legal cuts finite.
        cut = self.cut_block(F.pad(cut.flatten(0, 1), (0, 0, 1, 0)),
                             F.pad(cut_ok.flatten(0, 1), (1, 0), value=True))[:, 1:]
        cut = self.to_cut(cut.reshape(b, k * c, 128))
        if geometry is None:
            geometry = match_features(batch)
        attn_bias, active, has_hit, log_i, obs_ppm, obs_h = geometry
        # Each group of three heads shares one physical mask. B never
        # enters the key length. Only the cut axis spans the candidates.
        attn_bias = attn_bias.to(cut.dtype)
        for block, kv in zip(self.cross_blocks, pk):
            cut = block(cut, kv, attn_bias, active)
        values = self.cut_emb(cut)[:, None].expand(-1, s, -1, -1)
        env = values + self.scan_emb(meta)[:, :, None]
        prediction = self.forward_intensity(env).sigmoid().transpose(2, 3)
        stats = torch.stack((has_hit, obs_ppm, obs_h, log_i, prediction.float() - log_i), -1)
        stats = stats.transpose(2, 3).reshape(b, s, k * c, 10)
        evidence = self.evidence(torch.cat((values, stats.to(values.dtype)), -1))
        features = (env + evidence).reshape(b, s, k, c, 64)
        valid = cut_ok[:, None, :, :]
        lit = has_hit.amax(2).reshape(b, s, k, c)
        gate = self.pool(features).squeeze(-1).float() + 2 * lit
        w = gate.masked_fill(~valid, -1.e4).softmax(-1) * valid
        pooled = (features * w[..., None].to(features.dtype)).sum(-2)
        matched = (features * lit[..., None].to(features.dtype)).sum(-2) / lit.sum(-1, keepdim=True).clamp_min(1.)
        coverage = torch.stack((has_hit, log_i), -1).reshape(b, s, 2, k, c, 2).sum(-2)
        coverage = coverage.transpose(2, 3).flatten(-2) / valid.sum(-1, keepdim=True).clamp_min(1)
        z = self.scan_fuse(torch.cat([pooled, matched, coverage, meta[:, :, None].expand(-1, -1, k, -1)], -1))
        # Let the same candidate compare intensity patterns across all observed CE bins.
        x = torch.cat([root.unsqueeze(2), z.transpose(1, 2)], 2).reshape(b * k, s + 1, -1)
        mask = F.pad(scan_ok[:, None, :].expand(-1, k, -1).reshape(b * k, s), (1, 0), value=True)
        for block in self.ce_blocks:
            x = block(x, mask)
        return x[:, 0].reshape(b, k, -1)

    def rank(self, x, valid):
        for block in self.slate_blocks:
            x = block(x, valid)
        mask = valid.unsqueeze(-1)
        mean = (x * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        high = x.masked_fill(~mask, -1.e4).amax(1, keepdim=True)
        y = self.score(torch.cat([x, x - mean, x - high], -1)).squeeze(-1)
        return y.float().masked_fill(~valid, -1.e9)

    def forward(self, batch):
        return self.rank(self.encode_candidates(batch), batch["valid"])


def native_bf16(device):
    return (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
            and torch.cuda.is_bf16_supported())


def amp(device):
    dtype = torch.bfloat16 if native_bf16(device) else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda")


def featurize(specs, smiles, device):
    """Build the query's RDKit cuts and scan tensors once for all folds."""
    mols = [structure(str(sm)) for sm in smiles]
    if not any(mols):
        return None
    obs = acquisitions(specs)
    if not obs["peaks"].any():
        return None
    obs = move(collate([obs]), device)
    valid = torch.tensor([[m is not None for m in mols]], device=device)
    return mols, obs, valid


@torch.inference_mode()
def score_candidates(models, specs, smiles, device, *, chunk_size=32, synth_models=None):
    """Share each geometry chunk. Rank the full slate separately in every fold."""
    if chunk_size < 1 or not models or (synth_models is not None and not synth_models):
        raise ValueError("Need at least one model per ensemble and a positive chunk size")
    device = torch.device(device)
    features = featurize(specs, smiles, device)
    if features is None:
        shape = (len(smiles),) if synth_models is None else (2, len(smiles))
        return np.full(shape, -1.e9, dtype=np.float32)
    mols, obs, valid = features
    nets = models if synth_models is None else [*models, *synth_models]
    chunks = [[] for _ in nets]
    with amp(device):
        scans = [net.encode_scans(**obs) for net in nets]
        for i in range(0, len(mols), chunk_size):
            batch = {**obs, **move(collate([candidates(mols[i:i + chunk_size])]), device)}
            geom = match_features(batch)
            for net, scan, rows in zip(nets, scans, chunks):
                rows.append(net.encode_candidates(batch, scan, geom))
        scores = [net.rank(torch.cat(rows, dim=1), valid) for net, rows in zip(nets, chunks)]
    if synth_models is not None:
        # Keep the two logit scales separate until DB standardization in the overlay.
        groups = (scores[:len(models)], scores[len(models):])
        return torch.stack([torch.stack(group).mean(0)[0] for group in groups]).cpu().numpy()
    out = torch.stack(scores).mean(0)[0].cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite XXL scores")
    return out


# Fingerprint the local clean_train_pack_v5 release, including both identity
# columns, their row alignment to spectra/SMILES, and the Tier-1 allowlist.
FOLD_SHA = "8c9465bdf8deba73b1e957955817cf0ec54cd8d853ef77197dad677efe52316e"
INPUT_SHA = "0cd0cae879796f663e4b6fea411378ee871f8578e5ef50e4d1551ce51d68722f"
# All five released folds recorded the same training mask, hard isomers,
# excluded identities and reserved development candidates.
RELEASE_AUDIT = {
    "mask_sha256": "cd51c82bac664a8f082efb9a040690ce191d6378f98af5ea945ef17da7eb8ff2",
    "hard_sha256": "3dbd5c183bce0b4575df52a92f37bc8844b5585cf85dce372f6149dde3e51fbe",
    "protected_sha256": "306a60ca7546bc681e16fc0b48f9bd86611c5af0531fd2d138281d47b6bdb643",
    "dev_slate_keys_sha256": "99f0513f2a8db64e1e7cd928b06e1ab547587bb6911b97ac6cdbd162853f1bfa",
    "synth_frac": 0.0,
}


# v5 pack order and aliases from ver30_common. Keep this scorer independent
# of the older trainer, FM models, and Long11 checkpoints.
ADDUCT_IDS = {s: i for i, s in enumerate((
    "[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M]+", "[M+2H]2+", "[2M+H]+", "[2M+Na]+", "[M-H]-", "[M+CH2O2-H]-",
    "[M+Cl]-", "[M+C2H4O2-H]-", "[M-H2O-H]-", "[M-CO2-H]-", "[M-2H]2-",
    "[2M-H]-", "[M+CH4O+H]+", "[M+C2H3N+H]+", "[M+Na-2H]-", "[2M+CH2O2-H]-",
    "<UNK_POS>", "<UNK_NEG>",
))}
ADDUCT_IDS.update({
    "[M+FA-H]-": 11, "[M+HCOO]-": 11, "[M+HCOOH-H]-": 11,
    "[M+HAc-H]-": 13, "[M+Hac-H]-": 13, "[M+CH3COO]-": 13, "[M+CH3COOH-H]-": 13,
    "[M+H-H2O]+": 4, "[M+H-2H2O]+": 5, "[M-H-H2O]-": 14, "[M-H-CO2]-": 15,
    "[M+ACN+H]+": 19, "[M+CH3CN+H]+": 19, "[M+MeOH+H]+": 18, "[M+CH3OH+H]+": 18,
})


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def normalize(raw, did=""):
    """Keep product peaks. Use a monomer precursor if all scans are dimers."""
    out, fallback = [], []
    for sp in raw:
        mz = sp.get("mz", sp.get("ms2_mzs", sp.get("mzs")))
        it = sp.get("it", sp.get("ms2_normalized_intensities", sp.get("intensities", sp.get("ints"))))
        if mz is None or it is None:
            continue
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        prec = float(sp.get("prec_mz", sp.get("precursor_mz", 0)))
        require(mz.shape == it.shape and mz.ndim == 1, "Mismatched spectrum arrays")
        good = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not good.any() or not np.isfinite(prec) or prec <= 10:
            continue
        polarity = str(sp.get("mode", sp.get("ionization_mode", ""))).strip().lower()
        aid = sp.get("adduct_id")
        if aid is None or pd.isna(aid):
            neg = polarity.startswith("neg") or polarity in ("0", "0.0", "-", "-1")
            adduct = str(sp.get("adduct", sp.get("adduct_str", ""))).strip()
            aid = ADDUCT_IDS.get(adduct, 23 if neg or adduct.endswith("-") else 22)
        aid = int(aid)
        require(0 <= aid < len(OFFSETS), f"Bad pack adduct {aid}")
        # Match the XXL trainer's acquisitions() when the recorded mode and
        # adduct conflict. Keep the measured polarity and mark the adduct unknown.
        mode = int(aid not in NEG)
        if polarity in ("1", "1.0", "pos", "positive", "+"):
            mode = 1
        elif polarity in ("0", "0.0", "neg", "negative", "-", "-1"):
            mode = 0
        if mode != int(aid not in NEG):
            print(f"WARNING: {did} adduct {aid} conflicts with mode {mode}, using unknown adduct",
                  flush=True)
            aid = 22 if mode else 23
        target = out
        if aid in DIMERS:
            aid = {8: 0, 9: 1, 17: 10, 21: 11}[aid]
            prec = (prec + OFFSETS[aid]) / 2.
            target = fallback
        ce = sp.get("ce_ev", sp.get("collision_energy_ev", sp.get("ce")))
        vals = np.asarray(ce, float).ravel()
        vals = vals[np.isfinite(vals) & (vals >= 0) & (vals <= 300)]
        inst = sp.get("inst_id")
        target.append(dict(mz=mz[good], it=it[good], prec_mz=prec, adduct_id=aid, mode=mode,
                           ce_ev=float(vals.mean()) if len(vals) else -1.,
                           inst_id=0 if pd.isna(inst) else int(inst),
                           is_ramp=bool(sp.get("is_ramp", False) or len(vals) > 1)))
    return out or fallback


def decode_weight(w):
    if not isinstance(w, dict):
        return w.float()
    if not w["__q8__"] or w["q"].dtype != torch.int8 or w["s"].dtype != torch.float16:
        raise ValueError("Malformed Q8 tensor")
    q, s, g = w["q"], w["s"].float(), w["group"]
    if (q.ndim != 2 or not isinstance(g, int) or not 1 <= g <= q.shape[1]
            or s.shape != (len(q), math.ceil(q.shape[1] / g))):
        raise ValueError("Wrong Q8 scale shape")
    if not torch.all(torch.isfinite(s) & (s > 0)):
        raise ValueError("Invalid Q8 scales")
    if s.shape[1] == 1:
        return q.float() * s
    return q.float() * s.repeat_interleave(g, dim=1)[:, :q.shape[1]]


def validate_checkpoint(ck, fold, *, synthetic=False):
    """Reject a different split, model or non-C3 development selection."""
    meta = ck["meta"]
    # WS52 reuses the synthetic slot for a real-only polish of a WS37 parent.
    # Check the export's lineage and apply every real-run audit pin below.
    if synthetic and meta.get("kind") in ("polish", "soup") and meta["audit"].get("synth_frac") == 0:
        parent = meta.get("parent_meta", {})
        require(meta.get("selection_panel") == DEV[1] and parent.get("fold") == fold
                and parent.get("audit", {}).get("fold") == fold
                and parent.get("fold_sha256") == FOLD_SHA and parent.get("pack_sha256") == INPUT_SHA
                and all(re.fullmatch("[0-9a-f]{64}", meta.get(key, ""))
                        for key in ("parent_sha256", "fp32_state_sha256")),
                "Invalid WS52 IsoCross parent or export provenance")
        synthetic = False
    # WS37 uses RUN inside the checkpoint even for its synthetic output directory.
    names = (RUN, SYNTH_RUN) if synthetic else (RUN,)
    if (ck.get("model") not in names or fold not in range(5) or ck["fold"] != fold or meta["fold"] != fold
            or meta.get("fold_sha256") != FOLD_SHA or meta.get("pack_sha256") != INPUT_SHA
            or set(meta["dev_mrr25"]) != set(DEV) or ck["cfg"] != asdict(XXLConfig())
            or ck["format"] != "q8" or meta["dev_mrr25"][DEV[0]] is not None
            or meta["dev_mrr25"][DEV[1]] is None
            or not 0 <= meta["dev_mrr25"][DEV[1]] <= 1
            or meta["score"] != meta["dev_mrr25"][DEV[1]]):
        raise ValueError(f"Unexpected XXL checkpoint provenance for fold {fold}")
    audit = meta["audit"]
    require(audit["fold"] == fold, "Invalid XXL fold audit")
    for key, value in RELEASE_AUDIT.items():
        if synthetic and key in ("synth_frac", "dev_slate_keys_sha256"):
            continue
        require(audit.get(key) == value, f"Unexpected XXL training audit {key}")
    if synthetic:
        # WS37 excludes synthetic identities from dev decoys before it hashes them.
        require(0 < audit.get("synth_frac", 0) <= 1 and audit.get("synth_overlap") == 0
                and audit.get("synth_molecules", 0) > 0 and audit.get("synth_audit_id")
                and re.fullmatch("[0-9a-f]{24}", audit.get("synth_run_id", ""))
                and all(re.fullmatch("[0-9a-f]{64}", audit.get(k, ""))
                        for k in ("manifest_sha256", "dev_slate_keys_sha256")),
                "Invalid XXL synthetic corpus audit")
    return {key: audit[key] for key in RELEASE_AUDIT}


def load_model(path, device, fold):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint(ck, fold, synthetic=Path(path).parent.name == SYNTH_RUN)
    net = IsoCrossXXLNet(XXLConfig(**ck["cfg"]))
    net.audit = ck["meta"]["audit"]
    net.mask_sha256 = net.audit["mask_sha256"]
    net.format = ck["format"]
    state = {}
    for n, w in ck["state_dict"].items():
        value = decode_weight(w)
        if isinstance(w, dict) != (value.ndim == 2):
            raise ValueError("Weight format disagrees with checkpoint")
        require(torch.isfinite(value).all(), f"Non-finite XXL weight {n}")
        state[n] = value
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()


def load_ensemble(paths, device):
    """Load ordered, independently audited Q8 folds 0 through 4."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    paths = list(paths)
    require(len(paths) == 5, "Expected five XXL checkpoint paths in fold order")
    models = [load_model(path, device, fold) for fold, path in enumerate(paths)]
    shared = ("synth_frac", "synth_run_id", "synth_molecules", "synth_audit_id",
              "manifest_sha256", "dev_slate_keys_sha256")
    require(all(m.audit.get(k) == models[0].audit.get(k) for m in models[1:] for k in shared),
            "Inconsistent XXL corpus or dev roster across folds")
    return models


def score_db_query(query, models, device, *, synth_models=None):
    """Keep the DB attention set isolated. Restore aliases and missing scores."""
    names = np.asarray(query["smis"], dtype=str)
    db = np.asarray(query["in_db"], dtype=bool)
    require(names.ndim == 1 and db.shape == names.shape, "XXL candidate alignment error")
    shape = (len(names),) if synth_models is None else (2, len(names))
    scores = np.full(shape, np.nan, dtype=np.float32)
    if not db.any():
        return scores
    # V6 spectra already include any calibration correction. During standalone
    # replay WS37 can also consume a list of unprocessed parquet records.
    scans = query.get("specs", query.get("rows", query.get("row")))
    if isinstance(scans, dict):
        scans = [scans]
    require(scans is not None, "Missing XXL scans")
    require(all(str(sp.get("molecule_id", query["mid"])) == str(query["mid"]) for sp in scans),
            "XXL scan roster mismatch")
    specs = normalize(scans)
    if specs:
        unique, undo = np.unique(names[db], return_inverse=True)
        values = score_candidates(models, specs, unique.tolist(), device, chunk_size=K,
                                  synth_models=synth_models)
        require(values.shape == shape[:-1] + unique.shape, "XXL output shape mismatch")
        valid = np.isfinite(values) & (values > -1.e8)
        scores[..., db] = np.where(valid, values, np.nan)[..., undo]
    return scores


@torch.inference_mode()
def score_xxl(queries, paths, device):
    """Return one DB vector per query, or two rows (real, synth) for ten paths."""
    paths = list(paths)
    synth_models = None
    if len(paths) == 10:
        groups = {name: [p for p in paths if Path(p).parent.name == name]
                  for name in (RUN, SYNTH_RUN)}
        require(all(len(group) == 5 for group in groups.values()),
                "Expected five real and five synthetic XXL folds")
        paths = groups[RUN]
        synth_models = load_ensemble(groups[SYNTH_RUN], device)
    models = load_ensemble(paths, device)
    return [score_db_query(query, models, device, synth_models=synth_models) for query in queries]
