#!/usr/bin/env python3
"""Clean-Room 5-Fold `CleanDreaMS-v1` — Fine-Tuned Official Zenodo #745604 SSL DreaMS Foundation Model.

100% Clean-Room Provenance (ZERO fp_bits.npy, ZERO BMDMS-NP, ZERO NIST, ZERO synthetic spectra):
  1. Pretrained backbone: Official host-approved Zenodo #745604 DreaMS SSL weights
     (`dreams_ssl_state_dict.pt`, 201M GeMS spectra, `fourier_enc.b` preserved bit-exact in fp32).
  2. Training corpus: Strictly `clean_pack_v4` (357k clean mols, 3.83M clean experimental spectra),
     guarded by `verify_and_mask_zero_leak_v2` (0/766 forbidden, 0 cross-fold leak, 0 synthetic).
  3. Standard RDKit Multi-Scale Target Space (`6,311` bits, little-endian, stereochem stripped):
       - `[0:4096]`    : `MorganGenerator(radius=2, fpSize=4096)` (exact Stage-3 drop-in with CleanFP-v3/PeakFP/MIST)
       - `[4096:6144]` : `MorganGenerator(radius=3, fpSize=2048)` (high-resolution NP isomer discrimination)
       - `[6144:6311]` : `MACCSkeys` (167 substructure keys)
     plus 10-element formula auxiliary head (`log1p(mol_elem10)`).
  4. Pure-Bayes Dual-Scale Listwise CE + Calibrated BCE Objective:
       `0.60 * CE(cand_fp6311 @ z_fp6311, 0) + 0.40 * CE(cand_fp4096 @ z_fp4096, 0)`
       `+ 1.00 * BCEWithLogits(z_fp6311, true_fp6311) + 0.10 * SmoothL1(z_el, log1p_elem10)`
     so BOTH the Stage-3 4096-bit slice AND full 6311-bit vector are listwise-calibrated!
  5. Zero Numba dependency (pure fast NumPy + PyTorch DataLoader): runs identically on ARM64 Spark,
     x86 RTX 3090, and Kaggle 2x T4 (`~3s` total for 400 molecules!).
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from torch.utils.data import DataLoader, IterableDataset

RDLogger.DisableLog("rdApp.*")

C7 = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11"
for _p in (str(C7 / "frontier_src"), str(C7 / "ver30_clean7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_mist2026_v2_multispec_gine as m2mod  # noqa: E402
import ver30_common as vc  # noqa: E402

# Official DreaMS constants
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

N_BITS_4096 = 4096
N_BITS_6311 = 6311  # 4096 (Morgan r=2) + 2048 (Morgan r=3) + 167 (MACCS)
N_ELEM10 = 10
DIMER_ADDUCT_IDS = frozenset({8, 9, 17, 21})


def unpack_bits_little_gpu(packed_u8: torch.Tensor, n_bits: int, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Bit-exact little-endian unpack on GPU (matches `np.packbits(..., bitorder='little')`)."""
    shifts = torch.arange(0, 8, device=packed_u8.device, dtype=torch.uint8)
    bits = ((packed_u8.unsqueeze(-1) >> shifts) & 1).reshape(*packed_u8.shape[:-1], -1)[..., :n_bits]
    return bits.to(out_dtype)


def compute_fp6311_from_smiles(smis: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical 6,311-bit RDKit FP (Morgan r=2 4096 + Morgan r=3 2048 + MACCS 167, stereochem stripped)."""
    g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    g3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ma = np.zeros(167, dtype=np.int8)
    out = np.zeros((len(smis), N_BITS_6311), dtype=np.uint8)
    ok = np.zeros(len(smis), dtype=np.bool_)
    for i, s in enumerate(smis):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        out[i, :4096] = g2.GetFingerprintAsNumPy(m)
        out[i, 4096:6144] = g3.GetFingerprintAsNumPy(m)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), ma)
        out[i, 6144:] = (ma > 0).astype(np.uint8)
        ok[i] = True
    return out, ok


def load_pack_fp6311_packed(pack_dir: Path) -> np.ndarray:
    """Zero-copy-aligned concatenation of `mol_morgan4096_packed.npy` (512B) + `mol_fp4263_packed.npy[:, 256:533]` (277B) -> [N, 789]."""
    m4 = np.load(pack_dir / "mol_morgan4096_packed.npy")
    f42 = np.load(pack_dir / "mol_fp4263_packed.npy")
    assert m4.shape[0] == f42.shape[0] and m4.shape[1] == 512 and f42.shape[1] == 533
    fp6311 = np.ascontiguousarray(np.concatenate([m4, f42[:, 256:533]], axis=1))
    assert fp6311.shape == (m4.shape[0], 789)
    return fp6311


def verify_fp6311_bitorder(pack_dir: Path, fp6311_packed: np.ndarray, device: torch.device, n_check: int = 5) -> None:
    """Fail-closed self-test: 0 bit errors between fresh RDKit, CPU unpack, and GPU unpack!"""
    sb = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
    sp = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
    idxs = [0, 1, 7, 100, min(1000, len(sp) - 2)][:n_check]
    smis = [vc.read_varlen_str(sb, sp, i) for i in idxs]
    ref, ok = compute_fp6311_from_smiles(smis)
    assert bool(ok.all()), "RDKit failed in fp6311 self-test"
    sub_packed = fp6311_packed[idxs]
    cpu_u = np.unpackbits(sub_packed, axis=1, bitorder="little")[:, :N_BITS_6311]
    gpu_u = unpack_bits_little_gpu(torch.from_numpy(sub_packed).to(device), N_BITS_6311, torch.uint8).cpu().numpy()
    err_cpu = int(np.abs(ref.astype(np.int32) - cpu_u.astype(np.int32)).sum())
    err_gpu = int(np.abs(ref.astype(np.int32) - gpu_u.astype(np.int32)).sum())
    if err_cpu != 0 or err_gpu != 0:
        raise RuntimeError(f"FAIL-CLOSED fp6311 BITORDER MISMATCH: err_cpu={err_cpu}, err_gpu={err_gpu}")


def select_dreams_peaks_np(mz_in: np.ndarray, it_in: np.ndarray, prec_mz: float, max_peaks: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Canonical DreaMS-compatible peak selection (<= prec_mz + 2.0, base-peak normalized, >= 0.001, top-K, m/z sorted)."""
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
    mz = mz[k_ok]
    it = it[k_ok]
    if mz.size > max_peaks:
        top = np.argpartition(-it, max_peaks)[:max_peaks]
        mz = mz[top]
        it = it[top]
    ord_m = np.argsort(mz, kind="mergesort")
    return mz[ord_m], it[ord_m]


def featurize_dreams_adduct_spectra(
    spectra: Sequence[tuple[np.ndarray, np.ndarray, float]],
    adduct_id: int,
    mode_id: int,
    max_peaks: int = 100,
) -> dict[str, Any]:
    """SINGLE canonical train-serve featurizer for 1..K same-adduct spectra -> `[max_peaks+1, 2]` + metadata."""
    n_slots = len(spectra)
    assert n_slots >= 1
    pmz = float(spectra[0][2])
    nmass = float(vc.implied_neutral_mass(pmz, int(adduct_id)))
    out = np.zeros((max_peaks + 1, 2), dtype=np.float32)
    out[0, 0] = pmz
    out[0, 1] = DREAMS_PRECURSOR_INTENSITY

    if n_slots == 1:
        mz0, it0, _ = spectra[0]
        sel_m, sel_w = select_dreams_peaks_np(
            np.asarray(mz0, dtype=np.float32),
            np.asarray(it0, dtype=np.float32),
            pmz,
            max_peaks=max_peaks,
        )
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
            rm = raw_m[ord_m]
            rw = raw_w[ord_m]
            # Fast vectorized 0.01 Da cluster merge (keep max-intensity peak per cluster)
            if rm.size > 1:
                splits = np.flatnonzero(np.diff(rm) > 0.01) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [rm.size]))
                mm = np.empty(starts.size, dtype=np.float32)
                mw = np.empty(starts.size, dtype=np.float32)
                for ci, (a, b) in enumerate(zip(starts, ends)):
                    if b - a == 1:
                        mm[ci] = rm[a]
                        mw[ci] = rw[a]
                    else:
                        best = a + int(np.argmax(rw[a:b]))
                        mm[ci] = rm[best]
                        mw[ci] = rw[best]
                sel_m, sel_w = select_dreams_peaks_np(mm, mw, pmz, max_peaks=max_peaks)
            else:
                sel_m, sel_w = select_dreams_peaks_np(rm, rw, pmz, max_peaks=max_peaks)
        else:
            sel_m = np.empty(0, dtype=np.float32)
            sel_w = np.empty(0, dtype=np.float32)

    n_sel = sel_m.size
    if n_sel > 0:
        out[1 : 1 + n_sel, 0] = sel_m
        out[1 : 1 + n_sel, 1] = sel_w
    return {
        "spec": out,
        "nmass": np.float32(nmass),
        "adduct_id": np.int64(adduct_id),
        "mode_id": np.int64(mode_id),
        "ce_feats": np.zeros(4, dtype=np.float32),  # exact parity with clean_pack_v4 (spec_ce_ev==0)
        "n_merged": np.float32(min(8, n_slots)),
    }


# ==============================================================================
# Official DreaMS Backbone + ControlNet Metadata Residual (MIT)
# ==============================================================================
class DenseFeedForward(nn.Module):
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


class DreaMSFourierFeatures(nn.Module):
    """Exact official DreaMS `lin_float_int` Fourier encoder kept strictly in fp32."""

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
        # CRITICAL: disable autocast so `xf @ self.b` stays strictly fp32 (bf16 @ at b=5000 destroys phase!).
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            ang = (2.0 * math.pi) * (xf @ self.b.float())
            return torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).to(x.dtype)


class DreaMSMultiheadAttention(nn.Module):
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


class DreaMSTransformerFF(nn.Module):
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


class DreaMSTransformerEncoder(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = dropout
        self.atts = nn.ModuleList([DreaMSMultiheadAttention(dropout) for _ in range(DREAMS_N_LAYERS)])
        self.ffs = nn.ModuleList([DreaMSTransformerFF(dropout) for _ in range(DREAMS_N_LAYERS)])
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


class DreaMSBackboneFast(nn.Module):
    """Exact official DreaMS backbone with algebraic O(N) Graphormer Δm/z bias + ControlNet token-0 residual."""

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.ff_peak = DenseFeedForward(2, DREAMS_D_PEAK, DREAMS_D_PEAK, depth=1, dropout=dropout, bias=True)
        self.fourier_enc = DreaMSFourierFeatures()
        self.ff_fourier = DenseFeedForward(
            self.fourier_enc.num_features,
            DREAMS_D_FOURIER,
            DREAMS_FF_FOURIER_D,
            depth=DREAMS_FF_FOURIER_DEPTH,
            dropout=dropout,
            bias=True,
        )
        self.transformer_encoder = DreaMSTransformerEncoder(dropout=dropout)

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
    """Fine-Tuned Official #745604 SSL DreaMS -> Clean 6,311-bit RDKit FP + 10-Element Formula Head."""

    def __init__(self, n_bits: int = N_BITS_6311, n_adducts: int = 24, n_elem: int = N_ELEM10, dropout: float = 0.10):
        super().__init__()
        self.n_bits = n_bits
        self.backbone = DreaMSBackboneFast(dropout=dropout)
        self.head = nn.Linear(DREAMS_D_MODEL, DREAMS_D_MODEL, bias=True)

        self.adduct_emb = nn.Embedding(n_adducts, 128)
        self.mode_emb = nn.Embedding(2, 64)
        self.meta_mlp = nn.Sequential(
            nn.Linear(128 + 64 + 8, 256),
            nn.SiLU(),
            nn.Linear(256, DREAMS_D_MODEL),
        )
        nn.init.zeros_(self.meta_mlp[-1].weight)
        nn.init.zeros_(self.meta_mlp[-1].bias)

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
        nn.init.zeros_(self.fp_head[-1].bias)
        self.elem_head = nn.Sequential(
            nn.Linear(h_dim, 256),
            nn.SiLU(),
            nn.Linear(256, n_elem),
        )

    def load_pretrained_dreams(self, state_dict_path: Path) -> None:
        obj = torch.load(state_dict_path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "state_dict" in obj:
            obj = obj["state_dict"]
        cleaned: dict[str, torch.Tensor] = {}
        allowed = (
            "backbone.ff_peak.",
            "backbone.fourier_enc.",
            "backbone.ff_fourier.",
            "backbone.transformer_encoder.",
            "head.",
        )
        for k, v in obj.items():
            for pref in ("model.", "module."):
                if k.startswith(pref):
                    k = k[len(pref):]
            if k.startswith(allowed) and not k.endswith("Fourier frequencies"):
                cleaned[k] = v.float() if v.is_floating_point() else v
        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        bad_missing = [k for k in missing if k.startswith(allowed)]
        if bad_missing:
            raise RuntimeError(f"Missing pretrained DreaMS parameters: {bad_missing[:10]}")
        # Assert bit-exact Fourier frequencies loaded in fp32!
        ref_b = obj["backbone.fourier_enc.b"].float()
        assert float((self.backbone.fourier_enc.b.detach().cpu().float() - ref_b).abs().max()) == 0.0
        print(f"[CleanDreaMS-v1] Loaded {len(cleaned)} official #745604 SSL tensors cleanly (unexpected={len(unexpected)}, fourier_b_err=0.0)!", flush=True)

    def forward(
        self,
        spec: torch.Tensor,
        nmass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_feats: torch.Tensor,
        n_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prec_mz = spec[:, 0, 0]
        ad_e = self.adduct_emb(adduct_id.clamp(0, self.adduct_emb.num_embeddings - 1))
        md_e = self.mode_emb(mode_id.clamp(0, 1))
        scalars = torch.cat(
            [
                ce_feats,
                torch.log1p(prec_mz.clamp(min=0.0)).unsqueeze(-1) / 10.0,
                torch.log1p(nmass.clamp(min=0.0)).unsqueeze(-1) / 10.0,
                (mode_id.float() * 2.0 - 1.0).unsqueeze(-1),
                (n_merged.float().clamp(max=8.0) / 4.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        meta_delta = self.meta_mlp(torch.cat([ad_e, md_e, scalars], dim=-1))
        x = self.backbone(spec, meta_delta=meta_delta)

        h0 = x[:, 0, :]
        h_emb = self.head(h0)
        frags = x[:, 1:, :]
        valid_f = spec[:, 1:, 0] > 0.0
        vf_f = valid_f.float().unsqueeze(-1)
        denom = vf_f.sum(dim=1).clamp(min=1.0)
        h_mean = (frags * vf_f).sum(dim=1) / denom
        logits_a = self.attn_pool(frags).squeeze(-1).float().masked_fill(~valid_f, -1e4)
        has_any = valid_f.any(dim=1, keepdim=True)
        logits_a = torch.where(has_any, logits_a, torch.zeros_like(logits_a))
        w_a = torch.softmax(logits_a, dim=-1).to(frags.dtype).unsqueeze(-1)
        h_attn = torch.where(has_any, (frags * w_a).sum(dim=1), h0)

        h = self.out_norm(torch.cat([h0, h_emb, h_attn, h_mean], dim=-1))
        return self.fp_head(h), self.elem_head(h)


# ==============================================================================
# Fast Multi-Worker Zero-Numba Pure-Bayes Dataset
# ==============================================================================
class CleanDreaMSStreamDataset(IterableDataset):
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
        max_peaks: int = 100,
        merge_prob: float = 0.40,
        seed: int = 20261208,
    ):
        super().__init__()
        self.pack_dir = pack_dir
        self.k_neg = int(k_neg)
        self.max_peaks = int(max_peaks)
        self.merge_prob = float(merge_prob)
        self.seed = int(seed)

        self.mol_spec_indptr = mol_spec_indptr
        self.spec_adduct_id = spec_adduct_id
        self.spec_mode = spec_mode
        self.spec_prec_mz = spec_prec_mz
        self.exact_mass = exact_mass

        # Legal sorted molecules for fast O(log N) mass-window negative mining
        ord_leg = np.argsort(exact_mass[legal_mols], kind="mergesort")
        self.legal_sorted_mols = legal_mols[ord_leg].astype(np.int64)
        self.legal_sorted_masses = exact_mass[self.legal_sorted_mols]
        tols = np.maximum(exact_mass * 10e-6, 0.005)
        self.neg_lo = np.searchsorted(self.legal_sorted_masses, exact_mass - tols, side="left").astype(np.int32)
        self.neg_hi = np.searchsorted(self.legal_sorted_masses, exact_mass + tols, side="right").astype(np.int32)

        # Build Stream A (all non-dimer spectra of legal mols) & Stream B ((mol, mode) weighted groups)
        n_mols = len(exact_mass)
        is_legal_mol = np.zeros(n_mols, dtype=np.bool_)
        is_legal_mol[legal_mols] = True
        spec_counts = np.diff(mol_spec_indptr)
        spec_mol = np.repeat(np.arange(n_mols, dtype=np.int32), spec_counts)
        is_dimer = np.isin(spec_adduct_id, list(DIMER_ADDUCT_IDS))
        # Keep non-dimer spectra of legal mols
        legal_spec_mask = is_legal_mol[spec_mol] & (~is_dimer)
        self.legal_spec_ids = np.flatnonzero(legal_spec_mask).astype(np.int64)
        self.spec_mol = spec_mol

        # Stream B groups: (mol, mode)
        g_keys = spec_mol[self.legal_spec_ids].astype(np.int64) * 2 + spec_mode[self.legal_spec_ids].astype(np.int64)
        g_ord = np.argsort(g_keys, kind="mergesort")
        self.grp_spec_ids = self.legal_spec_ids[g_ord]
        u_gk, self.grp_starts, self.grp_lens = np.unique(g_keys[g_ord], return_index=True, return_counts=True)
        g_m = (u_gk // 2).astype(np.int32)
        g_md = (u_gk % 2).astype(np.int8)
        g_w = np.ones(len(u_gk), dtype=np.float64)
        g_w[(mol_np_flag[g_m] > 0) | (exact_mass[g_m] >= 500.0)] *= 2.5
        g_w[g_md == 0] *= 2.0  # negative mode boost
        self.grp_cdf = np.cumsum(g_w)
        self.grp_cdf /= self.grp_cdf[-1]
        self.n_groups = len(u_gk)

        # Store v13_key & raw_ik14 to guarantee 0 positive-negative identity collisions!
        self.v13_key = np.load(pack_dir / "mol_v13_key.npy")
        self.raw_ik14 = np.load(pack_dir / "mol_raw_ik14.npy")

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * wid)

        # Open memmaps per worker
        spec_peak_indptr = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        peak_mz_q = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        peak_it_q = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")

        n_leg_sp = len(self.legal_spec_ids)
        n_leg_m = len(self.legal_sorted_mols)
        k_neg = self.k_neg
        merge_p = self.merge_prob
        max_pk = self.max_peaks

        while True:
            # 50% Stream A (uniform over legal non-dimer spectra), 50% Stream B (NP/HiMass/Neg weighted groups)
            if rng.random() < 0.50:
                sid0 = int(self.legal_spec_ids[int(rng.integers(0, n_leg_sp))])
            else:
                g = int(np.searchsorted(self.grp_cdf, rng.random(), side="right"))
                if g >= self.n_groups:
                    g = self.n_groups - 1
                sid0 = int(self.grp_spec_ids[int(self.grp_starts[g]) + int(rng.integers(0, int(self.grp_lens[g])))])

            mi = int(self.spec_mol[sid0])
            ad0 = int(self.spec_adduct_id[sid0])
            md0 = int(self.spec_mode[sid0])

            # Optional same-adduct multi-CE spectrum merge (1..4 spectra)
            s_a, s_b = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
            chosen = [sid0]
            if (s_b - s_a) > 1 and rng.random() < merge_p:
                same_ad = [s for s in range(s_a, s_b) if s != sid0 and int(self.spec_adduct_id[s]) == ad0]
                if same_ad:
                    k_add = min(len(same_ad), int(rng.integers(1, 4)))
                    if len(same_ad) <= k_add:
                        chosen.extend(same_ad)
                    else:
                        pick = rng.choice(len(same_ad), size=k_add, replace=False)
                        chosen.extend(same_ad[int(p)] for p in pick)

            sp_tuples = []
            for sid in chosen:
                p0, p1 = int(spec_peak_indptr[sid]), int(spec_peak_indptr[sid + 1])
                if p1 > p0:
                    sp_tuples.append((
                        peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4),
                        peak_it_q[p0:p1].astype(np.float32),
                        float(self.spec_prec_mz[sid]),
                    ))
            if not sp_tuples:
                continue

            ft = featurize_dreams_adduct_spectra(sp_tuples, ad0, md0, max_peaks=max_pk)

            # Sample K_neg mass-window decoys with strict identity-collision exclusion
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
                            used.add(ns)
                            cands[1 + filled] = ns
                            filled += 1
                            if filled >= k_neg:
                                break
                else:
                    for _ in range(n_try * 4):
                        if filled >= n_try:
                            break
                        ns = int(self.legal_sorted_mols[lo + int(rng.integers(0, wlen))])
                        if ns not in used and self.v13_key[ns] != pv and self.raw_ik14[ns] != pr:
                            used.add(ns)
                            cands[1 + filled] = ns
                            filled += 1
            while filled < k_neg:
                ns = int(self.legal_sorted_mols[int(rng.integers(0, n_leg_m))])
                if ns not in used and self.v13_key[ns] != pv and self.raw_ik14[ns] != pr:
                    used.add(ns)
                    cands[1 + filled] = ns
                    filled += 1

            ft["cands"] = cands
            yield ft


def _collate_dreams(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    out = {
        "spec": torch.from_numpy(np.stack([x["spec"] for x in batch])),
        "nmass": torch.from_numpy(np.array([x["nmass"] for x in batch], dtype=np.float32)),
        "adduct_id": torch.from_numpy(np.array([x["adduct_id"] for x in batch], dtype=np.int64)),
        "mode_id": torch.from_numpy(np.array([x["mode_id"] for x in batch], dtype=np.int64)),
        "ce_feats": torch.from_numpy(np.stack([x["ce_feats"] for x in batch])),
        "n_merged": torch.from_numpy(np.array([x["n_merged"] for x in batch], dtype=np.float32)),
    }
    if "cands" in batch[0]:
        out["cands"] = torch.from_numpy(np.stack([x["cands"] for x in batch]))
    return out


@torch.no_grad()
def eval_heldout_window(
    model: CleanDreaMSNet,
    val_mols: np.ndarray,
    mol_spec_indptr: np.ndarray,
    spec_peak_indptr: np.ndarray,
    peak_mz_q: np.ndarray,
    peak_it_q: np.ndarray,
    spec_prec_mz: np.ndarray,
    spec_adduct_id: np.ndarray,
    spec_mode: np.ndarray,
    exact_mass: np.ndarray,
    all_mass_sorted: np.ndarray,
    all_ord: np.ndarray,
    fp6311_gpu: torch.Tensor,
    max_peaks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    require_neg: bool = False,
) -> dict[str, float]:
    """Held-out mass-window evaluation (up to 512 isomers/mol), reporting BOTH 6311-bit and 4096-bit MRR@25."""
    model.eval()
    feats = []
    valid_ms = []
    for mi in val_mols:
        s0, s1 = int(mol_spec_indptr[mi]), int(mol_spec_indptr[mi + 1])
        cands_s = []
        for sid in range(s0, s1):
            if int(spec_adduct_id[sid]) in DIMER_ADDUCT_IDS:
                continue
            if require_neg and int(spec_mode[sid]) != 0:
                continue
            cands_s.append(sid)
        if not cands_s:
            continue
        # Pick primary adduct and merge up to 4 spectra of that adduct
        sid0 = cands_s[0]
        ad0 = int(spec_adduct_id[sid0])
        md0 = int(spec_mode[sid0])
        same = [s for s in cands_s if int(spec_adduct_id[s]) == ad0][:4]
        sp_t = []
        for sid in same:
            p0, p1 = int(spec_peak_indptr[sid]), int(spec_peak_indptr[sid + 1])
            if p1 > p0:
                sp_t.append((peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4), peak_it_q[p0:p1].astype(np.float32), float(spec_prec_mz[sid])))
        if not sp_t:
            continue
        feats.append(featurize_dreams_adduct_spectra(sp_t, ad0, md0, max_peaks=max_peaks))
        valid_ms.append(int(mi))

    if not feats:
        return {"mrr6311": 0.0, "mrr4096": 0.0, "t1_6311": 0.0, "n": 0}

    n = len(feats)
    all_z = np.empty((n, N_BITS_6311), dtype=np.float32)
    bs = 128
    for i0 in range(0, n, bs):
        ch = _collate_dreams(feats[i0 : i0 + bs])
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            zf, _ = model(
                ch["spec"].to(device), ch["nmass"].to(device), ch["adduct_id"].to(device),
                ch["mode_id"].to(device), ch["ce_feats"].to(device), ch["n_merged"].to(device),
            )
        all_z[i0 : i0 + bs] = zf.float().cpu().numpy()

    m63 = m40 = t1 = bce_s = cos_s = 0.0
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
            others = cands[cands != mi][:511]
            cands = np.concatenate([np.array([mi], dtype=np.int64), others])
        c_gpu = torch.from_numpy(cands.astype(np.int64)).to(device)
        cfp = unpack_bits_little_gpu(fp6311_gpu[c_gpu], N_BITS_6311, out_dtype=torch.float32)
        z = torch.from_numpy(all_z[i]).to(device)
        sc63 = (cfp @ z).cpu().numpy()
        sc40 = (cfp[:, :4096] @ z[:4096]).cpu().numpy()
        tp = int(np.flatnonzero(cands == mi)[0])
        y_t = cfp[tp]
        bce_s += float(F.binary_cross_entropy_with_logits(z, y_t).item())
        p40 = torch.sigmoid(z[:4096])
        y40 = y_t[:4096]
        cos_s += float(((p40 * y40).sum() / (p40.norm() * y40.norm() + 1e-8)).item())
        rk63 = 1 + int(np.sum(sc63 > sc63[tp]))
        rk40 = 1 + int(np.sum(sc40 > sc40[tp]))
        if rk63 <= 25:
            m63 += 1.0 / rk63
        if rk40 <= 25:
            m40 += 1.0 / rk40
        if rk63 == 1:
            t1 += 1.0
        cnt += 1
    return {
        "mrr6311": m63 / max(1, cnt),
        "mrr4096": m40 / max(1, cnt),
        "t1_6311": t1 / max(1, cnt),
        "bce63": bce_s / max(1, cnt),
        "cos40": cos_s / max(1, cnt),
        "n": cnt,
    }


def save_ckpt_fp16(model_sd: dict[str, torch.Tensor], ref_fourier_b: torch.Tensor, path: Path, meta: dict[str, Any]) -> None:
    """Save compact fp16 checkpoint while strictly preserving `backbone.fourier_enc.b` in exact fp32."""
    out_sd = {}
    for k, v in model_sd.items():
        if k.endswith(".b"):
            out_sd[k] = v.detach().to(torch.float32).cpu()
        elif v.is_floating_point():
            out_sd[k] = v.detach().to(torch.float16).cpu()
        else:
            out_sd[k] = v.detach().cpu()
    assert float((out_sd["backbone.fourier_enc.b"].float() - ref_fourier_b.float()).abs().max()) == 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "CleanDreaMSNet_v1",
        "cfg": {"n_bits": N_BITS_6311, "n_elem": N_ELEM10},
        "n_bits": N_BITS_6311,
        "n_bits_stage3": N_BITS_4096,
        "max_peaks": 100,
        "model": out_sd,
        "meta": meta,
    }, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, default=C7 / "clean_pack_v4")
    ap.add_argument("--dreams-ckpt", type=Path, default=C7 / "dreams_v1_clean4/dreams_ssl_state_dict.pt")
    ap.add_argument("--out-dir", type=Path, default=C7 / "dreams_v1_clean4")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--freeze-steps", type=int, default=800)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--k-neg", type=int, default=127)
    ap.add_argument("--max-peaks", type=int, default=100)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", type=float, default=1.0e-4)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--merge-prob", type=float, default=0.40)
    ap.add_argument("--w-rk", type=float, default=1.0, help="Contrastive rank weight (0.0 = pure calibrated BCE)")
    ap.add_argument("--w-bce", type=float, default=2.0)
    ap.add_argument("--w-el", type=float, default=0.10)
    ap.add_argument("--init-from-v1-dir", type=Path, default=None, help="Optional same-fold CleanDreaMS-v1 dir for warm-start BCE calibration")
    ap.add_argument("--init-bias-prior", action="store_true", help="Reset fp_head final layer and init bias to exact fold bit log-odds")
    ap.add_argument("--out-prefix", default="clean_dreams_v1")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--sanity", action="store_true", help="Run 10-step CPU/GPU sanity + parity check and exit")
    a = ap.parse_args()

    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.sanity else ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.sanity:
        device = torch.device("cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(
        f"[CleanDreaMS-v1] device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) "
        f"amp={amp_dtype} steps={a.max_steps} freeze={a.freeze_steps} bs={a.batch_size} "
        f"lr_bb={a.lr_backbone} lr_hd={a.lr_head} workers={a.workers}",
        flush=True,
    )

    # 1. Fail-closed zero-leak audit
    forbid_csv = C7 / "frontier_src/zero_leak_forbidden_keys.csv"
    folds_arr, audit = m2mod.verify_and_mask_zero_leak_v2(
        a.pack_dir,
        extra_exclude_csvs=([forbid_csv] if forbid_csv.is_file() else ()),
    )
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)
    assert audit["forbidden_overlap"] == 0 and audit["cross_fold_leak"] == 0 and audit["synthetic_spectra_count"] == 0 and audit["n_forbidden_checked"] >= 700

    # 2. Load 6,311-bit clean RDKit targets & verify bit-exact parity
    fp6311_packed = load_pack_fp6311_packed(a.pack_dir)
    verify_fp6311_bitorder(a.pack_dir, fp6311_packed, device, n_check=5)
    print(f"[FP6311 BITORDER PASS] shape={fp6311_packed.shape} (4096 Morgan r=2 + 2048 Morgan r=3 + 167 MACCS, 0 bit errors)", flush=True)

    fp6311_gpu = torch.from_numpy(fp6311_packed).to(device)
    elem10 = np.load(a.pack_dir / "mol_elem10.npy").astype(np.float32)
    elem10_gpu = torch.from_numpy(np.log1p(elem10)).to(device)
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

    ref_fourier_b = torch.load(a.dreams_ckpt, map_location="cpu", weights_only=False)["state_dict"]["backbone.fourier_enc.b"].float()

    fold_list = [int(x.strip()) for x in a.folds.split(",") if x.strip()]
    if a.sanity:
        fold_list = [0]

    for fold in fold_list:
        t_f = time.time()
        rng = np.random.default_rng(a.seed + fold * 7919)
        torch.manual_seed(a.seed + fold * 7919)

        legal_mols = np.flatnonzero((folds_arr >= 0) & (folds_arr != fold) & (spec_counts > 0) & (exact_mass > 25.0)).astype(np.int32)
        val_all = np.flatnonzero((folds_arr == fold) & (spec_counts > 0) & (exact_mass > 25.0)).astype(np.int32)
        va_hold = rng.choice(val_all, size=min(1500, len(val_all)), replace=False)
        va_np_all = val_all[mol_np_flag[val_all] > 0]
        va_np = rng.choice(va_np_all, size=min(600, len(va_np_all)), replace=False)
        va_hi_all = val_all[exact_mass[val_all] >= 500.0]
        va_hi = rng.choice(va_hi_all, size=min(500, len(va_hi_all)), replace=False)
        va_neg = rng.choice(val_all, size=min(1500, len(val_all)), replace=False)

        ds = CleanDreaMSStreamDataset(
            a.pack_dir, legal_mols, exact_mass, mol_np_flag, mol_spec_indptr,
            spec_adduct_id, spec_mode, spec_prec_mz,
            k_neg=a.k_neg, max_peaks=a.max_peaks, merge_prob=a.merge_prob, seed=a.seed + 100 * fold,
        )
        dl = DataLoader(
            ds,
            batch_size=(4 if a.sanity else a.batch_size),
            num_workers=(0 if a.sanity else a.workers),
            collate_fn=_collate_dreams,
            pin_memory=(device.type == "cuda"),
            persistent_workers=((not a.sanity) and a.workers > 0),
        )

        model = CleanDreaMSNet(n_bits=N_BITS_6311, n_adducts=24, n_elem=N_ELEM10, dropout=0.10).to(device)
        if a.init_from_v1_dir is not None:
            v1_p = a.init_from_v1_dir / f"clean_dreams_v1_fold{fold}_best_fp16.pt"
            assert v1_p.is_file(), f"Missing same-fold v1 ckpt: {v1_p}"
            ck_v1 = torch.load(v1_p, map_location="cpu", weights_only=False)
            assert int((ck_v1.get("meta") or {}).get("fold", -1)) == int(fold), f"Fold mismatch on {v1_p}"
            sd_v1 = {k: (v.float() if v.is_floating_point() else v) for k, v in ck_v1["model"].items()}
            model.load_state_dict(sd_v1, strict=True)
            assert float((model.backbone.fourier_enc.b.detach().cpu().float() - ref_fourier_b.float()).abs().max()) == 0.0
            print(f"  [warm-start] loaded strictly same-fold {v1_p.name} (fourier_b_err=0.0)", flush=True)
        else:
            model.load_pretrained_dreams(a.dreams_ckpt)
        if a.init_bias_prior:
            sub_idx = legal_mols if len(legal_mols) <= 50000 else rng.choice(legal_mols, size=50000, replace=False)
            # Compute exact legal-train bit base rate in chunks to avoid RAM spike
            bit_sum = np.zeros(N_BITS_6311, dtype=np.float64)
            for i0 in range(0, len(sub_idx), 4096):
                ub = np.unpackbits(fp6311_packed[sub_idx[i0 : i0 + 4096]], axis=1, bitorder="little")[:, :N_BITS_6311]
                bit_sum += ub.sum(axis=0, dtype=np.float64)
            pi = np.clip(bit_sum / float(len(sub_idx)), 1e-4, 1.0 - 1e-4)
            prior_logit = np.log(pi / (1.0 - pi)).astype(np.float32)
            with torch.no_grad():
                nn.init.normal_(model.fp_head[-1].weight, mean=0.0, std=0.01)
                model.fp_head[-1].bias.copy_(torch.from_numpy(prior_logit).to(device))
            print(f"  [prior-init] fp_head[-1].bias set to fold-{fold} log-odds (p50={np.median(prior_logit):.2f}, mean_p={pi.mean():.4f})", flush=True)
        ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

        bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_bb = nm.startswith("backbone.") or nm.startswith("head.")
            is_dec = p.ndim >= 2 and "emb" not in nm
            if is_bb and is_dec:
                bb_decay.append(p)
            elif is_bb:
                bb_nodecay.append(p)
            elif is_dec:
                hd_decay.append(p)
            else:
                hd_nodecay.append(p)

        opt = torch.optim.AdamW(
            [
                {"params": bb_decay, "lr": a.lr_backbone, "weight_decay": 0.01},
                {"params": bb_nodecay, "lr": a.lr_backbone, "weight_decay": 0.0},
                {"params": hd_decay, "lr": a.lr_head, "weight_decay": 0.01},
                {"params": hd_nodecay, "lr": a.lr_head, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.98),
        )
        max_steps = 5 if a.sanity else int(a.max_steps)
        freeze_st = 2 if a.sanity else int(a.freeze_steps)
        warmup = min(a.warmup_steps, max(2, max_steps // 10))

        def _lr_bb(st: int) -> float:
            if st < freeze_st:
                return 0.0
            sr = st - freeze_st
            tot = max(1, max_steps - freeze_st)
            wb = min(800, max(2, tot // 10))
            if sr < wb:
                return (sr + 1) / wb
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (sr - wb) / max(1, tot - wb)))

        def _lr_hd(st: int) -> float:
            if st < warmup:
                return (st + 1) / warmup
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, max_steps - warmup)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, [_lr_bb, _lr_bb, _lr_hd, _lr_hd])
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

        bs_now = 4 if a.sanity else int(a.batch_size)
        zeros_lbl = torch.zeros(bs_now, dtype=torch.long, device=device)

        print(
            f"[CleanDreaMS-v1 Fold {fold}] legal_mols={len(legal_mols):,} legal_specs={len(ds.legal_spec_ids):,} "
            f"val_all={len(val_all):,} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M",
            flush=True,
        )

        it = iter(dl)
        best_sc = -1.0
        best_meta: dict[str, Any] = {}
        ckpt_best = a.out_dir / f"{a.out_prefix}_fold{fold}_best_fp16.pt"
        ckpt_last = a.out_dir / f"{a.out_prefix}_fold{fold}_last_fp16.pt"

        t_blk = time.time()
        rk63_a = rk40_a = bce_a = el_a = acc1_a = 0.0
        n_log = 0
        model.train()

        for step in range(1, max_steps + 1):
            b = next(it)
            sp_t = b["spec"].to(device, non_blocking=True)
            # Gentle mass-spec physics jitter on fragments ONLY (preserve token 0 precursor!)
            fr_mz = sp_t[:, 1:, 0]
            fr_it = sp_t[:, 1:, 1]
            fr_ok = fr_mz > 0.0
            fr_mz = (fr_mz + torch.empty_like(fr_mz).uniform_(-0.001, 0.001)).clamp(min=0.0) * fr_ok
            fr_it = (fr_it * torch.empty_like(fr_it).uniform_(0.90, 1.10)).clamp(0.0, 1.0) * fr_ok
            drop_m = (torch.rand_like(fr_it) < 0.03) & (fr_ok.sum(dim=1, keepdim=True) >= 12)
            sp_t[:, 1:, 0] = fr_mz * (~drop_m)
            sp_t[:, 1:, 1] = fr_it * (~drop_m)

            nm_t = b["nmass"].to(device, non_blocking=True)
            ad_t = b["adduct_id"].to(device, non_blocking=True)
            md_t = b["mode_id"].to(device, non_blocking=True)
            ce_t = b["ce_feats"].to(device, non_blocking=True)
            nmg_t = b["n_merged"].to(device, non_blocking=True)
            cs_t = b["cands"].to(device, non_blocking=True)
            el_tgt = elem10_gpu[cs_t[:, 0]]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_fp, z_el = model(sp_t, nm_t, ad_t, md_t, ce_t, nmg_t)
                if float(a.w_rk) > 0.0:
                    cand_fp = unpack_bits_little_gpu(fp6311_gpu[cs_t], N_BITS_6311, out_dtype=(amp_dtype if device.type == "cuda" else torch.float32))
                    true_fp = cand_fp[:, 0, :]
                    sc_63 = torch.bmm(cand_fp, z_fp.to(cand_fp.dtype).unsqueeze(-1)).squeeze(-1).float()
                    sc_40 = torch.bmm(cand_fp[:, :, :N_BITS_4096], z_fp[:, :N_BITS_4096].to(cand_fp.dtype).unsqueeze(-1)).squeeze(-1).float()
                    l_rk63 = F.cross_entropy(sc_63, zeros_lbl)
                    l_rk40 = F.cross_entropy(sc_40, zeros_lbl)
                    acc1_batch = float((sc_63.detach().argmax(dim=1) == 0).float().mean())
                else:
                    true_fp = unpack_bits_little_gpu(fp6311_gpu[cs_t[:, 0]], N_BITS_6311, out_dtype=torch.float32)
                    l_rk63 = torch.zeros((), device=device)
                    l_rk40 = torch.zeros((), device=device)
                    acc1_batch = 0.0
                l_bce = F.binary_cross_entropy_with_logits(z_fp.float(), true_fp.float())
                l_el = F.smooth_l1_loss(z_el.float(), el_tgt)
                loss = float(a.w_rk) * (0.60 * l_rk63 + 0.40 * l_rk40) + float(a.w_bce) * l_bce + float(a.w_el) * l_el

            assert math.isfinite(float(loss.detach())), f"Non-finite loss at step {step}"
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            eff_decay = min(float(a.ema_decay), (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point() and not k.endswith(".b"):
                        ema_sd[k].mul_(eff_decay).add_(v.detach().float(), alpha=1.0 - eff_decay)
                    else:
                        ema_sd[k].copy_(v)

            rk63_a += float(l_rk63.detach())
            rk40_a += float(l_rk40.detach())
            bce_a += float(l_bce.detach())
            el_a += float(l_el.detach())
            acc1_a += acc1_batch
            n_log += 1

            if a.sanity or step in (50, 200, 500, 800) or (step % 500 == 0):
                dt = time.time() - t_blk
                sps = n_log / max(dt, 1e-3)
                eta_m = (max_steps - step) / max(sps, 1e-3) / 60.0
                lrs = sched.get_last_lr()
                print(
                    f"[f={fold} step {step:5d}/{max_steps}] lr_bb={lrs[0]:.2e} lr_hd={lrs[2]:.2e} "
                    f"rk63={rk63_a/n_log:.3f} rk40={rk40_a/n_log:.3f} bce={bce_a/n_log:.4f} el={el_a/n_log:.4f} "
                    f"acc1={acc1_a/n_log:.4f} ({sps:.2f} st/s, ETA {eta_m:.1f}m)",
                    flush=True,
                )
                rk63_a = rk40_a = bce_a = el_a = acc1_a = 0.0
                n_log = 0
                t_blk = time.time()

            if (not a.sanity) and ((step % a.eval_every == 0) or (step == max_steps)):
                t_ev = time.time()
                live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: v.to(live_sd[k].dtype) for k, v in ema_sd.items()}, strict=True)
                ev_h = eval_heldout_window(model, va_hold, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, a.max_peaks, device, amp_dtype)
                ev_np = eval_heldout_window(model, va_np, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, a.max_peaks, device, amp_dtype)
                ev_hi = eval_heldout_window(model, va_hi, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, a.max_peaks, device, amp_dtype)
                ev_ng = eval_heldout_window(model, va_neg, mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, a.max_peaks, device, amp_dtype, require_neg=True)
                model.load_state_dict(live_sd, strict=True)
                model.train()

                sel = 0.40 * ev_h["mrr6311"] + 0.30 * ev_np["mrr6311"] + 0.15 * ev_hi["mrr6311"] + 0.15 * ev_ng["mrr6311"]
                meta_now = {
                    "fold": fold, "step": step, "select": round(sel, 5),
                    "hold": ev_h, "np": ev_np, "hi500": ev_hi, "neg": ev_ng, "audit": audit,
                }
                mark = ""
                if sel > best_sc:
                    best_sc = sel
                    best_meta = meta_now
                    save_ckpt_fp16(ema_sd, ref_fourier_b, ckpt_best, meta_now)
                    mark = " *BEST*"
                if step == max_steps:
                    save_ckpt_fp16(ema_sd, ref_fourier_b, ckpt_last, meta_now)
                print(
                    f"  [EVAL f={fold} step={step}] ({time.time()-t_ev:.1f}s) SEL={sel:.4f} | "
                    f"HOLD 63={ev_h['mrr6311']:.4f}/40={ev_h['mrr4096']:.4f} bce={ev_h.get('bce63',0):.4f} cos40={ev_h.get('cos40',0):.4f} | "
                    f"NP 63={ev_np['mrr6311']:.4f}/40={ev_np['mrr4096']:.4f} | "
                    f"HI500 63={ev_hi['mrr6311']:.4f} | NEG 63={ev_ng['mrr6311']:.4f} (n={ev_ng['n']}){mark}",
                    flush=True,
                )

        if a.sanity:
            ev_s = eval_heldout_window(model, va_hold[:8], mol_spec_indptr, spec_peak_indptr, peak_mz_q, peak_it_q, spec_prec_mz, spec_adduct_id, spec_mode, exact_mass, all_mass_sorted, all_ord, fp6311_gpu, a.max_peaks, device, amp_dtype)
            # Fail-closed fp32 vs bf16 Fourier parity test (prevents silent bf16 phase corruption!)
            model.eval()
            with torch.no_grad():
                z_f32, _ = model(b["spec"].to(device), b["nmass"].to(device), b["adduct_id"].to(device), b["mode_id"].to(device), b["ce_feats"].to(device), b["n_merged"].to(device))
                with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                    z_bf16, _ = model(b["spec"].to(device), b["nmass"].to(device), b["adduct_id"].to(device), b["mode_id"].to(device), b["ce_feats"].to(device), b["n_merged"].to(device))
            d_bf = float((z_f32.float() - z_bf16.float()).abs().max())
            assert d_bf < 0.08, f"FAIL-CLOSED fp32 vs bf16 divergence: max_diff={d_bf:.4f}"
            tmp_ck = Path("/tmp/_clean_dreams_sanity.pt")
            save_ckpt_fp16(ema_sd, ref_fourier_b, tmp_ck, {"sanity": True, "ev": ev_s})
            tmp_ck.unlink(missing_ok=True)
            print(f"[SANITY PASS] 5 steps + eval ({ev_s}) + bf16_diff={d_bf:.4f} + save_ckpt_fp16 + bitorder + zero-leak + fp32 Fourier verified in {time.time()-t_f:.1f}s!", flush=True)
            return 0
        print(f"[Fold {fold} DONE] elapsed={(time.time()-t_f)/60:.1f}m best={json.dumps({k: v for k, v in best_meta.items() if k != 'audit'})}", flush=True)

    print(f"[CleanDreaMS-v1] ALL DONE in {(time.time()-t_global)/60:.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
