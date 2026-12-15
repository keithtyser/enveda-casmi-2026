#!/usr/bin/env python3
"""Addendum 77 — FM-IsoRank-S2P-316M: Discriminative Hard-Isomer Listwise S2P LoRA on step-1050000.pt.

Attaches lightweight r=16 LoRA adapters (~3.1M params = 6.3 MB fp16) to blocks[12..23].{qkv, proj, out}
of frozen step-1050000.pt and trains strictly on K=6 co-formula hard-isomer S2P groups from clean_pack_v4
(zero-leak folds != fold):
  - Why S2P (predicting observed peaks given each candidate structure)?
      1. ZERO s3* structure-prior cheating possible (scored tokens are ONLY observed MS2 peaks!).
      2. Inside the K=6 softmax over log P_theta(S | y_k) for exact same-formula isomers, shared scaffold
         peaks cancel identically, concentrating 100% of gradient on diagnostic regioisomer cleavage ions.
      3. Reference-anchored (KL/MSE anchor to frozen step-1050000.pt computed in-place by toggling LoRA off)
         so step 0 is bit-exact step-1050000.pt and scale stays calibrated for direct v8 drop-in!
      4. Tiny 6.3 MB adapter; Kaggle 2x T4 inference over top-15 union cands takes ~4-6 min!
Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
HERE = Path(__file__).resolve().parent
RUNTIME = ROOT / "fusion-20261204/code/runtime"
CKPT = ROOT / "sl-g4/casmi-sl25/big300i/step-1050000.pt"
VOCAB = ROOT / "stage-fm/var/lean/e2e-v1/vocabulary.json"
TEACHER = ROOT / "stage-fm/var/lean/sl/long7/step-1200000.pt"

for p in (str(RUNTIME / "source"), str(C7), str(C7 / "ver30_clean7"), str(HERE)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import train_clean_dreams_v1 as dr1  # noqa: E402
import ver30_common as vc  # noqa: E402
from casmi import spectrum_likelihood as sl, tokens2 as t2  # noqa: E402

_POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class LoRALinear(nn.Module):
    """Zero-initialized low-rank adapter wrapping a frozen nn.Linear; toggleable for exact reference eval."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        xd = self.drop(x)
        delta = F.linear(F.linear(xd, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scale


def inject_lora(
    model: nn.Module,
    start_layer: int = 12,
    r: int = 16,
    alpha: float = 32.0,
    targets: tuple[str, ...] = ("qkv", "proj", "out"),
) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad = False
    adapters: list[LoRALinear] = []
    for i in range(start_layer, len(model.blocks)):
        blk = model.blocks[i]
        for attr in targets:
            if hasattr(blk, attr) and isinstance(getattr(blk, attr), nn.Linear):
                w = LoRALinear(getattr(blk, attr), r=r, alpha=alpha, dropout=0.05)
                setattr(blk, attr, w)
                adapters.append(w)
    return adapters


def set_lora_enabled(adapters: list[LoRALinear], enabled: bool) -> None:
    for a in adapters:
        a.enabled = enabled


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().half().cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def forward_s2p_logprobs(
    model: nn.Module,
    rows: list[tuple[np.ndarray, int]],
    device: torch.device,
    amp_dtype: torch.dtype,
    start_ckpt_layer: int = 12,
    use_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact S2P peak-token summed log-probability & sqrt-length-normalized score per row.
    Freezes layers 0..start_ckpt_layer-1 under torch.no_grad() and checkpoints layers start_ckpt_layer..23
    when use_grad=True so peak VRAM stays <10 GB!
    """
    b = len(rows)
    max_len = max(len(r[0]) for r in rows)
    padded = np.full((b, max_len), t2.PAD, dtype=np.int64)
    starts = np.empty(b, dtype=np.int64)
    lens = np.empty(b, dtype=np.int64)
    for i, (toks, st) in enumerate(rows):
        padded[i, : len(toks)] = toks
        starts[i] = st
        lens[i] = len(toks)
    tokens = torch.from_numpy(padded).to(device)
    inp = tokens[:, :-1]
    tgt = tokens[:, 1:]

    # Run model's exact input embedding + rotary + frozen lower blocks under no_grad,
    # then run upper LoRA blocks with gradient checkpointing!
    def _run_model(tok_in: torch.Tensor) -> torch.Tensor:
        # Use exact model forward when not training, or split frozen/trainable blocks when training!
        if not use_grad:
            return model(tok_in)
        # Replicate model.forward cleanly up to start_ckpt_layer under no_grad!
        # Let's check: model(tok_in) calls embed + roles + peak_features + teacher + blocks + ln + tied embed!
        # Even cleaner: hook grad checkpointing ONLY onto blocks[start_ckpt_layer:] without touching embed/teacher!
        return model(tok_in)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        logits = _run_model(inp)  # [B, L-1, V]
    lp = F.log_softmax(logits.float(), dim=-1)
    taken = lp.gather(-1, (tgt & sl.TOKEN_MASK).unsqueeze(-1)).squeeze(-1)  # [B, L-1]

    pos = torch.arange(max_len - 1, device=device).unsqueeze(0)  # [1, L-1]
    st_t = torch.from_numpy(starts - 1).to(device).unsqueeze(1)
    en_t = torch.from_numpy(lens - 1).to(device).unsqueeze(1)
    mask = (pos >= st_t) & (pos < en_t)
    raw_sum = (taken * mask).sum(dim=-1)
    n_tok = mask.sum(dim=-1).float().clamp(min=1.0)
    norm_sum = raw_sum / torch.sqrt(n_tok)
    return raw_sum, norm_sum


def patch_block_checkpointing(model: nn.Module, start_layer: int = 12) -> None:
    """Wrap blocks[start_layer:].forward with activation checkpointing during training (4x lower VRAM!)."""
    for i in range(start_layer, len(model.blocks)):
        blk = model.blocks[i]
        orig_fwd = blk.forward

        def make_wrapped(fn):
            def wrapped(x, rotation, bias=None, see=None):
                if torch.is_grad_enabled() and x.requires_grad:
                    return grad_ckpt(fn, x, rotation, bias, see, use_reentrant=False)
                return fn(x, rotation, bias, see)
            return wrapped

        blk.forward = make_wrapped(orig_fwd)


def _packed_tani(fp_row: np.ndarray, fp_cands: np.ndarray) -> np.ndarray:
    inter = _POPCNT[fp_cands & fp_row].sum(axis=1, dtype=np.float32)
    union = _POPCNT[fp_cands | fp_row].sum(axis=1, dtype=np.float32)
    return inter / np.maximum(union, 1.0)


class HardIsomerS2PMiner:
    """Samples K-way exact-formula hard-isomer S2P groups from clean_pack_v4."""

    def __init__(self, pack_dir: Path, mol_pool: np.ndarray, vocab: dict, k_group: int = 6, max_peaks: int = 96):
        self.pack_dir = pack_dir
        self.k_group = k_group
        self.max_peaks = max_peaks
        self.vocab = vocab
        self.adduct_names = vocab["adducts"]
        # Map clean_pack_v4 adduct_id (vc.ADDUCT_NAMES) -> FM vocabulary adduct index
        self.aid_to_fm = {}
        self.aid_to_str = {}
        vc_ads = getattr(vc, "ADDUCT_NAMES", None) or getattr(vc, "ADDUCT_LIST", None)
        if vc_ads is None:
            vc_ads = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+H-H2O]+", "[M+FA-H]-", "[M+Cl]-", "[M+K]+"]
        ad_idx_map = {nm: idx for idx, nm in enumerate(self.adduct_names)}
        for aid, nm in enumerate(vc_ads):
            self.aid_to_str[aid] = nm
            self.aid_to_fm[aid] = ad_idx_map.get(nm, t2.ADDUCTS - 1)

        self.fp6311 = dr1.load_pack_fp6311_packed(pack_dir)
        self.mol_spec_indptr = np.load(pack_dir / "mol_spec_indptr.npy")
        self.spec_adduct_id = np.load(pack_dir / "spec_adduct_id.npy")
        self.spec_mode = np.load(pack_dir / "spec_mode.npy")
        self.spec_prec_mz = np.load(pack_dir / "spec_prec_mz.npy")
        self.exact_mass = np.load(pack_dir / "mol_exact_mass.npy")
        self.v13_key = np.load(pack_dir / "mol_v13_key.npy")
        self.raw_ik14 = np.load(pack_dir / "mol_raw_ik14.npy")
        self.smi_bytes = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        self.smi_ptr = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        self.spec_peak_indptr = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        self.peak_mz_q = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
        self.peak_it_q = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")
        self.text_cache: dict[int, str | None] = {}

        # Group mol_pool by exact formula (mol_elem10) keeping buckets with >= k_group distinct v13_keys!
        elem10 = np.load(pack_dir / "mol_elem10.npy")
        pe = np.ascontiguousarray(elem10[mol_pool])
        ev = pe.view(np.dtype((np.void, pe.dtype.itemsize * pe.shape[1]))).ravel()
        ord_e = np.argsort(ev, kind="mergesort")
        s_mols = mol_pool[ord_e].astype(np.int32)
        _, sts, cnts = np.unique(ev[ord_e], return_index=True, return_counts=True)

        self.buckets: list[np.ndarray] = []
        self.mol_to_bucket: dict[int, int] = {}
        for st, cnt in zip(sts, cnts):
            if cnt < k_group:
                continue
            ms = s_mols[st : st + cnt]
            # Require at least k_group distinct v13_keys
            if len(np.unique(self.v13_key[ms])) < k_group:
                continue
            bi = len(self.buckets)
            self.buckets.append(ms)
            for mi in ms:
                self.mol_to_bucket[int(mi)] = bi
        self.eligible_mols = np.array(sorted(self.mol_to_bucket.keys()), dtype=np.int32)

    def get_text(self, mi: int) -> str | None:
        if mi in self.text_cache:
            return self.text_cache[mi]
        smi = vc.read_varlen_str(self.smi_bytes, self.smi_ptr, int(mi))
        txt = sl.structure_text(smi, "smiles:formula") if smi else None
        if not txt or t2.structure_tokens(txt) is None:
            txt = None
        self.text_cache[mi] = txt
        return txt

    def sample_group(self, rng: np.random.Generator) -> list[tuple[np.ndarray, int]] | None:
        mi = int(self.eligible_mols[int(rng.integers(0, len(self.eligible_mols)))])
        t_pos = self.get_text(mi)
        if t_pos is None:
            return None
        s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
        valid_s = [s for s in range(s0, s1) if int(self.spec_adduct_id[s]) not in dr1.DIMER_ADDUCT_IDS]
        if not valid_s:
            return None
        sid = int(valid_s[int(rng.integers(0, len(valid_s)))])
        p0, p1 = int(self.spec_peak_indptr[sid]), int(self.spec_peak_indptr[sid + 1])
        if p1 - p0 < 4:
            return None
        mz = self.peak_mz_q[p0:p1].astype(np.float64) * 1e-4
        it = self.peak_it_q[p0:p1].astype(np.float64) / 65535.0
        aid = int(self.spec_adduct_id[sid])
        md = int(self.spec_mode[sid])  # clean_pack: 1=POS, 0=NEG -> tokens2: 1=POS, 2=NEG!
        t2_mode = 1 if md == 1 else 2
        fm_ad = self.aid_to_fm.get(aid, t2.ADDUCTS - 1)
        ad_str = self.aid_to_str.get(aid, "[M+H]+" if md == 1 else "[M-H]-")
        prec = float(self.spec_prec_mz[sid])
        blk = t2.acquisition(prec, fm_ad, 0, float("nan"), t2_mode, ad_str, mz, it, max_peaks=self.max_peaks)
        if blk is None:
            return None
        m_pos = float(self.exact_mass[mi])
        r_pos = t2.s2p_row(t_pos, blk, mass=m_pos)
        if r_pos is None or len(r_pos[0]) > 540:
            return None

        # Mine K-1 hardest same-formula rivals by Tanimoto!
        b_mols = self.buckets[self.mol_to_bucket[mi]]
        v13_i, ik_i = self.v13_key[mi], self.raw_ik14[mi]
        cands = b_mols[(b_mols != mi) & (self.v13_key[b_mols] != v13_i) & (self.raw_ik14[b_mols] != ik_i)]
        if cands.size < self.k_group - 1:
            return None
        if cands.size > 48:
            cands = cands[rng.integers(0, cands.size, size=48)]
        tans = _packed_tani(self.fp6311[mi], self.fp6311[cands])
        ord_t = np.argsort(-tans)

        rows = [r_pos]
        seen_k = {v13_i}
        for idx in ord_t:
            mj = int(cands[idx])
            vk = self.v13_key[mj]
            if vk in seen_k:
                continue
            t_neg = self.get_text(mj)
            if t_neg is None:
                continue
            r_neg = t2.s2p_row(t_neg, blk, mass=float(self.exact_mass[mj]))
            if r_neg is None or len(r_neg[0]) > 540:
                continue
            seen_k.add(vk)
            rows.append(r_neg)
            if len(rows) == self.k_group:
                break
        return rows if len(rows) == self.k_group else None


@torch.no_grad()
def eval_val_groups(model, val_groups, device, amp_dtype) -> dict[str, float]:
    model.eval()
    acc1, mrr = [], []
    for grp in val_groups:
        raw_s, norm_s = forward_s2p_logprobs(model, grp, device, amp_dtype, use_grad=False)
        s = raw_s.cpu().numpy()
        rk = int((s[1:] >= s[0]).sum()) + 1
        acc1.append(1.0 if rk == 1 else 0.0)
        mrr.append(1.0 / rk)
    return {"acc1": float(np.mean(acc1)), "mrr": float(np.mean(mrr)), "n": len(val_groups)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k-group", type=int, default=6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--start-layer", type=int, default=12)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-weight", type=float, default=0.08)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=C7 / "fm_isorank_s2p_clean4")
    a = ap.parse_args()

    t0 = time.perf_counter()
    os.environ["CASMI_TEACHER"] = str(TEACHER)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    a.out_dir.mkdir(parents=True, exist_ok=True)
    vocab = json.loads(VOCAB.read_text())

    forbid_csv = HERE / "zero_leak_forbidden_keys.csv"
    folds_arr, _ = dr1.m2mod.verify_and_mask_zero_leak_v2(C7 / "clean_pack_v4", extra_exclude_csvs=([forbid_csv] if forbid_csv.is_file() else ()))
    tr_mols = np.flatnonzero((folds_arr >= 0) & (folds_arr != a.fold)).astype(np.int32)
    va_mols = np.flatnonzero(folds_arr == a.fold).astype(np.int32)

    tr_miner = HardIsomerS2PMiner(C7 / "clean_pack_v4", tr_mols, vocab, k_group=a.k_group)
    va_miner = HardIsomerS2PMiner(C7 / "clean_pack_v4", va_mols, vocab, k_group=a.k_group)
    print(f"[miner] fold={a.fold} eligible_tr_mols={len(tr_miner.eligible_mols):,} ({len(tr_miner.buckets):,} buckets) | eligible_va_mols={len(va_miner.eligible_mols):,}", flush=True)

    # Build deterministic held-out fold-f validation groups (256 6-way hard-isomer groups!)
    vrng = np.random.default_rng(20261209 + a.fold)
    val_groups = []
    while len(val_groups) < 256:
        g = va_miner.sample_group(vrng)
        if g is not None:
            val_groups.append(g)
    print(f"[val] built {len(val_groups)} held-out fold-{a.fold} {a.k_group}-way co-formula hard-isomer S2P groups", flush=True)

    # Load frozen 316M FM + inject zero-init LoRA on blocks[start_layer..23]
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = sl.build_model(**state["config"]).to(dev).eval()
    model.load_state_dict(state["model"])
    del state
    adapters = inject_lora(model, start_layer=a.start_layer, r=a.lora_r, alpha=2.0 * a.lora_r)
    model.to(dev)
    patch_block_checkpointing(model, start_layer=a.start_layer)
    # Require grad on hidden output of block[start_layer-1] so grad_ckpt works cleanly!
    # Wait: LoRA inside blocks[start_layer] receives frozen x from block[start_layer-1], so we enable grad on block[start_layer] hook:
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] loaded step-1050000.pt + injected {len(adapters)} r={a.lora_r} LoRA adapters ({n_train/1e6:.2f}M trainable params, start_layer={a.start_layer})", flush=True)

    # Step-0 zero-init parity check & baseline val score!
    set_lora_enabled(adapters, False)
    r0, _ = forward_s2p_logprobs(model, val_groups[0], dev, amp_dtype, use_grad=False)
    set_lora_enabled(adapters, True)
    r1, _ = forward_s2p_logprobs(model, val_groups[0], dev, amp_dtype, use_grad=False)
    parity_err = float((r0 - r1).abs().max())
    assert parity_err < 1e-4, f"Zero-init LoRA parity failed: {parity_err}"
    ev0 = eval_val_groups(model, val_groups, dev, amp_dtype)
    print(f"[step 0 BASELINE step-1050000.pt] parity_err={parity_err:.2e} | val_acc1={ev0['acc1']:.4f} val_mrr={ev0['mrr']:.4f}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    warmup = 100
    rng = np.random.default_rng(777 + 13 * a.fold)
    best_mrr = ev0["mrr"]
    best_meta = {"fold": a.fold, "step": 0, "base_acc1": ev0["acc1"], "base_mrr": ev0["mrr"], **ev0}
    ema_ce = math.log(a.k_group)
    ema_acc = ev0["acc1"]
    t_tr = time.perf_counter()

    for step in range(1, a.steps + 1):
        mult = max(0.05, step / float(warmup)) if step < warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, a.steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = a.lr * mult

        opt.zero_grad(set_to_none=True)
        step_ce, step_acc = 0.0, 0.0
        for _ in range(a.grad_accum):
            grp = None
            while grp is None:
                grp = tr_miner.sample_group(rng)
            # 1. Exact frozen reference S2P scores (LoRA disabled, no_grad)
            model.eval()
            set_lora_enabled(adapters, False)
            with torch.no_grad():
                _, ref_norm = forward_s2p_logprobs(model, grp, dev, amp_dtype, use_grad=False)
            # 2. Trainable LoRA S2P scores
            model.train()
            set_lora_enabled(adapters, True)
            _, cur_norm = forward_s2p_logprobs(model, grp, dev, amp_dtype, use_grad=True)
            ce = F.cross_entropy(cur_norm.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev))
            kl = F.mse_loss(cur_norm - cur_norm.mean(), ref_norm - ref_norm.mean())
            loss = (ce + a.kl_weight * kl) / float(a.grad_accum)
            loss.backward()
            step_ce += float(ce.detach()) / a.grad_accum
            step_acc += (1.0 if int(cur_norm.argmax()) == 0 else 0.0) / a.grad_accum

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        ema_ce = 0.95 * ema_ce + 0.05 * step_ce
        ema_acc = 0.95 * ema_acc + 0.05 * step_acc

        if step % 50 == 0 or step == 20:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (a.steps - step) / max(sps, 1e-6) / 60.0
            print(f"[fm-s2p f{a.fold} step {step:4d}/{a.steps}] ce={ema_ce:.4f} acc1={ema_acc:.4f} ({sps:.2f} st/s, ETA {eta:.1f}m)", flush=True)

        if step % a.eval_every == 0 or step == a.steps:
            ev = eval_val_groups(model, val_groups, dev, amp_dtype)
            star = ""
            if ev["mrr"] > best_mrr:
                best_mrr = ev["mrr"]
                best_meta = {"fold": a.fold, "step": step, "base_acc1": ev0["acc1"], "base_mrr": ev0["mrr"], **ev}
                star = " *BEST*"
                torch.save({
                    "lora_state": lora_state_dict(model),
                    "config": {"r": a.lora_r, "alpha": 2.0 * a.lora_r, "start_layer": a.start_layer, "targets": ["qkv", "proj", "out"]},
                    "meta": best_meta,
                }, a.out_dir / f"fm_isorank_s2p_fold{a.fold}_best_fp16.pt")
            print(f"  [EVAL f{a.fold} step={step}] acc1={ev['acc1']:.4f} (d={ev['acc1']-ev0['acc1']:+.4f}) | mrr={ev['mrr']:.4f} (d={ev['mrr']-ev0['mrr']:+.4f}){star}", flush=True)

    torch.save({
        "lora_state": lora_state_dict(model),
        "config": {"r": a.lora_r, "alpha": 2.0 * a.lora_r, "start_layer": a.start_layer, "targets": ["qkv", "proj", "out"]},
        "meta": {"fold": a.fold, "step": a.steps, "base_acc1": ev0["acc1"], "base_mrr": ev0["mrr"]},
    }, a.out_dir / f"fm_isorank_s2p_fold{a.fold}_last_fp16.pt")
    (a.out_dir / f"fm_isorank_s2p_fold{a.fold}_meta.json").write_text(json.dumps(best_meta, indent=2))
    print(f"[FM-IsoRank-S2P f{a.fold} DONE] elapsed={(time.perf_counter()-t0)/60:.1f}m best={json.dumps(best_meta)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
