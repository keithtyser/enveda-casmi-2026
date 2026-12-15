#!/usr/bin/env python3
"""Addendum 158 — NP-DeNovo-40M-v1: Low-KL NP-Focused Generative LoRA on Clean-Room 40M `npspec_2600k_fp32.pt`.

Targets the 12/55 (21.8%) unseen `np250` natural products (`med MW 403.6 Da`) missed by `v11b` and all 7
frozen-weight modes in Add.155.
- Starts from clean-room `npspec_2600k_fp32.pt` (40M, Scheme-1, context=1664, input_attention='full').
- Injects zero-init `r=32, alpha=64` LoRA across `blocks[2..11]` and merges cleanly back into an exact
  drop-in Scheme-1 checkpoint compatible with `write_structures.py --joint all --joint-order polar --beams 64`.
- Trains strictly on zero-leak `clean_pack_v4` (`fold != fold_id`, 0/247 f0 OOF overlap, 0 forbidden):
    75% Natural-Product stratum (2.5x weight on MW >= 380 Da) + 15% Enveda + 10% public,
    using exact `casmi.joint_rows.join_all(..., compact=False, most=48, context=1664)` multi-acquisition
    `polar`-ordered prefixes (1..6 acquisitions) + gentle `KL=0.05` reference anchor on structure tokens.
- Zero molecule IDs, SMILES, or InChIKeys printed.
"""
from __future__ import annotations
import os

import argparse
import copy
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

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
NIGHT = ROOT / "exp-20261205-night"
C7 = NIGHT / "clean_7of11"
PDIR = NIGHT / "oof_bench/panels"
HERE = Path(__file__).resolve().parent
RUNTIME = ROOT / "fusion-20261204/code/runtime"
VOCAB_PATH = NIGHT / "v4_bundle/pm9_mirror/vocabulary.json"
DEFAULT_CKPT = C7 / "kaggle_stage/ds_casmi_clean_v11_assets_v1/v10_scheme1_weights/npspec_2600k_fp32.pt"

for p in (str(RUNTIME / "source"), str(C7), str(C7 / "ver30_clean7"), str(HERE)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import train_clean_dreams_v1 as dr1  # noqa: E402
import train_fm_isorank_s2p as fmi  # noqa: E402
import train_mist2026_v2_multispec_gine as m2mod  # noqa: E402
import train_scheme1_isorank_s2p as s1iso  # noqa: E402
import ver30_common as vc  # noqa: E402
from casmi import joint_rows  # noqa: E402
from casmi import spectrum_likelihood as sl  # noqa: E402


def verify_zero_oof_fold_overlap(pack_dir: Path, folds: np.ndarray, fold_id: int) -> None:
    a_csv = PDIR / f"joint_oof_tims_f{fold_id}_answers.csv"
    if not a_csv.is_file():
        return
    mol_v13 = np.load(pack_dir / "mol_v13_key.npy")
    mol_raw = np.load(pack_dir / "mol_raw_ik14.npy")
    tr_idx = np.flatnonzero((folds >= 0) & (folds != int(fold_id)))
    tr_keys = {mol_v13[i].decode("ascii", "ignore").strip().upper()[:14] for i in tr_idx}
    tr_keys |= {mol_raw[i].decode("ascii", "ignore").strip().upper()[:14] for i in tr_idx}
    adf = pd.read_csv(a_csv)
    kcol = "v13_key" if "v13_key" in adf.columns else "inchikey14"
    eval_keys = {str(k).strip().upper()[:14] for k in adf[kcol].tolist()}
    ov = len(tr_keys & eval_keys)
    assert ov == 0, f"FAIL-CLOSED LEAK: {ov} fold-{fold_id} keys in train(folds != {fold_id})!"
    print(f"[FOLD-{fold_id} OOF ZERO-LEAK] PASS: 0/{len(eval_keys)} overlap with train(folds != {fold_id})", flush=True)


class NPJointDeNovoSampler:
    """Samples exact `joint_rows.join_all` multi-acq polar-ordered P2S rows with 75% NP / high-MW focus."""

    def __init__(
        self,
        pack_dir: Path,
        mol_pool: np.ndarray,
        vocab: dict,
        *,
        context: int = 1664,
        max_acqs: int = 6,
        max_peaks_block: int = 48,
        p_np: float = 0.75,
        p_env: float = 0.15,
        p_pub: float = 0.10,
        hi_mw_boost: float = 2.5,
    ):
        self.context = int(context)
        self.max_acqs = int(max_acqs)
        self.max_peaks_block = int(max_peaks_block)
        self.ad_names = vocab["adducts"]
        vc_ads = getattr(vc, "ADDUCT_NAMES", None) or getattr(vc, "ADDUCT_LIST", None)
        if vc_ads is None:
            vc_ads = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+H-H2O]+", "[M+FA-H]-", "[M+Cl]-", "[M+K]+"]
        ad_idx_map = {nm: idx for idx, nm in enumerate(self.ad_names)}
        self.aid_to_fm = {aid: ad_idx_map.get(nm, len(self.ad_names) - 1) for aid, nm in enumerate(vc_ads)}

        self.mol_spec_indptr = np.load(pack_dir / "mol_spec_indptr.npy")
        self.spec_adduct_id = np.load(pack_dir / "spec_adduct_id.npy")
        self.spec_mode = np.load(pack_dir / "spec_mode.npy")
        self.spec_prec_mz = np.load(pack_dir / "spec_prec_mz.npy")
        self.spec_is_enveda = np.load(pack_dir / "spec_is_enveda.npy")
        self.mol_np_flag = np.load(pack_dir / "mol_np_flag.npy")
        self.exact_mass = np.load(pack_dir / "mol_exact_mass.npy")
        self.smi_bytes = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        self.smi_ptr = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        self.spec_peak_indptr = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        self.peak_mz_q = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
        self.peak_it_q = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")
        self.text_cache: dict[int, tuple[str | None, float | None]] = {}

        np_m, np_w, env_m, env_w, pub_m, pub_w = [], [], [], [], [], []
        n_np_hi = 0
        for mi in mol_pool.tolist():
            s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
            if s1 <= s0:
                continue
            aids = self.spec_adduct_id[s0:s1]
            ok = ~np.isin(aids, list(dr1.DIMER_ADDUCT_IDS))
            if not ok.any():
                continue
            has_env = bool((self.spec_is_enveda[s0:s1][ok] > 0).any())
            has_neg = bool((self.spec_mode[s0:s1][ok] == 0).any())
            is_np = bool(self.mol_np_flag[mi] > 0)
            mw = float(self.exact_mass[mi])
            w = 1.4 if has_neg else 1.0
            if mw >= 380.0:
                w *= float(hi_mw_boost)
            if is_np:
                if mw >= 380.0:
                    n_np_hi += 1
                np_m.append(mi); np_w.append(w * (1.5 if has_env else 1.0))
            elif has_env:
                env_m.append(mi); env_w.append(w)
            else:
                pub_m.append(mi); pub_w.append(w)

        self.strata = []
        for arr, wts, ps in ((np_m, np_w, p_np), (env_m, env_w, p_env), (pub_m, pub_w, p_pub)):
            if arr:
                wa = np.asarray(wts, dtype=np.float64)
                wa /= wa.sum()
                self.strata.append((np.asarray(arr, dtype=np.int32), wa, float(ps)))
        sp = np.array([x[2] for x in self.strata], dtype=np.float64)
        self.strata_p = sp / sp.sum()
        print(
            f"[NPJointDeNovoSampler] np={len(np_m):,} (mw>=380: {n_np_hi:,}), env={len(env_m):,}, pub={len(pub_m):,} "
            f"| probs={np.round(self.strata_p, 3).tolist()}",
            flush=True,
        )

    def _get_text(self, mi: int) -> tuple[str | None, float | None]:
        if mi in self.text_cache:
            return self.text_cache[mi]
        smi = vc.read_varlen_str(self.smi_bytes, self.smi_ptr, int(mi))
        mol = Chem.MolFromSmiles(smi) if smi else None
        flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else ""
        txt = sl.structure_text(flat, "smiles:formula") if flat else None
        mass = sl.neutral_mass_of(txt) if txt else None
        if not txt or mass is None or sl.structure_tokens(txt, False) is None:
            txt, mass = None, None
        if len(self.text_cache) > 120000:
            self.text_cache.clear()
        self.text_cache[mi] = (txt, mass)
        return txt, mass

    def _build_mol_row(self, mi: int, rng: np.random.Generator) -> tuple[np.ndarray, int] | None:
        txt, mass = self._get_text(mi)
        if txt is None or mass is None:
            return None
        s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
        pos_s, neg_s = [], []
        for sid in range(s0, s1):
            if int(self.spec_adduct_id[sid]) in dr1.DIMER_ADDUCT_IDS:
                continue
            if int(self.spec_peak_indptr[sid + 1]) - int(self.spec_peak_indptr[sid]) < 3:
                continue
            if int(self.spec_mode[sid]) == 1:
                pos_s.append(sid)
            else:
                neg_s.append(sid)
        if not pos_s and not neg_s:
            return None

        rng.shuffle(pos_s)
        rng.shuffle(neg_s)
        # Match write_structures.py --joint-order polar: interleave pos & neg acquisitions
        n_pick = int(rng.integers(1, self.max_acqs + 1))
        chosen: list[int] = []
        ip = ineg = 0
        # 50% start pos, 50% start neg if both exist (usually polar puts pos first, alternate!)
        turn_pos = True
        while len(chosen) < n_pick and (ip < len(pos_s) or ineg < len(neg_s)):
            if turn_pos and ip < len(pos_s):
                chosen.append(pos_s[ip]); ip += 1
            elif (not turn_pos) and ineg < len(neg_s):
                chosen.append(neg_s[ineg]); ineg += 1
            elif ip < len(pos_s):
                chosen.append(pos_s[ip]); ip += 1
            elif ineg < len(neg_s):
                chosen.append(neg_s[ineg]); ineg += 1
            turn_pos = not turn_pos

        rows_one = []
        for sid in chosen:
            p0, p1 = int(self.spec_peak_indptr[sid]), int(self.spec_peak_indptr[sid + 1])
            mz = self.peak_mz_q[p0:p1].astype(np.float64) * 1e-4
            it = self.peak_it_q[p0:p1].astype(np.float64) / 65535.0
            aid = int(self.spec_adduct_id[sid])
            fm_ad = self.aid_to_fm.get(aid, len(self.ad_names) - 1)
            prec = float(self.spec_prec_mz[sid])
            # Add tiny realistic timsTOF neutral-mass jitter (~1.5 ppm) to measured mass
            meas = mass * (1.0 + float(rng.normal(0.0, 1.5e-6)))
            r = sl.encode3(
                txt, meas, prec, fm_ad, sl.INSTRUMENT_UNKNOWN, float("nan"),
                mz, it, max_peaks=self.max_peaks_block, floor=0.005, fine=False, notes=False,
            )
            if r is not None:
                rows_one.append(r)
        if not rows_one:
            return None
        if len(rows_one) == 1:
            toks, st = rows_one[0]
            return (toks, int(st)) if len(toks) <= self.context else None
        joined, st, _, _ = joint_rows.join_all(rows_one, compact=False, most=self.max_peaks_block, context=self.context)
        if joined is None or len(joined) > self.context:
            toks, st0 = rows_one[0]
            return (toks, int(st0)) if len(toks) <= self.context else None
        return np.asarray(joined, dtype=np.int16), int(st)

    def sample_batch(self, bs: int, rng: np.random.Generator) -> list[tuple[np.ndarray, int]]:
        out: list[tuple[np.ndarray, int]] = []
        tries = 0
        while len(out) < bs and tries < bs * 15:
            tries += 1
            si = int(rng.choice(len(self.strata), p=self.strata_p))
            mols_s, wts_s, _ = self.strata[si]
            mi = int(rng.choice(mols_s, p=wts_s))
            row = self._build_mol_row(mi, rng)
            if row is not None:
                out.append(row)
        return out


def merge_lora_to_clean_state_dict(model: nn.Module, orig_keys: list[str]) -> dict[str, torch.Tensor]:
    """Merge LoRALinear wrappers cleanly back into original base state_dict keys (fp32 drop-in for write_structures.py)."""
    merged = {}
    for name, mod in model.named_modules():
        if isinstance(mod, fmi.LoRALinear):
            with torch.no_grad():
                w_eff = mod.base.weight.detach().float() + float(mod.scale) * (
                    mod.lora_B.detach().float() @ mod.lora_A.detach().float()
                )
                merged[f"{name}.weight"] = w_eff.cpu().contiguous()
                if mod.base.bias is not None:
                    merged[f"{name}.bias"] = mod.base.bias.detach().float().cpu().contiguous()
    raw_sd = model.state_dict()
    out = {}
    for k in orig_keys:
        if k in merged:
            out[k] = merged[k]
        elif k in raw_sd:
            out[k] = raw_sd[k].detach().float().cpu().contiguous()
        else:
            # Handle wrapped `.base.` key if needed
            parts = k.rsplit(".", 1)
            alt = f"{parts[0]}.base.{parts[1]}" if len(parts) == 2 else k
            assert alt in raw_sd, f"Missing merged key: {k} (alt={alt})"
            out[k] = raw_sd[alt].detach().float().cpu().contiguous()
    return out


def forward_p2s_ce_kl(
    model: nn.Module,
    adapters: list[fmi.LoRALinear],
    rows: list[tuple[np.ndarray, int]],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    kl_weight: float,
    apply_noise: bool,
    gen: torch.Generator | None,
) -> tuple[torch.Tensor, float, float]:
    b = len(rows)
    max_len = max(len(r[0]) for r in rows)
    padded = np.full((b, max_len), sl.PAD, dtype=np.int64)
    starts = np.empty(b, dtype=np.int64)
    lens = np.empty(b, dtype=np.int64)
    for i, (toks, st) in enumerate(rows):
        padded[i, : len(toks)] = toks
        starts[i] = st
        lens[i] = len(toks)
    tokens = torch.from_numpy(padded).to(device)
    if apply_noise:
        tokens = sl.peak_noise(tokens, mz=0.10, intensity=0.10, fine=False, generator=gen)
    inp = tokens[:, :-1]
    tgt = tokens[:, 1:]

    pos = torch.arange(max_len - 1, device=device).unsqueeze(0)
    st_t = torch.from_numpy(starts - 1).to(device).unsqueeze(1)
    en_t = torch.from_numpy(lens - 1).to(device).unsqueeze(1)
    mask = (pos >= st_t) & (pos < en_t)

    fmi.set_lora_enabled(adapters, True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        cur_logits = model(inp)
    cur_sel = cur_logits[mask].float()
    tgt_sel = (tgt[mask] & sl.TOKEN_MASK).long()
    ce = F.cross_entropy(cur_sel, tgt_sel)

    kl_val = 0.0
    loss = ce
    if kl_weight > 0.0:
        with torch.no_grad():
            fmi.set_lora_enabled(adapters, False)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                ref_logits = model(inp)
            ref_sel = ref_logits[mask].float()
            fmi.set_lora_enabled(adapters, True)
        p_ref = F.softmax(ref_sel, dim=-1)
        log_p_ref = F.log_softmax(ref_sel, dim=-1)
        log_p_cur = F.log_softmax(cur_sel, dim=-1)
        kl = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).mean()
        kl_val = float(kl.item())
        loss = ce + float(kl_weight) * kl
    return loss, float(ce.item()), kl_val


@torch.no_grad()
def eval_val_ce(model, adapters, val_rows, device, amp_dtype, bs: int = 16) -> tuple[float, float]:
    model.eval()
    ces_ref, ces_lora = [], []
    for i in range(0, len(val_rows), bs):
        ch = val_rows[i : i + bs]
        _, ce_l, _ = forward_p2s_ce_kl(model, adapters, ch, device, amp_dtype, kl_weight=0.0, apply_noise=False, gen=None)
        ces_lora.append(ce_l)
        fmi.set_lora_enabled(adapters, False)
        _, ce_r, _ = forward_p2s_ce_kl(model, adapters, ch, device, amp_dtype, kl_weight=0.0, apply_noise=False, gen=None)
        ces_ref.append(ce_r)
        fmi.set_lora_enabled(adapters, True)
    return float(np.mean(ces_ref)), float(np.mean(ces_lora))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, default=C7 / "clean_pack_v4")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=C7 / "np_denovo_40m_v1_clean4")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--start-layer", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--max-train-min", type=float, default=48.0)
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()

    t0 = time.perf_counter()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tgen = torch.Generator(device=dev).manual_seed(a.seed)

    print(
        f"[Add.158 NP-DeNovo-40M-v1 f{a.fold}] dev={dev} amp={amp_dtype} ckpt={a.ckpt.name} "
        f"r={a.lora_r} start_layer={a.start_layer} steps={a.steps} bs={a.batch_size}x{a.grad_accum} lr={a.lr} kl={a.kl_weight}",
        flush=True,
    )

    # Zero-leak clean_pack_v4 audit + fail-closed OOF fold overlap check
    forbid_csv = HERE / "zero_leak_forbidden_keys.csv"
    folds_arr, audit = m2mod.verify_and_mask_zero_leak_v2(
        a.pack_dir, extra_exclude_csvs=([forbid_csv] if forbid_csv.is_file() else ())
    )
    assert audit["forbidden_overlap"] == 0 and audit["cross_fold_leak"] == 0 and audit["synthetic_spectra_count"] == 0
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)
    verify_zero_oof_fold_overlap(a.pack_dir, folds_arr, a.fold)

    tr_mols = np.flatnonzero((folds_arr >= 0) & (folds_arr != a.fold)).astype(np.int32)
    va_mols = np.flatnonzero(folds_arr == a.fold).astype(np.int32)

    vocab = json.loads(VOCAB_PATH.read_text())
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    orig_keys = list(ck["model"].keys())
    cfg = dict(ck["config"])
    model = sl.build_model(**cfg)
    model.load_state_dict(ck["model"], strict=True)
    adapters, targets = s1iso.inject_scheme1_lora(model, start_layer=a.start_layer, r=a.lora_r, alpha=a.lora_alpha)
    model.to(dev)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"[Model] params trainable={n_tr/1e6:.2f}M / total={n_tot/1e6:.2f}M | targets={targets} | context={cfg['context']}", flush=True)

    tr_sampler = NPJointDeNovoSampler(a.pack_dir, tr_mols, vocab, context=int(cfg["context"]), p_np=0.75, p_env=0.15, p_pub=0.10, hi_mw_boost=2.5)
    va_sampler = NPJointDeNovoSampler(a.pack_dir, va_mols, vocab, context=int(cfg["context"]), p_np=0.85, p_env=0.10, p_pub=0.05, hi_mw_boost=2.5)
    val_rows = va_sampler.sample_batch(256, np.random.default_rng(a.seed + 77))
    print(f"[Val] Fixed {len(val_rows)} clean fold-{a.fold} NP-heavy joint P2S validation rows", flush=True)

    ce_ref0, ce_lora0 = eval_val_ce(model, adapters, val_rows, dev, amp_dtype)
    print(f"[Step 0 parity] val_ce ref={ce_ref0:.5f} lora={ce_lora0:.5f} diff={abs(ce_ref0-ce_lora0):.2e}", flush=True)
    assert abs(ce_ref0 - ce_lora0) < 1e-4, f"Step-0 LoRA parity failed: {ce_ref0} vs {ce_lora0}"

    # Pre-flight merge+reload dry-run BEFORE training so checkpoint saving cannot fail mid-run!
    sd0 = merge_lora_to_clean_state_dict(model, orig_keys)
    m0_chk = sl.build_model(**ck["config"])
    m0_chk.load_state_dict(sd0, strict=True)
    max_w_diff = max(float((sd0[k] - ck["model"][k].float()).abs().max().item()) for k in orig_keys)
    del m0_chk, sd0
    print(f"[Step 0 merge dry-run PASS] strict_load=True max_w_diff={max_w_diff:.2e}", flush=True)
    assert max_w_diff < 1e-5, f"Step-0 merged state_dict mismatch: {max_w_diff}"

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    best_ce = ce_lora0
    best_step = 0
    best_ckpt_path = a.out_dir / f"np_denovo_40m_v1_fold{a.fold}_best.pt"
    last_ckpt_path = a.out_dir / f"np_denovo_40m_v1_fold{a.fold}_last.pt"

    def _save_dropin(path: Path, step_i: int, val_ce: float) -> None:
        sd_clean = merge_lora_to_clean_state_dict(model, orig_keys)
        payload = {
            "model": sd_clean,
            "config": copy.deepcopy(ck["config"]),
            "args": copy.deepcopy(ck.get("args", {})),
            "step": int(ck.get("step", 0)) + int(step_i),
            "np_denovo_meta": {"fold": a.fold, "ft_step": step_i, "val_ce": round(val_ce, 5), "base_ckpt": a.ckpt.name},
        }
        torch.save(payload, path)

    t_tr = time.perf_counter()
    ce_acc = kl_acc = 0.0
    n_log = 0
    wall_stopped = False
    final_step = 0

    for step in range(1, a.steps + 1):
        final_step = step
        if step <= a.warmup_steps:
            lr_s = a.lr * float(step) / float(max(1, a.warmup_steps))
        else:
            prog = float(step - a.warmup_steps) / float(max(1, a.steps - a.warmup_steps))
            lr_s = a.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_s

        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            batch = tr_sampler.sample_batch(a.batch_size, rng)
            loss, ce_v, kl_v = forward_p2s_ce_kl(
                model, adapters, batch, dev, amp_dtype, kl_weight=a.kl_weight, apply_noise=True, gen=tgen,
            )
            (loss / float(a.grad_accum)).backward()
            ce_acc += ce_v / float(a.grad_accum)
            kl_acc += kl_v / float(a.grad_accum)
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        n_log += 1

        if step in (1, 50, 150) or (step % 150 == 0):
            dt_m = (time.perf_counter() - t_tr) / 60.0
            sps = step / max(time.perf_counter() - t_tr, 1e-6)
            eta_m = (a.steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"[np-denovo f={a.fold} step {step:4d}/{a.steps}] lr={lr_s:.2e} ce={ce_acc/n_log:.4f} kl={kl_acc/n_log:.4f} "
                f"({sps:.2f} st/s, elapsed={dt_m:.1f}m, ETA={eta_m:.1f}m)",
                flush=True,
            )
            ce_acc = kl_acc = 0.0
            n_log = 0

        if step % a.eval_every == 0 or step == a.steps:
            ce_r, ce_l = eval_val_ce(model, adapters, val_rows, dev, amp_dtype)
            star = ""
            if ce_l < best_ce:
                best_ce = ce_l
                best_step = step
                _save_dropin(best_ckpt_path, step, ce_l)
                star = " *BEST*"
            print(f"  [EVAL f={a.fold} step={step}] val_ce: ref={ce_r:.5f} -> lora={ce_l:.5f} (d={ce_l-ce_r:+.5f}){star}", flush=True)

        if (time.perf_counter() - t_tr) / 60.0 >= a.max_train_min:
            wall_stopped = True
            print(f"[WALL GUARD] Stopping cleanly at step {step} ({(time.perf_counter()-t_tr)/60.0:.1f}m)", flush=True)
            break

    _save_dropin(last_ckpt_path, final_step, best_ce)
    if not best_ckpt_path.is_file():
        _save_dropin(best_ckpt_path, final_step, best_ce)

    # Verify drop-in loadability via sl.build_model(..., strict=True)
    ck_chk = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    m_chk = sl.build_model(**ck_chk["config"])
    m_chk.load_state_dict(ck_chk["model"], strict=True)
    print(
        f"[TRAIN DONE Add.158 f{a.fold}] step={final_step} wall_stopped={wall_stopped} best_step={best_step} "
        f"val_ce: {ce_ref0:.5f} -> {best_ce:.5f} ({best_ce-ce_ref0:+.5f}) | dropin_load_ok=True | total={(time.perf_counter()-t0)/60.0:.1f}m",
        flush=True,
    )
    meta_out = {
        "fold": a.fold, "final_step": final_step, "best_step": best_step, "wall_stopped": wall_stopped,
        "val_ce_ref": round(ce_ref0, 5), "val_ce_best": round(best_ce, 5), "d_val_ce": round(best_ce - ce_ref0, 5),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "best_ckpt": str(best_ckpt_path), "last_ckpt": str(last_ckpt_path),
    }
    (a.out_dir / f"np_denovo_40m_v1_fold{a.fold}_train_meta.json").write_text(json.dumps(meta_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
