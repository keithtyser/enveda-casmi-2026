#!/usr/bin/env python3
"""v15: Train 5-fold r=64 upper-10-layer Hardest-Tanimoto Joint P2S+S2P LoRA on ALL 4 Scheme-1 models
(long11, long10, npspec, AND t7 [teacher.pt]).

100% clean-room data (clean_train_pack_v5 + hard_isomers_top8.npz).
Strict zero-leak selection on val_np250_dev + val_c3_dev200 ONLY (a1_152 strictly blind!).
8-way Hard-Isomer Slates (5 hardest-Tanimoto + 2 random same-formula), NEG_ONLY + mid/high-mass upsampling,
ListNet + Hardest-Negative Margin + NLL Anchor + Top-2 SWA soup check.
"""
from __future__ import annotations
import os

import argparse
import json
import math
import pathlib
import pickle
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = pathlib.Path(os.environ.get("CASMI_DATA_DIR", "./data"))
CODE_V5 = BASE / "code/clean_code_v5/ver30_clean_core"
FM_SRC = BASE / "code/fm_src/runtime/source"
sys.modules.setdefault("pathlib._local", pathlib)
if str(CODE_V5) not in sys.path:
    sys.path.insert(0, str(CODE_V5))
if str(FM_SRC) not in sys.path:
    sys.path.insert(0, str(FM_SRC))

from rdkit import Chem, RDLogger
from fiora_os_v1_pure_torch import PACK_ADDUCT_ID_TO_STR
from casmi import joint_rows, spectrum_likelihood as sl

RDLogger.DisableLog("rdApp.*")
DIMER_ADDUCT_IDS = frozenset({8, 9, 17, 21})
PACK_INST_TO_PM9 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 6}

MODEL_PATHS = {
    "long11": BASE / "data/s12_pm9/long11.pt",
    "long10": BASE / "data/v10_assets/v10_scheme1_weights/long10_3296k_fp32.pt",
    "npspec": BASE / "data/v10_assets/v10_scheme1_weights/npspec_2600k_fp32.pt",
    "t7": BASE / "data/r316_weights/teacher.pt",
}


class TrainableLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = float(alpha) / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32, device=dev) * (1.0 / math.sqrt(base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale


def inject_scheme1_lora(model: nn.Module, start_layer: int = 2, r: int = 64, alpha: float = 128.0) -> list[TrainableLoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    adapters: list[TrainableLoRALinear] = []
    for i in range(start_layer, len(model.blocks)):
        blk = model.blocks[i]
        for attr in ("qkv", "proj"):
            mod = getattr(blk, attr, None)
            if isinstance(mod, nn.Linear):
                w = TrainableLoRALinear(mod, r=r, alpha=alpha)
                setattr(blk, attr, w)
                adapters.append(w)
        mlp = getattr(blk, "mlp", None)
        if isinstance(mlp, nn.Sequential):
            for idx_m in (0, 2):
                if idx_m < len(mlp) and isinstance(mlp[idx_m], nn.Linear):
                    w = TrainableLoRALinear(mlp[idx_m], r=r, alpha=alpha)
                    mlp[idx_m] = w
                    adapters.append(w)
        else:
            for attr in ("gate", "out"):
                mod = getattr(blk, attr, None)
                if isinstance(mod, nn.Linear):
                    w = TrainableLoRALinear(mod, r=r, alpha=alpha)
                    setattr(blk, attr, w)
                    adapters.append(w)
    return adapters


def build_pack_adduct_to_pm9(vocab: dict[str, Any]) -> dict[int, tuple[int, str]]:
    pm9_add = {nm: idx for idx, nm in enumerate(vocab["adducts"])}
    out: dict[int, tuple[int, str]] = {}
    for aid, nm in PACK_ADDUCT_ID_TO_STR.items():
        if nm in pm9_add:
            out[aid] = (pm9_add[nm], nm)
        else:
            fallback = "[M+H]+" if aid in (0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 22) else "[M-H]-"
            out[aid] = (pm9_add.get(fallback, 0), fallback)
    return out


def pad_rows(rows: Sequence[tuple[np.ndarray, int]], dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(rows)
    mx = max(len(r[0]) for r in rows)
    arr = np.full((b, mx), sl.PAD, dtype=np.int64)
    st = np.empty(b, dtype=np.int64)
    ln = np.empty(b, dtype=np.int64)
    for i, (toks, s_i) in enumerate(rows):
        arr[i, : len(toks)] = toks
        st[i] = int(s_i)
        ln[i] = len(toks)
    return torch.from_numpy(arr).to(dev), torch.from_numpy(st).to(dev), torch.from_numpy(ln).to(dev)


def split_forward_seq_ll_s1(
    model: nn.Module,
    tokens: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    start_layer: int,
    lora_on: bool,
    adapters: list[TrainableLoRALinear],
    dev: torch.device,
    use_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    inp = tokens[:, :-1]
    tgt = tokens[:, 1:] & sl.TOKEN_MASK
    b_sz, n = inp.shape
    pos = torch.arange(n, device=dev).unsqueeze(0)
    mask = (pos >= (starts - 1).unsqueeze(1)) & (pos < (lens - 1).unsqueeze(1))
    both_ways = model.config.get("input_attention") == "full"
    has_feature = getattr(model, "feature", None) is not None

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        x = model.embed(inp)
        if has_feature:
            x = x + model.feature(model.peak_features(inp, None).to(model.feature.weight.dtype))
        if model.position is not None:
            x = x + model.position(torch.arange(n, device=dev))
            rotation = None
        else:
            widths = (
                tuple(int(w) for w in model.config["head_widths"])
                if model.config.get("head_widths")
                else (model.config["width"] // model.config["heads"],) * model.config["heads"]
            )
            rotation = {
                each: (getattr(model, f"cos{each}")[:n].to(x.dtype), getattr(model, f"sin{each}")[:n].to(x.dtype))
                for each in set(widths)
            }
        see = sl.input_attention_mask(sl.input_block_ends(inp), n, dev)[:, None] if both_ways else None
        for idx_b in range(start_layer):
            x = model.blocks[idx_b](x, rotation, None, see)

    h_mid = x.detach()
    for ad in adapters:
        ad.enabled = lora_on
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        xh = h_mid
        for idx_b in range(start_layer, len(model.blocks)):
            xh = model.blocks[idx_b](xh, rotation, None, see)
        logits = model.ln(xh) @ model.embed.weight.T

    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), reduction="none").view(b_sz, n)
    tok_cnt = mask.sum(dim=-1).clamp_min(1.0)
    sum_lp = -(nll * mask).sum(dim=-1)
    mean_nll = (nll * mask).sum(dim=-1) / tok_cnt
    return sum_lp, mean_nll


@torch.no_grad()
def evaluate_scheme1_val(
    model: nn.Module,
    adapters: list[TrainableLoRALinear],
    val_items: list[dict[str, Any]],
    pack_aid_map: dict[int, tuple[int, str]],
    dev: torch.device,
    *,
    lora_on: bool = True,
    max_peaks: int = 128,
    floor: float = 0.005,
    fine: bool = False,
    notes: bool = False,
    max_seq: int = 1536,
) -> dict[str, float]:
    model.eval()
    for ad in adapters:
        ad.enabled = lora_on

    text_cache: dict[str, tuple[str | None, float | None]] = {}

    def _s1_txt(smi: str) -> tuple[str | None, float | None]:
        got = text_cache.get(smi)
        if got is not None:
            return got
        m = Chem.MolFromSmiles(smi)
        if m is None:
            out = (None, None)
        else:
            csmi = Chem.MolToSmiles(m, isomericSmiles=False)
            txt = sl.structure_text(csmi, "smiles:formula")
            ms = sl.neutral_mass_of(txt) if txt else None
            out = (txt, float(ms)) if (txt and sl.structure_tokens(txt, fine) and ms is not None) else (None, None)
        text_cache[smi] = out
        return out

    rows_p, owners_p = [], []
    rows_s, owners_s = [], []
    for mi, it in enumerate(val_items):
        cand_sp = []
        for sp in it["specs"]:
            aid = int(sp.get("adduct_id", 0))
            if aid in DIMER_ADDUCT_IDS or len(sp.get("mz", ())) == 0:
                continue
            pm9_a, ad_nm = pack_aid_map.get(aid, (1, "[M+H]+"))
            ce_v = float(sp.get("ce_ev", 25.0))
            if not math.isfinite(ce_v):
                ce_v = -1.0
            cand_sp.append((sp, pm9_a, ad_nm, ce_v))
        if not cand_sp:
            continue
        order = joint_rows.acquisition_order([c[2] for c in cand_sp], [c[3] for c in cand_sp], "polar", min(4, len(cand_sp)))
        valid_specs = []
        for si in order[:4]:
            sp, pm9_a, ad_nm, ce_v = cand_sp[si]
            pm9_inst = PACK_INST_TO_PM9.get(int(sp.get("inst_id", 1)), 1)
            pmz = float(sp["prec_mz"])
            mz = np.asarray(sp["mz"], dtype=np.float64)
            it_v = np.asarray(sp["it"], dtype=np.float64)
            pk_p = sl.peak_tokens(mz, it_v, max_peaks=max_peaks, floor=floor, fine=fine)
            if not pk_p:
                continue
            mm = sl.measured_mass(pmz, ad_nm)
            valid_specs.append((pmz, pm9_a, pm9_inst, ce_v, mz, it_v, pk_p, mm))
        if not valid_specs:
            continue

        for ci, smi in enumerate(it["cand_smis"]):
            txt, ms = _s1_txt(smi)
            if txt is None or ms is None:
                continue
            for pmz, pm9_a, pm9_inst, ce_v, mz, it_v, pk_p, mm in valid_specs:
                rp = sl.encode3(txt, mm, pmz, pm9_a, pm9_inst, ce_v, mz, it_v, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes, peaks=pk_p)
                if rp is not None and len(rp[0]) <= max_seq:
                    rows_p.append(rp); owners_p.append((mi, ci))
                rs = sl.encode2(txt, ms, pmz, pm9_a, pm9_inst, ce_v, mz, it_v, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes, peaks=pk_p)
                if rs is not None and len(rs[0]) <= max_seq:
                    rows_s.append(rs); owners_s.append((mi, ci))

    def _score_rows(rows: list[tuple[np.ndarray, int]]) -> np.ndarray:
        out = np.full(len(rows), np.nan, dtype=np.float64)
        if not rows:
            return out
        order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
        both_ways = model.config.get("input_attention") == "full"
        has_feature = getattr(model, "feature", None) is not None
        lo = 0
        while lo < len(order):
            hi = lo + 1
            while hi < len(order) and (hi - lo) < 64 and (hi - lo + 1) * len(rows[order[hi]][0]) <= 20480:
                hi += 1
            batch_rows = [rows[order[j]] for j in range(lo, hi)]
            toks, st, ln = pad_rows(batch_rows, dev)
            inp, tgt = toks[:, :-1], (toks[:, 1:] & sl.TOKEN_MASK)
            n = inp.shape[1]
            pos = torch.arange(n, device=dev).unsqueeze(0)
            msk = (pos >= (st - 1).unsqueeze(1)) & (pos < (ln - 1).unsqueeze(1))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = model.embed(inp)
                if has_feature:
                    x = x + model.feature(model.peak_features(inp, None).to(model.feature.weight.dtype))
                if model.position is not None:
                    x = x + model.position(torch.arange(n, device=dev))
                    rotation = None
                else:
                    widths = (
                        tuple(int(w) for w in model.config["head_widths"])
                        if model.config.get("head_widths")
                        else (model.config["width"] // model.config["heads"],) * model.config["heads"]
                    )
                    rotation = {
                        each: (getattr(model, f"cos{each}")[:n].to(x.dtype), getattr(model, f"sin{each}")[:n].to(x.dtype))
                        for each in set(widths)
                    }
                see = sl.input_attention_mask(sl.input_block_ends(inp), n, dev)[:, None] if both_ways else None
                for blk in model.blocks:
                    x = blk(x, rotation, None, see)
                logits = model.ln(x) @ model.embed.weight.T
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), reduction="none").view(len(batch_rows), -1)
            lps = -(nll * msk).sum(dim=-1).cpu().numpy()
            for j, oi in enumerate(range(lo, hi)):
                out[order[oi]] = float(lps[j])
            lo = hi
        return out

    lp_p = _score_rows(rows_p)
    lp_s = _score_rows(rows_s)

    p_scores = {i: np.full(len(it["cand_is_truth"]), -1e9, dtype=np.float64) for i, it in enumerate(val_items)}
    p_acc: dict[tuple[int, int], float] = {}
    for (mi, ci), v in zip(owners_p, lp_p):
        if math.isfinite(v):
            p_acc[(mi, ci)] = p_acc.get((mi, ci), 0.0) + float(v)
    for (mi, ci), v in p_acc.items():
        p_scores[mi][ci] = v

    s_scores = {i: np.full(len(it["cand_is_truth"]), -1e9, dtype=np.float64) for i, it in enumerate(val_items)}
    s_acc: dict[tuple[int, int], float] = {}
    for (mi, ci), v in zip(owners_s, lp_s):
        if math.isfinite(v):
            s_acc[(mi, ci)] = s_acc.get((mi, ci), 0.0) + float(v)
    for (mi, ci), v in s_acc.items():
        s_scores[mi][ci] = v

    mrr_p, mrr_s, mrr_j = [], [], []
    for mi, it in enumerate(val_items):
        ys = it["cand_is_truth"]
        sp = p_scores[mi]
        ss = s_scores[mi]

        def _z(v):
            ok = v > -1e8
            if int(ok.sum()) < 2:
                return np.where(ok, 0.0, -1e9)
            mu = float(np.mean(v[ok]))
            sd = float(np.std(v[ok]))
            return np.where(ok, (v - mu) / max(sd, 1e-6), -1e9)

        sj = _z(sp) + _z(ss)
        for lst, sc in ((mrr_p, sp), (mrr_s, ss), (mrr_j, sj)):
            hits = np.flatnonzero(ys[np.argsort(-sc, kind="mergesort")] > 0)
            lst.append((1.0 / (int(hits[0]) + 1)) if (len(hits) > 0 and int(hits[0]) < 25) else 0.0)
    return {
        "p2s_mrr": round(float(np.mean(mrr_p)), 4),
        "s2p_mrr": round(float(np.mean(mrr_s)), 4),
        "joint_mrr": round(float(np.mean(mrr_j)), 4),
    }


def _extract_lora_sd(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        nm: param.detach().cpu().half().clone()
        for nm, param in model.named_parameters()
        if ".lora_A" in nm or ".lora_B" in nm
    }


def _load_lora_sd(model: nn.Module, lsd: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for nm, param in model.named_parameters():
            if nm in lsd:
                param.copy_(lsd[nm].to(param.device, dtype=param.dtype))


def train_single_backbone(name: str, ckpt_path: pathlib.Path | str, args: argparse.Namespace, data: dict[str, Any], dev: torch.device):
    t_m0 = time.perf_counter()
    ckpt_p = pathlib.Path(ckpt_path)
    out_model_dir = args.out_dir / name
    out_model_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = state["config"]
    c_args = state.get("args") or {}
    model = sl.build_model(**cfg).to(dev)
    sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in state["model"].items()}
    model.load_state_dict(sd)
    del state, sd

    max_peaks = int(c_args.get("max_peaks", sl.MAX_PEAKS))
    floor = float(c_args.get("floor", sl.FLOOR))
    fine = bool(cfg.get("fine", False))
    notes = bool(cfg.get("notes", False))

    adapters = inject_scheme1_lora(model, start_layer=args.start_layer, r=args.r, alpha=args.alpha)
    lora_params = [p for ad in adapters for p in (ad.lora_A, ad.lora_B)]
    print(f"\n[V15-{name.upper()} HARD-ISO LORA] layers={len(model.blocks)} start={args.start_layer} r={args.r} lora_modules={len(adapters)} params={sum(p.numel() for p in lora_params):,}", flush=True)

    pack_aid_map = data["pack_aid_map"]
    clean_mask = data["clean_mask"]
    fold_arr = data["fold_arr"]
    sp_indptr = data["sp_indptr"]
    pk_indptr = data["pk_indptr"]
    sp_prec = data["sp_prec"]
    sp_mode = data["sp_mode"]
    sp_add = data["sp_add"]
    sp_inst = data["sp_inst"]
    sp_ce = data["sp_ce"]
    pk_mz_q = data["pk_mz_q"]
    pk_it_q = data["pk_it_q"]
    mol_mass = data["mol_mass"]
    mol_np = data["mol_np"]
    mol_smis = data["mol_smis"]
    mol_fms = data["mol_fms"]
    mol_vk = data["mol_vk"]
    sp_env = data["sp_env"]
    pub_smis = data["pub_smis"]
    pub_vk = data["pub_vk"]
    fm_to_pub = data["fm_to_pub"]
    fm_to_tr = data["fm_to_tr"]
    hard_idx = data["hard_idx"]
    hard_is_pub = data["hard_is_pub"]
    n_hard = data["n_hard"]
    val_packs = data["val_packs"]

    text_cache: dict[str, tuple[str | None, float | None]] = {}

    def _s1_text(smi: str) -> tuple[str | None, float | None]:
        got = text_cache.get(smi)
        if got is not None:
            return got
        m = Chem.MolFromSmiles(smi)
        if m is None:
            out = (None, None)
        else:
            csmi = Chem.MolToSmiles(m, isomericSmiles=False)
            txt = sl.structure_text(csmi, "smiles:formula")
            ms = sl.neutral_mass_of(txt) if txt else None
            out = (txt, float(ms)) if (txt and sl.structure_tokens(txt, fine) and ms is not None) else (None, None)
        if len(text_cache) < 350000:
            text_cache[smi] = out
        return out

    t_b0 = time.perf_counter()
    b0_np = evaluate_scheme1_val(model, adapters, val_packs["val_np250_dev"], pack_aid_map, dev, lora_on=False, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
    b0_c3 = evaluate_scheme1_val(model, adapters, val_packs["val_c3_dev200"], pack_aid_map, dev, lora_on=False, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
    b0_a1 = evaluate_scheme1_val(model, adapters, val_packs["a1_152_tf012"], pack_aid_map, dev, lora_on=False, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
    print(f"  [{name} STEP 0 FROZEN ({time.perf_counter()-t_b0:.1f}s)] np250={json.dumps(b0_np)} | c3={json.dumps(b0_c3)} | blind_a1={json.dumps(b0_a1)}", flush=True)

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    summary = {"b0_np": b0_np, "b0_c3": b0_c3, "b0_a1": b0_a1, "folds": {}}
    k_neg_need = args.k_slate - 1
    n_hard_target = min(5, k_neg_need)

    for fk in folds:
        tf0 = time.perf_counter()
        with torch.no_grad():
            for ad in adapters:
                ad.lora_A.normal_(0.0, 1.0 / math.sqrt(ad.base.in_features))
                ad.lora_B.zero_()

        tr_mask = clean_mask & (fold_arr != fk)
        train_ids = np.flatnonzero(tr_mask).astype(np.int32)
        wts = np.full(len(train_ids), 0.4, dtype=np.float64)
        for j, mi in enumerate(train_ids):
            s0, s1 = int(sp_indptr[mi]), int(sp_indptr[mi + 1])
            has_e = bool(np.any(sp_env[s0:s1] > 0))
            is_n = bool(mol_np[mi] > 0)
            if has_e and is_n:
                w = 5.0
            elif has_e:
                w = 3.5
            elif is_n:
                w = 1.8
            else:
                w = 0.4
            modes = sp_mode[s0:s1]
            if len(modes) > 0 and int(np.sum(modes == 1)) == 0 and int(np.sum(modes == 0)) > 0:
                w *= 2.0
            mm_val = float(mol_mass[mi])
            if 400.0 <= mm_val <= 1150.0:
                w *= 1.6
            wts[j] = w
        probs = wts / wts.sum()
        rng = np.random.default_rng(157700 + fk * 131 + sum(ord(c) for c in name) * 19)

        opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-2)
        warmup = 50

        def _lr_lambda(st_i: int) -> float:
            if st_i < warmup:
                return float(st_i + 1) / float(warmup)
            prog = float(st_i - warmup) / max(1.0, float(args.steps_per_fold - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        def _sample_slates(want_p2s: bool, b_mols: int) -> list[list[tuple[np.ndarray, int]]]:
            out_slates = []
            tries = 0
            while len(out_slates) < b_mols and tries < 90:
                tries += 1
                mi = int(rng.choice(train_ids, p=probs))
                txt_t, ms_t = _s1_text(mol_smis[mi])
                if txt_t is None or ms_t is None:
                    continue
                fm = mol_fms[mi]
                tvk = mol_vk[mi]

                neg_txts: list[tuple[str, float]] = []
                nh = int(n_hard[mi])
                if nh > 0:
                    for hk in rng.permutation(nh):
                        hidx = int(hard_idx[mi, hk])
                        if hidx < 0:
                            continue
                        if hard_is_pub[mi, hk] == 1:
                            smi_h = pub_smis[hidx]
                        else:
                            if not clean_mask[hidx] or fold_arr[hidx] == fk:
                                continue
                            smi_h = mol_smis[hidx]
                        tn, mn = _s1_text(smi_h)
                        if tn is not None and mn is not None and tn != txt_t and all(tn != x[0] for x in neg_txts):
                            neg_txts.append((tn, mn))
                            if len(neg_txts) >= n_hard_target:
                                break

                pub_pool = fm_to_pub.get(fm)
                if len(neg_txts) < k_neg_need and pub_pool is not None and len(pub_pool) > 0:
                    for pi in rng.choice(pub_pool, size=min(24, len(pub_pool)), replace=len(pub_pool) < 24):
                        pi_i = int(pi)
                        if pub_vk[pi_i] == tvk:
                            continue
                        tn, mn = _s1_text(pub_smis[pi_i])
                        if tn is not None and mn is not None and tn != txt_t and all(tn != x[0] for x in neg_txts):
                            neg_txts.append((tn, mn))
                            if len(neg_txts) >= k_neg_need:
                                break

                if len(neg_txts) < k_neg_need:
                    tr_pool = fm_to_tr.get(fm)
                    if tr_pool is not None and len(tr_pool) > 1:
                        for ti in rng.choice(tr_pool, size=min(20, len(tr_pool)), replace=True):
                            ti_i = int(ti)
                            if mol_vk[ti_i] == tvk or fold_arr[ti_i] == fk or not clean_mask[ti_i]:
                                continue
                            tn, mn = _s1_text(mol_smis[ti_i])
                            if tn is not None and mn is not None and tn != txt_t and all(tn != x[0] for x in neg_txts):
                                neg_txts.append((tn, mn))
                                if len(neg_txts) >= k_neg_need:
                                    break

                while len(neg_txts) < k_neg_need:
                    ri = int(rng.choice(train_ids))
                    if ri == mi:
                        continue
                    tn, mn = _s1_text(mol_smis[ri])
                    if tn is not None and mn is not None and tn != txt_t:
                        neg_txts.append((tn, mn))

                s0, s1 = int(sp_indptr[mi]), int(sp_indptr[mi + 1])
                sids = [si for si in range(s0, s1) if int(sp_add[si]) not in DIMER_ADDUCT_IDS and pk_indptr[si + 1] > pk_indptr[si]]
                if not sids:
                    continue
                si = int(rng.choice(sids))
                aid = int(sp_add[si])
                pm9_a, ad_nm = pack_aid_map.get(aid, (1, "[M+H]+"))
                pm9_inst = PACK_INST_TO_PM9.get(int(sp_inst[si]), 1)
                ce_v = float(sp_ce[si])
                if not math.isfinite(ce_v):
                    ce_v = -1.0
                pmz = float(sp_prec[si])
                p0, p1 = int(pk_indptr[si]), int(pk_indptr[si + 1])
                mz = pk_mz_q[p0:p1].astype(np.float64) * 1e-4
                it_v = pk_it_q[p0:p1].astype(np.float64)
                pk_side = sl.peak_tokens(mz, it_v, max_peaks=max_peaks, floor=floor, fine=fine)
                if not pk_side:
                    continue
                mm = sl.measured_mass(pmz, ad_nm)

                cands = [(txt_t, ms_t)] + neg_txts[:k_neg_need]
                rows = []
                for tc, mc in cands:
                    if want_p2s:
                        r = sl.encode3(tc, mm, pmz, pm9_a, pm9_inst, ce_v, mz, it_v, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes, peaks=pk_side)
                    else:
                        r = sl.encode2(tc, mc, pmz, pm9_a, pm9_inst, ce_v, mz, it_v, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes, peaks=pk_side)
                    if r is None or len(r[0]) > 1280:
                        break
                    rows.append(r)
                if len(rows) == args.k_slate:
                    out_slates.append(rows)
            return out_slates

        best_score = -1.0
        best_meta: dict[str, Any] = {}
        eval_snaps: list[tuple[float, dict[str, torch.Tensor], dict[str, Any]]] = []
        best_path = out_model_dir / f"v15_{name}_hardiso_lora_fold{fk}_best_fp16.pt"
        loss_p_acc, loss_s_acc = [], []
        t_last = time.perf_counter()

        for step in range(1, args.steps_per_fold + 1):
            model.train()
            if getattr(model, "feature", None) is not None:
                model.feature.eval()
            opt.zero_grad(set_to_none=True)

            for want_p2s, w_rank, w_nll, acc_lst in (
                (True, 0.50, 0.14, loss_p_acc),
                (True, 0.50, 0.14, loss_p_acc),
                (False, 0.50, 0.10, loss_s_acc),
                (False, 0.50, 0.10, loss_s_acc),
            ):
                slates = _sample_slates(want_p2s=want_p2s, b_mols=args.b_mols)
                if not slates:
                    continue
                flat_rows = [r for slt in slates for r in slt]
                toks, st, ln = pad_rows(flat_rows, dev)
                sum_lp, mean_nll = split_forward_seq_ll_s1(model, toks, st, ln, args.start_layer, True, adapters, dev)
                k_m = len(slates)
                lp_mat = sum_lp.view(k_m, args.k_slate)
                nll_t = mean_nll.view(k_m, args.k_slate)[:, 0].mean()
                loss_rank = F.cross_entropy(lp_mat, torch.zeros(k_m, dtype=torch.long, device=dev))
                hard_neg = lp_mat[:, 1:].max(dim=-1).values
                loss_margin = F.relu(1.5 - (lp_mat[:, 0] - hard_neg)).mean()
                loss_mb = w_rank * (loss_rank + 0.25 * loss_margin) + w_nll * nll_t
                loss_mb.backward()
                acc_lst.append(float(loss_rank.item()))

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()

            if step == 10 or step % 150 == 0:
                dt_s = time.perf_counter() - t_last
                t_last = time.perf_counter()
                lp_v = float(np.mean(loss_p_acc[-50:])) if loss_p_acc else 0.0
                ls_v = float(np.mean(loss_s_acc[-50:])) if loss_s_acc else 0.0
                print(f"  [V15-{name} F{fk} step {step:4d}/{args.steps_per_fold}] ({dt_s:.1f}s) p2s={lp_v:.4f} s2p={ls_v:.4f}", flush=True)

            if step % args.eval_every == 0 or step == args.steps_per_fold:
                ev_np = evaluate_scheme1_val(model, adapters, val_packs["val_np250_dev"], pack_aid_map, dev, lora_on=True, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
                ev_c3 = evaluate_scheme1_val(model, adapters, val_packs["val_c3_dev200"], pack_aid_map, dev, lora_on=True, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
                ev_a1 = evaluate_scheme1_val(model, adapters, val_packs["a1_152_tf012"], pack_aid_map, dev, lora_on=True, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
                sc = 0.60 * ev_np["joint_mrr"] + 0.40 * ev_c3["joint_mrr"]
                print(f"  [V15-{name} F{fk} step {step:4d} VAL] sel={sc:.4f} | np250={json.dumps(ev_np)} | c3={json.dumps(ev_c3)} | blind_a1={json.dumps(ev_a1)}", flush=True)
                snap_sd = _extract_lora_sd(model)
                snap_meta = {"fold": fk, "step": step, "sel_score": sc, "val_np250": ev_np, "val_c3": ev_c3, "blind_a1_152": ev_a1, "b0_np": b0_np, "b0_c3": b0_c3, "b0_a1": b0_a1}
                eval_snaps.append((sc, snap_sd, snap_meta))
                if sc > best_score:
                    best_score = sc
                    best_meta = snap_meta
                    torch.save({
                        "lora_state": snap_sd,
                        "backbone": name,
                        "config": {"r": args.r, "alpha": args.alpha, "start_layer": args.start_layer, "targets": ["qkv", "proj", "mlp.0", "mlp.2"]},
                        "meta": best_meta,
                    }, best_path)
                    print(f"    -> SAVED {best_path.name} (sel={best_score:.4f})", flush=True)

        if len(eval_snaps) >= 2:
            eval_snaps.sort(key=lambda x: -x[0])
            sd1, sd2 = eval_snaps[0][1], eval_snaps[1][1]
            swa_sd = {k: ((sd1[k].float() + sd2[k].float()) * 0.5).half() for k in sd1}
            _load_lora_sd(model, swa_sd)
            ev_np_s = evaluate_scheme1_val(model, adapters, val_packs["val_np250_dev"], pack_aid_map, dev, lora_on=True, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
            ev_c3_s = evaluate_scheme1_val(model, adapters, val_packs["val_c3_dev200"], pack_aid_map, dev, lora_on=True, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
            ev_a1_s = evaluate_scheme1_val(model, adapters, val_packs["a1_152_tf012"], pack_aid_map, dev, lora_on=True, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes)
            sc_s = 0.60 * ev_np_s["joint_mrr"] + 0.40 * ev_c3_s["joint_mrr"]
            print(f"  [V15-{name} F{fk} TOP2-SWA] sel={sc_s:.4f} (vs best={best_score:.4f}) | np250={json.dumps(ev_np_s)} | c3={json.dumps(ev_c3_s)} | blind_a1={json.dumps(ev_a1_s)}", flush=True)
            if sc_s >= best_score:
                best_score = sc_s
                best_meta = {"fold": fk, "step": "top2_swa", "sel_score": sc_s, "val_np250": ev_np_s, "val_c3": ev_c3_s, "blind_a1_152": ev_a1_s, "b0_np": b0_np, "b0_c3": b0_c3, "b0_a1": b0_a1}
                torch.save({
                    "lora_state": swa_sd,
                    "backbone": name,
                    "config": {"r": args.r, "alpha": args.alpha, "start_layer": args.start_layer, "targets": ["qkv", "proj", "mlp.0", "mlp.2"]},
                    "meta": best_meta,
                }, best_path)
                print(f"    -> OVERWROTE {best_path.name} with TOP2-SWA (sel={best_score:.4f})", flush=True)

        summary["folds"][str(fk)] = best_meta
        print(f"[V15-{name.upper()} FOLD {fk} DONE in {(time.perf_counter()-tf0)/60.0:.1f}m | sel={best_score:.4f}]", flush=True)

    (out_model_dir / f"v15_{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[V15-{name.upper()} ALL FOLDS DONE in {(time.perf_counter()-t_m0)/60.0:.1f}m]", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="long11,long10,npspec,t7")
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--steps-per-fold", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--k-slate", type=int, default=8)
    ap.add_argument("--b-mols", type=int, default=4)
    ap.add_argument("--start-layer", type=int, default=2)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--out-dir", type=pathlib.Path, default=BASE / "runs/v15_scheme1_hardiso_lora")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[V15-S1-HARDISO] device={dev} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) models={args.models} r={args.r} start={args.start_layer} steps={args.steps_per_fold}", flush=True)

    vocab = json.loads((BASE / "data/s12_pm9/vocabulary.json").read_text())
    pack_aid_map = build_pack_adduct_to_pm9(vocab)
    tp = BASE / "data/clean_train_pack_v5"
    idx_dir = BASE / "data/v14_index"

    mol_sb = np.load(tp / "mol_smiles_bytes.npy")
    mol_sp = np.load(tp / "mol_smiles_ptr.npy")
    mol_fb = np.load(tp / "mol_formula_bytes.npy")
    mol_fp = np.load(tp / "mol_formula_ptr.npy")
    mol_smis = [bytes(mol_sb[int(mol_sp[i]):int(mol_sp[i + 1])]).decode("utf-8", errors="ignore") for i in range(len(mol_sp) - 1)]
    mol_fms = [bytes(mol_fb[int(mol_fp[i]):int(mol_fp[i + 1])]).decode("utf-8", errors="ignore") for i in range(len(mol_fp) - 1)]

    with open(idx_dir / "pub_smiles_and_formula_map.pkl", "rb") as fh:
        d_pub = pickle.load(fh)
    with open(idx_dir / "train_formula_map.pkl", "rb") as fh:
        fm_to_tr = pickle.load(fh)
    with open(idx_dir / "val_benchmarks.pkl", "rb") as fh:
        val_packs = pickle.load(fh)
    hi = np.load(idx_dir / "hard_isomers_top8.npz")

    data = {
        "vocab": vocab,
        "pack_aid_map": pack_aid_map,
        "clean_mask": np.load(idx_dir / "clean_train_mask.npy"),
        "fold_arr": np.load(tp / "mol_fold_clean_v5.npy"),
        "sp_indptr": np.load(tp / "mol_spec_indptr.npy"),
        "pk_indptr": np.load(tp / "spec_peak_indptr.npy"),
        "sp_prec": np.load(tp / "spec_prec_mz.npy", mmap_mode="r"),
        "sp_mode": np.load(tp / "spec_mode.npy", mmap_mode="r"),
        "sp_add": np.load(tp / "spec_adduct_id.npy", mmap_mode="r"),
        "sp_inst": np.load(tp / "spec_inst_id.npy", mmap_mode="r"),
        "sp_ce": np.load(tp / "spec_ce_ev.npy", mmap_mode="r"),
        "pk_mz_q": np.load(tp / "peak_mz_q.npy", mmap_mode="r"),
        "pk_it_q": np.load(tp / "peak_it_q.npy", mmap_mode="r"),
        "mol_mass": np.load(tp / "mol_exact_mass.npy"),
        "mol_np": np.load(tp / "mol_np_flag.npy"),
        "mol_smis": mol_smis,
        "mol_fms": mol_fms,
        "mol_vk": np.load(tp / "mol_v13_key.npy"),
        "sp_env": np.load(tp / "spec_is_enveda.npy", mmap_mode="r"),
        "pub_smis": d_pub["pub_smis"],
        "pub_vk": np.load(idx_dir / "pub_v13_key.npy"),
        "fm_to_pub": d_pub["fm_to_pub"],
        "fm_to_tr": fm_to_tr,
        "hard_idx": hi["hard_idx"],
        "hard_is_pub": hi["hard_is_pub"],
        "n_hard": hi["n_hard"],
        "val_packs": val_packs,
    }

    for mname in [x.strip() for x in args.models.split(",") if x.strip()]:
        assert mname in MODEL_PATHS, f"Unknown model: {mname}"
        train_single_backbone(mname, MODEL_PATHS[mname], args, data, dev)


if __name__ == "__main__":
    main()
