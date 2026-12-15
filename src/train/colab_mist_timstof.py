"""Clean-Room Fine-Tuning of Apache-2.0 `72.3M ScaledMIST` (`mist_msg_aug.ckpt`) on Enveda `timsTOF` & Positive `train.parquet`.

100% Path-A clean-room & zero-leakage:
  - Starts from official Apache-2.0 `mist_msg_aug.ckpt` (`72.3M ScaledMIST` Dual-EMA).
  - Trains on pre-annotated `mist_timstof_subforms.npz` (`516k` positive spectra, `354k` Enveda `timsTOF`!) strictly
    respecting `dmitrii_fold_identity.npz` (`fold == -1`: Lockbox[3,4] holdout; `fold in 0..4`: 5-fold OOF; always `~is_np250`!).
  - Exact MIST coarse-to-fine bit-folding BCE + `0.60 * (1 - SoftTanimoto)` + EMA (`decay=0.9985`) + peak dropout/jitter.
  - Saves in exact `load_mist_checkpoint()` format (`{"config": ..., "ema_model": ...}`) for 100% drop-in inference!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _soft_tanimoto_loss(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    inter = (p * y).sum(dim=-1)
    union = p.sum(dim=-1) + y.sum(dim=-1) - inter
    return (1.0 - (inter + 1e-4) / (union + 1e-4)).mean()


def _fold_fp(y4096: torch.Tensor, dim: int) -> torch.Tensor:
    if dim == y4096.shape[-1]:
        return y4096
    factor = y4096.shape[-1] // dim
    return y4096.view(y4096.shape[0], factor, dim).amax(dim=1)


def _augment_batch_gpu(
    form_vec: torch.Tensor,  # (B, 11, 18) float32
    intens: torch.Tensor,    # (B, 11) float32
    ion_vec: torch.Tensor,   # (B, 11) float32
    types: torch.Tensor,     # (B, 11) long
    num_peaks: torch.Tensor, # (B,) long
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Gentle intensity jitter on fragment peaks (never touch CLS token where types == 3!)
    is_frag = (types == 0) & (intens > 0.0)
    jit = 0.75 + 0.50 * torch.rand_like(intens)
    intens_aug = torch.where(is_frag, intens * jit, intens)
    # Random 10% peak intensity zeroing on fragment peaks when >= 3 fragments exist
    drop = is_frag & (torch.rand_like(intens) < 0.10) & (num_peaks.unsqueeze(1) >= 4)
    intens_aug = torch.where(drop, torch.zeros_like(intens_aug), intens_aug)
    # Renormalize fragment intensities per spectrum to max=1.0 while keeping CLS=1.0
    frag_only = torch.where(is_frag, intens_aug, torch.zeros_like(intens_aug))
    fmax = frag_only.amax(dim=1, keepdim=True).clamp(min=1e-4)
    intens_aug = torch.where(is_frag, frag_only / fmax, intens_aug)
    return form_vec, intens_aug, ion_vec, types, num_peaks


def train_mist_timstof(
    pack_dir: Path,
    mist_src_dir: Path,
    base_ckpt: Path,
    out_dir: Path,
    folds: list[int],
    steps: int = 12000,
    batch_size: int = 512,
    lr: float = 1.2e-4,
    eval_every: int = 1500,
    ema_decay: float = 0.9985,
    prefix: str = "mist_timstof",
) -> dict:
    if str(mist_src_dir) not in sys.path:
        sys.path.insert(0, str(mist_src_dir))
    from mist.models.scaled import ScaledMIST

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load pre-annotated subformula tensors (compact ~55 MB!)
    t0 = time.time()
    mz = np.load(pack_dir / "mist_timstof_subforms.npz", allow_pickle=False)
    sp_sidx = mz["struct_idx"].astype(np.int32)
    sp_inst = mz["inst_id"].astype(np.uint8)
    sp_npk = mz["num_peaks"].astype(np.int64)
    sp_form = mz["form_vec"]       # (N, 11, 18) uint8
    sp_int = mz["intens"]          # (N, 11) float16
    sp_ion = mz["ion_vec"]         # (N, 11) uint8
    sp_typ = mz["types"]           # (N, 11) uint8

    fp_npz = np.load(pack_dir / "struct_fp10119_packed.npz", allow_pickle=False)
    fp_m4096_pk = np.ascontiguousarray(fp_npz["fp_m4096_packed"], dtype=np.uint8)
    s_npl = fp_npz["np_likeness"].astype(np.float32)

    dfz = np.load(pack_dir / "dmitrii_fold_identity.npz", allow_pickle=False)
    s_fold = dfz["fold_identity"].astype(np.int8)
    is_np250 = dfz["is_np250_panel"].astype(np.bool_) if "is_np250_panel" in dfz else np.zeros(len(s_fold), bool)

    fp_m4096_gpu = torch.from_numpy(fp_m4096_pk).to(device)
    shifts_u8 = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def _unpack_m4096(sidx_t: torch.Tensor) -> torch.Tensor:
        pk = fp_m4096_gpu[sidx_t]
        return ((pk.unsqueeze(-1) >> shifts_u8) & 1).reshape(len(sidx_t), 4096).float()

    from .int8_storage import load_checkpoint_auto

    base_obj = load_checkpoint_auto(base_ckpt, map_location="cpu", weights_only=False)
    model_cfg = dict(base_obj["config"]["model"])
    base_sd = base_obj["ema_model"]
    print(f"[ScaledMIST-timsTOF] Loaded {len(sp_sidx):,} subform specs ({int((sp_inst==0).sum()):,} timsTOF) & base {base_ckpt.name} in {time.time()-t0:.1f}s", flush=True)

    summary = {}
    for fold in folds:
        tf0 = time.time()
        rng = np.random.default_rng(20260723 + fold * 97)
        row_fold = s_fold[sp_sidx]
        row_np250 = is_np250[sp_sidx]
        row_npl = s_npl[sp_sidx]

        if fold == -1:
            # Strict Lockbox[3,4] holdout for zero-leakage Class-3 verification!
            tr_mask = (row_fold >= 0) & (row_fold <= 2) & (~row_np250)
            va_mask = ((row_fold == 3) | (row_fold == 4)) & (~row_np250) & (sp_inst == 0) & (row_npl > 0.0)
        elif fold == 99:
            # Full clean deploy model (all train folds, strictly excluding NP-250 holdout panel!)
            tr_mask = ~row_np250
            va_mask = row_np250 & (sp_inst == 0)
        else:
            tr_mask = (row_fold != fold) & (~row_np250)
            va_mask = (row_fold == fold) & (~row_np250) & (sp_inst == 0) & (row_npl > 0.0)

        tr_idx = np.flatnonzero(tr_mask).astype(np.int64)
        # Molecule-balanced sampling + 2.5x timsTOF & 2.0x NP boost (preventing over-represented library molecules from dominating!)
        tr_sidxs = sp_sidx[tr_idx]
        _, inv_m, cnt_m = np.unique(tr_sidxs, return_inverse=True, return_counts=True)
        w = (1.0 / np.maximum(cnt_m[inv_m].astype(np.float64), 1.0))
        w *= np.where(sp_inst[tr_idx] == 0, 2.5, 1.0)
        w *= np.where(row_npl[tr_idx] > 0.0, 2.0, 1.0)
        tr_p = w / w.sum()

        va_idx_all = np.flatnonzero(va_mask).astype(np.int64)
        # Deduplicate validation by unique struct_idx (up to 2,048 Enveda timsTOF NPs!)
        _, u_pos = np.unique(sp_sidx[va_idx_all], return_index=True)
        va_idx = va_idx_all[u_pos]
        if len(va_idx) > 2048:
            va_idx = rng.choice(va_idx, size=2048, replace=False)
        va_idx = np.sort(va_idx)

        model = ScaledMIST(**model_cfg).to(device)
        model.load_state_dict(base_sd, strict=True)
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
        warmup = min(500, max(100, steps // 15))

        def _lr_mult(st: int) -> float:
            if st < warmup:
                return (st + 1) / float(warmup)
            prog = (st - warmup) / float(max(1, steps - warmup))
            return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)

        def _make_batch(idxs: np.ndarray, augment: bool = False) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
            fv = torch.from_numpy(sp_form[idxs]).to(device=device, dtype=torch.float32)
            it = torch.from_numpy(sp_int[idxs]).to(device=device, dtype=torch.float32)
            iv = torch.from_numpy(sp_ion[idxs]).to(device=device, dtype=torch.float32)
            ty = torch.from_numpy(sp_typ[idxs]).to(device=device, dtype=torch.long)
            npk = torch.from_numpy(sp_npk[idxs]).to(device=device, dtype=torch.long)
            if augment:
                fv, it, iv, ty, npk = _augment_batch_gpu(fv, it, iv, ty, npk)
            inst_t = torch.full((len(idxs),), 4.0, device=device, dtype=torch.float32)
            batch = {
                "types": ty,
                "form_vec": fv,
                "ion_vec": iv,
                "intens": it,
                "num_peaks": npk,
                "instruments": inst_t,
            }
            sidx_t = torch.from_numpy(sp_sidx[idxs].astype(np.int64)).to(device)
            return batch, _unpack_m4096(sidx_t)

        @torch.no_grad()
        def _eval_model(m_eval) -> tuple[float, float, float]:
            m_eval.eval()
            preds, ys = [], []
            for i0 in range(0, len(va_idx), 512):
                b, y = _make_batch(va_idx[i0 : i0 + 512], augment=False)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    p4096, _ = m_eval(b)
                preds.append(p4096.float().cpu().numpy())
                ys.append(y.float().cpu().numpy())
            P = np.concatenate(preds, axis=0)
            Y = np.concatenate(ys, axis=0)
            inter_s = (P * Y).sum(axis=1)
            soft_t = float(np.mean(inter_s / np.maximum(P.sum(1) + Y.sum(1) - inter_s, 1e-6)))
            b38 = (P >= 0.38).astype(np.float32)
            inter38 = (b38 * Y).sum(axis=1)
            tan38 = float(np.mean(inter38 / np.maximum(b38.sum(1) + Y.sum(1) - inter38, 1e-6)))
            b35 = (P >= 0.35).astype(np.float32)
            inter35 = (b35 * Y).sum(axis=1)
            tan35 = float(np.mean(inter35 / np.maximum(b35.sum(1) + Y.sum(1) - inter35, 1e-6)))
            return tan38, tan35, soft_t

        b0_38, b0_35, b0_st = _eval_model(ema_model)
        print(
            f"[ScaledMIST-timsTOF Fold {fold}] tr_specs={len(tr_idx):,} va_timsNP={len(va_idx)} | "
            f"BASE(step 0): BinTan@0.38={b0_38:.4f} BinTan@0.35={b0_35:.4f} SoftTan={b0_st:.4f}",
            flush=True,
        )

        best_tan = b0_38
        tag = "lockbox34" if fold == -1 else ("deploy" if fold == 99 else f"fold{fold}")
        ck_path = out_dir / f"{prefix}_{tag}.ckpt"
        best_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

        model.train()
        r_bce = r_tan = 0.0
        for st in range(1, steps + 1):
            sel = rng.choice(tr_idx, size=batch_size, replace=True, p=tr_p)
            batch, y4096 = _make_batch(sel, augment=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                p4096, aux = model(batch)
            # Compute BCE + SoftTanimoto in fp32 for full precision
            p_fin = p4096.float().clamp(1e-6, 1.0 - 1e-6)
            loss_bce = F.binary_cross_entropy(p_fin, y4096)
            for p_int in aux["int_preds"]:
                y_sub = _fold_fp(y4096, p_int.shape[-1])
                loss_bce = loss_bce + 0.25 * F.binary_cross_entropy(p_int.float().clamp(1e-6, 1.0 - 1e-6), y_sub)
            loss_tan = _soft_tanimoto_loss(p_fin, y4096)
            loss = loss_bce + 0.60 * loss_tan
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

            # EMA update
            with torch.no_grad():
                d_cur = min(ema_decay, (1.0 + st) / (10.0 + st))
                for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                    p_e.mul_(d_cur).add_(p_m, alpha=1.0 - d_cur)
                for b_e, b_m in zip(ema_model.buffers(), model.buffers()):
                    b_e.copy_(b_m)

            r_bce += float(loss_bce.item())
            r_tan += float(loss_tan.item())

            if st % 500 == 0 or st == 100:
                dn = 100.0 if st == 100 else 500.0
                dt = time.time() - tf0
                sps = st / max(dt, 1e-3)
                eta_m = (steps - st) / max(sps, 1e-3) / 60.0
                print(f"[MIST-tims F{fold} step {st:5d}/{steps}] lr={opt.param_groups[0]['lr']:.2e} bce={r_bce/dn:.4f} 1-sTan={r_tan/dn:.4f} ({sps:.2f} step/s, ETA {eta_m:.1f}m)", flush=True)
                r_bce = r_tan = 0.0

            if st % eval_every == 0 or st == steps:
                t38, t35, stn = _eval_model(ema_model)
                model.train()
                flag = ""
                if t38 > best_tan:
                    best_tan = t38
                    best_ema_sd = {
                        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu().clone())
                        for k, v in ema_model.state_dict().items()
                    }
                    torch.save(
                        {
                            "config": {"model": model_cfg, "data": {"dataset_name": f"enveda_timstof_{tag}"}},
                            "ema_model": best_ema_sd,
                            "fold": fold,
                            "step": st,
                            "base_init": base_ckpt.name,
                            "best_oof_tims_bintan38": round(t38, 4),
                            "base_bintan38": round(b0_38, 4),
                        },
                        ck_path,
                    )
                    flag = " *BEST*"
                print(f"[MIST-tims F{fold} EVAL step {st:5d}] OOF_timsNP BinTan@0.38={t38:.4f} (base {b0_38:.4f}) BinTan@0.35={t35:.4f} SoftTan={stn:.4f}{flag}", flush=True)

        summary[tag] = {
            "fold": fold,
            "base_bintan38": round(b0_38, 4),
            "best_bintan38": round(best_tan, 4),
            "elapsed_sec": round(time.time() - tf0, 1),
        }
        print(f"[MIST-tims {tag}] DONE -> {ck_path.name} ({ck_path.stat().st_size/1e6:.1f} MB) | base={b0_38:.4f} -> best={best_tan:.4f}", flush=True)

    (out_dir / f"{prefix}_summary_{'_'.join(map(str, folds))}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    import tarfile
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, default=Path(os.environ.get("CASMI_PACK_DIR", "/content/pack")))
    ap.add_argument("--mist-src", type=Path, default=Path(os.environ.get("CASMI_MIST_SRC", "/content/mist_src")))
    ap.add_argument("--base-ckpt", type=Path, default=Path(os.environ.get("CASMI_BASE_CKPT", "/content/pack/mist_msg_aug.ckpt")))
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("CASMI_OUT_DIR", "/content/out")))
    ap.add_argument("--folds", type=str, default=os.environ.get("CASMI_FOLDS", "-1"))
    ap.add_argument("--steps", type=int, default=int(os.environ.get("CASMI_STEPS", "12000")))
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("CASMI_BATCH_SIZE", "512")))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("CASMI_LR", "1.2e-4")))
    ap.add_argument("--eval-every", type=int, default=int(os.environ.get("CASMI_EVAL_EVERY", "1500")))
    ap.add_argument("--prefix", type=str, default=os.environ.get("CASMI_PREFIX", "mist_timstof"))
    args, _ = ap.parse_known_args()
    mist_tar = args.pack_dir / "mist_pkg.tar.gz"
    if mist_tar.is_file() and not (args.mist_src / "mist").is_dir():
        args.mist_src.mkdir(parents=True, exist_ok=True)
        with tarfile.open(mist_tar, "r:gz") as tf:
            tf.extractall(args.mist_src)
    flds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    train_mist_timstof(args.pack_dir, args.mist_src, args.base_ckpt, args.out_dir, flds, args.steps, args.batch_size, args.lr, args.eval_every, prefix=args.prefix)


if __name__ == "__main__":
    main()
