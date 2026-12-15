#!/usr/bin/env python
"""Dual-Head `ICEBERG` + `ICE-T` (+ Optional `ICE-T v2` <=95-Atom All-12-Adduct) Subprocess Runner.

Reuses `ahmedberatozer/casmi26-iceberg/ice_runner.py` directly, running `gen.pt` fragment-tree generation
ONCE per `(canon_root_smi, adduct, instrument, ce)` and scoring official MIT `inten.pt`, Bruker `timsTOF`
NP-adapted `inten_icet.pt` (v1), and optional expanded-coverage `inten_icet_v2_pos.pt` (v2) on the exact
same fragment graphs (~1.08x single-head runtime!).

Lossless speedups & v27 upgrades (0.000000 score drift vs legacy path):
  - Single-pass `canon_cache` storing `(canon_smi, n_heavy)` eliminating duplicate RDKit + InChI round-trips
    between `smiles_ok` and `_canon_ice_smi`, plus canonical prediction cache (`pcache_*`) deduplicating stereoisomers.
  - Native 7-Pos (`[M+H]+, [M+Na]+, [M+K]+, [M+NH4]+, [M+H-H2O]+, [M+H-2H2O]+, [M]+`) + 5-Neg
    (`[M-H]-, [M+CHO2]-, [M+Cl]-, [M-H2O-H]-, [M-H-CO2]-`) routing up to `--max-atoms 95` (`<=1,250 Da`).
  - `--keep-legacy-s5-v1` (with `--legacy-max-atoms 100`) keeps `'orig'`/`'icet'`/`'icet_neg'` 100% bit-exact
    to legacy Stage-5 coverage while emitting full `<=95`-atom all-12-adduct `'icet_v2'`/`'icet_v1v2'`/
    `'icet_v2_neg'`/`'icet_v1v2_neg'` in the exact same GPU pass (and skips unused `inten_orig` on non-legacy adducts!).
  - Persistent `--daemon` JSON-lines mode keeping all heads + caches warm across TTES generations.

Outputs JSON:
  `{"orig", "icet", "icet_v2", "icet_v1v2", "icet_neg", "icet_v2_neg", "icet_v1v2_neg"}`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def _configure_isolated_ms_pred_cache(cache_dir: str | None = None) -> str:
    """Isolate `tempfile.gettempdir()` & `ms_pred` tautomer cache per-process (`--cache-dir`/`TMPDIR` + PID).

    Prevents concurrent `T4x2` `use_5050` subprocesses from racing on non-atomic writes to
    `/tmp/ice_ms_pred_cache/ms-pred/tautomer_transform_rdkit*.txt` inside `chem_utils._get_tautomer_enumerator()`.
    """
    import tempfile

    base = (
        str(cache_dir).strip()
        if cache_dir and str(cache_dir).strip()
        else (os.environ.get("TMPDIR") or os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir())
    )
    iso_root = os.path.join(os.path.abspath(base), f"ms_pred_pid_{os.getpid()}")
    os.makedirs(iso_root, exist_ok=True)
    os.environ["TMPDIR"] = iso_root
    os.environ["TEMP"] = iso_root
    os.environ["TMP"] = iso_root
    tempfile.tempdir = iso_root
    return iso_root


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_int8_helpers():
    try:
        from casmi_v2.int8_storage import dequantize_checkpoint_in_place, patch_torch_load_int8_auto
        return dequantize_checkpoint_in_place, patch_torch_load_int8_auto
    except Exception:
        sib = Path(__file__).resolve().parent / "int8_storage.py"
        if sib.is_file():
            mod = _load_mod("_casmi_int8_storage", sib)
            return mod.dequantize_checkpoint_in_place, mod.patch_torch_load_int8_auto
    import contextlib
    return (lambda ck: ck), contextlib.nullcontext


def _blend_score_dicts(
    d1: dict[str, float | None],
    d2: dict[str, float | None],
    w2: float,
) -> dict[str, float | None]:
    out_b: dict[str, float | None] = {}
    w1 = 1.0 - float(w2)
    for c, v1 in d1.items():
        v2 = d2.get(c)
        if v1 is not None and v2 is not None and np.isfinite(v1) and np.isfinite(v2):
            out_b[c] = float(w1 * v1 + w2 * v2)
        elif v1 is not None and np.isfinite(v1):
            out_b[c] = float(v1)
        elif v2 is not None and np.isfinite(v2):
            out_b[c] = float(v2)
        else:
            out_b[c] = None
    return out_b


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pkg", type=str)
    ap.add_argument("inp", type=str)
    ap.add_argument("out", type=str)
    ap.add_argument("--icet-ckpt", type=str, required=True)
    ap.add_argument("--icet-ckpt2", type=str, default=None, help="Optional secondary Pos ICE-T v2 ckpt.")
    ap.add_argument("--icet-blend-w2", type=float, default=0.0, help="Blend weight on --icet-ckpt2 in [0, 1].")
    ap.add_argument("--icet-neg-ckpt", type=str, default=None)
    ap.add_argument("--icet-neg-ckpt2", type=str, default=None, help="Optional secondary Neg ICE-T v2 ckpt.")
    ap.add_argument("--icet-neg-ckpt3", type=str, default=None, help="Optional tertiary Neg ICE-T v2 broad ckpt.")
    ap.add_argument("--icet-neg-blend-w2", type=float, default=0.0, help="Blend weight on v2 Neg vs v1 Neg in 'icet_neg' [0, 1].")
    ap.add_argument("--icet-neg-v2-subw", type=float, default=0.50, help="Blend weight on ckpt3 inside v2_neg = (1-subw)*ckpt2 + subw*ckpt3.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=float, default=3600.0)
    ap.add_argument("--site", default="none")
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--chunk-jobs", type=int, default=12000)
    ap.add_argument(
        "--max-atoms",
        type=int,
        default=int(os.environ.get("CASMI_MAX_ATOMS", "95")),
        help="Heavy-atom cap for v2 outputs (<=100; default 95 covering <=1,250 Da).",
    )
    ap.add_argument(
        "--pos-adducts",
        choices=["all7", "legacy"],
        default=str(os.environ.get("CASMI_ICE_POS_ADDUCTS", "all7")),
        help="Positive adduct routing: 'all7' (all 7 native ICEBERG Pos adducts) or 'legacy' (ice_runner.COV).",
    )
    ap.add_argument(
        "--keep-legacy-s5-v1",
        action="store_true",
        help="Keep 'orig'/'icet'/'icet_neg' on legacy v1 spectra (<=legacy_max_atoms, ZERO Stage-5 shift!) while emitting full <=max_atoms all-12-adduct v2 keys.",
    )
    ap.add_argument(
        "--legacy-max-atoms",
        type=int,
        default=100,
        help="Heavy-atom cap for legacy v1 Stage-5 outputs when --keep-legacy-s5-v1 is set (default 100 matching ice_runner.py).",
    )
    ap.add_argument("--cache-dir", type=str, default=None, help="Optional isolated cache directory for ms_pred tautomer files (defaults to TMPDIR + per-PID dir).")
    ap.add_argument("--any-rdkit", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--daemon", action="store_true", help="Keep models & caches alive across JSONL stdin requests.")
    a = ap.parse_args(argv)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _iso_cache_root = _configure_isolated_ms_pred_cache(a.cache_dir)
    pkg_dir = Path(a.pkg).resolve()
    ir = _load_mod("ice_runner_dual", pkg_dir / "ice_runner.py")
    log = ir.Log(bool(a.quiet or a.daemon))

    has_icet2 = bool(a.icet_ckpt2 and Path(a.icet_ckpt2).is_file())
    w2_pos = float(max(0.0, min(1.0, a.icet_blend_w2)))
    has_neg_pass = bool(a.icet_neg_ckpt and Path(a.icet_neg_ckpt).is_file())
    has_neg2 = bool(has_neg_pass and a.icet_neg_ckpt2 and Path(a.icet_neg_ckpt2).is_file())
    has_neg3 = bool(has_neg2 and a.icet_neg_ckpt3 and Path(a.icet_neg_ckpt3).is_file())
    w2_neg = float(max(0.0, min(1.0, a.icet_neg_blend_w2)))
    subw_neg = float(max(0.0, min(1.0, a.icet_neg_v2_subw)))
    max_atoms = int(max(1, min(100, a.max_atoms)))
    keep_legacy_v1 = bool(a.keep_legacy_s5_v1)
    legacy_max_atoms = int(max(1, min(100, a.legacy_max_atoms)))

    if not a.daemon:
        # Write placeholder JSON early in one-shot mode so any timeout still leaves valid output
        mols_init = json.loads(Path(a.inp).read_text(encoding="utf-8"))
        empty_map = lambda: {str(m["mid"]): {c: None for c in (m.get("cands") or [])} for m in mols_init}
        ir.write_json(
            a.out,
            {
                "orig": empty_map(),
                "icet": empty_map(),
                "icet_v2": empty_map(),
                "icet_v1v2": empty_map(),
                "icet_neg": empty_map(),
                "icet_v2_neg": empty_map(),
                "icet_v1v2_neg": empty_map(),
            },
        )

    ir.setup_env(a, log)
    import torch
    from rdkit import Chem
    import ms_pred.common as common
    from ms_pred import nn_utils
    from ms_pred.iceberg import inten_model as _im
    from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

    _dequant_ckpt, _int8_load_ctx = _get_int8_helpers()
    max_broken = FRAGMENT_ENGINE_PARAMS["max_broken_bonds"]
    dev = a.device if (a.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    with _int8_load_ctx():
        jm = ir.load_model(str(pkg_dir), dev, log)
    gen_m = jm.gen_model_obj.eval()
    inten_orig = jm.inten_model_obj.eval()

    def _load_inten(ckpt_path: str):
        ck = _dequant_ckpt(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        m = _im.IntenGNN(**ck["hyper_parameters"])
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(dev).eval()

    inten_icet = _load_inten(a.icet_ckpt)
    inten_icet2 = _load_inten(a.icet_ckpt2) if has_icet2 else None

    inten_neg = None
    inten_neg2 = None
    inten_neg3 = None
    neg_init_dev = "cpu" if (dev != "cpu" and a.daemon) else dev

    def _load_inten_on(ckpt_path: str, target_dev: str):
        ck = _dequant_ckpt(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        m = _im.IntenGNN(**ck["hyper_parameters"])
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(target_dev).eval()

    def _move_models_to(models_seq, target_dev: str) -> bool:
        if dev == "cpu":
            return False
        moved = False
        t_dev = torch.device(target_dev)
        for m_obj in models_seq:
            if m_obj is None:
                continue
            try:
                p0 = next(m_obj.parameters())
                if p0.device != t_dev:
                    m_obj.to(t_dev)
                    moved = True
            except StopIteration:
                pass
        return moved

    if has_neg_pass and a.daemon:
        # Keep Neg heads resident in CPU RAM while Pos runs on GPU so T4 15 GB VRAM never holds Pos+Neg together!
        inten_neg = _load_inten_on(a.icet_neg_ckpt, neg_init_dev)
        if has_neg2:
            inten_neg2 = _load_inten_on(a.icet_neg_ckpt2, neg_init_dev)
        if has_neg3:
            inten_neg3 = _load_inten_on(a.icet_neg_ckpt3, neg_init_dev)

    v2_tag = f"+{Path(a.icet_ckpt2).name}@{w2_pos:.2f}" if has_icet2 and a.icet_ckpt2 else ""
    log(
        f"Dual-Head ICEBERG + ICE-T ({Path(a.icet_ckpt).name}{v2_tag}, max_atoms={max_atoms}, "
        f"pos_adducts={a.pos_adducts}, daemon={a.daemon}) loaded on {dev}"
    )

    # Native ICEBERG Pos (all 7 native adducts) & Neg (all 5 native adducts) maps — dynamically verified against ms_pred!
    _RAW_POS_ALL7 = {
        "[M+H]+": "[M+H]+",
        "[M+H]1+": "[M+H]+",
        "[M+Na]+": "[M+Na]+",
        "[M+Na]1+": "[M+Na]+",
        "[M+K]+": "[M+K]+",
        "[M+K]1+": "[M+K]+",
        "[M+NH4]+": "[M+NH4]+",
        "[M+NH4]1+": "[M+NH4]+",
        "[M+H3N+H]+": "[M+NH4]+",
        "[M+NH3+H]+": "[M+NH4]+",
        "[M+H-H2O]+": "[M+H-H2O]+",
        "[M-H2O+H]+": "[M+H-H2O]+",
        "[M+H-H2O]1+": "[M+H-H2O]+",
        "[M+H-2H2O]+": "[M+H-2H2O]+",
        "[M-2H2O+H]+": "[M+H-2H2O]+",
        "[M-H4O2+H]+": "[M+H-2H2O]+",
        "[M]+": "[M]+",
        "[M]1+": "[M]+",
    }
    _POS_AD_MAP = {
        k: v for k, v in _RAW_POS_ALL7.items() if v in common.ion2onehot_pos and v in common.ion2mass
    }
    _RAW_NEG_ALL5 = {
        "[M-H]-": "[M-H]-",
        "[M-H]1-": "[M-H]-",
        "[M+FA-H]-": "[M+CHO2]-",
        "[M+CH2O2-H]-": "[M+CHO2]-",
        "[M+CHO2]-": "[M+CHO2]-",
        "[M+HCOO]-": "[M+CHO2]-",
        "[M+Cl]-": "[M+Cl]-",
        "[M+Cl]1-": "[M+Cl]-",
        "[M-H2O-H]-": "[M-H2O-H]-",
        "[M-H-H2O]-": "[M-H2O-H]-",
        "[M-H-CO2]-": "[M-H-CO2]-",
        "[M-CO2-H]-": "[M-H-CO2]-",
    }
    _NEG_AD_MAP = {
        k: v for k, v in _RAW_NEG_ALL5.items() if v in common.ion2onehot_pos and v in common.ion2mass
    }
    _NEG_V1_ADDUCTS = {
        "[M-H]-", "[M-H]1-",
        "[M+FA-H]-", "[M+CH2O2-H]-", "[M+CHO2]-", "[M+HCOO]-",
        "[M+Cl]-", "[M+Cl]1-",
        "[M-H2O-H]-", "[M-H-H2O]-",
    }
    valid_els = set(common.VALID_ELEMENTS)

    # Persistent global caches across chunks & daemon requests!
    # `canon_cache[smi] = (canon_smi | None, n_heavy)` -> eliminates duplicate InChI round-trips!
    canon_cache: dict[str, tuple[str | None, int]] = {}
    cache_orig: dict = {}
    cache_icet: dict = {}
    cache_icet2: dict = {}
    pcache_orig: dict = {}
    pcache_icet: dict = {}
    pcache_icet2: dict = {}
    cache_neg: dict = {}
    cache_neg2: dict = {}
    cache_neg3: dict = {}
    pcache_neg: dict = {}
    pcache_neg2: dict = {}
    pcache_neg3: dict = {}
    bs_cur = int(a.bs)
    err_stats = {"canon_errs": 0, "first_canon_err": "", "pos_errs": 0, "neg_errs": 0}

    def _canon_and_atoms(s: str) -> tuple[str | None, int]:
        hit = canon_cache.get(s)
        if hit is not None:
            return hit
        try:
            m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
            if m is None or m.GetNumAtoms() == 0:
                canon_cache[s] = (None, 0)
                return None, 0
            if any(at.GetSymbol() not in valid_els for at in m.GetAtoms()):
                canon_cache[s] = (None, 0)
                return None, 0
            rs = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(s)))
            m2 = Chem.MolFromSmiles(rs) if rs else None
            if not rs or m2 is None:
                canon_cache[s] = (None, 0)
                return None, 0
            na = int(m2.GetNumHeavyAtoms())
            canon_cache[s] = (rs, na)
            return rs, na
        except Exception as exc_c:
            err_stats["canon_errs"] += 1
            if not err_stats["first_canon_err"]:
                err_stats["first_canon_err"] = f"{str(s)[:48]}: {exc_c!r}"
            if err_stats["canon_errs"] <= 3:
                msg = f"WARNING _canon_and_atoms error #{err_stats['canon_errs']} (smi={str(s)[:48]}): {exc_c!r}"
                log(msg)
                print(msg, file=sys.stderr, flush=True)
            canon_cache[s] = (None, 0)
            return None, 0

    def _smiles_ok_capped(s: str, cap: int | None = None) -> bool:
        rs, na = _canon_and_atoms(s)
        if rs is None:
            return False
        if cap is None:
            return na <= max_atoms
        return na <= int(cap)

    def _pos_plan(mol_d: dict, scope_filter: str = "all") -> list[tuple]:
        if a.pos_adducts == "legacy" and scope_filter == "all":
            return ir.molecule_plan(mol_d)
        pl_p = []
        for sp in mol_d.get("spectra") or []:
            sc_sp = str(sp.get("scope", "both") or "both")
            if scope_filter == "v1" and sc_sp not in ("both", "v1"):
                continue
            if scope_filter == "v2" and sc_sp not in ("both", "v2"):
                continue
            md = sp.get("mode")
            is_pos = (md == 1) or (isinstance(md, str) and md.lower() in ("positive", "pos", "+", "1"))
            if not is_pos:
                continue
            ad_raw = str(sp.get("adduct") or "").strip()
            if scope_filter == "v1" or a.pos_adducts == "legacy":
                if ad_raw not in ir.COV:
                    continue
                ad_p = ad_raw
            else:
                ad_p = _POS_AD_MAP.get(ad_raw)
                if not ad_p:
                    continue
            qm, qp = ir.prep_spectrum(sp)
            pl_p.append((qm, qp, ad_p, ir.instr_token(sp), ir.ce_bucket(ir.spectrum_ce(sp))))
        return pl_p

    def _neg_plan(mol_d: dict, scope_filter: str = "all") -> list[tuple]:
        pl_n = []
        for sp in mol_d.get("spectra") or []:
            sc_sp = str(sp.get("scope", "both") or "both")
            if scope_filter == "v1" and sc_sp not in ("both", "v1"):
                continue
            if scope_filter == "v2" and sc_sp not in ("both", "v2"):
                continue
            md = sp.get("mode")
            is_neg = (md == -1) or (md == 0) or (isinstance(md, str) and md.lower() in ("negative", "neg", "-", "-1", "0"))
            if not is_neg:
                continue
            ad_raw = str(sp.get("adduct") or "").strip()
            if scope_filter == "v1" and ad_raw not in _NEG_V1_ADDUCTS:
                continue
            ad_n = _NEG_AD_MAP.get(ad_raw)
            if not ad_n:
                continue
            qm, qp = ir.prep_spectrum(sp)
            pl_n.append((qm, qp, ad_n, ir.instr_token(sp), ir.ce_bucket(ir.spectrum_ce(sp))))
        return pl_n

    # Precompute constant H-shift vector once on device
    h_shift_vec = (
        (torch.arange(max_broken * 2 + 1, device=dev)[None, None, :] - max_broken)
        * common.CHEM_MASSES[common.element_to_ind["H"]].item()
    )

    @torch.inference_mode()
    def _run_dual(root_smis: list[str], ad: str, ins: str, ce: float, run_orig: bool = True):
        # `root_smis` are ALREADY pre-canonicalized via `_canon_and_atoms` (zero duplicate InChI round-trips!)
        n = len(root_smis)
        ces = [float(ce)] * n
        precs = [0.0] * n
        ads = [ad] * n
        insts = [ins] * n if jm.embed_instrument else None

        frag_preds, root_reprs = gen_m.predict_mol(
            root_smi=root_smis,
            collision_eng=ces,
            precursor_mz=precs,
            instrument=insts,
            adduct=ads,
            threshold=0.0,
            device=dev,
            max_nodes=100,
            canonical_root_smi=True,
        )
        num_frags = frag_preds["nfrags"]
        max_nfrags = torch.max(num_frags)
        ind_maps = torch.arange(n, device=dev).repeat_interleave(num_frags)
        rep_roots, _, _ = nn_utils.slice_batched_graph(root_reprs, ind_maps)
        frag_mask = nn_utils.pack_padded_tensor(frag_preds["frags"], num_frags)
        frag_graphs = nn_utils.batched_mask_subgraph(
            rep_roots,
            nn_utils.pack_padded_tensor(frag_mask, frag_preds["natoms"].repeat_interleave(num_frags)),
            frag_mask.sum(dim=-1),
        )
        broken_bonds = frag_preds["brokens"]
        nhs = frag_preds["frag_form_vecs"][:, :, common.element_to_ind["H"]]
        max_add_hs = broken_bonds[:, :max_nfrags]
        max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]
        add_pair = (common.ion2mass[ad], -common.ELECTRON_MASS) if common.is_positive_adduct(ad[-1]) else (common.ion2mass[ad], common.ELECTRON_MASS)
        mass_offset = torch.tensor([add_pair], device=dev)[:, :, None] + h_shift_vec  # (1, 2, 2*max_broken+1)
        masses = frag_preds["masses_no_adduct"][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]
        adducts_t = torch.full((n,), common.ion2onehot_pos[ad], device=dev, dtype=torch.float32)
        ces_t = torch.full((n,), float(ce), device=dev, dtype=torch.float32)
        precs_t = torch.zeros((n,), device=dev, dtype=torch.float32)
        insts_t = (
            torch.full((n,), common.instrument2onehot_pos[ins], device=dev, dtype=torch.float32)
            if jm.embed_instrument
            else None
        )
        root_forms = frag_preds["root_form_vec"]
        frag_forms = frag_preds["frag_form_vecs"][:, :max_nfrags]

        kw = dict(
            graphs=frag_graphs,
            root_reprs=root_reprs,
            ind_maps=ind_maps,
            num_frags=num_frags,
            max_breaks=broken_bonds,
            max_add_hs=max_add_hs,
            max_remove_hs=max_remove_hs,
            masses=masses,
            root_forms=root_forms,
            frag_forms=frag_forms,
            adducts=adducts_t,
            collision_engs=ces_t,
            instruments=insts_t,
            precursor_mzs=precs_t,
        )
        p_orig = inten_orig.predict(**kw) if (run_orig and inten_orig is not None) else None
        p_icet = inten_icet.predict(**kw)
        p_icet2 = inten_icet2.predict(**kw) if inten_icet2 is not None else None

        inc_unshifted = bool(inten_orig.include_unshifted_mz if inten_orig is not None else inten_icet.include_unshifted_mz)
        masses_out = masses if inc_unshifted else masses[:, :, :1, :].contiguous()
        masses_cpu = masses_out.float().cpu().numpy()
        nf_cpu = num_frags.cpu().numpy()
        so_list = (
            ([t.float().cpu().numpy() for t in p_orig["spec"]] if isinstance(p_orig["spec"], list) else p_orig["spec"].float().cpu().numpy())
            if p_orig is not None
            else None
        )
        st_list = [t.float().cpu().numpy() for t in p_icet["spec"]] if isinstance(p_icet["spec"], list) else p_icet["spec"].float().cpu().numpy()
        st2_list = (
            ([t.float().cpu().numpy() for t in p_icet2["spec"]] if isinstance(p_icet2["spec"], list) else p_icet2["spec"].float().cpu().numpy())
            if p_icet2 is not None
            else None
        )
        out_o, out_t, out_t2 = [], [], []
        for i in range(n):
            nf = int(nf_cpu[i])
            m_flat = masses_cpu[i, :nf].reshape(-1)
            out_o.append(ir.post(np.column_stack((m_flat, np.asarray(so_list[i]).reshape(-1)))) if so_list is not None else None)
            out_t.append(ir.post(np.column_stack((m_flat, np.asarray(st_list[i]).reshape(-1)))))
            out_t2.append(ir.post(np.column_stack((m_flat, np.asarray(st2_list[i]).reshape(-1)))) if st2_list is not None else None)
        return out_o, out_t, out_t2

    def _safe_dual(smis: list[str], cond, run_orig: bool = True):
        nonlocal bs_cur
        try:
            return _run_dual(smis, *cond, run_orig=run_orig)
        except Exception as e:
            err_stats["pos_errs"] += 1
            if err_stats["pos_errs"] <= 3:
                msg = f"WARNING icet _run_dual error #{err_stats['pos_errs']} (n={len(smis)}, ad={cond[0]}): {e!r}"
                log(msg)
                print(msg, file=sys.stderr, flush=True)
            if dev != "cpu":
                torch.cuda.empty_cache()
            if "out of memory" in str(e).lower() and len(smis) > 4:
                bs_cur = max(4, min(bs_cur, len(smis) // 2))
        if len(smis) == 1:
            return [None], [None], [None]
        oo, ot, ot2 = [], [], []
        cs = max(1, len(smis) // 4)
        for c0 in range(0, len(smis), cs):
            a_o, a_t, a_t2 = _safe_dual(smis[c0 : c0 + cs], cond, run_orig=run_orig)
            oo.extend(a_o)
            ot.extend(a_t)
            ot2.extend(a_t2)
        return oo, ot, ot2

    @torch.inference_mode()
    def _run_neg(root_smis: list[str], ad: str, ins: str, ce: float):
        n = len(root_smis)
        ces = [float(ce)] * n
        precs = [0.0] * n
        ads = [ad] * n
        insts = [ins] * n if jm.embed_instrument else None
        frag_preds, root_reprs = gen_m.predict_mol(
            root_smi=root_smis,
            collision_eng=ces,
            precursor_mz=precs,
            instrument=insts,
            adduct=ads,
            threshold=0.0,
            device=dev,
            max_nodes=100,
            canonical_root_smi=True,
        )
        num_frags = frag_preds["nfrags"]
        max_nfrags = torch.max(num_frags)
        ind_maps = torch.arange(n, device=dev).repeat_interleave(num_frags)
        rep_roots, _, _ = nn_utils.slice_batched_graph(root_reprs, ind_maps)
        frag_mask = nn_utils.pack_padded_tensor(frag_preds["frags"], num_frags)
        frag_graphs = nn_utils.batched_mask_subgraph(
            rep_roots,
            nn_utils.pack_padded_tensor(frag_mask, frag_preds["natoms"].repeat_interleave(num_frags)),
            frag_mask.sum(dim=-1),
        )
        broken_bonds = frag_preds["brokens"]
        nhs = frag_preds["frag_form_vecs"][:, :, common.element_to_ind["H"]]
        max_add_hs = broken_bonds[:, :max_nfrags]
        max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]
        mass_offset = torch.tensor([(common.ion2mass[ad], common.ELECTRON_MASS)], device=dev)[:, :, None] + h_shift_vec
        masses = frag_preds["masses_no_adduct"][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]
        adducts_t = torch.full((n,), common.ion2onehot_pos[ad], device=dev, dtype=torch.float32)
        ces_t = torch.full((n,), float(ce), device=dev, dtype=torch.float32)
        precs_t = torch.zeros((n,), device=dev, dtype=torch.float32)
        insts_t = (
            torch.full((n,), common.instrument2onehot_pos[ins], device=dev, dtype=torch.float32)
            if jm.embed_instrument
            else None
        )
        root_forms = frag_preds["root_form_vec"]
        frag_forms = frag_preds["frag_form_vecs"][:, :max_nfrags]
        kw = dict(
            graphs=frag_graphs,
            root_reprs=root_reprs,
            ind_maps=ind_maps,
            num_frags=num_frags,
            max_breaks=broken_bonds,
            max_add_hs=max_add_hs,
            max_remove_hs=max_remove_hs,
            masses=masses,
            root_forms=root_forms,
            frag_forms=frag_forms,
            adducts=adducts_t,
            collision_engs=ces_t,
            instruments=insts_t,
            precursor_mzs=precs_t,
        )
        p_neg = inten_neg.predict(**kw)
        p_neg2 = inten_neg2.predict(**kw) if inten_neg2 is not None else None
        p_neg3 = inten_neg3.predict(**kw) if inten_neg3 is not None else None

        masses_out = masses if inten_neg.include_unshifted_mz else masses[:, :, :1, :].contiguous()
        masses_cpu = masses_out.float().cpu().numpy()
        nf_cpu = num_frags.cpu().numpy()
        sn_list = [t.float().cpu().numpy() for t in p_neg["spec"]] if isinstance(p_neg["spec"], list) else p_neg["spec"].float().cpu().numpy()
        sn2_list = (
            ([t.float().cpu().numpy() for t in p_neg2["spec"]] if isinstance(p_neg2["spec"], list) else p_neg2["spec"].float().cpu().numpy())
            if p_neg2 is not None
            else None
        )
        sn3_list = (
            ([t.float().cpu().numpy() for t in p_neg3["spec"]] if isinstance(p_neg3["spec"], list) else p_neg3["spec"].float().cpu().numpy())
            if p_neg3 is not None
            else None
        )
        out_n, out_n2, out_n3 = [], [], []
        for i in range(n):
            nf = int(nf_cpu[i])
            m_flat = masses_cpu[i, :nf].reshape(-1)
            out_n.append(ir.post(np.column_stack((m_flat, np.asarray(sn_list[i]).reshape(-1)))))
            out_n2.append(ir.post(np.column_stack((m_flat, np.asarray(sn2_list[i]).reshape(-1)))) if sn2_list is not None else None)
            out_n3.append(ir.post(np.column_stack((m_flat, np.asarray(sn3_list[i]).reshape(-1)))) if sn3_list is not None else None)
        return out_n, out_n2, out_n3

    def _safe_neg(smis: list[str], cond):
        nonlocal bs_cur
        try:
            return _run_neg(smis, *cond)
        except Exception as e:
            err_stats["neg_errs"] += 1
            if err_stats["neg_errs"] <= 3:
                msg = f"WARNING icet _run_neg error #{err_stats['neg_errs']} (n={len(smis)}, ad={cond[0]}): {e!r}"
                log(msg)
                print(msg, file=sys.stderr, flush=True)
            if dev != "cpu":
                torch.cuda.empty_cache()
            if "out of memory" in str(e).lower() and len(smis) > 4:
                bs_cur = max(4, min(bs_cur, len(smis) // 2))
        if len(smis) == 1:
            return [None], [None], [None]
        on, on2, on3 = [], [], []
        cs = max(1, len(smis) // 4)
        for c0 in range(0, len(smis), cs):
            xn, xn2, xn3 = _safe_neg(smis[c0 : c0 + cs], cond)
            on.extend(xn)
            on2.extend(xn2)
            on3.extend(xn3)
        return on, on2, on3

    def _process_request(inp_path: str, out_path: str, budget_sec: float, is_daemon_req: bool) -> int:
        nonlocal inten_orig, inten_icet, inten_icet2, inten_neg, inten_neg2, inten_neg3
        t_start = time.time()
        deadline = t_start + budget_sec if budget_sec > 0 else float("inf")
        pos_deadline = (t_start + budget_sec * (0.70 if has_neg_pass else 1.0)) if budget_sec > 0 else float("inf")
        if is_daemon_req and dev != "cpu":
            moved_n = _move_models_to((inten_neg, inten_neg2, inten_neg3), "cpu")
            if moved_n:
                torch.cuda.empty_cache()
            _move_models_to((inten_orig, inten_icet, inten_icet2), dev)

        mols = json.loads(Path(inp_path).read_text(encoding="utf-8"))
        empty_m = lambda: {str(m["mid"]): {c: None for c in (m.get("cands") or [])} for m in mols}
        res_orig = empty_m()
        res_icet = empty_m()
        res_icet_v2 = empty_m()
        res_icet_v1v2 = empty_m()
        res_icet_neg = empty_m()
        res_icet_v2_neg = empty_m()
        res_icet_v1v2_neg = empty_m()

        def _payload() -> dict:
            return {
                "orig": res_orig,
                "icet": res_icet,
                "icet_v2": res_icet_v2,
                "icet_v1v2": res_icet_v1v2,
                "icet_neg": res_icet_neg,
                "icet_v2_neg": res_icet_v2_neg,
                "icet_v1v2_neg": res_icet_v1v2_neg,
            }

        ir.write_json(out_path, _payload())

        def _predict_jobs(jobs: set) -> bool:
            todo = sorted(j for j in jobs if j not in cache_icet)
            conds: dict[tuple, dict[str, list[tuple]]] = {}
            for smi, ad, ins, ce in todo:
                rs, _ = _canon_and_atoms(smi)
                if rs is None:
                    cache_orig[(smi, ad, ins, ce)] = None
                    cache_icet[(smi, ad, ins, ce)] = None
                    if has_icet2:
                        cache_icet2[(smi, ad, ins, ce)] = None
                    continue
                pk = (rs, ad, ins, ce)
                if pk in pcache_icet:
                    cache_orig[(smi, ad, ins, ce)] = pcache_orig.get(pk)
                    cache_icet[(smi, ad, ins, ce)] = pcache_icet[pk]
                    if has_icet2:
                        cache_icet2[(smi, ad, ins, ce)] = pcache_icet2.get(pk)
                    continue
                conds.setdefault((ad, ins, ce), {}).setdefault(rs, []).append((smi, ad, ins, ce))

            for cond in sorted(conds):
                ad_c = cond[0]
                run_orig_c = (not keep_legacy_v1) or (ad_c in ir.COV)
                need_rs = conds[cond]
                rsmis = sorted(need_rs.keys(), key=lambda s: (len(s), s))
                i = 0
                while i < len(rsmis):
                    if time.time() > pos_deadline:
                        return False
                    L = len(rsmis[min(i + bs_cur, len(rsmis)) - 1])
                    bs = bs_cur if L <= 60 else (bs_cur // 2 if L <= 90 else (bs_cur // 4 if L <= 140 else max(2, bs_cur // 8)))
                    if L > 180:
                        bs = min(bs, 4)
                    sub = rsmis[i : i + max(1, bs)]
                    i += len(sub)
                    oo, ot, ot2 = _safe_dual(sub, cond, run_orig=run_orig_c)
                    for rs, xo, xt, xt2 in zip(sub, oo, ot, ot2):
                        vo = (xo[0].astype(np.float64), xo[1].astype(np.float64)) if (xo is not None and len(xo[0]) > 0) else None
                        vt = (xt[0].astype(np.float64), xt[1].astype(np.float64)) if (xt is not None and len(xt[0]) > 0) else None
                        pcache_orig[(rs,) + cond] = vo
                        pcache_icet[(rs,) + cond] = vt
                        if has_icet2:
                            vt2 = (xt2[0].astype(np.float64), xt2[1].astype(np.float64)) if (xt2 is not None and len(xt2[0]) > 0) else None
                            pcache_icet2[(rs,) + cond] = vt2
                        for orig_job in need_rs[rs]:
                            cache_orig[orig_job] = vo
                            cache_icet[orig_job] = vt
                            if has_icet2:
                                cache_icet2[orig_job] = vt2
            return True

        plans_v1, plans_v2, cands_v1, cands_v2 = {}, {}, {}, {}
        for m in mols:
            mid = str(m["mid"])
            raw_c = m.get("cands") or []
            if keep_legacy_v1:
                plans_v1[mid] = _pos_plan(m, "v1")
                cands_v1[mid] = [c for c in raw_c if _smiles_ok_capped(c, legacy_max_atoms)]
                plans_v2[mid] = _pos_plan(m, "v2") if has_icet2 else []
                cands_v2[mid] = [c for c in raw_c if _smiles_ok_capped(c)] if has_icet2 else []
            else:
                pl = _pos_plan(m, "all")
                co = [c for c in raw_c if _smiles_ok_capped(c)]
                plans_v1[mid] = pl
                cands_v1[mid] = co
                plans_v2[mid] = pl
                cands_v2[mid] = co

        def _flush_pos_chunk(cmids: list[str]) -> int:
            added = 0
            for cm in cmids:
                cov_m = False
                if plans_v1[cm] and cands_v1[cm]:
                    ro = ir.score_molecule(plans_v1[cm], cands_v1[cm], cache_orig)
                    rt_v1 = ir.score_molecule(plans_v1[cm], cands_v1[cm], cache_icet)
                    if (not keep_legacy_v1) and has_icet2 and w2_pos > 0.0:
                        rt2_v1 = ir.score_molecule(plans_v1[cm], cands_v1[cm], cache_icet2)
                        rt_v1 = _blend_score_dicts(rt_v1, rt2_v1, w2_pos)
                    res_orig[cm].update(ro)
                    res_icet[cm].update(rt_v1)
                    if any(v is not None for v in ro.values()):
                        cov_m = True
                if plans_v2[cm] and cands_v2[cm]:
                    rt_new95 = ir.score_molecule(plans_v2[cm], cands_v2[cm], cache_icet)
                    if has_icet2:
                        rt2_new95 = ir.score_molecule(plans_v2[cm], cands_v2[cm], cache_icet2)
                        res_icet_v2[cm].update(rt2_new95)
                        res_icet_v1v2[cm].update(_blend_score_dicts(rt_new95, rt2_new95, 0.50))
                        if any(v is not None for v in rt2_new95.values()):
                            cov_m = True
                    else:
                        res_icet_v1v2[cm].update(rt_new95)
                if cov_m:
                    added += 1
            ir.write_json(out_path, _payload())
            return added

        chunk_mids: list[str] = []
        chunk_jobs: set = set()
        n_scored = 0
        for m in mols:
            mid = str(m["mid"])
            if not (plans_v1[mid] or plans_v2[mid]):
                continue
            mj = set()
            if plans_v1[mid] and cands_v1[mid]:
                mj.update(ir.molecule_jobs(plans_v1[mid], cands_v1[mid]))
            if plans_v2[mid] and cands_v2[mid]:
                mj.update(ir.molecule_jobs(plans_v2[mid], cands_v2[mid]))
            if not mj:
                continue
            chunk_mids.append(mid)
            chunk_jobs.update(mj)
            if len(chunk_jobs) >= a.chunk_jobs:
                ok = _predict_jobs(chunk_jobs)
                n_scored += _flush_pos_chunk(chunk_mids)
                chunk_mids, chunk_jobs = [], set()
                if not ok:
                    break
        if chunk_mids:
            _predict_jobs(chunk_jobs)
            n_scored += _flush_pos_chunk(chunk_mids)

        log(f"Dual-Head ICEBERG + ICE-T DONE: {n_scored}/{len(mols)} covered mols in {time.time()-t_start:.1f}s")

        # Pass 2: Negative-Mode `ICE-T-Neg` (+ Optional `ICE-T v2 Neg`)
        if has_neg_pass and time.time() < deadline - 30.0:
            neg_plans_v1, neg_plans_v2 = {}, {}
            neg_mols = []
            for m in mols:
                mid = str(m["mid"])
                if keep_legacy_v1:
                    p1 = _neg_plan(m, "v1")
                    p2 = _neg_plan(m, "v2") if has_neg2 else []
                else:
                    p1 = _neg_plan(m, "all")
                    p2 = p1
                neg_plans_v1[mid] = p1
                neg_plans_v2[mid] = p2
                if (p1 and cands_v1[mid]) or (p2 and cands_v2[mid]):
                    neg_mols.append(m)

            if neg_mols:
                t_neg = time.time()
                if is_daemon_req and dev != "cpu":
                    moved_p = _move_models_to((inten_orig, inten_icet, inten_icet2), "cpu")
                    if moved_p:
                        torch.cuda.empty_cache()
                if inten_neg is None:
                    if not is_daemon_req:
                        del inten_orig, inten_icet, inten_icet2
                        inten_orig = None
                        inten_icet = None
                        inten_icet2 = None
                        if dev != "cpu":
                            torch.cuda.empty_cache()
                    inten_neg = _load_inten(a.icet_neg_ckpt)
                    if has_neg2 and a.icet_neg_ckpt2:
                        inten_neg2 = _load_inten(a.icet_neg_ckpt2)
                    if has_neg3 and a.icet_neg_ckpt3:
                        inten_neg3 = _load_inten(a.icet_neg_ckpt3)
                    ntag = ""
                    if has_neg2 and a.icet_neg_ckpt2:
                        ntag += f"+{Path(a.icet_neg_ckpt2).name}"
                        if has_neg3 and a.icet_neg_ckpt3:
                            ntag += f"/{Path(a.icet_neg_ckpt3).name}(subw={subw_neg:.2f})"
                        ntag += f"@{w2_neg:.2f}"
                    log(f"ICE-T-Neg ({Path(a.icet_neg_ckpt).name}{ntag}) loaded for {len(neg_mols)} neg-covered mols on {dev}")
                elif is_daemon_req and dev != "cpu":
                    _move_models_to((inten_neg, inten_neg2, inten_neg3), dev)

                def _predict_neg_jobs(jobs: set) -> bool:
                    todo = sorted(j for j in jobs if j not in cache_neg)
                    conds: dict[tuple, dict[str, list[tuple]]] = {}
                    for smi, ad, ins, ce in todo:
                        rs, _ = _canon_and_atoms(smi)
                        if rs is None:
                            cache_neg[(smi, ad, ins, ce)] = None
                            if has_neg2:
                                cache_neg2[(smi, ad, ins, ce)] = None
                            if has_neg3:
                                cache_neg3[(smi, ad, ins, ce)] = None
                            continue
                        pk = (rs, ad, ins, ce)
                        if pk in pcache_neg:
                            cache_neg[(smi, ad, ins, ce)] = pcache_neg[pk]
                            if has_neg2:
                                cache_neg2[(smi, ad, ins, ce)] = pcache_neg2.get(pk)
                            if has_neg3:
                                cache_neg3[(smi, ad, ins, ce)] = pcache_neg3.get(pk)
                            continue
                        conds.setdefault((ad, ins, ce), {}).setdefault(rs, []).append((smi, ad, ins, ce))

                    for cond in sorted(conds):
                        need_rs = conds[cond]
                        rsmis = sorted(need_rs.keys(), key=lambda s: (len(s), s))
                        i = 0
                        while i < len(rsmis):
                            if time.time() > deadline:
                                return False
                            L = len(rsmis[min(i + bs_cur, len(rsmis)) - 1])
                            bs = bs_cur if L <= 60 else (bs_cur // 2 if L <= 90 else (bs_cur // 4 if L <= 140 else max(2, bs_cur // 8)))
                            if L > 180:
                                bs = min(bs, 4)
                            sub = rsmis[i : i + max(1, bs)]
                            i += len(sub)
                            on, on2, on3 = _safe_neg(sub, cond)
                            for rs, xn, xn2, xn3 in zip(sub, on, on2, on3):
                                vn = (xn[0].astype(np.float64), xn[1].astype(np.float64)) if (xn is not None and len(xn[0]) > 0) else None
                                pcache_neg[(rs,) + cond] = vn
                                if has_neg2:
                                    vn2 = (xn2[0].astype(np.float64), xn2[1].astype(np.float64)) if (xn2 is not None and len(xn2[0]) > 0) else None
                                    pcache_neg2[(rs,) + cond] = vn2
                                if has_neg3:
                                    vn3 = (xn3[0].astype(np.float64), xn3[1].astype(np.float64)) if (xn3 is not None and len(xn3[0]) > 0) else None
                                    pcache_neg3[(rs,) + cond] = vn3
                                for orig_job in need_rs[rs]:
                                    cache_neg[orig_job] = vn
                                    if has_neg2:
                                        cache_neg2[orig_job] = vn2
                                    if has_neg3:
                                        cache_neg3[orig_job] = vn3
                    return True

                def _flush_neg_chunk(cmids: list[str]) -> int:
                    added = 0
                    for cm in cmids:
                        cov_n = False
                        if neg_plans_v1[cm] and cands_v1[cm]:
                            rn_v1 = ir.score_molecule(neg_plans_v1[cm], cands_v1[cm], cache_neg)
                            if (not keep_legacy_v1) and has_neg2 and w2_neg > 0.0:
                                rn2_v1 = ir.score_molecule(neg_plans_v1[cm], cands_v1[cm], cache_neg2)
                                if has_neg3:
                                    rn3_v1 = ir.score_molecule(neg_plans_v1[cm], cands_v1[cm], cache_neg3)
                                    rn2_v1 = _blend_score_dicts(rn2_v1, rn3_v1, subw_neg)
                                rn_v1 = _blend_score_dicts(rn_v1, rn2_v1, w2_neg)
                            res_icet_neg[cm].update(rn_v1)
                            if any(v is not None for v in rn_v1.values()):
                                cov_n = True
                        if neg_plans_v2[cm] and cands_v2[cm]:
                            rn_new95 = ir.score_molecule(neg_plans_v2[cm], cands_v2[cm], cache_neg)
                            if has_neg2:
                                rn2_new95 = ir.score_molecule(neg_plans_v2[cm], cands_v2[cm], cache_neg2)
                                if has_neg3:
                                    rn3_new95 = ir.score_molecule(neg_plans_v2[cm], cands_v2[cm], cache_neg3)
                                    rn_v2 = _blend_score_dicts(rn2_new95, rn3_new95, subw_neg)
                                else:
                                    rn_v2 = rn2_new95
                                res_icet_v2_neg[cm].update(rn_v2)
                                res_icet_v1v2_neg[cm].update(_blend_score_dicts(rn_new95, rn_v2, 0.50))
                                if any(v is not None for v in rn_v2.values()):
                                    cov_n = True
                            else:
                                res_icet_v1v2_neg[cm].update(rn_new95)
                        if cov_n:
                            added += 1
                    ir.write_json(out_path, _payload())
                    return added

                ch_mids: list[str] = []
                ch_jobs: set = set()
                n_neg_scored = 0
                for m in neg_mols:
                    mid = str(m["mid"])
                    mj = set()
                    if neg_plans_v1[mid] and cands_v1[mid]:
                        mj.update(ir.molecule_jobs(neg_plans_v1[mid], cands_v1[mid]))
                    if neg_plans_v2[mid] and cands_v2[mid]:
                        mj.update(ir.molecule_jobs(neg_plans_v2[mid], cands_v2[mid]))
                    if not mj:
                        continue
                    ch_mids.append(mid)
                    ch_jobs.update(mj)
                    if len(ch_jobs) >= a.chunk_jobs:
                        ok = _predict_neg_jobs(ch_jobs)
                        n_neg_scored += _flush_neg_chunk(ch_mids)
                        ch_mids, ch_jobs = [], set()
                        if not ok:
                            break
                if ch_mids:
                    _predict_neg_jobs(ch_jobs)
                    n_neg_scored += _flush_neg_chunk(ch_mids)
                log(f"ICE-T-Neg DONE: {n_neg_scored}/{len(neg_mols)} neg-covered mols in {time.time()-t_neg:.1f}s")
        return n_scored

    if not a.daemon:
        _process_request(a.inp, a.out, float(a.budget), is_daemon_req=False)
        return 0

    # Persistent Daemon Mode: serve JSON-lines requests without reloading checkpoints!
    print("__DAEMON_READY__", flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            print("__DAEMON_RESP__" + json.dumps({"status": "error", "error": repr(exc)}), flush=True)
            continue
        if req.get("cmd") == "quit":
            print("__DAEMON_RESP__" + json.dumps({"status": "bye"}), flush=True)
            break
        t_req = time.time()
        try:
            n_s = _process_request(
                str(req["in_json"]),
                str(req["out_json"]),
                float(req.get("budget", a.budget)),
                is_daemon_req=True,
            )
            print("__DAEMON_RESP__" + json.dumps({"status": "ok", "n_cov": int(n_s), "elapsed": round(time.time() - t_req, 2)}), flush=True)
        except Exception as exc:
            print("__DAEMON_RESP__" + json.dumps({"status": "error", "error": repr(exc)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
