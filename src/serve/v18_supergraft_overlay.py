"""CASMI26 V21 full-slate SuperGraft with the V18 notebook entry points."""
from pathlib import Path
import copy
import csv
import functools
import gc
import hashlib
import io
import json
import math
import numpy as np
import os
import pathlib
import pickle
import re
import subprocess
import sys
import tempfile
import time


V18_MANIFEST = "v18_supergraft_manifest.json"
V18_DATASET = "keithtyser/casmi26-v18-assets-v1"
V18_MOUNTS = (
    "/kaggle/input/casmi26-v18-assets-v1",
    "/kaggle/input/datasets/keithtyser/casmi26-v18-assets-v1",
    "/kaggle/input/keithtyser-casmi26-v18-assets-v1",
)
V18_LORA = {
    "r316_soup50": (128, 256), "nps_v14_soup50": (128, 256),
    "l11_v14_hard16": (128, 256), "l10_v15": (64, 128), "t7_v15": (64, 128),
    "v18_npspec_gen_v2": (128, 256), "v16_long11_gen": (64, 128),
}
_XXL = "v19_isocross_xxl"
V18_FAMILIES = (*V18_LORA, "mist15", _XXL)
V18_RUNTIME = ("v18_supergraft_overlay.py", "fast_fm_kvcache.py",
               "v15_subform_utils.py", "v19_isocross_xxl_runtime.py",
               "regio_local_search_v19.py", "regio_t1000.json.zlib")
V18_MAX_BYTES = 1_500_000_000
_WAVE3_T7 = "v18_synth_t7_hard16"
_WAVE3_L10 = "v18_synth_long10_soup50"
_WAVE3_XXL = "v19_isocross_xxl_synth"
_WAVE3_MIST = "v19_mist_xxl"
_R316_S2P = "r316_s2p"
_OPTIONAL_GENS = {"v18_npspec_gen_v2", "v16_long11_gen"}
_WAVE3_FAMILIES = (_WAVE3_T7, _WAVE3_L10, _WAVE3_XXL, _WAVE3_MIST)
_SPECGNN = "specgnn_xxl"
_SPECGNN_RUNTIME = "v20_specgnn_runtime.py"
_SPECGNN_FOLDS = tuple(f"{_SPECGNN}/fold{i}.pt" for i in range(5))
MODEL6_SLOTS = (*(name for name in V18_LORA if name not in _OPTIONAL_GENS), _WAVE3_MIST, _XXL)
MODEL6_RUNTIME = (*V18_RUNTIME, "v19_mist_xxl_runtime.py", "v19_regio_mutator.py")


def resolve_v18_assets_dir(override=None):
    roots = [Path(override)] if override is not None else list(map(Path, V18_MOUNTS))
    for root in roots:
        if (root / V18_MANIFEST).is_file():
            return root
    raise FileNotFoundError(f"No {V18_MANIFEST} in {roots}")


def v18_model_paths(assets_dir, family):
    if family not in (*V18_FAMILIES, *_WAVE3_FAMILIES, _R316_S2P, _SPECGNN):
        raise KeyError(f"Unknown SuperGraft family {family!r}")
    return [Path(assets_dir) / family / f"fold{i}.pt" for i in range(5)]


def _v18_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _v18_check(condition, message):
    if not condition:
        raise ValueError(message)


def _v18_min_cos(family):
    return .99 if family == "mist15" else .9999


def model6_lora_config(family, variant):
    """WS60 exports rank 128 even for the two rank-64 parent adapters."""
    _v18_check(family in _V18_FM_WEIGHTS and variant in ("parent", "v21_pure", "v21_soup"),
               f"Invalid Model /6 adapter: {family} {variant}")
    return V18_LORA[family] if variant == "parent" else (128, 256)


def model6_prefix(slot, choice):
    """Keep WS62 meta features tied to the selected reader version."""
    if choice == "parent":
        return {_WAVE3_MIST: "m20", _XXL: "xxl20"}.get(slot, "v18")
    tag = {_WAVE3_MIST: "v21m", _XXL: "v21xxl"}.get(slot, "v21fm")
    return tag + "_" + choice.removeprefix("v21_")


def _v19_scoring_plan(manifest, *, use_mist15=None):
    """Select readers. Preserve dual MIST for unversioned legacy callers only."""
    families = {path.split("/", 1)[0] for path in manifest["files"] if "/" in path}
    if use_mist15 is None and ("ws57_prefixes" in manifest or not families & _OPTIONAL_GENS):
        use_mist15 = False
    if use_mist15 is True:
        _v18_check("mist15" in families, "Requested MIST15 is absent")
    mist = tuple(f for f in ("mist15", _WAVE3_MIST) if f in families)
    if use_mist15 is False and _WAVE3_MIST in mist:
        mist = (_WAVE3_MIST,)
    t7 = _WAVE3_T7 if _WAVE3_T7 in families else "t7_v15"
    compact = manifest.get("model_version") == "6"
    l10_count = len(families & {"l10_v15", _WAVE3_L10})
    _v18_check(l10_count == 1 or (compact and not l10_count), "Expected exactly one L10 family")
    l10 = _WAVE3_L10 if _WAVE3_L10 in families else "l10_v15"
    xxl = tuple(f for f in (_WAVE3_XXL, _XXL) if f in families)
    _v18_check(compact or (mist and t7 in families and xxl), "Missing MIST, T7 or IsoCross family")
    return dict(mist=mist, t7=t7 if t7 in families else None,
                l10=l10 if l10 in families else None, xxl=xxl)


def _v19_model_selection(manifest):
    """Preserve the WS47 interface for callers that request the primary reader."""
    plan = _v19_scoring_plan(manifest)
    if plan["l10"] == "l10_v15":
        del plan["l10"]
    return dict(plan, xxl=plan["xxl"][0] if plan["xxl"] else None)


def _v19_record_families(plan):
    """Name the selected adapters and both readers in dual mode."""
    xxl = plan["xxl"]
    return dict(plan, mist=list(plan["mist"]), xxl=xxl[0] if len(xxl) == 1 else list(xxl))


def _v19_read_manifest(assets_dir):
    return json.loads((Path(assets_dir) / V18_MANIFEST).read_text(encoding="utf-8"))


def _verify_asset(root, rel, entry):
    path = root / rel
    _v18_check(path.is_file() and 0 < path.stat().st_size == entry.get("bytes"),
               f"Missing or wrong size: {rel}")
    actual = _v18_sha256(path)
    _v18_check(actual == entry.get("sha256"),
               f"SHA-256 mismatch: {rel} expected={entry.get('sha256')} actual={actual}")


def _verify_specgnn(root, files):
    """Check the optional reader before loading any fold, including in standalone shards."""
    listed = {rel for rel in files if rel.startswith(_SPECGNN + "/")}
    _v18_check(listed == set(_SPECGNN_FOLDS), "Expected five specgnn_xxl folds 0..4")
    for fold, rel in enumerate(_SPECGNN_FOLDS):
        entry = files[rel]
        _v18_check(entry.get("family") == _SPECGNN and type(entry.get("fold")) is int
                   and entry["fold"] == fold, f"Wrong specgnn_xxl family or fold: {rel}")
        _verify_asset(root, rel, entry)
    # A runtime shipped in the model mount must have its own digest. Standalone
    # checkpoint fixtures can instead use the runtime installed with the caller.
    if _SPECGNN_RUNTIME in files or (root / _SPECGNN_RUNTIME).is_file():
        _v18_check(_SPECGNN_RUNTIME in files, "Missing SpecGNN runtime manifest entry")
        _verify_asset(root, _SPECGNN_RUNTIME, files[_SPECGNN_RUNTIME])


def verify_v18_manifest(assets_dir, *, w_specgnn: float = 0.0, require_mist15: bool | None = None):
    """Hash every required file. Reject missing, additional or mismatched models."""
    root = Path(assets_dir)
    receipt = {"event": "v18_verification", "root": str(root), "ok": False,
               "models": 0, "checked": 0, "bytes": 0}
    try:
        raw = (root / V18_MANIFEST).read_bytes()
        receipt["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw.decode("utf-8"))
        _v18_check(manifest["schema"] == 1 and manifest["dataset"] == V18_DATASET,
                   "Wrong dataset or manifest version")
        _validate_weight("w_specgnn", w_specgnn)
        files = manifest["files"]
        compact = manifest.get("model_version") == "6"
        if compact:
            selection = manifest.get("selection")
            _v18_check(isinstance(selection, dict) and selection and selection.keys() <= set(MODEL6_SLOTS)
                       and all(v in ("parent", "v21_pure", "v21_soup") for v in selection.values()),
                       "Invalid Model /6 selection")
            _v18_check(manifest.get("ws57_prefixes") == {k: model6_prefix(k, v) for k, v in selection.items()},
                       "Model /6 feature prefixes differ from selection")
            _v18_check(not w_specgnn, "Model /6 has no SpecGNN slot")
        if w_specgnn:
            _verify_specgnn(root, files)
        # Cell 4 and zero-weight replays never read optional checkpoint files.
        selected = _v19_scoring_plan(manifest, use_mist15=require_mist15)
        ignored = set()
        if not compact and "mist15" not in selected["mist"]:
            ignored = {f"mist15/fold{i}.pt" for i in range(5)}
        optional = set() if compact else files.keys() & {*_SPECGNN_FOLDS, _SPECGNN_RUNTIME, *ignored}
        required = {k: v for k, v in files.items() if k not in optional}
        families = {path.split("/", 1)[0] for path in required if "/" in path}
        core = set(V18_LORA) - {"t7_v15", "l10_v15"} - _OPTIONAL_GENS
        if compact:
            _v18_check(families == selection.keys(), "Model /6 families differ from selection")
        else:
            _v18_check(core <= families <= {*V18_FAMILIES, *_WAVE3_FAMILIES, _R316_S2P},
                       "Missing or unknown model family")
        models = {f"{family}/fold{fold}.pt": (family, fold)
                  for family in families for fold in range(5)}
        runtime = set(MODEL6_RUNTIME if compact else V18_RUNTIME)
        if _WAVE3_MIST in selected["mist"]:
            runtime.add("v19_mist_xxl_runtime.py")
        _v18_check(set(required) == set(models) | runtime,
                   "Manifest must list five folds per family and all matching runtime files")
        receipt["selected"] = _v19_record_families(selected)
        if w_specgnn:
            receipt["selected"]["specgnn"] = _SPECGNN
            checked = optional - ignored
            receipt.update(models=len(_SPECGNN_FOLDS), checked=len(checked),
                           bytes=sum(files[k]["bytes"] for k in checked))
            optional -= checked
        mounted = {p.relative_to(root).as_posix() for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".safetensors", ".bin"}}
        if not compact:
            mounted.difference_update(_SPECGNN_FOLDS)
        mounted.difference_update(ignored)
        _v18_check(mounted == set(models), f"Model inventory differs: {sorted(mounted ^ set(models))}")
        for rel, entry in sorted(required.items()):
            _verify_asset(root, rel, entry)
            if rel in models:
                family, fold = models[rel]
                _v18_check(entry["family"] == family and type(entry["fold"]) is int and entry["fold"] == fold
                           and type(entry["n_q8"]) is int and entry["n_q8"] > 0
                           and _finite_number(entry["min_cos"]) and _v18_min_cos(family) <= entry["min_cos"] <= 1,
                           f"Wrong fold, family or Q8 quality: {rel}")
                if family in V18_LORA:
                    expected = model6_lora_config(family, selection[family]) if compact else V18_LORA[family]
                    _v18_check((entry["rank"], entry["alpha"]) == expected,
                               f"Wrong rank or alpha: {rel}")
                elif family in (_WAVE3_T7, _WAVE3_L10, _R316_S2P):
                    first = files[f"{family}/fold0.pt"]
                    _v18_check((entry.get("rank"), entry.get("alpha")) ==
                               (first.get("rank"), first.get("alpha")) in V18_LORA.values(),
                               f"Wrong or inconsistent rank or alpha: {rel}")
                receipt["models"] += 1
            receipt["bytes"] += entry["bytes"]
            receipt["checked"] += 1
        payload = receipt["bytes"] + sum(files[k]["bytes"] for k in optional)
        _v18_check(payload == manifest["payload_bytes"] < V18_MAX_BYTES,
                   "Payload size mismatch or budget exceeded")
        receipt["ok"] = True
        return manifest
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        print(json.dumps(receipt, sort_keys=True), flush=True)


def dequant_q8(value):
    """Decode V6 row scales, optional short LoRA rows, or WS37 grouped scales."""
    import torch
    if torch.is_tensor(value):
        return value.float() if value.is_floating_point() else value
    q, s = value["q"], value["s"]
    _v18_check(value.get("__q8__") is True and q.dtype == torch.int8 and q.ndim == 2
               and q.numel() and s.dtype == torch.float16 and torch.isfinite(s).all()
               and (s > 0).all(), "Invalid Q8 payload")
    if "group" in value:
        group = value["group"]
        _v18_check(1 <= group <= q.shape[1] and s.shape == (len(q), math.ceil(q.shape[1] / group)),
                   "Invalid Q8 group size")
        return q.float() * s.float().repeat_interleave(group, dim=1)[:, :q.shape[1]]
    _v18_check(s.shape == (len(q),), "Invalid Q8 row scales")
    decoded = q.float() * s.float()[:, None]
    return decoded.reshape(value["shape"]) if "shape" in value else decoded


def merge_v18_lora(model_or_state, paths, *, rank, alpha):
    """Average five FP32 adapter deltas and round only the final weights."""
    import torch
    paths = list(paths)
    _v18_check(len(paths) == 5 and (rank, alpha) in V18_LORA.values(),
               "Expected five Q8 folds and a supported rank/alpha")
    folds = []
    for i, path in enumerate(paths):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        _v18_check((cfg["r"], cfg["alpha"]) == (rank, alpha) and ck["meta"]["fold"] == i,
                   f"Incorrect rank, alpha or fold: {path}")
        factors = ck["lora_state"]
        _v18_check(factors and (not folds or factors.keys() == folds[0].keys())
                   and all(isinstance(v, dict) and v.get("__q8__") is True for v in factors.values()),
                   f"Missing or non-Q8 factors: {path}")
        folds.append(factors)
    layers = sorted(k[:-7] for k in folds[0] if k.endswith(".lora_A"))
    _v18_check(layers and set(folds[0]) == {f"{layer}.lora_{ab}" for layer in layers for ab in "AB"},
               "Missing LoRA factor pair")
    state = model_or_state.state_dict() if isinstance(model_or_state, torch.nn.Module) else model_or_state
    scale = alpha / rank / len(folds)
    with torch.no_grad():
        for layer in layers:
            weight = state[layer + ".weight"]
            _v18_check(weight.ndim == 2 and weight.is_floating_point(), f"Wrong target: {layer}")
            delta = torch.zeros_like(weight, dtype=torch.float32)
            for factors in folds:
                a = dequant_q8(factors[layer + ".lora_A"]).to(weight.device)
                b = dequant_q8(factors[layer + ".lora_B"]).to(weight.device)
                _v18_check(a.shape == (rank, weight.shape[1]) and b.shape == (weight.shape[0], rank),
                           f"Wrong LoRA shape: {layer}")
                delta += (b @ a) * scale
            merged = (weight.float() + delta).to(weight.dtype)
            _v18_check(torch.isfinite(merged).all(), f"Nonfinite merged weights: {layer}")
            weight.copy_(merged)
    return model_or_state


# Spectrum parsing and paired likelihoods. The overlay embeds this section.
















# V6 ver30_common.py order, multiplicity, charge magnitude and mass offset.
_FM_ADDUCTS = (
    ("[M+H]+", 1, 1, 1.00727645232), ("[M+Na]+", 1, 1, 22.9892207021),
    ("[M+K]+", 1, 1, 38.9631579065), ("[M+NH4]+", 1, 1, 18.0338255535),
    ("[M-H2O+H]+", 1, 1, -17.0032882317), ("[M-2H2O+H]+", 1, 1, -35.0138529157),
    ("[M]+", 1, 1, -0.00054857991), ("[M+2H]2+", 1, 2, 2.01455290464),
    ("[2M+H]+", 2, 1, 1.00727645232), ("[2M+Na]+", 2, 1, 22.9892207021),
    ("[M-H]-", 1, 1, -1.00727645232), ("[M+CH2O2-H]-", 1, 1, 44.9982028518),
    ("[M+Cl]-", 1, 1, 34.9694012619), ("[M+C2H4O2-H]-", 1, 1, 59.0138529158),
    ("[M-H2O-H]-", 1, 1, -19.0178411363), ("[M-CO2-H]-", 1, 1, -44.9971056915),
    ("[M-2H]2-", 1, 2, -2.01455290464), ("[2M-H]-", 2, 1, -1.00727645232),
    ("[M+CH4O+H]+", 1, 1, 33.0334912008), ("[M+C2H3N+H]+", 1, 1, 42.0338255535),
    ("[M+Na-2H]-", 1, 1, 20.9746677974), ("[2M+CH2O2-H]-", 2, 1, 44.9982028518),
    ("<UNK_POS>", 1, 1, 1.00727645232), ("<UNK_NEG>", 1, 1, -1.00727645232),
)
_FM_ADDUCT_IDS = {row[0]: i for i, row in enumerate(_FM_ADDUCTS)}
_FM_ADDUCT_IDS.update({
    "[M+FA-H]-": 11, "[M+HCOO]-": 11, "[M+HCOOH-H]-": 11,
    "[M+HAc-H]-": 13, "[M+Hac-H]-": 13, "[M+CH3COO]-": 13, "[M+CH3COOH-H]-": 13,
    "[M+H-H2O]+": 4, "[M+H-2H2O]+": 5, "[M-H-H2O]-": 14, "[M-H-CO2]-": 15,
    "[M+ACN+H]+": 19, "[M+CH3CN+H]+": 19, "[M+MeOH+H]+": 18, "[M+CH3OH+H]+": 18,
})


def _fm_energy(ev, original):
    def valid(items):
        values = []
        for item in items:
            try:
                x = float(item)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and x >= 0:
                values.append(x)
        return values

    values = valid(ev if isinstance(ev, (list, tuple, np.ndarray)) else [ev])
    raw = str(original).strip().lower()
    try:
        fallback = valid([float(raw)])  # A negative sentinel must stay missing.
    except ValueError:
        fallback = valid(re.findall(r"\d+(?:\.\d+)?", raw))
    values = values or fallback
    if not values:
        return -1.0, False
    ramp = "ramp" in raw or "step" in raw or any(
        len({round(v, 2) for v in group}) > 1 for group in (values, fallback))
    return float(np.mean(values)), ramp


def _fm_scan(row):
    try:
        pmz = float(row.precursor_mz)
    except (TypeError, ValueError):
        return None
    if not 20 <= pmz <= 3500:
        return None
    ad = str(getattr(row, "adduct", "") or "").strip()
    mode = int(not str(getattr(row, "ionization_mode", "") or "").strip().lower().startswith("neg"))
    aid = _FM_ADDUCT_IDS.get(ad, 23 if not mode or ad.endswith("-") else 22)
    instrument = str(getattr(row, "instrument_type", "timsTOF") or "timsTOF")
    tims = "timstof" in instrument.lower() or "enveda" in instrument.lower()
    mz = np.asarray(row.ms2_mzs, dtype=np.float64).reshape(-1)
    it = np.asarray(row.ms2_normalized_intensities, dtype=np.float64).reshape(-1)
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    keep = np.isfinite(mz) & np.isfinite(it) & (mz >= 10) & (mz <= min(2500, pmz + 2.5)) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(it):
        it = it / it.max()
        keep = it >= 1e-4
        if keep.sum() >= 4:
            mz, it = mz[keep], it[keep]
        if len(mz) > 256:
            top = np.argpartition(-it, 255)[:256]
            mz, it = mz[top], it[top]
        order = np.argsort(mz, kind="mergesort")
        mz, it = mz[order], it[order]
    ce, ramp = _fm_energy(getattr(row, "collision_energy_ev", None),
                          getattr(row, "collision_energy_orig", None))
    return dict(mz=mz.astype(np.float32), it=it.astype(np.float32), prec_mz=pmz, precursor_mz=pmz,
                adduct=_FM_ADDUCTS[aid][0], adduct_id=aid, ce_ev=ce, is_ramp=ramp, mode=mode,
                instrument_type=instrument, is_timstof=tims, inst="QTOF" if tims else instrument)


def _fm_calibration(scans):
    """Use the V6 dual-polarity bootstrap on the entire roster, before sharding."""
    deltas = []
    for mid in sorted(scans):
        pos, neg = [], []
        for s in scans[mid]:
            tag = s["instrument_type"].lower()
            pmz = s["prec_mz"]
            if ("tims" not in tag and "enveda" not in tag) or not 30 <= pmz <= 2500:
                continue
            if s["adduct_id"] == 0:
                pos.append(pmz - 1.007276466621)
            elif s["adduct_id"] == 10:
                neg.append(pmz + 1.007276466621)
        if pos and neg:
            diff = float(np.median(pos)) / (1 + .482e-6) - float(np.median(neg)) / (1 + .858e-6)
            if abs(diff) <= .010:
                deltas.append(diff * 1000)
    if len(deltas) < 30:
        return False, True
    d = np.asarray(deltas)
    med = float(np.median(d))
    sample = np.random.default_rng(20261206).integers(0, len(d), size=(1000, len(d)))
    lo99, lo95, hi95 = np.quantile(np.median(d[sample], axis=1), [.005, .025, .975])
    gap = abs(med - .000548579909065 * 1000)
    shift = bool(lo95 > .275 and lo99 > .20 and gap < abs(med))
    calibrated = lo95 > -.25 and hi95 < .22 and abs(med) < gap
    return shift, bool(not shift and not calibrated)


def _fm_mass_clusters(scans):
    priority = {0: 0, 10: 1, 1: 2, 3: 3, 11: 4, 12: 5, 13: 5, 2: 6, 6: 7,
                4: 7, 14: 7, 7: 7, 16: 7, 22: 9, 23: 9}
    known, unknown, fallback = [], [], []
    for s in scans:
        k, pmz = s["adduct_id"], s["prec_mz"]
        _, mult, charge, offset = _FM_ADDUCTS[k]
        mass = (charge * pmz - offset) / mult
        if 15 <= mass <= 3000:
            (known if k < 22 else unknown).append((mass, priority.get(k, 8)))
        value = pmz - (1.00727645232 if s["mode"] else -1.00727645232)
        if pmz > 20 and 15 <= value <= 3000:
            fallback.append((value, 9))
    groups = []
    for mass, rank in sorted(known or unknown or fallback):
        if groups:
            last = groups[-1][-1][0]
        if not groups or mass - last > min(.05, max(.015, last * 30e-6)):
            groups.append([])
        groups[-1].append((mass, rank))
    ranked = sorted((-len(g), min(r for _, r in g), float(np.median([v for v, _ in g]))) for g in groups)
    return [med for _, _, med in ranked]


def parse_v18_spectra(df):
    """Reproduce clean_kaggle_submit_v5.load_test_queries on an unfiltered test DataFrame."""
    required = {"molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing spectrum columns {sorted(required.difference(df.columns))}")
    scans = {}
    for row in df.itertuples(index=False):
        bucket = scans.setdefault(str(row.molecule_id), [])
        s = _fm_scan(row)
        if s is not None:
            bucket.append(s)
    shift, widen = _fm_calibration(scans)
    result = {}
    for mid, rows in scans.items():
        mono = [s for s in rows if _FM_ADDUCTS[s["adduct_id"]][1] == 1]
        if any(len(s["mz"]) for s in mono):
            rows = mono
        if shift:
            for s in rows:
                if s["is_timstof"] and s["mode"]:
                    s["prec_mz"] -= .00054857990907
                    s["precursor_mz"] = s["prec_mz"]
                    s["mz"] = (s["mz"].astype(np.float64) - .00054857990907).astype(np.float32)
        masses = _fm_mass_clusters(rows)
        if not masses:
            rows = []
        if len(rows) > 16:
            pos = [s for s in rows if s["mode"] and len(s["mz"])]
            neg = [s for s in rows if not s["mode"] and len(s["mz"])]
            ordered = [seq[i] for i in range(max(len(pos), len(neg))) for seq in (pos, neg) if i < len(seq)]
            rows = (ordered or rows)[:16]
        result[mid] = dict(mol_id=mid, specs=rows, neutral_mass=masses[0] if masses else 300.,
                           all_valid_nms=masses, parse_fallback=not masses, abstain_widen_ppm=widen)
    misses = sum(q["parse_fallback"] for q in result.values())
    sizes = [len(s["mz"]) for q in result.values() for s in q["specs"]]
    if misses > max(2, int(.02 * len(result))) or not sizes or np.mean(sizes) < 3:
        raise ValueError(f"V6 spectrum checks failed, {misses} unparsed molecules, {len(sizes)} scans")
    print(f"[V18 spectra] molecules={len(result)} scans={len(sizes)} shift={shift} widen={widen}", flush=True)
    return result


def _fm_mount(root, slug):
    for base in (root, root / "datasets"):
        for path in (base / slug, base / "russcore" / slug, base / ("russcore-" + slug)):
            if path.is_dir():
                return path
    return None


def _fm_file(roots, *names):
    for name in names:
        for base in roots:
            if base is None:
                continue
            direct = base / name
            if direct.is_file():
                return direct
            hits = sorted(base.rglob(name))
            if len(hits) > 1:
                raise ValueError(f"Ambiguous FM base {name} in {base}")
            if hits:
                return hits[0]
    raise FileNotFoundError(f"No {names} in {roots}")


def _fm_bases(root=Path("/kaggle/input"), optb_paths=None, *, generators=False, active_fms=None):
    """Use the same base weights as v11b.resolve_optb_runtime_paths and WS22."""
    root = Path(root)
    optb = optb_paths or {}
    pm9 = _fm_mount(root, "casmi-token-submission-s12-pm9")
    vocab = Path(optb["vocab_p"]) if "vocab_p" in optb else _fm_file([pm9], "vocabulary.json")
    specs = dict(optb.get("beam_specs", ()))
    pm9_roots = [vocab.parent, pm9]
    needed = set(_V18_FM_WEIGHTS if active_fms is None else active_fms)
    if generators:
        needed = {"nps_v14_soup50", "l11_v14_hard16"}
    paths = {"vocab": vocab}
    if needed & {"nps_v14_soup50", "l10_v15"}:
        assets = [_fm_mount(root, name) for name in ("casmi-clean-v11-assets-v1", "casmi-clean-d9-7of11-code-v7")]
    # NPSpec 2600k + Long10 3296k ship under v10_scheme1_weights in the v11 mounts.
    # Prefer the exact files handed to the base decoder. Never guess from step number.
    if "nps_v14_soup50" in needed:
        paths["nps_v14_soup50"] = Path(specs["nps"]) if "nps" in specs else _fm_file(
            assets + pm9_roots, "npspec_2600k_fp32.pt", "npspec.pt")
    if "l11_v14_hard16" in needed:
        paths["l11_v14_hard16"] = Path(specs["l11"]) if "l11" in specs else _fm_file(pm9_roots, "long11.pt")
    if needed & {"r316_soup50", "t7_v15"}:
        big = _fm_mount(root, "casmi-r316-weights")
        if "r316_soup50" in needed:
            paths["r316_soup50"] = _fm_file([big], "ckpt.pt", "step-1050000.pt")
        # R316 also uses the frozen teacher internally, even without a T7 LoRA vote.
        paths["t7_v15"] = _fm_file([big], "teacher.pt", "step-1200000.pt")
    if "l10_v15" in needed:
        paths["l10_v15"] = _fm_file(assets + pm9_roots, "long10_3296k_fp32.pt", "long10.pt")
    return paths


def _fm_load_base(path):
    """Read a mounted russcore checkpoint, including its training arguments."""
    import torch
    if sys.platform == "win32":
        aliases = [(pathlib.PurePosixPath, key) for key in ("pathlib._local.PosixPath", "pathlib.PosixPath")]
        with torch.serialization.safe_globals(aliases):
            return torch.load(path, weights_only=True, map_location="cpu")
    sys.modules.setdefault("pathlib._local", pathlib)
    return torch.load(path, weights_only=False, map_location="cpu")


def _fm_merge(target, assets_dir, name):
    if name in (_WAVE3_T7, _WAVE3_L10, _R316_S2P, "l10_v15", "t7_v15"):
        first = _v19_read_manifest(assets_dir)["files"][f"{name}/fold0.pt"]
        rank, alpha = first["rank"], first["alpha"]
    else:
        rank, alpha = V18_LORA[name]
    return merge_v18_lora(target, v18_model_paths(assets_dir, name), rank=rank, alpha=alpha)


def prepare_gen_checkpoints(assets_dir, ckpt_dir, optb_paths=None):
    """Create two private decoder checkpoints on CPU. Publish each only after saving."""
    import torch
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    bases = _fm_bases(optb_paths=optb_paths, generators=True)
    specs = []
    for tag, family, base in (("nps_v18gen", "v18_npspec_gen_v2", "nps_v14_soup50"),
                              ("l11_v16gen", "v16_long11_gen", "l11_v14_hard16")):
        state = _fm_load_base(bases[base])
        _fm_merge(state["model"], assets_dir, family)
        dest = ckpt_dir / (tag + ".pt")
        with tempfile.TemporaryDirectory(dir=ckpt_dir) as work:
            temporary = Path(work) / dest.name
            torch.save(state, temporary)
            os.replace(temporary, dest)
        del state
        specs.append((tag, dest))
    return specs


def _fm_import_pm9():
    # Cell 4 has already extracted code.bin. A fresh scoring process needs the same import root.
    for source in (Path("/kaggle/tmp/fusion/pm9/runtime/source"), Path("/tmp/v8_fm_src/runtime/source"),
                   Path("/tmp/v8_fm_src/source")):
        if (source / "casmi/spectrum_likelihood.py").is_file():
            sys.path.insert(0, str(source))
            break
    from casmi import joint_rows, spectrum_likelihood as sl, tokens2 as t2
    from casmi.spectrum_queries import load_queries, instrument_class
    if (instrument_class("timsTOF"), instrument_class("QTOF")) != (1, 3):
        raise ValueError("Unexpected PM9 instrument vocabulary")
    return joint_rows, sl, t2, load_queries


def _fm_corpus(queries, vocab, load_queries):
    """Feed PM9 the V6 peak arrays, original instrument labels and mean collision energies."""
    import pandas as pd
    records = []
    for q in queries:
        for scan in q["specs"]:
            if not len(scan["mz"]):
                continue
            ce = scan["ce_ev"]
            records.append(dict(
                molecule_id=q["mid"], spectrum_id=f"sp_{len(records)}",
                adduct=scan["adduct"], ionization_mode="positive" if scan["mode"] else "negative",
                precursor_mz=scan["prec_mz"], instrument_type=scan["instrument_type"],
                collision_energy_ev=[ce] if math.isfinite(ce) and ce >= 0 else [],
                ms2_mzs=scan["mz"].tolist(), ms2_normalized_intensities=scan["it"].tolist(),
            ))
    if not records:
        return None, {}
    with tempfile.TemporaryDirectory(prefix="v18_fm_") as work:
        path = Path(work) / "spectra.parquet"
        pd.DataFrame(records).to_parquet(path, index=False)
        corpus, mids = load_queries(str(path), vocab, strict=False)
    return corpus, {str(m): i for i, m in enumerate(mids)}


def _fm_scans(corpus, idx, vocab, joint, sl, t2, scheme1, kw, neutral):
    """Choose the polar scan order before calculating the measured prompt mass."""
    indices = list(corpus.spectra_of(idx))
    if not indices:
        return [], neutral
    spec, labels = corpus.spec, vocab["adducts"]
    limit = 4 if scheme1 else min(3, getattr(t2, "MAX_ACQUISITIONS", 3))
    ids = [int(spec["adduct"][i]) for i in indices]
    names = [labels[i] if 0 <= i < len(labels) else "[M+H]+" for i in ids]
    energies = [float(spec["ce"][i]) for i in indices]
    order = joint.acquisition_order(names, energies, "polar", min(limit, len(indices)))
    scans, measured = [], []
    for k in order[:limit]:
        i = indices[k]
        lo, hi = corpus.peak_offsets[i:i+2]
        mz, it = corpus.mz[lo:hi], corpus.intensity[lo:hi]
        pmz = float(spec["precursor_mz"][i])
        inst = int(spec["instrument"][i])
        mm = sl.measured_mass(pmz, names[k])
        if scheme1:
            peaks = sl.peak_tokens(mz, it, max_peaks=kw["max_peaks"], floor=kw["floor"], fine=kw["fine"])
            if peaks:
                scans.append((i, (pmz, ids[k], inst, energies[k], mz, it), peaks,
                              float(mm) if mm is not None else neutral))
        else:
            block = t2.acquisition(pmz, ids[k], inst, energies[k], int(spec["mode"][i]), names[k], mz, it)
            if block is not None:
                scans.append(block)
                if mm is not None and math.isfinite(mm) and mm > 10:
                    measured.append(float(mm))
    return scans, float(np.median(measured)) if measured else neutral


def _fm_encode(queries, corpus, qidx, vocab, joint, sl, t2, scheme1, cfg, args, texts,
               encode_p2s=True, encode_s2p=True):
    """Keep both directions aligned to the original compact slate indices."""
    if scheme1:
        kw = dict(max_peaks=int(args.get("max_peaks", sl.MAX_PEAKS)), floor=float(args.get("floor", sl.FLOOR)),
                  fine=bool(cfg.get("fine")), notes=bool(cfg.get("notes")))
        context = int(cfg.get("context", 1664))
    else:
        kw = {}
        context = min(1536, int(cfg.get("context", 1536)), int(getattr(t2, "CONTEXT", 1536)))
    p, s, op, os_ = [], [], [], []
    for qi, q in enumerate(queries):
        if q["mid"] not in qidx:
            continue
        scans, measured = _fm_scans(corpus, qidx[q["mid"]], vocab, joint, sl, t2, scheme1,
                                    kw, q["neutral_mass"])
        if not scans:
            continue
        for j, smi in enumerate(q["smis"]):
            text, exact = texts[smi]
            if not text or exact is None:
                continue
            if scheme1:
                if not sl.structure_tokens(text, kw["fine"]):
                    continue
                for si, params, pk, mm in scans:
                    rp = sl.encode3(text, mm, *params, peaks=pk, **kw) if encode_p2s else None
                    rs = sl.encode2(text, exact, *params, peaks=pk, **kw) if encode_s2p else None
                    if rp is not None and len(rp[0]) <= context:
                        p.append(rp)
                        op.append((qi, j, si))
                    if rs is not None and len(rs[0]) <= context:
                        s.append(rs)
                        os_.append((qi, j, si))
            elif t2.structure_tokens(text) is not None:
                if encode_p2s:
                    for count in range(len(scans), 0, -1):
                        rp = t2.p2s_row(text, scans[:count], measured=measured)
                        if rp is not None and len(rp[0]) <= context:
                            p.append(rp)
                            op.append((qi, j, 0))
                            break
                if encode_s2p:
                    for si, block in enumerate(scans):
                        rs = t2.s2p_row(text, block, mass=exact)
                        if rs is not None and len(rs[0]) <= context:
                            s.append(rs)
                            os_.append((qi, j, si))
    return (p, op), (s, os_)


def _fm_reduce(queries, owners, scores, scheme1):
    """V6 matched-acquisition means. Never fill an unobserved candidate."""
    data = [{} for _ in queries]
    for (i, j, si), value in zip(owners, scores, strict=True):
        if math.isfinite(value):
            data[i].setdefault(j, {})[si] = float(value)
    result = []
    for q, by_row in zip(queries, data, strict=True):
        values = np.full(len(q["smis"]), np.nan)
        if scheme1:
            db = np.asarray(q["in_db"], bool)
            ref = {}
            for j, row in by_row.items():
                if j >= q.get("incumbent_n", len(db)) or (db.any() and not db[j]):
                    continue
                for si, score in row.items():
                    ref.setdefault(si, []).append(score)
            medians = {si: float(np.median(ref[si])) for si in sorted(ref)}
            for j, row in by_row.items():
                if not row.keys().isdisjoint(medians):
                    values[j] = math.fsum(row.get(si, m) for si, m in medians.items()) / len(medians)
        else:
            for j, row in by_row.items():
                values[j] = np.mean(list(row.values()))
        result.append(values)
    return result


def _fm_read(label, model, rows, scheme1, dev, sl, t2, *, deadline_ts=None,
             enable_s2p_prefix_cache: bool = False):
    """Cache P2S prompts and normalize only scored S2P positions."""
    import torch
    _v18_check(type(enable_s2p_prefix_cache) is bool, "Invalid enable_s2p_prefix_cache")
    if deadline_ts is not None:
        _v18_budget(deadline_ts)
    if not rows:
        return np.empty(0)
    reader = sl.row_logprob
    budgets = ((8192, 32), (4096, 16), (2048, 8))
    if label.endswith("P2S"):
        try:
            from fast_fm_kvcache import score_merged_1pass_fast, shared_lengths
            shared = shared_lengths(rows, scheme1, sl, t2)
            values = score_merged_1pass_fast(label, model, rows, scheme1, dev, sl, t2,
                                              shared=shared, deadline_ts=deadline_ts)
            if deadline_ts is not None:
                _v18_budget(deadline_ts)
            if values.shape == (len(rows),) and np.isfinite(values).all():
                return values
            raise FloatingPointError("missing cached likelihoods")
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, FloatingPointError) as exc:
            print(f"[V18 {label}] KV fallback: {exc}", flush=True)
    elif label.endswith("S2P"):
        if dev.type == "cuda":
            budgets = ((16384, 64), *budgets)
        try:
            from fast_fm_kvcache import row_logprob_s2p
        except ImportError:
            pass  # Legacy V18 runtime.
        else:
            reader = functools.partial(row_logprob_s2p, deadline_ts=deadline_ts)
            if enable_s2p_prefix_cache and not scheme1:
                reader = functools.partial(reader, enable_s2p_prefix_cache=True)
    for tokens, batch in budgets:
        try:
            if deadline_ts is not None:
                _v18_budget(deadline_ts)
            scores = reader(model, rows, device=dev, half=dev.type == "cuda",
                            tokens_per_pass=tokens, batch=batch)
            if deadline_ts is not None:
                _v18_budget(deadline_ts)
            if scores.shape != (len(rows),) or not np.isfinite(scores).all():
                raise FloatingPointError(f"Nonfinite {label} likelihoods")
            return scores
        except torch.cuda.OutOfMemoryError:
            if tokens == 2048:
                raise
        gc.collect()
        torch.cuda.empty_cache()


def _fm_build(sl, cfg):
    """PM9 loads a Linux path in the frozen teacher's training arguments."""
    if sys.platform != "win32" or not cfg.get("teacher"):
        return sl.build_model(**cfg)
    from types import ModuleType
    previous = sys.modules.get("pathlib._local")
    shim = ModuleType("pathlib._local")
    shim.PosixPath = pathlib.PurePosixPath
    sys.modules["pathlib._local"] = shim
    try:
        return sl.build_model(**cfg)
    finally:
        if previous is None:
            sys.modules.pop("pathlib._local", None)
        else:
            sys.modules["pathlib._local"] = previous


def _fm_column(manifest, family, adapter, qtof, direction):
    """Use the WS57 names for measured columns, before any instrument averaging."""
    split = adapter == _R316_S2P
    prefix = manifest.get("ws57_prefixes", {}).get(adapter, "v20" if split else "v18")
    short = "r316s2p" if split else family.split("_", 1)[0]
    if prefix.startswith("v21fm_"):
        suffix = "_qtof" if qtof else ("_tims" if direction.lower() == "p2s" else "")
        return f"{prefix}_{short}_{direction.lower()}{suffix}"
    return f"{prefix}{'q' if qtof else ''}_{short}_{direction.lower()}"


def _fm_features(manifest, plan, split):
    """Map each raw feature to the adapter, instrument and direction that produced it."""
    adapters = {"l10_v15": plan["l10"], "t7_v15": plan["t7"]}
    columns = {}
    for name in _V18_FM_WEIGHTS:
        primary = adapters.get(name, name)
        if not primary or f"{primary}/fold0.pt" not in manifest["files"]:
            continue
        slots = [primary]
        if split and name == "r316_soup50":
            slots.append(_R316_S2P)
        for adapter in slots:
            for alt in (False, True):
                for i, direction in enumerate(("P2S", "S2P")):
                    key = _fm_column(manifest, name, adapter, alt, direction)
                    columns[key] = (name, adapter, alt, i)
    return columns


def _active_fm_names(active_fms, score_p2s, score_s2p):
    if active_fms is None:
        active_fms = tuple(_V18_FM_WEIGHTS)
    _v18_check(isinstance(active_fms, (tuple, list)) and all(isinstance(k, str) for k in active_fms)
               and len(active_fms) == len(set(active_fms)) and set(active_fms) <= _V18_FM_WEIGHTS.keys(),
               "Invalid active_fms")
    return tuple(k for k in _V18_FM_WEIGHTS if k in active_fms and (score_p2s or score_s2p))


def score_fms(queries, assets_dir, device, *, bases=None, deadline_ts=None,
              use_r316_s2p: bool = True, r316_s2p_both: bool = False, fm_p2s_tta: bool = False,
              meta_columns=None, meta_features=(), active_fms: tuple[str, ...] | None = None,
              score_p2s: bool = True, score_s2p: bool = True, score_mist: bool = True,
              score_xxl: bool = True, enable_s2p_prefix_cache: bool = False):
    """Return paired raw P2S/S2P likelihoods for each family, in query order.

    Each adapter starts from the original CPU checkpoint. Only a requested WS57
    feature may add a direction outside the chosen P2S/S2P scoring recipe.
    """
    active = _active_fm_names(active_fms, score_p2s, score_s2p)
    requested = set(meta_features) if meta_columns is not None else set()
    if not active and not requested:
        return {}
    manifest = _v19_read_manifest(assets_dir)
    plan = _v19_scoring_plan(manifest)
    adapters = {"t7_v15": plan["t7"], "l10_v15": plan["l10"]}
    split = use_r316_s2p and f"{_R316_S2P}/fold0.pt" in manifest["files"]
    features = _fm_features(manifest, plan, split)
    needed = set(active) | {features[k][0] for k in requested & features.keys()}
    if not needed:
        return {}
    _v18_check(needed <= {v[0] for v in features.values()}, "Missing FM adapter")
    import torch
    from rdkit import Chem
    dev = torch.device(device)
    read_opts = {} if deadline_ts is None else dict(deadline_ts=deadline_ts)
    if enable_s2p_prefix_cache:
        read_opts["enable_s2p_prefix_cache"] = True
    if bases is None:
        bases = _fm_bases() if needed == _V18_FM_WEIGHTS.keys() else _fm_bases(active_fms=needed)
    if "t7_v15" in bases and needed & {"r316_soup50", "t7_v15"}:
        os.environ["CASMI_TEACHER"] = str(bases["t7_v15"])
        os.environ["CASMI_TEACHER_DTYPE"] = "fp16"
    joint, sl, t2, load = _fm_import_pm9()
    vocab = json.loads(Path(bases["vocab"]).read_text(encoding="utf-8"))
    corpora = {False: (queries, *_fm_corpus(queries, vocab, load))}
    if (active and score_p2s and fm_p2s_tta) or any(features[k][2] for k in requested & features.keys()):
        qtof = [dict(q, specs=[dict(scan, instrument_type="QTOF") for scan in q["specs"]])
                for q in queries]
        corpora[True] = (qtof, *_fm_corpus(qtof, vocab, load))
    texts = {}
    for sm in sorted({s for q in queries for s in q["smis"]}):
        mol = Chem.MolFromSmiles(sm)
        flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None
        text = sl.structure_text(flat, "smiles:formula") if flat else None
        texts[sm] = (text, sl.neutral_mass_of(text) if text else None)
    out = {}
    for name in _V18_FM_WEIGHTS:
        if name not in needed:
            continue
        if deadline_ts is not None:
            _v18_budget(deadline_ts)
        scheme1 = name != "r316_soup50"
        primary = adapters.get(name, name)
        s_adapter = _R316_S2P if split and not scheme1 else primary
        p_adapter = s_adapter if r316_s2p_both else primary
        # Work out which directions share one merged model. A second adapter
        # never inherits a delta or an FP16 conversion from the first.
        jobs = {}
        values = {}
        for adapter in dict.fromkeys((primary, s_adapter)):
            for is_qtof in corpora:
                directions = {}
                for i, (direction, selected) in enumerate((("P2S", p_adapter), ("S2P", s_adapter))):
                    key = _fm_column(manifest, name, adapter, is_qtof, direction)
                    serving = (name in active and (score_p2s, score_s2p)[i] and adapter == selected
                               and (not is_qtof or (i == 0 and fm_p2s_tta)))
                    if serving or key in requested:
                        directions[i] = key
                        values[key] = []
                if directions:
                    jobs.setdefault(adapter, {})[is_qtof] = directions
        state = _fm_load_base(bases[name])
        cfg, args = state["config"], state.get("args") or {}
        for pos, (adapter, passes) in enumerate(jobs.items(), start=1):
            if deadline_ts is not None:
                _v18_budget(deadline_ts)
            model = _fm_build(sl, cfg).float().eval()
            model.load_state_dict(state["model"], strict=True)
            if pos == len(jobs):
                del state
            _fm_merge(model.to(dev), assets_dir, adapter)
            # V6 keeps FP32 residuals and normalization, with FP16 projections.
            if dev.type == "cuda":
                for layer in model.modules():
                    if isinstance(layer, torch.nn.Linear):
                        layer.half()
                del layer
            counts = [0, 0]
            for is_qtof, directions in passes.items():
                items, corpus, index = corpora[is_qtof]
                for start in range(0, len(items), 16):
                    if deadline_ts is not None:
                        _v18_budget(deadline_ts)
                    group = items[start:start + 16]
                    pairs = _fm_encode(group, corpus, index, vocab, joint, sl, t2, scheme1,
                                       cfg, args, texts, 0 in directions, 1 in directions)
                    with torch.inference_mode():
                        for i, key in directions.items():
                            rows, owners = pairs[i]
                            direction = ("P2S", "S2P")[i]
                            scores = _fm_read(f"{adapter}-{direction}", model, rows, scheme1,
                                              dev, sl, t2, **read_opts)
                            values[key].extend(_fm_reduce(group, owners, scores, scheme1))
                            counts[i] += len(rows)
                    del pairs, rows, owners
            print(f"[V21 {dev}] {adapter} P2S={counts[0]} S2P={counts[1]}", flush=True)
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        if meta_columns is not None:
            meta_columns.update(values)
        if name not in active:
            continue
        p2s = values[_fm_column(manifest, name, p_adapter, False, "P2S")] if score_p2s else [None] * len(queries)
        s2p = values[_fm_column(manifest, name, s_adapter, False, "S2P")] if score_s2p else [None] * len(queries)
        if score_p2s and fm_p2s_tta:
            alt = values[_fm_column(manifest, name, p_adapter, True, "P2S")]
            # Each instrument has its own matched-scan reduction and DB medians.
            p2s = [.5 * (a + b) for a, b in zip(p2s, alt, strict=True)]
        out[name] = list(zip(p2s, s2p, strict=True))
    return out


_V18_GEN_NAMES = ("nps_v18gen", "l11_v16gen")


class V18GenerationSkipped(RuntimeError):
    """The pristine stage already scored the exact beams returned on fallback."""


def _v18_gen_merge_job():
    """Child process. A timed-out CPU merge must stop before decoding starts."""
    job = json.load(sys.stdin)
    paths = {key: Path(value) for key, value in job["paths"].items()}
    paths["beam_specs"] = [(k, Path(p)) for k, p in job["beam_specs"]]
    result = prepare_gen_checkpoints(Path(job["assets"]), Path(job["ckpts"]), paths)
    Path(job["result"]).write_text(json.dumps(result, default=str), encoding="utf-8")


def _v18_timed_merge(assets, ckpts, paths, src_dir, work, stop):
    ckpts.mkdir(parents=True, exist_ok=True)
    result = work / "gen_specs.json"
    job = {
        "paths": {k: paths[k] for k in ("vocab_p", "ws_py", "r316_ck", "tchr_ck") if k in paths},
        "beam_specs": paths["beam_specs"],
        "assets": assets, "ckpts": ckpts, "result": result,
    }
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).resolve().parent), str(src_dir),
                                        env.get("PYTHONPATH", "")))
    cmd = [sys.executable, "-B", "-c",
           "import sys; sys.path.insert(0, sys.argv[1]); "
           "from v18_supergraft_overlay import _v18_gen_merge_job; _v18_gen_merge_job()",
           str(Path(__file__).resolve().parent)]
    remaining = stop - time.time()
    if remaining <= 0:
        raise TimeoutError("no merge budget")
    subprocess.run(cmd, env=env, input=json.dumps(job, default=str), text=True,
                   capture_output=True, check=True, timeout=remaining)
    specs = [(n, Path(p)) for n, p in json.loads(result.read_text(encoding="utf-8"))]
    if tuple(n for n, _ in specs) != _V18_GEN_NAMES or not all(
        p.is_file() and p.stat().st_size and p.resolve().is_relative_to(ckpts.resolve())
        for _, p in specs
    ):
        raise ValueError("incomplete generator merge")
    return specs


def _v18_full_beam_pools(work, extra):
    # pm9 write_structures.py defaults --keep to 64 even for 128 beams.
    # In --write-only mode pool.smiles preserves the complete writing order.
    for name in _V18_GEN_NAMES:
        if name not in extra:
            raise ValueError("missing extra generator")
        for gpu in (0, 1):
            file = work / f"optb_beam_{name}_g{gpu}.json"
            if not file.is_file():
                continue
            records = json.loads(file.read_text(encoding="utf-8"))["molecules"]
            for mid, row in records.items():
                pool = row.get("pool", {}).get("smiles")
                if pool is None:
                    if row.get("written", 0) > len(extra[name][mid]):
                        raise ValueError("truncated generator output without its full pool")
                    continue
                ranked = extra[name][mid]
                if (not isinstance(pool, list) or row.get("written", len(pool)) != len(pool)
                        or ranked != pool[:len(ranked)]
                        or not all(isinstance(s, str) and s.strip() for s in pool)):
                    raise ValueError("inconsistent generator pool")
                extra[name][mid] = pool[:128]


def _v18_regio_worker(conn):
    """One CPU worker per stage. A native RDKit stall must not block Option B."""
    import regio_local_search_v19 as regio

    if Path(regio.__file__).resolve().parent != Path(__file__).resolve().parent:
        raise ImportError("Unexpected regio runtime")
    if not regio._index():
        raise ValueError("Missing regio T1000 index")
    with conn:
        conn.send("ready")
        while (job := conn.recv()) is not None:
            seeds, pool_keys = job
            try:
                rows = regio.search_query(seeds[:3], pool_keys, max_per_seed=16,
                                          max_total_per_query=32)
                conn.send(([row["smiles"] for row in rows], None))
            except Exception as exc:
                conn.send(([], type(exc).__name__))


def _v18_regio_beams(context, streams, stop, receipt, *, max_wall_s=10.):
    """Bound startup, parent T1000 work, search, IPC and teardown together."""
    import multiprocessing as mp
    import threading
    from concurrent.futures import Future, InvalidStateError, TimeoutError as WaitTimeout

    started = time.monotonic()
    stop_mono = started + _v18_budget(stop)
    query_deadline = started
    ctx = mp.get_context("spawn")
    session = None
    results, failures = {}, {}

    def reap(pipe, worker, deadline):
        if worker.is_alive():
            worker.kill()
        worker.join(timeout=max(0., deadline - time.monotonic()))
        if not worker.is_alive():
            worker.close()
        pipe.close()

    def shutdown():
        nonlocal session
        if session is not None and not session.cancel():
            reap(*session.result(timeout=0.), query_deadline)
        session = None

    def exchange(handle, mid, seeds, base_keys, key_fn, deadline, reply):
        # key_fn can be a parent-only cache closure. Run it and blocking pipe
        # operations off the caller thread. A late result has no next consumer.
        def remaining():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Regio query deadline")
            return left

        try:
            if not handle.done():
                pipe, child = ctx.Pipe()
                worker = ctx.Process(target=_v18_regio_worker, args=(child,), daemon=True)
                try:
                    worker.start()
                except Exception:
                    pipe.close()
                    raise
                finally:
                    child.close()
                try:
                    handle.set_result((pipe, worker))
                except InvalidStateError:
                    # Startup itself overran. The caller cancelled the handoff.
                    reap(pipe, worker, deadline)
                    return
                if not pipe.poll(remaining()) or pipe.recv() != "ready":
                    raise TimeoutError("Regio worker startup")
            else:
                pipe, _ = handle.result(timeout=0.)
            remaining()
            pool = set(base_keys)
            for stream in streams.values():
                for smi in stream.get(mid, ()):
                    remaining()
                    key = str(key_fn(smi) or "").strip().upper()[:14]
                    if key:
                        pool.add(key)
            remaining()
            pipe.send((seeds, pool))
            if not pipe.poll(remaining()):
                raise TimeoutError("Regio query deadline")
            response = pipe.recv()
            remaining()
            reply.set_result(response)
        except Exception as exc:
            reply.set_exception(exc)

    try:
        for mid, seeds in context["seeds"].items():
            now = time.monotonic()
            query_deadline = min(now + max_wall_s, stop_mono)
            # Hold back a small part of this same budget to kill and reap a stall.
            cleanup_s = min(.25, (query_deadline - now) * .2)
            results[mid] = []
            try:
                if not math.isfinite(query_deadline) or query_deadline <= now:
                    raise TimeoutError("Regio query deadline")
                if session is None:
                    session = Future()
                reply = Future()
                args = (session, mid, seeds, context["base_keys"][mid],
                        context["key_fn"], query_deadline, reply)
                threading.Thread(target=exchange, args=args, daemon=True).start()
                try:
                    left = query_deadline - time.monotonic() - cleanup_s
                    response = reply.result(timeout=max(0., left))
                except WaitTimeout:
                    raise TimeoutError("Regio query deadline") from None
                if len(results) == len(context["seeds"]):
                    shutdown()
                if time.monotonic() >= query_deadline:
                    raise TimeoutError("Regio query deadline")
                results[mid], error = response
                if error:
                    failures[mid] = error
            except Exception as exc:
                failures[mid] = type(exc).__name__
                shutdown()
        receipt.update(regio_failed=failures, regio_mols=len(results) - len(failures),
                       regio_mols_with_candidates=sum(bool(v) for v in results.values()))
        _v18_budget(stop)
        if not results or len(failures) == len(results):
            raise ValueError("No successful regio searches")
        return results
    finally:
        shutdown()
        receipt["regio_elapsed_s"] = time.monotonic() - started


def install_generation_hook(v11b_mod, assets_dir, sources_path, deadline, *,
                            enable_extra=True, timeout_s=1800, enable_regio=False,
                            max_wall_s=10.,
                            ckpt_dir="/tmp/v18_optb_gen_ckpts"):
    """Wrap the original joint decoder and observe its RRF keys without altering them.

    The default notebook merges all streams before RRF. The legacy two-pass
    mode alone reuses the original NPS and L10 beams on the same Option B cache.
    """
    generate = v11b_mod.generate_optb_beams_2gpu
    dedup = v11b_mod.dedup_and_rrf_new_beams
    stage = v11b_mod.run_zerodilute_optb_stage
    sources_path = Path(sources_path)
    receipt = {"enable_extra": bool(enable_extra), "status": "pending",
               "skip_repeat_on_failure": False, "n_passes": 0, "regio_mols": 0,
               "regio_candidates_added": 0, "regio_elapsed_s": 0.}
    sources = {}
    joint_rrf = {}
    cache = {}
    context = {}

    def save_sources():
        data = {mid: {k: sorted(names) for k, names in by_key.items()}
                for mid, by_key in sources.items()}
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        _atomic_bytes(sources_path, encoded)
        receipt["sources_sha256"] = hashlib.sha256(encoded).hexdigest()

    @functools.wraps(stage)
    def stage_with_sources(cfg, unlocked, optb_base_cache, **kwargs):
        sources.clear()
        joint_rrf.clear()
        for key in ("sources_failed", "sources_sha256", "rrf_capture_failed"):
            receipt.pop(key, None)
        context.update(paths=kwargs.get("optb_paths") or {}, seeds={}, base_keys={},
                       key_fn=kwargs["key_fn"], identity=(id(optb_base_cache), tuple(unlocked)))
        receipt["n_passes"] += 1
        receipt["status"] = "pending"
        key_fn = kwargs["key_fn"]
        for m in unlocked:
            if m not in optb_base_cache:
                continue
            bc = optb_base_cache[m]
            flags = bc["base_feat_d"]
            src = sources[str(m)] = {}
            if enable_regio:
                # rep_smis is in pool insertion order. V11a already ranked and
                # metric-deduplicated its predictions before calling Option B.
                ranked = (kwargs.get("base_unlocked_out_by_m", {}).get(m)
                          or kwargs.get("sub_v4_map", {}).get(m) or bc["rep_smis"])
                context["seeds"][str(m)] = list(ranked[:3])
            for i, smi in enumerate(bc["rep_smis"]):
                vk = str(key_fn(smi) or "").strip().upper()[:14]
                if vk:
                    src.setdefault(vk, set()).update(
                        name for name in ("l11", "big") if flags["in_" + name][i] > 0.5
                    )
            if enable_regio:
                context["base_keys"][str(m)] = set(src).union(bc.get("base_v13_keys", ()))
        try:
            return stage(cfg, unlocked, optb_base_cache, **kwargs)
        finally:
            # Release the V11a key cache and pool copies before Cell 5.
            context.clear()

    @functools.wraps(dedup)
    def dedup_with_sources(beams_by_model, base_v13_by_mol, key_fn, *, rrf_k=6.0):
        if (receipt["skip_repeat_on_failure"] and receipt["status"] == "fallback"
                and receipt["reused_beams"]):
            raise V18GenerationSkipped("reused beams already scored")
        # The original RRF function iterates .items() and rejects base keys.
        # Observe key_fn before rejection to retain overlap with long11/big.
        keys = {}

        def remember(smi):
            key = key_fn(smi)
            keys[smi] = str(key or "").strip().upper()[:14]
            return key

        ranked = dedup(beams_by_model, base_v13_by_mol, remember, rrf_k=rrf_k)
        # Keep WS42's public writer name. V19 observes only this normalized result.
        if "regio_v19" in beams_by_model:
            for rows in ranked.values():
                for row in rows:
                    row["sources"] = ["regio" if s == "regio_v19" else s for s in row["sources"]]
        for name, by_mid in beams_by_model.items():
            for mid, beams in by_mid.items():
                if not beams:
                    continue
                src = sources.setdefault(str(mid), {})
                for smi in beams:
                    if keys.get(smi):
                        src.setdefault(keys[smi], set()).add("regio" if name == "regio_v19" else name)
        if rrf_k == 6.0:
            try:
                joint_rrf.clear()
                for mid, rows in ranked.items():
                    # v11b emits this empty placeholder for an unused LPT shard.
                    if mid == "molecules" and not rows and mid not in base_v13_by_mol:
                        continue
                    joint_rrf[str(mid)] = [copy.deepcopy(r) for r in rows
                                           if r["rk_rrf"] <= 24 or "regio" in r["sources"]]
            except Exception as exc:
                joint_rrf.clear()
                receipt["rrf_capture_failed"] = type(exc).__name__
        try:
            save_sources()
            # A later per-acquisition pass may add sources, never ranks or representatives.
            for mid, rows in joint_rrf.items():
                for row in rows:
                    row["sources"] = sorted(sources[mid][row["v13_key"]])
        except Exception as exc:
            # v11c treats any escaping exception as a reason to discard the
            # entire original Option B stage. Keep that result independently.
            receipt["sources_failed"] = True
            print(f"[v18] WARNING provenance unavailable ({type(exc).__name__})", flush=True)
        return ranked

    @functools.wraps(generate)
    def generate_augmented(beam_specs, vocab_p, ws_py, src_dir, q0, q1, n_gpus, work_dir, **kwargs):
        args = (beam_specs, vocab_p, ws_py, src_dir, q0, q1, n_gpus, work_dir)
        if kwargs.get("mode", "joint") != "joint":
            return generate(*args, **kwargs)
        # A second stage call re-creates the same LPT shards in the same paths.
        # Use a one-shot cache scoped to these inputs, never to a later run.
        token = (context.get("identity"), tuple(beam_specs), args[1:],
                 kwargs.get("beams", 64), kwargs.get("group", 4))
        if not receipt["enable_extra"]:
            base = generate(*args, **kwargs)
            cache.update(token=token, base=base)
            receipt.update(status="base_only", reused_beams=False)
            return base
        reuse = token == cache.get("token")
        base = cache["base"] if reuse else generate(*args, **kwargs)
        cache.clear()
        receipt["reused_beams"] = reuse
        started = time.time()
        try:
            # Reserve time for Option B scoring and Cell 5 even after a timeout.
            limit = min(t for t in (deadline, kwargs.get("deadline_ts"), started + 2 * timeout_s)
                        if t is not None)
            stop = started + 0.5 * (limit - started)
            if stop <= started:
                raise TimeoutError("no extra beam budget")
            paths = dict(context.get("paths", {}), beam_specs=beam_specs,
                         vocab_p=vocab_p, ws_py=ws_py)
            with tempfile.TemporaryDirectory(prefix="v18_decode_", dir=work_dir) as tmp:
                specs = _v18_timed_merge(assets_dir, Path(ckpt_dir), paths, src_dir, Path(tmp), stop)
                if time.time() >= stop:
                    raise TimeoutError("merge deadline")
                extra = generate(specs, vocab_p, ws_py, src_dir, q0, q1, n_gpus, Path(tmp),
                                 beams=128, group=4, mode="joint", deadline_ts=stop)
                _v18_full_beam_pools(Path(tmp), extra)
            if time.time() >= stop:
                raise TimeoutError("decoder deadline")
            if set(extra) != set(_V18_GEN_NAMES) or set(extra).intersection(base):
                raise ValueError("unexpected generator streams")
            # An empty LPT shard in v11b can yield a dummy 'molecules': [].
            expected = set(sources) or {m for rows in base.values() for m in rows if m != "molecules"}
            for name, rows in extra.items():
                if "molecules" not in expected and rows.get("molecules") == []:
                    rows.pop("molecules")
                if set(rows) != expected or not any(rows.values()):
                    raise ValueError(f"incomplete {name} output")
            if enable_regio:
                extra["regio_v19"] = _v18_regio_beams(
                    context, {**base, **extra}, stop, receipt, max_wall_s=max_wall_s)
                # Keep precisely NPS + L10 for a failed query, without losing
                # successful enrichments for any other molecule.
                for mid in receipt["regio_failed"]:
                    for name in _V18_GEN_NAMES:
                        extra[name][mid] = []
                receipt["regio_candidates_added"] = sum(map(len, extra["regio_v19"].values()))
            receipt.update(status="applied", beams={k: sum(map(len, v.values())) for k, v in extra.items()})
            return {**base, **extra}
        except Exception as exc:
            receipt.update(status="fallback", error=type(exc).__name__)
            print(f"[v18] WARNING extra generation failed ({type(exc).__name__}). "
                  "Keeping original Option B beams.", flush=True)
            return base
        finally:
            receipt["elapsed_s"] = round(time.time() - started, 3)

    stage_with_sources._v19_rrf = joint_rrf
    v11b_mod.run_zerodilute_optb_stage = stage_with_sources
    v11b_mod.generate_optb_beams_2gpu = generate_augmented
    v11b_mod.dedup_and_rrf_new_beams = dedup_with_sources
    return receipt


def _v18_snapshot(frame_vars):
    # At the R1 call both mixtures and all per-arm probabilities still exist.
    # Copy values only. Keeping the frame would retain the entire GPU pipeline.
    m = frame_vars["m"]
    smis = list(frame_vars["base_smis"]) + list(frame_vars["new_smis"])
    key_fn = frame_vars["key_fn"]
    ertl = frame_vars["ertl_map"]
    arms = []
    for weight, diag in frame_vars["arm_diags_for_r1"]:
        if diag["routing_mode"] != "R0":
            raise ValueError("Unexpected Option B routing")
        p2 = np.asarray(diag["p2_full"], dtype=np.float64)
        p3 = np.asarray(diag["p3_full"], dtype=np.float64)
        if p2.shape != (len(smis),) or p2.shape != p3.shape:
            raise ValueError("Option B probability length mismatch")
        if np.any(p2[len(frame_vars["base_smis"]):] != 0):
            raise ValueError("Nonzero C2 probability on appended beams")
        # v11e2 gives some *original* non-DB beams C2 mass. Retain it verbatim.
        arms.append((float(weight), dict(p2_full=p2.tolist(), p3_full=p3.tolist(),
                                        p_gate=float(diag["p_gate"]))))
    if len(arms) != 3 or abs(sum(w for w, _ in arms) - 1.0) > 1e-6:
        raise ValueError("Incomplete three-arm Option B mixture")
    params = tuple(float(frame_vars[k]) for k in
                   ("eff_gate_shift", "optb_selective_r1_delta", "ertl_alpha", "ertl_clip"))
    if not np.allclose(params, (0.85, math.log(2.0), 0.10, 4.0), rtol=0, atol=1e-10):
        raise ValueError("Unexpected v11e2 gate, selective R1 or Ertl settings")
    return {
        "all_smis": smis,
        "v13_keys": [str(key_fn(s) or "").strip().upper()[:14] for s in smis],
        "base_n": len(frame_vars["base_smis"]),
        "in_db_full": np.asarray(frame_vars["in_db_full"], dtype=bool).copy(),
        "arm_diags": arms,
        "final_sc": np.asarray(frame_vars["final_sc"], dtype=np.float64).copy(),
        "ch_sc": np.asarray(frame_vars["ch_sc"], dtype=np.float64).copy(),
        "gate_shift": params[0], "selective_r1_delta": params[1],
        "ertl_alpha": params[2], "ertl_clip": params[3],
        "ertl_map": {s: float(ertl.get(s, 0.0)) for s in smis},
        "sub_v4_list": list(frame_vars["sub_v4_map"][m]),
        "sub_his_list": list(frame_vars["sub_his_map"].get(m, ())),
    }


def _v21_slate_sources(ctx, slate):
    """Match WS56 provenance, which WS57 uses to mask each FM's own candidates."""
    n = slate["base_n"]
    sources = [set() for _ in range(n)]
    for name, col in (("his", "in_db"), ("l11", "in_l11"), ("big", "in_big")):
        flags = np.asarray(ctx["bc"]["base_feat_d"][col])
        _v18_check(flags.shape == (n,) and np.isin(flags, (0, 1)).all(), f"Invalid {col} flags")
        for i in np.flatnonzero(flags):
            sources[i].add(name)
    # Base hits rejected by RRF do not change the owner of a base candidate.
    added = ctx["new_recs"]
    _v18_check([r["smiles"] for r in added] == slate["all_smis"][n:], "Option B source order changed")
    sources.extend(set(r["sources"]) for r in added)
    _v18_check(all(sources) and np.array_equal(slate["in_db_full"], ["his" in s for s in sources]),
               "Missing or inconsistent slate provenance")
    return [sorted(names) for names in sources]


def _v18_finish_capture(captures, v11c, key_fn, options, result, slate_path):
    rows, keep1_stats = result
    if (not captures or not keep1_stats.get("extlib_r2_active")
            or keep1_stats.get("npx_active") or keep1_stats.get("ertl_np_active")
            or not keep1_stats.get("keep1_r1_invariance_ok")):
        raise ValueError("Missing Option B or unexpected KEEP1 configuration")
    first, last = captures[0], captures[-1]
    if first["unlocked"] != last["unlocked"] or set(rows) != set(first["unlocked"]):
        raise ValueError("Unlocked roster changed between Option B and KEEP1")
    cfg = options.get("extlib_cfg") or {}
    hit_opts = {k: cfg[k] for k in ("cos_min", "cos_max", "min_peaks", "same_adduct_only",
                                     "min_ent", "min_margin", "use_eff_cos") if k in cfg}
    hits = options["extlib_hits_by_mol"]
    for mid, pristine_row in rows.items():
        qres = hits.get(mid)
        hit = v11c.select_extlib_r2_hit(qres, **hit_opts) if qres and len(pristine_row) >= 2 else None
        for capture in captures:
            slate = capture["slates"][mid]
            before = slate["pre_extlib_out_smis"]
            after, _ = v11c.apply_keep1_extlib_r2_hedge(before, hit, key_fn, tgt_len=len(before))
            if capture is first and after != pristine_row:
                raise ValueError("ExtLib replay differs from the pristine Cell 4 output")
            slate.update(extlib_r2=hit, base_v11e2_out_smis=list(pristine_row),
                         expanded_v11e2_out_smis=after)
    payload = dict(last, keep1_stats=dict(keep1_stats), pristine_slates=first["slates"],
                   pristine_optb_stats=first["optb_stats"])
    _atomic_bytes(slate_path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"[v18] Captured {len(rows)} unlocked slates in {len(captures)} Option B pass(es)", flush=True)


def install_capture_hook(v11b_mod, slate_path="/kaggle/tmp/v18_unlocked_slates.pkl", *,
                         generation=None):
    """Return successful passes in call order. Keep Cell 4 independent of capture errors."""
    path = Path(slate_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    v11c = v11b_mod.v11c
    original_r1 = v11b_mod.apply_selective_r1_order
    original_stage = v11b_mod.run_zerodilute_optb_stage
    original_post = v11c.apply_v11_keep1_postprocess
    capture_only = bool(generation and generation.get("capture_only"))
    sources_path = path.with_name("v18_optb_gen_sources.json")
    if capture_only:
        sources_path.unlink(missing_ok=True)
    captures = []
    active = None

    @functools.wraps(original_r1)
    def observe_r1(*args, **kwargs):
        result = original_r1(*args, **kwargs)
        if active is not None:
            try:
                # Read the caller once per query. No tracing or source edits.
                ctx = sys._getframe(1).f_locals
                snapshot = _v18_snapshot(ctx)
                if capture_only or generation is None:
                    snapshot["sources"] = _v21_slate_sources(ctx, snapshot)
                active[ctx["m"]] = snapshot
            except Exception as exc:
                print(f"[v18] R1 capture failed ({type(exc).__name__})", flush=True)
        return result

    @functools.wraps(original_stage)
    def observe_stage(cfg, unlocked, optb_base_cache, **kwargs):
        nonlocal active
        slates = {}
        active = slates
        try:
            result = original_stage(cfg, unlocked, optb_base_cache, **kwargs)
        finally:
            active = None
        try:
            rows, stats = result
            if (stats.get("optb_status") != "applied" or not stats.get("optb_ertl_active")
                    or not stats.get("optb_ertl_r1_invariance_ok")
                    or stats.get("optb_max_base_feat_diff") != 0
                    or stats.get("optb_max_p2_new") != 0
                    or list(slates) != list(unlocked) or set(rows) != set(slates)):
                raise ValueError("Incomplete or invalid Option B pass")
            for mid, row in rows.items():
                slates[mid]["pre_extlib_out_smis"] = list(row)
            capture = dict(unlocked=list(unlocked), slates=slates, optb_stats=dict(stats))
            if capture_only:
                sources = {mid: dict(zip(s["v13_keys"], s["sources"], strict=True))
                           for mid, s in slates.items()}
                raw = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("utf-8")
                _atomic_bytes(sources_path, raw)
                digest = hashlib.sha256(raw).hexdigest()
                generation.update(status="base_only", sources_sha256=digest)
                capture.update(capture_only=True, n_passes=generation["n_passes"],
                               sources_sha256=digest)
            elif generation and generation.get("single_pass_optb"):
                joint = getattr(original_stage, "_v19_rrf", {})
                if (generation.get("n_passes") == 1 and not generation.get("sources_failed")
                        and not generation.get("rrf_capture_failed") and set(joint) == set(slates)
                        and generation.get("sources_sha256")):
                    capture.update(rrf_rows=copy.deepcopy(joint), n_passes=1,
                                   sources_sha256=generation["sources_sha256"])
            captures.append(capture)
        except Exception as exc:
            print(f"[v18] Option B capture rejected ({type(exc).__name__})", flush=True)
        return result

    @functools.wraps(original_post)
    def observe_post(out_smis_by_mol, key_fn, **kwargs):
        result = original_post(out_smis_by_mol, key_fn, **kwargs)
        try:
            _v18_finish_capture(captures, v11c, key_fn, kwargs, result, path)
            if capture_only or (generation and generation.get("single_pass_optb")):
                generation["capture_sha256"] = _v18_sha256(path)
        except Exception as exc:
            print(f"[v18] KEEP1 capture rejected ({type(exc).__name__})", flush=True)
        return result

    v11b_mod.apply_selective_r1_order = observe_r1
    v11b_mod.run_zerodilute_optb_stage = observe_stage
    v11c.apply_v11_keep1_postprocess = observe_post
    return captures


def replay_v18_order(slate, final_sc, ch_sc, v11b_mod):
    """Apply v11e2 selective R1, KEEP1 Ertl, metric deduplication and the original R2 hedge."""
    smis = slate["all_smis"]
    final_sc = np.asarray(final_sc, dtype=np.float64)
    db = slate["in_db_full"]
    subset = slate.get("clamp_active")
    if subset is not None:
        final_sc = slate["clamp_final_sc"][subset]
        ch_sc = slate["clamp_ch_sc"][subset]
        db = np.asarray(db)[subset]
        pool = [smis[i] for i in subset]
    else:
        pool = smis
    order, _ = v11b_mod.apply_selective_r1_order(
        final_sc, ch_sc, db, is_locked=False)
    r1 = int(order[0])
    order, _ = v11b_mod.apply_keep1_ertl_logp_order(
        order, final_sc, pool, slate["ertl_map"], alpha=slate["ertl_alpha"],
        clip_val=slate["ertl_clip"])
    if subset is not None:
        _v18_check(order[0] == r1, "KEEP1 changed active rank 1")
        slots = slate["clamp_order"].copy()
        slots[np.isin(slots, subset)] = subset[order]
        order, r1 = slots, int(slots[0])
    ranked = [smis[int(i)] for i in order]
    output, seen = [], set()
    for smi in ranked + slate["sub_v4_list"] + slate["sub_his_list"]:
        key = t1000_key(smi) if smi and ";" not in smi else ""
        if key and key not in seen:
            output.append(smi)
            seen.add(key)
            if len(output) == 25:
                break
    if len(output) != 25 or output[0] != smis[r1]:
        raise ValueError("Cannot form a unique 25-SMILES row preserving rank 1")
    row, _ = v11b_mod.v11c.apply_keep1_extlib_r2_hedge(
        output, slate["extlib_r2"], t1000_key, tgt_len=25)
    if row[0] != smis[r1]:
        raise ValueError("ExtLib changed rank 1")
    if subset is not None:
        # A hedge or a gap left by a duplicate must not promote a tail key.
        active = {t1000_key(smis[i]) for i in subset}
        constrained = [t1000_key(smis[i]) for i in order[:25]]
        def respects_slots(seq):
            return all(key in active if old in active else key == old
                       for old, key in zip(constrained, map(t1000_key, seq), strict=True))
        if not respects_slots(row):
            row = output  # ExtLib may insert an unscored key at R2.
        _v18_check(respects_slots(row), "Clamp would move an unscored key")
    return row


# MIST15 uses V6's live instrument field. The derived "inst" field may be QTOF
# for a timsTOF spectrum and must never override instrument_type.
def _mist_instrument_class(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    s = text.lower().replace("-", "").replace(" ", "")
    if "tims" in s:
        return 1
    if any(name in s for name in ("orbitrap", "qft", "itft", "exactive", "fticr")):
        return 2
    if "tof" in s:
        return 3
    if any(name in s for name in ("qqq", "esiqq", "triple")):
        return 4
    if "iontrap" in s or s.endswith("it") or "esiit" in s:
        return 5
    return 7  # PM9 class 6 maps to MIST class 7.


_MIST_PACK_IDS = {adduct: i for i, adduct in enumerate((
    "[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+",
    "[M-2H2O+H]+", "[M]+", "[M+2H]2+", "[2M+H]+", "[2M+Na]+",
    "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+C2H4O2-H]-",
    "[M-H2O-H]-", "[M-CO2-H]-", "[M-2H]2-", "[2M-H]-", "[M+CH4O+H]+",
    "[M+C2H3N+H]+", "[M+Na-2H]-", "[2M+CH2O2-H]-",
))}


def _mist_scans(specs):
    """Select four nonempty scans per polarity from the calibrated V6 spectra."""
    import numpy as np
    from v15_subform_utils import DIMER_PACK_ADDUCT_IDS, map_adduct_to_a14

    scans = []
    for s in specs:
        mz = np.asarray(s["mz"], dtype=np.float64)
        it = np.asarray(s["it"], dtype=np.float64)
        pmz = float(s["prec_mz"])
        if not mz.size or not it.size or not np.isfinite(pmz) or pmz <= 10.0:
            continue
        mode = int(int(s["mode"]) > 0)
        adduct = str(s.get("adduct") or "").strip() or ("[M+H]+" if mode else "[M-H]-")
        aid = _MIST_PACK_IDS.get(adduct, 0 if mode else 10)
        iid = _mist_instrument_class(s.get("instrument_type", s.get("inst", "")))
        ce = s.get("ce_ev")
        ce = float(ce) if ce is not None and 0 <= float(ce) <= 300 else -1.0
        scans.append(dict(mz=mz, it=it, prec_mz=pmz, mode=mode, adduct=adduct,
                          aid=aid, inst_id=iid, ce_ev=ce))
    mono = [s for s in scans if s["aid"] not in DIMER_PACK_ADDUCT_IDS]
    chosen = []
    for mode in (1, 0):
        chosen.extend([s for s in (mono or scans) if s["mode"] == mode][:4])
    for s in chosen:
        a = map_adduct_to_a14(s["adduct"], s["aid"], s["mode"], allow_dimer_fallback=not mono)
        s["adduct14"] = a if a >= 0 else (0 if s["mode"] else 7)
    return chosen


def _mist_batch(scans, elem, grid, device):
    import numpy as np
    import torch
    from v15_subform_utils import assign_spectrum_subforms_v15

    arrays = [assign_spectrum_subforms_v15(
        s["mz"], s["it"], s["prec_mz"], elem, grid, s["adduct14"], max_tokens=48
    )[:6] for s in scans]
    names = ("peak_forms", "peak_ints", "peak_types", "peak_ppm", "peak_mz", "peak_nl")
    batch = {name: torch.from_numpy(np.stack(values)).to(device)
             for name, values in zip(names, zip(*arrays))}
    for name in ("adduct14", "mode", "inst_id", "ce_ev"):
        dtype = torch.float32 if name == "ce_ev" else torch.long
        batch[name] = torch.tensor([s[name] for s in scans], dtype=dtype, device=device)
    return batch


def _mist_ensemble(scores, in_db):
    """V6 m15_ens uses three DB-referenced z scores before the final Cell 5 z score."""
    import numpy as np
    scores = np.asarray(scores, dtype=np.float64)
    in_db = np.asarray(in_db, dtype=bool)
    out = np.zeros(len(in_db), dtype=np.float64)
    for x, weight in zip(scores, (0.40, 0.35, 0.25)):
        ref = x[in_db & np.isfinite(x)]
        if len(ref) >= 2 and ref.std() > 1e-6:
            out += weight * np.clip((x - ref.mean()) / ref.std(), -4.5, 4.5)
    return np.where(np.isfinite(scores).all(axis=0), out, np.nan).astype(np.float32)


def _mist_load_fold(path, fold, device):
    import torch
    from v15_subform_utils import CleanMISTHardIsoV15, FP_V1_DIM, M4K_DIM

    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("fold") != fold:
        raise ValueError(f"Unexpected MIST15 fold in {path}")
    model = CleanMISTHardIsoV15(**ck["cfg"])
    state = ck["state_dict"]
    for key, param in model.state_dict().items():
        # The V6 export keeps the small attention biases and pool gate in FP16.
        if param.ndim == 2 and param.numel() > 768 and not (
            isinstance(state[key], dict) and state[key].get("__q8__")
        ):
            raise ValueError(f"Expected Q8 MIST15 tensor {key} in fold {fold}")
    model.load_state_dict({k: dequant_q8(v) for k, v in state.items()}, strict=True)
    priors = []
    for key, n in (("q_m4k", M4K_DIM), ("q_v1", FP_V1_DIM)):
        prior = ck[key].float()
        if prior.shape != (n,) or not ((prior > 0) & (prior < 1)).all():
            raise ValueError(f"Invalid {key} in MIST15 fold {fold}")
        priors.append(prior.to(device))
    return model.eval().to(device), *priors


def _mist_pb(bits, prob, prior):
    import torch
    offset = torch.log(1.0 - prob) - torch.log(1.0 - prior)
    weights = (torch.log(prob) - torch.log(prior)) - offset
    return bits @ weights + offset.sum()


def score_mist(queries, paths, device, *, mist_tta_inst_ids: tuple[int, ...] = (2, 3),
               extra_inst_ids=(), instrument_scores=None):
    """Run one five-fold MIST ensemble and preserve query order."""
    from functools import lru_cache
    import numpy as np
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from v15_subform_utils import (
        CleanFPv1Generator, FP_V1_DIM, M4K_DIM, _make_bit_lut,
        parse_formula_elem12, prepare_formula_subgrid_v15,
    )

    if len(paths) != 5:
        raise ValueError("MIST requires five ordered folds")
    if not queries:
        return []
    if any(Path(p).parent.name == _WAVE3_MIST for p in paths):
        from v19_mist_xxl_runtime import score_v19_mist_xxl
        _v18_check(all(Path(p).parent.name == _WAVE3_MIST for p in paths), "Mixed MIST families")
        return [row["m19_ens"] for row in score_v19_mist_xxl(
            queries, paths, device, mist_tta_inst_ids=mist_tta_inst_ids,
            extra_inst_ids=extra_inst_ids, instrument_scores=instrument_scores)]
    device = torch.device(device)
    def amp():
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")

    @lru_cache(maxsize=128)
    def grid_for(formula):
        return prepare_formula_subgrid_v15(parse_formula_elem12(formula))

    smiles = sorted({sm for q in queries for sm in q["smis"]})
    indices = {sm: i for i, sm in enumerate(smiles)}
    n = len(smiles)
    v1 = CleanFPv1Generator()
    m4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=M4K_DIM)
    packed_v1 = np.zeros((n, (FP_V1_DIM + 7) // 8), dtype=np.uint8)
    packed_m4 = np.zeros((n, M4K_DIM // 8), dtype=np.uint8)
    elements = np.zeros((n, 12), dtype=np.float32)
    formulas = []
    for i, sm in enumerate(smiles):
        mol = Chem.MolFromSmiles(sm)
        formula = str(rdMolDescriptors.CalcMolFormula(mol)) if mol is not None else ""
        elem = parse_formula_elem12(formula)
        formulas.append(formula if elem is not None else "")
        if elem is None:
            continue
        elements[i] = elem
        packed_v1[i] = np.packbits(v1.featurize_mol_bits(mol), bitorder="big")
        Chem.RemoveStereochemistry(mol)
        packed_m4[i] = np.packbits(m4.GetFingerprintAsNumPy(mol), bitorder="little")

    lut_m4 = _make_bit_lut("little", device)
    lut_v1 = _make_bit_lut("big", device)
    def bits(ix):
        m = lut_m4[torch.from_numpy(packed_m4[ix]).to(device).long()].flatten(-2)
        v = lut_v1[torch.from_numpy(packed_v1[ix]).to(device).long()].flatten(-2)
        return m, v[:, :FP_V1_DIM]

    outputs = []
    with torch.inference_mode():
        folds = [_mist_load_fold(path, f, device) for f, path in enumerate(paths)]
        embeddings = torch.empty((5, n, 512), dtype=torch.float16, device=device)
        for start in range(0, n, 1024):
            sl = slice(start, start + 1024)
            m, v = bits(sl)
            elem = torch.from_numpy(elements[sl]).to(device)
            with amp():
                for f, (model, _, _) in enumerate(folds):
                    embeddings[f, sl] = model.encode_mols(m, v, elem).half()

        for q in queries:
            scores = np.full((3, len(q["smis"])), np.nan, dtype=np.float64)
            scans = _mist_scans(q["specs"])
            groups = {}
            if scans:
                for j, sm in enumerate(q["smis"]):
                    formula = formulas[indices[sm]]
                    if formula:
                        groups.setdefault(formula, []).append(j)
            for formula, locs in groups.items():
                elem = parse_formula_elem12(formula)
                batch = _mist_batch(scans, elem, grid_for(formula), device)
                ix = np.array([indices[q["smis"][j]] for j in locs], dtype=np.int64)
                gpu_ix = torch.from_numpy(ix).to(device)
                m, v = bits(ix)
                acc = np.zeros((3, len(locs)), dtype=np.float64)
                for f, (model, qm, qv) in enumerate(folds):
                    with amp():
                        h = model.encode_spectra_hidden(batch)
                        se, m4p, v1lg = model.decode_from_hidden(h.mean(dim=0, keepdim=True))
                    pm = m4p[-1].float().clamp(1e-5, 1.0 - 1e-5).squeeze(0)
                    pv = torch.sigmoid(v1lg.float()).clamp(1e-5, 1.0 - 1e-5).squeeze(0)
                    components = torch.stack((
                        _mist_pb(m, pm, qm),
                        _mist_pb(v, pv, qv),
                        embeddings[f, gpu_ix].float() @ se.squeeze(0),
                    ))
                    acc += components.cpu().numpy() / 5.0
                scores[:, locs] = acc
            outputs.append(_mist_ensemble(scores, q["in_db"]))
    return outputs


def _v19_mist_mean(ensembles):
    """Share the MIST weight equally among available DB-normalized family scores."""
    if len(ensembles) == 1:
        return ensembles[0]
    results = []
    for scores in zip(*ensembles, strict=True):
        values = np.stack(scores).astype(np.float64)
        valid = np.isfinite(values)
        count = valid.sum(axis=0)
        total = np.where(valid, values, 0.).sum(axis=0)
        results.append(np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0))
    return results


_V18_WORK = Path("/kaggle/working")
_V18_TMP = Path("/kaggle/tmp")
_V18_COMP = "enveda-CASMI26-molecule-id-mass-spectra"
_V18_FM_WEIGHTS = {"r316_soup50": 2., "nps_v14_soup50": 1., "l11_v14_hard16": 1.,
                   "l10_v15": 1., "t7_v15": 1.}
_V18_SELF = {
    _R316_S2P: "r316_soup50",
    _WAVE3_T7: "t7_v15", "t7": "t7_v15",
    _WAVE3_L10: "l10_v15",
    "l11": "l11_v14_hard16", "in_l11": "l11_v14_hard16", "l11_v16gen": "l11_v14_hard16",
    "nps": "nps_v14_soup50", "nps_v18gen": "nps_v14_soup50",
    "l10": "l10_v15", "big": "r316_soup50", "in_big": "r316_soup50", "r316": "r316_soup50",
}
_V18_HOOKS = {}


def _atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            fh.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _v18_budget(deadline):
    remaining = deadline - time.time()
    if not math.isfinite(remaining) or remaining <= 0:
        raise TimeoutError("V18 notebook deadline")
    return remaining


def _v18_limit(work_dir, deadline, hours):
    t0 = Path(work_dir) / ".t0"
    if t0.is_file():
        start = float(t0.read_text().strip())
        limit = start + float(hours) * 3600
        return limit if deadline is None else min(float(deadline), limit)
    if deadline is None:
        raise ValueError("Missing notebook start time or explicit absolute deadline")
    return float(deadline)


def _v19_cell4_entrypoint(v11c, stop, *, limit_s=28740):
    """Enforce the reserve even if v11c catches an Option B timeout and runs KEEP1."""
    run = v11c.run_v11_kaggle_cell3

    class CommitGuard:
        # Only v11c sees this proxy. Never patch os.replace process-wide.
        def __getattr__(self, name):
            return getattr(os, name)

        def replace(self, src, dst, *args, **kwargs):
            if Path(dst).name == "submission.csv":
                _v18_budget(stop)
            return os.replace(src, dst, *args, **kwargs)

    @functools.wraps(run)
    def guarded(**kwargs):
        kwargs["deadline_hours"] = min(float(kwargs.get("deadline_hours", 8.55)), limit_s / 3600)
        original = v11c.os
        v11c.os = CommitGuard()
        try:
            return run(**kwargs)
        finally:
            v11c.os = original

    return guarded


def install_v18_optb_hooks(v11b_mod, v18_assets_dir, *, deadline=None, tmp_dir=_V18_TMP,
                           enable_extra=True, timeout_s=1800, work_dir=_V18_WORK,
                           single_pass_optb=True, max_wall_s=10., enable_regio: bool | None = None,
                           cell4_limit_s: int | None = None):
    """Capture pristine Option B when extras are off. Keep both legacy generation modes."""
    if cell4_limit_s is None:
        deadline = _v18_limit(work_dir, deadline, 8.65)
    else:
        _v18_check(not enable_extra and type(cell4_limit_s) is int and 0 < cell4_limit_s < 9 * 3600
                   and (Path(work_dir) / ".t0").is_file(), "Invalid cell4_limit_s or capture start")
        deadline = _v18_limit(work_dir, deadline, cell4_limit_s / 3600)
    _v18_budget(deadline)
    if enable_regio is None:
        enable_regio = bool(single_pass_optb and enable_extra)
    enable_regio = bool(enable_extra and enable_regio)
    capture_only = not enable_extra
    tmp_dir = Path(tmp_dir)
    src = tmp_dir / "v18_optb_gen_sources.json"
    slates = tmp_dir / "v18_unlocked_slates.pkl"
    if getattr(v11b_mod.run_zerodilute_optb_stage, "_v18_installed", False):
        raise RuntimeError("V18 hooks already installed")
    names = ["run_zerodilute_optb_stage", "apply_selective_r1_order"]
    if enable_extra:
        names.extend(("generate_optb_beams_2gpu", "dedup_and_rrf_new_beams"))
    originals = [(v11b_mod, name, getattr(v11b_mod, name)) for name in names]
    originals.append((v11b_mod.v11c, "apply_v11_keep1_postprocess",
                      v11b_mod.v11c.apply_v11_keep1_postprocess))
    try:
        # V21 reserves 33 min from the same notebook start time as v11e2.
        # Legacy single-pass notebooks keep their stricter 40 min reserve.
        cell5_reserve_s = 1980. if capture_only and not single_pass_optb else 2400.
        reserve = single_pass_optb or capture_only
        if capture_only and not (Path(work_dir) / ".t0").is_file():
            # Standalone capture has only the explicitly supplied absolute deadline.
            reserve = False
        # An explicit capture limit already includes the reserve for Cell 5.
        extra_stop = deadline - cell5_reserve_s if reserve and cell4_limit_s is None else deadline
        if capture_only:
            receipt = dict(enable_extra=False, capture_only=True, status="pending", n_passes=0,
                           reused_beams=False, regio_mols=0, regio_candidates_added=0, regio_elapsed_s=0.)
        else:
            receipt = install_generation_hook(
                v11b_mod, v18_assets_dir, src, extra_stop, enable_extra=single_pass_optb,
                timeout_s=timeout_s, enable_regio=enable_regio, max_wall_s=max_wall_s)
        receipt.update(single_pass_optb=bool(single_pass_optb), enable_regio=enable_regio)
        captures = install_capture_hook(v11b_mod, slates, generation=receipt)
        stage = v11b_mod.run_zerodilute_optb_stage

        @functools.wraps(stage)
        def run_optb(cfg, unlocked, optb_base_cache, **kwargs):
            captures.clear()
            if single_pass_optb or capture_only:
                # Apply the Cell 5 reserve to the original decoder and scoring too.
                existing = kwargs.get("deadline_ts")
                kwargs["deadline_ts"] = extra_stop if existing is None else min(float(existing), extra_stop)
                _v18_budget(kwargs["deadline_ts"])
                if capture_only:
                    receipt["n_passes"] += 1
                rows, stats = stage(cfg, unlocked, optb_base_cache, **kwargs)
                try:
                    _v18_budget(kwargs["deadline_ts"])
                except TimeoutError:
                    captures.clear()
                    raise
                if not capture_only and stats.get("optb_status") == "applied":
                    _v18_check(stats.get("optb_max_base_feat_diff") == 0.0
                               and stats.get("optb_max_p2_new") == 0.0,
                               "Option B changed base features or assigned p2 to new beams")
                return rows, stats
            # Explicit compatibility mode for the WS41 two-pass regressions.
            receipt.update(enable_extra=False, skip_repeat_on_failure=False)
            pristine = stage(cfg, unlocked, optb_base_cache, **kwargs)
            if not enable_extra or len(captures) != 1 or receipt.get("sources_failed"):
                return pristine
            # Keep v11c's final postprocessing and atomic commit on the original rows.
            # Reuse existing NPS/L10 beams. All extra work must leave the first pass intact.
            old = None
            try:
                base_stop = float(kwargs.get("deadline_ts") or deadline) - 90.0
                stop = min(float(deadline) - cell5_reserve_s, base_stop)
                extra_opts = dict(kwargs, deadline_ts=stop)
                if time.time() >= stop:
                    print("[v18] WARNING: Skipping Pass 2 to reserve time for Cell 5. "
                          "Keeping Pass 1 slates.", flush=True)
                    return pristine
                old = src.read_bytes()
                _v18_budget(extra_opts["deadline_ts"])
                receipt.update(enable_extra=True, skip_repeat_on_failure=True)
                stage(cfg, unlocked, optb_base_cache, **extra_opts)
                if len(captures) != 2 or receipt["status"] != "applied" or receipt.get("sources_failed"):
                    raise ValueError("Expanded capture did not complete")
            except Exception as exc:
                del captures[1:]
                receipt.update(status="fallback", stage_error=type(exc).__name__)
                print(f"[v18] Keeping original Option B pass ({exc})", flush=True)
                if old is not None:
                    try:
                        _atomic_bytes(src, old)
                    except OSError:
                        receipt["sources_failed"] = True
            return pristine

        run_optb._v18_installed = True
        v11b_mod.run_zerodilute_optb_stage = run_optb
        if (single_pass_optb or capture_only) and hasattr(v11b_mod.v11c, "run_v11_kaggle_cell3"):
            originals.append((v11b_mod.v11c, "run_v11_kaggle_cell3", v11b_mod.v11c.run_v11_kaggle_cell3))
            v11b_mod.v11c.run_v11_kaggle_cell3 = _v19_cell4_entrypoint(
                v11b_mod.v11c, extra_stop, limit_s=cell4_limit_s or 31140 - cell5_reserve_s)
        _V18_HOOKS[str(tmp_dir.resolve())] = receipt
        return receipt
    except Exception:
        for module, attr, original in originals:
            setattr(module, attr, original)
        raise


def _v18_csv(data):
    """Keep physical lines, including original quoting and line endings."""
    lines = data.splitlines(keepends=True)
    rows = {}
    for i, raw in enumerate(lines):
        fields = next(csv.reader([raw.decode("utf-8")], strict=True))
        if i == 0:
            _v18_check(fields == ["molecule_id", "smiles"], "Invalid submission header")
            continue
        _v18_check(len(fields) == 2, "Invalid CSV width")
        mid, values = fields
        _v18_check(mid.strip() == mid and mid and mid not in rows, "Invalid or duplicate molecule ID")
        rows[mid] = (values.split(";"), raw)
    _v18_check(rows, "Empty submission")
    return lines[0], rows


def backup_v11e2_base(rec, work_dir=_V18_WORK):
    work = Path(work_dir)
    base = work / "submission.v11e2_base.csv"
    data = (work / "submission.csv").read_bytes()
    opt = rec["optb_stats"]
    _v18_check(rec["status"] == "applied" and not rec.get("fallback_arm")
               and rec["post_sha"] == hashlib.sha256(data).hexdigest()[:16]
               and not rec["use_bio5_c2"] and rec["n_bio5_nonzero"] == 0
               and rec["extlib_r2_active"] and not rec["extlib_r2_fail_closed"]
               and opt["optb_status"] == "applied" and opt["optb_n_ens_arms"] == 3
               and opt["optb_max_base_feat_diff"] == opt["optb_max_p2_new"] == 0
               and rec["n_mols"] == rec["n_locked"] + rec["n_unlocked"] == len(_v18_csv(data)[1]),
               "Reference run or post_sha check failed")
    _atomic_bytes(base, data)
    _v18_check(base.read_bytes() == data, "Backup readback failed")
    return base


def restore_v11e2_base(work_dir=_V18_WORK):
    work = Path(work_dir)
    data = (work / "submission.v11e2_base.csv").read_bytes()
    _atomic_bytes(work / "submission.csv", data)
    _v18_check((work / "submission.csv").read_bytes() == data, "Rollback readback failed")


@functools.lru_cache(maxsize=1)
def _v18_tautomer():
    import rdkit
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _v18_check(rdkit.__version__ == "2026.03.3", f"Unverified RDKit {rdkit.__version__}")
    enum = rdMolStandardize.TautomerEnumerator()
    enum.SetMaxTautomers(1000)
    enum.SetMaxTransforms(1000)
    return enum


@functools.lru_cache(maxsize=100000)
def t1000_key(smi):
    from rdkit import Chem
    if not smi or ";" in smi or any(c.isspace() for c in smi):
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or not mol.GetNumAtoms():
        return ""
    Chem.RemoveStereochemistry(mol)
    enum = _v18_tautomer()
    try:
        canonical = enum.Canonicalize(mol)
    except (ValueError, RuntimeError):
        canonical = mol
    key = (Chem.MolToInchiKey(canonical) or "")[:14]
    return key if len(key) == 14 else ""


def _v19_widths(max_db_cands, max_nov_cands):
    _v18_check(all(isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n >= 0
                   for n in (max_db_cands, max_nov_cands)) and max_db_cands + max_nov_cands > 0,
               "Invalid DB or novel width")


def select_active_slate(final_sc, in_db, max_cands=None, *, max_db_cands=None, max_nov_cands=None):
    """Keep the original standalone 36-row API. Explicit widths have no backfill."""
    score = np.asarray(final_sc, dtype=np.float64)
    db = np.asarray(in_db, dtype=bool)
    _v18_check(score.ndim == 1 and len(score) and score.shape == db.shape
               and np.isfinite(score).all(), "Invalid scoring slate")
    order = np.argsort(-score, kind="stable")
    if max_db_cands is not None or max_nov_cands is not None:
        _v18_check(max_cands is None, "Choose independent widths or legacy max_cands")
        d = 128 if max_db_cands is None else max_db_cands
        n = 128 if max_nov_cands is None else max_nov_cands
        _v19_widths(d, n)
        chosen = set(order[db[order]][:d]) | set(order[~db[order]][:n])
        return np.asarray([i for i in order if i in chosen], dtype=np.int64)
    max_cands = 36 if max_cands is None else max_cands
    _v18_check(isinstance(max_cands, (int, np.integer)) and not isinstance(max_cands, bool)
               and 1 <= max_cands,
               "Invalid legacy scoring width")
    quota = (2 * max_cands) // 3
    chosen = set(order[db[order]][:quota]) | set(order[~db[order]][:max_cands - quota])
    for i in order:
        if len(chosen) >= max_cands:
            break
        chosen.add(i)
    return np.asarray([i for i in order if i in chosen], dtype=np.int64)


def _v18_std(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.std(v)) if len(v) >= 2 else 0.


def _v18_z(values, anchor=None, *, missing=0., clip=3.5):
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    ref = v[ok if anchor is None else ok & anchor]
    out = np.full_like(v, missing)
    sd = _v18_std(ref)
    out[ok] = np.clip((v[ok] - np.mean(ref)) / sd, -clip, clip) if sd > 1e-6 else 0.
    return out


def _finite_number(value):
    return (isinstance(value, (float, int, np.floating, np.integer))
            and not isinstance(value, bool) and math.isfinite(value))


def _validate_weight(name, value):
    _v18_check(_finite_number(value) and value >= 0., f"Invalid {name}")


def _validate_adaptive_c2(c2, w_graft_c2_hi, adapt_p1_hi, adapt_p1_lo):
    _validate_weight("w_graft_c2", c2)
    _v18_check(_finite_number(adapt_p1_lo) and _finite_number(adapt_p1_hi)
               and 0. <= adapt_p1_lo < adapt_p1_hi <= 1., "Invalid adapt_p1_lo or adapt_p1_hi")
    if w_graft_c2_hi is not None:
        _v18_check(_finite_number(w_graft_c2_hi) and w_graft_c2_hi >= c2, "Invalid w_graft_c2_hi")


def _effective_c2(slate, c2, high, p1_hi, p1_lo):
    if high is None:
        return c2
    scores = np.asarray(slate["final_sc"], dtype=np.float64)
    _v18_check(scores.ndim == 1 and scores.size and np.isfinite(scores).all() and (scores >= 0).all(),
               "Invalid final_sc for adaptive graft")
    p_all = scores / max(float(scores.sum()), 1e-12)
    u = np.clip((p1_hi - float(p_all.max())) / (p1_hi - p1_lo), 0., 1.)
    return float(c2 + (high - c2) * u)


def _validate_base_rrf(base_rrf_blend, base_rrf_k):
    _v18_check(_finite_number(base_rrf_blend) and 0. <= base_rrf_blend <= 1.,
               "Invalid base_rrf_blend")
    _v18_check(_finite_number(base_rrf_k) and base_rrf_k > 0., "Invalid base_rrf_k")


def _validate_readers(w_xxl_nov, w_specgnn, specgnn_mode, specgnn_chunk):
    _validate_weight("w_xxl_nov", w_xxl_nov)
    _validate_weight("w_specgnn", w_specgnn)
    _v18_check(isinstance(specgnn_mode, str) and specgnn_mode in ("joint", "split"),
               "Invalid specgnn_mode")
    _v18_check(isinstance(specgnn_chunk, (int, np.integer)) and not isinstance(specgnn_chunk, bool)
               and specgnn_chunk >= 1, "Invalid specgnn_chunk")


def _validate_neural_params(w_rrf_blend, rrf_k, rrf_clip, raw_clip):
    for name, value in (("w_rrf_blend", w_rrf_blend), ("rrf_k", rrf_k),
                        ("rrf_clip", rrf_clip), ("raw_clip", raw_clip)):
        _v18_check(_finite_number(value)
                   and (0. <= value <= 1. if name == "w_rrf_blend" else value > 0.),
                   f"Invalid {name}")


def _descending_midranks(reference, values):
    """Return one-based midranks. An unseen score gets its insertion rank."""
    ordered = -reference[np.argsort(-reference, kind="mergesort")]
    left = np.searchsorted(ordered, -values, side="left")
    right = np.searchsorted(ordered, -values, side="right")
    return 1. + left + .5 * np.maximum(right - left - 1, 0)


def _fm_direction_weights(weights):
    _v18_check(isinstance(weights, (tuple, list)) and len(weights) == 2
               and all(_finite_number(w) and w >= 0 for w in weights)
               and 0 < sum(weights) < math.inf, "Invalid fm_dir_weights")
    total = sum(weights)
    return tuple(w / total for w in weights)


def _fm_weight_plan(fm_weights, fm_dir_weights):
    """Apply overrides to the five serving slots and normalize the direction weights."""
    weights = _V18_FM_WEIGHTS.copy()
    if fm_weights is not None:
        _v18_check(isinstance(fm_weights, dict) and fm_weights.keys() <= weights.keys(),
                   "Invalid fm_weights family")
        weights.update(fm_weights)
    _v18_check(all(_finite_number(w) and w >= 0 for w in weights.values())
               and 0 < sum(weights.values()) < math.inf, "Invalid fm_weights")
    return weights, _fm_direction_weights(fm_dir_weights)


def _compute_neural_rrf(fm_p2s, fm_s2p, fm_weights, mist_channels, xxl_channels, db_mask, *,
                        w_fm, w_m15, w_xxl_db, w_xxl_nov=0., specgnn=None, w_specgnn: float = 0.0,
                        specgnn_mode: str = "joint", specgnn_chunk: int = 32,
                        rrf_k=4.0, incumbent_n=None, return_count=False, fm_dir_weights=(.5, .5)):
    """Average reciprocal midranks over the channels available to each candidate."""
    db = np.asarray(db_mask, dtype=bool)
    _validate_readers(w_xxl_nov, w_specgnn, specgnn_mode, specgnn_chunk)
    _v18_check(db.ndim == 1, "Invalid RRF DB mask")
    n = len(db) if incumbent_n is None else incumbent_n
    _v18_check(0 <= n <= len(db), "Invalid RRF incumbent set")
    _v18_check(math.isfinite(rrf_k) and rrf_k > 0., "Invalid rrf_k")
    _v18_check(all(math.isfinite(w) and w >= 0 for w in (w_fm, w_m15, w_xxl_db, *fm_weights)),
               "Invalid RRF weights")
    total, present = np.zeros(len(db)), np.zeros(len(db))
    count = 0

    def add(values, weight, *, db_only=False):
        nonlocal count
        if np.isscalar(weight) and not weight:
            return
        v = np.asarray(values, dtype=np.float64)
        _v18_check(v.shape == db.shape, "Misaligned RRF channel")
        valid = np.isfinite(v)
        if db_only:
            valid &= db
        w = weight[valid] if isinstance(weight, np.ndarray) else weight
        if isinstance(w, np.ndarray) and not w.any():
            return
        finite = v[:n][valid[:n]]
        if len(finite) < 2 or np.ptp(finite) < 1.e-12:
            return
        # Each extra votes against the incumbents without shifting their ranks.
        ranks = _descending_midranks(finite, v[valid])
        total[valid] += w / (rrf_k + ranks)
        present[valid] += w
        count += 1

    fm_sum = sum(fm_weights)
    wp, ws = _fm_direction_weights(fm_dir_weights)
    for p2s, s2p, fw in zip(fm_p2s, fm_s2p, fm_weights, strict=True):
        fraction = fw / fm_sum if fm_sum else 0.
        add(p2s, wp * w_fm * fraction)
        add(s2p, ws * w_fm * fraction)
    for scores in mist_channels:
        add(scores, w_m15 / len(mist_channels))
    for scores in xxl_channels:
        if not w_xxl_nov:
            add(scores, w_xxl_db / len(xxl_channels), db_only=True)
        else:
            weight = w_xxl_db if w_xxl_db == w_xxl_nov else np.where(db, w_xxl_db, w_xxl_nov)
            add(scores, weight / len(xxl_channels), db_only=False)
    if w_specgnn:
        _v18_check(specgnn is not None, "Missing specgnn scores")
        add(specgnn, w_specgnn, db_only=False)
    # A missing channel has no weight.
    scores = total / np.maximum(present, 1.e-9)
    return (scores, count) if return_count else scores


def _v19_head_signals(scores, db, n, clip):
    """Use WS48's incumbent reference for p3 and its DB reference for p2."""
    ref = np.arange(len(scores)) < n
    # Legacy RRF only consumes s2 for incumbents. HIS needs the same scale on its tail.
    s2 = (_v18_z(scores, db & ref, clip=clip) if db[n:].any()
          else _v18_z(scores[:n], db[:n], clip=clip))
    return _v18_z(scores, ref, clip=clip), s2


def self_fm_masks(in_db, sources):
    """Mask a single generating family, even if both its writers proposed a molecule."""
    masks = {family: np.zeros(len(in_db), bool) for family in _V18_FM_WEIGHTS}
    for i, (db, names) in enumerate(zip(in_db, sources, strict=True)):
        owners = {_V18_SELF.get(n, n) for n in names}
        if not db and len(owners) == 1:
            owner = next(iter(owners))
            if owner in masks:
                masks[owner][i] = True
    return masks


def combine_v18_scores(in_db, sources, fms, mist, xxl, *, xxl_synth=None, mist_channels=None,
                       w_fm=.65, w_m15=.20, w_xxl_db=.15, w_xxl_nov=0., incumbent_n=None,
                       fm_weights: dict[str, float] | None = None,
                       fm_dir_weights: tuple[float, float] = (.5, .5),
                       specgnn=None, w_specgnn: float = 0.0, specgnn_mode: str = "joint",
                       specgnn_chunk: int = 32,
                       w_rrf_blend: float = 0.0, rrf_k: float = 4.0,
                       rrf_clip: float = 6.0, raw_clip: float = 3.5, cell5_expanded=False):
    _validate_neural_params(w_rrf_blend, rrf_k, rrf_clip, raw_clip)
    _validate_readers(w_xxl_nov, w_specgnn, specgnn_mode, specgnn_chunk)
    families, direction_weights = _fm_weight_plan(fm_weights, fm_dir_weights)
    db = np.asarray(in_db, bool)
    incumbent_n = len(db) if incumbent_n is None else incumbent_n
    ref = np.arange(len(db)) < incumbent_n
    _v18_check(0 <= incumbent_n <= len(db), "Invalid incumbent set")
    cell5_expanded = cell5_expanded or db[~ref].any()
    db_ref = db & ref
    # Older RRF-only runs deliberately used all rows for XXL and SpecGNN.
    all_ref = ref if cell5_expanded else None
    _v18_check(all(_finite_number(w) and w >= 0 for w in (w_fm, w_m15, w_xxl_db)),
               "Invalid graft weights")
    if fms is None and not w_fm:
        fms = {}
    _v18_check(isinstance(fms, dict) and fms.keys() <= families.keys(), "Invalid FM output")
    _v18_check(not w_m15 or mist is not None, "Missing MIST scores")
    _v18_check(not (w_xxl_db or w_xxl_nov) or xxl is not None, "Missing IsoCross-XXL scores")
    if w_m15 and w_rrf_blend and mist_channels is not None:
        _v18_check(len(mist_channels) > 0 and all(a is not None for a in mist_channels),
                   "Missing MIST channels")
    masks = self_fm_masks(db, sources)
    fm_sum, fm_w = np.zeros(len(db)), np.zeros(len(db))
    stats = {}
    directions = {"p2s": [], "s2p": []}

    def inspect(name, raw, mask=None, *, all_active=False):
        arr = np.asarray(raw, dtype=np.float64).copy()
        _v18_check(arr.shape == db.shape, f"Misaligned scores for {name}")
        if mask is not None:
            arr[mask] = np.nan
        stats[name] = {"finite": int(np.isfinite(arr).sum()),
                       "std": _v18_std(arr if all_active and not cell5_expanded else arr[ref])}
        return arr

    for family, weight in families.items():
        pair = fms.get(family)
        required = bool(w_fm and weight)
        if pair is None and not required:
            pair = (None, None)
        _v18_check(isinstance(pair, (tuple, list, np.ndarray)) and len(pair) == 2,
                   f"Missing FM output: {family}")
        zs, coeffs = [], []
        for direction, raw, dw in zip(("p2s", "s2p"), pair, direction_weights, strict=True):
            if raw is None:
                _v18_check(not (required and dw), f"Missing FM output: {family}.{direction}")
                if w_rrf_blend:
                    directions[direction].append(None)
                continue
            a = inspect(family + "." + direction, raw, masks[family])
            if w_rrf_blend:
                directions[direction].append(a)
            if dw and _v18_std(a[ref]) > 1e-6:
                zs.append(dw * _v18_z(a, ref, missing=np.nan))
                coeffs.append(dw)
        if zs:
            # Omit missing directions per candidate before weighting families.
            present = (np.isfinite(zs) * np.asarray(coeffs)[:, None]).sum(axis=0)
            ok = present > 0
            fm_sum[ok] += weight * np.nansum(zs, axis=0)[ok] / present[ok]
            fm_w[ok] += weight
    # A missing consensus must not count as a finite zero in the gate comparison.
    z_fm = _v18_z(np.divide(fm_sum, fm_w, out=np.full(len(db), np.nan), where=fm_w > 0),
                  ref, missing=np.nan)
    m15 = inspect("mist15", mist) if mist is not None else np.full(len(db), np.nan)
    if mist is not None:
        stats["mist15"]["std"] = _v18_std(m15[db_ref])
    z_m15 = _v18_z(m15, db_ref)
    # WS50 uses only DB rows, even when raw_clip changes. V20 also scores extras.
    x_mask = None if w_xxl_nov else ~db
    x_anchor = all_ref if w_xxl_nov else db_ref
    x_clip = raw_clip if w_xxl_nov else 3.5
    x = (inspect(_XXL, xxl, x_mask, all_active=w_xxl_nov > 0.)
         if xxl is not None else np.full(len(db), np.nan))
    xxl_ok = np.isfinite(x)
    z_xxl_real = _v18_z(x, x_anchor, clip=x_clip)
    z_xxl = z_xxl_real
    if xxl_synth is not None:
        synth = inspect(_WAVE3_XXL, xxl_synth, x_mask, all_active=w_xxl_nov > 0.)
        synth_ok = np.isfinite(synth)
        z_xxl_synth = _v18_z(synth, x_anchor, clip=x_clip)
        # _v18_z fills missing entries with zero. Only halve a pair of finite scores.
        z_xxl = (z_xxl_real + z_xxl_synth) * np.where(xxl_ok & synth_ok, .5, 1.)
        xxl_ok |= synth_ok
    x_weight = w_xxl_db
    if w_xxl_nov:
        z_xxl = _v18_z(np.where(xxl_ok, z_xxl, np.nan), all_ref, clip=raw_clip)
        if w_xxl_nov != w_xxl_db:
            x_weight = np.where(db, w_xxl_db, w_xxl_nov)
    total, weight = np.zeros(len(db)), np.zeros(len(db))

    def add(coef, z, ok, *, all_active=False):
        if np.any(coef) and _v18_std(z[ok if all_active and not cell5_expanded else ok & ref]) > 1e-6:
            w = coef[ok] if isinstance(coef, np.ndarray) else coef
            total[ok] += w * z[ok]
            weight[ok] += w

    add(w_fm, z_fm, fm_w > 0)
    add(w_m15, z_m15, np.isfinite(m15))
    add(x_weight, z_xxl, xxl_ok, all_active=w_xxl_nov > 0.)
    if w_specgnn or specgnn is not None:
        _v18_check(specgnn is not None, "Missing specgnn scores")
        specgnn = inspect("specgnn", specgnn, all_active=True)
        z_gnn = _v18_z(specgnn, all_ref, clip=raw_clip)
        add(w_specgnn, z_gnn, np.isfinite(specgnn), all_active=True)
    raw = np.divide(total, weight, out=np.zeros(len(db)), where=weight > 0)
    result = dict(raw=raw, z_fm=z_fm, z_m15=z_m15, z_xxl=z_xxl, stats=stats,
                  masked={k: int(v.sum()) for k, v in masks.items()})
    if cell5_expanded:
        result["scored"] = weight > 0.
    if specgnn is not None:
        result["z_gnn"] = z_gnn
    if not w_rrf_blend and raw_clip == 3.5:
        return result
    signals = _v19_head_signals(raw, db, incumbent_n, raw_clip)
    if w_rrf_blend:
        rrf, count = _compute_neural_rrf(
            directions["p2s"], directions["s2p"], families.values(),
            (m15,) if mist_channels is None else mist_channels,
            (x,) if xxl_synth is None else (x, synth), db,
            w_fm=w_fm, w_m15=w_m15, w_xxl_db=w_xxl_db, w_xxl_nov=w_xxl_nov, rrf_k=rrf_k,
            specgnn=specgnn, w_specgnn=w_specgnn, specgnn_mode=specgnn_mode,
            specgnn_chunk=specgnn_chunk,
            incumbent_n=incumbent_n, return_count=True, fm_dir_weights=fm_dir_weights)
        ranked = _v19_head_signals(rrf, db, incumbent_n, rrf_clip)
        signals = tuple((1. - w_rrf_blend) * a + w_rrf_blend * b
                        for a, b in zip(signals, ranked, strict=True))
        result["rrf_active_channels"] = count
    result["neural_signals"] = signals
    return result


def _v19_sigma(logp):
    return float(np.clip(logp.std(), 1., 4.)) if len(logp) >= 2 else 1.5


def _v21_sigmas(slate, active):
    """Report the six pre-graft scales on exactly the support used by _v18_head."""
    active = np.asarray(active, dtype=np.int64)
    db = np.asarray(slate["in_db_full"], bool)[active]
    result = {"sigma_p2": [], "sigma_p3": []}
    for _, arm in slate["arm_diags"]:
        for name in ("p2", "p3"):
            p = np.asarray(arm[name + "_full"], dtype=np.float64)[active]
            support = p > 1e-12
            if name == "p2":
                support &= db
            result["sigma_" + name].append(_v19_sigma(np.log(p[support])))
    return result


def _v21_validate_meta(config):
    """Accept neural names alone or the full WS57 audit head_features list."""
    if config is None:
        return ()
    _v18_check(isinstance(config, dict) and isinstance(config.get("features"), (list, tuple))
               and isinstance(config.get("use_gate"), bool), "Invalid meta_config")
    names = tuple(config["features"])
    if names[:3] == ("log_p_primary", "log_p_l150", "log_p_t7"):
        names = names[3:]
    _v18_check(all(isinstance(n, str) and n and not n.startswith("log_p_") for n in names)
               and len(names) == len(set(names)), "Invalid meta features")
    for key in ("w_c2", "w_c3", "w_gate"):
        weights = config.get(key)
        if key == "w_gate" and not config["use_gate"] and (weights is None or weights == []):
            continue
        _v18_check(isinstance(weights, (list, tuple))
                   and len(weights) == 3 + len(names) + (key == "w_gate")
                   and all(_finite_number(w) for w in weights), f"Invalid meta {key}")
    return names


def _v21_meta_update(slate, active, raw, fm, config, columns, *, fund=None):
    """Apply a fitted WS57 head to the captured slate in its original index order."""
    names = _v21_validate_meta(config)
    db = np.asarray(slate["in_db_full"], bool)
    n = slate.get("rrf_start", len(db))
    db = db[:n]
    # Worker vectors follow active rank order. Unmeasured entries receive zero z.
    x = np.full((n, len(names)), np.nan)
    scores = dict(raw=raw, z_fm=fm)
    if columns is not None:
        scores.update(columns)
    for j, name in enumerate(names):
        if name in scores and scores[name] is not None:
            a = np.asarray(scores[name], float)
            _v18_check(a.shape in ((len(active),), raw.shape), f"Misaligned meta feature {name}")
            x[active, j] = a[:len(active)]
        else:
            a = np.asarray(slate.get("cols", {}).get(name), float)
            _v18_check(a.shape == (n,), f"Missing meta feature {name}")
            x[active, j] = a[active]
    valid = np.isfinite(x)
    denom = np.maximum(1, valid.sum(axis=0))
    x[~valid] = 0.
    x -= x.sum(axis=0) / denom
    x[~valid] = 0.
    sd = np.sqrt((x * x).sum(axis=0) / denom)
    z = np.clip(np.divide(x, sd, out=np.zeros_like(x), where=sd > 1e-6), -3.5, 3.5)
    arms = [arm for _, arm in slate["arm_diags"]]
    heads = []
    for key, weights in (("p2_full", "w_c2"), ("p3_full", "w_c3")):
        p = np.column_stack([a[key] for a in arms]).astype(float)[:n]
        support = (p > 0.).all(axis=1)
        _v18_check(p.shape == (n, 3) and support.any() and np.isfinite(p).all()
                   and (p >= 0).all(), f"Invalid meta input {key}")
        features = np.column_stack([np.log(p[support]), z[support]])
        logits = features @ np.asarray(config[weights], float)
        mass = np.exp(logits - logits.max())
        head = np.zeros(n)
        head[support] = mass / mass.sum()
        heads.append(head)
    gates = np.asarray([a["p_gate"] for a in arms], float)
    _v18_check(((gates >= 0.) & (gates <= 1.)).all(), "Invalid gate probability")
    gates = np.clip(gates, 1e-6, 1. - 1e-6)
    arm_logits = np.log(gates / (1. - gates))
    if config["use_gate"]:
        # Only columns measured in both groups carry a DB-vs-novel margin.
        margin = np.zeros(len(names))
        if db.any() and (~db).any():
            paired = valid[db].any(axis=0) & valid[~db].any(axis=0)
            v = np.where(valid, z, -np.inf)[:, paired]
            margin[paired] = v[db].max(axis=0) - v[~db].max(axis=0)
        beta = np.asarray(config["w_gate"], float)
        logit = np.concatenate([arm_logits, margin]) @ beta[:-1] + beta[-1]
    else:
        # WS57's unfitted gate uses the original shift and arm weights in logit space.
        logit = arm_logits @ np.array([.5, .35, .15]) + slate["gate_shift"]
    odds = logit + np.array([0., slate["selective_r1_delta"]])
    mix = 1. / (1. + np.exp(-np.clip(odds, -30., 30.)))
    p2, p3 = heads
    if fund is not None:
        # Fit only on incumbents, then apply the same bounded transfers to
        # these fitted heads. The three original arm diagnostics stay intact.
        pad = len(slate["in_db_full"]) - n
        p2, p3 = np.pad(p2, (0, pad)), np.pad(p3, (0, pad))
        fund(p2, p3, p3.copy())
        _v19_p2_drift(np.pad(heads[0], (0, pad)), p2, slate["in_db_full"], n)
    final, challenge = (w * p2 + (1. - w) * p3 for w in mix)
    _v18_check(np.isfinite(logit) and all(np.isfinite(a).all() and abs(a.sum() - 1.) < 1e-6
                                         for a in (final, challenge)), "Invalid meta mixture")
    updated = dict(slate, meta_p2=p2, meta_p3=p3, meta_gate=mix,
                   fm_margin=None, delta_gate=0.)
    if n < len(slate["in_db_full"]):
        updated["arm_diags"] = [(w, dict(a)) for w, a in slate["arm_diags"]]
        if fund is not None:
            updated.update(final_sc=final, ch_sc=challenge)
        _v19_prune_extras(updated)
    if fund is None:
        updated.update(final_sc=final, ch_sc=challenge)
    return updated


def _v21_clamp(slate, updated, active):
    """Keep inactive rank slots fixed, including through selective R1 and Ertl."""
    size = len(updated["final_sc"])
    start = slate.get("rrf_start", size)
    if len(active) == start:
        return updated
    idx = np.sort(np.r_[active, np.arange(start, size)])
    original = np.asarray(slate["final_sc"], float)[:size]
    order = np.argsort(-original, kind="stable")
    slots = np.isin(order, idx)
    updated.update(clamp_active=idx, clamp_order=order)
    for name in ("final_sc", "ch_sc"):
        # Preserve the true graft probabilities for replay on the active subset.
        values = updated["clamp_" + name] = updated[name]
        ranked = order.copy()
        ranked[slots] = idx[np.argsort(-values[idx], kind="stable")]
        scores = original[order].copy()
        # Break baseline ties only when stable sorting would undo a requested move.
        if np.any((np.diff(scores) == 0) & (np.diff(ranked) < 0)):
            for i in range(size - 2, -1, -1):
                if scores[i] <= scores[i+1]:
                    scores[i] = np.nextafter(scores[i+1], np.inf)
        result = np.empty(size)
        result[ranked] = scores
        updated[name] = result
    return updated


def _v19_p2_drift(p2_old, p2_new, db, base_n):
    """Measure actual movement, including original non-DB candidates with positive p2."""
    old, new = np.asarray(p2_old, float), np.asarray(p2_new, float)
    _v18_check(old.shape == new.shape == db.shape and 0 <= base_n <= len(db),
               "Misaligned p2 probabilities")
    moved = float(np.abs(new[~db] - old[~db]).sum())
    _v18_check(moved == 0. and not np.any(new[base_n:][~db[base_n:]] != 0.),
               "Changed non-DB p2 or nonzero p2 on appended beams")
    return moved


def _v18_head(p, active, signal, strength, db=None, *, base_rrf_blend: float = 0.0,
              base_rrf_k: float = 12.0, fixed_logit_head: bool = False,
              preserve_head_var: bool = False):
    _validate_base_rrf(base_rrf_blend, base_rrf_k)
    old = np.asarray(p, dtype=np.float64)
    _v18_check(np.isfinite(old).all() and (old >= 0).all()
               and abs(old.sum() - 1.) < 1e-6, "Invalid input probability mass")
    allowed = old[active] > 1e-12
    result = old.copy()
    if db is not None:
        allowed &= db[active]
    idx = active[allowed]
    if len(idx):
        logp = np.log(old[idx])
        sigma = _v19_sigma(logp)
        boost = strength * (1. if fixed_logit_head else sigma) * signal[allowed]
        if np.any(boost != 0):
            if base_rrf_blend and len(idx) >= 2:
                rks = _descending_midranks(logp, logp)
                rrf = 1.0 / (base_rrf_k + rks)
                sd = float(rrf.std())
                logp_base = logp
                if sd >= 1e-8:
                    z_rrf_base = np.clip((rrf - float(rrf.mean())) / sd, -4.0, 4.0)
                    logp_base = ((1.0 - base_rrf_blend) * logp
                                 + base_rrf_blend * (float(logp.mean()) + sigma * z_rrf_base))
                logits = logp_base + boost
            else:
                logits = logp + boost
            if preserve_head_var and len(idx) >= 2:
                orig_sd = float(logp.std())
                new_sd = float(logits.std())
                if orig_sd > 1e-8 and new_sd > 1e-8:
                    logits = float(logp.mean()) + (logits - float(logits.mean())) * (orig_sd / new_sd)
            mass = np.exp(logits - logits.max())
            result[idx] = mass / mass.sum() * old[idx].sum()
    _v18_check(abs(result.sum() - old.sum()) < 1e-10 and np.isfinite(result).all(),
               "Updated probability mass drift")
    return result, _v19_p2_drift(old, result, db, len(db)) if db is not None else 0.


def _v19_fund_novels(p, q, db, base_n, active, s3, z_fm, strength, cap, *,
                     recipients=None, min_z=0.):
    """Transfer a fraction of q[D] to E. Only original p determines demand."""
    n = len(active)
    extra = np.arange(len(p) - (len(s3) - n), len(p))
    if not len(extra) or not cap or not strength or z_fm is None:
        return 0.
    if recipients is None:
        recipients = np.ones(len(extra), bool)
    _v18_check(not db[extra[recipients]].any() and not p[extra].any(), "Expected zero-padded novel p3")
    support = p[active] > 1e-12
    donor = (active >= base_n) & ~db[active] & support
    eligible = recipients & np.isfinite(z_fm[n:]) & (z_fm[n:] > min_z) & (s3[n:] > min_z)
    if not donor.any() or not eligible.any():
        return 0.
    d, e = active[donor], extra[eligible]
    beta = strength * _v19_sigma(np.log(p[active[support]]))
    x, y = beta * s3[:n][donor], beta * s3[n:][eligible]
    # Divide both u and v by exp(scale). The expm1 form retains tiny positive
    # signals and cannot overflow for large but finite positive boosts.
    scale = max(float(x.max()), float(y.max()))
    u = p[d] * np.exp(x - scale)
    v = p[d].min() * np.exp(y - scale) * -np.expm1(-y)
    demand = v.sum()
    if not demand or not q[d].sum():
        return 0.
    fraction = min(cap, float(demand / (u.sum() + demand)))
    pool = q[d].sum()
    q[e] = (fraction * pool) * (v / demand)
    q[d] *= 1. - fraction
    _v18_check(np.isfinite(q).all() and (q >= 0.).all()
               and abs(q.sum() - p.sum()) < 1e-10 and abs(q[d].sum() + q[e].sum() - pool) < 1e-12,
               "Invalid RRF p3 transfer")
    return fraction


def _cell5_his_weights(s2, db, active, start, scored, margin, temp):
    """Map tail logits to full-slate indices using a strict incumbent DB cutoff."""
    n = len(active)
    ref = db[active]
    if not ref.any() or not (ref & scored[:n]).any():
        return np.empty(0, np.int64), np.empty(0)
    cutoff = s2[:n][ref].max() + margin
    eligible = db[start:] & scored[n:] & (s2[n:] > cutoff)
    excess = s2[n:][eligible] - cutoff
    if len(excess):
        with np.errstate(over="ignore", under="ignore"):
            mass = np.exp((excess - excess.max()) / temp)
        excess = mass / mass.sum()
    return start + np.flatnonzero(eligible), excess


def _cell5_fund_his(head, donors, targets, shares, cap):
    if not len(targets) or not cap:
        return
    pool = head[donors].sum()
    head[donors] *= 1. - cap
    head[targets] = (cap * pool) * shares
    moved = head[targets].sum()
    _v18_check(0. <= moved <= cap * pool + 1e-12
               and abs(head[donors].sum() + moved - pool) < 1e-12, "Invalid HIS64 transfer")


def _cell5_check_heads(p2, p3):
    for name, p in (("p2", p2), ("p3", p3)):
        _v18_check(np.isfinite(p).all() and np.min(p) >= 0. and abs(np.sum(p) - 1.) < 1e-10,
                   f"Invalid Cell 5 {name} probability sum")


def _v18_gate_adjustment(in_db, z_fm, w_graft, gate_gamma):
    """Compare only active candidates with finite consensus after self-masking."""
    _v18_check(math.isfinite(gate_gamma) and gate_gamma >= 0., "Invalid gate gamma")
    if z_fm is None:
        return None, 0.
    db, fm = np.asarray(in_db, bool), np.asarray(z_fm, dtype=np.float64)
    _v18_check(fm.ndim == 1 and fm.shape == db.shape, "Misaligned FM consensus")
    finite = np.isfinite(fm)
    active_db, active_nov = db & finite, ~db & finite
    if not active_db.any() or not active_nov.any():
        return None, 0.
    margin = float(fm[active_db].max() - fm[active_nov].max())
    eff_gamma = gate_gamma * min(1., w_graft / 1.25)
    return margin, float(np.clip(eff_gamma * margin * .5, -1.5, 1.5)) if eff_gamma else 0.


def _v19_extend_slate(slate, extras, sources, v11b_mod):
    """Copy the full replay slate, preserving its tail and every original index."""
    if not extras:
        return slate
    smiles = [r["smiles"] for r in extras]
    keys = [r["v13_key"] for r in extras]
    _v18_check(len(set(keys)) == len(keys) and set(keys).isdisjoint(slate["v13_keys"]),
               "Duplicate RRF extension")
    kinds = [r["sources"][0] if "in_db" in r and "rk_rrf" not in r and r.get("sources")
             else "rrf" for r in extras]
    db = np.asarray([r.get("in_db", False) for r in extras], bool)
    _v18_check(all(flag == (kind == "his64") and
                   (kind == "rrf" or (kind in ("regio", "his64") and r["sources"] == [kind]))
                   for flag, kind, r in zip(db, kinds, extras)), "Invalid Cell 5 provenance")
    # Delay all Ertl work on an expanded query until the zero-mass rows are gone.
    expanded = any(k != "rrf" for k in kinds)
    ertl = {} if expanded else _v19_extra_ertl(smiles, v11b_mod)
    all_keys = [*slate["v13_keys"], *keys]

    def pad(values):
        return np.pad(np.asarray(values), (0, len(keys)))

    arms = [(w, dict(diag, p2_full=pad(diag["p2_full"]), p3_full=pad(diag["p3_full"])))
            for w, diag in slate["arm_diags"]]
    provenance = [sources.get(k, []) for k in all_keys]
    if expanded:
        provenance = [*slate.get("sources", provenance[:len(slate["all_smis"])]),
                      *(r["sources"] for r in extras)]
    extended = dict(slate, all_smis=[*slate["all_smis"], *smiles], v13_keys=all_keys,
                    sources=provenance, ertl_map={**slate["ertl_map"], **ertl},
                    in_db_full=np.r_[slate["in_db_full"], db], arm_diags=arms,
                    rrf_start=len(slate["all_smis"]), final_sc=pad(slate["final_sc"]),
                    ch_sc=pad(slate["ch_sc"]))
    if expanded:
        extended["cell5_kinds"] = np.asarray(kinds)
    return extended


def _v19_extra_ertl(smiles, v11b_mod):
    ertl, ok = v11b_mod._compute_ertl_npscore_map(sorted(smiles))
    _v18_check(ok and all(math.isfinite(ertl.get(s, math.nan)) for s in smiles), "Ertl scoring failed")
    return ertl


def _v19_prune_extras(updated):
    """A zero-mass entrant cannot influence Ertl normalization or fill the top 25."""
    start = updated["rrf_start"]
    keep = np.any([(a["p3_full"] > 0) | (a["p2_full"] > 0)
                   for _, a in updated["arm_diags"]], axis=0)
    fitted = "cell5_kinds" in updated and "meta_p2" in updated
    if fitted:
        keep |= (updated["meta_p2"] > 0.) | (updated["meta_p3"] > 0.)
    keep[:start] = True
    if not keep.all():
        for key in ("all_smis", "v13_keys", "sources"):
            updated[key] = [v for v, take in zip(updated[key], keep, strict=True) if take]
        for key in ("in_db_full", "final_sc", "ch_sc"):
            updated[key] = updated[key][keep]
        if fitted:
            for key in ("meta_p2", "meta_p3"):
                updated[key] = updated[key][keep]
        for _, arm in updated["arm_diags"]:
            for key in ("p2_full", "p3_full"):
                arm[key] = arm[key][keep]
        if "cell5_kinds" in updated:
            updated["cell5_kinds"] = updated["cell5_kinds"][keep[start:]]
        else:
            updated["ertl_map"] = {s: updated["ertl_map"].get(s, 0.) for s in updated["all_smis"]}


def update_v18_probabilities(slate, active, raw, w_graft=1.25, *, z_fm=None, gate_gamma=1.2,
                             rrf_nov_cap=.25, rrf_gate_include=False, enable_rrf_expand=True,
                             neural_signals=None, base_rrf_blend: float = 0.0,
                             base_rrf_k: float = 12.0, w_graft_c2: float | None = None,
                             w_graft_c2_hi: float | None = None, adapt_p1_hi: float = 0.55,
                             adapt_p1_lo: float = 0.25,
                             w_graft_c3: float | None = None, clamp_active_only: bool = False,
                             meta_config: dict | None = None, meta_columns: dict | None = None,
                             fixed_logit_head: bool = False, preserve_head_var: bool = False,
                             cell5_regio_nov_cap=.25, cell5_regio_min_z=.25,
                             his64_min_margin=.75, his64_max_mass=.35, his64_temp=1., scored=None):
    """Score I first. Extra rows follow I in raw and occupy the full slate's tail."""
    _validate_base_rrf(base_rrf_blend, base_rrf_k)
    c2 = w_graft if w_graft_c2 is None else w_graft_c2
    c3 = w_graft if w_graft_c3 is None else w_graft_c3
    _validate_adaptive_c2(c2, w_graft_c2_hi, adapt_p1_hi, adapt_p1_lo)
    c2 = _effective_c2(slate, c2, w_graft_c2_hi, adapt_p1_hi, adapt_p1_lo)
    _validate_weight("w_graft_c3", c3)
    active = np.asarray(active, dtype=np.int64)
    raw = np.asarray(raw, dtype=np.float64)
    db = np.asarray(slate["in_db_full"], bool)
    arms = slate["arm_diags"]
    n, start = len(active), slate.get("rrf_start", len(db))
    base_n = slate.get("base_n", start)
    kinds = slate.get("cell5_kinds")
    expanded = kinds is not None
    has_his = db[start:].any()
    fm = None if z_fm is None else np.asarray(z_fm, float)
    _v18_check(math.isfinite(w_graft) and w_graft >= 0 and len(arms) == 3
               and np.allclose([w for w, _ in arms], [.5, .35, .15], atol=1e-12, rtol=0.)
               and 0 <= rrf_nov_cap <= 1 and 0 <= base_n <= start <= len(db)
               and active.ndim == 1 and raw.shape == (n + len(db) - start,) and np.isfinite(raw).all()
               and (fm is None or fm.shape == raw.shape)
               and (np.array_equal(db[start:], kinds == "his64") if expanded else not has_his)
               and len(np.unique(active)) == n and ((0 <= active) & (active < start)).all(),
               "Invalid active indices or signal")
    if neural_signals is None:
        s3, s2 = _v19_head_signals(raw, np.r_[db[active], db[start:]], n, 3.5)
    else:
        s3, s2 = neural_signals
        _v18_check(s3.shape == raw.shape and s2.shape == (raw.shape if has_his else active.shape)
                   and np.isfinite(s3).all() and np.isfinite(s2).all(), "Invalid neural signals")
    fm_margin, delta_gate = _v18_gate_adjustment(db[active], None if fm is None else fm[:n],
                                                 w_graft, gate_gamma)
    for _, diag in arms:
        _v19_p2_drift(diag["p2_full"], diag["p2_full"], db, base_n)
        if expanded:
            _cell5_check_heads(diag["p2_full"], diag["p3_full"])
            _v18_check(not np.any(diag["p2_full"][start:]) and not np.any(diag["p3_full"][start:]),
                       "Expected zero-padded Cell 5 heads")
    if has_his:
        scored = np.ones(raw.shape, bool) if scored is None else np.asarray(scored, bool)
        _v18_check(scored.shape == raw.shape, "Misaligned scored mask")
        targets, shares = _cell5_his_weights(s2, db, active, start, scored, his64_min_margin, his64_temp)
        donors = active[db[active]]

    def fund(p2, p3, original_p3):
        # Cell 5 may draw from all scored incumbent novels, including the
        # original v11e2 beams. The legacy RRF donor rule stays separate.
        _v19_fund_novels(original_p3, p3, db, 0, active, s3, fm, c3, cell5_regio_nov_cap,
                         recipients=kinds == "regio", min_z=cell5_regio_min_z)
        if has_his:
            for head in (p2, p3):
                _cell5_fund_his(head, donors, targets, shares, his64_max_mass)
        _cell5_check_heads(p2, p3)

    if meta_config is not None:
        updated = _v21_meta_update(slate, active, raw, fm, meta_config, meta_columns,
                                   fund=fund if expanded else None)
        return _v21_clamp(slate, updated, active) if clamp_active_only else updated
    if not (c2 or c3 or delta_gate) or (not np.any(s3[:n]) and not delta_gate):
        return slate
    final, challenge = np.zeros(len(db)), np.zeros(len(db))
    new_arms = []
    prior = dict(base_rrf_blend=base_rrf_blend, base_rrf_k=base_rrf_k)
    if fixed_logit_head:
        prior["fixed_logit_head"] = True
    if preserve_head_var:
        prior["preserve_head_var"] = True
    for weight, diag in arms:
        p2, _ = _v18_head(diag["p2_full"], active, s2[:n], c2, db, **prior)
        p3, _ = _v18_head(diag["p3_full"], active, s3[:n], c3, **prior)
        fraction = _v19_fund_novels(np.asarray(diag["p3_full"], float), p3, db, base_n, active,
                                    s3, fm, c3, rrf_nov_cap if enable_rrf_expand else 0.,
                                    recipients=kinds == "rrf" if expanded else None)
        if expanded:
            fund(p2, p3, np.asarray(diag["p3_full"], float))
        moved = _v19_p2_drift(diag["p2_full"], p2, db, base_n)
        new_arms.append((weight, dict(diag, p2_full=p2, p3_full=p3, moved_p2=moved,
                                      rrf_lambda=fraction)))
    if rrf_gate_include and any(a["rrf_lambda"] for _, a in new_arms):
        include = np.r_[np.ones(n, bool), kinds == "rrf"] if expanded else slice(None)
        fm_margin, delta_gate = _v18_gate_adjustment(np.r_[db[active], db[start:]][include],
                                                     fm[include], w_graft, gate_gamma)
    shift, delta = slate["gate_shift"] + delta_gate, slate["selective_r1_delta"]
    for weight, diag in new_arms:
        p2, p3 = diag["p2_full"], diag["p3_full"]
        _v18_check(0 <= diag["p_gate"] <= 1, "Invalid gate probability")
        gate = float(np.clip(diag["p_gate"], 1e-6, 1 - 1e-6))
        logit = np.log(gate / (1. - gate))
        for dest, offset in ((final, shift), (challenge, shift + delta)):
            w = 1. / (1. + np.exp(-np.clip(logit + offset, -30., 30.)))
            dest += weight * (w * p2 + (1. - w) * p3)
    _v18_check(all(np.isfinite(v).all() and abs(v.sum() - 1.) < 1e-6
                   for v in (final, challenge)), "Invalid mixture")
    updated = dict(slate, final_sc=final, ch_sc=challenge, arm_diags=new_arms,
                   fm_margin=fm_margin, delta_gate=delta_gate)
    if start < len(db):
        _v19_prune_extras(updated)
    return _v21_clamp(slate, updated, active) if clamp_active_only else updated


def _v18_lpt(queries):
    """Balance scan count and decoder sequence lengths. A lone query uses one GPU."""
    def cost(q):
        return sum(len(s) + 32 for s in q["smis"]) * max(1, len(q["specs"]))

    bins, load = [[], []], [0, 0]
    for q in sorted(queries, key=lambda item: (-cost(item), item["mid"])):
        i = int(load[0] > load[1])
        bins[i].append(q)
        load[i] += cost(q)
    return bins


def _score_specgnn(queries, assets, device, *, mode, chunk_size, deadline):
    """Use the same calibrated v5 scans and WS37 peak tensors as IsoCross."""
    import v19_isocross_xxl_runtime as iso
    import v20_specgnn_runtime as gnn

    models = []
    for fold, path in enumerate(v18_model_paths(assets, _SPECGNN)):
        _v18_budget(deadline)
        net = gnn.load_specgnn_checkpoint(path, device, fold=fold)
        _v18_check(net.format == "q8", f"Expected Q8 SpecGNN checkpoint: {path}")
        _v18_check(not models or models[0].cfg == net.cfg, "Inconsistent SpecGNN configurations")
        models.append(net)

    rows = []
    for q in queries:
        _v18_budget(deadline)
        names = np.asarray(q["smis"], dtype=str)
        db = np.asarray(q["in_db"], dtype=bool)
        _v18_check(names.ndim == 1 and names.shape == db.shape, "SpecGNN candidate alignment error")
        scores = np.full(len(names), np.nan, dtype=np.float32)
        rows.append(scores)
        scans = q.get("specs", q.get("rows", q.get("row")))
        if isinstance(scans, dict):
            scans = [scans]
        _v18_check(scans is not None and all(str(sp.get("molecule_id", q["mid"])) == str(q["mid"])
                                             for sp in scans), "SpecGNN scan roster mismatch")
        obs = iso.acquisitions(iso.normalize(scans))
        if not obs["peaks"].any():
            continue
        batch = iso.collate([obs])
        groups = (db, ~db) if mode == "split" else (np.ones_like(db),)
        if "cell5_start" in q:
            # SpecGNN also attends across the slate. Overwrite the incumbent
            # positions with their original context after scoring the tail.
            n = q["cell5_start"]
            groups += tuple(mask & (np.arange(len(names)) < n)
                            for mask in groups if mask[:n].any() and mask[n:].any())
        for mask in groups:
            if not mask.any():
                continue
            values = gnn.score_candidates(models, batch, names[mask].tolist(), device,
                                          chunk_size=chunk_size)
            _v18_check(values.shape == (int(mask.sum()),), "SpecGNN output shape mismatch")
            scores[mask] = np.where(np.isfinite(values) & (values > -1.e8), values, np.nan)
    return rows


def _v21_instruments(ids):
    _v18_check(isinstance(ids, (list, tuple))
               and all(type(i) is int and i in (1, 2, 3) for i in ids)
               and len(set(ids)) == len(ids), "Invalid mist_tta_inst_ids")
    return tuple(ids)


def _v21_mist_channels(run, queries, assets, families, ids, prefixes, features, columns):
    labels = {1: ("tims", "timsTOF"), 2: ("orb", "Orbitrap"), 3: ("qtof", "QTOF")}
    channels = []
    for family in families:
        paths = v18_model_paths(assets, family)
        prefix = prefixes.get(family, "m15" if family == "mist15" else "m19")
        wanted = [i for i, (tag, _) in labels.items() if f"{prefix}_{tag}" in features]
        if family == "mist15":
            # Batch the optional WS57 probes so the legacy reader loads only once.
            variants = list(queries)
            for i in wanted:
                label = labels[i][1]
                variants.extend(dict(q, specs=[dict(sp, instrument_type=label, inst=label, inst_id=i)
                                               for sp in q["specs"]]) for q in queries)
            values = run(family, score_mist, paths, variants)
            channels.append(values[:len(queries)])
            for pos, i in enumerate(wanted, 1):
                columns[f"{prefix}_{labels[i][0]}"] = values[pos*len(queries):(pos+1)*len(queries)]
        else:
            by_id = {}
            kwargs = {} if ids == (2, 3) else dict(mist_tta_inst_ids=ids)
            if wanted:
                kwargs.update(extra_inst_ids=wanted, instrument_scores=by_id)
            channels.append(run(family, functools.partial(score_mist, **kwargs), paths, queries))
            for i in wanted:
                columns[f"{prefix}_{labels[i][0]}"] = by_id[i]
        if family in features:
            columns[family] = channels[-1]
    return channels


def _cell5_xxl(run, score_xxl, name, paths, queries, all_rows, *, full_extras=True):
    """Keep incumbent attention intact and score the tail in full context in one load."""
    batch, anchors = [], {}
    for i, q in enumerate(queries):
        mask = np.ones_like(q["in_db"], bool) if all_rows else q["in_db"]
        if "cell5_start" in q:
            anchors[i] = dict(q, in_db=mask & (np.arange(len(mask)) < q["cell5_start"]))
            if full_extras:
                mask = np.ones_like(mask)
        batch.append(dict(q, in_db=mask) if mask is not q["in_db"] else q)
    # IsoCross pools across SMILES and attends to other candidates. A second mask
    # in this same batch gives the original logits even if no extra qualifies.
    rows = run(name, score_xxl, paths, batch + list(anchors.values()))
    _v18_check(len(rows) == len(batch) + len(anchors), "IsoCross context mismatch")
    for i, original in zip(anchors, rows[len(batch):], strict=True):
        n = queries[i]["cell5_start"]
        rows[i] = np.concatenate((original[..., :n], rows[i][..., n:]), axis=-1)
    return rows[:len(batch)]


def _v18_score_shard(queries, assets, device, deadline, *, w_xxl_nov=0., w_specgnn: float = 0.0,
                     specgnn_mode: str = "joint", specgnn_chunk: int = 32,
                     mist_tta_inst_ids: tuple[int, ...] = (2, 3), use_mist15: bool | None = None,
                     use_r316_s2p: bool = True, r316_s2p_both: bool = False,
                     fm_p2s_tta: bool = False, meta_features=(), active_fms: tuple[str, ...] | None = None,
                     score_p2s: bool = True, score_s2p: bool = True, score_mist: bool = True,
                     score_xxl: bool = True, enable_s2p_prefix_cache: bool = False):
    import torch

    _validate_readers(w_xxl_nov, w_specgnn, specgnn_mode, specgnn_chunk)
    timings = {}

    def run(name, fn, arg, batch=queries):
        _v18_budget(deadline)
        begin = time.time()
        result = fn(batch, arg, device)
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        timings[name] = round(time.time() - begin, 3)
        _v18_budget(deadline)
        return result

    manifest = _v19_read_manifest(assets)
    selected = _v19_scoring_plan(manifest, use_mist15=use_mist15)
    split = use_r316_s2p and f"{_R316_S2P}/fold0.pt" in manifest["files"]
    read_gnn = _needs_specgnn(w_specgnn, meta_features)
    meta = _v21_check_meta_readers(meta_features, manifest, selected, split, read_gnn)
    active = _active_fm_names(active_fms, score_p2s, score_s2p)
    score_mist = score_mist or meta["mist"]
    score_xxl = score_xxl or meta["xxl"]
    _check_reader_slots(manifest, active, score_mist, score_xxl)
    prefixes = manifest.get("ws57_prefixes", {})
    ids = _v21_instruments(mist_tta_inst_ids)
    if read_gnn:
        _verify_specgnn(Path(assets), manifest["files"])
    columns = {}
    fm_opts = {"deadline_ts": deadline}
    if active_fms is not None or not (score_p2s and score_s2p):
        fm_opts.update(active_fms=active, score_p2s=score_p2s, score_s2p=score_s2p)
    if enable_s2p_prefix_cache:
        fm_opts["enable_s2p_prefix_cache"] = True
    if not use_r316_s2p or r316_s2p_both or fm_p2s_tta:
        fm_opts.update(use_r316_s2p=use_r316_s2p, r316_s2p_both=r316_s2p_both, fm_p2s_tta=fm_p2s_tta)
    if meta_features:
        fm_opts.update(meta_columns=columns, meta_features=meta_features)
    # These two readers use in_db for internal calibration only. All SMILES
    # still enter the readers, and the actual DB flags stay on the main query.
    calibrated = [dict(q, in_db=q["in_db"] & (np.arange(len(q["smis"])) < q["incumbent_n"]))
                  if "cell5_start" in q else q for q in queries]
    fms, mist_channels = {}, []
    m15 = xxl = [None] * len(queries)
    if active or meta["fm"]:
        fms = run("fm", functools.partial(score_fms, **fm_opts), assets, calibrated)
    if score_mist:
        mist_channels = _v21_mist_channels(run, calibrated, assets, selected["mist"], ids,
                                          prefixes, meta_features, columns)
        m15 = _v19_mist_mean(mist_channels)
    if score_xxl:
        from v19_isocross_xxl_runtime import score_xxl as read_xxl
        paths = [path for family in selected["xxl"] for path in v18_model_paths(assets, family)]
        # Only the IsoCross attention mask changes. Other readers keep the DB flags.
        xxl = _cell5_xxl(run, read_xxl, "xxl", paths, queries, bool(w_xxl_nov))
    # WS57 fits on raw, independently attended contexts. A slice of the all-row
    # logits is not the DB-only score. Ten-fold results are ordered real, synth.
    if meta_features and score_xxl:
        iso = [f for f in (_XXL, _WAVE3_XXL) if f in selected["xxl"]]
        for j, family in enumerate(iso):
            label = prefixes.get(family, "xxl19" if family == _XXL else "xxl19synth")
            for mode in ("db", "all"):
                column = f"{label}_{mode}"
                if column not in meta_features:
                    continue
                if bool(w_xxl_nov) == (mode == "all"):
                    columns[column] = [a[j] if len(iso) == 2 else a for a in xxl]
                else:
                    columns[column] = _cell5_xxl(run, read_xxl, column, v18_model_paths(assets, family),
                                                 queries, mode == "all", full_extras=False)
    if read_gnn:
        reader = functools.partial(_score_specgnn, mode=specgnn_mode, chunk_size=specgnn_chunk,
                                   deadline=deadline)
        gnn = run("specgnn", reader, assets)
        _v18_check(len(gnn) == len(queries), "SpecGNN row mismatch")
    _v18_check(set(fms) == set(active) and
               all(len(r) == len(queries) for r in [*fms.values(), m15, xxl]), "Worker row mismatch")
    rows = {}
    for i, q in enumerate(queries):
        row = dict(fms={k: v[i] for k, v in fms.items()}, mist=m15[i])
        if len(mist_channels) > 1:
            row["mist_channels"] = tuple(channel[i] for channel in mist_channels)
        if np.ndim(xxl[i]) == 2:
            row["xxl"], row["xxl_synth"] = xxl[i]
        else:
            row["xxl"] = xxl[i]
        if read_gnn:
            row["specgnn"] = gnn[i]
        if meta_features:
            row["meta_columns"] = {name: columns[name][i] for name in meta_features if name in columns}
        rows[q["mid"]] = row
    return rows, timings


def _v18_worker(job_path, out_path):
    import torch
    with open(job_path, "rb") as fh:
        queries, assets, gpu, deadline, *options = pickle.load(fh)
    _v18_budget(deadline)
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    # Leave at least 1.5 GB of the 12 GB budget for CUDA context and non-pool allocations.
    cap = 10_500_000_000
    torch.cuda.set_per_process_memory_fraction(min(1., cap / props.total_memory), device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    rows, timings = _v18_score_shard(queries, assets, device, deadline, **(options[0] if options else {}))
    peak = torch.cuda.max_memory_reserved(device)
    _v18_check(peak <= cap, "V18 worker exceeded allocator limit")
    meta = dict(device=str(device), gpu=props.name, queries=len(rows), peak_reserved_bytes=peak,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device), seconds=timings,
                precision="fp16 FM, fp32 residuals", bf16=False)
    _atomic_bytes(out_path, pickle.dumps((rows, meta), protocol=pickle.HIGHEST_PROTOCOL))


def _v18_score_workers(queries, assets, tmp_dir, deadline, *, active_fms: tuple[str, ...] | None = None,
                       score_p2s: bool = True, score_s2p: bool = True, score_mist: bool = True,
                       score_xxl: bool = True, enable_s2p_prefix_cache: bool = False, **reader_options):
    import torch
    if active_fms is not None or not all((score_p2s, score_s2p, score_mist, score_xxl)):
        reader_options.update(active_fms=active_fms, score_p2s=score_p2s, score_s2p=score_s2p,
                              score_mist=score_mist, score_xxl=score_xxl)
    if enable_s2p_prefix_cache:
        reader_options["enable_s2p_prefix_cache"] = True
    _v18_check(torch.cuda.device_count() >= 2, "Two T4 GPUs required")
    gc.collect()
    for gpu in range(2):
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    results, stats = {}, []
    with tempfile.TemporaryDirectory(prefix="v18_score_", dir=tmp_dir) as wd:
        pending = {}
        try:
            for gpu, shard in enumerate(_v18_lpt(queries)):
                if not shard:
                    continue
                _v18_budget(deadline)
                job, out = (Path(wd) / f"{gpu}_{s}.pkl" for s in ("in", "out"))
                args = (shard, assets, gpu, deadline)
                if reader_options:
                    args += (reader_options,)
                job.write_bytes(pickle.dumps(args, protocol=pickle.HIGHEST_PROTOCOL))
                proc = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                                         "--score-shard", str(job), str(out)], env=env)
                pending[proc] = (out, {q["mid"] for q in shard})
            while pending:
                _v18_budget(deadline)
                for proc in tuple(pending):
                    code = proc.poll()
                    if code is None:
                        continue
                    out, ids = pending.pop(proc)
                    if code:
                        raise RuntimeError(f"GPU worker {out.stem} exited with {code}")
                    with out.open("rb") as fh:
                        rows, meta = pickle.load(fh)
                    _v18_check(set(rows) == ids and ids.isdisjoint(results), "Wrong worker roster")
                    results.update(rows)
                    stats.append(meta)
                if pending:
                    time.sleep(min(.2, _v18_budget(deadline)))
        finally:
            for proc in pending:
                if proc.poll() is None:
                    proc.kill()
            for proc in pending:
                proc.wait()
    return results, sorted(stats, key=lambda r: r["device"])


def _v18_test_path(test_path=None):
    if test_path is not None:
        return Path(test_path)
    for base in (Path("/kaggle/input"), Path("/kaggle/input/competitions")):
        pq = base / _V18_COMP / "test.parquet"
        if pq.is_file():
            return pq
    raise FileNotFoundError(f"Missing {_V18_COMP}/test.parquet")


def _v19_check_capture(payload, generation, rec, sources_raw):
    """A legacy or missing RRF capture may still use the incumbent-only path."""
    if payload.get("capture_only") or generation.get("capture_only"):
        _v18_check(payload.get("capture_only") and "rrf_rows" not in payload
                   and payload.get("n_passes") == generation.get("n_passes", 1) == 1
                   and generation.get("sources_sha256", payload.get("sources_sha256"))
                   == payload.get("sources_sha256") == hashlib.sha256(sources_raw).hexdigest()
                   and not generation.get("enable_extra") and not generation.get("enable_regio"),
                   "Mismatched pristine capture, pass count or sources")
    elif "rrf_rows" not in payload:
        return {}
    else:
        _v18_check(payload.get("n_passes") == generation.get("n_passes", 1) == 1
                   and generation.get("single_pass_optb", True)
                   and not generation.get("rrf_capture_failed")
                   and set(payload["rrf_rows"]) == set(payload["unlocked"])
                   and generation.get("sources_sha256", payload["sources_sha256"])
                   == payload["sources_sha256"] == hashlib.sha256(sources_raw).hexdigest(),
                   "Mismatched RRF capture, pass count or sources")
    for stats in (payload["optb_stats"], rec["optb_stats"]):
        _v18_check(stats.get("optb_status") == "applied"
                   and stats.get("optb_max_base_feat_diff") == stats.get("optb_max_p2_new") == 0.,
                   "Unverified Option B capture")
    return payload.get("rrf_rows", {})


def _v19_plan(slate, rows, source_map, max_db_cands, max_nov_cands, max_cands):
    """Reuse snapshot keys before adding any rows. Return I in stable score order."""
    scores = np.asarray(slate["final_sc"], float)
    db = np.asarray(slate["in_db_full"], bool)
    keys = slate["v13_keys"]
    _v18_check(len(slate["all_smis"]) == len(keys) == len(db) and scores.shape == db.shape
               and scores.ndim == 1 and np.isfinite(scores).all(), "Unaligned slate")
    order = np.argsort(-scores, kind="stable")
    by_key = {}
    for i in order:
        key = keys[i]
        if key and (key not in by_key or (db[i] and not db[by_key[key]])):
            by_key[key] = i
    unique = np.asarray([i for i in order if by_key.get(keys[i]) == i], np.int64)
    if max_cands is not None:
        # Explicit legacy width reproduces the stock 2:1 split and backfill.
        ix = select_active_slate(scores[unique], db[unique], max_cands)
        return unique[ix], [], 0
    _v19_widths(max_db_cands, max_nov_cands)
    selected = set(unique[db[unique]][:max_db_cands])
    seen = set()
    extras, overflow = [], 0
    for row in sorted(rows, key=lambda r: r["rk_rrf"]):
        key = row["v13_key"]
        names = row["sources"]
        _v18_check(key and 1 <= row["rk_rrf"] and (row["rk_rrf"] <= 24 or "regio" in names)
                   and names and set(names) == set(source_map.get(key, ()))
                   and key == t1000_key(row["smiles"]), "Invalid RRF candidate or source union")
        if key in seen or (key in by_key and db[by_key[key]]):
            continue
        seen.add(key)
        if len(seen) > max_nov_cands:
            overflow += 1
        elif key in by_key:
            selected.add(by_key[key])
        else:
            extras.append(row)
    # RRF overlaps consume one novel slot. Fill vacancies only after all regio rows.
    for i in unique[~db[unique]]:
        if len(seen) >= max_nov_cands:
            break
        if keys[i] not in seen:
            seen.add(keys[i])
            selected.add(i)
    return np.asarray([i for i in order if i in selected], np.int64), extras, overflow


def _v18_queries(frame, slates, sources, max_cands=None, *, rrf_rows=None, max_db_cands=128,
                 max_nov_cands=128, enable_rrf_expand=True):
    parsed = parse_v18_spectra(frame)
    queries = []
    for mid, s in slates.items():
        db = np.asarray(s["in_db_full"], bool)
        _v18_check(len(s["all_smis"]) == len(s["v13_keys"]) == len(db), "Unaligned slate")
        ranked = (rrf_rows or {}).get(mid, ())
        if max_cands is None and (not ranked or (not enable_rrf_expand and
                                                 max_nov_cands >= int((~db).sum()) + len(ranked))):
            # Capture every original position, even when two SMILES share a key.
            # Deduplication belongs to the final CSV, after the readers run.
            idx = select_active_slate(s["final_sc"], db, max_db_cands=max_db_cands,
                                      max_nov_cands=max_nov_cands)
            extras, overflow = [], 0
        else:
            idx, extras, overflow = _v19_plan(s, ranked, sources[mid], max_db_cands,
                                              max_nov_cands, max_cands)
            if not enable_rrf_expand:
                extras = []
        if "sources" in s and not ranked:
            _v18_check(len(s["sources"]) == len(db), "Unaligned captured sources")
            src = [s["sources"][i] for i in idx]
        else:
            src = [sources[mid].get(s["v13_keys"][i], []) for i in idx]
        _v18_check(all(names or db[i] for names, i in zip(src, idx)), "Unknown novel beam source")
        queries.append(dict(parsed[mid], mid=mid, active=idx, incumbent_n=len(idx), extras=extras,
                            in_db=np.pad(db[idx], (0, len(extras))), rrf_overflow=overflow,
                            sources=src + [r["sources"] for r in extras],
                            smis=[s["all_smis"][i] for i in idx] + [r["smiles"] for r in extras],
                            base_scores=np.pad(np.asarray(s["final_sc"])[idx], (0, len(extras)))))
    return queries


_HIS64_POOLS = ("/kaggle/tmp/his_pool.parquet", "/kaggle/working/his_pool.parquet")


def _cell5_validate_expansion(enable_cell5_regio, cell5_regio_max_cands, cell5_regio_top_seeds,
                              cell5_regio_nov_cap, cell5_regio_min_z, cell5_regio_max_wall_s,
                              enable_his64_promote, his64_pool_path, his64_max_extra,
                              his64_min_margin, his64_max_mass, his64_temp):
    for name, flag in (("enable_cell5_regio", enable_cell5_regio),
                       ("enable_his64_promote", enable_his64_promote)):
        _v18_check(type(flag) is bool, f"Invalid {name}")
    for name, value in (("cell5_regio_max_cands", cell5_regio_max_cands),
                        ("cell5_regio_top_seeds", cell5_regio_top_seeds),
                        ("his64_max_extra", his64_max_extra)):
        _v18_check(type(value) is int and value > 0, f"Invalid {name}")
    _v18_check(his64_max_extra <= 40, "Invalid his64_max_extra")
    _v18_check(his64_pool_path is None or (isinstance(his64_pool_path, str)
               and his64_pool_path.strip() and "\0" not in his64_pool_path), "Invalid his64_pool_path")
    for name, value in (("cell5_regio_nov_cap", cell5_regio_nov_cap), ("his64_max_mass", his64_max_mass)):
        _v18_check(_finite_number(value) and 0. <= value <= 1., f"Invalid {name}")
    for name, value in (("cell5_regio_max_wall_s", cell5_regio_max_wall_s), ("his64_temp", his64_temp)):
        _v18_check(_finite_number(value) and value > 0., f"Invalid {name}")
    _validate_weight("cell5_regio_min_z", cell5_regio_min_z)
    _validate_weight("his64_min_margin", his64_min_margin)


def _cell5_pool_keys(s, q):
    # Cell 4 captured T1000 keys for the full slate, including inactive positions.
    keys = set(filter(None, s["v13_keys"]))
    keys.update(r["v13_key"] for r in q["extras"])
    missing = [sm for sm, key in zip(s["all_smis"], s["v13_keys"], strict=True) if not key]
    return keys, missing


def _cell5_append(q, rows):
    if not rows:
        return
    q.setdefault("cell5_start", len(q["smis"]))
    q["extras"].extend(rows)
    q["smis"].extend(r["smiles"] for r in rows)
    q["sources"].extend(r["sources"] for r in rows)
    q["in_db"] = np.r_[q["in_db"], [r["in_db"] for r in rows]]
    q["base_scores"] = np.pad(q["base_scores"], (0, len(rows)))


def _cell5_candidates(smiles, seen, kind, cap, known_keys=None):
    rows = []
    known_keys = known_keys or {}
    for sm in smiles:
        if not isinstance(sm, str):
            continue
        try:
            key = known_keys.get(sm) or t1000_key(sm)
        except (TypeError, ValueError, RuntimeError):
            continue
        if key and key not in seen:
            seen.add(key)
            rows.append(dict(smiles=sm, v13_key=key, in_db=kind == "his64", sources=[kind]))
            if len(rows) == cap:
                break
    return rows


def _cell5_his_pool(path, unlocked):
    """Assign raw one-based ranks before discarding invalid or duplicate molecules."""
    import pandas as pd
    import pyarrow.parquet as pq

    fields = pq.read_schema(path).names
    col = next((c for c in ("his_rank", "ver30_score", "final_score", "his_score", "rank", "score")
                if c in fields), None)
    _v18_check(col and {"molecule_id", "smiles"} <= set(fields), "Invalid HIS pool schema")
    pool = pd.read_parquet(path, columns=["molecule_id", "smiles", col])
    ids = pool["molecule_id"].astype(str)
    order = pd.to_numeric(pool[col], errors="coerce").to_numpy(float)
    smiles = pool["smiles"].to_numpy()
    is_rank = col in ("his_rank", "rank")
    by_id = {}
    for mid, indices in ids.groupby(ids, sort=False).indices.items():
        if mid not in unlocked:
            continue
        values = order[indices]
        pos = indices[np.argsort(values if is_rank else -values, kind="stable")]
        ranks = order[pos] if is_rank else np.arange(1, len(pos) + 1)
        tail = np.isfinite(order[pos]) & (ranks >= 25) & (ranks <= 64) & (ranks == np.floor(ranks))
        by_id[mid] = smiles[pos[tail]]
    return by_id


def _cell5_add_his(queries, slates, path, cap, receipt):
    paths = (path,) if path is not None else _HIS64_POOLS
    pool = next((Path(p) for p in paths if Path(p).is_file()), None)
    receipt["his64_pool_found"] = pool is not None
    if pool is None:
        return
    receipt["his64_pool_path"] = str(pool)
    try:
        by_id = _cell5_his_pool(pool, slates)
    except (OSError, ValueError, TypeError) as exc:
        receipt["his64_pool_error"] = str(exc)[:300]
        return
    for q in queries:
        mid = q["mid"]
        if mid in by_id:
            seen, missing = _cell5_pool_keys(slates[mid], q)
            seen.update(filter(None, map(t1000_key, missing)))
            _cell5_append(q, _cell5_candidates(by_id[mid], seen, "his64", cap))


def _cell5_regio_worker(pipe, cap):
    """Run chemistry in a killable process. Send each completed query immediately."""
    with pipe:
        import regio_local_search_v19 as regio
        # The bundled index checks both its SHA-256 and RDKit version. Avoid
        # enumerating the same 1,000 tautomers again for each cached edit.
        index = regio._index()
        pipe.send("ready")
        while (job := pipe.recv()) is not None:
            mid, seeds, seen, missing = job
            try:
                seen.update(filter(None, map(t1000_key, missing)))
                rows = regio.search_query(seeds, seen, max_per_seed=cap, max_total_per_query=cap)
                extras = _cell5_candidates((r["smiles"] for r in rows), seen, "regio", cap, index)
            except Exception as exc:
                pipe.send((mid, [], type(exc).__name__))
            else:
                pipe.send((mid, extras, None))


def _cell5_add_regio(queries, slates, cap, top_seeds, wall_s, receipt):
    import multiprocessing as mp

    begin = time.monotonic()
    stop = begin + wall_s - .015  # reserve time to reap the single CPU process
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = None
    completed = 0

    def receive():
        remaining = stop - time.monotonic()
        if remaining <= 0. or not parent.poll(remaining):
            raise TimeoutError
        value = parent.recv()
        if time.monotonic() >= stop:
            raise TimeoutError
        return value

    try:
        if time.monotonic() >= stop:
            return
        worker = ctx.Process(target=_cell5_regio_worker, args=(child, cap), daemon=True)
        worker.start()
        child.close()
        _v18_check(receive() == "ready", "Regio worker startup failed")
        for q in queries:
            if time.monotonic() >= stop:
                break
            s = slates[q["mid"]]
            order = np.argsort(-np.asarray(s["final_sc"]), kind="stable")[:top_seeds]
            keys, missing = _cell5_pool_keys(s, q)
            parent.send((q["mid"], [s["all_smis"][i] for i in order], keys, missing))
            mid, rows, error = receive()
            _v18_check(mid == q["mid"], "Regio worker order changed")
            if error:
                receipt.setdefault("cell5_regio_errors", {})[mid] = error
            _cell5_append(q, rows)
            completed += 1
            receipt["cell5_regio_mols"] += int(bool(rows))
            receipt["cell5_regio_added"] += len(rows)
    except TimeoutError:
        pass
    except (EOFError, OSError, RuntimeError, ValueError, pickle.PicklingError) as exc:
        receipt["cell5_regio_error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        child.close()
        if worker is not None and worker.pid is not None:
            if worker.is_alive():
                worker.kill()
            worker.join()
            worker.close()
        parent.close()
        receipt["cell5_regio_skipped"] = len(queries) - completed
        receipt["cell5_regio_elapsed_s"] = round(time.monotonic() - begin, 4)


def _v18_serialize(header, rows, replacements):
    lines = [header]
    for mid, (old, raw) in rows.items():
        if mid in replacements and replacements[mid] != old:
            eol = "\r\n" if raw.endswith(b"\r\n") else "\n"
            buf = io.StringIO(newline="")
            csv.writer(buf, lineterminator=eol).writerow([mid, ";".join(replacements[mid])])
            raw = buf.getvalue().encode("utf-8")
        lines.append(raw)
    return b"".join(lines)


def _v21_validate_changed(smis):
    _v18_check(len(smis) == 25, "Expected 25 unlocked predictions")
    keys = {t1000_key(s) for s in smis}
    _v18_check("" not in keys and len(keys) == 25, "Invalid SMILES or duplicate T1000 key")


def _v18_validate_csv(data, base_rows, roster, unlocked, deadline, fallback_ids=(), *,
                      verify_noop=False):
    _, rows = _v18_csv(data)
    fallbacks = set(fallback_ids)
    _v18_check(list(rows) == list(base_rows) and set(rows) == roster
               and fallbacks <= unlocked <= roster, "Roster mismatch")
    checked = locked = changed = 0
    for mid, (smis, raw) in rows.items():
        _v18_budget(deadline)
        old, original = base_rows[mid]
        _v18_check(1 <= len(old) <= 25 and all(s.strip() for s in old),
                   "Invalid locked predictions" if mid not in unlocked else "Invalid baseline predictions")
        if mid not in unlocked:
            _v18_check(raw == original, "Locked row changed")
            locked += 1
            continue
        if mid in fallbacks or smis == old:
            _v18_check(raw == original, "Preserved unlocked row changed")
            # The legacy zero-weight check also audits complete, untouched rows.
            if mid in fallbacks or not verify_noop or len(smis) < 25:
                continue
        else:
            changed += 1
        _v21_validate_changed(smis)
        checked += len(smis)
    return dict(rows=len(rows), locked_row_diffs=0, smiles_checked=checked,
                unlocked_smiles_checked=checked, locked_rows_verified_byte_equal=locked,
                changed_unlocked_rows=changed, unchanged_unlocked_rows=len(unlocked) - changed,
                fallback_rows_verified_byte_equal=len(fallbacks),
                invalid_smiles=0, t1000_duplicates=0, rdkit="2026.03.3")


def _v18_rerun():
    return os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() not in {
        "", "false", "0", "off", "no"}


def _v19_measure_p2(before, after):
    """Independently compare the heads entering replay to the immutable capture."""
    if before is after and "arm_diags" not in before and "in_db_full" not in before:
        # WS41's verification-only rows carry no heads. No entries enter the graft.
        empty = np.empty(0)
        return [_v19_p2_drift(empty, empty, np.empty(0, bool), 0) for _ in range(3)]
    db = np.asarray(after["in_db_full"], bool)
    n = len(before["in_db_full"])
    pad = len(db) - n
    tail_db = [src == ["his64"] for src in after["sources"][n:]] if pad and "sources" in after else [False]*pad
    _v18_check(pad >= 0 and len(before["arm_diags"]) == len(after["arm_diags"]) == 3
               and np.array_equal(db[:n], before["in_db_full"])
               and np.array_equal(db[n:], tail_db),
               "Changed replay DB flags or arm count")
    return [_v19_p2_drift(np.pad(old["p2_full"], (0, pad)), new["p2_full"], db,
                          before.get("base_n", len(db) - pad))
            for (_, old), (_, new) in zip(before["arm_diags"], after["arm_diags"], strict=True)]


def _check_reader_slots(manifest, active, score_mist, score_xxl):
    """Compact packs may omit only readers that this call can skip."""
    if manifest.get("model_version") == "6":
        required = set(active)
        if score_mist:
            required.add(_WAVE3_MIST)
        if score_xxl:
            required.add(_XXL)
        missing = required - manifest["selection"].keys()
        _v18_check(not missing, f"Missing Model /6 readers: {sorted(missing)}")


def _v21_check_meta_readers(names, manifest, plan, split, specgnn):
    """Resolve explicit meta features independently of the weighted reader mix."""
    names = set(names)
    mist = {"mist", "z_m15"}
    xxl = {"xxl", "z_xxl"}
    supported = {"raw", "z_fm"}
    if specgnn:
        supported.update(("specgnn", "z_gnn"))
    if len(plan["xxl"]) == 2:
        xxl.add("xxl_synth")
    prefixes = manifest.get("ws57_prefixes", {})
    for family in plan["mist"]:
        label = prefixes.get(family, "m15" if family == "mist15" else "m19")
        mist.add(family)
        mist.update(f"{label}_{tag}" for tag in ("tims", "orb", "qtof"))
    for family in plan["xxl"]:
        label = prefixes.get(family, "xxl19" if family == _XXL else "xxl19synth")
        xxl.update(f"{label}_{tag}" for tag in ("db", "all"))
    fm = _fm_features(manifest, plan, split)
    missing = names - supported - mist - xxl - fm.keys()
    _v18_check(not missing, f"Unavailable meta features: {sorted(missing)}")
    return dict(mist=bool(names & mist), xxl=bool(names & xxl),
                fm={(fm[k][0], fm[k][3]) for k in names & fm.keys()})


def _needs_specgnn(weight, features):
    return bool(weight or "specgnn" in features or "z_gnn" in features)


def _reader_plan(manifest, selected, split, meta_features, fm_plan, directions, weights):
    read_gnn = _needs_specgnn(weights.get("w_specgnn"), meta_features)
    meta = _v21_check_meta_readers(meta_features, manifest, selected, split, read_gnn)
    active = tuple(k for k, w in fm_plan.items() if w and (weights["w_fm"] or "z_fm" in meta_features))
    mist = bool(weights["w_m15"] or meta["mist"])
    xxl = bool(weights["w_xxl_db"] or weights["w_xxl_nov"] or meta["xxl"])
    _check_reader_slots(manifest, active, mist, xxl)
    options = {}
    if len(active) != len(fm_plan):
        options["active_fms"] = active
    if not mist:
        options["score_mist"] = False
    if not xxl:
        options["score_xxl"] = False
    skipped = []
    if not mist:
        skipped.extend(selected["mist"] or (_WAVE3_MIST,))
    if not xxl:
        skipped.extend(selected["xxl"] or (_XXL,))
    # The serving flags control the weighted mix. Raw meta columns can add a
    # single instrument or direction without enabling that pass on every FM.
    used = meta["fm"] | {(k, i) for k in active for i, w in enumerate(directions) if w}
    used_fms = {k for k, _ in used}
    skipped.extend(k for k in fm_plan if k not in used_fms)
    for i, direction in enumerate(("p2s", "s2p")):
        if not directions[i]:
            options["score_" + direction] = False
        if not any(idx == i for _, idx in used):
            skipped.append(direction)
        else:
            skipped.extend(f"{k}.{direction}" for k in used_fms if (k, i) not in used)
    return options, sorted(skipped)


def _v21_replay_query(q, s, sources, baseline, blend, v11b_mod, detail, **params):
    """Return only a complete proposal. The caller commits it after all checks."""
    n = q["incumbent_n"]
    extended = _v19_extend_slate(s, q["extras"], sources, v11b_mod)
    upd = update_v18_probabilities(extended, q["active"], blend["raw"],
                                   z_fm=blend["z_fm"], neural_signals=blend.get("neural_signals"),
                                   scored=blend.get("scored"), **params)
    unchanged = upd is extended
    if unchanged:
        upd, output = s, baseline
        fm_margin, delta_gate = _v18_gate_adjustment(q["in_db"][:n], blend["z_fm"][:n],
                                                     params["w_graft"], params["gate_gamma"])
    else:
        fm_margin, delta_gate = upd["fm_margin"], upd["delta_gate"]
        if "cell5_kinds" in upd:
            promoted = upd["all_smis"][upd["rrf_start"]:]
            if promoted:
                upd["ertl_map"].update(_v19_extra_ertl(promoted, v11b_mod))
        output = replay_v18_order(upd, upd["final_sc"], upd["ch_sc"], v11b_mod)
    _v21_validate_changed(output)
    appended = len(upd["all_smis"]) - len(s["all_smis"])
    diff = np.asarray(upd["final_sc"]) - np.pad(s["final_sc"], (0, appended))
    detail.update(rrf_appended=appended, rrf_lambda=[a.get("rrf_lambda", 0.) for _, a in upd["arm_diags"]],
                  fm_margin=fm_margin, delta_gate=delta_gate, no_update=unchanged,
                  p2_novel_mass_moved=_v19_measure_p2(s, upd),
                  max_score_delta=float(np.max(np.abs(diff))),
                  rank_changes=sum(x != y for x, y in zip(output, baseline)) + abs(len(output)-len(baseline)))
    if "cell5_kinds" in upd:
        kinds = upd["cell5_kinds"]
        detail["rrf_appended"] = int((kinds == "rrf").sum())
        if "cell5_regio_promoted" in detail:
            detail["cell5_regio_promoted"] = int((kinds == "regio").sum())
        if "his64_promoted" in detail:
            detail["his64_promoted"] = int((kinds == "his64").sum())
    return output


def run_v18_supergraft_cell5(v18_assets_dir=None, *, v11b_mod=None, work_dir=_V18_WORK,
                             tmp_dir=_V18_TMP, test_path=None, deadline_hours=8.65,
                             deadline=None, rerun=None, max_cands=None, w_graft=1.25, w_fm=.65,
                             w_m15=.20, w_xxl_db=.15, w_xxl_nov=0., gate_gamma=1.2,
                             max_db_cands=128, max_nov_cands=None, enable_rrf_expand=True,
                             clamp_active_only: bool = False,
                             mist_tta_inst_ids: tuple[int, ...] = (2, 3),
                             use_mist15: bool | None = None, use_r316_s2p: bool = True,
                             r316_s2p_both: bool = False, fm_p2s_tta: bool = False,
                             enable_s2p_prefix_cache: bool = False,
                             fm_weights: dict[str, float] | None = None,
                             fm_dir_weights: tuple[float, float] = (.5, .5),
                             w_graft_c2: float | None = None, w_graft_c3: float | None = None,
                             w_graft_c2_hi: float | None = None, adapt_p1_hi: float = 0.55,
                             adapt_p1_lo: float = 0.25,
                             meta_config: dict | None = None, fixed_logit_head: bool = False,
                             preserve_head_var: bool = False,
                             rrf_nov_cap=.25, rrf_gate_include=False,
                             base_rrf_blend: float = 0.0, base_rrf_k: float = 12.0,
                             w_specgnn: float = 0.0, specgnn_mode: str = "joint",
                             specgnn_chunk: int = 32,
                             w_rrf_blend: float = 0.0, rrf_k: float = 4.0,
                             rrf_clip: float = 6.0, raw_clip: float = 3.5,
                             enable_cell5_regio: bool = False,
                             cell5_regio_max_cands: int = 24, cell5_regio_top_seeds: int = 6,
                             cell5_regio_nov_cap: float = 0.25, cell5_regio_min_z: float = 0.25,
                             cell5_regio_max_wall_s: float = 10.0,
                             enable_his64_promote: bool = False, his64_pool_path: str | None = None,
                             his64_max_extra: int = 40, his64_min_margin: float = 0.75,
                             his64_max_mass: float = 0.35, his64_temp: float = 1.0):
    """Preserve failed query rows. Restore the complete backup on global failure."""
    started = time.time()
    rerun = _v18_rerun() if rerun is None else bool(rerun)
    work, tmp = Path(work_dir), Path(tmp_dir)
    record = work / "v18-supergraft-record.json"
    submission = work / "submission.csv"
    generation = dict(_V18_HOOKS.get(str(tmp.resolve()), {}))
    receipt = dict(status="started", stage="inputs", rerun=rerun, workers=[], queries={},
                   per_query_fallbacks=0, total_unscored_in_top25=0,
                   generation=generation, regio_mols=generation.get("regio_mols", 0),
                   regio_candidates_added=generation.get("regio_candidates_added", 0),
                   regio_elapsed_s=generation.get("regio_elapsed_s", 0.))
    if "n_passes" in generation:
        receipt["n_passes"] = generation["n_passes"]

    def log():
        receipt["elapsed_s"] = round(time.time() - started, 3)
        _atomic_bytes(record, (json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) +
                               "\n").encode("utf-8"))
        print(f"[v18] {receipt['status']} stage={receipt['stage']} elapsed={receipt['elapsed_s']}s",
              flush=True)

    try:
        deadline = _v18_limit(work, deadline, deadline_hours)
        _v18_budget(deadline)
        _cell5_validate_expansion(enable_cell5_regio, cell5_regio_max_cands, cell5_regio_top_seeds,
                                  cell5_regio_nov_cap, cell5_regio_min_z, cell5_regio_max_wall_s,
                                  enable_his64_promote, his64_pool_path, his64_max_extra,
                                  his64_min_margin, his64_max_mass, his64_temp)
        expansion, counts = {}, {}
        if enable_cell5_regio:
            receipt.update(enable_cell5_regio=True, cell5_regio_mols=0, cell5_regio_added=0,
                           cell5_regio_elapsed_s=0., cell5_regio_max_cands=cell5_regio_max_cands,
                           cell5_regio_top_seeds=cell5_regio_top_seeds,
                           cell5_regio_max_wall_s=float(cell5_regio_max_wall_s))
            counts["cell5_regio_promoted"] = 0
            expansion.update(cell5_regio_nov_cap=float(cell5_regio_nov_cap),
                             cell5_regio_min_z=float(cell5_regio_min_z))
        if enable_his64_promote:
            receipt.update(enable_his64_promote=True, his64_pool_found=False, his64_cands_scored=0,
                           his64_mols_promoted=0, his64_cands_promoted=0, his64_max_extra=his64_max_extra)
            counts["his64_promoted"] = 0
            expansion.update(his64_min_margin=float(his64_min_margin), his64_max_mass=float(his64_max_mass),
                             his64_temp=float(his64_temp))
        receipt.update(expansion)
        # Older enriched captures used a 24-row shortlist. Pristine v21 has no
        # added writers and scores all incumbents by default.
        if max_nov_cands is None:
            max_nov_cands = 24 if generation.get("enable_extra") else 128
        _v19_widths(max_db_cands, max_nov_cands)
        if not enable_rrf_expand and use_mist15 is None:
            use_mist15 = False
        _v18_check(all(type(flag) is bool for flag in (clamp_active_only, use_r316_s2p,
                   r316_s2p_both, fm_p2s_tta, fixed_logit_head, preserve_head_var, enable_s2p_prefix_cache))
                   and (use_mist15 is None or type(use_mist15) is bool),
                   "Invalid v21 reader flags")
        mist_tta_inst_ids = _v21_instruments(mist_tta_inst_ids)
        meta_features = _v21_validate_meta(meta_config)
        fm_plan, directions = _fm_weight_plan(fm_weights, fm_dir_weights)
        c2 = w_graft if w_graft_c2 is None else w_graft_c2
        c3 = w_graft if w_graft_c3 is None else w_graft_c3
        _validate_adaptive_c2(c2, w_graft_c2_hi, adapt_p1_hi, adapt_p1_lo)
        graft = bool(c2 or w_graft_c2_hi or c3 or (w_graft and gate_gamma) or meta_config is not None)
        _validate_neural_params(w_rrf_blend, rrf_k, rrf_clip, raw_clip)
        _validate_base_rrf(base_rrf_blend, base_rrf_k)
        _validate_readers(w_xxl_nov, w_specgnn, specgnn_mode, specgnn_chunk)
        prior = dict(base_rrf_blend=float(base_rrf_blend), base_rrf_k=float(base_rrf_k),
                     fixed_logit_head=fixed_logit_head, preserve_head_var=preserve_head_var)
        w_xxl_nov, w_specgnn, specgnn_chunk = float(w_xxl_nov), float(w_specgnn), int(specgnn_chunk)
        weights = dict(w_fm=w_fm, w_m15=w_m15, w_xxl_db=w_xxl_db, w_xxl_nov=w_xxl_nov)
        reader_options = {}
        if enable_s2p_prefix_cache:
            reader_options["enable_s2p_prefix_cache"] = True
            receipt["enable_s2p_prefix_cache"] = True
        if w_graft_c2_hi is not None:
            receipt.update(w_graft_c2_hi=float(w_graft_c2_hi), adapt_p1_hi=float(adapt_p1_hi),
                           adapt_p1_lo=float(adapt_p1_lo))
        if meta_features:
            reader_options["meta_features"] = meta_features
        if mist_tta_inst_ids != (2, 3):
            reader_options["mist_tta_inst_ids"] = mist_tta_inst_ids
        if not use_r316_s2p:
            reader_options["use_r316_s2p"] = False
        if r316_s2p_both:
            reader_options["r316_s2p_both"] = True
        if fm_p2s_tta:
            reader_options["fm_p2s_tta"] = True
        if w_xxl_nov:
            reader_options["w_xxl_nov"] = w_xxl_nov
        read_gnn = _needs_specgnn(w_specgnn, meta_features)
        if read_gnn:
            weights["w_specgnn"] = w_specgnn
            reader_options.update(w_specgnn=w_specgnn, specgnn_mode=specgnn_mode,
                                  specgnn_chunk=specgnn_chunk)
        neural = dict(w_rrf_blend=float(w_rrf_blend), rrf_k=float(rrf_k),
                      rrf_clip=float(rrf_clip), raw_clip=float(raw_clip),
                      specgnn_mode=specgnn_mode, specgnn_chunk=specgnn_chunk)
        _v18_check(all(_finite_number(w) and w >= 0 for w in (w_graft, c2, c3, gate_gamma, *weights.values()))
                   and 0 <= rrf_nov_cap <= 1.,
                   "Invalid scoring weights")
        receipt.update(deadline=deadline, weights=dict(weights, w_graft=w_graft, gate_gamma=gate_gamma),
                       w_graft_c2=c2, w_graft_c3=c3, clamp_active_only=clamp_active_only,
                       mist_tta_inst_ids=list(mist_tta_inst_ids), fm_p2s_tta=fm_p2s_tta,
                       fm_weights=fm_plan, fm_dir_weights=list(directions),
                       meta_config=json.loads(json.dumps(meta_config, allow_nan=False)),
                       max_cands=max_cands, max_db_cands=max_db_cands, max_nov_cands=max_nov_cands,
                       enable_rrf_expand=enable_rrf_expand, rrf_nov_cap=rrf_nov_cap,
                       rrf_gate_include=rrf_gate_include, rrf_active_channels=0,
                       specgnn_non_degenerate=False, specgnn_elapsed_s=0., **prior, **neural)
        base = (work / "submission.v11e2_base.csv").read_bytes()
        _v18_check(submission.read_bytes() == base, "Cell 4 output changed before scoring")
        header, rows = _v18_csv(base)
        receipt["base_sha256"] = hashlib.sha256(base).hexdigest()
        import pandas as pd
        frame = pd.read_parquet(_v18_test_path(test_path))
        _v18_check(not frame["molecule_id"].isna().any(), "Null molecule ID")
        roster = set(frame["molecule_id"].astype(str))
        _v18_check(roster == set(rows) and (rerun or len(roster) == 400), "Invalid test roster")
        capture = (tmp / "v18_unlocked_slates.pkl").read_bytes()
        if "capture_sha256" in generation:
            _v18_check(hashlib.sha256(capture).hexdigest() == generation["capture_sha256"],
                       "Stale capture for this Option B pass")
        payload = pickle.loads(capture)
        del capture
        slates = payload["slates"]
        unlocked = set(payload["unlocked"])
        _v18_check(unlocked <= roster and len(unlocked) == len(payload["unlocked"])
                   and unlocked == set(slates) and (rerun or unlocked), "Unlocked roster mismatch")
        rec = json.loads((work / "v11-record.json").read_bytes())
        _v18_check(rec["post_sha"] == receipt["base_sha256"][:16] and rec["status"] == "applied"
                   and len(unlocked) == rec["n_unlocked"] and len(rows) - len(unlocked) == rec["n_locked"]
                   and not rec["use_bio5_c2"] and rec["n_bio5_nonzero"] == 0, "Wrong backbone record")
        for mid, s in slates.items():
            _v18_check(rows[mid][0] == s["base_v11e2_out_smis"], "Stale captured baseline")
            _v18_check(1 <= len(rows[mid][0]) <= 25 and all(x.strip() for x in rows[mid][0]),
                       "Invalid unlocked baseline")
        receipt.update(n_unlocked=len(unlocked), n_locked=len(rows) - len(unlocked),
                       optb_stats=payload["optb_stats"], pristine_optb_stats=rec["optb_stats"],
                       keep1_stats=payload["keep1_stats"])
        changes = {}
        fallback_ids = set()
        if graft and slates:
            receipt["stage"] = "assets"
            assets = resolve_v18_assets_dir(v18_assets_dir)
            manifest = verify_v18_manifest(assets, w_specgnn=float(read_gnn), require_mist15=use_mist15)
            selected = _v19_scoring_plan(manifest, use_mist15=use_mist15)
            if use_mist15 is not None and _WAVE3_MIST in selected["mist"]:
                reader_options["use_mist15"] = use_mist15
            receipt["use_mist15"] = "mist15" in selected["mist"]
            split = use_r316_s2p and f"{_R316_S2P}/fold0.pt" in manifest["files"]
            receipt.update(use_r316_s2p=split, r316_s2p_both=split and r316_s2p_both)
            choices, skipped = _reader_plan(manifest, selected, split, meta_features, fm_plan, directions, weights)
            reader_options.update(choices)
            if skipped or manifest.get("model_version") == "6":
                receipt["skipped_readers"] = skipped
            read_mist = choices.get("score_mist", True)
            read_xxl = choices.get("score_xxl", True)
            receipt["manifest_sha256"] = _v18_sha256(assets / V18_MANIFEST)
            receipt["verified_models"] = sum(path.endswith(".pt") and
                                             (receipt["use_mist15"] or not path.startswith("mist15/")) and
                                             (read_gnn or path not in _SPECGNN_FOLDS)
                                             for path in manifest["files"])
            dual_xxl = read_xxl and len(selected["xxl"]) == 2
            receipt["model_families"] = _v19_record_families(selected)
            if read_gnn:
                receipt["model_families"]["specgnn"] = _SPECGNN
            _v18_check(not receipt["generation"].get("sources_failed"), "Lost provenance")
            sources_raw = (tmp / "v18_optb_gen_sources.json").read_bytes()
            sources = json.loads(sources_raw)
            rrf_rows = _v19_check_capture(payload, generation, rec, sources_raw)
            receipt["rrf_captured"] = bool(rrf_rows)
            queries = _v18_queries(frame, slates, sources, max_cands, rrf_rows=rrf_rows,
                                   max_db_cands=max_db_cands, max_nov_cands=max_nov_cands,
                                   enable_rrf_expand=enable_rrf_expand and rrf_nov_cap > 0.)
            # A DB hit takes precedence over a generator proposing the same key.
            if enable_his64_promote:
                _cell5_add_his(queries, slates, his64_pool_path, his64_max_extra, receipt)
            if enable_cell5_regio:
                _cell5_add_regio(queries, slates, cell5_regio_max_cands, cell5_regio_top_seeds,
                                 float(cell5_regio_max_wall_s), receipt)
            receipt["stage"] = "workers"
            # Leave the notebook 300 seconds for graft, validation and rollback.
            worker_stop = deadline - 300. if (work / ".t0").is_file() else deadline
            receipt["worker_deadline"] = worker_stop
            _v18_budget(worker_stop)
            scores, receipt["workers"] = _v18_score_workers(queries, assets, tmp, worker_stop,
                                                            **reader_options)
            if read_gnn:
                receipt["specgnn_elapsed_s"] = round(sum(
                    worker["seconds"]["specgnn"] for worker in receipt["workers"]), 3)
            _v18_budget(worker_stop)
            _v18_check(set(scores) == unlocked, "Incomplete worker results")
            if v11b_mod is None:
                import v11b_zerodilute_optb as v11b_mod
            receipt["stage"] = "graft"
            observed = set()
            for q in queries:
                _v18_budget(deadline)
                mid = q["mid"]
                s = slates[mid]
                n = q["incumbent_n"]
                _v18_check((scores[mid].get("xxl_synth") is not None) == dual_xxl,
                           "IsoCross worker channels differ from manifest")
                _v18_check((scores[mid].get("specgnn") is not None) == read_gnn,
                           "SpecGNN worker channel differs from configuration")
                _v18_check(not read_mist or scores[mid].get("mist") is not None, "Missing MIST scores")
                _v18_check(not read_xxl or scores[mid].get("xxl") is not None, "Missing IsoCross-XXL scores")
                if w_rrf_blend and read_mist:
                    _v18_check(len(scores[mid].get("mist_channels", (scores[mid]["mist"],)))
                               == len(selected["mist"]), "MIST worker channels differ from manifest")
                row = scores[mid].copy()
                columns = dict(row.pop("meta_columns", {}))
                blend = combine_v18_scores(q["in_db"], q["sources"], incumbent_n=n,
                                           cell5_expanded="cell5_start" in q,
                                           fm_weights=fm_weights, fm_dir_weights=fm_dir_weights,
                                           **row, **weights, **neural)
                if meta_features:
                    for name in meta_features:
                        if name in row or name in blend:
                            columns[name] = row[name] if name in row else blend[name]
                    missing = set(meta_features) - columns.keys()
                    _v18_check(not missing, f"Worker missing meta features: {sorted(missing)}")
                count = blend.get("rrf_active_channels", 0)
                receipt["rrf_active_channels"] = max(receipt["rrf_active_channels"], count)
                stats = blend["stats"]
                if read_mist and selected["mist"] == (_WAVE3_MIST,):
                    stats[_WAVE3_MIST] = stats.pop("mist15")
                if read_xxl and selected["xxl"] == (_WAVE3_XXL,):
                    stats[_WAVE3_XXL] = stats.pop(_XXL)
                observed.update(k for k, item in stats.items() if item["std"] > 1e-6)
                detail = dict(active=len(q["smis"]), active_db=int(q["in_db"].sum()), incumbent_n=n,
                              active_novel=int((~q["in_db"]).sum()), rrf_overflow=q["rrf_overflow"],
                              rrf_active_channels=count, rrf_scored=q.get("cell5_start", len(q["smis"])) - n,
                              parse_fallback=q["parse_fallback"], masked=blend["masked"], stats=stats,
                              raw_std=_v18_std(blend["raw"][:n]), **counts, **_v21_sigmas(s, q["active"]))
                if enable_his64_promote:
                    detail["his64_scored"] = (int((q["in_db"][n:] & blend["scored"][n:]).sum())
                                               if "scored" in blend else 0)
                    receipt["his64_cands_scored"] += detail["his64_scored"]
                baseline = rows[mid][0]
                try:
                    eff_c2 = _effective_c2(s, c2, w_graft_c2_hi, adapt_p1_hi, adapt_p1_lo)
                    if w_graft_c2_hi is not None:
                        detail["eff_c2"] = eff_c2
                    output = _v21_replay_query(
                        q, s, sources[mid], baseline, blend, v11b_mod, detail,
                        w_graft=w_graft, w_graft_c2=eff_c2, w_graft_c3=c3, gate_gamma=gate_gamma,
                        rrf_nov_cap=rrf_nov_cap, rrf_gate_include=rrf_gate_include,
                        enable_rrf_expand=enable_rrf_expand, clamp_active_only=clamp_active_only,
                        meta_config=meta_config, meta_columns=columns, **prior, **expansion)
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    output = baseline
                    fallback_ids.add(mid)
                    receipt["per_query_fallbacks"] += 1
                    detail.update(fallback_reason=f"{type(exc).__name__}: {exc}"[:500],
                                  no_update=True, rank_changes=0, rrf_appended=0, max_score_delta=0.)
                    if expansion:
                        detail["p2_novel_mass_moved"] = _v19_measure_p2(s, s)
                else:
                    if enable_his64_promote:
                        receipt["his64_mols_promoted"] += int(detail["his64_promoted"] > 0)
                        receipt["his64_cands_promoted"] += detail["his64_promoted"]
                    if output != baseline:
                        changes[mid] = output
                scored = set(q["smis"])
                detail["unscored_in_top25"] = sum(sm not in scored for sm in output[:25])
                receipt["total_unscored_in_top25"] += detail["unscored_in_top25"]
                receipt["queries"][mid] = detail
                _v18_budget(deadline)
            if w_graft_c2_hi is not None:
                effective = [d["eff_c2"] for d in receipt["queries"].values() if "eff_c2" in d]
                if effective:
                    receipt["eff_c2"] = dict(min=min(effective), mean=float(np.mean(effective)), max=max(effective))
            required = {f"{k}.{d}" for k in choices.get("active_fms", fm_plan)
                        for d, weight in zip(("p2s", "s2p"), directions) if weight}
            if read_mist:
                required.add(selected["mist"][0])
            if read_gnn:
                required.add("specgnn")
                receipt["specgnn_non_degenerate"] = "specgnn" in observed
            xxl_channels = set(selected["xxl"]) if read_xxl else set()
            receipt["degenerate_channels"] = sorted((required | xxl_channels) - observed)
            _v18_check(rerun or (required <= observed and (not xxl_channels or observed & xxl_channels)),
                       "Missing or degenerate visible scores")
        elif not graft:
            receipt["no_op"] = "zero weight"
            for mid, s in slates.items():
                sigma = (_v21_sigmas(s, np.arange(len(s["in_db_full"]))) if "arm_diags" in s
                         else dict(sigma_p2=[], sigma_p3=[]))
                count = len(rows[mid][0])
                receipt["total_unscored_in_top25"] += count
                receipt["queries"][mid] = dict(no_update=True, max_score_delta=0., rank_changes=0,
                                               unscored_in_top25=count, **sigma,
                                               fm_margin=None, delta_gate=0., rrf_appended=0,
                                               rrf_scored=0, p2_novel_mass_moved=_v19_measure_p2(s, s),
                                               **counts)
        receipt["stage"] = "verification"
        result = _v18_serialize(header, rows, changes)
        receipt.update(_v18_validate_csv(result, rows, roster, unlocked, deadline, fallback_ids,
                                         verify_noop=not graft and not payload.get("capture_only")))
        receipt["changed_rows"] = sum(smis != rows[m][0] for m, smis in changes.items())
        receipt["output_sha256"] = hashlib.sha256(result).hexdigest()
        receipt["stage"] = "commit"
        _v18_budget(deadline)
        if result != base:
            _atomic_bytes(submission, result)
        _v18_check(submission.read_bytes() == result, "Submission readback failed")
        _v18_budget(deadline)
        receipt.update(status="ok", stage="complete")
        log()
        return receipt
    except Exception as exc:
        restore_v11e2_base(work)
        receipt.update(status="restored", error=type(exc).__name__, message=str(exc)[:500],
                       output_sha256=_v18_sha256(submission))
        try:
            log()
        except Exception as log_error:
            print(f"[v18] Restored baseline. Could not record failure: {log_error}", flush=True)
        if not rerun:
            raise
        return receipt


apply_v18_supergraft_cell5 = run_v18_supergraft_cell5


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--score-shard":
        raise SystemExit("Use run_v18_supergraft_cell5 from the notebook.")
    _v18_worker(sys.argv[2], sys.argv[3])
