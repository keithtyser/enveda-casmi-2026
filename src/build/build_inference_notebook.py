"""Build an offline Model /6 Kaggle notebook from the pinned WS58 v21.0 release.

    python build_v21_sniper_notebook.py --config shot.json --out-dir slot_1

Use a flat JSON object of Cell 5 overrides or nest them under "_V21_PARAMS".
The latter form also accepts kernel_id, title, cell4_limit_s and cell5_deadline_h.
CLI values override these four settings. Omitted weights use v21.0 defaults.
"""

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
import re

import v18_supergraft_overlay as overlay


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "templates" / "v21_0"
SOURCE_NAME = "casmi26_v21_0_clean_fullslate_t4x2.ipynb.template"
SOURCE_SHA = "f63c24e77d5f74631cfa8a362713d829d3586b76823bfb6171c305b490c8e565"
METADATA_SHA = "8edef45233241f5fc3b32817d94e514bd4467b203a5e880bd031ed764accd834"
PREFIX_BYTES = 32439
PREFIX_SHA = "ff4eb4f7039cbaa0de298c4a8746ec5fad4b7cd23ef223f10073700950175b78"
MODEL = "keithtyser/casmi26-v18-assets-v1/PyTorch/v18-supergraft/6"
KERNEL_ID = "keithtyser/casmi26-v21-sniper-t4x2"
TITLE = "CASMI26 v21 Sniper T4x2"
SLOT = ROOT / "slot_v21_sniper_t4x2"


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected WS58 template at {old!r}")
    return text.replace(old, new)


def _cell4(source, limit_s, deadline_h):
    # The decoder, commit guard and Cell 5 must all use the same notebook clock.
    substitutions = (
        ("8.65 * 3600", f"{deadline_h} * 3600"),
        ("deadline_hours=29160 / 3600", f"deadline_hours={limit_s} / 3600"),
        ("deadline=_v18_deadline,", f"deadline=_v18_deadline, cell4_limit_s={limit_s},"),
        ("/v18-supergraft/5'", "/v18-supergraft/6'"),
        ("p.name == '5'", "p.name == '6'"),
        (
            "    _v18_files = _v18json.loads((_v18_dir / 'v18_supergraft_manifest.json').read_text())['files']",
            """    _v18_manifest = _v18json.loads((_v18_dir / 'v18_supergraft_manifest.json').read_text())
    if _v18_manifest.get('model_version') != '6':
        raise ValueError('Expected Model /6')
    _v18_files = _v18_manifest['files']""",
        ),
    )
    for old, new in substitutions:
        source = _replace_once(source, old, new)
    return source


def _validate_params(params):
    # Keep paths, deadlines, rerun mode and backbone modules under notebook control.
    signature = inspect.signature(overlay.run_v18_supergraft_cell5)
    blocked = {"v18_assets_dir", "v11b_mod", "work_dir", "tmp_dir", "test_path",
               "deadline", "deadline_hours", "rerun"}
    bad = set(params) - (signature.parameters.keys() - blocked)
    if bad:
        raise ValueError(f"Unknown or reserved Cell 5 parameters: {sorted(bad)}")
    bound = signature.bind(**params)
    bound.apply_defaults()
    p = bound.arguments
    for name, parameter in signature.parameters.items():
        if isinstance(parameter.default, bool) and type(p[name]) is not bool:
            raise ValueError(f"Invalid flag {name}")
    features = overlay._v21_validate_meta(p["meta_config"])
    if ((p["use_mist15"] is not False and p["use_mist15"] is not None)
            or overlay._needs_specgnn(p["w_specgnn"], features)):
        raise ValueError("Model /6 has no MIST15 or SpecGNN checkpoints")
    if p["max_cands"] is not None and (type(p["max_cands"]) is not int or p["max_cands"] < 1):
        raise ValueError("Invalid max_cands")
    overlay._v19_widths(p["max_db_cands"], 128 if p["max_nov_cands"] is None else p["max_nov_cands"])
    overlay._v21_instruments(p["mist_tta_inst_ids"])
    overlay._fm_weight_plan(p["fm_weights"], p["fm_dir_weights"])
    for validator in (overlay._validate_neural_params, overlay._validate_base_rrf,
                      overlay._validate_readers, overlay._cell5_validate_expansion):
        validator(**{key: p[key] for key in inspect.signature(validator).parameters})
    for name in ("w_fm", "w_m15", "w_xxl_db", "w_graft", "gate_gamma", "rrf_nov_cap"):
        overlay._validate_weight(name, p[name])
    if p["rrf_nov_cap"] > 1:
        raise ValueError("Invalid rrf_nov_cap")
    for name in ("w_graft_c2", "w_graft_c3"):
        if p[name] is not None:
            overlay._validate_weight(name, p[name])
    c2 = p["w_graft"] if p["w_graft_c2"] is None else p["w_graft_c2"]
    overlay._validate_adaptive_c2(c2, p["w_graft_c2_hi"], p["adapt_p1_hi"], p["adapt_p1_lo"])


def _cell5(source, overrides, deadline_h):
    # Read the pinned dict literals without executing any notebook code.
    defaults, verifier = source.split("def _verify_v18_submission", 1)
    call = ast.parse(defaults).body[0].value
    params = {arg.arg: ast.literal_eval(arg.value) for arg in call.keywords}
    params.update(enable_s2p_prefix_cache=False, w_graft_c2_hi=None, adapt_p1_lo=0.25, adapt_p1_hi=0.55,
                  enable_cell5_regio=False, enable_his64_promote=False)
    if not isinstance(overrides, dict):
        raise ValueError("_V21_PARAMS must be a JSON object")
    params.update(json.loads(json.dumps(overrides, sort_keys=True, allow_nan=False)))
    _validate_params(params)
    for key in ("fm_dir_weights", "mist_tta_inst_ids"):
        params[key] = tuple(params[key])
    fields = "".join(f"    {name}={value!r},\n" for name, value in params.items())
    verifier = _replace_once(verifier, "deadline_hours=8.65,", f"deadline_hours={deadline_h},")
    return f"_V21_PARAMS = dict(\n{fields})\n\ndef _verify_v18_submission{verifier}"


def build(source=REFERENCE, dest=SLOT, *, params=None, kernel_id=KERNEL_ID, title=TITLE,
          cell4_limit_s: int = 28080, cell5_deadline_h: float = 8.80):
    """Write only the notebook and metadata. Return the notebook SHA-256."""
    if (type(cell4_limit_s) is not int or type(cell5_deadline_h) not in (float, int)
            or not 0 < cell4_limit_s / 3600 < cell5_deadline_h < 9):
        raise ValueError("Require 0 < cell4_limit_s / 3600 < cell5_deadline_h < 9")
    if not isinstance(kernel_id, str) or not re.fullmatch(r"[a-z0-9-]+/[a-z0-9]+(?:-[a-z0-9]+)*", kernel_id):
        raise ValueError("Expected kernel_id in owner/slug form")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Expected a nonempty title")
    source, dest = Path(source), Path(dest)
    name = kernel_id.split("/")[1].replace("-", "_") + ".ipynb"
    template = source / SOURCE_NAME
    if not template.exists():
        template = template.with_suffix("")  # Original WS58 release folder.
    original = template.read_bytes()
    metadata = (source / "kernel-metadata.json").read_bytes()
    prefix = original[:PREFIX_BYTES]
    if (hashlib.sha256(original).hexdigest() != SOURCE_SHA
            or hashlib.sha256(metadata).hexdigest() != METADATA_SHA
            or hashlib.sha256(prefix).hexdigest() != PREFIX_SHA):
        raise ValueError("Input differs from the pinned WS58 notebook package")
    nb, meta = json.loads(original), json.loads(metadata)
    cells = nb["cells"]
    deadline_h = "8.80" if cell5_deadline_h == 8.80 else repr(cell5_deadline_h)
    cells[4]["source"] = _cell4(cells[4]["source"], cell4_limit_s, deadline_h)
    cells[5]["source"] = _cell5(cells[5]["source"], {} if params is None else params, deadline_h)
    for i, cell in enumerate(cells):
        compile(cell["source"], f"cell_{i}", "exec")
    suffix = json.dumps(cells[4:], separators=(",", ":")).encode("utf-8")
    result = prefix + suffix[1:] + b"}"
    if json.loads(result) != nb:
        raise ValueError("Notebook integrity check failed")
    meta.update(id=kernel_id, title=title, code_file=name, model_sources=[MODEL],
                is_private=True, enable_gpu=True, enable_internet=False, machine_shape="NvidiaTeslaT4")
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() in {source.resolve(), REFERENCE.resolve()} or any(
        f.name not in {name, "kernel-metadata.json"} or not f.is_file() or f.is_symlink()
        for f in dest.iterdir()
    ):
        raise ValueError("Use a dedicated output folder for each notebook")
    (dest / name).write_bytes(result)
    (dest / "kernel-metadata.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    return hashlib.sha256(result).hexdigest()


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate JSON key: {key}")
        fields[key] = value
    return fields


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", "--params-json", type=Path, required=True)
    parser.add_argument("--out-dir", "--dest", type=Path, required=True)
    parser.add_argument("--kernel-id")
    parser.add_argument("--title")
    parser.add_argument("--cell4-limit-s", type=int)
    parser.add_argument("--cell5-deadline-h", type=float)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_bytes(), object_pairs_hook=_unique_fields)
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object")
    options = {}
    if "_V21_PARAMS" in config:
        params = config.pop("_V21_PARAMS")
        if not isinstance(params, dict):
            raise ValueError("_V21_PARAMS must be a JSON object")
        options = config
    else:
        params = config
    keys = {"kernel_id", "title", "cell4_limit_s", "cell5_deadline_h"}
    if options.keys() - keys:
        raise ValueError(f"Unknown notebook settings: {sorted(options.keys() - keys)}")
    options.update({key: getattr(args, key) for key in keys if getattr(args, key) is not None})
    print(build(dest=args.out_dir, params=params, **options))


if __name__ == "__main__":
    main()
