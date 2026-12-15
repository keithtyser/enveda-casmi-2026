"""Pinned chemistry and explicit, path-specific reference imports for WS62."""
from __future__ import annotations
import os

import hashlib
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import rdkit
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

BASE = Path(os.environ.get("CASMI_DATA_DIR", "./data"))
WS57 = BASE / "runs/v11e2_real_replay/ws57"
WS61 = BASE / "code/astra_staging/ws61"
SIBLINGS = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_rdkit() -> str:
    if rdkit.__version__ != "2026.03.3":
        raise RuntimeError(f"Expected RDKit 2026.03.3, found {rdkit.__version__}")
    return rdkit.__version__


@lru_cache(maxsize=1)
def _enumerator() -> rdMolStandardize.TautomerEnumerator:
    enum = rdMolStandardize.TautomerEnumerator()
    enum.SetMaxTautomers(1000)
    enum.SetMaxTransforms(1000)
    return enum


@lru_cache(maxsize=400_000)
def metric_key(smiles: str) -> str:
    require_rdkit()
    if not isinstance(smiles, str) or not smiles or ";" in smiles or any(c.isspace() for c in smiles):
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            return ""
        Chem.RemoveStereochemistry(mol)
        key = (Chem.MolToInchiKey(_enumerator().Canonicalize(mol)) or "")[:14]
        return key if len(key) == 14 else ""
    except (ValueError, RuntimeError, TypeError):
        return ""


def _directory(directory: Path, default: Path, sibling: str) -> Path:
    path = Path(directory)
    if path == default and not path.is_dir():
        path = SIBLINGS / sibling
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path.resolve()


@lru_cache(maxsize=None)
def _load_file(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_ws57(ws57_dir: Path, name: str) -> ModuleType:
    directory = _directory(ws57_dir, WS57, "ws57_fullslate_supergraft_lab")
    if not name.isidentifier():
        raise ValueError(f"Invalid WS57 module: {name}")
    # WS57 imports ws57_pool lazily when a short slate needs padding.
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    path = directory / f"{name}.py"
    current = sys.modules.get(name)
    if current is not None:
        if Path(current.__file__).resolve() != path:
            raise ImportError(f"Conflicting {name} import from {current.__file__}, expected {path}")
        return current
    return _load_file(path, name)


def load_overlay(ws61_dir: Path = WS61) -> ModuleType:
    directory = _directory(ws61_dir, WS61, "ws61_clean_cell5_expansion")
    path = directory / "v18_supergraft_overlay.py"
    # WS57 scoring also imports the identically named /3 overlay.
    return _load_file(path, f"_ws62_overlay_{hashlib.sha256(str(path).encode()).hexdigest()[:16]}")
