"""Deterministic clean-room molecular fingerprint bit bank (replaces opaque public `fp_bits.npy`).

Computes 10,407 canonical RDKit 2026.03.3 bits:
  - [0 .. 4095]     : Morgan radius=2, 4096 bits
  - [4096 .. 8191]  : Morgan radius=3, 4096 bits
  - [8192 .. 10239] : RDKit topological path (minPath=1, maxPath=6), 2048 bits
  - [10240 .. 10406]: MACCS keys (167 bits)
Selects active bits strictly on Dev training folds (`folds 0,1,2`, excluding all CV holdout/lockbox keys)
using an explicit, reproducible frequency rule `min_freq <= p <= max_freq` (default `[0.001, 0.995]`).
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from .repro import PROJECT_ROOT, record_artifact

RDLogger.DisableLog("rdApp.*")

TOTAL_RAW_BITS = 4096 + 4096 + 2048 + 167  # 10,407 bits
PACKED_RAW_BYTES = (TOTAL_RAW_BITS + 7) // 8  # 1,301 bytes

_MORG2 = None
_MORG3 = None
_RDK6 = None


def _init_worker() -> None:
    global _MORG2, _MORG3, _RDK6
    RDLogger.DisableLog("rdApp.*")
    _MORG2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _MORG3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _RDK6 = rdFingerprintGenerator.GetRDKitFPGenerator(minPath=1, maxPath=6, fpSize=2048)


def raw_10407_packed(smiles: str) -> np.ndarray | None:
    """Compute packed uint8 (1,301 bytes) vector of all 10,407 RDKit 2026.03.3 bits."""
    global _MORG2, _MORG3, _RDK6
    if _MORG2 is None:
        _init_worker()
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    b_m2 = _MORG2.GetFingerprintAsNumPy(mol)
    b_m3 = _MORG3.GetFingerprintAsNumPy(mol)
    b_rk = _RDK6.GetFingerprintAsNumPy(mol)
    b_mc = np.frombuffer(MACCSkeys.GenMACCSKeys(mol).ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
    full = np.concatenate([b_m2, b_m3, b_rk, b_mc]).astype(np.uint8)
    return np.packbits(full)


def _worker_batch(smiles_chunk: list[str]) -> np.ndarray:
    counts = np.zeros(TOTAL_RAW_BITS, dtype=np.int64)
    valid = 0
    for s in smiles_chunk:
        pk = raw_10407_packed(s)
        if pk is not None:
            counts += np.unpackbits(pk)[:TOTAL_RAW_BITS]
            valid += 1
    return np.append(counts, valid)


def build_bit_bank(
    structures_parquet: Path,
    out_dir: Path,
    min_freq: float = 0.001,
    max_freq: float = 0.995,
    workers: int = 20,
) -> Path:
    """Select active fingerprint bits strictly on `in_cv_eval == False` structures (zero eval leakage)."""
    df = pd.read_parquet(structures_parquet, columns=["v13_key", "flat_smiles", "in_cv_eval"])
    fit_df = df.loc[~df["in_cv_eval"]].drop_duplicates("v13_key").sort_values("v13_key")
    smiles_list = fit_df["flat_smiles"].tolist()

    chunks = [smiles_list[i : i + 2000] for i in range(0, len(smiles_list), 2000)]
    with Pool(processes=workers, initializer=_init_worker) as pool:
        parts = pool.map(_worker_batch, chunks)

    agg = np.sum(parts, axis=0)
    counts, n_valid = agg[:-1], int(agg[-1])
    freqs = counts / max(n_valid, 1)
    selected_idx = np.flatnonzero((freqs >= min_freq) & (freqs <= max_freq)).astype(np.int32)

    out_dir.mkdir(parents=True, exist_ok=True)
    bits_path = out_dir / "selected_fp_bits.npy"
    meta_path = out_dir / "selected_fp_bits_meta.json"
    np.save(bits_path, selected_idx)
    meta = {
        "total_raw_bits": TOTAL_RAW_BITS,
        "selected_bits": int(len(selected_idx)),
        "n_fit_structures": n_valid,
        "min_freq": min_freq,
        "max_freq": max_freq,
        "layout": {
            "morgan_r2_4096": [0, 4096],
            "morgan_r3_4096": [4096, 8192],
            "rdkit_path6_2048": [8192, 10240],
            "maccs_167": [10240, 10407],
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    record_artifact(
        bits_path,
        builder_module="casmi_v2.bits",
        command_args={"min_freq": min_freq, "max_freq": max_freq, "n_fit_structures": n_valid},
        input_sources=[str(structures_parquet.relative_to(PROJECT_ROOT)).replace("\\", "/")],
        holdout_verified=True,
        notes=f"Deterministic bit selection ({len(selected_idx)}/{TOTAL_RAW_BITS} bits) fit strictly outside all CV panels.",
    )
    return bits_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--structures", type=Path, default=PROJECT_ROOT / "artifacts" / "cv" / "train_structures_v13.parquet")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts" / "fingerprints")
    ap.add_argument("--min-freq", type=float, default=0.001)
    ap.add_argument("--max-freq", type=float, default=0.995)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    out = build_bit_bank(args.structures, args.out, args.min_freq, args.max_freq, args.workers)
    print(f"Built clean-room fingerprint bit bank at {out}")


if __name__ == "__main__":
    main()
