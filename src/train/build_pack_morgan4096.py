#!/usr/bin/env python3
"""Build clean_pack_v4/mol_morgan4096_packed.npy (357079 x 512 uint8, bitorder='little',
RDKit MorganGenerator(radius=2, fpSize=4096), stereochem stripped) + bit-exact self-test."""
import os
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
PACK = Path(os.environ.get("CASMI_DATA_DIR", "./data")) / "exp-20261205-night/clean_7of11/clean_pack_v4"

def _work(chunk: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    res = np.zeros((len(chunk), 512), dtype=np.uint8)
    for i, s in enumerate(chunk):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        res[i] = np.packbits(g.GetFingerprintAsNumPy(m), bitorder="little")
    return res

def main() -> None:
    t0 = time.time()
    out_p = PACK / "mol_morgan4096_packed.npy"
    sb = np.load(PACK / "mol_smiles_bytes.npy")
    sp = np.load(PACK / "mol_smiles_ptr.npy")
    n = len(sp) - 1
    b_all = sb.tobytes()
    smis = [b_all[int(sp[i]):int(sp[i + 1])].decode("utf-8", "ignore") for i in range(n)]
    print(f"[{time.time()-t0:.1f}s] Loaded {n:,} SMILES", flush=True)
    csz = 4000
    chunks = [smis[i:i + csz] for i in range(0, n, csz)]
    with mp.Pool(16) as pool:
        parts = list(pool.imap(_work, chunks, chunksize=1))
    fp = np.vstack(parts).astype(np.uint8)
    assert fp.shape == (n, 512)
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    for idx in (0, 1, 7, 1000, n - 1):
        m = Chem.MolFromSmiles(smis[idx])
        Chem.RemoveStereochemistry(m)
        ref = g.GetFingerprintAsNumPy(m)
        got = np.unpackbits(fp[idx], bitorder="little")
        assert np.array_equal(ref, got), f"Mismatch at {idx}"
    np.save(out_p, fp)
    ones_m = float(np.unpackbits(fp[:5000], axis=1, bitorder="little").sum(1).mean())
    print(f"[{time.time()-t0:.1f}s] SAVED {out_p} shape={fp.shape} ones_mean={ones_m:.2f}", flush=True)

if __name__ == "__main__":
    main()
