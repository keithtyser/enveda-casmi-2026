#!/usr/bin/env python3
"""100% serving-faithful RDKit 2026.03.3 & telemetry validator for Kaggle 2xT4 smoke outputs.
Never prints raw test SMILES or molecule IDs!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--expected-manifest-prefix", default="")
    args = ap.parse_args()

    assert rdkit.__version__ == "2026.03.3", f"Wrong RDKit: {rdkit.__version__}"
    sub_p = args.out_dir / "submission.csv"
    base_p = args.out_dir / "submission.v11e2_base.csv"
    rec_p = args.out_dir / "v18-supergraft-record.json"
    for p in (sub_p, base_p, rec_p):
        assert p.is_file(), f"Missing {p}"

    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    sub = pd.read_csv(sub_p)
    base = pd.read_csv(base_p)
    assert sub.shape == (400, 2), f"Bad shape: {sub.shape}"
    assert list(sub.columns) == ["molecule_id", "smiles"], f"Bad columns: {list(sub.columns)}"
    assert sub["molecule_id"].tolist() == base["molecule_id"].tolist(), "molecule_id order mismatch"

    enum = rdMolStandardize.TautomerEnumerator()
    enum.SetMaxTautomers(1000)
    enum.SetMaxTransforms(1000)

    n_valid = 0
    n_dup_smi = 0
    n_dup_ik14 = 0
    n_changed_rows = 0
    n_r1_changed = 0
    cache = {}

    def key14(smi: str) -> str:
        if smi in cache:
            return cache[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            cache[smi] = ""
            return ""
        Chem.RemoveStereochemistry(mol)
        k = (Chem.MolToInchiKey(enum.Canonicalize(mol)) or "")[:14]
        cache[smi] = k if len(k) == 14 else ""
        return cache[smi]

    for idx in range(len(sub)):
        row = str(sub.iloc[idx]["smiles"]).split(";")
        brow = str(base.iloc[idx]["smiles"]).split(";")
        assert len(row) == 25, f"Row length != 25: {len(row)}"
        if row != brow:
            n_changed_rows += 1
        if row[0] != brow[0]:
            n_r1_changed += 1
        if len(set(row)) != 25:
            n_dup_smi += 1
        ks = []
        for s in row:
            assert isinstance(s, str) and s and not any(c.isspace() for c in s), "Bad SMILES string"
            k = key14(s)
            assert len(k) == 14, "Invalid RDKit 2026.03.3 SMILES"
            n_valid += 1
            ks.append(k)
        if len(set(ks)) != 25:
            n_dup_ik14 += 1

    ind = rec.get("independent_verification", {})
    summary = {
        "rdkit": rdkit.__version__,
        "shape": list(sub.shape),
        "n_valid_smiles": n_valid,
        "n_dup_smi_rows": n_dup_smi,
        "n_dup_ik14_rows": n_dup_ik14,
        "n_changed_rows_vs_v11e2": n_changed_rows,
        "n_r1_changed_vs_v11e2": n_r1_changed,
        "status": rec.get("status"),
        "manifest_sha256": rec.get("manifest_sha256"),
        "ws65_overlay_sha256": rec.get("ws65_overlay_sha256"),
        "cell5_elapsed_s": rec.get("elapsed_s"),
        "peak_vram_gb": rec.get("peak_vram_gb"),
        "n_locked": rec.get("n_locked"),
        "n_unlocked": rec.get("n_unlocked"),
        "locked_row_diffs": rec.get("locked_row_diffs"),
        "fallback_rows": rec.get("fallback_rows_verified_byte_equal"),
        "invalid_smiles": rec.get("invalid_smiles"),
        "unscored_top25": rec.get("unscored_top25"),
        "p2_novel_mass_moved": rec.get("p2_novel_mass_moved"),
        "fm_weights": rec.get("fm_weights"),
        "fm_dir_weights": rec.get("fm_dir_weights"),
        "w_rrf_blend": rec.get("w_rrf_blend"),
        "rrf_k": rec.get("rrf_k"),
        "preserve_head_var": rec.get("preserve_head_var"),
        "w_graft_c2": rec.get("w_graft_c2"),
        "w_graft_c3": rec.get("w_graft_c3"),
        "c3_unlock_vote_mode": rec.get("c3_unlock_vote_mode"),
        "c3_unlock_votes": rec.get("c3_unlock_votes"),
        "c3_unlock_tau": rec.get("c3_unlock_tau"),
        "c3_unlock_shift": rec.get("c3_unlock_shift"),
        "c3_unlock_triggered": rec.get("c3_unlock_triggered"),
        "extlib_r1_promoted": rec.get("extlib_r1_promoted"),
        "independent_verification": ind,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    assert n_valid == 10000 and n_dup_smi == 0 and n_dup_ik14 == 0, "SMILES validation failed"
    assert rec.get("status") in ("ok", "applied"), f"Bad status: {rec.get('status')}"
    assert rec.get("locked_row_diffs") == 0, f"Locked diffs: {rec.get('locked_row_diffs')}"
    assert rec.get("invalid_smiles") == 0, f"Invalid smiles: {rec.get('invalid_smiles')}"
    assert rec.get("unscored_top25") in (None, 0), f"Unscored top25: {rec.get('unscored_top25')}"
    if args.expected_manifest_prefix:
        assert str(rec.get("manifest_sha256", "")).startswith(args.expected_manifest_prefix), "Manifest SHA mismatch!"
    print("VALIDATION_PASS_ALL_GATES")


if __name__ == "__main__":
    main()
