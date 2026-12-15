"""Clean-room reproducibility & SHA-256 lineage verification (zero undocumented third-party weights/tables)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_MANIFEST_PATH = PROJECT_ROOT / "manifests" / "raw_sources.json"
LINEAGE_PATH = PROJECT_ROOT / "manifests" / "repro_lineage.json"

FORBIDDEN_PUBLIC_PATTERNS = (
    "rank_train.npz",
    "sim_rank_rows_nofp.npz",
    "casmi26-v4b-models",
    "casmi26-v3-models",
    "casmi26-fp-models-v2",
    "casmi-spectrum-model-v1",
    "catalogue-experiment-saner",
    "casmi26-attributed-v4g-reproduction-assets",
)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Stream SHA-256 of an arbitrarily large file without memory blowup."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def current_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "uncommitted"
    except Exception:
        return "uncommitted"


def load_raw_manifest() -> dict:
    return json.loads(RAW_MANIFEST_PATH.read_text(encoding="utf-8"))


def resolve_raw_path(source_key: str) -> Path:
    manifest = load_raw_manifest()
    root = Path(manifest["archive_data_root"])
    entry = manifest["sources"][source_key]
    p = root / entry["local_relpath"]
    if not p.exists():
        raise FileNotFoundError(f"Raw source '{source_key}' not found at {p}")
    return p


def record_artifact(
    artifact_path: Path,
    builder_module: str,
    command_args: dict[str, object],
    input_sources: Iterable[str],
    holdout_verified: bool = False,
    notes: str = "",
) -> dict[str, object]:
    """Append/update deterministic build provenance in `manifests/repro_lineage.json`."""
    for pat in FORBIDDEN_PUBLIC_PATTERNS:
        if pat in str(artifact_path) or any(pat in str(s) for s in input_sources):
            raise ValueError(f"Clean-room violation: forbidden non-reproducible asset '{pat}' referenced!")

    rel = str(artifact_path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    digest = sha256_file(artifact_path)
    size_bytes = artifact_path.stat().st_size

    if LINEAGE_PATH.exists():
        lineage = json.loads(LINEAGE_PATH.read_text(encoding="utf-8"))
    else:
        lineage = {"schema": "casmi26.cleanroom.lineage.v1", "artifacts": {}}

    entry = {
        "sha256": digest,
        "size_bytes": size_bytes,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": current_git_commit(),
        "builder_module": builder_module,
        "command_args": command_args,
        "inputs": list(input_sources),
        "holdout_verified": bool(holdout_verified),
        "notes": notes,
    }
    lineage["artifacts"][rel] = entry
    LINEAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    LINEAGE_PATH.write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
    return entry


def verify_all(verify_raw_hashes: bool = False) -> dict[str, object]:
    """Verify raw source existence (and optional full SHA-256) plus all generated artifacts."""
    raw_man = load_raw_manifest()
    root = Path(raw_man["archive_data_root"])
    raw_report: dict[str, object] = {}
    for key, spec in raw_man["sources"].items():
        p = root / spec["local_relpath"]
        exists = p.is_file()
        info: dict[str, object] = {"path": str(p), "exists": exists, "size_bytes": p.stat().st_size if exists else 0}
        if exists and verify_raw_hashes and "expected_sha256" in spec:
            actual = sha256_file(p)
            info["sha256"] = actual
            info["hash_match"] = actual == spec["expected_sha256"]
            if not info["hash_match"]:
                raise RuntimeError(f"SHA-256 mismatch on {key}: expected {spec['expected_sha256']}, got {actual}")
        raw_report[key] = info

    art_report: dict[str, object] = {}
    if LINEAGE_PATH.exists():
        lineage = json.loads(LINEAGE_PATH.read_text(encoding="utf-8"))
        for rel, spec in lineage.get("artifacts", {}).items():
            for pat in FORBIDDEN_PUBLIC_PATTERNS:
                if pat in rel or any(pat in str(i) for i in spec.get("inputs", [])):
                    raise RuntimeError(f"Clean-room violation in {rel}: contains {pat}")
            ap = PROJECT_ROOT / rel
            if not ap.is_file():
                raise FileNotFoundError(f"Registered artifact missing on disk: {ap}")
            actual = sha256_file(ap)
            if actual != spec["sha256"]:
                raise RuntimeError(f"Artifact hash drift on {rel}: expected {spec['sha256']}, got {actual}")
            art_report[rel] = {"ok": True, "sha256": actual, "size_bytes": ap.stat().st_size}

    return {"raw_sources": raw_report, "artifacts_verified": len(art_report), "artifacts": art_report}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hash-raw", action="store_true", help="Also stream-hash 3 GB train.parquet")
    args = ap.parse_args()
    rep = verify_all(verify_raw_hashes=args.hash_raw)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
