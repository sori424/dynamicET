#!/usr/bin/env python3
"""Verify the recovered reference files without loading a model or PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "gemma9b"


def verify(artifact_dir: Path) -> int:
    manifest = json.loads((artifact_dir / "reference_manifest.json").read_text())
    entries = [(entry["filename"], entry["sha256"]) for entry in manifest["files"]]
    entries.append((manifest["reference_json"], manifest["reference_json_sha256"]))
    for filename, expected in entries:
        if Path(filename).name != filename:
            raise ValueError(f"Expected a filename within the artifact directory: {filename}")
        path = artifact_dir / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {path}")
        print(f"OK {filename}")
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()
    try:
        count = verify(args.artifact_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(f"Verified {count} reference files against the recorded SHA-256 checksums.")


if __name__ == "__main__":
    main()
