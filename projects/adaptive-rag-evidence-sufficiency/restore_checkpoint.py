"""Restore only the verified inputs and optional reference results for V6."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Original Post-Final Checkpoint ZIP")
    parser.add_argument("--reference", action="store_true", help="Also restore saved results for CPU analysis")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "reproduction_manifest.json").read_text(encoding="utf-8"))
    expected = dict(manifest["inputs"])
    if args.reference:
        expected.update(manifest["reference"])

    pending = {}
    with ZipFile(args.checkpoint) as archive:
        for name, digest in expected.items():
            data = archive.read(f"adaptive_rag_unified/{name}")
            if hashlib.sha256(data).hexdigest() != digest:
                raise SystemExit(f"Checkpoint hash mismatch: {name}")
            destination = root / name
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                    raise SystemExit(f"Existing file differs: {destination}")
            else:
                pending[destination] = data

    for destination, data in pending.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as file:
            file.write(data)
    print(f"Verified {len(expected)} checkpoint files. Restored {len(pending)} missing files.")


if __name__ == "__main__":
    main()
