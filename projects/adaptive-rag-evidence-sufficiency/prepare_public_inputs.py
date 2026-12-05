"""Download and verify the exact data inputs used by the V6 experiment."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from build_distractors import make_candidates


ROOT = Path(__file__).resolve().parent
DATASET_REVISION = "879b3442716b994b14b3db07c54bef65fe58d4a8"
DATASET_URL = f"https://huggingface.co/datasets/YqjMartin/AgenticRAGTracer/resolve/{DATASET_REVISION}"


def matches(data, digest):
    return hashlib.sha256(data).hexdigest() == digest


def download_questions(filename):
    with urlopen(f"{DATASET_URL}/{filename}", timeout=60) as response:
        rows = [json.loads(line) for line in response if line.strip()]
    # Match the compact Arrow JSONL representation used by the original run.
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")).replace("/", r"\/") for row in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def main():
    manifest = json.loads((ROOT / "reproduction_manifest.json").read_text(encoding="utf-8"))["inputs"]
    pending = {}
    for name, digest in manifest.items():
        destination = ROOT / name
        if destination.exists():
            if not matches(destination.read_bytes(), digest):
                raise SystemExit(f"Existing input differs from the reference: {name}")
        else:
            pending[name] = destination

    with TemporaryDirectory() as scratch:
        generated = {}
        if any(path.name.startswith("wikitext_") for path in pending.values()):
            pool = Path(scratch) / "wikitext_candidates.json"
            metadata = make_candidates(pool)
            # The original checkpoint was written on Linux. Normalize Windows
            # line endings before hashing the pool and its manifest.
            passages = pool.read_text(encoding="utf-8").encode("utf-8")
            metadata["sha256"] = hashlib.sha256(passages).hexdigest()
            wiki = {
                pool.name: passages,
                "wikitext_candidates.manifest.json": json.dumps(metadata, indent=2).encode("utf-8"),
            }
        for name, destination in pending.items():
            if destination.name.startswith("wikitext_"):
                data = wiki[destination.name]
            else:
                data = download_questions(destination.name)
            if not matches(data, manifest[name]):
                raise SystemExit(f"Public input differs from the reference: {name}")
            generated[destination] = data

        for destination, data in generated.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as file:
                file.write(data)
    print(f"Verified {len(manifest)} V6 input files. Prepared {len(pending)} missing files.")


if __name__ == "__main__":
    main()
