"""Check packaged hashes and compare any regenerated PNGs with the paper assets."""

import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "results/artifact_hashes.json").read_text())
    index = json.loads((ROOT / "configs/index.json").read_text())
    checksums = manifest["reference_figures"] | manifest["saved_arrays"]
    for entry in index.values():
        for item in entry.get("checkpoints", []):
            if item.get("bundled", True) or (ROOT / item["path"]).is_file():
                checksums[item["path"]] = item["sha256"]
    for name, expected in checksums.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    print(f"Verified {len(checksums)} packaged artifacts")
    for path in sorted((ROOT / "figures/generated").glob("*.png")):
        reference = ROOT / "figures/reference" / path.name
        if not reference.exists():
            continue
        with Image.open(reference) as original, Image.open(path) as rebuilt:
            same = (original.size == rebuilt.size
                    and original.convert("RGB").tobytes() == rebuilt.convert("RGB").tobytes())
            status = "identical RGB pixels" if same else f"render differs ({original.size} vs {rebuilt.size})"
            print(f"{path.name}: {status}")


if __name__ == "__main__":
    main()
