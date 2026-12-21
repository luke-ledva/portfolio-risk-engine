"""Check the raw data files against their SHA-256 hashes (recorded by the quantitative-investment-research project)."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "raw" / "source_MANIFEST_from_quantitative-investment-research.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    man = json.loads(MANIFEST.read_text())
    ok = True
    for key in ("ind30", "ff3", "mom"):
        entry = man[key]
        p = ROOT / "data" / "raw" / entry["file"]
        if not p.exists():
            print(f"MISSING {p}")
            ok = False
            continue
        good = sha256(p) == entry["sha256"]
        ok &= good
        print(f"{'OK     ' if good else 'MISMATCH'} {entry['file']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
