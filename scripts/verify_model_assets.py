"""Verify locally supplied model files without loading checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify(path: Path, expected: str) -> bool:
    if not path.is_file():
        print(f"MISSING  {path.relative_to(ROOT)}")
        return False
    correct = digest(path).lower() == expected.lower()
    print(f"{'OK' if correct else 'MISMATCH'}  {path.relative_to(ROOT)}")
    return correct


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["all", "full075", "scratch110k", "causal_edge_live"], nargs="?", default="all")
    args = parser.parse_args()
    assets = json.loads((ROOT / "MODEL_ASSETS.json").read_text(encoding="utf-8"))["assets"]
    chosen = assets if args.model == "all" else {args.model: assets[args.model]}
    valid = True
    for item in chosen.values():
        for field, expected in item.items():
            if field.endswith("_path"):
                valid = verify(ROOT / expected, item[field.replace("_path", "_sha256")]) and valid
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
