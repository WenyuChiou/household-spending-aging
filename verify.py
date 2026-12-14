"""Verify the archived study files and, optionally, the separate input download."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

STUDY = Path(__file__).resolve().parent / "study"
MANIFEST_SHA256 = "c3a89d6ff811a3f051021f8f5d830e84588ade51cadbf45db8cdf57a4cff799f"
INPUT_SHA256 = "295aab95e76a597cde6049dc263dd18a4d8fc14c125e2a2378be4ba69a6d291b"


def check(path, expected):
    try:
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise SystemExit(f"Cannot read {path}: {exc}") from exc
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_zip", nargs="?", type=Path)
    args = parser.parse_args()
    manifest = STUDY / "manifest.json"
    check(manifest, MANIFEST_SHA256)
    files = json.loads(manifest.read_text(encoding="utf-8"))["payload_sha256"]
    for name, expected in files.items():
        check(STUDY / name, expected)
    print(f"Verified the study manifest and {len(files)} archived files.")
    if args.input_zip is not None:
        check(args.input_zip, INPUT_SHA256)
        print("Verified the prepared input ZIP.")


if __name__ == "__main__":
    main()
