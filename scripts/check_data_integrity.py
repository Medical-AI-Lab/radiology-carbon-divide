#!/usr/bin/env python3
"""Verify committed external extracts against the repository manifest."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "external" / "MANIFEST.sha256"


def verify_manifest(manifest=MANIFEST):
    failures = []
    checked = 0
    for line_number, raw in enumerate(manifest.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            expected, relative = line.split(maxsplit=1)
        except ValueError:
            failures.append(f"line {line_number}: malformed manifest entry")
            continue
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"{relative}: missing")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != expected:
            failures.append(
                f"{relative}: expected {expected}, observed {actual}")
    if checked == 0:
        failures.append("manifest contains no checkable files")
    return checked, failures


def main():
    checked, failures = verify_manifest()
    if failures:
        print("\n".join(failures))
        return 1
    print(f"Verified {checked} committed external data extracts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
