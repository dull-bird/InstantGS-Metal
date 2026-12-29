#!/usr/bin/env python3
# Copyright 2026 InstantGS-Metal Contributors
# Licensed under the Apache License, Version 2.0
"""Check a source distribution and its Git history before publication.

Run from a clean checkout. Optional local terms are one literal per line.
This checks file hygiene, not authorship or rights to redistribute.
"""

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIMIT = 5_000_000
FORBIDDEN = set("""
.o .a .so .dylib .metallib .air .pyc .pt .pth .safetensors .onnx .key .pem
.p12 .mobileprovision .spz .ply .splat .ckpt .mp4 .zip .png .jpg .gif
""".split())
PATTERNS = {
    "private key": r"-----BEGIN[ ][A-Z0-9 ]*PRIVATE KEY-----",
    "cloud key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|AIza[\w-]{35}",
    "access token": r"\b(?:gh[pousr]_\w{36}|github[_]pat_\w{20,}|sk[-][\w-]{16,})",
    "home path": r"/(?:home|Users)/[^/\s]+|[a-z]:\\Users\\",
    "hidden Unicode": r"[\u202a-\u202e\u2066-\u2069\U000e0000-\U000e007f]",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terms", type=pathlib.Path, help="additional terms outside the checkout")
    args = parser.parse_args()
    rules = {name: re.compile(pattern, re.I) for name, pattern in PATTERNS.items()}
    if args.terms:
        if ROOT in args.terms.resolve().parents:
            parser.error("keep local terms outside the checkout")
        terms = [s.strip() for s in args.terms.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not terms:
            parser.error("empty terms file")
        rules["local term"] = re.compile("|".join(map(re.escape, terms)), re.I)

    hits = []

    def check(label, text):
        for name, pattern in rules.items():
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                hits.append(f"{label}:{line} ({name})")

    size = count = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] == ".git":
            continue
        check("path", rel.as_posix())
        if path.is_symlink():
            hits.append(f"{rel} (symlink)")
            continue
        if path.is_dir():
            continue
        if not path.is_file():
            hits.append(f"{rel} (special file)")
            continue
        count += 1
        size += path.stat().st_size
        if path.suffix.lower() in FORBIDDEN or path.name.lower() == ".env" or path.name.lower().startswith(".env."):
            hits.append(f"{rel} (excluded file)")
        if size > LIMIT:
            hits.append("source tree exceeds 5 MB")
            break
        raw = path.read_bytes()
        try:
            if b"\x00" in raw:
                hits.append(f"{rel} (binary data)")
            check(rel, raw.decode("utf-8"))
        except UnicodeDecodeError:
            hits.append(f"{rel} (invalid UTF-8)")

    if (ROOT / ".git").exists():
        history = subprocess.check_output(
            ["git", "log", "--all", "--full-history", "-m", "--no-ext-diff",
             "--no-textconv", "--format=fuller", "--root", "-p"], cwd=ROOT
        ).decode("utf-8")
        check("git log", history)
        if re.search(r"^Binary files .* differ$", history, re.M):
            hits.append("binary patch in history")

    print(f"{count} files, {size:,} bytes, {len(hits)} hits")
    for hit in hits:
        print(hit)
    print("FAIL" if hits else "PASS")
    return int(bool(hits))


if __name__ == "__main__":
    sys.exit(main())
