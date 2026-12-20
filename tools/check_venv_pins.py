#!/usr/bin/env python3
"""Checks the running venv against every `==` pin in the requirement files.

Walks requirements.txt and requirements-dev.txt with their `-r` includes, each
resolved relative to the file that names it, as pip does. A pin is a single
`==` with no wildcard whose environment marker holds here. Prints one line per
pinned package that is missing or at another version and exits 1; silent exit 0
when all match; exit 2 if the check itself failed. Unpinned and range entries
are not checked.

    .venv/bin/python3 tools/check_venv_pins.py
"""

from __future__ import annotations

import re
import sys
import traceback
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parent.parent
TOP_FILES = ("requirements.txt", "requirements-dev.txt")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _clean(line: str) -> str:
    return "" if line.lstrip().startswith("#") else re.split(r"\s#", line, maxsplit=1)[0].strip()


def walk(tops: list[Path]) -> list[Path]:
    """Every requirement file reached from `tops`, in first-seen order."""
    seen: list[Path] = []
    stack = list(reversed(tops))
    while stack:
        path = stack.pop().resolve()
        if path in seen:
            continue
        seen.append(path)
        includes = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(?:-r|--requirement)\s*=?\s*(\S+)$", _clean(raw))
            if m:
                includes.append(path.parent / m.group(1))
        stack.extend(reversed(includes))
    return seen


def pins(files: list[Path]) -> dict[str, tuple[str, str]]:
    """Normalized name -> (name as written, version) for each exact `==` pin."""
    found: dict[str, tuple[str, str]] = {}
    for path in files:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = _clean(raw)
            if not line or line.startswith("-"):
                continue
            try:
                req = Requirement(line)
            except InvalidRequirement:
                continue
            if req.marker is not None and not req.marker.evaluate():
                continue
            specs = list(req.specifier)
            if len(specs) == 1 and specs[0].operator == "==" and not specs[0].version.endswith(".*"):
                found[normalize(req.name)] = (req.name, specs[0].version)
    return found


def _same(installed: str, pinned: str) -> bool:
    try:
        return Version(installed) == Version(pinned)
    except InvalidVersion:
        return installed == pinned


def mismatches(files: list[Path], version: Callable[[str], str] = metadata.version) -> list[str]:
    lines = []
    for name, pinned in pins(files).values():
        try:
            installed = version(name)
        except metadata.PackageNotFoundError:
            installed = "none"
        if installed == "none" or not _same(installed, pinned):
            lines.append(f"{name}: pinned {pinned}, installed {installed}")
    return lines


def main(argv: list[str], root: Path = ROOT) -> int:
    if argv:
        print("usage: check_venv_pins.py", file=sys.stderr)
        return 2
    try:
        lines = mismatches(walk([root / name for name in TOP_FILES]))
    except Exception:
        traceback.print_exc()
        return 2
    for line in lines:
        print(line)
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
