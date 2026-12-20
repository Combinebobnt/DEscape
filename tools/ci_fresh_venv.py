#!/usr/bin/env python3
"""Builds or reuses a throwaway venv with what CI would install today, for
`tools/ci_parity.sh --fresh-venv`. Prints the venv's python3 path as the only
stdout line; progress and the drift report go to stderr.

Run by the main .venv's python3, so the new venv sits on the same base Python.
One venv per key under ${XDG_CACHE_HOME:-~/.cache}/descape-ci-parity/, named
venv-<hash12>-<YYYYMMDD> (UTC): the hash covers every requirement file
tools/check_venv_pins.py walks plus the interpreter version, so a requirements
edit or a new day builds afresh. A venv's scripts name its path, so it is built
in place and marked complete only once the install succeeds. Build and prune
hold a lock on <cache>/lock, since lanes share the cache. Prune removes only
other venvs more than a day old, so a concurrent run keeps its venv.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import check_venv_pins

DAY = 24 * 3600
COMPLETE = ".complete"
# CI's exact install (.github/actions/install-and-build).
INSTALL = ["-m", "pip", "install", "-r", "requirements.txt", "-r", "requirements-dev.txt"]
QUIET_UNLESS_PINNED = {"pip", "setuptools", "wheel"}


def log(msg: str) -> None:
    print(f"ci_parity: {msg}", file=sys.stderr, flush=True)


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "descape-ci-parity"


def _files() -> list[Path]:
    return check_venv_pins.walk([ROOT / n for n in check_venv_pins.TOP_FILES])


def venv_name(files: list[Path], now: float) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    h.update(sys.version.encode())
    day = datetime.fromtimestamp(now, UTC).strftime("%Y%m%d")
    return f"venv-{h.hexdigest()[:12]}-{day}"


def _discard(path: Path) -> None:
    raise NotImplementedError("HUMAN-1")


def _old(path: Path, now: float) -> bool:
    return now - path.stat().st_mtime > DAY


def _build(target: Path) -> bool:
    py = target / "bin" / "python3"
    steps = [
        ([sys.executable, "-m", "venv", str(target)], "creating the venv failed"),
        ([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"], "upgrading pip failed (needs network)"),
        ([str(py), *INSTALL], "installing the requirements failed (needs network)"),
    ]
    for cmd, failure in steps:
        if subprocess.run(cmd, cwd=ROOT, stdout=sys.stderr, check=False).returncode != 0:
            log(failure)
            return False
    (target / COMPLETE).touch()
    return True


def _freeze(py: Path) -> dict[str, str]:
    out = subprocess.run([str(py), "-m", "pip", "list", "--format=freeze"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    pairs = (line.split("==", 1) for line in out.splitlines() if "==" in line)
    return {check_venv_pins.normalize(n): v for n, v in pairs}


def drift(main: dict[str, str], fresh: dict[str, str], pinned: set[str]) -> list[str]:
    lines = []
    for name in sorted(set(main) | set(fresh)):
        if name in QUIET_UNLESS_PINNED and name not in pinned:
            continue
        a, b = main.get(name, "none"), fresh.get(name, "none")
        if a != b:
            lines.append(f"{name}: .venv {a}, fresh {b}")
    return lines


def ensure(now: float | None = None, build=_build) -> Path | None:
    now = time.time() if now is None else now
    cache = cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / venv_name(_files(), now)
    with open(cache / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (target / COMPLETE).exists():
            log(f"reusing {target}")
        else:
            if target.exists():
                _discard(target)
            log(f"building {target} (needs network)")
            if not build(target):
                return None
        for other in cache.glob("venv-*"):
            if other != target and _old(other, now):
                _discard(other)
        os.utime(target)
    return target


def main() -> int:
    target = ensure()
    if target is None:
        return 1
    py = target / "bin" / "python3"
    pinned = set(check_venv_pins.pins(_files()))
    lines = drift(_freeze(Path(sys.executable)), _freeze(py), pinned)
    if lines:
        log("the fresh venv differs from .venv:")
        for line in lines:
            print(f"    {line}", file=sys.stderr)
        log(f"to move .venv to it: cd {ROOT} && .venv/bin/python3 -m pip install --upgrade "
            "-r requirements.txt -r requirements-dev.txt")
    else:
        log("the fresh venv matches .venv")
    print(py)
    return 0


if __name__ == "__main__":
    sys.exit(main())
