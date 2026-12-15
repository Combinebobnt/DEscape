"""Running the xs-check XS linter on a piece of XS text.

Qt-free. xs-check (Alian713, github.com/Divy1211/xs-check, GPL-3.0) ships
inside AoE2ScenarioParser's `dependencies/xs-check/` folder, a Linux x86-64
build and a Windows one, and there is no macOS build. DEscape runs the binary
directly, not through the library's own wrapper.

Measured against v0.2.30 (2026-12-11, re-checked 2026-12-14): exit 0 with a
"No errors found" line when clean, and also 0 for a file with only
warnings, which then prints their reports; 2 with error reports, and for
"Failed to read path" (an include that is not UTF-8) with no report; 1 on bad
usage or a missing file. Reports are ariadne blocks, colour always on: a head
`[NN] Error: <Kind>` or `Warning: <Kind>` (ParseError and LexerError carry no
number), a `[<path>:<line>:<col>]` location and `╰──` labels. A lone CR is a
line break in its line numbers. A ParseError or LexerError ends the run.
It does not flag a UTF-8 character in a string, which the game's parser fails
on (descape/xs_text.py covers that).

The pip-installed binary is mode 644, so on POSIX it is copied once into the
user cache, made executable and run from there; site-packages and an AppImage
mount are never written. `DESCAPE_XS_CHECK_PATH` names another build.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import platformdirs

TESTED_VERSION = (0, 2, 30)
ENV_PATH = "DESCAPE_XS_CHECK_PATH"
CACHE_ROOT = Path(platformdirs.user_cache_dir("DEscape", appauthor=False)) / "xs-check"
TIMEOUT = 10.0
# The path a report about the checked text itself carries; any other path is an included file.
UNIT = "<unit>"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_HEAD = re.compile(r"^(?:\[\d+\] )?(Error|Warning): (\w+)\s*$")
_LOCATION = re.compile(r"\[(.+):(\d+):(\d+)\]\s*$")
_LABEL = re.compile(r"^\s*│[\s│]*╰─+\s?(.*)$")
_HELP = re.compile(r"^\s*│\s*Help: (.*)$")
_CLEAN = "No errors found in file"
_VERSION = re.compile(r"v(\d+)\.(\d+)\.(\d+)")


@dataclass(frozen=True)
class Report:
    level: str  # "error" | "warning"
    kind: str  # "NameError", "ParseError", ...
    path: str  # UNIT for the checked text, else the included file as printed
    line: int  # 1-based
    column: int
    message: str  # the label texts, then "Help: ..." when present


class Unavailable(Exception):
    """The linter could not give an answer; str() is the user-facing reason."""


_copied: dict[Path, Path] = {}
_versions: dict[Path, tuple[int, ...]] = {}


def _bundled() -> Path:
    import AoE2ScenarioParser

    folder = Path(AoE2ScenarioParser.__file__).parent / "dependencies" / "xs-check"
    if sys.platform == "win32":
        return folder / "xs-check.exe"
    if sys.platform.startswith("linux") and platform.machine().lower() in ("x86_64", "amd64"):
        return folder / "xs-check"
    raise Unavailable("xs-check has no build for this system")


def _runnable_copy(source: Path) -> Path:
    """`source` copied into the cache under its hash prefix, mode 700, reused once there."""
    if source in _copied and _copied[source].is_file():
        return _copied[source]
    try:
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        target = CACHE_ROOT / digest[:16] / "xs-check"
        if not (target.is_file() and os.access(target, os.X_OK) and hashlib.sha256(target.read_bytes()).hexdigest() == digest):
            target.parent.mkdir(parents=True, exist_ok=True)
            # A unique temp (PIDs repeat across containers sharing a cache); a bad copy fails the hash and is redone.
            fd, temp = tempfile.mkstemp(prefix=".xs-check-", dir=target.parent)
            with os.fdopen(fd, "wb") as out:
                out.write(data)
            os.chmod(temp, 0o700)
            os.replace(temp, target)
    except OSError as exc:
        raise Unavailable(f"xs-check could not be prepared to run: {exc}") from exc
    _copied[source] = target
    return target


def binary() -> Path:
    """The linter to run. Raises Unavailable."""
    override = os.environ.get(ENV_PATH)
    if override:
        path = Path(override)
        if not path.is_file():
            raise Unavailable(f"{ENV_PATH} names no file: {override}")
        return path
    source = _bundled()
    if not source.is_file():
        raise Unavailable(f"xs-check is not installed (looked for {source})")
    return source if sys.platform == "win32" else _runnable_copy(source)


def _run(argv: list[str]) -> subprocess.CompletedProcess:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.run(
        argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT, creationflags=flags, check=False
    )


def version() -> tuple[int, ...]:
    """The linter's (major, minor, patch), () when it cannot be read. Raises Unavailable."""
    path = binary()
    if path not in _versions:
        try:
            match = _VERSION.search(_run([str(path), "-v"]).stdout)
        except (OSError, subprocess.SubprocessError):
            match = None
        _versions[path] = tuple(int(part) for part in match.groups()) if match else ()
    return _versions[path]


def label() -> str:
    """The Map Analysis check's name, with the linter's version when known."""
    try:
        found = version()
    except Unavailable:
        found = ()
    return f"XS script errors (xs-check {'.'.join(map(str, found))})" if found else "XS script errors (xs-check)"


def parse(output: str) -> tuple[Report, ...]:
    """The reports in one run's output. Raises ValueError for output holding none."""
    lines = _ANSI.sub("", output).splitlines()
    heads = [i for i, line in enumerate(lines) if _HEAD.match(line)]
    if not heads:
        raise ValueError(f"no report in xs-check output: {lines[0] if lines else '(empty)'}")
    reports = []
    for start, end in zip(heads, [*heads[1:], len(lines)], strict=True):
        level, kind = _HEAD.match(lines[start]).groups()
        block = lines[start + 1 : end]
        location = next((m for line in block if (m := _LOCATION.search(line))), None)
        if location is None:
            raise ValueError(f"xs-check report {kind} has no location")
        labels = [m.group(1).strip() for line in block if (m := _LABEL.match(line))]
        labels += [f"Help: {m.group(1).strip()}" for line in block if (m := _HELP.match(line))]
        path, line, column = location.group(1), int(location.group(2)), int(location.group(3))
        reports.append(Report(level.lower(), kind, path, line, column, "; ".join(labels) or kind))
    return tuple(reports)


def _first_line(*texts: str) -> str:
    for text in texts:
        for line in _ANSI.sub("", text or "").splitlines():
            if line.strip():
                return line.strip()
    return ""


def run(text: str, include_dirs: Sequence[Path] = ()) -> tuple[Report, ...]:
    """Lint `text` as one XS file. Raises Unavailable."""
    path = binary()
    with tempfile.TemporaryDirectory(prefix="descape-xs-") as folder:
        unit = Path(folder) / "unit.xs"
        unit.write_text(text, encoding="utf-8", newline="")
        argv = [str(path), str(unit)]
        if include_dirs:
            argv += ["-I", *map(str, include_dirs)]
        try:
            result = _run(argv)
        except subprocess.TimeoutExpired as exc:
            raise Unavailable(f"xs-check took longer than {TIMEOUT:g} s") from exc
        except OSError as exc:
            raise Unavailable(f"xs-check could not run: {exc}") from exc
    if result.returncode == 0 and _CLEAN in result.stdout:
        return ()
    reason = _first_line(result.stderr, result.stdout) or f"xs-check exited with code {result.returncode}"
    if result.returncode not in (0, 2):
        raise Unavailable(reason)
    try:
        reports = parse(result.stdout)
    except ValueError as exc:
        raise Unavailable(reason) from exc
    tail = (Path(folder).name.lower(), unit.name)
    return tuple(Report(r.level, r.kind, UNIT, r.line, r.column, r.message) if _is_unit(r.path, tail) else r for r in reports)


def _is_unit(reported: str, tail: tuple[str, str]) -> bool:
    """xs-check prints the canonical path (symlinks resolved, verbatim-prefixed on Windows): match the unique folder name."""
    parts = [p for p in re.split(r"[\\/]", reported) if p]
    return len(parts) >= 2 and (parts[-2].lower(), parts[-1]) == tail
