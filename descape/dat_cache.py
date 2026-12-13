"""The on-disk cache of a data mod's derived tables (GH #58).

Deriving a mod's tables parses its .dat (5-18 s, pure Python), so the result is
kept under CACHE_ROOT/<key>/: one JSON file per dat_derive.TABLE_NAMES name,
plus META_NAME. The key hashes every input, not just the mod .dat: the mod
.dat's sha256, the install's fingerprint (install_fingerprint(), the files the
generators read besides the .dat), dat_derive.source_digest() (the generators'
own source) and the genieutils-py version, so a game patch, a generator edit or
a parser bump misses the cache rather than serving stale tables.

An entry is never written in place. build_entry() parses the mod .dat first, so
an unreadable one (most failures) fails before any folder exists, then derives
into a staging folder of its own (<key>.partial-<pid>-<random>) and renames it
to <key> whole. A complete entry therefore never changes under a viewer reading
it, and two builds of one key cannot interleave: the second rename finds the
first's entry and uses it. A build that dies mid-derive, or loses that race,
leaves its staging folder behind, never a half entry under the real name.

Each finished build then sweeps the cache (sweep()): an entry or install id
set unused for ENTRY_MAX_AGE, and a staging folder or temp file older than
STAGING_MAX_AGE, go. A failed build removes its own staging folder at once.
The sweep is by age of last use (lookup() refreshes meta.json's mtime), never
by key, because tables are read lazily from a live entry and two DEscape
versions sharing this folder use different keys for the same mod.

meta.json also carries `mod_only_ids`, the unit consts the mod's .dat defines and
the install's does not, which the catalog tags (object_catalog.DATA_MOD_TAG), and
`warnings`, what derive()'s lenient generators simplified (GH #262): one
{"text", "kind", "subject"} object per dat_derive.DeriveWarning (GH #323),
which the viewer groups by kind in the status log. A reader maps a bare string
item, a malformed object or a kind this build does not know to kind "other"
with no subject, so an entry from another version still reads.
The install's id set is parsed once per install fingerprint and kept beside the
entries.

Writes only under the folder it is given, CACHE_ROOT for the viewer, DEscape's
own user cache folder; write_refusal() refuses a destination inside the game
profile or a mods/subscribed/ folder. Reading a mod .dat from there is fine.
Qt-free.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import os
import re
import secrets
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import platformdirs

from descape import dat_derive
from descape.scenario_io import is_in_game_profile, is_workshop_subscribed

# Here, not in dat_derive, so rewording one leaves source_digest() and every cache alone.
# What the progress bar says while each generator runs (GH #359).
GENERATOR_CAPTIONS: dict[str, str] = {
    "gen_garrison_table.py": "building the garrison table",
    "gen_object_catalog.py": "building the object catalog",
    "gen_terrain_blend_map.py": "building the terrain blends",
    "gen_terrain_classes.py": "building the terrain classes",
    "gen_terrain_texture_map.py": "building the terrain textures",
    "gen_terrain_unit_map.py": "building the terrain objects",
    "gen_tree_unit_ids.py": "building the tree list",
    "gen_unit_graphic_map.py": "building the unit art",
    "gen_unit_render_data.py": "building the unit drawing data",
    "gen_unit_stats.py": "building the unit stats",
}
# Starts every progress line dat_derive.main() prints; nothing a generator prints starts with it.
PROGRESS_PREFIX = "descape-progress:"

CACHE_ROOT = Path(platformdirs.user_cache_dir("DEscape", appauthor=False)) / "dat_tables"
META_NAME = "meta.json"
INSTALL_IDS_DIR = "install_ids"
ENTRY_MAX_AGE = 30 * 24 * 3600
# A parse takes 5-25 s, so a staging folder this old belongs to no live build.
STAGING_MAX_AGE = 3600
_ENTRY_RE = re.compile(r"[0-9a-f]{32}")
_STAGING_RE = re.compile(r"[0-9a-f]{32}\.(?:partial|stale)-\d+-[0-9a-f]{8}")
_IDS_RE = re.compile(r"[0-9a-f]{32}\.json")
_IDS_TMP_RE = re.compile(r"[0-9a-f]{32}\.json\.tmp-\d+-[0-9a-f]{8}")
# GH #359: each build step's share of the progress bar, by how long it takes.
PROGRESS_WEIGHTS = {"mod_dat": 45, "generators": 45, "game_ids": 10}
DAT_SUBPATH = Path("resources") / "_common" / "dat" / "empires2_x2_p1.dat"
# Install files the generators read besides the .dat, by size and mtime (folders by mtime).
_FINGERPRINT_PATHS = (
    DAT_SUBPATH,
    Path("resources") / "_common" / "palettes" / "original.pal",
    Path("resources") / "_common" / "drs" / "graphics",
    Path("resources") / "_common" / "particles",
    Path("resources") / "_common" / "terrain" / "textures" / "2x",
)


@dataclass(frozen=True)
class Entry:
    """A complete cache entry: its key, its folder, the mod-only unit consts and the derive's warnings."""

    key: str
    path: Path
    mod_only_ids: frozenset[int]
    warnings: tuple[dat_derive.DeriveWarning, ...] = ()


def write_refusal(path: Path) -> str | None:
    """Why `path` may not be written to, or None. The cache never writes into
    the game's profile (Proton compatdata/ included) or a mods/subscribed/ folder."""
    try:
        if is_workshop_subscribed(path) or is_in_game_profile(path):
            return f"{path} is inside the game's profile or mods folder"
    except (OSError, RuntimeError):
        return f"{path} cannot be resolved"
    return None


@functools.lru_cache(maxsize=64)
def _sha256_of(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    """The file's sha256, hashed once per path, size and mtime (a mod .dat is 4-12 MB)."""
    stat = Path(path).stat()
    return _sha256_of(str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns)


def install_fingerprint(install: Path) -> dict:
    """The install path plus each _FINGERPRINT_PATHS entry's size (files) and mtime, None when absent."""
    found: dict[str, object] = {"install": str(Path(install).resolve())}
    for sub in _FINGERPRINT_PATHS:
        path = Path(install) / sub
        try:
            stat = path.stat()
        except OSError:
            found[sub.as_posix()] = None
            continue
        found[sub.as_posix()] = [stat.st_size if path.is_file() else None, stat.st_mtime_ns]
    return found


def genieutils_version() -> str | None:
    try:
        return importlib.metadata.version("genieutils-py")
    except importlib.metadata.PackageNotFoundError:
        return None


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]


def entry_inputs(mod_dat: Path, install: Path) -> dict:
    """Everything an entry is derived from, as recorded in its meta.json."""
    return {
        "mod_dat": str(mod_dat),
        "mod_dat_sha256": file_sha256(mod_dat),
        "install": install_fingerprint(install),
        "source_digest": dat_derive.source_digest(),
        "genieutils": genieutils_version(),
    }


def entry_key(inputs: dict) -> str:
    """The cache folder name for entry_inputs(); the mod .dat's path is not part of it."""
    return _digest({key: value for key, value in inputs.items() if key != "mod_dat"})


def _read_entry(folder: Path, key: str) -> Entry | None:
    try:
        meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not all((folder / name).is_file() for name in dat_derive.TABLE_NAMES):
        return None
    ids = meta.get("mod_only_ids") if isinstance(meta, dict) else None
    if not isinstance(ids, list):
        return None
    warnings = meta.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
    return Entry(key, folder, frozenset(int(i) for i in ids), tuple(_read_warning(w) for w in warnings))


OTHER_KIND = "other"


def _is_id(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_warning(item) -> dat_derive.DeriveWarning:
    """One meta.json warnings item as a record; anything unreadable is kind OTHER_KIND, no subject."""
    if not isinstance(item, dict):
        return dat_derive.DeriveWarning(str(item), OTHER_KIND)
    text = item.get("text")
    if not isinstance(text, str):
        return dat_derive.DeriveWarning(json.dumps(item, sort_keys=True), OTHER_KIND)
    kind, subject = item.get("kind"), item.get("subject")
    if isinstance(subject, list) and all(_is_id(member) for member in subject):
        subject = tuple(subject) or None
    elif subject is not None and not _is_id(subject):
        return dat_derive.DeriveWarning(text, OTHER_KIND)
    if not isinstance(kind, str) or kind not in dat_derive.warning_kinds():
        return dat_derive.DeriveWarning(text, OTHER_KIND)
    return dat_derive.DeriveWarning(text, kind, subject)


def lookup(key: str, root: Path | None = None) -> Entry | None:
    """The complete entry named `key`, or None. A hit refreshes its meta.json's
    mtime, which is what sweep() reads as last use."""
    root = CACHE_ROOT if root is None else root
    entry = _read_entry(root / key, key)
    if entry is not None:
        _touch(entry.path / META_NAME)
    return entry


def _touch(path: Path) -> None:
    with contextlib.suppress(OSError):
        os.utime(path)


def _discard(path: Path, is_dir: bool) -> None:
    """Removes one cache child the sweep or a failed build has already vetted."""
    with contextlib.suppress(OSError):
        if is_dir:
            shutil.rmtree(path)
        else:
            os.remove(path)


def _last_used(entry: os.DirEntry) -> float | None:
    with contextlib.suppress(OSError):
        return os.stat(Path(entry.path) / META_NAME).st_mtime
    with contextlib.suppress(OSError):
        return entry.stat(follow_symlinks=False).st_mtime
    return None


def _sweep_dir(folder: Path, rules, keep: str | None, now: float) -> list[Path]:
    """Removes each direct child of `folder` that is a real file or folder (never a
    symlink), fully matches a rule's pattern and is older than its age."""
    removed: list[Path] = []
    try:
        children = list(os.scandir(folder))
    except OSError:
        return removed
    for child in children:
        if child.name == keep:
            continue
        for pattern, is_dir, max_age, age_of in rules:
            if not pattern.fullmatch(child.name):
                continue
            try:
                kind_ok = child.is_dir(follow_symlinks=False) if is_dir else child.is_file(follow_symlinks=False)
            except OSError:
                kind_ok = False
            if not kind_ok or child.is_symlink():
                break
            used = age_of(child)
            if used is not None and now - used > max_age:
                path = Path(child.path)
                _discard(path, is_dir)
                if not os.path.lexists(path):
                    removed.append(path)
            break
    return removed


def _own_mtime(entry: os.DirEntry) -> float | None:
    with contextlib.suppress(OSError):
        return entry.stat(follow_symlinks=False).st_mtime
    return None


def sweep(root: Path, *, keep: str | None = None, now: float | None = None) -> list[Path]:
    """Removes from `root` (and its INSTALL_IDS_DIR) entries and install id sets
    unused for ENTRY_MAX_AGE and staging folders or temp files older than
    STAGING_MAX_AGE, skipping the entry named `keep`. Only names this module
    makes are touched, never a symlink, never `root` or INSTALL_IDS_DIR
    themselves; a root write_refusal() refuses is left alone. Best-effort:
    returns the paths actually removed."""
    root = Path(root)
    now = time.time() if now is None else now
    if write_refusal(root) is not None:
        return []
    removed = _sweep_dir(
        root,
        ((_ENTRY_RE, True, ENTRY_MAX_AGE, _last_used), (_STAGING_RE, True, STAGING_MAX_AGE, _own_mtime)),
        keep,
        now,
    )
    ids_dir = root / INSTALL_IDS_DIR
    if ids_dir.is_dir() and not ids_dir.is_symlink():
        removed += _sweep_dir(
            ids_dir,
            ((_IDS_RE, False, ENTRY_MAX_AGE, _own_mtime), (_IDS_TMP_RE, False, STAGING_MAX_AGE, _own_mtime)),
            None,
            now,
        )
    return removed


def _unique_sibling(path: Path, label: str) -> Path:
    return path.with_name(f"{path.name}.{label}-{os.getpid()}-{secrets.token_hex(4)}")


def _write_json(path: Path, payload: dict) -> None:
    tmp = _unique_sibling(path, "tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _install_ids(install: Path, root: Path, parsed: dict) -> set[int]:
    """The install .dat's unit consts, kept per install fingerprint and derivation source under `root`."""
    name = _digest({"install": install_fingerprint(install), "source_digest": dat_derive.source_digest()})
    path = root / INSTALL_IDS_DIR / f"{name}.json"
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        ids = {int(i) for i in json.loads(path.read_text(encoding="utf-8"))["ids"]}
        _touch(path)
        return ids
    ids = dat_derive.parse_unit_ids(Path(install) / DAT_SUBPATH, parsed)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, {"ids": sorted(ids)})
    return ids


def _place(staging: Path, out_dir: Path) -> Entry:
    """Renames the finished `staging` to `out_dir`. When another build got there
    first its entry is used; an incomplete folder in the way is renamed aside."""
    try:
        os.rename(staging, out_dir)
    except OSError:
        existing = _read_entry(out_dir, out_dir.name)
        if existing is not None:
            return existing
        os.rename(out_dir, _unique_sibling(out_dir, "stale"))
        os.rename(staging, out_dir)
    entry = _read_entry(out_dir, out_dir.name)
    if entry is None:
        raise RuntimeError(f"{out_dir} is incomplete after deriving")
    return entry


def build_progress(progress):
    """GH #359: build_entry()'s steps as `progress(percent, caption)` calls:
    returns `step(name, i=0)` for "mod_dat", "generator" (the i-th, from 0),
    "game_ids" and "done", each called as its step starts."""
    count = len(dat_derive.GENERATORS) + 2
    share = PROGRESS_WEIGHTS["generators"] / len(dat_derive.GENERATORS)

    def step(name: str, i: int = 0) -> None:
        if progress is None:
            return
        if name == "mod_dat":
            progress(0, f"reading the mod's .dat (1 of {count})")
        elif name == "generator":
            script = dat_derive.GENERATORS[i][0]
            percent = PROGRESS_WEIGHTS["mod_dat"] + share * i
            progress(round(percent), f"{GENERATOR_CAPTIONS[script]} ({i + 2} of {count})")
        elif name == "game_ids":
            percent = 100 - PROGRESS_WEIGHTS["game_ids"]
            progress(percent, f"reading the game's .dat ({count} of {count})")
        else:
            progress(100, "saving the tables")

    return step


def build_entry(mod_dat: Path, install: Path, out_dir: Path, *, progress=None) -> Entry:
    """Derives `mod_dat`'s tables and places them at `out_dir` (CACHE_ROOT/<key>
    as the viewer calls it), returning the entry. Raises on any failure, which
    never leaves a complete-looking entry at `out_dir`. `progress(percent,
    caption)` hears each step as it starts (build_progress())."""
    out_dir = Path(out_dir)
    refusal = write_refusal(out_dir)
    if refusal is not None:
        raise ValueError(f"refusing to write the table cache: {refusal}")
    inputs = entry_inputs(mod_dat, install)
    parsed: dict = {}
    step = build_progress(progress)
    step("mod_dat")
    # First, so a .dat genieutils cannot read fails before any folder exists.
    mod_ids = dat_derive.parse_unit_ids(Path(mod_dat), parsed)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = _unique_sibling(out_dir, "partial")
    try:
        warnings = dat_derive.derive(Path(mod_dat), Path(install), staging, parsed=parsed, progress=lambda i, _script: step("generator", i))
        # The mod's parse (~1 GB resident) goes before the install's is made.
        parsed.clear()
        step("game_ids")
        install_ids = _install_ids(Path(install), out_dir.parent, parsed)
        step("done")
        _write_json(
            staging / META_NAME,
            {**inputs, "mod_only_ids": sorted(mod_ids - install_ids), "warnings": [dataclasses.asdict(w) for w in warnings]},
        )
        entry = _place(staging, out_dir)
    except BaseException:
        # The staging folder is uniquely ours, so it goes at any age.
        if staging.is_dir() and not staging.is_symlink():
            _discard(staging, True)
        raise
    with contextlib.suppress(Exception):
        sweep(out_dir.parent, keep=out_dir.name)
    return entry


def progress_line(percent: int, caption: str) -> str:
    return f"{PROGRESS_PREFIX}{int(percent)} {caption}"


def parse_progress_line(line: str) -> tuple[int, str] | None:
    """progress_line()'s (percent, caption), or None for any other line."""
    line = line.strip()
    if not line.startswith(PROGRESS_PREFIX):
        return None
    percent, _, caption = line[len(PROGRESS_PREFIX) :].partition(" ")
    if not (percent.isascii() and percent.isdigit()):
        return None
    return int(percent), caption


def print_progress(percent: int, caption: str) -> None:
    print(progress_line(percent, caption), flush=True)
