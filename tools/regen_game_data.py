#!/usr/bin/env python3
"""Regenerates the committed descape/*.json tables that are derived from an
AoE2:DE install, and reports whether they are still current.

Ten generators (GENERATORS below) each parse the game's empires2_x2_p1.dat
and write one or two tables. This tool runs them together into a scratch
directory, starts replacing the committed tables only once every generator
has succeeded, and then records what they were generated from in
tools/game_data_stamp.json: the .dat's sha256 and size, the Steam build id,
the genieutils-py version, and each table's sha256.

Each table, and the stamp, is replaced atomically, but the set is not: a
write failing at one table leaves the tables before it new and the rest, and
the stamp, old. --status and tests/test_regen_game_data.py both flag that
state (a table that differs from the stamp); rerun the regeneration.

    python3 tools/regen_game_data.py              regenerate every table
    python3 tools/regen_game_data.py --only gen_unit_stats.py
    python3 tools/regen_game_data.py --status     is a regeneration due?
    python3 tools/regen_game_data.py --check      does one reproduce the tables?
    python3 tools/regen_game_data.py --dataset ror   only Return of Rome's tables

One dataset per game in descape/games.py (GH #67, docs/GAME_DATA.md), each
with its own .dat, tables and stamp section: aoe2 (resources/_common/dat/,
descape/, the stamp's top level) and ror, Return of Rome
(modes/Pompeii/resources/_common/dat/, descape/ror/, the stamp's "ror"
section). Each generator runs with --dataset <id> for every game but aoe2.
--dataset picks one game or all (the default); under all, a game whose .dat
the install lacks is skipped, with a note.

--only regenerates a subset and updates only those tables' stamp entries. It
refuses when the install's .dat or build id is not the one the stamp records,
since that would mix two game builds in one set of tables: run the full
regeneration first. Commit a regenerated table together with the stamp
(tests/test_regen_game_data.py fails on a table whose hash the stamp does not
carry).

--status runs no generator and needs no genieutils-py: it compares the
install's .dat and build id, and each committed table, with the stamp. It is
the quick patch detector, not proof: three generators also read install files
beyond the .dat (texture names, .sld headers, the palette). --check is the
proof: --status plus a full regeneration compared with the committed tables.
It writes nothing outside its scratch directory.

Exit codes. --status and --check: 0 current, 1 stale (a missing stamp, a
table or .dat field that differs, or a generator failing under --check), 2
could not look (no install visible, no .dat in it, or genieutils-py missing
for --check). Regenerating: 0 written, 1 nothing written because a generator
failed or --only was refused, 2 could not run.

The install is --install, else the one DEscape itself is configured with
(AOE2DE_INSTALL_PATH, then config.yaml). The 1999 game reads --aoc-install
(AOC_INSTALL_PATH, config.yaml's aoc_install), HD Edition --hd-install
(HD_INSTALL_PATH, config.yaml's hd_install) and Age of Empires --aoe1-install
(AOE1_INSTALL_PATH, config.yaml's aoe1_install), never the AoE2:DE install. Table
bytes are compared, hashed and written with CRLF folded to LF, so a Windows
run agrees with an LF checkout.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from descape import asset_source, dat_derive, games
from descape.content_roots import AOE2DE_STEAM_APP_ID
from tools import _game_root

TOOLS_DIR = ROOT / "tools"
TABLES_DIR = ROOT / "descape"
STAMP_PATH = TOOLS_DIR / "game_data_stamp.json"
DAT_SUBPATH = Path(games.DE_DAT_SUBPATH)
# The 1999 install: --aoc-install, else this variable, else config.yaml's AOC_INSTALL_KEY.
AOC_INSTALL_ENV = "AOC_INSTALL_PATH"
AOC_INSTALL_KEY = "aoc_install"
# The 1999 install's files besides the .dat that a generator reads; the stamp records their sizes.
AOC_INSTALL_FILES = tuple(
    Path("Data") / name
    for name in ("graphics.drs", "gamedata.drs", "gamedata_x1.drs", "gamedata_x1_p1.drs", "terrain.drs", "interfac.drs")
)
# HD Edition's install (TASK-431): --hd-install, else this variable, else config.yaml's HD_INSTALL_KEY.
HD_INSTALL_ENV = "HD_INSTALL_PATH"
HD_INSTALL_KEY = "hd_install"
HD_STEAM_APP_ID = 221380
# HD Edition's files besides the .dat that a generator reads (sizes), and its art and texture folders (counts
# of the files a generator reads there: *.slp, *_00_color.png).
HD_INSTALL_FILES = (
    Path("resources/_common/drs/interface/50500.bina"),
    Path("resources/_common/dat/blendomatic_x1.dat"),
)
HD_COUNTED_FOLDERS = tuple(
    Path("resources/_common") / sub
    for sub in ("drs/graphics", "drs/gamedata_x1", "drs/gamedata_x2", "terrain/textures")
)
# Age of Empires with Rise of Rome (TASK-515): --aoe1-install, else this variable, else config.yaml's AOE1_INSTALL_KEY.
AOE1_INSTALL_ENV = "AOE1_INSTALL_PATH"
AOE1_INSTALL_KEY = "aoe1_install"
# Its DRS archives a generator reads (the palette, art and terrain), matched case-insensitively; the stamp records sizes.
AOE1_INSTALL_FILES = tuple(
    Path(name)
    for name in ("data/graphics.drs", "data2/graphics.drs", "data/Terrain.drs", "data/Interfac.drs", "data2/Interfac.drs")
)
DAT57_PATH = TOOLS_DIR / "_dat57.py"
# The 1997 .dat reader, built on _dat57's records.
DAT37_PATH = TOOLS_DIR / "_dat37.py"


def dat_subpath(game: games.Game, install: Path | None = None) -> Path:
    """`game`'s .dat, relative to its install: the first of Game.dat_subpaths
    under its own root that `install` has (spelled as the install spells it), else the first."""
    base = Path(game.root_subpath) if game.root_subpath is not None else Path()
    candidates = [base / subpath for subpath in game.dat_subpaths]
    if install is not None:
        for candidate in candidates:
            if (found := _install_file(install, candidate)) is not None:
                return found.relative_to(install)
    return candidates[0]


def _install_file(install: Path, subpath: Path) -> Path | None:
    """`install / subpath` matched case-insensitively, as the app and the generators match it; None when absent."""
    found = _game_root.find_path(install, subpath)
    return found if found is not None and found.is_file() else None


def dat57_digest() -> str | None:
    """sha256 of tools/_dat57.py, the 1999 .dat reader: what the stamp records in place of genieutils-py's version."""
    try:
        return hashlib.sha256(normalise(DAT57_PATH.read_bytes())).hexdigest()
    except OSError:
        return None


def dat37_digest() -> str | None:
    """sha256 of tools/_dat37.py then tools/_dat57.py, whose records it reads with: the 1997 reader's stamp field."""
    try:
        return hashlib.sha256(normalise(DAT37_PATH.read_bytes()) + normalise(DAT57_PATH.read_bytes())).hexdigest()
    except OSError:
        return None


def _configured_install(env: str, key: str, config_path: Path | None) -> Path | None:
    """`env`, else config.yaml's `key`, as a folder. None when unset or not a folder."""
    raw = os.environ.get(env)
    if not raw:
        import yaml

        config_path = config_path if config_path is not None else asset_source.CONFIG_PATH
        try:
            config = yaml.safe_load(asset_source.read_config_text(config_path)) or {}
        except (OSError, yaml.YAMLError):
            return None
        raw = config.get(key) if isinstance(config, dict) else None
    path = Path(raw) if raw else None
    return path if path is not None and path.is_dir() else None


def aoc_install_path(config_path: Path | None = None) -> Path | None:
    """The configured 1999 install: AOC_INSTALL_PATH, else config.yaml's aoc_install. None when unset or not a folder."""
    return _configured_install(AOC_INSTALL_ENV, AOC_INSTALL_KEY, config_path)


def hd_install_path(config_path: Path | None = None) -> Path | None:
    """The configured HD Edition install: HD_INSTALL_PATH, else config.yaml's hd_install. None when unset or not a folder."""
    return _configured_install(HD_INSTALL_ENV, HD_INSTALL_KEY, config_path)


def aoe1_install_path(config_path: Path | None = None) -> Path | None:
    """The configured Age of Empires install: AOE1_INSTALL_PATH, else config.yaml's aoe1_install. None when unset or not a folder."""
    return _configured_install(AOE1_INSTALL_ENV, AOE1_INSTALL_KEY, config_path)


def install_for(
    game: games.Game, de_install: Path | None, aoc_install: Path | None, hd_install: Path | None = None,
    aoe1_install: Path | None = None,
) -> Path | None:
    """The install `game`'s generators read: the 1999 one, HD Edition's or Age of Empires' for its own game,
    the AoE2:DE one for every other. A game with its own install never falls to the AoE2:DE one."""
    own = {games.AOC_INSTALL: aoc_install, games.HD_INSTALL: hd_install, games.AOE1_INSTALL: aoe1_install}
    return own.get(game.install, de_install)


def tables_subdir(game: games.Game) -> Path:
    """`game`'s tables folder, relative to the default game's (descape/). It must sit
    under it: --tables-dir moves every game's tables together."""
    return game.tables_dir.relative_to(games.default().tables_dir)


# Return of Rome's values, by their names from before the registry.
ROR_DAT_SUBPATH = dat_subpath(games.ROR)
ROR_STAMP_KEY = games.ROR.stamp_key
ROR_TABLES_SUBDIR = tables_subdir(games.ROR).as_posix()

# The one registry, shared with the runtime derivation of a data mod's tables (GH #58).
GENERATORS = dat_derive.GENERATORS

EXIT_OK = 0
EXIT_STALE = 1
EXIT_CANNOT = 2

STAMP_COMMENT = (
    "What the committed descape/*.json game-data tables were generated from, and each table's sha256 "
    "(CRLF folded to LF). `refreshed` is the day a full regeneration first recorded this .dat and build id. "
    "Written by tools/regen_game_data.py: regenerate, never edit by hand."
)
_STALE_VERDICT = "game data is stale: run tools/regen_game_data.py"
_BUILDID = re.compile(r'"buildid"\s+"(\d+)"')


def normalise(data: bytes) -> bytes:
    """The one form table bytes are hashed, compared and written in."""
    return data.replace(b"\r\n", b"\n")


def table_sha256(path: Path) -> str:
    return hashlib.sha256(normalise(path.read_bytes())).hexdigest()


def dat_fingerprint(install: Path, dat_subpath: Path = DAT_SUBPATH) -> dict[str, object] | None:
    dat_path = install / dat_subpath
    if not dat_path.is_file():
        return None
    digest = hashlib.sha256()
    size = 0
    with dat_path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
            size += len(block)
    return {"sha256": digest.hexdigest(), "size": size}


def steam_buildid(install: Path, app_id: int | None = AOE2DE_STEAM_APP_ID) -> str | None:
    """The build id in the Steam library's manifest of `app_id`, or None (a Store install, or no app id)."""
    if app_id is None:
        return None
    resolved = install.resolve()
    for ancestor in (resolved, *resolved.parents):
        if ancestor.name == "steamapps":
            try:
                text = (ancestor / f"appmanifest_{app_id}.acf").read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
            match = _BUILDID.search(text)
            return match.group(1) if match else None
    return None


def genieutils_version() -> str | None:
    try:
        return importlib.metadata.version("genieutils-py")
    except importlib.metadata.PackageNotFoundError:
        return None


def _today() -> str:
    return datetime.datetime.now(datetime.UTC).date().isoformat()


@dataclass(frozen=True)
class Context:
    """Everything a run reads or writes, so a test can point all of it at scratch files."""

    tables_dir: Path = TABLES_DIR
    stamp_path: Path = STAMP_PATH
    tools_dir: Path = TOOLS_DIR
    generators: tuple[tuple[str, tuple[str, ...]], ...] = GENERATORS
    genieutils_version: Callable[[], str | None] = genieutils_version
    today: Callable[[], str] = _today
    out: Callable[[str], None] = print
    # Per dataset: dataset_context() replaces these, and tables_dir, for every game but the default.
    dat_subpath: Path = DAT_SUBPATH
    generator_args: tuple[str, ...] = ()
    stamp_key: str | None = None
    # A _dat57 game's: its reader's stamp field (genieutils_version() then gives _dat57.py's sha256),
    # its other files' sizes and its folders' file counts.
    reader_key: str = "genieutils"
    # The reader file whose absence makes that digest None (unused for genieutils).
    reader_path: Path = DAT57_PATH
    install_files: tuple[Path, ...] = ()
    counted_folders: tuple[Path, ...] = ()
    install_hint: str = "no AoE2:DE install visible: pass --install or set AOE2DE_INSTALL_PATH"
    # The Steam app whose manifest holds the build id; None reads none.
    steam_app_id: int | None = AOE2DE_STEAM_APP_ID


# Per install kind read by _dat57 or _dat37: (its other files, its counted folders, its Steam app, the flag and
# variable naming it, the reader's stamp field, digest and file).
_DAT57_INSTALLS = {
    games.AOC_INSTALL: (AOC_INSTALL_FILES, (), None, "--aoc-install", AOC_INSTALL_ENV, "dat57", dat57_digest, DAT57_PATH),
    games.HD_INSTALL: (
        HD_INSTALL_FILES, HD_COUNTED_FOLDERS, HD_STEAM_APP_ID, "--hd-install", HD_INSTALL_ENV, "dat57", dat57_digest, DAT57_PATH,
    ),
    games.AOE1_INSTALL: (
        AOE1_INSTALL_FILES, (), None, "--aoe1-install", AOE1_INSTALL_ENV, "dat37", dat37_digest, DAT37_PATH,
    ),
}


def dataset_context(ctx: Context, dataset: str | games.Game, install: Path | None = None) -> Context:
    """ctx for one game (an id, or a Game not yet registered): the default game (aoe2)
    as given, any other under its own folder of tables_dir (ror/) with its own .dat and
    stamp section, a game whose own install _dat57 reads with that reader and its install's
    files. `install` picks among .dat candidates."""
    game = dataset if isinstance(dataset, games.Game) else games.get(dataset)
    if game.id == games.DEFAULT_ID:
        return ctx
    ctx = replace(
        ctx,
        tables_dir=ctx.tables_dir / tables_subdir(game),
        dat_subpath=dat_subpath(game, install),
        generator_args=("--dataset", game.id),
        stamp_key=game.stamp_key,
    )
    if game.install not in _DAT57_INSTALLS:
        return ctx
    files, folders, app_id, flag, env, reader_key, digest, reader_path = _DAT57_INSTALLS[game.install]
    return replace(
        ctx,
        genieutils_version=digest if ctx.genieutils_version is genieutils_version else ctx.genieutils_version,
        reader_key=reader_key,
        reader_path=reader_path,
        install_files=files,
        counted_folders=folders,
        steam_app_id=app_id,
        install_hint=f"no {game.display_name} install visible: pass {flag} or set {env}",
    )


def outputs_of(generators: Sequence[tuple[str, tuple[str, ...]]]) -> tuple[str, ...]:
    return tuple(name for _script, names in generators for name in names)


def script_for(table: str, generators: Sequence[tuple[str, tuple[str, ...]]] = GENERATORS) -> str | None:
    return next((script for script, names in generators if table in names), None)


def load_stamp(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def stamp_text(stamp: dict) -> str:
    return json.dumps(stamp, indent=2, sort_keys=True) + "\n"


def _section_keys() -> frozenset[str]:
    """The stamp keys that are another game's section, not top-level fields."""
    return frozenset(game.stamp_key for game in games.GAMES if game.stamp_key is not None)


def load_section(ctx: Context) -> dict | None:
    """ctx's dataset's part of the stamp: the top level without the other games' sections, or its section."""
    stamp = load_stamp(ctx.stamp_path)
    if stamp is None:
        return None
    if ctx.stamp_key is None:
        sections = _section_keys()
        return {key: value for key, value in stamp.items() if key not in sections}
    section = stamp.get(ctx.stamp_key)
    return section if isinstance(section, dict) else None


def merged_stamp(ctx: Context, section: dict) -> dict:
    """The whole stamp with ctx's dataset's part replaced by `section`."""
    stamp = load_stamp(ctx.stamp_path) or {}
    if ctx.stamp_key is not None:
        return {**stamp, ctx.stamp_key: section}
    return {**section, **{key: stamp[key] for key in sorted(_section_keys()) if key in stamp}}


def _write_atomic(path: Path, data: bytes) -> None:
    # One fixed sibling and no cleanup: a failed write leaves at most this file.
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _shown(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def stale_against_stamp(
    stamp: dict | None,
    fingerprint: dict[str, object],
    buildid: str | None,
    ctx: Context,
) -> list[str]:
    """One line per way the install or a committed table disagrees with the stamp, each led by
    the stamp field or the table it is about. Empty means current."""
    if stamp is None:
        return [f"{_shown(ctx.stamp_path)}: no readable stamp"]
    recorded = stamp.get("dat") if isinstance(stamp.get("dat"), dict) else {}
    stale = [
        f"dat.{key}: install {fingerprint[key]}, stamp {recorded.get(key)}"
        for key in ("sha256", "size")
        if recorded.get(key) != fingerprint[key]
    ]
    recorded_build = stamp.get("steam_buildid")
    if buildid is not None and recorded_build is not None and buildid != recorded_build:
        stale.append(f"steam_buildid: install {buildid}, stamp {recorded_build}")
    if ctx.install_files:
        recorded_files = stamp.get("install_files") if isinstance(stamp.get("install_files"), dict) else {}
        for name, size in fingerprint.get("install_files", {}).items():
            if recorded_files.get(name) != size:
                stale.append(f"install_files.{name}: install {size}, stamp {recorded_files.get(name)}")
    if ctx.counted_folders:
        recorded_counts = stamp.get("folder_counts") if isinstance(stamp.get("folder_counts"), dict) else {}
        for name, count in fingerprint.get("folder_counts", {}).items():
            if recorded_counts.get(name) != count:
                stale.append(f"folder_counts.{name}: install {count}, stamp {recorded_counts.get(name)}")
    tables = stamp.get("tables") if isinstance(stamp.get("tables"), dict) else {}
    registered = outputs_of(ctx.generators)
    for name in registered:
        path = ctx.tables_dir / name
        if not path.is_file():
            stale.append(f"{name}: missing from {_shown(ctx.tables_dir)}")
        elif name not in tables:
            stale.append(f"{name}: not in the stamp")
        elif tables[name] != table_sha256(path):
            stale.append(f"{name}: differs from the stamp")
    stale.extend(f"{name}: in the stamp, but no generator writes it" for name in sorted(set(tables) - set(registered)))
    return stale


def only_refusal(stamp: dict | None, fingerprint: dict[str, object], buildid: str | None) -> str | None:
    """Why a partial regeneration may not run against this install, or None."""
    if stamp is None:
        return "there is no stamp to compare the install with"
    recorded = stamp.get("dat") if isinstance(stamp.get("dat"), dict) else {}
    if recorded.get("sha256") != fingerprint["sha256"]:
        return f"the install's .dat sha256 is {fingerprint['sha256']}, the stamp records {recorded.get('sha256')}"
    recorded_build = stamp.get("steam_buildid")
    if buildid is not None and recorded_build is not None and buildid != recorded_build:
        return f"the install's Steam buildid is {buildid}, the stamp records {recorded_build}"
    return None


def run_generators(generators: Sequence[tuple[str, tuple[str, ...]]], install: Path, scratch: Path, ctx: Context) -> list[str]:
    """Runs each generator into `scratch`, echoing its output. Returns the scripts that failed."""
    failed = []
    for script, names in generators:
        ctx.out(f"== {script}")
        run = subprocess.run(
            [sys.executable, str(ctx.tools_dir / script), str(install), "--out-dir", str(scratch), *ctx.generator_args],
            capture_output=True, text=True, errors="replace", check=False,
        )
        for stream in (run.stdout, run.stderr):
            if stream.strip():
                ctx.out(stream.rstrip("\n"))
        unwritten = [name for name in names if not (scratch / name).is_file()]
        if run.returncode != 0:
            ctx.out(f"{script}: exited {run.returncode}")
            failed.append(script)
        elif unwritten:
            ctx.out(f"{script}: exited 0 without writing {', '.join(unwritten)}")
            failed.append(script)
    return failed


@contextlib.contextmanager
def _scratch_dir(keep: bool, out: Callable[[str], None]) -> Iterator[Path]:
    if keep:
        kept = Path(tempfile.mkdtemp(prefix="regen_game_data_"))
        try:
            yield kept
        finally:
            out(f"kept the generated tables in {kept}")
        return
    with tempfile.TemporaryDirectory(prefix="regen_game_data_") as tmp:
        yield Path(tmp)


def _read_install(install: Path | None, ctx: Context) -> tuple[dict[str, object], str | None] | None:
    if install is None:
        ctx.out(ctx.install_hint)
        return None
    fingerprint = dat_fingerprint(install, ctx.dat_subpath)
    if fingerprint is None:
        ctx.out(f"not found: {install / ctx.dat_subpath}")
        return None
    buildid = steam_buildid(install, ctx.steam_app_id)
    ctx.out(f"install: {install}")
    ctx.out(f"  {ctx.dat_subpath.as_posix()}: sha256 {fingerprint['sha256']}, {fingerprint['size']} bytes")
    ctx.out(f"  Steam buildid: {buildid if buildid is not None else 'none (no steamapps app manifest)'}")
    if ctx.install_files:
        # Sizes only: the archives are ~100 MB and a patch changes their size.
        sizes = {path.as_posix(): None if (f := _install_file(install, path)) is None else f.stat().st_size for path in ctx.install_files}
        fingerprint = {**fingerprint, "install_files": sizes}
    if ctx.counted_folders:
        # File counts only: a patch that adds art or textures changes them.
        counts = {path.as_posix(): _file_count(install / path) for path in ctx.counted_folders}
        fingerprint = {**fingerprint, "folder_counts": counts}
    return fingerprint, buildid


def _file_count(folder: Path) -> int | None:
    suffixes = (".slp", "_00_color.png")
    try:
        return sum(1 for entry in os.scandir(folder) if entry.is_file() and entry.name.lower().endswith(suffixes))
    except OSError:
        return None


def _dat_part(fingerprint: dict[str, object]) -> dict[str, object]:
    """The stamp's `dat` field: the fingerprint without the install files' sizes and folder counts."""
    return {key: value for key, value in fingerprint.items() if key not in ("install_files", "folder_counts")}


def _describe_stamp(stamp: dict | None, ctx: Context) -> None:
    if stamp is not None:
        ctx.out(f"stamp: {_shown(ctx.stamp_path)}, refreshed {stamp.get('refreshed')}, {ctx.reader_key} {stamp.get(ctx.reader_key)}")


def _stale_and_said(stamp: dict | None, seen: tuple[dict[str, object], str | None], ctx: Context) -> list[str]:
    stale = stale_against_stamp(stamp, *seen, ctx)
    if not stale:
        ctx.out(f"  the install and all {len(outputs_of(ctx.generators))} tables in {_shown(ctx.tables_dir)} match the stamp")
    return stale


def _verdict(stale: list[str], ctx: Context) -> int:
    if stale:
        for line in stale:
            ctx.out(f"STALE {line}")
        ctx.out(_STALE_VERDICT)
        return EXIT_STALE
    ctx.out("game data is current")
    return EXIT_OK


def _missing_genieutils(ctx: Context) -> int:
    if ctx.reader_key != "genieutils":
        ctx.out(f"{_shown(ctx.reader_path)} is missing, so no generator can read this .dat")
        return EXIT_CANNOT
    ctx.out("genieutils-py is not installed, so no generator can run: pip install -r requirements-dev.txt")
    return EXIT_CANNOT


def status(install: Path | None, ctx: Context) -> int:
    seen = _read_install(install, ctx)
    if seen is None:
        return EXIT_CANNOT
    stamp = load_section(ctx)
    _describe_stamp(stamp, ctx)
    return _verdict(_stale_and_said(stamp, seen, ctx), ctx)


def check(install: Path | None, ctx: Context, *, keep: bool = False) -> int:
    seen = _read_install(install, ctx)
    if seen is None:
        return EXIT_CANNOT
    stamp = load_section(ctx)
    _describe_stamp(stamp, ctx)
    version = ctx.genieutils_version()
    if version is None:
        return _missing_genieutils(ctx)
    stale = _stale_and_said(stamp, seen, ctx)
    with _scratch_dir(keep, ctx.out) as scratch:
        failed = run_generators(ctx.generators, install, scratch, ctx)
        stale.extend(f"{script}: the generator failed (its output is above)" for script in failed)
        ctx.out(f"tables in {_shown(ctx.tables_dir)} against a fresh regeneration:")
        for script, names in ctx.generators:
            if script in failed:
                continue
            for name in names:
                committed = ctx.tables_dir / name
                same = committed.is_file() and normalise(committed.read_bytes()) == normalise((scratch / name).read_bytes())
                ctx.out(f"  {name}: {'identical' if same else 'differs'}")
                if not same:
                    stale.append(f"{name}: differs from a fresh regeneration")
    if stamp is not None and stamp.get(ctx.reader_key) != version:
        ctx.out(f"note: this run used {ctx.reader_key} {version}, the stamp records {stamp.get(ctx.reader_key)}")
    return _verdict(stale, ctx)


def regenerate(install: Path | None, ctx: Context, *, only: Sequence[str] = (), keep: bool = False) -> int:
    from descape.scenario_io import is_workshop_subscribed

    for target in (ctx.tables_dir, ctx.stamp_path):
        if is_workshop_subscribed(target):
            ctx.out(f"refusing to write into a subscribed-mods (mods/subscribed/) folder: {target}")
            return EXIT_CANNOT
    seen = _read_install(install, ctx)
    if seen is None:
        return EXIT_CANNOT
    fingerprint, buildid = seen
    stamp = load_section(ctx)
    _describe_stamp(stamp, ctx)
    version = ctx.genieutils_version()
    if version is None:
        return _missing_genieutils(ctx)
    selected = tuple(entry for entry in ctx.generators if not only or entry[0] in only)
    if only:
        refusal = only_refusal(stamp, fingerprint, buildid)
        if refusal is not None:
            ctx.out(f"refusing --only: {refusal}")
            ctx.out("A partial regeneration would mix two game builds. Run tools/regen_game_data.py with no --only first.")
            return EXIT_STALE

    generated: dict[str, bytes] = {}
    with _scratch_dir(keep, ctx.out) as scratch:
        failed = run_generators(selected, install, scratch, ctx)
        if failed:
            ctx.out(f"nothing written: {', '.join(failed)} failed (output above)")
            return EXIT_STALE
        for name in outputs_of(selected):
            generated[name] = normalise((scratch / name).read_bytes())

    ctx.tables_dir.mkdir(parents=True, exist_ok=True)
    for name, data in generated.items():
        target = ctx.tables_dir / name
        if target.is_file() and normalise(target.read_bytes()) == data:
            ctx.out(f"  {name}: unchanged")
        else:
            _write_atomic(target, data)
            ctx.out(f"  {name}: updated")
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in generated.items()}

    if only:
        # Only the regenerated tables' entries move: `refreshed` and the rest describe the full run.
        new_stamp = {**stamp, "tables": {**stamp.get("tables", {}), **hashes}}
        if stamp.get(ctx.reader_key) != version:
            ctx.out(f"note: this run used {ctx.reader_key} {version}, the stamp still records {stamp.get(ctx.reader_key)}")
    else:
        dat = _dat_part(fingerprint)
        same_build = (
            stamp is not None
            and stamp.get("dat") == dat
            and stamp.get("steam_buildid") == buildid
            and stamp.get("install_files") == fingerprint.get("install_files")
            and stamp.get("folder_counts") == fingerprint.get("folder_counts")
        )
        new_stamp = {
            "dat": dat,
            "steam_buildid": buildid,
            ctx.reader_key: version,
            "refreshed": stamp["refreshed"] if same_build and stamp.get("refreshed") else ctx.today(),
            "tables": hashes,
        }
        for key in ("install_files", "folder_counts"):
            if key in fingerprint:
                new_stamp[key] = fingerprint[key]
        if ctx.stamp_key is None:
            new_stamp["_comment"] = STAMP_COMMENT
    if new_stamp == stamp:
        ctx.out(f"  {_shown(ctx.stamp_path)}: unchanged")
    else:
        ctx.stamp_path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(ctx.stamp_path, stamp_text(merged_stamp(ctx, new_stamp)).encode("utf-8"))
        ctx.out(f"  {_shown(ctx.stamp_path)}: updated")
    ctx.out(f"regenerated {len(generated)} of {len(outputs_of(ctx.generators))} tables")
    return EXIT_OK


def _only_scripts(names: Sequence[str], generators: Sequence[tuple[str, tuple[str, ...]]]) -> tuple[list[str], list[str]]:
    """(--only names as registry script names, the ones the registry does not have)."""
    known = {script for script, _names in generators}
    scripts, unknown = [], []
    for name in names:
        script = Path(name).name
        script = script if script.endswith(".py") else f"{script}.py"
        (scripts if script in known else unknown).append(script)
    return scripts, unknown


def main(argv: Sequence[str] | None = None, *, ctx: Context | None = None) -> int:
    ctx = ctx if ctx is not None else Context()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", type=Path, help="AoE2:DE install root (default: the configured install)")
    parser.add_argument(
        "--aoc-install", type=Path,
        help=(
            f"The 1999 Age of Kings / The Conquerors install, for --dataset aoc "
            f"(default: {AOC_INSTALL_ENV}, then config.yaml's {AOC_INSTALL_KEY})"
        ),
    )
    parser.add_argument(
        "--hd-install", type=Path,
        help=(
            f"The Age of Empires II: HD Edition install, for --dataset hd "
            f"(default: {HD_INSTALL_ENV}, then config.yaml's {HD_INSTALL_KEY})"
        ),
    )
    parser.add_argument(
        "--aoe1-install", type=Path,
        help=(
            f"The Age of Empires install with Rise of Rome, for --dataset aoe1 "
            f"(default: {AOE1_INSTALL_ENV}, then config.yaml's {AOE1_INSTALL_KEY})"
        ),
    )
    parser.add_argument("--tables-dir", type=Path, help="Directory holding the tables (default: descape/)")
    parser.add_argument("--stamp", type=Path, help="The stamp file (default: tools/game_data_stamp.json)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Compare the install and the tables with the stamp; run nothing")
    mode.add_argument("--check", action="store_true", help="--status, plus a full regeneration compared with the tables")
    mode.add_argument("--only", nargs="+", metavar="SCRIPT", help="Regenerate only these generators' tables, e.g. gen_unit_stats.py")
    parser.add_argument("--keep", action="store_true", help="Leave the scratch directory of generated tables and print its path")
    named = ", ".join(g.id if g.id == games.DEFAULT_ID else f"{g.id} ({g.display_name})" for g in games.GAMES)
    parser.add_argument(
        "--dataset", choices=(*games.ids(), "all"), default="all",
        help=f"Which game's tables: {named} or all (default)",
    )
    args = parser.parse_args(argv)

    regenerating = not (args.status or args.check)
    if args.keep and args.status:
        parser.error("--keep does nothing with --status, which generates no tables")
    only: list[str] = []
    if args.only:
        only, unknown = _only_scripts(args.only, ctx.generators)
        if unknown:
            parser.error(f"--only: no such generator {', '.join(unknown)} (choose from {', '.join(s for s, _n in ctx.generators)})")

    ctx = replace(
        ctx,
        tables_dir=args.tables_dir if args.tables_dir is not None else ctx.tables_dir,
        stamp_path=args.stamp if args.stamp is not None else ctx.stamp_path,
    )
    if regenerating and ctx.stamp_path.resolve() == STAMP_PATH.resolve() and ctx.tables_dir.resolve() != TABLES_DIR.resolve():
        parser.error("regenerating into --tables-dir needs --stamp too, or the repo's own stamp would describe tables kept elsewhere")
    de_install = args.install if args.install is not None else asset_source.get_de_install_path()
    aoc_install = args.aoc_install if args.aoc_install is not None else aoc_install_path()
    hd_install = args.hd_install if args.hd_install is not None else hd_install_path()
    aoe1_install = args.aoe1_install if args.aoe1_install is not None else aoe1_install_path()
    datasets = list(games.ids()) if args.dataset == "all" else [args.dataset]
    if args.dataset == "all" and de_install is not None:
        # The default game's .dat is never skipped: without it the run reports that it cannot look.
        default_dat = (de_install / dat_subpath(games.default())).is_file()
        skipped = []
        for game in games.GAMES:
            install = install_for(game, de_install, aoc_install, hd_install, aoe1_install)
            if game.id != games.DEFAULT_ID and (install is None or not (install / dat_subpath(game, install)).is_file()):
                skipped.append((game, install))
        datasets = [dataset for dataset in datasets if dataset not in {g.id for g, _install in skipped}]
        left = "looking at the AoE2 tables only" if datasets == [games.DEFAULT_ID] else "skipping its tables"
        for game, install in skipped if default_dat else ():
            where = f"at {install / dat_subpath(game, install)}" if install is not None else "(no install set)"
            ctx.out(f"note: no {game.display_name} .dat {where}: {left}")
    worst = EXIT_OK
    for dataset in datasets:
        if len(datasets) > 1:
            ctx.out(f"=== {games.get(dataset).display_name} ===")
        install = install_for(games.get(dataset), de_install, aoc_install, hd_install, aoe1_install)
        dctx = dataset_context(ctx, dataset, install)
        if args.status:
            result = status(install, dctx)
        elif args.check:
            result = check(install, dctx, keep=args.keep)
        else:
            result = regenerate(install, dctx, only=only, keep=args.keep)
        worst = max(worst, result)
        if result == EXIT_CANNOT:
            break
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
