"""Age of Empires: Definitive Edition's derived root: the files its tables need, gathered once into DE's layout (TASK-688, D).

The fourth recipe beside descape/legacy_content.py's, with the same public
functions, staging-then-rename build and cache folder shape
(CACHE_ROOT/<key>/), so game_dataset.install_root() serves it the same way.
The aoede tables carry a compatibility record (unit_graphic_map.json's
`install_record`, written by tools/_aoede_art.py): the .dat's digest, each x1
`Assets/SLP` file the tables draw with its packed digest, and the palettes
those files need. Only an install whose files match it is used, so the tables
always describe the art they draw. Under CACHE_ROOT/<key>/ build_root() writes:

- each record file the graphic tables draw, unpacked (slp_de.unpack()) to
  resources/_common/drs/graphics/<stem>.slp, so a decode after the byte cache
  lets go reads the same bytes again without inflating;
- each terrain texture's file (the terrain_texture_map's names) as its square
  texture resources/_common/terrain/textures/2x/<stem>.png, by
  terrain_mosaic.square_texture() at an 80 px tile. A terrain frame's
  opacity is its command coverage: the water files store real colour with an
  alpha byte of 0 (the game's water shader reads it);
- the record's palettes under resources/_common/palettes, with a
  palettes.conf naming only those (sprite_art reads them through slp_de);
- each Data/Localization/<lang>/strings.txt (`<id>,"text"`, the same escapes
  as DE's key-value files) as resources/<folder>/strings/key-value/
  key-value-strings-utf8.txt, ids and text verbatim.

Every input is hashed as it is read and the build fails on any that differs
from the record. root_key() keys the root by ROOT_FORMAT, the record's digest,
the resolved install path, Steam's build id and each input's name, size and
mtime; it is computed once per install by snapshot() and kept until refresh()
or forget_failures(), so built_root() does no I/O beyond one stat during a
draw. A warm open therefore trusts the bytes verified when the root was built
while the inputs' sizes and mtimes stand; verify_install() rehashes every
input (the explicit Load). Before the root is published its inputs are
stat-ed again, and a changed one fails the build. As the other recipes,
nothing here deletes and nothing writes to the install. Qt-free.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import struct
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import platformdirs
import yaml

from descape import legacy_content
from descape.legacy_content import META_NAME, Progress, RootBuildError

# Bump on any change to what build_root() writes: every user's root is rebuilt once.
ROOT_FORMAT = 1
CACHE_ROOT = Path(platformdirs.user_cache_dir("DEscape", appauthor=False)) / "game_roots" / "aoede"
INSTALL_ENV = "AOEDE_INSTALL_PATH"
# config.yaml's key, spelled out where it is read and written (tests/test_settings_file_keys.py discovers it there).
INSTALL_KEY = "aoede_install"
PLACEHOLDER = "The AoEDE folder holding Data/ and Assets/"
# The game whose tables carry the compatibility record (unit_graphic_map.json), read whatever game is shown.
DATASET = "aoede"

DAT = "Data/empires.dat"
SLP_DIR = "Assets/SLP"
PALETTES_DIR = "Assets/Palettes"
LOCALIZATION_DIR = "Data/Localization"
STRINGS_TXT = "strings.txt"
# The diamond's width in AoE:DE's x1 terrain art (81 x 41 boxes overlapping by a pixel).
TERRAIN_TILE_PX = 80
# AoE:DE's language folders where DE's resources/ folder differs.
LANGUAGE_FOLDERS = {"zhs": "zh", "zht": "tw"}
STEAM_FOLDER = "AoEDE"
STEAM_MANIFEST = "appmanifest_1017900.acf"
# Free space a build leaves beyond what it writes.
SPACE_MARGIN = 256 << 20

_STRINGS_ENTRY = re.compile(r'(\d+),\s*"((?:[^"\\]|\\.)*)"')
_STRINGS_LINE = re.compile(rf"(?:{_STRINGS_ENTRY.pattern}\s*)+")
_failures: dict[str, str] = {}
_snapshots: dict[str, Snapshot] = {}


@dataclass(frozen=True)
class Snapshot:
    """One look at an install: its key, each record input's path, and their (size, mtime) signature."""

    key: str
    inputs: dict[str, Path]
    signature: tuple


class IncompatibleInstall(ValueError):
    """An install whose files are not the ones the aoede tables were generated from."""


def _file_names(*tables: object) -> set[str]:
    """Every `file_name` string anywhere in the tables: entries, pieces, flags, building art."""
    found: set[str] = set()
    stack = list(tables)
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if isinstance(item.get("file_name"), str):
                found.add(item["file_name"])
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


@lru_cache(maxsize=2)
def _tables(dataset: str) -> tuple[dict, frozenset[str], frozenset[str]]:
    """(the compatibility record, the terrain texture stems, the stems the graphic tables draw) of
    `dataset`'s own tables, whatever game is shown. OSError, ValueError (also an unregistered dataset)
    or KeyError when they are missing, carry no record or name a file it does not list."""
    from descape import game_dataset

    def table(name: str) -> dict:
        return json.loads(game_dataset.table_path(name, dataset=dataset).read_text(encoding="utf-8"))

    graphics = table("unit_graphic_map.json")
    record = graphics["install_record"]
    terrain = frozenset(name.removesuffix(".png") for name in table("terrain_texture_map.json")["mapping"].values())
    drawn = frozenset(_file_names(graphics["graphics"], table("building_art_map.json")))
    if not terrain | drawn <= record["slp"].keys():
        raise ValueError("the aoede tables name a file their compatibility record does not list")
    return record, terrain, drawn


def record() -> dict:
    return _tables(DATASET)[0]


def _record_digest() -> str:
    return hashlib.sha256(json.dumps(record(), sort_keys=True).encode()).hexdigest()


def install_path() -> Path | None:
    """The configured install: INSTALL_ENV, else config.yaml's INSTALL_KEY. None when unset or not a folder."""
    raw = os.environ.get(INSTALL_ENV)
    if not raw:
        from descape import asset_source

        try:
            config = yaml.safe_load(asset_source.read_config_text(asset_source.CONFIG_PATH)) or {}
        except (yaml.YAMLError, OSError):
            return None
        raw = config.get("aoede_install") if isinstance(config, dict) else None
    if not raw:
        return None
    path = Path(str(raw))
    return path if path.is_dir() else None


def save_install_path(path: Path | None) -> None:
    """Persists the install to config.yaml's INSTALL_KEY by asset_source's read-modify-write; None removes it."""
    from descape import asset_source

    config = asset_source._config_for_write()
    if path is None:
        config.pop("aoede_install", None)
    else:
        config["aoede_install"] = str(path)
    asset_source.write_config_file(asset_source.CONFIG_PATH, config)


def _steamapps_candidates() -> list[Path]:
    """steamapps folders worth looking in: the AoE2:DE install's library, then Steam's usual roots."""
    from descape import asset_source

    found = []
    de = asset_source.get_de_install_path()
    if de is not None:
        found.extend(p for p in (de, *de.parents) if p.name.casefold() == "steamapps")
    home = Path.home()
    roots = (home / ".steam" / "steam", home / ".local" / "share" / "Steam", Path("C:/Program Files (x86)/Steam"))
    found.extend(root / "steamapps" for root in roots)
    return found


def _library_paths(steamapps: Path) -> list[Path]:
    """The steamapps folder of each library steamapps/libraryfolders.vdf names, this one first."""
    paths = [steamapps]
    try:
        text = (steamapps / "libraryfolders.vdf").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return paths
    found = re.findall(r'"path"\s+"((?:[^"\\]|\\.)*)"', text)
    paths.extend(Path(raw.replace("\\\\", "\\")) / "steamapps" for raw in found)
    return paths


def browse_start() -> Path | None:
    """<library>/steamapps/common/AoEDE in a Steam library this machine has, when that folder exists. Only
    where Browse opens: a guessed install is never saved or used."""
    seen = set()
    for steamapps in _steamapps_candidates():
        for library in _library_paths(steamapps):
            candidate = library / "common" / STEAM_FOLDER
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_dir():
                return candidate
    return None


def _slp_files(install: Path) -> dict[str, Path]:
    """Assets/SLP's .slp files by casefolded stem; a stem two files share is left out (the record then misses it)."""
    folder = legacy_content._find(install, SLP_DIR)
    found: dict[str, list[Path]] = {}
    if folder is not None and folder.is_dir():
        with os.scandir(folder) as entries:
            for entry in entries:
                stem, dot, ext = entry.name.rpartition(".")
                if dot and ext.casefold() == "slp" and entry.is_file():
                    found.setdefault(stem.casefold(), []).append(Path(entry.path))
    return {stem: paths[0] for stem, paths in found.items() if len(paths) == 1}


def _strings_files(install: Path) -> dict[str, Path]:
    """Each Data/Localization/<lang>/strings.txt, by DE's resources/ folder name for its language."""
    folder = legacy_content._find(install, LOCALIZATION_DIR)
    found = {}
    if folder is not None and folder.is_dir():
        for lang in sorted(p for p in folder.iterdir() if p.is_dir()):
            path = legacy_content._find(lang, STRINGS_TXT)
            if path is not None and path.is_file():
                found[LANGUAGE_FOLDERS.get(lang.name.casefold(), lang.name.casefold())] = path
    return found


def _inputs(install: Path) -> tuple[dict[str, Path], list[str]]:
    """({input name: path} for the record's .dat, x1 files and palettes, the names the install lacks)."""
    rec = record()
    inputs: dict[str, Path] = {}
    missing = []
    dat = legacy_content._find(install, DAT)
    if dat is not None and dat.is_file():
        inputs["dat"] = dat
    else:
        missing.append(DAT)
    files = _slp_files(install)
    for stem in rec["slp"]:
        if stem in files:
            inputs[f"slp/{stem}"] = files[stem]
        else:
            missing.append(f"{SLP_DIR}/{stem}.slp")
    palettes = legacy_content._find(install, PALETTES_DIR)
    for name in rec["palettes"]:
        path = None if palettes is None else legacy_content._find(palettes, name)
        if path is not None and path.is_file():
            inputs[f"palettes/{name}"] = path
        else:
            missing.append(f"{PALETTES_DIR}/{name}")
    return inputs, missing


def _expected(name: str) -> dict:
    rec = record()
    if name == "dat":
        return rec["dat"]
    kind, _, member = name.partition("/")
    return rec[kind][member]


def _signature(inputs: dict[str, Path], extra: list[Path]) -> tuple:
    entries = []
    for name, path in sorted(inputs.items()):
        stat = path.stat()
        entries.append((name, stat.st_size, stat.st_mtime_ns))
    for path in extra:
        stat = path.stat()
        entries.append((str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(entries)


def _steam_buildid(install: Path) -> str | None:
    """The build id in `<steamapps>/appmanifest_1017900.acf` beside a Steam install, else None."""
    try:
        text = (install.parent.parent / STEAM_MANIFEST).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(r'"buildid"\s+"(\d+)"', text)
    return match.group(1) if match else None


def _check(install: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """(the record's inputs, the strings files) of a structurally sound, size-matching install. Raises
    IncompatibleInstall with a status line otherwise. Reads only the .dat, which it hashes."""
    if not install.is_dir():
        raise IncompatibleInstall(f"Not a folder: {install}")
    try:
        rec = record()
    except (OSError, ValueError, KeyError) as exc:
        raise IncompatibleInstall(f"This DEscape has no Age of Empires: Definitive Edition data ({exc})") from None
    inputs, missing = _inputs(install)
    strings = _strings_files(install)
    if "dat" not in inputs or legacy_content._find(install, SLP_DIR) is None:
        raise IncompatibleInstall(f"Not an Age of Empires: Definitive Edition install: missing {DAT} or {SLP_DIR}/")
    if not strings:
        raise IncompatibleInstall(f"Not usable: no {LOCALIZATION_DIR}/<language>/{STRINGS_TXT}")
    if hashlib.sha256(inputs["dat"].read_bytes()).hexdigest() != rec["dat"]["sha256"]:
        raise IncompatibleInstall(
            f"Unrecognized {DAT}: this DEscape reads the build its data was generated from; update DEscape for this one"
        )
    if missing:
        raise IncompatibleInstall(f"Missing {len(missing)} file(s) DEscape draws, e.g. {', '.join(missing[:3])}")
    changed = [name for name, path in inputs.items() if path.stat().st_size != _expected(name)["size"]]
    if changed:
        raise IncompatibleInstall(f"{len(changed)} file(s) differ from the build DEscape reads, e.g. {', '.join(changed[:3])}")
    return inputs, strings


def validate_install(path: Path) -> tuple[bool, str]:
    """Whether `path` is an install the tables describe, with a status line either way: its .dat hashed,
    every record file present at its recorded size. verify_install() also hashes the art."""
    try:
        _check(Path(path))
    except IncompatibleInstall as exc:
        return False, str(exc)
    except OSError as exc:
        return False, f"Could not read the install: {exc}"
    return True, "Age of Empires: Definitive Edition install found."


def verify_install(path: Path) -> tuple[bool, str]:
    """validate_install() plus every record file rehashed: the explicit Load, which a changed file
    behind an unchanged size and mtime cannot pass."""
    try:
        inputs, _strings = _check(Path(path))
        for name, source in inputs.items():
            if hashlib.sha256(source.read_bytes()).hexdigest() != _expected(name)["sha256"]:
                return False, f"{source.name} differs from the build DEscape reads"
    except IncompatibleInstall as exc:
        return False, str(exc)
    except OSError as exc:
        return False, f"Could not read the install: {exc}"
    return True, "Age of Empires: Definitive Edition install found and verified."


def source_files(install: Path) -> list[Path]:
    """Every install file build_root() reads, the ones present."""
    inputs, _missing = _inputs(Path(install))
    return [*inputs.values(), *_strings_files(Path(install)).values()]


def snapshot(install: Path) -> Snapshot:
    """The install's key and input signature, computed once and kept until refresh(): the boundary
    (an open, an activation, a Load) calls refresh() first, so draws in between stat nothing."""
    install = Path(install)
    held = _snapshots.get(str(install))
    if held is not None:
        return held
    inputs, _missing = _inputs(install)
    strings = list(_strings_files(install).values())
    signature = _signature(inputs, strings)
    payload = {
        "format": ROOT_FORMAT, "record": _record_digest(), "install": str(install.resolve()),
        "build": _steam_buildid(install), "files": signature,
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]
    snap = Snapshot(key, inputs, signature)
    _snapshots[str(install)] = snap
    return snap


def refresh(install: Path | None = None) -> None:
    """Forgets the snapshot of `install` (default every one): the next look stats its files again."""
    if install is None:
        _snapshots.clear()
    else:
        _snapshots.pop(str(Path(install)), None)


def root_key(install: Path) -> str:
    return snapshot(install).key


def built_root(install: Path | None) -> Path | None:
    """The current derived root of `install`, or None while it is not built. Never builds."""
    if install is None:
        return None
    root = CACHE_ROOT / root_key(install)
    return root if (root / META_NAME).is_file() else None


def build_failed(install: Path) -> str | None:
    """Why the last build of `install`'s current root failed in this process, or None."""
    return _failures.get(root_key(install))


def forget_failures() -> None:
    """For a changed install setting: the next activation looks again and tries the build again."""
    _failures.clear()
    _snapshots.clear()


def ensure_root(install: Path | None = None, progress: Progress | None = None) -> Path | None:
    """The derived root of `install` (default the configured one), built first when it is not
    current. None without a valid install. Raises RootBuildError when the build fails, and records
    it (build_failed())."""
    install = install_path() if install is None else Path(install)
    if install is None or not validate_install(install)[0]:
        return None
    key = str(install)
    try:
        key = root_key(install)
        root = built_root(install)
        return root if root is not None else build_root(install, progress)
    except Exception as exc:  # any failure on a user's own files falls back to the stand-in
        message = f"Could not unpack the Age of Empires: Definitive Edition install's files: {type(exc).__name__}: {exc}"
        _failures[key] = message
        raise RootBuildError(message) from exc


def _verified(name: str, source: Path) -> bytes:
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != _expected(name)["sha256"]:
        raise IncompatibleInstall(f"{source.name} differs from the build DEscape reads")
    return data


def _inflated_size(source: Path) -> int:
    with source.open("rb") as handle:
        head = handle.read(8)
    return struct.unpack_from("<I", head, 4)[0] if len(head) == 8 else 0


def _check_space(snap: Snapshot, terrain: frozenset[str], drawn: frozenset[str]) -> None:
    need = sum(_inflated_size(path) for name, path in snap.inputs.items() if name.startswith("slp/") and name[4:] in drawn)
    need += len(terrain) * (2 << 20) + SPACE_MARGIN
    free = shutil.disk_usage(CACHE_ROOT).free
    if free < need:
        raise RootBuildError(f"needs about {need >> 20} MB free in {CACHE_ROOT}, has {free >> 20} MB")


def terrain_frames(art, data: bytes, palettes) -> list:
    """A terrain file's frames as RGBA diamonds in stored order, each pixel opaque where a command drew it."""
    import numpy as np

    frames = []
    for i in range(art.frame_count):
        main = art.decode_frame(i, data, palettes).main
        _values, kind = art.runs(i, data)
        if main is None or not kind.any():
            raise ValueError(f"frame {i} is empty")
        main = main.copy()
        main[..., 3] = np.where(kind > 0, 255, 0)
        frames.append(main)
    return frames


def _write_terrain(stem: str, data: bytes, out: Path) -> bool:
    """The terrain file's square texture as <stem>.png; False, logged, when it will not decode (the terrain
    then draws its flat colour, as under the other recipes)."""
    import numpy as np
    from PIL import Image

    from descape import asset_source, debug_log, slp_de, terrain_mosaic

    try:
        inner = slp_de.unpack(data)
        art = slp_de.SLPDEArt(inner, keep_data=False)
        texture = terrain_mosaic.square_texture(terrain_frames(art, inner, {}), TERRAIN_TILE_PX)
    except (slp_de.SLPError, ValueError) as exc:
        debug_log.log(f"aoede root: terrain {stem} not built ({exc})", level=debug_log.WARNING)
        return False
    folder = out / asset_source.TERRAIN_TEXTURE_SUBPATH
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(texture)).save(folder / f"{stem}.png")
    return True


def _write_palettes(snap: Snapshot, out: Path) -> int:
    folder = out / legacy_content.PALETTE_SUBPATH
    folder.mkdir(parents=True)
    copied = set()
    for name, source in snap.inputs.items():
        if name.startswith("palettes/") and name != f"palettes/{legacy_content.PALETTES_CONF}":
            (folder / name[len("palettes/"):]).write_bytes(_verified(name, source))
            copied.add(name[len("palettes/"):])
    conf = _verified(f"palettes/{legacy_content.PALETTES_CONF}", snap.inputs[f"palettes/{legacy_content.PALETTES_CONF}"])
    kept = []
    for raw in conf.decode("utf-8-sig").splitlines():
        key, _, name = raw.strip().partition(",")
        if key.strip().isdigit() and name.strip() in copied:
            kept.append(f"{key.strip()},{name.strip()}\n")
    (folder / legacy_content.PALETTES_CONF).write_text("".join(kept), encoding="utf-8")
    return len(copied)


def convert_strings(text: str) -> tuple[str, int]:
    """strings.txt text as a DE key-value file, ids and escaped text verbatim, and how many lines were skipped."""
    lines, skipped = [], 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        # One line may hold several entries (one Hindi line holds two); a line that is not whole entries is skipped.
        if _STRINGS_LINE.fullmatch(line) is None:
            skipped += 1
            continue
        lines.extend(f'{m.group(1)} "{m.group(2)}"\n' for m in _STRINGS_ENTRY.finditer(line))
    return "".join(lines), skipped


def _write_strings(strings: dict[str, Path], out: Path) -> int:
    from descape import debug_log

    for folder, source in strings.items():
        text, skipped = convert_strings(source.read_text(encoding="utf-8-sig", errors="replace"))
        if skipped:
            debug_log.log(f"aoede root: {skipped} unreadable line(s) in {source}", level=debug_log.INFO)
        path = out / legacy_content.STRINGS_SUBPATH.format(lang=folder)
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    return len(strings)


def build_root(install: Path, progress: Progress | None = None) -> Path:
    """Gathers `install` into CACHE_ROOT/<root_key()>/ and returns it. A complete root another build placed first is
    used. Raises IncompatibleInstall for a file that differs from the record, RootBuildError for too little space or
    an input that changed during the build."""
    step: Callable[[int, str], None] = progress or (lambda _percent, _caption: None)
    install = Path(install)
    inputs, strings = _check(install)
    snap = snapshot(install)
    # Never refresh here: a failure must stay recorded under the key build_failed() looks up until the boundary.
    if _signature(inputs, list(strings.values())) != snap.signature:
        raise RootBuildError("the install's files changed since it was opened; open the file again")
    _record, terrain, drawn = _tables(DATASET)
    target = CACHE_ROOT / snap.key
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    _check_space(snap, terrain, drawn)
    step(0, "checking the install's files")
    for name, source in snap.inputs.items():  # every digest before anything is written
        _verified(name, source)
    staging = CACHE_ROOT / f"{snap.key}.partial-{os.getpid()}-{secrets.token_hex(4)}"
    staging.mkdir()
    from descape import slp_de

    graphics = staging / legacy_content.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    art = sorted(name for name in snap.inputs if name.startswith("slp/"))
    terrains = 0
    for i, name in enumerate(art):
        stem = name[len("slp/"):]
        data = _verified(name, snap.inputs[name])
        if stem in terrain:
            terrains += _write_terrain(stem, data, staging)
        if stem in drawn:
            (graphics / f"{stem}.slp").write_bytes(slp_de.unpack(data))
        if i % 16 == 0:
            step(round(85 * i / len(art)), "unpacking the art and building the terrain textures")
    step(85, "copying the palettes and names")
    _verified("dat", snap.inputs["dat"])
    palettes = _write_palettes(snap, staging)
    languages = _write_strings(strings, staging)
    if _signature(snap.inputs, list(strings.values())) != snap.signature:
        raise RootBuildError("the install's files changed during the build; open the file again")
    meta = {
        "format": ROOT_FORMAT, "key": snap.key, "install": str(install), "graphics": len(drawn),
        "terrains": terrains, "palettes": palettes, "languages": languages,
    }
    (staging / META_NAME).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    step(100, "done")
    return legacy_content._place(staging, target)
