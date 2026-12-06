"""Age of Empires' derived root: the 1997 install with Rise of Rome unpacked once into DE's layout (TASK-515).

The third recipe beside descape/legacy_content.py's and descape/hd_content.py's,
with the same public functions, key rule, staging-then-rename build and cache
folder shape (CACHE_ROOT/<key>/), so game_dataset.install_root() serves it the
same way. Its install is the 1997 game's own folder holding data/ (the base
game's archives) and data2/ (Rise of Rome's), each file in any case:

- each graphic SLP, Rise of Rome's data2/graphics.drs winning over
  data/graphics.drs, as resources/_common/drs/graphics/slp_<id>.slp;
- each data/Terrain.drs SLP's flat mosaic (its frames before the 16 slope
  tiles, in the 1999 game's frame order: the least seamed of the eight on
  every terrain), as the texture
  resources/_common/terrain/textures/2x/slp_<id>.png (legacy_content's code;
  one that will not build is skipped, logged, and its terrain draws its flat
  colour). The game's border tiles (Border.drs) are not drawn: edges are hard;
- Interfac.drs' palette (bina legacy_content.PALETTE_ID, data2/ then data/),
  with palettes.conf and the neutral player ramp, by legacy_content's code;
- the string tables of language.dll, then languagex.dll (the later winning).

No blendomatic (the game has none) and no portraits (the aoe1 tables' icon
is -1). As legacy_content, nothing here deletes, and its output is the user's
own derived data, never committed or shipped. Qt-free.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path

import platformdirs
import yaml

from descape import drs_archive, games, legacy_content
from descape.legacy_content import META_NAME, Progress, RootBuildError

# Bump on any change to what build_root() writes: every user's root is rebuilt once.
ROOT_FORMAT = 2
# A terrain SLP is its n x n flat mosaic, then one frame for each of the .dat's 16 slope shapes
# (frame_data: 9 or 4 flat frames from 0, measured on data2/empires.dat 2026-12-02). Slopes are DEscape's own.
SLOPE_FRAMES = 16
# The game's tile diamond is 64 px wide (65 x 33 frames).
TILE_PX = 64
CACHE_ROOT = Path(platformdirs.user_cache_dir("DEscape", appauthor=False)) / "game_roots" / "aoe1"
INSTALL_ENV = "AOE1_INSTALL_PATH"
# config.yaml's key, spelled out where it is read and written (tests/test_settings_file_keys.py discovers it there).
INSTALL_KEY = "aoe1_install"
PLACEHOLDER = "The folder holding language.dll, data/ and data2/"

# Rise of Rome's folder first: an archive member it holds replaces the base game's.
ART_DIRS = ("data2", "data")
TERRAIN_DRS = "data/terrain.drs"
STRINGS_DLLS = ("language.dll", "languagex.dll")
# What validate_install() asks of an install, besides one of games.AOE1.dat_subpaths.
REQUIRED_FILES = ("data/graphics.drs", TERRAIN_DRS, "data/interfac.drs", "language.dll")
# Rise of Rome's strings, asked for with its .dat: without them its own units show .dat codes, not names.
EXPANSION_FILES = ("languagex.dll",)

_find = legacy_content._find
_failures: dict[str, str] = {}


def install_path() -> Path | None:
    """The configured Age of Empires install: INSTALL_ENV, else config.yaml's INSTALL_KEY. None when unset or not a folder."""
    raw = os.environ.get(INSTALL_ENV)
    if not raw:
        from descape import asset_source

        try:
            config = yaml.safe_load(asset_source.read_config_text(asset_source.CONFIG_PATH)) or {}
        except (yaml.YAMLError, OSError):
            return None
        raw = config.get("aoe1_install") if isinstance(config, dict) else None
    if not raw:
        return None
    path = Path(str(raw))
    return path if path.is_dir() else None


def save_install_path(path: Path | None) -> None:
    """Persists the Age of Empires install to config.yaml's INSTALL_KEY; None removes it."""
    from descape import asset_source

    asset_source.save_aoe1_install_to_config(path)


def browse_start() -> Path | None:
    """Where Browse opens with no path typed: nowhere in particular, since the game is not on Steam."""
    return None


def _file(install: Path, rel: str) -> Path | None:
    found = _find(install, rel)
    return found if found is not None and found.is_file() else None


def _dat(install: Path) -> Path | None:
    return next((p for rel in games.AOE1.dat_subpaths if (p := _file(install, rel)) is not None), None)


def validate_install(path: Path) -> tuple[bool, str]:
    """Whether `path` is an Age of Empires install with Rise of Rome, with a status line either way."""
    if not Path(path).is_dir():
        return False, f"Not a folder: {path}"
    missing = [rel for rel in REQUIRED_FILES if _file(path, rel) is None]
    if missing:
        return False, f"Not an Age of Empires install: missing {', '.join(missing)}"
    if _dat(path) is None or any(_file(path, rel) is None for rel in EXPANSION_FILES):
        wanted = f"{' or '.join(games.AOE1.dat_subpaths)} with {', '.join(EXPANSION_FILES)}"
        return False, f"No Rise of Rome data here ({wanted}): an install without it is not supported"
    return True, "Age of Empires (Rise of Rome) install found."


def _archives(install: Path, name: str) -> list[Path]:
    """Archive `name` in each of ART_DIRS that has it, in order."""
    return [p for folder in ART_DIRS if (p := _file(install, f"{folder}/{name}")) is not None]


def source_files(install: Path) -> list[Path]:
    """Every install file build_root() reads, the ones present."""
    found = [*_archives(install, "graphics.drs"), *_archives(install, "interfac.drs")]
    found += [p for rel in (TERRAIN_DRS, *STRINGS_DLLS) if (p := _file(install, rel)) is not None]
    return found


def root_key(install: Path) -> str:
    """The derived root's folder name: ROOT_FORMAT, the install path, each source file's path, size and mtime."""
    install = Path(install)
    files = []
    for path in source_files(install):
        stat = path.stat()
        files.append([str(path.relative_to(install)).casefold(), stat.st_size, stat.st_mtime_ns])
    payload = {"format": ROOT_FORMAT, "install": str(install.resolve()), "files": files}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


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
    """For a changed install setting: the next activation tries the build again."""
    _failures.clear()


def ensure_root(install: Path | None = None, progress: Progress | None = None) -> Path | None:
    """The derived root of `install` (default the configured one), built first
    when it is not current. None without a valid install. Raises
    RootBuildError when the build fails, and records it (build_failed())."""
    install = install_path() if install is None else Path(install)
    if install is None or not validate_install(install)[0]:
        return None
    key = str(install)
    try:
        key = root_key(install)
        root = built_root(install)
        return root if root is not None else build_root(install, progress)
    except Exception as exc:  # any failure on a user's own files falls back to the stand-in
        message = f"Could not unpack the Age of Empires install: {type(exc).__name__}: {exc}"
        _failures[key] = message
        raise RootBuildError(message) from exc


def _layered(install: Path, name: str) -> drs_archive.LayeredDrs:
    return drs_archive.LayeredDrs(*(drs_archive.DrsArchive(path) for path in _archives(install, name)))


def build_root(install: Path, progress: Progress | None = None) -> Path:
    """Unpacks `install` into CACHE_ROOT/<root_key()>/ and returns it. A complete root another build placed first is used."""
    step = progress or (lambda _percent, _caption: None)
    install = Path(install)
    key = root_key(install)
    target = CACHE_ROOT / key
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    # What a bad file can fail is read first, so a failed build leaves no staging folder behind.
    step(0, "reading the game's palette and names")
    palette_bytes = _layered(install, "interfac.drs").read("bina", legacy_content.PALETTE_ID)
    ramp = legacy_content.palette_ramp(palette_bytes, "interfac.drs")
    strings, lang = legacy_content._read_strings(install, STRINGS_DLLS)
    graphics = _layered(install, "graphics.drs")
    staging = CACHE_ROOT / f"{key}.partial-{os.getpid()}-{secrets.token_hex(4)}"
    staging.mkdir()
    step(5, "unpacking the unit art")
    folder = staging / legacy_content.GRAPHICS_SUBPATH
    folder.mkdir(parents=True)
    ids = graphics.ids("slp")
    for i, slp_id in enumerate(ids):
        (folder / f"slp_{slp_id}.slp").write_bytes(graphics.read("slp", slp_id))
        if i % 64 == 0:
            step(5 + round(80 * i / len(ids)), "unpacking the unit art")
    step(85, "building the terrain textures")
    terrains = legacy_content._write_terrains(
        install, staging, palette_bytes, TERRAIN_DRS, "aoe1", slope_frames=SLOPE_FRAMES, tile_px=TILE_PX,
    )
    step(90, "copying the palette and names")
    legacy_content.write_palettes(staging, palette_bytes, ramp)
    legacy_content._write_strings(staging, strings, lang)
    meta = {
        "format": ROOT_FORMAT, "key": key, "install": str(install), "language": lang,
        "graphics": len(ids), "terrains": terrains,
    }
    (staging / META_NAME).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    step(100, "done")
    return legacy_content._place(staging, target)
