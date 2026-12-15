"""Which file draws a sprite or terrain texture when the player's cosmetic
mods override the install's: per file stem, the highest-priority drawn mod
that ships one, else the install (None here).

Qt-free module state, read by unit_sprites (sprites), asset_source (terrain
textures, and a data mod's portraits through drawn_roots(), GH #363) and the
viewer (the View > Layers "Mod Art" row, the Mod art list in Settings > Mods,
the status line):

- **Off by module default.** The viewer turns it on from the persisted layer,
  so tests and tools/ never pick up the developer's mods by accident. On, it
  draws only over a game on the AoE2:DE install (live()).
- **Active mods**: the profile id whose mods/mod-status.json is newest
  (content_roots.active_profile_id(); every profile when none has one), its
  mods in ascending Priority (1, the in-game list's top, wins), disabled ones
  included at their stored Priority, then mods the status file does not
  list, by folder name. A mod the game enables draws unless the Settings
  exclusions name it; one it disables draws only when the Settings
  inclusions name it (GH #264). Both are `status_path` strings.
- **Inside one mod, .sld beats .smx**; stems and folder names match
  case-insensitively. `_x1` names are asked for, and their `_x2` copies at
  Graphics Quality Enhanced (GH #241).
- **A data mod's own art** (GH #272): while one is in effect, a stem or
  texture the install lacks is asked for too, so an art mod draws the data
  mod's new objects and terrains (unit_sprites.drawn_frame_count()).
- generation() moves on every change, for caches keyed on the active art
  (render's sprite memo); asset_source.clear_art_caches() is the one call
  that drops the art-derived caches when it does. refresh() re-reads the
  folders only when the profile's mod state moved since the scan, and bumps
  only when what draws changed, not for a mod without art (TASK-438).

Strictly read-only, like content_roots: mod folders under mods/subscribed/ are
re-synced by the game. tests/test_content_roots.py scans this module's source
for write calls. Imports of content_roots and asset_source are local, inside
functions, since asset_source imports this module back.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from descape import debug_log, game_dataset, games

SPRITE_SUFFIXES = (".sld", ".smx")  # preference order inside one mod
GRAPHICS_PARTS = ("drs", "graphics")
TEXTURE_PARTS = ("terrain", "textures", "2x")
PALETTE_PARTS = ("resources", "_common", "palettes")
PALETTE_CONF = "palettes.conf"
WHITE_PLAYER_PALETTE = "playercolor_white.pal"
# palettes.conf number of each unit_sprites.TEAM_COLORS slot's playercolor_*.pal,
# matched by name: GAIA white, then blue, red, green, yellow, teal, purple, grey,
# orange (conf rows 55-62 run blue, red, green, yellow, orange, teal, purple, grey).
TEAM_PALETTE_ROWS = (50, 55, 56, 57, 58, 60, 61, 62, 59)
# What refresh() reports changed: the game's mod list, and what draws.
MODS = "mods"
ART = "art"


@dataclass(frozen=True)
class ModArt:
    """One mod that ships art, for the Settings list and the status line."""

    status_path: str
    title: str
    priority: int | None
    sld: int
    smx: int
    textures: int
    excluded: bool  # in the Settings opt-outs, which apply while the game enables it
    in_game: bool = True  # enabled in mods/mod-status.json
    drawn: bool = True  # drawn while Mod Art is on: by the opt-out when in_game, else by the opt-in


@dataclass
class _Index:
    roots: list  # every candidate mod root, resolution order, exclusions and the game's disabled mods included
    sprites: dict[str, list[tuple[str, Path, str]]]  # stem -> [(status_path, path, format)] in order
    textures: dict[str, list[tuple[str, Path]]]
    counts: dict[str, tuple[int, int, int]]
    disabled: frozenset[str]  # status paths of the roots mod-status.json disables
    portraits: frozenset[str] = frozenset()  # status paths of the roots with a widgetui/ (GH #363)


_enabled = False
_excluded: frozenset[str] = frozenset()
_included: frozenset[str] = frozenset()
_generation = 0
_index: _Index | None = None
_scanned: tuple | None = None  # content_roots.mod_state_signature() taken before _index was built
_palettes: _Palettes | None = None
_lock = threading.RLock()


def generation() -> int:
    return _generation


def enabled() -> bool:
    return _enabled


def for_active_game() -> bool:
    """Whether the active game is one these mods are for: the profile's mods
    are AoE2:DE's, so none draws over a game on another install (the 1999
    game, HD Edition), whatever stem it ships."""
    return game_dataset.game().install == games.AOE2DE_INSTALL


def live() -> bool:
    """On, and for_active_game(): what every lookup here asks before it resolves a file."""
    return _enabled and for_active_game()


def _bump() -> None:
    global _generation
    _generation += 1


def set_enabled(flag: bool) -> bool:
    """Turns mod art on or off; True when that changed anything."""
    global _enabled
    flag = bool(flag)
    if flag == _enabled:
        return False
    _enabled = flag
    _bump()
    return True


def set_excluded(status_paths) -> bool:
    """The Settings opt-outs, as mod-status `Path` strings; True when changed."""
    global _excluded
    new = frozenset(str(p) for p in status_paths)
    if new == _excluded:
        return False
    _excluded = new
    _bump()
    return True


def set_included(status_paths) -> bool:
    """The Settings opt-ins of mods the game disables, as mod-status `Path` strings; True when changed."""
    global _included
    new = frozenset(str(p) for p in status_paths)
    if new == _included:
        return False
    _included = new
    _bump()
    return True


def clear() -> None:
    """Forget the scanned mod folders and palettes (an install or profile change)."""
    global _index, _scanned, _palettes
    with _lock:
        _index = None
        _scanned = None
        _palettes = None
    _bump()


def reset() -> None:
    """Module defaults: off, nothing excluded or included, nothing scanned. For tests."""
    global _enabled, _excluded, _included
    _enabled = False
    _excluded = frozenset()
    _included = frozenset()
    clear()


def _candidate_roots() -> list:
    from descape import content_roots

    profile = content_roots.profile_path()
    if profile is None:
        return []
    active = content_roots.active_profile_id(profile)
    # Disabled mods too, at their stored Priority: Settings can tick one in (GH #264).
    roots = [
        r for r in content_roots.content_roots(install=None, profile=profile, include_disabled=True)
        if r.kind in (content_roots.KIND_MOD_SUBSCRIBED, content_roots.KIND_MOD_LOCAL)
        and (active is None or r.profile_id == active)
    ]
    return sorted(roots, key=lambda r: (r.priority is None, r.priority or 0, r.mod_id.casefold(), r.profile_id or ""))


def _is_file(entry: os.DirEntry) -> bool:
    try:
        return entry.is_file()
    except OSError:
        return False


def _listing(folder: Path | None) -> list[Path]:
    if folder is None:
        return []
    try:
        # scandir's types come with the listing: a stat per file took 54 s over a 7,790-file mod on WSL's /mnt/c (GH #272).
        with os.scandir(folder) as entries:
            return sorted(folder / entry.name for entry in entries if _is_file(entry))
    except OSError as exc:
        debug_log.log(f"mod art: cannot list {folder} ({exc!r})", level=debug_log.WARNING)
        return []


def _build_index() -> _Index:
    from descape import asset_source, content_roots

    roots = _candidate_roots()
    sprites: dict[str, list[tuple[str, Path, str]]] = {}
    textures: dict[str, list[tuple[str, Path]]] = {}
    counts: dict[str, tuple[int, int, int]] = {}
    for root in roots:
        common = root.common
        by_stem: dict[str, tuple[Path, str]] = {}
        sld = smx = 0
        for path in _listing(content_roots.child_dir(common, *GRAPHICS_PARTS)):
            suffix = path.suffix.casefold()
            if suffix not in SPRITE_SUFFIXES:
                continue
            sld += suffix == ".sld"
            smx += suffix == ".smx"
            stem = path.stem.casefold()
            held = by_stem.get(stem)
            if held is None or SPRITE_SUFFIXES.index(suffix) < SPRITE_SUFFIXES.index("." + held[1]):
                by_stem[stem] = (path, suffix[1:])
        for stem, (path, fmt) in by_stem.items():
            sprites.setdefault(stem, []).append((root.status_path, path, fmt))
        texture_files = _listing(content_roots.child_dir(common, *TEXTURE_PARTS))
        for path in texture_files:
            textures.setdefault(path.name.casefold(), []).append((root.status_path, path))
        counts[root.status_path] = (sld, smx, len(texture_files))
    disabled = frozenset(root.status_path for root in roots if not root.enabled)
    portraits = frozenset(
        root.status_path for root in roots if content_roots.child_dir(root.path, asset_source.UI_DIR) is not None
    )
    return _Index(roots, sprites, textures, counts, disabled, portraits)


def _signature() -> tuple | None:
    from descape import content_roots

    profile = content_roots.profile_path()
    return None if profile is None else content_roots.mod_state_signature(profile)


def _get_index() -> _Index:
    global _index, _scanned
    with _lock:
        if _index is None:
            # Before the build, so a write racing the scan shows as a moved signature next time.
            _scanned = _signature()
            _index = _build_index()
        return _index


def _art_part(index: _Index) -> tuple:
    """What drawing reads from an index: each stem's and texture's mods in
    order, and the art mods' counts and in-game state. A mod shipping only
    portraits (a widgetui/, GH #363) counts as an art mod; mods without art are
    left out, so toggling one changes nothing drawn."""
    art = {path: counts for path, counts in index.counts.items() if any(counts) or path in index.portraits}
    return index.sprites, index.textures, art, index.disabled.intersection(art)


def refresh() -> frozenset[str]:
    """Picks up a change in the game's mod list since the scan (TASK-438):
    re-reads the folders when the profile's mod state moved and swaps the new
    index in when it differs, so the game's identical rewrite at launch is a
    no-op. Returns what changed: empty, {MODS} (the list, say an AI-only mod
    toggled), or {MODS, ART} when what draws changed too, the one case that
    bumps. Empty with nothing scanned yet. Blind to a mod's files replaced in place (clear() is)."""
    global _index, _scanned
    with _lock:
        if _index is None:
            return frozenset()
        signature = _signature()
        if signature == _scanned:
            return frozenset()
        fresh = _build_index()
        _scanned = signature
        if fresh == _index:
            return frozenset()
        art_moved = _art_part(fresh) != _art_part(_index)
        _index = fresh
    if not art_moved:
        return frozenset({MODS})
    _bump()
    return frozenset({MODS, ART})


def _drawn(status_path: str, index: _Index) -> bool:
    """A mod the game enables draws unless opted out; one it disables only when opted in."""
    if status_path in index.disabled:
        return status_path in _included
    return status_path not in _excluded


def mods_with_art() -> list[ModArt]:
    """Every candidate mod shipping sprites or terrain textures, in resolution
    order, so Settings can list them: excluded ones and the ones the game
    disables included, each flagged."""
    index = _get_index()
    found = []
    for root in index.roots:
        sld, smx, tex = index.counts.get(root.status_path, (0, 0, 0))
        if sld or smx or tex:
            found.append(ModArt(
                root.status_path, root.mod_id, root.priority, sld, smx, tex, root.status_path in _excluded,
                in_game=root.enabled, drawn=_drawn(root.status_path, index),
            ))
    return found


def drawn_roots() -> list[Path]:
    """Every drawn mod's folder in resolution order, [] while off: where a data
    mod's portraits are looked up after its own folder (GH #363). Counts mods
    shipping no sprite or texture too, which mods_with_art() leaves out."""
    if not live():
        return []
    index = _get_index()
    return [root.path for root in index.roots if _drawn(root.status_path, index)]


def drawn_sprite_mods() -> bool:
    """Whether any drawn mod ships a sprite, False while off: with none,
    resolve_sprite() answers None for every stem, so no mod widens a reach."""
    if not live():
        return False
    index = _get_index()
    return any(_drawn(status_path, index) for entries in index.sprites.values() for status_path, _p, _f in entries)


def resolve_sprite(file_name: str) -> tuple[Path, str] | None:
    """(path, "sld" | "smx") of the highest-priority drawn mod's file for
    this stem, or None: off, or no drawn mod ships it (the install draws)."""
    if not live():
        return None
    index = _get_index()
    for status_path, path, fmt in index.sprites.get(file_name.casefold(), ()):
        if _drawn(status_path, index):
            return path, fmt
    return None


def resolve_terrain_texture(file_name: str) -> Path | None:
    """The highest-priority drawn mod's terrain/textures/2x/<file_name>, or None."""
    if not live():
        return None
    index = _get_index()
    for status_path, path in index.textures.get(file_name.casefold(), ()):
        if _drawn(status_path, index):
            return path
    return None


class _Palettes:
    """palettes.conf's numbered palettes, each read from the install on first use."""

    def __init__(self, folder: Path | None):
        self.folder = folder
        self.files: dict[int, str] = {}
        self.loaded: dict[int, np.ndarray | None] = {}
        self.shades = None
        self.rows: np.ndarray | bool | None = False  # False: not read yet
        if folder is None:
            return
        try:
            text = (folder / PALETTE_CONF).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            debug_log.log(f"mod art: no {PALETTE_CONF} ({exc!r})", level=debug_log.WARNING)
            return
        for raw in text.splitlines():
            number, _, name = raw.split("//", 1)[0].strip().partition(",")
            if name and number.strip().isdigit():
                self.files[int(number)] = name.strip()

    def get(self, number: int, default=None):
        if number not in self.loaded:
            self.loaded[number] = self._load(self.files.get(number))
        found = self.loaded[number]
        return default if found is None else found

    def _load(self, name: str | None) -> np.ndarray | None:
        from descape import slp_decoder, smx_decoder

        if name is None or self.folder is None:
            return None
        try:
            return smx_decoder.palette_array(slp_decoder.load_palette_rgba(self.folder / name))
        except (OSError, ValueError, IndexError) as exc:
            debug_log.log(f"mod art: palette {name} unreadable ({exc!r})", level=debug_log.WARNING)
            return None

    def player_shades(self) -> np.ndarray:
        from descape import slp_decoder, smx_decoder

        if self.shades is None:
            try:
                white = slp_decoder.load_palette(self.folder / WHITE_PLAYER_PALETTE) if self.folder else []
            except (OSError, ValueError, IndexError):
                white = []
            self.shades = smx_decoder.player_shades(white)
        return self.shades

    def player_rows(self) -> np.ndarray | None:
        if self.rows is False:
            found = [self.get(number) for number in TEAM_PALETTE_ROWS]
            if any(row is None or len(row) < 256 for row in found):
                self.rows = None
            else:
                self.rows = np.ascontiguousarray(np.stack([row[:256, :3] for row in found]))
        return self.rows


def _get_palettes() -> _Palettes:
    global _palettes
    from descape import asset_source, content_roots

    with _lock:
        if _palettes is None:
            install = asset_source.get_de_install_path()
            folder = None if install is None else content_roots.child_dir(install, *PALETTE_PARTS)
            _palettes = _Palettes(folder)
        return _palettes


def palettes() -> _Palettes:
    """The install's palettes by number, a mapping with .get() (smx_decoder's input)."""
    return _get_palettes()


def player_shades() -> np.ndarray:
    return _get_palettes().player_shades()


def player_rows() -> np.ndarray | None:
    """(9, 256, 3) uint8: each TEAM_COLORS slot's playercolor palette, the
    rows the game's .smx shader reads (TEAM_PALETTE_ROWS), or None when any is
    missing (smx_decoder then falls back to player_shades())."""
    return _get_palettes().player_rows()
