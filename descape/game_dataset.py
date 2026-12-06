"""Which game's data DEscape reads: Age of Empires II, Return of Rome or the 1999 game (GH #67).

Each game is a descriptor in descape/games.py; this module holds the active
content stack and resolves tables, install files and strings through it
(docs/GAME_DATA.md, "The content stack").

Return of Rome (RoR) has its own empires2_x2_p1.dat, and the same unit const
means a different unit there (93 is Spearman in AoE2 and Hoplite in RoR). So
every table generated from the .dat (tools/regen_game_data.py) has a RoR copy
under descape/ror/, and RoR art lives under the install's modes/Pompeii/,
which mirrors the install's own layout and falls back to it file by file.

One process-wide ContentStack, AoE2 with no data mod by default, replaced
whole on every change. The viewer sets the game from the open file's
(file_game(): its own, or its stand-in's while its own install is not
configured()) or the Settings > Advanced > Game data choice, and
lock_reason() says when that shows a document view-only. table_path()
picks a generated table's copy, resource_path() an install file's, and
cache() keys a loader's cache by the stack's tables_key. A change runs
asset_source.clear_install_caches() with the layers it changed (TABLES, ROOTS),
then the on_switch() hooks. Qt-free, and importing it reads no file.

A data mod (GH #58) replaces a game's .dat: set_data_mod() names a folder of
tables derived from the mod's own .dat (descape/dat_cache.py), which
table_path() then returns in place of the committed ones, and the mod's
strings files go on top of the game's. It is in effect only while a game with
Game.data_mods is active (AoE2); under Return of Rome it stays set but inert.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, update_wrapper
from pathlib import Path
from typing import TYPE_CHECKING

from descape import games

if TYPE_CHECKING:
    from descape.dat_derive import DeriveWarning

# The games' ids, as plain strings for set_active() callers.
AOE2 = "aoe2"
ROR = "ror"
AOE1 = "aoe1"
AOC = "aoc"
HD = "hd"

TABLES_DIR = Path(__file__).resolve().parent
# Tables not derived from any .dat: every dataset reads the one copy.
SHARED_TABLES = frozenset({"cliff_connectivity.json", "trigger_requirements.json", "trigger_summaries.json"})

# A game's strings files sit in this folder under its root, Game.strings_files by name.
STRINGS_DIR_TEMPLATE = "resources/{lang}/strings/key-value"
# GH #58: a data mod's own strings, in this order over the game's (one mod ships both).
MOD_STRINGS_FILES = ("key-value-strings-utf8.txt", "key-value-modded-strings-utf8.txt")

# The layers a stack change names to the caches (docs/GAME_DATA.md, "Cache layers").
TABLES = "tables"  # which generated tables are in effect
ROOTS = "roots"  # which install roots files resolve under
DATA_MOD_SWITCH = frozenset({TABLES})
GAME_SWITCH = frozenset({TABLES, ROOTS})


def __getattr__(name: str):
    # The old constants, read from the registry on each access so a game registered later shows.
    if name == "DATASETS":
        return games.ids()
    if name == "DISPLAY_NAMES":
        return {game.id: game.display_name for game in games.GAMES}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class DataModTables:
    """An active data mod's derived tables (GH #58). `key` is its cache entry's
    name, unique per mod .dat and derivation inputs; `root` the mod folder, for
    its strings; `title` what the window title shows; `mod_only_ids` the unit
    consts its .dat defines and the install's does not; `warnings` what the
    lenient derive simplified (GH #262), as dat_derive.DeriveWarning records; `side_key` a hash of its side files
    (GH #263), compared so that editing one is a new overlay for cache()."""

    key: str
    tables_dir: Path
    root: Path
    title: str
    mod_only_ids: frozenset[int] = frozenset()
    # Outside the hash game_dataset.cache takes on every call; `key` already identifies the derive.
    warnings: tuple[DeriveWarning, ...] = field(default=(), compare=False)
    side_key: str = ""


@dataclass(frozen=True)
class ContentStack:
    """What content resolves through: a game and the data mod set over it
    (docs/GAME_DATA.md, "The content stack"). Art mods stay mod_graphics state.
    Immutable: a change builds a new one and swaps it in with one assignment."""

    game: games.Game
    # What set_data_mod() named, kept across a game switch; in effect only where game.data_mods.
    wanted_mod: DataModTables | None = None
    # Derived in __post_init__, so cache() reads tables_key without hashing anything new per call.
    data_mod: DataModTables | None = field(init=False, repr=False, compare=False)
    tables_key: object = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        mod = self.wanted_mod if self.game.data_mods else None
        object.__setattr__(self, "data_mod", mod)
        object.__setattr__(self, "tables_key", self.game.id if mod is None else (self.game.id, mod))

    def roots(self, install: Path) -> tuple[Path, ...]:
        """The install roots files resolve along: the game's own, then each fallback's."""
        return tuple(of.root(install) for of in games.chain(self.game))

    def strings_paths(self, install: Path, lang: str) -> list[Path]:
        """Every strings file for lang, existing or not, in merge order: the
        bottom fallback's first, the game's own, then the data mod's. A later
        file wins on a shared key."""
        own = [folder / name for of in reversed(games.chain(self.game)) for folder, name in _strings_files(of, install, lang)]
        return own + self.mod_strings_paths(lang)

    def mod_strings_paths(self, lang: str) -> list[Path]:
        """The data mod's strings files for lang, existing or not; [] with none in effect."""
        if self.data_mod is None:
            return []
        from descape import content_roots

        folder = content_roots.child_dir(self.data_mod.root, *STRINGS_DIR_TEMPLATE.format(lang=lang).split("/"))
        return [] if folder is None else [folder / name for name in MOD_STRINGS_FILES]


_stack = ContentStack(games.get(AOE2))
_generation = 0
_switch_hooks: list[Callable[[], None]] = []


def stack() -> ContentStack:
    """The active content stack. Read it once per lookup: a switch replaces it whole."""
    return _stack


def active() -> str:
    return _stack.game.id


def game() -> games.Game:
    """The active game's descriptor. A file's own game is games.for_scenario()."""
    return _stack.game


def data_mod() -> DataModTables | None:
    """The data mod whose tables are in effect: the one set_data_mod() named, while a game that takes one is active."""
    return _stack.data_mod


def cache_key() -> object:
    """What cache() keys on: the game id, or the id and the whole data mod in effect."""
    return _stack.tables_key


def _swap(new: ContentStack) -> bool:
    """Installs `new` in one assignment; runs the switch and returns True when
    cache_key() changed. A raising hook puts the old stack back and runs the
    switch again for it, every hook even if one raises, then re-raises."""
    global _stack
    old, _stack = _stack, new
    if new.tables_key == old.tables_key:
        return False
    changed = DATA_MOD_SWITCH if new.game.id == old.game.id else GAME_SWITCH
    try:
        _switched(changed)
    except BaseException as exc:
        _stack = old
        for failed in _switched(changed, keep_going=True):
            exc.add_note(f"restoring {old.game.id} also failed: {failed!r}")
        raise
    return True


def generation() -> int:
    """Moves on every change of cache_key(), for caches keyed on the tables in effect (render's sprite memo)."""
    return _generation


def _switched(changed: frozenset[str], keep_going: bool = False) -> list[Exception]:
    """Clears the caches and runs the hooks; with keep_going, runs every hook and returns what raised."""
    global _generation
    _generation += 1
    from descape import asset_source

    asset_source.clear_install_caches(changed=changed)
    failures: list[Exception] = []
    for hook in tuple(_switch_hooks):
        try:
            hook()
        except Exception as exc:
            if not keep_going:
                raise
            failures.append(exc)
    return failures


def only_changed(changed: frozenset[str] | None, layers: frozenset[str]) -> bool:
    """Whether a clear that names `changed` stays inside `layers`, so a cache
    that reads none of them keeps. None, an install or profile change, is
    everything; a layer the cache does not list leaves it cleared."""
    return changed is not None and changed <= layers


def set_active(dataset: str) -> bool:
    """Makes `dataset` the active one; True when it changed. A change drops
    every install-derived cache (names, art, icons) and runs the on_switch()
    hooks, which refill the tables other modules imported at load time."""
    of = games.get(dataset)  # raises ValueError for an unknown one
    if of.id == _stack.game.id:
        return False
    return _swap(ContentStack(of, _stack.wanted_mod))


@contextmanager
def activated(dataset: str) -> Iterator[None]:
    """`dataset` active for the block, the previous one again after it,
    even on a raise. No switch at all when it is already active; the data
    mod stays set throughout, and one set inside the block survives it. A
    switch drops what set_active() drops, so keep the block free of anything
    that paints with the other game's tables."""
    previous = _stack.game.id
    if dataset == previous:
        yield
        return
    set_active(dataset)
    try:
        yield
    finally:
        set_active(previous)


def set_data_mod(mod: DataModTables | None) -> bool:
    """Makes `mod` the data mod (None for the game's own tables); True when
    the tables in effect changed. Kept while a game without data mods (Return
    of Rome) is active, inert there. A change names only TABLES, so decoded
    art stays (TASK-478)."""
    return _swap(ContentStack(_stack.game, mod))


def on_switch(hook: Callable[[], None]) -> Callable[[], None]:
    """Registers `hook` to run after every dataset change; returns it, so it works as a decorator."""
    _switch_hooks.append(hook)
    return hook


def from_variant(variant) -> str:
    """The dataset for a file header's variant (ScenarioVariant or its int):
    ROR for Return of Rome, AOE2 for everything else, None included."""
    return games.for_variant(variant).id


def configured(game: games.Game) -> bool:
    """Whether `game`'s own install is set and validates, so its own data can
    show its files. Always True for a game with no Game.stand_in. Cached until
    asset_source.clear_install_caches(), since a draw reads it per player."""
    return game.stand_in is None or _install_validates(game.install)


@lru_cache(maxsize=8)
def _install_validates(install: str) -> bool:
    # A game on the DE install has no stand_in; another install counts once it validates and its root build has not failed.
    if install == games.AOE2DE_INSTALL:
        return True
    from descape import legacy_content

    folder = install_folder(install)
    builder = legacy_content.recipe(install)
    return folder is not None and builder.validate_install(folder)[0] and builder.build_failed(folder) is None


def install_folder(install: str) -> Path | None:
    """The folder configured for a Game.install value (games.IMPLEMENTED_INSTALLS), or None."""
    from descape import asset_source, legacy_content

    if install == games.AOE2DE_INSTALL:
        return asset_source.get_de_install_path()
    return legacy_content.recipe(install).install_path()


def install_root(of: games.Game) -> Path | None:
    """The content root `of`'s files resolve under (asset_source.get_install_path()
    for the active game): its install, or for a Game.derived_root game the root
    built from it, None while that is not built. Never builds."""
    folder = install_folder(of.install)
    if not of.derived_root:
        return folder
    from descape import legacy_content

    return legacy_content.recipe(of.install).built_root(folder)


def missing_install_reason(of: games.Game) -> str:
    """Why `of`'s own install does not show anything: none set, or (a derived root) its build failed this session."""
    from descape import legacy_content

    folder = install_folder(of.install)
    if of.derived_root and folder is not None and legacy_content.recipe(of.install).build_failed(folder):
        return "could not be unpacked from its install (the status log has why)"
    return "has no install set (Settings > Advanced > Game data)"


def effective_game(file_game: games.Game | str) -> games.Game:
    """The game whose data shows a file of `file_game`: its own while
    configured(), else its Game.stand_in's, so a file of an unconfigured game
    draws, names and locks exactly as its stand-in's own file."""
    own = games.get(file_game) if isinstance(file_game, str) else file_game
    return own if configured(own) else games.get(own.stand_in)


def file_game(loaded) -> games.Game:
    """effective_game() of a loaded scenario's own game (games.for_scenario()):
    which game's data shows it under Auto, and the game its ids, lock and clipboard stamp belong to."""
    return effective_game(games.for_scenario(loaded))


def lock_reason(file_game: str, shown_game: str, legacy: bool = False) -> str | None:
    """Why a document of `file_game` shown with `shown_game`'s data may not be
    written, or None (docs/GAME_DATA.md, "View-only games and the lock"). A
    game that is not writable is view-only whatever data shows it, except a
    `legacy` (pre-DE) document, whose band's edit families
    (legacy_write.lock_reason()) decide instead; otherwise a file is editable
    only with its own game's data shown (GH #67)."""
    own, shown = games.get(file_game), games.get(shown_game)
    if not own.writable and not legacy:
        return f"Read-only: DEscape opens {own.display_name} files view-only."
    if shown.id != own.id and not configured(shown):
        # Under D4 a 1999 file is its stand-in's here, so naming the file's game would mislabel it.
        return (
            f"Read-only: {shown.display_name} game data {missing_install_reason(shown)}, "
            "so units draw as marks. Set Game data to Auto to edit this file."
        )
    if shown.id != own.id:
        article = "an" if own.display_name[0] in "AEIOU" else "a"
        return (
            f"Read-only: showing {shown.display_name} game data for {article} "
            f"{own.display_name} file. Set Settings > Advanced > Game data to Auto to edit it."
        )
    return None


def cross_game_refusal(copied: str, copied_legacy: bool, here: str, here_legacy: bool, what: str, verb: str) -> str:
    """Why ids taken from a `copied` game's file may not land in a `here` file, or "".
    `what` names the source ("Copied", "Recorded"), `verb` the act ("pasted", "run").
    A pre-DE file's ids differ from AoE2:DE's whatever game stands in for it, so
    legacy is compared first, both ways; the games are compared, never branched on."""
    if copied_legacy and not here_legacy:
        return (
            f"{what} from an older-format (.scn/.scx/.scx2/.aoescn) file, whose terrain and object ids differ "
            f"from AoE2:DE's, so it can't be {verb} into this document."
        )
    if here_legacy and not copied_legacy:
        return f"{what} on an AoE2:DE file, whose ids differ from this older-format document's, so it can't be {verb} here."
    if copied == here:
        return ""
    return (
        f"{what} with {games.get(copied).display_name} game data; this document is a "
        f"{games.get(here).display_name} file, where the same ids are other objects."
    )


def table_path(default: Path | str, dataset: str | None = None) -> Path:
    """The active dataset's copy of a generated table, or `dataset`'s. `default`
    is the AoE2 path (or just the file name); under another game the same name
    in its own tables folder (descape/ror/), under a data mod in its tables
    folder (dataset None only), except SHARED_TABLES, which stay where
    `default` points."""
    path = Path(default)
    if len(path.parts) == 1:
        path = TABLES_DIR / path
    if path.name in SHARED_TABLES:
        return path
    if dataset is None:
        current = _stack  # one read, so the game and the mod come from the same stack
        of, mod = current.game, current.data_mod
    else:
        of, mod = games.get(dataset), None
    # The top provider gives the whole set: the data mod's folder, else the game's own.
    if mod is not None:
        return mod.tables_dir / path.name
    return path if of.id == games.DEFAULT_ID else of.tables_dir / path.name


def resource_path_in(install: Path | None, subpath: str | Path) -> Path | None:
    """An install file or folder for the active dataset: the first copy that
    exists along its root chain (under RoR the RoR root's, then the
    install's), else the last root's own path (which may not exist either;
    the caller checks). None without an install."""
    if install is None:
        return None
    *own, last = _stack.roots(install)
    for root in own:
        candidate = root / subpath
        if candidate.exists():
            return candidate
    return last / subpath


def resource_path(subpath: str | Path) -> Path | None:
    """resource_path_in() under the configured install."""
    from descape import asset_source

    return resource_path_in(asset_source.get_install_path(), subpath)


def resource_dirs(subpath: str | Path) -> list[Path]:
    """Every folder a lookup by loose name should search, in priority order
    along the active dataset's root chain: the RoR root's copy first under
    RoR, then the install's. Only existing folders."""
    from descape import asset_source

    install = asset_source.get_install_path()
    if install is None:
        return []
    return [root / subpath for root in _stack.roots(install) if (root / subpath).is_dir()]


def has_own_strings(lang: str, game: games.Game | None = None) -> bool:
    """Whether the configured install ships `game`'s own strings files for
    lang (default the active game's), under its own root. A game without them
    reads only its fallback's strings (TASK-507). Cached until
    asset_source.clear_install_caches()."""
    from descape import asset_source

    install = asset_source.get_install_path()
    return install is not None and _ships_strings(install, game or _stack.game, lang)


@lru_cache(maxsize=8)
def _ships_strings(install: Path, game: games.Game, lang: str) -> bool:
    return any((folder / name).is_file() for folder, name in _strings_files(game, install, lang))


def _strings_files(of: games.Game, install: Path, lang: str) -> list[tuple[Path, str]]:
    """(folder, name) of each of `of`'s strings files for lang under `install`,
    existing or not. Game.strings_any_language takes the first language folder
    the root has when lang's lacks the file (the 1999 game's names are one language)."""
    folder = of.root(install) / STRINGS_DIR_TEMPLATE.format(lang=lang)
    found = []
    for name in of.strings_files:
        if of.strings_any_language and not (folder / name).is_file():
            other = sorted(of.root(install).glob(f"resources/*/strings/key-value/{name}"))
            found.append((other[0].parent if other else folder, name))
        else:
            found.append((folder, name))
    return found


def clear_caches() -> None:
    """Drops what the resolver remembers of the install; asset_source.clear_install_caches() calls it."""
    _ships_strings.cache_clear()
    _install_validates.cache_clear()


# Every cache()'s per-key dict, so forget() can reach them.
_caches: list[dict[object, Callable]] = []


def forget(dataset: str) -> None:
    """Drops every cache() entry kept for `dataset`, with or without a data mod.
    For games.unregister(): the next game registered under that id must not read this one's tables."""
    for per_dataset in _caches:
        for key in [key for key in per_dataset if key == dataset or (isinstance(key, tuple) and key[0] == dataset)]:
            del per_dataset[key]


def cache(maxsize: int | None = 128):
    """functools.lru_cache, one cache per cache_key(): the switch itself neither
    clears nor re-parses it, though a switch's clear_install_caches()
    drops the install-derived ones (a data-mod switch only the table-keyed ones). cache_clear() drops every dataset's."""

    def decorate(fn):
        per_dataset: dict[object, Callable] = {}
        _caches.append(per_dataset)

        def _cached() -> Callable:
            key = _stack.tables_key
            cached = per_dataset.get(key)
            if cached is None:
                cached = per_dataset[key] = lru_cache(maxsize=maxsize)(fn)
            return cached

        def wrapper(*args, **kwargs):
            return _cached()(*args, **kwargs)

        def cache_clear() -> None:
            for cached in per_dataset.values():
                cached.cache_clear()

        def cache_info():
            """The active dataset's cache's lru_cache info."""
            return _cached().cache_info()

        wrapper.cache_clear = cache_clear
        wrapper.cache_info = cache_info
        return update_wrapper(wrapper, fn)

    return decorate
