"""
Loads the Map and Units sections of an .aoe2scenario file via AoE2ScenarioParser,
without going anywhere near the Triggers section.

Why this exists: AoE2ScenarioParser's own AoE2DEScenario.from_file() refuses to load
scenario files where the internal scenario version is 1.54 and the trigger-data
sub-version is 3.9 (an old, structurally different trigger format the library can't
parse) -- it raises UnsupportedVersionError before returning anything at all, even
though Map and Units parse cleanly before it ever reaches Triggers. Four of the six
files in the Joan of Arc coop mod hit exactly this case.

The fix: replicate AoE2DEScenario.from_file()'s own steps, using the library's real
version-keyed structure definitions to walk sections in order, but stop right after
the Units section instead of continuing into Triggers. Everything from that exact byte
offset onward (Triggers and anything after) is kept as one opaque bytes blob -- never
parsed, never touched, and (for a future write path) spliced back verbatim.

This reaches into several of AoE2ScenarioParser's private methods, which is acceptable
only because the install is an editable clone pinned to a known commit -- see README.md.
Pinned commit: 29b8a25e8a345f1b1add3318b4c41cbfe35faf97 (tag v0.9.3).

Also captures what v2's write path (descape/scenario_write.py) needs: the raw header
bytes, the full original decompressed body, and the byte offset of the terrain struct
array within that body. Writing goes through a
direct byte patch of that array rather than AoE2ScenarioParser's own commit()/
write_to_file() -- the short version is that re-serializing through the library isn't
byte-stable (confirmed against this project's own example files), while patching the
terrain block in place and recompressing is.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import io
import itertools
import json
import operator
import os
import struct
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import AoE2ScenarioParser.datasets.conditions as condition_dataset
import AoE2ScenarioParser.datasets.effects as effect_dataset
from AoE2ScenarioParser import settings
from AoE2ScenarioParser.exceptions.asp_exceptions import EndOfFileError
from AoE2ScenarioParser.helper import bytes_parser
from AoE2ScenarioParser.helper.incremental_generator import IncrementalGenerator
from AoE2ScenarioParser.objects.aoe2_object_manager import AoE2ObjectManager
from AoE2ScenarioParser.objects.data_objects.condition import Condition
from AoE2ScenarioParser.objects.data_objects.terrain_tile import TerrainTile
from AoE2ScenarioParser.objects.data_objects.unit import Unit
from AoE2ScenarioParser.objects.data_objects.units.player_units import PlayerUnits
from AoE2ScenarioParser.objects.managers.map_manager import MapManager
from AoE2ScenarioParser.objects.managers.trigger_manager import TriggerManager
from AoE2ScenarioParser.objects.managers.unit_manager import UnitManager
from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario
from AoE2ScenarioParser.scenarios.aoe2_scenario import (
    _decompress_bytes,
    _get_file_version,
    _get_scenario_variant,
    _initialise_version_dependencies,
)
from AoE2ScenarioParser.sections.aoe2_file_section import AoE2FileSection
from AoE2ScenarioParser.sections.dependencies.dependency import handle_retriever_dependency

# Imported for its import-time side effect as much as for its API: library_compat
# snapshots the library's poisoned classes before any scenario has been loaded, and
# this module is the only one that loads scenarios, so importing it here is what
# guarantees the snapshot is clean. Never make this import lazy -- see that
# module's docstring.
from descape import (
    effect_quantity,
    gc_hold,
    legacy_triggers,
    library_compat,
    scenario_format,
    trigger_parse_progress,
    unlinked_fields,
)
from descape.content_roots import PROFILE_FOLDER_NAME
from descape.terrain_palette import resolve_player_colors

if TYPE_CHECKING:
    from descape.scenario_compat import CompatPlan

# AoE2ScenarioParser prints its own "Parsing FileHeader... Gathering FileHeader
# data... FileHeader" progress lines to the console by default, using carriage
# returns to overwrite each line without clearing it first -- readable in some
# terminals, garbled leftover-text soup in others (the "done" line is shorter
# than the "in progress" line it overwrites, so remnants of the longer one
# show through). This is a debugging aid for library development, not
# something a GUI app's end users should see. Set once, here, since every
# entry point (map_editor.py, tools/*.py) imports this module.
settings.PRINT_STATUS_UPDATES = False

# The library also warns (plus prints blank-line padding around the warning,
# unconditionally alongside it -- see AoE2ScenarioParser's scenario_store/
# store.py) whenever two simultaneously-registered scenarios have different
# versions. That's a real footgun in general -- it's about cross-referencing
# data *between* two open scenarios using the library's higher-level helpers,
# which can misbehave across versions -- but nothing in this codebase does
# that. Every LoadedScenario's managers are used independently, and this tool
# routinely loads scenarios of different versions in the same process on
# purpose (e.g. the tests/ pytest suite's corpus tier, or just opening a
# different file in the viewer), so the warning is a false positive here
# every time it fires.
settings.SHOW_SCENARIO_VERSION_WARNINGS = False

# Never write into a subscribed-mods (mods/subscribed/) folder: the game's mod manager re-syncs it, so
# an edit there is silently lost. scenario_write.write_scenario() checks this. The
# game profile itself (under compatdata/ on Linux) is writable; Save backs up there.
WORKSHOP_SUBSCRIBED_PARTS = ("mods", "subscribed")


def _has_consecutive_parts(path: Path | str, pair: tuple[str, str]) -> bool:
    parts = [p.lower() for p in Path(path).parts]  # lowercased for Windows
    first, second = pair[0].lower(), pair[1].lower()
    return any(a == first and b == second for a, b in itertools.pairwise(parts))


def names_workshop_subscribed(path: Path | str) -> bool:
    """is_workshop_subscribed() on `path` as written only, without resolving."""
    return _has_consecutive_parts(path, WORKSHOP_SUBSCRIBED_PARTS)


def resolve_detecting_loops(path: Path | str) -> Path:
    """Path(path).resolve(), but raising on a symlink loop on every Python.
    A missing tail still returns the resolved path, as resolve() does."""
    resolved = Path(path).resolve()
    # 3.13+ resolve() no longer raises on a loop, and applies a ".." after one as text, so stat both.
    for p in (path, resolved):
        try:
            os.stat(p)
        except OSError as e:
            if e.errno == errno.ELOOP or getattr(e, "winerror", None) == 1921:  # ERROR_CANT_RESOLVE_FILENAME
                raise
    return resolved


def is_workshop_subscribed(path: Path | str, resolved: Path | None = None) -> bool:
    """True if `path`, as written or resolved through symlinks, has the
    consecutive parts mods/subscribed: a link into one carries them only once
    resolved. `resolved` reuses a caller's own resolve(); resolve errors,
    a symlink loop included, propagate."""
    if names_workshop_subscribed(path):
        return True
    if resolved is None:
        resolved = resolve_detecting_loops(path)
    return names_workshop_subscribed(resolved)


def is_in_game_profile(path: Path | str) -> bool:
    """True if `path`, raw or resolved, is under a Proton compatdata/ prefix or
    a Games/Age of Empires 2 DE profile folder (Windows). An unresolvable path
    counts as inside, so Save errs toward writing backups."""
    def check(p: Path | str) -> bool:
        return "compatdata" in (q.lower() for q in Path(p).parts) or _has_consecutive_parts(
            p, ("Games", PROFILE_FOLDER_NAME)
        )

    if check(path):
        return True
    try:
        return check(resolve_detecting_loops(path))
    except (OSError, RuntimeError):  # a symlink loop raises on every Python version
        return True

# The donor blank map descape/scenario_new.py splices to build every File > New
# Map size -- reused rather than built from AoE2ScenarioParser's own from_default(),
# so New goes through this same byte-patch load path instead of the library's own
# (unverified, non-byte-stable -- see this module's docstring) serializer. Never a
# write destination: scenario_write.write_scenario() refuses any path inside
# TEMPLATE_DIR. Generated by tools/gen_blank_template.py; tests/test_blank_template.py
# fails until it is refreshed for the newest scenario version DEscape supports.
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
BLANK_TEMPLATE_TILES = 120
BLANK_TEMPLATE_PATH = TEMPLATE_DIR / f"blank_{BLANK_TEMPLATE_TILES}x{BLANK_TEMPLATE_TILES}.aoe2scenario"
# The Return of Rome donor (GH #243): a blank 120x120 map saved by the 1.59 RoR
# editor (header variant 2), with its Grass Green scatter removed by
# tools/strip_units.py, with the FileHeader creator_name then set to "DEscape"
# (tests/test_scenario_new.py checks it). Not generated: to refresh it for a new
# scenario version, save a blank 120x120 map in the RoR editor and repeat both
# steps; tests/test_blank_template.py fails until then.
BLANK_ROR_TEMPLATE_PATH = TEMPLATE_DIR / f"blank_ror_{BLANK_TEMPLATE_TILES}x{BLANK_TEMPLATE_TILES}.aoe2scenario"

# Sizes with a shipped AoE2 template on disk in TEMPLATE_DIR -- just the one donor now
# (the Return of Rome donor above is the same size).
# The 240x240 and 480x480 exports that used to live here moved to
# tests/fixtures/real_blank_*.aoe2scenario: descape/scenario_new.py's splice
# reproduces them byte-for-byte from the 1.58 export this donor is generated
# from, tests/fixtures/blank_120x120_v158.aoe2scenario (see its module docstring and
# tests/test_scenario_new.py), so keeping them as live templates would mean two
# code paths producing near-but-not-quite identical files for the same File > New
# size. They're kept as byte oracles instead -- real game exports, never
# regenerable, see tests/README.md. The menu's full size list is
# scenario_new.STANDARD_MAP_SIZES, a different concept from this constant.
BLANK_TEMPLATE_SIZES = (120,)


def blank_template_path(tiles: int) -> Path:
    return TEMPLATE_DIR / f"blank_{tiles}x{tiles}.aoe2scenario"


def _repo_structure_path(scenario_version: str) -> Path | None:
    """This repo's structure.json for `scenario_version` (under
    library_compat.REPO_VERSIONS_DIR), or None if the library ships one
    itself (it wins) or neither does."""
    name = Path(f"v{scenario_version}") / "structure.json"
    if (library_compat.VERSIONS_DIR / name).is_file():
        return None
    path = library_compat.REPO_VERSIONS_DIR / name
    return path if path.is_file() else None


def structure_is_available(scenario_version: str) -> bool:
    """True if load_map_and_units() has a structure for `scenario_version`:
    the library's own, or else a repo one. Says nothing about triggers;
    library_compat.vocabulary_is_available() is that probe."""
    name = Path(f"v{scenario_version}") / "structure.json"
    return (library_compat.VERSIONS_DIR / name).is_file() or (library_compat.REPO_VERSIONS_DIR / name).is_file()


def repo_version_has_triggers(scenario_version: str) -> bool:
    """True for a version read from a repo structure that also ships a
    trigger vocabulary (none today; v1.59 was one before the library shipped
    it), so parse_triggers() may try it. False for a
    vocabulary-less repo version (v1.21) and for every library version. Key
    trigger behaviour off this, never off structure_source alone."""
    return _repo_structure_path(scenario_version) is not None and library_compat.vocabulary_is_available(
        scenario_version
    )


def _repo_versions() -> list[str]:
    """Every version with a repo structure.json, in version order."""
    found = [p.name[1:] for p in library_compat.REPO_VERSIONS_DIR.glob("v*") if (p / "structure.json").is_file()]
    return sorted(found, key=lambda v: _version_key(v) or ())


def newest_structure_version() -> str:
    """The highest version with a structure.json, library or repo: the base
    a newer file is read as in compatibility mode (descape/scenario_compat.py)."""
    found = {
        p.name[1:]
        for base in (library_compat.VERSIONS_DIR, library_compat.REPO_VERSIONS_DIR)
        for p in base.glob("v*")
        if (p / "structure.json").is_file() and _version_key(p.name[1:])
    }
    return max(found, key=lambda v: _version_key(v) or ())


def _initialise_repo_vocabulary(scenario_version: str) -> None:
    """The library's _initialise_version_dependencies() loop, fed a repo
    vocabulary (minus the attributes the installed Condition/Effect can't
    hold) rather than a library file. Same module dicts, no monkeypatching."""
    raw = library_compat.vocabulary_json(scenario_version)
    for module, kind, names in (
        (condition_dataset, "conditions", condition_dataset.condition_names),
        (effect_dataset, "effects", effect_dataset.effect_names),
    ):
        for key, definition in raw[kind].items():
            type_id = int(key)
            if type_id == -1:
                module.attribute_presentation[type_id] = definition["attribute_presentation"]
                continue
            names[type_id] = definition["name"]
            module.default_attributes[type_id] = definition["default_attributes"]
            module.attributes[type_id] = definition["attributes"]
            module.attribute_presentation[type_id] = definition.get("attribute_presentation", {})


def _version_key(scenario_version: str) -> tuple[int, ...] | None:
    """`"1.21"` -> `(1, 21)`, for ordering. None if it isn't dotted numbers
    (viewer_file.py's File > New sentinel, or anything else unexpected)."""
    try:
        return tuple(int(part) for part in scenario_version.split("."))
    except ValueError:
        return None


def unsupported_version_sentence(scenario_version: str) -> str:
    """One sentence naming why AoE2ScenarioParser has no definitions for
    `scenario_version`. Shared by the load-failure modal and the trigger
    panel's repo-structure text so the two never disagree about the cause.

    The "older than" phrasing is measured against what the installed library
    actually ships, not assumed: everything unsupported today is older, but a
    scenario version newer than the pinned library would land here too."""
    key = _version_key(scenario_version)
    shipped = [k for k in (_version_key(p.name[1:]) for p in library_compat.VERSIONS_DIR.glob("v*")) if k]
    if key and shipped and key < min(shipped):
        return f"Scenario version {scenario_version} is older than any version AoE2ScenarioParser supports."
    return f"Scenario version {scenario_version} is not a version AoE2ScenarioParser supports."


def unsupported_structure_message(scenario_version: str) -> str:
    """The "Failed to load" modal's body, in place of the library's raw
    `UnknownScenarioStructureError: ... :(` text."""
    repo = _repo_versions()
    noun = "version" if len(repo) == 1 else "versions"
    supplied = f" DEscape supplies its own definition for {noun} {', '.join(repo)}, but not for this one." if repo else ""
    return (
        "DEscape can't open this file.\n\n"
        f"{unsupported_version_sentence(scenario_version)}{supplied} None of the file "
        "can be read, so there is nothing to show."
    )


class UnsupportedStructureVersion(Exception):
    """A scenario version neither the library nor this repo ships a structure
    definition for (the DE:1.32/1.35 engine test content), raised before any
    section is parsed. `str()` is the user-facing explanation, so a caller with
    no UI of its own can report it as-is."""

    def __init__(self, scenario_version: str, message: str | None = None) -> None:
        self.scenario_version = scenario_version
        super().__init__(message or unsupported_structure_message(scenario_version))

    @classmethod
    def for_format(cls, fmt: scenario_format.ScenarioFormat) -> UnsupportedStructureVersion:
        """A header-2 band with no legacy structure: never the HD 1.21 one."""
        label = f"{fmt.file_version} (data {fmt.data_version})" if fmt.data_version else fmt.file_version
        return cls(label, scenario_format.legacy_unsupported_message(fmt))


# The blank template's TerrainStruct stride, for descape/scenario_new.py's
# splice only: u8 terrain_id, u8 elevation, 3 bytes unused, s16 layer. Not
# universal -- v1.21's TerrainStruct is 3 bytes with no layer, so a loaded
# file's stride is LoadedScenario.terrain_struct_size, read off its own parse.
TERRAIN_STRUCT_SIZE = 7
_LAYER_STRUCT = struct.Struct("<h")  # offset 5 within a 7-byte TerrainStruct
_LAYER_OFFSET = 5


# eq=False (Batch D's D1b): identity equality/hash, so this can key a
# WeakKeyDictionary memo in render.py -- default eq=True sets __hash__ to
# None, and no code anywhere compares two LoadedScenario instances by value.
@dataclass(eq=False)
class LoadedScenario:
    path: Path  # display + Save-As-default only -- write_scenario() takes an explicit
    # destination and never reads this. descape/viewer_file.py may replace it with a
    # display-only sentinel that does not exist on disk (a File > New document).
    scenario_version: str
    structure_source: str  # "library", "repo" for a version only
    # library_compat.REPO_VERSIONS_DIR defines (v1.21), or "legacy" for a
    # pre-DE file (library_compat.LEGACY_VERSIONS_DIR, read-only). Whether
    # parse_triggers() attempts one is repo_version_has_triggers(), not this.
    map_manager: MapManager
    unit_manager: UnitManager
    trigger_tail: bytes  # Triggers section onward, byte-exact, never parsed

    # -- v2 write-path state, all needed by descape/scenario_write.py --
    header_bytes: bytes  # FileHeader, verbatim, uncompressed, written back as-is
    decompressed_body: bytes  # the *original* full decompressed body (Map..tail)
    original_compressed_body: bytes  # the exact compressed bytes the file shipped
    # with (or was constructed with, for load_map_and_units_from_bytes), reused
    # verbatim by scenario_write.py when nothing changed -- recompressing the
    # same decompressed bytes does not reliably reproduce them byte-for-byte.
    terrain_block_offset: int  # byte offset of the terrain struct array, within
    # decompressed_body, at load time. Patching terrain_struct_size * i bytes
    # starting here for each tile index i is the entire write path -- see
    # scenario_write.py. -1 if terrain_write_supported is False (see below).
    terrain_write_supported: bool  # False disables Terrain mode's terrain/elevation
    # tools for this file without refusing to open it read-only -- see the
    # verification in load_map_and_units() for what can make this False.
    terrain_struct_size: int  # bytes per TerrainStruct in this file, read off the
    # parse (7 on DE, 3 on v1.21): the parsed terrain_data's length, or on the
    # fast path its TerrainStruct model's size. 0 if the division did not
    # come out exact, which also makes terrain_write_supported False.
    terrain_has_layer: bool  # whether this file's TerrainStruct carries `layer`.
    # False means tile.layer is TerrainTile's -1 default, never from the file,
    # so neither the verify nor the write path may touch a layer field.

    # -- units byte-offset state, used by tools/strip_units.py (which never
    # touches unit_manager) and by descape/unit_model.py's UnitEditModel
    # (phase 3.5a's write path, which reads units through unit_manager *and*
    # needs these raw offsets to slice each unit's original byte blob and to
    # splice the section back in place -- see that module's own docstring).
    units_block_offset: int  # byte offset of the Units section's players_units
    # array (one PlayerUnitsStruct per unit section, unit_count u32 followed by
    # that many UnitStructs) within decompressed_body. -1 if units_write_supported
    # is False.
    units_section_end: int  # byte offset where the Units section ends, i.e.
    # where trigger_tail begins. Not where players_units ends: v1.21 declares
    # number_of_players and player_data_3 after it (see players_units_end).
    players_units_end: int  # byte offset one past the players_units array.
    # Equal to units_section_end on every DE version; the bytes between the two
    # are carried through verbatim on a units splice. -1 if
    # units_write_supported is False.
    number_of_unit_sections: int  # length of players_units (9: GAIA + 8 players)
    units_write_supported: bool  # False if the raw per-section unit_count u32s
    # don't match the parsed counts -- see _verify_units_block().
    # -- trigger read state (phase 4a). Everything here is additive; nothing in
    # the Map/Units path reads it, and trigger_tail still splices verbatim on
    # save exactly as before.
    options_section_end: int  # byte offset where the Options section ends, within
    # decompressed_body. Options.number_of_triggers is that section's last
    # retriever in every DE structure version, library and repo (v1.21 has none -- see
    # has_trigger_counters), so the counter phase 4b patches is the 4 bytes
    # ending here. Recorded now because the walk that knows it happens at load
    # time and nowhere else.
    has_trigger_counters: bool  # whether this file has Options.number_of_triggers
    # and FileHeader.trigger_count at all, read off the parsed sections. False
    # on v1.21, where those 4-byte tails are ordinary content (per-player
    # starting age, unknown_numbers) that no trigger-count patch may touch.
    trigger_version: float  # the Triggers section's own f64 version, distinct
    # from scenario_version. -1.0 if trigger_tail is too short to hold one.
    triggers_section_end: int  # byte offset where the Triggers section ends,
    # within decompressed_body. -1 until parse_triggers() has run, since finding
    # it means parsing Triggers.
    trigger_read_supported: bool | None  # None = not attempted yet (the parse is
    # lazy). False means the Triggers section refused to parse, which for the
    # 1.54/trigger-3.9 set is expected and is not a reason to fail the open,
    # or that it is never attempted (a repo version with no vocabulary).
    trigger_write_supported: bool  # False until a full section walk has proven
    # exact byte alignment -- see _trigger_alignment_ok(). Phase 4b's write gate;
    # nothing writes triggers yet.
    _trigger_manager: TriggerManager | None  # parse_triggers()'s memo

    # -- Map Options read state. Both are trusted backward-walk anchors for
    # descape/options_model.py: GlobalVictory and Diplomacy are fully parsed
    # by the walk below like Options already was, but the byte offset where
    # each *ends* is only ever knowable from data_igen.progress at the
    # moment the walk passes through it -- nowhere else recovers it after
    # the fact. Unlike options_section_end, no existing subsystem already
    # needed these; they exist solely for descape/options_model.py.
    global_victory_section_end: int  # byte offset where the GlobalVictory
    # section ends, within decompressed_body.
    diplomacy_section_end: int  # byte offset where the Diplomacy section
    # ends, within decompressed_body.
    player_data_two_section_end: int  # byte offset where the PlayerDataTwo
    # section ends, within decompressed_body -- descape/player_fields.py's
    # anchor for a backward walk across resources/separator/ai_type/ai_files,
    # the same technique as the two above. Not derived from
    # global_victory_section_end minus a retriever sum: that sum's safety
    # depends on GlobalVictory containing no str16, which is true today and
    # is not something to depend on.

    # -- Messages read/write state (scenario prose). Unlike the anchors
    # above, both ends of the section are captured -- Messages is not
    # walked backward from a trusted anchor like options_model.py's fields;
    # a plain forward walk from messages_section_start already lands exactly
    # on messages_section_end on every corpus file, so that walk is also
    # this section's own verification gate. See descape/messages_model.py.
    messages_section_start: int  # data_igen.progress right after DataHeader.
    messages_section_end: int  # data_igen.progress right after Messages.
    header_instructions_span: tuple[int, int]  # (start, end) of
    # FileHeader.scenario_instructions' *payload* within header_bytes, from a
    # forward walk of every FileHeader retriever in true on-disk order
    # (structure.json's declaration order, not the alphabetical order
    # pprint()ing the dict suggests). (-1, -1) if that walk doesn't reconcile
    # to exactly len(header_bytes).
    header_player_count_span: tuple[int, int]  # (start, end) of
    # FileHeader.player_count within header_bytes, from the same walk, and
    # (-1, -1) on the same failure -- Number of Players' second buffer, see
    # descape/player_fields.py's player_count_targets().
    messages_write_supported: bool  # False disables Messages mode's write
    # path for this file without refusing to open it read-only -- set by
    # _verify_messages_block() below, the same fail-closed shape as
    # terrain_write_supported/units_write_supported.

    map_is_square: bool  # MapManager.set_elevation (and map_size, which it goes
    # through even for a single tile) raises ValueError whenever map_width !=
    # map_height -- confirmed directly against AoE2ScenarioParser's source, not
    # just observed. Both elevation tools must stay disabled when this is False;
    # terrain painting has no such constraint.

    player_colors: tuple[tuple[int, int, int], ...]  # 9 entries, indexed by
    # player_id (0 = GAIA), from resolve_player_colors() against this file's
    # own stored PlayerDataTwo color overrides -- every render call site's
    # replacement for PLAYER_COLORS[player_id % len(PLAYER_COLORS)].
    team_indices: tuple[int, ...]  # 9 entries, indexed by player_id (0 =
    # GAIA), the sibling tuple from the same resolve_player_colors() call --
    # unit_sprites.TEAM_COLORS/sprite tint index for each player's real
    # sprite, distinct from player_colors because TEAM_COLORS is GAIA-first.

    # AoE2ScenarioParser registers scenarios in a WeakValueDictionary keyed by uuid;
    # several manager/tile properties (e.g. TerrainTile.x/.y) look themselves back up
    # by that uuid lazily. Without a strong reference here, the scenario is garbage
    # collected the moment load_map_and_units() returns and those lookups start
    # raising "Unable to find scenario based on the given identifier".
    _scenario: AoE2DEScenario

    # Bumped by every UnitEditModel mutator (descape/unit_model.py's
    # _bump_unit_gen(), Batch D's D1a), a script run's rollback
    # (descape/scripting.py) and an id map's change of consts
    # (descape/id_map.py) -- never by anything else. A memo
    # keyed on this is only valid against mutations that went through
    # UnitEditModel: appending straight to unit_manager.units (as some test
    # fixtures do) does not bump it, and a memo built before such an append
    # is stale by design -- callers that mutate the list directly must bump
    # this themselves. The wall override state (descape/wall_override_state.py) is
    # spliced, not rebuilt, by later model edits, so an unbumped direct write stays
    # wrong there until something rebuilds it. Placed last, with a default, because every other
    # field above is positional with no default and dataclass field order
    # requires defaulted fields to come after all non-defaulted ones.
    unit_gen: int = 0

    # GH #67: the header's game variant (FileHeader.unknown_value_2: 1 AoE2,
    # 2 Return of Rome), read off the parsed header rather than the library's
    # byte-pattern guess; games.for_variant() maps it. None if unread.
    game_variant: int | None = None

    # Files section bounds within decompressed_body, captured by parse_triggers()'s
    # walk (the only time it is known); -1 until then, or if the structure has no Files.
    files_section_start: int = -1
    files_section_end: int = -1

    # Per player, each unit's (offset, length) within decompressed_body, as
    # walked at load (fast path) or from the parsed entries (library path).
    # descape/unit_model.py slices each unit's original blob from these. None
    # if units_write_supported is False.
    unit_spans: list[list[tuple[int, int]]] | None = None

    # GH #48: (art_civ, age, tech_civ) per player_id 0..8, from civ_art.player_art() at
    # load and refresh_player_render_context() after a Players edit. Read with
    # getattr(scenario, "player_art", None): the duck-typed fakes lack it, and
    # None draws today's Gaia-table art.
    player_art: tuple[tuple[int | None, int, int | None], ...] | None = None

    # TASK-429: the on-disk format; `.legacy` (a pre-DE header-2 file) saves only the edit families
    # legacy_write.ALLOWED gives its band (TASK-520), its 1.6 triggers read through legacy_triggers.
    source_format: scenario_format.ScenarioFormat = scenario_format.DE_FORMAT

    # TASK-057: set on a newer-version file opened in compatibility mode
    # (descape/scenario_compat.py). Everything above then describes a proxy
    # read under compat.base; nothing may write it.
    compat: CompatPlan | None = None

    # TASK-515.08: a file in another game's id space shown through an id map (descape/id_map.py).
    # stored_ids: per player, each unit's const as the file stores it, kept on the first mapping;
    # id_map: the table the live consts follow now, None while they are the stored ones.
    stored_ids: list[list[int]] | None = None
    id_map: Path | None = None

    @property
    def vocabulary_version(self) -> str:
        """The trigger vocabulary and clipboard key: scenario_version, or "legacy-<data version>" pre-DE."""
        if self.source_format.legacy:
            return library_compat.legacy_vocabulary_key(self.source_format.data_version)
        return self.scenario_version


def retriever_length(retriever: Any) -> int:
    """Parsed byte length of one already-loaded retriever.

    Struct retrievers report their own parse-time byte_length, which is the
    only length that can be trusted here: re-serializing a struct that holds
    a str32 can change its length. Fixed-width retrievers have no such
    problem, so their re-serialized length is exact. Shared by
    descape/trigger_model.py (walking Triggers) and descape/options_model.py
    (walking GlobalVictory/Diplomacy/Map/Options) -- both need "how many
    bytes did this retriever actually occupy in the file as parsed", never a
    hardcoded struct size.
    """
    if retriever.datatype.type == "struct":
        return sum(entry.byte_length for entry in (retriever.data or []))
    return len(retriever.get_data_as_bytes())


def _verify_terrain_block(
    decompressed: bytes, offset: int, terrain: list, stride: int, has_layer: bool
) -> bool:
    """True iff the `stride`-byte struct at `offset` for every tile matches
    that tile's already-parsed terrain_id/elevation (and layer, only if
    `has_layer`) -- the load-time trust check for terrain_block_offset.
    Catches a structure version changing TerrainStruct's layout immediately,
    instead of silently patching the wrong bytes on save."""
    if stride < 2 or (has_layer and stride < _LAYER_OFFSET + _LAYER_STRUCT.size):
        return False
    n = len(terrain)
    end = offset + stride * n
    if offset < 0 or end > len(decompressed):
        return False
    for i, tile in enumerate(terrain):
        o = offset + stride * i
        if decompressed[o] != tile.terrain_id or decompressed[o + 1] != tile.elevation:
            return False
        if has_layer and _LAYER_STRUCT.unpack_from(decompressed, o + _LAYER_OFFSET)[0] != tile.layer:
            return False
    return True


def _terrain_layout(map_section: Any, map_section_end: int, w: int, h: int) -> tuple[int, int, bool]:
    """(terrain_block_offset, terrain_struct_size, terrain_has_layer), all read
    off the parsed Map section, never a version table. terrain_data is Map's
    last retriever in every structure (v1.21 included), so the block ends at
    map_section_end. Stride is 0 if the parsed length is not an exact
    multiple of w*h: that means the parse is not what it claims."""
    terrain = map_section.retriever_map["terrain_data"]
    length = retriever_length(terrain)
    stride, remainder = divmod(length, w * h) if w * h > 0 else (0, 1)
    has_layer = "layer" in library_compat.terrain_struct_fields(map_section)
    return map_section_end - length, (stride if remainder == 0 else 0), has_layer


def _verify_units_block(
    decompressed: bytes, offset: int, players_units: list, trailer_length: int, units_section_end: int
) -> bool:
    """True iff the u32 unit_count at the start of each PlayerUnitsStruct in
    `players_units` (as walked from `offset`) matches that struct's already-parsed
    unit_count, and the forward walk of the whole Units section (the array,
    then the `trailer_length` bytes of retrievers declared after it) lands
    exactly on the independently captured `units_section_end` -- the
    load-time trust check for units_block_offset, mirroring
    _verify_terrain_block() and _verify_messages_block() above."""
    if offset < 0 or offset > len(decompressed) or units_section_end > len(decompressed):
        return False
    o = offset
    for section in players_units:
        if o + 4 > len(decompressed):
            return False
        (raw_count,) = struct.unpack_from("<I", decompressed, o)
        if raw_count != section.retriever_map["unit_count"].data:
            return False
        o += section.byte_length
    return o + trailer_length == units_section_end


def _units_layout(units_section: Any, units_section_start: int) -> tuple[int, int, int]:
    """(units_block_offset, players_units_end, trailer_length): a forward walk
    of the Units retrievers in declaration order from the section's start.
    Not a backward walk from units_section_end, because players_units is not
    Units' last retriever everywhere (v1.21 puts number_of_players and
    player_data_3 after it). trailer_length is the byte total of the
    retrievers after players_units, 0 on every DE version."""
    pos = units_section_start
    block_offset = players_units_end = -1
    trailer = 0
    for name, retriever in units_section.retriever_map.items():
        length = retriever_length(retriever)
        if name == "players_units":
            block_offset = pos
            players_units_end = pos + length
        elif block_offset >= 0:
            trailer += length
        pos += length
    return block_offset, players_units_end, trailer


# -- Terrain fast path: TerrainTiles straight off the raw terrain_data bytes,
# instead of one library section per tile. The unpack format is derived from
# the structure's own TerrainStruct model on every load, never typed by hand:
# a hand-typed "<BBxi" misread 8,386 tiles' s16 layer at offset 5.

# TerrainTile.__init__'s positional order; every other TerrainStruct field
# is padding here.
_TILE_FIELDS = ("terrain_id", "elevation", "layer")
_FIXED_WIDTH_CODES = {"u8": "B", "s8": "b", "u16": "H", "s16": "h", "u32": "I", "s32": "i", "f32": "f"}
# (byte offset, type) scenario_write patches each field at, which
# _verify_terrain_block() proves per tile on the library path.
_WRITE_LAYOUT = {"terrain_id": (0, "u8"), "elevation": (1, "u8"), "layer": (_LAYER_OFFSET, "s16")}


@dataclass(frozen=True)
class _TerrainFormat:
    unpack: struct.Struct  # one whole TerrainStruct, padding included
    fields: tuple[str, ...]  # the _TILE_FIELDS present, in unpack order
    layout: Mapping[str, tuple[int, str]]  # field -> (byte offset, type)


def _terrain_struct_format(retrievers: Mapping[str, Any] | None) -> _TerrainFormat | None:
    """The fixed-width unpack format of a TerrainStruct, from its
    structure.json retrievers. None (take the library walk) if any field
    has a dependency, a repeat, or a type that is not fixed-width, or if
    terrain_id/elevation is not a plain integer field."""
    if not retrievers:
        return None
    fmt = "<"
    fields = []
    layout = {}
    offset = 0
    for name, attr in retrievers.items():
        kind = attr.get("type")
        if attr.get("dependencies") or attr.get("repeat", 1) != 1 or not isinstance(kind, str):
            return None
        code = _FIXED_WIDTH_CODES.get(kind)
        if code is not None:
            size = struct.calcsize("<" + code)
        elif kind.isdigit() and int(kind) > 0 and name not in _TILE_FIELDS:
            size = int(kind)
        else:
            return None
        if name in _TILE_FIELDS:
            fmt += code
            fields.append(name)
            layout[name] = (offset, kind)
        else:
            fmt += f"{size}x"
        offset += size
    if "terrain_id" not in fields or "elevation" not in fields:
        return None
    return _TerrainFormat(struct.Struct(fmt), tuple(fields), layout)


def _fast_terrain_tiles(terrain_format: _TerrainFormat, raw: bytes, uuid: Any) -> list[TerrainTile]:
    """One TerrainTile per struct in `raw`, equal field for field to what
    MapManager.construct() builds from the library's per-tile sections.
    A structure without `layer` leaves TerrainTile's -1 default."""
    args = operator.itemgetter(*(terrain_format.fields.index(f) for f in _TILE_FIELDS if f in terrain_format.fields))
    return [
        TerrainTile(*args(values), _index=i, uuid=uuid)
        for i, values in enumerate(terrain_format.unpack.iter_unpack(raw))
    ]


@dataclass(frozen=True)
class _FastTerrain:
    tiles: list
    block_offset: int  # data_igen.progress before the terrain_data read
    repeat: int  # terrain_data's repeat, after its construct dependency
    terrain_format: _TerrainFormat


def _load_map_fast(scenario: AoE2DEScenario, data_igen: IncrementalGenerator) -> _FastTerrain | None:
    """The Map section's walk, as AoE2FileSection.set_data_from_generator()
    runs it, except that terrain_data's bytes are read raw and turned into
    tiles by _fast_terrain_tiles(); its retriever is left empty and the
    section's byte_length still counts them. None, with data_igen rewound
    to Map's start, if TerrainStruct is not fixed-width or the block would
    run past the body: the caller then takes the library walk instead."""
    structure = scenario.structure["Map"]
    model = structure.get("structs", {}).get("TerrainStruct", {}).get("retrievers")
    terrain_format = _terrain_struct_format(model)
    if terrain_format is None or "terrain_data" not in structure.get("retrievers", {}):
        return None
    start = data_igen.progress
    section = AoE2FileSection.from_structure("Map", structure, scenario.uuid)
    scenario._add_to_sections(section)
    total = 0
    raw = b""
    block_offset = repeat = -1
    for retriever in section.retriever_map.values():
        handle_retriever_dependency(retriever, "construct", section, scenario.uuid)
        if retriever.name == "terrain_data":
            repeat = retriever.datatype.repeat
            block_offset = data_igen.progress
            length = max(repeat, 0) * terrain_format.unpack.size
            if block_offset + length > len(data_igen.file_content):
                data_igen.progress = start
                return None
            raw = data_igen.get_bytes(length)
            retriever.set_data([], affect_dirty=False)
            total += length
        elif retriever.datatype.type == "struct":
            struct_model = section.struct_models[retriever.datatype.get_struct_name()]
            structs = [section._create_struct(struct_model, data_igen) for _ in range(retriever.datatype.repeat)]
            retriever.set_data(structs, affect_dirty=False)
            total += sum(entry.byte_length for entry in structs)
        else:
            retrieved = bytes_parser.retrieve_bytes(data_igen, retriever)
            section._fill_retriever_with_bytes(retriever, retrieved)
            total += sum(len(chunk) for chunk in retrieved)
    section.byte_length = total
    return _FastTerrain(_fast_terrain_tiles(terrain_format, raw, scenario.uuid), block_offset, repeat, terrain_format)


def _fast_terrain_layout(
    fast: _FastTerrain, map_section_end: int, w: int, h: int, next_section: str | None, units_verified: bool
) -> tuple[int, int, bool, bool]:
    """(terrain_block_offset, terrain_struct_size, terrain_has_layer,
    terrain_write_supported) for a fast-path load. Tiles read off the bytes
    can't disagree with those bytes, so _verify_terrain_block() would prove
    nothing here. These checks fail on a wrong skip instead: the model's
    stride divides the block into exactly w*h structs ending at Map's end,
    Units comes next and verifies from there, and the model puts each field
    where scenario_write patches it."""
    fmt = fast.terrain_format
    length = map_section_end - fast.block_offset
    exact = w * h > 0 and fast.repeat == w * h and fmt.unpack.size * w * h == length
    trusted = (
        exact
        and next_section == "Units"
        and units_verified
        and all(fmt.layout[name] == _WRITE_LAYOUT[name] for name in fmt.fields)
    )
    return (
        fast.block_offset if trusted else -1,
        fmt.unpack.size if exact else 0,
        "layer" in fmt.fields,
        trusted,
    )


# -- Units fast path: Unit objects straight off the raw players_units bytes,
# instead of one library section per unit. UnitStruct is not fixed-width from
# v1.55 (a trailing str32 caption), so this is a per-unit unpack_from walk
# whose format is derived from the structure's own UnitStruct model on every
# load, like the terrain one.

_S32_STRUCT = struct.Struct("<i")
_STR32_TYPE = "str32"


@dataclass(frozen=True)
class _UnitFormat:
    fixed: struct.Struct  # every field before the optional trailing str32
    fields: tuple[str, ...]  # the fixed fields, in unpack order
    caption: str | None  # the trailing str32 field's name, if there is one

    @property
    def names(self) -> tuple[str, ...]:
        return self.fields + ((self.caption,) if self.caption else ())


def _unit_struct_format(retrievers: Mapping[str, Any] | None) -> _UnitFormat | None:
    """The per-unit unpack format of a UnitStruct, from its structure.json
    retrievers: fixed-width fields, then at most one str32, last. None (take
    the library walk) for anything else: a dependency, a repeat, raw bytes,
    another variable-width type, or a field after the str32."""
    if not retrievers:
        return None
    fmt = "<"
    fields = []
    caption = None
    for name, attr in retrievers.items():
        kind = attr.get("type")
        if caption is not None or attr.get("dependencies") or attr.get("repeat", 1) != 1 or not isinstance(kind, str):
            return None
        code = _FIXED_WIDTH_CODES.get(kind)
        if code is not None:
            fmt += code
            fields.append(name)
        elif kind == _STR32_TYPE:
            caption = name
        else:
            return None
    if not fields:
        return None
    return _UnitFormat(struct.Struct(fmt), tuple(fields), caption)


def _decode_str32(raw: bytes) -> str:
    """bytes_conversions.bytes_to_str() on a str32 payload: one trailing NUL
    stripped, then the main charset, else the fallback (latin-1 never fails)."""
    if raw.endswith(b"\x00"):
        raw = raw[:-1]
    try:
        return raw.decode(settings.MAIN_CHARSET)
    except ValueError:
        return raw.decode(settings.FALLBACK_CHARSET)


@dataclass(frozen=True)
class _UnitCodec:
    """How one structure's UnitStruct fields reach a Unit: `kwargs` are
    Unit.__init__ arguments (a link of the same name), `attrs` plain
    attributes unlinked_fields carries, `unsupported` the links this version
    poisons, passed None exactly as the library's pull does."""

    unit_format: _UnitFormat
    kwargs: tuple[str, ...]
    attrs: tuple[str, ...]
    unsupported: tuple[str, ...]
    defaults: tuple[tuple[str, Any], ...] = ()  # links the band does not store, and their values


def _unit_links() -> list:
    """Unit's field links; `player` comes from the list index instead."""
    return [link for link in library_compat._iter_links(Unit._link_list) if link.retrieve_history_number is None]


def _unit_codec(
    structure: Mapping[str, Any], scenario_version: str, absent: Mapping[str, Any] = MappingProxyType({})
) -> _UnitCodec | None:
    """The UnitStruct format of a Units `structure`, plus how each field is
    carried. None if the format is refused, or if any field has no carrier:
    a fast-loaded file has no parsed slots, so a dirty save's library commit
    builds default structs and an uncarried field would lose its value. Also
    None if a supported link's field is missing (the library walk raises),
    unless `absent` (scenario_format.absent_unit_fields()) defaults it."""
    units_type = structure.get("retrievers", {}).get("players_units", {}).get("type", "")
    player_units = structure.get("structs", {}).get(units_type.removeprefix("struct:"), {})
    unit_type = player_units.get("retrievers", {}).get("units", {}).get("type", "")
    unit_format = _unit_struct_format(player_units.get("structs", {}).get(unit_type.removeprefix("struct:"), {}).get("retrievers"))
    if unit_format is None:
        return None
    names = unit_format.names
    unlinked = set(unlinked_fields.active_fields(Unit, dict.fromkeys(names)))
    by_target = {link.link: link for link in _unit_links()}
    kwargs = []
    attrs = []
    for name in names:
        link = by_target.get(name)
        if link is not None:
            if link.name != name or (link.support is not None and not link.support.supports(scenario_version)):
                return None
            kwargs.append(name)
        elif name in unlinked:
            attrs.append(name)
        else:
            return None
    unsupported = []
    defaults = []
    for link in by_target.values():
        if link.support is not None and not link.support.supports(scenario_version):
            unsupported.append(link.name)
        elif link.link in absent and link.link not in names:
            defaults.append((link.name, absent[link.link]))
        elif link.link not in names:
            return None
    return _UnitCodec(unit_format, tuple(kwargs), tuple(attrs), tuple(unsupported), tuple(defaults))


def unit_codec(loaded: LoadedScenario) -> _UnitCodec | None:
    """_unit_codec() for a loaded file's own structure. descape/unit_model.py's
    reproduce gate encodes each Unit with it."""
    absent = scenario_format.absent_unit_fields(loaded.source_format)
    return _unit_codec(loaded._scenario.structure["Units"], loaded.scenario_version, absent)


def unit_field_supported(loaded: LoadedScenario, name: str) -> bool:
    """True if this file's version stores Unit's `name` field, by the link's
    own support range, the test _unit_codec() applies (GH #186: `capture_flag`
    is 1.59 only). False for a name Unit has no link for. Never None, unlike
    unit_codec(), so it also answers for a file whose structure has no codec.
    False for a field the file's band does not store (absent_unit_fields())."""
    if name in scenario_format.absent_unit_fields(loaded.source_format):
        return False
    for link in _unit_links():
        if link.name == name:
            return link.support is None or link.support.supports(loaded.scenario_version)
    return False


def _walk_units(
    unit_format: _UnitFormat, body: bytes, offset: int, count: int
) -> tuple[list[tuple], list[tuple[int, int]], int] | None:
    """(values, (offset, length) spans, end) of `count` UnitStructs from
    `offset`, each values tuple in unit_format.names order. None if any unit
    would run past the body. A str32 length is signed: n <= 0 reads nothing."""
    unpack = unit_format.fixed.unpack_from
    size = unit_format.fixed.size
    has_caption = unit_format.caption is not None
    limit = len(body)
    values = []
    spans = []
    o = offset
    for _ in range(count):
        start = o
        if o + size > limit:
            return None
        row = unpack(body, o)
        o += size
        if has_caption:
            if o + _S32_STRUCT.size > limit:
                return None
            (n,) = _S32_STRUCT.unpack_from(body, o)
            o += _S32_STRUCT.size
            if n > 0:
                if o + n > limit:
                    return None
                row = (*row, _decode_str32(body[o : o + n]))
                o += n
            else:
                row = (*row, "")
        values.append(row)
        spans.append((start, o - start))
    return values, spans, o


def _absent_fields_message(fmt: scenario_format.ScenarioFormat, fast_units: bool) -> str:
    why = "the fast unit reader is off" if not fast_units else "its unit records do not match the fast unit reader"
    return f"DEscape can't open this file.\n\n{fmt.display_name} unit data can only be read by the fast unit reader, and {why}."


def unit_values(unit_format: _UnitFormat, raw: bytes) -> tuple | None:
    """One UnitStruct's values off exactly its own bytes, as _walk_units()
    reads them. None if `raw` is not exactly one unit. descape/unit_model.py's
    reproduce gate re-encodes these."""
    walked = _walk_units(unit_format, raw, 0, 1)
    if walked is None or walked[2] != len(raw):
        return None
    return walked[0][0]


@dataclass(frozen=True)
class _FastUnits:
    codec: _UnitCodec
    values: list  # per player, one tuple per unit in codec.unit_format.names order
    spans: list  # per player, one (offset, length) per unit within the body


def _load_units_fast(
    scenario: AoE2DEScenario, data_igen: IncrementalGenerator, absent: Mapping[str, Any]
) -> _FastUnits | None:
    """The Units section's walk, as AoE2FileSection.set_data_from_generator()
    runs it, except that each PlayerUnitsStruct's units are read raw by
    _walk_units(); their retriever is left empty and every byte_length still
    counts them. None, with data_igen rewound to Units' start, if the model
    is refused or a block would run past the body: the caller then takes the
    library walk instead."""
    structure = scenario.structure["Units"]
    codec = _unit_codec(structure, scenario.scenario_version, absent)
    if codec is None:
        return None
    start = data_igen.progress
    body = data_igen.file_content
    section = AoE2FileSection.from_structure("Units", structure, scenario.uuid)
    model = section.struct_models.get(structure["retrievers"]["players_units"]["type"].removeprefix("struct:"))
    if model is None or any(
        r.datatype.type == "struct" and name != "units" for name, r in model.retriever_map.items()
    ):
        return None
    scenario._add_to_sections(section)
    total = 0
    values = []
    spans = []
    for retriever in section.retriever_map.values():
        handle_retriever_dependency(retriever, "construct", section, scenario.uuid)
        if retriever.name == "players_units":
            entries = []
            for _ in range(retriever.datatype.repeat):
                entry = AoE2FileSection.from_model(model, uuid=scenario.uuid)
                length = 0
                for inner in entry.retriever_map.values():
                    handle_retriever_dependency(inner, "construct", entry, scenario.uuid)
                    if inner.name == "units":
                        walked = _walk_units(codec.unit_format, body, data_igen.progress, inner.datatype.repeat)
                        if walked is None:
                            data_igen.progress = start
                            return None
                        player_values, player_spans, end = walked
                        length += end - data_igen.progress
                        data_igen.progress = end
                        inner.set_data([], affect_dirty=False)
                        values.append(player_values)
                        spans.append(player_spans)
                    else:
                        retrieved = bytes_parser.retrieve_bytes(data_igen, inner)
                        entry._fill_retriever_with_bytes(inner, retrieved)
                        length += sum(len(chunk) for chunk in retrieved)
                entry.byte_length = length
                entries.append(entry)
                total += length
            retriever.set_data(entries, affect_dirty=False)
        elif retriever.datatype.type == "struct":
            struct_model = section.struct_models[retriever.datatype.get_struct_name()]
            structs = [section._create_struct(struct_model, data_igen) for _ in range(retriever.datatype.repeat)]
            retriever.set_data(structs, affect_dirty=False)
            total += sum(entry.byte_length for entry in structs)
        else:
            retrieved = bytes_parser.retrieve_bytes(data_igen, retriever)
            section._fill_retriever_with_bytes(retriever, retrieved)
            total += sum(len(chunk) for chunk in retrieved)
    section.byte_length = total
    return _FastUnits(codec, values, spans)


def _fast_unit_manager(scenario: AoE2DEScenario, fast: _FastUnits) -> UnitManager:
    """The UnitManager UnitManager.construct() would build, from the walked
    values: Unit is poisoned first exactly as the library's first Unit pull
    does it (only if the file has units), each Unit gets its player from the
    list index, and unlinked fields go on as plain attributes like
    unlinked_fields.pull(). No link is touched, so a later commit is the
    library's own.

    A link the poisoning reports overwritten gets None, as the library's
    pull gives it. That is codec.unsupported on every normal load, but
    follows the link's own `disabled` state if an earlier load left it set."""
    uuid = scenario.uuid
    absent = {}
    if any(fast.values):
        absent = {link.name: None for link in _unit_links() if link.overwrite_unsupported_properties(Unit, uuid)}
    codec = fast.codec
    defaults = dict(codec.defaults)
    names = codec.unit_format.names
    attrs = codec.attrs
    entries = scenario.sections["Units"].retriever_map["players_units"].data
    player_units = []
    for player, (rows, entry) in enumerate(zip(fast.values, entries, strict=True)):
        units = []
        for row in rows:
            fields = dict(zip(names, row, strict=True))
            carried = [(name, fields.pop(name)) for name in attrs]
            fields.update(defaults)
            fields.update(absent)
            unit = Unit(player=player, **fields, uuid=uuid)
            for name, value in carried:
                setattr(unit, name, value)
            units.append(unit)
        player_units.append(PlayerUnits(unit_count=entry.retriever_map["unit_count"].data, units=units, uuid=uuid))
    next_unit_id = next(link for link in UnitManager._link_list if link.name == "next_unit_id")
    return UnitManager(_player_units=player_units, **next_unit_id.pull(uuid, [], UnitManager), uuid=uuid)


def _entry_unit_spans(offset: int, players_units: list) -> list[list[tuple[int, int]]]:
    """The library walk's per-unit (offset, length) spans, from each parsed
    entry's own byte_length, stepping over each unit_count u32."""
    spans = []
    for player_units in players_units:
        offset += 4
        player_spans = []
        for entry in player_units.retriever_map["units"].data:
            player_spans.append((offset, entry.byte_length))
            offset += entry.byte_length
        spans.append(player_spans)
    return spans


# Messages' 12 retrievers, in true on-disk order (structure.json's own
# declaration order -- confirmed identical across every DE structure
# version, library and repo): six u32 string-table IDs, then
# six str16 payloads in the same field order.
_MESSAGE_ID_FIELDS = ("instructions", "hints", "victory", "loss", "history", "scouts")
_MESSAGE_TEXT_FIELDS = (
    "ascii_instructions",
    "ascii_hints",
    "ascii_victory",
    "ascii_loss",
    "ascii_history",
    "ascii_scouts",
)
_MESSAGE_FIELD_ORDER = _MESSAGE_ID_FIELDS + _MESSAGE_TEXT_FIELDS
_STR16_PREFIX_SIZE = 2  # str16's length prefix is a 16-bit (2-byte) int

# FileHeader's own retrievers, in true on-disk order -- same caveat as above,
# confirmed the same way.
_HEADER_WALK_ORDER = (
    "version",
    "header_length",
    "savable",
    "timestamp_of_last_save",
    "scenario_instructions",
    "player_count",
    "unknown_value",
    "unknown_value_2",
    "amount_of_unknown_numbers",
    "unknown_numbers",
    "creator_name",
    "trigger_count",
)
# A header-2 (pre-DE) header walks individual_victories_used too. DE v1.21, v1.36 and v1.37 also
# have that field but keep the walk above, which has never reconciled on them (TASK-520).
_LEGACY_HEADER_WALK_ORDER = (*_HEADER_WALK_ORDER[:5], "individual_victories_used", *_HEADER_WALK_ORDER[5:])
_STR32_PREFIX_SIZE = 4  # str32's length prefix is a 32-bit (4-byte) int
_STR32_LENGTH_PREFIX_STRUCT = struct.Struct("<I")
# The two str32 fields in _HEADER_WALK_ORDER, read straight off the raw
# bytes' own 4-byte length prefix rather than via retriever_length() --
# see _header_instructions_span()'s docstring for why.
_HEADER_STR32_FIELDS = frozenset({"scenario_instructions", "creator_name"})


def _verify_messages_block(
    decompressed: bytes, start: int, end: int, retriever_map: dict, legacy: bool = False
) -> bool:
    """True iff a forward walk of the Messages retrievers the structure has (12 on DE) from `start`
    lands exactly on `end`, every str16 payload is byte-identical to
    parsed_value.encode('utf-8'), and no field parsed to bytes instead of
    str -- the load-time trust check for messages_section_start/_end,
    mirroring _verify_terrain_block()/_verify_units_block() above. On a
    pre-DE file (`legacy`) a payload is code-page bytes, often with a
    trailing NUL: it must instead parse to what the library made of it."""
    pos = start
    for name in _MESSAGE_FIELD_ORDER:
        retriever = retriever_map.get(name)
        if retriever is None:  # Age of Kings has no scouts pair
            continue
        length = retriever_length(retriever)
        if legacy and name in _MESSAGE_TEXT_FIELDS:  # re-serializing drops a trailing NUL: read the prefix
            if pos + _STR16_PREFIX_SIZE > len(decompressed):
                return False
            (n,) = struct.unpack_from("<h", decompressed, pos)
            if n < 0:  # fail closed: a rewrite would store it as 0, not verbatim
                return False
            length = _STR16_PREFIX_SIZE + n
        if name in _MESSAGE_TEXT_FIELDS:
            value = retriever.data
            if not isinstance(value, str):
                return False
            payload = decompressed[pos + _STR16_PREFIX_SIZE : pos + length]
            if legacy:
                if value != _decode_str32(payload):
                    return False
            elif payload != value.encode("utf-8"):
                return False
        pos += length
    return pos == end


def _header_field_spans(
    header_bytes: bytes, retriever_map: dict, legacy: bool = False
) -> dict[str, tuple[int, int]]:
    """(start, end) within header_bytes of every FileHeader retriever, from
    one forward walk in true on-disk order -- the shared derivation behind
    both header_instructions_span and header_player_count_span. Walks only
    the _HEADER_WALK_ORDER names this file's structure actually has (v1.21
    has no creator_name or trigger_count). Empty, never raising, if the walk
    overruns or doesn't reconcile to exactly len(header_bytes) (e.g. a
    structure with a field this walk doesn't know about -- every
    header-editing feature degrades gracefully rather than trusting a wrong
    offset). Measured: the walk fails this way on one real corpus file (a
    scenario version 1.37 one) and on every v1.21 file, both because of
    individual_victories_used, so the reconcile check is load-bearing rather
    than a rubber stamp.

    A str32 field's span excludes its own 4-byte length prefix (the payload
    is what a caller splices); every other field's span is the whole field.

    The two str32 fields read their length straight off the raw bytes'
    4-byte prefix rather than via retriever_length()/get_data_as_bytes():
    the latter re-serializes a NUL terminator onto an *empty* str32 that the
    real file never wrote one for (confirmed against scenario_instructions,
    empty on 24 of 25 corpus files: true on-disk length is the bare 4-byte
    zero prefix, but get_data_as_bytes() reports 5), so trusting it would
    overcount every empty field by one byte. Non-empty str32 fields (e.g.
    creator_name, which does carry a trailing NUL on disk) happen to match
    either way -- this reads the prefix directly for both so the two cases
    don't need distinguishing here.
    """
    pos = 0
    spans: dict[str, tuple[int, int]] = {}
    for name in _LEGACY_HEADER_WALK_ORDER if legacy else _HEADER_WALK_ORDER:
        if name not in retriever_map:
            continue
        if name in _HEADER_STR32_FIELDS:
            if pos + _STR32_PREFIX_SIZE > len(header_bytes):
                return {}
            (payload_len,) = _STR32_LENGTH_PREFIX_STRUCT.unpack_from(header_bytes, pos)
            length = _STR32_PREFIX_SIZE + payload_len
            spans[name] = (pos + _STR32_PREFIX_SIZE, pos + length)
        else:
            length = retriever_length(retriever_map[name])
            spans[name] = (pos, pos + length)
        pos += length
        if pos > len(header_bytes):
            return {}
    if pos != len(header_bytes):
        return {}
    return spans


def _header_instructions_span(header_bytes: bytes, retriever_map: dict, legacy: bool = False) -> tuple[int, int]:
    """scenario_instructions' payload span, or (-1, -1) if the header walk
    doesn't reconcile -- see _header_field_spans()."""
    return _header_field_spans(header_bytes, retriever_map, legacy).get("scenario_instructions", (-1, -1))


def _header_player_count_span(header_bytes: bytes, retriever_map: dict, legacy: bool = False) -> tuple[int, int]:
    """FileHeader.player_count's own span, or (-1, -1) if the header walk
    doesn't reconcile -- see _header_field_spans(). This is the second of
    the two buffers Number of Players writes (the other is
    DataHeader.player_data_1[i].active, in decompressed_body); the two are
    coupled (player_count == count of active flags among players 1..8,
    measured on every corpus file) and are written from one value."""
    return _header_field_spans(header_bytes, retriever_map, legacy).get("player_count", (-1, -1))


def load_map_and_units(path: str | Path, *, fast_terrain: bool = True, fast_units: bool = True) -> LoadedScenario:
    """Parse the Map and Units sections of an .aoe2scenario file, skipping Triggers.

    fast_terrain=False forces the library's per-tile TerrainStruct walk, the
    fast path's fallback; it exists for the oracle tests and tools/bench_load.py.
    fast_units=False likewise forces the library's per-unit UnitStruct walk,
    which is also the only path that fills each PlayerUnitsStruct's `units`
    retriever (fixture tools and tests that read parsed entries need it)."""
    path = Path(path)
    return _load_map_and_units(path.read_bytes(), path, fast_terrain, fast_units)


def load_map_and_units_from_bytes(
    raw: bytes, display_path: str | Path, *, fast_terrain: bool = True, fast_units: bool = True
) -> LoadedScenario:
    """Same parse as load_map_and_units(), for bytes that were never written to disk --
    descape/scenario_new.py's generated blank maps. display_path is used only for
    LoadedScenario.path and the library's source_location bookkeeping, neither of which
    is ever stat'd or opened; it need not exist."""
    return _load_map_and_units(bytes(raw), Path(display_path), fast_terrain, fast_units)


def _activate_vocabulary(game_version: str, scenario_version: str, structure_source: str) -> None:
    """Points the library's per-version condition/effect dicts at `scenario_version`, as a load does."""
    if structure_source == "library":
        _initialise_version_dependencies(game_version, scenario_version)
        library_compat.fix_effect_defaults(effect_dataset.effect_names, effect_dataset.default_attributes)
    elif structure_source == "repo" and repo_version_has_triggers(scenario_version):
        _initialise_repo_vocabulary(scenario_version)
    elif structure_source == "legacy" and library_compat.vocabulary_is_available(scenario_version):
        _initialise_repo_vocabulary(scenario_version)  # a "legacy-X" vocabulary_version key


def reactivate(loaded: LoadedScenario) -> None:
    """Makes `loaded` the library's active document again after another file
    was loaded: its version's condition/effect defaults and, if its triggers
    were parsed, its class state (scenario_convert's failure path). Without
    it a condition added to `loaded` takes the other version's defaults."""
    global _active_trigger_uuid

    _activate_vocabulary(loaded._scenario.game_version, loaded.vocabulary_version, loaded.structure_source)
    if loaded._trigger_manager is not None:
        _active_trigger_uuid = None
        parse_triggers(loaded)


def _read_no_host(unit_manager: UnitManager, fmt: scenario_format.ScenarioFormat) -> None:
    """Reads a band's own "no host" `garrisoned_in_id` (Age of Kings' 0) as -1.
    Live units only: the stored bytes stay verbatim, since such a band has no
    units edit family (tests/test_legacy_write.py's tripwire)."""
    stored = scenario_format.no_host_value(fmt)
    if stored == -1:
        return
    for units in unit_manager.units:
        for unit in units:
            if unit.garrisoned_in_id == stored:
                unit.garrisoned_in_id = -1


@gc_hold.paused()
def _load_map_and_units(
    raw: bytes,
    path: Path,
    fast_terrain: bool = True,
    fast_units: bool = True,
    *,
    structure_version: str | None = None,
    body: bytes | None = None,
) -> LoadedScenario:
    # structure_version and body are descape/scenario_compat.py's proxy load
    # only: read under that version, not the header's, and skip the inflate.
    # IncrementalGenerator.from_file() is exactly `open(path,'rb').read()` followed by
    # this same constructor (name=str(path), file_content=raw) -- see its source in
    # AoE2ScenarioParser.helper.incremental_generator. Building it from already-read
    # bytes here, rather than calling from_file() and requiring a real file on disk, is
    # behaviour-preserving for load_map_and_units() and is what makes
    # load_map_and_units_from_bytes() possible.
    igen = IncrementalGenerator(str(path), raw)
    scenario_version = structure_version or _get_file_version(igen)
    scenario_variant = _get_scenario_variant(igen)
    source_format, legacy_body = scenario_format.read_format(raw)
    absent_unit_fields = scenario_format.absent_unit_fields(source_format)
    legacy_structure = library_compat.legacy_structure_path(source_format.data_version)

    scenario = AoE2DEScenario(
        "DE", scenario_version, source_location=str(path), name="", variant=scenario_variant
    )
    if source_format.legacy:
        # Keyed by data version: a header-2 file never falls through to HD's v1.21.
        if legacy_structure is None or legacy_body is None:
            raise UnsupportedStructureVersion.for_format(source_format)
    elif not structure_is_available(scenario_version):
        # Checked here rather than letting _load_structure() raise, so the
        # cause is named instead of surfacing the library's raw message.
        raise UnsupportedStructureVersion(scenario_version)
    repo_structure = None if source_format.legacy else _repo_structure_path(scenario_version)
    if source_format.legacy:
        # Like the repo branch below: parsed fresh, the legacy vocabulary initialised.
        scenario.structure = json.loads(legacy_structure.read_text(encoding="utf-8"))
        _activate_vocabulary(scenario.game_version, library_compat.legacy_vocabulary_key(source_format.data_version), "legacy")
    elif repo_structure is None:
        scenario._load_structure()
        # _get_structure() parses the JSON fresh per call, so this cannot leak across loads.
        library_compat.fix_structure(scenario.structure, scenario_version)
        _activate_vocabulary(scenario.game_version, scenario_version, "library")
    else:
        # Parsed fresh per load: the library mutates the structure dict it is
        # given. A repo version with no vocabulary (v1.21) gets no init, and
        # parse_triggers() refuses it instead.
        scenario.structure = json.loads(repo_structure.read_text(encoding="utf-8"))
        _activate_vocabulary(scenario.game_version, scenario_version, "repo")
    scenario._load_header_section(igen)
    # igen wraps the whole raw byte stream up front; progress is exactly the
    # header's length at this point, so this slice is the header's own verbatim
    # bytes -- no need to re-read them separately.
    header_bytes = igen.file_content[: igen.progress]
    if source_format.legacy and igen.progress != scenario_format.body_offset(raw):
        raise ValueError(
            f"{source_format.display_name} file header read {igen.progress} bytes, but the file "
            f"says {scenario_format.body_offset(raw)}: the file may be damaged."
        )

    original_compressed_body = igen.get_remaining_bytes()
    if body is not None:
        decompressed = body
    else:
        decompressed = legacy_body if source_format.legacy else _decompress_bytes(original_compressed_body)
    data_igen = IncrementalGenerator(name="Scenario Data", file_content=decompressed)
    scenario._decompressed_file_data = decompressed

    # Unit is parsed below, not lazily like Triggers, so depoisoning it after
    # the walk is too late -- see library_compat.depoison()'s docstring.
    # Unconditional rather than uuid-gated like parse_triggers()'s calls: this
    # walk always parses Units, so there is no cheap case to skip it for.
    library_compat.depoison()

    map_section_end = None
    units_section_end = None
    options_section_end = -1
    global_victory_section_end = -1
    diplomacy_section_end = -1
    player_data_two_section_end = -1
    messages_section_start = -1
    messages_section_end = -1
    fast = None
    fast_unit_walk = None
    for section_name in scenario.structure:
        if section_name == "FileHeader":
            continue
        if section_name == "Map" and fast_terrain:
            fast = _load_map_fast(scenario, data_igen)
        if section_name == "Units" and fast_units:
            fast_unit_walk = _load_units_fast(scenario, data_igen, absent_unit_fields)
        if section_name == "Units" and fast_unit_walk is None and absent_unit_fields:
            # The library walk cannot read a UnitStruct lacking a linked field: name the cause instead.
            raise UnsupportedStructureVersion(scenario_version, _absent_fields_message(source_format, fast_units))
        walked = fast if section_name == "Map" else fast_unit_walk if section_name == "Units" else None
        if walked is None:
            scenario._create_and_load_section(section_name, data_igen)
        if section_name == "DataHeader":
            messages_section_start = data_igen.progress
        if section_name == "Messages":
            messages_section_end = data_igen.progress
        if section_name == "PlayerDataTwo":
            # PlayerDataTwo, GlobalVictory and Diplomacy all sit before
            # Options in every DE structure version, so this costs nothing
            # extra -- the walk already passes through them.
            player_data_two_section_end = data_igen.progress
        if section_name == "GlobalVictory":
            global_victory_section_end = data_igen.progress
        if section_name == "Diplomacy":
            diplomacy_section_end = data_igen.progress
        if section_name == "Options":
            options_section_end = data_igen.progress
        if section_name == "Map":
            map_section_end = data_igen.progress
        if section_name == "Units":
            # Capture progress here, not after the loop: IncrementalGenerator.
            # get_remaining_bytes() (used below for trigger_tail) has an
            # off-by-one that leaves .progress at len(file_content) - 1
            # afterward, so it can't be read post-hoc.
            units_section_end = data_igen.progress
            break

    trigger_tail = data_igen.get_remaining_bytes()

    # After the depoison() above, so the next load's depoison() undoes it.
    library_compat.adapt_map_links(scenario.sections["Map"], terrain=None if fast is None else fast.tiles)
    try:
        map_manager = MapManager.construct(scenario.uuid)
    finally:
        library_compat.release_terrain_link()
    if fast_unit_walk is None:
        unit_manager = UnitManager.construct(scenario.uuid)
        for units, player_units in zip(
            unit_manager.units, scenario.sections["Units"].retriever_map["players_units"].data, strict=False
        ):
            unlinked_fields.pull(Unit, units, player_units.retriever_map["units"].data)
    else:
        unit_manager = _fast_unit_manager(scenario, fast_unit_walk)
    _read_no_host(unit_manager, source_format)

    # Skipping AoE2ObjectManager.setup() (it would also build a TriggerManager and
    # hit the same Triggers-parsing crash we're avoiding), but some lazy properties
    # -- e.g. TerrainTile.xy -- go through scenario.map_manager, which reads from
    # here. Populate just the two slots we actually constructed.
    scenario._object_manager = AoE2ObjectManager(scenario.uuid)
    scenario._object_manager.managers["Map"] = map_manager
    scenario._object_manager.managers["Unit"] = unit_manager

    # Units starts where Map ends (they are adjacent in every structure).
    units_section = scenario.sections["Units"]
    players_units = units_section.retriever_map["players_units"].data
    number_of_unit_sections = len(players_units)
    units_block_offset, players_units_end, units_trailer = _units_layout(units_section, map_section_end)
    units_write_supported = _verify_units_block(
        decompressed, units_block_offset, players_units, units_trailer, units_section_end
    )

    w, h = map_manager.map_width, map_manager.map_height
    if fast is None:
        terrain_block_offset, terrain_struct_size, terrain_has_layer = _terrain_layout(
            scenario.sections["Map"], map_section_end, w, h
        )
        terrain_write_supported = _verify_terrain_block(
            decompressed, terrain_block_offset, map_manager.terrain, terrain_struct_size, terrain_has_layer
        )
    else:
        section_names = list(scenario.structure)
        after_map = section_names.index("Map") + 1
        next_section = section_names[after_map] if after_map < len(section_names) else None
        terrain_block_offset, terrain_struct_size, terrain_has_layer, terrain_write_supported = (
            _fast_terrain_layout(fast, map_section_end, w, h, next_section, units_write_supported)
        )
    if not terrain_write_supported:
        terrain_block_offset = -1

    if not units_write_supported:
        units_block_offset = -1
        players_units_end = -1
        unit_spans = None
    elif fast_unit_walk is None:
        unit_spans = _entry_unit_spans(units_block_offset, players_units)
    else:
        unit_spans = fast_unit_walk.spans

    player_colors, team_indices = resolve_player_colors(_read_player_colors(scenario))

    messages_retriever_map = scenario.sections["Messages"].retriever_map
    legacy = source_format.legacy
    messages_write_supported = _verify_messages_block(
        decompressed, messages_section_start, messages_section_end, messages_retriever_map, legacy
    )
    header_retriever_map = scenario.sections["FileHeader"].retriever_map
    header_instructions_span = _header_instructions_span(header_bytes, header_retriever_map, legacy)
    header_player_count_span = _header_player_count_span(header_bytes, header_retriever_map, legacy)

    loaded = LoadedScenario(
        path=path,
        scenario_version=scenario_version,
        structure_source="legacy" if source_format.legacy else "library" if repo_structure is None else "repo",
        map_manager=map_manager,
        unit_manager=unit_manager,
        trigger_tail=trigger_tail,
        header_bytes=header_bytes,
        decompressed_body=decompressed,
        original_compressed_body=original_compressed_body,
        terrain_block_offset=terrain_block_offset,
        terrain_write_supported=terrain_write_supported,
        terrain_struct_size=terrain_struct_size,
        terrain_has_layer=terrain_has_layer,
        units_block_offset=units_block_offset,
        units_section_end=units_section_end,
        players_units_end=players_units_end,
        number_of_unit_sections=number_of_unit_sections,
        units_write_supported=units_write_supported,
        options_section_end=options_section_end,
        has_trigger_counters=(
            "number_of_triggers" in scenario.sections["Options"].retriever_map
            and "trigger_count" in header_retriever_map
        ),
        global_victory_section_end=global_victory_section_end,
        diplomacy_section_end=diplomacy_section_end,
        player_data_two_section_end=player_data_two_section_end,
        messages_section_start=messages_section_start,
        messages_section_end=messages_section_end,
        header_instructions_span=header_instructions_span,
        header_player_count_span=header_player_count_span,
        messages_write_supported=messages_write_supported,
        trigger_version=_read_trigger_version(trigger_tail),
        triggers_section_end=-1,
        # Known up front for a vocabulary-less repo structure: parse_triggers()
        # never tries one.
        trigger_read_supported=(
            (None if _read_trigger_version(trigger_tail) == legacy_triggers.TRIGGER_VERSION else False)
            if source_format.legacy
            else None
            if repo_structure is None or repo_version_has_triggers(scenario_version)
            else False
        ),
        trigger_write_supported=False,
        _trigger_manager=None,
        map_is_square=(w == h),
        player_colors=player_colors,
        team_indices=team_indices,
        _scenario=scenario,
        unit_spans=unit_spans,
        game_variant=_header_variant(header_retriever_map),
        source_format=source_format,
    )
    loaded.player_art = _player_art_or_none(loaded)
    return loaded


def _header_variant(header_retriever_map: dict) -> int | None:
    """FileHeader.unknown_value_2 as an int, or None when the header has no such field."""
    retriever = header_retriever_map.get("unknown_value_2")
    try:
        return None if retriever is None else int(retriever.data)
    except (TypeError, ValueError):
        return None


def _player_art_or_none(loaded: LoadedScenario, pending=None) -> tuple[tuple[int | None, int, int | None], ...] | None:
    """civ_art.player_art(), or None (today's Gaia-table art) when surprising
    player data makes player_fields raise: art must never make a file unopenable.
    A Return of Rome file indexes its own civs (GH #67)."""
    # Lazy: civ_art reads through player_fields, which imports this module.
    from descape import civ_art

    try:
        return civ_art.player_art(loaded, pending)
    except (ValueError, TypeError, LookupError):
        return None


def _read_player_colors(scenario: AoE2DEScenario) -> list[int]:
    """The 8 raw ColorId ints (P1..P8, in that order) PlayerDataTwo stores --
    resolve_player_colors()'s input. PlayerDataTwo precedes Map/Units in every
    DE structure version and is always fully parsed by the section walk
    above, so this needs no extra parsing of its own.

    resources[0..7] are players 1-8: PlayerResources' own RetrieverObjectLink
    group builds this list player-1-first (gaia_first=False), not GAIA-first
    -- resources[8] is GAIA's own (junk, never used) slot, and resources[9..
    15] is filler. Confirmed against every file in this project's corpus.
    A pre-DE file stores no colour there: player N then gets ColorId N-1, as
    AoE2:DE's importer writes (PLAYER_COLORS' own default swaps P7 and P8).
    """
    retriever = scenario.sections["PlayerDataTwo"].retriever_map.get("resources")  # absent on AoE:DE files
    resources = retriever.data[:8] if retriever is not None else [None] * 8
    return [
        r.retriever_map["player_color"].data if r is not None and "player_color" in r.retriever_map else index
        for index, r in enumerate(resources)
    ]


def refresh_player_colors(loaded: LoadedScenario, pending_colors: dict[int, int]) -> bool:
    """Re-derive player_colors/team_indices, in place, from the file's own
    stored ids overlaid with pending colour edits ({player_id: color_id}).
    True iff either tuple actually changed.

    Both tuples are computed once at load and never otherwise recomputed, but
    a Players-mode colour edit is an in-place byte patch to decompressed_body
    for the save path -- it never mutates the retriever _read_player_colors()
    reads, so nothing re-derives them and the map keeps drawing the pre-edit
    colour. This is what descape/viewer_options.py's _after_player_color_change()
    calls to close that gap.

    Wholesale, not an incremental patch of the cached tuple: the base ids are
    unaffected by the byte patch, so overlaying the pending edits on them
    makes undo/redo come out right for free (an undone edit simply drops out
    of pending_colors). In place rather than derived on demand because the
    chunk caches hold their own scenario handle and both player panels read
    off the same object, so one mutation reaches every reader.

    Requires a real LoadedScenario -- it reaches _scenario and its parsed
    PlayerDataTwo. The duck-typed fakes in testkit/fakes.py and
    tests/test_farm_terrain.py set both tuples as plain attributes with no
    _scenario, so no path a fake travels may reach here.
    """
    color_ids = _read_player_colors(loaded._scenario)
    for player_id, color_id in pending_colors.items():
        if 1 <= player_id <= 8:
            # color_ids is P1-first; the combo's raw value is ColorId.value,
            # 0-based over 0..7, which indexes PLAYER_COLOR_BY_ID directly.
            color_ids[player_id - 1] = int(color_id)
    player_colors, team_indices = resolve_player_colors(color_ids)
    changed = player_colors != loaded.player_colors or team_indices != loaded.team_indices
    loaded.player_colors = player_colors
    loaded.team_indices = team_indices
    return changed


def refresh_player_render_context(
    loaded: LoadedScenario, pending_by_field: dict[str, dict[int, int | str]]
) -> bool:
    """Every derived per-player tuple the renderer reads, re-derived in place
    from the stored values overlaid with the pending Players-mode edits
    ({field_id: {player_id: value}}): refresh_player_colors()'s colours and
    team indices, plus GH #48's player_art from the civilization,
    architecture and starting-age edits. True iff anything changed. Same
    wholesale, real-LoadedScenario-only contract as refresh_player_colors()."""
    changed = refresh_player_colors(loaded, dict(pending_by_field.get("color", {})))
    art = _player_art_or_none(loaded, pending_by_field)
    if art != loaded.player_art:
        loaded.player_art = art
        changed = True
    return changed


def xs_attachment(loaded: LoadedScenario) -> tuple[str | None, int | None]:
    """(Map script_name, embedded Files script_file_content length in chars).

    As parsed: a pending Map Options edit of script_name (GH #216,
    options_model.script_name_layout()) is not reflected here, and
    script_file_content is never written. script_name is
    None before scenario 1.40 (no retriever). The embedded length is None
    until parse_triggers() has reached Files; this never forces that parse.
    Characters, not bytes: the value is already decoded.
    """
    sections = loaded._scenario.sections
    map_retriever = sections["Map"].retriever_map.get("script_name")
    script_name = None if map_retriever is None else (map_retriever.data or "")
    embedded = None
    files = sections.get("Files") if loaded.trigger_read_supported else None
    if files is not None:
        content = files.retriever_map.get("script_file_content")
        if content is not None:
            embedded = len(content.data or "")
    return script_name, embedded


def _read_trigger_version(trigger_tail: bytes) -> float:
    """library_compat.trigger_version(), degraded to a sentinel rather than
    raising: a tail too short to hold one means a file with no parseable
    Triggers section, which must still open read-only."""
    try:
        return library_compat.trigger_version(trigger_tail)
    except ValueError:
        return -1.0


def _trigger_alignment_ok(trigger_tail: bytes, triggers_igen: IncrementalGenerator) -> bool:
    """True iff walking Triggers and every section after it consumed exactly
    len(trigger_tail) bytes, with nothing left over.

    This is the alignment oracle phase 4b's write gate needs, and it is
    deliberately stricter than a round-trip: a misaligned parse can
    re-serialize to a self-consistent wrong length, but it cannot land on the
    exact end of the section it was handed. Equivalent to walking the whole
    decompressed body, because trigger_tail is exactly
    decompressed_body[units_section_end:].

    Excludes v1.36/1.37 with no special-casing: the library models no Files
    section there, so a large remainder goes unconsumed (13.2 MB on
    0_June_Event_Scenario).
    """
    return triggers_igen.progress == len(trigger_tail)


# Which scenario the library's class-level trigger state is currently set up
# for. Module-global because the poisoning it tracks is global to the trigger
# classes, not per scenario -- see parse_triggers().
_active_trigger_uuid = None
# The installed first-parse runner (a WeakMethod), and whether a first parse is running (TASK-357).
_first_parse_runner: weakref.WeakMethod | None = None
_parse_in_flight = False


def set_first_parse_runner(runner) -> None:
    """Install `runner(loaded, attempt, *, freeze)` (a bound method, held weakly) for every
    first parse, or None to remove it. `attempt(progress)` is the parse itself,
    progress None or a trigger_parse_progress.Report. With no runner, or once
    its owner is gone, parse_triggers() calls attempt(None). The viewer's
    runner shows progress, offers Cancel and, when `freeze`, freezes the result (TASK-357)."""
    global _first_parse_runner
    _first_parse_runner = None if runner is None else weakref.WeakMethod(runner)


def clear_first_parse_runner(runner) -> None:
    """Removes `runner` if it is the installed one (a closing window's)."""
    if _first_parse_runner is not None and _first_parse_runner() == runner:
        set_first_parse_runner(None)


def parse_triggers(loaded: LoadedScenario, *, freeze: bool = True) -> TriggerManager | None:
    """Parse the Triggers section, or return None if it cannot be parsed.

    Lazy and memoized: nothing calls this until the trigger UI actually asks,
    because the largest file in the corpus carries a 1.17 MB Triggers section
    and opening a file for terrain editing must not pay for it.

    Returns None rather than raising for the 1.54/trigger-3.9 set, whose
    Triggers section the library cannot parse at all (ValueError on 0.8.3 and
    the 0.9.3 pin, EndOfFileError on 0.9.4). Those files open and edit
    normally for terrain and units; only trigger reading is unavailable.

    A pre-DE file with trigger version 1.6 parses from legacy_triggers.normalize()'s
    bytes, read-only. Also returns None, without attempting a parse, for any
    other pre-DE trigger version, for a compat proxy, and for a file loaded from a
    repo structure with no repo vocabulary (v1.21, see
    repo_version_has_triggers()): nothing ships condition/effect definitions
    for it and _load_map_and_units() never initialised any, so a parse would
    read another version's vocabulary. A repo version that does ship one
    parses like a library version.

    **Call this again before reading a manager you obtained earlier.** The
    library's field gating is class-level and therefore global to the process:
    parsing scenario B disables B's unsupported fields on the same Condition/
    Effect classes a previously-returned manager for scenario A reads through,
    so A's objects start raising UnsupportedAttributeError with B's version
    quoted back. Re-calling is cheap (the parse is memoized, so it costs one
    depoison() and returns the same manager object), and it is the only thing
    that makes an earlier manager safe to read again.

    After a depoison() the classes are pristine rather than gated for this
    file's version, so a field that does not exist in this scenario version
    reads as None instead of raising. That trade is deliberate: a wrong-version
    error is a bug, a missing field reading as absent is not.

    A first parse goes through the installed runner (set_first_parse_runner()),
    gc paused. A call made while one is running (from an event its progress
    dispatched) raises RuntimeError before touching anything. A cancel, a
    callback's own error or any exception outside the misparse tuple leaves
    the document as never parsed, the classes pristine, and is re-raised.
    `freeze=False` (a file read only to copy from, GH #318) asks the runner not to gc.freeze() it.
    """
    global _active_trigger_uuid

    if _parse_in_flight:
        raise RuntimeError("parse_triggers() called while a first trigger parse is running")
    if (
        loaded.structure_source == "compat"
        or (loaded.structure_source == "legacy" and loaded.trigger_version != legacy_triggers.TRIGGER_VERSION)
        or (loaded.structure_source == "repo" and not repo_version_has_triggers(loaded.scenario_version))
    ):
        loaded.trigger_read_supported = False
        return None
    scenario = loaded._scenario
    if loaded._trigger_manager is not None:
        if _active_trigger_uuid != scenario.uuid:
            library_compat.depoison()
            _active_trigger_uuid = scenario.uuid
        return loaded._trigger_manager
    if loaded.trigger_read_supported is False:
        return None
    runner = _first_parse_runner() if _first_parse_runner is not None else None
    attempt = functools.partial(_first_parse, loaded)
    return attempt(None) if runner is None else runner(loaded, attempt, freeze=freeze)


def _first_parse(loaded: LoadedScenario, progress) -> TriggerManager | None:
    """parse_triggers()'s non-memoized half: the runner's `attempt`."""
    global _active_trigger_uuid, _parse_in_flight

    scenario = loaded._scenario
    _parse_in_flight = True
    try:
        with gc_hold.paused(), trigger_parse_progress.version_memo():
            manager, igen, triggers_end_in_tail, files_span_in_tail = _parse_trigger_sections(loaded, progress)
    except BaseException:
        # A cancel, a callback error or any non-misparse: as never parsed. The library adds a
        # section before reading it, and option_fields.specs_for() reads their presence.
        scenario.sections.pop("Triggers", None)
        scenario.sections.pop("Files", None)
        library_compat.depoison()
        raise
    finally:
        _parse_in_flight = False
    if manager is None:
        loaded.trigger_read_supported = False
        return None

    _active_trigger_uuid = scenario.uuid
    loaded.trigger_read_supported = True
    scenario._object_manager.managers["Trigger"] = manager
    loaded._trigger_manager = manager
    if loaded.source_format.legacy:  # parsed from normalized bytes: no offset maps onto the file
        loaded.trigger_write_supported = False
        return manager
    loaded.trigger_write_supported = _trigger_alignment_ok(loaded.trigger_tail, igen)
    loaded.triggers_section_end = loaded.units_section_end + triggers_end_in_tail
    if files_span_in_tail[0] >= 0:
        loaded.files_section_start = loaded.units_section_end + files_span_in_tail[0]
        loaded.files_section_end = loaded.units_section_end + files_span_in_tail[1]
    return manager


def _parse_trigger_sections(loaded: LoadedScenario, progress):
    """(manager, igen, triggers end, files span) in trigger_tail, or a None manager on a misparse."""
    try:
        # The library print()s a multi-thousand-line hex dump of the failing
        # struct before raising (aoe2_file_section.py:226, bytes_parser.py:72).
        # For the 1.54/3.9 set that failure is expected and handled, so the dump
        # is pure console noise -- the same reason PRINT_STATUS_UPDATES is off at
        # the top of this module. Swallowed only around the parse attempt.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            library_compat.depoison()
            # After the depoison(), which would delete the Trigger.construct wrapper as an added name.
            wrappers = trigger_parse_progress.progress_wrappers(progress) if progress else contextlib.nullcontext()
            with wrappers as report:
                manager, igen, triggers_end, files_span = _read_trigger_sections(loaded)
                if report:  # Files and the pull loop report nothing: refresh and check Cancel once more
                    report("end", len(manager.triggers), len(manager.triggers))
    except trigger_parse_progress.ReportFailed as e:
        raise e.error from None  # a callback bug surfaces, never read as a misparse (TASK-669)
    except (EndOfFileError, ValueError, KeyError, IndexError, TypeError, struct.error):
        # The shapes a misparse actually throws. The 1.54/3.9 set raises
        # ValueError from the pinned 0.9.3's failure dump; EndOfFileError is
        # what 0.9.4, which guards that dump, raises instead. Deliberately not bare `Exception`: an
        # AttributeError from a library rename, or a MemoryError on the 1.17 MB file, is a real bug
        # and must surface rather than be reported to the user as "this file has
        # no triggers". A Triggers section this tool genuinely cannot parse must
        # still degrade instead of failing the open -- routing around exactly
        # that is why scenario_io.py exists.
        return None, None, -1, (-1, -1)
    return manager, igen, triggers_end, files_span


def _read_trigger_sections(loaded: LoadedScenario):
    scenario = loaded._scenario
    # Triggers begins at offset 0 of trigger_tail: the Units break
    # captured units_section_end, and trigger_tail is the rest of the
    # body from there.
    tail = legacy_triggers.normalize(loaded.trigger_tail) if loaded.source_format.legacy else loaded.trigger_tail
    igen = IncrementalGenerator(name="Triggers", file_content=tail)
    started = False
    triggers_end_in_tail = -1
    files_span_in_tail = (-1, -1)
    for section_name in scenario.structure:
        if not started and section_name != "Triggers":
            continue
        started = True
        section_start = igen.progress
        scenario._create_and_load_section(section_name, igen)
        if section_name == "Triggers":
            triggers_end_in_tail = igen.progress
        if section_name == "Files":
            files_span_in_tail = (section_start, igen.progress)
    manager = TriggerManager.construct(scenario.uuid)
    for trigger, entry in zip(manager.triggers, scenario.sections["Triggers"].retriever_map["trigger_data"].data or [], strict=True):
        unlinked_fields.pull(Condition, trigger.conditions, entry.retriever_map["condition_data"].data or [])
        effect_quantity.pull(trigger.effects, entry.retriever_map["effect_data"].data or [])
    return manager, igen, triggers_end_in_tail, files_span_in_tail
