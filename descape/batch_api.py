"""v2.5's scriptable-batch-edit API: a small set of ergonomic helpers on top
of the same scenario_io/scenario_write/elevation_tools object model the GUI
already uses, for one-off Python scripts that do things like "raise elevation
under every Player 3 building by 1" or "recolor every DIRT_2 tile bordering
water to BEACH" -- the in-game editor has no scripting surface at all, so
this is the one capability category with no in-game equivalent to match.

Nothing here is a new capability the object model didn't already have --
AoE2ScenarioParser's managers already expose per-tile/per-unit mutation, and
scenario_write.write_scenario() already persists terrain edits made that way,
and (since phase 3.5a) unit edits made *through a UnitEditModel* -- see the
IMPORTANT note by the load/save re-exports below for exactly what does and
does not persist. What's missing without this module is the glue a script
author would otherwise have to rebuild every time (which unit_consts are
buildings, adjacent-tile lookup, what counts as "water", the correct
elevation clamp, and the order-safe way to bulk-edit many units at once) --
see each function's docstring for which upstream fact it's standing in for.

See batch_scripts/ for runnable examples.

Known AoE2ScenarioParser gotcha, fixed at the load path for units (phase
3.5a's stage 0: descape/scenario_io.py's _load_map_and_units() now calls
library_compat.depoison() unconditionally before every load, not only before
a Triggers parse). A script that processes many files in one process can
still hit the *reading* half of this for units: descape/unit_model.py's own
module docstring documents that there is no parse_units()-style re-depoison
hook the way parse_triggers() has one, so reading a unit's
caption_string_id/caption_string on document A after opening document B in
the same process can still raise UnsupportedAttributeError if B's version
doesn't support those fields (set_caption() depoisons before it writes, so
only the read is exposed). A script that reads captions back across
multiple open documents should process each file in its own subprocess, the
same advice this paragraph used to give for the write side before stage 0
fixed it.
"""

from __future__ import annotations

import contextlib
import random

from AoE2ScenarioParser.datasets.buildings import BuildingInfo
from AoE2ScenarioParser.objects.data_objects.terrain_tile import TerrainTile
from AoE2ScenarioParser.objects.data_objects.unit import Unit

from descape import asset_source, game_dataset, id_map, legacy_content, legacy_convert, object_catalog
from descape.elevation_tools import set_tile_elevation
from descape.iso_geometry import MAX_ELEVATION
from descape.legacy_convert import ConversionReport
from descape.scenario_io import LoadedScenario, load_map_and_units
from descape.scenario_resize import Anchor, ResizeResult, resize_scenario
from descape.scenario_write import write_scenario
from descape.terrain_palette import known_terrain_name
from descape.unit_model import UnitEditModel  # re-exported too, see below

# Re-exported under this module so a batch script only needs `from descape
# import batch_api` and never has to know which of scenario_io/scenario_write/
# unit_model actually implements load/save/unit editing.
#
# IMPORTANT: save() (scenario_write.write_scenario) always writes Map
# terrain. Units only persist when edited *through* a UnitEditModel and that
# model is passed to save(units=...); mutating a Unit object directly (its
# `player`, x/y, rotation, ...) and calling save() with no model still
# silently drops the edit, on purpose -- that containment is what makes a
# script's ad-hoc inspection of buildings_of()/tile_under()'s returned Unit
# objects safe by default. To make a unit edit persist:
#
#     units = batch_api.UnitEditModel(scenario)
#     units.set_position(unit, new_x, new_y, unit.z)   # or reassign()/add()/remove()
#     units.set_status(unit, 0)         # Unit State: 0 Foundation, 2 Alive, 7 Remove, ...
#     units.set_capture_flag(unit, 1)   # Capture Flag: -1 Default, 1 Convert Once, ...
#     units.set_caption(unit, "Gate guard")   # the unit's caption text (GH #283)
#     batch_api.save(scenario, out_path, units=units)
#
# set_status() and set_capture_flag() (GH #186) take the raw stored value;
# descape/unit_fields.py lists the labelled ones. A bare `unit.status = 0` or
# `unit.capture_flag = 1` on a tracked unit, like any other direct mutation,
# is not saved: dropped while the model has no edits, else the next save or
# undo raises (UnitEditModel._check_states()), and
# set_capture_flag() raises on a scenario saved before version 1.59, which
# has no such field; set_caption() likewise before 1.55, and on a NUL or
# text over 32767 UTF-8 bytes.
#
# UnitEditModel is not memoized per scenario here -- construct one explicitly
# per script, the same way a TriggerEditModel or OptionsEditModel would be. A
# hidden per-scenario cache is exactly the kind of process-global state
# descape/library_compat.py exists to route around; see this module's own
# docstring above for the read-side gotcha that still applies across
# multiple open documents in one process.
#
# Keep to one UnitEditModel per scenario. A second model on the same scenario
# goes stale once the other moves, adds or removes a unit, and the render's
# own-tile index then raises RuntimeError rather than draw from it.
save = write_scenario


def load(path, **kwargs) -> LoadedScenario:
    """load_map_and_units() (its keyword options pass through), then the file's game
    data made active (GH #67, game_dataset.file_game()), so names, footprints and
    is_building() read Return of Rome's for a RoR file. A 1999 or HD Edition file's derived root
    (legacy_content.recipe()) is built first when its install is set; a failed build leaves it its stand-in's.
    An Age of Empires 1.15 file shown with Return of Rome's data (its own install unset), and an
    .aoescn file, have Return of Rome's consts, through descape/id_map.py; with other data, their
    stored AoE1 ones."""
    loaded = load_map_and_units(path, **kwargs)
    _activate(loaded)
    return loaded


def _activate(loaded) -> None:
    game = game_dataset.file_game(loaded)
    if game.derived_root and game_dataset.install_root(game) is None:
        with contextlib.suppress(legacy_content.RootBuildError):
            legacy_content.recipe(game.install).ensure_root(game_dataset.install_folder(game.install))
        asset_source.clear_install_caches(None)  # the built root, or the failure configured() now reads
        game = game_dataset.file_game(loaded)
    game_dataset.set_active(game.id)
    id_map.sync(loaded, game)

# IMPORTANT: any new elevation-writing helper added to this module must go
# through set_tile_elevation() above, never assign a tile's `elevation`
# directly. Skipping it can produce an illegal seam that crashes AoE2:DE on
# load, not just render wrong (see scenario_write._patch_terrain_block's own
# note).

# Every unit_const that's a building, per AoE2ScenarioParser's own
# BuildingInfo dataset -- Unit itself carries no is-this-a-building flag,
# just the raw unit_const int, so this is the one place that fact lives.
_BUILDING_IDS: frozenset[int] = frozenset(b.ID for b in BuildingInfo)

_ORTHOGONAL_OFFSETS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
_DIAGONAL_OFFSETS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def is_building(unit: Unit) -> bool:
    """True if unit's unit_const identifies a building, not a regular unit/hero/other.
    Under a game without library enums (Return of Rome) its own .dat row decides (GH #67)."""
    if not game_dataset.game().library_enums:
        return object_catalog.is_building(unit.unit_const)
    return unit.unit_const in _BUILDING_IDS


def buildings_of(scenario: LoadedScenario, player: int) -> list[Unit]:
    """All of player's placed buildings (see is_building)."""
    return [u for u in scenario.unit_manager.get_player_units(player) if is_building(u)]


def tile_under(scenario: LoadedScenario, unit: Unit) -> TerrainTile | None:
    """The terrain tile unit currently stands on. None if unit.tile falls
    outside the map (get_tile_safe) -- a batch script shouldn't crash on a
    unit some other edit left out of bounds."""
    t = unit.tile
    return scenario.map_manager.get_tile_safe(t.x, t.y)


def neighbors(scenario: LoadedScenario, x: int, y: int, diagonal: bool = False) -> list[TerrainTile]:
    """The (up to) 4 orthogonally adjacent tiles, or 8 with diagonal=True.
    Tiles that fall off the map edge are silently omitted rather than
    raising -- MapManager itself has no neighbor-lookup helper at all."""
    offsets = _ORTHOGONAL_OFFSETS + _DIAGONAL_OFFSETS if diagonal else _ORTHOGONAL_OFFSETS
    mm = scenario.map_manager
    result = []
    for dx, dy in offsets:
        tile = mm.get_tile_safe(x + dx, y + dy)
        if tile is not None:
            result.append(tile)
    return result


def is_water(terrain_id: int) -> bool:
    """True for any water or shallows-family terrain (open water, all
    WATER_* variants, SHALLOWS/SWAMP_SHALLOWS/etc). Keyword match against
    TerrainId's own enum name (or, for a .dat-only id like 131, the
    enum-style name terrain_palette derives from its .dat code; any other id
    raises ValueError) -- the same approach descape/terrain_palette.py
    uses for color classification, since AoE2ScenarioParser has no semantic
    terrain-family dataset of its own. "SHALLOW" has to be checked
    separately from "WATER": confirmed directly against the live TerrainId
    enum that terrain names like SHALLOWS/SHALLOWS_AZURE/SWAMP_SHALLOWS
    contain "SHALLOW" but not "WATER" -- they're a distinct naming family,
    not a WATER_* variant, even though they're ship-navigable water for
    gameplay purposes same as any other water tile. Deliberately excludes
    ICE/ICE_NAVIGABLE/BEACH_ICE:
    despite being frozen water, AoE2 treats ice as walkable solid ground for
    land units, not water, so a "borders water" bulk edit shouldn't treat it
    as one.

    Deliberately NOT unified with descape/terrain_classes.py's
    is_water_family(), which answers the same-sounding question from the
    game's own .dat table instead. The two disagree on exactly eight ids
    (26, 28, 55, 63-67), and tests/test_terrain_classes.py pins that set --
    switching this function to the table would flip ICE_NAVIGABLE,
    WATER_2D_BRIDGE, FOREST_MANGROVE and the five rice-farm terrains, which
    is a behaviour change to a published API whose own assertions are pinned
    in tools/verify_batch_api.py and tests/migration_manifest.py."""
    name = known_terrain_name(terrain_id)
    return "WATER" in name or "SHALLOW" in name


def raise_elevation_under(scenario: LoadedScenario, unit: Unit, amount: int = 1) -> bool:
    """Raises (or lowers, for a negative amount) the elevation of the tile
    `unit` stands on, propagating to neighbors the same way the Elevate tool
    does (elevation_tools.set_tile_elevation). Result is clamped to
    [0, MAX_ELEVATION] -- the same clamp the viewer's Elevate tool applies;
    going negative crashes scenario_write.py's raw byte patch at save time,
    and going above MAX_ELEVATION breaks the Stepped-mode renderer's
    fixed-range canvas sizing. Returns False (no-op) if unit's tile is
    off-map.

    Reads the tile's CURRENT elevation at call time -- calling this in a
    loop over many units whose tiles are shared or adjacent will compound,
    since one call's neighbor propagation can shift a tile a previous call
    already touched before its own turn. Confirmed directly, not
    hypothetical: looping this over a real file's 156 same-player buildings
    left 30 of their tiles at +2 instead of +1. Use
    raise_elevation_under_many for a bulk edit across many units instead --
    it computes every tile's target from one pre-edit snapshot, so it's
    immune to processing order."""
    tile = tile_under(scenario, unit)
    if tile is None:
        return False
    new_elevation = max(0, min(MAX_ELEVATION, tile.elevation + amount))
    set_tile_elevation(scenario.map_manager, tile.x, tile.y, new_elevation)
    return True


def raise_elevation_under_many(scenario: LoadedScenario, units: list[Unit], amount: int = 1) -> int:
    """Like raise_elevation_under, but safe for many units at once when
    their tiles may be shared or adjacent -- which looping raise_elevation_under
    per unit is not (see its own docstring for the confirmed compounding
    bug this avoids). Every affected tile's target elevation is computed
    from a single pre-edit snapshot (deduping tiles shared by more than one
    unit first), then applied. Confirmed exact (zero deviation) across
    thousands of real adjacent building tiles in this repo's own example
    files: every unique tile's final elevation matched its pre-edit value +
    amount (clamped), regardless of processing order. Not a structural
    guarantee for arbitrary inputs, though -- it relies on the clamp
    compressing nearby differences rather than expanding them, and on the
    source terrain already being in-range; it's an empirically strong result
    on real scenario data, not a proof. Off-map units are silently skipped,
    same as raise_elevation_under. Returns the number of unique on-map tiles
    adjusted."""
    targets: dict[tuple[int, int], int] = {}
    for unit in units:
        tile = tile_under(scenario, unit)
        if tile is None:
            continue
        if tile.xy not in targets:
            targets[tile.xy] = max(0, min(MAX_ELEVATION, tile.elevation + amount))
    for (x, y), target_elevation in targets.items():
        set_tile_elevation(scenario.map_manager, x, y, target_elevation)
    return len(targets)


def resize_map(
    scenario: LoadedScenario,
    width: int,
    height: int,
    anchor: Anchor | str = Anchor.TOP_LEFT,
    *,
    units: UnitEditModel | None = None,
    triggers=None,
    options=None,
    messages=None,
) -> ResizeResult:
    """Grows or shrinks the map (descape/scenario_resize.py), with `anchor`
    an Anchor or its name ("BOTTOM_RIGHT"). Square-only for now. Pass every
    edit model holding edits you made first (the same four save() takes:
    units, triggers, options, messages), or those edits are left out; terrain
    edits are always carried. Returns a NEW document with them baked in;
    `scenario` is untouched. To keep it:

        result = batch_api.resize_map(scenario, 168, 168, "CENTER")
        batch_api.save(result.loaded, out_path, units=result.unit_edits,
                       triggers=result.trigger_edits)
    """
    if isinstance(anchor, str):
        anchor = Anchor[anchor.upper()]
    return resize_scenario(
        scenario, width, height, anchor, units=units, triggers=triggers, options=options, messages=messages
    )


def convert_legacy(path, *, seed: int | None = None) -> tuple[LoadedScenario, ConversionReport]:
    """A pre-DE .scn/.scx/.scx2 file as a NEW AoE2:DE document (GH #315),
    the way File > Convert to .aoe2scenario makes it, plus the report of what
    was rewritten or left out (report.lines()). The legacy file is only read.
    `seed` fixes the random tree and building variants. To keep it:

        loaded, report = batch_api.convert_legacy("old.scx")
        batch_api.save(loaded, "old.aoe2scenario")
    """
    legacy = load(path)
    loaded, report = legacy_convert.load_converted(legacy, rng=None if seed is None else random.Random(seed))
    _activate(loaded)
    return loaded, report


def set_terrain(tile: TerrainTile, terrain_id: int) -> None:
    """Sets tile's terrain_id and clears a stale `layer` (double-terrain
    blend) left over from whatever the tile used to be: both the game and
    render.py's terrain blending draw `layer` over terrain_id, so a stale
    one would keep showing the old terrain (same fix the viewer's Draw tool
    applies per-click)."""
    tile.terrain_id = terrain_id
    tile.layer = -1


def set_layer(tile: TerrainTile, terrain_id: int | None) -> None:
    """Sets tile's layered terrain (`layer`, the second terrain drawn over
    terrain_id) and leaves terrain_id alone. None removes it. An id equal to
    the tile's own terrain_id also removes it: a layer matching its base
    draws as none and no real file stores one. Raises ValueError, writing
    nothing, for an id outside 0..255.

    Call it after set_terrain(), which still clears the layer. A file whose
    terrain has no layer field (LoadedScenario.terrain_has_layer False)
    never saves the value; this takes a tile, so it cannot check that."""
    if terrain_id is None:
        tile.layer = -1
        return
    if not 0 <= terrain_id <= 255:
        raise ValueError(f"layer terrain id {terrain_id} is outside 0..255")
    tile.layer = -1 if terrain_id == tile.terrain_id else terrain_id
