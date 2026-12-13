"""Verifies descape/scenario_new.py: the byte-splice that generates a blank
N x N .aoe2scenario map from the shipped 120x120 donor, for File > New Map…'s
dialog and the file_new_default keybind.

The centerpiece is test_generated_matches_real_game_export: a 120->120
self-test is identity by construction (splicing the donor's own size back in
touches nothing), which catches only a length error in the splice, not an
offset error -- the same non-discriminating shape tools/strip_units.py's own
no-op self-test has (see that module's docstring). What actually discriminates
a correct splice from a subtly wrong one is reproducing real game output the
donor never saw: tests/fixtures/real_blank_{240x240,480x480}.aoe2scenario are
real AoE2:DE exports (moved from descape/templates/, see scenario_io.py's
BLANK_TEMPLATE_SIZES comment) that this module's splice reproduces
byte-for-byte modulo exactly one deliberately-inherited field: header and
decompressed body on any zlib, the compressed bytes too on stock zlib.

Those two exports are 1.58 files, so that one test splices the 1.58 donor,
tests/fixtures/blank_120x120_v158.aoe2scenario: the real export the shipped
template was until 1.59, and the file tools/gen_blank_template.py now
generates the shipped 1.59 template from. Every other test here runs on the
shipped donor. tests/test_blank_template.py holds the 1.59 comparison, the
shipped template against a blank map saved by the 1.59 game editor.

These two fixtures are byte oracles, not regenerable assets. Regenerating them
from the donor via this same generator would make the comparison a tautology
and silently stop testing anything -- never do that; re-export from the real
game only.
"""

from __future__ import annotations

import dataclasses
import functools
import struct
from pathlib import Path

import pytest

from descape import game_dataset, player_fields
from descape.scenario_io import (
    BLANK_ROR_TEMPLATE_PATH,
    BLANK_TEMPLATE_PATH,
    TERRAIN_STRUCT_SIZE,
    load_map_and_units,
)
from descape.scenario_new import (
    BLANK_TERRAIN_STRUCT,
    MAX_MAP_TILES,
    MIN_MAP_TILES,
    STANDARD_MAP_SIZES,
    BlankFillError,
    BlankGenerationError,
    MapSizeError,
    blank_body,
    blank_scenario_bytes,
    blank_template_path_for,
    blank_terrain_struct,
    load_blank_scenario,
    validate_map_size,
    validate_tiles,
)
from descape.scenario_write import _compress_bytes
from testkit.zlib_runtime import BYTES_DIFFER, NOT_STOCK_REASON, STOCK_ZLIB

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REAL_ORACLE_PATHS = {240: FIXTURES / "real_blank_240x240.aoe2scenario", 480: FIXTURES / "real_blank_480x480.aoe2scenario"}
V158_DONOR_PATH = FIXTURES / "blank_120x120_v158.aoe2scenario"

DONOR_FILENAME_FIELD = b"blank120.aoe2scenario"


@pytest.fixture(scope="module")
def donor():
    return load_map_and_units(BLANK_TEMPLATE_PATH)


@pytest.fixture(scope="module")
def v158_donor():
    """The real 1.58 export, for the one test whose oracles are 1.58 exports."""
    return load_map_and_units(V158_DONOR_PATH)


def test_generate_120_is_byte_identity_with_donor(donor) -> None:
    """Identity by construction -- splicing the donor's own size back in
    changes nothing, so this only proves the splice doesn't corrupt the
    trivial case. See module docstring for why this alone isn't enough."""
    assert blank_body(donor, 120) == donor.decompressed_body


def _patched_blank_body(donor, oracle_body: bytes, tiles: int) -> bytes:
    """The generated body with the oracle's DataHeader.filename spliced in."""
    generated = blank_body(donor, tiles)
    # DataHeader.filename is the one field the splice deliberately never
    # touches (see scenario_new.py's module docstring: it's length-prefixed
    # and terminates DataHeader, so rewriting it would shift every offset
    # after it). Locate it by content rather than a hardcoded offset, so this
    # test stays meaningful if the donor is ever legitimately re-exported.
    i = donor.decompressed_body.index(DONOR_FILENAME_FIELD)
    n = len(DONOR_FILENAME_FIELD)
    oracle_field = oracle_body[i : i + n]
    assert oracle_field == f"blank{tiles}.aoe2scenario".encode()
    return generated[:i] + oracle_field + generated[i + n :]


@functools.cache
def _real_oracle(tiles: int):
    return load_map_and_units(REAL_ORACLE_PATHS[tiles])


@pytest.fixture(autouse=True, scope="module")
def _drop_real_oracles():
    # The 480 oracle alone is ~460k objects: kept for the session, every later full collect walks it.
    yield
    _real_oracle.cache_clear()


def _expected_header(donor, oracle) -> bytes:
    """The donor's header with the oracle's byte 12 (timestamp_of_last_save)."""
    return donor.header_bytes[:12] + oracle.header_bytes[12:13] + donor.header_bytes[13:]


@pytest.mark.parametrize("tiles", sorted(REAL_ORACLE_PATHS))
def test_generated_matches_real_game_export(v158_donor, tiles: int) -> None:
    donor = v158_donor  # the real exports are 1.58, so the shipped 1.59 donor cannot reproduce them
    oracle = _real_oracle(tiles)
    # The load-bearing assertion: our generated bytes, plus the one field we
    # deliberately inherit, are exactly what AoE2:DE itself wrote.
    assert _patched_blank_body(donor, oracle.decompressed_body, tiles) == oracle.decompressed_body
    assert _expected_header(donor, oracle) == oracle.header_bytes


@pytest.mark.skipif(not STOCK_ZLIB, reason=NOT_STOCK_REASON)
@pytest.mark.parametrize("tiles", sorted(REAL_ORACLE_PATHS))
def test_generated_matches_real_game_export_byte_identical(v158_donor, tiles: int) -> None:
    """Bonus check only. Real, but fragile in a different way: it depends on
    this machine's zlib producing byte-identical raw-deflate output to the
    game's own compressor on this input. A future zlib bump could break it with
    no code change; it must never be the thing that reads as a splice bug if it
    fails while test_generated_matches_real_game_export passes."""
    donor, oracle = v158_donor, _real_oracle(tiles)
    patched = _patched_blank_body(donor, oracle.decompressed_body, tiles)
    expected = REAL_ORACLE_PATHS[tiles].read_bytes()
    assert _expected_header(donor, oracle) + _compress_bytes(patched) == expected, BYTES_DIFFER


@pytest.mark.parametrize("tiles", (120, 137, 144, 168, 200, 220, 240))
def test_generated_sizes_load_blank_and_square(tiles: int) -> None:
    """Full reload through the real loader for a representative sample.
    137 is deliberately odd, not a multiple of 8 (220 in the real corpus
    already proves the game tolerates that shape). 480 is checked structurally
    in test_generated_480_structurally_without_a_full_reload instead of here
    -- a full reload of a 480 body alone takes ~5s, and this parametrization
    should stay cheap. Do not extend this tuple to "complete" it without
    re-checking that cost. 144, 200 and 220 are the remaining New Map sizes
    under 480 in STANDARD_MAP_SIZES (GH #94), and cost about 3.7s together,
    measured 2026-09-24."""
    scenario = load_blank_scenario(tiles)
    mm = scenario.map_manager
    assert mm.map_width == mm.map_height == tiles
    assert scenario.map_is_square
    assert scenario.terrain_write_supported
    assert scenario.units_write_supported
    assert sum(len(units) for units in scenario.unit_manager.units) == 0
    assert all(t.terrain_id == 0 and t.elevation == 0 and t.layer == -1 for t in mm.terrain)


def test_generated_480_structurally_without_a_full_reload(donor) -> None:
    body = blank_body(donor, 480)
    off = donor.terrain_block_offset
    assert struct.unpack_from("<ii", body, off - 8) == (480, 480)
    terrain = body[off : off + TERRAIN_STRUCT_SIZE * 480 * 480]
    assert len(terrain) == TERRAIN_STRUCT_SIZE * 480 * 480
    assert terrain == BLANK_TERRAIN_STRUCT * (480 * 480)


def test_generated_bytes_survive_a_disk_round_trip(tmp_path) -> None:
    data = blank_scenario_bytes(168)
    out = tmp_path / "new_168.aoe2scenario"
    out.write_bytes(data)

    reloaded = load_map_and_units(out)
    assert reloaded.map_manager.map_width == reloaded.map_manager.map_height == 168
    assert reloaded.terrain_write_supported


def test_everything_outside_map_size_and_terrain_is_carried_verbatim(donor) -> None:
    off = donor.terrain_block_offset
    old_w, old_h = donor.map_manager.map_width, donor.map_manager.map_height
    old_end = off + TERRAIN_STRUCT_SIZE * old_w * old_h

    generated = blank_body(donor, 200)
    new_end = (off - 8) + 8 + TERRAIN_STRUCT_SIZE * 200 * 200

    assert generated[: off - 8] == donor.decompressed_body[: off - 8]
    assert generated[new_end:] == donor.decompressed_body[old_end:]


@pytest.mark.parametrize(("w", "h"), ((120, 168), (168, 120)))
def test_non_square_body_has_both_axes_in_its_size_pair_and_block(donor, w: int, h: int) -> None:
    """The splice itself for a W x H map (TASK-032 Phase 0): the size pair is
    (w, h) in that order, the block is w*h blank structs, and both sides of
    it are the donor's verbatim. A width-only bug fails one orientation."""
    off = donor.terrain_block_offset
    old_end = off + TERRAIN_STRUCT_SIZE * 120 * 120
    body = blank_body(donor, w, h)
    assert struct.unpack_from("<ii", body, off - 8) == (w, h)
    end = off + TERRAIN_STRUCT_SIZE * w * h
    assert body[off:end] == BLANK_TERRAIN_STRUCT * (w * h)
    assert body[: off - 8] == donor.decompressed_body[: off - 8]
    assert body[end:] == donor.decompressed_body[old_end:]


def test_square_default_height_matches_explicit_height(donor) -> None:
    assert blank_body(donor, 168) == blank_body(donor, 168, 168)


def test_validate_map_size_bounds_each_axis() -> None:
    assert validate_map_size(120, 168) == (120, 168)
    assert validate_map_size(144) == (144, 144)
    assert validate_tiles(144) == 144
    for bad in ((120, MAX_MAP_TILES + 1), (MIN_MAP_TILES - 1, 120), (120, 168.0), (True, 120)):
        with pytest.raises(MapSizeError):
            validate_map_size(*bad)


@pytest.mark.parametrize("tiles", (MAX_MAP_TILES + 1, MIN_MAP_TILES - 1, 0, -1))
def test_rejects_sizes_outside_bounds(donor, tiles: int) -> None:
    with pytest.raises(MapSizeError):
        validate_tiles(tiles)
    with pytest.raises(MapSizeError):
        blank_body(donor, tiles)


def test_rejects_non_int_size(donor) -> None:
    with pytest.raises(MapSizeError):
        validate_tiles(168.0)
    with pytest.raises(MapSizeError):
        validate_tiles(True)


def test_min_map_tiles_loads_blank_and_square(donor) -> None:
    """MIN_MAP_TILES is the game's floor, measured in AoE2:DE (GH #162):
    the splice is sound at that boundary too."""
    scenario = load_blank_scenario(MIN_MAP_TILES, donor)
    mm = scenario.map_manager
    assert mm.map_width == mm.map_height == MIN_MAP_TILES
    assert scenario.map_is_square
    assert scenario.terrain_write_supported
    assert all(t.terrain_id == 0 and t.elevation == 0 and t.layer == -1 for t in mm.terrain)


def test_min_tiles_override_lowers_the_floor_for_probe_tools_only(donor) -> None:
    """The probe tools' keyword generates and reloads a map below the
    floor; without it the floor still refuses."""
    import random

    scenario = load_blank_scenario(8, donor, min_tiles=8)
    mm = scenario.map_manager
    assert mm.map_width == mm.map_height == 8
    assert scenario.terrain_write_supported
    planted = load_blank_scenario(16, donor, terrain_id=FOREST_OAK, trees=True, rng=random.Random(0), min_tiles=16)
    assert planted.map_manager.map_width == 16 and planted.unit_manager.units[0]
    with pytest.raises(MapSizeError):
        blank_body(donor, 7, min_tiles=8)
    with pytest.raises(MapSizeError):
        blank_body(donor, MIN_MAP_TILES - 1)


def test_blank_terrain_struct_replaces_only_terrain_and_elevation() -> None:
    assert blank_terrain_struct() == BLANK_TERRAIN_STRUCT
    assert blank_terrain_struct(2, 3) == bytes((2, 3)) + BLANK_TERRAIN_STRUCT[2:]
    assert blank_terrain_struct(255, 15) == bytes((255, 15)) + BLANK_TERRAIN_STRUCT[2:]


@pytest.mark.parametrize(
    ("terrain_id", "elevation"), ((0, -1), (0, 16), (256, 0), (-1, 0), (True, 0), (0, 1.0))
)
def test_blank_fill_out_of_range_raises(donor, terrain_id, elevation) -> None:
    with pytest.raises(BlankFillError):
        blank_terrain_struct(terrain_id, elevation)
    with pytest.raises(BlankFillError):
        blank_body(donor, 144, terrain_id=terrain_id, elevation=elevation)


def test_terrain_and_elevation_fill_changes_only_the_terrain_block(donor) -> None:
    off = donor.terrain_block_offset
    end = off + TERRAIN_STRUCT_SIZE * 144 * 144
    default = blank_body(donor, 144)
    filled = blank_body(donor, 144, terrain_id=2, elevation=3)
    assert len(filled) == len(default)
    assert filled[off:end] == (bytes((2, 3)) + BLANK_TERRAIN_STRUCT[2:]) * (144 * 144)
    assert filled[:off] == default[:off]
    assert filled[end:] == default[end:]


def test_default_fill_is_byte_identical_to_explicit_zero(donor) -> None:
    assert blank_body(donor, 168) == blank_body(donor, 168, terrain_id=0, elevation=0)
    assert blank_scenario_bytes(168, donor) == blank_scenario_bytes(168, donor, terrain_id=0, elevation=0)


def test_filled_map_reloads_with_every_tile_set(donor) -> None:
    scenario = load_blank_scenario(144, donor, terrain_id=2, elevation=3)
    mm = scenario.map_manager
    assert mm.map_width == mm.map_height == 144
    assert scenario.terrain_write_supported
    assert all(t.terrain_id == 2 and t.elevation == 3 and t.layer == -1 for t in mm.terrain)


@pytest.fixture(scope="module")
def ror_donor():
    return load_map_and_units(BLANK_ROR_TEMPLATE_PATH)


def _camera_values(scenario) -> list[float]:
    return [float(field.value) for field in player_fields.camera_fields(scenario)]


def test_ror_donor_is_a_blank_unit_free_ror_map(ror_donor) -> None:
    """The preconditions blank_body() and File > New Map… rely on, for the
    Return of Rome donor saved by the 1.59 RoR editor (GH #243)."""
    mm = ror_donor.map_manager
    assert game_dataset.from_variant(ror_donor.game_variant) == game_dataset.ROR
    assert ror_donor.scenario_version == "1.59"
    assert mm.map_width == mm.map_height == 120
    assert ror_donor.map_is_square
    assert ror_donor.terrain_write_supported
    assert all(t.terrain_id == 0 and t.elevation == 0 and t.layer == -1 for t in mm.terrain)
    assert sum(len(units) for units in ror_donor.unit_manager.units) == 0
    assert player_fields.camera_fields(ror_donor) is not None
    # The creator name every generated RoR map inherits: DEscape, not the saving player's.
    assert b"\x08\x00\x00\x00DEscape\x00" in ror_donor.header_bytes


def test_blank_template_path_for_picks_the_game_donor() -> None:
    assert blank_template_path_for(game_dataset.ROR) == BLANK_ROR_TEMPLATE_PATH
    assert blank_template_path_for(game_dataset.AOE2) == BLANK_TEMPLATE_PATH


def test_ror_fill_reloads_as_ror_with_every_tile_set() -> None:
    scenario = load_blank_scenario(144, terrain_id=2, elevation=3, game_data=game_dataset.ROR)
    mm = scenario.map_manager
    assert game_dataset.from_variant(scenario.game_variant) == game_dataset.ROR
    assert mm.map_width == mm.map_height == 144
    assert all(t.terrain_id == 2 and t.elevation == 3 and t.layer == -1 for t in mm.terrain)


def test_ror_donor_camera_past_a_small_map_is_clamped_onto_it(ror_donor) -> None:
    """The RoR donor has a camera at y 90.2, clamped on any map of 91 tiles or fewer; at
    MIN_MAP_TILES every camera ends inside the map, and the unset -1s stay."""
    assert max(_camera_values(ror_donor)) > MIN_MAP_TILES - 1
    small = load_blank_scenario(MIN_MAP_TILES, ror_donor)
    values = _camera_values(small)
    assert max(values) <= MIN_MAP_TILES - 1
    assert values.count(-1.0) == _camera_values(ror_donor).count(-1.0)
    assert _camera_values(load_blank_scenario(144, ror_donor)) == _camera_values(ror_donor)


def test_aoe2_donor_cameras_need_no_clamp_from_61_tiles(donor) -> None:
    assert max(_camera_values(donor)) <= 60
    assert blank_body(donor, 61)[: donor.terrain_block_offset - 8] == (
        donor.decompressed_body[: donor.terrain_block_offset - 8]
    )


def test_aoe2_donor_cameras_are_clamped_onto_a_floor_sized_map(donor) -> None:
    """Under 61 tiles the AoE2 donor's (60, 60) cameras land past the last tile."""
    assert max(_camera_values(donor)) > MIN_MAP_TILES - 1
    small = load_blank_scenario(MIN_MAP_TILES, donor)
    values = _camera_values(small)
    assert max(values) <= MIN_MAP_TILES - 1
    assert values.count(-1.0) == _camera_values(donor).count(-1.0)


def test_refuses_unverified_donor(donor) -> None:
    unsupported = dataclasses.replace(donor, terrain_write_supported=False, terrain_block_offset=-1)
    with pytest.raises(BlankGenerationError):
        blank_body(unsupported, 168)


def test_refuses_donor_whose_size_field_disagrees(donor) -> None:
    off = donor.terrain_block_offset
    corrupted_body = bytearray(donor.decompressed_body)
    struct.pack_into("<i", corrupted_body, off - 8, 121)  # was 120
    corrupted = dataclasses.replace(donor, decompressed_body=bytes(corrupted_body))
    with pytest.raises(BlankGenerationError):
        blank_body(corrupted, 168)


FOREST_OAK = 10  # density 1000: a tree on every tile
FOREST_BUSH = 89  # 1053 at density 1000 in AoE2, 900 in Return of Rome


def _gaia_and_others(scenario) -> tuple[list, int]:
    units = scenario.unit_manager.units
    return list(units[0]), sum(len(player_units) for player_units in units[1:])


def test_the_defaults_plant_nothing_even_on_a_forest(donor) -> None:
    bare = blank_scenario_bytes(120, donor, terrain_id=FOREST_OAK)
    assert bare == blank_scenario_bytes(120, donor, terrain_id=FOREST_OAK, trees=False, doodads=False)
    assert sum(len(units) for units in load_blank_scenario(120, donor, terrain_id=FOREST_OAK).unit_manager.units) == 0


def test_a_kind_the_terrain_cannot_place_gives_the_bare_bytes(donor) -> None:
    """Forest Oak carries no eye candy, so Eye candy alone plants nothing."""
    bare = blank_scenario_bytes(144, donor, terrain_id=FOREST_OAK)
    assert blank_scenario_bytes(144, donor, terrain_id=FOREST_OAK, trees=False, doodads=True) == bare


def test_a_forest_map_reloads_with_a_gaia_tree_on_every_tile(donor) -> None:
    import random

    from descape import terrain_units, unit_rotation

    scenario = load_blank_scenario(120, donor, terrain_id=FOREST_OAK, trees=True, rng=random.Random(0))
    assert scenario.units_write_supported and scenario.terrain_write_supported
    assert all(t.terrain_id == FOREST_OAK for t in scenario.map_manager.terrain)
    gaia, others = _gaia_and_others(scenario)
    assert others == 0
    assert len(gaia) == 120 * 120
    assert sorted((int(u.x), int(u.y)) for u in gaia) == [(x, y) for x in range(120) for y in range(120)]
    assert {u.unit_const for u in gaia} <= terrain_units.TREE_CONSTS
    for unit in gaia:
        assert unit.rotation == float(unit.initial_animation_frame)
        assert 0 <= unit.initial_animation_frame < unit_rotation.angle_count_for(unit.unit_const)
    assert len({u.reference_id for u in gaia}) == len(gaia)


def test_a_return_of_rome_forest_plants_with_return_of_rome_tables_and_switches_back() -> None:
    """Forest Bush's 1053 is density 900 in Return of Rome, so about one tile
    in ten stays empty there, where AoE2's table fills every tile."""
    import random

    from descape import terrain_units

    planted = load_blank_scenario(
        120, terrain_id=FOREST_BUSH, trees=True, game_data=game_dataset.ROR, rng=random.Random(4)
    )
    assert game_dataset.active() == game_dataset.AOE2
    assert game_dataset.from_variant(planted.game_variant) == game_dataset.ROR
    with game_dataset.activated(game_dataset.ROR):
        expected = terrain_units.plan_fill(120, 120, FOREST_BUSH, trees=True, doodads=False, rng=random.Random(4))
    gaia, _others = _gaia_and_others(planted)
    assert [(u.x, u.y, u.unit_const, u.initial_animation_frame) for u in gaia] == [
        (s.x, s.y, s.unit_const, s.initial_animation_frame) for s in expected
    ]
    assert len(gaia) < 120 * 120


@pytest.mark.parametrize("where", ("model", "write"))
def test_a_planting_failure_is_a_blank_generation_error(donor, monkeypatch, where) -> None:
    from descape import scenario_new
    from descape.scenario_write import WriteBlockedError
    from descape.unit_model import UnitEditsUnavailableError

    def refuse(*args, **kwargs):
        raise (UnitEditsUnavailableError if where == "model" else WriteBlockedError)("refused")

    monkeypatch.setattr(scenario_new, "UnitEditModel" if where == "model" else "build_patched_body", refuse)
    with pytest.raises(BlankGenerationError, match="refused"):
        blank_scenario_bytes(120, terrain_id=FOREST_OAK, trees=True, game_data=game_dataset.ROR)
    assert game_dataset.active() == game_dataset.AOE2


def test_standard_map_sizes_matches_real_corpus() -> None:
    """Pins the empirical size list this whole feature is built on: every
    real campaign scenario in examples/ uses exactly one of these seven
    sizes. If this ever needs to change, it should be a deliberate,
    evidenced edit to STANDARD_MAP_SIZES, not a silent drift."""
    assert STANDARD_MAP_SIZES == (120, 144, 168, 200, 220, 240, 480)


def test_map_size_precedes_terrain_block_in_every_corpus_file(scenario_path) -> None:
    """The generic form of the splice's core structural assumption: that the
    raw (map_width, map_height) s32 pair sits at terrain_block_offset - 8 in
    every real file, not just the three templates this module was designed
    against. Confirmed passing on the full examples/ corpus (scenario
    versions 1.37-1.59) -- this is what would catch a future DE scenario
    version reordering Map's tail fields."""
    scenario = load_map_and_units(scenario_path)
    if not scenario.terrain_write_supported:
        pytest.skip(f"{scenario_path.name}: terrain block failed load-time verification")
    off = scenario.terrain_block_offset
    w, h = scenario.map_manager.map_width, scenario.map_manager.map_height
    assert struct.unpack_from("<ii", scenario.decompressed_body, off - 8) == (w, h)
