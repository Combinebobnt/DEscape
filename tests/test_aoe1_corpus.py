"""Every Age of Empires (1997) / Rise of Rome scenario in an install (TASK-515):
the loose scenario/*.scx files and every scenario embedded in campaign/*.cpn
and *.cpx load, and their map and units equal an independent hand-walk of
the 1.15 layout written out below, not read from the structure. Then the
game's own tables and art against the same files: the wall shapes, the cliff
frames and the terrain textures. Skips without --aoe1-dir."""

from __future__ import annotations

import json
import struct
import zlib
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from descape import (
    aoe1_content,
    asset_source,
    game_dataset,
    games,
    legacy_content,
    scenario_format,
    scenario_io,
    sprite_art,
    terrain_palette,
    unit_sprites,
)

import conftest

pytestmark = pytest.mark.corpus

_SEPARATOR = struct.pack("<I", 0xFFFFFF9D)
_CAMPAIGN_ENTRY = struct.Struct("<ii255s257s")  # size, offset, name, file name
_UNIT = struct.Struct("<fffiHBf")  # x, y, z, reference_id, const, status, rotation: 23 bytes


def campaign_scenarios(raw: bytes) -> list[tuple[str, bytes]]:
    """(file name, bytes) of each scenario a .cpn/.cpx holds: char[4] version,
    char[256] name, i32 count, then one 520-byte entry per scenario."""
    (count,) = struct.unpack_from("<i", raw, 260)
    out = []
    for i in range(count):
        size, offset, _name, file_name = _CAMPAIGN_ENTRY.unpack_from(raw, 264 + i * _CAMPAIGN_ENTRY.size)
        out.append((file_name.split(b"\x00")[0].decode("latin-1"), raw[offset : offset + size]))
    return out


def _scenarios(root: Path) -> list[tuple[str, bytes]]:
    found = [(p.name, p.read_bytes()) for p in sorted((root / "scenario").glob("*.scx"))]
    for campaign in sorted(p for p in (root / "campaign").glob("*") if p.suffix.lower() in (".cpn", ".cpx")):
        found += [(f"{campaign.name}/{name}", data) for name, data in campaign_scenarios(campaign.read_bytes())]
    return found


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "aoe1_file" not in metafunc.fixturenames:
        return
    option = metafunc.config.getoption("--aoe1-dir")
    files = _scenarios(Path(option)) if option else []
    if not files:
        metafunc.parametrize("aoe1_file", [pytest.param(None, marks=pytest.mark.skip(reason="no --aoe1-dir"))])
        return
    metafunc.parametrize("aoe1_file", files, ids=[name for name, _data in files])


def _hand_walk(raw: bytes) -> tuple[int, int, Counter, list[list[tuple[int, float, float]]]]:
    """(width, height, terrain multiset, per-section (const, x, y)) off the
    inflated body. Map starts past the fourth 0xFFFFFF9D separator after the
    AI files (PlayerDataTwo, GlobalVictory, Diplomacy, then Options' fixed
    339 u32s), as measured on the corpus 2026-11-23."""
    body = zlib.decompress(raw[8 + struct.unpack_from("<I", raw, 4)[0] :], -zlib.MAX_WBITS)
    resources = body.index(_SEPARATOR) + 4
    victory = resources + 16 * 16
    assert body[victory : victory + 4] == _SEPARATOR
    diplomacy_end = victory + 44 + 16 * 16 * 4 + 11520
    assert body[diplomacy_end : diplomacy_end + 4] == _SEPARATOR
    map_start = diplomacy_end + 4 + 64 + 339 * 4
    assert body[map_start : map_start + 4] == _SEPARATOR
    width, height = struct.unpack_from("<ii", body, map_start + 4)
    o = map_start + 12
    terrain = Counter(body[o : o + width * height * 3 : 3])
    o += width * height * 3
    (sections,) = struct.unpack_from("<I", body, o)
    o += 4 + 8 * 16
    units = []
    for _ in range(sections):
        (count,) = struct.unpack_from("<I", body, o)
        o += 4
        rows = []
        for _ in range(count):
            x, y, _z, _ref, const, _status, _rotation = _UNIT.unpack_from(body, o)
            rows.append((const, x, y))
            o += _UNIT.size
        units.append(rows)
    # PlayerDataThree follows (u32 9, then 8 records whose tail varies by victory version);
    # the test's trigger_tail == b"" check is what pins that the body ends there.
    assert body[o : o + 4] == struct.pack("<I", 9)
    return width, height, terrain, units


def test_an_aoe1_scenario_loads_and_matches_the_hand_walk(aoe1_file) -> None:
    name, raw = aoe1_file
    fmt = scenario_format.detect_format(raw)
    assert (fmt.data_version, fmt.game) == ("1.15", scenario_format.AOE1)
    loaded = scenario_io.load_map_and_units_from_bytes(raw, name)
    assert loaded.terrain_block_offset >= 0 and loaded.units_block_offset >= 0, "both byte walks verified"
    assert loaded.trigger_tail == b""
    width, height, terrain, units = _hand_walk(raw)
    mm = loaded.map_manager
    assert (mm.map_width, mm.map_height) == (width, height)
    assert Counter(t.terrain_id for t in mm.terrain) == terrain
    got = [[(u.unit_const, u.x, u.y) for u in player] for player in loaded.unit_manager.units]
    assert got == units
    assert all(u.initial_animation_frame == 0 and u.garrisoned_in_id == -1 for p in loaded.unit_manager.units for u in p)


def test_an_aoe1_scenario_shows_its_five_messages(aoe1_file) -> None:
    """No string-table ids in 1.15: the texts walk from the section start (Somin1 stores all five)."""
    from descape.messages_fields import present_fields, stored_text
    from descape.messages_model import MessagesEditModel

    name, raw = aoe1_file
    loaded = scenario_io.load_map_and_units_from_bytes(raw, name)
    assert loaded.messages_write_supported
    fields = present_fields(loaded._scenario.sections["Messages"].retriever_map)
    assert [s.field_id for s in fields] == ["instructions", "hints", "victory", "loss", "history"]
    model = MessagesEditModel(loaded)
    start, end = model.section_span()
    assert model.serialize() == loaded.decompressed_body[start:end]
    if name == "Somin1.scx":
        assert all(stored_text(loaded, s) for s in fields), "all five texts stored"


def test_an_aoe1_scenario_refuses_the_library_walk_by_name(aoe1_file) -> None:
    name, raw = aoe1_file
    with pytest.raises(scenario_io.UnsupportedStructureVersion, match="fast unit reader"):
        scenario_io.load_map_and_units_from_bytes(raw, name, fast_units=False)


# --- The game's own tables and art against the corpus (measured 2026-12-02) -----

WALLS = (72, 117, 155)
# Frame 0 is a run along x, 1 a run along y, 2 the block a lone wall, an end or a corner stores.
WALL_ALONG_X, WALL_ALONG_Y, WALL_BLOCK = 0, 1, 2
# Measured 99.5% (4,340 of 4,363 mid-run walls) and 94.4% (1,016 of 1,076 corners); the floors the test holds to.
WALL_RUN_FLOOR = 0.98
WALL_CORNER_FLOOR = 0.9
CLIFFS = range(264, 273)


@pytest.fixture(scope="module")
def aoe1_install(request) -> Path:
    option = request.config.getoption("--aoe1-dir")
    if not option:
        pytest.skip("no --aoe1-dir")
    return Path(option)


@pytest.fixture
def aoe1_units(aoe1_install):
    """Every corpus placement as (file, unit), read with the game's own tables active (no install needed for those)."""
    with game_dataset.activated(game_dataset.AOE1):
        yield [
            (name, unit)
            for name, raw in _scenarios(aoe1_install)
            for units in scenario_io.load_map_and_units_from_bytes(raw, name).unit_manager.units
            for unit in units
        ]


def test_aoe1_walls_store_one_of_three_shapes_and_a_lone_wall_the_block(aoe1_units) -> None:
    """Unlike the 1999 files, a 1.15 wall stores a real shape (docs/WRITE_RULES.md): the draw shows the stored
    index, with no neighbour rule. A wall between two walls on one axis stores that axis's run, any other the block."""
    by_file: dict[str, list] = {}
    for name, unit in aoe1_units:
        if unit.unit_const in WALLS:
            by_file.setdefault(name, []).append(unit)
    assert by_file, "no wall placement"
    lone = runs = runs_agree = corners = corners_block = 0
    for name, walls in by_file.items():
        tiles = {(int(u.x), int(u.y)) for u in walls}
        for unit in walls:
            entry = unit_sprites.graphic_map()[unit.unit_const]
            assert entry["rotation_is_variant"] and entry["variant_count"] == 3, unit.unit_const
            shape = unit_sprites.variant_index(unit.rotation, 3)
            x, y = int(unit.x), int(unit.y)
            along_x = ((x - 1, y) in tiles) + ((x + 1, y) in tiles)
            along_y = ((x, y - 1) in tiles) + ((x, y + 1) in tiles)
            if along_x + along_y <= 1:
                lone += 1
                assert shape == WALL_BLOCK, (name, unit.x, unit.y, unit.rotation)
            elif 0 in (along_x, along_y):
                runs += 1
                runs_agree += shape == (WALL_ALONG_X if along_x else WALL_ALONG_Y)
            else:
                corners += 1
                corners_block += shape == WALL_BLOCK
    assert lone and runs and corners
    assert runs_agree / runs >= WALL_RUN_FLOOR, f"{runs_agree}/{runs}"
    assert corners_block / corners >= WALL_CORNER_FLOOR, f"{corners_block}/{corners}"


def test_aoe1_cliffs_store_a_frame_their_art_really_holds(aoe1_install, aoe1_units) -> None:
    """A cliff's rotation is its frame, an integer. Its SLP pads the unused slots with 3 x 3 placeholders
    (tools/scan_sprite_reach.py's PLACEHOLDER_HOTSPOT), and no placement stores one of those."""
    scan = conftest.load_verify_module("scan_sprite_reach")
    root = aoe1_content.ensure_root(aoe1_install)
    assert root is not None, f"{aoe1_install} is not an install validate_install() accepts"
    art = sprite_art.FORMATS["slp"]
    with game_dataset.activated(game_dataset.AOE1):
        stems = {const: unit_sprites.graphic_map()[const]["file_name"] for const in CLIFFS}
        assert set(CLIFFS) <= unit_sprites.cliff_consts()
    folder = root / unit_sprites.GRAPHICS_SUBPATH
    frames = {const: art.load(folder / f"{stem}.slp", keep_data=False).frames for const, stem in stems.items()}
    assert any(scan.frame_reach(frame) is None for frame in frames[264]), "slp_283 pads with placeholders"
    seen = 0
    for name, unit in aoe1_units:
        if unit.unit_const not in frames:
            continue
        seen += 1
        index = round(unit.rotation)
        assert abs(unit.rotation - index) < 1e-6 and 0 <= index < len(frames[unit.unit_const]), (name, unit.rotation)
        assert scan.frame_reach(frames[unit.unit_const][index]) is not None, (name, unit.unit_const, index)
    assert seen, "no cliff placement"


def test_every_aoe1_terrain_texture_builds_from_the_install(aoe1_install) -> None:
    """Each texture the terrain table names is in the derived root, a square of whole 64 px tiles."""
    root = aoe1_content.ensure_root(aoe1_install)
    assert root is not None
    mapping = json.loads((games.AOE1.tables_dir / "terrain_texture_map.json").read_text(encoding="utf-8"))["mapping"]
    names = set(mapping.values())
    assert json.loads((root / legacy_content.META_NAME).read_text(encoding="utf-8"))["terrains"] == len(names)
    for name in sorted(names):
        with Image.open(root / asset_source.TERRAIN_TEXTURE_SUBPATH / name) as image:
            width, height = image.size
        assert width == height and width % aoe1_content.TILE_PX == 0 and width >= 2 * aoe1_content.TILE_PX, (name, width, height)


def test_aoe1_buildings_fill_their_footprints_at_the_arts_scale(aoe1_install) -> None:
    """The art is drawn for a 64 px tile, so at its entries' art_scale the widest 3 x 3 building spans its
    footprint and no square building is wider than its own (measured 2026-12-02: 0.42 to 1.01 of the
    footprint over 19; at scale 1.0 the widest would span two thirds)."""
    root = aoe1_content.ensure_root(aoe1_install)
    assert root is not None, f"{aoe1_install} is not an install validate_install() accepts"
    art = sprite_art.FORMATS["slp"]
    folder = root / unit_sprites.GRAPHICS_SUBPATH
    spans: dict[int, list[float]] = {}
    with game_dataset.activated(game_dataset.AOE1):
        entries = unit_sprites.graphic_map()
        for const, (tiles_x, tiles_y) in terrain_palette.BUILDING_TILE_SPANS.items():
            entry = entries.get(const)
            if entry is None or tiles_x != tiles_y or not (folder / f"{entry['file_name']}.slp").exists():
                continue
            frame = art.load(folder / f"{entry['file_name']}.slp", keep_data=False).frames[0]
            drawn = frame.width * unit_sprites._art_scale(entry)
            spans.setdefault(tiles_x, []).append(drawn / (tiles_x * unit_sprites.NATIVE_TILE_W))
    assert len(spans.get(3, ())) >= 10, sorted(spans)
    assert 0.95 <= max(spans[3]) <= 1.05, sorted(spans[3])
    assert all(span <= 1.05 for sizes in spans.values() for span in sizes), spans


SPREAD_FLOOR = 0.8


def test_aoe1_mapped_one_look_objects_draw_a_spread_under_return_of_rome(aoe1_install) -> None:
    """TASK-515.10 over the install's scenarios: every spread unit stores 0.0 and a one-frame AoE1 id, no unit
    with a nonzero stored rotation is spread, and each shown const draws most of the variants it could."""
    from descape import id_map, unit_variant

    graphics = json.loads((games.AOE1.tables_dir / "unit_graphic_map.json").read_text(encoding="utf-8"))["graphics"]
    placements: Counter = Counter()
    drawn: dict[int, set[float]] = {}
    bad = []
    with game_dataset.activated(games.ROR.id):
        for name, raw in _scenarios(aoe1_install):
            loaded = scenario_io.load_map_and_units_from_bytes(raw, name)
            id_map.sync(loaded, games.ROR)
            for (player_id, i), value in id_map.drawn_variant_overrides(loaded).items():
                unit = loaded.unit_manager.units[player_id][i]
                stored = graphics.get(str(loaded.stored_ids[player_id][i]), {})
                if float(unit.rotation) != 0.0 or stored.get("angle_count") != 1 or "variant_count" in stored:
                    bad.append((name, player_id, i))
                placements[unit.unit_const] += 1
                drawn.setdefault(unit.unit_const, set()).add(value)
        thin = {
            const: (len(values), placements[const])
            for const, values in drawn.items()
            if len(values) < SPREAD_FLOOR * min(placements[const], unit_variant.variant_count_for(const))
        }
    assert placements and not bad and not thin, (bad[:5], thin)
