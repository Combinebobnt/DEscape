"""TASK-516's corpus tier: every Age of Empires: Definitive Edition `.aoescn` under the
scenario dir. A band-3.13 file loads, and its map and units equal a hand-walk from the
Map separator written out below, not read from the structure; the walk ends at the
PlayerDataThree run, which the loader's empty trigger tail pins as the body's end. Its
Messages texts read whole, and the AoE1 id map has a row for every const it places, so a
whole-map copy through it (TASK-766) leaves no unit out.
Every other band (3.125, 3.00) is refused by name, never skipped. Point it at a folder:

    pytest -m corpus tests/test_aoede_corpus.py --scenario-dir <dir>

Without --scenario-dir it looks in examples/, where no .aoescn ships, and skips; an
explicit --scenario-dir holding none fails rather than skips.
"""

from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path

import pytest

from descape import game_dataset, games, id_map, messages_fields, region_clipboard, scenario_format, scenario_io

pytestmark = pytest.mark.corpus

_SEPARATOR = struct.pack("<I", 0xFFFFFF9D)
_UNIT = struct.Struct("<fffiHBf")  # x, y, z, reference_id, const, status, rotation: 23 bytes
_PLAYER_DATA_FOUR = 8 * 5 * 4  # eight players x five floats, the last the population limit


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "aoescn_path" not in metafunc.fixturenames:
        return
    option = metafunc.config.getoption("--scenario-dir")
    root = Path(option) if option else Path(__file__).resolve().parent.parent / "examples"
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() == scenario_format.AOESCN_SUFFIX and p.is_file()) if root.is_dir() else []
    if files:
        metafunc.parametrize("aoescn_path", files, ids=[str(p.relative_to(root)) for p in files])
    elif option:
        metafunc.parametrize("aoescn_path", [pytest.param(None, id="none")])
    else:
        metafunc.parametrize("aoescn_path", [pytest.param(None, marks=pytest.mark.skip(reason="no .aoescn files"), id="none")])


def _hand_walk(body: bytes, map_at: int) -> tuple[int, int, Counter, list[list[tuple[int, float, float]]], int]:
    """(width, height, terrain multiset, per-section (const, x, y), PlayerDataThree start): the Map is
    separator, two f32 camera values, i32 width and height, 3-byte tiles; then u32 9, PlayerDataFour,
    nine u32-counted unit lists."""
    assert body[map_at : map_at + 4] == _SEPARATOR
    width, height = struct.unpack_from("<ii", body, map_at + 12)
    o = map_at + 20
    terrain = Counter(body[o : o + width * height * 3 : 3])
    o += width * height * 3
    (sections,) = struct.unpack_from("<I", body, o)
    assert sections == 9
    o += 4 + _PLAYER_DATA_FOUR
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
    assert body[o : o + 4] == struct.pack("<I", 9), "PlayerDataThree's player count follows the units"
    return width, height, terrain, units, o


def test_an_aoescn_file_loads_and_matches_the_hand_walk(aoescn_path) -> None:
    if aoescn_path is None:
        pytest.fail("--scenario-dir holds no .aoescn file")
    raw = aoescn_path.read_bytes()
    fmt = scenario_format.detect_format(raw)
    if fmt.game == scenario_format.AOE1:
        # AoE:DE also saves the 1997 layout under its own suffix: it opens as an Age of Empires file
        # (tests/test_aoe1_corpus.py walks that layout), through the same id map.
        _assert_every_const_has_a_row(scenario_io.load_map_and_units_from_bytes(raw, aoescn_path.name))
        return
    assert (fmt.game, fmt.legacy) == (scenario_format.AOESCN, True)
    if fmt.data_version != "3.13":
        with pytest.raises(scenario_io.UnsupportedStructureVersion, match="Definitive Edition scenario data version"):
            scenario_io.load_map_and_units_from_bytes(raw, aoescn_path.name)
        return
    loaded = scenario_io.load_map_and_units_from_bytes(raw, aoescn_path.name)
    assert loaded.terrain_block_offset >= 0 and loaded.units_block_offset >= 0, "both byte walks verified"
    assert loaded.trigger_tail == b""
    body = loaded.decompressed_body
    map_at = loaded.terrain_block_offset - 20
    width, height, terrain, units, _end = _hand_walk(body, map_at)
    mm = loaded.map_manager
    assert (mm.map_width, mm.map_height) == (width, height)
    assert Counter(t.terrain_id for t in mm.terrain) == terrain
    assert [[(u.unit_const, u.x, u.y) for u in player] for player in loaded.unit_manager.units] == units

    # The five texts (each a 2-byte DE marker, u16 length, bytes) end where the first (s32, DE string)
    # pair's marker sits; the library's own decoding of AoE:DE's UTF-8 varies, so it is no oracle.
    fields = loaded._scenario.sections["Messages"].retriever_map
    payloads = messages_fields.raw_payloads(loaded)
    end = loaded.messages_section_start + sum(4 + len(payloads[s.field_id]) for s in messages_fields.present_fields(fields))
    assert body[end + 4 : end + 6] == b"\x60\x0a", "the raw walk ends on the Messages texts' boundary"
    for spec in messages_fields.present_fields(fields):  # strict: every text is valid UTF-8, shown as such
        raw = payloads[spec.field_id]
        assert messages_fields.stored_text(loaded, spec) == raw.removesuffix(b"\x00").decode("utf-8"), spec.field_id
    _assert_every_const_has_a_row(loaded)


def _assert_every_const_has_a_row(loaded) -> None:
    table = id_map.table(games.ROR.id_map(scenario_format.IDS_AOE1))
    placed = {u.unit_const for player in loaded.unit_manager.units for u in player}
    assert not placed - set(table.ids), "every placed const has an id-map row"
    # TASK-769: every stored terrain id has a row drawing a textured terrain; a moved one no farm or foundation.
    stored = {t.terrain_id for t in loaded.map_manager.terrain}
    assert not stored - set(table.terrains), "every placed terrain id has a terrain row"
    textures = json.loads((games.ROR.tables_dir / "terrain_texture_map.json").read_text(encoding="utf-8"))["mapping"]
    drawn = {table.terrains[t] for t in stored}
    assert all(str(t) in textures for t in drawn)
    assert not {table.terrains[t] for t in stored if table.terrains[t] != t} & id_map.EXCLUDED_TERRAIN_TARGETS
    # TASK-766: a whole-map copy shown through the map writes only terrain-row targets and leaves no unit out.
    with game_dataset.activated(games.ROR.id):
        id_map.apply(loaded, table)
        mm = loaded.map_manager
        block = region_clipboard.copy_region(mm, loaded.unit_manager, 0, 0, mm.map_width, mm.map_height, view=id_map.copy_view(loaded))
    assert set(block.terrain_ids) <= set(table.terrains.values())
    assert len(block.units) == sum(len(player) for player in loaded.unit_manager.units), "no placed id lacks a row"
