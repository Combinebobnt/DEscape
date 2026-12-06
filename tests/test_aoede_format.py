"""Age of Empires: Definitive Edition .aoescn scenarios (TASK-516): detected by data version,
band 3.13 read view-only. No third-party bytes: the file below is packed field by field in
the layout measured on 62 real files, so it is a regression pin, not independent evidence."""

from __future__ import annotations

import importlib.util
import struct
import zlib

import pytest

from descape import batch_api, game_dataset, games, id_map, scenario_format, scenario_io
from descape.scenario_write import LegacyFormatReadOnly, refuse_legacy

_SEPARATOR = 0xFFFFFF9D
_MAP = 4
# (const, x, y, rotation) per player section: GAIA first, then player 1.
_UNITS = ([(402, 1.5, 2.5, 3.0)], [(93, 3.25, 0.75, 1.5)])
_INSTRUCTIONS = "Hold the ford • Ã"  # UTF-8 in AoE:DE: cp1252 would show the bullet as three characters


def _de(text: bytes) -> bytes:
    return struct.pack("<HH", 0x0A60, len(text)) + text


def _str16(text: bytes) -> bytes:
    return struct.pack("<H", len(text)) + text


def _header(file_version: bytes, header_version: int) -> bytes:
    rest = struct.pack("<iI", header_version, 1234) + _de(b"Hi") + struct.pack("<II", 1, 2)
    return file_version + struct.pack("<I", len(rest)) + rest


def _body(data_version: float = 3.13, units=_UNITS) -> bytes:
    out = [struct.pack("<If", 7, data_version)]
    out += [_de(b"P%d" % i) for i in range(16)] + [b"\x00" * 64]
    out += [struct.pack("<4I", 1, i == 0, 2, 4) for i in range(16)]
    out += [b"\x00" * 9, _de(b"tiny.aoescn")]
    out += [_de(_INSTRUCTIONS.encode("utf-8")), _de(b""), _de(b"Won"), _de(b"Lost"), _de(b"")]
    out += [struct.pack("<i", -1) + _de(b"") for _ in range(5)]
    out += [_de(b" <None> ") for _ in range(3)]
    out += [_de(b""), struct.pack("<IIih", 0, 0, 0, 1)]
    out += [_str16(b"") for _ in range(48)]
    out += [b"\x00" * 12 for _ in range(16)]
    out += [struct.pack("<I", _SEPARATOR)]  # PlayerDataTwo ends here: no resources
    out += [struct.pack("<I10i", _SEPARATOR, 1, 0, 0, 0, 0, 0, 0, 4, 900, 9000)]
    out += [b"\x00" * 16 * 16 * 4, b"\x00" * 11520, struct.pack("<I", _SEPARATOR), b"\x00" * 64]
    out += [struct.pack("<320I", *[1] * 320), struct.pack("<3I", 0, 0, 0), struct.pack("<16I", *[1] * 16)]
    out += [struct.pack("<Iffii", _SEPARATOR, 2.0, 2.0, _MAP, _MAP)]  # Map gains two f32 camera values
    out += [struct.pack("<BBB", (i % 3) * 2, i % 2, 0) for i in range(_MAP * _MAP)]
    out += [struct.pack("<I", 9), struct.pack("<40f", *[100.0] * 40)]  # five floats per player
    ref = 0
    for section in range(9):
        placed = units[section] if section < len(units) else []
        out.append(struct.pack("<I", len(placed)))
        for const, x, y, rotation in placed:
            out.append(struct.pack("<fffiHBf", x, y, 0.0, ref, const, 2, rotation))  # 23 bytes
            ref += 1
    out.append(struct.pack("<I", 9))
    for player in range(8):
        out.append(_str16(b"Player %d\x00" % (player + 1)) + struct.pack("<ffhhBH", 72.0, 72.0, 72, 72, 0, 9))
        # 9 stances, 9 AI stances, victory version 1.0, no unknown structs, 7 bytes, -1
        out.append(bytes(9) + struct.pack("<9I", *[4] * 9) + struct.pack("<fH", 1.0, 0) + bytes(7) + struct.pack("<i", -1))
    return b"".join(out)


def _raw(file_version: bytes = b"3.13", header_version: int = 3, data_version: float = 3.13, units=_UNITS) -> bytes:
    deflate = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    return _header(file_version, header_version) + deflate.compress(_body(data_version, units)) + deflate.flush()


@pytest.fixture
def aoede():
    return scenario_io.load_map_and_units_from_bytes(_raw(), "tiny.aoescn")


@pytest.mark.parametrize(
    ("file_version", "header_version", "data_version", "expected"),
    [(b"3.13", 3, 3.13, "3.13"), (b"1.11", 3, 3.125, "3.125"), (b"1.11", 2, 3.0, "3.00")],
)
def test_every_measured_band_is_the_aoede_family(file_version, header_version, data_version, expected):
    fmt = scenario_format.detect_format(_raw(file_version, header_version, data_version))
    assert (fmt.game, fmt.legacy, fmt.data_version) == (scenario_format.AOESCN, True, expected)
    assert scenario_format.is_aoe1_era(fmt) and not scenario_format.converts(fmt)
    assert fmt.display_name == "Age of Empires: Definitive Edition"


def test_an_hd_header_3_file_stays_out_of_the_family():
    fmt = scenario_format.detect_format(b"1.21" + struct.pack("<Ii", 4, 3) + b"\x00" * 8)
    assert (fmt.game, fmt.legacy) == (scenario_format.HD_DE, False)


def test_an_unmeasured_band_is_refused_by_name():
    with pytest.raises(scenario_io.UnsupportedStructureVersion, match=r"Definitive Edition scenario data version 3\.125") as caught:
        scenario_io.load_map_and_units_from_bytes(_raw(b"1.11", 3, 3.125), "x.aoescn")
    assert "AoE2:DE's editor" not in str(caught.value), "AoE2:DE cannot open the file"


def test_a_3_13_file_loads_its_map_and_units(aoede):
    mm = aoede.map_manager
    assert (mm.map_width, mm.map_height) == (_MAP, _MAP)
    assert [(t.terrain_id, t.elevation) for t in mm.terrain[:4]] == [(0, 0), (2, 1), (4, 0), (0, 1)]
    got = [(u.unit_const, u.x, u.y, u.rotation, u.garrisoned_in_id) for p in aoede.unit_manager.units for u in p]
    assert got == [(402, 1.5, 2.5, 3.0, -1), (93, 3.25, 0.75, 1.5, -1)]
    assert aoede.trigger_tail == b"", "the body ends with PlayerDataThree"
    assert aoede.terrain_block_offset >= 0 and aoede.units_block_offset >= 0
    assert len(aoede.player_colors) == 9, "no resources: GAIA plus colours by player index"


def test_a_3_13_file_stores_no_link_or_caption_fields(aoede):
    for name in ("initial_animation_frame", "garrisoned_in_id", "capture_flag", "caption_string_id", "caption_string"):
        assert not scenario_io.unit_field_supported(aoede, name), name
    assert scenario_io.unit_field_supported(aoede, "rotation")
    with pytest.raises(scenario_io.UnsupportedStructureVersion, match="fast unit reader is off"):
        scenario_io.load_map_and_units_from_bytes(_raw(), "tiny.aoescn", fast_units=False)


def test_a_3_13_file_is_view_only(aoede):
    assert games.for_scenario(aoede) is games.ROR
    with pytest.raises(LegacyFormatReadOnly, match="Definitive Edition files open for viewing only"):
        refuse_legacy(aoede)


def test_a_3_13_file_says_it_stores_no_triggers(aoede):
    from descape import map_analysis

    assert scenario_io.parse_triggers(aoede) is None and aoede.trigger_read_supported is False
    assert map_analysis.triggers_unavailable(aoede) == map_analysis._TRIGGERS_NOT_STORED
    assert map_analysis.check_trigger_references(aoede).unavailable == map_analysis._TRIGGERS_NOT_STORED
    if importlib.util.find_spec("PyQt5") is not None:
        from descape.trigger_panel import TriggerPanel

        assert TriggerPanel._unsupported_key(aoede) == "legacy_no_triggers"


def test_a_3_13_file_shows_through_the_aoe1_id_map(tmp_path):
    """AoE:DE keeps AoE1's ids and adds its own past them, so the AoE1 table shows it under
    Return of Rome's data: 402 (Shrub Dry 1) is an AoE:DE-only row, 93 an AoE1 one."""
    path = tmp_path / "tiny.aoescn"
    path.write_bytes(_raw())
    loaded = batch_api.load(path)
    table = id_map.table(games.ROR.id_map(scenario_format.IDS_AOE1))
    assert 402 not in table.fallbacks
    assert game_dataset.game() is games.ROR
    assert [u.unit_const for p in loaded.unit_manager.units for u in p] == [table.ids[402], table.ids[93]]
    assert id_map.match_counts(loaded) == (0, 0)
    shrub = loaded.unit_manager.units[0][0]
    assert id_map.stored_text(loaded, [(0, shrub)]) == "stored Age of Empires: Definitive Edition id 402"
    assert id_map.sync(loaded, games.AOE2) and [u.unit_const for p in loaded.unit_manager.units for u in p] == [402, 93]


def test_a_3_13_files_message_texts_read_past_their_de_string_markers(aoede):
    """Each 3.13 Messages text follows a 2-byte DE string marker, which the raw walk skips
    (it read the marker as a length: Corlis's 234-char hints came out as 25,970), and
    decodes as UTF-8 (a code page showed 60 of 62 corpus files' bullets as three characters)."""
    from descape import messages_fields

    fields = aoede._scenario.sections["Messages"].retriever_map
    got = {s.field_id: messages_fields.stored_text(aoede, s) for s in messages_fields.present_fields(fields)}
    assert got == {"instructions": _INSTRUCTIONS, "hints": "", "victory": "Won", "loss": "Lost", "history": ""}


def test_no_path_saves_a_3_13_document(aoede, tmp_path):
    """Its bands have no edit family: an edit is refused, and so is an unedited copy under
    any name, so its bytes never replace another game's file nor another .aoescn."""
    from descape import legacy_write
    from descape.scenario_write import LegacyEditNotAllowed, build_patched, check_destination
    from descape.unit_model import UnitEditModel

    model = UnitEditModel(aoede)
    unit = aoede.unit_manager.units[1][0]
    model.set_position(unit, unit.x + 1, unit.y, unit.z)
    with pytest.raises(LegacyEditNotAllowed):
        build_patched(aoede, units=model)
    for name in ("copy.aoescn", "tiny.aoescn", "old.scn", "old.scx", "old.scx2", "x.aoe2scenario", "x.txt"):
        with pytest.raises(LegacyFormatReadOnly):
            check_destination(aoede, tmp_path / name)
    assert legacy_write.save_suffix(aoede) == ".aoescn"
    assert not list(tmp_path.iterdir())


def test_an_aoede_looking_header_with_an_older_body_is_not_the_family():
    fmt = scenario_format.detect_format(_raw(b"1.11", 3, 1.15))
    assert (fmt.game, fmt.legacy, fmt.data_version) == (None, False, None)


def test_only_ids_drawn_one_frame_in_aoe1_get_a_spread_variant(tmp_path):
    """The spread keys on AoE1's art, not Return of Rome's (the file's game): 121 is one frame in
    AoE1 and not in RoR, so it spreads; AoE:DE's own 410 stores its variant and keeps it."""
    gaia = [(121, 0.5, 0.5, 0.0), (410, 2.5, 1.5, 0.0), (402, 1.5, 2.5, 3.0)]
    path = tmp_path / "trees.aoescn"
    path.write_bytes(_raw(units=(gaia, _UNITS[1])))
    loaded = batch_api.load(path)
    assert set(id_map.drawn_variant_overrides(loaded)) == {(0, 0)}
