"""GH #283: a unit caption's two stored forms (descape/unit_caption.py) and the
model's per-unit trail rule.

The records below come from an AoE2:DE 1.59 editor save made on 2026-12-10:
the editor stores a typed caption as length N with no NUL, `caption_string_id`
left at -1. A game resave keeps a loaded caption's NUL-trailed N+1 form
instead (tests/fixtures/test_map_game_resave.aoe2scenario, covered by
tests/test_fast_units.py's dirty-every-unit test), so a unit keeps the form
it was loaded with while its text is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from descape import scenario_io, unit_caption
from descape.scenario_io import load_map_and_units, load_map_and_units_from_bytes
from descape.scenario_write import _compress_bytes
from descape.unit_model import UnitEditModel, _encode_unit_values

V159 = Path(__file__).resolve().parent / "fixtures" / "v159_units_triggers.aoe2scenario"
V158 = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"

# AoE2:DE 1.59 editor save, 2026-12-10: P1 Knight (ref 4) and Archer (ref 28),
# P2 Knight (ref 7), each captioned 'hihihi'; a GAIA Knight (ref 1) uncaptioned.
P1_KNIGHT = bytes.fromhex("0000874200003a420000000004000000260002d1537b400000ffffffff00ffffffff06000000686968696869")
P1_ARCHER = bytes.fromhex("00006e4200002e42000000001c000000040002db0fc9402500ffffffff00ffffffff06000000686968696869")
P2_KNIGHT = bytes.fromhex("00008142000046420000000007000000260002d1537b400000ffffffff00ffffffff06000000686968696869")
GAIA_KNIGHT = bytes.fromhex("00008d4200002e420000000001000000260002d1537b400000ffffffff01ffffffff00000000")
MEASURED = (P1_KNIGHT, P1_ARCHER, P2_KNIGHT, GAIA_KNIGHT)


_FIXED = 34  # the 1.59 UnitStruct's fixed part, checked in the decode test


def _trailed(record: bytes, text: bytes) -> bytes:
    """`record` with its caption replaced by `text` in the NUL-trailed form."""
    body = text + b"\x00"
    return record[:_FIXED] + len(body).to_bytes(4, "little", signed=True) + body


def _codec():
    codec = scenario_io.unit_codec(load_map_and_units(V159))
    assert codec is not None
    return codec


def _with_player1(records: list[bytes]):
    """V159 with player 1's first len(records) units replaced by `records`."""
    loaded = load_map_and_units(V159)
    spans = loaded.unit_spans[1][: len(records)]
    body = loaded.decompressed_body
    start, end = spans[0][0], spans[-1][0] + spans[-1][1]
    out = load_map_and_units_from_bytes(
        loaded.header_bytes + _compress_bytes(body[:start] + b"".join(records) + body[end:]), "captions.aoe2scenario"
    )
    return out, UnitEditModel(out)


def _p1_blobs(model: UnitEditModel, count: int) -> list[bytes]:
    """Player 1's first `count` unit records in what the model would save."""
    section = model.serialize()
    fmt = model._codec.unit_format
    end = scenario_io._walk_units(fmt, section, 4, len(model._tracked[0]))[2]
    spans = scenario_io._walk_units(fmt, section, end + 4, count)[1]
    return [section[s : s + n] for s, n in spans]


def test_the_measured_records_decode_and_reencode_byte_exact() -> None:
    fmt = _codec().unit_format
    assert fmt.fixed.size == _FIXED and fmt.caption == unit_caption.FIELD
    for record in MEASURED:
        values = scenario_io.unit_values(fmt, record)
        assert values is not None
        assert values[-1] == ("" if record is GAIA_KNIGHT else "hihihi")
        assert not unit_caption.has_trail(record, fmt.fixed.size)
        assert _encode_unit_values(fmt, values) == record
        assert _encode_unit_values(fmt, values, trail=True) != record


def test_encode_forms() -> None:
    assert unit_caption.encode("hihihi", False) == b"\x06\x00\x00\x00hihihi"
    assert unit_caption.encode("hihihi", True) == b"\x07\x00\x00\x00hihihi\x00"
    assert unit_caption.encode("", False) == b"\x00\x00\x00\x00"
    assert unit_caption.encode("a\x00", True) == b"\x03\x00\x00\x00a\x00\x00"
    assert unit_caption.encode("Śl", False) == b"\x03\x00\x00\x00" + "Śl".encode()


def test_has_trail_needs_a_positive_prefix_ending_the_record() -> None:
    assert unit_caption.has_trail(b"\x02\x00\x00\x00a\x00", 0)
    assert not unit_caption.has_trail(b"\x00\x00\x00\x00", 0)
    assert not unit_caption.has_trail(b"\x02\x00\x00\x00ab", 0)
    assert not unit_caption.has_trail(b"\x01\x00\x00\x00a\x00", 0)  # the prefix does not end the record


def test_a_file_with_an_editor_typed_caption_builds_an_edit_model() -> None:
    """The regression: the encoder used to write every non-empty caption with
    a NUL, so this file refused unit editing (45 vs 44 bytes)."""
    loaded, model = _with_player1([P1_KNIGHT, P1_ARCHER])
    knight = loaded.unit_manager.units[1][0]
    assert knight.caption_string == "hihihi"
    model.set_position(knight, knight.x + 1, knight.y, knight.z)
    blob = _p1_blobs(model, 1)[0]
    assert blob[-10:] == P1_KNIGHT[-10:]


def test_twins_by_reference_id_each_keep_their_own_form() -> None:
    """Two units sharing reference id 4 and text 'hihihi', one trailed and one
    not: the record is per Unit object, not per id."""
    trailed = _trailed(P1_KNIGHT, b"hihihi")
    loaded, model = _with_player1([P1_KNIGHT, trailed])
    for unit in loaded.unit_manager.units[1][:2]:
        model.set_position(unit, unit.x, unit.y + 1, unit.z)
    plain_out, trailed_out = _p1_blobs(model, 2)
    assert plain_out.endswith(b"\x06\x00\x00\x00hihihi")
    assert trailed_out.endswith(b"\x07\x00\x00\x00hihihi\x00")


def test_a_text_ending_in_nul_keeps_both_nuls() -> None:
    record = _trailed(P1_KNIGHT, b"hi\x00")
    loaded, model = _with_player1([record])
    unit = loaded.unit_manager.units[1][0]
    assert unit.caption_string == "hi\x00"
    model.set_position(unit, unit.x, unit.y + 1, unit.z)
    assert _p1_blobs(model, 1)[0].endswith(b"\x04\x00\x00\x00hi\x00\x00")


def test_an_edited_trailed_caption_takes_the_editor_form() -> None:
    loaded, model = _with_player1([_trailed(P1_KNIGHT, b"hihihi")])
    unit = loaded.unit_manager.units[1][0]
    unit.caption_string = "other"
    model.set_position(unit, unit.x, unit.y + 1, unit.z)
    assert _p1_blobs(model, 1)[0].endswith(b"\x05\x00\x00\x00other")


def test_a_cut_and_paste_keeps_the_trailed_form() -> None:
    loaded, model = _with_player1([_trailed(P1_KNIGHT, b"hihihi")])
    unit = loaded.unit_manager.units[1][0]
    model.remove(unit)
    pasted = model.add(1, unit.unit_const, unit.x, unit.y, caption_string="hihihi", reference_id=unit.reference_id)
    assert model._caption_trails[id(pasted)][0] is pasted
    fresh = model.add(1, unit.unit_const, unit.x, unit.y, caption_string="hihihi")
    assert id(fresh) not in model._caption_trails


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("hihihi", True),
        ("", True),
        ("a\r\nb", True),
        ("x" * 0x7FFF, True),
        ("x" * 0x8000, False),
        ("a\x00", False),
        ("\ud800", False),
        (5, False),
    ],
    ids=["text", "empty", "line-break", "at-cap", "over-cap", "nul", "surrogate", "not-str"],
)
def test_refusal(text, ok: bool) -> None:
    assert (unit_caption.refusal(text) is None) is ok


def test_the_158_fixture_trailed_caption_survives_a_move() -> None:
    loaded = load_map_and_units(V158)
    model = UnitEditModel(loaded)
    unit = next(u for us in loaded.unit_manager.units for u in us if u.caption_string)
    model.set_position(unit, unit.x, unit.y + 1, unit.z)
    text = unit.caption_string.encode()
    assert (len(text) + 1).to_bytes(4, "little") + text + b"\x00" in model.serialize()
