"""The 1999 game's draw lists (tools/gen_unit_graphic_map.py, "Classic draw lists"):
a graphic's deltas are what its engine draws, so a building, mine, cart, wall or
gate there is a composite of its own graphic's pieces, in every civ's art."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from test_drs import pack_slp

from descape import unit_sprites

TOOLS = Path(__file__).resolve().parent.parent / "tools"


@pytest.fixture()
def gen(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    module = importlib.import_module("gen_unit_graphic_map")
    monkeypatch.setattr(module, "_SLP_ART", True)
    monkeypatch.setattr(module, "_CLASSIC_DRAW_LISTS", True)
    return module


@pytest.fixture()
def lenient(gen):
    root = gen._game_root
    root.WARNINGS.clear()
    root.set_lenient(True)
    yield root.WARNINGS
    root.set_lenient(False)
    root.WARNINGS.clear()


class Archive:
    """The generator's SLP lookup: each id's frame-0 box side."""

    def __init__(self, sides: dict[int, int]) -> None:
        self.sides = sides

    def read(self, kind: str, member: int) -> bytes:
        side = self.sides[member]
        return pack_slp([(side, side, 0, 0)])


def graphic(gid: int, slp: int | None, deltas=(), layer: int = 20, angle_count: int = 1, frame_count: int = 1):
    name = "SHELL" if slp is None else f"slp_{slp}"
    return NS(id=gid, file_name=name, deltas=list(deltas), angle_count=angle_count, frame_count=frame_count,
              layer=layer, mirroring_mode=0)


def delta(graphic_id: int, dx: int = 0, dy: int = 0, display_angle: int = -1):
    return NS(graphic_id=graphic_id, display_angle=display_angle, offset_x=dx, offset_y=dy)


def unit(standing: int = 0, *, type_: int = 80, class_: int = 3, annexes=None):
    building = None if annexes is None else NS(annexes=[NS(unit_id=u, misplacement_x=x, misplacement_y=y) for u, x, y in annexes])
    return NS(standing_graphic=(standing, -1), type=type_, class_=class_, building=building, creatable=None)


def names(drawn) -> list[tuple[str, int, int]]:
    return [(g.file_name, dx, dy) for g, dx, dy in drawn]


def test_a_draw_list_is_the_deltas_with_minus_one_as_the_graphic_itself(gen):
    graphics = [
        graphic(0, 10, deltas=[delta(1), delta(-1, 3, -4), delta(2), delta(1), delta(3), delta(4)]),
        graphic(1, 11),
        graphic(2, 12, layer=10),  # a shadow underlay
        graphic(3, None),  # no SLP in the archives
        graphic(4, 14, deltas=[delta(1, 9, 9)]),  # its own deltas are not followed
    ]
    assert names(gen._classic_draw_list(graphics, graphics[0], 7)) == [("slp_11", 0, 0), ("slp_10", 3, -4), ("slp_14", 0, 0)]


def test_a_graphic_with_deltas_and_no_minus_one_does_not_draw_itself(gen):
    graphics = [graphic(0, 10, deltas=[delta(1)]), graphic(1, 11), graphic(2, 12)]
    assert names(gen._classic_draw_list(graphics, graphics[0], 7)) == [("slp_11", 0, 0)]
    assert names(gen._classic_draw_list(graphics, graphics[2], 7)) == [("slp_12", 0, 0)], "no deltas: itself"


def test_the_body_is_the_units_largest_piece_not_its_own_graphic(gen):
    """Mill 68's shape: the standing graphic is the wheel, its delta the building."""
    graphics = [graphic(0, 3482, deltas=[delta(1), delta(-1)], frame_count=43), graphic(1, 3483)]
    units = [unit()]
    entry, kind = gen._entry_for(units, graphics, Archive({3482: 20, 3483: 150}), 0, {})
    assert kind == "draw_list" and entry["delta_pieces"] is True
    assert (entry["file_name"], entry["frame_count"], entry["graphic_id"]) == ("slp_3483", 1, 1)
    assert [(p["file_name"], p.get("parent", False)) for p in entry["pieces"]] == [("slp_3483", True), ("slp_3482", False)]
    # The self piece first and larger is the body all the same; a tie keeps the first.
    graphics = [graphic(0, 1, deltas=[delta(-1), delta(1)]), graphic(1, 2)]
    entry, _kind = gen._entry_for(units, graphics, Archive({1: 9, 2: 9}), 0, {})
    assert entry["file_name"] == "slp_1"


def test_a_single_piece_stays_a_plain_entry(gen):
    graphics = [graphic(0, 5, deltas=[delta(-1), delta(1)]), graphic(1, 6, layer=5)]
    entry, kind = gen._entry_for([unit()], graphics, Archive({5: 4}), 0, {})
    assert kind == "plain" and "pieces" not in entry and "delta_pieces" not in entry
    assert entry["file_name"] == "slp_5"


def test_a_lone_delta_draws_instead_of_the_standing_graphic(gen, lenient):
    """No -1 delta: the standing graphic's own SLP is not what the engine draws."""
    graphics = [graphic(0, 5, deltas=[delta(1)]), graphic(1, 6)]
    entry, kind = gen._entry_for([unit()], graphics, Archive({}), 0, {})
    assert kind == "plain" and (entry["file_name"], entry["graphic_id"]) == ("slp_6", 1) and lenient == []
    graphics[0].deltas = [delta(1, 0, -30)]
    entry, _kind = gen._entry_for([unit()], graphics, Archive({}), 0, {})
    assert entry["file_name"] == "slp_6" and [(w["kind"], w["subject"]) for w in lenient] == [("parts_dropped", 0)]


def test_a_creatable_with_its_own_slp_takes_its_draw_list(gen):
    """Trade Cart 827's shape: the standing graphic is the horses, its delta the cart."""
    graphics = [graphic(0, 5210, deltas=[delta(1), delta(-1)], angle_count=8), graphic(1, 5239, angle_count=8)]
    entry, kind = gen._entry_for([unit(type_=70, class_=36)], graphics, Archive({5210: 60, 5239: 80}), 0, {})
    assert kind == "draw_list" and entry["file_name"] == "slp_5239" and "rotation_is_variant" not in entry
    assert [p["file_name"] for p in entry["pieces"]] == ["slp_5239", "slp_5210"]


def test_every_age_target_gets_its_annex_map_under_draw_lists(gen, monkeypatch):
    """DE maps annexes for its listed composites only; a classic building's annexes follow the age table too."""
    ages = {109: {3: 71}, 618: {3: 614}}
    assert gen._annex_upgrades(ages) == {71: {109: 71, 618: 614}, 614: {109: 71, 618: 614}}
    monkeypatch.setattr(gen, "_CLASSIC_DRAW_LISTS", False)
    assert 614 not in gen._annex_upgrades(ages), "outside DE's listed composites"


def test_annexes_add_their_draw_lists_in_depth_order_through_the_age_table(gen):
    """Town Centre 109's shape: a back annex, the unit's own two pieces, two front annexes."""
    graphics = [
        graphic(0, 100, deltas=[delta(-1), delta(1)]), graphic(1, 101),
        graphic(2, 200), graphic(3, 300, deltas=[delta(-1), delta(4, 0, 5)]), graphic(4, 301), graphic(5, 400),
        graphic(6, 500),
    ]
    units = [
        unit(0, annexes=[(1, 1.0, -1.0), (2, -0.5, 0.5), (3, -1.0, 1.0)]),
        unit(2), unit(3), unit(5), unit(6),
    ]
    archive = Archive({100: 50, 101: 10, 200: 99, 300: 99, 301: 99, 400: 99, 500: 99})
    entry, kind = gen._entry_for(units, graphics, archive, 0, {})
    assert kind == "draw_list"
    drawn = [(p["unit_id"], p["file_name"], p["dx"], p["dy"]) for p in entry["pieces"]]
    assert drawn == [
        (1, "slp_200", 0, -48), (0, "slp_100", 0, 0), (0, "slp_101", 0, 0),
        (2, "slp_300", 0, 24), (2, "slp_301", 0, 29), (3, "slp_400", 0, 48),
    ]
    assert entry["file_name"] == "slp_100", "an annex is never the body, whatever its size"
    assert [p for p in entry["pieces"] if p.get("parent")] == [entry["pieces"][1]]
    assert (entry["pieces"][0]["mx"], entry["pieces"][0]["my"]) == (1.0, -1.0) and "mx" not in entry["pieces"][1]
    aged, _kind = gen._entry_for(units, graphics, archive, 0, {}, {0: {3: 4}})
    assert aged["pieces"][-1]["file_name"] == "slp_500" and aged["pieces"][-1]["unit_id"] == 4


def test_a_gate_keeps_every_piece_at_a_shared_offset(gen):
    """A gate tower and its flag share an offset, which DE's gate dedupe would collapse."""
    graphics = [graphic(0, None, deltas=[delta(1), delta(2)]), graphic(1, 2394), graphic(2, 4522, layer=21, frame_count=10)]
    entry, kind = gen._entry_for([unit(class_=39)], graphics, Archive({2394: 90, 4522: 40}), 0, {})
    assert kind == "gate" and entry["delta_pieces"] is True
    assert [(p["file_name"], p.get("parent", False)) for p in entry["pieces"]] == [("slp_2394", True), ("slp_4522", False)]
    assert entry["file_name"] == "slp_2394"
    graphics[2].angle_count = 5
    with pytest.raises(SystemExit, match="angle_count other than 1"):
        gen._entry_for([unit(class_=39)], graphics, Archive({2394: 90, 4522: 40}), 0, {})


def test_a_classic_gates_civ_entry_keeps_its_own_pieces(gen):
    """The Gaia-piece fallback keys a slot by offset, which a tower and its flag share."""
    piece = {"unit_id": 81, "file_name": "slp_1", "dx": 72, "dy": -36}
    entry = {"file_name": "slp_1", "delta_pieces": True, "pieces": [{**piece, "parent": True}, {**piece, "file_name": "slp_2"}]}
    assert gen._gaia_gate_piece_fallbacks(entry, entry, lambda name: False) == (entry, [])


def test_a_ship_shell_keeps_its_hull_first_rule(gen):
    """A sail's frame-0 box can exceed the hull's, so a creatable's SLP-less shell is not a draw list."""
    graphics = [graphic(0, None, deltas=[delta(1), delta(2)]), graphic(1, 4256, angle_count=16), graphic(2, 4601, angle_count=8)]
    entry, kind = gen._entry_for([unit(type_=70, class_=22)], graphics, Archive({4256: 10, 4601: 99}), 0, {})
    assert kind == "shell_deltas" and entry["file_name"] == "slp_4256" and "delta_pieces" not in entry


def test_a_piece_shown_at_one_angle_is_refused(gen, lenient):
    graphics = [graphic(0, 1, deltas=[delta(-1), delta(1, display_angle=3)]), graphic(1, 2)]
    with pytest.raises(SystemExit, match="display_angle 3"):
        gen._game_root.set_lenient(False)
        gen._classic_draw_list(graphics, graphics[0], 7)
    gen._game_root.set_lenient(True)
    assert names(gen._classic_draw_list(graphics, graphics[0], 7)) == [("slp_1", 0, 0)]
    assert [(w["kind"], w["subject"]) for w in lenient] == [("parts_dropped", 7)]


def test_the_1997_game_keeps_single_graphics_until_its_deltas_are_measured(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("_gen_unit_graphic_map_classic", TOOLS / "gen_unit_graphic_map.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # a private copy: _select_dataset() rewrites module globals
    assert module._CLASSIC_DRAW_LISTS is False
    module._select_dataset("aoe1")
    assert module._SLP_ART is True and module._CLASSIC_DRAW_LISTS is False
    for dataset in ("aoc", "hd"):
        module._select_dataset(dataset)
        assert module._CLASSIC_DRAW_LISTS is True


def test_the_1997_games_entries_and_pieces_carry_its_tile_scale(monkeypatch):
    """Its art is drawn for a narrower tile than DE's: every entry and piece says so, once however often it is shared."""
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("_gen_unit_graphic_map_scale", TOOLS / "gen_unit_graphic_map.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plain = {"file_name": "a"}
    module._scale_art([plain])
    assert plain == {"file_name": "a"}, "a game at DE's tile width writes no scale"
    module._select_dataset("aoe1")
    scale = module._ART_SCALE
    assert scale > 1.0
    shared = {"file_name": "a", "pieces": [{"file_name": "b"}, {"file_name": "c", "art_scale": 0.5}]}
    module._scale_art([shared, shared, plain])
    assert (shared["art_scale"], plain["art_scale"]) == (scale, scale)
    assert [piece["art_scale"] for piece in shared["pieces"]] == [scale, 0.5 * scale]
    tables = TOOLS.parent / "descape" / "aoe1"
    drawn = list(json.loads((tables / "unit_graphic_map.json").read_text())["graphics"].values())
    drawn += json.loads((tables / "building_art_map.json").read_text())["entries"]
    assert drawn and all(item["art_scale"] == scale for entry in drawn for item in (entry, *entry.get("pieces", ())))


def test_a_draw_list_composite_takes_its_owners_civ_art(monkeypatch):
    """_art_excluded() keeps Gaia's art for DE's other composites (pastures); a
    `delta_pieces` one is a single graphic's own pieces, which every civ has."""
    piece = {"unit_id": 68, "file_name": "slp_1", "angle_count": 1, "frame_count": 1, "dx": 0, "dy": 0, "parent": True}
    table = {
        68: {"file_name": "slp_1", "pieces": [piece], "delta_pieces": True},
        1893: {"file_name": "a_x1", "pieces": [piece]},
    }
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: table)
    monkeypatch.setattr(unit_sprites, "wall_connector_consts", frozenset)
    assert unit_sprites._art_excluded(1893) and not unit_sprites._art_excluded(68)
