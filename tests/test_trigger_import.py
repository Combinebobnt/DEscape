"""trigger_import (GH #318): a headless source read that leaves the open
document active, the picker's rows, Select Linked's closure and the block it
hands the paste funnel. Qt-free.

A is the 1.58 trigger fixture, whose trigger 2 activates 0 and deactivates 1.
B is a 1.59 file, so a read that left the library on B's version shows up
as a new condition on A taking 1.59's allow_in_fog default (the "Loading a
second file" trap)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from AoE2ScenarioParser.exceptions.asp_exceptions import UnsupportedAttributeError

from descape import game_dataset, games, scenario_io, trigger_clipboard, trigger_import
from descape.scenario_io import UnsupportedStructureVersion, load_map_and_units, parse_triggers
from testkit.ror_fixture import ror_copy

import conftest

FIXTURES = Path(__file__).resolve().parent / "fixtures"
A_PATH = FIXTURES / "triggers_120x120.aoe2scenario"
B_PATH = FIXTURES / "v159_units_triggers.aoe2scenario"


def _open_a():
    loaded = load_map_and_units(A_PATH)
    assert loaded.vocabulary_version == "1.58" and parse_triggers(loaded) is not None
    return loaded


def _new_condition_fog(loaded):
    """allow_in_fog as a condition newly added to `loaded` stores it: None under 1.58's defaults."""
    manager = parse_triggers(loaded)
    trigger = manager.add_trigger("probe")
    try:
        return vars(trigger.new_condition.object_visible_multiplayer(source_player=1)).get("allow_in_fog")
    finally:
        manager.remove_triggers([len(manager.triggers) - 1])


def test_a_read_leaves_the_open_document_on_its_own_version() -> None:
    a = _open_a()
    assert _new_condition_fog(a) is None
    source = trigger_import.read_source(B_PATH, a, parse=parse_triggers)
    assert source.loaded.vocabulary_version == "1.59" and source.manager.triggers, "vacuous: B must be 1.59 with triggers"
    assert _new_condition_fog(a) is None, "a new condition on A took B's 1.59 defaults"


def test_an_older_source_leaves_a_newer_document_readable() -> None:
    """A 1.59 document importing from 1.58: B's parse gates the shared classes
    to 1.58, which hides 1.59 attributes on A's own objects until A is
    depoisoned. Read before any parse_triggers(a), whose memoized call depoisons on its own."""
    a = load_map_and_units(B_PATH)
    manager = parse_triggers(a)
    objects = [*a.unit_manager.get_all_units(), *(e for t in manager.triggers for e in (*t.conditions, *t.effects))]
    readable = _readable(objects)
    assert any("allow_in_fog" in names for names in readable), "vacuous: A must hold a 1.59-only attribute"
    trigger_import.read_source(A_PATH, a, parse=parse_triggers)
    assert _readable(objects) == readable, "A's units or entries lost attributes to B's class state"


def _readable(objects) -> list[tuple[str, ...]]:
    """Each object's attributes that read without UnsupportedAttributeError (a 1.58 unit never has capture_flag)."""
    out = []
    for obj in objects:
        names = []
        for name in obj._get_object_attrs():
            if name.startswith("_"):  # the library's filler slots, which any reparse fills
                continue
            try:
                getattr(obj, name)
            except (AttributeError, UnsupportedAttributeError):
                continue
            names.append(name)
        out.append(tuple(names))
    return out


def test_a_raising_parse_still_reactivates_the_open_document() -> None:
    a = _open_a()

    def parse(loaded):
        parse_triggers(loaded)
        raise RuntimeError("damaged")

    with pytest.raises(RuntimeError, match="damaged"):
        trigger_import.read_source(B_PATH, a, parse=parse)
    assert _new_condition_fog(a) is None


def _unsupported(_path):
    raise UnsupportedStructureVersion("1.32")


def _legacy_load():
    legacy = conftest.legacy_loaded()
    return lambda _path: legacy


@pytest.mark.parametrize(
    ("load", "parse", "expected"),
    [
        # Factories: the legacy document loads before the patch.
        (_legacy_load, parse_triggers, "older-format"),
        (lambda: _unsupported, parse_triggers, "unsupported scenario version 1.32"),
        (None, lambda _l: None, "has no triggers DEscape can read"),
        (None, lambda _l: SimpleNamespace(triggers=[]), "has no triggers[.]"),
    ],
    ids=["pre-DE", "unsupported", "unreadable", "empty"],
)
def test_a_source_whose_triggers_cannot_be_imported_is_refused(monkeypatch, load, parse, expected) -> None:
    a = _open_a()
    if load is not None:
        monkeypatch.setattr(scenario_io, "load_map_and_units", load())
    with pytest.raises(trigger_import.ImportRefused, match=expected):
        trigger_import.read_source(B_PATH, a, parse=parse)
    assert _new_condition_fog(a) is None


def test_rows_follow_display_order_with_sections() -> None:
    a = _open_a()
    source = trigger_import.read_source(A_PATH, a, parse=parse_triggers)
    manager = source.manager
    manager.add_trigger("--- Setup ---")
    manager.add_trigger("inside")
    manager.trigger_display_order = [5, 1, 4, 0, 2, 3]
    rows = trigger_import._rows(manager)
    assert [r.index for r in rows] == [5, 1, 4, 0, 2, 3]
    assert [(r.divider, r.section) for r in rows] == [
        (False, None), (False, None), (True, None), (False, 4), (False, 4), (False, 4)
    ]
    assert rows[0].name == "inside"
    assert all(r.conditions == len(manager.triggers[r.index].conditions) for r in rows)
    assert all(r.effects == len(manager.triggers[r.index].effects) for r in rows)


def test_linked_closure_follows_a_chain_and_stops_at_a_cycle() -> None:
    a = _open_a()
    source = trigger_import.read_source(A_PATH, a, parse=parse_triggers)
    manager = source.manager
    assert trigger_import.linked_closure(source, [2]) == {0, 1, 2}, "the fixture's trigger 2 activates 0 and deactivates 1"
    assert trigger_import.linked_closure(source, [3]) == {3}
    manager.triggers[0].new_effect.activate_trigger(trigger_id=2)  # 0 -> 2 -> 0: a cycle
    manager.triggers[3].new_effect.activate_trigger(trigger_id=0)  # 3 -> 0 -> 2 -> 1
    assert trigger_import.linked_closure(source, [3]) == {0, 1, 2, 3}


def test_take_block_is_a_cross_document_block_stamped_with_the_source() -> None:
    a = _open_a()
    source = trigger_import.read_source(A_PATH, a, parse=parse_triggers)
    block = trigger_import.take_block(source, [2])
    assert block.source_name == A_PATH.name and block.dataset == games.default().id
    assert block.source_doc_id.startswith(trigger_import.DOC_ID_PREFIX)
    result = trigger_clipboard.paste_into(parse_triggers(a), block, doc_id="A", scenario_version=a.vocabulary_version)
    assert result.cross_document and result.cleared_trigger_links == 2
    assert trigger_clipboard.paste_report(result, block.source_name).startswith(f"Imported 1 trigger from {A_PATH.name}:")


def test_a_block_from_another_game_carries_that_game_and_is_refused(tmp_path) -> None:
    a = _open_a()
    active = game_dataset.active()
    source = trigger_import.read_source(ror_copy(tmp_path, B_PATH), a, parse=parse_triggers)
    assert game_dataset.active() == active, "the source's game was activated"
    block = trigger_import.take_block(source, [0])
    assert block.dataset == games.ROR.id != game_dataset.file_game(a).id
    refusal = game_dataset.cross_game_refusal(block.dataset, False, game_dataset.file_game(a).id, False, "Copied", "pasted")
    assert "Return of Rome" in refusal
