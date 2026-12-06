"""History rows as macro steps (TASK-733): the tagger claims what a recording
would claim, tags every leaf with one shared object per gesture, and
extraction turns a selection back into steps."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import pytest

from descape import macro_steps
from descape.edit_history import CompositeDiffRecord, EditHistory, RulerDiffRecord
from descape.macro import MacroError
from descape.macro_provenance import SPAN_GAME_SWITCH, SPAN_MAP_SIZE, StepProvenance, StepTagger, extract, records_since, tag


@dataclass
class _Tile:
    terrain_id: int = 0
    elevation: int = 0
    layer: int = -1


_GAME = ("aoe2", False, 0, (8, 8))


def _leaf(label: str) -> RulerDiffRecord:
    return RulerDiffRecord(label, (), (), lambda *_: None)


def _setup():
    history, tagger = EditHistory(), StepTagger()
    history.on_change = lambda: tagger.on_history_change(history)
    return history, [_Tile() for _ in range(4)], tagger


def _edit(history, tiles, value: int, label: str = "Fill") -> None:
    def mutate():
        tiles[0].terrain_id = value

    history.apply(label, tiles, mutate)


def _click(n: int) -> dict:
    return {"mode": "terrain", "tool": "fill", "options": {}, "picks": {}, "tile": [n, 0]}


def _note(tagger, kind: str, data: dict, *, epoch: int = 0, map_size=(8, 8), region=None):
    return tagger.note(kind, data, "aoe2", False, epoch, map_size, region=region)


def _gesture(history, tiles, tagger, n: int, region=None, **kw) -> None:
    tagger.begin_gesture(history, region)
    _edit(history, tiles, n + 1)
    _note(tagger, "click", _click(n), **kw)


def _all(history) -> range:
    return range(1, len(history.records) + 1)


def _tiles(extraction) -> list:
    return [step.data.get("tile", [None])[0] for step in extraction.steps]


def test_tags_with_no_recording_and_extracts_in_order() -> None:
    history, tiles, tagger = _setup()
    _gesture(history, tiles, tagger, 1)
    _gesture(history, tiles, tagger, 2)
    got = extract(history.records, _all(history), history.cursor)
    assert _tiles(got) == [1, 2]
    assert got.unsaveable == () and got.refusal == ""
    assert (got.game, got.legacy, got.map_size) == ("aoe2", False, (8, 8))


def test_a_push_between_gestures_stays_untagged_and_is_counted() -> None:
    history, tiles, tagger = _setup()
    _gesture(history, tiles, tagger, 1)
    _edit(history, tiles, 9, label="Move units")
    _gesture(history, tiles, tagger, 2)
    assert history.records[1].provenance is None
    got = extract(history.records, _all(history), history.cursor)
    assert _tiles(got) == [1, 2]
    assert got.unsaveable == (("Move units", 1),)


def test_a_note_that_pushed_nothing_tags_nothing() -> None:
    history, tiles, tagger = _setup()
    _gesture(history, tiles, tagger, 1)
    tagger.begin_gesture(history, None)
    _note(tagger, "click", _click(5))
    assert extract(history.records, _all(history), history.cursor).steps[-1].data["tile"][0] == 1


def test_two_notes_on_a_two_leaf_composite_share_one_object_and_extract_once() -> None:
    history, _, tagger = _setup()
    tagger.begin_gesture(history, None)
    history.push_composite_record(CompositeDiffRecord("Point of View", [_leaf("x"), _leaf("y")]))
    field = {"domain": "options", "field": "player:pov_x:1", "value": 3, "label": "x"}
    _note(tagger, "field", field)
    _note(tagger, "field", {**field, "field": "player:pov_y:1", "label": "y"})
    a, b = history.records[0].children
    assert a.provenance is b.provenance
    got = extract(history.records, _all(history), history.cursor)
    assert [s.data["field"] for s in got.steps] == ["player:pov_x:1", "player:pov_y:1"]


def test_a_reserialed_top_is_not_tagged() -> None:
    history, tiles, tagger = _setup()
    _edit(history, tiles, 1, label="Rotate")
    old = history.records[-1]
    tagger.begin_gesture(history, None)
    assert history.replace_top(old, _leaf("Rotate"))
    _note(tagger, "click", _click(1))
    assert history.records[-1].provenance is None


def test_an_undo_then_a_push_in_one_gesture_is_tagged() -> None:
    # A lift's second turn: its quiet undo hides the first turn's record, its push replaces it.
    history, tiles, tagger = _setup()
    _gesture(history, tiles, tagger, 1)
    tagger.begin_gesture(history, None)
    history.undo(tiles)
    _edit(history, tiles, 7)
    _note(tagger, "click", _click(2))
    assert _tiles(extract(history.records, _all(history), history.cursor)) == [2]


def test_records_since_keeps_pushes_after_the_mark() -> None:
    history, tiles, _tagger = _setup()
    _edit(history, tiles, 1)
    mark = history.top_serial
    _edit(history, tiles, 2)
    _edit(history, tiles, 3)
    assert records_since(history, mark) == history.records[1:]


def test_a_malformed_step_raises_and_leaves_the_record_untagged() -> None:
    history, tiles, tagger = _setup()
    tagger.begin_gesture(history, None)
    _edit(history, tiles, 1)
    with pytest.raises(MacroError):
        _note(tagger, "click", {"tile": "nowhere"})
    assert history.records[0].provenance is None


def test_extraction_recurses_folded_runs_and_skips_undone_rows() -> None:
    history, tiles, tagger = _setup()
    mark = history.top_serial
    _gesture(history, tiles, tagger, 1)
    _gesture(history, tiles, tagger, 2)
    history.fold_since(mark, 'Macro "m"')
    _gesture(history, tiles, tagger, 3)
    history.undo(tiles)
    got = extract(history.records, _all(history), history.cursor)
    assert _tiles(got) == [1, 2]
    assert got.unsaveable == (("Undone edits", 1),)


def test_region_steps_are_inserted_before_region_kinds() -> None:
    history, tiles, tagger = _setup()
    turn = {"element": "r"}
    for region in ((1, 1, 3, 3), (1, 1, 3, 3), (0, 0, 8, 8)):
        tagger.begin_gesture(history, region)
        _edit(history, tiles, len(history.records) + 1)
        _note(tagger, "transform", turn)
    _gesture(history, tiles, tagger, 4, region=(2, 2, 4, 4))
    got = extract(history.records, _all(history), history.cursor)
    # A turn may move the selection, so the next region-reading step re-selects its own.
    assert [s.kind for s in got.steps] == ["region", "transform", "region", "transform", "select_all", "transform", "click"]
    assert got.steps[0].data["region"] == got.steps[2].data["region"] == (1, 1, 3, 3)


def test_a_note_region_overrides_the_begin_region() -> None:
    history, tiles, tagger = _setup()
    tagger.begin_gesture(history, (2, 2, 5, 3))
    _edit(history, tiles, 1)
    _note(tagger, "transform", {"element": "r"}, region=(2, 2, 4, 4))
    assert extract(history.records, _all(history), history.cursor).steps[0].data["region"] == (2, 2, 4, 4)


@pytest.mark.parametrize(("kw", "refusal"), [({"epoch": 1}, SPAN_GAME_SWITCH), ({"map_size": (16, 16)}, SPAN_MAP_SIZE)])
def test_mixed_data_epoch_or_map_size_refuses(kw, refusal) -> None:
    history, tiles, tagger = _setup()
    _gesture(history, tiles, tagger, 1)
    _gesture(history, tiles, tagger, 2, **kw)
    got = extract(history.records, _all(history), history.cursor)
    assert got.refusal == refusal and got.steps == ()
    assert extract(history.records, [2], history.cursor).refusal == ""


def test_a_partly_tagged_record_gives_its_steps_and_counts_its_label_once() -> None:
    history, _, _ = _setup()
    leaves = [_leaf("a"), _leaf("b"), _leaf("c")]
    history.push_composite_record(CompositeDiffRecord("Paste", leaves))
    from descape.macro import MacroStep

    tag([leaves[1]], StepProvenance((MacroStep("click", _click(7)),), *_GAME))
    got = extract(history.records, _all(history), history.cursor)
    assert _tiles(got) == [7] and got.unsaveable == (("Paste", 1),)


def test_region_kinds_are_the_runners_that_read_the_committed_region() -> None:
    from descape.viewer import ViewerWindow

    reads = {
        name
        for name, kind in macro_steps.STEP_KINDS.items()
        if "self._region" in inspect.getsource(getattr(ViewerWindow, kind.runner))
    }
    assert reads == macro_steps.REGION_KINDS
