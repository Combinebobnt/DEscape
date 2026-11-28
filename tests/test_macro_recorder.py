"""The macro recorder against a real EditHistory: steps follow undo and redo,
unclaimed pushes are counted, and a re-serial in place counts once."""

from __future__ import annotations

from dataclasses import dataclass

from descape.edit_history import EditHistory
from descape.macro_recorder import MacroRecorder


@dataclass
class _Tile:
    terrain_id: int = 0
    elevation: int = 0
    layer: int = -1


def _setup(max_records: int = 500):
    history = EditHistory(max_records=max_records)
    tiles = [_Tile() for _ in range(4)]
    recorder = MacroRecorder()
    history.on_change = recorder.on_history_change
    recorder.start(history, "aoe2", False, (2, 2))
    return history, tiles, recorder


def _edit(history, tiles, label: str, value: int) -> None:
    def mutate():
        tiles[0].terrain_id = value

    history.apply(label, tiles, mutate)


def _step(recorder, n: int):
    recorder.begin_gesture()
    return recorder.note("click", {"mode": "terrain", "tool": "fill", "tile": [n, 0]})


def _record(history, tiles, recorder, n: int) -> None:
    recorder.begin_gesture()
    _edit(history, tiles, "Fill", n + 1)
    recorder.note("click", {"mode": "terrain", "tool": "fill", "tile": [n, 0]})


def _tiles_of(recorder) -> list[int]:
    return [step.data["tile"][0] for step in recorder.visible_steps()]


def test_undo_hides_redo_shows_and_a_new_edit_discards() -> None:
    history, tiles, recorder = _setup()
    _record(history, tiles, recorder, 1)
    _record(history, tiles, recorder, 2)
    history.undo(tiles)
    assert _tiles_of(recorder) == [1]
    history.redo(tiles)
    assert _tiles_of(recorder) == [1, 2]
    history.undo(tiles)
    _record(history, tiles, recorder, 3)
    history.undo(tiles)
    history.redo(tiles)
    assert _tiles_of(recorder) == [1, 3]


def test_a_redo_is_not_read_as_a_push() -> None:
    history, tiles, recorder = _setup()
    _record(history, tiles, recorder, 1)
    history.undo(tiles)
    history.redo(tiles)
    assert _tiles_of(recorder) == [1]
    assert recorder.stop().unrecorded == ()


def test_unclaimed_pushes_are_counted_by_label_and_undone_ones_are_not() -> None:
    history, tiles, recorder = _setup()
    _edit(history, tiles, "Move units", 5)
    _record(history, tiles, recorder, 1)
    _edit(history, tiles, "Unit Brush", 6)
    _edit(history, tiles, "Move units", 7)
    _edit(history, tiles, "Rotate", 8)
    history.undo(tiles)
    recording = recorder.stop()
    assert [s.data["tile"][0] for s in recording.steps] == [1]
    assert recording.unrecorded == (("Move units", 2), ("Unit Brush", 1))
    assert recording.unrecorded_text() == "Not recorded: Move units (2), Unit Brush (1)"


def test_an_unclaimed_push_undone_across_a_no_op_step_then_redone_is_counted() -> None:
    history, tiles, recorder = _setup()
    _edit(history, tiles, "Move units", 5)
    history.undo(tiles)
    _step(recorder, 1)
    history.redo(tiles)
    assert recorder.stop().unrecorded == (("Move units", 1),)


def test_a_history_reset_while_recording_keeps_the_steps() -> None:
    history, tiles, recorder = _setup()
    _record(history, tiles, recorder, 1)
    history.reset()
    _record(history, tiles, recorder, 2)
    assert _tiles_of(recorder) == [1, 2]


def test_a_push_at_a_tiny_cap_is_a_push_and_evicted_steps_stay_visible() -> None:
    history, tiles, recorder = _setup(max_records=2)
    for n in range(1, 6):
        _record(history, tiles, recorder, n)
    assert _tiles_of(recorder) == [1, 2, 3, 4, 5]
    assert recorder.stop().unrecorded == ()


def test_a_replace_top_counts_once() -> None:
    history, tiles, recorder = _setup()
    _record(history, tiles, recorder, 1)
    _edit(history, tiles, "Rotate", 9)
    for _value in (10, 11, 12):
        top = history.peek_undo()
        assert history.replace_top(top, type(top)(top.label, top.changes))
    recording = recorder.stop()
    assert recording.unrecorded == (("Rotate", 1),)
    assert [s.data["tile"][0] for s in recording.steps] == [1]


def test_a_no_push_step_is_kept_and_nothing_is_noted_after_stop() -> None:
    _history, _tiles, recorder = _setup()
    assert _step(recorder, 4) is not None
    recording = recorder.stop()
    assert [s.data["tile"][0] for s in recording.steps] == [4]
    assert not recorder.is_recording
    assert recorder.note("deselect", {}) is None


def test_a_stroke_without_a_touched_tile_is_nothing() -> None:
    _history, _tiles, recorder = _setup()
    recorder.open_stroke({"mode": "terrain", "tool": "draw"})
    assert recorder.take_stroke() is None
    recorder.open_stroke({"mode": "terrain", "tool": "draw"})
    recorder.stroke_event([(1, 1)], ["shift"], {"brush_size": 3})
    assert recorder.take_stroke()["events"] == [{"tiles": [[1, 1]], "mods": ["shift"], "options": {"brush_size": 3}}]
