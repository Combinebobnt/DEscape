"""Recording a macro: the steps a session's gestures note, kept in step with
undo and redo, and a count of the edits the recording could not capture.
Qt-free; `ViewerWindow` owns one and calls it from its handlers' commit points.

**A step is noted at its handler's commit point**, after the prompts and
refusals (`note()`). A gesture opens with `begin_gesture()`: any history push
since the last one that no step claimed is counted as unrecorded by its label,
so a Unit Brush stroke or a Move drag that garrisons units made mid-recording
shows in the save prompt ("Not recorded: Garrison units (3)") instead of vanishing.

**The recording follows the history.** Each step keeps the serial of the top
record when it was noted. Undo below it hides the step, Redo shows it again,
and a push while it is hidden discards it, as the push discards the redo. A
record that is gone keeps the visibility last seen: the cap evicts only
applied records, a push truncates only undone ones. A push is a serial newer
than any seen; a `replace_top()` re-serials the top in place (same cursor,
same record below) and counts once, under the replacing record's label; a
`discard_top()` takes its push back out, uncounted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from descape.macro import MacroStep


@dataclass
class _Entry:
    """A noted step, or (step None) a history push no step has claimed yet."""

    serial: int
    step: MacroStep | None = None
    label: str = ""
    visible: bool = True


@dataclass(frozen=True)
class Recording:
    """What a stopped recording holds: the visible steps, in order, and the
    unrecorded pushes as (label, count) in first-seen order."""

    steps: tuple[MacroStep, ...]
    unrecorded: tuple[tuple[str, int], ...]
    game: str
    legacy: bool
    map_size: tuple[int, int]

    def unrecorded_text(self, prefix: str = "Not recorded") -> str:
        if not self.unrecorded:
            return ""
        return f"{prefix}: " + ", ".join(f"{label} ({count})" for label, count in self.unrecorded)


@dataclass
class _Stroke:
    """A stroke step being built between press and release."""

    data: dict
    events: list = field(default_factory=list)
    # The option values in force after the last event, so an event stores only what changed.
    last: dict = field(default_factory=dict)


def is_reserial(history, seen_cursor: int, seen_below: int | None, seen_top: int) -> bool:
    """Whether the top record is `seen_top`'s record re-serialed in place by `replace_top()`
    (same cursor, same record below, the old serial gone), not a push."""
    cursor = history.cursor
    return cursor >= 1 and cursor == seen_cursor and history.serial_at(cursor - 1) == seen_below and history.position_of(seen_top) is None


def is_discard(history, seen_cursor: int, seen_below: int | None, seen_top: int) -> bool:
    """Whether `seen_top`'s record was removed unapplied by `discard_top()`: one
    position down, the record below now the top, nothing ahead, the old serial gone."""
    return (
        history.cursor == seen_cursor - 1
        and seen_below is not None
        and history.top_serial == seen_below
        and not history.can_redo
        and history.position_of(seen_top) is None
    )


class MacroRecorder:
    def __init__(self) -> None:
        self._history = None
        self._entries: list[_Entry] = []
        self._unrecorded: dict[str, int] = {}
        self._stroke: _Stroke | None = None
        self._game, self._legacy, self._map_size = "", False, (0, 0)
        self._max_serial = 0
        self._cursor, self._top, self._below = 0, 0, None

    @property
    def is_recording(self) -> bool:
        return self._history is not None

    @property
    def step_count(self) -> int:
        return sum(1 for e in self._entries if e.step is not None and e.visible)

    def visible_steps(self) -> tuple[MacroStep, ...]:
        return tuple(e.step for e in self._entries if e.step is not None and e.visible)

    def start(self, history, game: str, legacy: bool, map_size: tuple[int, int]) -> None:
        self._history = history
        self._entries, self._unrecorded, self._stroke = [], {}, None
        self._game, self._legacy, self._map_size = game, legacy, tuple(map_size)
        self._max_serial = max(history.serial_at(len(history.records)), history.serial_at(0))
        self._seen()

    def peek(self) -> Recording:
        """What stop() would return, the recording left running (a quit's save prompt can be cancelled)."""
        counts = dict(self._unrecorded)
        for entry in self._entries:
            if entry.step is None and entry.visible:
                counts[entry.label] = counts.get(entry.label, 0) + 1
        return Recording(self.visible_steps(), tuple(counts.items()), self._game, self._legacy, self._map_size)

    def stop(self) -> Recording:
        """Ends the recording; nothing is noted after this."""
        recording = self.peek()
        self._history = None
        self._entries, self._unrecorded, self._stroke = [], {}, None
        return recording

    def begin_gesture(self) -> None:
        """A recordable gesture starts: the pushes before it that no step claimed are unrecorded.
        An undone one stays pending, since a Redo can bring it back."""
        self._stroke = None
        kept = []
        for entry in self._entries:
            if entry.step is not None or not entry.visible:
                kept.append(entry)
            else:
                self._unrecorded[entry.label] = self._unrecorded.get(entry.label, 0) + 1
        self._entries = kept

    def note(self, kind: str, data: dict) -> MacroStep | None:
        """The gesture reached its commit point: its pushes are this step's. None when not recording."""
        if self._history is None:
            return None
        step = MacroStep(kind, data)
        self._entries = [e for e in self._entries if e.step is not None or not e.visible]
        self._entries.append(_Entry(self._history.top_serial, step))
        self._stroke = None
        return step

    def open_stroke(self, data: dict) -> None:
        """Opens whether or not a recording runs: a stroke made with none is still tagged (TASK-733)."""
        self._stroke = _Stroke(dict(data), last=dict(data.get("options", {})))

    def stroke_event(self, tiles, mods: list[str], options: dict | None) -> None:
        """One event's cursor tiles and modifier names; of `options` (the live
        values a mid-drag change can move, such as the wheel's brush size), only
        those that differ from the stroke's values so far are stored."""
        stroke = self._stroke
        if stroke is None or not tiles:
            return
        event = {"tiles": [list(tile) for tile in tiles], "mods": list(mods)}
        changed = {k: v for k, v in (options or {}).items() if stroke.last.get(k, object()) != v}
        if changed:
            event["options"] = changed
            stroke.last.update(changed)
        stroke.events.append(event)

    def release_options(self, options: dict) -> None:
        """A change made after the stroke's last event (TASK-793's Facing flip before the
        release): kept as the stroke's `release_options`, which a replay applies after
        the last event's tiles, as the hand drag had it."""
        stroke = self._stroke
        if stroke is None or not stroke.events:
            return
        changed = {k: v for k, v in options.items() if stroke.last.get(k, object()) != v}
        if changed:
            stroke.data["release_options"] = changed
            stroke.last.update(changed)

    @property
    def stroke_open(self) -> bool:
        return self._stroke is not None

    def take_stroke(self) -> dict | None:
        """The open stroke's data with its events, or None (nothing open, or no tile touched)."""
        stroke, self._stroke = self._stroke, None
        if stroke is None or not stroke.events:
            return None
        return {**stroke.data, "events": stroke.events}

    def on_history_change(self) -> None:
        history = self._history
        if history is None:
            return
        cursor = history.cursor
        newest = history.serial_at(len(history.records))
        # A reset() empties the history: its new origin is no push, and every record is gone.
        if is_discard(history, self._cursor, self._below, self._top):
            # Never applied as far as the document goes: no step and no unrecorded push (TASK-748).
            self._entries = [e for e in self._entries if e.serial != self._top]
        elif newest > self._max_serial and history.records:
            if is_reserial(history, self._cursor, self._below, self._top):
                for entry in self._entries:
                    if entry.serial == self._top:
                        entry.serial = newest
                        if entry.step is None:
                            # An unclaimed push names the record that replaced it (a paste step's own label).
                            entry.label = history.records[cursor - 1].label
            else:
                # A push discards what was undone, as it discards the redo.
                self._entries = [e for e in self._entries if e.visible]
                self._entries.append(_Entry(newest, label=history.records[-1].label))
        self._max_serial = max(self._max_serial, newest, history.serial_at(0))
        for entry in self._entries:
            position = history.position_of(entry.serial)
            if position is not None:
                entry.visible = position <= cursor
        self._seen()

    def _seen(self) -> None:
        history = self._history
        self._cursor = history.cursor
        self._top = history.top_serial
        self._below = history.serial_at(history.cursor - 1) if history.cursor else None
