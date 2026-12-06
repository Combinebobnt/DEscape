"""Which macro steps made each history record, so rows already in Edit >
History can be saved as a macro (TASK-733). Qt-free; `ViewerWindow` owns one
`StepTagger` and calls it from the same hooks the recorder uses.

**A tag sits on each leaf record** (a composite's flattened children), as an
instance attribute `provenance` that `edit_history` never reads: a macro run's
`fold_since()` discards a top-level composite and keeps its leaves, so a tag
on the composite would not survive. A gesture's notes share one
`StepProvenance` object, reassigned to every leaf the gesture pushed on each
note, so extraction emits a gesture's steps once however many leaves it has.

**Tagging is always on**, recording or not. The tagger claims exactly the
records a recording would claim: those pushed since the gesture's begin, up to
the cursor, less a top record `replace_top()` re-serialed in place.
"""

from __future__ import annotations

from dataclasses import dataclass

from descape import macro_steps
from descape.edit_history import _flat_children
from descape.macro import MacroError, MacroStep
from descape.macro_recorder import is_reserial

SPAN_GAME_SWITCH = "These edits span a game-data switch: select edits from one side of it."
SPAN_MAP_SIZE = "These edits include a macro run recorded on another map size: save that run's steps on their own."


@dataclass(frozen=True, eq=False)
class StepProvenance:
    """The steps one gesture (or one replayed step) noted, and what they ran
    against. `region` is the committed region at the gesture's start, which a
    `REGION_KINDS` step reads; `map_size` is the map its positions mean."""

    steps: tuple[MacroStep, ...]
    game: str
    legacy: bool
    data_epoch: int
    map_size: tuple[int, int]
    region: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class Extraction:
    """What a History selection saves as: the steps oldest first, the rows that
    give none as (label, count), and a refusal that blocks the save, or ""."""

    steps: tuple[MacroStep, ...]
    unsaveable: tuple[tuple[str, int], ...]
    game: str
    legacy: bool
    map_size: tuple[int, int]
    refusal: str = ""


def records_since(history, mark: int, skip=frozenset()) -> list:
    """The applied records pushed since `mark` (a top_serial), oldest first, less those whose serial is in `skip`."""
    return [
        history.records[i]
        for i in range(history.cursor)
        if history.serial_at(i + 1) > mark and history.serial_at(i + 1) not in skip
    ]


def tag(records, provenance: StepProvenance) -> None:
    for record in records:
        for leaf in _flat_children(record):
            leaf.provenance = provenance


class StepTagger:
    """Builds a gesture's steps and tags the records it pushed, recording or not.
    Follows the history (`on_history_change()`) only to tell a `replace_top()`
    re-serial from a push, by the recorder's own rule."""

    def __init__(self) -> None:
        self._history = None
        self._mark: int | None = None
        self._region = None
        self._provenance: StepProvenance | None = None
        self._reserialed: set[int] = set()
        self._max_serial = 0
        self._seen: tuple[int, int | None, int] = (0, None, 0)

    def begin_gesture(self, history, region) -> None:
        self._mark = self._provenance = None  # A raise below leaves no gesture, so its note tags nothing
        self._history = history
        self._region = None if region is None else tuple(region)
        self._reserialed = set()
        self._max_serial = max(history.serial_at(len(history.records)), history.serial_at(0))
        self._see(history)
        self._mark = history.top_serial

    def on_history_change(self, history) -> None:
        if history is not self._history:
            return
        newest = history.serial_at(len(history.records))
        if newest > self._max_serial and history.records and is_reserial(history, *self._seen):
            self._reserialed.add(newest)
        self._max_serial = max(self._max_serial, newest, history.serial_at(0))
        self._see(history)

    def _see(self, history) -> None:
        cursor = history.cursor
        self._seen = (cursor, history.serial_at(cursor - 1) if cursor else None, history.top_serial)

    def note(self, kind: str, data: dict, game: str, legacy: bool, data_epoch: int, map_size, region=None) -> MacroStep:
        """Builds the step (MacroError if the format refuses it) and tags the gesture's
        records with every step it has noted so far. `region` overrides the begin's."""
        if self._history is None or self._mark is None:
            raise MacroError("a step was noted with no gesture begun")
        step = MacroStep(kind, data)
        held = self._provenance
        if region is None:
            region = self._region
        self._provenance = StepProvenance(
            (*(held.steps if held is not None else ()), step),
            game,
            legacy,
            data_epoch,
            tuple(map_size),
            None if region is None else tuple(region),
        )
        tag(records_since(self._history, self._mark, self._reserialed), self._provenance)
        return step


def _leaf_runs(record):
    """(provenance or None) per run of consecutive leaves sharing one tag object."""
    runs = []
    for leaf in _flat_children(record):
        provenance = getattr(leaf, "provenance", None)
        if runs and runs[-1] is provenance and provenance is not None:
            continue
        runs.append(provenance)
    return runs


def saveable(record) -> bool:
    """Whether a History row holds macro steps: any of its leaves tagged."""
    return any(getattr(leaf, "provenance", None) is not None for leaf in _flat_children(record))


def _region_step(region, map_size) -> MacroStep:
    if tuple(region) == (0, 0, *map_size):
        return MacroStep("select_all", {})
    return MacroStep("region", {"region": list(region)})


def extract(records, targets, cursor: int) -> Extraction:
    """The selection `targets` (cursor positions; record i is position i+1) of
    `records` as macro steps, oldest first. Undone rows are skipped and counted;
    a row with no tagged leaf is counted by its label. A `REGION_KINDS` step is
    preceded by its region whenever that differs from the last one emitted."""
    unsaveable: dict[str, int] = {}
    tags: list[StepProvenance] = []
    for target in sorted(set(targets)):
        if not 1 <= target <= len(records):
            continue
        record = records[target - 1]
        if target > cursor:
            unsaveable["Undone edits"] = unsaveable.get("Undone edits", 0) + 1
            continue
        runs = _leaf_runs(record)
        if None in runs:
            unsaveable[record.label] = unsaveable.get(record.label, 0) + 1
        for provenance in runs:
            if provenance is not None and (not tags or tags[-1] is not provenance):
                tags.append(provenance)
    counted = tuple(unsaveable.items())
    if not tags:
        return Extraction((), counted, "", False, (0, 0))
    first = tags[0]
    if any((t.game, t.legacy, t.data_epoch) != (first.game, first.legacy, first.data_epoch) for t in tags):
        return Extraction((), counted, first.game, first.legacy, first.map_size, SPAN_GAME_SWITCH)
    if any(t.map_size != first.map_size for t in tags):
        return Extraction((), counted, first.game, first.legacy, first.map_size, SPAN_MAP_SIZE)
    steps: list[MacroStep] = []
    region = None
    for provenance in tags:
        for step in provenance.steps:
            if step.kind in macro_steps.REGION_KINDS and provenance.region is not None and provenance.region != region:
                region = provenance.region
                steps.append(_region_step(region, first.map_size))
            steps.append(step)
            if step.kind == "transform":
                region = None  # A non-square turn moves the selection to the turned box
    return Extraction(tuple(steps), counted, first.game, first.legacy, first.map_size)
