"""GH #318's Import Triggers from Scenario: triggers copied from a file that is
not open, fed into the trigger paste funnel (trigger_clipboard.paste_into()).

The source file (B) loads and parses headlessly beside the open document (A).
That flips the library's process-global state to B: the per-version
condition/effect defaults and the trigger classes' version gating (docs: the
"Loading a second file" trap). read_source() therefore always ends with
scenario_io.reactivate(A), in a `finally`, a failed or cancelled read included.
A must already be parsed, or the reactivate has no class state to restore.
Everything after it (the picker's rows, take_block()'s deepcopies) reads B's
triggers under A's state, which copies them unchanged.

B is never activated as a game: its game comes from game_dataset.file_game()
and is stamped on the block, so A's view never switches and a B of another
game is refused at paste like any copied block. B is only read, through a bare
load_map_and_units(), so a version DEscape cannot open raises here as it does
for File > Open."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from AoE2ScenarioParser.objects.managers.trigger_manager import get_trigger_referencing_ce

from descape import game_dataset, scenario_io, trigger_clipboard, trigger_organize
from descape.scenario_io import LoadedScenario, UnsupportedStructureVersion

DOC_ID_PREFIX = "import:"


class ImportRefused(Exception):
    """A source file whose triggers cannot be imported; str() is the user-facing reason."""


@dataclass(frozen=True)
class SourceRow:
    index: int  # list index in B
    name: str
    enabled: bool
    conditions: int
    effects: int
    divider: bool
    section: int | None  # the list index of the divider heading its section; None for a divider or the leading section


@dataclass
class ImportSource:
    path: Path
    loaded: LoadedScenario  # held so the library's weak scenario store keeps B alive
    manager: Any
    rows: tuple[SourceRow, ...]  # display order
    dataset: str
    doc_id: str


def read_source(path: str | Path, active: LoadedScenario, *, parse: Callable[[LoadedScenario], Any]) -> ImportSource:
    """Load and parse `path` with `parse`, then make `active` the library's
    document again, whatever happened. Raises ImportRefused for a file whose
    triggers DEscape cannot import; anything else (a damaged file, a cancel)
    propagates."""
    path = Path(path)
    try:
        try:
            loaded = scenario_io.load_map_and_units(path)
        except UnsupportedStructureVersion as e:
            raise ImportRefused(f"Can't import from {path.name}: unsupported scenario version {e.scenario_version}.") from None
        if loaded.source_format.legacy:
            raise ImportRefused(
                f"{path.name} is an older-format scenario ({loaded.source_format.display_name}), "
                "whose triggers can't be imported into an AoE2:DE one."
            )
        manager = parse(loaded)
        if manager is None:
            raise ImportRefused(f"{path.name} has no triggers DEscape can read.")
        if not manager.triggers:
            raise ImportRefused(f"{path.name} has no triggers.")
        rows = _rows(manager)
    finally:
        scenario_io.reactivate(active)
    return ImportSource(path, loaded, manager, rows, game_dataset.file_game(loaded).id, DOC_ID_PREFIX + uuid4().hex)


def _rows(manager: Any) -> tuple[SourceRow, ...]:
    triggers = list(manager.triggers)
    names = [t.name or "" for t in triggers]
    order = list(manager.trigger_display_order)
    section_of = {i: s.header_index for s in trigger_organize.sections(names, order) for i in s.member_indices}
    return tuple(
        SourceRow(
            index=i,
            name=names[i],
            enabled=bool(triggers[i].enabled),
            conditions=len(triggers[i].conditions),
            effects=len(triggers[i].effects),
            divider=trigger_organize.is_divider(names[i]),
            section=section_of.get(i),
        )
        for i in order
    )


def linked_closure(source: ImportSource, indices: Iterable[int]) -> set[int]:
    """`indices` plus every trigger they (de)activate or test, transitively."""
    triggers = list(source.manager.triggers)
    found = set(indices)
    pending = list(found)
    while pending:
        for ce in get_trigger_referencing_ce(triggers[pending.pop()]):
            target = ce.trigger_id
            if 0 <= target < len(triggers) and target not in found:
                found.add(target)
                pending.append(target)
    return found


def take_block(source: ImportSource, indices: Iterable[int]) -> trigger_clipboard.TriggerBlock:
    """A paste-ready block of B's triggers at `indices`, stamped with B's game and file name."""
    block = trigger_clipboard.copy_block(
        source.manager, list(indices), doc_id=source.doc_id, scenario_version=source.loaded.vocabulary_version
    )
    return dataclasses.replace(block, dataset=source.dataset, source_name=source.path.name)
