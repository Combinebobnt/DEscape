#!/usr/bin/env python3
"""Writes a before/after .aoe2scenario pair for confirming Import Triggers
from Scenario (GH #318) in AoE2:DE. The after file goes through the real
path: trigger_import.read_source() and take_block(), paste_into() inside
TriggerEditModel.structural_edit() with the display order kept as the viewer
keeps it (no current trigger, so the block lands last), then
scenario_write.write_scenario().

- dospilas_before: F7_2_Dos Pilas (648) (1.55) through a zero-edit write.
- dospilas_after: the same with York's linked block imported from
  F7_3_York (865) (1.55, same version): War Bulgarians, Destroy Castle 1-3 and
  [D] Free Imperial Age Upgrade, picked as Select Linked would from War
  Bulgarians. Its effects select York units (cleared on import) and use York's
  named variable BulgariansAwareness (named in the after file).

Writes into build/gh318_pair/, which is gitignored.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from AoE2ScenarioParser.objects.managers.trigger_manager import get_trigger_referencing_ce

from descape import trigger_clipboard, trigger_import
from descape.scenario_io import load_map_and_units, parse_triggers
from descape.scenario_write import write_scenario
from descape.trigger_model import TriggerEditModel, display_order_with_block_inserted

EXAMPLES = ROOT / "examples"
OUT = ROOT / "build" / "gh318_pair"
DEST = EXAMPLES / "F7_2_Dos Pilas (648).aoe2scenario"
SOURCE = EXAMPLES / "F7_3_York (865).aoe2scenario"
SEED = "War Bulgarians"
_KEEP_ALIVE: list = []  # the library's scenario store is weak


def _load(path: Path):
    loaded = load_map_and_units(path)
    _KEEP_ALIVE.append(loaded)
    return loaded


def main() -> int:
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    write_scenario(_load(DEST), OUT / "dospilas_before.aoe2scenario", backup=False)

    dest = _load(DEST)
    parse_triggers(dest)  # A parsed first, as the command does, so reactivate() restores it
    source = trigger_import.read_source(SOURCE, dest, parse=lambda loaded: parse_triggers(loaded, freeze=False))
    seed = next(r.index for r in source.rows if r.name == SEED)
    indices = sorted(trigger_import.linked_closure(source, [seed]))
    block = trigger_import.take_block(source, indices)

    model = TriggerEditModel(dest)
    before = len(model.manager().triggers)
    results = []

    def paste(m) -> None:
        before_order = list(m.trigger_display_order)
        result = trigger_clipboard.paste_into(m, block, doc_id="dest", scenario_version=dest.vocabulary_version)
        results.append(result)
        new_indices = list(range(before, before + len(result.triggers)))
        m.trigger_display_order = display_order_with_block_inserted(before_order, new_indices, None)

    model.structural_edit(paste)
    out = OUT / "dospilas_after.aoe2scenario"
    write_scenario(dest, out, backup=False, triggers=model)
    print(trigger_clipboard.paste_report(results[0], SOURCE.name))

    reloaded = parse_triggers(_load(out))
    pasted = list(reloaded.triggers[before:])
    print(f"{out.name}: {len(pasted)} triggers imported after the {before} already there (from list index {before})")
    for offset, trigger in enumerate(pasted):
        links = [ce.trigger_id for ce in get_trigger_referencing_ce(trigger)]
        units = sum(len(getattr(e, "selected_object_ids", None) or []) for e in trigger.effects)
        print(f"  [{before + offset}] {trigger.name!r}: links -> {links}, selected units {units}")
    print("  variables:", {v.variable_id: v.name for v in reloaded.variables})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
