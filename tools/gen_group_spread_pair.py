#!/usr/bin/env python3
"""Writes a before/after .aoe2scenario pair asking the real AoE2:DE editor
whether a unit group spread by its selection handles (TASK-255) reads right:
the buildings sit on their footprints and the units stand where DEscape shows
them.

Both files go through the GUI's own path in an offscreen ViewerWindow (the
config sent to a throwaway directory): the layout is added through the
window's unit edit, "before" is written by the window's Save writer, then
ViewerWindow.on_group_spread() runs on the selection with its box doubled on
x only (refusals, the garrison riding with its host, the one undo record), and
"after" is written the same way. The source is ring75, as for
tools/gen_task256_pair.py, whose area finder this reuses.

The group, all player 1, in the first flat, empty, dry area out from the map
centre (box x 2..11 and y 1..7 of that area, 10 x 7 tiles):

- a House on the box's west side, which the spread leaves where it is;
- a Barracks (3x3) off the box's centre: its footprint's low corner scales
  with the box and rounds to a whole tile, so it keeps its .5 anchor;
- an off-parity House, its anchor half a tile east of a House's usual whole
  tile: the spread keeps that half-tile offset (group_spread._axis());
- a Castle (4x4) on the box's east side, holding a Villager;
- two Knights facing each other.

Run from the repo root; output goes to build/group_spread/ (gitignored).
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gen_task256_pair import SOURCE, find_area

from descape import render_units, unit_pick, unit_rotation
from descape.scenario_io import is_workshop_subscribed
from descape.scenario_write import WriteBlockedError
from descape.selection_handles import KIND_GROUP
from testkit import qt_window, settings_isolation

OUT = ROOT / "build" / "group_spread"
PLAYER = 1
KNIGHT, VILLAGER, HOUSE, BARRACKS, CASTLE = 38, 83, 70, 12, 82


def _facing(unit_const: int, step: int) -> float:
    """Frame `step` of the const's own facing grid, so the game draws it exactly."""
    return step * 2 * math.pi / unit_rotation.angle_count_for(unit_const)


def _layout(ax: int, ay: int) -> list[tuple[int, float, float, float, int | None]]:
    """(const, x, y, rotation, holder index or None), in add order."""
    half = unit_rotation.angle_count_for(KNIGHT) // 2
    off_x, off_y = render_units.span_anchor(ax + 5, ay + 1, 2, 2)
    return [
        (HOUSE, *render_units.span_anchor(ax + 2, ay + 2, 2, 2), 0.0, None),
        (BARRACKS, *render_units.span_anchor(ax + 5, ay + 4, 3, 3), 0.0, None),
        (CASTLE, *render_units.span_anchor(ax + 8, ay + 1, 4, 4), 0.0, None),
        (VILLAGER, *render_units.span_anchor(ax + 8, ay + 1, 4, 4), 0.0, 2),
        (HOUSE, off_x + 0.5, off_y, 0.0, None),
        (KNIGHT, ax + 3.5, ay + 7.5, _facing(KNIGHT, 0), None),
        (KNIGHT, ax + 6.5, ay + 7.5, _facing(KNIGHT, half), None),
    ]


def _add(window, placements):
    model = window._ensure_unit_edits()
    added = []
    with window._unit_edit(model, "TASK-255 pair layout", [PLAYER]):
        for const, x, y, rotation, holder in placements:
            inside = -1 if holder is None else added[holder].reference_id
            added.append(model.add(PLAYER, const, x, y, rotation=rotation, garrisoned_in_id=inside))
    return added


def _snapshot(units) -> list[tuple]:
    return [(u.reference_id, u.unit_const, u.x, u.y, u.rotation, u.garrisoned_in_id) for u in units]


def _drive(window, source: Path, before_path: Path, after_path: Path) -> int:
    window.load_scenario(source)
    if window.scenario is None:
        print(f"failed to load {source}", file=sys.stderr)
        return 1
    window.mode_combo.setCurrentText("Units")
    window._on_tool_selected("select")
    ax, ay = find_area(window.scenario)
    units = _add(window, _layout(ax, ay))
    window._write_document(str(before_path), backup=False)
    before = _snapshot(units)

    top = [u for u in units if u.garrisoned_in_id == -1]
    window._selection = [unit_pick.unit_key(PLAYER, u) for u in top]
    window._refresh_selection_view()
    spec = window.map_view.selection_handle_spec()
    if spec is None or spec.kind != KIND_GROUP:
        print(f"no group handles on the selection: {spec}", file=sys.stderr)
        return 1
    x0, y0, x1, y1 = spec.rect
    records = len(window.edit_history.records)
    window.on_group_spread((x0, y0, x1 + (x1 - x0), y1))
    status = window.status_log.toPlainText().splitlines()[-1]
    print(f"status: {status}")
    if len(window.edit_history.records) != records + 1:
        print(f"the spread wrote no record (status: {status})", file=sys.stderr)
        return 1
    window._write_document(str(after_path), backup=False)

    print(f"wrote {before_path}\nwrote {after_path}\n")
    print(f"Source {source.name}, all player {PLAYER}. Group box tiles x {x0}..{x1 - 1}, y {y0}..{y1 - 1},")
    print(f"spread to x {x0}..{x1 + (x1 - x0) - 1} (doubled east, y unchanged). Each unit keeps its id,")
    print("facing and type; only x changes. The Villager stays garrisoned in the Castle.")
    print("Look at: every building on its footprint (the off-parity House included) and nothing overlapping.")
    print("ref     const  (x, y) before -> after          rotation  garrisoned_in")
    for (ref, const, bx, by, rot, held), unit in zip(before, units, strict=True):
        print(f"{ref:6d}  {const:5d}  ({bx:6.2f}, {by:6.2f}) -> ({unit.x:6.2f}, {unit.y:6.2f})  {rot:8.4f}  {held}")
    return 0


def write_pair(source: Path, out: Path) -> int:
    if is_workshop_subscribed(out):
        raise WriteBlockedError(f"Refusing to write into a subscribed-mods (mods/subscribed/) folder: {out}")
    if not source.is_file():
        print(f"missing source: {source}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    qt_window.ensure_qapp()
    settings_isolation.pin_install_path()
    with tempfile.TemporaryDirectory(prefix="gen_group_spread_pair_") as tmp:
        settings_isolation.isolate_settings(Path(tmp))
        from descape.viewer import ViewerWindow

        window = ViewerWindow()
        window.show()
        try:
            return _drive(window, source, out / "before.aoe2scenario", out / "after.aoe2scenario")
        finally:
            window.edit_history.mark_saved()
            window.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    return write_pair(args.source, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
