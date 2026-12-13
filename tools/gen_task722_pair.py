#!/usr/bin/env python3
"""Writes a before/after .aoe2scenario pair asking the real AoE2:DE editor
whether the square DE bridge pieces (1x1 ends, rails, middles, cracked 2x2)
read right before and after a turn (TASK-722): each run one continuous
bridge, its end ramps dropping to land, its rails on its outer edges.

Both files go through the real write path, as tools/gen_task705_pair.py's do:
"before" is the source with three runs added over painted water
(batch_api.load(), UnitEditModel.add() and raw terrain, then
write_scenario()):

- stone (ab), three wide along x: 1839 ends frame 0 (inward +x) and frame 1
  (inward -x), 1842 middles frame 3 (solid, x) around one 1846 cracked 2x2
  frame 1 (x), 1847 rails frame 0 (-y edge) and frame 1 (+y edge);
- wood, one wide along y: 2037 ends frame 0 (+y) and frame 1 (-y), 2043
  middles frame 0 (y), 2081 rails frame 0 (-x) and frame 1 (+x);
- cd, one wide along y: 1992 end frame 3 (+y), 1995 middles, 1998 broken end
  frame 3 (-y).

Off to one side, outside the turned region: one 1839 and one 1847 stored as
5.0 (a value past their four frames, as two campaign placements store), with
frame 1 and frame 3 copies of each to their right for comparison.

"after" is that document with the region holding the three runs turned in
place by Rotate Group anticlockwise (r3), as the editor's Rotate Group on a
Select region does (region_transform.plan_in_place(), then the viewer's
setter order). The water turns with it.

Run from the repo root; output goes to build/task722/ (gitignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gen_task256_pair import _write, find_area
from gen_task705_pair import _paste_tiles, _turn

from descape import batch_api, bridge_piece_frames, region_transform, render_units
from descape.edit_history import EditHistory
from descape.mirror_tools import walls_are_radian
from descape.scenario_io import is_workshop_subscribed
from descape.scenario_write import WriteBlockedError, write_scenario
from descape.unit_model import UnitEditModel

SOURCE = ROOT / "examples" / "ring75_v0_scx_resaved.aoe2scenario"
OUT = ROOT / "build" / "task722"
PLAYER = 0
WATER = 1
REGION = 14


def _runs() -> dict[str, list[tuple[int, int, int, int, int]]]:
    """(const, frame, x, y, span) per piece, region-local tile corners."""
    stone = [(1839, 0, 1, y, 1) for y in (2, 3, 4)] + [(1839, 1, 7, y, 1) for y in (2, 3, 4)]
    stone += [(1846, 1, 3, 2, 2)]
    stone += [(1842, 3, x, y, 1) for x in (2, 5, 6) for y in (2, 3, 4)] + [(1842, 3, x, 4, 1) for x in (3, 4)]
    stone += [(1847, 0, x, 1, 1) for x in range(1, 8)] + [(1847, 1, x, 5, 1) for x in range(1, 8)]
    wood = [(2037, 0, 10, 1, 1), (2037, 1, 10, 6, 1)] + [(2043, 0, 10, y, 1) for y in range(2, 6)]
    wood += [(2081, 0, 9, y, 1) for y in range(1, 7)] + [(2081, 1, 11, y, 1) for y in range(1, 7)]
    cd = [(1992, 3, 4, 8, 1), (1998, 3, 4, 12, 1)] + [(1995, k % 2, 4, 9 + k, 1) for k in range(3)]
    return {"stone": stone, "wood": wood, "cd": cd}


# (const, stored rotation, local x, y): the wrap comparison, outside the region.
WRAP = [(1839, 5.0, 16, 2), (1839, 1.0, 18, 2), (1839, 3.0, 20, 2), (1847, 5.0, 16, 5), (1847, 1.0, 18, 5), (1847, 3.0, 20, 5)]
# Water per run, local (x0, y0, x1, y1) half-open.
WATER_RECTS = [(2, 1, 7, 6), (9, 2, 12, 6), (3, 9, 6, 12)]


def check_run(name: str, units) -> list[str]:
    """An end's inward vector points at the deck's centre, a rail's edge away
    from it, and a middle's axis is the run's (the axis its ends differ on)."""
    frames = [bridge_piece_frames.frames(u.unit_const)[int(u.rotation)] for u in units]
    deck = [u for u, f in zip(units, frames, strict=True) if f[0] != bridge_piece_frames.EDGE]
    ends = [u for u, f in zip(units, frames, strict=True) if f[0] == bridge_piece_frames.END]
    cx, cy = sum(u.x for u in deck) / len(deck), sum(u.y for u in deck) / len(deck)
    low, high = min(ends, key=lambda u: (u.x, u.y)), max(ends, key=lambda u: (u.x, u.y))
    axis = "x" if abs(high.x - low.x) > abs(high.y - low.y) else "y"
    problems = []
    for u, entry in zip(units, frames, strict=True):
        if len(entry) == 1:
            continue
        if isinstance(entry[1], str):
            if entry[1] != axis:
                problems.append(f"{name}: {u.unit_const} frame {int(u.rotation)} at ({u.x}, {u.y}) is axis {entry[1]}, run {axis}")
            continue
        (vx, vy) = entry[1]
        dot = vx * (cx - u.x) + vy * (cy - u.y)
        if (dot <= 0) if entry[0] == bridge_piece_frames.END else (dot >= 0):
            problems.append(f"{name}: {entry[0]} {u.unit_const} frame {int(u.rotation)} at ({u.x}, {u.y}) faces wrong")
    return problems


def write_pair(source: Path, out: Path) -> int:
    if is_workshop_subscribed(out):
        raise WriteBlockedError(f"Refusing to write into a subscribed-mods (mods/subscribed/) folder: {out}")
    if not source.is_file():
        print(f"missing source: {source}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    before_path, after_path = out / "before.aoe2scenario", out / "after.aoe2scenario"

    loaded = batch_api.load(source)
    mm = loaded.map_manager
    ax, ay = find_area(loaded)
    rect = (ax, ay, ax + REGION, ay + REGION)
    model = UnitEditModel(loaded)
    history = EditHistory()
    model.begin_unit_edit([PLAYER])
    for x0, y0, x1, y1 in WATER_RECTS:
        for ty in range(ay + y0, ay + y1):
            for tx in range(ax + x0, ax + x1):
                mm.terrain[ty * mm.map_width + tx].terrain_id = WATER
    runs = {
        name: [
            model.add(PLAYER, const, *render_units.span_anchor(ax + x, ay + y, span, span), rotation=float(frame))
            for const, frame, x, y, span in pieces
        ]
        for name, pieces in _runs().items()
    }
    for const, rotation, x, y in WRAP:
        model.add(PLAYER, const, ax + x + 0.5, ay + y + 0.5, rotation=rotation)
    model.commit_unit_edit("TASK-722 pair layout", history)
    problems = [p for name, units in runs.items() for p in check_run(f"before {name}", units)]
    write_scenario(loaded, before_path, backup=False, units=model)
    refs = {name: [u.reference_id for u in units] for name, units in runs.items()}
    members = [u for units in runs.values() for u in units]
    before = {u.reference_id: (u.unit_const, u.x, u.y, u.rotation) for u in members}

    file_radian = walls_are_radian(u for units in loaded.unit_manager.units for u in units)
    plan = _turn(mm, loaded, members, rect, region_transform.ROTATE_CCW, file_radian)
    model.begin_unit_edit([PLAYER], fields_only=True)
    _write(model, members, plan)
    model.commit_unit_edit("TASK-722 turn", history)
    _paste_tiles(mm, loaded, plan)
    write_scenario(loaded, after_path, backup=False, units=model)

    reread = batch_api.load(after_path)
    by_ref = {u.reference_id: u for units in reread.unit_manager.units for u in units}
    for name, ids in refs.items():
        units = [by_ref.get(i) for i in ids]
        if None in units:
            problems.append(f"{name}: a reference_id is missing after the turn")
            continue
        problems += [f"{name}: {u.unit_const} changed const" for u in units if u.unit_const != before[u.reference_id][0]]
        problems += check_run(f"after {name}", units)

    print(f"wrote {before_path}\nwrote {after_path}\n")
    print(f"Source {source.name}, all GAIA. Turned region tiles x {rect[0]}..{rect[2] - 1}, y {rect[1]}..{rect[3] - 1},")
    print("Rotate Group anticlockwise.")
    print(f"Wrap comparison (not turned), row y {ay + 2}: 1839 stored 5.0 at x {ax + 16}, frame 1 at x {ax + 18}, frame 3 at x {ax + 20};")
    print(f"row y {ay + 5}: 1847 the same.")
    for name, ids in refs.items():
        changed = sum(1 for i in ids if i in by_ref and by_ref[i].rotation != before[i][3])
        print(f"{name}: {len(ids)} pieces, {changed} with a new frame")
    if problems:
        print("\nREAD-BACK FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print("\nread-back: consts and reference_ids kept; before and after, every end faces its deck,")
    print("every rail faces away from it and every middle's axis is its run's")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    return write_pair(args.source, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
