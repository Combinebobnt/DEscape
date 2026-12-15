"""A public source map for tools/gen_wedge_review_pack.py's `--check`.

The pack's registered source is a private scenario, so the full suite builds
one instead: a committed blank map painted with seeded random terrain blocks,
so no turn or reflection matches itself, and a castle, two gates in different
orientations and a stone wall run, all inside the 6-way copy's source wedge.

Seed 1 on blank 120x120 printed (2026-12-15):
    symmetry: source turn 60 0.142, turn 120 0.135, turn 180 0.116, reflect 4 0.144, reflect 0 0.138, reflect 2 0.164
    wedges: clean TTTTTT, one-flipped TTTFTT, kaleidoscope TFTFTF
    reach: kaleidoscope -> a 6722px/2443max, one-flipped -> a 1749px/1749max

Run as `python -m testkit.wedge_source OUT`, in a child, since load()
activates the game in the process that runs it.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLANK = ROOT / "tests" / "fixtures" / "real_blank_120x120_v159.aoe2scenario"
SEED = 1
BLOCK = 4
# Plain land and water terrains with real textures, so the minimap uses their averages.
TERRAINS = (0, 1, 2, 3, 6, 9, 14, 23)
CASTLE, GATE, WALL = 82, 64, 117
ROTATIONAL, SOURCE_WEDGE = 11, 0


def _wedge_point(n: int, radius: float, offset_deg: float = 0.0) -> tuple[float, float]:
    """A tile-space point on the source wedge's bisector (turned by offset), `radius` tiles out."""
    from descape import mirror_tools

    spec = mirror_tools.MODE_BY_ID[ROTATIONAL].angular
    a = math.radians(spec.start_degrees + 180.0 / spec.wedges + offset_deg)
    return n / 2 + radius * math.cos(a), n / 2 + radius * math.sin(a)


def build(path: Path, seed: int = SEED) -> Path:
    """Writes the source map to `path` and returns it. Needs the install only
    through the caller (the pack's own minimap colours)."""
    from descape import batch_api, gate_orientation, mirror_tools, render_units
    from descape.terrain_palette import tile_span

    scenario = batch_api.load(str(BLANK))
    mm = scenario.map_manager
    n = mm.map_width
    rng = random.Random(seed)
    for by in range(0, n, BLOCK):
        for bx in range(0, n, BLOCK):
            terrain = rng.choice(TERRAINS)
            for y in range(by, min(n, by + BLOCK)):
                for x in range(bx, min(n, bx + BLOCK)):
                    batch_api.set_terrain(mm.get_tile(x, y), terrain)
    spec = mirror_tools.MODE_BY_ID[ROTATIONAL].angular
    units = batch_api.UnitEditModel(scenario)
    gate_b = gate_orientation.cycle_const(GATE, gate_orientation.QUARTER_TURN_STEPS)
    placed = []
    for const, radius, offset in ((CASTLE, 30, 0), (GATE, 44, -8), (gate_b, 44, 8)):
        sx, sy = tile_span(const, render_units.NON_BUILDING_SPAN)
        cx, cy = _wedge_point(n, radius, offset)
        x, y = render_units.span_anchor(math.floor(cx - sx / 2), math.floor(cy - sy / 2), sx, sy)
        placed.append(units.add(1, const, x, y))
    wx, wy = _wedge_point(n, 20, 0)
    placed.extend(units.add(1, WALL, math.floor(wx) + i + 0.5, math.floor(wy) + 0.5) for i in range(5))
    for unit in placed:
        if spec.sector(*mirror_tools.doubled(int(unit.x), int(unit.y), n)) != SOURCE_WEDGE:
            raise RuntimeError(f"unit {unit.unit_const} at ({unit.x}, {unit.y}) is outside the source wedge")
    batch_api.save(scenario, str(path), units=units)
    return path


if __name__ == "__main__":
    import sys
    import tempfile

    from testkit import settings_isolation

    settings_isolation.isolate_settings(Path(tempfile.mkdtemp(prefix="wedge_source_")))
    build(Path(sys.argv[1]))
