"""Where the game moves an object that stands too close to the map edge (GH #152).

Qt-free leaf. Measured 2026-12-11 in AoE2:DE: three probe scenarios
(tools/gen_gh152_pair.py, 105 edge, corner and off-map probes over 16 kinds)
were opened in its Scenario Editor and saved untouched, and the read back
showed one rule, keyed by .dat fields the object catalog carries:

- A type-70 object with speed above 0 (Villager, Knight, Battering Ram, Lion, Hawk)
  closer to an edge than its `collision` size, or past it, lands at
  collision + 0.01 from that edge: the Villager (0.2) at 0.21 from 0.0, 0.15
  and from -0.5, the Lion (collision 0.25, clearance 0.5) at 0.26 while 0.45
  stays, the Hawk (collision 0.1, no clearance) at 0.11. The (0, 0) Villager
  landed at (0.21, 0.21).
- A type-10 object with interaction mode 4 (the Gold Mine) lands at exactly
  its collision, 0.5. Every one of those in the 21 loadable examples/ files
  sits at a tile centre, so this may be a tile-centre snap rather than a
  clamp; at the edge the two give the same point.
- Anything else stays wherever it is, even at 0.0 or half over the edge:
  Relic (speed 0), Flag A, Oak, Stump, Watch Tower, Mountain, and Barracks,
  Farm and Wonder footprints over the edge.

Over the corpus (2026-12-13), no object with speed above 0 is closer to an
edge than collision + 0.01. The rule reaches past the probed consts by
field: stone mines and forage bushes share the Gold Mine's type and
interaction mode, and are unprobed. The rule is a hand-measured fact about one
game's loader, so it is a games.PerGame table: an unmeasured game holds
None and available() is False.
"""

from __future__ import annotations

from collections.abc import Callable

from descape import game_dataset, games, object_catalog

# (half-extent x, half-extent y, pad): the game keeps the anchor `half + pad` from each edge.
EdgeBox = tuple[float, float, float]

_MOBILE_PAD = 0.01
# Every probe that moved was type 70; speed > 0 types 20, 30, 60 and 80 (waterfalls, fish, packed siege) are unprobed.
_MOBILE_TYPE = 70
_SNAP_TYPE = 10
_SNAP_INTERACTION = 4
# Stored positions are float32: a Villager the game wrote at 0.21 reads back as 0.2099999...
_SLACK = 1e-4


def _collision(entry: dict) -> tuple[float, float]:
    size = entry.get("collision", entry.get("clearance", (0.0, 0.0)))
    return float(size[0]), float(size[1])


def _aoe2_rule(entry: dict) -> EdgeBox | None:
    if entry.get("type") == _MOBILE_TYPE and entry.get("speed", 0) > 0:
        return (*_collision(entry), _MOBILE_PAD)
    if entry.get("type") == _SNAP_TYPE and entry.get("interaction") == _SNAP_INTERACTION:
        return (*_collision(entry), 0.0)
    return None


_RULE = games.PerGame(
    "map_edge: how the game moves an object near the map edge when it loads a scenario (measured)",
    {"aoe2": _aoe2_rule, "ror": None, "aoe1": None, "aoc": None, "hd": None},
)


@game_dataset.cache(maxsize=1)
def _objects() -> dict[int, dict]:
    return object_catalog.dat_objects()


def available() -> bool:
    """Whether the active game's edge rule was measured."""
    return _RULE.active() is not None


def edge_box(unit_const: int) -> EdgeBox | None:
    """`unit_const`'s (hx, hy, pad) under the active game's rule; None when the
    game leaves it where it stands, for an unknown const, or with no rule."""
    rule: Callable[[dict], EdgeBox | None] | None = _RULE.active()
    entry = _objects().get(unit_const)
    if rule is None or entry is None:
        return None
    return rule(entry)


def _clamp(v: float, keep: float, size: int) -> float:
    if keep * 2 >= size:
        return size / 2
    return min(max(v, keep), size - keep)


def landing(unit_const: int, x: float, y: float, w: int, h: int) -> tuple[float, float] | None:
    """Where the game puts the object at (x, y) on a w x h map; None when it stays."""
    box = edge_box(unit_const)
    if box is None:
        return None
    hx, hy, pad = box
    lx, ly = _clamp(x, hx + pad, w), _clamp(y, hy + pad, h)
    if abs(lx - x) <= _SLACK and abs(ly - y) <= _SLACK:
        return None
    return round(lx, 4), round(ly, 4)
