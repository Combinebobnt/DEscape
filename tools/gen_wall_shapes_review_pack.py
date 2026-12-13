#!/usr/bin/env python3
"""Review packs for wall shapes drawn from neighbours: does a wall read as one
continuous line with posts only where it turns or ends.

Two packs, same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md):

- `objects_v` (`--pack junctions`): a corpus radian file's two walls that meet
  a diagonal run's interior with one orthogonal stub, drawn as the run piece.
- `objects_w` (`--pack shapes`): the Unit Shape wall drags of
  tools/gen_wall_run_pair.py's GH #365 scene, in an integer and a radian file,
  regenerated through that tool's own write path at run time.

Frames draw terrain, elevation and the wall-connector family only: a copy of
the scenario keeps only connector units, which alone decide every wall's
neighbour mask and the file's radian verdict, so no drawn shape changes
(`--check` asserts it per reference id). Rendered off-engine through the
app's Stepped chunk cache with sprites on, under isolated settings. Needs
examples/ and a configured AoE2:DE install.

Run:
    tools/gen_wall_shapes_review_pack.py --pack junctions --out-dir /tmp/somewhere
    tools/gen_wall_shapes_review_pack.py --pack junctions --replica 1
    tools/gen_wall_shapes_review_pack.py --pack junctions --inject old-table
    tools/gen_wall_shapes_review_pack.py --pack junctions --check      # writes only throwaway $TMPDIR files

Writes <out-dir>/<pack id>/<opaque token>/ (default build/review_pack/, gitignored).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from descape import iso_geometry, render_cache, render_iso, render_paint, render_units, unit_sprites
from descape.scenario_io import load_map_and_units
from testkit import review_pack as rp
from testkit import settings_isolation
from testkit.render_family import RENDER, patch

OUT_DIR = grp.OUT_DIR
EXAMPLES = ROOT / "examples"
JUNCTION_FILE = "C2_ElCid_coop_2_v0_13.aoe2scenario"
# The two walls with one orthogonal neighbour plus an exact diagonal pair (TASK-581's masks).
JUNCTION_TILES = ((54, 153), (27, 112))
# A 3x3-tile neighbourhood: at 7x7, round 1 read frame a's screen-stacked post pairs as touching on clean.
JUNCTION_RADIUS = 1
CONTROL_AVOID_RADIUS = 4
CONTROL_PIECES = 6
CONTROL_MIN_RUN = 8
CONTROL_CLEARANCE = 3
_W, _E, _N, _S = unit_sprites.WEST, unit_sprites.EAST, unit_sprites.NORTH, unit_sprites.SOUTH
_STRAIGHT = (_W | _E, _N | _S)
_BAND_MIN = rp.MIN_LONG_EDGE
HOUSE = 70
HOUSES = 8
_PAD_PX = 20


@cache
def _isolated() -> Path:
    """Pins the install, then points settings at a throwaway config, once:
    tile_pixels_for_map() follows the graphics-quality setting."""
    if settings_isolation.pin_install_path() is None:
        raise SystemExit("needs a configured AoE2:DE install for the wall art and terrain textures")
    tmp = Path(tempfile.mkdtemp(prefix="objects_pack_"))
    settings_isolation.isolate_settings(tmp)
    return tmp


# ------------------------------------------------------------------ scenes


@dataclass
class _Scene:
    """A loaded scenario and its connector-only copy, which every frame renders."""

    name: str
    loaded: object
    filtered: SimpleNamespace = field(init=False)

    def __post_init__(self):
        self.filtered = _connectors_only(self.loaded)

    @property
    def size(self) -> tuple[int, int]:
        mm = self.loaded.map_manager
        return mm.map_width, mm.map_height

    def key_of(self, reference_id: int) -> tuple[int, int]:
        """(player_id, index in that player's filtered list) of a unit, the overrides' key."""
        for pid, units in enumerate(self.filtered.unit_manager.units):
            for i, unit in enumerate(units):
                if unit.reference_id == reference_id:
                    return pid, i
        raise KeyError(reference_id)

    def unit_at(self, tile: tuple[int, int]):
        """The wall-family unit anchored on `tile` in the filtered copy."""
        w, h = self.size
        for pid, units in enumerate(self.filtered.unit_manager.units):
            for i, unit in enumerate(units):
                if not unit_sprites.rotation_variant_eligible(unit.unit_const):
                    continue
                bounds = render_units.unit_tile_bounds(unit, w, h)
                if bounds is not None and (bounds[0], bounds[2]) == tile:
                    return pid, i, unit
        raise KeyError(tile)


def _connectors_only(loaded) -> SimpleNamespace:
    keep = unit_sprites.wall_connector_consts()
    units = [[u for u in units if u.unit_const in keep] for units in loaded.unit_manager.units]
    return SimpleNamespace(
        map_manager=loaded.map_manager,
        unit_manager=SimpleNamespace(units=units),
        team_indices=loaded.team_indices,
        player_colors=loaded.player_colors,
        _base=loaded,
    )


def _drawn_by_ref(scenario) -> tuple[dict[int, int], bool]:
    """reference_id -> drawn shape of every wall-family unit (override, else
    its stored index), plus the file's radian verdict, through the render's
    own uncached walk. A duck-typed stand-in has no unit_gen, so no memo."""
    overrides, radian = render_units._wall_overrides_and_verdict_uncached(scenario)
    out = {}
    for pid, units in enumerate(scenario.unit_manager.units):
        for i, unit in enumerate(units):
            if not unit_sprites.rotation_variant_eligible(unit.unit_const):
                continue
            drawn = overrides.get((pid, i))
            if drawn is None:
                drawn = unit_sprites.variant_index(render_units.stored_rotation(pid, unit), 5)
            out[unit.reference_id] = int(drawn)
    return out, radian


def _plain(loaded) -> SimpleNamespace:
    """The loaded scenario as a stand-in with no unit_gen, so its overrides compute fresh."""
    return SimpleNamespace(
        map_manager=loaded.map_manager,
        unit_manager=loaded.unit_manager,
        team_indices=loaded.team_indices,
        player_colors=loaded.player_colors,
    )


def _filter_failures(scene: _Scene) -> list[str]:
    """The connector filter changes no drawn shape and not the radian verdict."""
    full, full_radian = _drawn_by_ref(_plain(scene.loaded))
    kept, kept_radian = _drawn_by_ref(scene.filtered)
    out = []
    if full_radian != kept_radian:
        out.append(f"{scene.name}: filtering flips the radian verdict ({full_radian} -> {kept_radian})")
    if full != kept:
        moved = sorted(ref for ref in full if full[ref] != kept.get(ref))
        out.append(f"{scene.name}: filtering changes {len(moved)} drawn shape(s), first ids {moved[:5]}")
    print(f"filter: {scene.name} {len(kept)} walls, radian {kept_radian}, shapes equal {full == kept}")
    return out


@cache
def _junction_scene() -> _Scene:
    return _Scene("junction file", load_map_and_units(str(EXAMPLES / JUNCTION_FILE)))


@cache
def _shape_scenes() -> dict[str, tuple[_Scene, _Scene]]:
    """Encoding -> (before, after) of tools/gen_wall_run_pair.py's GH #365
    scene, written at HEAD by that tool's own _shape_case() into a temp dir,
    so the frames are the bytes the pair hands the editor."""
    import gen_wall_run_pair as pair

    out = Path(tempfile.mkdtemp(prefix="objects_scene_"))
    saved = pair.OUT
    pair.OUT = out
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for label, name in pair.SHAPE_CASES:
                pair._shape_case(label, name)
    finally:
        pair.OUT = saved
    scenes = {}
    for label, _name in pair.SHAPE_CASES:
        kind = label.rsplit("_", 1)[1]
        scenes[kind] = tuple(
            _Scene(f"{kind} {side}", load_map_and_units(str(out / f"{label}_{side}.aoe2scenario")))
            for side in ("before", "after")
        )
    return scenes


@dataclass(frozen=True)
class _Shape:
    name: str
    walls: dict  # anchor tile -> reference_id, the walls the drag placed


def _wall_refs(scene: _Scene) -> dict[int, tuple[tuple[int, int], float]]:
    """reference_id -> (anchor tile, stored rotation) of every wall-family unit."""
    w, h = scene.size
    out = {}
    for pid, units in enumerate(scene.filtered.unit_manager.units):
        for unit in units:
            if not unit_sprites.rotation_variant_eligible(unit.unit_const):
                continue
            bounds = render_units.unit_tile_bounds(unit, w, h)
            if bounds is not None:
                out[unit.reference_id] = ((bounds[0], bounds[2]), render_units.stored_rotation(pid, unit))
    return out


def _groups(tiles) -> list[set]:
    """8-connected groups of tiles."""
    left, out = set(tiles), []
    while left:
        stack = [left.pop()]
        group = set(stack)
        while stack:
            x, y = stack.pop()
            for n in ((x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                if n in left:
                    left.discard(n)
                    group.add(n)
                    stack.append(n)
        out.append(group)
    return out


# (wall count, box is square): the joined triangle's 16, the rest 24, 24 and 28 (gen_wall_run_pair's print).
_SHAPE_SIGNATURES = {(16, False): "joined", (24, True): "right", (24, False): "rectangle", (28, False): "ellipse"}
SHAPE_ORDER = ("joined", "right", "rectangle", "ellipse")


def _placed_shapes(before: _Scene, after: _Scene) -> tuple[dict[str, _Shape], int]:
    """The four shapes' placed walls by name, and the one corpus wall the
    joined drag rewrote (present in both files, its stored rotation changed)."""
    old, new = _wall_refs(before), _wall_refs(after)
    placed = {ref: tile for ref, (tile, _rot) in new.items() if ref not in old}
    rewritten = [ref for ref, (_tile, rot) in new.items() if ref in old and old[ref][1] != rot]
    if len(rewritten) != 1:
        raise SystemExit(f"{after.name}: expected 1 rewritten corpus wall, found {len(rewritten)}")
    by_tile = {tile: ref for ref, tile in placed.items()}
    shapes = {}
    for group in _groups(by_tile):
        xs, ys = [x for x, _y in group], [y for _x, y in group]
        square = max(xs) - min(xs) == max(ys) - min(ys)
        name = _SHAPE_SIGNATURES.get((len(group), square))
        if name is None or name in shapes:
            raise SystemExit(f"{after.name}: unexpected placed group of {len(group)} walls")
        shapes[name] = _Shape(name, {t: by_tile[t] for t in sorted(group)})
    if set(shapes) != set(SHAPE_ORDER):
        raise SystemExit(f"{after.name}: found shapes {sorted(shapes)}")
    return shapes, rewritten[0]


def _house_failures(before: _Scene, after: _Scene) -> list[str]:
    """8 Houses gained, footprints pairwise disjoint (Spacing is pinned by tests/test_unit_shape.py)."""
    w, h = after.size

    def houses(scene):
        return {
            u.reference_id: u
            for units in scene.loaded.unit_manager.units
            for u in units
            if u.unit_const == HOUSE
        }

    gained = [u for ref, u in houses(after).items() if ref not in houses(before)]
    feet = [frozenset(render_units.unit_occupied_tiles(u, w, h) or ()) for u in gained]
    overlap = sum(len(a & b) for i, a in enumerate(feet) for b in feet[i + 1 :])
    print(f"houses: {after.name} {len(gained)} gained, overlapping tiles {overlap}")
    out = []
    if len(gained) != HOUSES:
        out.append(f"{after.name}: {len(gained)} houses gained, expected {HOUSES}")
    if overlap:
        out.append(f"{after.name}: house footprints overlap on {overlap} tile(s)")
    return out


# ----------------------------------------------------------------- render


def _cache(scenario):
    _isolated()
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    elevations, proj = render_iso.elevations_and_proj(scenario)
    return render_cache.IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)


def _render(scenario, box) -> np.ndarray:
    """A fresh chunk cache per call, so a patched table or override always re-renders."""
    return np.ascontiguousarray(_cache(scenario)._composite_rect(0, *box)[..., :3])


def _tile_box_px(scenario, tiles, headroom_tiles: float = 3.0) -> tuple[int, int, int, int]:
    """Screen rect over the named tiles at their own elevations, plus room above for the wall art."""
    cache_ = _cache(scenario)
    proj = cache_._levels[0].proj
    elevations = cache_.elevations
    xs, ys = [], []
    for tx, ty in tiles:
        sx, sy = iso_geometry.tile_screen_origin(tx, ty, int(elevations[ty, tx]), proj)
        xs += [sx, sx + 2 * proj.half_w]
        ys += [sy, sy + 2 * proj.half_h]
    top = min(ys) - int(headroom_tiles * 2 * proj.half_h)
    return min(xs), max(0, top), max(xs), max(ys)


def _to_band(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Widens a crop whose long edge no integer factor can bring into the
    band (751-899 px) symmetrically to the band's floor, rather than cutting it."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    try:
        rp.fit_upscale_factor(width, height)
        return box
    except rp.PackError:
        if max(width, height) > rp.MAX_LONG_EDGE:
            raise
    if width >= height:
        grow = _BAND_MIN - width
        x0 -= grow // 2
        x1 = x0 + _BAND_MIN
    else:
        grow = _BAND_MIN - height
        y0 -= grow // 2
        y1 = y0 + _BAND_MIN
    return max(0, x0), max(0, y0), x1, y1


def _square_tiles(centre, radius: int, size) -> list[tuple[int, int]]:
    cx, cy = centre
    w, h = size
    return [
        (x, y)
        for y in range(max(0, cy - radius), min(h, cy + radius + 1))
        for x in range(max(0, cx - radius), min(w, cx + radius + 1))
    ]


def _visible_walls(scene: _Scene, box) -> dict[tuple[int, int], int]:
    """Anchor tile -> reference_id of every wall-family unit whose tile centre lands inside `box`."""
    cache_ = _cache(scene.filtered)
    proj = cache_._levels[0].proj
    w, h = scene.size
    x0, y0, x1, y1 = box
    out = {}
    for units in scene.filtered.unit_manager.units:
        for unit in units:
            if not unit_sprites.rotation_variant_eligible(unit.unit_const):
                continue
            bounds = render_units.unit_tile_bounds(unit, w, h)
            if bounds is None:
                continue
            tx, ty = bounds[0], bounds[2]
            sx, sy = iso_geometry.tile_screen_origin(tx, ty, int(cache_.elevations[ty, tx]), proj)
            if x0 <= sx + proj.half_w < x1 and y0 <= sy + proj.half_h < y1:
                out[(tx, ty)] = unit.reference_id
    return out


def _largest_tower_group(tiles_drawn: dict[tuple[int, int], int]) -> int:
    """The most towers (drawn 2) in one 8-connected group of tiles: posts standing against each other."""
    towers = {t for t, shape in tiles_drawn.items() if shape == unit_sprites.WALL_TOWER}
    best, seen = 0, set()
    for start in towers:
        if start in seen:
            continue
        seen.add(start)
        stack, size = [start], 0
        while stack:
            x, y = stack.pop()
            size += 1
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (x + dx, y + dy)
                    if n in towers and n not in seen:
                        seen.add(n)
                        stack.append(n)
        best = max(best, size)
    return best


# ---------------------------------------------------------------- control


def _control_run(scene: _Scene, avoid: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The middle CONTROL_PIECES tiles of the straight corpus stretch nearest
    the map centre: every piece has mask exactly W|E or N|S (8 neighbours),
    the stretch is at least CONTROL_MIN_RUN pieces, and it sits
    CONTROL_CLEARANCE tiles from `avoid`."""
    w, h = scene.size
    connector = unit_sprites.wall_connector_consts()
    tiles: set[tuple[int, int]] = set()
    for units in scene.filtered.unit_manager.units:
        for unit in units:
            if unit.unit_const in connector:
                tiles.update(render_units.unit_occupied_tiles(unit, w, h) or ())

    def mask(t):
        return unit_sprites.neighbour_mask(t[0], t[1], tiles, diagonals=True)

    # An exact 8-bit W|E or N|S mask already means no other connector within
    # one tile; the middle pieces' neighbours are then the stretch's own.
    best = None
    for start in sorted(tiles):
        for step, bits in (((1, 0), _W | _E), ((0, 1), _N | _S)):
            prev = (start[0] - step[0], start[1] - step[1])
            if prev in tiles and mask(prev) == bits:
                continue  # not the stretch's first piece
            run = []
            t = start
            while t in tiles and mask(t) == bits:
                run.append(t)
                t = (t[0] + step[0], t[1] + step[1])
            if len(run) < CONTROL_MIN_RUN:
                continue
            if any(abs(rx - ax) < CONTROL_CLEARANCE and abs(ry - ay) < CONTROL_CLEARANCE for rx, ry in run for ax, ay in avoid):
                continue
            mid = run[len(run) // 2]
            d = abs(mid[0] - w // 2) + abs(mid[1] - h // 2)
            if best is None or d < best[0]:
                best = (d, run)
    if best is None:
        raise SystemExit(f"{scene.name}: no straight stretch of {CONTROL_MIN_RUN}+ pieces for the control frame")
    run = best[1]
    lo = (len(run) - CONTROL_PIECES) // 2
    return run[lo : lo + CONTROL_PIECES]


def _control_box(scene: _Scene, run) -> tuple[int, int, int, int]:
    """A rect strictly inside the run's middle pieces' screen span, so the
    line crosses both frame edges and no free end shows."""
    x0, y0, x1, y1 = _tile_box_px(scene.filtered, run, headroom_tiles=1.5)
    cache_ = _cache(scene.filtered)
    half_w = cache_._levels[0].proj.half_w
    return x0 + half_w, y0, x1 - half_w, y1


# ---------------------------------------------------------------- injects


def _inject_old_table():
    """Localized, the matching inject: the shape table before TASK-581, so a
    wall meeting a diagonal run's interior with one orthogonal stub draws as
    a tower. File-wide; only the two junction walls carry that mask."""
    import gen_wall_run_pair as pair

    return [(unit_sprites, "wall_variant_from_neighbours8", pair._pre_task581_table)]


def _inject_crossed_diagonals():
    """Coarse: every diagonal run's interior draws as the other diagonal."""
    swapped = tuple((pair, 7 - shape) for pair, shape in unit_sprites.DIAGONAL_RUNS)
    return [(unit_sprites, "DIAGONAL_RUNS", swapped)]


def _override_inject(targets_fn):
    """Patches for drawing chosen walls as chosen shapes: wraps the render's
    uncached override walk, keyed by (player_id, index) in the filtered
    scenario it is called with. `targets_fn()` -> [(scene, reference_id, shape)]."""

    def patches():
        real = render_units._wall_overrides_and_verdict_uncached
        by_scenario: dict[int, dict] = {}
        for scene, ref, shape in targets_fn():
            by_scenario.setdefault(id(scene.filtered), {})[scene.key_of(ref)] = float(shape)

        def wrapped(scenario):
            overrides, radian = real(scenario)
            extra = by_scenario.get(id(scenario))
            return ({**overrides, **extra} if extra else overrides), radian

        return [(RENDER, "_wall_overrides_and_verdict_uncached", wrapped)]

    return patches


def _shape_targets(encoding: str, name: str) -> tuple[_Scene, _Shape]:
    _before, after = _shape_scenes()[encoding]
    return after, _shapes_of(encoding)[0][name]


@cache
def _shapes_of(encoding: str) -> tuple[dict[str, _Shape], int]:
    return _placed_shapes(*_shape_scenes()[encoding])


def _all_towers():
    """Coarse: every placed wall in both files drawn as the tower."""
    out = []
    for encoding in ("integer", "radian"):
        after = _shape_scenes()[encoding][1]
        for shape in _shapes_of(encoding)[0].values():
            out += [(after, ref, unit_sprites.WALL_TOWER) for ref in shape.walls.values()]
    return out


def _corner_run():
    """Localized: the integer Rectangle's corner with the largest x + y drawn as its x-run piece."""
    after, shape = _shape_targets("integer", "rectangle")
    drawn = _drawn_by_ref(after.filtered)[0]
    towers = [t for t, ref in shape.walls.items() if drawn[ref] == unit_sprites.WALL_TOWER]
    corner = max(towers, key=lambda t: (t[0] + t[1], t))
    return [(after, shape.walls[corner], 0)]


def _crossed_leg_tile() -> tuple[int, int]:
    """The middle piece of the radian Right Triangle's diagonal leg (the
    Ellipse's diagonal stretches are one piece each, between two posts)."""
    after, shape = _shape_targets("radian", "right")
    drawn = _drawn_by_ref(after.filtered)[0]
    steps = {3: (1, 1), 4: (1, -1)}
    best = None
    for tile, ref in shape.walls.items():
        d = drawn[ref]
        if d not in steps:
            continue
        dx, dy = steps[d]
        prev = (tile[0] - dx, tile[1] - dy)
        if prev in shape.walls and drawn[shape.walls[prev]] == d:
            continue
        run, t = [], tile
        while t in shape.walls and drawn[shape.walls[t]] == d:
            run.append(t)
            t = (t[0] + dx, t[1] + dy)
        if best is None or (len(run), run[0]) > (len(best), best[0]):
            best = run
    if best is None or len(best) < 3:
        raise SystemExit(f"{after.name}: no diagonal stretch of 3+ pieces on the right triangle")
    return best[len(best) // 2]


def _crossed_leg():
    """Localized: one radian Right Triangle piece mid-diagonal drawn as the other diagonal."""
    after, shape = _shape_targets("radian", "right")
    tile = _crossed_leg_tile()
    ref = shape.walls[tile]
    return [(after, ref, 7 - _drawn_by_ref(after.filtered)[0][ref])]


def _join_post():
    """Localized: the integer joined triangle's rewritten corpus wall drawn as the tower again, unjoined."""
    after = _shape_scenes()["integer"][1]
    return [(after, _shapes_of("integer")[1], unit_sprites.WALL_TOWER)]


@contextmanager
def _patched(patches_fn):
    import pytest

    patches = [] if patches_fn is None else patches_fn()
    try:
        with pytest.MonkeyPatch.context() as mp:
            for target, name, new in patches:
                patch(mp, target, name, new)
            render_units._WALL_OVERRIDES_MEMO.clear()
            render_units._WALL_STATE_MEMO.clear()
            unit_sprites.clear_caches()
            yield
    finally:
        render_units._WALL_OVERRIDES_MEMO.clear()
        render_units._WALL_STATE_MEMO.clear()
        unit_sprites.clear_caches()


# ------------------------------------------------------------------ packs


@dataclass
class _Pack:
    id: str
    frames: dict  # frame id -> (scene, screen box)
    injects: dict  # name -> patches fn
    coarse: str
    localized: tuple[str, ...]
    control: str
    spec: rp.PackSpec
    focus: dict  # frame id -> tiles whose drawn shapes the topology reads
    # inject (None is clean) -> {frame id: what `measure(pack, fid, drawn)` returns}
    topology: dict
    measure: object = None
    extra_failures: object = None  # () -> list[str], pack-specific --check assertions


def _junctions_pack() -> _Pack:
    scene = _junction_scene()
    size = scene.size
    frames = {}
    for fid, tile in zip(("a", "c"), JUNCTION_TILES, strict=True):
        frames[fid] = (scene, _to_band(_tile_box_px(scene.filtered, _square_tiles(tile, JUNCTION_RADIUS, size))))
    avoid = [t for tile in JUNCTION_TILES for t in _square_tiles(tile, CONTROL_AVOID_RADIUS, size)]
    run = _control_run(scene, avoid)
    frames["b"] = (scene, _to_band(_control_box(scene, run)))
    frames = dict(sorted(frames.items()))
    a, c = JUNCTION_TILES
    straight = (0,) * CONTROL_PIECES if run[1][1] == run[0][1] else (1,) * CONTROL_PIECES
    control = (straight, 0)
    # q1 rests on frame a's largest tower group (none touching clean), q2 on the junction
    # piece's own shape; c's group is pinned but asked of no check (round 1 read clean as 3).
    topology = {
        None: {"a": ((3,), 1), "b": control, "c": ((4,), 2)},
        "old-table": {"a": ((2,), 2), "b": control, "c": ((2,), 3)},
        "crossed-diagonals": {"a": ((4,), 1), "b": control, "c": ((3,), 2)},
    }
    return _Pack(
        id="objects_v",
        frames=frames,
        injects={"old-table": _inject_old_table, "crossed-diagonals": _inject_crossed_diagonals},
        coarse="crossed-diagonals",
        localized=("old-table",),
        control="b",
        spec=_junctions_spec(),
        focus={"a": [a], "b": list(run), "c": [c]},
        topology=topology,
        measure=_junction_measure,
    )


def _connector_tiles(scene: _Scene) -> set[tuple[int, int]]:
    w, h = scene.size
    keep = unit_sprites.wall_connector_consts()
    out: set[tuple[int, int]] = set()
    for units in scene.filtered.unit_manager.units:
        for unit in units:
            if unit.unit_const in keep:
                out.update(render_units.unit_occupied_tiles(unit, w, h) or ())
    return out


# A straight piece's 8-bit mask -> the shape that continues its line.
_LINE_SHAPES = {_W | _E: 0, _N | _S: 1, unit_sprites.NW | unit_sprites.SE: 3, unit_sprites.NE | unit_sprites.SW: 4}


def _line_faults(scene: _Scene, box, drawn: dict[int, int], connectors) -> tuple[int, int, int]:
    """Over the walls whose tile centre is in the frame: (towers partway along
    a stretch: an 8-bit mask of exactly two opposite neighbours; non-towers
    where the line turns or ends: no two opposite neighbours at all; pieces
    drawn as none of the lines their opposite neighbours make)."""
    extra = missing = crosswise = 0
    for (tx, ty), ref in _visible_walls(scene, box).items():
        mask = unit_sprites.neighbour_mask(tx, ty, connectors, diagonals=True)
        lines = {shape for pair, shape in _LINE_SHAPES.items() if mask & pair == pair}
        shape = drawn[ref]
        if shape == unit_sprites.WALL_TOWER:
            extra += mask in _LINE_SHAPES
        elif not lines:
            missing += 1
        elif shape not in lines:
            crosswise += 1
    return extra, missing, crosswise


_PREAMBLE = (
    "These are offscreen renders from a map editor for a strategy game, seen at an angle. Each frame is a "
    "crop, enlarged by a whole-number factor with no smoothing. Judge only what you can actually see."
)
_CAPTION = "Walls on open ground."
_WALLS = (
    "Each frame shows walls, wooden or stone, standing on open ground. A post is a square block standing "
    "taller and wider than the wall pieces either side of it (the wooden ones carry a small flag). A stone "
    "gateway, with a metal grille between its own two towers, is a gate: its towers are part of it and are "
    "not posts. Thin raised edges of the ground itself are not walls. "
)
_POSTS = (
    _WALLS + "First, for each frame, list every place where two or more posts stand directly against each other, "
    "with no stretch of plain wall between them, and how many posts each such group holds. Then give the "
    "largest such group in any of these frames: NONE if no post stands directly against another post; TWO if "
    "the largest group is two posts; THREE-OR-MORE if any group holds three or more posts."
)
_POST_ANSWERS = ("NONE", "TWO", "THREE-OR-MORE", "CANNOT-TELL")
_CONTINUITY = (
    _WALLS + "First, for each frame, follow each wall from where it enters the frame to where it leaves it or "
    "ends, and describe its line: every place where ground shows through the line, and every place where a "
    "single piece stands crosswise to the line as a short separate stub. A wall running out of the frame's "
    "edge, a wall ending in a post, and a post or gate standing in the line are not breaks. Then: ONE if every "
    "wall in every frame is one unbroken line; BROKEN if in any frame ground shows through a wall's line or a "
    "piece stands crosswise to it."
)


def _junctions_spec() -> rp.PackSpec:
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=_CAPTION) for fid in "abc")
    checks = (
        rp.Check(id="q1", question=_POSTS, frames=("a", "b"), answers=_POST_ANSWERS),
        rp.Check(id="q2", question=_CONTINUITY, frames=("a", "b", "c"), answers=("ONE", "BROKEN", "CANNOT-TELL")),
    )
    return rp.PackSpec(
        id="objects_v", title="Map object review", frames=frames, checks=checks, preamble=_PREAMBLE,
        injects=("old-table", "crossed-diagonals"),
    )


_SHAPE_FRAMES = {
    **{fid: ("integer", name) for fid, name in zip("abcd", SHAPE_ORDER, strict=True)},
    **{fid: ("radian", name) for fid, name in zip("fghi", SHAPE_ORDER, strict=True)},
}
_SHAPES_CONTROL = "e"
_SHAPE_INJECTS = {
    "all-towers": _override_inject(_all_towers),
    "corner-run": _override_inject(_corner_run),
    "crossed-leg": _override_inject(_crossed_leg),
    "join-post": _override_inject(_join_post),
}
# Each localized inject's one shape, so another frame's crop never grows to take it in.
_LOCALIZED_TARGETS = {
    "corner-run": ("integer", "rectangle"),
    "crossed-leg": ("radian", "right"),
    "join-post": ("integer", "joined"),
}


def _shape_box(fid: str) -> tuple[int, int, int, int]:
    """The union over clean and every inject of where the shape's frame
    differs from the file before the drag, padded, then brought into band.
    Shared by every run so no frame's size tells a reviewer which run it is."""
    encoding, name = _SHAPE_FRAMES[fid]
    after = _shape_scenes()[encoding][1]
    shapes, rewritten = _shapes_of(encoding)
    own = shapes[name]
    tiles = list(own.walls)
    if name == "joined":
        tiles.append(_wall_refs(after)[rewritten][0])
    w, h = after.size
    near = {(x + dx, y + dy) for x, y in tiles for dx in range(-2, 3) for dy in range(-2, 3)}
    search = _tile_box_px(after.filtered, [(x, y) for x, y in near if 0 <= x < w and 0 <= y < h])
    # Bare is the after file without this shape, so another shape nearby never widens the crop;
    # the coarse inject counts on this shape's walls alone for the same reason.
    drop = set(own.walls.values())
    bare_scn = SimpleNamespace(**{
        **vars(after.filtered),
        "unit_manager": SimpleNamespace(
            units=[[u for u in units if u.reference_id not in drop] for units in after.filtered.unit_manager.units]
        ),
    })
    bare = _render(bare_scn, search)
    own_towers = _override_inject(lambda: [(after, ref, unit_sprites.WALL_TOWER) for ref in own.walls.values()])
    union = np.zeros(bare.shape[:2], dtype=bool)
    own_injects = [_SHAPE_INJECTS[key] for key, target in _LOCALIZED_TARGETS.items() if target == (encoding, name)]
    for patches in (None, own_towers, *own_injects):
        with _patched(patches):
            union |= rp.changed_pixels(bare, _render(after.filtered, search))
    x0, y0, x1, y1 = rp.feature_bbox(union, _PAD_PX, union.shape)
    return _to_band((search[0] + x0, search[1] + y0, search[0] + x1, search[1] + y1))


def _shape_measure(pack: _Pack, fid: str, drawn: dict[int, int]) -> tuple:
    scene, box = pack.frames[fid]
    return _line_faults(scene, box, drawn, _connector_tiles(scene))


def _shapes_pack() -> _Pack:
    frames = {}
    for fid, (encoding, _name) in _SHAPE_FRAMES.items():
        frames[fid] = (_shape_scenes()[encoding][1], _shape_box(fid))
    radian = _shape_scenes()["radian"][1]
    avoid = [t for shape in _shapes_of("radian")[0].values() for t in shape.walls]
    run = _control_run(radian, avoid)
    frames[_SHAPES_CONTROL] = (radian, _to_band(_control_box(radian, run)))
    frames = dict(sorted(frames.items()))
    return _Pack(
        id="objects_w",
        frames=frames,
        injects=_SHAPE_INJECTS,
        coarse="all-towers",
        localized=("corner-run", "crossed-leg", "join-post"),
        control=_SHAPES_CONTROL,
        spec=_shapes_spec(),
        focus={},
        topology=_SHAPE_TOPOLOGY,
        measure=_shape_measure,
        extra_failures=lambda: [
            f for encoding in ("integer", "radian") for f in _house_failures(*_shape_scenes()[encoding])
        ],
    )


# (towers partway along a stretch, non-towers at a turn or end, crosswise
# pieces) per frame and run, as _line_faults() measures them. Measured, then
# pinned: q2's EXTRA and MISSING and q1's crosswise stub rest on these.
_SHAPE_CLEAN = dict.fromkeys("abcdefghi", (0, 0, 0))
_SHAPE_TOPOLOGY: dict = {
    None: _SHAPE_CLEAN,
    "all-towers": {
        **_SHAPE_CLEAN,
        "a": (7, 0, 0), "b": (13, 0, 0), "c": (12, 0, 0), "d": (12, 0, 0),
        "f": (7, 0, 0), "g": (19, 0, 0), "h": (12, 0, 0), "i": (12, 0, 0),
    },
    "corner-run": {**_SHAPE_CLEAN, "c": (0, 1, 0)},
    "crossed-leg": {**_SHAPE_CLEAN, "g": (0, 0, 1)},
    "join-post": {**_SHAPE_CLEAN, "a": (1, 0, 0)},
}


# q1 asks for crosswise pieces only: no inject opens a gap, and a short face-on piece leaves a
# narrow sliver of ground where it meets a post in clean frames a and f (the art's own width).
_CROSSWISE = (
    _WALLS + "First, for each frame, follow each wall from where it enters the frame to where it leaves it or "
    "ends, and say which way its line runs on screen along each stretch. Then look for any single piece that "
    "stands crosswise to its own wall's line: its long side runs across the direction the line is going, so "
    "it juts out on both sides of the line (a wall running up and down the screen with one piece lying left "
    "to right across it, say). Not crosswise: a post or gate; a short piece lying along the line between two "
    "posts, even one that looks lower or is seen face-on; a narrow sliver of ground where a short piece meets "
    "a post; a corner where one wall stops and the next starts in a new direction. Then: ALIGNED if every "
    "piece in every frame lies along its wall's line; CROSSWISE if any piece stands crosswise to it."
)
_TURN_POSTS = (
    _WALLS + "Here a turn is a place where a wall changes direction, or where a third wall meets it (stopping "
    "against it, even with a narrow sliver of ground showing between them). Two or three posts standing "
    "against each other at one place count as one post at that place, and a short piece between two posts "
    "is plain wall. A wall running out of the frame's edge does not end there. First, for each frame, list "
    "every post and where it stands: at a turn, at the end of a wall, or partway along a stretch with plain "
    "wall on both sides carrying straight on through it. Then list every turn or wall end that has no post. "
    "Then: CORNERS if posts stand only at turns and ends and every turn and end has one; EXTRA if a post "
    "stands partway along a straight stretch, with no turn there; MISSING if a turn or end has no post; BOTH "
    "if you see both of the last two."
)


def _shapes_spec() -> rp.PackSpec:
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=_CAPTION) for fid in "abcdefghi")
    checks = (
        rp.Check(
            id="q1", question=_CROSSWISE, frames=tuple("abcdefghi"), answers=("ALIGNED", "CROSSWISE", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q2", question=_TURN_POSTS, frames=tuple("abcdefghi"),
            answers=("CORNERS", "EXTRA", "MISSING", "BOTH", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="objects_w", title="Map object review", frames=frames, checks=checks, preamble=_PREAMBLE,
        injects=tuple(_SHAPE_INJECTS),
    )


PACKS = {"junctions": _junctions_pack, "shapes": _shapes_pack}


@cache
def _pack(name: str) -> _Pack:
    return PACKS[name]()


def _frame_images(pack: _Pack, inject: str | None) -> dict[str, np.ndarray]:
    with _patched(pack.injects.get(inject) if inject else None):
        return {fid: _render(scene.filtered, box) for fid, (scene, box) in pack.frames.items()}


def generate(pack: _Pack, out_dir: Path, inject: str | None, replica: int = 0) -> list[Path]:
    spec = pack.spec
    rp.validate_spec(spec)
    images = _frame_images(pack, inject)
    if inject is not None:
        clean = _frame_images(pack, None)
        if not any(rp.changed_pixels(clean[f], images[f]).any() for f in images):
            raise SystemExit(f"inject {inject}: frames equal the clean run's, refusing to write it")
    pack_dir = out_dir / pack.id / grp._run_token(pack.id, inject, replica)
    pack_dir.mkdir(parents=True, exist_ok=True)
    written, rendered = [], {}
    for frame in spec.frames:
        scaled, factor = rp.frame_to_band(images[frame.id])
        path = pack_dir / frame.filename
        seam_eyeball._save_png(scaled, path)
        written.append(path)
        rendered[frame.id] = (scaled.shape[1], scaled.shape[0], factor)
    review = pack_dir / "REVIEW.md"
    review.write_text(grp._review_markdown(spec, rendered, pack_dir))
    written.append(review)
    return written


# ------------------------------------------------------------------ check


def _junction_measure(pack: _Pack, fid: str, drawn: dict[int, int]) -> tuple:
    """(the focus tiles' drawn shapes, the largest group of touching towers among the frame's walls)."""
    scene, box = pack.frames[fid]
    shapes = tuple(drawn[scene.unit_at(tile)[2].reference_id] for tile in pack.focus[fid])
    visible = _visible_walls(scene, box)
    return shapes, _largest_tower_group({t: drawn[ref] for t, ref in visible.items()})


def _topology_failures(pack: _Pack) -> list[str]:
    """What each answer option rests on, per run: a render or table change that
    stops an inject producing its symptom fails here instead of emptying a check."""
    out = []
    for inject in (None, *pack.injects):
        expected = pack.topology.get(inject)
        if expected is None:
            out.append(f"{inject or 'clean'}: no pinned topology")
            expected = {}
        with _patched(pack.injects.get(inject) if inject else None):
            drawn = {}
            for fid in pack.frames:
                scene = pack.frames[fid][0]
                if scene.name not in drawn:
                    drawn[scene.name] = _drawn_by_ref(scene.filtered)[0]
                got = pack.measure(pack, fid, drawn[scene.name])
                print(f"topology: {inject or 'clean'} {fid} {got}")
                if fid in expected and got != expected[fid]:
                    out.append(f"{inject or 'clean'} {fid}: measured {got}, expected {expected[fid]}")
    return out


def check(pack: _Pack) -> None:
    """Spec coupling, filter equality, frame band, determinism, each inject's
    reach printed per frame, the control untouched, localized under coarse,
    and the drawn shape each answer option rests on."""
    failures: list[str] = []
    spec = pack.spec
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    failures.extend(f"leak: {leak}" for leak in rp.leaks(spec))
    for scene in {id(s): s for s, _box in pack.frames.values()}.values():
        failures.extend(_filter_failures(scene))
    clean = _frame_images(pack, None)
    again = _frame_images(pack, None)
    for frame in spec.frames:
        if rp.changed_pixels(clean[frame.id], again[frame.id]).any():
            failures.append(f"frame {frame.id}: two clean captures differ")
        try:
            scaled, factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
            print(f"frame {frame.id}: {clean[frame.id].shape[1]}x{clean[frame.id].shape[0]} at {factor}x")
        except rp.PackError as exc:
            failures.append(str(exc))
    reach = {}
    for name in pack.injects:
        injected = _frame_images(pack, name)
        touched = {}
        for frame in spec.frames:
            mask = rp.changed_pixels(clean[frame.id], injected[frame.id])
            n = int(np.count_nonzero(mask))
            if n:
                touched[frame.id] = (n, rp.largest_component_px(mask))
        if not touched:
            failures.append(f"inject {name}: changed no pixels")
        if pack.control in touched:
            failures.append(f"inject {name}: reached the control frame {pack.control}")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    coarse = max((comp for _px, comp in reach[pack.coarse].values()), default=0)
    for name in pack.localized:
        for fid, (_px, comp) in reach[name].items():
            if comp >= coarse:
                failures.append(f"inject {name}: {fid} component {comp}px is not under the coarse inject's {coarse}px")
    failures.extend(_topology_failures(pack))
    if pack.extra_failures is not None:
        failures.extend(pack.extra_failures())
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"OK: {pack.id} frames couple to checks, land in band, all {len(pack.injects)} injects bite")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", choices=sorted(PACKS), required=True)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inject")
    parser.add_argument("--replica", type=int, default=0, help="a second or third opaque directory of one run")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    _isolated()
    pack = _pack(args.pack)
    if args.inject is not None and args.inject not in pack.injects:
        parser.error(f"--inject must be one of {sorted(pack.injects)} for --pack {args.pack}")
    if args.check:
        check(pack)
        return
    for path in generate(pack, args.out_dir, args.inject, args.replica):
        print(f"wrote {path}")
    print(f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
          f"{grp._run_token(pack.id, args.inject, args.replica)}")


if __name__ == "__main__":
    main()
