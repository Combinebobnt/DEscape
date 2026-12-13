#!/usr/bin/env python3
"""Review pack for Map > Mirror's 6-way rotational copy: does the copied map
read as six turned copies of one wedge, none of them a mirror image.

One pack, `overview_s`, same protocol as tools/gen_review_pack.py (see
tools/REVIEW_PACK.md). Its frames are the Minimap dock's own image
(minimap.minimap_rgb(), one pixel per tile, terrain texture averages and unit
marks), since wedge angles hold only in tile space: frame a is the map after
the copy, frame b the source map before it (nothing in it repeats, which
`--check` measures). The copy runs through the viewer's own Apply path
(ViewerWindow.on_mirror()) on an offscreen window under isolated settings,
6-way rotational mode, wedge 0 the source, Terrain and Units on, Elevation off.

Injects:
- `kaleidoscope` (coarse): the 6-way reflective mode instead, its overlap
  policy "Place anyway".
- `one-flipped` (localized): the clean result with wedge 3 rebuilt as the
  source wedge reflected about the 120-degree axis instead of turned 180
  degrees, terrain and units alike. Tiles whose preimage is off the map keep
  their clean value.

Needs a configured AoE2:DE install. The source is an argument:
    tools/gen_wedge_review_pack.py --source before.aoe2scenario --out-dir /tmp/somewhere
    tools/gen_wedge_review_pack.py --source before.aoe2scenario --replica 1
    tools/gen_wedge_review_pack.py --source before.aoe2scenario --inject one-flipped
    tools/gen_wedge_review_pack.py --source before.aoe2scenario --expect after.aoe2scenario --check

`--expect` names a file saved from the same copy: `--check` then asserts its
minimap equals the in-process clean result's. Writes <out-dir>/<pack id>/<opaque
token>/ (default build/review_pack/, gitignored).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from descape import asset_source, minimap, mirror_tools, render_units
from descape.render_paint import tile_field_mirror
from descape.scenario_io import load_map_and_units
from descape.terrain_palette import tile_span
from descape.unit_filter import UnitFilter
from testkit import review_pack as rp
from testkit import settings_isolation

OUT_DIR = grp.OUT_DIR
PACK_ID = "overview_s"
ROTATIONAL, REFLECTIVE = 11, 12
SOURCE_SLICE = 0
FLIPPED_WEDGE = 3
WEDGE_DEGREES = 60.0
# The most of the source map that may match itself under a turn or a reflective-mode
# reflection, so frame b shows no repeat; measured well under it on the kit's source.
SYMMETRY_BOUND = 0.4
# A wedge is called turned or flipped only when one agreement beats the other by this much.
CLASSIFY_MARGIN = 0.15


@cache
def _isolated() -> Path:
    if settings_isolation.pin_install_path() is None:
        raise SystemExit("needs a configured AoE2:DE install for the terrain texture colours")
    tmp = Path(tempfile.mkdtemp(prefix="overview_pack_"))
    settings_isolation.isolate_settings(tmp)
    return tmp


# ------------------------------------------------------------------ minimap


def _decode_terrain(scenario) -> None:
    """Records every present terrain's texture average, so the minimap uses
    it rather than its palette fallback."""
    for terrain_id in np.unique(tile_field_mirror(scenario, "terrain_id")).tolist():
        asset_source.get_terrain_average_color(terrain_id)


@dataclass
class _Map:
    """What a frame and the post-pass need from one scenario state."""

    rgb: np.ndarray
    fallback: bool
    terrain: np.ndarray  # terrain colours alone, before units
    units: list  # per player
    player_colors: list
    n: int


def _snapshot(scenario) -> _Map:
    _decode_terrain(scenario)
    mm = scenario.map_manager
    if mm.map_width != mm.map_height:
        raise SystemExit("the angular copy needs a square map")
    rgb, fallback = minimap.minimap_rgb(scenario, UnitFilter())
    terrain, _fb = minimap._terrain_rgb(scenario, mm.map_width, mm.map_height)
    return _Map(
        rgb=rgb,
        fallback=fallback,
        terrain=terrain.copy(),
        units=[list(units) for units in scenario.unit_manager.units],
        player_colors=list(scenario.player_colors),
        n=mm.map_width,
    )


def _repaint(terrain: np.ndarray, units: list, player_colors: list) -> np.ndarray:
    """minimap_rgb()'s unit pass over given terrain colours, players in its order."""
    rgb = terrain.copy()
    h, w = rgb.shape[:2]
    for player_id, player_units in enumerate(units):
        if player_units:
            minimap._paint_player(rgb, player_units, player_id, player_colors[player_id], UnitFilter(), w, h)
    return rgb


# ------------------------------------------------------------------ the copy


def _mirror(source: Path, mode: int, overlaps: str) -> _Map:
    """The copy through ViewerWindow.on_mirror(), as Map > Mirror's Apply runs it."""
    _isolated()
    from testkit.qt_window import ensure_qapp

    ensure_qapp()
    from descape.viewer import ViewerWindow

    window = ViewerWindow()
    try:
        window.load_scenario(source)
        window.mode_combo.setCurrentText("Terrain")
        mm = window.scenario.map_manager
        model = window._ensure_unit_edits()
        plan = mirror_tools.plan_mirror(mm, mode, SOURCE_SLICE, do_terrain=True, do_elevation=False)
        unit_plan = mirror_tools.plan_mirror_units(
            mm, mode, SOURCE_SLICE, window.scenario.unit_manager.units, plan.source_indices,
            referencing=model.referencing, unreachable=plan.unreachable, overlaps=overlaps,
        )
        if unit_plan.blocked:
            raise SystemExit(f"mode {mode}: the unit plan is blocked: {window._mirror_unit_refusal(unit_plan)}")
        if window.on_mirror(plan, unit_plan) is None:
            raise SystemExit(f"mode {mode}: on_mirror() refused the copy")
        return _snapshot(window.scenario)
    finally:
        window.edit_history.mark_saved()
        window.close()


# ------------------------------------------------------- angles in tile space


def _turn(u: float, v: float, degrees: float) -> tuple[float, float]:
    a = math.radians(degrees)
    return u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a)


def _reflect(u: float, v: float, degrees: float) -> tuple[float, float]:
    """theta -> degrees - theta: the reflection about the axis at degrees / 2."""
    a = math.radians(degrees)
    return u * math.cos(a) + v * math.sin(a), u * math.sin(a) - v * math.cos(a)


def _refl_sum(spec: mirror_tools.AngularSpec, k: int) -> float:
    """theta -> c - theta carries wedge k onto wedge 0 (and back) for this c."""
    return 2 * spec.start_degrees + WEDGE_DEGREES * (k + 1)


def _on_map(pu: float, pv: float, n: int) -> bool:
    return -n <= pu < n and -n <= pv < n


def _round_tile(p: float, n: int) -> int:
    return min(n - 1, max(0, math.floor((p + n - 1) / 2 + 0.5)))


def _snap_in_wedge(spec: mirror_tools.AngularSpec, wedge: int, n: int, pu: float, pv: float) -> tuple[int, int] | None:
    """The tile in `wedge` whose centre is nearest the doubled point (pu, pv),
    searched outward from the 2x2 block bracketing it, as angular_gather() snaps."""
    bx, by = math.floor((pu + n - 1) / 2), math.floor((pv + n - 1) / 2)
    for radius in range(1, n + 1):
        best = None
        for cy in range(max(0, by - radius + 1), min(n, by + radius + 1)):
            for cx in range(max(0, bx - radius + 1), min(n, bx + radius + 1)):
                cu, cv = mirror_tools.doubled(cx, cy, n)
                if spec.sector(cu, cv) != wedge:
                    continue
                key = ((cu - pu) ** 2 + (cv - pv) ** 2, cy, cx)
                if best is None or key < best:
                    best = key
        if best is not None:
            return best[2], best[1]
    return None


# --------------------------------------------------------------- one-flipped


class _Moved:
    """A unit seen at another position: every other attribute is the original's."""

    def __init__(self, unit, x: float, y: float):
        self._unit, self.x, self.y = unit, x, y

    def __getattr__(self, name):
        return getattr(self._unit, name)


def _reflected_position(unit_const: int, x: float, y: float, n: int, degrees: float) -> tuple[float, float]:
    """mirror_tools._angular_image_position() with a reflection theta -> degrees - theta
    in place of a group element: the footprint centre through the continuous frame, then span_anchor."""

    def through(px: float, py: float) -> tuple[float, float]:
        u, v = _reflect(2 * px - n, 2 * py - n, degrees)
        return (u + n) / 2, (v + n) / 2

    span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
    if span_x == 1 and span_y == 1:
        return through(x, y)
    cx = render_units._span_start(x, span_x) + span_x / 2
    cy = render_units._span_start(y, span_y) + span_y / 2
    ix, iy = through(cx, cy)
    return render_units.span_anchor(
        math.floor(ix - span_x / 2 + 0.5), math.floor(iy - span_y / 2 + 0.5), span_x, span_y
    )


def _one_flipped(clean: _Map, source: _Map) -> np.ndarray:
    """The clean result with the flipped wedge's reachable tiles taken from the
    source wedge's reflection about that wedge's bisector-to-source axis, units
    with them. No mirror-tools internals are patched."""
    spec = mirror_tools.MODE_BY_ID[ROTATIONAL].angular
    n = clean.n
    c = _refl_sum(spec, FLIPPED_WEDGE)
    terrain = clean.terrain.copy()
    replaced: set[tuple[int, int]] = set()
    for y in range(n):
        for x in range(n):
            u, v = mirror_tools.doubled(x, y, n)
            if spec.sector(u, v) != FLIPPED_WEDGE:
                continue
            pu, pv = _reflect(u, v, c)
            if not _on_map(pu, pv, n):
                continue
            snapped = _snap_in_wedge(spec, SOURCE_SLICE, n, pu, pv)
            if snapped is None:
                continue
            terrain[y, x] = source.terrain[snapped[1], snapped[0]]
            replaced.add((x, y))
    units = []
    for player_units in clean.units:
        kept = [u for u in player_units if (int(u.x), int(u.y)) not in replaced]
        for unit in player_units:
            tx, ty = int(unit.x), int(unit.y)
            if not (0 <= tx < n and 0 <= ty < n) or spec.sector(*mirror_tools.doubled(tx, ty, n)) != SOURCE_SLICE:
                continue
            ix, iy = _reflected_position(unit.unit_const, unit.x, unit.y, n, c)
            if not mirror_tools._image_on_map(unit.unit_const, ix, iy, n) or (int(ix), int(iy)) not in replaced:
                continue
            kept.append(_Moved(unit, ix, iy))
        units.append(kept)
    return _repaint(terrain, units, clean.player_colors)


# ------------------------------------------------------------------ runs


@dataclass
class _Pack:
    source_path: Path
    spec: rp.PackSpec


@cache
def _source(path: Path) -> _Map:
    _isolated()
    return _snapshot(load_map_and_units(str(path)))


@cache
def _clean(path: Path) -> _Map:
    return _mirror(path, ROTATIONAL, mirror_tools.OVERLAPS_REFUSE)


def _inject_kaleidoscope(path: Path) -> np.ndarray:
    return _mirror(path, REFLECTIVE, mirror_tools.OVERLAPS_PLACE).rgb


def _inject_one_flipped(path: Path) -> np.ndarray:
    return _one_flipped(_clean(path), _source(path))


INJECTS = {"kaleidoscope": _inject_kaleidoscope, "one-flipped": _inject_one_flipped}
COARSE, LOCALIZED, SPECIFICITY = "kaleidoscope", ("one-flipped",), "b"


def _frame_images(path: Path, inject: str | None) -> dict[str, np.ndarray]:
    a = _clean(path).rgb if inject is None else INJECTS[inject](path)
    return {"a": a, "b": _source(path).rgb}


# ------------------------------------------------------------------ spec

_PREAMBLE = (
    "These are overview images of whole maps from a map editor for a strategy game, seen from directly above: "
    "one small square per map tile, coloured by its ground (water blue, grass and forest greens, sand and "
    "dirt browns) with buildings and other objects as blocks in their owner's colour. Each image is enlarged "
    "by a whole-number factor with no smoothing. Judge only what you can actually see."
)
_CAPTION = "A whole map, seen from above."
_COPIES = (
    "First, for each image, describe any pattern that repeats round the image's centre: how many copies there "
    "are, and how each sits relative to its neighbours (the same layout turned round the centre, or its "
    "left-right mirror image). The map is square and any copies form a circle round its centre, so the corners "
    "outside that circle are not part of the pattern and are ignored. Then: TURNED if an image holds copies "
    "and every copy is the same layout turned about the centre, none a mirror image of another; FLIPPED if "
    "in an image at least one copy is a mirror image of its neighbours; NO-REPEAT if no image holds repeating "
    "copies."
)


def _spec() -> rp.PackSpec:
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=_CAPTION) for fid in "ab")
    checks = (
        rp.Check(id="q1", question=_COPIES, frames=("a", "b"), answers=("TURNED", "FLIPPED", "NO-REPEAT", "CANNOT-TELL")),
    )
    return rp.PackSpec(
        id=PACK_ID, title="Map overview review", frames=frames, checks=checks, preamble=_PREAMBLE,
        injects=tuple(INJECTS),
    )


def generate(path: Path, out_dir: Path, inject: str | None, replica: int = 0) -> list[Path]:
    spec = _spec()
    rp.validate_spec(spec)
    images = _frame_images(path, inject)
    if inject is not None and not rp.changed_pixels(_clean(path).rgb, images["a"]).any():
        raise SystemExit(f"inject {inject}: frame a equals the clean run's, refusing to write it")
    pack_dir = out_dir / spec.id / grp._run_token(spec.id, inject, replica)
    pack_dir.mkdir(parents=True, exist_ok=True)
    written, rendered = [], {}
    for frame in spec.frames:
        scaled, factor = rp.frame_to_band(images[frame.id])
        target = pack_dir / frame.filename
        seam_eyeball._save_png(scaled, target)
        written.append(target)
        rendered[frame.id] = (scaled.shape[1], scaled.shape[0], factor)
    review = pack_dir / "REVIEW.md"
    review.write_text(grp._review_markdown(spec, rendered, pack_dir))
    written.append(review)
    return written


# ------------------------------------------------------------------ check


def wedge_agreement(result: np.ndarray, source: np.ndarray, spec: mirror_tools.AngularSpec) -> list[tuple[float, float, int]]:
    """Per wedge k of `spec`: (agreement with the source under the turn onto
    wedge 0, under the reflection onto wedge 0, tiles counted). A tile counts
    only where both preimages are on the map; each preimage rounds to its tile."""
    n = result.shape[0]
    agree = [[0, 0, 0] for _ in range(spec.wedges)]
    for y in range(n):
        for x in range(n):
            u, v = mirror_tools.doubled(x, y, n)
            k = spec.sector(u, v)
            ru, rv = _turn(u, v, -WEDGE_DEGREES * k)
            fu, fv = _reflect(u, v, _refl_sum(spec, k))
            if not (_on_map(ru, rv, n) and _on_map(fu, fv, n)):
                continue
            row = agree[k]
            row[2] += 1
            here = result[y, x]
            row[0] += bool((source[_round_tile(rv, n), _round_tile(ru, n)] == here).all())
            row[1] += bool((source[_round_tile(fv, n), _round_tile(fu, n)] == here).all())
    return [(r / t if t else 0.0, f / t if t else 0.0, t) for r, f, t in agree]


def _classify(rows) -> str:
    """Per wedge: T (turned), F (flipped) or ? (neither beats the other by the margin)."""
    out = ""
    for rot, ref, _t in rows:
        out += "T" if rot - ref >= CLASSIFY_MARGIN else "F" if ref - rot >= CLASSIFY_MARGIN else "?"
    return out


def self_agreement(rgb: np.ndarray) -> dict[str, float]:
    """The share of tiles matching their own image under 60-, 120- and 180-degree
    turns and under the reflective mode's three reflections, over tiles whose image is on the map."""
    n = rgb.shape[0]
    maps = {f"turn {d}": (lambda u, v, d=d: _turn(u, v, d)) for d in (60, 120, 180)}
    for element in mirror_tools.MODE_BY_ID[REFLECTIVE].angular.elements:
        if element.reflect:
            maps[f"reflect {element.sixths}"] = element.apply
    out = {}
    for name, f in maps.items():
        same = total = 0
        for y in range(n):
            for x in range(n):
                pu, pv = f(*mirror_tools.doubled(x, y, n))
                if not _on_map(pu, pv, n):
                    continue
                total += 1
                same += bool((rgb[_round_tile(pv, n), _round_tile(pu, n)] == rgb[y, x]).all())
        out[name] = same / total if total else 0.0
    return out


# Expected per-wedge pattern per run, on the partition each run's agreement is counted on.
# Pinned, not read from mode 12's elements, so a mode that stopped reflecting fails here.
EXPECTED_WEDGES = {None: "TTTTTT", "one-flipped": "TTTFTT", "kaleidoscope": "TFTFTF"}


def _outside_flipped_wedge(clean: np.ndarray, flipped: np.ndarray) -> int:
    """Tiles `one-flipped` changed outside its wedge (a unit footprint spilling over the edge)."""
    spec = mirror_tools.MODE_BY_ID[ROTATIONAL].angular
    changed = rp.changed_pixels(clean, flipped)
    n = clean.shape[0]
    return sum(
        1
        for y, x in zip(*np.nonzero(changed), strict=True)
        if spec.sector(*mirror_tools.doubled(int(x), int(y), n)) != FLIPPED_WEDGE
    )


def check(path: Path, expect: Path | None) -> None:
    failures: list[str] = []
    spec = _spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    failures.extend(f"leak: {leak}" for leak in rp.leaks(spec))
    source, clean = _source(path), _clean(path)
    for name, m in (("source", source), ("clean", clean)):
        print(f"fallback: {name} {m.fallback}")
        if m.fallback:
            failures.append(f"{name}: minimap drew a palette fallback colour")
    if expect is not None:
        expected = _snapshot(load_map_and_units(str(expect)))
        equal = np.array_equal(expected.rgb, clean.rgb)
        print(f"expect: {expect.name} minimap equals the clean result: {equal}")
        if not equal:
            n = int(rp.changed_pixels(expected.rgb, clean.rgb).sum())
            failures.append(f"expect: {expect.name}'s minimap differs from the clean result on {n} tile(s)")
    again = _mirror(path, ROTATIONAL, mirror_tools.OVERLAPS_REFUSE)
    if not np.array_equal(again.rgb, clean.rgb):
        failures.append("clean: two runs of the copy differ")
    images = {None: _frame_images(path, None)}
    for frame in spec.frames:
        img = images[None][frame.id]
        try:
            scaled, factor = rp.frame_to_band(img)
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
            print(f"frame {frame.id}: {img.shape[1]}x{img.shape[0]} at {factor}x")
        except rp.PackError as exc:
            failures.append(str(exc))
    reach = {}
    for name in INJECTS:
        images[name] = _frame_images(path, name)
        touched = {}
        for frame in spec.frames:
            mask = rp.changed_pixels(images[None][frame.id], images[name][frame.id])
            if mask.any():
                touched[frame.id] = (int(mask.sum()), rp.largest_component_px(mask))
        if not touched:
            failures.append(f"inject {name}: changed no pixels")
        # Always false: b is the cached source image in every run, so it is fixed by construction.
        if SPECIFICITY in touched:
            failures.append(f"inject {name}: reached the specificity frame {SPECIFICITY}")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    coarse = max((comp for _px, comp in reach[COARSE].values()), default=0)
    for name in LOCALIZED:
        for fid, (_px, comp) in reach[name].items():
            if comp >= coarse:
                failures.append(f"inject {name}: {fid} component {comp}px is not under the coarse inject's {coarse}px")
    rotational = mirror_tools.MODE_BY_ID[ROTATIONAL].angular
    reflective = mirror_tools.MODE_BY_ID[REFLECTIVE].angular
    runs = (
        (None, rotational, EXPECTED_WEDGES[None]),
        ("one-flipped", rotational, EXPECTED_WEDGES["one-flipped"]),
        ("kaleidoscope", reflective, EXPECTED_WEDGES["kaleidoscope"]),
    )
    spill = _outside_flipped_wedge(images[None]["a"], images["one-flipped"]["a"])
    print(f"one-flipped: {spill} changed tile(s) outside wedge {FLIPPED_WEDGE}")
    if spill:
        failures.append(f"one-flipped: changed {spill} tile(s) outside wedge {FLIPPED_WEDGE}")
    for name, part, want in runs:
        rows = wedge_agreement(images[name]["a"], source.rgb, part)
        got = _classify(rows)
        shown = " ".join(f"{k}:{rot:.2f}/{ref:.2f}({t})" for k, (rot, ref, t) in enumerate(rows))
        print(f"wedges: {name or 'clean'} {got} (turned/flipped agreement) {shown}")
        if got != want:
            failures.append(f"wedges: {name or 'clean'} measured {got}, expected {want}")
    symmetry = self_agreement(source.rgb)
    print("symmetry: source " + ", ".join(f"{k} {v:.3f}" for k, v in symmetry.items()))
    over = {k: v for k, v in symmetry.items() if v > SYMMETRY_BOUND}
    if over:
        failures.append(f"symmetry: the source matches itself above {SYMMETRY_BOUND} under {sorted(over)}")
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"OK: {PACK_ID} frames couple to checks, land in band, both injects bite, wedges as expected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="the map before the copy (square)")
    parser.add_argument("--expect", type=Path, help="the same copy saved to a file, for --check")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inject", choices=sorted(INJECTS))
    parser.add_argument("--replica", type=int, default=0, help="a second or third opaque directory of one run")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    _isolated()
    if args.check:
        check(source, args.expect.resolve() if args.expect else None)
        return
    for written in generate(source, args.out_dir, args.inject, args.replica):
        print(f"wrote {written}")
    print(f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
          f"{grp._run_token(PACK_ID, args.inject, args.replica)}")


if __name__ == "__main__":
    main()
