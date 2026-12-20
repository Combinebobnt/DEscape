#!/usr/bin/env python3
"""Renders a REVIEW PACK -- a set of framed captures plus a checklist written
before the images exist -- for a blind agent to judge. Always writes, never
pass/fail, no golden images anywhere. Modelled on tools/gen_seam_eyeball.py
and reusing its fixture, crop and render helpers directly.

The problem this exists for is not "a human has to look". It is that the
session which generated a capture already knows what it was supposed to
prove, and passes it. This repo has that recorded twice: a sprite floated
half a tile above ground for days behind a visual confirmation that passed,
and "is the seam line continuous" was read as answering "does the shadow read
as connected". So the deliverable is a checklist fixed in code before any
image exists, handed to a reviewer that is told nothing about what changed.

Run:
    tools/gen_review_pack.py --pack shadow_band
    tools/gen_review_pack.py --pack shadow_band --inject no-apex-wedge
    tools/gen_review_pack.py --pack shadow_band --inject one-flank
    tools/gen_review_pack.py --pack ground_texture --inject old-basis
    tools/gen_review_pack.py --check --pack ground_texture

then hand build/review_pack/<pack>/REVIEW.md to a fresh agent, in its own
call, with nothing else. See tools/REVIEW_PACK.md for the protocol and for
what a verdict may not close. The ground_texture pack (TASK-201's iso
texture continuity) renders a real examples/ map with the real install's
textures, so it needs both; shadow_band needs neither. So does sloped_mip
(TASK-031.60's Sloped mip ladder), which stitches its frames from
SlopedChunkCache.render_rect() at the coarser levels, sprites included. So does
ground_borders (TASK-143's terrain blending on TASK-595's atlas masks), over
two examples/ maps and a dirt patch built in memory.
particle_doodads (TASK-454's Smoke and Flames) needs only the install: a synthetic
flat scene, written to an `objects/` directory so its paths stay neutral.
native_tier (TASK-599's 96 px level) needs both, and writes to `zoom_levels/`.
unit_state (units in a ghosted Unit State, drawn faded) needs both, writes
to `map_objects/`, and lives in review_pack_unit_state.py.

Off-engine throughout (descape.render_iso.composite_rect_iso, no PyQt5), unlike
gen_seam_eyeball.py's main sweep: composite_rect_iso() is byte-identically
the function IsoChunkCache.render_rect() calls per mip chunk, every frame
here is a crop rather than a window grab, and staying Qt-free keeps the tool
clear of the offscreen ViewerWindow's config write-through and its modal
close prompt. Textures are the real .dds set, because that is what the user
sees -- the flat terrain_palette colours a pytest run gets would remove the
texture noise these checks have to survive.

Writes build/review_pack/<pack>/, gitignored. No test reads the PNGs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_seam_eyeball as seam_eyeball
import numpy as np
import review_pack_unit_state as unit_state_pack

from descape import (
    asset_source,
    blend_atlas,
    native_composite,
    render_flat,
    render_iso,
    render_paint,
    render_sloped,
    render_sprites,
    render_units,
    terrain_blend,
    unit_kind,
)
from descape import iso_geometry as ig
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.view_layers import LayerState
from testkit import blend_models
from testkit import review_pack as rp
from testkit.render_family import RENDER, patch, render_global, set_render_global

OUT_DIR = ROOT / "build" / "review_pack"

TILE_PX = render_paint.SMALL_MAP_TILE_PIXELS

# Same reasoning as gen_seam_eyeball._ANCHOR: MapView.set_source() draws a
# map-extent outline near the map's own corner that render_terrain_iso()
# never draws.
_ANCHOR = seam_eyeball._ANCHOR

# Where the straight terrace edge sits in _straight_run_scenario, and the
# span of it each run frame crops.
_RUN_EDGE_Y = 60
_RUN_X0, _RUN_X1 = 56, 65

# The inner corner: A and B one level up, both casting onto N = (A.x+1, A.y).
_CORNER_A = _ANCHOR


def _clear_caches() -> None:
    render_iso._shadow_factors.cache_clear()
    render_iso._seam_factors.cache_clear()


# ---------------------------------------------------------------- fixtures


def _flat_scenario():
    """Elevation 0 everywhere: the specificity control. No step, so no band,
    no seam and no wedge are geometrically possible -- only the real terrain
    texture's own noise. A reviewer that reports marks here has noise-level
    detection, and that is worth learning in the same run rather than a run
    later."""
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in scenario.map_manager.terrain:
        tile.elevation = 0
    return scenario


def _straight_run_scenario():
    """A single half-plane one level up, so every caster along y == _RUN_EDGE_Y
    has a lower back neighbour on ONE side only (up_left) and a level one on
    the other. That one-sidedness is the whole point: it is the configuration
    where the apex wedge's wrong-side flank draws a perpendicular tick, and
    there is no corner anywhere in the frame to confound the question."""
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in scenario.map_manager.terrain:
        tile.elevation = 1 if tile.y >= _RUN_EDGE_Y else 0
    return scenario


def _corner_scenario():
    """A = (x, y) and B = (x+1, y+1) one level up, so both cast onto
    N = (x+1, y): the smallest inner corner, where the two bands meet at the
    casters' unshaded diamond tip columns."""
    ax, ay = _CORNER_A
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in scenario.map_manager.terrain:
        tile.elevation = 1 if (tile.x, tile.y) in ((ax, ay), (ax + 1, ay + 1)) else 0
    return scenario


def _tiles_bbox_px(proj, tiles, max_elev: int, pad_px: int = 0):
    """Screen-pixel bounds covering every named tile at both elevation 0 and
    max_elev, plus skirt and contact-shadow headroom below -- the same
    technique as gen_seam_eyeball._crop_bbox_px and gen_elevation_reference's
    own version."""
    xs, ys = [], []
    for tx, ty in tiles:
        for elev in (0, max_elev):
            sx, sy = ig.tile_screen_origin(tx, ty, elev, proj)
            xs += [sx, sx + 2 * proj.half_w]
            ys += [sy, sy + 2 * proj.half_h]
    ys.append(max(ys) + max_elev * proj.elev_step)
    return (
        max(0, min(xs) - pad_px),
        max(0, min(ys) - pad_px),
        max(xs) + pad_px,
        max(ys) + pad_px,
    )


def _projection(scenario, pct: int):
    mm = scenario.map_manager
    return ig.canvas_size_and_origin(
        mm.map_width, mm.map_height, TILE_PX, ig.MIN_ELEVATION, ig.MAX_ELEVATION, elev_step_pct=pct
    )


def _render_rect(scenario, proj, box) -> np.ndarray:
    """Off-engine render of one screen-pixel rect, not the whole canvas.

    composite_rect_iso() is exactly the function IsoChunkCache.render_rect()
    calls per mip chunk, and tools/verify_iso_chunks.py asserts a rect render
    is byte-identical to the same region of a full-canvas one -- so cropping
    at render time rather than after costs nothing in fidelity and takes the
    pack from a 7680x4320 canvas per frame to a few hundred pixels square.
    That is the difference between a --check a test run can afford and one it
    cannot.
    """
    mm = scenario.map_manager
    elevations = np.zeros((mm.map_height, mm.map_width), dtype=np.int64)
    for tile in mm.terrain:
        elevations[tile.y, tile.x] = tile.elevation
    x0, y0, x1, y1 = box
    return render_iso.composite_rect_iso(
        scenario,
        x0,
        y0,
        x1,
        y1,
        elevations,
        proj,
        TILE_PX,
        units_by_tile={},
        building_bboxes={},
        with_units=False,
    )


# ----------------------------------------------------------------- injects


class _GeometryPatch:
    """Swaps one descape.iso_geometry entry point for the run, and clears both
    factor caches on the way in and out. the render modules reach these functions
    through the module attribute, and _shadow_factors() reaches them the same
    way, so indices and factors stay the same length under a patch."""

    def __init__(self, inject) -> None:
        self.inject = inject

    def __enter__(self):
        if self.inject is not None:
            self.saved = getattr(ig, self.inject.attr)
            setattr(ig, self.inject.attr, self.inject.fn)
        _clear_caches()
        return self

    def __exit__(self, *exc):
        if self.inject is not None:
            setattr(ig, self.inject.attr, self.saved)
        _clear_caches()


_EMPTY = np.zeros(0, dtype=np.int64)


def _inject_no_apex_wedge(_tile_px, _rise_px):
    """COARSE. Gates the apex-wedge pass off entirely, reopening the hole at
    every junction along a terrace so a run of adjacent casters reads as
    separate blocks instead of one band. Validates only that the reviewer is
    looking at the right frame and can see the band at all."""
    return (_EMPTY, _EMPTY, _EMPTY, _EMPTY)


# Bound before any patch swaps the module attribute, so the inject can wrap it.
_HEAD_APEX_INDICES = ig.shadow_apex_indices


def _inject_one_flank(tile_px, rise_px):
    """LOCALIZED, and on the run frames an inverted control. Keeps only the
    wedge's up-left flank (dst_x <= half_w) at every caster: the side split
    the GH #15 back-out removed, applied globally. On the one-sided run that
    drops exactly the 1px tick and nothing else; on the band and corner it
    drops the connective flank of each caster whose lower side is up-right."""
    dst_y, dst_x, depth, span = _HEAD_APEX_INDICES(tile_px, rise_px)
    half_w, _half_h = ig.half_dims(tile_px)
    keep = dst_x <= half_w
    return dst_y[keep], dst_x[keep], depth[keep], span[keep]


@dataclass(frozen=True)
class _Inject:
    """One known defect: which iso_geometry entry point it replaces, the
    replacement, and the bound --check holds it to. `bound=None` marks the
    pack's coarse inject, which is asserted on component count instead."""

    attr: str
    fn: object
    bound: object


# Largest one-flank piece is 16 px (one tick at pct 100); band pct 100 is the
# widest reach at 0.675% changed.
ONE_FLANK_BOUND = rp.LocalizedBound(max_changed_fraction=0.01, max_component_px=16)

# The earlier localized injects (notch-inject, no-tip) toggled passes the
# GH #15 back-out removed; one-flank replaces them for the line-style render.
INJECTS = {
    "no-apex-wedge": _Inject("shadow_apex_indices", _inject_no_apex_wedge, None),
    "one-flank": _Inject("shadow_apex_indices", _inject_one_flank, ONE_FLANK_BOUND),
}

# The coarse inject is the yardstick any localized one is localized AGAINST,
# so "they differ in size" is asserted on the frames they share rather than
# only against a constant.
COARSE_INJECT = "no-apex-wedge"

# no-apex-wedge must genuinely break the contour, not merely change pixels.
# Clean reads 1 connected component on the pyramid band at pct 100 (the wedge
# bridges into the next terrace ring there; 3 at pct 50); with the wedge gone
# it reads 18.
COARSE_MIN_COMPONENT_RATIO = 3.0

# Topology is countable, so it is asserted here rather than asked of a
# reviewer. Band at pct 100: one piece. Corner diff mask: the two casters'
# lines stop either side of a 2-column bare slot at the vertex, so two pieces.
CLEAN_BAND_COMPONENTS = 1
CLEAN_CORNER_COMPONENTS = 2

# one-flank on the run frames removes one tick per apex in frame and keeps the
# run whole. 11, not 9: the padded crop catches apexes beyond the 9 named run
# tiles, so a change here after a crop-box change is a crop change.
ONE_FLANK_RUN_TICKS = 11
ONE_FLANK_TICK_MAX_PX = 16


# ----------------------------------------------------------------- rendering


def _render_pair(scenario, pct: int, box_tiles, max_elev: int, pad_px: int):
    """(shipped crop, contact-neutralised crop). The control neutralises
    CONTACT_SHADE ONLY, leaving the seam line in place, so the amplified diff
    isolates the contact band by itself. Neutralising both would fold the
    continuous seam line into the same mask and hide exactly the breaks
    band_connectivity asks about."""
    import pytest

    proj = _projection(scenario, pct)
    box = _tiles_bbox_px(proj, box_tiles, max_elev, pad_px=pad_px)
    _clear_caches()
    shipped = _render_rect(scenario, proj, box)
    try:
        with pytest.MonkeyPatch.context() as mp:
            set_render_global(mp, "CONTACT_SHADE", 1.0)
            _clear_caches()
            control = _render_rect(scenario, proj, box)
    finally:
        _clear_caches()
    return shipped, control


_BAND_TILES = [
    (tx, ty)
    for tx in range(_ANCHOR[0] - seam_eyeball.PYRAMID_RADIUS, _ANCHOR[0] + seam_eyeball.PYRAMID_RADIUS + 1)
    for ty in range(_ANCHOR[1] - seam_eyeball.PYRAMID_RADIUS, _ANCHOR[1] + seam_eyeball.PYRAMID_RADIUS + 1)
]
_RUN_TILES = [(tx, ty) for tx in range(_RUN_X0, _RUN_X1) for ty in (_RUN_EDGE_Y - 1, _RUN_EDGE_Y)]
_CORNER_TILES = [
    (_CORNER_A[0] + dx, _CORNER_A[1] + dy) for dx in (-1, 0, 1, 2) for dy in (-1, 0, 1, 2)
]

# (fixture, tiles the crop must cover, that fixture's peak elevation).
_SCENES = {
    "band": (seam_eyeball._pyramid_scenario, _BAND_TILES, seam_eyeball.PYRAMID_MAX_ELEV),
    "run": (_straight_run_scenario, _RUN_TILES, 1),
    "corner": (_corner_scenario, _CORNER_TILES, 1),
    # Same fixture geometry and framing as the run frames, so the specificity
    # control differs from them only in having no step to cast anything.
    "flat": (_flat_scenario, _RUN_TILES, 1),
}

_SCENARIO_CACHE: dict[str, object] = {}

# Context kept around the feature once the crop tightens onto it. Enough to
# see the edge sitting in real ground, not so much that the ground wins the
# frame.
_FEATURE_PAD_PX = 12


def _scenario(scene: str):
    if scene not in _SCENARIO_CACHE:
        _SCENARIO_CACHE[scene] = _SCENES[scene][0]()
    return _SCENARIO_CACHE[scene]


def _scene_pair(scene: str, pct: int, box=None):
    """(shipped crop, control crop), tightened onto where the contact shading
    actually landed rather than onto the tiles it was cast from.

    `box` is passed in for an injected run so every pack frames the identical
    view: a defect that widened the feature would otherwise widen the crop
    with it, and the reviewer could read which pack it was holding off the
    framing alone.
    """
    _factory, tiles, max_elev = _SCENES[scene]
    raw, control = _render_pair(_scenario(scene), pct, tiles, max_elev, 0)
    if box is None:
        box = rp.feature_bbox(rp.changed_pixels(raw, control), _FEATURE_PAD_PX, raw.shape[:2])
    return rp.crop(raw, box), rp.crop(control, box)


def _clean_boxes() -> dict[tuple[str, int], tuple[int, int, int, int]]:
    """Feature crop boxes, measured once off the un-injected render."""
    boxes = {}
    with _GeometryPatch(None):
        for scene, pcts in (("band", (50, 100)), ("run", (10, 50, 100)), ("corner", (50, 100))):
            for pct in pcts:
                _factory, tiles, max_elev = _SCENES[scene]
                raw, control = _render_pair(_scenario(scene), pct, tiles, max_elev, 0)
                boxes[(scene, pct)] = rp.feature_bbox(
                    rp.changed_pixels(raw, control), _FEATURE_PAD_PX, raw.shape[:2]
                )
    return boxes


def _flat_frame(size: tuple[int, int]) -> np.ndarray:
    """The specificity control, cropped to the same pixel size as the run
    frames it sits beside. There is no feature to crop to here, by
    construction -- that is the whole point of the frame."""
    factory, tiles, max_elev = _SCENES["flat"]
    if "flat" not in _SCENARIO_CACHE:
        _SCENARIO_CACHE["flat"] = factory()
    scenario = _SCENARIO_CACHE["flat"]
    proj = _projection(scenario, 100)
    x0, y0, _x1, _y1 = _tiles_bbox_px(proj, tiles, max_elev)
    height, width = size
    _clear_caches()
    return _render_rect(scenario, proj, (x0, y0, x0 + width, y0 + height))


# --------------------------------------------------------------- pack specs


def _shadow_band_spec() -> rp.PackSpec:
    """The pilot pack, re-posed in round 3 and straight_run_edge again in round 4. Each question sits on frames that
    can answer it: a pyramid for whether the band breaks, a pure one-sided
    straight run for perpendicular artifacts, a bare inner corner for whether
    its vertex mass is split, and a flat field where none of them is possible.
    Every closed question's EXCLUDE clause is written against a mask measured
    off the injects themselves, not against assumed geometry."""
    frames: list[rp.Frame] = []
    for pct in (50, 100):
        frames += [
            rp.Frame(f"band_pct{pct}_raw", f"band_pct{pct}_raw.png", "raw", caption=f"Terraced hill, vertical scale {pct}%."),
            rp.Frame(
                f"band_pct{pct}_control",
                f"band_pct{pct}_control.png",
                "control",
                caption=f"The same hill with one shading pass switched off, vertical scale {pct}%.",
            ),
            rp.Frame(
                f"band_pct{pct}_diff",
                f"band_pct{pct}_diff.png",
                "diff",
                caption=(
                    f"Amplified difference of the two frames above, vertical scale {pct}%. "
                    "Only the pixels that pass touched, on black."
                ),
            ),
        ]
    for pct in (10, 50, 100):
        frames += [
            rp.Frame(
                f"run_pct{pct}_raw",
                f"run_pct{pct}_raw.png",
                "raw",
                caption=f"A single straight terrace edge, vertical scale {pct}%.",
            ),
            rp.Frame(
                f"run_pct{pct}_diff",
                f"run_pct{pct}_diff.png",
                "diff",
                caption=f"Amplified difference against the same edge with one shading pass switched off, vertical scale {pct}%.",
            ),
        ]
    for pct in (50, 100):
        frames += [
            rp.Frame(
                f"corner_pct{pct}_raw",
                f"corner_pct{pct}_raw.png",
                "raw",
                caption=f"Two raised tiles meeting at a corner over one lower tile, vertical scale {pct}%.",
            ),
            rp.Frame(
                f"corner_pct{pct}_control",
                f"corner_pct{pct}_control.png",
                "control",
                caption=f"The same corner with one shading pass switched off, vertical scale {pct}%.",
            ),
            rp.Frame(
                f"corner_pct{pct}_diff",
                f"corner_pct{pct}_diff.png",
                "diff",
                caption=(
                    f"Amplified difference of the two corner frames above, vertical scale {pct}%. "
                    "Only the pixels that pass touched, on black."
                ),
            ),
        ]
    frames.append(
        rp.Frame(
            "flat_raw",
            "flat_raw.png",
            "raw",
            caption="Ground at a single uniform height, same terrain and same scale as the straight-edge frames.",
        )
    )

    checks = (
        rp.Check(
            id="band_connectivity",
            question=(
                "First, in your own words, describe the shading the two amplified difference "
                "frames show along each terrace ring of the hill: where it is thick, where it "
                "thins, and whether it ever stops.\n\n"
                "Then the closed question, which is about whether that shading is broken, not "
                "about how even or how thick it is. Judge it on the difference frames, where only "
                "the pixels one shading pass touched appear, on black. The raw and switched-off "
                "frames are context only: both carry a separate thin dark line along every "
                "terrace edge, drawn by a different pass, and a line that also appears in the "
                "switched-off frame is NOT what this question asks about, however continuous or "
                "broken it looks.\n"
                "- A BREAK is a place where a ring's shading stops entirely: plain black, with no "
                "shading at all, between two separate pieces of it. At this enlargement such a "
                "stretch is at least about 40 pixels long.\n"
                "- NOT a break: a stretch where the shading thins to a single line only a few "
                "pixels thick at this enlargement (one pixel in the original) but carries on to "
                "the next piece. That counts as connected, however thin it is beside the thicker "
                "pieces it joins, and however much the ring looks like a row of blocks strung on "
                "a line.\n\n"
                "Answer BREAKS-PRESENT if at least one ring has a break, NO-BREAKS if every "
                "ring's shading is continuous, even where only a thin line carries it."
            ),
            frames=(
                "band_pct50_raw",
                "band_pct50_control",
                "band_pct50_diff",
                "band_pct100_raw",
                "band_pct100_control",
                "band_pct100_diff",
            ),
            answers=("BREAKS-PRESENT", "NO-BREAKS", "CANNOT-TELL"),
        ),
        rp.Check(
            id="straight_run_edge",
            # Measured on the run frames: the tick is 1 px thick, even (shade 0.64-0.65),
            # sloped against the contour and reaching 9 / 16 rows off it at pct 50 / 100;
            # every other contact pixel stays within 2 rows of the contour, graded 0.64-0.88.
            question=(
                "First, in your own words, describe every dark mark you can see along this straight "
                "terrace edge: how thick it is, which direction it runs compared with the edge, how "
                "far it reaches away from the edge, and whether its darkness is even or fades.\n\n"
                "Then the closed question, which is about ONE kind of mark and not about anything "
                "else you described. The edge is a dark contour line running diagonally across the "
                "frame. Two things are NOT what this question asks about:\n"
                "- The contour itself getting thicker for a short stretch, once per tile, with its "
                "darkness fading along that stretch, while it keeps running in the contour's own "
                "direction and stays within about 8 pixels of the line at this enlargement. That is "
                "this edge's expected shading, however blocky or uneven it looks.\n"
                "- The end of a stretch of contour shading, where the shading along the edge stops "
                "and the next stretch starts. Such an end may be cut at a slant, but it stays on the "
                "contour, within about 8 pixels of it at this enlargement.\n"
                "A CROSS-LINE is a thin straight line, about one pixel thick in the original and so "
                "a few pixels thick at this enlargement, of even darkness end to end, that starts at "
                "the contour and runs away from it along the OTHER diagonal, sloping the opposite way "
                "to the contour, and reaches well clear of it into the open ground: at least about "
                "30 pixels off the contour at this enlargement on the 50% and 100% frames. On the 10% "
                "frame such a line may be only a stub.\n\n"
                "Judge this on the raw frames. The amplified difference frames may corroborate what "
                "you already see there, but cannot settle it on their own: they show every pixel the "
                "pass touched, expected shading included, so a mark that only appears in a difference "
                "frame does not count. "
                "Answer CROSS-LINE if such lines appear, NO-CROSS-LINE if none do."
            ),
            frames=(
                "run_pct10_raw",
                "run_pct10_diff",
                "run_pct50_raw",
                "run_pct50_diff",
                "run_pct100_raw",
                "run_pct100_diff",
            ),
            answers=("CROSS-LINE", "NO-CROSS-LINE", "CANNOT-TELL"),
        ),
        # Raw before diff: once a reviewer has seen the amplified mass, it would
        # be judging the raw frames from memory of it.
        rp.Check(
            id="corner_raw_shape",
            question=(
                "Look only at the two raw corner frames. First, in your own words, describe the "
                "dark mass in the middle of the frame, where the shading from the two raised tiles "
                "meets over the lower tile between them, and anything that runs into it.\n\n"
                "Then the closed question. Is that mass split through by a narrow vertical column "
                "of un-darkened ground, as bright as the open ground around it, running its full "
                "depth from top to bottom? Two things are NOT such a split: the stepped outline "
                "of the mass, where its depth changes in small steps every couple of columns; and "
                "the terrain texture's own light and dark mottling. "
                "Answer SPLIT if such a column is present, WHOLE if the mass is one continuous "
                "piece across its width."
            ),
            frames=("corner_pct50_raw", "corner_pct100_raw"),
            answers=("SPLIT", "WHOLE", "CANNOT-TELL"),
        ),
        rp.Check(
            id="corner_shape",
            question=(
                "Now the amplified difference frames of the same corner, where only the pixels "
                "one shading pass touched appear, on black; the switched-off frames are context "
                "only. First, in your own words, describe the bright shape in the middle of the "
                "frame, where the two tiles' shading meets, and anything that joins it.\n\n"
                "Then the closed question, which is about that middle mass only. Is it split "
                "through by a narrow vertical column with no shading at all, plain black, running "
                "its full depth from top to bottom? Two things are NOT such a split:\n"
                "- The stepped outline of the mass, where its depth changes in small steps every "
                "couple of columns. That is its expected edge.\n"
                "- Any break in the thin lines leading away from the mass to either side. That is "
                "about the lines, not the mass, and does not count however clear it is.\n\n"
                "Answer SPLIT if such a column is present, WHOLE if the mass is one continuous "
                "piece across its width."
            ),
            frames=("corner_pct50_control", "corner_pct50_diff", "corner_pct100_control", "corner_pct100_diff"),
            answers=("SPLIT", "WHOLE", "CANNOT-TELL"),
        ),
        rp.Check(
            id="flat_ground_marks",
            question=(
                "Are there any short dark marks, ticks or lines on this ground, other than the "
                "terrain texture's own mottling? "
                "MARKS-PRESENT if yes, NO-MARKS if the ground carries only its texture."
            ),
            frames=("flat_raw",),
            answers=("MARKS-PRESENT", "NO-MARKS", "CANNOT-TELL"),
        ),
    )

    return rp.PackSpec(
        id="shadow_band",
        title="Terrain shading review",
        frames=tuple(frames),
        checks=checks,
        preamble=(
            "These are offscreen renders from an isometric map editor. Each frame is a crop, "
            "enlarged by a whole-number factor with no smoothing, so a one-pixel feature in the "
            "original appears that many pixels wide here. Judge only what you can actually see."
        ),
        injects=tuple(INJECTS),
    )


# ------------------------------------------------------ ground_texture pack


GROUND_MAP = ROOT / "examples" / "8tp3w9j.aoe2scenario"
GRASS, FOREST = 0, 10  # GRASS_1, FOREST_OAK
# FARM_0 (g_fc1.dds): 40 furrows across the texture's rows, constant along its
# columns, so pattern_joins has lines to see shifted at a border. FARM (7) is the fallback.
FIELD = 29

# frame id -> (style, tile_px, centre tile, crop (w, h), terrain ids it may show).
# Regions measured off GROUND_MAP: 18x18 level grass at (122, 92) and an
# unrelated one at (158, 113), a 14x14 grass hillside (one level per tile at
# most) at (212, 145), a level forest edge at (15, 189), a sloping one at
# (39, 136). A FIELD frame renders the map with every GRASS tile repainted to
# FIELD (the map has no farm terrain of its own). --check asserts every crop
# shows only its own terrain, and the level ones no elevation feature, so a
# map edit cannot quietly change a frame.
_GROUND_FRAMES = {
    "grass_angled": ("stepped", 64, (131, 101), (512, 256), (GRASS,)),
    "grass_angled_near": ("stepped", 128, (131, 101), (720, 360), (GRASS,)),
    "grass_hillside": ("sloped", 64, (219, 152), (384, 192), (GRASS,)),
    "forest_edge_angled": ("stepped", 64, (21, 195), (384, 192), (GRASS, FOREST)),
    "forest_edge_hillside": ("sloped", 64, (45, 142), (384, 192), (GRASS, FOREST)),
    "field_angled": ("stepped", 64, (131, 101), (384, 192), (FIELD,)),
    "grass_overhead": ("flat", 64, (167, 122), (512, 256), (GRASS,)),
}
# Flat blits whole contiguous crops, so no per-cell join can break there.
_GROUND_SPECIFICITY = "grass_overhead"
_FIELD_FRAMES = tuple(fid for fid, frame in _GROUND_FRAMES.items() if FIELD in frame[4])

_GROUND_SCENES: dict[int | None, tuple] = {}


def _frame_repaint(frame_id: str) -> int | None:
    return FIELD if frame_id in _FIELD_FRAMES else None


def _ground_scenario(repaint: int | None):
    """A fresh load of GROUND_MAP, every GRASS tile set to `repaint` if given:
    map-wide, so a crop is as pure as its grass twin's and no blend reaches it."""
    scenario = load_map_and_units(str(GROUND_MAP))
    if repaint is not None:
        for tile in scenario.map_manager.terrain:
            if tile.terrain_id == GRASS:
                tile.terrain_id = repaint
    return scenario


def _ground_scene(repaint: int | None = None):
    """(scenario, elevations), loaded once per repaint. Elevations are the
    map's own whatever the repaint."""
    if repaint not in _GROUND_SCENES:
        scenario = _ground_scenario(repaint)
        if repaint is None:
            mm = scenario.map_manager
            elevations = np.zeros((mm.map_height, mm.map_width), dtype=np.int64)
            for tile in mm.terrain:
                elevations[tile.y, tile.x] = tile.elevation
        else:
            elevations = _ground_scene()[1]
        _GROUND_SCENES[repaint] = (scenario, elevations)
    return _GROUND_SCENES[repaint]


def _ground_render(frame_id: str, scenario=None, elevations=None) -> np.ndarray:
    """One frame at 1:1, off-engine and settings-free: tile_px and the
    default elev_step are explicit, so neither a user's graphics quality nor
    their vertical scale moves a crop."""
    style, tile_px, (cx, cy), (cw, ch), _terrains = _GROUND_FRAMES[frame_id]
    if scenario is None:
        scenario, elevations = _ground_scene(_frame_repaint(frame_id))
    if style == "flat":
        x0, y0 = (2 * cx + 1) * tile_px // 2 - cw // 2, (2 * cy + 1) * tile_px // 2 - ch // 2
        return render_flat.composite_rect_flat(scenario, x0, y0, x0 + cw, y0 + ch, tile_px, with_units=False)
    mm = scenario.map_manager
    proj = ig.canvas_size_and_origin(
        mm.map_width, mm.map_height, tile_px, ig.MIN_ELEVATION, ig.MAX_ELEVATION,
        elev_step_pct=ig.ELEV_STEP_DEFAULT_PCT, corner_headroom_steps=1 if style == "sloped" else 0,
    )
    sx, sy = ig.tile_screen_origin(cx, cy, int(elevations[cy, cx]), proj)
    x0, y0 = sx + proj.half_w - cw // 2, sy + proj.half_h - ch // 2
    if style == "sloped":
        rise = ig.corner_rise_px(elevations, proj, rule=render_sloped.SLOPE_CORNER_RULE)
        return render_sloped.composite_rect_sloped(
            scenario, x0, y0, x0 + cw, y0 + ch, rise, proj, tile_px, {}, {}, with_units=False,
            fold=ig.tile_folds(elevations),
        )
    return render_iso.composite_rect_iso(
        scenario, x0, y0, x0 + cw, y0 + ch, elevations, proj, tile_px, {}, {}, with_units=False
    )


def _legacy_inverse_sample(dst_x, dst_y, half_w: int, half_h: int, tile_px: int):
    """The pre-TASK-201 basis, verbatim: the centre quarter of each crop,
    its axes turned 45 degrees to _crop_offset's progression."""
    u = (dst_x + 0.5 - half_w) / half_w
    v = (dst_y + 0.5 - half_h) / half_h
    a = (u + v) / 2.0
    b = (v - u) / 2.0
    src_x = np.clip(np.floor((a + 1.0) / 2.0 * tile_px), 0, tile_px - 1).astype(np.int64)
    src_y = np.clip(np.floor((b + 1.0) / 2.0 * tile_px), 0, tile_px - 1).astype(np.int64)
    return src_y, src_x


_REAL_TEXTURE_AT = asset_source.terrain_texture_at


def _field_texture(tile_px: int) -> np.ndarray | None:
    return asset_source.terrain_texture_at(FIELD, asset_source.terrain_texture_size(tile_px))


def _half_period(tile_px: int) -> int:
    """Half a furrow of the served FIELD texture, in texels: its row means'
    FFT peak, so a texture with another furrow density keeps the shift at
    half a period (g_fm1.dds has 40 furrows across its side)."""
    texture = _field_texture(tile_px)
    rows = (texture.astype(np.float64) @ np.array([0.299, 0.587, 0.114])).mean(axis=1)
    spectrum = np.abs(np.fft.rfft(rows - rows.mean()))
    peak_bin = int(np.argmax(spectrum[1:])) + 1
    return round(texture.shape[0] / peak_bin / 2)


_TEXTURE_VARIANTS: dict[tuple, np.ndarray] = {}


def _texture_variant(kind: str, tile_px: int):
    """A terrain_texture_at stand-in serving one derived texture at the size
    asked. "unfiltered" ignores `angled` (no prefilter is its point); "turned"
    turns the variant asked for."""

    def get(terrain_id: int, size: int, angled: bool = False):
        path = asset_source.get_terrain_texture_path(terrain_id)
        if path is None:
            return None
        angled = angled and kind != "unfiltered"
        key = (kind, path, tile_px, size, angled)
        if key not in _TEXTURE_VARIANTS:
            _TEXTURE_VARIANTS[key] = _derive_texture(kind, path, terrain_id, tile_px, size, angled)
        return _TEXTURE_VARIANTS[key]

    return get


def _derive_texture(kind: str, path: Path, terrain_id: int, tile_px: int, size: int, angled: bool = False) -> np.ndarray:
    from PIL import Image

    if kind == "unfiltered":
        # The same size the loader makes, point-sampled with no prefilter.
        with Image.open(path) as img:
            arr = np.array(img.convert("RGB").resize((size, size), Image.Resampling.NEAREST))
    else:
        # Every crop block whose (bx + by) is odd, turned 90 degrees in place:
        # a checkerboard of turned cells at this tile_px.
        arr = np.array(_REAL_TEXTURE_AT(terrain_id, size, angled=angled))
        n = arr.shape[0] // tile_px
        for by in range(n):
            for bx in range(n):
                if (bx + by) % 2:
                    ys, xs = slice(by * tile_px, (by + 1) * tile_px), slice(bx * tile_px, (bx + 1) * tile_px)
                    arr[ys, xs] = np.rot90(arr[ys, xs])
    arr.flags.writeable = False
    return arr


def _patch_old_basis(_style, _tile_px):
    """COARSE. The pre-TASK-201 render: every cell's crop read in the old
    basis, so no cell's pattern continues into its neighbour's."""
    return [(ig, "_inverse_sample", _legacy_inverse_sample)]


def _patch_unfiltered(style, tile_px):
    """COARSE, angled frames only. Point-sampled source with no prefilter,
    on top of the angled views' ~2.8:1 vertical minification."""
    return [] if style == "flat" else [(asset_source, "terrain_texture_at", _texture_variant("unfiltered", tile_px))]


def _patch_turned(style, tile_px):
    """COARSE, angled frames only. Every other cell's crop turned 90
    degrees, in a checkerboard."""
    return [] if style == "flat" else [(asset_source, "terrain_texture_at", _texture_variant("turned", tile_px))]


# Each lists (object, attribute, replacement) for one frame's render. All are
# coarse: the localized one-cell-shift and its direction check were dropped
# (TASK-213); orientation is pinned in tests/test_texture_continuity.py.
GROUND_INJECTS = {
    "old-basis": _patch_old_basis,
    "unfiltered": _patch_unfiltered,
    "turned-cells": _patch_turned,
}


def _clear_texture_caches() -> None:
    """Every memo holding index tables derived from _inverse_sample."""
    for fn in (
        ig.diamond_indices,
        ig.skirt_quad_indices,
        ig.sloped_quad_indices,
        native_composite.stepped_tables,
        native_composite.sloped_shapes,
    ):
        fn.cache_clear()
    _clear_caches()


def _ground_frame_images(inject: str | None) -> dict[str, np.ndarray]:
    import pytest

    images = {}
    for frame_id, (style, tile_px, *_rest) in _GROUND_FRAMES.items():
        patches = GROUND_INJECTS[inject](style, tile_px) if inject else []
        try:
            with pytest.MonkeyPatch.context() as mp:
                for target, name, new in patches:
                    patch(mp, target, name, new)
                _clear_texture_caches()
                images[frame_id] = _ground_render(frame_id)
        finally:
            _clear_texture_caches()
    return images


def _ground_texture_spec() -> rp.PackSpec:
    """TASK-201's iso texture continuity, on a real map with real textures.
    Each check's options are written against the injects' measured masks:
    a break is a cell's border (old-basis and turned-cells break every one),
    and speckle is the isolated-pixel rate --check measures, ~0.5% on clean
    angled grass against ~10% unfiltered. No localized inject: a one-cell
    furrow shift went unseen at 64 px and no closer frame passed (TASK-213)."""
    angled = (
        "grass_angled", "grass_angled_near", "grass_hillside", "forest_edge_angled", "forest_edge_hillside",
        "field_angled",
    )
    captions = {
        "grass_angled": "Grassland on level ground, angled view, normal zoom.",
        "grass_angled_near": "The same grassland, angled view, zoomed in.",
        "grass_hillside": "Grassland on a hillside, angled view; the ground slopes across the frame.",
        "forest_edge_angled": "Where grassland meets forest floor, level ground, angled view.",
        "forest_edge_hillside": "Where grassland meets forest floor on a hillside, angled view.",
        "field_angled": "Ploughed farmland on level ground, angled view.",
        "grass_overhead": (
            "Grassland seen straight from above, same ground texture and same zoom as the first angled "
            "grassland frame. Here each map cell is a square."
        ),
    }
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=captions[fid]) for fid in _GROUND_FRAMES)
    breaks_rule = (
        "- A BREAK is a straight edge, at least one cell long, where the pattern on one side does not "
        "continue on the other: the blades, specks and blotches stop at the line and an unrelated stretch "
        "of the same kind of ground starts. Lines or furrows that reach such an edge and carry on beyond it "
        "shifted sideways, so they no longer line up across it, count as a break too. One such edge "
        "anywhere counts, even if every other cell joins up, and a single cell whose pattern does not "
        "match any of its neighbours counts.\n"
    )
    checks = (
        rp.Check(
            id="pattern_joins",
            question=(
                "In the angled frames the ground is a grid of diamond-shaped map cells seen from an angle, each "
                "painted with a patch of a ground texture. No grid lines are drawn. First, in your own words, "
                "describe how the ground's pattern behaves across each frame: does it read as one continuous "
                "surface, or can you make out individual cells, and if so, by what (lines, mismatched pattern, "
                "brightness)?\n\n"
                "Then the closed question, which is about whether the PATTERN breaks at cell borders within one "
                "kind of ground (grass, forest floor, or ploughed farmland), not about brightness.\n"
                + breaks_rule
                + "- NOT a break: (1) the border between two different kinds of ground, where grassland meets "
                "forest floor; that line is expected however sharp it is. (2) On the hillside frames, a change "
                "in brightness, or a stretch or squash of the pattern, where the slope changes, while the "
                "pattern itself carries on across the line. (3) The texture's own blotches and streaks.\n\n"
                "Answer BREAKS-PRESENT if at least one break is visible, NO-BREAKS if the pattern carries on "
                "across every cell border within each kind of ground."
            ),
            frames=angled,
            answers=("BREAKS-PRESENT", "NO-BREAKS", "CANNOT-TELL"),
        ),
        rp.Check(
            id="fine_grain",
            question=(
                "Compare the three angled grassland frames with the overhead grassland frame, which shows the "
                "same grass texture at the same zoom seen straight from above. First, in your own words, "
                "describe the fine-scale look of the angled grass against the overhead: grain size, sharpness, "
                "and any isolated bright or dark single pixels, glitter, jagged one-pixel streaks or rippling "
                "bands.\n\n"
                "Then the closed question. Does the angled grass carry pixel-level noise the overhead does not: "
                "isolated single bright and dark pixels or one-pixel jagged streaks sprinkled densely all over "
                "the grass, so it reads as glittery or salt-and-pepper rather than as a grass texture? An "
                "occasional stray pixel here and there does NOT count, and neither does a finer or more "
                "compressed grain, which is expected because the angled view squeezes the ground vertically.\n\n"
                "Answer SPECKLED if such dense pixel noise is present, SMOOTH if the angled grass reads as "
                "cleanly as the overhead apart from that expected squeeze."
            ),
            frames=("grass_angled", "grass_angled_near", "grass_hillside", "grass_overhead"),
            answers=("SPECKLED", "SMOOTH", "CANNOT-TELL"),
        ),
        rp.Check(
            id="overhead_joins",
            question=(
                "Look only at the overhead grassland frame, where each map cell is a square. No grid lines are "
                "drawn. First, in your own words, describe how the ground's pattern behaves across the frame.\n\n"
                "Then the closed question.\n"
                + breaks_rule
                + "- NOT a break: the texture's own blotches and streaks.\n\n"
                "Answer BREAKS-PRESENT if at least one break is visible, NO-BREAKS if the pattern carries on "
                "across the whole frame."
            ),
            frames=(_GROUND_SPECIFICITY,),
            answers=("BREAKS-PRESENT", "NO-BREAKS", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="ground_texture",
        title="Ground texture review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders of bare ground (no units or objects) from a map editor for a strategy "
            "game. Each frame is a crop, enlarged by a whole-number factor with no smoothing, so a one-pixel "
            "feature in the original appears that many pixels wide here. Judge only what you can actually see."
        ),
        injects=tuple(GROUND_INJECTS),
    )


# Isolated-pixel speckle, as fine_grain's options are written: a pixel more
# than SPECKLE_DELTA luma from its 3x3 median. Measured 2026-11-24 with the angled prefilter (TASK-691):
# clean grass_angled / grass_angled_near / grass_hillside 0.04 / 0.53 / 0.04% (3.51% near before it),
# overhead 0.16%, the unfiltered inject 10.01 / 8.28 / 7.46%.
SPECKLE_DELTA = 30
CLEAN_SPECKLE_MAX = 0.015
UNFILTERED_SPECKLE_MIN = 0.05


def _speckle_rate(img: np.ndarray) -> float:
    from numpy.lib.stride_tricks import sliding_window_view

    luma = img.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    med = np.median(sliding_window_view(luma, (3, 3)), axis=(-2, -1))
    return float((np.abs(luma[1:-1, 1:-1] - med) > SPECKLE_DELTA).mean())


def _ground_prerequisites() -> str | None:
    """Why the ground_texture pack cannot render here, or None."""
    if not GROUND_MAP.is_file():
        return f"needs {GROUND_MAP.relative_to(ROOT)} (the gitignored examples/ corpus)"
    if asset_source.get_install_path() is None:
        return "needs a configured AoE2:DE install for the terrain textures"
    return None


def _ground_purity_failures() -> list[str]:
    """Each crop shows only its own terrain, and the level ones no elevation
    feature: re-render with every other terrain swapped (and, for Stepped,
    the whole map flattened to the frame's level) and require no change."""
    failures = []
    for frame_id, (style, _tile_px, (cx, cy), _size, terrains) in _GROUND_FRAMES.items():
        base_scn, base_elev = _ground_scene(_frame_repaint(frame_id))
        clean = _ground_render(frame_id)
        scn = _ground_scenario(_frame_repaint(frame_id))
        for tile in scn.map_manager.terrain:
            if tile.terrain_id not in terrains:
                tile.terrain_id = 6 if tile.terrain_id != 6 else 14
        if not np.array_equal(_ground_render(frame_id, scn, base_elev), clean):
            failures.append(f"frame {frame_id}: a terrain other than {terrains} reaches the crop")
        if style == "stepped":
            level = np.full_like(base_elev, base_elev[cy, cx])
            if not np.array_equal(_ground_render(frame_id, base_scn, level), clean):
                failures.append(f"frame {frame_id}: an elevation feature reaches the crop")
    return failures


def _check_ground_texture() -> None:
    """--check for ground_texture: spec coupling, frame band, crop purity,
    each inject's reach (printed), every angled frame touched and the
    specificity frame untouched by every inject, and the speckle rates
    fine_grain's options rest on."""
    reason = _ground_prerequisites()
    if reason:
        raise SystemExit(f"ground_texture: {reason}")
    failures: list[str] = []
    spec = _ground_texture_spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    failures += _ground_purity_failures()

    clean = _ground_frame_images(None)
    for frame in spec.frames:
        try:
            scaled, _factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))

    angled = [fid for fid in _GROUND_FRAMES if fid != _GROUND_SPECIFICITY]
    injected_by_name = {}
    for name in GROUND_INJECTS:
        injected = injected_by_name[name] = _ground_frame_images(name)
        touched = {}
        for frame_id in _GROUND_FRAMES:
            mask = rp.changed_pixels(clean[frame_id], injected[frame_id])
            changed = int(np.count_nonzero(mask))
            if changed:
                touched[frame_id] = (changed, rp.largest_component_px(mask))
        if _GROUND_SPECIFICITY in touched:
            failures.append(f"inject {name}: reached the specificity frame {_GROUND_SPECIFICITY}")
        missed = [fid for fid in angled if fid not in touched]
        if missed:
            failures.append(f"inject {name}: changed nothing in {', '.join(missed)}")
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")

    rates = []
    for frame_id in _check_frames(spec, "fine_grain"):
        clean_rate = _speckle_rate(clean[frame_id])
        noisy_rate = _speckle_rate(injected_by_name["unfiltered"][frame_id])
        rates.append(f"{frame_id} {clean_rate:.2%}/{noisy_rate:.2%}")
        if frame_id == _GROUND_SPECIFICITY:
            continue
        if clean_rate > CLEAN_SPECKLE_MAX:
            failures.append(f"{frame_id}: clean speckle {clean_rate:.2%} over {CLEAN_SPECKLE_MAX:.1%}")
        if noisy_rate < UNFILTERED_SPECKLE_MIN:
            failures.append(f"{frame_id}: unfiltered speckle {noisy_rate:.2%} under {UNFILTERED_SPECKLE_MIN:.0%}")
    print(f"speckle (clean/unfiltered): {', '.join(rates)}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: ground_texture frames couple to its checks, land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px and "
        f"show only their own terrain; every inject bites every angled frame, none reaches "
        f"{_GROUND_SPECIFICITY}"
    )


def _check_frames(spec: rp.PackSpec, check_id: str) -> tuple[str, ...]:
    return next(c.frames for c in spec.checks if c.id == check_id)


# ------------------------------------------------------ sprite_shrink pack
#
# GH #254 (TASK-440): Graphics Quality Default and above shrinks sprites with a premultiplied box
# filter instead of the nearest gather. Real install sprites only, on a flat grey ground; units
# and the building are composited piece by piece through render_paint._clipped_paint_rgba, as the map does.


# (const, rotation): an archer, a spearman and a farmer with a hoe, and a market, each at a facing
# where the nearest gather breaks thin parts (measured: ink components per figure). The units get
# frames of their own, or the market's width would set their enlargement. The archer faces 1.963,
# not round 1's 0.0, whose 1x bow limb is three components in the art itself (SHRINK_FIGURE_1X_COMPONENTS).
_SHRINK_GROUPS = {"figures": ((4, 1.963), (93, 3.142), (259, 1.571)), "building": ((84, 0.0),)}
# Every figure in a 1x frame is one ink component, so the specificity frames carry no native gap.
SHRINK_FIGURE_1X_COMPONENTS = 1
_SHRINK_TEAM = 1
# frame id -> (group, half_w): 0.67x and 0.33x (the 64 and 32 px/tile levels at Default), and 1x,
# where neither filter changes a pixel, so neither symptom can occur.
_SHRINK_FRAMES = {
    "figures_1": ("figures", 32), "building_1": ("building", 32),
    "figures_2": ("figures", 48), "building_2": ("building", 48),
    "figures_3": ("figures", 16), "building_3": ("building", 16),
}
_SHRINK_SPECIFICITY = ("figures_2", "building_2")
_SHRINK_SHRUNK = ("figures_1", "building_1", "figures_3", "building_3")
_SHRINK_GROUND = 128
_SHRINK_PAD = 8
SHRINK_INJECTS = {"nearest": None, "straight-average": "edge-px"}
SHRINK_COARSE_INJECT = "nearest"
# The fringe measure (_shrink_fringe()): edge px whose own colour, in the clean render, is at
# least SHRINK_LIGHT above the ground, rendered at least SHRINK_FRINGE_DELTA below it. A correct
# blend of a light colour and the ground never lands below the ground, so clean's is 0 by
# construction. Straight-average measured 0.73 and 0.89 on the building frames (234 and 73 light
# edge px, 2026-10-22), 0.35 and 0.83 on the figures (17 and 6 px, too few to gate on), so a
# frame with SHRINK_LIGHT_MIN_PX light edge px must reach SHRINK_STRAIGHT_FRINGE_MIN.
SHRINK_LIGHT = 16
SHRINK_FRINGE_DELTA = 8
SHRINK_LIGHT_MIN_PX = 50
SHRINK_STRAIGHT_FRINGE_MIN = 0.5
SHRINK_STRAY_DELTA_MAX = 1


def _straight_box(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    """The straight-average inject: _box_resize_rgba()'s taps without premultiplying, so a
    transparent px's colour (black) is averaged into its opaque neighbours', either way on each
    axis as _box_resize_rgba() resamples."""
    from descape import unit_sprites

    src_h, src_w = rgba.shape[:2]
    ys, wy = unit_sprites._area_taps(src_h, height)
    xs, wx = unit_sprites._area_taps(src_w, width)
    src = rgba.astype(np.float32)
    rows = sum(wy[:, k, None, None] * src[ys[:, k]] for k in range(wy.shape[1]))
    out = sum(wx[None, :, k, None] * rows[:, xs[:, k]] for k in range(wx.shape[1]))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


@contextmanager
def _shrink_inject(name: str | None):
    """Smooth resampling on (the clean run and straight-average) or off (nearest), with the scaled
    and icon caches dropped on both sides so no run reads another's sprites."""
    from descape import unit_sprites

    was, real = unit_sprites.smooth_shrink(), unit_sprites._box_resize_rgba
    unit_sprites.set_smooth_shrink(name != "nearest")
    if name == "straight-average":
        unit_sprites._box_resize_rgba = _straight_box
    unit_sprites._scaled_cache.clear()
    unit_sprites._icon_cache.clear()
    unit_sprites.clear_slice_cache()
    try:
        yield
    finally:
        unit_sprites._box_resize_rgba = real
        unit_sprites.set_smooth_shrink(was)
        unit_sprites._scaled_cache.clear()
        unit_sprites._icon_cache.clear()
        unit_sprites.clear_slice_cache()


def _shrink_lineup(
    frame_id: str, frames: dict | None = None, groups: dict | None = None
) -> tuple[np.ndarray, list[tuple[np.ndarray, int, int]]]:
    """(frame, figures): the frame's group left to right, hotspots on one baseline, each piece
    painted onto the grey ground; figures are (rgba, x0, y0), each figure's own pieces flattened
    by source-over at its place in the frame, for the --check measurements. `frames` and `groups`
    are the pack's frame and group tables (default sprite_shrink's)."""
    from descape import unit_sprites

    group, half_w = (frames or _SHRINK_FRAMES)[frame_id]
    placed = []
    for const, rotation in (groups or _SHRINK_GROUPS)[group]:
        pieces = unit_sprites.sprite_pieces_for(const, rotation, _SHRINK_TEAM, half_w)
        if not pieces:
            raise SystemExit(f"sprite_shrink: const {const} draws no sprite on this install")
        boxes = [
            (p.dx - p.draw.hotspot_x, p.dy - p.draw.hotspot_y, p.draw.rgba.shape[1], p.draw.rgba.shape[0]) for p in pieces
        ]
        left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
        right, bottom = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
        placed.append((pieces, boxes, left, top, right, bottom))
    above = max(-p[3] for p in placed)
    below = max(p[5] for p in placed)
    width = sum(p[4] - p[2] for p in placed) + _SHRINK_PAD * (len(placed) + 1)
    frame = np.full((above + below + 2 * _SHRINK_PAD, width, 3), _SHRINK_GROUND, dtype=np.uint8)
    figures = []
    x = _SHRINK_PAD
    for pieces, boxes, left, top, right, bottom in placed:
        ax, ay = x - left, _SHRINK_PAD + above  # the hotspot
        flat = np.zeros((bottom - top, right - left, 4), dtype=np.uint8)
        for piece, (bx, by, _w, _h) in zip(pieces, boxes, strict=True):
            render_paint._clipped_paint_rgba(frame, ay + by, ax + bx, piece.draw.rgba)
            unit_sprites._source_over(flat, by - top, bx - left, piece.draw.rgba)
        figures.append((flat, ax + left, ay + top))
        x += right - left + _SHRINK_PAD
    return frame, figures


def _shrink_frame_images(inject: str | None) -> dict[str, np.ndarray]:
    with _shrink_inject(inject):
        return {fid: _shrink_lineup(fid)[0] for fid in _SHRINK_FRAMES}


def _sprite_shrink_spec() -> rp.PackSpec:
    """GH #254's box-filtered sprite shrink: thin parts and outlines at the two shrinking levels,
    and the 1x frames where neither filter can change a pixel (specificity)."""
    captions = {
        "figures": "Three figures standing on a plain grey background, left to right: an archer, a spearman and a "
        "farmer holding a hoe.",
        "building": "A market building with stalls, a bell tower and a rope, on a plain grey background.",
    }
    frames = tuple(
        rp.Frame(fid, f"{fid}.png", "raw", caption=captions[group]) for fid, (group, _hw) in _SHRINK_FRAMES.items()
    )
    small, large = ", ".join(_SHRINK_SHRUNK), " and ".join(_SHRINK_SPECIFICITY)
    sizes = (
        f"Frames {small} show three figures and a market building at two smaller sizes; frames {large} show the same "
        "figures and building drawn larger, for comparison."
    )
    not_broken = (
        "(1) a part that stays continuous but changes in thickness, colour or brightness along its length, faint, "
        "greyish or see-through stretches included; (2) a part passing behind another part; (3) a gap that the larger "
        "frames show too, such as between two separate stalls, crates or barrels"
    )
    checks = (
        rp.Check(
            id="thin_parts",
            question=(
                f"{sizes} First, in your own words, describe the thinnest straight parts in the smaller frames, such "
                "as the bow and its string, the spear's shaft, the hoe's handle, and the market's rope, poles, "
                "railings and beams, and how each one looks along its length.\n\n"
                "Then the closed question. In the smaller frames, is any such thin straight part drawn broken: "
                "interrupted by gaps of grey background so that it shows as a row of separate dashes or dots, or with "
                "a stretch missing so that its pieces float apart, where the larger frames show one continuous piece? "
                f"NOT broken: {not_broken}.\n\n"
                "Answer BROKEN if at least one thin straight part is broken, WHOLE if every one runs unbroken."
            ),
            frames=(*_SHRINK_SHRUNK, *_SHRINK_SPECIFICITY),
            answers=("BROKEN", "WHOLE", "CANNOT-TELL"),
        ),
        rp.Check(
            id="edge_tone",
            question=(
                f"{sizes} First, in your own words, describe the outer edges of the figures and the building in the "
                "smaller frames, where they meet the grey background, and the colour of their thin parts (the spear "
                "shaft, the hoe handle, the bow, the market's rope and poles), each compared with how the same edge "
                "or part looks in the larger frames.\n\n"
                "Then the closed question. In the smaller frames, is there a dark fringe that the larger frames do not "
                "have: pixels along the edge of a light-coloured part, or along a light-coloured thin part, that are "
                "darker than both that part's own colour in the larger frames and the grey background? NOT a dark "
                "fringe: (1) a dark outline or dark colour that the same part also has in the larger frames; (2) an "
                "edge or thin part that looks paler, greyer or fainter than in the larger frames, blending toward the "
                "grey; (3) a part that is missing or broken in places.\n\n"
                "Answer DARK-FRINGE if you see such a fringe, CLEAN if you do not."
            ),
            frames=(*_SHRINK_SHRUNK, *_SHRINK_SPECIFICITY),
            answers=("DARK-FRINGE", "CLEAN", "CANNOT-TELL"),
        ),
        rp.Check(
            id="large_figures",
            question=(
                f"Frames {large} show three figures and a market building. Is any thin straight part in them, such as "
                "the bow, the spear's shaft, the hoe's handle, or the market's rope, poles and railings, drawn broken "
                "into a row of separate dashes or dots by gaps of grey background, where the object itself would be "
                "one continuous piece? Not counted: a part that changes in thickness or colour along its length, a "
                "part passing behind another part, and gaps between separate objects such as stalls, crates or "
                "barrels.\n\n"
                "Answer PRESENT if you see such a broken part, NONE if you do not."
            ),
            frames=_SHRINK_SPECIFICITY,
            answers=("PRESENT", "NONE", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="sprite_shrink",
        title="Figure detail review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for an isometric strategy game: game figures drawn over a "
            "flat grey ground. Each frame is enlarged by a whole-number factor with no smoothing, so one original "
            "pixel appears as a square block of pixels. Judge only what you can actually see."
        ),
        injects=tuple(SHRINK_INJECTS),
    )


def _shrink_prerequisites() -> str | None:
    if asset_source.get_install_path() is None:
        return "needs a configured AoE2:DE install for the unit and building art"
    return None


def _shrink_luma(frame: np.ndarray) -> np.ndarray:
    return frame.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def _shrink_edges() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per shrunk frame, two masks from the clean render: its edge px (figure px with 0 < alpha
    < 255, the only px premultiplying changes) and the light ones among them, whose own colour
    is at least SHRINK_LIGHT above the ground."""
    masks = {}
    with _shrink_inject(None):
        for fid in _SHRINK_SHRUNK:
            frame, figures = _shrink_lineup(fid)
            edge = np.zeros(frame.shape[:2], dtype=bool)
            light = np.zeros(frame.shape[:2], dtype=bool)
            for rgba, x0, y0 in figures:
                at = (slice(y0, y0 + rgba.shape[0]), slice(x0, x0 + rgba.shape[1]))
                partial = (rgba[..., 3] > 0) & (rgba[..., 3] < 255)
                edge[at] |= partial
                light[at] |= partial & (_shrink_luma(rgba[..., :3]) >= _SHRINK_GROUND + SHRINK_LIGHT)
            masks[fid] = (edge, light)
    return masks


def _shrink_components(inject: str | None) -> dict[str, int]:
    """Per shrunk frame, ink (alpha > 0) components summed over its figures."""
    with _shrink_inject(inject):
        return {
            fid: sum(rp.components(rgba[..., 3] > 0) for rgba, _x0, _y0 in _shrink_lineup(fid)[1])
            for fid in _SHRINK_SHRUNK
        }


def _shrink_fringe(frame: np.ndarray, light: np.ndarray) -> float:
    """The fraction of the light edge px rendered at least SHRINK_FRINGE_DELTA below the ground."""
    if not light.any():
        return 0.0
    return float(np.mean(_shrink_luma(frame)[light] <= _SHRINK_GROUND - SHRINK_FRINGE_DELTA))


def _check_sprite_shrink() -> None:
    """--check for sprite_shrink: spec coupling, frame band, both 1x frames untouched by every
    inject, each inject reaching every shrunk frame, straight-average moving nothing off the edge
    px beyond float rounding and staying under nearest's largest delta; then the symptom each
    check rests on, measured per shrunk frame. thin_parts: nearest breaks the ink into more
    components than the clean render, straight-average keeps the clean count (its alpha is the
    same). edge_tone: the clean render puts no light edge px below the ground (_shrink_fringe(),
    0 by construction), nearest none either, straight-average at least SHRINK_STRAIGHT_FRINGE_MIN."""
    reason = _shrink_prerequisites()
    if reason:
        raise SystemExit(f"sprite_shrink: {reason}")
    failures: list[str] = []
    spec = _sprite_shrink_spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    clean = _shrink_frame_images(None)
    for frame in spec.frames:
        try:
            scaled, _factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))

    with _shrink_inject(None):
        for fid in _SHRINK_SPECIFICITY:
            if _SHRINK_FRAMES[fid][0] != "figures":
                continue
            counts = [rp.components(rgba[..., 3] > 0) for rgba, _x0, _y0 in _shrink_lineup(fid)[1]]
            print(f"{fid}: ink components per figure {counts}")
            if any(count != SHRINK_FIGURE_1X_COMPONENTS for count in counts):
                failures.append(f"{fid}: a figure's own art is {counts} ink components at 1x, a native gap the specificity check would see")

    edges = _shrink_edges()
    images = {None: clean}
    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name, bound in SHRINK_INJECTS.items():
        injected = images[name] = _shrink_frame_images(name)
        touched = {}
        for fid in _SHRINK_FRAMES:
            mask = rp.changed_pixels(clean[fid], injected[fid])
            if mask.any():
                touched[fid] = (int(np.count_nonzero(mask)), rp.largest_component_px(mask))
            if bound is not None and fid in edges:
                # Off the edge px, only float rounding may move a byte.
                delta = np.abs(clean[fid].astype(int) - injected[fid].astype(int))[~edges[fid][0]]
                if delta.size and delta.max() > SHRINK_STRAY_DELTA_MAX:
                    failures.append(f"inject {name} on {fid}: moves a px off the edge px by {delta.max()}")
        if stray := [fid for fid in _SHRINK_SPECIFICITY if fid in touched]:
            failures.append(f"inject {name} changed the 1x frames {', '.join(stray)}, where no filter should")
        if missed := [fid for fid in _SHRINK_SHRUNK if fid not in touched]:
            failures.append(f"inject {name}: changed nothing in {', '.join(missed)}")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    coarse = reach[SHRINK_COARSE_INJECT]
    for name, bound in SHRINK_INJECTS.items():
        if bound is None:
            continue
        for fid, (_px, comp) in sorted(reach[name].items()):
            if fid in coarse and comp >= coarse[fid][1]:
                failures.append(
                    f"inject {name} on {fid}: largest delta {comp} px is not under the coarse inject's "
                    f"{coarse[fid][1]} px there, so the two no longer differ in size"
                )

    components = {name: _shrink_components(name) for name in (None, *SHRINK_INJECTS)}
    gated: set[int] = set()
    for fid in _SHRINK_SHRUNK:
        c_count, n_count, s_count = (components[name][fid] for name in (None, "nearest", "straight-average"))
        light = edges[fid][1]
        c_fringe, n_fringe, s_fringe = (
            _shrink_fringe(images[name][fid], light) for name in (None, "nearest", "straight-average")
        )
        print(
            f"{fid}: ink components clean {c_count} / nearest {n_count} / straight-average {s_count}; light edge px "
            f"{int(light.sum())}, below the ground: clean {c_fringe:.2f} / nearest {n_fringe:.2f} / "
            f"straight-average {s_fringe:.2f}"
        )
        if n_count <= c_count:
            failures.append(f"{fid}: nearest leaves {n_count} ink components, not more than the clean {c_count}")
        if s_count != c_count:
            failures.append(f"{fid}: straight-average moved the ink components {c_count} -> {s_count}; its alpha should not")
        if c_fringe:
            failures.append(f"{fid}: the clean render puts {c_fringe:.2f} of the light edge px below the ground")
        if light.sum() >= SHRINK_LIGHT_MIN_PX:
            gated.add(_SHRINK_FRAMES[fid][1])
            if s_fringe < SHRINK_STRAIGHT_FRINGE_MIN:
                failures.append(
                    f"{fid}: straight-average puts {s_fringe:.2f} of the light edge px below the ground, "
                    f"under {SHRINK_STRAIGHT_FRINGE_MIN}"
                )
    if missing := {_SHRINK_FRAMES[fid][1] for fid in _SHRINK_SHRUNK} - gated:
        failures.append(f"half_w {sorted(missing)}: no frame has {SHRINK_LIGHT_MIN_PX} light edge px to gate edge_tone on")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: sprite_shrink frames couple to its checks and land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px; no inject "
        f"touches the 1x frames; nearest breaks the ink into more components on every shrunk frame; straight-average "
        f"keeps the components, puts light edge px below the ground where the clean render puts none, moves nothing "
        f"else, and stays under nearest's largest delta"
    )


# -------------------------------------------------------- sprite_grow pack
#
# Graphics Quality Default and above area-resamples sprites enlarged by a non-whole factor (the 128 px
# level's 4/3, Flat icons), where the nearest gather doubles every third row and column. Same groups,
# ground and injects as sprite_shrink; the 2x frames take the gather either way, so no inject may move them.

# frame id -> (group, half_w): 4/3 (the 128 px level) and 2x (the 192 px level). Icons take a tile_px
# instead: Flat's 64 px level fits these figures at 1.1-1.5x, so the gather doubles a line every few, as at
# 4/3 (at 128 px they reach 2.2-3x, where its blocks of 3 and 4 px read as nearly even).
_GROW_FRAMES = {
    "figures_1": ("figures", 64), "building_1": ("building", 64),
    "figures_2": ("figures", 96), "building_2": ("building", 96),
    "figures_3": ("icons", 64),
}
_GROW_SPECIFICITY = ("figures_2", "building_2")
# The archer keeps sprite_shrink's round 1 facing here: this pack's verdicts were measured on it.
_GROW_GROUPS = {**_SHRINK_GROUPS, "figures": ((4, 0.0), (93, 3.142), (259, 1.571))}
_GROW_ENLARGED = ("figures_1", "building_1", "figures_3")
# building_2 is 776 px wide, so no whole factor lands it in the band: its middle columns only.
_GROW_CROP_W = 740
# The unevenness measure (_grow_repeats()): the fraction of adjacent ink row and column pairs that are
# byte-identical. The gather at 4/3 repeats one line in four; an area resample blends every seam.
GROW_NEAREST_REPEATS_MIN = 0.15
GROW_AREA_REPEATS_MAX = 0.05


def _grow_icon_lineup() -> tuple[np.ndarray, list[tuple[np.ndarray, int, int]]]:
    """The figures group's Flat icons in one-tile footprints of the 64 px level, bottoms on one
    baseline, as _shrink_lineup() lays out sprites."""
    from descape import unit_sprites

    tile_px = _GROW_FRAMES["figures_3"][1]
    icons = []
    for const, rotation in _GROW_GROUPS["figures"]:
        icon = unit_sprites.icon_for(const, rotation, _SHRINK_TEAM, tile_px, tile_px)
        if icon is None:
            raise SystemExit(f"sprite_grow: const {const} draws no icon on this install")
        icons.append(icon.rgba)
    height = max(rgba.shape[0] for rgba in icons) + 2 * _SHRINK_PAD
    width = sum(rgba.shape[1] for rgba in icons) + _SHRINK_PAD * (len(icons) + 1)
    frame = np.full((height, width, 3), _SHRINK_GROUND, dtype=np.uint8)
    figures, x = [], _SHRINK_PAD
    for rgba in icons:
        y = height - _SHRINK_PAD - rgba.shape[0]
        render_paint._clipped_paint_rgba(frame, y, x, rgba)
        figures.append((rgba, x, y))
        x += rgba.shape[1] + _SHRINK_PAD
    return frame, figures


def _grow_lineup(frame_id: str) -> tuple[np.ndarray, list[tuple[np.ndarray, int, int]]]:
    if _GROW_FRAMES[frame_id][0] == "icons":
        return _grow_icon_lineup()
    frame, figures = _shrink_lineup(frame_id, _GROW_FRAMES, _GROW_GROUPS)
    if frame.shape[1] > _GROW_CROP_W:
        x0 = (frame.shape[1] - _GROW_CROP_W) // 2
        frame = frame[:, x0:x0 + _GROW_CROP_W]
        figures = [(rgba, fx - x0, fy) for rgba, fx, fy in figures]
    return frame, figures


def _grow_frame_images(inject: str | None) -> dict[str, np.ndarray]:
    with _shrink_inject(inject):
        return {fid: _grow_lineup(fid)[0] for fid in _GROW_FRAMES}


def _sprite_grow_spec() -> rp.PackSpec:
    """Sprites enlarged by a non-whole factor: thin parts' pixel sizes and edge tone at the 128 px
    level and on Flat's 64 px icons, and the 2x frames where no resample changes a pixel (specificity)."""
    captions = {
        "figures": "Three figures standing on a plain grey background, left to right: an archer, a spearman and a "
        "farmer holding a hoe.",
        "building": "A market building with stalls, a bell tower and a rope, on a plain grey background.",
        "icons": "The same three figures, left to right, each fitted into a square on a plain grey background.",
    }
    cropped = "The middle part of a market building with stalls, a bell tower and a rope, on a plain grey background."
    frames = tuple(
        rp.Frame(fid, f"{fid}.png", "raw", caption=cropped if fid == "building_2" else captions[group])
        for fid, (group, _hw) in _GROW_FRAMES.items()
    )
    small, large = ", ".join(_GROW_ENLARGED), " and ".join(_GROW_SPECIFICITY)
    sizes = (
        f"Frames {small} show three figures, a market building, and the figures again fitted into squares; frames "
        f"{large} show the same figures and building drawn at another size, for comparison."
    )
    checks = (
        rp.Check(
            id="thin_parts",
            question=(
                f"{sizes} First, in your own words, describe the thinnest straight parts in frames {small}, such as "
                "the bow and its string, the spear's shaft, the hoe's handle, and the market's rope, poles, railings "
                "and beams, and how each one looks along its length, including the sizes of the square pixel blocks "
                "or steps it is built from.\n\n"
                "Then the closed question. In those frames, is any such thin part drawn unevenly: built from pixel "
                "blocks or steps of two clearly different sizes, some about twice as long or as thick as the rest, so "
                "that it reads as irregular dashes or a lumpy line, where the comparison frames show the same part "
                "built from blocks of one size? NOT uneven: (1) a part whose blocks are all about one size but whose "
                "borders between blocks look soft or blended; (2) a part passing behind another part; (3) a part "
                "that changes in thickness or colour gradually along its length, as it does in the comparison "
                "frames; (4) gaps or separate dashes that the comparison frames show too, such as the short streaks "
                "beside the archer or the gaps between separate stalls, crates or barrels.\n\n"
                "Answer UNEVEN if at least one thin part is drawn unevenly, EVEN if every one is even."
            ),
            frames=(*_GROW_ENLARGED, *_GROW_SPECIFICITY),
            answers=("UNEVEN", "EVEN", "CANNOT-TELL"),
        ),
        rp.Check(
            id="edge_tone",
            question=(
                f"{sizes} First, in your own words, describe the outer edges of the figures and the building in "
                f"frames {small}, where they meet the grey background, and the colour of their thin parts (the spear "
                "shaft, the hoe handle, the bow, the market's rope and poles), each compared with how the same edge "
                "or part looks in the comparison frames.\n\n"
                f"Then the closed question. In frames {small}, is there a dark fringe that the comparison frames do "
                "not have: pixels along the edge of a light-coloured part, or along a light-coloured thin part, that "
                "are darker than both that part's own colour in the comparison frames and the grey background? NOT a "
                "dark fringe: (1) a dark outline or dark colour that the same part also has in the comparison "
                "frames; (2) an edge that looks softer, paler or greyer than in the comparison frames, blending "
                "toward the grey; (3) blocks of different sizes along a part.\n\n"
                "Answer DARK-FRINGE if you see such a fringe, CLEAN if you do not."
            ),
            frames=(*_GROW_ENLARGED, *_GROW_SPECIFICITY),
            answers=("DARK-FRINGE", "CLEAN", "CANNOT-TELL"),
        ),
        rp.Check(
            id="large_figures",
            question=(
                f"Frames {large} show three figures and part of a market building. Is any thin straight part in "
                "them, such as the bow, the spear's shaft, the hoe's handle, or the market's rope, poles and "
                "railings, built from square pixel blocks or steps of two clearly different sizes, some about twice "
                "as long or as thick as the rest? Not counted: a part passing behind another part, and a part that "
                "changes in thickness or colour gradually along its length.\n\n"
                "Answer PRESENT if you see such a part, NONE if you do not."
            ),
            frames=_GROW_SPECIFICITY,
            answers=("PRESENT", "NONE", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="sprite_grow",
        title="Figure detail review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for an isometric strategy game: game figures drawn over a "
            "flat grey ground. Each frame is enlarged by a whole-number factor with no smoothing, so one pixel of the "
            "render appears as a square block of pixels. Judge only what you can actually see."
        ),
        injects=tuple(SHRINK_INJECTS),
    )


def _grow_repeats(figures: list[tuple[np.ndarray, int, int]]) -> float:
    """Of the adjacent row and column pairs holding ink, over every figure, the fraction that are
    byte-identical: an even resample blends each seam, the 4/3 gather repeats one line in four."""
    same = total = 0
    for rgba, _x0, _y0 in figures:
        for arr in (rgba, rgba.transpose(1, 0, 2)):
            ink = (arr[..., 3] > 0).any(axis=1)
            pairs = ink[1:] & ink[:-1]
            equal = (arr[1:] == arr[:-1]).all(axis=(1, 2))
            same += int(np.count_nonzero(equal & pairs))
            total += int(np.count_nonzero(pairs))
    return same / total if total else 0.0


def _check_sprite_grow() -> None:
    """--check for sprite_grow: spec coupling and leaks, frame band, each inject changing every
    enlarged frame and leaving both 2x frames byte-identical, straight-average moving nothing off
    the edge px beyond float rounding and staying under nearest's largest delta; then the symptom
    each check rests on, per enlarged frame. thin_parts: nearest repeats at least
    GROW_NEAREST_REPEATS_MIN of the ink lines, the clean render and straight-average at most
    GROW_AREA_REPEATS_MAX. edge_tone: the clean render puts no light edge px below the ground,
    straight-average at least SHRINK_STRAIGHT_FRINGE_MIN where a frame has enough of them."""
    reason = _shrink_prerequisites()
    if reason:
        raise SystemExit(f"sprite_grow: {reason}")
    failures: list[str] = []
    spec = _sprite_grow_spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    if leaked := rp.leaks(spec):
        failures.append(f"leaks: {leaked}")
    if any(word in _PACK_DIRS["sprite_grow"] for word in ("grow", "enlarg", "upscal")):
        failures.append("the pack directory names its subject")

    lineups = {}
    for name in (None, *SHRINK_INJECTS):
        with _shrink_inject(name):
            lineups[name] = {fid: _grow_lineup(fid) for fid in _GROW_FRAMES}
    clean = {fid: lineup[0] for fid, lineup in lineups[None].items()}
    for frame in spec.frames:
        try:
            scaled, _factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))

    edges, lights = {}, {}
    for fid in _GROW_ENLARGED:
        frame, figures = lineups[None][fid]
        edge = np.zeros(frame.shape[:2], dtype=bool)
        light = np.zeros(frame.shape[:2], dtype=bool)
        for rgba, x0, y0 in figures:
            # Clipped to the frame, in case a crop ever reaches an enlarged frame.
            ys = slice(max(0, y0), min(frame.shape[0], y0 + rgba.shape[0]))
            xs = slice(max(0, x0), min(frame.shape[1], x0 + rgba.shape[1]))
            part = rgba[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
            partial = (part[..., 3] > 0) & (part[..., 3] < 255)
            edge[ys, xs] |= partial
            light[ys, xs] |= partial & (_shrink_luma(part[..., :3]) >= _SHRINK_GROUND + SHRINK_LIGHT)
        edges[fid], lights[fid] = edge, light

    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name, bound in SHRINK_INJECTS.items():
        touched = {}
        for fid in _GROW_FRAMES:
            injected = lineups[name][fid][0]
            mask = rp.changed_pixels(clean[fid], injected)
            if mask.any():
                touched[fid] = (int(np.count_nonzero(mask)), rp.largest_component_px(mask))
            if bound is not None and fid in edges:
                delta = np.abs(clean[fid].astype(int) - injected.astype(int))[~edges[fid]]
                if delta.size and delta.max() > SHRINK_STRAY_DELTA_MAX:
                    failures.append(f"inject {name} on {fid}: moves a px off the edge px by {delta.max()}")
        if stray := [fid for fid in _GROW_SPECIFICITY if fid in touched]:
            failures.append(f"inject {name} changed the 2x frames {', '.join(stray)}, which must stay byte-identical")
        if missed := [fid for fid in _GROW_ENLARGED if fid not in touched]:
            failures.append(f"inject {name}: changed nothing in {', '.join(missed)}")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    coarse = reach[SHRINK_COARSE_INJECT]
    for name, bound in SHRINK_INJECTS.items():
        if bound is None:
            continue
        for fid, (_px, comp) in sorted(reach[name].items()):
            if fid in coarse and comp >= coarse[fid][1]:
                failures.append(
                    f"inject {name} on {fid}: largest delta {comp} px is not under the coarse inject's "
                    f"{coarse[fid][1]} px there, so the two no longer differ in size"
                )

    gated = 0
    for fid in _GROW_ENLARGED:
        repeats = {name: _grow_repeats(lineups[name][fid][1]) for name in (None, *SHRINK_INJECTS)}
        fringe = {name: _shrink_fringe(lineups[name][fid][0], lights[fid]) for name in (None, *SHRINK_INJECTS)}
        print(
            f"{fid}: repeated ink lines clean {repeats[None]:.3f} / nearest {repeats['nearest']:.3f} / "
            f"straight-average {repeats['straight-average']:.3f}; light edge px {int(lights[fid].sum())}, below the "
            f"ground: clean {fringe[None]:.2f} / nearest {fringe['nearest']:.2f} / "
            f"straight-average {fringe['straight-average']:.2f}"
        )
        if repeats["nearest"] < GROW_NEAREST_REPEATS_MIN:
            failures.append(f"{fid}: nearest repeats {repeats['nearest']:.3f} of the ink lines, under {GROW_NEAREST_REPEATS_MIN}")
        failures.extend(
            f"{fid}: {name or 'clean'} repeats {repeats[name]:.3f} of the ink lines, over {GROW_AREA_REPEATS_MAX}"
            for name in (None, "straight-average") if repeats[name] > GROW_AREA_REPEATS_MAX
        )
        if fringe[None]:
            failures.append(f"{fid}: the clean render puts {fringe[None]:.2f} of the light edge px below the ground")
        if lights[fid].sum() >= SHRINK_LIGHT_MIN_PX:
            gated += 1
            if fringe["straight-average"] < SHRINK_STRAIGHT_FRINGE_MIN:
                failures.append(
                    f"{fid}: straight-average puts {fringe['straight-average']:.2f} of the light edge px below the "
                    f"ground, under {SHRINK_STRAIGHT_FRINGE_MIN}"
                )
    if not gated:
        failures.append(f"no enlarged frame has {SHRINK_LIGHT_MIN_PX} light edge px to gate edge_tone on")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: sprite_grow frames couple to its checks, leak nothing and land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} "
        f"px; every inject changes every enlarged frame and leaves the 2x frames byte-identical; nearest repeats ink "
        f"lines where the clean render and straight-average blend them; straight-average puts light edge px below the "
        f"ground where the clean render puts none, moves nothing else, and stays under nearest's largest delta"
    )


# --------------------------------------------------------- sloped_mip pack


SLOPED_MAPS = {"ground": GROUND_MAP, "farms": ROOT / "examples" / "old-allies-final-v2.aoe2scenario"}
# Small chunks so every frame crosses several chunk edges; --check asserts the
# clean frames are byte-identical to the app's DEFAULT_CHUNK_PX.
SLOPED_CHUNK_PX = 64
# One ground footprint per frame: this many level-0 pixels, so -1 and -2 frame the same tiles.
_SLOPED_CROP_L0 = (768, 384)
# frame id -> (map, mip, centre tile, units and sprites on). hill and forest are
# ground_texture's two hillsides; farms is a plateau one level up with farms on
# its edge, buildings a plateau with a player's buildings on it, level_ground
# flat elevation 0 with fields, walls and buildings (the specificity frame), off round 2's footprint ring.
_SLOPED_FRAMES = {
    "hill_a": ("ground", -1, (219, 152), False),
    "hill_b": ("ground", -2, (219, 152), False),
    "forest_a": ("ground", -1, (45, 142), True),
    "forest_b": ("ground", -2, (45, 142), True),
    "farms_a": ("farms", -1, (89, 215), True),
    "farms_b": ("farms", -2, (89, 215), True),
    "buildings_a": ("ground", -1, (22, 214), True),
    "buildings_b": ("ground", -2, (22, 214), True),
    "level_ground": ("farms", -2, (140, 44), True),
}
_SLOPED_SPECIFICITY = "level_ground"
# The localized inject shifts one chunk in each of these frames.
_SLOPED_ROW_SHIFT_FRAMES = ("hill_a", "hill_b", "forest_a", "forest_b")

_SLOPED_SCENE: dict[tuple[str, bool], object] = {}


# Sloped's pinned vertical scale: Stepped's default, so recorded pre-registrations stay valid.
# --sloped-pct moves it (Sloped has its own setting since GH #288, defaulting to 100).
SLOPED_PCT = ig.ELEV_STEP_DEFAULT_PCT


class _PinnedSettings:
    """Pins the settings a full render depends on (both styles' vertical scale,
    graphics quality) through settings' in-process cache, never set_*()."""

    def __enter__(self):
        from descape import settings

        self.saved = (settings._elev_step_pct, settings._sloped_elev_step_pct, settings._graphics_quality)
        settings._elev_step_pct = ig.ELEV_STEP_DEFAULT_PCT
        settings._sloped_elev_step_pct = SLOPED_PCT
        settings._graphics_quality = 3
        return self

    def __exit__(self, *exc):
        from descape import settings

        settings._elev_step_pct, settings._sloped_elev_step_pct, settings._graphics_quality = self.saved


def _sloped_cache(map_key: str, units: bool, chunk_px: int = SLOPED_CHUNK_PX):
    """A fresh SlopedChunkCache over its own scenario load, so an inject's
    patched builds never leak into another run. Scenario loads are memoized."""
    from descape.render_cache import SlopedChunkCache

    key = (map_key, units)
    if key not in _SLOPED_SCENE:
        _SLOPED_SCENE[key] = load_map_and_units(str(SLOPED_MAPS[map_key]))
    scenario = _SLOPED_SCENE[key]
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
    return SlopedChunkCache(
        scenario, elevations, corner_rise, proj, proj.tile_px, chunk_px=chunk_px, with_units=units, sprites=units
    )


# Graphics quality 3's ladder for a 64 px base (both 240x240 maps): a level index is a rank, not log2.
_LADDER_64 = ig.mip_tile_px_candidates(64, 128, native_tier=True)


def _level_px(n: int, base_px: int, level_px: int) -> int:
    """`n` base-level pixels at a level of `level_px` per tile, which must come out whole."""
    assert n * level_px % base_px == 0, f"{n} px at {base_px} is not whole at {level_px}"
    return n * level_px // base_px


def _sloped_box(cache, mip: int, centre, crop_l0=_SLOPED_CROP_L0) -> tuple[int, int, int, int]:
    """The level-`mip` pixel crop of `crop_l0` level-0 pixels centred on a tile's own surface."""
    lvl = cache._levels[mip]
    cx, cy = centre
    sx, sy = ig.tile_screen_origin(cx, cy, int(cache.elevations[cy, cx]), lvl.proj)
    cw, ch = (_level_px(n, cache.tile_px, lvl.tile_px) for n in crop_l0)
    x0, y0 = sx + lvl.proj.half_w - cw // 2, sy + lvl.proj.half_h - ch // 2
    return x0, y0, x0 + cw, y0 + ch


def _shift_chunk(cache, mip: int, box) -> tuple[int, int]:
    """The level-`mip` chunk origin chunk-row-shift moves in this crop: of the
    chunks whose left and right edges both fall inside the crop, the one where
    the shift changes the most pixels inside it (the first in row order on a
    tie). Measured on the clean cache through its own _composite_rect, which
    the shift leaves untouched."""
    x0, y0, x1, y1 = box
    c = cache.chunk_px
    best = None
    for cy in range(y0 // c, (y1 - 1) // c + 1):
        for cx in range(-(-x0 // c), (x1 - 1) // c):
            if not (x0 < cx * c and (cx + 1) * c < x1):
                continue
            rect = cache._chunk_rect(mip, cx, cy)
            clean = cache._composite_rect(mip, *rect)
            probe = _SlopedInject("chunk-row-shift")
            probe.shift_chunks.add((id(cache.scenario), cache._levels[mip].tile_px, rect[0], rect[1]))
            with probe:
                shifted = cache._composite_rect(mip, *rect)
            ix0, iy0 = max(x0, rect[0]) - rect[0], max(y0, rect[1]) - rect[1]
            ix1, iy1 = min(x1, rect[2]) - rect[0], min(y1, rect[3]) - rect[1]
            changed = int(np.count_nonzero(rp.changed_pixels(clean[iy0:iy1, ix0:ix1], shifted[iy0:iy1, ix0:ix1])))
            if best is None or changed > best[0]:
                best = (changed, rect[0], rect[1])
    return best[1], best[2]


class _SlopedInject:
    """Patches for one known ladder defect, applied around the cache builds and
    renders of a whole run. `bound` is set only on the localized inject."""

    def __init__(self, name: str, bound=None) -> None:
        self.name = name
        self.bound = bound
        self.shift_chunks: set[tuple[int, int, int, int]] = set()  # (scenario id, tile_px, x0, y0)

    def __enter__(self):
        import pytest

        from descape.render_cache import SlopedChunkCache

        self.mp = pytest.MonkeyPatch()
        real_rise = SlopedChunkCache._level_rise
        real_composite = render_global("composite_rect_sloped")
        real_resolve = render_global("_resolve_unit_sprite")
        real_terrain = render_global("_paint_terrain_sloped")
        # (scenario id, tile_px) -> level 0's corner_rise, for the coarsest level only.
        coarsest: dict[tuple, np.ndarray] = {}

        def note_coarsest(cache, lvl):
            lvl = real_rise(cache, lvl)
            if lvl.tile_px * 4 == cache.tile_px:
                coarsest[(id(cache.scenario), lvl.tile_px)] = cache.corner_rise
            return lvl

        if self.name == "level0-rise":
            true_rise: dict[tuple, np.ndarray] = {}

            def level_rise(cache, lvl):
                lvl = real_rise(cache, lvl)
                if lvl.tile_px * 4 == cache.tile_px:
                    key = (id(cache.scenario), lvl.tile_px)
                    if key not in true_rise:
                        true_rise[key] = ig.corner_rise_px(cache.elevations, lvl.proj, rule=render_sloped.SLOPE_CORNER_RULE)
                    # The coarsest level's unit layers read level 0's corner_rise as is, never recomputed.
                    wrong = cache.corner_rise
                    lvl.headroom = render_sloped._unit_rise_headroom_px(wrong, cache.elevations, lvl.proj)
                    lvl.corner_rise = wrong
                return lvl

            def composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs):
                # Its terrain keeps the level's own corner_rise, so only the objects move.
                corner_rise = true_rise.get((id(scenario), proj.tile_px), corner_rise)
                return real_composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs)

            self.mp.setattr(SlopedChunkCache, "_level_rise", level_rise)
            set_render_global(self.mp, "composite_rect_sloped", composite)
        elif self.name == "chunk-row-shift":

            def composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs):
                if (id(scenario), proj.tile_px, x0, y0) in self.shift_chunks:
                    # One chunk's terrain reads every corner's height from the row above.
                    corner_rise = np.roll(corner_rise, 1, axis=0)
                return real_composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs)

            set_render_global(self.mp, "composite_rect_sloped", composite)
        elif self.name == "drape-rise":
            drape_rise: list[np.ndarray] = []  # the wrong rise while a coarsest-level composite runs

            def terrain(img, tile, tile_px, proj, corner_rise, map_w, map_h, *args, **kwargs):
                sprites = kwargs.get("sprites")
                if not drape_rise or sprites is None or (tile.x, tile.y) not in sprites.farm_by_tile:
                    return real_terrain(img, tile, tile_px, proj, corner_rise, map_w, map_h, *args, **kwargs)
                # Bare ground where the field belongs, then the field against level 0's rise.
                real_terrain(img, tile, tile_px, proj, corner_rise, map_w, map_h, *args, **{**kwargs, "sprites": None})
                return real_terrain(img, tile, tile_px, proj, drape_rise[0], map_w, map_h, *args, **kwargs)

            def composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs):
                wrong = coarsest.get((id(scenario), proj.tile_px))
                if wrong is None:
                    return real_composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs)
                # Taller by the largest lift, so a field drawn up into this rect from below it is a candidate.
                lift = max(0, int((wrong - corner_rise).max()))
                drape_rise.append(wrong)
                try:
                    out = real_composite(
                        scenario, x0, y0, x1, y1 + lift, corner_rise, proj, *args, **{**kwargs, "unit_pack": None}
                    )
                finally:
                    drape_rise.clear()
                return out[: y1 - y0]

            self.mp.setattr(SlopedChunkCache, "_level_rise", note_coarsest)
            set_render_global(self.mp, "composite_rect_sloped", composite)
            set_render_global(self.mp, "_paint_terrain_sloped", terrain)
        elif self.name == "building-step":
            stepped: dict[int, np.ndarray] = {}  # id(true rise) -> stepped rise; the level keeps the key alive

            def resolve(scenario, proj, elevations, unit_filter, corner_rise, *args, **kwargs):
                unit = args[4]
                if (
                    corner_rise is not None
                    and (id(scenario), proj.tile_px) in coarsest
                    and unit.unit_const in unit_kind.building_consts()
                ):
                    # Buildings on raised ground stand one elev_step high; terrain and fields keep their rise.
                    if id(corner_rise) not in stepped:
                        lift = proj.elev_step * _SLOPED_BUILDING_STEPS
                        stepped[id(corner_rise)] = np.where(corner_rise > 0, corner_rise + lift, corner_rise)
                    corner_rise = stepped[id(corner_rise)]
                return real_resolve(scenario, proj, elevations, unit_filter, corner_rise, *args, **kwargs)

            self.mp.setattr(SlopedChunkCache, "_level_rise", note_coarsest)
            set_render_global(self.mp, "_resolve_unit_sprite", resolve)
        return self

    def __exit__(self, *exc):
        self.mp.undo()


SLOPED_INJECTS = {"level0-rise": None, "chunk-row-shift": "one-chunk", "drape-rise": None, "building-step": "one-step"}
SLOPED_COARSE_INJECT = "level0-rise"
# building-step's lift in elev_steps; its bound in --check stays one elev_step.
_SLOPED_BUILDING_STEPS = 1
# The frames each inject must change, and no others. level0-rise moves every coarsest-level
# object, drape-rise the coarsest level's farm drapes, building-step its buildings on raised ground.
_SLOPED_REACH = {
    "level0-rise": ("forest_b", "farms_b", "buildings_b"),
    "chunk-row-shift": _SLOPED_ROW_SHIFT_FRAMES,
    "drape-rise": ("farms_b",),
    "building-step": ("farms_b", "buildings_b"),
}


def _sloped_frame_images(inject: str | None, chunk_px: int = SLOPED_CHUNK_PX) -> dict[str, np.ndarray]:
    """Every sloped_mip frame at 1:1, each stitched from a fresh cache's chunks
    through SlopedChunkCache.render_rect(mip=...), never a direct render."""
    images: dict[str, np.ndarray] = {}
    with _PinnedSettings():
        caches = {}
        for _map, _mip, _centre, units in _SLOPED_FRAMES.values():
            if (_map, units) not in caches:
                caches[(_map, units)] = _sloped_cache(_map, units, chunk_px)
        patch = _SlopedInject(inject, SLOPED_INJECTS[inject]) if inject else None
        if inject == "chunk-row-shift":
            # Measured on the clean caches; level0-rise must find its levels unbuilt instead.
            for frame_id in _SLOPED_ROW_SHIFT_FRAMES:
                map_key, mip, centre, units = _SLOPED_FRAMES[frame_id]
                cache = caches[(map_key, units)]
                x0, y0 = _shift_chunk(cache, mip, _sloped_box(cache, mip, centre))
                patch.shift_chunks.add((id(cache.scenario), cache._levels[mip].tile_px, x0, y0))
        if patch is not None:
            patch.__enter__()
        try:
            for frame_id, (map_key, mip, centre, units) in _SLOPED_FRAMES.items():
                cache = caches[(map_key, units)]
                images[frame_id] = cache.render_rect(*_sloped_box(cache, mip, centre), mip=mip)
        finally:
            if patch is not None:
                patch.__exit__(None, None, None)
    return images


def _sloped_mip_spec() -> rp.PackSpec:
    """TASK-031.60's Sloped mip ladder: the coarser levels' stitched chunks on
    hillsides, under trees, buildings and farm fields on slopes, and on level
    ground. The `_a` frames are one level coarser than full detail, the `_b`
    frames two; the reviewer is told only that both are zoomed out."""
    captions = {
        "hill_a": "Grassland on a hillside, zoomed out.",
        "hill_b": "The same hillside, zoomed further out.",
        "forest_a": "Forest and grassland on a hillside, with trees standing on it, zoomed out.",
        "forest_b": "The same forest hillside, zoomed further out.",
        "farms_a": "Farm fields and buildings at the edge of a raised plateau, zoomed out.",
        "farms_b": "The same farm fields, zoomed further out.",
        "buildings_a": "A group of buildings on and around a raised plateau, zoomed out.",
        "buildings_b": "The same buildings, zoomed further out.",
        "level_ground": "Buildings, farm fields and other objects on perfectly level ground, zoomed far out.",
    }
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=captions[fid]) for fid in _SLOPED_FRAMES)
    checks = (
        rp.Check(
            id="ground_continuity",
            question=(
                "These four frames show bare and forested hillsides. The ground is a grid of diamond-shaped "
                "map cells at different heights, drawn as one continuous sloping surface. First, in your own "
                "words, describe how the ground runs across each frame: its slopes, its texture, and any place "
                "where it looks interrupted.\n\n"
                "Then the closed question, which is about the GROUND only. Is there an exactly vertical straight "
                "edge in the ground where the ground on one side does not continue on the other: the ground on "
                "one side is clearly lighter or darker than on the other along the edge's whole length, a "
                "lighter or darker band or patch stops dead against it instead of carrying on, the ground is "
                "offset up or down across it, or a strip of black shows through? Any such edge counts, however "
                "short: one no longer than a single map cell counts as much as one crossing the whole frame. "
                "NOT such an edge: (1) any exactly horizontal edge: at this zoom the outline of a lighter or "
                "darker band running along the slope is drawn in short horizontal steps, and those steps are "
                "expected; (2) a vertical speck or streak in the ground's own grain, where the ground just "
                "beside it is equally bright on both sides; (3) the border between grassland and forest floor, "
                "which follows the diagonal cell grid and wanders; (4) trees and anything else standing on the "
                "ground, however they are placed; (5) the frame's own edges.\n\n"
                "Answer BREAK if at least one such vertical edge is visible, CONTINUOUS if the ground carries "
                "on across every frame."
            ),
            frames=("hill_a", "hill_b", "forest_a", "forest_b"),
            answers=("BREAK", "CONTINUOUS", "CANNOT-TELL"),
        ),
        rp.Check(
            id="objects_on_ground",
            question=(
                "These frames show buildings and other objects standing on sloping ground. Each scene appears "
                "twice, as a frame ending _a and its twin ending _b: the same patch of ground at the same size, "
                "the _b frame zoomed further out and so blockier. First, in your own words, describe how each "
                "kind of object meets the ground under it in each frame: where its base is, and what ground, "
                "fields or plateau edge show around that base.\n\n"
                "Then the closed question. Compare each _b frame with its _a twin, object by object. Does every "
                "object stand on the same patch of ground in both frames, in the same place against the fields, "
                "the plateau's edge and the other ground features around it? Or does any object in either frame "
                "look detached: floating clear above its ground with ground or a gap showing under its base, or "
                "standing on a different patch of ground than its twin does, so it reads as pasted onto the wrong "
                "place, even where the ground it now stands on would look plausible on its own? NOT detached: (1) "
                "a tall object reaching up over the ground and objects behind it, which every tall object does; "
                "(2) dark shadows beside objects; (3) the _b frame being blockier or less detailed than its twin; "
                "(4) objects too small to tell where their base is.\n\n"
                "Answer DETACHED if at least one object looks detached or stands on a different patch than its "
                "twin, SEATED if every judgeable object sits on the same ground in both frames."
            ),
            frames=("farms_a", "farms_b", "buildings_a", "buildings_b"),
            answers=("DETACHED", "SEATED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="fields_on_slope",
            question=(
                "Look at the farm fields: flat, ploughed or planted rectangular-looking patches laid on the "
                "ground, some of them on the slope at the plateau's edge. First, in your own words, describe "
                "each field: its outline, how it bends with the ground, and what its edges meet.\n\n"
                "Then the closed question. Does every field lie on its own patch of ground, following the "
                "ground's slope under it, with its edges meeting the surrounding ground? Or does any field sit "
                "off its ground: raised above it or sunk into it, shifted across neighbouring cells, or bent "
                "in a way the ground around it is not? NOT off the ground: buildings or other objects standing "
                "on or in front of a field and hiding part of it.\n\n"
                "Answer ON-GROUND if every field lies on its ground, OFF-GROUND if any field does not."
            ),
            frames=("farms_a", "farms_b"),
            answers=("ON-GROUND", "OFF-GROUND", "CANNOT-TELL"),
        ),
        rp.Check(
            id="level_ground",
            question=(
                "This frame shows perfectly level ground with buildings, farm fields and other objects on it. "
                "Is anything wrong with how it is drawn: any object or field detached from the ground under "
                "it, or any straight horizontal or vertical line where the ground on one side is offset, cut "
                "off or does not continue on the other? The border between two kinds of ground, which follows "
                "the diagonal cell grid, does not count, and neither do the thin coloured lines drawn on purpose "
                "along the edges of farm fields.\n\n"
                "Answer FLAWS-PRESENT if you see any of these, NO-FLAWS if the frame shows none."
            ),
            frames=(_SLOPED_SPECIFICITY,),
            answers=("FLAWS-PRESENT", "NO-FLAWS", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="sloped_mip",
        title="Zoomed-out terrain review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for an isometric strategy game, zoomed out, so a map "
            "cell is only a few pixels across before enlargement. Each frame is a crop, enlarged by a "
            "whole-number factor with no smoothing, so a one-pixel feature in the original appears that many "
            "pixels wide here. Judge only what you can actually see."
        ),
        injects=tuple(SLOPED_INJECTS),
    )


def _sloped_prerequisites() -> str | None:
    """Why the sloped_mip pack cannot render here, or None."""
    for path in SLOPED_MAPS.values():
        if not path.is_file():
            return f"needs {path.relative_to(ROOT)} (the gitignored examples/ corpus)"
    if asset_source.get_install_path() is None:
        return "needs a configured AoE2:DE install for the terrain textures and sprites"
    return None


def _sloped_masks(frame_id: str, frames=_SLOPED_FRAMES, crop_l0=_SLOPED_CROP_L0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(object ink, farm field, ink band) for one clean frame at 1:1: every
    pixel a sprite draws with nonzero alpha, every pixel whose topmost
    terrain tile is a farm drape's, and the ink plus the elev_step above it
    (ink just below the frame included, which a lift carries into it).
    `frames` and `crop_l0` are the pack's (sloped_mip's by default)."""
    map_key, mip, centre, units = frames[frame_id]
    with _PinnedSettings():
        cache = _sloped_cache(map_key, units)
        x0, y0, x1, y1 = box = _sloped_box(cache, mip, centre, crop_l0)
        lvl = cache._level(mip)
        step = lvl.proj.elev_step
        ink = np.zeros((y1 - y0 + step, x1 - x0), dtype=bool)
        field = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        if not lvl.sprites:
            return ink[:-step], field, ink[:-step]
        for draws in lvl.sprites.by_anchor.values():
            for (rgba, hotspot_x, hotspot_y, *_key), ax, ay, _rise, _order in draws:
                alpha = rgba[..., 3] > 0
                top, left = ay - hotspot_y - y0, ax - hotspot_x - x0
                sy0, sx0 = max(0, -top), max(0, -left)
                sy1, sx1 = min(alpha.shape[0], ink.shape[0] - top), min(alpha.shape[1], ink.shape[1] - left)
                if sy1 > sy0 and sx1 > sx0:
                    ink[top + sy0 : top + sy1, left + sx0 : left + sx1] |= alpha[sy0:sy1, sx0:sx1]
        if lvl.sprites.farm_by_tile:
            map_w = cache.scenario.map_manager.map_width
            ids = render_sloped.composite_ids_rect_sloped(
                cache.scenario, *box, cache._level_corner_rise(lvl), lvl.proj, lvl.tile_px
            )
            field = np.isin(ids, [ty * map_w + tx for tx, ty in lvl.sprites.farm_by_tile])
    band = ink[:-step] | ink[step:]
    return ink[:-step], field, band


def _drape_failures(mask: np.ndarray, masks: tuple, where: str) -> tuple[str, list[str]]:
    """(note, failures) for a drape inject: fields leave their ground, no object
    pixel moves with them. The bite counts every changed pixel off object ink,
    not only those on the clean field: this map's ground under its farms is the
    farm texture itself, so a field's vacated footprint differs only by its
    outline, and the larger the lift the more of the change lands off it."""
    ink, field, _band = masks
    field = field & ~ink
    moved, on_ink = int(np.count_nonzero(mask & ~ink)), int(np.count_nonzero(mask & ink))
    on_field = int(np.count_nonzero(mask & field))
    note = (
        f", off-ink {moved}px vs fields {int(field.sum())}px (on them {on_field}), "
        f"object ink {on_ink}/{int(ink.sum())}px"
    )
    failures = []
    if moved < 0.25 * np.count_nonzero(field):
        failures.append(f"{where}: changed {moved} px off object ink, under a quarter of {int(field.sum())} field px")
    if on_ink > 0.01 * np.count_nonzero(ink):
        failures.append(f"{where}: changed {on_ink} object px, over 1% of {int(ink.sum())}")
    return note, failures


def _check_sloped_mip() -> None:
    """--check for sloped_mip: spec coupling, frame band, the clean frames
    byte-identical at the app's chunk size, each inject's reach (printed) and
    exactly its own frames, none reaching the specificity frame,
    chunk-row-shift one chunk-bounded piece per hillside frame, drape-rise
    moving fields but no object pixel, and building-step inside one
    elev_step of object ink. Both localized injects stay under level0-rise's
    largest delta on every frame they share."""
    from descape.render_cache import DEFAULT_CHUNK_PX

    reason = _sloped_prerequisites()
    if reason:
        raise SystemExit(f"sloped_mip: {reason}")
    failures: list[str] = []
    spec = _sloped_mip_spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")

    clean = _sloped_frame_images(None)
    for frame in spec.frames:
        try:
            scaled, _factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))
    app_chunks = _sloped_frame_images(None, DEFAULT_CHUNK_PX)
    for frame_id, img in clean.items():
        if not np.array_equal(img, app_chunks[frame_id]):
            failures.append(f"frame {frame_id}: differs from the same crop stitched at chunk_px {DEFAULT_CHUNK_PX}")
    # Real art, not marks: every object frame's level holds sprites, the farm frames farm drapes too.
    with _PinnedSettings():
        for frame_id, (map_key, mip, _centre, units) in _SLOPED_FRAMES.items():
            if not units:
                continue
            lvl = _sloped_cache(map_key, units)._level(mip)
            if not lvl.sprites or not lvl.sprites.by_anchor:
                failures.append(f"frame {frame_id}: level {mip} built no sprites")
            elif frame_id.startswith("farms") and not lvl.sprites.farm_by_tile:
                failures.append(f"frame {frame_id}: level {mip} built no farm drape")

    one_chunk = rp.LocalizedBound(max_changed_fraction=0.5, max_component_px=SLOPED_CHUNK_PX**2)
    masks = {fid: _sloped_masks(fid) for fid in sorted({*_SLOPED_REACH["drape-rise"], *_SLOPED_REACH["building-step"]})}
    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name, bound in SLOPED_INJECTS.items():
        injected = _sloped_frame_images(name)
        touched, shown = {}, []
        for frame_id in _SLOPED_FRAMES:
            mask = rp.changed_pixels(clean[frame_id], injected[frame_id])
            changed = int(np.count_nonzero(mask))
            where, note = f"inject {name} on {frame_id}", ""
            if bound == "one-chunk" and frame_id in _SLOPED_ROW_SHIFT_FRAMES:
                failures += one_chunk.failures(mask, where)
            if name == "drape-rise" and frame_id in _SLOPED_REACH[name]:
                note, bites = _drape_failures(mask, masks[frame_id], where)
                failures += bites
            elif name == "building-step" and frame_id in _SLOPED_REACH[name]:
                # A building one elev_step high changes only its own ink and the step above it.
                band = masks[frame_id][2]
                outside = int(np.count_nonzero(mask & ~band))
                note = f", outside one elev_step of ink {outside}px"
                if outside:
                    failures.append(f"{where}: {outside} px changed outside one elev_step of object ink")
            if changed:
                touched[frame_id] = (changed, rp.largest_component_px(mask))
                delta = np.abs(clean[frame_id].astype(np.int16) - injected[frame_id]).sum(axis=-1).max()
                shown.append(
                    f"{frame_id} {changed}px bbox {rp.delta_bbox(mask)} largest {touched[frame_id][1]}px "
                    f"max delta {delta}{note}"
                )
        if _SLOPED_SPECIFICITY in touched:
            failures.append(f"inject {name}: reached the specificity frame {_SLOPED_SPECIFICITY}")
        want = set(_SLOPED_REACH[name])
        if missed := sorted(want - set(touched)):
            failures.append(f"inject {name}: changed nothing in {', '.join(missed)}")
        if stray := sorted(set(touched) - want):
            failures.append(f"inject {name}: reached {', '.join(stray)}, outside its frames")
        reach[name] = touched
        print(f"reach: {name} -> {'; '.join(shown) or 'nothing'}")

    coarse = reach[SLOPED_COARSE_INJECT]
    for name, bound in SLOPED_INJECTS.items():
        if bound is None:
            continue
        for frame_id, (_px, comp) in sorted(reach[name].items()):
            if frame_id in coarse and comp >= coarse[frame_id][1]:
                failures.append(
                    f"inject {name} on {frame_id}: largest delta {comp} px is not under the coarse "
                    f"inject's {coarse[frame_id][1]} px there, so the two no longer differ in size"
                )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: sloped_mip frames couple to its checks, land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px and match "
        f"chunk_px {DEFAULT_CHUNK_PX}; all {len(SLOPED_INJECTS)} injects bite exactly their own frames, "
        f"the two localized ones inside their bounds and under {SLOPED_COARSE_INJECT}, drape-rise moves "
        f"fields and no object, and none reaches {_SLOPED_SPECIFICITY}"
    )


# --------------------------------------------------------- sloped_fine pack


# TASK-146's finer level (128 px a tile, twice the base): level 2 since the native tier's 96 sits
# between (TASK-599). One footprint of this many level-0 pixels per scene, so a fine frame is
# 1500x750 (inside MAX_LONG_EDGE, never downscaled) and its level-0 twin 750x375.
_FINE_MIP = next(mip for mip, tile_px in _LADDER_64.items() if tile_px == 128)
_FINE_CROP_L0 = (750, 375)
# scene -> (map, centre tile, units and sprites on): sloped_mip's scenes, the level ground moved
# off the footprint ring its round 2 flagged (elevation 0 for 12 tiles each way: fields, walls, buildings).
_FINE_SCENES = {
    "hill": ("ground", (219, 152), False),
    "forest": ("ground", (45, 142), True),
    "farms": ("farms", (89, 215), True),
    "buildings": ("ground", (22, 214), True),
    "level_ground": ("farms", (140, 44), True),
}
# frame id -> (map, mip, centre tile, units): each scene at level 0 (`_a`) and at +1 (`_b`).
_FINE_FRAMES = {
    f"{scene}_{tag}": (map_key, mip, centre, units)
    for scene, (map_key, centre, units) in _FINE_SCENES.items()
    for tag, mip in (("a", 0), ("b", _FINE_MIP))
}
_FINE_SPECIFICITY = ("level_ground_a", "level_ground_b")
# block-shift lifts one _FINE_BLOCK_PX square of +1 chunks in each of these frames.
_FINE_BLOCK_FRAMES = ("hill_b", "forest_b")
_FINE_BLOCK_PX = 512
# Every inject's lift, in +1 elev_steps: 160 px on screen at 1x, past the 126-168 px round 1 resolved.
_FINE_LIFT_STEPS = 10


class _FineInject:
    """Patches for one known +1 defect, applied around the cache builds and
    renders of a whole run. Each reaches only level +1 of a cache."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.block_chunks: set[tuple[int, int, int, int]] = set()  # (scenario id, tile_px, x0, y0)

    def __enter__(self):
        import pytest

        from descape.render_cache import SlopedChunkCache

        self.mp = pytest.MonkeyPatch()
        real_rise = SlopedChunkCache._level_rise
        real_composite = render_global("composite_rect_sloped")
        real_terrain = render_global("_paint_terrain_sloped")
        # (scenario id, +1 tile_px) -> (+1's true corner_rise, the same lifted wherever the ground is raised).
        fine: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

        def lifted(cache, lvl) -> tuple[np.ndarray, np.ndarray]:
            key = (id(cache.scenario), lvl.tile_px)
            if key not in fine:
                true = ig.corner_rise_px(cache.elevations, lvl.proj, rule=render_sloped.SLOPE_CORNER_RULE)
                fine[key] = true, np.where(true > 0, true + lvl.proj.elev_step * _FINE_LIFT_STEPS, true)
            return fine[key]

        if self.name == "fine-rise":

            def level_rise(cache, lvl):
                lvl = real_rise(cache, lvl)
                if lvl.tile_px == 2 * cache.tile_px:
                    # +1's unit layers read a rise lifted on raised ground; its terrain keeps the true one.
                    wrong = lifted(cache, lvl)[1]
                    lvl.headroom = render_sloped._unit_rise_headroom_px(wrong, cache.elevations, lvl.proj)
                    lvl.corner_rise = wrong
                return lvl

            def composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs):
                if (key := (id(scenario), proj.tile_px)) in fine:
                    corner_rise = fine[key][0]
                return real_composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs)

            self.mp.setattr(SlopedChunkCache, "_level_rise", level_rise)
            set_render_global(self.mp, "composite_rect_sloped", composite)
        elif self.name == "block-shift":

            def composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs):
                if (id(scenario), proj.tile_px, x0, y0) in self.block_chunks:
                    # A block of +1 ground drawn ten elev_steps above where it lies.
                    corner_rise = corner_rise + proj.elev_step * _FINE_LIFT_STEPS
                return real_composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs)

            set_render_global(self.mp, "composite_rect_sloped", composite)
        elif self.name == "fine-drape":
            drape_rise: list[np.ndarray] = []  # the lifted rise while a +1 composite runs

            def note_fine(cache, lvl):
                lvl = real_rise(cache, lvl)
                if lvl.tile_px == 2 * cache.tile_px:
                    lifted(cache, lvl)
                return lvl

            def terrain(img, tile, tile_px, proj, corner_rise, map_w, map_h, *args, **kwargs):
                sprites = kwargs.get("sprites")
                if not drape_rise or sprites is None or (tile.x, tile.y) not in sprites.farm_by_tile:
                    return real_terrain(img, tile, tile_px, proj, corner_rise, map_w, map_h, *args, **kwargs)
                # Bare ground where the field belongs, then the field against the lifted rise.
                real_terrain(img, tile, tile_px, proj, corner_rise, map_w, map_h, *args, **{**kwargs, "sprites": None})
                return real_terrain(img, tile, tile_px, proj, drape_rise[0], map_w, map_h, *args, **kwargs)

            def composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs):
                entry = fine.get((id(scenario), proj.tile_px))
                if entry is None:
                    return real_composite(scenario, x0, y0, x1, y1, corner_rise, proj, *args, **kwargs)
                wrong = entry[1]
                # Taller by the lift, so a field drawn up into this rect from below it is a candidate.
                lift = max(0, int((wrong - corner_rise).max()))
                drape_rise.append(wrong)
                try:
                    out = real_composite(
                        scenario, x0, y0, x1, y1 + lift, corner_rise, proj, *args, **{**kwargs, "unit_pack": None}
                    )
                finally:
                    drape_rise.clear()
                return out[: y1 - y0]

            self.mp.setattr(SlopedChunkCache, "_level_rise", note_fine)
            set_render_global(self.mp, "composite_rect_sloped", composite)
            set_render_global(self.mp, "_paint_terrain_sloped", terrain)
        return self

    def __exit__(self, *exc):
        self.mp.undo()


FINE_INJECTS = {"fine-rise": None, "block-shift": "one-block", "fine-drape": None}
FINE_COARSE_INJECT = "fine-rise"
# The frames each inject must change, and no others: fine-rise lifts every +1 object on raised
# ground, block-shift one block of ground per hillside frame, fine-drape the +1 farm fields.
_FINE_REACH = {
    "fine-rise": ("forest_b", "farms_b", "buildings_b"),
    "block-shift": _FINE_BLOCK_FRAMES,
    "fine-drape": ("farms_b",),
}


def _fine_block(cache, box) -> set[tuple[int, int, int, int]]:
    """The +1 chunks block-shift lifts in this crop: every chunk whose rect lies
    inside the _FINE_BLOCK_PX square centred on it, keyed as the inject reads them."""
    x0, y0, x1, y1 = box
    mx, my = (x0 + x1) // 2, (y0 + y1) // 2
    c, half = cache.chunk_px, _FINE_BLOCK_PX // 2
    tile_px = cache._levels[_FINE_MIP].tile_px
    return {
        (id(cache.scenario), tile_px, cx * c, cy * c)
        for cy in range(-(-(my - half) // c), (my + half) // c)
        for cx in range(-(-(mx - half) // c), (mx + half) // c)
    }


def _fine_frame_images(inject: str | None, chunk_px: int = SLOPED_CHUNK_PX) -> dict[str, np.ndarray]:
    """Every sloped_fine frame at 1:1, each stitched from a fresh cache's chunks
    through SlopedChunkCache.render_rect(mip=...), never a direct render."""
    images: dict[str, np.ndarray] = {}
    with _PinnedSettings():
        caches = {}
        for map_key, _mip, _centre, units in _FINE_FRAMES.values():
            if (map_key, units) not in caches:
                caches[(map_key, units)] = _sloped_cache(map_key, units, chunk_px)
        patch = _FineInject(inject) if inject else None
        if inject == "block-shift":
            for frame_id in _FINE_BLOCK_FRAMES:
                map_key, mip, centre, units = _FINE_FRAMES[frame_id]
                cache = caches[(map_key, units)]
                patch.block_chunks |= _fine_block(cache, _sloped_box(cache, mip, centre, _FINE_CROP_L0))
        if patch is not None:
            patch.__enter__()
        try:
            for frame_id, (map_key, mip, centre, units) in _FINE_FRAMES.items():
                cache = caches[(map_key, units)]
                images[frame_id] = cache.render_rect(*_sloped_box(cache, mip, centre, _FINE_CROP_L0), mip=mip)
        finally:
            if patch is not None:
                patch.__exit__(None, None, None)
    return images


def _sloped_fine_spec() -> rp.PackSpec:
    """TASK-146's finer Sloped level: each scene at level +1 (`_b`) beside its
    level-0 twin (`_a`) of the same tiles, at the same on-screen size. The
    reviewer is told both are zoomed in and that each scene appears twice."""
    places = {
        "hill": "Grassland on a hillside",
        "forest": "Forest and grassland on a hillside, with trees standing on it",
        "farms": "Farm fields and buildings at the edge of a raised plateau",
        "buildings": "A group of buildings on and around a raised plateau",
        "level_ground": "Buildings, farm fields and other objects on perfectly level ground",
    }
    captions = {}
    for scene, place in places.items():
        captions[f"{scene}_a"] = f"{place}, zoomed in."
        captions[f"{scene}_b"] = "The same ground again, at the same size."
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=captions[fid]) for fid in _FINE_FRAMES)
    checks = (
        rp.Check(
            id="ground_continuity",
            question=(
                "These four frames show bare and forested hillsides. The ground is a grid of diamond-shaped "
                "map cells at different heights, drawn as one continuous sloping surface. First, in your own "
                "words, describe how the ground runs across each frame: its slopes, its texture, and any place "
                "where it looks interrupted.\n\n"
                "Then the closed question, which is about the GROUND only. Is there a straight edge in the "
                "ground, exactly vertical or exactly horizontal, where the ground on one side does not continue "
                "on the other: its texture, shading or slope jumps, is offset up or down, or is cut off, or a "
                "strip of black shows through? Any such edge counts, however short: one no longer than a single "
                "map cell counts as much as one crossing the whole frame. NOT such an edge: (1) the border "
                "between grassland and forest floor, which follows the diagonal cell grid and wanders; (2) a "
                "change of shading where the slope bends, which runs along the diagonal grid and never forms an "
                "exactly vertical or horizontal edge; (3) a lighter or darker patch inside the ground's own "
                "texture, with the same height and slope on both sides of it; (4) trees and anything else "
                "standing on the ground, however they are placed; (5) the frame's own edges.\n\n"
                "Answer BREAK if at least one such straight edge is visible, CONTINUOUS if the ground carries "
                "on across every frame."
            ),
            frames=("hill_a", "hill_b", "forest_a", "forest_b"),
            answers=("BREAK", "CONTINUOUS", "CANNOT-TELL"),
        ),
        rp.Check(
            id="objects_on_ground",
            question=(
                "These frames show buildings, trees and other objects standing on sloping ground; each scene "
                "appears twice, as a frame ending _a and its twin ending _b. First, in your own words, describe "
                "how each kind of object meets the ground under it: where its base is, and what ground shows "
                "around that base.\n\n"
                "Then the closed question. Does every object sit on its own footprint, the patch of ground "
                "directly under its base? Or does any object look detached from it: floating clear above it "
                "with ground or a gap showing under its base, sunk into it, or standing away from the patch "
                "it plainly belongs to, so it reads as pasted onto the wrong place? NOT detached: (1) a tall "
                "object reaching up over the ground and objects behind it, which every tall object does; "
                "(2) dark shadows beside objects; (3) objects too small to tell where their base is.\n\n"
                "Answer DETACHED if at least one object looks detached, SEATED if every judgeable object sits on "
                "its own footprint."
            ),
            frames=("forest_a", "forest_b", "farms_a", "farms_b", "buildings_a", "buildings_b"),
            answers=("DETACHED", "SEATED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="fields_on_slope",
            question=(
                "Look at the farm fields: flat, ploughed or planted patches laid on the ground, some of them "
                "on the slope at the plateau's edge. First, in your own words, describe each field: its "
                "outline, how it bends with the ground, and what its edges meet.\n\n"
                "Then the closed question. Does every field follow the slope of the ground under it, lying on "
                "its own patch of ground with its edges meeting the surrounding ground? Or does any field sit "
                "off its ground: raised above it or sunk into it, shifted across neighbouring cells, or bent "
                "in a way the ground around it is not? NOT off the ground: buildings or other objects standing "
                "on or in front of a field and hiding part of it.\n\n"
                "Answer ON-GROUND if every field follows its ground, OFF-GROUND if any field does not."
            ),
            frames=("farms_a", "farms_b"),
            answers=("ON-GROUND", "OFF-GROUND", "CANNOT-TELL"),
        ),
        rp.Check(
            id="level_ground",
            question=(
                "These two frames show the same perfectly level ground with buildings, farm fields and other "
                "objects on it. Is anything wrong with how either is drawn: any object or field detached from "
                "the ground under it, or any straight horizontal or vertical line where the ground on one side "
                "is offset, cut off or does not continue on the other? NOT such a flaw: (1) the border between "
                "two kinds of ground, which follows the diagonal cell grid; (2) the thin coloured lines drawn on "
                "purpose along the edges of farm fields; (3) the straight sides of walls, towers, buildings and "
                "other objects standing on the ground, which are part of the object, not the ground.\n\n"
                "Answer FLAWS-PRESENT if you see any of these, NO-FLAWS if neither frame shows any."
            ),
            frames=_FINE_SPECIFICITY,
            answers=("FLAWS-PRESENT", "NO-FLAWS", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="sloped_fine",
        title="Zoomed-in terrain review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for an isometric strategy game, zoomed in, so a map "
            "cell is over a hundred pixels across. Each scene appears twice, as a frame ending _a and one ending "
            "_b: the same patch of ground shown at the same size, one of them possibly sharper or blockier than "
            "the other, which alone is not a flaw. Each frame is a crop, enlarged by a whole-number factor with "
            "no smoothing where it is enlarged at all. Judge only what you can actually see."
        ),
        injects=tuple(FINE_INJECTS),
    )


def _check_sloped_fine() -> None:
    """--check for sloped_fine: spec coupling, frame band, the clean frames
    byte-identical at the app's chunk size, real sprites and farm drapes at
    +1, each inject's reach (printed) and exactly its own frames, none
    reaching the specificity frames or any level-0 twin, block-shift inside
    one block per hillside frame, fine-drape moving fields but no object
    pixel, and the coarse inject larger than block-shift wherever both reach."""
    from descape.render_cache import DEFAULT_CHUNK_PX

    reason = _sloped_prerequisites()
    if reason:
        raise SystemExit(f"sloped_fine: {reason}")
    failures: list[str] = []
    spec = _sloped_fine_spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")

    clean = _fine_frame_images(None)
    for frame in spec.frames:
        try:
            scaled, _factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))
    for scene in _FINE_SCENES:
        a, b = clean[f"{scene}_a"], clean[f"{scene}_b"]
        if (b.shape[0], b.shape[1]) != (2 * a.shape[0], 2 * a.shape[1]):
            failures.append(f"scene {scene}: +1 frame {b.shape[:2]} is not twice its level-0 twin {a.shape[:2]}")
    app_chunks = _fine_frame_images(None, DEFAULT_CHUNK_PX)
    for frame_id, img in clean.items():
        if not np.array_equal(img, app_chunks[frame_id]):
            failures.append(f"frame {frame_id}: differs from the same crop stitched at chunk_px {DEFAULT_CHUNK_PX}")
    with _PinnedSettings():
        for frame_id, (map_key, mip, _centre, units) in _FINE_FRAMES.items():
            if not units:
                continue
            lvl = _sloped_cache(map_key, units)._level(mip)
            if not lvl.sprites or not lvl.sprites.by_anchor:
                failures.append(f"frame {frame_id}: level {mip} built no sprites")
            elif frame_id.startswith("farms") and not lvl.sprites.farm_by_tile:
                failures.append(f"frame {frame_id}: level {mip} built no farm drape")

    one_block = rp.LocalizedBound(max_changed_fraction=0.5, max_component_px=_FINE_BLOCK_PX**2)
    masks = {fid: _sloped_masks(fid, _FINE_FRAMES, _FINE_CROP_L0) for fid in _FINE_REACH["fine-drape"]}
    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name, bound in FINE_INJECTS.items():
        injected = _fine_frame_images(name)
        touched, shown = {}, []
        for frame_id in _FINE_FRAMES:
            mask = rp.changed_pixels(clean[frame_id], injected[frame_id])
            changed = int(np.count_nonzero(mask))
            where, note = f"inject {name} on {frame_id}", ""
            if bound == "one-block" and frame_id in _FINE_BLOCK_FRAMES:
                failures += one_block.failures(mask, where)
            if name == "fine-drape" and frame_id in _FINE_REACH[name]:
                note, bites = _drape_failures(mask, masks[frame_id], where)
                failures += bites
            if changed:
                touched[frame_id] = (changed, rp.largest_component_px(mask))
                delta = np.abs(clean[frame_id].astype(np.int16) - injected[frame_id]).sum(axis=-1).max()
                shown.append(
                    f"{frame_id} {changed}px bbox {rp.delta_bbox(mask)} largest {touched[frame_id][1]}px "
                    f"max delta {delta}{note}"
                )
        if hit := sorted(set(touched) & set(_FINE_SPECIFICITY)):
            failures.append(f"inject {name}: reached the specificity frames {', '.join(hit)}")
        want = set(_FINE_REACH[name])
        if missed := sorted(want - set(touched)):
            failures.append(f"inject {name}: changed nothing in {', '.join(missed)}")
        if stray := sorted(set(touched) - want):
            failures.append(f"inject {name}: reached {', '.join(stray)}, outside its frames")
        reach[name] = touched
        print(f"reach: {name} -> {'; '.join(shown) or 'nothing'}")

    coarse = reach[FINE_COARSE_INJECT]
    for frame_id, (_px, comp) in sorted(reach["block-shift"].items()):
        if frame_id in coarse and comp >= coarse[frame_id][1]:
            failures.append(
                f"inject block-shift on {frame_id}: largest delta {comp} px is not under the coarse "
                f"inject's {coarse[frame_id][1]} px there, so the two no longer differ in size"
            )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    with _PinnedSettings():
        lift = _FINE_LIFT_STEPS * _sloped_cache("farms", True)._levels[_FINE_MIP].proj.elev_step
    print(
        f"OK: sloped_fine frames couple to its checks, land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px and match "
        f"chunk_px {DEFAULT_CHUNK_PX}; all {len(FINE_INJECTS)} injects bite exactly their own +1 frames "
        f"(a {lift} px lift, at 1x on screen), block-shift inside one {_FINE_BLOCK_PX} px block and under "
        f"{FINE_COARSE_INJECT}, fine-drape moves fields and no object, and none reaches a level-0 twin or "
        f"{' / '.join(_FINE_SPECIFICITY)}"
    )


# --------------------------------------------------------- native_tier pack


# TASK-599's 96 px tier, where x1 art is drawn 1:1, between 64 and 128 at Graphics Quality Default.
NATIVE_MAPS = {"village": ROOT / "examples" / "0_June_Event_Scenario.aoe2scenario", "plateau": GROUND_MAP}
# One footprint of this many level-0 (64 px) pixels per frame: 1440x864 at 64 (x3) and 96 (x2), 960x576 at 128.
_NATIVE_CROP_L0 = (480, 288)
# scene -> (map, style, centre tile, units and sprites on, terrain repaint). village: houses, a town
# centre, villagers and scouts on level ground; plateau: sloped_mip's buildings on a raised plateau;
# field and field_slope: ground_texture's level grass and grass hillside repainted to FIELD, whose
# furrows show a break that grass hides.
_NATIVE_SCENES = {
    "village": ("village", "stepped", (101, 21), True, None),
    "plateau": ("plateau", "sloped", (22, 214), True, None),
    "field": ("plateau", "stepped", (131, 101), False, FIELD),
    "field_slope": ("plateau", "sloped", (219, 152), False, FIELD),
}
# frame id -> (scene, level tile_px). field_a is the specificity frame: column-shift alters only the
# texture served at the 96 level's size, and no inject touches a 64 or 128 level.
_NATIVE_FRAMES = {
    "village_a": ("village", 64), "village_b": ("village", 96), "village_c": ("village", 128),
    "plateau_a": ("plateau", 64), "plateau_b": ("plateau", 96), "plateau_c": ("plateau", 128),
    "field_b": ("field", 96), "field_slope_b": ("field_slope", 96),
    "field_a": ("field", 64),
}
_NATIVE_SPECIFICITY = "field_a"
_NATIVE_96 = tuple(fid for fid, (_scene, px) in _NATIVE_FRAMES.items() if px == ig.NATIVE_TILE_PIXELS)
# old-basis is the coarse inject: ground_texture's, at the 96 level only. column-shift is the
# localized one: FIELD's 96 level texture with texture columns [k*96, (k+1)*96) rolled half a furrow
# along axis 0, across the furrows, so every map column with x % 10 == k draws a strip of cells whose furrows
# meet both neighbours out of step. k = _NATIVE_SHIFT_COLUMN, picked by a probe over 0..9 on the
# angled-prefiltered texture (2026-11-26; field_b | field_slope_b changed fraction, largest piece,
# strip px over NATIVE_SHADING_STEP, strip max step, masked correlation clean vs injected):
#   k=0 10.7% 33255 0 11.88 -0.52 | 10.7% 33255 6664 36.89 -0.51   k=5  9.6% 19578 0 11.02 -0.51 |  9.6% 21728  383 19.49 +0.06
#   k=1 11.1% 34556 0 10.42 -0.50 | 10.6% 32821 7770 39.38 +0.09   k=6  9.6% 14972 0 11.10 -0.51 | 10.2% 28356 7211 39.53 -0.09
#   k=2 10.7% 33254 0 10.47 -0.51 |  9.3% 27631 6775 41.98 +0.00   k=7  9.6% 19581 0 11.22 -0.51 |  9.9% 30519 9388 41.65 +0.09
#   k=3  9.7% 28791 0 10.78 -0.50 |  8.9% 19716 5447 43.19 +0.18   k=8  9.6% 24184 0 10.67 -0.50 | 10.7% 33255 2995 34.93 -0.50
#   k=4  9.6% 24186 0 11.59 -0.51 |  9.1% 15116 1172 34.86 +0.11   k=9  9.7% 28791 0 10.75 -0.51 | 11.1% 34550    0 10.19 -0.51
# Only k=9 clears both frames' shading, so no row limit (_NATIVE_SHIFT_ROWS, (r0, r1) in 96 texel
# rows) is needed; old-basis's largest piece there was 310948 px (2026-11-23). column-shift is kept for
# --check's reach and bound assertions only: blind reviewers missed it on both frames in two pilots (a
# half-period jog of even furrows reads as in step), so ground_continuity's verdict here is untrusted
# (REVIEW_PACK.md, "Checks logged untrusted"). hotspot-scale is
# objects_on_ground's matching inject, unbounded: buildings fill most of plateau_b. Sprite detail at
# 96 is pixel identity with the native frame, countable, so it is asserted (test_x2_sprites.py, the
# live crop), not asked: round 1's SHARP/SOFT question missed a bilinear resample at 2x.
NATIVE_INJECTS = {
    "old-basis": None,
    "column-shift": rp.LocalizedBound(max_changed_fraction=0.22, max_component_px=45000),
    "hotspot-scale": None,
}
NATIVE_COARSE_INJECT = "old-basis"
_NATIVE_SHIFT_COLUMN = 9
_NATIVE_SHIFT_ROWS: tuple[int, int] | None = None
_NATIVE_REACH = {
    "old-basis": _NATIVE_96,
    "column-shift": ("field_b", "field_slope_b"),
    "hotspot-scale": ("village_b", "plateau_b"),
}
# The furrow frames' luma step across 28 px (_shading_step) at which ground reads as a shading change.
# Measured 2026-11-26 on the prefiltered texture: level ground at most 11.88 (field_b), only 0.12 under
# this; column-shift's strips 10.75 and 10.19; the slope's bends up to about 43.
NATIVE_SHADING_STEP = 12

_NATIVE_SCENARIOS: dict[tuple, object] = {}


@contextmanager
def _native_sprite_state():
    """Default's sprite switches (viewer_common._sync_hi_res): x1 art, box-filtered shrink."""
    from descape import unit_sprites

    was = unit_sprites.hi_res(), unit_sprites.smooth_shrink()
    unit_sprites.set_hi_res(False)
    unit_sprites.set_smooth_shrink(True)
    try:
        yield
    finally:
        unit_sprites.set_hi_res(was[0])
        unit_sprites.set_smooth_shrink(was[1])


def _native_cache(scene: str, chunk_px: int):
    """A fresh chunk cache over the scene's memoized scenario, so an inject's builds never leak."""
    from descape.render_cache import IsoChunkCache, SlopedChunkCache

    map_key, style, _centre, units, repaint = _NATIVE_SCENES[scene]
    if (map_key, repaint) not in _NATIVE_SCENARIOS:
        scenario = load_map_and_units(str(NATIVE_MAPS[map_key]))
        if repaint is not None:
            for tile in scenario.map_manager.terrain:
                if tile.terrain_id == GRASS:
                    tile.terrain_id = repaint
        _NATIVE_SCENARIOS[(map_key, repaint)] = scenario
    scenario = _NATIVE_SCENARIOS[(map_key, repaint)]
    if style == "sloped":
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
        return SlopedChunkCache(
            scenario, elevations, corner_rise, proj, proj.tile_px, chunk_px=chunk_px, with_units=units, sprites=units
        )
    elevations, proj = render_iso.elevations_and_proj(scenario)
    return IsoChunkCache(scenario, elevations, proj, proj.tile_px, chunk_px=chunk_px, with_units=units, sprites=units)


def _native_mip(cache, tile_px: int) -> int:
    for mip in cache.mip_levels():
        if cache.mip_tile_px(mip) == tile_px:
            return mip
    raise SystemExit(f"native_tier: no {tile_px} px level on this cache ({cache.tile_px} px base)")


class _NativeInject:
    """Patches for one known native-tier defect, around a whole run's cache builds and renders."""

    def __init__(self, name: str | None) -> None:
        self.name = name
        self.saved: list[tuple] = []

    def __enter__(self):
        from descape import unit_sprites

        native = ig.NATIVE_TILE_PIXELS
        if self.name == "old-basis":
            real = ig._inverse_sample

            def inverse_sample(dst_x, dst_y, half_w, half_h, tile_px):
                # Every 96 cell's crop in the pre-TASK-201 basis, so no furrow continues into a neighbour.
                fn = _legacy_inverse_sample if tile_px == native else real
                return fn(dst_x, dst_y, half_w, half_h, tile_px)

            self.saved.append((ig, "_inverse_sample", real))
            ig._inverse_sample = inverse_sample
        elif self.name == "column-shift":
            real = asset_source.terrain_texture_at
            size = asset_source.terrain_texture_size(native)
            shift = _half_period(native)
            cols = slice(_NATIVE_SHIFT_COLUMN * native, (_NATIVE_SHIFT_COLUMN + 1) * native)
            rows = slice(None) if _NATIVE_SHIFT_ROWS is None else slice(*(r * native for r in _NATIVE_SHIFT_ROWS))
            memo: dict[int, tuple] = {}

            def terrain_texture_at(terrain_id, tex_size, *args, **kwargs):
                # FIELD's 96 level texture with one band of columns half a furrow out of step.
                tex = real(terrain_id, tex_size, *args, **kwargs)
                if tex is None or terrain_id != FIELD or tex_size != size:
                    return tex
                hit = memo.get(id(tex))
                if hit is None or hit[0] is not tex:
                    bad = np.array(tex)
                    bad[rows, cols] = np.roll(tex, -shift, axis=0)[rows, cols]
                    bad.flags.writeable = False
                    hit = memo[id(tex)] = (tex, bad)
                return hit[1]

            self.saved.append((asset_source, "terrain_texture_at", real))
            asset_source.terrain_texture_at = terrain_texture_at
        elif self.name == "hotspot-scale":
            import dataclasses

            real = unit_sprites._draw_for_entry

            buildings = unit_kind.building_consts()

            def draw_for_entry(*args, **kwargs):
                # A building at 96 anchored by the hotspot the 128 level would use, 4/3 of the native one.
                draw = real(*args, **kwargs)
                half_w = args[4] if len(args) > 4 else kwargs["half_w"]
                if draw is None or 2 * half_w != native or args[0] not in buildings:
                    return draw
                return dataclasses.replace(
                    draw, hotspot_x=round(draw.hotspot_x * 4 / 3), hotspot_y=round(draw.hotspot_y * 4 / 3)
                )

            self.saved.append((unit_sprites, "_draw_for_entry", real))
            unit_sprites._draw_for_entry = draw_for_entry
        self._clear()
        return self

    def __exit__(self, *exc):
        for obj, name, old in self.saved:
            setattr(obj, name, old)
        self._clear()

    @staticmethod
    def _clear() -> None:
        from descape import unit_sprites

        _clear_texture_caches()
        asset_source._wrap_padded.clear()
        unit_sprites._scaled_cache.clear()
        unit_sprites.clear_slice_cache()


def _native_building_at(cache, tx: int, ty: int) -> bool:
    buildings = unit_kind.building_consts()
    return any(u.unit_const in buildings for u, _rest in cache.units_by_tile.get((tx, ty), ()))


def _native_box(cache, tile_px: int, scene: str) -> tuple[int, tuple[int, int, int, int]]:
    mip = _native_mip(cache, tile_px)
    return mip, _sloped_box(cache, mip, _NATIVE_SCENES[scene][2], _NATIVE_CROP_L0)


def _native_frame_images(inject: str | None, chunk_px: int = SLOPED_CHUNK_PX) -> dict[str, np.ndarray]:
    """Every native_tier frame at 1:1, stitched from fresh caches' chunks through render_rect(mip=...)."""
    images: dict[str, np.ndarray] = {}
    with _PinnedSettings(), _native_sprite_state(), _NativeInject(inject):
        caches = {scene: _native_cache(scene, chunk_px) for scene in _NATIVE_SCENES}
        for frame_id, (scene, tile_px) in _NATIVE_FRAMES.items():
            cache = caches[scene]
            mip, box = _native_box(cache, tile_px, scene)
            images[frame_id] = cache.render_rect(*box, mip=mip)
    return images


def _native_tier_spec() -> rp.PackSpec:
    """TASK-599's native tier: objects drawn at 96 px a tile beside the same tiles at 64 and 128, and
    furrowed ground at 96, where column-shift breaks a strip of cells. The reviewer is told only that
    each scene appears at several zoom levels. ground_continuity's verdict is logged untrusted: its
    inject has never flipped it."""
    places = {
        "village": "Houses and other buildings, people and riders on level ground",
        "plateau": "A group of buildings on and around a raised plateau",
    }
    captions = {}
    for scene, place in places.items():
        captions[f"{scene}_a"] = f"{place}."
        captions[f"{scene}_b"] = "The same ground drawn at a closer zoom level, enlarged less, so it covers the same area."
        captions[f"{scene}_c"] = "The same ground at a closer zoom level still, not enlarged."
    captions["field_b"] = "Ploughed farmland on level ground."
    captions["field_slope_b"] = "Ploughed farmland on a hillside."
    captions["field_a"] = "Ploughed farmland on level ground, at a further zoom level."
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=captions[fid]) for fid in _NATIVE_FRAMES)
    furrows = (
        "First, in your own words, describe how the furrows run across each frame: their direction, their "
        "spacing, and any place where they look interrupted.\n\n"
        "Then the closed question, which is about the FURROWS only. The ground is a grid of diamond-shaped map "
        "cells, and the furrows should run on unbroken from cell to cell. Is there any line, at any angle, across "
        "which the furrows do not continue: they jump sideways by part of a furrow, break off, or meet the furrows "
        "on the other side out of step? Any such line counts, however short: one inside a single map cell counts "
        "as much as one along a whole row of cells. NOT such a line: (1) where the slope bends, the ground turns "
        "lighter or darker: a lighter stretch meeting a darker one, and any thin pale or dark streak, notch or "
        "smudge along or between those changes of shading, with the furrows keeping their spacing across it; "
        "(2) the furrows turning or changing spacing gradually where the ground slopes; (3) a darker or lighter "
        "patch in the soil with the furrows running straight through it; (4) the frame's own edges.\n\n"
        "Answer BREAK if at least one such line is visible, CONTINUOUS if the furrows carry on everywhere."
    )
    checks = (
        rp.Check(
            id="objects_on_ground",
            question=(
                "These frames show buildings, people, animals and other objects standing on the ground; each "
                "scene appears three times, as frames ending _a, _b and _c, at different zoom levels. First, in "
                "your own words, describe how each kind of object meets the ground under it: where its base is, "
                "and what ground shows around that base, and whether that changes between a scene's three "
                "frames.\n\n"
                "Then the closed question. Does every object sit on its own footprint, the patch of ground "
                "directly under its base, in every frame? Or does any object, in any frame, look detached from "
                "it: floating clear above it with ground showing under its base, sunk into it, or standing off "
                "to one side of the patch it plainly belongs to, so it reads as pasted onto the wrong place? NOT "
                "detached: (1) a tall object reaching up over the ground and objects behind it, which every tall "
                "object does; (2) dark shadows beside objects; (3) objects too small to tell where their base "
                "is.\n\n"
                "Answer DETACHED if at least one object looks detached, SEATED if every judgeable object sits on "
                "its own footprint."
            ),
            frames=("village_a", "village_b", "village_c", "plateau_a", "plateau_b", "plateau_c"),
            answers=("DETACHED", "SEATED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="ground_continuity",
            question=(
                "These two frames show ploughed farmland, a ground texture of parallel furrows, on level ground "
                f"and on a hillside. {furrows}"
            ),
            frames=("field_b", "field_slope_b"),
            answers=("BREAK", "CONTINUOUS", "CANNOT-TELL"),
        ),
        rp.Check(
            id="far_field",
            question=f"This frame shows ploughed farmland, a ground texture of parallel furrows, on level ground. {furrows}",
            frames=(_NATIVE_SPECIFICITY,),
            answers=("BREAK", "CONTINUOUS", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="native_tier",
        title="Zoom level review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for an isometric strategy game. Several scenes appear "
            "more than once, as frames ending _a, _b and _c: the same patch of ground at different zoom levels. "
            "Each frame is a crop, enlarged by a whole-number factor with no smoothing, so one original pixel "
            "appears as a square block of pixels; the factor differs between frames. Judge only what you can "
            "actually see."
        ),
        injects=tuple(NATIVE_INJECTS),
    )


def _native_prerequisites() -> str | None:
    for path in NATIVE_MAPS.values():
        if not path.is_file():
            return f"needs {path.relative_to(ROOT)} (the gitignored examples/ corpus)"
    if asset_source.get_install_path() is None:
        return "needs a configured AoE2:DE install for the terrain textures and sprites"
    return None


def _shading_step(img: np.ndarray, reach: int = 14, box: int = 6) -> np.ndarray:
    """Per px, the change in box-mean luma between the two points `reach` px away along the normal
    of the cell diagonals the furrows' frames break along: where the ground turns lighter or darker."""
    luma = img[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    side = 2 * box + 1
    summed = np.pad(luma, ((box + 1, box), (box + 1, box)), mode="edge").cumsum(0).cumsum(1)
    mean = (summed[side:, side:] - summed[:-side, side:] - summed[side:, :-side] + summed[:-side, :-side]) / side**2
    oy, ox = round(reach * 2 / 5**0.5), round(reach / 5**0.5)
    h, w = mean.shape
    step = np.zeros_like(mean)
    step[oy : h - oy, ox : w - ox] = np.abs(mean[: h - 2 * oy, 2 * ox :] - mean[2 * oy :, : w - 2 * ox])
    return step


def _check_native_tier() -> None:
    """--check for native_tier: spec coupling, frame band, the clean frames byte-identical at the
    app's chunk size, each object frame's level built sprites, each inject reaching exactly its own
    frames (printed) and never a 64 or 128 one, column-shift bounded, under old-basis's largest delta
    and clear of every shading change, and hotspot-scale moving buildings by at least half a 96
    tile's height."""
    from descape import unit_sprites
    from descape.render_cache import DEFAULT_CHUNK_PX

    reason = _native_prerequisites()
    if reason:
        raise SystemExit(f"native_tier: {reason}")
    failures: list[str] = []
    spec = _native_tier_spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")

    clean = _native_frame_images(None)
    for frame in spec.frames:
        try:
            scaled, _factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))
    app_chunks = _native_frame_images(None, DEFAULT_CHUNK_PX)
    for frame_id, img in clean.items():
        if not np.array_equal(img, app_chunks[frame_id]):
            failures.append(f"frame {frame_id}: differs from the same crop stitched at chunk_px {DEFAULT_CHUNK_PX}")
    lift = 0
    with _PinnedSettings(), _native_sprite_state():
        for frame_id, (scene, tile_px) in _NATIVE_FRAMES.items():
            if not _NATIVE_SCENES[scene][3]:
                continue
            cache = _native_cache(scene, SLOPED_CHUNK_PX)
            lvl = cache._level(_native_mip(cache, tile_px))
            if not lvl.sprites or not lvl.sprites.by_anchor:
                failures.append(f"frame {frame_id}: its {tile_px} px level built no sprites")
            elif tile_px == ig.NATIVE_TILE_PIXELS:
                # The x1 art at 1:1, so hotspot-scale's shift is a third of each native hotspot.
                shift = max(
                    max(round(hx * 4 / 3) - hx, round(hy * 4 / 3) - hy)
                    for (tx, ty), draws in lvl.sprites.by_anchor.items()
                    if _native_building_at(cache, tx, ty)
                    for (_rgba, hx, hy, *_key), *_rest in draws
                )
                lift = max(lift, shift)
                if shift < ig.half_dims(tile_px)[1] // 2:
                    failures.append(f"frame {frame_id}: hotspot-scale moves no building over {shift} px")
        unit_sprites._scaled_cache.clear()

    reach: dict[str, dict[str, tuple[int, int]]] = {}
    injected_by_name: dict[str, dict[str, np.ndarray]] = {}
    for name, bound in NATIVE_INJECTS.items():
        injected = injected_by_name[name] = _native_frame_images(name)
        touched, shown = {}, []
        for frame_id in _NATIVE_FRAMES:
            mask = rp.changed_pixels(clean[frame_id], injected[frame_id])
            if bound is not None and frame_id in _NATIVE_REACH[name]:
                failures += bound.failures(mask, f"inject {name} on {frame_id}")
            if mask.any():
                touched[frame_id] = (int(np.count_nonzero(mask)), rp.largest_component_px(mask))
                delta = np.abs(clean[frame_id].astype(np.int16) - injected[frame_id]).sum(axis=-1).max()
                shown.append(
                    f"{frame_id} {touched[frame_id][0]}px bbox {rp.delta_bbox(mask)} largest "
                    f"{touched[frame_id][1]}px max delta {delta}"
                )
        want = set(_NATIVE_REACH[name])
        if missed := sorted(want - set(touched)):
            failures.append(f"inject {name}: changed nothing in {', '.join(missed)}")
        if stray := sorted(set(touched) - want):
            failures.append(f"inject {name}: reached {', '.join(stray)}, outside its frames")
        reach[name] = touched
        print(f"reach: {name} -> {'; '.join(shown) or 'nothing'}")

    coarse = reach[NATIVE_COARSE_INJECT]
    for name, bound in NATIVE_INJECTS.items():
        if bound is None:
            continue
        for frame_id, (_px, comp) in sorted(reach[name].items()):
            if frame_id in coarse and comp >= coarse[frame_id][1]:
                failures.append(
                    f"inject {name} on {frame_id}: largest delta {comp} px is not under the coarse "
                    f"inject's {coarse[frame_id][1]} px there, so the two no longer differ in size"
                )
    # ground_continuity excludes changes of shading by name, so column-shift must break evenly lit ground.
    for frame_id in _NATIVE_REACH["column-shift"]:
        step = _shading_step(clean[frame_id])
        mask = rp.changed_pixels(clean[frame_id], injected_by_name["column-shift"][frame_id])
        shaded = step > NATIVE_SHADING_STEP
        on_strip = f"column-shift's max step {step[mask].max():.0f}" if mask.any() else "column-shift changed nothing"
        print(f"{frame_id}: shading changes on {shaded.mean():.1%}, max step {step.max():.0f}; {on_strip}")
        if (mask & shaded).any():
            failures.append(f"{frame_id}: column-shift reaches a shading change, which ground_continuity excludes")
    if not (_shading_step(clean["field_slope_b"]) > NATIVE_SHADING_STEP).any():
        failures.append("field_slope_b: no shading change left for ground_continuity's exclusion to name")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: native_tier frames couple to its checks, land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px and match "
        f"chunk_px {DEFAULT_CHUNK_PX}; all {len(NATIVE_INJECTS)} injects bite exactly their own 96 px frames, "
        f"column-shift bounded, under {NATIVE_COARSE_INJECT} and on evenly lit ground, hotspot-scale moving buildings "
        f"up to {lift} px, and none reaches a 64 or 128 px frame or {_NATIVE_SPECIFICITY}"
    )


# ------------------------------------------------------ ground_borders pack


BORDER_MAPS = {
    "river": ROOT / "examples" / "F7_2_Dos Pilas (648).aoe2scenario",
    "island": ROOT / "examples" / "C2_ElCid_coop_6_v0_13.aoe2scenario",
    "shore": ROOT / "examples" / "2_Joan_coop_2_v0_15.aoe2scenario",
}
BORDER_TILE_PX = 64
# frame id -> (map, style, centre tile, crop px, blending on). river: grass, sand, water, shallows and
# broken road meeting at elevation 0 with no layered tile. island: C2_ElCid_coop_6's island shore,
# elevation 1 throughout, 53% of its tiles layered. forest_floor: oak forest floor no blend reaches.
# patch: _border_patch_scenario()'s Dirt 1 field in Grass 1, built in memory (TASK-595).
_BORDER_FRAMES = {
    "river": ("river", "stepped", (54, 192), (640, 400), True),
    "river_plain": ("river", "stepped", (54, 192), (640, 400), False),
    "island_angled": ("island", "stepped", (125, 91), (720, 400), True),
    "island_overhead": ("island", "flat", (125, 91), (704, 448), True),
    "island_shore": ("island", "stepped", (125, 91), (720, 400), True),
    "island_shore_overhead": ("island", "flat", (125, 91), (704, 448), True),
    "patch": ("patch", "stepped", (60, 61), (720, 420), True),
    "patch_plain": ("patch", "stepped", (60, 61), (720, 420), False),
    "earth_field": ("layer_dirt", "stepped", (60, 61), (720, 420), True),
    "grass_field": ("layer_grass", "stepped", (60, 61), (720, 420), True),
    "forest_floor": ("river", "stepped", (405, 123), (384, 240), True),
    "shore_line": ("shore", "stepped", (45, 67), (720, 208), True),
    "shore_water": ("shore", "stepped", (52, 60), (720, 208), True),
}
# Rendered with every tile's layer cleared, so their edges are neighbour transitions alone.
_BORDER_NO_LAYERS = ("island_shore", "island_shore_overhead")
# Rendered for --check's overhead seam bounds only, never shown to a reviewer.
_BORDER_CHECK_ONLY = ("island_shore_overhead",)
_BORDER_SPECIFICITY = "forest_floor"
_BORDER_BLENDED = ("river", "island_angled", "island_overhead", *_BORDER_NO_LAYERS, "patch")
# GH #13's layered patches (TASK-605), built in memory: no one-tile-plain pin reaches them.
_BORDER_LAYER_FRAMES = ("earth_field", "grass_field")
# GH #13's v0.12 shore report (TASK-746.01): Joan 2's lake shore, x 41-56, y 57-72, whose hard edges were
# all ties (two tiles of one effective terrain, different colours). Round 11 (TASK-746.07) splits round 9's
# one 720x400 frame into its waterline half and its open-water half, each asked on its own.
_BORDER_TIE_FRAMES = ("shore_line", "shore_water")
# The frames that keep their layers; layer-base-rank must reach exactly these.
_BORDER_LAYERED = ("island_angled", "island_overhead", *_BORDER_LAYER_FRAMES, *_BORDER_TIE_FRAMES)
# map key -> (base terrain, layer terrain): Dirt 3 on Dirt 1 (GH #13's pair, the layer ranking
# higher) and Dirt 1 on Grass 1 (the layer ranking lower), the corpus's two commonest land pairs.
_BORDER_LAYER_PAIRS = {"layer_dirt": (6, 3), "layer_grass": (0, 6)}
# Layered tiles as offsets from the frames' centre tile: one tile, a 2x2 block, a 3x3 ring round a
# plain cell, and an L, no two touching.
_BORDER_LAYER_SHAPE = (
    (-3, -1),
    (1, -3), (2, -3), (1, -2), (2, -2),
    (-2, 1), (-1, 1), (0, 1), (-2, 2), (0, 2), (-2, 3), (-1, 3), (0, 3),
    (2, 0), (3, 0), (3, 1), (3, 2),
)
# The spread checks' expected answers rest on these orders (terrain ids: water 1, sand 2, grass 0,
# broken road 25, and the dirt 6, 11 and 3 that ring the road in the river frame; grass over the
# patch's dirt 6).
_BORDER_PRIORITY_ORDERS = ((1, 2), (2, 0), (25, 6), (25, 11), (25, 3), (0, 6))
_PATCH_GRASS, _PATCH_DIRT = 0, 6

_BORDER_SCENE: dict[str, tuple] = {}


def _border_patch_scenario():
    """A Dirt 1 field in Grass 1 at elevation 0, no layers: straight sides, two stepped corners,
    two lone grass cells inside and an arm two cells wide (GH #13's dirt patch in grass)."""
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    dirt = {(x, y) for x in range(55, 63) for y in range(58, 65)}
    dirt -= {(55, 58), (56, 58), (55, 59), (61, 64), (62, 64), (62, 63)}
    dirt -= {(57, 61), (60, 62)}
    dirt |= {(x, y) for x in range(63, 67) for y in (60, 61)}
    for tile in scenario.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = _PATCH_DIRT if (tile.x, tile.y) in dirt else _PATCH_GRASS
        tile.layer = -1
    return scenario


def _border_layer_scenario(base: int, layer: int):
    """`base` everywhere at elevation 0, with `layer` on _BORDER_LAYER_SHAPE's tiles round (60, 61)."""
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    layered = {(60 + dx, 61 + dy) for dx, dy in _BORDER_LAYER_SHAPE}
    for tile in scenario.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = base
        tile.layer = layer if (tile.x, tile.y) in layered else -1
    return scenario


def _border_scene(map_key: str):
    """(scenario, elevations), loaded or built once per map."""
    if map_key not in _BORDER_SCENE:
        if map_key == "patch":
            scenario = _border_patch_scenario()
        elif map_key in _BORDER_LAYER_PAIRS:
            scenario = _border_layer_scenario(*_BORDER_LAYER_PAIRS[map_key])
        else:
            scenario = load_map_and_units(str(BORDER_MAPS[map_key]))
        mm = scenario.map_manager
        elevations = np.zeros((mm.map_height, mm.map_width), dtype=np.int64)
        for tile in mm.terrain:
            elevations[tile.y, tile.x] = tile.elevation
        _BORDER_SCENE[map_key] = (scenario, elevations)
    return _BORDER_SCENE[map_key]


def _border_origin(frame_id: str, style: str) -> tuple[int, int]:
    """The crop's top-left canvas pixel, centred on the frame's centre tile."""
    map_key, _style, (cx, cy), (cw, ch), _on = _BORDER_FRAMES[frame_id]
    tp = BORDER_TILE_PX
    if style == "flat":
        return (2 * cx + 1) * tp // 2 - cw // 2, (2 * cy + 1) * tp // 2 - ch // 2
    scenario, elevations = _border_scene(map_key)
    proj = _border_proj(scenario)
    sx, sy = ig.tile_screen_origin(cx, cy, int(elevations[cy, cx]), proj)
    return sx + proj.half_w - cw // 2, sy + proj.half_h - ch // 2


def _border_proj(scenario):
    mm = scenario.map_manager
    return ig.canvas_size_and_origin(
        mm.map_width, mm.map_height, BORDER_TILE_PX, ig.MIN_ELEVATION, ig.MAX_ELEVATION,
        elev_step_pct=ig.ELEV_STEP_DEFAULT_PCT, corner_headroom_steps=0,
    )


def _border_render(frame_id: str, blend: bool, style: str | None = None) -> np.ndarray:
    """One frame at 1:1 through the app's own rect compositors, units off, tile_px and elev_step
    explicit so no user setting moves a crop. `style` renders the frame's tiles in another style."""
    map_key, frame_style, _centre, (cw, ch), _on = _BORDER_FRAMES[frame_id]
    style = style or frame_style
    scenario, elevations = _border_scene(map_key)
    layers = LayerState(terrain_blend=blend)
    x0, y0 = _border_origin(frame_id, style)
    with _layers_cleared(scenario, frame_id in _BORDER_NO_LAYERS):
        if style == "flat":
            return render_flat.composite_rect_flat(
                scenario, x0, y0, x0 + cw, y0 + ch, BORDER_TILE_PX, with_units=False, layers=layers
            )
        return render_iso.composite_rect_iso(
            scenario, x0, y0, x0 + cw, y0 + ch, elevations, _border_proj(scenario), BORDER_TILE_PX, {}, {},
            with_units=False, layers=layers,
        )


@contextmanager
def _layers_cleared(scenario, on: bool):
    """Every tile's layer set to -1 for the duration (when `on`), then restored."""
    tiles = list(scenario.map_manager.terrain) if on else []
    saved = [tile.layer for tile in tiles]
    for tile in tiles:
        tile.layer = -1
    try:
        yield
    finally:
        for tile, layer in zip(tiles, saved, strict=True):
            tile.layer = layer


# The tile one-tile-plain draws plainly per map, pinned (TASK-763): a ranked pick drifted between tied
# tiles. Each must be unlayered, keyed, and border an outranking ground that contrasts with it.
_ONE_TILE_PLAIN = {"river": (53, 190), "island": (126, 93), "patch": (59, 58)}
# Round 4's (53, 194) at 62 drew no hard edge; round 3's (55, 194) at 88 did.
BORDER_ONE_TILE_CONTRAST_MIN = 75.0


def _plain_mean_rgb(tile) -> np.ndarray:
    block = np.asarray(render_paint._top_block(tile, BORDER_TILE_PX))
    if block.shape[2] == 4:
        return block[block[..., 3] > 0][:, :3].astype(np.float64).mean(axis=0)
    return block.reshape(-1, block.shape[2]).astype(np.float64).mean(axis=0)


def _one_tile_contrast(map_key: str, xy: tuple[int, int]) -> tuple[float, tuple[int, int] | None]:
    """Of the tile's edge neighbours of a different, higher-priority effective terrain (the only ones
    that bleed into it, terrain_blend.effective_ids()), the largest summed |mean RGB| difference
    between its plain block and theirs."""
    scenario, _elevations = _border_scene(map_key)
    mm = scenario.map_manager
    x, y = xy
    table = terrain_blend.BLEND_TABLE

    def effective(t) -> int:
        layer = t.layer
        return layer if layer >= 0 and layer != t.terrain_id and layer in table else t.terrain_id

    tile = mm.terrain[y * mm.map_width + x]
    own = effective(tile)
    own_prio = table[own].priority if own in table else None
    own_rgb = _plain_mean_rgb(tile)
    best: tuple[float, tuple[int, int] | None] = (0.0, None)
    for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
        if not (0 <= nx < mm.map_width and 0 <= ny < mm.map_height):
            continue
        n = mm.terrain[ny * mm.map_width + nx]
        n_eff = effective(n)
        if n_eff == own or n_eff not in table or own_prio is None:
            continue
        if table[n_eff].priority <= own_prio:
            continue
        contrast = float(np.abs(_plain_mean_rgb(n) - own_rgb).sum())
        if contrast > best[0]:
            best = (contrast, (nx, ny))
    return best


def _flipped_blend_mask(real):
    """A get_blend_mask stand-in serving 128 - alpha: the neighbour's weight read as the tile's own."""
    flipped: dict[tuple, np.ndarray] = {}

    def get(mode: int, tile_index: int, tile_px: int):
        key = (mode, tile_index, tile_px)
        if key not in flipped:
            alpha = real(mode, tile_index, tile_px)
            if alpha is None:
                return None
            out = (128 - alpha.astype(np.int16)).astype(alpha.dtype)
            out.flags.writeable = False
            flipped[key] = out
        return flipped[key]

    return get


class _BorderInject:
    """Patches for one known blending defect, around a whole run's renders. blend-off needs none:
    the run renders every frame with the View > Layers row off."""

    def __init__(self, name: str | None, plain_tiles: dict | None = None) -> None:
        self.name = name
        self.plain_tiles = plain_tiles or {}  # id(scenario) -> (x, y)

    def _patch(self, target, attr: str, new) -> None:
        patch(self.mp, target, attr, new)

    def __enter__(self):
        import pytest

        self.mp = pytest.MonkeyPatch()
        asset_source.get_blend_mask.cache_clear()  # before polarity-flip swaps in an uncached stand-in
        if self.name == "polarity-flip":
            self._patch(asset_source, "get_blend_mask", _flipped_blend_mask(asset_source.get_blend_mask))
        elif self.name == "priority-reversed":
            # Every order between two terrains turned round; 1000 keeps them all non-negative.
            table = {tid: e._replace(priority=1000 - e.priority) for tid, e in terrain_blend.BLEND_TABLE.items()}
            self._patch(terrain_blend, "BLEND_TABLE", table)
        elif self.name == "one-tile-plain":
            real = render_paint._blend_keys
            plain = self.plain_tiles

            def keys(scenario, xs, ys, terrain_ids=None, layer_ids=None):
                out = real(scenario, xs, ys, terrain_ids, layer_ids)
                if (drop := plain.get(id(scenario))) is not None:
                    for i in np.flatnonzero((np.asarray(xs) == drop[0]) & (np.asarray(ys) == drop[1])).tolist():
                        out[i] = None
                return out

            self._patch(RENDER, "_blend_keys", keys)
        elif self.name == "edge-residue":
            # TASK-283's defect: blendomatic's own 4-24 of 128 kept along every bleeding edge.
            self._patch(terrain_blend, "fade_bleeding_edges", lambda alpha, _tile: alpha)
        elif self.name == "seam-conform-off":
            # TASK-284's defect: each blendomatic tile's own non-bleeding edges, so same-terrain neighbours step.
            self._patch(terrain_blend, "conform_edges", lambda alpha, _tile: alpha)
        elif self.name == "cell-shift":
            # Every neighbour's atlas cell read one cell along +x: another shape than the game draws there.
            def shifted(cell):
                return ((cell[0] + 1) % blend_atlas.GRID, cell[1])

            self._patch(blend_atlas, "CORNER_CELL", {bit: shifted(c) for bit, c in blend_atlas.CORNER_CELL.items()})
            self._patch(
                blend_atlas, "EDGE_CELLS",
                {bit: tuple(shifted(c) for c in cells) for bit, cells in blend_atlas.EDGE_CELLS.items()},
            )
        elif self.name == "blendomatic":
            # The masks before TASK-595: blendomatic_x1.dat's, faded and conformed.
            self._patch(blend_atlas, "modes", _no_atlas_modes())
        elif self.name == "layer-base-rank":
            # The model before TASK-605: layers rank and bleed as nothing, each tile's own layer drawn inside it.
            self._patch(terrain_blend, "influences", blend_models.base_rank_influences(terrain_blend.influences))
        elif self.name == "layer-tie-hard":
            # The model before TASK-746.01: two tiles of one effective terrain keep a hard edge.
            self._patch(terrain_blend, "tie_bleeds", blend_models.no_tie_bleeds)
        elif self.name == "layer-order-raw":
            # The draw order before TASK-746.07: layered sources of one effective terrain by raw base id.
            self._patch(terrain_blend, "_draw_order", blend_models.raw_draw_order)
        terrain_blend.clear_caches()
        return self

    def __exit__(self, *exc):
        self.mp.undo()
        asset_source.get_blend_mask.cache_clear()
        terrain_blend.clear_caches()


# The blind runs' injects, on the atlas masks an install draws with.
BORDER_INJECTS = {
    "blend-off": None, "polarity-flip": None, "priority-reversed": None, "one-tile-plain": "one-tile",
    "cell-shift": None, "blendomatic": None, "layer-base-rank": None, "layer-tie-hard": None,
    "layer-order-raw": None,
}
BORDER_COARSE_INJECT = "blend-off"
# Injects that change only how layers blend, so they reach only these layered frames (earth_field and
# grass_field hold no tie).
BORDER_LAYER_INJECTS = {
    "layer-base-rank": _BORDER_LAYERED,
    "layer-tie-hard": ("island_angled", "island_overhead", *_BORDER_TIE_FRAMES),
    "layer-order-raw": ("island_angled", "island_overhead", "shore_line"),
}
# --check only, on the blendomatic masks: each breaks one of that path's seam bounds.
BORDER_FALLBACK_INJECTS = ("edge-residue", "seam-conform-off")


def _no_atlas_modes():
    """A blend_atlas.modes stand-in with no atlas; blend_atlas.clear_caches() calls its cache_clear()."""
    import functools

    return functools.lru_cache(maxsize=1)(frozenset)


@contextmanager
def _blendomatic_blends():
    """Switches DE's terrain/blends atlases off for the block, so it draws and measures the
    blendomatic masks a setup without them takes: the zero residue and same-terrain seam bounds
    and the edge-residue and seam-conform-off injects are that path's (an atlas cell is served
    as the game draws it, with the game's own small seam step)."""
    import pytest

    mp = pytest.MonkeyPatch()
    patch(mp, blend_atlas, "modes", _no_atlas_modes())
    terrain_blend.clear_caches()
    try:
        yield
    finally:
        mp.undo()
        terrain_blend.clear_caches()


def _border_frame_images(inject: str | None) -> dict[str, np.ndarray]:
    plain_tiles = {}
    if inject == "one-tile-plain":
        plain_tiles = {id(_border_scene(m)[0]): xy for m, xy in _ONE_TILE_PLAIN.items()}
    with _BorderInject(inject, plain_tiles):
        return {
            fid: _border_render(fid, blend=on and inject != "blend-off")
            for fid, (*_rest, on) in _BORDER_FRAMES.items()
        }


def _ground_borders_spec() -> rp.PackSpec:
    """TASK-143's terrain blending (GH #13): neighbour transitions on an unlayered river junction,
    which ground spreads against a plain-cells control, and C2_ElCid_coop_6's heavily layered island
    shore angled and overhead. Round 2 (TASK-283) splits the island: island_shore asks about
    neighbour transitions on frames with every layer cleared, island_patches about the layered
    frames' patches, whose oracle stays the in-game capture (round 1's island_edges could not tell
    the two apart, since layer patches sit on the shoreline). Round 3 (TASK-284): island_shore's
    clean answer is SOFT once same-terrain seams conform, with blend-off, polarity-flip,
    one-tile-plain and seam-conform-off (its localized control) as its matching injects. Round 5
    (TASK-763): river_transitions' detached clause covers only water, sand, grass and the shallows,
    and one-tile-plain's tiles are pinned. Round 6 (TASK-595): every frame draws DE's terrain/blends
    atlas masks, a dirt patch in grass joins with patch_edges and spread_patch, cell-shift and
    blendomatic replace edge-residue and seam-conform-off, which stay --check's on the blendomatic
    masks. No look check separates atlas masks from blendomatic's: both are soft, and which matches
    the game is a capture measurement. Round 7: island_shore is asked of the angled frame alone.
    The atlas masks keep the game's small same-terrain step, which the overhead frame showed as a
    straight cell edge (round 6, clean 3/3 HARD); the game has no overhead view, so that frame
    left the pack and its step stays a --check bound. Round 8 (TASK-605): a layered tile blends as
    its layer terrain; field_patches asks GH #13's own shape on two in-memory fields of layered
    patches, with layer-base-rank (the model before it) as its matching inject. Round 9
    (TASK-746.01): two tiles of one effective terrain no longer keep a hard edge; shore_patches asks
    it of the GH #13 tester's own shore (Joan 2's lake), with layer-tie-hard (the model before it) as
    its matching inject. Round 10 (TASK-746.07): layered sources of one effective terrain draw by base
    priority, so the shore's plain Beach corners lose their sand tips; layer-order-raw (the order
    before it) joins shore_patches' matching injects. Round 11 (TASK-746.07): round 10's clean
    shore_patches GRID named only faint diamonds in open water, so the shore frame splits in two:
    shore_patches asks of the waterline half (shore_line), shore_water of the open-water half."""
    captions = {
        "earth_field": "Angled view: a stretch of orange-brown bare earth.",
        "grass_field": "Angled view: a stretch of grassland.",
        "river": (
            "Angled view: a river with sandy banks running through grassland, shallow water with plants at the "
            "top, and a stretch of broken paved road on the right."
        ),
        "river_plain": (
            "The same ground as the river frame, but with every map cell drawn plainly and wholly in its own "
            "single kind of ground."
        ),
        "island_angled": "Angled view: a sandy island shore and the water around it, including shallows with plants.",
        "island_overhead": "The same island shore seen straight from above; here each map cell is a square.",
        "island_shore": "Angled view: an island shore and the water around it.",
        "forest_floor": "Angled view of a stretch of forest floor; the trees themselves are not drawn.",
        "shore_line": "Angled view: a lake shore, sand meeting water, with grassland behind the sand.",
        "shore_water": "Angled view: open water in a lake, in several shades.",
        "patch": (
            "Angled view: an area of orange-brown bare earth lying in grassland, with a narrow arm of earth "
            "reaching out of it and a few cells of grass enclosed in it."
        ),
        "patch_plain": (
            "The same ground as the patch frame, but with every map cell drawn plainly and wholly in its own "
            "single kind of ground."
        ),
    }
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw" if on else "control", caption=captions[fid])
                   for fid, (*_rest, on) in _BORDER_FRAMES.items() if fid not in _BORDER_CHECK_ONLY)
    texture_features = (
        "features inside one ground's own texture, such as the individual paving stones of the road and the bare "
        "earth between them, ripples and darker or lighter areas in the water, or the plants in the shallows"
    )
    island_features = (
        "features inside one ground's own texture, such as ripples and darker or lighter areas in the water, the "
        "plants in the shallows, or rocks"
    )

    def spread(check_id: str, a: str, b: str, where: str, a_word: str, b_word: str, scene: str = "river") -> rp.Check:
        plain = "plain-cells frame" if scene == "river" else f"plain-cells {scene} frame"
        return rp.Check(
            id=check_id,
            question=(
                f"Compare the {scene} frame with the {plain}. In the {plain} every map cell is "
                f"drawn wholly in its own ground, so each border there runs exactly along the cell grid. Look at "
                f"{where}. First, in your own words, describe how that border's position and shape differ between "
                f"the two frames.\n\n"
                f"Then the closed question. Relative to where that border runs in the {plain}, which "
                f"ground reaches across it in the {scene} frame: does the {a} extend out over cells that are plain "
                f"{b} in the {plain}, or does the {b} extend over cells that are plain {a} there?\n\n"
                f"Answer {a_word}-SPREADS or {b_word}-SPREADS, or NEITHER if the border sits where the {plain} "
                f"has it."
            ),
            frames=(scene, f"{scene}_plain"),
            answers=(f"{a_word}-SPREADS", f"{b_word}-SPREADS", "NEITHER", "CANNOT-TELL"),
        )

    checks = (
        rp.Check(
            id="river_borders",
            question=(
                "The river frame shows several kinds of ground meeting: water, sand, grassland, shallow water with "
                "plants, and a broken paved road. The ground is a grid of diamond-shaped map cells; no grid lines "
                "are drawn. First, in your own words, describe how each pair of grounds meets: what the meeting "
                "line looks like, how wide any transition between them is, and whether its shape follows the cell "
                "grid.\n\n"
                "Then the closed question. Is any place where two different grounds meet drawn as a hard, sharp "
                "edge: one ground stopping dead against the other along straight cell edges, so the grid's zigzag "
                "or staircase shows along that line, even for a single cell? NOT such an edge: (1) the frame's own "
                f"edges; (2) {texture_features}; (3) a sharp edge that wanders irregularly rather than following "
                "the straight cell edges.\n\n"
                "Answer HARD if at least one such edge is visible, SOFT if every meeting line is a gradual "
                "transition."
            ),
            frames=("river",),
            answers=("HARD", "SOFT", "CANNOT-TELL"),
        ),
        rp.Check(
            id="river_transitions",
            question=(
                "Same river frame. Follow each transition between two grounds along its length, cell after cell. "
                "First, in your own words, describe how one of them (say, the water's edge) changes as you follow "
                "it.\n\n"
                "Then the closed question. Is any transition broken: does it stop, or jump sideways, at a straight "
                "cell edge; change width abruptly from one cell to the next; or does a band or blob of water, "
                "sand, grass or shallows sit detached inside another ground, separated from the place where the "
                "two grounds meet by a strip of the other ground? NOT broken: (1) a transition whose width or "
                f"course varies gradually; (2) {texture_features}; (3) the frame's own edges; (4) a patch of "
                "orange-brown earth, dirt or paved road, wherever it sits and whatever its edges touch: such a "
                "patch never counts as detached. Only a band or blob that is detached in the river frame but joined to its "
                "own ground in the plain-cells frame counts as detached.\n\n"
                "Answer BROKEN if at least one transition is broken anywhere, CONTINUOUS if each runs on unbroken."
            ),
            frames=("river", "river_plain"),
            answers=("BROKEN", "CONTINUOUS", "CANNOT-TELL"),
        ),
        spread("spread_shore", "water", "sand", "where the river's water meets its sand banks (not the shallows "
               "with plants at the top)", "WATER", "SAND"),
        spread("spread_banks", "sand", "grassland", "where the sand banks meet the grassland on either side",
               "SAND", "GRASS"),
        spread("spread_road", "road", "earth", "where the broken paved road on the right meets the cells of plain "
               "orange-brown bare earth that surround it. Those earth cells are a ground of their own, distinct from "
               "the bare earth between the road's paving stones; the plain-cells frame shows which cells are which",
               "ROAD", "EARTH"),
        rp.Check(
            id="island_shore",
            question=(
                "The shore frame shows a stretch of ground: land meeting water, and kinds of water meeting each "
                "other. The ground is a grid of diamond-shaped map cells; no grid lines are drawn. First, in your "
                "own words, describe how each pair of grounds meets: what the meeting line looks like, how wide "
                "any transition between them is, and whether its shape follows the cell grid.\n\n"
                "Then the closed question. Is any place where two different grounds meet drawn as a hard, sharp "
                "edge that follows the straight cell edges, so the grid's zigzag or staircase of diamond-cell "
                f"edges shows along that line, even for a single cell? NOT such an edge: (1) the frame's own "
                f"edges; (2) {island_features}; (3) a sharp edge that wanders irregularly rather than following "
                "the straight cell edges.\n\n"
                "Answer HARD if at least one such edge is visible, SOFT if every meeting line is a gradual "
                "transition."
            ),
            frames=("island_shore",),
            answers=("HARD", "SOFT", "CANNOT-TELL"),
        ),
        rp.Check(
            id="island_patches",
            question=(
                "The two island frames (angled and overhead) show one shore. First, in your own words, describe "
                "any shapes or patches of a different-looking ground you can see lying within the water or within "
                "the land, away from the main line where land meets water, and what their outlines look like.\n\n"
                "Then the closed question. Do such patches have hard, sharp outlines that follow the straight cell "
                "edges (in the angled frame a zigzag or staircase of diamond-cell edges, in the overhead frame "
                f"straight horizontal and vertical square-cell edges)? NOT such outlines: {island_features}, and "
                "outlines that fade gradually or wander irregularly.\n\n"
                "Answer GRID-OUTLINES if at least one patch has such an outline, SOFT-OUTLINES if patches exist "
                "but none does, or NO-PATCHES if there are no such patches."
            ),
            frames=("island_angled", "island_overhead"),
            answers=("GRID-OUTLINES", "SOFT-OUTLINES", "NO-PATCHES", "CANNOT-TELL"),
        ),
        rp.Check(
            id="shore_patches",
            question=(
                "The lake-shore frame shows sand meeting water along a shore, with grassland behind the sand. "
                "First, in your own words, describe any shapes or patches of a different-looking ground or water "
                "you can see along the shore, and what their outlines look like.\n\n"
                "Then the closed question. Do such patches, or any line where two different-looking grounds or "
                "waters meet, have hard, sharp outlines that follow the straight cell edges, so a diamond, or a "
                "zigzag or staircase of diamond-cell edges, shows along it, even for a single cell? NOT such "
                f"outlines: (1) the frame's own edges; (2) {island_features}; (3) the raised ledges where a block "
                "of ground stands a step higher than the ground around it, drawn with dark side faces or thin dark "
                "edge lines; (4) outlines that fade gradually or wander irregularly.\n\n"
                "Answer GRID-OUTLINES if at least one such outline is visible, SOFT-OUTLINES if patches or meeting "
                "lines exist but none has one, or NO-PATCHES if there are none."
            ),
            frames=("shore_line",),
            answers=("GRID-OUTLINES", "SOFT-OUTLINES", "NO-PATCHES", "CANNOT-TELL"),
        ),
        rp.Check(
            id="shore_water",
            question=(
                "The open-water frame shows a lake's water in several shades. First, in your own words, describe "
                "any shapes or patches of a different-looking water you can see, and what their outlines look "
                "like.\n\n"
                "Then the closed question. Do such patches, or any line where two different-looking waters meet, "
                "have hard, sharp outlines that follow the straight cell edges, so a diamond, or a zigzag or "
                "staircase of diamond-cell edges, shows along it, even for a single cell? NOT such outlines: (1) "
                "the frame's own edges; (2) ripples and wave texture inside the water; (3) outlines that fade "
                "gradually or wander irregularly.\n\n"
                "Answer GRID-OUTLINES if at least one such outline is visible, SOFT-OUTLINES if patches or meeting "
                "lines exist but none has one, or NO-PATCHES if there are none."
            ),
            frames=("shore_water",),
            answers=("GRID-OUTLINES", "SOFT-OUTLINES", "NO-PATCHES", "CANNOT-TELL"),
        ),
        rp.Check(
            id="patch_edges",
            question=(
                "The patch frame shows orange-brown bare earth lying in grassland. The ground is a grid of "
                "diamond-shaped map cells; no grid lines are drawn. The plain-cells patch frame shows the same "
                "ground with every cell drawn wholly in its own ground, so every outline there runs exactly along "
                "the cell grid. First, in your own words, describe the earth's outline in the patch frame: around "
                "its outside, along its narrow arm, and around the grass cells enclosed in it.\n\n"
                "Then the closed question. In the patch frame, is any part of the line where earth and grass meet "
                "drawn as a hard, sharp edge: one ground stopping dead against the other along a straight cell "
                "edge, as every outline does in the plain-cells patch frame, even for a single cell? NOT such an "
                "edge: (1) the frame's own edges; (2) blotches, specks and darker or lighter areas inside one "
                "ground's own texture; (3) a gradual transition from one ground to the other, even where its "
                "overall course runs straight.\n\n"
                "Answer HARD if at least one such edge is visible in the patch frame, SOFT if every part of the "
                "meeting line there is a gradual transition."
            ),
            frames=("patch", "patch_plain"),
            answers=("HARD", "SOFT", "CANNOT-TELL"),
        ),
        spread("spread_patch", "grass", "earth", "where the orange-brown earth meets the grassland around it",
               "GRASS", "EARTH", scene="patch"),
        rp.Check(
            id="field_patches",
            question=(
                "The earth-field and grass-field frames each show one ground, perhaps with patches of another, "
                "different-looking ground lying in it. The ground is a grid of diamond-shaped map cells; no grid "
                "lines are drawn. First, in your own words, describe any such patches in each frame: how many you "
                "see, their shapes, and what their outlines look like.\n\n"
                "Then the closed question. Does any patch, in either frame, have a hard, sharp outline that follows "
                "the straight cell edges, so a diamond, or a zigzag or staircase of diamond-cell edges, shows along "
                "it, even for a single cell? NOT such an outline: (1) the frame's own edges; (2) blotches, specks "
                "and darker or lighter areas inside one ground's own texture; (3) an outline that fades gradually "
                "from one ground to the other or wanders irregularly, even where its overall course runs straight.\n\n"
                "Answer GRID-OUTLINES if at least one patch has such an outline, SOFT-OUTLINES if patches exist but "
                "none does, or NO-PATCHES if neither frame shows a patch."
            ),
            frames=_BORDER_LAYER_FRAMES,
            answers=("GRID-OUTLINES", "SOFT-OUTLINES", "NO-PATCHES", "CANNOT-TELL"),
        ),
        rp.Check(
            id="forest_floor",
            question=(
                "The forest-floor frame shows one stretch of ground. Is there anywhere in it a place where one kind "
                "of ground meets another, a patch of a different-looking ground, or a straight edge, line or seam "
                "following a grid? The texture's own blotches, specks and darker or lighter areas do not count, nor "
                "does the texture's own repeat: the same specks or marks recurring on a regular lattice.\n\n"
                "Answer PRESENT if you see any of these, NONE if the frame shows none."
            ),
            frames=(_BORDER_SPECIFICITY,),
            answers=("PRESENT", "NONE", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="ground_borders",
        title="Ground borders review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders of bare ground (no units or objects) from a map editor for an isometric "
            "strategy game, at normal zoom. Each frame is a crop, enlarged by a whole-number factor with no "
            "smoothing, so a one-pixel feature in the original appears that many pixels wide here. Judge only what "
            "you can actually see."
        ),
        injects=tuple(BORDER_INJECTS),
    )


def _border_prerequisites() -> str | None:
    """Why the ground_borders pack cannot render here, or None."""
    for path in BORDER_MAPS.values():
        if not path.is_file():
            return f"needs {path.relative_to(ROOT)} (the gitignored examples/ corpus)"
    if asset_source.get_install_path() is None:
        return "needs a configured AoE2:DE install for the terrain textures"
    if not render_paint.blend_effective():
        return "needs the install's blendomatic_x1.dat, or blending never engages"
    if len(blend_atlas.modes()) != len(blend_atlas.FILES):
        return "needs the install's terrain/blends atlases, the masks under review"
    return None


def _border_tile_blocks(frame_id: str, style: str) -> dict[tuple[int, int], tuple[slice, slice]]:
    """Flat only: each tile wholly inside the crop -> its block's slices in the frame."""
    _m, _s, _c, (cw, ch), _on = _BORDER_FRAMES[frame_id]
    x0, y0 = _border_origin(frame_id, style)
    tp = BORDER_TILE_PX
    out = {}
    for ty in range(-(-y0 // tp), (y0 + ch) // tp):
        for tx in range(-(-x0 // tp), (x0 + cw) // tp):
            out[(tx, ty)] = (slice(ty * tp - y0, (ty + 1) * tp - y0), slice(tx * tp - x0, (tx + 1) * tp - x0))
    return out


def _border_interior_failures() -> tuple[list[str], str]:
    """Overhead, where a tile's pixels are its own square: every tile with no blend key is
    byte-identical with blending off, and some keyed tiles change. Both maps (the river's
    tiles rendered overhead for this, not a frame)."""
    failures, shown = [], []
    for frame_id in ("river", "island_overhead", "patch"):
        on, off = _border_render(frame_id, True, "flat"), _border_render(frame_id, False, "flat")
        scenario = _border_scene(_BORDER_FRAMES[frame_id][0])[0]
        blocks = _border_tile_blocks(frame_id, "flat")
        xs, ys = (np.array(v) for v in zip(*blocks, strict=True))
        plain = keyed = changed = 0
        for (x, y), key in zip(blocks, render_paint._blend_keys(scenario, xs, ys), strict=True):
            same = np.array_equal(on[blocks[(x, y)]], off[blocks[(x, y)]])
            if key is None:
                plain += 1
                if not same:
                    failures.append(f"{frame_id}: tile ({x}, {y}) has no blend key but changes with blending on")
            else:
                # A keyed tile may still match: beach 2 and 79 (desert 13 and 14) share one texture.
                keyed += 1
                changed += not same
        if not plain or not changed:
            failures.append(f"{frame_id}: {plain} plain and {changed} changed keyed tiles, need both")
        shown.append(f"{frame_id} {plain} plain/{changed} of {keyed} keyed changed")
    return failures, ", ".join(shown)


def _border_seam_residues(frame_id: str, blend: bool = True) -> list[tuple[float, tuple[int, int], tuple[int, int]]]:
    """Overhead: (residue, tile, neighbour) for every edge-adjacent pair wholly in the crop where the
    neighbour's terrain is the only one bleeding into the tile and neither is layered. The residue is
    the mean summed-RGB difference between the tile's pixel line along that edge and the neighbour's
    own texture on the same line (TASK-283). Measured against the texture, not the neighbour's pixels,
    since a pair straddling the texture's wrap point steps 20-30 with no blending involved."""
    img = _border_render(frame_id, blend, "flat").astype(np.int64)
    scenario = _border_scene(_BORDER_FRAMES[frame_id][0])[0]
    blocks = _border_tile_blocks(frame_id, "flat")
    xs, ys = (np.array(v) for v in zip(*blocks, strict=True))
    with _layers_cleared(scenario, frame_id in _BORDER_NO_LAYERS):
        tids = render_paint.tile_field_mirror(scenario, "terrain_id").reshape(-1)
        layer_ids = render_paint.tile_field_mirror(scenario, "layer").reshape(-1)
        keys = dict(zip(blocks, render_paint._blend_keys(scenario, xs, ys), strict=True))
    width = scenario.map_manager.map_width
    tp = BORDER_TILE_PX
    edge_px = {(1, 0): np.s_[:, -1], (-1, 0): np.s_[:, 0], (0, 1): np.s_[-1, :], (0, -1): np.s_[0, :]}

    out = []
    for (x, y), key in keys.items():
        if key is None or key[1] >= 0 or len({e[:2] for e in key[2]}) != 1 or key[2][0][1] >= 0:
            continue
        n_tid = key[2][0][0]
        for (dx, dy), line in edge_px.items():
            n = (x + dx, y + dy)
            n_layer = int(layer_ids[n[1] * width + n[0]])
            if n not in blocks or int(tids[n[1] * width + n[0]]) != n_tid or n_layer not in (-1, n_tid):
                continue
            texture = asset_source.terrain_texture_at(n_tid, asset_source.terrain_texture_size(tp))
            ox, oy = render_paint._crop_offset(x, y, texture.shape[0], tp)
            own = img[blocks[(x, y)]][line].sum(axis=-1)
            pure = texture[oy : oy + tp, ox : ox + tp].astype(np.int64)[line].sum(axis=-1)
            out.append((float(np.abs(own - pure).mean()), (x, y), n))
    return out


# Alpha 0 composes to the neighbour's exact pixel. Unfaded blendomatic edges measured up to 28.8
# on these maps, blend-off's plain cell edges 160-351.
BORDER_SEAM_RESIDUE_MAX = 0.0


def _edge_line_composed(own_tid: int, key, line, offset: tuple[int, int], texel_line) -> np.ndarray:
    """One edge line's summed RGB as terrain_blend._compose's influence steps make it, with `key`'s
    masks read on `line` but every texture read on `texel_line` of the crop at `offset`."""
    size = asset_source.terrain_texture_size(BORDER_TILE_PX)
    ox, oy = offset
    tp = BORDER_TILE_PX

    def texels(tid: int, layer: int = -1) -> np.ndarray:
        tex = asset_source.terrain_texture_at(tid, size) if layer < 0 else terrain_blend.layered_texture_at(tid, layer, size)
        return tex[oy : oy + tp, ox : ox + tp][texel_line].astype(np.int64)

    out = texels(own_tid)
    for n_tid, n_layer, mode, tile in key[2] if key else ():
        alpha = asset_source.get_blend_mask(mode, tile, tp)[line].astype(np.int64)[:, None]
        out = (out * alpha + texels(n_tid, n_layer) * (128 - alpha) + 64) >> 7
    return out.sum(axis=-1)


def _same_terrain_seam_steps(frame_id: str) -> list[tuple[float, int, tuple[int, int], tuple[int, int]]]:
    """Overhead: (step, allowance, tile, neighbour) for every edge-adjacent pair wholly in the crop of
    one terrain, neither layered, at least one blended (TASK-284). The step is the mean summed-RGB
    difference between the neighbour's shared-edge line composed with its own masks and composed with
    the tile's masks on the tile's side of that edge, both on the neighbour's texels, so the
    textures' own contrast cancels and only the masks' disagreement is left. The allowance is the
    compose rounding, 1 per channel per influence entry of the side with more."""
    scenario = _border_scene(_BORDER_FRAMES[frame_id][0])[0]
    blocks = _border_tile_blocks(frame_id, "flat")
    xs, ys = (np.array(v) for v in zip(*blocks, strict=True))
    with _layers_cleared(scenario, frame_id in _BORDER_NO_LAYERS):
        tids = render_paint.tile_field_mirror(scenario, "terrain_id").reshape(-1)
        layer_ids = render_paint.tile_field_mirror(scenario, "layer").reshape(-1)
        keys = dict(zip(blocks, render_paint._blend_keys(scenario, xs, ys), strict=True))
    width = scenario.map_manager.map_width
    size = asset_source.terrain_texture_size(BORDER_TILE_PX)

    def plain_layer(t: tuple[int, int], tid: int) -> bool:
        return int(layer_ids[t[1] * width + t[0]]) in (-1, tid)

    out = []
    for (x, y), key in keys.items():
        tid = int(tids[y * width + x])
        if not plain_layer((x, y), tid):
            continue
        for dx, dy in ((1, 0), (0, 1)):
            n = (x + dx, y + dy)
            if n not in blocks or int(tids[n[1] * width + n[0]]) != tid or not plain_layer(n, tid):
                continue
            if key is None and keys[n] is None:
                continue
            line, n_line = (np.s_[:, -1], np.s_[:, 0]) if dx else (np.s_[-1, :], np.s_[0, :])
            offset = render_paint._crop_offset(*n, size, BORDER_TILE_PX)
            own = _edge_line_composed(tid, keys[n], n_line, offset, n_line)
            theirs = _edge_line_composed(tid, key, line, offset, n_line)
            allowance = 3 * max(len(k[2]) if k else 0 for k in (key, keys[n]))
            out.append((float(np.abs(own - theirs).mean()), allowance, (x, y), n))
    return out


def _over_allowance(steps, step_max: float | None = None) -> tuple | None:
    """The pair furthest over its allowance (`step_max`, or its own rounding allowance), or None when
    every pair is within it; the pair comes back with the allowance it was held to."""
    held = [(s[0], s[1] if step_max is None else step_max, *s[2:]) for s in steps]
    worst = max(held, key=lambda s: s[0] - s[1], default=None)
    return worst if worst is not None and worst[0] > worst[1] else None


_BORDER_SEAM_FRAMES = ("river", "island_overhead", "island_shore_overhead", "patch")
# An atlas cell keeps a little of its own ground at a bleeding edge, and two cells step where they
# meet (land-on-land captures carry that step). Measured maxima 12.6 and 26.3 summed RGB. These catch
# only a gross mask error: a wrong edge phase stays inside them (measured 22.2 and 28.9 at most).
BORDER_ATLAS_RESIDUE_MAX = 14.0
BORDER_ATLAS_SEAM_STEP_MAX = 28.0


def _border_seam_failures(masks: str, residue_max: float, step_max: float | None) -> list[str]:
    """Both seam bounds over _BORDER_SEAM_FRAMES on the masks now in use, their maxima printed.
    `step_max` None holds a same-terrain pair to its compose rounding."""
    failures, seams_shown, same_shown = [], [], []
    for frame_id in _BORDER_SEAM_FRAMES:
        residues = _border_seam_residues(frame_id)
        worst = max(residues, default=None)
        if not residues:
            failures.append(f"{frame_id}: no single-neighbour bleeding edge to measure")
        elif worst[0] > residue_max:
            failures.append(
                f"{frame_id} ({masks}): tile {worst[1]}'s edge toward {worst[2]} keeps {worst[0]:.1f} summed RGB of "
                f"its own ground, over {residue_max}"
            )
        seams_shown.append(f"{frame_id} {len(residues)} edges, max {worst[0] if worst else 0:.1f}")
        steps = _same_terrain_seam_steps(frame_id)
        if not steps:
            failures.append(f"{frame_id}: no blended same-terrain pair to measure")
        elif over := _over_allowance(steps, step_max):
            step, allowance, tile, n = over
            failures.append(
                f"{frame_id} ({masks}): same-terrain tiles {tile} and {n} disagree by {step:.1f} summed RGB along "
                f"their shared edge, over the allowance of {allowance}"
            )
        same_shown.append(f"{frame_id} {len(steps)} pairs, max {max((s[0] for s in steps), default=0):.1f}")
    print(f"bleeding-edge residue (overhead, {masks}): {', '.join(seams_shown)}")
    print(f"same-terrain seams, mask-isolated (overhead, {masks}): {', '.join(same_shown)}")
    return failures


def _border_reach(name: str, clean: dict, failures: list[str]) -> tuple[dict, dict]:
    """One inject's (changed px, largest component) per frame it touched against `clean`, printed,
    and its per-frame masks; a frame of its own it misses or another frame it reaches is a failure.
    Its own: BORDER_LAYER_INJECTS' frames for a layer inject, the pinned maps' blended frames for a bounded one
    (one-tile-plain), else every blended frame."""
    injected = _border_frame_images(name)
    if name in BORDER_LAYER_INJECTS:
        own = BORDER_LAYER_INJECTS[name]
    else:
        own = _BORDER_BLENDED if BORDER_INJECTS.get(name) else (*_BORDER_BLENDED, *_BORDER_LAYER_FRAMES, *_BORDER_TIE_FRAMES)
    touched, masks = {}, {}
    for frame_id in _BORDER_FRAMES:
        masks[frame_id] = mask = rp.changed_pixels(clean[frame_id], injected[frame_id])
        if changed := int(np.count_nonzero(mask)):
            touched[frame_id] = (changed, rp.largest_component_px(mask))
    if missed := [fid for fid in own if fid not in touched]:
        failures.append(f"inject {name}: changed nothing in {', '.join(missed)}")
    if stray := sorted(set(touched) - set(own)):
        failures.append(f"inject {name}: reached {', '.join(stray)}, outside its own frames")
    shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
    print(f"reach: {name} -> {shown or 'nothing'}")
    return touched, masks


def _check_ground_borders() -> None:
    """--check for ground_borders, on the atlas masks: spec coupling, frame band, blending engaged,
    the spread checks' priority orders, interior tiles unchanged (overhead, per tile), every
    single-neighbour bleeding edge the neighbour's and same-terrain neighbours' masks agreeing along
    their shared edge, both within the atlas's own step (overhead), each inject's reach (printed),
    neither a plain-cells frame nor the specificity frame reached by any inject, every inject
    reaching exactly its own frames (_border_reach()), one-tile-plain bounded to one tile's area per
    style under blend-off's delta, each one-tile-plain pin still an unlayered keyed tile contrasting with an
    outranking neighbour, and cell-shift breaking both atlas seam bounds. Then, with the atlases
    switched off, the blendomatic masks: both seam bounds at zero and rounding, seam-conform-off
    breaking the same-terrain bound and edge-residue the residue bound."""
    reason = _border_prerequisites()
    if reason:
        raise SystemExit(f"ground_borders: {reason}")
    failures: list[str] = []
    spec = _ground_borders_spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    prio = {tid: e.priority for tid, e in terrain_blend.BLEND_TABLE.items()}
    for high, low in _BORDER_PRIORITY_ORDERS:
        if not prio[high] > prio[low]:
            failures.append(f"terrain {high} no longer outranks {low}, so a spread check's expected answer moved")

    clean = _border_frame_images(None)
    for frame in spec.frames:
        try:
            scaled, _factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))
    interior, interior_shown = _border_interior_failures()
    failures += interior
    print(f"interior (overhead tiles): {interior_shown}")
    failures += _border_seam_failures("atlas", BORDER_ATLAS_RESIDUE_MAX, BORDER_ATLAS_SEAM_STEP_MAX)

    # One tile's own pixels per style: a 64 px square overhead, a 1024 px diamond angled.
    tile_area = {"flat": BORDER_TILE_PX**2, "stepped": len(ig.diamond_indices(BORDER_TILE_PX)[0])}
    one_tile = {
        fid: rp.LocalizedBound(max_changed_fraction=0.02, max_component_px=tile_area[style])
        for fid, (_m, style, *_rest) in _BORDER_FRAMES.items()
    }
    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name, bound in BORDER_INJECTS.items():
        reach[name], masks = _border_reach(name, clean, failures)
        if bound:
            for frame_id in _BORDER_BLENDED:
                failures += one_tile[frame_id].failures(masks[frame_id], f"inject {name} on {frame_id}")
    pins_shown = []
    for map_key, (px, py) in _ONE_TILE_PLAIN.items():
        scenario = _border_scene(map_key)[0]
        key = render_paint._blend_keys(scenario, np.array([px]), np.array([py]))[0]
        if key is None or key[1] >= 0 or not key[2]:
            failures.append(f"one-tile-plain: {map_key} pin {(px, py)} is no longer an unlayered keyed tile")
        contrast, neighbour = _one_tile_contrast(map_key, (px, py))
        if contrast < BORDER_ONE_TILE_CONTRAST_MIN:
            failures.append(
                f"one-tile-plain: {map_key} pin {(px, py)} contrasts {contrast:.0f} with its strongest outranking "
                f"neighbour {neighbour}, under {BORDER_ONE_TILE_CONTRAST_MIN:.0f}"
            )
        tid = scenario.map_manager.terrain[py * scenario.map_manager.map_width + px].terrain_id
        pins_shown.append(f"{map_key} {(px, py)} terrain {tid}, neighbour {neighbour} contrast {contrast:.0f}")
    print(f"one-tile-plain tiles: {'; '.join(pins_shown)}")

    def shown_over(broken: dict) -> str:
        return ", ".join(f"{fid} {over[0]:.1f}" if over else f"{fid} within" for fid, over in broken.items())

    def worst_residue() -> dict[str, float]:
        return {fid: max(_border_seam_residues(fid), default=(0.0,))[0] for fid in _BORDER_SEAM_FRAMES}

    # A wrong atlas cell must break both atlas bounds, or they would pass any mask.
    with _BorderInject("cell-shift"):
        broken = {
            fid: _over_allowance(_same_terrain_seam_steps(fid), BORDER_ATLAS_SEAM_STEP_MAX)
            for fid in _BORDER_SEAM_FRAMES
        }
        residue = worst_residue()
    if not any(broken.values()):
        failures.append(f"inject cell-shift: every same-terrain seam stays within {BORDER_ATLAS_SEAM_STEP_MAX}")
    if not any(r > BORDER_ATLAS_RESIDUE_MAX for r in residue.values()):
        failures.append(f"inject cell-shift: no bleeding edge keeps more than {BORDER_ATLAS_RESIDUE_MAX}")
    print(f"cell-shift, worst same-terrain seam over the atlas allowance: {shown_over(broken)}")
    print(f"cell-shift, worst bleeding-edge residue: {', '.join(f'{f} {r:.1f}' for f, r in residue.items())}")

    # The blendomatic masks a setup without the atlases draws: exact bounds, each with its own inject.
    with _blendomatic_blends():
        failures += _border_seam_failures("blendomatic", BORDER_SEAM_RESIDUE_MAX, None)
        fallback_clean = _border_frame_images(None)
        for name in BORDER_FALLBACK_INJECTS:
            _border_reach(name, fallback_clean, failures)
        with _BorderInject("seam-conform-off"):
            broken = {fid: _over_allowance(_same_terrain_seam_steps(fid)) for fid in _BORDER_SEAM_FRAMES}
        if not any(broken.values()):
            failures.append("inject seam-conform-off: every same-terrain seam stays within its rounding allowance")
        print(f"seam-conform-off, worst same-terrain seam over its allowance: {shown_over(broken)}")
        with _BorderInject("edge-residue"):
            residue = worst_residue()
        if not any(r > BORDER_SEAM_RESIDUE_MAX for r in residue.values()):
            failures.append(f"inject edge-residue: no bleeding edge keeps more than {BORDER_SEAM_RESIDUE_MAX}")
        print(f"edge-residue, worst bleeding-edge residue: {', '.join(f'{f} {r:.1f}' for f, r in residue.items())}")

    coarse = reach[BORDER_COARSE_INJECT]
    for name, bound in BORDER_INJECTS.items():
        if bound is None:
            continue
        for frame_id, (_px, comp) in sorted(reach[name].items()):
            if frame_id in coarse and comp >= coarse[frame_id][1]:
                failures.append(
                    f"inject {name} on {frame_id}: largest delta {comp} px is not under the coarse "
                    f"inject's {coarse[frame_id][1]} px there, so the two no longer differ in size"
                )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: ground_borders frames couple to its checks and land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px; "
        f"unkeyed overhead tiles are unchanged by blending; bleeding edges and same-terrain seams stay within "
        f"the atlas's own step, and cell-shift breaks both bounds; all {len(BORDER_INJECTS)} injects bite their "
        f"own frames (layer-base-rank the layered ones, layer-tie-hard those holding ties, layer-order-raw "
        f"those drawing two layered sources of one terrain, one-tile-plain its "
        f"pinned maps) and none reaches "
        f"{_BORDER_SPECIFICITY} or a "
        f"plain-cells frame; one-tile-plain stays within one tile's area and each pin contrasts at least "
        f"{BORDER_ONE_TILE_CONTRAST_MIN:.0f} with an outranking neighbour; on the blendomatic masks every "
        f"bleeding edge is wholly the neighbour's and same-terrain neighbours agree within rounding, and "
        f"seam-conform-off and edge-residue each break their own bound"
    )


# ------------------------------------------------------------ garrison_flags
#
# TASK-264 (GH #203): a garrisoned host draws the game's garrison flag. Every
# frame is one pair of twins from tools/gen_garrison_flags_scenario.py's scene,
# the same build() that writes build/garrison_flags/ for the in-game check:
# the garrisoned twin on the left, its empty twin on the right, on flat grass
# or water, Stepped, Show Garrisoned off (the app's default), through a fresh
# IsoChunkCache at the scene's own 64 px tiles.

# frame id -> (player, host const). P1 Franks, P2 Japanese, P3 Persians, Castle Age.
_GARRISON_FRAMES = {
    "pair_1": (1, 109), "pair_2": (2, 109), "pair_3": (3, 109), "pair_4": (1, 82), "pair_5": (2, 82),
    "pair_6": (3, 79), "pair_7": (1, 45), "pair_8": (2, 655),
}
_GARRISON_SPECIFICITY = "pair_8"  # Mosque: no garrison graphic, so no flag can appear
_GARRISON_LOCALIZED_HOST = 79  # the Watch Tower, in pair_6 only
_GARRISON_PAD_PX = 12
GARRISON_TILE_PX = 64
_GARRISON_SCENE: dict[str, object] = {}


def _garrison_scene() -> dict[str, object]:
    """{loaded, placed}: the scenario tool's own build(), once per process."""
    if not _GARRISON_SCENE:
        import gen_garrison_flags_scenario as scene

        loaded, _options, _units, placed = scene.build()
        _GARRISON_SCENE.update(loaded=loaded, placed=placed)
    return _GARRISON_SCENE


def _garrison_pair(frame_id: str) -> list[tuple[object, object | None]]:
    """[(host, occupant or None)] of one frame, the garrisoned twin first."""
    player, const = _GARRISON_FRAMES[frame_id]
    placed = _garrison_scene()["placed"]
    return [(host, occ) for twin, host, occ in placed if (twin.player, twin.const) == (player, const)]


@contextmanager
def _garrison_kept(frame_id: str | None):
    """The scene with only `frame_id`'s pair and its occupants left in it (None keeps all)."""
    loaded = _garrison_scene()["loaded"]
    lists = loaded.unit_manager.units
    saved = [list(units) for units in lists]
    if frame_id is not None:
        keep = {id(u) for pair in _garrison_pair(frame_id) for u in pair if u is not None}
        for units in lists:
            units[:] = [u for u in units if id(u) in keep]
    loaded.unit_gen += 1
    try:
        yield loaded
    finally:
        for units, before in zip(lists, saved, strict=True):
            units[:] = before
        loaded.unit_gen += 1


@contextmanager
def _garrison_flags_patched(wrap):
    """unit_sprites.garrison_flag_pieces_for() wrapped for the run (None: as shipped)."""
    from descape import unit_sprites

    real = unit_sprites.garrison_flag_pieces_for
    if wrap is not None:
        unit_sprites.garrison_flag_pieces_for = wrap(real)
    try:
        yield
    finally:
        unit_sprites.garrison_flag_pieces_for = real


def _zero_offsets(real):
    """COARSE. Every flag at its host's anchor, (0, 0), as if the .dat offsets were dropped."""
    from dataclasses import replace

    def pieces(unit_const, team_index, half_w, art=None):
        return [replace(p, dx=0, dy=0) for p in real(unit_const, team_index, half_w, art)]
    return pieces


def _one_untinted(real):
    """LOCALIZED. The Watch Tower's flag alone drawn in no team colour (GAIA's untinted art)."""
    def pieces(unit_const, team_index, half_w, art=None):
        return real(unit_const, 0 if unit_const == _GARRISON_LOCALIZED_HOST else team_index, half_w, art)
    return pieces


def _no_flags(_real):
    """Not a reviewer run: --check's flag-free reference, to measure where flags paint."""
    return lambda *_args, **_kwargs: []


GARRISON_INJECTS = {"zero-offsets": _zero_offsets, "one-untinted": _one_untinted}
GARRISON_COARSE_INJECT = "zero-offsets"
# Measured 2026-10-22: one-untinted changes 171 px of pair_6's 230x189 (0.39%), one component;
# zero-offsets changes 728 px there, 364 in its largest.
GARRISON_LOCALIZED_BOUND = rp.LocalizedBound(max_changed_fraction=0.008, max_component_px=250)
# Summed |dRGB| per changed px one-untinted must reach, so its flag reads as off-colour.
GARRISON_MIN_COLOUR_SHIFT = 60


def _garrison_cache(loaded):
    """A fresh Stepped cache over the scene, Show Garrisoned off as the app ships."""
    from descape.render_cache import IsoChunkCache
    from descape.unit_filter import UnitFilter

    elevations, proj = render_iso.elevations_and_proj(loaded)
    return IsoChunkCache(loaded, elevations, proj, GARRISON_TILE_PX, unit_filter=UnitFilter(show_garrisoned=False), sprites=True)


def _garrison_ink_box(cache, units) -> tuple[int, int, int, int]:
    """Level-0 bbox of every sprite piece `units` paint, flags included."""
    loaded = cache.scenario
    boxes = []
    for unit in units:
        player = next(p for p, us in enumerate(loaded.unit_manager.units) if any(u is unit for u in us))
        for draw, px, py in render_sprites.unit_sprite_draws_at(loaded, cache.proj, cache.elevations, None, player, unit):
            h, w = draw.rgba.shape[:2]
            boxes.append((px - draw.hotspot_x, py - draw.hotspot_y, px - draw.hotspot_x + w, py - draw.hotspot_y + h))
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _garrison_boxes() -> dict[str, tuple[int, int, int, int]]:
    """Each frame's crop: its pair's clean ink plus a pad, measured once."""
    if "boxes" not in _GARRISON_SCENE:
        with _garrison_kept(None) as loaded:
            cache = _garrison_cache(loaded)
            boxes = {}
            for frame_id in _GARRISON_FRAMES:
                x0, y0, x1, y1 = _garrison_ink_box(cache, [host for host, _occ in _garrison_pair(frame_id)])
                pad = _GARRISON_PAD_PX
                boxes[frame_id] = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        _GARRISON_SCENE["boxes"] = boxes
    return _GARRISON_SCENE["boxes"]


def _garrison_frame_images(inject: str | None, wrap=None, frame_id: str | None = None) -> dict[str, np.ndarray]:
    """Every garrison_flags frame at 1:1 under `inject` (or a raw `wrap`); with
    `frame_id`, that frame alone, rendered from a scene holding only its pair."""
    from descape import unit_sprites

    boxes = _garrison_boxes()
    wrap = GARRISON_INJECTS[inject] if inject else wrap
    with _garrison_flags_patched(wrap), _garrison_kept(frame_id) as loaded:
        unit_sprites._scaled_cache.clear()
        unit_sprites.clear_slice_cache()
        cache = _garrison_cache(loaded)
        frames = [frame_id] if frame_id else list(_GARRISON_FRAMES)
        return {fid: cache.render_rect(*boxes[fid], mip=0).copy() for fid in frames}


def _garrison_foot_fractions(frame_id: str, wrap=None) -> list[float]:
    """Per flag on the frame's garrisoned twin, where its pole's foot sits down
    the host's own body ink: 0 its top row, 1 its bottom row. The place checks'
    UPPER / LOWER is this against 0.5; the lowest foot answers for a host with two."""
    from descape import unit_sprites

    loaded = _garrison_scene()["loaded"]
    (host, _occupant), _empty = _garrison_pair(frame_id)
    player = next(p for p, us in enumerate(loaded.unit_manager.units) if any(u is host for u in us))
    half_w = GARRISON_TILE_PX // 2
    art = render_units.player_art_for(loaded, player)
    team = loaded.team_indices[player]
    body = unit_sprites.sprite_pieces_for(host.unit_const, render_units.stored_rotation(player, host), team, half_w, art=art)
    tops, bottoms = [], []
    for p in body:
        ys = np.nonzero((p.draw.rgba[..., 3] > 0).any(axis=1))[0]
        tops.append(p.dy - p.draw.hotspot_y + int(ys[0]))
        bottoms.append(p.dy - p.draw.hotspot_y + int(ys[-1]) + 1)
    top, bottom = min(tops), max(bottoms)
    with _garrison_flags_patched(wrap):
        flags = unit_sprites.garrison_flag_pieces_for(host.unit_const, team, half_w, art)
    return [(f.dy - top) / (bottom - top) for f in flags]


def _garrison_flags_spec() -> rp.PackSpec:
    """TASK-264's garrison flags (GH #203): eight pairs of a building and its
    twin, the left one holding a unit. Seven hosts draw a flag; the Mosque
    pair can draw none. zero-offsets is the place checks' matching inject,
    one-untinted (the Watch Tower's flag in no team colour) the tint check's."""
    frames = tuple(
        rp.Frame(fid, f"{fid}.png", "raw", caption="Two copies of one building, on open ground or water.")
        for fid in _GARRISON_FRAMES
    )

    def place(n: int) -> rp.Check:
        return rp.Check(
            id=f"place_{n}",
            question=(
                f"Frame pair_{n} shows two copies of the same building, a left one and a right one. First, in your "
                "own words, describe every difference you can see between the two copies.\n\n"
                "Then the closed question. If one copy carries a small pennant on a thin pole that the other copy "
                "lacks, look at where that pole's foot (its lowest point) touches the building. Measure it against "
                "that building's own height, from the highest to the lowest pixel of the building itself, not "
                "counting the pennant: is the foot in the upper half of that height (UPPER) or the lower half "
                "(LOWER)? If the copy carries two such pennants, answer for the lower foot. Answer NONE if neither "
                "copy carries a pennant the other lacks."
            ),
            frames=(f"pair_{n}",),
            answers=("UPPER", "LOWER", "NONE", "CANNOT-TELL"),
        )

    tint = rp.Check(
        id="tint",
        question=(
            "Look at every frame. In each, the buildings carry patches of one team colour (blue, red or green). "
            "First, for each frame where one copy carries a small pennant that the other lacks, describe the "
            "pennant's colours.\n\n"
            "Then the closed question. Is every such pennant's coloured cloth in the same team colour as the "
            "patches on its own building (ALL-SAME), or is at least one pennant clearly not in its building's team "
            "colour, for example plain white, grey or another team's colour (SOME-DIFFERENT)? Answer NONE if no "
            "frame shows such a pennant."
        ),
        frames=tuple(_GARRISON_FRAMES),
        answers=("ALL-SAME", "SOME-DIFFERENT", "NONE", "CANNOT-TELL"),
    )
    return rp.PackSpec(
        id="garrison_flags",
        title="Building pairs review",
        frames=frames,
        checks=(*(place(n) for n in range(1, len(_GARRISON_FRAMES) + 1)), tint),
        preamble=(
            "These are offscreen renders from an isometric map editor for a strategy game. Each frame is a crop, "
            "enlarged by a whole-number factor with no smoothing, of two copies of one building standing side by "
            "side. Judge only what you can actually see."
        ),
        injects=tuple(GARRISON_INJECTS),
    )


def _garrison_prerequisites() -> str | None:
    """Why the garrison_flags pack cannot render here, or None."""
    if asset_source.get_install_path() is None:
        return "no AoE2:DE install visible (set AOE2DE_INSTALL_PATH)"
    if not (ROOT / "examples" / "blank_map.aoe2scenario").is_file():
        return "examples/blank_map.aoe2scenario is missing"
    return None


def _check_garrison_flags() -> None:
    """--check for garrison_flags: spec coupling and frame band; each crop holds
    its own pair and nothing else; flags paint on every frame but the
    specificity one; every clean foot is UPPER and every zero-offsets foot
    LOWER (the place checks' discriminator, measured); each inject's reach,
    with one-untinted inside its bound, on pair_6 alone, under the coarse
    inject there, and a visible colour shift."""
    if reason := _garrison_prerequisites():
        raise SystemExit(f"garrison_flags: {reason}")
    failures: list[str] = []
    spec = PACKS["garrison_flags"]()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")

    clean = _garrison_frame_images(None)
    bare = _garrison_frame_images(None, wrap=_no_flags)
    for frame_id, img in clean.items():
        try:
            scaled, _factor = rp.frame_to_band(img)
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame_id)
        except rp.PackError as exc:
            failures.append(str(exc))
        alone = _garrison_frame_images(None, frame_id=frame_id)[frame_id]
        if not np.array_equal(img, alone):
            failures.append(f"{frame_id}: {int(np.count_nonzero(rp.changed_pixels(img, alone)))} px come from another pair")
        flag_px = int(np.count_nonzero(rp.changed_pixels(img, bare[frame_id])))
        if (flag_px > 0) == (frame_id == _GARRISON_SPECIFICITY):
            failures.append(f"{frame_id}: flags paint {flag_px} px")
        print(f"flag ink: {frame_id} {flag_px}px")

    for frame_id in _GARRISON_FRAMES:
        if frame_id == _GARRISON_SPECIFICITY:
            continue
        for label, wrap, upper in (("clean", None, True), (GARRISON_COARSE_INJECT, _zero_offsets, False)):
            fractions = _garrison_foot_fractions(frame_id, wrap)
            lowest = max(fractions)
            print(f"feet: {frame_id} {label} {', '.join(f'{f:.2f}' for f in fractions)}")
            if (lowest < 0.5) != upper:
                failures.append(f"{frame_id} {label}: lowest foot at {lowest:.2f}, not {'UPPER' if upper else 'LOWER'}")

    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name in GARRISON_INJECTS:
        injected = _garrison_frame_images(name)
        touched: dict[str, tuple[int, int]] = {}
        for frame_id in _GARRISON_FRAMES:
            mask = rp.changed_pixels(clean[frame_id], injected[frame_id])
            if np.any(mask):
                touched[frame_id] = (int(np.count_nonzero(mask)), rp.largest_component_px(mask))
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
        if _GARRISON_SPECIFICITY in touched:
            failures.append(f"inject {name} reaches the specificity frame {_GARRISON_SPECIFICITY}")
    flagged = set(_GARRISON_FRAMES) - {_GARRISON_SPECIFICITY}
    if set(reach[GARRISON_COARSE_INJECT]) != flagged:
        failures.append(f"zero-offsets touches {sorted(reach[GARRISON_COARSE_INJECT])}, not every flagged frame")
    if set(reach["one-untinted"]) != {"pair_6"}:
        failures.append(f"one-untinted touches {sorted(reach['one-untinted'])}, not pair_6 alone")
    else:
        injected = _garrison_frame_images("one-untinted")["pair_6"]
        mask = rp.changed_pixels(clean["pair_6"], injected)
        failures += GARRISON_LOCALIZED_BOUND.failures(mask, "inject one-untinted on pair_6")
        if reach["one-untinted"]["pair_6"][1] >= reach[GARRISON_COARSE_INJECT]["pair_6"][1]:
            failures.append("one-untinted's largest delta on pair_6 is not under zero-offsets' there")
        shift = float(np.abs(clean["pair_6"][mask].astype(int) - injected[mask].astype(int)).sum(axis=1).mean())
        print(f"one-untinted colour shift: mean |dRGB| {shift:.0f} over {int(np.count_nonzero(mask))} px")
        if shift < GARRISON_MIN_COLOUR_SHIFT:
            failures.append(f"one-untinted shifts the tower flag's colour by only {shift:.0f}, under {GARRISON_MIN_COLOUR_SHIFT}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: garrison_flags frames couple to its checks and land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px, each "
        f"crop holds only its pair, flags paint on every frame but {_GARRISON_SPECIFICITY}, every clean foot is UPPER "
        f"and every zero-offsets foot LOWER, and both injects reach only their own frames"
    )


# ---------------------------------------------------------- particle_doodads
#
# TASK-454 (GH #256): Smoke and Flames 1-4 draw their particle effects, with
# Butterfly and Seagulls as the untouched controls. A synthetic flat scene, not
# old-allies-final-v2: most of that map's placements sit inside ruined buildings,
# so a real-map crop hides the very base and silhouette the checks ask about
# (measured 2026-10-31: its two Smokes keep 43% and 5% of their ink visible).
# Every object stands on one sand tile in plain grass, so the tile is the
# reference a base check needs. Drawn with the blendomatic masks, the path a
# setup without DE's atlases takes: the atlas masks fade a lone tile out whole. A fresh Stepped IsoChunkCache at 64 px tiles.

_PARTICLE_SMOKE = 1308
_PARTICLE_FIRES = (1333, 1334, 1335, 1336)  # small, medium, large, large mirrored
_PARTICLE_CONTROLS = (1609, 303)  # a butterfly and the seagulls
_PARTICLE_TILE_PX = 64
_PARTICLE_GRASS, _PARTICLE_SAND = 0, 14  # GRASS_1, DESERT_SAND
_FIRE_BOX = (-48, -116, 48, 36)  # 1:1 px around the first spot's anchor, room for `raised`
# frame id -> (spots left to right, 2 tiles apart, None for bare sand; crop around the first).
# spot_1's left spot is the empty ruler tile; its crop has room for `double-plume`.
_PARTICLE_FRAMES = {
    "spot_1": ((None, _PARTICLE_SMOKE), (-48, -136, 224, 96)),
    "spot_2": ((1333,), (-48, -76, 48, 36)),  # tighter: the small fire needs the enlargement
    "spot_3": ((1334,), _FIRE_BOX),
    "spot_4": ((1335,), _FIRE_BOX),
    "spot_5": ((1336,), _FIRE_BOX),
    "row_1": ((1333, 1334, 1335), (-48, -116, 304, 36)),
    "row_2": ((1335, 1336), (-48, -116, 176, 36)),
    "spot_6": ((_PARTICLE_CONTROLS[0],), (-96, -64, 96, 64)),
    "spot_7": ((_PARTICLE_CONTROLS[1],), (-96, -64, 96, 64)),
    "spot_8": ((None,), _FIRE_BOX),
}
_PARTICLE_SPECIFICITY = "spot_8"
_PARTICLE_SCENE: dict[str, object] = {}
# Canvas px up the screen: a fire's foot clears the tile's upper tip, Smoke's comes back inside the tile.
PARTICLE_FIRE_RAISE_PX, PARTICLE_SMOKE_RAISE_PX = 48, 32


def _doubled_plume(table: dict) -> None:
    """COARSE. Smoke at twice its own art_scale."""
    table[_PARTICLE_SMOKE] = {**table[_PARTICLE_SMOKE], "art_scale": 2 * table[_PARTICLE_SMOKE]["art_scale"]}


def _drawn_as_marks(table: dict) -> None:
    """COARSE. All seven consts back to no table entry: the render before GH #256 for the five, marks for the controls too."""
    for const in (_PARTICLE_SMOKE, *_PARTICLE_FIRES, *_PARTICLE_CONTROLS):
        del table[const]


def _swapped_sizes(table: dict) -> None:
    """The small and medium fires trade art, so the size order breaks and the large pair stays."""
    table[1333], table[1334] = table[1334], table[1333]


def _raised(table: dict) -> None:
    """Smoke and all four fires lifted up the screen: a body offset, which is native px into the hotspot."""
    from descape import unit_sprites

    for const in (_PARTICLE_SMOKE, *_PARTICLE_FIRES):
        lift = PARTICLE_SMOKE_RAISE_PX if const == _PARTICLE_SMOKE else PARTICLE_FIRE_RAISE_PX
        scale = unit_sprites.sprite_scale(_PARTICLE_TILE_PX // 2) * table[const]["art_scale"]
        table[const] = {**table[const], "dy": -round(lift / scale)}


def _no_table_change(_table: dict) -> None:
    pass


PARTICLE_INJECTS = {
    "unflipped": _no_table_change,  # LOCALIZED: FLAME4 alone drops FlipH, see _particle_patched()
    "double-plume": _doubled_plume,
    "marks": _drawn_as_marks,
    "swapped-sizes": _swapped_sizes,
    "raised": _raised,
}
PARTICLE_COARSE_INJECT = "double-plume"
# The frames each inject must reach, no more and no fewer.
PARTICLE_REACH = {
    "unflipped": {"spot_5", "row_2"},
    "double-plume": {"spot_1"},
    "marks": set(_PARTICLE_FRAMES) - {_PARTICLE_SPECIFICITY},
    "swapped-sizes": {"spot_2", "spot_3", "row_1"},
    "raised": set(_PARTICLE_FRAMES) - {_PARTICLE_SPECIFICITY, "spot_6", "spot_7"},
}
# Measured 2026-10-31: unflipped changes 734 px of spot_5 and row_2, 723 in its largest component.
PARTICLE_LOCALIZED_BOUND = rp.LocalizedBound(max_changed_fraction=0.08, max_component_px=800)


@contextmanager
def _particle_patched(inject: str | None):
    """The run's table and FLAME4 flip, with every sprite cache dropped on both sides."""
    from descape import particle_art, unit_sprites

    real_table, real_frame = unit_sprites.graphic_map, particle_art.native_frame
    if inject is not None:
        table = dict(real_table())
        PARTICLE_INJECTS[inject](table)
        unit_sprites.graphic_map = lambda: table
    if inject == "unflipped":
        def unflipped(effect_name: str, index: int):
            frame = real_frame(effect_name, index)
            if effect_name != "fire_large_right" or frame is None:
                return frame
            rgba, player, hotspot_x, hotspot_y = frame
            return np.ascontiguousarray(np.fliplr(rgba)), player, rgba.shape[1] - hotspot_x, hotspot_y

        particle_art.native_frame = unflipped
    unit_sprites.clear_caches()
    try:
        yield
    finally:
        unit_sprites.graphic_map, particle_art.native_frame = real_table, real_frame
        unit_sprites.clear_caches()


def _particle_scene() -> dict[str, object]:
    """{loaded, elevations, proj, anchors}: the flat scene once per process. anchors maps a frame id
    to the canvas px of each spot's tile centre, left to right."""
    if _PARTICLE_SCENE:
        return _PARTICLE_SCENE
    from descape.unit_model import UnitEditModel

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    spots: dict[str, list[tuple[object, int, int]]] = {}
    for index, (frame_id, (consts, _box)) in enumerate(_PARTICLE_FRAMES.items()):
        # A grid of bases: one step in x+y is 32 px across, one in y-x is 16 px down the screen.
        across, down = 60 + 24 * (index % 4), -36 + 24 * (index // 4)
        x, y = (across - down) // 2, (across + down) // 2
        spots[frame_id] = [(const, x + 2 * k, y + 2 * k) for k, const in enumerate(consts)]
    sand = {(x, y) for spot in spots.values() for _const, x, y in spot}
    for tile in loaded.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = _PARTICLE_SAND if (tile.x, tile.y) in sand else _PARTICLE_GRASS
    model = UnitEditModel(loaded)
    for spot in spots.values():
        for const, x, y in spot:
            if const is not None:
                model.add(0, const, x + 0.5, y + 0.5)
    elevations, proj = render_iso.elevations_and_proj(loaded)
    anchors = {}
    for frame_id, spot in spots.items():
        origins = [ig.tile_screen_origin(x, y, 0, proj) for _const, x, y in spot]
        anchors[frame_id] = [(sx + proj.half_w, sy + proj.half_h) for sx, sy in origins]
    _PARTICLE_SCENE.update(loaded=loaded, elevations=elevations, proj=proj, anchors=anchors, spots=spots)
    return _PARTICLE_SCENE


@_blendomatic_blends()
def _particle_frame_images(inject: str | None) -> dict[str, np.ndarray]:
    from descape.render_cache import IsoChunkCache
    from descape.unit_filter import UnitFilter

    scene = _particle_scene()
    with _particle_patched(inject):
        cache = IsoChunkCache(
            scene["loaded"], scene["elevations"], scene["proj"], _PARTICLE_TILE_PX,
            unit_filter=UnitFilter(show_garrisoned=False), sprites=True,
        )
        images = {}
        for frame_id, (_consts, (x0, y0, x1, y1)) in _PARTICLE_FRAMES.items():
            ax, ay = scene["anchors"][frame_id][0]
            images[frame_id] = cache.render_rect(ax + x0, ay + y0, ax + x1, ay + y1, mip=0).copy()
    return images


def _particle_extent(const: int, inject: str | None = None, floor: int = 96) -> dict[str, float]:
    """One const's drawn art against its tile centre, in canvas px at this pack's zoom: rows top and
    bottom (negative is above the anchor), width, ink and the share of it below the anchor, plus
    lean (the top third's ink centroid against the bottom third's, + is to the right). Ink is alpha
    of at least `floor`, what still reads against the grass; a tile's half height is 16 px."""
    from descape import unit_sprites

    with _particle_patched(inject):
        pieces = unit_sprites.sprite_pieces_for(const, 0.0, 0, _PARTICLE_TILE_PX // 2)
    if len(pieces) != 1:
        raise SystemExit(f"particle_doodads: const {const} drew {len(pieces)} pieces, not one")
    draw = pieces[0].draw
    ink = draw.rgba[..., 3] >= floor
    rows = np.nonzero(ink.any(axis=1))[0]
    cols = np.nonzero(ink.any(axis=0))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    third = (bottom - top) // 3
    upper = np.nonzero(ink[top : top + third])[1]
    lower = np.nonzero(ink[bottom - third : bottom])[1]
    return {
        "top": top - draw.hotspot_y, "bottom": bottom - draw.hotspot_y, "width": int(cols[-1] - cols[0] + 1),
        "ink": int(ink.sum()), "below": float(ink[draw.hotspot_y :].sum() / ink.sum()),
        "lean": float(upper.mean() - lower.mean()),
    }


def _sand_reach(frame: np.ndarray, ax: int, ay: int) -> tuple[int, int, int]:
    """How the sand diamond at (ax, ay) reads: px from its centre to its left and right corners and to
    its lower tip, walking out while red still beats green. Its blended rim leaves it well short of
    the tile's +-32 by +-16, and a question's unit has to be what a reviewer can see."""
    sand = frame[..., 0].astype(int) > frame[..., 1].astype(int) + 6

    def reach(line: np.ndarray, start: int, step: int) -> int:
        at = start
        while 0 <= at + step < line.size and (line[at + step] or (0 <= at + 2 * step < line.size and line[at + 2 * step])):
            at += step
        return abs(at - start)

    return reach(sand[ay], ax, -1), reach(sand[ay], ax, 1), reach(sand[:, ax], ay, 1)


def _particle_doodads_spec() -> rp.PackSpec:
    """TASK-454's Smoke and Flames (GH #256). `foot_b` is the small fire's alone: its pivot sits near
    its frame's centre, so most of its ink falls below the tile centre, unlike the others'."""
    caption_one = "One sand diamond on grass."
    frames = (
        rp.Frame("spot_1", "spot_1.png", "raw", caption="Two sand diamonds on grass, side by side."),
        *(rp.Frame(f"spot_{n}", f"spot_{n}.png", "raw", caption=caption_one) for n in (2, 3, 4, 5)),
        rp.Frame("row_1", "row_1.png", "raw", caption="Three sand diamonds on grass, in a row."),
        rp.Frame("row_2", "row_2.png", "raw", caption="Two sand diamonds on grass, in a row."),
        *(rp.Frame(f"spot_{n}", f"spot_{n}.png", "raw", caption=caption_one) for n in (6, 7, 8)),
    )

    def foot(check_id: str, subject: str, frame_ids: tuple[str, ...]) -> rp.Check:
        return rp.Check(
            id=check_id,
            question=(
                f"{subject} First, in your own words, describe the lowest visible part of what is drawn there, and "
                "where that part sits against the sand diamond under it.\n\n"
                "Then the closed question. Take the lowest row of what is drawn, dark smudges included, and compare "
                "it with the diamond's upper tip (its top corner) and lower tip (its bottom corner). ON if that "
                "lowest row is between the two tips, inside the diamond or within its soft rim; ABOVE if it is "
                "clearly higher than the upper tip, so that bare sand or grass shows underneath; BELOW if it is "
                "clearly lower than the lower tip, out on the grass past the diamond. NONE if nothing is drawn there."
                + (" If the frames differ, answer for the one farthest from ON." if len(frame_ids) > 1 else "")
            ),
            frames=frame_ids,
            answers=("ON", "ABOVE", "BELOW", "NONE", "CANNOT-TELL"),
        )

    checks = (
        rp.Check(
            id="column",
            question=(
                "Frame spot_1 shows two sand diamonds side by side. The left one is empty and is there for scale. "
                "First, in your own words, describe what is drawn on or over the right diamond: its shape, its "
                "colours, and how soft or hard its edges are.\n\n"
                "Then the closed question. Which describes it best? PLUME: a soft grey or smoky column going up the "
                "frame over the diamond, drifting and thinning towards its top. MARK: a flat shape of solid colour "
                "lying on the ground, such as a coloured diamond, square or dot, with no rising column. NOTHING: "
                "only the ground. OTHER: anything else, and say what. A darker smudge at the foot of a soft column "
                "is still PLUME."
            ),
            frames=("spot_1",),
            answers=("PLUME", "MARK", "NOTHING", "OTHER", "CANNOT-TELL"),
        ),
        rp.Check(
            id="column_height",
            question=(
                "Frame spot_1 again. Use the empty left diamond's left-to-right width, corner to corner, as your "
                "unit. First, say how wide that is in the frame, then how tall the soft column over the right "
                "diamond is, from its highest visible wisp to its lowest visible smudge.\n\n"
                "Then the closed question. Is the column under three diamond widths tall (UNDER), or over that "
                "(OVER)? NONE if there is no such column. Not counted: the width of the column, and any colour "
                "variation in the grass."
            ),
            frames=("spot_1",),
            answers=("UNDER", "OVER", "NONE", "CANNOT-TELL"),
        ),
        foot("column_foot", "Frame spot_1 again, the right diamond and the soft column over it.", ("spot_1",)),
        rp.Check(
            id="burning",
            question=(
                "Frames spot_2, spot_3, spot_4 and spot_5 each show one sand diamond with something drawn on it. "
                "First, in your own words, describe what is drawn in each frame: shape, colours, hard or soft "
                "edges.\n\n"
                "Then the closed question. Is what is drawn in every one of the four frames a fire, with orange or "
                "yellow tongues, with or without dark smoke above them (ALL-FIRE)? Or is at least one of them "
                "something else, such as a flat coloured mark on the ground, or nothing at all (SOME-NOT-FIRE)? "
                "Small size alone does not make a fire something else."
            ),
            frames=("spot_2", "spot_3", "spot_4", "spot_5"),
            answers=("ALL-FIRE", "SOME-NOT-FIRE", "CANNOT-TELL"),
        ),
        rp.Check(
            id="ranking",
            question=(
                "Frame row_1 shows three sand diamonds in a row, each with something drawn on it. First, in your own "
                "words, describe the height and width of what stands on each, left, middle and right.\n\n"
                "Then the closed question. GROWING if the left one is clearly the smallest, the middle one clearly "
                "bigger, and the right one clearly the biggest. OTHER for any other order, or if two of them are "
                "about the same size. NONE if the frame does not show three such objects. Count only the drawn "
                "object itself, including any dark smoke that is part of it."
            ),
            frames=("row_1",),
            answers=("GROWING", "OTHER", "NONE", "CANNOT-TELL"),
        ),
        foot("foot_a", "Frames spot_3, spot_4 and spot_5 each show one sand diamond with a fire on it.", ("spot_3", "spot_4", "spot_5")),
        foot("foot_b", "Frame spot_2 shows one sand diamond with a small fire on it.", ("spot_2",)),
        rp.Check(
            id="pairing",
            question=(
                "Frame row_2 shows two sand diamonds with a fire on each. First, in your own words, describe each "
                "fire's outline: which side its tallest tips are on and which way it leans.\n\n"
                "Then the closed question. MIRRORED if the right fire is the left fire's mirror image, flipped left "
                "to right, so that the two lean opposite ways. SAME if they are the same drawing, leaning the same "
                "way. Not counted: the small difference in where each sits on its own diamond."
            ),
            frames=("row_2",),
            answers=("MIRRORED", "SAME", "CANNOT-TELL"),
        ),
        rp.Check(
            id="scatter",
            question=(
                "Frames spot_6 and spot_7 each show a sand diamond with small things drawn around it. First, in your "
                "own words, describe what you see in each frame and where it sits.\n\n"
                "Then the closed question. For both frames together: SCATTERED if each frame shows small separate "
                "specks or small winged creatures dotted around the grass; MARK if either shows a single solid "
                "coloured shape on the diamond instead; FIRE-OR-SMOKE if either shows fire or a smoke column; NOTHING "
                "if either shows only the ground."
            ),
            frames=("spot_6", "spot_7"),
            answers=("SCATTERED", "MARK", "FIRE-OR-SMOKE", "NOTHING", "CANNOT-TELL"),
        ),
        rp.Check(
            id="spot_contents",
            question=(
                "First, in your own words, describe everything drawn in frame spot_8.\n\n"
                "Then the closed question. Is anything standing on or over the sand diamond (OBJECTS-PRESENT), or "
                "is there only the ground (GROUND-ONLY)? Not counted: blotches of colour in the grass, and the "
                "blurred rim of the sand."
            ),
            frames=("spot_8",),
            answers=("OBJECTS-PRESENT", "GROUND-ONLY", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id="particle_doodads",
        title="Map objects review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for an isometric strategy game. Each frame is a crop of open "
            "grass, enlarged by a whole-number factor with no smoothing, so one original pixel appears as a square block "
            "of pixels. Each pale sand diamond is exactly one flat map tile, and its soft rim is the ground blending "
            "into the grass. Judge only what you can actually see."
        ),
        injects=tuple(PARTICLE_INJECTS),
    )


def _particle_prerequisites() -> str | None:
    if asset_source.get_install_path() is None:
        return "no AoE2:DE install visible (set AOE2DE_INSTALL_PATH)"
    return None


@_blendomatic_blends()
def _check_particle_doodads() -> None:
    """--check for particle_doodads: spec coupling, frame band, reviewer text free of leaks; a second
    clean render identical; each inject reaches exactly its PARTICLE_REACH frames, the specificity frame
    in none of them, unflipped inside its bound and under the coarse inject; then what the answers rest
    on, per run: the fires' feet inside their tile clean and past its upper tip when raised, Smoke's foot
    below the tile clean and inside it when raised, the size order, the height in tile widths, the lean."""
    if reason := _particle_prerequisites():
        raise SystemExit(f"particle_doodads: {reason}")
    failures: list[str] = []
    spec = PACKS["particle_doodads"]()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    failures += [f"leak: {leak}" for leak in rp.leaks(spec)]

    clean = _particle_frame_images(None)
    again = _particle_frame_images(None)
    for frame in spec.frames:
        if rp.changed_pixels(clean[frame.id], again[frame.id]).any():
            failures.append(f"{frame.id}: two clean renders differ")
        try:
            scaled, factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
            print(f"frame: {frame.id} {clean[frame.id].shape[1]}x{clean[frame.id].shape[0]} x{factor}")
        except rp.PackError as exc:
            failures.append(str(exc))

    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name in PARTICLE_INJECTS:
        injected = _particle_frame_images(name)
        touched: dict[str, tuple[int, int]] = {}
        for frame_id in _PARTICLE_FRAMES:
            mask = rp.changed_pixels(clean[frame_id], injected[frame_id])
            if mask.any():
                touched[frame_id] = (int(np.count_nonzero(mask)), rp.largest_component_px(mask))
                if name == "unflipped":
                    failures += PARTICLE_LOCALIZED_BOUND.failures(mask, f"inject unflipped on {frame_id}")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
        if set(touched) != PARTICLE_REACH[name]:
            failures.append(f"inject {name} reaches {sorted(touched)}, not {sorted(PARTICLE_REACH[name])}")
    # The two share no frame, so the size gap is checked on each one's largest delta anywhere.
    localized = max(comp for _px, comp in reach["unflipped"].values())
    coarse = max(comp for _px, comp in reach[PARTICLE_COARSE_INJECT].values())
    if localized >= coarse:
        failures.append(f"unflipped's largest delta {localized} px is not under {PARTICLE_COARSE_INJECT}'s {coarse} px")

    half_h = _PARTICLE_TILE_PX // 4
    extent = {const: _particle_extent(const) for const in (_PARTICLE_SMOKE, *_PARTICLE_FIRES)}
    raised = {const: _particle_extent(const, "raised") for const in extent}
    for const, shape in extent.items():
        print(
            f"extent: {const} rows {shape['top']}..{shape['bottom']} width {shape['width']} ink {shape['ink']} "
            f"below the tile centre {shape['below']:.0%} lean {shape['lean']:+.1f}; raised rows "
            f"{raised[const]['top']}..{raised[const]['bottom']}"
        )
    for const in _PARTICLE_FIRES:
        if not -half_h <= extent[const]["bottom"] <= half_h:
            failures.append(f"{const}: clean foot at {extent[const]['bottom']}, outside the tile's +-{half_h}")
        if raised[const]["bottom"] >= -half_h:
            failures.append(f"{const}: raised foot at {raised[const]['bottom']}, not past the tile's upper tip")
    if extent[_PARTICLE_SMOKE]["bottom"] <= half_h:
        failures.append(f"Smoke's clean foot at {extent[_PARTICLE_SMOKE]['bottom']} no longer reaches past the tile")
    if abs(raised[_PARTICLE_SMOKE]["bottom"]) > half_h:
        failures.append(f"Smoke's raised foot at {raised[_PARTICLE_SMOKE]['bottom']}, not inside the tile")
    small, medium, large = (extent[const]["ink"] for const in _PARTICLE_FIRES[:3])
    if not small < medium < large:
        failures.append(f"fire ink is not small < medium < large: {small} {medium} {large}")
    swapped_small = _particle_extent(1333, "swapped-sizes")["ink"]
    if swapped_small != medium:
        failures.append(f"swapped-sizes leaves the first fire at {swapped_small} ink, not the medium's {medium}")
    left, right, lower = _sand_reach(clean["spot_1"], 48, 136)  # the empty ruler tile, the crop's origin + its box
    width = left + right
    print(f"sand: the ruler reads {width} px wide, its lower tip {lower} px below the centre (tile: 64, 16)")
    spans = {}
    for name in (None, "double-plume"):
        for floor in (96, 1):
            shape = _particle_extent(_PARTICLE_SMOKE, name, floor)
            spans[name, floor] = (shape["bottom"] - shape["top"]) / width
    print(
        f"column: {spans[None, 96]:.2f}-{spans[None, 1]:.2f} sand widths tall clean, "
        f"{spans['double-plume', 96]:.2f}-{spans['double-plume', 1]:.2f} doubled (alpha 96 up, any alpha)"
    )
    if not max(spans[None, 96], spans[None, 1]) < 3 < min(spans["double-plume", 96], spans["double-plume", 1]):
        failures.append(f"column height no longer straddles 3 sand widths: {spans}")
    if extent[_PARTICLE_SMOKE]["bottom"] - lower < 2 * half_h // 3:
        failures.append("Smoke's foot is no longer clearly past the sand's lower tip")
    lean3, lean4 = extent[1335]["lean"], extent[1336]["lean"]
    unflipped_lean = _particle_extent(1336, "unflipped")["lean"]
    print(f"lean: left {lean3:+.1f}, right {lean4:+.1f}, right unflipped {unflipped_lean:+.1f}")
    if lean3 * lean4 >= 0 or unflipped_lean != lean3:
        failures.append(f"the pair's lean no longer separates the runs: {lean3} {lean4} {unflipped_lean}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: particle_doodads frames couple to its checks and land in {rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px, its text "
        f"leaks nothing, clean renders agree, every inject reaches exactly its frames and none reaches "
        f"{_PARTICLE_SPECIFICITY}, unflipped stays localized, and each check's discriminator measures as registered"
    )


PACKS = {
    "sprite_shrink": _sprite_shrink_spec,
    "sprite_grow": _sprite_grow_spec,
    "shadow_band": _shadow_band_spec,
    "ground_texture": _ground_texture_spec,
    "sloped_mip": _sloped_mip_spec,
    "sloped_fine": _sloped_fine_spec,
    "ground_borders": _ground_borders_spec,
    "garrison_flags": _garrison_flags_spec,
    "particle_doodads": _particle_doodads_spec,
    "native_tier": _native_tier_spec,
    "unit_state": unit_state_pack.spec,
}
# The directory a pack's runs land in, where its id alone would name the subject in REVIEW.md's paths.
_PACK_DIRS = {
    "sprite_grow": "figure_detail",
    "particle_doodads": "objects",
    "native_tier": "zoom_levels",
    "unit_state": "map_objects",
}


# ---------------------------------------------------------------- rendering


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    """Every frame in the shadow_band pack, at 1:1, before upscaling."""
    boxes = _clean_boxes()
    images: dict[str, np.ndarray] = {}
    with _GeometryPatch(INJECTS.get(inject) if inject else None):
        for pct in (50, 100):
            raw, control = _scene_pair("band", pct, boxes[("band", pct)])
            images[f"band_pct{pct}_raw"] = raw
            images[f"band_pct{pct}_control"] = control
            images[f"band_pct{pct}_diff"] = seam_eyeball._amplify_diff(raw, control)
        for pct in (10, 50, 100):
            raw, control = _scene_pair("run", pct, boxes[("run", pct)])
            images[f"run_pct{pct}_raw"] = raw
            images[f"run_pct{pct}_diff"] = seam_eyeball._amplify_diff(raw, control)
        for pct in (50, 100):
            raw, control = _scene_pair("corner", pct, boxes[("corner", pct)])
            images[f"corner_pct{pct}_raw"] = raw
            images[f"corner_pct{pct}_control"] = control
            images[f"corner_pct{pct}_diff"] = seam_eyeball._amplify_diff(raw, control)
        images["flat_raw"] = _flat_frame(images["run_pct100_raw"].shape[:2])
    return images


def _review_markdown(spec: rp.PackSpec, rendered: dict[str, tuple[int, int, int]], pack_dir: Path) -> str:
    lines = [
        f"# {spec.title}",
        "",
        spec.preamble,
        "",
        "## How to answer",
        "",
        "- Answer every check below, one line each, in the exact format at the bottom.",
        "- Open each image file listed for a check before answering it. The paths are absolute.",
        "- **Open only those image files.** Do not read any other file, do not run any command,",
        "  and do not explore the surrounding directories or repository. The code that produced",
        "  these frames would tell you what to expect, and an answer informed by it is worthless:",
        "  the whole reason you were asked is that you do not know what changed.",
        "- Answer only from what is visible in the frames a check names. Do not reason from what",
        "  the code might do, and do not use a frame a check does not list.",
        "- `CANNOT-TELL` is a real answer, not a cop-out: use it when the framing does not let you",
        "  see the thing being asked about. Guessing instead makes the answer worthless.",
        "- Add one short sentence per check saying what in the image drove the answer.",
        "",
        "## Frames",
        "",
        "| file | enlarged | caption |",
        "|---|---|---|",
    ]
    for frame in spec.frames:
        width, height, factor = rendered[frame.id]
        lines.append(f"| `{pack_dir / frame.filename}` | {factor}x, {width}x{height} | {frame.caption} |")

    lines += ["", "## Checks", ""]
    for check in spec.checks:
        lines += [
            f"### {check.id}",
            "",
            check.question,
            "",
            "Allowed answers: " + " / ".join(f"`{a}`" for a in check.answers),
            "",
            "Frames for this check:",
            "",
        ]
        lines += [f"- `{pack_dir / spec.frame(fid).filename}`" for fid in check.frames]
        lines.append("")

    lines += ["## Response format", "", "```"]
    lines += [f"{check.id}: <{'|'.join(check.answers)}> -- <what you saw>" for check in spec.checks]
    lines += ["```", ""]
    return "\n".join(lines)


def _run_token(pack_id: str, inject: str | None, replica: int = 0) -> str:
    """An opaque directory name per run, INCLUDING the clean one.

    Every frame path appears verbatim in REVIEW.md, so a directory called
    `shadow_band__notch-inject` hands the reviewer the answer key in the one
    place it is guaranteed to read. Naming only the injects opaquely would
    not help either: a run that was not in the opaque form would be the clean
    one by elimination. Deterministic, so re-running overwrites rather than
    accumulating, and the mapping is printed to the operator's terminal --
    which the reviewer never sees.

    `replica` gives the same run a second and third directory, for the k=3
    clean replication REVIEW_PACK.md requires. Replica 0 hashes exactly as
    before, so earlier rounds' directory names still hold.
    """
    key = f"{pack_id}|{inject or 'clean'}" + (f"|{replica}" if replica else "")
    return hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:10]


def _pack_injects(pack_id: str) -> dict:
    return {
        "sprite_shrink": SHRINK_INJECTS, "sprite_grow": SHRINK_INJECTS,
        "ground_texture": GROUND_INJECTS, "sloped_mip": SLOPED_INJECTS, "sloped_fine": FINE_INJECTS,
        "ground_borders": BORDER_INJECTS,
        "garrison_flags": GARRISON_INJECTS,
        "particle_doodads": PARTICLE_INJECTS,
        "native_tier": NATIVE_INJECTS,
        "unit_state": unit_state_pack.INJECTS,
    }.get(pack_id, INJECTS)


def _pack_images(pack_id: str, inject: str | None) -> dict[str, np.ndarray]:
    if pack_id == "sprite_shrink":
        return _shrink_frame_images(inject)
    if pack_id == "sprite_grow":
        return _grow_frame_images(inject)
    if pack_id == "ground_texture":
        return _ground_frame_images(inject)
    if pack_id == "sloped_mip":
        return _sloped_frame_images(inject)
    if pack_id == "sloped_fine":
        return _fine_frame_images(inject)
    if pack_id == "ground_borders":
        return _border_frame_images(inject)
    if pack_id == "garrison_flags":
        return _garrison_frame_images(inject)
    if pack_id == "particle_doodads":
        return _particle_frame_images(inject)
    if pack_id == "native_tier":
        return _native_frame_images(inject)
    if pack_id == "unit_state":
        return unit_state_pack.frame_images(inject)
    return _frame_images(inject)


def _frame_tile_px(pack_id: str, frame_id: str) -> int:
    if pack_id == "sprite_shrink":
        return 2 * _SHRINK_FRAMES[frame_id]
    if pack_id == "sprite_grow":
        group, size = _GROW_FRAMES[frame_id]
        return size if group == "icons" else 2 * size
    if pack_id == "ground_texture":
        return _GROUND_FRAMES[frame_id][1]
    if pack_id in ("sloped_mip", "sloped_fine"):
        # Graphics quality 3 puts both 240x240 maps at 64 px per tile at level 0.
        return _LADDER_64[(_SLOPED_FRAMES if pack_id == "sloped_mip" else _FINE_FRAMES)[frame_id][1]]
    if pack_id == "ground_borders":
        return BORDER_TILE_PX
    if pack_id == "garrison_flags":
        return GARRISON_TILE_PX
    if pack_id == "particle_doodads":
        return _PARTICLE_TILE_PX
    if pack_id == "native_tier":
        return _NATIVE_FRAMES[frame_id][1]
    if pack_id == "unit_state":
        return unit_state_pack.frame_tile_px(frame_id)
    return TILE_PX


def generate(out_dir: Path, pack_id: str, inject: str | None, replica: int = 0) -> list[Path]:
    spec = PACKS[pack_id]()
    rp.validate_spec(spec)
    injects = _pack_injects(pack_id)
    if inject is not None and inject not in injects:
        raise SystemExit(f"unknown inject {inject!r} for {pack_id}; choose from {', '.join(injects)}")
    if pack_id in ("sprite_shrink", "sprite_grow") and (reason := _shrink_prerequisites()):
        raise SystemExit(f"{pack_id}: {reason}")
    if pack_id == "ground_texture" and (reason := _ground_prerequisites()):
        raise SystemExit(f"ground_texture: {reason}")
    if pack_id in ("sloped_mip", "sloped_fine") and (reason := _sloped_prerequisites()):
        raise SystemExit(f"{pack_id}: {reason}")
    if pack_id == "ground_borders" and (reason := _border_prerequisites()):
        raise SystemExit(f"ground_borders: {reason}")
    if pack_id == "garrison_flags" and (reason := _garrison_prerequisites()):
        raise SystemExit(f"garrison_flags: {reason}")
    if pack_id == "particle_doodads" and (reason := _particle_prerequisites()):
        raise SystemExit(f"particle_doodads: {reason}")
    if pack_id == "native_tier" and (reason := _native_prerequisites()):
        raise SystemExit(f"native_tier: {reason}")
    if pack_id == "unit_state" and (reason := unit_state_pack.prerequisites()):
        raise SystemExit(f"unit_state: {reason}")

    pack_name = _PACK_DIRS.get(pack_id, pack_id)
    pack_dir = out_dir / pack_name / _run_token(pack_id, inject, replica)
    pack_dir.mkdir(parents=True, exist_ok=True)

    images = _pack_images(pack_id, inject)
    written: list[Path] = []
    rendered: dict[str, tuple[int, int, int]] = {}
    for frame in spec.frames:
        scaled, factor = rp.frame_to_band(images[frame.id])
        path = pack_dir / frame.filename
        seam_eyeball._save_png(scaled, path)
        written.append(path)
        rendered[frame.id] = (scaled.shape[1], scaled.shape[0], factor)

    review_path = pack_dir / "REVIEW.md"
    review_path.write_text(_review_markdown(spec, rendered, pack_dir))
    written.append(review_path)

    # No `inject` key, deliberately: the manifest sits beside REVIEW.md in a
    # directory the reviewer is told to read, so recording which run this is
    # here would defeat the opaque directory name above. The operator gets it
    # on stdout instead.
    manifest = {
        "pack": pack_name,
        "frames": [
            {
                "id": f.id,
                "file": f.filename,
                "kind": f.kind,
                "tile_px": _frame_tile_px(pack_id, f.id),
                "width": rendered[f.id][0],
                "height": rendered[f.id][1],
                "upscale": rendered[f.id][2],
            }
            for f in spec.frames
        ],
        "checks": [{"id": c.id, "frames": list(c.frames), "answers": list(c.answers)} for c in spec.checks],
    }
    manifest_path = pack_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    written.append(manifest_path)
    return written


# -------------------------------------------------------------------- check


def _component_count(scene: str, inject: str | None, pct: int = 100) -> int:
    box = _clean_boxes()[(scene, pct)]
    with _GeometryPatch(INJECTS.get(inject) if inject else None):
        raw, control = _scene_pair(scene, pct, box)
    return rp.components(rp.changed_pixels(raw, control))


def check(pack_id: str = "shadow_band") -> None:
    """--check for one pack; see each pack's own check for what it asserts."""
    if pack_id == "sprite_shrink":
        _check_sprite_shrink()
        return
    if pack_id == "sprite_grow":
        _check_sprite_grow()
        return
    if pack_id == "ground_texture":
        _check_ground_texture()
    elif pack_id == "sloped_mip":
        _check_sloped_mip()
    elif pack_id == "sloped_fine":
        _check_sloped_fine()
    elif pack_id == "ground_borders":
        _check_ground_borders()
    elif pack_id == "garrison_flags":
        _check_garrison_flags()
    elif pack_id == "particle_doodads":
        _check_particle_doodads()
    elif pack_id == "native_tier":
        _check_native_tier()
    elif pack_id == "unit_state":
        unit_state_pack.check()
    else:
        _check_shadow_band()


def _check_shadow_band() -> None:
    """--check: deterministic, Qt-free, writes nothing.

    Asserts the four things a review pack can be wrong about without anyone
    noticing: the checklist and the frames are coupled both ways, every frame
    lands in the judgeable band, each inject actually changes pixels, and the
    localized injects really do differ in SIZE from the coarse one. That last
    one is the whole negative control: a reviewer that catches "the band is
    gone" has proved nothing about whether it resolves a 2px tick. It also
    pins the run-frame topology straight_run_edge's answers rest on.

    It also prints, per inject, which frames it touched and by how much.
    Pre-registering a verdict matrix means predicting the off-diagonal cells,
    and "this inject cannot reach that frame" is a thing to measure rather
    than argue from geometry.
    """
    failures: list[str] = []
    spec = PACKS["shadow_band"]()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")

    clean = _frame_images(None)
    for frame in spec.frames:
        img = clean.get(frame.id)
        if img is None:
            failures.append(f"frame {frame.id}: nothing rendered")
            continue
        try:
            scaled, _factor = rp.frame_to_band(img)
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))

    reach: dict[str, dict[str, tuple[int, int]]] = {}
    for name, inject in INJECTS.items():
        injected = _frame_images(name)
        touched: dict[str, tuple[int, int]] = {}
        for frame in spec.frames:
            mask = rp.changed_pixels(clean[frame.id], injected[frame.id])
            changed = int(np.count_nonzero(mask))
            if changed:
                touched[frame.id] = (changed, rp.largest_component_px(mask))
                if inject.bound is not None:
                    failures += inject.bound.failures(mask, f"inject {name} on {frame.id}")
        if not touched:
            failures.append(f"inject {name}: changed no pixels anywhere in the pack")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")

    coarse = reach[COARSE_INJECT]
    for name in INJECTS:
        if name == COARSE_INJECT:
            continue
        for frame_id, (_px, comp) in sorted(reach[name].items()):
            if frame_id in coarse and comp >= coarse[frame_id][1]:
                failures.append(
                    f"inject {name} on {frame_id}: largest delta {comp} px is not under the coarse "
                    f"inject's {coarse[frame_id][1]} px there, so the two no longer differ in size"
                )

    clean_components = _component_count("band", None)
    coarse_components = _component_count("band", "no-apex-wedge")
    if clean_components != CLEAN_BAND_COMPONENTS:
        failures.append(
            f"clean band is {clean_components} connected components at pct 100, not {CLEAN_BAND_COMPONENTS}"
        )
    for pct in (50, 100):
        got = _component_count("corner", None, pct)
        if got != CLEAN_CORNER_COMPONENTS:
            failures.append(
                f"corner diff mask at pct {pct} is {got} components, not {CLEAN_CORNER_COMPONENTS}, "
                f"so corner_shape's SPLIT/WHOLE no longer maps onto the render"
            )
    if coarse_components < clean_components * COARSE_MIN_COMPONENT_RATIO:
        failures.append(
            f"inject no-apex-wedge: band goes from {clean_components} to {coarse_components} "
            f"connected components, under the {COARSE_MIN_COMPONENT_RATIO}x the coarse control needs"
        )

    # straight_run_edge's CROSS-LINE / NO-CROSS-LINE rests on these mask facts.
    boxes = _clean_boxes()
    for pct in (50, 100):
        if (got := _component_count("run", "one-flank", pct)) != 1:
            failures.append(f"inject one-flank: run at pct {pct} is {got} components, not 1, so it no longer keeps the run whole")
        with _GeometryPatch(None):
            clean_raw, _ = _scene_pair("run", pct, boxes[("run", pct)])
        with _GeometryPatch(INJECTS["one-flank"]):
            flank_raw, _ = _scene_pair("run", pct, boxes[("run", pct)])
        ticks = rp.changed_pixels(clean_raw, flank_raw)
        count, largest = rp.components(ticks), rp.largest_component_px(ticks)
        if count != ONE_FLANK_RUN_TICKS or largest > ONE_FLANK_TICK_MAX_PX:
            failures.append(
                f"inject one-flank: run pct {pct} tick mask is {count} pieces, largest {largest} px, not "
                f"{ONE_FLANK_RUN_TICKS} pieces of at most {ONE_FLANK_TICK_MAX_PX} px"
            )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(
        f"OK: shadow_band frames couple to its checks, every frame lands in "
        f"{rp.MIN_LONG_EDGE}-{rp.MAX_LONG_EDGE} px, all {len(INJECTS)} injects bite and stay inside their bounds, and the band goes "
        f"{clean_components} -> {coarse_components} components under the coarse one, the corner "
        f"diff mask is {CLEAN_CORNER_COMPONENTS} pieces, and one-flank removes {ONE_FLANK_RUN_TICKS} ticks "
        f"from a run it keeps whole"
    )


def main() -> None:
    global SLOPED_PCT
    from descape import settings

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory")
    parser.add_argument("--pack", default="shadow_band", choices=sorted(PACKS), help="Which pack to render")
    parser.add_argument(
        "--inject",
        choices=sorted({
            *INJECTS, *GROUND_INJECTS, *SLOPED_INJECTS, *FINE_INJECTS, *BORDER_INJECTS, *SHRINK_INJECTS,
            *GARRISON_INJECTS, *PARTICLE_INJECTS, *NATIVE_INJECTS, *unit_state_pack.INJECTS,
        }),
        help="Render the pack with one known defect applied",
    )
    parser.add_argument(
        "--replica", type=int, default=0, help="Replica number, for a second or third opaque directory of the same run"
    )
    parser.add_argument("--check", action="store_true", help="Validate without writing any files")
    parser.add_argument(
        "--sloped-pct", type=int, default=SLOPED_PCT, choices=settings.ELEV_STEP_PCT_STOPS,
        help=f"Sloped elevation height sloped_mip and sloped_fine pin (default {SLOPED_PCT}); ground frames stay at 50",
    )
    args = parser.parse_args()
    SLOPED_PCT = args.sloped_pct

    if args.check:
        check(args.pack)
        return

    written = generate(args.out_dir, args.pack, args.inject, args.replica)
    for path in written:
        # relative_to(ROOT) raises for an --out-dir outside the repo -- every
        # file is already written by this point, so fall back to the absolute
        # path rather than crash on reporting after the real work succeeded.
        try:
            shown = path.relative_to(ROOT)
        except ValueError:
            shown = path
        print(f"wrote {shown}")
    print(
        f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
        f"{_run_token(args.pack, args.inject, args.replica)} -- record that pairing OUTSIDE the pack, "
        f"and hand the reviewer only that directory's REVIEW.md"
    )


if __name__ == "__main__":
    main()
