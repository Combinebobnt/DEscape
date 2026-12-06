#!/usr/bin/env python3
"""Review pack for Settings > Appearance's "Draw distance ticks behind
elevated terrain" (GH #293): with the option on, the map-edge ruler is clipped
where raised border terrain stands past the elevation-0 border; with it off,
the ruler paints over that terrain as before.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md). The ruler
is a MapView item, so this drives a real offscreen ViewerWindow, as
tools/gen_doodad_review_pack.py does, and rasterizes scene rects 1:1 with
testkit.qt_capture (the zoomed-out frame grabs the viewport at a set scale).
Needs a configured AoE2:DE install (terrain textures).

Frames, on grass, a block of y0-edge tiles x 58..62, y 0..1 raised 6 levels
round the major tick at 60, the labelled majors 50 and 70 on flat ground either side:
- a: Stepped, option on, 1:1.
- b: Sloped, option on, 1:1.
- c: Stepped, option off, 1:1.
- d: Sloped, option on, the view zoomed out to ZOOMED_OUT_SCALE.
- e: Stepped, option on, 1:1, a flat stretch of the same edge: the
  specificity frame (nothing raised, so no clip can apply).

Injects: `flat-map` (coarse: the same map with nothing raised), `clip-off`
(the clip disabled while the option is on: frames a, b, d) and `clip-always`
(the option read as on even when off: frame c).

What a reviewer cannot judge stays countable here: `--check` measures the
ruler pixels left on raised terrain and how far each clip hole reaches past it
in frame d. "No ruler fragments after a scroll" cannot be captured offscreen
(the offscreen backing store repaints the whole viewport on a scroll), so it
is pinned by tests/test_edge_ticks_viewer.py's strip-exposure test instead.

Run:
    tools/gen_edge_ticks_review_pack.py --out-dir <neutral dir>
    tools/gen_edge_ticks_review_pack.py --out-dir <neutral dir> --replica 1
    tools/gen_edge_ticks_review_pack.py --out-dir <neutral dir> --inject clip-off
    tools/gen_edge_ticks_review_pack.py --check      # writes nothing

Writes <out-dir>/edge/<opaque token>/ (build/review_pack/ by default, gitignored).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from testkit import review_pack as rp
from testkit import settings_isolation

PACK_ID = "edge"
OUT_DIR = grp.OUT_DIR
GRASS = 0
RAISED_ELEV = 6
RAISED_X = range(58, 63)
RAISED_Y = range(2)
# Tile spans of the y0 edge each frame crops: the raised block with flat edge either side, and a flat stretch.
RAISED_SPAN = (49, 71)
FLAT_SPAN = (19, 41)
ZOOMED_OUT_SCALE = 0.25
# Scene px above the highest border corner a crop keeps: the overhang, the ticks and their labels.
HEAD_PX = 110
FOOT_PX = 40

# frame id -> (style, option on, span, zoomed out)
_FRAMES = {
    "a": ("Stepped", True, RAISED_SPAN, False),
    "b": ("Sloped", True, RAISED_SPAN, False),
    "c": ("Stepped", False, RAISED_SPAN, False),
    "d": ("Sloped", True, RAISED_SPAN, True),
    "e": ("Stepped", True, FLAT_SPAN, False),
}
SPECIFICITY_FRAME = "e"


def _scenario_file(tmp: Path, raised: bool) -> Path:
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
    from descape.scenario_write import write_scenario

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in loaded.map_manager.terrain:
        tile.terrain_id = GRASS
        tile.elevation = RAISED_ELEV if raised and tile.x in RAISED_X and tile.y in RAISED_Y else 0
    out = tmp / ("edge.aoe2scenario" if raised else "edge_flat.aoe2scenario")
    write_scenario(loaded, out, backup=False)
    return out


# ----------------------------------------------------------------- injects


def _inject_flat_map():
    """Coarse: the same map with nothing raised (a scenario swap, no patch)."""
    return [(sys.modules[__name__], "_FLAT_MAP", True)]


def _no_ruler():
    """Measurement only: the ruler paints nothing anywhere."""
    from descape.viewer_canvas import EdgeTickItem

    return [(EdgeTickItem, "paint", lambda self, painter, option, widget=None: None)]


def _inject_clip_off():
    """The clip disabled while the option is on: the ruler paints over raised terrain."""
    from descape.viewer_canvas import EdgeTickItem

    return [(EdgeTickItem, "_overhang_clip", lambda self, option: None)]


def _inject_clip_always():
    """The option read as on whatever its setting: the ruler is clipped with it off too."""
    from descape import settings

    return [(settings, "get_distance_ticks_behind_terrain", lambda: True)]


INJECTS = {
    "flat-map": _inject_flat_map,
    "clip-off": _inject_clip_off,
    "clip-always": _inject_clip_always,
}
COARSE_INJECT = "flat-map"
_FLAT_MAP = False


@contextmanager
def _patched(patches):
    import pytest

    with pytest.MonkeyPatch.context() as mp:
        for target, name, new in patches:
            mp.setattr(target, name, new)
        yield


# ----------------------------------------------------------------- capture

_WINDOW = None
_SCENARIOS: dict[bool, Path] = {}
_LOADED: Path | None = None


def _window():
    global _WINDOW
    if _WINDOW is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        tmp = Path(tempfile.mkdtemp(prefix="edge_pack_"))
        if settings_isolation.pin_install_path() is None:
            raise SystemExit("needs a configured AoE2:DE install: terrain textures")
        settings_isolation.isolate_settings(tmp)
        from testkit.qt_window import ensure_qapp

        ensure_qapp()
        from descape.viewer import ViewerWindow

        _SCENARIOS.update({raised: _scenario_file(tmp, raised) for raised in (True, False)})
        _WINDOW = ViewerWindow()
        _WINDOW.resize(1400, 1000)
        _WINDOW.show()
    return _WINDOW


def _show(style: str, behind: bool):
    """The loaded map in `style`, ruler shown, the option set through settings as the dialog does."""
    from PyQt5.QtWidgets import QApplication

    from descape import settings

    global _LOADED
    window = _window()
    wanted = _SCENARIOS[not _FLAT_MAP]
    if wanted != _LOADED:
        window.load_scenario(wanted)
        if window.scenario is None:
            raise SystemExit("the generated scenario failed to load")
        _LOADED = wanted
    window.terrain_style_combo.setCurrentText(style)
    settings.set_distance_ticks_behind_terrain(behind)
    mv = window.map_view
    mv.set_edge_ticks(True)
    mv.apply_distance_ticks_behind_terrain()
    QApplication.processEvents()
    return mv


def _scene_rect(mv, span):
    """Integer scene rect round the y0 edge from tile span[0] to span[1], with label room above."""
    from PyQt5.QtCore import QRectF

    from descape import edge_ticks

    x0, y_low = edge_ticks.iso_corner(span[0], 0, mv._iso_proj)
    x1, y_high = edge_ticks.iso_corner(span[1], 0, mv._iso_proj)
    return QRectF(x0, y_high - HEAD_PX, x1 - x0, y_low - y_high + HEAD_PX + FOOT_PX)


def _grab_scene(mv, rect) -> np.ndarray:
    from testkit.qt_capture import scene_rect_to_array

    return scene_rect_to_array(mv.scene(), rect)


def _grab_zoomed(mv, rect) -> np.ndarray:
    """The viewport at ZOOMED_OUT_SCALE, centred on `rect`, cropped to `rect`'s device box."""
    from PyQt5.QtWidgets import QApplication

    from testkit.qt_capture import qimage_rgb888_to_array

    mv.resetTransform()
    mv.scale(ZOOMED_OUT_SCALE, ZOOMED_OUT_SCALE)
    mv.centerOn(rect.center())
    QApplication.processEvents()
    image = mv.viewport().grab().toImage().convertToFormat(13)  # QImage.Format_RGB888
    pixels = qimage_rgb888_to_array(image)
    box = mv.mapFromScene(rect).boundingRect()
    return pixels[box.top() : box.bottom() + 1, box.left() : box.right() + 1].copy()


def _capture(fid: str) -> np.ndarray:
    style, behind, span, zoomed = _FRAMES[fid]
    mv = _show(style, behind)
    rect = _scene_rect(mv, span)
    return _grab_zoomed(mv, rect) if zoomed else _grab_scene(mv, rect)


def _frame_images(inject: str | None, extra=()) -> dict[str, np.ndarray]:
    with _patched(([] if inject is None else INJECTS[inject]()) + list(extra)):
        return {fid: _capture(fid) for fid in _FRAMES}


# --------------------------------------------------------------- measurement


def _zoomed_hole_mask(fid: str) -> np.ndarray:
    """Frame `fid`'s overhang polygons as the view maps them, same crop as _capture()."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QColor, QImage, QPainter

    from testkit.qt_capture import qimage_rgb888_to_array

    style, _behind, span, _zoomed = _FRAMES[fid]
    mv = _show(style, True)
    rect = _scene_rect(mv, span)
    _grab_zoomed(mv, rect)
    box = mv.mapFromScene(rect).boundingRect()
    image = QImage(box.width(), box.height(), QImage.Format_RGB888)
    image.fill(0)
    painter = QPainter(image)
    painter.translate(-box.left(), -box.top())
    painter.setTransform(mv.viewportTransform(), True)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(255, 255, 255))
    for poly in mv._edge_tick_overhang():
        painter.drawPolygon(poly)
    painter.end()
    return qimage_rgb888_to_array(image)[..., 0] > 0


def _dilate(mask: np.ndarray) -> np.ndarray:
    """One step of 8-neighbour dilation."""
    out = mask.copy()
    padded = np.pad(mask, 1)
    h, w = mask.shape
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def _distance_steps(removed: np.ndarray, target: np.ndarray, limit: int = 64) -> np.ndarray:
    """Per pixel of `removed`, its chessboard distance to `target` (limit+1 past `limit`)."""
    dist = np.full(removed.shape, limit + 1, dtype=np.int32)
    grown = target.copy()
    for step in range(limit + 1):
        dist[grown & (dist > step)] = step
        grown = _dilate(grown)
    return dist[removed]


def _measure(clean, bare, bare_flat, unclipped) -> tuple[list[str], list[str]]:
    """Per raised frame: ruler pixels left on the raised terrain, and how far
    the clip reaches past it (the chessboard distance from each removed ruler
    pixel to the nearest pixel raising the block changed). At 1:1 nothing may
    be left; zoomed out (d) the plan's bar is that the clip edge meets the
    terrain within a pixel, so a ruler pixel on terrain must touch a hole."""
    lines, failures = [], []
    for fid in ("a", "b", "d"):
        ruler = rp.changed_pixels(clean[fid], bare[fid])
        removed = rp.changed_pixels(unclipped[fid], bare[fid]) & ~ruler
        raised = rp.changed_pixels(bare[fid], bare_flat[fid])
        on_raised = int(np.count_nonzero(ruler & raised))
        dist = _distance_steps(removed, raised)
        far = int(np.count_nonzero(dist > 1))
        line = (f"{fid}: ruler {int(ruler.sum())}px, clipped {int(removed.sum())}px, ruler on raised terrain "
                f"{on_raised}px, clipped px >1 from raised terrain {far}, max {int(dist.max()) if dist.size else 0}")
        stray = on_raised
        if fid == "d":
            holes = _zoomed_hole_mask(fid)
            stray = int(np.count_nonzero(ruler & raised & ~_dilate(holes)))
            line += f", ruler inside a hole {int(np.count_nonzero(ruler & holes))}px, on terrain >1 from a hole {stray}"
        lines.append(line)
        if stray:
            failures.append(f"{fid}: {stray} ruler px left on raised terrain")
        if far:
            failures.append(f"{fid}: {far} clipped px more than 1 px from raised terrain")
        if not removed.any():
            failures.append(f"{fid}: the clip removed nothing, so the frame is vacuous")
    return lines, failures


# --------------------------------------------------------------- the spec

_QUESTION = (
    "A ruler runs along the outside of the map's edge: thin straight grey tick marks and small grey numbers, "
    "drawn on the dark empty area beyond the edge. In places, raised ground on the map's border stands up past "
    "the edge into that dark area. First describe the ruler, and any raised ground near it. Then: is any tick "
    "mark or number drawn ON TOP of the ground, across its green texture, its sides or its top? A tick that "
    "only touches the map's edge line at the point where it starts does not count, and neither does the "
    "edge line itself. ON-TOP if any tick or number is drawn across the ground, CLEAR if every tick and number "
    "lies on the dark area only (a tick may stop short or be missing where ground stands in its way), NO-RULER "
    "if there are no tick marks at all."
)
_ANSWERS = ("ON-TOP", "CLEAR", "NO-RULER", "CANNOT-TELL")


def _spec() -> rp.PackSpec:
    frames = tuple(
        rp.Frame(fid, f"{fid}.png", "raw", caption=caption)
        for fid, caption in (
            ("a", "A stretch of the map's upper edge, seen at an angle, close up."),
            ("b", "A stretch of the map's upper edge, seen at an angle, close up."),
            ("c", "A stretch of the map's upper edge, seen at an angle, close up."),
            ("d", "A stretch of the map's upper edge, seen at an angle, from farther away."),
            ("e", "A stretch of the map's upper edge, seen at an angle, close up."),
        )
    )
    checks = tuple(
        rp.Check(id=f"q{i}", question=_QUESTION, frames=(fid,), answers=_ANSWERS)
        for i, fid in enumerate(_FRAMES, start=1)
    )
    return rp.PackSpec(
        id=PACK_ID,
        title="Map edge review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for a strategy game. Each frame is a crop, "
            "enlarged by a whole-number factor with no smoothing. Judge only what you can actually see."
        ),
        injects=tuple(INJECTS),
    )


def generate(out_dir: Path, inject: str | None, replica: int = 0) -> list[Path]:
    spec = _spec()
    rp.validate_spec(spec)
    pack_dir = out_dir / PACK_ID / grp._run_token(PACK_ID, inject, replica)
    pack_dir.mkdir(parents=True, exist_ok=True)
    images = _frame_images(inject)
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


def check() -> None:
    """Spec coupling, frame band, determinism, each inject's reach per frame,
    and the clip's countable fit to the terrain."""
    failures: list[str] = []
    spec = _spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    clean = _frame_images(None)
    again = _frame_images(None)
    for frame in spec.frames:
        if rp.changed_pixels(clean[frame.id], again[frame.id]).any():
            failures.append(f"frame {frame.id}: two clean captures differ")
        try:
            scaled, factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
            print(f"frame {frame.id}: {clean[frame.id].shape[1]}x{clean[frame.id].shape[0]} x{factor}")
        except rp.PackError as exc:
            failures.append(str(exc))
    reach, injected = {}, {}
    for name in INJECTS:
        injected[name] = _frame_images(name)
        touched = {}
        for frame in spec.frames:
            mask = rp.changed_pixels(clean[frame.id], injected[name][frame.id])
            n = int(np.count_nonzero(mask))
            if n:
                touched[frame.id] = (n, rp.largest_component_px(mask))
        if not touched:
            failures.append(f"inject {name}: changed no pixels")
        if name != COARSE_INJECT and SPECIFICITY_FRAME in touched:
            failures.append(f"inject {name}: reached the {SPECIFICITY_FRAME} frame")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    expected = {"clip-off": {"a", "b", "d"}, "clip-always": {"c"}}  # the localized injects
    for name, frames in expected.items():
        if set(reach[name]) != frames:
            failures.append(f"inject {name}: reached {sorted(reach[name])}, expected {sorted(frames)}")
        for fid, (_px, comp) in reach[name].items():
            if comp >= reach[COARSE_INJECT].get(fid, (0, 0))[1]:
                failures.append(f"inject {name}: {fid} component {comp}px is not under the coarse inject's")
    bare = _frame_images(None, _no_ruler())
    bare_flat = _frame_images(None, _no_ruler() + _inject_flat_map())
    lines, measured = _measure(clean, bare, bare_flat, injected["clip-off"])
    for line in lines:
        print(f"measure: {line}")
    failures.extend(measured)
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"OK: {PACK_ID} frames couple to checks, land in band, all {len(INJECTS)} injects bite")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inject", choices=sorted(INJECTS))
    parser.add_argument("--replica", type=int, default=0, help="a second or third opaque directory of one run")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return
    for path in generate(args.out_dir, args.inject, args.replica):
        print(f"wrote {path}")
    print(f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
          f"{grp._run_token(PACK_ID, args.inject, args.replica)}")


if __name__ == "__main__":
    main()
