#!/usr/bin/env python3
"""Review pack for Sloped's brush hover outline (GH #306): at high zoom the
outline round a hovered tile is four straight edges through the tile's
projected corners, not a 1-source-pixel staircase magnified into teeth.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md). The
hover outline is a MapView item, so this drives a real offscreen
ViewerWindow, as tools/gen_edge_ticks_review_pack.py does, in Terrain mode
with a size-1 square brush, and grabs the viewport zoomed in to ZOOM.
Needs a configured AoE2:DE install (terrain textures).

The map is grass with every tile from row STEP_ROW down raised one level, so
the row above it carries tiles whose two south corners stand one level up.
Frames, each one hovered tile, cropped round it:
- a: Sloped at elevation step 50%, a flat tile.
- b: Sloped at 50%, a tile with its two south corners one level up.
- c: Sloped at 200%, the same tile (the steepest one-level tile).
- d: Stepped, a flat tile: the specificity frame (Stepped's outline is a
  plain four-point diamond whatever the Sloped code does).

Injects: `wide-brush` (coarse: a size-3 brush, nine tiles outlined),
`no-hover` (no hover outline or fill at all, the blank control) and
`staircase` (the outline built the pre-GH #306 way, one point per screen
column off the painted runs: the "before" render, reaching a-c only). At 200%
the frame c tile is nearly edge-on, so its corner quad is a line and its whole
hover is smaller than the staircase's change: `wide-brush`, not `no-hover`, is
the size the localized inject must stay under.

The highlight fill's pulse is pinned to its paused mid value so captures are
deterministic. How far the corner quad sits from the painted pixels is
countable and pinned by tests/test_sloped_outline_coarse.py, not asked here.

Run:
    tools/gen_hover_outline_review_pack.py --out-dir <neutral dir>
    tools/gen_hover_outline_review_pack.py --out-dir <neutral dir> --replica 1
    tools/gen_hover_outline_review_pack.py --out-dir <neutral dir> --inject staircase
    tools/gen_hover_outline_review_pack.py --check      # writes nothing

Writes <out-dir>/hover/<opaque token>/ (build/review_pack/ by default, gitignored).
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

PACK_ID = "hover"
OUT_DIR = grp.OUT_DIR
GRASS = 0
STEP_ROW = 62
FLAT_TILE = (60, 30)
SLOPED_TILE = (60, STEP_ROW - 1)
SLOPED_SHAPE = (0, 0, 1, 1)  # nw, ne, sw, se in levels
ZOOM = 6.0
# Crop margin round the tile's bounding box, as a fraction of its width.
MARGIN = 0.3

# frame id -> (style, sloped elev step pct, tile)
_FRAMES = {
    "a": ("Sloped", 50, FLAT_TILE),
    "b": ("Sloped", 50, SLOPED_TILE),
    "c": ("Sloped", 200, SLOPED_TILE),
    "d": ("Stepped", 50, FLAT_TILE),
}
SPECIFICITY_FRAME = "d"


def _scenario_file(tmp: Path) -> Path:
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
    from descape.scenario_write import write_scenario

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in loaded.map_manager.terrain:
        tile.terrain_id = GRASS
        tile.elevation = 1 if tile.y >= STEP_ROW else 0
    out = tmp / "hover.aoe2scenario"
    write_scenario(loaded, out, backup=False)
    return out


# ----------------------------------------------------------------- injects


def _inject_no_hover():
    """Coarse: the hover draws nothing."""
    from descape.map_view import MapView

    return [(MapView, "_update_highlight", lambda self, tile_x, tile_y: self._clear_highlight())]


def _staircase_outline(tile_px, d_nw, d_ne, d_sw, d_se):
    """sloped_tile_outline_coarse() as it was before GH #306 (4072c1d7^)."""
    from descape import iso_geometry

    d_min = min(d_nw, d_ne, d_sw, d_se)
    nw, ne, sw, se = d_nw - d_min, d_ne - d_min, d_sw - d_min, d_se - d_min
    cols, run_start, run_len, _raw_len = iso_geometry._sloped_column_runs(tile_px, nw, ne, sw, se)
    cols_list = cols.tolist()
    top = [(c, int(run_start[c])) for c in cols_list]
    bottom = [(c, int(run_start[c]) + int(run_len[c])) for c in cols_list]
    last = cols_list[-1] + 1
    top.append((last, int(run_start[cols_list[-1]])))
    bottom.append((last, int(run_start[cols_list[-1]]) + int(run_len[cols_list[-1]])))
    return tuple(top + bottom[::-1])


def _inject_staircase():
    """The pre-fix staircase outline: the before render."""
    from descape import iso_geometry

    return [(iso_geometry, "sloped_tile_outline_coarse", _staircase_outline)]


def _inject_wide_brush():
    """Coarse: a size-3 brush instead of 1 (a pack flag, no patch)."""
    return [(sys.modules[__name__], "_BRUSH_SIZE", 3)]


INJECTS = {
    "wide-brush": _inject_wide_brush,
    "no-hover": _inject_no_hover,
    "staircase": _inject_staircase,
}
COARSE_INJECT = "wide-brush"
_BRUSH_SIZE = 1


@contextmanager
def _patched(patches):
    import pytest

    with pytest.MonkeyPatch.context() as mp:
        for target, name, new in patches:
            mp.setattr(target, name, new)
        yield


# ----------------------------------------------------------------- capture

_WINDOW = None
_SCENARIO: Path | None = None
_LOADED_PCT: int | None = None


def _window():
    global _WINDOW, _SCENARIO
    if _WINDOW is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        tmp = Path(tempfile.mkdtemp(prefix="hover_pack_"))
        if settings_isolation.pin_install_path() is None:
            raise SystemExit("needs a configured AoE2:DE install: terrain textures")
        settings_isolation.isolate_settings(tmp)
        from testkit.qt_window import ensure_qapp

        ensure_qapp()
        from descape.viewer import ViewerWindow

        _SCENARIO = _scenario_file(tmp)
        _WINDOW = ViewerWindow()
        _WINDOW.resize(1400, 1000)
        _WINDOW.show()
    return _WINDOW


def _show(style: str, pct: int):
    """The map in `style` at Sloped elevation step `pct`, Terrain mode, brush size 1."""
    from PyQt5.QtWidgets import QApplication

    from descape import brush, settings

    global _LOADED_PCT
    window = _window()
    if pct != _LOADED_PCT:
        settings.set_sloped_elev_step_pct(pct)
        window.load_scenario(_SCENARIO)
        if window.scenario is None:
            raise SystemExit("the generated scenario failed to load")
        window.mode_combo.setCurrentText("Terrain")
        _LOADED_PCT = pct
    window.terrain_style_combo.setCurrentText(style)
    QApplication.processEvents()
    mv = window.map_view
    mv.set_brush(_BRUSH_SIZE, brush.BRUSH_SHAPE_SQUARE)
    return mv


def _shape(mv, tile) -> tuple[int, ...]:
    """The tile's corner rises in levels, normalized to its lowest corner."""
    _ox, _oy, corners = mv._sloped_tile_base(*tile)
    step = max(corners) - min(corners)
    return tuple((d - min(corners)) // step if step else 0 for d in corners)


def _hover(mv, tile) -> None:
    from PyQt5.QtWidgets import QApplication

    from descape import map_view_highlight

    map_view_highlight._sloped_outline_polygon.cache_clear()
    mv._highlight_key = None
    mv._update_highlight(*tile)
    QApplication.processEvents()


def _capture(fid: str) -> np.ndarray:
    from PyQt5.QtCore import QRectF
    from PyQt5.QtWidgets import QApplication

    from testkit.qt_capture import qimage_rgb888_to_array

    style, pct, tile = _FRAMES[fid]
    mv = _show(style, pct)
    if style == "Sloped":
        want = (0, 0, 0, 0) if tile == FLAT_TILE else SLOPED_SHAPE
        if _shape(mv, tile) != want:
            raise SystemExit(f"frame {fid}: tile {tile} has shape {_shape(mv, tile)}, expected {want}")
    _hover(mv, tile)
    box = mv._tile_polygon(*tile).boundingRect()
    pad = box.width() * MARGIN
    rect = QRectF(box.left() - pad, box.top() - pad, box.width() + 2 * pad, box.height() + 2 * pad)
    mv.resetTransform()
    mv.scale(ZOOM, ZOOM)
    mv.centerOn(rect.center())
    QApplication.processEvents()
    image = mv.viewport().grab().toImage().convertToFormat(13)  # QImage.Format_RGB888
    pixels = qimage_rgb888_to_array(image)
    dev = mv.mapFromScene(rect).boundingRect()
    if dev.left() < 0 or dev.top() < 0 or dev.right() >= pixels.shape[1] or dev.bottom() >= pixels.shape[0]:
        raise SystemExit(f"frame {fid}: crop {dev} does not fit the {pixels.shape[1]}x{pixels.shape[0]} viewport")
    return pixels[dev.top() : dev.bottom() + 1, dev.left() : dev.right() + 1].copy()


def _pin_pulse():
    """Measurement pin, every run: the fill at its steady paused value."""
    from descape.map_view import MapView

    mid = (MapView.HIGHLIGHT_PULSE_MIN_ALPHA + MapView.HIGHLIGHT_PULSE_MAX_ALPHA) / 2
    return [(MapView, "_pulse_alpha", lambda self: mid)]


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    with _patched(_pin_pulse() + ([] if inject is None else INJECTS[inject]())):
        return {fid: _capture(fid) for fid in _FRAMES}


# --------------------------------------------------------------- the spec

_QUESTION = (
    "A tile of the ground, or a small block of tiles, may be marked by a thin bright outline with a faint tint "
    "inside it. Each tile's outline is shaped roughly like a diamond, though a steep tile's can be squashed into "
    "a thin band or a single line. First describe the outline's sides. Then: is each side a straight line, or "
    "does it run as a staircase of flat steps and risers, each step several pixels long? A thin diagonal line's "
    "own fine one- or two-pixel jaggies count as straight, and the ground texture's blocky pixels underneath do "
    "not count at all. STEPPED if any side is a staircase, STRAIGHT if every side is straight, NO-OUTLINE "
    "if no tile is outlined."
)
_ANSWERS = ("STRAIGHT", "STEPPED", "NO-OUTLINE", "CANNOT-TELL")


def _spec() -> rp.PackSpec:
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption="A close-up of a few ground tiles, seen at an angle.") for fid in _FRAMES)
    checks = tuple(rp.Check(id=f"q{i}", question=_QUESTION, frames=(fid,), answers=_ANSWERS) for i, fid in enumerate(_FRAMES, start=1))
    return rp.PackSpec(
        id=PACK_ID,
        title="Tile outline review",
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
    """Spec coupling, frame band, determinism and each inject's reach per frame."""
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
    reach = {}
    for name in INJECTS:
        injected = _frame_images(name)
        touched = {}
        for frame in spec.frames:
            mask = rp.changed_pixels(clean[frame.id], injected[frame.id])
            n = int(np.count_nonzero(mask))
            if n:
                touched[frame.id] = (n, rp.largest_component_px(mask))
        if not touched:
            failures.append(f"inject {name}: changed no pixels")
        # The blank control removes the hover everywhere, so it reaches the specificity frame by design.
        if name == "staircase" and SPECIFICITY_FRAME in touched:
            failures.append(f"inject {name}: reached the {SPECIFICITY_FRAME} frame")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    if set(reach["staircase"]) != {"a", "b", "c"}:
        failures.append(f"inject staircase: reached {sorted(reach['staircase'])}, expected a, b, c")
    for fid, (_px, comp) in reach["staircase"].items():
        if comp >= reach[COARSE_INJECT].get(fid, (0, 0))[1]:
            failures.append(f"inject staircase: {fid} component {comp}px is not under the coarse inject's")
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
    print(f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory {grp._run_token(PACK_ID, args.inject, args.replica)}")


if __name__ == "__main__":
    main()
