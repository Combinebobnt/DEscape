#!/usr/bin/env python3
"""Review pack for TASK-779 and TASK-802: a building stored half a tile off its
span's parity on both axes draws its art at its stored point, half a tile left
of its footprint outline, its art's columns slice against the footprint as the
same building's on parity would, and a unit on the art's left face line draws
whole.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md). Modelled
on tools/gen_doodad_review_pack.py: the selection outline is a set of MapView
items, so this drives a real offscreen ViewerWindow in Stepped and rasterizes
scene rects 1:1 with testkit.qt_capture. Needs a configured AoE2:DE install
(sprites and terrain).

Frames, all Stepped on flat checkered ground, buildings player 1, knights
player 2. A knight frame is cropped 1.5 tiles each side of its knight (7x),
and holds that one knight:
- a: a Mill at (40.5, 40.5), selected: its outline against its art.
- b: a Mill at (60.5, 30.5) with a knight on tile (59, 30), on the art's left
  face line: a tile whose cover the column slicing decides. The knight faces
  the viewer, head-on.
- c: a Castle at (40.5, 75.5) with a knight on tile (38, 74), on its art's
  left face line too, facing the viewer. A knight a tile further out stands in front either way:
  the Castle's art has no ink in that column at its height (measured).
- d1, d2, d3: a Mill each, with a knight in front of its left face (78, 50),
  behind its back corner (61, 89), wholly hidden, and beside its right face
  (92, 87).
- e: a Mill on parity at (100.0, 60.0), selected: the specificity frame, which
  no inject can change.

Injects: `stored-off` (coarse: TIE_ART_AT_STORED_POINT off, the art back on
its footprint), `unshifted` (localized: the columns sliced from the art's own
left edge, so its leftmost column keeps the building's last key) and
`face-line-off` (localized: TIE_FACE_LINE_IN_FRONT off, the left-column strips
keyed on their own front, so a face-line knight's right half is covered).
`--check` measures, per run, the art's offset from its outline and how much of
each knight's left and right half, and its full ink, the building hides, and
fails when b's and c's knights leave their expected cover band for the clean,
`face-line-off` and `unshifted` runs.

The PACK_ID and every frame/check name are neutral on purpose: frame paths
appear in REVIEW.md, and nothing a reviewer reads may name the subject. So is
the output directory: pass a neutral `--out-dir`, not one under a worktree
named for the task.

Run:
    tools/gen_tie_building_review_pack.py --out-dir <neutral dir>
    tools/gen_tie_building_review_pack.py --out-dir <neutral dir> --replica 1
    tools/gen_tie_building_review_pack.py --out-dir <neutral dir> --inject unshifted
    tools/gen_tie_building_review_pack.py --check      # writes nothing

Writes <out-dir>/structures/<opaque token>/ (build/review_pack/ by default, gitignored).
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

from descape.unit_rotation import facing_to_rotation
from testkit import review_pack as rp
from testkit import settings_isolation
from testkit.render_family import RENDER, patch

PACK_ID = "structures"
OUT_DIR = grp.OUT_DIR
MILL, CASTLE, KNIGHT = 68, 82, 38
BUILDING_PLAYER, UNIT_PLAYER = 1, 2
# (player, const, x, y)
_MILL_A = (BUILDING_PLAYER, MILL, 40.5, 40.5)
_MILL_B = (BUILDING_PLAYER, MILL, 60.5, 30.5)
_KNIGHT_B = (UNIT_PLAYER, KNIGHT, 59.5, 30.5)
_CASTLE_C = (BUILDING_PLAYER, CASTLE, 40.5, 75.5)
_KNIGHT_C = (UNIT_PLAYER, KNIGHT, 38.5, 74.5)
# One Mill per d frame, far apart, so each crop holds one knight: in front of the left face, behind the
# back corner (tile (x1 - 1, y0 - 1), 1.00/0.94 hidden, measured), and beside the right face.
_MILL_D1, _KNIGHT_D1 = (BUILDING_PLAYER, MILL, 80.5, 50.5), (UNIT_PLAYER, KNIGHT, 78.5, 50.5)
_MILL_D2, _KNIGHT_D2 = (BUILDING_PLAYER, MILL, 60.5, 90.5), (UNIT_PLAYER, KNIGHT, 61.5, 89.5)
_MILL_D3, _KNIGHT_D3 = (BUILDING_PLAYER, MILL, 90.5, 85.5), (UNIT_PLAYER, KNIGHT, 92.5, 87.5)
_MILL_E = (BUILDING_PLAYER, MILL, 100.0, 60.0)
# Face-line knights face the viewer, the clearest pose that keeps --check's cover gate; q2/q3 still read
# the wall edge as a cut in every pose tried, so they are untrusted (REVIEW_PACK.md, TASK-813).
_TOWARD_VIEWER = facing_to_rotation(6, 16)
_FACING = {_KNIGHT_B: _TOWARD_VIEWER, _KNIGHT_C: _TOWARD_VIEWER}
_PLACED = (
    _MILL_A, _MILL_B, _KNIGHT_B, _CASTLE_C, _KNIGHT_C,
    _MILL_D1, _KNIGHT_D1, _MILL_D2, _KNIGHT_D2, _MILL_D3, _KNIGHT_D3, _MILL_E,
)
_SELECTED = (_MILL_A, _MILL_E)
# Per frame: the building it is framed on, and its knight (cropped round it; --check measures its cover).
_FRAMES = {
    "a": (_MILL_A, ()),
    "b": (_MILL_B, (_KNIGHT_B,)),
    "c": (_CASTLE_C, (_KNIGHT_C,)),
    "d1": (_MILL_D1, (_KNIGHT_D1,)),
    "d2": (_MILL_D2, (_KNIGHT_D2,)),
    "d3": (_MILL_D3, (_KNIGHT_D3,)),
    "e": (_MILL_E, ()),
}
# A knight frame's crop round the knight's ground point, in tiles of screen width each side, so the
# frame lands at 7x: the silver knight against grey walls is unreadable smaller (TASK-779's 2x Castle frame).
_KNIGHT_CROP_TILES = 1.5
SPECIFICITY_FRAME = "e"
CHECKER = (14, 0)  # DESERT_SAND, GRASS_1: one diamond cell per tile


def _ground(loaded) -> None:
    for tile in loaded.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = CHECKER[(tile.x + tile.y) % 2]


def _scenario_file(tmp: Path, placed, name: str) -> Path:
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
    from descape.scenario_write import write_scenario
    from descape.unit_model import UnitEditModel

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    _ground(loaded)
    model = UnitEditModel(loaded)
    for entry in placed:
        player, const, x, y = entry
        model.add(player, const, x, y, rotation=_FACING.get(entry, 0.0))
    out = tmp / f"{name}.aoe2scenario"
    write_scenario(loaded, out, units=model, backup=False)
    return out


# ----------------------------------------------------------------- injects


def _inject_stored_off():
    """Coarse: every tie building's art back on its footprint centre, the pre-TASK-779 render."""
    return [(RENDER, "TIE_ART_AT_STORED_POINT", False)]


def _inject_unshifted():
    """Localized: a tie's columns sliced from the art's own left edge, so its leftmost column keeps the last key."""
    return [(RENDER, "_tie_column_offset", lambda unit, span_x, span_y, half_w: 0)]


def _inject_face_line_off():
    """Localized: a tie's left-column strips key on their own front again, half covering a face-line unit."""
    return [(RENDER, "TIE_FACE_LINE_IN_FRONT", False)]


INJECTS = {
    "stored-off": _inject_stored_off,
    "unshifted": _inject_unshifted,
    "face-line-off": _inject_face_line_off,
}
COARSE_INJECT = "stored-off"


@contextmanager
def _patched(patches):
    import pytest

    from descape import unit_sprites

    try:
        with pytest.MonkeyPatch.context() as mp:
            for target, name, new in patches:
                patch(mp, target, name, new)
            unit_sprites.clear_caches()
            yield
    finally:
        unit_sprites.clear_caches()


def _transparent(consts):
    """`consts` drawn fully transparent: what they change is their visible ink."""
    from descape import unit_sprites

    real = unit_sprites.sprite_pieces_for

    def clear(unit_const, *args, **kwargs):
        pieces = real(unit_const, *args, **kwargs)
        if unit_const not in consts:
            return pieces
        out = []
        for piece in pieces:
            rgba = piece.draw.rgba.copy()
            rgba[..., 3] = 0
            draw = unit_sprites.SpriteDraw(rgba=rgba, hotspot_x=piece.draw.hotspot_x, hotspot_y=piece.draw.hotspot_y)
            out.append(unit_sprites.SpritePiece(draw=draw, dx=piece.dx, dy=piece.dy, slot=piece.slot))
        return out

    return unit_sprites, "sprite_pieces_for", clear


# ----------------------------------------------------------------- capture


def _int_rect(x0: float, y0: float, x1: float, y1: float):
    from PyQt5.QtCore import QRectF

    left, top = int(np.floor(x0)), int(np.floor(y0))
    return QRectF(left, top, int(np.ceil(x1)) - left, int(np.ceil(y1)) - top)


def _grab(mv, rect) -> np.ndarray:
    from PyQt5.QtWidgets import QApplication

    from testkit.qt_capture import scene_rect_to_array

    QApplication.processEvents()
    return scene_rect_to_array(mv.scene(), rect)


_WINDOW = None
_FILES: dict[str, Path] = {}
_RECTS = None


def _window():
    global _WINDOW
    if _WINDOW is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        tmp = Path(tempfile.mkdtemp(prefix="structures_pack_"))
        if settings_isolation.pin_install_path() is None:
            raise SystemExit("needs a configured AoE2:DE install: sprites and terrain textures")
        settings_isolation.isolate_settings(tmp)
        from testkit.qt_window import ensure_qapp

        ensure_qapp()
        from descape.viewer import ViewerWindow

        _FILES["scene"] = _scenario_file(tmp, _PLACED, "structures")
        _FILES["ground"] = _scenario_file(tmp, (), "ground")
        _WINDOW = ViewerWindow()
        _WINDOW.resize(1400, 1000)
        _WINDOW.show()
    return _WINDOW


def _load(scene: str = "scene", selected=_SELECTED) -> dict[tuple[float, float], object]:
    """Loads a scenario fresh (so patched render code re-renders) in Stepped with
    sprites on, the `selected` buildings selected. Entries by stored (x, y)."""
    window = _window()
    window.show_sprites_action.setChecked(True)
    window.load_scenario(_FILES[scene])
    if window.scenario is None:
        raise SystemExit("the generated scenario failed to load")
    window.mode_combo.setCurrentText("View")
    window.terrain_style_combo.setCurrentText("Stepped")
    window.mode_combo.setCurrentText("Units")
    mv = window.map_view
    entries = {(e.unit.x, e.unit.y): e for e in mv._unit_index.live()}
    chosen = [entries[p[2:]] for p in selected if p[2:] in entries]
    window._selection = [(e.player_id, e.unit.reference_id) for e in chosen]
    mv.set_unit_selection(chosen)
    return entries


def _rects():
    """Frame rects from the CLEAN outlines, so every run crops the same scene px."""
    global _RECTS
    if _RECTS is None:
        mv = _window().map_view
        entries = _load()
        half_w = mv._iso_proj.half_w
        rects = {}
        for fid, (building, knights) in _FRAMES.items():
            if knights:
                sx, sy = _scene_point(mv, *knights[0][2:])
                reach = _KNIGHT_CROP_TILES * 2 * half_w
                # Square: the knight and the art above it rise well over its ground point.
                rects[fid] = _int_rect(sx - reach, sy - reach * 1.6, sx + reach, sy + reach * 0.4)
                continue
            b = mv._unit_path(entries[building[2:]]).boundingRect()
            # The art rises well above its footprint and sits up to half a tile left of it.
            left, right = b.left() - b.width() * 0.6, b.right() + b.width() * 0.35
            rects[fid] = _int_rect(left, b.top() - b.height() * 1.4, right, b.bottom() + b.height() * 0.45)
        _RECTS = rects
    return _RECTS


def _built(inject: str | None, extra=()) -> list:
    return ([] if inject is None else INJECTS[inject]()) + list(extra)


def _frame_images(inject: str | None, extra=(), scene: str = "scene", selected=_SELECTED) -> dict[str, np.ndarray]:
    rects = _rects()
    mv = _window().map_view
    with _patched(_built(inject, extra)):
        _load(scene, selected)
        return {fid: _grab(mv, rects[fid]) for fid in _FRAMES}


# --------------------------------------------------------------- measurement


def _outline_offset(inject: str | None) -> dict[str, str]:
    """Per selected frame: how far the art's left-right middle sits from its
    outline's, in tiles of screen width (negative is left), from the art's
    ink against bare ground and the outline polygons."""
    mv = _window().map_view
    half_w = mv._iso_proj.half_w
    unselected = _frame_images(inject, selected=())
    ground = _frame_images(None, scene="ground", selected=())
    with _patched(_built(inject)):
        entries = _load()
        polys = {fid: mv._unit_polygons_for(entries[_FRAMES[fid][0][2:]]) for fid in ("a", "e")}
    out = {}
    for fid in ("a", "e"):
        art = rp.changed_pixels(unselected[fid], ground[fid])
        cols = np.nonzero(art.any(axis=0))[0]
        xs = [x for poly in polys[fid] for x, _y in poly]
        rect = _rects()[fid]
        outline_mid = (min(xs) + max(xs)) / 2 - rect.left()
        art_mid = (cols.min() + cols.max()) / 2 if len(cols) else float("nan")
        out[fid] = f"art middle {(art_mid - outline_mid) / (2 * half_w):+.2f} tiles from the outline's"
    return out


def _knight_cover(inject: str | None) -> dict[str, tuple[float, float, float, int, int]]:
    """Per knight frame: the share of its left and right half (its own two screen columns) the
    building hides, then the share of its full ink, and how many of its ink px lie outside those
    columns and how many of those are hidden (they slice with the next strip, so a reviewer may see
    a cut there)."""
    shown = _frame_images(inject)
    no_knight = _frame_images(inject, [_transparent({KNIGHT})])
    no_building = _frame_images(inject, [_transparent({MILL, CASTLE})])
    neither = _frame_images(inject, [_transparent({MILL, CASTLE, KNIGHT})])
    mv = _window().map_view
    out = {}
    for fid, (_building, knights) in _FRAMES.items():
        if not knights:
            continue
        visible = rp.changed_pixels(shown[fid], no_knight[fid])
        alone = rp.changed_pixels(no_building[fid], neither[fid])
        rect = _rects()[fid]
        (_player, _const, x, y), = knights
        sx, _sy = _scene_point(mv, x, y)
        cx = round(sx - rect.left())
        half = mv._iso_proj.half_w
        sides = []
        for lo, hi in ((cx - half, cx), (cx, cx + half)):
            a = int(np.count_nonzero(alone[:, max(0, lo):hi]))
            v = int(np.count_nonzero(visible[:, max(0, lo):hi] & alone[:, max(0, lo):hi]))
            sides.append((1 - v / a) if a else float("nan"))
        # The frame holds this one knight, so its whole `alone` mask is the knight's ink.
        ink = int(np.count_nonzero(alone))
        whole = 1 - int(np.count_nonzero(visible & alone)) / ink if ink else float("nan")
        outside = alone.copy()
        outside[:, max(0, cx - half):cx + half] = False
        out_ink = int(np.count_nonzero(outside))
        out_hidden = out_ink - int(np.count_nonzero(visible & outside))
        out[fid] = (sides[0], sides[1], whole, out_ink, out_hidden)
    return out


# Per inject, the face-line frames' cover gate: (left lo, left hi, right lo, right hi). Clean also
# allows no ink outside the knight's columns. Probe numbers sit well inside each band (TASK-813).
_FACE_LINE_FRAMES = ("b", "c")
_COVER_GATE = {
    None: (0.0, 0.05, 0.0, 0.05),
    "face-line-off": (0.0, 0.05, 0.90, 1.0),
    "unshifted": (0.70, 1.0, 0.0, 0.05),
}


def _cover_failures(inject: str | None, cover) -> list[str]:
    if inject not in _COVER_GATE:
        return []
    l_lo, l_hi, r_lo, r_hi = _COVER_GATE[inject]
    failures = []
    for fid in _FACE_LINE_FRAMES:
        left, right, _whole, out_ink, _out_hidden = cover[fid]
        # A nan (no ink in a column) fails both comparisons, so it fails the gate too.
        if not (l_lo <= left <= l_hi and r_lo <= right <= r_hi):
            failures.append(
                f"{inject or 'clean'} {fid}: knight hidden left {left:.2f} right {right:.2f}, "
                f"outside [{l_lo}, {l_hi}] / [{r_lo}, {r_hi}]"
            )
        if inject is None and out_ink:
            failures.append(f"clean {fid}: {out_ink}px of knight ink outside its columns")
    return failures


def _scene_point(mv, x: float, y: float) -> tuple[float, float]:
    from descape import iso_geometry

    return iso_geometry.map_point_to_screen(x, y, 0, mv._iso_proj)


def _measure(inject: str | None) -> tuple[list[str], list[str]]:
    """The measure lines, and the face-line cover gate's failures for this run."""
    lines = [f"{fid}: {line}" for fid, line in _outline_offset(inject).items()]
    cover = _knight_cover(inject)
    for fid, (left, right, whole, out_ink, out_hidden) in cover.items():
        _player, _const, x, y = _FRAMES[fid][1][0]
        lines.append(
            f"{fid}: ({x:g}, {y:g}) hidden left {left:.2f} right {right:.2f}, whole {whole:.2f}; "
            f"ink outside its columns {out_ink}px, {out_hidden} hidden"
        )
    return lines, _cover_failures(inject, cover)


# --------------------------------------------------------------- the spec


def _spec() -> rp.PackSpec:
    frames = tuple(
        rp.Frame(fid, f"{fid}.png", "raw", caption=caption)
        for fid, caption in (
            ("a", "One building on open ground, selected, angled view."),
            ("b", "A mounted soldier and a building, angled view."),
            ("c", "A mounted soldier and a larger building, angled view."),
            ("d1", "A mounted soldier and a building, angled view."),
            ("d2", "A mounted soldier and a building, angled view."),
            ("d3", "A mounted soldier and a building, angled view."),
            ("e", "Another building on open ground, selected, angled view."),
        )
    )
    outline = (
        "A selected building has a bright coloured outline drawn on the ground, made of diamond-shaped cells "
        "with a translucent fill; the building's artwork is drawn around and over it. First describe where the "
        "artwork's walls meet the ground, and where its left-most and right-most points at ground level lie "
        "relative to the outline's left and right corners. Then: does the artwork's base sit centred "
        "left-to-right on the outline? CENTRED if the base's left-right middle is within about a quarter of one "
        "outline cell's width of the outline's middle, LEFT if the base sits clearly further left than the "
        "outline (about half a cell's width or more), RIGHT if clearly further right, NONE if there is no "
        "outline or no building. Judge the walls' base, not roofs, trim lines on the roof or shadows."
    )
    cover = (
        "A mounted soldier stands in the lower middle of the image, next to a building, in front of it or "
        "behind it; the building may hide part or all of it. Look for the whole soldier: the horse's legs and "
        "head, the rider, any weapon. First describe which parts of the soldier you can see and "
        "which parts the building's artwork is drawn over. Then: which part of the soldier is hidden behind the "
        "building? Left and right here mean the sides of the image, never the rider's own left or right. NONE if "
        "the whole soldier is drawn in front of the building, LEFT-SIDE if only part of the soldier's half nearer "
        "the image's left edge is hidden while its half nearer the right edge is in front, RIGHT-SIDE if only part "
        "or all of its half nearer the image's right edge is hidden while its half nearer the left edge is in "
        "front, MOST if the building hides most of both halves or all of the soldier, so that little or nothing "
        "of it shows. A straight vertical edge where the soldier stops "
        "being drawn is the building drawn over it."
    )
    cover_answers = ("NONE", "LEFT-SIDE", "RIGHT-SIDE", "MOST", "CANNOT-TELL")
    checks = (
        rp.Check(id="q1", question=outline, frames=("a",), answers=("CENTRED", "LEFT", "RIGHT", "NONE", "CANNOT-TELL")),
        rp.Check(id="q2", question=cover, frames=("b",), answers=cover_answers),
        rp.Check(id="q3", question=cover, frames=("c",), answers=cover_answers),
        rp.Check(id="q4", question=cover, frames=("d1",), answers=cover_answers),
        rp.Check(id="q6", question=cover, frames=("d2",), answers=cover_answers),
        rp.Check(id="q7", question=cover, frames=("d3",), answers=cover_answers),
        rp.Check(id="q5", question=outline, frames=("e",), answers=("CENTRED", "LEFT", "RIGHT", "NONE", "CANNOT-TELL")),
    )
    return rp.PackSpec(
        id=PACK_ID,
        title="Map building placement review",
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
    and the measurements each run's answers rest on."""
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
            scaled, _f = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))
    lines, gate = _measure(None)
    for line in lines:
        print(f"measure: clean {line}")
    failures += gate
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
        if SPECIFICITY_FRAME in touched:
            failures.append(f"inject {name}: reached the specificity frame")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
        lines, gate = _measure(name)
        for line in lines:
            print(f"measure: {name} {line}")
        failures += gate
    coarse = reach[COARSE_INJECT]
    for name, touched in reach.items():
        if name == COARSE_INJECT:
            continue
        for fid, (_px, comp) in touched.items():
            if comp >= coarse.get(fid, (0, 0))[1]:
                failures.append(f"inject {name}: {fid} component {comp}px is not under the coarse inject's")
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
