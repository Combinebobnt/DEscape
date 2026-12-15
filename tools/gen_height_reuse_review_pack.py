#!/usr/bin/env python3
"""Review pack for the sprite memo's height-only reuse: after a ground height
edit, a sprite whose key differs from its memo entry only in its height sample
is moved to the new ground (render_sprites._reanchor_contribution()) instead
of being resolved again.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md), kept as
its own script like tools/gen_clipped_sprite_review_pack.py. Each frame builds
the app's own Stepped or Sloped chunk cache on the starting ground, builds its
level (the memo fills), edits the tile heights, runs refresh_wholesale() and
renders the rebuilt level: the edited frames go through the re-anchor path,
the control frame's ground does not change (exact memo hits only). Needs a
configured AoE2:DE install and the built kernel.

--check asserts every clean frame is byte-identical to a fresh cache built on
the edited ground, that each edited frame's rebuild re-anchored sprites with
zero full resolves, and prints each inject's reach.

Run:
    tools/gen_height_reuse_review_pack.py --out-dir /tmp/review
    tools/gen_height_reuse_review_pack.py --out-dir /tmp/review --inject stale-height
    tools/gen_height_reuse_review_pack.py --out-dir /tmp/review --replica 1
    tools/gen_height_reuse_review_pack.py --check      # writes nothing
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np
import pytest

from descape import (
    asset_source,
    composite_backend,
    iso_geometry,
    render_cache,
    render_iso,
    render_paint,
    render_sloped,
    render_sprites,
    unit_sprites,
)
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from testkit import review_pack as rp
from testkit.render_family import set_render_global

PACK_ID = "standing_objects"
OUT_DIR = grp.OUT_DIR
CASTLE = 82  # 4x4 footprint: its art is sliced into several column runs
TOWER = 79  # Watch Tower: one tile, tall art
GRASS = 0
# Footprint low corner, mid-map.
OX = OY = 60


def _cheb(x: int, y: int, x0: int, y0: int, x1: int, y1: int) -> int:
    """Chebyshev distance from tile (x, y) to the rectangle [x0..x1] x [y0..y1]."""
    return max(x0 - x, 0, x - x1, y0 - y, 0, y - y1)


def _flat(_x: int, _y: int) -> int:
    return 0


HILL = 4


def _castle_plateau(x: int, y: int) -> int:
    """HILL levels under and round the castle, falling one level per ring beyond two rings."""
    return max(0, HILL - max(0, _cheb(x, y, OX, OY, OX + 3, OY + 3) - 2))


def _tower_hill(x: int, y: int) -> int:
    return max(0, HILL - max(0, _cheb(x, y, OX, OY, OX, OY) - 1))


# frame id -> (const, unit point, ground before, ground after, style, mip)
_FRAMES = {
    "castle_stepped": (CASTLE, (OX + 2.0, OY + 2.0), _flat, _castle_plateau, "stepped", 0),
    "castle_sloped": (CASTLE, (OX + 2.0, OY + 2.0), _flat, _castle_plateau, "sloped", -1),
    "tower_sloped": (TOWER, (OX + 0.5, OY + 0.5), _flat, _tower_hill, "sloped", 0),
    "control": (CASTLE, (OX + 2.0, OY + 2.0), _flat, _flat, "stepped", 0),
}
SPECIFICITY_FRAME = "control"
EDITED = tuple(fid for fid in _FRAMES if fid != SPECIFICITY_FRAME)


def _scenario(const: int, point: tuple[float, float], ground):
    base = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in base.map_manager.terrain:
        tile.elevation, tile.terrain_id = ground(tile.x, tile.y), GRASS
    units = [[] for _ in base.unit_manager.units]
    units[0].append(SimpleNamespace(
        unit_const=const, x=point[0], y=point[1], z=0.0, rotation=0.0,
        reference_id=8000, status=2, garrisoned_in_id=-1,
    ))
    return SimpleNamespace(
        map_manager=base.map_manager,
        unit_manager=SimpleNamespace(units=units),
        team_indices=base.team_indices,
        player_colors=base.player_colors,
        _base=base,
    )


def _cache(scn, style: str):
    mm = scn.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scn)
        return render_cache.IsoChunkCache(scn, elevations, proj, tile_px, sprites=True)
    pct = iso_geometry.ELEV_STEP_DEFAULT_PCT
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scn, elev_step_pct=pct)
    return render_cache.SlopedChunkCache(scn, elevations, corner_rise, proj, tile_px, sprites=True, elev_step_pct=pct)


# Past the castle's art round its footprint at mip 0, scaled by the level's own tile size.
_REACH_UP, _REACH_DOWN, _REACH_SIDE = 330, 120, 200


def _box(cache, mip: int, const: int) -> tuple[int, int, int, int]:
    proj = cache._level(mip).proj
    span = 3 if const == CASTLE else 0
    tiles = [(OX, OY), (OX + span, OY), (OX, OY + span), (OX + span, OY + span)]
    x0, y0, x1, y1 = grp._tiles_bbox_px(proj, tiles, HILL)
    s = cache.mip_tile_px(mip) / cache.mip_tile_px(0)
    up, down, side = int(_REACH_UP * s), int(_REACH_DOWN * s), int(_REACH_SIDE * s)
    if const == TOWER:
        side = side // 2
    return max(0, x0 - side), max(0, y0 - up), x1 + side, y1 + down


def _apply(scn, ground) -> None:
    for tile in scn.map_manager.terrain:
        tile.elevation = ground(tile.x, tile.y)


def _edited(frame_id: str, counts: dict | None = None) -> np.ndarray:
    """The frame through the edit path: build, edit heights, refresh_wholesale(), render."""
    const, point, before, after, style, mip = _FRAMES[frame_id]
    scn = _scenario(const, point, before)
    cache = _cache(scn, style)
    cache._level(mip)
    _apply(scn, after)
    mm = scn.map_manager
    refreshed = cache.refresh_wholesale(range(mm.map_width * mm.map_height))
    if after is not before and refreshed is not True:
        raise SystemExit(f"{frame_id}: refresh_wholesale() did not refresh in place")
    calls = {"resolve": 0, "reanchor": 0}
    real_resolve, real_reanchor = render_sprites._resolve_unit_sprite, render_sprites._reanchor_contribution

    def resolve(*a, **k):
        calls["resolve"] += 1
        return real_resolve(*a, **k)

    def reanchor(contribution, *a, **k):
        out = real_reanchor(contribution, *a, **k)
        calls["reanchor"] += out is not contribution
        return out

    with pytest.MonkeyPatch.context() as mp:
        set_render_global(mp, "_resolve_unit_sprite", resolve)
        set_render_global(mp, "_reanchor_contribution", reanchor)
        cache._level(mip)
    if counts is not None:
        counts[frame_id] = calls
    return cache._composite_rect(mip, *_box(cache, mip, const))


def _fresh(frame_id: str) -> np.ndarray:
    """The same frame from a cache built on the edited ground: no memo to reuse."""
    const, point, _before, after, style, mip = _FRAMES[frame_id]
    cache = _cache(_scenario(const, point, after), style)
    return cache._composite_rect(mip, *_box(cache, mip, const))


# ----------------------------------------------------------------- injects
# Each wraps the real re-anchor so only a re-anchored contribution changes:
# the control frame (exact hits only) is out of every inject's reach by construction.


def _inject_stale_height():
    """COARSE: the memo's contribution is reused as is, at the old ground height."""
    return lambda contribution, *a, **k: contribution


def _inject_stale_rise():
    """Moved to the new height, but every entry keeps the old ground rise, which the cover step reads."""
    real = render_sprites._reanchor_contribution

    def reanchor(contribution, *a, **k):
        out = real(contribution, *a, **k)
        if out is contribution:
            return out
        old_rise = contribution[5][3]
        flat: list = [out[0], out[1]]
        for key, bbox, start, stop in render_sprites.contribution_runs(out):
            flat += (key, bbox, stop - start)
            flat += [(e[0], e[1], e[2], old_rise, e[4]) for e in out[start:stop]]
        return tuple(flat)

    return reanchor


def _inject_clipped_slice():
    """LOCALIZED: a re-anchored sliced sprite loses its last column run."""
    real = render_sprites._reanchor_contribution

    def reanchor(contribution, *a, **k):
        out = real(contribution, *a, **k)
        if out is contribution:
            return out
        runs = list(render_sprites.contribution_runs(out))
        if len(runs) < 2:
            return out
        flat: list = [out[0], out[1]]
        for key, bbox, start, stop in runs[:-1]:
            flat += (key, bbox, stop - start)
            flat += list(out[start:stop])
        return tuple(flat)

    return reanchor


INJECTS = {
    "stale-height": _inject_stale_height,
    "stale-rise": _inject_stale_rise,
    "clipped-slice": _inject_clipped_slice,
}
COARSE_INJECT = "stale-height"
LOCALIZED_INJECT = "clipped-slice"


@contextmanager
def _patched(inject: str | None):
    try:
        with pytest.MonkeyPatch.context() as mp:
            if inject is not None:
                set_render_global(mp, "_reanchor_contribution", INJECTS[inject]())
            unit_sprites.clear_caches()
            yield
    finally:
        unit_sprites.clear_caches()


# --------------------------------------------------------------- the spec


def _spec() -> rp.PackSpec:
    frames = tuple(
        rp.Frame(fid, f"{fid}.png", "raw", caption=caption)
        for fid, caption in (
            ("castle_stepped", "A large building on a raised area of grass, the ground built in flat steps."),
            ("castle_sloped", "A large building on a raised area of grass, the ground drawn as smooth slopes."),
            ("tower_sloped", "A tall, narrow tower on a grassy hill, the ground drawn as smooth slopes."),
            ("control", "A large building standing on level grass."),
        )
    )
    seated = (
        "Look at the object in the middle of the frame and at where its base meets the ground. First describe it: "
        "where does the bottom of the object end, what ground surrounds that, and is any of the ground in front of "
        "the object (lower in the frame) drawn over the object's lower part? Then the closed question. SEATED if "
        "the object's base rests on the ground surface it stands on, with its lower walls or foot fully shown down "
        "to that surface. SUNK if the object's lower part is hidden by the ground around or in front of it, as if "
        "set down into a pit, or ground surface is drawn across the object's lower walls. FLOATING if the object's "
        "base sits clearly above the ground surface under it, with ground visible in a gap beneath it. Do not count "
        "the object's own shadow, and do not count ground that is in front of the object but lower than its base."
    )
    whole = (
        "Look at the object in the middle of the frame, from its left edge to its right edge. First describe its "
        "outline and surface: is it one continuous object across its whole width? Then the closed question: is any "
        "part of the object missing over a band bounded by a long, dead-straight vertical line, with plain ground "
        "or empty background shown where the object would continue? Do not count the object's own vertical walls, "
        "towers, gaps between battlements or its shadow. WHOLE if no such band is missing, CUT if one is."
    )
    answers_seated = ("SEATED", "SUNK", "FLOATING", "CANNOT-TELL")
    answers_whole = ("WHOLE", "CUT", "CANNOT-TELL")
    checks = (
        rp.Check(id="base_a", question=seated, frames=("castle_stepped",), answers=answers_seated),
        rp.Check(id="base_b", question=seated, frames=("castle_sloped",), answers=answers_seated),
        rp.Check(id="base_c", question=seated, frames=("tower_sloped",), answers=answers_seated),
        rp.Check(id="base_d", question=seated, frames=("control",), answers=answers_seated),
        rp.Check(id="width_a", question=whole, frames=("castle_stepped",), answers=answers_whole),
        rp.Check(id="width_b", question=whole, frames=("castle_sloped",), answers=answers_whole),
        rp.Check(id="width_d", question=whole, frames=("control",), answers=answers_whole),
    )
    return rp.PackSpec(
        id=PACK_ID,
        title="Standing object review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for a strategy game, seen from above at an angle: "
            "the ground is a grid of diamond-shaped tiles, and the bottom of a frame is nearest the viewer. Each "
            "frame is a crop, enlarged by a whole-number factor with no smoothing. Judge only what you can "
            "actually see."
        ),
        injects=tuple(INJECTS),
    )


def _frame_images(inject: str | None, counts: dict | None = None) -> dict[str, np.ndarray]:
    with _patched(inject):
        return {frame_id: _edited(frame_id, counts) for frame_id in _FRAMES}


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
    """Spec coupling, frame band, clean == fresh cache byte for byte, the re-anchor
    path actually taken on every edited frame, and each inject's reach."""
    failures: list[str] = []
    spec = _spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    counts: dict = {}
    clean = _frame_images(None, counts)
    for frame in spec.frames:
        fresh = _fresh(frame.id)
        if not np.array_equal(clean[frame.id], fresh):
            failures.append(f"{frame.id}: the edited render differs from a fresh cache's")
        c = counts[frame.id]
        print(f"walk: {frame.id} {clean[frame.id].shape[1]}x{clean[frame.id].shape[0]} resolves {c['resolve']} "
              f"re-anchors {c['reanchor']}")
        if frame.id in EDITED and (c["resolve"] or not c["reanchor"]):
            failures.append(f"{frame.id}: rebuild did not take the re-anchor path only")
        if frame.id == SPECIFICITY_FRAME and (c["resolve"] or c["reanchor"]):
            failures.append(f"{frame.id}: control rebuild was not exact hits only")
        try:
            scaled, _f = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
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
        if SPECIFICITY_FRAME in touched:
            failures.append(f"inject {name}: reached the specificity frame")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    for name, frame_ids in (
        ("stale-height", EDITED),
        ("stale-rise", ("castle_stepped", "castle_sloped")),
        ("clipped-slice", ("castle_stepped", "castle_sloped")),
    ):
        failures += [f"inject {name}: did not reach {fid}" for fid in frame_ids if fid not in reach[name]]
    coarse = reach[COARSE_INJECT]
    failures += [
        f"inject {LOCALIZED_INJECT}: {fid} component {comp} not under the coarse one's"
        for fid, (_px, comp) in reach[LOCALIZED_INJECT].items()
        if fid in coarse and comp >= coarse[fid][1]
    ]
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"OK: {PACK_ID} frames couple to checks, land in band, match fresh caches, all {len(INJECTS)} injects bite")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inject", choices=sorted(INJECTS))
    parser.add_argument("--replica", type=int, default=0, help="a second or third opaque directory of the same run")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if asset_source.get_install_path() is None:
        raise SystemExit("needs a configured AoE2:DE install: unit sprites and terrain textures")
    if composite_backend.native is None:
        raise SystemExit(f"needs the native kernel live: {composite_backend.describe()}")
    if args.check:
        check()
        return
    for path in generate(args.out_dir, args.inject, args.replica):
        print(f"wrote {path}")
    print(
        f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
        f"{grp._run_token(PACK_ID, args.inject, args.replica)} -- record that pairing OUTSIDE the pack"
    )


if __name__ == "__main__":
    main()
