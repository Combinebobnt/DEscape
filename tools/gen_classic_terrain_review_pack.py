#!/usr/bin/env python3
"""Review pack for the 1999 game's own ground (Age of Kings / The Conquerors
terrain.drs, built into square textures by descape/terrain_mosaic.py): edges
between ground types through the copied blendomatic, the 6 x 6 and 3 x 3 tile
patterns repeating at the fixed 10-tile span, the Minimap's colours and a
1.20-data file's look. Needs the 1999 install (AOC_INSTALL_PATH or the
configured one), examples/atilla_1.scn and examples/wallace_5.scn.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md), Qt-free:
off-engine Stepped renders under the `aoc` game data, its derived root built
first (legacy_content.ensure_root()), textures and blending on.

Frames:
- a: atilla_1.scn where grass, dirt, road, forest floor, sand and water meet,
  no objects.
- b: a 36 x 36 field of Farm (terrain 7, a 6 x 6 tile pattern) on the blank template.
- c: the same of Farm Cnst1 (29, 3 x 3).
- d: the same of Grass 3 (9, 10 x 10: no wrap break can exist), the specificity frame.
- e: per ground type of frame a, a texture patch beside its Minimap colour
  (minimap.minimap_rgb() at one of its tiles).
- f: wallace_5.scn with its objects (an Age of Kings file under the 1999 art).

The b and c checks have no pre-registered clean answer: they are the
measurement of the wrap break at the 10-tile span (D8), trusted only when the
`even-span` run (each farm texture rebuilt at a span its pattern divides, so
no break) answers NO-SEAM and `fine-1` (the same texture with one half rolled
by half a tile, a larger break) answers SEAM.

Runs (PARTS has what each part does; --check renders every part alone and
holds it to its own exact frames, PART_REACH):
- `coarse-1`: no-blend, palette-map.
- `coarse-2`: swap.
- `fine-1`: break-6, break-3.
- `even-span`: even-6, even-3 (the inverted control: removes the break).
The fine run's breaks are one line per span through a field (it changes about
half of b and c in pixels, since the roll moves half the texture, but its
symptom is those lines); no coarse run reaches b or c, so fine is held to its
own bound only (FINE_BOUNDS). --check also serves Farm's own texture through
the stand-in path (`same-6`) and asserts it equals the clean frame, so the
seam runs differ from clean in the span or the break alone.

Run:
    tools/gen_classic_terrain_review_pack.py --out-dir <neutral dir>
    ... --replica 1 | --inject coarse-1 | --check (writes nothing)

Writes <out-dir>/fields_k/<opaque token>/ (build/review_pack/ by default, gitignored).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from testkit import review_pack as rp
from testkit import settings_isolation

PACK_ID = "fields_k"
OUT_DIR = grp.OUT_DIR
GAME = "aoc"
SYNTH = "synth"
ATTILA = "atilla_1.scn"
WALLACE = "wallace_5.scn"
FARM, FARM_CNST, GRASS3, DIRT = 7, 29, 9, 6
GRASS, WATER = 0, 1
FIELD = 36  # tiles a side
# terrain id -> the field's low corner on the blank template, along the diagonal
FIELDS = {FARM: (4, 4), FARM_CNST: (42, 42), GRASS3: (80, 80)}
# frame id -> (source, centre map point, (width, height) px), the same box on every run
FRAMES = {
    "a": (ATTILA, (28.0, 126.0), (1100, 560)),
    "b": (SYNTH, (4 + FIELD / 2, 4 + FIELD / 2), (1080, 540)),
    "c": (SYNTH, (42 + FIELD / 2, 42 + FIELD / 2), (1080, 540)),
    "d": (SYNTH, (80 + FIELD / 2, 80 + FIELD / 2), (1080, 540)),
    "f": (WALLACE, (22.0, 48.0), (1200, 680)),
}
GROUND = "d"
SWATCH_PX = 150
SWATCH_GAP = 20

PARTS = {
    "no-blend": "blending off: every edge between two ground types a hard tile step",
    "palette-map": "the Minimap colours each ground by the keyword palette, not its texture's average",
    "swap": "grass and water draw each other's texture (and Minimap colour)",
    "break-6": "Farm's texture has its right half rolled down by half a tile: a second, larger break",
    "break-3": "Farm Cnst1's likewise",
    "even-6": "Farm's texture rebuilt at a 12-tile span, which 6 divides: no wrap break",
    "even-3": "Farm Cnst1's likewise (3 divides 12)",
}
PART_REACH = {
    "no-blend": {"a", "f"}, "palette-map": {"e"}, "swap": {"a", "e", "f"},
    "break-6": {"b"}, "break-3": {"c"}, "even-6": {"b"}, "even-3": {"c"},
}
BUNDLES = {
    "coarse-1": ("no-blend", "palette-map"),
    "coarse-2": ("swap",),
    "fine-1": ("break-6", "break-3"),
    "even-span": ("even-6", "even-3"),
}
INJECTS = tuple(BUNDLES)
EVEN_SPAN = 12
_STAND_IN = {"break-6": FARM, "break-3": FARM_CNST, "even-6": FARM, "even-3": FARM_CNST, "same-6": FARM}
# --check only: Farm's own texture served through the stand-in path must equal the clean frame.
FAITHFUL = "same-6"


# ------------------------------------------------------------------ the data

_STATE: dict = {}


def _setup() -> None:
    """Pins the installs, isolates settings, builds the derived root and activates the game, once per process."""
    if _STATE:
        return
    from descape import legacy_content

    install = legacy_content.install_path()
    if install is None:
        raise SystemExit("needs the 1999 game's install: set AOC_INSTALL_PATH")
    for source in (ATTILA, WALLACE):
        if not (ROOT / "examples" / source).is_file():
            raise SystemExit(f"needs examples/{source}")
    os.environ["AOC_INSTALL_PATH"] = str(install)
    settings_isolation.pin_install_path()
    settings_isolation.isolate_settings(Path(tempfile.mkdtemp(prefix="fields_pack_")) / "config")
    from descape import asset_source, game_dataset

    if legacy_content.ensure_root(install) is None:
        raise SystemExit(f"the derived root of {install} did not build")
    asset_source.clear_install_caches(None)
    game_dataset.set_active(GAME)
    from descape import render_paint

    _STATE["install"] = install
    mm = _synth().map_manager
    _STATE["field_tile_px"] = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)


def _source_texture(terrain_id: int, span: int | None = None) -> np.ndarray:
    """terrain_id's square texture rebuilt from its terrain.drs frames at `span` tiles, 96 px a tile."""
    from descape import asset_source, legacy_content, terrain_mosaic

    key = ("source", terrain_id, span)
    if key not in _STATE:
        archive, palette = legacy_content.terrain_archive(_STATE["install"])
        slp_id = int(asset_source._terrain_texture_map()[terrain_id].removeprefix("slp_").removesuffix(".png"))
        _STATE[key] = terrain_mosaic.square_texture(legacy_content.terrain_frames(archive, slp_id, palette), span=span)
    return _STATE[key]


def _stand_in(part: str, tile_px: int) -> np.ndarray:
    """The texture a seam part serves for its terrain, at tile_px a tile, prefiltered as Stepped's own is."""
    from PIL import Image

    from descape import asset_source, terrain_mosaic

    terrain_id = _STAND_IN[part]
    if part.startswith("even"):
        source, span = _source_texture(terrain_id, EVEN_SPAN), EVEN_SPAN
    else:
        source, span = _source_texture(terrain_id).copy(), asset_source.TERRAIN_TEXTURE_SPAN
        if part.startswith("break"):
            half, shift = source.shape[1] // 2, terrain_mosaic.SOURCE_TILE_PX // 2
            source[:, half:] = np.roll(source[:, half:], shift, axis=0)
    # The file path's own resize and prefilter, so only the span or the break differs (--check's same-6 proves it).
    return asset_source.angled_prefilter(asset_source._sized_texture(Image.fromarray(np.ascontiguousarray(source)), span * tile_px))


def _synth():
    """The blank template on flat dirt, holding the three square fields."""
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in loaded.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = DIRT
        for terrain_id, (x0, y0) in FIELDS.items():
            if x0 <= tile.x < x0 + FIELD and y0 <= tile.y < y0 + FIELD:
                tile.terrain_id = terrain_id
    return loaded


def _real(name: str):
    from descape.scenario_io import load_map_and_units

    return load_map_and_units(str(ROOT / "examples" / name))


# ----------------------------------------------------------------- injects


@contextlib.contextmanager
def _patched(parts: tuple[str, ...]):
    """The run's module-attribute patches, put back afterwards, the install caches dropped on both sides."""
    from descape import asset_source

    saved = []

    def patch(module, name, value) -> None:
        saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    if "no-blend" in parts:
        patch(asset_source, "get_blendomatic", functools.lru_cache(maxsize=1)(lambda: None))
    if "palette-map" in parts:
        patch(asset_source, "terrain_average_color_if_loaded", lambda terrain_id: None)
    served = {_STAND_IN[p]: p for p in parts if p in _STAND_IN}
    if "swap" in parts or served:
        path_for, array_for = asset_source.get_terrain_texture_path, asset_source.get_terrain_texture_array
        swapped = {GRASS: WATER, WATER: GRASS} if "swap" in parts else {}
        # Sized for the fields' map; another map's Farm tiles under a seam part are off every frame (--check's reach).
        tile_px = _STATE["field_tile_px"]

        def path(terrain_id):
            return None if terrain_id in served else path_for(swapped.get(terrain_id, terrain_id))

        def array(terrain_id):
            if terrain_id in served:
                return _stand_in(served[terrain_id], tile_px)
            return array_for(terrain_id)

        patch(asset_source, "get_terrain_texture_path", functools.lru_cache(maxsize=256)(path))
        patch(asset_source, "get_terrain_texture_array", functools.lru_cache(maxsize=16)(array))
    asset_source.clear_install_caches(None)
    try:
        yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)
        asset_source.clear_install_caches(None)


# ------------------------------------------------------------------ capture


def _render(scenario, sprites: bool) -> tuple[np.ndarray, object]:
    from descape import render_iso

    img, _elev, proj = render_iso.render_terrain_iso_with_proj(scenario, with_units=sprites, with_sprites=sprites)
    return img, proj


def _screen(scenario, proj, point: tuple[float, float]) -> tuple[int, int]:
    from descape import iso_geometry

    mm = scenario.map_manager
    tile = mm.terrain[int(point[1]) * mm.map_width + int(point[0])]
    return iso_geometry.map_point_to_screen(point[0], point[1], tile.elevation * proj.elev_step, proj)


def _crop(img, scenario, proj, fid: str) -> np.ndarray:
    _source, point, (w, h) = FRAMES[fid]
    sx, sy = _screen(scenario, proj, point)
    x0, y0 = sx - w // 2, sy - h // 2
    return rp.crop(img, (x0, y0, x0 + w, y0 + h)).copy()


def _frame_terrains(scenario, fid: str) -> list[int]:
    """The ground types a frame's map window holds, by tile count, most first (from its centre +-8 tiles)."""
    _source, (cx, cy), _size = FRAMES[fid]
    mm = scenario.map_manager
    counts: dict[int, int] = {}
    for tile in mm.terrain:
        if abs(tile.x - cx) <= 8 and abs(tile.y - cy) <= 8:
            counts[tile.terrain_id] = counts.get(tile.terrain_id, 0) + 1
    return sorted(counts, key=lambda t: (-counts[t], t))


def _swatches(scenario, fid: str) -> np.ndarray:
    """Frame e: per ground type of frame fid's window that has a texture, its patch and its Minimap colour side by side."""
    from descape import asset_source, minimap
    from descape.unit_filter import UnitFilter

    terrains = [t for t in _frame_terrains(scenario, fid) if asset_source.get_terrain_texture_path(t) is not None
                or asset_source.get_terrain_texture_array(t) is not None]
    by_texture: dict[object, int] = {}
    for t in terrains:  # one row per distinct texture: ids sharing a file look alike
        by_texture.setdefault(asset_source.get_terrain_texture_path(t), t)
    rows = list(by_texture.values())[:8]
    for t in rows:
        asset_source.get_terrain_average_color(t)  # decoded, so the Minimap reads its average
    rgb, _fallback = minimap.minimap_rgb(scenario, UnitFilter())
    ids = np.array([tile.terrain_id for tile in scenario.map_manager.terrain]).reshape(rgb.shape[:2])
    cell = SWATCH_PX + SWATCH_GAP
    cols = 2
    out = np.full((cell * ((len(rows) + cols - 1) // cols) + SWATCH_GAP, cols * (2 * SWATCH_PX + 3 * SWATCH_GAP), 3), 255, np.uint8)
    for k, t in enumerate(rows):
        texture = asset_source.terrain_texture_at(t, asset_source.terrain_texture_size(64))
        # The terrain's commonest Minimap colour: the Minimap paints player units over their tiles.
        colours, counts = np.unique(rgb[ids == t], axis=0, return_counts=True)
        top = SWATCH_GAP + (k // cols) * cell
        left = (k % cols) * (2 * SWATCH_PX + 3 * SWATCH_GAP) + SWATCH_GAP
        out[top : top + SWATCH_PX, left : left + SWATCH_PX] = texture[:SWATCH_PX, :SWATCH_PX]
        out[top : top + SWATCH_PX, left + SWATCH_PX + SWATCH_GAP : left + 2 * SWATCH_PX + SWATCH_GAP] = colours[counts.argmax()]
    return out


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    return _capture(BUNDLES.get(inject, ()))


def _capture(parts: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Every frame under `parts`: a run's bundle, or one part alone for --check."""
    _setup()
    out = {}
    with _patched(parts):
        synth = _synth()
        img, proj = _render(synth, sprites=False)
        for fid in "bcd":
            out[fid] = _crop(img, synth, proj, fid)
        attila = _real(ATTILA)
        img, proj = _render(attila, sprites=False)
        out["a"] = _crop(img, attila, proj, "a")
        out["e"] = _swatches(attila, "a")
        wallace = _real(WALLACE)
        img, proj = _render(wallace, sprites=True)
        out["f"] = _crop(img, wallace, proj, "f")
    return out


# Frames each run must change (it may reach others: --check prints them all). The bare field never.
EXPECTED_REACH = {
    "coarse-1": {"a", "e", "f"},
    "coarse-2": {"a", "e", "f"},
    "fine-1": {"b", "c"},
    "even-span": {"b", "c"},
}
# Each fine delta's drift bound: (largest changed fraction of the frame, largest component px).
# The roll moves every pixel of half the texture, so about half the frame changes while the symptom
# is one break line per span. Measured: b 0.4900 / 127882, c 0.5048 / 148530.
FINE_BOUNDS: dict[tuple[str, str], tuple[float, int]] = {
    ("fine-1", "b"): (0.55, 170000), ("fine-1", "c"): (0.56, 190000),
}


# --------------------------------------------------------------- the spec


def _spec() -> rp.PackSpec:
    field = "A map area, angled view: one large field of a single ground type."
    frames = (
        rp.Frame("a", "a.png", "raw", caption="Part of a game map, angled view, objects hidden: several kinds of ground."),
        rp.Frame("b", "b.png", "raw", caption=field),
        rp.Frame("c", "c.png", "raw", caption=field),
        rp.Frame(GROUND, f"{GROUND}.png", "raw", caption=field),
        rp.Frame("e", "e.png", "raw", caption="Pairs of squares on white: each a ground patch, then a flat colour."),
        rp.Frame("f", "f.png", "raw", caption="Part of another game map, angled view, with its objects."),
    )
    seam_q = (
        "The field is drawn by repeating one ground pattern tile after tile. First describe the pattern. Then "
        "look for a seam: a straight line across the field, running diagonally on screen along the diamond tile "
        "grid, where the pattern jumps, so that rows, furrows or patches stop and restart out of step, a stripe "
        "is cut short or doubled, or the two sides do not line up. Leave out the ordinary variation between "
        "neighbouring tiles that still join smoothly. SEAM if you see at least one such line; NO-SEAM if the "
        "pattern runs on unbroken everywhere."
    )
    checks = (
        rp.Check(
            id="q1",
            question=(
                "Name each kind of ground you see (for example grass, dirt, sand, road, water, forest floor) and "
                "describe how neighbouring kinds meet each other."
            ),
            frames=("a",),
            answers=("DESCRIBED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q2",
            question=(
                "Look at the boundaries where two different kinds of ground meet. Leave out the dark outlined "
                "steps where the ground changes height: those are not boundaries between kinds of ground. SOFT "
                "if the boundaries are "
                "irregular, feathered transitions where one ground fades or frays into the other; HARD if most "
                "boundaries are sharp straight lines that step along the diamond tile edges like a staircase, "
                "with no transition."
            ),
            frames=("a",),
            answers=("SOFT", "HARD", "CANNOT-TELL"),
        ),
        *(rp.Check(id=check_id, question=seam_q, frames=(fid,), answers=("SEAM", "NO-SEAM", "CANNOT-TELL"))
          for check_id, fid in (("q3", "b"), ("q4", "c"), ("q5", GROUND))),
        rp.Check(
            id="q6",
            question=(
                "Each pair is a patch of ground texture on the left and a flat colour square on the right. For "
                "each pair, name the ground and say whether the flat square is the patch's overall average colour "
                "(the colour the patch reads as from a distance). MATCH if every flat square is close to its "
                "patch's average colour; DIFFER if at least one is clearly another colour or shade, such as a "
                "dark green beside a tan patch, or a grey beside a brown one."
            ),
            frames=("e",),
            answers=("MATCH", "DIFFER", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q7",
            question=(
                "Describe what you see: the kinds of ground, and the objects on it (buildings, people, trees, "
                "rocks, boats)."
            ),
            frames=("f",),
            answers=("DESCRIBED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q8",
            question=(
                "Judge only whether each object stands on a kind of ground it belongs on. PLAUSIBLE if buildings, "
                "people, animals and trees stand on land and anything standing on water is a boat or a dock; "
                "MISPLACED if buildings, people or trees stand on water, or if land and water look exchanged "
                "(open water where the objects' land should be, grass where a shore's water should be)."
            ),
            frames=("f",),
            answers=("PLAUSIBLE", "MISPLACED", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id=PACK_ID,
        title="Map ground review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for a strategy game with pixel-art ground. Each "
            "frame is a crop, some enlarged by a whole-number factor with no smoothing. Judge only what you "
            "can actually see."
        ),
        injects=INJECTS,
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
    """Spec coupling, frame band, determinism before and after the injects, each part's exact frames
    alone, each run's reach per frame, the fine run's bound, and nothing ever reaching the bare field."""
    failures: list[str] = []
    spec = _spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    failures += [f"leak: {leak}" for leak in rp.leaks(spec)]
    clean = _frame_images(None)
    for frame in spec.frames:
        try:
            scaled, factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
            print(f"frame {frame.id}: {clean[frame.id].shape[1]}x{clean[frame.id].shape[0]} at {factor}x")
        except rp.PackError as exc:
            failures.append(str(exc))
    same = _capture((FAITHFUL,))
    if any(rp.changed_pixels(clean[fid], same[fid]).any() for fid in clean):
        failures.append(f"{FAITHFUL}: Farm's own texture through the stand-in path differs from the file's")
    for part in PARTS:
        alone = _capture((part,))
        touched = {fid for fid in clean if rp.changed_pixels(clean[fid], alone[fid]).any()}
        print(f"part: {part} -> {' '.join(sorted(touched)) or 'nothing'}")
        if touched != PART_REACH.get(part):
            failures.append(f"part {part}: alone it changes {sorted(touched)}, expected {sorted(PART_REACH.get(part, ()))}")
    for name in INJECTS:
        injected = _frame_images(name)
        touched = {}
        for frame in spec.frames:
            mask = rp.changed_pixels(clean[frame.id], injected[frame.id])
            n = int(np.count_nonzero(mask))
            if n:
                touched[frame.id] = (n, rp.largest_component_px(mask))
            if (name, frame.id) in FINE_BOUNDS:
                max_fraction, max_comp = FINE_BOUNDS[name, frame.id]
                bound = rp.LocalizedBound(max_changed_fraction=max_fraction, max_component_px=max_comp)
                failures += bound.failures(mask, f"run {name} on {frame.id}")
        missed = EXPECTED_REACH[name] - set(touched)
        if missed:
            failures.append(f"run {name}: did not reach {sorted(missed)}")
        if GROUND in touched:
            failures.append(f"run {name}: reached the bare field frame")
        shown = ", ".join(f"{fid} {px}px/{comp}max ({px / clean[fid][..., 0].size:.4f})" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    for (name, fid) in FINE_BOUNDS:
        if fid not in EXPECTED_REACH[name]:
            failures.append(f"FINE_BOUNDS names {name} on {fid}, which it is not expected to reach")
    again = _frame_images(None)
    for frame in spec.frames:
        if rp.changed_pixels(clean[frame.id], again[frame.id]).any():
            failures.append(f"frame {frame.id}: the clean capture after the injects differs from the one before")
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"OK: {PACK_ID} frames couple to checks, land in band, all {len(INJECTS)} runs bite and leave nothing behind")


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
