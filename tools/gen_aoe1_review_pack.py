#!/usr/bin/env python3
"""Review pack for Age of Empires' own data (the 1997 game with Rise of Rome):
facings with their mirrored three, player colours over the palette's 16 x
player runs, buildings on their footprints at the art's 1.5 scale, walls as
stored, cliffs, a real file's look and its ground textures at the default
level and one zoomed out. Needs the Age of Empires install (AOE1_INSTALL_PATH
or the configured one) and the two scenario files the crops were measured on,
looked up in its scenario/ folder: Somin1.scx (DESCAPE_PACK_AOE1_CLIFFS for
another place) and Awesome Possom3.scx (DESCAPE_PACK_AOE1_WALLS).

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md), Qt-free:
full off-engine Stepped renders under the `aoe1` game data, its derived root
built first (aoe1_content.ensure_root()). The figure, colour, patch and cliff
checks and their injects are tools/gen_classic_art_review_pack.py's, over
Age of Empires' data. That game has no blending and no multi-piece buildings,
and its walls draw their stored shape, so this pack brings its own size, wall
and tile-edge parts.

Frames:
- a: eight cavalry in a ring round an artifact, each turned to face it.
- b: a row of eight cavalry, players 1 to 8 left to right.
- c: a government centre, a temple, a barracks and a house, each on its own
  pale footprint cells.
- d: Medium Wall runs between towers, Awesome Possom3.scx (a Fortification's two run
  shapes look alike, so its runs cannot carry the check).
- e: a cliff run by the map's edge, Somin1.scx.
- f: player 1's village of Somin1.scx.
- g: a 36 x 36 field of beach (terrain 2, the desert texture) on the blank
  template, 64 px a tile.
- h: the same field at 32 px a tile (graphics quality one stage down).
- i: checkered ground only: the specificity frame.
a, b, c and i draw their ground as flat colour (textures off); g, h and the
real files draw the game's textures.

Runs (PARTS has what each part does; --check renders every part alone and
holds it to its own exact frames, PART_REACH):
- `coarse-1`: zero-point, unscaled-all, wall-turn-all, gap-all.
- `coarse-2`: grey-rows, shift-all, cliff-all, swap.
- `fine-1`: unflipped, shift-one, gap-one.
- `fine-2`: row-swap, unscaled-one, wall-turn-some, cliff-one.
As in the 1999 pack, a fine run is smaller by how many subjects it changes,
each at the real symptom's own size, and is held under its coarse run on
changed px per frame. --check also serves the field's own texture through the
stand-in path (`same`) and asserts it equals the clean frames.

Run:
    tools/gen_aoe1_review_pack.py --out-dir <neutral dir>
    ... --replica 1 | --inject coarse-1 | --check (writes nothing)

Writes <out-dir>/scenes_p/<opaque token>/ (build/review_pack/ by default, gitignored).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_classic_art_review_pack as art
import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from testkit import review_pack as rp
from testkit import settings_isolation

PACK_ID = "scenes_p"
OUT_DIR = grp.OUT_DIR
GAME = "aoe1"
FLAT = "flat"  # the synthetic scenario, ground as flat colour
FIELD_SRC = "field"  # the synthetic scenario's field, textured, at the default level
FIELD_FAR = "field-far"  # the same one graphics quality stage down
CLIFFS, WALLS = "cliffs", "walls"
SOURCES = {CLIFFS: "Somin1.scx", WALLS: "Awesome Possom3.scx"}
SOURCE_ENV = {CLIFFS: "DESCAPE_PACK_AOE1_CLIFFS", WALLS: "DESCAPE_PACK_AOE1_WALLS"}
CAVALRY, ARTIFACT = 37, 159
WALL_CONSTS = (72, 117, 155)
WALL_VARIANTS = 3  # 0 a run along x, 1 a run along y, 2 the block or tower
FIELD_TERRAIN, VILLAGE_GROUND, WATER = 2, 6, 1  # the field: beach, the desert texture under an id swap leaves alone
FIELD = 36  # tiles a side
FIELD_LOW = (62, 2)  # clear of the ring, the row and the buildings
FAR_QUALITY = 2  # settings' graphics quality for FIELD_FAR: half the default level's tile
GAP_PX = 2  # a gap line's width in the texture's own 64 px tiles
# name -> (const, footprint's low tile, footprint size), all player 1's
BUILDINGS = {"government": (82, (84, 84), 3), "temple": (104, (89, 89), 3), "barracks": (12, (94, 94), 3), "house": (70, (99, 99), 2)}
UNSCALED_ONE = "barracks"
TURNED_SOME = 3  # walls wall-turn-some turns: the mid-run ones nearest frame d's centre
# frame id -> (source, centre map point, (dx, dy) px, (width, height) px), the same box on every run
FRAMES = {
    "a": (FLAT, art.RING_CENTRE, (0, -20), (700, 440)),
    "b": (FLAT, art.ROW_CENTRE, (0, -20), (700, 240)),
    "c": (FLAT, (92.5, 92.5), (0, -60), (1300, 400)),
    "d": (WALLS, (99.5, 19.0), (0, 0), (1300, 700)),
    "e": (CLIFFS, (4.5, 70.5), (150, -70), (1100, 500)),  # cut above the next cliff run
    "f": (CLIFFS, (131.0, 34.0), (0, 0), (1300, 800)),
    "g": (FIELD_SRC, (FIELD_LOW[0] + FIELD / 2, FIELD_LOW[1] + FIELD / 2), (0, 0), (1080, 540)),
    "h": (FIELD_FAR, (FIELD_LOW[0] + FIELD / 2, FIELD_LOW[1] + FIELD / 2), (0, 0), (540, 270)),
    "i": (FLAT, (25.5, 95.5), (0, 0), (700, 440)),
}
GROUND = "i"
ONE_CLIFF_FRAME, WALL_FRAME = "e", "d"

PARTS = {
    "zero-point": "the facing zero point is AoE2:DE's: every facing unit a quarter turn off",
    "unflipped": "a mirrored facing draws its stored frame unflipped: 3 facings of 8",
    "grey-rows": "every player's colour run is GAIA's grey",
    "row-swap": "players 2 and 3 trade colour runs",
    "unscaled-all": "frame c's four buildings draw at the art's stored size, two thirds of their footprint's",
    "unscaled-one": "the barracks does",
    "shift-all": "every building of frame c sits one tile off its pale cells",
    "shift-one": "the house sits one tile off its pale cells",
    "wall-turn-all": "every wall along a run draws the other run's shape (stored 0 and 1 traded)",
    "wall-turn-some": "three walls mid-run in frame d do",
    "cliff-all": "each cliff whose graphic holds another inked piece draws that one",
    "cliff-one": "one cliff in frame e does",
    "swap": "frame f's desert and the water draw each other's texture",
    "gap-all": "the field's texture has a dark line along every tile edge",
    "gap-one": "the field's texture has one such line each way per 10-tile span",
}
# Parts tools/gen_classic_art_review_pack.py's _patched() applies; the rest are this pack's.
_ART_PARTS = {"zero-point", "unflipped", "grey-rows", "row-swap"}
_GAP_PARTS = ("gap-all", "gap-one")
# The frames each part changes when it runs alone, exactly: measured, and held by --check.
PART_REACH = {
    # Both real files hold facing and player-owned units; Possom3's frame holds cliffs, water and buildings too.
    "zero-point": set("abdef"), "unflipped": set("adf"), "grey-rows": set("abcdef"), "row-swap": {"b"},
    "unscaled-all": set("cdf"), "unscaled-one": {"c"}, "shift-all": {"c"}, "shift-one": {"c"},
    "wall-turn-all": {"d"}, "wall-turn-some": {"d"}, "cliff-all": set("de"), "cliff-one": {"e"},
    "swap": set("df"), "gap-all": set("gh"), "gap-one": set("gh"),
}
BUNDLES = {
    "coarse-1": ("zero-point", "unscaled-all", "wall-turn-all", "gap-all"),
    "coarse-2": ("grey-rows", "shift-all", "cliff-all", "swap"),
    "fine-1": ("unflipped", "shift-one", "gap-one"),
    "fine-2": ("row-swap", "unscaled-one", "wall-turn-some", "cliff-one"),
}
INJECTS = tuple(BUNDLES)
# --check only: the field's own texture served through the stand-in path must equal the clean frames.
FAITHFUL = "same"


# ------------------------------------------------------------------ the data

_STATE: dict = {}


def _setup() -> None:
    """Pins the installs, isolates settings, builds the derived root and activates the game, once per process."""
    if _STATE:
        return
    from descape import aoe1_content

    install = aoe1_content.install_path()
    if install is None:
        raise SystemExit(f"needs the Age of Empires install: set {aoe1_content.INSTALL_ENV}")
    _STATE["install"] = install
    for source in SOURCES:
        if not _source_path(source).is_file():
            raise SystemExit(f"needs {_source_path(source)} (or {SOURCE_ENV[source]})")
    os.environ[aoe1_content.INSTALL_ENV] = str(install)
    settings_isolation.pin_install_path()
    settings_isolation.isolate_settings(Path(tempfile.mkdtemp(prefix="scenes_pack_")) / "config")
    from descape import asset_source, game_dataset

    if aoe1_content.ensure_root(install) is None:
        raise SystemExit(f"the derived root of {install} did not build")
    asset_source.clear_install_caches(None)
    game_dataset.set_active(GAME)
    _STATE["field_path"] = asset_source.get_terrain_texture_path(FIELD_TERRAIN)  # before any patch hides it


def _source_path(source: str) -> Path:
    if os.environ.get(SOURCE_ENV[source]):
        return Path(os.environ[SOURCE_ENV[source]])
    return _in_scenario_dir(SOURCES[source])


def _in_scenario_dir(name: str) -> Path:
    """`name` in the install's scenario folder, whatever case either is in."""
    install = Path(_STATE["install"])
    for folder in install.iterdir():
        if folder.is_dir() and folder.name.lower() == "scenario":
            for file in folder.iterdir():
                if file.name.lower() == name.lower():
                    return file
    return install / "scenario" / name


def _building_centre(name: str, shifted: bool = False) -> tuple[float, float]:
    _const, (x0, y0), size = BUILDINGS[name]
    return x0 + size / 2 + art.SHIFT[0] * shifted, y0 + size / 2 + art.SHIFT[1] * shifted


def _synth(parts: tuple[str, ...]):
    """The blank template: flat checkered ground holding the ring, the row and the buildings on pale cells,
    and the field (frames g and h, drawn by the textured renders)."""
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
    from descape.unit_model import UnitEditModel

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    pale = set()
    for _const, (x0, y0), size in BUILDINGS.values():
        pale |= {(x0 + i, y0 + j) for i in range(size) for j in range(size)}
    fx, fy = FIELD_LOW
    for tile in loaded.map_manager.terrain:
        tile.elevation = 0
        if fx <= tile.x < fx + FIELD and fy <= tile.y < fy + FIELD:
            tile.terrain_id = FIELD_TERRAIN
        elif (tile.x, tile.y) in pale:
            tile.terrain_id = art.OWN_CELL
        else:
            tile.terrain_id = art.CHECKER[(tile.x + tile.y) % 2]
    model = UnitEditModel(loaded)
    model.add(0, ARTIFACT, *art.RING_CENTRE)
    for x, y, rotation in art._ring():
        model.add(1, CAVALRY, x, y, rotation=rotation)
    for k, (x, y) in enumerate(art._row()):
        model.add(k + 1, CAVALRY, x, y, rotation=art._facing(-1, 0))
    for name, (const, _low, _size) in BUILDINGS.items():
        shifted = "shift-all" in parts or ("shift-one" in parts and name == "house")
        model.add(1, const, *_building_centre(name, shifted))
    return loaded


def _wall_variant(rotation: float) -> int:
    from descape import unit_sprites

    return unit_sprites.variant_index(rotation, WALL_VARIANTS, WALL_VARIANTS)


def _real(source: str, parts: tuple[str, ...]):
    """A real file as loaded; under a cliff or wall part, those units moved to another piece in memory (never saved)."""
    from descape import unit_sprites
    from descape.scenario_io import load_map_and_units

    loaded = load_map_and_units(str(_source_path(source)))
    everything = [u for units in loaded.unit_manager.units for u in units]
    cliffs = [u for u in loaded.unit_manager.units[0] if u.unit_const in unit_sprites.cliff_consts()]
    if "cliff-one" in parts and source == FRAMES[ONE_CLIFF_FRAME][0]:
        cx, cy = FRAMES[ONE_CLIFF_FRAME][1]
        cliffs = [min(cliffs, key=lambda u: (u.x - cx) ** 2 + (u.y - cy) ** 2)]
    elif "cliff-all" not in parts:
        cliffs = []
    for unit in cliffs:
        unit.rotation = art._other_piece(unit.unit_const, unit.rotation)
    walls = [u for u in everything if u.unit_const in WALL_CONSTS and _wall_variant(u.rotation) in (0, 1)]
    if "wall-turn-some" in parts and source == FRAMES[WALL_FRAME][0]:
        cx, cy = FRAMES[WALL_FRAME][1]
        walls = sorted(walls, key=lambda u: ((u.x - cx) ** 2 + (u.y - cy) ** 2, u.x, u.y))[:TURNED_SOME]
    elif "wall-turn-all" not in parts:
        walls = []
    for unit in walls:
        unit.rotation = (1 - _wall_variant(unit.rotation)) * 2 * math.pi / WALL_VARIANTS
    return loaded


def _field_stand_in(part: str, tile_px: int) -> np.ndarray:
    """The field's texture from its own file at tile_px a tile, prefiltered as Stepped's own is: under a gap
    part with GAP_PX black lines along tile edges (every one, or one each way per span), as is under `same`."""
    from PIL import Image

    from descape import asset_source

    source = np.array(asset_source._decode_texture(_STATE["field_path"])[0])
    tile = source.shape[0] // asset_source.TERRAIN_TEXTURE_SPAN
    edges = {"gap-all": range(0, source.shape[0], tile), "gap-one": (0,)}.get(part, ())
    for edge in edges:
        source[edge : edge + GAP_PX, :] = 0
        source[:, edge : edge + GAP_PX] = 0
    size = asset_source.terrain_texture_size(tile_px)
    return asset_source.angled_prefilter(asset_source._sized_texture(Image.fromarray(np.ascontiguousarray(source)), size))


# ----------------------------------------------------------------- injects


@contextlib.contextmanager
def _patched(parts: tuple[str, ...]):
    """The run's module-attribute patches, put back afterwards, the art and install caches dropped on both sides."""
    from descape import asset_source, unit_sprites

    saved = []

    def patch(module, name, value) -> None:
        saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    unscaled = set(BUILDINGS) if "unscaled-all" in parts else {UNSCALED_ONE} if "unscaled-one" in parts else set()
    if unscaled:
        files = {unit_sprites.graphic_map()[BUILDINGS[name][0]]["file_name"] for name in unscaled}
        scale_of = unit_sprites._art_scale
        patch(unit_sprites, "_art_scale", lambda entry: 1.0 if entry.get("file_name") in files else scale_of(entry))
    served = next((p for p in parts if p in (*_GAP_PARTS, FAITHFUL)), None)
    if "swap" in parts or served:
        path_for, array_for = asset_source.get_terrain_texture_path, asset_source.get_terrain_texture_array
        swapped = {VILLAGE_GROUND: WATER, WATER: VILLAGE_GROUND} if "swap" in parts else {}
        stand_ins: dict[int, np.ndarray] = {}

        def path(terrain_id):
            # Only the synthetic scenario's field is served: a real file's desert keeps its own file.
            if served and terrain_id == FIELD_TERRAIN and _STATE.get("tile_px"):
                return None
            return path_for(swapped.get(terrain_id, terrain_id))

        def array(terrain_id):
            tile_px = _STATE.get("tile_px")
            if not (served and terrain_id == FIELD_TERRAIN and tile_px):
                return array_for(terrain_id)
            if tile_px not in stand_ins:
                stand_ins[tile_px] = _field_stand_in(served, tile_px)
            return stand_ins[tile_px]

        patch(asset_source, "get_terrain_texture_path", functools.lru_cache(maxsize=256)(path))
        patch(asset_source, "get_terrain_texture_array", array)
    asset_source.clear_install_caches(None)
    try:
        with art._patched(tuple(p for p in parts if p in _ART_PARTS)):
            yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)
        asset_source.clear_install_caches(None)


@contextlib.contextmanager
def _flat_ground():
    """Textures off for the flat frames, as the 1999 art pack draws its checks."""
    from descape import asset_source

    path_for = asset_source.get_terrain_texture_path
    asset_source.get_terrain_texture_path = functools.lru_cache(maxsize=1)(lambda terrain_id: None)
    asset_source.clear_install_caches(None)
    try:
        yield
    finally:
        asset_source.get_terrain_texture_path = path_for
        asset_source.clear_install_caches(None)


@contextlib.contextmanager
def _field_level(scenario, quality: int | None):
    """The synthetic scenario's textured render: the stand-in's tile size named for the texture patch, at
    `quality` when given (settings' graphics quality, held in memory only)."""
    from descape import asset_source, render_paint, settings

    before = settings.get_graphics_quality()
    if quality is not None:
        settings._graphics_quality = quality
    mm = scenario.map_manager
    _STATE["tile_px"] = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    asset_source.clear_install_caches(None)
    try:
        yield
    finally:
        settings._graphics_quality = before
        _STATE["tile_px"] = None
        asset_source.clear_install_caches(None)


# ------------------------------------------------------------------ capture


def _box(scenario, proj, fid: str) -> tuple[int, int, int, int]:
    _source, point, (dx, dy), (w, h) = FRAMES[fid]
    sx, sy = art._screen(scenario, proj, point)
    x0, y0 = sx + dx - w // 2, sy + dy - h // 2
    return x0, y0, x0 + w, y0 + h


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    return _capture(BUNDLES.get(inject, ()))


def _crops(scenario, source: str, out: dict) -> None:
    img, proj = art._render(scenario)
    for fid, spec in FRAMES.items():
        if spec[0] == source:
            box = _box(scenario, proj, fid)
            out[fid] = rp.crop(img, box).copy()
            if source == FLAT:
                _STATE.setdefault("subjects", {})[fid] = _subject_boxes(scenario, proj, fid, box)


def _capture(parts: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Every frame under `parts`: a run's bundle, or one part alone for --check."""
    _setup()
    out: dict[str, np.ndarray] = {}
    with _patched(parts):
        synth = _synth(parts)
        with _flat_ground():
            _crops(synth, FLAT, out)
        with _field_level(synth, None):
            _crops(synth, FIELD_SRC, out)
        with _field_level(synth, FAR_QUALITY):
            _crops(synth, FIELD_FAR, out)
        for source in SOURCES:
            _crops(_real(source, parts), source, out)
    return out


# --------------------------------------------------------------- measurement


def _subject_boxes(scenario, proj, fid: str, box) -> list[tuple[int, int, int, int]]:
    """Per figure or building of a synthetic frame, its box inside the crop (its clean, unshifted place)."""
    if fid == "a":
        anchors = [((x, y), 40, 80, 30) for x, y, _rotation in art._ring()]
    elif fid == "b":
        anchors = [(point, 38, 80, 30) for point in art._row()]
    elif fid == "c":
        anchors = [(_building_centre(name), 40 * size, 60 * size + 40, 20 * size) for name, (_c, _low, size) in BUILDINGS.items()]
    else:
        return []
    out = []
    for point, half_w, up, down in anchors:
        sx, sy = art._screen(scenario, proj, point)
        out.append((sx - half_w - box[0], sy - up - box[1], sx + half_w - box[0], sy + down - box[1]))
    return out


def _subjects_changed(fid: str, mask: np.ndarray) -> int:
    boxes = _STATE.get("subjects", {}).get(fid, [])
    return sum(int(mask[max(0, y0):y1, max(0, x0):x1].sum()) >= art.SUBJECT_MIN_PX for x0, y0, x1, y1 in boxes)


# Frames each run must change (it may reach others: --check prints them all). The bare ground never.
EXPECTED_REACH = {
    "coarse-1": {"a", "c", "d", "g", "h"},
    "coarse-2": {"a", "b", "c", "e", "f"},
    "fine-1": {"a", "c", "g", "h"},
    "fine-2": {"b", "c", "d", "e"},
}
# How many figures or buildings a run changes on a synthetic frame: what its check's answer rests on.
# coarse-2 leaves b's seventh figure alone: player 7's run is the grey GAIA's is.
EXPECTED_SUBJECTS = {
    ("coarse-1", "a"): 8, ("fine-1", "a"): 3, ("coarse-2", "a"): 8, ("fine-2", "a"): 0,
    ("coarse-1", "b"): 8, ("coarse-2", "b"): 7, ("fine-2", "b"): 2, ("fine-1", "b"): 0,
    ("coarse-2", "c"): 4, ("fine-1", "c"): 1, ("coarse-1", "c"): 4, ("fine-2", "c"): 1,
}
# (fine run, frame) -> the coarse run whose delta on that frame it must stay under.
FINE_UNDER = {
    ("fine-1", "a"): "coarse-1", ("fine-1", "c"): "coarse-2", ("fine-1", "g"): "coarse-1", ("fine-1", "h"): "coarse-1",
    ("fine-2", "b"): "coarse-2", ("fine-2", "c"): "coarse-1", ("fine-2", "d"): "coarse-1", ("fine-2", "e"): "coarse-2",
}
# Each fine delta's own drift bound: (largest changed fraction of the frame, largest component px).
# Measured: a 0.0174 / 791, c 0.0055 / 2847, g 0.0134 / 7816, h 0.0327 / 4764, b 0.0020 / 156,
# c 0.0237 / 12304, d 0.0047 / 4217, e 0.0167 / 9181.
FINE_BOUNDS: dict[tuple[str, str], tuple[float, int]] = {
    ("fine-1", "a"): (0.026, 1200), ("fine-1", "c"): (0.0085, 4300), ("fine-1", "g"): (0.02, 11800),
    ("fine-1", "h"): (0.05, 7200), ("fine-2", "b"): (0.003, 240), ("fine-2", "c"): (0.036, 18500),
    ("fine-2", "d"): (0.007, 6400), ("fine-2", "e"): (0.025, 13800),
}


# --------------------------------------------------------------- the spec


def _spec() -> rp.PackSpec:
    field = "A map area, angled view: one large field of a single ground type."
    frames = (
        rp.Frame("a", "a.png", "raw", caption="A map area, angled view: mounted figures round a small object."),
        rp.Frame("b", "b.png", "raw", caption="A second map area: a row of mounted figures."),
        rp.Frame("c", "c.png", "raw", caption="A third map area: four buildings."),
        rp.Frame("d", "d.png", "raw", caption="Part of a game map: a walled harbour town."),
        rp.Frame("e", "e.png", "raw", caption="Part of another game map, by its edge."),
        rp.Frame("f", "f.png", "raw", caption="Another part of that map: a village."),
        rp.Frame("g", "g.png", "raw", caption=field),
        rp.Frame("h", "h.png", "raw", caption="The same field seen from further away."),
        rp.Frame(GROUND, f"{GROUND}.png", "raw", caption="A map area, same crop size and zoom as the first frame."),
    )
    lines_q = (
        "The field is one kind of ground, drawn tile after tile on a diamond grid. First describe the ground. "
        "Then look for thin dark straight lines, each running diagonally on screen from one side of the field "
        "to the other along the tile grid, like the joints between paving slabs. Leave out the ground's own "
        "markings (cracks, stains, soft changes of shade), which wander and do not keep to one straight line "
        "across the field. LINES if at least one such straight line crosses the field; NONE if there is none."
    )
    checks = (
        rp.Check(
            id="q1",
            question=(
                "Eight mounted figures stand in a ring round a small object. Going round the ring, say for each "
                "figure where it stands (top, top right, right, ...) and which way horse and rider face on screen."
            ),
            frames=("a",),
            answers=("DESCRIBED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q2",
            question=(
                "Count the figures whose horse's head points toward the small object in the middle of the ring "
                "(a figure seen from behind or head-on counts when the object lies ahead of it). ALL if every "
                "figure faces the middle; SOME if at least two do and at least one does not; NONE if none or only "
                "one does, the rest facing along the ring or away from it."
            ),
            frames=("a",),
            answers=("ALL", "SOME", "NONE", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q3",
            question=(
                "Eight mounted figures stand in a row. Left to right, name the colour each rider wears."
            ),
            frames=("b",),
            answers=("DESCRIBED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q4",
            question=(
                "Look only at the second and third figures from the left. Which of the two wears red? SECOND, "
                "THIRD, or NEITHER when neither is red."
            ),
            frames=("b",),
            answers=("SECOND", "THIRD", "NEITHER", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q5",
            question=(
                "The ground is a checkerboard of two colours. Each of the four buildings was placed on its own "
                "square patch of a third, pale ground exactly its footprint. A building smaller than its patch, "
                "with pale ground left open round it, is in place. CENTRED if all four stand on their patches; "
                "DISPLACED if any building has slid off its patch: a whole row of pale cells bare along one "
                "edge of the patch while the building's base stands on checkerboard cells beyond the opposite "
                "edge."
            ),
            frames=("c",),
            answers=("CENTRED", "DISPLACED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q6",
            question=(
                "First describe each of the four buildings, left to right. Then leave out the small round hut "
                "at the right and whether each building stands on its patch, and judge only the size of the "
                "three large buildings against their patches. FILLS if each one's base spans its pale patch "
                "from the patch's left corner to its right corner, or nearly; SMALL if any of the three is "
                "clearly narrower than its patch, with pale ground about half a cell wide or more showing on "
                "both its left and its right."
            ),
            frames=("c",),
            answers=("FILLS", "SMALL", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q7",
            question=(
                "Low grey battlement walls with an orange stripe along the base run between the blue-roofed "
                "towers and blocks, built from one segment per map tile. Leave out the towers, the roofed "
                "blocks and any place a run simply ends. CONTINUOUS if along each run the segments line up "
                "with the direction the run takes, joining into one unbroken wall; JUMBLED if any segments "
                "along a run stand across it, so that part of the run reads as separate short pieces side by "
                "side, like the teeth of a comb."
            ),
            frames=("d",),
            answers=("CONTINUOUS", "JUMBLED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q8",
            question=(
                "A brown rocky cliff crosses the grass near the black edge of the map. Drawn right it is one "
                "wall of rock: its top rim is a single unbroken line with grass directly above it, and small "
                "loose boulders at its foot and ends belong to it. Follow the rim from one end of the cliff "
                "to the other. CONTINUOUS if the rim never breaks; BROKEN if the wall is interrupted anywhere: "
                "a slab or wedge of rock standing apart from its neighbours or facing another way, a patch of "
                "grass where the wall should be, or a step where one piece's rim ends above or below the next "
                "piece's."
            ),
            frames=("e",),
            answers=("CONTINUOUS", "BROKEN", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q9",
            question=(
                "Describe what you see: the kinds of ground, and the objects on it (buildings, people, trees, "
                "plants, rocks, bones)."
            ),
            frames=("f",),
            answers=("DESCRIBED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q10",
            question=(
                "Judge only whether each object stands on a kind of ground it belongs on. PLAUSIBLE if the "
                "huts, towers, people and trees stand on land (sand, earth or grass); MISPLACED if huts, towers "
                "or people stand in open water, or the ground under the village reads as a lake or sea rather "
                "than land."
            ),
            frames=("f",),
            answers=("PLAUSIBLE", "MISPLACED", "CANNOT-TELL"),
        ),
        *(rp.Check(id=check_id, question=lines_q, frames=(fid,), answers=("LINES", "NONE", "CANNOT-TELL"))
          for check_id, fid in (("q11", "g"), ("q12", "h"))),
        rp.Check(
            id="q13",
            question=(
                "First describe everything drawn in this frame. Then: is there any object, building, figure, "
                "line or coloured mark in it, or only the checkered ground? OBJECTS-PRESENT or GROUND-ONLY."
            ),
            frames=(GROUND,),
            answers=("OBJECTS-PRESENT", "GROUND-ONLY", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id=PACK_ID,
        title="Map artwork review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for a strategy game with pixel-art objects and "
            "ground. Each frame is a crop, some enlarged by a whole-number factor with no smoothing. Judge only "
            "what you can actually see."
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
    """Spec coupling, frame band, the bare ground frame, the faithful stand-in, determinism before and
    after the injects, each part's exact frames alone, each run's reach per frame, the figures and
    buildings it changes, and each fine delta against its coarse one and its own bound."""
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
    colours = len(np.unique(clean[GROUND].reshape(-1, clean[GROUND].shape[-1]), axis=0))
    if colours != len(art.CHECKER):
        failures.append(f"frame {GROUND}: {colours} colours, not the checker's {len(art.CHECKER)}: something is drawn on it")
    same = _capture((FAITHFUL,))
    if any(rp.changed_pixels(clean[fid], same[fid]).any() for fid in clean):
        failures.append(f"{FAITHFUL}: the field's own texture through the stand-in path differs from the file's")
    for part in PARTS:
        alone = _capture((part,))
        touched = {fid for fid in clean if rp.changed_pixels(clean[fid], alone[fid]).any()}
        print(f"part: {part} -> {' '.join(sorted(touched)) or 'nothing'}", flush=True)
        if touched != PART_REACH.get(part):
            failures.append(f"part {part}: alone it changes {sorted(touched)}, expected {sorted(PART_REACH.get(part, ()))}")
    reach: dict[str, dict[str, tuple[int, int]]] = {}
    masks = {}
    for name in INJECTS:
        injected = _frame_images(name)
        touched = {}
        for frame in spec.frames:
            mask = masks[name, frame.id] = rp.changed_pixels(clean[frame.id], injected[frame.id])
            n = int(np.count_nonzero(mask))
            if n:
                touched[frame.id] = (n, rp.largest_component_px(mask))
        missed = EXPECTED_REACH[name] - set(touched)
        if missed:
            failures.append(f"run {name}: did not reach {sorted(missed)}")
        if GROUND in touched:
            failures.append(f"run {name}: reached the bare ground frame")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}", flush=True)
    for (name, fid), want in sorted(EXPECTED_SUBJECTS.items()):
        got = _subjects_changed(fid, masks[name, fid])
        print(f"subjects: {name} on {fid}: {got} changed")
        if got != want:
            failures.append(f"run {name}: changes {got} of frame {fid}'s subjects, expected {want}")
    for (name, fid), coarse in sorted(FINE_UNDER.items()):
        px = reach[name].get(fid, (0, 0))[0]
        coarse_px = reach[coarse].get(fid, (0, 0))[0]
        print(f"size: {name} on {fid}: {px}px against {coarse}'s {coarse_px}px")
        if not 0 < px < coarse_px:
            failures.append(f"run {name}: frame {fid} delta {px}px is not under {coarse}'s {coarse_px}px")
    for (name, fid), (max_fraction, max_comp) in sorted(FINE_BOUNDS.items()):
        mask = masks[name, fid]
        print(f"bound: {name} on {fid}: {np.count_nonzero(mask) / mask.size:.4f} of the frame, largest {rp.largest_component_px(mask)}px")
        bound = rp.LocalizedBound(max_changed_fraction=max_fraction, max_component_px=max_comp)
        failures += bound.failures(mask, f"run {name} on {fid}")
    for name, fid in set(FINE_UNDER) - set(FINE_BOUNDS):
        failures.append(f"run {name}: frame {fid} has no FINE_BOUNDS entry")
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
