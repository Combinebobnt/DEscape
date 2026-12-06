#!/usr/bin/env python3
"""Review pack for Age of Empires II: HD Edition's own data: its art stack
(the expansions' gamedata_x2 art over the base graphics), team colours,
facings, buildings on their footprints, trees as stored, cliffs and walls,
and its PNG ground textures at the fixed 10-tile span with blending. Needs
the HD install (HD_INSTALL_PATH or the configured one), whose own files the
frames were measured on: drs/gamedata_x2/real_world_bohemia.scx (header 2,
data 1.26) and scenario/Jungle Fortress - Timelapse - v007.aoe2scenario
(header 3, shown under a hand-picked `hd`), or DESCAPE_PACK_HD3 for the
second.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md), Qt-free:
full off-engine Stepped renders under the `hd` game data, its derived root
built first (hd_content.ensure_root()). The figure, colour, building and
cliff checks and their injects are tools/gen_classic_art_review_pack.py's,
over HD's data.

Frames:
- a: eight knights in a ring round a relic, each turned to face it.
- b: a row of eight knights, players 1 to 8 left to right.
- c: a town centre, a Feitoria (African Kingdoms art), a mill and a house,
  each on its own pale footprint cells (the town centre and mill are the
  multi-piece ones the cut parts bite on).
- d: woodland of real_world_bohemia.scx.
- e: a cliff run along the map's edge, real_world_bohemia.scx.
- f: stone walls with a gate, palisades and cliffs, Jungle Fortress.
- g: real_world_bohemia.scx where grass, dry grass, sand, water and road meet.
- h: a 36 x 36 field of Road, Broken (terrain 25) on the blank template. Not
  Farm: HD's Farm texture draws its own plot borders, which read as seams.
- i: checkered ground only: the specificity frame.
a, b, c and i draw their ground as flat colour (textures off); h and the real
files draw HD's textures.

Runs (PARTS has what each part does; --check renders every part alone and
holds it to its own exact frames, PART_REACH):
- `coarse-1`: zero-point, cut-all, stored-walls, no-blend.
- `coarse-2`: grey-rows, shift-all, tree-remap, cliff-all, swap.
- `fine-1`: unflipped, shift-one, break.
- `fine-2`: row-swap, cut-one, cliff-one.
The woodland check has no trusted inject (tree-remap lands on other whole
trees, as in the 1999 pack). No coarse run reaches h, so `break` is held to
its own bound only; --check also serves the field's own texture through the
stand-in path (`same`) and asserts it equals the clean frame.

Run:
    tools/gen_hd_review_pack.py --out-dir <neutral dir>
    ... --replica 1 | --inject coarse-1 | --check (writes nothing)

Writes <out-dir>/scenes_m/<opaque token>/ (build/review_pack/ by default, gitignored).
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

import gen_classic_art_review_pack as art
import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from testkit import review_pack as rp
from testkit import settings_isolation

PACK_ID = "scenes_m"
OUT_DIR = grp.OUT_DIR
GAME = "hd"
FLAT = "flat"  # the synthetic scenario, ground as flat colour
FIELD_SRC = "field"  # the synthetic scenario's field, textured
BOHEMIA = "bohemia"
FORT = "fort"
HD3_ENV = "DESCAPE_PACK_HD3"
SOURCES = {
    BOHEMIA: "resources/_common/drs/gamedata_x2/real_world_bohemia.scx",
    FORT: "resources/_common/scenario/Jungle Fortress - Timelapse - v007.aoe2scenario",
}
FIELD_TERRAIN, WOOD_GROUND, WATER = 25, 12, 1  # WOOD_GROUND: frame d's commonest ground
FIELD = 36  # tiles a side
FIELD_LOW = (62, 2)  # clear of the ring, the row and the buildings
# name -> (const, footprint's low tile, footprint size), all player 1's
BUILDINGS = {"centre": (109, (84, 84), 4), "feitoria": (1021, (90, 90), 5), "mill": (68, (97, 97), 2), "house": (70, (101, 101), 2)}
CUT_ONE = "mill"
# frame id -> (source, centre map point, (dx, dy) px, (width, height) px), the same box on every run
FRAMES = {
    "a": (FLAT, art.RING_CENTRE, (0, -20), (700, 440)),
    "b": (FLAT, art.ROW_CENTRE, (0, -20), (700, 240)),
    "c": (FLAT, (93.0, 93.0), (0, -100), (1400, 560)),
    "d": (BOHEMIA, (125.0, 135.0), (0, 0), (1200, 500)),
    "e": (BOHEMIA, (64.5, 196.5), (0, 0), (1300, 700)),  # one straight run; (85, 226)'s stepped banks read BROKEN
    "f": (FORT, (81.5, 83.0), (0, 0), (1300, 800)),
    "g": (BOHEMIA, (112.0, 98.0), (0, 0), (1100, 560)),
    "h": (FIELD_SRC, (FIELD_LOW[0] + FIELD / 2, FIELD_LOW[1] + FIELD / 2), (0, 0), (1080, 540)),
    "i": (FLAT, (25.5, 95.5), (0, 0), (700, 440)),
}
GROUND = "i"
ONE_CLIFF_FRAME = "e"

PARTS = {
    "zero-point": "the facing zero point is AoE2:DE's: every facing unit a quarter turn off",
    "unflipped": "a mirrored facing draws its stored frame unflipped: 3 facings of 8",
    "stored-walls": "a wall draws its stored index, not its neighbours' shape",
    "grey-rows": "every player's colour run is GAIA's grey",
    "row-swap": "players 2 and 3 trade colour runs",
    "tree-remap": "trees draw AoE2:DE's imported variant over HD's frames",
    "cut-all": "each composite but a wall draws one piece alone: the smallest of those nearest its anchor",
    "cut-one": "the mill draws that one piece alone",
    "shift-all": "every building of frame c sits one tile off its pale cells",
    "shift-one": "the house sits one tile off its pale cells",
    "cliff-all": "each cliff whose graphic holds another inked piece draws that one",
    "cliff-one": "one cliff in frame e does",
    "no-blend": "blending off: every edge between two ground types a hard tile step",
    "swap": "frame d's grass and water draw each other's texture",
    "break": "the field's texture has its right half rolled down by half a tile: two breaks per span",
}
# Parts tools/gen_classic_art_review_pack.py's _patched() applies; the rest are this pack's.
_ART_PARTS = {"zero-point", "unflipped", "stored-walls", "grey-rows", "row-swap", "cut-all"}
# The frames each part changes when it runs alone, exactly: measured, and held by --check.
PART_REACH = {
    # Bohemia's frames hold trees and cliffs, no facing or player-owned units.
    "zero-point": set("abf"), "unflipped": set("af"), "stored-walls": set("f"),
    "grey-rows": set("abcf"), "row-swap": set("b"), "tree-remap": set("deg"),
    "cut-all": set("cf"), "cut-one": {"c"}, "shift-all": {"c"}, "shift-one": {"c"},
    "cliff-all": set("ef"), "cliff-one": {"e"},
    # break reaches d and g through bohemia's own few tiles of the field's terrain.
    "no-blend": set("defg"), "swap": set("deg"), "break": set("dgh"),
}
BUNDLES = {
    "coarse-1": ("zero-point", "cut-all", "stored-walls", "no-blend"),
    "coarse-2": ("grey-rows", "shift-all", "tree-remap", "cliff-all", "swap"),
    "fine-1": ("unflipped", "shift-one", "break"),
    "fine-2": ("row-swap", "cut-one", "cliff-one"),
}
INJECTS = tuple(BUNDLES)
# --check only: the field's own texture served through the stand-in path must equal the clean frame.
FAITHFUL = "same"


# ------------------------------------------------------------------ the data

_STATE: dict = {}


def _setup() -> None:
    """Pins the installs, isolates settings, builds the derived root and activates the game, once per process."""
    if _STATE:
        return
    from descape import hd_content

    install = hd_content.install_path()
    if install is None:
        raise SystemExit("needs the HD Edition install: set HD_INSTALL_PATH")
    _STATE["install"] = install
    for source in SOURCES:
        if not _source_path(source).is_file():
            raise SystemExit(f"needs {_source_path(source)}")
    os.environ[hd_content.INSTALL_ENV] = str(install)
    settings_isolation.pin_install_path()
    settings_isolation.isolate_settings(Path(tempfile.mkdtemp(prefix="scenes_pack_")) / "config")
    from descape import asset_source, game_dataset, render_paint

    if hd_content.ensure_root(install) is None:
        raise SystemExit(f"the derived root of {install} did not build")
    asset_source.clear_install_caches(None)
    game_dataset.set_active(GAME)
    _STATE["field_path"] = asset_source.get_terrain_texture_path(FIELD_TERRAIN)  # before any patch hides it
    mm = _synth(()).map_manager
    _STATE["field_tile_px"] = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)


def _source_path(source: str) -> Path:
    if source == FORT and os.environ.get(HD3_ENV):
        return Path(os.environ[HD3_ENV])
    return Path(_STATE["install"]) / SOURCES[source]


def _building_centre(name: str, shifted: bool = False) -> tuple[float, float]:
    _const, (x0, y0), size = BUILDINGS[name]
    return x0 + size / 2 + art.SHIFT[0] * shifted, y0 + size / 2 + art.SHIFT[1] * shifted


def _synth(parts: tuple[str, ...]):
    """The blank template: flat checkered ground holding the ring, the row and the buildings on pale cells,
    and the field (frame h, drawn by the textured render)."""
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
    model.add(0, art.RELIC, *art.RING_CENTRE)
    for x, y, rotation in art._ring():
        model.add(1, art.KNIGHT, x, y, rotation=rotation)
    for k, (x, y) in enumerate(art._row()):
        model.add(k + 1, art.KNIGHT, x, y, rotation=art._facing(-1, 0))
    for name, (const, _low, _size) in BUILDINGS.items():
        shifted = "shift-all" in parts or ("shift-one" in parts and name == "house")
        model.add(1, const, *_building_centre(name, shifted))
    return loaded


def _real(source: str, parts: tuple[str, ...]):
    """A real file as loaded; under a cliff part, cliffs moved to another piece in memory (never saved)."""
    from descape import unit_sprites
    from descape.scenario_io import load_map_and_units

    loaded = load_map_and_units(str(_source_path(source)))
    cliffs = [u for u in loaded.unit_manager.units[0] if u.unit_const in unit_sprites.cliff_consts()]
    if "cliff-one" in parts and source == FRAMES[ONE_CLIFF_FRAME][0]:
        cx, cy = FRAMES[ONE_CLIFF_FRAME][1]
        cliffs = [min(cliffs, key=lambda u: (u.x - cx) ** 2 + (u.y - cy) ** 2)]
    elif "cliff-all" not in parts:
        cliffs = []
    for unit in cliffs:
        unit.rotation = art._other_piece(unit.unit_const, unit.rotation)
    return loaded


def _field_stand_in(part: str) -> np.ndarray:
    """The field's texture from its own file at the field's map size, prefiltered as Stepped's own is:
    rolled by half a tile on its right half under `break`, as is under `same`."""
    from PIL import Image

    from descape import asset_source

    source = np.array(asset_source._decode_texture(_STATE["field_path"])[0])
    if part == "break":
        half, shift = source.shape[1] // 2, source.shape[0] // asset_source.TERRAIN_TEXTURE_SPAN // 2
        source[:, half:] = np.roll(source[:, half:], shift, axis=0)
    size = asset_source.terrain_texture_size(_STATE["field_tile_px"])
    return asset_source.angled_prefilter(asset_source._sized_texture(Image.fromarray(np.ascontiguousarray(source)), size))


# ----------------------------------------------------------------- injects


@contextlib.contextmanager
def _patched(parts: tuple[str, ...]):
    """The run's module-attribute patches, put back afterwards, the art and install caches dropped on both sides."""
    from descape import asset_source, legacy_import, unit_sprites

    saved = []

    def patch(module, name, value) -> None:
        saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    if "tree-remap" in parts:
        # The band gate keeps it off for HD's files whatever the game, so the remap is forced.
        patch(legacy_import, "remaps_trees", lambda loaded: getattr(loaded, "source_format", None) is not None)
    if "cut-one" in parts:
        pieces_for, only = unit_sprites.sprite_pieces_for, BUILDINGS[CUT_ONE][0]

        def one_piece(unit_const, *args, **kwargs):
            pieces = pieces_for(unit_const, *args, **kwargs)
            if len(pieces) < 2 or unit_const != only:
                return pieces
            return [min(pieces, key=lambda p: (abs(p.dx) + abs(p.dy), p.draw.rgba.shape[0] * p.draw.rgba.shape[1]))]

        patch(unit_sprites, "sprite_pieces_for", one_piece)
    if "no-blend" in parts:
        patch(asset_source, "get_blendomatic", functools.lru_cache(maxsize=1)(lambda: None))
    served = next((p for p in parts if p in ("break", FAITHFUL)), None)
    if "swap" in parts or served:
        path_for, array_for = asset_source.get_terrain_texture_path, asset_source.get_terrain_texture_array
        swapped = {WOOD_GROUND: WATER, WATER: WOOD_GROUND} if "swap" in parts else {}

        def path(terrain_id):
            return None if served and terrain_id == FIELD_TERRAIN else path_for(swapped.get(terrain_id, terrain_id))

        def array(terrain_id):
            return _field_stand_in(served) if served and terrain_id == FIELD_TERRAIN else array_for(terrain_id)

        patch(asset_source, "get_terrain_texture_path", functools.lru_cache(maxsize=256)(path))
        patch(asset_source, "get_terrain_texture_array", functools.lru_cache(maxsize=16)(array))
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
        _crops(synth, FIELD_SRC, out)
        for source in (BOHEMIA, FORT):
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
    "coarse-1": {"a", "c", "d", "f", "g"},
    "coarse-2": {"a", "b", "c", "d", "e", "g"},
    "fine-1": {"a", "c", "h"},
    "fine-2": {"b", "c", "e"},
}
# How many figures or buildings a run changes on a synthetic frame: what its check's answer rests on.
EXPECTED_SUBJECTS = {
    ("coarse-1", "a"): 8, ("fine-1", "a"): 3, ("coarse-2", "a"): 8, ("fine-2", "a"): 0,
    ("coarse-2", "b"): 7, ("fine-2", "b"): 2, ("fine-1", "b"): 0,
    ("coarse-2", "c"): 4, ("fine-1", "c"): 1, ("coarse-1", "c"): 2, ("fine-2", "c"): 1,
}
# (fine run, frame) -> the coarse run whose delta on that frame it must stay under.
FINE_UNDER = {
    ("fine-1", "a"): "coarse-1", ("fine-1", "c"): "coarse-2",
    ("fine-2", "b"): "coarse-2", ("fine-2", "c"): "coarse-1", ("fine-2", "e"): "coarse-2",
}
# Each fine delta's own drift bound: (largest changed fraction of the frame, largest component px).
# Measured: a 0.0122 / 1082, c 0.0093 / 7269, h 0.5053 / 148653, b 0.0008 / 39, c 0.0107 / 8382, e 0.0107 / 9703.
# h's roll moves half the texture's pixels while its symptom is one line per break.
FINE_BOUNDS: dict[tuple[str, str], tuple[float, int]] = {
    ("fine-1", "a"): (0.02, 1700), ("fine-1", "c"): (0.015, 11000), ("fine-1", "h"): (0.56, 190000),
    ("fine-2", "b"): (0.0015, 80), ("fine-2", "c"): (0.017, 12600), ("fine-2", "e"): (0.016, 14600),
}


# --------------------------------------------------------------- the spec


def _spec() -> rp.PackSpec:
    frames = (
        rp.Frame("a", "a.png", "raw", caption="A map area, angled view: mounted figures round a small object."),
        rp.Frame("b", "b.png", "raw", caption="A second map area: a row of mounted figures."),
        rp.Frame("c", "c.png", "raw", caption="A third map area: four buildings."),
        rp.Frame("d", "d.png", "raw", caption="Part of a game map: woodland."),
        rp.Frame("e", "e.png", "raw", caption="Part of a game map: the edge of the land."),
        rp.Frame("f", "f.png", "raw", caption="Part of another game map: a town."),
        rp.Frame("g", "g.png", "raw", caption="Part of the first game map: several kinds of ground."),
        rp.Frame("h", "h.png", "raw", caption="A map area, angled view: one large field of a single ground type."),
        rp.Frame(GROUND, f"{GROUND}.png", "raw", caption="A map area, same crop size and zoom as the first frame."),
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
                "Eight mounted figures stand in a row. Left to right, name the colour of each rider's cloth and "
                "of its horse's trappings."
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
                "with pale ground left open in front of it, is in place. Where a patch holds no building but "
                "only a small lone part, such as a post, a flag or a wheel, leave that patch out and judge the "
                "others. CENTRED if all four stand on their patches; DISPLACED if any building has slid off its "
                "patch: a whole row of pale cells bare along one edge of the patch while the building's base "
                "stands on checkerboard cells beyond the opposite edge."
            ),
            frames=("c",),
            answers=("CENTRED", "DISPLACED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q6",
            question=(
                "First describe each of the four buildings, left to right. Then leave out where they stand: "
                "WHOLE if each is a complete building, walls and roof from the ground up; FRAGMENT if any of "
                "the four is only a part with the rest missing, such as a lone wheel, roof, awning, flag or set "
                "of posts over bare ground."
            ),
            frames=("c",),
            answers=("WHOLE", "FRAGMENT", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q7",
            question=(
                "Describe the woodland: the kinds of tree, and anything in it that is not a tree, bush, flower or "
                "rock. Leave out the thin dark lines across the ground: they mark changes of ground height. Then: "
                "TREES if every woodland object reads as a whole plant standing on the ground; BROKEN if any is "
                "cut off, doubled, floating, or replaced by a flat mark or box."
            ),
            frames=("d",),
            answers=("TREES", "BROKEN", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q8",
            question=(
                "Judge only the ground under and between the trees. PLAUSIBLE if the trees stand on land (grass, "
                "earth or leaf litter); MISPLACED if trees stand in open water, or the ground around them reads as "
                "a lake or river rather than land."
            ),
            frames=("d",),
            answers=("PLAUSIBLE", "MISPLACED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q9",
            question=(
                "The land ends in a rocky cliff above empty black space. Drawn "
                "right the cliff is one wall of rock of even height following the land's edge: its top rim is a "
                "single unbroken line with grass or sand directly above it, and small loose boulders at its foot "
                "belong to it. Follow the rim along the whole frame. CONTINUOUS if the rim never breaks; BROKEN if "
                "the wall is interrupted anywhere: a slab or wedge of rock standing apart from its neighbours or "
                "in front of them, a patch of black or grass where the wall should be, or a step where one "
                "piece's rim ends above or below the next piece's."
            ),
            frames=("e",),
            answers=("CONTINUOUS", "BROKEN", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q10",
            question=(
                "Look at the dark grey stone walls, built from one segment per map tile, with square towers along "
                "them. Leave out the wooden stake fences, gates, towers and any place a run simply ends. "
                "CONTINUOUS if along each run the segments line up with the direction the run takes, joining into "
                "one unbroken line; JUMBLED if segments along a run point across it or at odd angles, so the run "
                "reads as a row of separate, differently turned pieces."
            ),
            frames=("f",),
            answers=("CONTINUOUS", "JUMBLED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q11",
            question=(
                "Name each kind of ground you see (for example grass, dry grass, dirt, sand, road, water) and "
                "describe how neighbouring kinds meet each other."
            ),
            frames=("g",),
            answers=("DESCRIBED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q12",
            question=(
                "Look at the boundaries where two different kinds of ground meet. Leave out any objects. SOFT if "
                "the boundaries are irregular, feathered transitions where one ground fades or frays into the "
                "other; HARD if most boundaries are sharp straight lines that step along the diamond tile edges "
                "like a staircase, with no transition."
            ),
            frames=("g",),
            answers=("SOFT", "HARD", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q13",
            question=(
                "The field is drawn by repeating one ground pattern tile after tile. First describe the pattern. "
                "Then look for a seam: a straight line across the field, running diagonally on screen along the "
                "diamond tile grid, where the pattern jumps, so that rows, furrows or patches stop and restart out "
                "of step, a stripe is cut short or doubled, or the two sides do not line up. Leave out the "
                "ordinary variation between neighbouring tiles that still join smoothly. SEAM if you see at least "
                "one such line; NO-SEAM if the pattern runs on unbroken everywhere."
            ),
            frames=("h",),
            answers=("SEAM", "NO-SEAM", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q14",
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
