#!/usr/bin/env python3
"""Review pack for the 1999 game's own art (Age of Kings / The Conquerors
.slp files): facings with their mirrored three, player colours, buildings on
their footprints and whole, walls, gates, cliffs and trees. Needs the 1999
install (AOC_INSTALL_PATH or the configured one), examples/atilla_1.scn and
the UserPatch example the crops were measured on: DESCAPE_PACK_SCX2, else the
only .scx2 in examples/ (--check's reach fails on another file).

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md), Qt-free:
full off-engine Stepped renders with sprites on under the `aoc` game data, its
derived root built first (legacy_content.ensure_root()).

Frames:
- a: eight knights in a ring round a relic, each turned to face it.
- b: a row of eight knights, players 1 to 8 left to right.
- c: a castle, town centre, house and mill, each on its own pale footprint cells.
- d: a forest edge of examples/atilla_1.scn.
- e: a coastal cliff run of the UserPatch example.
- f: a walled town with a gate, atilla_1.scn.
- g: palisade wall runs of the UserPatch example.
- h: checkered ground only: the specificity frame.
a, b, c and h are one scenario built on the blank template. Ground draws as
flat colour: the pack turns the 1999 terrain textures off, as its checks were
posed before the derived root held them.

Runs are bundles of injects over mostly separate frames, so each check but
the woodland one (tree-remap shows no nameable defect: REVIEW_PACK.md, Checks
logged untrusted) and the specificity one has a matching inject, and the
other bundles give its off-diagonal cells (PARTS has
what each part does; --check also renders every part alone and holds it to
its own exact frames, PART_REACH):
- `coarse-1`: zero-point, cut-all, stored-walls.
- `coarse-2`: grey-rows, shift-all, tree-remap, cliff-all.
- `fine-1`: unflipped, shift-one.
- `fine-2`: row-swap, cut-mill, cliff-one.
A fine run is smaller by how many subjects it changes (3 figures of 8, one
building of 4, one cliff piece), each at the real symptom's own size: a facing,
a colour run or a building cannot be drawn wrong by fewer pixels than itself.
So fine is held under coarse on changed px per frame, not on the largest
connected delta REVIEW_PACK.md names, which is equal for one figure either way.

Run:
    tools/gen_classic_art_review_pack.py --out-dir <neutral dir>
    ... --replica 1 | --inject coarse-1 | --check (writes nothing)

Writes <out-dir>/scenes_k/<opaque token>/ (build/review_pack/ by default, gitignored).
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

import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from testkit import review_pack as rp
from testkit import settings_isolation

PACK_ID = "scenes_k"
OUT_DIR = grp.OUT_DIR
GAME = "aoc"
SYNTH = "synth"
ATTILA = "atilla_1.scn"
USERPATCH = "userpatch"  # resolved by _example(): the file's name is its author's
SCX2_ENV = "DESCAPE_PACK_SCX2"
KNIGHT, RELIC = 38, 285
CHECKER = (14, 0)
OWN_CELL = 32

RING_CENTRE = (30.5, 30.5)
RING_PX = 190  # the ring's screen radius along x; half that along y
ROW_CENTRE = (60.5, 60.5)
ROW_STEP = 1.25  # tiles along +x and +y per figure: 80 px of screen x
# name -> (const, footprint's low tile, footprint size), all player 1's
BUILDINGS = {"castle": (82, (84, 84), 4), "centre": (109, (90, 90), 4), "house": (70, (95, 95), 2), "mill": (68, (98, 98), 2)}
SHIFT = (1, 0)  # a shifted building's move, in tiles
# frame id -> (source, centre map point, (dx, dy) px, (width, height) px), the same box on every run
FRAMES = {
    "a": (SYNTH, RING_CENTRE, (0, -20), (700, 440)),
    "b": (SYNTH, ROW_CENTRE, (0, -20), (700, 240)),
    "c": (SYNTH, (92.0, 92.0), (0, -90), (1300, 520)),
    # Cut below the palisade and above the mines, so the frame is woodland alone.
    "d": (ATTILA, (26.0, 64.0), (0, 65), (1200, 460)),
    "e": (USERPATCH, (56.0, 121.0), (0, 0), (1300, 700)),
    "f": (ATTILA, (130.0, 108.0), (0, 0), (1300, 800)),
    "g": (USERPATCH, (30.0, 37.0), (0, 0), (1300, 750)),
    "h": (SYNTH, (25.5, 95.5), (0, 0), (700, 440)),
}
GROUND = "h"
ONE_CLIFF_FRAME = "e"

# What each inject part does. The first group patches a module attribute for the run; the
# second changes the scenario in memory (never saved).
PARTS = {
    "zero-point": "the facing zero point is AoE2:DE's: every facing unit a quarter turn off",
    "unflipped": "a mirrored facing draws its stored frame unflipped: 3 facings of 8",
    "stored-walls": "a wall draws its stored index, not its neighbours' shape",
    "grey-rows": "every player's colour run is GAIA's grey",
    "row-swap": "players 2 and 3 trade colour runs",
    "tree-remap": "a 1999 file's trees draw AoE2:DE's imported variant over the 1999 frames",
    "cut-all": "each composite but a wall draws one piece alone: the smallest of those nearest its anchor",
    "cut-mill": "the mill draws that one piece alone",
    "shift-all": "every building of frame c sits one tile off its pale cells",
    "shift-one": "the house sits one tile off its pale cells",
    "cliff-all": "each cliff whose graphic holds another inked piece draws that one",
    "cliff-one": "one cliff in frame e does",
}
# The frames each part changes when it runs alone, exactly: measured, and held by --check.
PART_REACH = {
    "zero-point": set("abdefg"), "unflipped": set("aefg"), "stored-walls": set("dfg"),
    "grey-rows": set("abcfg"), "row-swap": set("bg"), "tree-remap": set("df"),
    "cut-all": set("cdefg"), "cut-mill": {"c"}, "shift-all": {"c"}, "shift-one": {"c"},
    "cliff-all": set("eg"), "cliff-one": {"e"},
}
BUNDLES = {
    "coarse-1": ("zero-point", "cut-all", "stored-walls"),
    "coarse-2": ("grey-rows", "shift-all", "tree-remap", "cliff-all"),
    "fine-1": ("unflipped", "shift-one"),
    "fine-2": ("row-swap", "cut-mill", "cliff-one"),
}
INJECTS = tuple(BUNDLES)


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
    for source in (ATTILA, USERPATCH):
        if not _example(source).is_file():
            raise SystemExit(f"needs {_example(source)}")
    os.environ["AOC_INSTALL_PATH"] = str(install)
    settings_isolation.pin_install_path()
    settings_isolation.isolate_settings(Path(tempfile.mkdtemp(prefix="scenes_pack_")) / "config")
    from descape import asset_source, game_dataset

    if legacy_content.ensure_root(install) is None:
        raise SystemExit(f"the derived root of {install} did not build")
    # The checks were posed on flat ground: the 1999 terrain textures (TASK-430.04) stay off here.
    no_texture = functools.lru_cache(maxsize=1)(lambda terrain_id: None)
    asset_source.get_terrain_texture_path = no_texture
    asset_source.clear_install_caches(None)
    game_dataset.set_active(GAME)
    _STATE["ready"] = True


def _example(source: str) -> Path:
    """An example source's file: the UserPatch one from DESCAPE_PACK_SCX2, else the only .scx2 in examples/."""
    if source != USERPATCH:
        return ROOT / "examples" / source
    if os.environ.get(SCX2_ENV):
        return Path(os.environ[SCX2_ENV])
    found = sorted((ROOT / "examples").glob("*.scx2"))
    if len(found) != 1:
        raise SystemExit(f"examples/ holds {len(found)} .scx2 files: set {SCX2_ENV} to the one this pack was measured on")
    return found[0]


def _facing(dx: float, dy: float) -> float:
    """The rotation that faces screen direction (dx, dy): facing_dial.rotation_at()'s iso branch (that module pulls in Qt)."""
    return math.atan2((dx / 2 + dy) / 2, (dx / 2 - dy) / 2) % (2 * math.pi)


def _ring() -> list[tuple[float, float, float]]:
    """(x, y, rotation) per knight, clockwise from screen east, each facing the centre."""
    out = []
    for k in range(8):
        sx, sy = RING_PX * math.cos(k * math.pi / 4), RING_PX / 2 * math.sin(k * math.pi / 4)
        out.append((RING_CENTRE[0] + (sx / 32 - sy / 16) / 2, RING_CENTRE[1] + (sx / 32 + sy / 16) / 2, _facing(-sx, -sy)))
    return out


def _row() -> list[tuple[float, float]]:
    return [(ROW_CENTRE[0] + ROW_STEP * (k - 3.5), ROW_CENTRE[1] + ROW_STEP * (k - 3.5)) for k in range(8)]


def _building_centre(name: str, shifted: bool = False) -> tuple[float, float]:
    _const, (x0, y0), size = BUILDINGS[name]
    return x0 + size / 2 + SHIFT[0] * shifted, y0 + size / 2 + SHIFT[1] * shifted


def _synth(parts: tuple[str, ...]):
    """Flat checkered ground on the blank template: the ring, the row and the buildings on pale cells."""
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
    from descape.unit_model import UnitEditModel

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    pale = set()
    for _const, (x0, y0), size in BUILDINGS.values():
        pale |= {(x0 + i, y0 + j) for i in range(size) for j in range(size)}
    for tile in loaded.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = OWN_CELL if (tile.x, tile.y) in pale else CHECKER[(tile.x + tile.y) % 2]
    model = UnitEditModel(loaded)
    model.add(0, RELIC, *RING_CENTRE)
    for x, y, rotation in _ring():
        model.add(1, KNIGHT, x, y, rotation=rotation)
    for k, (x, y) in enumerate(_row()):
        model.add(k + 1, KNIGHT, x, y, rotation=_facing(-1, 0))
    for name, (const, _low, _size) in BUILDINGS.items():
        shifted = "shift-all" in parts or ("shift-one" in parts and name == "house")
        model.add(1, const, *_building_centre(name, shifted))
    return loaded


def _other_piece(const: int, rotation: float) -> float:
    """Another variant of a cliff const that holds art, half its inked list away from the stored
    one; `rotation` itself where the stored piece is blank or the graphic holds no other."""
    from descape import unit_sprites

    entry = unit_sprites.graphic_map()[const]
    count = entry.get("variant_count", 1)
    stored = unit_sprites.variant_index(rotation, entry.get("angle_count", count), count)
    inked = _STATE.setdefault("inked", {})
    if const not in inked:
        inked[const] = [
            v for v in range(count)
            if any(p.draw.rgba[..., 3].any() for p in unit_sprites.sprite_pieces_for(const, float(v), 0, 32))
        ]
    held = inked[const]
    if stored not in held or len(held) < 2:
        return rotation
    return float(held[(held.index(stored) + len(held) // 2) % len(held)])


def _real(name: str, parts: tuple[str, ...]):
    """An example file as loaded; under a cliff part, cliffs moved to another piece in memory (never saved)."""
    from descape import unit_sprites
    from descape.scenario_io import load_map_and_units

    loaded = load_map_and_units(str(_example(name)))
    cliffs = [u for u in loaded.unit_manager.units[0] if u.unit_const in unit_sprites.cliff_consts()]
    if "cliff-one" in parts and name == FRAMES[ONE_CLIFF_FRAME][0]:
        cx, cy = FRAMES[ONE_CLIFF_FRAME][1]
        cliffs = [min(cliffs, key=lambda u: (u.x - cx) ** 2 + (u.y - cy) ** 2)]
    elif "cliff-all" not in parts:
        cliffs = []
    for unit in cliffs:
        unit.rotation = _other_piece(unit.unit_const, unit.rotation)
    return loaded


# ----------------------------------------------------------------- injects


@contextlib.contextmanager
def _patched(parts: tuple[str, ...]):
    """The run's module-attribute patches, put back afterwards, the art caches dropped on both sides."""
    from descape import asset_source, gate_orientation, legacy_import, sprite_art, unit_kind, unit_sprites

    saved = []

    def patch(module, name, value) -> None:
        saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    if "zero-point" in parts:
        patch(sprite_art, "angle_zero_offset", lambda: sprite_art.DE_ANGLE_ZERO_OFFSET_DEG)
    if "unflipped" in parts:
        patch(sprite_art, "flipped", lambda native: native)
    if "stored-walls" in parts:
        patch(unit_sprites, "wall_drawn_shape", lambda mask8, stored, radian: None)
    if "tree-remap" in parts:
        patch(legacy_import, "remaps_trees", legacy_import.applies)
    if "grey-rows" in parts or "row-swap" in parts:
        indexed = sprite_art._indexed_palette

        def rows():
            palette, own = indexed()
            turned = own.copy()
            if "grey-rows" in parts:
                turned[:] = own[0]
            else:
                turned[[2, 3]] = own[[3, 2]]
            return palette, turned

        patch(sprite_art, "_indexed_palette", rows)
    if "cut-all" in parts or "cut-mill" in parts:
        pieces_for = unit_sprites.sprite_pieces_for
        # wall_consts() holds the gates too; a gate is cut, a wall's own run check stays clean.
        walls = {c for c in unit_kind.wall_consts() if not gate_orientation.is_gate(c)}
        only = None if "cut-all" in parts else BUILDINGS["mill"][0]

        def one_piece(unit_const, *args, **kwargs):
            pieces = pieces_for(unit_const, *args, **kwargs)
            if len(pieces) < 2 or unit_const in walls or only not in (None, unit_const):
                return pieces
            # Nearest the anchor first, so the fragment stands on its own footprint: where it stands is another check's.
            return [min(pieces, key=lambda p: (abs(p.dx) + abs(p.dy), p.draw.rgba.shape[0] * p.draw.rgba.shape[1]))]

        patch(unit_sprites, "sprite_pieces_for", one_piece)
    asset_source.clear_art_caches()
    try:
        yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)
        asset_source.clear_art_caches()


# ------------------------------------------------------------------ capture


def _render(scenario) -> tuple[np.ndarray, object]:
    from descape import render_iso

    img, _elev, proj = render_iso.render_terrain_iso_with_proj(scenario, with_sprites=True)
    return img, proj


def _screen(scenario, proj, point: tuple[float, float]) -> tuple[int, int]:
    from descape import iso_geometry

    mm = scenario.map_manager
    tile = mm.terrain[int(point[1]) * mm.map_width + int(point[0])]
    return iso_geometry.map_point_to_screen(point[0], point[1], tile.elevation * proj.elev_step, proj)


def _box(scenario, proj, fid: str) -> tuple[int, int, int, int]:
    _source, point, (dx, dy), (w, h) = FRAMES[fid]
    sx, sy = _screen(scenario, proj, point)
    x0, y0 = sx + dx - w // 2, sy + dy - h // 2
    return x0, y0, x0 + w, y0 + h


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    return _capture(BUNDLES.get(inject, ()))


def _capture(parts: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Every frame under `parts`: a run's bundle, or one part alone for --check."""
    _setup()
    out = {}
    with _patched(parts):
        for source in (SYNTH, ATTILA, USERPATCH):
            scenario = _synth(parts) if source == SYNTH else _real(source, parts)
            img, proj = _render(scenario)
            for fid, spec in FRAMES.items():
                if spec[0] == source:
                    box = _box(scenario, proj, fid)
                    out[fid] = rp.crop(img, box).copy()
                    if source == SYNTH:
                        _STATE.setdefault("subjects", {})[fid] = _subject_boxes(scenario, proj, fid, box)
    return out


# --------------------------------------------------------------- measurement


def _subject_boxes(scenario, proj, fid: str, box) -> list[tuple[int, int, int, int]]:
    """Per figure or building of a synthetic frame, its box inside the crop (its clean, unshifted place)."""
    if fid == "a":
        anchors = [((x, y), 40, 80, 30) for x, y, _rotation in _ring()]  # 80 px wide: neighbours stand 87 px apart
    elif fid == "b":
        anchors = [(point, 38, 80, 30) for point in _row()]
    elif fid == "c":
        anchors = [(_building_centre(name), 40 * size, 60 * size + 40, 20 * size) for name, (_c, _low, size) in BUILDINGS.items()]
    else:
        return []
    out = []
    for point, half_w, up, down in anchors:
        sx, sy = _screen(scenario, proj, point)
        out.append((sx - half_w - box[0], sy - up - box[1], sx + half_w - box[0], sy + down - box[1]))
    return out


SUBJECT_MIN_PX = 20


def _subjects_changed(fid: str, mask: np.ndarray) -> int:
    boxes = _STATE.get("subjects", {}).get(fid, [])
    return sum(int(mask[max(0, y0):y1, max(0, x0):x1].sum()) >= SUBJECT_MIN_PX for x0, y0, x1, y1 in boxes)


# Frames each run must change (it may reach others: --check prints them all). The bare ground never.
EXPECTED_REACH = {
    "coarse-1": {"a", "b", "c", "f", "g"},
    "coarse-2": {"a", "b", "c", "d", "e"},
    "fine-1": {"a", "c"},
    "fine-2": {"b", "c", "e"},
}
# How many figures or buildings a run changes on a synthetic frame: what its check's answer rests on.
# coarse-2 leaves b's seventh figure alone: player 7's run is the grey GAIA's is.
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
# Measured: a 0.0122 / 1082, c 0.0108 / 7269, b 0.0008 / 39, c 0.0124 / 8382, e 0.0103 / 9411.
FINE_BOUNDS: dict[tuple[str, str], tuple[float, int]] = {
    ("fine-1", "a"): (0.02, 1700), ("fine-1", "c"): (0.017, 11000),
    ("fine-2", "b"): (0.0015, 80), ("fine-2", "c"): (0.019, 12600), ("fine-2", "e"): (0.016, 14000),
}


# --------------------------------------------------------------- the spec


def _spec() -> rp.PackSpec:
    frames = (
        rp.Frame("a", "a.png", "raw", caption="A map area, angled view: mounted figures round a small object."),
        rp.Frame("b", "b.png", "raw", caption="A second map area: a row of mounted figures."),
        rp.Frame("c", "c.png", "raw", caption="A third map area: four buildings."),
        rp.Frame("d", "d.png", "raw", caption="Part of a game map: woodland."),
        rp.Frame("e", "e.png", "raw", caption="Part of a game map: a coast."),
        rp.Frame("f", "f.png", "raw", caption="Part of a game map: a town."),
        rp.Frame("g", "g.png", "raw", caption="Part of a game map: fences across open ground."),
        rp.Frame(GROUND, f"{GROUND}.png", "raw", caption="A map area, same crop size and zoom as the first frame."),
    )
    flat = "Ground is drawn as flat colour, one diamond cell per map tile, with no texture: leave that out. "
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
                "only a small lone part, such as a post or a wheel, leave that patch out and judge the others. "
                "CENTRED if all four stand on their "
                "patches; DISPLACED if any building has slid off its patch: a whole row of pale cells bare along "
                "one edge of the patch while the building's base stands on checkerboard cells beyond the "
                "opposite edge."
            ),
            frames=("c",),
            answers=("CENTRED", "DISPLACED", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q6",
            question=(
                "First describe each of the four buildings, left to right. Then leave out where they stand: "
                "WHOLE if each is a complete building, walls and roof from the ground up; FRAGMENT if any of "
                "the four is only a part with the rest missing, such as a lone wheel, roof, awning or set of "
                "posts over bare ground."
            ),
            frames=("c",),
            answers=("WHOLE", "FRAGMENT", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q7",
            question=(
                flat + "Describe the woodland: the kinds of tree, and anything in it that is not a tree, bush, "
                "flower or rock. Then: TREES if every woodland object reads as a whole plant standing on the "
                "ground; BROKEN if any is cut off, doubled, floating, or replaced by a flat mark or box."
            ),
            frames=("d",),
            answers=("TREES", "BROKEN", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q8",
            question=(
                flat + "A rocky cliff runs across the frame between the grass and the beach. Drawn right it is "
                "one wall of rock of even height: its top rim is a single unbroken zigzag line with grass "
                "directly above it, and its foot meets the sand, where small loose boulders belong to it. Follow "
                "the rim from the left edge to the pile of grey rocks at the right, and leave out everything "
                "right of that pile. CONTINUOUS if the rim never breaks; BROKEN if the wall is interrupted "
                "anywhere: a slab or wedge of rock standing apart from its neighbours or in front of them, a "
                "patch of grass or sand where the wall should be, or a step where one piece's rim ends above "
                "or below the next piece's."
            ),
            frames=("e",),
            answers=("CONTINUOUS", "BROKEN", "CANNOT-TELL"),
        ),
        *(
            rp.Check(
                id=check_id,
                question=(
                    flat + f"Look at the {what}, built from one segment per map tile. Leave out gates, towers "
                    "and any place a run simply ends. CONTINUOUS if along each run the segments line up with "
                    "the direction the run takes, joining into one unbroken line; JUMBLED if segments along a "
                    "run point across it or at odd angles, so the run reads as a row of separate, differently "
                    "turned pieces."
                ),
                frames=(fid,),
                answers=("CONTINUOUS", "JUMBLED", "CANNOT-TELL"),
            )
            for check_id, fid, what in (("q9", "f", "pale stone walls"), ("q10", "g", "grey wooden stake fences"))
        ),
        rp.Check(
            id="q11",
            question=(
                "At the centre of the frame a grey road passes through the pale stone wall. Look at what "
                "stands against the two ends of the arch or doors there. The tall towers with yellow awning "
                "roofs behind the wall are separate buildings: leave them out. WHOLE if a square flat-topped "
                "stone block with a flag above it stands against each end, so the gateway fills the opening "
                "from side to side; PART if an arch or doors stand there without such a block at one or both "
                "ends, or only flags or one block stand there; NOTHING if the wall just has a gap."
            ),
            frames=("f",),
            answers=("WHOLE", "PART", "NOTHING", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q12",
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
        title="Map object artwork review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for a strategy game with pixel-art objects. Each "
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
    """Spec coupling, frame band, the bare ground frame, determinism before and after the injects,
    each part's exact frames alone, each run's reach per frame, the figures and buildings it
    changes, and each fine delta against its coarse one."""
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
    if colours != len(CHECKER):
        failures.append(f"frame {GROUND}: {colours} colours, not the checker's {len(CHECKER)}: something is drawn on it")
    for part in PARTS:
        alone = _capture((part,))
        touched = {fid for fid in clean if rp.changed_pixels(clean[fid], alone[fid]).any()}
        print(f"part: {part} -> {' '.join(sorted(touched)) or 'nothing'}")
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
        print(f"reach: {name} -> {shown or 'nothing'}")
    for (name, fid), want in sorted(EXPECTED_SUBJECTS.items()):
        got = _subjects_changed(fid, masks[name, fid])
        print(f"subjects: {name} on {fid}: {got} changed")
        if got != want:
            failures.append(f"run {name}: changes {got} of frame {fid}'s subjects, expected {want}")
    for (name, fid), coarse in sorted(FINE_UNDER.items()):
        px, comp = reach[name].get(fid, (0, 0))
        coarse_px = reach[coarse].get(fid, (0, 0))[0]
        fraction = px / masks[name, fid].size
        print(f"size: {name} on {fid}: {px}px ({fraction:.4f} of the frame, largest {comp}px) against {coarse}'s {coarse_px}px")
        if not 0 < px < coarse_px:
            failures.append(f"run {name}: frame {fid} delta {px}px is not under {coarse}'s {coarse_px}px")
        if (name, fid) in FINE_BOUNDS:
            max_fraction, max_comp = FINE_BOUNDS[name, fid]
            bound = rp.LocalizedBound(max_changed_fraction=max_fraction, max_component_px=max_comp)
            failures += bound.failures(masks[name, fid], f"run {name} on {fid}")
        else:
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
