"""Verifies descape.unit_sprites -- resolution, fallbacks, tint and anchoring.

**Why the .sld bytes here are hand-built and minimal.** tests/test_sld_decoder.py
already has a much richer synthetic-file builder, but it exists to drive the
format's edge cases; this module only ever needs one valid file, and keeping
its fixture independent is deliberate -- a test that shares its input builder
with the code path it is checking can pass for the wrong reason. No game assets
are involved either way, matching the suite's standing posture (conftest points
CONFIG_PATH at a missing file, so no test ever sees a real install).

The rules pinned here were settled by measurement against the real install
rather than read off a spec, so each one records what would break:

- **Angle-major indexing.** frames[angle * frame_count]. Consecutive frames are
  animation steps of ONE facing, not adjacent angles, so an off-by-frame_count
  error yields a plausible-looking sprite of the wrong unit pose.
- **mirroring_mode is ignored.** The usual AoE2 convention stores half the
  angles and mirrors the rest; these files do not.
- **Player colour is a multiply masked by coverage**, never a palette lookup.
  The 256-entry playercolor_*.pal files have all-black entries above 127 while
  MAIN's luminance under the mask reaches 247, so a lookup blacks out most
  sprites -- a defect that is invisible on the minority of sprites dark enough
  to survive it.
- **The hotspot anchors at the FOOTPRINT'S centre**, which differs from the
  anchor tile's diamond centre by half a tile on an even span.
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from descape import asset_source, composite_backend, sld_decoder, sprite_fade, team_tint, unit_sprites
from testkit.review_pack import components

MAGIC = b"SLDX"
_HEADER = struct.Struct("<4s4HI")
_FRAME_HEADER = struct.Struct("<4H2BH")

MAIN = 0x01
SHADOW = 0x02
DAMAGE = 0x08
PLAYERCOLOR = 0x10

CANVAS = 8
HOTSPOT = 4
FILE_NAME = "t_synthetic_x1"
CONST = 4242


def bc1_solid(rgb565: int = 0xF800) -> bytes:
    """One 4x4 block, every texel endpoint 0. rgb565 > 0 keeps c0 > c1, which
    is the opaque four-colour mode."""
    return struct.pack("<HH", rgb565, 0) + bytes(4)


def bc4_solid(value: int = 255) -> bytes:
    """One 4x4 mask block at full coverage: a0 > a1 is the wide mode, and every
    index 0 selects a0."""
    return struct.pack("<BB", value, 0) + bytes(6)


def _layer(kind: int, blocks: list[bytes], box) -> bytes:
    if kind in (MAIN, SHADOW):
        body = struct.pack("<4H2B", *box, 0, 1)
    else:
        body = struct.pack("<2B", 0, 1)
    # A command's draw count is a single byte, so a block grid wider than 255
    # blocks needs several back-to-back draws rather than one -- real files do
    # the same thing.
    runs = [min(255, len(blocks) - i) for i in range(0, len(blocks), 255)]
    body += struct.pack("<H", len(runs))
    body += b"".join(bytes((0, n)) for n in runs)
    body += b"".join(blocks)
    return struct.pack("<I", 4 + len(body)) + body


def build_sld(frame_count: int, *, playercolor: bool = True, layout_tag: int = 16,
              magic: bytes = MAGIC, canvas: int = CANVAS,
              empty_frames: frozenset[int] = frozenset(), colour_base: int = 0) -> bytes:
    """A file of `frame_count` identical frames, each a solid MAIN block grid
    plus (optionally) a full-coverage PLAYERCOLOR mask. The hotspot sits at the
    canvas centre, as it does on every real frame. `empty_frames` carry no
    layers at all, like a palisade flag's art at the four non-tower variants.
    `colour_base` shifts the per-frame colour so two files can be told apart in
    a rendered image."""
    n_blocks = (canvas // 4) ** 2
    hotspot = canvas // 2
    out = bytearray(_HEADER.pack(magic, 4, frame_count, 0, layout_tag, 0))
    for i in range(frame_count):
        if i in empty_frames:
            out += _FRAME_HEADER.pack(canvas, canvas, hotspot, hotspot, 0, 0, i)
            continue
        ftype = MAIN | (PLAYERCOLOR if playercolor else 0)
        out += _FRAME_HEADER.pack(canvas, canvas, hotspot, hotspot, ftype, 0, i)
        # Frame index varies the colour so a wrong frame is detectable.
        out += _layer(
            MAIN, [bc1_solid(0x0800 * ((i + colour_base) % 30 + 1))] * n_blocks, (0, 0, canvas, canvas)
        )
        out += bytes([0xAA]) * ((4 - len(out)) % 4)
        if playercolor:
            out += _layer(PLAYERCOLOR, [bc4_solid()] * n_blocks, (0, 0, canvas, canvas))
            out += bytes([0xAA]) * ((4 - len(out)) % 4)
    return bytes(out)


@pytest.fixture
def install(tmp_path, monkeypatch):
    """A tmp directory shaped like an AoE2:DE install, with one .sld in it."""
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)

    def write(data: bytes, name: str = FILE_NAME) -> None:
        (graphics / f"{name}.sld").write_bytes(data)

    def register(*, angle_count=4, frame_count=3, const=CONST, file_name=FILE_NAME,
                 rotation_is_variant=False) -> None:
        entry = {"graphic_id": 1, "file_name": file_name,
                 "angle_count": angle_count, "mirroring_mode": 6,
                 "frame_count": frame_count}
        if rotation_is_variant:
            entry["rotation_is_variant"] = True
        monkeypatch.setattr(unit_sprites, "graphic_map", lambda: {const: entry})

    def register_composite(const: int, pieces: list[dict]) -> None:
        """`pieces` is a list of unit_graphic_map.json-shaped piece dicts
        (unit_id/file_name/angle_count/frame_count/dx/dy). The first is
        emitted as `const`'s own five fields too, matching the generator's
        own contract that the parent's own piece IS the entry's own graphic.
        It also gets `"parent": true` unless a caller already marked one."""
        if not any(p.get("parent") for p in pieces):
            pieces = [dict(pieces[0], parent=True), *pieces[1:]]
        parent = pieces[0]
        monkeypatch.setattr(
            unit_sprites, "graphic_map",
            lambda: {const: {
                "graphic_id": 1, "file_name": parent["file_name"],
                "angle_count": parent["angle_count"], "mirroring_mode": 6,
                "frame_count": parent["frame_count"], "pieces": pieces,
            }},
        )

    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield type("Install", (), {"write": staticmethod(write),
                               "register": staticmethod(register),
                               "register_composite": staticmethod(register_composite),
                               "graphics": graphics})
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


# --- angle resolution -------------------------------------------------


@pytest.mark.parametrize(
    ("rotation", "angle_count", "expected"),
    [
        # All the angle_count=16 rows carry ANGLE_ZERO_OFFSET_DEG's -45 degrees
        # as -2 steps -- these were 0/4/8/0/2/12/3 before that offset was
        # measured against the running game on 2026-08-24.
        (0.0, 16, 14),
        (math.pi / 2, 16, 2),
        (math.pi, 16, 6),
        (2 * math.pi, 16, 14),  # a full turn wraps back to where 0 lands
        (7.0, 16, 0),  # outside [0, 2pi) -- 574 real corpus units carry 7.0
        (-math.pi / 2, 16, 10),  # negative wraps too
        (1.0, 16, 1),  # a hand-typed value off the grid still rounds
        (0.0, 1, 0),
        (5.0, 1, 0),  # a single-angle graphic ignores rotation entirely
    ],
)
def test_angle_index_rounds_and_wraps(rotation, angle_count, expected):
    assert unit_sprites.angle_index(rotation, angle_count) == expected


def test_rotation_for_angle_index_inverts_angle_index_for_every_real_angle_count():
    """GH #167's facet preview draws a measured stored index through the
    inverse, so a drift between the two shows the wrong frame. Every count in
    the shipped graphic table, both zero points; reports every failing input."""
    graphics = json.loads(Path(unit_sprites.__file__).with_name("unit_graphic_map.json").read_text())["graphics"]
    counts = sorted({int(entry["angle_count"]) for entry in graphics.values()})
    assert 16 in counts and 32 in counts
    bad = []
    for offset in (unit_sprites.ANGLE_ZERO_OFFSET_DEG, unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG):
        for n in counts:
            for k in range(n):
                rotation = unit_sprites.rotation_for_angle_index(k, n, offset)
                if not 0.0 <= rotation < 2 * math.pi or unit_sprites.angle_index(rotation, n, offset) != (k if n > 1 else 0):
                    bad.append((offset, n, k, rotation))
    assert not bad, bad


@pytest.mark.parametrize("angle_count", [2, 3, 4, 5, 6, 25])
def test_the_zero_offset_is_skipped_when_it_is_not_a_whole_stored_frame(angle_count):
    """Walls. They store 5 angles, so a 45-degree offset is 0.625 of a frame
    and cannot select a stored one -- applying it re-quantized every facing to
    a neighbour and rotated every wall by a full 72-degree frame, which is
    exactly what a live window showed on 2026-08-24 once units were fixed.

    So the offset is skipped unless it lands on a whole frame, and these
    graphics must behave EXACTLY as they did before ANGLE_ZERO_OFFSET_DEG
    existed. Pinned against a local re-implementation of the old expression
    rather than against hardcoded indices: the point is byte-for-byte
    preservation of the old mapping, and a hardcoded table would not say that.

    The rotations are real values measured from the example corpus, not
    invented: stone walls carry integers 0..4 AND exact k*2pi/5 radians.
    """
    def old_mapping(rotation: float) -> int:
        return round(rotation / (2 * math.pi) * angle_count) % angle_count

    for rotation in (0.0, 1.0, 2.0, 3.0, 4.0, 1.2566, 2.5133, 3.7699, 5.0265):
        assert unit_sprites.angle_index(rotation, angle_count) == old_mapping(rotation), (
            f"angle_count={angle_count} rotation={rotation} moved. The zero offset is "
            f"{unit_sprites.ANGLE_ZERO_OFFSET_DEG / (360.0 / angle_count):.3f} frames here, "
            f"not a whole one, so it must not be applied at all"
        )


@pytest.mark.parametrize("angle_count", [8, 16, 32, 72])
def test_the_zero_offset_is_the_same_ANGLE_whatever_angle_count_is(angle_count):
    """The property the old index-space constant could not express, and the
    reason it was wrong rather than merely differently-written.

    `ANGLE_ZERO_INDEX = 0` was a fixed INDEX offset. Index 0 is a fixed compass
    direction for every graphic, so correcting the zero point by a real-world
    45 degrees is 1 step at angle_count 8 but 2 at 16 and 4 at 32 -- and
    angle_count is nowhere near uniform in the real data (16 dominates at 1,163
    graphics, 8 is rare at 76). Any index-space constant therefore mis-rotates
    every graphic that does not share the angle_count it was tuned on.

    Chosen angle_counts are all divisors of 360/ANGLE_ZERO_OFFSET_DEG's step so
    the expected index is exact, which keeps this an equality rather than a
    tolerance that could absorb the very error it is checking.
    """
    step_deg = 360.0 / angle_count
    offset_steps = unit_sprites.ANGLE_ZERO_OFFSET_DEG / step_deg
    assert offset_steps == int(offset_steps), "pick angle_counts that divide the offset exactly"

    # Compared modulo a full turn, because the offset is signed and the index
    # is not: at -45 degrees, angle_count 16 wraps to index 14, which IS -45
    # degrees, just expressed as +315.
    index = unit_sprites.angle_index(0.0, angle_count)
    assert (index * step_deg) % 360.0 == unit_sprites.ANGLE_ZERO_OFFSET_DEG % 360.0, (
        f"rotation 0 lands on index {index} of {angle_count}, i.e. "
        f"{(index * step_deg) % 360.0} degrees, but the offset is "
        f"{unit_sprites.ANGLE_ZERO_OFFSET_DEG % 360.0} degrees. The offset must be angular, "
        f"not a fixed number of index steps"
    )


# --- Flat's own zero point (FLAT_ANGLE_ZERO_OFFSET_DEG) ---------------


def _angle_entry(angle_count: int) -> dict:
    """A graphic_map()-shaped record for a plain facing graphic. CONST is not
    in the committed unit_graphic_map.json, so rotation_is_variant() reads
    False for it and _frame_for() takes the angle branch."""
    return {"graphic_id": 1, "file_name": FILE_NAME, "angle_count": angle_count,
            "mirroring_mode": 6, "frame_count": 1}


def test_the_flat_offset_is_the_iso_offset_plus_the_grid_rotation():
    """Not a hardcoded 0.0. iso_geometry projects world +x to screen up-right
    and +y to down-right, so the iso screen is the world rotated -45 degrees
    while Flat's top-down grid puts +x at 0 and +y at +90. Flat is therefore
    iso plus a 45-degree apparent facing, which is the ONE relationship worth
    pinning: re-measure either constant against the game and this says whether
    the pair still describes the same two projections."""
    delta = (unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG - unit_sprites.ANGLE_ZERO_OFFSET_DEG) % 360.0
    assert delta == 45.0, (
        f"the two zero points differ by {delta} degrees, not the 45 the iso grid "
        f"rotation accounts for"
    )


@pytest.mark.parametrize("angle_count", [8, 16, 32, 72])
def test_the_flat_offset_moves_the_frame_by_an_eighth_of_a_turn(angle_count):
    """45 degrees expressed in THIS graphic's own steps, which is the property
    an index-space constant could not carry (see the iso sibling above). Only
    angle_counts that are multiples of 8 land the offset on a whole stored
    step, so only these can show the shift at all."""
    entry = _angle_entry(angle_count)
    assert not unit_sprites.rotation_is_variant(CONST), "this must take the angle branch"
    iso = unit_sprites._frame_for(CONST, entry, 0.0)
    flat = unit_sprites._frame_for(CONST, entry, 0.0, unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG)
    assert (flat - iso) % angle_count == angle_count // 8, (
        f"angle_count={angle_count}: iso resolves frame {iso} and flat frame {flat}, "
        f"a shift of {(flat - iso) % angle_count} steps rather than the "
        f"{angle_count // 8} that 45 degrees is here"
    )


@pytest.mark.parametrize("angle_count", [3, 5, 25])
def test_the_two_offsets_agree_where_neither_lands_on_a_stored_step(angle_count):
    """And the agreement is a COINCIDENCE of the two values, not an invariant.
    angle_index() skips an offset that does not land on a whole stored step,
    so the iso -45 is discarded here; Flat's offset is genuinely zero and so
    changes nothing. Two different reasons reaching the same index. Re-measure
    FLAT_ANGLE_ZERO_OFFSET_DEG to something non-zero and this stops holding,
    which is why the failure message says why rather than just what."""
    entry = _angle_entry(angle_count)
    iso = unit_sprites._frame_for(CONST, entry, 1.0)
    flat = unit_sprites._frame_for(CONST, entry, 1.0, unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG)
    assert iso == flat, (
        f"angle_count={angle_count} is not a multiple of 8, so angle_index() drops the "
        f"iso offset entirely and Flat's own offset is "
        f"{unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG}. They agree only while that is 0.0; "
        f"a re-measured flat offset belongs in this test's expectation, not in a skip"
    )


@pytest.mark.parametrize("unit_const", [117, 264])
def test_the_flat_offset_never_reaches_the_variant_path(unit_const):
    """A real wall const and a real cliff const. By construction, not by luck:
    a variant index is a SHAPE, not a facing, so no camera zero point applies
    to it, and threading the offset as a parameter is what keeps that true.
    Pre-rotating `rotation` at icon_for()'s door by an ANGLE would land a
    mutated value in variant_index(), which AGENTS.md's hard rules forbid.
    flat_art()'s wall turn at that door (GH #151) is not that: it reads the
    stored value once, unmodified, through variant_index() and hands down a
    literal shape index, pinned by the flat_art tests below.

    A third, deliberately absurd offset of exactly one stored step is probed
    alongside the two real ones, and that is what keeps this non-vacuous:
    both real offsets happen to agree on the angle branch too at these
    angle_counts (5 and 25, neither a multiple of 8), so comparing only those
    would pass without the variant branch ignoring anything.
    """
    entry = unit_sprites.graphic_map()[unit_const]
    angle_count = int(entry["angle_count"])
    assert unit_sprites.rotation_is_variant(unit_const), "this must take the variant branch"

    one_step = 360.0 / angle_count
    assert unit_sprites.angle_index(0.0, angle_count, one_step) != unit_sprites.angle_index(
        0.0, angle_count
    ), "the probe offset must move the ANGLE branch, or this proves nothing"

    for rotation in (0.0, 1.0, 2.0, 3.0, 4.0, 7.0):
        iso = unit_sprites._frame_for(unit_const, entry, rotation)
        for offset in (unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG, one_step):
            got = unit_sprites._frame_for(unit_const, entry, rotation, offset)
            assert got == iso, (
                f"const {unit_const} rotation {rotation}: offset {offset} moved the "
                f"variant frame from {iso} to {got}"
            )


# --- Flat's wall and gate turn (GH #151) -------------------------------


# One run direction per 45 degrees of world angle, as integer tile steps:
# +x, +x+y, +y and -x+y (the same axis as +x-y).
_RUN_DIRS = tuple(
    (round(math.cos(math.radians(i * 45))), round(math.sin(math.radians(i * 45)))) for i in range(4)
)


def _flat_screen_axis(d: tuple[int, int]) -> float:
    """A tile step's direction on Flat's top-down grid (+x right, +y down), mod 180."""
    return math.degrees(math.atan2(d[1], d[0])) % 180.0


def _iso_screen_axis(d: tuple[int, int]) -> float:
    """A tile step's iso screen direction from iso_geometry's own projection,
    with y doubled to undo the 2:1 squash, mod 180."""
    from descape import iso_geometry

    proj = iso_geometry.canvas_size_and_origin(8, 8, 64, iso_geometry.MIN_ELEVATION, iso_geometry.MAX_ELEVATION)
    x0, y0 = iso_geometry.tile_screen_origin(0, 0, 0, proj)
    x1, y1 = iso_geometry.tile_screen_origin(d[0], d[1], 0, proj)
    assert proj.half_w == 2 * proj.half_h, "the squash this undoes is not 2:1"
    return math.degrees(math.atan2(2 * (y1 - y0), x1 - x0)) % 180.0


def _run_shape(d: tuple[int, int]) -> int:
    """The stored shape of a wall whose two neighbours lie along `d`."""
    mask = unit_sprites.neighbour_mask(0, 0, {d, (-d[0], -d[1])}, diagonals=True)
    return unit_sprites.wall_variant_from_neighbours8(mask)


def test_the_flat_run_turn_is_the_two_zero_points_difference():
    delta = (unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG - unit_sprites.ANGLE_ZERO_OFFSET_DEG) % 360
    assert delta == unit_sprites.FLAT_RUN_STEPS * 45


def test_flat_draws_each_wall_run_with_the_frame_whose_iso_art_points_its_flat_way():
    """From first principles, not from the table: the frame Flat draws for a
    run along `d` is the iso art of some other run d', and d''s iso screen
    direction must be `d`'s own direction on the flat grid."""
    shape_dir = {_run_shape(d): d for d in _RUN_DIRS}
    assert sorted(shape_dir) == [0, 1, 3, 4], shape_dir
    for d in _RUN_DIRS:
        drawn = unit_sprites.flat_wall_shape(_run_shape(d))
        assert _iso_screen_axis(shape_dir[drawn]) == pytest.approx(_flat_screen_axis(d)), (
            f"a run along {d} draws shape {drawn}, whose iso art runs along {shape_dir[drawn]}"
        )
    assert unit_sprites.flat_wall_shape(2) == 2, "the tower has no direction to turn"


def test_flat_draws_each_gate_with_the_sibling_whose_iso_art_points_its_flat_way():
    """The same check over gate_orientation's cycle, whose step i runs along
    i * RUN_ANGLE_STEP_DEG in the world."""
    from descape import gate_orientation

    step = gate_orientation.RUN_ANGLE_STEP_DEG
    assert step == 45
    groups = gate_orientation.groups()
    assert len(groups) == 24
    for consts in groups.values():
        for i, const in enumerate(consts):
            turned, _rotation = unit_sprites.flat_art(const, 0.0)
            j = consts.index(turned)
            assert _iso_screen_axis(_RUN_DIRS[j]) == pytest.approx(_flat_screen_axis(_RUN_DIRS[i])), (
                f"gate {const} (step {i}) draws sibling {turned} (step {j})"
            )


# Archer (ANGLE), a cliff, an oak tree and a GAIA doodad (barrels).
@pytest.mark.parametrize("unit_const", [4, 264, 349, 1330])
def test_flat_art_leaves_every_non_wall_non_gate_untouched(unit_const):
    rotation = 37.0
    got_const, got_rotation = unit_sprites.flat_art(unit_const, rotation)
    assert got_const == unit_const
    assert got_rotation is rotation, "the stored rotation must come back as the same object"


def test_flat_art_turns_every_wall_through_its_stored_shape():
    walls = unit_sprites.wall_family_consts()
    assert len(walls) == 9, walls
    radians = [k * 2 * math.pi / 5 for k in range(5)]
    for const in walls:
        for rotation in (0.0, 1.0, 2.0, 3.0, 4.0, *radians, 5.969026, 7.0):
            want = float(unit_sprites.flat_wall_shape(unit_sprites.variant_index(rotation, 5)))
            assert unit_sprites.flat_art(const, rotation) == (const, want), (const, rotation)


def test_flat_art_turns_every_gate_to_its_next_sibling():
    from descape import gate_orientation

    gates = [c for consts in gate_orientation.groups().values() for c in consts]
    assert len(gates) == 96
    for const in gates:
        for rotation in (0.0, 7.0):
            got = unit_sprites.flat_art(const, rotation)
            assert got == (gate_orientation.cycle_const(const, 1), rotation), const


# --- variant resolution: walls, whose frames are shapes not facings ----


@pytest.mark.parametrize(
    ("rotation", "expected"),
    [
        # The two the bug report and the frame decode pin as currently wrong:
        # angle_index() gives 2 and 3 here, so an isolated post drew the tall
        # tower and then a wall run instead of the narrow column.
        (3.0, 3),
        (4.0, 4),
        # Right by luck under the radians reading, pinned so an edit cannot
        # flip them silently.
        (0.0, 0),
        (1.0, 1),
        (2.0, 2),
        # The other convention real files ship for the SAME graphic: the index
        # re-encoded as k*2pi/5 radians. 2.513274 is the one a naive
        # round-the-raw-value would misfile as 3 -- it sits 0.4867 from 3 and
        # 0.5133 from 2.
        (1.256637, 1),
        (2.513274, 2),
        (3.769911, 3),
        (5.026548, 4),
    ],
)
def test_variant_index_reads_both_stored_conventions(rotation, expected):
    assert unit_sprites.variant_index(rotation, 5) == expected


@pytest.mark.parametrize("rotation", [5.969026, 3.298672, 4.084071, 5.0, -1.5])
def test_variant_index_is_in_range_for_hand_rotated_outliers(rotation):
    """The three measured real-world outliers (one 5.969026 among 1361
    Palisade Wall placements; one each of 3.298672 and 4.084071 among 4437
    Stone Wall placements) plus two synthetic edges: 5.0, which is an integer
    but OUT of [0, 5) so it must fall to the angle branch, and a negative.

    Only in-range determinism is asserted, not a specific frame. There is no
    ground truth for a freely-rotated wall piece -- the premise is that the
    frames are discrete shapes, not a continuum -- so pinning a "correct"
    answer here would be inventing one.
    """
    got = unit_sprites.variant_index(rotation, 5)
    assert got in range(5)
    assert got == unit_sprites.variant_index(rotation, 5)


@pytest.mark.parametrize("rotation", [0.0, 3.0, 7.0, -2.5])
def test_variant_index_ignores_rotation_for_a_single_frame_graphic(rotation):
    assert unit_sprites.variant_index(rotation, 1) == 0


@pytest.mark.parametrize(("offset", "variants", "file_frames", "stored", "frame"), [
    (6, 12, 27, 11.0, 17),  # Spruce Green, frames 6..17 of the shared AoE:DE spruce file
    (6, 12, 27, 13.0, 7),  # past its run: wraps inside it, never Fir Red's 18..23
    (8, 8, 16, 11.0, 11),  # Tree Oak 56's stored 11 (one corpus placement), not frame 19 past the file
    (0, 8, 16, 11.0, 3),  # Tree Oak 144, the run starting the same file: never Oak 56's 8..15
])
def test_a_variant_run_inside_a_shared_file_wraps_within_its_own_variants(offset, variants, file_frames, stored, frame):
    entry = {
        "file_name": "n_all_x1", "angle_count": variants, "frame_count": 1,
        "variant_count": variants, "frame_offset": offset, "rotation_is_variant": True,
    }
    assert unit_sprites._dispatch(entry, stored, None, None, 0, True, lambda: file_frames) == frame


def test_the_zero_offset_never_reaches_the_variant_path():
    """By construction, not because it is skipped at angle_count 5.

    ANGLE_ZERO_OFFSET_DEG corrects a camera-relative facing; a variant-index
    graphic has no facing to correct. Checked at angle_count 8, where the
    offset IS a whole stored step and angle_index() therefore applies it, so
    the two functions provably disagree -- at angle_count 5 they would agree
    for the wrong reason and this test would pass vacuously.

    The expected angle_index is derived from the constant rather than
    hardcoded, so re-measuring the offset against the game does not redden a
    test about something else.
    """
    offset_steps = unit_sprites.ANGLE_ZERO_OFFSET_DEG / (360.0 / 8)
    assert offset_steps == int(offset_steps), "pick an angle_count the offset divides exactly"
    assert unit_sprites.angle_index(0.0, 8) == int(offset_steps) % 8
    assert unit_sprites.angle_index(0.0, 8) != 0, "otherwise the disagreement below is vacuous"
    assert unit_sprites.variant_index(0.0, 8) == 0


def test_the_real_wall_consts_are_gated_onto_the_variant_path():
    """The gate itself, not variant_index(). 117 is the direct-decode case;
    the rest come from the plan's corpus profiling. Aqueduct (231) and Granary
    (1089) are generated-VARIANT too (2026-09-06 Tier B plan settled the TODO
    item that had left them unresolved -- thin corpus evidence for either
    reading on their own, but they share the same unit.type != 70 discriminator
    as the confirmed wall family). 4 and 74 are ordinary creatable units and
    must stay on angle_index()."""
    for const in (72, 117, 119, 155, 370, 788, 1062, 2678, 231, 1089):
        assert unit_sprites.rotation_is_variant(const), const
    for const in (4, 74):
        assert not unit_sprites.rotation_is_variant(const), const


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        (0, None),  # isolated -- no table entry, the caller supplies the tower
        (unit_sprites.WEST | unit_sprites.EAST, 0),
        (unit_sprites.NORTH | unit_sprites.SOUTH, 1),
        (unit_sprites.WEST, 2),
        (unit_sprites.NORTH, 2),
        (unit_sprites.WEST | unit_sprites.NORTH, 2),
        (unit_sprites.WEST | unit_sprites.EAST | unit_sprites.NORTH, 2),
        (unit_sprites.WEST | unit_sprites.EAST | unit_sprites.NORTH | unit_sprites.SOUTH, 2),
    ],
)
def test_wall_variant_from_neighbours(mask, expected):
    assert unit_sprites.wall_variant_from_neighbours(mask) == expected


# --- the 8-bit superset (2026-09-19 wall-runs plan) -------------------


def _junction_masks() -> dict[int, int]:
    """TASK-581's eight masks: one orthogonal bit times the two diagonal pairs."""
    return {
        bit | pair: shape
        for bit in (unit_sprites.WEST, unit_sprites.EAST, unit_sprites.NORTH, unit_sprites.SOUTH)
        for pair, shape in unit_sprites.DIAGONAL_RUNS
    }


def test_there_are_exactly_eight_junction_masks():
    assert len(_junction_masks()) == 8


@pytest.mark.parametrize("mask", range(256))
def test_wall_variant_from_neighbours8_is_a_superset_of_the_4_bit_function(mask):
    """The property that lets the write side use the 8-bit function while
    the render side keeps calling the 4-bit one: wherever the orthogonal
    nibble says anything at all, the two agree exactly, except at the eight
    junction masks (TASK-581), where the 4-bit table cannot see the run."""
    orthogonal = mask & unit_sprites.ORTHOGONAL_MASK
    if not orthogonal or mask in _junction_masks():
        return
    assert unit_sprites.wall_variant_from_neighbours8(mask) == (
        unit_sprites.wall_variant_from_neighbours(orthogonal)
    )


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        # The two diagonal-run interiors -- the indices no code in this tree
        # could previously derive. Measured 608/609 and 359/359 over the
        # integer-encoded corpus.
        (unit_sprites.NE | unit_sprites.SW, 4),
        (unit_sprites.NW | unit_sprites.SE, 3),
        # Diagonal run ends: a tower, mirroring the 4-bit function's own
        # single-orthogonal-bit case. Measured 72/72 and 53/53.
        (unit_sprites.NE, 2),
        (unit_sprites.SW, 2),
        (unit_sprites.NW, 2),
        (unit_sprites.SE, 2),
        # A bend in diagonal space, 30/30.
        (unit_sprites.NE | unit_sprites.NW, 2),
        (unit_sprites.NE | unit_sprites.SE, 2),
        # Three or four diagonals: no measured row, and "other" is 2.
        (unit_sprites.NE | unit_sprites.SW | unit_sprites.NW, 2),
        (unit_sprites.NE | unit_sprites.SE | unit_sprites.SW | unit_sprites.NW, 2),
    ],
)
def test_wall_variant_from_neighbours8_resolves_the_diagonal_only_masks(mask, expected):
    assert unit_sprites.wall_variant_from_neighbours8(mask) == expected


def test_wall_variant_from_neighbours8_leaves_mask_zero_underivable():
    """Deliberately None rather than the 2 that 24 of 24 isolated corpus
    walls store: that keeps this function's contract identical to the 4-bit
    one at every mask. "A lone wall is a tower" is its callers' policy
    (wall_run, and wall_drawn_shape() on the render side)."""
    assert unit_sprites.wall_variant_from_neighbours8(0) is None


@pytest.mark.parametrize(("mask", "expected"), sorted(_junction_masks().items()))
def test_one_orthogonal_stub_on_a_diagonal_run_keeps_the_run(mask, expected):
    """TASK-581: a single wall meeting a diagonal run's interior. 16 of 18
    integer corpus walls with exactly this mask store the run, not 2."""
    assert unit_sprites.wall_variant_from_neighbours8(mask) == expected


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        # A third diagonal: only 1 of 4 corpus walls store the run.
        (unit_sprites.WEST | unit_sprites.NE | unit_sprites.SW | unit_sprites.NW, 2),
        (unit_sprites.NORTH | unit_sprites.NW | unit_sprites.SE | unit_sprites.SW, 2),
        # A corner plus a pair: split 1:1 in the corpus, stays 2.
        (unit_sprites.NORTH | unit_sprites.EAST | unit_sprites.NE | unit_sprites.SW, 2),
        # A straight run crossed by a pair keeps its axis.
        (unit_sprites.WEST | unit_sprites.EAST | unit_sprites.NE | unit_sprites.SW, 0),
        (unit_sprites.NORTH | unit_sprites.SOUTH | unit_sprites.NW | unit_sprites.SE, 1),
        # One orthogonal bit and a single diagonal: a tower.
        (unit_sprites.WEST | unit_sprites.NE, 2),
    ],
)
def test_other_orthogonal_masks_with_diagonals_keep_the_4_bit_answer(mask, expected):
    assert unit_sprites.wall_variant_from_neighbours8(mask) == expected


# --- the shared mask builder ------------------------------------------


def test_neighbour_mask_orthogonal_bits_match_the_sign_convention():
    """NORTH is -y and EAST is +x -- pinned here because render.py's read
    side and wall_run.py's write side now share this one function, and a
    convention that drifted between them would fail silently."""
    tiles = {(5, 4), (4, 5), (6, 5), (5, 6)}
    mask = unit_sprites.neighbour_mask(5, 5, tiles)
    assert mask == (
        unit_sprites.NORTH | unit_sprites.WEST | unit_sprites.EAST | unit_sprites.SOUTH
    )
    assert unit_sprites.neighbour_mask(5, 5, {(5, 4)}) == unit_sprites.NORTH
    assert unit_sprites.neighbour_mask(5, 5, {(6, 5)}) == unit_sprites.EAST


def test_neighbour_mask_diagonal_bits_match_the_sign_convention():
    assert unit_sprites.neighbour_mask(5, 5, {(6, 4)}, diagonals=True) == unit_sprites.NE
    assert unit_sprites.neighbour_mask(5, 5, {(6, 6)}, diagonals=True) == unit_sprites.SE
    assert unit_sprites.neighbour_mask(5, 5, {(4, 6)}, diagonals=True) == unit_sprites.SW
    assert unit_sprites.neighbour_mask(5, 5, {(4, 4)}, diagonals=True) == unit_sprites.NW


def test_neighbour_mask_ignores_diagonals_by_default():
    """The default is exactly the 4-bit mask the render side was calibrated
    on, so switching render.py onto this helper cannot change its answer."""
    corners = {(4, 4), (6, 4), (4, 6), (6, 6)}
    assert unit_sprites.neighbour_mask(5, 5, corners) == 0
    assert unit_sprites.neighbour_mask(5, 5, corners, diagonals=True) == (
        unit_sprites.NE | unit_sprites.SE | unit_sprites.SW | unit_sprites.NW
    )


def test_wall_family_consts_is_the_eight_walls_plus_aqueduct():
    consts = unit_sprites.wall_family_consts()
    assert consts == (72, 117, 119, 155, 231, 370, 788, 1062, 2678)
    assert all(unit_sprites.rotation_variant_eligible(c) for c in consts)


@pytest.mark.parametrize(
    ("rotation", "angle_count", "expected"),
    [
        (0.0, 5, True),
        (4.0, 5, True),
        (3.9999999, 5, True),  # inside the 1e-6 window
        (5.0, 5, False),  # an integer, but out of [0, angle_count)
        (1.256637, 5, False),  # index 1's radian encoding
        (2.513274, 5, False),  # the value closest to a DIFFERENT integer --
        # variant_index()'s own hard case, checked here too since a wrong
        # classification would misfile precondition 3.
    ],
)
def test_is_literal_variant_index(rotation, angle_count, expected):
    assert unit_sprites.is_literal_variant_index(rotation, angle_count) == expected


def test_rotation_variant_eligible_requires_variant_const_and_five_angles(install):
    """Preconditions 1-2 only -- rotation itself plays no part here."""
    install.register(const=117, angle_count=5)
    assert unit_sprites.rotation_variant_eligible(117)

    install.register(const=117, angle_count=4)
    assert not unit_sprites.rotation_variant_eligible(117), "angle_count != 5 must not transfer the mask table"

    install.register(const=4, angle_count=5)
    assert not unit_sprites.rotation_variant_eligible(4), "an ordinary (non-variant) const stays excluded"


def test_a_gated_const_resolves_a_different_frame_than_an_ungated_one(install):
    """The wiring in sprite_for(), which neither the pure-function tests nor
    the gate test above can reach.

    Rotation 3.0 at angle_count 5 is the reported bug: angle_index() collapses
    it onto frame 2, the same frame rotation 2.0 selects, so a lone post drew
    the tall tower. Asserted through real decoded frame colours rather than
    through either function's return value, so the test measures what actually
    got drawn. No PLAYERCOLOR layer, so no tint, so the frame's own colour
    survives.

    Non-vacuity: emptying _ROTATION_VARIANT_CONSTS turns this red, verified by
    mutation rather than assumed.
    """
    install.write(build_sld(15, playercolor=False))
    install.register(angle_count=5, frame_count=3, const=117, rotation_is_variant=True)

    def colour(rotation):
        got = unit_sprites.sprite_for(117, rotation, 0, 32)
        assert got is not None
        return tuple(int(v) for v in got.rgba[0, 0, :3])

    assert colour(3.0) != colour(2.0)

    def colour_of(frame_index):
        native = unit_sprites._native_frame(FILE_NAME, frame_index)
        return tuple(int(v) for v in native[0][0, 0, :3])

    # Exact frames, not just "they differ": frame_count=3 makes the stride
    # visible, so a variant-3 read lands on 9 where the old angle read landed
    # on 6.
    assert colour(3.0) == colour_of(3 * 3)
    assert colour(2.0) == colour_of(2 * 3)


def test_frame_index_is_angle_major(install):
    """frames[angle * frame_count], not frames[angle]. Consecutive frames are
    animation steps of one facing, so the two differ by a whole pose."""
    install.write(build_sld(12, playercolor=False))
    install.register(angle_count=4, frame_count=3)
    quarter = 2 * math.pi / 4
    # No PLAYERCOLOR layer, so no tint and the frame's own colour survives to be
    # compared: the team shader would flatten these synthetic colours.
    got = [unit_sprites.sprite_for(CONST, quarter * a, 0, 32) for a in range(4)]
    assert all(g is not None for g in got)
    # Frame colours vary per frame index; angle-major picks 0, 3, 6, 9, so four
    # distinct colours. Frame-major would pick 0, 1, 2, 3 -- also four, but the
    # wrong ones, which is why the exact frames are checked below rather than
    # just their count.
    colours = [tuple(int(v) for v in g.rgba[0, 0, :3]) for g in got]
    assert len(set(colours)) == 4, colours

    def colour_of(frame_index):
        native = unit_sprites._native_frame(FILE_NAME, frame_index)
        return tuple(int(v) for v in native[0][0, 0, :3])

    # Resolved through angle_index rather than assuming angle a lands on stored
    # index a: this test's subject is the STRIDE (frames[index * frame_count]),
    # and hardcoding the identity mapping would make it fail whenever
    # ANGLE_ZERO_OFFSET_DEG changes -- which says nothing about the stride.
    expected = [unit_sprites.angle_index(quarter * a, 4) for a in range(4)]
    assert sorted(expected) == [0, 1, 2, 3], f"the four facings must stay distinct, got {expected}"
    assert colours == [colour_of(i * 3) for i in expected]


def test_mirroring_mode_does_not_halve_the_stored_angles(install):
    """All angle_count angles are stored; mirroring_mode is not consulted.
    Measured over 400 real graphics: total_frames - angle_count*frame_count is
    0 or 1, never half."""
    install.write(build_sld(12))
    install.register(angle_count=4, frame_count=3)
    last = unit_sprites.sprite_for(CONST, 2 * math.pi * 3 / 4, 1, 32)
    assert last is not None  # angle 3 exists, i.e. frame 9 was reachable


# --- fallbacks: every failure returns None, never raises ---------------


def test_unknown_unit_const_falls_back(install):
    install.write(build_sld(4))
    install.register()
    assert unit_sprites.sprite_for(CONST + 1, 0.0, 1, 32) is None


def test_no_install_configured_falls_back(install):
    install.write(build_sld(4))
    install.register()
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is None


def test_missing_file_falls_back(install):
    install.register(file_name="t_absent_x1")
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is None


def test_bad_magic_falls_back(install):
    install.write(build_sld(4, magic=b"NOPE"))
    install.register()
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is None


def test_zero_byte_file_falls_back(install):
    """One real file in the install is zero bytes long."""
    install.write(b"")
    install.register()
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is None


def test_the_fourteen_layout_variant_falls_back(install):
    """226 real files use it and no known decoder reads them."""
    install.write(build_sld(4, layout_tag=14))
    install.register()
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is None


def test_a_frame_index_past_the_files_real_end_falls_back(install):
    """angle_count * frame_count overruns the true frame count on a minority of
    real graphics, so the FILE's count is what gets trusted, not the .dat's
    arithmetic. Without the guard this is a wrong frame or a crash."""
    install.write(build_sld(4))  # only 4 frames on disk
    install.register(angle_count=4, frame_count=3)  # claims 12
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is not None  # angle 0 -> 0
    assert unit_sprites.sprite_for(CONST, math.pi, 1, 32) is None  # angle 2 -> 6


def test_a_frame_that_fails_to_decode_falls_back(install, monkeypatch):
    """decode_frame() RAISES SLDError; only load_sld() is the never-raises
    half. An uncaught one would crash the whole render."""
    install.write(build_sld(4))
    install.register()

    def boom(self, index, data=None, **kwargs):
        raise unit_sprites.SLDError("synthetic")

    monkeypatch.setattr("descape.sld_decoder.SLDFile.decode_frame", boom)
    unit_sprites.clear_caches()
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is None


# --- player colour ----------------------------------------------------


def test_the_tint_stays_inside_the_mask():
    """The shader's values are tests/test_team_tint.py's; this pins where it applies."""
    main = np.zeros((4, 4, 4), np.uint8)
    main[..., :3] = 200
    main[..., 3] = 255
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[:2, :, 0] = 255  # full coverage on the top half only
    mask[:2, :, 3] = 255

    red = unit_sprites._tinted(main, mask, (255, 0, 0))
    assert red[0, 0, 0] > red[0, 0, 1] == red[0, 0, 2]
    assert tuple(red[3, 0, :3]) == (200, 200, 200)  # outside the mask, untouched

    blue = unit_sprites._tinted(main, mask, (0, 0, 255))
    differ = np.any(red[..., :3] != blue[..., :3], axis=-1)
    assert differ[:2, :].all() and not differ[2:, :].any()


def test_the_tint_never_touches_alpha():
    """Load-bearing for _build_icon's single-piece reorder: the ink bbox is
    read off alpha, so tinting before or after the crop must see one bbox."""
    rng = np.random.default_rng(3)
    main, pc = _random_layers(rng, 23, 17)
    for team in (*unit_sprites.TEAM_COLORS, (0, 0, 0), (37, 201, 90)):
        assert np.array_equal(unit_sprites._tinted(main, pc, team)[..., 3], main[..., 3])


def test_partial_coverage_blends_rather_than_switching():
    main = np.zeros((1, 1, 4), np.uint8)
    main[..., :3] = 200
    mask = np.zeros((1, 1, 4), np.uint8)
    mask[..., 3] = 255
    mask[..., 0] = 255
    full = unit_sprites._tinted(main, mask, (255, 0, 0))[0, 0, 1]
    mask[..., 0] = 128
    half = unit_sprites._tinted(main, mask, (255, 0, 0))[0, 0, 1]
    assert full < half < 200  # between the full shade and MAIN


def _random_layers(rng, h, w):
    """A main/playercolor pair shaped like _cropped_to_ink's output: partial
    coverage, alpha-0 holes in both, and a mask whose red channel varies."""
    main = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    main[..., 3][rng.random((h, w)) < 0.3] = 0
    pc = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    pc[..., 3][rng.random((h, w)) < 0.4] = 0
    return main, pc


@pytest.mark.parametrize(("h", "w", "out_h", "out_w"), [
    (13, 7, 1, 1), (40, 25, 7, 4), (37, 53, 6, 9), (9, 9, 9, 9), (64, 48, 11, 13), (5, 3, 1, 2),
])
def test_resize_and_tint_commute(h, w, out_h, out_w):
    """_draw_for_entry tints AFTER the resize (cold-build perf, 2026-09-28).
    That is only exact because _resize_rgba is a pure gather and _tinted is
    per-pixel; this pins that, including None playercolor and a white team."""
    rng = np.random.default_rng(h * 1000 + w)
    main, pc = _random_layers(rng, h, w)
    for team in [(255, 0, 0), (37, 201, 90), (0, 0, 0), (255, 255, 255)]:
        for mask in (pc, None):
            small_main = unit_sprites._resize_rgba(main, out_w, out_h)
            small_pc = None if mask is None else unit_sprites._resize_rgba(mask, out_w, out_h)
            after = unit_sprites._tinted(small_main, small_pc, team)
            before = unit_sprites._resize_rgba(unit_sprites._tinted(main, mask, team), out_w, out_h)
            assert np.array_equal(after, before)


def test_a_tinted_sprite_is_the_resized_tint_and_tints_the_small_pair(install, monkeypatch):
    """sprite_for with a non-GAIA team equals resize(_tinted(native)), on a
    random-content native frame, and _tinted only ever sees the decimated pair.
    The second half is what fails if the tint moves back to native size."""
    install.write(build_sld(4))
    install.register(angle_count=1, frame_count=1)
    rng = np.random.default_rng(7)
    main, pc = _random_layers(rng, 90, 70)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 35, 80))
    seen = []
    real_tinted = unit_sprites._tinted

    def spy(m, p, *team):
        seen.append(m.shape)
        return real_tinted(m, p, *team)

    monkeypatch.setattr(unit_sprites, "_tinted", spy)
    unit_sprites.clear_caches()
    team_index = 3
    draw = unit_sprites.sprite_for(CONST, 0.0, team_index, 32)
    team = unit_sprites.TEAM_COLORS[team_index]
    want = unit_sprites._resize_rgba(real_tinted(main, pc, team), *draw.rgba.shape[1::-1])
    assert draw.rgba.shape[:2] != main.shape[:2]
    assert np.array_equal(draw.rgba, want)
    assert seen == [draw.rgba.shape]


# --- the uint32 gather and the covered-only tint (zoom sprite walk) ----


def _reference_resize(rgba, width, height):
    """_resize_rgba as it was before 2026-09-29: a per-pixel fancy index."""
    src_h, src_w = rgba.shape[:2]
    ys = np.minimum((np.arange(height) * src_h) // height, src_h - 1)
    xs = np.minimum((np.arange(width) * src_w) // width, src_w - 1)
    return rgba[ys[:, None], xs[None, :]]


def _reference_tint(main, playercolor, team):
    """The shader over every pixel, kept where covered: the covered-only walk must change nothing else."""
    if playercolor is None:
        return main
    covered = (playercolor[..., 3] > 0) & (playercolor[..., 0] > 0)
    out = main.copy()
    shaded = team_tint._shade(main[..., :3].reshape(-1, 3), playercolor[..., 0].reshape(-1), team)
    out[..., :3] = np.where(covered[..., None], shaded.reshape((*main.shape[:2], 3)), main[..., :3])
    return out


_TEAMS = (*unit_sprites.TEAM_COLORS, (0, 0, 0), (37, 201, 90), (255, 255, 0))


@pytest.mark.parametrize(("h", "w", "out_h", "out_w"), [
    (13, 7, 1, 1), (40, 25, 7, 4), (37, 53, 6, 9), (9, 9, 9, 9), (5, 3, 1, 2),
    (30, 21, 40, 28), (21, 30, 28, 40), (17, 11, 34, 22), (7, 5, 23, 13),
    (1, 1, 5, 3), (3, 8, 1, 17), (1, 9, 4, 1),
])
def test_resize_matches_the_fancy_index_gather(h, w, out_h, out_w):
    """Downscale, identity, upscale (x1.33 both ways round, x2, odd sizes) and
    1-px sources and results, every case non-square in at least one side so a
    swapped row/column gather cannot pass."""
    rng = np.random.default_rng(h * 1000 + w * 10 + out_h)
    src = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    before = src.copy()
    got = unit_sprites._resize_rgba(src, out_w, out_h)
    want = _reference_resize(before, out_w, out_h)
    assert got.dtype == np.uint8 and got.shape == want.shape == (out_h, out_w, 4)
    assert np.array_equal(got, want)
    assert np.array_equal(src, before)
    assert not np.shares_memory(got, src)


def test_resize_gathers_from_a_non_contiguous_view():
    rng = np.random.default_rng(9)
    big = rng.integers(0, 256, (40, 30, 4), dtype=np.uint8)
    view = big[3:35:2, ::3]
    assert not view.flags.c_contiguous
    assert np.array_equal(unit_sprites._resize_rgba(view, 13, 21), _reference_resize(view, 13, 21))


@pytest.mark.parametrize("shape_dtype", [((6, 5, 3), np.uint8), ((6, 5, 4), np.float32), ((6, 5, 8), np.uint8)])
def test_resize_refuses_anything_but_rgba_uint8(shape_dtype):
    """The uint32 view is only the same gather for (H, W, 4) uint8."""
    shape, dtype = shape_dtype
    with pytest.raises(ValueError):
        unit_sprites._resize_rgba(np.zeros(shape, dtype=dtype), 3, 4)


def _coverage(rng, pc, kind):
    """pc reshaped into one coverage pattern: sparse, dense, none at all, or
    alpha set everywhere with a zero strength (red) on some of it."""
    pc = pc.copy()
    if kind == "sparse":
        pc[..., 3][rng.random(pc.shape[:2]) < 0.9] = 0
    elif kind == "dense":
        pc[..., 3] = 255
        pc[..., 0] = rng.integers(1, 256, pc.shape[:2], dtype=np.uint8)
    elif kind == "none":
        pc[..., 3] = 0
    elif kind == "zero_strength":
        pc[..., 3] = 255
        pc[..., 0][rng.random(pc.shape[:2]) < 0.5] = 0
    return pc


@pytest.mark.parametrize("kind", ["random", "sparse", "dense", "none", "zero_strength"])
@pytest.mark.parametrize(("h", "w"), [(23, 17), (1, 1), (8, 31)])
def test_tint_matches_the_whole_array_float_path(kind, h, w):
    """Byte-identical to the unmasked tint for every TEAM_COLORS entry and a
    few off-palette teams; inputs untouched; a fresh array even when nothing
    is covered, GAIA's included."""
    rng = np.random.default_rng(h * 100 + w)
    main, pc = _random_layers(rng, h, w)
    pc = _coverage(rng, pc, kind)
    main_before, pc_before = main.copy(), pc.copy()
    for team in _TEAMS:
        got = unit_sprites._tinted(main, pc, team)
        assert np.array_equal(main, main_before) and np.array_equal(pc, pc_before), "the tint wrote to its inputs"
        assert np.array_equal(got, _reference_tint(main_before, pc_before, team))
        assert got is not main and not np.shares_memory(got, main)


def test_tint_with_no_playercolor_is_main_itself():
    main, _pc = _random_layers(np.random.default_rng(4), 6, 9)
    for team in _TEAMS:
        assert unit_sprites._tinted(main, None, team) is main


@pytest.mark.parametrize("category", ["invisible", "revealer", "blocker", "other"])
def test_marker_tint_matches_on_its_own_coverage(category):
    """marker_for's coverage is LANCZOS-resampled, so it has partial strengths
    and alpha-without-strength fringes that random layers only approximate."""
    from descape import editor_markers

    unit_sprites.marker_for.cache_clear()
    for half_w in (8, 32):
        main, coverage, _hx, _hy = editor_markers.marker_layers(category, half_w)
        assert main.dtype == coverage.dtype == np.uint8
        assert main.ndim == coverage.ndim == 3 and main.shape == coverage.shape and main.shape[2] == 4
        for team_index, team in enumerate(unit_sprites.TEAM_COLORS):
            got = unit_sprites.marker_for(category, team_index, half_w).rgba
            covered = (coverage[..., 3] > 0) & (coverage[..., 0] > 0)
            m = np.where(covered, coverage[..., 0], 0).astype(np.float32)[..., None] / np.float32(255)
            rgb = main[..., :3].astype(np.float32)
            want = np.clip(rgb * (1 - m) + rgb * (np.array(team, np.float32) / 255) * m, 0, 255).astype(np.uint8)
            assert np.array_equal(got[..., :3], main[..., :3] if team_index == 0 else want), "markers keep the multiply"


def _shape_spies(monkeypatch):
    """Spies on _tinted/_resize_rgba that record each array argument's
    (shape, dtype) and forward to the real functions."""
    seen = {"tint": [], "resize": []}
    real_tint, real_resize = unit_sprites._tinted, unit_sprites._resize_rgba

    def tint(m, p, *team):
        seen["tint"].extend((a.shape, a.dtype) for a in (m, p) if a is not None)
        return real_tint(m, p, *team)

    def resize(a, width, height):
        seen["resize"].append((a.shape, a.dtype))
        return real_resize(a, width, height)

    monkeypatch.setattr(unit_sprites, "_tinted", tint)
    monkeypatch.setattr(unit_sprites, "_resize_rgba", resize)
    return seen


def _all_rgba_uint8(records) -> bool:
    return bool(records) and all(len(s) == 3 and s[2] == 4 and d == np.uint8 for s, d in records)


def test_the_sprite_draw_passes_rgba_uint8(install, monkeypatch):
    install.write(build_sld(4))
    install.register(angle_count=1, frame_count=1)
    seen = _shape_spies(monkeypatch)
    unit_sprites.clear_caches()
    assert unit_sprites.sprite_for(CONST, 0.0, 3, 32) is not None
    assert _all_rgba_uint8(seen["tint"]) and _all_rgba_uint8(seen["resize"])


@pytest.mark.parametrize(("fw", "fh"), [(32, 32), (256, 256)])
def test_a_single_piece_icon_passes_rgba_uint8(install, monkeypatch, fw, fh):
    """Both of _build_icon's single-piece branches (tint the icon, tint the ink)."""
    install.write(build_sld(1))
    install.register(angle_count=1, frame_count=1)
    rng = np.random.default_rng(11)
    main, pc = _random_layers(rng, 90, 70)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 35, 80))
    seen = _shape_spies(monkeypatch)
    unit_sprites.clear_caches()
    assert unit_sprites.icon_for(CONST, 0.0, 3, fw, fh) is not None
    assert _all_rgba_uint8(seen["tint"]) and _all_rgba_uint8(seen["resize"])


def test_a_composite_icon_passes_rgba_uint8(install, monkeypatch):
    _register_tall_composite(install)
    rng = np.random.default_rng(5)
    main, pc = _random_layers(rng, 12, 10)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 5, 6))
    seen = _shape_spies(monkeypatch)
    unit_sprites.clear_caches()
    assert unit_sprites.icon_for(CONST, 0.0, 2, 32, 32) is not None
    assert _all_rgba_uint8(seen["tint"]) and _all_rgba_uint8(seen["resize"])


# --- anchoring and scale ----------------------------------------------


def test_scale_follows_the_projection():
    assert unit_sprites.sprite_scale(unit_sprites.NATIVE_TILE_W // 2) == 1.0
    assert unit_sprites.sprite_scale(32) == 64 / unit_sprites.NATIVE_TILE_W


@pytest.mark.parametrize(
    ("x0", "y0", "span_x", "span_y", "expected"),
    [
        (5, 7, 1, 1, (5.5, 7.5)),  # a 1x1 anchors at its own tile's centre
        (4, 4, 2, 2, (5.0, 5.0)),  # an even span anchors on a tile CORNER
        (4, 4, 3, 3, (5.5, 5.5)),
        (2, 6, 4, 1, (4.0, 6.5)),  # a gate strip: per-axis, not square
    ],
)
def test_anchor_is_the_footprint_centre(x0, y0, span_x, span_y, expected):
    assert unit_sprites.anchor_tile_coords(x0, y0, span_x, span_y) == expected


def test_anchor_tile_is_the_footprints_depth_latest(unit_span=None):
    """Maximal d = y - x, tie-broken on ascending x -- the same key
    composite_rect_iso's own np.lexsort((xs, ys - xs)) uses. An ad-hoc
    max(x + y) would diverge, and the ID-plane pick oracle cannot catch that:
    picking still goes through the diamond path, untouched by sprites."""
    for x0, y0, sx, sy in [(3, 3, 1, 1), (3, 3, 2, 2), (10, 2, 4, 4), (0, 0, 4, 1)]:
        tiles = [(tx, ty) for ty in range(y0, y0 + sy) for tx in range(x0, x0 + sx)]
        got = unit_sprites.sprite_anchor_tile(tiles)
        expected = max(tiles, key=lambda t: (t[1] - t[0], t[0]))
        assert got == expected


def test_anchor_tile_takes_the_occupied_set_not_the_bbox():
    """A diagonal gate's sprite anchor must resolve from its real sparse
    footprint, not its 4x4 bbox -- Part 2's reported wrong-depth-position
    defect. The two real shapes (tools/gen_unit_render_data.py's
    building_tiles docs; local offsets, own tile always at (2, 2)):

       e gates                    n gates
          #...                       ...#
          .##.                       .##.
          .##.                       .##.
          ...#                       #...

    For the "e" shape, the bbox's own depth-latest tile (local (0, 3), the
    bbox corner opposite the own-tile pillar) is not in the occupied set at
    all -- the sparse-aware anchor must land on a real pillar instead."""
    x0, y0 = 10, 2
    bbox_local = [(ox, oy) for ox in range(4) for oy in range(4)]
    bbox_tiles = [(x0 + ox, y0 + oy) for ox, oy in bbox_local]
    e_local = [(0, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 3)]
    n_local = [(0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (3, 0)]

    bbox_winner = unit_sprites.sprite_anchor_tile(bbox_tiles)
    assert bbox_winner == (x0 + 0, y0 + 3)
    assert (bbox_winner[0] - x0, bbox_winner[1] - y0) not in e_local

    e_tiles = [(x0 + ox, y0 + oy) for ox, oy in e_local]
    assert unit_sprites.sprite_anchor_tile(e_tiles) == (x0 + 1, y0 + 2)

    n_tiles = [(x0 + ox, y0 + oy) for ox, oy in n_local]
    assert unit_sprites.sprite_anchor_tile(n_tiles) == (x0 + 0, y0 + 3)


def test_the_hotspot_scales_with_the_sprite(install):
    # A 96px canvas, not this module's default 8px one: the hotspot is a
    # rounded fraction of the size, so on a tiny canvas a single rounding step
    # is an eighth of the sprite and swamps what is being checked.
    install.write(build_sld(4, canvas=96))
    install.register()
    at32 = unit_sprites.sprite_for(CONST, 0.0, 1, 32)
    at64 = unit_sprites.sprite_for(CONST, 0.0, 1, 64)
    assert at64.rgba.shape[0] == pytest.approx(2 * at32.rgba.shape[0], abs=1)
    assert at64.hotspot_x == pytest.approx(2 * at32.hotspot_x, abs=1)
    # The hotspot stays in the same relative spot, which is the property that
    # actually keeps a sprite anchored as the mip ladder changes tile_px.
    assert at64.hotspot_x / at64.rgba.shape[1] == pytest.approx(
        at32.hotspot_x / at32.rgba.shape[1], abs=0.02
    )


# --- tree_scale (View > Layers > Small Trees) --------------------------
# Exercised through sprite_pieces_for(), the only entry point the map render
# reaches: sprite_for() and icon_for() deliberately take no factor.


def _piece_draw(*args, **kwargs):
    pieces = unit_sprites.sprite_pieces_for(*args, **kwargs)
    assert len(pieces) == 1, "fixture resolved to no sprite -- the test would be vacuous"
    return pieces[0].draw


def test_tree_scale_shrinks_the_art_about_its_own_hotspot(install):
    """**The trunk-stays-put assertion**, stated exactly rather than as a
    ratio: art and hotspot take the SAME factor, so this is a scale about the
    sprite's own ground-contact point. Real tree consts put the hotspot at
    the trunk base (hotspot_y / height measures 0.97 on 349/350/399), so the
    canopy shrinks toward the trunk instead of the whole sprite sliding.

    A 96px canvas rather than this module's default 8px one, and a half_w
    where sprite_scale() is exactly 1.0, so the expected sizes are the
    factor itself and not a rounding artefact stacked on the projection's."""
    canvas = 96
    install.write(build_sld(4, canvas=canvas))
    install.register()
    half_w = unit_sprites.NATIVE_TILE_W // 2
    assert unit_sprites.sprite_scale(half_w) == 1.0

    full = _piece_draw(CONST, 0.0, 1, half_w)
    small = _piece_draw(CONST, 0.0, 1, half_w, 0.6)

    assert full.rgba.shape[:2] == (canvas, canvas)
    assert (full.hotspot_x, full.hotspot_y) == (canvas // 2, canvas // 2)
    assert small.rgba.shape[:2] == (round(canvas * 0.6), round(canvas * 0.6))
    assert small.hotspot_x == round(canvas // 2 * 0.6)
    assert small.hotspot_y == round(canvas // 2 * 0.6)


def test_tree_scale_of_one_is_byte_identical_to_omitting_it(install):
    """The gate: a default render must not move a single pixel, which is
    what makes this layer strictly additive."""
    install.write(build_sld(4, canvas=96))
    install.register()
    omitted = _piece_draw(CONST, 0.0, 1, 32)
    passed = _piece_draw(CONST, 0.0, 1, 32, 1.0)
    assert np.array_equal(omitted.rgba, passed.rgba)
    assert (omitted.hotspot_x, omitted.hotspot_y) == (passed.hotspot_x, passed.hotspot_y)


def test_two_tree_scales_do_not_collide_in_the_scaled_cache(install):
    """_scaled_cache is a PROCESS-global LRU shared across windows and
    tests, so a key without tree_scale would serve full-size art into a
    shrunk render and vice versa -- as a cache HIT, which nothing
    downstream could notice."""
    install.write(build_sld(4, canvas=96))
    install.register()
    small = _piece_draw(CONST, 0.0, 1, 32, 0.6)
    full = _piece_draw(CONST, 0.0, 1, 32)
    small_again = _piece_draw(CONST, 0.0, 1, 32, 0.6)

    assert small.rgba.shape != full.rgba.shape
    assert small_again.rgba.shape == small.rgba.shape
    assert np.array_equal(small_again.rgba, small.rgba)


def test_a_composites_piece_offsets_shrink_with_its_art(install):
    """No tree is a composite today; the invariant holds anyway rather than
    depending on that staying true. Offsets left on the full-size scale
    would make a shrinking composite fly apart."""
    install.write(build_sld(1, canvas=32))
    install.write(build_sld(1, canvas=32, colour_base=7), name="t_annex_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": FILE_NAME, "angle_count": 1, "frame_count": 1,
         "dx": 0, "dy": 0, "parent": True},
        {"unit_id": CONST + 1, "file_name": "t_annex_x1", "angle_count": 1,
         "frame_count": 1, "dx": 40, "dy": -20},
    ])
    half_w = unit_sprites.NATIVE_TILE_W // 2

    full = unit_sprites.sprite_pieces_for(CONST, 0.0, 1, half_w)
    small = unit_sprites.sprite_pieces_for(CONST, 0.0, 1, half_w, 0.6)
    assert len(full) == len(small) == 2
    assert (full[1].dx, full[1].dy) == (40, -20)
    assert (small[1].dx, small[1].dy) == (round(40 * 0.6), round(-20 * 0.6))


# --- wall_alpha (View > Layers > Translucent Walls, GH #35) ------------


def test_wall_alpha_multiplies_alpha_exactly_and_leaves_rgb_alone(install):
    install.write(build_sld(1, canvas=32))
    install.register(angle_count=1, frame_count=1)
    half_w = unit_sprites.NATIVE_TILE_W // 2
    opaque = _piece_draw(CONST, 0.0, 1, half_w)
    faded = _piece_draw(CONST, 0.0, 1, half_w, alpha=0.3)

    assert faded.rgba.shape == opaque.rgba.shape
    assert (faded.hotspot_x, faded.hotspot_y) == (opaque.hotspot_x, opaque.hotspot_y)
    assert np.array_equal(faded.rgba[..., :3], opaque.rgba[..., :3])
    expected = np.vectorize(lambda a: round(a * 0.3))(opaque.rgba[..., 3])
    assert np.array_equal(faded.rgba[..., 3], expected)


def test_wall_alpha_of_one_is_byte_identical_to_omitting_it(install):
    install.write(build_sld(1, canvas=32))
    install.write(build_sld(1, canvas=32, colour_base=7), name="t_annex_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": FILE_NAME, "angle_count": 1, "frame_count": 1, "dx": 0, "dy": 0},
        {"unit_id": CONST, "file_name": "t_annex_x1", "angle_count": 1, "frame_count": 1, "dx": 0, "dy": -40},
    ])
    omitted = unit_sprites.sprite_pieces_for(CONST, 0.0, 1, 32)
    passed = unit_sprites.sprite_pieces_for(CONST, 0.0, 1, 32, alpha=1.0)
    assert len(omitted) == len(passed) == 2
    for a, b in zip(omitted, passed, strict=True):
        assert (a.dx, a.dy, a.draw.hotspot_x, a.draw.hotspot_y) == (b.dx, b.dy, b.draw.hotspot_x, b.draw.hotspot_y)
        assert np.array_equal(a.draw.rgba, b.draw.rgba)


def test_wall_alphas_do_not_collide_in_the_scaled_cache(install):
    install.write(build_sld(1, canvas=32))
    install.register(angle_count=1, frame_count=1)
    plain = _piece_draw(CONST, 0.0, 1, 32)
    half = _piece_draw(CONST, 0.0, 1, 32, alpha=0.5)
    third = _piece_draw(CONST, 0.0, 1, 32, alpha=0.3)

    assert int(plain.rgba[..., 3].max()) == 255
    assert int(half.rgba[..., 3].max()) == 128
    assert int(third.rgba[..., 3].max()) == 76
    assert np.array_equal(_piece_draw(CONST, 0.0, 1, 32, alpha=0.5).rgba, half.rgba)


def test_a_composite_wall_flattens_to_one_piece_in_place(install):
    """Flattened, so a tower's flag and its body fade as one image instead of
    stacking where they overlap, and the flag stays where it was drawn."""
    install.write(build_sld(1, canvas=32))
    install.write(build_sld(1, canvas=32, colour_base=7), name="t_annex_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": FILE_NAME, "angle_count": 1, "frame_count": 1, "dx": 0, "dy": 0},
        {"unit_id": CONST, "file_name": "t_annex_x1", "angle_count": 1, "frame_count": 1, "dx": 0, "dy": -40},
    ])
    half_w = unit_sprites.NATIVE_TILE_W // 2
    body, flag = unit_sprites.sprite_pieces_for(CONST, 0.0, 1, half_w)
    flag_rgb = tuple(int(c) for c in flag.draw.rgba[0, 0, :3])
    base = body.draw.rgba.shape[0] - 1 - body.draw.hotspot_y
    top = flag.dy - flag.draw.hotspot_y

    faded = unit_sprites.sprite_pieces_for(CONST, 0.0, 1, half_w, alpha=0.5)
    assert len(faded) == 1
    assert (faded[0].dx, faded[0].dy) == (0, 0)
    draw = faded[0].draw
    assert draw.rgba.shape[0] - 1 - draw.hotspot_y == base
    assert -draw.hotspot_y == top
    ink = draw.rgba[..., 3] > 0
    assert set(np.unique(draw.rgba[..., 3][ink])) == {128}, "the overlap stacked"
    assert flag_rgb in {tuple(int(c) for c in px) for px in draw.rgba[ink][:, :3]}


@pytest.mark.parametrize("half_w", [16, 32, 48])
def test_a_scaled_composite_wall_fades_without_moving_a_pixel(install, half_w):
    """At a downscale each piece's offset and hotspot round on their own; the
    faded draw must keep exactly the layer-off pixels, not re-round a union."""
    install.write(build_sld(1, canvas=32))
    install.write(build_sld(1, canvas=32, colour_base=7), name="t_annex_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": FILE_NAME, "angle_count": 1, "frame_count": 1, "dx": 0, "dy": 0},
        {"unit_id": CONST, "file_name": "t_annex_x1", "angle_count": 1, "frame_count": 1, "dx": 5, "dy": -41},
    ])
    plain = unit_sprites._assembled_with_origin(unit_sprites.sprite_pieces_for(CONST, 0.0, 1, half_w))
    faded = unit_sprites.sprite_pieces_for(CONST, 0.0, 1, half_w, alpha=0.5)
    assert plain is not None and len(faded) == 1
    rgba, ox, oy = plain
    draw = faded[0].draw
    assert (draw.hotspot_x, draw.hotspot_y) == (-ox, -oy)
    assert np.array_equal(draw.rgba[..., :3], rgba[..., :3])
    assert np.array_equal(draw.rgba[..., 3], np.rint(rgba[..., 3] * 0.5).astype(np.uint8))


def test_a_wall_draw_with_no_parent_art_falls_back_to_the_mark(install):
    install.register(angle_count=1, frame_count=1)  # registered, but no .sld written
    assert unit_sprites.sprite_pieces_for(CONST, 0.0, 1, 32, alpha=0.5) == []


# --- caching ----------------------------------------------------------


def test_the_scaled_cache_evicts_rather_than_growing(install, monkeypatch):
    """sld_decoder holds no cache and a delta chain can be 313 links deep, so
    an unbounded cache here is a real memory risk on a unit-dense map. Item 24
    moved this to a byte budget (see _ByteLRU); this only pins that it IS
    bounded, the same way test_the_icon_cache_evicts_by_bytes_not_by_entry_count
    pins it for the icon cache."""
    install.write(build_sld(4))
    install.register(angle_count=4, frame_count=1)
    unit_sprites.sprite_for(CONST, 0.0, 1, 32)
    entry_bytes = next(iter(unit_sprites._scaled_cache.values())).rgba.nbytes
    monkeypatch.setattr(unit_sprites, "_scaled_cache", unit_sprites._ByteLRU(2 * entry_bytes))
    for a in range(4):
        unit_sprites.sprite_for(CONST, 2 * math.pi * a / 4, 1, 32)
    assert len(unit_sprites._scaled_cache) == 2


def test_the_native_cache_evicts_by_both_arrays_bytes(install, monkeypatch):
    """_native_cache is a byte budget too (NATIVE_CACHE_BYTES): a cropped
    entry ranges from 84B to 3MB on the corpus. An entry is charged for its
    main AND playercolor arrays, so a budget of exactly one entry holds one."""
    install.write(build_sld(4))
    install.register(angle_count=4, frame_count=1)
    main, pc, _hx, _hy = unit_sprites._native_frame(FILE_NAME, 0)
    entry_bytes = main.nbytes + (0 if pc is None else pc.nbytes)
    assert unit_sprites._native_cache._bytes == entry_bytes
    monkeypatch.setattr(unit_sprites, "_native_cache", unit_sprites._ByteLRU(2 * entry_bytes))
    for i in range(4):
        assert unit_sprites._native_frame(FILE_NAME, i) is not None
    assert len(unit_sprites._native_cache) == 2
    assert unit_sprites._native_cache._bytes == 2 * entry_bytes


def test_an_unresolvable_key_is_cached_so_it_is_not_re_walked(install, monkeypatch):
    """Caching the MISS is not an optimization, it is what makes the cache
    work at all: discovering that a unit resolves nowhere costs a full SLDFile
    walk. Measured on the 32k-unit corpus outlier before this existed, a WARM
    rebuild spent 1.59s of 1.74s re-walking files for the ~1% of units that
    resolve to nothing."""
    install.write(build_sld(2))
    install.register(angle_count=4, frame_count=3)  # claims 12 frames, 2 exist
    calls = []
    real = unit_sprites.load_sld
    monkeypatch.setattr(unit_sprites, "load_sld", lambda p, **k: (calls.append(p), real(p, **k))[1])

    for _ in range(5):
        assert unit_sprites.sprite_for(CONST, math.pi, 1, 32) is None
    assert len(calls) == 1, f"re-walked the file {len(calls)} times"


def test_a_missing_file_is_also_cached_as_a_miss(install, monkeypatch):
    install.register(file_name="t_absent_x1")
    calls = []
    real = unit_sprites.load_sld
    monkeypatch.setattr(unit_sprites, "load_sld", lambda p, **k: (calls.append(p), real(p, **k))[1])
    for _ in range(5):
        assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is None
    assert len(calls) == 1


def _count_walks(monkeypatch) -> list:
    calls = []
    real = unit_sprites.load_sld
    monkeypatch.setattr(unit_sprites, "load_sld", lambda p, **k: (calls.append(p), real(p, **k))[1])
    return calls


def test_a_file_is_walked_once_across_scales_even_when_the_native_cache_thrashes(install, monkeypatch):
    """The cold-first-paint cost (2026-09-27): a big file needed ~1100 native
    frames per zoom level against the then 256-entry _native_cache, so each
    new level missed them all again, and each miss used to re-walk its whole
    .sld. A one-entry native cache models that thrash; the file must still be
    walked once, by the index, while every miss still decodes."""
    install.write(build_sld(4))
    install.register(angle_count=4, frame_count=1)
    monkeypatch.setattr(unit_sprites, "_native_cache", unit_sprites._LRU(1))
    walks = _count_walks(monkeypatch)
    decodes = []
    real_decode = sld_decoder.SLDFile.decode_frame
    monkeypatch.setattr(
        sld_decoder.SLDFile, "decode_frame",
        lambda s, i, d=None, **kw: decodes.append(i) or real_decode(s, i, d, **kw),
    )

    for half_w in (32, 16):
        for a in range(4):
            assert unit_sprites.sprite_for(CONST, 2 * math.pi * a / 4, 1, half_w) is not None
    assert len(decodes) == 8, "the native cache did not miss on every resolve, so this proves nothing"
    assert len(walks) == 1, f"walked the file {len(walks)} times"


def test_sld_frame_count_and_native_frame_share_one_walk(install, monkeypatch):
    install.write(build_sld(4))
    install.register()
    walks = _count_walks(monkeypatch)

    assert unit_sprites.sld_frame_count(FILE_NAME) == 4
    assert unit_sprites._native_frame(FILE_NAME, 0) is not None
    assert len(walks) == 1


def test_a_scaled_cache_hit_walks_and_reorders_the_index_only_where_the_dispatch_needs_a_count(install, monkeypatch):
    """_frame_for() runs before _draw_for_entry()'s _scaled_cache lookup, so the
    frame count it may ask for is the one place a hit can touch the index. An
    angle const never asks; a variant const does, through sld_frame_count()'s
    own 512-entry LRU, which the cache_clear() here models running cold. The
    index's key order (its LRU eviction order) and the walk count follow from
    that, which neither the default tier's pixels nor sprite_hash.py see."""
    angle_file, variant_file = "t_angle_x1", "t_variant_x1"
    install.write(build_sld(4), angle_file)
    install.write(build_sld(5), variant_file)
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: {
        CONST: {"graphic_id": 1, "file_name": angle_file, "angle_count": 4, "mirroring_mode": 6, "frame_count": 1},
        CONST + 1: {"graphic_id": 2, "file_name": variant_file, "angle_count": 5, "mirroring_mode": 6,
                    "frame_count": 1, "rotation_is_variant": True},
    })
    walks = _count_walks(monkeypatch)
    lookups = []
    real_index = unit_sprites._sld_index
    monkeypatch.setattr(unit_sprites, "_sld_index", lambda name: (lookups.append(name), real_index(name))[1])

    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is not None
    assert unit_sprites.sprite_for(CONST + 1, 2.0, 1, 32) is not None
    assert list(unit_sprites._sld_index_cache) == [angle_file, variant_file]
    assert len(walks) == 2

    unit_sprites.sld_frame_count.cache_clear()
    lookups.clear()
    assert unit_sprites.sprite_for(CONST + 1, 2.0, 1, 32) is not None
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is not None
    assert lookups == [variant_file], "a _scaled_cache hit of an angle const reached the index"
    assert list(unit_sprites._sld_index_cache) == [angle_file, variant_file]
    assert len(walks) == 2


def test_an_unreadable_file_is_negative_cached_in_the_index(install, monkeypatch):
    """Same _MISS reasoning as the native cache, one level down: a native miss
    on another frame of a file already known to be unreadable must not try it
    again."""
    install.write(b"not an sld at all")
    install.register(angle_count=4, frame_count=1)
    monkeypatch.setattr(unit_sprites, "_native_cache", unit_sprites._LRU(1))
    walks = _count_walks(monkeypatch)

    for a in range(4):
        assert unit_sprites.sprite_for(CONST, 2 * math.pi * a / 4, 1, 32) is None
    assert unit_sprites.sld_frame_count(FILE_NAME) is None
    assert len(walks) == 1
    assert unit_sprites._sld_index_cache[FILE_NAME] is unit_sprites._MISS


@pytest.mark.parametrize("change", ["rewritten", "moved_away"])
def test_a_file_that_changes_after_its_walk_falls_back_to_the_mark(install, change):
    """The index holds no bytes, so a decode whose bytes were evicted from
    _sld_bytes_cache re-reads the file. One that changed length (SLDError) or
    vanished (OSError) since its walk falls back to the coloured mark rather
    than decoding from stale offsets or raising."""
    install.write(build_sld(4))
    install.register(angle_count=1, frame_count=1)
    assert unit_sprites._native_frame(FILE_NAME, 0) is not None

    path = install.graphics / f"{FILE_NAME}.sld"
    if change == "rewritten":
        install.write(build_sld(5))
    else:
        path.rename(path.with_suffix(".gone"))
    unit_sprites._sld_bytes_cache.clear()
    assert unit_sprites._native_frame(FILE_NAME, 1) is None


@pytest.mark.parametrize("change", ["rewritten", "moved_away"])
def test_a_file_that_changes_while_its_bytes_are_cached_draws_the_walked_frame(install, change):
    """The cached bytes are the ones the index walked, so they stay consistent
    with it: the walked file keeps drawing until clear_caches(), which an
    install change reaches, the same as _native_cache's decoded frames."""
    install.write(build_sld(4))
    install.register(angle_count=1, frame_count=1)
    assert unit_sprites._native_frame(FILE_NAME, 0) is not None
    walked = sld_decoder.SLDFile(build_sld(4)).decode_frame(1)
    want = unit_sprites._cropped_to_ink(walked.main, walked.playercolor, walked.hotspot_x, walked.hotspot_y)

    path = install.graphics / f"{FILE_NAME}.sld"
    if change == "rewritten":
        install.write(build_sld(5))
    else:
        path.rename(path.with_suffix(".gone"))
    got = unit_sprites._native_frame(FILE_NAME, 1)
    assert got is not None
    assert np.array_equal(got[0], want[0]) and got[2:] == want[2:]

    unit_sprites.clear_caches()
    if change == "rewritten":
        assert unit_sprites.sld_frame_count(FILE_NAME) == 5
    else:
        assert unit_sprites._native_frame(FILE_NAME, 1) is None


# BC1's three-colour mode (c0 <= c1) with every index 3: a fully transparent block.
BC1_CLEAR = struct.pack("<HH", 0, 0) + b"\xff" * 4


def _every_kind_sld(main_box=(8, 4, 20, 20)) -> bytes:
    """One 32x32 frame carrying MAIN, SHADOW, DAMAGE and PLAYERCOLOR. MAIN's box
    sits off the origin with its top block row and left block column clear,
    so PLAYERCOLOR (full coverage over MAIN's box, its only box) inks pixels
    outside MAIN's ink; SHADOW covers the whole canvas on a box of its own."""
    canvas = 32
    x1, y1, x2, y2 = main_box
    cols, rows = (x2 - x1) // 4, (y2 - y1) // 4
    main = [BC1_CLEAR if r == 0 or c == 0 else bc1_solid(0x0800 * (r * cols + c + 1)) for r in range(rows)
            for c in range(cols)]
    layers = (
        (MAIN, main, main_box),
        (SHADOW, [bc4_solid(90)] * 64, (0, 0, canvas, canvas)),
        (DAMAGE, [bc1_solid(0x07E0)] * len(main), None),
        (PLAYERCOLOR, [bc4_solid()] * len(main), None),
    )
    out = bytearray(_HEADER.pack(MAGIC, 4, 1, 0, 16, 0))
    out += _FRAME_HEADER.pack(canvas, canvas, 16, 24, MAIN | SHADOW | DAMAGE | PLAYERCOLOR, 0, 0)
    for kind, blocks, box in layers:
        out += _layer(kind, blocks, box)
        out += bytes([0xAA]) * ((4 - len(out)) % 4)
    return bytes(out)


def test_native_frame_decodes_only_main_and_playercolor_inside_mains_box(install, monkeypatch):
    """_native_frame reads MAIN, PLAYERCOLOR and the hotspot, so SHADOW and
    DAMAGE are never decoded: the per-layer decode on either backend sees
    neither. It also decodes into MAIN's box, not the canvas, so the result is
    checked against the unfiltered, whole-canvas decode cropped to MAIN's ink:
    same pixels, PLAYERCOLOR trimmed to MAIN's ink, hotspot on the same pixel."""
    data = _every_kind_sld()
    install.write(data)
    install.register(angle_count=1, frame_count=1)
    walked = sld_decoder.SLDFile(data)
    assert {layer.kind.name for layer in walked.frames[0].layers} == {"MAIN", "SHADOW", "DAMAGE", "PLAYERCOLOR"}
    full = walked.decode_frame(0)
    assert full.shadow is not None and full.damage is not None
    want = unit_sprites._cropped_to_ink(full.main, full.playercolor, full.hotspot_x, full.hotspot_y)
    # Non-vacuity: PLAYERCOLOR inks outside MAIN's ink, SHADOW outside MAIN's box.
    assert full.playercolor[4:8, 8:20, 3].all() and not full.main[4:8, 8:20, 3].any()
    assert full.shadow[0:4, :, 3].all() and want[0].shape == (12, 8, 4) and want[2:] == (4, 16)

    seen = []
    for name in ("_decode_layer_native", "_decode_layer_image"):
        real = getattr(sld_decoder.SLDFile, name)

        def counted(self, *args, _real=real, **kwargs):
            seen.append(next(a for a in args if isinstance(a, sld_decoder.SLDLayer)).kind.name)
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(sld_decoder.SLDFile, name, counted)
    got = unit_sprites._native_frame(FILE_NAME, 0)

    assert sorted(set(seen)) == ["MAIN", "PLAYERCOLOR"], seen
    assert got is not None
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]) and got[2:] == want[2:]


@pytest.mark.parametrize("main_box", [(24, 20, 36, 36), (32, 4, 40, 12), (4, 32, 12, 40)])
def test_native_frame_matches_the_whole_canvas_crop_when_mains_box_leaves_the_canvas(install, main_box):
    """A box past the right/bottom edge is clipped to the canvas before the
    window is cut. One starting at or past the edge windows to zero size and
    is a MISS, as its all-transparent whole canvas always was."""
    data = _every_kind_sld(main_box)
    install.write(data)
    install.register(angle_count=1, frame_count=1)
    full = sld_decoder.SLDFile(data).decode_frame(0)
    want = unit_sprites._cropped_to_ink(full.main, full.playercolor, full.hotspot_x, full.hotspot_y)

    got = unit_sprites._native_frame(FILE_NAME, 0)

    if main_box[0] >= 32 or main_box[1] >= 32:
        assert want is None and got is None
        assert unit_sprites._native_cache[(FILE_NAME, 0)] is unit_sprites._MISS
    else:
        assert want is not None and want[0].shape == (8, 4, 4)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]) and got[2:] == want[2:]


def test_a_file_is_read_once_for_its_walk_and_every_decode(install, monkeypatch):
    """Cold first paint re-read each .sld once per decoded frame (1457 whole-
    file reads over 341 files on old-allies, 2026-09-28). The walk's bytes now
    serve every decode while they stay in _sld_bytes_cache."""
    install.write(build_sld(4))
    install.register(angle_count=4, frame_count=1)
    reads = []
    real_read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: (reads.append(p.name), real_read(p))[1])

    for i in range(4):
        assert unit_sprites._native_frame(FILE_NAME, i) is not None
    assert reads == [f"{FILE_NAME}.sld"]
    assert unit_sprites._sld_bytes_cache._bytes == len(build_sld(4))


def test_an_evicted_files_bytes_are_read_again_and_recached(install, monkeypatch):
    install.write(build_sld(4))
    install.write(build_sld(4, colour_base=7), name="t_other_x1")
    install.register(angle_count=4, frame_count=1)
    size = len(build_sld(4))
    monkeypatch.setattr(unit_sprites, "_sld_bytes_cache", unit_sprites._ByteLRU(size))
    reads = []
    real_read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: (reads.append(p.name), real_read(p))[1])

    assert unit_sprites._native_frame(FILE_NAME, 0) is not None
    assert unit_sprites._native_frame("t_other_x1", 0) is not None
    assert list(unit_sprites._sld_bytes_cache) == ["t_other_x1"]
    assert unit_sprites._native_frame(FILE_NAME, 1) is not None
    assert unit_sprites._native_frame(FILE_NAME, 2) is not None
    assert reads == [f"{FILE_NAME}.sld", "t_other_x1.sld", f"{FILE_NAME}.sld"]


def test_clear_caches_drops_the_sld_bytes(install):
    install.write(build_sld(4))
    install.register()
    assert unit_sprites._native_frame(FILE_NAME, 0) is not None
    assert FILE_NAME in unit_sprites._sld_bytes_cache
    unit_sprites.clear_caches()
    assert len(unit_sprites._sld_bytes_cache) == 0
    assert unit_sprites._sld_bytes_cache._bytes == 0


def test_the_sprite_is_cropped_to_its_ink_and_the_hotspot_follows(install):
    """A frame's canvas is a median 6% ink; keeping the margin costs cache
    bytes and an alpha blend per transparent pixel. The hotspot has to be
    rebased with the crop or every sprite lands a margin's width off its
    tile."""
    canvas = 32
    # A file whose MAIN box is a 8x8 corner of a 32x32 canvas, so there is a
    # real margin to trim.
    n = (8 // 4) ** 2
    body = struct.pack("<4H2B", 4, 4, 12, 12, 0, 1)
    body += struct.pack("<H", 1) + bytes((0, n)) + b"".join([bc1_solid()] * n)
    layer = struct.pack("<I", 4 + len(body)) + body
    data = bytearray(_HEADER.pack(MAGIC, 4, 1, 0, 16, 0))
    data += _FRAME_HEADER.pack(canvas, canvas, 16, 16, MAIN, 0, 0)
    data += layer
    install.write(bytes(data))
    install.register(angle_count=1, frame_count=1)

    got = unit_sprites.sprite_for(CONST, 0.0, 0, unit_sprites.NATIVE_TILE_W // 2)
    assert got is not None
    # scale is 1.0 at half_w = NATIVE_TILE_W/2, so native pixels map 1:1.
    assert got.rgba.shape[:2] == (8, 8), "kept the transparent margin"
    assert (got.hotspot_x, got.hotspot_y) == (16 - 4, 16 - 4)
    assert (got.rgba[..., 3] > 0).all()


def test_repointing_the_install_drops_the_sprite_caches(install):
    """asset_source.set_install_path_override() must reach these caches. A
    cached MISS surviving a first-time install setup would leave every unit a
    coloured dot until the app restarted."""
    install.write(build_sld(4))
    install.register()
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is not None
    assert len(unit_sprites._native_cache) == 1
    asset_source.set_install_path_override(None)
    assert len(unit_sprites._native_cache) == 0
    assert len(unit_sprites._scaled_cache) == 0


def test_clear_caches_drops_a_stale_install(install):
    """A cached array would otherwise outlive the file it came from when the
    configured install path changes."""
    install.write(build_sld(4))
    install.register()
    assert unit_sprites.sprite_for(CONST, 0.0, 1, 32) is not None
    assert len(unit_sprites._native_cache) == 1
    unit_sprites.clear_caches()
    assert len(unit_sprites._native_cache) == 0


def test_clear_caches_drops_the_sld_index(install):
    """The index remembers a file's frame table, so without this an install
    change (or a game update) keeps answering from the old file."""
    install.write(build_sld(4))
    install.register()
    assert unit_sprites.sld_frame_count(FILE_NAME) == 4
    assert FILE_NAME in unit_sprites._sld_index_cache

    install.write(build_sld(6))
    unit_sprites.clear_caches()
    assert len(unit_sprites._sld_index_cache) == 0
    assert unit_sprites.sld_frame_count(FILE_NAME) == 6


# --- sprite_pieces_for (composite buildings) ---------------------------


def test_a_non_composite_unit_resolves_to_one_piece_at_zero_offset(install):
    """A unit_const with no "pieces" key must behave like sprite_for() itself,
    wrapped in a single-element list -- so a caller does not need two code
    paths for a composite vs. a plain unit."""
    install.write(build_sld(1))
    install.register(angle_count=1, frame_count=1)

    pieces = unit_sprites.sprite_pieces_for(CONST, 0.0, 0, 32)
    direct = unit_sprites.sprite_for(CONST, 0.0, 0, 32)
    assert len(pieces) == 1
    assert pieces[0].dx == 0 and pieces[0].dy == 0
    assert np.array_equal(pieces[0].draw.rgba, direct.rgba)


def test_every_piece_resolves_at_its_own_native_pixel_offset(install):
    """Two distinct piece graphics, each at a different unit_graphic_map.json
    dx/dy -- resolved and scaled independently, in list order."""
    install.write(build_sld(1), name="t_piece_a_x1")
    install.write(build_sld(1), name="t_piece_b_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": "t_piece_a_x1", "angle_count": 1,
         "frame_count": 1, "dx": 0, "dy": 0},
        {"unit_id": 999, "file_name": "t_piece_b_x1", "angle_count": 1,
         "frame_count": 1, "dx": 10, "dy": -20},
    ])

    half_w = unit_sprites.NATIVE_TILE_W // 2  # scale == 1.0, offsets pass through raw
    pieces = unit_sprites.sprite_pieces_for(CONST, 0.0, 0, half_w)
    assert [(p.dx, p.dy) for p in pieces] == [(0, 0), (10, -20)]


def test_a_composite_scales_its_offsets_with_the_projection(install):
    install.write(build_sld(1), name="t_piece_a_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": "t_piece_a_x1", "angle_count": 1,
         "frame_count": 1, "dx": 48, "dy": -24},
    ])
    half_w = unit_sprites.NATIVE_TILE_W  # scale == 2.0
    pieces = unit_sprites.sprite_pieces_for(CONST, 0.0, 0, half_w)
    assert (pieces[0].dx, pieces[0].dy) == (96, -48)


def test_a_failing_parent_piece_drops_the_whole_composite(install):
    """The parent piece is the one marked `"parent": true`, not list
    position -- depth order can put it anywhere in the list (a town centre's
    own back piece sorts to index 1, not 0), so this must not regress to an
    index check. Both pieces share unit_id so identity can't stand in either."""
    install.write(build_sld(1), name="t_piece_b_x1")  # only the non-parent file exists
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": "t_piece_b_x1", "angle_count": 1,
         "frame_count": 1, "dx": 5, "dy": 5},
        {"unit_id": CONST, "file_name": "t_missing_x1", "angle_count": 1,
         "frame_count": 1, "dx": 0, "dy": 0, "parent": True},
    ])
    assert unit_sprites.sprite_pieces_for(CONST, 0.0, 0, 32) == []
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32) is None


def test_a_failing_non_parent_piece_sharing_the_parents_unit_id_is_skipped(install):
    """The X-state gate / wall shape (e.g. const 487, 72): every piece carries
    unit_id == unit_const. Only the marked parent's failure is fatal, so the
    surviving pieces still draw, in both the tile-scale and Flat icon walks."""
    install.write(build_sld(1), name="t_piece_a_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": "t_missing_x1", "angle_count": 1,
         "frame_count": 1, "dx": 5, "dy": 5},
        {"unit_id": CONST, "file_name": "t_piece_a_x1", "angle_count": 1,
         "frame_count": 1, "dx": 0, "dy": 0, "parent": True},
    ])
    pieces = unit_sprites.sprite_pieces_for(CONST, 0.0, 0, 32)
    assert [(p.dx, p.dy) for p in pieces] == [(0, 0)]
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32) is not None


def test_a_failing_non_parent_piece_is_skipped_not_fatal(install):
    """Strictly better than today, never worse: a non-parent piece that fails
    to resolve drops out, but the rest of the composite still draws."""
    install.write(build_sld(1), name="t_piece_a_x1")
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": "t_piece_a_x1", "angle_count": 1,
         "frame_count": 1, "dx": 0, "dy": 0},
        {"unit_id": 999, "file_name": "t_missing_x1", "angle_count": 1,
         "frame_count": 1, "dx": 5, "dy": 5},
    ])
    pieces = unit_sprites.sprite_pieces_for(CONST, 0.0, 0, 32)
    assert len(pieces) == 1
    assert (pieces[0].dx, pieces[0].dy) == (0, 0)


def test_each_piece_dispatches_rotation_through_its_own_resolving_unit_id(install, monkeypatch):
    """The whole reason sprite_pieces_for() threads a per-piece unit_id
    through to _draw_for_entry rather than the parent's unit_const: a piece's
    frame dispatch (angle_index vs. variant_index) is a property of its own
    graphic. Gate this const into _ROTATION_VARIANT_CONSTS under the PIECE's
    own id, not the parent's, and compare against _draw_for_entry called
    directly with that same piece id -- the one call the contract says is
    correct. At rotation=4.0, angle_count=5, variant_index reads the literal
    index 4 while angle_index resolves to 3 (floor(4.0/(2*pi)*5 + 0.5) == 3):
    a real, different frame, not just "some rotation happened to change
    something" -- so a regression to dispatching on unit_const (CONST is NOT
    in _ROTATION_VARIANT_CONSTS here) would resolve frame 3 and this would
    catch it as a pixel mismatch against the piece-id-correct frame 4.
    """
    install.write(build_sld(5), name="t_variant_piece_x1")
    piece_const = 999
    entry = {"file_name": "t_variant_piece_x1", "angle_count": 5, "frame_count": 1}
    install.register_composite(CONST, [
        {"unit_id": piece_const, "file_name": "t_variant_piece_x1",
         "angle_count": 5, "frame_count": 1, "dx": 0, "dy": 0},
    ])
    monkeypatch.setitem(unit_sprites._ROTATION_VARIANT_BY_GAME, "aoe2", frozenset({piece_const}))
    assert unit_sprites.variant_index(4.0, 5) != unit_sprites.angle_index(4.0, 5)

    got = unit_sprites.sprite_pieces_for(CONST, 4.0, 0, 32)[0]
    expected = unit_sprites._draw_for_entry(piece_const, entry, 4.0, 0, 32)
    assert np.array_equal(got.draw.rgba, expected.rgba)


# --- icon_for (Flat's footprint-fitted icons, P3-g7) -------------------


def _register_tall_composite(install):
    """A composite whose assembly is deliberately NON-square: two 8x8 pieces
    stacked 8px apart, so the union ink is 8 wide by 16 tall. Every other
    fixture here is square, and a square ink cannot tell contain-fit apart
    from stretch-to-fill."""
    install.write(build_sld(1))
    install.register_composite(CONST, [
        {"unit_id": CONST, "file_name": FILE_NAME, "angle_count": 1,
         "frame_count": 1, "dx": 0, "dy": 0},
        {"unit_id": 777, "file_name": FILE_NAME, "angle_count": 1,
         "frame_count": 1, "dx": 0, "dy": 8},
    ])


def test_an_icon_contain_fits_rather_than_stretching(install):
    """8x16 ink into a 32x32 footprint is 16x32, not 32x32. Stretch-to-fill
    (the rejected alternative) would give the square, and a villager's real
    15x39 ink stretched into a square cell is a 4.3x distortion that reads as
    a blob rather than a unit."""
    _register_tall_composite(install)
    icon = unit_sprites.icon_for(CONST, 0.0, 0, 32, 32)
    assert icon.rgba.shape[:2] == (32, 16)


@pytest.mark.parametrize("fw,fh", [(16, 16), (17, 5), (5, 17), (1, 1), (128, 128), (64, 33)])
def test_an_icon_never_exceeds_its_footprint(install, fw, fh):
    """**The assertion P3-g7's whole no-widening argument rests on.** An icon
    that stays inside its own footprint rect is what lets Flat keep its
    existing per-tile edit rects and its exact canvas sizing, with none of the
    dirty-bbox widening, canvas headroom or MAX_SPRITE_REACH_* machinery
    Stepped and Sloped needed. One pixel of overhang and that is false.

    Includes tile_px=16 (the smallest shipped mip) and a 1x1 cell, where the
    max(1, ...) floor is what stops a zero-size array reaching _resize_rgba."""
    _register_tall_composite(install)
    icon = unit_sprites.icon_for(CONST, 0.0, 0, fw, fh)
    ih, iw = icon.rgba.shape[:2]
    assert 1 <= iw <= fw and 1 <= ih <= fh


def test_an_icon_is_placed_by_its_rect_not_a_hotspot(install):
    """A stale iso hotspot riding along on an icon is how it would silently
    get blitted off its own footprint -- the caller centres the rect."""
    install.write(build_sld(1))
    install.register(angle_count=1, frame_count=1)
    icon = unit_sprites.icon_for(CONST, 0.0, 0, 32, 32)
    assert (icon.hotspot_x, icon.hotspot_y) == (0, 0)


def test_a_composite_icon_is_the_whole_assembly_not_the_parent_piece(install):
    """Resolving only the entry's own graphic would give the parent's square
    8x8 ink (a 32x32 icon here) and drop the second piece entirely -- a town
    centre reduced to one of its four parts."""
    _register_tall_composite(install)
    composite = unit_sprites.icon_for(CONST, 0.0, 0, 32, 32)

    install.register(angle_count=1, frame_count=1)
    unit_sprites.clear_caches()
    parent_only = unit_sprites.icon_for(CONST, 0.0, 0, 32, 32)

    assert parent_only.rgba.shape[:2] == (32, 32)
    assert composite.rgba.shape[:2] != parent_only.rgba.shape[:2]


def _tint_spy(monkeypatch):
    seen = []
    real = unit_sprites._tinted

    def spy(m, p, *team):
        seen.append(m.shape)
        return real(m, p, *team)

    monkeypatch.setattr(unit_sprites, "_tinted", spy)
    return seen, real


@pytest.mark.parametrize(("fw", "fh", "tints_small"), [(32, 32, True), (256, 256, False)])
def test_a_single_piece_icon_tints_the_smaller_of_native_and_footprint(
    install, monkeypatch, fw, fh, tints_small
):
    """The icon equals resize(crop(_tinted(native))) whichever side is tinted,
    and _tinted sees the smaller array: the icon when the footprint shrinks the
    ink, the native ink when it enlarges it. The transparent margin is a test
    device (real frames arrive cropped): it makes a misaligned playercolor crop
    show up as a pixel mismatch."""
    install.write(build_sld(1))
    install.register(angle_count=1, frame_count=1)
    rng = np.random.default_rng(11)
    main, pc = _random_layers(rng, 90, 70)
    main[:4, :, 3] = 0
    main[-3:, :, 3] = 0
    main[:, :5, 3] = 0
    main[:, -2:, 3] = 0
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 35, 80))
    seen, real_tinted = _tint_spy(monkeypatch)
    unit_sprites.clear_caches()
    team_index = 3
    team = unit_sprites.TEAM_COLORS[team_index]
    icon = unit_sprites.icon_for(CONST, 0.0, team_index, fw, fh)

    ink = unit_sprites._cropped_to_ink(real_tinted(main, pc, team), None, 0, 0)[0]
    ih, iw = icon.rgba.shape[:2]
    assert (iw * ih < ink.shape[0] * ink.shape[1]) == tints_small
    # smooth_shrink() off: the nearest branch, shrinking and enlarging (the smooth one: test_area_upscale.py).
    assert np.array_equal(icon.rgba, unit_sprites._resize_rgba(ink, iw, ih))
    assert seen == [icon.rgba.shape if tints_small else ink.shape]


def test_a_composite_icon_still_tints_each_piece_at_native_before_the_blend(install, monkeypatch):
    """Composites keep the old order: each piece tints through its own mask at
    native size, then the float source-over. Random, semi-transparent 12-tall
    pieces 8px apart overlap, so the blend is not a plain paste here."""
    _register_tall_composite(install)
    rng = np.random.default_rng(5)
    main, pc = _random_layers(rng, 12, 10)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 5, 6))
    seen, real_tinted = _tint_spy(monkeypatch)
    unit_sprites.clear_caches()
    team_index = 2
    team = unit_sprites.TEAM_COLORS[team_index]
    icon = unit_sprites.icon_for(CONST, 0.0, team_index, 32, 32)

    tinted = unit_sprites.SpriteDraw(rgba=real_tinted(main, pc, team), hotspot_x=5, hotspot_y=6)
    old = unit_sprites._assembled_native([
        unit_sprites.SpritePiece(draw=tinted, dx=0, dy=0),
        unit_sprites.SpritePiece(draw=tinted, dx=0, dy=8),
    ])
    ink = unit_sprites._cropped_to_ink(old, None, 0, 0)[0]
    assert seen == [main.shape, main.shape]
    # smooth_shrink() off: the nearest branch (the smooth one: test_a_smooth_composite_icon_is_the_box_of_its_assembly).
    assert np.array_equal(icon.rgba, unit_sprites._resize_rgba(ink, *icon.rgba.shape[1::-1]))


def test_an_unresolvable_icon_falls_back_to_none(install):
    install.register(angle_count=1, frame_count=1)  # no file written
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32) is None


def test_an_unknown_const_has_no_icon(install):
    install.register(angle_count=1, frame_count=1)
    assert unit_sprites.icon_for(CONST + 1, 0.0, 0, 32, 32) is None


def test_an_icon_is_cached_including_its_miss(install, monkeypatch):
    """Same _MISS rationale as the sprite path: re-deriving "this resolves
    nowhere" costs a whole SLDFile walk, and ~1% unresolvable units were most
    of a real file's warm rebuild cost before negative caching existed."""
    install.register(angle_count=1, frame_count=1)  # no file written
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32) is None

    calls = []
    real = unit_sprites._build_icon
    monkeypatch.setattr(unit_sprites, "_build_icon", lambda *a: calls.append(a) or real(*a))
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32) is None
    assert calls == []


def test_the_icon_cache_is_keyed_on_the_footprint_size(install):
    install.write(build_sld(1))
    install.register(angle_count=1, frame_count=1)
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32).rgba.shape[:2] == (32, 32)
    assert unit_sprites.icon_for(CONST, 0.0, 0, 16, 16).rgba.shape[:2] == (16, 16)


def test_clear_caches_drops_icons_too(install):
    """Missing this is how a stale icon survives an install-path change --
    the same first-time-configuration failure clear_caches() exists to stop
    for sprites."""
    install.register(angle_count=1, frame_count=1)
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32) is None
    install.write(build_sld(1))
    unit_sprites.clear_caches()
    assert unit_sprites.icon_for(CONST, 0.0, 0, 32, 32) is not None


def test_the_icon_cache_evicts_by_bytes_not_by_entry_count(install, monkeypatch):
    """An entry count cannot work here: a 1x1 unit at tile_px=16 is ~1KB and a
    4x4 Town Centre at tile_px=128 is ~1MB, so any single count is either
    wasteful at one end of that spread or thrashing at the other."""
    install.write(build_sld(1))
    install.register(angle_count=1, frame_count=1)
    monkeypatch.setattr(unit_sprites, "_icon_cache", unit_sprites._ByteLRU(8 * 1024))
    for size in (16, 17, 18, 19):  # ~1KB each, all four fit inside the budget
        unit_sprites.icon_for(CONST, 0.0, 0, size, size)
    assert len(unit_sprites._icon_cache) == 4
    # One 6.25KB entry then evicts SEVERAL of them. An entry count would have
    # held all five, which is the whole distinction being pinned here.
    unit_sprites.icon_for(CONST, 0.0, 0, 40, 40)
    assert len(unit_sprites._icon_cache) == 2


def test_a_native_miss_is_shared_across_scales(install, monkeypatch):
    """P3-g7 moved _MISS down from _scaled_cache (whose key carries a half_w)
    into _native_cache (keyed file+index, scale-independent). An icon's key
    carries a FOOTPRINT size instead of a half_w, so it could not have
    inherited the scaled-level misses -- it would have re-walked every
    unresolvable file once per footprint size per mip level."""
    install.register(angle_count=1, frame_count=1)  # no file written
    assert unit_sprites.sprite_for(CONST, 0.0, 0, 32) is None

    def boom(*_a, **_k):
        raise AssertionError("re-walked a file whose miss was already known")

    monkeypatch.setattr(unit_sprites, "load_sld", boom)
    assert unit_sprites.icon_for(CONST, 0.0, 0, 64, 64) is None
    assert unit_sprites.sprite_for(CONST, 0.0, 0, 16) is None


# --- smooth shrink (GH #254) --------------------------------------------
#
# At Graphics Quality Default and above, art drawn below its native size is
# box-filtered (_box_resize_rgba(), a premultiplied area average) and tinted at
# native size first. Potato and below keep the nearest gather, pinned above.


@pytest.fixture(params=["numpy", "native"])
def backend(request):
    """Runs a test on each composite backend; the native kernel skips when it
    isn't built, unless DESCAPE_REQUIRE_NATIVE=1 (as tests/test_sld_native.py)."""
    if request.param == "native" and not composite_backend.available():
        if os.environ.get("DESCAPE_REQUIRE_NATIVE") == "1":
            pytest.fail(f"DESCAPE_REQUIRE_NATIVE=1 but {composite_backend.unavailable_reason}")
        pytest.skip(composite_backend.unavailable_reason)
    with composite_backend.use_backend(request.param):
        yield request.param


def _reference_box(rgba, width, height):
    """A float64 premultiplied area average, pixel by pixel: each output px
    averages the exact source rectangle it covers, un-premultiplies where its
    alpha is non-zero, then + 0.5 truncated as _box_resize_rgba() rounds."""
    src_h, src_w = rgba.shape[:2]
    src = rgba.astype(np.float64)
    premult = np.concatenate([src[..., :3] * src[..., 3:] / 255, src[..., 3:]], axis=2)
    out = np.zeros((height, width, 4))
    for i in range(height):
        y0, y1 = i * src_h / height, (i + 1) * src_h / height
        for j in range(width):
            x0, x1 = j * src_w / width, (j + 1) * src_w / width
            acc = np.zeros(4)
            for y in range(math.floor(y0), math.ceil(y1)):
                for x in range(math.floor(x0), math.ceil(x1)):
                    acc += (min(y1, y + 1) - max(y0, y)) * (min(x1, x + 1) - max(x0, x)) * premult[y, x]
            acc /= (y1 - y0) * (x1 - x0)
            out[i, j, :3] = acc[:3] * 255 / acc[3] if acc[3] > 0 else 0
            out[i, j, 3] = acc[3]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _random_rgba(rng, h, w):
    rgba = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    rgba[..., 3][rng.random((h, w)) < 0.3] = 0
    return rgba


@pytest.mark.parametrize(("h", "w", "out_h", "out_w"), [
    (12, 18, 6, 9), (12, 18, 4, 6),  # 2x and 3x
    (27, 39, 18, 26), (27, 39, 9, 13), (29, 41, 5, 7),  # 0.67, 0.33 and 0.17 of odd sizes
    (13, 7, 1, 1), (9, 31, 1, 10), (31, 9, 10, 1),  # 1-px results, non-square
])
def test_box_resize_matches_a_float64_area_average(backend, h, w, out_h, out_w):
    rng = np.random.default_rng(h * 1000 + w * 10 + out_h)
    src = _random_rgba(rng, h, w)
    got = unit_sprites._box_resize_rgba(src, out_w, out_h)
    assert got.dtype == np.uint8 and got.shape == (out_h, out_w, 4)
    assert np.abs(got.astype(int) - _reference_box(src, out_w, out_h)).max() <= 1


def test_box_resize_reads_a_non_contiguous_view(backend):
    big = _random_rgba(np.random.default_rng(9), 40, 30)
    view = big[3:35:2, ::3]
    assert not view.flags.c_contiguous
    got = unit_sprites._box_resize_rgba(view, 7, 11)
    assert np.array_equal(got, unit_sprites._box_resize_rgba(np.ascontiguousarray(view), 7, 11))
    assert np.abs(got.astype(int) - _reference_box(view, 7, 11)).max() <= 1


def test_box_resize_reproduces_an_opaque_block_and_zeroes_a_transparent_one(backend):
    """Whole output px inside an opaque block keep its bytes exactly; those
    inside a transparent one are (0, 0, 0, 0), whatever colour sits under
    alpha 0 there."""
    src = np.zeros((27, 39, 4), np.uint8)
    src[:, :21] = (77, 133, 201, 255)
    src[:, 21:] = (90, 200, 10, 0)
    for out_w, out_h in ((26, 18), (13, 9), (7, 5)):
        got = unit_sprites._box_resize_rgba(src, out_w, out_h)
        opaque = [j for j in range(out_w) if (j + 1) * 39 / out_w <= 21]
        clear = [j for j in range(out_w) if j * 39 / out_w >= 21]
        assert opaque and clear
        assert (got[:, opaque] == (77, 133, 201, 255)).all()
        assert (got[:, clear] == 0).all()


def test_box_resize_keeps_an_opaque_edges_colour_beside_transparency(backend):
    """Opaque red beside transparent black: the edge px take fractional alpha
    and keep RGB exactly (255, 0, 0). A straight (non-premultiplied) average
    would darken them toward the transparent px's black."""
    src = np.zeros((9, 13, 4), np.uint8)
    src[:, :5] = (255, 0, 0, 255)
    got = unit_sprites._box_resize_rgba(src, 6, 4)
    edge = (got[..., 3] > 0) & (got[..., 3] < 255)
    assert edge.any()
    assert (got[edge][:, :3] == (255, 0, 0)).all()


@pytest.mark.parametrize(("out_w", "out_h"), [(26, 18), (13, 9), (5, 7)])
def test_box_resize_conserves_ink(backend, out_w, out_h):
    """Premultiplied ink summed over the output, times the source px each one
    covers, is the source's own sum within rounding: one unit per output px."""
    src = _random_rgba(np.random.default_rng(out_w), 27, 39)
    got = unit_sprites._box_resize_rgba(src, out_w, out_h)

    def ink(img):
        f = img.astype(np.float64)
        return np.concatenate([f[..., :3] * f[..., 3:] / 255, f[..., 3:]], axis=2).sum(axis=(0, 1))

    area = 27 * 39 / (out_w * out_h)
    assert np.abs(ink(got) * area - ink(src)).max() <= out_w * out_h * area


def test_a_one_to_one_axis_takes_identity_taps(backend):
    """A shrink along x only leaves every row as its own single-row shrink."""
    src = _random_rgba(np.random.default_rng(4), 9, 31)
    got = unit_sprites._box_resize_rgba(src, 10, 9)
    for y in range(9):
        assert np.array_equal(got[y], unit_sprites._box_resize_rgba(src[y:y + 1], 10, 1)[0])


def test_set_smooth_shrink_reports_a_change_and_bumps_the_generation_only_then():
    start = unit_sprites.hi_res_generation()
    assert not unit_sprites.smooth_shrink(), "a test starts at the module default, nearest"
    assert not unit_sprites.set_smooth_shrink(False)
    assert unit_sprites.set_smooth_shrink(True) and unit_sprites.smooth_shrink()
    assert not unit_sprites.set_smooth_shrink(True)
    assert unit_sprites.hi_res_generation() == start + 1


def _line_frame(kind: str) -> np.ndarray:
    """A 33x45 transparent frame holding one 1-px line."""
    main = np.zeros((45, 33, 4), np.uint8)
    for y in range(45):
        x = {"vertical": 2, "diagonal": y + 1, "steep": y // 2}[kind]
        if x < 33:
            main[y, x] = (230, 220, 40, 255)
    return main


@pytest.mark.parametrize("kind", ["vertical", "diagonal", "steep"])
@pytest.mark.parametrize("half_w", [32, 16], ids=["0.67x", "0.33x"])
def test_a_thin_line_stays_whole_when_shrunk_smoothly(install, monkeypatch, kind, half_w):
    """Through sprite_for(): one 8-connected run of ink with smooth shrinking
    on, where the nearest gather breaks the same line into dashes or drops it
    (checked, so the fixture is a real control)."""
    install.write(build_sld(1))
    install.register(angle_count=1, frame_count=1)
    main = _line_frame(kind)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, None, 16, 44))
    unit_sprites.clear_caches()
    nearest = unit_sprites.sprite_for(CONST, 0.0, 0, half_w)
    assert components(nearest.rgba[..., 3] > 0) != 1, "the nearest gather keeps this line whole -- vacuous"
    unit_sprites.set_smooth_shrink(True)
    smooth = unit_sprites.sprite_for(CONST, 0.0, 0, half_w)
    assert smooth.rgba.shape == nearest.rgba.shape
    assert components(smooth.rgba[..., 3] > 0) == 1


def _random_native(install, monkeypatch, seed: int = 7):
    """CONST drawn from one random-content 90x70 frame with a playercolor mask."""
    install.write(build_sld(4))
    install.register(angle_count=1, frame_count=1)
    main, pc = _random_layers(np.random.default_rng(seed), 90, 70)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 35, 80))
    unit_sprites.clear_caches()
    return main, pc


def test_a_smooth_tinted_sprite_is_the_box_of_the_native_tint(install, monkeypatch):
    """With smooth shrinking on, sprite_for equals box(_tinted(native)), and
    _tinted sees only the native frame: an area average does not commute with
    the tint, so the nearest path's tint-the-small-pair order would be wrong."""
    main, pc = _random_native(install, monkeypatch)
    seen, real_tinted = _tint_spy(monkeypatch)
    unit_sprites.set_smooth_shrink(True)
    draw = unit_sprites.sprite_for(CONST, 0.0, 3, 32)
    want = unit_sprites._box_resize_rgba(real_tinted(main, pc, unit_sprites.TEAM_COLORS[3]), *draw.rgba.shape[1::-1])
    assert draw.rgba.shape[:2] != main.shape[:2]
    assert np.array_equal(draw.rgba, want)
    assert seen == [main.shape]


@pytest.mark.parametrize("half_w", [48, 96], ids=["1:1", "2x"])  # 4/3 enlarges by area: test_area_upscale.py
def test_smooth_shrink_leaves_one_to_one_and_whole_enlargement_to_the_gather(install, monkeypatch, half_w):
    _random_native(install, monkeypatch)
    off = unit_sprites.sprite_for(CONST, 0.0, 3, half_w)
    unit_sprites.set_smooth_shrink(True)
    on = unit_sprites.sprite_for(CONST, 0.0, 3, half_w)
    assert np.array_equal(on.rgba, off.rgba) and (on.hotspot_x, on.hotspot_y) == (off.hotspot_x, off.hotspot_y)


def test_a_smooth_single_piece_icon_is_the_box_of_its_native_tinted_ink(install, monkeypatch):
    main, pc = _random_native(install, monkeypatch, seed=11)
    main[:4, :, 3] = 0
    main[:, -2:, 3] = 0
    seen, real_tinted = _tint_spy(monkeypatch)
    unit_sprites.set_smooth_shrink(True)
    icon = unit_sprites.icon_for(CONST, 0.0, 3, 32, 32)
    ink = unit_sprites._cropped_to_ink(real_tinted(main, pc, unit_sprites.TEAM_COLORS[3]), None, 0, 0)[0]
    assert np.array_equal(icon.rgba, unit_sprites._box_resize_rgba(ink, *icon.rgba.shape[1::-1]))
    assert seen == [ink.shape]


def test_a_smooth_composite_icon_is_the_box_of_its_assembly(install, monkeypatch):
    _register_tall_composite(install)
    main, pc = _random_layers(np.random.default_rng(5), 12, 10)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 5, 6))
    unit_sprites.clear_caches()
    unit_sprites.set_smooth_shrink(True)
    icon = unit_sprites.icon_for(CONST, 0.0, 2, 9, 9)
    tinted = unit_sprites.SpriteDraw(rgba=unit_sprites._tinted(main, pc, unit_sprites.TEAM_COLORS[2]), hotspot_x=5, hotspot_y=6)
    assembly = unit_sprites._assembled_native([
        unit_sprites.SpritePiece(draw=tinted, dx=0, dy=0),
        unit_sprites.SpritePiece(draw=tinted, dx=0, dy=8),
    ])
    ink = unit_sprites._cropped_to_ink(assembly, None, 0, 0)[0]
    assert icon.rgba.shape[0] < ink.shape[0]
    assert np.array_equal(icon.rgba, unit_sprites._box_resize_rgba(ink, *icon.rgba.shape[1::-1]))


def test_the_smooth_flag_keys_the_scaled_cache_apart(install, monkeypatch):
    """half_w 32 is the 64 px/tile level at Default and the same half_w at
    another quality's level, so the flag must be in the key or the LRU serves
    one filter's art at the other's."""
    _random_native(install, monkeypatch)
    draws = []
    for flag in (False, True, False):
        unit_sprites.set_smooth_shrink(flag)
        draws.append(unit_sprites.sprite_for(CONST, 0.0, 3, 32).rgba)
    assert not np.array_equal(draws[0], draws[1]) and np.array_equal(draws[0], draws[2])


def test_the_smooth_flag_keys_the_icon_cache_apart(install, monkeypatch):
    _random_native(install, monkeypatch)
    icons = []
    for flag in (False, True, False):
        unit_sprites.set_smooth_shrink(flag)
        icons.append(unit_sprites.icon_for(CONST, 0.0, 3, 32, 32).rgba)
    assert not np.array_equal(icons[0], icons[1]) and np.array_equal(icons[0], icons[2])


def test_the_smooth_flag_keys_translucent_walls_apart(install, monkeypatch):
    _random_native(install, monkeypatch)
    entry = unit_sprites.graphic_map()[CONST]
    walls = []
    for flag in (False, True, False):
        unit_sprites.set_smooth_shrink(flag)
        walls.append(sprite_fade.faded_draw(CONST, entry, 0.0, 3, 32, 1.0, None, False, 0.5).rgba)
    assert not np.array_equal(walls[0], walls[1]) and np.array_equal(walls[0], walls[2])


# The native kernel's tint_rgba() and box_shrink_rgba() against the numpy code they replace,
# byte for byte; numpy is pinned above against _reference_tint and _reference_box.


@pytest.fixture
def native_kernel():
    if composite_backend.available():
        return
    if os.environ.get("DESCAPE_REQUIRE_NATIVE") == "1":
        pytest.fail(f"DESCAPE_REQUIRE_NATIVE=1 but {composite_backend.unavailable_reason}")
    pytest.skip(composite_backend.unavailable_reason)


def _both_backends(fn):
    with composite_backend.use_backend("native"):
        native = fn()
    with composite_backend.use_backend("numpy"):
        numpy_out = fn()
    return native, numpy_out


@pytest.mark.parametrize("kind", ["random", "sparse", "dense", "none", "zero_strength"])
@pytest.mark.parametrize(("h", "w"), [(23, 17), (1, 1), (8, 31)])
def test_the_native_tint_is_byte_identical_to_numpy(native_kernel, kind, h, w):
    rng = np.random.default_rng(h * 100 + w + 7)
    main, pc = _random_layers(rng, h, w)
    pc = _coverage(rng, pc, kind)
    for team in _TEAMS:
        native, numpy_out = _both_backends(lambda team=team: unit_sprites._tinted(main, pc, team))
        assert np.array_equal(native, numpy_out), team
    view = main[::2, ::-1]
    native, numpy_out = _both_backends(lambda: unit_sprites._tinted(view, pc[::2, ::-1], (37, 201, 90)))
    assert np.array_equal(native, numpy_out)


def _box_fixture(rng, h, w):
    """Random RGBA with fully transparent leading and trailing rows and
    columns, alpha-0 holes and partial alpha, so the kernel's alpha spans and
    empty rows are all exercised."""
    rgba = _random_rgba(rng, h, w)
    rgba[: rng.integers(0, h // 3 + 1), :, 3] = 0
    rgba[:, : rng.integers(0, w // 3 + 1), 3] = 0
    rgba[h - rng.integers(0, h // 3 + 1):, :, 3] = 0
    rgba[:, w - rng.integers(0, w // 3 + 1):, 3] = 0
    return rgba


@pytest.mark.parametrize("seed", range(12))
def test_the_native_box_is_byte_identical_to_numpy(native_kernel, seed):
    rng = np.random.default_rng(seed)
    h, w = (int(v) for v in rng.integers(1, 80, 2))
    rgba = _box_fixture(rng, h, w)
    for _ in range(6):
        out_h, out_w = int(rng.integers(1, h + 1)), int(rng.integers(1, w + 1))
        native, numpy_out = _both_backends(lambda out_h=out_h, out_w=out_w: unit_sprites._box_resize_rgba(rgba, out_w, out_h))
        assert np.array_equal(native, numpy_out), (h, w, out_h, out_w)


def test_the_native_box_handles_empty_frames_rows_and_views(native_kernel):
    clear = np.zeros((20, 30, 4), np.uint8)
    clear[..., :3] = 99
    native, numpy_out = _both_backends(lambda: unit_sprites._box_resize_rgba(clear, 7, 5))
    assert np.array_equal(native, numpy_out) and not native.any()
    rgba = _box_fixture(np.random.default_rng(3), 41, 37)
    rgba[10:20, :, 3] = 0
    view = rgba[::-1, 1::2]
    for out_w, out_h in ((1, 1), (18, 41), (6, 13)):
        native, numpy_out = _both_backends(lambda out_w=out_w, out_h=out_h: unit_sprites._box_resize_rgba(view, out_w, out_h))
        assert np.array_equal(native, numpy_out), (out_w, out_h)


def test_the_native_box_refuses_taps_outside_its_source(native_kernel):
    rgba = np.zeros((4, 4, 4), np.uint8)
    ys, wy = unit_sprites._area_taps(4, 2)
    xs, wx = unit_sprites._area_taps(5, 2)  # taps reach column 4 of a 4-wide source
    with composite_backend.use_backend("native"), pytest.raises(ValueError, match="outside"):
        composite_backend.native.box_shrink_rgba(rgba, ys, wy, xs, wx, np.empty((2, 2, 4), np.uint8))


def test_area_taps_are_cached_read_only():
    taps, weights = unit_sprites._area_taps(9, 4)
    assert unit_sprites._area_taps(9, 4)[0] is taps
    assert not taps.flags.writeable and not weights.flags.writeable
