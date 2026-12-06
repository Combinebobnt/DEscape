#!/usr/bin/env python3
"""How far a sprite's pixels reach past its own hotspot, in native sprite px.

Informational only, matching this project's bench_iso_backend.py /
bench_unit_sprites.py convention: always runs, never pass/fail. Exits 0 with a
clear message when no AoE2:DE install is configured, rather than failing --
nothing is bundled, so "no install" is a normal state here, not an error. The
pass/fail counterpart is tests/test_sprite_edit_bbox.py's `corpus` test, which
asserts each maximum below is still within the constant committed beside it.

**This is what sizes unit_sprites.MAX_SPRITE_REACH_LEFT/RIGHT/UP/DOWN**, which
descape/render.py's _sprite_reach_px turns into the per-side padding an edit's
dirty bbox needs so a sprite anchored on a dirty tile cannot escape it. Rerun
this after a game patch: a new or re-authored graphic taller than
b_west_wonder_britons_x1 would silently reintroduce the stale-fragment bug the
padding exists to prevent.

## What it reads, and why that bounds the real thing

Header boxes only -- no decode_frame anywhere -- so the whole scan is a few
seconds rather than the hours a full decode of 1,600 files would take. Per
frame it reads the MAIN layer's own bounding box (x1, y1, width, height) and
the frame's hotspot, and reports hotspot-relative reach on each side.

That box is an upper bound on what unit_sprites._cropped_to_ink actually
produces: the ink bbox is MAIN's opaque pixels, which cannot lie outside MAIN's
own box. Bounding rather than measuring exactly is the point -- the constants
must never under-state a real sprite, and a slightly generous bbox only costs
repaint area.

Every distinct file_name in descape/unit_graphic_map.json is walked, not a
sample: the 400-file sample this replaced under-stated the worst reach and, more
importantly, got the dominant direction wrong (it is UP, by a wide margin).

Unreadable files are counted, not skipped silently. They are the files absent
from this install, which load_sld already returns None for -- so they draw no
sprite at all and cannot contribute reach. The `14` layout variant used to be
counted here too; it became readable in 2026-08, which moved 59 referenced
files into the scan. Every maximum above survived that unchanged.

**Composite pieces (unit_graphic_map.json's optional "pieces" key) are scanned
at their own (dx, dy) offset from the unit's shared anchor, not at (0, 0).**
_sprite_reach_px widens an edit's dirty bbox around that shared anchor, so a
piece's contribution to the real widening a unit needs is its own MAIN-layer
reach shifted by its offset -- a piece sitting 192px to one side needs that
192px added to its own intrinsic reach on that side, or an edit near it could
under-widen and leave a stale fragment. Town centre pieces net (0, 0) (finding
5's cancellation) so this is a no-op for them; pastures are the real case.

**Particle entries (GH #20, GH #67, GH #256, GH #330) have no .sld.** Their
drawn frames (frame 0, or each ImageAngles run's first frame on a waterfall)
are measured from the effect's atlas instead, scaled by the entry's
art_scale: _sprite_reach_px multiplies these constants by sprite_scale() alone,
so a particle's reach has to be stated in the x1 px that product assumes.

**Another game's art (`--game`).** The walk reads the active game's own art
format (sprite_art.fmt()) under its own content root, and compares against
that game's reach (sprite_art.reach(), a .slp game's own tuple).
A .slp frame has no layer box, so its whole canvas is the bound. A .slp game
also draws stored frames mirrored left to right, so a file holding fewer
frames than a facing row asks of it counts each frame both ways
(facing_rows()); a file only variant rows draw (a cliff, a wall, a tree) or
one holding every facing is never flipped and counts as stored.

**Art drawn for another tile width.** A game whose tables carry an art_scale
on every row (Age of Empires' 64 px tile: 1.5) draws each sprite and each
piece offset that much larger, so a file's reach is multiplied by the widest
art_scale of the rows drawing it (art_scales()), rounded up: the constants
stay in the x1 px sprite_scale() multiplies. A frame whose hotspot is not a
position at all (PLACEHOLDER_HOTSPOT) is left out.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from descape import asset_source, game_dataset, games, legacy_content, sprite_art, unit_sprites
from descape.sld_decoder import LayerKind

# The four directions, each as (label, constant name), in the order they are
# printed and in the order _sprite_reach_px returns them.
DIRECTIONS = (
    ("left", "MAX_SPRITE_REACH_LEFT"),
    ("up", "MAX_SPRITE_REACH_UP"),
    ("right", "MAX_SPRITE_REACH_RIGHT"),
    ("down", "MAX_SPRITE_REACH_DOWN"),
)


# Age of Empires' cliff SLPs fill their unused slots with 3 x 3 frames whose hotspot sits beside
# INT32_MIN (slp_283: -2147483183). No corpus file stores one, and it would paint off any canvas.
PLACEHOLDER_HOTSPOT = 1 << 24


def frame_reach(frame, dx: int = 0, dy: int = 0, flip: bool = False) -> tuple[int, int, int, int] | None:
    """(left, up, right, down) native-pixel reach of this frame's MAIN layer
    from the point (dx, dy) away from its own hotspot -- (0, 0) for a plain
    sprite, a composite piece's own offset otherwise, so the reach is
    relative to the shared unit anchor _sprite_reach_px widens around, not
    the piece's own hotspot. None if the frame carries no MAIN layer or is a
    placeholder (PLACEHOLDER_HOTSPOT).

    A .slp frame (no `layers`) is bounded by its whole canvas. `flip` also
    counts the frame mirrored as sprite_art.flipped() draws it (the canvas
    turned about the hotspot column `width - 1 - x`), the wider of the two
    on each side.

    A layer box can extend past the frame canvas (165 layers of the surveyed
    install do -- see SLDLayer's docstring), so the box is used as stored
    rather than clipped to the canvas. Clipping would under-state reach on
    exactly the frames most likely to be the worst case.
    """
    if max(abs(frame.hotspot_x), abs(frame.hotspot_y)) >= PLACEHOLDER_HOTSPOT:
        return None
    layers = getattr(frame, "layers", None)
    if layers is None:
        x1, y1, width, height = 0, 0, frame.width, frame.height
    else:
        main = next((layer for layer in layers if layer.kind == LayerKind.MAIN), None)
        if main is None:
            return None
        x1, y1, width, height = main.x1, main.y1, main.width, main.height
    # A piece paints at anchor + (dx, dy), so the anchor sits at hotspot - (dx, dy) in its frame.
    hx, hy = frame.hotspot_x - dx, frame.hotspot_y - dy
    reach = (hx - x1, hy - y1, (x1 + width) - hx, (y1 + height) - hy)
    if not flip:
        return reach
    # Mirrored, column x lands on frame.width - 1 - x, the hotspot's column included.
    mx = frame.width - 1 - frame.hotspot_x - dx
    left, right = frame.width - 1 - (x1 + width - 1), frame.width - 1 - x1 + 1
    return (max(reach[0], mx - left), reach[1], max(reach[2], right - mx), reach[3])


def particle_scales() -> dict[str, tuple[float, int, int]]:
    """file_name -> (art_scale, frame_count, angle_count) for
    unit_graphic_map.json's particle entries (GH #20)."""
    return {
        entry["file_name"]: (float(entry["art_scale"]), int(entry["frame_count"]), int(entry["angle_count"]))
        for entry in unit_sprites.graphic_map().values() if entry.get("particle")
    }


def particle_reach(
    name: str, art_scale: float, frame_count: int = 1, runs: int = 1,
) -> tuple[int, int, int, int] | None:
    """frame_reach() for a particle entry: the widest ink box of the frames it
    draws, each run's first (`k * frame_count`, the waterfalls' ImageAngles
    runs), in the x1 native px the constants are in, so its own art_scale is
    applied here (rounded up). None when the install lacks the effect. A
    particle has no .sld, so it is read through the configured install."""
    reach = None
    for k in range(max(1, runs)):
        native = unit_sprites._native_frame(name, k * frame_count)
        if native is None:
            return None
        main, _playercolor, hx, hy = native
        box = (hx, hy, main.shape[1] - hx, main.shape[0] - hy)
        scaled = tuple(math.ceil(side * art_scale) for side in box)
        reach = scaled if reach is None else tuple(max(a, b) for a, b in zip(reach, scaled, strict=True))
    return reach


def art_scales() -> dict[str, float]:
    """stem -> the widest art_scale of the rows drawing it (entries, per-civ
    entries, their pieces and garrison flags): the factor the draw multiplies
    into the sprite and its piece offset (unit_sprites._art_scale()). Particle
    entries are particle_scales()'s."""
    art_table = unit_sprites.building_art()
    per_civ = [e for art in art_table.civ_art.values() for e in art.values()]
    per_civ += [e for by_age in art_table.age_art.values() for by_civ in by_age.values() for e in by_civ.values()]
    per_civ += [e for art in art_table.unit_art.values() for e in art.values()]
    scales: dict[str, float] = {}
    for entry in [*unit_sprites.graphic_map().values(), *per_civ]:
        for row in (entry, *entry.get("pieces", ()), *entry.get("garrison_flags", ())):
            if not row.get("particle"):
                scale = float(row.get("art_scale", 1.0))
                scales[row["file_name"]] = max(scale, scales.get(row["file_name"], scale))
    return scales


def facing_rows() -> dict[str, set[tuple[int, int]]]:
    """stem -> the (angle_count, frame_count) of each row of the active game's
    tables that draws it by facing, for a format that mirrors facings; empty
    for one that stores them all. A variant row (unit_graphic_map.json's
    rotation_is_variant on the row, or on a piece's own unit) never flips. A
    per-civ row carries no such field and counts as a facing row: the wider
    bound. scan() flips a file only where one of these rows asks for more
    frames than it holds, sprite_art.mirrored_frame()'s own test."""
    rows: dict[str, set[tuple[int, int]]] = {}
    if not sprite_art.fmt().mirrored:
        return rows
    graphics = unit_sprites.graphic_map()
    art_table = unit_sprites.building_art()
    per_civ = [e for art in art_table.civ_art.values() for e in art.values()]
    per_civ += [e for by_age in art_table.age_art.values() for by_civ in by_age.values() for e in by_civ.values()]
    per_civ += [e for art in art_table.unit_art.values() for e in art.values()]
    for entry in [*graphics.values(), *per_civ]:
        drawn = [(entry, bool(entry.get("rotation_is_variant")))]
        drawn += [
            (piece, bool(graphics.get(piece.get("unit_id"), {}).get("rotation_is_variant")))
            for piece in (*entry.get("pieces", ()), *entry.get("garrison_flags", ()))
        ]
        for row, is_variant in drawn:
            if not is_variant:
                rows.setdefault(row["file_name"], set()).add((max(1, int(row["angle_count"])), max(1, int(row["frame_count"]))))
    return rows


def scan(graphics_dir: Path, entries: list[tuple[str, int, int]]):
    """(maxima, worst_files, readable, unreadable) over every named art file
    of the active game's format (.sld, or .slp with its mirrors counted).

    `entries` is (file_name, dx, dy) -- (name, 0, 0) for a plain sprite, a
    composite piece's own offset otherwise. maxima and worst_files are both
    4-tuples in DIRECTIONS order. A file with no readable frame contributes
    nothing and counts as unreadable. Reading the same file at two different
    offsets (a pasture's corner-post graphic used by all four annexes) reads
    it from disk twice rather than caching -- this is an informational,
    few-seconds tool, not a hot path.
    """
    maxima = [0, 0, 0, 0]
    worst = ["", "", "", ""]
    readable = unreadable = 0
    scales = particle_scales()
    art = sprite_art.fmt()
    facing = facing_rows()
    drawn_scales = art_scales()
    for name, dx, dy in entries:
        if name in scales:
            reaches = [particle_reach(name, *scales[name])]
            if reaches[0] is None:
                unreadable += 1
                continue
        else:
            walked = art.load(graphics_dir / f"{name}{art.suffix}", keep_data=False)
            if walked is None:
                unreadable += 1
                continue
            flip = any(walked.frame_count < angles * frames for angles, frames in facing.get(name, ()))
            reaches = [frame_reach(frame, dx, dy, flip) for frame in walked.frames]
            scale = drawn_scales.get(name, 1.0)
            if scale != 1.0:
                reaches = [r and tuple(math.ceil(side * scale) for side in r) for r in reaches]
        readable += 1
        for reach in reaches:
            if reach is None:
                continue
            for i in range(4):
                if reach[i] > maxima[i]:
                    maxima[i] = reach[i]
                    worst[i] = name if (dx, dy) == (0, 0) else f"{name} (piece, dx={dx} dy={dy})"
    return maxima, worst, readable, unreadable


def referenced_entries() -> list[tuple[str, int, int]]:
    """scan()'s input: every (file_name, dx, dy) a unit can draw, from
    unit_graphic_map.json and, since GH #48, every per-civ building entry in
    building_art_map.json (age targets are ordinary consts, already in the
    first table), garrison flags (GH #203) included."""
    return unit_sprites.referenced_entries()


def committed_reach() -> tuple[list[int], str]:
    """The active game's committed reach in DIRECTIONS order, and where it lives."""
    own = sprite_art.reach()
    if own is None:
        return [getattr(unit_sprites, const) for _label, const in DIRECTIONS], "descape/unit_sprites.py"
    left, right, up, down = own
    return [left, up, right, down], "descape/sprite_art.py (its reach tuple is left, right, up, down)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--install", type=Path, help="AoE2:DE install root override")
    parser.add_argument(
        "--game", choices=games.ids(), default=game_dataset.game().id,
        help="whose art to scan; a game on another install reads the one set in Settings or its environment variable",
    )
    args = parser.parse_args()

    if args.install:
        asset_source.set_install_path_override(args.install)
    game = games.get(args.game)
    if game.derived_root:
        # The root is built on demand everywhere else too (batch_api.load()); None without a valid install.
        legacy_content.recipe(game.install).ensure_root(game_dataset.install_folder(game.install))
        asset_source.clear_install_caches(None)
    with game_dataset.activated(game.id):
        _report(game)


def _report(game) -> None:
    install = asset_source.get_install_path()
    if install is None:
        print(
            f"No {game.display_name} install configured, so there are no sprite pixels to "
            "measure. Configure one (see README.md) or pass --install. "
            "Informational tool: this is not a failure."
        )
        return

    graphics_dir = Path(install) / unit_sprites.GRAPHICS_SUBPATH
    entries = referenced_entries()
    print(f"Sprite reach scan -- install {install}")
    print(
        f"{len(entries)} distinct (file, offset) entries referenced by unit_graphic_map.json "
        f"and building_art_map.json"
    )

    maxima, worst, readable, unreadable = scan(graphics_dir, entries)
    print(f"{readable} readable, {unreadable} unreadable (absent from this install)")
    print(f"\nWorst reach from the hotspot, native px at NATIVE_TILE_W = {unit_sprites.NATIVE_TILE_W}:\n")
    width = max(len(const) for _label, const in DIRECTIONS)
    for i, (_label, const) in enumerate(DIRECTIONS):
        print(f"{const:<{width}} = {maxima[i]:<5} # {worst[i]}")
    committed, where = committed_reach()
    print(f"\nPaste into {where} if these have grown; see the constants there.")

    over = [
        f"{label} {maxima[i]} > {committed[i]}"
        for i, (label, _const) in enumerate(DIRECTIONS)
        if maxima[i] > committed[i]
    ]
    if over:
        print(f"\nSCANNED REACH EXCEEDS THE COMMITTED CONSTANTS: {', '.join(over)}")
    else:
        print("\nEvery scanned maximum is within its committed constant.")


if __name__ == "__main__":
    main()
