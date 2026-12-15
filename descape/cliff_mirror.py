"""A cliff's shape under Map mirroring: the frame and the const of a cliff's
mirrored image (TASK-045).

AoE2:DE keeps a written cliff frame (measured in-game, 2026-12-11), so a
mirrored run has to be reshaped, not left for the game to re-derive.

**Footprint-true.** Each of the 24 frames is one shape: a set of cardinal arms
plus a nominal footprint, read off the shipped shape table
(`cliff_connectivity.shape_tables()`, rows at `SHAPE_FLOOR`). A D4 element
sends the arms through its linear part and transposes the footprint when it
swaps axes, and the image is the frame with that shape. So the blocked tiles
mirror exactly and every leg keeps its tall/thin type: a run keeps its
dressing (face toward or away from the camera) rather than turning its face to
the mirrored side. Under `a` (screen left/right) this is also the pixel mirror:
the horizontal-flip silhouette of every frame best-matches its image here, in
every family but four Limestone caps (maintainer measurement, 2026-12-13).

**What has no image.** The art draws a corner whose legs match ({N,E}, {S,W})
or differ ({N,W}, {E,S}) by which way it turns on screen, and `mx`, `my`, `r`
and `r3` swap those classes, so the eight corner frames (0, 3, 6, 9, 12, 13,
14, 15) have no footprint-true image under them. The caller copies such a
cliff unchanged and reports it, as it does a non-square span (user decision,
2026-12-14). So does a frame outside the table (a stored 24, a non-integer),
a family with no piece of the image's footprint and suffix (Short Marble
Cliff 1 is 3x2 with 3x3 frames, so it has no transposed piece), an image
frame past the family's own count (Marble has no frame 23), and a Limestone
cap whose own `a` silhouette did not match (`_UNCHECKED_FRAMES`).

**The const.** A piece of the same family whose real span
(`terrain_palette.tile_span()`, never suffix arithmetic) is the image
footprint and whose suffix the table gives the image frame: the source const
itself when it qualifies, else the commonest such suffix in the corpus, else
the const nearest the source. Rank wins over Sand's two sub-groups (CLF01..08
and the full family share one graphic), so a CLF piece's image can be a full
family piece and mirroring twice need not return it to CLF. The .dat makes the twin
suffixes (4/5, 6/7, 8/9) one object apart from their footprint, but the corpus
pairs frames with suffixes (frame 14 only on suffix 6), so the pick follows it.

**Twins.** A straight's image class holds two art twins (1/2, 4/5, 7/8,
10/11). `_TWIN_SIDE` picks one, labelled so that `a` sends each frame to its
measured silhouette match (1 -> 5, 2 -> 4, 7 -> 11, 8 -> 10). Every element
keeps the label, so the frame map is a group action: applying two elements is
applying their composition.

No Qt and no element names here: the caller passes the element's action on
the four cardinal directions (`mirror_tools.reorient_cliff()`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache

from descape import cliff_catalog, cliff_connectivity, render_units
from descape.terrain_palette import tile_span

Direction = tuple[int, int]
Span = tuple[int, int]
# An element's action on the four cardinals, as ((direction, image), ...).
CardinalMap = tuple[tuple[Direction, Direction], ...]

CARDINALS: tuple[Direction, ...] = ((0, -1), (1, 0), (0, 1), (-1, 0))

# Art twins by side: `a`'s measured silhouette match keeps the side (1 -> 5, 2 -> 4, 7 -> 11, 8 -> 10).
_TWIN_SIDE = {1: 0, 5: 0, 7: 0, 11: 0, 2: 1, 4: 1, 8: 1, 10: 1}
# Frames whose own `a` silhouette failed in this family (2026-12-13): copied, not reshaped (user, 2026-12-14).
_UNCHECKED_FRAMES = {"n_cliff_limestone_x1": frozenset({16, 19, 21, 22})}


@dataclass(frozen=True)
class FrameShape:
    arms: frozenset[Direction]
    span: Span  # nominal (cliff_connectivity.NOMINAL_SPAN)
    suffixes: tuple[tuple[int, int], ...]  # (suffix, corpus count), commonest first


@cache
def frame_shapes() -> dict[int, FrameShape]:
    """frame -> its shape, from the table rows at SHAPE_FLOOR: each row's top
    frame and its art twin, at the fewest arms any row gives that frame (a
    straight's frames also top the T rows). Raises if one frame reads as two
    shapes, which would mean the table is not the facing model's."""
    tables = cliff_connectivity.shape_tables()
    seen: dict[int, list[tuple[frozenset[Direction], int, int]]] = defaultdict(list)
    for arms, rows in tables.rows.items():
        for suffix, n, frames in rows:
            if n < cliff_connectivity.SHAPE_FLOOR or not frames:
                continue
            for frame in {frames[0], tables.twins.get(frames[0], frames[0])}:
                seen[frame].append((arms, suffix, n))
    out: dict[int, FrameShape] = {}
    for frame, all_rows in seen.items():
        fewest = min(len(arms) for arms, _, _ in all_rows)
        rows = [row for row in all_rows if len(row[0]) == fewest]
        arm_sets = {arms for arms, _, _ in rows}
        spans = {cliff_connectivity.NOMINAL_SPAN[suffix] for _, suffix, _ in rows}
        if len(arm_sets) != 1 or len(spans) != 1:
            raise ValueError(f"cliff frame {frame} reads as more than one shape: {sorted(map(str, rows))}")
        counts: dict[int, int] = defaultdict(int)
        for _, suffix, n in rows:
            counts[suffix] += n
        out[frame] = FrameShape(
            arms=arm_sets.pop(),
            span=spans.pop(),
            suffixes=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        )
    return out


@cache
def frame_map(cardinals: CardinalMap, swaps: bool) -> dict[int, int | None]:
    """frame -> its footprint-true image frame under the element whose action
    on the cardinals is `cardinals` (`swaps`: it transposes footprints), or
    None where no frame has the image shape."""
    image_of = dict(cardinals)
    shapes = frame_shapes()
    by_shape: dict[tuple[frozenset[Direction], Span], list[int]] = defaultdict(list)
    for frame, shape in shapes.items():
        by_shape[(shape.arms, shape.span)].append(frame)
    out: dict[int, int | None] = {}
    for frame, shape in shapes.items():
        span = (shape.span[1], shape.span[0]) if swaps else shape.span
        found = sorted(by_shape.get((frozenset(image_of[d] for d in shape.arms), span), ()))
        if len(found) > 1:
            found = [f for f in found if _TWIN_SIDE.get(f) == _TWIN_SIDE.get(frame)]
        if len(found) > 1:
            raise ValueError(f"cliff frame {frame}'s image is ambiguous: {found}")
        out[frame] = found[0] if found else None
    return out


def stored_frame(rotation) -> int | None:
    """A cliff's stored frame as a table key: a whole number the table has, else None."""
    try:
        value = float(rotation)
    except (TypeError, ValueError, OverflowError):
        return None
    if not value.is_integer() or int(value) not in frame_shapes():
        return None
    return int(value)


def _family(unit_const: int) -> tuple[str, tuple[int, ...]] | None:
    for family, pieces in cliff_catalog.families().items():
        consts = tuple(p.unit_const for p in pieces)
        if unit_const in consts:
            return family, consts
    return None


def image(unit_const: int, rotation, cardinals: CardinalMap, swaps: bool) -> tuple[int, int] | None:
    """(const, frame) of a cliff's footprint-true image, or None when it has
    none (module docstring, "What has no image"). Raises for a non-cliff."""
    found = _family(unit_const)
    if found is None:
        raise ValueError(f"unit_const {unit_const} is not a cliff const")
    family, consts = found
    frame = stored_frame(rotation)
    if frame is None:
        return None
    new_frame = frame_map(cardinals, swaps)[frame]
    if new_frame is None:
        return None
    if new_frame != frame and {frame, new_frame} & _UNCHECKED_FRAMES.get(family, frozenset()):
        return None
    span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
    target = (span_y, span_x) if swaps else (span_x, span_y)
    rank = {suffix: index for index, (suffix, _) in enumerate(frame_shapes()[new_frame].suffixes)}
    suffixes = cliff_catalog.suffixes()
    candidates = [
        const
        for const in consts
        if suffixes.get(const) in rank
        and tile_span(const, render_units.NON_BUILDING_SPAN) == target
        and new_frame < min(24, cliff_catalog.frame_count(const))
    ]
    if not candidates:
        return None
    if unit_const in candidates:
        return unit_const, new_frame
    best = min(candidates, key=lambda const: (rank[suffixes[const]], abs(const - unit_const), const))
    return best, new_frame
