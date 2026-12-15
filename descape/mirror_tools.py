"""Map mirroring (symmetry generator): plan_mirror() for terrain and
elevation (Stage 1), plan_mirror_units() for the units on top of it (Stage 2).

Follows fill_tools.py/brush.py's shape: pure index math, no PyQt5, and no
AoE2ScenarioParser import either -- duck-typed on
mm.map_width/map_height/terrain and each tile's
terrain_id/elevation/layer, so a plain fake object works for tests the same
way tests/test_fill_tools.py's FakeMapManager does. Square maps only (the
whole app-wide rule -- see scenario_io.LoadedScenario.map_is_square); callers
must gate on that before calling plan_mirror, same as every other terrain
tool.

The eight transforms are the dihedral group D4 acting on a square tile
lattice, so every one of the nine non-trivial subgroups below is exact in
tile space -- no resampling, no rounding. Decision 3 in the plan is why the
mode labels are phrased in SCREEN terms (the isometric projection's tips are
W=(0,0), N=(n-1,0), E=(n-1,n-1), S=(0,n-1)) rather than "obvious" array
directions: `a` is the true left/right mirror, `d` the true top/bottom
mirror, and `mx`/`my`/`r`/`r3` are valid tile-space operations that do NOT
correspond to a screen-axis-aligned mirror or rotation.

ANGULAR_MODES (3-way, 6-way rotational, 6-way reflective) are NOT exact: a
square has no 6-fold symmetry, so they rotate about the centre in tile space
and resample by nearest neighbour. Their load-bearing property is that the
snap is constrained to the source wedge (see _plan_mirror_angular), which is
what keeps the source wedge byte-for-byte and a repeat run a no-op. Tiles
whose preimage is off the map are left untouched and reported, never
clamped: the corners are accepted as wrong.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache, lru_cache
from typing import NamedTuple

from descape import (
    bridge_piece_frames,
    cliff_mirror,
    gate_orientation,
    object_orientation,
    placement_rules,
    render_units,
    unit_kind,
    unit_rotation,
    unit_sprites,
    unit_variant,
)
from descape.edit_history import TileState, tile_state
from descape.terrain_palette import tile_span

# --------------------------------------------------------------------------
# The eight (x, y, n) -> (x, y) transforms, D4 acting on an n x n lattice.
# --------------------------------------------------------------------------


def _id(x: int, y: int, n: int) -> tuple[int, int]:
    return (x, y)


def _r(x: int, y: int, n: int) -> tuple[int, int]:
    return (n - 1 - y, x)


def _r2(x: int, y: int, n: int) -> tuple[int, int]:
    return (n - 1 - x, n - 1 - y)


def _r3(x: int, y: int, n: int) -> tuple[int, int]:
    return (y, n - 1 - x)


def _mx(x: int, y: int, n: int) -> tuple[int, int]:
    return (n - 1 - x, y)


def _my(x: int, y: int, n: int) -> tuple[int, int]:
    return (x, n - 1 - y)


def _d(x: int, y: int, n: int) -> tuple[int, int]:
    return (y, x)


def _a(x: int, y: int, n: int) -> tuple[int, int]:
    return (n - 1 - y, n - 1 - x)


TRANSFORMS: dict[str, Callable[[int, int, int], tuple[int, int]]] = {
    "id": _id,
    "r": _r,
    "r2": _r2,
    "r3": _r3,
    "mx": _mx,
    "my": _my,
    "d": _d,
    "a": _a,
}

# The same eight transforms, in doubled centre-relative (u, v) space
# (u = 2x-(n-1), v = 2y-(n-1)): "n-1" drops out entirely since it is the
# lattice's own centre offset, which doubled coordinates are built to
# cancel. Used only by _derive_slice_labels below -- plan_mirror itself
# stays in (x, y, n) form throughout, per the plan's own instruction, so
# tests can assert e.g. a(0, 0, n) == (n-1, n-1) directly.
_UV_TRANSFORMS: dict[str, Callable[[int, int], tuple[int, int]]] = {
    "id": lambda u, v: (u, v),
    "r": lambda u, v: (-v, u),
    "r2": lambda u, v: (-u, -v),
    "r3": lambda u, v: (v, -u),
    "mx": lambda u, v: (-u, v),
    "my": lambda u, v: (u, -v),
    "d": lambda u, v: (v, u),
    "a": lambda u, v: (-v, -u),
}


def doubled(x: int, y: int, n: int) -> tuple[int, int]:
    """(u, v) = (2x-(n-1), 2y-(n-1)) -- integer, centre-relative, and never
    zero for even n (every standard AoE2 map size). Used only for
    preferred_domain predicates, never for the transforms themselves."""
    return (2 * x - (n - 1), 2 * y - (n - 1))


# --------------------------------------------------------------------------
# Slice-label derivation -- cosmetic dropdown text only. The live slice
# overlay (viewer.py) is what actually disambiguates for the user, so this
# picks one fixed representative point per mode and classifies each group
# element's image of it into one of 8 compass sectors, rather than hand-
# typing a guessed table that could silently drift from the transforms.
# --------------------------------------------------------------------------

# angle = atan2(v-u, u+v) in degrees: the iso projection's screen_x tracks
# x+y (so u+v after doubling) and screen_y tracks y-x (so v-u), and the map's
# four screen tips West/North/East/South sit at exactly 180/270/0/90 degrees
# in this scheme.
_SECTOR_NAMES = (
    "East",
    "South-East",
    "South",
    "South-West",
    "West",
    "North-West",
    "North",
    "North-East",
)


def _classify_sector(u: int, v: int) -> str:
    angle = math.degrees(math.atan2(v - u, u + v)) % 360
    idx = round(angle / 45) % 8
    return _SECTOR_NAMES[idx]


def _disambiguate(labels: tuple[str, ...]) -> tuple[str, ...]:
    """Appends a deterministic " (N)" suffix to every repeated label, so the
    Source-slice combo never shows two textually-identical entries. Needed
    for mode 9 only -- see _derive_slice_labels' docstring for why 8-way's
    eight group elements can only ever land in 4 distinct compass sectors,
    not 8, and that this is a fact about D4's group structure, not a search
    that gave up too early."""
    counts = Counter(labels)
    seen: dict[str, int] = {}
    out = []
    for label in labels:
        if counts[label] == 1:
            out.append(label)
            continue
        seen[label] = seen.get(label, 0) + 1
        out.append(f"{label} ({seen[label]})")
    return tuple(out)


def _derive_slice_labels(
    group: tuple[str, ...], preferred_domain: Callable[[int, int], bool]
) -> tuple[str, ...]:
    """Searches small integer (u, v) candidates (both signs -- several modes'
    domains require a negative coordinate) for one satisfying
    preferred_domain whose group-element images classify into as many
    distinct compass sectors as possible, preferring a fully-distinct set.

    Full distinctness is achievable for every mode except 9 (8-way): D4's
    rotation subgroup {id, r, r2, r3} occupies one whole compass-sector
    parity class by construction (rotating a point by 90 degrees in (u, v)
    space rotates its screen angle by exactly 90 degrees too, i.e. by 2
    sectors), and the reflection coset {mx, my, d, a} always lands in the
    SAME parity class (angle(d(p)) = -angle(p) is an identity, and negating
    an angle about 0 degrees -- itself a sector centre -- preserves sector
    parity). So mode 9's eight elements can only ever occupy 4 distinct
    sectors, each exactly twice, for any point and any of its four
    reflections used as the coset representative. That is a fact about D4's
    group structure under this exact classification scheme, not a search
    that gave up too early -- confirmed by exhaustive search over a wide
    integer range before this function was written this way. _disambiguate()
    is what keeps the dropdown showing 8 distinct strings anyway.
    """
    first: tuple[str, ...] | None = None
    candidates = list(range(1, 15)) + list(range(-1, -15, -1))
    for u0 in candidates:
        for v0 in candidates:
            if u0 == 0 or v0 == 0:
                continue
            if not preferred_domain(u0, v0):
                continue
            labels = tuple(_classify_sector(*_UV_TRANSFORMS[name](u0, v0)) for name in group)
            if first is None:
                first = labels
            if len(set(labels)) == len(group):
                return labels
    if first is None:
        raise AssertionError(f"no representative (u, v) found for domain of group {group!r}")
    return _disambiguate(first)


# --------------------------------------------------------------------------
# The nine modes -- Decision 2's table, exactly. Order matters within each
# group tuple: it is the Source-slice combo's slice order (slice_index
# indexes into it).
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MirrorMode:
    mode_id: int
    label: str
    # D4 element names for a lattice mode; EMPTY for an angular one, so any
    # code path that indexes TRANSFORMS by mode.group fails loudly.
    group: tuple[str, ...]
    preferred_domain: Callable[[int, int], bool]
    slice_labels: tuple[str, ...]
    kind: str = "lattice"  # "lattice" (exact D4) or "angular" (resampled)
    angular: AngularSpec | None = None


def _mode(mode_id: int, label: str, group: tuple[str, ...], domain: Callable[[int, int], bool]) -> MirrorMode:
    return MirrorMode(mode_id, label, group, domain, _derive_slice_labels(group, domain))


MODES: tuple[MirrorMode, ...] = (
    _mode(1, "Mirror West ↔ East (left/right on screen)", ("id", "a"), lambda u, v: u + v < 0),
    _mode(2, "Mirror North ↔ South (top/bottom on screen)", ("id", "d"), lambda u, v: v - u < 0),
    _mode(3, "Mirror West ↔ North", ("id", "mx"), lambda u, v: u < 0),
    _mode(4, "Mirror West ↔ South", ("id", "my"), lambda u, v: v < 0),
    _mode(5, "180° rotation", ("id", "r2"), lambda u, v: u + v < 0 or (u + v == 0 and v < 0)),
    # Every on-boundary orbit needs a member in the domain, or rep falls back to a far-side tile:
    # a rotation's domain takes one boundary ray, a reflection's both (they are mirror axes).
    _mode(6, "4-way rotational (90°)", ("id", "r", "r2", "r3"), lambda u, v: u > 0 and v >= 0),
    _mode(
        7,
        "4-way reflective, screen axes",
        ("id", "d", "a", "r2"),
        lambda u, v: u + v >= 0 and v - u <= 0,
    ),
    _mode(8, "4-way reflective, map axes", ("id", "mx", "my", "r2"), lambda u, v: u >= 0 and v >= 0),
    _mode(
        9,
        "8-way (full symmetry)",
        ("id", "r", "r2", "r3", "mx", "my", "d", "a"),
        lambda u, v: u >= 0 and v >= 0 and v <= u,
    ),
)

# --------------------------------------------------------------------------
# Angular modes (6-way / 3-fold). A square lattice has no 3- or 6-fold
# symmetry, so these resample: every rotation is about the map centre in TILE
# space (not on screen), and a destination tile copies one real source tile,
# chosen by a wedge-constrained nearest-neighbour snap (see plan_mirror).
# --------------------------------------------------------------------------

_SQRT3_2 = math.sqrt(3) / 2
# cos/sin of k*60 degrees, tabulated so the exact sub-elements (0 and 180
# degrees) produce exact floats rather than cos(pi)-style round-off.
_COS60 = (1.0, 0.5, -0.5, -1.0, -0.5, 0.5)
_SIN60 = (0.0, _SQRT3_2, _SQRT3_2, 0.0, -_SQRT3_2, -_SQRT3_2)


class AngularElement(NamedTuple):
    """R^sixths . a^reflect on doubled centre-relative (u, v): `a` first
    (the exact left/right screen mirror), then a sixths*60 degree tile-space
    rotation. (0, False), (3, False) and (0, True) are D4's id, r2 and a."""

    sixths: int
    reflect: bool

    def apply(self, u: float, v: float) -> tuple[float, float]:
        if self.reflect:
            u, v = -v, -u
        c, s = _COS60[self.sixths % 6], _SIN60[self.sixths % 6]
        return (c * u - s * v, s * u + c * v)


ANGULAR_IDENTITY = AngularElement(0, False)


def angular_compose(after: AngularElement, before: AngularElement) -> AngularElement:
    """R^a.f^b o R^c.f^d = R^(a + (-1)^b c).f^(b+d): a reflection conjugates
    a rotation into its inverse. Pure integer arithmetic."""
    sign = -1 if after.reflect else 1
    return AngularElement((after.sixths + sign * before.sixths) % 6, after.reflect != before.reflect)


def angular_invert(element: AngularElement) -> AngularElement:
    if element.reflect:
        return element  # every reflection is its own inverse
    return AngularElement(-element.sixths % 6, False)


@dataclass(frozen=True)
class AngularSpec:
    """`wedges` equal wedges about the centre, wedge 0 starting at
    `start_degrees` from the +u ray (counter-clockwise in (u, v)), and
    `elements[k]` the group element carrying wedge 0 onto wedge k."""

    wedges: int
    start_degrees: float
    elements: tuple[AngularElement, ...]

    def sector(self, u: float, v: float) -> int:
        """Half-open angular interval, so a point on a boundary gets one
        deterministic side. The centre itself reads as angle 0."""
        angle = (math.degrees(math.atan2(v, u)) - self.start_degrees) % 360.0
        return int(angle // (360.0 / self.wedges)) % self.wedges

    def bisector(self, radius: float = 1000.0) -> tuple[float, float]:
        """A point on wedge 0's bisector, well clear of every boundary."""
        angle = math.radians(self.start_degrees + 180.0 / self.wedges)
        return (radius * math.cos(angle), radius * math.sin(angle))


def _angular_spec(wedges: int, start_degrees: float, generators: Sequence[AngularElement]) -> AngularSpec:
    """Closes `generators` into a group, then orders it by which wedge each
    element sends wedge 0's bisector to -- derived, never hand-typed."""
    group = {ANGULAR_IDENTITY}
    frontier = list(group)
    while frontier:
        element = frontier.pop()
        for generator in generators:
            product = angular_compose(generator, element)
            if product not in group:
                group.add(product)
                frontier.append(product)
    probe = AngularSpec(wedges, start_degrees, ())
    bu, bv = probe.bisector()
    by_wedge: dict[int, AngularElement] = {}
    for element in group:
        by_wedge.setdefault(probe.sector(*element.apply(bu, bv)), element)
    if len(group) != wedges or sorted(by_wedge) != list(range(wedges)):
        raise AssertionError(f"group of {len(group)} does not act simply on {wedges} wedges")
    return AngularSpec(wedges, start_degrees, tuple(by_wedge[k] for k in range(wedges)))


def _angular_mode(mode_id: int, label: str, spec: AngularSpec) -> MirrorMode:
    bu, bv = spec.bisector()
    labels = _disambiguate(tuple(_classify_sector(*element.apply(bu, bv)) for element in spec.elements))
    return MirrorMode(
        mode_id,
        label,
        (),
        lambda u, v: spec.sector(u, v) == 0,
        labels,
        kind="angular",
        angular=spec,
    )


# C3/C6 wedge boundaries sit at multiples of 120/60 degrees from the v = 0
# ray, which no tile centre of an even-n map lies on. D3's wedges are bounded
# by its three mirror axes, 15/75/135 degrees; only 135 (u + v = 0, `a`'s own
# axis) passes through tile centres, so that one mirror is exact.
ANGULAR_MODES: tuple[MirrorMode, ...] = (
    _angular_mode(10, "3-way rotational (120°)", _angular_spec(3, 0.0, (AngularElement(2, False),))),
    _angular_mode(11, "6-way rotational (60°)", _angular_spec(6, 0.0, (AngularElement(1, False),))),
    _angular_mode(
        12,
        "6-way reflective",
        _angular_spec(6, 15.0, (AngularElement(2, False), AngularElement(0, True))),
    ),
)

MODE_BY_ID: dict[int, MirrorMode] = {mode.mode_id: mode for mode in MODES + ANGULAR_MODES}


def angular_mirror_axes(spec: AngularSpec) -> list[tuple[float, float]]:
    """One direction vector per reflection in the group, along its mirror
    axis: v + e(v) lies on e's axis for any v not perpendicular to it. For
    `a` this is exactly (1, -1), the D4 anti-diagonal."""
    axes = []
    for element in spec.elements:
        if not element.reflect:
            continue
        for v in ((1.0, 0.0), (0.0, 1.0)):
            iu, iv = element.apply(*v)
            du, dv = v[0] + iu, v[1] + iv
            if abs(du) > 1e-9 or abs(dv) > 1e-9:
                axes.append((du, dv))
                break
    return axes


def angular_reduce(spec: AngularSpec, slice_index: int, u: float, v: float) -> tuple[float, float]:
    """The continuous preimage, in doubled coordinates, of the point (u, v)
    when wedge `slice_index` is the source: g = e_j . e_k^-1 carries the
    point's own wedge k onto wedge j. Exactly equivariant before rounding."""
    k = spec.sector(u, v)
    if k == slice_index:
        return (float(u), float(v))
    g = angular_compose(spec.elements[slice_index], angular_invert(spec.elements[k]))
    return g.apply(u, v)


_EXACT_HIT = 1e-9

# How angular_gather() resolved each destination tile.
GATHER_SELF, GATHER_EXACT, GATHER_SNAP, GATHER_WIDEN, GATHER_UNREACHABLE = range(5)


def _tile_centre_coord(w: float, n: int) -> int | None:
    """The tile index whose centre sits at doubled coordinate `w`, or None
    when `w` is not (within float noise) a tile centre."""
    r = round(w)
    if abs(w - r) >= _EXACT_HIT or (r + n - 1) % 2:
        return None
    t = (r + n - 1) // 2
    return t if 0 <= t < n else None


def _self_sourced(spec: AngularSpec, slice_index: int, n: int, x: int, y: int) -> bool:
    """Whether tile (x, y) keeps its own value: in the source wedge, or fixed
    by the (exact) element that would source it."""
    u, v = doubled(x, y, n)
    if spec.sector(u, v) == slice_index:
        return True
    pu, pv = angular_reduce(spec, slice_index, u, v)
    return abs(pu - u) < _EXACT_HIT and abs(pv - v) < _EXACT_HIT


def _angular_source(spec: AngularSpec, slice_index: int, n: int, x: int, y: int) -> tuple[int, int]:
    """(source flat index or -1, GATHER_* kind) for destination tile (x, y)."""
    u, v = doubled(x, y, n)
    if spec.sector(u, v) == slice_index:
        return (y * n + x, GATHER_SELF)
    pu, pv = angular_reduce(spec, slice_index, u, v)
    # Unreachable means the continuous preimage is off the map, i.e. outside
    # [0, n) in unit coordinates, which is [-n, n) doubled.
    if not (-n <= pu < n and -n <= pv < n):
        return (-1, GATHER_UNREACHABLE)
    # Exact hit first: load-bearing, not an optimisation. A tile on `a`'s
    # axis is fixed by `a`, and must source itself even from the far wedge.
    tx, ty = _tile_centre_coord(pu, n), _tile_centre_coord(pv, n)
    if tx is not None and ty is not None and _self_sourced(spec, slice_index, n, tx, ty):
        return (ty * n + tx, GATHER_EXACT)
    # Nearest tile IN THE SOURCE WEDGE: the 2x2 block whose centres bracket
    # the preimage, widened only if none of those four is in the wedge.
    bx, by = math.floor((pu + n - 1) / 2), math.floor((pv + n - 1) / 2)
    for radius in range(1, n + 1):
        best = None
        for cy in range(max(0, by - radius + 1), min(n, by + radius + 1)):
            for cx in range(max(0, bx - radius + 1), min(n, bx + radius + 1)):
                cu, cv = doubled(cx, cy, n)
                if spec.sector(cu, cv) != slice_index:
                    continue
                key = ((cu - pu) ** 2 + (cv - pv) ** 2, cy, cx)
                if best is None or key < best:
                    best = key
        if best is not None:
            return (best[1] * n + best[2], GATHER_SNAP if radius == 1 else GATHER_WIDEN)
    return (-1, GATHER_UNREACHABLE)  # an empty source wedge: nothing to copy


@dataclass(frozen=True)
class AngularGather:
    # Per destination flat index: its source flat index, or -1 if unreachable.
    sources: tuple[int, ...]
    # Per destination flat index: the GATHER_* kind that resolved it.
    kinds: bytes


@lru_cache(maxsize=8)
def angular_gather(mode_id: int, slice_index: int, n: int) -> AngularGather:
    """The whole-map gather table for an angular mode. Depends only on
    (mode, slice, n), never on the map's contents, so it is cached."""
    spec = MODE_BY_ID[mode_id].angular
    if spec is None:
        raise ValueError(f"mode {mode_id} is not an angular mode")
    sources: list[int] = []
    kinds = bytearray()
    for y in range(n):
        for x in range(n):
            src, kind = _angular_source(spec, slice_index, n, x, y)
            sources.append(src)
            kinds.append(kind)
    return AngularGather(tuple(sources), bytes(kinds))


# --------------------------------------------------------------------------
# The core routine.
# --------------------------------------------------------------------------


@dataclass
class MirrorPlan:
    # Flat destination index + new (terrain_id, elevation, layer), already
    # filtered to tiles that actually differ from their current state.
    changes: list[tuple[int, TileState]]
    # {d : source(d) == d} -- derived as a byproduct of the same per-tile
    # loop that builds `changes`, not redefined via preferred_domain: on a
    # degenerate orbit (non-trivial stabiliser -- on-axis tiles, an odd-n
    # map's centre under C4) that would silently disagree with what the
    # gather actually treated as the source.
    source_indices: frozenset[int]
    # (index_a, index_b) flat-index pairs, index_a < index_b, of every
    # 8-connected neighbour pair whose post-mirror elevations differ by more
    # than 1. Empty by construction when do_elevation is False -- nothing
    # about elevation changed, so nothing to flag.
    elevation_violations: list[tuple[int, int]]
    # Angular modes only: destination tiles whose continuous preimage is off
    # the map. Left untouched (terrain and units), counted, never clamped.
    unreachable: frozenset[int] = frozenset()


def plan_mirror(mm, mode_id: int, slice_index: int, do_terrain: bool, do_elevation: bool) -> MirrorPlan:
    """Computes (but does not apply) a whole-map mirror under MODE_BY_ID
    [mode_id], sourced from that mode's slice_index-th group element.

    Everything is computed before any mutation, per the plan's rationale:
    EditHistory.apply() has no try/finally, so a mutator that raises midway
    would leave its stroke snapshot uncleared and wedge every later edit.
    The mutator this function's caller hands to apply() must therefore be a
    bare assignment loop over `changes` that cannot raise -- all the work
    that CAN fail (or merely take a while) happens here instead, including
    the elevation seam check, which runs against a virtual post-mirror
    elevation array rather than mutating mm.terrain and rolling back.
    """
    mode = MODE_BY_ID[mode_id]
    if mode.kind == "angular":
        return _plan_mirror_angular(mm, mode_id, slice_index, do_terrain, do_elevation)
    width, height = mm.map_width, mm.map_height
    n = width  # caller must gate on map_is_square; square is assumed from here on
    terrain = mm.terrain
    group_fns = [TRANSFORMS[name] for name in mode.group]
    source_fn = group_fns[slice_index]
    preferred_domain = mode.preferred_domain

    changes: list[tuple[int, TileState]] = []
    source_indices: set[int] = set()
    # Virtual post-mirror elevation grid for the seam check -- starts as a
    # plain copy of the current elevations and is overwritten in place below
    # only where do_elevation is True, so no tile in mm.terrain is ever
    # mutated by this function.
    new_elevation = [tile.elevation for tile in terrain]

    for y in range(height):
        for x in range(width):
            d_idx = y * width + x
            orbit = {g(x, y, n) for g in group_fns}
            rep = min(
                orbit,
                key=lambda t: (0 if preferred_domain(*doubled(t[0], t[1], n)) else 1, t[1], t[0]),
            )
            src_x, src_y = source_fn(*rep, n)
            if (src_x, src_y) == (x, y):
                source_indices.add(d_idx)

            src_idx = src_y * width + src_x
            src_tile = terrain[src_idx]
            dst_tile = terrain[d_idx]
            old_state = tile_state(dst_tile)

            new_terrain_id = src_tile.terrain_id if do_terrain else old_state[0]
            new_layer = src_tile.layer if do_terrain else old_state[2]
            new_elevation_value = src_tile.elevation if do_elevation else old_state[1]
            if do_elevation:
                new_elevation[d_idx] = new_elevation_value

            new_state = (new_terrain_id, new_elevation_value, new_layer)
            if new_state != old_state:
                changes.append((d_idx, new_state))

    elevation_violations = _elevation_violations(new_elevation, width, height) if do_elevation else []
    return MirrorPlan(changes, frozenset(source_indices), elevation_violations)


def _plan_mirror_angular(mm, mode_id: int, slice_index: int, do_terrain: bool, do_elevation: bool) -> MirrorPlan:
    """plan_mirror() for an angular mode: gather through angular_gather().

    The load-bearing property is that the snap is CONSTRAINED TO THE SOURCE
    WEDGE (the counterpart of `rep` orbit-constancy in the D4 path): every
    source is a tile this same operation leaves untouched, so the source wedge
    survives byte-for-byte and a second run with the same mode and slice is
    exactly a no-op. An unconstrained nearest neighbour would read tiles this
    run rewrites. All three fields come from one real tile, never a blend.
    """
    n = mm.map_width
    terrain = mm.terrain
    gather = angular_gather(mode_id, slice_index, n)
    changes: list[tuple[int, TileState]] = []
    source_indices: set[int] = set()
    unreachable: set[int] = set()
    new_elevation = [tile.elevation for tile in terrain]
    for d_idx, src_idx in enumerate(gather.sources):
        if src_idx < 0:
            unreachable.add(d_idx)
            continue
        if src_idx == d_idx:
            source_indices.add(d_idx)
            continue
        src_tile = terrain[src_idx]
        old_state = tile_state(terrain[d_idx])
        new_elevation_value = src_tile.elevation if do_elevation else old_state[1]
        if do_elevation:
            new_elevation[d_idx] = new_elevation_value
        new_state = (
            src_tile.terrain_id if do_terrain else old_state[0],
            new_elevation_value,
            src_tile.layer if do_terrain else old_state[2],
        )
        if new_state != old_state:
            changes.append((d_idx, new_state))
    # Nearest-neighbour can drop a row of a legal staircase, so no angular
    # mode is safe by construction: the sweep always runs.
    elevation_violations = _elevation_violations(new_elevation, n, n) if do_elevation else []
    return MirrorPlan(changes, frozenset(source_indices), elevation_violations, frozenset(unreachable))


def _elevation_violations(new_elevation: list[int], width: int, height: int) -> list[tuple[int, int]]:
    """Every 8-connected neighbour pair of the virtual post-mirror grid whose
    elevations differ by more than 1, as (index_a, index_b), a < b."""
    elevation_violations: list[tuple[int, int]] = []
    for y in range(height):
        for x in range(width):
            idx = y * width + x
            elevation = new_elevation[idx]
            for dy, dx in itertools.product(range(-1, 2), repeat=2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                n_idx = ny * width + nx
                if n_idx <= idx:
                    continue  # the pair (n_idx, idx) already visited this pair from its own side
                if abs(elevation - new_elevation[n_idx]) > 1:
                    elevation_violations.append((idx, n_idx))
    return elevation_violations


# --------------------------------------------------------------------------
# Stage 2: units.
#
# Imports render (Qt-free, numpy only) for the footprint geometry -- span
# parity and the diagonal gates' sparse tile sets live there, and a second
# copy here would be a silent drift source. The module's own "no PyQt5, no
# AoE2ScenarioParser" rule is unaffected; units are duck-typed here too.
# --------------------------------------------------------------------------


# Continuous counterparts of TRANSFORMS, acting on a unit's float position
# rather than on a tile index: a tile t spans [t, t+1), so the reflection that
# sends tile t to tile n-1-t sends coordinate X to n-X. Every element is the
# same permutation of the lattice either way -- only the "-1" differs, and it
# is the tile-index convention, not part of the geometry.
POSITION_TRANSFORMS: dict[str, Callable[[float, float, int], tuple[float, float]]] = {
    "id": lambda x, y, n: (x, y),
    "r": lambda x, y, n: (n - y, x),
    "r2": lambda x, y, n: (n - x, n - y),
    "r3": lambda x, y, n: (y, n - x),
    "mx": lambda x, y, n: (n - x, y),
    "my": lambda x, y, n: (x, n - y),
    "d": lambda x, y, n: (y, x),
    "a": lambda x, y, n: (n - y, n - x),
}

# The four elements that exchange the x and y axes. A non-square footprint, or a
# square wooden bridge's run axis, cannot be expressed under one of these unless a sibling
# const carries the swapped shape (gates, object_orientation's groups), and a wall's
# stored run-direction index has to swap with them -- Resolution 1's "axis-swapping class".
AXIS_SWAPPING = frozenset({"r", "r3", "d", "a"})

# Wall variant indices, from unit_sprites.wall_variant_from_neighbours8: 0 is
# a run along +-x, 1 along +-y, 3 and 4 the two diagonal runs (NW-SE and
# NE-SW), and 2 (tower/corner/junction/end) is fixed by every element. A D4
# element permutes them through wall_index_image(). An angular element only
# swaps 0 and 1, by nearest axis, and leaves 3 and 4 verbatim.
_WALL_AXIS_SWAP = {0.0: 1.0, 1.0: 0.0}
_WALL_ANGLE_COUNT = 5


@lru_cache(maxsize=1)
def _element_names() -> dict[tuple[tuple[int, int], ...], str]:
    """Lookup from an element's action on a fixed probe lattice to its name,
    so composition and inversion are derived from TRANSFORMS themselves rather
    than from a second hand-typed multiplication table."""
    probes = [(0, 0), (1, 0), (0, 1), (2, 1)]
    return {tuple(fn(x, y, 5) for x, y in probes): name for name, fn in TRANSFORMS.items()}


def compose(after: str, before: str) -> str:
    """The single D4 element equal to `after` applied to `before`'s result."""
    probes = [(0, 0), (1, 0), (0, 1), (2, 1)]
    signature = tuple(TRANSFORMS[after](*TRANSFORMS[before](x, y, 5), 5) for x, y in probes)
    return _element_names()[signature]


def invert(name: str) -> str:
    """`name`'s inverse in D4 -- every reflection is its own, the rotations pair up."""
    return next(other for other in TRANSFORMS if compose(name, other) == "id")


# A gate's four orientations by RUN DIRECTION, in gate_orientation's own cycle
# order (A, C, B, D = 0, 45, 90, 135 degrees in tile space). Direction is mod
# 180 degrees -- a gate runs along a line, it does not point along it.
_RUN_DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1))


Element = str | AngularElement  # a D4 name, or an angular (sixths, reflect)


def _linear_part(name: Element) -> Callable[[int, int], tuple[int, int]]:
    """`name`'s action on a direction vector: the transform minus its own
    translation, measured from TRANSFORMS rather than hand-typed. An angular
    element is already linear about the centre, so it is its own (float)
    linear part."""
    if isinstance(name, AngularElement):
        return name.apply
    fn = TRANSFORMS[name]
    n = 16
    ox, oy = fn(0, 0, n)

    def apply(dx: int, dy: int) -> tuple[int, int]:
        x, y = fn(dx, dy, n)
        return (x - ox, y - oy)

    return apply


@cache
def gate_orientation_map(name: str) -> tuple[int, ...]:
    """Where `name` sends each gate orientation index (0 ne, 1 e, 2 se, 3 n).

    Derived from TRANSFORMS' own linear action on the four run directions, so
    it cannot drift from the transforms the positions use. Reflections come
    out as transpositions rather than cyclic shifts, which is why
    gate_orientation.cycle_const() cannot express them.

    An angular element sends each run direction 15 degrees from exactly one
    of the four (no ties), so it snaps to the nearest one, mod 180.
    """
    linear = _linear_part(name)
    if isinstance(name, AngularElement):
        return tuple(_nearest_run_direction(*linear(dx, dy)) for dx, dy in _RUN_DIRECTIONS)
    mapped = []
    for dx, dy in _RUN_DIRECTIONS:
        vx, vy = linear(dx, dy)
        if (vx, vy) not in _RUN_DIRECTIONS:
            vx, vy = -vx, -vy  # same line, opposite sense
        mapped.append(_RUN_DIRECTIONS.index((vx, vy)))
    return tuple(mapped)


def _nearest_run_direction(vx: float, vy: float) -> int:
    """Index of the _RUN_DIRECTIONS line nearest the direction (vx, vy),
    mod 180 degrees. Raises on a tie, which no angular element produces."""
    angle = math.degrees(math.atan2(vy, vx)) % 180.0
    gaps = []
    for index, (dx, dy) in enumerate(_RUN_DIRECTIONS):
        diff = abs(angle - math.degrees(math.atan2(dy, dx)) % 180.0)
        gaps.append((min(diff, 180.0 - diff), index))
    gaps.sort()
    if gaps[1][0] - gaps[0][0] < 1e-6:
        raise ValueError(f"direction ({vx}, {vy}) is equidistant from two gate orientations")
    return gaps[0][1]


def swaps_axes(name: Element) -> bool:
    """Whether `name` carries the x axis nearer the y axis: D4's
    AXIS_SWAPPING class, or for an angular element the nearest-axis reading
    of its own linear action on (1, 0)."""
    if not isinstance(name, AngularElement):
        return name in AXIS_SWAPPING
    vx, vy = name.apply(1.0, 0.0)
    return abs(vy) > abs(vx)


_FACING_SNAP = 1e-9


def facing_image(theta: float, name: Element, angle_count: int | None = None) -> float:
    """Where `name` sends a facing angle, wrapped into [0, 2*pi).

    The stored angle is tile-space: (cos theta, sin theta) is the facing. The
    2x2 matrix is TRANSFORMS' own linear part on the basis vectors (or an
    angular element's own matrix), so the result cannot drift from the
    positions. A result within 1e-9 of one of
    `angle_count`'s grid steps snaps onto it exactly; there is no frame
    rounding otherwise, since rendering already picks the nearest frame.
    """
    linear = _linear_part(name)
    (ax, ay), (bx, by) = linear(1, 0), linear(0, 1)
    cx, sy = math.cos(theta), math.sin(theta)
    turn = 2 * math.pi
    result = math.atan2(ay * cx + by * sy, ax * cx + bx * sy) % turn
    if angle_count is not None and angle_count > 0:
        step = turn / angle_count
        k = math.floor(result / step + 0.5)
        if abs(result - k * step) <= _FACING_SNAP:
            result = (k % angle_count) * step
    if turn - result <= _FACING_SNAP or result >= turn:
        result = 0.0  # a tiny negative wraps to tau under %, which is off [0, 2*pi)
    return result


def reorient_gate_const(unit_const: int, name: Element) -> int:
    """The orientation sibling a gate becomes under element `name`.

    Raises for a non-gate, matching gate_orientation.cycle_const()'s
    loud-refusal contract. The six 1x1 corner groups pass through verbatim:
    all four of their siblings share one graphic and a 1x1 footprint is
    invariant under every element, so remapping would churn the stored const
    for no visual effect. A corner piece carried with its gate takes
    corner_piece() of the gate's image instead (region_transform.unit_images()' `gate`, TASK-532,
    and plan_mirror_units(), TASK-589).
    """
    siblings = gate_orientation.orientation_siblings(unit_const)
    if siblings is None:
        raise ValueError(f"unit_const {unit_const} is not a gate: it has no orientation siblings")
    if all(tile_span(c, render_units.NON_BUILDING_SPAN) == (1, 1) for c in siblings):
        return unit_const
    return siblings[gate_orientation_map(name)[siblings.index(unit_const)]]


def reorient_object_const(unit_const: int, name: Element) -> int:
    """The sibling an object (bridge, 1x1 wooden bridge, chain, longhouse, blocker)
    becomes under element `name` (object_orientation.py, TASK-329).

    The axis flips iff swaps_axes(name). In a group with two ends (the
    bridges), the end is the one whose top-ward vector the image of this
    piece's own top-ward vector points along: exact for D4, nearest for an
    angular element. Raises for a const with no siblings, and on a tie, which
    the axis choice rules out.
    """
    axis, end = object_orientation.group_state(unit_const)
    new_axis = 1 - axis if swaps_axes(name) else axis
    if end is None:
        return object_orientation.sibling(unit_const, new_axis, None)
    tx, ty = object_orientation.TOP_WARD[axis]
    vx, vy = _linear_part(name)(tx, ty) if end == 0 else _linear_part(name)(-tx, -ty)
    ux, uy = object_orientation.TOP_WARD[new_axis]
    along = vx * ux + vy * uy
    if abs(along) < 1e-9:
        raise ValueError(f"unit_const {unit_const}'s run under {name} is equidistant from both ends")
    return object_orientation.sibling(unit_const, new_axis, 0 if along > 0 else 1)


def frame_turns(unit_const: int) -> bool:
    """Whether a turn remaps this const's frame: a measured DE bridge piece,
    square (its const never changes, TASK-722) or with its sibling (a data
    mod that changed only its partner's art leaves it alone, kept as a
    non-square span)."""
    if not bridge_piece_frames.covers(unit_const):
        return False
    if bridge_piece_frames.is_square_piece(unit_const):
        span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
        return span_x == span_y  # a data mod that reshaped its footprint leaves it alone
    return object_orientation.has_siblings(unit_const)


def reorient_piece_frame(unit_const: int, rotation, name: Element):
    """A DE bridge piece's rotation frame under element `name`, on the const
    image_const() gives it (bridge_piece_frames.py, TASK-705, TASK-722): an
    end by the nearest image of its inward vector, a rail by its edge's, an
    axial frame on the other axis iff the element swaps axes, a cosmetic
    frame by its kind. The
    stored value comes back verbatim when neither the frame nor the const
    changes, else the new frame as a literal integer. Raises for a const with
    no measured row."""
    count = unit_variant.variant_count_for(unit_const)
    frame = unit_variant.variant_of(float(rotation), unit_rotation.angle_count_for(unit_const), count)
    new_const = image_const(unit_const, name)
    new_frame = bridge_piece_frames.image_frame(unit_const, frame, new_const, _linear_part(name))
    if new_frame == frame and new_const == unit_const:
        return rotation
    return float(new_frame)


def reorient_cliff(unit_const: int, rotation, name: Element) -> tuple[int, int] | None:
    """(const, frame) of a cliff's footprint-true image under D4 `name` or
    its angular equals (cliff_mirror.py, TASK-045), or None where it has none
    and is copied unchanged. Raises for a non-cliff or another angular element."""
    name = _D4_EQUIVALENT.get(name, name) if isinstance(name, AngularElement) else name
    if name not in TRANSFORMS:
        raise ValueError(f"no cliff image under {name}: cliff arms are tile-cardinal")
    linear = _linear_part(name)
    cardinals = tuple((d, linear(*d)) for d in cliff_mirror.CARDINALS)
    return cliff_mirror.image(unit_const, rotation, cardinals, name in AXIS_SWAPPING)


def image_const(unit_const: int, name: Element) -> int:
    """The const of `unit_const`'s image under `name`: a gate's or an
    object's orientation sibling, else the const itself."""
    if gate_orientation.is_gate(unit_const):
        return reorient_gate_const(unit_const, name)
    if object_orientation.has_siblings(unit_const):
        return reorient_object_const(unit_const, name)
    return unit_const


# What plan_mirror_units() does with an image that lands on a source unit:
# refuse the whole mirror (the default), leave that copy out, or place it.
OVERLAPS_REFUSE = "refuse"
OVERLAPS_SKIP = "skip"
OVERLAPS_PLACE = "place"
OVERLAP_POLICIES = (OVERLAPS_REFUSE, OVERLAPS_SKIP, OVERLAPS_PLACE)


@dataclass(frozen=True)
class UnitImage:
    """One unit to create: a source unit's image under `element`."""
    source: object
    element: Element
    player: int
    unit_const: int
    x: float
    y: float
    rotation: float
    # A reshaped cliff's frame (reorient_cliff()); None keeps the source's.
    initial_animation_frame: int | None = None


@dataclass
class UnitMirrorPlan:
    # New units to add, in emit order, and the destination-slice units to
    # remove first. Both empty when the map is already symmetric.
    images: list[UnitImage]
    removals: list[object]
    # Refusal lists. A non-empty garrisoned_blockers always means "do not
    # apply"; straddling does only under OVERLAPS_REFUSE (see `blocked`). The
    # caller reports them rather than repairing, exactly as Stage 1's
    # elevation seam check does, since every repair would break the symmetry
    # that was asked for.
    garrisoned_blockers: list[object]
    straddling: list[object]
    # Report-only: a source unit with no turned form under an axis-swapping
    # element (a non-square footprint, or a 2x2 wooden bridge's run axis), because
    # no const carries the swapped shape. Its image keeps the original orientation.
    # Gates and the object_orientation groups CAN (each orientation is its
    # own const), so they are reoriented rather than listed here, and so are
    # cliffs under a D4 element (reoriented or cliffs_unmapped, TASK-045).
    unsquare_spans: list[object]
    # Report-only: gates whose image carries a different orientation const
    # than its source (Stage 2b).
    gates: list[object]
    # Report-only, angular modes: one entry per skipped image, as (source,
    # element). A D4 element is a lattice bijection, so its images are on-map
    # by construction; a rotation is not, and an image can leave the square,
    # land on a tile the terrain half leaves untouched (unreachable), or
    # overlap a unit kept there.
    off_map: list[tuple[object, Element]] = field(default_factory=list)
    # Report-only: every image withheld because its footprint lands on a
    # source unit's, one per image, under every policy. OVERLAPS_PLACE also
    # appends them to `images`, after everything else.
    overlapping: list[UnitImage] = field(default_factory=list)
    # The overlap policy the plan was built with (OVERLAP_POLICIES).
    overlaps: str = OVERLAPS_REFUSE
    # Report-only: what the refusal names, as (unit, tile), once per unit. Of
    # an image and the source unit it lands on, the one whose footprint spills
    # out of the source slice, with its first tile out there; if neither does
    # (a unit straddling a modes 1/2 axis row), the unit landed on and the
    # first shared tile. A tree landing on a spilling building names the building.
    overlap_blockers: list[tuple[object, tuple[int, int]]] = field(default_factory=list)
    # Report-only: non-gate units (bridges, chain, longhouse, blockers) whose
    # image carries another orientation const than its source (TASK-329), and
    # cliffs whose image carries another const or frame (TASK-045).
    reoriented: list[object] = field(default_factory=list)
    # Report-only: cliffs with no shape image under a D4 element
    # (reorient_cliff() None), copied with their own const and frame.
    cliffs_unmapped: list[object] = field(default_factory=list)

    @property
    def overlap_blocked(self) -> bool:
        """Whether the straddlers alone refuse the plan: only under OVERLAPS_REFUSE."""
        return bool(self.straddling) and self.overlaps == OVERLAPS_REFUSE

    @property
    def blocked(self) -> bool:
        return bool(self.garrisoned_blockers) or self.overlap_blocked


def _key(x: float, y: float) -> tuple[int, int]:
    """Position identity for orbit dedup. Rounded rather than compared raw:
    positions are float32-derived, and an on-axis unit's image must land on
    itself exactly."""
    return (round(x * 1e6), round(y * 1e6))


def _image_position(
    unit_const: int, x: float, y: float, n: int, element: Element, new_const: int | None = None
) -> tuple[float, float]:
    """Where `element` sends a unit at (x, y).

    A span-1x1 unit transforms continuously, keeping its arbitrary sub-tile
    position. Anything larger is a building, whose anchor is derived from the
    reflected footprint's own low corner instead -- the same span_low_corner/
    span_anchor round trip UnitEditModel.set_unit_const() uses, and the only
    correct treatment of the diagonal gates' sparse footprints.

    `new_const` is the reoriented gate or object sibling (Stage 2b,
    image_const()), whose span is the one the anchor has to satisfy: a gate's
    ne is (4, 1) and se is (1, 4), a bridge's `a` (2, 3) and `b` (3, 2), so reusing
    the source's span would leave the image half a footprint off its tiles.

    An angular element that coincides with a D4 element (id, r2, a) takes
    that element's exact path. Any other rotates the point continuously about
    the map centre, with no 1x1 boundary snap-back (the terrain under it was
    gathered by a snap that need not agree), and a building rotates its
    footprint CENTRE and re-anchors the same axis-aligned span around it:
    AoE2 has no rotated footprint, so the image is the closest placeable one.
    Images are never checked against each other, so two may overlap (accepted, docs/WRITE_RULES.md).
    """
    if isinstance(element, AngularElement):
        if element in _D4_EQUIVALENT:
            element = _D4_EQUIVALENT[element]
        else:
            return _angular_image_position(unit_const, x, y, n, element, new_const)
    span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
    if span_x == 1 and span_y == 1:
        image_x, image_y = POSITION_TRANSFORMS[element](x, y, n)
        # A tile spans [t, t+1), so a coordinate sitting exactly ON a tile
        # boundary (2.5% of 1x1 corpus placements) reflects onto the far
        # boundary, which int() reads as the NEXT tile along. Snapping it back
        # is what keeps the image's tile the reflection of the source's --
        # without it a mirrored forest sits one tile off its own terrain, and
        # mirroring twice drifts.
        tile_x, tile_y = TRANSFORMS[element](int(x), int(y), n)
        return (
            image_x - 1.0 if int(image_x) != tile_x else image_x,
            image_y - 1.0 if int(image_y) != tile_y else image_y,
        )
    fn = TRANSFORMS[element]
    low_x = render_units._span_start(x, span_x)
    low_y = render_units._span_start(y, span_y)
    corners = [fn(low_x, low_y, n), fn(low_x + span_x - 1, low_y + span_y - 1, n)]
    target_span = tile_span(unit_const if new_const is None else new_const, render_units.NON_BUILDING_SPAN)
    return render_units.span_anchor(
        min(c[0] for c in corners), min(c[1] for c in corners), *target_span
    )


# The angular elements that ARE D4 elements, so their unit images reuse the
# exact lattice path (the terrain half is exact for them too).
_D4_EQUIVALENT: dict[AngularElement, str] = {
    AngularElement(0, False): "id",
    AngularElement(3, False): "r2",
    AngularElement(0, True): "a",
}


def _rotate_point(x: float, y: float, n: int, element: AngularElement) -> tuple[float, float]:
    """`element` on a continuous position, about the map centre (n/2, n/2)."""
    u, v = element.apply(2 * x - n, 2 * y - n)
    return ((u + n) / 2, (v + n) / 2)


def _angular_image_position(
    unit_const: int, x: float, y: float, n: int, element: AngularElement, new_const: int | None
) -> tuple[float, float]:
    span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
    if span_x == 1 and span_y == 1:
        return _rotate_point(x, y, n, element)
    centre_x = render_units._span_start(x, span_x) + span_x / 2
    centre_y = render_units._span_start(y, span_y) + span_y / 2
    image_x, image_y = _rotate_point(centre_x, centre_y, n, element)
    target_x, target_y = tile_span(unit_const if new_const is None else new_const, render_units.NON_BUILDING_SPAN)
    return render_units.span_anchor(
        math.floor(image_x - target_x / 2 + 0.5), math.floor(image_y - target_y / 2 + 0.5), target_x, target_y
    )


def _image_on_map(unit_const: int, x: float, y: float, n: int) -> bool:
    """Whether a unit of `unit_const` at (x, y) has its whole footprint rect
    on the n x n map."""
    span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
    if span_x == 1 and span_y == 1:
        return 0 <= x < n and 0 <= y < n
    low_x, low_y = render_units._span_start(x, span_x), render_units._span_start(y, span_y)
    return 0 <= low_x <= n - span_x and 0 <= low_y <= n - span_y


@cache
def _wall_index_table(name: str) -> dict[int, int]:
    """Where D4 element `name` sends each wall index: every 8-neighbour mask
    pushed through the element's linear part, read before and after by
    wall_variant_from_neighbours8(). Derived, not hand-typed, and it raises if
    two masks of one index disagree about its image."""
    linear = _linear_part(name)
    bit_at = {(dx, dy): bit for dx, dy, bit in unit_sprites.NEIGHBOUR_OFFSETS}
    table: dict[int, int] = {}
    for mask in range(1, 256):
        index = unit_sprites.wall_variant_from_neighbours8(mask)
        image_mask = 0
        for dx, dy, bit in unit_sprites.NEIGHBOUR_OFFSETS:
            if mask & bit:
                image_mask |= bit_at[linear(dx, dy)]
        image = unit_sprites.wall_variant_from_neighbours8(image_mask)
        if table.setdefault(index, image) != image:
            raise ValueError(f"wall index {index} has no single image under {name}")
    return table


def wall_index_image(index: float, element: str) -> float:
    """Where D4 `element` sends a wall's literal shape index (0..4). The axis
    runs 0 and 1 swap under the axis-swapping four, and the diagonal runs 3
    and 4 swap under r, r3, mx and my. Index 2 and anything that is not a
    whole index in 0..4 come back unchanged."""
    if index not in (0.0, 1.0, 2.0, 3.0, 4.0):
        return index
    return float(_wall_index_table(element).get(int(index), int(index)))


def walls_are_radian(units) -> bool:
    """Whether `units` encode their wall shapes as radians rather than literal
    indices (unit_sprites.file_is_radian() over the wall consts only)."""
    rotations = [float(u.rotation) for u in units if unit_sprites.rotation_variant_eligible(u.unit_const)]
    return unit_sprites.file_is_radian(rotations, _WALL_ANGLE_COUNT)


def unit_image(unit, x: float, y: float, element: Element, n: int, file_radian: bool):
    """(const, x, y, rotation) of `unit`'s image under `element` on an n x n
    lattice, with the position passed in (a RegionUnit stores dx/dy). The
    gate or object sibling first (image_const()), then the position from that
    sibling's own span, then the rotation: plan_mirror_units()' own order."""
    new_const = image_const(unit.unit_const, element)
    image_x, image_y = _image_position(unit.unit_const, x, y, n, element, new_const)
    return new_const, image_x, image_y, _image_rotation(unit, element, file_radian)


def _image_rotation(unit, element: Element, file_radian: bool) -> float:
    """An ANGLE const's facing goes through facing_image(); a DE bridge
    piece's frame through reorient_piece_frame(); a wall's stored
    shape index goes through wall_index_image() under a D4 element, in a file
    that encodes it as a literal index; every other rotation passes through
    verbatim. Under an angular element only the axis runs swap, by nearest
    axis (swaps_axes): a 60 or 120 degree turn lands nearer the other axis,
    180 does not.

    ANGLE is decided by the const alone (unit_rotation.rotation_is_angle, the
    predicate Rotate uses), never by the player id, so GAIA's variant-index
    consts stay verbatim. An on-axis unit whose image lands on itself is never
    emitted (plan_mirror_units' dedup), so it keeps its own facing, which
    cannot be symmetric with itself: accepted, not a bug.

    In a radian-encoded file a wall's stored value carries no shape information
    (measured: mask 1100 splits 142/101/79/85/82 across the five indices), and
    both DEscape and the game derive the shape from connectivity there, so
    there is nothing meaningful to permute.
    """
    rotation = float(unit.rotation)
    if unit_rotation.rotation_is_angle(unit.unit_const):
        return facing_image(rotation, element, unit_rotation.angle_count_for(unit.unit_const))
    if frame_turns(unit.unit_const):
        return reorient_piece_frame(unit.unit_const, rotation, element)
    if file_radian or not unit_sprites.rotation_variant_eligible(unit.unit_const):
        return rotation
    index = float(unit_sprites.variant_index(rotation, _WALL_ANGLE_COUNT))
    if isinstance(element, AngularElement):
        return _WALL_AXIS_SWAP.get(index, rotation) if swaps_axes(element) else rotation
    image = wall_index_image(index, element)
    return rotation if image == index else image


def _rotated_owner(player: int, player_ids: Sequence[int], steps: int) -> int:
    """`player` advanced `steps` positions along the scenario's own defined
    player list. GAIA (0) is fixed, and so is any owner outside that list --
    rotating one would invent a player the file does not define."""
    if steps == 0 or player == 0 or player not in player_ids:
        return player
    return player_ids[(player_ids.index(player) + steps) % len(player_ids)]


def _paired_pieces(units_by_player: Sequence[Sequence], width: int, height: int) -> dict[int, tuple[object, object]]:
    """{id(piece): (piece, gate)} for each on-map gate corner piece paired
    with its gate in the same owner list (placement_rules.corner_pairs())."""
    found: dict[int, tuple[object, object]] = {}
    for units in units_by_player:
        if all(gate_orientation.corner_piece(u.unit_const) is None for u in units):
            continue  # no A/B gate here, so nothing to build rows for
        on_map = [u for u in units if 0 <= int(u.x) < width and 0 <= int(u.y) < height]
        pairs = placement_rules.corner_pairs([(u.unit_const, u.x, u.y) for u in on_map])
        found.update((id(on_map[piece]), (on_map[piece], on_map[gate])) for piece, gate in pairs.items())
    return found


def _piece_image_position(piece, gate_image: UnitImage, n: int) -> tuple[float, float]:
    """A paired corner piece's image point beside `gate_image`: its own exact
    image under a D4 element, else the gate image's end tile nearer the
    piece's rotated point, at the piece's own sub-tile offset (TASK-589).
    The D4 point stays on the image's end tile only for a gate anchored on
    its span grid, as every corpus gate is; an off-grid gate's image is
    snapped, and its pieces can fall outside it, as before TASK-589."""
    element = gate_image.element
    if not isinstance(element, AngularElement) or element in _D4_EQUIVALENT:
        return _image_position(piece.unit_const, piece.x, piece.y, n, element)
    rx, ry = _rotate_point(piece.x, piece.y, n, element)
    ends = placement_rules.end_tiles(gate_image.unit_const, gate_image.x, gate_image.y)
    tx, ty = min(ends, key=lambda t: (t[0] + 0.5 - rx) ** 2 + (t[1] + 0.5 - ry) ** 2)
    return tx + piece.x % 1, ty + piece.y % 1


def plan_mirror_units(
    mm,
    mode_id: int,
    slice_index: int,
    units_by_player: Sequence[Sequence],
    source_indices: frozenset[int],
    player_ids: Sequence[int] = (),
    ownership_steps: int = 0,
    referencing: Callable[[object], Sequence] | None = None,
    unreachable: frozenset[int] = frozenset(),
    overlaps: str = OVERLAPS_REFUSE,
) -> UnitMirrorPlan:
    """Computes (but does not apply) the unit half of a mirror.

    `source_indices` is plan_mirror()'s own output, passed in rather than
    recomputed: the two halves must agree about which tiles are the source,
    and a second derivation could disagree on a degenerate orbit.

    A unit belongs to the source slice by its ANCHOR tile ((int(x), int(y))),
    matching region_clipboard's convention -- a footprint-based test would let
    one building belong to two slices at once, which makes "one unit, one
    orbit" ill-defined. A building anchored just outside the slice whose
    footprint spills in is caught by the straddle sweep instead. The one
    exception is a gate's paired corner piece (TASK-589): it takes its gate's
    class, so a source-slice piece of a removed gate is removed and a
    destination-slice piece of a source gate is kept, and it gets an image,
    corner_piece() of the gate image's const, exactly where its gate gets
    one, never judged by the straddle or landing checks on its own.

    Every unit outside the source slice is removed and re-created from the
    source, so the destination slices end up an exact copy rather than a
    merge. `referencing` is UnitEditModel.referencing: a removal it refuses
    (a garrisoned unit) is reported, never forced.

    `unreachable` is plan_mirror()'s own (angular modes): a unit anchored on
    one of those tiles is neither a source nor removed, since nothing would
    arrive to replace it, and no image may land on or over one.

    `overlaps` (OVERLAP_POLICIES) decides what an image landing on a source
    unit does. Every policy records it in `overlapping` and its source in
    `straddling`; OVERLAPS_REFUSE blocks the plan, OVERLAPS_SKIP leaves the
    copy out, OVERLAPS_PLACE adds it to `images` after the emit loop. It
    never touches `garrisoned_blockers`, and plan_mirror()'s elevation check
    has no such parameter at all.

    Passable eye candy (unit_kind.passable_eye_candy_consts(): grass, plants,
    flowers) has no collision, so it takes no part in the straddle check:
    its image lands anywhere, and nothing landing on it counts (TASK-042).
    """
    if overlaps not in OVERLAP_POLICIES:
        raise ValueError(f"unknown overlap policy {overlaps!r}: expected one of {OVERLAP_POLICIES}")
    mode = MODE_BY_ID[mode_id]
    n = mm.map_width
    width, height = mm.map_width, mm.map_height
    angular = mode.angular
    # The element that carries a SOURCE unit onto each destination slice:
    # destination slice h is sourced through h . source^-1, which is the whole
    # group again but re-indexed, so the identity sits at elements[slice_index]
    # and slice h is (h - slice_index) slices along from the source.
    elements: list[Element]
    if angular is not None:
        inverse = angular_invert(angular.elements[slice_index])
        elements = [angular_compose(h, inverse) for h in angular.elements]
    else:
        inverse_source = invert(mode.group[slice_index])
        elements = [compose(h, inverse_source) for h in mode.group]

    sources: list[object] = []
    removals: list[object] = []
    kept: list[object] = []
    paired = _paired_pieces(units_by_player, width, height)
    class_of: dict[int, list[object]] = {}
    for units in units_by_player:
        for unit in units:
            tx, ty = int(unit.x), int(unit.y)
            if not (0 <= tx < width and 0 <= ty < height) or id(unit) in paired:
                continue  # already off-map (nothing to place), or a corner piece classed with its gate below
            index = ty * width + tx
            if index in unreachable:
                target = kept
            else:
                target = sources if index in source_indices else removals
            target.append(unit)
            class_of[id(unit)] = target
    for piece, gate in paired.values():
        class_of[id(gate)].append(piece)
    passable = unit_kind.passable_eye_candy_consts()
    kept_tiles: set[tuple[int, int]] = set()
    for unit in kept:
        if unit.unit_const not in passable:
            kept_tiles.update(render_units.unit_occupied_tiles(unit, width, height) or ())

    garrisoned_blockers = []
    if referencing is not None:
        kept = {id(unit) for unit in sources}
        garrisoned_blockers.extend(
            unit for unit in removals if any(id(other) in kept for other in referencing(unit))
        )

    file_radian = walls_are_radian(unit for units in units_by_player for unit in units)

    def spot(const: int, player: int, x: float, y: float) -> tuple[int, int, int, int]:
        # Millitile, not _key(): a saved copy's position went through float32.
        return const, player, round(x * 1000), round(y * 1000)

    # A passable copy landing where a same-kind source already stands is that source: re-mirroring must not stack it.
    passable_spots = {spot(u.unit_const, u.player, u.x, u.y) for u in sources if u.unit_const in passable}
    source_owners: dict[tuple[int, int], list[object]] = {}
    for unit in sources:
        if unit.unit_const not in passable and id(unit) not in paired:
            for tile in render_units.unit_occupied_tiles(unit, width, height) or ():
                source_owners.setdefault(tile, []).append(unit)

    spills: dict[int, list[tuple[int, int]]] = {}

    def spilled_tiles(unit) -> list[tuple[int, int]]:
        # A source unit's footprint tiles outside the source slice, sorted.
        if id(unit) not in spills:
            footprint = render_units.unit_occupied_tiles(unit, width, height) or ()
            spills[id(unit)] = sorted(t for t in footprint if t[1] * width + t[0] not in source_indices)
        return spills[id(unit)]

    blockers: dict[int, tuple[object, tuple[int, int]]] = {}

    def blame(mover, landed_on, tile: tuple[int, int]) -> None:
        # Whichever of the two spills out of the slice is in the way, the unit landed on first (TASK-043).
        for culprit in (landed_on, mover):
            if spilled_tiles(culprit):
                blockers.setdefault(id(culprit), (culprit, spilled_tiles(culprit)[0]))
                return
        blockers.setdefault(id(landed_on), (landed_on, tile))

    def image_of(unit, index: int, element: Element, new_const: int, x: float, y: float, frame=None) -> UnitImage:
        # The one place an image is built, so a placed overlap and a normal copy cannot drift.
        steps = (index - slice_index) % len(elements) * ownership_steps
        return UnitImage(
            source=unit,
            element=element,
            player=_rotated_owner(unit.player, player_ids, steps),
            unit_const=new_const,
            x=x,
            y=y,
            rotation=_image_rotation(unit, element, file_radian) if frame is None else float(frame),
            initial_animation_frame=frame,
        )

    images: list[UnitImage] = []
    straddling: list[object] = []
    overlapping: list[UnitImage] = []
    unsquare_spans: list[object] = []
    gates: list[object] = []
    reoriented: list[object] = []
    off_map: list[tuple[object, Element]] = []
    cliffs_unmapped: list[object] = []
    cliff_consts = unit_sprites.cliff_consts()
    piece_gates = {id(gate) for _piece, gate in paired.values()}
    gate_images: dict[int, list[tuple[list[UnitImage], int, UnitImage]]] = {}

    def emit(target: list[UnitImage], unit, index: int, element: Element, new_const: int, x, y, frame=None) -> None:
        image = image_of(unit, index, element, new_const, x, y, frame)
        target.append(image)
        if id(unit) in piece_gates:
            gate_images.setdefault(id(unit), []).append((target, index, image))

    for unit in sources:
        if id(unit) in paired:
            continue  # imaged with its gate, after this loop
        span_x, span_y = tile_span(unit.unit_const, render_units.NON_BUILDING_SPAN)
        is_gate = gate_orientation.is_gate(unit.unit_const)
        has_siblings = is_gate or object_orientation.has_siblings(unit.unit_const)
        # Images are re-anchored on whole tiles, so an off-parity building's
        # image onto its own footprint matches its canonical anchor, not its raw one.
        # One const per position: the same const there is a duplicate, another sibling an overlap.
        seen = {
            _key(unit.x, unit.y): unit.unit_const,
            _key(*_image_position(unit.unit_const, unit.x, unit.y, n, "id")): unit.unit_const,
        }
        source_keys = set(seen)
        reported_span = False
        for index, element in enumerate(elements):
            # The source itself stays put. Re-anchoring an off-parity building
            # through identity lands it half a tile off, where it would "straddle" itself.
            if element == "id" or element == ANGULAR_IDENTITY:
                continue
            # Stage 2b: a gate's or object's orientation lives in its const, so
            # the image gets the sibling the element maps it to -- and its anchor
            # comes from that sibling's own span, which is why the const is
            # resolved before the position. A cliff takes its shape's image, const and frame (TASK-045).
            new_const, frame = image_const(unit.unit_const, element), None
            cliff = unit.unit_const in cliff_consts and (element in TRANSFORMS or element in _D4_EQUIVALENT)
            reshaped = reorient_cliff(unit.unit_const, unit.rotation, element) if cliff else None
            if reshaped is not None and reshaped != (unit.unit_const, cliff_mirror.stored_frame(unit.rotation)):
                new_const, frame = reshaped
            x, y = _image_position(unit.unit_const, unit.x, unit.y, n, element, new_const)
            key = _key(x, y)
            if seen.get(key) == new_const:
                continue  # a degenerate orbit: this element maps the unit onto itself
            stacked = key in seen and key not in source_keys  # another image of this unit, as another sibling
            seen.setdefault(key, new_const)
            blocking = set() if new_const in passable else kept_tiles  # passable eye candy collides with nothing
            if angular is not None and not _angular_image_lands(new_const, x, y, n, unreachable, blocking):
                off_map.append((unit, element))
                continue
            changed = reoriented if not is_gate else gates
            # A DE bridge piece that keeps its const (a reversed end, any square piece) may still turn its frame.
            turned = new_const != unit.unit_const or frame is not None or (
                frame_turns(unit.unit_const)
                and _image_rotation(unit, element, file_radian) != float(unit.rotation)
            )
            if turned and unit not in changed:
                changed.append(unit)
            unturned = span_x != span_y or object_orientation.has_unturned_axis(unit.unit_const)
            if unturned and swaps_axes(element) and not has_siblings and not cliff and not reported_span:
                unsquare_spans.append(unit)
                reported_span = True
            if cliff and reshaped is None and unit not in cliffs_unmapped:
                cliffs_unmapped.append(unit)  # where unsquare_spans is: only a copy that gets this far
            collides = new_const not in passable
            owner = _rotated_owner(unit.player, player_ids, (index - slice_index) % len(elements) * ownership_steps)
            if not collides and spot(new_const, owner, x, y) in passable_spots:
                continue
            tiles = render_units.occupied_tiles_for(new_const, x, y, width, height) if collides else None
            hits = sorted(tile for tile in tiles or () if tile in source_owners)
            if stacked and collides and not hits:
                if unit not in straddling:
                    straddling.append(unit)
                if tiles:
                    blame(unit, unit, sorted(tiles)[0])
                emit(overlapping, unit, index, element, new_const, x, y, frame)
                continue
            if hits:
                # An image overlapping a KEPT source unit means the source's
                # own footprint crosses the symmetry axis: dedup cannot catch
                # it (the two anchors genuinely differ), and no repair exists
                # that preserves the symmetry. Reported once per unit however
                # many of its images overlap; the image itself, once per image.
                if unit not in straddling:
                    straddling.append(unit)
                for tile in hits:
                    for owner in source_owners[tile]:
                        blame(unit, owner, tile)
                emit(overlapping, unit, index, element, new_const, x, y, frame)
                continue
            emit(images, unit, index, element, new_const, x, y, frame)
    for piece, gate in paired.values():
        for target, index, gate_image in gate_images.get(id(gate), ()):
            x, y = _piece_image_position(piece, gate_image, n)
            const = gate_orientation.corner_piece(gate_image.unit_const) or piece.unit_const
            target.append(image_of(piece, index, gate_image.element, const, x, y))
    if overlaps == OVERLAPS_PLACE:
        # Last, so "place anyway" puts each copy exactly where the mirror sends it.
        images.extend(overlapping)

    return UnitMirrorPlan(
        images=images,
        removals=removals,
        garrisoned_blockers=garrisoned_blockers,
        straddling=straddling,
        unsquare_spans=unsquare_spans,
        gates=gates,
        off_map=off_map,
        overlapping=overlapping,
        overlaps=overlaps,
        overlap_blockers=list(blockers.values()),
        reoriented=reoriented,
        cliffs_unmapped=cliffs_unmapped,
    )


def _angular_image_lands(
    unit_const: int, x: float, y: float, n: int, unreachable: frozenset[int], kept_tiles: set[tuple[int, int]]
) -> bool:
    """Whether an angular image has somewhere to go: its whole footprint on
    the map, its anchor tile one the terrain half writes, and no overlap with
    a unit kept on an unreachable tile."""
    if not _image_on_map(unit_const, x, y, n):
        return False
    if int(y) * n + int(x) in unreachable:
        return False
    tiles = render_units.occupied_tiles_for(unit_const, x, y, n, n)
    return not (tiles and kept_tiles.intersection(tiles))
