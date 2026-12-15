"""Phase 3.5a's byte-blob-per-unit model: the Units-section write path.

Same shape as descape/trigger_model.py (a byte blob per record, spliced back
verbatim unless the record was actually edited) but two structural
simplifications apply here that don't apply there:

1. **No remap class.** A unit's `reference_id` is stable and file-wide unique
   (measured against the real 20-file corpus), and UnitStruct carries no
   positional identity of its own. Nothing here renumbers ids or rewrites
   other units' references the way remove_triggers()/reorder_triggers() do,
   so no operation below ever dirties a unit the caller did not name.
2. **Player is positional.** A unit's owner is which of the 9 per-player
   lists it lives in, not a stored field, so reassign() is a pure list-to-list
   move with zero re-serialization -- the moved unit's blob travels with it.

Why the blob splice, stated honestly (measured, not assumed): on every
corpus file, reassembling players_units from each unit's own original byte
slice is byte-identical to the source file. Re-serializing the *whole*
section through the library drifts by exactly one byte per unit on
v1.55+ files (the library always writes `caption_string` with a NUL trail,
where the game's editor stores length N and a game resave keeps a loaded
caption's N+1; unit_caption has the measurement): 100% of units drift on
v1.55+, 0% on v1.54-and-earlier. Because that drift disappears once each
unit's caption keeps its own form (see `_serialize_unit` below), a
whole-section re-serialization and this module's blob splice produce
*identical* output on the measured corpus -- byte-identity alone cannot
tell them apart. The blob splice is kept anyway for three reasons the plan
records: doctrine consistency with the terrain/options/trigger write paths,
insurance against a future drift source affecting only re-serialized units
(this module breaks one unit's bytes where whole-section reserialization
would break every unit in the file), and cost (units nobody touched are
never re-encoded at all).

A dirty unit is written by _encode_unit_values(), the struct encoder the
construction gate already runs, not by a library commit: on a fast load the
commit would first build a default UnitStruct for every unit in the file.
The commit plus _serialize_unit() stays as _serialize_via_commit(), the
fallback for a structure the encoder refuses or a value it cannot pack the
way the library would. A corpus-marked test pins the two writers equal on
edited values, so a drift source in either one fails there.

**Rotate is narrowly scoped, not out of scope.** For walls, gates and most
GAIA doodads, `rotation` is a shape-variant index rather than an angle
(AGENTS.md's hard rule), and transforming one would write a value the game
re-derives or a frame the author never picked. set_rotation() and set_variant() are the
only operations here that transform an existing rotation: the first refuses any
const descape/unit_rotation.py does not classify ANGLE, the second any const
descape/unit_variant.py does not call cyclable (which excludes walls, cliffs
and gates). Those guards carry the old blanket rule forward.
add()'s `rotation` parameter stays a verbatim pass-through, never validated or
normalized as an angle: storing a caller-supplied value on a newly placed unit
transforms nothing.

Units are parsed eagerly at load time (scenario_io._load_map_and_units()
depoisons and parses them unconditionally, before any lazy step), unlike
Triggers -- so, unlike TriggerEditModel, this module holds no "never cache
the manager, always re-fetch" invariant: loaded.unit_manager is a live
reference good for the document's whole lifetime.

Reading is still exposed to cross-document poisoning: opening document B in
the same process after document A can leave A's already-parsed units unable
to satisfy a caption_string_id/caption_string read (UnsupportedAttributeError
if the class is currently poisoned against a version that excludes the
field, plain AttributeError if a unit was parsed while poisoned -- see
region_clipboard.copy_region()'s defensive read). Writing is not exposed:
add(), add_many() and serialize() each call library_compat.depoison() first,
which is what keeps Unit.__init__'s own unconditional assignment of those two
fields, and serialize()'s reads of each dirty unit's fields (or the fallback
commit's readback), from raising regardless of which document loaded last.
restore() calls it too: a kept state's capture flag is assigned back on undo.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from AoE2ScenarioParser.exceptions.asp_exceptions import UnsupportedAttributeError
from AoE2ScenarioParser.objects.data_objects.unit import Unit
from AoE2ScenarioParser.objects.managers.unit_manager import UnitManager

from descape import (
    cliff_catalog,
    garrison,
    gate_orientation,
    library_compat,
    object_catalog,
    object_orientation,
    own_tile_index,
    render_units,
    scenario_io,
    terrain_palette,
    unit_caption,
    unit_rotation,
    unit_sprites,
    unit_variant,
    unlinked_fields,
    wall_override_state,
)
from descape.edit_history import EditHistory, UnitDiffRecord
from descape.edit_history import drop_unchanged_players as _drop_unchanged_players
from descape.edit_history import same_items as _same_items
from descape.scenario_io import LoadedScenario
from descape.unit_snapshot import (  # noqa: F401 - re-exported for importers
    UNIT_STATE_FIELDS,
    PlayerListSnapshot,
    UnitFieldRecord,
    UnitFieldSnapshot,
    UnitSnapshot,
    UnitState,
    _capture_flag_or_none,
    _set_unit_state,
    changed_outside,
    merged_field_record,
    restore_window,
    unit_state,
)

_UNIT_COUNT_STRUCT = struct.Struct("<I")  # PlayerUnitsStruct.unit_count, per
# versions/DE/*/structure.json -- always u32, every version measured.

# DataHeader.next_unit_id_to_place is a u32 at decompressed_body[0:4] in
# every corpus file (plan finding 8) -- read here once at construction,
# never through UnitManager.next_unit_id, which is a side-effecting
# generator property a full manager.commit() advances and does not reliably
# write back (plan fact 11).
_NEXT_UNIT_ID_STRUCT = struct.Struct("<I")

# UnitManager._link_list[0]'s own `.name` -- selected by name (fact 11)
# rather than passed as a literal object, so a commit(link_list=[...]) never
# touches _link_list[1] ("next_unit_id"), whose push is itself a same-value
# no-op but whose *read* (getattr(manager, "next_unit_id")) is the
# side-effecting generator call this module exists to avoid.
_PLAYER_UNITS_LINK_NAME = "_player_units"

# remove_many() deletes by index up to this many units, else rewrites each list.
# Both costs scale with the list length, so the crossover is a count. Estimated
# (each del memmoves three lists' tails); probe_unit_plan_split's remove-only rows check it.
_REMOVE_BY_INDEX_MAX = 256

# A whole-list restore() splices the own-tile index up to this many deltas
# (leaving + joining + moved units), else leaves it to rebuild.
RESTORE_INDEX_SPLICE_MAX = 2000

# UnitState fields whose None means "not read" (a poisoned link), never a value.
_UNREAD_AS_NONE = frozenset({"capture_flag", "caption_string"})


class UnitEditsUnavailableError(Exception):
    """Raised by UnitEditModel() for a file whose units cannot be edited: the
    Units section failed load-time byte-alignment verification
    (units_write_supported is False), the file has other than 9 unit
    sections, or the per-unit construction gate found a unit whose bytes
    the normalizer cannot reproduce (see _serialize_unit's docstring)."""


def _serialize_unit(entry, trail: bool = False) -> bytes:
    """The game-shaped byte form of one committed UnitStruct entry.

    Concatenates every retriever's own get_data_as_bytes() in declaration
    order (matching AoE2FileSection's on-disk struct layout, the same
    assumption tools/_fixture_bytes.py's _game_style_bytes() makes), except
    caption_string, which the library always writes with a NUL trail: it is
    re-encoded by unit_caption.encode() in the unit's own form, `trail` (the
    game's editor writes length N with no NUL, and a game resave keeps a
    loaded caption's N+1 form, GH #283). Fields this scenario version's
    UnitStruct doesn't define (caption_string_id/caption_string before
    1.54/1.55) are simply absent from entry.retriever_map, so nothing else
    needs to know about scenario version here.
    """
    parts = []
    for name, retriever in entry.retriever_map.items():
        if name == unit_caption.FIELD:
            parts.append(unit_caption.encode(retriever.data, trail))
        else:
            parts.append(retriever.get_data_as_bytes())
    return b"".join(parts)


def _caption_prefix_offset(entry) -> int:
    """Where a library entry's caption length prefix starts in its bytes."""
    offset = 0
    for name, retriever in entry.retriever_map.items():
        if name == unit_caption.FIELD:
            return offset
        offset += len(retriever.get_data_as_bytes())
    return offset


def _encode_unit_values(unit_format, values: tuple, trail: bool = False) -> bytes:
    """_serialize_unit()'s bytes for an entry holding `values` (in
    unit_format.names order), with the struct format derived from the file's
    own UnitStruct model (scenario_io.unit_codec()): fixed fields packed as
    the library packs them, then the caption in its `trail` form. Both the
    construction gate and serialize()'s writer for a dirty unit."""
    count = len(unit_format.fields)
    data = unit_format.fixed.pack(*values[:count])
    if unit_format.caption is None:
        return data
    value = values[count]
    if unit_format.caption == unit_caption.FIELD:
        return data + unit_caption.encode(value, trail)
    return data + unit_caption.library_str32(value, unit_format.caption)


def _raw_unit_blobs(loaded: LoadedScenario) -> list[list[bytes]]:
    """Per-player lists of each unit's original on-disk byte slice, from the
    spans the load recorded. Re-checks their layout the way the old entry
    walk did: each player's units follow its 4-byte unit_count, contiguous,
    and the last player's end is players_units_end."""
    spans = loaded.unit_spans
    if spans is None:
        raise UnitEditsUnavailableError("This load recorded no unit spans: refusing to construct an edit model")
    body = loaded.decompressed_body
    offset = loaded.units_block_offset
    blobs: list[list[bytes]] = []
    for player_spans in spans:
        offset += 4  # unit_count
        player_blobs = []
        for start, length in player_spans:
            if start != offset:
                raise UnitEditsUnavailableError(
                    f"Unit span starts at {start}, expected {offset}: refusing to construct an edit model"
                )
            player_blobs.append(body[start : start + length])
            offset += length
        blobs.append(player_blobs)
    if offset != loaded.players_units_end:
        raise UnitEditsUnavailableError(
            f"Units section walk landed at {offset}, expected players_units_end "
            f"{loaded.players_units_end}: refusing to construct an edit model"
        )
    return blobs


def _check_all_units_reproduce(blobs_by_player, entries_by_player) -> list[list[str | None]]:
    """The per-file construction gate (plan stage 2.2): re-derives finding 3
    on this exact file, at this exact load, rather than trusting a one-time
    corpus probe. Finding 4 (field edits don't reach the bytes without a
    commit) is what makes comparing against still-unedited retrievers safe
    here. Fails closed per unit, each in its own caption form
    (unit_caption.has_trail()). Returns, per unit, its caption's text where
    stored with a NUL trail, else None.

    Only for a structure scenario_io.unit_codec() refuses (so the load took
    the library walk and entries exist); _check_all_units_encode() is the
    gate otherwise."""
    trails = []
    for player_blobs, player_entries in zip(blobs_by_player, entries_by_player, strict=True):
        player_trails = []
        trails.append(player_trails)
        for raw, entry in zip(player_blobs, player_entries, strict=True):
            caption = entry.retriever_map.get(unit_caption.FIELD)
            trail = caption is not None and unit_caption.has_trail(raw, _caption_prefix_offset(entry))
            player_trails.append(caption.data if trail else None)
            produced = _serialize_unit(entry, trail)
            if produced != raw:
                ref_id = entry.retriever_map["reference_id"].data
                raise UnitEditsUnavailableError(
                    f"Unit reference_id {ref_id} does not reproduce its original bytes "
                    f"({len(produced)} vs {len(raw)} bytes): refusing to construct an "
                    f"edit model for this file"
                )
    return trails


def _check_all_units_encode(unit_format, blobs_by_player) -> list[list[str | None]]:
    """The per-file construction gate, with no library walk: each raw span
    decoded as the load reads it, re-encoded by _encode_unit_values(), and
    compared with itself. Like _check_all_units_reproduce(), it reads the
    file's values, not the live Units (which a caller may already have
    changed). The encoder mirrors _serialize_unit(), and a corpus-marked
    test pins the two equal per unit. Anything the encoder can't pack fails
    closed like a mismatch. Since the encoder is also what serialize()
    writes a dirty unit with, passing here means an unedited value
    round-trips through a save exactly (a NaN payload `pack` rewrites, say,
    is refused now rather than drifting later). Returns what
    _check_all_units_reproduce() does."""
    trails = []
    has_caption = unit_format.caption == unit_caption.FIELD
    prefix_offset = unit_format.fixed.size
    for player_blobs in blobs_by_player:
        player_trails = []
        trails.append(player_trails)
        for raw in player_blobs:
            values = scenario_io.unit_values(unit_format, raw)
            trail = has_caption and values is not None and unit_caption.has_trail(raw, prefix_offset)
            player_trails.append(values[-1] if trail else None)
            try:
                produced = b"" if values is None else _encode_unit_values(unit_format, values, trail)
            except (struct.error, OverflowError, ValueError, TypeError):
                produced = b""
            if produced != raw:
                fields = dict(zip(unit_format.names, values or (), strict=False))
                raise UnitEditsUnavailableError(
                    f"Unit reference_id {fields.get('reference_id')} does not reproduce its original bytes "
                    f"({len(produced)} vs {len(raw)} bytes): refusing to construct an "
                    f"edit model for this file"
                )
    return trails


def _trail_for(trails: dict, unit: Unit, text) -> bool:
    """True if `unit` was loaded with a NUL-trailed caption and `text` is still it."""
    entry = trails.get(id(unit))
    return entry is not None and entry[0] is unit and entry[1] == text


# struct codes the library packs with int.to_bytes(), which only takes an int.
_INT_CODES = frozenset("BbHhIi")


class _EncodeParityError(TypeError):
    """A value struct.pack() would take but the library's commit would not."""


def _int_positions(unit_format) -> tuple[int, ...]:
    """Indices into a values tuple whose field the library packs as an int.
    One code per field: _unit_struct_format() refuses any repeat."""
    return tuple(i for i, code in enumerate(unit_format.fixed.format.lstrip("<")) if code in _INT_CODES)


def _unit_values(codec, unit: Unit) -> tuple:
    """`unit`'s values in codec.unit_format.names order: linked fields as
    attributes, unlinked ones with unlinked_fields.push()'s default."""
    carried = unlinked_fields.UNLINKED_FIELDS[Unit]
    attrs = codec.attrs
    return tuple(getattr(unit, name, carried[name]) if name in attrs else getattr(unit, name) for name in codec.unit_format.names)


def _encode_unit(codec, int_positions: tuple[int, ...], unit: Unit, trails: dict) -> bytes:
    """One dirty unit's bytes through the encoder. Raises _EncodeParityError
    for a non-int (a numpy int, say) in an integer field: struct.pack()
    accepts any __index__ type, and the commit this replaces would raise.
    The caption's form comes from `trails` and the packed value, never a
    second read of the unit."""
    values = _unit_values(codec, unit)
    for i in int_positions:
        if not isinstance(values[i], int):
            raise _EncodeParityError(f"{codec.unit_format.names[i]} is {type(values[i]).__name__}, not int")
    fmt = codec.unit_format
    trail = fmt.caption is not None and bool(trails) and _trail_for(trails, unit, values[len(fmt.fields)])
    return _encode_unit_values(fmt, values, trail)


def capture_flag_of(unit: Any) -> int:
    """`unit.capture_flag`, or -1 (Default) where it has none: a pre-1.59 unit
    (no attribute, or a poisoned link raising UnsupportedAttributeError,
    which `getattr(..., default)` does not catch) or a None one."""
    try:
        value = unit.capture_flag
    except (UnsupportedAttributeError, AttributeError):
        return -1
    return -1 if value is None else value


def _is_int_in(value: Any, low: int, high: int) -> bool:
    """An int (or IntEnum member) in low..high. Not a bool, float or numpy
    int: _encode_unit() refuses a non-int in an integer field."""
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def _highest_reference_id(manager: UnitManager) -> int:
    return max((u.reference_id for units in manager.units for u in units), default=0)


def _player_units_link(manager: UnitManager):
    return next(link for link in manager._link_list if getattr(link, "name", None) == _PLAYER_UNITS_LINK_NAME)


def span_low_corner(unit: Unit) -> tuple[int, int]:
    """The (tile_x, tile_y) low corner of `unit`'s footprint, the anchor
    set_unit_const() preserves across a swap.

    Deliberately render_units._span_start() per axis and never unit_tile_bounds(),
    which clamps to the map: a clamped corner would re-anchor a map-edge gate
    onto a different tile than it started on. Public because the viewer's
    map-edge fit check has to measure the same corner the model re-anchors
    from, rather than re-deriving the parity rule on its own side.
    """
    span_x, span_y = terrain_palette.tile_span(unit.unit_const, render_units.NON_BUILDING_SPAN)
    return render_units._span_start(unit.x, span_x), render_units._span_start(unit.y, span_y)


def reanchored(unit: Unit, new_const: int) -> tuple[float, float]:
    """(x, y) of `unit` as `new_const`, with the footprint's low corner kept:
    set_unit_const()'s re-anchor, shared with a Move drag's pending turn so a
    stand-in and the real swap cannot drift."""
    low_x, low_y = span_low_corner(unit)
    return render_units.span_anchor(low_x, low_y, *terrain_palette.tile_span(new_const, render_units.NON_BUILDING_SPAN))


BATCH_CONFLICT = "garrison conflict with another object in this Replace"


def replaced_position(unit: Unit, new_const: int) -> tuple[float, float]:
    """Where replace_type() puts `unit` as `new_const`: x/y verbatim on an axis
    whose span is unchanged, re-anchored on the footprint's low corner only on
    an axis whose span changes. Always re-anchoring would snap free-float units
    and trees to tile centres and shift off-parity buildings by half a tile."""
    old_span = terrain_palette.tile_span(unit.unit_const, render_units.NON_BUILDING_SPAN)
    new_span = terrain_palette.tile_span(new_const, render_units.NON_BUILDING_SPAN)
    low_x, low_y = span_low_corner(unit)
    anchor_x, anchor_y = render_units.span_anchor(low_x, low_y, *new_span)
    x = unit.x if old_span[0] == new_span[0] else anchor_x
    y = unit.y if old_span[1] == new_span[1] else anchor_y
    return x, y


def replaced_rotation(old_const: int, new_const: int, rotation: float, frame: int) -> tuple[float, int]:
    """(rotation, initial_animation_frame) after replace_type(), AGENTS.md's
    *Replace* exception. The two move together (always equal in the corpus for
    cliffs and .dat type 10 objects such as trees, not for other cyclable
    consts). Verbatim when both consts are ANGLE, both walls
    or both INERT, and for two cyclable consts when the old variant exists in
    the new one, the frame becoming that variant on a frame_follows_variant()
    target; (0.0, 0) for any other pairing and for every target gate."""
    if gate_orientation.is_gate(new_const):
        return 0.0, 0
    if unit_rotation.rotation_is_angle(old_const) and unit_rotation.rotation_is_angle(new_const):
        return rotation, frame
    if unit_sprites.rotation_variant_eligible(old_const) and unit_sprites.rotation_variant_eligible(new_const):
        return rotation, frame
    if unit_variant.is_cyclable(old_const) and unit_variant.is_cyclable(new_const):
        old_index = unit_variant.variant_of(
            rotation, unit_rotation.angle_count_for(old_const), unit_variant.variant_count_for(old_const)
        )
        if old_index < unit_variant.variant_count_for(new_const):
            # Into a type 10 const the frame is the variant, whatever the old type stored.
            return rotation, old_index if unit_variant.frame_follows_variant(new_const) else frame
        return 0.0, 0
    inert = unit_rotation.INERT
    if unit_rotation.semantics_for(old_const) == inert and unit_rotation.semantics_for(new_const) == inert:
        return rotation, frame
    return 0.0, 0


def new_unit(
    uuid,
    player: int,
    unit_const: int,
    x: float,
    y: float,
    reference_id: int,
    *,
    z: float = 0.0,
    rotation: float = 0.0,
    status: int = 2,
    initial_animation_frame: int = 0,
    garrisoned_in_id: int = -1,
    caption_string_id: int = -1,
    caption_string: str = "",
    capture_flag: int = -1,
    depoison: bool = True,
) -> Unit:
    """A free-standing Unit carrying UnitEditModel.add()'s defaults, owned by
    no list. add() places what this returns; Place Unit's hover ghost (GH
    #128) only draws it, with a sentinel `reference_id=-1`.

    **Never hand a ghost to a write path**, the same warning render_units.unit_at()
    carries: it belongs to no list, so a model call on it would misfile it.
    Unit/AoE2Object.__init__ only assign attributes, so a hover may call this
    once per tile crossing; the only shared state it touches is depoison's.

    `depoison` is add()'s load-bearing library_compat.depoison() call (see
    its docstring), which resets library class state globally: Unit.__init__
    assigns the caption fields unconditionally and raises on a pre-1.55 file
    without it. batch_adds() passes False because it already ran it once."""
    if depoison:
        library_compat.depoison()
    return Unit(
        player=player,
        x=x,
        y=y,
        z=z,
        reference_id=reference_id,
        unit_const=unit_const,
        status=status,
        rotation=rotation,
        initial_animation_frame=initial_animation_frame,
        garrisoned_in_id=garrisoned_in_id,
        capture_flag=capture_flag,
        caption_string_id=caption_string_id,
        caption_string=caption_string,
        uuid=uuid,
    )



class UnitEditModel:
    """Per-document unit edit state: which units are dirty, and how the
    Units section serializes given that.

    Construct lazily, on a document's first unit *edit* -- never at load or
    panel-populate time. The construction gate below (_check_all_units_
    reproduce) scans every unit in the file, and the largest corpus file has
    10,871 of them; a browse-only session must not pay that cost.
    """

    def __init__(self, loaded: LoadedScenario):
        if not loaded.units_write_supported:
            raise UnitEditsUnavailableError(
                "This file's Units section failed load-time verification, so writing "
                "units back would splice at an offset that cannot be trusted."
            )
        if loaded.number_of_unit_sections != 9:
            raise UnitEditsUnavailableError(
                f"This file has {loaded.number_of_unit_sections} unit sections, expected "
                f"9 (GAIA + 8 players): refusing to construct an edit model for an "
                f"unfamiliar layout"
            )

        self.loaded = loaded
        manager = loaded.unit_manager
        blobs_by_player = _raw_unit_blobs(loaded)

        for player, (units, blobs) in enumerate(zip(manager.units, blobs_by_player, strict=True)):
            if len(units) != len(blobs):
                raise UnitEditsUnavailableError(
                    f"Player {player} has {len(units)} parsed units but {len(blobs)} raw "
                    f"unit spans: refusing to construct an edit model"
                )

        codec = scenario_io.unit_codec(loaded)
        # serialize()'s writer for dirty units; None sends every save to the commit.
        self._codec = codec
        # GH #186: decided once. False before 1.59, where set_capture_flag() raises.
        self.supports_capture_flag = scenario_io.unit_field_supported(loaded, "capture_flag")
        # GH #283: False before 1.55, where set_caption() raises.
        self.supports_caption = scenario_io.unit_field_supported(loaded, "caption_string")
        self._int_positions = _int_positions(codec.unit_format) if codec is not None else ()
        if codec is not None:
            trails = _check_all_units_encode(codec.unit_format, blobs_by_player)
        else:
            players_units = loaded._scenario.sections["Units"].retriever_map["players_units"].data
            trails = _check_all_units_reproduce(blobs_by_player, [pu.retriever_map["units"].data for pu in players_units])
        # id(unit) -> (unit, text) for each unit loaded with a NUL-trailed caption
        # (unit_caption). The unit is held so its id() is never reused; never by reference_id.
        self._caption_trails: dict[int, tuple[Unit, str]] = {
            id(unit): (unit, text)
            for units, player_trails in zip(manager.units, trails, strict=True)
            for unit, text in zip(units, player_trails, strict=True)
            if text is not None
        }

        self._blobs: list[list] = blobs_by_player
        # Strong references to the Unit objects each blob belongs to, one
        # list per player -- mirrors TriggerEditModel._tracked, and enforces
        # the banned `unit.player =` setter the same way: a unit moved by it
        # surfaces as a loud _check_alignment() error on the next
        # serialize()/restore() instead of silently splicing a blob into the
        # wrong player's section.
        self._tracked: list[list] = [list(units) for units in manager.units]
        # Each tracked unit's unit_state(), parallel to _tracked, kept by every
        # writer so _capture() shares these tuples (TASK-031.23); _check_states().
        self._states: list[list[UnitState]] = []
        self._rebuild_states()
        # See _rebuild_pos() for what this maps and what maintains it.
        self._pos: dict[int, tuple[int, int]] = {}
        self._rebuild_pos()
        # garrisoned_in_id -> the units carrying it, built lazily by
        # _build_garrison_map(). None means "not built".
        self._garrison: dict[int, list] | None = None
        # Cached _highest_reference_id(), so add() stops paying a full walk
        # each time. Removal paths set the stale flag below instead.
        self._highest_ref_id = _highest_reference_id(manager)
        self._highest_ref_id_stale = False
        # Every live reference_id, built on first use; None wherever the flag above goes stale.
        self._live_ref_ids: set[int] | None = None
        self._next_unit_id = _NEXT_UNIT_ID_STRUCT.unpack_from(loaded.decompressed_body, 0)[0]
        self._dirty = False
        self._has_added_units = False
        self._had_units_at_build = any(manager.units)  # import_units()'s scope (GH #315)
        # Set only between begin_unit_edit() and commit/abort -- the
        # pre-mutation snapshot of the player list(s) the caller declared
        # this edit may touch. A UnitFieldSnapshot between a fields_only=True
        # begin_unit_edit() and its commit (Batch D's D6), a whole-list
        # UnitSnapshot otherwise.
        self._pending: UnitSnapshot | UnitFieldSnapshot | None = None
        # Per player, its last capture or restore, whose tuples _capture()
        # reuses while the live lists still hold the same objects in order.
        self._last_capture: dict[int, PlayerListSnapshot] = {}
        # True inside batch_adds(), which has already depoisoned the classes.
        self._batch_depoisoned = False

    # -- state -----------------------------------------------------------

    @property
    def has_edits(self) -> bool:
        """True if saving would take the re-serializing branch."""
        return self._dirty

    @property
    def has_added_units(self) -> bool:
        """True once add() has been called at least once this session --
        scenario_write.py only patches next_unit_id_to_place when this is
        True, and never lowers it otherwise."""
        return self._has_added_units

    @property
    def next_unit_id(self) -> int:
        """The value scenario_write.py should patch DataHeader.
        next_unit_id_to_place to, once has_added_units is True."""
        return self._next_unit_id

    def _rebuild_pos(self) -> None:
        """id(unit) -> (player, index) into _tracked, so _locate() is a dict
        hit rather than a linear scan of all nine lists.

        Every removal path deletes its entries eagerly rather than leaving
        them for a lazy repair: a recycled id() colliding with a stale entry
        would be a silent wrong-unit write. _check_alignment() carries the
        invariant that keeps that honest.
        """
        self._pos = {
            id(unit): (player, index)
            for player, tracked in enumerate(self._tracked)
            for index, unit in enumerate(tracked)
        }

    def _reindex_pos_tail(self, player: int, start: int, end: int | None = None) -> None:
        """Re-points every _pos entry from `start` to `end` (default the end
        of `player`'s list): after a del shifted that tail, or restore() rewrote a window."""
        tracked = self._tracked[player]
        for index in range(start, len(tracked) if end is None else end):
            self._pos[id(tracked[index])] = (player, index)

    def _pos_hit(self, unit: Unit) -> tuple[int, int] | None:
        """The map's answer for `unit`, but only once verified by identity.
        The check is load-bearing rather than a cheap assert: a stale index
        must never resolve to another unit, since writing that unit's blob
        is exactly the failure _check_alignment() exists to catch."""
        entry = self._pos.get(id(unit))
        if entry is None:
            return None
        player, index = entry
        tracked = self._tracked[player]
        if index < len(tracked) and tracked[index] is unit:
            return entry
        return None

    def _locate(self, unit: Unit) -> tuple[int, int]:
        entry = self._pos_hit(unit)
        if entry is not None:
            return entry
        # A miss or a mismatch buys one full walk, exactly the cost every
        # call used to pay, and then one retry.
        self._rebuild_pos()
        entry = self._pos_hit(unit)
        if entry is not None:
            return entry
        raise ValueError("unit is not tracked by this model. Was it added through it?")

    _locate_many = own_tile_index.locate_many  # bulk _locate() plus a live-list check, for stamped index and wall reads

    def _build_garrison_map(self) -> dict[int, list]:
        """garrisoned_in_id -> the units carrying it, in the same nine-list
        order referencing() used to scan.

        The `-1` bucket is deliberately not skipped: dropping it would change
        referencing()'s answer on a pathological file where some unit's
        reference_id is -1, and this step exists to be a faster path with a
        byte-identical result.
        """
        garrison: dict[int, list] = {}
        for units in self.loaded.unit_manager.units:
            for unit in units:
                garrison.setdefault(unit.garrisoned_in_id, []).append(unit)
        return garrison

    def _garrison_map(self) -> dict[int, list]:
        if self._garrison is None:
            self._garrison = self._build_garrison_map()
        return self._garrison

    def warm_garrison_map(self) -> None:
        """Builds the garrison reverse-map now if it isn't already built.

        For a caller about to run referencing() over a whole selection: with
        splicing this is only a warm-up, never a correctness requirement.
        """
        self._garrison_map()

    def _drop_garrison_entries(self, units: Sequence[Unit]) -> None:
        """Splices `units` out of the garrison map, keeping it usable across
        a whole group-delete loop instead of dropping it on the first
        removal. One filtering pass per distinct holder bucket, so a batch
        does not re-walk the (usually enormous) -1 bucket per unit."""
        if self._garrison is None:
            return
        removed = {id(u) for u in units}
        for unit in units:
            # Empty or absent unless the unit garrisons itself, in which case
            # this is also its holder bucket. Either way it goes. Both callers
            # refuse a unit anything OUTSIDE the batch references, which is
            # what keeps this from wiping the -1 bucket on a file where some
            # unit's own reference_id is -1.
            self._garrison.pop(unit.reference_id, None)
        for key in {u.garrisoned_in_id for u in units}:
            bucket = self._garrison.get(key)
            if bucket is not None:
                bucket[:] = [u for u in bucket if id(u) not in removed]

    def _highest_ref_id_now(self) -> int:
        if self._highest_ref_id_stale:
            self._highest_ref_id = _highest_reference_id(self.loaded.unit_manager)
            self._highest_ref_id_stale = False
        return self._highest_ref_id

    def _reserve_reference_id(self) -> int:
        """Findings 8 and 11: never read UnitManager.next_unit_id (a
        side-effecting generator a full commit() does not reliably
        synchronize with the file's own counter). `highest + 1` is a
        defensive floor in case units were added by some other path in the
        same session; `self._next_unit_id` (seeded from the file's own
        next_unit_id_to_place at construction) is what normally dominates.
        """
        candidate = max(self._next_unit_id, self._highest_ref_id_now() + 1)
        self._next_unit_id = candidate + 1
        return candidate

    def reference_id_in_use(self, reference_id: int) -> bool:
        """True while some live unit holds `reference_id`. The set behind it
        is one walk on first use, kept by add()/add_many() and dropped by every
        path that marks the highest id stale (a remove, restore, rollback)."""
        if self._live_ref_ids is None:
            self._live_ref_ids = {u.reference_id for units in self.loaded.unit_manager.units for u in units}
        return reference_id in self._live_ref_ids

    def _bump_unit_gen(self, index=None, delta=None, walls=None) -> None:
        """Batch D's D1a: called by every public mutator below, model-side
        rather than from ViewerWindow, so it covers the two call sites that
        drive begin_unit_edit()/commit_unit_edit() by hand (the terrain-unit
        record and paste region) and a batch-edit script with no viewer at
        all. render_units.py's memoized functions read scenario.unit_gen to decide
        whether their cached answer is still valid -- see LoadedScenario.
        unit_gen's own docstring for the contract this counter carries.

        `index` is the own-tile index as it was current before the mutation
        (_own_index()), stamped current again once `delta(index)` applied the
        mutation's own-tile change. A mutator that moves no own tile and no
        membership passes no delta. A rollback's restore() and one past
        RESTORE_INDEX_SPLICE_MAX deltas pass no index, so it rebuilds.

        `walls` is the wall override state's delta (descape/wall_override_state.py),
        applied to the state current before this bump; None leaves it to rebuild."""
        state = render_units.live_wall_override_state(self.loaded) if walls is not None else None
        self.loaded.unit_gen += 1
        if index is not None:
            if delta is not None:
                delta(index)
            index.stamp(self.loaded.unit_gen, self._locate_many)
        if state is not None:
            walls(state)
            state.stamp(render_units._wall_state_key(self.loaded), self._locate_many)

    def _own_index(self):
        return render_units.live_own_tile_index(self.loaded)

    def _maybe_capture_field_delta(self, player: int, index: int, unit: Unit) -> None:
        """Batch D's D6 capture-on-first-write: called by set_position/
        set_rotation/set_unit_const/set_status/set_capture_flag/
        set_caption/set_wall_variant immediately
        before mutating, a no-op unless self._pending is a fields_only
        UnitFieldSnapshot. Records
        `unit`'s pre-mutation state once, keyed by id(unit), so a unit
        touched more than once in the same edit still gets exactly one
        entry (its state going into the record is the state before the
        FIRST write, which is the correct "before" for the whole edit)."""
        pending = self._pending
        if not isinstance(pending, UnitFieldSnapshot):
            return
        key = id(unit)
        if key in pending.entries:
            return
        pending.entries[key] = UnitFieldRecord(
            player=player, index=index, unit=unit, state=self._states[player][index], blob=self._blobs[player][index]
        )

    def _written(self, player: int, index: int, unit: Unit) -> None:
        """A setter's last step, after its final field write: the blob goes dirty
        and the maintained state follows the unit."""
        self._blobs[player][index] = None
        state = unit_state(unit, self.supports_capture_flag, self.supports_caption)
        held = self._states[player][index]
        if state[8] is None and self.supports_capture_flag:
            # Poisoned by another document's load: only set_capture_flag() changes it, and it can't write then.
            state = (*state[:8], held[8], state[9])
        if state[9] is None and self.supports_caption:
            # Likewise: only set_caption() changes it, and it depoisons first.
            state = (*state[:9], held[9])
        self._states[player][index] = state

    def _rebuild_states(self) -> None:
        """Recomputes _states from the live units: at construction, and after a
        rollback that may follow a direct field write (rollback_to(),
        rollback_unit_edit(), resync_states())."""
        # Unpoisoned first, so no capture flag is kept as an unread None.
        library_compat.depoison()
        flag, caption = self.supports_capture_flag, self.supports_caption
        self._states = [[unit_state(u, flag, caption) for u in tracked] for tracked in self._tracked]

    def resync_states(self) -> None:
        """For a caller that put fields back by direct writes, as a failed
        script's scripting.restore_image() or id_map's const swap does."""
        self._rebuild_states()

    def _check_states(self, players: Iterable[int]) -> None:
        """_states' invariant, run by serialize() and restore(): a unit written
        outside the setters raises here instead of saving or undoing a stale
        state. A None capture flag on either side matches: it is "not read"
        (_capture_flag_or_none() under cross-document poisoning), and so is a
        None caption (_caption_or_none())."""
        for player in players:
            tracked, states = self._tracked[player], self._states[player]
            if len(states) != len(tracked):
                raise RuntimeError(f"_states drift: player {player} holds {len(states)} states for {len(tracked)} units")
            for unit, held in zip(tracked, states, strict=True):
                self._check_state(player, unit, held)

    def _check_state(self, player: int, unit: Unit, held: UnitState) -> None:
        live = unit_state(unit, self.supports_capture_flag, self.supports_caption)
        if live == held:
            return
        for name, a, b in zip(UNIT_STATE_FIELDS, held, live, strict=True):
            if a != b and not (name in _UNREAD_AS_NONE and None in (a, b)):
                raise RuntimeError(
                    f"_states drift: player {player} unit {unit.reference_id} {name} is {b!r}, "
                    f"tracked as {a!r}. Was it written outside the UnitEditModel setters?"
                )

    def _refuse_inside_field_delta(self, op: str) -> None:
        """The fields_only edit's own precondition, enforced rather than
        merely documented (Batch D's D6): add/remove/reassign change
        membership or order, which UnitFieldSnapshot cannot represent and
        _restore_field_delta() does not attempt to undo."""
        if isinstance(self._pending, UnitFieldSnapshot):
            raise RuntimeError(
                f"{op}() changes unit membership/order and cannot run inside a fields_only "
                f"unit edit. Only set_position/set_rotation/set_unit_const/replace_type/"
                f"set_status/set_capture_flag/set_caption/set_wall_variant may"
            )

    # -- operations --------------------------------------------------------
    # Each mutates manager.units[p] and self._blobs[p]/self._tracked[p] in
    # the same step and sets self._dirty. Callers wrap a call to exactly one
    # of these in a begin_unit_edit()/commit_unit_edit() pair -- see those
    # methods' own docstrings.

    def set_position(self, unit: Unit, x: float, y: float, z: float) -> None:
        """Assigns x/y/z and marks the unit's blob dirty. `z` passes through
        verbatim -- never derived from terrain elevation."""
        player, index = self._locate(unit)
        self._maybe_capture_field_delta(player, index, unit)
        own, old = self._own_index(), own_tile_index.own_tile(unit)
        unit.x, unit.y, unit.z = x, y, z
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(own, lambda ix: ix.moved(unit, old), walls=lambda ws: ws.touched((unit,)))

    def set_status(self, unit: Unit, value: int) -> None:
        """Assigns `status`, the in-game editor's Unit State (GH #186), and
        marks the unit's blob dirty. The field is a u8 in every version, so
        anything else is refused loudly. Not checked against
        unit_fields.UNIT_STATE_CHOICES: a script may write any raw byte, as
        add() lets it."""
        if not _is_int_in(value, 0, 255):
            raise ValueError(f"status must be an int in 0..255 (u8), got {value!r}")
        player, index = self._locate(unit)
        self._maybe_capture_field_delta(player, index, unit)
        unit.status = int(value)
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=wall_override_state.noop)

    def set_capture_flag(self, unit: Unit, value: int) -> None:
        """Assigns `capture_flag`, the in-game editor's Capture Flag (GH
        #186), and marks the unit's blob dirty.

        Refuses, loudly and never as a silent no-op, a file saved before 1.59
        and a value outside s8. The file gate is load-bearing: after a
        depoison() a pre-1.59 unit has no such attribute, so a bare assignment
        would create one the encoder ignores and the save would drop it.
        Not checked against unit_fields.CAPTURE_FLAG_CHOICES, as set_status().
        """
        if not self.supports_capture_flag:
            raise ValueError(
                f"scenario version {self.loaded.scenario_version} has no capture_flag field "
                f"(it is stored from 1.59): refusing to set it"
            )
        if not _is_int_in(value, -128, 127):
            raise ValueError(f"capture_flag must be an int in -128..127 (s8), got {value!r}")
        player, index = self._locate(unit)
        self._maybe_capture_field_delta(player, index, unit)
        unit.capture_flag = int(value)
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=wall_override_state.noop)

    def set_caption(self, unit: Unit, text: str) -> None:
        """Assigns `caption_string` (GH #283; `caption_string_id` stays verbatim)
        and marks the blob dirty. Saves in the editor's form unless it is the
        unit's loaded trailed text (unit_caption). Refuses, never silently, a
        pre-1.55 file and any text unit_caption.refusal() names. Depoisons
        first: a poisoned property setter raises."""
        if not self.supports_caption:
            raise ValueError(
                f"scenario version {self.loaded.scenario_version} has no caption_string field "
                f"(it is stored from 1.55): refusing to set it"
            )
        reason = unit_caption.refusal(text)
        if reason is not None:
            raise ValueError(f"refusing to set the caption: {reason}")
        player, index = self._locate(unit)
        library_compat.depoison()
        self._maybe_capture_field_delta(player, index, unit)
        unit.caption_string = text
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=wall_override_state.noop)

    def set_rotation(self, unit: Unit, rotation: float) -> None:
        """Assigns `rotation` (radians) and marks the unit's blob dirty.

        Refuses -- loudly, never a silent no-op -- any const whose
        unit_rotation.semantics_for() is not ANGLE. A silent refusal here
        would leave a caller believing it had rotated a wall, and the whole
        point of the guard is that the module's own hard rule ("never
        transform a non-angle rotation") is enforced rather than merely
        documented.

        The value is passed through as given: wrapping into [0, 2*pi) is the
        caller's, unit_rotation.rotate_step() for Rotate and the Rotation
        field, mirror_tools.facing_image() for a selection's flip or turn
        (region_transform.plan_in_place(), TASK-256). That keeps this method's
        contract the same as set_position()'s -- assign what you were handed,
        normalize nothing.
        """
        if not unit_rotation.rotation_is_angle(unit.unit_const):
            raise ValueError(
                f"unit_const {unit.unit_const} stores a graphic-variant index in `rotation`, "
                f"not an angle ({unit_rotation.semantics_for(unit.unit_const)}): refusing to "
                f"transform it"
            )
        player, index = self._locate(unit)
        self._maybe_capture_field_delta(player, index, unit)
        unit.rotation = rotation
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=lambda ws: ws.touched((unit,)))

    def set_variant(self, unit: Unit, rotation: float) -> None:
        """Assigns a graphic-variant index to `rotation` and marks the blob dirty.

        The Cycle Variant counterpart to set_rotation(), with the same contract:
        assign the value as given (unit_variant.cycle_step()/random_variant()
        produce it), and refuse loudly, never a silent no-op, any const
        unit_variant.is_cyclable() rejects. Walls, cliffs and gates stay
        verbatim: their index must agree with their neighbours (the game
        re-derives a wall's, keeps a written cliff frame), so a value derived
        from them goes through set_wall_variant() or set_cliff_frame(). On a
        unit_variant.frame_follows_variant() const (AoE2 type 10) `initial_animation_frame`
        takes the same index, as the game stores it; every other const keeps
        its stored frame. The Selection transform is a caller too, for a DE
        bridge piece's turned frame (mirror_tools.reorient_piece_frame(), TASK-705).
        """
        if not unit_variant.is_cyclable(unit.unit_const):
            raise ValueError(
                f"unit_const {unit.unit_const} has no cyclable graphic variants "
                f"({unit_rotation.semantics_for(unit.unit_const)}): refusing to transform it"
            )
        follows = unit_variant.frame_follows_variant(unit.unit_const)
        if follows and rotation != int(rotation):
            raise ValueError(f"unit_const {unit.unit_const}: a variant is a literal integer, got {rotation!r}")
        player, index = self._locate(unit)
        self._maybe_capture_field_delta(player, index, unit)
        unit.rotation = rotation
        if follows:
            unit.initial_animation_frame = int(rotation)
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=lambda ws: ws.touched((unit,)))

    def set_wall_variant(self, unit: Unit, index: int) -> None:
        """Writes a wall's neighbour-derived shape index to `rotation`, for
        Place Unit's wall-run junction rewrites (2026-09-19 wall-runs plan,
        folded into Place Unit by GH #98), the walls beside a gate Place
        Unit puts over a run (GH #159, wall_run.apply_gate_plan), the
        walls beside a moved gate's old and new site (GH #194,
        wall_run.apply_gate_move_plan) and a move's walls (GH #266): a wall
        a drag, group drag, arrow nudge, Inspector X/Y edit, Scatter's
        move mode or a moved Select region (TASK-448) carries onto another tile, and the walls beside the tile
        it left and the one it reached (wall_run.scenario_move_plan(),
        written by wall_run.apply_move_plan() or the viewer's
        _apply_wall_reshapes()). A wall a move or a gate move leaves with no
        neighbour at all, a carried one landing alone included, takes the
        tower index 2 (wall_run.ISOLATED_VARIANT). The walls beside a gate
        whose orientation cycle or Replace into a gate const gives it a new
        footprint (GH #339, wall_run.scenario_gate_changes(), the walls
        under that footprint removed first). The walls left beside a wall
        or gate that Delete, Cut Units, Find's Delete or the Eraser removes
        (GH #340, wall_run.plan_removal_rewrites(), written by
        wall_run.apply_rewrites() or the Eraser's release), where a wall
        left with no neighbour takes the tower index 2 too. Find and
        Replace's rewrites of the walls beside a tile it turns into or out
        of a wall or gate, and a unit Replace turns into a wall from a
        non-wall, which takes the shape its new neighbours give it
        (TASK-584, wall_run.scenario_replace_rewrites(), written by
        wall_run.apply_replace_plan() after every replace_type()). A wall
        Paste Units or Paste Region lands takes the shape its new neighbours
        give it, and so do the walls beside a tile a pasted wall or gate
        newly covers (TASK-585, wall_run.scenario_paste_plan()), and every
        wall of a block copied through an id map (TASK-766, `rederive_all`).
        Also a selected wall flipped or
        turned in place (TASK-256), whose index is the element's image
        through mirror_tools.wall_index_image() (region_transform.
        plan_in_place()): AGENTS.md's *Selection transform* exception, under
        its own rationale, with this method's guard unchanged.

        The narrowest exception to AGENTS.md's "verbatim" rule,
        and the reason it is allowed at all: the game re-derives a wall's
        index from its neighbours, so writing the derived value converges
        with what the game will do rather than diverging from it. GH #266's
        second screenshot is the in-game observation behind that: the game
        drew towers where the file stored run indices, at lone walls and at
        the run ends beside each gap. Everything
        else about a wall still passes through verbatim, including
        `initial_animation_frame`, which is 0 on all 8193 corpus wall
        placements and is not touched here.

        Deliberately NOT a loosening of set_variant(): that method excludes
        walls on purpose, and that reasoning stands for *cycling* an
        author-chosen variant. This is a separate, narrower method whose
        value is derived, not picked.

        Scope, refused loudly rather than silently no-op'd like every other
        exception in that list: the rotation_variant_eligible() wall
        consts (walls plus Aqueduct, angle_count == 5: 9 in AoE2, 8 in
        Return of Rome) and an index in
        range(5). Gates are
        excluded by that predicate and must stay excluded -- they have
        angle_count == 1 and their orientation lives in the const.

        Always the literal integer, never a radian re-encoding: correct for
        the game either way and for DEscape's own render in both file
        classes. file_is_radian()'s classification keys on any NON-literal
        value, so a literal can never make a file radian, but overwriting
        the file's last radian value makes it integer-only: a move whose
        writes do that is planned `radian_flip` and goes wholesale
        (wall_run.MovePlan). A removal's or add's rewrites splice
        (TASK-031.44), and a flip there is caught by wall_verdict_flipped().
        """
        if not unit_sprites.rotation_variant_eligible(unit.unit_const):
            raise ValueError(
                f"unit_const {unit.unit_const} is not one of the wall consts whose `rotation` is "
                f"a neighbour-derived shape index: refusing to transform it"
            )
        if index not in range(5):
            raise ValueError(f"wall variant index must be 0..4, got {index!r}")
        player, position = self._locate(unit)
        self._maybe_capture_field_delta(player, position, unit)
        unit.rotation = float(index)
        self._written(player, position, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=lambda ws: ws.touched((unit,)))

    def set_cliff_frame(self, unit: Unit, frame: int) -> None:
        """Writes a cliff's shape frame to `rotation` and
        `initial_animation_frame`, for a Cliff drag's join rewrites (GH #44):
        an existing end cap or lone piece that gains a neighbour from the
        drag takes the frame the measured shape table gives its new
        neighbours at its own size (cliff_chain.ChainStroke.rewrites()); and
        for the end rewrites of a removal (GH #247, GH #286: a Cliff tool
        right-button stroke, an Eraser stroke with Cliffs ticked, or a
        Delete, Cut Units or Find and Replace Delete that removes a cliff):
        a survivor left joined to exactly one neighbour takes that arm's end
        cap at its own size (cliff_chain.erase_rewrites()).

        An exception to AGENTS.md's "verbatim" rule: the value is derived from the neighbours
        the piece now has, not picked. Unlike set_wall_variant()'s it converges with no game
        re-derivation (AoE2:DE keeps a written cliff frame), so this write is what joins the run
        in the game. Deliberately not a loosening of set_variant(), which still excludes cliffs.

        Scope, refused loudly rather than silently no-op'd: a cliff const,
        and a frame inside that const's own frame count and under 24 (with
        no install frame_count() falls back to the .dat's 25, and no family
        has a frame 24). Always the literal integer, and both fields
        together: they are equal on every corpus cliff. The const, x, y, z
        and reference_id are never touched.
        """
        if unit.unit_const not in unit_sprites.cliff_consts():
            raise ValueError(
                f"unit_const {unit.unit_const} is not a cliff const whose `rotation` is a "
                f"neighbour-derived shape frame: refusing to transform it"
            )
        limit = min(24, cliff_catalog.frame_count(unit.unit_const))
        if frame not in range(limit):
            raise ValueError(f"cliff frame must be 0..{limit - 1} for unit_const {unit.unit_const}, got {frame!r}")
        player, position = self._locate(unit)
        self._maybe_capture_field_delta(player, position, unit)
        unit.rotation = float(frame)
        unit.initial_animation_frame = int(frame)
        self._written(player, position, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=lambda ws: ws.touched((unit,)))

    def set_unit_const(self, unit: Unit, new_const: int) -> None:
        """Swaps a gate's or an object's `unit_const` for one of its own
        orientation siblings and re-anchors x/y so the footprint keeps the low
        corner it had.

        One of the two writers of a placed unit's const (replace_type() is the
        other, for Find and Replace only), and the guard below is what keeps
        AGENTS.md's gate rule enforced rather than merely documented: a const
        that is not in gate_orientation.orientation_siblings()' or
        object_orientation.orientation_siblings()' group (TASK-329) is refused
        loudly, the same contract set_rotation() has for a non-ANGLE const.

        **Re-anchoring is not optional.** A gate's four orientations have four
        different spans ((4, 1), (1, 4) and two 4x4 diagonals), a bridge's two
        axes (2, 3) and (3, 2), and every
        corpus placement sits at `tile + span/2` per axis, so passing x/y
        through verbatim would leave the gate half a footprint off its own
        tiles. span_low_corner() forward and render_units.span_anchor() back is that
        rule and its exact inverse, which is what makes four steps land on the
        original coordinates rather than drifting.

        `rotation` and `z` pass through verbatim. A gate's stored rotation is
        0.0 or the junk sentinel 7.0 and every sibling has angle_count == 1,
        so normalizing it here would be exactly the violation the hard rule
        names. A longhouse's index is a roof style its two orientations share.
        A DE bridge piece's frame is its end (TASK-705): the Selection
        transform writes the turned one right after, through set_variant().
        """
        siblings = gate_orientation.orientation_siblings(unit.unit_const)
        if siblings is None:
            siblings = object_orientation.orientation_siblings(unit.unit_const)
        if siblings is None or new_const not in siblings:
            raise ValueError(
                f"unit_const {unit.unit_const} cannot become {new_const}: a placed unit's const "
                f"may only change among a gate's or an object's own orientation siblings "
                f"({siblings if siblings is not None else 'this const has none'})"
            )
        player, index = self._locate(unit)
        self._maybe_capture_field_delta(player, index, unit)
        own, old = self._own_index(), own_tile_index.own_tile(unit)
        unit.x, unit.y = reanchored(unit, new_const)
        unit.unit_const = new_const
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(own, lambda ix: ix.moved(unit, old), walls=lambda ws: ws.touched((unit,)))

    def replace_refusal(
        self,
        unit: Unit,
        new_const: int,
        map_w: int,
        map_h: int,
        *,
        planned: Mapping[int, int] | None = None,
    ) -> str | None:
        """Why replace_type(unit, new_const) would raise, or None. Never mutates.

        `planned` maps reference_id -> target const for the rest of a batch,
        so the garrison checks read a host's or occupant's planned const: a
        batch pre-flighted here cannot raise midway (abort does not roll back)."""
        planned = planned or {}
        old_const = unit.unit_const
        if new_const == old_const:
            return "already that type"
        if not object_catalog.is_known_object(new_const):
            return f"unknown object type {new_const}"
        cliffs = unit_sprites.cliff_consts()
        if old_const in cliffs or new_const in cliffs:
            return "cliffs are not replaced"
        siblings = gate_orientation.orientation_siblings(old_const)
        if siblings is not None and new_const in siblings:
            return "same gate in another orientation (use Rotate)"
        if render_units.unit_tile_bounds(unit, map_w, map_h) is None:
            return "off the map"
        x, y = replaced_position(unit, new_const)
        span_x, span_y = terrain_palette.tile_span(new_const, render_units.NON_BUILDING_SPAN)
        x0, y0 = render_units._span_start(x, span_x), render_units._span_start(y, span_y)
        if x0 < 0 or y0 < 0 or x0 + span_x > map_w or y0 + span_y > map_h:
            return "new footprint leaves the map"
        name = object_catalog.display_name
        if unit.reference_id != -1:
            occupants = [
                planned.get(u.reference_id, u.unit_const)
                for u in self._garrison_map().get(unit.reference_id, ())
                if u is not unit
            ]
            reason = garrison.refusal(new_const, name(new_const), 0, occupants, name_of=name)
            if reason is not None:
                return reason
        host_ref = unit.garrisoned_in_id
        if host_ref != -1 and host_ref != unit.reference_id:
            host = next((u for tracked in self._tracked for u in tracked if u.reference_id == host_ref), None)
            if host is not None:
                host_const = planned.get(host_ref, host.unit_const)
                if not garrison.accepts(host_const, new_const):
                    return f"Garrison: {name(new_const)} cannot go inside {name(host_const)}"
        return None

    def replace_batch_refusals(self, units: Sequence[Unit], new_const: int, map_w: int, map_h: int) -> list[str | None]:
        """replace_refusal() for a whole Replace batch, aligned with `units`
        (None: will be replaced). Never mutates.

        Every round re-checks every unit against `planned` = the units that
        passed the round before, until the passing set repeats, so a host
        refused for its occupant's planned type is let back in once that
        occupant drops, and every reason is computed against the final set.
        A set seen before (two units that each pass only while the other is
        dropped) switches to shrink-only rounds, which always terminate; a
        unit dropped there that would pass alone gets BATCH_CONFLICT. The
        passing set is self-consistent: each member passes with the others
        planned, so the batch cannot raise midway."""
        pool = range(len(units))
        passing = list(pool)
        seen = {tuple(passing)}
        grow = True
        while True:
            planned = {units[i].reference_id: new_const for i in passing}
            reasons = [self.replace_refusal(units[i], new_const, map_w, map_h, planned=planned) for i in pool]
            nxt = [i for i in (pool if grow else passing) if reasons[i] is None]
            if nxt == passing:
                break
            if tuple(nxt) in seen:
                grow = False
                nxt = [i for i in passing if reasons[i] is None]
            seen.add(tuple(nxt))
            passing = nxt
        kept = set(passing)
        return [None if i in kept else (reasons[i] or BATCH_CONFLICT) for i in pool]

    def replace_type(
        self, unit: Unit, new_const: int, *, map_w: int, map_h: int, planned: Mapping[int, int] | None = None
    ) -> None:
        """Changes a placed unit's const in place, for Find and Replace (GH #144).

        The second exception to AGENTS.md's "a placed unit's unit_const never
        changes", with its scope enforced: replace_refusal()'s cases raise
        ValueError. Keeps reference_id, the list slot, player, z, status,
        caption, capture_flag and garrisoned_in_id. x/y stay verbatim on an
        axis whose span is unchanged (replaced_position()); rotation and
        initial_animation_frame follow replaced_rotation(), AGENTS.md's
        *Replace* verbatim exception. A batch passes its pre-flight's
        `planned`, so the guard checks the same final state in any order.
        The viewer re-derives the walls around a replaced unit in the same
        record (wall_run.scenario_replace_rewrites()); this method does not,
        so a batch script's Replace stays verbatim."""
        reason = self.replace_refusal(unit, new_const, map_w, map_h, planned=planned)
        if reason is not None:
            raise ValueError(f"cannot replace unit {unit.reference_id} with {new_const}: {reason}")
        player, index = self._locate(unit)
        self._maybe_capture_field_delta(player, index, unit)
        x, y = replaced_position(unit, new_const)
        rotation, frame = replaced_rotation(unit.unit_const, new_const, unit.rotation, unit.initial_animation_frame)
        own, old = self._own_index(), own_tile_index.own_tile(unit)
        unit.unit_const = new_const
        unit.x, unit.y = x, y
        unit.rotation = rotation
        unit.initial_animation_frame = frame
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(own, lambda ix: ix.moved(unit, old), walls=lambda ws: ws.touched((unit,)))

    def reassign(self, unit: Unit, new_player: int) -> None:
        """Moves `unit` to `new_player`'s list. Zero re-serialization: the
        unit's blob moves with it and stays non-None, since UnitStruct
        carries no player field of its own (finding 7) -- reassignment is a
        pure blob-list move.

        Deliberately not `unit.player = ...` (banned -- see this module's
        docstring on _check_alignment) or UnitManager.change_ownership(),
        both of which go through the same setter: it calls
        actions.unit_change_ownership(), which appends to the destination
        list and discards the unit's source position. That matters for
        undo: PlayerListSnapshot captures *both* affected player lists in
        full, so restoring a reassign puts the unit back at its exact
        original index, not merely its original owner. A naive
        remove-then-append inverse would restore ownership but produce a
        different byte layout than the original file.
        """
        self._refuse_inside_field_delta("reassign")
        if not 0 <= new_player <= 8:
            raise ValueError(f"new_player must be 0 (GAIA)..8, got {new_player}")
        player, index = self._locate(unit)
        if new_player == player:
            return
        blob = self._blobs[player][index]
        del self.loaded.unit_manager.units[player][index]
        del self._blobs[player][index]
        del self._tracked[player][index]
        state = self._states[player].pop(index)
        self.loaded.unit_manager.units[new_player].append(unit)
        self._blobs[new_player].append(blob)
        self._tracked[new_player].append(unit)
        self._states[new_player].append(state)
        self._reindex_pos_tail(player, index)
        self._pos[id(unit)] = (new_player, len(self._tracked[new_player]) - 1)
        # _garrison is deliberately untouched. Reassign changes which list a
        # unit lives in, not the set of units; reference_id is never written
        # after construction, and garrisoned_in_id only by set_garrisoned_in().
        # Resyncs the cached _player that render_units.py/unit_filter.py read for
        # colour -- reassign never touches it otherwise, since ownership here
        # is purely which list the unit lives in.
        self.loaded.unit_manager.update_unit_player_values()
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=lambda ws: ws.keys_moved())

    def swap_players(self, a: int, b: int) -> None:
        """Exchanges players `a` and `b`'s whole unit lists (Swap Players, GH
        #185): every unit of one goes to the other, each list keeping its
        order, as pure blob moves like reassign()'s. So a swap and a swap back
        are byte-identical, and the caller's begin_unit_edit([a, b]) snapshot
        undoes it exactly.

        P1..P8 only: GAIA has no slot to swap into, and GAIA-only objects never
        go to a player (GH #32). A GAIA-only object a player already holds moves
        with its player, which gives it to no logical player that lacked one.
        The garrison map stays: the set of units and every reference_id and
        garrisoned_in_id are unchanged.
        """
        self._refuse_inside_field_delta("swap_players")
        if not (1 <= a <= 8 and 1 <= b <= 8) or a == b:
            raise ValueError(f"swap_players() takes two different players in 1..8, got {a} and {b}")
        # Slice assignment, never rebinding: restore()'s trap 2 (the setter re-wraps in UuidList).
        for lists in (self.loaded.unit_manager.units, self._blobs, self._tracked, self._states):
            old_a = list(lists[a])
            lists[a][:] = lists[b]
            lists[b][:] = old_a
        self._reindex_pos_tail(a, 0)
        self._reindex_pos_tail(b, 0)
        # The cached _player render_units.py reads for colour; never the banned `unit.player` setter.
        self.loaded.unit_manager.update_unit_player_values()
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=lambda ws: ws.keys_moved())

    def set_garrisoned_in(self, unit: Unit, host_reference_id: int) -> None:
        """Puts `unit` inside the live unit whose reference_id is
        `host_reference_id`, or unloads it with -1 (GH #115). The one writer of
        an existing unit's garrisoned_in_id; add() sets it at construction only.

        Structural scope only, raised loudly like every other scoped mutator
        here: never inside a fields_only edit (_restore_field_delta() assumes
        no link moved), and when linking, never into itself, an unknown host,
        a host that is transitively inside `unit`, or for a `unit` that holds
        a garrison of its own. Type and capacity are garrison.refusal()'s, in
        the UI, so a batch script stays unvalidated as with add().

        Position is not touched: the viewer co-locates in the same edit.
        """
        self._refuse_inside_field_delta("set_garrisoned_in")
        player, index = self._locate(unit)
        old = unit.garrisoned_in_id
        if host_reference_id == old:
            return
        if host_reference_id != -1:
            self._check_garrison_link(unit, host_reference_id)
        if self._garrison is not None:
            bucket = self._garrison.get(old)
            if bucket is not None:
                bucket[:] = [u for u in bucket if u is not unit]
            self._garrison.setdefault(host_reference_id, []).append(unit)
        unit.garrisoned_in_id = host_reference_id
        self._written(player, index, unit)
        self._dirty = True
        self._bump_unit_gen(self._own_index(), walls=wall_override_state.noop)

    def _check_garrison_link(self, unit: Unit, host_reference_id: int) -> None:
        """set_garrisoned_in()'s linking scope. One walk builds the
        reference_id lookup; the first unit carrying a duplicated id wins."""
        if host_reference_id == unit.reference_id:
            raise ValueError(f"unit {unit.reference_id} cannot be garrisoned inside itself")
        by_ref: dict[int, Unit] = {}
        for tracked in self._tracked:
            for candidate in tracked:
                by_ref.setdefault(candidate.reference_id, candidate)
        if host_reference_id not in by_ref:
            raise ValueError(f"no unit has reference_id {host_reference_id} to garrison inside")
        seen: set[int] = set()
        link = host_reference_id
        while link != -1 and link not in seen:
            if link == unit.reference_id:
                raise ValueError(
                    f"unit {unit.reference_id} cannot go inside {host_reference_id}: that host is "
                    f"already inside it, which would make a garrison cycle"
                )
            seen.add(link)
            holder = by_ref.get(link)
            link = -1 if holder is None else holder.garrisoned_in_id
        # -1 is "inside nothing", so a unit whose own reference_id is -1 holds nothing.
        if unit.reference_id != -1 and self.referencing(unit):
            raise ValueError(
                f"unit {unit.reference_id} holds a garrison of its own, and nested garrisons are "
                f"not written. Unload it first"
            )

    def add(
        self,
        player: int,
        unit_const: int,
        x: float,
        y: float,
        z: float = 0.0,
        rotation: float = 0.0,
        status: int = 2,
        initial_animation_frame: int = 0,
        garrisoned_in_id: int = -1,
        caption_string_id: int = -1,
        caption_string: str = "",
        capture_flag: int = -1,
        reference_id: int | None = None,
    ) -> Unit:
        """Places a new unit for `player`. `rotation` is a pass-through
        parameter, not an edit operation -- storing a caller-supplied value
        on a newly placed unit is fine (this module's hard rule is about
        never *transforming* an existing unit's rotation, which nothing here
        does).

        Deliberately constructs Unit directly rather than calling
        UnitManager.add_unit()/clone_unit(): both use the same unreliable
        id generator this method replaces (see _reserve_reference_id), and
        clone_unit() delegates to add_unit() either way. Support-gating
        caption_string_id/caption_string for scenario versions that don't
        have them is unnecessary here: serialize()'s encoder packs only the
        fields the file's own UnitStruct has, the fallback commit's
        push_to_link() skips writing a field whose Support range excludes
        this scenario's version, and a version whose UnitStruct doesn't define the retriever
        at all simply has no such key in entry.retriever_map -- see
        _serialize_unit.

        The depoison() call (made by new_unit()) is load-bearing, not defensive: it's
        `Unit.__init__` itself, not the write path, that raises. Loading a
        version below caption_string_id's/caption_string's own
        Support(since=...) permanently replaces those two attributes on the
        *class* with a property whose setter raises
        UnsupportedAttributeError, and `Unit.__init__` assigns both
        unconditionally -- so this constructor call raises before
        commit-time gating ever gets a chance to matter, on any scenario
        below caption_string's Support(since=1.55), and on a *later*
        document of any version if an earlier one in the same process left
        the class poisoned. depoison() restores the class first every time,
        cheaply -- it's a walk of five classes -- rather than gating on
        whether it looks needed. Inside batch_adds() it is skipped: the block
        already ran it once and loads nothing that could re-poison.

        `reference_id` None mints one. An int is a same-document paste of a
        Unit Cut handing back the cut unit's own id (TASK-341), and raises
        unless `0 <= reference_id < next_unit_id` and no live unit holds it.
        The counter bound keeps every later mint above it (history is linear,
        and restore() rewinds the lists and the counter together); the live
        check keeps ids unique.
        """
        self._refuse_inside_field_delta("add")
        if not 0 <= player <= 8:
            raise ValueError(f"player must be 0 (GAIA)..8, got {player}")
        reference_id_given = reference_id is not None
        if reference_id is None:
            reference_id = self._reserve_reference_id()
        elif not 0 <= reference_id < self._next_unit_id or self.reference_id_in_use(reference_id):
            raise ValueError(
                f"reference_id {reference_id} is in use or outside 0..{self._next_unit_id - 1}, so it cannot be reused"
            )
        unit = new_unit(
            self.loaded._scenario.uuid,
            player,
            unit_const,
            x,
            y,
            reference_id,
            z=z,
            rotation=rotation,
            status=status,
            initial_animation_frame=initial_animation_frame,
            garrisoned_in_id=garrisoned_in_id,
            caption_string_id=caption_string_id,
            caption_string=caption_string,
            capture_flag=capture_flag,
            depoison=not self._batch_depoisoned,
        )
        if self._caption_trails and reference_id_given:
            self._carry_caption_trail(unit)
        own = self._own_index()
        self.loaded.unit_manager.units[player].append(unit)
        self._blobs[player].append(None)
        self._tracked[player].append(unit)
        self._states[player].append(unit_state(unit, self.supports_capture_flag, self.supports_caption))
        self._pos[id(unit)] = (player, len(self._tracked[player]) - 1)
        self._highest_ref_id = max(self._highest_ref_id, reference_id)
        if self._live_ref_ids is not None:
            self._live_ref_ids.add(reference_id)
        if self._garrison is not None:
            # Its own reference_id bucket needs no work here: anything
            # already pointing there is already in the map.
            self._garrison.setdefault(unit.garrisoned_in_id, []).append(unit)
        self._dirty = True
        self._has_added_units = True
        self._bump_unit_gen(own, lambda ix: ix.added((unit,)), walls=lambda ws: ws.added((unit,)))
        return unit

    def _carry_caption_trail(self, unit: Unit) -> None:
        """A Unit Cut paste keeps the cut unit's caption form: a removed unit
        with the same reference_id and caption text hands over its record
        (cut twins sharing both may swap forms; the game reads either)."""
        for old, text in list(self._caption_trails.values()):
            if old.reference_id == unit.reference_id and text == unit.caption_string and self._pos_hit(old) is None:
                self._caption_trails[id(unit)] = (unit, text)
                return

    @contextmanager
    def batch_adds(self):
        """A run of add() calls paying one library_compat.depoison() instead of
        one each: Paste Region's ~700 adds spent ~18 ms on that walk alone.
        add_many() doesn't fit that caller (one player, no z/status/garrison/
        captions/capture_flag per unit). Ids are still minted per add(), so a
        garrison remap by returned reference_id works as before.

        Safe because nothing inside the block loads a document, the only thing
        that re-poisons the classes (see add()'s docstring). Refused inside a
        fields_only edit, as add() is. Nesting keeps the outer block's state."""
        self._refuse_inside_field_delta("batch_adds")
        library_compat.depoison()
        outer = self._batch_depoisoned
        self._batch_depoisoned = True
        try:
            yield self
        finally:
            self._batch_depoisoned = outer

    def add_many(self, player: int, specs: Sequence, capture_flag: int = -1) -> list[Unit]:
        """Batch counterpart to add(): resolves _reserve_reference_id()'s
        cost (a walk of all nine player lists) once for the whole batch
        instead of once per unit. Used by descape/terrain_units.py's bulk
        tree/doodad placement, where a large Paint Can fill can add
        thousands of units in one gesture, and by descape/scatter.py.

        Each spec supplies exactly the fields terrain_units.UnitAddSpec
        carries (x, y, unit_const, rotation, initial_animation_frame); every
        other Unit field takes add()'s own default (z=0.0, status=2,
        garrisoned_in_id=-1, no caption) since nothing in this feature needs
        them to vary.

        Same depoison() reasoning as add(): the caption fields are assigned
        unconditionally in `Unit.__init__` for every unit in the batch.
        `capture_flag` applies to the whole batch, as add()'s does to one.
        """
        self._refuse_inside_field_delta("add_many")
        if not 0 <= player <= 8:
            raise ValueError(f"player must be 0 (GAIA)..8, got {player}")
        library_compat.depoison()
        next_id = max(self._next_unit_id, self._highest_ref_id_now() + 1)
        units = []
        for spec in specs:
            units.append(
                Unit(
                    player=player,
                    x=spec.x,
                    y=spec.y,
                    z=0.0,
                    reference_id=next_id,
                    unit_const=spec.unit_const,
                    status=2,
                    rotation=spec.rotation,
                    initial_animation_frame=spec.initial_animation_frame,
                    garrisoned_in_id=-1,
                    capture_flag=capture_flag,
                    caption_string_id=-1,
                    caption_string="",
                    uuid=self.loaded._scenario.uuid,
                )
            )
            next_id += 1
        base, own = len(self._tracked[player]), self._own_index()
        self.loaded.unit_manager.units[player].extend(units)
        self._blobs[player].extend([None] * len(units))
        self._tracked[player].extend(units)
        self._states[player].extend(unit_state(u, self.supports_capture_flag, self.supports_caption) for u in units)
        for offset, unit in enumerate(units):
            self._pos[id(unit)] = (player, base + offset)
        if units:
            self._highest_ref_id = max(self._highest_ref_id, next_id - 1)
            if self._live_ref_ids is not None:
                self._live_ref_ids.update(u.reference_id for u in units)
            if self._garrison is not None:
                # Every spec fixes garrisoned_in_id=-1, so this is one bucket.
                self._garrison.setdefault(-1, []).extend(units)
        self._next_unit_id = next_id
        self._dirty = True
        self._has_added_units = True
        self._bump_unit_gen(own, lambda ix: ix.added(units), walls=lambda ws: ws.added(units))
        return units

    def import_units(self, lists: Sequence[Sequence[dict]], next_unit_id: int) -> list[list[Unit]]:
        """Convert to .aoe2scenario's whole-document fill (GH #315): nine lists
        (GAIA..P8) of new_unit() keyword dicts, each carrying its own
        `reference_id`, appended in order. The only add path that keeps given
        ids, so it refuses outside its scope: a document that had units at
        construction, a second call, a negative or repeated id, or a
        garrison link to itself or to an id outside the imported set. The counter becomes
        max(next_unit_id, highest id + 1), so later adds never collide."""
        self._refuse_inside_field_delta("import_units")
        if len(lists) != 9:
            raise ValueError(f"import_units() takes 9 player lists, got {len(lists)}")
        if self._had_units_at_build or self._has_added_units or any(self._tracked) or any(self.loaded.unit_manager.units):
            raise ValueError("import_units() fills an empty document only")
        ids = [spec["reference_id"] for specs in lists for spec in specs]
        if any(not isinstance(i, int) or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("import_units() needs unique non-negative reference_ids")
        known = set(ids)
        bad = [
            s["reference_id"]
            for specs in lists
            for s in specs
            if s.get("garrisoned_in_id", -1) not in known | {-1} or s.get("garrisoned_in_id") == s["reference_id"]
        ]
        if bad:
            raise ValueError(f"import_units(): garrison links to the unit itself or outside the imported units on {bad[:5]}")
        library_compat.depoison()
        uuid = self.loaded._scenario.uuid
        out = []
        for player, specs in enumerate(lists):
            units = [new_unit(uuid, player, depoison=False, **spec) for spec in specs]
            self.loaded.unit_manager.units[player].extend(units)
            self._blobs[player].extend([None] * len(units))
            self._tracked[player].extend(units)
            self._states[player].extend(unit_state(u, self.supports_capture_flag, self.supports_caption) for u in units)
            out.append(units)
        self._rebuild_pos()
        self._garrison = None
        self._live_ref_ids = None
        self._highest_ref_id = max(ids, default=0)
        self._next_unit_id = max(next_unit_id, self._highest_ref_id + 1, self._next_unit_id)
        self._dirty = self._has_added_units = True
        self._bump_unit_gen()
        return out

    def remove_many(self, units: Sequence[Unit]) -> None:
        """Batch counterpart to remove(): builds the whole batch's garrison-
        reference set once, then deletes the batch from each touched player's
        three parallel lists, instead of remove()'s n x (_locate() scan +
        referencing() scan + del-with-tail-shift).

        Up to _REMOVE_BY_INDEX_MAX units, that is a del per unit in descending
        index order (the Draw stroke end's few trees), with _pos reindexed from
        the lowest removed index. Past it, or if a unit isn't tracked, it is
        one filtering pass per list: `[:] =` through UuidList re-wraps every
        unit in the list, ~5.6 ms on old-allies' 8,687 GAIA units whatever the
        batch size, while each del is a memmove of the list's tail.

        Raises the same UnitEditsUnavailableError as remove() if ANY unit in
        the batch is referenced by another unit's garrisoned_in_id, checked
        for the whole batch before anything is removed so a refusal never
        leaves it partially applied.
        """
        if not units:
            return
        self._refuse_inside_field_delta("remove_many")
        to_remove = {id(u) for u in units}
        reference_ids = {u.reference_id for u in units}
        referencing = [
            u
            for player_units in self.loaded.unit_manager.units
            for u in player_units
            if id(u) not in to_remove and u.garrisoned_in_id in reference_ids
        ]
        if referencing:
            raise UnitEditsUnavailableError(
                f"{len(units)} unit(s) in this batch are referenced by garrisoned_in_id on "
                f"{len(referencing)} other unit(s): refusing to remove any of them"
            )

        by_index = self._removal_indices(units) if len(to_remove) <= _REMOVE_BY_INDEX_MAX else None
        # The units that actually leave: the filter pass below quietly skips an untracked one.
        own, gone = self._own_index(), list(units) if by_index is not None else []
        for unit in units:
            self._pos.pop(id(unit), None)
        if by_index is not None:
            for player, indices in by_index.items():
                manager_units = self.loaded.unit_manager.units[player]
                blobs, tracked, states = self._blobs[player], self._tracked[player], self._states[player]
                # Descending, so each del leaves the lower indices still to come in place.
                for i in sorted(indices, reverse=True):
                    del manager_units[i]
                    del blobs[i]
                    del tracked[i]
                    del states[i]
                self._reindex_pos_tail(player, min(indices))
        else:
            for player, tracked in enumerate(self._tracked):
                keep = [i for i, u in enumerate(tracked) if id(u) not in to_remove]
                if len(keep) == len(tracked):
                    continue
                gone.extend(u for u in tracked if id(u) in to_remove)
                manager_units = self.loaded.unit_manager.units[player]
                blobs = self._blobs[player]
                manager_units[:] = [manager_units[i] for i in keep]
                blobs[:] = [blobs[i] for i in keep]
                tracked[:] = [tracked[i] for i in keep]
                states = self._states[player]
                states[:] = [states[i] for i in keep]
                # Reindexed per player this loop actually rewrote, which is not
                # the set begin_unit_edit() declared: the pass runs over all nine
                # lists regardless of what the caller named.
                self._reindex_pos_tail(player, 0)
        self._drop_garrison_entries(units)
        self._highest_ref_id_stale = True
        self._live_ref_ids = None
        self._dirty = True
        self._bump_unit_gen(own, lambda ix: ix.removed(gone), walls=lambda ws: ws.removed(gone))

    def _removal_indices(self, units: Sequence[Unit]) -> dict[int, set[int]] | None:
        """remove_many()'s del-by-index plan: player -> the batch's indices
        in that list, from _pos. None if a unit isn't tracked, which the
        whole-list rewrite quietly skips."""
        by_index: dict[int, set[int]] = {}
        for unit in units:
            entry = self._pos_hit(unit)
            if entry is None:
                return None
            by_index.setdefault(entry[0], set()).add(entry[1])
        return by_index

    def referencing(self, unit: Unit) -> list[Unit]:
        """Every OTHER unit whose garrisoned_in_id points at `unit`'s
        reference_id -- the dangling-reference guard remove() enforces,
        factored out (phase 3.5b's b2.4) so a bulk delete's pre-flight over
        a whole selection and remove()'s own single-unit guard read the same
        check rather than two copies drifting apart. Trigger effects may
        also reference a unit's id, but Triggers may not even be parsed, so
        that case stays documented as unhandled (plan open question 3), not
        covered here.

        Answered off the garrison reverse-map rather than a nine-list scan.
        The `u is not unit` self-exclusion is verbatim from the scan it
        replaces: a unit whose own garrisoned_in_id equals its own
        reference_id must not block its own deletion.
        """
        return [u for u in self._garrison_map().get(unit.reference_id, ()) if u is not unit]

    def remove(self, unit: Unit) -> None:
        """Deletes `unit`. Deliberately not UnitManager.remove_unit(), which
        scans all 9 lists and reads unit.player -- this already knows the
        list from _locate()."""
        self._refuse_inside_field_delta("remove")
        player, index = self._locate(unit)
        referencing = self.referencing(unit)
        if referencing:
            raise UnitEditsUnavailableError(
                f"Unit reference_id {unit.reference_id} is referenced by garrisoned_in_id "
                f"on {len(referencing)} other unit(s): refusing to remove it"
            )
        own = self._own_index()
        del self.loaded.unit_manager.units[player][index]
        del self._blobs[player][index]
        del self._tracked[player][index]
        del self._states[player][index]
        del self._pos[id(unit)]
        self._reindex_pos_tail(player, index)
        self._drop_garrison_entries([unit])
        self._highest_ref_id_stale = True
        self._live_ref_ids = None
        self._dirty = True
        self._bump_unit_gen(own, lambda ix: ix.removed((unit,)), walls=lambda ws: ws.removed((unit,)))

    # -- undo/redo support ---------------------------------------------------

    def _capture(self, players: Sequence[int]) -> UnitSnapshot:
        """Copies each player's live lists, reusing the last capture's tuple for
        any list that still holds the same objects in order, so consecutive
        records share them; state tuples come from _states, never recomputed."""
        manager = self.loaded.unit_manager
        snapshots = {}
        for p in players:
            last = self._last_capture.get(p)
            live, blobs, states = manager.units[p], self._blobs[p], self._states[p]
            if last is None:
                pls = PlayerListSnapshot(units=tuple(live), blobs=tuple(blobs), states=tuple(states))
            else:
                pls = PlayerListSnapshot(
                    units=last.units if _same_items(last.units, live) else tuple(live),
                    blobs=last.blobs if _same_items(last.blobs, blobs) else tuple(blobs),
                    states=last.states if _same_items(last.states, states) else tuple(states),
                )
            self._last_capture[p] = snapshots[p] = pls
        return UnitSnapshot(players=snapshots, next_unit_id=self._next_unit_id, dirty=self._dirty)

    def restore(self, snapshot: UnitSnapshot | UnitFieldSnapshot, splice_index: bool = True) -> None:
        """Put the document back to `snapshot`. The single place any undo/
        redo writes to the model, mirroring TriggerEditModel.restore().

        A whole-list snapshot rewrites only each list's window between the
        common identity prefix and suffix (restore_window()), writes the state
        of every window unit and of each other unit whose state tuple is not
        the snapshot's, splices _pos and passes the own-tile index those
        deltas. `splice_index=False` is for the rollback paths, which run
        after direct field writes the index never saw: it is left to rebuild."""
        self._check_alignment()
        # A kept state may carry a capture flag read before another document
        # poisoned the class, and assigning it back would raise.
        library_compat.depoison()
        if isinstance(snapshot, UnitFieldSnapshot):
            for entry in snapshot.entries.values():
                self._check_state(entry.player, entry.unit, self._states[entry.player][entry.index])
            self._restore_field_delta(snapshot, splice_index)
            return
        own = self._own_index() if splice_index else None
        # Before any write: a drifted _states raises here rather than skipping a needed write below.
        self._check_states(snapshot.players)
        manager = self.loaded.unit_manager
        windows, moved, departing, arriving = {}, [], {}, {}
        for player, pls in snapshot.players.items():
            tracked, states = self._tracked[player], self._states[player]
            lo, live_hi, target_hi = windows[player] = restore_window(tracked, pls.units)
            for i, j in changed_outside(states, pls.states, windows[player]):
                moved.append((tracked[i], own_tile_index.own_tile(tracked[i])))
                _set_unit_state(tracked[i], pls.states[j])
            departing.update((id(tracked[i]), (tracked[i], states[i])) for i in range(lo, live_hi))
            arriving.update((id(pls.units[j]), (pls.units[j], pls.states[j])) for j in range(lo, target_hi))
        # Across all restored players: a reassign leaves one window and joins another.
        for key, (unit, state) in arriving.items():
            held = departing.get(key)
            if held is not None and held[1] is not state:
                moved.append((unit, own_tile_index.own_tile(unit)))
            # Always written: a unit that left the lists kept whatever fields it had then.
            _set_unit_state(unit, state)
        leaving = [unit for key, (unit, _) in departing.items() if key not in arriving]
        joining = [unit for key, (unit, _) in arriving.items() if key not in departing]
        for player, pls in snapshot.players.items():
            lo, live_hi, target_hi = windows[player]
            # Trap 2 (plan): slice assignment, never manager.units = [...], whose
            # setter re-wraps in UuidList and pads to 9. Windowed: UuidList re-stamps what it takes.
            manager.units[player][lo:live_hi] = pls.units[lo:target_hi]
            self._blobs[player][:] = pls.blobs
            self._tracked[player][:] = pls.units
            self._states[player][:] = pls.states
            self._last_capture[player] = pls
        # Trap 1 (plan): restore _player by direct assignment or
        # update_unit_player_values(), never the banned `player` property.
        manager.update_unit_player_values()
        for unit in leaving:
            del self._pos[id(unit)]
        for player, (lo, live_hi, target_hi) in windows.items():
            if lo < live_hi or lo < target_hi:
                self._reindex_pos_tail(player, lo, target_hi if live_hi == target_hi else None)
        self._garrison = None
        self._highest_ref_id_stale = True
        self._live_ref_ids = None
        self._next_unit_id = snapshot.next_unit_id
        self._dirty = snapshot.dirty
        if own is None or len(leaving) + len(joining) + len(moved) > RESTORE_INDEX_SPLICE_MAX:
            self._bump_unit_gen()
            return

        def delta(index) -> None:
            # removed() finds each leaving unit at its current own tile, which nothing above wrote.
            index.removed(leaving)
            for unit, old in moved:
                index.moved(unit, old)
            index.added(joining)

        self._bump_unit_gen(own, delta)

    def rollback_to(self, lists: Sequence[Sequence[Unit]]) -> None:
        """Abandons the open whole-list edit and puts the document back to
        its begin_unit_edit(range(9)) snapshot: a failed script run's way
        back (descape/scripting.py). `lists` is the nine unit lists as they
        were at that begin.

        Unlike restore(), it realigns first: manager.units and the tracked
        lists are rewritten from `lists`, so a list changed around the model
        (an append, a del, the banned `unit.player =` setter) cannot trip the
        alignment gate. Raises, changing nothing, unless a whole-list edit
        covering all nine players is open.
        """
        snapshot = self._pending
        if not isinstance(snapshot, UnitSnapshot) or len(lists) != 9 or set(snapshot.players) != set(range(9)):
            raise RuntimeError("rollback_to() needs an open begin_unit_edit(range(9)) and nine unit lists")
        self._pending = None
        manager = self.loaded.unit_manager
        for player, units in enumerate(lists):
            # Slice assignment, never rebinding: restore()'s trap 2.
            manager.units[player][:] = list(units)
            self._tracked[player][:] = list(units)
        # A failed run may have written fields directly, so restore()'s state check would raise.
        self._rebuild_states()
        self._rebuild_pos()
        self._garrison = None
        self._highest_ref_id_stale = True
        self._live_ref_ids = None
        self.restore(snapshot, splice_index=False)

    def _restore_field_delta(self, snapshot: UnitFieldSnapshot, splice: bool) -> None:
        """restore()'s delta counterpart (Batch D's D6): puts back the state
        and blob of exactly the units `snapshot` names, keyed by identity
        rather than by re-walking any player list.

        Skips the _pos splice/update_unit_player_values()/the garrison drop
        that the whole-list branch above needs: a fields_only edit's own
        precondition, enforced by _refuse_inside_field_delta() on every
        membership mutator, is that no unit's membership, order or
        garrisoned_in_id ever moved while this snapshot was live. `splice`
        False (a rollback) leaves the own-tile index and wall state to rebuild."""
        own, moves = self._own_index() if splice else None, []
        for entry in snapshot.entries.values():
            moves.append((entry.unit, own_tile_index.own_tile(entry.unit)))
            _set_unit_state(entry.unit, entry.state)
            self._blobs[entry.player][entry.index] = entry.blob
            self._states[entry.player][entry.index] = entry.state
        self._dirty = snapshot.dirty
        touched = [unit for unit, _ in moves]
        self._bump_unit_gen(
            own,
            lambda ix: [ix.moved(unit, old) for unit, old in moves],
            walls=(lambda ws: ws.touched(touched)) if splice else None,
        )

    def begin_unit_edit(self, players: Sequence[int], fields_only: bool = False) -> None:
        """Snapshot before mutating. `players` is the caller's declaration of
        which player list(s) the upcoming edit will touch: one of
        set_position/set_rotation/set_unit_const/add/remove, or both of
        reassign's source and destination. Pairs with exactly one
        commit_unit_edit(), abort_unit_edit() or rollback_unit_edit().

        Must be called *before* the mutation -- there is no way to recover
        the "before" state afterwards.

        `fields_only` (Batch D's D6): True opens a UnitFieldSnapshot instead
        of capturing `players`' whole lists up front -- cheap for a single-
        or few-unit edit that only ever calls set_position/set_rotation/
        set_unit_const/set_status/set_capture_flag/set_wall_variant, which
        is exactly what add/remove/reassign are then refused for
        (_refuse_inside_field_delta()) until this edit commits or aborts.
        `players` is unused in this mode
        (nothing is captured up front) but still required, so a caller can't
        silently drop the declaration when flipping this flag.
        """
        if self._pending is not None:
            raise RuntimeError("begin_unit_edit() called while an edit was already in progress")
        self._pending = UnitFieldSnapshot(dirty=self._dirty) if fields_only else self._capture(players)

    def abort_unit_edit(self) -> None:
        """Discards the in-progress snapshot without recording. Does not roll
        the document back: call rollback_unit_edit() for that."""
        self._pending = None

    def rollback_unit_edit(self) -> None:
        """Closes the open edit unrecorded and puts the document back to its
        begin_unit_edit() snapshot: a one-shot tool edit that raised partway
        (TASK-503). The edit is closed first, so a restore() its alignment
        gate refuses (raising, changing nothing) cannot wedge the next one."""
        snapshot = self._pending
        if snapshot is None:
            raise RuntimeError("rollback_unit_edit() called with no edit in progress")
        self._pending = None
        # The raise may have followed a direct field write, which restore()'s state check would refuse.
        self._rebuild_states()
        # A direct x/y write under an unmoved unit_gen would make the index's delta raise drift.
        self.restore(snapshot, splice_index=False)

    def commit_unit_edit(self, label: str, history: EditHistory, push: bool = True) -> UnitDiffRecord:
        """Closes the pair opened by begin_unit_edit() and, by default,
        pushes one record onto `history`. Takes the history rather than
        returning the record for the caller to push, so the single-history
        contract (any mutation that sets model dirtiness must push a record)
        cannot be forgotten at a call site.

        `push=False` is for a caller that folds this record into a
        CompositeDiffRecord: region paste, Draw's terrain units and Mirror Map
        (with a tile record, so one gesture is one Ctrl+Z) and Find and
        Replace's Replace that also retargets trigger type filters (GH #144,
        with a trigger record). That
        caller must push the composite itself (via push_composite_record()) --
        passing push=False and then never pushing anything is the
        single-history contract's hole reopened. A compass drag (TASK-548) is
        the other caller: it folds the record into the newest one through
        merged_field_record() and EditHistory.replace_top(), or pushes it.
        """
        if self._pending is None:
            raise RuntimeError("commit_unit_edit() called with no edit in progress")
        before = self._pending
        self._pending = None
        if isinstance(before, UnitFieldSnapshot):
            after = self._capture_field_delta_after(before)
        else:
            after = self._capture(list(before.players))
            _drop_unchanged_players(before, after)
        record = UnitDiffRecord(label, before, after)
        if push:
            history.push_unit_record(record)
        return record

    def settle_unchanged(self, record: UnitDiffRecord) -> None:
        """For a whole-list `record` just committed with push=False: every
        player whose units and states ended as they began gets its `before`
        blobs back and leaves the record, so an edit that returned to where
        it started (a unit moved away and back, one added then removed)
        keeps the file's own bytes and records nothing. With no player left,
        the id counter and the dirty flag go back to the edit's start too,
        since no record will ever restore them. The caller must have checked
        that nothing outside UnitState changed (descape/scripting.py does)."""
        before, after = record.before, record.after
        if not isinstance(before, UnitSnapshot):
            raise RuntimeError("settle_unchanged() takes a whole-list unit record")
        for player in list(before.players):
            then, now = before.players[player], after.players[player]
            if _same_items(then.units, now.units) and then.states == now.states:
                # _states already holds `now`'s states, equal to `then`'s.
                self._blobs[player][:] = list(then.blobs)
                del before.players[player]
                del after.players[player]
        if not before.players:
            self._next_unit_id = before.next_unit_id
            self._dirty = before.dirty

    def _capture_field_delta_after(self, before: UnitFieldSnapshot) -> UnitFieldSnapshot:
        """commit_unit_edit()'s delta counterpart to _capture(): builds
        `after` from `before`'s own key list, in the same order, rather than
        re-walking any player list -- the O(touched units) half of Batch D's
        D6."""
        after = UnitFieldSnapshot(dirty=self._dirty)
        for key, entry in before.entries.items():
            unit = entry.unit
            after.entries[key] = UnitFieldRecord(
                player=entry.player,
                index=entry.index,
                unit=unit,
                state=self._states[entry.player][entry.index],
                blob=self._blobs[entry.player][entry.index],
            )
        return after

    # -- serialization -------------------------------------------------------

    def _check_alignment(self) -> None:
        """Refuses to serialize/restore if a player's live unit list no
        longer matches what this model tracked -- the same alignment gate
        TriggerEditModel._check_alignment() enforces, and for the same
        reason: a bypassed mutation (e.g. the banned `unit.player =` setter)
        would otherwise splice a real blob into the wrong player's section
        and produce a file that loads fine and is wrong.

        It is also where the three derived structures (_pos, _garrison,
        _highest_ref_id) carry their invariant, rather than in a comment
        asking each operation to be maintained correctly."""
        live = self.loaded.unit_manager.units
        aligned = len(live) == len(self._tracked) and all(
            len(a) == len(b) and all(x is y for x, y in zip(a, b, strict=True)) for a, b in zip(live, self._tracked, strict=True)
        )
        if not aligned:
            raise RuntimeError(
                "The unit lists changed behind the model's back (e.g. via the banned "
                "`unit.player = ...` setter, or UnitManager.add_unit/remove_unit/"
                "change_ownership), so every blob's index mapping is untrustworthy"
            )
        self._check_derived()

    def _check_derived(self) -> None:
        """The invariant every _pos/_garrison/_highest_ref_id maintenance
        step has to preserve, named per structure so a failure says which one
        drifted rather than only that something did."""
        tracked_total = sum(len(tracked) for tracked in self._tracked)
        if len(self._pos) != tracked_total:
            raise RuntimeError(
                f"_pos holds {len(self._pos)} entries but the model tracks {tracked_total} units. "
                f"An operation leaked or dropped a position entry, and a recycled id() would then "
                f"resolve to the wrong unit"
            )
        for player, tracked in enumerate(self._tracked):
            for index, unit in enumerate(tracked):
                if self._pos.get(id(unit)) != (player, index):
                    raise RuntimeError(
                        f"_pos maps reference_id {unit.reference_id} to "
                        f"{self._pos.get(id(unit))}, but it is tracked at ({player}, {index}). "
                        f"An operation left a stale index behind"
                    )
        if self._garrison is not None:
            fresh = self._build_garrison_map()
            # By per-bucket identity membership, not list order: add() appends
            # to a bucket whose other members may sit in an earlier player's list.
            spliced_keys = {key for key, bucket in self._garrison.items() if bucket}
            fresh_keys = {key for key, bucket in fresh.items() if bucket}
            drifted = spliced_keys != fresh_keys or any(
                sorted(id(u) for u in self._garrison[key]) != sorted(id(u) for u in fresh[key]) for key in fresh_keys
            )
            if drifted:
                raise RuntimeError(
                    "_garrison no longer matches a fresh walk of the unit lists. An operation "
                    "changed which units carry which garrisoned_in_id without splicing the "
                    "reverse-map"
                )
        if not self._highest_ref_id_stale:
            actual = _highest_reference_id(self.loaded.unit_manager)
            if self._highest_ref_id != actual:
                raise RuntimeError(
                    f"_highest_ref_id is {self._highest_ref_id} but the highest live "
                    f"reference_id is {actual}. An operation moved the maximum without raising "
                    f"the cache or marking it stale"
                )
        if self._live_ref_ids is not None:
            fresh_ids = {u.reference_id for units in self.loaded.unit_manager.units for u in units}
            if self._live_ref_ids != fresh_ids:
                raise RuntimeError(
                    "_live_ref_ids no longer matches a fresh walk of the unit lists. An operation "
                    "changed which reference_ids are live without updating or dropping the set"
                )

    def serialize(self) -> bytes:
        """The whole players_units array, ready to splice into the
        decompressed body at units_block_offset.

        Clean units splice their original blob; a reassign-only or
        remove-only edit re-encodes nothing, since neither changes any unit's
        own bytes. Each dirty or added unit is packed by _encode_unit_values()
        straight off the live Unit, with no library commit. Counts are always
        regenerated from len(blobs).

        The whole save falls back to _serialize_via_commit() when the file's
        structure has no codec, or when any dirty unit holds a value the
        encoder raises on or would pack where the library's commit would not
        (_EncodeParityError). The commit then writes the same bytes or raises
        the library's own error, so a bad value gets no new failure mode and
        no silent write. Dirty slots stay None afterwards: undo snapshots hold
        blob slots, and re-encoding a handful of units per save costs
        microseconds.
        """
        self._check_alignment()
        self._check_states(range(9))
        codec = self._codec
        if any(blob is None for blobs in self._blobs for blob in blobs):
            if codec is None:
                return self._serialize_via_commit()
            # Same depoison() reasoning as add(): a poisoned class's property
            # getter shadows the instance's caption_string, so reading it raises.
            library_compat.depoison()
        parts: list[bytes] = []
        try:
            for blobs, tracked in zip(self._blobs, self._tracked, strict=True):
                parts.append(_UNIT_COUNT_STRUCT.pack(len(blobs)))
                for blob, unit in zip(blobs, tracked, strict=True):
                    parts.append(blob if blob is not None else _encode_unit(codec, self._int_positions, unit, self._caption_trails))
        except (struct.error, OverflowError, ValueError, TypeError, AttributeError):
            return self._serialize_via_commit()
        return b"".join(parts)

    def _serialize_via_commit(self) -> bytes:
        """serialize() through the library: a link-narrowed manager.commit()
        and _serialize_unit() of each dirty slot. serialize()'s fallback, and
        the oracle its encoder is tested against. Commits only if at least
        one blob is dirty. On a fast load the commit first builds a default
        UnitStruct for every unit in the file, which is why it is not the
        default writer.
        """
        self._check_alignment()
        manager = self.loaded.unit_manager
        needs_commit = any(blob is None for blobs in self._blobs for blob in blobs)

        entries_by_player = None
        if needs_commit:
            # Same depoison() reasoning as add(): commit()'s push_to_link
            # reads caption_string back via getattr, and a poisoned class's
            # property getter is a data descriptor that shadows the real
            # instance attribute, raising ScenarioWritingError for any dirty
            # unit if a lower-version document was loaded earlier in this
            # process.
            library_compat.depoison()
            # A whole-manager-scoped, but link-name-narrowed, commit is what
            # rebuilds each player's unit structs when units were added or
            # removed (fact 11: selecting the link by name is what keeps this
            # from also reading/advancing next_unit_id). Its output for clean
            # units is ignored -- only the dirty ones are read back out of it.
            manager.commit(link_list=[_player_units_link(manager)])
            players_units = self.loaded._scenario.sections["Units"].retriever_map["players_units"].data
            entries_by_player = [pu.retriever_map["units"].data for pu in players_units]
            for player, (entries, blobs) in enumerate(zip(entries_by_player, self._blobs, strict=True)):
                if len(entries) != len(blobs):
                    raise RuntimeError(
                        f"Player {player}: committed {len(entries)} unit structs but the "
                        f"model tracks {len(blobs)} blobs: an operation bypassed the "
                        f"model's own API"
                    )
                # The commit re-slotted every unit. A no-op since 0.9.3 links
                # capture_flag; see unlinked_fields for why the call stays.
                unlinked_fields.push(Unit, self._tracked[player], entries)

        parts: list[bytes] = []
        for player, blobs in enumerate(self._blobs):
            parts.append(_UNIT_COUNT_STRUCT.pack(len(blobs)))
            for index, blob in enumerate(blobs):
                if blob is not None:
                    parts.append(blob)
                else:
                    entry = entries_by_player[player][index]
                    caption = entry.retriever_map.get(unit_caption.FIELD)
                    trail = caption is not None and _trail_for(self._caption_trails, self._tracked[player][index], caption.data)
                    parts.append(_serialize_unit(entry, trail))
        return b"".join(parts)
