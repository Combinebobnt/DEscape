"""v2's write path: patch the terrain struct array directly in the original
decompressed body and recompress, rather than going through
AoE2ScenarioParser's own commit()/write_to_file().

Why not the library's own write path -- confirmed this way, not assumed:
re-serializing Map/Units through AoE2ScenarioParser's managers and writing via
write_to_file() was tested directly against every example file in this repo.
It fails on 10 of 12: two versions crash entirely (a class-level property-
disabling bug in the library that persists across scenario instances loaded in
the same process -- this tool routinely loads several versions back-to-back,
so that's not an edge case here), and the other eight "succeed" but produce a
body that isn't byte-identical to the original even with zero edits (e.g. a
str16 field silently drops a trailing NUL). None of that is a bug worth
chasing upstream -- it's the general shape of "reserialize through an object
model that wasn't written to be byte-for-byte."

What works, confirmed on the full example corpus, is two separate guarantees.
The *decompressed content* is byte-identical for a zero-edit round trip on
every file: never touch the parsed object graph's serialization at all. Take
the *original* decompressed body (kept verbatim since load, see
scenario_io.LoadedScenario), overwrite only the terrain struct array's bytes
from the current (possibly edited) in-memory tile values, recompress with the
same zlib call AoE2ScenarioParser itself uses, and concatenate after the
verbatim original header. Everything else in the file -- every other Map
retriever, Units, the never-parsed trigger tail -- passes through as pure
untouched bytes. The *raw compressed file* is byte-identical for a zero-edit
round trip too, but not via recompression: re-deflating identical
decompressed bytes does not reliably reproduce the original compressed
stream (a different encoder/level/version upstream produces a
semantically-identical but bit-different DEFLATE stream for the same input).
Instead, when nothing patched anything, the write path reuses
scenario.original_compressed_body verbatim instead of recompressing.

Phase 4b extends that same shape one level down rather than replacing it.
Triggers still splice verbatim by default; a document with actual trigger edits
swaps in descape/trigger_model.py's serialization of the Triggers section,
which itself splices back the original bytes of every trigger the user did not
touch. So the "never re-serialize what wasn't edited" rule above holds at
per-trigger granularity too, and a save with no trigger edits is byte-for-byte
what this module produced before phase 4b existed.

The Map Options panel's scalars are the same rule again, one level smaller:
every one is fixed-width, so each is an in-place byte patch that shifts no
offset, and a document whose options were only browsed patches nothing at all.

Messages mode is the first exception to "every mapped field is fixed-width,
so no patch shifts an offset": a message field is a length-prefixed string,
so _patch_messages() is a splice, not an in-place overwrite. It is applied
*last*, to the fully-assembled body -- Messages sits upstream (section 3 of
13) of every offset the terrain/options/units/triggers patches above use, so
running it last means all of those still land at their original,
pre-splice offsets; only the Messages splice itself has to move bodily.

Phase 3.5a adds a third level, the same shape as Triggers: Units still splice
verbatim by default; a document with actual unit edits swaps in
descape/unit_model.py's serialization, which splices back the original bytes
of every unit the user did not touch. The one place library output actually
reaches the file is that module's caption encoder (the library always appends
a NUL to a unit's caption_string; the game's editor writes none, and a game
resave keeps a loaded caption's NUL, so each unit keeps its own form) --
everything else here still deals in raw bytes only. Both the Units and
Triggers sections can change length in the same save, so _assemble_body() is
the one place that concatenates the (possibly resized) Units section, the
(possibly resized) Triggers section, and everything around them in a single
step, cut at original load-time offsets rather than offsets derived from each
other.

The civ/architecture maintainer plan's Step B adds a second resizing splice,
_patch_player_data_1() (civilization/architecture_set on a scenario version
1.56+ file, a length-prefixed str16 like a message field): DataHeader sits
*before* Messages in the body, not after, so it needs the opposite ordering
rule -- run everything above it while it is still at its original length,
then apply Messages, then apply this one last of all. The general rule this
generalizes to, for any future resizing step: fixed-offset patches run
first, then resizing splices in *descending* offset order (Messages, the
higher offset, before player_data_1, offset 0) -- each splice needs every
offset used by an earlier step to still be valid, which only holds if
nothing upstream of that step has shifted yet.

GH #57's per-player disable lists are the first step to land in the *middle*
of that descending order rather than at one end, and so the first real test
of the rule rather than a restatement of it: the region sits at the front of
the Options section, below Units/Triggers and above Messages, so
_patch_disables() runs after _assemble_body() and before _patch_messages().
Three splices can now apply in one save, which is what
tests/test_disables_write_path.py's combined case exists to pin.

GH #126's AI personality adds two more, so the full order after the
fixed-offset patches (which include each edited player's ai_type byte) is:
_assemble_body() (Units/Triggers), _patch_ai_library() (the Files library,
which ends the body, so it is addressed from the end), _patch_disables()
(front of Options), _patch_personality() (PlayerDataTwo's ai_names/ai_files,
below Options and above Messages), _patch_messages(), then
_patch_player_data_1() (offset 0).

GH #216's script filename adds two more, one at each end. The full order is
now: _assemble_body(), _patch_script_file_path() (Files.script_file_path,
translated by the assemble shift like the library below it),
_patch_ai_library(), _patch_script_name() (Map.script_name, below Options and
above Units), _patch_disables(), _patch_personality(), _patch_messages(), then
_patch_player_data_1().

TASK-333's water definition adds _patch_map_strings(), the Map string front
from its first marker through map_color_mood, which TASK-238's colour mood
shares. It sits just below
Map.script_name, so it runs right after _patch_script_name() and before
_patch_disables(). Like every splice from _patch_script_name() on, it is
upstream of the terrain block, so it counts toward the terrain offset's
shift.

See tests/test_write_path.py, tests/test_trigger_write_path.py,
tests/test_units_write_path.py, and tests/test_player_write_path.py for the
evidence.
"""

from __future__ import annotations

import os
import shutil
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

from descape import game_dataset, legacy_write, scenario_format
from descape.messages_model import MessagesEditModel
from descape.option_fields import label_for
from descape.options_model import (
    MAP_STRING_FIELDS,
    OptionsEditModel,
    allied_victory_write_supported,
    diplomacy_write_supported,
    disables_write_supported,
    map_strings_write_supported,
    options_write_supported,
    personality_custom_supported,
    personality_write_supported,
    player_count_write_supported,
    players_write_supported,
    script_name_write_supported,
)
from descape.scenario_io import (
    _LAYER_OFFSET,
    _LAYER_STRUCT,
    TEMPLATE_DIR,
    LoadedScenario,
    is_workshop_subscribed,
    names_workshop_subscribed,
    resolve_detecting_loops,
)
from descape.trigger_model import TriggerEditModel
from descape.unit_model import UnitEditModel

# Options.number_of_triggers and FileHeader.trigger_count. Both are their own
# section's *last* retriever in every DE structure version, library and repo, so each is
# addressed as "the 4 bytes ending where that section ends". v1.21 has neither
# (LoadedScenario.has_trigger_counters), and both patches refuse there.
_TRIGGER_COUNT_STRUCT = struct.Struct("<I")

# DataHeader.next_unit_id_to_place, the leading u32 of decompressed_body
# (plan finding 8) -- the same fact descape/unit_model.py's UnitEditModel
# reads at construction, duplicated here as a plain offset-0 patch the same
# way _TRIGGER_COUNT_STRUCT is duplicated per module rather than shared.
_NEXT_UNIT_ID_STRUCT = struct.Struct("<I")

# Map.map_width/map_height, the two s32 immediately before the terrain block
# (see descape/scenario_new.py's module docstring for why that holds).
_MAP_SIZE_STRUCT = struct.Struct("<ii")


class WriteBlockedError(Exception):
    """Raised instead of writing, e.g. for the mods/subscribed/ guard or an
    unsupported (terrain_write_supported=False) file."""


class LegacyFormatReadOnly(WriteBlockedError):
    """A pre-DE .scn/.scx/.scx2 document (TASK-429) given to a writer that never writes one."""


class LegacyEditNotAllowed(WriteBlockedError):
    """A pre-DE save carrying an edit its band may not save back (legacy_write.ALLOWED, TASK-520)."""


def refuse_legacy(scenario: LoadedScenario | scenario_format.ScenarioFormat) -> None:
    """Raises LegacyFormatReadOnly for a pre-DE document or format. Every
    direct writer of a file a user names calls this, except build_patched(),
    which gates a legacy save per edit family instead; a duck-typed fake
    with no source_format passes."""
    fmt = scenario if isinstance(scenario, scenario_format.ScenarioFormat) else getattr(scenario, "source_format", None)
    if fmt is not None and fmt.legacy:
        raise LegacyFormatReadOnly(scenario_format.read_only_reason(fmt))


class CompatReadOnly(WriteBlockedError):
    """A newer-version document open in compatibility mode (TASK-057): its
    LoadedScenario is a proxy that must never be written."""


def refuse_compat(scenario: LoadedScenario) -> None:
    """Raises CompatReadOnly for a compatibility-mode document."""
    plan = getattr(scenario, "compat", None)
    if plan is not None:
        raise CompatReadOnly(
            f"Scenario version {plan.file_version} is open in compatibility mode, read as {plan.base}: "
            "this writer would write the proxy, not the file."
        )


def refuse_legacy_suffix(fmt: scenario_format.ScenarioFormat, out_path: Path, own_suffix: str = "") -> None:
    """Raises WriteBlockedError for a .scn/.scx/.scx2 name given bytes of format
    `fmt` that are not a pre-DE file's own, so an older game's original is never
    overwritten with AoE2:DE bytes. HD Edition's header-3 format passes for .scx
    only, the one older suffix HD itself saves it under. An .aoescn name is
    refused for every format but AoE:DE's own (TASK-516) unless the document's
    own file (`own_suffix`) already has it, as AoE:DE's 1997-layout files do."""
    suffix = out_path.suffix.lower()
    own_aoescn = own_suffix.lower() == scenario_format.AOESCN_SUFFIX
    if suffix == scenario_format.AOESCN_SUFFIX and fmt.game != scenario_format.AOESCN and not own_aoescn:
        raise WriteBlockedError(
            f"Refusing to save a {fmt.display_name} scenario under an Age of Empires: Definitive Edition"
            f" .aoescn name, which would replace or mislabel that game's file: {out_path}"
        )
    if suffix not in legacy_write.LEGACY_SUFFIXES or fmt.legacy:
        return
    if fmt.game == scenario_format.HD_DE and suffix == ".scx":
        return
    raise WriteBlockedError(
        f"Refusing to save an AoE2:DE scenario under an older-format {suffix} name, which would"
        f" replace or mislabel an older game's file. Save it as .aoe2scenario: {out_path}"
    )


def check_destination(scenario: LoadedScenario, out_path: Path) -> None:
    """write_scenario()'s destination guards: refuses an unresolvable path, a
    mods/subscribed one, the shipped template directory, a DE scenario name
    for a pre-DE document, an older-format name for any other document
    (refuse_legacy_suffix()), every path for an AoE:DE document and a game
    that isn't writable. Raises WriteBlockedError."""
    # The as-written check first, so a marked path whose resolve() raises is still "blocked".
    resolved = None
    if not names_workshop_subscribed(out_path):
        try:
            resolved = resolve_detecting_loops(out_path)
        except (OSError, RuntimeError) as e:  # a symlink loop raises on every Python version
            raise WriteBlockedError(
                f"Refusing to write to a path that cannot be resolved ({e}), so it can't be"
                f" shown to be outside a subscribed-mods (mods/subscribed/) folder: {out_path}"
            ) from e
    if resolved is None or is_workshop_subscribed(out_path, resolved):
        raise WriteBlockedError(
            "Refusing to write into a subscribed-mods (mods/subscribed/) folder"
            f" (as written or through a symlink; the game's mod manager re-syncs it): {out_path}"
        )
    if resolved.parent == TEMPLATE_DIR.resolve():
        raise WriteBlockedError(
            f"Refusing to write into the shipped template directory ({TEMPLATE_DIR}): {out_path}"
        )
    if legacy_write.is_legacy(scenario) and out_path.suffix.lower() == ".aoe2scenario":
        hint = " File > Convert to .aoe2scenario makes an AoE2:DE copy." if scenario_format.converts(scenario.source_format) else ""
        raise LegacyFormatReadOnly(
            f"An older-format scenario saves in its own format, not as .aoe2scenario: {out_path}.{hint}"
        )
    # A duck-typed fake with no source_format is a DE document.
    fmt = getattr(scenario, "source_format", None) or scenario_format.DE_FORMAT
    if fmt.game == scenario_format.AOESCN:  # no band has a writer: even an unedited copy is refused
        raise LegacyFormatReadOnly(
            f"Age of Empires: Definitive Edition scenarios open view-only; nothing is saved from one: {out_path}"
        )
    own_path = getattr(scenario, "path", None)
    refuse_legacy_suffix(fmt, out_path, Path(own_path).suffix if own_path else "")
    own_game = game_dataset.file_game(scenario)
    # A pre-DE file's band families decide for it, its game view-only or not (build_patched()).
    if not own_game.writable and not legacy_write.is_legacy(scenario):
        raise WriteBlockedError(
            f"Refusing to write a {own_game.display_name} scenario: DEscape opens that game's files view-only: {out_path}"
        )


@dataclass(frozen=True)
class WriteResult:
    """wrote is False for the no-op short circuit (out_path already holds
    these exact bytes) -- backups is then always []. Otherwise backups lists
    whichever of .bak/.orig were actually written, per descape.backup."""

    wrote: bool
    backups: list[Path]


def _compress_bytes(data: bytes) -> bytes:
    # Same call AoE2ScenarioParser.scenarios.aoe2_scenario._compress_bytes()
    # uses -- kept independent (not imported) so this module has zero
    # dependency on the library's write path, which is the entire point.
    deflate_obj = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    return deflate_obj.compress(data) + deflate_obj.flush()


def _patch_terrain_block(scenario: LoadedScenario) -> bytes:
    """Returns a new decompressed body: scenario.decompressed_body with the
    terrain struct array overwritten from the *current* MapManager.terrain
    tile values, at this file's own terrain_struct_size stride. Only
    terrain_id, elevation, and (if the struct has one) layer are touched --
    every other byte is carried through untouched, exactly as loaded.

    Elevation is written as-is, with no legality check of its own here:
    elevation_tools.set_tile_elevation() is the one path in this codebase
    responsible for keeping every pair of adjacent tiles within AoE2:DE's
    tolerance, and this function trusts that whatever set the in-memory
    value already went through it. A future write path that assigns
    elevation any other way must re-establish that itself first -- an
    illegal jump between neighbours renders as a degenerate stretched seam
    in the editor and crashes the game outright on load, not a cosmetic
    glitch.

    Refuses (WriteBlockedError) a tile list whose length differs from the
    load-time (map_width, map_height) pair stored at terrain_block_offset - 8:
    a longer list would otherwise run on past the block and overwrite the
    Units section with terrain structs, silently."""
    body = bytearray(scenario.decompressed_body)
    offset = scenario.terrain_block_offset
    stride = scenario.terrain_struct_size
    has_layer = scenario.terrain_has_layer
    width, height = _MAP_SIZE_STRUCT.unpack_from(body, offset - _MAP_SIZE_STRUCT.size)
    terrain = scenario.map_manager.terrain
    if len(terrain) != width * height:
        raise WriteBlockedError(
            f"The map holds {len(terrain)} tiles but this file's terrain block has room for "
            f"{width}x{height} = {width * height}: refusing to write past it."
        )
    patch_tiles(body, offset, stride, has_layer, terrain)
    return bytes(body)


def patch_tiles(body: bytearray, offset: int, stride: int, has_layer: bool, terrain) -> None:
    """Writes each tile's terrain_id, elevation and (when the struct has one)
    layer into `body` at `offset + stride * i`, leaving every other byte as is.
    The one tile packer: _patch_terrain_block() and the compatibility view's
    writer (scenario_compat.write_compat()) both use it."""
    for i, tile in enumerate(terrain):
        o = offset + stride * i
        body[o] = tile.terrain_id
        body[o + 1] = tile.elevation
        if has_layer:
            _LAYER_STRUCT.pack_into(body, o + _LAYER_OFFSET, tile.layer)


def _patch_options(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with every pending map-option scalar patched in place.

    Every mapped field is fixed-width, so no patch shifts an offset and the
    order among them does not matter. What does matter is that they all run
    *before* _assemble_body(), which changes the Units and/or Triggers
    sections' length: each of these sits before units_block_offset, so
    patching after would still land correctly today but only by accident of
    the length-changing step being downstream. Asserted rather than assumed,
    per patch.

    The boundary is units_block_offset, not units_section_end: once a units
    edit exists, a patch landing inside [units_block_offset, units_section_end)
    would be silently discarded by _assemble_body()'s units branch rather than
    refused. Falls back to units_section_end when units_block_offset is -1
    (units_write_supported is False for this file, so nothing splices there
    and the wider bound is harmless) -- every mapped option field sits well
    before either boundary today, so this cannot fire yet; the point is that a
    future field addition inside that range gets refused, not silently
    dropped.

    The four bytes ending at options_section_end are Options.number_of_triggers,
    which the caller patches from the live trigger count before calling this.
    No mapped field reaches them -- the backward walk subtracts that retriever
    first -- and this refuses rather than letting the two writers race on the
    same bytes. On a file without trigger counters (v1.21) the reservation is
    zero-width: those bytes are ordinary Options content there.
    """
    patched = bytearray(body)
    reserved = _TRIGGER_COUNT_STRUCT.size if scenario.has_trigger_counters else 0
    counter_start = scenario.options_section_end - reserved
    limit = scenario.units_block_offset if scenario.units_block_offset >= 0 else scenario.units_section_end
    for offset, data in options.serialize_patches():
        end = offset + len(data)
        if offset < 0 or end > limit:
            raise WriteBlockedError(
                f"A Map Options/Diplomacy/Players patch at {offset}..{end} falls outside "
                f"the pre-Units region this write path owns (ends at {limit})."
            )
        if reserved and offset < scenario.options_section_end and end > counter_start:
            raise WriteBlockedError(
                f"A Map Options/Diplomacy/Players patch at {offset}..{end} overlaps "
                f"Options.number_of_triggers ({counter_start}..{scenario.options_section_end}), "
                f"which the trigger splice writes."
            )
        assert len(data) == end - offset, (
            "a serialize_patches() entry changed length -- str16 fields must ride "
            "serialize_resizes() instead, never this fixed-offset/fixed-length path"
        )
        patched[offset:end] = data
    return bytes(patched)


def _require_trigger_counters(scenario: LoadedScenario) -> None:
    if not scenario.has_trigger_counters:
        raise WriteBlockedError(
            "This file's structure has no Options.number_of_triggers / "
            "FileHeader.trigger_count, so there is no trigger count to patch."
        )


def _patch_trigger_count(body: bytes, scenario: LoadedScenario, count: int) -> bytes:
    """Options.number_of_triggers, patched from the live trigger count.
    Lifted out of the old _splice_triggers() (phase 3.5a absorbed the actual
    splice into _assemble_body(), which has to run after both the Units and
    Triggers sections' lengths are known). Raises on a file with no such
    counter rather than overwriting whatever its last 4 Options bytes are."""
    _require_trigger_counters(scenario)
    patched = bytearray(body)
    _TRIGGER_COUNT_STRUCT.pack_into(patched, scenario.options_section_end - _TRIGGER_COUNT_STRUCT.size, count)
    return bytes(patched)


def _patch_next_unit_id(body: bytes, units: UnitEditModel) -> bytes:
    """DataHeader.next_unit_id_to_place, patched only when at least one unit
    was added this session -- never lowered, and a document with no adds
    must not touch this byte at all (plan finding 8, stage 3.2)."""
    patched = bytearray(body)
    _NEXT_UNIT_ID_STRUCT.pack_into(patched, 0, units.next_unit_id)
    return bytes(patched)


def _assemble_body(
    scenario: LoadedScenario,
    base: bytes,
    units: UnitEditModel | None,
    triggers: TriggerEditModel | None,
) -> bytes:
    """Returns `base` with the Units and/or Triggers sections replaced by
    their edit models' serializations, cutting both halves at
    *original load-time* offsets and concatenating once -- so no offset here
    is ever derived from another.

    This is the one and only length-changing step; every other patch in
    write_scenario() runs before it, in place, at offsets that stay valid
    because none of them shift anything. A units-only edit must never read
    triggers_section_end: it is -1 until parse_triggers() has run, so the
    clean (no trigger edits) branch takes one slice spanning Triggers and
    everything after, and never mentions it.
    """
    assert len(base) == len(scenario.decompressed_body), (
        "an in-place patch changed the body's length -- every offset below is stale"
    )

    if units is not None and units.has_edits:
        assert 0 <= scenario.units_block_offset <= scenario.players_units_end <= scenario.units_section_end <= len(base)
        # The retrievers declared after players_units (none on DE; v1.21's
        # number_of_players and player_data_3) ride along verbatim.
        head = (
            base[: scenario.units_block_offset]
            + units.serialize()
            + base[scenario.players_units_end : scenario.units_section_end]
        )
    else:
        head = base[: scenario.units_section_end]

    if triggers is not None and triggers.has_edits:
        assert scenario.units_section_end < scenario.triggers_section_end <= len(base)
        tail = triggers.serialize() + base[scenario.triggers_section_end :]
    else:
        tail = base[scenario.units_section_end :]

    return head + tail


def _patch_disables(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with the whole per-player disables region (the front of
    the Options section) spliced to reflect every pending disable-list edit.
    A no-op (returns `body` unchanged) unless
    options.serialize_disables_resize() has something to apply, so a save
    with no such edit is byte-identical to one from before this step existed.

    The third resizing step, and the middle one by offset. The rule the
    module docstring states is fixed-offset patches first, then resizing
    splices in *descending* offset order, and this region sits below
    Units/Triggers but above Messages:

    - after _assemble_body(), whose own assert requires a body still at its
      original length, and whose splices are at higher offsets than this one
      so they leave every offset here valid;
    - before _patch_messages(), which is upstream of Options and so would
      have its own load-time span invalidated by a length change here.

    _patch_trigger_count() patching Options.number_of_triggers at the *end*
    of the section is unaffected: it runs in place, before this, at its
    original offset, and this splice is entirely in front of it.

    Refuses (WriteBlockedError) a region not inside
    [diplomacy_section_end, options_section_end] -- the boundary the codec's
    own span check already makes unreachable in practice, but a locator bug
    landing outside it must be refused, not silently written over real
    content somewhere else.

    Asserts the region still holds the bytes it did at load time before
    splicing. Nothing else in this write path patches inside it today, and
    that assert is what keeps that true if something later tries to.
    """
    resize = options.serialize_disables_resize()
    if resize is None:
        return body
    start, end, replacement = resize
    if not (0 <= scenario.diplomacy_section_end <= start <= end <= scenario.options_section_end):
        raise WriteBlockedError(
            f"A disables splice at {start}..{end} falls outside the Options region "
            f"this write path owns ({scenario.diplomacy_section_end}.."
            f"{scenario.options_section_end})."
        )
    assert body[start:end] == scenario.decompressed_body[start:end], (
        "something patched inside the disables region before the splice -- the "
        "replacement was built from the load-time values and would discard it"
    )
    new_body = body[:start] + replacement + body[end:]
    assert len(new_body) == len(body) + (len(replacement) - (end - start)), (
        "disables splice length mismatch"
    )
    return new_body


def _patch_ai_library(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with the Files AI library (ai_files_present to the end)
    rebuilt for the pending personalities; a no-op when it would not change.

    The highest-offset splice, so first after _assemble_body(). That step may
    have resized Units/Triggers, so the load-time region is translated by the
    body's length change: Files ends the body (ai_library_layout() asserts
    files_section_end == len(body)), so its offsets hold relative to the end.
    Refuses a region that does not start inside Files."""
    resize = options.serialize_ai_library_resize()
    if resize is None:
        return body
    start, end, replacement = resize
    original = scenario.decompressed_body
    if not (0 <= scenario.files_section_start <= start <= end == len(original)):
        raise WriteBlockedError(
            f"An AI library splice at {start}..{end} falls outside the Files region "
            f"this write path owns ({scenario.files_section_start}..{len(original)})."
        )
    shift = len(body) - len(original)
    assert body[start + shift :] == original[start:], (
        "something patched inside the Files library before its splice"
    )
    return body[: start + shift] + replacement


def _patch_script_file_path(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with Files.script_file_path spliced for a pending
    script name; a no-op without one. Right after _assemble_body(), whose
    shift it translates by (Files ends the body), and before
    _patch_ai_library(), which is addressed from the end and so is not moved
    by this splice. Refuses a span outside Files."""
    resize = options.serialize_script_path_resize()
    if resize is None:
        return body
    start, end, replacement = resize
    original = scenario.decompressed_body
    if not (0 <= scenario.files_section_start <= start <= end <= scenario.files_section_end):
        raise WriteBlockedError(
            f"A script path splice at {start}..{end} falls outside the Files region "
            f"this write path owns ({scenario.files_section_start}..{scenario.files_section_end})."
        )
    shift = len(body) - len(original)
    assert body[start + shift : end + shift] == original[start:end], (
        "something patched inside script_file_path before its splice"
    )
    return body[: start + shift] + replacement + body[end + shift :]


def _patch_script_name(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with Map.script_name spliced for a pending script name;
    a no-op without one. Map sits below Options and above Units, so this runs
    after every downstream splice and before _patch_disables(), and every
    offset it uses is still load-time. Refuses a span outside Map's head
    (between Options and the terrain block)."""
    resize = options.serialize_script_name_resize()
    if resize is None:
        return body
    start, end, replacement = resize
    if not (0 <= scenario.options_section_end <= start <= end <= scenario.terrain_block_offset):
        raise WriteBlockedError(
            f"A script name splice at {start}..{end} falls outside the Map region "
            f"this write path owns ({scenario.options_section_end}..{scenario.terrain_block_offset})."
        )
    assert body[start:end] == scenario.decompressed_body[start:end], (
        "something patched inside script_name before its splice"
    )
    return body[:start] + replacement + body[end:]


def _patch_map_strings(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with the Map string front (first marker through
    map_color_mood) rebuilt for a pending Map string; a no-op without one.
    After _patch_script_name(), whose span sits just above this region,
    and before _patch_disables(), so every offset here is still load-time.
    Refuses a region outside Map's head (between Options and the terrain
    block)."""
    resize = options.serialize_map_strings_resize()
    if resize is None:
        return body
    start, end, replacement = resize
    if not (0 <= scenario.options_section_end <= start <= end <= scenario.terrain_block_offset):
        raise WriteBlockedError(
            f"A Map strings splice at {start}..{end} falls outside the Map region "
            f"this write path owns ({scenario.options_section_end}..{scenario.terrain_block_offset})."
        )
    assert body[start:end] == scenario.decompressed_body[start:end], (
        "something patched inside the Map strings before their splice"
    )
    return body[:start] + replacement + body[end:]


def _patch_personality(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with PlayerDataTwo's ai_names + ai_files region spliced
    for the pending personalities; a no-op without one. After
    _patch_disables() (Options sits above PlayerDataTwo) and before
    _patch_messages() (Messages sits below it), so every offset used here is
    still load-time. The ai_type bytes were patched in place earlier and
    shift with this splice. Refuses a region starting before PlayerDataTwo
    or reaching its ai_type array."""
    resize = options.serialize_personality_resize(body)
    if resize is None:
        return body
    start, end, replacement = resize
    section_start = scenario.player_data_two_section_end - scenario._scenario.sections["PlayerDataTwo"].byte_length
    ai_type_start = options.personality_layout.ai_type.offset
    if not (0 <= section_start <= start <= end <= ai_type_start):
        raise WriteBlockedError(
            f"A personality splice at {start}..{end} falls outside the PlayerDataTwo "
            f"region this write path owns ({section_start}..{ai_type_start})."
        )
    assert body[start:end] == scenario.decompressed_body[start:end], (
        "something patched inside the personality region before its splice"
    )
    return body[:start] + replacement + body[end:]


def _patch_messages(body: bytes, scenario: LoadedScenario, messages: MessagesEditModel) -> bytes:
    """Returns `body` with the whole Messages section replaced by
    messages.serialize(). A length-changing step -- see the module
    docstring -- so it must run *after* every fixed-width patch and the
    Units/Triggers splice above: those all address offsets that stay valid
    exactly because nothing before them has shifted yet at the point they
    run. No longer strictly last: _patch_player_data_1() (below) is a
    second, later-inserted resizing step, ordered after this one for the
    reason its own docstring gives."""
    start, end = messages.section_span()
    return body[:start] + messages.serialize() + body[end:]


def _patch_player_data_1(body: bytes, scenario: LoadedScenario, options: OptionsEditModel) -> bytes:
    """Returns `body` with DataHeader.player_data_1 spliced to reflect
    every pending str16-coded Players mode edit (civilization/architecture
    on a scenario version 1.56+ file) -- the civ/architecture maintainer
    plan's Step B. A no-op (returns `body` unchanged) unless
    options.serialize_resizes() has something to apply, so a save with no
    such edit is byte-identical to one from before this step existed.

    Must run *last*, after _patch_messages() -- the load-bearing ordering
    decision. DataHeader sits at body offset 0, so a length change here
    shifts every anchor downstream of it (messages_section_start/_end,
    player_data_two_section_end, options_section_end, terrain_block_offset,
    units_block_offset, units_section_end) and, within DataHeader itself,
    per_player_lock_civilization/_personality, which sit after
    player_data_1. Running this splice after everything else means every
    other patch above ran against a buffer still at its original length,
    so every offset it used was valid at the moment it ran; the general
    rule (see the module docstring) is fixed-offset patches first, then
    resizing splices in *descending* offset order -- Messages (higher
    offset) before player_data_1 (offset 0).

    Reads the *partially patched* body, not scenario.decompressed_body:
    Number of Players patches eight `active` flags inside this very array
    through _patch_options(), and rebuilding it from the original bytes
    would silently discard a count edit made in the same save. Every offset
    involved is a load-time one and still valid here, since both
    length-changing steps that ran before this (the Units/Triggers assembly
    and the Messages splice) sit after player_data_1 in the body.

    Refuses (WriteBlockedError) a resize region reaching past
    messages_section_start: this write path's own established boundary for
    "definitely still inside DataHeader, not into territory a different
    patch already owns" -- player_data_1_splice()'s own span check already
    makes this unreachable in practice, but a locator bug landing on the
    wrong side of that boundary must be refused, not silently written
    somewhere real content wasn't.
    """
    resizes = options.serialize_resizes(body)
    if not resizes:
        return body
    assert len(resizes) == 1, "OptionsEditModel.serialize_resizes() returns at most one region today"
    start, end, replacement = resizes[0]
    if not (0 <= start <= end <= scenario.messages_section_start):
        raise WriteBlockedError(
            f"A Players mode resize at {start}..{end} falls outside the DataHeader "
            f"region this write path owns (must end at or before "
            f"messages_section_start={scenario.messages_section_start})."
        )
    new_body = body[:start] + replacement + body[end:]
    assert len(new_body) == len(body) + (len(replacement) - (end - start)), (
        "player_data_1 splice length mismatch"
    )
    return new_body


def _patch_header_instructions(header_bytes: bytes, messages: MessagesEditModel) -> bytes:
    """Splices FileHeader.scenario_instructions to mirror the Instructions
    field, if messages.header_patch() reports a change to make -- see that
    method's docstring for when it does not (unchanged, or a header
    span/sync check that failed at load time). Applied before
    _patch_header_trigger_count() so that function's own "last 4 bytes of
    the header" patch lands correctly regardless of how this splice moved
    the header's length -- it addresses len(header) - 4, not a fixed
    offset, so the two are actually order-independent, but this keeps the
    same before/after shape the plan called for."""
    patch = messages.header_patch()
    if patch is None:
        return header_bytes
    start, end, payload = patch
    return header_bytes[:start] + payload + header_bytes[end:]


def _patch_header_trigger_count(header_bytes: bytes, scenario: LoadedScenario, count: int) -> bytes:
    """FileHeader.trigger_count, the header's last 4 bytes. The header lives
    outside the compressed body entirely, so it is patched separately.
    Raises on a file with no such field, same as _patch_trigger_count(), and
    on a pre-DE header, whose last 4 bytes are player_count."""
    refuse_legacy(scenario)
    _require_trigger_counters(scenario)
    header = bytearray(header_bytes)
    _TRIGGER_COUNT_STRUCT.pack_into(header, len(header) - 4, count)
    return bytes(header)


def _patch_header_player_count(header_bytes: bytes, options: OptionsEditModel) -> bytes:
    """FileHeader.player_count, Number of Players' second buffer (the other
    eight locations are `active` flags inside decompressed_body, patched by
    _patch_options()). A no-op unless the count is actually pending.

    Ordering, the load-bearing part: this runs *before*
    _patch_header_instructions(), because player_count sits after
    scenario_instructions in the header's on-disk order, so an instructions
    splice that changed that field's length would invalidate the load-time
    span this patch addresses. _patch_header_trigger_count() has no such
    problem -- it addresses len(header) - 4, not a fixed offset -- which is
    why it can stay where it is.
    """
    patch = options.header_patch()
    if patch is None:
        return header_bytes
    start, end, payload = patch
    if not (0 <= start <= end <= len(header_bytes)) or len(payload) != end - start:
        raise WriteBlockedError(
            f"A Number of Players header patch at {start}..{end} does not fit this "
            f"file's {len(header_bytes)}-byte header."
        )
    header = bytearray(header_bytes)
    header[start:end] = payload
    return bytes(header)


def write_scenario(
    scenario: LoadedScenario,
    out_path: str | Path,
    triggers: TriggerEditModel | None = None,
    options: OptionsEditModel | None = None,
    backup: bool = True,
    units: UnitEditModel | None = None,
    messages: MessagesEditModel | None = None,
) -> WriteResult:
    """Writes `scenario`'s current Map terrain state (edited or not) to
    out_path as a full .aoe2scenario file.

    `triggers` is the document's TriggerEditModel, or None for a document that
    never opened the trigger panel. **The trigger tail still splices verbatim
    unless that model reports actual edits**, so a save from a document whose
    triggers were only browsed is byte-identical to one from before phase 4b
    existed. That containment is what lets every pre-existing write-path test
    keep passing unchanged, and tests/test_trigger_write_path.py pins it.

    `options` is the document's OptionsEditModel, or None for a document whose
    Map Options panel was never edited. Same containment as `triggers`: a model
    reporting no edits patches nothing, so a browse-only save is byte-identical.
    The trigger execution-order row is deliberately *not* handled here -- it
    lives inside the Triggers region and rides on `triggers`' own serialization.

    `units` is the document's UnitEditModel, or None for a document that never
    opened a unit-editing tool -- same containment again: units are unmodified
    regardless of what's in memory unless that model reports actual edits.
    See descape/unit_model.py's module docstring for why the write path is a
    per-unit byte splice rather than a whole-section re-serialization.

    `messages` is the document's MessagesEditModel, or None for a document
    that never opened Messages mode -- same containment again: the Messages
    section (and FileHeader.scenario_instructions) are unmodified unless
    that model reports actual edits. Unlike every other model here, an edit
    can change the Messages section's byte length -- see this module's
    docstring for why that patch has to run last, against the fully
    assembled body.

    Reads from MapManager.terrain directly, so this is automatically correct
    at any edit_history cursor position: saving after an undo writes the
    undone state, with no separate bookkeeping needed.

    Returns a WriteResult. If out_path already holds exactly the bytes this
    call would write, that's a full no-op: WriteResult(wrote=False,
    backups=[]), no write, no `.bak` refresh, no `.orig`, no mtime churn --
    a habitual Ctrl+S with nothing changed must never replace a genuinely
    useful `.bak` with a copy of the current file. Otherwise, when `backup`
    is True (the default) and out_path already exists, descape.backup.
    make_backups() refreshes `.bak` and (on first overwrite) `.orig` before
    the real write; WriteResult.backups lists whichever were written.

    Raises:
        WriteBlockedError: if out_path is in a subscribed-mods
            (mods/subscribed/) folder as written or once resolved through
            symlinks (the game's mod manager re-syncs those, so an edit there is silently lost;
            scenario_io.is_workshop_subscribed()), if out_path
            cannot be resolved at all (a symlink loop, say: such a path can't
            be shown to be outside one, so it fails closed), if out_path's parent is
            TEMPLATE_DIR (never overwrite a shipped File > New template --
            covers the whole directory, so future sibling templates are
            protected without another edit here), or if this scenario failed
            its load-time terrain-block verification (terrain_write_supported
            is False) and so has no reliable offset to patch, or if `triggers`
            has edits on a file whose Triggers section failed its alignment
            gate (trigger_write_supported is False), or if `units` has edits
            on a file whose Units section failed its alignment gate
            (units_write_supported is False), or if `options` has edits
            on a file whose map-option block does not re-verify, or has
            Diplomacy grid edits on a file whose grid does not re-verify, or
            has allied-victory edits on a file whose player_data_3 copy does
            not re-verify, or has Players mode edits on a file whose
            per-player block does not re-verify, or has disable-list edits
            on a file whose disables
            region no longer round-trips
            (diplomacy_write_supported/players_write_supported/
            disables_write_supported are False; each a separate gate from the
            map-option one, per
            options_model.diplomacy_write_supported's docstring), or if
            `messages` has edits on a file whose Messages section no longer
            passes messages_write_supported, or if the scenario's own game
            (game_dataset.file_game()) is not Game.writable, so a batch script
            is refused a view-only game as the viewer is (a pre-DE file
            excepted: legacy_write's band families decide). All of the above are raised
            before any backup is written or out_path is touched.
        BackupFailedError (a WriteBlockedError subclass, descape.backup):
            if a `.bak`/`.orig` copy fails partway through. Aborts the save
            entirely rather than proceeding without backups -- on a full
            disk, a failed backup followed by a failed write would destroy
            both copies of a file the user has no other copy of. Every
            pre-existing backup is left intact.
    """
    out_path = Path(out_path)
    check_destination(scenario, out_path)
    refuse_compat(scenario)

    header_bytes, patched_body = build_patched_body(scenario, triggers, options, units, messages)

    if header_bytes == scenario.header_bytes and patched_body == scenario.decompressed_body:
        # Nothing patched anything -- reuse the original compressed bytes
        # verbatim rather than recompressing, since re-deflating identical
        # decompressed bytes does not reliably reproduce the original
        # compressed stream (different encoder/level/version upstream).
        compressed = scenario.original_compressed_body
    else:
        compressed = _compress_bytes(patched_body)
    return _write_file_bytes(out_path, header_bytes + compressed, backup)


def _write_file_bytes(out_path: Path, final_bytes: bytes, backup: bool) -> WriteResult:
    """write_scenario()'s tail, shared with scenario_compat.write_compat(): no
    write and no backup when out_path already holds `final_bytes`, else the
    backups (when asked) and an atomic replace keeping the old file's mode.
    The caller has already run check_destination()."""
    existed = out_path.exists()
    if existed and out_path.stat().st_size == len(final_bytes) and out_path.read_bytes() == final_bytes:
        return WriteResult(wrote=False, backups=[])

    backups: list[Path] = []
    if backup:
        from descape.backup import make_backups  # local: descape.backup imports this module

        backups = make_backups(out_path)

    tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(final_bytes)
        if existed:
            shutil.copymode(out_path, tmp)
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)

    return WriteResult(wrote=True, backups=backups)


@dataclass(frozen=True)
class PatchedBody:
    """build_patched_body()'s result plus where the terrain block landed in
    `body`, which the upstream resizing splices may have shifted."""

    header: bytes
    body: bytes
    terrain_offset: int


def build_patched_body(
    scenario: LoadedScenario,
    triggers: TriggerEditModel | None = None,
    options: OptionsEditModel | None = None,
    units: UnitEditModel | None = None,
    messages: MessagesEditModel | None = None,
) -> tuple[bytes, bytes]:
    """(header_bytes, decompressed body) carrying every pending edit, exactly
    what write_scenario() compresses and writes. Split out so map resize
    (descape/scenario_resize.py) can splice into the decompressed body of the
    document's *current* state, not its last-saved one. Raises every
    WriteBlockedError write_scenario() documents except the two path guards."""
    patched = build_patched(scenario, triggers, options, units, messages)
    return patched.header, patched.body


def build_patched(
    scenario: LoadedScenario,
    triggers: TriggerEditModel | None = None,
    options: OptionsEditModel | None = None,
    units: UnitEditModel | None = None,
    messages: MessagesEditModel | None = None,
) -> PatchedBody:
    """build_patched_body() plus the terrain block's offset in the result. A
    pre-DE document saves only its band's allowed edit families
    (legacy_write.refusal(), LegacyEditNotAllowed), checked once every patch
    has run and before anything is written."""
    refuse_compat(scenario)
    # A pre-DE document's model edits are gated ahead of the trigger and header guards below.
    kinds = legacy_write.model_kinds(options, units, messages, triggers) if legacy_write.is_legacy(scenario) else None
    if kinds is not None and (reason := legacy_write.refusal(scenario, kinds)):
        raise LegacyEditNotAllowed(reason)
    if not scenario.terrain_write_supported:
        raise WriteBlockedError(
            "This file's terrain block failed load-time verification. "
            "Writing would silently patch the wrong bytes. Terrain mode should "
            "already be disabled for this file; write_scenario() should "
            "never be reached here."
        )

    patched_body = _patch_terrain_block(scenario)
    header_bytes = scenario.header_bytes

    # Ahead of the Messages header splice below, not after it: Number of
    # Players patches FileHeader.player_count at a load-time offset that
    # sits *after* scenario_instructions, so an instructions splice must
    # not run first -- see _patch_header_player_count(). Both blocks raise
    # before anything is written either way, so moving this one earlier
    # changes only which gate reports first when two are broken at once.
    if options is not None and options.has_edits:
        # Re-gated here rather than trusted from construction, the same shape
        # the trigger path uses: OptionsEditModel already refused to exist for a
        # file that failed this, so reaching it means something changed under
        # the model between then and now.
        if not options_write_supported(scenario, options.specs):
            raise WriteBlockedError(
                "This file's map-option block no longer verifies. Patching would "
                "land at an offset that can't be trusted."
            )
        if options.has_diplomacy_edits and not diplomacy_write_supported(scenario):
            raise WriteBlockedError(
                "This file's Diplomacy grid no longer verifies. Patching would "
                "land at an offset that can't be trusted."
            )
        if options.has_allied_victory_edits and not allied_victory_write_supported(scenario):
            raise WriteBlockedError(
                "This file's second stored copy of the allied-victory flags (Units "
                "player_data_3) no longer verifies. Patching would land at an offset "
                "that can't be trusted."
            )
        if options.has_player_edits and not players_write_supported(scenario):
            raise WriteBlockedError(
                "This file's Players mode fields no longer verify. Patching would "
                "land at an offset that can't be trusted."
            )
        if options.has_player_count_edit and not player_count_write_supported(scenario):
            raise WriteBlockedError(
                "This file's Number of Players write surface no longer verifies. "
                "Patching would land at an offset that can't be trusted."
            )
        if options.has_disables_edits and not disables_write_supported(scenario):
            raise WriteBlockedError(
                "This file's per-player disable lists no longer verify. Splicing "
                "would land at an offset that can't be trusted."
            )
        if options.has_personality_edits:
            if not personality_write_supported(scenario):
                raise WriteBlockedError(
                    "This file's AI personality block no longer verifies. Splicing "
                    "would land at an offset that can't be trusted."
                )
            if options.personality_custom_supported and not personality_custom_supported(scenario):
                raise WriteBlockedError(
                    "This file's AI script library no longer verifies. Splicing "
                    "would land at an offset that can't be trusted."
                )
        if options.has_script_name_edit and not script_name_write_supported(scenario):
            raise WriteBlockedError(
                "This file's script filename fields no longer verify. Splicing "
                "would land at an offset that can't be trusted."
            )
        if options.has_map_string_edits:
            pending = options.pending_values()
            for field_id, name in MAP_STRING_FIELDS.items():
                if field_id in pending and not map_strings_write_supported(scenario, name):
                    raise WriteBlockedError(
                        f"This file's {label_for(field_id).lower()} no longer verifies. Splicing "
                        "would land at an offset that can't be trusted."
                    )
        header_bytes = _patch_header_player_count(header_bytes, options)
        patched_body = _patch_options(patched_body, scenario, options)

    if messages is not None and messages.has_edits:
        if not scenario.messages_write_supported:
            raise WriteBlockedError(
                "This file's Messages section failed its load-time verification. "
                "Splicing would land at an offset that can't be trusted. Messages "
                "mode should already be disabled for this file."
            )
        header_bytes = _patch_header_instructions(header_bytes, messages)

    if units is not None and units.has_edits:
        # Re-gated here rather than trusted from construction, the same shape
        # the trigger/options paths use.
        if not scenario.units_write_supported:
            raise WriteBlockedError(
                "This file's Units section failed its alignment gate. Splicing "
                "would land at an offset that can't be trusted. Unit editing should "
                "already be disabled for this file."
            )
        if units.has_added_units:
            patched_body = _patch_next_unit_id(patched_body, units)

    if triggers is not None and triggers.has_edits:
        if not scenario.trigger_write_supported:
            raise WriteBlockedError(
                "This file's Triggers section failed its alignment gate. Splicing "
                "would land at an offset that can't be trusted. Trigger editing should "
                "already be disabled for this file."
            )
        patched_body = _patch_trigger_count(patched_body, scenario, triggers.trigger_count)
        header_bytes = _patch_header_trigger_count(header_bytes, scenario, triggers.trigger_count)

    patched_body = _assemble_body(scenario, patched_body, units, triggers)

    if options is not None:
        patched_body = _patch_script_file_path(patched_body, scenario, options)
        patched_body = _patch_ai_library(patched_body, scenario, options)
    # Every splice from here on sits upstream of the terrain block, so it
    # moves by exactly their summed length change.
    length_before_upstream = len(patched_body)

    if options is not None:
        patched_body = _patch_script_name(patched_body, scenario, options)
        patched_body = _patch_map_strings(patched_body, scenario, options)
        # Runs unconditionally, like _patch_player_data_1() below and for the
        # same reason: serialize_disables_resize() already no-ops cleanly for
        # a model with no pending disable-list edit, and this keeps the whole
        # descending-offset ordering rule readable in one place.
        patched_body = _patch_disables(patched_body, scenario, options)
        patched_body = _patch_personality(patched_body, scenario, options)

    if messages is not None and messages.has_edits:
        patched_body = _patch_messages(patched_body, scenario, messages)

    if options is not None:
        # Runs unconditionally (not gated on options.has_edits the way
        # _patch_options() above is): serialize_resizes() already no-ops
        # cleanly for a model with no str16-coded pending edit, and this
        # keeps the ordering rule -- Messages before player_data_1 -- in
        # one place rather than duplicating the has_edits gate here.
        patched_body = _patch_player_data_1(patched_body, scenario, options)

    terrain_offset = scenario.terrain_block_offset + len(patched_body) - length_before_upstream
    size = _MAP_SIZE_STRUCT.size
    assert (
        patched_body[terrain_offset - size : terrain_offset]
        == scenario.decompressed_body[scenario.terrain_block_offset - size : scenario.terrain_block_offset]
    ), "the terrain block did not land where the upstream splices' length change puts it"
    if legacy_write.is_legacy(scenario):
        kinds = legacy_write.pending_kinds(scenario, patched_body, terrain_offset, options, units, messages, triggers)
        if reason := legacy_write.refusal(scenario, kinds, patched_body, terrain_offset):
            raise LegacyEditNotAllowed(reason)
        if header_bytes != scenario.header_bytes:
            header_bytes = legacy_write.fix_header_length(header_bytes)
    return PatchedBody(header_bytes, patched_body, terrain_offset)
