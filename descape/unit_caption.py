"""A unit's caption (`caption_string`, the trailing str32 of UnitStruct from
v1.55): its two stored byte forms, and what a caption may hold.

Measured from an AoE2:DE 1.59 editor save (GH #283): a caption typed in the
editor is stored as length N with no NUL, `caption_string_id` left at -1. The
game also keeps a loaded caption's NUL-trailed form (length N+1) on resave
(tests/fixtures/test_map_game_resave.aoe2scenario). One rule cannot reproduce
both, so a unit keeps the form it was loaded with while its text is unchanged,
and any other caption gets the editor's form. Empty is length 0 in that form.
UnitEditModel records which loaded units carry the trail (`has_trail()`).
"""

from __future__ import annotations

from AoE2ScenarioParser.helper import bytes_conversions, string_manipulations

from descape import messages_fields

FIELD = "caption_string"
PREFIX_SIZE = 4  # str32's s32 length prefix, every version that has the field


def has_trail(raw_unit: bytes, prefix_offset: int) -> bool:
    """True if `raw_unit`'s caption, the struct's last field, has a positive
    length prefix at `prefix_offset` and the record ends in a NUL."""
    if prefix_offset + PREFIX_SIZE > len(raw_unit):
        return False
    length = int.from_bytes(raw_unit[prefix_offset : prefix_offset + PREFIX_SIZE], "little", signed=True)
    return length > 0 and prefix_offset + PREFIX_SIZE + length == len(raw_unit) and raw_unit[-1:] == b"\x00"


def encode(text, trail: bool) -> bytes:
    """`text` as a str32 caption: the library's charset handling, then one NUL
    appended when `trail`, even after a NUL the text itself ends with."""
    data = bytes_conversions.str_to_bytes(text)
    if trail:
        data += b"\x00"
    return len(data).to_bytes(PREFIX_SIZE, "little", signed=True) + data


def library_str32(value, name: str) -> bytes:
    """parse_val_to_bytes() for one str32 retriever named `name`: the
    library's charset fallback and NUL trail, behind a signed s32 length."""
    data = bytes_conversions.str_to_bytes(value)
    if name not in bytes_conversions._no_string_trail:
        data = string_manipulations.add_str_trail(data)
    return len(data).to_bytes(PREFIX_SIZE, "little", signed=True) + data


def refusal(text) -> str | None:
    """Why `text` cannot be a caption, or None. Refused, never clamped."""
    if not isinstance(text, str):
        return f"a caption is text, not {type(text).__name__}"
    if "\x00" in text:
        return "a caption cannot hold a NUL character"
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        return "the caption holds a character that cannot be saved (a lone surrogate)"
    if size > messages_fields.MAX_FIELD_BYTES:
        return f"the caption is {size} bytes, over the {messages_fields.MAX_FIELD_BYTES}-byte limit"
    return None


def has_line_break(text: str) -> bool:
    return "\r" in text or "\n" in text
