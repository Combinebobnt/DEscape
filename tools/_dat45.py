"""Unit headers and terrain names from Age of Empires: Definitive Edition's `VER 4.5` empires.dat, by pattern scan.

Not a full parser: a 4.5 unit record stores its debug name as a DE string
(`60 0a`, u16 length, text) followed by its own id as s16, and the record
starts 146 bytes before the name: u8 type, s16 id, u16 name string id, u16
creation string id, s16 class. A name whose record start holds a known type
and the same id is taken; each id keeps its commonest header across the civs'
copies (GAIA-only objects appear once). Checked 2026-12-05 against the 1997
catalog: class agrees on 309 of the 316 shared ids, the rest being DE's own
reclassing (heroes, birds).
"""

from __future__ import annotations

import collections
import re
import struct
import zlib
from pathlib import Path

DAT = Path("Data/empires.dat")
STRINGS = Path("Data/Localization/en/strings.txt")
_MAGIC = b"VER 4.5"
_NAME_OFFSET = 146
_TYPES = frozenset({10, 20, 25, 30, 40, 50, 60, 70, 80, 90})
_STRING_LINE = re.compile(r'(\d+),\s*"(.*)"\s*$')
# A terrain record's fixed bytes between its texture string and the next record's name.
_TERRAIN_GAP = 520
# AoE:DE places terrain ids up to 37 (Forest Oasis).
_MIN_TERRAINS = 38


def units(dat_path: Path) -> dict[int, dict]:
    """id -> {"type", "class", "string_id", "code"} for every unit record found."""
    data = zlib.decompress(Path(dat_path).read_bytes(), -15)
    if not data.startswith(_MAGIC):
        raise ValueError(f"{dat_path} is not a {_MAGIC.decode()} dat (starts {data[:8]!r})")
    found: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for match in re.finditer(rb"\x60\x0a", data):
        name_at = match.start()
        start = name_at - _NAME_OFFSET
        if start < 0 or name_at + 4 > len(data):
            continue
        (length,) = struct.unpack_from("<H", data, name_at + 2)
        end = name_at + 4 + length
        if not 0 < length < 200 or end + 2 > len(data) or data[start] not in _TYPES:
            continue
        (uid,) = struct.unpack_from("<h", data, start + 1)
        if uid < 0 or struct.unpack_from("<h", data, end)[0] != uid:
            continue
        sid, _creation, cls = struct.unpack_from("<HHh", data, start + 3)
        found[uid][(data[start], cls, sid, data[name_at + 4 : end].decode("latin-1"))] += 1
    out = {}
    for uid, headers in found.items():
        unit_type, cls, sid, code = headers.most_common(1)[0][0]
        out[uid] = {"type": unit_type, "class": cls, "string_id": sid, "code": code}
    return out


def _de_string(data: bytes, at: int) -> tuple[str, int] | None:
    """The DE string (`60 0a`, u16 length, text) at `at` and the offset past it, else None."""
    if data[at : at + 2] != b"\x60\x0a" or at + 4 > len(data):
        return None
    (length,) = struct.unpack_from("<H", data, at + 2)
    end = at + 4 + length
    return (data[at + 4 : end].decode("latin-1"), end) if end <= len(data) else None


def terrains(dat_path: Path) -> list[str]:
    """Terrain names by id. A 4.5 terrain record holds its name and texture as two
    adjacent DE strings, and the next record's name follows the texture by
    _TERRAIN_GAP bytes; the longest such chain is the terrain table (96 records,
    the unused ones unnamed). Names are stripped (the classic ones are space-padded)."""
    data = zlib.decompress(Path(dat_path).read_bytes(), -15)
    if not data.startswith(_MAGIC):
        raise ValueError(f"{dat_path} is not a {_MAGIC.decode()} dat (starts {data[:8]!r})")
    best: list[str] = []
    seen: set[int] = set()
    for match in re.finditer(rb"\x60\x0a", data):
        at, chain = match.start(), []
        while at not in seen and (name := _de_string(data, at)) and (texture := _de_string(data, name[1])):
            seen.add(at)
            chain.append(name[0].strip())
            at = texture[1] + _TERRAIN_GAP
        if len(chain) > len(best):
            best = chain
    if len(best) < _MIN_TERRAINS:
        raise ValueError(f"{dat_path}: no terrain table found (longest chain {len(best)})")
    return best


def strings(path: Path) -> dict[int, str]:
    """AoE:DE's `id,"text"` strings file."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = _STRING_LINE.match(line)
        if match:
            out[int(match.group(1))] = match.group(2)
    return out
