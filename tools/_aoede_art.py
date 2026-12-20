"""Age of Empires: Definitive Edition's loose art for the generators: the named x1 lookup and the packed header.

Stdlib only apart from `lz4`, imported by `slp_header()` alone, so a frozen build
can bundle it on its own; tools import nothing from descape/, so this reads the
header independently of `descape/slp_de.py`, and the corpus test compares the two.

Every graphic's art is a loose file under `Assets/SLP` named by its .dat
template: `a_all_crocodile_idleA_<x#>` is `a_all_crocodile_idleA_x1.slp` at the
x1 scale (also `_x2`, `_x4`). The install spells names and the extension in
mixed case (`n_all_shrubJungle_01_x1.SLP`), so `NamedSlpFolder` keys each file
by its casefolded stem, the canonical name the derived root also uses. A stem
is only ever `[a-z0-9_-]` characters, so a lookup cannot leave the folder, and
two files whose stems casefold alike are an ambiguity the lookup refuses
rather than picking one.

A template with no `<x#>` (`cact_1`, `bones`) is a legacy name: `x1_stem()`
gives None for it, as for `None` and an empty name. Those graphics' SLP ids
point into the install's classic `Data/DRS` archives instead (TASK-688's
ledger); whether the game draws them is not measured yet.

The packed file is `4.2P`, the inflated size as u32 and one raw LZ4 block; the
inner file's header is `3.0\\0` (u32 frame count, the table at 32) or `4.0X` /
`4.1X` (u16 count at +4, the main table's offset at +16, a secondary table's
at +20). A table row is the 2.0 format's 32 bytes, read here as `_drs.SlpFrame`.

`install_record()` is the compatibility record gen_unit_graphic_map writes
beside the aoede graphic map: the .dat's digest, each x1 file the tables draw
(graphics, building art and terrain textures) with its packed digest, and the
palettes those files' frames need. It holds digests only, never asset bytes:
an install whose required files match it is one the tables describe.
"""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from _drs import SlpFrame

SLP_SUBPATH = Path("Assets") / "SLP"
PALETTES_SUBPATH = Path("Assets") / "Palettes"
PALETTES_CONF = "palettes.conf"
# Each team slot's player palette, GAIA first: descape/slp_de.PLAYER_PALETTES (tests/test_aoede_art.py keeps them equal).
PLAYER_PALETTES = (
    "playercolor_grey.pal",
    "playercolor_blue.pal",
    "playercolor_red.pal",
    "playercolor_yellow.pal",
    "playercolor_brown.pal",
    "playercolor_orange.pal",
    "playercolor_green.pal",
    "playercolor_purple.pal",
    "playercolor_teal.pal",
)
# A frame's properties, as descape/slp_de.py reads them: 32-bit pixels, shadow and effect frames, the palette id.
_BITS_32 = 0x07
_NO_BODY = (1 << 25) | (1 << 27)
_PALETTE_SHIFT = 16
SCALE_MARK = "<x#>"
X1 = "x1"
PACKED_TAG = b"4.2P"
TAG_V3 = b"3.0\0"
TAGS_V4 = (b"4.0X", b"4.1X")
# The same bounds descape/slp_de.py puts on an inflate, so a hostile file costs no more here.
MAX_INFLATED = 32 << 20
MAX_RATIO = 64
_HEADER_SIZE = 32
_ROW = struct.Struct("<IIIIiiii")
_STEM = re.compile(r"[a-z0-9_\-]+")


def x1_stem(template: str | None) -> str | None:
    """A graphic's x1 file stem, casefolded: `<x#>` replaced by `x1`. None for a
    legacy name with no `<x#>`, `None`, an empty name or one with any character
    outside `[a-z0-9_-]` once folded."""
    if not template or SCALE_MARK not in template:
        return None
    stem = template.replace(SCALE_MARK, X1).casefold()
    return stem if _STEM.fullmatch(stem) else None


class AmbiguousStem(ValueError):
    """Two files in the folder casefold to the same stem."""


class NamedSlpFolder:
    """The `.slp` files of one folder by casefolded stem (any case of the
    extension). `collisions` holds each stem two or more files share; looking
    one up raises AmbiguousStem."""

    def __init__(self, folder: str | PathLike[str]) -> None:
        self.folder = Path(folder)
        found: dict[str, list[Path]] = {}
        if self.folder.is_dir():
            for path in self.folder.iterdir():
                if path.suffix.casefold() == ".slp" and path.is_file():
                    found.setdefault(path.stem.casefold(), []).append(path)
        self.collisions = {stem: sorted(paths) for stem, paths in found.items() if len(paths) > 1}
        self._files = {stem: paths[0] for stem, paths in found.items() if len(paths) == 1}

    def stems(self) -> list[str]:
        """Every unambiguous valid stem, sorted."""
        return sorted(stem for stem in self._files if _STEM.fullmatch(stem))

    def path(self, stem: str) -> Path | None:
        """The file for canonical `stem`, None when absent or not a valid stem."""
        if not _STEM.fullmatch(stem):
            return None
        if stem in self.collisions:
            raise AmbiguousStem(f"{stem}: {', '.join(p.name for p in self.collisions[stem])}")
        return self._files.get(stem)

    def has(self, stem: str) -> bool:
        return self.path(stem) is not None

    def read(self, stem: str) -> bytes:
        path = self.path(stem)
        if path is None:
            raise KeyError(f"{self.folder} holds no {stem}.slp")
        return path.read_bytes()


def art_folder(install: str | PathLike[str]) -> NamedSlpFolder:
    """The install's `Assets/SLP` lookup. FileNotFoundError when it holds no .slp."""
    folder = NamedSlpFolder(Path(install) / SLP_SUBPATH)
    if not folder.stems() and not folder.collisions:
        raise FileNotFoundError(f"{folder.folder}: no .slp files")
    return folder


@dataclass(slots=True)
class DeSlpHeader:
    tag: str
    frames: list[SlpFrame]
    secondary_count: int


def unpack(packed: bytes) -> bytes:
    """The inner file of a `4.2P` one. ValueError on another tag, an oversized
    or over-ratio declared size, a block that will not inflate to exactly it,
    or no lz4 module."""
    if len(packed) < 8 or packed[:4] != PACKED_TAG:
        raise ValueError(f"not a packed .slp: tag {packed[:4]!r}")
    (size,) = struct.unpack_from("<I", packed, 4)
    block = len(packed) - 8
    if size > MAX_INFLATED or size > block * MAX_RATIO:
        raise ValueError(f"declares {size} bytes inflated from a {block}-byte block")
    try:
        import lz4.block
    except ImportError:
        raise ValueError("the lz4 module is not installed") from None
    try:
        inner = lz4.block.decompress(memoryview(packed)[8:], uncompressed_size=size)
    except lz4.block.LZ4BlockError as exc:
        raise ValueError(f"LZ4 block does not inflate ({exc})") from None
    if len(inner) != size:
        raise ValueError(f"inflated to {len(inner)} bytes, not the declared {size}")
    return inner


def _rows(inner: bytes, at: int, count: int) -> list[SlpFrame]:
    if at < _HEADER_SIZE or at + count * _ROW.size > len(inner):
        raise ValueError(f"frame table of {count} at {at} runs past the {len(inner)}-byte file")
    return [SlpFrame(*_ROW.unpack_from(inner, at + i * _ROW.size)) for i in range(count)]


def slp_header(packed: bytes) -> DeSlpHeader:
    """A packed .slp's main frame rows (no pixels): tag, frames, and the secondary table's row count."""
    inner = unpack(packed)
    if len(inner) < _HEADER_SIZE:
        raise ValueError(f"too short for an SLP header ({len(inner)} bytes)")
    tag = inner[:4]
    if tag == TAG_V3:
        (count,) = struct.unpack_from("<I", inner, 4)
        return DeSlpHeader(tag.decode("latin-1"), _rows(inner, _HEADER_SIZE, count), 0)
    if tag not in TAGS_V4:
        raise ValueError(f"not an AoE:DE .slp: version tag {tag!r}")
    (count,) = struct.unpack_from("<H", inner, 4)
    main_at, secondary_at = struct.unpack_from("<II", inner, 16)
    frames = _rows(inner, main_at, count)
    secondary = len(_rows(inner, secondary_at, count)) if secondary_at else 0
    return DeSlpHeader(tag.decode("latin-1"), frames, secondary)


def terrain_stem(terrains, terrain) -> str | None:
    """A terrain's x1 texture stem: its own name_2 template's, else its terrain_to_draw terrain's, one step."""
    own = x1_stem(terrain.name_2)
    if own is not None or not 0 <= terrain.terrain_to_draw < len(terrains):
        return own
    return x1_stem(terrains[terrain.terrain_to_draw].name_2)


def texture_stems(terrains, art: NamedSlpFolder) -> dict[int, str]:
    """Each enabled terrain's drawn x1 stem (terrain_stem()) that `art` holds, by terrain id."""
    stems = {}
    for i, terrain in enumerate(terrains):
        stem = terrain_stem(terrains, terrain) if terrain.enabled else None
        if stem is not None and art.has(stem):
            stems[i] = stem
    return stems


def palette_files(install: str | PathLike[str]) -> dict[int, str]:
    """palettes.conf's `<id>,<file>` lines under Assets/Palettes, id -> file name, read as
    descape/slp_de.read_palettes() reads them: comments, blank lines and an entry that is not a
    plain file name are skipped. OSError with no palettes.conf."""
    names = {}
    for raw in (Path(install) / PALETTES_SUBPATH / PALETTES_CONF).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        key, _, name = line.partition(",")
        name = name.strip()
        if key.strip().isdigit() and name and Path(name).name == name and name not in (".", ".."):
            names[int(key)] = name
    return names


def body_palette_ids(header: DeSlpHeader) -> set[int]:
    """The palettes.conf ids an 8-bit body frame of the file indexes: what decoding its art needs
    beside the player palettes. 32-bit, shadow, effect and empty frames need none."""
    return {
        (frame.properties >> _PALETTE_SHIFT) & 0xFF
        for frame in header.frames
        if frame.properties & _BITS_32 != _BITS_32 and not frame.properties & _NO_BODY and frame.width and frame.height
    }


def _digest(data: bytes) -> dict[str, object]:
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def install_record(install: str | PathLike[str], dat_subpath: Path, stems: Iterable[str]) -> dict[str, object]:
    """The compatibility record for tables drawn from `stems` (canonical x1 stems): the .dat's
    digest, each stem's packed file digest, and the digests of palettes.conf, the palettes the
    files' 8-bit body frames name and the player palettes. Raises KeyError for a stem the
    install lacks, ValueError for a damaged file or a palette id palettes.conf does not list,
    OSError for an unreadable palette."""
    install = Path(install)
    folder = art_folder(install)
    slp: dict[str, dict[str, object]] = {}
    palette_ids: set[int] = set()
    for stem in sorted(set(stems)):
        data = folder.read(stem)
        slp[stem] = _digest(data)
        palette_ids |= body_palette_ids(slp_header(data))
    names = palette_files(install)
    unlisted = sorted(palette_ids - names.keys())
    if unlisted:
        raise ValueError(f"palettes.conf lists no palette {unlisted}, which the art's frames name")
    wanted = {PALETTES_CONF, *PLAYER_PALETTES, *(names[i] for i in palette_ids)}
    palettes = {name: _digest((install / PALETTES_SUBPATH / name).read_bytes()) for name in sorted(wanted)}
    dat = (install / dat_subpath).read_bytes()
    return {
        "_comment": "The install files these tables describe, digests only: see tools/_aoede_art.py install_record().",
        "dat": {"file": dat_subpath.as_posix(), **_digest(dat)},
        "slp": slp,
        "palettes": palettes,
    }
