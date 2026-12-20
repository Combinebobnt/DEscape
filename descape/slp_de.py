"""Age of Empires: Definitive Edition's .slp art: the packed file, its three
inner layouts and their pixels, walked with slp_decoder.SLPArt's interface.

Measured on the x1 files of Steam app 1017900 build 12673858 (2026-12-18):
every frame of all 607, both tables, walks to its row edges with the stream of
each row ending where the next row's starts.

Every file in Assets/SLP is packed: `4.2P`, the inflated size as u32, then one
raw LZ4 block (unpack()). The inner file is one of:

- `4.0X` (526 x1 files) and `4.1X` (42, the corpse `decay` graphics): the
  frame count as u16 at +4, the main frame table's offset at +16 and a
  secondary table's at +20 (0 for none), each `count` 32-byte entries.
- `3.0\\0` (39, the terrain and a few units): u32 count at +4, the table at
  32, no secondary table.

An entry is the 2.0 format's (command table, edge table, a zero, properties,
width, height, hotspot x and y). Its properties say how a pixel is stored:

- Low three bits 7: 32-bit. A colour pixel is four bytes B, G, R, A, with
  straight alpha, and extended command 0x9E is a run of that many such pixels
  (a count byte, then the pixels: the translucent edge).
- Else 8-bit. A colour byte indexes the palette whose palettes.conf id is
  bits 16..23 (1 units, 2 nature, 3..6, 9 and 10 the architectures, 54
  effects, 56 the red player palette for blood).
- `4.1X`'s main frames store two bytes a pixel, colour and player alike: the
  first indexes as above, the second is not drawn. It varies between a
  corpse's frames the way a dissolve threshold would, so a frame draws whole.

A player-colour pixel indexes its owner's playercolor palette
(PLAYER_PALETTES), kept as smx_decoder's palette mark as SLPArt keeps it.

Two kinds of main frame carry no body and decode to no MAIN (SLPDEFrame.role):
a shadow (bit 25, palette 0: the last frames of four Greek buildings,
outline-like material when drawn) and an effect (bit 27, palette 0: every
frame of the 35 fire, smoke, impact and waterfall files whose header flags
are 8). Effects are animated and out of scope; they look right only under
palettes.conf's 54, not the unlisted fire_palette.pal.

Every graphic stores all its facings, angle-major (246 graphics hold exactly
angle_count * frame_count frames), so nothing is mirrored. Stored index 0
points screen-east and the index walks clockwise (p_all_ballista's bolt at
0, 4, 8, 12, 16 and 24 of 32), as DE's .sld art does. A terrain tile is
81 x 41 (an 80 x 40 diamond and its seam) and the 3x3 farm 247 px wide, so the
art is at 96/80 of DE's 96-px tile. The secondary table holds one frame per
main frame, shadows for the most part (bit 25): walked and bounds-checked,
never drawn or counted as frames.

The command stream is the 2.0 format's (slp_decoder) with only the commands
the files use: colour runs, skips, long forms, player runs and fills, colour
fills, 0x9E in 32-bit frames and the row end. Any other command raises, so an
unknown one never ends a row early.

No Qt. lz4 is imported only by unpack(), so a missing codec costs this format
alone.
"""

from __future__ import annotations

import struct
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from descape import debug_log
from descape.sld_decoder import DecodedFrame, LayerKind
from descape.slp_decoder import DEFAULT_PLAYER_SHADES, EMPTY_ROW, SLPError, load_palette_rgba
from descape.smx_decoder import PALETTE_MARK

PACKED_TAG = b"4.2P"
TAGS_V4 = (b"4.0X", b"4.1X")
TAG_V3 = b"3.0\x00"
TWO_BYTE_TAG = b"4.1X"
HEADER_SIZE = 32
ENTRY_SIZE = 32
# The largest x1 file inflates to 10.9 MB and the best ratio is 15.5: past these a file is refused before allocation.
MAX_INFLATED = 32 << 20
MAX_RATIO = 64
# The largest x1 frame is 457 x 442; a side or area past these is a corrupt entry, not art.
MAX_FRAME_SIDE = 2048
MAX_FRAME_PIXELS = 1 << 22
# Bits 16..23 of a frame's properties: its palettes.conf id.
PALETTE_SHIFT, PALETTE_MASK = 16, 0xFF
BITS_32 = 0x07
SHADOW_FRAME = 1 << 25
EFFECT_FRAME = 1 << 27
# The extended command running 32-bit pixels.
ALPHA_RUN = 0x9E
# Each team slot's player palette, GAIA first, then players 1..8 in palettes.conf's 55..62 order, which is
# Data/playercolours.json's. GAIA's grey is that file's ninth entry, not yet checked in the game's editor.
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
PALETTES_CONF = "palettes.conf"


def unpack(packed: bytes) -> bytes:
    """The inner file of a packed (`4.2P`) one. Raises SLPError on another tag,
    a declared size past MAX_INFLATED or MAX_RATIO times the block, a block that
    does not inflate to exactly that size, or no lz4 module."""
    if len(packed) < 8 or packed[:4] != PACKED_TAG:
        raise SLPError(f"not a packed .slp: tag {packed[:4]!r}")
    (size,) = struct.unpack_from("<I", packed, 4)
    block = len(packed) - 8
    if size > MAX_INFLATED or size > block * MAX_RATIO:
        raise SLPError(f"declares {size} bytes inflated from a {block}-byte block")
    try:
        import lz4.block
    except ImportError:
        raise SLPError("the lz4 module is not installed") from None
    try:
        inner = lz4.block.decompress(memoryview(packed)[8:], uncompressed_size=size)
    except lz4.block.LZ4BlockError as exc:
        raise SLPError(f"LZ4 block does not inflate ({exc})") from None
    if len(inner) != size:
        raise SLPError(f"inflated to {len(inner)} bytes, not the declared {size}")
    return inner


def inner_bytes(data: bytes) -> bytes:
    """`data` unpacked when packed, else as is."""
    return unpack(data) if data[:4] == PACKED_TAG else data


@dataclass(frozen=True, slots=True)
class SLPDEFrame:
    """One walked frame: its box, hotspot, table offsets and properties."""

    width: int
    height: int
    hotspot_x: int
    hotspot_y: int
    command_table: int
    edge_table: int
    properties: int

    @property
    def palette_id(self) -> int:
        return (self.properties >> PALETTE_SHIFT) & PALETTE_MASK

    @property
    def true_colour(self) -> bool:
        return self.properties & BITS_32 == BITS_32

    @property
    def role(self) -> str:
        """"effect" (bit 27), "shadow" (bit 25) or "body": only a body decodes to MAIN."""
        if self.properties & EFFECT_FRAME:
            return "effect"
        return "shadow" if self.properties & SHADOW_FRAME else "body"


def _walk_table(data: bytes, at: int, count: int, two_byte: bool) -> tuple[SLPDEFrame, ...]:
    size = len(data)
    if at < HEADER_SIZE or at + count * ENTRY_SIZE > size:
        raise SLPError(f"frame table of {count} at {at} runs past the {size}-byte file")
    frames = []
    for position in range(count):
        commands, edges, _zero, properties, width, height, hotspot_x, hotspot_y = struct.unpack_from(
            "<IIIIiiii", data, at + position * ENTRY_SIZE
        )
        if not (0 <= width <= MAX_FRAME_SIDE and 0 <= height <= MAX_FRAME_SIDE) or width * height > MAX_FRAME_PIXELS:
            raise SLPError(f"frame {position} is {width}x{height}")
        if properties & BITS_32 not in (0, BITS_32):
            raise SLPError(f"frame {position} stores pixels as {properties & BITS_32}, neither 8- nor 32-bit")
        if two_byte and properties & BITS_32:
            raise SLPError(f"frame {position} is a 32-bit frame in a two-byte file")
        if height and (commands + 4 * height > size or edges + 4 * height > size):
            raise SLPError(f"frame {position} row tables run past the end of the file")
        frames.append(SLPDEFrame(width, height, hotspot_x, hotspot_y, commands, edges, properties))
    return tuple(frames)


class SLPDEArt:
    """A walked AoE:DE .slp with sld_decoder.SLDFile's interface: construction
    reads both frame tables, pixels are decoded only by decode_frame(). Takes
    the packed file or its inner bytes; keep_data and release_data() hold the
    inner bytes, as SLPArt holds its file's."""

    def __init__(self, data: bytes, *, keep_data: bool = True):
        inner = inner_bytes(data)
        self.data: bytes | None = inner
        self.byte_length = len(inner)
        self.tag = inner[:4]
        self._frames, self.secondary = self._walk(inner)
        if not keep_data:
            self.data = None

    @classmethod
    def from_file(cls, path: str | Path, *, keep_data: bool = True) -> SLPDEArt:
        return cls(Path(path).read_bytes(), keep_data=keep_data)

    def release_data(self) -> bytes | None:
        data, self.data = self.data, None
        return data

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def frames(self) -> Sequence[SLPDEFrame]:
        return self._frames

    @property
    def two_byte(self) -> bool:
        return self.tag == TWO_BYTE_TAG

    @staticmethod
    def _walk(data: bytes) -> tuple[tuple[SLPDEFrame, ...], tuple[SLPDEFrame, ...]]:
        if len(data) < HEADER_SIZE:
            raise SLPError(f"too short to hold an SLP header ({len(data)} bytes)")
        tag = data[:4]
        if tag == TAG_V3:
            (count,) = struct.unpack_from("<I", data, 4)
            return _walk_table(data, HEADER_SIZE, count, False), ()
        if tag not in TAGS_V4:
            raise SLPError(f"not an AoE:DE .slp: version tag {tag!r}")
        (count,) = struct.unpack_from("<H", data, 4)
        main_at, secondary_at = struct.unpack_from("<II", data, 16)
        two_byte = tag == TWO_BYTE_TAG
        main = _walk_table(data, main_at, count, two_byte)
        # The secondary table's frames are 8-bit (shadows) even in a two-byte file.
        secondary = _walk_table(data, secondary_at, count, False) if secondary_at else ()
        return main, secondary

    def _bytes(self, data: bytes | None) -> bytes:
        if data is None:
            if self.data is None:
                raise SLPError("walked with keep_data=False and decoded without passing the file's bytes")
            return self.data
        data = inner_bytes(data)
        if len(data) != self.byte_length:
            raise SLPError(f"file is {len(data)} bytes but was walked at {self.byte_length}; it changed on disk")
        return data

    def pixel_bytes(self, frame: SLPDEFrame, secondary: bool = False) -> tuple[int, int]:
        """(colour, player) bytes a pixel of `frame` stores; player 0 where the frame may hold no player pixel."""
        if frame.true_colour:
            return 4, 0
        if self.two_byte and not secondary:
            return 2, 2
        return 1, 1

    def runs(self, index: int, data: bytes | None = None, *, secondary: bool = False):
        """decode_runs() of a main frame (or with `secondary` the secondary table's), for checks and tools."""
        frame = (self.secondary if secondary else self._frames)[index]
        if frame.width == 0 or frame.height == 0:
            return np.zeros((frame.height, frame.width, 1), np.uint8), np.zeros((frame.height, frame.width), np.uint8)
        return decode_runs(self._bytes(data), frame, *self.pixel_bytes(frame, secondary))

    def decode_frame(
        self,
        index: int,
        data: bytes | None = None,
        palettes: Mapping[int, np.ndarray] | None = None,
        *,
        kinds: Collection[LayerKind] | None = None,
        window_to_main: bool = True,
        shades: np.ndarray | None = None,
        rows: np.ndarray | None = None,
    ) -> DecodedFrame:
        """MAIN and PLAYERCOLOR of a main frame as canvas-space RGBA, the canvas
        being the frame's box (window_to_main is accepted for SLDFile's
        signature). `palettes` maps a palettes.conf id to its (n, 4) uint8 RGBA
        array, `rows` and `shades` are SLPArt.decode_frame()'s. SHADOW is never
        decoded: the shadows are the secondary table's. A shadow or effect
        frame (SLPDEFrame.role) gives its box and hotspot alone, its stream
        still checked.

        Raises SLPError when an 8-bit frame's palette is not in `palettes`, on a
        command stream that overruns its row or the file or uses a command the
        format does not, on an index past the palette, and on bytes that are
        not the length the walk saw."""
        del window_to_main
        data = self._bytes(data)
        frame = self._frames[index]
        if frame.width == 0 or frame.height == 0:
            return DecodedFrame(frame.width, frame.height, frame.hotspot_x, frame.hotspot_y)
        colour_bytes, player_bytes = self.pixel_bytes(frame)
        values, kind = decode_runs(data, frame, colour_bytes, player_bytes)
        if frame.role != "body":
            return DecodedFrame(frame.width, frame.height, frame.hotspot_x, frame.hotspot_y)

        def want(layer: LayerKind) -> bool:
            return kinds is None or layer in kinds

        colour = kind == KIND_COLOUR
        player = kind == KIND_PLAYER
        index_of = values[..., 0]
        main = None
        if want(LayerKind.MAIN):
            main = np.zeros((frame.height, frame.width, 4), dtype=np.uint8)
            if frame.true_colour:
                main[colour] = values[colour][:, [2, 1, 0, 3]]
            elif colour.any():
                palette = None if palettes is None else palettes.get(frame.palette_id)
                if palette is None:
                    raise SLPError(f"frame {index} uses palette {frame.palette_id}, which is not loaded")
                if int(index_of[colour].max()) >= len(palette):
                    raise SLPError(f"frame {index} indexes past palette {frame.palette_id}'s {len(palette)} entries")
                main[colour] = palette[index_of[colour]]
                main[colour, 3] = 255
            if player.any():
                if rows is None:
                    greys = DEFAULT_PLAYER_SHADES if shades is None else shades
                    main[player, :3] = greys[index_of[player]][:, None]
                else:
                    main[player, :3] = rows[0][index_of[player]]
                main[player, 3] = 255
        playercolor = None
        if want(LayerKind.PLAYERCOLOR) and player.any():
            playercolor = np.zeros((frame.height, frame.width, 4), dtype=np.uint8)
            if rows is None:
                playercolor[player] = (255, 0, 0, 255)
            else:
                playercolor[player, 1] = index_of[player]
                playercolor[player, 2] = PALETTE_MARK
                playercolor[player, 3] = 255
        return DecodedFrame(frame.width, frame.height, frame.hotspot_x, frame.hotspot_y, main=main, playercolor=playercolor)


KIND_COLOUR, KIND_PLAYER = 1, 2
# Commands a row may run past one per pixel it covers: its end, plus a little room for zero-count commands.
ROW_SLACK = 4


def decode_runs(data: bytes, frame: SLPDEFrame, colour_bytes: int, player_bytes: int) -> tuple[np.ndarray, np.ndarray]:
    """(values (height, width, colour_bytes), kind (height, width)), both uint8:
    each pixel's stored bytes and which command drew it (0 none, KIND_COLOUR,
    KIND_PLAYER). A player pixel's bytes sit at its first player_bytes. Raises
    SLPError on a row whose commands do not end exactly at its right edge, read
    past the file, or use a command the format does not (player_bytes 0: any
    player command)."""
    width, height = frame.width, frame.height
    values = np.zeros((height, width, colour_bytes), dtype=np.uint8)
    kind = np.zeros((height, width), dtype=np.uint8)
    edges = struct.unpack_from(f"<{2 * height}H", data, frame.edge_table)
    starts = struct.unpack_from(f"<{height}I", data, frame.command_table)
    buffer = np.frombuffer(data, dtype=np.uint8)
    size = len(data)
    try:
        for y in range(height):
            left, right = edges[2 * y], edges[2 * y + 1]
            if left == EMPTY_ROW or right == EMPTY_ROW:
                continue
            if left + right > width:
                raise SLPError(f"row {y}'s edges {left} and {right} overlap in {width} px")
            x, pos, stop = left, starts[y], width - right
            # A zero-count command moves nothing, so a row may hold only a few past one a pixel.
            budget = stop - left + ROW_SLACK
            while True:
                budget -= 1
                if budget < 0:
                    raise SLPError(f"row {y} runs more commands than its {stop - left} px allow")
                command = data[pos]
                pos += 1
                low = command & 0x0F
                if low == 0x0F:
                    break
                pair = command & 0x03
                drawn, per, fill = 0, 0, False
                if low == 0x0E:
                    if command != ALPHA_RUN or colour_bytes != 4:
                        raise SLPError(f"row {y} uses extended command {command:#04x}")
                    count = data[pos]
                    pos += 1
                    drawn, per = KIND_COLOUR, 4
                elif low in (0x06, 0x07, 0x0A, 0x0B):
                    if low == 0x0B or (low != 0x07 and not player_bytes):
                        raise SLPError(f"row {y} uses command {command:#04x}")
                    count = command >> 4
                    if count == 0:
                        count = data[pos]
                        pos += 1
                    drawn = KIND_COLOUR if low == 0x07 else KIND_PLAYER
                    per = colour_bytes if low == 0x07 else player_bytes
                    fill = low != 0x06
                elif pair == 0x00:
                    count, drawn, per = command >> 2, KIND_COLOUR, colour_bytes
                elif pair == 0x01:
                    count = command >> 2
                    if count == 0:
                        count = data[pos]
                        pos += 1
                else:
                    count = ((command & 0xF0) << 4) + data[pos]
                    pos += 1
                    if pair == 0x02:
                        drawn, per = KIND_COLOUR, colour_bytes
                end = x + count
                if end > stop:
                    raise SLPError(f"row {y} commands overrun its {stop} px")
                if drawn:
                    kind[y, x:end] = drawn
                    if fill:
                        if pos + per > size:
                            raise IndexError
                        values[y, x:end, :per] = buffer[pos : pos + per]
                        pos += per
                    else:
                        taken = count * per
                        if pos + taken > size:
                            raise IndexError
                        values[y, x:end, :per] = buffer[pos : pos + taken].reshape(count, per)
                        pos += taken
                x = end
            if x != stop:
                raise SLPError(f"row {y} commands end at {x}, not its right edge {stop}")
    except IndexError:
        raise SLPError("commands run past the end of the file") from None
    return values, kind


def load_slp_de(path: str | Path, *, keep_data: bool = True) -> SLPDEArt | None:
    """Walks a packed or unpacked AoE:DE .slp, or None if it can't be read.
    Never raises, like sld_decoder.load_sld()."""
    try:
        return SLPDEArt.from_file(path, keep_data=keep_data)
    except (SLPError, OSError) as exc:
        debug_log.log(f"slp-de: {Path(path).name} not readable ({exc})", level=debug_log.WARNING)
        return None


def read_palettes(folder: Path) -> dict[int, np.ndarray]:
    """palettes.conf's palettes in `folder`, id -> (n, 4) uint8 RGBA. A line is
    `<id>,<file>`; `//` comments and blank lines are skipped, and so is an entry
    that is not a plain file name in the folder or will not read as JASC-PAL
    (the .palx modulation table, logged). Raises OSError with no palettes.conf."""
    palettes = {}
    for raw in (folder / PALETTES_CONF).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        key, _, name = line.partition(",")
        name = name.strip()
        if not key.strip().isdigit() or not name or Path(name).name != name or name in (".", ".."):
            debug_log.log(f"slp-de: palettes.conf line {line!r} skipped", level=debug_log.WARNING)
            continue
        try:
            palettes[int(key)] = palette_array(folder / name)
        except (OSError, ValueError, IndexError) as exc:
            debug_log.log(f"slp-de: palette {name} unreadable ({exc!r})", level=debug_log.INFO)
    return palettes


def palette_array(path: Path) -> np.ndarray:
    """A JASC-PAL file as (n, 4) uint8 RGBA. Raises ValueError for another format or a bad row."""
    colours = load_palette_rgba(path)
    if not colours:
        raise ValueError(f"{path.name} holds no colours")
    return np.asarray(colours, dtype=np.uint8)


def read_player_rows(folder: Path) -> np.ndarray:
    """(9, 256, 3) uint8: each team slot's player palette (PLAYER_PALETTES), GAIA first. Raises OSError or
    ValueError when one is missing or short."""
    rows = []
    for name in PLAYER_PALETTES:
        palette = palette_array(folder / name)
        if len(palette) < 256:
            raise ValueError(f"{name} holds {len(palette)} colours, not 256")
        rows.append(palette[:256, :3])
    return np.ascontiguousarray(np.stack(rows))
