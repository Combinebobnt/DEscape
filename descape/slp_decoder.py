"""Decodes .slp files (the classic Genie-engine sprite format, still used for
UI icons in AoE2:DE's resources/_common/drs/interface/*.slp) to Pillow images.

No third-party SLP library was usable here: the one public Python
implementation found (fredreichbier/genie) is Python-2-only under the hood
(xrange, print-statements, an ancient `construct` API) and not a drop-in
dependency. Its documentation of the format is accurate, though, and this is a
compact, modern reimplementation of the same documented opcode stream --
verified against real AoE2:DE files (version tag "2.0N"), not just AoK-era
".slp"s the reference implementation targeted.

Palettes are the separate, plain-text JASC-PAL files AoE2:DE ships in
resources/_common/palettes/*.pal -- see load_palette().

SLPFile draws DE's interface icons to Pillow images. SLPArt is the unit-art
walker for a game whose Game.art is "slp" (the 1999 game, docs/GAME_DATA.md):
sld_decoder.SLDFile's interface over the same command stream, decoded a run at
a time into numpy arrays.
"""

from __future__ import annotations

import struct
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from descape import debug_log
from descape.sld_decoder import DecodedFrame, LayerKind, SLDError
from descape.smx_decoder import PALETTE_MARK

HEADER_SIZE = 32
FRAME_ENTRY_SIZE = 32
TRANSPARENT = (0, 0, 0, 0)
VERSION_TAGS = (b"2.0N", b"2.0#")
EMPTY_ROW = 0x8000
# A frame side past this is a corrupt header, not art: the largest frame in the 1999 game's graphics is 829 px.
MAX_FRAME_SIDE = 8192
# SHADOW's alpha where a shadow command draws: the game darkens the ground there, it stores no shade.
SHADOW_ALPHA = 96


def load_palette(path: str | Path) -> list[tuple[int, int, int]]:
    """Parses a JASC-PAL file into a list of (r, g, b) tuples."""
    return [colour[:3] for colour in load_palette_rgba(path)]


def load_palette_rgba(path: str | Path) -> list[tuple[int, int, int, int]]:
    """Parses a JASC-PAL file, or DE's .palx variant (an `$ALPHA <n>` line, then
    RGBA rows), into (r, g, b, a) tuples. Alpha is the fourth column only in a
    file with an `$ALPHA` line: DE's 1024-entry .pal rows carry a fourth value
    too, and treating it as opacity would make half of b_scen.pal translucent.
    Elsewhere a is 255. `#` comment lines are skipped."""
    lines = Path(path).read_text().splitlines()
    if not lines or lines[0].strip() != "JASC-PAL":
        raise ValueError(f"{path} is not a JASC-PAL file")
    count = int(lines[2].strip())
    rows = [line.split() for line in lines[3:] if line.strip() and not line.lstrip().startswith(("#", "$"))]
    has_alpha = any(line.lstrip().startswith("$ALPHA") for line in lines[3:])
    colors = []
    for parts in rows[:count]:
        alpha = int(parts[3]) if has_alpha and len(parts) > 3 else 255
        colors.append((int(parts[0]), int(parts[1]), int(parts[2]), alpha))
    return colors


@dataclass
class _FrameHeader:
    cmd_table_offset: int
    outline_table_offset: int
    palette_offset: int
    properties: int
    width: int
    height: int
    hotspot_x: int
    hotspot_y: int


class SLPFile:
    def __init__(self, data: bytes):
        self.data = data
        version = data[0:4]
        if version not in VERSION_TAGS:
            raise ValueError(f"Unrecognized SLP version tag: {version!r}")
        (num_frames,) = struct.unpack_from("<I", data, 4)
        self.frame_headers: list[_FrameHeader] = []
        off = HEADER_SIZE
        for _ in range(num_frames):
            fh = _FrameHeader(*struct.unpack_from("<IIIIiiii", data, off))
            self.frame_headers.append(fh)
            off += FRAME_ENTRY_SIZE

    @classmethod
    def from_file(cls, path: str | Path) -> SLPFile:
        return cls(Path(path).read_bytes())

    @property
    def num_frames(self) -> int:
        return len(self.frame_headers)

    def decode_frame(
        self, index: int, palette: list[tuple[int, int, int]], player: int = 1
    ) -> Image.Image:
        fh = self.frame_headers[index]
        d = self.data
        w, h = fh.width, fh.height
        img = Image.new("RGBA", (w, h), TRANSPARENT)
        px = img.load()

        # Row boundary (left/right transparent-padding) table.
        left_boundaries: list[int | None] = []
        pos = fh.outline_table_offset
        for _y in range(h):
            left, right = struct.unpack_from("<HH", d, pos)
            pos += 4
            if left == 0x8000 or right == 0x8000:
                left_boundaries.append(None)  # fully transparent row
            else:
                left_boundaries.append(left)

        # Per-row command-stream start offsets.
        command_offsets = []
        pos = fh.cmd_table_offset
        for _y in range(h):
            (o,) = struct.unpack_from("<I", d, pos)
            command_offsets.append(o)
            pos += 4

        def palette_color(idx: int) -> tuple[int, int, int]:
            if 0 <= idx < len(palette):
                return palette[idx]
            return (255, 0, 255)  # visibly-wrong magenta, not silently black

        def player_color(relindex: int) -> tuple[int, int, int]:
            return palette_color(player * 16 + relindex)

        y = 0
        while y < h and left_boundaries[y] is None:
            y += 1
        if y >= h:
            return img  # every row transparent
        x = left_boundaries[y]
        pos = command_offsets[y]

        def get_byte() -> int:
            nonlocal pos
            b = d[pos]
            pos += 1
            return b

        def draw(amount: int, color) -> None:
            nonlocal x
            if color is not None:
                for i in range(amount):
                    if 0 <= x + i < w:
                        px[x + i, y] = (*color, 255)
            x += amount

        while y < h:
            opcode = get_byte()
            twobit = opcode & 0b11
            fourbit = opcode & 0b1111

            if fourbit == 0x0F:
                y += 1
                if y < h:
                    while y < h and left_boundaries[y] is None:
                        y += 1
                    if y < h:
                        x = left_boundaries[y]
                        pos = command_offsets[y]
                continue
            if fourbit == 0x06:
                amount = (opcode >> 4) or get_byte()
                for _ in range(amount):
                    draw(1, player_color(get_byte()))
            elif fourbit == 0x0E:
                extended = opcode >> 4
                if extended in (4, 6):
                    idx = 0 if extended == 4 else player * 16
                    draw(1, palette_color(idx))
                elif extended in (5, 7):
                    amount = get_byte()
                    idx = 0 if extended == 5 else player * 16
                    draw(amount, palette_color(idx))
                # extended in (0, 1, 2, 3): shadow/flip-only markers, no pixels
            elif fourbit == 0x07:
                amount = (opcode >> 4) or get_byte()
                draw(amount, palette_color(get_byte()))
            elif fourbit == 0x0A:
                amount = (opcode >> 4) or get_byte()
                draw(amount, player_color(get_byte()))
            elif fourbit == 0x0B:
                amount = (opcode >> 4) or get_byte()
                draw(amount, None)
            elif twobit == 0:
                amount = opcode >> 2
                for _ in range(amount):
                    draw(1, palette_color(get_byte()))
            elif twobit == 1:
                amount = opcode >> 2
                if amount == 0:
                    amount = get_byte()
                draw(amount, None)
            elif twobit == 2:
                amount = ((opcode & 0xF0) << 4) + get_byte()
                for _ in range(amount):
                    draw(1, palette_color(get_byte()))
            elif twobit == 3:
                amount = ((opcode & 0xF0) << 4) + get_byte()
                draw(amount, None)
            else:
                raise ValueError(f"Unhandled SLP opcode {opcode:#x} at frame {index}")

        return img


class SLPError(SLDError):
    """A .slp file SLPArt will not read. An SLDError, so a caller's existing
    `except SLDError` covers every walked format."""


@dataclass(frozen=True, slots=True)
class SLPFrame:
    """One walked frame: its box, hotspot and the two table offsets."""

    width: int
    height: int
    hotspot_x: int
    hotspot_y: int
    command_table: int
    edge_table: int


_KIND_COLOUR, _KIND_PLAYER, _KIND_SHADOW = 1, 2, 3
# Used when the caller has no neutral ramp: one mid grey, as smx_decoder.DEFAULT_PLAYER_SHADES.
DEFAULT_PLAYER_SHADES = np.full(256, 96, dtype=np.uint8)


class SLPArt:
    """A walked .slp file with sld_decoder.SLDFile's interface: construction
    reads the frame table, pixels are decoded only by decode_frame().
    keep_data and release_data() behave as SLDFile's do.

    The layer model is smx_decoder's. With `rows` a player-colour pixel keeps
    its stored index: MAIN is GAIA's row there and PLAYERCOLOR the palette mark
    (smx_decoder.PALETTE_MARK), so unit_sprites' tint writes the owner's row
    colour. Without, the fallback .sld model: `shades` at the index in MAIN (a
    neutral grey) plus full coverage in PLAYERCOLOR, shaded by the owner's
    colour (team_tint). Shadow commands fill SHADOW; outline commands (drawn by the game
    only behind a building) are skipped.

    Decodes only the facings the file holds: a mirrored facing is the caller's
    flip of a stored frame."""

    def __init__(self, data: bytes, *, keep_data: bool = True):
        self.data: bytes | None = data
        self.byte_length = len(data)
        self._frames: tuple[SLPFrame, ...] = self._walk(data)
        if not keep_data:
            self.data = None

    @classmethod
    def from_file(cls, path: str | Path, *, keep_data: bool = True) -> SLPArt:
        return cls(Path(path).read_bytes(), keep_data=keep_data)

    def release_data(self) -> bytes | None:
        data, self.data = self.data, None
        return data

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def frames(self) -> Sequence[SLPFrame]:
        return self._frames

    @staticmethod
    def _walk(data: bytes) -> tuple[SLPFrame, ...]:
        size = len(data)
        if size < HEADER_SIZE:
            raise SLPError(f"too short to hold an SLP header ({size} bytes)")
        if data[0:4] not in VERSION_TAGS:
            raise SLPError(f"not an SLP file: version tag {data[0:4]!r}")
        (count,) = struct.unpack_from("<i", data, 4)
        if count < 0 or HEADER_SIZE + count * FRAME_ENTRY_SIZE > size:
            raise SLPError(f"frame table of {count} frames runs past the end of the file")
        frames = []
        for position in range(count):
            commands, edges, _palette, _properties, width, height, hotspot_x, hotspot_y = struct.unpack_from(
                "<IIIIiiii", data, HEADER_SIZE + position * FRAME_ENTRY_SIZE
            )
            if not (0 <= width <= MAX_FRAME_SIDE and 0 <= height <= MAX_FRAME_SIDE):
                raise SLPError(f"frame {position} is {width}x{height}")
            if commands + 4 * height > size or edges + 4 * height > size:
                raise SLPError(f"frame {position} row tables run past the end of the file")
            frames.append(SLPFrame(width, height, hotspot_x, hotspot_y, commands, edges))
        return tuple(frames)

    def decode_frame(
        self,
        index: int,
        data: bytes | None = None,
        palette: np.ndarray | None = None,
        *,
        kinds: Collection[LayerKind] | None = None,
        window_to_main: bool = True,
        shades: np.ndarray | None = None,
        rows: np.ndarray | None = None,
    ) -> DecodedFrame:
        """MAIN, PLAYERCOLOR and SHADOW of one frame as canvas-space RGBA, the
        canvas being the frame's own box (window_to_main is accepted for
        SLDFile's signature; an SLP frame has no larger canvas). `palette` is
        an (n, 4) uint8 RGBA array (smx_decoder.palette_array()), `rows` a
        (9, 256, 3) uint8 array of each team slot's colours by stored index
        (sprite_art.player_rows()), `shades` the 256 MAIN greys used without it.

        Raises SLPError with no palette, on a command stream that overruns its
        row or the file, on a colour past the palette, and on bytes that are
        not the length the walk saw."""
        del window_to_main
        if data is None:
            data = self.data
            if data is None:
                raise SLPError("walked with keep_data=False and decoded without passing the file's bytes")
        elif len(data) != self.byte_length:
            raise SLPError(f"file is {len(data)} bytes but was walked at {self.byte_length}; it changed on disk")
        if palette is None:
            raise SLPError("decoded without a palette")
        frame = self._frames[index]
        if frame.width == 0 or frame.height == 0:
            return DecodedFrame(frame.width, frame.height, frame.hotspot_x, frame.hotspot_y)
        try:
            values, kind = _decode_runs(data, frame)
        except IndexError:
            raise SLPError(f"frame {index} commands run past the end of the file") from None

        def want(layer: LayerKind) -> bool:
            return kinds is None or layer in kinds

        colour = kind == _KIND_COLOUR
        player = kind == _KIND_PLAYER
        main = None
        if want(LayerKind.MAIN):
            if colour.any() and int(values[colour].max()) >= len(palette):
                raise SLPError(f"frame {index} indexes past its {len(palette)}-entry palette")
            main = np.zeros((frame.height, frame.width, 4), dtype=np.uint8)
            main[colour] = palette[values[colour]]
            main[colour, 3] = 255
            if rows is None:
                greys = DEFAULT_PLAYER_SHADES if shades is None else shades
                main[player, :3] = greys[values[player]][:, None]
            else:
                main[player, :3] = rows[0][values[player]]
            main[player, 3] = 255
        playercolor = None
        if want(LayerKind.PLAYERCOLOR) and player.any():
            playercolor = np.zeros((frame.height, frame.width, 4), dtype=np.uint8)
            if rows is None:
                playercolor[player] = (255, 0, 0, 255)
            else:
                playercolor[player, 1] = values[player]
                playercolor[player, 2] = PALETTE_MARK
                playercolor[player, 3] = 255
        shadow = None
        if want(LayerKind.SHADOW) and (shaded := kind == _KIND_SHADOW).any():
            shadow = np.zeros((frame.height, frame.width, 4), dtype=np.uint8)
            shadow[shaded, 3] = SHADOW_ALPHA
        return DecodedFrame(
            frame.width, frame.height, frame.hotspot_x, frame.hotspot_y, main=main, shadow=shadow, playercolor=playercolor
        )


def _decode_runs(data: bytes, frame: SLPFrame) -> tuple[np.ndarray, np.ndarray]:
    """(values, kind), both (height, width) uint8: each pixel's stored byte and
    which command drew it (0 none, colour, player colour, shadow). One Python
    step per command, not per pixel. IndexError when a row reads past `data`."""
    width, height = frame.width, frame.height
    values = np.zeros((height, width), dtype=np.uint8)
    kind = np.zeros((height, width), dtype=np.uint8)
    edges = struct.unpack_from(f"<{2 * height}H", data, frame.edge_table)
    starts = struct.unpack_from(f"<{height}I", data, frame.command_table)
    buffer = np.frombuffer(data, dtype=np.uint8)
    for y in range(height):
        left, right = edges[2 * y], edges[2 * y + 1]
        if left == EMPTY_ROW or right == EMPTY_ROW:
            continue
        x, pos = left, starts[y]
        while True:
            command = data[pos]
            pos += 1
            low = command & 0x0F
            if low == 0x0F:
                break
            pair = command & 0x03
            # The four-bit commands first: their low two bits read as a long run or skip.
            if low == 0x0E:
                extended = command >> 4
                if extended in (0x4, 0x6):  # one outline pixel
                    count = 1
                elif extended in (0x5, 0x7):  # an outline run
                    count = data[pos]
                    pos += 1
                else:  # 0x0E..0x3E: draw hints and transform tables, no pixels
                    count = 0
                drawn, payload = 0, 0
            elif low in (0x06, 0x07, 0x0A, 0x0B):
                count = command >> 4
                if count == 0:
                    count = data[pos]
                    pos += 1
                if low == 0x06:  # player-colour run
                    drawn, payload = _KIND_PLAYER, count
                elif low == 0x07:  # colour fill
                    drawn, payload = _KIND_COLOUR, -1
                elif low == 0x0A:  # player-colour fill
                    drawn, payload = _KIND_PLAYER, -1
                else:  # a shadow run
                    drawn, payload = _KIND_SHADOW, 0
            elif pair == 0x00:  # colour run
                count = command >> 2
                drawn, payload = _KIND_COLOUR, count
            elif pair == 0x01:  # skip
                count = command >> 2
                if count == 0:
                    count = data[pos]
                    pos += 1
                drawn, payload = 0, 0
            else:  # a long colour run (0x02) or a long skip (0x03)
                count = ((command & 0xF0) << 4) + data[pos]
                pos += 1
                drawn, payload = (_KIND_COLOUR, count) if pair == 0x02 else (0, 0)
            end = x + count
            if end > width:
                raise SLPError(f"row {y} commands overrun the frame's {width} px")
            if drawn:
                kind[y, x:end] = drawn
                if payload > 0:
                    if pos + payload > len(data):
                        raise IndexError
                    values[y, x:end] = buffer[pos : pos + payload]
                    pos += payload
                elif payload < 0:
                    values[y, x:end] = data[pos]
                    pos += 1
            x = end
    return values, kind


def load_slp(path: str | Path, *, keep_data: bool = True) -> SLPArt | None:
    """Walks a .slp file, or None if it can't be read. Never raises, like
    sld_decoder.load_sld()."""
    try:
        return SLPArt.from_file(path, keep_data=keep_data)
    except (SLDError, OSError) as exc:
        debug_log.log(f"slp: {Path(path).name} not readable ({exc})", level=debug_log.WARNING)
        return None
