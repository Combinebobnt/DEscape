"""slp_decoder.SLPArt, the unit-art walker for a game whose art is SLP, on hand-packed files."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from descape import slp_decoder
from descape.sld_decoder import LayerKind, SLDError
from descape.slp_decoder import SLPArt, SLPError

WIDTH = 8
PALETTE = np.array([(i * 10, i, 255 - i, 255) for i in range(16)], dtype=np.uint8)
SHADES = np.arange(256, dtype=np.uint8)
EMPTY = (slp_decoder.EMPTY_ROW, slp_decoder.EMPTY_ROW)

# (left edge, right edge, commands) per row; each non-empty row's edges and runs sum to WIDTH.
ROWS = [
    # a colour run of 2 (5, 6), a skip of 1, a fill of 3 in colour 7
    (1, 1, bytes([2 << 2, 5, 6, (1 << 2) | 1, 0x37, 7, 0x0F])),
    (*EMPTY, b""),
    # a player run of 2 (1, 3), a player fill of 2 (4), a shadow run of 2, one outline pixel, an outline run of 1
    (0, 0, bytes([0x26, 1, 3, 0x2A, 4, 0x2B, 0x4E, 0x5E, 1, 0x0F])),
    # a long colour run of 8, then a draw hint that moves nothing
    (0, 0, bytes([0x02, 8, 1, 2, 3, 4, 5, 6, 7, 8, 0x0E, 0x0F])),
]


def pack_slp(frames, tag: bytes = b"2.0N") -> bytes:
    """An SLP file from [(rows, hotspot)] with rows as ROWS; every frame is WIDTH wide."""
    header = tag + struct.pack("<i", len(frames)) + bytes(24)
    table_at = len(header)
    body_at = table_at + slp_decoder.FRAME_ENTRY_SIZE * len(frames)
    table, body = b"", b""
    for rows, (hotspot_x, hotspot_y) in frames:
        height = len(rows)
        edges_at = body_at + len(body)
        commands_at = edges_at + 4 * height
        stream_at = commands_at + 4 * height
        edges = b"".join(struct.pack("<HH", left, right) for left, right, _ in rows)
        starts, stream = b"", b""
        for _left, _right, commands in rows:
            starts += struct.pack("<I", stream_at + len(stream))
            stream += commands
        table += struct.pack("<IIIIiiii", commands_at, edges_at, 0, 0, WIDTH, height, hotspot_x, hotspot_y)
        body += edges + starts + stream
    return header + table + body


def test_a_packed_frame_decodes_every_command_into_its_layer():
    art = SLPArt(pack_slp([(ROWS, (3, 2))]))
    assert art.frame_count == 1 and (art.frames[0].width, art.frames[0].height) == (WIDTH, 4)
    frame = art.decode_frame(0, palette=PALETTE, shades=SHADES, kinds=None)
    assert (frame.width, frame.height, frame.hotspot_x, frame.hotspot_y) == (WIDTH, 4, 3, 2)

    opaque = frame.main[..., 3] > 0
    assert opaque.tolist() == [
        [False, True, True, False, True, True, True, False],
        [False] * 8,
        [True, True, True, True, False, False, False, False],  # shadow and outline pixels are not MAIN's
        [True] * 8,
    ]
    assert frame.main[0, 1].tolist() == PALETTE[5].tolist() and frame.main[0, 2].tolist() == PALETTE[6].tolist()
    assert [frame.main[0, x].tolist() for x in (4, 5, 6)] == [PALETTE[7].tolist()] * 3
    assert [frame.main[3, x].tolist() for x in range(8)] == [PALETTE[i].tolist() for i in range(1, 9)]
    # A player pixel is the neutral shade at its stored index, under full PLAYERCOLOR coverage.
    assert [frame.main[2, x, :3].tolist() for x in range(4)] == [[1] * 3, [3] * 3, [4] * 3, [4] * 3]
    assert (frame.playercolor[2, :4] == (255, 0, 0, 255)).all()
    assert not frame.playercolor[[0, 1, 3]].any() and not frame.playercolor[2, 4:].any()
    assert frame.shadow[2, 4:6, 3].tolist() == [slp_decoder.SHADOW_ALPHA] * 2
    assert int((frame.shadow[..., 3] > 0).sum()) == 2


def test_kinds_limit_the_layers_and_a_frame_without_player_pixels_has_no_playercolor():
    plain = [ROWS[0], ROWS[3]]
    art = SLPArt(pack_slp([(ROWS, (0, 0)), (plain, (0, 0))]))
    only_main = art.decode_frame(0, palette=PALETTE, kinds=(LayerKind.MAIN,))
    assert only_main.main is not None and only_main.playercolor is None and only_main.shadow is None
    second = art.decode_frame(1, palette=PALETTE)
    assert second.playercolor is None and second.shadow is None
    assert int((second.main[..., 3] > 0).sum()) == 5 + 8
    # Without a neutral ramp a player pixel is one mid grey.
    grey = art.decode_frame(0, palette=PALETTE).main[2, 0, :3].tolist()
    assert grey == [int(slp_decoder.DEFAULT_PLAYER_SHADES[0])] * 3


def test_the_walker_agrees_with_the_icon_decoder_on_colour_pixels():
    data = pack_slp([(ROWS, (0, 0))])
    icon = np.asarray(slp_decoder.SLPFile(data).decode_frame(0, [tuple(row[:3]) for row in PALETTE.tolist()]))
    frame = SLPArt(data).decode_frame(0, palette=PALETTE)
    for y in (0, 3):  # the rows holding only colour commands
        assert (icon[y] == frame.main[y]).all()


def test_keep_data_and_release_data_behave_as_sld_files_do():
    data = pack_slp([(ROWS, (0, 0))])
    art = SLPArt(data, keep_data=False)
    assert art.data is None and art.byte_length == len(data)
    with pytest.raises(SLPError, match="keep_data=False"):
        art.decode_frame(0, palette=PALETTE)
    assert art.decode_frame(0, data, PALETTE).main is not None
    with pytest.raises(SLPError, match="changed on disk"):
        art.decode_frame(0, data + b"\0", PALETTE)
    kept = SLPArt(data)
    assert kept.release_data() == data and kept.data is None


def test_an_unreadable_file_or_frame_raises_an_sld_error():
    data = pack_slp([(ROWS, (0, 0))])
    assert issubclass(SLPError, SLDError)
    with pytest.raises(SLPError, match="version tag"):
        SLPArt(pack_slp([(ROWS, (0, 0))], tag=b"4.0X"))
    with pytest.raises(SLPError, match="too short"):
        SLPArt(data[:16])
    with pytest.raises(SLPError, match="frame table"):
        SLPArt(data[:40])
    with pytest.raises(SLPError, match="row tables"):
        SLPArt(data[: slp_decoder.HEADER_SIZE + slp_decoder.FRAME_ENTRY_SIZE + 4])
    with pytest.raises(SLPError, match="without a palette"):
        SLPArt(data).decode_frame(0)
    overrun = [(0, 0, bytes([0x97, 1, 0x0F]))]  # a fill of 9 in a row of 8
    with pytest.raises(SLPError, match="overrun"):
        SLPArt(pack_slp([(overrun, (0, 0))])).decode_frame(0, palette=PALETTE)
    unterminated = [(0, 0, bytes([0x87, 1]))]  # no end-of-row command before the file ends
    with pytest.raises(SLPError, match="past the end"):
        SLPArt(pack_slp([(unterminated, (0, 0))])).decode_frame(0, palette=PALETTE)
    with pytest.raises(SLPError, match="palette"):
        SLPArt(data).decode_frame(0, palette=PALETTE[:4])


def test_load_slp_never_raises(tmp_path):
    good = tmp_path / "slp_1.slp"
    good.write_bytes(pack_slp([(ROWS, (0, 0))]))
    assert slp_decoder.load_slp(good, keep_data=False).frame_count == 1
    bad = tmp_path / "slp_2.slp"
    bad.write_bytes(b"not an slp")
    assert slp_decoder.load_slp(bad) is None and slp_decoder.load_slp(tmp_path / "absent.slp") is None
