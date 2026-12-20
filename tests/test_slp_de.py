"""slp_de: Age of Empires: Definitive Edition's packed .slp art, walked and decoded.

The default tier builds tiny files by hand: each layout and pixel width, every
refusal, and a draw through unit_sprites with two owners. The corpus items walk
and decode every x1 file of a real install (`--aoede-dir`, the install root).
"""

from __future__ import annotations

import collections
import dataclasses
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import lz4.block
import numpy as np
import pytest

from descape import asset_source, game_dataset, games, legacy_content, slp_de, sprite_art, unit_sprites
from descape.slp_de import SLPDEArt
from descape.slp_decoder import SLPError

UNITS = 1
UNITS_PROPS = UNITS << slp_de.PALETTE_SHIFT
COLOURS = [(i, 255 - i, (3 * i) % 256) for i in range(256)]
# Slot s's player palette holds (s * 20, i, 255 - i) at index i, so each owner's ink differs.
PLAYER_COLOURS = [[(s * 20, i, 255 - i) for i in range(256)] for s in range(9)]


@dataclass
class Frame:
    """One frame to build: a row is (left, right, commands)."""

    width: int
    rows: list[tuple[int, int, bytes]]
    props: int = UNITS_PROPS
    hotspot: tuple[int, int] = (0, 0)


def build(frames: list[Frame], *, tag: bytes = b"4.0X", secondary: list[Frame] | None = None) -> bytes:
    """The inner file holding `frames` (and a secondary table) with every table where the walker reads it."""
    tables = [frames] + ([secondary] if secondary else [])
    body_at = slp_de.HEADER_SIZE + slp_de.ENTRY_SIZE * len(frames) * len(tables)
    blob = bytearray()
    entries = []
    for table in tables:
        for frame in table:
            height = len(frame.rows)
            edge_at = body_at + len(blob)
            blob += b"".join(struct.pack("<HH", left, right) for left, right, _ in frame.rows)
            command_at = body_at + len(blob)
            blob += bytes(4 * height)
            starts = []
            for _left, _right, commands in frame.rows:
                starts.append(body_at + len(blob))
                blob += commands
            blob[command_at - body_at : command_at - body_at + 4 * height] = struct.pack(f"<{height}I", *starts)
            entries.append(struct.pack("<IIIIiiii", command_at, edge_at, 0, frame.props, frame.width, height, *frame.hotspot))
    count = len(frames)
    if tag == slp_de.TAG_V3:
        header = tag + struct.pack("<I", count) + bytes(24)
    else:
        second = slp_de.HEADER_SIZE + slp_de.ENTRY_SIZE * count if secondary else 0
        header = tag + struct.pack("<HHHHIII", count, 0, 1, count, 0, slp_de.HEADER_SIZE, second) + bytes(8)
    return header + b"".join(entries) + bytes(blob)


def pack(inner: bytes) -> bytes:
    return slp_de.PACKED_TAG + struct.pack("<I", len(inner)) + lz4.block.compress(inner, store_size=False)


# A 4-px row: two units-palette colours, a skip, a player pixel; the row end.
ROW = bytes([2 << 2, 10, 20, 1 << 2 | 1, 0x16, 7, 0x0F])
BODY = Frame(4, [(0, 0, ROW), (1, 0, bytes([3 << 2, 30, 31, 32, 0x0F]))], hotspot=(2, 1))


def palettes():
    return {UNITS: np.asarray([(*c, 255) for c in COLOURS], dtype=np.uint8)}


def player_rows():
    return np.asarray(PLAYER_COLOURS, dtype=np.uint8)


def test_an_8_bit_frame_draws_its_palette_and_marks_player_pixels():
    art = SLPDEArt(pack(build([BODY])))
    assert art.tag == b"4.0X" and art.frame_count == 1 and art.secondary == ()
    frame = art.decode_frame(0, None, palettes(), rows=player_rows())
    assert (frame.width, frame.height, frame.hotspot_x, frame.hotspot_y) == (4, 2, 2, 1)
    assert frame.main[0, 0].tolist() == [*COLOURS[10], 255] and frame.main[0, 1].tolist() == [*COLOURS[20], 255]
    assert frame.main[0, 2, 3] == 0, "a skip draws nothing"
    # The player pixel holds GAIA's colour untinted and the palette mark with its index.
    assert frame.main[0, 3].tolist() == [*PLAYER_COLOURS[0][7], 255]
    assert frame.playercolor[0, 3].tolist() == [0, 7, 255, 255] and frame.playercolor[0, :3, 3].tolist() == [0, 0, 0]
    assert frame.main[1, 0, 3] == 0 and [frame.main[1, x, 0] for x in (1, 2, 3)] == [30, 31, 32]


def test_a_32_bit_frame_is_bgra_with_straight_alpha_and_runs_0x9e():
    # A colour run of one opaque pixel, then 0x9E with two translucent ones.
    row = bytes([1 << 2, 1, 2, 3, 255, slp_de.ALPHA_RUN, 2, 10, 20, 30, 40, 50, 60, 70, 80, 0x0F])
    art = SLPDEArt(build([Frame(3, [(0, 0, row)], props=0x07)]))
    main = art.decode_frame(0, None, {}).main
    assert main[0].tolist() == [[3, 2, 1, 255], [30, 20, 10, 40], [70, 60, 50, 80]]


def test_a_two_byte_frame_draws_its_first_byte():
    row = bytes([1 << 2, 10, 200, 0x16, 7, 99, 0x0F])
    art = SLPDEArt(build([Frame(2, [(0, 0, row)])], tag=b"4.1X"))
    frame = art.decode_frame(0, None, palettes(), rows=player_rows())
    assert frame.main[0, 0].tolist() == [*COLOURS[10], 255]
    assert frame.playercolor[0, 1, 1] == 7


def test_a_3_0_file_and_a_secondary_table_walk():
    art = SLPDEArt(build([BODY], tag=slp_de.TAG_V3))
    assert art.tag == slp_de.TAG_V3 and art.frame_count == 1
    shadow = Frame(2, [(0, 0, bytes([2 << 2, 5, 6, 0x0F]))], props=slp_de.SHADOW_FRAME)
    art = SLPDEArt(build([BODY], secondary=[shadow]))
    assert art.frame_count == 1 and len(art.secondary) == 1, "a secondary table is never more frames"
    values, kind = art.runs(0, secondary=True)
    assert values[0, :, 0].tolist() == [5, 6] and kind.tolist() == [[1, 1]]


def test_shadow_and_effect_frames_give_a_box_and_no_body():
    for props, role in ((slp_de.SHADOW_FRAME, "shadow"), (slp_de.EFFECT_FRAME, "effect")):
        art = SLPDEArt(build([dataclasses.replace(BODY, props=props)]))
        assert art.frames[0].role == role
        frame = art.decode_frame(0, None, {}, rows=player_rows())
        assert frame.main is None and frame.playercolor is None and (frame.width, frame.height) == (4, 2)
        # Its stream is still checked.
        bad = Frame(4, [(0, 0, bytes([2 << 2, 1, 2, 0x0F]))], props=props)
        with pytest.raises(SLPError, match="not its right edge"):
            SLPDEArt(build([bad])).decode_frame(0, None, {})
    assert SLPDEArt(build([BODY])).frames[0].role == "body"


def test_decode_takes_the_packed_bytes_and_refuses_changed_ones():
    inner = build([BODY])
    art = SLPDEArt(pack(inner), keep_data=False)
    assert art.data is None and art.byte_length == len(inner)
    with pytest.raises(SLPError, match="keep_data=False"):
        art.decode_frame(0, None, palettes())
    for data in (inner, pack(inner)):
        assert art.decode_frame(0, data, palettes()).main[0, 0, 0] == COLOURS[10][0]
    with pytest.raises(SLPError, match="changed on disk"):
        art.decode_frame(0, inner + b"\0", palettes())
    kept = SLPDEArt(inner)
    assert kept.release_data() == inner and kept.data is None


@pytest.mark.parametrize(
    "rows, match",
    [
        ([(0, 0, bytes([2 << 2, 1, 2, 0x0F]))], "not its right edge"),
        ([(0, 0, bytes([5 << 2, 1, 2, 3, 4, 5, 0x0F]))], "overrun"),
        ([(0, 0, bytes([0x4B, 0x0F]))], "command 0x4b"),
        ([(0, 0, bytes([0x3E, 0x0F]))], "extended command 0x3e"),
        ([(0, 0, bytes([slp_de.ALPHA_RUN, 1, 1, 0x0F]))], "extended command 0x9e"),
        ([(3, 3, bytes([0x0F]))], "overlap"),
        ([(0, 0, bytes([4 << 2, 1, 2]))], "past the end"),
        # Zero-count colour runs move nothing: past the budget they are refused, not walked for ever.
        ([(0, 0, bytes([0] * 9 + [4 << 2, 1, 2, 3, 4, 0x0F]))], "more commands"),
    ],
)
def test_a_bad_row_raises(rows, match):
    art = SLPDEArt(build([Frame(4, rows)]))
    with pytest.raises(SLPError, match=match):
        art.decode_frame(0, None, palettes())


def test_rows_sharing_one_long_stream_of_empty_commands_fail_fast():
    stream = bytes(60_000) + b"\x0f"
    art = SLPDEArt(build([Frame(1, [(1, 0, stream)] * 200)]))
    with pytest.raises(SLPError, match="more commands"):
        art.decode_frame(0, None, palettes())
    empty = SLPDEArt(build([Frame(0, [])]))
    values, kind = empty.runs(0)
    assert values.size == 0 and kind.size == 0


def test_a_32_bit_frame_refuses_player_commands_and_palette_errors_name_the_palette():
    with pytest.raises(SLPError, match="command 0x16"):
        SLPDEArt(build([Frame(1, [(0, 0, bytes([0x16, 1, 0x0F]))], props=0x07)])).decode_frame(0, None, {})
    art = SLPDEArt(build([BODY]))
    with pytest.raises(SLPError, match="palette 1, which is not loaded"):
        art.decode_frame(0, None, {})
    with pytest.raises(SLPError, match="past palette 1"):
        art.decode_frame(0, None, {UNITS: palettes()[UNITS][:16]})


def test_the_walk_refuses_a_damaged_file():
    good = build([BODY])
    cases = {
        b"2.0N" + good[4:]: "version tag",
        good[:20]: "too short",
        good[:4] + struct.pack("<H", 9) + good[6:]: "runs past",
        good[:16] + struct.pack("<I", 4) + good[20:]: "runs past",
    }
    for data, match in cases.items():
        with pytest.raises(SLPError, match=match):
            SLPDEArt(data)
    for frame, match in (
        (Frame(slp_de.MAX_FRAME_SIDE + 1, [(0, 0, b"\x0f")]), "is 2049x1"),
        (Frame(4, [(0, 0, b"\x0f")], props=0x03), "neither 8- nor 32-bit"),
    ):
        with pytest.raises(SLPError, match=match):
            SLPDEArt(build([frame]))
    with pytest.raises(SLPError, match="32-bit frame in a two-byte file"):
        SLPDEArt(build([Frame(1, [(0, 0, b"\x0f")], props=0x07)], tag=b"4.1X"))
    # A height whose row tables would run past the file is refused by the walk, before any decode allocates.
    entry = slp_de.HEADER_SIZE
    tall = bytearray(good)
    tall[entry + 20 : entry + 24] = struct.pack("<i", slp_de.MAX_FRAME_SIDE)
    with pytest.raises(SLPError, match="row tables"):
        SLPDEArt(bytes(tall))


def test_unpack_checks_sizes_before_inflating():
    inner = build([BODY])
    assert slp_de.unpack(pack(inner)) == inner
    with pytest.raises(SLPError, match="not a packed"):
        slp_de.unpack(inner)
    # A tiny file claiming a huge or implausible size is refused before any allocation.
    for size in (0xFFFFFFFF, slp_de.MAX_INFLATED + 1, 64 * slp_de.MAX_RATIO):
        with pytest.raises(SLPError, match="declares"):
            slp_de.unpack(slp_de.PACKED_TAG + struct.pack("<I", size) + bytes(63))
    packed = pack(inner)
    with pytest.raises(SLPError, match=r"does not inflate|not the declared"):
        slp_de.unpack(packed[:-5])
    with pytest.raises(SLPError, match=r"does not inflate|not the declared"):
        slp_de.unpack(packed[:4] + struct.pack("<I", len(inner) + 7) + packed[8:])


def test_without_lz4_only_packed_files_fail(monkeypatch):
    inner = build([BODY])
    monkeypatch.setitem(sys.modules, "lz4", None)
    monkeypatch.setitem(sys.modules, "lz4.block", None)
    with pytest.raises(SLPError, match="lz4 module is not installed"):
        slp_de.unpack(pack(inner))
    assert SLPDEArt(inner).frame_count == 1


def write_palettes(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "units.pal").write_text(legacy_content.jasc_palette(COLOURS), encoding="latin-1")
    for name, colours in zip(slp_de.PLAYER_PALETTES, PLAYER_COLOURS, strict=True):
        (folder / name).write_text(legacy_content.jasc_palette(colours), encoding="latin-1")
    (folder / "mod.palx").write_text("JASC-PALX\n0100\n1\n0 0 0 0\n", encoding="latin-1")
    conf = "// comment\n1,units.pal\n\n63,mod.palx\n7,../units.pal\n55,playercolor_blue.pal\n"
    (folder / slp_de.PALETTES_CONF).write_text(conf, encoding="utf-8")


def test_palettes_conf_reads_plain_names_and_skips_the_rest(tmp_path):
    write_palettes(tmp_path)
    found = slp_de.read_palettes(tmp_path)
    assert sorted(found) == [1, 55], "the .palx and a path outside the folder are skipped"
    assert found[1][5].tolist() == [*COLOURS[5], 255]
    rows = slp_de.read_player_rows(tmp_path)
    assert rows.shape == (9, 256, 3) and rows[2, 9].tolist() == list(PLAYER_COLOURS[2][9])
    (tmp_path / slp_de.PLAYER_PALETTES[4]).write_text(legacy_content.jasc_palette(COLOURS[:16]), encoding="latin-1")
    with pytest.raises(ValueError, match="not 256"):
        slp_de.read_player_rows(tmp_path)


STEM = "u_all_test_idleA_x1"


@pytest.fixture
def de_game(tmp_path, monkeypatch):
    """A game drawing "slp-de" art over a content root holding the palettes and one packed file."""
    root = tmp_path / "root"
    write_palettes(root / legacy_content.PALETTE_SUBPATH)
    graphics = root / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{STEM}.slp").write_bytes(pack(build([BODY])))
    (graphics / f"{STEM[:-3]}_x2.slp").write_bytes(b"never read")

    def content_root():
        return root

    content_root.cache_clear = lambda: None
    monkeypatch.setattr(asset_source, "get_install_path", content_root)
    with game_dataset.activated("aoc"):
        monkeypatch.setattr(game_dataset, "game", lambda: dataclasses.replace(games.AOC, art="slp-de"))
        unit_sprites.clear_caches()
        yield root
    unit_sprites.clear_caches()


def test_unit_sprites_draws_it_with_each_owners_player_palette(de_game):
    assert sprite_art.fmt() is sprite_art.FORMATS["slp-de"] and not sprite_art.fmt().mirrored
    assert unit_sprites.sld_frame_count(STEM) == 1
    main, playercolor, _hotspot_x, _hotspot_y = unit_sprites._native_frame(STEM, 0)
    drawn = [unit_sprites._tinted(main, playercolor, *unit_sprites._team_tint(slot)) for slot in (1, 2)]
    marked = playercolor[..., 3] > 0
    assert marked.sum() == 1
    assert not np.array_equal(drawn[0][marked], drawn[1][marked]), "two owners' player ink differs"
    assert np.array_equal(drawn[0][~marked], drawn[1][~marked]), "every other pixel is the same"
    assert drawn[1][marked][0, :3].tolist() == list(PLAYER_COLOURS[2][7])


def test_its_x1_stems_never_look_for_x2_copies(de_game):
    assert unit_sprites._x2_stem(STEM) is None
    assert unit_sprites._x2_native_frame(STEM, 0) is None
    assert sprite_art.FORMATS["sld"].hi_res and not sprite_art.FORMATS["slp"].hi_res


def test_a_root_whose_palettes_will_not_read_draws_marks(de_game):
    assert sprite_art.player_rows() is not None, "read once, so only clear_caches() can drop them"
    (de_game / legacy_content.PALETTE_SUBPATH / slp_de.PLAYER_PALETTES[0]).write_text("not a palette", encoding="utf-8")
    unit_sprites.clear_caches()
    assert unit_sprites._native_frame(STEM, 0) is None
    assert sprite_art.player_rows() is None


# Measured on build 12673858's x1 set (2026-12-18).
X1_TAGS = {b"4.0X": 526, b"4.1X": 42, slp_de.TAG_V3: 39}


def _install(request) -> Path:
    root = request.config.getoption("--aoede-dir")
    if not root:
        pytest.skip("no Age of Empires: Definitive Edition install: pass --aoede-dir")
    return Path(root)


def _x1_files(root: Path) -> list[Path]:
    return sorted(p for p in (root / "Assets" / "SLP").iterdir() if p.name.casefold().endswith("_x1.slp"))


def _assets(root: Path):
    folder = root / "Assets" / "Palettes"
    return slp_de.read_palettes(folder), slp_de.read_player_rows(folder)


@pytest.mark.corpus
@pytest.mark.slow
def test_every_installed_x1_frame_decodes(request):
    root = _install(request)
    pals, rows = _assets(root)
    tags, roles, used = collections.Counter(), collections.Counter(), set()
    inked = 0
    for path in _x1_files(root):
        art = SLPDEArt.from_file(path)
        tags[art.tag] += 1
        for index, frame in enumerate(art.frames):
            decoded = art.decode_frame(index, None, pals, rows=rows)
            roles[frame.role] += 1
            if decoded.main is not None and decoded.main[..., 3].any():
                inked += 1
                if not frame.true_colour:
                    used.add(frame.palette_id)
        for index in range(len(art.secondary)):
            art.runs(index, secondary=True)
    assert dict(tags) == X1_TAGS
    assert roles["shadow"] == 6 and roles["effect"] > 0 and inked > 200_000
    assert used <= set(pals) and used >= {1, 2, 3, 4, 5, 6, 9, 10}


@pytest.mark.corpus
def test_two_owners_of_a_real_frame_differ_only_in_player_ink(request):
    root = _install(request)
    pals, rows = _assets(root)
    frame = SLPDEArt.from_file(root / "Assets" / "SLP" / "b_gre_temple_x1.slp").decode_frame(0, None, pals, rows=rows)
    marked = frame.playercolor[..., 3] > 0
    assert marked.sum() > 100
    ink = [rows[slot][frame.playercolor[..., 1][marked]] for slot in (1, 2)]
    assert (ink[0] != ink[1]).any(axis=1).mean() > 0.9


def _axis_degrees(alpha: np.ndarray) -> float:
    """The principal axis of a mask's ink, degrees clockwise from screen-right, y down, mod 180."""
    ys, xs = np.nonzero(alpha)
    cov = np.cov(np.stack([xs - xs.mean(), ys - ys.mean()]))
    vx, vy = np.linalg.eigh(cov)[1][:, -1]
    return float(np.degrees(np.arctan2(vy, vx)) % 180)


@pytest.mark.corpus
def test_the_stored_index_walks_clockwise_from_horizontal(request):
    root = _install(request)
    pals, rows = _assets(root)
    art = SLPDEArt.from_file(root / "Assets" / "SLP" / "p_all_ballista_x1.slp")
    assert art.frame_count == 32
    axes = {k: _axis_degrees(art.decode_frame(k, None, pals, rows=rows).main[..., 3]) for k in (0, 4, 8, 12)}
    # A bolt's axis: horizontal at 0, down-right at 4 (screen SE), vertical at 8, down-left at 12. Walking
    # counter-clockwise would put 4 up-right instead.
    assert min(axes[0], 180 - axes[0]) < 10 and abs(axes[8] - 90) < 10
    assert 10 < axes[4] < 80 and 100 < axes[12] < 170
