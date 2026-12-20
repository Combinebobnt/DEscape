"""tools/_aoede_art.py: AoE:DE's named x1 art lookup and the generators' packed-header probe.

The default tier packs tiny inner files with literal `struct.pack` calls and
checks the lookup's case folding, collisions and stem validation, the header
rows and every refusal a hostile file should meet before any large allocation.
The corpus tier (`--aoede-dir`, the install root) reads every x1 file's header
here and through descape/slp_de.py, which must agree, and checks that the
install has no casefold collision.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import lz4.block
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import _aoede_art
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return _aoede_art


art = _load()


def row(width: int, height: int, hx: int, hy: int, properties: int = 0) -> bytes:
    return struct.pack("<IIIIiiii", 0, 0, 0, properties, width, height, hx, hy)


def packed(inner: bytes, *, declared: int | None = None) -> bytes:
    block = lz4.block.compress(inner, store_size=False)
    return b"4.2P" + struct.pack("<I", len(inner) if declared is None else declared) + block


def v4(rows: list[bytes], *, secondary: bool, tag: bytes = b"4.0X") -> bytes:
    main_at = 32
    secondary_at = main_at + 32 * len(rows) if secondary else 0
    head = tag + struct.pack("<H", len(rows)) + b"\0" * 10 + struct.pack("<II", main_at, secondary_at) + b"\0" * 8
    return head + b"".join(rows) + (b"".join(rows) if secondary else b"")


def v3(rows: list[bytes]) -> bytes:
    return b"3.0\0" + struct.pack("<I", len(rows)) + b"\0" * 24 + b"".join(rows)


def test_x1_stem_folds_case_and_rejects_legacy_or_unsafe_names():
    assert art.x1_stem("a_all_crocodile_idleA_<x#>") == "a_all_crocodile_idlea_x1"
    assert art.x1_stem("n_all_shrubJungle_01_<x#>") == "n_all_shrubjungle_01_x1"
    for name in (None, "", "None", "cact_1", "n_all_grassDry_01", "../x_<x#>", "a b_<x#>"):
        assert art.x1_stem(name) is None, name


def test_the_folder_keys_files_by_casefolded_stem_and_refuses_a_collision(tmp_path):
    (tmp_path / "n_all_shrubJungle_01_x1.SLP").write_bytes(b"a")
    (tmp_path / "b_all_house_x1.slp").write_bytes(b"b")
    (tmp_path / "Twin_x1.slp").write_bytes(b"c")
    (tmp_path / "twin_x1.SLP").write_bytes(b"d")
    (tmp_path / "notes.txt").write_bytes(b"e")
    folder = art.NamedSlpFolder(tmp_path)
    assert folder.stems() == ["b_all_house_x1", "n_all_shrubjungle_01_x1"]
    assert folder.read("n_all_shrubjungle_01_x1") == b"a"
    assert not folder.has("notes") and folder.path("../b_all_house_x1") is None
    with pytest.raises(art.AmbiguousStem):
        folder.path("twin_x1")
    with pytest.raises(KeyError):
        folder.read("absent_x1")
    with pytest.raises(FileNotFoundError):
        art.art_folder(tmp_path / "no_install")


def test_the_header_reads_both_layouts():
    header = art.slp_header(packed(v4([row(10, 5, 4, 3, 7), row(2, 2, -1, -2)], secondary=True)))
    assert header.tag == "4.0X" and header.secondary_count == 2
    assert [(f.width, f.height, f.hotspot_x, f.hotspot_y, f.properties) for f in header.frames] == [
        (10, 5, 4, 3, 7), (2, 2, -1, -2, 0),
    ]
    assert art.slp_header(packed(v4([row(1, 1, 0, 0)], secondary=False, tag=b"4.1X"))).secondary_count == 0
    terrain = art.slp_header(packed(v3([row(81, 41, 40, 20)] * 3)))
    assert terrain.tag == "3.0\0" and len(terrain.frames) == 3 and terrain.frames[2].width == 81


@pytest.mark.parametrize(
    "data, message",
    [
        (b"4.2X" + b"\0" * 12, "not a packed"),
        (packed(v3([row(1, 1, 0, 0)]), declared=(32 << 20) + 1), "declares"),
        (b"4.2P" + struct.pack("<I", 64 * 8 + 1) + b"\0" * 8, "declares"),  # past MAX_RATIO of an 8-byte block
        (packed(v3([row(1, 1, 0, 0)]), declared=100), "inflate"),
        (packed(b"2.0N" + b"\0" * 28), "version tag"),
        (packed(b"4.0X" + b"\0" * 10), "too short"),
        (packed(v3([row(1, 1, 0, 0)])[:40]), "runs past"),  # a table cut short
        (packed(v4([row(1, 1, 0, 0)], secondary=True)[:-16]), "runs past"),  # the secondary table cut short
    ],
)
def test_the_header_refuses_a_damaged_or_hostile_file(data, message):
    with pytest.raises(ValueError, match=message):
        art.slp_header(data)


def test_the_player_palettes_are_the_walkers():
    from descape import slp_de

    assert art.PLAYER_PALETTES == slp_de.PLAYER_PALETTES
    assert art.PALETTES_CONF == slp_de.PALETTES_CONF


def _fake_install(tmp_path: Path, files: dict[str, bytes], conf: str) -> Path:
    (tmp_path / "Data").mkdir()
    (tmp_path / "Data" / "empires.dat").write_bytes(b"dat bytes")
    (tmp_path / "Assets" / "SLP").mkdir(parents=True)
    for name, data in files.items():
        (tmp_path / "Assets" / "SLP" / name).write_bytes(data)
    palettes = tmp_path / "Assets" / "Palettes"
    palettes.mkdir()
    (palettes / "palettes.conf").write_text(conf, encoding="utf-8")
    for name in (*art.PLAYER_PALETTES, "02_nature.pal", "03_unused.pal"):
        (palettes / name).write_bytes(name.encode())
    return tmp_path


def test_the_install_record_lists_digests_and_only_the_palettes_the_body_frames_need(tmp_path):
    import hashlib

    body8 = row(2, 2, 0, 0, 2 << 16)  # an 8-bit body frame on palettes.conf's 2
    true_colour = row(2, 2, 0, 0, (9 << 16) | 7)  # 32-bit: its palette id is not read
    shadow = row(2, 2, 0, 0, (1 << 25) | (3 << 16))
    effect = row(2, 2, 0, 0, (1 << 27) | (3 << 16))
    empty = row(0, 0, 0, 0, 3 << 16)
    a, b = packed(v4([body8, shadow], secondary=False)), packed(v3([true_colour, effect, empty]))
    conf = "// comment\n2,02_nature.pal\n3,03_unused.pal\n55,playercolor_blue.pal\nbad line\n"
    install = _fake_install(tmp_path, {"b_a_x1.SLP": a, "t_b_x1.slp": b}, conf)
    record = art.install_record(install, Path("Data") / "empires.dat", ["t_b_x1", "b_a_x1", "b_a_x1"])
    assert record["dat"] == {"file": "Data/empires.dat", "size": 9, "sha256": hashlib.sha256(b"dat bytes").hexdigest()}
    assert record["slp"] == {
        "b_a_x1": {"size": len(a), "sha256": hashlib.sha256(a).hexdigest()},
        "t_b_x1": {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()},
    }
    assert set(record["palettes"]) == {"palettes.conf", "02_nature.pal", *art.PLAYER_PALETTES}
    assert record["palettes"]["02_nature.pal"]["sha256"] == hashlib.sha256(b"02_nature.pal").hexdigest()


def test_the_install_record_refuses_a_missing_file_or_an_unlisted_palette(tmp_path):
    a = packed(v4([row(2, 2, 0, 0, 4 << 16)], secondary=False))
    install = _fake_install(tmp_path, {"b_a_x1.slp": a}, "2,02_nature.pal\n")
    with pytest.raises(KeyError, match="b_missing_x1"):
        art.install_record(install, Path("Data") / "empires.dat", ["b_missing_x1"])
    with pytest.raises(ValueError, match=r"no palette \[4\]"):
        art.install_record(install, Path("Data") / "empires.dat", ["b_a_x1"])


def _install(request) -> Path:
    root = request.config.getoption("--aoede-dir")
    if not root:
        pytest.skip("no Age of Empires: Definitive Edition install: pass --aoede-dir")
    return Path(root)


@pytest.mark.corpus
@pytest.mark.slow
def test_every_installed_x1_header_matches_the_descape_walker(request):
    from descape import slp_de

    folder = art.art_folder(_install(request))
    assert not folder.collisions
    x1 = [stem for stem in folder.stems() if stem.endswith("_x1")]
    assert len(x1) == 607, len(x1)  # B's count on build 12673858
    for stem in x1:
        data = folder.read(stem)
        header = art.slp_header(data)
        walked = slp_de.SLPDEArt(data, keep_data=False)
        assert header.tag.encode("latin-1") == walked.tag, stem
        assert [(f.width, f.height, f.hotspot_x, f.hotspot_y, f.properties) for f in header.frames] == [
            (f.width, f.height, f.hotspot_x, f.hotspot_y, f.properties) for f in walked.frames
        ], stem
        assert header.secondary_count == len(walked.secondary), stem
