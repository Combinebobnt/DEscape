"""TASK-688 D: Age of Empires: Definitive Edition's install check and derived root (descape/aoede_content.py).

The default tier builds a synthetic install (a .dat, one unit and one terrain
file, palettes, two languages) and a tables folder whose compatibility record
comes from tools/_aoede_art.install_record(), so the two halves agree by
construction. It checks the refusals before anything is saved, the root's
contents (unpacked art, a terrain texture whose water-like frames draw though
their alpha byte is 0, palettes, converted strings), the key and its
snapshot, warm reuse of verified bytes against an explicit Load's rehash,
failures, the space check, a racing winner and Steam library discovery. The
corpus tier (`--aoede-dir`) generates the real tables into a scratch folder
and builds the real root from them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_slp_de import PLAYER_COLOURS, Frame, build, pack

from descape import aoede_content, asset_source, dat_derive, games, legacy_content, slp_de
from descape.legacy_content import RootBuildError

ROOT = Path(__file__).resolve().parent.parent
UNIT_ROW = bytes([2 << 2, 10, 20, 0x0F])
UNIT = Frame(2, [(0, 0, UNIT_ROW)], props=2 << slp_de.PALETTE_SHIFT)


def _terrain_frame(alpha: int, shade: int) -> Frame:
    row = bytes([3 << 2, *(shade, shade + 1, shade + 2, alpha) * 3, 0x0F])
    return Frame(3, [(0, 0, row), (0, 0, row)], props=0x07)


TERRAIN = [_terrain_frame(alpha, shade) for alpha, shade in ((255, 40), (0, 80), (0, 120), (255, 160))]
STRINGS_EN = '﻿// header\r\n5372,\t"Grass Dry"\r\n1108,"Wait...\\nPlease \\"wait\\""\r\nbroken line\r\n'


def _tools():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import _aoede_art
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return _aoede_art


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def _set_aside(path: Path) -> None:
    """Moves a fixture file or folder out of the place the install is read from."""
    path.rename(path.with_name(path.name + ".aside"))


def make_install(root: Path) -> Path:
    _write(root / "Data" / "empires.dat", b"VER 4.5 stand-in")
    _write(root / "Assets" / "SLP" / "u_Unit_x1.SLP", pack(build([UNIT])))
    _write(root / "Assets" / "SLP" / "t_ground_x1.slp", pack(build(TERRAIN, tag=slp_de.TAG_V3)))
    _write(root / "Assets" / "SLP" / "u_unused_x1.slp", pack(build([UNIT])))
    palettes = root / "Assets" / "Palettes"
    _write(palettes / "02_nature.pal", legacy_content.jasc_palette([(i, i, i) for i in range(256)]))
    _write(palettes / "07_unused.pal", legacy_content.jasc_palette([(0, 0, 0)] * 256))
    for name, colours in zip(slp_de.PLAYER_PALETTES, PLAYER_COLOURS, strict=True):
        _write(palettes / name, legacy_content.jasc_palette(colours))
    conf = "2,02_nature.pal\n7,07_unused.pal\n" + "".join(f"{55 + i},{n}\n" for i, n in enumerate(slp_de.PLAYER_PALETTES[1:]))
    _write(palettes / "palettes.conf", conf)
    _write(root / "Data" / "Localization" / "en" / "strings.txt", STRINGS_EN)
    _write(root / "Data" / "Localization" / "zhs" / "strings.txt", '5372,"草"\n')
    return root


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """(install, tables dir): the record generated from the install as the generators do."""
    install = make_install(tmp_path / "AoEDE")
    tables = tmp_path / "tables"
    tables.mkdir()
    record = _tools().install_record(install, Path("Data") / "empires.dat", ["u_unit_x1", "t_ground_x1"])
    graphics = {"graphics": {"5": {"file_name": "u_unit_x1"}}, "install_record": record}
    (tables / "unit_graphic_map.json").write_text(json.dumps(graphics))
    (tables / "building_art_map.json").write_text(json.dumps({"entries": [{"file_name": "u_unit_x1"}]}))
    (tables / "terrain_texture_map.json").write_text(json.dumps({"mapping": {"0": "t_ground_x1.png"}}))
    with scratch_game(tables):
        yield install, tables


@contextlib.contextmanager
def scratch_game(tables: Path):
    """aoede registered (games.register(), the plan's rehearsal hook) with its tables in `tables`, claiming nothing."""
    game = dataclasses.replace(
        games.ROR, id=aoede_content.DATASET, tables_dir=tables, variants=frozenset(), formats=frozenset(), id_maps=(),
    )
    games.register(game)
    aoede_content._tables.cache_clear()
    try:
        yield game
    finally:
        games.unregister(game.id)
        aoede_content._tables.cache_clear()


def test_a_matching_install_validates_and_the_refusals_name_why(setup, tmp_path):
    install, _tables = setup
    assert aoede_content.validate_install(install) == (True, "Age of Empires: Definitive Edition install found.")
    assert aoede_content.verify_install(install)[0]
    assert "Not a folder" in aoede_content.validate_install(tmp_path / "nowhere")[1]

    def refused(change) -> str:
        copy = Path(shutil.copytree(install, tmp_path / f"copy{len(list(tmp_path.iterdir()))}"))
        change(copy)
        ok, message = aoede_content.validate_install(copy)
        assert not ok
        return message

    assert "Unrecognized Data/empires.dat" in refused(lambda p: (p / "Data/empires.dat").write_bytes(b"VER 4.5 other"))
    assert "missing Data/empires.dat" in refused(lambda p: _set_aside(p / "Data/empires.dat"))
    assert "t_ground_x1.slp" in refused(lambda p: _set_aside(p / "Assets/SLP/t_ground_x1.slp"))
    assert "02_nature.pal" in refused(lambda p: _set_aside(p / "Assets/Palettes/02_nature.pal"))
    assert "differ" in refused(lambda p: (p / "Assets/SLP/u_Unit_x1.SLP").write_bytes(b"4.2P" + bytes(30)))
    assert "strings.txt" in refused(lambda p: _set_aside(p / "Data/Localization"))


def test_the_root_holds_unpacked_art_a_terrain_texture_palettes_and_strings(setup):
    install, _tables = setup
    root = aoede_content.ensure_root(install)
    assert root is not None and root.parent == aoede_content.CACHE_ROOT
    meta = json.loads((root / legacy_content.META_NAME).read_text())
    assert (meta["graphics"], meta["terrains"], meta["languages"]) == (1, 1, 2)
    graphics = root / legacy_content.GRAPHICS_SUBPATH
    assert sorted(p.name for p in graphics.iterdir()) == ["u_unit_x1.slp"], "only what the tables draw, by canonical stem"
    assert (graphics / "u_unit_x1.slp").read_bytes() == build([UNIT]), "unpacked: no inflate after an eviction"
    texture = np.asarray(Image.open(root / asset_source.TERRAIN_TEXTURE_SUBPATH / "t_ground_x1.png"))
    assert texture.shape == (800, 800, 3)
    # Frames 1 and 2 store alpha 0 (like the water files): their colours still show, nowhere black.
    reds = set(np.unique(texture[..., 0]).tolist())
    assert {122, 82} <= reds and 0 not in reds
    palettes = root / legacy_content.PALETTE_SUBPATH
    assert sorted(p.name for p in palettes.iterdir()) == sorted(["02_nature.pal", "palettes.conf", *slp_de.PLAYER_PALETTES])
    assert "07_unused" not in (palettes / "palettes.conf").read_text(), "palettes.conf names only what was copied"
    loaded = slp_de.read_palettes(palettes)
    assert sorted(loaded) == [2, *range(55, 63)] and slp_de.read_player_rows(palettes).shape == (9, 256, 3)
    en = (root / legacy_content.STRINGS_SUBPATH.format(lang="en")).read_text(encoding="utf-8")
    assert en == '5372 "Grass Dry"\n1108 "Wait...\\nPlease \\"wait\\""\n'
    match = asset_source._STRING_LINE.match(en.splitlines()[1])
    assert asset_source._unescape_string_value(match.group(2)) == 'Wait...\\nPlease "wait"'
    assert (root / legacy_content.STRINGS_SUBPATH.format(lang="zh")).read_text(encoding="utf-8") == '5372 "草"\n'
    assert aoede_content.built_root(install) == root and aoede_content.ensure_root(install) == root


def test_draws_read_the_snapshot_and_the_boundary_refreshes_it(setup, monkeypatch):
    install, _tables = setup
    root = aoede_content.ensure_root(install)
    key = aoede_content.root_key(install)

    real, calls = aoede_content._inputs, []

    def counted(found):
        calls.append(found)
        return real(found)

    monkeypatch.setattr(aoede_content, "_inputs", counted)
    assert aoede_content.built_root(install) == root and aoede_content.build_failed(install) is None
    assert calls == [], "a draw stats nothing once the install is snapshot"
    aoede_content.refresh(install)
    assert aoede_content.root_key(install) == key, "unchanged inputs: the same key"
    assert len(calls) == 1, "the boundary looks again, once"


def test_a_warm_open_trusts_the_verified_root_and_an_explicit_load_rehashes(setup):
    install, _tables = setup
    root = aoede_content.ensure_root(install)
    unit = install / "Assets" / "SLP" / "u_Unit_x1.SLP"
    before = unit.stat()
    swapped = pack(build([Frame(2, [(0, 0, bytes([2 << 2, 11, 21, 0x0F]))], props=2 << slp_de.PALETTE_SHIFT)]))
    assert len(swapped) == before.st_size
    unit.write_bytes(swapped)
    os.utime(unit, ns=(before.st_atime_ns, before.st_mtime_ns))
    aoede_content.refresh()
    assert aoede_content.validate_install(install)[0], "size and mtime unchanged: the cheap check cannot see it"
    assert aoede_content.built_root(install) == root, "warm reuse shows the bytes verified at build"
    assert (root / legacy_content.GRAPHICS_SUBPATH / "u_unit_x1.slp").read_bytes() == build([UNIT])
    ok, message = aoede_content.verify_install(install)
    assert not ok and "u_Unit_x1.SLP differs" in message


def test_a_changed_file_keys_a_new_root_whose_build_fails_and_is_recorded(setup):
    install, _tables = setup
    first = aoede_content.ensure_root(install)
    unit = install / "Assets" / "SLP" / "u_Unit_x1.SLP"
    data = bytearray(unit.read_bytes())
    data[-1] ^= 0xFF
    unit.write_bytes(bytes(data))
    os.utime(unit, ns=(unit.stat().st_atime_ns, unit.stat().st_mtime_ns + 10**9))
    aoede_content.refresh()
    assert aoede_content.built_root(install) is None, "a new mtime: a new key"
    with pytest.raises(RootBuildError, match="differs"):
        aoede_content.ensure_root(install)
    assert "differs" in aoede_content.build_failed(install)
    assert first.is_dir(), "the old root stays: nothing here deletes"
    aoede_content.forget_failures()
    assert aoede_content.build_failed(install) is None


def test_an_input_changing_during_the_build_fails_it(setup, monkeypatch):
    install, _tables = setup
    real = aoede_content._write_strings

    def touch_then_write(strings, out):
        dat = install / "Data" / "empires.dat"
        os.utime(dat, ns=(dat.stat().st_atime_ns, dat.stat().st_mtime_ns + 10**9))
        return real(strings, out)

    monkeypatch.setattr(aoede_content, "_write_strings", touch_then_write)
    with pytest.raises(RootBuildError, match="changed during the build"):
        aoede_content.ensure_root(install)
    assert not [p for p in aoede_content.CACHE_ROOT.iterdir() if ".partial-" not in p.name], "nothing published"
    # The failure stays visible under the key a draw looks up, so Auto falls back as a whole until the boundary.
    assert "changed during the build" in aoede_content.build_failed(install)
    aoede_content.refresh()
    assert aoede_content.build_failed(install) is None, "the boundary looks again: a new key, no failure"


def test_a_stale_snapshot_fails_the_build_before_writing_and_stays_recorded(setup):
    install, _tables = setup
    aoede_content.snapshot(install)
    dat = install / "Data" / "empires.dat"
    os.utime(dat, ns=(dat.stat().st_atime_ns, dat.stat().st_mtime_ns + 10**9))
    with pytest.raises(RootBuildError, match="changed since it was opened"):
        aoede_content.ensure_root(install)
    assert "changed since it was opened" in aoede_content.build_failed(install)
    assert not aoede_content.CACHE_ROOT.exists() or list(aoede_content.CACHE_ROOT.iterdir()) == []


def test_a_bad_digest_fails_before_anything_is_unpacked(setup):
    install, _tables = setup
    unit = install / "Assets" / "SLP" / "u_Unit_x1.SLP"
    data = bytearray(unit.read_bytes())
    data[-1] ^= 0xFF
    unit.write_bytes(bytes(data))
    with pytest.raises(RootBuildError, match="differs"):
        aoede_content.ensure_root(install)
    staged = list(aoede_content.CACHE_ROOT.iterdir()) if aoede_content.CACHE_ROOT.exists() else []
    assert staged == [], "no partial folder: every digest is checked first"


def test_too_little_space_refuses_before_writing(setup, monkeypatch):
    install, _tables = setup
    monkeypatch.setattr(aoede_content.shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(1, 1, 1))
    with pytest.raises(RootBuildError, match="MB free"):
        aoede_content.build_root(install)
    assert list(aoede_content.CACHE_ROOT.iterdir()) == []


def test_a_complete_root_another_build_placed_first_is_used(setup):
    install, _tables = setup
    first = aoede_content.build_root(install)
    assert aoede_content.build_root(install) == first
    assert any(".partial-" in p.name for p in aoede_content.CACHE_ROOT.iterdir()), "the loser's staging stays"


def test_a_bad_terrain_file_draws_flat_not_a_failed_root(setup, monkeypatch):
    install, _tables = setup
    from descape import terrain_mosaic

    def broken(_frames, _tile_px):
        raise ValueError("a texture pixel fell outside every diamond")

    monkeypatch.setattr(terrain_mosaic, "square_texture", broken)
    root = aoede_content.build_root(install)
    assert json.loads((root / legacy_content.META_NAME).read_text())["terrains"] == 0
    assert not (root / asset_source.TERRAIN_TEXTURE_SUBPATH / "t_ground_x1.png").exists()


def test_no_tables_record_means_no_install_validates(tmp_path):
    install = make_install(tmp_path / "AoEDE")
    aoede_content._tables.cache_clear()
    ok, message = aoede_content.validate_install(install)  # aoede is not registered: no tables at all
    assert not ok and "has no Age of Empires: Definitive Edition data" in message
    with scratch_game(tmp_path / "absent"):
        ok, message = aoede_content.validate_install(install)
    assert not ok and "has no Age of Empires: Definitive Edition data" in message


def test_strings_convert_verbatim_and_count_what_they_skip():
    source = '// c\n\n7,"a \\"b\\" \\n c"\n8,  "x"  \n9,"unterminated\nx,"y"\n10,"two" 11,"entries"\n12,"bad "quote"\n'
    text, skipped = aoede_content.convert_strings(source)
    assert text == '7 "a \\"b\\" \\n c"\n8 "x"\n10 "two"\n11 "entries"\n' and skipped == 3


def test_browse_finds_the_folder_in_another_steam_library(tmp_path, monkeypatch):
    home = tmp_path / "home"
    steamapps = home / ".steam" / "steam" / "steamapps"
    other = tmp_path / "Games Library"
    (other / "steamapps" / "common" / "AoEDE").mkdir(parents=True)
    _write(steamapps / "libraryfolders.vdf", f'"libraryfolders"\n{{\n "1"\n {{\n  "path"  "{other}"\n }}\n}}\n')
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(asset_source, "get_de_install_path", lambda: None)
    assert aoede_content.browse_start() == other / "steamapps" / "common" / "AoEDE"
    assert aoede_content.install_path() is None, "browsing saves nothing"
    _set_aside(other / "steamapps" / "common" / "AoEDE")
    assert aoede_content.browse_start() is None


def test_the_install_comes_from_the_env_else_the_config(setup, monkeypatch):
    install, _tables = setup
    assert aoede_content.install_path() is None
    aoede_content.save_install_path(install)
    assert aoede_content.install_path() == install
    monkeypatch.setenv(aoede_content.INSTALL_ENV, str(install.parent))
    assert aoede_content.install_path() == install.parent
    monkeypatch.delenv(aoede_content.INSTALL_ENV)
    aoede_content.save_install_path(None)
    assert aoede_content.install_path() is None


@pytest.mark.corpus
@pytest.mark.slow
def test_the_real_install_builds_a_root_the_tables_draw_from(request, tmp_path, monkeypatch):
    root_dir = request.config.getoption("--aoede-dir")
    if not root_dir:
        pytest.skip("no Age of Empires: Definitive Edition install: pass --aoede-dir")
    install = Path(root_dir)
    tables = tmp_path / "tables"
    for script, _names in dat_derive.GENERATORS:
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / script), str(install), "--dataset", "aoede", "--out-dir", str(tables)],
            check=True, capture_output=True, text=True,
        )
    with scratch_game(tables):
        assert aoede_content.validate_install(install)[0]
        assert aoede_content.verify_install(install)[0]
        root = aoede_content.ensure_root(install)
        graphic_map = json.loads((tables / "unit_graphic_map.json").read_text())["graphics"]
        building_art = json.loads((tables / "building_art_map.json").read_text())
        held = {p.stem for p in (root / legacy_content.GRAPHICS_SUBPATH).iterdir()}
        assert aoede_content._file_names(graphic_map, building_art) <= held
        textures = json.loads((tables / "terrain_texture_map.json").read_text())["mapping"]
        folder = root / asset_source.TERRAIN_TEXTURE_SUBPATH
        assert all((folder / name).is_file() for name in textures.values())
        water = np.asarray(Image.open(folder / "t_water_default_x1.png")).reshape(-1, 3).mean(0)
        assert water[2] > water[0], "water is blue-ish, not a hole"
        palettes = root / legacy_content.PALETTE_SUBPATH
        assert slp_de.read_player_rows(palettes).shape == (9, 256, 3) and 1 in slp_de.read_palettes(palettes)
        assert (root / legacy_content.STRINGS_SUBPATH.format(lang="en")).stat().st_size > 100_000
        aoede_content.refresh()
        assert aoede_content.built_root(install) == root, "warm: the same key"
