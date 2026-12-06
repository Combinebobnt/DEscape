"""TASK-515.03: Age of Empires' install and derived root, built from a synthetic install.

descape/aoe1_content.py's validator and the root it unpacks from archives
packed here (Rise of Rome's data2/ over data/, the palette only in data/, the
two string DLLs, mixed-case file names as the real install has), and that
the registered aoe1 game never reads the AoE2:DE install or its class-39
Slinger as a gate.
"""

from __future__ import annotations

import json
from pathlib import Path

from test_drs import pack_drs
from test_legacy_content import ARCHER, LANG_EN, OTHER, PALETTE_TEXT, PATCHED, STOCK, _strings, pack_pe

from descape import aoe1_content, asset_source, game_dataset, games, legacy_content


def make_aoe1(root: Path) -> Path:
    """An install with Rise of Rome: graphics in both folders (data2's 5168 wins), the palette only in data/."""
    data, data2 = root / "data", root / "data2"
    data.mkdir(parents=True)
    data2.mkdir()
    pack_drs(data / "graphics.drs", {b" pls": {2: OTHER, 5168: STOCK}})
    pack_drs(data2 / "graphics.drs", {b" pls": {5168: PATCHED}})
    pack_drs(data / "Terrain.drs", {b" pls": {15000: b"not an slp"}})
    pack_drs(data / "Interfac.drs", {b"anib": {legacy_content.PALETTE_ID: PALETTE_TEXT}})
    pack_drs(data2 / "Interfac.drs", {b"anib": {50501: b"another table"}})
    (data / "Empires.dat").write_bytes(b"the base game's, read by nothing")
    (data2 / "empires.dat").write_bytes(b"read at regen time only")
    (root / "language.dll").write_bytes(pack_pe(_strings({ARCHER: "Bowman", ARCHER + 1: "Hoplite"}), LANG_EN))
    (root / "languagex.dll").write_bytes(pack_pe(_strings({ARCHER: "Bowman (RoR)"}), LANG_EN))
    return root


def test_the_registered_game_builds_its_root_through_the_recipe():
    assert games.AOE1 in games.GAMES and games.AOE1.install in games.IMPLEMENTED_INSTALLS
    assert legacy_content.recipe(games.AOE1.install) is aoe1_content


def test_a_root_takes_rise_of_romes_art_first_and_the_base_games_palette(tmp_path):
    root = aoe1_content.ensure_root(make_aoe1(tmp_path / "Age of Empires"))
    assert root.parent == aoe1_content.CACHE_ROOT
    graphics = root / legacy_content.GRAPHICS_SUBPATH
    assert sorted(p.name for p in graphics.iterdir()) == ["slp_2.slp", "slp_5168.slp"]
    assert (graphics / "slp_5168.slp").read_bytes() == PATCHED, "data2's archive wins"
    assert (graphics / "slp_2.slp").read_bytes() == OTHER, "data's fills in"
    palettes = root / legacy_content.PALETTE_SUBPATH
    assert (palettes / legacy_content.PALETTE_NAME).read_bytes() == PALETTE_TEXT, "found past data2's Interfac.drs"
    lines = (root / legacy_content.STRINGS_SUBPATH.format(lang="en")).read_text(encoding="utf-8").splitlines()
    assert lines == [f'{ARCHER} "Bowman (RoR)"', f'{ARCHER + 1} "Hoplite"'], "languagex.dll wins"
    meta = json.loads((root / legacy_content.META_NAME).read_text())
    assert (meta["graphics"], meta["terrains"]) == (2, 0), "a terrain that will not decode is skipped, not fatal"


def test_a_terrain_builds_from_its_flat_frames_at_the_games_tile_width(tmp_path, monkeypatch):
    """The slope tiles after the flat mosaic, other sizes and another colour, stay out of the texture."""
    import numpy as np
    from PIL import Image

    fill = (10, 200, 30)
    flat = np.zeros((33, 65, 4), np.uint8)
    for y in range(33):
        k = 2 * (16 - abs(y - 16))
        flat[y, 32 - k : 32 + k + 1] = (*fill, 255)
    slope = np.full((17, 65, 4), 255, np.uint8)
    frames = [flat] * 4 + [slope] * aoe1_content.SLOPE_FRAMES
    monkeypatch.setattr(legacy_content, "terrain_frames", lambda archive, slp_id, palette: frames)
    root = aoe1_content.ensure_root(make_aoe1(tmp_path / "Age of Empires"))
    assert json.loads((root / legacy_content.META_NAME).read_text())["terrains"] == 1
    with Image.open(root / asset_source.TERRAIN_TEXTURE_SUBPATH / "slp_15000.png") as img:
        side = asset_source.terrain_texture_size(aoe1_content.TILE_PX)
        assert img.size == (side, side)
        assert set(map(tuple, np.asarray(img.convert("RGB")).reshape(-1, 3).tolist())) == {fill}


def test_an_install_needs_rise_of_rome_and_its_archives(tmp_path):
    path = make_aoe1(tmp_path / "aoe")
    assert aoe1_content.validate_install(path) == (True, "Age of Empires (Rise of Rome) install found.")
    # A partial copy without Rise of Rome's strings named its units by .dat code (Boat-War6).
    (path / "languagex.dll").rename(path / "elsewhere.dll")
    ok, message = aoe1_content.validate_install(path)
    assert not ok and "languagex.dll" in message
    (path / "elsewhere.dll").rename(path / "LANGUAGEX.DLL")
    assert aoe1_content.validate_install(path)[0], "matched case-insensitively"
    (path / "data2" / "empires.dat").unlink()
    ok, message = aoe1_content.validate_install(path)
    assert not ok and "Rise of Rome" in message
    (path / "data" / "Terrain.drs").unlink()
    ok, message = aoe1_content.validate_install(path)
    assert not ok and aoe1_content.TERRAIN_DRS in message
    assert aoe1_content.ensure_root(path) is None and not aoe1_content.CACHE_ROOT.exists()
    assert not aoe1_content.validate_install(tmp_path / "nowhere")[0]


def test_a_changed_archive_keys_a_new_root(tmp_path):
    path = make_aoe1(tmp_path / "aoe")
    first = aoe1_content.ensure_root(path)
    assert aoe1_content.ensure_root(path) == first
    pack_drs(path / "data2" / "graphics.drs", {b" pls": {5168: PATCHED, 9: OTHER}})
    assert aoe1_content.built_root(path) is None
    assert aoe1_content.ensure_root(path) != first


def test_the_install_setting_round_trips_through_config(tmp_path, monkeypatch):
    path = make_aoe1(tmp_path / "aoe")
    assert aoe1_content.install_path() is None
    aoe1_content.save_install_path(path)
    assert aoe1_content.install_path() == path
    aoe1_content.save_install_path(None)
    assert aoe1_content.install_path() is None
    monkeypatch.setenv(aoe1_content.INSTALL_ENV, str(path))
    assert aoe1_content.install_path() == path


def test_the_aoe1_game_never_reads_the_de_install(fake_install):
    """A unit name or texture under aoe1 with no install of its own resolves nothing, not AoE2:DE's same ids."""
    assert asset_source.get_de_install_path() is not None
    game_dataset.set_active(game_dataset.AOE1)
    try:
        assert asset_source.get_install_path() is None
    finally:
        game_dataset.set_active(game_dataset.AOE2)


def test_the_slinger_in_class_39_is_no_gate():
    """AoE1 has no gates: its one class-39 const, 347 Soldier-Slinger, matches no gate code and no building span."""
    from descape import gate_orientation, unit_kind

    game_dataset.set_active(game_dataset.AOE1)
    try:
        objects = json.loads((games.AOE1.tables_dir / "object_catalog.json").read_text())["objects"]
        assert [const for const, entry in objects.items() if entry.get("class") == 39] == ["347"]
        assert gate_orientation.groups() == {}
        render = json.loads((games.AOE1.tables_dir / "unit_render_data.json").read_text())
        assert "347" not in render["buildings"] and 347 not in unit_kind.building_consts()
    finally:
        game_dataset.set_active(game_dataset.AOE2)


def test_every_games_catalog_rows_carry_an_integer_hero_mode():
    """object_catalog.derived_category() and command_buttons mask hero_mode with & 1: a null one (the 1997
    .dat has none) crashed the Game data switch to aoe1 (TASK-515.03 GUI check)."""
    bad = {
        game.id: const
        for game in games.GAMES
        for const, entry in json.loads((game.tables_dir / "object_catalog.json").read_text())["objects"].items()
        if not isinstance(entry.get("hero_mode", 0), int)
    }
    assert bad == {}
