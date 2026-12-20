"""The generators' AoE:DE dataset (TASK-688 step C), staged in tools/_game_root.PENDING.

The default tier checks the new branches on synthetic records: the named x1
stems a graphic resolves to, a variant graphic's own run inside a shared file,
the terrain texture names and their terrain_to_draw step, and the terrain
class check against the .dat's 0/1 water flag. The corpus tier
(`--aoede-dir`, the install root) runs every dat_derive generator for aoede
into a scratch folder and checks rows the plan names against measured values.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from descape import dat_derive

ROOT = Path(__file__).resolve().parent.parent
INSTALL_PATH = Path("Data") / "empires.dat"


@pytest.fixture(autouse=True)
def _tools_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))


def _private(name: str):
    """A private copy of a generator: _select_dataset() rewrites its module globals."""
    spec = importlib.util.spec_from_file_location(f"_{name}_aoede", ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Folder:
    def __init__(self, *stems: str) -> None:
        self.held = set(stems)

    def has(self, stem: str) -> bool:
        return stem in self.held


def test_aoede_is_pending_with_its_own_dat_and_named_art(tmp_path):
    import _game_root

    assert _game_root.AOEDE in _game_root.PENDING and _game_root.AOEDE not in _game_root.DATASETS
    assert _game_root.dat_subpaths(_game_root.AOEDE) == (INSTALL_PATH,)
    assert _game_root.dat_path(tmp_path, _game_root.AOEDE) == tmp_path / INSTALL_PATH
    with pytest.raises(ValueError, match="no named SLP art"):
        _game_root.named_slp_art(tmp_path, _game_root.AOE1)
    with pytest.raises(FileNotFoundError):
        _game_root.named_slp_art(tmp_path, _game_root.AOEDE)


def test_a_graphic_takes_its_held_x1_stem_and_only_those_look_modern():
    gen = _private("gen_unit_graphic_map")
    gen._select_dataset("aoede")
    graphics = [
        NS(file_name="u_all_Ballista_idleA_<x#>"),
        NS(file_name="b_all_missing_<x#>"),  # its file is not in the folder
        NS(file_name="bones"),  # a legacy name: classic DRS art, not resolved here
        None,
        NS(file_name="already_x1"),  # literally ends in _x1, yet no held file
    ]
    gen._named_stems(graphics, _Folder("u_all_ballista_idlea_x1"))
    assert [g.file_name if g else None for g in graphics] == [
        "u_all_ballista_idlea_x1", "b_all_missing_<x#>", "bones", None, "already_x1",
    ]
    assert gen._looks_modern("u_all_ballista_idlea_x1")
    assert not any(gen._looks_modern(name) for name in ("b_all_missing_<x#>", "bones", "already_x1", None))


@pytest.mark.parametrize(
    ("frames", "angles", "per_angle", "first", "expected"),
    [
        (27, 12, 1, 6, (1, 12)),  # Spruce Green: frames 6..17 of the shared spruce file
        (27, 6, 1, 18, (1, 6)),  # Fir Red: 18..23
        (3, 3, 20, 0, (1, 3)),  # House1: 3 x 20 in the .dat, 3 frames in the file
        (24, 25, 1, 0, (1, 24)),  # cliffs: 25 angles, 24 frames
        (960, 32, 30, 0, (30, 32)),  # an animation that the file holds whole
        (61, 2, 60, 0, (60, 1)),  # Barracks Stone (Dead): one whole animation, not two one-frame variants
    ],
)
def test_a_variant_graphic_counts_its_own_run(frames, angles, per_angle, first, expected):
    gen = _private("gen_unit_graphic_map")
    entry = {"frame_count": per_angle}
    gen._named_variant_run(entry, NS(frame_count=per_angle, angle_count=angles, first_frame=first), frames)
    assert (entry["frame_count"], entry["variant_count"]) == expected


def test_an_unreadable_or_frameless_variant_file_gives_no_count():
    gen = _private("gen_unit_graphic_map")
    for frames, per_angle in ((None, 1), (6, 0)):
        entry = {"frame_count": per_angle}
        gen._named_variant_run(entry, NS(frame_count=per_angle, angle_count=6, first_frame=0), frames)
        assert entry == {"frame_count": per_angle}


def test_a_shared_file_offset_must_lie_inside_the_file():
    gen = _private("gen_unit_graphic_map")
    assert gen._named_offset_fits(NS(first_frame=2), 10)  # Grass_Clump3, 2 into a 10-frame file
    assert not gen._named_offset_fits(NS(first_frame=4), 3)  # Wall_L_Rubble 242
    assert not gen._named_offset_fits(NS(first_frame=1), None)


def test_a_named_entry_carries_its_first_frame_as_frame_offset():
    gen = _private("gen_unit_graphic_map")
    gen._select_dataset("aoede")
    gen._NAMED_FRAME_COUNTS.update({"n_all_clump_grass_x1": 10, "b_all_wall_small_x1": 3})
    gen._NAMED_STEMS = frozenset(gen._NAMED_FRAME_COUNTS)

    def entry_for(file_name: str, first: int):
        graphic = NS(
            id=0, file_name=file_name, angle_count=1, mirroring_mode=0, frame_count=1, first_frame=first, deltas=[],
        )
        unit = NS(type=10, standing_graphic=[0, -1], class_=11, name="X", building=None, creatable=None)
        return gen._entry_for([unit], [graphic], None, 0, {}, {}, None)

    entry, _kind = entry_for("n_all_clump_grass_x1", 2)
    assert entry["frame_offset"] == 2
    assert entry_for("b_all_wall_small_x1", 4) == (None, "first_frame_past_file")


def test_a_variant_run_starting_its_file_carries_frame_offset_0():
    gen = _private("gen_unit_graphic_map")
    gen._select_dataset("aoede")
    gen._NAMED_FRAME_COUNTS.update({"n_all_treeoak_x1": 16})
    gen._NAMED_STEMS = frozenset(gen._NAMED_FRAME_COUNTS)
    graphic = NS(id=0, file_name="n_all_treeoak_x1", angle_count=8, mirroring_mode=0, frame_count=1, first_frame=0, deltas=[])
    unit = NS(type=10, standing_graphic=[0, -1], class_=11, name="X", building=None, creatable=None)
    entry, _kind = gen._entry_for([unit], [graphic], None, 0, {}, {}, None)
    assert (entry["frame_offset"], entry["variant_count"]) == (0, 8)


def test_a_terrain_texture_is_its_x1_stem_or_its_terrain_to_draws():
    gen = _private("gen_terrain_texture_map")
    terrains = [
        NS(enabled=True, name="Grass", name_2="t_grass_aoe1_<x#>", terrain_to_draw=-1),
        NS(enabled=True, name="Water", name_2="t_water_default_<x#>", terrain_to_draw=-1),
        NS(enabled=True, name="   Jungle Edge", name_2="None", terrain_to_draw=0),
        NS(enabled=True, name="   Fog", name_2="None", terrain_to_draw=-1),
        NS(enabled=False, name="", name_2="t_beach_<x#>", terrain_to_draw=-1),
        NS(enabled=True, name="Gravel", name_2="t_gravel_<x#>", terrain_to_draw=-1),
    ]
    mapping, missing = gen._aoede_texture_mapping(terrains, _Folder("t_grass_aoe1_x1", "t_water_default_x1"))
    assert mapping == {"0": "t_grass_aoe1_x1.png", "1": "t_water_default_x1.png", "2": "t_grass_aoe1_x1.png"}
    assert missing == [(5, "Gravel", "t_gravel_x1")]


def test_the_record_covers_every_drawn_file_and_refuses_one_the_install_lacks(monkeypatch):
    gen = _private("gen_unit_graphic_map")
    entries = {"1": {"file_name": "b_a_x1", "pieces": [{"file_name": "b_piece_x1"}]}, "2": {"garrison_flags": [{"file_name": "f_x1"}]}}
    building_art = {"entries": [{"file_name": "b_age_x1"}]}
    assert gen._drawn_stems(entries, building_art) == {"b_a_x1", "b_piece_x1", "f_x1", "b_age_x1"}
    terrains = [NS(enabled=True, name="Grass", name_2="t_grass_<x#>", terrain_to_draw=-1)]
    seen = {}
    import _aoede_art

    monkeypatch.setattr(_aoede_art, "install_record", lambda install, dat, stems: seen.setdefault("stems", set(stems)))
    held = _Folder("b_a_x1", "b_piece_x1", "f_x1", "b_age_x1", "t_grass_x1")
    gen._install_record(Path("install"), "aoede", held, terrains, entries, building_art)
    assert seen["stems"] == {"b_a_x1", "b_piece_x1", "f_x1", "b_age_x1", "t_grass_x1"}
    held.held.discard("f_x1")
    with pytest.raises(SystemExit, match="f_x1"):
        gen._install_record(Path("install"), "aoede", held, terrains, entries, building_art)


def _aoede_terrains(gen) -> list:
    water = {1, 4, 22}
    return [
        NS(enabled=True, name=("   " if i == 3 else "") + name, is_water=int(i in water))
        for i, name in enumerate(gen._AOEDE_TERRAIN_NAMES)
    ]


def test_the_terrain_class_check_follows_the_dats_water_flag():
    gen = _private("gen_terrain_classes")
    terrains = _aoede_terrains(gen)
    gen._aoede_check(terrains)  # padded hidden names compare stripped
    terrains[2].is_water = 1
    with pytest.raises(SystemExit, match="flags"):
        gen._aoede_check(terrains)
    terrains = _aoede_terrains(gen)
    terrains[10].name = "Forest"
    with pytest.raises(SystemExit, match="not those"):
        gen._aoede_check(terrains)


def _install(request) -> Path:
    root = request.config.getoption("--aoede-dir")
    if not root:
        pytest.skip("no Age of Empires: Definitive Edition install: pass --aoede-dir")
    return Path(root)


@pytest.mark.corpus
@pytest.mark.slow
def test_every_generator_writes_the_aoede_tables(request, tmp_path):
    install = _install(request)
    for script, _names in dat_derive.GENERATORS:
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / script), str(install), "--dataset", "aoede", "--out-dir", str(tmp_path)],
            check=True, capture_output=True, text=True,
        )
    assert sorted(path.name for path in tmp_path.glob("*.json")) == sorted(dat_derive.TABLE_NAMES)

    def table(name: str) -> dict:
        return json.loads((tmp_path / name).read_text())

    graphics = table("unit_graphic_map.json")["graphics"]
    assert graphics["70"]["file_name"] == "b_all_house_x1", "the House's body is its delta, not the smoke"
    for wall in ("72", "117", "155"):
        assert (graphics[wall]["angle_count"], graphics[wall]["variant_count"]) == (3, 3)
    assert (graphics["161"]["frame_offset"], graphics["161"]["variant_count"]) == (6, 12)
    assert graphics["264"]["variant_count"] == 24 and graphics["154"]["frame_count"] == 1
    assert graphics["11"]["angle_count"] == 32 and "rotation_is_variant" not in graphics["11"]
    assert all(entry["art_scale"] == 1.2 for entry in graphics.values())
    assert not {"80", "414", "385", "112", "229"} & set(graphics), "no art by name: ledger holdouts"
    textures = table("terrain_texture_map.json")["mapping"]
    assert textures["5"] == textures["18"] == textures["0"] == "t_grass_aoe1_x1.png"
    classes = table("terrain_classes.json")["classes"]
    assert {key for key, entry in classes.items() if entry["family"] != "land"} == {"1", "2", "4", "15", "22"}
    assert table("terrain_blend_map.json")["terrains"] == {}
    assert len(table("object_catalog.json")["terrains"]) == 38
    record = table("unit_graphic_map.json")["install_record"]
    drawn = {e["file_name"] for e in graphics.values()} | {e["file_name"] for e in table("building_art_map.json")["entries"]}
    drawn |= {name.removesuffix(".png") for name in textures.values()}
    assert drawn == set(record["slp"]), "the record lists exactly the files the tables draw"
    import hashlib

    assert record["dat"]["sha256"] == hashlib.sha256((install / INSTALL_PATH).read_bytes()).hexdigest()
    assert {"palettes.conf", "playercolor_grey.pal", "01_units.pal", "02_nature.pal"} <= set(record["palettes"])
