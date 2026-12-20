"""tools/_dat45.py: Age of Empires: Definitive Edition's VER 4.5 .dat reader.

The default tier packs a minimal 4.5 .dat with literal `struct.pack` calls,
one per record, written from the measured layout rather than from the reader's
own format strings, and checks each section reads back under genieutils-py's
field names, plus the refusals. The corpus tier parses the installed file
(`--aoede-dir`, the install root) and, with `--scenario-dir` holding .aoescn
files, checks that every const a 3.13 file places is a unit of it.
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import _dat45
        import _game_root
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return _dat45, _game_root


dat45, game_root = _load()


def p(fmt: str, *values) -> bytes:
    return struct.pack("<" + fmt, *values)


def ds(text: bytes) -> bytes:
    return p("HH", 0x0A60, len(text)) + text


def parse(raw: bytes):
    """The packed file's ids point nowhere, so its tests leave the reference check out."""
    return dat45.parse_bytes(raw, references=False)


def unit_head(unit_type: int, unit_id: int, cls: int, name: bytes, *, unnamed: tuple[int, int] = (0, 0)) -> bytes:
    out = p("bh", unit_type, unit_id) + p("HHh", 5000 + unit_id, 6000 + unit_id, cls)
    out += p("hhhb", 400 + unit_id, 490, -1, 0) + p("hfb", 35, 7.0, 0) + p("fff", 0.2, 0.3, 2.0)
    out += p("hhh", 422, 3, 482)  # train sound, dead unit, blood unit
    out += p("bbhbhb", 1, 0, 17, 0, -1, 1) + p("hh", -1, -2) + p("hh", -3, -4) + p("ff", 0.5, 0.25)
    out += p("bbhbhf", 2, 0, 4, 0, 0, 0.0) + p("bbbbbfb", 3, 2, 3, 1, 2, 1.0, 9)
    out += p("iii", 105000 + unit_id, 155000 + unit_id, 16000 + unit_id)
    out += p("4b", 0, 1, 2, 0) + p("2b", *unnamed) + p("2b", 2, 52) + p("fff", 1.5, 1.5, 1.5)
    out += p("hfb", -1, 0.0, 0) + p("hfb", 30, -1.0, 2) + p("hfb", -1, 0.0, 0)
    out += p("B", 1) + p("hbbb", 131, 25, 1, 1) + p("hhbb", 0, -1, 0, 0) + ds(name) + p("hh", unit_id, -1)
    return out


def moving(*, tasks: int = 1, action: int = 7) -> bytes:
    out = p("f", 1.2) + p("hhfbhbfb", 413, -1, 0.0, 0, -1, 0, 0.0, 0)
    out += p("hff", -1, 7.0, 1.0) + p("hh", 109, -1) + p("Bhhb", 0, 127, 128, 0) + p("H", tasks)
    for _ in range(tasks):
        out += p("hhbhhhhhhhh", 1, 0, 0, action, -1, -1, -1, -1, -1, -1, -1) + p("fffbf", 0.0, 0.0, 0.0, 1, 3.0)
        out += p("bbhhbbb", 1, 1, 1, 0, 5, 0, 0) + p("6h", -1, -1, -1, -1, -1, -1)
    out += p("h", 300) + p("H", 1) + p("hh", 3, 4) + p("H", 1) + p("hh", 4, 2)  # an int16 base armour
    out += p("h", -1) + p("fff", 5.0, 0.0, 1.4) + p("hhBh", 9, 80, 0, 5) + p("fff", 0.1, 0.2, 0.3)
    out += p("Bf", 0, 0.5) + p("hhh", 627, 1, 3) + p("ff", 5.0, 1.4)
    return out


def creatable(location: int) -> bytes:
    return p("9h", 0, 40, 1, 1, 20, 1, 4, 1, 0) + p("hhBh", 30, location, 1, 2)


def building(construction: int) -> bytes:
    return p("hbhbhhhhh", construction, 1, 0, 0, -1, -1, -1, -1, 189)


def units(*, wall_name: bytes = b"Wall_Small", unnamed: tuple[int, int] = (0, 0), action: int = 7) -> bytes:
    out = unit_head(70, 11, 13, b"Ballista", unnamed=unnamed) + moving(action=action) + creatable(49)
    out += unit_head(80, 70, 3, b"House") + moving(tasks=0) + creatable(118) + building(70)
    for unit_id, name in ((72, wall_name), (117, b"Wall_Med"), (155, b"Wall_Large")):
        out += unit_head(80, unit_id, 27, name) + moving(tasks=0) + creatable(118) + building(77)
    return out


def terrain(prefix: bytes, name: bytes, texture: bytes, body: bytes) -> bytes:
    return prefix + ds(name) + ds(texture) + body


def dat45_bytes(*, civ_count: int = 17, civ1_units: bytes | None = None, slot_of_house: int = 70) -> bytes:
    out = b"VER 4.5\0" + p("HH", 1, 2) + p("i", 7) + p("2f", 1.0, 0.5) + p("4i", -1, -1, -1, 0) * 2
    out += p("H", 1) + p("30shhBB", b"Blue.col", 0, 0, 24, 1)
    out += p("H", 1) + p("hhHih", 5, 0, 1, 300000, 100) + ds(b"dock.wav") + p("ih", 5043, 100)
    out += p("H", 2) + p("ii", 0, 1)
    out += ds(b"Clump Grass 03") + ds(b"n_all_clump_grass_<x#>") + p("hiBBBhB", 2, -1, 0, 0, 3, -1, 1)
    out += p("4h", 1, 2, 3, 4) + p("HhBHH", 1, -1, 1, 5, 8) + p("fff", 1.0, 0.1, 2.0) + p("BhB", 3, 1, 6)
    out += p("hhihhhh", 7, 0, 0, 2, 3, -1, 0) + p("6h", 2, 307, -1, -1, -1, -1) * 8
    # Terrain block: head, 19 tile sizes, padding, 96 terrains, 16 borders, tail.
    out += p("IIiiii", 0x577740, 0, 0, 0, 0, 0) + p("3h", 64, 32, 0) * 19 + p("h", 0)
    body = p("3i", 15001, 0, 95) + p("3B2BBB", 99, 100, 101, 157, 159, 0, 16)
    body += p("Bhhff", 0, 0, 0, 0.0, 0.0) + p("hhfBB", 0, 0, 0.0, 0, 0)
    body += p("3h", 9, 1, 0) + b"".join(p("3h", 1, 1, 9 + k) for k in range(18)) + p("h2h", -1, 3, 3)
    body += p("96h", 0, 3, *[0] * 94) + p("30h", 168, *[0] * 29) + p("30h", 10, *[0] * 29)
    body += p("30B", 1, *[0] * 29) + p("hh", 1, 0)
    out += terrain(p("BBBBihh", 1, 0, 0, 0, 10621, 50, 0), b"Grass", b"t_grass_aoe1_<x#>", body)
    out += terrain(p("BBBBihh", 1, 0, 1, 1, 0, 20, 1), b"   Water Impass", b"None", bytes(len(body)))
    out += terrain(p("BBBBihh", 0, 0, 0, 0, 0, 0, 0), b"", b"", bytes(len(body))) * 94
    border = p("BB13s13s", 1, 0, b"Desert/water", b"gb_dw") + p("3i", 20000, 0, -1) + p("3BBhhffhhfBB", *[0] * 13)
    out += border + bytes(684 * 2) + p("3h", 1, 2, 3) + bytes(1440) * 15
    out += p("i14h", 0, 48, 7, 0, 64, 32, 16, 32, 16, *[0] * 6) + p("II4B", 0, 0, 0, 0, 1, 0) + p("6i", 256, *[0] * 5)
    out += p("Ii", 0, 0x025FFC88)  # no random maps
    out += p("i", 1) + ds(b"Dock") + p("H", 1) + p("Bhhhf", 2, 13, 1, -1, 0.0)
    out += p("H", civ_count)
    pointers = [0] * 156
    for unit_id in (11, slot_of_house, 72, 117, 155):
        pointers[unit_id] = 1
    for k in range(civ_count):
        out += p("B", 1) + ds(b"Gaia" if k == 0 else b"Civ%d" % k) + p("Hh", 2, -1) + p("2f", 200.0, 300.0) + p("B", 3)
        civ_units = civ1_units if k == 1 and civ1_units is not None else units()
        out += p("H", 156) + p("156i", *pointers) + civ_units
    out += p("H", 1) + p("4h", 101, 0, -1, -1) + p("hhB", 0, 50, 1) + p("hhB", -1, 0, 0) * 2
    out += p("hhHHhhhhB", 1, 45, 7001, 8001, 30, 1, 1, 21, 4) + p("iii", 107001, 157001, 0) + ds(b"Light Transport")
    return out


def test_a_packed_aoede_dat_reads_every_section_back():
    dat = parse(dat45_bytes())
    assert dat.version == dat45.VERSION == "VER 4.5" and dat.layout == "aoede" and dat.terrains_used_1 == 2
    restriction = dat.terrain_restrictions[0]
    assert restriction.passable_buildable_dmg_multiplier == [1.0, 0.5] and len(restriction.terrain_pass_graphics) == 2
    assert dat.float_ptr_terrain_tables == [7] and dat.terrain_pass_graphic_pointers == []
    sound = dat.sounds[0]
    assert (sound.total_probability, sound.items[0].filename, sound.items[0].civilization) == (100, "dock.wav", None)
    g = dat.graphics[1]
    assert (g.name, g.file_name, g.first_frame, g.slp, g.layer, g.id, g.mirroring_mode) == (
        "Clump Grass 03", "n_all_clump_grass_<x#>", 2, -1, 3, 1, 6)
    assert (g.frame_count, g.angle_count, g.editor_flag) == (5, 8, None)
    assert g.deltas[0].graphic_id == 7 and g.angle_sounds[0].sound_id == 307
    assert dat.effects[0].name == "Dock" and dat.effects[0].effect_commands[0].a == 13
    tech = dat.techs[0]
    assert tech.name == "Light Transport" and tech.required_techs == (101, 0, -1, -1, -1, -1)
    assert tech.research_locations == [dat45.ResearchLocation(45, 30, 4, 0)] and tech.language_dll_help == 107001


def test_terrains_store_their_de_fields_and_a_border_slot_per_terrain():
    block = parse(dat45_bytes()).terrain_block
    assert len(block.terrains) == 96 and len(block.terrain_borders) == 16
    grass, water = block.terrains[:2]
    assert (grass.name, grass.name_2, grass.slp, grass.sound_id) == ("Grass", "t_grass_aoe1_<x#>", 15001, 95)
    assert (grass.string_id, grass.is_water, grass.hide_in_editor, grass.blend_priority, grass.blend_type) == (
        10621, 0, 0, 50, 0)
    assert (water.is_water, water.hide_in_editor, water.blend_type, water.name.strip()) == (1, 1, 1, "Water Impass")
    assert len(grass.borders) == 96 and grass.borders[:2] == (0, 3) and grass.terrain_unit_id[0] == 168
    assert grass.frame_data[18].shape_id == 26 and grass.number_of_terrain_units_used == 1
    assert block.terrain_borders[0].name == "Desert/water" and block.terrains_used_2 == 48


def test_units_read_the_4_5_record():
    gaia = parse(dat45_bytes()).civs[0]
    assert (gaia.name, gaia.team_bonus_id, gaia.resources, gaia.icon_set) == ("Gaia", None, [200.0, 300.0], 3)
    ballista = gaia.units[11]
    assert (ballista.type, ballista.id, ballista.name, ballista.class_) == (70, 11, "Ballista", 13)
    assert (ballista.copy_id, ballista.base_id, ballista.dead_unit_id, ballista.blood_unit_id) == (11, -1, 3, 482)
    assert (ballista.standing_graphic, ballista.damage_sound, ballista.sort_number) == ((411, -1), None, 1)
    assert (ballista.resource_gather_group, ballista.obstruction_type) == (0, None)
    assert (ballista.selection_effect, ballista.editor_selection_colour, ballista.outline_size_z) == (2, 52, 1.5)
    assert ballista.damage_graphics[0].graphic_id == 131 and ballista.resource_storages[1].amount == -1.0
    assert ballista.dead_fish.walking_graphic == 413 and ballista.bird.drop_sites == [109, -1]
    t50 = ballista.type_50
    assert (t50.base_armor, t50.attacks[0].amount, t50.armours[0].class_, t50.projectile_unit_id) == (300, 4, 4, 9)
    assert ballista.creatable.train_locations == [dat45._dat57.TrainLocation(30, 49, 1, 16011)]
    assert gaia.units[70].building.tech_id == -1 and gaia.units[72].building.construction_sound == 189
    dat = parse(dat45_bytes())
    assert dat.unit_headers[11].task_list[0].action_type == 7 and dat.unit_headers[70].task_list == []


def test_parse_inflates_and_dispatches_by_version(tmp_path):
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)
    path = tmp_path / "empires.dat"
    path.write_bytes(packer.compress(dat45_bytes()) + packer.flush())
    assert dat45.parse(path, references=False).civs[16].units[155].name == "Wall_Large"
    assert game_root.dat_version(path) == game_root.DAT45_VERSION
    # The packed file's ids point nowhere, so _dat45's reference check is what parse_dat reaches.
    with pytest.raises(ValueError, match="dangling reference"):
        game_root.parse_dat(path)


def test_a_data_mod_derive_refuses_an_aoede_dat_before_any_generator(tmp_path):
    from descape import dat_derive

    packer = zlib.compressobj(9, zlib.DEFLATED, -15)
    path = tmp_path / "empires.dat"
    path.write_bytes(packer.compress(dat45_bytes()) + packer.flush())
    with pytest.raises(dat_derive.DeriveError, match=r"this \.dat is VER 4\.5"):
        dat_derive.derive(path, tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_checks_refuse_a_wrong_or_damaged_file():
    raw = dat45_bytes()
    with pytest.raises(ValueError, match="1 trailing bytes"):
        parse(raw + b"\0")
    with pytest.raises(ValueError, match="truncated"):
        parse(raw[:-3])
    with pytest.raises(ValueError, match=r"VER 3\.7"):
        parse(b"VER 3.7\0" + raw[8:])
    shifted = raw.replace(ds(b"Dock"), ds(b"Dock")[:-1] + b"\0\0", 1)
    with pytest.raises(ValueError, match="trailing bytes"):
        parse(shifted)
    with pytest.raises(ValueError, match=r"no DE string at offset \d+ \(tag 0x0a61\)"):
        parse(raw.replace(ds(b"Dock"), p("HH", 0x0A61, 4) + b"Dock", 1))
    with pytest.raises(ValueError, match="graphic slot 1 holds graphic 0"):
        parse(raw.replace(p("BhB", 3, 1, 6), p("BhB", 3, 0, 6), 1))
    # An oversized count reads on into the next section and fails at its first record, allocating nothing.
    with pytest.raises(ValueError, match="no DE string"):
        parse(raw.replace(p("i", 1) + ds(b"Dock"), p("i", 0x7FFFFFFF) + ds(b"Dock"), 1))
    with pytest.raises(ValueError, match=r"dangling reference.*\('graphic 1', 'deltas', 7\)"):
        dat45.parse_bytes(raw)
    with pytest.raises(ValueError, match="expected 17 civs"):
        parse(dat45_bytes(civ_count=16))
    with pytest.raises(ValueError, match="'Wall_Big'"):
        parse(raw.replace(ds(b"Wall_Small"), ds(b"Wall_Big"), 1))
    with pytest.raises(ValueError, match="slot 71 holds unit 70"):
        parse(dat45_bytes(slot_of_house=71))
    with pytest.raises(ValueError, match="unmeasured bytes"):
        parse(dat45_bytes(civ1_units=units(unnamed=(0, 1))))
    with pytest.raises(ValueError, match="tasks differ between civs"):
        parse(dat45_bytes(civ1_units=units(action=8)))


def _install(request) -> Path:
    root = request.config.getoption("--aoede-dir")
    if not root:
        pytest.skip("no Age of Empires: Definitive Edition install: pass --aoede-dir")
    return Path(root)


@pytest.mark.corpus
def test_the_installed_dat_parses_to_its_last_byte(request):
    root = _install(request)
    dat = dat45.parse(root / dat45.DAT)  # raises unless EOF, every id in its slot and the self-checks hold
    assert (len(dat.civs), len(dat.techs), len(dat.graphics), len(dat.unit_headers)) == (17, 135, 1171, 485)
    assert dat.civs[16].name == "Macedonian" and sum(u is not None for u in dat.civs[0].units) == 448
    names = [t.name.strip() for t in dat.terrain_block.terrains]
    assert names == dat45.terrains(root / dat45.DAT), "the reader and the scan chain agree on every terrain"
    assert sum(1 for n in names if n) == 38 and names[37] == "Forest Oasis" and names[3] == "Thin River"
    strings = dat45.strings(root / dat45.STRINGS)
    units = dat.civs[0].units
    # Name, art template, class, then the footprint: collision x and clearance (402's 0.0 collision is the shrub's own).
    for unit_id, (shown, file_name, cls, collision, clearance) in {
        11: ("Ballista", "u_all_ballista_idleA_<x#>", 13, 0.45, 0.45),
        72: ("Small Wall", "b_all_wall_small_<x#>", 27, 0.5, 0.5),
        117: ("Medium Wall", "b_asi_wall_medium_<x#>", 27, 0.5, 0.5),
        155: ("Fortified Wall", "b_asi_wall_fortified_<x#>", 27, 0.5, 0.5),
        121: ("Tree Date Palm (Forest)", "n_all_treeDatePalm_<x#>", 15, 0.5, 0.5),
        402: ("Shrub Dry 1", "n_all_shrubDry_01_<x#>", 14, 0.0, 0.5),
        426: ("Tree Olive (Forest)", "n_all_treeOlive_<x#>", 15, 0.5, 0.5),
    }.items():
        unit = units[unit_id]
        graphic = dat.graphics[unit.standing_graphic[0]]
        assert (strings[unit.language_dll_name], graphic.file_name, unit.class_) == (shown, file_name, cls), unit_id
        assert unit.collision_size_x == pytest.approx(collision) and unit.clearance_size == pytest.approx(
            (clearance, clearance)), unit_id
    # The House's standing graphic is its smoke decoration (file "None"); its body hangs off it as a delta.
    house = units[70]
    smoke = dat.graphics[house.standing_graphic[0]]
    assert strings[house.language_dll_name] == "House" and smoke.file_name == "None"
    assert "b_all_house_<x#>" in {dat.graphics[d.graphic_id].file_name for d in smoke.deltas if d.graphic_id >= 0}
    assert (house.collision_size_x, units[12].clearance_size) == (1.0, (1.5, 1.5))
    scan = dat45.units(root / dat45.DAT)
    differ = {uid for uid, row in scan.items() if uid < len(units) and units[uid] is not None
              and (units[uid].type, units[uid].class_, units[uid].name) != (row["type"], row["class"], row["code"])}
    assert set(scan) - {uid for uid, unit in enumerate(units) if unit} == {2656}, "the scan's one false hit"
    # 0: the scan's false hit on "Academy"; 158, 163: GAIA's own "_Gaia" copies; 361: a renamed sling bullet.
    assert differ == {0, 158, 163, 361}


@pytest.mark.corpus
def test_the_reference_check_finds_only_the_known_dangling_ids(request, monkeypatch):
    root = _install(request)
    monkeypatch.setattr(dat45, "KNOWN_DANGLING", frozenset())
    with pytest.raises(ValueError, match="2 dangling reference"):
        dat45.parse(root / dat45.DAT)


@pytest.mark.corpus
def test_every_const_a_3_13_file_places_is_a_unit_of_the_installed_dat(request):
    root = _install(request)
    folder = request.config.getoption("--scenario-dir")
    files = sorted(Path(folder).glob("*.aoescn")) if folder else []
    if not files:
        pytest.skip("no .aoescn files: pass --scenario-dir")
    from descape import scenario_format, scenario_io

    units = dat45.parse(root / dat45.DAT).civs[0].units
    placed, read = set(), 0
    for path in files:
        raw = path.read_bytes()
        fmt = scenario_format.detect_format(raw)
        if fmt.game != scenario_format.AOESCN or fmt.data_version != "3.13":
            continue
        loaded = scenario_io.load_map_and_units_from_bytes(raw, path.name)
        placed |= {u.unit_const for player in loaded.unit_manager.units for u in player}
        read += 1
    assert read >= 62 and len(placed) >= 280, (read, len(placed))  # the corpus census: 62 files, 280 consts
    assert not {c for c in placed if c >= len(units) or units[c] is None}, "every placed const has a unit record"
