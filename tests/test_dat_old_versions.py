"""GH #58 follow-up: data mods saved as a VER 7.2-7.6 .dat (descape/dat_derive.py's
_old_layout_readers). Each record is hand-packed from the per-version layout of
Tapsa/genieutils' gates, not from the implementation's offsets."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

pytest.importorskip("genieutils")

from genieutils import common, tech, unit
from genieutils.datfile import DatFile
from genieutils.versions import Version

from descape import dat_derive

TRAILER = b"\xee" * 7  # bytes after the record, which a reader must not consume

# --- Creatable (pre-7.8): 3 resource costs, then the body -----------------

COSTS = ((1, 25, 1), (2, 40, 1), (-1, 0, 0))
HEAD = (31, 82, 4, 1.5, 0.25, 2, 1, 1234, 1235, 1236)  # train time .. upgrade graphic
HERO_GLOW = (777,)
CHARGE = (3.5, 0.75, 9, 2)
CONVERSION = (1.25, 2.5, 0.125)
TAIL = (5.0, 7, 0.5, 1.0, 2.0, 501, 502, 3, 6)  # total projectiles .. displayed pierce armour

# Per version: the body's format and values, absent fields dropped.
CREATABLE_LAYOUTS = {
    "VER 7.2": ("<hhbffbblhh" + "fbfffllbh", HEAD + TAIL),
    "VER 7.3": ("<hhbffbblhh" + "ffhh" + "fbfffllbh", HEAD + CHARGE + TAIL),
    "VER 7.4": ("<hhbffbblhh" + "h" + "ffhh" + "fbfffllbh", HEAD + HERO_GLOW + CHARGE + TAIL),
    "VER 7.5": ("<hhbffbblhh" + "h" + "ffhh" + "fbfffllbh", HEAD + HERO_GLOW + CHARGE + TAIL),
    "VER 7.6": ("<hhbffbblhh" + "h" + "ffhh" + "fff" + "fbfffllbh", HEAD + HERO_GLOW + CHARGE + CONVERSION + TAIL),
    "VER 7.7": ("<hhbffbblhh" + "h" + "ffhh" + "fff" + "fbfffllbh", HEAD + HERO_GLOW + CHARGE + CONVERSION + TAIL),
}


def _handler(version: str, record: bytes) -> common.ByteHandler:
    handler = common.ByteHandler(memoryview(record + TRAILER))
    handler.version = Version(version)
    return handler


def _creatable_record(version: str) -> bytes:
    fmt, values = CREATABLE_LAYOUTS[version]
    return b"".join(struct.pack("<hhh", *cost) for cost in COSTS) + struct.pack(fmt, *values)


@pytest.mark.parametrize("version", sorted(CREATABLE_LAYOUTS))
def test_a_creatable_reads_every_field_at_its_version(version):
    record = _creatable_record(version)
    handler = _handler(version, record)
    with dat_derive._old_layout_readers():
        creatable = unit.Creatable.from_bytes(handler)
    assert handler.offset == len(record)
    assert [(c.type, c.amount, c.flag) for c in creatable.resource_costs] == list(COSTS)
    location = creatable.train_locations[0]
    assert (location.train_time, location.unit_id, location.button_id) == (31, 82, 4)
    assert (creatable.rear_attack_modifier, creatable.flank_attack_modifier) == (1.5, 0.25)
    assert (creatable.creatable_type, creatable.hero_mode) == (2, 1)
    assert (creatable.garrison_graphic, creatable.spawning_graphic, creatable.upgrade_graphic) == (1234, 1235, 1236)
    has_glow, has_charge, has_conversion = version >= "VER 7.4", version >= "VER 7.3", version >= "VER 7.6"
    assert creatable.hero_glow_graphic == (777 if has_glow else -1)
    charge = (creatable.max_charge, creatable.recharge_rate, creatable.charge_event, creatable.charge_type)
    assert charge == (CHARGE if has_charge else (0.0, 0.0, 0, 0))
    conversion = (
        creatable.min_conversion_time_mod,
        creatable.max_conversion_time_mod,
        creatable.conversion_chance_mod,
    )
    assert conversion == (CONVERSION if has_conversion else (0.0, 0.0, 0.0))
    assert (creatable.total_projectiles, creatable.max_total_projectiles) == (5.0, 7)
    assert tuple(creatable.projectile_spawning_area) == (0.5, 1.0, 2.0)
    assert (creatable.secondary_projectile_unit, creatable.special_graphic) == (501, 502)
    assert (creatable.special_ability, creatable.displayed_pierce_armour) == (3, 6)


# --- Type50: two counted arrays, then a fixed tail -------------------------

ATTACKS = ((4, 6), (3, 2))
ARMOURS = ((4, 1),)
TAIL_HEAD = (7.0, 0.5, 2.0)  # max range, blast width, reload time
TAIL_REST = (93, 80, 1, 5, 0.0, 1.5, 2.0, 2, 1.0, 0.25, 619, 1, 6, 7.0, 2.0)  # projectile .. displayed reload


def _type50_record(version: str) -> bytes:
    arrays = struct.pack("<hh", 2, len(ATTACKS)) + b"".join(struct.pack("<hh", *a) for a in ATTACKS)
    arrays += struct.pack("<h", len(ARMOURS)) + b"".join(struct.pack("<hh", *a) for a in ARMOURS)
    arrays += struct.pack("<h", 3)  # defense terrain bonus
    tail = struct.pack("<fff" + "hhbhfffbffhhhff", *TAIL_HEAD, *TAIL_REST)
    if version >= "VER 7.3":
        tail = struct.pack("<f", 0.375) + tail  # bonus damage resistance
    if version >= "VER 7.7":
        tail += struct.pack("<f", 11.0)  # blast damage
    if version >= "VER 8.4":
        tail += struct.pack("<ffhfh", 0.5, 0.75, 4, 1.5, 620)
    return arrays + tail


@pytest.mark.parametrize("version", ["VER 7.2", "VER 7.3", "VER 7.7"])
def test_a_type50_reads_every_field_at_its_version(version):
    record = _type50_record(version)
    handler = _handler(version, record)
    with dat_derive._old_layout_readers():
        type50 = unit.Type50.from_bytes(handler)
    assert handler.offset == len(record)
    assert type50.base_armor == 2 and type50.defense_terrain_bonus == 3
    assert [(a.class_, a.amount) for a in type50.attacks] == list(ATTACKS)
    assert [(a.class_, a.amount) for a in type50.armours] == list(ARMOURS)
    assert type50.bonus_damage_resistance == (0.375 if version >= "VER 7.3" else 0.0)
    assert type50.blast_damage == (11.0 if version >= "VER 7.7" else 0.0)
    assert (type50.max_range, type50.blast_width, type50.reload_time) == TAIL_HEAD
    assert (type50.projectile_unit_id, type50.accuracy_percent, type50.break_off_combat) == (93, 80, 1)
    assert type50.frame_delay == 5 and tuple(type50.graphic_displacement) == (0.0, 1.5, 2.0)
    assert (type50.blast_attack_level, type50.min_range, type50.accuracy_dispersion) == (2, 1.0, 0.25)
    assert (type50.attack_graphic, type50.displayed_melee_armour, type50.displayed_attack) == (619, 1, 6)
    assert (type50.displayed_range, type50.displayed_reload_time) == (7.0, 2.0)


# --- Tech: the two language ids are i16 before VER 7.5 ---------------------

TECH_NAME = b"Ballistics"


def _tech_record(version: str) -> bytes:
    head = struct.pack("<6h", 1, 2, -1, -1, -1, -1)
    head += b"".join(struct.pack("<hhb", *cost) for cost in ((0, 300, 1), (3, 175, 1), (-1, 0, 0)))
    head += struct.pack("<hhhh", 2, -1, 0, 103)  # required count, civ, full tech mode, location
    ids = struct.pack("<hh" if version < "VER 7.5" else "<ii", 7093, 8093)
    middle = struct.pack("<hhhhbiii", 60, 93, 0, 25, 7, 28093, 107093, 17093)
    name = struct.pack("<HH", 0x0A60, len(TECH_NAME)) + TECH_NAME
    return head + ids + middle + name + struct.pack("<b", 1)


@pytest.mark.parametrize("version", ["VER 7.4", "VER 7.5"])
def test_a_tech_reads_every_field_at_its_version(version):
    record = _tech_record(version)
    handler = _handler(version, record)
    with dat_derive._old_layout_readers():
        record_tech = tech.Tech.from_bytes(handler)
    assert handler.offset == len(record)
    assert list(record_tech.required_techs) == [1, 2, -1, -1, -1, -1]
    assert [(c.type, c.amount, c.flag) for c in record_tech.resource_costs] == [(0, 300, 1), (3, 175, 1), (-1, 0, 0)]
    assert (record_tech.required_tech_count, record_tech.civ, record_tech.full_tech_mode) == (2, -1, 0)
    assert (record_tech.language_dll_name, record_tech.language_dll_description) == (7093, 8093)
    assert (record_tech.effect_id, record_tech.type, record_tech.icon_id) == (93, 0, 25)
    assert (record_tech.language_dll_help, record_tech.language_dll_tech_tree) == (28093, 107093)
    assert record_tech.name == TECH_NAME.decode() and record_tech.repeatable == 1
    location = record_tech.research_locations[0]
    assert (location.location_id, location.research_time, location.button_id, location.hot_key_id) == (103, 60, 7, 17093)


# --- the layer leaves 7.7 and later alone ----------------------------------


@pytest.mark.parametrize(
    ("reader", "version", "record"),
    [
        (unit.Creatable.from_bytes, "VER 7.7", _creatable_record("VER 7.7")),
        (unit.Type50.from_bytes, "VER 7.7", _type50_record("VER 7.7")),
        (unit.Type50.from_bytes, "VER 8.9", _type50_record("VER 8.9")),
        (tech.Tech.from_bytes, "VER 7.7", _tech_record("VER 7.7")),
    ],
)
def test_a_current_record_reads_the_same_with_the_layer_on(reader, version, record):
    owner = reader.__self__
    plain = owner.from_bytes(_handler(version, record))
    handler = _handler(version, record)
    with dat_derive._old_layout_readers():
        adapted = owner.from_bytes(handler)
    assert adapted == plain and handler.offset == len(record)


# --- _parse(): restore, the exact-end check, the version floor -------------


def _readers():
    return (
        unit.Type50.__dict__["from_bytes"],
        unit.Creatable.__dict__["from_bytes_78"],
        tech.Tech.__dict__["from_bytes_84"],
    )


def _dat(tmp_path: Path, payload: bytes, name: str = "mod.dat") -> Path:
    deflate = zlib.compressobj(wbits=-15)
    path = tmp_path / name
    path.write_bytes(deflate.compress(payload) + deflate.flush())
    return path


def test_the_readers_are_restored_after_a_parse_that_raises(tmp_path, monkeypatch):
    before = _readers()
    seen = []

    def failing(cls, content):
        seen.append(unit.Type50.__dict__["from_bytes"] is not before[0])
        content.read_string(8)
        raise AssertionError

    monkeypatch.setattr(DatFile, "from_bytes", classmethod(failing))
    with pytest.raises(AssertionError):
        dat_derive._parse(_dat(tmp_path, b"VER 7.2\0" + bytes(16)))
    assert seen == [True], "the layer was on during the parse"
    assert _readers() == before


def test_a_parse_that_stops_short_names_the_offset(tmp_path, monkeypatch):
    before = _readers()
    monkeypatch.setattr(DatFile, "from_bytes", classmethod(lambda cls, content: content.read_string(8)))
    for tag in (b"VER 7.4\0", b"VER 8.9\0"):
        with pytest.raises(dat_derive.DeriveError, match="stopped at byte 8 of 40"):
            dat_derive._parse(_dat(tmp_path, tag + bytes(32)))
    assert _readers() == before


def test_a_dat_older_than_ver_7_2_is_refused_by_version(tmp_path):
    with pytest.raises(dat_derive.DeriveError, match=r"this \.dat is VER 7\.1; DEscape reads VER 7\.2 and later"):
        dat_derive._parse(_dat(tmp_path, b"VER 7.1\0" + bytes(64)))
    with pytest.raises(dat_derive.DeriveError, match=r"VER 5\.7"):
        dat_derive._parse(_dat(tmp_path, b"VER 5.7\0" + bytes(64)))


def test_the_adapted_genieutils_internals_are_the_ones_measured():
    """If this fails after a genieutils-py bump, re-check the VER 7.2-7.6 gates
    in dat_derive._old_layout_readers() against Tapsa/genieutils before updating it."""
    from importlib import metadata

    assert metadata.version("genieutils-py") == "0.1.2"
    assert unit.CREATABLE_FORMAT == dat_derive.ADAPTED_CREATABLE_FORMAT == "<hhbffbblhhhffhhffffbfffllbh"
    dat_derive._check_adapted_readers()


def test_a_changed_reader_is_refused_before_any_old_parse(monkeypatch):
    monkeypatch.setattr(unit, "CREATABLE_FORMAT", "<hh")
    before = _readers()
    refused = pytest.raises(dat_derive.DeriveError, match=r"changed a reader DEscape adapts for VER 7\.2-7\.6")
    with refused, dat_derive._old_layout_readers():
        pass
    assert _readers() == before


# --- the real data mods (dev only) -----------------------------------------


@pytest.mark.corpus
@pytest.mark.slow
def test_every_data_mod_here_parses_to_its_last_byte():
    from descape import asset_source, dat_cache, data_mods

    install = asset_source.get_de_install_path()
    if install is None:
        pytest.skip("no AoE2:DE install visible: set AOE2DE_INSTALL_PATH to one")
    mods = data_mods.discover()
    if not mods:
        pytest.skip("no data mods installed")
    for dat in [mod.dat for mod in mods] + [Path(install) / dat_cache.DAT_SUBPATH]:
        try:
            dat_derive._parse(dat)  # raises DeriveError unless it ends at the last byte
        except Exception as exc:  # noqa: BLE001 -- name the failing file
            pytest.fail(f"{dat}: {exc!r}")
