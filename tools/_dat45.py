"""Age of Empires: Definitive Edition's `VER 4.5` empires.dat: a full reader and the older pattern scan.

Stdlib only, so a frozen build can bundle it on its own. `parse(path)` inflates
the raw-deflate file and returns a `_dat57.DatFile`; `parse_bytes(inflated)`
takes the already inflated bytes. Both raise ValueError unless the parse ends
exactly at the file's last byte, every graphic and unit id matches its slot,
the civ count and spot units match the game and every graphic, sound, unit,
effect and terrain reference resolves (`dangling_references()`, less the
shipped file's `KNOWN_DANGLING`).

The record is `_dat37`'s 1997 one with DE strings (`60 0a`, u16 length, text)
in place of the fixed and length-prefixed names, and a few fields added. Each
record is `_dat37`'s class (and so `_dat57`'s, under genieutils-py's names),
or a subclass of it here carrying the added fields:

- `Sound45.total_probability` after the sound head; an item has no civilization
  or icon set (None).
- `Graphic45.first_frame`, an int16 between the file name and the SLP id: the
  frame a graphic starts at inside a file it shares (`Clump Grass 02`..`10`
  hold 1..9 in `n_all_clump_grass_<x#>`). `file_name` is the art template, with
  `<x#>` where the x1/x2/x4 scale goes.
- `Terrain45`: `is_water`, `hide_in_editor` and `string_id` are stored (two
  bytes and an int32 after `random`), then `blend_priority` and
  `blend_type` as two int16s (grass (50, 0), water (20, 1), beach (10, 2),
  desert (74, 3)). The record's border list has a slot per terrain, 96.
- A terrain restriction stores its pass graphics after its multipliers, as
  the 1999 game does, but the header holds one pointer list, not two.
- `Unit45.blood_unit_id` after `dead_unit_id` (the blood and building smoke
  objects, 448..451 and 482..484). Two bytes after `resource_gather_group`
  are zero in every record of the measured build and have no name; the
  self-check refuses a file where one is not.
- A unit's name is followed by `copy_id` and `base_id`; `Type50.base_armor` is
  an int16.
- A tech's name is a DE string at the end of `_dat37`'s record.

As in `_dat37`, `civs[0].units` (GAIA) is filled to the master list, tasks are
stored inline per unit and folded into `unit_headers`, `standing_graphic` is
`(graphic, -1)` and `Tech.required_techs` is padded to six. There is no tech
tree and no globals block.

Layout provenance (TASK-688, 2026-12-18): walked section by section on the
shipped file below, starting from `_dat37`'s layout; the unit head's added
fields were placed by comparing GAIA's own records (before the master-list
fill) with the install's own 1997 `empires_classic.dat`: of 332 shared ids,
`dead_unit_id` agrees on 299 and the eight flag bytes' six named ones on
331-332 each. The parse ends at the last byte with every id in its slot.

- Data/empires.dat (Steam app 1017900, build 12673858)
  sha256 4d0ac723cb029b9b3356ea006fb90fc1c353ea383db2ea4771ae3c3b5d6bd7e2 (deflated)

The pattern scan below (`units()`, `terrains()`) predates the reader and
stays for `gen_aoe1_ror_id_map.py` and as a cross-check: a 4.5 unit record
stores its debug name as a DE string followed by its own id as s16, and the
record starts 146 bytes plus 5 per damage graphic before the name: u8 type,
s16 id, u16 name string id, u16 creation string id, s16 class. A name whose
record start holds a known type and the same id is taken; each id keeps its
commonest header across the civs' copies (GAIA-only objects appear once).
Checked 2026-12-05 against the 1997 catalog: class agrees on 309 of the 316
shared ids, the rest being DE's own reclassing (heroes, birds).
"""

from __future__ import annotations

import collections
import re
import struct
import zlib
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import _dat37
import _dat57
from _dat57 import (
    UNIT_TYPE_AOE_TREES,
    UNIT_TYPE_BIRD,
    UNIT_TYPE_BUILDING,
    UNIT_TYPE_COMBATANT,
    UNIT_TYPE_CREATABLE,
    UNIT_TYPE_DEAD_FISH,
    UNIT_TYPE_FLAG,
    UNIT_TYPE_PROJECTILE,
    AttackOrArmor,
    Bird,
    Civ,
    DamageGraphic,
    DatFile,
    DeadFish,
    Effect,
    EffectCommand,
    Graphic,
    GraphicAngleSound,
    GraphicDelta,
    Projectile,
    ResearchLocation,
    ResearchResourceCost,
    ResourceStorage,
    Sound,
    SoundItem,
    Task,
    Tech,
    TechTree,
    Terrain,
    TerrainBlock,
    TileSize,
    Type50,
    Unit,
)

VERSION = "VER 4.5"
DAT = Path("Data/empires.dat")
STRINGS = Path("Data/Localization/en/strings.txt")

TILE_TYPE_COUNT = _dat57.TILE_TYPE_COUNT
TERRAIN_COUNT = 96
TERRAIN_BORDER_COUNT = _dat57.TERRAIN_BORDER_COUNT
TERRAIN_UNITS_SIZE = _dat57.TERRAIN_UNITS_SIZE
STORED_REQUIRED_TECHS = _dat37.STORED_REQUIRED_TECHS
REQUIRED_TECHS = _dat37.REQUIRED_TECHS
DE_STRING_TAG = 0x0A60

# Pinned by the self-check: GAIA plus Return of Rome's 16 civs.
CIV_COUNT = 17
# (internal name, type, class): the 1997 file's type and class for each id, and DE's internal name.
SPOT_UNITS = {
    11: ("Ballista", 70, 13),
    70: ("House", 80, 3),
    72: ("Wall_Small", 80, 27),
    117: ("Wall_Med", 80, 27),
    155: ("Wall_Large", 80, 27),
}

# The shipped file's dangling references, as in its 1997 file: the two rocket projectiles' dead unit slot is empty.
KNOWN_DANGLING = frozenset({("unit 249", "dead_unit_id", 202), ("unit 373", "dead_unit_id", 202)})

_s = _dat37._s
_U8, _U16, _I32 = _dat37._U8, _dat37._U16, _dat37._I32
_HEADER = _s("8sHH")
_SOUND = _s("hhHih")  # no civilization or icon set in an item; a total probability at the end
_SOUND_ITEM = _s("ih")
_GRAPHIC = _s("hiBBBhB4hHhBHHfffBhB")  # first_frame, then _dat37's record after its two names
_TERRAIN_HEAD = _s("BBBBihh")
_TERRAIN_BODY = _s(f"3i3B2BBBBhhffhhfBB{TILE_TYPE_COUNT * 3}h3h{TERRAIN_COUNT}h"
                   f"{TERRAIN_UNITS_SIZE}h{TERRAIN_UNITS_SIZE}h{TERRAIN_UNITS_SIZE}Bhh")
# _dat37's head without the name length, plus blood_unit_id and two unnamed bytes before selection_effect.
_UNIT_HEAD = _s("bhHHhhhhbhfbfffhhhbbhbhb2h2h2fbbhbhfbbbbbfbiii8bfff")
_ID_PAIR = _s("hh")
_BASE_ARMOR = _s("h")
_TECH = _s(f"{STORED_REQUIRED_TECHS}h" + "hhB" * 3 + "hhHHhhhhBiii")


@dataclass(slots=True)
class Sound45(Sound):
    total_probability: int = 0


@dataclass(slots=True)
class Graphic45(Graphic):
    first_frame: int = 0


@dataclass(slots=True)
class Terrain45(Terrain):
    is_water: int = 0
    hide_in_editor: int = 0
    string_id: int = -1


@dataclass(slots=True)
class Unit45(Unit):
    blood_unit_id: int = -1


class _Reader(_dat37._Reader):
    __slots__ = ()

    def take(self, st: struct.Struct) -> tuple:
        try:
            values = st.unpack_from(self.view, self.pos)
        except struct.error as exc:
            raise ValueError(f"{VERSION} .dat truncated at offset {self.pos}: {exc}") from None
        self.pos += st.size
        return values

    def fixed(self, size: int) -> str:
        if self.pos + size > len(self.data):
            raise ValueError(f"{VERSION} .dat truncated at offset {self.pos}: a {size}-byte string runs past the end")
        return super().fixed(size)

    def string(self) -> str:
        at = self.pos
        tag, length = self.take(_s("HH"))
        if tag != DE_STRING_TAG:
            raise ValueError(f"{VERSION} .dat: no DE string at offset {at} (tag {tag:#06x}), so a record is shifted")
        end = self.pos + length
        if end > len(self.data):
            raise ValueError(f"{VERSION} .dat truncated at offset {at}: a {length}-byte string runs past the end")
        text = self.data[self.pos:end].decode("latin-1")
        self.pos = end
        return text


def read_sound(r: _Reader) -> Sound45:
    sound_id, play_delay, count, cache_time, total = r.take(_SOUND)
    items = []
    for _ in range(count):
        name = r.string()
        resource_id, probability = r.take(_SOUND_ITEM)
        items.append(SoundItem(name, resource_id, probability, None, None))
    return Sound45(sound_id, play_delay, cache_time, items, total)


def read_graphic(r: _Reader) -> Graphic45:
    name, file_name = r.string(), r.string()
    v = r.take(_GRAPHIC)
    delta_count, angle_sounds_used, angle_count = v[11], v[13], v[15]
    deltas = [GraphicDelta(*r.take(_dat37._DELTA)) for _ in range(delta_count)]
    angle_sounds = ([GraphicAngleSound(*r.take(_dat37._ANGLE_SOUND)) for _ in range(angle_count)]
                    if angle_sounds_used else [])
    return Graphic45(name, file_name, v[1], v[2], v[3], v[4], v[5], v[6], v[7:11], v[12], angle_sounds_used, v[14],
                     angle_count, v[16], v[17], v[18], v[19], v[20], v[21], None, deltas, angle_sounds, v[0])


def read_terrain(r: _Reader) -> Terrain45:
    enabled, random, is_water, hide, string_id, blend_priority, blend_type = r.take(_TERRAIN_HEAD)
    name, texture = r.string(), r.string()
    v = r.take(_TERRAIN_BODY)
    i = 20 + 3 * TILE_TYPE_COUNT
    borders_end = i + 3 + TERRAIN_COUNT
    units_end = borders_end + TERRAIN_UNITS_SIZE
    density_end = units_end + TERRAIN_UNITS_SIZE
    centering_end = density_end + TERRAIN_UNITS_SIZE
    return Terrain45(
        enabled, random, name, texture, v[0], v[1], v[2], blend_priority, blend_type, v[3:6], v[6:8], v[8], v[9],
        v[10], v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19], _dat37._frames(v, 20, TILE_TYPE_COUNT),
        v[i], v[i + 1:i + 3], v[i + 3:borders_end], list(v[borders_end:units_end]), list(v[units_end:density_end]),
        list(v[density_end:centering_end]), v[centering_end], v[centering_end + 1], is_water, hide, string_id,
    )


def read_terrain_block(r: _Reader) -> TerrainBlock:
    head = r.take(_dat37._TERRAIN_BLOCK_HEAD)
    tile_sizes = [TileSize(*r.take(_dat37._TILE_SIZE)) for _ in range(TILE_TYPE_COUNT)]
    padding_ts = r.one(_s("h"))
    terrains = [read_terrain(r) for _ in range(TERRAIN_COUNT)]
    borders = [_dat37.read_terrain_border(r) for _ in range(TERRAIN_BORDER_COUNT)]
    t = r.take(_dat37._TERRAIN_BLOCK_TAIL)
    no_bounds = (None,) * 6
    return TerrainBlock(*head, tile_sizes, padding_ts, terrains, borders, t[0], *no_bounds, *t[1:20], t[20:21], t[21:])


def read_effect(r: _Reader) -> Effect:
    name = r.string()
    count = r.one(_U16)
    return Effect(name, [EffectCommand(*r.take(_dat37._EFFECT_COMMAND)) for _ in range(count)])


def read_unit(r: _Reader) -> tuple[Unit45, list[Task] | None, tuple[int, int]]:
    """The unit, its inline task list (None below type 40) and its two unnamed bytes."""
    v = r.take(_UNIT_HEAD)
    unit_type = v[0]
    storages = tuple(ResourceStorage(*r.take(_dat37._RESOURCE_STORAGE)) for _ in range(3))
    damage_graphics = [DamageGraphic(*r.take(_dat37._DAMAGE_GRAPHIC)) for _ in range(r.one(_U8))]
    selection_sound, dying_sound, old_attack_reaction, convert_terrain = r.take(_dat37._UNIT_SOUNDS)
    name = r.string()
    copy_id, base_id = r.take(_ID_PAIR)
    # v: type, id, dll name, dll creation, class, standing, dying, undead, undead mode, hit points, sight,
    # garrison, 3 collision, train sound, dead unit, blood unit, sort, built on, icon, hide, portrait, enabled,
    # 2 side terrain, 2 terrain, 2 clearance, hill .. multiple attribute (12), minimap colour, help, hotkey text,
    # hot key, recyclable, auto gather, doppelganger, gather group, 2 unnamed, selection effect, editor colour,
    # 3 outline.
    unit = Unit45(
        unit_type, v[1], v[2], v[3], v[4], (v[5], -1), v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14],
        v[15], None, v[16], v[18], v[19], v[20], v[21], v[22], v[23], None, v[24:26], v[26:28], v[28:30],
        *v[30:42], v[42], v[43], v[44], v[45], *v[46:50], None, None, None, None, None, None, v[52], v[53],
        *v[54:57], storages, damage_graphics, selection_sound, dying_sound, old_attack_reaction, convert_terrain,
        name, copy_id, base_id, blood_unit_id=v[17],
    )
    unnamed = (v[50], v[51])
    if unit_type == UNIT_TYPE_AOE_TREES or unit_type < UNIT_TYPE_FLAG:
        return unit, None, unnamed
    unit.speed = r.one(_dat37._FLOAT)
    tasks = None
    if unit_type >= UNIT_TYPE_DEAD_FISH:
        unit.dead_fish = DeadFish(*r.take(_dat37._DEAD_FISH), None, None, None, None, None)
    if unit_type >= UNIT_TYPE_BIRD:
        b = r.take(_dat37._BIRD)
        unit.bird = Bird(b[0], b[1], b[2], list(b[3:5]), *b[5:])
        tasks = [Task(*r.take(_dat37._TASK)) for _ in range(r.one(_U16))]
    if unit_type >= UNIT_TYPE_COMBATANT:
        unit.type_50 = read_type_50(r)
    if unit_type == UNIT_TYPE_PROJECTILE:
        unit.projectile = Projectile(*r.take(_dat37._PROJECTILE))
    if unit_type >= UNIT_TYPE_CREATABLE:
        unit.creatable = _dat37.read_creatable(r, unit.hot_key)
    if unit_type == UNIT_TYPE_BUILDING:
        unit.building = _dat37.read_building(r)
    return unit, tasks, unnamed


def read_type_50(r: _Reader) -> Type50:
    base_armor = r.one(_BASE_ARMOR)
    attacks = [AttackOrArmor(*r.take(_dat37._ATTACK)) for _ in range(r.one(_U16))]
    armours = [AttackOrArmor(*r.take(_dat37._ATTACK)) for _ in range(r.one(_U16))]
    t = r.take(_dat37._TYPE50_TAIL)
    return Type50(base_armor, attacks, armours, *t[:8], t[8:11], t[11], t[12], None, *t[13:])


def read_civ(r: _Reader) -> tuple[Civ, dict[int, list[Task]]]:
    player_type = r.one(_U8)
    name = r.string()
    resource_count, tech_tree_id = r.take(_s("Hh"))
    resources = list(r.array("f", resource_count))
    icon_set = r.one(_U8)
    pointers = r.array("i", r.one(_U16))
    units: list[Unit45 | None] = []
    tasks: dict[int, list[Task]] = {}
    for unit_id, pointer in enumerate(pointers):
        if not pointer:
            units.append(None)
            continue
        at = r.pos
        unit, unit_tasks, unnamed = read_unit(r)
        if unit.id != unit_id:
            raise ValueError(f"{VERSION} .dat: civ {name!r} slot {unit_id} holds unit {unit.id} (record at offset {at})")
        if any(unnamed):
            raise ValueError(f"{VERSION} .dat: unit {unit_id} of civ {name!r} has unmeasured bytes {unnamed} set")
        units.append(unit)
        if unit_tasks is not None:
            tasks[unit_id] = unit_tasks
    return Civ(player_type, name, tech_tree_id, None, resources, icon_set, units), tasks


def read_tech(r: _Reader) -> Tech:
    v = r.take(_TECH)
    n = STORED_REQUIRED_TECHS
    required = (*v[:n], *(-1,) * (REQUIRED_TECHS - n))
    costs = tuple(ResearchResourceCost(*v[i:i + 3]) for i in (n, n + 3, n + 6))
    (required_count, location, dll_name, dll_description, research_time, effect_id, tech_type, icon_id, button_id,
     dll_help, dll_tech_tree, hot_key) = v[n + 9:]
    name = r.string()
    return Tech(required, costs, required_count, None, None, dll_name, dll_description, effect_id, tech_type, icon_id,
                dll_help, dll_tech_tree, name, [ResearchLocation(location, research_time, button_id, hot_key)])


def dangling_references(dat: DatFile) -> set[tuple[str, str, int]]:
    """(owner, field, id) for every graphic, sound, unit, effect or terrain reference no record holds,
    `KNOWN_DANGLING` left out. -1 means none throughout."""
    graphics = {i for i, g in enumerate(dat.graphics) if g is not None}
    sounds = {s.id for s in dat.sounds}
    effects = set(range(len(dat.effects)))
    bad: set[tuple[str, str, int]] = set()

    def ref(owner: str, field: str, target: int | None, pool: set[int]) -> None:
        if target is not None and target >= 0 and target not in pool and (owner, field, target) not in KNOWN_DANGLING:
            bad.add((owner, field, target))

    for graphic_id in graphics:
        graphic = dat.graphics[graphic_id]
        ref(f"graphic {graphic_id}", "sound_id", graphic.sound_id, sounds)
        for delta in graphic.deltas:
            ref(f"graphic {graphic_id}", "deltas", delta.graphic_id, graphics)
    for civ in dat.civs:
        units = {i for i, u in enumerate(civ.units) if u is not None}
        for unit in civ.units:
            if unit is None:
                continue
            owner = f"unit {unit.id}"
            for field, target in (("standing_graphic", unit.standing_graphic[0]), ("dying_graphic", unit.dying_graphic),
                                  ("undead_graphic", unit.undead_graphic)):
                ref(owner, field, target, graphics)
            ref(owner, "dead_unit_id", unit.dead_unit_id, units)
            ref(owner, "blood_unit_id", unit.blood_unit_id, units)
            ref(owner, "train_sound", unit.train_sound, sounds)
            for damage in unit.damage_graphics:
                ref(owner, "damage_graphics", damage.graphic_id, graphics)
            if unit.dead_fish is not None:
                ref(owner, "walking_graphic", unit.dead_fish.walking_graphic, graphics)
                ref(owner, "running_graphic", unit.dead_fish.running_graphic, graphics)
            if unit.type_50 is not None:
                ref(owner, "projectile_unit_id", unit.type_50.projectile_unit_id, units)
                ref(owner, "attack_graphic", unit.type_50.attack_graphic, graphics)
            if unit.creatable is not None:
                ref(owner, "train_locations", unit.creatable.train_locations[0].unit_id, units)
            if unit.building is not None:
                ref(owner, "construction_graphic_id", unit.building.construction_graphic_id, graphics)
    master = {i for i, u in enumerate(dat.civs[0].units) if u is not None} if dat.civs else set()
    for terrain_id, terrain in enumerate(dat.terrain_block.terrains):
        for unit_id in terrain.terrain_unit_id[:terrain.number_of_terrain_units_used]:
            ref(f"terrain {terrain_id}", "terrain_unit_id", unit_id, master)
    for tech_id, tech in enumerate(dat.techs):
        ref(f"tech {tech_id}", "effect_id", tech.effect_id, effects)
        ref(f"tech {tech_id}", "research_locations", tech.research_locations[0].location_id, master)
    return bad


def parse_bytes(inflated: bytes, *, references: bool = True) -> DatFile:
    """Parse an inflated `VER 4.5` .dat, raising ValueError on any layout or self-check failure.
    `references=False` skips `dangling_references()`, for a packed test file whose ids point nowhere."""
    r = _Reader(bytes(inflated))
    raw_version, restriction_count, terrains_used_1 = r.take(_HEADER)
    version = _dat37._text(raw_version)
    if version != VERSION:
        raise ValueError(f"not a {VERSION} .dat: the header says {version!r}")
    float_ptrs = list(r.array("i", restriction_count))
    restrictions = [_dat57.read_terrain_restriction(r, terrains_used_1) for _ in range(restriction_count)]
    player_colours = []
    for _ in range(r.one(_U16)):
        name, *rest = r.take(_dat37._PLAYER_COLOUR)
        player_colours.append(_dat37.PlayerColour37(_dat37._text(name), *rest))
    sounds = [read_sound(r) for _ in range(r.one(_U16))]
    graphic_pointers = r.array("i", r.one(_U16))
    graphics = [read_graphic(r) if pointer else None for pointer in graphic_pointers]
    for graphic_id, graphic in enumerate(graphics):
        if graphic is not None and graphic.id != graphic_id:
            raise ValueError(f"{VERSION} .dat: graphic slot {graphic_id} holds graphic {graphic.id}")
    terrain_block = read_terrain_block(r)
    random_maps = _dat37.read_random_maps(r)
    effects = [read_effect(r) for _ in range(r.one(_I32))]
    civs, civ_tasks = [], []
    for _ in range(r.one(_U16)):
        civ, tasks = read_civ(r)
        civs.append(civ)
        civ_tasks.append(tasks)
    techs = [read_tech(r) for _ in range(r.one(_U16))]
    _dat37._fill_master_units(civs)
    if r.pos != len(r.data):
        raise ValueError(f"{VERSION} .dat parse ended at offset {r.pos} of {len(r.data)}: "
                         f"{len(r.data) - r.pos} trailing bytes, so some record width is wrong")
    dat = DatFile(version, float_ptrs, [], restrictions, player_colours, sounds, graphics, terrain_block, random_maps,
                  effects, _dat37._unit_headers(civs, civ_tasks), civs, techs, None, None, None, None, None, None, None,
                  TechTree(0, [], [], [], []), terrains_used_1, "aoede")
    _self_check(dat, civ_tasks)
    if references and (bad := dangling_references(dat)):
        raise ValueError(f"{VERSION} .dat: {len(bad)} dangling reference(s), e.g. {sorted(bad)[:5]}")
    return dat


def _self_check(dat: DatFile, civ_tasks: list[dict[int, list[Task]]]) -> None:
    if len(dat.civs) != CIV_COUNT:
        raise ValueError(f"expected {CIV_COUNT} civs (GAIA included) in an Age of Empires: Definitive Edition .dat, "
                         f"found {len(dat.civs)}")
    units = dat.civs[0].units
    for unit_id, expected in SPOT_UNITS.items():
        unit = units[unit_id] if len(units) > unit_id else None
        found = None if unit is None else (unit.name, unit.type, unit.class_)
        if found != expected:
            raise ValueError(f"expected unit {unit_id} to be {expected!r} in an Age of Empires: Definitive Edition "
                             f".dat, found {found!r}")
    for header_id, header in enumerate(dat.unit_headers):
        if any(tasks.get(header_id, header.task_list) != header.task_list for tasks in civ_tasks):
            raise ValueError(f"unit {header_id}'s tasks differ between civs, so unit_headers cannot stand for them")


def parse(path: str | PathLike[str], *, references: bool = True) -> DatFile:
    """Inflate and parse a `VER 4.5` .dat file (`references` as in `parse_bytes()`)."""
    raw = Path(path).read_bytes()
    try:
        inflated = zlib.decompress(raw, -15)
    except zlib.error as exc:
        raise ValueError(f"{path}: not a raw-deflated .dat ({exc})") from None
    return parse_bytes(inflated, references=references)


_MAGIC = VERSION.encode()
_NAME_OFFSET = 146
_TYPES = frozenset({10, 20, 25, 30, 40, 50, 60, 70, 80, 90})
_STRING_LINE = re.compile(r'(\d+),\s*"(.*)"\s*$')
# A terrain record's fixed bytes between its texture string and the next record's name.
_TERRAIN_GAP = 520
# AoE:DE places terrain ids up to 37 (Forest Oasis).
_MIN_TERRAINS = 38


def units(dat_path: Path) -> dict[int, dict]:
    """id -> {"type", "class", "string_id", "code"} for every unit record found by the scan."""
    data = zlib.decompress(Path(dat_path).read_bytes(), -15)
    if not data.startswith(_MAGIC):
        raise ValueError(f"{dat_path} is not a {VERSION} dat (starts {data[:8]!r})")
    found: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for match in re.finditer(rb"\x60\x0a", data):
        name_at = match.start()
        start = name_at - _NAME_OFFSET
        if start < 0 or name_at + 4 > len(data):
            continue
        (length,) = struct.unpack_from("<H", data, name_at + 2)
        end = name_at + 4 + length
        if not 0 < length < 200 or end + 2 > len(data) or data[start] not in _TYPES:
            continue
        (uid,) = struct.unpack_from("<h", data, start + 1)
        if uid < 0 or struct.unpack_from("<h", data, end)[0] != uid:
            continue
        sid, _creation, cls = struct.unpack_from("<HHh", data, start + 3)
        found[uid][(data[start], cls, sid, data[name_at + 4 : end].decode("latin-1"))] += 1
    out = {}
    for uid, headers in found.items():
        unit_type, cls, sid, code = headers.most_common(1)[0][0]
        out[uid] = {"type": unit_type, "class": cls, "string_id": sid, "code": code}
    return out


def _de_string(data: bytes, at: int) -> tuple[str, int] | None:
    """The DE string (`60 0a`, u16 length, text) at `at` and the offset past it, else None."""
    if data[at : at + 2] != b"\x60\x0a" or at + 4 > len(data):
        return None
    (length,) = struct.unpack_from("<H", data, at + 2)
    end = at + 4 + length
    return (data[at + 4 : end].decode("latin-1"), end) if end <= len(data) else None


def terrains(dat_path: Path) -> list[str]:
    """Terrain names by id, by scan. A 4.5 terrain record holds its name and texture as two
    adjacent DE strings, and the next record's name follows the texture by
    _TERRAIN_GAP bytes; the longest such chain is the terrain table (96 records,
    the unused ones unnamed). Names are stripped (the classic ones are space-padded)."""
    data = zlib.decompress(Path(dat_path).read_bytes(), -15)
    if not data.startswith(_MAGIC):
        raise ValueError(f"{dat_path} is not a {VERSION} dat (starts {data[:8]!r})")
    best: list[str] = []
    seen: set[int] = set()
    for match in re.finditer(rb"\x60\x0a", data):
        at, chain = match.start(), []
        while at not in seen and (name := _de_string(data, at)) and (texture := _de_string(data, name[1])):
            seen.add(at)
            chain.append(name[0].strip())
            at = texture[1] + _TERRAIN_GAP
        if len(chain) > len(best):
            best = chain
    if len(best) < _MIN_TERRAINS:
        raise ValueError(f"{dat_path}: no terrain table found (longest chain {len(best)})")
    return best


def strings(path: Path) -> dict[int, str]:
    """AoE:DE's `id,"text"` strings file."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = _STRING_LINE.match(line)
        if match:
            out[int(match.group(1))] = match.group(2)
    return out
