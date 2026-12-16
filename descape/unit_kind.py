"""Which unit_consts are walls (and gates), which are passable eye candy, which
are obstacles, which are invisible, and which are buildings -- the five const
sets behind the Filters popup's Show Walls / Show Eye Candy / Show Obstacles /
Show Invisible Objects / Show Buildings.

Filtering these exists for the same reason show_trees does: scale. Measured
2026-09-20 across the 20-file examples/ corpus, the 18 files that carry units
at all hold 99-2004 wall placements and 224-3093 eye-candy placements each, on
top of the trees show_trees already handles. Walls hide what is behind and
inside them; eye candy covers the tiles underneath it. (The GH #65 plan quotes
narrower ranges, 95-1929 and 1030-3093; those were measured over a subset.)

Both sets are DERIVED at load time from the two committed tables
(object_catalog.json's .dat `class`/`type`, unit_graphic_map.json's
`angle_count`) rather than transcribed, so they cannot drift from the .dat.
Stdlib only, no library import and no configured install, the same shape
unit_rotation.py and gate_orientation.py use for the same reason: the default
test tier covers it, and unit_filter.py stays a leaf module (view_layers.py:6-8
records why that matters).

Deliberately NOT importing unit_sprites, which pulls numpy, asset_source and
sld_decoder and would take unit_filter.py off the leaf list. The wall
frozenset it already holds as _ROTATION_VARIANT_CONSTS (9 walls; 8 in Return
of Rome, `_ROR_ROTATION_VARIANT_CONSTS`) is re-derived here
rather than copied; tests/test_unit_kind.py pins the two against each other.

## wall_consts(): 105 consts in AoE2, 9 walls plus 96 gates

Raw `class == 27` is the wrong basis, and docs/WRITE_RULES.md says so ("excluded by
const set, never by `unit.class_`"). Class 27 holds 39 consts and 30 of them
are invisible scaffolding: Empty building x5, Sheep annex1/2, Empty TC annex,
Mole annex 1-4, Thin blocker spawner A/B, Gaia transition building, Relic
building, Empty Castle Annex and the rest. Adding `angle_count == 5` -- the five stored SHAPES that make a wall
a wall, per AGENTS.md's own hard rule -- narrows it to exactly 72 WALL,
117 WALL2, 119 WALL4, 155 WALL3, 231 Aqueduct, 370 CWAL, 788 SWAL, 1062 FENCE,
2678 WALL5. 208 TWAL is class 27 with no unit_graphic_map.json entry at all
and zero corpus placements; it stays out. Corpus: the derived set covers 8193
of the 8204 class-27 placements (99.87%), dropping only Empty TC annex (10) and
Mole under construction (1), neither of which is a wall.

Gates are in, so a hidden wall line isn't left with gate-shaped lumps in it.

Age of Empires stores its walls (72, 117, 155) at 3 shapes, so the shape count
is per game (`_WALL_ANGLE_COUNT_BY_GAME`). Its set here holds them while
unit_sprites' wall family stays empty: Show Walls and wall opacity reach them,
the 5-shape neighbour drawing and Top-down Flat's wall art never do. So under
Age of Empires the equality below does not hold: its connector set is empty.

**This set equals unit_sprites.wall_connector_consts(), with no divergence.**
Aqueduct (231) used to be the one member beyond it, while its connector
membership was an open decision. On 2026-09-26 (GH #110) the user decided to
treat Aqueduct as a full wall, so it joined the connector set and the delta is
now empty. test_unit_kind.py pins that equality in both directions.

## eye_candy_consts(): 389 consts

`type == 10` is the .dat's own EyeCandy object type, 569 consts. Subtracted:

- terrain_palette.TREE_UNIT_IDS (56). show_trees owns those.
- _RESOURCE_CLASSES: ocean/deep-sea/shore fish, berry bush, stone mine, gold
  mine, ore mine, salvage pile, resource pile, and DE's class 63 holding
  Oysters/Whale. Corpus placements this drops: GOLDM 1098, STONM 560,
  FORAG 426. These are what the user is looking *for*, the same reasoning that
  split show_trees off show_gaia.
- class 34, the 96 cliff consts (all of them type 10), owned by the cliff
  tooling.

Class 30 (Flag) is not excluded. Its only type-10 members are FLARE (112) and
FLR_R (201). FLARE and the class-11 flare family (274/332/697/1689/1785) stand
on the .dat's BLANK graphic, so they are invisible_consts() and subtracted from
here like blockers; FLR_R has its own graphic and stays eye candy. The real
flags (1150/1151/1307 and the rest) are type 20 and never in the set at all.

Owner-independent, like show_trees: eye candy is usually GAIA but a real player
can own it, and an eye-candy object is eye candy either way.

Not to be confused with the Terrain brush's "Eye candy" checkbox
(viewer_toolbar.py's paint_eye_candy_check, default in Settings > Tools), which is a
different question over a different set -- which doodads a terrain stroke
PLACES, versus which consts a filter HIDES.

Blockers are also type 10, and they are subtracted too: they belong to
invisible_consts() below, so the two sets stay disjoint (GH #53, by decision
2026-09-21). The consts that moved: BLOCKER 1776, Blocker 1x3 2423, Blocker
3x1 2424, plus the hidden-in-editor Terrain blocker 1613, Thin blocker 2435,
Buildable Blocker 1x3/3x1 2429/2430 and OLD-FISH3 260.

eye_candy_consts() is the umbrella: player_stats still counts all of it as
"Eye candy". The Filters popup splits it into the two disjoint sets below.

## obstacle_consts() / passable_eye_candy_consts(): 131 / 258 (GH #149)

Source: the .dat's `unit.obstruction_type`, committed as object_catalog.json's
`obstruction` key (omitted when 0). The 389 eye-candy consts by
obstruction_type, measured 2026-10-07:

| type | consts | what | corpus placements |
|---|---|---|---|
| 0 | 258 | grass, plants, stumps, rubble, skeletons, barrels, rugs, signs | 15,722 |
| 2 | 70 | ROCKX/ROCKF*/ROCKJ1, ruins, pagodas, burned buildings, Theatre | 1,933 |
| 3 | 44 | statues, LUMBER/GOODS/QUARRY piles, LOOT, Stonehenge, stalls | 180 |
| 10 | 11 | MNTN1-11 mountains | 133 |
| 4 | 6 | "Rock ... Hover" variants | 3 (old-allies only) |

Cross-checks: trees are all 2 or 3, buildings mostly 2, type-70 units 5,
cliffs 2. So 0 is the passable value. **Rule: obstacle_consts() is the
eye_candy_consts() members with a non-zero obstruction_type**; the rest are
passable_eye_candy_consts().

Two calls go beyond the measurement and are pending an in-game check (the
GH #149 collision probe, not yet run):

- The six Hover rocks (type 4) are obstacles. Type 4 is also on Thin blocker
  spawners and Mole annexes, which block.
- BARRELS/RUGS/SIGN/CRATR have obstruction 0 but a 0.2-0.5 `collision_size`.
  They stay passable: obstruction_type, not collision_size, is the gate.

A mismatch there moves that const across the rule with an explicit exception
list here, not a change of basis.

**Footprints (TASK-134):** wall_run.blocked_tiles() blocks an obstacle's
whole footprint, tile_span(). 44 of the 131 are wider than 1x1 through
terrain_palette.DOODAD_TILE_SPANS (gen_unit_render_data.py's "doodad_spans",
a class-14 collision_size rule): 6x6 mountains, the 5x5 Theatre and
Stonehenge, the 4x4 CastleRuins and MRKT, 3x3 and 2x2 ruins, rock formations
and burned buildings. The other two doodads with a span, PandaRock 2082 and
HowlerMonkey 2585, are type 20 and not obstacles. The rest stay 1x1.
terrain_palette.STATIC_TILE_SPANS (TASK-277, "static_spans", an outline_size
rule for types 10/20/30 outside classes 5, 14 and 34) sizes 13 more. The four
shipwrecks, TREBU_D and the four invisible flares are not passable eye candy,
so a wall run is refused on their whole footprint too. FLR_R 201 and the three
rubbles are passable eye candy and block nothing.

## invisible_consts(): no .dat standing graphic, 116 consts

object_catalog.json carries `no_graphic: true` on exactly these (GH #53):
`standing_graphic[0]` is -1 or the .dat's `BLANK` graphic, which has no art
file, or NESSIE 1973's art-less `Nessie (Invisible)` graphic
(tools/gen_object_catalog.py). The 2026-09-22 game patch moved 20 of these
consts (Empty TC annex and the other class-27 scaffolding) from -1 to BLANK,
and on 2026-09-26 the user decided BLANK counts as no graphic everywhere,
flares included. The
game's own "Erase Invisible Objects" is engine-side, with no data file listing
its members, so the set is derived from the .dat instead.

The basis is "the .dat has no standing graphic", NOT "missing from
unit_graphic_map.json". Absence from the map also catches objects that have
real art in the game but no map entry yet: FARM 50 (242 corpus placements).
That is an art gap, not an invisible object, and it is not in this set. (The
butterflies were one until GH #20 drew them from their particle atlas, Smoke
and the Flames until GH #256 did the same, and the waterfalls until GH #330.)

Members that are not hidden in the editor: Invisible Object A-E (1291, 2551,
2553, 2555, 2563, class 38), Map Revealer / Medium / Giant (837, 1774, 1775,
class 30), BLOCKER 1776 and Blocker 1x3/3x1 2423/2424 (class 14), the flares
FLARE2 274 and FLARE5 1689/1785, NESSIE 1973 (class 11), and OLD-ACADEMY 0 /
OLD_EXPLORER 127. The rest are hidden-in-editor scaffolding, e.g. class 27's Empty TC annex 890, and stay in: if a file places one it still
draws as a box and is still invisible in the game. Corpus placements (21 files,
measured 2026-09-26): REVEAL 837 459 across 8 files, FLARE4 697 230 (all in
R4_LeLoi_4), 1774 50, 1775 3, BLOCKER 1776 36, Invisible Object A 25 across
10 files, Blocker 3x1 21, Blocker 1x3 16, Empty TC annex 10.

Decisions made with the user: Map Revealers are in, and blockers move out of
eye candy (above). Owner-blind like the other const gates: Invisible Object A
exists to be player-owned ("keeps player alive").

## building_consts(): 375 consts (GH #120)

The basis is terrain_palette.BUILDING_TILE_SPANS (491 consts), the same rule
player_stats, unit_pick.footprint_entries() and render._unit_color already use
for "is a building", not BuildingInfo's 235. Three subtractions:

- wall_consts() (105, a strict subset of BUILDING_TILE_SPANS). Show Walls
  owns those.
- .dat classes 51 and 54, the mobile packed/unpacked siege (10 consts:
  TREBU 42/1690, PTREB 331/1691, PMANG 479, TOWN_CENTER_PACKED 444 and the
  campaign HBNB/HGOS 682/683/729/730; 32 corpus placements). The .dat types
  them as buildings, but a trebuchet is a unit to the person looking at the
  map, so it stays visible (decided with the user 2026-09-26).
- class 39, which after walls leaves only 1192 GTAC2: a hidden, graphic-less
  duplicate gate code gate_orientation drops on purpose. Subtracting the class
  keeps Show Buildings off everything gate-like; 1192 ends up under neither
  toggle, which is fine with no graphic and no corpus placements.

Measured 2026-09-26 after the .dat regeneration, by .dat class: 215 class 3
(ordinary buildings), 102 class 14, 30 class 27 scaffolding (Empty TC annex and the like), 11 towers
(class 52), 9 farms (class 49), 6 dead-building remnants (class 11), 2 class 1
(KOH-FLAG, RCHURCH). 5,191 corpus placements across the 21 examples/
files, from 0 (blank_map) to 1,113 (Dos Pilas).

46 consts overlap invisible_consts() (Empty TC annex 890 and others). That
overlap is allowed: UnitFilter ANDs its gates, so either toggle hides them,
and the walls / eye-candy / invisible disjointness is not extended to this
set. Nor is it one of player_stats' four partition buckets, so the partition
invariant is untouched.

Deliberately NOT GH #5's Buildings count (player_stats), which is raw
BUILDING_TILE_SPANS membership with walls as a sub-count: net of walls, the two
differ by exactly the 10 mobile-siege consts plus 1192. GH #143's "exclude
buildings" should reuse this set.

## gaia_only_consts(): resources, trees, the Gunpowder Keg and wild animals (TASK-288, GH #32)

The consts a new placement (Place Unit, Scatter) always gives to GAIA,
whatever the owner combo says, and that no owner change gives to a player
(owner_refused(), GH #32). Basis: _RESOURCE_CLASSES minus 40/41 (the
hidden type-70 PILE*/P* piles, which the corpus never places and which carry
no resource), plus terrain_palette.TREE_UNIT_IDS. Measured 2026-10-11 over the 21-file
examples/ corpus: all 4,099 placements of the resource classes (fish
53/450-458, FORAG 59, GOLDM 66, FISHS 69, STONM 102) and all 117,582 tree
placements are GAIA. The rule is by class, not "all type 10": player-owned
eye candy does exist (FLARE4 697 x230, rubble 863/864/865/144/1497, STATUE
1279, IMPALED 1315), so those stay out.

Plus _GAIA_ONLY_EXTRA_CONSTS, named rather than derived from a class: the
Gunpowder Keg 2607 (GH #208), which the official editor drops when it is set
to a player (the PR #223 contributor's in-game check). The corpus agrees: all
20 keg placements, in 2 of the 21 files, are GAIA (measured 2026-10-15). And
Ruins TERRX 345 (type 80), which the 1.59 editor deleted when it saved the
test map with one owned by Player 1; all 7 corpus placements are GAIA.

AoE2 follows its editor too (GH #32), with the same rule shape as Return of
Rome below. Measured 2026-10-21/22 from the 1.59 editor's lists for Player 1
against GAIA's:

- Units: the 358 Player 1 names all match the catalog, and every unhidden
  non-hero Units object of classes 9, 10, 11 and 65 (prey, predators, birds,
  foxes, Butterflies, Seagulls, Stormy Dog) is missing from it, except
  _AOE2_PLAYER_UNIT_EXCEPTIONS: Moveable Map Revealer A 0 and B 127, Furious
  the Monkey Boy 860 and Hint Object 2238. The one GAIA-only Units object
  outside those classes is Dummy Target 1956 (class 38,
  _AOE2_GAIA_ONLY_EXTRA_UNITS). CUMAN DISABLED 1261 is in neither list, so
  object_catalog lists it as editor-hidden. Hidden Outlaw 158 stays out: it
  is in neither list and the corpus has it player-owned. Ornlu the Wolf 707
  is a hero, and livestock (class 58) is listed for players.
- Other: the Player 1 tab lists 77 of the catalog's 366 unhidden Others
  plus Invisible Spawner A-J, which the .dat hides and object_catalog now
  lists like the keg (_AOE2_PLAYER_OTHERS holds all 87). The other 289 are
  exactly the unhidden eye-candy types and relics outside that list, plus
  the keg; amphorae, rocks, plants, ruins and Relic 285 among them.
- Buildings: not read from the editor's lists (user decision). Measured
  instead by the 1.59 editor's save of the test map (2026-10-17): 245 of its
  246 unhidden type 80 consts survived owned by a player, and the one lost
  was Ruins 345, now in _GAIA_ONLY_EXTRA_CONSTS.

Hidden objects are outside the rule, so the corpus's player-owned FLARE4 697
and RUBL2 144 stay ownable. Corpus check (2026-10-22, 3 AoE2 files outside
examples/, which was not on hand): every placement of the set is GAIA.

Under Return of Rome (GH #67) the rule is the RoR editor's: everything its
lists show only with GAIA selected. Measured 2026-10-17 from the in-game lists
for a player against GAIA's: the Units tab drops non-hero classes 9, 10, 11
and 65 (prey, predators, birds, foxes) and Discovery 16, and the Other tab
keeps only _ROR_PLAYER_OTHERS. The 8 RoR sample files agree: none of their
432 class 9/10/11 placements is player-owned, and of the Other tab only
Granary 1089 is. Heroes stay player-ownable (Ornlu the Wolf is class 10).

## fish_consts(): .dat classes 5, 31, 33 and 63, 17 consts (TASK-499)

The rule player_stats' Fish count has always used, moved here so the count
and View > Layers > Fish Outlines read one set and cannot disagree. Measured
2026-10-29, the same 17 consts in the AoE2 and Return of Rome catalogs:

- class 5 (ocean fish), 14: FISHX 53, DOLP3 61, DOLP1/2/3/5 450-452 and 454
  (there is no 453), FISH1-5 455-459, WHAL1/2 460/461.
- class 33 (shore fish), 2: FISHS 69 and TURTLES 1141 (Box Turtles).
- class 63, 2: Oysters 2170 and WHALE 2625.
- class 31 (deep-sea fish) has no member; it stays in the rule for data mods.

Spans come from terrain_palette.FISH_TILE_SPANS: 2x2 for every class-5
member, 3x3 for WHALE 2625, 1x1 for the shore fish and Oysters.

Left out by the rule, correctly: Turtle Ship 831/832 (class 22, a warship),
Beached Whale 2457 (class 14, a doodad), OLD-FISH3 260 (class 11, hidden) and
Sharkatzor 1222 (class 13). A data mod could put a non-fish in one of the four
classes; accepted, as the Fish count always did.

## Two documented non-changes

- render.wall_variant_rotation_overrides is built over ALL units ignoring the
  filter (documented at its own definition), so a hidden wall still shapes its
  visible neighbours' connectors. That is correct: the stored shape is a
  property of the file, not of what is on screen. Do not "fix" it to honour
  these gates.
- No clear_caches() here, unlike object_catalog.py's name resolution: neither
  set touches a configured install, so nothing they read can change at runtime.
"""

from __future__ import annotations

import json
from pathlib import Path

from descape import game_dataset, games, gate_orientation
from descape.terrain_palette import BUILDING_TILE_SPANS, RESOURCE_COLORS, TREE_UNIT_IDS

_CATALOG_PATH = Path(__file__).resolve().parent / "object_catalog.json"
_GRAPHIC_MAP_PATH = Path(__file__).resolve().parent / "unit_graphic_map.json"

# object_catalog.json's `objects[<const>]["class"]` -- the .dat's unit.class_.
_WALL_CLASS = 27
_CLIFF_CLASS = 34
_DECORATION_CLASS = 14
# Gate class; after wall_consts() only 1192 GTAC2 is left in it (building_consts()).
_GATE_CLASS = 39
# Packed/unpacked mobile siege (trebuchets, packed TC): .dat buildings that stay units here.
_MOBILE_SIEGE_CLASSES = frozenset({51, 54})

# The stored SHAPES that make a wall a wall, per AGENTS.md's hard rule: five, or Age of Empires'
# three (72, 117, 155, measured from descape/aoe1/'s tables 2026-12-02; TASK-515.07).
_WALL_ANGLE_COUNT = 5
_WALL_ANGLE_COUNT_BY_GAME = games.PerGame(
    "unit_kind: the stored shape count of a class-27 wall",
    {"aoe2": _WALL_ANGLE_COUNT, "ror": _WALL_ANGLE_COUNT, "aoe1": 3, "aoc": _WALL_ANGLE_COUNT, "hd": _WALL_ANGLE_COUNT},
)

# object_catalog.json's `objects[<const>]["type"]` -- the .dat's unit.type.
_EYE_CANDY_TYPE = 10

# Ocean / deep-sea / shore fish, berry bush, stone mine, gold mine, ore mine,
# salvage pile, resource pile, and DE's class 63 (Oysters/Whale).
_RESOURCE_CLASSES = frozenset({5, 7, 8, 31, 32, 33, 40, 41, 48, 63})
# Minus 40/41, the hidden PILE*/P* piles: never placed in the corpus, no resource.
_GAIA_ONLY_CLASSES = _RESOURCE_CLASSES - {40, 41}
# Ruins TERRX 345 and the Gunpowder Keg 2607: the official editor drops them when a player owns
# them (the 1.59 resave; GH #208's in-game check).
_GAIA_ONLY_EXTRA_CONSTS = frozenset({345, 2607})
# Non-hero Units classes both editors list for GAIA only (GH #67 RoR, GH #32 AoE2): prey, predators, birds, foxes.
_GAIA_ONLY_UNIT_CLASSES = frozenset({9, 10, 11, 65})
# GH #32, AoE2: the Units ids in those classes its editor lists for a player too (Moveable Map
# Revealer A and B, Furious the Monkey Boy, Hint Object), and the one outside them it lists
# for GAIA only (Dummy Target, class 38).
_AOE2_PLAYER_UNIT_EXCEPTIONS = frozenset({0, 127, 860, 2238})
_AOE2_GAIA_ONLY_EXTRA_UNITS = frozenset({1956})
# GH #32, AoE2's Other tab for a player, the only Others a player may own: flags and banners,
# flares, Granary, map revealers, rubble, shipwrecks, Smoke, statues and stelae, targets, torches,
# and Invisible Spawner A-J (2616-2621, 2645-2648; hidden in the .dat, listed by object_catalog).
_AOE2_PLAYER_OTHERS = frozenset({
    2616, 2617, 2618, 2619, 2620, 2621, 2645, 2646, 2647, 2648,
    274, 304, 499, 600, 601, 602, 603, 604, 720, 721, 722, 837, 851, 863, 864, 865, 1089, 1092,
    1093, 1094, 1150, 1151, 1152, 1153, 1270, 1279, 1282, 1283, 1284, 1285, 1307, 1308, 1315,
    1376, 1497, 1498, 1564, 1565, 1689, 1774, 1775, 1785, 1836, 1943, 1986, 2010, 2011, 2012,
    2013, 2014, 2015, 2253, 2254, 2255, 2256, 2257, 2258, 2259, 2260, 2261, 2352, 2353, 2354,
    2355, 2456, 2498, 2499, 2500, 2513, 2520, 2576, 2601, 2602, 2603, 2604, 2605, 2749,
})
# GH #67, Return of Rome: the extra Units ids it treats as GAIA-only (Discovery) or not
# (Moveable Map Revealer A, Furious the Monkey Boy).
_ROR_GAIA_ONLY_EXTRA_CONSTS = frozenset({16})
_ROR_PLAYER_UNIT_EXCEPTIONS = frozenset({0, 860})
# Its Other tab for a player, the only Others a player may own: flags, flares, Granary,
# map revealers, Paper Lantern, rubble, Smoke, targets, torches and Invisible Spawner A-J.
_ROR_PLAYER_OTHERS = frozenset({
    274, 304, 499, 600, 601, 837, 851, 863, 864, 865, 1089, 1285, 1308, 1376, 1497, 1498,
    1564, 1565, 1689, 1774, 1775, 1785, 1986, 2576,
    2616, 2617, 2618, 2619, 2620, 2621, 2645, 2646, 2647, 2648,
})
_EYE_CANDY_TYPES = frozenset({10, 20, 30})
# unit_filter.GAIA_PLAYER_ID, repeated so this module stays a leaf (test pins the two).
_GAIA_PLAYER_ID = 0


@game_dataset.cache(maxsize=1)
def _objects() -> dict[int, dict]:
    """unit_const -> its committed catalog entry, keyed by int."""
    data = json.loads(game_dataset.table_path(_CATALOG_PATH).read_text())["objects"]
    return {int(const): entry for const, entry in data.items()}


def dat_type(unit_const: int) -> int | None:
    """The const's .dat `unit.type` in the active catalog, None for a const it lacks."""
    entry = _objects().get(unit_const)
    return None if entry is None else entry.get("type")


@game_dataset.cache(maxsize=1)
def _angle_counts() -> dict[int, int]:
    """unit_const -> its standing graphic's angle_count. Same table
    unit_sprites.graphic_map() reads, loaded independently to keep this module
    free of that one's install-dependent imports (unit_rotation.py:78 reads it
    the same way, for the same reason)."""
    data = json.loads(game_dataset.table_path(_GRAPHIC_MAP_PATH).read_text())["graphics"]
    return {int(const): int(entry["angle_count"]) for const, entry in data.items()}


@game_dataset.cache(maxsize=1)
def wall_consts() -> frozenset[int]:
    """Every const Show Walls hides: real walls plus all four orientations of
    every gate. See the module docstring for why class 27 alone is not it."""
    angle_counts, shapes = _angle_counts(), _WALL_ANGLE_COUNT_BY_GAME.active()
    walls = {
        const
        for const, entry in _objects().items()
        if entry.get("class") == _WALL_CLASS and angle_counts.get(const) == shapes
    }
    gates = {const for group in gate_orientation.groups().values() for const in group}
    return frozenset(walls | gates)


@game_dataset.cache(maxsize=1)
def invisible_consts() -> frozenset[int]:
    """Every const Show Invisible Objects hides: the .dat gives it no standing
    graphic. See the module docstring for why that and not "no map entry"."""
    return frozenset(const for const, entry in _objects().items() if entry.get("no_graphic"))


# .dat class -> descape/editor_markers.py category (GH #53 Part B); any other invisible const is "other".
_INVISIBLE_CATEGORY_BY_CLASS = {38: "invisible", 30: "revealer", 14: "blocker"}


def invisible_category(unit_const: int) -> str | None:
    """Which editor-only marker an invisible_consts() member draws as, or None
    for any const outside that set."""
    if unit_const not in invisible_consts():
        return None
    return _INVISIBLE_CATEGORY_BY_CLASS.get(_objects()[unit_const].get("class"), "other")


@game_dataset.cache(maxsize=1)
def building_consts() -> frozenset[int]:
    """Every const Show Buildings hides: BUILDING_TILE_SPANS minus walls and
    gates, mobile siege and the leftover gate class. See the module docstring."""
    walls = wall_consts()
    objects = _objects()
    return frozenset(
        const
        for const in BUILDING_TILE_SPANS
        if const not in walls
        and objects.get(const, {}).get("class") not in _MOBILE_SIEGE_CLASSES
        and objects.get(const, {}).get("class") != _GATE_CLASS
    )


@game_dataset.cache(maxsize=1)
def eye_candy_consts() -> frozenset[int]:
    """Every const Show Eye Candy hides: the .dat's own EyeCandy type, minus
    the trees show_trees owns, the resources the user is looking for, the
    cliffs the cliff tooling owns, and the invisible objects (blockers)."""
    invisible = invisible_consts()
    return frozenset(
        const
        for const, entry in _objects().items()
        if entry.get("type") == _EYE_CANDY_TYPE
        and const not in TREE_UNIT_IDS
        and entry.get("class") not in _RESOURCE_CLASSES
        and entry.get("class") != _CLIFF_CLASS
        and const not in invisible
    )


@game_dataset.cache(maxsize=1)
def decoration_consts() -> frozenset[int]:
    """The .dat's class-14 flora and doodads (plants, kelp, rocks, ruins,
    mountains) the minimap leaves off GAIA's marks (TASK-771), minus the trees
    and the resources that keep their own colours."""
    return frozenset(
        const
        for const, entry in _objects().items()
        if entry.get("class") == _DECORATION_CLASS and const not in TREE_UNIT_IDS and const not in RESOURCE_COLORS
    )


@game_dataset.cache(maxsize=1)
def obstacle_consts() -> frozenset[int]:
    """Every const Show Obstacles hides: eye candy whose .dat obstruction_type
    is non-zero (rocks, ruins, statues, mountains). See the module docstring."""
    objects = _objects()
    return frozenset(const for const in eye_candy_consts() if objects[const].get("obstruction", 0) != 0)


@game_dataset.cache(maxsize=1)
def passable_eye_candy_consts() -> frozenset[int]:
    """Every const Show Eye Candy hides: eye candy units can walk through."""
    return eye_candy_consts() - obstacle_consts()


# The .dat's unit.type for creatable units (military, villagers, ships, animals).
_CREATABLE_TYPE = 70
_RELIC_CLASS = 42


@game_dataset.cache(maxsize=1)
def mobile_unit_consts() -> frozenset[int]:
    """The Eraser's Units target (GH #184): creatable consts plus mobile siege,
    minus invisible objects, trees, resources (salvage and resource piles are
    type 70) and relics. Disjoint from building_consts() and wall_consts()."""
    excluded = invisible_consts() | TREE_UNIT_IDS
    return frozenset(
        const
        for const, entry in _objects().items()
        if (entry.get("type") == _CREATABLE_TYPE or entry.get("class") in _MOBILE_SIEGE_CLASSES)
        and const not in excluded
        and entry.get("class") not in _RESOURCE_CLASSES
        and entry.get("class") != _RELIC_CLASS
    )


@game_dataset.cache(maxsize=1)
def gaia_only_consts() -> frozenset[int]:
    """Every const a new placement gives to GAIA (TASK-288): the resource
    classes minus the hidden piles, plus trees and _GAIA_ONLY_EXTRA_CONSTS.
    See the module docstring."""
    resources = {const for const, entry in _objects().items() if entry.get("class") in _GAIA_ONLY_CLASSES}
    return frozenset(resources | TREE_UNIT_IDS | _GAIA_ONLY_BY_GAME.active()())


def _is_other(entry: dict) -> bool:
    """An Other-tab object, as both editors' rules read it: eye candy types or a relic."""
    return entry.get("type") in _EYE_CANDY_TYPES or entry.get("class") == _RELIC_CLASS


def _gaia_only_unit(const: int, entry: dict, player_exceptions: frozenset[int]) -> bool:
    """Whether a Units-tab object is one the editor lists for GAIA only: a
    non-hero member of _GAIA_ONLY_UNIT_CLASSES outside `player_exceptions`."""
    return (
        entry.get("class") in _GAIA_ONLY_UNIT_CLASSES
        and entry.get("type") not in _EYE_CANDY_TYPES
        and not entry.get("hero_mode", 0) & 1
        and const not in player_exceptions
    )


def _aoe2_gaia_only() -> set[int]:
    """The unhidden AoE2 objects its 1.59 editor lists only for GAIA (GH #32):
    every Other outside _AOE2_PLAYER_OTHERS, and the Units of the class rule
    plus Dummy Target. See the module docstring."""
    found = set(_AOE2_GAIA_ONLY_EXTRA_UNITS)
    for const, entry in _objects().items():
        if entry.get("hidden"):
            continue
        if _is_other(entry):
            if const not in _AOE2_PLAYER_OTHERS:
                found.add(const)
        elif _gaia_only_unit(const, entry, _AOE2_PLAYER_UNIT_EXCEPTIONS):
            found.add(const)
    return found


def _ror_gaia_only() -> set[int]:
    """The unhidden RoR objects its editor lists only for GAIA, by its measured
    rule, which also covers the hidden ones that are the same object as in
    AoE2 (same code and class), since the catalog offers those (GH #67: a
    relic or a wild animal stays GAIA's). See the module docstring."""
    fallback = game_dataset.game().fallback
    base = {} if fallback is None else json.loads(game_dataset.table_path(_CATALOG_PATH, fallback).read_text())["objects"]
    found = set(_ROR_GAIA_ONLY_EXTRA_CONSTS)
    for const, entry in _objects().items():
        old = base.get(str(const))
        shared = old is not None and (old.get("code"), old.get("class")) == (entry.get("code"), entry.get("class"))
        if (entry.get("hidden") and not shared) or const in _ROR_PLAYER_UNIT_EXCEPTIONS:
            continue
        if _is_other(entry):
            if const not in _ROR_PLAYER_OTHERS:
                found.add(const)
        elif _gaia_only_unit(const, entry, _ROR_PLAYER_UNIT_EXCEPTIONS):
            found.add(const)
    return found


# Each game's editor-measured rule, called by gaia_only_consts() over the active game's catalog.
_GAIA_ONLY_BY_GAME = games.PerGame(
    "unit_kind: the objects a game's editor lists for GAIA only",
    # aoe1, aoc and hd: not measured, no game's editor lists were read for them; view-only.
    {
        "aoe2": lambda: _GAIA_ONLY_EXTRA_CONSTS | _aoe2_gaia_only(), "ror": _ror_gaia_only,
        "aoe1": frozenset, "aoc": frozenset, "hd": frozenset,
    },
)


def placement_owner(unit_const: int, owner: int) -> int:
    """The owner a new placement of `unit_const` gets: GAIA for a
    gaia_only_consts() member, `owner` otherwise."""
    return _GAIA_PLAYER_ID if unit_const in gaia_only_consts() else owner


def owner_refused(unit_const: int, player: int) -> bool:
    """Whether giving `unit_const` to `player` is refused (GH #32): a
    gaia_only_consts() member may only belong to GAIA."""
    return player != _GAIA_PLAYER_ID and unit_const in gaia_only_consts()


# Ocean fish, deep-sea fish, shore fish, and DE's class 63 (Oysters/Whale).
_FISH_CLASSES = frozenset({5, 31, 33, 63})


@game_dataset.cache(maxsize=1)
def fish_consts() -> frozenset[int]:
    """Every fish: what player_stats counts as Fish and View > Layers > Fish
    Outlines rings. See the module docstring for the members and exclusions."""
    return frozenset(const for const, entry in _objects().items() if entry.get("class") in _FISH_CLASSES)


@game_dataset.cache(maxsize=1)
def cliff_consts() -> frozenset[int]:
    """Every class-34 cliff const. Equal to unit_sprites.cliff_consts(), derived
    here from the catalog so this module stays free of that one's imports."""
    return frozenset(const for const, entry in _objects().items() if entry.get("class") == _CLIFF_CLASS)
