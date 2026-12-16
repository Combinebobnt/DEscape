"""Pins descape.unit_kind's three derived const sets -- GH #65's Show Walls /
Show Eye Candy and GH #53's Show Invisible Objects.

Both sets are derived from the committed .dat tables rather than transcribed,
so the thing worth testing is not their contents but their BOUNDARIES: that
`class == 27` alone was not used (it drags in 27 invisible scaffolding
consts), that gates are in, that trees / resources / cliffs are out, and that
the set equals unit_sprites.wall_connector_consts() now that Aqueduct is a
full wall (GH #110). Each of those is a decision the module's docstring argues
for; a test here is what stops a later session quietly re-deciding it.

The corpus-marked test at the bottom re-measures the coverage claim against
real files, the same shape tests/test_unit_rotation.py uses for the same
reason: the sets stay pinned to data rather than to one session's judgement.
"""

from __future__ import annotations

import pytest

from descape import unit_kind
from descape.terrain_palette import TREE_UNIT_IDS

import conftest

# Hand-picked representatives, each named for why it is in this list.
WALL2 = 117  # the corpus's most-placed wall, 4437 placements
AQUEDUCT = 231  # class 27, angle_count 5 -- a full wall since GH #110
FENCE = 1062  # the low-placement-count wall, in on structure not on volume
STONE_GATE_CLOSED = 64  # one of the 96 gate consts, orientation lives here
TWAL = 208  # class 27, NO graphic entry, 0 placements -- stays out
SHEEP_ANNEX1 = 1694  # class 27 scaffolding, exactly what angle_count filters
EMPTY_TC_ANNEX = 890  # class 27 with corpus placements, still not a wall

GRASS_GREEN = 1358  # class 14, type 10 -- the TODO entry's correct example
GRASS_DRY = 1359
HRICH_D = 647  # the TODO entry's WRONG example: class 11, type 30, 0 placements
GOLD_MINE = 66  # GOLDM -- a resource, the thing the user is looking *for*
STONE_MINE = 102  # STONM, class 8
BERRY_BUSH = 59  # FORAG, class 7
FLARE = 112  # class 30, type 10, BLANK graphic -- invisible, not eye candy


def test_wall_consts_is_the_nine_walls_plus_ninety_six_gates() -> None:
    """105 is not a magic number: it is 9 real walls (class 27 at
    angle_count 5) plus gate_orientation's own 24 complete groups of 4."""
    from descape import gate_orientation

    walls = unit_kind.wall_consts()
    gates = {const for group in gate_orientation.groups().values() for const in group}
    assert len(gates) == 96
    assert gates <= walls
    assert len(walls) == 105
    assert walls - gates == {72, 117, 119, 155, 231, 370, 788, 1062, 2678}


def test_class_27_alone_is_not_the_basis() -> None:
    """The angle_count == 5 half of the derivation is load-bearing: without
    it the set drags in 27 invisible scaffolding consts. Sheep annex1 is one
    of them; Empty TC annex is the one that actually has corpus placements,
    which is what makes the omission checkable rather than theoretical."""
    walls = unit_kind.wall_consts()
    assert SHEEP_ANNEX1 not in walls
    assert EMPTY_TC_ANNEX not in walls


def test_twal_has_no_graphic_entry_and_stays_out() -> None:
    """208 is class 27, so a class-only derivation would include it, but it
    has no unit_graphic_map.json entry at all and zero corpus placements."""
    assert TWAL not in unit_kind.wall_consts()


def test_wall_consts_equals_the_connector_set() -> None:
    """unit_sprites.wall_connector_consts() answers a different question --
    which consts get a stored index RE-DERIVED from a neighbour mask, a
    write-path concern -- but since GH #110 made Aqueduct a full wall the two
    sets agree exactly. Pinning the delta in both directions keeps that
    asserted rather than accidental."""
    from descape import unit_sprites

    walls = unit_kind.wall_consts()
    connectors = unit_sprites.wall_connector_consts()
    assert AQUEDUCT in walls
    assert walls - connectors == set()
    assert connectors - walls == set()


def test_wall_consts_matches_unit_sprites_rotation_variant_consts() -> None:
    """The 9-const frozenset unit_sprites hand-keeps is re-derived here
    rather than imported (that module pulls numpy and a configured install,
    which would take unit_filter.py off the leaf list). This is the check
    that the two cannot silently drift apart."""
    from descape import gate_orientation, unit_sprites

    gates = {const for group in gate_orientation.groups().values() for const in group}
    assert unit_kind.wall_consts() - gates == set(unit_sprites._ROTATION_VARIANT_CONSTS)


@pytest.mark.parametrize("game", ["aoe1", "aoc", "hd"])
def test_a_slp_games_hand_kept_walls_and_cliffs_are_its_tables_classes(game) -> None:
    """The Age of Empires, 1999 and HD sets are measured from their own tables: class 27 at 5 angles, class 34."""
    from descape import game_dataset, object_catalog, unit_sprites

    with game_dataset.activated(game):
        objects, graphics = object_catalog.dat_objects(), unit_sprites.graphic_map()
        walls = {c for c, e in objects.items() if e["class"] == 27 and graphics.get(c, {}).get("angle_count") == 5}
        cliffs = {c for c, e in objects.items() if e["class"] == 34}
        assert walls == set(unit_sprites.rotation_variant_const_set()) and cliffs == set(unit_sprites.cliff_consts())


def test_eye_candy_consts_excludes_trees_resources_and_cliffs() -> None:
    import json
    from pathlib import Path

    candy = unit_kind.eye_candy_consts()
    assert len(candy) == 389
    assert candy.isdisjoint(TREE_UNIT_IDS), "show_trees owns those"

    objects = json.loads((Path(unit_kind.__file__).parent / "object_catalog.json").read_text())["objects"]
    classes = {int(c): e.get("class") for c, e in objects.items()}
    assert all(classes.get(c) not in unit_kind._RESOURCE_CLASSES for c in candy)
    assert all(classes.get(c) != unit_kind._CLIFF_CLASS for c in candy)
    assert GOLD_MINE not in candy


def test_the_todo_entrys_const_pointer_is_corrected() -> None:
    """The TODO entry said "grass, flowers and shrubs (consts 647/1358/1359)".
    1358/1359 are right; 647 is HRICH_D, class 11, **type 30**, hide_in_editor,
    with zero corpus placements and no graphic entry. It does not classify as
    eye candy and must not be hard-included to make that list true."""
    candy = unit_kind.eye_candy_consts()
    assert GRASS_GREEN in candy
    assert GRASS_DRY in candy
    assert HRICH_D not in candy


def test_blank_graphic_flares_are_invisible_not_eye_candy() -> None:
    """FLARE and its class-11 family stand on the .dat's BLANK graphic, so they
    are invisible_consts() (decided 2026-09-26), and the subtraction keeps them
    out of eye candy. FLR_R 201 has its own graphic and stays eye candy. The
    real flags are type 20 and never in either set."""
    candy = unit_kind.eye_candy_consts()
    invisible = unit_kind.invisible_consts()
    assert {FLARE, 274, 332, 697, 1689, 1785} <= invisible
    assert FLARE not in candy and 201 in candy
    assert 1150 not in candy and 1151 not in candy and 1307 not in candy


def test_the_two_sets_are_non_empty_and_disjoint() -> None:
    """A wall is never eye candy, so no unit can be hidden by both toggles
    for two different reasons -- which keeps _filter_summary()'s per-toggle
    wording honest."""
    walls = unit_kind.wall_consts()
    candy = unit_kind.eye_candy_consts()
    assert walls and candy
    assert walls.isdisjoint(candy)


# GH #149: named members on each side of the obstacle split.
ROCKX = 623  # obstruction 2
MNTN3 = 744  # obstruction 10
STATUE_A = 817  # obstruction 3
ROCK_1_HOVER = 2407  # obstruction 4, an H1-checked call
STUMP2 = 809
BARRELS = 1330  # obstruction 0 despite a non-zero collision_size, an H1-checked call


def test_obstacles_and_passable_eye_candy_partition_eye_candy() -> None:
    obstacles = unit_kind.obstacle_consts()
    passable = unit_kind.passable_eye_candy_consts()
    assert obstacles | passable == unit_kind.eye_candy_consts()
    assert obstacles.isdisjoint(passable)


def test_obstacle_split_sizes_as_measured() -> None:
    """Measured 2026-10-07: 70 type-2 + 44 type-3 + 11 type-10 + 6 type-4."""
    assert len(unit_kind.obstacle_consts()) == 131
    assert len(unit_kind.passable_eye_candy_consts()) == 258


def test_obstacle_split_named_members() -> None:
    obstacles = unit_kind.obstacle_consts()
    passable = unit_kind.passable_eye_candy_consts()
    assert {ROCKX, MNTN3, STATUE_A, ROCK_1_HOVER} <= obstacles
    assert {GRASS_GREEN, STUMP2, BARRELS} <= passable


def test_obstacles_are_the_non_zero_obstruction_types() -> None:
    """The rule, not just its output: a non-zero catalog `obstruction` is
    the whole basis, and the catalog omits the key for 0."""
    objects = unit_kind._objects()
    for const in unit_kind.eye_candy_consts():
        assert (const in unit_kind.obstacle_consts()) == bool(objects[const].get("obstruction", 0)), const
    assert all(entry.get("obstruction", 1) != 0 for entry in objects.values())


# GH #53: every non-hidden member of invisible_consts(), by category.
INVISIBLE_OBJECTS = {1291, 2551, 2553, 2555, 2563}  # Invisible Object A-E, class 38
MAP_REVEALERS = {837, 1774, 1775}  # Map Revealer / Medium / Giant, class 30
BLOCKERS = {1776, 2423, 2424}  # Blocker, Blocker 1x3, Blocker 3x1, class 14
FARM = 50  # no unit_graphic_map.json entry, but real art in the game (WFALL was one until GH #330)
FLARE4 = 697  # BLANK graphic, so invisible since 2026-09-26
NESSIE = 1973  # art-less "Nessie (Invisible)" graphic: drew a grey placeholder before TASK-828


def test_invisible_consts_holds_the_objects_revealers_and_blockers() -> None:
    invisible = unit_kind.invisible_consts()
    assert invisible >= INVISIBLE_OBJECTS | MAP_REVEALERS | BLOCKERS | {NESSIE}
    assert unit_kind.invisible_category(NESSIE) == "other"
    assert len(invisible) == 116


def test_invisible_consts_is_no_dat_graphic_not_no_map_entry() -> None:
    """FARM has no unit_graphic_map.json entry, but the .dat gives it a real
    standing graphic: an art gap, not invisible."""
    import json
    from pathlib import Path

    graphics = json.loads((Path(unit_kind.__file__).parent / "unit_graphic_map.json").read_text())["graphics"]
    assert str(FARM) not in graphics, f"{FARM} gained a map entry; pick another counterexample"
    assert FARM not in unit_kind.invisible_consts()


def test_every_listed_object_draws_art_or_the_invisible_marker() -> None:
    """TASK-828: a listed const with neither a map entry nor `no_graphic` draws
    a grey placeholder (NESSIE did). Only the farms are left, drawn as farm terrain."""
    import json
    from pathlib import Path

    graphics = json.loads((Path(unit_kind.__file__).parent / "unit_graphic_map.json").read_text())["graphics"]
    invisible = unit_kind.invisible_consts()
    gaps = {
        const
        for const, entry in unit_kind._objects().items()
        if not entry.get("hidden") and const not in invisible and str(const) not in graphics
    }
    assert gaps == {FARM, 1187}  # FARM, RFARM


def test_invisible_consts_is_disjoint_from_walls_and_eye_candy() -> None:
    """Blockers are type 10, so they would be eye candy too without the
    subtraction; the disjointness keeps _filter_summary()'s wording honest."""
    invisible = unit_kind.invisible_consts()
    assert invisible.isdisjoint(unit_kind.eye_candy_consts())
    assert invisible.isdisjoint(unit_kind.wall_consts())
    assert invisible.isdisjoint(TREE_UNIT_IDS)
    assert GRASS_GREEN in unit_kind.eye_candy_consts()


# GH #120: the 11 consts building_consts() subtracts beyond walls -- the 10
# mobile packed/unpacked siege (classes 51/54) plus 1192 GTAC2 (class 39).
MOBILE_SIEGE = {42, 1690, 331, 1691, 479, 444, 682, 683, 729, 730}
GTAC2 = 1192
TREBUCHET = 42  # TREBU, class 54
FARM_CONST = FARM  # class 49, the farm-drape case


def test_building_consts_is_building_spans_minus_walls_minus_the_named_delta() -> None:
    """Pinned as a literal delta, the way the connector-set equality is,
    so a later session cannot quietly re-decide which .dat buildings count."""
    from descape.terrain_palette import BUILDING_TILE_SPANS

    buildings = unit_kind.building_consts()
    assert set(BUILDING_TILE_SPANS) - unit_kind.wall_consts() - buildings == MOBILE_SIEGE | {GTAC2}
    assert len(buildings) == 375
    assert TREBUCHET not in buildings and GTAC2 not in buildings
    assert FARM_CONST in buildings


def test_building_consts_is_disjoint_from_walls_trees_and_eye_candy() -> None:
    buildings = unit_kind.building_consts()
    assert buildings.isdisjoint(unit_kind.wall_consts())
    assert buildings.isdisjoint(TREE_UNIT_IDS)
    assert buildings.isdisjoint(unit_kind.eye_candy_consts())


def test_building_consts_overlaps_invisible_and_that_is_allowed() -> None:
    """46 consts (Empty TC annex and others) are in both. UnitFilter ANDs its
    gates, so either toggle hides them; disjointness is not extended here."""
    overlap = unit_kind.building_consts() & unit_kind.invisible_consts()
    assert EMPTY_TC_ANNEX in overlap
    assert len(overlap) == 46


def test_cliff_consts_matches_unit_sprites_cliff_consts() -> None:
    """Re-derived from class 34 rather than imported, for the leaf rule below."""
    from descape import unit_sprites

    assert unit_kind.cliff_consts() == unit_sprites.cliff_consts()
    assert len(unit_kind.cliff_consts()) == 96


def test_mobile_unit_consts_is_the_eraser_units_target() -> None:
    """GH #184's Units: creatable plus mobile siege, minus invisible, trees,
    resources and relics. The counts are the 2026-10-08 plan's measurement."""
    units = unit_kind.mobile_unit_consts()
    objects = unit_kind._objects()
    assert {83, 4} <= units  # Villager, Archer
    assert units.isdisjoint({285, 66})  # Relic, Gold Mine
    assert units.isdisjoint(unit_kind.building_consts() | unit_kind.wall_consts())
    assert units.isdisjoint(unit_kind.invisible_consts() | TREE_UNIT_IDS | unit_kind.cliff_consts())
    assert {c for c in units if objects[c].get("class") in unit_kind._MOBILE_SIEGE_CLASSES}
    assert not {c for c in units if objects[c].get("class") in unit_kind._RESOURCE_CLASSES | {42}}
    creatable = {
        c for c, e in objects.items() if e.get("type") == 70 and c not in unit_kind.invisible_consts() | TREE_UNIT_IDS
    }
    by_class = {cls: sum(1 for c in creatable - units if objects[c].get("class") == cls) for cls in (40, 41, 42)}
    assert by_class == {40: 6, 41: 4, 42: 12}


# TASK-499: one member of each fish kind the Fish Outlines layer rings, and the near misses.
SHORE_FISH, BOX_TURTLES, OYSTERS, WHALE, FISH1 = 69, 1141, 2170, 2625, 455
TURTLE_SHIPS, BEACHED_WHALE, OLD_FISH3, SHARKATZOR = (831, 832), 2457, 260, 1222


@pytest.mark.parametrize("dataset", ["aoe2", "ror"])
def test_fish_consts_is_the_four_class_rule_in_both_games(dataset) -> None:
    """The literal rule rather than unit_kind's own constant, so a narrowed
    class list fails here; 17 in both catalogs as measured 2026-10-29."""
    from descape import game_dataset

    game_dataset.set_active(dataset)
    fish = unit_kind.fish_consts()
    assert fish == {c for c, e in unit_kind._objects().items() if e.get("class") in {5, 31, 33, 63}}
    assert {SHORE_FISH, BOX_TURTLES, OYSTERS, WHALE, FISH1} <= fish
    assert fish.isdisjoint({*TURTLE_SHIPS, BEACHED_WHALE, OLD_FISH3, SHARKATZOR})


@pytest.mark.parametrize("dataset", ["aoe2", "ror"])
def test_player_stats_counts_exactly_the_fish_the_layer_rings(dataset) -> None:
    from descape import game_dataset, player_stats

    game_dataset.set_active(dataset)
    assert player_stats.bucket_sets()["fish"] == unit_kind.fish_consts()


def test_the_module_stays_a_stdlib_only_leaf() -> None:
    """unit_filter.py imports this, and view_layers.py:6-8 records that
    unit_filter staying a leaf is load-bearing. numpy or asset_source
    arriving here through unit_sprites is the regression to catch."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(unit_kind.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            if node.module.startswith("descape."):
                imported.add(node.module)
            elif node.module == "descape":
                # `from descape import gate_orientation` -- node.module is
                # bare "descape", so the branch above never sees the sibling
                # being imported. Without this the whole check is vacuous.
                imported.update(f"descape.{a.name}" for a in node.names)
    assert "numpy" not in imported
    assert not {m for m in imported if m.startswith("descape.")} - {
        "descape.terrain_palette",
        "descape.gate_orientation",
        "descape.game_dataset",  # GH #67: a stdlib leaf too; it reaches asset_source only lazily
        "descape.games",  # stdlib only; PerGame reaches game_dataset at call time
    }


@pytest.mark.corpus
def test_the_wall_set_covers_the_corpus_class_27_placements(corpus_files) -> None:
    """Re-measures the plan's coverage claim rather than trusting it: over
    the corpus, wall_consts() must account for essentially every class-27
    placement, and the residue must be only the named non-walls.

    Measured 2026-09-20 over the 20-file examples/ corpus: 8204 class-27
    placements, 8193 covered (99.87%), residue exactly Empty TC annex (10)
    and Mole under construction (1)."""
    import json
    from collections import Counter
    from pathlib import Path

    from descape.scenario_io import load_map_and_units

    objects = json.loads((Path(unit_kind.__file__).parent / "object_catalog.json").read_text())["objects"]
    class_27 = {int(c) for c, e in objects.items() if e.get("class") == unit_kind._WALL_CLASS}
    walls = unit_kind.wall_consts()

    placed: Counter[int] = Counter()
    for path in corpus_files:
        loaded = load_map_and_units(path)
        for unit in loaded.unit_manager.get_all_units():
            if unit.unit_const in class_27:
                placed[unit.unit_const] += 1

    assert placed, "no class-27 placements found -- this test would prove nothing"
    total = sum(placed.values())
    covered = sum(n for const, n in placed.items() if const in walls)
    assert covered / total > 0.99, f"wall_consts() covered only {covered}/{total} class-27 placements"
    assert set(placed) - walls <= {EMPTY_TC_ANNEX, 2421}, "an unexpected class-27 const is uncovered"


@pytest.mark.corpus
def test_the_eye_candy_set_hides_decoratives_and_keeps_resources(corpus_files) -> None:
    """The other half of the measured claim: every corpus file that carries
    units at all carries a substantial eye-candy population.

    Measured 2026-09-20 over the 20-file examples/ corpus: 18 files hold units,
    and of those, 17 hold 224-3093 eye-candy placements. The 18th,
    ring75_v0_scx_resaved, is an .scx resave holding 1843 units and zero of
    either kind -- which is why the bound is per-file-conditional rather than a
    flat minimum. The GH #65 plan's "1030-3093 per file" was measured over a
    subset and is too narrow.
    """
    from collections import Counter

    from descape.scenario_io import load_map_and_units

    candy = unit_kind.eye_candy_consts()
    measured = {}
    for path in corpus_files:
        loaded = load_map_and_units(path)
        counts: Counter[int] = Counter(u.unit_const for u in loaded.unit_manager.get_all_units())
        if not counts:
            continue  # blank_map.aoe2scenario, the empty template fixture
        measured[path.name] = sum(n for const, n in counts.items() if const in candy)

    assert measured, "no corpus file carried units -- this test would prove nothing"
    populated = [n for n in measured.values() if n]
    assert populated, f"no file carried any eye candy at all: {measured}"
    assert max(populated) > 200, f"the set may have collapsed: {measured}"
    assert len(populated) >= 0.8 * len(measured), f"most files should carry eye candy: {measured}"
    # Resources are type 10 too and must survive the subtraction.
    for resource in (GOLD_MINE, STONE_MINE, BERRY_BUSH):
        assert resource not in candy


@pytest.mark.corpus
def test_the_obstacle_split_matches_its_measured_corpus_placements(corpus_files, request) -> None:
    """Re-measures GH #149's placement split (2026-10-07): 2,249 obstacle and
    15,722 passable placements over the full corpus, 398 obstacles in the
    corpus subset (Dos Pilas holding 269)."""
    from descape.scenario_io import load_map_and_units

    conftest.require_reference_corpus(request.config)
    obstacles = unit_kind.obstacle_consts()
    passable = unit_kind.passable_eye_candy_consts()
    n_obstacles = n_passable = 0
    for path in corpus_files:
        for unit in load_map_and_units(path).unit_manager.get_all_units():
            n_obstacles += unit.unit_const in obstacles
            n_passable += unit.unit_const in passable

    assert n_passable > n_obstacles, (n_passable, n_obstacles)
    floor = 2000 if request.config.getoption("--corpus-full") else 300
    assert n_obstacles >= floor, n_obstacles


# Invisible consts placed per examples/ file (GH #53's table, re-measured per file 2026-12-12): a
# file not listed here is skipped, so a new corpus file needs no re-pin. FLARE4 (697) is one
# R4_LeLoi_4 cluster; EMPTY_TC_ANNEX is 890.
_INVISIBLE_PER_FILE: dict[str, dict[int, int]] = {
    "0_June_Event_Scenario.aoe2scenario": {1291: 1},
    "2_Joan_coop_1_v0_13.aoe2scenario": {837: 31, 1291: 2},
    "2_Joan_coop_2_v0_15.aoe2scenario": {},
    "2_Joan_coop_3_v0_14.aoe2scenario": {1291: 1},
    "2_Joan_coop_4_v0_13.aoe2scenario": {1291: 1},
    "2_Joan_coop_5_v0_13.aoe2scenario": {1291: 2},
    "2_Joan_coop_6_v0_14.aoe2scenario": {1291: 6},
    "8tp3w9j.aoe2scenario": {1291: 8},
    "C2_ElCid_coop_1_v0_16.aoe2scenario": {837: 2},
    "C2_ElCid_coop_2_v0_13.aoe2scenario": {1291: 1},
    "C2_ElCid_coop_3_v0_12.aoe2scenario": {},
    "C2_ElCid_coop_4_v0_13.aoe2scenario": {},
    "C2_ElCid_coop_5_v0_14.aoe2scenario": {837: 21, 1291: 1},
    "C2_ElCid_coop_6_v0_13.aoe2scenario": {},
    "F7_2_Dos Pilas (648).aoe2scenario": {837: 270},
    "F7_3_York (865).aoe2scenario": {837: 71, 890: 9},
    "R4_LeLoi_4.aoe2scenario": {697: 230, 837: 54, 890: 1, 1291: 2, 1776: 9},
    "atilla_1_scn_resaved.aoe2scenario": {837: 5},
    "blank_map.aoe2scenario": {},
    "old-allies-final-v2.aoe2scenario": {837: 5, 1774: 50, 1775: 3, 1776: 27, 2423: 16, 2424: 21},
    "ring75_v0_scx_resaved.aoe2scenario": {},
    "task556_game_saved.aoe2scenario": {},
}


@pytest.mark.corpus
def test_the_invisible_set_matches_its_measured_corpus_placements(corpus_files, request) -> None:
    """Every pinned corpus file places exactly its measured invisible consts, and no file places
    an invisible const outside the known classes. Unpinned files are checked for the latter only."""
    from collections import Counter

    from descape.scenario_io import load_map_and_units

    conftest.require_reference_corpus(request.config)
    invisible = unit_kind.invisible_consts()
    measured = {}
    for path in corpus_files:
        units = load_map_and_units(path).unit_manager.get_all_units()
        row = Counter(u.unit_const for u in units if u.unit_const in invisible)
        assert set(row) <= INVISIBLE_OBJECTS | MAP_REVEALERS | BLOCKERS | {EMPTY_TC_ANNEX, FLARE4}, (path.name, row)
        if path.name in _INVISIBLE_PER_FILE:
            measured[path.name] = dict(sorted(row.items()))
    assert measured, "no corpus file from the measured table is present"
    assert any(measured.values()), "no pinned file places an invisible const; this test would prove nothing"
    assert measured == {name: _INVISIBLE_PER_FILE[name] for name in measured}


# --- TASK-288: GAIA-only placement owner ---------------------------------------

PILE1 = 254  # class 40, a hidden type-70 pile: never placed, carries no resource
PGOLD = 252  # class 41, the same
SHEEP = 594  # class 58, a herdable a player can own
RELIC = 285
RUBBLE = 863  # class 14 eye candy the corpus places for players
GUNPOWDER_KEG = 2607  # class 64, GAIA-only by the official editor (GH #208)
RUINS = 345  # type 80, deleted by the 1.59 editor's save when a player owned it


# GH #32: AoE2 Units its 1.59 editor lists only for GAIA, and some it lists for Player 1 too.
MACAW, DEER, GREY_WOLF, RABID_WOLF = 816, 65, 126, 202
MILITIA, OUTLAW, ORNLU = 74, 158, 707
AMPHORA = 2519  # Amphorae, an Other the 1.59 editor lists only for GAIA
REVEALER_A, REVEALER_B, FURIOUS, HINT_OBJECT = 0, 127, 860, 2238


def test_gaia_only_consts_holds_resources_trees_the_keg_and_wild_animals() -> None:
    gaia_only = unit_kind.gaia_only_consts()
    tree = sorted(TREE_UNIT_IDS)[0]
    # Forage, gold, stone, Perch (fish), shore fish, the two class-63 consts, a tree, the keg, Ruins.
    assert {BERRY_BUSH, GOLD_MINE, STONE_MINE, 53, 69, 2170, 2625, tree, GUNPOWDER_KEG, RUINS} <= gaia_only
    assert gaia_only >= TREE_UNIT_IDS
    assert {MACAW, DEER, GREY_WOLF, RABID_WOLF, RELIC, AMPHORA} <= gaia_only
    # FLARE4 is editor-hidden, so outside the rule; rubble is on the player Other tab.
    assert gaia_only.isdisjoint({PILE1, PGOLD, SHEEP, FLARE4, RUBBLE})
    # Listed for Player 1 in the 1.59 editor; Outlaw is hidden and player-owned in the corpus.
    assert gaia_only.isdisjoint({MILITIA, OUTLAW, ORNLU, REVEALER_A, REVEALER_B, FURIOUS, HINT_OBJECT})


def test_aoe2_gaia_only_units_are_the_ones_missing_from_the_editors_player_list() -> None:
    """GH #32, measured 2026-10-21/22: of the 463 unhidden Units the catalog
    lists, the 1.59 editor's Player 1 list leaves out 105. CUMAN DISABLED 1261
    is in GAIA's list neither; the other 104 are exactly the rule's Units: 73
    animals and Dummy Target, plus 30 player units the first screenshots
    skipped (Donkey to Elite Fire Archer), all listed for Player 1."""
    objects = unit_kind._objects()
    units = {const for const in unit_kind._aoe2_gaia_only() if not unit_kind._is_other(objects[const])}
    assert len(units) == 74
    assert {89, 1301, 2737, 1956} <= units, "Dire Wolf, Elephant, Elk and Dummy Target"
    assert 1261 not in units
    animals = units - {1956}
    assert {objects[const]["class"] for const in animals} == {9, 10, 11, 65}
    assert all(objects[const]["type"] == 70 and not objects[const].get("hidden") for const in units)
    # Livestock (class 58) stays ownable: the editor lists it for players.
    assert not {const for const, entry in objects.items() if entry.get("class") == 58} & units


def test_aoe2_gaia_only_others_are_every_other_off_the_player_tab() -> None:
    """GH #32, measured 2026-10-22: the Player 1 Other tab lists 77 of the 366
    unhidden Others plus Invisible Spawner A-J; the other 289 are GAIA-only
    (288 by this rule, plus the keg)."""
    objects = unit_kind._objects()
    others = {const for const in unit_kind._aoe2_gaia_only() if unit_kind._is_other(objects[const])}
    assert len(unit_kind._AOE2_PLAYER_OTHERS) == 87
    assert len(others) == 288
    assert not others & unit_kind._AOE2_PLAYER_OTHERS
    assert {RELIC, AMPHORA} <= others
    assert {RUBBLE, 1089, 837, 274} <= unit_kind._AOE2_PLAYER_OTHERS, "rubble, Granary, Map Revealer, Flare"


def test_owner_refused_only_gives_gaia_only_consts_to_gaia() -> None:
    from descape.unit_filter import GAIA_PLAYER_ID

    for const in (MACAW, GOLD_MINE, sorted(TREE_UNIT_IDS)[0], GUNPOWDER_KEG):
        assert unit_kind.owner_refused(const, 1)
        assert unit_kind.owner_refused(const, 8)
        assert not unit_kind.owner_refused(const, GAIA_PLAYER_ID)
    for const in (83, SHEEP, RUBBLE, OUTLAW, REVEALER_A):
        assert not unit_kind.owner_refused(const, 1)
        assert not unit_kind.owner_refused(const, GAIA_PLAYER_ID)


def test_placement_owner_coerces_only_gaia_only_consts() -> None:
    from descape.unit_filter import GAIA_PLAYER_ID

    assert unit_kind._GAIA_PLAYER_ID == GAIA_PLAYER_ID
    assert unit_kind.placement_owner(BERRY_BUSH, 1) == GAIA_PLAYER_ID
    assert unit_kind.placement_owner(BERRY_BUSH, 8) == GAIA_PLAYER_ID
    assert unit_kind.placement_owner(BERRY_BUSH, GAIA_PLAYER_ID) == GAIA_PLAYER_ID
    assert unit_kind.placement_owner(sorted(TREE_UNIT_IDS)[0], 3) == GAIA_PLAYER_ID
    assert unit_kind.placement_owner(GUNPOWDER_KEG, 1) == GAIA_PLAYER_ID
    assert unit_kind.placement_owner(83, 1) == 1  # Villager
    assert unit_kind.placement_owner(SHEEP, 2) == 2
    assert unit_kind.placement_owner(RUBBLE, 4) == 4
    assert unit_kind.placement_owner(83, GAIA_PLAYER_ID) == GAIA_PLAYER_ID
    assert unit_kind.placement_owner(MACAW, 1) == GAIA_PLAYER_ID


@pytest.mark.corpus
def test_the_gaia_only_set_is_never_player_owned_in_the_corpus(corpus_files) -> None:
    """Re-measures TASK-288's oracle (2026-10-11, 21 files): every resource
    and tree placement is GAIA, so no member is ever in a player's list."""
    from collections import Counter

    from descape.scenario_io import load_map_and_units

    gaia_only = unit_kind.gaia_only_consts()
    on_gaia: Counter[int] = Counter()
    on_player: Counter[tuple[int, int]] = Counter()
    for path in corpus_files:
        units = load_map_and_units(path).unit_manager.units
        for player_id, player_units in enumerate(units):
            for unit in player_units:
                if unit.unit_const not in gaia_only:
                    continue
                if player_id == 0:
                    on_gaia[unit.unit_const] += 1
                else:
                    on_player[(player_id, unit.unit_const)] += 1

    assert not on_player, f"player-owned GAIA-only placements: {dict(on_player)}"
    assert set(on_gaia) & TREE_UNIT_IDS, "no tree placements found; this test would prove nothing"
    assert set(on_gaia) - TREE_UNIT_IDS, "no resource placements found; this test would prove nothing"
