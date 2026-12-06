"""Qt-free specs for the Players mode's fields -- default-tier
testable without a QApplication, and it keeps the panel itself dumb. Mirrors
descape/option_fields.py's shape, but is a separate dataclass and a separate
`_SPECS` tuple on purpose: sharing OptionFieldSpec/OptionsEditModel would be
actively harmful, since its write-support gate is all-or-nothing across every
spec that shares its tuple.

Two things this module has that option_fields.py doesn't, both from the same
root cause -- per-player data lives in *arrays*, not scalars:

- `PlayerArrayLayout` -- where GAIA sits (or doesn't) in a given array. Not
  guessable from the retriever name: AoE2ScenarioParser's own PlayerManager
  builds three different layouts from the exact same kind of array (see
  objects.managers.player_manager.PlayerManager.__init__'s gaia_first_params
  / no_gaia_params / gaia_last_params, and `_player_list()` for how a
  `gaia_first` of True/False/None becomes an insertion index of 0/8/never).
  That confirmed mapping is transcribed into the per-spec `layout` field
  below; nothing else in this codebase records it.
- `fallback` -- Pop Limit is the one field stored twice at different types
  and struct shapes (Map.per_player_population_cap, a u32, only since
  1.44; Units.player_data_4[i].population_limit, an f32, on every version
  but Age of Kings, which has neither).
  current_value() prefers the primary and only reads the fallback when the
  primary retriever is absent.

current_value() returns `int | str`, not `int`-only like option_fields.py's:
tribe_names is a string on every file, and civilization/architecture_set are
a string from scenario version 1.56 on (see resolve_civilization_name()).
"""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from AoE2ScenarioParser.datasets.object_support import Civilization, CivilizationOld, StartingAge
from AoE2ScenarioParser.datasets.players import ColorId
from AoE2ScenarioParser.helper.bytes_conversions import fixed_chars_to_bytes

from descape import ai_scripts, data_mod_side, game_dataset, games, legacy_import
from descape.option_fields import CHECKBOX, COMBO, SPINBOX
from descape.scenario_io import LoadedScenario, parse_triggers, retriever_length

TEXT = "text"  # a plain read-only string row -- option_fields.py has no
# equivalent kind because none of its specs are ever string-valued.
PERSONALITY = "personality"  # GH #126's AI combo; its choices come from ai_scripts, not the spec.


class PlayerArrayLayout(Enum):
    """player_id (0 = GAIA, 1..8 = P1..P8) -> index within one of these
    arrays. Confirmed against AoE2ScenarioParser's own PlayerManager, not
    guessed: `_player_list(gaia_first)` inserts PlayerId.GAIA at index 0
    (True), index 8 (False), or not at all (None) into the P1..P8 list --
    see objects/managers/player_manager.py.
    """

    # gaia_last_params, player_manager.py:104-116 (starting_age, lock_civ,
    # lock_personality, food/wood/gold/stone/color -- i.e. PlayerDataTwo's
    # `resources` -- and active/human/civilization/architecture_set, i.e.
    # DataHeader's `player_data_1`). ai_type and ai_names are not in the
    # library's object model at all, but in-game saves confirm this layout
    # for them (GH #126: P3's, P5's and P6's personalities at indices 2, 4, 5).
    P1_TO_P8_THEN_GAIA = "p1_to_p8_then_gaia"

    # gaia_first_params, player_manager.py:87-89 (initial_player_view_x/y,
    # i.e. Map's `initial_player_views`). The only GAIA-first array.
    GAIA_FIRST = "gaia_first"

    # no_gaia_params, player_manager.py:91-95 (population_cap, tribe_name,
    # string_table_name_id, base_priority -- and, confirmed separately at
    # player_manager.py:92, player_data_4's `population_limit`, this
    # module's Pop Limit fallback).
    NO_GAIA = "no_gaia"

    def index_for(self, player_id: int) -> int:
        """Array index for `player_id`. Raises ValueError for a player_id
        out of 0..8, or for GAIA (0) against a layout with no GAIA slot."""
        if not 0 <= player_id <= 8:
            raise ValueError(f"player_id must be 0..8, got {player_id}")
        if self is PlayerArrayLayout.GAIA_FIRST:
            return player_id
        if player_id == 0:
            if self is PlayerArrayLayout.P1_TO_P8_THEN_GAIA:
                return 8
            raise ValueError(f"GAIA has no slot in a {self.value} array")
        return player_id - 1


@dataclass(frozen=True)
class PlayerFieldSpec:
    field_id: str  # stable id, independent of label text
    label: str
    group: str  # panel group box title, e.g. "Identity"
    section: str  # scenario section name, e.g. "PlayerDataTwo"
    retriever: str  # retriever name within that section, e.g. "resources"
    kind: str  # CHECKBOX / COMBO / SPINBOX / TEXT / PERSONALITY
    layout: PlayerArrayLayout
    struct_field: str | None = None  # for struct-array retrievers, e.g.
    # "resources" + "player_color" -- None means the retriever's own repeated
    # value is the field itself (e.g. tribe_names).
    choices: tuple[tuple[int | str, str], ...] = ()  # (value, label) pairs, COMBO only
    minimum: int | None = None  # SPINBOX bounds
    maximum: int | None = None
    scale: float = 1.0
    tooltip: str = ""
    fallback: tuple[str, str, str | None] | None = None  # alternate
    # (section, retriever, struct_field), read only when the primary
    # retriever is absent -- see NO_GAIA's docstring for Pop Limit.


_STARTING_AGE_CHOICES = tuple((m.value, m.name.replace("_", " ").title()) for m in StartingAge)
# GH #67: Return of Rome's editor ages, stored 2..5 (measured in its editor 2026-10-17),
# plus Post-Iron Age (the user, 2026-10-17) in AoE2's Post-Imperial slot, 6.
_ROR_STARTING_AGE_CHOICES = (
    (2, "Stone Age"), (3, "Tool Age"), (4, "Bronze Age"), (5, "Iron Age"), (6, "Post-Iron Age"),
)
_STARTING_AGES_BY_GAME = games.PerGame(
    "player_fields: the game editor's starting ages as (stored value, label)",
    # The 1999 game and HD Edition: AoE2's, since legacy_import.starting_age_to_de() shows their files in DE's encoding.
    # Age of Empires: its editor lists Stone, Tool, Bronze, Iron and Post-Iron Age, stored 0..4 (TASK-515.01's in-game
    # check, 0 and 4 observed); Return of Rome's list in its encoding, which shown_value() shows the 1.15 band in.
    {
        "aoe2": _STARTING_AGE_CHOICES, "ror": _ROR_STARTING_AGE_CHOICES, "aoe1": _ROR_STARTING_AGE_CHOICES,
        "aoc": _STARTING_AGE_CHOICES, "hd": _STARTING_AGE_CHOICES,
    },
)
_COLOR_CHOICES = tuple((m.value, m.name.title()) for m in ColorId if not m.name.startswith("INVALID"))
# ai_type follows Personality, not the Human/Computer/Either control:
# confirmed by in-game saves (GH #126 Step 0) and the name-class corpus census.
# The in-game Player Type control is the `human` spec below.
_PLAYER_TYPE_CHOICES = ((0, "Custom"), (1, "Standard"), (2, "None"))
# player_data_1.human, per the GH #126 Step 0 saves and the corpus census: the
# game's Human and Either both store 1, Computer stores 0, and no file holds anything else.
_HUMAN_CHOICES = ((1, "Either"), (0, "Computer"))


_SPECS: tuple[PlayerFieldSpec, ...] = (
    # -- Identity ---------------------------------------------------------
    PlayerFieldSpec(
        "tribe_name", "Tribe name", "Identity",
        "DataHeader", "tribe_names", TEXT, PlayerArrayLayout.NO_GAIA,
    ),
    PlayerFieldSpec(
        "player_name_string_id", "Name string ID", "Identity",
        "DataHeader", "string_table_player_names", SPINBOX, PlayerArrayLayout.NO_GAIA,
        minimum=-2, maximum=2_147_483_647,
        tooltip="-2 means unset (no custom name string).",
    ),
    PlayerFieldSpec(
        "civilization", "Civilization", "Identity",
        "DataHeader", "player_data_1", COMBO, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="civilization",
        # Stored as an index below scenario version 1.56 and a string ('HUN-CIV') from 1.56 on, see
        # resolve_civilization_name(); choices come per file from civilization_choices().
        tooltip="The civilization this player plays.",
    ),
    PlayerFieldSpec(
        "architecture", "Architecture", "Identity",
        "DataHeader", "player_data_1", COMBO, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="architecture_set",
        # The same dataset and index-then-string version switch as Civilization.
        tooltip="Which civilization's building style this player's buildings use.",
    ),
    PlayerFieldSpec(
        "lock_civilization", "Lock civilization", "Identity",
        "DataHeader", "per_player_lock_civilization", CHECKBOX, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
    ),
    PlayerFieldSpec(
        "lock_personality", "Lock personality", "Identity",
        "DataHeader", "per_player_lock_personality", CHECKBOX, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        tooltip="Added at scenario version 1.53.",
    ),

    # -- Start --------------------------------------------------------------
    PlayerFieldSpec(
        "starting_age", "Starting age", "Start",
        "Options", "per_player_starting_age", COMBO, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        choices=_STARTING_AGE_CHOICES,
    ),
    PlayerFieldSpec(
        "food", "Starting food", "Start",
        "PlayerDataTwo", "resources", SPINBOX, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="food", minimum=-2_147_483_648, maximum=2_147_483_647,
    ),
    PlayerFieldSpec(
        "wood", "Starting wood", "Start",
        "PlayerDataTwo", "resources", SPINBOX, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="wood", minimum=-2_147_483_648, maximum=2_147_483_647,
    ),
    PlayerFieldSpec(
        "stone", "Starting stone", "Start",
        "PlayerDataTwo", "resources", SPINBOX, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="stone", minimum=-2_147_483_648, maximum=2_147_483_647,
    ),
    PlayerFieldSpec(
        "gold", "Starting gold", "Start",
        "PlayerDataTwo", "resources", SPINBOX, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="gold", minimum=-2_147_483_648, maximum=2_147_483_647,
    ),
    PlayerFieldSpec(
        "pop_limit", "Population limit", "Start",
        "Map", "per_player_population_cap", SPINBOX, PlayerArrayLayout.NO_GAIA,
        minimum=0, maximum=2_147_483_647,
        fallback=("Units", "player_data_4", "population_limit"),
        tooltip="Added at scenario version 1.44; older files read the "
                "duplicate copy in Units.player_data_4 instead. Confirmed "
                "2026-08-30 by editing a real file in the AoE2:DE Scenario "
                "Editor: this is the copy the game actually displays, "
                "per-player, not Units.player_data_4, despite "
                "AoE2ScenarioParser's own PlayerManager reading and writing "
                "that copy on commit.",
    ),
    PlayerFieldSpec(
        "color", "Colour", "Start",
        "PlayerDataTwo", "resources", COMBO, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="player_color", choices=_COLOR_CHOICES,
    ),

    # -- AI -------------------------------------------------------------------
    PlayerFieldSpec(
        "human", "Player type", "AI",
        "DataHeader", "player_data_1", COMBO, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        struct_field="human", choices=_HUMAN_CHOICES,
        tooltip="Either: a human or the computer can take this slot (the game's "
                "Human stores the same value, so a Human slot shows as Either). "
                "Computer: always the AI, running the Personality below.",
    ),
    PlayerFieldSpec(
        "player_type", "AI type", "AI",
        "PlayerDataTwo", "ai_type", COMBO, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        choices=_PLAYER_TYPE_CHOICES,
        tooltip="Which kind of Personality this player has: a custom .ai "
                "script, Standard or None. Set by picking a Personality.",
    ),
    PlayerFieldSpec(
        "personality", "Personality", "AI",
        "PlayerDataTwo", "ai_names", PERSONALITY, PlayerArrayLayout.P1_TO_P8_THEN_GAIA,
        tooltip="The AI script this player runs when a computer controls it. "
                "Custom AIs come from the game's ai folder, your profile and "
                "subscribed mods.",
    ),
    PlayerFieldSpec(
        "base_priority", "Base priority", "AI",
        "Options", "per_player_base_priority", SPINBOX, PlayerArrayLayout.NO_GAIA,
        minimum=0, maximum=255,
    ),

    # -- Point of View ----------------------------------------------------
    # The only GAIA_FIRST spec -- included specifically to exercise that
    # layout on real data (see the maintainer plan).
    PlayerFieldSpec(
        "initial_view_x", "Initial camera X", "Point of View",
        "Map", "initial_player_views", SPINBOX, PlayerArrayLayout.GAIA_FIRST,
        struct_field="location_x", minimum=-2_147_483_648, maximum=2_147_483_647,
        tooltip="Added at scenario version 1.40.",
    ),
    PlayerFieldSpec(
        "initial_view_y", "Initial camera Y", "Point of View",
        "Map", "initial_player_views", SPINBOX, PlayerArrayLayout.GAIA_FIRST,
        struct_field="location_y", minimum=-2_147_483_648, maximum=2_147_483_647,
        tooltip="Added at scenario version 1.40.",
    ),
)


# The rows the in-game editor's Players tab shows for GAIA (GH #187 Step 0, tester screenshots).
GAIA_FIELDS: frozenset[str] = frozenset({
    "civilization", "architecture", "lock_civilization", "lock_personality", "starting_age",
    "food", "wood", "stone", "gold", "color", "pop_limit",
})
# pop_limit's spec layout is NO_GAIA; GAIA's copy is Map slot 8 only (GH #187 plan Amendments).
_GAIA_MAP_ONLY_FIELDS = frozenset({"pop_limit"})


def _has_gaia_slot(layout: PlayerArrayLayout) -> bool:
    try:
        layout.index_for(0)
    except ValueError:
        return False
    return True


assert {s.field_id for s in _SPECS} >= GAIA_FIELDS
assert all(
    _has_gaia_slot(s.layout) for s in _SPECS if s.field_id in GAIA_FIELDS - _GAIA_MAP_ONLY_FIELDS
)


# The Point of View pair, named once rather than spelled out at each of the
# places that key off it (the panel's buttons and the camera markers).
POV_X_FIELD = "initial_view_x"
POV_Y_FIELD = "initial_view_y"
# What an unset view stores: every unset slot across the corpus is -1, on
# both axes (blank_map and ring75 are -1 throughout).
POV_UNSET = -1


def pov_bounds(field_id: str, width: int, height: int) -> tuple[int, int]:
    """A Point of View spinbox's map range (GH #117): POV_UNSET up to the last
    tile index on that axis, X from `width` and Y from `height`.

    The specs' own int32 minimum/maximum stay as they are, since
    _is_representable() reads them: narrowing those would turn an off-map
    stored POV into a read-only label the user could not pull back in."""
    if field_id == POV_X_FIELD:
        size = width
    elif field_id == POV_Y_FIELD:
        size = height
    else:
        raise ValueError(f"{field_id!r} is not a Point of View field")
    return POV_UNSET, size - 1


def _retriever_present(
    loaded: LoadedScenario, section_name: str, retriever_name: str, struct_field: str | None = None
) -> bool:
    section = loaded._scenario.sections.get(section_name)
    if section is None:
        return False
    retriever = section.retriever_map.get(retriever_name)
    if retriever is None:
        return False
    if retriever_length(retriever) == 0:
        return False
    if struct_field is not None:
        # A struct-array retriever can itself be present and non-empty while
        # a *specific field within its struct* is a later addition -- e.g.
        # DataHeader.player_data_1 exists at every version this project
        # supports, but its entries only gain an `architecture_set` key from
        # a later structure.json than the one that adds `civilization`
        # (confirmed on a 1.37 corpus file: player_data_1 entries there hold
        # only active/civilization/cty_mode/human, no architecture_set at
        # all). Checking the retriever alone would list "architecture" as
        # present and then raise a KeyError in current_value() for every
        # player on such a file.
        entries = retriever.data
        if not entries or struct_field not in entries[0].retriever_map:
            return False
    return True


def specs_for(loaded: LoadedScenario) -> tuple[PlayerFieldSpec, ...]:
    """Every PlayerFieldSpec whose primary retriever -- or, failing that,
    its fallback -- is actually present and non-empty on `loaded`. Presence
    is read from the already-loaded data, never inferred from
    scenario_version, matching option_fields.specs_for()'s reasoning: a
    structure-version gate and an empty repeat-driven array both look like
    "0 bytes" and both mean "not on this file".
    """
    return tuple(
        spec
        for spec in _SPECS
        if _retriever_present(loaded, spec.section, spec.retriever, spec.struct_field)
        or (spec.fallback is not None and _retriever_present(loaded, *spec.fallback))
    )


def specs_for_player(loaded: LoadedScenario, player_id: int) -> tuple[PlayerFieldSpec, ...]:
    """specs_for() for P1..P8; for GAIA (0) only GAIA_FIELDS, minus pop_limit
    when its Map slot does not resolve. The panel and the write path both use
    this, so the rows shown and the targets written cannot disagree."""
    specs = specs_for(loaded)
    if player_id != 0:
        return specs
    return tuple(
        spec for spec in specs
        if spec.field_id in GAIA_FIELDS
        and (spec.field_id not in _GAIA_MAP_ONLY_FIELDS or _gaia_pop_limit_target(loaded) is not None)
    )


def current_value(loaded: LoadedScenario, spec: PlayerFieldSpec, player_id: int) -> int | str:
    """`spec`'s current raw value for `player_id` (0 = GAIA, 1..8 = P1..P8).
    Only valid for a spec that specs_for(loaded) actually returned, and only
    for a player_id spec.layout (or, on fallback, PlayerArrayLayout.NO_GAIA
    -- every fallback target is Units.player_data_4, itself NO_GAIA-shaped)
    has a slot for. GAIA's pop_limit is the exception: it reads
    Map.per_player_population_cap[8] only, and raises on a file without that
    array (GH #187).

    Returns int or str -- never a list, never a float. Population limit's
    fallback (Units.player_data_4[i].population_limit) is stored as an f32;
    every value across this project's corpus is a whole number, so a whole
    float is coerced to int and a fractional one raises, the same
    fail-fast-on-a-surprise reasoning as option_fields.current_value()'s
    scalar-only guard.
    """
    if player_id == 0 and spec.field_id in _GAIA_MAP_ONLY_FIELDS:
        if not _retriever_present(loaded, "Map", "per_player_population_cap"):
            raise ValueError(f"GAIA's {spec.field_id!r} needs Map.per_player_population_cap (1.44+)")
        section_name, retriever_name, struct_field = "Map", "per_player_population_cap", None
        layout = PlayerArrayLayout.P1_TO_P8_THEN_GAIA
    elif _retriever_present(loaded, spec.section, spec.retriever, spec.struct_field):
        section_name, retriever_name, struct_field, layout = (
            spec.section, spec.retriever, spec.struct_field, spec.layout,
        )
    elif spec.fallback is not None and _retriever_present(loaded, *spec.fallback):
        section_name, retriever_name, struct_field = spec.fallback
        layout = PlayerArrayLayout.NO_GAIA
    else:
        raise ValueError(f"{spec.field_id!r} is not present on this file and has no usable fallback")

    index = layout.index_for(player_id)
    data = loaded._scenario.sections[section_name].retriever_map[retriever_name].data
    entry = data[index]
    value = entry.retriever_map[struct_field].data if struct_field else entry

    if isinstance(value, float):
        if not value.is_integer():
            raise TypeError(
                f"{spec.field_id!r} resolved to a non-integral float {value!r} -- "
                f"current_value() only supports int/str"
            )
        value = int(value)
    if not isinstance(value, (int, str)):
        raise TypeError(
            f"{spec.field_id!r} resolved to a {type(value).__name__}, not int/str -- "
            f"current_value() only supports scalar retrievers"
        )
    return value


def shown_value(loaded: LoadedScenario, spec: PlayerFieldSpec, player_id: int) -> int | str:
    """current_value() as display and analysis read it: a legacy file's
    starting age in DE's encoding (legacy_import.shows_age_in_de()).
    Never feed it to a write: current_value() stays the raw stored value."""
    value = current_value(loaded, spec, player_id)
    if spec.field_id == "starting_age" and legacy_import.shows_age_in_de(loaded):
        return legacy_import.starting_age_to_de(value)
    return value


# GH #67: Return of Rome's civilizations, as (int id, string token, name).
# The ints index the RoR .dat's civ list (1.49/1.53 files store them); 1.56+
# files store the tokens, measured on the user's RoR samples (2026-10-16).
# Committed by hand: CARTHAGIAN and PALMYRAN are not derivable from the .dat's
# names, and PERSIAN-CIV is also AoE2's Persians token, so RoR maps by token.
ROR_CIVILIZATIONS: tuple[tuple[int, str, str], ...] = (
    (1, "EGYPTIAN-CIV", "Egyptian"),
    (2, "GREEK-CIV", "Greek"),
    (3, "BABYLONIAN-CIV", "Babylonian"),
    (4, "ASSYRIAN-CIV", "Assyrian"),
    (5, "MINOAN-CIV", "Minoan"),
    (6, "HITTITE-CIV", "Hittite"),
    (7, "PHOENICIAN-CIV", "Phoenician"),
    (8, "SUMERIAN-CIV", "Sumerian"),
    (9, "PERSIAN-CIV", "Persian"),
    (10, "SHANG-CIV", "Shang"),
    (11, "YAMATO-CIV", "Yamato"),
    (12, "CHOSON-CIV", "Choson"),
    (13, "ROMAN-CIV", "Roman"),
    (14, "CARTHAGIAN-CIV", "Carthaginian"),
    (15, "PALMYRAN-CIV", "Palmyran"),
    (16, "MACEDONIAN-CIV", "Macedonian"),
    (17, "LAC-VIET-CIV", "Lac Viet"),
)
# The 1999 game (TASK-430): its .dat's 18 civs are DE's ids 1..18, in order, with the same tokens.
AOC_CIVILIZATIONS: tuple[tuple[int, str, str], ...] = tuple(
    (civ.value, Civilization[civ.name].value, civ.name.title()) for civ in CivilizationOld if 1 <= civ.value <= 18
)
# HD Edition (TASK-431): its expansion .dat's 31 civs are DE's ids 1..31, in order, with the same tokens;
# id 20 is the .dat's "Indians", which DE renamed Hindustanis.
HD_CIVILIZATIONS: tuple[tuple[int, str, str], ...] = tuple(
    (civ.value, Civilization[civ.name].value, "Indians" if civ.value == 20 else civ.name.title())
    for civ in CivilizationOld if 1 <= civ.value <= 31
)
# Age of Empires with Rise of Rome (TASK-515): its .dat's 16 civs are Return of Rome's ids 1..16, in order
# (the .dat names Carthage and Palmyra), with RoR's tokens; RoR's Lac Viet (17) is DE's own.
AOE1_CIVILIZATIONS: tuple[tuple[int, str, str], ...] = ROR_CIVILIZATIONS[:16]
# None: the library's Civilization and CivilizationOld enums name the game's civs.
_CIVILIZATIONS_BY_GAME = games.PerGame(
    "player_fields: the game's civilizations as (id, token, name) rows, or None for the library's",
    {"aoe2": None, "ror": ROR_CIVILIZATIONS, "aoe1": AOE1_CIVILIZATIONS, "aoc": AOC_CIVILIZATIONS, "hd": HD_CIVILIZATIONS},
)


def civilizations(game: games.Game) -> tuple[tuple[int, str, str], ...] | None:
    """`game`'s own civilizations as (int id, token, name) rows, or None when
    the library's Civilization enums name them (AoE2, a data mod's civs on top)."""
    return _CIVILIZATIONS_BY_GAME.for_game(game)


def _own_civ_name(game: games.Game, value: int | str) -> str | None:
    for civ_id, token, name in civilizations(game) or ():
        if value in (civ_id, token):
            return name
    return None


def resolve_civilization_name(value: int | str) -> str:
    """Human-readable name for a raw civilization/architecture value -- an
    int (CivilizationOld) below scenario version 1.56, a str (Civilization,
    e.g. 'HUN-CIV') from 1.56 on. The game expresses an architecture style
    as a civilization id, so this covers both the "civilization" and
    "architecture" specs above. Falls back to the raw value for anything
    the dataset doesn't recognize (a modded id, RANDOM/FULL_RANDOM handled
    by name already) rather than raising -- an unrecognized row should
    display as itself, not break the panel.
    """
    own = _own_civ_name(game_dataset.game(), value)
    if own is not None:
        return own
    civ = data_mod_side.find_civ(value)
    if civ is not None:
        return data_mod_side.civ_name(civ)
    try:
        if isinstance(value, str):
            return Civilization(value).name.title()
        return CivilizationOld(value).name.title()
    except ValueError:
        return str(value)


# == write path (the maintainer plan's step 3a) ==============================
#
# Every offset below is derived, never hardcoded, from a byte offset
# scenario_io.py already trusts -- the same backward-walk technique
# descape/diplomacy_fields.py and descape/options_model.py use, plus one
# forward walk (DataHeader, the first section in decompressed_body, so no
# anchor is needed) and one special-cased route (Units.player_data_3's color
# and aok_allied_victory, below). Route per section, all measured
# byte-for-byte against every examples/ file:
#
# - DataHeader: forward from body offset 0. A backward walk would inherit
#   `filename`'s (str16) re-serialization drift; forward never crosses it,
#   since every field this module writes sits before it in DataHeader's own
#   retriever order.
# - PlayerDataTwo: backward from player_data_two_section_end. `resources` is
#   this section's own *last* retriever, so this crosses nothing else.
# - Options: backward from options_section_end (existing anchor).
# - Map: backward from terrain_block_offset, excluding `terrain_data`
#   (existing anchor, same exclusion options_model.py applies).
# - Units: backward from units_block_offset (existing anchor, already
#   verified by scenario_io._verify_units_block()).
#
# Reimplemented locally rather than importing options_model.field_offsets():
# options_model imports this module (for the additive player-edit gate), so
# the reverse import would be a cycle -- the same reason
# diplomacy_fields.py's _section_layout() is its own local walk.


@dataclass(frozen=True)
class PlayerWriteTarget:
    offset: int  # byte offset within decompressed_body
    length: int  # byte length
    codec: str  # "s32" | "u32" | "s16" | "u8" | "f32" | "c256"


@dataclass(frozen=True)
class FieldOffset:
    offset: int
    length: int


@dataclass(frozen=True)
class _Resolved:
    target: PlayerWriteTarget
    parsed_value: int | str  # the value already parsed at this exact
    # location -- verify_player_block()'s ground truth. Never re-derived
    # from decompressed_body itself, which would make the check tautological.


_CODEC_STRUCT: dict[str, struct.Struct] = {
    "u8": struct.Struct("<B"),
    "s16": struct.Struct("<h"),  # player_data_3's initial_camera_x/y (camera_fields())
    "s32": struct.Struct("<i"),
    "u32": struct.Struct("<I"),
    "f32": struct.Struct("<f"),
}

# str16's length prefix -- confirmed against AoE2ScenarioParser.helper.
# bytes_conversions.parse_val_to_bytes()'s own _combine_int_str(length=2,
# endian="little", signed=True) call for the "str" datatype family, and
# byte-for-byte round-tripped against the library's own encoder for real
# civilization ids (see the maintainer plan's civ/architecture editing
# plan). Not in _CODEC_STRUCT: unlike every other codec there, its byte
# length is not fixed, so it needs its own encode_target() branch rather
# than a plain struct.pack().
_STR16_LENGTH_STRUCT = struct.Struct("<h")

# What encode_target() will accept for a str16 target -- every real
# Civilization member, GAIA included. GAIA is excluded from
# civilization_choices() (a nonsense choice for a real player, one
# misclick away in a 64-row combo -- see that function's docstring), but
# that is a UI-level exclusion, not a wire-format one: encode_target() is
# also what verify_player_block() re-encodes GAIA's slot with to check for
# an offset shift, and GAIA's own slot is real per-file data this module
# must be able to round-trip, not reject. Computed once at import time
# since Civilization's membership is fixed. GH #67: every game's own
# tokens too (Return of Rome's), whatever game is active, so a 1.56+ RoR
# file's stored civs re-encode and its Players rows stay writable.
_ENCODABLE_CIVILIZATIONS = frozenset(m.value for m in Civilization) | frozenset(
    token for rows in _CIVILIZATIONS_BY_GAME.values() for _civ_id, token, _name in rows or ()
)
# GH #263: every civ token of a data mod put in effect in this process. It only
# grows: the token check runs again at save, undo and redo, so a mod switch with
# Players edits pending must not make those raise.
_SESSION_MOD_TOKENS: set[str] = set()


@game_dataset.on_switch
def _remember_mod_tokens() -> None:
    _SESSION_MOD_TOKENS.update(civ.token for civ in data_mod_side.civilizations() or ())


def encodable_civilizations() -> frozenset[str]:
    """The tokens a 1.56+ civilization/architecture field may hold in this process."""
    _remember_mod_tokens()
    return _ENCODABLE_CIVILIZATIONS | _SESSION_MOD_TOKENS


# Never written as its own row: player_type (ai_type) is written only as
# part of a Personality choice, never by itself (GH #126).
_NEVER_WRITABLE = frozenset({"player_type"})
# Writable, but through the personality locator and splices (GH #126 Step
# 4), never through write_targets()/verify_player_block().
_OWN_WRITE_PATH = frozenset({"personality"})
_NOT_BYTE_PATCHED = _NEVER_WRITABLE | _OWN_WRITE_PATH

# civilization/architecture are NOT in _NEVER_WRITABLE: below scenario
# version 1.56 both are a plain fixed-width u32, writable through
# _array_target()/encode_target() the same as any other Tier-1 field. At
# 1.56+ the same field becomes a variable-length str16, routed instead
# through _player_data_1_variable_target()/OptionsEditModel.serialize_
# resizes() (Step B of the civ/architecture maintainer plan) -- both
# versions are writable, they just take different paths to get there. This
# set marks which two fields need that per-file codec check at all;
# everything else always uses the fixed-stride path.
_STR16_CAPABLE_FIELDS = frozenset({"civilization", "architecture"})
# Fixed-width player_data_1 fields that still need the variable-stride walk:
# from 1.56 the array's entries differ in length, so _array_target()'s single
# stride lands wrong (or returns None) on a mixed-length file, as for `active`.
_PLAYER_DATA_1_FIXED_FIELDS = frozenset({"human"})


# Number of Players' own OptionsEditModel id. Deliberately NOT a
# "player:<field>:<player>" key and NOT a PlayerFieldSpec: it is one
# scenario-wide scalar the panel renders above its player selector, not a
# per-player row (see PlayersPanel), and one edit of it writes nine
# locations -- eight `active` flags plus FileHeader.player_count.
PLAYER_COUNT_FIELD_ID = "player_count"

# Players 1..8: what Number of Players, the active-flag walk and Diplomacy
# mean by "players" -- the same scope diplomacy_fields.py's own NUM_PLAYERS
# sets. GAIA's per-player rows are GAIA_FIELDS, keyed with player id 0.
NUM_PLAYERS = 8


def player_field_id(field_id: str, player_id: int) -> str:
    """The synthetic OptionsEditModel id for one player's one field --
    write_targets()'s own key format, factored out so options_model.py and
    viewer_options.py construct and parse it the same way rather than each
    hardcoding the "player:<field>:<player>" string."""
    return f"player:{field_id}:{player_id}"


def parse_player_field_id(key: str) -> tuple[str, int]:
    """Inverse of player_field_id(): (field_id, player_id)."""
    _, field_id, player_id = key.split(":")
    return field_id, int(player_id)

# field_id -> (section, retriever, struct_field) of a second stored copy that
# must be kept in sync with the primary (the maintainer plan's decision 4:
# "editing a mirrored field writes both copies, matching what
# AoE2ScenarioParser does on commit"). Structural: present on every DE
# structure version this project supports, so a resolution failure here
# means something is genuinely wrong and the whole field is refused (see
# _resolve_all()). Every route here is NO_GAIA-shaped for players 1..8, so
# _resolve_all() always indexes it at player_id - 1 regardless of the
# *primary* spec's own layout. `color` and `pop_limit`'s own mirrors are
# each resolved separately below (_color_mirror_target(),
# _pop_limit_mirror_target()) and treated as optional, not structural --
# see _resolve_all()'s docstring for why.
_MIRRORS: dict[str, tuple[str, str, str | None]] = {
    "food": ("Units", "player_data_4", "food_duplicate"),
    "wood": ("Units", "player_data_4", "wood_duplicate"),
    "gold": ("Units", "player_data_4", "gold_duplicate"),
    "stone": ("Units", "player_data_4", "stone_duplicate"),
}


def _codec_for(retriever) -> str:
    """The codec identifying how to pack/unpack this retriever's value, taken
    from the retriever the file was parsed with -- never a hand-written
    per-spec constant, the same rule options_model.py's _PACK_STRUCT
    docstring gives."""
    return retriever.datatype.var


def _retriever_map(loaded: LoadedScenario, section_name: str) -> dict | None:
    section = loaded._scenario.sections.get(section_name)
    return None if section is None else section.retriever_map


def _player_data_1_field_codec(loaded: LoadedScenario, struct_field: str) -> str | None:
    """The codec name (from the retriever the file was actually parsed
    with) for `struct_field` within player_data_1's first entry, or None if
    unresolvable. Shared by civilization_choices() and _resolve_all()'s
    str16 skip so both key off the exact same signal -- never
    scenario_version, matching specs_for()'s own presence-from-parsed-data
    reasoning."""
    retrievers = _retriever_map(loaded, "DataHeader")
    if retrievers is None:
        return None
    retriever = retrievers.get("player_data_1")
    if retriever is None or not retriever.data:
        return None
    field_retriever = retriever.data[0].retriever_map.get(struct_field)
    if field_retriever is None:
        return None
    return _codec_for(field_retriever)


def starting_age_choices(civ_value: object = None) -> tuple[tuple[int, str], ...]:
    """(value, label) pairs for the Starting age combo in the active game
    dataset (GH #67); under a data mod with eras, the ages of the era of the civ
    `civ_value` names (GH #263)."""
    own = _STARTING_AGES_BY_GAME.active()
    labels = data_mod_side.age_labels(civ_value)
    if labels is None:
        return own
    return tuple((value, label) for (value, _name), label in zip(own, labels, strict=True))


def unlisted_civ_shown(field_id: str, value: object, choices: tuple[tuple[int | str, str], ...]):
    """Under a data mod with civs, the choice a Civilization or Architecture combo
    selects for a stored civ the mod lacks (GH #263): the list's first civ, as the
    game's editor shows it, or Random for the architecture. The stored value is
    not written until a choice is picked. None for no mod, a civ it lists or a value already listed (Random)."""
    if not choices or data_mod_side.civilizations() is None or data_mod_side.find_civ(value) is not None:
        return None
    if any(choice == value for choice, _label in choices):
        return None
    if field_id == "civilization":
        return choices[0][0]
    return next((choice for choice, label in choices if label == "Random"), None)


def unlisted_civ_tooltip(field_id: str, value: object, choices: tuple[tuple[int | str, str], ...]) -> str:
    """Why unlisted_civ_shown() selects another choice, or ""."""
    shown = unlisted_civ_shown(field_id, value, choices)
    if shown is None:
        return ""
    stored = resolve_civilization_name(value)
    if field_id == "civilization":
        why = f"so the game's editor shows its first civilization, {dict(choices)[shown]}"
    else:
        why = "so Random is shown"
    return f"This data mod has no {stored}, {why}. The file keeps {stored} until you pick one here."


def starting_age_tooltip(civ_value: object = None) -> str:
    """Why a data mod's age names differ from the game's editor, or "" when they do not (GH #263)."""
    choices = starting_age_choices(civ_value)
    own = _STARTING_AGES_BY_GAME.active()
    if choices == own:
        return ""
    return (
        "The names this data mod shows in the game. The game's editor lists these "
        f"as {own[0][1]} to {own[-1][1]}."
    )


def civilization_choices(loaded: LoadedScenario) -> tuple[tuple[int | str, str], ...]:
    """(value, label) pairs for the Civilization/Architecture combo boxes on
    `loaded` -- CivilizationOld (int) below scenario version 1.56,
    Civilization (str) from 1.56 on, keyed off player_data_1's own resolved
    civilization codec. Architecture rides the same switch (see its own
    PlayerFieldSpec tooltip: "same int-then-string version switch as
    Civilization"), so one codec check covers both combos.

    GAIA is excluded -- a legitimate enum member but a nonsense choice for
    a real player, one misclick away in a 64-row combo. A file that stores
    GAIA as a player's civilization still displays it (PlayersPanel's
    "unknown (N)" row keeps any out-of-choice-list value visible); it just
    isn't selectable here.

    Sorted by display name for a scannable combo.
    """
    is_str16 = _player_data_1_field_codec(loaded, "civilization") == "str16"
    mod_civs = data_mod_side.playable_civs()
    if mod_civs:
        # GH #263: as the game's editor lists a mod's civs, by name with the random choices last.
        pairs = [(civ.token if is_str16 else civ.index, name) for civ, name in mod_civs]
        members = Civilization if is_str16 else CivilizationOld
        return (*pairs, (members.FULL_RANDOM.value, "Full Random"), (members.RANDOM.value, "Random"))
    own = civilizations(game_dataset.game())
    if own is not None:
        pairs = [(token if is_str16 else civ_id, name) for civ_id, token, name in own]
        # Random is the parser's own value in both encodings, as RoR files store it.
        pairs.append((Civilization.RANDOM.value if is_str16 else CivilizationOld.RANDOM.value, "Random"))
        return tuple(sorted(pairs, key=lambda pair: pair[1]))
    members = Civilization if is_str16 else CivilizationOld
    pairs = [
        (member.value, member.name.replace("_", " ").title())
        for member in members
        if member.name != "GAIA"
    ]
    pairs.sort(key=lambda pair: pair[1])
    return tuple(pairs)


def _struct_field_offset(entry, struct_field: str) -> tuple[int, int, int] | None:
    """(byte offset, byte length, total entry length as this walk computes
    it) for `struct_field` within one already-parsed struct entry, walking
    its own retriever_map forward in declared order -- the field's real
    position, never assumed. Always walks the *whole* entry rather than
    stopping at struct_field, so the third element (a caller's own
    span-check against entry.byte_length) is available even when
    struct_field sits near the start. None if the field is absent from this
    entry."""
    pos = 0
    field_pos = None
    field_len = None
    for name, retriever in entry.retriever_map.items():
        length = retriever_length(retriever)
        if name == struct_field:
            field_pos = pos
            field_len = length
        pos += length
    if field_pos is None:
        return None
    return field_pos, field_len, pos


def _forward_offsets(retriever_map, wanted: frozenset[str]) -> tuple[dict[str, FieldOffset], int]:
    """Byte offset+length of every name in `wanted`, walking forward from
    position 0 through retriever_map in its own declared order -- the
    DataHeader route above. Also returns the position after the *last*
    retriever walked -- the section's own consumed length as this walk
    computes it, for a caller's span-check against a trusted parse-time
    count."""
    offsets: dict[str, FieldOffset] = {}
    pos = 0
    for name, retriever in retriever_map.items():
        length = retriever_length(retriever)
        if name in wanted:
            offsets[name] = FieldOffset(pos, length)
        pos += length
    return offsets, pos


def _backward_offsets(
    retriever_map, anchor: int, wanted: frozenset[str], exclude: frozenset[str] = frozenset()
) -> dict[str, FieldOffset] | None:
    """Byte offset+length of whichever of `wanted` this file's version
    actually has, walking backward from `anchor` in reverse declared order
    and skipping `exclude` entirely -- the Options/Map/Units/PlayerDataTwo
    routes above. Partial is expected and fine (per_player_base_priority is
    a later addition than per_player_starting_age, matching
    options_model.field_offsets()'s own per-field, not all-or-nothing,
    result); a specific missing name is _array_target()'s problem, not this
    walk's. None only if `anchor` itself is untrusted."""
    if anchor < 0:
        return None
    names = [name for name in retriever_map if name not in exclude]
    offsets: dict[str, FieldOffset] = {}
    pos = anchor
    remaining = set(wanted)
    for name in reversed(names):
        length = retriever_length(retriever_map[name])
        pos -= length
        if name in remaining:
            offsets[name] = FieldOffset(pos, length)
            remaining.discard(name)
            if not remaining:
                break
    return offsets


_DATA_HEADER_WANTED = frozenset({
    "tribe_names", "string_table_player_names",
    "per_player_lock_civilization", "per_player_lock_personality",
    # player_data_1: civilization/architecture's own array base. The plan
    # this module implements filed this addition under its Step B (the
    # 1.56+ variable-stride locator), but it turns out to be a load-bearing
    # prerequisite for Step A too -- _array_target() cannot resolve either
    # field's u32 form below 1.56 without player_data_1's own base being in
    # this set (confirmed empirically: without it, _array_target() returns
    # None for civilization/architecture on every file, pre- or post-1.56,
    # since it looks up bases["player_data_1"] regardless of struct_field).
    # The forward walk already crosses player_data_1 to reach
    # per_player_lock_civilization/_personality either way, so recording
    # its own base here is free.
    "player_data_1",
})


def _data_header_bases(loaded: LoadedScenario) -> dict[str, FieldOffset] | None:
    """DataHeader's own Tier-1 array offsets, forward-walked from body
    offset 0. Span-checked against section.byte_length -- the section's own
    trusted parse-time total, recorded while parsing the real file
    (AoE2FileSection.set_data_from_generator), unlike retriever_length()'s
    get_data_as_bytes()-based figure, which re-serializes and so could
    drift on a str16 field (player_data_1's civilization/architecture_set)
    this walk has to cross to reach per_player_lock_civilization/
    _personality."""
    retrievers = _retriever_map(loaded, "DataHeader")
    if retrievers is None:
        return None
    offsets, total = _forward_offsets(retrievers, _DATA_HEADER_WANTED)
    if total != loaded._scenario.sections["DataHeader"].byte_length:
        return None
    # Partial is fine and expected -- per_player_lock_personality is a 1.53+
    # addition and tribe_names/string_table_player_names/
    # per_player_lock_civilization are older, so an early file legitimately
    # has some of _DATA_HEADER_WANTED and not others. _array_target()
    # already handles one missing retriever_name per-field; failing the
    # whole walk here would wipe out fields that resolved just fine.
    return offsets


def _player_data_two_bases(loaded: LoadedScenario) -> dict[str, FieldOffset] | None:
    retrievers = _retriever_map(loaded, "PlayerDataTwo")
    if retrievers is None:
        return None
    return _backward_offsets(retrievers, loaded.player_data_two_section_end, frozenset({"resources"}))


_OPTIONS_WANTED = frozenset({"per_player_starting_age", "per_player_base_priority"})


def _options_bases(loaded: LoadedScenario) -> dict[str, FieldOffset] | None:
    retrievers = _retriever_map(loaded, "Options")
    if retrievers is None:
        return None
    return _backward_offsets(retrievers, loaded.options_section_end, _OPTIONS_WANTED)


_MAP_WANTED = frozenset({"per_player_population_cap", "initial_player_views"})
_MAP_EXCLUDE = frozenset({"terrain_data"})


def _map_bases(loaded: LoadedScenario) -> dict[str, FieldOffset] | None:
    retrievers = _retriever_map(loaded, "Map")
    if retrievers is None:
        return None
    return _backward_offsets(retrievers, loaded.terrain_block_offset, _MAP_WANTED, exclude=_MAP_EXCLUDE)


# units_block_offset is the *start* of players_units, the section's own
# last retriever on every DE version (v1.21 declares two after it, so this
# walk misplaces player_data_4 there and verify_player_block() fails closed) -- not "one
# past the section's end" the way player_data_two_section_end/
# options_section_end are. players_units must be excluded from the reversed
# walk entirely, the same reason Map excludes terrain_data above: the
# anchor already positions us right after player_data_3, one retriever
# before players_units itself.
_UNITS_EXCLUDE = frozenset({"players_units"})


def _units_bases(loaded: LoadedScenario) -> dict[str, FieldOffset] | None:
    retrievers = _retriever_map(loaded, "Units")
    if retrievers is None:
        return None
    return _backward_offsets(
        retrievers, loaded.units_block_offset, frozenset({"player_data_4"}), exclude=_UNITS_EXCLUDE
    )


_SECTION_BASES = {
    "DataHeader": _data_header_bases,
    "PlayerDataTwo": _player_data_two_bases,
    "Options": _options_bases,
    "Map": _map_bases,
    "Units": _units_bases,
}


def _array_target(
    loaded: LoadedScenario, section: str, retriever_name: str, struct_field: str | None, index: int
) -> _Resolved | None:
    """One player's byte-patchable location within (section, retriever_name)
    -- optionally inside a struct_field -- for every route above except
    player_data_3.color (see _color_mirror_target). Element count and
    stride come from the retriever's own parsed length and entry count,
    never assumed 16 or 8 (per_player_base_priority is 8-wide)."""
    bases = _SECTION_BASES[section](loaded)
    if bases is None or retriever_name not in bases:
        return None
    base = bases[retriever_name]
    retriever = loaded._scenario.sections[section].retriever_map[retriever_name]
    count = len(retriever.data)
    if count == 0 or base.length % count != 0 or not 0 <= index < count:
        return None
    stride = base.length // count
    elem_offset = base.offset + stride * index

    if struct_field is None:
        value = retriever.data[index]
        return _Resolved(PlayerWriteTarget(elem_offset, stride, _codec_for(retriever)), value)

    entry = retriever.data[index]
    located = _struct_field_offset(entry, struct_field)
    if located is None:
        return None
    field_pos, field_len, _total = located
    field_retriever = entry.retriever_map[struct_field]
    return _Resolved(
        PlayerWriteTarget(elem_offset + field_pos, field_len, _codec_for(field_retriever)),
        field_retriever.data,
    )


def _variable_stride_target(
    array_start: int, entries: list, index: int, struct_field: str
) -> _Resolved | None:
    """One entry's `struct_field` location within a variable-stride struct
    array -- entries that can differ in byte length from each other, so no
    single `stride` (unlike `_array_target()`) can locate them. `array_start`
    is the array's own first byte within decompressed_body, already trusted
    by the caller; this function only walks *within* it.

    Each entry's own start is the sum of every *earlier* entry's own
    trusted `byte_length` (parse-time, never a re-serialization). Only the
    chosen entry's own fields are then walked forward (`_struct_field_offset()`,
    which does re-serialize via `retriever_length()`), and only trusted if
    that sum equals the entry's own `byte_length` exactly -- the span check
    that would catch a variable-length field's re-serialization drifting
    from what was actually parsed.

    Generalized from what was originally player_data_3.color's own
    one-off route (the maintainer plan's civ/architecture editing plan,
    Step B1) so player_data_1's civilization/architecture_set -- str16 from
    scenario version 1.56 -- can be reached the same way, with one locator
    for both rather than two.
    """
    if not 0 <= index < len(entries):
        return None
    entry_start = array_start + sum(e.byte_length for e in entries[:index])
    entry = entries[index]

    located = _struct_field_offset(entry, struct_field)
    if located is None:
        return None
    field_pos, field_len, total = located
    if total != entry.byte_length:
        return None
    field_retriever = entry.retriever_map[struct_field]
    return _Resolved(
        PlayerWriteTarget(entry_start + field_pos, field_len, _codec_for(field_retriever)),
        field_retriever.data,
    )


def _color_mirror_target(loaded: LoadedScenario, player_id: int) -> _Resolved | None:
    """Units.player_data_3[player_id-1].color -- the mirror decision 4 wants
    kept in sync with the primary (PlayerDataTwo.resources.player_color),
    per AoE2ScenarioParser's own player_data_three.py: "Duplicates, only
    here so they're replaced in the scenario file. In case it impacts
    gameplay." Confirmed in sync with the primary on all 20 examples/ files.

    Reached differently from every other target in this module (before
    civilization/architecture joined it -- see _player_data_1_variable_target()):
    player_data_3 is variable-length (constant_name is a str16, and
    diplomacy_for_interaction/diplomacy_for_ai_system are themselves
    variably-repeated), so there is no trusted end-of-section anchor to
    walk backward from the way resources/player_data_4 do. Instead:
    player_data_3 sits immediately before players_units with nothing
    between them in every DE structure version, so units_block_offset
    (players_units' own trusted start) minus player_data_3's total
    retriever_length() -- itself the sum of each entry's own trusted
    byte_length, never a re-serialization -- is player_data_3's own start.
    Measured against all 20 examples/ files: holds byte-for-byte on every
    entry of every file.
    """
    return _player_data_3_target(loaded, player_id, "color")


def _player_data_3_target(loaded: LoadedScenario, player_id: int, struct_field: str) -> _Resolved | None:
    """Units.player_data_3[player_id-1].<struct_field>, located the way
    _color_mirror_target()'s docstring describes. None on a file whose
    Units block is not write-supported or whose entry does not span-check."""
    if not loaded.units_write_supported:
        return None
    retrievers = _retriever_map(loaded, "Units")
    if retrievers is None:
        return None
    retriever = retrievers.get("player_data_3")
    if retriever is None or not retriever.data:
        return None
    array_start = loaded.units_block_offset - retriever_length(retriever)
    if array_start < 0:
        return None
    return _variable_stride_target(array_start, retriever.data, player_id - 1, struct_field)


def aok_allied_victory_mirror_targets(loaded: LoadedScenario) -> dict[int, PlayerWriteTarget] | None:
    """{player_id: target} for Units.player_data_3[player_id-1].aok_allied_victory,
    players 1..8: the second stored copy of Diplomacy's
    per_player_allied_victory, which AoE2ScenarioParser writes from the same
    value on commit, and which AoE2:DE rewrites from the Diplomacy copy on
    save (tests/fixtures/test_map_game_resave.aoe2scenario). In sync with the
    Diplomacy copy across the corpus, pinned by
    tests/test_diplomacy_write_path.py. Structural, unlike color's optional
    mirror: an allied-victory edit writes both copies or neither, so this is
    all-or-nothing and self-verifying (each target must reproduce its parsed
    value from the body's own bytes). None when any player fails, which takes the
    allied-victory cells, and only them, out of the write path."""
    body = loaded.decompressed_body
    targets: dict[int, PlayerWriteTarget] = {}
    for player_id in range(1, NUM_PLAYERS + 1):
        resolved = _player_data_3_target(loaded, player_id, "aok_allied_victory")
        if resolved is None:
            return None
        t = resolved.target
        try:
            expected = encode_target(t, resolved.parsed_value)
        except ValueError:
            return None
        if t.offset < 0 or body[t.offset : t.offset + t.length] != expected:
            return None
        targets[player_id] = t
    return targets


@dataclass(frozen=True)
class CameraField:
    """One stored camera coordinate a map resize must keep on the map."""

    target: PlayerWriteTarget
    axis: str  # "x" (bounded by map_width) or "y" (map_height)
    value: int | float  # as parsed, and confirmed against the body's bytes


_PLAYER_DATA_3_CAMERAS = (
    ("editor_camera_x", "x"), ("editor_camera_y", "y"),
    ("initial_camera_x", "x"), ("initial_camera_y", "y"),
)


def camera_fields(loaded: LoadedScenario) -> tuple[CameraField, ...] | None:
    """Every camera coordinate stored in `loaded` that this module can locate:
    Units.player_data_3's editor_camera_x/y (f32) and initial_camera_x/y
    (s16) for each entry, located the way _color_mirror_target() locates
    `color` (only on a units_write_supported file), and Map.initial_player_views'
    location_x/y (s32) for each entry (absent before 1.40).

    None when any located field does not reproduce its parsed value from the
    body's own bytes: the walk is then off somewhere, so no camera is safe
    to patch."""
    fields: list[CameraField] = []
    retrievers = _retriever_map(loaded, "Units")
    pd3 = retrievers.get("player_data_3") if retrievers is not None else None
    if loaded.units_write_supported and pd3 is not None and pd3.data:
        array_start = loaded.units_block_offset - retriever_length(pd3)
        if array_start < 0:
            return None
        for index in range(len(pd3.data)):
            for name, axis in _PLAYER_DATA_3_CAMERAS:
                resolved = _variable_stride_target(array_start, pd3.data, index, name)
                if resolved is None:
                    return None
                fields.append(CameraField(resolved.target, axis, resolved.parsed_value))
    views = _retriever_map(loaded, "Map")
    views = views.get("initial_player_views") if views is not None else None
    if views is not None and views.data:
        for index in range(len(views.data)):
            for name, axis in (("location_x", "x"), ("location_y", "y")):
                resolved = _array_target(loaded, "Map", "initial_player_views", name, index)
                if resolved is None:
                    return None
                fields.append(CameraField(resolved.target, axis, resolved.parsed_value))
    body = loaded.decompressed_body
    for field in fields:
        t = field.target
        try:
            expected = encode_target(t, field.value)
        except ValueError:
            return None
        if t.offset < 0 or body[t.offset : t.offset + t.length] != expected:
            return None
    return tuple(fields)


def _player_data_1_variable_target(
    loaded: LoadedScenario, struct_field: str, player_id: int
) -> _Resolved | None:
    """civilization/architecture_set's own location within player_data_1 on
    a 1.56+ file, where the array is variable-stride (str16 fields make
    entries differ in byte length). Unlike player_data_3, player_data_1's
    own base offset IS already trusted -- `_data_header_bases()` resolves
    it via `_DATA_HEADER_WANTED`, span-checked against DataHeader's own
    parse-time `byte_length` -- so this is the simpler of the two callers
    of `_variable_stride_target()`."""
    bases = _data_header_bases(loaded)
    if bases is None or "player_data_1" not in bases:
        return None
    base = bases["player_data_1"]
    retrievers = _retriever_map(loaded, "DataHeader")
    if retrievers is None:
        return None
    retriever = retrievers.get("player_data_1")
    if retriever is None or not retriever.data:
        return None
    index = PlayerArrayLayout.P1_TO_P8_THEN_GAIA.index_for(player_id)
    return _variable_stride_target(base.offset, retriever.data, index, struct_field)


# field_id -> struct_field within a player_data_1 entry, for the two str16
# fields -- kept as an internal detail here (rather than something a caller
# like options_model.py has to know) the same way _MIRRORS keeps its own
# routes internal.
_PLAYER_DATA_1_STRUCT_FIELD = {"civilization": "civilization", "architecture": "architecture_set"}


def player_data_1_splice(
    loaded: LoadedScenario, edits: Sequence[tuple[int, str, str]], body: bytes | None = None
) -> tuple[int, int, bytes] | None:
    """(start, end, replacement) for the WHOLE player_data_1 array within
    decompressed_body, with `edits` -- (player_id, field_id, new_value)
    triples, field_id "civilization" or "architecture" -- substituted into
    each entry's bytes. One region, one delta, covering every entry
    regardless of how many `edits` touches, because a length change to one
    entry's str16 field shifts every later entry within the array (the
    maintainer plan's B3: "Emit one replacement for the whole
    player_data_1 block, not one per field").

    **Never rebuilds an entry from structure.json defaults** -- copies each
    entry's own bytes out of `body` and only overwrites the edited field's
    span, exactly the way _matches() reads ground truth elsewhere in this
    module. This matters concretely: every real 1.56+ corpus file holds
    `str_sign1`/`str_sign2` as `2656` (`0x0A60`), while every
    1.56/1.57/1.58 structure.json declares a default of `2565` (`0x0A05`)
    for those same fields -- rebuilding from defaults would silently
    corrupt every entry this function touches.

    `body` defaults to `loaded.decompressed_body`, but the write path
    passes the *partially patched* body instead, and must: Number of
    Players patches `active` inside this very array through
    serialize_patches(), and reading the original bytes here would rebuild
    the array without that patch and silently discard it. Every offset
    used is a load-time one, which stays valid because every step that can
    change the body's length (the Units/Triggers assembly, the Messages
    splice) sits after this array and runs before this splice.

    A single entry with two edits (both civilization and architecture
    edited for the same player in one save) applies them in descending
    on-disk offset order, computed from the entry's ORIGINAL structure --
    civilization always sits before architecture_set, but this does not
    hardcode that: it re-derives each edit's offset from
    `_struct_field_offset()` before applying any of them, then applies the
    rightmost edit first, so replacing one field's bytes (which may grow
    or shrink) never invalidates an offset already computed for another
    field in the same entry.

    None if player_data_1's own base offset can't be resolved, or if any
    edit's entry/field can't be located, or if the array's total measured
    length disagrees with its trusted `base.length` (the span check that
    would catch drift before ever producing a corrupt splice) -- fails
    closed the same way every other target resolver here does. The caller
    (OptionsEditModel.serialize_resizes()) is expected to have already
    confirmed players_write_supported() and to call this only when `edits`
    is non-empty.
    """
    bases = _data_header_bases(loaded)
    if bases is None or "player_data_1" not in bases:
        return None
    base = bases["player_data_1"]
    retrievers = _retriever_map(loaded, "DataHeader")
    if retrievers is None:
        return None
    retriever = retrievers.get("player_data_1")
    if retriever is None or not retriever.data:
        return None
    entries = retriever.data
    if sum(e.byte_length for e in entries) != base.length:
        return None

    by_index: dict[int, list[tuple[str, str]]] = {}
    for player_id, field_id, value in edits:
        struct_field = _PLAYER_DATA_1_STRUCT_FIELD[field_id]
        index = PlayerArrayLayout.P1_TO_P8_THEN_GAIA.index_for(player_id)
        by_index.setdefault(index, []).append((struct_field, value))

    if body is None:
        body = loaded.decompressed_body
    out = bytearray()
    pos = base.offset
    for i, entry in enumerate(entries):
        entry_bytes = bytearray(body[pos : pos + entry.byte_length])
        field_edits = []
        for struct_field, value in by_index.get(i, ()):
            located = _struct_field_offset(entry, struct_field)
            if located is None:
                return None
            field_pos, field_len, total = located
            if total != entry.byte_length:
                return None
            field_edits.append((field_pos, field_len, value))
        field_edits.sort(key=lambda e: e[0], reverse=True)
        for field_pos, field_len, value in field_edits:
            entry_bytes[field_pos : field_pos + field_len] = _encode_str16(value)
        out += entry_bytes
        pos += entry.byte_length

    return base.offset, base.offset + base.length, bytes(out)


# -- Number of Players ------------------------------------------------------


def _active_flag_resolved(loaded: LoadedScenario) -> tuple[_Resolved, ...] | None:
    """One _Resolved per player 1..NUM_PLAYERS for
    DataHeader.player_data_1[i].active, in player order. None if any of the
    eight cannot be located.

    Routed through _player_data_1_variable_target(), never _array_target():
    player_data_1 is variable-stride from scenario version 1.56 on (its
    civilization/architecture_set fields are str16, so entries genuinely
    differ in byte length -- measured at 34..48 bytes within a single
    file), and _array_target()'s single `base.length // count` stride is
    wrong there. The variable-stride walk is correct for the fixed-stride
    versions too, since it sums each entry's own trusted byte_length rather
    than assuming anything, so one route covers every version. `active` is
    the entry's first retriever, so it is reached without crossing either
    str16 field either way.
    """
    resolved = []
    for player_id in range(1, NUM_PLAYERS + 1):
        item = _player_data_1_variable_target(loaded, "active", player_id)
        if item is None:
            return None
        resolved.append(item)
    return tuple(resolved)


def player_count_targets(loaded: LoadedScenario) -> tuple[PlayerWriteTarget, ...] | None:
    """The eight `active` flag targets Number of Players writes, in player
    order (index 0 is P1). None if they cannot all be located.

    Only the body half of this field: FileHeader.player_count is the other
    half, and lives outside decompressed_body entirely -- see
    scenario_io.LoadedScenario.header_player_count_span. Only meaningful
    once verify_player_count_block() has returned True.
    """
    resolved = _active_flag_resolved(loaded)
    return None if resolved is None else tuple(r.target for r in resolved)


def encode_player_count(targets: Sequence[PlayerWriteTarget], count: int) -> list[bytes]:
    """The bytes each of `targets` holds for a scenario with `count`
    players: 1 for the first `count` slots, 0 for the rest.

    This is what makes Number of Players a *prefix* writer -- see
    defined_player_ids()'s own docstring for why that differs from how the
    unedited count is read.
    """
    return [
        encode_target(target, 1 if i < count else 0) for i, target in enumerate(targets)
    ]


def verify_player_count_block(loaded: LoadedScenario) -> bool:
    """True iff Number of Players' whole write surface can be trusted:
    every `active` flag's computed offset reproduces the value already
    parsed there, FileHeader.player_count's own span resolved, and the
    stored header count already equals the count of active flags among
    players 1..NUM_PLAYERS.

    A gate of its own rather than a clause inside verify_player_block(),
    which is what every *other* Players mode row rides. The two genuinely
    come apart on real files: the FileHeader forward walk does not
    reconcile on a scenario version 1.37 corpus file, which must leave
    Number of Players read-only there without greying out the eleven other
    editable rows on that same file.

    The coupling check is not a rubber stamp either -- it is the premise
    the write itself rests on (one value, two buffers). A file whose two
    copies already disagreed would have one of them silently "corrected"
    by any edit here, so it is refused instead.
    """
    resolved = _active_flag_resolved(loaded)
    if resolved is None:
        return False
    start, end = loaded.header_player_count_span
    if start < 0 or end > len(loaded.header_bytes):
        return False

    body = loaded.decompressed_body
    for item in resolved:
        target = item.target
        if target.offset < 0 or target.offset + target.length > len(body):
            return False
        try:
            expected = encode_target(target, item.parsed_value)
        except ValueError:
            return False
        if body[target.offset : target.offset + target.length] != expected:
            return False

    header_count = int.from_bytes(loaded.header_bytes[start:end], "little")
    return header_count == sum(1 for item in resolved if item.parsed_value)


def defined_player_ids(
    loaded: LoadedScenario, pending: Mapping[str, int | str] | None = None
) -> list[int]:
    """Player numbers (1..NUM_PLAYERS) this scenario defines, in ascending
    order.

    Moved here from descape/diplomacy_fields.py, which owned it while
    Players mode could only read this count -- now that Number of Players
    edits it, the reader belongs beside the write path that changes it, and
    `pending` is how a caller asks for the count *as edited* rather than as
    stored.

    **The two branches make different guarantees, deliberately.** Read from
    the file (`pending` absent or carrying no count edit), this reads each
    DataHeader.player_data_1[i].active flag on its own and does not assume
    the active set is a contiguous prefix of 1..8 -- every corpus file
    measured happens to be one, but a sparse file would still resolve to
    real player numbers rather than the wrong ones. Read from a pending
    edit, the result is necessarily `range(1, count + 1)`: Number of
    Players is a single count, so committing one rewrites the flags into a
    prefix (see encode_player_count()). Editing the count on a
    hypothetical sparse file therefore normalises it, which is the
    in-game editor's own behaviour for this control.

    Read from DataHeader rather than FileHeader.player_count, which lives
    in header_bytes -- a buffer this app writes back verbatim except for
    the specific fields it patches. Verified working on every examples/
    file, including pre-1.53 versions where DataHeader.gaia_player_index
    does not yet exist, since this reader does not depend on it.

    `pending` is OptionsEditModel.pending_values() verbatim -- the same
    dict viewer_options.py already filters by key prefix for per-player rows, so
    callers need no second convention.
    """
    if pending is not None and PLAYER_COUNT_FIELD_ID in pending:
        return list(range(1, int(pending[PLAYER_COUNT_FIELD_ID]) + 1))
    player_data_1 = loaded._scenario.sections["DataHeader"].retriever_map["player_data_1"].data
    return [
        i + 1
        for i, entry in enumerate(player_data_1[:NUM_PLAYERS])
        if entry.retriever_map["active"].data
    ]


def defined_player_count(
    loaded: LoadedScenario, pending: Mapping[str, int | str] | None = None
) -> int:
    """Number of players this scenario defines (2..8 across every corpus
    file measured) -- see defined_player_ids() for the read path, the
    pending-edit branch, and why DataHeader rather than FileHeader."""
    return len(defined_player_ids(loaded, pending))


def _pop_limit_mirror_target(loaded: LoadedScenario, player_id: int) -> _Resolved | None:
    """Map.per_player_population_cap[player_id-1] -- pop_limit's mirror,
    kept separate from _MIRRORS (unlike food/wood/gold/stone's) because it
    is genuinely absent pre-1.44, by design, not a resolution failure: the
    write path's own structural primary is Units.player_data_4 (present on
    every version, see _resolve_all()'s pop_limit special case below), so a
    pre-1.44 file simply has nothing to mirror into and pop_limit must stay
    writable through its primary alone.

    Deliberately the *opposite* of what current_value() reads first:
    confirmed in-game 2026-08-30 that the real Scenario Editor displays
    (and presumably the game reads) this Map copy, not player_data_4's --
    despite AoE2ScenarioParser's own PlayerManager reading/writing
    player_data_4. current_value()'s primary/fallback order was corrected
    to match; the write path keeps player_data_4 structural regardless,
    since both copies are written whenever both resolve, so which one is
    "primary" for writing doesn't change what ends up on disk -- only
    which one survives alone on a pre-1.44 file, where player_data_4 must,
    since Map doesn't exist yet to read at all."""
    return _array_target(loaded, "Map", "per_player_population_cap", None, player_id - 1)


def _gaia_pop_limit_target(loaded: LoadedScenario) -> _Resolved | None:
    """GAIA's pop_limit: Map.per_player_population_cap[8], which is shaped like
    P1_TO_P8_THEN_GAIA. No player_data_4 copy (8 entries, no GAIA); None pre-1.44."""
    index = PlayerArrayLayout.P1_TO_P8_THEN_GAIA.index_for(0)
    return _array_target(loaded, "Map", "per_player_population_cap", None, index)


def _resolve_all(loaded: LoadedScenario) -> dict[str, tuple[_Resolved, ...]]:
    """{f"player:{field_id}:{player_id}": (primary, *mirrors)} for every
    writable Tier-1 spec and every player 1..8, plus GAIA (player_id 0) for
    GAIA_FIELDS only (GH #187). GAIA gets no mirror: Units.player_data_4 and
    player_data_3 hold no GAIA copy. Its pop_limit is Map slot 8 alone
    (_gaia_pop_limit_target()).

    A spec whose primary target cannot be resolved is omitted entirely. A
    spec with a *structural* mirror (food/wood/gold/stone, from _MIRRORS)
    that cannot be resolved is also omitted entirely -- a half-written
    mirrored pair, silently leaving the two copies out of sync, is worse
    than an unwritable field. `color` and `pop_limit`'s own mirrors are
    different: each is one specific corpus fact (player_data_3 has no fixed
    shape at all; the Map array is version-gated by design, not failure),
    not a structural guarantee the way the others are, so a file where
    either fails to resolve still gets a writable row through its primary
    alone.

    pop_limit is also the one spec where the write path's own primary
    isn't `spec.section`/`spec.retriever`/`spec.struct_field`: that route
    is Map.per_player_population_cap, chosen because current_value() reads
    it first (confirmed 2026-08-30 as what the real game displays), but
    Map is version-gated (1.44+) and would make pop_limit unwritable on
    every earlier file if used as the write path's structural target too.
    Units.player_data_4 (present on every version) stays the write path's
    primary regardless of which one reads first -- see
    _pop_limit_mirror_target()'s own docstring.
    """
    out: dict[str, tuple[_Resolved, ...]] = {}
    for spec in specs_for(loaded):
        if spec.field_id in _NOT_BYTE_PATCHED:
            continue
        is_str16 = (
            spec.field_id in _STR16_CAPABLE_FIELDS
            and _player_data_1_field_codec(loaded, spec.struct_field) == "str16"
        )
        for player_id in range(9):
            if player_id == 0:
                if spec.field_id not in GAIA_FIELDS:
                    continue
                if spec.field_id in _GAIA_MAP_ONLY_FIELDS:
                    primary = _gaia_pop_limit_target(loaded)
                elif is_str16:
                    primary = _player_data_1_variable_target(loaded, spec.struct_field, 0)
                else:
                    primary = _array_target(
                        loaded, spec.section, spec.retriever, spec.struct_field, spec.layout.index_for(0)
                    )
                if primary is not None:
                    out[player_field_id(spec.field_id, 0)] = (primary,)
                continue
            index = spec.layout.index_for(player_id)
            if spec.field_id == "pop_limit":
                primary = _array_target(loaded, "Units", "player_data_4", "population_limit", index)
            elif is_str16 or spec.field_id in _PLAYER_DATA_1_FIXED_FIELDS:
                # Variable-stride: player_data_1's own entries differ in
                # byte length from each other, so _array_target()'s single
                # `stride` cannot locate them -- see
                # _player_data_1_variable_target() (Step B1).
                primary = _player_data_1_variable_target(loaded, spec.struct_field, player_id)
            else:
                primary = _array_target(loaded, spec.section, spec.retriever, spec.struct_field, index)
            if primary is None:
                continue
            resolved = [primary]

            mirror_route = _MIRRORS.get(spec.field_id)
            if mirror_route is not None:
                mirror = _array_target(loaded, *mirror_route, player_id - 1)
                if mirror is None:
                    continue
                resolved.append(mirror)

            if spec.field_id == "color":
                optional = _color_mirror_target(loaded, player_id)
            elif spec.field_id == "pop_limit":
                optional = _pop_limit_mirror_target(loaded, player_id)
            else:
                optional = None
            if optional is not None:
                resolved.append(optional)

            out[player_field_id(spec.field_id, player_id)] = tuple(resolved)
    return out


def write_targets(loaded: LoadedScenario) -> dict[str, tuple[PlayerWriteTarget, ...]]:
    """{f"player:{field_id}:{player_id}": (primary, *mirrors)} -- the public
    entry point _resolve_all() backs. Targets[0] is always the primary (the
    one current_value() reads); the rest are the mirrors decision 4
    requires. Only meaningful once verify_player_block() has returned True
    for this file -- see that function."""
    return {key: tuple(r.target for r in resolved) for key, resolved in _resolve_all(loaded).items()}


def verify_player_block(loaded: LoadedScenario) -> bool:
    """True iff every Tier-1 write target -- primary, every mirror, and (for
    every P1_TO_P8_THEN_GAIA-layout spec) GAIA's slot at index 8 --
    reproduces exactly the value already parsed there. All-or-
    nothing across the whole per-player write surface, matching
    options_write_supported()/diplomacy_write_supported(): a partial write
    surface would offer some rows and silently drop others on a file where
    the walk half-worked, with no way for a user to tell those apart.

    The GAIA slot check exists because per-player arrays of identical
    values (e.g. every player on Dark Age) compare equal at a shifted
    offset -- GAIA's own slot generally differs from P1..P8's, which makes
    it the cheapest real shift detector available. For GAIA_FIELDS that slot
    is a written target since GH #187, checked through _resolve_all(); any
    other P1_TO_P8_THEN_GAIA spec keeps a read-only sentinel there.

    Fails closed (False) on an untrusted anchor, on units_write_supported
    being False, or on an empty target set -- never on a comparison it
    never made.
    """
    if not loaded.units_write_supported:
        return False
    resolved = _resolve_all(loaded)
    if not resolved:
        return False

    body = loaded.decompressed_body

    def _matches(item: _Resolved) -> bool:
        target = item.target
        if target.offset < 0 or target.offset + target.length > len(body):
            return False
        try:
            expected = encode_target(target, item.parsed_value)
        except ValueError:
            return False
        return body[target.offset : target.offset + target.length] == expected

    for entries in resolved.values():
        if not all(_matches(item) for item in entries):
            return False

    for spec in specs_for(loaded):
        if spec.field_id in _NOT_BYTE_PATCHED or spec.layout is not PlayerArrayLayout.P1_TO_P8_THEN_GAIA:
            continue
        if spec.field_id in GAIA_FIELDS:
            # A GAIA_FIELDS slot is a real target now, already matched above.
            if player_field_id(spec.field_id, 0) not in resolved:
                return False
            continue
        if spec.field_id in _PLAYER_DATA_1_FIXED_FIELDS or (
            spec.field_id in _STR16_CAPABLE_FIELDS and _player_data_1_field_codec(loaded, spec.struct_field) == "str16"
        ):
            # Step B: with the variable-stride locator able to reach index
            # 8, this is a *stronger* shift detector than for the
            # fixed-width fields above -- a wrong entry offset in a
            # variable-stride array lands mid-string, not on a plausible
            # integer. Unreached while civilization/architecture are GAIA_FIELDS.
            # `human` (GH #126) takes it on every version: _array_target()
            # returns None on a mixed-length file, which would fail the whole tab.
            gaia = _player_data_1_variable_target(loaded, spec.struct_field, 0)
        else:
            gaia = _array_target(loaded, spec.section, spec.retriever, spec.struct_field, 8)
        if gaia is None or not _matches(gaia):
            return False

    return True


def _encode_str16(value: int | str) -> bytes:
    """`[int16 LE, signed] payload length + payload (UTF-8, no trailing
    NUL)` for a civilization/architecture value -- factored out of
    encode_target() so player_data_1_splice() can call it directly without
    constructing a throwaway PlayerWriteTarget just to reach this branch.
    See encode_target()'s own docstring for the format's provenance and
    the GAIA-inclusion rationale."""
    if not isinstance(value, str) or value not in encodable_civilizations():
        raise ValueError(f"{value!r} is not a real Civilization, Return of Rome or data mod civ token")
    payload = value.encode("utf-8")
    return _STR16_LENGTH_STRUCT.pack(len(payload)) + payload


def encode_target(target: PlayerWriteTarget, value: int | str) -> bytes:
    """The bytes `target` would hold for `value`.

    `c256` goes through AoE2ScenarioParser's own fixed_chars_to_bytes()/
    settings.MAIN_CHARSET, never a hand-rolled codec -- raises if the
    encoded text does not fit the slot exactly, rather than silently
    producing the wrong length (fixed_chars_to_bytes() itself only pads
    short input; it does not truncate long input). `f32` raises rather than
    rounding: an integer above 2**24 is not f32-exact, and the four
    resource fields are s32 on their primary side, so a value that lost
    precision on its f32 mirror would desync the two stored copies instead
    of erroring.

    `str16` encodes `[int16 LE, signed] payload length + payload (UTF-8, no
    trailing NUL)` -- confirmed byte-for-byte against AoE2ScenarioParser's
    own `parse_val_to_bytes()` for civilization/architecture_set
    specifically (both are in that library's `_no_string_trail` list, so
    -- unlike most `str` fields -- no trailing NUL is appended). The
    result's length is whatever `value` needs, not `target.length`: a
    str16 target's own `.length` only describes what is *currently* stored
    there. Callers must route this through
    `OptionsEditModel.serialize_resizes()`, never `serialize_patches()`,
    which assumes `len(result) == target.length` and would silently resize
    the wrong span otherwise (see `_patch_options()`'s own length assert).
    Only a real `Civilization` vocabulary member is accepted (GAIA
    included -- see `_ENCODABLE_CIVILIZATIONS`'s own docstring for why
    excluding it here would be wrong, unlike in `civilization_choices()`)
    -- refuses a non-str or out-of-vocabulary value rather than writing it.
    """
    if target.codec == "str16":
        return _encode_str16(value)
    if target.codec == "c256":
        encoded = fixed_chars_to_bytes(str(value), target.length)
        if len(encoded) != target.length:
            raise ValueError(f"{value!r} does not fit this {target.length}-byte slot")
        return encoded
    if target.codec == "f32":
        packed = _CODEC_STRUCT["f32"].pack(float(value))
        (roundtripped,) = _CODEC_STRUCT["f32"].unpack(packed)
        if roundtripped != value:
            raise ValueError(
                f"{value!r} is not exactly representable as f32: packing it "
                f"would silently desync this field's mirrored copy"
            )
        return packed
    try:
        return _CODEC_STRUCT[target.codec].pack(value)
    except struct.error as e:
        # struct.error is not a ValueError, so it would escape every caller's refusal path.
        raise ValueError(f"{value!r} does not fit a {target.codec} slot: {e}") from e


# == AI personality locator (GH #126) =========================================
#
# Its own path, never part of write_targets()/verify_player_block(): a
# personality-only verify failure must not turn the whole Players tab
# read-only. Two independent pieces:
#
# - PlayerDataTwo's ai_names (str16 x16), ai_files (AIStruct x16) and ai_type
#   (u8 x16), located by a backward walk from player_data_two_section_end and
#   then confirmed by a forward walk that reads every string length prefix
#   from the body itself, never from a re-serialisation.
# - Files.ai_files, the custom-AI library after Triggers, located inside the
#   Files bounds parse_triggers() records, with the same raw-prefix walk.
#   Its AI2Struct strings are not in the library's no-trailing-NUL list, so a
#   re-serialised length can drift by one; only raw prefixes are trusted.

_PERSONALITY_WANTED = frozenset({"ai_names", "ai_files", "ai_type"})
# The library packs every str length prefix signed (_combine_int_str(signed=True)).
_STR_PREFIX_STRUCTS = {2: struct.Struct("<h"), 4: struct.Struct("<i")}
_STR16_MAX_PAYLOAD = 0x7FFF
_STR32_MAX_PAYLOAD = 0x7FFF_FFFF
_U32 = struct.Struct("<I")


@dataclass(frozen=True)
class PersonalityLayout:
    """Verified byte spans within decompressed_body, one per array slot
    (P1..P8, GAIA, then filler 9..15; PlayerArrayLayout.P1_TO_P8_THEN_GAIA).
    Each ai_names span is the whole str16 (prefix + payload), each ai_files
    span the whole AIStruct entry. ai_names is immediately followed by
    ai_files on every structure, so `region` is one contiguous span."""

    ai_names: tuple[FieldOffset, ...]
    ai_files: tuple[FieldOffset, ...]
    ai_type: FieldOffset

    @property
    def region(self) -> tuple[int, int]:
        last = self.ai_files[-1]
        return self.ai_names[0].offset, last.offset + last.length

    def ai_type_target(self, player_id: int) -> PlayerWriteTarget:
        """P1..P8's ai_type byte. GAIA and 9..15 are never written."""
        if not 1 <= player_id <= NUM_PLAYERS:
            raise ValueError(f"player_id must be 1..{NUM_PLAYERS}, got {player_id}")
        index = PlayerArrayLayout.P1_TO_P8_THEN_GAIA.index_for(player_id)
        return PlayerWriteTarget(self.ai_type.offset + index, 1, "u8")


@dataclass(frozen=True)
class AiLibraryEntry:
    span: FieldOffset  # the whole AI2Struct entry (two str32s)
    name: bytes  # ai_file_name's raw stored payload, the library key


@dataclass(frozen=True)
class AiLibraryLayout:
    """Verified spans of Files' custom-AI library. number_of_ai_files has
    length 0 when ai_files_present is 0 (the library's own repeat rule), as
    on blank_map and ring75."""

    ai_files_present: FieldOffset
    number_of_ai_files: FieldOffset
    ai_files: FieldOffset
    entries: tuple[AiLibraryEntry, ...]


def _raw_str_end(body: bytes, pos: int, prefix_len: int) -> int | None:
    """End of the length-prefixed string starting at `pos`, read from `body`."""
    prefix = _STR_PREFIX_STRUCTS.get(prefix_len)
    if prefix is None or pos < 0 or pos + prefix_len > len(body):
        return None
    (length,) = prefix.unpack_from(body, pos)
    end = pos + prefix_len + length
    if length < 0 or end > len(body):
        return None
    return end


def _raw_entry_end(body: bytes, pos: int, entry) -> int | None:
    """End of one struct entry starting at `pos`; None unless the raw walk
    equals the entry's parse-time byte_length."""
    start = pos
    for retriever in entry.retriever_map.values():
        pos = _raw_retriever_end(body, pos, retriever)
        if pos is None:
            return None
    return pos if pos - start == entry.byte_length else None


def _raw_retriever_end(body: bytes, pos: int, retriever) -> int | None:
    """End of `retriever` if it starts at `pos`: str prefixes read raw,
    struct entries walked raw, fixed-width fields by retriever_length()."""
    datatype = retriever.datatype
    if datatype.type == "str":
        for _ in range(datatype.repeat):
            pos = _raw_str_end(body, pos, datatype.length)
            if pos is None:
                return None
        return pos
    if datatype.type == "struct":
        for entry in retriever.data or []:
            pos = _raw_entry_end(body, pos, entry)
            if pos is None:
                return None
        return pos
    return pos + retriever_length(retriever)


def _raw_spans(body: bytes, pos: int, retriever) -> tuple[FieldOffset, ...] | None:
    """One span per element of a str array or struct array starting at `pos`."""
    datatype = retriever.datatype
    spans = []
    if datatype.type == "str":
        for _ in range(datatype.repeat):
            end = _raw_str_end(body, pos, datatype.length)
            if end is None:
                return None
            spans.append(FieldOffset(pos, end - pos))
            pos = end
    elif datatype.type == "struct":
        for entry in retriever.data or []:
            end = _raw_entry_end(body, pos, entry)
            if end is None:
                return None
            spans.append(FieldOffset(pos, end - pos))
            pos = end
    else:
        return None
    return tuple(spans)


def personality_layout(loaded: LoadedScenario) -> PersonalityLayout | None:
    """The verified PlayerDataTwo personality spans, or None (fail closed).

    Trusted only when all of these agree: the backward walk from
    player_data_two_section_end (fixed-width fields and struct byte_lengths
    only, plus ai_names' own length for its start); a forward walk from that
    start reading every str16/str32 prefix raw, which must land on the
    backward walk's ai_files and ai_type offsets and on the section end; each
    ai_names payload equal to its parsed value's UTF-8 bytes (so a latin-1
    fallback or a trailing NUL fails); and the ai_type bytes equal to the
    parsed u8s. Shaped like scenario_io._verify_messages_block()."""
    retrievers = _retriever_map(loaded, "PlayerDataTwo")
    if retrievers is None:
        return None
    section_end = loaded.player_data_two_section_end
    bases = _backward_offsets(retrievers, section_end, _PERSONALITY_WANTED)
    if bases is None or not bases.keys() >= _PERSONALITY_WANTED:
        return None
    order = list(retrievers)
    if order.index("ai_files") != order.index("ai_names") + 1:
        return None

    body = loaded.decompressed_body
    names = _raw_spans(body, bases["ai_names"].offset, retrievers["ai_names"])
    if names is None or not names or names[-1].offset + names[-1].length != bases["ai_files"].offset:
        return None
    files = _raw_spans(body, bases["ai_files"].offset, retrievers["ai_files"])
    if files is None or not files:
        return None
    pos = files[-1].offset + files[-1].length
    for name in order[order.index("ai_files") + 1 :]:
        if name == "ai_type" and pos != bases["ai_type"].offset:
            return None
        pos = _raw_retriever_end(body, pos, retrievers[name])
        if pos is None:
            return None
    if pos != section_end:
        return None

    ai_type = bases["ai_type"]
    type_values = retrievers["ai_type"].data
    if not len(names) == len(files) == ai_type.length == len(type_values):
        return None
    if body[ai_type.offset : ai_type.offset + ai_type.length] != bytes(type_values):
        return None
    prefix_len = retrievers["ai_names"].datatype.length
    for span, value in zip(names, retrievers["ai_names"].data, strict=True):
        if not isinstance(value, str):
            return None
        if body[span.offset + prefix_len : span.offset + span.length] != value.encode("utf-8"):
            return None
    return PersonalityLayout(names, files, ai_type)


def verify_personality_block(loaded: LoadedScenario) -> bool:
    """The PlayerDataTwo half of the personality gates; see personality_layout()."""
    return personality_layout(loaded) is not None


_AI_LIBRARY_WANTED = frozenset({"ai_files_present", "number_of_ai_files", "ai_files"})


def _library_name_matches(payload: bytes, value) -> bool:
    # Parsing strips one trailing NUL from these (they are not in _no_string_trail).
    if not isinstance(value, str):
        return False
    encoded = value.encode("utf-8")
    return payload in (encoded, encoded + b"\x00")


def files_layout(loaded: LoadedScenario) -> dict[str, FieldOffset] | None:
    """Every Files retriever's raw span, in declaration order, or None (fail
    closed).

    Runs parse_triggers() (memoized) since Files is only reached through
    it, so None on a file whose trigger parse fails (the 1.54/3.9 set) and
    on a structure with no Files section (1.36/1.37, v1.21). Otherwise a
    forward walk of every Files retriever from files_section_start, str
    prefixes read raw, must land on files_section_end, which must be the end
    of the body. Shared by ai_library_layout() and the script name gate
    (options_model.script_name_layout()).
    """
    if parse_triggers(loaded) is None:
        return None
    files_section = loaded._scenario.sections.get("Files")
    start, end = loaded.files_section_start, loaded.files_section_end
    body = loaded.decompressed_body
    if files_section is None or start < 0 or end != len(body):
        return None

    offsets: dict[str, FieldOffset] = {}
    pos = start
    for name, retriever in files_section.retriever_map.items():
        next_pos = _raw_retriever_end(body, pos, retriever)
        if next_pos is None:
            return None
        offsets[name] = FieldOffset(pos, next_pos - pos)
        pos = next_pos
    if pos != end:
        return None
    return offsets


def ai_library_layout(loaded: LoadedScenario) -> AiLibraryLayout | None:
    """The verified Files.ai_files library spans, or None (fail closed).

    files_layout() must verify; ai_files_present/number_of_ai_files must
    agree with the parsed entry count; and every entry's raw name must match
    its parsed one.
    """
    offsets = files_layout(loaded)
    if offsets is None or not offsets.keys() >= _AI_LIBRARY_WANTED:
        return None
    retrievers = loaded._scenario.sections["Files"].retriever_map
    body = loaded.decompressed_body

    present, count, array = offsets["ai_files_present"], offsets["number_of_ai_files"], offsets["ai_files"]
    if present.length != _U32.size or count.length not in (0, _U32.size):
        return None
    # ai_files_present is number_of_ai_files' repeat (0 or 1) on every structure.
    present_value = _U32.unpack_from(body, present.offset)[0]
    if present_value not in (0, 1) or count.length != _U32.size * present_value:
        return None
    entries_data = retrievers["ai_files"].data or []
    stored_count = _U32.unpack_from(body, count.offset)[0] if count.length else 0
    if stored_count != len(entries_data):
        return None

    spans = _raw_spans(body, array.offset, retrievers["ai_files"])
    if spans is None:
        return None
    entries = []
    for span, entry in zip(spans, entries_data, strict=True):
        name_retriever = entry.retriever_map.get("ai_file_name")
        if name_retriever is None:
            return None
        name_end = _raw_str_end(body, span.offset, name_retriever.datatype.length)
        if name_end is None:
            return None
        payload = body[span.offset + name_retriever.datatype.length : name_end]
        if not _library_name_matches(payload, name_retriever.data):
            return None
        entries.append(AiLibraryEntry(span, bytes(payload)))
    return AiLibraryLayout(present, count, array, tuple(entries))


def verify_ai_library_block(loaded: LoadedScenario) -> bool:
    """The Files half of personality_custom_supported(); see ai_library_layout()."""
    return ai_library_layout(loaded) is not None


def encode_name_str16(value: str, what: str = "AI name", trailing_nul: bool = False) -> bytes:
    """An ai_names value (or Map.script_name, Files.script_file_path) as
    stored: signed int16 length + UTF-8, no trailing NUL unless asked for
    (all three are in the library's no-trailing-NUL list; the 1.59 editor
    still ends script_file_path with one). Sibling to _encode_str16(), which
    only accepts Civilization members."""
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError(f"{value!r} is not a storable {what}")
    payload = value.encode("utf-8") + (b"\x00" if trailing_nul else b"")
    if len(payload) > _STR16_MAX_PAYLOAD:
        raise ValueError(f"{what} is {len(payload)} bytes, over the str16 limit")
    return _STR_PREFIX_STRUCTS[2].pack(len(payload)) + payload


def encode_str32(payload: bytes) -> bytes:
    """A str32 (signed int32 length + payload) for AI text and library
    entries. Bytes only: script text is carried verbatim, never re-encoded,
    and no trailing NUL is added or removed."""
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError(f"encode_str32 takes bytes, got {type(payload).__name__}")
    if len(payload) > _STR32_MAX_PAYLOAD:
        raise ValueError(f"{len(payload)} bytes is over the str32 limit")
    return _STR_PREFIX_STRUCTS[4].pack(len(payload)) + bytes(payload)


# == AI personality entries (GH #126 Step 4) ==================================

PERSONALITY_FIELD_PREFIX = "personality:"
# AIStruct.unknown: 8 zero bytes on every row the editor writes (Step 0).
AI_FILE_UNKNOWN = bytes(8)


def personality_field_id(player_id: int) -> str:
    """OptionsEditModel's private id for P1..P8's personality (never GAIA)."""
    if not 1 <= player_id <= NUM_PLAYERS:
        raise ValueError(f"player_id must be 1..{NUM_PLAYERS}, got {player_id}")
    return f"{PERSONALITY_FIELD_PREFIX}{player_id}"


def parse_personality_field_id(field_id: str) -> int:
    if not field_id.startswith(PERSONALITY_FIELD_PREFIX):
        raise ValueError(f"{field_id!r} is not a personality field id")
    return int(field_id[len(PERSONALITY_FIELD_PREFIX) :])


def _raw_str32_payload(body: bytes, pos: int) -> bytes:
    (length,) = _STR_PREFIX_STRUCTS[4].unpack_from(body, pos)
    return bytes(body[pos + 4 : pos + 4 + length])


def ai_file_text(body: bytes, span: FieldOffset) -> bytes:
    """An AIStruct's ai_per_file_text payload, read raw (8 unknown bytes first)."""
    return _raw_str32_payload(body, span.offset + len(AI_FILE_UNKNOWN))


def ai_library_entry_text(body: bytes, entry: AiLibraryEntry) -> bytes:
    """A Files library entry's ai_file payload, read raw after its name."""
    return _raw_str32_payload(body, entry.span.offset + 4 + len(entry.name))


def stored_personalities(loaded: LoadedScenario, layout: PersonalityLayout):
    """P1..P8's stored personality as synthetic, already-resolved choices
    keyed "stored:N", holding the file's own name, ai_type and text."""
    body = loaded.decompressed_body
    names = loaded._scenario.sections["PlayerDataTwo"].retriever_map["ai_names"].data
    index_for = PlayerArrayLayout.P1_TO_P8_THEN_GAIA.index_for
    stored = {}
    for player_id in range(1, NUM_PLAYERS + 1):
        i = index_for(player_id)
        stored[player_id] = ai_scripts.stored_choice(
            f"stored:{player_id}", names[i], body[layout.ai_type.offset + i], ai_file_text(body, layout.ai_files[i]), ()
        )
    return stored
