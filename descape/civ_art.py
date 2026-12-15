"""Which civ's building art, and which age's, each player draws (GH #48).

A building's art depends on its owner's architecture and starting age, so the
renderer resolves a placed building const through a per-player
`(art_civ, age, tech_civ)` triple (`unit_sprites.resolve_entry()`). This
module derives that triple from the scenario's own player fields. Qt-free.

- `art_civ` is a .dat civ index (1..62): the architecture if it names a real
  civ, else the civilization if that does, else None, meaning today's
  (Gaia-table) art. Random values, unknown tokens and a missing
  `architecture_set` (a 1.37 file) fall through to the next choice.
- `age` is the StartingAge value, 2..6 (Post-Imperial is its own age,
  TASK-205: it has Keep and the other age-5 techs); anything else (0 and
  4294967295 appear on inactive players) is 2. A table without a `max_age`
  clamps it at lookup.
- `tech_civ` is the civilization's .dat index, never the architecture's:
  the civ whose tech tree and auto techs upgrade the building (Armenians'
  Fortified Church). None (random, unknown) uses the generic upgrades.
- GAIA follows its own fields like P1..P8 (GH #331): AoE2:DE's editor draws
  GAIA's buildings in GAIA's architecture and starting age. A GAIA value that
  fails to read falls back to `GAIA_ART` for GAIA alone.
- A Return of Rome file (GH #67) indexes its own .dat's civs: ints 1..17, and
  tokens through `player_fields.ROR_CIVILIZATIONS` (its PERSIAN-CIV is RoR 9,
  not AoE2's Persians). Its ages are stored 2..6 like AoE2's; its table has
  no `max_age`, so Post-Iron draws as Iron.
- A player's unit and building portraits follow `art_civ` too (GH #372,
  `portrait_civ()`): in play AoE2 shows the architecture civ's portrait,
  though its own editor mostly shows the civilization's. Return of Rome
  measured mixed and follows the same rule (user decision). GAIA follows it
  too (user decision, GH #331).
- A non-building unit's art (monks, kings, carts, ship sails, the antiquity
  unit lines, TASK-140) is per civ too, keyed per group by `UNIT_ART_KEY`:
  every group follows `art_civ`, as measured in AoE2:DE's editor and in play
  (antiquity unprobed, assumed).

Civilization values are ints below scenario version 1.56 (CivilizationOld,
equal to the .dat civ index) and str16 tokens such as 'HUN-CIV' from 1.56 on
(Civilization). A token maps through its member name to CivilizationOld; the
three civs CivilizationOld stops short of (.dat 60-62) use `_EXTRA_CIV_INDEX`,
which tests/test_civ_art.py checks against building_art_map.json's own civ
names.
"""

from __future__ import annotations

from collections.abc import Mapping

from AoE2ScenarioParser.datasets.object_support import Civilization, CivilizationOld

from descape import data_mod_side, game_dataset, games

Art = tuple[int | None, int, int | None]
"""(art_civ, age, tech_civ), one player's building art."""

GAIA_ART: Art = (None, 2, None)
"""(art_civ, age, tech_civ) of the Gaia table at Dark Age, for any player whose values resolve nowhere."""

MAX_CIV_INDEX = 62
"""The .dat's last civ index (Danes)."""

ROR_MAX_CIV_INDEX = 17
"""The Return of Rome .dat's last civ index (Lac Viet)."""

AOC_MAX_CIV_INDEX = 18
"""The Conquerors .dat's last civ index (Koreans)."""

HD_MAX_CIV_INDEX = 31
"""HD Edition's expansion .dat's last civ index (Vietnamese)."""

AOE1_MAX_CIV_INDEX = 16
"""Age of Empires' Rise of Rome .dat's last civ index (Macedonian)."""

DARK_AGE = 2
IMPERIAL_AGE = 5
POST_IMPERIAL_AGE = 6

# Civilization member names past CivilizationOld's last member (Tupi, 59).
_EXTRA_CIV_INDEX: dict[str, int] = {"SAXONS": 60, "VARANGIANS": 61, "DANES": 62}

# The same three as raw tokens, for a library whose Civilization lacks them too.
_EXTRA_CIV_TOKENS: dict[str, int] = {"SAXONS-CIV": 60, "VARANGIANS-CIV": 61, "DANES-CIV": 62}

PLAYER_COUNT = 9
"""player_id 0 (GAIA) .. 8, the length of every per-player render tuple."""


_MAX_CIV_INDEX_BY_GAME = games.PerGame(
    "civ_art: the game .dat's last civ index",
    {
        "aoe2": MAX_CIV_INDEX, "ror": ROR_MAX_CIV_INDEX, "aoe1": AOE1_MAX_CIV_INDEX,
        "aoc": AOC_MAX_CIV_INDEX, "hd": HD_MAX_CIV_INDEX,
    },
)


def civ_index(value: object, game: games.Game | None = None) -> int | None:
    """The .dat civ index a raw civilization/architecture value names, or None
    when it names no concrete civ (GAIA, a random choice, an unknown token).
    `game`: the file's own game (default the default game's), whose own civ
    rows decide where it has them (Return of Rome, GH #67). Otherwise a data
    mod's civilizations.json decides, when one is in effect (GH #263)."""
    if isinstance(value, bool):
        return None
    game = game or games.default()
    from descape import player_fields

    own = player_fields.civilizations(game)
    if own is not None:
        return _own_civ_index(value, own, _MAX_CIV_INDEX_BY_GAME.for_game(game))
    if data_mod_side.civilizations() is not None:
        civ = data_mod_side.find_civ(value)
        return civ.index if civ is not None and civ.index >= 1 else None
    if isinstance(value, int):
        return value if 1 <= value <= _MAX_CIV_INDEX_BY_GAME.for_game(game) else None
    if not isinstance(value, str):
        return None
    try:
        name = Civilization(value).name
    except ValueError:
        return _EXTRA_CIV_TOKENS.get(value)
    if name in _EXTRA_CIV_INDEX:
        return _EXTRA_CIV_INDEX[name]
    try:
        index = CivilizationOld[name].value
    except KeyError:
        return None
    return index if 1 <= index <= _MAX_CIV_INDEX_BY_GAME.for_game(game) else None


def _own_civ_index(value: object, rows: tuple[tuple[int, str, str], ...], last: int) -> int | None:
    if isinstance(value, int):
        return value if 1 <= value <= last else None
    return next((civ_id for civ_id, token, _name in rows if token == value), None)


def art_age(value: object) -> int:
    """The StartingAge a building draws at: 2..6 as-is, anything else as
    Dark Age."""
    if isinstance(value, bool) or not isinstance(value, int):
        return DARK_AGE
    return value if DARK_AGE <= value <= POST_IMPERIAL_AGE else DARK_AGE


def resolve(
    civilization: object, architecture: object, starting_age: object, game: games.Game | None = None,
) -> Art:
    """One player's (art_civ, age, tech_civ) from its three raw values; `game` as civ_index()."""
    tech_civ = civ_index(civilization, game)
    art_civ = civ_index(architecture, game)
    if art_civ is None:
        art_civ = tech_civ
    return art_civ, art_age(starting_age), tech_civ


_FIELDS = ("civilization", "architecture", "starting_age")


def player_art(
    loaded, pending: Mapping[str, Mapping[int, object]] | None = None,
) -> tuple[Art, ...]:
    """(art_civ, age, tech_civ) for player_id 0..8 on `loaded`, the stored values
    overlaid with `pending` ({field_id: {player_id: value}}, the viewer's
    pending Players-mode edits). A field the file does not carry reads as
    missing, which falls through like a random value. Civs are indexed in
    the file's game (GH #67, game_dataset.file_game()), whatever dataset is active."""
    from descape import player_fields

    game = game_dataset.file_game(loaded)

    pending = pending or {}

    def one(player_id: int) -> Art:
        specs = {
            s.field_id: s for s in player_fields.specs_for_player(loaded, player_id) if s.field_id in _FIELDS
        }
        values = []
        for field_id in _FIELDS:
            overlay = pending.get(field_id, {})
            if player_id in overlay:
                values.append(overlay[player_id])
            elif field_id in specs:
                values.append(player_fields.shown_value(loaded, specs[field_id], player_id))
            else:
                values.append(None)
        return resolve(*values, game=game)

    try:
        gaia = one(0)
    except (ValueError, TypeError, LookupError):
        gaia = GAIA_ART  # GAIA's fields were never read for art before TASK-274: a surprise there spares P1..P8
    return (gaia, *(one(player_id) for player_id in range(1, PLAYER_COUNT)))


# Per unit_groups group (TASK-140): in-game probe 2026-12-11, editor and Test; antiquity unprobed, assumed.
UNIT_ART_KEY: dict[str, str] = {
    "antiquity": "architecture", "flags": "architecture", "regional": "architecture",
    "sails": "architecture", "scenery": "architecture",
}


def unit_art_civ(group: str, art_civ: int | None, tech_civ: int | None) -> int | None:
    """The civ whose unit_art row a unit of `group` draws: `art_civ` for an
    architecture group, `tech_civ` (the civilization) for a civilization one."""
    return art_civ if UNIT_ART_KEY[group] == "architecture" else tech_civ


def portrait_civ(art: Art | None) -> int | None:
    """The civ whose portraits a player shows (GH #372): `art_civ`, the
    architecture else the civilization, GAIA's included; None when that
    resolves nowhere and for no art."""
    return None if art is None else art[0]


def player_portrait_civ(scenario, player_id: int) -> int | None:
    """portrait_civ() of player_id's art on scenario, through
    render_units.player_art_for(): None for a file shown with the other game's data
    or a scenario with no player_art (or None)."""
    from descape import render_units

    return portrait_civ(render_units.player_art_for(scenario, player_id))
