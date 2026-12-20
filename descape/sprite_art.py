"""The art formats unit_sprites walks, and what differs between them.

Game.art names a game's unit art format: .sld for AoE2:DE and Return of Rome,
.slp for the 1999 game and HD Edition (from their derived roots), and
"slp-de" for Age of Empires: Definitive Edition's own .slp (slp_de: every
facing stored, per-frame palettes, a palette per player).
unit_sprites reads the file suffix, the walker and the decode through here,
so no draw path names a format or a game.

What differs under .slp, each measured on the 1999 install (2026-11-30):

- **Half the facings are stored.** A graphic of `n` facings stores
  `n // 2 + 1` directions in the order S, SW, W, NW, N and the game mirrors
  the rest: facing `a` past `n // 2` draws stored `n - a` flipped left to
  right. mirrored_frame() carries that as a FLIP bit on the frame index, so a
  stored frame and its mirror are different cache keys everywhere a frame
  index already is one, and flipped() makes the mirror from the stored
  frame's cached crop.
- **The facing zero point.** Stored index 0 faces south where DE's faces
  west of south-west: against DE's art of the same units, facing `a` of 8 is
  DE's angle `4 + 2a` of 16, a quarter turn behind.
- **Player colour is a palette row.** A player pixel stores an index into the
  owner's own run of the game palette, which starts at the .dat's
  player_color_base, and the ramps run dark-saturated to light-pastel, which
  one colour times a grey cannot reproduce (RMSE 70). So the decode keeps the
  index (smx_decoder's palette mark) and the tint writes the owner's row.

Beside unit_sprites: no Qt, and nothing here imports unit_sprites.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from descape import asset_source, debug_log, game_dataset, games, legacy_content, mod_graphics, slp_de, slp_decoder, smx_decoder
from descape.sld_decoder import LayerKind, load_sld
from descape.slp_de import SLPDEArt, load_slp_de
from descape.slp_decoder import SLPArt, SLPError, load_slp

KINDS = (LayerKind.MAIN, LayerKind.PLAYERCOLOR)


@dataclass(frozen=True)
class ArtFormat:
    """One walked format: its file suffix, its never-raising loader (load_sld()'s contract), whether it stores
    half the facings and whether an `_x1` stem has an `_x2` copy in this format the draw may use."""

    suffix: str
    load: Callable
    mirrored: bool
    hi_res: bool


# Keyed by Game.art. unit_sprites.WALKED_ART is this table's keys: any other art draws marks. "slp-de" is
# Age of Empires: Definitive Edition's (slp_de): named `_x1` stems whose x2 copies are not drawn.
FORMATS = {
    "sld": ArtFormat(".sld", load_sld, False, True),
    "slp": ArtFormat(".slp", load_slp, True, False),
    "slp-de": ArtFormat(".slp", load_slp_de, False, False),
}


def fmt() -> ArtFormat:
    """The active game's format; .sld's for an art with no walker, which unit_sprites never draws."""
    return FORMATS.get(game_dataset.game().art, FORMATS["sld"])


# Set on a frame index whose frame is the stored one mirrored left to right. Far past any file's frame count.
FLIP = 1 << 30


def mirrored_frame(facing: int, angle_count: int, frame_count: int, real_frames: int | None) -> int:
    """The frame index a full facing draws from a file of a mirrored format,
    with FLIP set where it is the stored frame's mirror image.

    `real_frames` is the file's own frame count. A file holding every facing
    (or one that will not read) keeps the plain `facing * frame_count`. The
    step between stored directions comes from the file where it divides
    evenly, not from the .dat's `frame_count`: slp_600 holds 5 directions of
    4 frames under a row that says 6."""
    if real_frames is None or real_frames >= angle_count * frame_count:
        return facing * frame_count
    stored = angle_count // 2 + 1
    stride = real_frames // stored if real_frames % stored == 0 else frame_count
    if facing > angle_count // 2:
        return (angle_count - facing) * stride | FLIP
    return facing * stride


def flipped(native):
    """unit_sprites._native_frame()'s (main, playercolor, hotspot_x, hotspot_y) mirrored left to right, None for None."""
    if native is None:
        return None
    main, playercolor, hotspot_x, hotspot_y = native
    return (
        np.ascontiguousarray(main[:, ::-1]),
        None if playercolor is None else np.ascontiguousarray(playercolor[:, ::-1]),
        main.shape[1] - 1 - hotspot_x,
        hotspot_y,
    )


# resources/_common/palettes/spritecolors.json's TeamColors block, as RGB.
# Index is the scenario's own player id: 0 is GAIA, 1..8 the real players.
# GAIA's is (255, 255, 255), which the team shader brightens (team_tint).
DE_TEAM_COLORS = (
    (255, 255, 255),  # GAIA
    (0, 0, 255),
    (255, 0, 0),
    (0, 169, 27),
    (214, 214, 27),
    (123, 239, 240),
    (138, 19, 247),
    (102, 102, 102),
    (255, 146, 5),
)
# The 1999 .dat's player colour table, each player's minimap_color through the game palette
# (tools/gen_unit_render_data.py --dataset aoc --print-team-colors), white for GAIA.
AOC_TEAM_COLORS = (
    (255, 255, 255),
    (0, 0, 255),
    (255, 0, 0),
    (0, 255, 0),
    (255, 255, 0),
    (0, 255, 255),
    (255, 0, 255),
    (185, 185, 185),
    (255, 130, 1),
)
# HD Edition's table (--dataset hd --print-team-colors) differs in player 7's grey alone.
HD_TEAM_COLORS = (*AOC_TEAM_COLORS[:7], (67, 67, 67), AOC_TEAM_COLORS[8])
# Age of Empires' (--dataset aoe1 --print-team-colors): blue, red, yellow, brown, orange, green, grey, aqua.
AOE1_TEAM_COLORS = (
    (255, 255, 255),
    (7, 15, 103),
    (255, 0, 0),
    (254, 254, 0),
    (95, 51, 27),
    (239, 99, 7),
    (0, 211, 39),
    (143, 143, 143),
    (0, 171, 147),
)
_TEAM_COLORS_BY_GAME = games.PerGame(
    "sprite_art: each player's sprite tint and marker colour, GAIA first",
    {"aoe2": DE_TEAM_COLORS, "ror": DE_TEAM_COLORS, "aoe1": AOE1_TEAM_COLORS, "aoc": AOC_TEAM_COLORS, "hd": HD_TEAM_COLORS},
)
# Age of Empires (TASK-515): its stored facings run S, SW, W, NW, N like the 1999 game's (slp_413), so its zero
# point is that game's.

# unit_sprites.ANGLE_ZERO_OFFSET_DEG, where the comment on its measurement is.
DE_ANGLE_ZERO_OFFSET_DEG = -45.0
# The .slp games: DE's less a quarter turn (the module docstring's second point).
SLP_ANGLE_ZERO_OFFSET_DEG = -135.0
_ANGLE_ZERO_BY_GAME = games.PerGame(
    "sprite_art: the facing zero point of the stored angle set, in degrees",
    {
        "aoe2": DE_ANGLE_ZERO_OFFSET_DEG, "ror": DE_ANGLE_ZERO_OFFSET_DEG, "aoe1": SLP_ANGLE_ZERO_OFFSET_DEG,
        "aoc": SLP_ANGLE_ZERO_OFFSET_DEG, "hd": SLP_ANGLE_ZERO_OFFSET_DEG,
    },
)

# The .dat's player_color_base per team slot: where each owner's run of the game palette starts. GAIA's is
# player 7's grey run, a pick: the 1999 game's own GAIA colour is not measured. HD Edition's .dat
# (empires2_x2_p1.dat) holds the same eight bases.
_SLP_ROW_BASES = (128, 16, 32, 48, 64, 96, 112, 128, 80)
# Age of Empires: its .dat holds no base. Its art stores indices 0..9 and the palette's ten-colour ramps sit at
# 16 * player in the .dat's player order (docs/GAME_DATA.md). GAIA's is the grey run, a pick as above.
_AOE1_ROW_BASES = (112, 16, 32, 48, 64, 80, 96, 112, 128)
_ROW_BASES_BY_GAME = games.PerGame(
    "sprite_art: the palette index each player's colour run starts at, GAIA first; None where art carries no index",
    {"aoe2": None, "ror": None, "aoe1": _AOE1_ROW_BASES, "aoc": _SLP_ROW_BASES, "hd": _SLP_ROW_BASES},
)


# unit_sprites.MAX_SPRITE_REACH_* for .slp art, (left, right, up, down) native px with margin. Measured by
# tools/scan_sprite_reach.py --game aoc / hd (frame boxes at their piece offsets, drawn mirrors included):
# 723 (cliff slp_232), 403 (slp_3635), 706 (cliff slp_234), 309 (HD's slp_8623).
SLP_SPRITE_REACH = (736, 424, 720, 316)
# Age of Empires' (--game aoe1), in the same x1 px: each box times its row's art_scale of 1.5, placeholder
# frames left out. 480 (slp_355), 488 (slp_511), 662 (cliff slp_284), 360 (slp_355).
AOE1_SPRITE_REACH = (496, 504, 676, 372)
_REACH_BY_GAME = games.PerGame(
    "sprite_art: how far a sprite reaches from its anchor; None reads unit_sprites.MAX_SPRITE_REACH_*",
    {"aoe2": None, "ror": None, "aoe1": AOE1_SPRITE_REACH, "aoc": SLP_SPRITE_REACH, "hd": SLP_SPRITE_REACH},
)


def reach() -> tuple[int, int, int, int] | None:
    """The active game's own sprite reach, None for the DE constants."""
    return _REACH_BY_GAME.active()


def team_colors() -> tuple[tuple[int, int, int], ...]:
    """The active game's colour per team slot, read at call time."""
    return _TEAM_COLORS_BY_GAME.active()


def angle_zero_offset() -> float:
    """The active game's facing zero point, read at call time."""
    return _ANGLE_ZERO_BY_GAME.active()


@lru_cache(maxsize=4)
def _palette_and_rows(root: Path, bases: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray] | None:
    """(the root's game palette as (256, 4) RGBA, each team slot's (256, 3) row), or None when it will not read."""
    path = root / legacy_content.PALETTE_SUBPATH / legacy_content.PALETTE_NAME
    try:
        palette = smx_decoder.palette_array(slp_decoder.load_palette_rgba(path))
    except (OSError, ValueError, IndexError) as exc:
        debug_log.log(f"sprite: palette {path.name} unreadable ({exc!r})", level=debug_log.WARNING)
        return None
    if len(palette) < 256:
        debug_log.log(f"sprite: palette {path.name} holds {len(palette)} colours, not 256", level=debug_log.WARNING)
        return None
    # A stored index is added to the base as is, so a row is the whole palette turned, not a short ramp.
    index = (np.asarray(bases)[:, None] + np.arange(256)) % 256
    return palette, np.ascontiguousarray(palette[index, :3])


def _indexed_palette() -> tuple[np.ndarray, np.ndarray] | None:
    bases = _ROW_BASES_BY_GAME.active()
    root = asset_source.get_install_path()
    return None if bases is None or root is None else _palette_and_rows(root, bases)


@lru_cache(maxsize=2)
def _de_palettes_and_rows(root: Path) -> tuple[dict[int, np.ndarray], np.ndarray] | None:
    """(palettes.conf's palettes by id, each team slot's player palette) from a root's palette folder, for
    "slp-de" art; None when either will not read."""
    folder = root / legacy_content.PALETTE_SUBPATH
    try:
        return slp_de.read_palettes(folder), slp_de.read_player_rows(folder)
    except (OSError, ValueError, IndexError) as exc:
        debug_log.log(f"sprite: palettes in {folder} unreadable ({exc!r})", level=debug_log.WARNING)
        return None


def _de_assets() -> tuple[dict[int, np.ndarray], np.ndarray] | None:
    root = asset_source.get_install_path()
    return None if root is None else _de_palettes_and_rows(root)


def player_rows() -> np.ndarray | None:
    """(9, 256, 3) uint8, each team slot's colours by stored index, for
    unit_sprites' tint of palette-marked pixels: the game palette's runs for
    a game whose art stores the index, each slot's own player palette for
    "slp-de" art, else the install's playercolor palettes a mod .smx reads
    (mod_graphics.player_rows()). None when missing."""
    if game_dataset.game().art == "slp-de":
        found = _de_assets()
        return None if found is None else found[1]
    if _ROW_BASES_BY_GAME.active() is None:
        return mod_graphics.player_rows()
    found = _indexed_palette()
    return None if found is None else found[1]


def decode(walked, index: int, data: bytes):
    """MAIN and PLAYERCOLOR of an install file's frame, whichever walker
    `walked` is. Raises SLDError like the walkers' own decode_frame()."""
    if isinstance(walked, SLPDEArt):
        found = _de_assets()
        if found is None:
            raise SLPError("the game's palettes are missing from its content root")
        return walked.decode_frame(index, data, found[0], kinds=KINDS, rows=found[1])
    if not isinstance(walked, SLPArt):
        return walked.decode_frame(index, data, kinds=KINDS, window_to_main=True)
    found = _indexed_palette()
    if found is None:
        raise SLPError("the game's palette is missing from its content root")
    return walked.decode_frame(index, data, found[0], kinds=KINDS, rows=found[1])


def clear_caches() -> None:
    """For unit_sprites.clear_caches(): the palettes are read from the install."""
    _palette_and_rows.cache_clear()
    _de_palettes_and_rows.cache_clear()
