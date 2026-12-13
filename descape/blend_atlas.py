"""DE's terrain/blends atlases (TASK-595): the masks a higher-priority
neighbour terrain bleeds through, one 512 px greyscale file per blendomatic
mode. Pure, no Qt. terrain_blend.atlas_indices() names the mask,
asset_source.get_blend_mask() serves it, and
asset_source.clear_install_caches() clears the caches here.

An atlas is 8 x 8 cells of one tile each, laid in square tile space with
atlas +x = tile +x and atlas +y = tile +y. Its value is the bleeding
neighbour's weight. Each of a tile's 8 neighbours that bleeds draws its own
border cell over the tile, composed alpha-over: mask() multiplies the cells'
own weights into one mask per neighbour terrain. Measured against in-game
captures of land on land, farm on land, beach on water and water on water;
the other families are taken to use the same cells of their own file.
"""

from __future__ import annotations

import threading
from functools import lru_cache

from descape import game_dataset

SUBPATH = "resources/_common/terrain/blends"
# By blendomatic mode 0..7, the game exe's own list (lower case on disk); mode 8 has none.
FILES = (
    "waterwater.png", "watershore.png", "landland.png", "farmland.png",
    "snowland.png", "icewater.png", "roadland.png", "shallowswater.png",
)  # fmt: skip
SIZE = 512
GRID = 8
# A blend key's tile index at or past BASE is the atlas mask BASE + (phase << 8 | bits); below it, a blendomatic tile.
BASE = 64
# Corner neighbour bit (terrain_blend.NEIGHBOURS) -> its cell (cx, cy); edge bit -> its four cells, by phase.
CORNER_CELL = {0: (0, 7), 2: (0, 0), 4: (7, 0), 6: (7, 7)}
EDGE_CELLS = {
    1: ((0, 1), (0, 2), (0, 3), (0, 6)),
    3: ((1, 0), (2, 0), (3, 0), (6, 0)),
    5: ((7, 3), (7, 4), (7, 5), (7, 6)),
    7: ((3, 7), (4, 7), (5, 7), (6, 7)),
}
CELLS = frozenset(CORNER_CELL.values()) | {c for cells in EDGE_CELLS.values() for c in cells}
PHASES = 4


def index(bits: int, phase: int) -> int:
    """The tile index of the mask for the bleeding neighbour bits `bits`
    (1..255) at edge phase `phase` (0..3). Corners have one cell each, so a
    corner-only set reads as phase 0."""
    if not bits & 0b10101010:
        phase = 0
    return BASE + (phase << 8 | bits)


def cells_of(tile_index: int) -> tuple[tuple[int, int], ...]:
    """The (cx, cy) atlas cells a tile index at or past BASE composes, one
    per neighbour bit in bit order. Empty for an index that names none."""
    phase, bits = divmod(tile_index - BASE, 256)
    if not (0 <= phase < PHASES and bits):
        return ()
    return tuple(EDGE_CELLS[bit][phase] if bit & 1 else CORNER_CELL[bit] for bit in range(8) if bits >> bit & 1)


@lru_cache(maxsize=len(FILES))
def get(mode: int):
    """The atlas for a blendomatic mode: the file's red channel as a
    read-only (SIZE, SIZE) uint8 array, 0..255 = the bleeding neighbour's
    weight. None for a mode with no atlas, without an install, or for a file
    that is missing, unreadable or not SIZE px."""
    if not 0 <= mode < len(FILES):
        return None
    path = game_dataset.resource_path(f"{SUBPATH}/{FILES[mode]}")
    if path is None or not path.is_file():
        return None
    import numpy as np
    from PIL import Image

    try:
        with Image.open(path) as img:
            if img.size != (SIZE, SIZE):
                return None
            # The files mix L and RGB (r = g = b) modes.
            arr = np.ascontiguousarray(np.array(img.convert("RGB").getchannel("R")))
    except (OSError, ValueError):
        return None
    arr.flags.writeable = False
    return arr


@lru_cache(maxsize=1)
def modes() -> frozenset[int]:
    """The blendomatic modes whose atlas loads. One object until the caches
    are cleared, so a terrain_blend.KeyMap bound to it resets when the
    install or game changes."""
    return frozenset(mode for mode in range(len(FILES)) if get(mode) is not None)


# Composed masks, bounded by bytes: a 192 px one is 36 KB, a 16 px one 256 B. A real map names about
# 2,000 of a mode's 975 x 8 per tile size (64 px: 8 MB), so this holds several levels of one.
MASK_CACHE_BYTES = 64 * 1024 * 1024
_lock = threading.Lock()
# (mode, cx, cy, tile_px) -> resized cell: at most 8 modes x 20 cells per tile size.
_cells: dict = {}
_masks: dict = {}
_mask_bytes = 0
_misses = 0
# Bumped by clear_caches(), so a cell or mask cut from the old install is never inserted.
_generation = 0


def _cell(mode: int, cx: int, cy: int, tile_px: int, generation: int):
    """One cell of the mode's atlas resized to tile_px, the neighbour's
    weight 0..255, read-only and cached. None without the atlas."""
    import numpy as np
    from PIL import Image

    key = (mode, cx, cy, tile_px)
    cell = _cells.get(key)
    if cell is not None:
        return cell
    atlas = get(mode)
    if atlas is None:
        return None
    side = SIZE // GRID
    cell = atlas[cy * side : (cy + 1) * side, cx * side : (cx + 1) * side]
    if tile_px != side:
        # Resized from the cut cell, so the neighbouring cell never bleeds in.
        cell = np.array(Image.fromarray(cell).resize((tile_px, tile_px), Image.BILINEAR))
        cell.flags.writeable = False
    with _lock:
        if generation == _generation:
            _cells[key] = cell
    return cell


def mask(mode: int, tile_index: int, tile_px: int):
    """asset_source.get_blend_mask() for an atlas index: its cells
    (cells_of()) cut from the mode's atlas, resized to tile_px and composed
    alpha-over into one own weight 0..128, the product of each cell's own
    share rounded once, read-only and cached (MASK_CACHE_BYTES, oldest
    built out first). Served as
    the game draws it, with no edge fade or conform (the atlas's frame is
    the fade). None without the atlas or for an index that names no cell."""
    import numpy as np

    global _mask_bytes, _misses
    key = (mode, tile_index, tile_px)
    # The hit path takes no lock and keeps no order: every prepare reads a few hundred of these.
    out = _masks.get(key)
    if out is not None:
        return out
    with _lock:
        _misses += 1
        generation = _generation
    cells = cells_of(tile_index)
    if not cells:
        return None
    own = None
    for cx, cy in cells:
        cell = _cell(mode, cx, cy, tile_px, generation)
        if cell is None:
            return None
        share = 255.0 - cell
        own = share if own is None else own * share
    out = np.floor(own * (128.0 / 255.0 ** len(cells)) + 0.5).astype(np.uint8)
    out.flags.writeable = False
    with _lock:
        if generation == _generation and key not in _masks:
            _masks[key] = out
            _mask_bytes += out.nbytes
            while _mask_bytes > MASK_CACHE_BYTES and len(_masks) > 1:
                evicted = _masks.pop(next(iter(_masks)))
                _mask_bytes -= evicted.nbytes
    return out


def cache_info(blendomatic):
    """asset_source.get_blend_mask.cache_info(): the blendomatic lru's
    figures with this module's mask misses and entries added (its hits go
    uncounted)."""
    with _lock:
        return blendomatic._replace(misses=blendomatic.misses + _misses, currsize=blendomatic.currsize + len(_masks))


def clear_masks() -> None:
    """Drops the cells and composed masks, and zeroes cache_info()'s counts."""
    global _mask_bytes, _misses, _generation
    with _lock:
        _cells.clear()
        _masks.clear()
        _mask_bytes = _misses = 0
        _generation += 1


def clear_caches() -> None:
    get.cache_clear()
    modes.cache_clear()
    clear_masks()
