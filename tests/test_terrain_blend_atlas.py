"""TASK-595: neighbour transitions through DE's terrain/blends atlases.

The cell table, the mask conversion and the composed mask as contracts, then the render oracles
of test_terrain_blend_render (chunks == full, patch == fresh, numpy ==
native, a worker's chunk job) re-collected here under a synthetic atlas for
every mode, so each runs on atlas keys. With no atlas the keys are
blendomatic's, which the rest of the suite covers.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_farm_terrain import fake_farm  # noqa: F401 -- a fixture
from test_native_composite import native_kernel, synthetic_textures  # noqa: F401 -- fixtures
from test_sprite_edit_bbox import sprite_install  # noqa: F401 -- a fixture
from test_terrain_blend_render import (  # noqa: F401 -- fixtures, and tests re-collected under atlas_install
    _assert_equal,
    _cache,
    _fake,
    _full,
    _scenario,
    _stitched,
    backend,
    blend_install,
    blend_keys_match_the_mirrors,
    test_a_blended_chunk_job_matches_numpy,
    test_a_one_tile_edit_patches_to_a_fresh_render,
    test_blended_rects_backends_agree,
    test_stitched_chunks_match_the_full_render,
)

from descape import asset_source, blend_atlas, terrain_blend
from descape.blend_atlas import CELLS, cells_of
from descape.terrain_blend import ATLAS_BASE, EDGE_BITS, atlas_indices, influences

pytestmark = pytest.mark.half_tile_px

MODES = range(len(blend_atlas.FILES))


def _atlases() -> dict[int, np.ndarray]:
    rng = np.random.default_rng(20261210)
    size = blend_atlas.SIZE
    return {mode: rng.integers(0, 256, size=(size, size), dtype=np.uint8) for mode in MODES}


def _install_atlases(monkeypatch, atlases: dict) -> None:
    def atlas(mode: int):  # a def, not atlases.get: a builtin takes no cache_clear attribute
        return atlases.get(mode)

    monkeypatch.setattr(blend_atlas, "get", _fake(atlas))
    modes = frozenset(atlases)
    monkeypatch.setattr(blend_atlas, "modes", _fake(lambda: modes))
    asset_source.clear_install_caches()


@pytest.fixture(autouse=True)
def atlas_install(blend_install, monkeypatch):  # noqa: F811
    """blend_install plus a random atlas for every mode, so every neighbour
    entry of its scenarios is an atlas mask."""
    _install_atlases(monkeypatch, _atlases())


# --- the cell table ---


def test_atlas_indices_give_one_mask_of_a_frame_cell_per_neighbour_bit():
    """Every neighbour combination at every phase: one index, naming one
    cell per set bit, in bit order, each on the atlas's border ring; a
    corner's cell ignores the position, an edge's is one of four by
    (x + y) & 3."""
    bad = []
    for bits in range(1, 256):
        for x, y in ((0, 0), (1, 0), (0, 2), (3, 0), (5, 6), (2, 3)):
            got = atlas_indices(bits, x, y)
            cells = cells_of(got[0])
            ok = len(got) == 1 and got[0] >= ATLAS_BASE and len(cells) == bits.bit_count() and set(cells) <= CELLS
            ok = ok and all(0 in c or 7 in c for c in cells)
            singles = tuple(c for b in range(8) if bits >> b & 1 for c in cells_of(atlas_indices(1 << b, x, y)[0]))
            if not ok or cells != singles:
                bad.append((bits, x, y, got))
    assert not bad, bad[:5]
    for bit in range(8):
        by_phase = {atlas_indices(1 << bit, x, y) for x in range(8) for y in range(8)}
        same_phase = {atlas_indices(1 << bit, x, 4 - x) for x in range(5)}
        assert len(by_phase) == (4 if EDGE_BITS >> bit & 1 else 1), bit
        assert len(same_phase) == 1, bit
    # 255 neighbour sets, each at 4 phases unless it is corners only (15 sets).
    every = {atlas_indices(bits, x, 0)[0] for bits in range(1, 256) for x in range(4)}
    assert len(every) == 240 * 4 + 15
    # The measured table itself (in-game captures, TASK-595): bit -> cell (cx, cy) per phase.
    measured = {
        0: [(0, 7)], 2: [(0, 0)], 4: [(7, 0)], 6: [(7, 7)],
        1: [(0, 1), (0, 2), (0, 3), (0, 6)], 3: [(1, 0), (2, 0), (3, 0), (6, 0)],
        5: [(7, 3), (7, 4), (7, 5), (7, 6)], 7: [(3, 7), (4, 7), (5, 7), (6, 7)],
    }  # fmt: skip
    got = {bit: [cells_of(atlas_indices(1 << bit, p, 0)[0])[0] for p in range(len(cells))] for bit, cells in measured.items()}
    assert got == measured
    assert len(CELLS) == 20
    assert cells_of(ATLAS_BASE) == () and cells_of(ATLAS_BASE + 4 * 256 + 1) == ()


def test_a_tile_keys_one_atlas_mask_per_neighbour_terrain():
    """A tile with five bleeding neighbours of one terrain carries one
    entry, as a blendomatic tile's would, not one per neighbour: the cost
    the composed mask exists to avoid."""
    table = terrain_blend.BLEND_TABLE
    low, high = sorted(table, key=lambda t: table[t].priority)[0], max(table, key=lambda t: table[t].priority)
    tids = np.full((3, 3), high, dtype=np.int64)
    tids[1, 1] = tids[2, 1] = tids[1, 0] = tids[2, 0] = low
    layers = np.full((3, 3), -1, dtype=np.int64)
    (key,) = influences(tids, layers, [1], [1])
    ((n_tid, _n_layer, _mode, index),) = key[2]
    assert n_tid == high and len(cells_of(index)) == 5


def test_keys_name_atlas_cells_only_where_the_mode_has_an_atlas(monkeypatch):
    """A lone high-priority tile: its 8 neighbours each key one atlas mask in
    an atlas mode and a blendomatic tile otherwise, and the tile itself, the
    higher one, keeps no key."""
    table = terrain_blend.BLEND_TABLE
    low, high = sorted(table, key=lambda t: table[t].priority)[0], max(table, key=lambda t: table[t].priority)
    mode = terrain_blend.MODE_TABLE[table[low].blend_type][table[high].blend_type]
    tids = np.full((5, 5), low, dtype=np.int64)
    tids[2, 2] = high
    layers = np.full((5, 5), -1, dtype=np.int64)
    ys, xs = (a.ravel() for a in np.mgrid[1:4, 1:4])

    keys = influences(tids, layers, xs, ys)
    assert keys[4] is None
    ring = [k for i, k in enumerate(keys) if i != 4]
    assert all(len(k[2]) == 1 and k[2][0][:3] == (high, -1, mode) and k[2][0][3] >= ATLAS_BASE for k in ring), ring
    assert len({k[2][0][3] for k in ring}) == 8

    _install_atlases(monkeypatch, {m: a for m, a in _atlases().items() if m != mode})
    ring = [k for i, k in enumerate(influences(tids, layers, xs, ys)) if i != 4]
    assert all(len(k[2]) == 1 and k[2][0][3] < 31 for k in ring), ring


# --- the masks ---


def _single(cx: int, cy: int) -> int:
    """The index whose one cell is (cx, cy)."""
    for bit in range(8):
        for phase in range(4):
            index = blend_atlas.index(1 << bit, phase)
            if cells_of(index) == ((cx, cy),):
                return index
    raise AssertionError((cx, cy))


def test_an_atlas_mask_is_its_cell_as_own_weight():
    """At the cell's own 64 px a one-cell mask is the cell, the neighbour's
    0..255 weight turned into own weight 128..0; other sizes stay in 0..128
    and keep the cell's mean. No atlas, or an index naming no cell, is None."""
    mode = 2
    atlas = blend_atlas.get(mode)
    for cx, cy in sorted(CELLS):
        index = _single(cx, cy)
        cell = atlas[cy * 64 : (cy + 1) * 64, cx * 64 : (cx + 1) * 64].astype(np.int64)
        mask = asset_source.get_blend_mask(mode, index, 64)
        assert mask.dtype == np.uint8 and not mask.flags.writeable
        assert np.array_equal(mask, 128 - (cell * 128 + 127) // 255), (cx, cy)
        for tile_px in (16, 96):
            sized = asset_source.get_blend_mask(mode, index, tile_px)
            assert sized.shape == (tile_px, tile_px) and int(sized.max()) <= 128
            assert abs(float(sized.mean()) - float(mask.mean())) < 4, (cx, cy, tile_px)
    assert asset_source.get_blend_mask(8, _single(0, 0), 64) is None
    assert asset_source.get_blend_mask(mode, ATLAS_BASE, 64) is None
    assert asset_source.get_blend_mask(mode, ATLAS_BASE + 4 * 256 + 1, 64) is None


def test_a_composed_atlas_mask_is_its_cells_drawn_one_over_the_other():
    """Several bleeding neighbours of one terrain: the mask is the product of
    each cell's own share, so it never exceeds any one cell's mask, and
    drawing through it lands within rounding of drawing the cells in turn
    (blended_block()'s sequential formula, which the game's alpha-over is)."""
    mode = 2
    rng = np.random.default_rng(595)
    for bits in (0b00000011, 0b00001110, 0b10101010, 0b01010101, 0b11111111, 0b10000001):
        for phase in range(4):
            for tile_px in (16, 64, 96):
                singles = [
                    asset_source.get_blend_mask(mode, blend_atlas.index(1 << b, phase), tile_px).astype(np.int64)
                    for b in range(8)
                    if bits >> b & 1
                ]
                mask = asset_source.get_blend_mask(mode, blend_atlas.index(bits, phase), tile_px).astype(np.int64)
                assert all((mask <= s).all() for s in singles), (bits, phase, tile_px)
                exact = np.prod([s / 128 for s in singles], axis=0) * 128
                # Each single is itself rounded to a half, the mask once from the unrounded cells.
                assert np.abs(mask - exact).max() <= 0.5 * (len(singles) + 1), (bits, phase, tile_px)
                dst, n = (rng.integers(0, 256, size=mask.shape) for _ in range(2))
                turn = dst
                for s in singles:
                    turn = (turn * s + n * (128 - s) + 64) >> 7
                once = (dst * mask + n * (128 - mask) + 64) >> 7
                # A pixel level or so per rounded mask and per rounded pass.
                assert int(np.abs(once - turn).max()) <= len(singles) + 2, (bits, phase, tile_px)


def test_an_atlas_mask_keeps_the_cells_direction_and_polarity(monkeypatch):
    """A cell white along its +x side only: own weight 0 on the mask's last
    column and 128 on its first, at every size, with no edge fade or conform
    applied (those would set a non-bleeding edge line to 128 throughout)."""
    atlas = np.zeros((512, 512), dtype=np.uint8)
    atlas[64:128, 32:64] = 255  # cell (0, 1), bit 1's first variant
    _install_atlases(monkeypatch, {2: atlas})
    (index,) = atlas_indices(0b10, 0, 0)
    for tile_px in (16, 64, 128):
        mask = asset_source.get_blend_mask(2, index, tile_px)
        assert (mask[:, 0] == 128).all() and (mask[:, -1] == 0).all(), tile_px
        assert (mask[0] == mask[-1]).all(), tile_px


def test_atlas_masks_keep_their_own_byte_bounded_cache(monkeypatch):
    """A map names far more composed masks than blendomatic has tiles, so
    they live apart: filling past the byte bound evicts the oldest atlas
    mask and never a blendomatic one, and a cache clear drops them."""
    info = asset_source.get_blend_mask.cache_info
    asset_source.get_blend_mask(2, 0, 16)  # a blendomatic tile, None or not: one lru entry
    base = info()
    first = asset_source.get_blend_mask(2, blend_atlas.index(1, 0), 16)
    assert asset_source.get_blend_mask(2, blend_atlas.index(1, 0), 16) is first
    assert (info().misses, info().currsize) == (base.misses + 1, base.currsize + 1)
    monkeypatch.setattr(blend_atlas, "MASK_CACHE_BYTES", 4 * first.nbytes)
    for bits in range(2, 12):
        asset_source.get_blend_mask(2, blend_atlas.index(bits, 0), 16)
    assert info().currsize == base.currsize + 4 and info().maxsize == base.maxsize
    assert asset_source.get_blend_mask(2, blend_atlas.index(1, 0), 16) is not first, "the oldest mask was kept"
    hits = info().hits
    asset_source.get_blend_mask(2, 0, 16)
    assert info().hits == hits + 1, "an atlas fill evicted a blendomatic tile"
    asset_source.get_blend_mask.cache_clear()
    assert info().currsize == 0 and not blend_atlas._masks and not blend_atlas._cells



# --- the key map ---


def test_a_changed_atlas_set_reaches_a_warm_cache(monkeypatch):
    """Which atlases load is an input to influences(): with them gone and the
    chunks evicted without a mirror re-read, only the key map's binding to
    blend_atlas.modes() can drop the atlas keys."""
    scenario = _scenario("stepped")
    cache = _cache("stepped", scenario)
    before = _stitched(cache).copy()
    assert any(e[3] >= ATLAS_BASE for key in cache._blend_key_map.keys for e in key[2]), "no atlas key -- vacuous"
    _install_atlases(monkeypatch, {})
    cache.invalidate_region((0, 0, *cache.canvas_dims(0)), terrain_changed=False)
    after = _stitched(cache)
    assert not np.array_equal(after, before), "dropping the atlases changed no pixel -- vacuous"
    assert all(e[3] < ATLAS_BASE for key in cache._blend_key_map.keys for e in key[2])
    _assert_equal(after, _full("stepped", scenario), "stepped after the atlases went away")
