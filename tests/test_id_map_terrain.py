"""TASK-769: an id-mapped document's terrain draws through the table's `terrains` rows
(id_map.drawn_terrain_ids()), draw-only. AoE:DE's own terrain ids 23-37 and AoE1's 21
name other terrains in Return of Rome. No third-party bytes: the document is
test_aoede_format.py's packed 3.13 file, unit-free, with synthetic textures."""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest
import test_aoede_format

from descape import (
    asset_source,
    composite_backend,
    game_dataset,
    games,
    id_map,
    minimap,
    render_iso,
    render_paint,
    render_sloped,
    scenario_format,
    scenario_io,
    settings,
    viewer_game_root,
)
from descape.render import render_scenario
from descape.render_cache import FlatChunkCache, IsoChunkCache, SlopedChunkCache
from descape.scenario_write import build_patched
from descape.unit_filter import UnitFilter

import conftest

# Stored 24, 31 and 36 (36 has no review pack frame), AoE1's 21, and 32, which maps
# to 24, whose own row is 41: a lookup applied twice shows. Row-major on the 4x4 map.
_STORED = [24, 24, 31, 0, 24, 36, 31, 21, 32, 36, 21, 0, 32, 0, 24, 36]
# (tile index, stored layer): a layered tile reads through the lookup too.
_LAYER = (5, 24)
_TEXTURE_SIZE = 256


def _path():
    return games.ROR.id_map(scenario_format.IDS_AOE1)


def _rows() -> dict[int, dict]:
    data = json.loads(_path().read_text(encoding="utf-8"))
    return {int(k): row for k, row in data["terrains"].items()}


def _ror_terrains() -> dict[int, dict]:
    data = json.loads((games.ROR.tables_dir / "object_catalog.json").read_text(encoding="utf-8"))
    return {int(k): v for k, v in data["terrains"].items()}


def _ror_textures() -> dict[int, str]:
    data = json.loads((games.ROR.tables_dir / "terrain_texture_map.json").read_text(encoding="utf-8"))
    return {int(k): v for k, v in data["mapping"].items()}


def _texture(terrain_id: int) -> np.ndarray:
    y, x = np.mgrid[0:_TEXTURE_SIZE, 0:_TEXTURE_SIZE]
    t = terrain_id + 1
    return np.stack([(x * 7 + y * 13 + t * 31) % 256, (x * y + t * 17) % 256, (x ^ (y * t)) % 256], axis=-1).astype(np.uint8)


@pytest.fixture
def textures(monkeypatch):
    conftest.hide_install(monkeypatch)
    cache: dict[int, np.ndarray] = {}

    def fake(terrain_id: int) -> np.ndarray:
        if terrain_id not in cache:
            cache[terrain_id] = _texture(terrain_id)
        return cache[terrain_id]

    def uncached(fn):
        fn.cache_clear = lambda: None
        return fn

    # Blending on, so the blend keys the mirrors feed change pixels.
    alphas = np.random.default_rng(769).integers(0, 129, size=(9, 31, asset_source.BLENDOMATIC_TILE_SIZE), dtype=np.uint8)
    ramp = lambda size: (np.add.outer(np.arange(size), np.arange(size)) * 3 * 512 // size % 256).astype(np.uint8)  # noqa: E731
    monkeypatch.setattr(asset_source, "get_terrain_texture_array", uncached(fake))
    monkeypatch.setattr(asset_source, "get_blendomatic", uncached(lambda: alphas))
    monkeypatch.setattr(asset_source, "get_terrain_mask_array", uncached(lambda _name: ramp(_TEXTURE_SIZE)))
    monkeypatch.setattr(asset_source, "_sized_terrain_mask", uncached(lambda _name, size: ramp(size)))
    asset_source.clear_install_caches()
    with game_dataset.activated(games.ROR.id):
        yield
    asset_source.clear_install_caches()


def _raw(ids) -> bytes:
    """The packed unit-free 3.13 file with `ids` stored as its tiles' terrain bytes."""
    plain = scenario_io.load_map_and_units_from_bytes(test_aoede_format._raw(units=([], [])), "tiny.aoescn")
    body = bytearray(plain.decompressed_body)
    stride, start = plain.terrain_struct_size, plain.terrain_block_offset
    assert len(plain.map_manager.terrain) == len(ids)
    for i, tid in enumerate(ids):
        body[start + i * stride] = tid
    deflate = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    return plain.header_bytes + deflate.compress(bytes(body)) + deflate.flush()


def _doc(ids, layer: int, mapped: bool):
    loaded = scenario_io.load_map_and_units_from_bytes(_raw(ids), "tiny.aoescn")
    tiles = loaded.map_manager.terrain
    assert [t.terrain_id for t in tiles] == list(ids)
    # 3.13 stores no layer; a live one still draws through the lookup (the mirrors read both).
    tiles[_LAYER[0]].layer = layer
    # A load maps under the active game already; AoE1 has no table, so it restores.
    id_map.sync(loaded, games.ROR if mapped else games.AOE1)
    assert (loaded.id_map is not None) == mapped
    return loaded


def _pair():
    """(mapped, twin): the stored document mapped, and one whose live tiles hold the table's targets."""
    rows = _rows()
    mapped = _doc(_STORED, _LAYER[1], True)
    twin = _doc([rows[t]["ror"] for t in _STORED], rows[_LAYER[1]]["ror"], False)
    assert id_map.drawn_terrain_ids(twin) is None
    return mapped, twin


def _stored(loaded) -> list[tuple[int, int]]:
    return [(t.terrain_id, t.layer) for t in loaded.map_manager.terrain]


def _caches(loaded):
    mm = loaded.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    elevations, proj = render_iso.elevations_and_proj(loaded)
    s_elevations, corner_rise, s_proj = render_sloped.sloped_elevations_and_proj(loaded)
    return {
        "flat": FlatChunkCache(loaded, tile_px),
        "stepped": IsoChunkCache(loaded, elevations, proj, tile_px),
        "sloped": SlopedChunkCache(loaded, s_elevations, corner_rise, s_proj, tile_px),
    }


def _whole(cache) -> np.ndarray:
    w, h = cache.canvas_dims(0)
    return cache._composite_rect(0, 0, 0, w, h)


def _per_tile_stepped(loaded) -> np.ndarray:
    """composite_rect_iso with no cache mirrors: the per-tile path, whose native tier reads
    native_composite._terrain_ids() itself."""
    cache = _caches(loaded)["stepped"]
    lvl = cache._level(0)
    w, h = cache.canvas_dims(0)
    return render_iso.composite_rect_iso(
        loaded, 0, 0, w, h, cache.elevations, lvl.proj, lvl.tile_px, cache.units_by_tile, lvl.building_bboxes,
        cache.with_units, sprites=lvl.sprites, bystander_grid=lvl.bystander_grid, layers=cache.layers, grid=cache.grid,
    )


def _renders(loaded) -> dict[str, np.ndarray]:
    out = {style: render_scenario(loaded, with_units=False, style=style) for style in ("flat", "stepped", "sloped")}
    backends = ["numpy", *(["native"] if composite_backend.available() else [])]
    for backend in backends:
        with composite_backend.use_backend(backend):
            for name, cache in _caches(loaded).items():
                out[f"{name} cache {backend}"] = _whole(cache)
                # A terrain edit's re-read (native_composite._terrain_ids()) must leave the mirror as drawn.
                cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
                out[f"{name} cache {backend} refreshed"] = _whole(cache)
            out[f"stepped per-tile {backend}"] = _per_tile_stepped(loaded)
    out["minimap"] = minimap.minimap_rgb(loaded, UnitFilter())[0]
    return out


def test_the_shipped_terrain_rows():
    rows, ror, textures = _rows(), _ror_terrains(), _ror_textures()
    assert set(rows) == set(range(38)), "a row for every AoE1 and AoE:DE terrain id"
    assert all(row["how"] in id_map.TERRAIN_HOWS for row in rows.values())
    assert all(row["ror"] in ror and row["ror"] in textures for row in rows.values())
    assert all(row["ror"] == k for k, row in rows.items() if row["how"] == "same")
    picked = {k: row["ror"] for k, row in rows.items() if row["how"] != "same"}
    assert not set(picked.values()) & id_map.EXCLUDED_TERRAIN_TARGETS
    assert not [t for t in picked.values() if ror[t].get("hidden")]
    assert rows[21]["ror"] != 21 and all(rows[k]["ror"] != k for k in range(23, 38))


def test_the_lookup_follows_the_applied_map():
    rows = _rows()
    loaded = _doc(_STORED, -1, False)
    assert id_map.drawn_terrain_ids(loaded) is None
    id_map.sync(loaded, games.ROR)
    drawn = id_map.drawn_terrain_ids(loaded)
    assert drawn.size == id_map.TERRAIN_LOOKUP_SIZE and not drawn.flags.writeable
    assert all(drawn[k] == row["ror"] for k, row in rows.items())
    assert (drawn[38:] == np.arange(38, drawn.size)).all(), "identity past the rows"
    assert id_map.drawn_terrain_id(drawn, -1) == -1 and id_map.drawn_terrain_id(drawn, 999) == 999
    ids = np.array([-1, 24, 300], dtype=np.int64)
    assert id_map.drawn_terrain(drawn, ids).tolist() == [-1, rows[24]["ror"], 300]
    id_map.sync(loaded, games.AOE2)
    assert id_map.drawn_terrain_ids(loaded) is None, "restore drops it"


def test_a_table_without_terrains_gives_no_lookup(tmp_path):
    data = json.loads(_path().read_text(encoding="utf-8"))
    del data["terrains"]
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps(data), encoding="utf-8")
    assert id_map.table(bare).terrains == {}

    class Loaded:
        id_map = bare

    assert id_map.drawn_terrain_ids(Loaded()) is None


def test_a_mapped_document_draws_as_its_twin_holding_the_targets(textures):
    """The seam's real test: every render path draws the mapped document byte-equal to a
    twin whose live tiles hold the drawn ids, and leaves the stored tiles alone."""
    mapped, twin = _pair()
    assert render_paint.blend_effective()
    assert not np.array_equal(render_scenario(twin, with_units=False), render_scenario(twin, with_units=False, blend=False))
    before = _stored(mapped)
    got, want = _renders(mapped), _renders(twin)
    assert set(got) == set(want)
    assert all(image.any() for image in want.values())
    assert [name for name, image in want.items() if not np.array_equal(got[name], image)] == [], "draws other than the twin"
    assert _stored(mapped) == before, "rendering writes no tile"
    # The control: the same stored tiles with no map draw otherwise in every path.
    plain = _renders(_doc(_STORED, _LAYER[1], False))
    assert [name for name, image in want.items() if np.array_equal(plain[name], image)] == []


def test_a_rendered_mapped_document_saves_its_stored_bytes(textures):
    """Nothing writes a drawn id back: after every render path, the patch is the file's bytes."""
    loaded = scenario_io.load_map_and_units_from_bytes(_raw(_STORED), "tiny.aoescn")
    id_map.sync(loaded, games.ROR)
    assert id_map.drawn_terrain_ids(loaded) is not None
    _renders(loaded)
    patched = build_patched(loaded)
    assert (patched.header, patched.body) == (loaded.header_bytes, loaded.decompressed_body)


def _histogram(window) -> list[str]:
    section = window._info_sections["Terrain (top 8)"]
    return [section.child(i).text(0) for i in range(section.childCount())]


def _cache_mirror(window) -> np.ndarray:
    cache = window._cache
    assert cache is not None
    if cache._terrain_ids is None:
        cache._init_terrain_ids()
    return cache._terrain_ids


def test_the_viewer_hover_and_eyedropper_read_the_drawn_terrain(tmp_path, monkeypatch):
    from descape.terrain_palette import name_for_terrain_id

    from conftest import blank_window, close_window

    rows = _rows()
    path = tmp_path / "tiny.aoescn"
    path.write_bytes(_raw(_STORED))
    window = blank_window(load=False)
    try:
        window.load_scenario(path)
        assert window.scenario.id_map is not None and _STORED[0] == 24
        window._hover_tile = (0, 0)
        window._refresh_hover_text()
        drawn_name = name_for_terrain_id(rows[24]["ror"])
        text = window.hover_label.text()
        assert f"{drawn_name} (stored Age of Empires: Definitive Edition id 24)" in text
        window.pick_tile_value(0, 0, 0)
        assert window.terrain_panel.terrain_id() == rows[24]["ror"]
        assert any("and its terrains" in line for line in viewer_game_root.status_lines(window))
        assert _histogram(window)[0] == drawn_name
        assert _cache_mirror(window)[0] == rows[24]["ror"]

        settings.set_game_data(games.AOE2.id)
        window.apply_game_data()
        assert window.scenario.id_map is None
        window._refresh_hover_text()
        assert "stored" not in window.hover_label.text()
        assert name_for_terrain_id(24) in window.hover_label.text()
        window.pick_tile_value(0, 0, 0)
        assert window.terrain_panel.terrain_id() == 24
        assert _histogram(window)[0] == name_for_terrain_id(24)
        # The switch rebuilt the chunk cache, so its mirror holds stored ids again.
        assert _cache_mirror(window)[0] == 24
    finally:
        close_window(window)
