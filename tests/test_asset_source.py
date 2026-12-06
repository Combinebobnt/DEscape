"""Coverage for descape/asset_source.py's string-table reader and language
config (phase 4d, slice 4): resource_string(), get_language(), and the cache
invalidation set_install_path_override() drives.

_isolated_settings (conftest.py, autouse) already redirects CONFIG_PATH to a
throwaway path for every test here, so get_language() sees no config unless
a test writes one itself.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

import pytest
import yaml

from descape import asset_source

import conftest

STRINGS_TEXT = '''\
// a comment line, and a blank line below

5164 "Town Center"
7427 "Anarchy"
3125 "Sent to \\"%s\\":"
'''


def _install_with_strings(tmp_path: Path, lang: str = "en") -> Path:
    install = tmp_path / "install"
    strings_dir = install / "resources" / lang / "strings" / "key-value"
    strings_dir.mkdir(parents=True)
    (strings_dir / "key-value-strings-utf8.txt").write_text(STRINGS_TEXT, encoding="utf-8")
    return install


@pytest.fixture
def installed(tmp_path):
    install = _install_with_strings(tmp_path)
    asset_source.set_install_path_override(install)
    yield install
    asset_source.set_install_path_override(None)


@pytest.fixture
def _no_install_env(monkeypatch):
    """AOE2DE_INSTALL_PATH outranks the config conftest hides, so a no-install
    test clears it. Not autouse: the corpus test below needs it."""
    monkeypatch.delenv("AOE2DE_INSTALL_PATH", raising=False)
    asset_source.clear_install_caches()


def test_resource_string_resolves_a_known_key(installed) -> None:
    assert asset_source.resource_string(5164) == "Town Center"
    assert asset_source.resource_string(7427) == "Anarchy"


def test_resource_string_unescapes_embedded_quotes(installed) -> None:
    assert asset_source.resource_string(3125) == 'Sent to "%s":'


def test_resource_string_is_none_for_an_unknown_key(installed) -> None:
    assert asset_source.resource_string(999999) is None


@pytest.mark.usefixtures("_no_install_env")
def test_resource_string_is_none_with_no_install_configured() -> None:
    assert asset_source.resource_string(5164) is None


def test_resource_string_is_none_for_a_language_with_no_strings_file(installed) -> None:
    assert asset_source.resource_string(5164, lang="de") is None


def test_resource_string_uses_get_language_by_default(tmp_path) -> None:
    install = tmp_path / "install"
    (install / "resources" / "de" / "strings" / "key-value").mkdir(parents=True)
    (install / "resources" / "de" / "strings" / "key-value" / "key-value-strings-utf8.txt").write_text(
        '5164 "Stadtzentrum"\n', encoding="utf-8"
    )
    asset_source.set_install_path_override(install)
    asset_source.CONFIG_PATH.write_text(yaml.safe_dump({"language": "de"}))
    try:
        assert asset_source.resource_string(5164) == "Stadtzentrum"
    finally:
        asset_source.set_install_path_override(None)


def _write_paphos(install: Path, text: str, lang: str = "en") -> None:
    (install / "resources" / lang / "strings" / "key-value" / "key-value-paphos-strings-utf8.txt").write_text(text, encoding="utf-8")


def test_a_key_only_the_paphos_strings_file_holds_resolves(installed) -> None:
    """The antiquity civs' names live in their own file beside the main one."""
    _write_paphos(installed, '405052 "Bowman"\n')
    asset_source.clear_install_caches()
    assert asset_source.resource_string(405052) == "Bowman"
    assert asset_source.resource_string(5164) == "Town Center"


def test_a_language_folder_without_the_paphos_file_still_resolves_its_main_keys(installed) -> None:
    _write_paphos(installed, '405052 "Bowman"\n')
    de = installed / "resources" / "de" / "strings" / "key-value"
    de.mkdir(parents=True)
    (de / "key-value-strings-utf8.txt").write_text('5164 "Stadtzentrum"\n', encoding="utf-8")
    asset_source.clear_install_caches()
    assert asset_source.resource_string(5164, lang="de") == "Stadtzentrum"
    assert asset_source.resource_string(405052, lang="de") is None


def test_a_mod_copying_a_paphos_key_unchanged_renames_nothing(installed, tmp_path) -> None:
    """GH #271's rule over every file of the game's own chain: an unchanged copy is no rename."""
    from descape import game_dataset

    _write_paphos(installed, '405052 "Bowman"\n405053 "Hoplite"\n')
    mod_strings = tmp_path / "mod" / "resources" / "en" / "strings" / "key-value"
    mod_strings.mkdir(parents=True)
    (mod_strings / "key-value-strings-utf8.txt").write_text('405052 "Bowman"\n405053 "Phalanx"\n5164 "Town Center"\n', encoding="utf-8")
    game_dataset.set_data_mod(game_dataset.DataModTables("paphos-copy", game_dataset.TABLES_DIR, tmp_path / "mod", "A mod"))
    try:
        assert asset_source.data_mod_string_ids() == {405052, 405053, 5164}
        assert asset_source.data_mod_changed_string_ids() == {405053}
    finally:
        game_dataset.set_data_mod(None)


@pytest.mark.usefixtures("_no_install_env")
def test_set_install_path_override_invalidates_the_string_table_cache(tmp_path) -> None:
    """A key resolved under one install must not survive switching to a
    second install (or to none) that does not carry it."""
    install = _install_with_strings(tmp_path)
    asset_source.set_install_path_override(install)
    try:
        assert asset_source.resource_string(5164) == "Town Center"
    finally:
        asset_source.set_install_path_override(None)
    assert asset_source.resource_string(5164) is None


@pytest.mark.usefixtures("_no_install_env")
def test_clear_install_caches_forgets_an_install_read_from_another_config(tmp_path, monkeypatch) -> None:
    """The between-tests leak: a lookup cached against the developer's real
    config (install visible) must not survive into the next test's fake one."""
    from descape import object_catalog

    install = tmp_path / "install"
    strings_dir = install / "resources" / "en" / "strings" / "key-value"
    strings_dir.mkdir(parents=True)
    (strings_dir / "key-value-strings-utf8.txt").write_text('5397 "Fake Oak"\n', encoding="utf-8")
    real_config = tmp_path / "real" / "config.yaml"
    real_config.parent.mkdir()
    real_config.write_text(f"aoe2de_install: {install}\n")
    fake_config = asset_source.CONFIG_PATH
    monkeypatch.setattr(asset_source, "CONFIG_PATH", real_config)
    asset_source.clear_install_caches()
    try:
        assert object_catalog.display_name(349) == "Fake Oak"
        monkeypatch.setattr(asset_source, "CONFIG_PATH", fake_config)
        assert asset_source.get_install_path() == install, "not cached -- the test proves nothing"

        asset_source.clear_install_caches()

        assert asset_source.get_install_path() is None
        assert object_catalog.display_name(349) == "Tree Oak"
    finally:
        asset_source.clear_install_caches()


def test_clear_install_caches_keeps_the_override(tmp_path) -> None:
    asset_source.set_install_path_override(tmp_path)
    try:
        asset_source.clear_install_caches()
        assert asset_source.get_install_path() == tmp_path
    finally:
        asset_source.set_install_path_override(None)


def test_every_test_starts_with_the_install_caches_cleared() -> None:
    """conftest's _isolated_settings must call clear_install_caches() before
    its yield: pytest-qt's post-teardown processEvents() can cache the real
    config's install between tests, after any teardown-side clear has run."""
    source = inspect.getsource(conftest._isolated_settings)
    body = ast.parse(textwrap.dedent(source)).body[0].body
    yield_at = next(i for i, node in enumerate(body) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Yield))
    calls = [
        node.func.attr
        for stmt in body[:yield_at]
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert "clear_install_caches" in calls


def test_get_language_defaults_to_en_with_no_config() -> None:
    assert asset_source.get_language() == "en"


def test_get_language_reads_the_config_key() -> None:
    asset_source.CONFIG_PATH.write_text(yaml.safe_dump({"language": "fr"}))
    assert asset_source.get_language() == "fr"


def test_get_language_tolerates_a_malformed_config() -> None:
    asset_source.CONFIG_PATH.write_text("not: valid: yaml: at: all: [")
    assert asset_source.get_language() == "en"


# --- terrain average colour, recorded by the first decode (copy-paste perf plan, Step 2; GH #326) ---


@pytest.fixture
def fresh_average_cache():
    asset_source.get_terrain_average_color.cache_clear()
    yield
    asset_source.get_terrain_average_color.cache_clear()


def test_a_stand_in_textures_average_colour_opens_no_file(fresh_average_cache, _no_install_env, monkeypatch) -> None:
    """A terrain with no file averages get_terrain_texture_array()'s stand-in."""
    import numpy as np
    from PIL import Image

    arr = np.zeros((512, 512, 3), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = 40, 120, 200
    arr[: arr.shape[0] // 2, :, 0] = 80  # top half redder: the mean is not one pixel's value
    monkeypatch.setattr(asset_source, "get_terrain_texture_array", lambda _tid: arr)

    def refuse(*_a, **_k):
        raise AssertionError("get_terrain_average_color decoded the texture file")

    monkeypatch.setattr(Image, "open", refuse)
    assert asset_source.get_terrain_average_color(10) == (60, 120, 200)


def test_the_average_colour_is_none_without_a_texture_array(fresh_average_cache, _no_install_env, monkeypatch) -> None:
    monkeypatch.setattr(asset_source, "get_terrain_texture_array", lambda _tid: None)
    assert asset_source.get_terrain_average_color(10) is None


def _dds_average(path: Path) -> tuple[int, int, int]:
    """The pre-2026-09-29 definition: the full .dds resized straight to 32x32."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        pixels = np.asarray(img.convert("RGB").resize((32, 32))).reshape(-1, 3)
    return tuple(int(total) // len(pixels) for total in pixels.sum(axis=0, dtype=np.int64))


@pytest.mark.corpus
def test_the_terrain_colour_is_the_dds_average_on_every_real_terrain(fresh_average_cache) -> None:
    """Needs AOE2DE_INSTALL_PATH. Exact since GH #326, whichever decode records it:
    the 512 px array it used to come from moved terrain 23 (g_wt3.dds) by 1."""
    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH (conftest hides config.yaml)")
    differing = {}
    checked = 0
    for terrain_id in sorted(asset_source._terrain_texture_map()):
        path = asset_source.get_terrain_texture_path(terrain_id)
        if path is None:
            continue
        checked += 1
        old, new = _dds_average(path), asset_source.get_terrain_average_color(terrain_id)
        if old != new:
            differing[terrain_id] = (old, new)
    assert checked > 100, f"only {checked} terrains have a texture -- is the install complete?"
    assert not differing, f"average colours moved: {differing}"


@pytest.mark.corpus
def test_every_real_texture_loads_at_the_coarsest_and_finest_level_size(fresh_average_cache) -> None:
    """Needs AOE2DE_INSTALL_PATH. GH #326: every mapped file decodes at both ends
    of the ladder, and the finest level's texture is no larger than the largest
    source, so the 2048 px files are never enlarged (the 512 and 1024 px ones are)."""
    import struct

    from descape import render_paint

    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH (conftest hides config.yaml)")
    finest = asset_source.terrain_texture_size(max(render_paint.FINEST_TILE_PIXELS.values()))
    sides = {}
    for terrain_id in sorted(asset_source._terrain_texture_map()):
        path = asset_source.get_terrain_texture_path(terrain_id)
        if path is None or path in sides:
            continue
        with open(path, "rb") as f:
            height, width = struct.unpack("<II", f.read(20)[12:20])
        sides[path] = max(width, height)
        for size in (asset_source.terrain_texture_size(16), finest):
            arr = asset_source.terrain_texture_at(terrain_id, size)
            assert arr is not None and arr.shape == (size, size, 3), (path.name, size)
        asset_source.clear_install_caches()
    assert len(sides) > 80, f"only {len(sides)} texture files -- is the install complete?"
    assert finest <= max(sides.values()), (finest, max(sides.values()))


# --- terrain texture loads (first-paint-terrain-textures plan) ---


def _shared_file_ids() -> tuple[int, int]:
    """Two terrain ids the committed map points at the same texture file."""
    by_file: dict[str, list[int]] = {}
    for tid, name in sorted(asset_source._terrain_texture_map().items()):
        by_file.setdefault(name, []).append(tid)
    return next(tuple(ids[:2]) for ids in by_file.values() if len(ids) >= 2)


def _texture_install(root: Path, terrain_ids) -> Path:
    """A fake install whose mapped .dds names hold small PNGs (PIL sniffs content), one colour per file."""
    from PIL import Image

    tex_dir = root / asset_source.TERRAIN_TEXTURE_SUBPATH
    tex_dir.mkdir(parents=True, exist_ok=True)
    for tid in terrain_ids:
        name = asset_source._terrain_texture_map()[tid]
        Image.new("RGB", (16, 16), (tid % 251, 40, 200)).save(tex_dir / name, format="PNG")
    return root


@pytest.fixture
def texture_install(tmp_path):
    ids = _shared_file_ids()
    other = next(t for t in sorted(asset_source._terrain_texture_map()) if t not in ids)
    asset_source.set_install_path_override(_texture_install(tmp_path / "install", (*ids, other)))
    yield (*ids, other)
    asset_source.set_install_path_override(None)


@pytest.fixture
def traced():
    from descape import perf_trace

    perf_trace.reset()
    perf_trace.enable(True)
    yield perf_trace
    perf_trace.enable(False)
    perf_trace.reset()


def test_a_texture_load_is_recorded_for_perf_trace_and_a_hit_is_not(texture_install, traced) -> None:
    _a, _b, other = texture_install
    assert asset_source.get_terrain_texture_array(other) is not None
    assert asset_source.get_terrain_texture_array(other) is not None
    traced._drain_textures()
    assert traced._textures_pending.files == 1


@pytest.fixture
def counted_opens(monkeypatch):
    from PIL import Image

    opened: list = []
    real_open = Image.open

    def counting_open(path, *args, **kwargs):
        opened.append(Path(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)
    return opened


REFERENCE_PX = asset_source.TEXTURE_REFERENCE_TILE_PIXELS
REFERENCE_SIZE = asset_source.terrain_texture_size(REFERENCE_PX)


def test_two_ids_sharing_a_file_share_one_read_only_array_and_one_open(texture_install, counted_opens) -> None:
    a, b, other = texture_install
    arr_a = asset_source.get_terrain_texture_array(a)
    arr_b = asset_source.get_terrain_texture_array(b)
    assert arr_a is arr_b
    assert asset_source.get_terrain_texture_array(other) is not arr_a
    assert len(counted_opens) == 2, counted_opens
    assert arr_a.shape == (REFERENCE_SIZE, REFERENCE_SIZE, 3)
    assert not arr_a.flags.writeable
    with pytest.raises(ValueError):
        arr_a[0, 0, 0] = 1


def test_each_level_loads_its_own_texture_size_from_the_file_once(texture_install, counted_opens) -> None:
    """GH #326: a level of tile_px crops a texture TERRAIN_TEXTURE_SPAN tiles wide,
    resized from the source file (16 px here, so enlarged), not from another level."""
    a, b, _other = texture_install
    levels = (16, 64, 192)
    arrays = {}
    for px in levels:
        size = asset_source.terrain_texture_size(px)
        assert size == asset_source.TERRAIN_TEXTURE_SPAN * px and size % px == 0
        arrays[px] = asset_source.terrain_texture_at(a, size)
        assert arrays[px].shape == (size, size, 3) and not arrays[px].flags.writeable
        assert asset_source.terrain_texture_at(b, size) is arrays[px], "ids sharing a file share each level"
    assert len(counted_opens) == len(levels), counted_opens
    assert asset_source.get_terrain_texture_array(a) is arrays[asset_source.TEXTURE_REFERENCE_TILE_PIXELS]


def test_a_level_load_records_the_average_colour_so_it_opens_nothing_more(
    texture_install, counted_opens, fresh_average_cache
) -> None:
    _a, _b, other = texture_install
    path = asset_source.get_terrain_texture_path(other)
    assert asset_source.terrain_average_color_if_loaded(other) is None and asset_source.loaded_texture_count() == 0
    asset_source.terrain_texture_at(other, asset_source.terrain_texture_size(32))
    opened = len(counted_opens)
    assert asset_source.loaded_texture_count() == 1
    assert asset_source.terrain_average_color_if_loaded(other) == asset_source.get_terrain_average_color(other)
    assert len(counted_opens) == opened, "the average re-opened a decoded file"
    assert asset_source.get_terrain_average_color(other) == _dds_average(path)


def test_the_average_colour_of_an_undecoded_file_decodes_it_once(texture_install, counted_opens, fresh_average_cache) -> None:
    a, b, _other = texture_install
    average = asset_source.get_terrain_average_color(a)
    assert asset_source.get_terrain_average_color(b) == average
    assert len(counted_opens) == 1, "ids sharing a file decode it once for the average"
    assert average == _dds_average(asset_source.get_terrain_texture_path(a))


def test_clear_install_caches_drops_the_loaded_textures(texture_install, counted_opens) -> None:
    a, _b, _other = texture_install
    first = asset_source.get_terrain_texture_array(a)
    asset_source.clear_install_caches()
    assert asset_source.get_terrain_texture_array(a) is not first
    assert len(counted_opens) == 2
    assert asset_source.texture_cache_stats() == (1, first.nbytes)


def test_the_texture_cache_drops_the_least_recently_used_load_past_its_byte_budget(
    texture_install, counted_opens, monkeypatch, pool
) -> None:
    """GH #326: every level's textures can reach ~500 MB on a big map, so the cache holds a byte budget."""
    a, _b, other = texture_install
    small, large = (asset_source.terrain_texture_size(px) for px in (16, 32))
    one = small * small * 3
    monkeypatch.setattr(asset_source, "TEXTURE_CACHE_BUDGET_BYTES", 2 * one)
    first_a = asset_source.terrain_texture_at(a, small)
    asset_source.terrain_texture_at(other, small)
    assert asset_source.textures_loaded([a, other], [16])
    assert asset_source.terrain_texture_at(a, small) is first_a, "a hit marks a as recently used"
    assert asset_source.texture_cache_stats() == (2, 2 * one) and len(counted_opens) == 2
    asset_source.terrain_texture_at(a, asset_source.terrain_texture_size(8))
    assert asset_source.terrain_texture_at(a, small) is first_a, "a survived; other was least recent"
    assert asset_source.texture_cache_stats()[1] <= 2 * one
    opened = len(counted_opens)
    assert not asset_source.textures_loaded([other], [16])
    assert asset_source.prefetch_terrain_textures([other], [16]) == 1, "a dropped load is loaded again"
    asset_source.terrain_texture_at(other, small)
    assert len(counted_opens) == opened + 1
    big = asset_source.terrain_texture_at(a, large)
    assert big.nbytes > 2 * one and asset_source.texture_cache_stats() == (1, big.nbytes), "one oversize load stays"
    assert asset_source.terrain_texture_at(a, large) is big


def test_textures_loaded_checks_each_size_and_variant_and_leaves_pending_loads_to_prefetch(texture_install, monkeypatch):
    a, b, _other = texture_install
    monkeypatch.setattr(asset_source, "_prefetch_executor", _InlineExecutor())
    ids = [a, b, 10**6]  # shared file and a missing file
    asset_source.terrain_texture_at(a, REFERENCE_SIZE)
    assert asset_source.textures_loaded(ids, [REFERENCE_PX])
    assert not asset_source.textures_loaded(ids, [REFERENCE_PX, 16])
    assert not asset_source.textures_loaded(ids, [REFERENCE_PX], angled=True)

    assert asset_source.prefetch_terrain_textures(ids, [REFERENCE_PX], angled=True) == 1
    assert not asset_source.textures_loaded(ids, [REFERENCE_PX], angled=True), "pending is not resident"
    assert not asset_source.textures_loaded(ids, [REFERENCE_PX]), "prefetch must cancel the other variant"
    asset_source.terrain_texture_at(a, REFERENCE_SIZE, angled=True)
    assert asset_source.textures_loaded(ids, [REFERENCE_PX], angled=True)
    assert asset_source.textures_loaded(ids, [REFERENCE_PX])


class _InlineExecutor:
    """Runs a prefetch at submit() and hands back its finished Future."""

    def submit(self, fn, *args):
        from concurrent.futures import Future

        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:  # noqa: BLE001
            future.set_exception(exc)
        return future


@pytest.fixture(params=["inline", "threads"])
def pool(request, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    executor = _InlineExecutor() if request.param == "inline" else ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(asset_source, "_prefetch_executor", executor)
    yield request.param
    if request.param == "threads":
        executor.shutdown(wait=True)


@pytest.fixture
def threads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    executor = ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(asset_source, "_prefetch_executor", executor)
    yield executor
    executor.shutdown(wait=True)


def _blocking_loader(monkeypatch, release, started=None):
    """_decode_texture that holds pool threads until `release` is set; returns its call log.
    `started`, if given, is set once a pool thread is inside the load."""
    import threading

    calls: list[str] = []
    real = asset_source._decode_texture

    def loader(path):
        name = threading.current_thread().name
        calls.append(name)
        if name != "MainThread":
            if started is not None:
                started.set()
            assert release.wait(10), "the test never released the pool load"
        return real(path)

    monkeypatch.setattr(asset_source, "_decode_texture", loader)
    return calls


def test_prefetch_then_get_equals_a_serial_load_and_opens_each_file_once(texture_install, counted_opens, pool) -> None:
    import numpy as np

    a, b, other = texture_install
    serial = {
        tid: asset_source._load_texture(asset_source.get_terrain_texture_path(tid), REFERENCE_SIZE)[0]
        for tid in texture_install
    }
    counted_opens.clear()
    assert asset_source.prefetch_terrain_textures([a, b, other, a], [REFERENCE_PX]) == 2, "one load per file"
    for tid in texture_install:
        assert np.array_equal(asset_source.get_terrain_texture_array(tid), serial[tid])
    assert sorted(counted_opens) == sorted({asset_source.get_terrain_texture_path(t) for t in texture_install})
    assert asset_source.prefetch_terrain_textures([a, other], [REFERENCE_PX]) == 0, "cached loads are not loaded again"
    assert asset_source.prefetch_terrain_textures([a, other], [REFERENCE_PX, 32]) == 2, "another level is another load"
    asset_source.terrain_texture_at(a, asset_source.terrain_texture_size(32))
    asset_source.terrain_texture_at(other, asset_source.terrain_texture_size(32))
    assert not asset_source._pending


def test_a_multi_level_prefetch_opens_each_file_once_and_equals_serial_loads(texture_install, counted_opens, pool) -> None:
    import numpy as np

    _a, b, other = texture_install
    pxs = [32, 16, REFERENCE_PX]
    sizes = [asset_source.terrain_texture_size(px) for px in pxs]
    paths = [asset_source.get_terrain_texture_path(t) for t in (b, other)]
    serial = {(p, s): asset_source._load_texture(p, s)[0] for p in paths for s in sizes}
    counted_opens.clear()
    assert asset_source.prefetch_terrain_textures([b, other], pxs) == 6
    for (path, size), expected in serial.items():
        assert np.array_equal(asset_source._texture_for_path(path, size), expected)
    assert sorted(counted_opens) == sorted(paths), "one decode per file, whatever the sizes"


def test_a_later_prefetch_call_runs_ahead_of_an_earlier_calls_queued_loads(texture_install, one_thread, monkeypatch) -> None:
    """The level warm's anchor ahead of the open's reference level (GH #326)."""
    import threading

    a, _b, other = texture_install
    release, started = threading.Event(), threading.Event()
    _blocking_loader(monkeypatch, release, started)
    order: list[tuple[str, int]] = []
    real_sized = asset_source._sized_texture

    def sized(rgb, size):
        order.append((threading.current_thread().name, size))
        return real_sized(rgb, size)

    monkeypatch.setattr(asset_source, "_sized_texture", sized)
    assert asset_source.prefetch_terrain_textures([a], [REFERENCE_PX]) == 1
    assert started.wait(10), "the pool never started the held load"
    assert asset_source.prefetch_terrain_textures([other], [REFERENCE_PX]) == 1
    assert asset_source.prefetch_terrain_textures([other], [16]) == 1
    release.set()
    for _gen, future in list(asset_source._pending.values()):
        future.result(timeout=10)
    assert [size for _name, size in order] == [REFERENCE_SIZE, asset_source.terrain_texture_size(16), REFERENCE_SIZE]


def _resize_order(texture_install, monkeypatch, *calls) -> list[int]:
    """Holds a load of the first file at the reference level on one_thread, makes each
    (tile_pxs, back) prefetch call for the other file, then returns every resize's size in order."""
    import threading

    a, _b, other = texture_install
    release, started = threading.Event(), threading.Event()
    _blocking_loader(monkeypatch, release, started)
    order: list[int] = []
    real_sized = asset_source._sized_texture
    monkeypatch.setattr(asset_source, "_sized_texture", lambda rgb, size: order.append(size) or real_sized(rgb, size))
    assert asset_source.prefetch_terrain_textures([a], [REFERENCE_PX]) == 1
    assert started.wait(10), "the pool never started the held load"
    for pxs, back in calls:
        asset_source.prefetch_terrain_textures([other], pxs, back=back)
    release.set()
    for _gen, future in list(asset_source._pending.values()):
        future.result(timeout=10)
    return order


def test_a_re_anchor_moves_an_already_queued_level_to_the_front(texture_install, one_thread, monkeypatch) -> None:
    """A level queued as a neighbour, then anchored on, resizes ahead of the call's new sizes;
    the earlier job keeps the size this call did not ask for."""
    order = _resize_order(texture_install, monkeypatch, ([32, 16], False), ([16, REFERENCE_PX], False))
    s16, s32 = asset_source.terrain_texture_size(16), asset_source.terrain_texture_size(32)
    assert order == [REFERENCE_SIZE, s16, REFERENCE_SIZE, s32]


def test_a_back_prefetch_queues_behind_and_moves_nothing(texture_install, one_thread, monkeypatch) -> None:
    """The settled load's whole ladder waits behind the level warm's loads, and a later warm
    takes only its own sizes out of it."""
    s16, s32, s128 = (asset_source.terrain_texture_size(px) for px in (16, 32, 128))
    order = _resize_order(
        texture_install, monkeypatch, ([16], False), ([128, 32, 16], True), ([32], False),
    )
    assert order == [REFERENCE_SIZE, s32, s16, s128]


def test_prefetch_skips_ids_without_a_texture(texture_install, pool) -> None:
    missing = next(t for t in sorted(asset_source._terrain_texture_map()) if t not in texture_install)
    assert asset_source.prefetch_terrain_textures([missing, 10**6], [REFERENCE_PX]) == 0


def test_a_get_racing_a_pending_load_waits_for_it_instead_of_reloading(texture_install, threads, monkeypatch) -> None:
    import threading

    from descape import perf_trace

    _a, _b, other = texture_install
    release = threading.Event()
    calls = _blocking_loader(monkeypatch, release)
    perf_trace.reset()
    perf_trace.enable(True)
    try:
        assert asset_source.prefetch_terrain_textures([other], [REFERENCE_PX]) == 1
        timer = threading.Timer(0.1, release.set)
        timer.start()
        arr = asset_source.get_terrain_texture_array(other)
        timer.join()
        perf_trace._drain_textures()
        agg = perf_trace._textures_pending
    finally:
        perf_trace.enable(False)
        perf_trace.reset()
    assert arr is not None and len(calls) == 1 and calls[0] != "MainThread", calls
    assert agg.files == 0 and agg.pool_files == 1 and agg.wait_ms > 0, "the get waited on the pool's load"


def test_a_failing_prefetch_raises_at_the_get(texture_install, pool, monkeypatch) -> None:
    _a, _b, other = texture_install
    real = asset_source._decode_texture
    failures = [OSError("truncated texture")]

    def fails_once(path):
        if failures:
            raise failures.pop()
        return real(path)

    monkeypatch.setattr(asset_source, "_decode_texture", fails_once)
    asset_source.prefetch_terrain_textures([other], [REFERENCE_PX])
    with pytest.raises(OSError, match="truncated texture"):
        asset_source.get_terrain_texture_array(other)
    assert asset_source.get_terrain_texture_array(other) is not None, "a failed prefetch is not cached"


@pytest.fixture
def one_thread(monkeypatch):
    """A one-worker pool, so a second prefetch queues behind a held first one."""
    from concurrent.futures import ThreadPoolExecutor

    executor = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(asset_source, "_prefetch_executor", executor)
    yield executor
    executor.shutdown(wait=True)


def _running_and_queued(texture_install, monkeypatch):
    """Prefetches both texture files on one_thread: (release, running future, queued future)."""
    import threading

    a, _b, other = texture_install
    release, started = threading.Event(), threading.Event()
    _blocking_loader(monkeypatch, release, started)
    assert asset_source.prefetch_terrain_textures([a, other], [REFERENCE_PX]) == 2
    # submit() returns before the worker picks the item up; a clear before that cancels it too.
    assert started.wait(10), "the pool never started the first load"
    running, queued = (future for _gen, future in asset_source._pending.values())
    assert not queued.running()
    return release, running, queued


def test_clear_cancels_a_queued_prefetch(texture_install, one_thread, monkeypatch) -> None:
    release, running, queued = _running_and_queued(texture_install, monkeypatch)
    asset_source.clear_install_caches()
    release.set()
    assert queued.cancelled(), "an install change still decodes a queued file"
    running.result(timeout=10)


def test_shutting_the_pool_down_cancels_queued_prefetches_without_waiting(texture_install, one_thread, monkeypatch) -> None:
    release, running, queued = _running_and_queued(texture_install, monkeypatch)
    asset_source.shutdown_prefetch_pool()
    try:
        assert queued.cancelled() and not running.done(), "shutdown waited on, or decoded, a queued load"
        assert asset_source._prefetch_executor is None and not asset_source._pending
        assert one_thread._shutdown
    finally:
        release.set()
    running.result(timeout=10)


def test_clear_during_a_pending_load_discards_it(texture_install, threads, monkeypatch) -> None:
    import threading

    _a, _b, other = texture_install
    release, started = threading.Event(), threading.Event()
    calls = _blocking_loader(monkeypatch, release, started)
    asset_source.prefetch_terrain_textures([other], [REFERENCE_PX])
    [(_gen, future)] = asset_source._pending.values()
    assert started.wait(10), "the pool never started the load"
    asset_source.clear_install_caches()
    release.set()
    stale, _average = future.result(timeout=10)
    arr = asset_source.get_terrain_texture_array(other)
    assert arr is not stale, "a load from before the clear was served"
    assert calls[-1] == "MainThread" and len(calls) == 2, calls


def test_a_sized_blend_mask_equals_the_red_band_of_its_rgb_resize(tmp_path) -> None:
    """The red-band-only resize (TASK-031.26) is a render input: L and RGB mask files at the
    finest and coarsest ladder sizes (up and down), an odd one and the file's own must match
    resizing all of RGB and keeping red."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(31026)
    mask_dir = tmp_path / "install" / asset_source.TERRAIN_MASK_SUBPATH
    mask_dir.mkdir(parents=True)
    Image.fromarray(rng.integers(0, 256, (512, 512), dtype=np.uint8), "L").save(mask_dir / "l.png")
    Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8), "RGB").save(mask_dir / "rgb.png")
    asset_source.set_install_path_override(tmp_path / "install")
    try:
        for name in ("l.png", "rgb.png"):
            for size in (asset_source.terrain_texture_size(192), asset_source.terrain_texture_size(8), 161, 512):
                with Image.open(mask_dir / name) as img:
                    rgb = img.convert("RGB")
                    want = np.array(rgb if rgb.size == (size, size) else rgb.resize((size, size)))[:, :, 0]
                got = asset_source._sized_terrain_mask(name, size)
                assert got is not None and got.dtype == np.uint8 and not got.flags.writeable
                assert np.array_equal(got, want), (name, size)
    finally:
        asset_source.set_install_path_override(None)


# --- TASK-691: the angled (Stepped and Sloped) variant ---


def _noisy_file(tid: int) -> Path:
    """Overwrites tid's fixture file with noise, so a prefilter changes it."""
    import numpy as np
    from PIL import Image

    path = asset_source.get_terrain_texture_path(tid)
    noise = np.random.default_rng(691).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    Image.fromarray(noise).save(path, format="PNG")
    return path


def _prefiltered(sharp):
    """ANGLED_PREFILTER by np.roll, independently of asset_source's padded slices."""
    import numpy as np

    (dr, dc), weights = asset_source.ANGLED_PREFILTER
    half, total = len(weights) // 2, sum(weights)
    acc = np.full(sharp.shape, total // 2, dtype=np.int64)
    for i, weight in enumerate(weights):
        k = i - half
        acc += weight * np.roll(sharp, (-k * dr, -k * dc), axis=(0, 1)).astype(np.int64)
    return (acc // total).astype(np.uint8)


def test_the_angled_variant_is_the_sharp_texture_prefiltered_with_wrapped_edges(texture_install) -> None:
    import numpy as np

    _a, _b, other = texture_install
    _noisy_file(other)
    size = asset_source.terrain_texture_size(16)
    sharp = asset_source.terrain_texture_at(other, size)
    angled = asset_source.terrain_texture_at(other, size, angled=True)
    assert np.array_equal(angled, _prefiltered(sharp)) and not np.array_equal(angled, sharp)
    assert not angled.flags.writeable and angled.dtype == np.uint8
    assert asset_source.terrain_texture_at(other, size, angled=True) is angled
    assert asset_source.terrain_texture_at(other, size) is sharp, "the sharp get is its own entry"
    assert asset_source.texture_cache_stats() == (2, sharp.nbytes + angled.nbytes)


def test_a_stand_in_texture_is_never_prefiltered(_no_install_env, monkeypatch) -> None:
    import numpy as np

    arr = np.random.default_rng(0).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    monkeypatch.setattr(asset_source, "get_terrain_texture_path", lambda _tid: None)
    monkeypatch.setattr(asset_source, "get_terrain_texture_array", lambda _tid: arr)
    assert asset_source.terrain_texture_at(3, 40, angled=True) is arr


def test_an_angled_prefetch_serves_the_angled_get_and_not_the_sharp_one(texture_install, pool, traced) -> None:
    import numpy as np

    _a, _b, other = texture_install
    path = _noisy_file(other)
    serial = asset_source._load_texture(path, REFERENCE_SIZE, True)[0]
    assert asset_source.prefetch_terrain_textures([other], [REFERENCE_PX], angled=True) == 1
    assert np.array_equal(asset_source.terrain_texture_at(other, REFERENCE_SIZE, angled=True), serial)
    traced._drain_textures()
    assert traced._textures_pending.files == 0, "the angled get loaded instead of taking the prefetch"
    sharp = asset_source.get_terrain_texture_array(other)
    traced._drain_textures()
    assert traced._textures_pending.files == 1 and not np.array_equal(sharp, serial)


def test_a_prefetch_drops_the_other_variants_untaken_loads_of_its_files(texture_install, one_thread, monkeypatch) -> None:
    """A style switch must not strand the old variant's finished loads outside the cache budget."""
    import threading

    a, _b, other = texture_install
    path = asset_source.get_terrain_texture_path(other)
    release, started = threading.Event(), threading.Event()
    _blocking_loader(monkeypatch, release, started)
    assert asset_source.prefetch_terrain_textures([a], [REFERENCE_PX], angled=True) == 1
    assert started.wait(10), "the pool never started the held load"
    assert asset_source.prefetch_terrain_textures([other], [REFERENCE_PX, 16]) == 2
    sharp = [f for key, (_gen, f) in asset_source._pending.items() if key[0] == path]
    assert asset_source.prefetch_terrain_textures([other], [REFERENCE_PX], angled=True) == 1
    release.set()
    assert all(f.cancelled() for f in sharp)
    assert [key for key in asset_source._pending if key[0] == path] == [(path, REFERENCE_SIZE, True)]
    for _gen, future in list(asset_source._pending.values()):
        future.result(timeout=10)
