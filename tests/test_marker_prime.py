"""Generated markers use the same keys and pixels in the prime and the iso walk."""

from concurrent.futures import Future

from test_level_warm import Unit, _layer_key, _scenario, _step_all

from descape import editor_markers, marker_prime, render_iso, unit_sprites
from descape.render_cache import IsoChunkCache


class _InlinePool:
    def __init__(self):
        self.jobs = []

    def submit(self, func, *args):
        self.jobs.append(args[0])
        future = Future()
        future.set_result(func(*args))
        return future


def test_finest_walk_uses_the_primed_blockers_with_unchanged_pixels(monkeypatch):
    scenario = _scenario([[Unit(2.5, 2.5, 2423)], [Unit(7.5, 7.5, 2424)]])
    scenario.unit_gen = 0
    elevations, proj = render_iso.elevations_and_proj(scenario)
    pool = _InlinePool()
    monkeypatch.setattr(marker_prime, "_pool", pool)
    marker = unit_sprites.marker_for
    calls = []

    def record(*args):
        calls.append(args)
        return marker(*args)

    monkeypatch.setattr(unit_sprites, "marker_for", record)

    def walk(prime):
        marker.cache_clear()
        editor_markers.clear_caches()
        cache = IsoChunkCache(scenario, elevations, proj, proj.half_w * 2, sprites=True)
        mip = cache.mip_levels()[-1]
        job = cache.level_warm_job(mip)
        assert job is not None and job.kind == "walk"
        if prime:
            marker_prime.MarkerPrimer().queue(cache, scenario)
        before = editor_markers.marker_layers.cache_info().misses
        calls.clear()
        (layer, *_), _ = _step_all(job.gen)
        return _layer_key(layer), editor_markers.marker_layers.cache_info().misses - before

    cold, misses = walk(prime=False)
    assert not pool.jobs and misses == 2
    warm, misses = walk(prime=True)
    assert len(pool.jobs) == 1
    assert {key for key in pool.jobs[0] if key[2] == max(k[2] for k in pool.jobs[0])} == set(calls)
    assert misses == 0
    assert warm == cold


def test_queue_deduplicates_and_skips_install_art(monkeypatch):
    class Cache:
        sizes = (48, 96)

        def mip_levels(self):
            return range(len(self.sizes))

        def mip_tile_px(self, mip):
            return self.sizes[mip]

    pool = _InlinePool()
    monkeypatch.setattr(marker_prime, "_pool", pool)
    cache = Cache()
    primer = marker_prime.MarkerPrimer()
    scenario = _scenario([[Unit(2.5, 2.5, 837), Unit(3.5, 3.5, 4)], []])
    scenario.unit_gen = 0
    primer.queue(cache, scenario)
    assert not pool.jobs
    scenario.unit_manager.units[1].extend([Unit(3.5, 3.5, 2424), Unit(7.5, 7.5, 2424)])
    scenario.unit_gen += 1
    primer.queue(cache, scenario)
    scenario.unit_gen += 1  # A move leaves the same keys.
    primer.queue(cache, scenario)
    assert pool.jobs == [(("blocker", 1, 24, (3, 1)), ("blocker", 1, 48, (3, 1)))]
    cache.sizes = (48, 96, 192)
    primer.queue(cache, scenario)
    assert len(pool.jobs) == 2 and pool.jobs[-1][-1] == ("blocker", 1, 96, (3, 1))
    scenario.team_indices = (0, 2)
    primer.queue(cache, scenario)
    assert len(pool.jobs) == 3 and pool.jobs[-1][-1] == ("blocker", 2, 96, (3, 1))


def test_generation_change_stops_superseded_work(monkeypatch):
    generations = iter(((1, 1), (2, 1)))
    calls = []
    monkeypatch.setattr(marker_prime, "_generation", lambda: next(generations))
    monkeypatch.setattr(unit_sprites, "marker_for", lambda *args: calls.append(args))
    keys = [("blocker", 0, 24, (1, 3)), ("blocker", 0, 48, (1, 3))]
    marker_prime._prime(keys, (1, 1))
    assert calls == keys[:1]


def test_window_defers_the_prime_until_the_loads_paints_settle(monkeypatch):
    """The worker slowed the load's first repaint by a median 16 ms (TASK-031.96 V3)."""
    from pathlib import Path

    import pytest

    import conftest

    if not conftest.PYQT5_AVAILABLE:
        pytest.skip("PyQt5 not importable")
    from descape import settings

    monkeypatch.setattr(settings, "get_preload_zoom_levels", lambda: True)
    window = conftest.stepped_window(Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario",
                                     show=False)
    try:
        queued = []

        class Primer:
            def queue(self, cache, scenario):
                queued.append((cache, scenario))

        window._marker_primer = Primer()
        assert window._pending_paint_report is not None, "an unshown load's paint report stays pending"
        window._start_level_warm()
        assert not queued
        window._emit_paint_report()
        assert queued == [(window._cache, window.scenario)]
        window._start_level_warm()
        assert len(queued) == 2

        def fail(*args, **kwargs):
            raise RuntimeError("render failed")

        # A load that fails after opening its report must not hold the prime back for good.
        monkeypatch.setattr(window, "_render_current", fail)
        with pytest.raises(RuntimeError):
            window.load_scenario(Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario")
        assert window._pending_paint_report is None
    finally:
        conftest.close_window(window)
