"""tools/bench_fill_attribution.py, bench_gui_zoom's --fill-attribution (TASK-031.89 M0):
a fill's tag says whether a prime walk or something else paid it, and a walk
closed inside its Stepped assembly is counted with the assembly ms it loses."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from test_farm_terrain import fake_farm  # noqa: F401 -- a fixture
from test_native_composite import native_kernel, synthetic_textures  # noqa: F401 -- fixtures
from test_native_prime import TARGET_MIP, _cold, _seeded, _warm
from test_sprite_edit_bbox import sprite_install  # noqa: F401 -- a fixture
from test_terrain_blend_render import blend_install  # noqa: F401 -- a fixture

from descape import asset_source, composite_backend, native_composite, perf_trace
from tools import bench_gui_zoom as bz

# A tool's own test: full suite only (tests/TEST_STRATEGY.md, Admission).
pytestmark = pytest.mark.slow


@pytest.fixture
def fill_rec(monkeypatch):
    monkeypatch.setattr(perf_trace, "_where_stack", [])
    real = asset_source.get_blend_mask
    rec = bz._Recorder(fill_attribution=True)
    rec.fills.install(rec._wrap)
    yield rec
    rec.restore()
    assert asset_source.get_blend_mask is real


def _tags(rec) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in rec.fills.fills:
        out[f["tag"]] = out.get(f["tag"], 0) + 1
    return out


def test_walk_fills_tag_native_and_a_direct_chunks_tag_other(blend_install, native_kernel, fill_rec) -> None:  # noqa: F811
    with composite_backend.use_backend("native"):
        _cold()
        cache = _seeded("stepped")
        assert {f["tile_px"] for f in fill_rec.fills.fills} == {16}, "the seed paint's own fills, untagged"
        fill_rec.fills.fills.clear()
        _warm(cache, [TARGET_MIP])
        assert cache.native_primed(TARGET_MIP)
        walked = _tags(fill_rec)
        assert walked.get("native", 0) > 0 and set(walked) == {"native"}, walked
        assert [w["end"] for w in fill_rec.fills.walks] == ["finished"]
        # A fresh cache: the walked one's chunks may already hold their masks' output.
        fresh = _seeded("stepped")
        fill_rec.fills.fills[:] = [f for f in fill_rec.fills.fills if f["tag"] == "native"]
        asset_source.get_blend_mask.cache_clear()
        w, h = fresh.canvas_dims(TARGET_MIP)
        cx0, cy0, cx1, cy1 = fresh.chunk_index_range(TARGET_MIP, 0, 0, w, h)
        fresh.get_chunk(TARGET_MIP, (cx0 + cx1) // 2, (cy0 + cy1) // 2)
    after = _tags(fill_rec)
    assert after["native"] == walked["native"] and after.get("other", 0) > 0, after
    bounds = {"notch": (0.0, float("inf"), "none")}
    data = json.loads(json.dumps(fill_rec.fills.data(bounds, [], [])))
    notch = data["passes"]["notch"]
    assert set(notch["fills"]) == {"native", "other"}
    assert sum(w["finished"] for w in notch["walks"].values()) == 1


def test_a_walk_closed_mid_assembly_counts_its_lost_assembly(fill_rec) -> None:
    nc = native_composite
    nc.stepped_tables.cache_clear()
    cache = SimpleNamespace(_levels={0: SimpleNamespace(tile_px=192)}, native_primed=lambda mip: False)
    walk = fill_rec.fills._walk_factory(lambda c, mip: nc.prime_walk(192, 24))(cache, 0)
    record = fill_rec.fills.walks[0]
    while not record["in_assembly"]:
        next(walk)
    next(walk)
    walk.close()
    assert record["end"] == "closed" and record["closed_in_assembly"] and record["assembly_ms"] > 0
    assert nc._ASSEMBLED == {}
    counts = fill_rec.fills.data({"roll": (0.0, float("inf"))}, [], [])["passes"]["roll"]["walks"]["192"]
    assert (counts["started"], counts["closed"], counts["closed_in_assembly"]) == (1, 1, 1)
    assert counts["lost_assembly_ms"] == pytest.approx(record["assembly_ms"], abs=1e-3)
    nc.stepped_tables.cache_clear()


def test_a_walk_closed_between_assembly_and_handoff_still_loses_it(fill_rec) -> None:
    nc = native_composite
    nc.stepped_tables.cache_clear()
    cache = SimpleNamespace(_levels={0: SimpleNamespace(tile_px=96)}, native_primed=lambda mip: False)
    walk = fill_rec.fills._walk_factory(lambda c, mip: nc.prime_walk(96, 12))(cache, 0)
    record = fill_rec.fills.walks[0]
    while not record["assembly_done"]:
        next(walk)
    walk.close()
    assert record["closed_in_assembly"]
    nc.stepped_tables.cache_clear()


def test_a_walk_that_ends_unprimed_is_stopped_and_an_unfinished_one_open(fill_rec) -> None:
    def short(c, mip):
        yield
    cache = SimpleNamespace(_levels={0: SimpleNamespace(tile_px=32)}, native_primed=lambda mip: False)
    stopped = fill_rec.fills._walk_factory(short)(cache, 0)
    for _ in stopped:
        pass
    still = fill_rec.fills._walk_factory(short)(cache, 0)
    next(still)
    counts = fill_rec.fills.data({"notch": (0.0, float("inf"))}, [], [])["passes"]["notch"]["walks"]["32"]
    assert (counts["started"], counts["stopped"], counts["open"], counts["closed"]) == (2, 1, 1, 0)
    still.close()


def test_flag_parses_reaches_the_child_and_off_adds_nothing(monkeypatch) -> None:
    args = bz.build_parser().parse_args(["--fill-attribution"])
    assert args.fill_attribution and "--fill-attribution" in bz.child_command(args, "Stepped", "off", ["notch"])
    off = bz.build_parser().parse_args([])
    assert not off.fill_attribution and "--fill-attribution" not in bz.child_command(off, "Stepped", "off", ["notch"])
    assert bz._Recorder().fills is None
    monkeypatch.setattr(bz, "_pump", lambda s: None)
    bench = SimpleNamespace(clicks=[], flush=list)
    bounds = {"notch": (0.0, 1.0, "none")}
    outputs = {}
    for on in (False, True):
        output: list[str] = []
        bz._finish_report(output, {}, bz._Recorder(fill_attribution=on), bench, bounds)
        outputs[on] = output
    gate_off, gate_on = (json.loads(o[-1][6:]) for o in (outputs[False], outputs[True]))
    assert "fill_attribution" not in gate_off and "fill_attribution" in gate_on
    assert not any("fill attribution" in ln for ln in outputs[False])
    assert any(ln.startswith("=== fill attribution") for ln in outputs[True])
