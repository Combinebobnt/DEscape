"""TASK-031.98 Step 1's attribution: the crossing class and the composed chunks' tags."""

from __future__ import annotations

import json

import pytest

from testkit import render_family
from tools import bench_crossing as bc
from tools import bench_gui_zoom as bz

# A tool's own test: full suite only (tests/TEST_STRATEGY.md, Admission).
pytestmark = pytest.mark.slow


def _click(idx, t, mip, resid=0.8, accepted=True, resident=True) -> bz.Click:
    c = bz.Click("roll", idx, -1, accepted, 100.0, 90.0, mip[0], mip[1], resident, resid, t, t + 0.001, t + 0.002)
    c.window_end = t + 0.03
    return c


def _stats(clicks, bracket):
    """Each click's first frame starts right after its handler, with `bracket`."""
    frames = [bz.Frame(c.t_exit + 0.001, c.t_exit + 0.010, dict(bracket), c.mip_after) for c in clicks]
    return {id(c): bz.click_stats(c, frames, []) for c in clicks}


def test_the_class_is_a_same_level_zoom_out_right_after_a_crossing_into_it():
    cross = _click(66, 0.00, (2, 1))
    hit = _click(67, 0.03, (1, 1))
    later = _click(68, 0.06, (1, 1))  # its previous click crossed nothing
    clicks = [cross, hit, later]
    got = bc.class_clicks(clicks, _stats(clicks, {"prepare": 3.6, "join": 3.8}))
    assert [(c.index, p.index) for c, p in got] == [(67, 66)]


def test_the_class_needs_a_compose_a_zoom_out_and_the_crossing_window():
    def classify(hit, bracket=None):
        clicks = [_click(66, 0.0, (2, 1)), hit]
        return bc.class_clicks(clicks, _stats(clicks, bracket or {"join": 1.0}))

    assert classify(_click(67, 0.03, (1, 1)))
    assert not classify(_click(67, 0.03, (1, 1)), {"blit": 3.0})  # no prepare or join
    assert not classify(_click(67, 0.03, (1, 1), resid=1.2))  # a zoom-in
    assert not classify(_click(67, 0.03, (1, 1), resident=False))
    assert not classify(_click(67, 0.03, (1, 0)))  # itself a crossing
    assert not classify(_click(67, 0.0 + bc.CROSSING_WINDOW_S + 0.01, (1, 1)))
    assert not classify(_click(67, 0.03, (1, 1), accepted=False))


def test_a_refused_click_between_does_not_break_the_crossing_chain():
    clicks = [_click(66, 0.0, (2, 1)), _click(67, 0.01, (1, 1), accepted=False), _click(68, 0.03, (1, 1))]
    got = bc.class_clicks(clicks, _stats(clicks, {"prepare": 1.0}))
    assert [c.index for c, _p in got] == [68]


def test_a_composed_chunk_is_tagged_by_where_it_stood_at_click_time():
    snap = bc.Snapshot(0.0, view=(1, 10, 10, 14, 13), margin_mip=1, margin_queue={(9, 10)},
                       margin_inflight={(15, 10)}, load_mip=1, load_queue={(20, 20)},
                       reach_queue=[(1, (0, 0, 30, 30))], reach_range=None)
    assert bc.tag_chunk((1, 9, 10), snap) == "ring-queued"
    assert bc.tag_chunk((1, 15, 10), snap) == "ring-inflight"
    assert bc.tag_chunk((1, 20, 20), snap) == "load-queued"
    assert bc.tag_chunk((1, 15, 14), snap) == "ring-unqueued"  # the depth-1 ring's corner
    assert bc.tag_chunk((1, 16, 10), snap) == "reach-range"
    assert bc.tag_chunk((1, 31, 10), snap) == "other"
    assert bc.tag_chunk((2, 9, 10), snap) == "no-fire"  # a level with no fire yet
    snap.reach_queue = []
    snap.reach_range = (0, 0, 20, 20)
    assert bc.tag_chunk((1, 16, 10), snap) == "reach-range"
    snap.load_queue, snap.reach_running = {(16, 10)}, (1, (0, 0, 20, 20))
    assert bc.tag_chunk((1, 16, 10), snap) == "reach-running"
    snap.view = (2, 5, 5, 7, 7)
    assert bc.tag_chunk((1, 30, 30), snap) == "no-fire"


def test_the_report_prints_the_class_with_its_chunk_tags_and_queue_holders():
    cross, hit = _click(66, 0.0, (2, 1)), _click(67, 0.03, (1, 1))
    hit.t_entry, hit.t_exit = hit.t_click + 0.0127, hit.t_click + 0.0130
    stats = _stats([cross, hit], {"prepare": 3.6, "join": 3.8})
    trace = bc.CrossingTrace()
    trace.snapshots.append(bc.Snapshot(hit.t_entry - 0.03, view=(2, 0, 0, 2, 2)))  # #66's
    trace.snapshots.append(bc.Snapshot(hit.t_entry + 1e-4, view=(1, 0, 0, 4, 4), margin_mip=1, margin_queue={(5, 0)}))
    f = stats[id(hit)].first
    trace.paints.append(bc.Paint(f.start, f.end, keys=[(1, 5, 0), (1, 5, 1)], derive_ms=2.1, derive_tiles=812))
    trace.slices.append(bc.PackSlice(hit.t_click + 0.005, 5.4, 1024, "pack 0", live=True))
    tick = bz.Activity(hit.t_click, hit.t_click + 0.0069, "level-warm", "", {"pack 0": 5.4}, budget_ms=3.0)
    lines = bc.report(trace, [cross, hit], stats, [tick], 12.0)
    assert lines[1] == '  pack-slices [["pack 0",1024,5.4,1]]'
    row = json.loads(lines[2].removeprefix("  crossing-class "))
    assert row["index"] == 67 and row["crossing"] == "2->1"
    assert row["tags"]["ring-queued"] == 1 and row["tags"]["ring-unqueued"] == 1
    assert (row["derive_ms"], row["derive_tiles"]) == (2.1, 812)
    assert row["holders"][0]["key"] == "pack 0" and row["holders"][0]["budget"] == 3.0
    assert row["queue_slices"] == [["pack 0", 1024, 5.4]]
    assert (row["cand_ms"], row["cand_over_ms"], row["cand_calls"]) == (0.0, 0.0, 0)


def test_a_paint_books_candidate_calls_apart_and_marks_those_inside_derive_pack_over(monkeypatch):
    from descape import render_bbox, render_cache_leveled

    def fake_candidates(*_a):
        return "cands"

    def fake_over(_cache, *_a):
        render_bbox._rect_candidates()

    render_family.set_render_global(monkeypatch, "_rect_candidates", fake_candidates)
    monkeypatch.setattr(render_cache_leveled._LeveledChunkCache, "_derive_pack_over", fake_over)
    trace = bc.CrossingTrace()
    trace.install(lambda owner, name, wrapper: monkeypatch.setattr(owner, name, wrapper(getattr(owner, name))))
    render_bbox._rect_candidates()  # outside a paint: not booked
    trace._paint = bc.Paint(0.0)
    assert render_bbox._rect_candidates() == "cands"
    render_cache_leveled._LeveledChunkCache._derive_pack_over(None)
    p = trace._paint
    assert p.cand_calls == 2 and p.derive_tiles == 0
    assert 0 < p.cand_over_ms <= p.cand_ms == p.derive_ms


def test_a_snapshot_reads_the_level_warmers_queue_entries_whole():
    """LevelWarmer queue entries grew to (mip, job, notify, spent_ms, fresh) in TASK-031.108; the snapshot
    unpacked three and aborted every bench child that crossed a level."""
    from types import SimpleNamespace

    from descape import level_warm
    from descape.render_cache_common import LevelWarmJob

    def job(kind):
        return LevelWarmJob(gen=iter(()), install=lambda _payload: True, kind=kind)

    warmer = level_warm.LevelWarmer()
    warmer._queue = [(3, job("view"), True, 0.0, True), (3, job("walk"), True, 12.0, False)]
    trace = bc.CrossingTrace()
    trace.bind(SimpleNamespace(_level_warmer=warmer))
    assert trace.snapshot(1.0).level_queue == ["view 3", "walk 3"]
