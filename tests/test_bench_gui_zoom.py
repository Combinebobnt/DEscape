"""tools/bench_gui_zoom.py's bookkeeping: log-line parsing, the per-click
latency split, the G1-G3 gates and the signature routing, all Qt-free, plus
the canvas paint wrapper's per-paint reset. The log lines are real ones from
the first old-allies capture (TASK-031.26); the zoom pass itself needs a real
X server and runs only by hand."""

from __future__ import annotations

import sys

import pytest

from tools import bench_gui_zoom as bz

import conftest

# A tool's own test: full suite only (tests/TEST_STRATEGY.md, Admission).
pytestmark = pytest.mark.slow

# Stepped, sprites on, cold roll: two walk-dominant builds inside paints.
VIEW_COLD_ROLL = (
    "[06:10:58] perf view: repaint: 34 calls, 888ms total (max 413.5) [blit 140.7 x88; prepare 63.8 x36;"
    " join 22.7 x5; composite 11.8 x2; other 52.7], warm: 33 ticks, 93 chunks, 83ms total (max tick 8.8,"
    " max chunk 6.8), worker 83 chunks, 326ms total (max 7.6), level 23 ticks, max tick 13.2 [pack 0 13.2;"
    " other 0.0; gc 0.1; max step 2.2 (pack 0)], installs 2 (max 0.0), levels: 0 build 207.6ms [walk 184.3"
    " install 23.3] (repaint), 0 pack 5.4ms (repaint), 1 build 377.4ms [walk 351.8 install 25.6] (repaint),"
    " 1 pack 5.5ms (repaint), 0 install 0.0ms (level-warm), 1 install 0.0ms (level-warm), mip -2->-1 -1->0"
    " 0->1 1->0 0->-1 -1->-2, gc gen2 94.1ms, composite native, platform xcb"
)
# Stepped, sprites off, first visit: an assembly-only build inside the paint.
VIEW_SPRITES_OFF = (
    "[06:12:22] perf view: repaint: 1 calls, 118ms total (max 118.4) [prepare 73.4 x26; join 7.1 x3;"
    " blit 3.9 x4; composite 6.1 x1; other 2.8], warm: 6 ticks, 24 chunks, 22ms total (max tick 5.5,"
    " max chunk 2.1), worker 23 chunks, 46ms total (max 3.8), level 3 ticks, max tick 14.0 [pack -1 14.0;"
    " other 0.0; gc 0.0; max step 3.2 (pack -1)], installs 1 (max 0.0), levels: -1 build 20.4ms [walk 0.0"
    " install 20.4] (repaint), -1 pack 4.7ms (repaint), -1 install 0.0ms (level-warm), mip -2->-1,"
    " gc gen2 1.8ms, composite native, platform xcb"
)
VIEW_RESIDENT = (
    "[06:09:14] perf view: repaint: 1 calls, 23ms total (max 23.0) [prepare 6.8 x9; join 9.4 x2; blit 4.2 x6;"
    " other 2.5], warm: 6 ticks, 15 chunks, 15ms total (max tick 6.1, max chunk 5.5), worker 15 chunks,"
    " 65ms total (max 6.0), mip 0->1, composite native, platform xcb"
)
OP_ZOOM_ROLL = "[06:21:52] perf op zoom x41: 3ms total, 0.1ms mean (max 0.1) | untimed 0.1"
OP_ZOOM_ONE = "[00:37:48] perf op zoom: 0ms | untimed 0.1"  # GH #78 tester log 4
STALL = (
    "[06:10:55] perf stall 255ms (in level 0 build (repaint); covered 253 of 255: repaint 241,"
    " level 0 build (repaint) 186, level-warm tick 12)"
)


def test_timestamps_strip():
    assert bz.strip_ts(OP_ZOOM_ONE) == "perf op zoom: 0ms | untimed 0.1"
    assert bz.strip_ts("no stamp") == "no stamp"


def test_level_events_parse_with_split_and_where():
    events = bz.parse_levels(bz.strip_ts(VIEW_COLD_ROLL))
    assert [(e.mip, e.kind, e.ms, e.where) for e in events] == [
        (0, "build", 207.6, "repaint"), (0, "pack", 5.4, "repaint"), (1, "build", 377.4, "repaint"),
        (1, "pack", 5.5, "repaint"), (0, "install", 0.0, "level-warm"), (1, "install", 0.0, "level-warm"),
    ]
    assert events[2].split == {"walk": 351.8, "install": 25.6}
    assert events[1].split == {}


def test_the_levels_section_stops_before_the_mip_changes():
    """`mip -2->-1` and `gc gen2` follow the levels and must not read as entries."""
    events = bz.parse_levels(VIEW_SPRITES_OFF)
    assert [(e.mip, e.kind) for e in events] == [(-1, "build"), (-1, "pack"), (-1, "install")]
    assert bz.parse_levels(VIEW_RESIDENT) == []


def test_the_logged_counts_read_repaint_builds_and_stalls_but_not_the_load_line():
    load = "[06:10:48] perf load: repaint: 1 calls, 770ms total (max 770.4), levels: -2 build 519.7ms [walk 495.9 install 23.8] (repaint)"
    assert bz.logged_counts([VIEW_COLD_ROLL, STALL, load, OP_ZOOM_ROLL]) == (2, 1)
    assert bz.logged_counts([VIEW_SPRITES_OFF]) == (1, 0)
    assert bz.logged_counts([VIEW_RESIDENT]) == (0, 0)


def test_a_cross_check_flags_wrappers_and_log_disagreeing():
    assert bz.cross_check("notch #5", (1, 0), [VIEW_SPRITES_OFF]).endswith("stalls 0 seen, 0 logged")
    assert bz.cross_check("notch #5", (0, 0), [VIEW_SPRITES_OFF]).endswith("MISMATCH")
    assert bz.cross_check("notch #6", (0, 0), [VIEW_RESIDENT]) is None


def test_cross_checks_group_a_roll_and_count_disagreements():
    """A roll drains per burst, so its builds are compared over the whole pass."""
    a, b = _click("roll", 0.0, end=0.03, idx=1), _click("roll", 0.03, end=1.0, idx=2)
    b.lines = [VIEW_COLD_ROLL, STALL]
    builds = [_build(0.05, VIEW_COLD_ROLL, 0), _build(0.3, VIEW_COLD_ROLL, 2)]
    stall = bz.Activity(0.3, 0.55, "stall", "255ms")
    lines = bz.cross_checks([a, b], [], [*builds, stall])
    assert lines == [
        "  cross-check roll (2 clicks): builds in paint 2 seen, 2 logged; stalls 1 seen, 1 logged",
        "  cross-check: 0 disagreements",
    ]
    assert bz.cross_checks([a, b], [], builds)[-1] == "  cross-check: 1 disagreements"


def test_the_op_zoom_count_sums_merged_and_single_lines():
    lines = [bz.strip_ts(x) for x in (OP_ZOOM_ROLL, VIEW_RESIDENT, OP_ZOOM_ONE)]
    assert bz.op_zoom_count(lines) == 42


def test_a_stall_line_parses():
    ms, cause = bz.parse_stall(bz.strip_ts(STALL))
    assert ms == 255
    assert cause.startswith("in level 0 build (repaint); covered 253 of 255")
    assert bz.parse_stall(OP_ZOOM_ONE) is None


def test_stall_parser_keeps_thread_suffix_and_old_logs_stay_unclassified():
    raw = bz.strip_ts(STALL)[:-1] + "; thread fault: cpu 3.0ms runq 2.0ms maj 1 min 7 vcsw 1 ivcsw 2)"
    ms, cause = bz.parse_stall(raw)
    assert ms == 255 and cause.endswith("ivcsw 2")
    assert bz.parse_thread(cause) == {
        "kind": "fault", "text": "cpu 3.0ms runq 2.0ms maj 1 min 7 vcsw 1 ivcsw 2", "cpu_ms": 3.0,
        "runq_ms": 2.0, "maj": 1, "min": 7, "vcsw": 1, "ivcsw": 2,
    }
    assert bz.parse_thread(bz.parse_stall(bz.strip_ts(STALL))[1]) is None


def test_recorder_exports_each_slow_preframe_once_not_view_maxima_or_click_duplicates(monkeypatch):
    import gc
    import json

    from descape import debug_log, perf_trace
    from descape.thread_stats import Delta

    for name, value in perf_trace._fresh_state().items():
        monkeypatch.setattr(perf_trace, name, value)
    monkeypatch.setattr(perf_trace, "_enabled", True)
    monkeypatch.setattr(perf_trace, "_idle_scheduler", None)
    rec = bz._Recorder()
    rec.install()
    try:
        stats = Delta(50, 2, 40, 0, 4, 1, 2)
        fetch = {"render_ms": 47, "convert_ms": 2, "k": 1, "width": 32, "height": 64}
        perf_trace.preframe_tick(50, "fetch", stats, fetch)
        perf_trace.preframe_tick(49.999, "strip", stats)
        perf_trace.flush_idle()  # the max tick line must not become another raw event
        threshold = gc.get_threshold()
        gc.set_threshold(1)  # a collection inside stall() appends a gc Activity after it (TASK-641)
        try:
            perf_trace.stall(250, Delta(300, 3, 250, 0))
        finally:
            gc.set_threshold(*threshold)
        got = json.loads(json.dumps(rec.diagnostics()))
        assert len(got["slow_preframe_ticks"]) == 1 and len(got["stalls"]) == 1
        tick = got["slow_preframe_ticks"][0]
        assert tick["detail"] == "fetch" and tick["fetch"] == fetch and tick["thread"] == bz.thread_record(stats)
        assert tick["raw"].startswith("perf slow tick preframe fetch 50.0 ms: runq;")
        stall = got["stalls"][0]
        assert stall["thread"]["kind"] == "runq" and "; thread runq:" in stall["detail"]
        assert stall["raw"].startswith("perf stall 250ms (")
        stalled = [act for act in rec.activities if act.kind == "stall"][-1]
        click = _click(t=stalled.start, end=stalled.end + 1)
        row = bz.format_row(click, bz.click_stats(click, [], rec.activities))
        assert "thread runq: cpu 3.0ms runq 250.0ms maj 0" in row
        assert bz.gates([click], [], rec.activities)[1].met is False, "Step 1 must not exempt env stalls"
        assert sum("perf slow tick" in entry.text() for entry in debug_log.entries()) >= 1
    finally:
        rec.restore()


def test_runtime_metadata_reads_actual_loaded_versions_and_interpreter():
    import sys
    from pathlib import Path

    import numpy
    from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR, qVersion

    try:
        flag = Path("/proc/sys/kernel/sched_schedstats").read_text().strip()
    except OSError:
        flag = "unavailable"
    assert bz.runtime_metadata() == {"qt": qVersion(), "qt_compiled": QT_VERSION_STR, "pyqt": PYQT_VERSION_STR,
                                     "numpy": numpy.__version__, "interpreter": sys.executable, "python": sys.version,
                                     "sched_schedstats": flag}


@pytest.mark.parametrize("flag", ["0\n", "1\n", "malformed\n", FileNotFoundError(), PermissionError()])
def test_runtime_metadata_preserves_sysctl_context_without_disabling_sample(monkeypatch, flag):
    from pathlib import Path
    from types import SimpleNamespace

    from descape import thread_stats

    reads = []

    def read_text(path):
        reads.append(path)
        if path == thread_stats.SCHEDSTAT:
            return "1000000 0 1\n"
        assert path == Path("/proc/sys/kernel/sched_schedstats")
        if isinstance(flag, OSError):
            raise flag
        return flag

    usage = SimpleNamespace(ru_majflt=0, ru_minflt=0, ru_nvcsw=0, ru_nivcsw=0)
    monkeypatch.setattr(thread_stats.sys, "platform", "linux")
    monkeypatch.setattr(thread_stats, "resource", SimpleNamespace(RUSAGE_THREAD=99, getrusage=lambda scope: usage))
    monkeypatch.setattr(bz.Path, "read_text", read_text)
    expected = "unavailable" if isinstance(flag, OSError) else flag.strip()
    assert bz.runtime_metadata()["sched_schedstats"] == expected
    sampled = thread_stats.sample()
    assert sampled.runq_ns == 0 and sampled.maj == 0
    assert reads == [Path("/proc/sys/kernel/sched_schedstats"), thread_stats.SCHEDSTAT]


def test_recorder_accepts_baseline_stall_and_preframe_callback_signatures(monkeypatch):
    from descape import debug_log, perf_trace

    calls = []
    monkeypatch.setattr(perf_trace, "preframe_tick", lambda ms, kind: calls.append((ms, kind)))

    def stall(ms):
        calls.append((ms,))
        debug_log.log(f"perf stall {ms}ms (untimed, no op yet)")

    monkeypatch.setattr(perf_trace, "stall", stall)
    monkeypatch.delattr(perf_trace, "SLOW_TICK_MS")
    rec = bz._Recorder()
    rec.install()
    try:
        perf_trace.stall(250)
        perf_trace.preframe_tick(100, "fetch")
        assert calls == [(250,), (100, "fetch")]
        assert rec.diagnostics()["stalls"][0]["thread"] is None
        assert rec.diagnostics()["slow_preframe_ticks"][0]["raw"] == "", "baseline reused a stall as a slow tick"
    finally:
        rec.restore()


@pytest.fixture
def d1_delta():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Delta:
        """The e128d3d Delta shape and nominal classifier, with no confidence API."""

        wall_ms: float
        cpu_ms: float | None
        runq_ms: float | None = None
        maj: int | None = None
        min: int | None = None
        vcsw: int | None = None
        ivcsw: int | None = None

        def kind(self):
            if self.wall_ms <= 0 or self.cpu_ms is None:
                return "mixed"
            half = self.wall_ms * 0.5
            if self.cpu_ms >= half:
                return "cpu"
            if self.runq_ms is None:
                return "off-cpu"
            if self.runq_ms >= half:
                return "runq"
            if max(0.0, self.wall_ms - self.cpu_ms - self.runq_ms) >= half:
                if self.maj is None:
                    return "off-cpu"
                return "fault" if self.maj > 0 else "blocked"
            return "mixed"

        def text(self):
            parts = [f"{name} {value:.1f}ms" for name, value in (("cpu", self.cpu_ms), ("runq", self.runq_ms))
                     if value is not None]
            parts += [f"{name} {getattr(self, name)}" for name in ("maj", "min", "vcsw", "ivcsw")
                      if getattr(self, name) is not None]
            return " ".join(parts)

    return Delta


@pytest.mark.parametrize("callback", ["stall", "preframe"])
@pytest.mark.parametrize(("runq", "maj", "nominal"), [(250, 0, "runq"), (2, 1, "fault")])
def test_wrapped_callbacks_keep_d1_delta_unqualified(monkeypatch, d1_delta, callback, runq, maj, nominal):
    import json
    from dataclasses import asdict

    from descape import perf_trace

    for name, value in perf_trace._fresh_state().items():
        monkeypatch.setattr(perf_trace, name, value)
    monkeypatch.setattr(perf_trace, "_enabled", True)
    monkeypatch.setattr(perf_trace, "_idle_scheduler", None)
    stats = d1_delta(300, 3, runq, maj, 7, 1, 2)
    rec = bz._Recorder()
    rec.install()
    try:
        if callback == "stall":
            perf_trace.stall(250, stats)
            group = "stalls"
        else:
            perf_trace.preframe_tick(300, "fetch", stats)
            group = "slow_preframe_ticks"
        data = json.loads(json.dumps(rec.diagnostics()))
        assert data["counts"][group] == {"raw": 1, "eligible": 0}
        activity = data[group][0]
        assert activity["thread"] == {
            **asdict(stats), "kind": "unqualified", "nominal_kind": nominal,
            "qualified": False, "eligible": False, "text": stats.text(),
        }
        assert nominal in activity["raw"]
        assert all(name not in activity["thread"] for name in
                   ("sampling_ms", "maj_bounds", "possible_kinds", "wall_start", "wall_end"))
    finally:
        rec.restore()


def test_thread_record_keeps_extended_native_confidence_metadata():
    from dataclasses import asdict

    from descape.thread_stats import Delta

    stats = Delta(200, 190, 0, 0, sampling_ms=2, maj_bounds=(0, 0), wall_start=1, wall_end=1.2)
    assert bz.thread_record(stats) == {
        **asdict(stats), "kind": "cpu", "nominal_kind": "cpu", "possible_kinds": ["cpu"],
        "qualified": True, "eligible": True, "text": stats.text(),
    }


def _build(start: float, line: str, index: int) -> bz.Activity:
    """An Activity for the `index`th level entry of a real line, starting at `start` s."""
    e = bz.parse_levels(line)[index]
    return bz.Activity(start, start + e.ms / 1000, "level", f"{e.mip} {e.kind} ({e.where})", e.split, e.where)


def _click(sweep="notch", t=0.0, *, accepted=True, mip=(0, 0), resident=True, end=None, idx=1) -> bz.Click:
    c = bz.Click(sweep, idx, 1, accepted, 100.0, 125.0 if accepted else 100.0, mip[0], mip[1], resident, 0.7,
                 t, t + 0.001, t + 0.002)
    c.window_end = t + 0.5 if end is None else end
    return c


def test_a_click_queued_behind_a_long_paint_is_felt_until_its_own_frame_ends():
    """Roll #13-#19 shape: the handler ran 300 ms after the click, and its first
    frame starts after the next click's handler; latency still runs to its end."""
    first = bz.Click("roll", 1, 1, True, 100, 125, -1, 0, False, 0.6, 0.000, 0.001, 0.002)
    queued = bz.Click("roll", 2, 1, True, 125, 156, 0, 0, True, 0.7, 0.030, 0.400, 0.401)
    last = bz.Click("roll", 3, 1, True, 156, 195, 0, 0, True, 0.9, 0.060, 0.402, 0.403)
    first.window_end, queued.window_end, last.window_end = queued.t_entry, last.t_entry, 1.0
    frames = [bz.Frame(0.003, 0.390, {"levels": 300.0}, 0), bz.Frame(0.404, 0.420, {"blit": 10.0}, 0)]
    st = bz.click_stats(queued, frames, [])
    assert st.first is frames[1]
    assert st.queue_ms == pytest.approx(370.0)
    assert st.to_frame_ms == pytest.approx(390.0)
    assert bz.click_stats(first, frames, []).to_frame_ms == pytest.approx(390.0)


def test_g1_is_each_resident_revisit_notch_s_worst_canvas_repaint_not_its_slowest_frame():
    """The plan's G1 is the canvas repaint; a frame's flush and other items are context only,
    and the worst canvas can sit in a frame other than the slowest one."""
    clicks = [_click("revisit", 0.0, idx=1), _click("revisit", 1.0, idx=2), _click("revisit", 2.0, resident=False, idx=3)]
    frames = [
        bz.Frame(0.003, 0.0102, {"blit": 3.0, "other": 1.0}, 1, 4.1),  # 7.2 ms frame, 4.0 canvas
        bz.Frame(1.003, 1.0110, {"blit": 1.0}, 1, 1.2),  # notch 2's slowest frame, mostly flush
        bz.Frame(1.020, 1.0244, {"blit": 3.2, "other": 1.0}, 1, 4.3),  # notch 2's worst canvas, 4.2
        bz.Frame(2.003, 2.050, {"blit": 40.0}, 0, 40.0),  # not built and warm: not G1's
    ]
    g1 = bz.gates(clicks, frames, [])[0]
    assert g1.met is True
    assert g1.dev_ms == pytest.approx(4.2)
    assert "whole frame max 8.0" in g1.line
    frames[2] = bz.Frame(1.020, 1.0244, {"blit": 3.3, "other": 1.0}, 1, 4.4)
    g1 = bz.gates(clicks, frames, [])[0]
    assert g1.met is False
    assert g1.signatures[0].startswith("revisit #2 mip 0->0 resid 0.700: blit at mip 1 (no task) [blit 3.3")


def test_g2_counts_one_build_once_however_many_windows_overlap_it():
    a, b = _click("notch", 0.0, end=0.3), _click("notch", 0.3, end=1.0, idx=2)
    build = _build(0.1, VIEW_SPRITES_OFF, 0)  # 20.4 ms, ends inside a's window
    spanning = bz.Activity(0.25, 0.45, "level", "0 build (repaint)", {"walk": 150.0}, "repaint")
    g2 = bz.gates([a, b], [], [build, spanning])[1]
    assert g2.met is False
    assert g2.line.startswith("gate G2: 2 builds in paint, 0 stalls over 2 notches, worst 200 ms")
    assert "(no task)" in g2.signatures[1] and "TASK-031.24" in g2.signatures[0]


def test_top_down_flat_s_lazy_layers_count_as_builds_in_paint():
    """Top-down Flat builds a level as `flat-draws`/`flat-icons`, never `build`."""
    draws = bz.Activity(0.1, 0.1396, "level", "-1 flat-draws (repaint)", {}, "repaint")
    g2 = bz.gates([_click("notch")], [], [draws])[1]
    assert g2.met is False
    assert "level build in paint, flat-draws dominant (no task)" in g2.signatures[0]
    warm = bz.Activity(0.1, 0.12, "level", "-1 flat-icons (level-warm)", {}, "level-warm")
    assert bz.gates([_click("notch")], [], [warm])[1].met is True


def test_g2_is_met_with_only_level_warm_installs():
    install = _build(0.1, VIEW_SPRITES_OFF, 2)
    assert bz.gates([_click("notch")], [], [install])[1].met is True


def test_g3_skips_refused_clicks_and_reads_the_accepted_worst():
    clicks = [_click("roll", 0.0, end=0.03, idx=1), _click("roll", 0.03, accepted=False, end=0.06, idx=2)]
    frames = [bz.Frame(0.003, 0.020, {"blit": 10.0}, -2, 12.0)]
    g3 = bz.gates(clicks, frames, [])[2]
    assert g3.met is True
    assert "(1 refused," in g3.line
    assert g3.dev_ms == pytest.approx(20.0)


@pytest.mark.parametrize(
    ("sweep", "index", "want"),
    [("roll", 2, "TASK-031.25"), ("notch", 2, "TASK-031.24"), ("roll", 0, "TASK-031.25")],
)
def test_walk_dominant_builds_route_to_the_two_candidate_tasks(sweep, index, want):
    assert bz.build_signature(_build(0.0, VIEW_COLD_ROLL, index), sweep)[0].startswith(want)


def test_an_assembly_only_build_has_no_task():
    cand, phase, ms = bz.build_signature(_build(0.0, VIEW_SPRITES_OFF, 0), "notch")
    assert (cand, phase, ms) == ("level build in paint, install dominant (no task)", "build install", 20.4)


@pytest.mark.parametrize(
    ("bracket", "mip", "view_ms", "frame_ms", "want"),
    [
        ({"blit": 10.8, "other": 1.7}, 0, 12.6, 15.1, "blit at mip 0 (no task)"),
        ({"blit": 15.6, "other": 2.7}, -2, 18.5, 22.2, "blit at mip -2 (no task)"),
        ({"blit": 1.2, "other": 0.2}, 1, 1.5, 3.5, "Qt backing-store flush"),
        ({"prepare": 4.9, "join": 7.0, "blit": 3.9, "other": 2.7}, 1, 18.6, 20.9, "TASK-031.10/031.11"),
        ({"blit": 1.0, "other": 6.0}, 1, 7.2, 8.0, "untraced code in the canvas paint"),
        ({"blit": 1.0, "other": 0.5}, 1, 6.0, 7.0, "untraced: other scene items"),
        ({"blit": 1.9, "other": 2.8, "reduce": 9.0}, -2, 14.0, 16.0, "the coarsest level's box reduce"),
    ],
    ids=["level0-blit", "coarse-blit", "flush", "chunk", "canvas-other", "other-items", "reduce"],
)
def test_a_slow_frame_routes_by_its_bracket(bracket, mip, view_ms, frame_ms, want):
    frame = bz.Frame(0.0, frame_ms / 1000, bracket, mip, view_ms)
    assert bz.bracket_signature(frame, mip)[0].startswith(want)


def test_a_frame_with_a_build_inside_routes_by_the_build():
    frame = bz.Frame(0.0, 0.5, {"levels": 377.4, "blit": 5.0}, 1, 400.0)
    build = _build(0.01, VIEW_COLD_ROLL, 2)
    assert bz.frame_signature(frame, [build], "roll")[0].startswith("TASK-031.25")


def test_a_queue_held_by_a_level_warm_walk_step_over_budget_is_the_031_80_step_tail():
    """The felt sub-150 ms pause: a click waits on one long level-warm tick."""
    click = _click("roll", 0.0, end=1.0)
    click.t_entry, click.t_exit = 0.060, 0.061
    frames = [bz.Frame(0.0625, 0.0665, {"blit": 2.0}, 1, 2.5)]
    tick = bz.Activity(0.002, 0.060, "level-warm", "", {"walk 1": 57.8, "other": 0.2})
    st = bz.click_stats(click, frames, [tick])
    cand, phase, ms = bz.latency_signature(click, st, frames, [tick])
    assert cand == bz.LEVEL_WARM_STEP_TAIL
    assert phase == "queue: level-warm walk"
    assert ms == pytest.approx(58.0)
    tick.max_step = "walk 3 p0 #886 const 2423"
    assert bz.latency_signature(click, st, frames, [tick]) == (
        cand, "queue: level-warm walk, step walk 3 p0 #886 const 2423", ms,
    )


def _walk_tick(ms: float, budget_ms: float | None) -> bz.Activity:
    return bz.Activity(0.0, ms / 1000, "level-warm", "", {"walk 1": ms - 0.1}, budget_ms=budget_ms)


@pytest.mark.parametrize(
    ("ms", "budget", "sweep", "want"),
    [
        (4.5, 3.0, "roll", bz.LEVEL_WARM_STEP_TAIL),  # over its own 3 ms budget + 1
        (13.5, 12.0, "roll", bz.LEVEL_WARM_STEP_TAIL),
        (13.5, None, "roll", bz.LEVEL_WARM_STEP_TAIL),  # no budget recorded: the idle one
        (12.4, 12.0, "roll", bz.LEVEL_WARM_FIRST_NOTCH),
        (12.4, None, "roll", bz.LEVEL_WARM_FIRST_NOTCH),
        (3.6, 3.0, "roll", bz.LEVEL_WARM_TICK),
        (12.4, 12.0, "notch", bz.LEVEL_WARM_TICK),  # outside a roll the idle budget is expected
    ],
    ids=["step-tail-input", "step-tail-idle", "step-tail-unrecorded", "first-notch", "first-notch-unrecorded",
         "input-tick", "notch-idle-tick"],
)
def test_a_walk_tick_is_judged_against_its_own_budget(ms, budget, sweep, want):
    assert bz.activity_signature(_walk_tick(ms, budget), sweep)[0] == want


def test_level_warm_totals_count_a_pass_by_budget():
    acts = [
        bz.Activity(0.1, 0.112, "level-warm", budget_ms=12.0),
        bz.Activity(0.2, 0.203, "level-warm", budget_ms=3.0),
        bz.Activity(0.3, 0.312, "level-warm"),  # unrecorded: the idle budget
        bz.Activity(0.4, 0.45, "gc", "gen2"),
        bz.Activity(1.5, 1.512, "level-warm", budget_ms=12.0),  # outside the pass
    ]
    got = bz.level_warm_totals(acts, 0.0, 1.0)
    assert got == {"ticks": 3, "ms": 27.0, "by_budget": {"12": 2, "3": 1}}


def test_a_level_warm_tick_that_is_not_walk_dominant_stays_a_plain_tick():
    tick = bz.Activity(0.0, 0.0035, "level-warm", "", {"pack 1": 3.4}, budget_ms=3.0)
    assert bz.activity_signature(tick, "roll")[0] == bz.LEVEL_WARM_TICK


def test_an_over_budget_tick_names_its_dominant_key_and_a_pack_one_its_own_class():
    """TASK-031.98: a pack slice can't be cut by the tick budget, so it gets its own signature."""
    pack = bz.Activity(0.0, 0.0069, "level-warm", "", {"pack 0": 5.4, "install": 1.0}, budget_ms=3.0, max_step="pack 0")
    cand, phase, _ms = bz.activity_signature(pack, "roll")
    assert cand == bz.LEVEL_WARM_PACK_TAIL
    assert phase == "level-warm 6.9 (pack 0 5.4, step pack 0)"
    native = bz.Activity(0.0, 0.0069, "level-warm", "", {"native 0": 5.4}, budget_ms=3.0)
    cand, phase, _ms = bz.activity_signature(native, "roll")
    assert cand == bz.LEVEL_WARM_TICK
    assert "native 0 5.4" in phase
    setup = bz.Activity(0.0, 0.0069, "level-warm", "", {"pack 0 setup": 5.4}, budget_ms=3.0)
    assert bz.activity_signature(setup, "roll")[0] == bz.LEVEL_WARM_TICK


def test_an_over_gate_clicks_queue_names_every_holder():
    """A 12 ms tick plus a 5 ms frame in a 23 ms queue: both named, and the 6 ms
    neither covers is untraced; a gc nested in the tick is not counted twice."""
    click = _click("roll", 0.0, end=1.0)
    click.t_entry, click.t_exit = 0.023, 0.024
    frames = [bz.Frame(0.001, 0.006, {"blit": 4.0}, 1, 4.5), bz.Frame(0.025, 0.040, {"blit": 14.0}, 1, 14.5)]
    tick = _walk_tick(12.0, 12.0)
    tick.start, tick.end = 0.010, 0.022
    gc2 = bz.Activity(0.012, 0.014, "gc", "gen1")
    acts = [tick, gc2]
    st = bz.click_stats(click, frames, acts)
    text = bz.queue_holders_text(click, st, frames, acts)
    assert text.startswith("roll #1 queue 23.0 ms: ")
    assert f"{bz.LEVEL_WARM_FIRST_NOTCH} [level-warm walk 12.0]" in text
    assert "blit at mip 1 (no task) [blit 5.0]" in text
    assert "gc gen1 [gc 2.0]" in text
    assert text.endswith("; untraced 6.0")
    g3 = bz.gates([click], frames, acts)[2]
    assert g3.met is False and g3.holders == [text]


def test_no_input_pack_slice_parses_and_reaches_the_child():
    args = bz.build_parser().parse_args(["--no-input-pack-slice"])
    assert args.no_input_pack_slice and not args.no_input_budget
    assert "--no-input-pack-slice" in bz.child_command(args, "Sloped", "on", ["roll"])
    assert "--no-input-pack-slice" not in bz.child_command(bz.build_parser().parse_args([]), "Flat", "off", ["notch"])


def test_no_input_budget_parses_and_reaches_the_child():
    args = bz.build_parser().parse_args(["--no-input-budget"])
    assert args.no_input_budget and not args.no_reach
    assert "--no-input-budget" in bz.child_command(args, "Stepped", "on", ["roll"])
    assert "--no-input-budget" not in bz.child_command(bz.build_parser().parse_args([]), "Flat", "off", ["notch"])


def test_stall_dump_names_a_file_per_child_over_an_inherited_one(monkeypatch, tmp_path):
    monkeypatch.setenv("DESCAPE_STALL_DUMP", "/elsewhere/stacks.txt")
    env = bz.child_env(bz.build_parser().parse_args(["--stall-dump", str(tmp_path)]), "Flat", "off", ["roll"])
    assert env["DESCAPE_STALL_DUMP"] == str(tmp_path / "Flat_off_roll.stacks.txt")
    assert env["DESCAPE_REQUIRE_NATIVE"] == "1"
    plain = bz.child_env(bz.build_parser().parse_args([]), "Flat", "off", ["roll"])
    assert plain["DESCAPE_STALL_DUMP"] == "/elsewhere/stacks.txt"


def test_no_margin_fix_parses_and_reaches_the_child():
    """TASK-031.85's A arm (render_cache_leveled.WARM_NATIVE_INPUTS off) is forwarded like the other A arms."""
    args = bz.build_parser().parse_args(["--no-margin-fix"])
    assert args.no_margin_fix and not args.no_input_budget
    assert "--no-margin-fix" in bz.child_command(args, "Sloped", "off", ["notch"])
    assert "--no-margin-fix" not in bz.child_command(bz.build_parser().parse_args([]), "Stepped", "on", ["notch"])
    args = bz.build_parser().parse_args(["--no-marker-prime"])
    assert "--no-marker-prime" in bz.child_command(args, "Stepped", "on", ["roll"])


def test_marker_prime_is_optional_for_older_roots():
    assert bz._enable_marker_prime(object()) is False

    class Window:
        enabled = False

        def enable_marker_prime(self):
            self.enabled = True

    window = Window()
    assert bz._enable_marker_prime(window) is True
    assert window.enabled


def test_no_pending_cap_parses_and_reaches_the_child():
    args = bz.build_parser().parse_args(["--no-pending-cap"])
    assert args.no_pending_cap and not args.no_margin_fix
    assert "--no-pending-cap" in bz.child_command(args, "Flat", "off", ["roll"])
    assert "--no-pending-cap" not in bz.child_command(bz.build_parser().parse_args([]), "Flat", "off", ["roll"])


def test_pending_pack_reaches_the_child_and_tagged_installs_parse():
    """TASK-031.91: the A arm is forwarded, and level-warm installs carry their job kind in the log."""
    assert "--pending-pack" in bz.child_command(bz.build_parser().parse_args(["--pending-pack"]), "Flat", "on", ["roll"])
    assert "--pending-pack" not in bz.child_command(bz.build_parser().parse_args([]), "Flat", "on", ["roll"])
    line = "perf view: levels: 3 install-walk 0.1ms (level-warm), 3 install-native 0.0ms x2 (level-warm), mip 2->3"
    assert [(e.mip, e.kind, e.count) for e in bz.parse_levels(line)] == [(3, "install-walk", 1), (3, "install-native", 2)]


def test_no_provisional_reaches_the_child_and_view_installs_parse():
    """TASK-031.108: the A arm is forwarded, and the view job's install parses as a level kind."""
    assert "--no-provisional" in bz.child_command(bz.build_parser().parse_args(["--no-provisional"]), "Flat", "on", ["roll"])
    assert "--no-provisional" not in bz.child_command(bz.build_parser().parse_args([]), "Flat", "on", ["roll"])
    line = "perf view: levels: 3 install-view 0.1ms (level-warm), 3 install-walk 0.2ms (level-warm), mip 2->3"
    assert [(e.mip, e.kind) for e in bz.parse_levels(line)] == [(3, "install-view"), (3, "install-walk")]


@pytest.mark.parametrize(
    "flag", [None, "--no-margin-fix", "--no-input-budget", "--no-pending-cap", "--pending-pack", "--no-input-pack-slice",
             "--no-lapsed-cap", "--hold-lapse-while-pending", "--no-return-warm", "--no-return-landing", "--no-provisional"],
)
def test_module_arms_set_each_switch_only_for_its_flag(monkeypatch, flag):
    """--no-margin-fix clears the native prime and its re-queue (WARM_NATIVE_INPUTS), the
    cold-first defer (DEFER_COLD_FIRST, TASK-031.82 D3) and so its cap; --no-pending-cap clears
    only the cap (D7); --no-input-budget pins the budget; --pending-pack keeps the pending chain's pack (TASK-031.91);
    --no-input-pack-slice pins the input pack slice to the idle one (TASK-031.98)."""
    from descape import level_warm, margin_warm
    from testkit.render_family import render_cache_global
    from testkit.viewer_family import viewer_global

    cap = margin_warm.PENDING_DEFER_MAX_MS
    assert cap is not None, "vacuous: the cap is already off"
    bz.apply_module_arms(bz.build_parser().parse_args([flag] if flag else []), monkeypatch)
    fix_on = flag != "--no-margin-fix"
    assert render_cache_global("WARM_NATIVE_INPUTS") is fix_on and margin_warm.DEFER_COLD_FIRST is fix_on
    assert (None if flag in ("--no-margin-fix", "--no-pending-cap") else cap) == margin_warm.PENDING_DEFER_MAX_MS
    assert (level_warm.INPUT_BUDGET_MS == level_warm.BUDGET_MS) is (flag == "--no-input-budget")
    assert viewer_global("PENDING_CHAIN_PACK") is (flag == "--pending-pack")
    assert viewer_global("LAPSED_PENDING_CAP") is (flag != "--no-lapsed-cap")
    assert viewer_global("LAPSED_CAP_WHILE_PENDING") is (flag != "--hold-lapse-while-pending")
    assert (bz._lapsed_gate("LAPSED_PENDING_CAP"), bz._lapsed_gate("LAPSED_CAP_WHILE_PENDING")) == (
        flag != "--no-lapsed-cap", flag != "--hold-lapse-while-pending")
    assert viewer_global("RETURN_WARM") is bz._lapsed_gate("RETURN_WARM") is (flag != "--no-return-warm")
    assert viewer_global("RETURN_LANDING") is bz._lapsed_gate("RETURN_LANDING") is (flag != "--no-return-landing")
    assert render_cache_global("PROVISIONAL_VIEW_LAYER") is (flag != "--no-provisional") is bz._provisional_view()
    pinned = render_cache_global("PACK_WARM_TILES") == level_warm.INPUT_PACK_TILES
    assert pinned is (flag == "--no-input-pack-slice")
    idle = render_cache_global("PACK_WARM_TILES")
    assert (bz._input_pack_slice() == idle) is (flag == "--no-input-pack-slice")
    assert bz._input_pack_slice() <= idle


def test_an_older_root_without_input_pack_slices_reports_none(monkeypatch):
    from descape import level_warm

    monkeypatch.delattr(level_warm, "INPUT_PACK_TILES")
    bz.apply_module_arms(bz.build_parser().parse_args(["--no-input-pack-slice"]), monkeypatch)
    assert bz._input_pack_slice() is None


@pytest.mark.gui
def test_no_pending_cap_reaches_the_viewers_pending_entry(monkeypatch):
    """The flag's module switch is what the viewer reads: no deadline for the pending level."""
    from descape import margin_warm, viewer

    bz.apply_module_arms(bz.build_parser().parse_args(["--no-pending-cap"]), monkeypatch)
    conftest.ensure_qapp()
    window = viewer.ViewerWindow()
    try:
        monkeypatch.setattr(window, "_pending_level", lambda: 2)
        assert window._pending_defer_until(2) is None
        monkeypatch.setattr(margin_warm, "PENDING_DEFER_MAX_MS", 350)
        assert window._pending_defer_until(2) is not None, "vacuous: the viewer never caps"
    finally:
        conftest.close_window(window)


class _NoPrimeCache:
    def has_native_prime(self) -> bool:
        return False

    def drop_provisional(self, mip: int | None = None) -> None:
        pass  # closeEvent's _cancel_warms() calls it while this fake is still installed


@pytest.mark.gui
@pytest.mark.parametrize("flag", [None, "--no-lapsed-cap", "--hold-lapse-while-pending"])
def test_lapsed_cap_flags_reach_the_viewers_lapsed_entry(monkeypatch, flag):
    """TASK-031.105: B0's and B's switches are what _pending_defer_until() reads for a lapsed
    level on a cache with no native prime, with no level pending and with another one pending."""
    from descape import viewer

    bz.apply_module_arms(bz.build_parser().parse_args([flag] if flag else []), monkeypatch)
    conftest.ensure_qapp()
    window = viewer.ViewerWindow()
    try:
        monkeypatch.setattr(window, "_cache", _NoPrimeCache())
        window._pending_stamps[0] = 100.0
        pending = [None]
        monkeypatch.setattr(window, "_pending_level", lambda: pending[0])
        assert (window._pending_defer_until(0) is not None) is (flag != "--no-lapsed-cap")
        pending[0] = 2
        assert (window._pending_defer_until(0) is not None) is (flag not in ("--no-lapsed-cap", "--hold-lapse-while-pending"))
    finally:
        conftest.close_window(window)


def test_lapsed_cap_flags_reach_the_child():
    for flag in ("--no-lapsed-cap", "--hold-lapse-while-pending", "--no-return-warm", "--no-return-landing"):
        assert flag in bz.child_command(bz.build_parser().parse_args([flag]), "Flat", "on", ["roll"])
        assert flag not in bz.child_command(bz.build_parser().parse_args([]), "Flat", "on", ["roll"])


def test_freeze_pending_deadline_parses_and_reaches_the_child():
    args = bz.build_parser().parse_args(["--freeze-pending-deadline"])
    assert args.freeze_pending_deadline and not args.no_pending_cap
    assert "--freeze-pending-deadline" in bz.child_command(args, "Stepped", "off", ["roll"])
    assert "--freeze-pending-deadline" not in bz.child_command(bz.build_parser().parse_args([]), "Stepped", "off", ["roll"])


class _ResidentCache:
    def is_level_resident(self, mip: int) -> bool:
        return True

    def chunks_ready(self, mip: int, chunks) -> bool:
        return True

    def pack_cold(self, mip: int) -> bool:
        return False


@pytest.fixture
def start_window(monkeypatch):
    """A real ViewerWindow with level 2 pending, whose _load_warmer.start() a recorder watches."""
    from descape import viewer

    conftest.ensure_qapp()
    window = viewer.ViewerWindow()
    monkeypatch.setattr(window, "_pending_level", lambda: 2)
    recorders = []

    def watch(**kwargs):
        rec = bz._Recorder()
        rec.watch_margin_warmers(window, **kwargs)
        recorders.append(rec)
        return rec

    try:
        yield window, watch
    finally:
        window._load_warmer.cancel()
        for rec in recorders:
            rec.restore()
        conftest.close_window(window)


@pytest.mark.gui
def test_a_load_entry_start_records_its_mip_chunks_pending_and_deadline(start_window):
    import functools

    from descape import margin_warm

    window, watch = start_window
    rec = watch()
    warmer = window._load_warmer
    cache = _ResidentCache()
    warmer.start(cache, 2, [(0, 0), (1, 0), (2, 0)], defer_deadline=functools.partial(window._pending_defer_until, 2))
    warmer.start(cache, 1, [(0, 0)])
    warmer.start(cache, 2, [], defer_deadline=functools.partial(window._pending_defer_until, 2))
    starts = rec.margin_data([], {})["starts"]
    assert [{k: s[k] for k in ("mip", "chunks", "pending", "refused")} for s in starts] == [
        {"mip": 2, "chunks": 3, "pending": True, "refused": False},
        {"mip": 1, "chunks": 1, "pending": False, "refused": False},
        {"mip": 2, "chunks": 0, "pending": True, "refused": True},
    ]
    cap_s = margin_warm.PENDING_DEFER_MAX_MS / 1000.0
    assert starts[0]["deadline"] == pytest.approx(window._pending_since[1] + cap_s) and starts[1]["deadline"] is None
    assert starts[0]["t"] <= starts[1]["t"] <= starts[2]["t"]


@pytest.mark.gui
def test_a_start_records_its_kind_and_return_markers_are_listed(start_window):
    """TASK-031.104: a summarizer tells load, reach and return starts apart, and reads the return markers."""
    from descape import perf_trace

    window, watch = start_window
    rec = watch()
    rec.install()
    warmer = window._load_warmer
    cache = _ResidentCache()
    warmer.start(cache, 1, [(0, 0)])
    window._reach_running = (1, (0, 0, 1, 1))
    warmer.start(cache, 1, [(0, 0)])
    window._reach_running, window._return_running = None, 0
    warmer.start(cache, 0, [(0, 0)])
    window._return_running = None
    perf_trace.level_event("return-start", 0, 0.0, tiles=4)
    data = rec.margin_data([], {})
    assert [s["kind"] for s in data["starts"]] == ["load", "reach", "return"]
    assert [(e["mip"], e["kind"], e["chunks"]) for e in data["return_events"]] == [(0, "return-start", 4)]
    assert isinstance(data["return_stashes"], int) and isinstance(data["return_starts"], int)
    assert isinstance(data["return_landing_chunks"], int)


@pytest.mark.gui
def test_a_start_under_no_pending_cap_is_still_marked_pending_with_no_deadline(start_window, monkeypatch):
    import functools

    window, watch = start_window
    bz.apply_module_arms(bz.build_parser().parse_args(["--no-pending-cap"]), monkeypatch)
    rec = watch()
    window._load_warmer.start(_ResidentCache(), 2, [(0, 0)], defer_deadline=functools.partial(window._pending_defer_until, 2))
    (start,) = rec.margin_starts
    assert (start["pending"], start["deadline"], start["refused"]) == (True, None, False)


@pytest.mark.gui
@pytest.mark.parametrize("freeze", [False, True])
def test_freeze_pending_deadline_hands_the_warmer_a_constant(start_window, freeze):
    window, watch = start_window
    rec = watch(freeze_deadline=freeze)
    values = iter([5.0, 7.0, 9.0])
    window._load_warmer.start(_ResidentCache(), 2, [(0, 0)], defer_deadline=lambda: next(values))
    provider = window._load_warmer._defer_deadline
    assert rec.margin_starts[0]["deadline"] == 5.0
    assert [provider(), provider()] == ([5.0, 5.0] if freeze else [7.0, 9.0])


def test_a_frame_dominated_by_gc_gen2_is_031_81():
    click = _click("roll", 0.0, end=1.0)
    frames = [bz.Frame(0.003, 0.103, {"other": 95.0}, 0, 97.0)]
    gc2 = bz.Activity(0.010, 0.090, "gc", "gen2")
    st = bz.click_stats(click, frames, [gc2])
    assert bz.latency_signature(click, st, frames, [gc2])[0] == "gc gen2 (TASK-031.81)"


def test_a_queue_held_by_gc_gen2_is_031_81():
    assert bz.activity_signature(bz.Activity(0.0, 0.1, "gc", "gen2"))[0] == "gc gen2 (TASK-031.81)"


def test_a_row_prints_the_worst_canvas_paint_s_reductions_beside_the_real_level_residual():
    click = _click("revisit", mip=(-2, -2))
    frames = [bz.Frame(0.003, 0.010, {"blit": 1.0}, -2, 1.2, 0), bz.Frame(0.020, 0.040, {"blit": 2.0, "reduce": 9.0}, -2, 11.5, 1)]
    frames[1].fmt, frames[1].preframe = "RGB888", "miss key"
    row = bz.format_row(click, bz.click_stats(click, frames, []))
    assert " resid 0.700 k 1 fmt RGB888 pf miss-key pct " in row
    assert "| canvas 11.0 mip -2 [blit 2.0 reduce 9.0]" in row
    bare = _click("revisit")
    assert " k - fmt - pf - pct " in bz.format_row(bare, bz.click_stats(bare, [], []))


def test_the_preframe_summary_counts_first_frame_hits_and_names_over_gate_misses():
    """TASK-031.71's M check: a notch hits when its FIRST frame did; an over-G1 notch is named with
    its worst canvas paint's outcome, and a notch outside G1's population is not counted."""
    clicks = [_click("revisit", float(i), idx=i + 1) for i in range(3)] + [_click("revisit", 3.0, resident=False, idx=4)]
    frames = [
        bz.Frame(0.003, 0.004, {"blit": 0.2}, 1, preframe="hit", fmt="RGB32"),
        bz.Frame(1.003, 1.010, {"blit": 6.0}, 1, preframe="miss stale", fmt="RGB32"),
        bz.Frame(2.003, 2.004, {"blit": 0.3}, 1, preframe="hit", fmt="RGB32"),
        bz.Frame(3.003, 3.010, {"blit": 9.0}, 1, preframe="miss none", fmt="RGB32"),
    ]
    lines, data = bz.preframe_summary(clicks, frames, [])
    assert data == {"hits": 2, "notches": 3, "worst_hit_ms": pytest.approx(0.3), "misses": {"miss stale": 1},
                    "over": 1, "over_hits": 0}
    assert lines[0].startswith("preframes revisit: 2/3 built-and-warm notches' first frame hit (67%)")
    assert lines[1] == "  over G1: #2 mip 0->0 resid 0.700 canvas 6.0 fmt RGB32 pf miss stale"


def test_a_settle_release_counts_only_when_it_overlaps_a_click_to_first_frame_span(monkeypatch):
    """TASK-031.76: the recorder keeps `release` ticks out of activities, and the summary's K
    counts releases inside t_click..first frame end, not the click's whole window."""
    from descape import perf_trace

    calls = []
    monkeypatch.setattr(perf_trace, "preframe_tick", lambda ms, kind, stats=None, fetch=None: calls.append(kind))
    rec = bz._Recorder()
    rec.install()
    try:
        perf_trace.preframe_tick(1.5, "release")
        perf_trace.preframe_tick(2.0, "finish")
    finally:
        rec.restore()
    assert calls == ["release", "finish"]
    assert [a.detail for a in rec.activities if a.kind == "preframe"] == ["finish"]
    assert [ms for _t, ms in rec.preframe_releases] == [1.5]

    clicks = [_click("notch", 0.0, idx=1), _click("notch", 1.0, idx=2)]  # windows run to t + 0.5
    frames = [bz.Frame(0.003, 0.010, {"blit": 0.2}, 0), bz.Frame(1.003, 1.010, {"blit": 0.2}, 0)]
    releases = [(0.009, 2.0), (0.300, 1.2)]  # the first overlaps #1's first frame; the second is in its window only
    line, data = bz.release_summary(clicks, frames, releases)
    assert data == {"count": 2, "max_ms": 2.0, "inside_click": 1}
    assert line == "preframe releases: 2 at settle, max 2.00 ms dev, 1 inside a click-to-frame span"
    assert bz.release_summary(clicks, frames, [])[1] == {"count": 0, "max_ms": None, "inside_click": 0}


def test_a_gate_line_reads_dev_and_x4():
    assert bz.gate_line(3, "worst 21.7 ms", 21.7, True) == "gate G3: worst 21.7 ms dev (x4 86.8 ms) met"
    assert bz.gate_line(1, "no revisit pass", None, None) == "gate G1: no revisit pass dev (x4 -) n/a"


# --- placeholder paints (TASK-031.25) ---------------------------------------

# Stepped, sprites on, cold roll, placeholders on (the lane's smoke run, 2026-10-24).
VIEW_PLACEHOLDER = (
    "[22:49:56] perf view: repaint: 43 calls, 206ms total (max 24.2) [blit 124.5 x106; prepare 6.4 x7; join 9.2 x2;"
    " composite 5.1 x1; reduce 4.0 x2; other 57.0], warm: 75 ticks, 169 chunks, 184ms total (max tick 21.0, max chunk"
    " 21.0), worker 133 chunks, 646ms total (max 14.6), level 102 ticks, max tick 26.0 [walk 1 25.9; other 0.1; gc 0.1;"
    " max step 18.2 (walk 1 p0 #886 const 2423)], installs 4 (max 0.0), levels: 0 placeholder<-1 0.0ms x6 (repaint),"
    " 1 placeholder<-1 0.0ms x9 (repaint), 1 install 0.0ms x2 (level-warm), 1 pack 9.0ms (level-warm), 1 refine 0.0ms"
    " (other), 0 install 0.0ms x2 (level-warm), 0 pack 11.4ms (level-warm), 0 refine 0.0ms (other), mip -2->-1 -1->0"
    " 0->1 1->0 0->-1 -1->-2, gc gen2 176.2ms, composite native, platform xcb"
)
# The same line's shape at a negative level from a negative one (the old kind pattern dropped both).
VIEW_PLACEHOLDER_NEGATIVE = VIEW_PLACEHOLDER.replace("0 placeholder<-1 0.0ms x6", "-1 placeholder<-2 0.0ms x6")
FORCE_SETTLED = "[22:51:02] placeholder: force-settled level 1"


def test_placeholder_and_refine_entries_parse_and_never_count_as_builds():
    events = bz.parse_levels(bz.strip_ts(VIEW_PLACEHOLDER))
    assert [(e.mip, e.kind, e.count, e.where) for e in events[:2]] == [
        (0, "placeholder<-1", 6, "repaint"), (1, "placeholder<-1", 9, "repaint"),
    ]
    assert [(e.mip, e.kind) for e in events if e.kind == "refine"] == [(1, "refine"), (0, "refine")]
    assert len(events) == 8
    negative = bz.parse_levels(VIEW_PLACEHOLDER_NEGATIVE)[0]
    assert (negative.mip, negative.kind, negative.count) == (-1, "placeholder<-2", 6)
    assert bz.logged_counts([VIEW_PLACEHOLDER]) == (0, 0)
    assert bz.logged_placeholders([VIEW_PLACEHOLDER, VIEW_COLD_ROLL]) == 15
    assert bz.logged_placeholders([VIEW_PLACEHOLDER_NEGATIVE]) == 15


def test_force_settles_count_the_watchdog_lines():
    assert bz.force_settles([VIEW_PLACEHOLDER, FORCE_SETTLED, bz.strip_ts(FORCE_SETTLED)]) == 2
    assert bz.force_settles([VIEW_PLACEHOLDER, STALL]) == 0


def _ph_frame(t: float, mip: int, drawn: int, *, full: bool = True, canvas: float = 3.0) -> bz.Frame:
    return bz.Frame(t, t + 0.01, {"blit": canvas}, mip, canvas, 0, drawn, drawn != mip, full and drawn == mip)


def test_time_to_sharp_runs_to_the_first_real_full_view_frame():
    frames = [
        _ph_frame(0.0, 0, -1), _ph_frame(0.1, 0, -1),
        _ph_frame(0.2, 0, 0, full=False),  # a partial real paint: still waiting
        _ph_frame(0.4, 0, 0),
        _ph_frame(1.0, 1, 0),  # a wait the next level supersedes
        _ph_frame(1.1, 2, 1),
        bz.Frame(1.2, 1.21, {}, None),  # no canvas paint in it
    ]
    done, superseded, still_open = bz.sharp_waits(frames)
    assert [(lv, start.start, end.end) for lv, start, end in done] == [(0, 0.0, pytest.approx(0.41))]
    assert (superseded, still_open) == (1, 1)


def test_placeholder_visits_time_every_wait_by_how_it_ended():
    """TASK-031.82 D7: a sharp visit ends at the sharp frame's end, a superseded one at the
    superseding frame's start, an open one at the pass end."""
    frames = [
        _ph_frame(0.0, 0, -1), _ph_frame(0.4, 0, 0),
        _ph_frame(1.0, 1, 0),
        _ph_frame(1.1, 2, 1),
        bz.Frame(1.2, 1.21, {}, None),
    ]
    visits = bz.placeholder_visits(frames, pass_end=3.0)
    assert visits == [
        {"mip": 0, "start": 0.0, "end": pytest.approx(0.41), "end_kind": "sharp"},
        {"mip": 1, "start": 1.0, "end": 1.1, "end_kind": "superseded"},
        {"mip": 2, "start": 1.1, "end": 3.0, "end_kind": "open"},
    ]
    done, superseded, still_open = bz.sharp_waits(frames)
    assert (len(done), superseded, still_open) == tuple(
        sum(v["end_kind"] == k for v in visits) for k in ("sharp", "superseded", "open")
    ), "the visits disagree with sharp_waits()' counts"


def test_placeholder_lines_read_p1_p2_p4_p5():
    cold = _click("notch", 0.0, mip=(-1, 0), end=0.5, idx=1)
    warm = _click("notch", 0.5, mip=(0, 1), end=1.0, idx=2)
    warm.warm_before = True
    frames = [
        _ph_frame(0.003, 0, 0),  # cold crossing: sharp at once
        _ph_frame(0.503, 1, 0, canvas=30.0),  # beat its warm: a placeholder over the G3 budget
        _ph_frame(0.8, 1, 1),
    ]
    p = bz.placeholder_stats("notch", [cold, warm], frames, [], [VIEW_PLACEHOLDER, FORCE_SETTLED], 2)
    p.pending_at_end = "none"
    lines = bz.placeholder_lines(p)
    assert lines[0] == ("placeholders notch: 1 frames, worst canvas 30.0 ms dev (x4 120.0) at mip 1 from 0;"
                        " 1 clicks' first frame")
    assert "worst 307.0 ms dev (x4 1228.0) over 1 waits (0 superseded by another level, 0 still open);" in lines[1]
    assert "force-settles 1; stalls 0; pending at pass end none" in lines[1]
    assert lines[2] == "  cross-check placeholders notch: 2 paints seen, 15 logged  MISMATCH"
    assert lines[3] == ("  D3b: 1 crossing notches clicked with no warm active, 0 with a placeholder frame, 0 with"
                        " chunk work in a paint; 1 crossing notches beat their warm, 1 with a placeholder frame")
    assert lines[4] == "  over G3: placeholder frame canvas 30.0 ms dev at mip 1 from 0"
    roll = bz.placeholder_stats("roll", [], [], [], [], 0)
    assert roll.crossing_cold is None and len(bz.placeholder_lines(roll)) == 3


def test_level_markers_leave_g1_s_population_alone_and_print_apart():
    """A 0 ms level marker isn't a build, even when a drop lists the time spent on the discarded job."""
    click = _click("revisit", 0.0)
    frames = [bz.Frame(0.003, 0.006, {"blit": 2.0}, 0, 2.2, 0, -1, True)]
    marker = bz.Activity(0.004, 0.004, "level", "0 placeholder<-1 (repaint)", {}, "repaint")
    refine = bz.Activity(0.2, 0.2, "level", "0 refine (other)", {}, "other")
    drop = bz.Activity(0.005, 0.005, "level", "0 drop-walk (repaint)", {"spent": 213.0}, "repaint")
    # A warm tick run past its D7 deadline (TASK-031.105) is a marker too, or it drops the click from G1.
    assert bz.is_marker(bz.Activity(0.004, 0.004, "level", "0 deadline-run (other)", {}, "other"))
    # So are TASK-031.104's return entry markers, whose tile count is a chunk count, not a build.
    for kind in ("return-stash", "return-start"):
        assert bz.is_marker(bz.Activity(0.004, 0.004, "level", f"0 {kind} (other)", {}, "other"))
    g1 = bz.gates([click], frames, [marker, refine, drop])[0]
    assert g1.met is True and "over 1 built-and-warm notches" in g1.line
    st = bz.click_stats(click, frames, [marker, refine, drop])
    assert st.levels == [] and len(st.markers) == 3
    row = bz.format_row(click, st)
    assert " PLACEHOLDER from -1 " in row
    assert row.endswith("markers 0 placeholder<-1 x1, 0 refine x1, 0 drop-walk x1")
    marker.split = {"missing -1": 0.0, "missing 1": 2.0}
    assert " PLACEHOLDER from -1 (missing -1:0, 1:2) " in bz.format_row(click, st)
    rec = bz._Recorder()
    assert rec.diagnostics()["level_drops"] is None  # An uninstrumented --root is not a zero.
    rec.level_drop_trace_version = 1
    assert rec.diagnostics()["level_drops"] == []
    rec.activities.extend([marker, refine, drop])
    assert [(e["detail"], e["split"]) for e in rec.diagnostics()["level_drops"]] == [
        ("0 drop-walk (repaint)", {"spent": 213.0}),
    ]
    # Timestamped install/refine marks and level-warm ticks (TASK-031.91 A4); placeholders and drops are not marks.
    rec.activities.extend([bz.Activity(0.3, 0.3, "level", "-1 install-walk (level-warm)", {}, "level-warm"),
                           bz.Activity(0.31, 0.314, "level-warm", "", {"view 3 setup": 4.0}, budget_ms=3)])
    diag = rec.diagnostics()
    assert diag["level_marks"] == [{"t": 0.2, "mip": 0, "kind": "refine"}, {"t": 0.3, "mip": -1, "kind": "install-walk"}]
    # Per-job split ms per tick, for the view job's step maxima (TASK-031.108 Step 8).
    assert diag["level_warm_ticks"] == [{"start": 0.31, "end": 0.314, "budget_ms": 3, "split": {"view 3 setup": 4.0}}]


def test_the_reach_line_counts_same_level_zoom_outs_that_composite_apart_from_the_coarsest_and_pending():
    """TASK-031.11 Step 4: only accepted zoom-outs that stay on one level count;
    a first frame with chunk phases over 1 ms is a hit, a placeholder first
    frame is counted apart (R1 leaves pending levels out), the coarsest level
    has its own count, and an over-G3 click held by a margin-warm tick is R3's."""
    def out(t, mip, bracket, *, placeholder=False, accepted=True, direction=-1):
        c = _click("roll", t, accepted=accepted, mip=mip, end=t + 0.5, idx=int(t))
        c.direction = direction
        return c, bz.Frame(t + 0.003, t + 0.006, bracket, mip[1], 3.0, 0, -1 if placeholder else mip[1], placeholder)

    rows = [
        out(0.0, (0, 0), {"prepare": 0.6, "join": 0.6, "blit": 1.0}),  # 1.2 ms of chunk work: a hit
        out(1.0, (0, 0), {"blit": 3.0, "composite": 0.4}),
        out(2.0, (0, 0), {"blit": 2.0}, placeholder=True),
        out(3.0, (-2, -2), {"join": 1.5}),
        out(4.0, (-2, -2), {"blit": 1.0}),
        out(5.0, (0, -1), {"composite": 9.0}),  # a crossing
        out(6.0, (0, 0), {"composite": 9.0}, direction=1),  # a zoom-in
        out(7.0, (0, 0), {"composite": 9.0}, accepted=False),
    ]
    clicks, frames = [c for c, _f in rows], [f for _c, f in rows]
    held = _click("roll", 8.0, mip=(0, 0), end=8.5, idx=8)
    held.t_entry, held.t_exit = 8.060, 8.061
    clicks.append(held)
    frames.append(bz.Frame(8.0625, 8.0665, {"blit": 2.0}, 0, 2.5))
    tick = bz.Activity(8.002, 8.060, "margin-warm", "")
    r = bz.reach_stats("roll", clicks, frames, [tick], -2)
    assert (r.same_level, r.pending, r.coarsest, r.margin_tick_over) == ((2, 1), 1, (2, 1), 1)
    assert bz.reach_line(r) == (
        "reach roll: 1 of 2 same-level zoom-out clicks' first frame with chunk work over 1 ms dev (1 more from a"
        " pending level); coarsest level 1 of 2; 1 over-G3 clicks with a margin-warm tick signature"
    )


def test_no_reach_parses_and_reaches_the_child():
    """The A arm's flag (TASK-031.11 D9) is forwarded to each child process, like the other A arms."""
    args = bz.build_parser().parse_args(["--no-reach", "--no-preframes"])
    assert args.no_reach and args.no_preframes and not args.no_placeholders
    cmd = bz.child_command(args, "Stepped", "on", ["roll"])
    assert "--no-reach" in cmd and "--no-preframes" in cmd and "--no-placeholders" not in cmd
    assert cmd[cmd.index("--child") + 1] == "Stepped,on" and cmd[cmd.index("--pass") + 1] == "roll"
    assert "--no-reach" not in bz.child_command(bz.build_parser().parse_args([]), "Flat", "off", ["notch"])


@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_a_canvas_paint_that_returns_early_reads_no_format_or_preframe_from_the_paint_before(monkeypatch):
    """The recorder's canvas paint wrapper clears _last_blit_format and
    _last_preframe before each paint: one that returns before blitting
    (an empty exposed rect) reads `-`, not the last paint's values."""
    from types import SimpleNamespace

    from PyQt5.QtGui import QImage

    from descape import viewer_canvas

    def paint(item, painter, option, widget=None):
        if item.blits:
            item._last_blit_format, item._last_preframe = QImage.Format_RGB32, "hit"

    monkeypatch.setattr(viewer_canvas.MapCanvasItem, "paint", paint)
    rec = bz._Recorder()
    rec.install()
    try:
        item = SimpleNamespace(scene=lambda: None, blits=True)
        viewer_canvas.MapCanvasItem.paint(item, None, None, object())
        assert (rec._frame_fmt, rec._frame_preframe) == ("RGB32", "hit")
        item.blits = False
        viewer_canvas.MapCanvasItem.paint(item, None, None, object())
        assert (rec._frame_fmt, rec._frame_preframe) == (None, None)
    finally:
        rec.restore()


@pytest.fixture
def margin_recorder(monkeypatch):
    from collections import deque
    from types import SimpleNamespace

    from descape import perf_trace, render_cache, render_cache_base

    clock = SimpleNamespace(t=0.0)
    monkeypatch.setattr(bz.time, "perf_counter", lambda: clock.t)
    monkeypatch.setattr(perf_trace, "_enabled", True)
    monkeypatch.setattr(perf_trace, "_where_stack", [])
    monkeypatch.setattr(perf_trace, "_texture_raw", deque())
    monkeypatch.setattr(perf_trace, "warm_tick", lambda *a: None)
    monkeypatch.setattr(perf_trace, "warm_deferred", lambda *a: None)
    monkeypatch.setattr(perf_trace, "level_event", lambda *a: None)

    def get_chunk(cache, mip, cx, cy):
        clock.t += cache.get_ms / 1000
        if cache.nested == "get":
            cache.prepare_chunk_job(mip, cx, cy)
        if cache.events:
            perf_trace._texture_raw.extend([("load", 1.5), ("wait", 0.5)])
            perf_trace.level_event("pack", mip, 2.0, split={"walk": 1.0})
        return "pixels"

    def prepare_chunk_job(cache, mip, cx, cy, heights=None):
        clock.t += 0.003
        if cache.nested == "prepare":
            cache.get_chunk(mip, cx, cy)
        return cache.job

    monkeypatch.setattr(render_cache_base._ChunkCacheBase, "get_chunk", get_chunk)
    monkeypatch.setattr(render_cache_base._ChunkCacheBase, "prepare_chunk_job", prepare_chunk_job)
    cache = render_cache.IsoChunkCache.__new__(render_cache.IsoChunkCache)
    cache.get_ms, cache.nested, cache.events, cache.job = 5.0, "", False, None
    cache._composited_mips, cache._native_primed, cache._source_gen = set(), {}, 0
    rec = bz._Recorder(profile_paint=1, profile_warm=2)
    rec.install()
    try:
        yield rec, cache, clock
    finally:
        rec.restore()


@pytest.mark.parametrize(
    ("mode", "path", "ms"),
    [("pooled", "pooled", 3.0), ("sync", "sync", 8.0), ("flat", "flat", 5.0),
     ("flat-prepare", "flat", 8.0), ("prepare-nested", "sync", 8.0), ("get-nested", "sync", 8.0)],
)
def test_margin_chunks_record_each_path_and_combine_prepare_get_once(margin_recorder, mode, path, ms):
    from descape import perf_trace, render_cache

    rec, cache, _clock = margin_recorder
    if mode.startswith("flat"):
        flat = render_cache.FlatChunkCache.__new__(render_cache.FlatChunkCache)
        flat.__dict__.update(cache.__dict__)
        cache = flat
    cache.job = object() if mode == "pooled" else None
    cache.nested = {"prepare-nested": "prepare", "get-nested": "get"}.get(mode, "")
    with perf_trace.where("margin-warm"):
        if mode in ("pooled", "sync", "flat-prepare", "prepare-nested"):
            job = cache.prepare_chunk_job(-1, 4, 7)
            if mode in ("sync", "flat-prepare"):
                assert job is None and cache.get_chunk(-1, 4, 7) == "pixels"
        else:
            assert cache.get_chunk(-1, 4, 7) == "pixels"
    assert len(rec.margin_chunks) == 1
    chunk = rec.margin_chunks[0]
    assert (chunk.mip, chunk.cx, chunk.cy, chunk.path, chunk.first_at_level) == (-1, 4, 7, path, True)
    assert chunk.ms == pytest.approx(ms)
    assert (chunk.end - chunk.start) * 1000 == pytest.approx(ms)
    assert len(rec.warm_profiles) == 1 and rec.warm_profiles[0][0] is chunk


@pytest.mark.parametrize("tags", [[], ["repaint"], ["level-warm"], ["margin-warm", "repaint"]])
def test_only_the_innermost_margin_tag_records_chunks(margin_recorder, tags):
    from descape import perf_trace

    rec, cache, _clock = margin_recorder
    perf_trace._where_stack[:] = tags
    assert cache.prepare_chunk_job(0, 1, 2) is None
    assert cache.get_chunk(0, 1, 2) == "pixels"
    assert rec.margin_chunks == [] and rec.warm_profiles == [] and rec._margin_levels == set()


def test_margin_ticks_attach_warmer_chunks_textures_levels_and_raw_json(margin_recorder):
    import json
    from types import SimpleNamespace

    from descape import margin_warm, perf_trace

    rec, cache, clock = margin_recorder
    cache.events = True
    perf_trace._texture_raw.append(("prefetch", 99.0))  # not inside either tick

    def load():
        with perf_trace.where("margin-warm"):
            cache.prepare_chunk_job(0, 2, 3)
            cache.get_chunk(0, 2, 3)
        perf_trace.warm_tick(8.0, 1, 8.0)
        return True

    def navigation():
        with perf_trace.where("margin-warm"):
            cache.get_chunk(0, 3, 4)
            cache.get_chunk(1, 4, 5)
        perf_trace.warm_tick(10.0, 2, 5.0)
        return False

    window = SimpleNamespace(_load_warmer=SimpleNamespace(tick=load), _margin_warmer=SimpleNamespace(tick=navigation),
                             _pending_level=lambda: 1)
    rec.watch_margin_warmers(window)
    perf_trace.level_event("deadline-run", 0, 0.0)  # TASK-031.105: the pending level is read at the event
    assert [(e["mip"], e["pending"]) for e in rec.deadline_run_events] == [(0, 1)]
    assert window._load_warmer.tick() is True
    clock.t += 0.01
    assert window._margin_warmer.tick() is False
    ticks = [a for a in rec.activities if a.kind == "margin-warm"]
    assert [a.warmer for a in ticks] == ["_load_warmer", "_margin_warmer"]
    assert [c.first_at_level for c in rec.margin_chunks] == [True, False, True]
    assert ticks[0].chunks == rec.margin_chunks[:1] and ticks[1].chunks == rec.margin_chunks[1:]
    assert [a.ms for a in ticks] == pytest.approx([8.0, 10.0])
    assert all(a.budget_ms == margin_warm.BUDGET_MS for a in ticks)
    assert ticks[0].textures == [("load", 1.5), ("wait", 0.5)]
    assert len(ticks[1].textures) == 4
    assert [(e.mip, e.kind, e.where, e.split) for e in ticks[0].levels] == [(0, "pack", "margin-warm", {"walk": 1.0})]
    assert ticks[0].detail == "1 chunks _load_warmer; slowest mip 0 (2,3) sync _load_warmer 8.0 ms; first at level True"
    assert rec._margin_tick is None and rec._chunk_pending is None
    click = _click("notch", 0.001)
    data = json.loads(json.dumps(rec.margin_data([click], {"notch": (0.001, 1.0, "none")})))
    assert len(data["chunks"]) == 3  # all chunks, not only each tick's slowest
    assert [(e["mip"], e["pending"]) for e in data["deadline_run_events"]] == [(0, 1)]
    assert data["deadline_runs"] == margin_warm.deadline_runs
    assert len(data["ticks"][1]["chunks"]) == 2
    assert data["chunks"][0]["warmer"] == "_load_warmer" and data["chunks"][0]["first_at_level"]
    assert data["ticks"][0]["textures"] == [["load", 1.5], ["wait", 0.5]]
    assert data["ticks"][0]["levels"][0]["mip"] == 0
    assert data["clicks"][0]["index"] == 1 and data["passes"]["notch"] == {"start": 0.001, "end": 1.0}
    row = bz.format_row(click, bz.click_stats(click, [], ticks[:1]))
    assert ticks[0].detail in row


def test_margin_chunks_record_warmed_and_primed_at_their_start_and_ticks_their_deferrals(margin_recorder, monkeypatch):
    """TASK-031.82: each chunk says whether its level was warmed and primed when it
    started, so D6 (primed) and D3 (moved) read apart; deferrals land in GATES."""
    import json
    from types import SimpleNamespace

    from descape import margin_warm, perf_trace

    rec, cache, _clock = margin_recorder
    cache._native_primed = {-1: 0}
    monkeypatch.setattr(margin_warm, "deferrals", 7)

    def tick():
        with perf_trace.where("margin-warm"):
            perf_trace.warm_deferred(2)
            for mip in (-1, 0, 1):
                cache.get_chunk(mip, 0, 0)
                cache._composited_mips.add(mip)  # what the real get_chunk's _insert() does
            cache.get_chunk(0, 1, 0)
        return False

    window = SimpleNamespace(_load_warmer=SimpleNamespace(tick=tick), _margin_warmer=SimpleNamespace(tick=tick))
    rec.watch_margin_warmers(window)
    window._margin_warmer.tick()
    fields = [(c.mip, c.cx, c.level_warmed, c.primed) for c in rec.margin_chunks]
    assert fields == [(-1, 0, True, True), (0, 0, False, False), (1, 0, False, False), (0, 1, True, False)]
    data = json.loads(json.dumps(rec.margin_data([], {})))
    assert [(d["mip"], d["warmer"]) for d in data["deferrals"]] == [(2, "_margin_warmer")]
    assert data["deferral_count"] == 7
    assert data["chunks"][0]["primed"] is True and data["chunks"][1]["level_warmed"] is False


def test_warm_profiles_keep_the_slowest_combined_chunks_separate_from_paints(margin_recorder):
    import cProfile

    from descape import perf_trace

    rec, cache, _clock = margin_recorder
    paint = cProfile.Profile()
    paint.runcall(sum, [1, 2])
    rec.keep_profile(100.0, paint, rec.profile_paint)
    with perf_trace.where("margin-warm"):
        for cx, cost in enumerate([6.0, 1.0, 4.0]):
            cache.get_ms = cost
            cache.prepare_chunk_job(1, cx, 7)
            cache.get_chunk(1, cx, 7)
    assert [(c.cx, c.ms) for c, _p in rec.warm_profiles] == [(0, pytest.approx(9.0)), (2, pytest.approx(7.0))]
    assert rec.profiles == [(100.0, paint)] and rec.all_profiles == [paint]
    texts = rec.profile_texts(warm=True)
    assert len(texts) == 2 and texts[0][0] == pytest.approx(9.0)
    assert texts[0][1].startswith("mip 1 (0,7) sync; first at level True\n")
    assert "prepare_chunk_job" in texts[0][1] and "get_chunk" in texts[0][1]
    assert "all 1 summed" in rec.profile_texts()[0][1]


@pytest.mark.parametrize("chunk_ms", [7.999, 8.0, 8.001])
def test_margin_slow_chunk_signature_is_strictly_over_the_chunk_budget(chunk_ms):
    from descape import margin_warm

    chunk = bz.WarmChunk(0.0, chunk_ms / 1000, -1, 2, 3, "sync", chunk_ms)
    act = bz.Activity(0.0, 0.025, "margin-warm", budget_ms=margin_warm.BUDGET_MS, chunks=[chunk])
    signature = bz.activity_signature(act)[0]
    assert bz.MARGIN_TICK in signature
    assert ("TASK-031.82" in signature) == (chunk_ms > margin_warm.BUDGET_MS)
    if chunk_ms > margin_warm.BUDGET_MS:
        assert signature == f"{bz.MARGIN_TICK} (TASK-031.82 slow chunk, mip -1 sync)"
    act.chunks = []
    assert bz.activity_signature(act)[0] == bz.MARGIN_TICK


def test_reach_counts_the_slow_chunk_signature_too():
    click = _click("roll", 0.0, end=0.5)
    click.t_entry, click.t_exit = 0.06, 0.061
    frame = bz.Frame(0.062, 0.066, {"blit": 2.0}, 0)
    chunk = bz.WarmChunk(0.0, 0.06, 0, 2, 3, "pooled", 60.0)
    act = bz.Activity(0.0, 0.06, "margin-warm", chunks=[chunk])
    assert bz.reach_stats("roll", [click], [frame], [act], -2).margin_tick_over == 1


def test_profile_warm_parses_and_reaches_children_alongside_paint_or_frame():
    for other in ("--profile-paint", "--profile-frame"):
        args = bz.build_parser().parse_args(["--profile-warm", "6", other, "2", "--json", "raw.json"])
        assert args.profile_warm == 6 and str(args.json) == "raw.json"
        cmd = bz.child_command(args, "Stepped", "off", ["notch", "roll"])
        assert cmd[cmd.index("--profile-warm") + 1] == "6"
        assert cmd[cmd.index(other) + 1] == "2" and "--json" not in cmd  # only the parent writes the combined file
    assert bz.build_parser().parse_args([]).profile_warm == 0


def test_json_export_retains_all_process_chunk_records(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    rec = bz._Recorder()
    rec.margin_chunks = [bz.WarmChunk(0.0, 0.001, 0, cx, 2, "flat", 1.0) for cx in range(3)]
    gate = {"gates": {str(n): {"met": None} for n in (1, 2, 3)}, "margin_warm": rec.margin_data([], {})}
    monkeypatch.setenv("DISPLAY", ":test")
    dest = tmp_path / "raw.json"
    monkeypatch.setattr(bz.sys, "argv", ["bench_gui_zoom.py", "--style", "Flat", "--sprites", "off", "--pass", "roll",
                                      "--profile-warm", "6", "--json", str(dest)])
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        return SimpleNamespace(stdout="GATES " + json.dumps(gate), returncode=0)

    monkeypatch.setattr(bz.subprocess, "run", run)
    bz.main()
    data = json.loads(dest.read_text())
    assert len(data) == 1 and [c["cx"] for c in data[0]["margin_warm"]["chunks"]] == [0, 1, 2]
    assert commands[0][commands[0].index("--profile-warm") + 1] == "6"


def test_quiet_tail_raw_is_once_after_boundary_without_rescoring_frozen_fields(monkeypatch):
    import copy
    import json
    from types import SimpleNamespace

    rec = bz._Recorder()
    frozen = {
        "style": "Flat", "sprites": False, "passes": ["notch"], "placeholders": True,
        "gates": {str(n): {"met": True, "dev_ms": n, "line": f"G{n} frozen", "signatures": [], "holders": []}
                  for n in (1, 2, 3)},
        "placeholder_passes": {"notch": {"stalls": 0}}, "preframes": True, "preframe_g1": {"hits": 1},
        "reach": True, "reach_passes": {}, "input_budget": True, "level_warm_passes": {},
        "runtime": {"sched_schedstats": "0"},
    }
    expected = copy.deepcopy(frozen)
    monkeypatch.setattr(bz.time, "perf_counter", lambda: 1.0)

    def pump(seconds):
        assert seconds > 1
        rec.activities.append(bz.Activity(2.0, 2.2, "stall", raw="tail stall"))
        pf = bz.Activity(2.2, 2.3, "preframe", "fetch", raw="tail slow preframe")
        rec.activities.append(pf)
        rec.slow_preframe_ticks.append(pf)
        rec.activities.append(bz.Activity(2.4, 2.401, "margin-warm", warmer="tail"))
        rec.margin_chunks.append(bz.WarmChunk(2.4, 2.401, 0, 1, 2, "flat", 1.0))
        frozen["gates"]["2"].update(met=False, dev_ms=200, line="tail must not alter G2")
        frozen["placeholder_passes"]["notch"]["stalls"] = 1

    def no_rescore(*args):
        raise AssertionError("quiet-tail evidence must not rescore the gates")

    monkeypatch.setattr(bz, "_pump", pump)
    monkeypatch.setattr(bz, "gates", no_rescore)
    bench = SimpleNamespace(clicks=[], flush=lambda: ["tail logs"])
    output = []
    bz._finish_report(output, frozen, rec, bench, {"notch": (.1, .9, "none")})
    records = [json.loads(line[6:]) for line in output if line.startswith("GATES ")]
    assert len(records) == 1
    gate = records[0]
    assert {name: gate[name] for name in expected} == expected
    assert gate["gate_boundary"] == 1.0
    assert len(gate["diagnostics"]["stalls"]) == len(gate["diagnostics"]["slow_preframe_ticks"]) == 1
    assert gate["diagnostics"]["counts"] == {"stalls": {"raw": 1, "eligible": 0},
                                            "slow_preframe_ticks": {"raw": 1, "eligible": 0}}
    assert len(gate["margin_warm"]["ticks"]) == len(gate["margin_warm"]["chunks"]) == 1
    for row in [*gate["diagnostics"]["stalls"], *gate["diagnostics"]["slow_preframe_ticks"],
                *gate["margin_warm"]["ticks"], *gate["margin_warm"]["chunks"]]:
        assert row["start"] > gate["gate_boundary"]
    assert output[-1].startswith("GATES ") and "  tail logs" in output


def test_thread_json_and_stall_parser_keep_uncertainty_sampling_and_fault_bounds():
    import json

    from descape.thread_stats import Delta

    stats = Delta(200, 2, 0, 1, sampling_ms=2, maj_bounds=(0, 1), wall_start=1, wall_end=1.2)
    raw = json.loads(json.dumps(bz.thread_record(stats)))
    assert raw["kind"] == "uncertain" and raw["nominal_kind"] == "fault" and raw["eligible"] is False
    assert raw["sampling_ms"] == 2 and raw["maj_bounds"] == [0, 1]
    assert raw["possible_kinds"] == ["blocked", "fault"]
    assert raw["wall_start"] == 1 and raw["wall_end"] == 1.2
    parsed = bz.parse_thread(f"covered 200; thread uncertain: {stats.text()}")
    assert parsed["sampling_ms"] == 2 and parsed["maj_bounds"] == [0, 1]
    assert parsed["possible_kinds"] == ["blocked", "fault"]
    rec = bz._Recorder()
    rec.slow_preframe_ticks = [bz.Activity(1, 1.2, "preframe", "fetch", thread=bz.thread_record(stats)),
                              bz.Activity(2, 2.2, "preframe", "fetch", thread=bz.thread_record(Delta(200, 190)))]
    assert rec.diagnostics()["counts"]["slow_preframe_ticks"] == {"raw": 2, "eligible": 1}


def test_the_levels_section_still_parses_after_a_viewport_paint_segment():
    """TASK-644 appends `viewport paint: ...` after the repaint text, before the levels."""
    line = VIEW_SPRITES_OFF.replace(" other 2.8],", " other 2.8], viewport paint: 1 events, 130ms total (max 130.0),")
    assert "viewport paint" in line
    assert bz.parse_levels(line) == bz.parse_levels(VIEW_SPRITES_OFF)
    assert bz.logged_counts([line]) == bz.logged_counts([VIEW_SPRITES_OFF])


@pytest.mark.skipif(sys.platform == "win32", reason="--core-dir sets RLIMIT_CORE through the Unix-only resource module")
def test_core_dir_reaches_the_child_and_moves_its_cwd_after_the_report(monkeypatch, tmp_path, capsys):
    """TASK-031.100: an exit crash must dump into <dir>/<pid>, after the report is out."""
    import os
    import resource
    import subprocess

    from descape import app_shutdown
    from testkit import qt_window, settings_isolation

    args = bz.build_parser().parse_args(["--child", "Stepped,on", "--pass", "roll", "--core-dir", str(tmp_path)])
    assert args.core_dir == tmp_path
    assert bz.child_command(args, "Stepped", "on", ["roll"]).count(str(tmp_path)) == 1
    events = []
    monkeypatch.setattr(resource, "setrlimit", lambda which, lim: events.append(("rlimit", which, lim)))
    monkeypatch.setattr(os, "chdir", lambda path: events.append(("chdir", path)))
    monkeypatch.setattr(qt_window, "ensure_qapp", lambda: None)
    monkeypatch.setattr(settings_isolation, "pin_install_path", lambda: None)
    monkeypatch.setattr(settings_isolation, "isolate_settings", lambda path: path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="abc\n"))
    monkeypatch.setattr(bz, "_run_combo", lambda *a: events.append(("combo",)) or (["GATES {}"], "window"))
    monkeypatch.setattr(app_shutdown, "shutdown", lambda w: events.append(("shutdown", w)))
    bz._child(args)
    assert "GATES {}" in capsys.readouterr().out
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    target = tmp_path / str(os.getpid())
    assert events == [
        ("combo",), ("shutdown", "window"), ("rlimit", resource.RLIMIT_CORE, (hard, hard)), ("chdir", target)
    ]
    assert target.is_dir()


def test_a_chunk_splits_its_wall_into_cpu_gui_gc_other_gc_and_wait():
    """TASK-031.102 D2: gc spans are clipped to the chunk's own spans, split by thread, and the
    wait column is wall minus cpu minus other-thread gc."""
    chunk = bz.WarmChunk(1.0, 1.012, -1, 10, 3, "pooled", 9.0, cpu_ms=2.0, vcsw=3, ivcsw=1,
                         spans=[(1.000, 1.006), (1.009, 1.012)])
    gui, worker = 11, 22
    spans = [
        (0.999, 1.002, 0, gui),     # 2 ms inside the first span
        (1.006, 1.009, 1, worker),  # between the spans: not the chunk's
        (1.010, 1.011, 0, worker),  # 1 ms inside the second
        (2.0, 2.1, 2, gui),         # after
    ]
    bz.attribute_gc(chunk, spans, gui)
    assert chunk.gc_n == 2
    assert chunk.gc_ms == pytest.approx(2.0) and chunk.gc_other_ms == pytest.approx(1.0)
    assert chunk.wait_ms == pytest.approx(6.0)
    line = bz.chunk_attribution_line(chunk)
    assert "wall 9.0 / cpu 2.0 / gc(GUI) 2.0 / gc(other) 1.0 / wait 6.0" in line and "3 / 1" in line
    row = bz.asdict(chunk)
    assert {"cpu_ms", "gc_ms", "gc_other_ms", "gc_n", "vcsw", "ivcsw"} <= row.keys()


def test_the_gui_threads_switch_counts_read_where_rusage_thread_exists():
    sw = bz._thread_switches()
    if sys.platform.startswith("linux"):
        assert sw is not None and all(isinstance(v, int) for v in sw)


def test_load_ticks_level_samples_pool_timing_and_frames_reach_the_json(margin_recorder):
    """TASK-674 Step 1: each load-warmer tick's stop reason and GUI CPU, the level warmer's
    can_start()/centre sample, a pooled chunk's pool timing, and the frame spans."""
    import json
    from types import SimpleNamespace

    from descape import perf_trace

    rec, cache, _clock = margin_recorder
    cache.job = object()
    results = []

    def load_tick():
        with perf_trace.where("margin-warm"):
            results.append(cache.prepare_chunk_job(3, 1, 2))
        perf_trace.warm_stop("pool-full", 4)
        return True

    load = SimpleNamespace(tick=load_tick, mip=3, can_start=lambda: False,
                           _on_result=lambda token, job, *a, **k: perf_trace.warm_worker(9.0, timing=(1, 2, 3, 4, 5)))
    level = SimpleNamespace(tick=lambda: True)
    window = SimpleNamespace(_load_warmer=load, _margin_warmer=SimpleNamespace(tick=lambda: False),
                             _level_warmer=level, _pending_level=lambda: 3, _pending_centre_mip=lambda: 3)
    rec.watch_margin_warmers(window)
    window._level_warmer.tick()
    window._load_warmer.tick()
    window._load_warmer._on_result(0, results[0], None, 9.0)
    rec.frames.append(bz.Frame(0.5, 0.52, mip=3, placeholder=True))

    data = json.loads(json.dumps(rec.margin_data([], {})))
    [tick] = data["load_ticks"]
    assert (tick["reason"], tick["in_flight"], tick["mip"]) == ("pool-full", 4, 3)
    assert tick["cpu1"] >= tick["cpu0"] and tick["end"] >= tick["start"]
    assert [(s["can_start"], s["centre"]) for s in data["level_samples"]] == [(False, 3)]
    assert data["chunks"][0]["pool"] == [1, 2, 3, 4, 5]
    assert json.loads(json.dumps(rec.diagnostics()))["frames"] == [[0.5, 0.52, 3, True]]
