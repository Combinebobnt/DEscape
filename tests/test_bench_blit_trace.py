"""tools/bench_blit_trace.py, bench_gui_zoom's --blit-trace (TASK-031.92): the traced
blit paints what zoom_preframe.blit_frame paints, a slow drawImage lands in the draw
column and a slow setup outside it, and each hit is keyed to one frame and one click."""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import pytest

from descape import viewer_canvas, zoom_preframe
from tools import bench_gui_zoom as bz

import conftest

# A tool's own test: full suite only (tests/TEST_STRATEGY.md, Admission).
pytestmark = pytest.mark.slow


@pytest.fixture
def traced(request):
    conftest.ensure_qapp()
    real_blit, real_add = zoom_preframe.blit_frame, viewer_canvas.MapCanvasItem.add_preframe
    rec = bz._Recorder(blit_trace=request.param)
    rec.blits.install(rec._wrap)
    yield rec
    rec.restore()
    assert zoom_preframe.blit_frame is real_blit
    assert viewer_canvas.MapCanvasItem.add_preframe is real_add


def _frame(w=40, h=30, dpr=1.0):
    from PyQt5.QtGui import QColor, QImage

    image = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    image.fill(QColor(200, 30, 90, 128))
    for x in range(w):
        image.setPixelColor(x, x % h, QColor(10, 250, 10, 255))
    image.setDevicePixelRatio(dpr)
    return zoom_preframe.Frame(("k",), image, None, 1, mip=2)


def _paint(blit, frame, dpr=1.0):
    from PyQt5.QtCore import QRectF
    from PyQt5.QtGui import QColor, QImage, QPainter

    target = QImage(64, 48, QImage.Format_RGB32)
    target.setDevicePixelRatio(dpr)
    target.fill(QColor(5, 5, 60))
    painter = QPainter(target)
    painter.translate(7.5, 3.25)
    painter.scale(1.7, 1.7)
    painter.setClipRect(QRectF(0, 0, 20, 20))
    before = painter.transform()
    blit(painter, frame)
    after = painter.transform()
    painter.end()
    return target, before == after


@pytest.mark.parametrize("traced", ["wall", "counters"], indirect=True)
@pytest.mark.parametrize("dpr", [1.0, 1.5])
def test_traced_blit_paints_what_blit_frame_paints(traced, dpr):
    frame = _frame(dpr=dpr)
    want, _ = _paint(traced._saved[0][2], frame, dpr)
    got, kept = _paint(zoom_preframe.blit_frame, frame, dpr)
    assert got == want and kept, "same pixels, painter transform restored"
    [hit] = traced.blits.hits
    assert hit["clip"] is not None and hit["mip"] == 2 and (hit["w"], hit["h"]) == (40, 30)
    assert (hit["thread"] is not None) == (traced.blits.mode == "counters")
    if hit["thread"] is not None:
        assert {"cpu_ms", "runq_ms", "kind", "sampling_ms"} <= set(hit["thread"])


class _SlowPainter:
    """Records nothing; sleeps in save() or drawImage(), or spins in drawImage(), to place the time."""

    def __init__(self, setup_s=0.0, draw_s=0.0, spin_s=0.0):
        self.setup_s, self.draw_s, self.spin_s = setup_s, draw_s, spin_s

    def hasClipping(self):
        return False

    def paintEngine(self):
        return None

    def compositionMode(self):
        return 0

    def save(self):
        if self.setup_s:  # sleep(0) yields on Windows, and a busy runner may not hand the CPU back for 30+ ms
            time.sleep(self.setup_s)

    def resetTransform(self):
        pass

    def drawImage(self, *_):
        if self.draw_s:
            time.sleep(self.draw_s)
        end = time.perf_counter() + self.spin_s
        while time.perf_counter() < end:
            pass

    def restore(self):
        pass


@pytest.mark.parametrize("traced", ["counters"], indirect=True)
def test_a_slow_draw_lands_in_draw_and_a_slow_setup_outside_it(traced):
    frame = _frame()
    zoom_preframe.blit_frame(_SlowPainter(draw_s=0.02), frame)
    zoom_preframe.blit_frame(_SlowPainter(setup_s=0.02), frame)
    zoom_preframe.blit_frame(_SlowPainter(spin_s=0.002), frame)
    slow_draw, slow_setup, spun = traced.blits.hits
    # Relations, not absolute bounds: a preempted runner can stretch any column by tens of ms.
    assert slow_draw["draw_ms"] >= 19 and slow_draw["setup_ms"] < slow_draw["draw_ms"]
    assert slow_setup["setup_ms"] >= 19 and slow_setup["draw_ms"] < slow_setup["setup_ms"]
    # A sleep is off-CPU; a sub-tick spin is the draw's own CPU (schedstat would read it as 0).
    # Windows' thread_time advances only at the ~15.6 ms scheduler tick, so it can't see 2 ms.
    if sys.platform != "win32":
        assert slow_draw["draw_cpu_ms"] < 5 and spun["draw_cpu_ms"] >= 1.5
    for hit in traced.blits.hits:
        assert hit["whole_ms"] >= hit["setup_ms"] + hit["draw_ms"] + hit["restore_ms"]
        assert abs(hit["blit_ms"] - (hit["whole_ms"] - hit["sample_ms"])) < 1e-9


@pytest.mark.parametrize("traced", ["wall"], indirect=True)
def test_hits_key_to_one_frame_and_one_click_and_age_from_add_preframe(traced):
    frame = _frame()
    item = SimpleNamespace(_preframes=[])
    viewer_canvas.MapCanvasItem.add_preframe(item, frame)
    painter = _SlowPainter()
    base = time.perf_counter()
    for _ in range(3):
        zoom_preframe.blit_frame(painter, frame)
    t = [h["t"] for h in traced.blits.hits]
    # Frame 0 ends midway to the third hit: a warm no-op blit can start under 0.1 ms later.
    frames = [bz.Frame(t[0] - 0.001, (t[1] + t[2]) / 2, {"blit": 0.3, "other": 0.1}), bz.Frame(t[2] + 1, t[2] + 2)]
    click = bz.Click("revisit", 4, 1, True, 50.0, 60.0, 1, 2, True, 0.8, base - 1, base - 0.5, base - 0.4, base + 10)
    later = bz.Click("revisit", 5, 1, True, 60.0, 70.0, 2, 3, True, 0.8, base + 10, base + 10, base + 10, base + 20)
    data = json.loads(json.dumps(traced.blits.data([click, later], frames)))
    rows = data["hits"]
    assert [r["frame"] for r in rows] == [0, 0, None]
    assert [r.get("paint_in_frame") for r in rows] == [1, 2, None]
    assert data["multi_paint_frames"] == 1 and data["count"] == 3
    assert [r.get("index") for r in rows] == [4, 4, None] and rows[0]["mip_after"] == 2
    assert all(r["age_ms"] is not None and r["age_ms"] >= 0 for r in rows)
    assert traced.blits.lines(data)[0].startswith("=== blit trace (wall): 3 hits")


def test_a_hit_in_a_late_first_frame_keys_to_its_click_as_click_stats_does():
    trace = bz.BlitTrace("wall", bz.thread_record)
    trace.hits = [{"t": 5.5, "draw_ms": 0.2, "blit_ms": 0.3}]
    late_first = bz.Frame(5.4, 5.6)
    # Click 1's window ends before its first frame starts; click 2 opens later still.
    one = bz.Click("notch", 1, 1, True, 50.0, 60.0, 1, 1, True, 0.8, 1.0, 1.0, 1.1, 2.0)
    two = bz.Click("notch", 2, 1, True, 60.0, 70.0, 1, 1, True, 0.8, 6.0, 6.0, 6.1, 9.0)
    [row] = trace.data([one, two], [bz.Frame(0.5, 0.6), late_first])["hits"]
    assert row["frame"] == 1 and row["index"] == 1
    assert bz.click_stats(one, [late_first], []).first is late_first


def test_flag_forwards_and_off_installs_nothing():
    args = bz.build_parser().parse_args(["--blit-trace", "counters"])
    cmd = bz.child_command(args, "Stepped", "on", ["notch"])
    assert cmd[cmd.index("--blit-trace") + 1] == "counters"
    off = bz.build_parser().parse_args([])
    assert "--blit-trace" not in bz.child_command(off, "Stepped", "on", ["notch"])
    rec = bz._Recorder()
    assert rec.blits is None
    with pytest.raises(ValueError):
        bz.BlitTrace("cpu", bz.thread_record)
