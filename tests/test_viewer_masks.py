"""The viewer's wiring of the off-thread layer mask queue (TASK-031.94):
install, the queued GUI delivery, and seeding the document's layer masks."""

import pytest

from descape import asset_source, mask_queue, viewer_masks
from descape.mask_queue import MaskQueue


class _HeldExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        self.jobs.append((fn, args))

    def shutdown(self, wait=True, cancel_futures=False):
        pass


@pytest.fixture
def held_queue():
    executor = _HeldExecutor()
    queue = MaskQueue(deliver=lambda fn: fn(), executor_factory=lambda: executor)
    mask_queue.install(queue)
    yield queue
    mask_queue.install(None)


def test_enable_installs_one_queue_and_keeps_it():
    assert mask_queue.installed() is None
    try:
        queue = viewer_masks.enable()
        assert mask_queue.installed() is queue and viewer_masks.enable() is queue
    finally:
        mask_queue.install(None)


def test_speculate_queues_each_name_per_texture_side_anchor_first_and_once(held_queue, monkeypatch):
    asked = []
    monkeypatch.setattr(asset_source, "terrain_mask_candidates", lambda name: asked.append(name) or ())
    names = viewer_masks.layer_mask_names([1, 1, 2])
    assert len(names) == len(set(names)) >= 1
    sizes = list(dict.fromkeys(asset_source.terrain_texture_size(px) for px in (192, 96)))
    assert viewer_masks.speculate(names, [192, 96]) == len(names) * len(sizes)
    running = [held_queue._running.key] if held_queue._running else []
    assert running + [r.key for r in held_queue._queue] == [(n, s) for s in sizes for n in names]
    assert len(asked) == len(names) * len(sizes)
    assert viewer_masks.speculate(names, [96, 192]) == 0 and len(asked) == len(names) * len(sizes), \
        "a repeated seed resolved candidates or queued twice"


def test_speculate_without_a_queue_does_nothing(monkeypatch):
    monkeypatch.setattr(asset_source, "terrain_mask_candidates", lambda name: pytest.fail("resolved without a queue"))
    assert viewer_masks.speculate(["a.png"], [192]) == 0


def test_post_to_gui_runs_on_the_next_event_loop_turn():
    from PyQt5.QtWidgets import QApplication

    from descape import margin_warm

    import conftest

    conftest.ensure_qapp()
    ran = []
    margin_warm.post_to_gui(lambda: ran.append(1))
    assert not ran, "delivered inline: a worker's result would run on the worker"
    QApplication.processEvents()
    assert ran == [1]


def test_post_to_gui_first_called_from_a_worker_still_runs_on_the_gui_thread(monkeypatch):
    # The app's first post can be the mask worker's: a bridge it created would deliver nothing, ever.
    import threading
    import time

    from PyQt5.QtWidgets import QApplication

    from descape import margin_warm

    import conftest

    conftest.ensure_qapp()
    monkeypatch.setattr(margin_warm, "_bridge", None)
    ran = []
    worker = threading.Thread(target=margin_warm.post_to_gui, args=(lambda: ran.append(threading.current_thread()),))
    worker.start()
    worker.join()
    deadline = time.monotonic() + 2.0
    while not ran and time.monotonic() < deadline:
        QApplication.processEvents()
    assert ran == [threading.main_thread()]


@pytest.mark.test_map
@pytest.mark.parametrize("blended", [True, False])
def test_the_viewer_seeds_the_layer_masks_its_document_uses_only_while_blending(held_queue, monkeypatch, blended):
    from testkit.viewer_family import set_viewer_global

    import conftest

    monkeypatch.setattr(asset_source, "terrain_mask_candidates", lambda name: ())
    window = conftest.stepped_window(conftest.TEST_MAP_PATH)
    try:
        if not window._layers.terrain_textures:
            pytest.skip("terrain textures are off in this install")
        set_viewer_global(monkeypatch, "blend_effective", lambda layers: blended)
        mm = window.scenario.map_manager
        layered = [1, 2]  # without an install's blend table each names the fallback mask
        for tid in layered:
            next(t for t in mm.terrain if t.terrain_id != tid).layer = tid
        held_queue.reset()
        held_queue._queue.clear()
        held_queue._running = None
        window._texture_ids_key = None
        tile_px = window._cache.mip_tile_px(0)
        window._prefetch_textures([tile_px])
        size = asset_source.terrain_texture_size(tile_px)
        used = {t.layer for t in mm.terrain if t.layer >= 0}
        assert set(layered) <= used
        want = {(name, size) for name in viewer_masks.layer_mask_names(used)} if blended else set()
        got = {r.key for r in held_queue._queue} | ({held_queue._running.key} if held_queue._running else set())
        assert got == want
    finally:
        window.edit_history.mark_saved()
        window.close()
