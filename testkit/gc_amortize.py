"""Keeps full collections from costing a test suite more than its tests do.

Every scenario load runs `_freeze_loaded_document()`: one full collection,
then `gc.freeze()`. In a long-lived test worker that collection walks every
object the worker holds (pytest's collected items, other tests' tables), so
it took 333 ms in-suite against 70 ms alone, and full collections were ~40%
of the quick suite's summed time.

- The session baseline is frozen once after collection (`freeze_baseline()`):
  every worker collects the whole suite, ~770k objects that live all
  session, and a full collection over them cost 258 ms against ~0 frozen.
- `install()` sets every viewer-family module's `gc` (`descape.viewer_file`,
  `descape.viewer`, ...) to a stand-in whose `collect()`, `freeze()` and
  `unfreeze()` do nothing, so a load, a close and the first trigger parse
  neither collect nor drop the baseline, while their own bodies (timing,
  gc_hold) still run. A test marked `real_gc_freeze` gets the real calls,
  looked up on `gc` at call time, so a test's spy on `gc.freeze` sees them.
  `gc` itself is never patched.
- `after_test()`, from `tests/conftest.py`'s `pytest_runtest_protocol`
  wrapper (after pytest drops the test's fixture values, which would
  otherwise be frozen alive), runs one collection every `COLLECT_EVERY`
  tests: it pumps Qt's events under a throwaway `CONFIG_PATH` (PyQt's slot
  proxies hold a reaped window until events run), collects, then freezes, so each collection walks only what the last
  `COLLECT_EVERY` tests left. Every `FULL_EVERY`th step, and the first one
  after a `real_gc_freeze` test (whose real unfreeze may have dropped the
  baseline), unfreezes first, which frees cyclic garbage frozen while it
  was alive (a window a wide fixture held, then reaped). A stray real
  `gc.unfreeze()` elsewhere only makes the next collection slow.
- `drop_data_mod_caches()` drops every `game_dataset.cache()` entry kept for
  a data mod. Each data-mod test keys its own tables by its `tmp_path`
  install, so they would otherwise pile up for the rest of the worker.
"""

from __future__ import annotations

import gc
import sys

COLLECT_EVERY = 25
FULL_EVERY = 20  # periodic steps: one full unfreeze-and-collect per 500 tests

_state = {"real": False, "tests": 0, "steps": 0, "full_next": False}


class _StandInGc:
    """Every viewer-family module's `gc`: collect, freeze and unfreeze are no-ops unless the test is real_gc_freeze."""

    @staticmethod
    def collect(generation: int = 2) -> int:
        return gc.collect(generation) if _state["real"] else 0

    @staticmethod
    def freeze() -> None:
        return gc.freeze() if _state["real"] else None

    @staticmethod
    def unfreeze() -> None:
        return gc.unfreeze() if _state["real"] else None

    def __getattr__(self, name):
        return getattr(gc, name)


_SHIM = _StandInGc()


def install() -> bool:
    """Sets the stand-in `gc` once `descape.viewer_file` is imported. True once installed.
    Lazy, since the family's import pulls PyQt into the worker."""
    if sys.modules.get("descape.viewer_file") is None:
        return False
    if _state.get("installed"):
        return True
    from testkit.viewer_family import VIEWER

    for module in VIEWER.binders("gc"):
        module.gc = _SHIM
    _state["installed"] = True
    return True


def freeze_baseline() -> None:
    """After collection: one collection, then freeze what is left for the session."""
    gc.collect()
    gc.freeze()


def begin_test(real_gc_freeze: bool, gui: bool) -> None:
    """Before a test's setup: install, importing the viewer first for a gui test (its fixtures
    may load before anything else imports it), and choose the real or stubbed gc calls."""
    if gui:
        import descape.viewer_file  # noqa: F401
    install()
    _state["real"] = real_gc_freeze
    if real_gc_freeze:
        _state["full_next"] = True


def _flush_deferred_deletes() -> None:
    """A full event pump (DeferredDelete alone leaves the reaped window alive), under a
    throwaway CONFIG_PATH: the test's settings isolation is already undone, and a due
    timer or queued signal must not write the developer's config.yaml."""
    core = sys.modules.get("PyQt5.QtCore")
    if core is None or core.QCoreApplication.instance() is None:
        return
    import tempfile
    from pathlib import Path

    from descape import asset_source, settings

    if "config" not in _state:
        _state["config"] = Path(tempfile.mkdtemp(prefix="gc-amortize-")) / "config.yaml"
    saved = settings.CONFIG_PATH, asset_source.CONFIG_PATH
    settings.CONFIG_PATH = asset_source.CONFIG_PATH = _state["config"]
    try:
        core.QCoreApplication.processEvents()
        core.QCoreApplication.sendPostedEvents(None, core.QEvent.DeferredDelete)
    finally:
        settings.CONFIG_PATH, asset_source.CONFIG_PATH = saved


def periodic_step() -> bool:
    """Flush, collect, freeze; unfreezing first on a full step. True when it was a full step."""
    _state["steps"] += 1
    full = _state["full_next"] or _state["steps"] % FULL_EVERY == 0
    _state["full_next"] = False
    _flush_deferred_deletes()
    if full:
        gc.unfreeze()
    gc.collect()
    gc.freeze()
    return full


def after_test() -> bool:
    """After a test's teardown: drop data-mod tables, and every COLLECT_EVERY tests collect. True when it collected."""
    drop_data_mod_caches()
    _state["real"] = False
    _state["tests"] += 1
    if _state["tests"] % COLLECT_EVERY:
        return False
    periodic_step()
    return True


def drop_data_mod_caches() -> int:
    """Deletes every `game_dataset.cache()` entry keyed by a data mod; returns how many."""
    game_dataset = sys.modules.get("descape.game_dataset")
    if game_dataset is None:
        return 0
    dropped = 0
    for per_dataset in game_dataset._caches:
        for key in [key for key in per_dataset if isinstance(key, tuple)]:
            del per_dataset[key]
            dropped += 1
    return dropped
