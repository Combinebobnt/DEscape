"""Holds automatic full (gen-2) gc collections off while the idle-time warms
run, and does the deferred collection on its own event-loop turn once all
warming has stopped (maintainer plan 2026-09-29, warm gc hold).

A full collection walks every object built since the load-time gc.freeze()
(viewer._freeze_loaded_document), which by then includes the warms' own sprite
layers, grids and packs: 25-55 ms that otherwise lands inside one warm tick,
after the tick budget had already been met. The stroke solves the same problem
with gc.disable() (map_view._pause_gc_for_stroke); this module does it for the
warm drivers, bounded, with two differences:

- Only gen 2 is held, by raising threshold2 (gc.set_threshold). Gen-0/1 keep
  freeing young cycles, so memory stays bounded over a multi-second hold, and
  the stroke's gc.isenabled() bookkeeping is never touched.
- release() is gc.collect() THEN the restore, when a full collection came due
  during the hold. Restoring first would leave count2 over the threshold, so
  the next gen-1 collection would promote to a full one inside whatever
  handler runs next. When none came due it only restores.

A hold ends at the first of the idle collect (QUIET_MS after every registered
driver has gone quiet, no mouse button is held and navigation input has been
quiet for INPUT_QUIET_S) or an overdue collect, which each warm tick runs as its
only work once a hold is older than HOLD_MAX_S and input is quiet, or older than
HOLD_HARD_MAX_S regardless.

Navigation input with no mouse button held (wheel, held-key pan) calls
note_input(), which engages a hold too (TASK-031.81): at the finest level a
roll starts no warm, so without it the idle collect, or CPython's own gen-2
trigger, lands between two wheel events.

A GUI edit transaction (paste, Undo/Redo, a panel commit, ...) runs inside
editing(), which holds gen 2 for its length (TASK-610): CPython's own full
collection otherwise lands inside the handler, 27-72 ms on a paste/undo/redo
of a 240x240 map. Its exit stamps the completion time and arms the idle
collect, which waits INPUT_QUIET_S after the last edit like navigation input.

Qt-lazy like level_warm._IdleTimerDriver: nothing here needs a QApplication
until a hold is engaged. engage() is called from _schedule() after its
no-QApplication early return, from an active driver's overdue tick, from
note_input() after the same early return, and from
viewer._freeze_loaded_document() only while one of the viewer's warms is active,
which needs a shown window. So headless run_to_completion() never holds.

paused() is the module's other tool: gc fully off for one block, then the
caller's state back. Like the stroke it touches only gc.isenabled(), never the
thresholds, so it composes with a hold. A load runs under it, and so does each
Qt app-wide broadcast (viewer_dialogs.apply_theme() and apply_ui_font()).
"""

from __future__ import annotations

import contextlib
import functools
import gc
import time
import weakref

from descape import debug_log, perf_trace

# Idle time after the last warm drains before the deferred collect. PROVISIONAL,
# tuned in the in-app pass like level_warm.BUDGET_MS.
QUIET_MS = 300
# A hold older than this is collected by the next warm tick once input is quiet. PROVISIONAL.
HOLD_MAX_S = 5.0
# Navigation input defers the collect until this long after the last input (TASK-031.81).
# PROVISIONAL: above the bench's ~0.9-1.5 s notch cadence.
INPUT_QUIET_S = 2.0
# The overdue collect's memory safety net: past this a hold collects even mid-input. PROVISIONAL.
HOLD_HARD_MAX_S = 180.0
# threshold2 while held: count2 never reaches it (C int range).
HELD_THRESHOLD2 = 1 << 30

# Module attributes so tests can drive them deterministically.
_now = time.perf_counter
_collect = gc.collect
_count = gc.get_count

_saved: tuple[int, int, int] | None = None
_since: float | None = None
_last_input: float | None = None
_drivers: weakref.WeakSet = weakref.WeakSet()
_timer = None
# The edit scope (editing()): nesting depth, completion stamp of the last outer exit, reset epoch.
_edit_depth = 0
_last_edit: float | None = None
_epoch = 0


def register(driver) -> None:
    """Adds a warm driver (anything with is_active) the idle fire waits on."""
    _drivers.add(driver)


def is_engaged() -> bool:
    return _saved is not None


def _edit_pending() -> bool:
    return _edit_depth > 0 or _last_edit is not None


def _hold() -> None:
    global _saved, _since
    if _saved is None:
        _saved = gc.get_threshold()
        _since = _now()
        gc.set_threshold(_saved[0], _saved[1], HELD_THRESHOLD2)


def engage() -> None:
    """Holds gen 2 off. Idempotent: only the first call saves the threshold
    tuple and stamps the start; every call stops a pending idle collect,
    except while an edit scope or its release is pending (that timer's
    deadline is kept, so repeated edits cannot starve the hard bound)."""
    _hold()
    if not _edit_pending():
        _stop_idle_timer()


def idle_soon() -> None:
    """A driver drained or was cancelled: arms the idle collect for QUIET_MS
    from now, if a hold is engaged. An edit's already armed timer is left
    running rather than restarted."""
    global _timer
    if _saved is None:
        return
    from PyQt5.QtWidgets import QApplication

    if QApplication.instance() is None:
        return
    if _timer is None:
        from PyQt5.QtCore import QTimer

        _timer = QTimer()
        _timer.setSingleShot(True)
        _timer.setInterval(QUIET_MS)
        _timer.timeout.connect(_on_idle)
    if _edit_pending() and _timer.isActive():
        return
    _timer.start()


def held(cm_factory):
    """editing() around a context-manager factory (stacked above @contextmanager),
    where a decorator on the generator function would only cover its creation."""

    @functools.wraps(cm_factory)
    @contextlib.contextmanager
    def wrapper(*args, **kwargs):
        with editing(), cm_factory(*args, **kwargs) as value:
            yield value

    return wrapper


def _edit_supported() -> bool:
    """threshold2 semantics checked on standard CPython 3.11-3.13 only; 3.14.0-3.14.4 ignored threshold2."""
    import sys
    import sysconfig

    return (3, 11) <= sys.version_info[:2] <= (3, 13) and not sysconfig.get_config_var("Py_GIL_DISABLED")


@contextlib.contextmanager
def editing():
    """One GUI edit transaction (planning, mutation, history, refresh and the
    synchronous build/install): gen 2 held for its length, and the idle
    collect armed to run once edits and input have been quiet for
    INPUT_QUIET_S after the outer exit. Nested scopes share the hold. Neither
    entry nor exit collects; the idle fire and a warm's overdue() refuse
    while a scope is open, even past HOLD_HARD_MAX_S. A no-op without a
    QApplication (batch scripts, workers) or on an unverified collector.
    Also a decorator. A reset() inside the scope (a document boundary) makes
    its exit stale: the exit then touches nothing."""
    global _edit_depth, _last_edit
    from PyQt5.QtWidgets import QApplication

    if QApplication.instance() is None or not _edit_supported():
        yield
        return
    epoch = _epoch
    _edit_depth += 1
    _hold()
    try:
        yield
    finally:
        if epoch == _epoch:
            _edit_depth -= 1
            if _edit_depth == 0:
                _last_edit = _now()
                idle_soon()


def note_input() -> None:
    """Navigation input with no mouse button held (a wheel event, a held-key
    pan tick): engages a hold and defers its idle collect until input has been
    quiet for INPUT_QUIET_S. A no-op without a QApplication, as idle_soon()."""
    global _last_input
    from PyQt5.QtWidgets import QApplication

    if QApplication.instance() is None:
        return
    _last_input = _now()
    if _saved is None:
        engage()  # stops the timer, so arm after it
    if _timer is None or not _timer.isActive():
        idle_soon()


def _input_recent() -> bool:
    recent = _last_input is not None and _now() - _last_input < INPUT_QUIET_S
    return recent or (_last_edit is not None and _now() - _last_edit < INPUT_QUIET_S)


def _on_idle() -> None:
    """The idle fire: re-arms while any driver is active, a mouse button is
    held (a stroke or drag), navigation input or an edit is recent, else
    collects and restores. Never collects inside an edit scope (a nested
    event loop) or a gc.disable() pause, even past the hard bound."""
    from PyQt5.QtWidgets import QApplication

    if _saved is None:
        return
    if QApplication.mouseButtons() or _edit_depth > 0 or not gc.isenabled():
        idle_soon()
        return
    busy = _input_recent() or any(driver.is_active for driver in list(_drivers))
    if _now() - _since > HOLD_HARD_MAX_S:
        # An input-only hold has no warm tick to check overdue(); resume as _overdue_collect does.
        release("overdue")
        if busy:
            engage()
            idle_soon()
        return
    if busy:
        idle_soon()
        return
    release()


def overdue() -> bool:
    """True once a hold has lasted longer than HOLD_MAX_S and input is quiet,
    or longer than HOLD_HARD_MAX_S whatever the input. Never inside an edit
    scope or a gc.disable() pause: the next tick after it unwinds pays."""
    if _saved is None or _edit_depth > 0 or not gc.isenabled():
        return False
    held = _now() - _since
    return held > HOLD_MAX_S and (not _input_recent() or held > HOLD_HARD_MAX_S)


def release(reason: str = "idle") -> None:
    """The deferred collection, then the saved threshold back. No-op when not
    engaged. Collects only if a full collection came due during the hold
    (count2 past the saved threshold2): otherwise CPython would not have run
    one, and a forced collect every time warming stops is 30-90 ms of gc it
    never paid (2026-09-30 stress log: 51 in 2 minutes)."""
    global _saved, _since, _last_input, _last_edit
    _last_input = None
    _last_edit = None
    if _saved is None:
        return
    held = _now() - _since
    due = _count()[2] > _saved[2]
    t0 = _now()
    freed = None
    if due:
        with perf_trace.phase("gc_release"):
            freed = _collect()
    ms = (_now() - t0) * 1000
    gc.set_threshold(*_saved)
    _saved, _since = None, None
    _stop_idle_timer()
    if due:
        # Freed tells a long walk over live objects from garbage (TASK-031.18).
        freed_text = "?" if freed is None else str(freed)
        debug_log.log(f"warm gc: {reason} collect {ms:.1f} ms, freed {freed_text}, held {held:.1f} s")
    else:
        debug_log.log(f"warm gc: {reason} release, no full collection due, held {held:.1f} s")


def reset(keep_edit: bool = False) -> None:
    """Restores the saved threshold without collecting and stops the idle
    timer: document lifetime boundaries (load, close) and tests. An open
    edit scope's exit goes stale; a scope entered after is a fresh outer one.

    `keep_edit` is for a boundary inside one document (the first trigger
    parse, which an edit's own preflight can reach): an open scope keeps its
    depth and epoch, and reengage_edit() after the boundary holds again for
    the rest of it, which the scope's own exit then releases."""
    global _saved, _since, _last_input, _last_edit, _edit_depth, _epoch
    if _saved is not None:
        gc.set_threshold(*_saved)
    _saved, _since, _last_input = None, None, None
    if not (keep_edit and _edit_depth > 0):
        _last_edit = None
        _edit_depth = 0
        _epoch += 1
    _stop_idle_timer()


def reengage_edit() -> None:
    """After a reset(keep_edit=True) boundary: an edit scope still open holds gen 2 again."""
    if _edit_depth > 0:
        _hold()


def _stop_idle_timer() -> None:
    if _timer is not None:
        _timer.stop()


@contextlib.contextmanager
def paused():
    """GC off for the block, then back to whatever the caller had: never an
    unconditional enable, since a stroke may be holding it off. Also a
    decorator. Two uses:

    - A load. The parse allocates objects that live as long as the document,
      so the ~1000 collections it would otherwise run (25-35% of the parse,
      measured on a 240x240 map) free almost nothing.
    - A Qt app-wide broadcast (QApplication.setStyle/setPalette/setFont),
      which sends each widget in a snapshot of allWidgets() a change event.
      A collection inside a Python changeEvent can finalize an unreachable
      widget in a reference cycle, and sip deletes its C++ object while the
      snapshot still points at it, so Qt's next event segfaults (TASK-379)."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
