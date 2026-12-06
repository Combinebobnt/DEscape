"""The OS light/dark setting, for the System theme (GH #189).

detect() is Qt-free and injectable: Windows reads the registry, macOS
`defaults`, Linux tries `GTK_THEME`, then the xdg-desktop-portal
`color-scheme` (gdbus, else busctl), then the GTK theme name through
`gsettings`, the first answer winning. A tool that is missing is skipped; one
that times out or fails to run is skipped for the rest of the session, so a
dead portal costs one timeout, not one per poll. The portal is one tier:
when gdbus times out on it, busctl is not asked either.

PyQt5 5.15 has no QStyleHints.colorScheme() and the code already reads the
portal with a subprocess (qt_platform), so there is no D-Bus signal here:
SystemThemeWatcher re-detects on a timer and whenever the app becomes active,
off the GUI thread except on Windows, where the registry read is instant.
"""

from __future__ import annotations

import itertools
import os
import re
import shutil
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor

from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import QApplication

from descape import qt_platform

# Startup asks with this per tool, so a hung portal stalls the first frame by at most this.
STARTUP_TIMEOUT_S = 1
POLL_TIMEOUT_S = 3
POLL_INTERVAL_MS = {"win32": 2000}
DEFAULT_POLL_INTERVAL_MS = 15000
# Tests switch the poll timer off (conftest), so no test depends on the host's theme.
POLL_TIMER = True

_PORTAL_DEST = "org.freedesktop.portal.Desktop"
_PORTAL_PATH = "/org/freedesktop/portal/desktop"
_SETTINGS = "org.freedesktop.portal.Settings"
_APPEARANCE = ("org.freedesktop.appearance", "color-scheme")
_WIN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"

# Tools that timed out or failed to run, skipped from then on.
_dead_tools: set[str] = set()

Detection = tuple[str | None, str]


def _portal_queries(timeout: int) -> tuple[tuple[str, list[str]], ...]:
    # The tools' own D-Bus timeout is the longer one, so a hung portal is a TimeoutExpired, never exit 1.
    timeout += 2
    return (
        (
            "gdbus",
            ["call", "--session", "--timeout", str(timeout), "--dest", _PORTAL_DEST, "--object-path",
             _PORTAL_PATH, "--method", f"{_SETTINGS}.Read", *_APPEARANCE],
        ),
        ("busctl", ["--user", f"--timeout={timeout}", "call", _PORTAL_DEST, _PORTAL_PATH, _SETTINGS, "Read", "ss", *_APPEARANCE]),
    )


def portal_scheme_value(stdout: str) -> int | None:
    """The uint in gdbus's `(<<uint32 1>>,)` or busctl's `v v u 1`."""
    match = re.search(r"(?:\buint32\s+|\bu\s+)(\d+)", stdout.strip())
    return int(match.group(1)) if match else None


def gsettings_schema(environ: Mapping[str, str]) -> str:
    """The interface schema holding `gtk-theme` for this desktop."""
    desktops = [part.strip().lower() for part in environ.get("XDG_CURRENT_DESKTOP", "").split(":")]
    if "mate" in desktops:
        return "org.mate.interface"
    if "x-cinnamon" in desktops or "cinnamon" in desktops:
        return "org.cinnamon.desktop.interface"
    return "org.gnome.desktop.interface"


def _name_scheme(name: str) -> str:
    return "dark" if "dark" in name.lower() else "light"


def detect(
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    *,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
    winreg_module=None,
    frozen: bool = bool(getattr(sys, "frozen", False)),
    skip_portal: bool = False,
    timeout: int = POLL_TIMEOUT_S,
    dead_tools: set[str] | None = None,
) -> Detection:
    """("dark" | "light" | None, source): None when nothing answered, which
    the caller treats as light. `source` is a short phrase for the debug log
    and the Appearance hint."""
    platform = sys.platform if platform is None else platform
    environ = os.environ if environ is None else environ
    dead = _dead_tools if dead_tools is None else dead_tools
    env = qt_platform.system_tool_env(environ, frozen)

    def call(tool: str, args: list[str], tier: str = "") -> subprocess.CompletedProcess | None:
        exe = None if tool in dead or tier in dead else which(tool)
        if exe is None:
            return None
        try:
            return run(
                [exe, *args], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            dead.add(tier or tool)
            return None
        except OSError:
            dead.add(tool)
            return None

    if platform == "win32":
        if winreg_module is None:
            import winreg as winreg_module
        try:
            with winreg_module.OpenKey(winreg_module.HKEY_CURRENT_USER, _WIN_KEY) as key:
                value, _kind = winreg_module.QueryValueEx(key, "AppsUseLightTheme")
        except OSError:
            return "light", "registry (no AppsUseLightTheme)"
        return ("dark" if value == 0 else "light"), "registry"
    if platform == "darwin":
        result = call("defaults", ["read", "-g", "AppleInterfaceStyle"])
        if result is None:
            return None, "no answer"
        dark = result.returncode == 0 and "dark" in (result.stdout or "").lower()
        return ("dark" if dark else "light"), "defaults AppleInterfaceStyle"
    gtk_theme = environ.get("GTK_THEME")
    if gtk_theme:
        return _name_scheme(gtk_theme), f"GTK_THEME {gtk_theme!r}"
    if not skip_portal:
        for tool, args in _portal_queries(timeout):
            result = call(tool, args, "portal")
            if result is None:
                continue
            value = portal_scheme_value(result.stdout or "") if result.returncode == 0 else None
            if value in (1, 2):
                return ("dark" if value == 1 else "light"), f"portal color-scheme {value}"
            break  # the portal answered "no preference" or is absent: the next tier decides
    schema = gsettings_schema(environ)
    result = call("gsettings", ["get", schema, "gtk-theme"])
    if result is not None and result.returncode == 0:
        name = (result.stdout or "").strip().strip("'\"")
        if name:
            return _name_scheme(name), f"gtk-theme {name!r} ({schema})"
    return None, "no answer"


class _Relay(QObject):
    """Carries a worker's answer to the GUI thread. The worker holds a token,
    never the watcher, so a watcher is never deleted off its own thread."""

    detected = pyqtSignal(object)


_relay: _Relay | None = None
_tokens = itertools.count(1)
_watchers: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()
_shut_down = False
_watcher: SystemThemeWatcher | None = None


def _gui_relay() -> _Relay:
    global _relay
    if _relay is None:
        _relay = _Relay()
        _relay.detected.connect(_deliver, Qt.QueuedConnection)
    return _relay


def _deliver(payload) -> None:
    token, result = payload
    found = _watchers.get(token)
    if found is not None:
        found._on_detected(result)


def _detect_pool() -> ThreadPoolExecutor | None:
    global _pool
    with _pool_lock:
        if _pool is None and not _shut_down:
            _pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="system-theme")
        return _pool


def shutdown_pool() -> None:
    """For app exit, beside catalog_thumbs.shutdown_thumb_pool(): no detect after it."""
    global _pool, _shut_down
    with _pool_lock:
        executor, _pool = _pool, None
        _shut_down = True
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)


def _post(relay: _Relay, token: int, future: Future) -> None:
    try:
        result = future.result()
    except Exception:  # noqa: BLE001 -- a failed detect is "no answer"
        result = (None, "no answer")
    relay.detected.emit((token, result))


class SystemThemeWatcher(QObject):
    """Follows the OS setting while running (the theme is System). Emits
    scheme_changed("dark" | "light") only when the answer changes, then
    detected() after every answer, for a widget that shows the source."""

    scheme_changed = pyqtSignal(str)
    detected = pyqtSignal()

    def __init__(self, platform: str | None = None) -> None:
        super().__init__()
        self._platform = sys.platform if platform is None else platform
        self._scheme = "light"
        self._source = "not checked yet"
        self._primed = False
        self._running = False
        self._in_flight = False
        self._rerun = False
        self._token = next(_tokens)
        _watchers[self._token] = self
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_INTERVAL_MS.get(self._platform, DEFAULT_POLL_INTERVAL_MS))
        self._timer.timeout.connect(self.poll)
        app = QApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(self._on_app_state)

    def current(self) -> str:
        return self._scheme

    def source(self) -> str:
        return self._source

    def is_running(self) -> bool:
        return self._running

    def prime(self, result: Detection) -> None:
        """Startup's synchronous answer: start() then skips its first detect."""
        self._set(result, emit=False)
        self._primed = True

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        if POLL_TIMER:
            self._timer.start()
        if not self._primed:
            # Deferred, so a Windows in-thread answer never re-enters the apply that started it.
            QTimer.singleShot(0, self.poll)
        self._primed = False

    def stop(self) -> None:
        self._running = False
        self._rerun = False
        self._timer.stop()

    def _on_app_state(self, state) -> None:
        if self._running and state == Qt.ApplicationActive:
            self.poll()

    def poll(self) -> None:
        """Re-detect now; one asked while a detect runs reruns once after it."""
        if not self._running:
            return
        if self._in_flight:
            self._rerun = True
            return
        if self._platform == "win32":
            self._set(detect(self._platform))
            return
        pool = _detect_pool()
        if pool is None:
            return
        self._in_flight = True
        relay, token = _gui_relay(), self._token
        future = pool.submit(detect, self._platform)
        future.add_done_callback(lambda f: _post(relay, token, f))

    def _on_detected(self, result: Detection) -> None:
        self._in_flight = False
        if self._running:
            self._set(result)
        if self._rerun:
            self._rerun = False
            self.poll()

    def _set(self, result: Detection, *, emit: bool = True) -> None:
        scheme, self._source = result
        scheme = "dark" if scheme == "dark" else "light"
        changed = scheme != self._scheme
        self._scheme = scheme
        if emit:
            if changed:
                self.scheme_changed.emit(scheme)
            self.detected.emit()


def watcher() -> SystemThemeWatcher:
    """The process's one watcher, created on first use."""
    global _watcher
    if _watcher is None:
        _watcher = SystemThemeWatcher()
    return _watcher
