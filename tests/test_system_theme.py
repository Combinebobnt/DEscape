"""The System theme (GH #189): OS light/dark detection, the watcher that
follows it, and the Appearance tab and theme file around it."""

from __future__ import annotations

import subprocess
import time

import pytest

pytest.importorskip("PyQt5.QtCore")

from descape import settings, system_theme, theme_file, themes
from descape.system_theme import detect  # the real one: conftest fakes the module attribute

import conftest


class _Runner:
    """Fake subprocess.run: `answers` maps a tool's basename to (exit code, stdout) or an exception."""

    def __init__(self, answers: dict) -> None:
        self.answers = answers
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        answer = self.answers[argv[0].rsplit("/", 1)[-1]]
        if isinstance(answer, BaseException):
            raise answer
        code, stdout = answer
        return subprocess.CompletedProcess(argv, code, stdout, "")

    def tools(self) -> list[str]:
        return [argv[0].rsplit("/", 1)[-1] for argv, _kw in self.calls]


def _which(*present: str):
    return lambda tool: f"/usr/bin/{tool}" if tool in present else None


def _linux(answers: dict, environ: dict | None = None, **kwargs):
    run = _Runner(answers)
    result = detect(
        "linux", environ or {}, run=run, which=_which(*answers), frozen=False, dead_tools=set(), **kwargs
    )
    return result, run


class _WinReg:
    HKEY_CURRENT_USER = object()

    def __init__(self, value) -> None:
        self.value = value

    def OpenKey(self, _root, _path):
        if self.value is None:
            raise FileNotFoundError
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def QueryValueEx(self, _key, _name):
        return self.value, 4


def test_resolve_preset_and_labels() -> None:
    assert themes.resolve_preset("system", "dark") == "editor_dark_wood_red"
    assert themes.resolve_preset("system", "light") == "editor_parchment_red"
    assert themes.resolve_preset("system", None) == "editor_parchment_red"
    assert themes.resolve_preset("dim", "dark") == "dim"
    assert set(themes.SYSTEM_PRESETS.values()) <= set(themes.PRESETS)
    assert themes.SYSTEM_THEME not in themes.PRESETS
    assert themes.THEME_DEFAULT == themes.SYSTEM_THEME
    assert themes.theme_label("system") == "System"
    assert themes.theme_label("dim") == themes.preset_label("dim")


@pytest.mark.parametrize(("value", "expected"), [(0, "dark"), (1, "light"), (None, "light")])
def test_windows_reads_apps_use_light_theme(value, expected) -> None:
    scheme, source = detect("win32", {}, winreg_module=_WinReg(value), dead_tools=set())
    assert scheme == expected
    assert source.startswith("registry")


@pytest.mark.parametrize(("answer", "expected"), [((0, "Dark\n"), "dark"), ((1, ""), "light")])
def test_macos_reads_apple_interface_style(answer, expected) -> None:
    run = _Runner({"defaults": answer})
    scheme, _source = detect("darwin", {}, run=run, which=_which("defaults"), frozen=False, dead_tools=set())
    assert scheme == expected
    assert run.calls[0][0][1:] == ["read", "-g", "AppleInterfaceStyle"]


@pytest.mark.parametrize(("gtk_theme", "expected"), [("Adwaita:dark", "dark"), ("Yaru-Dark", "dark"), ("Adwaita", "light")])
def test_gtk_theme_env_answers_first(gtk_theme, expected) -> None:
    (scheme, source), run = _linux({"gdbus": (0, "(<<uint32 1>>,)")}, {"GTK_THEME": gtk_theme})
    assert scheme == expected
    assert "GTK_THEME" in source
    assert run.calls == []


@pytest.mark.parametrize(
    ("answers", "expected", "tools"),
    [
        ({"gdbus": (0, "(<<uint32 1>>,)\n"), "busctl": (0, "v v u 2\n")}, "dark", ["gdbus"]),
        ({"busctl": (0, "v v u 2\n")}, "light", ["busctl"]),
        ({"gdbus": (0, "(<<uint32 0>>,)\n"), "gsettings": (0, "'Yaru-dark'\n")}, "dark", ["gdbus", "gsettings"]),
        ({"gdbus": (1, ""), "gsettings": (0, "'Yaru-red'\n")}, "light", ["gdbus", "gsettings"]),
        ({}, None, []),
    ],
)
def test_linux_tiers_portal_then_gsettings(answers, expected, tools) -> None:
    (scheme, source), run = _linux(answers)
    assert scheme == expected
    assert run.tools() == tools
    if expected is None:
        assert source == "no answer"
    gdbus = next((argv for argv, _kw in run.calls if argv[0].endswith("gdbus")), None)
    if gdbus is not None:
        assert "org.freedesktop.portal.Settings.Read" in gdbus
        assert gdbus[-2:] == ["org.freedesktop.appearance", "color-scheme"]


@pytest.mark.parametrize(
    ("desktop", "schema"),
    [
        ("MATE", "org.mate.interface"),
        ("X-Cinnamon", "org.cinnamon.desktop.interface"),
        ("ubuntu:GNOME", "org.gnome.desktop.interface"),
        ("", "org.gnome.desktop.interface"),
    ],
)
def test_gsettings_schema_follows_the_desktop(desktop, schema) -> None:
    (scheme, source), run = _linux({"gsettings": (0, "'BlackMATE-dark'\n")}, {"XDG_CURRENT_DESKTOP": desktop})
    assert scheme == "dark"
    assert run.calls[0][0][1:] == ["get", schema, "gtk-theme"]
    assert schema in source


def test_skip_portal_goes_straight_to_gsettings() -> None:
    (_scheme, _source), run = _linux({"gdbus": (0, "(<<uint32 1>>,)"), "gsettings": (0, "'Yaru'")}, skip_portal=True)
    assert run.tools() == ["gsettings"]


def test_a_hung_portal_is_one_dead_tier_and_busctl_is_not_asked() -> None:
    dead: set[str] = set()
    run = _Runner({"gdbus": subprocess.TimeoutExpired("gdbus", 1), "busctl": (0, "v v u 1"), "gsettings": (0, "'Yaru'")})
    which = _which("gdbus", "busctl", "gsettings")
    for _ in range(2):
        assert detect("linux", {}, run=run, which=which, frozen=False, dead_tools=dead)[0] == "light"
    assert run.tools() == ["gdbus", "gsettings", "gsettings"]
    gdbus_argv, gdbus_kwargs = run.calls[0]
    assert int(gdbus_argv[gdbus_argv.index("--timeout") + 1]) > gdbus_kwargs["timeout"]


def test_a_tool_that_times_out_is_not_asked_again() -> None:
    dead: set[str] = set()
    run = _Runner({"gsettings": subprocess.TimeoutExpired("gsettings", 1)})
    for _ in range(2):
        assert detect("linux", {}, run=run, which=_which("gsettings"), frozen=False, dead_tools=dead)[0] is None
    assert run.tools() == ["gsettings"]
    assert dead == {"gsettings"}


def test_a_frozen_build_gives_the_tools_the_original_library_path() -> None:
    run = _Runner({"gsettings": (0, "'Yaru'")})
    env = {"LD_LIBRARY_PATH": "/bundle", "LD_LIBRARY_PATH_ORIG": "/usr/lib"}
    detect("linux", env, run=run, which=_which("gsettings"), frozen=True, dead_tools=set())
    assert run.calls[0][1]["env"]["LD_LIBRARY_PATH"] == "/usr/lib"


@pytest.mark.parametrize(("stdout", "value"), [("(<<uint32 1>>,)", 1), ("v v u 2", 2), ("(<uint32 0>,)", 0), ("garbage", None)])
def test_portal_reply_parser(stdout, value) -> None:
    assert system_theme.portal_scheme_value(stdout) == value


# --- the watcher ---------------------------------------------------------------


@pytest.fixture
def qt_app():
    if not conftest.PYQT5_AVAILABLE:
        pytest.skip("PyQt5 not importable")
    with conftest.restoring_app_theme() as app:
        yield app


def _pump(until, seconds: float = 5.0) -> None:
    from PyQt5.QtWidgets import QApplication

    deadline = time.monotonic() + seconds
    while not until() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.mark.gui
def test_the_watcher_emits_only_on_change_and_reruns_on_activation(qt_app, system_theme_fake) -> None:
    from PyQt5.QtCore import Qt

    watcher = system_theme.SystemThemeWatcher(platform="win32")
    seen: list[str] = []
    watcher.scheme_changed.connect(seen.append)
    watcher.start()
    assert system_theme_fake.calls == 0  # the first detect is deferred
    _pump(lambda: system_theme_fake.calls == 1)
    assert seen == []  # light, as it started
    system_theme_fake.result = ("dark", "fake")
    watcher._on_app_state(Qt.ApplicationActive)
    watcher.poll()
    assert seen == ["dark"] and watcher.current() == "dark"
    watcher.stop()
    system_theme_fake.result = ("light", "fake")
    watcher._on_app_state(Qt.ApplicationActive)
    assert system_theme_fake.calls == 3 and seen == ["dark"]


@pytest.mark.gui
def test_a_primed_watcher_skips_its_first_detect(qt_app, system_theme_fake) -> None:
    watcher = system_theme.SystemThemeWatcher(platform="win32")
    watcher.prime(("dark", "startup"))
    watcher.start()
    assert system_theme_fake.calls == 0
    assert (watcher.current(), watcher.source()) == ("dark", "startup")


@pytest.mark.gui
def test_a_poll_during_a_threaded_detect_reruns_once_after_it(qt_app, system_theme_fake) -> None:
    watcher = system_theme.SystemThemeWatcher(platform="linux")
    seen: list[str] = []
    watcher.scheme_changed.connect(seen.append)
    system_theme_fake.result = ("dark", "fake")
    watcher.start()
    watcher.poll()
    watcher.poll()
    _pump(lambda: system_theme_fake.calls >= 2 and not watcher._in_flight)
    assert system_theme_fake.calls == 2
    assert seen == ["dark"]
    watcher.stop()


@pytest.mark.gui
@pytest.mark.parametrize(
    ("portal_line", "skipped"),
    [
        ("Linux: no usable xdg-desktop-portal FileChooser (gdbus timed out after 3 s), keeping Qt's file dialog", True),
        ("Linux: no usable xdg-desktop-portal FileChooser (no portal FileChooser on the session bus (gdbus exit code 1)), x", False),
        ("Linux: using platform theme xdgdesktopportal (desktop file dialogs)", False),
        (None, False),
    ],
)
def test_startup_detect_skips_only_a_portal_that_just_timed_out(qt_app, monkeypatch, portal_line, skipped) -> None:
    from descape import viewer_dialogs

    asked = []
    monkeypatch.setattr(system_theme, "detect", lambda **kw: asked.append(kw) or ("dark", "fake"))
    viewer_dialogs.detect_system_theme_at_startup(portal_line)
    assert asked[0]["skip_portal"] is skipped
    assert asked[0]["dead_tools"] == set() and asked[0]["dead_tools"] is not system_theme._dead_tools
    assert system_theme.watcher().current() == "dark"
    assert viewer_dialogs.current_preset() == themes.SYSTEM_PRESETS["dark"]
    settings.set_theme("dim")
    asked.clear()
    viewer_dialogs.detect_system_theme_at_startup(portal_line)
    assert asked == []
    assert viewer_dialogs.current_preset() == "dim"


# --- Settings > Appearance -------------------------------------------------------


@pytest.fixture
def dialog(qt_app):
    dialog, window = conftest.dialog_and_window()
    yield dialog
    dialog.close()
    conftest.close_window(window)


def _choose(dialog, theme_id: str) -> None:
    dialog.theme_combo.setCurrentIndex(dialog.theme_combo.findData(theme_id))


def _window_color(app) -> str:
    from PyQt5.QtGui import QPalette

    return app.palette().color(QPalette.Active, QPalette.Window).name()


@pytest.mark.gui
def test_system_in_the_appearance_tab_follows_the_os_live(qt_app, dialog) -> None:
    from PyQt5.QtGui import QPalette

    _choose(dialog, "dim")
    assert dialog.theme_colors_group.isEnabled()
    assert not system_theme.watcher().is_running()
    _choose(dialog, "system")
    assert settings.get_theme() == "system"
    assert system_theme.watcher().is_running()
    light, dark = (themes.PRESETS[themes.SYSTEM_PRESETS[s]][1] for s in ("light", "dark"))
    assert _window_color(qt_app) == light["window"]
    assert not dialog.theme_colors_group.isEnabled()
    assert not dialog.system_theme_hint.isHidden()

    system_theme.watcher()._set(("dark", "portal color-scheme 1"))
    assert _window_color(qt_app) == dark["window"]
    assert "dark (portal color-scheme 1)" in dialog.system_theme_hint.text()
    assert themes.preset_label(themes.SYSTEM_PRESETS["dark"]) in dialog.system_theme_hint.text()
    button = qt_app.palette("QPushButton").color(QPalette.Active, QPalette.Button).name()
    assert dialog._theme_swatches["button"].toolTip() == button
    assert dialog._theme_swatches["window"].toolTip() == dark["window"]

    _choose(dialog, "solarized_light")
    assert dialog.theme_colors_group.isEnabled()
    assert dialog.system_theme_hint.isHidden()
    assert not system_theme.watcher().is_running()


@pytest.mark.gui
def test_the_hint_shows_a_new_source_when_light_dark_did_not_change(qt_app, dialog, system_theme_fake) -> None:
    _choose(dialog, "dim")
    _choose(dialog, "system")
    system_theme.watcher()._set(("light", "gtk-theme 'Yaru-red' (org.mate.interface)"))
    assert "light (gtk-theme 'Yaru-red' (org.mate.interface))" in dialog.system_theme_hint.text()


@pytest.mark.gui
def test_importing_a_system_theme_file_starts_the_watcher(qt_app, dialog, tmp_path) -> None:
    _choose(dialog, "dim")
    path = tmp_path / f"sys{theme_file.FILE_SUFFIX}"
    path.write_text("format: descape-theme\nversion: 1\ntheme: {preset: system, colors: {window: '#101010'}}\n")
    plan = theme_file.parse_theme_file(path)
    assert plan.problems == ["theme.colors: ignored with the System theme"]
    assert plan.values["theme"] == {"preset": "system", "colors": {}}
    dialog._apply_imported_appearance(plan.values)
    assert settings.get_theme() == "system"
    assert system_theme.watcher().is_running()
    assert dialog.theme_combo.currentData() == "system"


def test_a_system_theme_file_round_trips_with_no_colours(tmp_path) -> None:
    settings.set_theme("system")
    exported = theme_file.build_document()
    assert exported["theme"] == {"preset": "system", "colors": {}}
    out = tmp_path / f"s{theme_file.FILE_SUFFIX}"
    theme_file.write_theme_file(out, exported)
    plan = theme_file.parse_theme_file(out)
    assert plan.problems == []
    assert plan.values["theme"] == {"preset": "system", "colors": {}}
