"""descape/xs_check.py: parsing xs-check's output, finding and preparing the
binary, and the failure modes that must read as unavailable, never clean."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from descape import xs_check

FIXTURES = Path(__file__).parent / "fixtures" / "xs_check"
PRINTED = "/work/xs/unit.xs"


def _recorded(name: str) -> str:
    return (FIXTURES / f"{name}.txt").read_text(encoding="utf-8")


def _has_build() -> bool:
    try:
        xs_check._bundled()
    except xs_check.Unavailable:
        return False
    return True


live = pytest.mark.skipif(not _has_build(), reason="xs-check has no build for this platform")


# --- parse() over recorded v0.2.30 output ---------------------------------------------------


@pytest.mark.parametrize(
    ("name", "level", "kind", "line", "column", "message"),
    [
        ("name", "error", "NameError", 2, 11, "Name b is not defined"),
        ("type", "error", "TypeError", 1, 20, "Expected type int but found string"),
        ("warn", "warning", "NumDownCast", 1, 35, "Possible loss of precision due to downcast from a float to an int"),
        ("dup", "error", "NameError", 2, 6, "Name a is already defined; Help: Only mutable functions may be overridden"),
        ("include", "error", "UnresolvedInclude", 1, 1, 'Failed to resolve included file "nothere.xs"'),
    ],
)
def test_parse_reads_one_report(name, level, kind, line, column, message):
    assert xs_check.parse(_recorded(name)) == (xs_check.Report(level, kind, PRINTED, line, column, message),)


def test_parse_reads_an_unnumbered_parse_error():
    (report,) = xs_check.parse(_recorded("parse"))
    assert (report.level, report.kind, report.line, report.column) == ("error", "ParseError", 4, 11)
    assert report.message.startswith("found } expected")


def test_parse_reads_two_reports_in_order():
    reports = xs_check.parse(_recorded("two"))
    assert [(r.line, r.message) for r in reports] == [(1, "Name q is not defined"), (2, "Name r is not defined")]


@pytest.mark.parametrize("name", ["clean", "read_failed"])
def test_parse_raises_on_output_with_no_report(name):
    with pytest.raises(ValueError):
        xs_check.parse(_recorded(name))


def test_parse_raises_on_garbage():
    with pytest.raises(ValueError):
        xs_check.parse("segmentation fault\n")
    with pytest.raises(ValueError):
        xs_check.parse("Error: NameError\nno location here\n")


# --- binary() -------------------------------------------------------------------------------


def test_env_override_is_used_as_is(tmp_path, monkeypatch):
    build = tmp_path / "my-xs-check"
    build.write_bytes(b"x")
    monkeypatch.setenv(xs_check.ENV_PATH, str(build))
    assert xs_check.binary() == build
    monkeypatch.setenv(xs_check.ENV_PATH, str(tmp_path / "missing"))
    with pytest.raises(xs_check.Unavailable, match=xs_check.ENV_PATH):
        xs_check.binary()


def test_unsupported_platform_is_unavailable(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(xs_check.Unavailable, match="no build for this system"):
        xs_check.binary()


def test_missing_bundled_file_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(xs_check, "_bundled", lambda: tmp_path / "gone" / "xs-check")
    with pytest.raises(xs_check.Unavailable, match="not installed"):
        xs_check.binary()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows runs the .exe in place")
def test_posix_copy_is_executable_and_reused(tmp_path, monkeypatch):
    source = tmp_path / "site" / "xs-check"
    source.parent.mkdir()
    source.write_bytes(b"\x7fELF fake")
    source.chmod(0o644)
    monkeypatch.setattr(xs_check, "_bundled", lambda: source)
    first = xs_check.binary()
    assert first.is_relative_to(xs_check.CACHE_ROOT) and first.read_bytes() == source.read_bytes()
    assert os.access(first, os.X_OK) and not os.access(source, os.X_OK)
    stamp = first.stat().st_mtime_ns
    xs_check._copied.clear()
    assert xs_check.binary() == first and first.stat().st_mtime_ns == stamp


@pytest.mark.skipif(sys.platform == "win32", reason="Windows runs the .exe in place")
def test_failed_copy_is_unavailable(tmp_path, monkeypatch):
    source = tmp_path / "xs-check"
    source.write_bytes(b"x")
    monkeypatch.setattr(xs_check, "_bundled", lambda: source)
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("")
    monkeypatch.setattr(xs_check, "CACHE_ROOT", blocker)
    with pytest.raises(xs_check.Unavailable, match="could not be prepared"):
        xs_check.binary()


# --- run() with subprocess faked ------------------------------------------------------------


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """Points binary() at a stand-in file and records each argv; set .result to what to return or raise."""
    build = tmp_path / "fake-xs-check"
    build.write_bytes(b"x")
    monkeypatch.setenv(xs_check.ENV_PATH, str(build))

    class Fake:
        argv: tuple[str, ...] = ()
        result: object = None

        def __call__(self, argv, **kwargs):
            self.argv = argv
            self.kwargs = kwargs
            if isinstance(self.result, BaseException):
                raise self.result
            return self.result(argv) if callable(self.result) else self.result

    fake = Fake()
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


def _done(code: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, stdout, stderr)


def test_run_argument_list(fake_run):
    fake_run.result = _done(0, "No errors found in file 'x'!\n")
    assert xs_check.run("void a() {}") == ()
    assert fake_run.argv[0].endswith("fake-xs-check") and fake_run.argv[1].endswith("unit.xs") and len(fake_run.argv) == 2
    assert fake_run.kwargs["timeout"] == xs_check.TIMEOUT
    xs_check.run("void a() {}", [Path("/a b"), Path("/c")])
    assert fake_run.argv[2:] == ["-I", str(Path("/a b")), str(Path("/c"))]
    assert "-w" not in fake_run.argv


def test_run_maps_the_unit_path_and_keeps_an_included_files(fake_run):
    fake_run.result = lambda argv: _done(2, _recorded("two").replace(PRINTED, argv[1], 1))
    first, second = xs_check.run("x")
    assert first.path == xs_check.UNIT and second.path == PRINTED


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (subprocess.TimeoutExpired(["x"], 10), "longer than"),
        (OSError("version `GLIBC_2.34' not found"), "GLIBC_2.34"),
        (_done(1, "Failed to open file 'x': No such file or directory\n"), "Failed to open file"),
        (_done(2, _recorded("read_failed")), "Failed to read path"),
        (_done(0, "something new\n"), "something new"),
        (_done(139), "exited with code 139"),
    ],
)
def test_run_failures_are_unavailable(fake_run, result, reason):
    fake_run.result = result
    with pytest.raises(xs_check.Unavailable, match=reason):
        xs_check.run("void a() {}")


def test_label_without_a_binary(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert xs_check.label() == "XS script errors (xs-check)"


# --- the real binary ------------------------------------------------------------------------


@live
def test_live_version_is_read():
    assert len(xs_check.version()) == 3
    assert xs_check.label().startswith("XS script errors (xs-check 0.")


@live
def test_live_clean_script():
    assert xs_check.run("void a() {\n}\n") == ()


@live
def test_live_warning_only_script_returns_its_warning():
    (report,) = xs_check.run("void c() { float f = 1.5; int i = f; }\n")
    assert (report.level, report.kind, report.path) == ("warning", "NumDownCast", xs_check.UNIT)


@live
def test_live_cr_only_text_reports_the_right_line():
    (report,) = xs_check.run("void a() {\r\r  int x = q;\r}\r")
    assert (report.kind, report.line) == ("NameError", 3)


@live
def test_live_include_dir(tmp_path):
    (tmp_path / "lib.xs").write_text("void q() {}\n")
    text = 'include "lib.xs";\nvoid a() { q(); }\n'
    assert "UnresolvedInclude" in [r.kind for r in xs_check.run(text)]
    assert xs_check.run(text, [tmp_path]) == ()


@live
def test_live_does_not_flag_a_utf8_letter_in_a_string():
    # Pins what the linter leaves to descape/xs_text.py: the game's parser fails on this.
    assert xs_check.run('void a() { string s = "café"; }\n') == ()


@pytest.mark.parametrize(
    "printed",
    [
        "\\\\?\\C:\\Users\\RUNNER~1\\AppData\\Local\\Temp\\{folder}\\unit.xs",  # Windows canonical: verbatim prefix
        "/private/resolved/{folder}/unit.xs",  # a symlinked temp root, resolved
    ],
)
def test_run_maps_the_unit_by_its_folder_whatever_path_form_is_printed(fake_run, printed):
    def answer(argv):
        folder = Path(argv[1]).parent.name
        return _done(2, _recorded("two").replace(PRINTED, printed.format(folder=folder), 1))

    fake_run.result = answer
    first, second = xs_check.run("x")
    assert first.path == xs_check.UNIT and second.path == PRINTED


def test_run_loader_failure_exit_127_is_unavailable(fake_run):
    fake_run.result = _done(127, "", "xs-check: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found\n")
    with pytest.raises(xs_check.Unavailable, match=r"GLIBC_2\.34"):
        xs_check.run("void a() {}")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows runs the .exe in place")
def test_posix_copy_with_the_right_size_but_wrong_bytes_is_redone(tmp_path, monkeypatch):
    source = tmp_path / "site" / "xs-check"
    source.parent.mkdir()
    source.write_bytes(b"\x7fELF good")
    monkeypatch.setattr(xs_check, "_bundled", lambda: source)
    monkeypatch.setattr(xs_check, "CACHE_ROOT", tmp_path / "cache")
    first = xs_check.binary()
    first.write_bytes(b"\x7fELF bad!")
    xs_check._copied.clear()
    assert xs_check.binary().read_bytes() == b"\x7fELF good"
    assert [p.name for p in first.parent.iterdir()] == ["xs-check"]


@live
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink")
def test_live_unit_reports_map_through_a_symlinked_temp_root(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "link"))
    (report,) = xs_check.run("void a() {\n  undefinedThing();\n}\n")
    assert report.path == xs_check.UNIT and report.line == 2
