"""Map Analysis's Script Call rules and xs-check checks (map_analysis_xs)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from descape import map_analysis, xs_check, xs_unit
from descape.content_roots import KIND_INSTALL, ContentRoot
from descape.scenario_io import load_map_and_units, parse_triggers

TRIGGERS_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "triggers_120x120.aoe2scenario"
native = map_analysis.check_script_calls
lint = map_analysis.check_xs_lint


def _has_build() -> bool:
    try:
        xs_check._bundled()
    except xs_check.Unavailable:
        return False
    return True


live = pytest.mark.skipif(not _has_build(), reason="xs-check has no build for this platform")


def _loaded_with(*bodies: str):
    """The triggers fixture plus one new trigger per body, each a Script Call effect; (loaded, first new index)."""
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    manager = parse_triggers(loaded)
    first = len(manager.triggers)
    for k, body in enumerate(bodies):
        manager.add_trigger(f"xs {k}").new_effect.script_call(message=body)
    return loaded, first


def _set_script_name(loaded, name: str) -> None:
    loaded._scenario.sections["Map"].retriever_map["script_name"].data = name


@pytest.fixture
def install(monkeypatch, tmp_path):
    """One install content root under tmp_path, its xs folder created."""
    root = tmp_path / "install"
    folder = root / "resources" / "_common" / "xs"
    folder.mkdir(parents=True)
    monkeypatch.setattr(xs_unit, "_roots", lambda: [ContentRoot(KIND_INSTALL, "Install", root)])
    return folder


def test_the_untouched_fixture_is_clean():
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    assert native(loaded).is_clean and lint(loaded).is_clean


@live
def test_an_undefined_name_is_one_warning_on_its_entry_and_line():
    loaded, first = _loaded_with("void a() {}", "void b() {\r  int x = q;\r}")
    (finding,) = lint(loaded).findings
    assert (finding.severity, finding.trigger_index, finding.trigger_entry) == ("warning", first + 1, ("effect", 0))
    assert ", line 2, column 11: xs-check error NameError: Name q is not defined" in finding.message


def test_a_parameterised_bare_call_warns():
    loaded, first = _loaded_with("void spawnWave(int n) {}", "spawnWave(3);")
    (finding,) = native(loaded).findings
    assert finding.severity == "warning" and finding.trigger_index == first + 1 and "with arguments" in finding.message


@live
def test_a_duplicate_across_two_triggers_is_one_native_row_and_no_lint_row():
    loaded, first = _loaded_with("void a() {}", "void a() {}")
    (finding,) = native(loaded).findings
    assert finding.trigger_index == first + 1 and "also defines" in finding.message
    assert lint(loaded).is_clean


def test_unparsed_triggers_are_unavailable(monkeypatch):
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    monkeypatch.setattr(xs_unit, "parse_triggers", lambda _loaded: None)
    assert native(loaded).unavailable and lint(loaded).unavailable


def test_a_missing_linter_is_unavailable_never_clean(monkeypatch):
    loaded, _ = _loaded_with("void a() {}")
    monkeypatch.setattr(sys, "platform", "darwin")
    result = lint(loaded)
    assert result.unavailable == "xs-check has no build for this system" and not result.is_clean
    assert result.label == "XS script errors (xs-check)"


@live
def test_a_named_script_is_linted_first_and_a_body_may_call_into_it(install):
    (install / "lib.xs").write_text("void fromFile() {}\nvoid broken() { int x = q; }\n")
    loaded, _ = _loaded_with("void a() { fromFile(); }")
    _set_script_name(loaded, "lib")
    (finding,) = lint(loaded).findings
    assert finding.message.startswith("Script file lib.xs (Install,") and "line 2" in finding.message
    assert finding.trigger_index is None


@live
def test_a_named_script_not_found_turns_not_defined_into_info_and_keeps_the_rows(install):
    loaded, _ = _loaded_with("void a() { fromFile(); }")
    _set_script_name(loaded, "absent")
    result = lint(loaded)
    (finding,) = result.findings
    assert finding.severity == "info" and "not defined" in finding.message
    assert "absent.xs was not found" in result.unavailable
    (call,) = native(_loaded_with("fromFile();")[0]).findings
    assert call.severity == "warning"


@live
def test_a_syntax_error_in_one_body_leaves_the_rest_unchecked():
    loaded, first = _loaded_with("void a() {\r  int x = 1;\r", "void b() {}", "void c() {}")
    result = lint(loaded)
    (finding,) = result.findings
    assert finding.trigger_index == first and "ParseError" in finding.message
    assert result.unavailable == "2 scripts not checked, because another has a syntax error"


def test_the_checks_are_registered_after_the_non_ascii_one():
    names = [name for name, _ in map_analysis.CHECKS]
    assert names[names.index("xs_non_ascii") + 1 : names.index("xs_non_ascii") + 3] == ["xs_script_calls", "xs_lint"]


def test_analyze_passes_the_pending_script_name(install):
    (install / "lib.xs").write_text("void fromFile() {}\n")
    loaded, _ = _loaded_with("fromFile();")
    report = map_analysis.analyze(loaded, script_name="lib")
    (result,) = [r for r in report.results if r.label == "Script Call bodies the game will not run"]
    assert result.is_clean
