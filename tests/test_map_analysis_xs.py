"""Map Analysis's non-ASCII-in-XS check (map_analysis_xs.check_xs_non_ascii)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from AoE2ScenarioParser.exceptions.asp_exceptions import UnsupportedAttributeError

from descape import content_roots, map_analysis, map_analysis_types, xs_unit
from descape.content_roots import ContentRoot
from descape.scenario_io import load_map_and_units, parse_triggers

TRIGGERS_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "triggers_120x120.aoe2scenario"
_STRING_HIT = 'void main() { xsChatData("XS loaded: essai_é"); }'
check = map_analysis.check_xs_non_ascii


def _new_trigger():
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    return loaded, parse_triggers(loaded).add_trigger("xs test")


def _set_script_name(loaded, name: str) -> None:
    loaded._scenario.sections["Map"].retriever_map["script_name"].data = name


@pytest.fixture
def roots(monkeypatch, tmp_path):
    """An install and two profiles under tmp_path, the only content roots;
    profile 2's mod-status.json is the newer, so it is the active one."""
    install, base = tmp_path / "install", tmp_path / "profile"
    for profile_id, mtime in (("1", 1_000_000_000), ("2", 2_000_000_000)):
        (base / profile_id / "mods").mkdir(parents=True)
        status = base / profile_id / "mods" / "mod-status.json"
        status.write_text("{}")
        os.utime(status, (mtime, mtime))
    found = [
        ContentRoot(content_roots.KIND_INSTALL, "Install", install),
        ContentRoot(content_roots.KIND_PROFILE, "Profile 1", base / "1", "1"),
        ContentRoot(content_roots.KIND_PROFILE, "Profile 2", base / "2", "2"),
    ]
    monkeypatch.setattr(xs_unit, "_roots", lambda: found)
    return {"install": install, "profile": base / "2", "other": base / "1"}


def _write_xs(root: Path, name: str, data: bytes) -> Path:
    folder = root / "resources" / "_common" / "xs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return folder / name


def test_the_untouched_fixture_is_clean() -> None:
    assert check(load_map_and_units(TRIGGERS_FIXTURE)).is_clean


def test_a_script_call_effect_hit_is_one_warning_that_reveals_its_entry() -> None:
    loaded, trigger = _new_trigger()
    trigger.new_effect.script_call(message=_STRING_HIT)
    (finding,) = check(loaded).findings
    assert (finding.severity, finding.trigger_index, finding.trigger_entry) == ("warning", 4, ("effect", 0))
    assert "'é' (U+00E9) at line 1, column 44" in finding.message
    assert "failed on one in a script file" in finding.message


def test_a_comment_hit_is_info_and_a_send_chat_is_never_read() -> None:
    loaded, trigger = _new_trigger()
    trigger.new_effect.send_chat(source_player=1, message="café")
    trigger.new_effect.script_call(message="void f() {} // café")
    (finding,) = check(loaded).findings
    assert (finding.severity, finding.trigger_entry) == ("info", ("effect", 1))
    assert "inside a comment" in finding.message


def test_a_script_call_condition_hit() -> None:
    loaded, trigger = _new_trigger()
    trigger.new_condition.script_call(xs_function='bool c() { return ("é" == ""); }')
    (finding,) = check(loaded).findings
    assert (finding.severity, finding.trigger_entry) == ("warning", ("condition", 0))


def test_an_entry_whose_xs_function_raises_is_clean(monkeypatch) -> None:
    """A pre-1.40 file has no xs_function: the library raises on read."""
    loaded, trigger = _new_trigger()
    condition = trigger.new_condition.script_call(xs_function="x")

    def raises(_self):
        raise UnsupportedAttributeError("xs_function")

    monkeypatch.setattr(type(condition), "xs_function", property(raises), raising=False)
    assert check(loaded).is_clean


def test_an_embedded_script_hit() -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    parse_triggers(loaded)
    loaded._scenario.sections["Files"].retriever_map["script_file_content"].data = _STRING_HIT
    (finding,) = check(loaded).findings
    assert finding.message.startswith("Embedded script has a non-ASCII character")
    assert finding.severity == "warning" and finding.trigger_index is None


def test_unparseable_triggers_are_unavailable_and_still_report_the_script_file(roots) -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    loaded.trigger_read_supported = False
    _set_script_name(loaded, "waves")
    _write_xs(roots["profile"], "Waves.xs", _STRING_HIT.encode())
    result = check(loaded)
    assert result.unavailable == map_analysis_types._TRIGGERS_UNAVAILABLE
    (finding,) = result.findings
    assert finding.severity == "warning" and "Script file Waves.xs (Profile 2," in finding.message
    assert "the script does not run" in finding.message


def test_the_profile_copy_is_read_ahead_of_the_install(roots) -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    _set_script_name(loaded, "waves")
    _write_xs(roots["install"], "waves.xs", _STRING_HIT.encode())
    _write_xs(roots["profile"], "waves.xs", b"void main() {}")
    assert check(loaded).is_clean
    _write_xs(roots["profile"], "waves.xs", _STRING_HIT.encode())
    (finding,) = check(loaded).findings
    assert "(Profile 2," in finding.message


def test_a_script_file_that_is_not_utf8_is_info_and_a_bom_is_its_own_row(roots) -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    _set_script_name(loaded, "waves")
    _write_xs(roots["profile"], "waves.xs", b's = "caf\xe9";')
    (finding,) = check(loaded).findings
    assert finding.severity == "info" and "failed on a UTF-8 character" in finding.message
    _write_xs(roots["profile"], "waves.xs", b"\xef\xbb\xbfvoid main() {}")
    (finding,) = check(loaded).findings
    assert finding.severity == "info" and "starts with a byte-order mark" in finding.message


def test_a_missing_script_file_is_unavailable_beside_a_trigger_finding(roots) -> None:
    loaded, trigger = _new_trigger()
    trigger.new_effect.script_call(message=_STRING_HIT)
    _set_script_name(loaded, "gone")
    result = check(loaded)
    assert result.unavailable == "script file gone.xs was not found in the game's xs folders, so it was not checked"
    assert len(result.findings) == 1


def test_the_active_profile_is_read_ahead_of_another_profile(roots) -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    _set_script_name(loaded, "waves")
    _write_xs(roots["other"], "waves.xs", _STRING_HIT.encode())
    _write_xs(roots["profile"], "waves.xs", _STRING_HIT.encode())
    (finding,) = check(loaded).findings
    assert "(Profile 2," in finding.message


def test_unparseable_triggers_and_a_missing_script_file_give_both_reasons(roots) -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    loaded.trigger_read_supported = False
    _set_script_name(loaded, "gone")
    result = check(loaded)
    assert result.unavailable == (
        f"{map_analysis_types._TRIGGERS_UNAVAILABLE}; script file gone.xs was not found in the game's xs folders, so it was not checked"
    )


def test_no_script_named_says_nothing_and_an_oversized_file_is_info(roots, monkeypatch) -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    assert check(loaded).is_clean
    _set_script_name(loaded, "big")
    _write_xs(roots["profile"], "big.xs", b"// " + b"x" * 64)
    monkeypatch.setattr(xs_unit, "_XS_FILE_CAP", 16)
    (finding,) = check(loaded).findings
    assert finding.severity == "info" and "too large to check" in finding.message


def test_the_edited_script_name_overrides_the_parsed_one(roots) -> None:
    loaded = load_map_and_units(TRIGGERS_FIXTURE)
    _set_script_name(loaded, "waves")
    _write_xs(roots["profile"], "waves.xs", _STRING_HIT.encode())
    assert check(loaded, script_name="").is_clean  # a pending clear does not fall back
    assert check(loaded, script_name="other").unavailable.startswith("script file other.xs was not found")
    result = next(r for r in map_analysis.analyze(loaded, script_name="").results if r.label == check(loaded).label)
    assert result.is_clean


def test_warnings_sort_ahead_of_info_under_the_cap(monkeypatch) -> None:
    monkeypatch.setattr(map_analysis_types, "MAX_FINDINGS_PER_CHECK", 1)
    loaded, trigger = _new_trigger()
    trigger.new_effect.script_call(message="// café")
    trigger.new_effect.script_call(message=_STRING_HIT)
    findings = check(loaded).findings
    assert [f.severity for f in findings] == ["warning", "warning"]
    assert findings[0].trigger_entry == ("effect", 1) and "more not listed" in findings[1].message
