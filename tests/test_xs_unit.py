"""descape/xs_unit.py: assembling a scenario's XS into one unit, DEscape's own
Script Call rules, and mapping xs-check's reports back to the bodies."""

from __future__ import annotations

import pytest

from descape import xs_check, xs_text, xs_unit
from descape.xs_unit import Gathered, Source


def _body(text: str, trigger: int = 0, entry: int = 0, kind: str = "effect") -> Source:
    return Source(kind, f"T{trigger} {kind} {entry}", text, trigger, entry)


def _gathered(*sources: Source, **kwargs) -> Gathered:
    return Gathered(tuple(sources), **kwargs)


def _has_build() -> bool:
    try:
        xs_check._bundled()
    except xs_check.Unavailable:
        return False
    return True


live = pytest.mark.skipif(not _has_build(), reason="xs-check has no build for this platform")


# --- xs_text.code_mask ----------------------------------------------------------------------


def test_code_mask_blanks_comments_and_strings_keeping_offsets():
    text = 'int a = 1; // f(\r\nstring s = "g(";/* h( */ x'
    mask = xs_text.code_mask(text)
    assert len(mask) == len(text) and mask.count("\r\n") == 1
    assert "f(" not in mask and "g(" not in mask and "h(" not in mask and mask.endswith(" x")
    assert '"g("' in xs_text.code_mask(text, strings=False)


# --- bare_call / defined_functions ----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("main();", ("main", "")),
        ("main()", ("main", "")),
        ("  main ( ) ;\r", ("main", "")),
        ("main", ("main", "")),
        ("spawnWave(3, 4);", ("spawnWave", "3, 4")),
        ('say("a;b");  // note', ("say", '"a;b"')),
        ("void main() {}", None),
        ("main(); other();", None),
    ],
)
def test_bare_call(text, expected):
    assert xs_unit.bare_call(text) == expected


def test_defined_functions_skip_comments_and_strings_and_read_mutable():
    text = '// void ghost() {}\nmutable void a() {}\nint b(int x) { string s = "void c() {"; return (x); }\n/* bool d() */'
    assert xs_unit.defined_functions(text) == [("a", True), ("b", False)]


# --- assemble / locate ----------------------------------------------------------------------


@pytest.mark.parametrize("newline", ["\r", "\n", "\r\n"])
def test_assemble_and_locate_over_line_endings(newline):
    first = _body(newline.join(["void a() {", "}"]))
    second = _body("\ufeff" + newline.join(["void b() {", "  int x = 1;", "}"]), entry=1)
    text, line_map = xs_unit.assemble([first, second])
    assert text == "void a() {\n}\nvoid b() {\n  int x = 1;\n}"
    assert xs_unit.locate(line_map, 2) == (first, 2)
    assert xs_unit.locate(line_map, 4) == (second, 2)
    assert xs_unit.locate(line_map, 6) is None


def test_unit_order_file_first_and_bare_calls_left_out():
    call = _body("main();", 0, 0)
    body = _body("void main() {}", 1, 0)
    embedded = Source(xs_unit.KIND_EMBEDDED, "Embedded script", "void e() {}")
    file = Source(xs_unit.KIND_FILE, "Script file x.xs", "void f() {}")
    assert xs_unit.unit_sources(_gathered(call, body, embedded, file)) == [file, body]
    assert xs_unit.unit_sources(_gathered(call, body, embedded)) == [embedded, body]


# --- native rules ---------------------------------------------------------------------------


def test_native_parameterised_bare_call_is_a_warning():
    (row,) = xs_unit.native_findings(_gathered(_body("void spawnWave(int n) {}"), _body("spawnWave(3);", 1)))
    assert row.severity == "warning" and "with arguments" in row.message and row.source.trigger_index == 1


def test_native_call_to_an_undefined_name():
    gathered = _gathered(_body("nowhere();"))
    (row,) = xs_unit.native_findings(gathered)
    assert row.severity == "warning"
    (row,) = xs_unit.native_findings(_gathered(_body("nowhere();"), script_named=True))
    assert row.severity == "info" and "named script file" in row.message
    assert xs_unit.native_findings(_gathered(_body("void here() {}"), _body("here();", 1))) == []


def test_native_duplicate_across_bodies_names_both_and_mutable_override_is_exempt():
    first, second = _body("void a() {}"), _body("void a() {}", 1)
    (row,) = xs_unit.native_findings(_gathered(first, second))
    assert row.source is second and first.label in row.message
    assert xs_unit.native_findings(_gathered(_body("mutable void a() {}"), _body("void a() {}", 1))) == []


# --- lint() with the linter faked -----------------------------------------------------------


@pytest.fixture
def fake_lint(monkeypatch):
    """xs_check.run replaced: `answers` maps a text to its reports, else ()."""
    calls: list[str] = []
    answers: dict[str, tuple] = {}

    def run(text, include_dirs=()):
        calls.append(text)
        for needle, reports in answers.items():
            if needle in text:
                return reports
        return ()

    monkeypatch.setattr(xs_check, "run", run)
    return answers, calls


def _report(kind, line, message, level="error", path=xs_check.UNIT):
    return xs_check.Report(level, kind, path, line, 1, message)


def test_lint_maps_a_report_to_its_body_line(fake_lint):
    answers, _ = fake_lint
    first, second = _body("void a() {\r}"), _body("void b() {\r  int x = q;\r}", 1)
    answers["q;"] = (_report("NameError", 4, "Name q is not defined"),)
    (row,) = xs_unit.lint(_gathered(first, second), dirs=()).rows
    assert (row.source, row.line, row.severity) == (second, 2, "warning")
    assert row.message.startswith("xs-check error NameError: Name q is not defined")


def test_lint_drops_the_already_defined_report_the_native_rule_covers(fake_lint):
    answers, _ = fake_lint
    answers["void a"] = (_report("NameError", 2, "Name a is already defined"),)
    assert xs_unit.lint(_gathered(_body("void a() {}"), _body("void a() {}", 1)), dirs=()).rows == ()


def test_lint_included_file_report_has_no_source(fake_lint):
    answers, _ = fake_lint
    answers["void a"] = (_report("TypeError", 3, "Expected type int", path="/x/lib.xs"),)
    (row,) = xs_unit.lint(_gathered(_body("void a() {}")), dirs=()).rows
    assert row.source is None and row.path == "/x/lib.xs"


def test_lint_info_cases(fake_lint):
    answers, _ = fake_lint
    later = _body("void a() { b(); }")
    answers["void a"] = (_report("NameError", 1, "Name b is not defined"),)
    (row,) = xs_unit.lint(_gathered(later, _body("void b() {}", 1)), dirs=()).rows
    assert row.severity == "info" and "later script" in row.message
    (row,) = xs_unit.lint(_gathered(later, script_named=True, file_unread="not found"), dirs=()).rows
    assert row.severity == "info" and "script file" in row.message
    answers["void a"] = (_report("UnresolvedInclude", 1, "Failed to resolve"), _report("NameError", 1, "Name b is not defined"))
    rows = xs_unit.lint(_gathered(later), dirs=()).rows
    assert [r.severity for r in rows] == ["info", "info"] and "include" in rows[1].message


def test_lint_places_a_syntax_error_and_leaves_the_rest_unchecked(fake_lint):
    answers, calls = fake_lint
    broken, fine, other = _body("void a() {\r  int x = 1;\r"), _body("void b() {}", 1), _body("void c() { q(); }", 2)
    answers["int x = 1;\n\nvoid b"] = (_report("ParseError", 5, "found } expected ..."),)
    answers["int x = 1;\n"] = (_report("ParseError", 3, "found end of input"), _report("NameError", 1, "Name z is not defined"))
    answers["q()"] = (_report("NameError", 1, "Name q is not defined"),)
    result = xs_unit.lint(_gathered(broken, fine, other), dirs=())
    (row,) = result.rows
    assert (row.source, row.line) == (broken, 3) and "ParseError" in row.message
    assert result.unchecked == ((fine, xs_unit.NOT_CHECKED), (other, xs_unit.NOT_CHECKED))
    assert len(calls) == 4


def test_lint_of_nothing_runs_nothing(fake_lint):
    _, calls = fake_lint
    assert xs_unit.lint(_gathered(_body("main();")), dirs=()) == xs_unit.LintResult()
    assert calls == []


@live
def test_lint_live_missing_brace_in_the_first_of_three():
    broken, fine, other = _body("void a() {\r  int x = 1;\r"), _body("void b() {}", 1), _body("void c() {}", 2)
    result = xs_unit.lint(_gathered(broken, fine, other), dirs=())
    assert [r.source for r in result.rows] == [broken]
    assert [s for s, _ in result.unchecked] == [fine, other]


@pytest.mark.parametrize("brk", ["\v", "\f", "\x85", "\u2028", "\u2029"])
def test_assemble_keeps_lines_where_xs_check_would_break_them(brk):
    first, second = _body(f'void a() {{\r  string s = "x{brk}y";\r}}'), _body("void b() {\r  q;\r}", 1)
    text, line_map = xs_unit.assemble([first, second])
    assert brk not in text
    assert xs_unit.locate(line_map, 5) == (second, 2)


def test_lint_never_drops_a_report_it_cannot_place(fake_lint):
    answers, _ = fake_lint
    answers["void a"] = (_report("NameError", 99, "Name q is not defined"),)
    (row,) = xs_unit.lint(_gathered(_body("void a() {}")), dirs=()).rows
    assert row.source is None and row.path == xs_check.UNIT and row.line == 99


def test_a_bom_ahead_of_a_bare_call_is_still_a_bare_call():
    assert xs_unit.bare_call(xs_text.BOM + "main();") == ("main", "")
    assert xs_unit.unit_sources(_gathered(_body(xs_text.BOM + "main();"))) == []


def test_native_undefined_call_wording_when_the_named_file_was_not_read():
    (row,) = xs_unit.native_findings(_gathered(_body("nowhere();"), script_named=True, file_unread="script file x.xs was not found"))
    assert row.severity == "info" and "was not read" in row.message
    (row,) = xs_unit.native_findings(_gathered(_body("nowhere();"), script_named=True))
    assert "which may define it" not in row.message and "named script file" in row.message


@live
def test_lint_live_line_after_a_nel_in_an_earlier_body():
    first = _body('void a() {\r  string s = "x\x85y";\r}')
    second = _body("void b() {\r  undefinedThing();\r}", 1)
    (row,) = xs_unit.lint(_gathered(first, second), dirs=()).rows
    assert (row.source, row.line) == (second, 2)
