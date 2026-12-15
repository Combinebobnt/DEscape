"""Map Analysis's XS checks: non-ASCII characters in XS text, DEscape's own
Script Call rules, and xs-check's reports (descape/xs_check.py).

Qt-free, like descape/map_analysis.py, whose CHECKS registry lists these.
The sources and the unit come from descape/xs_unit.py.

tools/census_xs_usage.py over ~/games and examples/ (2026-12-14, xs-check
0.2.30): 309 files, 286 loadable, 22 with Script Call bodies (32 effects, 2
conditions), 2 naming a script file, both found and read. The Script Call
rules fire on 0. xs-check reports 0 errors and 8 NumDownCast warnings (INFO)
in 7 files, and was unavailable for 0, so a WARNING from either check on a
body is not noise. xs-check's error kinds were never each tried in
AoE2:DE, so a row quotes xs-check and claims nothing about the game; nor
was a bare call with arguments, which the UGC guide documents as failing
silently.

Non-ASCII characters in XS text: AoE2:DE failed on a UTF-8 character in a
string literal of a named script file (2026-12-11); a Script Call body, an
embedded script, a comment and a lone Windows-1252 byte were never tried.
tools/census_xs_usage.py over 287 local campaign and workshop files (2026-12-14,
a later and larger set than docs/XS_SCRIPTING.md's 230-file counts): 264
loadable, 21 with Script Call bodies (31 effects, 2 conditions, 4029
characters), 2 naming a script file, none embedding one, and 0 non-ASCII
characters in any body, code or comment.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import PurePath

from descape import xs_check, xs_text, xs_unit
from descape.map_analysis_types import CheckResult, Finding, _capped
from descape.scenario_io import LoadedScenario

_FAILED = "AoE2:DE's XS parser failed on one in a script file, where no script then ran"
_FAILS = "AoE2:DE's XS parser fails on one, and the script does not run"
_COMMENT = "untested in AoE2:DE, whose XS parser failed on one in a string"
_LONE_BYTE = "untested in AoE2:DE, whose XS parser failed on a UTF-8 character"


def _nav(source: xs_unit.Source | None) -> dict:
    if source is None or not source.is_body:
        return {}
    return {"trigger_index": source.trigger_index, "trigger_entry": source.trigger_entry}


def _xs_findings(where: str, text, tail: str, *, utf8: bool = True, **nav) -> list[Finding]:
    """One finding per class of xs_text.non_ascii() hit, plus a BOM row."""
    findings = []
    if xs_text.has_bom(text):
        findings.append(Finding(f"{where} starts with a byte-order mark: untested in AoE2:DE", "info", **nav))
    for hit in xs_text.non_ascii(text):
        if hit.in_comment:
            message, severity = f"has a non-ASCII character inside a comment, {xs_text.describe(hit)}: {_COMMENT}", "info"
        elif utf8:
            message, severity = f"has a non-ASCII character, {xs_text.describe(hit)}: {tail}", "warning"
        else:
            message, severity = f"has a non-ASCII character, {xs_text.describe(hit)}: {_LONE_BYTE}", "info"
        findings.append(Finding(f"{where} {message}", severity, **nav))
    return findings


def check_xs_non_ascii(loaded: LoadedScenario, script_name: str | None = None) -> CheckResult:
    """A non-ASCII character in XS text: Script Call effect bodies and
    condition functions, the embedded script, and the named script file when
    a content root holds it (include targets are not followed). WARNING in
    code or a string, INFO in a comment, in a script file that is not UTF-8
    (a lone Windows-1252 byte), or for a byte-order mark: those are untested
    in game. `script_name` is the name as edited ("" a pending clear), None
    the file's own."""
    label = "Non-ASCII characters in XS scripts"
    gathered = xs_unit.sources(loaded, script_name)
    findings: list[Finding] = []
    for source in gathered.sources:
        tail = _FAILS if source.kind == xs_unit.KIND_FILE else _FAILED
        findings += _xs_findings(source.label, source.text, tail, utf8=source.utf8, **_nav(source))
    if gathered.file_too_large:
        findings.append(Finding(f"{gathered.file_too_large} is too large to check (over 1 MiB)", "info"))
    missing = gathered.file_unread if gathered.file_missing else ""
    findings.sort(key=lambda f: f.severity != "warning")
    return replace(_capped(label, findings), unavailable="; ".join(filter(None, (gathered.unavailable, missing))))


def row_text(row: xs_unit.Row) -> str:
    """`<source>, line L, column C: <message>`, the included file's name for a row with no source."""
    if row.source is not None:
        where = row.source.label
    else:
        where = "The joined scripts" if row.path == xs_check.UNIT else f"Included file {PurePath(row.path).name}"
    if row.line is None:
        return f"{where} {row.message}"
    return f"{where}, line {row.line}, column {row.column}: {row.message}"


def _finished(label: str, rows, unavailable: str) -> CheckResult:
    findings = [Finding(row_text(row), row.severity, **_nav(row.source)) for row in rows]
    findings.sort(key=lambda f: f.severity != "warning")
    return replace(_capped(label, findings), unavailable=unavailable)


def check_script_calls(loaded: LoadedScenario, script_name: str | None = None) -> CheckResult:
    """DEscape's own Script Call rules, no linter needed: a bare call with
    arguments, a bare call to a name nothing here defines, and a function
    name two sources define."""
    gathered = xs_unit.sources(loaded, script_name)
    return _finished("Script Call bodies the game will not run", xs_unit.native_findings(gathered), gathered.unavailable)


def check_xs_lint(loaded: LoadedScenario, script_name: str | None = None) -> CheckResult:
    """xs-check's reports on the unit the game compiles. Unavailable, never
    clean, without the linter, with the triggers unread, for a named script
    file not read, and for sources behind another's syntax error; the rows
    found still show."""
    gathered = xs_unit.sources(loaded, script_name)
    label = xs_check.label()
    try:
        result = xs_unit.lint(gathered)
    except xs_check.Unavailable as exc:
        return CheckResult(label, unavailable=str(exc))
    reasons = [gathered.unavailable, gathered.file_unread]
    if result.unchecked:
        count = len(result.unchecked)
        reasons.append(f"{count} script{'s' if count != 1 else ''} not checked, because another has a syntax error")
    return _finished(label, result.rows, "; ".join(filter(None, reasons)))


def check_entry(loaded: LoadedScenario, trigger_index: int, kind: str, entry_index: int, script_name: str | None = None) -> str:
    """Check Script's result for one Script Call body: its own rows from both
    checks, linted as part of the whole unit, and a count of rows elsewhere."""
    gathered = xs_unit.sources(loaded, script_name)

    def mine(source) -> bool:
        return source is not None and (source.trigger_index, source.kind, source.entry_index) == (trigger_index, kind, entry_index)

    def line_text(row: xs_unit.Row) -> str:
        if row.line is None:
            return row.message[:1].upper() + row.message[1:]
        return f"Line {row.line}, column {row.column}: {row.message}"

    rows = xs_unit.native_findings(gathered)
    notes = []
    try:
        result = xs_unit.lint(gathered)
    except xs_check.Unavailable as exc:
        notes.append(f"xs-check is unavailable: {exc}")
    else:
        rows += result.rows
        if any(mine(source) for source, _ in result.unchecked):
            notes.append("Not checked by xs-check: another script has a syntax error")
    if gathered.file_unread:
        notes.append(gathered.file_unread[:1].upper() + gathered.file_unread[1:])
    own = [line_text(row) for row in rows if mine(row.source)]
    elsewhere = sum(1 for row in rows if not mine(row.source))
    lines = own or ["No problems found by DEscape's own Script Call rules" if notes else "No problems found in this script"]
    lines += notes
    if elsewhere:
        lines.append(f"{elsewhere} more in other scripts: Tools > Map Analysis")
    return "\n".join(lines)
