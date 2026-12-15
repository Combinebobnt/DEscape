"""A scenario's XS text as the game compiles it, and the checks run over it.

Qt-free. Gathers every XS source a scenario holds (Script Call bodies, the
embedded script, the named script file), joins the ones that define
functions into one unit, the way AoE2:DE joins them into one script, and
lints that unit with xs-check (descape/xs_check.py), mapping each report back
to the body it sits in. Two rules the linter cannot see run here without it:
a bare Script Call with arguments, and a function name defined in two bodies.

The unit is the named script file when found, else the embedded script, then
every definition body in trigger list order, each trigger's conditions before
its effects (AoE2ScenarioParser's own order). A body that is only a call
(`name();`) is the trigger's call into the unit, not part of it: xs-check
rejects a call at top level. The order the game writes default0.xs in is not
measured.

A ParseError or LexerError ends an xs-check run and may sit far from its
cause, so then each source is linted on its own: a source that fails alone
gets its syntax error, and every other one is reported as not checked.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from descape import content_roots, debug_log, library_compat, trigger_geometry, xs_check, xs_text
from descape.map_analysis_triggers import _entries, _entry_label
from descape.map_analysis_types import Severity, _read, _trigger_label, triggers_unavailable
from descape.scenario_io import LoadedScenario, parse_triggers, xs_attachment

SCRIPT_CALL = {trigger_geometry.ENTRY_EFFECT: (55, "message"), trigger_geometry.ENTRY_CONDITION: (25, "xs_function")}
KIND_EMBEDDED = "embedded"
KIND_FILE = "file"
_XS_FILE_CAP = 1 << 20
_SYNTAX = frozenset({"ParseError", "LexerError"})
_TYPES = r"(?:int|bool|float|string|vector|void)"
_DEFINITION = re.compile(rf"(?:\b(mutable)\s+)?\b{_TYPES}\s+(\w+)\s*\(")
_BARE_CALL = re.compile(r"\s*(\w+)\s*(?:\(([^;]*)\))?\s*;?\s*", re.DOTALL)
_NOT_DEFINED = re.compile(r"\bName (\w+) is not defined")
_ALREADY = re.compile(r"\bName (\w+) is already defined")
_MISSING = " was not found in the game's xs folders, so it was not checked"
NOT_CHECKED = "another script has a syntax error, so this one was not checked"


@dataclass(frozen=True)
class Source:
    kind: str  # ENTRY_CONDITION, ENTRY_EFFECT, KIND_EMBEDDED or KIND_FILE
    label: str  # 'Trigger 2 "Setup": Script Call effect 1', "Embedded script", "Script file x.xs (...)"
    text: str
    trigger_index: int | None = None
    entry_index: int | None = None
    path: Path | None = None  # the script file
    utf8: bool = True  # False: a script file that is not UTF-8, read as Windows-1252 bytes

    @property
    def trigger_entry(self) -> tuple[str, int] | None:
        return None if self.trigger_index is None else (self.kind, self.entry_index)

    @property
    def is_body(self) -> bool:
        return self.trigger_index is not None


@dataclass(frozen=True)
class Gathered:
    sources: tuple[Source, ...]  # bodies in trigger order, then the embedded script, then the file
    unavailable: str = ""  # why the triggers were not read
    script_named: bool = False
    file_unread: str = ""  # why a named script file was not read, as a "... so it was not checked" reason
    file_too_large: str = ""  # an oversized file's label
    file_missing: bool = False  # named, and in no content root's xs folder


@dataclass(frozen=True)
class Row:
    source: Source | None  # None: a report inside an included file
    line: int | None  # within the source
    column: int | None
    message: str
    severity: Severity
    path: str = ""  # the included file, when source is None


@dataclass(frozen=True)
class LintResult:
    rows: tuple[Row, ...] = ()
    unchecked: tuple[tuple[Source, str], ...] = ()


def _roots() -> list:
    """content_roots.content_roots(), a seam so the test suite never reads this machine's profile."""
    return content_roots.content_roots()


def _script_roots(roots) -> list:
    """Where the game reads a named script: the active profile, the other
    profiles, the active profile's mods, other profiles' mods, then the install."""
    profiles = [r for r in roots if r.kind == content_roots.KIND_PROFILE]
    active = content_roots.active_profile_id(profiles[0].path.parent) if profiles else None

    def rank(root) -> int:
        if root.kind == content_roots.KIND_INSTALL:
            return 4
        mod = 0 if root.kind == content_roots.KIND_PROFILE else 2
        return mod + (0 if root.profile_id == active else 1)

    return sorted(roots, key=rank)


def _script_file(name: str) -> tuple[Source | None, str, str]:
    """(source, unread reason, too-large label) for the named script file."""
    stem = name.removesuffix(".xs")
    match = next(
        (
            (root, path)
            for root, path in content_roots.find_resources("xs", (".xs",), _script_roots(_roots()))
            if path.stem.casefold() == stem.casefold()
        ),
        None,
    )
    if match is None:
        return None, f"script file {stem}.xs{_MISSING}", ""
    root, path = match
    label = f"Script file {path.name} ({root.label}, {path.parent})"
    try:
        if path.stat().st_size > _XS_FILE_CAP:
            return None, f"script file {path.name} is over 1 MiB, so it was not checked", label
        data = path.read_bytes()
    except OSError as exc:
        debug_log.log(f"xs unit: cannot read {path} ({exc!r})", level=debug_log.WARNING)
        return None, f"script file {path.name} could not be read, so it was not checked", ""
    try:
        return Source(KIND_FILE, label, data.decode("utf-8"), path=path), "", ""
    except UnicodeDecodeError:
        return Source(KIND_FILE, label, data.decode("latin-1"), path=path, utf8=False), "", ""


def sources(loaded: LoadedScenario, script_name: str | None = None) -> Gathered:
    """Every XS source in the scenario. `script_name` is the name as edited ("" a
    pending clear), None the file's own. With the triggers unread, only the file."""
    found: list[Source] = []
    unavailable = ""
    manager = parse_triggers(loaded)
    if manager is None:
        unavailable = triggers_unavailable(loaded)
    else:
        vocabulary = None
        if library_compat.vocabulary_is_available(loaded.vocabulary_version):
            vocabulary = library_compat.load_vocabulary(loaded.vocabulary_version)
        for trigger_index, trigger in enumerate(manager.triggers):
            for kind, index, entry, type_id in _entries(trigger):
                script_type, field = SCRIPT_CALL[kind]
                if type_id != script_type or not (text := _read(entry, field)):
                    continue
                label = f"{_trigger_label(trigger)}: {_entry_label(trigger, kind, index, vocabulary)}"
                found.append(Source(kind, label, str(text), trigger_index, index))
        files = loaded._scenario.sections.get("Files")
        content = files.retriever_map.get("script_file_content") if files is not None else None
        if content is not None and content.data:
            data = content.data
            if isinstance(data, bytes):
                data = data.removeprefix(xs_text.BOM.encode())
            found.append(Source(KIND_EMBEDDED, "Embedded script", data.decode("latin-1") if isinstance(data, bytes) else data))
    name = script_name if script_name is not None else (xs_attachment(loaded)[0] or "")
    unread = too_large = ""
    if name:
        file_source, unread, too_large = _script_file(name)
        if file_source is not None:
            found.append(file_source)
    missing = bool(unread) and unread.endswith(_MISSING)
    return Gathered(tuple(found), unavailable, bool(name), unread, too_large, missing)


def unit_sources(gathered: Gathered) -> list[Source]:
    """The sources the unit holds, in unit order: the file, else the embedded script, then the definition bodies."""
    top = [s for s in gathered.sources if s.kind == KIND_FILE] or [s for s in gathered.sources if s.kind == KIND_EMBEDDED]
    bodies = [s for s in gathered.sources if s.is_body and _clean(s.text).strip() and bare_call(s.text) is None]
    return [s for s in top if _clean(s.text).strip()] + bodies


def bare_call(text: str) -> tuple[str, str] | None:
    """(name, arguments) for a body that is only a call: `name(args);`, `name();` or a lone `name`."""
    text = text.removeprefix(xs_text.BOM)
    match = _BARE_CALL.fullmatch(xs_text.code_mask(text))
    if match is None:
        return None
    args = "" if match.group(2) is None else xs_text.code_mask(text, strings=False)[match.start(2) : match.end(2)]
    return match.group(1), args.strip()


def defined_functions(text: str) -> list[tuple[str, bool]]:
    """(name, mutable) for each function definition, comments and strings ignored."""
    return [(m.group(2), bool(m.group(1))) for m in _DEFINITION.finditer(xs_text.code_mask(text))]


# xs-check also breaks lines on these; each is non-ASCII or a control, which the non-ASCII check reports.
_LINE_BREAKS = str.maketrans(dict.fromkeys("\v\f\x85\u2028\u2029", " "))


def _clean(text: str) -> str:
    text = text.removeprefix(xs_text.BOM)
    return text.replace("\r\n", "\n").replace("\r", "\n").translate(_LINE_BREAKS)


def assemble(units: Sequence[Source]) -> tuple[str, list[tuple[int, int, Source]]]:
    """The unit's text and (first line, line count, source) per source; line endings become LF."""
    parts, line_map, line = [], [], 1
    for source in units:
        text = _clean(source.text)
        count = text.count("\n") + 1
        parts.append(text)
        line_map.append((line, count, source))
        line += count
    return "\n".join(parts), line_map


def locate(line_map: Sequence[tuple[int, int, Source]], line: int) -> tuple[Source, int] | None:
    """The source holding unit line `line`, and the line within it."""
    k = bisect.bisect_right([first for first, _, _ in line_map], line) - 1
    if k < 0:
        return None
    first, count, source = line_map[k]
    return (source, line - first + 1) if line < first + count else None


def _definitions(units: Iterable[Source]) -> dict[str, list[tuple[Source, bool]]]:
    found: dict[str, list[tuple[Source, bool]]] = {}
    for source in units:
        for name, mutable in defined_functions(source.text):
            found.setdefault(name, []).append((source, mutable))
    return found


def duplicates(units: Sequence[Source]) -> dict[str, list[Source]]:
    """Names defined in more than one source, with those sources in unit order. A
    `mutable` definition and one plain override after it are not a duplicate."""
    found = {}
    for name, defs in _definitions(units).items():
        if len({id(s) for s, _ in defs}) < 2 or (len(defs) == 2 and defs[0][1]):
            continue
        found[name] = list(dict.fromkeys(s for s, _ in defs))
    return found


def native_findings(gathered: Gathered) -> list[Row]:
    """DEscape's own Script Call rules, run without the linter."""
    units = unit_sources(gathered)
    defined = _definitions(units)
    rows = []
    for source in gathered.sources:
        if not source.is_body or (call := bare_call(source.text)) is None:
            continue
        name, args = call
        if args:
            message = f"calls {name}({args}) with arguments: a Script Call with parameters is documented to fail silently in AoE2:DE"
            rows.append(Row(source, None, None, message, "warning"))
        elif name not in defined:
            if gathered.file_unread:
                where = "in no script here, and the named script file, which may define it, was not read"
            else:
                where = "in no script here" + (" or in the named script file" if gathered.script_named else "")
            rows.append(Row(source, None, None, f"calls {name}, which is defined {where}", "info" if gathered.script_named else "warning"))
    for name, holders in duplicates(units).items():
        first, *rest = holders
        for source in rest:
            message = f"defines {name}, which {first.label} also defines: every Script Call shares one function namespace"
            rows.append(Row(source, None, None, message, "warning"))
    return rows


def include_dirs(gathered: Gathered) -> list[Path]:
    """The script file's folder, then every content root's xs folder."""
    dirs = [s.path.parent for s in gathered.sources if s.kind == KIND_FILE and s.path is not None]
    for root in _roots():
        folder = content_roots.child_dir(root.common, "xs")
        if folder is not None and folder not in dirs:
            dirs.append(folder)
    return dirs


def _later_defines(units: Sequence[Source], source: Source, name: str) -> bool:
    index = next((k for k, s in enumerate(units) if s is source), len(units))
    return any(name == defined for s in units[index + 1 :] for defined, _ in defined_functions(s.text))


def lint(gathered: Gathered, dirs: Sequence[Path] | None = None) -> LintResult:
    """xs-check's reports, mapped to sources, with Decision 7's severities. Raises xs_check.Unavailable."""
    units = unit_sources(gathered)
    if not units:
        return LintResult()
    if dirs is None:
        dirs = include_dirs(gathered)
    text, line_map = assemble(units)
    reports = xs_check.run(text, dirs)
    if len(units) > 1 and any(r.kind in _SYNTAX and r.path == xs_check.UNIT for r in reports):
        return _lint_apart(units, dirs)
    dupes = duplicates(units)
    unresolved = any(r.kind == "UnresolvedInclude" for r in reports)
    rows = []
    for report in reports:
        if report.path != xs_check.UNIT:
            rows.append(Row(None, report.line, report.column, _quoted(report), _severity(report), report.path))
            continue
        placed = locate(line_map, report.line)
        if placed is None:  # never dropped: an unplaced report must not read as clean
            rows.append(Row(None, report.line, report.column, _quoted(report), _severity(report), xs_check.UNIT))
            continue
        source, line = placed
        already = _ALREADY.search(report.message)
        if already and already.group(1) in dupes:
            continue
        severity, why = _severity(report), ""
        missing = _NOT_DEFINED.search(report.message)
        if report.kind == "UnresolvedInclude":
            severity = "info"
        elif missing and unresolved:
            severity, why = "info", "an unresolved include may define it"
        elif missing and gathered.file_unread and gathered.script_named:
            severity, why = "info", "the script file, which was not checked, may define it"
        elif missing and _later_defines(units, source, missing.group(1)):
            severity, why = "info", "a later script defines it, and the order AoE2:DE joins scripts in is untested"
        message = _quoted(report) + (f" ({why})" if why else "")
        rows.append(Row(source, line, report.column, message, severity))
    return LintResult(tuple(rows))


def _lint_apart(units: Sequence[Source], dirs: Sequence[Path]) -> LintResult:
    rows, unchecked = [], []
    for source in units:
        reports = [r for r in xs_check.run(_clean(source.text), dirs) if r.kind in _SYNTAX and r.path == xs_check.UNIT]
        if reports:
            rows += [Row(source, r.line, r.column, _quoted(r), "warning") for r in reports]
        else:
            unchecked.append((source, NOT_CHECKED))
    return LintResult(tuple(rows), tuple(unchecked))


def _severity(report: xs_check.Report) -> Severity:
    return "warning" if report.level == "error" else "info"


def _quoted(report: xs_check.Report) -> str:
    return f"xs-check {report.level} {report.kind}: {report.message}"
