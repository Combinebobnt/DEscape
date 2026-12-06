"""Where macros live on disk: one `.json` file per macro in `macros/` beside
config.yaml, or in `DESCAPE_MACRO_PATH` when that is set. Qt-free.

The folder is created on first save only: a folder appearing because DEscape
looked for macros would claim some exist. A file that cannot be read is a
`MacroLoadFailure` listed beside the macros that loaded, never an exception, so
one bad file never hides the rest. Writes go through `atomic_write()` and
refuse a subscribed-mods folder (`store_names.write_refusal()`), and a macro
is never written unless its text loads back as the same macro.

Names follow `store_names` (shared with prefabs): the title is what menus show,
the stem is its slug plus `-2`, `-3` on a collision, compared case-insensitively.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from descape import asset_source, store_names
from descape.macro import NOUN, Macro, MacroError, valid_name
from descape.yaml_file_io import atomic_write

ENV_MACRO_PATH = "DESCAPE_MACRO_PATH"
MACRO_DIRNAME = "macros"
SUFFIX = ".json"
# Far above any recorded macro; a bigger file is refused before it is parsed.
MAX_BYTES = 16 * 1024 * 1024
DEFAULT_TITLE = "Macro {}"


class MacroStoreError(Exception):
    """A store operation was refused; the message is user-worded."""


class MacroWriteBlocked(MacroStoreError):
    pass


class MacroTitleTaken(MacroStoreError):
    def __init__(self, title: str, owner: str):
        super().__init__(f'A macro named "{title}" already exists.')
        self.title = title
        self.owner = owner


@dataclass(frozen=True)
class MacroLoadFailure:
    """One file in the macros folder that did not load, and why."""

    name: str
    path: str
    reason: str


def macro_root(env: Mapping[str, str] | None = None) -> Path:
    """`DESCAPE_MACRO_PATH` if set, else `macros/` beside config.yaml, read at
    call time so tests' redirected CONFIG_PATH applies. Not created here."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_MACRO_PATH, "")
    if override:
        return Path(override)
    return asset_source.CONFIG_PATH.parent / MACRO_DIRNAME


def _root(root: Path | None) -> Path:
    return macro_root() if root is None else Path(root)


def _path_for(name: str, root: Path) -> Path:
    if not valid_name(name):
        raise MacroError(f"{name!r} cannot name a macro file")
    return root / f"{name}{SUFFIX}"


def _listing(root: Path) -> tuple[list[Path], str]:
    """Every macro file directly in `root`, by name, dotfiles (a save's temp
    file too) skipped, and why the folder could not be listed, or ""."""
    try:
        if not root.is_dir():
            return [], ""
        return sorted(p for p in root.iterdir() if p.suffix == SUFFIX and not p.name.startswith(".") and p.is_file()), ""
    except OSError as e:
        return [], f"cannot list the macro folder: {e}"


def _candidates(root: Path) -> list[Path]:
    return _listing(root)[0]


def _read(path: Path) -> Macro:
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise MacroError(f"the file is {size} bytes, more than a macro file can be ({MAX_BYTES})")
    return Macro.from_json_ready(json.loads(path.read_bytes().decode("utf-8")), path.stem)


def load_all(root: Path | None = None) -> tuple[list[Macro], list[MacroLoadFailure]]:
    """Every macro in `root` that loads and a failure for every file that does
    not, both in file-name order. A missing folder is no macros; one that
    cannot be listed is a single failure naming the folder."""
    macros: list[Macro] = []
    failures: list[MacroLoadFailure] = []
    folder = _root(root)
    paths, problem = _listing(folder)
    if problem:
        failures.append(MacroLoadFailure(folder.name, str(folder), problem))
    for path in paths:
        try:
            macros.append(_read(path))
        except (OSError, ValueError, RecursionError) as e:
            # ValueError covers MacroError, UnicodeDecodeError, JSONDecodeError and an over-long integer.
            failures.append(MacroLoadFailure(path.stem, str(path), str(e) or type(e).__name__))
    return macros, failures


def resolver(macros: Iterable[Macro], failures: Iterable[MacroLoadFailure] = ()) -> Callable[[str], Macro | str | None]:
    """A call step's lookup over one `load_all()`: the macro with that stem, the
    reason its file did not load, or None when the folder has no such file."""
    by_name: dict[str, Macro | str] = {failure.name: failure.reason for failure in failures}
    by_name.update((mac.name, mac) for mac in macros)
    return by_name.get


def callers(name: str, macros: Iterable[Macro]) -> list[Macro]:
    """Every other macro with a call step naming `name`'s file, as loaded."""
    return [mac for mac in macros if mac.name != name and any(step.kind == "call" and step.data["macro"] == name for step in mac.steps)]


def existing_names(root: Path | None = None) -> list[str]:
    """Every macro file's stem, loadable or not: a new macro must not take a broken one's file."""
    return [path.stem for path in _candidates(_root(root))]


def unique_name(title: str, taken: Iterable[str]) -> str:
    """The slug of `title`, or the slug with `-2`, `-3`... appended, that no stem in `taken` is (case-insensitively)."""
    used = {stem.casefold() for stem in taken}
    base = store_names.slug_for(title, NOUN)
    candidate, suffix = base, 2
    while candidate.casefold() in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def new_name(title: str, root: Path | None = None) -> str:
    return unique_name(title, existing_names(root))


def title_key(title: str) -> str:
    """Titles compare trimmed and case-folded, so "Hill" and " hill " are one macro to a user."""
    return title.strip().casefold()


def default_title(titles: Iterable[str]) -> str:
    """The first "Macro N", N from 1, that none of `titles` already is."""
    taken = {title_key(title) for title in titles}
    number = 1
    while title_key(DEFAULT_TITLE.format(number)) in taken:
        number += 1
    return DEFAULT_TITLE.format(number)


def find_by_title(title: str, macros: Iterable[Macro], *, exclude: str | None = None) -> Macro | None:
    """The macro titled `title` (by `title_key`), skipping the one whose stem is `exclude`."""
    key = title_key(title)
    return next((m for m in macros if m.name != exclude and title_key(m.title) == key), None)


def _text(macro: Macro) -> str:
    """The file's text: the header indented, each step on one line, so a stroke's tiles stay compact."""
    data = macro.to_json_ready()
    steps = data.pop("steps")
    head = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    rows = ",\n".join("    " + json.dumps(step, ensure_ascii=False, allow_nan=False) for step in steps)
    return f'{head[:-2]},\n  "steps": [\n{rows}\n  ]\n}}\n'


def save(macro: Macro, root: Path | None = None) -> Path:
    """Write `macro` as `<name>.json` in `root`, replacing a file of that name,
    creating the folder on first save. A title clash is the caller's prompt
    (`find_by_title()`): this writes what it is given."""
    folder = _root(root)
    if reason := store_names.write_refusal(folder, NOUN):
        raise MacroWriteBlocked(reason)
    path = _path_for(macro.name, folder)
    text = _text(macro)
    data = text.encode("utf-8")  # bytes, so Windows writes no CRLF past the size the cap checked
    size = len(data)
    if size > MAX_BYTES:
        raise MacroStoreError(f"macro {macro.title!r} is {size:,} bytes, too large to save ({MAX_BYTES:,} bytes at most)")
    if Macro.from_json_ready(json.loads(text), macro.name) != macro:
        raise MacroStoreError(f"macro {macro.title!r} would not load back as saved")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        atomic_write(path, data)
    except (OSError, UnicodeError) as e:
        raise MacroStoreError(f"cannot write the macro: {e}") from e
    return path


def rename(name: str, title: str, root: Path | None = None) -> Macro:
    """Retitle the macro stored as `name`, keeping its file. MacroTitleTaken
    when another macro has `title`; MacroError for a title that can't be one."""
    folder = _root(root)
    try:
        current = _read(_path_for(name, folder))
    except (OSError, ValueError, RecursionError) as e:
        raise MacroStoreError(f"cannot read the macro to rename it: {e}") from e
    title = title.strip()
    macros, _failures = load_all(folder)
    owner = find_by_title(title, macros, exclude=name)
    if owner is not None:
        raise MacroTitleTaken(title, owner.name)
    renamed = Macro(name, title, current.anchor, current.game, current.legacy, current.map_size, current.steps)
    save(renamed, folder)
    return renamed


def delete(name: str, root: Path | None = None) -> bool:
    """Remove the macro file `name`; whether there was one."""
    path = _path_for(name, _root(root))
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError as e:
        raise MacroStoreError(f"cannot delete the macro: {e}") from e
    return True


def newest(macros: Iterable[Macro], root: Path | None = None) -> Macro | None:
    """Of `macros` (loaded from `root`), the one whose file was written last: Run Macro Here's fallback."""
    folder = _root(root)
    best, best_time = None, None
    for macro in macros:
        try:
            written = _path_for(macro.name, folder).stat().st_mtime_ns
        except OSError:
            continue
        if best_time is None or written > best_time:
            best, best_time = macro, written
    return best
