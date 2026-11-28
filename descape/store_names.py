"""Names, file stems and the write guard shared by the per-user stores beside
config.yaml (prefabs, macros). Qt-free.

A name is what the user typed and menus show; the stem is ASCII, lowercase and
safe on every platform DEscape ships for, so "Con" never writes `con.json` on
Windows. A store refuses to write into a subscribed-mods folder, as every other
DEscape writer does (AGENTS.md, "Hard rules").
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

NAME_MAX = 80
SLUG_MAX = 48
WINDOWS_DEVICES = frozenset(["con", "prn", "aux", "nul"] + [f"com{i}" for i in range(1, 10)] + [f"lpt{i}" for i in range(1, 10)])


def name_problem(name, noun: str) -> str | None:
    """Why `name` (already stripped) can't name a `noun`, or None."""
    if not isinstance(name, str) or not name:
        return f"a {noun} needs a name"
    if len(name) > NAME_MAX:
        return f"a {noun} name is at most {NAME_MAX} characters"
    if name != name.strip():
        return f"a {noun} name may not start or end with a space"
    if any(unicodedata.category(c) == "Cc" for c in name):
        return f"a {noun} name may not contain control characters"
    if not encodable(name):
        return f"a {noun} name may not contain unpaired surrogates"
    return None


def encodable(text: str) -> bool:
    """False for a lone surrogate, which JSON can carry but no file DEscape writes can."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def slug_for(name: str, fallback: str) -> str:
    """The file stem `name` gets before any collision suffix; `fallback` when nothing ASCII is left."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-")[:SLUG_MAX].strip("-") or fallback
    return f"{slug}-{fallback}" if slug in WINDOWS_DEVICES else slug


def write_refusal(folder: Path, noun: str) -> str | None:
    """Why a `noun` may not be written into `folder`, or None."""
    # Here, not at the top: scenario_io loads AoE2ScenarioParser, which a macro's format module never needs.
    from descape.scenario_io import is_workshop_subscribed

    try:
        blocked = is_workshop_subscribed(folder)
    except (OSError, RuntimeError) as e:  # a symlink loop raises on every Python version
        return f"refusing to write a {noun} to a folder that cannot be resolved ({e}): {folder}"
    if blocked:
        return f"refusing to write a {noun} into a subscribed-mods (mods/subscribed/) folder: {folder}"
    return None
