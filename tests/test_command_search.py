"""Help > Find Command's matching rule over a hand-written table: no window, no Qt.

Ported from daubED's matcher tests. Orderings are asserted, never scores.
"""

from __future__ import annotations

from descape import settings
from descape.command_search import KEYWORDS, Entry, match_spans, matched_keyword, normalise, rank


def _entry(command_id, label, path, keys=(), tip="", enabled=True, keywords=None):
    return Entry(
        id=command_id,
        label=label,
        path=path,
        keys=tuple(keys),
        tip=tip,
        keywords=KEYWORDS.get(command_id, ()) if keywords is None else keywords,
        enabled=enabled,
        reason="" if enabled else "Open a map first",
        checked=None,
    )


ENTRIES = [
    _entry("file_save", "Save", "File", ["Ctrl+S"], "Write the scenario"),
    _entry("map_mirror", "Mirror Map…", "Map", ["Ctrl+Alt+M"], "Copy one side of the map onto the others"),
    _entry("map_resize", "Resize Map…", "Map", tip="Change the map size"),
    _entry("edit_flip_horizontal", "Flip West ↔ North", "Edit > Flip Selection", enabled=False),
    _entry("edit_flip_vertical", "Flip West ↔ South", "Edit > Flip Selection"),
    _entry("view_footprint_by_owner", "Footprint Outlines: Colour by Owner", "View"),
    _entry("view_range_rings", "Range Rings: Selected Buildings", "View"),
    _entry("help_keys", "Keyboard and Mouse", "Help"),
    _entry("view_zoom_native", "Zoom to Native Sprite Size", "View", ["Ctrl+-"]),
]


def _ids(query, entries=ENTRIES, recent=()):
    return [entry.id for entry in rank(query, entries, recent)]


def test_a_fuzzy_query_finds_runs_at_word_starts():
    assert _ids("mirmap")[0] == "map_mirror"


def test_an_alias_finds_its_command():
    assert _ids("symmetry") == ["map_mirror"]
    assert _ids("shortcuts") == ["help_keys"]


def test_a_menu_path_word_lists_that_submenu():
    assert set(_ids("flip")[:2]) == {"edit_flip_horizontal", "edit_flip_vertical"}


def test_the_run_rule_keeps_scattered_letters_out():
    # "z" sits in "Resize Map" only as a lone letter mid-word, which a run may not be.
    assert "map_resize" not in _ids("zm")


def test_the_spelling_fold_finds_either_spelling():
    assert _ids("color by")[0] == "view_footprint_by_owner"
    assert _ids("colour by")[0] == "view_footprint_by_owner"
    assert "colour" not in normalise(ENTRIES[5].label)


def test_a_key_finds_its_command():
    assert _ids("ctrl+s")[0] == "file_save"
    assert _ids("ctrl+-")[0] == "view_zoom_native"


def test_every_word_must_hit():
    assert _ids("range buildings")[0] == "view_range_rings"
    assert _ids("range zzqx") == []


def test_an_empty_query_lists_recents_first_then_menu_order():
    found = _ids("", recent=["help_keys", "map_resize"])
    assert found[:2] == ["help_keys", "map_resize"]
    assert found[2:] == [e.id for e in ENTRIES if e.id not in ("help_keys", "map_resize")]


def test_disabled_and_recency_only_break_ties():
    one, two = _entry("a_one", "Sharpen", "Edit"), _entry("a_two", "Sharpen", "Edit", enabled=False)
    assert _ids("sharpen", [two, one]) == ["a_one", "a_two"]
    assert _ids("sharpen", [one, _entry("a_three", "Sharpen", "Edit")], recent=["a_three"]) == ["a_three", "a_one"]


def test_an_alias_hit_names_its_keyword_and_a_label_hit_does_not():
    mirror = ENTRIES[1]
    assert matched_keyword("symmetry", mirror) == "symmetry"
    assert matched_keyword("mirror", mirror) == ""


def test_match_spans_cover_the_matched_characters():
    assert match_spans("mirror", "Mirror Map…") == [(0, 6)]
    assert match_spans("mirmap", "Mirror Map…") == [(0, 3), (7, 10)]
    assert match_spans("zz", "Mirror Map…") == []


def test_every_keyword_key_is_a_keybind_row():
    ids = {action_id for action_id, _label, _key in settings.REBINDABLE_ACTIONS}
    assert sorted(set(KEYWORDS) - ids) == []
