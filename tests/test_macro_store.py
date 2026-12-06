"""The macro store (`descape/macro_store.py`): where macros live, round trips,
load failures that never raise, names, and the subscribed-folder refusal. Qt-free."""

from __future__ import annotations

import json
import os

import pytest

from descape import asset_source, macro_store
from descape.macro import Macro, MacroStep

CLICK = {"mode": "terrain", "tool": "fill", "options": {}, "picks": {"terrain_id": 1}, "tile": [4, 4], "mods": []}


def _macro(name: str = "hill", title: str = "Hill") -> Macro:
    return Macro(name, title, "cursor", "aoe2", False, (120, 120), (MacroStep("click", CLICK), MacroStep("select_all")))


def test_root_is_beside_config_or_the_env_override(tmp_path):
    assert macro_store.macro_root({}) == asset_source.CONFIG_PATH.parent / "macros"
    assert macro_store.macro_root({"DESCAPE_MACRO_PATH": str(tmp_path / "elsewhere")}) == tmp_path / "elsewhere"
    assert macro_store.load_all() == ([], [])
    assert not macro_store.macro_root().exists()  # looking creates nothing


def test_env_override_reaches_the_default_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DESCAPE_MACRO_PATH", str(tmp_path / "m"))
    macro_store.save(_macro())
    assert (tmp_path / "m" / "hill.json").is_file()


def test_save_round_trips_and_creates_the_folder_once(tmp_path):
    root = tmp_path / "macros"
    path = macro_store.save(_macro(), root)
    assert path == root / "hill.json"
    assert json.loads(path.read_text("utf-8"))["format"] == "DEscape macro"
    macros, failures = macro_store.load_all(root)
    assert macros == [_macro()] and failures == []
    assert [p.name for p in root.iterdir()] == ["hill.json"]  # no temp file left behind


def _write(root, name: str, raw: bytes | str):
    root.mkdir(exist_ok=True)
    (root / name).write_bytes(raw if isinstance(raw, bytes) else raw.encode("utf-8"))


def test_unreadable_files_are_failures_and_the_rest_still_load(tmp_path, monkeypatch):
    root = tmp_path / "macros"
    good = _macro().to_json_ready()
    cap = macro_store.save(_macro("zz-good"), root).stat().st_size
    _write(root, "version-float.json", json.dumps({**good, "version": 1.0}))
    bad = {
        "not-json": "{",
        "wrong-format": json.dumps({**good, "format": "other"}),
        "bool-coord": json.dumps({**good, "steps": [{**CLICK, "kind": "click", "tile": [True, 1]}]}),
        "huge-int": '{"format": "DEscape macro", "version": ' + "9" * 5000 + "}",
        "deep-list": '{"format": "DEscape macro", "version": 1, "steps": ' + "[" * 2000 + "]" * 2000 + "}",
        "not-utf8": b"\xff\xfe{}",
        "too-big": json.dumps(good) + " " * cap,
        "surrogate": json.dumps({**good, "steps": [{**CLICK, "kind": "click", "picks": {"cliff_family": "\ud800"}}]}),
    }
    for name, raw in bad.items():
        _write(root, f"{name}.json", raw)
    monkeypatch.setattr(macro_store, "MAX_BYTES", cap)
    _write(root, ".hidden.json", "{")
    _write(root, "notes.txt", "{")
    macros, failures = macro_store.load_all(root)
    assert sorted(m.name for m in macros) == ["version-float", "zz-good"]
    assert sorted(f.name for f in failures) == sorted(bad)
    assert all(f.reason for f in failures)
    assert "not-json" in macro_store.existing_names(root)  # a broken file still holds its stem


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads any folder")
def test_an_unlistable_folder_is_one_failure_not_an_exception(tmp_path):
    root = tmp_path / "macros"
    root.mkdir()
    root.chmod(0)
    try:
        macros, failures = macro_store.load_all(root)
        assert macros == [] and len(failures) == 1 and "cannot list" in failures[0].reason
        assert macro_store.existing_names(root) == []
    finally:
        root.chmod(0o755)


def test_save_writes_one_step_per_line_and_refuses_past_the_cap(tmp_path, monkeypatch):
    path = macro_store.save(_macro(), tmp_path)
    assert b"\r" not in path.read_bytes()  # the cap counts LF lines, so Windows must not write CRLF
    lines = path.read_text("utf-8").splitlines()
    assert sum(line.lstrip().startswith('{"kind"') for line in lines) == 2
    monkeypatch.setattr(macro_store, "MAX_BYTES", path.stat().st_size - 1)
    # The size, so a user whose recording is over the cap sees by how much.
    with pytest.raises(macro_store.MacroStoreError, match=r"is [\d,]+ bytes, too large"):
        macro_store.save(_macro("other"), tmp_path)
    assert not (tmp_path / "other.json").exists()


def test_names_follow_the_shared_slug_rules():
    assert macro_store.unique_name("Raise a Hill!", []) == "raise-a-hill"
    assert macro_store.unique_name("Raise a hill", ["Raise-A-Hill", "raise-a-hill-2"]) == "raise-a-hill-3"
    assert macro_store.unique_name("Con", []) == "con-macro"
    assert macro_store.unique_name("日本", []) == "macro"


def test_default_title_and_title_lookup():
    assert macro_store.default_title([]) == "Macro 1"
    assert macro_store.default_title(["macro 1", " Macro 2 "]) == "Macro 3"
    macros = [_macro("a", "Hill"), _macro("b", "Moat")]
    assert macro_store.find_by_title(" hill ", macros).name == "a"
    assert macro_store.find_by_title("hill", macros, exclude="a") is None


def test_rename_keeps_the_file_and_refuses_another_title(tmp_path):
    root = tmp_path / "macros"
    macro_store.save(_macro("a", "Hill"), root)
    macro_store.save(_macro("b", "Moat"), root)
    with pytest.raises(macro_store.MacroTitleTaken) as taken:
        macro_store.rename("a", "MOAT", root)
    assert taken.value.owner == "b"
    renamed = macro_store.rename("a", " HILL ", root)  # its own title in another case is fine
    assert (renamed.name, renamed.title) == ("a", "HILL")
    assert sorted(p.name for p in root.iterdir()) == ["a.json", "b.json"]


def test_a_subscribed_mods_folder_is_never_written(tmp_path):
    root = tmp_path / "Mods" / "Subscribed" / "macros"
    with pytest.raises(macro_store.MacroWriteBlocked):
        macro_store.save(_macro(), root)
    assert not root.exists()


def test_delete_and_newest(tmp_path):
    root = tmp_path / "macros"
    for index, name in enumerate(("old", "new", "mid")):
        path = macro_store.save(_macro(name), root)
        os.utime(path, ns=(10**18 + index * 10**9, 10**18 + (0, 2, 1)[index] * 10**9))  # NTFS keeps 100 ns
    macros, _failures = macro_store.load_all(root)
    assert macro_store.newest(macros, root).name == "new"
    assert macro_store.delete("new", root) is True
    assert macro_store.delete("new", root) is False
    assert macro_store.newest([], root) is None
