"""GH #58: the data-mod table cache, its key, its refusals and the shared derivation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import pytest

from descape import dat_cache, dat_derive

DESCAPE = Path(dat_derive.__file__).resolve().parent


@pytest.fixture()
def install(tmp_path) -> Path:
    root = tmp_path / "install"
    (root / dat_cache.DAT_SUBPATH).parent.mkdir(parents=True)
    (root / dat_cache.DAT_SUBPATH).write_bytes(b"install dat")
    palette = root / "resources" / "_common" / "palettes" / "original.pal"
    palette.parent.mkdir(parents=True)
    palette.write_text("JASC-PAL")
    return root


@pytest.fixture()
def mod_dat(tmp_path) -> Path:
    path = tmp_path / "mods" / "local" / "M" / "resources" / "_common" / "dat" / "empires2_x2_p1.dat"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"mod dat")
    return path


# What fake_derive's derive() returns: lenient guards' warnings (GH #262, GH #323).
FAKE_WARNINGS = [
    dat_derive.DeriveWarning("gen_unit_graphic_map.py: unit_const 45 broke a rule (drawn alone)", "parts_dropped", 45),
    dat_derive.DeriveWarning("gen_unit_graphic_map.py: fish 450, 451 broke a rule (not drawn)", "not_drawn", (450, 451)),
    dat_derive.DeriveWarning("gen_object_catalog.py: a row broke a rule (unchecked)", "placement_unchecked"),
]


@pytest.fixture()
def fake_derive(monkeypatch):
    """derive() writes every table, the .dat parse yields fixed id sets; counts calls."""
    calls = []

    def derive(dat, install, out_dir, *, tools=None, parsed=None, progress=None):
        calls.append(dat)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, (script, _names) in enumerate(dat_derive.GENERATORS):
            if progress is not None:
                progress(i, script)
        for name in dat_derive.TABLE_NAMES:
            (out_dir / name).write_text("{}")
        return list(FAKE_WARNINGS)

    def ids(dat, parsed=None):
        return {1, 2, 2750} if Path(dat).name == "empires2_x2_p1.dat" and "mods" in Path(dat).parts else {1, 2}

    monkeypatch.setattr(dat_derive, "derive", derive)
    monkeypatch.setattr(dat_derive, "parse_unit_ids", ids)
    return calls


def _key(mod_dat, install) -> str:
    return dat_cache.entry_key(dat_cache.entry_inputs(mod_dat, install))


def test_a_build_is_then_a_hit(tmp_path, install, mod_dat, fake_derive):
    key = _key(mod_dat, install)
    assert dat_cache.lookup(key, tmp_path / "cache") is None
    entry = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    assert entry.mod_only_ids == {2750}
    assert dat_cache.lookup(key, tmp_path / "cache") == entry
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == sorted([dat_cache.INSTALL_IDS_DIR, key]), "no staging left"
    meta = json.loads((entry.path / dat_cache.META_NAME).read_text())
    assert meta["mod_dat"] == str(mod_dat) and meta["source_digest"] == dat_derive.source_digest()


def test_the_derive_warnings_land_in_meta_and_the_entry(tmp_path, install, mod_dat, fake_derive):
    key = _key(mod_dat, install)
    entry = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    assert entry.warnings == tuple(FAKE_WARNINGS)
    assert json.loads((entry.path / dat_cache.META_NAME).read_text())["warnings"] == [
        {"text": FAKE_WARNINGS[0].text, "kind": "parts_dropped", "subject": 45},
        {"text": FAKE_WARNINGS[1].text, "kind": "not_drawn", "subject": [450, 451]},
        {"text": FAKE_WARNINGS[2].text, "kind": "placement_unchecked", "subject": None},
    ]
    assert dat_cache.lookup(key, tmp_path / "cache").warnings == tuple(FAKE_WARNINGS), "records round-trip"


@pytest.mark.parametrize(
    "item, text",
    [
        ("gen_unit_stats.py: an old string warning (dropped)", "gen_unit_stats.py: an old string warning (dropped)"),
        ({"text": "t (f)", "kind": "drawn_oddly", "subject": 45}, "t (f)"),
        ({"text": "t (f)", "kind": "other", "subject": 45}, "t (f)"),
        ({"text": "t (f)", "kind": "not_drawn", "subject": "45"}, "t (f)"),
        ({"text": "t (f)", "kind": "not_drawn", "subject": [45, True]}, "t (f)"),
        ({"text": "t (f)", "kind": "not_drawn", "subject": True}, "t (f)"),
        ({"kind": "not_drawn", "subject": 45}, '{"kind": "not_drawn", "subject": 45}'),
        (7, "7"),
        ({"text": "t (f)", "kind": ["not_drawn"], "subject": 45}, "t (f)"),
        ({"text": "t (f)", "kind": {"not_drawn": 1}, "subject": 45}, "t (f)"),
    ],
    ids=[
        "string", "unknown_kind", "other_kind", "string_subject", "bad_member", "bool_subject", "no_text", "number",
        "list_kind", "dict_kind",
    ],
)
def test_an_unreadable_warning_item_reads_as_other(tmp_path, install, mod_dat, fake_derive, item, text):
    """GH #323: an entry from an older or newer build still reads, so warning_summary() never meets an unknown kind."""
    key = _key(mod_dat, install)
    entry = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    meta = json.loads((entry.path / dat_cache.META_NAME).read_text())
    meta["warnings"] = [item, {"text": "kept", "kind": "terrain_blend", "subject": 3}, {"text": "e", "kind": "footprint", "subject": []}]
    (entry.path / dat_cache.META_NAME).write_text(json.dumps(meta))
    assert dat_cache.lookup(key, tmp_path / "cache").warnings == (
        dat_derive.DeriveWarning(text, dat_cache.OTHER_KIND),
        dat_derive.DeriveWarning("kept", "terrain_blend", 3),
        dat_derive.DeriveWarning("e", "footprint"),
    )


@pytest.mark.parametrize("warnings", [None, "not a list"], ids=["absent", "not_a_list"])
def test_an_entry_without_a_warnings_list_reads_as_none(tmp_path, install, mod_dat, fake_derive, warnings):
    key = _key(mod_dat, install)
    entry = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    meta = json.loads((entry.path / dat_cache.META_NAME).read_text())
    del meta["warnings"]
    if warnings is not None:
        meta["warnings"] = warnings
    (entry.path / dat_cache.META_NAME).write_text(json.dumps(meta))
    found = dat_cache.lookup(key, tmp_path / "cache")
    assert found is not None and found.warnings == ()


def test_a_build_reports_its_steps_in_order(tmp_path, install, mod_dat, fake_derive):
    """GH #359: the mod's .dat, each generator, the game's ids, then done, in ascending percents."""
    heard = []
    dat_cache.build_entry(
        mod_dat, install, tmp_path / "cache" / _key(mod_dat, install), progress=lambda *step: heard.append(step)
    )
    count = len(dat_derive.GENERATORS) + 2
    assert heard[0] == (0, f"reading the mod's .dat (1 of {count})")
    assert [caption for _percent, caption in heard[1:-2]] == [
        f"{dat_cache.GENERATOR_CAPTIONS[script]} ({i + 2} of {count})"
        for i, (script, _names) in enumerate(dat_derive.GENERATORS)
    ]
    assert heard[-2] == (100 - dat_cache.PROGRESS_WEIGHTS["game_ids"], f"reading the game's .dat ({count} of {count})")
    assert heard[-1] == (100, "saving the tables")
    percents = [percent for percent, _caption in heard]
    assert percents == sorted(percents) and len(set(percents)) == len(percents)
    assert heard[1][0] == dat_cache.PROGRESS_WEIGHTS["mod_dat"]


def test_every_generator_has_a_progress_caption():
    assert list(dat_cache.GENERATOR_CAPTIONS) == [script for script, _names in dat_derive.GENERATORS]


def test_an_entry_without_meta_is_a_miss(tmp_path, install, mod_dat, fake_derive):
    key = _key(mod_dat, install)
    entry = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    os.replace(entry.path / dat_cache.META_NAME, tmp_path / "moved")
    assert dat_cache.lookup(key, tmp_path / "cache") is None


def test_an_unreadable_dat_fails_before_any_folder_exists(tmp_path, install, mod_dat, fake_derive, monkeypatch):
    def unreadable(dat, parsed=None):
        raise AssertionError("genieutils could not read it")

    monkeypatch.setattr(dat_derive, "parse_unit_ids", unreadable)
    with pytest.raises(AssertionError):
        dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / _key(mod_dat, install))
    assert not (tmp_path / "cache").exists() and fake_derive == []


def test_a_failed_derive_never_lands_under_the_key(tmp_path, install, mod_dat, fake_derive, monkeypatch):
    key = _key(mod_dat, install)

    def broken(dat, install, out_dir, *, tools=None, parsed=None, progress=None):
        out_dir.mkdir(parents=True)
        (out_dir / "unit_stats.json").write_text("{")
        raise RuntimeError("gen_unit_stats.py exited with 1")

    monkeypatch.setattr(dat_derive, "derive", broken)
    with pytest.raises(RuntimeError):
        dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    assert not (tmp_path / "cache" / key).exists() and dat_cache.lookup(key, tmp_path / "cache") is None
    assert not any(".partial-" in p.name for p in (tmp_path / "cache").iterdir()), "a failed build removes its staging"


def test_the_second_of_two_builds_uses_the_first_entry(tmp_path, install, mod_dat, fake_derive, monkeypatch):
    """Two windows deriving one key: the loser's rename finds a complete entry and keeps it, untouched."""
    key = _key(mod_dat, install)
    first = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    before = {p.name: p.stat().st_mtime_ns for p in first.path.iterdir()}
    second = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    assert second == first
    assert {p.name: p.stat().st_mtime_ns for p in first.path.iterdir()} == before


def test_an_incomplete_folder_under_the_key_is_set_aside(tmp_path, install, mod_dat, fake_derive):
    key = _key(mod_dat, install)
    (tmp_path / "cache" / key).mkdir(parents=True)
    (tmp_path / "cache" / key / "unit_stats.json").write_text("{")
    entry = dat_cache.build_entry(mod_dat, install, tmp_path / "cache" / key)
    assert dat_cache.lookup(key, tmp_path / "cache") == entry
    assert any(p.name.startswith(f"{key}.stale-") for p in (tmp_path / "cache").iterdir())


DAY = 24 * 3600
HEX = "0123456789abcdef" * 2


def _age(path: Path, seconds: float) -> None:
    stamp = int((time.time() - seconds) * 1e9)
    os.utime(path, ns=(stamp, stamp))


def _entry_dir(root: Path, key: str, age: float) -> Path:
    folder = root / key
    folder.mkdir(parents=True)
    (folder / dat_cache.META_NAME).write_text("{}")
    _age(folder / dat_cache.META_NAME, age)
    _age(folder, age)
    return folder


def test_the_sweep_drops_old_staging_and_keeps_fresh(tmp_path):
    root = tmp_path / "cache"
    old = [root / f"{HEX}.partial-12-0badf00d", root / f"{HEX}.stale-34-deadbeef"]
    fresh = [root / f"{HEX}.partial-56-00c0ffee", root / f"{HEX}.stale-78-0000abcd"]
    for path in old + fresh:
        path.mkdir(parents=True)
        (path / "unit_stats.json").write_text("{")
    for path in old:
        _age(path, dat_cache.STAGING_MAX_AGE + 60)
    assert sorted(dat_cache.sweep(root)) == sorted(old)
    assert not any(p.exists() for p in old) and all(p.is_dir() for p in fresh)


def test_the_sweep_drops_unused_entries_and_install_ids(tmp_path):
    root = tmp_path / "cache"
    old = _entry_dir(root, "a" * 32, dat_cache.ENTRY_MAX_AGE + DAY)
    used = _entry_dir(root, "b" * 32, DAY)
    kept = _entry_dir(root, "c" * 32, dat_cache.ENTRY_MAX_AGE + DAY)
    ids = root / dat_cache.INSTALL_IDS_DIR
    ids.mkdir()
    old_ids, new_ids = ids / f"{'d' * 32}.json", ids / f"{'e' * 32}.json"
    old_tmp, new_tmp = ids / f"{'d' * 32}.json.tmp-9-12345678", ids / f"{'e' * 32}.json.tmp-9-87654321"
    for path in (old_ids, new_ids, old_tmp, new_tmp):
        path.write_text("{}")
    _age(old_ids, dat_cache.ENTRY_MAX_AGE + DAY)
    _age(old_tmp, dat_cache.STAGING_MAX_AGE + 60)
    removed = dat_cache.sweep(root, keep=kept.name)
    assert sorted(removed) == sorted([old, old_ids, old_tmp])
    assert used.is_dir() and kept.is_dir() and new_ids.is_file() and new_tmp.is_file() and ids.is_dir()


def test_a_lookup_marks_an_entry_used_and_a_miss_touches_nothing(tmp_path, install, mod_dat, fake_derive):
    key = _key(mod_dat, install)
    root = tmp_path / "cache"
    entry = dat_cache.build_entry(mod_dat, install, root / key)
    _age(entry.path / dat_cache.META_NAME, dat_cache.ENTRY_MAX_AGE + DAY)
    _age(entry.path, dat_cache.ENTRY_MAX_AGE + DAY)
    before = entry.path.stat().st_mtime_ns
    assert dat_cache.lookup("f" * 32, root) is None
    assert entry.path.stat().st_mtime_ns == before and not (root / ("f" * 32)).exists()
    assert dat_cache.lookup(key, root) == entry
    assert key not in {p.name for p in dat_cache.sweep(root)}
    assert dat_cache.lookup(key, root) == entry


def test_the_sweep_leaves_foreign_names_symlinks_and_the_outside_alone(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    outside = _entry_dir(tmp_path / "outside", "1" * 32, dat_cache.ENTRY_MAX_AGE + DAY)
    foreign_dir, foreign_file = root / "my notes", root / f"{'2' * 32}.txt"
    foreign_dir.mkdir()
    foreign_file.write_text("mine")
    upper = root / ("A" * 32)
    upper.mkdir()
    for path in (foreign_dir, foreign_file, upper):
        _age(path, dat_cache.ENTRY_MAX_AGE + DAY)
    link = root / ("3" * 32)
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError:
        link = None
    assert dat_cache.sweep(root) == []
    assert foreign_dir.is_dir() and foreign_file.is_file() and upper.is_dir()
    assert (outside / dat_cache.META_NAME).is_file()
    if link is not None:
        assert link.is_symlink()


def test_a_refused_root_is_swept_of_nothing(tmp_path):
    root = tmp_path / "mods" / "subscribed" / "cache"
    assert dat_cache.write_refusal(root) is not None
    old = _entry_dir(root, "a" * 32, dat_cache.ENTRY_MAX_AGE + DAY)
    assert dat_cache.sweep(root) == [] and old.is_dir()


def test_a_failing_sweep_never_fails_the_build(tmp_path, install, mod_dat, fake_derive, monkeypatch):
    root = tmp_path / "cache"
    _entry_dir(root, "a" * 32, dat_cache.ENTRY_MAX_AGE + DAY)

    def broken(path, is_dir):
        raise PermissionError(path)

    monkeypatch.setattr(dat_cache, "_discard", broken)
    key = _key(mod_dat, install)
    entry = dat_cache.build_entry(mod_dat, install, root / key)
    assert dat_cache.lookup(key, root) == entry and (root / ("a" * 32)).is_dir()


def test_a_build_sweeps_the_cache_it_wrote_to(tmp_path, install, mod_dat, fake_derive):
    root = tmp_path / "cache"
    old = _entry_dir(root, "a" * 32, dat_cache.ENTRY_MAX_AGE + DAY)
    key = _key(mod_dat, install)
    dat_cache.build_entry(mod_dat, install, root / key)
    assert not old.exists() and (root / key).is_dir()


def test_the_key_covers_every_input_but_the_mod_path(tmp_path, install, mod_dat, monkeypatch):
    key = _key(mod_dat, install)
    moved = tmp_path / "elsewhere.dat"
    moved.write_bytes(mod_dat.read_bytes())
    assert _key(moved, install) == key, "the same bytes elsewhere are the same entry"
    mod_dat.write_bytes(b"mod dat v2")
    assert _key(mod_dat, install) != key
    mod_dat.write_bytes(b"mod dat")
    palette = install / "resources" / "_common" / "palettes" / "original.pal"
    os.utime(palette, ns=(1, 1))
    assert _key(mod_dat, install) != key, "a game patch's palette change misses"
    patched = _key(mod_dat, install)
    monkeypatch.setattr(dat_derive, "source_digest", lambda tools=None: "edited generators")
    assert _key(mod_dat, install) != patched, "a generator edit misses"
    edited = _key(mod_dat, install)
    monkeypatch.setattr(dat_cache, "genieutils_version", lambda: "9.9.9")
    assert _key(mod_dat, install) != edited, "a parser bump misses"


def test_the_source_digest_covers_the_generators_and_helper():
    names = {path.name for path in dat_derive.source_files()}
    assert {script for script, _ in dat_derive.GENERATORS} <= names
    assert {dat_derive.GAME_ROOT_HELPER, "dat_derive.py"} <= names
    assert all(path.is_file() for path in dat_derive.source_files())


@pytest.mark.parametrize(
    "parts",
    [("steamapps", "compatdata", "813780", "cache"), ("Games", "Age of Empires 2 DE", "cache"), ("mods", "subscribed", "x")],
)
def test_a_destination_in_the_game_profile_is_refused(tmp_path, install, mod_dat, fake_derive, parts):
    out = tmp_path.joinpath(*parts)
    assert dat_cache.write_refusal(out) is not None
    with pytest.raises(ValueError, match="refusing"):
        dat_cache.build_entry(mod_dat, install, out)
    assert not out.exists() and fake_derive == []


def test_a_mod_read_from_the_game_profile_is_accepted(tmp_path, install, fake_derive):
    dat = tmp_path / "compatdata" / "813780" / "mods" / "subscribed" / "M" / "empires2_x2_p1.dat"
    dat.parent.mkdir(parents=True)
    dat.write_bytes(b"x")
    assert dat_cache.write_refusal(tmp_path / "cache") is None
    dat_cache.build_entry(dat, install, tmp_path / "cache" / _key(dat, install))


def test_the_derive_subprocess_exit_codes(tmp_path, monkeypatch, capsys):
    built = []
    def build(dat, install, out, *, progress):
        built.append((dat, install, out))
        progress(45, "building the unit art (2 of 12)")

    monkeypatch.setattr(dat_cache, "build_entry", build)
    assert dat_derive.main(["a.dat", "inst", str(tmp_path / "k")]) == 0 and built == [(Path("a.dat"), Path("inst"), tmp_path / "k")]
    assert capsys.readouterr().out == dat_cache.progress_line(45, "building the unit art (2 of 12)") + "\n"
    assert dat_derive.main(["only-one"]) == 2

    def fail(*args, **kwargs):
        raise AssertionError("VER 7.2")

    monkeypatch.setattr(dat_cache, "build_entry", fail)
    assert dat_derive.main(["a.dat", "inst", str(tmp_path / "k")]) == 1


def test_a_progress_line_reads_back_and_nothing_else_does():
    line = dat_cache.progress_line(45, "building the unit art (2 of 12)")
    assert dat_cache.parse_progress_line(line) == (45, "building the unit art (2 of 12)")
    assert dat_cache.parse_progress_line(line + "\r\n") == (45, "building the unit art (2 of 12)")
    for other in ("", "wrote unit_stats.json", f"{dat_cache.PROGRESS_PREFIX}x5 caption", f"{dat_cache.PROGRESS_PREFIX}-5 c"):
        assert dat_cache.parse_progress_line(other) is None, other
    assert dat_cache.parse_progress_line(f"  {line}  ") == (45, "building the unit art (2 of 12)")


def test_a_bare_parser_failure_names_the_dat_format(tmp_path):
    """genieutils fails a .dat it misreads with an empty AssertionError; the viewer shows this line instead."""
    deflate = zlib.compressobj(wbits=-15)
    dat = tmp_path / "old.dat"
    dat.write_bytes(deflate.compress(b"VER 7.1\0" + bytes(64)) + deflate.flush())
    assert dat_derive.dat_version(dat) == "VER 7.1"
    assert dat_derive.failure_message(AssertionError(), dat) == (
        "genieutils-py cannot read this .dat (VER 7.1, AssertionError)"
    )
    assert dat_derive.failure_message(ValueError("bad tail"), dat) == "ValueError: bad tail"
    (tmp_path / "junk.dat").write_bytes(b"not deflate")
    assert "not a readable .dat" in dat_derive.failure_message(AssertionError(), tmp_path / "junk.dat")


# A stand-in for every generator: writes its tables, logs its argv, and the
# graphic map's trips one guard through _game_root.refuse() (GH #262).
_SPY_GENERATOR = """
import json, sys
from pathlib import Path
import _game_root
args = sys.argv
out = Path(args[args.index("--out-dir") + 1])
_game_root.set_lenient("--lenient" in args)
for name in {names!r}:
    (out / name).write_text("{{}}")
with (out / "argv.jsonl").open("a") as log:
    log.write(json.dumps(args) + "\\n")
if {script!r} == "gen_unit_graphic_map.py":
    _game_root.refuse("unit_const 45 broke a rule", "drawn alone", kind="parts_dropped", subject=45)
    _game_root.refuse("unit_const 45 broke a rule", "drawn alone", kind="parts_dropped", subject=45)
if {script!r} in ("gen_unit_graphic_map.py", "gen_unit_render_data.py"):
    _game_root.refuse("a shared rule broke", "left out", kind="footprint", subject=(7, 8))
"""


@pytest.fixture()
def spy_tools(tmp_path) -> Path:
    tools = tmp_path / "tools"
    tools.mkdir()
    for helper in (dat_derive.GAME_ROOT_HELPER, *dat_derive.READER_HELPERS):
        shutil.copy(DESCAPE.parent / "tools" / helper, tools)
    for script, names in dat_derive.GENERATORS:
        (tools / script).write_text(_SPY_GENERATOR.format(names=names, script=script))
    return tools


@pytest.fixture()
def no_cached_helper():
    """No _game_root cached, so the spy's copy is the one derive() leaves behind; the old state after."""
    saved = sys.modules.pop("_game_root", None)
    yield
    if saved is None:
        sys.modules.pop("_game_root", None)
    else:
        sys.modules["_game_root"] = saved


def _argvs(out: Path) -> list[list[str]]:
    return [json.loads(line) for line in (out / "argv.jsonl").read_text().splitlines()]


def test_a_lenient_derive_labels_each_warning_by_its_generator(tmp_path, spy_tools, monkeypatch):
    pytest.importorskip("genieutils")
    monkeypatch.syspath_prepend(str(DESCAPE.parent / "tools"))
    import _game_root  # the repo's copy, as a test importing a generator has it

    out = tmp_path / "out"
    warnings = dat_derive.derive(tmp_path / "mod.dat", tmp_path / "install", out, tools=spy_tools)
    assert warnings == [
        dat_derive.DeriveWarning("gen_unit_graphic_map.py: unit_const 45 broke a rule (drawn alone)", "parts_dropped", 45),
        dat_derive.DeriveWarning("gen_unit_graphic_map.py: a shared rule broke (left out)", "footprint", (7, 8)),
        dat_derive.DeriveWarning("gen_unit_render_data.py: a shared rule broke (left out)", "footprint", (7, 8)),
    ], "de-duplicated per generator run, so a later generator's repeat keeps its own label"
    assert all("--lenient" in argv for argv in _argvs(out))
    assert sys.modules["_game_root"] is _game_root, "the caller's copy is put back"
    assert not _game_root.lenient()


def test_a_derive_reports_each_generator_as_it_starts(tmp_path, spy_tools, no_cached_helper):
    pytest.importorskip("genieutils")
    out = tmp_path / "out"
    heard = []

    def progress(i, script):
        # Before the generator runs: its argv line is not logged yet.
        logged = len(_argvs(out)) if (out / "argv.jsonl").exists() else 0
        heard.append((i, script, logged))

    dat_derive.derive(tmp_path / "mod.dat", tmp_path / "install", out, tools=spy_tools, progress=progress)
    assert heard == [(i, script, i) for i, (script, _names) in enumerate(dat_derive.GENERATORS)]


def test_a_strict_derive_fails_on_the_first_guard_and_stays_strict(tmp_path, spy_tools, no_cached_helper):
    pytest.importorskip("genieutils")
    out = tmp_path / "out"
    with pytest.raises(dat_derive.DeriveError, match=r"gen_unit_graphic_map\.py exited with unit_const 45 broke a rule"):
        dat_derive.derive(tmp_path / "mod.dat", tmp_path / "install", out, tools=spy_tools, lenient=False)
    assert not any("--lenient" in argv for argv in _argvs(out))
    helper = sys.modules["_game_root"]
    assert Path(helper.__file__).parent == spy_tools
    assert not helper.lenient() and helper.WARNINGS == []


def test_a_derive_that_fails_leaves_the_helper_strict(tmp_path, spy_tools, no_cached_helper):
    pytest.importorskip("genieutils")
    (spy_tools / "gen_unit_stats.py").write_text("raise ValueError('a reshaped table')")
    with pytest.raises(ValueError, match="a reshaped table"):
        dat_derive.derive(tmp_path / "mod.dat", tmp_path / "install", tmp_path / "out", tools=spy_tools)
    helper = sys.modules["_game_root"]
    assert not helper.lenient() and helper.WARNINGS == []


def test_the_regen_tool_uses_the_shared_registry():
    sys.path.insert(0, str(DESCAPE.parent / "tools"))
    try:
        import regen_game_data
    finally:
        sys.path.remove(str(DESCAPE.parent / "tools"))
    assert regen_game_data.GENERATORS is dat_derive.GENERATORS


@pytest.mark.corpus
@pytest.mark.slow
def test_derive_reproduces_the_committed_tables(tmp_path):
    """The Step 2 gate: one in-process derive of the install .dat, byte-identical to every committed table."""
    from descape import asset_source

    install = asset_source.get_install_path()
    if install is None:
        pytest.skip("no AoE2:DE install visible: set AOE2DE_INSTALL_PATH to one")
    pytest.importorskip("genieutils")
    code = (
        "import sys; from pathlib import Path; from descape import dat_derive; "
        "print('WARNINGS', dat_derive.derive(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(install / dat_cache.DAT_SUBPATH), str(install), str(tmp_path)],
        capture_output=True, text=True, timeout=600, check=False, cwd=DESCAPE.parent,
    )
    assert run.returncode == 0, run.stderr
    differ = [n for n in dat_derive.TABLE_NAMES if (tmp_path / n).read_bytes() != (DESCAPE / n).read_bytes()]
    assert differ == []
    # Run lenient, as a data mod's is: the stock .dat must trip no guard at all (GH #262).
    assert run.stdout.strip().splitlines()[-1] == "WARNINGS []"


@pytest.mark.corpus
@pytest.mark.slow
def test_the_galactic_battlegrounds_dat_derives_with_warnings(tmp_path):
    """GH #262, local only: the Galactic Battlegrounds Test - Data mod's .dat
    (my-scenarios/, never committed; DESCAPE_GBG_DAT overrides the path, and may
    point at the subscribed mod, which this only reads) loads, building 45's
    ship-sail shell simplified rather than failing the derive."""
    from descape import asset_source

    dat = Path(os.environ.get("DESCAPE_GBG_DAT") or DESCAPE.parent / "my-scenarios" / "gbg_empires2_x2_p1.dat")
    if not dat.is_file():
        pytest.skip(f"no Galactic Battlegrounds .dat at {dat}: set DESCAPE_GBG_DAT to one")
    install = asset_source.get_install_path()
    if install is None:
        pytest.skip("no AoE2:DE install visible: set AOE2DE_INSTALL_PATH to one")
    pytest.importorskip("genieutils")
    code = (
        "import json, sys; from pathlib import Path; from descape import dat_derive; "
        "import dataclasses; "
        "warnings = dat_derive.derive(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])); "
        "print(json.dumps([dataclasses.asdict(w) for w in warnings]))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(dat), str(install), str(tmp_path)],
        capture_output=True, text=True, timeout=600, check=False, cwd=DESCAPE.parent,
    )
    assert run.returncode == 0, run.stderr
    assert all((tmp_path / name).is_file() for name in dat_derive.TABLE_NAMES)
    warnings = json.loads(run.stdout.strip().splitlines()[-1])
    assert any(
        w["text"].startswith("gen_unit_graphic_map.py: unit_const 45 (type 80)") and (w["kind"], w["subject"]) == ("parts_dropped", 45)
        for w in warnings
    ), warnings[:5]
    assert {w["kind"] for w in warnings} <= dat_derive.warning_kinds()
