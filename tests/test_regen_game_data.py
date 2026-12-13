"""tools/regen_game_data.py: the registry of .dat generators, the stamp that
records what the committed tables were generated from, and the wrapper's
modes and exit codes.

The synthetic cases build a scratch install, tables directory and stamp, and
a registry of trivial generator scripts, and pass every path explicitly: none
of them reads the developer's own install, so they behave the same with
AOE2DE_INSTALL_PATH set. The one real-install case is corpus + slow.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from descape import games
from descape.content_roots import AOE2DE_STEAM_APP_ID
from testkit import fake_game
from tools import regen_game_data as regen

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "regen_game_data.py"

# Top-level descape/*.json tables that no .dat generator writes.
NON_DAT_TABLES = {
    "cliff_connectivity.json",  # measured from scenario files by tools/gen_cliff_connectivity.py
    "trigger_requirements.json",  # hand-kept
    "trigger_summaries.json",  # hand-kept (GH #388)
}

FAKE_GENERATORS = (
    ("gen_alpha.py", ("alpha.json",)),
    ("gen_beta.py", ("beta.json", "gamma.json")),
)


def _write_generator(tools_dir: Path, script: str, tables: dict[str, str], *, exit_code: int = 0) -> None:
    """A stand-in generator: same command line as the real ones, each table's
    text followed by the .dat's length. A failing one still writes first."""
    lines = [
        "import argparse, pathlib, sys",
        "parser = argparse.ArgumentParser()",
        'parser.add_argument("install", type=pathlib.Path)',
        'parser.add_argument("--out-dir", type=pathlib.Path)',
        'parser.add_argument("--dataset", default="aoe2")',
        "args = parser.parse_args()",
        'root = args.install / "modes/Pompeii" if args.dataset == "ror" else args.install',
        'dat = (root / "resources/_common/dat/empires2_x2_p1.dat").read_bytes()',
    ]
    for name, text in tables.items():
        lines.append(f'(args.out_dir / {name!r}).write_text({text!r} + " " + str(len(dat)) + "\\n")')
        lines.append(f'print("Wrote", {name!r})')
    if exit_code:
        lines.append(f'print("WARNING: this generator refuses", file=sys.stderr); sys.exit({exit_code})')
    (tools_dir / script).write_text("\n".join(lines) + "\n", encoding="utf-8")


class _World:
    def __init__(self, tmp_path: Path) -> None:
        self.steamapps = tmp_path / "steamapps"
        self.install = self.steamapps / "common" / "AoE2DE"
        self.dat = self.install / regen.DAT_SUBPATH
        self.dat.parent.mkdir(parents=True)
        self.dat.write_bytes(b"dat one")
        self.set_buildid("111")
        self.tools = tmp_path / "tools"
        self.tools.mkdir()
        _write_generator(self.tools, "gen_alpha.py", {"alpha.json": "alpha"})
        _write_generator(self.tools, "gen_beta.py", {"beta.json": "beta", "gamma.json": "gamma"})
        self.tables = tmp_path / "tables"
        self.stamp = tmp_path / "stamp.json"
        self.version: str | None = "9.9"
        self.day = "2026-01-02"
        self.lines: list[str] = []

    def add_ror(self, data: bytes = b"ror dat") -> Path:
        """Gives the install a Return of Rome .dat, so the default --dataset all looks at both."""
        ror_dat = self.install / regen.ROR_DAT_SUBPATH
        ror_dat.parent.mkdir(parents=True, exist_ok=True)
        ror_dat.write_bytes(data)
        return ror_dat

    def set_buildid(self, buildid: str | None) -> None:
        manifest = self.steamapps / f"appmanifest_{AOE2DE_STEAM_APP_ID}.acf"
        text = '"AppState"\n{\n\t"appid"\t\t"813780"\n' + (f'\t"buildid"\t\t"{buildid}"\n' if buildid else "") + "}\n"
        manifest.write_text(text, encoding="utf-8")

    def context(self) -> regen.Context:
        return regen.Context(
            tools_dir=self.tools,
            generators=FAKE_GENERATORS,
            genieutils_version=lambda: self.version,
            today=lambda: self.day,
            out=self.lines.append,
        )

    def run(self, *argv: str, install: Path | None = None) -> int:
        self.lines.clear()
        paths = ["--install", str(install or self.install), "--tables-dir", str(self.tables), "--stamp", str(self.stamp)]
        return regen.main([*argv, *paths], ctx=self.context())

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def stamp_data(self) -> dict:
        return json.loads(self.stamp.read_text(encoding="utf-8"))

    def written(self) -> dict[str, bytes]:
        """Every file in the tables directory plus the stamp, by name."""
        files = {path.name: path.read_bytes() for path in sorted(self.tables.glob("*"))} if self.tables.is_dir() else {}
        if self.stamp.is_file():
            files["<stamp>"] = self.stamp.read_bytes()
        return files


@pytest.fixture()
def world(tmp_path):
    return _World(tmp_path)


@pytest.fixture()
def stamped(world):
    assert world.run() == regen.EXIT_OK, world.text
    return world


# --- the real registry, tables and stamp ---------------------------------


def test_the_registry_covers_every_dat_generator():
    parsing = {
        path.name
        for path in (ROOT / "tools").glob("gen_*.py")
        if any(call in path.read_text(encoding="utf-8") for call in ("DatFile.parse(", "_game_root.parse_dat("))
    }
    registered = {script for script, _tables in regen.GENERATORS}
    assert registered == parsing, (
        f"tools/regen_game_data.py's GENERATORS and the tools/gen_*.py that parse the .dat disagree: "
        f"unregistered {sorted(parsing - registered)}, registered but not parsing {sorted(registered - parsing)}"
    )


def test_every_top_level_table_is_a_registered_output_or_a_named_non_dat_table():
    outputs = regen.outputs_of(regen.GENERATORS)
    assert len(outputs) == len(set(outputs)), "two generators claim one table"
    assert not set(outputs) & NON_DAT_TABLES
    on_disk = {path.name for path in (ROOT / "descape").glob("*.json")}
    assert on_disk == set(outputs) | NON_DAT_TABLES, (
        f"descape/*.json and the registry disagree: on disk only {sorted(on_disk - set(outputs) - NON_DAT_TABLES)}, "
        f"listed only {sorted((set(outputs) | NON_DAT_TABLES) - on_disk)}. A table a .dat generator writes joins "
        f"GENERATORS in tools/regen_game_data.py; any other joins NON_DAT_TABLES here."
    )


def test_each_committed_table_matches_its_stamp_entry():
    stamp = regen.load_stamp(regen.STAMP_PATH)
    assert stamp is not None, "tools/game_data_stamp.json is missing or unreadable: run tools/regen_game_data.py"
    outputs = regen.outputs_of(regen.GENERATORS)
    assert sorted(stamp["tables"]) == sorted(outputs), "the stamp's tables are not the registry's: run tools/regen_game_data.py"
    for name in outputs:
        assert regen.table_sha256(regen.TABLES_DIR / name) == stamp["tables"][name], (
            f"{name} changed without its stamp: run tools/regen_game_data.py --only {regen.script_for(name)} "
            f"and commit tools/game_data_stamp.json with the table"
        )


@pytest.mark.parametrize("game", [g for g in games.GAMES if g.stamp_key is not None], ids=lambda g: g.id)
def test_a_games_tables_are_the_registry_and_match_their_stamp_section(game):
    # GH #67: each other game's folder holds one copy of every generated table, and nothing else.
    outputs = regen.outputs_of(regen.GENERATORS)
    assert sorted(path.name for path in game.tables_dir.glob("*")) == sorted(outputs)
    section = regen.load_stamp(regen.STAMP_PATH)[game.stamp_key]
    assert sorted(section["tables"]) == sorted(outputs)
    for name in outputs:
        assert regen.table_sha256(game.tables_dir / name) == section["tables"][name], (
            f"{game.id}/{name} changed without its stamp: run tools/regen_game_data.py --dataset {game.id}"
        )


def test_the_stamp_is_kept_out_of_the_bundled_data_and_carries_its_fields():
    # packaging/descape.spec bundles every descape/**/*.json, so the stamp must not live there.
    assert (ROOT / "descape") not in regen.STAMP_PATH.parents
    stamp = regen.load_stamp(regen.STAMP_PATH)
    assert sorted(stamp) == ["_comment", "aoc", "aoe1", "dat", "genieutils", "hd", "refreshed", "ror", "steam_buildid", "tables"]
    assert sorted(stamp["dat"]) == ["sha256", "size"]
    assert sorted(stamp["ror"]) == ["dat", "genieutils", "refreshed", "steam_buildid", "tables"]
    # The 1999 game: _dat57.py's digest in place of genieutils-py's version, and its archives' sizes.
    assert sorted(stamp["aoc"]) == ["dat", "dat57", "install_files", "refreshed", "steam_buildid", "tables"]
    assert stamp["aoc"]["dat57"] == regen.dat57_digest(), "tools/_dat57.py changed: regenerate --dataset aoc"
    # HD Edition (TASK-431): the same, with its art folders' file counts.
    assert sorted(stamp["hd"]) == ["dat", "dat57", "folder_counts", "install_files", "refreshed", "steam_buildid", "tables"]
    assert stamp["hd"]["dat57"] == regen.dat57_digest(), "tools/_dat57.py changed: regenerate --dataset hd"
    # Age of Empires (TASK-515): _dat37.py's digest, with the _dat57.py records it reads through.
    assert sorted(stamp["aoe1"]) == ["dat", "dat37", "install_files", "refreshed", "steam_buildid", "tables"]
    assert stamp["aoe1"]["dat37"] == regen.dat37_digest(), "tools/_dat37.py or _dat57.py changed: regenerate --dataset aoe1"
    assert regen.STAMP_PATH.read_text(encoding="utf-8") == regen.stamp_text(stamp), "the stamp was edited by hand"


# --- --status ------------------------------------------------------------


def test_status_is_current_right_after_a_regeneration(stamped):
    assert stamped.run("--status") == regen.EXIT_OK
    assert stamped.lines[-1] == "game data is current"


def test_status_names_a_table_that_differs_from_the_stamp(stamped):
    (stamped.tables / "beta.json").write_text("edited by hand\n", encoding="utf-8")
    assert stamped.run("--status") == regen.EXIT_STALE
    assert "STALE beta.json: differs from the stamp" in stamped.lines
    assert not any(line.startswith("STALE") and "beta.json" not in line for line in stamped.lines)
    assert stamped.lines[-1] == "game data is stale: run tools/regen_game_data.py"


def test_status_names_the_dat_hash_when_the_install_changed(stamped):
    old = regen.dat_fingerprint(stamped.install)["sha256"]
    stamped.dat.write_bytes(b"dat two")  # same length, so only the hash moves
    new = regen.dat_fingerprint(stamped.install)["sha256"]
    assert stamped.run("--status") == regen.EXIT_STALE
    assert [line for line in stamped.lines if line.startswith("STALE")] == [f"STALE dat.sha256: install {new}, stamp {old}"]


def test_status_names_the_dat_size_too_when_it_moved(stamped):
    stamped.dat.write_bytes(b"dat one, one byte longer and more")
    assert stamped.run("--status") == regen.EXIT_STALE
    assert any(line.startswith("STALE dat.sha256:") for line in stamped.lines)
    assert "STALE dat.size: install 33, stamp 7" in stamped.lines


def test_status_names_the_buildid_when_steam_updated(stamped):
    stamped.set_buildid("222")
    assert stamped.run("--status") == regen.EXIT_STALE
    assert [line for line in stamped.lines if line.startswith("STALE")] == ["STALE steam_buildid: install 222, stamp 111"]


def test_status_does_not_compare_a_buildid_one_side_lacks(stamped):
    stamped.set_buildid(None)
    assert stamped.run("--status") == regen.EXIT_OK, stamped.text


def test_status_is_stale_without_a_stamp(world):
    assert world.run("--status") == regen.EXIT_STALE
    assert any(line.startswith("STALE") and "no readable stamp" in line for line in world.lines)


def test_status_is_stale_when_the_stamp_and_the_registry_list_different_tables(stamped):
    data = stamped.stamp_data()
    data["tables"]["delta.json"] = data["tables"].pop("gamma.json")
    stamped.stamp.write_text(regen.stamp_text(data), encoding="utf-8")
    assert stamped.run("--status") == regen.EXIT_STALE
    assert "STALE gamma.json: not in the stamp" in stamped.lines
    assert "STALE delta.json: in the stamp, but no generator writes it" in stamped.lines


def test_status_folds_crlf_so_a_windows_checkout_still_matches(stamped):
    table = stamped.tables / "alpha.json"
    table.write_bytes(table.read_bytes().replace(b"\n", b"\r\n"))
    assert stamped.run("--status") == regen.EXIT_OK, stamped.text


def test_status_cannot_tell_without_an_install(stamped, monkeypatch):
    assert regen.status(None, stamped.context()) == regen.EXIT_CANNOT
    # main() with no --install asks DEscape's own lookup, which is all this patches.
    monkeypatch.setattr(regen.asset_source, "get_de_install_path", lambda: None)
    paths = ["--tables-dir", str(stamped.tables), "--stamp", str(stamped.stamp)]
    for mode in ("--status", "--check"):
        stamped.lines.clear()
        assert regen.main([mode, *paths], ctx=stamped.context()) == regen.EXIT_CANNOT
        assert "no AoE2:DE install visible" in stamped.text


def test_status_cannot_tell_when_the_given_install_has_no_dat(stamped, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    for mode in ("--status", "--check"):
        assert stamped.run(mode, install=empty) == regen.EXIT_CANNOT
        assert stamped.lines == [f"not found: {empty / regen.DAT_SUBPATH}"]


# --- --check -------------------------------------------------------------


def test_check_is_current_and_writes_nothing(stamped):
    before = stamped.written()
    assert stamped.run("--check") == regen.EXIT_OK, stamped.text
    assert [line for line in stamped.lines if line.endswith(": identical")] == [
        "  alpha.json: identical", "  beta.json: identical", "  gamma.json: identical",
    ]
    assert "Wrote alpha.json" in stamped.lines, "a generator's own output must be echoed"
    assert stamped.written() == before


def test_check_reads_identical_tables_even_before_the_first_stamp(stamped):
    stamped.stamp.rename(stamped.stamp.with_name("stamp.moved"))
    assert stamped.run("--check") == regen.EXIT_STALE
    assert len([line for line in stamped.lines if line.endswith(": identical")]) == 3
    assert len([line for line in stamped.lines if line.startswith("STALE")]) == 1


def test_check_names_a_table_a_fresh_regeneration_would_change(stamped):
    # The generator now writes something else, and the table and stamp still agree with each other.
    _write_generator(stamped.tools, "gen_alpha.py", {"alpha.json": "alpha, revised"})
    before = stamped.written()
    assert stamped.run("--check") == regen.EXIT_STALE
    assert [line for line in stamped.lines if line.startswith("STALE")] == ["STALE alpha.json: differs from a fresh regeneration"]
    assert "  alpha.json: differs" in stamped.lines
    assert stamped.written() == before


def test_check_is_stale_when_a_generator_fails_and_prints_its_output(stamped):
    _write_generator(stamped.tools, "gen_beta.py", {"beta.json": "beta", "gamma.json": "gamma"}, exit_code=3)
    before = stamped.written()
    assert stamped.run("--check") == regen.EXIT_STALE
    assert "WARNING: this generator refuses" in stamped.lines
    assert "gen_beta.py: exited 3" in stamped.lines
    assert any(line.startswith("STALE gen_beta.py:") for line in stamped.lines)
    assert "  alpha.json: identical" in stamped.lines, "the generators that did run are still compared"
    assert stamped.written() == before


def test_keep_leaves_the_generated_tables_where_it_says(stamped, tmp_path, monkeypatch):
    monkeypatch.setattr(regen.tempfile, "tempdir", str(tmp_path))
    assert stamped.run("--check", "--keep") == regen.EXIT_OK
    kept = [line for line in stamped.lines if line.startswith("kept the generated tables in ")]
    assert len(kept) == 1
    assert sorted(path.name for path in Path(kept[0].removeprefix("kept the generated tables in ")).iterdir()) == [
        "alpha.json", "beta.json", "gamma.json",
    ]


# --- regenerating --------------------------------------------------------


def test_a_full_regeneration_writes_every_table_and_the_stamp(world):
    assert world.run() == regen.EXIT_OK, world.text
    assert (world.tables / "alpha.json").read_text(encoding="utf-8") == "alpha 7\n"
    assert world.stamp_data() == {
        "_comment": regen.STAMP_COMMENT,
        "dat": regen.dat_fingerprint(world.install),
        "steam_buildid": "111",
        "genieutils": "9.9",
        "refreshed": "2026-01-02",
        "tables": {name: regen.table_sha256(world.tables / name) for name in ("alpha.json", "beta.json", "gamma.json")},
    }
    assert world.stamp.read_text(encoding="utf-8") == regen.stamp_text(world.stamp_data())
    assert sorted(world.written()) == ["<stamp>", "alpha.json", "beta.json", "gamma.json"], "no temp file left behind"


def test_refreshed_moves_only_when_the_game_build_did(stamped):
    stamped.day = "2026-02-03"
    assert stamped.run() == regen.EXIT_OK
    assert stamped.stamp_data()["refreshed"] == "2026-01-02", "the same .dat and buildid is not a refresh"
    assert f"  {stamped.stamp}: unchanged" in stamped.lines

    stamped.set_buildid("222")
    assert stamped.run() == regen.EXIT_OK
    assert (stamped.stamp_data()["refreshed"], stamped.stamp_data()["steam_buildid"]) == ("2026-02-03", "222")

    stamped.day = "2026-03-04"
    stamped.dat.write_bytes(b"dat two!")
    assert stamped.run() == regen.EXIT_OK
    assert stamped.stamp_data()["refreshed"] == "2026-03-04"
    assert (stamped.tables / "alpha.json").read_text(encoding="utf-8") == "alpha 8\n"
    assert stamped.run("--status") == regen.EXIT_OK


def test_a_failing_generator_leaves_the_tables_and_the_stamp_untouched(stamped):
    # Both generators would change their tables, and the second one fails after writing its own.
    _write_generator(stamped.tools, "gen_alpha.py", {"alpha.json": "alpha, revised"})
    _write_generator(stamped.tools, "gen_beta.py", {"beta.json": "beta, revised", "gamma.json": "gamma"}, exit_code=3)
    before = stamped.written()
    assert stamped.run() == regen.EXIT_STALE
    assert stamped.written() == before
    assert "nothing written: gen_beta.py failed (output above)" in stamped.lines


def test_a_generator_that_exits_0_without_its_table_counts_as_failed(stamped):
    _write_generator(stamped.tools, "gen_beta.py", {"beta.json": "beta, revised"})
    before = stamped.written()
    assert stamped.run() == regen.EXIT_STALE
    assert "gen_beta.py: exited 0 without writing gamma.json" in stamped.lines
    assert stamped.written() == before


def test_only_updates_its_own_entries_and_leaves_the_rest_of_the_stamp(stamped):
    _write_generator(stamped.tools, "gen_alpha.py", {"alpha.json": "alpha, revised"})
    _write_generator(stamped.tools, "gen_beta.py", {"beta.json": "beta, revised", "gamma.json": "gamma"})
    before = stamped.stamp_data()
    stamped.day, stamped.version = "2026-02-03", "10.0"
    assert stamped.run("--only", "tools/gen_alpha") == regen.EXIT_OK, stamped.text
    after = stamped.stamp_data()
    assert after["tables"]["alpha.json"] == regen.table_sha256(stamped.tables / "alpha.json") != before["tables"]["alpha.json"]
    assert (stamped.tables / "alpha.json").read_text(encoding="utf-8") == "alpha, revised 7\n"
    assert (stamped.tables / "beta.json").read_text(encoding="utf-8") == "beta 7\n", "gen_beta.py was not selected"
    del after["tables"]["alpha.json"], before["tables"]["alpha.json"]
    assert after == before, "every other entry, refreshed and genieutils included, stays as the full run left it"
    assert "== gen_beta.py" not in stamped.lines
    assert stamped.run("--status") == regen.EXIT_OK


def test_only_refuses_when_the_dat_is_not_the_one_the_stamp_records(stamped):
    old = regen.dat_fingerprint(stamped.install)["sha256"]
    stamped.dat.write_bytes(b"dat two")
    new = regen.dat_fingerprint(stamped.install)["sha256"]
    _write_generator(stamped.tools, "gen_alpha.py", {"alpha.json": "alpha, revised"})
    before = stamped.written()
    assert stamped.run("--only", "gen_alpha.py") == regen.EXIT_STALE
    assert f"refusing --only: the install's .dat sha256 is {new}, the stamp records {old}" in stamped.lines
    assert stamped.written() == before
    assert "== gen_alpha.py" not in stamped.lines, "a refused run starts no generator"


def test_only_refuses_when_the_buildid_is_not_the_one_the_stamp_records(stamped):
    stamped.set_buildid("222")
    _write_generator(stamped.tools, "gen_alpha.py", {"alpha.json": "alpha, revised"})
    before = stamped.written()
    assert stamped.run("--only", "gen_alpha.py") == regen.EXIT_STALE
    assert "refusing --only: the install's Steam buildid is 222, the stamp records 111" in stamped.lines
    assert stamped.written() == before


def test_only_refuses_without_a_stamp_and_rejects_an_unknown_generator(world):
    assert world.run("--only", "gen_alpha.py") == regen.EXIT_STALE
    assert world.written() == {}
    with pytest.raises(SystemExit) as exit_info:
        world.run("--only", "gen_nothing.py")
    assert exit_info.value.code == regen.EXIT_CANNOT


def test_regenerating_into_another_tables_dir_needs_its_own_stamp(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        regen.main(["--tables-dir", str(tmp_path / "tables")])
    assert exit_info.value.code == regen.EXIT_CANNOT
    assert not (tmp_path / "tables").exists()


def _refused_only(world, dataset: str, refused: Path) -> None:
    """One refusal line, after all's AoE2 header; all stops there, before any RoR write."""
    header = ["=== Age of Empires II ==="] if dataset == "all" else []
    # Under all, the world has no Age of Empires, 1999 or HD Edition install, which notes say first.
    skipped = tuple(f"note: no {game.display_name} .dat (no install set)" for game in (games.AOE1, games.AOC, games.HD))
    lines = [line for line in world.lines if not line.startswith(skipped)]
    assert lines == [*header, f"refusing to write into a subscribed-mods (mods/subscribed/) folder: {refused}"]
    assert not world.tables.exists() and not world.stamp.exists()


@pytest.mark.parametrize("dataset", ["aoe2", "ror", "all"])
def test_regenerating_refuses_a_subscribed_mods_folder(world, tmp_path, dataset):
    world.add_ror()
    world.tables = tmp_path / "mods" / "subscribed" / "123_x" / "tables"
    assert world.run("--dataset", dataset) == regen.EXIT_CANNOT
    _refused_only(world, dataset, world.tables / regen.tables_subdir(games.ROR) if dataset == "ror" else world.tables)


@pytest.mark.parametrize("dataset", ["aoe2", "ror", "all"])
def test_regenerating_refuses_a_stamp_in_a_subscribed_mods_folder(world, tmp_path, dataset):
    world.add_ror()
    world.stamp = tmp_path / "Mods" / "Subscribed" / "123_x" / "stamp.json"
    assert world.run("--dataset", dataset) == regen.EXIT_CANNOT
    _refused_only(world, dataset, world.stamp)


# --- Return of Rome (GH #67) ---------------------------------------------


def test_all_regenerates_both_datasets_into_their_own_tables_and_stamp_sections(world):
    world.add_ror()
    assert world.run() == regen.EXIT_OK, world.text
    assert "=== Return of Rome ===" in world.lines
    assert (world.tables / "alpha.json").read_text(encoding="utf-8") == "alpha 7\n"
    assert (world.tables / "ror" / "alpha.json").read_text(encoding="utf-8") == "alpha 7\n"
    stamp = world.stamp_data()
    assert stamp["ror"] == {
        "dat": regen.dat_fingerprint(world.install, regen.ROR_DAT_SUBPATH),
        "steam_buildid": "111",
        "genieutils": "9.9",
        "refreshed": "2026-01-02",
        "tables": {name: regen.table_sha256(world.tables / "ror" / name) for name in ("alpha.json", "beta.json", "gamma.json")},
    }
    assert stamp["dat"] == regen.dat_fingerprint(world.install), "the AoE2 section is the top level, as before"
    assert world.run("--status") == regen.EXIT_OK, world.text


def test_a_ror_change_is_stale_only_in_its_own_section(world):
    ror_dat = world.add_ror()
    assert world.run() == regen.EXIT_OK
    ror_dat.write_bytes(b"ror dat, patched")
    assert world.run("--status") == regen.EXIT_STALE
    stale = [line for line in world.lines if line.startswith("STALE")]
    assert len(stale) == 2 and all(line.startswith("STALE dat.") for line in stale), stale
    assert world.lines.index("=== Return of Rome ===") < world.lines.index(stale[0])
    assert world.run("--status", "--dataset", "aoe2") == regen.EXIT_OK


def test_regenerating_one_dataset_keeps_the_other_section(world):
    world.add_ror()
    assert world.run() == regen.EXIT_OK
    before = world.stamp_data()
    world.dat.write_bytes(b"dat two, longer")
    assert world.run("--dataset", "aoe2") == regen.EXIT_OK
    after = world.stamp_data()
    assert after["ror"] == before["ror"]
    assert after["dat"] != before["dat"]


def test_all_without_a_ror_dat_says_so_and_looks_at_aoe2_only(world):
    assert world.run() == regen.EXIT_OK, world.text
    assert world.lines[0].startswith("note: no Return of Rome .dat at ")
    assert "ror" not in world.stamp_data()
    assert not (world.tables / "ror").exists()
    assert world.run("--dataset", "ror") == regen.EXIT_CANNOT
    assert world.lines == [f"not found: {world.install / regen.ROR_DAT_SUBPATH}"]


def test_a_registered_game_gets_its_own_dataset_tables_and_stamp_section(world):
    """The datasets are descape/games.py's registry, so a third game needs no edit here."""
    game = fake_game.fake(games.AOE2.tables_dir / "fake")
    with fake_game.registered(game):
        fake_dat = world.install / regen.dat_subpath(game)
        fake_dat.parent.mkdir(parents=True)
        fake_dat.write_bytes(b"fake dat")
        world.add_ror()
        assert world.run() == regen.EXIT_OK, world.text
        assert [line for line in world.lines if line.startswith("===")] == [
            "=== Age of Empires II ===", "=== Return of Rome ===", "=== Fake Game ===",
        ]
        before = world.stamp_data()
        assert before["fake"]["dat"] == regen.dat_fingerprint(world.install, Path("modes/Fake") / regen.DAT_SUBPATH)
        assert sorted(before["fake"]["tables"]) == sorted(path.name for path in (world.tables / "fake").glob("*"))
        assert world.run("--status") == regen.EXIT_OK, world.text

        world.dat.write_bytes(b"dat two, longer")
        assert world.run("--dataset", "aoe2") == regen.EXIT_OK, world.text
        after = world.stamp_data()
        assert (after["fake"], after["ror"]) == (before["fake"], before["ror"]), "the top level keeps every section"
        assert after["dat"] != before["dat"]
        fake_dat.unlink()
        assert world.run("--status") == regen.EXIT_OK, world.text
        assert f"note: no Fake Game .dat at {fake_dat}: skipping its tables" in world.lines[:4]
    with pytest.raises(SystemExit):
        world.run("--dataset", "fake")


# --- without genieutils-py -----------------------------------------------


def test_without_genieutils_status_still_works_and_nothing_generates(stamped, monkeypatch):
    def not_installed(name):
        raise regen.importlib.metadata.PackageNotFoundError(name)

    with monkeypatch.context() as patch:
        patch.setattr(regen.importlib.metadata, "version", not_installed)
        assert regen.genieutils_version() is None
    stamped.version = None
    before = stamped.written()
    assert stamped.run("--status") == regen.EXIT_OK, stamped.text
    for argv in (["--check"], [], ["--only", "gen_alpha.py"]):
        assert stamped.run(*argv) == regen.EXIT_CANNOT
        assert "genieutils-py is not installed" in stamped.lines[-1]
        assert not any(line.startswith("== ") for line in stamped.lines)
    assert stamped.written() == before


# --- the real install ----------------------------------------------------


@pytest.mark.corpus
@pytest.mark.slow
def test_every_generator_reproduces_its_committed_tables():
    """The oracle: all ten generators against the installed game, compared
    with the committed tables and the stamp. Same env-var-only install route
    as tests/test_unit_graphic_map.py's single-generator case."""
    from descape import asset_source

    install = asset_source.get_install_path()
    if install is None:
        pytest.skip("no AoE2:DE install visible: set AOE2DE_INSTALL_PATH to one")
    pytest.importorskip("genieutils")
    run = subprocess.run(
        [sys.executable, str(TOOL), "--check", "--install", str(install)],
        capture_output=True, text=True, timeout=600, check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr


# --- HD Edition's install (TASK-431) -------------------------------------


def test_a_game_with_its_own_install_never_reads_the_aoe2de_one(tmp_path):
    de, aoc, hd = tmp_path / "de", tmp_path / "aoc", tmp_path / "hd"
    assert regen.install_for(games.HD, de, aoc, hd) == hd and regen.install_for(games.HD, de, aoc, None) is None
    assert regen.install_for(games.AOC, de, aoc, hd) == aoc and regen.install_for(games.ROR, de, aoc, hd) == de


def test_the_hd_context_reads_dat57_and_its_own_build_id_and_folders(tmp_path):
    ctx = regen.dataset_context(regen.Context(), games.HD)
    assert (ctx.reader_key, ctx.steam_app_id, ctx.stamp_key) == ("dat57", regen.HD_STEAM_APP_ID, "hd")
    assert ctx.generator_args == ("--dataset", "hd") and "--hd-install" in ctx.install_hint
    steamapps = tmp_path / "steamapps"
    install = steamapps / "common" / "Age2HD"
    (install / regen.DAT_SUBPATH).parent.mkdir(parents=True)
    (install / regen.DAT_SUBPATH).write_bytes(b"hd dat")
    for folder, count in zip(regen.HD_COUNTED_FOLDERS, (3, 0, 2, 1), strict=True):
        (install / folder).mkdir(parents=True, exist_ok=True)
        for k in range(count):
            (install / folder / f"{k}.slp").write_bytes(b"")
    (steamapps / f"appmanifest_{AOE2DE_STEAM_APP_ID}.acf").write_text('"buildid" "111"\n', encoding="utf-8")
    (steamapps / f"appmanifest_{regen.HD_STEAM_APP_ID}.acf").write_text('"buildid" "3062235"\n', encoding="utf-8")
    fingerprint, buildid = regen._read_install(install, regen.replace(ctx, out=lambda _line: None))
    assert buildid == "3062235", "HD's own manifest, never AoE2:DE's"
    assert list(fingerprint["folder_counts"].values()) == [3, 0, 2, 1]
    assert set(fingerprint["install_files"]) == {path.as_posix() for path in regen.HD_INSTALL_FILES}
    assert regen.steam_buildid(install, None) is None


def test_an_aoe1_install_is_read_whatever_its_spelling(tmp_path):
    """As the app and the generators match it: a copy spelled `Data2/Empires.dat` or `data/terrain.drs` is not stale."""
    install = tmp_path / "aoe"
    (install / "Data2").mkdir(parents=True)
    (install / "Data2" / "Empires.dat").write_bytes(b"aoe1 dat")
    (install / "DATA").mkdir()
    for path in regen.AOE1_INSTALL_FILES:
        if path.parts[0] == "data":
            (install / "DATA" / path.name.swapcase()).write_bytes(b"12345")
    assert regen.dat_subpath(games.AOE1, install) == Path("Data2/Empires.dat")
    ctx = regen.dataset_context(regen.Context(), games.AOE1, install)
    fingerprint, _buildid = regen._read_install(install, regen.replace(ctx, out=lambda _line: None))
    assert fingerprint["size"] == len(b"aoe1 dat")
    assert fingerprint["install_files"] == {
        path.as_posix(): 5 if path.parts[0] == "data" else None for path in regen.AOE1_INSTALL_FILES
    }, "keyed by the canonical spelling, sized from the install's"


def test_an_hd_section_records_its_folder_counts_and_a_new_slp_is_a_new_build(world, tmp_path):
    """The hd section keeps `refreshed` until the art folders change."""
    hd = tmp_path / "hd_steamapps" / "common" / "Age2HD"
    (hd / regen.DAT_SUBPATH).parent.mkdir(parents=True)
    (hd / regen.DAT_SUBPATH).write_bytes(b"hd dat")
    for path in regen.HD_INSTALL_FILES:
        (hd / path).parent.mkdir(parents=True, exist_ok=True)
        (hd / path).write_bytes(b"file")
    for folder in regen.HD_COUNTED_FOLDERS:
        (hd / folder).mkdir(parents=True, exist_ok=True)
    x2 = hd / regen.HD_COUNTED_FOLDERS[2]
    (x2 / "8.slp").write_bytes(b"")
    assert world.run("--dataset", "hd", "--hd-install", str(hd)) == regen.EXIT_OK, world.text
    section = world.stamp_data()["hd"]
    assert section["folder_counts"][regen.HD_COUNTED_FOLDERS[2].as_posix()] == 1 and section["refreshed"] == "2026-01-02"
    assert "folder_counts" not in section["dat"] and "dat57" in section
    world.day = "2026-02-03"
    assert world.run("--dataset", "hd", "--hd-install", str(hd)) == regen.EXIT_OK
    assert world.stamp_data()["hd"]["refreshed"] == "2026-01-02", "the same files are not a refresh"
    (x2 / "6000.slp").write_bytes(b"")
    assert world.run("--status", "--dataset", "hd", "--hd-install", str(hd)) == regen.EXIT_STALE
    assert [line for line in world.lines if line.startswith("STALE")] == [
        f"STALE folder_counts.{regen.HD_COUNTED_FOLDERS[2].as_posix()}: install 2, stamp 1",
    ]
    assert world.run("--dataset", "hd", "--hd-install", str(hd)) == regen.EXIT_OK
    assert world.stamp_data()["hd"]["refreshed"] == "2026-02-03"


def test_hd_install_path_reads_its_variable(tmp_path, monkeypatch):
    monkeypatch.setenv(regen.HD_INSTALL_ENV, str(tmp_path))
    assert regen.hd_install_path(tmp_path / "no-config.yaml") == tmp_path
    monkeypatch.setenv(regen.HD_INSTALL_ENV, str(tmp_path / "missing"))
    assert regen.hd_install_path(tmp_path / "no-config.yaml") is None
