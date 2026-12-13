"""Every tool that writes a scenario file without write_scenario() refuses a
path in a subscribed-mods (mods/subscribed/) folder, as written or resolved
through a symlink (the AGENTS.md hard rule). Each case aims through a
directory symlink whose own path lacks those parts, so only the resolved
check holds. A Proton compatdata/ prefix is writable (the game profile).
A bench's report outputs are held to the same refusal, so these stay in the
quick suite while the benches' own tests run in the full suite.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from descape.scenario_io import BLANK_TEMPLATE_PATH, names_workshop_subscribed
from descape.scenario_write import WriteBlockedError
from tools import bench_gui_zoom as bz

import conftest


def _linked_subscribed_dir(tmp_path: Path) -> tuple[Path, Path]:
    real = tmp_path / "mods" / "subscribed" / "12345"
    real.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    assert not names_workshop_subscribed(link)  # else this passes without the resolve
    return real, link


@pytest.mark.parametrize("tool", ["gen_v159_fixture", "gen_units_fixture", "gen_trigger_fixture", "gen_blank_template"])
@conftest.requires_symlinks
def test_a_fixture_generator_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch, tool) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module(tool)
    monkeypatch.setattr(sys, "argv", [tool, "--out", str(link / "sub" / "f.aoe2scenario")])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []  # neither the file nor its parent's mkdir


@conftest.requires_symlinks
def test_gen_test_map_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    """--no-bisect: without it main() also writes the bisect set into build/, whatever --out says."""
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("gen_test_map")
    out = link / "sub" / "f.aoe2scenario"
    monkeypatch.setattr(sys, "argv", ["gen_test_map", "--no-bisect", "--out", str(out)])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []
    with pytest.raises(WriteBlockedError):
        module._write(out, b"x")  # the per-file guard behind main()'s early refusal
    assert list(real.iterdir()) == []


@conftest.requires_symlinks
def test_gen_blank_maps_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("gen_blank_maps")
    monkeypatch.setattr(sys, "argv", ["gen_blank_maps", "--out", str(link / "out"), "--sizes", "120"])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []


@conftest.requires_symlinks
def test_gen_resize_pair_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("gen_resize_pair")
    monkeypatch.setattr(
        sys, "argv", ["gen_resize_pair", "--source", str(BLANK_TEMPLATE_PATH), "--out", str(link / "out")]
    )

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []


@conftest.requires_symlinks
def test_gen_convert_pair_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("gen_convert_pair")
    source = conftest.ROOT / "tests" / "fixtures" / "blank_120x120_v158.aoe2scenario"
    monkeypatch.setattr(sys, "argv", ["gen_convert_pair", "--source", str(source), "--out", str(link / "out")])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []


@conftest.requires_symlinks
def test_gen_unit_state_pair_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("gen_unit_state_pair")
    monkeypatch.setattr(sys, "argv", ["gen_unit_state_pair", "--out", str(link / "out")])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []


def test_a_fixture_generator_writes_into_a_compatdata_folder(tmp_path, monkeypatch) -> None:
    profile = tmp_path / "compatdata" / "813780"
    module = conftest.load_verify_module("gen_units_fixture")
    monkeypatch.setattr(sys, "argv", ["gen_units_fixture", "--out", str(profile / "f.aoe2scenario")])

    module.main()  # raises on a refusal or a failed read-back
    assert [p.name for p in profile.iterdir()] == ["f.aoe2scenario"]


@pytest.mark.parametrize(
    "tool",
    [
        "gen_building_place_pair",
        "gen_gh206_pair",
        "gen_gh152_pair",
        "gen_gh187_pair",
        "gen_gh330_pair",
        "gen_ship_sails_pair",
        "gen_task531_pair",
        "gen_unit_art_probe",
        "gen_task532_pair",
        "gen_team_tint_pair",
        "gen_layer_passability_probe",
    ],
)
@conftest.requires_symlinks
def test_a_building_pair_generator_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch, tool) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module(tool)
    monkeypatch.setattr(sys, "argv", [tool, "--source", str(BLANK_TEMPLATE_PATH), "--out", str(link / "out")])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []


@conftest.requires_symlinks
def test_the_layer_probe_writes_and_reloads_then_refuses_a_linked_subscribed_game_folder(tmp_path, monkeypatch) -> None:
    """The probe's own reload check passes; --to-game's copy (a plain copyfile) has only its own refusal."""
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("gen_layer_passability_probe")
    monkeypatch.setattr(module, "game_folder", lambda: link / "scenario")
    source = Path(__file__).parent / "fixtures" / "real_blank_240x240.aoe2scenario"
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["gen_layer_passability_probe", "--source", str(source), "--out", str(out), "--to-game"]
    )

    with pytest.raises(WriteBlockedError):
        module.main()  # SystemExit on a failed reload check, before the copy
    assert [p.name for p in out.iterdir()] == [module.OUT_NAME]
    assert list(real.iterdir()) == []


@conftest.requires_symlinks
def test_gen_swap_players_probe_make_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("gen_swap_players_probe")
    monkeypatch.setattr(sys, "argv", ["gen_swap_players_probe", "make", "--out", str(link / "out")])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []


@conftest.requires_symlinks
def test_gen_blank_maps_refuses_a_linked_output_file(tmp_path, monkeypatch) -> None:
    """--out itself is clean; only the per-size file inside it links into mods/subscribed/."""
    real, _link = _linked_subscribed_dir(tmp_path)
    target = real / "x.aoe2scenario"
    target.write_bytes(b"keep")
    out = tmp_path / "out"
    out.mkdir()
    (out / "blank_120x120.aoe2scenario").symlink_to(target)
    module = conftest.load_verify_module("gen_blank_maps")
    monkeypatch.setattr(sys, "argv", ["gen_blank_maps", "--out", str(out), "--sizes", "120"])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert target.read_bytes() == b"keep"


@conftest.requires_symlinks
def test_strip_units_refuses_a_file_in_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    shutil.copyfile(BLANK_TEMPLATE_PATH, real / "map.aoe2scenario")
    before = (real / "map.aoe2scenario").read_bytes()
    module = conftest.load_verify_module("strip_units")
    monkeypatch.setattr(sys, "argv", ["strip_units", str(link / "map.aoe2scenario")])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert (real / "map.aoe2scenario").read_bytes() == before
    assert [p.name for p in real.iterdir()] == ["map.aoe2scenario"]


@conftest.requires_symlinks
def test_legacy_oracle_pairs_refuses_a_linked_subscribed_folder(tmp_path, monkeypatch) -> None:
    real, link = _linked_subscribed_dir(tmp_path)
    module = conftest.load_verify_module("legacy_oracle_pairs")
    source = str(conftest.ROOT / "tests" / "fixtures" / "blank_120x120_v158.aoe2scenario")
    monkeypatch.setattr(sys, "argv", ["legacy_oracle_pairs", source, "--out", str(link / "out")])

    with pytest.raises(WriteBlockedError):
        module.main()
    assert list(real.iterdir()) == []


# tools/bench_gui_zoom.py's output guard: every report path it writes, checked before the child runs.


@pytest.mark.parametrize("flag", ["--json", "--out-dir", "--stall-dump"])
@pytest.mark.parametrize("kind", ["direct", "mixed-case", "resolved-link", "loop"])
def test_output_guard_refuses_before_spawn_or_truncation(monkeypatch, tmp_path, flag, kind):
    protected = tmp_path / ("MoDs" if kind == "mixed-case" else "mods") / (
        "SuBsCrIbEd" if kind == "mixed-case" else "subscribed"
    )
    if kind == "loop":
        dest = tmp_path / "loop"
        dest.symlink_to("loop", target_is_directory=True)
    elif kind == "resolved-link":
        protected.mkdir(parents=True)
        dest = tmp_path / "alias"
        dest.symlink_to(protected, target_is_directory=True)
    else:
        dest = protected
    if flag == "--json":
        dest = dest / "raw.json"
    sentinel = tmp_path / "existing.json"
    sentinel.write_text("do not truncate\n")
    argv = ["bench_gui_zoom.py", "--style", "Flat", "--sprites", "off", "--pass", "notch", flag, str(dest)]
    if flag in ("--out-dir", "--stall-dump"):
        argv += ["--json", str(sentinel)]
    monkeypatch.setattr(bz.sys, "argv", argv)
    monkeypatch.setenv("DISPLAY", ":test")

    def forbidden(*args, **kwargs):
        raise AssertionError("benchmark spawned before output refusal")

    monkeypatch.setattr(bz.subprocess, "run", forbidden)
    with pytest.raises(SystemExit) as exc:
        bz.main()
    assert exc.value.code == 2 and sentinel.read_text() == "do not truncate\n"
    if protected.exists():
        assert not list(protected.iterdir()), "the guard test must never write protected output"


def test_output_guard_checks_derived_report_paths_before_spawn(monkeypatch, tmp_path):
    monkeypatch.setenv("DISPLAY", ":test")
    monkeypatch.setattr(bz.sys, "argv", ["bench_gui_zoom.py", "--out-dir", str(tmp_path),
                                       "--style", "mods/subscribed/Flat", "--sprites", "off"])

    def forbidden(*args, **kwargs):
        raise AssertionError("benchmark spawned for a protected derived report path")

    monkeypatch.setattr(bz.subprocess, "run", forbidden)
    with pytest.raises(SystemExit):
        bz.main()


def test_output_guard_rechecks_a_destination_changed_during_the_child(monkeypatch, tmp_path):
    from types import SimpleNamespace

    safe = tmp_path / "safe"
    safe.mkdir()
    protected = tmp_path / "mods" / "subscribed"
    protected.mkdir(parents=True)
    alias = tmp_path / "output"
    alias.symlink_to(safe, target_is_directory=True)
    monkeypatch.setenv("DISPLAY", ":test")
    monkeypatch.setattr(bz.sys, "argv", ["bench_gui_zoom.py", "--style", "Flat", "--sprites", "off",
                                       "--pass", "notch", "--out-dir", str(alias)])

    def run(*args, **kwargs):
        alias.unlink()
        alias.symlink_to(protected, target_is_directory=True)
        return SimpleNamespace(stdout="", returncode=0)

    def no_write(*args, **kwargs):
        raise AssertionError("write attempted before revalidating the changed destination")

    monkeypatch.setattr(bz.subprocess, "run", run)
    monkeypatch.setattr(bz.Path, "write_text", no_write)
    with pytest.raises(SystemExit):
        bz.main()
    assert not list(safe.iterdir()) and not list(protected.iterdir())


def test_output_guard_uses_the_selected_root_before_any_child_import(tmp_path):
    import os
    import subprocess
    import sys

    root = tmp_path / "selected"
    package = root / "descape"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "scenario_io.py").write_text(
        "def is_workshop_subscribed(path):\n    raise RuntimeError('SELECTED_ROOT_GUARD')\n"
    )
    testkit = root / "testkit"
    testkit.mkdir()
    (testkit / "__init__.py").write_text("raise RuntimeError('CHILD_IMPORT_REACHED')\n")
    dest = tmp_path / "raw.json"
    proc = subprocess.run([sys.executable, bz.__file__, "--root", str(root), "--json", str(dest),
                           "--child", "Flat,off"], capture_output=True, text=True, timeout=15,
                          env={**os.environ, "DISPLAY": ":test"}, check=False)
    assert proc.returncode == 2 and "SELECTED_ROOT_GUARD" in proc.stderr
    assert "CHILD_IMPORT_REACHED" not in proc.stderr and not dest.exists()


def test_output_guard_refuses_a_preimported_wrong_checkout(monkeypatch, tmp_path):
    args = bz.build_parser().parse_args(["--root", str(tmp_path), "--json", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit):
        bz._validate_outputs(args, [], bz.build_parser())
