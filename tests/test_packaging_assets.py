"""Default-tier guard for the packaging assets committed for the Linux
AppImage build. Deliberately does NOT copy tests/test_config_example.py's byte-identity
drift-guard pattern: asserting the committed PNG equals
tools/gen_app_icon.py's output would make the follow-up "swap the
placeholder for real artwork" fail this test. Assert properties only, so
real art can drop in without touching anything else.
"""

from __future__ import annotations

import configparser
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def test_app_icon_is_256x256_rgba_png() -> None:
    icon_path = ROOT / "descape" / "app_icon.png"
    assert icon_path.is_file(), f"{icon_path} is missing -- run tools/gen_app_icon.py"
    with Image.open(icon_path) as img:
        img.load()
        assert img.format == "PNG"
        assert img.size == (256, 256)
        assert img.mode == "RGBA"


def _run_spec(monkeypatch, platform: str) -> tuple[dict, dict]:
    """Run packaging/descape.spec under `platform` with PyInstaller stubbed: (EXE kwargs, collect_data_files kwargs by package)."""
    collected: dict = {}
    hooks = ModuleType("PyInstaller.utils.hooks")
    hooks.collect_data_files = lambda package, **kwargs: collected.setdefault(package, kwargs) and []
    hooks.collect_submodules = lambda *args, **kwargs: []
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "platform", platform)
    exe_args = {}

    def exe(*args, **kwargs):
        exe_args.update(kwargs)

    runpy.run_path(str(ROOT / "packaging" / "descape.spec"), init_globals={
        "SPECPATH": str(ROOT / "packaging"),
        "Analysis": lambda *args, **kwargs: SimpleNamespace(pure=[], scripts=[], binaries=[], datas=[]),
        "PYZ": lambda *args: None,
        "EXE": exe,
        "COLLECT": lambda *args, **kwargs: None,
    })
    return exe_args, collected


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_frozen_exe_icon_is_windows_only(monkeypatch, platform):
    exe_args, _ = _run_spec(monkeypatch, platform)
    assert exe_args["icon"] == (str(ROOT / "descape" / "app_icon.png") if platform == "win32" else None)


@pytest.mark.parametrize(("platform", "kept"), [("win32", {"xs-check.exe"}), ("linux", {"xs-check"}), ("darwin", set())])
def test_the_bundle_keeps_only_its_own_platforms_xs_check(monkeypatch, platform, kept):
    """Map Analysis's XS check runs the bundled binary; a missing one makes it unavailable in the frozen app."""
    with monkeypatch.context() as patch:
        _, collected = _run_spec(patch, platform)
    excludes = collected["AoE2ScenarioParser"]["excludes"]
    hooks = pytest.importorskip("PyInstaller.utils.hooks")
    names = {Path(src).name for src, dest in hooks.collect_data_files("AoE2ScenarioParser", excludes=excludes) if "xs-check" in dest}
    assert names == kept
    assert any(Path(src).name == "structure.json" for src, _ in hooks.collect_data_files("AoE2ScenarioParser", excludes=excludes))


def test_windows_icon_conversion_preserves_pixels_and_sizes(tmp_path):
    # PyInstaller's PNG conversion is Pillow's default ICO save, with no size options.
    icon_path = tmp_path / "app_icon.ico"
    with Image.open(ROOT / "descape" / "app_icon.png") as source:
        source.save(icon_path)
        with Image.open(icon_path) as icon:
            assert icon.ico.sizes() == {(n, n) for n in (16, 24, 32, 48, 64, 128, 256)}
            assert icon.convert("RGBA").tobytes() == source.convert("RGBA").tobytes()


def test_desktop_file_has_required_keys() -> None:
    desktop_path = ROOT / "packaging" / "DEscape.desktop"
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.read(desktop_path)
    assert "Desktop Entry" in parser
    section = parser["Desktop Entry"]
    for key in ("Type", "Name", "Exec", "Icon", "Categories"):
        assert section.get(key, "").strip(), f"DEscape.desktop missing key {key!r}"


def test_frozen_self_check_lists_every_legacy_structure() -> None:
    """entry_frozen's self-check names each legacy band it expects bundled; a band added under
    descape/versions/legacy/ without its entry goes unchecked in the frozen build (1.15 and
    3.13 were, TASK-516). Read by AST: importing the entry point runs nothing it shouldn't."""
    import ast

    tree = ast.parse((ROOT / "packaging" / "entry_frozen.py").read_text(encoding="utf-8"))

    def listed(name: str) -> list[str]:
        return next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets)
        )

    legacy = ROOT / "descape" / "versions" / "legacy"
    assert sorted(listed("_LEGACY_VERSIONS")) == sorted(p.parent.name[1:] for p in legacy.glob("v*/structure.json"))
    # A band whose vocabulary check names no shipped conditions.json fails every frozen leg's self-check.
    assert sorted(listed("_LEGACY_TRIGGER_VERSIONS")) == sorted(
        p.parent.name[1:] for p in legacy.glob("v*/conditions.json")
    )


def test_xs_check_licence_names_its_source_and_carries_the_gpl(tmp_path):
    """The xs-check binary has no dist-info, so the dist-info walk alone would ship it without a licence."""
    from descape.xs_check import TESTED_VERSION
    from tools import collect_licenses

    text = collect_licenses.collect_xs_check(tmp_path).read_text(encoding="utf-8")
    assert "https://github.com/Divy1211/xs-check" in text and "v" + ".".join(map(str, TESTED_VERSION)) in text
    assert "GNU GENERAL PUBLIC LICENSE" in text and "Version 3" in text
