"""A broken pin checker would pass tools/ci_parity.sh on a drifted venv, so it stays quick."""

from __future__ import annotations

from importlib import metadata

from tools import check_venv_pins


def _chain(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "requirements.txt").write_text("Foo_Bar.Baz==1.2  # pinned\nfloaty\ntabbed==4.0\t# tab comment\n")
    (tmp_path / "requirements-dev.txt").write_text(
        "# comment==9.9\n"
        "qux==2.0 ; python_version >= '3.8'\n"
        "winonly==306 ; sys_platform == 'nonesuch'\n"
        "ranged~=1.0\n"
        "arbitrary===1.0\n"
        "wild==1.0.*\n"
        "-r sub/build.txt\n"
    )
    (tmp_path / "sub" / "build.txt").write_text("-r native.txt\n")
    (tmp_path / "sub" / "native.txt").write_text("deep==3.1\n")
    return check_venv_pins.walk([tmp_path / n for n in check_venv_pins.TOP_FILES])


def _lookup(versions):
    def version(name):
        key = check_venv_pins.normalize(name)
        if key not in versions:
            raise metadata.PackageNotFoundError(name)
        return versions[key]

    return version


def test_walk_resolves_includes_relative_to_their_file(tmp_path):
    files = _chain(tmp_path)
    assert (tmp_path / "sub" / "native.txt").resolve() in files
    assert len(files) == 4


def test_only_active_exact_pins_are_collected(tmp_path):
    found = check_venv_pins.pins(_chain(tmp_path))
    assert sorted(found) == ["deep", "foo-bar-baz", "qux", "tabbed"]


def test_matching_venv_passes_by_version_not_text(tmp_path):
    ok = _lookup({"foo-bar-baz": "1.2.0", "qux": "2.0", "deep": "3.1", "tabbed": "4.0"})
    assert check_venv_pins.mismatches(_chain(tmp_path), ok) == []


def test_wrong_and_missing_versions_are_reported(tmp_path):
    drifted = _lookup({"foo-bar-baz": "1.3", "qux": "2.0", "tabbed": "4.0"})
    assert check_venv_pins.mismatches(_chain(tmp_path), drifted) == [
        "Foo_Bar.Baz: pinned 1.2, installed 1.3",
        "deep: pinned 3.1, installed none",
    ]


def test_a_broken_chain_exits_2_not_1(tmp_path):
    (tmp_path / "requirements.txt").write_text("-r missing.txt\n")
    (tmp_path / "requirements-dev.txt").write_text("")
    assert check_venv_pins.main([], root=tmp_path) == 2
