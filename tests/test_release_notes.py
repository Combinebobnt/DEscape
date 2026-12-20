from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import pytest

from descape import changelog
from tools import release_notes

_SAMPLE = """\
# Changelog

## [0.4] - 2026-09-07

### Added

- A Cliff tool in Terrain mode.

## [0.3] - 2026-08-15

### Fixed

- An older fix.
"""


@pytest.fixture()
def sample_changelog(tmp_path, monkeypatch):
    (tmp_path / "CHANGELOG.md").write_text(_SAMPLE, encoding="utf-8")
    monkeypatch.setattr(changelog, "ROOT", tmp_path)
    return tmp_path


def test_section_is_collapsed_and_footer_is_not(sample_changelog):
    notes = release_notes.render("0.4")
    opened, closed = notes.index("<details>"), notes.index("</details>")
    assert notes.startswith("### Which file do I download?\n")
    assert "\n\n<details>\n<summary><b>Full changelog for v0.4</b>" in notes
    assert opened < notes.index("- A Cliff tool in Terrain mode.") < closed
    assert closed < notes.index("**Corresponding Source (GPL-3.0):**")
    assert "An older fix." not in notes


def test_blank_lines_keep_markdown_rendering(sample_changelog):
    # GitHub renders a <details> body as markdown only after a blank line, and a "---"
    # straight under a text line would become a heading instead of a rule.
    notes = release_notes.render("0.4")
    assert "</summary>\n\n### Added" in notes
    assert "in Terrain mode.\n\n</details>\n\n---\n" in notes


def _uploaded_names(version: str) -> set[str]:
    # The release attaches build-leg.yml's upload paths for every build.yml matrix label.
    root = Path(release_notes.ROOT)
    leg = (root / ".github/workflows/build-leg.yml").read_text(encoding="utf-8")
    labels = re.findall(r"label:\s*([\w-]+)", (root / ".github/workflows/build.yml").read_text(encoding="utf-8"))
    block = leg[leg.index("name: DEscape-${{ inputs.label }}"):]
    paths = re.findall(r"^\s+(DEscape-.+?)\s*$", block.split("retention-days")[0], re.MULTILINE)
    appimage = re.search(r'^OUT="dist/(.+)"$', (root / "packaging/build_appimage.sh").read_text(encoding="utf-8"), re.MULTILINE)
    assert labels and paths and appimage
    names = set()
    for path in paths:
        if "*" in path:
            built = appimage.group(1).replace("${VERSION}", version)
            assert fnmatch.fnmatch(built, path), built
            names.add(built)
            continue
        for label in labels:
            # Each leg makes only one archive kind: a zip on Windows, a tar.gz elsewhere.
            if path.endswith(".zip") == label.startswith("windows"):
                names.add(path.replace("${{ env.VERSION }}", version).replace("${{ inputs.label }}", label))
    return names


def test_guide_names_every_uploaded_file(sample_changelog):
    guide = release_notes.download_guide("0.4")
    assert set(re.findall(r"DEscape-0\.4-[\w.-]*\w", guide)) == _uploaded_names("0.4")
    assert release_notes.render("0.4").startswith(guide)


def test_unknown_version_raises(sample_changelog):
    with pytest.raises(ValueError):
        release_notes.render("0.9")


def test_main_prints_render(sample_changelog, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["release_notes.py", "v0.4"])
    assert release_notes.main() == 0
    assert capsys.readouterr().out == release_notes.render("0.4")
