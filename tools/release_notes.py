#!/usr/bin/env python3
"""Prints a GitHub Release body for a tag: a guide to which attached file to
download, the tag's CHANGELOG.md section collapsed in a <details> block, plus
a footer covering GPL-3.0 Corresponding Source. The release job pipes this
straight into `body_path` for softprops/action-gh-release.

The guide names every file `.github/workflows/build-leg.yml` uploads. The
release job runs only when every build leg passed, so each platform's file is
always attached.

    python3 tools/release_notes.py v0.4
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from descape.changelog import section_for

_FOOTER = """\
---

**Corresponding Source (GPL-3.0):** this release's source is the auto-generated \
"Source code" archive GitHub attaches to this same tag below. Bundled \
dependency versions (PyQt5, AoE2ScenarioParser, and the rest) are pinned in \
`requirements.txt` and `packaging/requirements-build.txt` at that tag, and are \
each installable from PyPI at those exact versions.\
"""


# Not help_guide.REPO_URL: importing descape.help_guide needs PyYAML, which the bare release job lacks.
_REPO_URL = "https://github.com/Combinebobnt/DEscape"


def download_guide(version: str) -> str:
    """Which attached file is what and the steps to start each, worded as README.md's Download section."""
    name = f"DEscape-{version}"
    readme = f"{_REPO_URL}/blob/v{version}/README.md"
    windows = (
        f"- **Windows (64-bit):** `{name}-windows-x86_64.zip`. Right-click it,"
        " choose Extract All, then open the `DEscape` folder it extracts and run"
        " `DEscape.exe`, keeping the rest of the folder beside it. The build is not"
        ' code-signed, so the first time Windows may say "Windows protected your PC":'
        " choose More info, then Run anyway. A console window opens alongside the"
        " editor; that is expected."
    )
    linux = (
        "- **Linux on a 64-bit Intel or AMD PC** (glibc 2.28 or newer: Ubuntu 20.04,"
        f" Debian 10, RHEL 8 or later): `{name}-x86_64.AppImage`, a single file. Make it"
        f" executable (`chmod +x {name}-x86_64.AppImage`, or tick Allow executing in its"
        " file properties) and run it. It needs `libfuse2` (`sudo apt install libfuse2`"
        f" on Debian/Ubuntu); without it, run `./{name}-x86_64.AppImage"
        " --appimage-extract-and-run`, or download"
        f" `{name}-linux-x86_64.tar.gz` instead, extract it and run `DEscape` in the"
        " `DEscape` folder."
    )
    macos = (
        f"- **Mac with Apple Silicon (M1 or later):** `{name}-macos-arm64.tar.gz`."
        " Open it to unpack the `DEscape` folder and run `DEscape` inside it. The build"
        " is not signed or notarized, so macOS blocks the first start: allow it under"
        " System Settings > Privacy & Security > Open Anyway, or run"
        " `xattr -dr com.apple.quarantine DEscape` on the unpacked folder. Not yet"
        " tried on a real Mac."
    )
    other = (
        "- **Anything else** (an Intel Mac, Linux on ARM, an older Linux): run it from"
        f" source, as the [README]({readme}#setup) describes."
    )
    rest = (
        "You don't need the other files: the two Source code archives (zip, tar.gz)"
        " are the program's source, attached by GitHub."
    )
    return f"### Which file do I download?\n\n{windows}\n{linux}\n{macos}\n{other}\n\n{rest}"


def render(version: str) -> str:
    """The Release body for `version`; raises ValueError if CHANGELOG.md has no such section."""
    body = section_for(version)
    # GitHub strips `style`, so a fixed-height scroll box isn't possible; <details> collapses instead.
    # The blank line after </summary> is what makes GitHub render the body as markdown.
    return (
        f"{download_guide(version)}\n\n"
        f"<details>\n<summary><b>Full changelog for v{version}</b> (click to expand)</summary>\n\n"
        f"{body.strip()}\n\n</details>\n\n{_FOOTER}\n"
    )


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: release_notes.py <tag>", file=sys.stderr)
        return 1

    try:
        print(render(sys.argv[1].removeprefix("v")), end="")
    except ValueError as exc:
        print(f"release_notes: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
