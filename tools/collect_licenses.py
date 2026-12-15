#!/usr/bin/env python3
"""Walks a venv's installed-package metadata and copies each package's
license text into an output directory, for bundling into a frozen
distribution's AppDir/dist tree (GPL-3.0 requires carrying the license
texts of bundled dependencies). Reusable across platforms -- not
AppImage-specific -- so it lives in tools/, not packaging/.

    .venv/bin/python3 tools/collect_licenses.py --out build/AppDir/usr/share/doc/DEscape/third-party
"""

from __future__ import annotations

import argparse
import re
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_LICENSE_FILE_RE = re.compile(r"^(LICENSE|COPYING)([._-].*)?$", re.IGNORECASE)


def _dist_name(dist_info: Path) -> str:
    # "PyQt5-5.15.11.dist-info" -> "PyQt5"
    return dist_info.name.removesuffix(".dist-info").rsplit("-", 1)[0]


def _license_files(dist_info: Path) -> list[Path]:
    # PEP 639 wheels put license files under dist-info/licenses/ instead of
    # dist-info's own top level (numpy, Pillow both do this now).
    licenses_dir = dist_info / "licenses"
    search_dirs = [dist_info, licenses_dir] if licenses_dir.is_dir() else [dist_info]
    found = []
    for d in search_dirs:
        found += [p for p in d.rglob("*") if p.is_file() and _LICENSE_FILE_RE.match(p.name)]
    return found


def _license_from_metadata(dist_info: Path) -> str | None:
    metadata = dist_info / "METADATA"
    if not metadata.is_file():
        return None
    text = metadata.read_text(errors="replace")
    for line in text.splitlines():
        if line.startswith("License:") and line.split(":", 1)[1].strip():
            return line
        if line.startswith("Classifier: License ::"):
            return line
    return None


def collect(site_packages: Path, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    for dist_info in sorted(site_packages.glob("*.dist-info")):
        name = _dist_name(dist_info)
        license_files = _license_files(dist_info)
        if license_files:
            for src in license_files:
                dest = out_dir / f"{name}-{src.name}"
                dest.write_bytes(src.read_bytes())
            continue
        classifier = _license_from_metadata(dist_info)
        if classifier is not None:
            (out_dir / f"{name}-LICENSE.txt").write_text(classifier + "\n")
        else:
            missing.append(name)
    return missing


def collect_xs_check(out_dir: Path) -> Path:
    """xs-check ships inside AoE2ScenarioParser's wheel with no dist-info of its own."""
    from descape.xs_check import TESTED_VERSION

    tag = "v" + ".".join(map(str, TESTED_VERSION))
    header = (
        "xs-check, the XS linter bundled with AoE2ScenarioParser and run by DEscape's Map Analysis.\n"
        f"By Alian713, https://github.com/Divy1211/xs-check (tag {tag}), licensed GPL-3.0:\n\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "xs-check-LICENSE"
    dest.write_text(header + (ROOT / "LICENSE").read_text(encoding="utf-8"), encoding="utf-8")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_site_packages = ROOT / ".venv" / "lib" / "python3.11" / "site-packages"
    parser.add_argument("--site-packages", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 if any package has neither license text nor a classifier",
    )
    args = parser.parse_args()

    site_packages = args.site_packages
    if site_packages is None:
        # No --site-packages given: use the checked-in .venv if there is one,
        # otherwise fall back to whatever interpreter is running this script
        # (e.g. a bare `python3` on a CI runner with no .venv at all).
        site_packages = default_site_packages if default_site_packages.is_dir() else Path(sysconfig.get_paths()["purelib"])

    if not site_packages.is_dir():
        raise SystemExit(f"no such site-packages dir: {site_packages}")

    missing = collect(site_packages, args.out)
    if sys.platform != "darwin":  # packaging/descape.spec ships no xs-check there
        collect_xs_check(args.out)
    if missing:
        print("collect_licenses: no license text or classifier found for:", ", ".join(missing), file=sys.stderr)
        if args.strict:
            return 1
    print(f"collect_licenses: wrote license texts to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
