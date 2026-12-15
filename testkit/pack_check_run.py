"""Runs one review pack generator's `--check` under isolated settings, as
tests/test_review_pack_checks.py's child process.

    python -m testkit.pack_check_run --config-dir D tools/gen_x_review_pack.py [args]

It points descape.settings (and asset_source's config) at D before the tool
imports anything, then runs the tool's own main() with its args plus
`--check`, so the tool's setup (install guards, game activation, settings
pins) runs as in a hand run. The caller passes the environment: the install
as AOE2DE_INSTALL_PATH, and whatever else the row opts in.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("tool", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args(argv)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT))
    from testkit import settings_isolation

    ns.config_dir.mkdir(parents=True, exist_ok=True)
    settings_isolation.isolate_settings(ns.config_dir)
    tool = ns.tool if ns.tool.is_absolute() else ROOT / ns.tool
    sys.argv = [str(tool), *ns.args, "--check"]
    runpy.run_path(str(tool), run_name="__main__")


if __name__ == "__main__":
    main()
