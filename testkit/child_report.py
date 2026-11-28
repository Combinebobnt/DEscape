"""Failure message for a test that runs `viewer.main()` in a child process.

main()'s `install_crash_hooks()` sends a Python traceback to
`<config dir>/crashes/crash-*.txt` and a native fault to
`crashes/faulthandler.log`, so neither reaches the child's stderr. Run the
child as `sys.executable -u -X faulthandler` and assert with this message,
so a dying child shows its returncode, its output and those files.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def child_report(proc: subprocess.CompletedProcess, crash_dir: Path) -> str:
    parts = [f"returncode {proc.returncode}", f"stdout tail:\n{proc.stdout[-2000:]}", f"stderr tail:\n{proc.stderr[-2000:]}"]
    dumps = sorted(crash_dir.glob("*")) if crash_dir.is_dir() else []
    parts.extend(f"{path.name}:\n{path.read_text(encoding='utf-8', errors='replace')[-4000:]}" for path in dumps)
    return "\n".join(parts)
