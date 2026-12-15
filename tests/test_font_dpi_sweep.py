"""Re-runs the `font_sensitive` wrap/fit checks at a range of font DPIs.

testkit/qt_window.ensure_qapp() pins the test font and DPI so the default
tier's outcome does not depend on the machine. This sweep keeps that pin from
hiding real-world font variety: 120 is Windows 125% scaling, 144 is 150%.

QT_FONT_DPI is read once, at QApplication startup, and the process holds one
QApplication, so each DPI runs in its own subprocess. This module is not
itself `font_sensitive`, so the subprocess cannot recurse into it.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from testkit.qt_window import FONT_DPI_OVERRIDE_ENV, PYQT5_AVAILABLE

ROOT = Path(__file__).resolve().parent.parent
_GROUP = "font_dpi_sweep"

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not PYQT5_AVAILABLE, reason="PyQt5 not importable"),
    # Under --dist loadgroup, one worker runs every case, so sweep_runs starts its children once.
    pytest.mark.xdist_group(_GROUP),
]

# macOS runs 3/4 of each (testkit.qt_window._qt_font_dpi); only 110 rounds (82), leaving Fusion 0.6% small there.
_SWEPT = (72, 96, 100, 110, 120, 144, 168)
_TIMEOUT_S = 600


def _xdist_suffixes_on_worker() -> bool:
    # xdist 3.9 moved the @<group> nodeid suffix from the worker to the controller's scheduler.
    major, minor = (int(part) for part in importlib.metadata.version("pytest-xdist").split(".")[:2])
    return (major, minor) < (3, 9)


def _grouped(item: pytest.Item) -> bool:
    if _xdist_suffixes_on_worker():
        return item.nodeid.endswith(f"@{_GROUP}")
    # What 3.9's scheduler groups by: the item's own xdist_group marks.
    return {str(mark.args[0] if mark.args else mark.kwargs.get("name", "default")) for mark in item.iter_markers("xdist_group")} == {_GROUP}


@pytest.fixture(scope="module")
def sweep_runs(request):
    """Starts every DPI's subprocess at once, so the sweep costs about one
    run's wall time instead of seven; each case then waits on its own."""
    # Without the group under --dist loadgroup, every worker starts all seven.
    if request.config.getoption("loadgroup", default=False):
        ungrouped = [item.nodeid for item in request.session.items if item.module is request.module and not _grouped(item)]
        if ungrouped:
            pytest.fail(f"--dist loadgroup ignored xdist_group (pytest {pytest.__version__}): {ungrouped[:2]}")
    procs = {}
    for dpi in _SWEPT:
        env = dict(os.environ)
        env[FONT_DPI_OVERRIDE_ENV] = str(dpi)
        # no:xdist keeps a parallel parent from fanning each child out into workers of its own.
        procs[dpi] = subprocess.Popen(
            [sys.executable, "-m", "pytest", "-m", "font_sensitive", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", "tests"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    yield procs
    for proc in procs.values():
        if proc.poll() is None:
            proc.kill()
            proc.communicate()


@pytest.mark.parametrize("dpi", _SWEPT)
def test_font_sensitive_checks_pass_at(dpi: int, sweep_runs) -> None:
    proc = sweep_runs[dpi]
    output, _ = proc.communicate(timeout=_TIMEOUT_S)
    # Exit 5 is "nothing collected": the marked set vanished, which is a failure too.
    failed = re.findall(r"^FAILED (\S+)", output, flags=re.MULTILINE)
    assert proc.returncode == 0, f"at {dpi} DPI: {failed or 'no FAILED lines'}\n{output[-4000:]}"
