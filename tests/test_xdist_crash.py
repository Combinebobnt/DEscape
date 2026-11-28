"""A crashed xdist worker must end the run, not hang it at ~99%.

With restarts on, xdist's loadgroup scheduler re-queues the scopes a crashed
worker had already finished, a worker handed one runs nothing and never asks
again, and the controller waits forever (testkit/xdist_crash.py). The quick tests pin the helper's option handling;
the slow one runs a toy suite whose worker dies and requires it to return.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from testkit.xdist_crash import fail_fast_on_worker_crash

ROOT = Path(__file__).resolve().parent.parent


def _config(**option):
    return SimpleNamespace(option=SimpleNamespace(**option))


def test_unset_restarts_become_zero():
    config = _config(maxworkerrestart=None)
    fail_fast_on_worker_crash(config)
    assert config.option.maxworkerrestart == "0"


def test_an_explicit_restart_count_wins():
    config = _config(maxworkerrestart="3")
    fail_fast_on_worker_crash(config)
    assert config.option.maxworkerrestart == "3"


def test_a_worker_config_is_left_alone():
    config = _config(maxworkerrestart=None)
    config.workerinput = {}
    fail_fast_on_worker_crash(config)
    assert config.option.maxworkerrestart is None


def test_without_xdist_nothing_is_added():
    config = _config()
    fail_fast_on_worker_crash(config)
    assert not hasattr(config.option, "maxworkerrestart")


_TOY_CONFTEST = """
from testkit.xdist_crash import fail_fast_on_worker_crash

def pytest_configure(config):
    fail_fast_on_worker_crash(config)
"""

# Crashes once, like a teardown abort: the rerun of the re-queued item passes.
_TOY_CRASH = """
import os
import pytest

@pytest.fixture
def dies_once_in_teardown():
    yield
    flag = os.environ["T718_CRASH_FLAG"]
    if not os.path.exists(flag):
        open(flag, "w").close()
        os._exit(3)

def test_crashes(dies_once_in_teardown):
    pass

@pytest.mark.parametrize("i", range(10))
def test_after_the_crash(i):
    pass
"""

_TOY_GROUP = """
import pytest

@pytest.mark.xdist_group("toy")
@pytest.mark.parametrize("i", range(10))
def test_grouped(i):
    pass
"""

_TOY_PLAIN = """
import time
import pytest

@pytest.mark.parametrize("i", range(10))
def test_plain(i):
    time.sleep(0.01)
"""


@pytest.mark.slow
def test_a_worker_crash_ends_the_run(tmp_path):
    pytest.importorskip("xdist")
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    xdist_group: keeps a group on one worker\n")
    (tmp_path / "conftest.py").write_text(_TOY_CONFTEST)
    (tmp_path / "test_group.py").write_text(_TOY_GROUP)
    for n in range(6):
        (tmp_path / f"test_plain{n}.py").write_text(_TOY_PLAIN)
    # Sorts last, so the worker it crashes has finished earlier scopes: xdist re-queues
    # those too, and a replacement handed a finished scope gets no tests and never asks again.
    (tmp_path / "test_z_crash.py").write_text(_TOY_CRASH)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["PYTHONPATH"] = str(ROOT)
    env["T718_CRASH_FLAG"] = str(tmp_path / "crashed")
    # No -q: xdist prints its "restarting disabled" line only at default verbosity.
    cmd = [sys.executable, "-m", "pytest", "-n", "2", "--dist", "loadgroup", "-p", "no:cacheprovider",
           "--rootdir", str(tmp_path), "-c", str(tmp_path / "pytest.ini"), str(tmp_path)]
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120, check=False)
    out = result.stdout + result.stderr
    assert result.returncode == 1, out
    assert "crashed while running" in out, out
    assert "restarting disabled" in out, out
    assert "replacing crashed worker" not in out, out
