"""Makes a crashed pytest-xdist worker end the run instead of hanging it.

Under `--dist loadgroup`/`loadscope` (xdist 3.8.0), a crashed worker's whole
workload goes back on the queue, scopes it had already finished included. A
worker handed a finished scope is sent no tests, so it never reports back or
asks for more, and the controller waits forever with the progress line near
100%. With restarts disabled, xdist reports the crash as a failure and the
run ends. tests/test_xdist_crash.py's slow crash test also passes under xdist
3.9.0, the pinned version.
"""

from __future__ import annotations


def fail_fast_on_worker_crash(config) -> None:
    if hasattr(config, "workerinput"):
        return
    # The option only exists when xdist is installed; an explicit --max-worker-restart wins.
    if getattr(config.option, "maxworkerrestart", "") is None:
        config.option.maxworkerrestart = "0"
