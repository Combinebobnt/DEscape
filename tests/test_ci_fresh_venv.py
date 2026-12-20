"""The fresh-venv cache prune deletes ~1 GB dirs; keeping the current key is what protects a concurrent run."""

from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("fcntl")

from tools import ci_fresh_venv


def _dir(path, age_days, complete=True):
    path.mkdir(parents=True)
    if complete:
        (path / ci_fresh_venv.COMPLETE).touch()
    stamp = time.time() - age_days * 86400
    os.utime(path, (stamp, stamp))
    return path


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    discarded = []
    monkeypatch.setattr(ci_fresh_venv, "_discard", discarded.append)
    return tmp_path / "descape-ci-parity", discarded


def test_prune_keeps_the_current_key_and_young_venvs(cache):
    root, discarded = cache
    now = time.time()
    current = _dir(root / ci_fresh_venv.venv_name(ci_fresh_venv._files(), now), 3)
    old = _dir(root / "venv-aaaaaaaaaaaa-20200101", 2)
    young = _dir(root / "venv-bbbbbbbbbbbb-20200102", 0.1)

    def no_build(target):
        raise AssertionError("a complete current venv must be reused")

    assert ci_fresh_venv.ensure(now, build=no_build) == current
    assert discarded == [old]
    assert young.exists()


def test_an_incomplete_current_venv_is_rebuilt(cache):
    root, discarded = cache
    now = time.time()
    current = _dir(root / ci_fresh_venv.venv_name(ci_fresh_venv._files(), now), 0, complete=False)
    built = []
    assert ci_fresh_venv.ensure(now, build=lambda t: built.append(t) or False) is None
    assert discarded == [current]
    assert built == [current]


def test_drift_hides_unpinned_installers_only():
    main = {"pip": "23.0", "setuptools": "66", "pillow": "12.3.0"}
    fresh = {"pip": "26.3", "setuptools": "80", "pillow": "13.0.0", "new": "1.0"}
    assert ci_fresh_venv.drift(main, fresh, pinned={"setuptools"}) == [
        "new: .venv none, fresh 1.0",
        "pillow: .venv 12.3.0, fresh 13.0.0",
        "setuptools: .venv 66, fresh 80",
    ]
