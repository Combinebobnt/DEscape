"""The quick suite's time budget (tests/TEST_STRATEGY.md, Budgets).

A plain quick-suite run, one with pytest.ini's own `-m` and no test paths or
node ids, prints a `budget:` line when it runs over either limit. It never
fails the run: load from other processes stretches every item, so the line
carries the load average to read it by.
"""

from __future__ import annotations

import itertools
import os

import pytest

WALL_BUDGET_S = 15 * 60
ITEM_BUDGET_S = 60 * 60


def _ini_markexpr(config) -> str | None:
    for flag, value in itertools.pairwise(config.getini("addopts")):  # already split, as pytest reads it
        if flag == "-m":
            return value
    return None


def is_gate_run(config) -> bool:
    """Whether this run is the quick suite as the wrappers and CI run it: no `-m` of its own, no paths."""
    return (
        config.args_source == pytest.Config.ArgsSource.TESTPATHS
        and config.option.markexpr == _ini_markexpr(config)
        and not config.option.keyword
    )


def summed_item_seconds(stats: dict) -> float:
    """Every item's setup, call and teardown time, as `--junitxml` sums it."""
    return sum(
        report.duration
        for reports in stats.values()
        for report in reports
        if getattr(report, "when", None) in ("setup", "call", "teardown")
    )


def warning(wall_s: float, item_s: float, load: tuple[float, float, float]) -> str | None:
    over = []
    if wall_s > WALL_BUDGET_S:
        over.append(f"{wall_s / 60:.1f} min wall (budget {WALL_BUDGET_S / 60:.0f})")
    if item_s > ITEM_BUDGET_S:
        over.append(f"{item_s / 60:.1f} CPU-min of summed item time (budget {ITEM_BUDGET_S / 60:.0f})")
    if not over:
        return None
    loads = "/".join(f"{x:.1f}" for x in load)
    return (
        f"budget: the quick suite ran {' and '.join(over)} at load average {loads} (1/5/15 min). "
        "The budget assumes 4 workers at load under 10; see tests/TEST_STRATEGY.md, Budgets."
    )


def load_average() -> tuple[float, float, float]:
    getloadavg = getattr(os, "getloadavg", None)  # Windows has none
    try:
        return getloadavg() if getloadavg else (0.0, 0.0, 0.0)
    except OSError:
        return (0.0, 0.0, 0.0)
