"""The quick suite's budget warning (tests/TEST_STRATEGY.md, Budgets): printed
past either limit on a plain quick-suite run, never on a scoped run, never a
failure."""

from __future__ import annotations

import configparser
import shlex
from types import SimpleNamespace

import pytest

from testkit import gate_budget

import conftest


def _read_ini() -> configparser.ConfigParser:
    ini = configparser.ConfigParser()
    ini.read(conftest.ROOT / "pytest.ini", encoding="utf-8")
    return ini


_INI = shlex.split(_read_ini()["pytest"]["addopts"])  # getini("addopts") as pytest returns it


_GATE_M = _INI[_INI.index("-m") + 1]


def _config(args_source=pytest.Config.ArgsSource.TESTPATHS, markexpr=_GATE_M, keyword=""):
    return SimpleNamespace(
        args_source=args_source,
        option=SimpleNamespace(markexpr=markexpr, keyword=keyword),
        getini=lambda name: _INI if name == "addopts" else [],
    )


@pytest.mark.parametrize(
    ("config", "gate"),
    [
        (_config(), True),
        (_config(args_source=pytest.Config.ArgsSource.ARGS), False),
        (_config(markexpr="corpus or not corpus"), False),
        (_config(markexpr="test_map"), False),
        (_config(keyword="lint"), False),
    ],
    ids=["plain", "paths", "full-run", "own-m", "k"],
)
def test_only_a_plain_quick_run_is_held_to_the_budget(config, gate) -> None:
    assert gate_budget.is_gate_run(config) is gate


def test_the_fake_ini_matches_pytest_ini(pytestconfig) -> None:
    assert list(pytestconfig.getini("addopts")) == _INI


def test_the_warning_names_each_limit_passed_and_the_load() -> None:
    load = (17.5, 12.0, 9.25)
    assert gate_budget.warning(gate_budget.WALL_BUDGET_S, gate_budget.ITEM_BUDGET_S, load) is None
    line = gate_budget.warning(gate_budget.WALL_BUDGET_S + 60, gate_budget.ITEM_BUDGET_S + 60, load)
    assert line.startswith("budget:") and "min wall" in line and "CPU-min" in line and "17.5/12.0/9.2" in line
    only_items = gate_budget.warning(1.0, gate_budget.ITEM_BUDGET_S + 60, load)
    assert "CPU-min" in only_items and "min wall" not in only_items


def _report(when: str, duration: float):
    return SimpleNamespace(when=when, duration=duration)


def test_the_summary_hook_prints_the_warning_past_a_lowered_budget(monkeypatch) -> None:
    stats = {
        "passed": [_report("call", 2.0)],
        "": [_report("setup", 0.5), _report("teardown", 0.25)],
        "deselected": [object()],
    }
    assert gate_budget.summed_item_seconds(stats) == 2.75
    lines = []
    reporter = SimpleNamespace(stats=stats, write_line=lambda text, **_kw: lines.append(text))
    monkeypatch.setattr(conftest, "_SESSION_START", [conftest.time.monotonic()])
    monkeypatch.setattr(gate_budget, "ITEM_BUDGET_S", 2.5)

    conftest.pytest_terminal_summary(reporter, 0, _config(args_source=pytest.Config.ArgsSource.ARGS))
    assert not any(line.startswith("budget:") for line in lines)
    conftest.pytest_terminal_summary(reporter, 0, _config())
    budget = [line for line in lines if line.startswith("budget:")]
    assert len(budget) == 1 and "CPU-min" in budget[0] and "min wall" not in budget[0]
