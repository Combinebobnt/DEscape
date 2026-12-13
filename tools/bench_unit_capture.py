#!/usr/bin/env python3
"""Whole-list unit undo capture cost (TASK-031.23): what a GAIA record costs
in time and in memory the history keeps.

Per file, on one load and one UnitEditModel:

- **capture**: `_capture([0])` and `_capture(range(9))`, best of --runs.
- **record**: retained memory per whole-list GAIA record that adds one unit
  (begin_unit_edit([0]), add(), commit_unit_edit(push=False)), measured by
  tracemalloc over --records consecutive records the bench keeps alive, as
  the history would. Consecutive records are what sharing pays off on.
- **restore**: `restore()` of the last such record's `before`, then its
  `after`, best of --runs each, with the own-tile index built first as a
  render leaves it. Cold: no garrison map or live reference ids, as a
  previous restore leaves them; warm: both built first. The same for a
  200-unit paste-shaped record (a GAIA tail append), and whether the index
  survived each restore and still matches a fresh walk (TASK-031.31).
- **crossover**: the own-tile index's `removed()` plus `added()` of n units
  against one `OwnTileIndex.build`, the figure behind
  RESTORE_INDEX_SPLICE_MAX.

`--root DIR` imports descape from another checkout, so one copy of this
script times a baseline worktree and a lane branch alike.

Informational only, matching the other tools/bench_*.py: never pass/fail.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import tracemalloc
from pathlib import Path


def _best(fn, runs: int, setup=None) -> float:
    best = float("inf")
    for _ in range(runs):
        if setup is not None:
            setup()
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help=".aoe2scenario files to load")
    parser.add_argument("--runs", type=int, default=7, help="Timing runs, best taken (default 7)")
    parser.add_argument("--records", type=int, default=10, help="GAIA add records for the memory row (default 10)")
    parser.add_argument("--root", type=Path, help="DEscape checkout to import descape from")
    args = parser.parse_args()
    if args.runs < 1 or args.records < 1:
        parser.error("--runs and --records must be at least 1")

    root = (args.root or Path(__file__).resolve().parent.parent).resolve()
    sys.path.insert(0, str(root))
    from descape import scenario_io
    from descape.unit_model import UnitEditModel

    print(f"descape from {root}; best of {args.runs}; {args.records} records")
    for path in args.files:
        _bench_file(UnitEditModel(scenario_io.load_map_and_units(path)), path.name, args.runs, args.records)
        gc.collect()


def _bench_file(model, name: str, runs: int, count: int) -> None:
    gaia = model.loaded.unit_manager.units[0]
    total = sum(len(units) for units in model.loaded.unit_manager.units)
    print(f"\n{name}: GAIA {len(gaia)}, total {total}")
    model._capture([0])  # warm the reused tuples, as a session's first edit would
    cap0 = _best(lambda: model._capture([0]), runs)
    cap9 = _best(lambda: model._capture(range(9)), runs)

    template = gaia[0]
    records = []

    def one_record(n: int = 1):
        model.begin_unit_edit([0])
        for k in range(n):
            model.add(0, template.unit_const, template.x + k % 20, template.y + k // 20, template.z)
        records.append(model.commit_unit_edit("bench add", None, push=False))

    one_record()  # outside the measurement, so every measured record follows another
    gc.collect()
    tracemalloc.start()
    m0 = tracemalloc.get_traced_memory()[0]
    for _ in range(count):
        one_record()
    gc.collect()
    m1 = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    per_record = (m1 - m0) / count
    print(f"  capture([0]) {cap0 * 1e3:.3f} ms  capture(range(9)) {cap9 * 1e3:.3f} ms  per GAIA record {per_record / 1e6:.3f} MB")

    _bench_restore(model, records[-1], "1-unit add", runs)
    one_record(200)
    _bench_restore(model, records[-1], "200-unit add", runs)
    _bench_crossover(model, runs)


def _bench_restore(model, record, label: str, runs: int) -> None:
    from descape import own_tile_index, render_units

    loaded = model.loaded

    def cold():
        render_units.unit_own_tile_index(loaded)
        model._garrison, model._live_ref_ids, model._highest_ref_id_stale = None, None, True

    def warm():
        render_units.unit_own_tile_index(loaded)
        model.warm_garrison_map()
        model.reference_id_in_use(0)

    times = {}
    for prep_name, prep in (("cold", cold), ("warm", warm)):
        times[prep_name] = (
            _best(lambda: model.restore(record.before), runs, lambda prep=prep: (model.restore(record.after), prep())),
            _best(lambda: model.restore(record.after), runs, lambda prep=prep: (model.restore(record.before), prep())),
        )
    survived = []
    for side in (record.before, record.after):
        render_units.unit_own_tile_index(loaded)
        model.restore(side)
        index = render_units.live_own_tile_index(loaded)
        survived.append(index is not None and own_tile_index.check(loaded) is index)
    print(
        f"  restore {label} (before/after ms): cold {times['cold'][0] * 1e3:.2f}/{times['cold'][1] * 1e3:.2f}"
        f"  warm {times['warm'][0] * 1e3:.2f}/{times['warm'][1] * 1e3:.2f}  index survives {survived}"
    )


def _bench_crossover(model, runs: int) -> None:
    from descape.own_tile_index import OwnTileIndex

    loaded = model.loaded
    build = _best(lambda: OwnTileIndex.build(loaded, None), runs)
    units = [u for units in loaded.unit_manager.units for u in units]
    rows = []
    for n in (100, 500, 1000, 2000, 4000, 8000):
        if n > len(units):
            break
        index = OwnTileIndex.build(loaded, None)
        some = units[:n]
        rows.append(f"{n}: {_best(lambda some=some, index=index: (index.removed(some), index.added(some)), runs) * 1e3:.2f}")
    print(f"  index build {build * 1e3:.2f} ms; removed+added of n units (ms): {'  '.join(rows)}")


if __name__ == "__main__":
    main()
