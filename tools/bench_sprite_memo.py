#!/usr/bin/env python3
"""Cost of a Stepped/Sloped sprite-layer rebuild, split into what a per-unit
sprite-contribution memo can and can't save. Informational only, never
pass/fail, matching bench_unit_sprites.py's convention. Needs a real AoE2:DE
install; with none every unit falls back to a mark and the rows mean little.

Graduated from the 2026-09-25 scratch probe. Per file and style (Stepped at
mip 0 and one other level, Sloped), against the real caches' own levels, with
the art caches warmed by one untimed walk first:

  full          sprite_draws_by_anchor(), today's whole walk
  overrides     render_units._wall_variant_rotation_overrides_uncached(), paid by
                every walk (the memoized wrapper hides it after the first)
  resolve       _resolve_unit_sprite() for every unit, nothing else
  merge         re-merging already-resolved contributions into a SpriteLayer,
                its per-anchor lists left unfrozen
  freeze        freeze_anchors() over that merge's whole by_anchor (the walk's
                sliced tail phase, TASK-031.106), timed alone
  key           building a memo key per unit (the bench's own replica of the
                memo's key)
  memo hit      the real memo walk with every unit a hit
  memo 1 miss   the same after moving one unit
  units_by_tile / building_bboxes / bystander_grid / merge_bboxes
                the other passes a wholesale rebuild pays
  memo MB       tracemalloc'd size of one level's memo

Each timing is the median of --repeat runs.
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from testkit import settings_isolation
from testkit.render_family import render_global

FILES = ["old-allies-final-v2.aoe2scenario", "2_Joan_coop_1_v0_13.aoe2scenario"]


def _median_ms(fn, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def _median_ms_fresh(make, fn, repeat: int) -> float:
    """_median_ms() of fn(make()), make() run untimed before each sample (fn consumes its input)."""
    samples = []
    for _ in range(repeat):
        arg = make()
        gc.collect()
        t0 = time.perf_counter()
        fn(arg)
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def _units(scenario):
    for player_id, units in enumerate(scenario.unit_manager.units):
        for i, unit in enumerate(units):
            yield player_id, i, unit


def _replica_key(scenario, proj, heights, sloped: bool, overrides, player_id, i, unit):
    from descape import render_units

    ux, uy = int(unit.x), int(unit.y)
    try:
        if sloped:
            rise = (heights[uy][ux], heights[uy][ux + 1], heights[uy + 1][ux], heights[uy + 1][ux + 1])
        else:
            rise = heights[uy][ux]
    except IndexError:
        rise = None
    return (
        unit.x, unit.y, unit.unit_const,
        overrides.get((player_id, i), render_units.stored_rotation(player_id, unit)),
        getattr(unit, "reference_id", None), player_id,
        scenario.team_indices[player_id], scenario.player_colors[player_id], rise,
    )


def _merge(contributions, freeze: bool = True):
    """sprite_draws_by_anchor_sliced()'s own accumulation, over a prebuilt list,
    its per-anchor lists frozen to tuples as the walk's tail does unless `freeze` is False."""
    from descape import render_sprites

    by_anchor: dict = {}
    bboxes: dict = {}
    skip_ids: set = set()
    farm_by_tile: dict = {}
    for contribution in contributions:
        if contribution is not None:
            render_sprites._accumulate_contribution(contribution, by_anchor, bboxes, skip_ids, farm_by_tile)
    if freeze:
        render_sprites.freeze_anchors(by_anchor)
    return render_sprites.SpriteLayer(by_anchor=by_anchor, bboxes=bboxes, skip_ids=frozenset(skip_ids), farm_by_tile=farm_by_tile)


def _bench_level(scenario, cache, proj, elevations, corner_rise, repeat: int) -> list[str]:
    from descape import render_bbox, render_paint, render_sloped, render_sprites, render_units

    mm = scenario.map_manager
    sloped = corner_rise is not None
    layers = cache.layers
    kwargs = {
        "corner_rise": corner_rise, "fold": cache._level_fold(), "with_farms": layers.farm_overlay,
        "tree_scale": layers.tree_scale, "hero_glow": layers.hero_glow,
        "wall_alpha": layers.wall_alpha,
    }
    uf = cache.unit_filter

    def full():
        return render_sprites.sprite_draws_by_anchor(scenario, proj, elevations, uf, **kwargs)

    full()  # warm the art caches
    overrides = render_units.wall_variant_rotation_overrides(scenario)
    units = list(_units(scenario))

    def resolve_all():
        return [
            render_sprites._resolve_unit_sprite(
                scenario, proj, elevations, uf, corner_rise, overrides, layers.farm_overlay,
                pid, i, u, layers.tree_scale, layers.hero_glow, layers.wall_alpha, fold=cache._level_fold(),
            )
            for pid, i, u in units
        ]

    contributions = resolve_all()
    heights_src = corner_rise if sloped else elevations

    def keys():
        heights = heights_src.tolist()
        return [_replica_key(scenario, proj, heights, sloped, overrides, pid, i, u) for pid, i, u in units]

    rows = {
        "full": _median_ms(full, repeat),
        "overrides": _median_ms(lambda: render_units._wall_variant_rotation_overrides_uncached(scenario), repeat),
        "resolve": _median_ms(resolve_all, repeat),
        "merge": _median_ms(lambda: _merge(contributions, freeze=False), repeat),
        "freeze": _median_ms_fresh(lambda: dict(_merge(contributions, freeze=False).by_anchor), render_sprites.freeze_anchors, repeat),
        "key": _median_ms(keys, repeat),
    }

    memo_cls = render_global("SpriteMemo")
    _layer, memo = render_paint._drain(render_sprites.sprite_draws_by_anchor_sliced(
        scenario, proj, elevations, uf, memo=memo_cls(), **kwargs
    ))

    def memo_walk():
        return render_paint._drain(render_sprites.sprite_draws_by_anchor_sliced(
            scenario, proj, elevations, uf, memo=memo, **kwargs
        ))

    rows["memo hit"] = _median_ms(memo_walk, repeat)
    victim = next(u for _pid, _i, u in units if 1 <= u.x < mm.map_width - 2)
    victim.x += 1
    try:
        rows["memo 1 miss"] = _median_ms(memo_walk, repeat)
    finally:
        victim.x -= 1

    headroom = render_sloped._unit_rise_headroom_px(corner_rise, elevations, proj) if sloped else 0
    bboxes = render_bbox._building_bboxes_iso(scenario, mm.map_width, mm.map_height, proj, elevations, headroom, unit_filter=uf)
    layer = full()
    merged = render_sprites.merge_sprite_bboxes(bboxes, layer)
    rows["units_by_tile"] = _median_ms(lambda: render_units._units_by_tile(scenario, uf), repeat)
    rows["building_bboxes"] = _median_ms(
        lambda: render_bbox._building_bboxes_iso(scenario, mm.map_width, mm.map_height, proj, elevations, headroom, unit_filter=uf),
        repeat,
    )
    rows["merge_bboxes"] = _median_ms(lambda: render_sprites.merge_sprite_bboxes(bboxes, layer), repeat)
    rows["bystander_grid"] = _median_ms(lambda: render_bbox.build_bystander_grid(merged, cache.chunk_px), repeat)

    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    held = render_paint._drain(render_sprites.sprite_draws_by_anchor_sliced(
        scenario, proj, elevations, uf, memo=memo_cls(), **kwargs
    ))
    # The layer is built alongside the memo; measure the memo alone.
    layer_bytes_probe = held[0]
    del layer_bytes_probe
    held = held[1]
    gc.collect()
    memo_bytes = tracemalloc.get_traced_memory()[0] - before
    tracemalloc.stop()
    del held

    line = " ".join(f"{k} {v:.1f}" for k, v in rows.items())
    return [f"      {line} | memo MB {memo_bytes / 1e6:.1f}"]


def bench_file(path: Path, styles, repeat: int) -> None:
    from descape import render_iso, render_paint, render_sloped
    from descape.render_cache import IsoChunkCache, SlopedChunkCache
    from descape.scenario_io import load_map_and_units

    scenario = load_map_and_units(path)
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    print(f"  {path.name} units {sum(len(u) for u in scenario.unit_manager.units)}", flush=True)
    if "stepped" in styles:
        elevations, proj = render_iso.elevations_and_proj(scenario)
        cache = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)
        levels = cache.mip_levels()
        other = next((m for m in levels if m != 0 and m > 0), next(m for m in levels if m != 0))
        for mip in (0, other):
            lvl = cache._levels[mip]
            print(f"    stepped mip {mip} (tile_px {lvl.tile_px})", flush=True)
            for line in _bench_level(scenario, cache, lvl.proj, elevations, None, repeat):
                print(line, flush=True)
    if "sloped" in styles:
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
        cache = SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=True)
        print("    sloped", flush=True)
        for line in _bench_level(scenario, cache, cache.proj, cache.elevations, cache.corner_rise, repeat):
            print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario_dir", type=Path, nargs="?", default=ROOT / "examples")
    parser.add_argument("--files", help="Comma-separated file names, overriding the built-in list")
    parser.add_argument("--styles", default="stepped,sloped")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    names = [n.strip() for n in args.files.split(",")] if args.files else FILES
    styles = {s.strip() for s in args.styles.split(",") if s.strip()}
    settings_isolation.pin_install_path()
    with tempfile.TemporaryDirectory(prefix="bench_sprite_memo_") as tmp:
        settings_isolation.isolate_settings(Path(tmp))
        for name in names:
            path = args.scenario_dir / name
            if not path.exists():
                print(f"  {name} skipped (not found in {args.scenario_dir})")
                continue
            bench_file(path, styles, args.repeat)


if __name__ == "__main__":
    main()
