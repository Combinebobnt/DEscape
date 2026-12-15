"""A built SpriteLayer and its memo hold nothing a full gc collection has to walk
(TASK-031.106): each per-anchor value is a tuple, and every layer entry, per-anchor
tuple and memo contribution is an exact tuple of untracked values, so gc untracks it
at the first collection that sees it. The splice keeps that, and never changes the
layer it was handed.

The untracked checks run after three gc.collect()s: CPython untracks an exact tuple
lazily, when a collection finds it holds only untracked values, and a full collection
visits the younger generations first, so an outer tuple can be checked before the
older tuples it holds are untracked; each collection settles one more such level. A
farm's contribution nests three deep (farm tiles, pair, value), so three.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
from test_invalidate_units_splice import (
    ELSEWHERE_TILE,
    MILL_CONST,
    MOVED_TILE,
    _apply_batch,
    _make_cache,
    _move_splice,
    _oracle,
    _place,
    _sprite_layer,
    slotted_composite_install,  # noqa: F401 -- pytest fixture, imported for its name
)
from test_invalidate_units_splice import _scenario as _splice_scenario
from test_sprite_edit_bbox import sprite_install  # noqa: F401 -- pytest fixture, imported for its name
from test_sprite_memo import _scenario as _memo_scenario
from test_sprite_memo import _Style, _walk

from descape import render_sprites, unit_sprites
from descape.render_cache_splice import _batch_splice_eligible, _splice_eligible

from test_unit_sprites import CONST as SPRITE_CONST

pytestmark = pytest.mark.half_tile_px


def _tracked(layer: render_sprites.SpriteLayer, memo: render_sprites.SpriteMemo | None = None) -> list:
    """Every layer value, layer entry and memo contribution gc still tracks, after three collections."""
    for _ in range(3):
        gc.collect()
    found = [v for v in layer.by_anchor.values() if gc.is_tracked(v)]
    found += [e for v in layer.by_anchor.values() for e in v if gc.is_tracked(e)]
    if memo is not None:
        found += [c for _unit, _key, c in memo.entries.values() if c is not None and gc.is_tracked(c)]
    return found


def _built():
    layer, memo = _walk(_Style(False, _memo_scenario()), render_sprites.SpriteMemo())
    assert layer.by_anchor and any(c is not None for _u, _k, c in memo.entries.values()), "the fixture built nothing"
    return layer, memo


@pytest.mark.usefixtures("sprite_install")
def test_a_built_layer_and_its_memo_hold_nothing_gc_tracks():
    layer, memo = _built()
    assert all(type(v) is tuple for v in layer.by_anchor.values())
    assert _tracked(layer, memo) == []


@pytest.mark.usefixtures("sprite_install")
@pytest.mark.parametrize("inject", ["dataclass-draw", "list-value"])
def test_the_untracked_check_sees_a_dataclass_draw_or_a_list_value(inject):
    """Positive controls for the test above: either old shape left in one place fails it."""
    layer, memo = _built()
    key = next(iter(layer.by_anchor))
    entries = layer.by_anchor[key]
    if inject == "dataclass-draw":
        first = entries[0]
        entries = ((render_sprites.unpack(first[0]), *first[1:]), *entries[1:])
    else:
        entries = list(entries)
    layer.by_anchor[key] = entries
    assert _tracked(layer, memo) != []


def test_merging_into_a_frozen_value_never_mutates_it():
    """_accumulate_contribution() thaws a tuple value into a new list; the tuple, which
    another layer may share, is untouched. The control merges into a shared list, which
    the merge changes in place: the aliasing the thaw rules out."""
    draw = unit_sprites.SpriteDraw(np.zeros((2, 2, 4), np.uint8), 1, 1).packed
    old, new = (draw, 0, 0, 0, 0.0), (draw, 5, 5, 0, 1.0)
    contribution = render_sprites.make_contribution(7, {(3, 3): [new]}, {(3, 3): (0, 0, 4, 4)}, {})

    frozen = (old,)
    by_anchor = {(3, 3): frozen}
    render_sprites._accumulate_contribution(contribution, by_anchor, {}, set(), {})
    assert frozen == (old,)
    assert type(by_anchor[(3, 3)]) is list and by_anchor[(3, 3)] == [old, new]

    shared = [old]
    render_sprites._accumulate_contribution(contribution, {(3, 3): shared}, {}, set(), {})
    assert shared == [old, new], "control: a list value is merged in place"


def test_freeze_anchors_freezes_only_the_named_keys_present():
    a, b = [1], [2]
    by_anchor = {(0, 0): a, (1, 1): b, (2, 2): (3,)}
    render_sprites.freeze_anchors(by_anchor, {(0, 0), (2, 2), (9, 9)})
    assert by_anchor == {(0, 0): (1,), (1, 1): [2], (2, 2): (3,)} and by_anchor[(1, 1)] is b
    render_sprites.freeze_anchors(by_anchor)
    assert all(type(v) is tuple for v in by_anchor.values())


def _snapshot(layer: render_sprites.SpriteLayer) -> dict:
    return {key: (value, tuple(value)) for key, value in layer.by_anchor.items()}


def _assert_untouched(layer: render_sprites.SpriteLayer, snapshot: dict) -> None:
    assert set(layer.by_anchor) == set(snapshot)
    for key, value in layer.by_anchor.items():
        assert value is snapshot[key][0] and tuple(value) == snapshot[key][1], key


def _assert_spliced(cache, style: str, scenario, old_layer, snapshot) -> None:
    spliced = _sprite_layer(cache)
    assert spliced is not old_layer
    assert all(type(v) is tuple for v in spliced.by_anchor.values())
    assert _tracked(spliced) == []
    _assert_untouched(old_layer, snapshot)
    canvas_w, canvas_h = cache.canvas_dims(0)
    stitched = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0)
    assert np.array_equal(stitched, _oracle(style, scenario, sprites=True)[:canvas_h, :canvas_w])


@pytest.mark.usefixtures("slotted_composite_install")
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_unit_splice_refreezes_and_leaves_the_old_layer_alone(style):
    """Through the production splice (invalidate_units -> _reanchor_units), a composite
    with moved column slices: the new layer is frozen and untracked, the old one unchanged."""
    scenario = _splice_scenario()
    unit = _place(scenario, 1, MILL_CONST, *ELSEWHERE_TILE)
    cache = _make_cache(style, scenario, sprites=True)
    old_layer = _sprite_layer(cache)
    assert any(render_sprites.is_moved(e[0]) for v in old_layer.by_anchor.values() for e in v), "no moved slices"
    snapshot = _snapshot(old_layer)

    splice = _move_splice(scenario, 1, 0, unit, *MOVED_TILE)
    assert _splice_eligible(cache.units_by_tile, splice), "fixture is not testing the splice path"
    _apply_batch(cache, [splice])
    _assert_spliced(cache, style, scenario, old_layer, snapshot)


@pytest.mark.usefixtures("sprite_install")
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_group_splice_refreezes_and_leaves_the_old_layer_alone(style):
    scenario = _splice_scenario()
    units = [_place(scenario, 1, SPRITE_CONST, x, y) for x, y in ((10.0, 10.0), (30.0, 12.0), (20.0, 40.0))]
    _place(scenario, 2, SPRITE_CONST, 50.0, 50.0)  # a bystander the batch never touches
    cache = _make_cache(style, scenario, sprites=True)
    old_layer = _sprite_layer(cache)
    snapshot = _snapshot(old_layer)

    batch = [_move_splice(scenario, 1, i, unit, unit.x + 1.0, unit.y) for i, unit in enumerate(units)]
    assert _batch_splice_eligible(cache.units_by_tile, batch), "fixture is not testing the splice path"
    _apply_batch(cache, batch)
    _assert_spliced(cache, style, scenario, old_layer, snapshot)
