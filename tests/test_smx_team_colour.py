"""TASK-673: a mod .smx's player pixels take the owner's playercolor palette
row at their index, as the game's Sprites_ps does, instead of the SLD tint.
smx_decoder marks them in PLAYERCOLOR (test_smx_decoder.py pins the decode);
these pin the tint: every team on the nearest and box paths and in a Flat
icon, the native kernel against numpy, and that no other coverage is marked."""

from __future__ import annotations

import numpy as np
import pytest
from test_smx_decoder import _player_rows

from descape import editor_markers, mod_graphics, sld_decoder, smx_decoder, unit_sprites

from test_unit_sprites import (  # noqa: F401 -- install and native_kernel are fixtures
    CONST,
    _both_backends,
    _random_layers,
    build_sld,
    install,
    native_kernel,
)

_INDEX = 40


def _marked_frame(h: int = 120, w: int = 90):
    """An opaque frame whose every pixel is a marked player pixel at _INDEX.
    MAIN is a colour no row holds, so a skipped lookup (GAIA's too) shows."""
    main = np.zeros((h, w, 4), np.uint8)
    main[..., :3] = (1, 2, 3)
    main[..., 3] = 255
    pc = np.zeros((h, w, 4), np.uint8)
    pc[..., 1] = _INDEX
    pc[..., 2] = smx_decoder.PALETTE_MARK
    pc[..., 3] = 255
    return main, pc


def _assert_row(rgba: np.ndarray, colour, what: str) -> None:
    ink = rgba[..., 3] > 0
    assert ink.any(), what
    assert (rgba[ink, :3] == colour).all(), (what, np.unique(rgba[ink, :3], axis=0)[:4].tolist())


def test_every_team_reads_its_row_on_both_paths_and_in_an_icon(install, monkeypatch):  # noqa: F811
    install.write(build_sld(4))
    install.register(angle_count=1, frame_count=1)
    rows = _player_rows()
    main, pc = _marked_frame()
    monkeypatch.setattr(mod_graphics, "player_rows", lambda: rows)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 45, 100))
    was = unit_sprites.smooth_shrink()
    try:
        for smooth in (False, True):
            unit_sprites.set_smooth_shrink(smooth)
            unit_sprites.clear_caches()
            for slot in range(len(unit_sprites.TEAM_COLORS)):
                want = rows[slot, _INDEX].tolist()
                draw = unit_sprites.sprite_for(CONST, 0.0, slot, 32)
                assert draw.rgba.shape[:2] != main.shape[:2]
                _assert_row(draw.rgba, want, f"sprite slot {slot} smooth {smooth}")
                icon = unit_sprites.icon_for(CONST, 0.0, slot, 37, 29)
                _assert_row(icon.rgba, want, f"icon slot {slot} smooth {smooth}")
    finally:
        unit_sprites.set_smooth_shrink(was)


def test_the_box_path_looks_up_before_it_resizes(install, monkeypatch):  # noqa: F811
    """Varied indices and partial alpha: resizing the marks first would average
    indices, so the sprite must equal box(_tinted(native)) exactly."""
    install.write(build_sld(4))
    install.register(angle_count=1, frame_count=1)
    rng = np.random.default_rng(73)
    main, pc = _marked_frame()
    pc[..., 1] = rng.integers(0, 256, pc.shape[:2], dtype=np.uint8)
    main[..., 3] = rng.integers(0, 256, main.shape[:2], dtype=np.uint8)
    rows = _player_rows()
    monkeypatch.setattr(mod_graphics, "player_rows", lambda: rows)
    monkeypatch.setattr(unit_sprites, "_native_frame", lambda file_name, index: (main, pc, 45, 100))
    was = unit_sprites.smooth_shrink()
    try:
        unit_sprites.set_smooth_shrink(True)
        unit_sprites.clear_caches()
        for slot in (0, 5):
            draw = unit_sprites.sprite_for(CONST, 0.0, slot, 32)
            h, w = draw.rgba.shape[:2]
            want = unit_sprites._box_resize_rgba(unit_sprites._tinted(main, pc, *unit_sprites._team_tint(slot)), w, h)
            assert np.array_equal(draw.rgba, want), slot
    finally:
        unit_sprites.set_smooth_shrink(was)


def test_a_row_leaves_unmarked_coverage_alone():
    """An SLD-style mask, blue never at the mark, tints byte for byte as before."""
    rng = np.random.default_rng(673)
    main, pc = _random_layers(rng, 31, 23)
    pc[..., 2] = rng.integers(0, smx_decoder.PALETTE_MARK, pc.shape[:2], dtype=np.uint8)
    rows = _player_rows()
    for slot, team in enumerate(unit_sprites.TEAM_COLORS):
        assert np.array_equal(unit_sprites._tinted(main, pc, team, rows[slot]), unit_sprites._tinted(main, pc, team))


@pytest.mark.parametrize(("h", "w"), [(23, 17), (1, 1), (8, 31)])
def test_the_native_lookup_is_byte_identical_to_numpy(native_kernel, h, w):  # noqa: F811
    rng = np.random.default_rng(h * 31 + w)
    main, pc = _random_layers(rng, h, w)
    marked = rng.random((h, w)) < 0.4
    pc[marked, 0] = 0
    pc[marked, 2] = smx_decoder.PALETTE_MARK
    rows = _player_rows()
    for slot, team in enumerate(unit_sprites.TEAM_COLORS):
        native, numpy_out = _both_backends(lambda s=slot, t=team: unit_sprites._tinted(main, pc, t, rows[s]))
        assert np.array_equal(native, numpy_out), slot
        expect = marked & (pc[..., 3] > 0)
        if slot and expect.any():
            assert (native[expect, :3] == rows[slot][pc[expect, 1]]).all()


def test_no_sld_or_editor_marker_coverage_carries_the_mark():
    """Decision 2's premise: the mark is unambiguous because .sld PLAYERCOLOR
    and editor-marker coverage never set blue."""
    frame = sld_decoder.SLDFile(build_sld(1)).decode_frame(0)
    assert frame.playercolor is not None and frame.playercolor[..., 3].any()
    layers = [frame.playercolor]
    for category in editor_markers.CATEGORIES:
        layers.append(editor_markers.marker_layers(category, 24, (1, 1))[1])
        layers.append(editor_markers.rect_marker_layers(category, 40, 70, 12)[1])
    for coverage in layers:
        assert not smx_decoder.palette_marked(coverage).any()
        assert not coverage[..., 2].any()
