"""The check() equivalent of tests/test_seam_eyeball.py, plus direct unit
coverage of testkit/review_pack.py's own rules.

Qt-free: gen_review_pack.check() never touches PyQt5 or ViewerWindow (see
that tool's docstring for why it renders off-engine throughout), so this
carries no gui marker and runs regardless of PyQt5 availability. The one
exception is marked: tools/gen_instruction_box_review_pack.py has to drive a
window, since its subject never reaches scene.render().

check() renders real crops, so it is the slowest thing here by a wide
margin. It stays in the default tier anyway: a review pack whose framing
rules or inject sizes have silently drifted is worse than no review pack,
because its verdicts still read as evidence.
"""

from __future__ import annotations

import numpy as np
import pytest

from testkit import review_pack as rp

import conftest

# A tool's own test: full suite only (tests/TEST_STRATEGY.md, Admission).
pytestmark = pytest.mark.slow


def test_gen_review_pack_check_passes() -> None:
    gen = conftest.load_verify_module("gen_review_pack")
    gen.check()


@pytest.mark.corpus
def test_ground_texture_pack_check_passes() -> None:
    """Needs examples/ and the real install: the pack renders a real map's
    real textures, which is the whole point of it."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._ground_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("ground_texture")


@pytest.mark.corpus
def test_ground_views_pack_check_passes() -> None:
    """Needs examples/ and the real install, as ground_texture's."""
    gen = conftest.load_verify_module("gen_ground_zoom_review_pack")
    reason = gen.grp._ground_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check()


@pytest.mark.corpus
def test_sloped_mip_pack_check_passes() -> None:
    """Needs examples/ and the real install: real maps, textures and sprites
    stitched from SlopedChunkCache's coarser levels (sloped_fine has its finer one)."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._sloped_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("sloped_mip")


@pytest.mark.corpus
def test_sloped_fine_pack_check_passes() -> None:
    """Needs examples/ and the real install: the same maps stitched at the
    128 px level beside level 0 (TASK-146)."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._sloped_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("sloped_fine")


@pytest.mark.corpus
def test_ground_borders_pack_check_passes() -> None:
    """Needs examples/ and the real install's textures, blendomatic and
    terrain/blends atlases: the pack reviews the atlas masks and holds the
    blendomatic ones to their own bounds."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._border_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("ground_borders")


@pytest.mark.corpus
def test_sprite_shrink_pack_check_passes() -> None:
    """Needs the real install (AOE2DE_INSTALL_PATH under pytest): real unit and
    building art shrunk by the box filter and by both injects (GH #254)."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._shrink_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("sprite_shrink")


@pytest.mark.corpus
def test_sprite_grow_pack_check_passes() -> None:
    """Needs the real install: real art enlarged 4/3 and on Flat icons by the area resample and
    both injects, and the 2x frames byte-identical under every inject."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._shrink_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("sprite_grow")


@pytest.mark.corpus
def test_clipped_sprite_pack_check_passes() -> None:
    """Needs the real install and the native kernel: tall objects on real art, and the
    rise frame's clean object kept off the sand past the blend band."""
    gen = conftest.load_verify_module("gen_clipped_sprite_review_pack")
    reason = gen.prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check()


def test_sprite_grow_text_leaks_nothing_and_lands_in_a_neutral_directory() -> None:
    gen = conftest.load_verify_module("gen_review_pack")
    spec = gen.PACKS["sprite_grow"]()
    rp.validate_spec(spec)
    assert rp.leaks(spec) == []
    assert "grow" not in gen._PACK_DIRS["sprite_grow"], "REVIEW.md prints this directory"


@pytest.mark.corpus
def test_garrison_flags_pack_check_passes() -> None:
    """Needs examples/blank_map.aoe2scenario and the real install's building
    and flag art (TASK-264, GH #203)."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._garrison_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("garrison_flags")


@pytest.mark.corpus
def test_particle_doodads_pack_check_passes() -> None:
    """Needs the real install's particle atlases (TASK-454, GH #256)."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._particle_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("particle_doodads")


@pytest.mark.corpus
def test_native_tier_pack_check_passes() -> None:
    """Needs examples/ and the real install: the 96 px tier beside 64 and 128,
    and furrowed ground at 96, where column-shift puts a band of cells' furrows
    out of step (TASK-599)."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen._native_prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("native_tier")


@pytest.mark.corpus
def test_unit_state_pack_check_passes() -> None:
    """Needs examples/8tp3w9j.aoe2scenario and the real install: units in a ghosted Unit State, faded."""
    gen = conftest.load_verify_module("gen_review_pack")
    reason = gen.unit_state_pack.prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check("unit_state")


@pytest.mark.corpus
@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_instruction_box_pack_check_passes() -> None:
    """Needs examples/old-allies-final-v2.aoe2scenario and the real install (TASK-550)."""
    gen = conftest.load_verify_module("gen_instruction_box_review_pack")
    reason = gen.prerequisites()
    if reason:
        pytest.skip(reason)
    gen.check()


# ------------------------------------------------------------ spec coupling


def _frame(frame_id: str) -> rp.Frame:
    return rp.Frame(frame_id, f"{frame_id}.png", "raw")


def _spec(frames, checks) -> rp.PackSpec:
    return rp.PackSpec(id="t", title="t", frames=tuple(frames), checks=tuple(checks))


def test_every_frame_must_be_named_by_some_check() -> None:
    spec = _spec(
        [_frame("a"), _frame("orphan")],
        [rp.Check("only", "?", ("a",))],
    )
    with pytest.raises(rp.PackError, match="orphan"):
        rp.validate_spec(spec)


def test_a_check_may_not_name_a_frame_that_does_not_exist() -> None:
    spec = _spec([_frame("a")], [rp.Check("only", "?", ("a", "ghost"))])
    with pytest.raises(rp.PackError, match="ghost"):
        rp.validate_spec(spec)


def test_a_check_with_no_frame_is_rejected_at_construction() -> None:
    with pytest.raises(rp.PackError, match="names no frame"):
        rp.Check("empty", "?", ())


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(rp.PackError, match="duplicate frame"):
        rp.validate_spec(_spec([_frame("a"), _frame("a")], [rp.Check("c", "?", ("a",))]))
    with pytest.raises(rp.PackError, match="duplicate check"):
        rp.validate_spec(_spec([_frame("a")], [rp.Check("c", "?", ("a",)), rp.Check("c", "?", ("a",))]))


def test_a_valid_spec_passes() -> None:
    rp.validate_spec(_spec([_frame("a"), _frame("b")], [rp.Check("c", "?", ("a", "b"))]))


def test_frame_kind_is_constrained() -> None:
    with pytest.raises(rp.PackError, match="kind"):
        rp.Frame("a", "a.png", "screenshot")


def test_leaks_finds_a_word_or_a_task_number_in_any_reviewer_text() -> None:
    clean = _spec([_frame("a")], [rp.Check("c", "What is drawn?", ("a",), ("YES", "NO"))])
    assert rp.leaks(clean) == []
    leaky = _spec([rp.Frame("a", "a.png", "raw", caption="TASK-454 render")], [rp.Check("no_flame", "Fixed?", ("a",))])
    found = rp.leaks(leaky)
    assert any("'flame'" in leak and "check no_flame" in leak for leak in found)
    assert any("'fix'" in leak for leak in found)
    assert any("'task'" in leak and leak.startswith("frame a") for leak in found)
    assert any("number 454" in leak for leak in found)


def test_particle_doodads_text_leaks_nothing_and_lands_in_a_neutral_directory() -> None:
    gen = conftest.load_verify_module("gen_review_pack")
    spec = gen.PACKS["particle_doodads"]()
    rp.validate_spec(spec)
    assert rp.leaks(spec) == []
    assert "particle" not in gen._PACK_DIRS["particle_doodads"], "REVIEW.md prints this directory"


def test_instruction_box_text_leaks_nothing_and_lands_in_a_neutral_directory() -> None:
    gen = conftest.load_verify_module("gen_instruction_box_review_pack")
    spec = gen._spec()
    rp.validate_spec(spec)
    assert rp.leaks(spec) == []
    assert "instruction" not in gen.OUT_SUBDIR, "REVIEW.md prints this directory"
    assert set(gen.REACH) == set(gen.INJECTS), "every inject registers its reach"


def test_gbg_objects_text_leaks_nothing_and_lands_in_a_neutral_directory() -> None:
    """Spec only: its renders need the subscribed Galactic Battlegrounds mods, so --check stays local."""
    gen = conftest.load_verify_module("gen_gbg_shell_review_pack")
    spec = gen._spec()
    rp.validate_spec(spec)
    assert rp.leaks(spec, (*rp.LEAK_WORDS, "shell", "layer", "ring", "shadow")) == []
    assert not {"shell", "gbg"} & set(gen.PACK_ID.lower().split("_")), "REVIEW.md prints this directory"
    assert set(gen.EXPECTED_REACH) == set(gen.INJECTS), "every inject registers its reach"


def test_classic_art_text_leaks_nothing_and_every_part_runs_once() -> None:
    """Spec only: its renders need the 1999 install and examples/, so --check stays local."""
    gen = conftest.load_verify_module("gen_classic_art_review_pack")
    spec = gen._spec()
    rp.validate_spec(spec)
    assert rp.leaks(spec, (*rp.LEAK_WORDS, "mirror", "flip", "1999", "classic")) == []
    assert not {"aoc", "slp", "classic"} & set(gen.PACK_ID.lower().split("_")), "REVIEW.md prints this directory"
    assert set(gen.EXPECTED_REACH) == set(gen.INJECTS), "every run registers its reach"
    parts = [part for bundle in gen.BUNDLES.values() for part in bundle]
    assert sorted(parts) == sorted(gen.PARTS), "each part belongs to exactly one run"
    assert set(gen.PART_REACH) == set(gen.PARTS), "every part registers the frames it changes alone"
    for run, bundle in gen.BUNDLES.items():
        assert gen.EXPECTED_REACH[run] <= set().union(*(gen.PART_REACH[part] for part in bundle)), run
    assert {run for run, _frame in gen.EXPECTED_SUBJECTS} <= set(gen.INJECTS)
    assert gen.GROUND not in set().union(*gen.PART_REACH.values()), "no part may draw on the bare ground frame"


def test_aoe1_text_leaks_nothing_and_every_part_runs_once() -> None:
    """Spec only: its renders need the Age of Empires install and two of its scenarios, so --check stays local."""
    gen = conftest.load_verify_module("gen_aoe1_review_pack")
    spec = gen._spec()
    rp.validate_spec(spec)
    assert rp.leaks(spec, (*rp.LEAK_WORDS, "mirror", "flip", "1997", "aoe1", "scale")) == []
    assert not {"aoe1", "slp", "classic"} & set(gen.PACK_ID.lower().split("_")), "REVIEW.md prints this directory"
    assert set(gen.EXPECTED_REACH) == set(gen.INJECTS), "every run registers its reach"
    parts = [part for bundle in gen.BUNDLES.values() for part in bundle]
    assert sorted(parts) == sorted(gen.PARTS), "each part belongs to exactly one run"
    assert set(gen.PART_REACH) == set(gen.PARTS), "every part registers the frames it changes alone"
    for run, bundle in gen.BUNDLES.items():
        assert gen.EXPECTED_REACH[run] <= set().union(*(gen.PART_REACH[part] for part in bundle)), run
    assert {run for run, _frame in gen.EXPECTED_SUBJECTS} <= set(gen.INJECTS)
    assert gen.GROUND not in set().union(*gen.PART_REACH.values()), "no part may draw on the bare ground frame"


def test_classic_terrain_text_leaks_nothing_and_every_part_runs_once() -> None:
    """Spec only: its renders need the 1999 install and examples/, so --check stays local."""
    gen = conftest.load_verify_module("gen_classic_terrain_review_pack")
    spec = gen._spec()
    rp.validate_spec(spec)
    assert rp.leaks(spec, (*rp.LEAK_WORDS, "span", "wrap", "1999", "classic", "palette", "blend")) == []
    assert not {"aoc", "slp", "classic", "terrain", "seam"} & set(gen.PACK_ID.lower().split("_")), "REVIEW.md prints this directory"
    assert set(gen.EXPECTED_REACH) == set(gen.INJECTS), "every run registers its reach"
    parts = [part for bundle in gen.BUNDLES.values() for part in bundle]
    assert sorted(parts) == sorted(gen.PARTS), "each part belongs to exactly one run"
    assert set(gen.PART_REACH) == set(gen.PARTS), "every part registers the frames it changes alone"
    for run, bundle in gen.BUNDLES.items():
        assert gen.EXPECTED_REACH[run] <= set().union(*(gen.PART_REACH[part] for part in bundle)), run
    assert gen.GROUND not in set().union(*gen.PART_REACH.values()), "no part may draw on the bare field frame"
    assert gen.FAITHFUL not in gen.PARTS, "the faithfulness stand-in is --check's, never a run's"


# ------------------------------------------------------------ framing rules


def test_upscale_is_nearest_neighbour_not_interpolation() -> None:
    img = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    out = rp.nn_upscale(img, 3)
    assert out.shape == (3, 6, 3)
    # Every output pixel is one of the two input values: no blend anywhere.
    assert set(np.unique(out).tolist()) == {0, 255}


def test_upscale_factor_lands_inside_the_judgeable_band() -> None:
    for long_edge in (300, 352, 448, 500, 901, 1400):
        factor = rp.fit_upscale_factor(long_edge, long_edge // 2)
        assert rp.MIN_LONG_EDGE <= factor * long_edge <= rp.MAX_LONG_EDGE


def test_an_oversized_frame_is_a_crop_bug_not_a_downscale() -> None:
    with pytest.raises(rp.PackError, match="crop it, never downscale"):
        rp.fit_upscale_factor(12800, 6512)


def test_a_frame_no_integer_factor_can_fit_is_rejected() -> None:
    # 800 -> 1x is 800 (too small), 2x is 1600 (too large). No integer works,
    # and silently accepting either end is how an unjudgeable frame ships.
    with pytest.raises(rp.PackError, match="cannot reach"):
        rp.fit_upscale_factor(800, 400)


def test_frame_to_band_reports_the_factor_it_used() -> None:
    img = np.zeros((208, 352, 3), dtype=np.uint8)
    out, factor = rp.frame_to_band(img)
    assert factor == 4
    assert out.shape[:2] == (208 * 4, 352 * 4)


# --------------------------------------------------------- feature cropping


def test_feature_crop_tightens_onto_the_change_with_a_margin() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[40:45, 30:36] = True
    assert rp.feature_bbox(mask, 10, (100, 100)) == (20, 30, 46, 55)


def test_feature_crop_clips_to_the_frame() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[0, 19] = True
    assert rp.feature_bbox(mask, 5, (20, 20)) == (14, 0, 20, 6)


def test_feature_crop_refuses_an_empty_mask() -> None:
    with pytest.raises(rp.PackError, match="cannot crop to a feature"):
        rp.feature_bbox(np.zeros((10, 10), dtype=bool), 2, (10, 10))


# ------------------------------------------------------------- inject bound


def _mask(spans) -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    for y, x0, x1 in spans:
        mask[y, x0:x1] = True
    return mask


def test_a_localized_inject_passes_its_bound() -> None:
    bound = rp.LocalizedBound(max_changed_fraction=0.005, max_component_px=24)
    # Four separate 2px ticks, spread right across the frame: localized by
    # component even though the bounding box covers everything.
    assert bound.failures(_mask([(10, 5, 7), (30, 40, 42), (60, 70, 72), (90, 95, 97)])) == []


def test_an_inject_that_drifted_coarse_fails_its_bound() -> None:
    bound = rp.LocalizedBound(max_changed_fraction=0.005, max_component_px=24)
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:30, 10:30] = True
    failures = bound.failures(mask, "somewhere")
    assert any("no longer localized" in f for f in failures)
    assert all(f.startswith("somewhere: ") for f in failures)


def test_an_inject_that_changes_nothing_fails_loudest() -> None:
    bound = rp.LocalizedBound(max_changed_fraction=1.0, max_component_px=10**9)
    assert bound.failures(np.zeros((10, 10), dtype=bool)) == ["inject changed no pixels at all"]


def test_component_counting_is_eight_connected() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    mask[1, 1] = mask[2, 2] = True  # diagonal touch: one component, not two
    assert rp.components(mask) == 1
    assert rp.largest_component_px(mask) == 2
    mask[4, 4] = True
    assert rp.components(mask) == 2


# ------------------------------------------------- direction and correlation


def _stripes(height: int = 96, width: int = 96, period: float = 12.0, shift: float = 0.0) -> np.ndarray:
    """Rows of furrows: luma varies down the rows, constant along each row."""
    rows = 128 + 100 * np.sin(2 * np.pi * (np.arange(height) + shift) / period)
    return np.repeat(rows[:, None], width, axis=1)


def test_coherence_is_high_on_stripes_and_low_on_noise() -> None:
    assert rp.coherence(_stripes()) > 0.95
    assert rp.coherence(np.stack([_stripes()] * 3, axis=-1)) > 0.95  # RGB reads through luma
    noise = np.random.default_rng(0).uniform(0, 255, (96, 96))
    assert rp.coherence(noise) < 0.1


def test_coherence_drops_on_a_checkerboard_of_turned_stripes() -> None:
    plain = _stripes()
    turned = plain.copy()
    for by in range(0, 96, 24):
        for bx in range(0, 96, 24):
            if (bx + by) // 24 % 2:
                turned[by : by + 24, bx : bx + 24] = plain[by : by + 24, bx : bx + 24].T
    assert rp.coherence(turned) < 0.5 * rp.coherence(plain)


def test_masked_correlation_reads_a_shift_against_the_stripe_period() -> None:
    clean = _stripes()
    mask = np.zeros(clean.shape, dtype=bool)
    mask[30:60, 30:60] = True
    assert rp.masked_correlation(clean, _stripes(shift=6.0), mask) < -0.95  # half a period
    assert rp.masked_correlation(clean, _stripes(shift=12.0), mask) > 0.95  # a whole one
    with pytest.raises(rp.PackError, match="empty mask"):
        rp.masked_correlation(clean, clean, np.zeros(clean.shape, dtype=bool))


def test_changed_pixels_requires_matching_shapes() -> None:
    with pytest.raises(rp.PackError, match="shape mismatch"):
        rp.changed_pixels(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 3, 3), np.uint8))
