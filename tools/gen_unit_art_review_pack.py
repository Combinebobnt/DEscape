#!/usr/bin/env python3
"""Review pack for per-civ unit art (GH #284): does each owner's unit draw
the regional look its architecture names (monks, kings, carts, merchants,
ship sails, the antiquity unit lines), not its civilization's.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md), and the
same renderer and frame shape as tools/gen_civ_art_review_pack.py: a scene from
a scenario's own players beside two references, the same unit types drawn on
plain ground with an explicit (art_civ, age, tech_civ), so the reviewer
matches looks rather than naming them. References draw through the lookup the
injects change, so they are always rendered clean: fixed exemplars.

Scenes come from the in-game probe (`tools/gen_unit_art_probe.py`, whose
output this script regenerates when it is missing). Scene 4 is its P3
(Athenians civilization, Britons architecture) on the shore of its water strip:
an archer, a monk and a transport ship, whose antiquity and west looks differ
in body, not only in team colour.

Run:
    tools/gen_unit_art_review_pack.py
    tools/gen_unit_art_review_pack.py --replica 1
    tools/gen_unit_art_review_pack.py --inject units_gaia_art
    tools/gen_unit_art_review_pack.py --check      # writes nothing but a missing probe

Writes build/review_pack/unit_art/<opaque token>/ (or --out-dir), gitignored.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_civ_art_review_pack as civ_pack
import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import gen_unit_art_probe as probe
import numpy as np

from descape import asset_source, civ_art, render_units, unit_sprites
from descape.scenario_io import load_map_and_units
from descape.terrain_palette import tile_span
from testkit import review_pack as rp

PACK_ID = "unit_art"
OUT_DIR = grp.OUT_DIR

ARCHER, MONK, KING, TRADE_CART, MERCHANT = probe.ARCHER, probe.MONK, probe.KING, probe.TRADE_CART, probe.MERCHANT
GALLEY, TRANSPORT_SHIP, FISHING_SHIP = probe.GALLEY, probe.TRANSPORT_SHIP, probe.FISHING_SHIP
REGIONAL = (MONK, KING, TRADE_CART, MERCHANT)
SHIPS = (GALLEY, TRANSPORT_SHIP, FISHING_SHIP)

BRITONS, CHINESE, ATHENIANS = 1, 6, 47
# Land units west of the probe's water strip (x 60..80), the ship on it: (const, dx from the strip's west edge).
_SHORE = ((ARCHER, -4.5), (MONK, -2.5), (TRANSPORT_SHIP, 2.0))
_SHORE_CONSTS = tuple(c for c, _dx in _SHORE)
_P3_Y, _SHORE_REF_Y = probe.ROW_Y0 + 2 * probe.ROW_GAP + 0.5, 112.5
# Reference rows: land on the building pack's sand, ships on the probe's water strip.
_REF_LAND, _REF_WATER = (60.0, 60.0), (64.0, 112.0)

# scene id -> (scenario, player_id, consts kept, or None to place _SHORE)
_SCENES = {
    "s1": ("probe", 1, REGIONAL),   # Britons civ, Chinese architecture
    "s2": ("probe", 2, REGIONAL),   # Chinese civ, Briton architecture
    "s3": ("probe", 4, SHIPS),      # Britons civ, Athenian architecture
    "s4": ("probe", 3, None),       # Athenians civ, Briton architecture
    "s5": ("probe", 5, REGIONAL),   # Britons and Britons: the specificity frame
}

# reference id -> (consts, explicit art civ, row origin). Each pair's two looks differ.
_REFERENCES = {
    "r1a": (REGIONAL, CHINESE, _REF_LAND), "r1b": (REGIONAL, BRITONS, _REF_LAND),
    "r2a": (REGIONAL, BRITONS, _REF_LAND), "r2b": (REGIONAL, CHINESE, _REF_LAND),
    "r3a": (SHIPS, BRITONS, _REF_WATER), "r3b": (SHIPS, ATHENIANS, _REF_WATER),
    "r4a": (None, BRITONS, None), "r4b": (None, ATHENIANS, None),
    "r5a": (REGIONAL, BRITONS, _REF_LAND), "r5b": (REGIONAL, CHINESE, _REF_LAND),
}


# ----------------------------------------------------------------- injects


def _key_swapped(real: dict) -> dict:
    return {group: "civilization" if key == "architecture" else "architecture" for group, key in real.items()}


# name -> (module, attribute, wrapper of the real value)
INJECTS = {
    # The unit lookup off: every unit draws Gaia's art, as before TASK-140.
    "units_gaia_art": (civ_art, "unit_art_civ", lambda _real: lambda _group, _art_civ, _tech_civ: None),
    # Architecture and civilization swapped for every group.
    "units_key_swapped": (civ_art, "UNIT_ART_KEY", _key_swapped),
}
COARSE_INJECT = "units_key_swapped"


@contextmanager
def _patched(inject: str | None):
    unit_sprites._scaled_cache.clear()
    unit_sprites.clear_slice_cache()
    saved = None
    if inject is not None:
        module, name, wrap = INJECTS[inject]
        saved = (module, name, getattr(module, name))
        setattr(module, name, wrap(saved[2]))
    try:
        yield
    finally:
        if saved is not None:
            setattr(saved[0], saved[1], saved[2])
        unit_sprites._scaled_cache.clear()
        unit_sprites.clear_slice_cache()


# --------------------------------------------------------------- rendering


@cache
def _probe():
    if not probe.OUT.is_file():
        probe.write_probe(probe.SOURCE, probe.OUT)
    return load_map_and_units(str(probe.OUT))


def _base(name: str):
    return _probe() if name == "probe" else civ_pack._loaded(name)


def _shore(y: float, ref0: int) -> list:
    x0 = float(probe.WATER_X[0])
    return [civ_pack._unit(const, x0 + dx, y, ref0 + i) for i, (const, dx) in enumerate(_SHORE)]


def _row(consts, x: float, y: float, ref0: int) -> list:
    """`consts` in a block two wide from (x, y), so small units fill the frame."""
    step = 1 + max(tile_span(c, render_units.NON_BUILDING_SPAN)[0] for c in consts)
    return [
        civ_pack._unit(const, x + (i % 2) * step + 0.5, y + (i // 2) * step + 0.5, ref0 + i)
        for i, const in enumerate(consts)
    ]


def _scene(scene_id: str) -> np.ndarray:
    name, player_id, consts = _SCENES[scene_id]
    loaded = _base(name)
    units = [[] for _ in loaded.unit_manager.units]
    if consts is None:
        units[player_id] = _shore(_P3_Y, 7000)
    else:
        # The probe's own units, regrouped into a row where its first one stands.
        placed = sorted((u for u in loaded.unit_manager.units[player_id] if u.unit_const in consts), key=lambda u: u.x)
        if placed:
            units[player_id] = _row([u.unit_const for u in placed], int(placed[0].x), int(placed[0].y), 7000)
    if not units[player_id]:
        raise SystemExit(f"scene {scene_id}: no unit picked from {name} P{player_id}")
    # Read through civ_art at render time, so a patched key reaches the scene.
    return civ_pack._render_units(loaded, units, civ_art.player_art(loaded), headroom=3)


def _reference(ref_id: str) -> np.ndarray:
    consts, civ, origin = _REFERENCES[ref_id]
    base = civ_pack._blank() if origin == _REF_LAND else _probe()
    units = [[] for _ in base.unit_manager.units]
    # The shore pair draws at the scene's offsets on the probe's empty row below P5.
    units[1] = _shore(_SHORE_REF_Y, 8000) if consts is None else _row(consts, *origin, 8000)
    art = (civ, civ_art.DARK_AGE, civ)
    player_art = (civ_art.GAIA_ART, art, *(civ_art.GAIA_ART,) * (len(units) - 2))
    return civ_pack._render_units(base, units, player_art, headroom=3)


SCENE_IDS = (1, 2, 3, 4, 5)
_FRAMES = {
    **{f"scene_{n}": (lambda n=n: _scene(f"s{n}")) for n in SCENE_IDS},
    **{f"ref_{n}{s}": (lambda n=n, s=s: _reference(f"r{n}{s}")) for n in SCENE_IDS for s in "ab"},
}
REFERENCE_FRAMES = tuple(f for f in _FRAMES if f.startswith("ref_"))
SPECIFICITY_FRAME = "scene_5"


# --------------------------------------------------------------- the spec


def _style_check(n: int) -> rp.Check:
    return rp.Check(
        id=f"set_{n}",
        question=(
            f"Frame scene_{n} shows a few units on a map. Frames ref_{n}a and ref_{n}b each show units of "
            "the same kinds, drawn in two different regional looks. First describe the scene's units: "
            "clothing, headgear, cart or hull shape, and the sails' shape, colour and pattern where there "
            f"are ships. Then the closed question: are the scene's units drawn in the same look as "
            f"ref_{n}a's or as ref_{n}b's? Judge the unit art only, not the ground, the spacing, the crop "
            "or the team colour. REF-A, REF-B, or NEITHER if the scene matches neither reference."
        ),
        frames=(f"scene_{n}", f"ref_{n}a", f"ref_{n}b"),
        answers=("REF-A", "REF-B", "NEITHER", "CANNOT-TELL"),
    )


def _spec() -> rp.PackSpec:
    frames = []
    for n in SCENE_IDS:
        frames += [
            rp.Frame(f"scene_{n}", f"scene_{n}.png", "raw", caption=f"Scene {n}: units on a map."),
            rp.Frame(f"ref_{n}a", f"ref_{n}a.png", "raw", caption=f"Reference A for scene {n}."),
            rp.Frame(f"ref_{n}b", f"ref_{n}b.png", "raw", caption=f"Reference B for scene {n}."),
        ]
    return rp.PackSpec(
        id=PACK_ID,
        title="Unit art review",
        frames=tuple(frames),
        checks=tuple(_style_check(n) for n in SCENE_IDS),
        preamble=(
            "These are offscreen renders from an isometric map editor for a strategy game. Each frame is a "
            "crop, enlarged by a whole-number factor with no smoothing. Units carry their owner's team "
            "colour, which is not what any question is about. Judge only what you can actually see."
        ),
        injects=tuple(INJECTS),
    )


@cache
def _references() -> dict[str, np.ndarray]:
    # Drawn through the same lookup an inject disables, so always rendered clean: fixed exemplars.
    with _patched(None):
        return {frame_id: _FRAMES[frame_id]() for frame_id in REFERENCE_FRAMES}


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    with _patched(inject):
        scenes = {frame_id: render() for frame_id, render in _FRAMES.items() if frame_id not in REFERENCE_FRAMES}
    return {**scenes, **_references()}


def generate(out_dir: Path, inject: str | None, replica: int = 0) -> list[Path]:
    spec = _spec()
    rp.validate_spec(spec)
    pack_dir = out_dir / PACK_ID / grp._run_token(PACK_ID, inject, replica)
    pack_dir.mkdir(parents=True, exist_ok=True)
    images = _frame_images(inject)
    written, rendered = [], {}
    for frame in spec.frames:
        scaled, factor = rp.frame_to_band(images[frame.id])
        path = pack_dir / frame.filename
        seam_eyeball._save_png(scaled, path)
        written.append(path)
        rendered[frame.id] = (scaled.shape[1], scaled.shape[0], factor)
    review = pack_dir / "REVIEW.md"
    review.write_text(grp._review_markdown(spec, rendered, pack_dir))
    written.append(review)
    return written


def _scene_entries_follow_the_key() -> list[str]:
    """Each scene unit's drawn file names are its architecture's unit_art row (or Gaia's), never its
    civilization's where the two differ: the countable half of the pack's claim."""
    failures = []
    for scene_id, (name, player_id, consts) in _SCENES.items():
        art_civ, _age, tech_civ = civ_art.player_art(_base(name))[player_id]
        table = unit_sprites.building_art()
        for const in consts or _SHORE_CONSTS:
            drawn = unit_sprites.resolve_entry(const, art_civ, 2, tech_civ)
            wanted = table.unit_art.get(art_civ, {}).get(const) or unit_sprites.graphic_map()[const]
            if drawn is not wanted:
                failures.append(f"{scene_id}: const {const} for P{player_id} does not draw its architecture's art")
    return failures


def check() -> None:
    """Spec coupling, frame band, each reference pair differs, each inject's
    reach per frame, that no inject moves a reference or the specificity
    frame, and that the scenes resolve their architecture's entries."""
    failures: list[str] = []
    spec = _spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    clean = _frame_images(None)
    for frame in spec.frames:
        try:
            scaled, _f = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))
    failures += [
        f"references {n}a and {n}b are identical: the pair discriminates nothing"
        for n in SCENE_IDS
        if np.array_equal(clean[f"ref_{n}a"], clean[f"ref_{n}b"])
    ]
    reach = {}
    for name in INJECTS:
        injected = _frame_images(name)
        touched = {}
        for frame in spec.frames:
            mask = rp.changed_pixels(clean[frame.id], injected[frame.id])
            if n := int(np.count_nonzero(mask)):
                touched[frame.id] = (n, rp.largest_component_px(mask))
        if not touched:
            failures.append(f"inject {name}: changed no pixels")
        if moved := sorted(set(touched) & {*REFERENCE_FRAMES, SPECIFICITY_FRAME}):
            failures.append(f"inject {name}: moved reference or specificity frame(s) {moved}")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    coarse_total = sum(px for px, _c in reach[COARSE_INJECT].values())
    if not any(sum(px for px, _c in t.values()) < coarse_total for name, t in reach.items() if name != COARSE_INJECT):
        failures.append("no inject is smaller than the coarse one")
    failures += _scene_entries_follow_the_key()
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"OK: {PACK_ID} frames couple to checks, land in band, all {len(INJECTS)} injects bite")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inject", choices=sorted(INJECTS))
    parser.add_argument("--replica", type=int, default=0, help="a second or third opaque directory of the same run")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if asset_source.get_install_path() is None:
        raise SystemExit("needs a configured AoE2:DE install: the pack judges sprite art")
    if args.check:
        check()
        return
    for path in generate(args.out_dir, args.inject, args.replica):
        print(f"wrote {path}")
    print(
        f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
        f"{grp._run_token(PACK_ID, args.inject, args.replica)} -- record that pairing OUTSIDE the pack"
    )


if __name__ == "__main__":
    main()
