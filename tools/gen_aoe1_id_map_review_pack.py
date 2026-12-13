#!/usr/bin/env python3
"""Review pack for TASK-515.08: an Age of Empires 1.15 file shown with Return
of Rome's data draws the objects it means, its ids mapped by
descape/id_maps/aoe1_to_ror.json (descape/id_map.py). TASK-515.10 adds the
grove's variety check: the mapped palms draw a spread of variants
(id_map.drawn_variant_overrides()).

Protocol: tools/REVIEW_PACK.md. Qt-free full off-engine Stepped renders of
Somin1.scx (the Age of Empires install's scenario/ folder, or
DESCAPE_PACK_AOE1_IDMAP) under the `ror` game data, sprites on. PACK_ID and
every frame and check name stay neutral.

Frames, each a crop round a map point:
- grove: a palm forest (Tree_Forest_j1..j4), drawn as dead units, a raft and
  a granary unmapped.
- copse: the Tree09 cluster, drawn as Town Centres unmapped.
- scrub: desert rocks, a grass clump, a tree and gazelles, drawn as a
  bonfire, a shadow, a hero, a dead hoplite and deer unmapped.
- open: bare ground with no object near it: the specificity frame.

Injects:
    unmapped   the stored AoE1 ids drawn as Return of Rome's (the bug).
    one-id     only Tree09 (142) unmapped: Town Centres in the copse.
    uniform    mapped, but the variant spread off: every palm one variant.

`--source aoescn` (TASK-516) is the same pack over Age of Empires: Definitive
Edition's Corlis.aoescn (DESCAPE_PACK_AOEDE_IDMAP; AoE:DE ships it inside a
campaign), whose ids past AoE1's have rows of their own:
- grove: a Tree15 / Tree91 forest (AoE1 ids, spread by the variant override).
- copse: an olive cluster (AoE:DE id 426, drawn unmapped as RoR's 426).
- scrub: dry grass clumps and AoE:DE shrubs (178, 409).
- open: a unit-free patch of land.
- ground (TASK-769): dry land over AoE:DE's own terrain ids 23, 24, 25, 30 and
  31 (grass and dirt), drawn as water, road and farm construction unmapped.
Its one-id inject leaves only the olive (426) unmapped, and its
terrain-unmapped inject maps the objects but draws every tile by its stored
id (id_map.drawn_terrain_ids() off).

Run:
    tools/gen_aoe1_id_map_review_pack.py [--source aoescn] --out-dir <neutral dir>
    ... --replica 1 | --inject unmapped | --check (writes nothing)

Needs a configured AoE2:DE install with Return of Rome and Somin1.scx (or
Corlis.aoescn).
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_review_pack as grp
import gen_seam_eyeball as seam_eyeball
import numpy as np

from testkit import review_pack as rp
from testkit import settings_isolation

PACK_ID = "scenes_q"
OUT_DIR = grp.OUT_DIR
SOURCE_ENV = "DESCAPE_PACK_AOE1_IDMAP"
SOURCE_NAME = "Somin1.scx"
# frame id -> (map point, crop size in px round its screen point).
FRAMES = {
    "grove": ((76.0, 44.0), (320, 200)),
    "copse": ((39.5, 47.5), (320, 200)),
    "scrub": ((52.0, 36.0), (320, 200)),
    "open": ((54.0, 48.0), (240, 150)),
}
SPECIFICITY = "open"
ONE_ID = 142  # Tree09, a Town Centre Age4 in Return of Rome
INJECTS = ("unmapped", "one-id", "uniform")
COARSE_INJECT = "unmapped"
INJECT_REACH = {"unmapped": {"grove", "copse", "scrub"}, "one-id": {"copse"}, "uniform": {"grove", "copse", "scrub"}}
# --source aoescn's values for the names above (TASK-516); `_use()` rebinds them.
_AOESCN = {
    "PACK_ID": "scenes_r",
    "SOURCE_ENV": "DESCAPE_PACK_AOEDE_IDMAP",
    "SOURCE_NAME": "Corlis.aoescn",
    "FRAMES": {
        "grove": ((43.5, 23.5), (320, 200)),
        "copse": ((138.5, 16.5), (250, 160)),
        "scrub": ((41.5, 44.5), (320, 200)),
        "open": ((71.5, 141.3), (80, 50)),
        "ground": ((10.5, 48.5), (320, 200)),
    },
    "ONE_ID": 426,  # AoE:DE's olive, RoR's HHAHA
    "INJECTS": (*INJECTS, "terrain-unmapped"),
    # Measured: the ground frame holds an olive and spread trees, and the other frames' ground is AoE:DE's too.
    "INJECT_REACH": {
        "unmapped": {"grove", "copse", "scrub", "ground"},
        "one-id": {"copse", "ground"},
        "uniform": {"grove", "copse", "scrub", "ground"},
        "terrain-unmapped": {"grove", "copse", "ground"},
    },
}
_STATE: dict = {}


def _use(source: str) -> None:
    if source == "aoescn":
        globals().update(_AOESCN)


def _source_path() -> Path:
    if os.environ.get(SOURCE_ENV):
        return Path(os.environ[SOURCE_ENV])
    if SOURCE_NAME.endswith(".aoescn"):
        raise SystemExit(f"needs {SOURCE_NAME}: set {SOURCE_ENV}")
    from descape import aoe1_content

    install = aoe1_content.install_path()
    if install is None:
        raise SystemExit(f"needs {SOURCE_NAME}: set {SOURCE_ENV} or {aoe1_content.INSTALL_ENV}")
    for folder in Path(install).iterdir():
        if folder.is_dir() and folder.name.lower() == "scenario":
            for file in folder.iterdir():
                if file.name.lower() == SOURCE_NAME.lower():
                    return file
    return Path(install) / "scenario" / SOURCE_NAME


def _setup() -> None:
    """Pins the install, isolates settings and shows Return of Rome's data, once per process."""
    if _STATE:
        return
    _STATE["source"] = _source_path()
    if not _STATE["source"].is_file():
        raise SystemExit(f"needs {_STATE['source']}")
    settings_isolation.pin_install_path()
    settings_isolation.isolate_settings(Path(tempfile.mkdtemp(prefix="scenes_pack_")) / "config")
    from descape import asset_source, game_dataset, games

    if asset_source.get_install_path() is None:
        raise SystemExit("needs a configured AoE2:DE install")
    game_dataset.set_active(games.ROR.id)


def _scenario(inject: str | None):
    """A dev-only id_map caller (AGENTS.md's Id map entry): it renders and never saves."""
    from descape import games, id_map, scenario_format
    from descape.scenario_io import load_map_and_units

    loaded = load_map_and_units(str(_STATE["source"]))
    if inject in (None, "uniform", "terrain-unmapped"):
        id_map.sync(loaded, games.ROR)
    elif inject == "one-id":
        doctored = copy.copy(id_map.table(games.ROR.id_map(scenario_format.IDS_AOE1)))
        doctored.ids = {k: v for k, v in doctored.ids.items() if k != ONE_ID}
        id_map.apply(loaded, doctored)
    return loaded


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    import gen_classic_art_review_pack as art

    from descape import id_map

    _setup()
    loaded = _scenario(inject)
    spread, terrain = id_map.drawn_variant_overrides, id_map.drawn_terrain_ids
    if inject == "uniform":
        id_map.drawn_variant_overrides = lambda _loaded: {}
    if inject == "terrain-unmapped":
        id_map.drawn_terrain_ids = lambda _loaded: None
    try:
        img, proj = art._render(loaded)
    finally:
        id_map.drawn_variant_overrides, id_map.drawn_terrain_ids = spread, terrain
    out = {}
    for fid, (point, (w, h)) in FRAMES.items():
        sx, sy = art._screen(loaded, proj, point)
        out[fid] = rp.crop(img, (sx - w // 2, sy - h // 2, sx + w - w // 2, sy + h - h // 2))[..., :3].copy()
    return out


def _spec() -> rp.PackSpec:
    caption = "A stretch of countryside."
    frames = tuple(rp.Frame(fid, f"{fid}.png", "raw", caption=caption) for fid in FRAMES)
    kinds = (
        "Then the closed question. Count only objects standing on or lying on the ground, not the "
        "ground's own colours or texture. "
    )
    checks = (
        rp.Check(
            id="q1",
            question=(
                "First, for each of the two frames, list every kind of object you can see standing or lying on "
                "the ground, and roughly how many of each. " + kinds + "NATURAL if every object in both frames "
                "is a tree, a bush, another plant, a rock or a live wild animal. OTHER if any object in either "
                "frame is a building, a person, a dead body, a boat, a weapon or missile, a fire, a flat "
                "coloured tile or shape, a dark blot, or a symbol."
            ),
            frames=("grove", "copse"),
            answers=("NATURAL", "OTHER", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q2",
            question=(
                "First list every kind of object you can see standing or lying on the ground, and roughly "
                "how many of each. " + kinds + "NATURAL if every object is a rock, a stone, a plant or a "
                "tuft of grass, or a wild animal standing. OTHER if any "
                "object is a building, a fire, a weapon or missile, a boat, a body lying down, an armoured "
                "warrior, a flat coloured tile or shape, a dark blot, or a symbol."
            ),
            frames=("scrub",),
            answers=("NATURAL", "OTHER", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q3",
            question=(
                "First describe what is drawn in the frame. Then: EMPTY if only bare ground is drawn, with "
                "no object of any kind standing or lying on it; OBJECTS if anything stands or lies on it."
            ),
            frames=(SPECIFICITY,),
            answers=("EMPTY", "OBJECTS", "CANNOT-TELL"),
        ),
        rp.Check(
            id="q4",
            question=(
                "Look only at the trees. First describe how they are laid out and drawn: whether one identical "
                "tree drawing is stamped over and over on a regular grid, like wallpaper, or the trees differ "
                "from one another in size, height, lean, crown or spacing. Then: IRREGULAR if the trees differ "
                "from one another in any of those, as in a natural wood; REPEATED if one identical drawing "
                "repeats on a regular grid."
            ),
            frames=("grove",),
            answers=("IRREGULAR", "REPEATED", "CANNOT-TELL"),
        ),
    )
    if "ground" in FRAMES:
        checks += (
            rp.Check(
                id="q5",
                question=(
                    "Look only at the ground itself, not at anything standing or lying on it. First describe the "
                    "ground: its colours, its textures and any patterns, lines or markings on it. Then: OPEN if "
                    "all of the ground is grass, earth, dirt or sand, in any mix; WORKED if any part of it is "
                    "water, a road or paved path, a ploughed field, furrows or rows, a building plot, ice or snow."
                ),
                frames=("ground",),
                answers=("OPEN", "WORKED", "CANNOT-TELL"),
            ),
        )
    return rp.PackSpec(
        id=PACK_ID,
        title="Map scenery review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for a strategy game, drawn in an angled "
            "three-quarter view where each diamond of ground is one map tile. Each frame is a crop, "
            "enlarged by a whole-number factor with no smoothing. Judge only what you can actually see."
        ),
        injects=INJECTS,
    )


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


def check() -> None:
    """Spec coupling and leaks, frame band, determinism, each inject's reach per frame against
    INJECT_REACH, and the one-id inject staying under the coarse one."""
    failures: list[str] = []
    spec = _spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    failures += [f"leak: {word}" for word in rp.leaks(spec)]
    clean, again = _frame_images(None), _frame_images(None)
    for frame in spec.frames:
        if rp.changed_pixels(clean[frame.id], again[frame.id]).any():
            failures.append(f"frame {frame.id}: two clean renders differ")
        scaled, factor = rp.frame_to_band(clean[frame.id])
        try:
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
        except rp.PackError as exc:
            failures.append(str(exc))
        print(f"frame {frame.id}: {clean[frame.id].shape[1]}x{clean[frame.id].shape[0]} x{factor}")
    touched_px: dict[str, dict[str, int]] = {}
    for name in INJECTS:
        injected = _frame_images(name)
        touched = {}
        for fid in FRAMES:
            mask = rp.changed_pixels(clean[fid], injected[fid])
            if mask.any():
                touched[fid] = int(mask.sum())
        touched_px[name] = touched
        print(f"reach: {name} -> " + ", ".join(f"{f} {px}px" for f, px in touched.items()))
        if set(touched) != INJECT_REACH[name]:
            failures.append(f"inject {name}: changed frames {sorted(touched)}, expected {sorted(INJECT_REACH[name])}")
    for fid, px in touched_px["one-id"].items():
        coarse = touched_px[COARSE_INJECT].get(fid, 0)
        if px >= coarse:
            failures.append(f"inject one-id: {px} px on {fid}, not under the coarse inject's {coarse}")
    if failures:
        raise SystemExit("FAILED:\n  " + "\n  ".join(failures))
    print(f"OK: {PACK_ID} frames couple to checks, land in band, every inject bites only its own frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inject", choices=sorted(_AOESCN["INJECTS"]))
    parser.add_argument("--replica", type=int, default=0, help="a second or third opaque directory of one run")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", choices=("somin", "aoescn"), default="somin", help="the scenario the pack renders")
    args = parser.parse_args()
    _use(args.source)
    if args.inject is not None and args.inject not in INJECTS:
        parser.error(f"--inject {args.inject} needs --source aoescn")
    if args.check:
        check()
        return
    for path in generate(args.out_dir, args.inject, args.replica):
        print(f"wrote {path}")
    print(f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
          f"{grp._run_token(PACK_ID, args.inject, args.replica)}")


if __name__ == "__main__":
    main()
