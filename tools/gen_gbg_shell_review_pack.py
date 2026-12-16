#!/usr/bin/env python3
"""Review pack for TASK-699: a Galactic Battlegrounds legacy shell draws its
top-layer body, not a part listed before it. Needs the AoE2:DE install, the
subscribed Galactic Battlegrounds data mod (its .dat) and its art mod (its
.smx files), and genieutils for the derive.

Same protocol as tools/gen_review_pack.py (see tools/REVIEW_PACK.md), Qt-free
like tools/gen_mod_art_review_pack.py: full off-engine Stepped renders with
sprites on, the data mod's derived tables active (game_dataset.set_data_mod()
on dat_derive.derive()'s output) and Mod Art on with the GB art mod alone drawn.

Frames, each object on flat checkered ground whose own footprint is a third,
pale terrain, owned by player 1 as the mod's civ 1 (Empire):
- a: a Shield Generator (const 2934, 3x3).
- b: a Power Core (const 3122, 1x1).
- c: checkered ground only, frame a's rect moved along +y: the specificity frame.

The Adv Fighter (2860) is not framed: the walk moves only its civ-1 unit_art
entry, a unit's art, which this buildings pack leaves out (no render drew
unit_art when the pack was written).

Injects:
- `walk-pick` (coarse): the tables derived with `_top_layer_body()` off, so
  each shell's first modern delta draws: a wide ground ellipse, nothing on the
  footprint.
- `sibling-file`: 3122 alone draws `BPOWER3_LT-C1_x1`, the file listed beside
  its body, instead of `BPOWER3-C1_x1`: a lone glowing column, q3's PART. One
  object, but not localized by REVIEW_PACK.md's rule: on frame b its largest
  delta outgrows walk-pick's (LOCALIZED_INJECTS; --check prints both).

Environment:
- AOE2DE_INSTALL_PATH, else the configured install.
- AOE2DE_PROFILE_PATH, else the profile derived from the install.
- DESCAPE_GBG_DAT: the data mod's empires2_x2_p1.dat, else the discovered
  data mod whose title holds DATA_MOD_TITLE. Read only.
- DESCAPE_GBG_ART: a substring of the art mod's title, else ART_MOD_TITLE.

Run:
    tools/gen_gbg_shell_review_pack.py --out-dir <neutral dir>
    ... --replica 1 | --inject walk-pick | --check (writes nothing)

Writes <out-dir>/objects_g/<opaque token>/ (build/review_pack/ by default, gitignored).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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

PACK_ID = "objects_g"
OUT_DIR = grp.OUT_DIR
DATA_MOD_TITLE = "Galactic Battlegrounds Test - Data"
ART_MOD_TITLE = "Galactic Battlegrounds Test - Audiovisual"
SHIELD, CORE = 2934, 3122
EMPIRE = 1
CHECKER = (14, 0)
OWN_CELL = 32
# frame id -> (const, footprint's low tile, footprint size)
OBJECTS = {"a": (SHIELD, (40, 60), 3), "b": (CORE, (70, 60), 1)}
GROUND = "c"
GROUND_SHIFT_TILES = 30
PAD_PX = 24
WALK_CALL = "return _top_layer_body(graphics, graphic, resolved)"
CORE_BODY, CORE_LIGHT = "BPOWER3-C1_x1", "BPOWER3_LT-C1_x1"


# ------------------------------------------------------------------ the data


_STATE: dict = {}


def _find_mods():
    """(data mod .dat, its DataMod or None, the art mod's ModArt), or SystemExit naming what is missing."""
    from descape import data_mods, mod_graphics

    dat_env = os.environ.get("DESCAPE_GBG_DAT")
    data = next((m for m in data_mods.discover() if DATA_MOD_TITLE.casefold() in m.title.casefold()), None)
    dat = Path(dat_env) if dat_env else (data.dat if data else None)
    if dat is None or not dat.is_file():
        raise SystemExit(f"no Galactic Battlegrounds data mod .dat ({dat or DATA_MOD_TITLE!r}): set DESCAPE_GBG_DAT")
    wanted = os.environ.get("DESCAPE_GBG_ART") or ART_MOD_TITLE
    art = next((m for m in mod_graphics.mods_with_art() if wanted.casefold() in m.title.casefold()), None)
    if art is None:
        raise SystemExit(f"no art mod titled like {wanted!r} in this profile: set DESCAPE_GBG_ART or AOE2DE_PROFILE_PATH")
    return dat, data, art


def _setup() -> None:
    """Pins the install and profile, isolates settings, derives the three table sets once per process."""
    if _STATE:
        return
    import importlib.util

    if importlib.util.find_spec("genieutils") is None:
        raise SystemExit("needs genieutils (requirements-dev.txt) to derive the data mod's tables")
    install = settings_isolation.pin_install_path()
    if install is None:
        raise SystemExit("needs a configured AoE2:DE install: set AOE2DE_INSTALL_PATH")
    from descape import content_roots

    profile = content_roots.profile_path()
    if profile is None:
        raise SystemExit("no AoE2:DE profile visible: set AOE2DE_PROFILE_PATH")
    # Pinned like the install: the isolated settings below would hide a configured or derived profile.
    os.environ[content_roots.PROFILE_ENV_VAR] = str(profile)
    work = Path(tempfile.mkdtemp(prefix="objects_pack_"))
    settings_isolation.isolate_settings(work / "config")
    from descape import dat_derive, mod_graphics

    mod_graphics.reset()
    dat, data, art = _find_mods()
    # Only the GB art mod draws, enabled in-game or not, so another art mod cannot repaint the ground.
    mod_graphics.set_excluded([m.status_path for m in mod_graphics.mods_with_art() if m.status_path != art.status_path])
    mod_graphics.set_included([art.status_path])
    parsed: dict = {}
    clean = work / "tables_clean"
    dat_derive.derive(dat, Path(install), clean, parsed=parsed)
    walk_tools = work / "tools_walk"
    shutil.copytree(ROOT / "tools", walk_tools, ignore=shutil.ignore_patterns("__pycache__"))
    gen = walk_tools / "gen_unit_graphic_map.py"
    source = gen.read_text()
    if source.count(WALK_CALL) != 1:
        raise SystemExit(f"gen_unit_graphic_map.py no longer holds exactly one {WALK_CALL!r}")
    gen.write_text(source.replace(WALK_CALL, "return resolved"))
    walk = work / "tables_walk"
    dat_derive.derive(dat, Path(install), walk, tools=walk_tools, parsed=parsed)
    sibling = work / "tables_sibling"
    shutil.copytree(clean, sibling)
    _swap_core_file(sibling, parsed[str(dat.resolve())])
    root = data.root if data is not None else dat.parents[3]
    _STATE.update(root=root, tables={None: clean, "walk-pick": walk, "sibling-file": sibling})


def _swap_core_file(folder: Path, dat) -> None:
    """3122's own entry names its light instead of its body (graphic id and counts from the parsed .dat)."""
    path = folder / "unit_graphic_map.json"
    table = json.loads(path.read_text())
    entry = table["graphics"][str(CORE)]
    if entry["file_name"] != CORE_BODY:
        raise SystemExit(f"3122 draws {entry['file_name']!r}, not {CORE_BODY!r}: re-measure the pack")
    gid, light = next((i, g) for i, g in enumerate(dat.graphics) if g is not None and g.file_name == CORE_LIGHT)
    entry.update(graphic_id=gid, file_name=CORE_LIGHT, angle_count=light.angle_count,
                 mirroring_mode=light.mirroring_mode, frame_count=light.frame_count)
    path.write_text(json.dumps(table))


def _activate(inject: str | None) -> None:
    from descape import asset_source, game_dataset, mod_graphics

    folder = _STATE["tables"][inject]
    game_dataset.set_data_mod(game_dataset.DataModTables(f"objects-{folder.name}", folder, _STATE["root"], "mod"))
    mod_graphics.set_enabled(True)
    asset_source.clear_art_caches()


def _deactivate() -> None:
    from descape import asset_source, game_dataset, mod_graphics

    game_dataset.set_data_mod(None)
    mod_graphics.set_enabled(False)
    asset_source.clear_art_caches()


# ------------------------------------------------------------------ capture


def _footprint(fid: str) -> set[tuple[int, int]]:
    _const, (x0, y0), size = OBJECTS[fid]
    return {(x0 + i, y0 + j) for i in range(size) for j in range(size)}


def _scenario(fid: str | None, pale: bool = True):
    """Flat checkered ground, every object's footprint pale; fid's object placed for player 1 as civ 1."""
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
    from descape.unit_model import UnitEditModel

    loaded = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    own = set().union(*(_footprint(f) for f in OBJECTS)) if pale else set()
    for tile in loaded.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = OWN_CELL if (tile.x, tile.y) in own else CHECKER[(tile.x + tile.y) % 2]
    art = list(loaded.player_art)
    art[1] = (EMPIRE, art[1][1], EMPIRE)
    loaded.player_art = tuple(art)
    if fid is not None:
        const, (x0, y0), size = OBJECTS[fid]
        UnitEditModel(loaded).add(1, const, x0 + size / 2, y0 + size / 2)
    return loaded


def _render(scenario) -> np.ndarray:
    from descape import render_iso

    return render_iso.render_terrain_iso_with_proj(scenario, with_sprites=True)[0]


def _full_images(inject: str | None) -> dict[str, np.ndarray]:
    """Uncropped renders per frame id (the ground frame shares a's canvas)."""
    _setup()
    _activate(inject)
    try:
        out = {fid: _render(_scenario(fid)) for fid in OBJECTS}
    finally:
        _deactivate()
    out[GROUND] = out["a"]
    return out


def _grounds() -> tuple[np.ndarray, np.ndarray]:
    """The uncropped empty ground under the clean tables and the mask of its pale own cells."""
    if "grounds" not in _STATE:
        _setup()
        _activate(None)
        try:
            ground = _render(_scenario(None))
            _STATE["grounds"] = ground, rp.changed_pixels(ground, _render(_scenario(None, pale=False)))
        finally:
            _deactivate()
    return _STATE["grounds"]


def _boxes() -> dict[str, tuple[int, int, int, int]]:
    """Crop boxes shared by every run, so no frame's size names its run: per object, its
    footprint plus whatever the clean and sibling-file runs draw over the ground, padded.
    The walk-pick ellipse reaches far past that and is cut by the same box."""
    if "boxes" not in _STATE:
        from descape import render_iso

        ground, pale = _grounds()
        masks = {fid: np.zeros(ground.shape[:2], dtype=bool) for fid in OBJECTS}
        for inject in (None, "sibling-file"):
            full = _full_images(inject)
            for fid in OBJECTS:
                masks[fid] |= rp.changed_pixels(full[fid], ground)
        boxes = {}
        for fid, mask in masks.items():
            x0, y0, x1, y1 = rp.delta_bbox(mask)
            near = np.zeros_like(pale)
            near[y0:y1, x0:x1] = True
            boxes[fid] = rp.feature_bbox(mask | (pale & _grown(near, 64)), PAD_PX, mask.shape)
        half_h = render_iso.render_terrain_iso_with_proj(_scenario(None), with_units=False)[2].half_h
        x0, y0, x1, y1 = boxes["a"]
        boxes[GROUND] = (x0, y0 + 2 * GROUND_SHIFT_TILES * half_h, x1, y1 + 2 * GROUND_SHIFT_TILES * half_h)
        _STATE["boxes"] = boxes
    return _STATE["boxes"]


def _grown(mask: np.ndarray, px: int) -> np.ndarray:
    """mask's bbox grown by px on every side."""
    x0, y0, x1, y1 = rp.delta_bbox(mask)
    out = np.zeros_like(mask)
    out[max(0, y0 - px):y1 + px, max(0, x0 - px):x1 + px] = True
    return out


def _frame_images(inject: str | None) -> dict[str, np.ndarray]:
    boxes = _boxes()
    full = _full_images(inject)
    return {fid: rp.crop(img, boxes[fid]).copy() for fid, img in full.items()}


def _cropped_grounds() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per frame, the empty ground and its pale-cell mask, cropped like the frame."""
    boxes, grounds = _boxes(), _grounds()
    return {fid: tuple(rp.crop(layer, boxes[fid]) for layer in grounds) for fid in boxes}


# ----------------------------------------------------------------- injects

# The tables each run draws from; _setup() derives them all, so an inject here is only its name.
INJECTS = ("walk-pick", "sibling-file")
COARSE_INJECT = "walk-pick"


# --------------------------------------------------------------- measurement


def _eroded(mask: np.ndarray) -> np.ndarray:
    """mask minus every px with an unset 8-neighbour: drops 1-2 px lines, keeps solid art."""
    out = mask.copy()
    out[0, :] = out[-1, :] = False
    out[:, 0] = out[:, -1] = False
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out[1:-1, 1:-1] &= mask[1 + dy:mask.shape[0] - 1 + dy, 1 + dx:mask.shape[1] - 1 + dx]
    return out


def _measure(images: dict[str, np.ndarray]) -> dict[str, float]:
    """What the answers rest on, per object frame: solid art (thin lines eroded away)
    standing above the pale footprint's top edge, and the grey-metal share of it."""
    out = {}
    for fid, (ground, pale) in _cropped_grounds().items():
        art = rp.changed_pixels(images[fid], ground)
        out[f"{fid} art px"] = float(art.sum())
        if fid not in OBJECTS:
            continue
        solid = _eroded(art)
        pale_top = int(np.flatnonzero(pale.any(axis=1))[0])
        standing = solid.copy()
        standing[pale_top:] = False
        img = images[fid].astype(int)
        grey = (img[..., :3].max(axis=-1) - img[..., :3].min(axis=-1)) < 40
        out[f"{fid} standing px"] = float(standing.sum())
        out[f"{fid} standing grey share"] = float((standing & grey).sum() / max(1, standing.sum()))
    return out


# Which frames each inject must change, and only those: the bare ground never.
EXPECTED_REACH = {
    "walk-pick": {"a", "b"},
    "sibling-file": {"b"},
}
# One closed check per object frame, so each takes its own answer.
SHAPE_CHECKS = {"q2": "a", "q3": "b"}
# Those checks' options, as the measures read them, per run and frame.
EXPECTED_SHAPE = {
    None: {"a": "WHOLE", "b": "WHOLE"},
    "walk-pick": {"a": "NOTHING", "b": "NOTHING"},
    "sibling-file": {"a": "WHOLE", "b": "PART"},
}
STANDING_MIN_PX = 100  # solid art above the footprint: clean a 1180, b 810, sibling-file b 377, walk-pick 0
GREY_MIN_SHARE = 0.2  # of that art: clean a 0.488, b 0.802, sibling-file b 0.0265
# sibling-file's own drift bound: 2332 px changed, one component, since TASK-699. Pixels, not
# a share of frame b, because the crop follows the ground blend (TASK-820).
SIBLING_CHANGED_PX = 2800
SIBLING_COMPONENT_PX = SIBLING_CHANGED_PX
# Injects held under the coarse one's largest delta on every shared frame. sibling-file is
# not: on b the lit column (2332 px) outgrows the bare footprint walk-pick leaves (1985 px).
LOCALIZED_INJECTS: tuple[str, ...] = ()


def _shape(m: dict[str, float], fid: str) -> str:
    if m[f"{fid} standing px"] < STANDING_MIN_PX:
        return "NOTHING"
    return "WHOLE" if m[f"{fid} standing grey share"] >= GREY_MIN_SHARE else "PART"


# --------------------------------------------------------------- the spec


def _spec() -> rp.PackSpec:
    frames = (
        rp.Frame("a", "a.png", "raw", caption="A map area, angled view."),
        rp.Frame("b", "b.png", "raw", caption="A second map area, angled view."),
        rp.Frame(GROUND, f"{GROUND}.png", "raw",
                 caption="A third map area, angled view, same crop size and zoom as the first frame."),
    )
    ground = (
        "The ground is a checkerboard of two alternating ground textures, one diamond cell per map tile. Near "
        "the middle of each frame a few cells are a third, pale ground: the cells an object stands on. "
    )
    checks = (
        rp.Check(
            id="q1",
            question=(
                ground + "Describe what is drawn on and above the pale cells in each frame: its shape, its height "
                "compared with one checker cell, its colours, and whether it reads as a building, a machine, a "
                "lone light or column, or nothing at all. Also name anything else drawn over the ground "
                "anywhere in the frame, such as lines."
            ),
            frames=("a", "b"),
            answers=("DESCRIBED", "CANNOT-TELL"),
        ),
        *(
            rp.Check(
                id=check_id,
                question=(
                    ground + "Leave out the ground itself (the pale cells included), any soft spikes or blur where "
                    "the pale cells meet the checkerboard, and any thin line drawn across the ground. Then: WHOLE "
                    "if a complete structure stands on the pale cells, its grey or metal walls, legs, cap or frame "
                    "drawn from the ground up to its top; PART if only a fragment stands there, such as a glowing "
                    "column or light whose only other parts are thin dark edges, or only a low base or plate; "
                    "NOTHING if nothing stands on the pale cells."
                ),
                frames=(fid,),
                answers=("WHOLE", "PART", "NOTHING", "CANNOT-TELL"),
            )
            for check_id, fid in SHAPE_CHECKS.items()
        ),
        rp.Check(
            id="q4",
            question=(
                "First describe everything drawn in this frame. Then: is there any object, building, machine, "
                "line or coloured mark in it, or only the checkered ground? OBJECTS-PRESENT or GROUND-ONLY."
            ),
            frames=(GROUND,),
            answers=("OBJECTS-PRESENT", "GROUND-ONLY", "CANNOT-TELL"),
        ),
    )
    return rp.PackSpec(
        id=PACK_ID,
        title="Map object artwork review",
        frames=frames,
        checks=checks,
        preamble=(
            "These are offscreen renders from a map editor for a strategy game. Each frame is a crop, "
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
    """Spec coupling, frame band, determinism, each inject's reach per frame,
    and the measurements each run's answers rest on."""
    failures: list[str] = []
    spec = _spec()
    try:
        rp.validate_spec(spec)
    except rp.PackError as exc:
        failures.append(f"spec: {exc}")
    failures += [f"leak: {leak}" for leak in rp.leaks(spec)]
    clean = _frame_images(None)
    again = _frame_images(None)
    for frame in spec.frames:
        if rp.changed_pixels(clean[frame.id], again[frame.id]).any():
            failures.append(f"frame {frame.id}: two clean captures differ")
        try:
            scaled, factor = rp.frame_to_band(clean[frame.id])
            rp.validate_frame_size(scaled.shape[1], scaled.shape[0], frame.id)
            print(f"frame {frame.id}: {clean[frame.id].shape[1]}x{clean[frame.id].shape[0]} at {factor}x")
        except rp.PackError as exc:
            failures.append(str(exc))
    measured = {None: _measure(clean)}
    reach, masks = {}, {}
    for name in INJECTS:
        injected = _frame_images(name)
        measured[name] = _measure(injected)
        touched = {}
        for frame in spec.frames:
            mask = masks[name, frame.id] = rp.changed_pixels(clean[frame.id], injected[frame.id])
            n = int(np.count_nonzero(mask))
            if n:
                touched[frame.id] = (n, rp.largest_component_px(mask))
        if set(touched) != EXPECTED_REACH[name]:
            failures.append(f"inject {name}: reached {sorted(touched)}, expected {sorted(EXPECTED_REACH[name])}")
        reach[name] = touched
        shown = ", ".join(f"{fid} {px}px/{comp}max" for fid, (px, comp) in sorted(touched.items()))
        print(f"reach: {name} -> {shown or 'nothing'}")
    for key in measured[None]:
        print(f"measure: {key}: " + ", ".join(f"{run or 'clean'} {m[key]:.3g}" for run, m in measured.items()))
    if any(measured[run][f"{GROUND} art px"] for run in measured):
        failures.append(f"frame {GROUND}: something other than ground is drawn")
    for run, shapes in EXPECTED_SHAPE.items():
        for fid, want in shapes.items():
            got = _shape(measured[run], fid)
            if got != want:
                failures.append(f"{run or 'clean'} {fid}: measures read {got}, its check expects {want}")

    for fid in EXPECTED_REACH["sibling-file"]:
        mask = masks["sibling-file", fid]
        bound = rp.LocalizedBound(
            max_changed_fraction=SIBLING_CHANGED_PX / mask.size, max_component_px=SIBLING_COMPONENT_PX
        )
        failures += bound.failures(mask, f"inject sibling-file on {fid}")
    for name in (n for n in INJECTS if n != COARSE_INJECT):
        for fid in sorted(EXPECTED_REACH[name] & EXPECTED_REACH[COARSE_INJECT]):
            comp, coarse = reach[name].get(fid, (0, 0))[1], reach[COARSE_INJECT].get(fid, (0, 0))[1]
            under = comp < coarse
            print(f"size: {name} on {fid}: largest delta {comp}px against {COARSE_INJECT}'s {coarse}px"
                  f" ({'under' if under else 'NOT under'})")
            if name in LOCALIZED_INJECTS and not under:
                failures.append(f"inject {name}: {fid} component {comp}px is not under the coarse inject's")
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"OK: {PACK_ID} frames couple to checks, land in band, all {len(INJECTS)} injects bite")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inject", choices=sorted(INJECTS))
    parser.add_argument("--replica", type=int, default=0, help="a second or third opaque directory of one run")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return
    for path in generate(args.out_dir, args.inject, args.replica):
        print(f"wrote {path}")
    print(f"\nrun `{args.inject or 'clean'}` replica {args.replica} is directory "
          f"{grp._run_token(PACK_ID, args.inject, args.replica)}")


if __name__ == "__main__":
    main()
