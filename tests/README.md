# tests/

The pytest suite: how to run it, its tiers, fixtures and harness. What to
test and at which tier is `TEST_STRATEGY.md`. The suite also still carries the
migration of `tools/verify_*.py`'s checks into real pytest tests, partway
through phase 3 (Migration status, at the end).

## Running

Two suites, each with a wrapper at the repo root (`.sh` on Linux/Mac, `.bat`
on Windows):

```
./run_quick_tests.sh                                # quick suite, in parallel -- 13-21 min on 4 workers by load, no examples/ needed
./run_quick_tests.sh -n 0                           # same suite, serially
.venv/bin/python3 -m pytest                         # same suite, invoked directly: serial, see below
bash tools/ci_parity.sh [tag]                       # same suite as CI's Linux leg sees it (corpus, install, examples/ hidden); run before every tag
bash tools/ci_parity.sh --fresh-venv [tag]          # same, on a throwaway venv with what CI would install today (needs network)
.venv/bin/python3 -m pytest -m test_map             # the test map items alone

./run_full_tests.sh                                 # full suite: quick plus slow plus the FULL examples/ corpus, in parallel -- 35-50 min on 4 workers
./run_full_tests.sh --maxprocesses 4                # same, on a machine with less RAM
./run_full_tests.sh --scenario-dir=/path/to/other/examples
AOE2DE_INSTALL_PATH=/path/to/AoE2DE ./run_full_tests.sh   # full suite plus the install-backed items (TEST_STRATEGY.md)
# Opt-in, for the legacy-game items and every review pack --check (tools/REVIEW_PACK.md, "Where --check runs"):
# AOC_INSTALL_PATH, HD_INSTALL_PATH, AOE1_INSTALL_PATH, DESCAPE_PACK_AOEDE_IDMAP, DESCAPE_PACK_MOD_PROFILE

.venv/bin/python3 -m pytest -m corpus -k "viewer_pick or copy_paste"   # scoped: corpus items on the corpus subset
```

The **quick suite** is everything that needs no local data and is not
`slow`: `pytest.ini`'s default selection, the test map items included. It is
the one obvious command for "did I break anything", and what CI and
`tools/ci_parity.sh` run. `ci_parity.sh` first checks `.venv` against the
requirement files' `==` pins; `--fresh-venv` also catches drift in the unpinned
ones. The **full suite** is every item: the quick suite
plus the `slow` checks and the corpus items against the complete `examples/`
(`--corpus-full`), in one run at default tile sizes. Run it before a release or
after touching rendering or write-path internals. Older text that says
`run_all_tests` or "default
tier" means the quick suite.

**Render-oracle tile sizes.** In the quick suite, `test_terrain_units_viewer.py`,
`test_invalidate_units_splice.py`, `test_elevation_unit_splice.py`, and
`test_terrain_blend_render.py` use 32 px instead of 64 px base tiles on small
maps. This reduces pixel work without changing graphics quality.
`test_native_composite.py` stays at its usual size for the macOS CI oracle.
`--default-tile-px` uses the usual tile sizes for a scoped run; both full-suite
wrappers pass it. If an opted-in test depends on chunk boundaries or a mip
level missing at 32 px, mark it (or just the affected parameter) with
`@pytest.mark.default_tile_px(reason="...")` and explain what it pins.

**Parallel runs.** The wrappers run the suite under pytest-xdist
(`requirements-dev.txt`) with `-n auto --maxprocesses 8 --dist loadgroup`:
one worker per CPU, capped at 8 so the machine stays usable during a run.
`tools/ci_parity.sh` and CI cap at 16 instead. Arguments you pass come last
and win, so `-n 0` runs serially and `--maxprocesses 16` raises the cap.
Measured on a 32-thread, 61 GB machine (2026-09-25), all with the same 7093
passed, 50 skipped, 609 deselected:

| workers | wall time | extra memory in use |
|---|---|---|
| serial | 28:55 | 4.9 GB peak RSS |
| 8 (the wrappers' cap) | 3:56 | 5.9 GB |
| 16 (CI's cap) | 2:22 to 2:34 | 6.9 to 7.5 GB |
| 32 | 2:07 | 9.8 GB |

Past 16 workers the gain flattens (11% for 43% more memory), hence CI's cap.
`pytest.ini`'s addopts deliberately stays serial: `test_font_dpi_sweep.py`
and `test_collection_env.py` spawn child pytests that inherit addopts (and
`PYTEST_ADDOPTS`), so a `-n` there would fan out again in every child.
`--dist loadgroup` keeps the DPI sweep's seven cases on one worker so its
module fixture starts its seven subprocesses once, not once per worker.

A modal `QMessageBox` hang stalls one worker and with it the whole run, just
as silently as serially; wrap runs in `timeout 1800` when working near
trigger edits. To check no file depends on an earlier one having run, run
each alone in a fresh process (exit 5 is a file whose every test is
corpus/slow, so it is fine). From the repo root:

```
ls tests/test_*.py | xargs -P 16 -I{} sh -c '.venv/bin/python3 -m pytest --no-header -q -p no:cacheprovider {} > /dev/null 2>&1; s=$?; [ $s -eq 0 ] || [ $s -eq 5 ] || echo FAIL {}'
```

A worker crash (a `Fatal Python error`, then `node down: Not properly
terminated`) stops the run: `tests/conftest.py` defaults xdist's
`--max-worker-restart` to 0, and xdist reports the crashed test as a failure
and prints `worker gwN crashed and worker restarting disabled`. With restarts
on, the loadgroup scheduler hands workers scopes the crashed one had
already finished, which run nothing, and the run sits near 99%
forever. Passing `--max-worker-restart N` brings restarts back with that
risk.

`test_lint.py` (default tier, runs `ruff check .`, see `ruff.toml`) fails
outright, not skips, if ruff isn't installed. `.venv/bin/python3 -m pip install
ruff` (`requirements-dev.txt`) before running the suite for the first time.
The selected ruleset is broad rather than syntax-only, so expect this test to
catch style and idiom findings (line length at 140, import order, bugbear,
security, datetime, modernization) as readily as real errors.

**Native composite kernel.** `test_native_composite.py` compares the
compiled kernel (`descape/_composite_native.pyx`) against the numpy code it
replaces, byte for byte, and skips when the kernel isn't built:
`.venv/bin/python3 tools/build_native.py` builds it (cython from
`requirements-dev.txt`). `DESCAPE_REQUIRE_NATIVE=1` turns that skip into a
failure (CI and `ci_parity.sh` set it, and build first).
`DESCAPE_COMPOSITE=numpy` or `native` forces the backend the rest of the
suite renders with, and decodes .sld sprites with. `test_sld_native.py` does
the same for the kernel's SLD walk and delta-chain decode against
`sld_decoder`'s numpy path. Run the tier once each way after a kernel change.

**Anything that rebuilds `.venv` drops the dev dependencies, pytest
included** -- `bootstrap.py` (what the `LAUNCH_DEscape_*` launchers run)
installs `requirements.txt` only, correctly, since it sets up an end-user
install rather than a development one. So a cold launcher run, or deleting
`.venv` by hand, leaves `.venv/bin/python3 -m pytest` reporting
`No module named pytest` until you reinstall:
`.venv/bin/python3 -m pip install -r requirements-dev.txt`. The app itself
works fine in that state, which is what makes it confusing.

Bare `pytest` (not `.venv/bin/python3 -m pytest`) is not the documented
invocation -- this repo has no `pyproject.toml` on purpose and isn't
pip-installable, so nothing guarantees `pytest` on PATH resolves to this
venv's install.

**The full suite takes 35-50 minutes on 4 workers** (38 min as load avg rose
from 3 to 19 on 2026-11-22, 47 min at load avg 20 on 2026-11-18; peak RSS 4.8 GB
for the largest process on 2026-11-22) with the real 21-file
`examples/` corpus (full-canvas render comparisons on files up to 480x480,
`~30` random rects per file per check, etc.) -- expensive enough that
running it after every routine change is its own problem. The corpus
items run only there: the quick suite runs no `examples/` file at all.
`conftest.py`'s `CORPUS_SUBSET_NAMES` (`2_Joan_coop_1`,
`C2_ElCid_coop_1`, `F7_2_Dos Pilas` -- a small cross-section of real
map-size bands, including the 480x480 outlier that dominates full-corpus
runtime the most -- plus the 200x200 scenario-1.37 `0_June_Event_Scenario`,
the only file the Number of Players gate refuses) is what `-m "corpus or slow"` runs
when invoked directly without `--corpus-full`: the corpus subset, for scoped
runs. When iterating on a change that only touches one or two scripts,
`-k` narrows further on top of it -- e.g. `-m "corpus or slow"
-k "viewer_pick or copy_paste"` re-verifies just the gui-tier tests against
the corpus subset in under a minute. Check which modules a change can possibly
affect first (e.g. `grep -l "import settings" descape/*.py`) rather than
assuming the full corpus needs re-running.

## Tiers

| Marker | Contents | Default |
|---|---|---|
| _(none)_ | synthetic + fixture-based tests | quick suite |
| `corpus` | needs the real `examples/` corpus | full suite (`--corpus-full`); `-m corpus` alone runs the corpus subset `CORPUS_SUBSET_NAMES` |
| `slow` | full-render comparisons, O(pixels) sweeps, tool self-tests, refactor goldens (`TEST_STRATEGY.md`) | full suite |
| `quick_keep(**params)` | a param combination a thinned sweep keeps quick (below) | every combination no keep names becomes `slow` |
| `half_tile_px` | render oracles that can use smaller tiles | 32 px base tiles on small maps, quick items only |
| `default_tile_px(reason)` | an oracle that needs its usual chunk or mip geometry | overrides `half_tile_px` for the marked item |
| `test_map` | runs on the generated test map or its game resave (see below) | quick suite; `-m test_map` runs it alone with no `examples/` |
| `gui` | offscreen `ViewerWindow`, needs PyQt5 | runs if PyQt5 imports; several default-tier tests are `gui`-only, not paired with `corpus` (`test_lazy_viewport.py`, `test_new_map.py`) |
| `real_gc_freeze` | asserts on a load's, a close's or the first trigger parse's `gc.freeze()`, unfreeze or collect, or times work right after a load | every tier; without it the viewer's collect, freeze and unfreeze are stubbed (below) |
| `font_sensitive` | wrap/fit geometry checks on the Map Options and trigger property forms, and the Units, Players, Diplomacy and View info-page minimum-width checks | runs at the pinned 96 DPI; `test_font_dpi_sweep.py` also re-runs them at 72-168 DPI, one subprocess per DPI |

`test_lint.py` (`ruff check .`, see `ruff.toml`) runs in the default tier
alongside these, unmarked, since it's not a corpus/gui/slow concern. It stays
a fast static check despite the breadth of the ruleset: a cold `--no-cache`
run over all 348 linted files takes well under a second.
`test_module_size.py` (default tier, unmarked) holds every `descape/*.py` and
`tests/*.py` file to a line ceiling: a default, or its entry in the file's
table; its docstring says when and how to raise one.

The default tier is meant to give the same result on any machine.
`testkit/qt_window.ensure_qapp()` pins the app font to the bundled
`testkit/fonts/DejaVuSans.ttf` at 12pt and hard-sets `QT_FONT_DPI` to 96, so
a shell's own `QT_FONT_DPI` has no effect; only `DESCAPE_TEST_FONT_DPI`
(which the sweep sets) overrides it. On macOS it sets 3/4 of that DPI (72)
and a matching larger point size, so the font has the same pixel size and
Qt's styles, which scale by DPI over 72 there, keep Linux's metrics. The session header prints the resolved
font, DPI and one reference string's advance. Two guard tests back this up:
`test_collection_env.py` collects the whole suite with `HOME`,
`XDG_CONFIG_HOME` and `AOE2DE_INSTALL_PATH` hidden and an empty
`--scenario-dir`, and fails on any collection error, and
`test_font_dpi_sweep.py` runs the `font_sensitive` checks across DPIs.

`AOE2DE_INSTALL_PATH` outranks the config `conftest.py` hides, so a test
whose premise is "no install" deletes it itself (the autouse
`_no_install_from_the_environment` fixture several files carry), and a test
that needs an install takes `fake_install` (or its own
`set_install_path_override()`), which outranks the variable. A texture
stand-in (a patched `asset_source.get_terrain_texture_array`) serves only a
terrain with no real file, so a test serving one, or counting the getter's
calls, calls `conftest.hide_install()` first (or a file's own fixture with the
same body); otherwise a visible install's real textures win.

Pass `--scenario-dir` in its `=` form when the path is outside the repo and
no test path follows: otherwise the bare directory becomes pytest's rootdir
and the option goes unrecognised.

### Thinned to the full suite

The costliest parametrized sweeps keep one or two combinations in the quick
suite and run the rest in `run_full_tests` only. Each kept combination is a
`@pytest.mark.quick_keep(**params)` on the test, so
`grep -rn quick_keep tests/` lists every thinned test and what it keeps.
`conftest.py`'s collection hook marks every combination no keep names `slow`. A
keep names only the params it pins: `quick_keep(style="sloped")` keeps every
sloped combination. A keep naming a param the test lacks stops collection
with a usage error, and so does a keep matching none of its test's
combinations, unless node ids or `--lf` narrowed the collection (a rerun of
thinned combinations).

The keeps were picked from per-test timings (2026-11-18): mostly the first and
last collected combinations, which usually differ on every axis of a cross
product, with a few swapped so the two differ on the axis that carries the
assertion, and the default `editor_parchment_red` preset plus the legacy
`dark` one for the theme sweeps. Never thinned: the `AGENTS.md` hard-rule
pins, write-path, byte-identity and round-trip tests, `test_map` items, the
read-path oracles (`test_scenario_io.py`, `test_structure_walk.py`), the
settings write guards, and what CI's other legs run as their own oracle:
`test_native_composite.py` and `test_sld_native.py` (the macOS leg) and
`test_font_dpi_sweep.py`. CI
runs the quick suite only, so a thinned combination runs on Linux, locally,
in `run_full_tests` alone; the `test_terrain_blend_render.py` backend sweeps
keep one numpy and one native combination each. Thin a test only when it
costs 8 s or more summed across its params, and only while the quick suite
is over its budget (`TEST_STRATEGY.md`, "Budgets"), measured with
`--junitxml` for summed item time. It ran 12:43 and 49.6 CPU-min on
2026-11-22 at load 6-8, and 20:34 and 81 CPU-min at load 15-21: past 4 busy
CPUs, other processes' load stretches every item, so compare runs at similar
load. A second round on 2026-12-12, after a run of 19:03 and 75 CPU-min with
the load rising from 4 to 29, thinned 24 more sweeps (135 items, about
170 s) to their cheaper combination.

A `pytest_terminal_summary` hook in `conftest.py` prints how much of the
run was deselected/skipped, so an empty `examples/` or a default `-m` run
doesn't silently read as full coverage.

A per-file test (one that takes `scenario_path`) without a `corpus` mark
runs first on the generated test map and its game resave, as `[map240]`
and `[test_map_game_resave]` items marked `test_map`, then on each corpus
file as a `corpus`-marked item. So the quick suite runs the map items and
the full suite adds the corpus files. A named-file test's map sibling (see Fixtures), and every test in
`test_test_map_fixture.py` and `test_test_map_game_resave.py`, carries
`test_map` itself; `test_test_map_collection.py` fails on a test that reads
`conftest.TEST_MAP_PATH` or `TEST_MAP_RESAVE_PATH` without it. A test that keeps
`corpus` (a census of real files, a real-file baseline, an install-only
check, or one that would only skip on the map) gets the corpus files alone,
with a one-line comment saying why.

## Fixtures

Each generated file below is pinned twice against its generator, as is the
New Map splice against the real 240/480 exports: header plus decompressed
body, which holds on any zlib, and a `..._byte_identical`
sibling on the compressed bytes, which skips (`testkit/zlib_runtime.py`)
when the interpreter's zlib is zlib-ng, since its deflate output differs
from stock zlib's while inflating to the same body. A sibling failing on CI
while its partner passes means the file was regenerated off stock zlib:
regenerate it on stock zlib.

- `descape/templates/blank_120x120.aoe2scenario`
  (`descape/scenario_io.BLANK_TEMPLATE_SIZES`) -- tracked in git so the
  default tier needs no corpus. The one shipped donor template `File > New
  Map` generates every size from (`descape/scenario_new.py` splices a resized
  terrain array into it; see that module's docstring) -- not test-only, so it
  lives with the other package data files instead of under `tests/`. Square,
  scenario v1.59, `terrain_write_supported`, and **unit-free**. Derived, not
  exported: `tools/gen_blank_template.py` generates it from the 1.58 donor
  below by setting the three fields that carry a scenario's version
  (`FileHeader.version`, `DataHeader.version` and the Triggers section's
  `trigger_version`); regenerate with
  `.venv/bin/python3 tools/gen_blank_template.py` and commit the result.
  `tests/test_blank_template.py` pins it three ways: against a fresh
  generator run, against the game-saved 1.59 oracle below, and against the
  newest scenario version DEscape has a trigger vocabulary for, so a library
  pin that brings a new version fails there until the template is
  refreshed. `tests/fixtures/
  golden_blank_120x120.aoe2scenario` is the older, already-unit-free 120x120
  export that predates that discovery; kept as the strip tool's own no-op
  self-test golden reference (`tests/test_strip_units.py`).
  The six building-dependent `verify_batch_api` checks would return `None`
  ("no player has any on-map building") on this unit-free template, which
  the adapter maps to `pytest.skip`, so it is not their input. The generated test map
  (`tests/fixtures/test_map_240x240.aoe2scenario`) has buildings, water
  beside dirt and elevation, so all nine `verify_batch_api` path checks now
  run on it in the quick suite (`map240`).
- `descape/templates/blank_ror_120x120.aoe2scenario`
  (`descape/scenario_io.BLANK_ROR_TEMPLATE_PATH`): the Return of Rome
  donor every Return of Rome `File > New Map…` choice splices from (GH
  #243). A blank 120x120 map saved by the 1.59 Return of Rome editor,
  unit-stripped via `tools/strip_units.py`, with its creator name set to
  "DEscape". **Not generated**: refresh it by hand from a newer game save
  (the steps are on `BLANK_ROR_TEMPLATE_PATH`). `tests/test_scenario_new.py`
  pins its preconditions (RoR header, unit-free, blank terrain, the creator
  name), and `tests/test_blank_template.py` fails once a newer scenario
  version is supported until it is refreshed.
- `tests/fixtures/blank_120x120_v158.aoe2scenario`: the 1.58 donor, and the
  shipped template's own bytes until 1.59. A real in-game "Blank" map export,
  unit-stripped via `tools/strip_units.py`, since that map style actually
  seeds sparse `GRASS_GREEN` ground-scatter doodads rather than producing a
  literally empty map. It is the source `tools/gen_blank_template.py` reads,
  the donor of the three 1.58 fixtures below (`triggers_120x120`,
  `find_triggers_120x120`, `units_120x120`), and the donor
  `tests/test_scenario_new.py` reproduces the two real 1.58 exports from.
  **A real export, never regenerated.**
- `tests/fixtures/real_blank_120x120_v159.aoe2scenario`: a blank 120x120 map
  saved by the 1.59 game editor, untouched. **A byte oracle**:
  `tests/test_blank_template.py` requires the shipped template to equal it
  except in three fields a template inherits from its own save (the save
  timestamp, the stored filename and Player 1's editor camera, which was
  moved off the centre in this save). The same comparison run on the 1.58
  donor fails and names the three version fields, which is that test's
  permanent negative control. Replace it only with a newer game save, never
  with a generator run.
- `tests/fixtures/real_blank_{240x240,480x480}.aoe2scenario` -- real
  AoE2:DE 1.58 "Blank" map exports (unit-stripped the same way as the 1.58
  donor above), moved from `descape/templates/` once `descape/scenario_new.py`
  could reproduce them from the 120x120 donor. **Byte oracles, not
  regenerable assets** -- `tests/test_scenario_new.py`'s central test
  reproduces them from the 1.58 donor and compares byte-for-byte (header and
  decompressed body everywhere, compressed bytes on stock zlib); regenerating
  these files *from* the donor would make that comparison a tautology and
  silently stop testing anything. If they're ever replaced, it must be with
  a fresh real game export, never a generator run.
- `tests/fixtures/triggers_120x120.aoe2scenario` -- the default tier's only
  scenario that actually has triggers. Generated from the 1.58 donor above
  by `tools/gen_trigger_fixture.py`; regenerate with
  `.venv/bin/python3 tools/gen_trigger_fixture.py` and commit the result.
  **A test input, not a byte oracle** -- the opposite of `real_blank_*` below,
  and regenerating it is expected rather than forbidden.
  `tests/test_trigger_fixture.py` pins the committed bytes against a fresh
  generator run, so a drifting generator shows up as a failure rather than
  silently. Trigger 3 also carries the map coordinates
  `tests/test_trigger_geometry.py` reads: a condition area, a patrol (area +
  location), a location-only effect, a half-set area and a whole-map area.
  After those come the placed-unit references `tests/test_unit_references.py`
  resolves, backed by three Player 1 units (two archers and a house, ids
  500-502): a Destroy Object on the house, a Task Object whose selection and
  location object name the three, a Patrol with a selection and no location,
  and a Destroy Object naming id 999, which nothing carries.
  Four triggers, chosen for what each exercises rather than for volume:
  trigger-to-trigger references (so a reorder/delete has something to remap),
  an armour effect whose quantity is bit-split across
  `_quantity_int`/`_quantity_float`/`variable`, a named variable, and populated
  str32 fields. **Empty strings are written the game's way (length 0), not the
  library's (length 1 holding a NUL)** -- see the generator's
  `_game_style_bytes()`. Without that one difference the file is in
  AoE2ScenarioParser's own normal form, re-serializes through it perfectly, and
  the default tier cannot tell the phase 4b byte-blob write path apart from
  whole-section re-serialization (verified by mutation, both ways).
- `tests/fixtures/units_120x120.aoe2scenario` -- the default tier's only
  scenario with a non-trivial Units section, for the same reason the trigger
  fixture above exists: every other tracked fixture is unit-free (bar the
  trigger fixture's three, which only back its unit references), and a
  unit-free file passes every phase 3.5a write-path claim trivially.
  Generated from the 1.58 donor by `tools/gen_units_fixture.py`;
  regenerate with `.venv/bin/python3 tools/gen_units_fixture.py` and commit
  the result. **A test input, not a byte oracle**, same convention as
  `triggers_120x120.aoe2scenario`. `tests/test_units_fixture.py` pins the
  committed bytes against a fresh generator run.
  8 units: two GAIA trees and a GAIA wall covering both `rotation`
  variant-index encodings AGENTS.md names (a plain integer, and the same
  index as `k*2pi/5` radians -- neither is an angle), a real on-map
  building plus two more units for Player 1 (one garrisoned in that
  building), and two units for Player 2 (one with a non-empty caption --
  the only coverage anywhere for the caption normalizer's unmeasured
  non-empty branch, see `descape/unit_model.py`'s `_serialize_unit`
  docstring). Empty captions are written the game's way (length 0), not the
  library's (length 1 holding a NUL) -- same `_game_style_bytes()` helper
  the trigger fixture uses, now shared via `tools/_fixture_bytes.py`.
- `tests/fixtures/v159_units_triggers.aoe2scenario` -- the default tier's
  only scenario version 1.59 file with units and triggers, read through
  AoE2ScenarioParser's own v1.59 definitions. Generated from the shipped
  1.59 template by `tools/gen_v159_fixture.py` (units and triggers added
  through the library; the template already carries the version, trigger
  version included); regenerate with
  `.venv/bin/python3 tools/gen_v159_fixture.py` and commit the result. **A
  test input, not a byte oracle.** `tests/test_v159_load_path.py` pins it
  against a fresh generator run. 11 units on GAIA and Players 1-2 carrying
  every capture setting (-1..3), ordered so list neighbours always differ,
  and two triggers with an Object Visible Multiplayer condition, one with
  `allow_in_fog=1` between two timers. That ordering is what makes the
  slot-shift regression tests bite: they guarded `descape/unlinked_fields.py`
  on the 0.8.3 pin and now prove the library's own linking of both fields.
  `reference_id`s have a deliberate gap, and `next_unit_id_to_place` sits
  above every assigned id, mirroring every real corpus file (a naive
  `len(units)`-based add path fails on either).
- `tests/fixtures/test_map_240x240.aoe2scenario`: a 240x240 v1.59 map of
  every catalog object, terrain, trigger condition and effect plus bug-bait
  regions (map edges and corners, stacks, cliffs, walls, gates, garrisons,
  odd values), built through the app's own edit models and tools from the
  shipped template by `tools/gen_test_map.py`; regenerate with
  `.venv/bin/python3 tools/gen_test_map.py` and commit the result. **A test
  input, not a byte oracle**: every serialization change regenerates it.
  64,437 bytes. `tests/test_test_map_fixture.py` pins it against a fresh
  build (about 2.6 s), checks it holds every catalog and vocabulary entry,
  and holds each of the generator's `REGIONS` and `SECTIONS` to its one-line
  "why". Those checks are `test_map` and in the quick suite, so a stale map
  fails it, on CI and in `tools/ci_parity.sh` too: after a serialization or
  `tools/gen_test_map.py` change, run `./run_quick_tests.sh` (or
  `-m test_map` alone). The run also writes
  `build/test_map_bisect/` (each risky region or section alone, for an
  in-game check); `--no-bisect` skips that.
  **`REGIONS` is the contract for finding a feature**: a test that needs
  one (the walls, a gate, the elevation staircase) reads its rectangle from
  `conftest.load_verify_module("gen_test_map").REGIONS` rather than
  hard-coding tiles, and the inventory test keeps each region holding what
  its "why" says. Besides the `[map240]` items of per-file tests, a corpus
  test that names a real file or takes `corpus_files` may have a separate
  `test_map` sibling on the map next to it; the corpus original stays
  alongside it.
- `tests/fixtures/test_map_game_resave.aoe2scenario`: the test map opened
  and saved once in the AoE2:DE 1.59 editor. Never regenerated. Every
  per-file test that runs on the map also runs on it (param id
  `test_map_game_resave`), and `tests/test_test_map_game_resave.py`
  compares the two, listing each change the game makes on save. When a
  generator change moves one of those, update the expected drift there or
  refresh the resave with a new in-game save.
- `tests/fixtures/test_map_resave_source.aoe2scenario`: the exact test map
  the game re-saved into `test_map_game_resave`, frozen there and never
  regenerated, so the pair stays a real old-file-and-re-save reference for
  `tools/structure_infer.py`. `test_map`-marked wherever used. Refreshing
  the resave replaces this file with the map that was re-saved.
- `tests/fixtures/infer_false_break_{source,resave}.aoe2scenario`: the
  2026-10-17 resave pair, frozen when the resave was refreshed. Its game
  rewrite of `player_data_3[0]` reads as a layout break with realignment off,
  which the newer pair's does not, so it keeps
  `test_a_false_reference_break_refuses_rather_than_accepting_junk` on that
  guard. Never refreshed.
- The structure inference tests: `test_structure_walk.py`,
  `test_format_scan.py`, `test_structure_infer.py`,
  `test_infer_structure_cli.py` and `test_structure_backtest.py` run in the
  quick suite on the 1.59 fixture (the frozen-pair items are `test_map`).
  Their `corpus` items walk every corpus file and backtest every library
  version bump with a corpus file of the new version (about 6 min on 4
  workers), byte-identical files counted once. With the maintainer's
  private corpus present they pin the coverage table in
  `test_structure_backtest.py`; with `examples/` alone they check only
  that no backtest comes out WRONG, and skip the pin. The `slow` item
  `test_two_inserts_fuzz_300_seeds_never_wrong` (`-k 300`) runs the
  search's two-insert fuzz over 300 seeds, with and without a reference,
  and `test_blind_retries_on_trigger_structs_never_come_out_wrong` fuzzes
  the retries after a blind dead end.
- The compatibility view tests: `test_scenario_compat.py` (the analysis
  and proxy), `test_scenario_compat_write.py` (the terrain writer) and
  `test_viewer_compat.py` (the window, offscreen) simulate a
  newer version by reading a known file under the version before it, or
  with its version rewritten to 1.60. Quick suite, the game re-save item
  `test_map`. The `corpus` item reads every corpus file under the version
  before its own, fails on any trusted area that disagrees with the normal
  load, and with the private corpus present pins `COMPAT_COVERAGE`.
- `tests/fixtures/test_map_script.xs`: an empty-`main()` stub for the
  `script_name` the map names. DEscape never embeds script content, so to
  open the map in AoE2:DE without an "XS: Error 0354: failed to open file"
  dialog, copy it into the game profile's `resources/_common/xs/` first.
- `examples/` -- untracked, gitignored, opt-in. The real 21-file corpus
  (a mix of scenario versions, sizes up to 480x480). Absent on a fresh
  clone or worktree; the corpus tier reports why it skipped rather than
  silently passing. `conftest.py`'s `CORPUS_SUBSET_NAMES` is a checked-in
  list of 4 filenames from within this corpus, not a separate directory or
  fixture -- these are third-party scenario files, not this repo's own
  content, so nothing under `examples/` itself is ever committed. The corpus
  subset is "the full corpus, filtered by name" rather than its own asset.

## `config.yaml` isolation

Every test gets `descape.settings.CONFIG_PATH` (and `asset_source`'s own
copy) redirected to a per-test `tmp_path/config.yaml` via `conftest.py`'s
autouse `_isolated_settings` fixture, and every `settings.py` module-level
memoized global reset. That reset list is
`testkit.settings_isolation.MEMOIZED_GLOBALS`, shared with the `tools/gen_*`
capture scripts (which call its `isolate_settings()`, having no fixture to
lean on) and guarded by `test_settings_isolation.py`, which discovers the real
set from `settings.py` and fails when the list has drifted.
`CONFIG_PATH` now resolves to the OS-standard
per-user config location rather than a repo-relative path, which makes
this redirect more important, not less -- an unredirected write now lands
in the developer's real `~/.config/DEscape/` (or platform equivalent)
instead of a gitignored file inside the checkout. This is load-bearing,
not just hygiene: found by
tracing (not by reading) that `ViewerWindow.closeEvent()` unconditionally
calls `settings.set_window_size()` on every window close, which without
this redirect writes straight through to the developer's real
`config.yaml` on every gui-tier test. Confirmed via md5sum/mtime that
Phase 1's first two corpus runs already did this to the real file before
the fixture existed -- silently harmless only because the offscreen
window's size happened to round-trip to the same bytes already on disk.

Side effect worth knowing about, not yet a deliberate decision: because
the redirected config starts empty, `settings.get_graphics_quality()` and
`settings.get_elev_step_pct()` now resolve to their hardcoded defaults for
every test, rather than whatever the developer last saved via the Settings
dialog. That's a real determinism improvement (the migration plan's hazard
6 asks for exactly this -- render output pinned to a stated quality rather
than "whatever the last developer saved") but it's implicit today. Phase
3's render-touching migrations should pin `graphics_quality`/
`elev_step_pct` to an explicitly stated value in the test itself rather
than relying on "the redirected config happens to be empty."

## Temporary files

Every test's `TMPDIR` and `tmp_path` are its own: `conftest.py`'s autouse
`_temp_files_in_tmp_path` points `TMPDIR` and `tempfile` at the test's
`tmp_path`. `pytest.ini` sets `tmp_path_retention_policy = failed`, so a
passing test's dir is removed at its teardown, and a green run without
`--basetemp` removes its whole basetemp. A failing test's dir is kept under
the basetemp (`pytest-of-<user>/pytest-N/popen-gwN/<test>`) for the last
three runs. A fixture that reads or writes a test's files at teardown must
take `tmp_path` itself, so it tears down before the dir is removed (as
`_aoe2_dataset` does).

## Leaked windows are deleted after every test

A `ViewerWindow` a test never closes outlives it: everything that references
it sits inside its own widget graph, and either a cycle through a child
widget's C++ parent link (invisible to Python's collector) or the viewer's
`gc.freeze()` on a scenario load keeps it. Left alone they pile up to
dozens per xdist worker, and each one re-inks its icons on every palette
change, so a worker's per-test cost grew about tenfold with its age. The
`pytest_runtest_teardown` hook in `conftest.py` therefore runs, after every
test's own finalizers, `testkit/window_reaper.py`'s `reap()`, which
`deleteLater()`s every top-level `ViewerWindow` still alive. It never calls
`close()`: by then `_isolated_settings` is undone, and `closeEvent()` would
write the developer's real `config.yaml` (above).
Before deletion, it empties each reaped window's chunk and reduced render
stores so those buffers do not wait for the periodic collection.

A window a live module-, class- or package-scoped fixture holds is spared,
whether or not the finished test requested that fixture: the fixture's value,
its tuple elements and a `.window` attribute count. A render cache held by
such a fixture is also spared, even if its window is reaped. A session-scoped
fixture is not tracked (pytest runs its setup hooks without `tests/conftest.py`), so
it, like a fixture that holds its window in another shape, calls
`window_reaper.keep_window()`. A test that touches a
window an earlier test built now fails with `wrapped C/C++ object ... has been
deleted`: that is hidden cross-test coupling, so fix the test rather than
exempting it. `test_window_reaper.py` pins the hook.

## A load's full collection is stubbed

Every scenario load runs one full `gc.collect()` and then `gc.freeze()`
(`_freeze_loaded_document()`). In a worker that has run thousands of tests
that collection walks everything the worker holds, pytest's own collected
items included, and it was about 40% of the quick suite's time. So
`testkit/gc_amortize.py` gives every viewer-family module a stand-in `gc`
whose `collect()`, `freeze()` and `unfreeze()` do nothing: a load, a close
and the first trigger parse still run their bodies, but neither collect nor
unfreeze. After collection, `conftest.py` freezes the session baseline (the
collected items and everything imported). Once each test is over and pytest
has dropped its fixture values (a `pytest_runtest_protocol` wrapper), one
collection runs every 25 tests: it pumps Qt's events under a throwaway
config path, collects, which frees the reaped windows, and freezes again, so
each collection walks only what the last 25 tests left. Every 500 tests,
and after a `real_gc_freeze` test, it unfreezes first, which frees
anything frozen while still alive. It also drops the game-data tables each
data-mod test cached under its own `tmp_path` key. A test that asserts on a
load's, a close's or the trigger parse's freeze, unfreeze or collect, or
times work right after a load where an automatic collection over the
unfrozen document could break its bound, is marked `real_gc_freeze` and
gets the real calls. `test_gc_amortize.py` pins it.

For the same reason, a test module that caches a parsed map for its own
tests (`functools.cache` on a loader) clears it in an autouse module-scoped
fixture's teardown, as `test_scenario_new.py` does: a 480-tile map is about
half a million objects, and kept for the session every later collection on
that worker walks it. In practice xdist hands each worker a module's tests
in one contiguous run, so the clear rarely costs a second parse.

## Process-global hazard: verify modules share one interpreter

All 11 `tools/verify_*.py` modules import into the *same* pytest process
now, where each used to be its own standalone script invocation.
`verify_batch_api.py`'s own module docstring (lines 43-60) documents that
AoE2ScenarioParser does a **class-level** property swap
(`Unit.caption_string_id`/`caption_string`) the first time any
older-format (pre-1.54) scenario loads in a process, and that swap is
never reverted for later scenarios in the same process. Under the
standalone scripts this was invisible (one process per script). Under
pytest, corpus-tier test *ordering* can now matter in a way it never did
before -- if a corpus-tier failure doesn't reproduce when run standalone
or in isolation (`-k` to just that test), suspect this before suspecting
the check itself.

## Adding a test

Test logic against synthetic data, or a file from `tests/fixtures/` (copied
to `tmp_path` before anything writes to it), in the quick suite. Mark a test `gui` only for the part
that needs a live `ViewerWindow`, and `corpus` only when it needs the real
scenario corpus. Which tier a test belongs in, and whether a change owes
one at all, is `TEST_STRATEGY.md`'s Admission section: the lowest layer that
sees the failure, and `slow` for a new item over a second on a surface it
does not list as rigorous, for tool self-tests and for refactor goldens. A test that reads the test map
is marked `test_map` whatever its runtime, so `-m test_map` selects it (see Tiers).
A corpus test that asserts counts or rates measured on `examples/` calls
`conftest.require_reference_corpus(request.config)` first, so it skips when
`--scenario-dir` points at someone else's scenarios.
New `tools/verify_*.py` scripts are not the convention
going forward.

## Patching the viewer's module globals

A test or tool never writes to a viewer module's globals directly: not
`monkeypatch.setattr(viewer, "X", ...)`, not a `"descape.viewer.X"` target
string, not `viewer.X = ...`. Call
`testkit.viewer_family.set_viewer_global(monkeypatch, "X", value)`, which
sets the name in every module of `VIEWER_MODULES` that binds it, so the patch
still reaches its reader when code moves between those modules. A tool passes
a `pytest.MonkeyPatch()` it undoes itself. Read a patched name's current value
with `viewer_global("X")`, and import a name the viewer only imports
(`QMessageBox`, `ScatterDialog`) from its own module rather than through
`viewer`. Patching a class object (`monkeypatch.setattr(QMessageBox,
"question", ...)`) is fine. `tests/test_viewer_family.py` fails on the raw
forms.

## Patching the render modules' globals

The same rule holds for the `descape/render*.py` and `descape/render_cache*.py` modules,
through `testkit.render_family`: `set_render_global(monkeypatch, "X",
value)` and `render_global("X")`, `set_render_cache_global()` and
`render_cache_global()`. A patch list or loop that mixes these modules with
other objects names the family, `RENDER` or `RENDER_CACHE`, never the module
object, and applies each entry with `patch(monkeypatch, target, name,
value)` (`current(target, name)` reads one back). A render module held as a
value (in a tuple, passed, returned) fails `tests/test_render_family.py`,
which also fails a read through `render.` or `render_cache.` of a name the
module only imports, in `descape/` and `native/` too: import that name from
its own module. A switch that must last the process (a bench child's arm, a
worker's patch) uses a `pytest.MonkeyPatch()` that is never undone. A tool
that loads another checkout refuses one without `testkit/render_family.py`.

## Migration status

- Steps 0-3 done: pytest scaffolding, Phase 1 adapter (`conftest.py` +
  `test_legacy_adapter.py` + `migration_manifest.py`) wrapping all 44 (now
  46 -- phase 3.5a split one `verify_batch_api.py` check into two and
  `set_layer` added one, see `migration_manifest.py`'s own docstring) checks
  with zero edits to the
  verify scripts, new tests #1-3 (`test_private_api_guard.py`,
  `test_edit_history.py`, `test_settings.py`).
- Step 4 done: `generate_reference_pngs`/the two benches extracted into
  `tools/gen_iso_reference_pngs.py` / `tools/bench_incremental_latency.py` /
  `tools/bench_chunk_px.py`. All three source verify scripts
  (`verify_iso_render.py`, `verify_iso_incremental.py`, `verify_iso_chunks.py`)
  keep every `check_*` function untouched; only the extracted function and
  its `main()` wiring were removed. `migration_manifest.py`'s
  `generate_reference_pngs` entry now records `tool:tools/gen_iso_reference_pngs.py`
  as its `migrated_test_nodeid`.
- Phase 3 (the real per-script test migrations, step 5 onward) is underway:
  2 of 11 scripts fully migrated and deleted (`verify_roundtrip.py`,
  `verify_write_path.py`, whose entries carry their migrated tests' node
  ids), 9 not started. Each script migration is its own
  session's work, not a batch -- see the corpus-tier runtime note above for
  why. Per-script review tracking (commit hashes, review dates) isn't part
  of the public repo, a deliberate call; this section is the migration as
  a whole.
- `test_legacy_adapter.py` does not collect an entry whose script is
  deleted: its migrated test covers it. Collection stops with an error if
  that entry's `migrated_test_nodeid` names no test, so a deleted script
  cannot leave its check uncovered. `conftest.py`'s `load_verify_module`
  still skips with a named reason for a script it cannot find.
