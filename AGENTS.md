# AGENTS.md

External viewer/editor for Age of Empires 2: Definitive Edition
`.aoe2scenario` files. Start with `README.md` — it covers setup, build/test
commands, and architecture.

## Hard rules

Before changing any code that writes, reads or draws a unit's `rotation`,
`initial_animation_frame`, `unit_const` or `garrisoned_in_id`, or adding a
write path, read `docs/WRITE_RULES.md`: it holds each exception's exact
scope.

- Never write into a subscribed-mods `mods/subscribed/` folder: the game's
  mod manager re-syncs it, so an edit there is silently lost. Every path that writes a scenario
  file (Save, autosave, and the tools that write one directly) and every
  CSV, theme, settings or prefab export refuses an output path with the consecutive parts
  `mods`, `subscribed` (case-insensitive), as written or resolved through
  symlinks (`scenario_io.is_workshop_subscribed()`). A new one must too.
  The game profile itself (Proton `compatdata/` on Linux,
  `Games/Age of Empires 2 DE` on Windows) is writable, but Save and Save As
  there always write `.bak`/`.orig` (`scenario_io.is_in_game_profile()`),
  even with backups switched off, and sidecar autosave puts no slot beside
  a scenario there. Autosave's own `write_scenario(..., backup=False)`
  stays as is. The template tools (`strip_units` and the generators) need
  no backup there: they are developer tools, not part of the app.
- GAIA units' `rotation` field is not an angle for ~65% of GAIA objects — it's a
  tree/doodad graphic-variant index (integer values well outside `[0, 2π)`, e.g.
  7..53). Every write path must pass it through verbatim, never normalize it.
- **Per game (GH #67).** A scenario is edited with its own game's data.
  Each game is a descriptor in `descape/games.py` (Return of Rome claims
  header variant 2 and Age of Empires: Definitive Edition's `.aoescn`, Age
  of Empires the 1.15 format, Age of Kings / The
  Conquerors the 1999 `.scn`/`.scx` formats and the 1.23 band (UserPatch
  `.scx2`, some HD Edition `.scx`), HD Edition its header-2 bands 1.21,
  1.24 and 1.26 (its header-3 files stay AoE2's), AoE2 every other). A file whose game's install is not configured
  is its `stand_in`'s file (`game_dataset.file_game()`). The viewer refuses every edit and
  save of a document shown with another game's data
  (`game_dataset.lock_reason()`, behind
  `ViewerWindow.game_data_lock_reason()`), while the model guards below
  still raise in a batch script. A view-only game's (`writable=False`)
  files are refused whatever data shows them, in the viewer and in
  `scenario_write.check_destination()`, except a pre-DE document: its band's
  edit families (next rule) decide under the 1999 game's own data as under
  its stand-in's (`lock_reason(..., legacy=True)`). Every const set the rules below name is
  the active game's: a generated table through `game_dataset.table_path()`
  (under AoE2, a loaded data mod's, GH #58), a hand-measured set through
  its `games.PerGame` table. The viewer activates the game on open, a
  script through `batch_api.load()`, not a bare
  `scenario_io.load_map_and_units()`. `docs/GAME_DATA.md` has the
  registry, the per-game tables and adding a game.
- **Pre-DE documents save only their band's allowed edit families.** A
  FileHeader-version-2 file (Age of Empires, Rise of Rome, Age of Kings, The
  Conquerors and HD Edition `.scn`/`.scx`, UserPatch `.scx2`,
  `LoadedScenario.source_format.legacy`), and likewise an Age of Empires:
  Definitive Edition `.aoescn` (header 2 or 3, whose bands have no family),
  saves back to its own format only the families `legacy_write.ALLOWED`
  gives its band (terrain, elevation, Messages text, diplomacy stances; a
  band gains one only once its oracle pair opened in that game). Enforced in
  `scenario_write.build_patched()`, which raises `LegacyEditNotAllowed` (a
  `WriteBlockedError`) for any other kind of edit and for a changed tile
  outside the band's corpus-measured terrain ids or elevation;
  `check_destination()` refuses an `.aoe2scenario` name for one and,
  mirrored, a `.scn`/`.scx`/`.scx2` name (and `.aoescn`, for any document
  but AoE:DE's own) for any other document
  (`refuse_legacy_suffix()`; an HD Edition header-3 file, which HD saves as
  `.scx` too, may keep `.scx`), so DE bytes never replace an older game's
  file. The band
  decides under the file's own game's data, the view-only Age of Kings /
  The Conquerors game's included, as under its stand-in's.
  `legacy_write._allow_for_oracle()` is for `tools/legacy_oracle_pairs.py`
  and tests only. `refuse_legacy()` (`LegacyFormatReadOnly`) still raises in
  resize, Convert to Version, `_patch_header_trigger_count()`,
  `tools/strip_units.py` and `tools/gen_blank_template.py` (the fixture
  generators splice only fixed DE donors). Any new writer of a file a user
  names calls it too, unless it writes `build_patched()`'s result as is
  (`write_scenario()`): one that reshapes that result, as resize and Convert
  to Version do, still refuses. Conversion
  (`legacy_convert.convert()`) only reads a legacy document and writes a new
  one built from the DE blank template, and refuses an Age of Empires one
  (`scenario_format.converts()`). `docs/SCENARIO_IO.md` "Older formats" has the detail.
  Likewise a newer version open in compatibility mode is a proxy that only
  `scenario_compat.write_compat()` may write: a new writer calls
  `scenario_write.refuse_compat()` (`docs/WRITE_RULES.md`).
- **The exceptions to "verbatim".** This list is
  exhaustive: every other write path stays verbatim as above, and each
  exception that goes through a model method raises rather than silently
  no-op'ing outside its scope, which is what keeps the rule enforced rather
  than merely documented. Each entry: name, guard, pinning test.
  - *Rotate*: `UnitEditModel.set_rotation()`, ANGLE consts only (the .dat's
    creatable type 70 plus four trebuchets, `descape/unit_rotation.py`);
    `tests/test_unit_model.py`, the whitelist re-measured by
    `tests/test_unit_rotation.py`'s corpus test. A script's
    `editor.rotate()` is a caller, under the same guard.
  - *Region turn's unit images* (GH #197): `region_transform.transform_block()`,
    new units only, the eight D4 elements only, a gate's paired corner
    piece taking `corner_piece()` of its gate's image; `tests/test_region_transform.py`.
  - *Selection transform's in-place unit images* (TASK-256):
    `region_transform.plan_in_place()` plus the four setters' own guards,
    a gate's carried corner piece taking `corner_piece()` of its gate's
    image, a DE bridge piece's frame (TASK-705/722) written by `set_variant()`;
    `tests/test_region_transform.py`.
  - *Map mirroring's unit images*: `mirror_tools.plan_mirror_units()`, new
    units only, no model guard, a gate's paired corner piece taking
    `corner_piece()` of its gate's image, a cliff's frame and const by
    `reorient_cliff()`; `tests/test_mirror_units.py`, `tests/test_cliff_mirror.py`.
  - *Cycle Variant*: `UnitEditModel.set_variant()`, cyclable consts only
    (`descape/unit_variant.py`), never a wall, cliff or gate;
    `tests/test_unit_variant.py`, `tests/test_unit_model.py`. A script's
    `editor.set_variant()` and the Selection transform's DE bridge piece
    frame (`bridge_piece_frames`) are callers, under the same guard. The particle
    waterfalls (896, 1635, 2598) are cyclable, their variants being their
    effect's `ImageAngles` runs; their 4 corpus placements store literal indices.
  - *Wall shapes re-derived from neighbours*:
    `UnitEditModel.set_wall_variant()`, wall-family consts and an index in
    `0..4` only; `tests/test_wall_run.py`.
  - *Cliff drag's join rewrites* (GH #44, GH #247, GH #286):
    `UnitEditModel.set_cliff_frame()`, cliff consts only, a frame inside the
    const's count; frames chosen by `cliff_chain`; `tests/test_wall_run.py`,
    `tests/test_cliff_chain.py`.
  - *Replace* (GH #144, and its recorded macro step, GH #321):
    `UnitEditModel.replace_type()`, by `unit_model.replaced_rotation()`;
    `tests/test_unit_replace_type.py`.
  - *Place Unit's placement rotation* (GH #172, the Unit Brush, GH #170,
    Unit Line / Unit Shape, GH #365, Scatter Units in Region's Random
    facing/variant box, and a script's `editor.add_unit()`):
    `place_rotation.rotation_for()`; `tests/test_place_rotation.py`,
    `tests/test_unit_shape.py`, `tests/test_scatter.py`,
    `tests/test_scripting.py`.
  - *Terrain planting's variant*: `terrain_units.variant_for()`;
    `tests/test_terrain_units.py`.
  - *Convert to .aoe2scenario's unit images* (GH #315):
    `legacy_convert.plan_units()`, new units in a new document only (through
    `UnitEditModel.import_units()`, which refuses a document that had units),
    the rule table only (`unit_rule()`); `tests/test_legacy_convert.py`,
    `tests/test_legacy_convert_oracle.py`.
  - *Copy from an id-mapped document* (TASK-766): `id_map.copy_view()`, a
    mapped block's units only: `rotation` the drawn variant where
    `drawn_variant_overrides()` gives one, `initial_animation_frame` that
    variant for a frame-follows const; raises outside a view-only legacy
    document in another game's id space, None with no map applied;
    `tests/test_mapped_paste.py`.
  - Not an exception: a macro's replay (GH #321, `descape/viewer_macros.py`)
    drives the handlers a hand edit drives, and a call step runs the called
    macro's steps the same way, so each exception above keeps its
    scope. A turned run (`descape/macro_transform.py`) maps a step's
    inputs (points, picks, the ghost's pending state through
    `mirror_tools`, and key counts) and drives the same handlers. A step
    stores the inputs (pick, facing, cliff piece, a unit
    selection as the points of the units it held), never a computed
    rotation, variant, wall index or cliff frame to write back.
- Gates carry no rotation at all: every visible gate const has
  `angle_count == 1`, and a gate's orientation lives in its `unit_const`,
  one const per orientation, so "rotating" a gate means swapping the const
  among its four siblings, which changes the footprint. Top-down Flat's
  `unit_sprites.flat_art()` is draw-only, for gates and walls alike: no
  write path may use it. The building art tables may likewise draw a stone
  gate with its Fortified Wall sibling's image at a later starting age;
  that is draw-only too, and orientation, footprint and `set_unit_const()`
  stay on the placed const. The render draws a wall with at most one
  neighbour as the tower whatever its stored index, and every wall of a
  radian-encoded file by its neighbours (`unit_sprites.wall_drawn_shape()`),
  and a pre-DE file's trees with the variant AoE2:DE's importer gives them
  (`legacy_import.drawn_rotation_overrides()`, off under a game whose art
  holds the stored variants), and an id-mapped file's one-look objects with
  a spread variant (`id_map.drawn_variant_overrides()`) and its terrain
  (`id_map.drawn_terrain_ids()`); those are draw-only too, and no write path
  may use them (an Eyedropper pick is the user's input, `docs/WRITE_RULES.md`),
  except the *Copy from an id-mapped document* exception above.
- **The three exceptions to "a placed unit's `unit_const` never changes".**
  `UnitEditModel.set_unit_const()`,
  `UnitEditModel.replace_type()` and the id map's `apply()`/`restore()` are
  the only code anywhere that may change an
  existing unit's `unit_const`. Each raises outside its scope rather than
  silently no-op'ing, and that guard is what keeps this rule enforced rather
  than merely documented.
  - `replace_type()`: Edit > Find and Replace only (GH #144), and a macro's
    recorded Find and Replace step replayed through the same callbacks (GH
    #321), refusals in `replace_refusal()`; `tests/test_unit_replace_type.py`.
  - `set_unit_const()`: a gate's four orientation siblings, or a
    non-square object's (bridge, chain, longhouse, blocker) or a 1x1
    wooden bridge's own siblings, only (`descape/gate_orientation.py`,
    `descape/object_orientation.py`),
    including a gate's 1x1 corner piece, which a turn carrying it gives its
    gate's orientation (`placement_rules.companion_landing()`),
    re-anchored on the footprint's low corner; `tests/test_unit_model.py`,
    the corner piece's sibling guard `tests/test_placement_rules.py`.
  - *Id map* (TASK-515.08): `id_map.apply()`/`restore()`, an Age of Empires
    1.15 or AoE:DE `.aoescn` document's live consts shown as Return of Rome's by a table and put
    back under other data, a view-only legacy document with an `id_space()`
    only; callers `batch_api._activate()` and
    `viewer_game_root.sync_id_map()` only, through `id_map.sync()`, plus
    the dev-only `tools/gen_aoe1_id_map_review_pack.py`, which never saves;
    `tests/test_id_map.py`. A copy pastes its shown consts through `add()`.
  - Not exceptions: Map mirroring and a pasted region's turn, which `add()`
    new gates and objects, and Map mirroring's new cliffs.
- Walls carry shapes, not facings: a wall graphic's five stored frames
  (`angle_count == 5`) are SHAPES, so `rotation` selects a variant
  (confirmed in-game) and a wall's correct value is a function of its
  neighbours. Real files encode that index as a literal `0..4` or as
  `k*2π/5` radians; both must be read, neither may have an angular
  zero-point offset applied, and `unit_sprites.variant_index()` is the only
  correct reader (`angle_index()` mis-maps 3 and 4). A write path passes it
  through verbatim, with the exceptions above.
- **An existing unit's `garrisoned_in_id` changes only through
  `UnitEditModel.set_garrisoned_in()`** (GH #115), which splices the garrison
  reverse-map and raises outside its structural scope: never inside a
  `fields_only` edit, and when linking, never into itself, into a reference_id
  no live unit has, into a host that is transitively inside the unit (a
  cycle), or for a unit that holds a garrison of its own (no nesting). -1
  unloads and is always allowed. Type and capacity are not model rules: every
  UI path checks them through `garrison.refusal()`, and so does a script's
  `editor.garrison()`, so only a batch script stays unvalidated, as with
  `add()`. Clipboard paste (a region or copied units), `add()` and
  `import_units()` (GH #315) set the field at construction only. An Age of
  Kings file's stored 0 reading as -1 at load is a read, not a change
  (`docs/WRITE_RULES.md`).
- **A new unit's `reference_id` is minted by `UnitEditModel.add()`**, except
  a same-document paste of a Unit Cut, which hands `add(reference_id=)` each
  cut unit's own id; `add()` raises for an id a live unit holds or one at or
  past its mint counter, and the `editor` facade passes none. Convert to
  .aoe2scenario (GH #315) keeps a legacy file's ids through
  `import_units()`, which fills an empty document once and raises for a
  negative, repeated or dangling id;
  `tests/test_unit_model.py`, `tests/test_region_clipboard.py`,
  `tests/test_unit_clipboard_viewer.py`.
- **Code run against the open scenario (a script or an addon command,
  `descape/scripting.py`) changes units only through the `editor` facade.**
  The facade hands out no edit model: each write calls the model methods
  above inside their guards, plus the checks every UI path makes around
  them, and it adds no caller to `set_wall_variant()`, `set_cliff_frame()`,
  `set_unit_const()` or `replace_type()`. `ScriptRun` enforces it rather
  than documenting it: a unit or unit list that differs from what the
  facade left (`ScriptRun.check()` before each facade unit write,
  `unit_findings()` in full on the first one and at the end) fails the run,
  which rolls back whole and
  pushes nothing. A tile may be written directly, since the whole-map diff
  records it, but the run fails the same way if a tile it changed could not
  be saved or would not load (`terrain_findings()`: an unwritable file, an
  id outside 0..255, a layer the file cannot store or equal to its base,
  an elevation out of range or more than 1 from a neighbour). The facade
  has no save: Save keeps the rules above. A new facade write keeps to
  this, and one that needs a scoped exception amends that exception first.
  `tests/test_scripting.py`.
- A unit's `standing_graphic` is not always the thing you draw. For some consts
  it is a DECORATION — an animated flag — whose real body is a delta hanging
  off it, and whose own art covers only the one shape the decoration sits on.
  Resolving "the first graphic with a modern-looking file_name" picks the
  overlay and draws a pennant floating over nothing.
  `tools/gen_unit_graphic_map.py`'s `_BODY_GRAPHIC_OVERRIDES` records the
  confirmed cases.

A new exception adds its one-line entry here and its scope to
`docs/WRITE_RULES.md`.

## User guide

The in-app guide (Help > DEscape Guide) is the Markdown in `descape/help/`,
one topic per file, registered in `help_guide.TOPICS`. A change to a
behaviour the guide describes updates its topic in the same commit, and a
new menu item, mode or tool gets a line in its topic. Guide prose names a
command and where it lives, never its rebindable key (the Keyboard and Mouse
page shows the live keys); `tests/test_help_guide.py` lints the rest.

## Panel layouts

The editor panel, Status Log, Minimap and Trigger Details are docks
(`descape/viewer_toolbar.py`, GH #64): each can float as its own window
(on another monitor too), dock on another edge (the editor panel left or
right only), tab with another dock, or close, and the arrangement is kept
between launches. A UI change must work in the default layout first: a fresh
config, or View > Panels > Reset Layout (editor panel left with Trigger
Details under it, Status Log under the map, Minimap closed). It must not
break the other arrangements either. What usually breaks:

- **Size.** Docked left or right a panel is narrow and tall, under the map
  it is wide and short, floating it is whatever size the user drags. Set
  minimum sizes so the content stays usable everywhere rather than tuning for
  the default geometry. The editor panel's pages sit in a scroll area
  (`descape/panel_scroll.py`), so a column too short for the panel and
  Trigger Details together scrolls the panel instead of overlapping the
  docks. A form that changes shape with the dock's place follows
  `dockLocationChanged`/`topLevelChanged`, as Trigger Details does
  (`_sync_trigger_detail_layout()`).
- **A floating dock is a window of its own.** `isAncestorOf()` from the main
  window stops at it (use `_owns_widget()`), it keeps its own focus widget
  and active window, hiding it moves no focus, so a typed value must commit
  first (`_commit_focus_of()`), and keys go back to the map through
  `_focus_map_view()`.
- **A tabbed or closed dock is not on screen.** Code that needs a panel
  shown re-shows and raises it (`_show_panel_dock()`); work that a hidden
  dock skips runs when it reappears (the Minimap builds on
  `visibilityChanged`), and nothing reads a hidden dock's geometry.
- **The saved layout.** Adding, removing or renaming a dock or toolbar bumps
  `WINDOW_STATE_VERSION`, so an older saved layout is refused whole and falls
  back to the default instead of half-applying. A new dock or toolbar needs an
  `objectName` (`saveState()` skips an unnamed one), a View > Panels entry, a
  place in `_apply_default_layout()`, and a line in the guide's Panels
  section (`descape/help/view-and-filters.md`).
- **Tests.** `tests/test_window_layout.py` pins the default shape and the
  float, re-dock and relaunch round trips. A layout-sensitive change tests the
  default plus the arrangement it is most likely to break (floating, docked
  under the map, or tabbed), on a shown window (`conftest.shown_window()`):
  geometry on an unshown window tests Qt's fallback, not the code.

## Contributing

If you are working on a contribution for a pull request, follow
`CONTRIBUTING.md`. Run `./run_quick_tests.sh` (`run_quick_tests.bat` on Windows)
and report what it printed before calling a change done. The Hard rules above
are not negotiable. A contributed PR leaves `CHANGELOG.md` alone. A
`tests/test_module_size.py` failure means a file outgrew its line ceiling:
follow `CONTRIBUTING.md`'s rule for it rather than just raising the number.

## Changelog

User-visible changes here mean behavior, rendering, the write path, or a new
tool. `CHANGELOG.md` uses `MAJOR.MINOR` versioning (no patch number). A
contributed PR's entry is written by the maintainer at merge.

## Private maintainer repo

If `maintainer/` is present alongside this repo on disk, it has its own
fuller `AGENTS.md` — check it for open-work tracking and deeper context
before starting non-trivial work. If it isn't present, it simply isn't part
of what you're working with.
