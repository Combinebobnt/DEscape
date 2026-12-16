# Write rules: each exception's exact scope

`AGENTS.md`'s Hard rules state every write-path rule and name each exception
to it, with its guard and the test that pins it. This file holds what those
one-line entries leave out: each exception's exact scope, and the corpus
figures behind the rules. Read it before changing any code that writes,
reads or draws a unit's `rotation`, `initial_animation_frame`, `unit_const`
or `garrisoned_in_id`, or adding a write path. A new exception adds its
one-line entry to `AGENTS.md` and its scope here. The `garrisoned_in_id`
rule has no exception scope beyond `AGENTS.md`'s bullet. A macro's replay
(GH #321) is not a write path of its own: it runs each recorded step through
the handler a hand edit uses, from the recorded inputs, and a call step runs
the called macro's steps the same way, so every scope below applies to it
unchanged. A turned or flipped run (Tools > Macro Orientation,
`descape/macro_transform.py`) maps a step's inputs (points, picks, the
ghost's pending state through `mirror_tools`, and key counts) and drives the
same handlers.

## Per game (GH #67)

A scenario is edited with its own game's data. Each game is a descriptor
in `descape/games.py`, and Return of Rome claims header variant 2
(`docs/GAME_DATA.md` has the registry). The viewer refuses every edit and
save of a document shown with another game's data
(`game_dataset.lock_reason()`, behind `ViewerWindow.game_data_lock_reason()`).
That lock is the viewer's; the model guards below still raise in a batch
script. The hand-measured sets below (wall and cliff consts, the GAIA-only
objects) are `games.PerGame` tables, one entry per game. A data
mod (GH #58, File > Data Mod) swaps the AoE2 dataset's tables for ones
derived from its own `.dat` (`game_dataset.set_data_mod()`): the
classifiers below then read the mod's tables, and no write rule changes.
Every const set the rules below name is the active dataset's, so each
exception's scope follows the file being edited only while its game is
active: the viewer activates it on open, a script through
`batch_api.load()` (a bare `scenario_io.load_map_and_units()` does not).
The AoE2 figures below come from the AoE2 corpus. The Return of Rome ones
come from 8 RoR scenarios (100,098 placements, 2026-10-17). The ANGLE,
wall, cliff, gate, Cycle Variant and farm rules (not the exact counts, and
the wall neighbour agreement only to at least 95%) are re-checked by
`tests/test_ror_corpus.py`, run as
`pytest -m corpus tests/test_ror_corpus.py --scenario-dir <RoR folder>
--corpus-full` (it skips where there are no RoR files). The
`_BODY_GRAPHIC_OVERRIDES` consts are pinned against the committed RoR table
by `tests/test_ror_editing.py`:

- ANGLE: the RoR `.dat`'s own type 70 plus the same four trebuchet consts
  (the same objects there, hidden in its editor); 1,697 placements, zero
  counterexamples.
- Walls: 7 walls plus Aqueduct (WALL5 2678 does not exist there); 1,548
  placements, all literal integers with `initial_animation_frame` 0,
  96.9% neighbour agreement.
- Cliffs: 60 cliff consts (no Short Marble 2190-2225); 2,110 placements,
  `rotation` equal to `initial_animation_frame` on each.
- Gates: 20 orientation groups (no Fort gate), 12 visible consts; 12
  placements, all `7.0`, all on their span anchor.
- Object orientation siblings (`descape/object_orientation.py`): 62 consts
  in 8 four-groups and 15 pairs (no longhouse or blockers), against AoE2's 68
  in 8 and 18, derived from each game's tables with no RoR placement
  measured; pinned by `tests/test_object_orientation.py`, not this corpus test.
- Cycle Variant: derived from the RoR table, so Farm 50 and RoR scenery
  are cyclable there though INERT in AoE2; 56,364 placements,
  all literal. A RoR farm stores 0-3 with `initial_animation_frame` 0.
- `_BODY_GRAPHIC_OVERRIDES`: 119 and 788 only (72 is a plain wall there).

The Age of Kings / The Conquerors figures (TASK-430) come from 538 files
(156 Age of Kings with 687,894 placements, 382 The Conquerors with 1,700,927,
2026-11-27), each read twice: with AoE2 (DE) data, as every such file shows
while no 1999 install is set, and with the 1999 game's own data (`aoc`; the
test only reads). The rules (not the counts) are re-checked
by `tests/test_aoc_corpus.py`, run as `AOC_INSTALL_PATH=<install> pytest -m
corpus tests/test_aoc_corpus.py --scenario-dir <folder>` (it skips without
the variable or such files). Its wall ratio applies only to a folder of at
least 10,000 walls, since a small sample (`examples/`, 677) can be one
author's file, and the blank-frame cliff rule is proved by a sweep over every
cliff frame rather than by the frames a corpus happens to place:

- ANGLE: with AoE2 data, 2,226 integer-index counterexamples among The
  Conquerors' 60,169 ANGLE placements; with the 1999 `.dat`'s own type 70,
  2 of 57,823 (const 302, a monk carrying a relic), and none of Age of Kings'
  21,770.
- Trees (`legacy_import.TREE_CONSTS`): all 1,375,135 store an integer
  variant inside their 1999 graphic's frame count (348: 4, 349 and 411: 14,
  350 and 413: 9, 351: 13), where AoE2 data needs `tree_variant()`'s remap.
- Cliffs: all 61,716 store their frame as an integer rotation, inside the
  1999 frame count (with AoE2 data one fell outside DE's).
- Walls: the same with either data. Age of Kings 7,555 literal `0..4`, 24,545
  radians `k*2π/5`, 110 neither; The Conquerors 13,353, 43,384 and 1,597. The
  4-neighbour rule agrees with the stored shape on about 21% (5,325 of 25,580
  and 9,567 of 45,416), so the 1999 data does not explain the disagreement.
  Frame 0 on every Age of Kings wall and on 58,222 of The Conquerors' 58,334.
- What a wall draws with the 1999 art (measured 2026-11-30 on the 200
  distinct files that place a wall: 151 The Conquerors, 27 Age of Kings, 22
  of band 1.23): its neighbour-derived shape, by the rule every view already
  has for a radian-encoded file (`unit_sprites.wall_drawn_shape()`, draw-only),
  and no new rule.
  - The stored index is noise. Walls inside a straight run along x store the
    five indices 3,017 / 2,735 / 2,293 / 2,536 / 2,351 times and along y
    3,001 / 2,792 / 2,312 / 2,323 / 2,312, in Ensemble's own campaign files
    as in the rest (per file, the 8-neighbour table agrees on 16% to 25% of
    walls from the first decile to the ninth). The 1999 game shows those
    campaigns' walls joined, so it does not draw the stored value.
  - All 200 files are radian-encoded by `file_is_radian()` (one non-literal
    wall is enough), none integer-encoded, so none draws a stored index.
  - The 1999 wall art holds the five shapes in AoE2:DE's order: each frame of
    walls 72, 117 and 155 overlaps the same frame of AoE2:DE's wall best
    (0.75 to 0.98 of the joined area, against at most 0.86 for another frame).
- Gates: Age of Kings' 770 all store 0. The Conquerors' 2,970 store 0 (2,770)
  or a real angle inside one turn (200, mostly π/4 and π/2): the 1999 data
  does not change that a gate's orientation is its const. Every graphic and
  drawn piece of its 32 gate consts holds one angle, so a stored angle
  selects nothing and the gate draws by its const.
- Terrains 33 and 34, obsolete in AoE2:DE, are snow land in the 1999 data
  (15,415 and 47,900 tiles in 101 Conquerors files), named from its `.dat`.
- Consts the 1999 `.dat` lacks: 184 distinct, 26,934 placements, all in 39
  WololoKingdoms and Voobly mod files (ids above 865, and 486). They draw as
  the unknown-const mark; with AoE2 data 32 distinct consts are unknown.

Band 1.23 (`scn-up`: UserPatch `.scx2` and some HD Edition `.scx`), which
`aoc` also claims, was measured apart on 85 files (71 `.scx2`, 14 `.scx`,
509,650 placements, 2026-11-27) and is left out of the test above:

- ANGLE: with the 1999 data, 435 of 34,302 store an integer index, every one
  const 302 storing 1, in five scenarios; with AoE2 data none of 29,034.
  Those five are `.scx2` files whose const 302 placements all belong to
  GAIA, storing 0 or 1, and HD Edition's `.dat` names slot 302 `BUSH`: most
  likely scenery from HD-derived data, not monks.
- Trees (349,503), cliffs (21,508) and gates (726, all 0 but three inside
  one turn) as above.
- Walls: 6,469 literal, 19,009 radians, 81 neither, frame 0 on all; the
  4-neighbour rule agrees on 4,147 of 19,205.
- Terrains 33 and 34: 4,499 and 9,333 tiles, snow land as above.
- HD Edition reuses 66 of the 1999 `.dat`'s slots under new names (`OLD-*`
  and placeholder slots: 1 `LEGION`, 119 `WALL4`, 301 `GRSSP`, 302 `BUSH`,
  ...). A separate probe over the folders the HD Edition figures below
  come from (not part of its test) found 27 band-1.23 files placing 5,743
  units in them (3,801 in slot 301), which `aoc` data reads by the 1999
  names.

The HD Edition figures (TASK-431) come from 65 files, 2026-11-27, all read
with HD Edition's own data (`hd`): 28 header-2 files (`scn-hd`: 10 at band
1.21, 8 at 1.24, 10 at 1.26; 71,401 placements), which Auto shows with that
data, and 37 header-3 ones (`hd-aoe2scenario`; 347,115 placements), which
stay AoE2's and take it only by hand. The rules are re-checked by
`tests/test_hd_corpus.py`, run as `HD_INSTALL_PATH=<install> pytest -m corpus
tests/test_hd_corpus.py --scenario-dir <folder>`; it reads the install's own
templates as well as the folder, and skips without the variable or a
header-2 file:

- The 28 header-2 files are all HD Edition's map templates: trees, cliffs,
  mines and scenery, no wall, gate or ANGLE placement. Their trees (42,746)
  and cliffs (1,750) hold the rules below; the rest come from the header-3
  files.
- Every placed const is in the HD Edition `.dat`, under either header.
- ANGLE: none of 11,830 stores an integer index.
- Trees: all 223,030 store an integer variant inside their HD graphic's
  frame count, the header-3 files' 180,284 included.
- Cliffs: all 12,832 are the class-34 consts 264..272 and store their frame.
- Walls: every placed wall is one of the 5-angle class-27 consts (72, 117,
  119, 155, 231, 370, 788 and 1062; 208 is not placed); 4,621 literal,
  14,295 radians, 16 neither, frame 0 on all 18,932. The 4-neighbour rule
  agrees on 3,758 of 17,725, about 21% as in the 1999 files.
- Gates: 676 of 677 store 0, the other an angle inside one turn.

The Age of Empires figures (TASK-515) come from the 64 scenarios of one
install with Rise of Rome (9 loose `.scx`, 55 inside its campaign files;
252,618 placements, 2026-12-02), read with the game's own data (`aoe1`).
Its files are view-only, so these are draw rules. The wall, cliff and
terrain texture ones are re-checked by `tests/test_aoe1_corpus.py`, run as
`pytest -m corpus tests/test_aoe1_corpus.py --aoe1-dir <install>` (it skips
without the option):

- Every placed const is in the `.dat`.
- Walls (72, 117 and 155; 6,383 in 39 files) store a real shape, unlike the
  1999 files': `k*2π/3` radians (233 store 3.0944 or 4.0944, which
  `variant_index()` reads as 1 and 2), and their art holds three frames: 0 a
  run along x, 1 a run along y, 2 the block. A wall between two walls on one
  axis only stores that axis's run on 4,340 of 4,363, a wall with at most
  one neighbour the block on all 944, a corner the block on 1,016 of 1,076.
  So a wall draws its stored index, and no neighbour rule applies. These
  consts hold 3 angles, not 5, so `unit_kind.wall_consts()` lists none of
  them and no wall rule above (the lone-wall draw, `set_wall_variant()`)
  reaches them.
- Cliffs: the class-34 consts 264..273. All 5,540 placed (264..272) store an
  integer frame their SLP really holds; the SLPs fill their unused slots with
  3 x 3 placeholder frames, which no placement stores.
- ANGLE: 872 of 8,582 placements, in 23 files, store an integer 1..7 where
  the rest store radians. Each is read as radians; what the game draws for
  the integers is not measured.
- Buildings hold two or three looks (Town Centre 109 stores 0, 1 or 2: 144,
  12 and 15 placements) and draw the stored one; what picks it in the game
  is not measured.

## The compatibility view's writer (TASK-057)

A scenario saved by a newer game version opens in compatibility mode
(`descape/scenario_compat.py`): its `LoadedScenario` is a proxy of the
newest known version, the file's trusted bytes with a blank template's in
the rest. The proxy is never written: `write_scenario()` and
`build_patched_body()` raise `CompatReadOnly` for it. Terrain and elevation
may be written only when the file's map settings and units both read under
the known structure (`scenario_compat.terrain_writable()`), and then only
through `scenario_compat.write_compat()`, which Save, Save As and autosave
call for such a document. It writes the original file: its own header, its
own body with only each tile's `terrain_id`, elevation and layer patched at
the scanned grid (`scenario_write.patch_tiles()`, the same packer as the
normal writer), and its trailing bytes, everything else verbatim; with no
tile changed it writes the original bytes unchanged. The tile's field
layout is the known structure's, not checked against the file: a newer
version that reordered a tile's fields at the same size would pass the scan
and take the bytes at the wrong offsets, so a version whose tile struct
changed needs its own structure before it is writable. It runs
`write_scenario()`'s destination guards (`check_destination()`) and its
backup and no-op rules (`_write_file_bytes()`). It is not an exception to
"verbatim": no unit field is written, and Trees and Eye candy plant nothing
there. `tests/test_scenario_compat_write.py`, `tests/test_viewer_compat.py`.

## Pre-DE documents saved back (TASK-520)

A FileHeader-version-2 file (Age of Kings, The Conquerors, HD Edition
`.scn`/`.scx`, UserPatch `.scx2`) saves back to its own format through
`scenario_write.build_patched()`, the normal splicing writer, which asks
`legacy_write.refusal()` about every pending edit before a byte is written:
the model edits up front, then the terrain block's changed tiles once every
patch has run. Only the four families (terrain, elevation, Messages text,
diplomacy stances) can pass, each only once its band's `ALLOWED` entry holds
it; units, every other option, allied victory, Messages string-table ids and
triggers always raise `LegacyEditNotAllowed`. So no unit field is ever
written to such a file and it is not an exception to "verbatim". A changed
tile whose terrain id is outside the band's `LEGAL_TERRAIN` or whose
elevation is above `BAND_MAX_ELEVATION` is refused too. A header splice
rewrites `header_length`; an untouched Messages field writes its stored
bytes. `check_destination()` refuses an `.aoe2scenario` name for such a
document, and the mirror image, a `.scn`/`.scx`/`.scx2` name (any case)
for every other document (`refuse_legacy_suffix()`), so no writer that runs
it (Save, Save As, autosave, `batch_api.save()`, Convert to
.aoe2scenario's Save As, `scenario_compat.write_compat()`) puts DE bytes
over an older game's original. An HD Edition header-3 file
(`scenario_format.HD_DE`), which HD saves as `.scx` as well
as `.aoe2scenario`, may still save as `.scx`, never `.scn` or `.scx2`. An
AoE2:DE file that was only renamed to `.scx` is refused on plain Save too
(nothing tells its DE bytes apart from a script's DE bytes aimed at an
older original): it saves through Save As as `.aoe2scenario`. An `.aoescn`
name (Age of Empires: Definitive Edition) is refused for every document
but that game's own and a 1997-layout file already named `.aoescn`, and
`check_destination()` refuses an AoE:DE document under any name, an
unedited copy included: its bands have no `ALLOWED` family, so nothing is
ever written from one. Save As adds the document's own
suffix (`.aoe2scenario`, or a pre-DE file's band suffix) to a typed name
with no scenario suffix, asking before that replaces an existing file.
The fixture generators under `tools/` write fixed DE donors to the names
they are given and do not run this check. `legacy_write._allow_for_oracle()` widens one band for
`tools/legacy_oracle_pairs.py` and tests only. Writers that never write a
legacy file call `refuse_legacy()` instead (resize, Convert to Version,
`_patch_header_trigger_count()`, `strip_units`, `gen_blank_template`).
A script run (`scripting.ScriptRun`) refuses a unit write on such a
document up front and fails on a tile its band would not save
(`legacy_write.tile_findings()`). `tests/test_legacy_write.py`,
`tests/test_legacy_format.py`, `tests/test_legacy_corpus.py`.

An Age of Empires (1997) / Rise of Rome file (data version 1.15) stores no
`initial_animation_frame` or `garrisoned_in_id`: its units read as 0 and -1
(`scenario_format.absent_unit_fields()`, defaulted in the fast unit codec,
never in the library). Its band has no `ALLOWED` family and
`scenario_format.converts()` refuses it, so no write path ever encodes one
of its units. `tests/test_aoe1_format.py`. Shown with Return of Rome's data,
its live consts follow an id map (the third `unit_const` exception, below).
An Age of Empires: Definitive Edition `.aoescn` file (band 3.13) lacks the
same two fields and is held the same way: no `ALLOWED` family, no
conversion, and the same id map under Return of Rome's data.
`tests/test_aoede_format.py`.

An Age of Kings file (data version 1.20) stores `garrisoned_in_id` 0, not
-1, for a unit with no host. That 0 reads as -1 at load, on the live units
only (`scenario_format.no_host_value()`, `scenario_io._read_no_host()`), so
every reader sees the one encoding. The stored bytes stay verbatim: the band
has no units family in `ALLOWED`, so no write path encodes one of its units
back into a 1.20 file (Convert to .aoe2scenario writes the -1, DE's own "no
host"), and `tests/test_legacy_write.py` fails if one is added before the
-1 -> 0 encode. This is a read, not a change of an existing unit's field.
For such a file a live unit's `garrisoned_in_id` and its raw span differ, so
a check that encodes live units against the spans must expect it.

## The exceptions to "verbatim"

Every write path not listed here passes a unit's `rotation` through
verbatim (`AGENTS.md`'s GAIA rule). The exceptions, in `AGENTS.md`'s order:

- *Rotate*, via `UnitEditModel.set_rotation()`, only on ANGLE consts.
  `descape/unit_rotation.py` classifies each `unit_const` as ANGLE, VARIANT
  or INERT. The ANGLE whitelist is the .dat's own `unit.type == 70`
  (creatable), which has zero counterexamples across 5808 corpus placements,
  plus four hand-verified trebuchet consts; it is re-measured by a
  corpus-marked test, not trusted. The Rotate actions and the Rotation
  field also step cyclable members (trees, scenery) through their variants,
  but only via `UnitEditModel.set_variant()`, i.e. the *Cycle Variant*
  exception below with its scope unchanged; `set_rotation()` stays
  ANGLE-only. Move is a caller too (GH #280): a Rotate input during a live
  drag only adds steps to a pending turn (`descape/move_turn.py`, the same
  per-const rules), and the release writes it through these same setters,
  in the move's one undo record. Esc, a refused drop and a garrison drop
  write nothing, and a turn that nets a whole cycle for a const leaves its
  stored value verbatim. A wheel row set to Rotate preview or selection,
  or to Brush size, rotate preview or selection (GH #356), is a
  caller as well: with a Units-mode selection and nothing ahead of it, a
  notch runs the Rotate actions' own `ViewerWindow.on_unit_rotate()`, the
  same setters and guards, never a committed region in place. On a just-pasted region (GH #197) the Rotate
  actions edit no unit at all: they go through the *Region turn* exception below. On a
  committed Select region with no paste armed (TASK-256) they go through
  the *Selection transform* exception below instead. A script's
  `editor.rotate()` (`descape/scripting.py`) is a caller too: it refuses a
  non-finite facing, snaps the facing to the const's own frame grid, and
  leaves a non-ANGLE const to `set_rotation()`'s raise.
- *Region turn's unit images* (GH #197: Rotate, Edit > Flip Selection
  and, since GH #245, a wheel bound to Rotate preview, or to Brush size or
  rotate preview where no brush applies, and since GH #356 their "or
  selection" forms where no Units-mode selection exists, and the Select
  tool's rotate knob (TASK-255), on a just-pasted region,
  all through `ViewerWindow.on_region_transform()`), via
  `region_transform.transform_block()`.
  Scope: only a block being re-pasted in place of the paste it undoes,
  every unit a NEW one `UnitEditModel.add()`ed, and only the eight D4
  elements. The per-const rules are mirroring's (the *Map mirroring* bullet
  below) because it
  calls the same functions through `mirror_tools.unit_image()`: an ANGLE
  facing through `facing_image()`, a wall's shape index through
  `wall_index_image()` in an integer-encoded file only, a gate's
  orientation through `reorient_gate_const()`, a bridge's, chain's,
  longhouse's or blocker's through `reorient_object_const()`, a DE bridge
  piece's frame through `reorient_piece_frame()` (TASK-705, the *Map
  mirroring* bullet), and every other rotation,
  VARIANT and INERT alike, copied verbatim. A gate's corner piece paired
  with its gate in the block (`placement_rules.corner_pairs()`, same player,
  TASK-589) takes `gate_orientation.corner_piece()` of the gate's image at
  its own exact image point. `add()` is unvalidated, so the
  guard is `transform_block()`, pinned by `tests/test_region_transform.py`.
  After the re-paste each pasted wall takes its neighbour-derived shape
  (the *Wall shapes re-derived from neighbours* bullet's paste clause), so
  the image index survives where it agrees with the new neighbours.
- *Selection transform's in-place unit images* (TASK-256: Edit > Flip
  Selection and Rotate Selection's Rotate Group pair on a Units-mode
  selection, and Flip, Rotate Group and the Rotate actions on a committed
  Select region, and the Select tool's rotate knob (TASK-255) on either,
  all through `ViewerWindow.on_selection_transform()`,
  `_transform_region()` or the lift's `_lift_step()`, and since TASK-448 a
  drag of the committed region, `on_region_move()` to `_move_region()`,
  which re-applies a turned lift's rotation writes), planned by
  `region_transform.plan_in_place()`.
  Scope: existing units only (the selection plus what it holds, or the
  units Copy Region would capture plus what they hold, plus each gate's
  corner pieces wherever their anchor tile is), edited in place
  so each keeps its `reference_id`, list slot, owner and every other
  field, and only the eight D4 elements composed with a whole-tile move
  (TASK-448; a move itself writes no facing and no const). Every value comes from the same
  functions as Map mirroring and the region turn (`mirror_tools.unit_image()`):
  an ANGLE facing through `facing_image()`, written by `set_rotation()`;
  a wall's shape index through `wall_index_image()`, in an
  integer-encoded file only and only when the element changes it,
  written by `set_wall_variant()`; a gate's orientation through
  `reorient_gate_const()`, and an orientation-sibling object's through
  `reorient_object_const()`, written by `set_unit_const()`; a gate's
  carried 1x1 corner piece (TASK-532) at its own image point, an end tile
  of its gate's image, as `gate_orientation.corner_piece()` of the gate's
  image const (`unit_images()`' `gate` index), written by
  `set_unit_const()`; a DE bridge piece's frame through
  `reorient_piece_frame()` (TASK-705), only when it changes, written by
  `set_variant()` after the piece's `set_unit_const()` (a square piece's
  const never changes, so `set_variant()` alone, TASK-722); and every other
  rotation (cliffs, VARIANT, INERT) left verbatim, with no write at all.
  Guards: the four setters' own, plus `plan_in_place()` pinned by
  `tests/test_region_transform.py`. Allowed for its own reason, not the
  *Wall shapes re-derived from neighbours* bullet's: the permuted value is the
  element's image of a shape or facing the game already accepted, the
  same reason Mirror Map and the region turn may write it, except that a
  step with a non-zero offset re-derives carried walls' and their
  neighbours' shapes by that bullet's move clause, which overrides the image. Each step
  re-plans from the first state with the element and offset composed
  since, so a run of flips, turns and moves cannot drift.
- *Map mirroring's unit images*, via `mirror_tools.plan_mirror_units()`.
  This one transforms nothing in place: it derives a NEW unit's rotation
  from its source's and `UnitEditModel.add()`s it, so there is no model
  guard here, only the plan's own rule. A wall's stored shape index (0 a
  run along x, 1 along y, 3 and 4 the two diagonal runs) goes through
  `mirror_tools.wall_index_image()`, which derives each D4 element's
  permutation from `unit_sprites.wall_variant_from_neighbours8()`: 0 and 1
  swap under the four axis-swapping elements (`r`, `r3`, `d`, `a`), 3 and 4
  swap under `r`, `r3`, `mx` and `my`, and 2 never changes. That happens
  only in a file that encodes the index as a literal integer (a
  radian-encoded file carries no shape information there, measured). A
  real facing angle, only on the consts `unit_rotation.rotation_is_angle()`
  calls ANGLE (the predicate Rotate uses, never the player id), maps through
  `mirror_tools.facing_image()`, whose 2x2 matrix is `TRANSFORMS`' own
  linear part, so the facing cannot drift from the positions. A gate's
  image takes its orientation sibling through `reorient_gate_const()`; a
  corner piece paired with it (`placement_rules.corner_pairs()` over its
  owner list, TASK-589) takes its gate's class rather than its own anchor
  tile's, gets an image exactly where its gate gets one, as
  `gate_orientation.corner_piece()` of the gate image's const, and is never
  judged by the straddle or landing checks on its own (its exact D4 image
  lands on the gate image's end tile only while the gate sits on its span
  grid, as every corpus gate does). A
  bridge's image (the 1x1 wooden pieces included, TASK-706), chain's,
  longhouse's or blocker's takes its sibling through
  `reorient_object_const()` (`descape/object_orientation.py`, TASK-329): the
  other axis's sibling under an axis-swapping element, and for a classic,
  Asian, European or 1x1 wooden bridge's top or bottom piece the end the element's
  image of its run points to, so a turn or flip that reverses the run swaps
  top and bottom (and broken top and broken bottom) on an unchanged span.
  A DE bridge piece (`s_bridge_piece_*` with a (1, 2) or (2, 1) span,
  TASK-705) takes its other-axis sibling the same way, and its rotation
  frame through `mirror_tools.reorient_piece_frame()`: an end frame (which
  side the rest of the bridge is on) becomes the image const's end frame
  whose inward vector is the element's image of its own, a middle or
  broken frame the image const's frame of the same kind, by the measured
  table in `descape/bridge_piece_frames.py`, only while the dataset's art
  matches that table (`covers()`); a broken frame's damage side does not
  turn. It is written as a literal integer, and the stored value stays
  verbatim when neither frame nor const changes. The square DE pieces
  (TASK-722: the 1x1 ends, rails, middles, the cd broken 1x1 and the 2x2
  cracked pieces) keep their const and turn only their frame, by the same
  table: an end by its inward vector, a rail by its edge's outward vector
  (nearest image, as an end), a middle or cracked frame by its kind on the
  other axis iff `swaps_axes()`, the cd middle's two plain decks verbatim.
  The ab broken 1x1 and the cd rails have no row and keep their frame.
  The mole and the 2x2 wooden bridges (no `b` art) keep their const and
  are reported as kept. A cliff (TASK-045; AoE2:DE keeps a written cliff
  frame) takes its footprint-true shape image through
  `mirror_tools.reorient_cliff()` (`descape/cliff_mirror.py`): its arms go
  through the element's linear part and its nominal footprint is transposed
  under an axis swap, so its blocked tiles mirror exactly and each leg keeps
  its tall or thin type. The frame is written to `rotation` and
  `initial_animation_frame` together, as a literal integer, and the const
  is the same family's piece whose real span is the image footprint and
  whose suffix the shape table gives that frame. Only under a D4 element
  (an angular mode's `r2` and `a` included): every other angular element
  copies a cliff verbatim, as before. Where there is no image the cliff is
  copied unchanged and listed in `cliffs_unmapped`: the eight corner frames
  under `mx`, `my`, `r` and `r3`, a frame outside the table, Short Marble
  Cliff 1 under an axis swap, an image frame the family lacks, and
  Limestone's caps 16, 19, 21 and 22 (their own screen flips did not
  match). Ranking wins over Sand's two sub-groups (CLF01..08 and the full
  family share one graphic). A pasted region's turn and a selection's still copy every cliff
  verbatim. Every other
  rotation, VARIANT and INERT alike, is copied verbatim; a longhouse's
  index is a roof style its two orientations share.
  The angular modes (3-way, 6-way rotational, 6-way reflective: tile-space
  rotations by multiples of 60 degrees, not D4 elements) extend this with
  three accepted approximations, each derived from the element's own
  linear action rather than hand-typed. A building keeps its const's
  axis-aligned span: its footprint centre is rotated and the same span is
  re-anchored around it on whole tiles, since AoE2 has no rotated
  footprint. Two building images may therefore overlap each other
  (abutting farms, a farm beside a Town Center): the plan checks an image
  against source and kept units only, never against the other images, and
  that overlap is accepted, not repaired. A gate's image takes the
  orientation sibling nearest the
  rotated run direction (always 15 degrees off, never a tie), still via
  `reorient_gate_const()`. An orientation-sibling object takes the other axis by the
  wall rule's nearest axis below, and a bridge end the end whose run
  direction is nearer its rotated one (never a tie, since the axis choice
  rules out a perpendicular image), still via `reorient_object_const()`,
  and a DE piece's end frame the end whose inward vector is nearest the
  rotated one (never a tie, likewise). A paired gate corner piece lands
  on the gate image's end tile nearer its own rotated point, at its own
  sub-tile offset.
  A wall's axis-run index (0 or 1) swaps when the
  element carries the x axis nearer the y axis (60 and 120 degrees and `a`
  do, 180 degrees and the other two reflections do not), under the same
  integer-encoded-file rule; the diagonal runs 3 and 4 stay verbatim in
  the angular modes. A facing angle rotates through
  `facing_image()` with the angular element's own matrix.
- *Cycle Variant*, via `UnitEditModel.set_variant()`, only on consts
  `descape/unit_variant.py` calls cyclable: VARIANT, at least two real
  variants, and not a wall, cliff or gate. Those three are excluded by const
  set (never by `unit.class_`, which would also drop Mole)
  because a wall's or cliff's index has to agree with its neighbours and a
  gate's orientation lives in its const. The game re-derives a wall's index
  from its neighbours, so a written value would be overridden; it keeps a
  written cliff frame as it is (checked in-game: a deliberately wrong frame
  survived the AoE2:DE editor's open and save), so a cycled cliff would
  stay wrong there too. It always writes a literal integer index: every
  corpus placement on a cyclable const stores one, never the radian form
  (one const outside the corpus breaks this, see *What the game rewrites on
  save* below). Under AoE2 it writes the same index to
  `initial_animation_frame` on a .dat type 10 const
  (`unit_variant.frame_follows_variant()`): every type 10 corpus placement
  stores frame equal to rotation, and the 1.59 editor's save sets it so. Every
  other const keeps its stored frame: type 80 stores 0, and types 20 and 30
  store frames unrelated to the variant. The rule is not measured for Return
  of Rome (no editor save, and its corpus was not checked for it), so there
  `set_variant()` and placement keep the stored frame.
  The particle waterfalls (896, 1635, 2598, GH #330) are cyclable by this
  same rule: their variants are their effect's `ImageAngles` runs (3, 3 and
  2), written as literal indices, and a stored literal at or past the run
  count wraps when drawn (an SWFALL at `2` draws run 0). What the game draws
  for that value is unchecked.
  Its callers are Cycle Variant, the Rotate actions, the Rotation field,
  Move's pending turn (GH #280) and the wheel's selected-units choices (GH
  #356), the last two per the *Rotate* bullet above, the *Selection
  transform* bullet's DE bridge piece frame (TASK-705), and a script's
  `editor.set_variant()`, which takes only an `int` inside the const's
  variant count and writes it as its literal float.
- *Wall shapes re-derived from neighbours*: Place Unit's wall-run
  junction rewrites, its rewrites of the walls
  beside a gate it places (GH #159, which also removes the walls under the
  gate's footprint), a gate move's rewrites of the walls beside its old
  and new site when "Moving a gate updates walls" is ticked (GH #194, which
  also removes the walls under the new footprint and fills the line the
  gate left with new walls, `add_many()`ed with the same neighbour-derived
  literal integer index and frame 0; the gate itself only changes
  position, unless a turn pending on the drop (GH #280) also swaps its
  const, when its old tiles are its stored footprint and its new tiles
  the turned one), and a move's rewrites (GH #266: a wall carried onto another
  tile by a drag, group drag, arrow nudge, the Inspector's X or Y,
  Scatter's move mode or a moved Select region (TASK-448, `_move_region()`,
  through `scenario_move_plan()` with no gate swap) takes the shape its new neighbours give it, and a
  wall that stays takes the one its neighbours give it when a tile beside
  it starts or stops holding a connector because a wall moved; a gate's
  own move reshapes walls only under the GH #194 option), and the rewrites
  of the walls beside a gate whose orientation cycle (Rotate, the Rotation
  field) or Replace into a gate const gives it a new footprint (GH #339,
  always on: the walls under the new footprint are removed first, except
  a referenced wall or a Replace row the pre-flight refused, and the tiles
  it leaves are not filled), and a removal's rewrites of the walls left
  beside a removed wall or gate (GH #340: Delete, Cut Units, Find's Delete
  and the Eraser brush; only the walls beside a tile no other wall or gate
  still covers), and Find and Replace's rewrites of the walls beside a tile
  it turns into or out of a wall or gate (the gate target is the GH #339
  clause above), where a unit replaced into a wall from anything else takes
  the shape its new neighbours give it, and a paste's rewrites (Paste Units
  and Paste Region, and the move and turn of a just-pasted region: each
  pasted wall takes the shape its new neighbours give it, and the walls
  beside a tile a pasted wall or gate newly covers re-derive). A wall a
  move, a gate move, a gate's new footprint, a removal, a Replace or a
  paste leaves with no neighbour takes the tower index 2, which all
  24 isolated walls in the integer-encoded corpus store and AoE2:DE draws
  for a lone wall. All of these go via
  `UnitEditModel.set_wall_variant()`, only on the wall-family consts (9 in
  AoE2, 8 in Return of Rome)
  `unit_sprites.rotation_variant_eligible()` accepts (`angle_count == 5`)
  and only for an index in `0..4`. Those are the walls plus Aqueduct
  (231): 8 walls in AoE2, 7 in Return of Rome. The user decided on
  2026-09-26 (GH #110) to treat Aqueduct as a full wall: same 1x1
  footprint and five stored shapes. No AoE2 corpus file has a
  wall beside an Aqueduct, so that junction rests on the decision, not a
  measurement. Allowed for the same reason the bullet
  above forbids *cycling* a wall: the game re-derives a wall's index from
  its neighbours, so writing the value derived from those same neighbours
  converges with the game rather than diverging from it, where an
  author-picked one would just be overwritten. The index is always the
  literal integer, never the radian re-encoding, and
  `initial_animation_frame` is not touched (it is 0 on all 8193 corpus wall
  placements, and on all 1,548 Return of Rome ones). Gates are outside
  the scope and stay there: they have `angle_count == 1` and their
  orientation lives in the const. `set_wall_variant()` has one other
  caller, the *Selection transform* bullet above, under that bullet's own
  rationale; the guard here is the same for both.
- *Cliff drag's join rewrites* (GH #44), via
  `UnitEditModel.set_cliff_frame()`, which raises outside its guard. The
  guard: only the cliff consts (`unit_sprites.cliff_consts()`; 96 in AoE2,
  60 in Return of Rome), always
  the literal integer, a frame inside the const's own frame count (and
  never 24, which no family has), with `rotation` and
  `initial_animation_frame` written together (they are equal on every
  corpus cliff); the const and `x`/`y` are never touched. The trigger:
  only a Cliff tool stroke (a drag, or a click, which is a one-tile
  stroke), only an existing end cap or lone piece (at most one cardinal
  neighbour) that gains exactly one cardinal neighbour from that stroke,
  only when the new piece is shaped for that side with a leg of the same
  type (tall or thin), and only the frame the measured shape table gives
  for its new neighbours at its own size
  (`cliff_connectivity.rewrite_frames()`, read by
  `cliff_chain.ChainStroke.rewrites()`), or, where the family lacks that
  frame, the row's next frame it has, alone (user decision 2026-10-19).
  Where that join would need a
  different-size piece the old cliff is left alone. The erase trigger
  (GH #247, GH #286): only a Cliff tool right-button stroke, an Eraser
  stroke with its Cliffs target ticked, or a Delete, Cut Units or Find
  and Replace Delete that removes a cliff; only a surviving cliff that
  was joined to a cliff that stroke or Delete removed and is left joined
  to exactly one and touching no other surviving cliff (a junction's
  centre is left as it is), "joined" meaning a shared edge with legs of the same
  type where each piece's stored frame is shaped for that side
  (`cliff_chain.shaped_arms()`), and only the frame
  `cliff_connectivity.rewrite_frames()` gives that one arm at its own
  size (`cliff_chain.erase_rewrites()`, through
  `erase_rewrites_for_units()`), hidden survivors included. Else it is
  left alone, and for a stroke none is rewritten if the map's units
  changed during its drag. Allowed because the value is derived from the
  neighbours the piece now has, where an author-picked one is not. Unlike
  a wall's, it does not converge with a game re-derivation: AoE2:DE keeps
  a written cliff frame as it is (checked in-game), so this rewrite is what
  joins the run there.
- *Replace* (Edit > Find and Replace, GH #144, and its recorded macro step,
  GH #321), via
  `UnitEditModel.replace_type()`, which changes a unit's const (see the
  const exceptions below) and so must decide what its `rotation` and
  `initial_animation_frame` mean under the new const. The two move together
  (they are always equal in the corpus for cliffs and for .dat type 10
  objects such as trees and eye candy, not for other cyclable consts), by
  `unit_model.replaced_rotation()`: verbatim when both consts are ANGLE,
  both are walls (the `rotation_variant_eligible()` consts; the game
  re-derives the index from neighbours), or both are INERT (which keeps the
  `7.0` sentinel); verbatim for two cyclable consts when the old variant
  index exists in the new const (the frame becoming that index when the new
  const is a type 10 one under AoE2, as *Cycle Variant* writes it), else
  `0.0`/`0`; `0.0`/`0` for every other
  pairing (a unit that becomes a wall then takes its neighbour-derived
  shape, and a wall kept a wall re-derives when a tile beside it changes,
  both by the wall bullet above; `replace_type()` itself stays as stated)
  and for any target gate.
- *Place Unit's placement rotation* (GH #172: the hover ghost turned by
  the wheel's rotate binding, Ctrl+wheel by default, or the Rotate actions
  before a click, set by the Eyedropper's Units-mode pick,
  `ViewerWindow.pick_unit_value()`, or turned with a macro run's pick,
  `facing_image()` / `reorient_piece_frame()` through
  `macro_transform.Turn.turn_pick()`). The value a new unit
  is `add()`ed with, and the ghost drawn with, comes only from
  `place_rotation.rotation_for()`, and the owner never changes it. An ANGLE
  const gets a facing on its own frame grid, GAIA's included (GH #217: the
  game draws a GAIA creatable's facing). A cyclable const gets a literal
  integer variant index, inside the *Cycle Variant* scope above, and its
  `initial_animation_frame` comes only from `place_rotation.frame_for()`: the
  same index on a type 10 const under AoE2, as *Cycle Variant* writes it, else
  `add()`'s 0. A gate's
  orientation is a different catalog const, picked before the click, so
  this is a new unit and not a `set_unit_const()` case, the same as
  mirroring. Everything else (walls, cliffs, INERT) keeps `add()`'s `0.0`.
  The Unit Brush (GH #170) writes `rotation_for()`'s value too: of the
  pending state with Random facing/variant unticked, else of a state
  `place_rotation.random_rotation()` rolls per unit (a facing on the
  const's own grid for ANGLE, a variant index for a cyclable const, which
  stays inside the *Cycle Variant* scope; nothing for any other const). It
  refuses walls, gates and cliffs outright. The pending state is the same
  one, and is also turned over the brush's own hover ghost (GH #355).
  Unit Line and Unit Shape (GH #365) write it the same way, through the
  brush's own tail (`unit_brush.place_candidate()`, driven by
  `unit_shape.place_cells()`), with the pending state and the Random tick
  latched at the drag's press. A wall pick there is not a placement
  rotation case: it goes through `wall_run.plan_wall_run()` like Place
  Unit's run, and gates and cliffs are refused before the drag starts.
  `add()` itself stays unvalidated, as with mirroring and paste: the guard
  is `rotation_for()`, pinned by `tests/test_place_rotation.py` and, for
  the shape tools, `tests/test_unit_shape.py`. A script's
  `editor.add_unit()` takes its rotation from `rotation_for()` too, from a
  state built of its `facing` or `variant` argument (each refused on a
  const of the other kind), and sends a GAIA-only object to GAIA as Place
  Unit does; `tests/test_scripting.py`. Edit > Scatter Units in Region's
  Random facing/variant box (TASK-510,
  `scatter.plan_scatter_units(random_rotation=True)`, which
  `scatter_units()` forwards) writes `random_rotation()`'s value per copy
  too, inside the same ANGLE and *Cycle Variant* scopes, and nothing but
  `0.0` for any other const; a rolled type 10 variant's frame takes
  `frame_for()`'s value too. `add_many()` is unvalidated, so the guard is
  `random_rotation()`, pinned by `tests/test_place_rotation.py` and
  `tests/test_scatter.py`. With Place Unit's own Random facing/variant
  ticked (TASK-367), the pending state is `place_rotation.roll()`ed for the
  picked const after each placement and on each new pick, and the ghost
  and the click still read it through `rotation_for()`, inside the same
  ANGLE and *Cycle Variant* scopes (`roll()` gives every other const the
  empty state, so `0.0`); `random_rotation()` is `rotation_for()` of the
  same `roll()`. The Unit Brush and Unit Line / Unit Shape read the state
  unrolled; `tests/test_place_rotation.py`, `tests/test_place_preview.py`.
- *Terrain planting's variant* (the Terrain tool's Trees and Eye candy,
  and File > New Map…'s, which `scenario_new` and
  `tools/gen_blank_maps.py` also reach): each new GAIA unit is
  `add_many()`ed with `terrain_units.variant_for()`'s rolled index, the
  literal integer in both `rotation` and `initial_animation_frame`;
  `add_many()` is unvalidated, so the guard is `variant_for()`'s own
  `randrange(angle_count_for())`, a range equal to the const's
  `unit_variant.variant_count_for()` on every const either game plants
  (39 on 2026-10-29). That equality is re-measured per game by
  `tests/test_terrain_units.py`, not trusted.
- *Convert to .aoe2scenario's unit images* (GH #315): a pre-DE document's
  units, imported once into a new document built from the DE blank
  (`UnitEditModel.import_units()`, which keeps their `reference_id`s and
  refuses a document that had units). `legacy_convert.unit_rule()` picks a
  rule per const, measured on AoE2:DE's own import of two AoC files: trees
  (`legacy_import.TREE_CONSTS`) `3v` to `3v+2` at random, frame equal;
  walls their neighbour shape (`wall_variant_from_neighbours8()`, the tower
  for none), stored as a literal index; fish one random frame in both
  fields; `.dat` type-80 buildings rotation 0 and a random frame of their
  graphic, gates keeping their rotation. Every other const passes through
  verbatim. `tests/test_legacy_convert.py`,
  `tests/test_legacy_convert_oracle.py`.
- *Copy from an id-mapped document* (TASK-766): a region or units copied
  from an Age of Empires 1.15 or `.aoescn` document while an id map shows it
  (`id_map.copy_view()`, passed to `region_clipboard.copy_region()` and
  `copy_units()`). A unit the map spreads (`drawn_variant_overrides()`, its
  stored rotation 0) copies its drawn variant as `rotation`, and as
  `initial_animation_frame` too where the const's frame follows its variant
  (`unit_variant.frame_follows_variant()`; no corpus const does). Every
  other rotation copies verbatim, a variant past the const's count included.
  `copy_view()` raises outside a view-only legacy document in another game's
  id space and is None with no map applied. Beside it, and not a `rotation`
  write: the block's tiles take the table's `terrains` rows, a unit whose
  stored id has no row is left out, a stored status 7 copies as 2 (AoE2:DE's
  own files store 7 on no tree or decor), and every wall the block pastes
  re-derives (Walls, below). `tests/test_mapped_paste.py`.

## Gates

Gates carry no rotation at all: all 24 visible gate consts (6 families × 4
orientations; Return of Rome: 12, 3 families × 4, and its 12 placements
are all `7.0`) have `angle_count == 1`, so there is no second frame for a
rotation to select, and across 300 corpus gate placements the field is only
ever `0.0` or the junk sentinel `7.0`. A gate's orientation lives in its
`unit_const`. The graphic file names are `..._ne_closed_x1` / `_se_` / `_e_`
/ `_n_`, one const per orientation (stone: 64/88/659/667). "Rotating" a gate
therefore means swapping the const among its four siblings, which changes the
footprint. Top-down Flat (GH #151) draws a gate with its next orientation
sibling's art through `unit_sprites.flat_art()`, inside the placed const's
own footprint; that is draw-only, and no write path may use it. The building
art tables may likewise draw a stone gate with its Fortified Wall sibling's
image at a later starting age (`unit_sprites.resolve_entry()`); that is
draw-only too, and orientation, footprint and `set_unit_const()` stay on the
placed const.

## Walls

The same is true of walls, for a different reason, and it is confirmed
in-game: a wall graphic's five stored frames are SHAPES (two diagonal runs, a
tower, a flatter run, a narrow column), not five facings, so `rotation`
selects a variant. A wall cannot be rotated into a tower. Real files encode
that index two ways for the same graphic — a literal `0..4`, or the same
index as `k*2π/5` radians — so both must be read, and neither may have an
angular zero-point offset applied. `unit_sprites.variant_index()` is the only
correct reader; `angle_index()` mis-maps 3 and 4. A write path must pass the
field through verbatim here too, with the exceptions listed above:
`UnitEditModel.set_wall_variant()`, which writes the value derived from
the same neighbours the game would read (or, for a wall a move, a
removal, a Replace or a paste leaves with none, the tower index 2); *Replace*
(`UnitEditModel.replace_type()`, by `unit_model.replaced_rotation()`),
which keeps a wall's index verbatim when the new const is also a wall and
writes `0.0` when a non-wall becomes a wall; the viewer then writes that
wall's neighbour-derived shape through `set_wall_variant()`; and the new wall images of
Map mirroring and a *Region turn* (GH #197), whose index goes through
`mirror_tools.wall_index_image()`, the element's permutation of that same
neighbour table, in an integer-encoded file only; and Convert to
.aoe2scenario (GH #315), whose new walls take the shape
`legacy_convert.wall_shapes()` derives from the converted wall connectors
(the tower when they give none), as AoE2:DE's import re-derives it. A wall's correct stored value is also a
function of its neighbours (98.9%/99.1% agreement between neighbour mask and
stored index across the corpus), so rotating one would write a value the game
re-derives. Walls are VARIANT, and Rotate skips them in a unit selection; a
Region turn re-pastes them as new walls instead, and Flip and Rotate Group
(the *Selection transform*, TASK-256) carry a selected wall's index through
`wall_index_image()`, written by `set_wall_variant()`. Top-down Flat (GH #151)
draws a wall's shape with the frame `unit_sprites.flat_art()` picks
for the square grid; that is draw-only, and no write path may use it. Every
view draws a wall with at most one neighbour as the tower whatever its stored
index, and every wall of a radian-encoded file by its neighbours
(`unit_sprites.wall_drawn_shape()`); that is draw-only too, and no write path
may use it. The 1999 game's and HD Edition's own art keeps that rule (the
measurements above: such a file's stored wall index is noise). A pre-DE file's trees draw with the variant AoE2:DE's importer
gives them (`legacy_import.drawn_rotation_overrides()`, merged into the same
override dict), unless the active game's own art holds the stored variants
(`Game.legacy_tree_variants`: the 1999 game and HD Edition draw them as
stored); that is draw-only as well, and no write path reads it. An Age of
Empires 1.15 or `.aoescn` file shown through an id map draws each unit the map moved from a
one-frame stored id onto a cyclable tree or eye-candy const, while it stores
rotation 0, with a variant picked by a fixed hash of its `reference_id`
(`id_map.drawn_variant_overrides()`, merged into the same dict), so a forest
shows the spread of looks AoE1 gave it by const; draw-only too, and no write
path reads it, except the *Copy from an id-mapped document* exception above. Such a file's tiles (base and layer) draw, and the hover line,
Terrain histogram and Eyedropper read, through the table's terrain rows
(`id_map.drawn_terrain_ids()`), since AoE:DE's own terrain ids 23-37 and AoE1's
21 name other terrains in Return of Rome; draw-only as well (the Eyedropper's
pick of a drawn terrain is the user's chosen input, not a write of the mapped
file, which stays locked). Live tiles keep
their stored ids, because `scenario_write.patch_tiles()` packs
`tile.terrain_id` and a mapped tile would make an unedited save a terrain edit.
A block copied from such a file (TASK-766) is the exception: its tiles take the
terrain rows at copy, and every wall it pastes takes its neighbours' shape
(`wall_run.plan_paste(rederive_all=True)`), whatever it stored, since an AoE:DE
wall's 0, 2.0944 and 4.1888 are neither encoding `variant_index()` reads.

## The three exceptions to "a placed unit's `unit_const` never changes"

`AGENTS.md` states the rule and its three writers. Their exact scope:

- `replace_type()` is user-directed, from Edit > Find and Replace only (GH
  #144), and from a recorded Find and Replace step that a macro's replay (GH
  #321) runs through the same window callbacks, after searching again on the
  map it runs on; the scope below is unchanged for it. It keeps `reference_id`, so triggers and garrison links that name
  the unit keep working, plus the list slot, owner, `z`, status, caption,
  `capture_flag` and `garrisoned_in_id`. `x`/`y` stay verbatim on an axis
  whose span is unchanged and are re-anchored on the footprint's low corner
  only on an axis whose span changes. It raises (`replace_refusal()`) for
  the same const, a const `object_catalog` does not know, a cliff on either
  side, two orientation siblings of one gate (that is `set_unit_const()`'s),
  an off-map unit or a new footprint leaving the map, and a garrison the
  new const cannot hold or a host that cannot hold the new const.
- `set_unit_const()` changes a gate's const only to one of the four
  orientation siblings `descape/gate_orientation.py` derives for it, and a
  non-square object's (a bridge, chain, longhouse or blocker, TASK-329)
  or a 1x1 wooden bridge's (TASK-706) only to one of its own group's siblings from
  `descape/object_orientation.py`, for the gate rule's reason: the
  orientation lives in the const. Its
  callers are Rotate and the Rotation field (a selected gate cycles), Move
  (GH #280: a turn pending on a drag lands as the sibling, then the drop's
  position), and the *Selection transform* (TASK-256: a turned or flipped
  gate takes `reorient_gate_const()`'s sibling, and a turned or flipped
  object `reorient_object_const()`'s, then its planned position),
  all inside that same sibling-only scope. Rotate and the Rotation field
  still skip a selected bridge. A gate's 1x1 corner pieces (TASK-532) are
  callers within the same scope: every turn above that changes a gate's
  const carries its pieces, each to the matching end tile of the new
  footprint as `gate_orientation.corner_piece()` of the new const, one of
  the piece's own four siblings, through
  `placement_rules.companion_landing()` (Rotate, the Rotation field and a
  drag's turn), or through `unit_images()`' `gate` index (the *Selection
  transform*), then `set_position()` for its point. `companion_landing()`
  raises for a const outside the piece's own siblings
  (`tests/test_placement_rules.py`).
  `mirror_tools.reorient_gate_const()`'s verbatim corner rule applies only
  to a piece turned or mirrored without its gate. It
  must re-anchor `x`/`y` by preserving the footprint's low corner
  (`span_low_corner()` forward, `render_units.span_anchor()` back), because the
  four orientations have four different spans and every corpus placement
  sits at `tile + span/2` per axis. `rotation` and `z` pass through
  verbatim as above: a gate's stored rotation is `0.0` or the junk sentinel
  `7.0`, and every sibling has `angle_count == 1`, so there is nothing
  there to normalize. A bridge, chain or blocker is INERT the same way
  (every corpus bridge stores `0.0` or `7.0`), and a longhouse's three
  frames are roof styles its two orientations share. The twelve DE bridge
  pieces are the one exception (VARIANT, their end in their frame,
  TASK-705): `set_unit_const()` still leaves their `rotation` as stored,
  and the *Selection transform* writes the turned frame right after it
  through `set_variant()`; the mirror and the region turn carry it on the
  new unit.
- The *id map* (TASK-515.08, `descape/id_map.py`) sets every live unit's
  const of an Age of Empires 1.15 or Age of Empires: Definitive Edition
  `.aoescn` document (TASK-516) from a table while Return of
  Rome's data shows it, and puts the stored consts back
  (`LoadedScenario.stored_ids`) when other data shows it. `apply()` and
  `restore()` raise unless the document is legacy, has no `ALLOWED`
  family, is refused by `scenario_format.converts()` and has an
  `id_space()`: a view-only document whose save and Convert are refused
  under every Game data choice, and whose units would be written from their
  original bytes anyway. `id_map.sync()`, their entry point, does
  nothing for a document with no id space and no stored ids (AoE2:DE's, a
  converted one). Its only callers are `batch_api._activate()` and the
  viewer's `viewer_game_root.sync_id_map()` (load and Game data switch),
  plus one dev-only caller that renders and never saves:
  `tools/gen_aoe1_id_map_review_pack.py`, whose inject calls `apply()` with
  a copy of the table lacking one row. It
  touches only `unit_const`, keeps the list slots, and bumps `unit_gen` only
  when a const changed. A block copied from a mapped document is marked
  `mapped` and refused as a prefab. It carries the shown consts and is
  stamped with the shown game, not legacy (TASK-766,
  `region_clipboard.stamp_fields()`), so it pastes into that game's documents
  through `add()`, never into a legacy one.
  `tests/test_id_map.py`.
- Map mirroring is not an exception to this rule: it never changes a placed
  gate's, object's or cliff's const, it `add()`s a *new* one whose const comes from
  `mirror_tools.reorient_gate_const()`, `reorient_object_const()` or
  `reorient_cliff()` and whose anchor is re-derived from that piece's own span.
- A pasted region's turn (GH #197) is not an exception either, for the
  same reason: the turned block is re-pasted as *new* units, and a gate's
  const comes from `reorient_gate_const()`, an object's from
  `reorient_object_const()`, through `mirror_tools.unit_image()`. A
  selection or committed region turned in place (TASK-256) does change a
  placed gate's or object's const, through `set_unit_const()` above.

## A pasted unit's `reference_id`

Every new unit's `reference_id` is minted by `UnitEditModel.add()` (or
`add_many()`), with two exceptions. Convert to .aoe2scenario (GH #315)
keeps a legacy file's ids through `UnitEditModel.import_units()`, which
fills a document that had no units, once, and raises for a negative,
repeated, self-linked or dangling id; its counter ends above every imported
id. The other is a same-document paste of a Unit Cut
(Edit > Cut Units, then Paste Units): the cut block remembers each unit's
own id and the document it came from (`RegionUnit.cut_reference_id`,
`RegionBlock.cut_doc_id`, never saved with a block), and
`region_clipboard.reusable_cut_ids()` hands `add(reference_id=)` each one
that no live unit holds and that sits below the mint counter, each id once.
So the first paste after a Cut moves the units, and a later paste, a paste
after the Cut is undone, or a paste into another document mints, as a copy
does. `add()` raises for an id a live unit holds
(`reference_id_in_use()`), a negative one, or one at or past
`next_unit_id`: every later mint is at least the counter, and `restore()`
rewinds the lists and the counter together, so no paste can duplicate an
id. A script's `editor.add_unit()` passes no id and always mints. Pinned by
`tests/test_unit_model.py`, `tests/test_region_clipboard.py` and
`tests/test_unit_clipboard_viewer.py`.

## What the game rewrites on save

Measured by opening the generated test map
(`tests/fixtures/test_map_240x240.aoe2scenario`) in the AoE2:DE 1.59 editor
and saving it (`tests/fixtures/test_map_game_resave.aoe2scenario`,
2026-10-17, refreshed 2026-12-10), paired unit by unit with the map it was
saved from. Each
rewrite is one of two kinds: the game's own normalization, which needs
nothing here, or a value DEscape wrote that the game replaces, which is
fixed, refused or explained in the app. A rewrite a later save shows that
is not listed here is a new finding.

- **Objects deleted.** In 2026-10-17's save, 212 units, 211 of them
  player-owned: 209 wild animals, birds, relics and Others the editor lists
  for GAIA only, which Place Unit and every owner change already give to
  GAIA alone (`unit_kind.owner_refused()`), Ruins 345, now GAIA-only too,
  and Hidden Outlaw 158 (Player 1); plus FLARE3 332, owned by GAIA. The test
  map now places those 209 and 345 as GAIA, and the 2026-12-10 save kept
  them and 332, deleting only 158 and the Player 2 and 3 eye candy (818,
  1358, 1366). 158 and 332 are editor-hidden objects, and the rule leaves
  them as they are.
- **Variant frames.** Every .dat type 10 variant placement got
  `initial_animation_frame` equal to its `rotation`; types 20, 30 and 80 kept
  their frame. DEscape now writes it that way (*Cycle Variant* above). Two
  Horses (1869, an ANGLE const) got frames 49 and 54: normalization.
- **Packed Town Center 444.** Its three rotations (0.0, 8.0, 15.0) came back
  as 4, 0 and 5 sixteenths of a turn in radians, and as 3, 10 and 3 in the
  2026-12-10 save of the same values: not a function of the value written.
  A value the game replaces. That contradicts *Cycle Variant*'s
  "every corpus placement on a cyclable const stores a literal", which holds
  for the corpus only: 444 has no corpus placement.
- **Lone walls and towers, 0.0 to 2.0.** 9 lone walls (the tower index 2) and
  10 towers. Normalization: corpus towers store both 2.0 and 0.0.
- **Const 768 to 420.** One hidden Blue Tree came back as a Cannon Galleon.
  Normalization of a hidden object, reachable only with Show hidden.
- **New units.** Mole 2421 gains a 2422 and Siege Tower 2443 a hidden 2444,
  and hidden gates 487, 488 and 792 gain 64, 63 and 789, each at its source
  unit's position. The game's own companions, the same for any author.
- **Edge positions.** A unit on the map's edge line is moved to 0.21 tiles
  from the edge, on every edge. Whether DEscape should clamp or warn at
  placement is still open.
- **Garrisoned units** move onto their host. Normalization.
- **z.** Every unit's `z` is recalculated from the terrain and stacking,
  typed values included. The Inspector's Z caption and the guide say so; the
  field stays editable, since the value is the file's.
- **Terrain.** Ten editor-hidden and foundation terrains (33, 34, 36, 38,
  39, 43, 44, 61, 62, 103) become a listed terrain plus a layer, and a
  farm-type building paints 7 or 63 under itself. No corpus map uses the ten.
- **Messages.** Hints and scouts text with a string id set is replaced by
  the string table's text. The Messages panel already says the game shows
  the language-file string.
