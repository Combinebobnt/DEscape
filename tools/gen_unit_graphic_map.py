#!/usr/bin/env python3
"""
Regenerates descape/unit_graphic_map.json: the unit_const -> .sld graphic
lookup the sprite renderer needs, extracted from the game's own unit and
graphic tables (via genieutils-py, which parses empires2_x2_p1.dat) -- not game
asset content itself, same reasoning as unit_render_data.json /
terrain_texture_map.json / tree_unit_ids.json.

One table, keyed by unit_const, one entry per unit whose standing graphic
resolves to a named graphic:

    "<unit_const>": {
      "graphic_id":    int,  -- index into the .dat's own graphics table
      "file_name":     str,  -- on-disk stem, no extension and no path
      "angle_count":   int,  -- angles the graphic is authored for
      "mirroring_mode": int, -- how many of those angles are actually stored
      "frame_count":   int,  -- frames per angle
      "rotation_is_variant": true,  -- OPTIONAL, omitted when false. The .dat's
                              -- unit.type != 70 (non-creatable) and the
                              -- resolved graphic's angle_count > 1, with the
                              -- trebuchet consts forced false (see
                              -- _EXTRA_ANGLE_CONSTS) -- descape.unit_sprites.
                              -- rotation_is_variant() reads this instead of
                              -- its own hand-kept frozensets (2026-09-06 Tier
                              -- B plan).
      "variant_count": int,  -- OPTIONAL, only beside rotation_is_variant:
                              -- the .sld's real frame count // frame_count,
                              -- omitted when the .sld is unreadable here.
                              -- A particle entry's is its ImageAngles.
                              -- The edit path's install-free cycle modulus
                              -- (descape.unit_variant); render still reads
                              -- the file itself.
      "frame_offset": int,   -- OPTIONAL, any entry whose resolved file_name is
                              -- in _BODY_FRAME_OFFSETS (fish bodies):
                              -- added to the dispatched frame, for a body whose
                              -- frame 0 holds no fish. See "Fish bodies".
                              -- An AoE:DE entry's first_frame, and 0 on an
                              -- AoE:DE variant run starting its file: a variant
                              -- entry with it wraps within its own variant_count.
      "dx": int, "dy": int,  -- OPTIONAL, fish bodies only, both or neither,
                              -- omitted when (0, 0): the body delta's own
                              -- native-pixel offset from the unit's anchor,
                              -- which unit_sprites folds into the hotspot.
                              -- Never beside "pieces". See "Fish bodies".
      "particle": true,      -- OPTIONAL, _PARTICLE_CONSTS only: file_name is a
                              -- particle effect's stem, not an .sld's, and
                              -- descape.particle_art cuts the frame from the
                              -- effect's atlas. See "Particle effects".
      "art_scale": float,    -- OPTIONAL: beside "particle" the effect's own
                              -- Scale, multiplied into the draw scale; on
                              -- every entry and piece of a game whose art is
                              -- drawn for another tile width (_ART_SCALE).
      "pieces": [           -- OPTIONAL. Present only for a multi-graphic
                              -- composite (town centres, pastures, gates,
                              -- ship sails, a classic draw list); absent
                              -- means "one graphic", same as today.
        {"unit_id": int,       -- the piece's OWN resolving unit_id (this
                                -- const itself for the parent's own piece,
                                -- an annex's unit_id otherwise) -- the only
                                -- correct input to a per-graphic rotation
                                -- dispatch, since that is a property of the
                                -- piece's own graphic, not of whichever
                                -- unit is standing on the map.
         "file_name": str, "angle_count": int, "frame_count": int,
         "dx": int, "dy": int,    -- native-pixel offset from the parent's
                                  -- own anchor; see "Composite buildings"
                                  -- below.
         "mx": float, "my": float,  -- _COMPOSITE_SCOPE, and a classic draw
                                  -- list's annex pieces: the annex's raw
                                  -- misplacement in tiles, which dx/dy cannot
                                  -- be inverted back to (a town centre's
                                  -- cancels to (0, 0)); the depth-slot input.
         "slot": [int, int],     -- _COMPOSITE_SCOPE only: the footprint tile,
                                  -- offset from its low corner, whose depth
                                  -- moment paints this piece (_PIECE_SLOTS).
                                  -- Absent: paint at the unit's own anchor.
         "seeded": true,        -- OPTIONAL, _ANNEX_TREE_SCOPE only: the frame is a
                                  -- shape variant picked per placed unit.
         "parent": true},       -- OPTIONAL, on exactly ONE piece per entry:
                                  -- the piece whose failure to resolve drops
                                  -- the whole composite to the coloured mark.
                                  -- Explicit rather than inferred from
                                  -- unit_id == unit_const, which every piece
                                  -- of a direct-delta gate or a wall shares.
        ...                       -- Depth-sorted: draw in list order.
      ],
      "delta_pieces": true,  -- OPTIONAL, only beside "pieces": they are the
                              -- graphic's own draw list ("Classic draw
                              -- lists"), so the owner's civ art applies.
      "garrison_flags": [   -- OPTIONAL, omitted when empty: the flag a
                              -- garrisoned host shows, one piece-shaped dict
                              -- per garrison-shell delta in .dat order. See
                              -- "Garrison flags".
        {"unit_id": int,       -- this const, the frame dispatch's input
         "file_name": str, "angle_count": 1, "frame_count": int,
         "dx": int, "dy": int},  -- native-pixel offset from the unit's anchor
        ...
      ]
    }

The renderer turns file_name into
`resources/_common/drs/graphics/{file_name}.sld` against the user's own
configured install; nothing here is a path, and no install is consulted at
runtime. A unit_const missing from this table, or one whose .sld is absent or
unreadable on a particular install, falls back to today's colored mark -- the
sprite path is strictly additive.

Field notes, each measured against the real table rather than assumed:

- standing_graphic is a PAIR. The first element is the graphic this table
  records; the second is a secondary/alternate-state graphic (e.g. unit 705
  "Cow Black and White" carries (8221, 845)) and is deliberately ignored --
  a scenario editor draws one static pose per unit, not an animation or a
  state machine. Run this script to see the surveyed split; the summary it
  prints is the record, not a committed field.
- angle_count and mirroring_mode together decide which stored frame_index a
  unit's `rotation` maps to. Both are recorded raw here because that mapping
  is the renderer's decision, not this script's.
- frame_count is frames per angle, so a graphic's stored frame count is
  frame_count * (however many angles mirroring_mode leaves stored). It is
  emitted because it is the only cheap cross-check that an angle->frame
  mapping lands inside the file at all; without it the renderer can only
  discover an out-of-range frame_index by failing to decode one.

Not filtered against the install's actual files on disk. Doing so would bake
one install's version into a committed data table, and the renderer already
has to handle a missing or unreadable .sld anyway. The script does REPORT that
coverage when --scan-sld is given, since the rate is worth knowing and the
scan is free while an install path is already in hand.

Needs genieutils-py (`pip install -r requirements-dev.txt`) and a real AoE2DE
install -- neither of which this repo depends on for normal use, only for
regenerating this file if the game updates its unit or graphic tables.

**Legacy shell graphics.** A unit's standing_graphic sometimes names a pre-DE graphic slot
DE's asset pipeline never renamed -- the .dat's own file_name is still an
old SLP-era string like FARM0NNG, or the literal string "None". Two
different things turned out to be true of that bucket, checked against the
real .dat and a real install rather than assumed:

- Some of these are genuine *shell* graphics: file_name is unusable but the
  graphic's own `deltas` list points at the real, modern (`_x1`-suffixed)
  sprite -- e.g. DOCK's shell (file_name "None") deltas to
  `b_dark_dock_age1_x1`, which exists on disk. `_resolve_modern_graphic`
  walks that chain and, when it finds one, uses THAT graphic's file_name
  *and* its angle_count/mirroring_mode/frame_count -- verified necessary:
  sibling deltas of the same shell can carry a different frame_count than
  the shell itself (e.g. a 30-frame sail animation beside a 1-frame one), so
  taking the metadata from anywhere but the resolved graphic mis-describes
  the file being pointed at.
- Farm and its 14 related consts (RFARM, FARMDROP, PASTURE, ...) are not a
  shell case -- every civ's copy resolves to the same legacy graphic, whose
  own deltas terminate in further legacy names, and no graphic anywhere in
  the table has a "farm"/"field"/"crop" file_name. The .dat's own terrain
  table (`terrain_block.terrains`) names entries "Farm1", "Farm2", "Farm
  Cnst1-3", "RFarm1-2": in real AoE2:DE a farm's visible crop is a terrain
  tile blend, not a unit sprite, and standing_graphic is a vestigial
  pointer left over from a pre-terrain-farm engine version. No unit .sld
  can supply this; consts that resolve this way are omitted rather than
  entered under a filename that will never exist on any install. The one
  exception is the placed Pasture (1893/1897): its own graphic is this shell,
  but its annex TREE reaches modern art, so it gets an entry via
  `_resolve_annex_tree` (see "Pasture annex tree" below). 1894/1898 stay out.

**Shadow twins (GH #272).** A data mod's shell can list a body's shadow file
before the body itself: Galactic Battlegrounds' Command Center 109 lists
`BCOMDC1_S-C1_x1`, whose MAIN layer is empty, before `BCOMDC1-C1_x1`. In the
lenient derive only, `_shell_deltas` drops a delta whose stem, with one shadow
marker removed (`X_S-C1_x1`, `X_S_x1`, `XS_x1`), is another delta's stem in the
same shell; a name alone is not enough (`DEBRIS_x1` has no twin and stays).
Measured on GB against its art mod: 245 consts change body, and every body
then has ink except four whose own data names a shadow file with no deltas
(3179, 3180, 3188, 3189). The stock .dat runs strict, so its tables never move.
Some GB shells also carry a leftover AoE2 name nothing ships, such as the Heavy
Weapons Factory's `trainsiege1-c1_x1`, over a body and its shadow twin; when no
delta is the shell's own stem or shadow, `_hidden_body` draws that body instead.

The lenient walk then takes the top layer (TASK-699): once `_resolve_modern_graphic`
has its first pick, `_top_layer_body` swaps it for the first direct modern delta
on the shell's highest layer when the pick sits lower. GB's Shield Generator
(2934, 2935, and the hidden 2753, 2754 on the same art) and Power Core (3122)
list a ring or power part on layer 9 before their layer-20 body, and the
Empire's Adv Fighter shell (2860, and its dead 3064) lists `LETDEFENDS_x1`, a
shadow-only layer-19 file whose name escapes the twin rule, before
`LETDEFENDF_x1` on 22. The layer test runs after the twin rule on purpose:
LWCOLONY's (3451/3881) shell is `lwacolshp_x1` on layer 5 with its shadow
`lwacolshp_s_x1` on 20, and a top-layer pick before the twins are dropped would
draw that shadow. Stock never moves: it runs strict, and measured lenient its
picks already sit on their shell's top layer.

**Composite buildings.** A town centre (and a pasture) is drawn from several
co-located graphics, not one -- e.g. RTWC's own standing_graphic is
`b_dark_town_center_age1_back_x1`, note `_back_`, one quarter of the real
building. The other pieces are never placed as their own scenario units; the
edge is `unit.building.annexes`, a fixed 4-slot array of (unit_id,
misplacement_x, misplacement_y), unused slots carrying unit_id -1. Each real
annex's OWN standing_graphic is resolved through the same
`_resolve_modern_graphic` walk used for legacy shells above, and its screen
offset is `iso_screen(misplacement) + graphic.deltas[0].offset` (native
pixels, half_w=48/half_h=24 at the iso projection's native scale) -- the
parent's own art carries a null delta whose offset exactly cancels its own
misplacement, which is what keeps a town centre's four pre-aligned pieces at
`(0, 0)` net while letting a pasture's four repeated corner-post copies land
at their real, uncancelled offsets.

`_COMPOSITE_SCOPE` is a hand-verified allowlist, not "every building whose
annexes resolve" -- gate consts also resolve their corner-pillar annexes
through this exact mechanism (confirmed 2026-08-29), but are built by a
separate function (`_resolve_gate_pieces`, see "Gates" below), not folded
into this allowlist. 2078 (Pasture Annex Fences) never reaches the pieces
walk because its OWN standing_graphic is an unresolvable Farm-family legacy
shell; 1893/1897 have the same shell but are handled by the annex-tree walk.

**Pasture annex tree.** A placed Pasture (`_ANNEX_TREE_SCOPE`, 1893/1897) is a
two-level annex tree, not one level of annexes: root -> 1890 (hut, plus 4x
1888 posts at (+-2, +-2)) and root -> 2078 -> 2x 2079 at (0, +-2) and 2x 2080
at (+-2, 0), each with 4 fence annexes (1885/1886) at +-0.65 and +-1.3 along
its edge. `_resolve_annex_tree` walks it depth-first, summing misplacement,
and emits every node whose own graphic resolves: 25 pieces. The hut is the
parent and supplies the top-level fields, unlike a town centre whose parent
is its own art. Posts and fences are marked `seeded`: their frames are shape
variants, and the renderer picks one per placed unit rather than from the
root's rotation.

**Gates.** A gate (`class_ == 39`) is a 2-5 piece composite: a middle span
plus, on a real gate rather than a bare corner pillar, two corner towers and
two flags. Unlike a town centre, a gate's pieces are not one modern delta
per annex -- a corner pillar's OWN standing_graphic is itself a legacy shell
whose deltas point at BOTH its corner-tower graphic and its flag graphic,
so the first-match walk `_resolve_modern_graphic` uses everywhere else
silently drops the flag. `_resolve_all_modern_deltas` is the class-39-only
counterpart: it emits every modern delta descendant of a graphic, not just
the first, whether that graphic is a gate's own root (an X-state composite
gate encodes all 5 pieces as direct deltas of one legacy shell, no annexes
involved) or an annex's (a bare directional gate's own root is already
modern -- just the middle -- and its two corner-pillar annexes each
resolve to 2 pieces this way). Measured over all 97 class-39 consts, and
matching the generator's own "gate composite entries" report exactly: 96
resolve (24 at 2 pieces -- bare corner pillars and the four sea-gate consts,
both resolved via their own root; 72 at 5 pieces -- directional/composite
gates), the same single holdout as any other scoping (const 1192, a legacy
duplicate with no filename, already excluded above). A gate's pieces carry
no per-piece depth slot, unlike a town centre's, so they all paint at the
unit's single anchor tile.

**Per-civ and per-age building art (GH #48).** Every civ has its own copy of
the unit table, and building consts (type 80) carry different standing
graphics per architecture. The same `_entry_for()` runs over every civ's
table and writes a second file, descape/building_art_map.json:

    "civ_names":    {"<civ_index>": "<.dat civ name>"},
    "max_age":      6, the last StartingAge the tables name. Absent (the RoR
                     table): 5, and a lookup clamps its age to it.
    "age_upgrades": {"<base_const>": {"2".."6": const drawn at that
                     StartingAge}}, only ages where the const changes: the
                     generic run of _start_upgrades() (TASK-205), the techs a
                     player starting there has fired with no civ. Without
                     max_age, the age techs' commands alone, ages 3..5.
    "civ_upgrades": {"<civ_index>": {"<base_const>": {"<age>": const}}},
                     the same run for that civilization, a const's whole
                     dict wherever it differs from age_upgrades ({} when the
                     civ loses every upgrade). Keyed by the civilization,
                     never the architecture.
    "entries":      [entry, ...], unit_graphic_map.json-shaped, each
                     distinct one once.
    "civ_art":      {"<civ_index>": {"<const>": index into entries}}, only
                     where that civ's entry differs from Gaia's.
    "age_art":      {"<const>": {"3".."6": {"<art civ, 0 = Gaia>": index
                     into entries}}}, _AGE_ART_SCOPE's town centres (the
                     Satrapy TCs), whose annexes change with age while the
                     const does not (_age_art()); a civ only where it differs
                     from Gaia's at that age, and 6 is 5's. Absent when empty.
    "unit_art":     {"<civ_index>": {"<const>": index into entries}}, the
                     same for every non-building const with a Gaia entry
                     (TASK-140, _unit_art()): ship sails, monks, kings, the
                     antiquity civs' unit lines, rubble.
    "unit_groups":  {"<const>": "antiquity" | "scenery" | "sails" | "flags" |
                     "regional"}, every unit_art const's lookup group, so
                     each group can follow Civilization or Architecture
                     (descape/civ_art.py's UNIT_ART_KEY: all Architecture).

The run fails unless every per-civ entry and every age target agrees with
its reference on angle_count, rotation_is_variant, variant_count and the
unit's clearance_size, apart from the measured `_ART_INVARIANT_HOLDOUTS`,
`_UPGRADE_HOLDOUTS` and a wall's frames past its five shapes
(`_wall_frames_agree()`). An upgrade no civ draws on either side (Tatars' and
Saxons' town centre annex swaps) is dropped.
A decoration-shell body is the delta at the same position in that civ's own
shell as the hand-verified Gaia body.

**Missing gate pieces.** A per-civ gate entry's non-parent piece whose .sld
this install can't read takes Gaia's piece at the same (unit_id, dx, dy)
when that one is readable (`_gaia_gate_piece_fallbacks()`), before the entry
is compared with Gaia's, so a row whose only difference was the missing file
drops out of civ_art. It is a generator rule because the misses are naming
slips in the .dat: measured 2026-10-28 (build 26249352), 7 civ gate flag
files are named and none ships (only the west, palisade, city and sea gate
flags do), for 12 rows: 490 and 491 of civs 46, 47, 48, 54, 55 and 56, whose
other three siblings already name the west flag at the same slots. The run
prints what it substituted and never stops on it: a data mod's .dat may name
missing files of its own.

**Decoration-shell walls.** The three `_BODY_GRAPHIC_OVERRIDES` consts keep
the body as their top-level graphic but also carry `pieces`: the shell's
modern deltas in .dat list order at their own offsets, with the flag shell
itself at its `graphic_id == -1` delta's slot and offset, and the body marked
parent. See `_resolve_wall_pieces`.

**Fish bodies (GH #178).** A fish's standing graphic is the surface SPLASH
(e.g. Dorado 455 -> 2186 `a_fish_dorado_x1`, layer 11), and the fish itself
is that graphic's `_underwater` delta (2185 `a_fish_dorado_underwater_x1`).
Frame 0 of the splash is empty for Dorado, Snapper, Perch, Dolphin, Marlin and
Whale, and a 17-229 px sliver for Salmon, Tuna, Shore Fish and Box Turtles,
while every body but Marlin's has a 102-873 px fish at frame 0 (measured
2026-10-09). So the `_UNDERWATER_BODY_CONSTS` entries point at the body, with
its own angle/frame/variant fields, and the splash is not drawn, matching the
in-game editor. Not `pieces`, and an explicit const list rather than "has any
delta": birds, sea rocks and Oysters carry shadow/reflection deltas, and
Flotsam 2577 and Driftwood 2741, whose standing graphic is the floating
debris rather than an empty splash, keep it. The generator fails unless each
listed splash has exactly one `_underwater` delta with the splash's own angle
and frame counts. Marlin's body holds no fish until frame 7, so every entry
that resolves to it carries `frame_offset` (`_BODY_FRAME_OFFSETS`, keyed by
file_name), which `descape.unit_sprites._frame_for` adds. That includes DOLP3
452, whose standing graphic is the Marlin body itself rather than a splash. A body delta that sits off the anchor
keeps its offset as the entry's top-level `dx`/`dy` (only Perch 53, at
(0, -30), measured 2026-10-09), so the body draws where the .dat puts it
rather than 30 native px low.

**Ship sails (GH #20).** A sailing ship's standing graphic is a legacy shell
(file_name "W", "E" or "X") whose direct deltas are the hull followed by one
graphic per sail, each at its own offset: Galleon 442 is the hull plus 7
sails at (0, -40), (0, -25) x5, (0, -40). `_resolve_modern_graphic` keeps only
the first of them, the hull, and on War Galley, Galleon, Fire Ship and
Transport Ship the hull has no player-colour pixels at all, so those drew
with neither sails nor an owner colour. `_resolve_shell_delta_pieces` emits
every direct modern delta of such a shell as `pieces`, in .dat order, with the
hull as the parent and as the entry's top-level graphic. The rule is "legacy
shell with two or more direct modern deltas", not a const list, and it hits
exactly 20 consts, all ships (measured 2026-10-12 over every civ's table: 17,
21, 114, 420, 442, 527, 528, 529, 532, 535, 536, 539, 545, 691, 1103, 1104,
2626, 2627, 2628, 2633). Fishing Ship, Longship, Turtle Ship, Dragon Ship,
Dromon and Lou Chuan are single graphics and keep their plain entry. Every
piece carries the ship's own unit_id, so each sail picks its frame from the
ship's facing on its own frame_count (16 angles x 30 frames); a sail with no
ink at some angle is a non-parent piece and is skipped there. The generator
fails unless every emitted delta is layer 20 with display_angle -1 and the
const is type 70: those back "one facing dispatch for hull and sails" and "no
sail belongs to one angle only". There is no offset dedupe, unlike gates:
five of the Galleon's sails share (0, -25). These are Gaia's (western)
sails; a civ's own sail set is its building_art_map.json `unit_art` entry.

**Particle effects (GH #20).** Butterflies 1608-1610, Seagulls 303 (GH #67),
Smoke 1308 and Flames 1333-1336 (GH #256), their hidden twins SMOKE 902 and
FLAME1-4 939-942 (the same graphics and effects), and the waterfalls WFALL 896,
1635 and SWFALL 2598 (GH #330) (`_PARTICLE_CONSTS`, an allowlist)
draw from a particle effect, not their standing graphic's file: butterflies and
seagulls have file_name "None", the others name a legacy .smp with no
modern replacement. The art is `resources/_common/particles/<name>.json`,
which names a TexturePacker atlas (`AtlasFile`), a frame run
(`ImageFirst`/`ImageCount`), a `Scale` and, on FLAME4, `FlipH`. Their entry
carries the effect name as file_name, `particle: true` and `art_scale` (the
Scale), with angle_count and frame_count 1: a scenario editor draws the loop's
first frame. The waterfalls' effects carry `ImageAngles`, a count of facings,
each one contiguous run of ImageCount / ImageAngles frames; their entry has
angle_count ImageAngles, frame_count the run length, and `rotation_is_variant`
with `variant_count` ImageAngles (type 20, as on the .sld path), so the variant
dispatch lands on a run's first frame. SWFALL's angle_count is its art's 2 runs,
not its .dat graphic's 3, so a stored index stays inside frames that exist.
1635's `Layer: "Terrain"` is accepted and drawn in the normal depth order. The
generator fails unless the effect has an AtlasFile, any `ImageAngles` an int >=
1 dividing ImageCount, a real bool for any `FlipH`, any `Layer` "Terrain", and
only keys in `_PARTICLE_EFFECT_KEYS`: drawn ones, or timing that cannot change a
static first frame. An unknown key could change that frame, so it fails rather
than draws wrong. Every placeable particle-only doodad is now drawn.

**Garrison flags (GH #203).** A unit's `creatable.garrison_graphic` names the
flag the game draws on it while it holds units: a legacy shell (never `_x1`,
layer 20, angle_count 1) whose only content is one or two deltas, each at
display_angle -1, pointing at one of 14 delta-free `b_<set>_garrison_flag_x1`
graphics (misc, west, east, asia, medi, slav, ande, seas, nors, indi, orie,
meso, ceas, afri). Measured 2026-10-30 over all 63 civ tables: 553 shells (387
with one delta, 166 with two), no exception to that shape; 99 consts carry one,
90 buildings plus rams 35, 422, 548, 1258, siege towers 885, 1105, 2444 and
transport ships 545, 2148, and 75 of them vary by civ. Town Center 109's flag
sits at (-31, -158), Watch Tower 79's at (-1, -179), Barracks 12 has two, at
(84, -59) and (-7, -101): native px from the unit's anchor, the convention of
the palisade flag piece and the ship sails. Each delta becomes one
`garrison_flags` item, attached in `_entry_for()` so per-civ art carries its
own set; a civ whose only difference from Gaia is its flag still gets an
entry. The generator fails unless every shell keeps that shape. Hosts with
capacity but no garrison graphic (Mosque 655, cavalry) carry none; 27 consts
carry one with capacity 0 (House 70), and the renderer draws by the table,
not by capacity.

**Classic draw lists (the 1999 game's SLP art).** There a graphic's deltas are
its draw list, in .dat order: a delta of graphic -1 is the graphic's own SLP,
and a graphic with deltas and no -1 among them does not draw its own SLP at
all. A delta's own deltas are not followed (a town centre's whole-building
shell RTWC1X 621 lists each annex graphic and then that graphic's overlay
itself). Measured on empires2_x1_p1.dat, pieces viewed (2026-11-30). Layers 5
and 10 hold shadows only and are dropped, as `_shell_deltas` already did.
`_classic_pieces` emits a list of two or more as `pieces` with
`delta_pieces: true`; the top-level fields are the body's, the unit's own
piece with the largest frame-0 box, since the graphic's own SLP is often the
decoration: Mill 68's wheel over body slp_3483, University 209's small
animation, Gold Mine 66's sparkle over its rocks, Trade Cart 827's horses
without the cart, Palisade Wall 72's flag over the wall. A building's annexes
add their own draw lists at `iso_screen(misplacement)` plus each delta's
offset, and the whole list is ordered by `misplacement_y - misplacement_x`,
which reproduces RTWC1X's order for Town Centre 109 (body, posts, the two
roofs). Annexes go through the age table like DE's. Gates take the same list
(towers, span and flags; no one-piece-per-offset dedupe: a tower and its flag
share an offset). A ship keeps `_resolve_shell_delta_pieces`: its shell has no
SLP, its hull is listed first, and a sail's frame-0 box can exceed the hull's.
Every display_angle in those lists is -1 (the generator fails otherwise). No
depth slots: `_PIECE_SLOTS_BY_ART` is measured on DE's art. `delta_pieces`
tells the renderer the composite is the graphic's own, so the owner's civ art
applies to it as to a single graphic (`unit_sprites._art_excluded()`).
`_CLASSIC_DRAW_LISTS` is off for a game whose engine's deltas are unmeasured.

Normally run through tools/regen_game_data.py, which also restamps
tools/game_data_stamp.json.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import _game_root

# Every .sld begins with this, and the u16 at offset 10 is a layout-variant tag
# taking exactly two values across the install, both readable: 16, and the 14
# variant whose only difference is a two-byte-shorter header. Kept as a literal
# rather than imported so this stays a standalone genieutils script; the
# authority is descape.sld_decoder.SUPPORTED_LAYOUT_TAGS. Only used by
# --scan-sld's reporting, never by the emitted table.
SLD_MAGIC = b"SLDX"
SLD_LAYOUT_READABLE = (14, 16)


def _sld_status(path: Path) -> str:
    """Classify one .sld the way the renderer's fallback will: 'ok' or why not."""
    try:
        head = path.read_bytes()[:12]
    except OSError:
        return "missing"
    if len(head) < 12:
        return "empty" if not head else "truncated"
    if head[:4] != SLD_MAGIC:
        return "bad_magic"
    layout = int.from_bytes(head[10:12], "little")
    return "ok" if layout in SLD_LAYOUT_READABLE else f"layout_{layout}"


def _sld_frame_count(path: Path) -> int | None:
    """The .sld header's own frame count, or None when the file isn't readable.

    Header only (magic, version, frame_count at offset 6), same literal-read
    reasoning as SLD_MAGIC above."""
    try:
        with path.open("rb") as handle:
            head = handle.read(12)
    except OSError:
        return None
    if len(head) < 12 or head[:4] != SLD_MAGIC:
        return None
    if int.from_bytes(head[10:12], "little") not in SLD_LAYOUT_READABLE:
        return None
    return int.from_bytes(head[6:8], "little")


def _art_frame_count(graphics_dir, stem: str) -> int | None:
    """A graphic's stored frame count: its .sld header's, or under a classic run
    (`graphics_dir` the DRS lookup) its SLP header's, under an AoE:DE run (a
    NamedSlpFolder) its packed SLP's. None when unreadable."""
    if _NAMED_SLP:
        if stem not in _NAMED_FRAME_COUNTS:
            import _aoede_art

            try:
                _NAMED_FRAME_COUNTS[stem] = len(_aoede_art.slp_header(graphics_dir.read(stem)).frames)
            except (KeyError, ValueError):
                _NAMED_FRAME_COUNTS[stem] = None
        return _NAMED_FRAME_COUNTS[stem]
    if not _SLP_ART:
        return _sld_frame_count(graphics_dir / f"{stem}.sld")
    import _drs

    try:
        return len(_drs.slp_header(graphics_dir.read("slp", int(stem.removeprefix("slp_")))).frames)
    except (KeyError, ValueError):
        return None


def _named_variant_run(entry: dict[str, object], graphic, frames: int | None) -> None:
    """An AoE:DE variant graphic's own run inside its file: from first_frame, at most angle_count
    variants, since species share one file (Spruce Green is frames 6..17 of 27). A file holding
    fewer than frame_count frames there stores one per variant (House1: 3 x 20 in the .dat,
    3 in the file), so the entry's frame_count becomes 1; a file holding one whole animation
    is one variant (Barracks Stone (Dead): 2 x 60, 61). Unreadable: no count."""
    if frames is None or graphic.frame_count <= 0:
        return
    run = frames - graphic.first_frame
    per_variant = graphic.frame_count if run >= graphic.frame_count else 1
    entry["frame_count"] = per_variant
    if run >= per_variant:
        entry["variant_count"] = min(graphic.angle_count, run // per_variant)


def _named_offset_fits(graphic, frames: int | None) -> bool:
    """Whether an AoE:DE graphic's first_frame lies inside its file; one past it (Wall_L_Rubble 242:
    4 into a 3-frame file) draws nothing, so its const gets no entry rather than frame 0."""
    return frames is not None and 0 <= graphic.first_frame < frames


def _looks_modern(file_name: str | None) -> bool:
    """DE's own on-disk convention for a real, renderable .sld stem; a classic run's slp_<id>; an AoE:DE run's held x1 stem."""
    if _NAMED_SLP:
        return file_name in _NAMED_STEMS
    if _SLP_ART:
        return bool(file_name) and _SLP_STEM.fullmatch(file_name) is not None
    return bool(file_name) and file_name != "None" and file_name.endswith("_x1")


# Each strips one shadow marker from a casefolded stem; see the module docstring's "Shadow twins".
_SHADOW_MARKERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(.+)_s(-.+)_x1$"), r"\1\2_x1"),
    (re.compile(r"^(.+)_s_x1$"), r"\1_x1"),
    (re.compile(r"^(.+)s_x1$"), r"\1_x1"),
)
# Set by _named_stems(): an AoE:DE run's x1 stems its Assets/SLP holds, the only names _looks_modern() takes there.
_NAMED_STEMS: frozenset[str] = frozenset()
# _art_frame_count()'s cache for a named run: inflating a packed header is the costly part.
_NAMED_FRAME_COUNTS: dict[str, int | None] = {}


def _shadowed_stems(stem: str | None) -> set[str]:
    """The body stems a casefolded shadow stem could belong to, one marker removed."""
    return {pattern.sub(body, stem) for pattern, body in _SHADOW_MARKERS if stem and pattern.match(stem)}


def _delta_stems(graphics: list, deltas) -> list[str | None]:
    stems = []
    for delta in deltas:
        graphic_id = delta.graphic_id
        graphic = graphics[graphic_id] if graphic_id is not None and 0 <= graphic_id < len(graphics) else None
        stems.append(graphic.file_name.casefold() if graphic is not None and graphic.file_name else None)
    return stems


def _without_shadow_twins(graphics: list, deltas) -> list:
    """`deltas` minus each one whose stem, a shadow marker removed, is another
    delta's stem in the same list: that one is the body, this its shadow."""
    stems = _delta_stems(graphics, deltas)
    present = {stem for stem in stems if stem}
    return [
        delta for delta, stem in zip(deltas, stems, strict=True)
        if not _shadowed_stems(stem) & (present - {stem})
    ]


def _hidden_body(graphics: list, shell):
    """Lenient only (GH #272): the body a modern-named shell's deltas hold with
    its shadow twin, when no delta is the shell's own stem or shadow, else None."""
    if not _game_root.lenient() or not _looks_modern(shell.file_name) or not shell.deltas:
        return None
    own = shell.file_name.casefold()
    stems = _delta_stems(graphics, shell.deltas)
    if own in stems or any(own in _shadowed_stems(stem) for stem in stems):
        return None
    shadowed = set().union(*(_shadowed_stems(stem) for stem in stems))
    for delta, stem in zip(shell.deltas, stems, strict=True):
        if stem in shadowed and _looks_modern(graphics[delta.graphic_id].file_name):
            return graphics[delta.graphic_id]
    return None


def _top_layer_body(graphics: list, shell, first):
    """Lenient only (TASK-699): the first of a legacy shell's direct modern deltas,
    shadow twins dropped, on their highest layer when `first` sits below it, else `first`."""
    if _SLP_ART or _NAMED_SLP or not _game_root.lenient():
        return first
    direct = [
        graphics[d.graphic_id] for d in _shell_deltas(graphics, shell)
        if d.graphic_id is not None and 0 <= d.graphic_id < len(graphics)
        and graphics[d.graphic_id] is not None and _looks_modern(graphics[d.graphic_id].file_name)
    ]
    top = max((g.layer for g in direct), default=None)
    if top is None or first.layer >= top:
        return first
    return next(g for g in direct if g.layer == top)


def _shell_deltas(graphics: list, shell) -> list:
    """A shell's deltas in .dat order, its shadow twins dropped when lenient (GH #272).
    A classic run keeps the object-layer ones only: a shell there also lists the
    underlays drawn beneath its body (a dock's 5, a ship's 10), and so does an AoE:DE run (a transport's reflection)."""
    if _SLP_ART or _NAMED_SLP:
        return [
            d for d in shell.deltas
            if d.graphic_id is not None and 0 <= d.graphic_id < len(graphics)
            and graphics[d.graphic_id] is not None and graphics[d.graphic_id].layer >= _SHELL_DELTA_LAYER
        ]
    return _without_shadow_twins(graphics, shell.deltas) if _game_root.lenient() else list(shell.deltas)


# Set by a game's values: its graphics draw by _classic_draw_list() (module docstring, "Classic draw lists").
_CLASSIC_DRAW_LISTS = False
# A game's art against DE's 96 px tile, written as every entry's and piece's art_scale when not 1.
_ART_SCALE = 1.0


def _classic_draw_list(graphics: list, graphic, unit_const: int) -> list[tuple[object, int, int]]:
    """A classic graphic as its engine draws it, `(graphic, dx, dy)` in draw
    order: its deltas, a -1 delta being its own SLP, or itself alone when it
    has none. Object-layer deltas with an SLP only; a repeated (SLP, offset)
    draws once. A delta shown at one angle only is refused and left out."""
    if not graphic.deltas:
        return [(graphic, 0, 0)] if _looks_modern(graphic.file_name) else []
    drawn: list[tuple[object, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    for delta in graphic.deltas:
        delta_id = delta.graphic_id
        if delta_id == -1:
            piece = graphic
        elif delta_id is not None and 0 <= delta_id < len(graphics) and graphics[delta_id] is not None:
            piece = graphics[delta_id]
            if piece.layer < _SHELL_DELTA_LAYER:
                continue
        else:
            continue
        key = (str(piece.file_name), int(delta.offset_x), int(delta.offset_y))
        if not _looks_modern(piece.file_name) or key in seen:
            continue
        if delta.display_angle != -1:
            _game_root.refuse(
                f"unit_const {unit_const}'s graphic {graphic.file_name!r} draws {piece.file_name!r} at "
                f"display_angle {delta.display_angle} only. Re-verify the classic draw-list rule against the .dat",
                "drawn without that piece",
                kind="parts_dropped",
                subject=unit_const,
            )
            continue
        seen.add(key)
        drawn.append((piece, key[1], key[2]))
    return drawn


def _classic_frame_area(graphics_dir, stem: str) -> int:
    """Frame 0's stored box of a classic SLP in px, 0 when it will not read."""
    import _drs

    try:
        frame = _drs.slp_header(graphics_dir.read("slp", int(stem.removeprefix("slp_")))).frames[0]
    except (KeyError, ValueError, IndexError):
        return 0
    return int(frame.width) * int(frame.height)


def _classic_pieces(
    units: list, graphics: list, graphics_dir, unit_const: int, graphic,
    annex_upgrades: dict[int, int] | None = None,
) -> tuple[object, list[dict[str, object]]] | None:
    """(body graphic, pieces) for a classic unit whose draw list and its
    annexes' hold two or more pieces. The body is the unit's own piece with
    the largest frame-0 box, the first on a tie, and is the marked parent. A
    lone piece is (that graphic, None): it need not be the standing graphic's
    own SLP. None when the unit's own list is empty: the caller resolves its
    shell as before. See "Classic draw lists"."""
    own = _classic_draw_list(graphics, graphic, unit_const)
    if not own:
        return None
    # (depth, unit_id, mx, my, graphic, dx, dy); a stable sort keeps each draw list's own order.
    drawn = [(0.0, unit_const, 0.0, 0.0, piece, dx, dy) for piece, dx, dy in own]
    building = units[unit_const].building
    for annex in building.annexes if building is not None else ():
        annex_id = (annex_upgrades or {}).get(annex.unit_id, annex.unit_id)
        if not (0 <= annex_id < len(units)) or units[annex_id] is None:
            continue
        standing = units[annex_id].standing_graphic
        annex_graphic_id = standing[0] if standing else -1
        if not (0 <= annex_graphic_id < len(graphics)) or graphics[annex_graphic_id] is None:
            continue
        mx, my = float(annex.misplacement_x), float(annex.misplacement_y)
        iso_dx, iso_dy = (mx + my) * _NATIVE_HALF_W, (my - mx) * _NATIVE_HALF_H
        for piece, dx, dy in _classic_draw_list(graphics, graphics[annex_graphic_id], annex_id):
            drawn.append((my - mx, annex_id, mx, my, piece, round(iso_dx + dx), round(iso_dy + dy)))
    if len(drawn) == 1:
        piece, dx, dy = own[0]
        if (dx, dy) != (0, 0):
            _game_root.refuse(
                f"unit_const {unit_const}'s only drawn piece {piece.file_name!r} sits at ({dx}, {dy}), "
                f"a shape unmeasured on classic art. Re-verify the classic draw-list rule against the .dat",
                "drawn at its anchor",
                kind="parts_dropped",
                subject=unit_const,
            )
        # A delta naming the standing graphic's own SLP (Flag M 720) keeps the standing graphic's row.
        return (graphic if piece.file_name == graphic.file_name else piece), None
    areas = [_classic_frame_area(graphics_dir, piece.file_name) for piece, _dx, _dy in own]
    body = drawn[areas.index(max(areas))]
    pieces: list[dict[str, object]] = []
    for item in sorted(drawn, key=lambda d: d[0]):
        _depth, unit_id, mx, my, piece, dx, dy = item
        pieces.append({
            "unit_id": unit_id,
            "file_name": piece.file_name,
            "angle_count": piece.angle_count,
            "frame_count": piece.frame_count,
            "dx": dx,
            "dy": dy,
            **({"mx": round(mx, 6), "my": round(my, 6)} if (mx, my) != (0.0, 0.0) else {}),
            **({"parent": True} if item is body else {}),
        })
    return body[4], pieces


def _resolve_modern_graphic(graphics: list, graphic_id: int, seen: set[int] | None = None):
    """Find the graphic actually worth rendering for graphic_id: itself if its
    file_name already looks modern, else the first delta descendant that
    does. See the module docstring's "Legacy shell graphics" section."""
    if seen is None:
        seen = set()
    if graphic_id is None or graphic_id < 0 or graphic_id >= len(graphics) or graphic_id in seen:
        return None
    seen.add(graphic_id)
    graphic = graphics[graphic_id]
    if graphic is None:
        return None
    if _looks_modern(graphic.file_name):
        return _hidden_body(graphics, graphic) or graphic
    for delta in _shell_deltas(graphics, graphic):
        resolved = _resolve_modern_graphic(graphics, delta.graphic_id, seen)
        if resolved is not None:
            return _top_layer_body(graphics, graphic, resolved)
    return None


def _resolve_all_modern_deltas(graphics: list, graphic_id: int) -> list[tuple[object, int, int]]:
    """Class-39-only counterpart to `_resolve_modern_graphic`: every modern
    delta descendant of graphic_id, each paired with its own delta offset --
    `[(graphic, 0, 0)]` alone if graphic_id already looks modern. See the
    module docstring's "Gates" section for why first-match is wrong here (it
    drops a corner pillar's flag). A single level of deltas is enough --
    measured zero deltas anywhere in class 39 point at a non-modern target,
    so this deliberately does not recurse the way `_resolve_modern_graphic`
    does."""
    if graphic_id is None or graphic_id < 0 or graphic_id >= len(graphics):
        return []
    graphic = graphics[graphic_id]
    if graphic is None:
        return []
    if _looks_modern(graphic.file_name):
        return [(graphic, 0, 0)]
    result = []
    for delta in _shell_deltas(graphics, graphic):
        dg_id = delta.graphic_id
        if dg_id is None or not (0 <= dg_id < len(graphics)):
            continue
        dg = graphics[dg_id]
        if dg is not None and _looks_modern(dg.file_name):
            result.append((dg, delta.offset_x, delta.offset_y))
    return result


def _resolve_gate_pieces(
    units: list, graphics: list, unit_const: int, unit
) -> list[tuple[int, object, int, int]] | None:
    """The composite pieces for a class-39 (gate-family) unit_const, as
    `(unit_id, graphic, dx, dy)` tuples in draw order, or None if nothing
    resolves. `dx, dy` are native-pixel offsets from the parent's own anchor,
    same convention as `_piece_screen_offset` below.

    Two sources, concatenated: the root's own `_resolve_all_modern_deltas`
    (a bare directional gate's already-modern middle graphic resolves to
    itself alone here; an X-state composite gate's legacy shell resolves to
    its full direct-delta piece list -- towers, middle, flags -- with no
    annexes involved at all), then each real building annex's own
    `_resolve_all_modern_deltas`, offset by `iso_screen(misplacement) + that
    delta's own offset` -- the same positioning rule
    `_piece_screen_offset` uses, generalized from "first delta" to "every
    delta". A corner-pillar const (e.g. 81) is not itself a gate but is
    class 39 and reached this same way when it is the unit being resolved
    directly, not just as an annex target.

    Deduped to at most one piece per distinct (dx, dy) offset, first-in-list
    wins -- the only class this affects is the four sea-gate consts, whose
    root deltas to "sides" and "...underwater" land on the same offset;
    "sides" is listed first and wins, "underwater" (which has no
    PLAYERCOLOR layer and is the submerged base, not a second real piece)
    drops."""
    standing = unit.standing_graphic
    root_graphic_id = standing[0] if standing else -1
    raw: list[tuple[int, object, int, int]] = [
        (unit_const, g, dx, dy)
        for g, dx, dy in _resolve_all_modern_deltas(graphics, root_graphic_id)
    ]

    building = unit.building
    if building is not None:
        for annex in building.annexes:
            if not (0 <= annex.unit_id < len(units)):
                continue
            annex_unit = units[annex.unit_id]
            if annex_unit is None:
                continue
            a_standing = annex_unit.standing_graphic
            a_graphic_id = a_standing[0] if a_standing else -1
            iso_dx = (annex.misplacement_x + annex.misplacement_y) * _NATIVE_HALF_W
            iso_dy = (annex.misplacement_y - annex.misplacement_x) * _NATIVE_HALF_H
            for g, ddx, ddy in _resolve_all_modern_deltas(graphics, a_graphic_id):
                raw.append((annex.unit_id, g, round(iso_dx + ddx), round(iso_dy + ddy)))

    seen_offsets: set[tuple[int, int]] = set()
    deduped: list[tuple[int, object, int, int]] = []
    for uid, g, dx, dy in raw:
        offset = (dx, dy)
        if offset in seen_offsets:
            continue
        seen_offsets.add(offset)
        deduped.append((uid, g, dx, dy))
    return deduped or None


# The .dat's own unit.type value for a creatable (trainable/buildable) unit --
# re-literalised here per this module's own "standalone genieutils script"
# convention rather than imported; descape/unit_rotation.py is the emitted
# field's authority and consumer.
_CREATABLE_TYPE = 70

# Trebuchet, packed and unpacked: mobile units the .dat types as buildings
# (type 80, not creatable) whose rotation is nonetheless a facing, not a
# shape variant. Mirrors unit_rotation._EXTRA_ANGLE_CONSTS exactly; kept as a
# literal copy for the same standalone-script reason as _CREATABLE_TYPE above.
_EXTRA_ANGLE_CONSTS: frozenset[int] = frozenset({42, 331, 1690, 1691})

_GATE_CLASS = 39


# HAND-VERIFIED against the real .dat (2026-08-29), per the module docstring's
# "Composite buildings" section -- NOT "every unit_const whose annexes
# resolve", which also catches gate consts (their corner-pillar annexes
# resolve through this same _resolve_modern_graphic walk too, confirmed while
# building this table; that is deliberately a separate follow-on, not built
# here). 2078 is a farm-family legacy shell with no modern replacement for its
# OWN standing_graphic, so it never reaches the pieces walk; 1893/1897 have the
# same shell but reach modern art through _ANNEX_TREE_SCOPE below.
_COMPOSITE_SCOPE: frozenset[int] = frozenset({
    71, 109, 141, 142, 2275, 2276, 2277,  # town centres (all ages/civs)
    1889, 1890, 2079, 2080,               # pastures
})

# unit_const -> each piece's depth slot [sx, sy], in emitted piece order: the
# footprint tile, as an offset from the footprint's low corner, whose moment in
# the depth walk paints that piece. Output of tools/measure_piece_slots.py
# (needs the real .sld art, so it is committed rather than derived here);
# re-verified by tests/test_unit_graphic_map.py's corpus slot test. 1890/2079/
# 2080 have a [1, 1] span, so every piece collapses onto the one tile.
#
# Town centres are not here: their slots differ by art set, so they are in
# _PIECE_SLOTS_BY_ART below (GH #48 Slice 2).
_PIECE_SLOTS: dict[int, list[list[int]]] = {
    1889: [[3, 0], [0, 3], [0, 2], [0, 1], [0, 3]],
    1890: [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
    2079: [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
    2080: [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
    # 1893/1897: _ANNEX_TREE_SCOPE, identical trees on a [4, 4] footprint.
    1893: [[3, 0], [3, 0], [3, 0], [2, 0], [3, 1], [1, 0], [3, 2], [1, 0], [3, 2], [0, 0], [3, 3],
           [1, 2], [0, 2], [0, 1], [0, 2], [0, 1], [0, 3], [0, 2], [0, 3], [0, 3], [0, 3], [0, 3],
           [0, 3], [0, 3], [0, 3]],
    1897: [[3, 0], [3, 0], [3, 0], [2, 0], [3, 1], [1, 0], [3, 2], [1, 0], [3, 2], [0, 0], [3, 3],
           [1, 2], [0, 2], [0, 1], [0, 2], [0, 1], [0, 3], [0, 2], [0, 3], [0, 3], [0, 3], [0, 3],
           [0, 3], [0, 3], [0, 3]],
}

# The town-centre consts of _COMPOSITE_SCOPE, whose slots are keyed by art set.
_TOWN_CENTRE_SCOPE: frozenset[int] = frozenset({71, 109, 141, 142, 2275, 2276, 2277})

# A gate's .dat name: family prefix, GT, orientation, state, material digits.
# descape/gate_orientation.py's _CODE_RE, copied: generators are standalone. Keep in step.
_GATE_CODE_RE = re.compile(r"^([PSCF]?)GT([ABCD])([ABCX])(\d*)$")

# The town centres the age techs neither upgrade nor target (TASK-205 Slice 2):
# the hidden Satrapy TCs, whose .dat lists the Dark Age annexes 618-620. The
# game upgrades those annex slots at each age, so _age_art() draws them per age.
_AGE_ART_SCOPE: frozenset[int] = frozenset({2275, 2276, 2277})

# Town-centre art set (its pieces' file names, in emitted order) -> each
# piece's depth slot, as _PIECE_SLOTS. Keyed by the whole set, not the parent
# file: the Persian age-2 back piece heads sets whose annexes differ, and they
# measure differently. Output of tools/measure_piece_slots.py.
_PIECE_SLOTS_BY_ART: dict[tuple[str, ...], list[list[int]]] = {
    (
        "b_afri_town_center_age2_main_x1",
        "b_afri_town_center_age2_back_x1",
        "b_afri_town_center_age2_center_x1",
        "b_afri_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_afri_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_afri_town_center_age2_center_x1",
        "b_afri_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_afri_town_center_age3_main_x1",
        "b_afri_town_center_age3_back_x1",
        "b_afri_town_center_age3_center_x1",
        "b_afri_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_afri_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_afri_town_center_age3_center_x1",
        "b_afri_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_afri_town_center_age4_main_x1",
        "b_afri_town_center_age4_back_x1",
        "b_afri_town_center_age4_center_x1",
        "b_afri_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_afri_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_afri_town_center_age4_center_x1",
        "b_afri_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ande_town_center_age2_main_x1",
        "b_ande_town_center_age2_back_x1",
        "b_ande_town_center_age2_center_x1",
        "b_ande_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ande_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_ande_town_center_age2_center_x1",
        "b_ande_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ande_town_center_age3_main_x1",
        "b_ande_town_center_age3_back_x1",
        "b_ande_town_center_age3_center_x1",
        "b_ande_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ande_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_ande_town_center_age3_center_x1",
        "b_ande_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ande_town_center_age4_main_x1",
        "b_ande_town_center_age4_back_x1",
        "b_ande_town_center_age4_center_x1",
        "b_ande_town_center_age4_front_x1",
    ): [[2, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ande_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_ande_town_center_age4_center_x1",
        "b_ande_town_center_age4_front_x1",
    ): [[2, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_archaic_town_center_age1_main_x1",
        "b_archaic_town_center_age1_back_x1",
        "b_archaic_town_center_age1_center_x1",
        "b_archaic_town_center_age1_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_archaic_town_center_age1_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_archaic_town_center_age1_center_x1",
        "b_archaic_town_center_age1_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_asia_town_center_age2_main_x1",
        "b_asia_town_center_age2_back_x1",
        "b_asia_town_center_age2_center_x1",
        "b_asia_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_asia_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_asia_town_center_age2_center_x1",
        "b_asia_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_asia_town_center_age3_main_x1",
        "b_asia_town_center_age3_back_x1",
        "b_asia_town_center_age3_center_x1",
        "b_asia_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_asia_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_asia_town_center_age3_center_x1",
        "b_asia_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_asia_town_center_age4_main_x1",
        "b_asia_town_center_age4_back_x1",
        "b_asia_town_center_age4_center_x1",
        "b_asia_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_asia_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_asia_town_center_age4_center_x1",
        "b_asia_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_ceas_town_center_age2_main_x1",
        "b_ceas_town_center_age2_back_x1",
        "b_ceas_town_center_age2_center_x1",
        "b_ceas_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ceas_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_ceas_town_center_age2_center_x1",
        "b_ceas_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ceas_town_center_age3_main_x1",
        "b_ceas_town_center_age3_back_x1",
        "b_ceas_town_center_age3_center_x1",
        "b_ceas_town_center_age3_front_x1",
    ): [[0, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ceas_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_ceas_town_center_age3_center_x1",
        "b_ceas_town_center_age3_front_x1",
    ): [[0, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_ceas_town_center_age4_main_x1",
        "b_ceas_town_center_age4_back_x1",
        "b_ceas_town_center_age4_center_x1",
        "b_ceas_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_ceas_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_ceas_town_center_age4_center_x1",
        "b_ceas_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_dark_town_center_age1_main_x1",
        "b_dark_town_center_age1_back_x1",
        "b_dark_town_center_age1_center_x1",
        "b_dark_town_center_age1_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_dark_town_center_age1_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_dark_town_center_age1_center_x1",
        "b_dark_town_center_age1_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_east_town_center_age2_main_x1",
        "b_east_town_center_age2_back_x1",
        "b_east_town_center_age2_center_x1",
        "b_east_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_east_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_east_town_center_age2_center_x1",
        "b_east_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_east_town_center_age3_main_x1",
        "b_east_town_center_age3_back_x1",
        "b_east_town_center_age3_center_x1",
        "b_east_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_east_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_east_town_center_age3_center_x1",
        "b_east_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_east_town_center_age4_main_x1",
        "b_east_town_center_age4_back_x1",
        "b_east_town_center_age4_center_x1",
        "b_east_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_east_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_east_town_center_age4_center_x1",
        "b_east_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_greek_town_center_age2_main_x1",
        "b_greek_town_center_age2_back_x1",
        "b_greek_town_center_age2_center_x1",
        "b_greek_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_greek_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_greek_town_center_age2_center_x1",
        "b_greek_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_greek_town_center_age3_main_x1",
        "b_greek_town_center_age3_back_x1",
        "b_greek_town_center_age3_center_x1",
        "b_greek_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_greek_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_greek_town_center_age3_center_x1",
        "b_greek_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_greek_town_center_age4_main_x1",
        "b_greek_town_center_age4_back_x1",
        "b_greek_town_center_age4_center_x1",
        "b_greek_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_greek_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_greek_town_center_age4_center_x1",
        "b_greek_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_indi_town_center_age2_main_x1",
        "b_indi_town_center_age2_back_x1",
        "b_indi_town_center_age2_center_x1",
        "b_indi_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_indi_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_indi_town_center_age2_center_x1",
        "b_indi_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_indi_town_center_age3_main_x1",
        "b_indi_town_center_age3_back_x1",
        "b_indi_town_center_age3_center_x1",
        "b_indi_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_indi_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_indi_town_center_age3_center_x1",
        "b_indi_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_indi_town_center_age4_main_x1",
        "b_indi_town_center_age4_back_x1",
        "b_indi_town_center_age4_center_x1",
        "b_indi_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_indi_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_indi_town_center_age4_center_x1",
        "b_indi_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_medi_town_center_age2_main_x1",
        "b_medi_town_center_age2_back_x1",
        "b_medi_town_center_age2_center_x1",
        "b_medi_town_center_age2_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_medi_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_medi_town_center_age2_center_x1",
        "b_medi_town_center_age2_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_medi_town_center_age3_main_x1",
        "b_medi_town_center_age3_back_x1",
        "b_medi_town_center_age3_center_x1",
        "b_medi_town_center_age3_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_medi_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_medi_town_center_age3_center_x1",
        "b_medi_town_center_age3_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_medi_town_center_age4_main_x1",
        "b_medi_town_center_age4_back_x1",
        "b_medi_town_center_age4_center_x1",
        "b_medi_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_medi_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_medi_town_center_age4_center_x1",
        "b_medi_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_meso_town_center_age2_main_x1",
        "b_meso_town_center_age2_back_x1",
        "b_meso_town_center_age2_center_x1",
        "b_meso_town_center_age2_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_meso_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_meso_town_center_age2_center_x1",
        "b_meso_town_center_age2_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_meso_town_center_age3_main_x1",
        "b_meso_town_center_age3_back_x1",
        "b_meso_town_center_age3_center_x1",
        "b_meso_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_meso_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_meso_town_center_age3_center_x1",
        "b_meso_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_meso_town_center_age4_main_x1",
        "b_meso_town_center_age4_back_x1",
        "b_meso_town_center_age4_center_x1",
        "b_meso_town_center_age4_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_meso_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_meso_town_center_age4_center_x1",
        "b_meso_town_center_age4_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_nors_town_center_age2_main_x1",
        "b_nors_town_center_age2_back_x1",
        "b_nors_town_center_age2_center_x1",
        "b_nors_town_center_age2_front_x1",
    ): [[2, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_nors_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_nors_town_center_age2_center_x1",
        "b_nors_town_center_age2_front_x1",
    ): [[2, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_nors_town_center_age3_main_x1",
        "b_nors_town_center_age3_back_x1",
        "b_nors_town_center_age3_center_x1",
        "b_nors_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_nors_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_nors_town_center_age3_center_x1",
        "b_nors_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_nors_town_center_age4_main_x1",
        "b_nors_town_center_age4_back_x1",
        "b_nors_town_center_age4_center_x1",
        "b_nors_town_center_age4_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_nors_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_nors_town_center_age4_center_x1",
        "b_nors_town_center_age4_front_x1",
    ): [[1, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_orie_town_center_age2_main_x1",
        "b_orie_town_center_age2_back_x1",
        "b_orie_town_center_age2_center_x1",
        "b_orie_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_orie_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_orie_town_center_age2_center_x1",
        "b_orie_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_orie_town_center_age3_main_x1",
        "b_orie_town_center_age3_back_x1",
        "b_orie_town_center_age3_center_x1",
        "b_orie_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_orie_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_orie_town_center_age3_center_x1",
        "b_orie_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_orie_town_center_age4_main_x1",
        "b_orie_town_center_age4_back_x1",
        "b_orie_town_center_age4_center_x1",
        "b_orie_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_orie_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_orie_town_center_age4_center_x1",
        "b_orie_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_persian_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_persian_town_center_age2_center_x1",
        "b_persian_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_persian_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_persian_town_center_age3_center_x1",
        "b_persian_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_persian_town_center_age3_main_x1",
        "b_persian_town_center_age3_back_x1",
        "b_persian_town_center_age3_center_x1",
        "b_persian_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_persian_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_persian_town_center_age4_center_x1",
        "b_persian_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_persian_town_center_age4_main_x1",
        "b_persian_town_center_age4_back_x1",
        "b_persian_town_center_age4_center_x1",
        "b_persian_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_puru_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_puru_town_center_age2_center_x1",
        "b_puru_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_puru_town_center_age2_main_x1",
        "b_puru_town_center_age2_back_x1",
        "b_puru_town_center_age2_center_x1",
        "b_puru_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_puru_town_center_age3_Main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_puru_town_center_age3_Center_x1",
        "b_puru_town_center_age3_Front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_puru_town_center_age3_Main_x1",
        "b_puru_town_center_age3_Back_x1",
        "b_puru_town_center_age3_Center_x1",
        "b_puru_town_center_age3_Front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_puru_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_puru_town_center_age4_Center_x1",
        "b_puru_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_puru_town_center_age4_main_x1",
        "b_puru_town_center_age4_back_x1",
        "b_puru_town_center_age4_Center_x1",
        "b_puru_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_seas_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_seas_town_center_age2_center_x1",
        "b_seas_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_seas_town_center_age2_main_x1",
        "b_seas_town_center_age2_back_x1",
        "b_seas_town_center_age2_center_x1",
        "b_seas_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_seas_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_seas_town_center_age3_center_x1",
        "b_seas_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_seas_town_center_age3_main_x1",
        "b_seas_town_center_age3_back_x1",
        "b_seas_town_center_age3_center_x1",
        "b_seas_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_seas_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_seas_town_center_age4_center_x1",
        "b_seas_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_seas_town_center_age4_main_x1",
        "b_seas_town_center_age4_back_x1",
        "b_seas_town_center_age4_center_x1",
        "b_seas_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_slav_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_slav_town_center_age2_center_x1",
        "b_slav_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_slav_town_center_age2_main_x1",
        "b_slav_town_center_age2_back_x1",
        "b_slav_town_center_age2_center_x1",
        "b_slav_town_center_age2_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_slav_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_slav_town_center_age3_center_x1",
        "b_slav_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_slav_town_center_age3_main_x1",
        "b_slav_town_center_age3_back_x1",
        "b_slav_town_center_age3_center_x1",
        "b_slav_town_center_age3_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_slav_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_slav_town_center_age4_center_x1",
        "b_slav_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_slav_town_center_age4_main_x1",
        "b_slav_town_center_age4_back_x1",
        "b_slav_town_center_age4_center_x1",
        "b_slav_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_thracian_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_thracian_town_center_age2_center_x1",
        "b_thracian_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_thracian_town_center_age2_main_x1",
        "b_thracian_town_center_age2_back_x1",
        "b_thracian_town_center_age2_center_x1",
        "b_thracian_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_thracian_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_thracian_town_center_age3_center_x1",
        "b_thracian_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_thracian_town_center_age3_main_x1",
        "b_thracian_town_center_age3_back_x1",
        "b_thracian_town_center_age3_center_x1",
        "b_thracian_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_thracian_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_thracian_town_center_age4_center_x1",
        "b_thracian_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_thracian_town_center_age4_main_x1",
        "b_thracian_town_center_age4_back_x1",
        "b_thracian_town_center_age4_center_x1",
        "b_thracian_town_center_age4_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_west_town_center_age2_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_west_town_center_age2_center_x1",
        "b_west_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_west_town_center_age2_main_x1",
        "b_west_town_center_age2_back_x1",
        "b_west_town_center_age2_center_x1",
        "b_west_town_center_age2_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_west_town_center_age3_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_west_town_center_age3_center_x1",
        "b_west_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_west_town_center_age3_main_x1",
        "b_west_town_center_age3_back_x1",
        "b_west_town_center_age3_center_x1",
        "b_west_town_center_age3_front_x1",
    ): [[1, 2], [0, 3], [0, 3], [0, 3]],
    (
        "b_west_town_center_age4_main_x1",
        "b_persian_town_center_age2_back_x1",
        "b_west_town_center_age4_center_x1",
        "b_west_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
    (
        "b_west_town_center_age4_main_x1",
        "b_west_town_center_age4_back_x1",
        "b_west_town_center_age4_center_x1",
        "b_west_town_center_age4_front_x1",
    ): [[0, 3], [0, 3], [0, 3], [0, 3]],
}

# Native-pixel iso half-dimensions, mirroring descape.unit_sprites.
# NATIVE_TILE_W (96) // 2 and // 2 again -- kept as literals rather than an
# import so this stays a standalone genieutils script.
_NATIVE_HALF_W = 48
_NATIVE_HALF_H = 24


def _piece_screen_offset(mx: float, my: float, piece_graphic) -> tuple[int, int]:
    """Native-pixel (dx, dy) an annex piece paints at, relative to the
    parent's own anchor: `iso_screen(misplacement) + graphic.deltas[0].offset`
    -- see the module docstring's "Composite buildings" section. The offset
    survives untouched when the piece graphic carries no delta (pastures); it
    cancels to (0, 0) when it does (town centres), which is the whole reason
    the art carries a null delta there at all."""
    iso_dx = (mx + my) * _NATIVE_HALF_W
    iso_dy = (my - mx) * _NATIVE_HALF_H
    if piece_graphic.deltas:
        iso_dx += piece_graphic.deltas[0].offset_x
        iso_dy += piece_graphic.deltas[0].offset_y
    return round(iso_dx), round(iso_dy)


def _resolve_pieces(
    units: list, graphics: list, unit_const: int, parent_graphic,
    annex_upgrades: dict[int, int] | None = None,
) -> list[dict[str, object]] | None:
    """The composite `pieces` list for unit_const, depth-sorted (main -> back
    -> center -> front for a town centre), or None if unit_const is out of
    scope or has no resolvable annex. `parent_graphic` is the already-resolved
    graphic the caller is about to emit as the entry's own five fields; it
    becomes pieces[0]'s data at (dx, dy) = (0, 0), since a const's own art has
    zero misplacement by definition -- the parent piece is drawn like any
    other, just at its own depth slot rather than appended as an "extra".

    `annex_upgrades` maps an annex unit_id to the one drawn instead (GH #48
    Slice 2): a Feudal-age town centre (71) still lists the Dark Age annexes
    618-620 in the .dat, and the age techs upgrade those to 614-616 at the
    same age, so its pieces are resolved through the same age table."""
    if unit_const not in _COMPOSITE_SCOPE:
        return None
    building = units[unit_const].building
    annex_upgrades = annex_upgrades or {}
    pieces = [
        (0.0, {
            "unit_id": unit_const,
            "file_name": parent_graphic.file_name,
            "angle_count": parent_graphic.angle_count,
            "frame_count": parent_graphic.frame_count,
            "dx": 0,
            "dy": 0,
            "mx": 0.0,
            "my": 0.0,
            "parent": True,
        })
    ]
    for annex in building.annexes:
        annex_id = annex_upgrades.get(annex.unit_id, annex.unit_id)
        if not (0 <= annex_id < len(units)):
            continue
        annex_unit = units[annex_id]
        if annex_unit is None:
            continue
        standing = annex_unit.standing_graphic
        graphic_id = standing[0] if standing else -1
        piece_graphic = _resolve_modern_graphic(graphics, graphic_id)
        if piece_graphic is None:
            continue
        dx, dy = _piece_screen_offset(annex.misplacement_x, annex.misplacement_y, piece_graphic)
        depth = annex.misplacement_y - annex.misplacement_x
        pieces.append((depth, {
            "unit_id": annex_id,
            "file_name": piece_graphic.file_name,
            "angle_count": piece_graphic.angle_count,
            "frame_count": piece_graphic.frame_count,
            "dx": dx,
            "dy": dy,
            "mx": round(float(annex.misplacement_x), 6),
            "my": round(float(annex.misplacement_y), 6),
        }))

    if len(pieces) < 2:
        _game_root.refuse(
            f"_COMPOSITE_SCOPE includes {unit_const} but its annexes no longer "
            f"resolve to any modern piece -- re-verify against the .dat rather "
            f"than silently dropping the composite",
            "drawn without its annexes",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    pieces.sort(key=lambda dp: dp[0])
    result = [p for _, p in pieces]
    # Keyed on scope membership, never on "has pieces": gates and walls carry
    # pieces too, and deliberately no slot.
    if unit_const in _TOWN_CENTRE_SCOPE:
        key: object = tuple(str(p["file_name"]) for p in result)
        slots = _PIECE_SLOTS_BY_ART.get(key)
        table = "_PIECE_SLOTS_BY_ART"
    else:
        key = unit_const
        slots = _PIECE_SLOTS.get(unit_const)
        table = "_PIECE_SLOTS"
    if slots is None or len(slots) != len(result):
        _game_root.refuse(
            f"{table} has {'no' if slots is None else len(slots)} slot(s) for "
            f"{key!r} (_COMPOSITE_SCOPE const {unit_const}), which emits {len(result)} "
            f"pieces -- re-run tools/measure_piece_slots.py and commit its table",
            "drawn without its annexes",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    for piece, slot in zip(result, slots, strict=True):
        piece["slot"] = list(slot)
    return result


# HAND-VERIFIED against the real .dat (2026-09-21, GH #66): the placeable
# Pasture consts, whose own standing_graphic is the Farm-family FARM0NNG shell
# but whose annex TREE carries the hut, posts and fences. See _resolve_annex_tree.
_ANNEX_TREE_SCOPE: frozenset[int] = frozenset({1893, 1897})

# The hut (1890's own graphic) supplies the entry's top-level fields.
_ANNEX_TREE_PARENT_UNIT = 1890

# The fence shell, a legacy graphic in AoE2; Return of Rome gives it the farm
# sprite b_all_farm_x1 (2026-10-17), which is not a pasture piece. Never emitted.
_ANNEX_TREE_SHELL_UNIT = 2078

# Pieces an in-scope root must yield: hut + 4 posts + 4 edges x 5 fences.
_ANNEX_TREE_PIECE_COUNT = 25


def _resolve_annex_tree(units: list, graphics: list, unit_const: int):
    """(parent_graphic, pieces) for an _ANNEX_TREE_SCOPE const, pieces
    depth-sorted like _resolve_pieces(), or None when a lenient guard fired.

    A DFS over building.annexes, summing misplacement down the tree: every
    node whose OWN standing_graphic resolves modern emits a piece at the summed
    misplacement; the fence shell 2078 (_ANNEX_TREE_SHELL_UNIT) emits nothing
    but its annexes still walk. Unlike a town centre, the parent is an annex's art (1890's
    hut), not the const's own. Every piece but the hut is `seeded`: its
    variant is picked per placed unit, not by the root's rotation."""
    found: list[tuple[int, float, float, object]] = []

    def walk(uid: int, mx: float, my: float, path: frozenset[int]) -> None:
        unit = units[uid]
        if unit is None:
            return
        if uid not in (unit_const, _ANNEX_TREE_SHELL_UNIT):
            standing = unit.standing_graphic
            graphic = _resolve_modern_graphic(graphics, standing[0] if standing else -1)
            if graphic is not None:
                found.append((uid, round(mx, 6), round(my, 6), graphic))
        if unit.building is None:
            return
        for annex in unit.building.annexes:
            child = annex.unit_id
            # Per-path guard: identical sibling annexes (four 1888 posts) must all walk.
            if not (0 <= child < len(units)) or child in path:
                continue
            walk(child, mx + annex.misplacement_x, my + annex.misplacement_y, path | {child})

    walk(unit_const, 0.0, 0.0, frozenset({unit_const}))
    if len(found) != _ANNEX_TREE_PIECE_COUNT:
        _game_root.refuse(
            f"_ANNEX_TREE_SCOPE const {unit_const} yields {len(found)} pieces, not "
            f"{_ANNEX_TREE_PIECE_COUNT} -- re-verify its annex tree against the .dat",
            "drawn without its annex tree: as its own graphic, or not at all where that is a legacy shell",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    parents = [f for f in found if f[0] == _ANNEX_TREE_PARENT_UNIT]
    if len(parents) != 1:
        _game_root.refuse(
            f"_ANNEX_TREE_SCOPE const {unit_const} has {len(parents)} "
            f"{_ANNEX_TREE_PARENT_UNIT} hut pieces, expected exactly 1",
            "drawn without its annex tree: as its own graphic, or not at all where that is a legacy shell",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    pieces = []
    for uid, mx, my, graphic in found:
        dx, dy = _piece_screen_offset(mx, my, graphic)
        is_parent = uid == _ANNEX_TREE_PARENT_UNIT
        pieces.append((my - mx, {
            "unit_id": uid,
            "file_name": graphic.file_name,
            "angle_count": graphic.angle_count,
            "frame_count": graphic.frame_count,
            "dx": dx,
            "dy": dy,
            "mx": float(mx),
            "my": float(my),
            **({"parent": True} if is_parent else {"seeded": True}),
        }))
    pieces.sort(key=lambda dp: dp[0])
    result = [p for _, p in pieces]
    slots = _PIECE_SLOTS.get(unit_const)
    if slots is None or len(slots) != len(result):
        _game_root.refuse(
            f"_PIECE_SLOTS has {'no' if slots is None else len(slots)} slot(s) for "
            f"_ANNEX_TREE_SCOPE const {unit_const}, which emits {len(result)} pieces -- "
            f"re-run tools/measure_piece_slots.py and commit its table",
            "drawn without its annex tree: as its own graphic, or not at all where that is a legacy shell",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    for piece, slot in zip(result, slots, strict=True):
        piece["slot"] = list(slot)
    return parents[0][3], result


# unit_const -> the delta graphic_id that holds the real BODY, for consts whose
# standing_graphic is a modern-named DECORATION rather than the structure
# itself. _resolve_modern_graphic below only guards against LEGACY shells: it
# returns the standing graphic untouched as soon as its file_name looks modern,
# which is wrong when that modern name is an overlay.
#
# All three entries here are the same case, read off the .dat 2026-08-27:
# standing_graphic is b_dark_wall_palisade_flag_x1, an animated flag
# (sequence_type 3, frame_count 90, frame_duration 0.044), whose .sld
# carries MAIN layers on only frames 180-269 -- i.e. art for ONE of the
# five wall shapes, the tall tower the flag actually sits on. The wall
# body is a delta hanging off it, static
# (sequence_type 2, frame_count 1) with all five shape frames present.
# Rendering the shell therefore drew a floating flag at one rotation and
# nothing at the other four.
#
# 788's shell has TWO static deltas. 6595 b_scen_wall_sea_x1 is the pick
# because it carries a PLAYERCOLOR layer and the same 5-variant shape
# signature as every other confirmed wall body (a 56x104 narrow column at
# variant 4); 6593 b_scen_wall_sea_underwater_x1 has no PLAYERCOLOR and is the
# submerged base, a second composite piece rather than the body.
#
# HAND-VERIFIED, and deliberately not a heuristic. Both candidate automatic
# gates were measured and rejected: `sequence_type == 3` plus a static
# same-angle_count delta also catches 8 p_bolt_fire_x1 projectile consts, where
# the flaming graphic is plausibly the right one; and thresholding on .sld MAIN
# coverage would put sprite decoding inside this generator, which is
# standalone-genieutils on purpose. A direct .sld-coverage scan bounds the real
# defect at these 3 consts out of 2,307, so an override table is both
# sufficient and auditable.
#
# The retarget only picks the entry's top-level graphic. The flag, and 788's
# submerged base, come back as composite pieces via _resolve_wall_pieces below
# (2026-09-02 wall-flag plan): the body stays the parent, so a consumer that
# ignores `pieces` still draws the wall.
_BODY_GRAPHIC_OVERRIDES: dict[int, int] = {
    72: 587,    # Palisade Wall        -> b_dark_wall_palisade_x1
    119: 605,   # Fortified Palisade   -> b_scen_wall_palisade_fortified_x1
    788: 6595,  # Sea Wall             -> b_scen_wall_sea_x1
}

# Fish draw their `_underwater` body, never the standing splash; see the
# module docstring's "Fish bodies" section. 451 is the hidden second Marlin.
_UNDERWATER_BODY_CONSTS = frozenset({53, 61, 69, 450, 451, 455, 456, 457, 458, 1141, 2625})
_UNDERWATER_SUFFIX = "_underwater_x1"
# Body file_name -> first frame with the whole body in view (Marlin's frames 0-4
# hold no ink, 5-6 a few px). Hand-measured, since this script decodes no .sld.
_BODY_FRAME_OFFSETS: dict[str, int] = {"a_fish_marlin1_underwater_x1": 7}


def _underwater_body(graphics: list, unit_const: int, splash):
    """(body graphic, dx, dy): the one `_underwater` delta of a fish's splash
    graphic and that delta's own offset, the body checked to keep the splash's
    angle and frame layout so rotation and variants mean the same. None when a
    lenient guard fired."""
    deltas = [
        d for d in splash.deltas
        if d.graphic_id is not None and 0 <= d.graphic_id < len(graphics)
        and graphics[d.graphic_id] is not None
        and (graphics[d.graphic_id].file_name or "").endswith(_UNDERWATER_SUFFIX)
    ]
    bodies = [graphics[d.graphic_id] for d in deltas]
    if len(bodies) != 1:
        _game_root.refuse(
            f"fish {unit_const}'s splash {splash.file_name!r} has {len(bodies)} "
            f"{_UNDERWATER_SUFFIX} deltas, expected exactly 1 -- re-verify "
            f"_UNDERWATER_BODY_CONSTS against the .dat",
            "not drawn: its standing graphic is only the surface splash",
            kind="not_drawn",
            subject=unit_const,
        )
        return None
    body = bodies[0]
    if (body.angle_count, body.frame_count) != (splash.angle_count, splash.frame_count):
        _game_root.refuse(
            f"fish {unit_const}'s body {body.file_name!r} has angle/frame counts "
            f"{(body.angle_count, body.frame_count)}, its splash "
            f"{(splash.angle_count, splash.frame_count)} -- variant structure changed",
            "not drawn: its standing graphic is only the surface splash",
            kind="not_drawn",
            subject=unit_const,
        )
        return None
    return body, int(deltas[0].offset_x), int(deltas[0].offset_y)


def _resolve_wall_pieces(
    graphics: list, unit_const: int, shell, body_id: int
) -> list[dict[str, object]] | None:
    """The composite pieces for a _BODY_GRAPHIC_OVERRIDES const: every modern
    delta of the decoration shell in .dat list order at its own offset, with
    the shell itself (the flag) placed by its `graphic_id == -1` delta, the
    engine's slot for the parent graphic. 72 gives body -> flag at (0, -40),
    119 the same at (0, -60), 788 underwater -> body -> flag at (0, -60).
    At (0, 0) the flag's pole base sits on the ground anchor, mid-wall (GH #51).

    Not the gate helpers: their one-piece-per-offset dedupe would collapse
    the body pieces, which all sit at (0, 0). unit_id is unit_const on every
    piece, so the parent is marked on the body explicitly. None when a lenient
    guard fired: the body is then drawn alone."""
    shell_piece = {
        "unit_id": unit_const,
        "file_name": shell.file_name,
        "angle_count": shell.angle_count,
        "frame_count": shell.frame_count,
    }
    slots = [d for d in shell.deltas if d.graphic_id == -1]
    if len(slots) != 1:
        _game_root.refuse(
            f"decoration shell {shell.file_name!r} (unit_const {unit_const}) has "
            f"{len(slots)} graphic_id -1 deltas, expected exactly 1 to place it by",
            "drawn as its body alone",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    pieces: list[dict[str, object]] = []
    for delta in shell.deltas:
        dg_id = delta.graphic_id
        if dg_id == -1:
            pieces.append({**shell_piece, "dx": delta.offset_x, "dy": delta.offset_y})
            continue
        if dg_id is None or not (0 <= dg_id < len(graphics)):
            continue
        dg = graphics[dg_id]
        if dg is None or not _looks_modern(dg.file_name):
            continue
        pieces.append({
            "unit_id": unit_const,
            "file_name": dg.file_name,
            "angle_count": dg.angle_count,
            "frame_count": dg.frame_count,
            "dx": delta.offset_x,
            "dy": delta.offset_y,
            **({"parent": True} if dg_id == body_id else {}),
        })
    for piece in pieces:
        # Same guard as the gate branch's angle_count == 1, inverted: a wall
        # piece that stops being a 5-shape variant graphic is a real .dat change.
        if piece["angle_count"] != 5:
            _game_root.refuse(
                f"wall piece {piece['file_name']!r} (unit_const {unit_const}) has "
                f"angle_count {piece['angle_count']}, not 5 -- re-verify "
                f"_BODY_GRAPHIC_OVERRIDES against the .dat",
                "drawn as its body alone",
                kind="parts_dropped",
                subject=unit_const,
            )
            return None
    return pieces


# The .dat layer of every ship hull and sail graphic.
_SHELL_DELTA_LAYER = 20


def _resolve_shell_delta_pieces(
    graphics: list, unit_const: int, unit_type: int, shell, hull
) -> list[dict[str, object]] | None:
    """The composite pieces for a legacy shell with two or more DIRECT modern
    deltas (a ship: hull, then its sails), in .dat delta order at each
    delta's own offset, or None for fewer. `hull` is the graphic
    `_resolve_modern_graphic` picked and the caller emits as the entry's
    top-level fields; it must be the first piece, which is marked parent.
    Also None when a lenient guard fired: the hull is then drawn alone.

    No one-piece-per-offset dedupe, unlike the gate helper: five of the
    Galleon's sails share (0, -25). unit_id is unit_const on every piece, as
    for a wall. See the module docstring's "Ship sails" section."""
    deltas = [
        d for d in _shell_deltas(graphics, shell)
        if d.graphic_id is not None and 0 <= d.graphic_id < len(graphics)
        and graphics[d.graphic_id] is not None
        and _looks_modern(graphics[d.graphic_id].file_name)
    ]
    if len(deltas) < 2 or ((_SLP_ART or _NAMED_SLP) and unit_type != _CREATABLE_TYPE):
        # A classic or AoE:DE building is _classic_pieces()'s where its game's draw lists are measured, else its body draws alone.
        return None
    if graphics[deltas[0].graphic_id] is not hull:
        _game_root.refuse(
            f"unit_const {unit_const}'s shell {shell.file_name!r} lists "
            f"{graphics[deltas[0].graphic_id].file_name!r} first, but its resolved "
            f"graphic is {hull.file_name!r}. The parent piece must be the entry's own",
            f"drawn as {hull.file_name!r} alone",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    if unit_type != _CREATABLE_TYPE:
        _game_root.refuse(
            f"unit_const {unit_const} (type {unit_type}) has a multi-delta legacy "
            f"shell {shell.file_name!r} but is not type {_CREATABLE_TYPE}, so its pieces "
            f"would not dispatch on a facing. Re-verify the ship-sail rule against the .dat",
            f"drawn as {hull.file_name!r} alone",
            kind="parts_dropped",
            subject=unit_const,
        )
        return None
    pieces: list[dict[str, object]] = []
    for delta in deltas:
        dg = graphics[delta.graphic_id]
        if dg.layer != _SHELL_DELTA_LAYER or delta.display_angle != -1:
            _game_root.refuse(
                f"shell delta {dg.file_name!r} (unit_const {unit_const}) is layer "
                f"{dg.layer}, display_angle {delta.display_angle}, not layer "
                f"{_SHELL_DELTA_LAYER} at every angle (-1). Re-verify the ship-sail "
                f"rule against the .dat",
                f"drawn as {hull.file_name!r} alone",
                kind="parts_dropped",
                subject=unit_const,
            )
            return None
        pieces.append({
            "unit_id": unit_const,
            "file_name": dg.file_name,
            "angle_count": dg.angle_count,
            "frame_count": dg.frame_count,
            "dx": delta.offset_x,
            "dy": delta.offset_y,
            **({} if pieces else {"parent": True}),
        })
    return pieces


# Consts whose standing graphic is a particle effect and gets an entry: the butterflies,
# the seagulls, Smoke and the Flames, their hidden twins SMOKE 902 and FLAME1-4 939-942
# (the same graphics and effects), and the waterfalls WFALL 896, 1635 and SWFALL 2598.
# An allowlist; see the module docstring's "Particle effects".
_PARTICLE_CONSTS: frozenset[int] = frozenset({
    303, 1308, 1333, 1334, 1335, 1336, 1608, 1609, 1610,
    902, 939, 940, 941, 942,
    896, 1635, 2598,
})

# Every effect key a _PARTICLE_CONSTS effect may carry: drawn by descape.particle_art,
# accepted as measured (Layer "Terrain", see "Particle effects"), or timing only,
# which a static first frame cannot show.
_PARTICLE_EFFECT_KEYS: frozenset[str] = frozenset({
    "AtlasFile", "ImageFirst", "ImageCount", "ImageAngles", "Scale", "FlipH", "Layer",
    "Type", "Timer", "Duration", "Duration1", "Duration2", "StartMode", "StartDuration",
    "StopMode", "StopDuration", "StartDelay1", "StartDelay2", "IsPersistent", "DisplayInFog",
    "IsFire",
})


def _image_angles(effect: dict) -> int | None:
    """ImageAngles (1 when absent), or None unless it is an int >= 1 dividing
    an int ImageCount: descape.particle_art.image_angles()'s rule."""
    angles, count = effect.get("ImageAngles", 1), effect.get("ImageCount")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (angles, count)):
        return None
    return angles if angles >= 1 and count % angles == 0 else None


def _particle_entry(
    unit_const: int, graphic, particles_dir: Path, unit_type: int | None = None,
) -> dict[str, object] | None:
    """The entry for a _PARTICLE_CONSTS const: its effect's stem as file_name
    and the effect's Scale as art_scale. An effect with ImageAngles n > 1
    gets angle_count n and frame_count ImageCount / n, so the variant dispatch
    lands on each run's first frame, plus the variant fields the .sld path
    gives a non-creatable `unit_type`. Fails rather than skips, since the
    allowlist is a promise that descape.particle_art can draw the effect;
    None (skipped) only when lenient."""
    name = graphic.particle_effect_name
    path = particles_dir / f"{name}.json"
    try:
        effect = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        _game_root.refuse(
            f"particle const {unit_const}'s effect {name!r} is unreadable at {path}: {exc}",
            "not drawn",
            kind="not_drawn",
            subject=unit_const,
        )
        return None
    scale = effect.get("Scale")
    unknown = sorted(set(effect) - _PARTICLE_EFFECT_KEYS)
    angles = _image_angles(effect) if "ImageAngles" in effect else 1
    if (
        not name or not effect.get("AtlasFile") or angles is None
        or isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0
        or not isinstance(effect.get("FlipH", False), bool) or unknown
        or effect.get("Layer", "Terrain") != "Terrain"
    ):
        _game_root.refuse(
            f"particle const {unit_const}'s effect {name!r} needs an AtlasFile, a "
            f"positive Scale, any ImageAngles an int >= 1 dividing ImageCount, a bool "
            f"FlipH, any Layer \"Terrain\" and only known keys to be "
            f"drawn; it has {sorted(effect)}, unknown {unknown}. "
            f"Re-verify _PARTICLE_CONSTS",
            "not drawn",
            kind="not_drawn",
            subject=unit_const,
        )
        return None
    entry: dict[str, object] = {
        "graphic_id": graphic.id,
        "file_name": name,
        "angle_count": angles,
        "mirroring_mode": 0,
        "frame_count": int(effect["ImageCount"]) // angles if angles > 1 else 1,
        "particle": True,
        "art_scale": float(scale),
    }
    if angles > 1 and unit_type != _CREATABLE_TYPE:
        entry["rotation_is_variant"] = True
        entry["variant_count"] = angles
    return entry


def _body_delta_positions(units: list, graphics: list) -> dict[int, int]:
    """unit_const -> the index, in its decoration shell's `deltas`, of the
    body `_BODY_GRAPHIC_OVERRIDES` names on the Gaia table. Every other civ's
    body is the delta at that same position in ITS shell (GH #48), so the
    hand-verified table stays a Gaia graphic id and the per-civ body is derived
    by relationship rather than listed."""
    positions: dict[int, int] = {}
    for unit_const, override_id in _BODY_GRAPHIC_OVERRIDES.items():
        unit = units[unit_const]
        standing = unit.standing_graphic if unit is not None else (-1,)
        shell = graphics[standing[0]] if 0 <= standing[0] < len(graphics) else None
        body = graphics[override_id] if 0 <= override_id < len(graphics) else None
        if body is None or not body.file_name:
            _game_root.refuse(
                f"_BODY_GRAPHIC_OVERRIDES[{unit_const}] = {override_id} does not "
                f"resolve to a named graphic in this .dat -- re-verify it rather "
                f"than dropping it silently",
                "not drawn: its standing graphic is only a decoration over that body",
                kind="not_drawn",
                subject=unit_const,
            )
            continue
        # Loud on purpose: a shell that stops being a decoration is a real
        # change in the .dat, not something to absorb quietly.
        ids = [] if shell is None else [d.graphic_id for d in shell.deltas]
        if ids.count(override_id) != 1:
            _game_root.refuse(
                f"_BODY_GRAPHIC_OVERRIDES[{unit_const}] = {override_id} is no longer "
                f"exactly one delta of standing graphic {standing[0]} -- "
                f"re-verify against the .dat",
                "not drawn: its standing graphic is only a decoration over that body",
                kind="not_drawn",
                subject=unit_const,
            )
            continue
        positions[unit_const] = ids.index(override_id)
    return positions


def _garrison_flags(unit, graphics: list, unit_const: int) -> list[dict[str, object]]:
    """The `garrison_flags` items for one unit: one piece-shaped dict per
    delta of its garrison shell, in .dat order, or [] when it has none. Fails
    loudly on a shell outside the measured shape (module docstring, "Garrison
    flags"), since the renderer draws each item as one static frame-0 piece."""
    creatable = unit.creatable
    shell_id = -1 if creatable is None else creatable.garrison_graphic
    if shell_id is None or shell_id < 0:
        return []
    shell = graphics[shell_id] if shell_id < len(graphics) else None
    if shell is None or _looks_modern(shell.file_name) or not 1 <= len(shell.deltas) <= 2:
        _game_root.refuse(
            f"unit_const {unit_const}'s garrison graphic {shell_id} is not a legacy shell with "
            f"1 or 2 deltas -- re-verify the garrison flag rule against the .dat",
            "drawn without garrison flags",
            kind="no_garrison_flags",
            subject=unit_const,
        )
        return []
    flags: list[dict[str, object]] = []
    for delta in shell.deltas:
        dg_id = delta.graphic_id
        flag = graphics[dg_id] if dg_id is not None and 0 <= dg_id < len(graphics) else None
        if (
            delta.display_angle != -1 or flag is None or not _looks_modern(flag.file_name)
            or flag.deltas or flag.angle_count != 1
        ):
            _game_root.refuse(
                f"unit_const {unit_const}'s garrison shell {shell_id} has a delta to {dg_id} at "
                f"display_angle {delta.display_angle}, not a delta-free one-angle modern graphic "
                f"at every angle (-1) -- re-verify the garrison flag rule against the .dat",
                "drawn without garrison flags",
                kind="no_garrison_flags",
                subject=unit_const,
            )
            return []
        flags.append({
            "unit_id": unit_const,
            "file_name": flag.file_name,
            "angle_count": 1,
            "frame_count": flag.frame_count,
            "dx": delta.offset_x,
            "dy": delta.offset_y,
        })
    return flags


def _entry_for(
    units: list, graphics: list, graphics_dir: Path, unit_const: int,
    body_positions: dict[int, int],
    annex_upgrades: dict[int, dict[int, int]] | None = None,
    particles_dir: Path | None = None,
) -> tuple[dict[str, object] | None, str]:
    """(entry, kind) for one const of one civ's unit table: the entry this
    script emits for it, or None with `kind` naming the skip reason. `kind` is
    otherwise "gate", "tree", "override", "underwater", "shell_deltas",
    "draw_list", "particle", "composite" or "plain". Run for
    every civ (GH #48), so nothing in here may read a Gaia-only fact.
    `annex_upgrades` is `_annex_upgrades()`'s table, keyed by composite const.
    `particles_dir` is the install's particle folder; without it the
    _PARTICLE_CONSTS are skipped like any other legacy graphic. Every entry
    then carries the unit's own `garrison_flags`, when it has any."""
    entry, kind = _graphic_entry_for(
        units, graphics, graphics_dir, unit_const, body_positions, annex_upgrades, particles_dir
    )
    if entry is not None:
        flags = _garrison_flags(units[unit_const], graphics, unit_const)
        if flags:
            entry["garrison_flags"] = flags
    return entry, kind


def _graphic_entry_for(
    units: list, graphics: list, graphics_dir: Path, unit_const: int,
    body_positions: dict[int, int],
    annex_upgrades: dict[int, dict[int, int]] | None,
    particles_dir: Path | None,
) -> tuple[dict[str, object] | None, str]:
    """_entry_for()'s entry before its garrison flags: every graphic branch."""
    unit = units[unit_const]
    if unit is None:
        return None, "no_unit"
    standing = unit.standing_graphic
    graphic_id = standing[0] if standing else -1

    if unit.class_ == _GATE_CLASS and _CLASSIC_DRAW_LISTS and graphic_id is not None and 0 <= graphic_id < len(graphics):
        classic = None if graphics[graphic_id] is None else _classic_pieces(
            units, graphics, graphics_dir, unit_const, graphics[graphic_id], (annex_upgrades or {}).get(unit_const)
        )
        if classic is not None and classic[1] is not None:
            body, classic_pieces = classic
            turning = [p["file_name"] for p in classic_pieces if p["angle_count"] != 1]
            if turning:
                _game_root.refuse(
                    f"class-39 pieces {turning} (unit_const {unit_const}) have an angle_count other than 1. "
                    f"Gate pieces are assumed non-rotating; re-verify the gate section against the .dat",
                    "not drawn",
                    kind="not_drawn",
                    subject=unit_const,
                )
                return None, "gate_no_modern_replacement"
            return {
                "graphic_id": body.id,
                "file_name": body.file_name,
                "angle_count": body.angle_count,
                "mirroring_mode": body.mirroring_mode,
                "frame_count": body.frame_count,
                "pieces": classic_pieces,
                "delta_pieces": True,
            }, "gate"

    if unit.class_ == _GATE_CLASS:
        gate_pieces = _resolve_gate_pieces(units, graphics, unit_const, unit)
        if gate_pieces is None:
            return None, "gate_no_modern_replacement"
        for _, piece_graphic, _, _ in gate_pieces:
            if piece_graphic.angle_count != 1:
                _game_root.refuse(
                    f"class-39 piece {piece_graphic.file_name!r} (unit_const "
                    f"{unit_const}) has angle_count {piece_graphic.angle_count}, "
                    f"not 1 -- gate pieces are assumed non-rotating; re-verify "
                    f"tools/gen_unit_graphic_map.py's gate section against the "
                    f".dat before shipping this",
                    "not drawn",
                    kind="not_drawn",
                    subject=unit_const,
                )
                return None, "gate_no_modern_replacement"
        # The parent is pieces[0] because it supplies the entry's top-level
        # fields. For an X-state gate (e.g. 487) that is a corner pillar, not
        # the middle span; retargeting the top-level fields changes which
        # piece's failure drops the whole gate.
        _, primary, _, _ = gate_pieces[0]
        return {
            "graphic_id": primary.id,
            "file_name": primary.file_name,
            "angle_count": primary.angle_count,
            "mirroring_mode": primary.mirroring_mode,
            "frame_count": primary.frame_count,
            "pieces": [
                {
                    "unit_id": uid,
                    "file_name": g.file_name,
                    "angle_count": g.angle_count,
                    "frame_count": g.frame_count,
                    "dx": dx,
                    "dy": dy,
                    **({"parent": True} if i == 0 else {}),
                }
                for i, (uid, g, dx, dy) in enumerate(gate_pieces)
            ],
        }, "gate"

    tree = _resolve_annex_tree(units, graphics, unit_const) if unit_const in _ANNEX_TREE_SCOPE else None
    if tree is not None:
        hut, tree_pieces = tree
        return {
            "graphic_id": hut.id,
            "file_name": hut.file_name,
            "angle_count": hut.angle_count,
            "mirroring_mode": hut.mirroring_mode,
            "frame_count": hut.frame_count,
            "pieces": tree_pieces,
        }, "tree"

    if graphic_id is None or graphic_id < 0 or graphic_id >= len(graphics):
        return None, "no_standing_graphic"
    graphic = graphics[graphic_id]
    if graphic is None or not graphic.file_name:
        return None, "no_file_name"
    position = body_positions.get(unit_const)
    if position is None and unit_const in _BODY_GRAPHIC_OVERRIDES and _game_root.lenient():
        # _body_delta_positions() warned: the standing graphic alone is the pennant.
        return None, "body_override_missing"
    wall_pieces = None
    shell_pieces = None
    classic = None
    classic_pieces = None
    hidden = None
    underwater = None
    body_offset = (0, 0)
    # A creatable's SLP-less shell is a ship: _resolve_shell_delta_pieces() below.
    if position is None and _CLASSIC_DRAW_LISTS and (unit.type != _CREATABLE_TYPE or _looks_modern(graphic.file_name)):
        classic = _classic_pieces(
            units, graphics, graphics_dir, unit_const, graphic, (annex_upgrades or {}).get(unit_const)
        )
    if position is not None:
        body_id = graphic.deltas[position].graphic_id if position < len(graphic.deltas) else -1
        body = graphics[body_id] if 0 <= body_id < len(graphics) else None
        if body is None or not _looks_modern(body.file_name):
            _game_root.refuse(
                f"unit_const {unit_const}'s shell {graphic.file_name!r} has no modern "
                f"body at delta position {position} -- re-verify _BODY_GRAPHIC_OVERRIDES",
                "not drawn: its standing graphic is only a decoration over that body",
                kind="not_drawn",
                subject=unit_const,
            )
            return None, "body_override_missing"
    if classic is not None:
        graphic, classic_pieces = classic  # the draw list's body, or its lone piece
    elif position is not None:
        wall_pieces = _resolve_wall_pieces(graphics, unit_const, graphic, body_id)
        graphic = body
    elif unit_const in _UNDERWATER_BODY_CONSTS:
        underwater = _underwater_body(graphics, unit_const, graphic)
        if underwater is None:
            return None, "underwater_body_missing"
        graphic, body_dx, body_dy = underwater
        body_offset = (body_dx, body_dy)
    elif not _looks_modern(graphic.file_name) or (hidden := _hidden_body(graphics, graphic)) is not None:
        resolved = _resolve_modern_graphic(graphics, graphic_id)
        if resolved is None:
            if unit_const in _PARTICLE_CONSTS and particles_dir is not None:
                particle = _particle_entry(unit_const, graphic, particles_dir, unit.type)
                if particle is not None:
                    return particle, "particle"
            return None, "legacy_no_modern_replacement"
        # A non-ship's hidden body (GH #272) draws alone: its other deltas are not a legacy ship's sails.
        if hidden is None or unit.type == _CREATABLE_TYPE:
            shell_pieces = _resolve_shell_delta_pieces(
                graphics, unit_const, unit.type, graphic, resolved
            )
        graphic = resolved
    entry: dict[str, object] = {
        "graphic_id": graphic.id,
        "file_name": graphic.file_name,
        "angle_count": graphic.angle_count,
        "mirroring_mode": graphic.mirroring_mode,
        "frame_count": graphic.frame_count,
    }
    if unit_const not in _EXTRA_ANGLE_CONSTS and (
        unit.type != _CREATABLE_TYPE and graphic.angle_count > 1
    ):
        entry["rotation_is_variant"] = True
        frames = _art_frame_count(graphics_dir, graphic.file_name)
        if _NAMED_SLP:
            _named_variant_run(entry, graphic, frames)
        elif frames is not None and graphic.frame_count > 0:
            entry["variant_count"] = frames // graphic.frame_count
    # By graphic, not const: DOLP3 452's standing graphic is already the Marlin body.
    offset = _BODY_FRAME_OFFSETS.get(graphic.file_name)
    if offset is None and _NAMED_SLP and graphic.first_frame:
        if not _named_offset_fits(graphic, _art_frame_count(graphics_dir, graphic.file_name)):
            return None, "first_frame_past_file"
        offset = graphic.first_frame  # its run's start inside a shared AoE:DE file (Clump Grass 02..10)
    elif offset is None and _NAMED_SLP and "variant_count" in entry:
        offset = 0  # a run starting a shared file (Tree Oak 144 before Oak 56's 8..15) is bounded by its own run too
    if offset is not None:
        entry["frame_offset"] = offset
    if underwater is not None:
        if body_offset != (0, 0):
            entry["dx"], entry["dy"] = body_offset
        return entry, "underwater"
    if wall_pieces is not None:
        entry["pieces"] = wall_pieces
        return entry, "override"
    if shell_pieces is not None:
        entry["pieces"] = shell_pieces
        return entry, "shell_deltas"
    if classic_pieces is not None:
        entry["pieces"] = classic_pieces
        entry["delta_pieces"] = True
        return entry, "draw_list"
    pieces = _resolve_pieces(
        units, graphics, unit_const, graphic, (annex_upgrades or {}).get(unit_const)
    )
    if pieces is not None:
        entry["pieces"] = pieces
        return entry, "composite"
    return entry, "plain"


# .dat type of a building const. GH #48's per-civ art is scoped to these.
_BUILDING_TYPE = 80

# The age-up techs, in order, and the StartingAge value each one reaches. The
# .dat's own tech names are shifted by one: 101 is named "Middle Age".
_AGE_TECHS: tuple[tuple[int, int], ...] = ((101, 3), (102, 4), (103, 5))

# Effect command type "upgrade unit": a -> b.
_UPGRADE_UNIT_COMMAND = 3


def _age_upgrades(data, building_consts: set[int]) -> dict[int, dict[int, int]]:
    """base const -> {age: const drawn at that age}, ages 3..5, only where it
    differs from the base. Each "upgrade unit" command of the age techs, in
    order, replaces the player's slot for exactly its source const `a`, so a
    slot is retargeted by every later command naming it and by nothing else:
    base_id does not chain (498's base_id is 498), and a directly placed 463
    is never a source, so it draws its own art."""
    slots: dict[int, int] = {}
    result: dict[int, dict[int, int]] = {}
    for tech_id, age in _AGE_TECHS:
        effect = data.effects[data.techs[tech_id].effect_id]
        for command in effect.effect_commands:
            if command.type != _UPGRADE_UNIT_COMMAND:
                continue
            if command.a in building_consts and command.b in building_consts:
                slots[command.a] = command.b
        for base, target in slots.items():
            if target != base:
                result.setdefault(base, {})[age] = target
    return result


# TASK-205: what a player starting at an age has already fired. Dark Age 104 is
# every player's first tech; StartingAge 6 forces no age tech of its own.
_DARK_AGE_TECH = 104
_DARK_AGE = 2
_POST_IMPERIAL = 6

# Effect command type "disable tech" (the tech id in d), in a civ's tech tree.
_DISABLE_TECH_COMMAND = 102

# Every tech _start_upgrades() fires a building upgrade from, over every civ and
# starting age (measured 2026-11-03, build 26249352). A patch that adds or drops
# one fails the run until someone reviews it.
_START_UPGRADE_TECHS: frozenset[int] | None = frozenset({
    101, 102, 103,     # the age techs
    303, 1469,         # Tatars at Castle, Saxons: a town centre annex 890/2718 no piece draws
    706, 712,          # Upgrade Rams: Siege Workshop 49 -> 150 (Cumans only at Castle)
    793, 794, 795,     # Poles' Folwark, held out (_UPGRADE_HOLDOUTS)
    930, 941,          # Georgians' and Armenians' Fortified Church 1806
    1292,              # Thracians' Castle 82 -> 2418, the same art
    1354, 1355,        # Settlement 2556 -> 2558 -> 2560
    140, 194,          # Imperial start: Guard Tower 79 -> 234, Fortified Wall 117 -> 155 and its gates
    63,                # Post-Imperial start: Keep 79, 234 -> 235
})

# Slots one firing wave writes two ways, where id order decides: Poles' Folwark
# (793-795 re-fire together) and the Settlement (1354 and 1355 re-fire together,
# the later age's 2560 last). Measured 2026-11-03; a new one fails the run.
_WAVE_CONFLICT_SLOTS: frozenset[int] = frozenset({68, 129, 130, 131, 1734, 2556})

# civ -> placed consts whose own upgrades that civ draws by the generic table
# instead. Poles' Mill 68-131 -> Folwark 1734/1711/1720 changes the clearance
# (1.0 vs 1.5), so the art keeps the Mill like footprint and picking (user,
# 2026-10-28): DEscape shows a Mill where the game shows a Folwark. The run fails
# unless the measured breaks are exactly these.
_UPGRADE_HOLDOUTS: dict[int, frozenset[int]] = {38: frozenset({68, 129, 130, 131})}
# (base, target) every-civ age upgrades whose art breaks only _ART_INVARIANT_FIELDS: the base keeps
# its own art at every age. None in DE or the 1999 game; the run fails unless the measured ones are exactly these.
_AGE_UPGRADE_HOLDOUTS: dict[tuple[int, int], str] = {}


def _research_buttons(tech) -> list[list[int]]:
    """[building, button] per real research button. gen_object_catalog.py's
    _button_slots(), copied: each generator is a standalone script. Keep in step."""
    return [
        [loc.location_id, loc.button_id] for loc in tech.research_locations
        if loc.location_id >= 0 and loc.button_id >= 1
    ]


# The age techs a requirement list names, and the age each one starts.
_CATALOG_AGE_TECHS = {_DARK_AGE_TECH: _DARK_AGE, **dict(_AGE_TECHS)}


def _catalog_age(techs: list, tech_id: int, memo: dict[int, int]) -> int:
    """A tech's age, the latest age tech it requires directly, else its
    requirements' latest. gen_object_catalog.py's _add_ages(), copied. Keep in step."""
    if tech_id in memo:
        return memo[tech_id]
    memo[tech_id] = _DARK_AGE  # a requirement cycle reads as Dark Age
    required = [r for r in techs[tech_id].required_techs if 0 <= r < len(techs)]
    direct = [_CATALOG_AGE_TECHS[r] for r in required if r in _CATALOG_AGE_TECHS]
    memo[tech_id] = max(direct) if direct else max((_catalog_age(techs, r, memo) for r in required), default=_DARK_AGE)
    return memo[tech_id]


def _building_commands(data, effect_id: int, building_consts: set[int]) -> list[tuple[int, int]]:
    """An effect's "upgrade unit" commands between two building consts, as (a, b)."""
    if not 0 <= effect_id < len(data.effects):
        return []
    return [
        (c.a, c.b) for c in data.effects[effect_id].effect_commands
        if c.type == _UPGRADE_UNIT_COMMAND and c.a in building_consts and c.b in building_consts
    ]


class StartUpgrades(NamedTuple):
    generic: dict[int, dict[int, int]]               # const -> {age: const drawn}, no civ
    per_civ: dict[int, dict[int, dict[int, int]]]    # civ index -> the same, that civ's techs
    fired: set[int]                                  # techs that fired a building upgrade
    conflicts: set[int]                              # slots one wave wrote two ways


def _start_upgrades(data, building_consts: set[int]) -> StartUpgrades:
    """The building each placed const draws at each StartingAge 2..6, from the
    techs a player starting there has fired, per civ and once with no civ.

    Candidates: the techs of no civ or this civ, minus its tech tree's disables.
    Auto techs (no research button, no cost, not an age tech) fire once their
    required-tech count is met; so do the generic researched ones (no civ, a
    button) whose catalog age is below the start, as a later start already
    has them (civ_availability.py's measurement). Stage 2 researches 104;
    stages 3..start research the age tech, re-fire every researched repeatable
    auto tech, then fire whatever became eligible. Each pass fires its techs in
    id order, and each "upgrade unit" command sets slot[a] = b, so a placed
    463 is never a source. The re-fire is inferred, not measured: the
    Armenian Fortified Church (941: 104, 30-32 -> 1806) only survives Feudal's
    104 -> 30 if it fires again after it."""
    techs = data.techs
    commands = {
        tech_id: found for tech_id, tech in enumerate(techs)
        if tech is not None and (found := _building_commands(data, tech.effect_id, building_consts))
    }
    # Only an upgrading tech and what it requires can move a slot or unlock one that does.
    closure: set[int] = set()
    todo = list(commands)
    while todo:
        tech_id = todo.pop()
        if tech_id not in closure and 0 <= tech_id < len(techs) and techs[tech_id] is not None:
            closure.add(tech_id)
            todo += [r for r in techs[tech_id].required_techs if r >= 0]
    forced = {_DARK_AGE_TECH, *(tech_id for tech_id, _age in _AGE_TECHS)}
    auto = {
        tech_id for tech_id in closure - forced
        if not _research_buttons(techs[tech_id])
        and not any(cost.type >= 0 and cost.amount > 0 for cost in techs[tech_id].resource_costs)
    }
    memo: dict[int, int] = {}
    researched_age = {
        tech_id: _catalog_age(techs, tech_id, memo) for tech_id in closure - forced
        if techs[tech_id].civ == -1 and _research_buttons(techs[tech_id])
    }

    def met(tech_id: int, researched: set[int]) -> bool:
        tech = techs[tech_id]
        return sum(r in researched for r in tech.required_techs if r >= 0) >= tech.required_tech_count

    result = StartUpgrades({}, {}, set(), set())

    def simulate(civ_index: int | None, start: int) -> dict[int, int]:
        disabled: set[int] = set()
        if civ_index is not None:
            tree = data.civs[civ_index].tech_tree_id
            disabled = {
                int(c.d) for c in (data.effects[tree].effect_commands if 0 <= tree < len(data.effects) else ())
                if c.type == _DISABLE_TECH_COMMAND
            }
        candidates = sorted(
            tech_id for tech_id in auto | {t for t, age in researched_age.items() if age < start}
            if tech_id not in disabled and techs[tech_id].civ in (-1, civ_index)
        )
        researched: set[int] = set()
        slots: dict[int, int] = {}

        def wave(tech_ids: list[int]) -> None:
            written: dict[int, set[int]] = {}
            for tech_id in tech_ids:
                for a, b in commands.get(tech_id, ()):
                    slots[a] = b
                    written.setdefault(a, set()).add(b)
                    result.fired.add(tech_id)
            result.conflicts.update(a for a, targets in written.items() if len(targets) > 1)

        def settle() -> None:
            while new := [t for t in candidates if t not in researched and met(t, researched)]:
                researched.update(new)
                wave(new)

        researched.add(_DARK_AGE_TECH)
        wave([_DARK_AGE_TECH])
        settle()
        for tech_id, age in _AGE_TECHS:
            if age > start:
                break
            researched.add(tech_id)
            wave([tech_id])
            wave([t for t in candidates if t in researched and t in auto and techs[t].repeatable])
            settle()
        return slots

    for civ_index in (None, *range(1, len(data.civs))):
        table: dict[int, dict[int, int]] = {}
        for start in range(_DARK_AGE, _POST_IMPERIAL + 1):
            for base, target in simulate(civ_index, start).items():
                if target != base:
                    table.setdefault(base, {})[start] = target
        if civ_index is None:
            result.generic.update(table)
        else:
            result.per_civ[civ_index] = table
    return result


def _check_start_upgrades(data, building_consts: set[int], upgrades: StartUpgrades) -> None:
    """The simulation's pinned measurements. A data mod's .dat may add or lack
    any of these techs (VER 7.7 lacks 1354 and 1469), so for one they are a
    printed report, not a refusal."""
    found = []
    if upgrades.fired != _START_UPGRADE_TECHS:
        found.append(
            f"techs firing a building upgrade at a start: measured {sorted(upgrades.fired)}, "
            f"listed {sorted(_START_UPGRADE_TECHS or ())}"
        )
    if upgrades.conflicts != _WAVE_CONFLICT_SLOTS:
        found.append(
            f"slots one wave upgrades two ways: measured {sorted(upgrades.conflicts)}, "
            f"listed {sorted(_WAVE_CONFLICT_SLOTS)}"
        )
    for civ_index, civ in enumerate(data.civs):
        for kind, effect_id in (("tech tree", civ.tech_tree_id), ("team bonus", civ.team_bonus_id)):
            if _building_commands(data, effect_id, building_consts):
                found.append(f"civ {civ_index}'s {kind} upgrades a building, which no start models")
    for problem in found:
        if _DATA_MOD_DAT:
            print(f"  data mod: {problem}")
        else:
            _game_root.refuse(
                f"{problem} -- re-verify _start_upgrades() against the .dat", "written as measured", kind="age_art"
            )


# The fields an entry's const-keyed logic reads (rotation dispatch, variant
# cycling, footprints): they must not change with the art.
_ART_INVARIANT_FIELDS = ("angle_count", "rotation_is_variant", "variant_count")


# Consts whose per-civ art breaks _ART_INVARIANT_FIELDS, buildings measured
# 2026-10-07 (_building_art()) and units 2026-10-28 (_unit_art()). The civs
# whose art breaks it keep Gaia's art for that const; its other civs keep their own. The generator fails unless the measured
# violators are exactly these, so a new one is still loud.
_ART_INVARIANT_HOLDOUTS: dict[int, str] = {
    446: "PORT, hidden in the editor: a projectile graphic, angle_count 32 vs 1",
    # Non-building consts (TASK-140, measured 2026-10-28, build 26249352).
    520: "Projectile Dromon (Fire), hidden: angle_count 32 vs 1 (1 civ)",
    # Only the 48 breaking civs: their statue would need Cycle Variant's count to follow the art.
    1279: "STATUE: angle_count 13 vs 8, its variants (48 civs)",
    1434: "House Age2 Rubble, hidden: variant_count 5 vs 3 (8 pairs)",
}


def _art_fields_only(what: str, found: list[str]) -> bool:
    """Whether every _art_invariant_violations() line in `found` is an _ART_INVARIANT_FIELDS one, not the footprint."""
    return all(line.removeprefix(f"{what}: ").split(" ", 1)[0] in _ART_INVARIANT_FIELDS for line in found)


def _wall_frames_agree(field: str, entry: dict, ref_entry: dict, unit, ref_unit) -> bool:
    """A wall's art may store frames past its reference's variant_count: every
    wall write path stores an index in 0..4 and the render's wall rule draws one.
    Fortified Wall's Greek art (b_greek_wall_fortified_x1, civs 47, 48, 54)
    stores 11, and its frames 0-4 are the western set's five shapes in order
    while 5-10 are scaffolding and rubble (measured 2026-11-02, GH #329: each of
    0-4 best-matches its western namesake by silhouette, as the east, medi and
    afri sets do). No corpus Fortified Wall stores a literal index past 4.
    The relaxation covers every wall, not just 155: a new wall art with extra
    frames passes unmeasured, so re-check its frames 0-4 when one appears."""
    walls = getattr(unit, "class_", None) == getattr(ref_unit, "class_", None) == _WALL_CLASS
    if field != "variant_count" or not walls:
        return False
    count, ref_count = entry.get(field), ref_entry.get(field)
    return isinstance(count, int) and isinstance(ref_count, int) and count >= ref_count


def _art_invariant_violations(
    what: str, entry: dict, unit, ref_entry: dict, ref_unit,
) -> list[str]:
    """Every way `entry` (for `unit`) disagrees with the reference on a field
    the placed const's own logic reads. The AGENTS.md hard rules (walls
    angle_count 5, gates 1) were measured on Gaia; this is what extends them
    to every civ and every age target (GH #48). A wall may carry extra
    frames past its five shapes (_wall_frames_agree())."""
    found = [
        f"{what}: {field} {entry.get(field)!r} != reference {ref_entry.get(field)!r}"
        for field in _ART_INVARIANT_FIELDS
        if entry.get(field) != ref_entry.get(field)
        and not _wall_frames_agree(field, entry, ref_entry, unit, ref_unit)
    ]
    if tuple(unit.clearance_size) != tuple(ref_unit.clearance_size):
        found.append(
            f"{what}: clearance_size {tuple(unit.clearance_size)} != reference "
            f"{tuple(ref_unit.clearance_size)}"
        )
    return found


# .dat class of a wall (gates are _GATE_CLASS).
_WALL_CLASS = 27


def _structure_violations(what: str, entry: dict | None, unit, gaia_entry: dict | None, gaia_unit) -> list[str]:
    """GH #48 Slice 3: only a wall's or gate's art may vary by civ. The gate
    sibling groups (gate_orientation, from each const's code and class) and the
    wall-connector set are keyed on the const, so the class, the code and
    whether the const resolves at all must match Gaia's in every civ, and a
    composite must still mark exactly one parent piece."""
    found = []
    if gaia_unit is not None and gaia_unit.class_ in (_GATE_CLASS, _WALL_CLASS):
        if unit is None or unit.class_ != gaia_unit.class_:
            found.append(f"{what}: class {getattr(unit, 'class_', None)} != Gaia's {gaia_unit.class_}")
        elif gaia_unit.class_ == _GATE_CLASS and unit.name != gaia_unit.name:
            found.append(f"{what}: gate code {unit.name!r} != Gaia's {gaia_unit.name!r}")
        if (entry is None) != (gaia_entry is None):
            found.append(f"{what}: resolves {'nothing' if entry is None else 'a graphic'}, unlike Gaia")
    if entry is not None and "pieces" in entry:
        parents = sum(1 for piece in entry["pieces"] if piece.get("parent"))
        if parents != 1:
            found.append(f"{what}: {parents} parent pieces, not exactly 1")
    return found


def _annex_upgrades(ages: dict[int, dict[int, int]]) -> dict[int, dict[int, int]]:
    """composite const -> {annex unit_id: the one drawn instead}, for every
    const the age table reaches at some age: its annexes are upgraded by the
    same table at that same age (Slice 2; see _resolve_pieces()). A target a
    slot keeps through the next ages (the 1997 game upgrades a building once)
    is reached at its first age only, unless it is a composite: one age's annex map can't serve later ages."""
    age_of: dict[int, int] = {}
    for by_age in ages.values():
        held: tuple[int, int] | None = None
        for age, target in sorted(by_age.items()):
            reached_before = held == (age - 1, target)
            held = (age, target)
            if reached_before and target not in _COMPOSITE_SCOPE:
                continue
            if age_of.setdefault(target, age) != age:
                _game_root.refuse(
                    f"const {target} is an age target at two ages -- re-verify",
                    f"its annexes follow age {age_of[target]}",
                    kind="age_art",
                    subject=target,
                )
    return {
        target: {base: by_age[age] for base, by_age in ages.items() if age in by_age}
        for target, age in age_of.items()
        if target in _COMPOSITE_SCOPE or _CLASSIC_DRAW_LISTS  # there any building may have annexes
    }


def _age_art(
    data, graphics: list, graphics_dir: Path, body_positions: dict[int, int],
    ages_only: dict[int, dict[int, int]],
) -> dict[int, dict[int, dict[int, dict[str, object]]]]:
    """const -> {age: {art civ (0 = Gaia): entry}} for _AGE_ART_SCOPE, ages 3..6
    (6 is 5's), each civ only where its entry differs from Gaia's at that age.
    Each age's annexes go through `ages_only` at that age, as an upgraded town
    centre's do (_annex_upgrades()); the parent piece stays the const's own."""
    reached = set(ages_only) | {t for by_age in ages_only.values() for t in by_age.values()}
    unreached = frozenset(c for c in _TOWN_CENTRE_SCOPE if c not in reached)
    if unreached != _AGE_ART_SCOPE:
        _game_root.refuse(
            f"town centres no age tech reaches: {sorted(unreached)}, listed "
            f"{sorted(_AGE_ART_SCOPE)} -- re-verify _AGE_ART_SCOPE against the .dat",
            "only the listed ones that are unreached draw per age",
            kind="age_art",
            subject=tuple(sorted(unreached - _AGE_ART_SCOPE)),
        )
    scope = sorted(unreached & _AGE_ART_SCOPE)
    age_annexes = {
        age: {base: by_age[age] for base, by_age in ages_only.items() if age in by_age}
        for age in range(_DARK_AGE + 1, _POST_IMPERIAL)
    }
    result: dict[int, dict[int, dict[int, dict[str, object]]]] = {}
    gaia_units = data.civs[0].units
    for const in scope:
        by_age: dict[int, dict[int, dict[str, object]]] = {}
        for age, annexes in age_annexes.items():
            by_civ: dict[int, dict[str, object]] = {}
            for civ_index, civ in enumerate(data.civs):
                entry, _kind = _entry_for(
                    civ.units, graphics, graphics_dir, const, body_positions, {const: annexes}
                )
                if entry is None or "pieces" not in entry:
                    _refuse_age_entry(
                        civ_index, const, f"civ {civ_index} const {const} at age {age} resolves no town-centre pieces"
                    )
                    continue
                # The same guards as a civ_art entry (_building_art()), against Gaia's at this age.
                if civ_index and 0 not in by_civ:
                    continue
                what = f"civ {civ_index} const {const} age {age}"
                reference = by_civ.get(0, entry)
                problems = _structure_violations(what, entry, civ.units[const], reference, gaia_units[const])
                found = _art_invariant_violations(what, entry, civ.units[const], reference, gaia_units[const])
                if found and const in _ART_INVARIANT_HOLDOUTS:
                    continue
                if problems + found:
                    for problem in problems + found:
                        _refuse_age_entry(civ_index, const, problem)
                    continue
                if civ_index == 0 or entry != by_civ.get(0):
                    by_civ[civ_index] = entry
            if 0 in by_civ:
                by_age[age] = by_civ
        if _POST_IMPERIAL - 1 in by_age:
            by_age[_POST_IMPERIAL] = by_age[_POST_IMPERIAL - 1]
        if by_age:
            result[const] = by_age
    return result


def _refuse_age_entry(civ_index: int, const: int, message: str) -> None:
    # Gaia's own miss loses the age's look; another civ's falls back to Gaia's (a civ look).
    if civ_index == 0:
        _game_root.refuse(message, "drawn with its base entry at that age", kind="age_art", subject=const)
    else:
        _game_root.refuse(message, "drawn with Gaia's art at that age", kind="civ_art", subject=const)


def _gaia_gate_piece_fallbacks(
    entry: dict[str, object], gaia_entry: dict[str, object], readable
) -> tuple[dict[str, object], list[tuple[str, str]]]:
    """A per-civ gate entry with each unreadable non-parent piece replaced by
    a copy of Gaia's piece at the same (unit_id, dx, dy), where that one is
    readable, plus the (old_file, new_file) swaps. Parents and top-level
    fields stay; the input is never mutated (module docstring, "Missing gate
    pieces")."""
    def slot(piece: dict) -> tuple:
        return piece.get("unit_id"), piece.get("dx"), piece.get("dy")

    if entry.get("delta_pieces"):
        # A classic tower and its flag share a slot, and every classic piece is an SLP the archives hold.
        return entry, []

    gaia_by_slot = {slot(p): p for p in gaia_entry.get("pieces", ()) if not p.get("parent")}
    pieces: list[dict[str, object]] = []
    swaps: list[tuple[str, str]] = []
    for piece in entry.get("pieces", ()):
        gaia = gaia_by_slot.get(slot(piece))
        if (
            not piece.get("parent") and not readable(piece["file_name"])
            and gaia is not None and readable(gaia["file_name"])
        ):
            swaps.append((piece["file_name"], gaia["file_name"]))
            pieces.append(dict(gaia))
        else:
            pieces.append(dict(piece))
    if not swaps:
        return entry, []
    return {**entry, "pieces": pieces}, swaps


# The civs with their own unit lines (archers, militia, knights, rams...):
# Achaemenids, Athenians, Spartans, Macedonians, Thracians, Puru (measured
# 2026-10-28, build 26249352). Only _unit_art()'s grouping reads it.
_ANTIQUITY_CIVS = frozenset({46, 47, 48, 54, 55, 56})
_SCENERY_TYPE = 10


class UnitArt(NamedTuple):
    art: dict[int, dict[int, dict[str, object]]]  # civ -> {const: entry}, where it differs from Gaia's
    groups: dict[int, str]  # const -> its lookup group, for every const in art
    held_out: set[int]  # _ART_INVARIANT_HOLDOUTS consts some civ's art broke
    violations: list[str]  # unexplained breaks, refused with the building ones


def _unit_art(
    data, graphics: list, graphics_dir: Path, body_positions: dict[int, int],
    gaia_entries: dict[str, dict[str, object]], building_consts: set[int], particles_dir: Path | None,
) -> UnitArt:
    """Every civ's non-building entries that differ from Gaia's (TASK-140),
    under _building_art()'s guards with no age table, and each such const's
    lookup group. The groups follow different civ groupings, so the render
    keys each one on Civilization or Architecture on its own: "scenery" (type
    10: rubble, the statue), else by how the civs outside _ANTIQUITY_CIVS
    differ: "antiquity" (none do), "sails" (a shell-delta ship keeping Gaia's
    hull: the architecture sets), "flags" (only the garrison flag: rams, siege
    towers) and "regional" (the rest: monks, kings, carts, merchants). On the
    dataset's own .dat, a civ entry naming a file this install can't read
    keeps Gaia's, as a gate piece does (measured 2026-11-25: three antiquity
    rubbles); a data mod's is kept, since its art may ship with the mod."""
    gaia_units = data.civs[0].units
    lenient = _game_root.lenient()
    consts = sorted(c for c in map(int, gaia_entries) if c not in building_consts)
    art: dict[int, dict[int, dict[str, object]]] = {}
    gaia_kinds: dict[int, str] = {}
    violations: list[str] = []
    held_out: set[int] = set()
    lenient_held_out: set[int] = set()
    # file -> {const: {civ}}: named by a civ's entry but not on this install, so it keeps Gaia's.
    unreadable: dict[str, dict[int, set[int]]] = {}
    readable_names: dict[str, bool] = {}

    def missing_files(entry: dict[str, object]) -> list[str]:
        if entry.get("particle"):
            return []  # an atlas, not an .sld
        names = [entry["file_name"], *(p["file_name"] for p in (*entry.get("pieces", ()), *entry.get("garrison_flags", ())))]
        for name in names:
            if name not in readable_names:
                readable_names[name] = _art_frame_count(graphics_dir, name) is not None
        return [name for name in names if not readable_names[name]]

    for civ_index, civ in enumerate(data.civs):
        units = civ.units
        for const in consts:
            entry, kind = _entry_for(units, graphics, graphics_dir, const, body_positions, None, particles_dir)
            if civ_index == 0:
                gaia_kinds[const] = kind
                continue
            gaia_entry = gaia_entries[str(const)]
            if entry is None or entry == gaia_entry:
                continue  # Gaia's is drawn
            # A data mod's own art may live outside the install (mod_graphics, GH #272).
            missing = [] if _DATA_MOD_DAT else missing_files(entry)
            for name in missing:
                unreadable.setdefault(name, {}).setdefault(const, set()).add(civ_index)
            if missing:
                continue
            what = f"civ {civ_index} const {const}"
            problems = _structure_violations(what, entry, units[const], gaia_entry, gaia_units[const])
            found = _art_invariant_violations(what, entry, units[const], gaia_entry, gaia_units[const])
            keep = True
            if found and const in _ART_INVARIANT_HOLDOUTS:
                # Only this civ's art is held back, as for a building.
                held_out.add(const)
                keep = False
            else:
                problems += found
            if problems and lenient:
                for problem in problems:
                    _game_root.refuse(problem, "drawn with Gaia's art", kind="unit_art", subject=const)
                lenient_held_out.add(const)
            elif problems:
                violations += problems
            elif keep:
                art.setdefault(civ_index, {})[const] = entry
    groups: dict[int, str] = {}
    for const in sorted({c for by_const in art.values() for c in by_const}):
        gaia_entry = gaia_entries[str(const)]
        # Grouped by the other civs' differences; an antiquity civ's own art rides along.
        others = [by_const[const] for c, by_const in art.items() if const in by_const and c not in _ANTIQUITY_CIVS]
        if gaia_units[const].type == _SCENERY_TYPE:
            groups[const] = "scenery"  # before antiquity: an antiquity-only rubble is still a building's
        elif not others:
            groups[const] = "antiquity"
        elif gaia_kinds[const] == "shell_deltas" and all(e["file_name"] == gaia_entry["file_name"] for e in others):
            groups[const] = "sails"
        elif all({**e, "garrison_flags": None} == {**gaia_entry, "garrison_flags": None} for e in others):
            groups[const] = "flags"
        else:
            groups[const] = "regional"
    visible = sum(1 for c in groups if not gaia_units[c].hide_in_editor)
    pairs = sum(len(by_const) for by_const in art.values())
    print(f"  non-building consts whose art differs by civ: {len(groups)} ({visible} editor-visible), {pairs} (const, civ) pairs")
    print(f"    by group: {dict(sorted(Counter(groups.values()).items()))}")
    print(f"    held out on Gaia art (invariant break): {sorted(held_out)}")
    if lenient_held_out:
        print(f"    held out on Gaia art (lenient): {sorted(lenient_held_out)}")
    if unreadable:
        found = {name: {c: sorted(civs) for c, civs in sorted(by_const.items())} for name, by_const in sorted(unreadable.items())}
        print(f"    files missing on this install, drawn with Gaia's: {found}")
    return UnitArt(art, groups, held_out, violations)


def _building_art(
    data, graphics: list, graphics_dir: Path, body_positions: dict[int, int],
    gaia_entries: dict[str, dict[str, object]], building_consts: set[int],
    ages: dict[int, dict[int, int]], annex_upgrades: dict[int, dict[int, int]],
    civ_ages: dict[int, dict[int, dict[int, int]]] | None = None,
    age_art: dict[int, dict[int, dict[int, dict[str, object]]]] | None = None,
    unit_art: UnitArt | None = None,
) -> dict[str, object]:
    """descape/building_art_map.json's content (GH #48): the age table, every
    civ's building entries that differ from Gaia's, and the civ names, plus
    `unit_art`'s non-building entries and groups (TASK-140) when given.

    `ages` is the generic table and `civ_ages` each civ's own (TASK-205,
    _start_upgrades()); None writes the age table alone, as before. Every
    (base, age, target) row of any table is checked against every civ's art,
    since a player's architecture need not be its civilization. A row no civ
    draws on either side (a town centre annex swap) is dropped.

    Lenient (GH #262), each violation is handled where it is found instead of
    failing: a civ's const entry is held out on Gaia art, and a bad age row
    is dropped from every table holding it once all civs are read.
    `annex_upgrades` was built from the full table, so a dropped pair can leave
    a composite's annexes at the upgraded age's art."""
    gaia_units = data.civs[0].units
    lenient = _game_root.lenient()
    civ_ages = {civ: {base: dict(by_age) for base, by_age in table.items()} for civ, table in (civ_ages or {}).items()}
    # (base, age, target) -> the tables holding it, None for the generic one.
    rows: dict[tuple[int, int, int], set[int | None]] = {}
    for holder, table in ((None, ages), *civ_ages.items()):
        for base, by_age in table.items():
            for age, target in by_age.items():
                rows.setdefault((base, age, target), set()).add(holder)

    civ_art: dict[str, dict[str, dict[str, object]]] = {}
    no_gaia_entry: set[int] = set()
    violations: list[str] = []
    held_out: set[int] = set()
    lenient_held_out: set[int] = set()
    bad_ages: set[tuple[int, int, int]] = set()
    drawn_rows: set[tuple[int, int, int]] = set()
    held_upgrades: dict[int, set[int]] = {}
    held_ages: set[tuple[int, int]] = set()
    # old_file -> {const: {civ}}, for the report: gate pieces drawn with Gaia's, and those left missing.
    gate_swaps: dict[str, dict[int, set[int]]] = {}
    gate_unfixed: dict[str, dict[int, set[int]]] = {}
    readable_names: dict[str, bool] = {}

    def readable(name: str) -> bool:
        # Header only (12 bytes), once per file name: this runs for every civ's every gate piece.
        if name not in readable_names:
            readable_names[name] = _art_frame_count(graphics_dir, name) is not None
        return readable_names[name]

    def age_fallback(base: int) -> str:
        # annex_upgrades was built from the full table, before the pair was dropped.
        annexed = any(base in upgrades for upgrades in annex_upgrades.values())
        note = "; its annexes may still show the upgraded age's art" if annexed else ""
        return f"dropped from the age table for every civ{note}"

    # A gate's orientation is its const (one sibling per orientation), so an upgrade
    # (Fortified Wall's GTAA2 -> GTAA3) may change only the code's material digits.
    for row in rows:
        base, _age, target = row
        gates = [gaia_units[c].class_ == _GATE_CLASS for c in (base, target)]
        if not any(gates):
            continue
        names = (gaia_units[base].name, gaia_units[target].name)
        codes = [_GATE_CODE_RE.match(str(name)) for name in names]
        if all(gates) and all(codes) and codes[0].groups()[:3] == codes[1].groups()[:3]:
            continue
        message = f"age table: gate upgrade {base} {names[0]!r} -> {target} {names[1]!r} changes its family, orientation or state"
        if not lenient:
            violations.append(message)
            continue
        _game_root.refuse(message, age_fallback(base), kind="age_art", subject=base)
        bad_ages.add(row)
    for civ_index, civ in enumerate(data.civs):
        units = civ.units
        art: dict[str, dict[str, object]] = {}
        for const in sorted(building_consts):
            entry, kind = _entry_for(
                units, graphics, graphics_dir, const, body_positions, annex_upgrades
            )
            gaia_entry = gaia_entries.get(str(const))
            if civ_index and kind == "gate" and entry is not None and gaia_entry is not None:
                # Before the invariant checks and the Gaia comparison below (module docstring, "Missing gate pieces").
                entry, swaps = _gaia_gate_piece_fallbacks(entry, gaia_entry, readable)
                for old_file, _new_file in swaps:
                    gate_swaps.setdefault(old_file, {}).setdefault(const, set()).add(civ_index)
                for piece in entry.get("pieces", ()):
                    if not piece.get("parent") and not readable(piece["file_name"]):
                        gate_unfixed.setdefault(piece["file_name"], {}).setdefault(const, set()).add(civ_index)
            what = f"civ {civ_index} const {const}"
            problems = _structure_violations(what, entry, units[const], gaia_entry, gaia_units[const])
            keep = entry is not None
            if keep and gaia_entry is None:
                # Const 183: no Gaia graphic to fall back from or check against.
                no_gaia_entry.add(const)
                keep = False
            if keep:
                found = _art_invariant_violations(what, entry, units[const], gaia_entry, gaia_units[const])
                if found and const in _ART_INVARIANT_HOLDOUTS:
                    # Only this civ's art is held back; the rest of the const's civs keep theirs.
                    held_out.add(const)
                    keep = False
                else:
                    problems += found
            if problems and lenient:
                for problem in problems:
                    _game_root.refuse(problem, "drawn with Gaia's art", kind="civ_art", subject=const)
                lenient_held_out.add(const)
                continue
            violations += problems
            if keep and civ_index and entry != gaia_entry:
                art[str(const)] = entry
        for row, holders in rows.items():
            base, age, target = row
            if row in bad_ages:
                continue
            base_entry = art.get(str(base)) or gaia_entries.get(str(base))
            target_entry = art.get(str(target)) or gaia_entries.get(str(target))
            if base_entry is None and target_entry is None:
                continue  # nothing drawn either way in this civ's art
            drawn_rows.add(row)
            if base_entry is None or target_entry is None or units[base] is None or units[target] is None:
                _game_root.refuse(
                    f"civ {civ_index}: age {age} upgrade {base} -> {target} has no "
                    f"entry on one side -- re-verify the age techs against the .dat",
                    age_fallback(base),
                    kind="age_art",
                    subject=base,
                )
                bad_ages.add(row)
                continue
            techs = "" if None in holders else f" (civ {', '.join(map(str, sorted(holders)))}'s techs)"
            what = f"civ {civ_index} age {age} {base} -> {target}{techs}"
            found = _art_invariant_violations(what, target_entry, units[target], base_entry, units[base])
            if found and None not in holders and all(base in _UPGRADE_HOLDOUTS.get(c, ()) for c in holders):
                for c in holders:
                    held_upgrades.setdefault(c, set()).add(base)
                continue
            if found and None in holders and (base, target) in _AGE_UPGRADE_HOLDOUTS and _art_fields_only(what, found):
                held_ages.add((base, target))
                bad_ages.add(row)
                continue
            if found and lenient:
                for problem in found:
                    _game_root.refuse(problem, age_fallback(base), kind="age_art", subject=base)
                bad_ages.add(row)
                continue
            violations += found
        if art:
            civ_art[str(civ_index)] = art
    undrawn = set(rows) - drawn_rows - bad_ages
    dropped = bad_ages | undrawn

    def kept(table: dict[int, dict[int, int]]) -> dict[int, dict[int, int]]:
        return {
            base: remaining
            for base, by_age in table.items()
            if (remaining := {age: t for age, t in by_age.items() if (base, age, t) not in dropped})
        }

    # A held-out base draws by the generic table, as for a civ without the upgrade.
    for c, bases in held_upgrades.items():
        for base in bases:
            civ_ages[c][base] = dict(ages.get(base, {}))
    generic = kept(ages)
    civ_upgrades: dict[int, dict[int, dict[int, int]]] = {}
    for c, raw in civ_ages.items():
        table = kept(raw)
        differs = {base: table.get(base, {}) for base in set(table) | set(generic) if table.get(base, {}) != generic.get(base, {})}
        if differs:
            civ_upgrades[c] = differs
    ages = generic
    # A data mod's .dat may lack the civ a holdout was listed for.
    measured_upgrades = {c: frozenset(bases) for c, bases in held_upgrades.items()}
    listed_upgrades = _UPGRADE_HOLDOUTS if civ_ages else {}
    if unit_art is not None:
        violations += unit_art.violations
    building_held_out = set(held_out)
    held_out |= unit_art.held_out if unit_art is not None else set()
    unexplained = (
        held_out != set(_ART_INVARIANT_HOLDOUTS) or measured_upgrades != listed_upgrades
        or held_ages != set(_AGE_UPGRADE_HOLDOUTS)
    )
    if _DATA_MOD_DAT:
        unexplained = not held_out <= set(_ART_INVARIANT_HOLDOUTS) or any(
            not bases <= listed_upgrades.get(c, frozenset()) for c, bases in measured_upgrades.items()
        )
    if violations or unexplained:
        _game_root.refuse(
            "per-civ/per-age building or unit art breaks the placed const's own logic -- "
            "re-verify against the .dat:\n  " + "\n  ".join(violations[:40])
            + f"\n  holdouts measured {sorted(held_out)}, listed {sorted(_ART_INVARIANT_HOLDOUTS)}"
            + (f"\n  upgrade holdouts measured {_holdout_text(measured_upgrades)}, listed {_holdout_text(listed_upgrades)}"
               if measured_upgrades != listed_upgrades else "")
            + (f"\n  age upgrade holdouts measured {sorted(held_ages)}, listed {sorted(_AGE_UPGRADE_HOLDOUTS)}"
               if held_ages != set(_AGE_UPGRADE_HOLDOUTS) else ""),
            "written as measured",
            kind="age_art",
        )
    print(f"  building consts: {len(building_consts)}; age-upgraded bases: {len(ages)}")
    print(f"    civs with their own upgrades: {len(civ_upgrades)}; upgrade holdouts: {_holdout_text(measured_upgrades)}")
    if undrawn:
        print(f"    upgrades no civ draws, dropped: {sorted({(b, t) for b, _a, t in undrawn})}")
    differing = {c for art in civ_art.values() for c in art}
    print(f"  building consts whose art differs by civ: {len(differing)}")
    print(f"    held out on Gaia art (invariant break): {sorted(building_held_out)}")

    def by_file(found: dict[str, dict[int, set[int]]]) -> str:
        return str({name: sorted(consts) for name, consts in sorted(found.items())})

    def civs_of(found: dict[str, dict[int, set[int]]]) -> list[int]:
        return sorted({civ for consts in found.values() for civs in consts.values() for civ in civs})

    if gate_swaps:
        rows = {(civ, const) for consts in gate_swaps.values() for const, civs in consts.items() for civ in civs}
        print(f"    gate pieces missing on this install, drawn with Gaia's: {len(rows)} rows")
        print(f"      {by_file(gate_swaps)}; civs {civs_of(gate_swaps)}")
    if gate_unfixed:
        print(f"    gate pieces missing with no Gaia fallback: {by_file(gate_unfixed)}; civs {civs_of(gate_unfixed)}")
    if lenient_held_out:
        print(f"    held out on Gaia art (lenient): {sorted(lenient_held_out)}")
    if held_ages:
        print(f"    age upgrades held out, the base keeps its art: {sorted(held_ages)}")
    if lenient_ages := {row for row in bad_ages if (row[0], row[2]) not in held_ages}:
        print(f"    age rows dropped (lenient): {sorted(lenient_ages)}")
    if no_gaia_entry:
        print(f"    skipped, no Gaia entry to fall back from: {sorted(no_gaia_entry)}")
    # Civs sharing an art set share entries, so each distinct one is stored once.
    shared: list[dict[str, object]] = []
    index_of: dict[str, int] = {}
    civ_art_indexed: dict[str, dict[str, int]] = {}

    def index(entry: dict[str, object]) -> int:
        key = json.dumps(entry, sort_keys=True)
        if key not in index_of:
            index_of[key] = len(shared)
            shared.append(entry)
        return index_of[key]

    for civ_key, art in civ_art.items():
        for const_key, entry in art.items():
            civ_art_indexed.setdefault(civ_key, {})[const_key] = index(entry)
    age_art_indexed = {
        str(const): {
            str(age): {str(civ): index(entry) for civ, entry in sorted(by_civ.items())}
            for age, by_civ in sorted(by_age.items())
        }
        for const, by_age in sorted((age_art or {}).items())
    }
    if age_art_indexed:
        print(f"  per-age town centres (age_art): {sorted(age_art or {})}")
    # Indexed last, so the building rows' indices do not move.
    unit_keys: dict[str, object] = {}
    if unit_art is not None:
        before = len(shared)
        unit_keys = {
            "unit_art": {
                str(civ): {str(const): index(entry) for const, entry in sorted(by_const.items())}
                for civ, by_const in sorted(unit_art.art.items())
            },
            "unit_groups": {str(const): group for const, group in sorted(unit_art.groups.items())},
        }
        reused = len({i for by_const in unit_keys["unit_art"].values() for i in by_const.values()}) - (len(shared) - before)
        print(f"    distinct unit entries: {len(shared) - before} new, {reused} shared with buildings")

    def keyed(table: dict[int, dict[int, int]]) -> dict[str, dict[str, int]]:
        return {str(base): {str(age): t for age, t in sorted(by_age.items())} for base, by_age in sorted(table.items())}

    upgrades: dict[str, object] = {"age_upgrades": keyed(ages)}
    if civ_ages:
        upgrades = {
            "max_age": _POST_IMPERIAL,
            **upgrades,
            "civ_upgrades": {str(c): keyed(table) for c, table in sorted(civ_upgrades.items())},
        }
    return {
        "_comment": (
            "GH #48 per-civ and per-age building art, and per-civ unit art -- see "
            "tools/gen_unit_graphic_map.py"
        ),
        "civ_names": {str(i): civ.name for i, civ in enumerate(data.civs)},
        **upgrades,
        "entries": shared,
        "civ_art": civ_art_indexed,
        **({"age_art": age_art_indexed} if age_art_indexed else {}),
        **unit_keys,
    }


def _holdout_text(holdouts: dict[int, frozenset[int]]) -> str:
    return str({c: sorted(bases) for c, bases in sorted(holdouts.items())})


# GH #67: each list above is hand-measured on the AoE2 .dat, so a RoR run
# starts with none of them and they are measured on the RoR .dat in their turn.
# Each hand-measured list's RoR value, measured on the RoR .dat and 8 RoR samples (2026-10-17).
_ROR_VALUES: dict[str, object] = {
    # The same four trebuchet objects (TREBU/PTREB, angle_count 32), hidden in RoR's editor.
    "_EXTRA_ANGLE_CONSTS": _EXTRA_ANGLE_CONSTS,
    # RoR town centres have only the empty annex 890; the pastures keep AoE2's slots (same pieces).
    "_COMPOSITE_SCOPE": frozenset(),
    "_PIECE_SLOTS": {const: _PIECE_SLOTS[const] for const in _ANNEX_TREE_SCOPE},
    "_TOWN_CENTRE_SCOPE": frozenset(),
    "_AGE_ART_SCOPE": frozenset(),
    "_PIECE_SLOTS_BY_ART": {},
    # Its pastures carry AoE2's annex tree (hut 1890, 2078, posts 1888); the hut shows in game.
    "_ANNEX_TREE_SCOPE": _ANNEX_TREE_SCOPE,
    # 72 is a plain wall there; 119 and 788 still draw the palisade flag shell.
    "_BODY_GRAPHIC_OVERRIDES": {119: 605, 788: 6595},
    # Same _underwater deltas, except Whale 2625, whose delta is empty there.
    "_UNDERWATER_BODY_CONSTS": _UNDERWATER_BODY_CONSTS - {2625},
    "_BODY_FRAME_OFFSETS": _BODY_FRAME_OFFSETS,
    # The same objects, graphics and effects as AoE2's (Smoke and Flames measured 2026-11-02).
    "_PARTICLE_CONSTS": frozenset({303, 1308, 1333, 1334, 1335, 1336, 1608, 1609, 1610}),
    # TASK-205's start simulation is unmeasured on the RoR .dat (absent 2026-11-03): the age techs alone.
    "_START_UPGRADE_TECHS": None,
}
# Measured on the RoR .dat (2026-10-16): _AGE_TECHS' 101/102/103 are its Tool,
# Bronze and Iron Ages, so they stay; the holdout is the same hidden PORT as AoE2's.
_ROR_ART_INVARIANT_HOLDOUTS: dict[int, str] = {
    446: "PORT, hidden in the editor: a projectile graphic, angle_count 32 vs 1 (civs 2, 5, 7)",
}


# The 1999 game's values, measured on its Conquerors .dat (2026-11-26). Its art is
# one SLP per graphic, so none of DE's shell, composite or override measurements
# carry over: each list starts empty and is measured against the 1999 art in turn.
_AOC_VALUES: dict[str, object] = {
    # TREBU 42 and PTREB 331 (type 80); DE's 1690/1691 are past its unit table.
    "_EXTRA_ANGLE_CONSTS": frozenset({42, 331}),
    "_COMPOSITE_SCOPE": frozenset(),
    "_PIECE_SLOTS": {},
    "_TOWN_CENTRE_SCOPE": frozenset(),
    "_AGE_ART_SCOPE": frozenset(),
    "_PIECE_SLOTS_BY_ART": {},
    "_ANNEX_TREE_SCOPE": frozenset(),
    "_BODY_GRAPHIC_OVERRIDES": {},
    "_UNDERWATER_BODY_CONSTS": frozenset(),
    "_BODY_FRAME_OFFSETS": {},
    "_PARTICLE_CONSTS": frozenset(),  # no particle effects in the 1999 game
    "_START_UPGRADE_TECHS": None,
    "_ART_INVARIANT_HOLDOUTS": {},
    # Measured on the 1999 engine's art (2026-11-30); HD Edition draws the same graphics.
    "_CLASSIC_DRAW_LISTS": True,
}
# Age of Empires with Rise of Rome, measured on data2/empires.dat (2026-11-27). Its art is
# one SLP per graphic like the 1999 game's, so it starts from the same empty lists.
_AOE1_VALUES: dict[str, object] = {
    **_AOC_VALUES,
    "_EXTRA_ANGLE_CONSTS": frozenset(),  # no packed trebuchet: no type 80 unit turns
    "_CLASSIC_DRAW_LISTS": False,  # the 1997 engine's deltas are unmeasured: each graphic draws alone
    "_GATE_CLASS": -1,  # no gates in the 1997 game: its class 39 is the slinger
    # Its tile is 64 px wide against DE's 96 (65 x 33 terrain frames, measured 2026-12-02).
    "_ART_SCALE": 1.5,
    # Which variant of the upgraded art a placed base draws is unmeasured (TASK-515).
    "_AGE_UPGRADE_HOLDOUTS": {
        (12, 132): "Barracks1 -> Barracks2 from Bronze Age: 2 stored variants vs 1",
        (45, 133): "Dock_1 -> Dock_2 from Bronze Age: 2 stored variants vs 1",
        (70, 154): "House -> House1 from Tool Age: 3 stored variants vs 1",
        (84, 116): "Market1 -> Market2 from Bronze Age: 2 stored variants vs 1",
        (103, 105): "Storage_Pit1 -> Storage_Pit2 from Bronze Age: 2 stored variants vs 1",
    },
}
# HD Edition, measured on its empires2_x2_p1.dat (2026-11-27): the 1999 game's art and
# consts plus the expansions', one SLP per graphic, so it starts from the 1999 game's lists.
_HD_VALUES: dict[str, object] = {
    **_AOC_VALUES,
}
# Age of Empires: Definitive Edition, its VER 4.5 Data/empires.dat (TASK-688, 2026-12-18). Its
# art is one named SLP per graphic, so it starts from the 1997 game's empty lists; deltas
# resolve as DE's do (the House's standing graphic is its smoke, the body a delta).
_AOEDE_VALUES: dict[str, object] = {
    **_AOC_VALUES,
    "_EXTRA_ANGLE_CONSTS": frozenset(),  # no type 80 unit turns, as in the 1997 game
    "_CLASSIC_DRAW_LISTS": False,  # its engine's deltas are unmeasured: each graphic draws alone
    "_GATE_CLASS": -1,  # no gates: class 39 is the slinger
    # Its art is drawn for an 80 px tile against DE's 96 (beach tile 81 x 41, TASK-688 step B).
    "_ART_SCALE": 1.2,
    # The 1997 game's five upgrades at the same consts; which stored variant the upgraded art draws is unmeasured.
    "_AGE_UPGRADE_HOLDOUTS": _AOE1_VALUES["_AGE_UPGRADE_HOLDOUTS"],
    "_ART_INVARIANT_HOLDOUTS": {
        346: "Missle-Boat_Stone_Fire, hidden in the editor: a projectile (type 60), Egyptians' fire effect angle_count 1 vs 32",
    },
}
# A classic graphic's stem: its SLP id, the file DEscape's derived root holds for it.
_SLP_STEM = re.compile(r"slp_\d+")
# Set by _select_dataset(): a game whose graphics are SLPs (_game_root.SLP_ART).
_SLP_ART = False
# Set by _select_dataset(): a game whose graphics are loose SLPs named by template (_game_root.NAMED_SLP_ART).
_NAMED_SLP = False


def _select_dataset(dataset: str) -> None:
    """Swaps every hand-measured const list for its RoR, 1999, 1997, HD or AoE:DE value
    (_ROR_VALUES, _AOC_VALUES, _AOE1_VALUES, _HD_VALUES, _AOEDE_VALUES), and RoR's holdouts in, for that dataset's run."""
    global _ART_INVARIANT_HOLDOUTS, _SLP_ART, _NAMED_SLP
    if dataset in _game_root.NAMED_SLP_ART:
        assert _AOEDE_VALUES.keys() <= globals().keys(), "_AOEDE_VALUES names no list"
        globals().update(_AOEDE_VALUES)
        _NAMED_SLP = True
    elif dataset == _game_root.ROR:
        assert _ROR_VALUES.keys() <= globals().keys(), "a _ROR_VALUES key names no list"
        globals().update(_ROR_VALUES)
        _ART_INVARIANT_HOLDOUTS = _ROR_ART_INVARIANT_HOLDOUTS
    elif dataset in _game_root.SLP_ART:
        values = {_game_root.AOC: _AOC_VALUES, _game_root.AOE1: _AOE1_VALUES, _game_root.HD: _HD_VALUES}[dataset]
        assert values.keys() <= globals().keys(), "an SLP game's values name no list"
        globals().update(values)
        _SLP_ART = True


def _slp_stems(graphics: list, archives) -> None:
    """A classic run: renames each graphic whose SLP the archives hold to its slp_<id> stem.
    Any other keeps its .dat name, which _looks_modern() rejects, so it resolves through its deltas."""
    for graphic in graphics:
        if graphic is not None and graphic.slp >= 0 and archives.has("slp", graphic.slp):
            graphic.file_name = f"slp_{graphic.slp}"


def _named_stems(graphics: list, folder) -> None:
    """An AoE:DE run: renames each graphic whose x1 file the folder holds to that casefolded stem,
    the name DEscape's derived root keeps it under, and records the held stems for _looks_modern().
    Any other keeps its template or legacy name, so it resolves through its deltas or not at all."""
    import _aoede_art

    global _NAMED_STEMS
    held = set()
    for graphic in graphics:
        stem = _aoede_art.x1_stem(graphic.file_name) if graphic is not None else None
        if stem is not None and folder.has(stem):
            graphic.file_name = stem
            held.add(stem)
    _NAMED_STEMS = frozenset(held)


def _drawn_stems(*tables: object) -> set[str]:
    """Every `file_name` string anywhere in the given tables: entries, pieces, flags, building art."""
    found: set[str] = set()
    stack = list(tables)
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            name = item.get("file_name")
            if isinstance(name, str):
                found.add(name)
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def _install_record(install: Path, dataset: str, folder, terrains, entries, building_art) -> dict[str, object]:
    """An AoE:DE run's compatibility record (_aoede_art.install_record()): the stems the graphic and
    building art tables draw plus the terrain textures gen_terrain_texture_map names."""
    import _aoede_art

    stems = _drawn_stems(entries, building_art) | set(_aoede_art.texture_stems(terrains, folder).values())
    unheld = sorted(stem for stem in stems if not folder.has(stem))
    if unheld:
        raise SystemExit(f"the tables draw {len(unheld)} file(s) Assets/SLP lacks: {unheld[:5]}")
    try:
        return _aoede_art.install_record(install, _game_root.dat_subpaths(dataset)[0], stems)
    except (KeyError, ValueError, OSError) as exc:
        raise SystemExit(f"compatibility record: {exc}") from None


def _scale_art(entries: list[dict[str, object]]) -> None:
    """Multiplies _ART_SCALE into each entry's and each piece's art_scale, once per dict (entries can share one)."""
    if _ART_SCALE == 1.0:
        return
    seen: set[int] = set()
    for entry in entries:
        for item in (entry, *entry.get("pieces", ())):
            if id(item) not in seen:
                seen.add(id(item))
                item["art_scale"] = _ART_SCALE * float(item.get("art_scale", 1.0))


# Set by _narrow_to_dat(): a data mod's .dat, not the dataset's own.
_DATA_MOD_DAT = False


def _defines(units: list, unit_const: int) -> bool:
    """Whether the .dat has this const: older ones (VER 7.7) end sooner and hold
    nameless, graphic-less placeholders where later consts went."""
    if not 0 <= unit_const < len(units) or units[unit_const] is None:
        return False
    unit = units[unit_const]
    return bool(unit.name) or (bool(unit.standing_graphic) and unit.standing_graphic[0] >= 0)


def _narrow_to_dat(units: list, graphics: list) -> None:
    """GH #58: drops each hand-measured const the data mod's .dat lacks, so the
    guards still raise on a const it has but changed, never on one it lacks.
    This narrowing comes first; a const the mod has but changed then trips its
    guard, which derive()'s lenient run (GH #262) turns into a warning."""
    global _EXTRA_ANGLE_CONSTS, _COMPOSITE_SCOPE, _PIECE_SLOTS, _TOWN_CENTRE_SCOPE, _AGE_ART_SCOPE
    global _ANNEX_TREE_SCOPE, _BODY_GRAPHIC_OVERRIDES, _UNDERWATER_BODY_CONSTS
    global _BODY_FRAME_OFFSETS, _PARTICLE_CONSTS, _ART_INVARIANT_HOLDOUTS, _DATA_MOD_DAT
    _DATA_MOD_DAT = True

    def keep(consts):
        return frozenset(c for c in consts if _defines(units, c))

    _EXTRA_ANGLE_CONSTS = keep(_EXTRA_ANGLE_CONSTS)
    _COMPOSITE_SCOPE = keep(_COMPOSITE_SCOPE)
    _TOWN_CENTRE_SCOPE = keep(_TOWN_CENTRE_SCOPE)
    _AGE_ART_SCOPE = keep(_AGE_ART_SCOPE)
    _ANNEX_TREE_SCOPE = keep(_ANNEX_TREE_SCOPE)
    _UNDERWATER_BODY_CONSTS = keep(_UNDERWATER_BODY_CONSTS)
    _PARTICLE_CONSTS = keep(_PARTICLE_CONSTS)
    _PIECE_SLOTS = {c: v for c, v in _PIECE_SLOTS.items() if _defines(units, c)}
    _BODY_GRAPHIC_OVERRIDES = {c: v for c, v in _BODY_GRAPHIC_OVERRIDES.items() if _defines(units, c)}
    _ART_INVARIANT_HOLDOUTS = {c: v for c, v in _ART_INVARIANT_HOLDOUTS.items() if _defines(units, c)}
    names = {g.file_name for g in graphics if g is not None}
    _BODY_FRAME_OFFSETS = {name: v for name, v in _BODY_FRAME_OFFSETS.items() if name in names}


def _check_particles_and_fish(
    entries: dict[str, dict[str, object]], particles: dict[int, str], fish_bodies: dict[int, str],
) -> None:
    """Refuses a listed particle const or fish that got no particle or body
    entry. Lenient, a particle const counts only with no entry at all (one
    drawn as a plain sprite counts nothing), every fish without its underwater
    body counts (it is drawn wrong), and a lone unused frame offset counts nothing."""
    if set(particles) != _PARTICLE_CONSTS:
        _game_root.refuse(
            f"particle consts emitted {sorted(particles)}, listed {sorted(_PARTICLE_CONSTS)}. "
            f"Re-verify _PARTICLE_CONSTS against the .dat",
            "the others are not drawn",
            kind="not_drawn",
            subject=tuple(sorted(c for c in _PARTICLE_CONSTS - set(particles) if str(c) not in entries)),
        )

    missing_fish = sorted(_UNDERWATER_BODY_CONSTS - set(fish_bodies))
    unused_offsets = sorted(set(_BODY_FRAME_OFFSETS) - set(fish_bodies.values()))
    if missing_fish or unused_offsets:
        _game_root.refuse(
            f"fish body overrides not applied: consts {missing_fish}, frame offsets "
            f"{unused_offsets} -- re-verify against the .dat",
            "those fish are not drawn",
            kind="not_drawn",
            subject=tuple(missing_fish),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "aoe2de_root",
        type=Path,
        help="Path to the AoE2DE install root (contains resources/_common/...)",
    )
    parser.add_argument(
        "--scan-sld",
        action="store_true",
        help="Also report how many entries have a readable .sld in this install",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "descape",
        help="Where to write both JSON tables (default: descape/)",
    )
    _game_root.add_dataset_argument(parser)
    args = parser.parse_args()
    _game_root.set_lenient(args.lenient)
    _select_dataset(args.dataset)

    dat_path = _game_root.dat_path(args.aoe2de_root, args.dataset, args.dat)
    if not dat_path.is_file():
        raise SystemExit(f"Not found: {dat_path}")

    data = _game_root.parse_dat(dat_path)
    graphics = data.graphics
    if _SLP_ART:
        try:
            graphics_dir = _game_root.slp_art(args.aoe2de_root, args.dataset)
        except FileNotFoundError as exc:
            raise SystemExit(f"Not found: {exc}") from None
        particles_dir = None
        _slp_stems(graphics, graphics_dir)
    elif _NAMED_SLP:
        try:
            graphics_dir = _game_root.named_slp_art(args.aoe2de_root, args.dataset)
        except FileNotFoundError as exc:
            raise SystemExit(f"Not found: {exc}") from None
        particles_dir = None
        _named_stems(graphics, graphics_dir)
    else:
        graphics_dir = _game_root.folder(args.aoe2de_root, args.dataset, "resources/_common/drs/graphics")
        particles_dir = _game_root.folder(args.aoe2de_root, args.dataset, "resources/_common/particles")
    units = data.civs[0].units
    own_dat = _game_root.dat_path(args.aoe2de_root, args.dataset)
    if args.dat is not None and not (own_dat.is_file() and dat_path.samefile(own_dat)):
        # The install's own .dat through --dat (a stock derive) is no data mod: it must reproduce the shipped tables.
        _narrow_to_dat(units, graphics)
    body_positions = _body_delta_positions(units, graphics)
    building_consts = {
        c for c, u in enumerate(units) if u is not None and u.type == _BUILDING_TYPE
    }
    ages = _age_upgrades(data, building_consts)
    annex_upgrades = _annex_upgrades(ages)

    entries: dict[str, dict[str, object]] = {}
    overridden: dict[int, tuple[str, str]] = {}
    secondary = Counter()
    skipped = Counter()
    composited: set[int] = set()
    gate_composited: set[int] = set()
    tree_composited: set[int] = set()
    fish_bodies: dict[int, str] = {}
    shell_composited: set[int] = set()
    draw_listed: set[int] = set()
    particles: dict[int, str] = {}

    for unit_const, unit in enumerate(units):
        if unit is not None:
            standing = unit.standing_graphic
            secondary["set" if len(standing) > 1 and standing[1] >= 0 else "unset"] += 1
        entry, kind = _entry_for(
            units, graphics, graphics_dir, unit_const, body_positions, annex_upgrades,
            particles_dir,
        )
        if entry is None:
            skipped[kind] += 1
            continue
        entries[str(unit_const)] = entry
        if kind == "gate":
            gate_composited.add(unit_const)
        elif kind == "tree":
            tree_composited.add(unit_const)
        elif kind == "composite":
            composited.add(unit_const)
        elif kind == "override":
            shell = graphics[unit.standing_graphic[0]]
            overridden[unit_const] = (shell.file_name, str(entry["file_name"]))
        elif kind == "underwater":
            fish_bodies[unit_const] = str(entry["file_name"])
        elif kind == "shell_deltas":
            shell_composited.add(unit_const)
        elif kind == "draw_list":
            draw_listed.add(unit_const)
        elif kind == "particle":
            particles[unit_const] = str(entry["file_name"])

    _check_particles_and_fish(entries, particles, fish_bodies)

    for unit_const, entry in entries.items():
        if "dx" in entry and "pieces" in entry:
            _game_root.refuse(
                f"unit_const {unit_const} has a top-level dx/dy beside pieces -- "
                f"sprite_pieces_for() would draw the pieces and drop the offset",
                "drawn without its pieces",
                kind="parts_dropped",
                subject=int(unit_const),
            )
            del entry["pieces"]
        parents = sum(1 for piece in entry.get("pieces", ()) if piece.get("parent"))
        if "pieces" in entry and parents != 1:
            _game_root.refuse(
                f"unit_const {unit_const} emitted {parents} parent pieces, not exactly 1 -- "
                f"sprite_pieces_for() bails on the parent, so this must be unambiguous",
                "drawn without its pieces",
                kind="parts_dropped",
                subject=int(unit_const),
            )
            del entry["pieces"]

    # The age techs alone still drive the annexes: a persisting upgrade (49 -> 150 at
    # every age) would trip _annex_upgrades()' "target at two ages" check.
    generic, civ_ages = ages, None
    if _START_UPGRADE_TECHS is not None:
        start = _start_upgrades(data, building_consts)
        _check_start_upgrades(data, building_consts, start)
        generic, civ_ages = start.generic, start.per_civ
    age_art = _age_art(data, graphics, graphics_dir, body_positions, ages) if _AGE_ART_SCOPE else None
    unit_art = _unit_art(data, graphics, graphics_dir, body_positions, entries, building_consts, particles_dir)
    building_art = _building_art(
        data, graphics, graphics_dir, body_positions, entries, building_consts, generic, annex_upgrades, civ_ages,
        age_art, unit_art,
    )
    _scale_art([*entries.values(), *building_art["entries"]])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    art_path = args.out_dir / "building_art_map.json"
    art_path.write_text(json.dumps(building_art, indent=1) + "\n")
    print(f"Wrote {art_path} ({art_path.stat().st_size} bytes)")

    out_path = args.out_dir / "unit_graphic_map.json"
    table: dict[str, object] = {
        "_comment": (
            "unit_const -> standing .sld graphic -- see "
            "tools/gen_unit_graphic_map.py"
        ),
        "graphics": dict(sorted(entries.items(), key=lambda kv: int(kv[0]))),
    }
    if _NAMED_SLP:
        own = _game_root.dat_path(args.aoe2de_root, args.dataset)
        if not (own.is_file() and dat_path.samefile(own)):
            raise SystemExit("--dat: the compatibility record describes the install's own .dat, not another")
        table["install_record"] = _install_record(
            args.aoe2de_root, args.dataset, graphics_dir, data.terrain_block.terrains, entries, building_art,
        )
    out_path.write_text(json.dumps(table, indent=2) + "\n")
    print(f"Wrote {len(entries)} graphic entries to {out_path}")
    print(f"  units skipped: {dict(sorted(skipped.items()))}")
    print(f"  body-graphic overrides applied: {len(overridden)}/{len(_BODY_GRAPHIC_OVERRIDES)}")
    for const, (shell, body) in sorted(overridden.items()):
        print(f"    {const}: {shell} -> {body}")
    print(f"  fish underwater bodies: {len(fish_bodies)}/{len(_UNDERWATER_BODY_CONSTS)}")
    for const, body in sorted(fish_bodies.items()):
        entry = entries[str(const)]
        shift = f" at ({entry['dx']}, {entry['dy']})" if "dx" in entry else ""
        print(f"    {const}: {body}{shift}")
    sail_piece_counts = Counter(len(entries[str(c)].get("pieces", ())) for c in shell_composited)
    print(f"  shell-delta (ship sail) entries: {len(shell_composited)}: {sorted(shell_composited)}")
    print(f"    piece-count histogram: {dict(sorted(sail_piece_counts.items()))}")
    if _CLASSIC_DRAW_LISTS:
        draw_counts = Counter(len(entries[str(c)]["pieces"]) for c in draw_listed)
        print(f"  classic draw-list entries: {len(draw_listed)}, pieces per entry {dict(sorted(draw_counts.items()))}")
    print(f"  particle entries: {len(particles)}/{len(_PARTICLE_CONSTS)}")
    for const, effect in sorted(particles.items()):
        print(f"    {const}: {effect} at scale {entries[str(const)]['art_scale']}")
    flagged = {c: e["garrison_flags"] for c, e in entries.items() if "garrison_flags" in e}
    flag_counts = Counter(len(flags) for flags in flagged.values())
    print(f"  garrison-flag entries: {len(flagged)}, flags per entry {dict(sorted(flag_counts.items()))}")
    print(f"    flag files: {sorted({f['file_name'] for flags in flagged.values() for f in flags})}")
    print(f"  standing_graphic[1]: {dict(sorted(secondary.items()))}")
    print(f"  composite (pieces) entries: {len(composited)}/{len(_COMPOSITE_SCOPE)} scoped consts")
    not_composited = sorted(_COMPOSITE_SCOPE - composited)
    if not_composited:
        print(f"    in scope but no entry (expected -- legacy shell): {not_composited}")
    print(f"  annex-tree entries: {sorted(tree_composited)}")
    gate_piece_counts = Counter(len(entries[str(c)].get("pieces", ())) for c in gate_composited)
    print(f"  gate (class {_GATE_CLASS}) composite entries: {len(gate_composited)}")
    print(f"    piece-count histogram: {dict(sorted(gate_piece_counts.items()))}")

    if args.scan_sld:
        status = Counter()
        distinct: dict[str, str] = {}
        for entry in entries.values():
            name = str(entry["file_name"])
            if name not in distinct:
                distinct[name] = _sld_status(graphics_dir / f"{name}.sld")
            status[distinct[name]] += 1
        by_file = Counter(distinct.values())
        total = sum(status.values())
        ok = status["ok"]
        print(f"  .sld scan of {graphics_dir}:")
        print(f"    consts with a readable .sld: {ok}/{total} ({100 * ok / total:.1f}%)")
        print(f"    by const: {dict(sorted(status.items()))}")
        print(f"    by distinct file: {dict(sorted(by_file.items()))}")


if __name__ == "__main__":
    main()
