# Map Tools

These commands work on the whole map, or on many objects at once, from any mode. They live in the Map, Edit and Tools menus. Each one that changes the map is one undo step, except Resize Map, which cannot be undone. For an edit none of them covers, **Tools > Scripts** runs your own Python against the open map, also as one undo step, and **Tools > Addons** holds commands that addons add: see [Scripts and Addons](scripts-and-addons.md). To repeat a run of terrain edits at other spots, record it as a macro: see [Macros](macros.md).

## Resize Map

**Map > Resize Map…** grows or shrinks the open map, keeping any of nine anchors in place: a corner, the middle of an edge, or the centre. Terrain, elevation, objects, and trigger areas and locations move with the map. New ground is plain grass at the height of the old edge beside it, so no cliff-like jump appears. It opens on the anchor you last chose with Resize, until you quit DEscape. On a very large file whose triggers have not been read yet, a progress window reads them first, and **Cancel** there leaves the map as it was without opening the dialog.

Pick one of the game's map sizes under Size, or type any size in the box beside it; the open map's size is marked "current". Enter in the Size row shows what that size would do without resizing, and a size below the minimum says so and leaves Resize greyed out. A size that is not one of the game's own shows a warning, and a very small one (under 36×36) a second one, since the game may crash on it; neither stops the resize.

The dialog's preview shows how the new map will sit over the old one, and follows the current view: a diamond in an isometric view, a square in top-down Flat. The solid outline is the new map, the dashed one the old map, and the small ring marks the anchor. Pale ground is new. The dark area is cut off, along with everything on it. Red points are player objects that will be deleted, and anything the new edge cuts through. Trees and other GAIA objects in the dark area get no mark of their own, so the dialog's count can be larger than the number of red points.

Objects that end up off the map, or that the new edge would cut through, are deleted together with anything garrisoned in them. The dialog says how many before you commit, and how many trigger references would then point at a deleted object. Trigger areas are shifted only in files whose triggers DEscape can write back; otherwise the dialog warns that they are left as they were.

A resize cannot be undone. Your unsaved edits are carried into the resized map, still unsaved, but the undo history is cleared. Only square maps for now. A script can do the same through the [batch editing API](https://github.com/Combinebobnt/DEscape#scriptable-batch-edits): `batch_api.resize_map(scenario, 168, 168, "CENTER")`.

In the in-game editor, this is the Map tab's Extend Map.

## Mirror Map

**Map > Mirror Map…** copies one part of the map onto the rest by reflection or rotation, for a fair layout. Pick a Symmetry (two-way mirrors, a 180° turn, four-way and eight-way, and approximate three-way and six-way modes for three or six players) and the Source slice, which is shaded on the map. Tick what to copy: Terrain, Elevation and Units.

With Units ticked, every other slice's units are rewritten from the source slice. Units with a real facing turn to match, a wall's run turns with the mirror, and a gate becomes the orientation it is mirrored into, its corner pieces with it. Bridges, chains, longhouses and blockers do the same, and a bridge's end pieces stay at its ends. A cliff takes the piece and shape that cover exactly its mirrored tiles, so a cliff face toward the camera stays toward it; under the West ↔ North, West ↔ South, 4-way rotational, 4-way map axes and 8-way modes a corner cliff has no such shape, so it is copied unchanged and counted, for you to redraw. So is the odd piece some cliff families lack the mirrored shape of, in any mode. Overlapping copies chooses what happens where a copy would land on an original: refuse the whole mirror, skip those copies, or place them anyway. A bridge piece on the mirror line whose copy is a different piece (it runs the other way) counts as landing on its original. Grass, plants, flowers and other objects units can walk through never count as overlapping: their copies land anywhere, and other copies may land on them. Rotate ownership by moves each slice's copies that many places further along the scenario's player list than the slice before; GAIA's units stay GAIA's.

Preview applies the mirror and leaves the dialog open, so you can look at the result. Changing an option or pressing Cancel takes the preview back, and Apply keeps it. Until you quit DEscape, the dialog opens with the options you last applied; Cancel leaves them as they were. Mirror Map needs a square map. In the in-game editor, the closest thing is the Terrain tab's Map Copy.

## Disabled Objects

**Map > Disabled Objects…** chooses which buildings, units and technologies each player cannot use. Pick a player, then move entries between the Available and Disabled lists on the Buildings, Units and Techs tabs. OK applies every player's changes as one undo step. The Players panel has the same dialog. In the in-game editor, this is the Options tab's Disable Objects.

## Swap Players

**Map > Swap Players…** makes two players exchange slots: their units, settings and disabled objects, and optionally their trigger references and diplomacy, as one undo step. The Players panel has the same dialog; [Players](players.md) covers what moves.

## Map Analysis

**Tools > Map Analysis…** checks the open map for common problems before you ship it, and changes nothing. It covers illegal elevation steps, off-map and off-grid objects, units so close to the map's edge that the game moves them when it loads the scenario, objects on terrain they can't stand on or inside each other, GAIA-only objects owned by a player, two units sharing an id or an id at or above the next unit id, objects and terrains the game's data doesn't have (a data mod's, opened without it), dangling trigger, unit and garrison references, a garrison its host can't hold, trigger display order, players with no units, units of a player the scenario doesn't define, player units stranded on small land areas, non-ASCII characters in XS scripts (Script Call bodies, an embedded script and the named script file), missing scenario instructions and a map that is not square.

Its XS checks read every Script Call body together with the embedded script or the named script file, the way the game joins them into one script. One reports Script Call bodies the game will not run: a bare call with arguments, a call to a function nothing defines, and a function two bodies both define. The other runs the bundled xs-check linter by Alian713 over the joined script and lists its errors and warnings (undefined names, wrong types, syntax errors), each with its trigger and line; double-click a row to open its entry. Where xs-check can't run (no build for your system, or on Linux a system older than glibc 2.34), the check says it is unavailable rather than clean, and so does a script hidden behind another script's syntax error. xs-check does not catch non-ASCII characters, which have their own check.

Its trigger checks report areas and locations off the map, a Create Object or Place Foundation effect that puts a unit on terrain it can't stand on, incomplete triggers (the rule that colours the trigger list), a condition or effect naming a player the scenario doesn't define, and a disabled trigger that no Activate Trigger effect names.

Its Train and research buttons check warns when a Change Train Location, Add Train Location or Change Research Location effect's button won't show: a unit the civ can't have, a tech the player's starting age already researched, one hidden by a lower-id unit, a covered tech, or a slot with no button.

Each finding is an Error, a Warning or Info, and a check that could not run says why. A long finding wraps onto more lines to fit the dialog, and hovering one shows its whole text. Missing scenario instructions are listed but left out of the summary line's finding count, and a map whose only finding is that one counts as clean on every check: campaign scenarios usually keep their instructions outside the scenario file. Findings are marked on the map while the dialog is open. Double-click one to jump to its tile, unit or trigger (a trigger finding opens Triggers mode on that trigger), and press Refresh to check again after a fix. A trigger finding still finds its trigger after triggers are added, deleted or moved; when its trigger has been deleted since the check, or its condition or effect changed, it selects nothing in its place: the Status Log says so and asks for a Refresh, and a changed condition or effect selects only its trigger.

## Find and Replace

**Edit > Find and Replace…** searches every placed object, including ones hidden by the Filters menu, garrisoned or off the map. Its Objects tab searches by name (substring or regex, `#id` for an exact type, optionally captions too), owner, category, kind, specific types and area. The kinds match the Filters menu's: Trees, Eye candy (the passable kind, such as grass and flowers), Obstacles (rocks, ruins, statues and other eye candy that blocks units), Walls and gates, and Invisible.

Tick the results to select them on the map, delete them (deleting a cliff gives the run it leaves its end cap back), change their owner, replace them with another object type or export them as CSV (an Age of Empires (1997) file shown with Return of Rome data exports the Return of Rome ids its objects are matched to). A replaced object keeps its id, so triggers and garrisons that name it still work. Replacing objects with a gate clears the walls under each new gate and reshapes those beside it, in the same undo step. Replacing objects with a wall, or a wall or gate with something else, reshapes the walls beside it too, and a new wall takes the shape its neighbours give it. Replace offers to retarget the trigger effects that select it by type, in the same undo step. Double-click a result to centre the map on it. Each operation is one undo step.

The Triggers tab searches and edits trigger text and types; see [Triggers](triggers.md).

## Scatter Units in Region

**Edit > Scatter Units in Region…** places random copies of the object picked in the Units panel, for the owner you choose. The area is a region drawn with the Select tool in Terrain mode, or the bounding box of the units selected in Units mode, grown by a few tiles. Restrict it to any tile, water only or one terrain, ask for a count or a density, set the seed, jitter and minimum spacing, and tick Random facing/variant to give each copy a random facing, or a random variant for trees and other scenery. The live eligible-tile count is exactly what gets placed, except that an object bigger than one tile (a building, a deep fish, a shipwreck, a cliff) snaps to the game's grid and is skipped where its footprint would hang outside the eligible tiles. GAIA-only objects always go to GAIA. The dialog opens with your last scatter's settings, except the area and the terrain, until you quit DEscape.

Its other mode, Move the selected units, moves each selected unit to a random tile of the area instead, keeping every other field.

## History and Clipboard History

**Edit > History…** lists every edit you can undo, from Opened file down. The current one is bold, undone ones are grey and a tick marks the state last saved. Double-click an entry, or press Jump Here, to undo or redo up to it. Select several entries and press Save as Macro… to turn edits you already made into a macro (see [Macros](macros.md), "Saving edits you already made").

**Edit > Clipboard History…** keeps the last regions or units you copied this session. Set Active (or a double-click) picks the one Paste uses. Paste lands on the tile under the mouse, so click the map, hover where it should go, then paste.

### Prefabs

A prefab is a copy saved for good, to paste into any map in a later session. **Edit > Save as Prefab…** saves the active clipboard entry under a name (the Clipboard History window's Save as Prefab… button saves the selected one), and a name already in use asks before replacing it. **Edit > Prefabs…** opens the same window on its Prefabs tab: Use (or a double-click) makes a prefab the active clipboard entry, then paste it like any copy. A prefab keeps its terrain, layered terrain, elevation and units, garrisons included, but no triggers.

Each prefab is one file in a `prefabs` folder beside DEscape's settings file. Open Folder shows it, and copying files in or out of it is how prefabs are shared. A prefab copied from a Return of Rome file is marked with the game's name and refused in an Age of Empires II file, and the other way round, as a copy is; one copied from an older .scn, .scx or .scx2 file is marked older format. Using a prefab whose units are objects this game data does not define, such as a data mod's, says how many in the status log.
