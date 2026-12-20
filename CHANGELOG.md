# Changelog

Notable changes to DEscape, newest first. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), except versioning:
`MAJOR.MINOR` only, no patch number. Pushing a `v*` tag builds every
platform and drafts a GitHub Release, but the thing a patch number usually
buys - "bugfix only, safe to upgrade blindly" - still doesn't apply here;
every release, fix or feature alike, bumps the minor. `1.0` is reserved for
whenever the on-disk write path is trusted enough to not need Save As as a
safety net.

What belongs here: changes someone using or building DEscape would notice -
new tools, rendering/write-path changes, fixed bugs, anything that changes
how the app behaves or how you run it.

What does not: routine scaffolding, doc tweaks, refactors with no observable
effect, and work in progress. Git history already covers those, and a
changelog padded with them stops being read.

Each entry is one or two lines: what changed, for a human skimming the
file. Verification detail and rationale belong in the commit itself (git
history already keeps it); if an entry would otherwise restate a doc's
content, link the doc instead of summarizing it.

## [Unreleased]

### Added

- Help > Find Command… (Ctrl+Shift+P, rebindable) searches every command by name, alias or key and runs it, including
  macros, scripts and addon commands. Each row shows its menu and key; a command that cannot run now is listed greyed
  with the reason.
- **Reset text boxes** (GH #188): a button on the Tool Options row in Messages and Triggers modes puts every text box
  of that mode back to its default height, and the reset holds after a restart. (contributed by @teslatankx, #407)

### Changed

- **Hovered tile line in every mode**: the line describing the tile under the cursor now sits at the bottom of the side panel in every mode, as in Terrain mode; hover it for the full text when the panel is narrow.
- **The first zoom into the finest level sharpens sooner when the computer is busy.**
- **Help > Debug Log stays open while you edit**: the window no longer blocks the map, so painting, placing and the menus keep working with it open; opening it again brings it forward with the latest lines.
- **Test harness pinned, `tools/ci_parity.sh --fresh-venv`**: pytest-xdist and pytest-qt are pinned in `requirements-dev.txt`, `ci_parity.sh` refuses a `.venv` that doesn't match the pins, and `--fresh-venv` runs it on a throwaway venv with what CI would install today.

### Fixed

- **Layered water and shores blend** (GH #13): where a layered tile meets a tile that blends as the same terrain, such as Water Medium under a Water layer beside plain Water, the layer now fades across the edge instead of leaving a hard diamond.
- **No sand points on layered shores** (GH #13): where a wet-sand layer covers both sand and water beside a plain sand tile, the sand tile's corners now fade into the wet band like its edges instead of showing as sharp sand points. Likewise, wherever two tiles layered with one terrain over different grounds meet a third, the one over the higher-ranked ground now draws on top at their shared corner.
- **Age of Kings / The Conquerors cliffs on an empty frame**: a cliff placed on a frame its 1999 art leaves empty now shows the marker instead of a stray dot.
- **Settings > Game after a UI font change**: the tab no longer draws its notes over the scanned-folders list, and the list keeps showing five rows.
- **Status lines after a UI font change**: the green and red status lines in Settings, Find and Replace and Mirror Map now follow a live UI font size change.
- **Zooming on maps with layered terrain**: zooming in is smooth again; tiles beside a layered tile no longer stall each new area at the closest zoom levels (a slowdown since 0.12).
- **Scrolling a panel over a field**: scrolling a panel with the pointer over a number box, dropdown or the facing dial no longer changes it (in the Units Inspector it moved the selected unit); click the field first to use the wheel on it.
- **Object State labels** (GH #402): the Object State field of Objects in Area and Remove Object shows the game's own list (Foundation, Almost Alive, Alive, Resource, Dying, Dead, Undead, Remove) in the trigger form and the Detail text, where value 3 read "Dead" though the game calls it Resource. (contributed by @teslatankx, #406)
- **Nessie**: the game's invisible Nessie object now draws as an invisible-object marker instead of a grey placeholder tile, and counts as an invisible object everywhere (Show Invisible Objects, the Eraser's Invisible Objects target, Map Analysis).

## [0.12] - 2026-12-15

### Added

- **Cliff tool Facing**: a Front / Back option on the Cliff tool's row lays a run's low back ridge on purpose; the Rotate commands and the wheel's rotate bindings flip it, before a drag or during one. A diagonal staircase drag now faces the same way however the drag starts ([terrain guide](descape/help/terrain.md)).
- **Map Analysis: XS script errors**: two new checks read every Script Call body with the embedded or named script, as the game joins them. One flags Script Calls the game will not run (a bare call with arguments, a call to an undefined function, a function two bodies define); the other runs the bundled xs-check linter and lists its errors with their trigger and line.
- **Check Script** in Trigger Details: a button under a Script Call's box checks that script as Map Analysis does, joined with the other Script Call bodies and the script file, and lists its problems by line and column ([triggers guide](descape/help/triggers.md)).
- **Map Analysis: non-ASCII characters in XS scripts**: flags a character outside ASCII in a Script Call body, an embedded script or the named script file, which can stop AoE2:DE from running the script at all.
- **Map Analysis: units the game moves in from the map edge** (GH #152): lists each unit or resource so close to the map's edge that AoE2:DE moves it inward when it loads the scenario, and where it lands.
- **Regional unit art** (GH #284): units draw their owner's architecture's look, as in the game: monks, kings, trade carts, merchants, ship sails and ram flags (the Chronicles civilizations' unit lines by the same rule, unchecked in game).
- **Unit captions** (GH #283): the Units Inspector's Caption box shows and edits a unit's caption, for one unit or every selected one.
- **Recent files kept** (Settings > General): choose how many scenarios File > Open Recent lists, 1 to 50 (default 10).
- **Paste from Age of Empires into Return of Rome**: a region or units copied from an Age of Empires or Age of Empires: Definitive Edition scenario shown with Return of Rome's data paste into a Return of Rome scenario, with the terrain, objects and tree looks it showed; walls join, and objects with no match are left out and counted.
- **Text tool** (Terrain mode): type a line of text on the Tool Options row and click to write it in the picked terrain, reading left to right in the game's view or along the tile grid, at Scale 1 to 8.
- **Move a selected region**: Ctrl+drag inside a Select region moves its terrain, elevation and units, which stay the same units; it joins a flip or turn as one undo step.
- **A key per saved macro**: each macro gets its own row in Settings > Keybinds, which runs it at the hovered tile.
- **Keys in button tooltips**: toolbar and panel buttons whose command has a key show it in their tooltip, such as the Rotate buttons, the Mode and Elevation View rows, Brush size and the Triggers and Garrison buttons, and follow a rebind.
- **A key per script and addon command**: each gets its own row in Settings > Keybinds, under Scripts or Addons; a key given to one whose file is gone is kept until it returns.
- **Macro Orientation**: Tools > Macro Orientation runs every macro turned or flipped, so one stamp lays in all eight orientations.
- **Import Triggers from Scenario** (GH #318): File menu or a trigger's right-click menu. Pick triggers from a file that
  isn't open and add them below the current one, as a paste from another scenario, in one undo step.
- **Selection handles** (GH #294): drag a Select region's handles to resize it, a Units-mode group's box
  handles to spread or contract the units, and a round knob to turn either, or a paste, in quarter turns.
- **Theme: System** (GH #189) follows your OS light or dark setting. It is the default on a fresh
  install and for anyone who never picked a theme; a theme you picked stays.
- **Range with technologies** (GH #49): the Inspector shows a selected building's range with every
  technology its owner's civilization can research, and lists each one in the tooltip.
- **View > Range Rings > Selected Auras and All Auras** (GH #39) outline the area a hero's aura
  reaches, and that of other aura units such as the Strategos or the Caravanserai (square). Only
  the auras the game shows are drawn, from the base game data; the colour is Settings > Appearance's
  Aura ring.
- **Age of Empires (1997) and Rise of Rome scenarios** (GH #312) open view-only: the map, units,
  players and messages. With your own Age of Empires (Rise of Rome) install set in Settings >
  Advanced > Game data they show with that game's units, names, art and terrain, and otherwise
  with Return of Rome's data, each object matched to its Return of Rome counterpart by a table,
  forests and rocks drawn in varied looks.
- **Age of Empires: Definitive Edition scenarios** (GH #313): `.aoescn` files open view-only from
  File > Open or a drop, shown with Return of Rome's data through the same table, which now also
  covers that game's own shrubs, trees and heroes, and its own grass, sand, dirt, road and forest
  terrains.
- **File > Convert to .aoe2scenario…** (GH #315): makes an editable AoE2:DE scenario from an open
  Age of Kings, The Conquerors or HD Edition one, following the game's own editor import as
  measured on The Conquerors files. Triggers are not carried yet; the status log lists everything
  left out, and counts the cliffs the original game left invisible, which AoE2:DE draws. Also
  `batch_api.convert_legacy()`.
- **Older scenarios' triggers** (GH #316): an Age of Kings, The Conquerors or HD Edition scenario
  lists its triggers, conditions and effects read-only in Triggers mode, named as in the older games.
- **Macros** (GH #321): Tools > Record Macro records a run of Terrain mode edits, Place Unit clicks and wall drags, Unit Line and Unit Shape, the Unit Brush,
  Convert, Eraser and Cliff strokes, Scatter Units in Region, a region's Flip and Rotate Group, Mirror Map, Find and Replace's object actions, Map Options, Players, Diplomacy and Messages fields, and selections, and Run Macro Here repeats it at the hovered
  tile (with the mouse off the map, the last tile hovered; or where it was recorded) as one undo step, re-rolling random trees and scatter. Tools > Manage Macros… renames, deletes and runs them
  ([macros guide](descape/help/macros.md)).
- **Edit a saved macro**: Manage Macros' Edit Steps… reorders, repeats and removes a macro's steps, and Edit Values… changes a
  terrain or unit tool step's terrain, Target, Owner and Tool Options ([macros guide](descape/help/macros.md)).
- **A macro that calls another**: Edit Steps' Add Call… adds a step that runs another saved macro at a chosen tile, so a
  hill and the cliffs that ring it run as one undo step ([macros guide](descape/help/macros.md)).
- **Cancel a long macro run**: a macro run that takes more than a moment shows its progress, and its Cancel takes the run back.
- **Save as Macro from History**: select edits in Edit > History… and press Save as Macro… to save them as a macro
  without having recorded them ([macros guide](descape/help/macros.md)).
- **Macros record edits to selected units**: in Units mode, Rotate, Cycle Variant, an arrow-key nudge, Delete, Flip
  Selection, Rotate Group, a Move drag and a spread of the selected units' box with its handles are recorded, and a run finds the units at the same points where it lands
  ([macros guide](descape/help/macros.md)).

- **Nine more Map Analysis checks** (GH #282), on unit ids, game data, garrisons, players and
  triggers ([map tools guide](descape/help/map-tools.md)); a trigger finding opens its trigger.
- **Opens a scenario saved by a newer game version** in a read-only
  compatibility mode: the terrain, and the units and map settings when
  their layout is unchanged. The status bar says what was read. When both
  read cleanly, terrain and elevation can be edited and saved.
- **File > Convert to Version 1.59…** (GH #307): upgrades an open 1.58
  scenario to the format the September 2026 game update saves, giving every
  unit a Capture Flag and every condition its new field at their defaults.
  The result needs that game update to open. Save then overwrites the file
  as 1.59; Save As keeps the 1.58 original.
- **Settings > General > Double-click a trigger to rename it** (GH #279):
  untick it to keep double-click from opening the inline rename; the
  right-click Rename stays.
- **Tools > Scripts** (GH #320): run a Python script from your scripts
  folder against the open map. It edits terrain and units through an
  `editor` object that keeps the editor's own rules, the whole run is one
  undo step, and an error or Cancel puts everything back. DEscape asks
  before running a new or changed script; `--no-addons` turns scripts off.
  Help > DEscape Guide > Scripts and Addons has the details.
- **Tools > Addons** (GH #320): an addon in your addons folder adds its
  own commands to the menu, each run like a script (one undo step, rolled
  back on an error). DEscape asks before loading a new or changed addon,
  Help > Debug Log reports what loaded, and `--no-addons` skips them all.
- **Settings > General > Trigger section headers** (GH #322): choose which
  name shapes head a section in the Triggers panel, and add header prefixes
  of your own such as `>>`. Only DEscape's view changes, not the file.
  Copying a trigger named `--` now keeps the name `--`; it used to become
  `-- (copy)`, which read as a section header.
- **File > Browse Game Scenarios…**: one filterable list of the scenarios in
  the game's profile and mod folders, disabled mods included, newest first,
  each row naming the profile or mod it comes from.
- **View > Saved Views** (GH #299): keeps nine camera views per scenario
  file, each a place on the map and its zoom, and Go to View returns to one
  in whichever Elevation View is showing. The commands ship without keys;
  bind them in Settings > Keybinds under Saved Views. Views are kept in
  DEscape's settings, never in the scenario.
- **Spray Can** in Terrain mode (GH #295): hold to spray a random scatter
  of the picked terrain under the brush, denser the longer you hold, with
  Flow and Hardness; follows Target, Trees and Eye candy.
- **Replace Brush** in Terrain mode (GH #296): paints the picked terrain
  only over tiles matching the one you press on, leaving every other tile
  alone. Flood picks Global (every match under the brush) or Contiguous
  (only the matching area connected to the press). It follows Target, the
  brush, Trees and Eye candy like Draw.
- **Clone Stamp** in Terrain mode (GH #285): Ctrl+click a tile to set the
  source, then drag to paint copies of its terrain, layered terrain and
  elevation at that offset, with the ground around the copy kept to legal
  steps; Trees and Eye candy plant on cloned forest like Draw.
- **Map prefabs**: Edit > Save as Prefab… keeps a copied region or units
  between sessions, and Edit > Prefabs… lists them to paste into any map.
  Each is a file in a `prefabs` folder beside the settings file, shared by
  copying it.

- **Inactive units draw faded** (GH #332): units whose Unit State is not
  Alive or Almost Alive (Remove, Dead, Foundation and the rest) draw faded
  on the map and minimap, with no garrison flag, and Filters > Show
  Inactive Units hides them. A unit standing in a faded town centre still draws between its back
  and front, and with Farm Terrain Overlay on a faded farm shows only its
  outline.
- **Objectives panel** (GH #391): lists every trigger objective, header and
  on-screen line in game order, with drag reordering, inline flags and text,
  and a preview of the game's objectives box in the panel or on the map.
  (contributed by @teslatankx, #403)
- **Older scenarios open view-only** (GH #308): Age of Kings and The
  Conquerors `.scn`/`.scx`, HD Edition `.scx` and UserPatch `.scx2` files
  show their map, units, players and messages, and nothing can be saved.
  The Conquerors files show their starting ages and
  tree variety as AoE2:DE imports them.
- **Older scenarios with their own game's data** (GH #309, GH #310):
  Settings > Advanced > Game data takes an optional Age of Kings / The
  Conquerors install and an optional HD Edition install. Set, those games'
  older-format scenarios show with that game's own units, names and art
  instead of Age of Empires II's, each with its own unit, building and
  technology portraits. HD Edition's newer-format files stay
  editable with Age of Empires II data and can be shown with HD data by hand.
- **Undockable panels** (GH #64): the side panel and the status log float
  as their own windows (say on a second monitor) and re-dock on either side,
  View > Panels shows or hides them and resets the layout, and the
  arrangement is kept between launches.
- **Rename in the trigger list's right-click menu** (GH #370): opens the
  inline editor on any trigger row, a section header with triggers under it
  included, where it edits only the title and keeps the dashes. A
  double-click on an empty header edits its title too. (contributed by
  @teslatankx, #377)
- **Data mod portraits** (GH #363): with a data mod picked, unit and
  building portraits in the Units catalog, the unit cards, the button grid
  and the instruction preview come from the mod's own `widgetui` files and
  the art mods Mod Art draws, then the install's. (contributed by
  @teslatankx, #371)
- **Portraits by the owner's civilization** (GH #372): unit and building
  portraits show the owner's architecture (else civilization) version, with
  the player colour shaded in as the game does, in the Units catalog, the
  unit cards, the button grid and the instruction preview, each in its own
  view's player colour (GH #374): the editor panel's, or the instruction
  box's for the preview. (contributed by @teslatankx, #376, #384)
- **Minimap** (GH #54): View > Panels > Minimap opens a panel, docked right
  of the status log, that shows the whole map in the view's orientation with
  the visible area outlined; a click or drag moves the view there. It starts
  closed. (contributed by @teslatankx, #382)
- **Favorite objects in Units mode** (GH #195): right-click a catalog
  object to add or remove it as a favorite, a Favorites button lists them in
  your own drag-sorted order, and Edit > Favorite Objects opens them in
  their own window. One view dropdown replaces the Icons, Names and Grid
  buttons. (contributed by @teslatankx, #381)
- **Apply, OK, Cancel and Reset in Settings** (GH #191): changes still show
  at once, Cancel puts back what was there at open or the last Apply, Reset
  puts the current tab back on its defaults (keeping the install path,
  profile folder and autosave folder), and closing with unapplied
  changes asks first. (contributed by @teslatankx, #379)
- **Loading progress bar** (GH #359): a bar on the right of the status bar
  shows each stage of opening a scenario and each step of a data mod parse,
  in place of the Parsing label. (contributed by @teslatankx, #389)
- **Trigger Details panel** (GH #387): the selected trigger, condition or
  effect's fields are their own panel, under the Triggers panel by default.
  Dock it under the map, tab it with the Status Log or float it; under the
  map it lays out like the game's trigger editor, or in compact columns
  (Settings > Appearance). Saved window layouts reset once. (contributed by
  @teslatankx, #401)
- **Readable condition and effect details** (GH #388): the Triggers panel's
  Detail column reads as sentences such as `P2 to P1, visible`, with links
  that centre the map on coordinates and objects or select a named trigger.
  Settings > Appearance > Condition and effect details sets their style.
  (contributed by @teslatankx, #390)
- **`tools/infer_structure.py`**: infers a new scenario version's structure
  from game-saved files, for maintainers. It finds inserted, deleted and
  resized fields, lists the layouts it can't tell apart, and refuses with
  the located divergence when a change is outside what it searches.
- **Random facing or variant in Scatter Units in Region** (GH #305): a
  Random facing/variant box gives each placed copy a random facing, or a
  random variant for trees and other scenery. Walls, gates, cliffs and
  objects with one look keep rotation 0, and the same seed keeps its layout
  either way.
- **Set Objects drag box** (GH #292): with Set Objects, or any trigger
  object list's Pick, armed, drag a box on the map to add every unit it
  covers, or Ctrl+drag to add or remove each of them, as one undo step.
- **Random facing or variant for Place Unit** (GH #303): a Random
  facing/variant box gives each click a random facing, or a random variant
  for trees and other scenery, as the in-game editor does, and the preview
  shows it before the click.
- **Distance ticks behind elevated terrain** (GH #293): a Settings >
  Appearance option, off by default. In Stepped and Sloped the View >
  Distance Ticks ruler is hidden where raised terrain covers the map border,
  so it reads as sitting behind the hills.
- **Turn a waterfall** (GH #330): Rotate and Cycle Variant turn WFALL and
  SWFALL through their facings.
- **Minimap zoom** (GH #404): the minimap zooms in and out (wheel or
  right-click menu), and its panel can be made much shorter.
- **More menu and panel icons**: the Rotate Selection, Flip Selection, Cycle
  Variant, Saved Views, Save View, Macros, Scripts, Addons, Open Recent and
  Data Mod submenus get icons, and the trigger list's Move Up, Move Down,
  Section Up and Section Down buttons and the Trigger Details pane's move
  buttons draw arrows instead of font characters.

### Changed

- **Swap Players can leave units in place** (GH #185): a Swap units box, on by default, decides whether the two players' units and buildings change slots; untick it with Swap players in triggers to match the in-game editor's swap ([players guide](descape/help/players.md)).
- **Mirror Map reshapes cliffs**: a mirrored cliff takes the piece and shape that cover exactly the mirrored tiles, so its joins and corners follow the mirror instead of keeping the original's (the game keeps a cliff's written shape). Under West ↔ North, West ↔ South, 4-way rotational, 4-way map axes and 8-way, a corner cliff has no such shape and is copied unchanged and counted in the summary, as is the odd piece a cliff family lacks the mirrored shape of.
- **Shaded icons**: toolbar, menu and panel icons have shaded faces and an
  outline drawn against the colour behind them, so they stay readable on a
  highlighted menu row, a hovered or checked tool and every theme. Neighbouring
  menu icons no longer share a main colour (Save As, Clipboard History, Prefabs,
  Go to View, Manage Macros).
- **Opening a map is faster**: elevations are read without a per-tile coordinate lookup, and a profile with Mod Art on but no mod shipping sprites skips the mod art scan. A 480x480 map opens about 0.2 s sooner.
- **GAIA's buildings draw in GAIA's own architecture and starting age** (GH #331), as the in-game editor draws them, and repaint when GAIA's Players-mode settings change. GAIA's regional unit art, portraits and object names follow its architecture too, as players' do.
- **Smaller maps** (GH #162): New Map and Resize Map go down to 16x16 (was 61x61). A size that is not one of the game's own shows a warning, and sizes under 36x36 add a second one: they are not extensively tested and may crash the game.
- **A straight Cliff drag is front-facing whichever way it goes** (GH #44), as
  in the game's editor: dragging right to left no longer lays the low back ridge.
- **The DE bridge's square pieces turn too**: Mirror Map, a pasted region's
  turn and Flip or Rotate Group now turn its 1x1 ends, rails and middles and
  its cracked 2x2 pieces with the rest of the bridge.
- **The minimap leaves GAIA decorations off**: plants, kelp, rocks and other
  decoration objects get no mark, so the terrain under them shows, as in the
  game's minimap.
- **Terrain edges blend as in the game** (GH #13): where two terrains meet,
  the lower one now fades through the game's own brushed blend shapes, so a
  dirt patch in grass has soft, irregular edges instead of following the
  tile diamonds. Uses the game's own blend images; where a game's data has
  none, the older shapes draw.
- **Layered tiles blend as in the game** (GH #13): a tile with a layered
  terrain blends with its neighbours as that terrain, so the layer fades
  softly across its edges instead of drawing as a hard diamond. A layer of a
  terrain with no blend pattern of its own (desert, farms) draws through the
  game's default pattern.
- **Settings has a Game tab** for the AoE2DE install path and profile folder, moved from General and Mods. The install path now reads as recommended, and while none is set a status bar line says so from launch, with a link to set it.
- **Paste Region and its Undo and Redo repaint less after the edit** in Elevation and Sloped views: the rest of the map stays drawn instead of being redrawn on the next paint.
- **Undo and Redo of an elevation edit no longer redraw the map in Flat view**, where elevation isn't drawn.
- **Moving or turning a just-pasted region redraws the map once instead of twice**, so large pasted regions settle sooner.
- **Batch scripts: a unit field written directly, not through the edit model, now raises** at the next save or undo once the model holds an edit, instead of saving that unit half-applied. Undo history also uses less memory per unit edit.
- **Large edits such as Paste Region, Undo and Redo defer full garbage collection** until the editor is idle, so the collection no longer lands inside the edit.
- **Footprint Outlines at All no longer stutter on large maps**: moving a unit or dragging elevation with
  outlines around every unit keeps up with the stroke, and switching the outlines on is faster.
- **Off-grid, Alt and the arrow nudge keep buildings bigger than 1x1 on the tile grid** (GH #163), where AoE2:DE
  draws them from any position off the half-tile grid, and the Status Log says so; Map Analysis says where the game draws an off-grid building.
- **Each move, turn and flip of a just-pasted region is its own undo step**: undoing one puts the paste
  back where it was, still selected and movable, and Redo steps forward the same way.
- **Perf Trace adds a `viewport paint` figure** after `repaint`: the whole map paint, overlays such as
  the Select region's ants included, which `repaint` (the map canvas, edge ticks and trigger rings) never
  counted. The two overlap.
- **Colour Mood** is now on by default in View > Layers, so the map follows its
  scenario's colour mood. A saved layer choice still applies.
- **Sloped has its own elevation height** (GH #288): Settings >
  Appearance's Isometric elevation height is now two sliders, Stepped
  elevation height and Sloped elevation height, each with a Default button.
  Sloped now starts at 100%, the game's own height; set its slider to your
  Stepped height (50% by default) for the old look. Stepped is unchanged.
- **Triggers paste between scenarios of different versions** (GH #307,
  GH #317): triggers, conditions and effects copied from one AoE2:DE
  scenario version paste into any other DEscape writes triggers for, older
  or newer, such as a map from File > New Map. Paste is refused when a value
  the copy sets would be lost there, an armour or attack value does not fit,
  or a condition or effect does not exist there; its tooltip and the Status
  Log say which, and name File > Convert to Version 1.59 when converting
  would let it paste.
- **Faster Colour Mood preview**: with View > Layers > Colour Mood on, a
  Desert, Jungle, Winter or Autumn map repaints at about the cost of the row
  off.
- **Faster unit sprites on zoom**: on unit-heavy maps, Stepped resolves a
  zoom level's unit sprites about a third faster, Sloped about a quarter.
- **Shorter idle pauses on unit-heavy maps**: the memory clean-up that runs once the map
  goes quiet after zooming takes about a third as long (about 200 to 70 ms on a large map).
- **Faster first view of a map**: preparing the opening zoom level's units takes about half
  as long, about 65 ms less on a 480x480 map.
- **Smoother first zoom on a fresh map**: terrain blend edges are sized in the background,
  so the view no longer holds for 20-25 ms at a time while it fills in around the screen.
- **Fewer blurred frames zooming back out in top-down Flat**: after a fast zoom in, a zoom level you
  passed through before it filled in starts filling in within a third of a second, even while another level is loading.
- **Fewer blurred frames zooming back out**: after a fast zoom in, the lower zoom levels you passed
  through finish filling in while the view is still, so zooming back out to them draws them sharp
  instead of blurred.
- **Sharper sooner after a fast zoom with units shown**: the zoom level you stop on prepares its unit
  sprites without a step it only needs later, so at the closer zoom levels it starts drawing sharp about 100 ms sooner.
- **Sharp sooner at the closest zoom with units shown** (not top-down Flat): after a fast zoom in to the closest zoom
  level, the part of the map on screen starts drawing sharp in about 140 ms instead of about 420; the rest of that
  level now finishes a little later.
- **Faster undo of scattered terrain edits**: in the Elevation view, undoing or redoing a terrain
  edit spread across the map, such as a long winding Draw stroke, repaints only the parts that changed.
- **Faster elevation edits under units**: after an elevation change, Stepped and Sloped move
  the unit sprites on the changed ground instead of rebuilding them; redoing a large elevation edit is 9-14% faster.
- **Faster trigger run labels**: trigger run labels and pinned ruler labels
  repaint faster when many are on screen, as at fit-to-view.
- **Faster unit Delete and undo**: deleting or cutting a single unit, and undoing or redoing
  a unit edit in Units mode, no longer rebuild the unit pick index: about 65 to 110 ms saved each on a
  30,000-unit map, about two thirds of a Delete's time.
- **Faster undo of wall-joining pastes**: undo and redo of a pasted region or a
  wall run that reshapes walls beside it are faster on unit-heavy maps.
- **Faster shared-tile unit edits**: nudging or moving a unit that shares a
  tile with another is faster on unit-heavy maps.
- **Faster unit edits on large maps**: a unit edit no longer re-walks every unit
  to redraw wall shapes, so nudging, moving or placing units is faster.
- **Faster wall edits**: moving, placing or deleting a wall, and moving or deleting a gate, repaints
  only the area its own art and its reshaped neighbours cover, not a fixed 700 px square.
- **Faster wall placing and deleting in Stepped and Sloped**: placing a wall, wall run, gate or
  wall outline, deleting or erasing walls, pasting walls, and undoing or redoing any of these no
  longer redraws every unit on the map; on a large map the edit itself is about three to six
  times faster, and its undo or redo about one and a half to three times.
- **Faster top-down Flat unit edits**: unit edits, walls most of all, no
  longer repaint every cached zoom level; moving or deleting a wall on a large
  map is about twice as fast.
- **Faster top-down Flat wall edits**: moving, placing or deleting a wall, moving or
  placing a gate, and undoing a GAIA unit's Delete no longer rebuild every unit icon.
- **Faster undo of deleting units**: undo and redo of deleting one or more of a player's units (in
  Stepped or Sloped, not when a wall is among them) no longer repaint the whole map. In top-down Flat the same
  holds for a player's Place, a Paste Region, a wall run and a wall Delete that reshaped its neighbours.
- **Faster view changes on large maps**: re-rendering an unchanged map reuses
  its terrain texture list instead of scanning all tiles and units again.
- **Open and Save As start in the game's scenario folder**: Open with no
  scenario open, Save As on a new map, and Save or Save As on a scenario from
  a subscribed mod, where Save now asks for a new name instead of refusing.
  Open with a scenario open starts in that file's folder.

- **Create Objects steps by footprint** (GH #59): an object bigger than one
  tile (a House, a Farm) is stamped once per footprint, starting on the
  clicked tile, and a copy that would overlap one already there is skipped.
  The hover highlight shows only the tiles that will be written.
- **Bridges, chains, longhouses and blockers turn with the map** (GH #341):
  Mirror Map, a pasted region's turn and Flip or Rotate Group on a
  selection now give each its turned form, and a bridge's end pieces stay
  at its ends.
- **Walls follow the terrain rule** (GH #302): walls placed with Place
  Unit, Unit Line and Unit Shape leave a gap where the wall can't stand
  (water, or land for a Sea Wall), and the status log says how many tiles
  were skipped and why. Free placement lifts it.
- **Even enlargement past the native zoom stop**: zoomed in at Graphics
  quality Default, unit and building art and top-down Flat icons are
  enlarged evenly instead of doubling every third pixel row and column.
- **Data mod warnings in plain words** (GH #323): after picking a data mod,
  the status log says which of its objects and terrains DEscape shows
  differently and what you can do about it, grouped with counts and example
  names. The technical list for a bug report is in the cache's `meta.json`.
- **Older data mods** (GH #58): File > Data Mod reads mods saved in an older
  `.dat` format, VER 7.2 and later, which it could not read before.
- **Terrain textures match the game's scale** (GH #326): a ground texture
  repeats every 10 tiles at every zoom, as in-game (it was 8 at the default
  zoom and changed at every zoom step), and the closer zoom levels are
  sharper, read from the full-size game texture. Return of Rome too.
  Stepped and Sloped prefilter it along the squashed axis, so close zoom
  does not speckle.
- **Zooming**: zooming through a level for the first time no longer waits
  behind a slow background chunk.
- **Zooming in to the closest levels** no longer pauses on maps with blockers
  and similar editor-only markers (Stepped, Sloped and isometric Flat).
- **Map Options Victory condition**: a file with no Secondary game mode row
  (older than 1.42, or 1.49) no longer offers "Secondary game mode", unless
  the file already stores it.
- **Reading a large file's triggers**: the first time DEscape reads a file's
  triggers it is faster, and on a very large file it shows a progress
  window instead of freezing. When a mode switch, Find or Map Analysis
  started the read, the window has Cancel.
- **`tools/release_render_diff.py` compares against the latest release**
  (now v0.11).
- **Smoother trigger overlays**: with many triggers selected, or one with a
  whole-map area, zooming, panning and hovering over the map stay smooth in
  every Elevation View, Sloped included.
- **Object list suggestions in Triggers** (GH #375): an object field
  suggests matches from every object list type, the chosen type's first, and
  picking one of another type turns the row to that type. (contributed by
  @teslatankx, #385)
- **Trees and most scenery store their animation frame as the game does**
  (GH #343): Cycle Variant, Place Unit, the Unit Brush, Unit Line and Shape,
  Scatter's Random facing/variant, Find and Replace and a script's
  `add_unit()` write a variant's number to its frame too, as the AoE2:DE
  editor's own save does.
- **Inspector Z**: its caption's tooltip says the AoE2:DE editor
  recalculates Z when it saves the map, so a typed value does not survive.
- **Dark Wood (purple)**: the wood tones are slightly redder and less
  saturated, with the same purple buttons and selection highlights.
- **Dark Wood (green)**: push buttons are darker green, with the same wood
  tones and selection highlights.
- **Cut Units then Paste Units keeps the units' IDs** (GH #342) in the same
  file, so triggers that name them still work.
- **Edit > Cut, Copy and Paste act on the Garrison list** (GH #342) while it
  has focus.
- **A paste whose host lands off the map** (GH #342) drops what it
  garrisons too, instead of pasting it loose.

### Fixed

- **Player colours on unit sprites** (GH #82): units are shaded in their player's colour the way AoE2:DE shades them,
  so light cloth goes lighter than the colour instead of darker. Blue was the most visibly off; GAIA's units now get
  the game's lighter trim too. A few colours (blue most) still sit a few levels from the game's.
- **Map Analysis cut a long finding off at the dialog's edge**: a finding now wraps onto more lines to fit the
  dialog, and hovering it shows its whole text.
- **A jump to a condition or effect left it out of sight**: double-clicking a Map Analysis finding or a Find and
  Replace match selected the entry but could leave it below the visible part of a long trigger's list; it now scrolls into view.
- **v0.11's note on a same-type Replace Object was wrong** (GH #167): a Replace Object that keeps the unit type does
  turn the unit to its Facet in game, so the facet preview's arrow there was right all along.
- **Buildings stored half a tile off the tile grid on both axes**: such a building, as some Mills and Castles in
  game-made scenarios are, now draws where AoE2:DE draws it, at its stored position. A unit standing on the
  left face of such a building's art draws whole in front of it.
- **Unit captions typed in the game's editor** (GH #283): a scenario with a unit caption typed in the AoE2:DE editor no
  longer refuses unit editing, and each caption saves back in the form it was stored in.
- **Data mod cache** (GH #58): the data-mod table cache no longer grows forever: a mod's tables unused for 30 days, and
  leftovers of an interrupted parse, are removed the next time a mod is parsed.
- **Zooming back out on a busy machine**: zooming back out right after changing zoom level no
  longer hitches while the CPU is heavily loaded.
- **Closing the app**: DEscape no longer risks a rare crash after its window closes.
- **Return of Rome without its DLC**: the status log now says that Return of Rome's own units and
  buildings draw as coloured marks because its art is not installed.
- **Triggers mode on a short window**: the trigger panel's buttons no longer draw over the Trigger
  Details title bar. The editor panel scrolls when its column is too short for both.
- **Objectives panel on a small window or dock**: its wrapped buttons no longer draw over the list.
  The panel scrolls instead, and its tab grows tall enough for the wrapped rows.
- **Top-down Flat: moving a wall next to an off-centre wall whose drawn shape changes** no longer
  leaves a strip of its old shape in the next tile.
- **Top-down Flat: Age of Empires thin cliff runs** span their whole footprint; they were drawn
  about two thirds long.
- **Mod `.smx` art draws player colours from the game's player palettes**, as the
  game does, instead of a darkened tint: a blue player's areas were about half
  as bright as in the game.
- **View mode's left pane can no longer be dragged narrower than its stats
  table's labels** (GH #142), at any UI font size. Very long names (a few rare
  terrains, some data-mod names) still shorten, with the full name in their tooltip.
- **Antiquity names**: the antiquity civilizations' units, buildings and
  technologies show the game's own names, such as Immortal (Melee) and
  Taxiarchs, instead of placeholder or internal names.
- **Antiquity players' own unit names** (GH #148): a player of an antiquity
  civilization sees its own names for shared units, such as Bowman for
  Archer, in the Units catalog, the Favorite Objects window, on the placing
  and Inspector cards and in the command button preview.
- **Data mod warning counts**: a data mod whose checks affect no object no
  longer reports "1 object" shown simplified in the status log.
- **Closing during a data mod parse**: closing DEscape just after picking
  another data mod, while the first one's parse was still ending, no longer
  crashes.
- **Data mod bodies listed after a ring or part**: on Galactic Battlegrounds,
  the Shield Generator and the Power Core draw their own building instead of
  only a ground ring or power part.
- **Map Analysis trigger findings after trigger edits**: double-clicking a
  trigger finding after adding, deleting or moving triggers opens the right
  trigger, and a finding whose trigger or condition/effect is gone asks you to
  Refresh instead of selecting another one.
- **Older-format names are refused for AoE2:DE saves**: Save As adds
  `.aoe2scenario` to a name typed without an extension, and no save or script
  writes an AoE2:DE scenario under an older game's `.scn`, `.scx` or `.scx2`
  name, so an older original can't be overwritten by mistake.
- **Typing in a text box survives the menu bar**: closing a menu with
  Escape, or opening one with Alt, no longer applies the text still being
  typed in a Messages or trigger text box; it applies when you leave the box
  or save, and Edit > Undo keeps acting on the box's own typing.
- **First read of a large file's triggers**: while it runs, the panel reads
  "Reading triggers…" and the status bar names the mode being entered,
  instead of "No map open." and the old mode, and Resize Map's read can now
  be cancelled.
- **Scatter Units in Region opens at its full size**: it grows when Random
  facing/variant lengthens its note instead of squeezing the Placement rows,
  and scrolls on a screen too short for it.
- **Resize Map's Anchor title** is no longer cut off with some fonts; its
  explanation moved to a tooltip.
- **Trigger Details links and rows**: quick clicks on a Detail link each
  step to the next match, stepping stays right when objects are added or
  deleted between clicks and restarts after opening a file, a double-click on
  a trigger link stops at that trigger, and a drag-select ending over a link
  no longer follows it. Several selected objects read "N selected objects" in
  their owner's colour, Extreme and Disabled rows show their -1 in the hover,
  and a float attribute's -1 operand reads as -1.

- **Compact Trigger Details**: dragging a text box taller no longer makes it
  jump columns mid-drag. Settings' Shorten text to and List selected save on
  Enter instead of every keystroke, and the Preview reads real names under
  Return of Rome.

- **8 px more map**: the hidden loading bar no longer makes the status bar
  taller.

- **Settings > Cancel** no longer logs "Mod art choices applied" or "UI font"
  lines that read as an apply.

- **Edit Area while panning**: a pan held at the edge of the scrollable view
  no longer stops, or starts moving the area, when the cursor crosses it.

- **Smaller fixes**: on Linux, programs DEscape opens (the file manager from
  Open containing folder) no longer inherit its file-dialog theme; the Units
  catalog's view dropdown says why only Names is offered without the game
  install; Change Train Location gives the female builder (212) the builder
  hint instead of "has no command buttons".

- **Ruins stay with GAIA** (GH #343): Place Unit gives Ruins to GAIA and no
  owner change gives them to a player, since the AoE2:DE editor deletes a
  player-owned one when it saves.

- **Theme files carry the overlay opacity sliders** (GH #287): Export theme…
  saves Settings > Appearance's three overlay opacities and Import theme…
  restores them. An older DEscape skips that part of a newer file and imports
  the rest.

- **Map Analysis and trigger-made buildings**: the Train and research
  buttons check counts a building a Create Object or Replace Object effect
  makes as present.

- **Return of Rome technology icons**: with Return of Rome game data, the
  Triggers button grid's technology icons resolve through its own icon
  table.

- **Trigger object fields keep their object**: clicking into and out of an
  object field after switching its Object List Type no longer swaps a name
  two types share (Treasure Chest) for the new type's object.

- **Trigger-created building ghosts** (GH #369): an even-sized building
  (house, castle, gate) placed by Create Object or Place Foundation now
  shows its ghost where the game spawns it, not one tile off.
  (contributed by @teslatankx, #373)

- **Mods toggled in the game** (GH #344): Mod Art and Players mode's
  Personality list pick up a mod enabled, disabled or reordered in the
  game's mod list without restarting DEscape, on the next scenario open, Mod
  Art toggle or Settings open. Settings > Mods gains Rescan mods, for a mod
  the game updated while DEscape was open.

- **Typing in a size box with a unit** (tiles, pt, px, %): after a click at
  the box's right end, Backspace and digits now edit the number instead of
  doing nothing.
- **Resize Map's size**: one Size row with the game's map sizes plus a box
  to type any size, as in New Map, replaces Width, Height and the locked Keep
  square box. Enter there shows the new size's result instead of resizing,
  and a size under the minimum says so rather than resizing at the previous
  size. In New Map the size box is always typeable, and a size under the
  minimum greys out Create instead of creating the map at the previous size.
- **Gate drag preview with Moving a gate updates walls** (GH #345): a gate
  dragged onto water or another unit now shows red as the drop refuses it,
  while the walls it replaces still never turn it red.
- **Narrow Map Options and Players panes**: a pane narrower than the form
  no longer leaves blank space under wrapped rows.
- **Owner changes with garrisons**: changing owner in the Unit Inspector or
  with Convert now says how many garrisoned objects stayed with a host that
  couldn't change owner.
- **Data mod foundations in placement checks**: Place Unit, the Unit Brush,
  Unit Line and Shape, and Move read bridge and building foundations from a
  newly loaded data mod straight away, not after the next unit edit.
- **Sloped brush outline** (GH #306): in Sloped mode the brush hover
  outline has straight edges instead of a pixel staircase.
- **A 3x3 or 5x5 building placed on the map's edge tiles stays on the map**
  (GH #152): Place Unit and Move used to centre it on the clicked tile,
  leaving part of it off the map; Scatter and the Unit Brush skipped it.
  Scatter also no longer stacks two copies of one building where two edge
  picks clamp to the same spot.
- **Units sharing a tile draw nearer-in-front** (GH #324): a sheep just
  inside a pasture's corner is no longer covered by the corner post and
  fences behind it, and two units on one tile no longer stack by list order.
- **Thin cliff runs lie along the grid in top-down Flat** (Isometric View
  unticked, GH #151): a thin run now draws as one band of rock instead of a
  row of small diagonal dashes.
- **Waterfalls draw their falling water** (GH #330): WFALL and SWFALL draw
  from their particle effects instead of a coloured mark.
- **Erasing or deleting a cliff caps the run it leaves** (GH #286): the
  Eraser's Cliffs target, Delete, Cut and Find's Delete give a run's new end
  its end cap, as the Cliff tool's right-click does.
- **The Place Unit and move ghosts sit on the sprite a click or drop
  places, at every zoom** (GH #334): zoomed in or out away from the base
  level they drew 1-2 px off and, zoomed in, blurrier than the placed
  sprite. Between zoom levels a ghost edge can still sit up to 1 px inside.
- **Cut Units reports what it cut** (GH #342): the status line says how many
  units went to the clipboard instead of repeating the undo label.
- **The Edit menu follows text selected in an Inspector field** (GH #342):
  Cut, Copy and Paste act on the selected text, not the units.
- **A pasted garrisoned unit stored past the map edge** (GH #342) lands with
  its host instead of being dropped.
- **A unit stored just past the low map edge** (GH #342) no longer stops a
  group move or nudge there.
- **A gate takes its corner pieces with it** (GH #351, GH #352): moving a
  gate (drag, nudge, typed coordinates, Scatter) moves its corner pieces
  instead of leaving them behind where they could block the wall fill, and
  turning, flipping, deleting or cutting it (Rotate, the Rotation field, a
  turn during a drag, Flip, Rotate Group, Delete, Cut and Find's Delete)
  takes them too, turned onto the gate's new ends. Mirroring the map,
  turning a pasted region or changing the gate's owner keeps them its own.
- **The Move preview shows the shape a dragged wall lands as** (GH #347),
  and the walls it reshapes, while you drag.
- **A unit edit that fails partway is undone whole** (GH #346): if a tool's
  unit edit hits an error midway, its terrain and unit changes are put back
  and the map redraws, instead of leaving half the edit in place with no
  undo step. A moved or turned paste that fails stays where it was.
- **Edit > Cut, Copy and Paste act on a focused text field in Units mode**,
  such as an Inspector field, as in Triggers mode, instead of on the units.
  A paste into the Garrison list keeps the list focused and its rows
  selected, and Ctrl+V after a Garrison button click pastes into the
  garrison, not onto the map.
- **Top-down view no longer leaves a sliver of a moved unit's old image** in
  the next tile when you nudge or move a unit off the tile centre.
- **Settings > Advanced no longer cuts off the second line of its notes**
  (GH #405), such as the install row captions, in a narrow Settings window
  or with a large UI font; the tab scrolls instead.

## [0.11] - 2026-11-11

### Added

- **Return of Rome game data refresh** (GH #311, GH #261): Return of Rome
  maps draw Smoke and Flames from their particle effects, loaded Return of
  Rome transports and buildings show their garrison flag, and the train and
  research button grid filters Return of Rome civilizations (a later starting
  age hides no techs there yet, as that rule is measured in AoE2 only).
  (contributed by @teslatankx, #366)
- **Place Unit into a garrison** (GH #115): pointed at a building or unit that
  can hold the picked object, Place Unit puts it inside, with a yellow preview
  (red when the host is full or can't take it). The Garrison list gains a
  Duplicate button, and a new Garrison placement overlay colour.
- **Unit Line and Unit Shape tools** in Units mode (GH #365, GH #125, GH #360):
  drag a line, rectangle, ellipse, triangle or right triangle of any unit or
  building, outlined or filled, with a Spacing between objects, one undo step
  per drag. With a wall picked they lay a joined wall run or outline. They
  replace the Wall Rectangle tool; the key bound to it (or else to Wall
  Circle) moves to Unit Shape.
- **Debug Log colours by level** (GH #358): Help > Debug Log marks warnings in
  amber and errors in red, with a *Colour by level* toggle and tags in copied text.
- **Sprites at native size**: at Graphics quality Default and Enhanced a new
  zoom level draws unit sprites at their own size. Default draws the regular
  art pixel for pixel; Enhanced draws the high-resolution art scaled down by
  half. View > Zoom to Native Sprite Size jumps to it, and the wheel stops on it.
- **Mouse wheel rows can turn the selected units** (GH #356): Settings >
  Keybinds adds *Rotate preview or selection* and *Brush size, rotate
  preview or selection*, which turn a Units-mode selection as the
  Rotate commands do when no Move drag is live and neither Place Unit nor
  the Unit Brush is armed.
- **The Eyedropper can switch back after a pick** (GH #300): with *Switch
  back after a pick* ticked on its Tool Options row (start value in Settings >
  Tools), a pick returns to the tool used before the Eyedropper; Ctrl+click
  picks and stays.
- **Find and Replace has an Obstacles kind**: rocks, ruins, statues and other
  eye candy that blocks units. *Eye candy* now finds only the passable kind,
  so it finds fewer objects than before.
- **Settings > General: Clear beside Load** (GH #337) forgets the AoE2DE
  install path, and terrain and sprites go back to flat colours at once.
- **Optional keybinds for Elevation View and trigger variables** (GH #290,
  GH #291): Flat, Stepped, Sloped, Variables, and the variables dialog's Add,
  Rename and Remove commands have Settings > Keybinds rows, all unbound by default.
- **Rotate while moving** (GH #280): the Rotate commands and the wheel's rotate
  binding turn a unit during a Move drag, and the turn lands with the drop as
  one undo step. A gate lands in its new orientation, with "Moving a gate
  updates walls" reading its turned footprint. Esc, a refused drop or a
  garrison drop writes no turn.
- **Drag a trigger's location mark on the map** (GH #41): with Edit Area and
  Move ticked under Pan in Triggers mode, the selected condition or effect's
  mark moves as one undo step, with its run line and distance following it. A
  dimmed mark, which a location object overrides, stays put.
- **Resize Map previews the new map before you commit** (GH #45): the dialog
  shows the new bounds over the old map, following the current view. New
  ground is pale, ground that goes is dark, and red points mark deleted player
  objects and anything the new edge cuts through.
- **Display Instructions on the map** (GH #140): selecting one Display
  Instructions effect draws its message on the map, sized and placed from the
  game's own panel layout, and it stays put while you pan or zoom. View > Show
  Instruction on Map turns it off; it shows in Triggers mode only. This
  replaces the mock screen under the form, where the display time and sound
  stay listed.
- **Unit Brush previews the picked object** (GH #270): a see-through copy on
  the tile under the cursor, red where that tile refuses it, as Place Unit
  does.
- **Copy an object type from the map** (GH #276): trigger fields that take an
  object type have an eyedropper button after "…". Press it and click a unit
  on the map to copy its type; the player field stays as it was.
- **Object Browse is now the Units catalog** (GH #273): the "…" on a trigger
  object field, Find's Types… and References type…, Replace's fields and
  Garrison's Add... show category buttons, the class dropdown, a filter,
  Icons, Names and Grid, and the object's portrait and stats. On a trigger
  field it opens on the object list type's category, and picking from
  another category turns that row. Technology fields keep their plain
  list. The Grid view now frames the selected cell,
  in the Units panel too.
- **Double-click a trigger to rename it** right in the list (GH #279): Enter
  or clicking away keeps the name, Esc cancels, one undo step. A section
  header with triggers under it still collapses.
- **Resize bar in the trigger detail pane** (GH #274): drag the bar between
  the condition and effect list and the buttons under it to give either more
  height.
- **Terrain Grid view: click a category heading to collapse it** (GH #161).
- **See and set the map's colour mood**: Map Options > Map has a *Colour mood*
  row with the game's 19 moods. An older, empty or localized stored value is
  kept as its own entry until you pick another. **View > Layers > Colour
  Mood**, off by default, tints the map to match, approximately (brightness
  and tint only), and follows the row, so picking a mood previews it and Undo
  brings the old one back.
- **Renumber IDs to Display Order** (GH #2) on the trigger list's
  right-click menu: a file that runs triggers by ID (Legacy) then runs them
  in the listed order, and trigger links follow.
- **Move trigger IDs in File order view** (GH #2): ▲▼, their Shift and Ctrl
  clicks and the Move Trigger commands, greyed there before, now move the
  selected triggers to earlier or later IDs. Links follow and Display order
  stays as it was.
- **A trigger technology field's "…" list leaves out placeholder and helper
  techs** (Blank Technology, Placeholder, the "requirement" techs and
  similar) until Show internal techs is ticked.
- **View > Layers > Fish Outlines** rings every fish (shore fish, turtles,
  oysters, and deep-water fish, dolphins and whales round their whole
  footprint) in its own Settings > Appearance colour, independent of
  Footprint Outlines.
- **New Map plants trees on a forest terrain**, like the Terrain tool:
  File > New Map… has Trees and Eye candy boxes (Trees on by default), and
  asks first when that means over 100,000 trees.
- **Trigger-created units preview** (GH #167): View > Show Trigger-Created
  Units draws each unit the selected trigger's Create Object and Place
  Foundation effects would create, see-through on its tile, with or without
  the trigger overlay. A Create Object unit faces the way its Facet says.
- **Swap Players** (GH #185): Players mode's Swap Players… button, also
  Map > Swap Players…, exchanges two players' slots: their units, settings,
  Personality and disabled objects, and by default their trigger player
  fields and diplomacy, as one undo step.
- **Triggers: Object List Type** (GH #41): an object list field now has an
  object list type row above it (Units, Buildings, Heroes or Others, as in
  the in-game editor) that narrows its suggestions and Browse list to that
  kind. It follows the field's value and is not saved in the scenario.
  Object Group and Object Type now sit directly under the object list, above
  the Location, Area and Objects Set rows.
- **Export and import settings** (GH #268): Settings > General > Export
  settings… saves your preferences (keybinds, the look, tool defaults, View
  menu choices and the rest; not folder paths, recent files or window
  layout) to a `.descape-settings.yaml` file, and Import settings… loads
  one, say on another computer. An import lists what would change, replaces
  your preferences and applies the next time DEscape starts, keeping the old
  `config.yaml` as `config.before-import.yaml`. A hand-edited `config.yaml`
  value of the wrong type now reads as that setting's default instead of
  stopping DEscape.
- **A Help menu with a built-in guide** (GH #160): Help > DEscape Guide (F1)
  opens the guide at the current mode's page, and Help > Keyboard and Mouse
  lists your current keys and wheel bindings above the fixed mouse gestures.
  The menu also links to this version's release notes, a prefilled bug
  report, DEscape on GitHub and the AoE2 Scenario Editor Guide
  (ugc.aoe2.rocks). The README's usage notes moved into the guide, which is
  also readable on GitHub under `descape/help/`.
- **Flip and turn a selection in place**: Edit > Flip Selection (Flip West
  ↔ North, Flip West ↔ South) and the new
  Edit > Rotate Selection > Rotate Group pair flip or turn the selected units
  (Units mode) as one group about their shared centre. With no units
  selected, they flip or turn a selected region in place, with its terrain,
  elevation and units, and the Rotate entries turn a selected region too.
  Units keep their identity, so triggers that name them still work. A run of
  flips and turns is one undo step: Enter applies it, Esc reverts it.
- **File > Data Mod** (GH #58): show a scenario with a data mod's own units,
  stats and names, remembered per scenario; a mod's `.dat` is read once in
  the background and cached. See the README's profile folder section.
- **A data mod's own civilizations and ages** (GH #263): with a data mod
  in effect, the Players tab lists the mod's civilizations and age names,
  and building art, civ filtering and the starting-age wording follow the
  mod's civ list. (contributed by @teslatankx, #364)
- **Hide a data mod's unchanged objects** (GH #265): Settings > Mods can
  list only what the data mod adds or changes in the Units catalog, with a
  note counting what is hidden, and can turn off the "(data mod)" label.
  (contributed by @teslatankx, #362)
- **A data mod's own terrains in the Terrain panel** (GH #271): with a data
  mod loaded, the Terrain panel rebuilds its rows (keeping the armed
  terrain, filter, List or Grid view and open groups), names a terrain the
  mod changed by the mod's own name, and files the mod's new terrains into
  the existing categories the way the game's editor does, else under
  Other. Settings > Mods can gather them into one "Mod terrains" group
  instead. "Unused / moddable" is now two groups, Unused and Moddable.
  (contributed by @teslatankx, #368)
- **A data mod's own sprites and terrain textures** (GH #272): with a data
  mod loaded and View > Layers > Mod Art on, the mod's own units, buildings
  and terrains draw from its art mod instead of as marks and flat colours,
  including bodies its data lists behind a shadow or an unused name.
  Turning Mod Art on with a large art mod is much faster, and the measure
  of how far mod art reaches runs in the background after a load or a Mod
  Art change, so opening a map no longer waits on it. (contributed by
  @teslatankx, #367)
- **Range rings for trigger-changed range** (GH #49): with View > Range
  Rings > Selected Buildings on, a selected building also gets a dashed ring
  for each trigger that changes its range, one per trigger as if it fired
  once, and the Inspector lists the values. Conditions, firing order and
  loops are not simulated, and Triggers mode must be opened once before the
  rings appear. Toggle with View > Range Rings > Trigger Changes (on by
  default).
- **New Map dialog** (GH #243): File > New Map… (Ctrl+N) opens one panel
  for the size (the game's sizes, or a square Custom 61-480), the game (Age
  of Empires II or Return of Rome), the starting terrain and the elevation,
  and remembers the last choice. The 120x120 Grass 1 action stays as the
  *New Map (Default Size)* keybind. (contributed by @teslatankx, #251)
- **Return of Rome scenarios** (GH #67): a Return of Rome file opens with
  Return of Rome's own units, names, art, portraits, civs, ages and terrain,
  and edits and saves with its own walls, cliffs and rules. Settings >
  Advanced > *Game data* can show a file in the other game's data instead
  (Auto, the default, follows the file); a file shown that way is read-only.
  (contributed by @teslatankx, #242, #248)
- **The mouse wheel turns a just-pasted region** when bound to Rotate preview
  (or Brush size or rotate preview where no brush applies), and each wheel
  choice's tooltip in Settings > Keybinds says where it applies (GH #245).
- **Cliff tool: right-click or right-drag erases cliffs**, as in the in-game
  editor, and caps the run ends it leaves (GH #247).
- **Select All, Deselect and Escape work on units under the Units Select
  tool**: Edit > Select All (Ctrl+A) selects every unit the filters show,
  and Deselect (Ctrl+Shift+A) and Escape clear the unit selection before the
  region. Escape also cancels a unit marquee in progress. Under the other
  Units tools the three still act on the tile region.
- **Allow In Fog on Object Visible Multiplayer** is a checkbox in the
  trigger form (scenarios saved by the September 2026 update, 1.59).
- **Mirror Map can skip, or place anyway, unit copies that would overlap
  the original** instead of refusing the whole mirror (*Overlapping copies*
  under Units); elevation seams still refuse.
- **Set the map's water definition in Map Options**: a *Water definition*
  row under *No waves on shore* picks the map-wide water look from the same
  21 presets as the in-game Terrain > Map > Water Definitions list. An older
  file's legacy name (Preset_Main, FE1) or an unset value is shown as stored
  and kept unless another entry is picked. DEscape does not preview the look.
- **Sharper units and buildings at Graphics Quality Enhanced** (GH #241):
  where the regular art would be enlarged, sprites come from the game's x2
  art (the free Enhanced Graphics DLC; Return of Rome ships its own), falling
  back to the regular art per file. Settings > Appearance says whether the
  DLC is detected. Potatest and Potato now stop building sharper detail
  levels past 32 and 64 px a tile, so fully zoomed in they draw softer and
  use less memory; how far you can zoom is unchanged.
  (contributed by @teslatankx, #257)
- **The trigger button grid follows the player's civ and starting age**
  (GH #230): under Change Train Location, Add Train Location and Change
  Research Location it shows only what the effect player's civ can have and
  drops techs the starting age already has, frames the effect's cell green,
  or red with a tooltip when the button won't show, and can show every
  trigger's location changes for that player. Map Analysis has a new *Train
  and research buttons* check for location effects whose button won't show.
  (contributed by @teslatankx, #231)
- **Garrisoned buildings show the in-game garrison flag** (GH #203): a
  building holding units draws its flag in the Stepped and Sloped views, in
  its owner's architecture style and at the game's own position, whether or
  not Show Garrisoned is on. Rams, siege towers and transport ships show
  theirs too.
- **Auto beach works for land too** (GH #259): painting land into water
  with Draw, Draw Line or Draw Rectangle lays the beach on the water side.
  Beaches, bridges and non-navigable shores still lay none, and rice
  paddies, mangroves and reeds beside the stroke are kept.
- **Unit Brush tool** in Units mode (GH #170): paint the picked object across
  the brush in one drag, one undo step per drag. A Density setting decides
  how many tiles get a unit (each tile is rolled once per drag). Place Unit's
  placement rules apply (Free placement lifts them), and a stroke never
  stacks units on itself. Each unit gets a random facing or tree variant, or,
  with *Random facing/variant* unticked, the one last set in Place Unit or by
  the Eyedropper. Walls, gates and cliffs keep their own tools.
- **View > Grid can set how often the stronger line repeats** (GH #131):
  every 2, 4, 8 or 16 tiles. 4 is the default and today's look.

### Changed

- **Flip Selection mirrors across the selection's own edges** (Flip West ↔
  North, Flip West ↔ South) in every view, for a pasted region too. In the
  isometric views it used to mirror the screen, which looked like a quarter
  turn, and in Top-down Flat across a diagonal; the region now keeps its
  place and shape.
- **Wheel zoom stops at every zoom level's own size**, not only the native
  sprite size, so terrain and sprites are drawn sharp at more zoom steps.
- **A finer zoom level at Graphics quality Default**: zooming in past the
  native sprite size reaches a level where unit sprites are drawn at exactly
  twice their size.
- **A fast wheel roll no longer pauses at each zoom level**: rolling the
  wheel through levels the map has already drawn zooms straight through.
- **Faster trigger overlays**: selecting many triggers with large areas, or a
  whole-map area, no longer stalls the map in Sloped, and is faster in every style.
  Large selections also redraw faster after a unit or elevation edit.
- **Moving a pasted region no longer stalls**: dragging a large selection or
  pasted block is smooth, an idle large selection no longer slows the app, and
  Stepped's selection tint covers the outlined area evenly.
- **Outlines no longer slow edits**: with Footprint Outlines or Fish Outlines
  on, unit edits and elevation drags no longer slow down on large maps (Sloped
  especially).
- **No more growing idle pauses**: long editing sessions no longer build up
  longer and longer pauses.
- **Faster first open**: opening a unit-heavy map is faster, most of all the
  first open after a restart: unit sprites now load in the background while
  the map loads.
- **Faster terrain strokes**: strokes in Stepped and Sloped no longer repaint
  every cached zoom level.
- **Clicking an object in the Units catalog shows it in the Inspector, even
  with units selected** (GH #357): the selection stays selected, and Show
  selection or any selection or edit brings its fields back.
- **Buildings draw the upgrades a player's civilization and starting age
  already have** (GH #328): Armenian and Georgian monasteries draw as
  Fortified Churches, Settlements past the Dark Age and Central Asian siege
  workshops draw their upgraded art, an Imperial start draws Guard Towers
  and Fortified Walls and gates where the civilization has them, a
  Post-Imperial start draws Keeps, and Satrapy town centres show their
  age's annexes.
- **Scatter snaps every object bigger than one tile onto the game grid**
  (GH #301, GH #333): deep fish, shipwrecks, mountains and cliffs, as it does
  buildings. One whose footprint would hang outside the area (or off the
  water, with Water only) is skipped, so a scatter can place fewer than asked.
- **Theme files carry trigger status** (GH #338): the marker style, the
  Complete and Something missing colours, *Mark triggers that pass* and
  *Colour section rows*.
- **Map Analysis no longer counts missing scenario instructions** (GH #319):
  the finding is still listed, but a map whose only finding is missing
  instructions reads Clean on N of N checks.
- **More trigger section markers are recognised**: names with only a leading
  rule (`----- ambush-setup`) or one `~` on each side (`~Part I~`) now head
  their own section, and like other section headers they are never flagged
  for having no effects. A marker right under another header leaves that
  header empty.
- **The compass turns units as you drag it** (GH #71), instead of on release:
  the whole drag is still one undo step, and a drag back to where it started
  leaves none.
- **A step over a "(mixed)" Rotation turns every unit** and keeps each one's
  own facing (GH #71), in the arrows, the wheel and the compass's wheel. A typed
  value or a compass click still sets them all to one facing.
- **One field order across trigger forms** (GH #278, GH #275): conditions and
  effects keep the fields they share in the same place. Modify Attribute and
  its siblings start with their quantity rows, Quantity Float sits directly
  under Quantity, and a few other types moved.
- **Trigger areas use the game's box layout** (GH #277): a condition or
  effect's area shows X1 Y1 over X2 Y2, each caption above its box.
- **Game data refreshed for the Oct 2026 game update.** Dark Age barracks,
  docks and town centres fly their civ's own garrison flag, and elephant
  archer HP, walrus food and komodo and snake attack match the patch. A
  scenario saved by this update has not been tried yet, and Return of Rome
  keeps its Sept 2026 data.
- **Mirror Map no longer refuses over grass, plants, flowers** and other
  objects units walk through: their copies are placed even where they share
  a tile with an original.
- **Mirror Map and Resize Map remember what you last applied until you
  quit**: every Mirror option, and Resize's anchor.
- **The Players selector greys players past Number of Players**: all eight
  stay selectable and editable, and changing the count updates the marks in
  place.
- Terrain mode's List view drops the large swatch beside the terrain list;
  each row already shows its own (GH #258).
- **One key can go on commands of different modes** (GH #267): a Terrain
  tool and a Units tool, say. A command that works only in some modes shows
  them after its name in Settings > Keybinds and on the Keyboard and Mouse
  page. Commands that work in every mode keep their key in every mode.
- **Settings > Mods lists mods the game has disabled** (GH #264): the Mod
  art list also shows mods switched off in the game's mod list, marked
  "(disabled in game)" and off until ticked. A ticked one draws at its place
  in the game's mod order, in DEscape only; the game's mod list is not
  changed.
- **Settings > Tools sets what each Tool Options control starts at**, with a
  Default button per row, Load From Toolbar and Reset All to Defaults. A
  change on the toolbar now lasts until DEscape closes. That includes Trees,
  Eye candy, Edit Area and Tile borders, which used to keep their last tick:
  the state you left them in became their default.
- **The placement preview shows a refused placement**: Place Unit's hover
  preview and the Move drag preview now show, before you click, a placement
  the game would refuse. A refused sprite is tinted red, and a refused
  coloured mark is filled red and cross-hatched. A group drag tints only the
  units that can't go there. The colour is the new Refused placement row in
  Settings > Appearance.
- **Settings > Appearance separates its sections** with rules and more
  spacing.
- **Settings opens at its intended size again**, 520 px wide rather than
  about 800: long font names are cut off in the closed UI font picker (its
  list still shows them whole), and wide rows on Appearance, General, Tools
  and Keybinds wrap or take a second line. Each Mouse Wheel dropdown sits on
  its own line under its row's name.
- **Resize Map warns how many trigger references will point at deleted
  objects** when the resize removes units that triggers name. The references
  are kept as written, as Delete does.
- **A message is limited to 32,767 bytes.** Longer text used to save a file
  that would not reopen.
- **A wheel row set to Brush size, Rotate preview or Brush size or rotate
  preview no longer zooms where its action has nothing to act on** (GH
  #245): it does nothing there instead, Ctrl + wheel by default included.
  Only a row set to Zoom zooms, and so does a modifier combination with no
  row of its own.
- **GAIA-only objects stay with GAIA** (GH #32): wild animals, resources,
  trees and the Others the game's editor lists only for GAIA (rocks, plants,
  ruins, relics and more) are hidden from the Units catalog while Owner is a
  player, in both Age of Empires II and Return of Rome. Settings > Advanced >
  *GAIA-only objects* can keep them listed instead. No owner change (the
  Inspector, Find, a garrison row, Convert, Find and Replace) gives one to a
  player any more; giving one to GAIA always works. Invisible Spawner A-J are
  listed under Other, CUMAN DISABLED moves behind "Show editor-hidden
  objects", and the Granary shows its building portrait.
  (contributed by @teslatankx, #260)
- **Trigger status icons have their own column** (GH #166 follow-up): the
  tick and cross sit in a narrow column between ID and Trigger, shown in the
  two icon marker modes, so trigger names line up. A section row now shows a
  tick or cross from its own conditions and effects, or a dash when it has
  none; Settings > Appearance > Trigger status gains *Colour section rows*,
  off by default.
- **Settings has a Mods tab** holding the profile folder and the Mod art
  list (GH #244).
- **Smoother zooming with Show sprites off** in Stepped, Sloped and top-down Flat: the
  neighbouring zoom levels are prepared in the background, so the first
  visit to a level no longer pauses (GH #181, in part).
- **Smoother, faster zooming out**: at fit and zoomed out past it, the map
  is drawn from an area-averaged copy of its coarsest detail level instead
  of a bilinear sample that skips pixels, so fine textures and thin lines
  shimmer less, and each zoom step there repaints about four times faster
  (GH #181, in part).
- **Zooming fast through levels not yet built no longer pauses**: the map
  shows briefly blurred and sharpens once the level is ready. This needs
  "Preload neighbouring zoom levels" on (GH #181, in part).
- **Faster large stroke ends and undos with Trees on** in Stepped and
  Sloped views: a batch of over 1000 trees updates the visible zoom level in
  place instead of rebuilding it.
- **Zooming one wheel notch at a time repaints faster**: once a zoom
  settles, the view one notch in and one notch out is drawn in the
  background, and that notch then shows it at once, with identical pixels
  (GH #181, in part).
- **Faster zooming out on a fast wheel roll** in Stepped, Sloped and
  isometric Flat: the wider view a zoom-out reaches, inside the current
  zoom level and on the next level out, is prepared in idle time, so those
  steps no longer redraw map tiles while the wheel turns. This needs
  "Preload neighbouring zoom levels" on (GH #181, in part).
- **Smoother fast wheel rolls**: zooming no longer waits behind background
  zoom-level preparation, and no longer pauses partway through a fast roll or
  between notches while the map's sprites are shown.
- **Faster redraws when zoomed in**: between detail levels the map draws
  about a third faster, and two to three times faster when zoomed in close
  on the most detailed level, with identical pixels.
- **Faster zoom, pan into new map and large-undo repaints** on multi-core
  machines: the parts of the map a repaint is missing now draw on worker
  threads, with identical pixels. Perf Trace reports a pooled chunk as
  `prepare` and the wait for its batch as `join`, instead of `composite`.
- **Faster large undos and big stroke ends** in Stepped and Sloped views on
  multi-core machines: a large patch of the map redraws on worker threads,
  with identical pixels.
- **Faster undo and redo of large terrain edits** in the isometric views and
  Flat: the terrain blending of restored tiles is reused instead of
  recomputed.
- **Faster repaints with Terrain Blending on** in the Stepped and Sloped
  views: the blending share of a repaint takes about half as long, with
  identical pixels.
- **Faster top-down Flat terrain edits**: an edit repaints only the zoom
  level in view instead of every cached one.
- **Edit > Scatter Units in Region… works from a Units-mode selection**
  (GH #196): with no Select region, the area is the selected units'
  bounding box plus a *Grow by* margin (default 2 tiles), and the greyed
  item's tooltip says how to get an area.
- **Colour Selection by Owner uses the game's team colours**, the same tint
  as the unit sprites, so a selected unit's highlight matches its sprite and
  follows a file's stored player colour. GAIA and the marquee keep the
  configured colour.
- **Footprint outlines and range rings coloured by owner use the game's team
  colours too**, so a selected building's outline, ring and highlight share
  one colour.
- **The Units inspector opens tall enough to show the whole placing card**
  at the default window size.
- **The unit selection survives a mode switch**: it stays highlighted in
  Terrain, and Edit > Scatter Units in Region's move mode works with units
  selected before the region is drawn. Other modes hide it until you return;
  opening or closing a map clears it.
- **`tools/release_render_diff.py` compares against the latest release**
  (now v0.10), and a new `--inject shift-skirts` control fails if the
  comparison stops covering the vertical faces below raised Stepped tiles.
- **Smoother units and buildings when zoomed out** (GH #254): at Graphics
  Quality Default and Enhanced, sprites drawn below their native size are
  shrunk with an area average, so spears, bows and outlines no longer break
  into dashes. Needs the native renderer, which release builds include.

### Fixed

- **The map no longer creeps a pixel or two** each time it redraws after a
  settings, Mod Art, quality or style change.
- **The hover readout updates after an edit or an undo/redo** under a still
  pointer, instead of showing the tile as it was until the mouse moved.
- **Gates of the Achaemenids, Athenians, Spartans, Macedonians, Thracians and
  Puru keep their flags** in every orientation (top-down Flat, and a rotated
  span gate in every view).
- **Scripts: setting a P1-P8 player value outside its range** (e.g. a negative
  population limit) raises ValueError on every file version; older files took
  it silently.
- **Triggers mode's left pane can no longer be dragged narrower than the
  Triggers panel**: below it, condition and effect fields sat past the pane's
  edge with no scrollbar to reach them. To fit it at the largest UI font, the
  include changeable weapon objects checkbox is now captioned "include
  changeable weapons".
- **Debug Log level colours stand out on every theme** (GH #358): warning and
  error lines get a tinted band behind them, so they no longer blend into the
  normal text on the default parchment themes.
- **The trigger form's item id row** follows a changed source unit, technology
  or tribute.
- **Terrain mode's List view**: the Name column and the selected row's
  highlight span the whole list.
- **Settings opens wide enough to show every tab title** at the current UI font.
- **Tooltips and Find and Replace confirmations name commands** (Edit > Undo,
  Select All, Deselect) instead of default keys that go stale once rebound,
  and the Isometric elevation height tooltip says it also drives Sloped.
- **A mouse wheel over the Garrison list's Owner box** no longer reassigns the
  selected rows unless the box has focus.
- **Moving a group that includes a bridge** judges the units on its deck where
  the bridge lands, not where it stood.
- **Switching to the Unit Brush, Convert or Eraser by key during a Move drag**
  no longer freezes the drag's preview, so a Rotate key turns it where the
  cursor is.
- **Shift + Wheel bindings also respond to a sideways scroll**, which is how
  macOS sends Shift + scroll.
- **Windows taskbar and executable icon** (GH #250): source launches, the
  setup splash and `DEscape.exe` now use DEscape's icon instead of Python's
  or the default build icon.
- **Top-down Flat no longer errors on a zoom change mid-erase**: with sprites
  on, zooming during an Eraser or Convert drag could raise an internal error
  instead of drawing the units.
- **Shipwrecks, flares, ruined-building rubble and the editor-hidden dolphins
  and whales cover their in-game size** (GH #333): their mark, click target,
  selection outline and Footprint Outline span 2x2 to 4x4 tiles instead of
  one, and a wall run stops at a wreck's or flare's whole footprint. The
  hidden dolphin DOLP3 draws its body.
- **Rotate turns the Unit Brush's preview** (GH #355): the Rotate commands
  and the wheel's Rotate preview binding turn the brush's hover preview, and
  the objects it paints take that facing or variant. A turn unticks Random
  facing/variant.
- **The facet direction preview shows the facing the game uses** (GH #167):
  the arrow and sprite under a Create Object or Replace Object effect's
  Facet field were two steps off. A facet is now read as the unit's own
  direction number, measured in game: a Trebuchet counts in its own 32
  directions, and a facet past the unit's last direction faces like facet 0.
  A Replace Object that keeps the same unit type keeps the unit's facing in
  game, whatever its Facet; the preview still shows the Facet there.
- **A fish's placement preview is ringed** (GH #281): with Fish Outlines on,
  Place Unit's and the Unit Brush's preview of a fish is ringed like a placed
  fish.
- **Turning a gate, or replacing objects with a gate, clears the walls under
  it** (GH #339): cycling a gate's orientation or Find and Replace into a gate
  removes the walls under the gate's new footprint and reshapes the walls
  beside it, as placing a gate does.
- **Deleting a wall reshapes its neighbours** (GH #340): deleting, cutting or
  erasing a wall or gate rewrites the stored shape of the walls left beside
  it, so a run's new end is saved as an end piece. Find and Replace does the
  same when it turns objects into walls or a wall or gate into something else,
  and the new wall takes its neighbours' shape.
- **Pasting walls or gates reshapes the walls beside them**, and each pasted
  wall takes the shape of where it lands, so a wall cut from a run and pasted
  back joins it again.
- **A wall where a single wall meets a diagonal run** gets the diagonal shape
  the game gives it, not a tower, when an edit creates or reshapes it, and
  radian-encoded files draw it that way.
- **Deleting or erasing a map's last radian-encoded wall** now redraws every
  wall whose shape that changes, not only the walls beside it.
- **The Cliff tool removes trees under a new cliff**, instead of leaving a
  forest standing inside it.
- **Athenian, Spartan and Macedonian Fortified Walls draw with their own
  Greek art** instead of the western set (GH #329).
- **Find and Replace numbers trigger conditions and effects by their row in
  the Triggers pane**, counting from 1; the CSV's `entry_index` is unchanged.
- **Selecting two or more units no longer leaves blank space** under the
  Units inspector's fields.
- **In Units mode with a map open, the toolbar no longer runs past the window
  edge**: the Rotate buttons count when deciding which tools move into More
  Tools.
- **Walls draw as the game shows them** (GH #348): a wall standing alone or
  ending a run draws as a tower even when the file stores a run piece for it
  (a wall moved before the GH #266 fix, or a file another tool edited), and in
  files that store wall shapes as angles, diagonal wall runs draw as diagonal
  runs instead of random pieces.
- **Collapsed trigger sections stay collapsed** when Section Up/Down swaps two
  same-named sections, a bare `------` section is duplicated, or either is undone.
- **A second running copy no longer reads half-written settings or an autosave
  index** (GH #353): both files are replaced atomically, keeping symlinks and permissions.
- **The wheel and compass work on a group mixing direction counts** (GH #71),
  such as trebuchets and Long Swordsmen, which used to flip between two
  facings and lose the compass pointer.
- **Smoke and Flames 1-4 draw their fire and smoke** instead of a coloured
  mark (GH #256).
- **Editing a trigger no longer changes the stored quantity of its effects**:
  every effect whose quantity you did not change keeps the numbers it had. A
  value of 0 on an attribute such as Movement Speed is no longer saved as -1 or
  a leftover number, and the trigger panel now shows that 0. Files already saved
  keep the changed value.
- Saving, closing, opening another map or starting a new one no longer drops
  text or a number still being typed in a field; it applies first, and the
  unsaved-changes question counts it.
- Set Elevation, Elevate and Paste Region no longer leave a two-level step
  beside a filled gap, which could crash the game on load.
- **File > Data Mod loads a mod whose `.dat` breaks rules DEscape measured
  on the game's own data**, such as Galactic Battlegrounds (GH #262): those
  objects are drawn simplified or left out, and the status log lists them
  once. File > New Map no longer crashes on a data mod's own terrains.
  (contributed by @teslatankx, #269)
- **Mirror Map's overlap refusal names the right unit**: the building or
  cliff that spills across the symmetry axis or slice boundary, and the
  tile it spills onto, instead of the trees whose copies land on it.
- Terrain mode's side panel can no longer be dragged narrower than its
  filter, show-unused box and terrain names (GH #142).
- **Allied victory writes both stored copies of the flag** (Diplomacy's and
  the Units section's), and is read-only on a file whose second copy can't
  be verified.
- **Sloped hills fold like the game's**: each tile's slope now creases
  along the diagonal AoE2:DE picks for it, so a unit on such a tile stands
  on the same spot of its tile as in the game.
- **The stack badge stops counting half-visible units**: a unit placed off
  its tile's centre whose mark shows past a building's edge is no longer
  counted as hidden under it.
- **Moving triggers in a Legacy-order file warns**: the first move in a file
  that runs triggers in ID order says the move does not change which runs
  first.
- **A gate moves past its own corner pieces**: a gate dragged less than its
  own length is no longer refused on the corner pieces real files store at
  its ends.
- **Mirror Map's shaded source slice has no stray line**: on an odd-sized
  map, 4-way rotational and 4-way reflective (map axes) also sourced the
  centre column's or row's far half, and on any map 4-way reflective (screen
  axes) sourced a diagonal line from the West tip to the centre, copying
  tiles from outside the shaded slice.
- **Moved walls reshape** (GH #266): a wall you move takes the shape of its
  new place (a tower when it stands alone), and the walls it leaves or joins
  reshape too, so DEscape shows the walls as the game does. Moving a wall
  left stale by an earlier move fixes it.
- **Top-down Flat: zooming in the middle of a Convert drag** no longer
  leaves the newly shown zoom level drawing units out of step with the map.
- **Players mode: P1-P8 Pop Limit can no longer go below 0**, which crashed
  the editor on edit.
- **Players panel: switching player at a narrow pane no longer squeezes the
  form's rows**; it scrolls.
- **Units inspector: the mouse wheel over an unfocused Owner, Unit State or
  Capture Flag dropdown scrolls the inspector** instead of changing the
  selection.
- **Units mode: the left pane can no longer be dragged narrower than the
  Units panel needs.**
- **Place Unit and Move accept a land unit on a bridge over water**: the
  bridge's deck counts, not the water stored under it.
- **Convert and the Inspector's Owner no longer move an occupant without its
  host** when that host is refused for holding a GAIA-only object.
- **Cliff drag keeps a run's layout when it settles on the last contact
  pass**, instead of falling back to its first pass.
- **Triggers: a multi-selection mixing Task Object (or 8 similar effects)
  with an effect like Kill Object shows their shared Selected Object IDs
  field.**
- **Triggers: a ▲/▼ kept on only for Ctrl+click says so**: its tooltip reads
  "(already first: Ctrl+click gathers the selection here)" instead of a bare
  "(already first)", and the same for last.
- **No faint line of smeared terrain at fixed places on the map.** At most
  zoom levels a 1-2 pixel line showed every 2048 drawn pixels; the map now
  draws seamlessly there.
- **Units standing beside a building's front faces draw in front of it**
  (GH #20, in part), not behind: an archer at a Barracks' front-left face or
  a villager beside a Town Center is no longer covered by the building.
- **An arrow-key nudge stops at the map edge.** A unit selection with a unit
  on the edge no longer slides off the map, where it vanished and the next
  nudge crashed; nothing moves, and the status line says why.
- **Return and Enter pick a list row on a Mac**: in the unit catalog, the
  terrain swatches, a value picker and the Disables lists they now add or
  pick the row, as on Windows and Linux, instead of doing nothing.
- **A hand-edited `config.yaml` with a non-ASCII folder name reads right on
  Windows**: it is read as UTF-8 (the example's encoding), a byte-order mark
  included, where Windows' default encoding garbled the path. A file saved
  in the older ANSI encoding still reads.
- **A Messages box's grip drags it down to its two-line minimum** in a pane
  with room, where it used to stop about a line short.
- **Monasteries and Fortified Churches hold relics**: a Monastery now shows
  a Garrison block that takes relics (and nothing else), and a Fortified
  Church takes relics along with its villagers and monks.
- **The Units inspector clears when opening or closing a map**, instead of
  keeping the previous file's selected unit or group fields.
- **Keeping a large unit selection in Terrain no longer slows every elevation
  drag step**: its highlight refreshes once on release. Scatter also disables
  when an undo or filter removes the last kept unit and no region is selected.
- **Walls and gates lie along the square grid in top-down Flat** (Isometric
  View off, GH #151): a wall run along x draws horizontal, along y
  vertical, and a gate along its own footprint, instead of keeping their
  isometric angle.
- **Map Options no longer crashes on scenarios saved at version 1.49**
  (GH #240): the Secondary game mode row is hidden on those files, and the
  other Map Options and Players rows can be edited there. (contributed by
  @teslatankx, #249)
- **Seagulls draw** as their animated effect, like the Butterflies.
  (contributed by @teslatankx, #242)
- **Trigger undo no longer loses an edit on Save**: undoing past an edit to
  one trigger no longer brings back another trigger's later edit. Copied
  triggers also keep their links to a trigger whose edit was undone since
  the copy; only a deleted target clears a link.
- **Trigger status text is readable on the Wood and Light themes**: the green
  and red row text is shaded to stay legible, also after a theme change.
- **Terrain blending has no square steps in coastlines and water inlets**:
  two neighbouring cells of the same ground, blended against the same
  neighbour, now meet smoothly along their shared edge.
- **Cliff tool**: Short Marble runs drawn east or south stay straight,
  Marble and Short Marble runs drawn north start on a thin piece instead of
  the picked one, and closing a drag by leaving the map or jumping in the
  History window no longer leaves a stale highlight or ghost.
- **Create Decision's two option texts are text fields**: typing in them no
  longer makes Save fail.
- **The grid is as strong in Sloped as in Stepped when zoomed in** (GH
  #131): past 100% Sloped now draws the map at full detail instead of
  enlarging its 100% image, so with Follow Terrain Elevation on the grid no
  longer looks darker there.
- **The Map Options Execution order row no longer greys out** after adding
  or removing a trigger.
- **Messages: *Use my text (clear string ID)* sits under its warning**, so a
  field with a language-file string no longer runs off a narrow side panel
  (GH #142).
- **The View stats table fits a narrow side panel** (GH #142): the Note
  column hides and labels elide when there is no room, with the full text in
  tooltips and Copy, and the columns re-fit when a vertical scroll bar appears.
- **The stacked-unit badge's bottom positions no longer draw above its top
  ones** when the badge outgrows a small tile; it settles on the tile's
  middle row instead (GH #100).
- **A Cliff drag that closes a loop on its own first piece joins the closing
  end** instead of leaving it an end cap.
- **Changing a condition's or effect's type no longer lists fields that were
  never set** as not carried over.
- **Mirror Map with Units works on older scenarios** (file version 1.54 and
  earlier): Preview and Apply failed with an error there instead of
  mirroring.
- **Objects a cosmetic mod hides in game draw their game art**: with Mod Art
  on, grass, bushes and flowers that a mod such as Useless Plants Remover
  blanks draw the game's own art instead of a grey mark. A mod's deliberately
  blank building piece (Open TC with Range's town centre back) still draws as
  a gap.

## [0.10] - 2026-10-18

### Added

- **Icons for every tool and menu command**, in colour, re-inked to suit each
  theme. Settings > Appearance > *Toolbar buttons* picks icons and text (the
  default), icons only, or text only; each tool's tooltip names it and its key.
- **Cosmetic mods draw on the map**: art from your enabled mods (trees,
  buildings, units, walls, terrain textures, `.sld` or `.smx`) replaces the
  game's own in the game's mod order. View > Layers > Mod Art turns it off,
  and Settings > General leaves single mods out.
- **Units mode object list rework** (GH #68, GH #6): Units, Buildings,
  Heroes and Other buttons, a class filter, and icon, name or grid views
  (remembered) for the object list. Portraits and thumbnails load without
  stalling the window, and sprites with no portrait face the viewer.
- **A card for the picked object** (GH #148): Units mode shows the picked
  object's portrait, Unit ID and base stats on a card in the inspector while
  nothing is selected, replacing the side sprite preview and the "Placing:"
  line. A mixed selection counts its types, Range reads min-max where they
  differ, and portraits wear the owner's player colour.
- **Select and Move tools in Units mode** (GH #47): Select (S) picks units
  by click, Ctrl/Shift-click, repeat clicks on a stack, or a box that can
  start on top of a unit. Move (V) drags a unit, or the whole selection when
  you grab a selected one, and shows Off-grid, Free placement and "Moving a
  gate updates walls".
- **Rotate and flip a pasted region** (GH #197): Rotate turns a just-pasted
  region a quarter turn as a block, and Edit > Flip Selection mirrors it
  left/right or top/bottom on screen. Walls, gates and unit facings turn
  with it, and the paste plus every turn and move stays one undo step.
- **Villager (Random)** (GH #164): a Units panel row that places a male or
  female villager at random, in Place Unit and Scatter.
- **Mouse wheel keybinds** (GH #172, GH #210): Settings > Keybinds opens
  with four Mouse Wheel rows (Wheel, Ctrl + Wheel, Shift + Wheel,
  Alt + Wheel), each a dropdown: Zoom, Brush size or rotate preview, Brush
  size, Rotate preview, Pan up / down, Pan left / right, or Nothing. A change
  applies at once, and an action with nothing to act on zooms. To size the
  brush or turn Place Unit's preview with the plain wheel, set Wheel to
  "Brush size or rotate preview" and Ctrl + Wheel to "Zoom". Two defaults
  change: Ctrl + wheel in a brush tool steps the brush size instead of
  zooming, and Alt + wheel zooms where it did nothing. Any other modifier
  combination zooms, so Ctrl + Shift + wheel over the preview no longer
  turns it.
- **Eyedropper in Units mode**: click a placed unit to make its type, owner
  and facing or variant the next Place Unit placement. Shift+click copies
  the type only.
- **Move a trigger five places, or to the top or bottom** (GH #211):
  Shift+click on ▲ or ▼ moves the selected triggers five places, and
  Ctrl+click moves them to the top or bottom of their own section (the whole
  list in a file with no sections). The right-click menu gains Move Up, Move
  Down, Move to Top and Move to Bottom. Conditions and effects get the same
  clicks and menu entries inside their own list. Six shortcuts under
  Settings > Keybinds > Triggers do it from the keyboard while the trigger
  list or the condition/effect list has the focus: Alt+Up / Alt+Down (one
  place), Alt+Shift+Up / Alt+Shift+Down (five), Alt+Home / Alt+End (top,
  bottom). Each move is one undo step.
- **Terrain blending** (GH #13): with textures on, each tile blends into
  higher-priority neighbouring terrain through the game's own transition
  masks, each reaching the neighbour fully at their shared edge, and a tile's layered
  second terrain draws over it, in all three
  terrain styles. A first pass, not an exact match for the game. Toggle it
  with View > Layers > Terrain Blending, remembered between launches.
- **Cliff preview** (GH #128): with the Cliff tool, hovering the map shows
  what a click would place, centred on the cursor with its footprint
  highlighted, and a drag previews the whole run it will lay. The preview
  clears when the pointer leaves the map and on a tool switch, and returns
  at the cursor after an undo.
- **Eraser tool** (GH #184): a brush in Terrain and Units mode that deletes
  what is under it, one undo step per drag. Its Targets menu picks Units,
  Buildings, Trees, Terrain Overlay, Invisible Objects and Gaia Objects
  (Everything ticks all six); Cliffs is a separate opt-in. Objects hidden by
  Filters are not erased, except that erasing a building also erases its
  garrison. Default key X.
- **Rotate before placing** (GH #172): with Place Unit armed, Ctrl+wheel or
  the Rotate keys turn the placement preview before you click. Units turn,
  trees and scenery step through their variants, gates switch orientation,
  and each click places what the preview shows. Plain wheel still zooms.
  While the cursor is over the map the Rotate keys turn the preview, not the
  unit just placed; move off the map to rotate the selection.
- **Facet direction preview** (GH #167): a Create Object or Replace Object
  effect shows under its Facet field an approximate direction the unit will
  face (the facet mapping is not yet confirmed in game), with the unit's own
  sprite when an install is configured. Unset shows nothing.
- **Trigger status colours** (GH #166): Triggers mode marks each trigger,
  condition and effect green when complete and red when a required field is
  missing or a unit or trigger it names doesn't exist; hover a red row for
  what's missing. Objective, objective header and on-screen display
  triggers may have no effects, and types DEscape
  doesn't know stay unmarked. Settings > Appearance > Trigger status offers
  tick/cross icons, both or off, can stop marking rows that pass, and sets
  both colours.
- **Section Up / Section Down** (GH #133): move the selected trigger's whole
  section past its neighbouring section in one undo step. Move Up/Down
  still move a section header on its own.
- **Show Obstacles filter** (GH #149): rocks, ruins, statues and mountains
  that units can't walk through get their own toggle, split off Show Eye
  Candy.
- **Edit > Find and Replace…** (GH #144): a modeless dialog. Its Objects tab
  finds placed objects by name, regex or #id, owner, category, type and area,
  then selects, deletes, re-owns, exports to CSV, or replaces their type
  (keeping reference ids, and optionally retargeting trigger type filters in
  the same undo step).
- **Find and Replace's Triggers tab** searches trigger text, XS, the types
  conditions and effects name, and which triggers use a placed object; it
  replaces text or types, deletes, enables or disables matches, or exports
  them to CSV.
- **The September 2026 patch's objects and terrains**: its 64 new
  editor-visible objects (Jarl, Longhouse, Seal, Elk, the Norse heroes and
  more) can be placed, terrains 131-133 appear in the Terrain browser and
  Scatter, and every object or terrain the game data knows is named instead
  of `UNKNOWN_<id>`.
- **More player stats in View mode** (GH #145): units and buildings split by
  role, Water/Unique/Heroes rows, and for GAIA the resource piles, animals,
  cliffs, relics and the map's total food/wood/gold/stone.
- **More UI themes**: Dim, High contrast dark/light, Solarized light/dark and
  a Wood and Dark Wood family after the in-game editor (each with red, blue,
  green or purple buttons and selection), plus per-role custom chrome colours
  on top of any theme. "Button" colours push buttons only; "Tabs and
  drop-downs" colours tab pages, tab bars, drop-downs, tool buttons and table
  headers.
- **Export / Import theme** in Settings > Appearance: the look settings as a
  `.descape-theme.yaml` file, with a summary of what will change and what
  was skipped before applying.
- **Map > Resize Map…** (GH #45) grows or shrinks a square map from any of
  nine anchors. Terrain, elevation, objects and trigger areas move with it,
  new ground takes the nearest edge's height, and objects pushed off the
  map (with their garrisons) are deleted after a count. Not undoable. Also
  `batch_api.resize_map()` for scripts.
- **A Wall button on the Place Unit and Wall Rectangle options row** (GH
  #125, GH #190): click for the last wall you used, or its arrow for any of
  the 9 wall-family objects. Convert and the other Units tools do not show it.
- `tools/gen_blank_maps.py --sizes` accepts `WxH` and writes non-square
  blank maps with asymmetric terrain markers, for testing non-square
  support in-game.

- **Help > About credits AoE2ScenarioParser** (GH #113): its author, link
  and GPL-3.0 licence.
- **Search box on the Keybinds tab** (GH #116): filters by action name or
  bound key; sections with no match hide.
- **Edit > Scatter Units in Region… can move the selected units** (GH #105):
  a "Move the selected units" mode sends each unit selected in Units mode to
  a random eligible tile of the region, one per tile while there is room, as
  one undo step. Only the position changes; rotation and every other field
  are kept, buildings snap to whole tiles with their own footprint (one that
  cannot fit, or would land on one that stays put, stays put), and a
  garrison moves with its host. A unit never
  lands inside another multi-tile building, even with Avoid unticked.
- **Gates take a typed Rotation in the Units inspector** (GH #61): 0 to 3
  picks the orientation in the order Rotate steps (SW to NE, W to E, NW to
  SE, N to S). One undo step, and a group of gates can be set together.
- **Triggers: Add Tag to Selection… and Remove Tag from Selection…** (GH
  #101), in the new Tags menu beside the tag filter, tag or untag the
  selected triggers, one undo step each. Add Tag skips a trigger that
  already carries the tag anywhere in its leading tags.
- **Triggers: selecting a Create Object effect shows a hint** naming the
  Create Objects toolbar tool (GH #59).
- **Auto beach also works with Draw Line and Draw Rectangle** (GH #88), in
  the same undo step as the shape.
- **Tooltips on every menu item and on each Elevation View entry** (GH #55).
- **The Ruler's Tool Options row shows how to remove a ruler** (right-click
  its end), and the status log mentions it the first time (GH #108).
- **Garrison manager** (GH #115): drop units on a tower, castle or other
  host to put them inside (the host is outlined while you drag; Shift-drop
  still moves). The Inspector's Garrison block adds Pick from map,
  Copy/Paste between hosts, Unload and a per-row Owner.
- **Walls can skip occupied tiles** (GH #124): a "Walls skip occupied tiles"
  toggle, off by default, for Place Unit's wall runs and Wall Rectangle.
  Trees, resources, buildings, units and invisible blockers leave a gap with
  run ends either side; eye candy does not block, and existing walls and
  gates are still never doubled.
- **Overlay opacity sliders** (GH #129) in Settings > Appearance (10-100%)
  for the Units selection, the Select tool region and trigger overlay areas.
- **Settings > Saving can put autosaves in a folder of your choice**
  (GH #127). A `mods/subscribed/` folder is refused.
- **View > Footprint Outlines: Units only, Merge tiles and Colour by Owner**
  (GH #143). Units only leaves out buildings, walls and gates (siege counts
  as units; a garrisoned unit outlines one tile at its host's point). Merge
  tiles draws one outline per footprint; a diagonal gate, and a Sloped farm
  over steps of more than one level, keep per-tile outlines. Colour by Owner
  uses each player's colour, GAIA keeps the configured one. Merge tiles and
  Colour by Owner are listed on the Keybinds tab, unbound by default.
- **Triggers: the two String Table IDs, Description Order and Execute On
  Load are editable** (GH #141), the last for scenario 1.55 and later, with
  tooltips explaining Make Header, Description Order and the string table
  ids.
- **Trigger form and Messages mode: multi-line text boxes have a grip on
  their bottom edge** that changes their height in whole lines (double-click
  resets), and each field's height is remembered across restarts (GH #139).
- **Triggers: right-click Cut/Copy/Paste on triggers, conditions and
  effects, and Edit > Cut (Ctrl+X, rebindable)** (GH #137). Conditions and
  effects get their own clipboard and paste into any trigger, below the
  clicked row. A cut and pasted trigger keeps its name and the links other
  triggers held to it, and a paste that has to clear a link whose target
  changed since the copy says so. In Triggers mode, Edit > Cut/Copy/Paste
  act on the text while a text field has focus. Edit > Scatter Units in
  Region…'s menu letter is now N, so it no longer clashes with Cut's T.
- **Triggers: Set / Go to / Reset for location, area and object fields**
  (GH #138). Set Location takes one map click and Set Area one dragged
  rectangle (clamped to the map edge), each one undo step; Set Objects is
  the former Pick button. Go to centres the map on the location, area or
  objects, also on read-only files. Reset clears the group.
- **Triggers: Display Instructions preview** (GH #140). With one Display
  Instructions effect selected, a mock game screen under its fields shows
  the box at its position, the unit portrait, the text with its colour tags
  and variable names (or the language string an id names), and the display
  time and sound. It follows your typing and never edits the effect.
  Sounds are not played.
- **Map Analysis checks off-grid placement**: buildings off the half-tile
  grid (warning) or half a tile off their footprint's grid (info), and
  player and GAIA units not at their tile's centre (info, one row each).
- **Map Analysis flags resources and trees owned by a player** (warning,
  GH #206): game-made files only give those to GAIA.
- **Map Analysis lists objects in invalid positions** (GH #173): units on
  terrain they can't stand on (warning), buildings on terrain they can't
  stand on (info) and units overlapping another object (info).
- **Players mode lists GAIA** (GH #187), with the settings the in-game
  editor offers for it: civilization, architecture, the two locks, starting
  age, resources, colour and pop limit.
- **Terrain Target option**: in Terrain mode, a Target choice on the Tool
  Options row sets which terrain Draw, Draw Line, Draw Rectangle and Paint
  Can edit. Terrain paints the base terrain, Layer paints the layered
  terrain drawn over it, and Clear layer removes it. It matches the in-game
  editor's Layering Mode, and is hidden for files that store no layered
  terrain. With Target on Layer, the Eyedropper picks a tile's layered
  terrain.
- **The hover readout names a tile's layered terrain** (`layer=<name>`).
- **`batch_api.set_layer(tile, terrain_id)`** sets or removes a tile's
  layered terrain from a script.
- **Move Up and Move Down for conditions and effects** (GH #213), as ▲ ▼
  buttons at the end of the entry button row and in the right-click menu.
  They change the display order, as the in-game editor's arrows do, and
  work on a multi-selection. The button row needs no more width than
  before.
- **Copy, Cut and Paste units** (GH #192): in Units mode, Edit > Copy, Cut
  and Paste (Ctrl+C / Ctrl+X / Ctrl+V) act on the selected units, and a
  host's garrison rides along. Paste centres the group on the hovered tile,
  kept inside the map, as one undo step and selects it. Copied units share
  Edit > Clipboard History with copied regions.
- **Garrison Cut** (GH #204): the Inspector's Garrison block has a Cut
  button beside Copy. Paste inside another host then moves the same units
  there, keeping their IDs, so triggers that name them still work.
- **Units inspector edits Unit State and Capture Flag** (GH #186): two
  dropdowns under Rotation with the game's own labels, for one unit or a
  selection. A stored value with no label shows as Other (N) and is kept.
  Capture Flag is disabled with a note on a scenario saved before 1.59,
  which has no such field. Batch scripts get `UnitEditModel.set_status()`
  and `set_capture_flag()`.
- **Units mode: a "Moving a gate updates walls" option** (GH #194). With it
  on, a dragged or nudged gate removes the walls under its new position,
  fills the gap it left with the wall that continues its line, and reshapes
  the walls beside both sites. A gate with no wall in line leaves a gap.
- **Find and Replace: Go to** (GH #201): a Go to button on the Objects tab
  centres the map on the highlighted result row, as a double-click does.
- **Find and Replace: tick several rows at once** (GH #144): Shift+click or
  Ctrl+click highlights several result rows on either tab; Space then ticks
  or unticks them all, following the current row, and the right-click menu
  has Tick selected and Untick selected.
- **Map Analysis: Refresh** (GH #209): a Refresh button beside Close re-runs
  the analysis on the map as it is now, keeping the selected finding, the
  scroll position and collapsed checks.
- **Range rings in player colour** (GH #156): View > Range Rings > Colour by
  Owner draws each selected building's range ring in its owner's player
  colour; GAIA keeps the Range ring colour from Settings > Appearance. Show
  Range Rings moved into the new View > Range Rings submenu as Selected
  Buildings, and the
  default ring colour is now dark gray (a config that ever saved an overlay
  colour keeps its ring colour until that row is reset in Settings >
  Appearance).
- **Players mode: Set to Centre** (GH #157) puts a player's starting camera
  on the map's middle tile.
- **`tools/regen_game_data.py`**: regenerates every `.dat`-derived
  `descape/*.json` table together, records what it ran against in
  `tools/game_data_stamp.json`. `--check` reports whether an install still
  reproduces the committed tables, `--status` whether the install and the
  tables still match the stamp.
- **A radial facing dial beside the unit Rotation field**: facings and gate
  orientations, following Flat or iso view.
- **More brush shapes**: Rounded square, Square outline, Circle outline,
  Plus and two Line brushes join Square and Circle for every brush tool. An
  outline gets a Thickness (1-4) beside Shape. Lines follow the tile axes,
  so they are diagonals in the isometric views. Raising elevation with a
  hollow shape fills holes up to two tiles wide.
- **Settable Player Type** (GH #126): Players mode sets a player to Either or
  Computer. Settings > General gains an AoE2DE profile folder field with a
  list of the folders scanned for content, and a custom Personality's
  tooltip names the folder it came from.
- **Terrain picker as a grid** (GH #161): a List/Grid switch beside the
  terrain filter shows terrains as captioned swatches under category
  headings. The swatch size is in Settings > Appearance.
- **Gunpowder Keg in the Units list** (GH #208): the keg is listed under
  Other without ticking "Show editor-hidden objects", as in the game's
  editor. It is GAIA-only: Place Unit and Scatter give it to GAIA whatever
  the owner picker says, reassigning one to a player warns, and Map Analysis
  flags a player-owned keg, now worded "is GAIA-only". (contributed by
  @teslatankx, #223)
- **Drop a scenario onto the window to open it** (GH #221): dropping a local
  `.aoe2scenario` file anywhere on the DEscape window opens it, the same as
  File > Open, with the usual prompt for unsaved changes. Other files are
  refused. Of several dropped files the first scenario opens, and the status
  bar and log say how many were skipped. (contributed by @teslatankx, #224)
- **Ctrl+1 to Ctrl+8 toggle players in the Filters popup** (GH #207), and
  Ctrl+0 toggles Show GAIA. Each key flips that player's checkbox, so
  players combine, and all nine are rebindable under Settings > Keybinds >
  Filters. A config that already saved keybinds gets Ctrl+0 too, unless
  Ctrl+0 is bound to something else there. Bare digits still pick the
  active mode's player. (contributed by @teslatankx, #219)
- **Translucent Walls** (GH #35): View > Layers > Translucent Walls draws
  walls and gates at the opacity set by Settings > Appearance > Wall opacity
  (10-90%, default 50%), so units behind a wall line show through. Off by
  default, no key bound, remembered between launches, and greyed in Flat.
  (contributed by @teslatankx, #227)
- **Range rings around every building and around map revealers** (GH #153,
  GH #155): View > Range Rings gains All Buildings, Selected Map Revealers
  and All Map Revealers (their line of sight: 4, 10 or 20 tiles), each off
  by default, remembered and rebindable. The two All rings follow the unit
  filters (Show Buildings, Show Invisible Objects). Colour by Owner applies to every ring, and the submenu now sits
  below Show Trigger Overlay. (contributed by @teslatankx, #222)
- **Button slot grid for train and research location effects** (GH #169):
  Change Train Location, Add Train Location and Change Research Location
  label their fields "unit to train", "trained at" or "researched at" and
  "button slot", name each slot, and show the building's command panel as
  it will look after the trigger fires. Clicking a cell sets the slot.
  (contributed by @teslatankx, #228)
- **Move and resize a trigger area on the map** (GH #229): in Triggers mode
  with Pan, tick Edit Area and drag the selected condition or effect's area
  by its middle to move it, or by an edge or corner to resize it, one undo
  step per drag. Move, Resize and Tile borders pick what grabs.
  (contributed by @teslatankx, #232)
- **Set the XS script filename in Map Options** (GH #216): a Script filename
  row (scenario 1.40 and later) attaches an XS script without the official
  editor, saved the way the game's editor saves it. Type the name without
  `.xs`, or leave it empty for no script. Each name is one undo step, and the
  info page shows the unsaved name. Read-only on a file that embeds its
  script's text. (contributed by @teslatankx, #238)

### Changed

- **Linux uses the desktop's own file dialogs** (GH #220): when
  xdg-desktop-portal is running, Open, Save As and the folder and export
  pickers show the KDE or GNOME dialog instead of Qt's. Starting DEscape with
  an empty `QT_QPA_PLATFORMTHEME=` keeps Qt's. (contributed by @teslatankx,
  #233)
- **Pan only pans in Units mode** (GH #47): a left-drag scrolls the view,
  and Pan no longer selects or moves units; use Select and Move. The first
  Pan click on a unit says so in the status line.
- **Cliff drags follow the drag direction** (GH #44): a cliff piece's size
  is which way its face points, so a run drawn toward screen-right (east or
  south on the map) is front-facing and the same line drawn the other way is
  back-facing, each one continuous wall. Corners turn in or out to match,
  including the full-size corners a drag could not lay before.
- **A Cliff drag started on an existing cliff continues it** (GH #44): press
  on a cliff's end and drag on, and the run joins it as one wall. The old end
  piece is reshaped into a straight or a corner where one exists at its size
  (its frame only, in the same undo step as the run); where the join would
  need a different-size piece it is left alone and the status line says so.
- **The Cliff hover sits under the cursor** (GH #44): the ghost and a
  highlight of the piece's whole footprint are centred on the hovered tile,
  where the click places it, instead of hanging off to one side. The hover
  also accounts for cliffs already beside it, so it shows what the click
  will place.
- **Effect unit fields say whose unit they are** (GH #212): an effect's unit
  field reads "source player unit" in place of "object list unit id", and
  Replace Object's second unit reads "target player unit", on the form, in
  undo labels and in the status lines.
- **Wood (red) is the default theme** for a config that names none. Light
  stays in Settings > Appearance, and a config with the old `dark_mode` key
  keeps its light or dark look.
- **Place Unit and unit drags follow the game's placement rules** (GH #176,
  #177, #174): by default a click or a drag-move is refused on terrain the
  object can't stand on or on top of another object, and shore fish and
  docks need a beach beside them; the status line says why. A new **Free
  placement** checkbox lifts those rules and still snaps to the grid. The
  old Free placement checkbox is now **Off-grid** (Alt is still its one-off)
  and lifts only the grid snap. Both show under Place Unit and Move in
  Units mode. Wall runs, arrow nudges, Scatter and paste are not restricted.
- **`tools/release_render_diff.py` compares against the latest release**
  (now v0.9) instead of v0.6. `--attribute` names the tiles, terrains and
  objects under each difference, and the `--inject` controls are now one
  `no-<name>` per neutralized change (`--help` lists them);
  `no-placement-patch`, `no-exclusions` and `no-mask` are gone.
- **A multi-unit selection's Rotation note is a tooltip on the Rotation
  caption** (GH #198), not a paragraph under the Units inspector, as GH #147
  did for one unit.
- **The Units inspector's fields take the panel's extra width**, not their
  captions, so a long dropdown label such as Capture Flag's fits once the
  panel is a little wider than its minimum.
- **Faster top-down Flat draws and fills** (Isometric View off): with
  Terrain Blending on a Draw step repaints about three times faster, and a
  large Paint Can fill or its undo no longer stalls for seconds (a
  25,600-tile fill on a 480x480 map took 3.6 s and takes about 0.1 s zoomed
  in).
- **Trigger pane buttons are more compact**: Move Up/Down are now ▲ ▼
  beside Duplicate, next to the new ⇈ ⇊ Section Up/Down. New Section…,
  Rename Section… and Move to Section moved from their own row into the
  Sections menu, which is now always shown. Rename tag… and its Remove tag…
  moved into a new Tags menu beside it, as Rename Tag… and Remove Tag
  Everywhere, so two button rows sit under the trigger list instead of
  five. A disabled Tags entry's tooltip says what it needs.
- **Sloped view renders at coarser levels when zoomed out** (GH #180), as
  Elevation view already did: at fit zoom on a large map, stroke ends, undo
  and first paint are about twice as fast, and an elevation paste or its
  redo rebuilds the unit layers once instead of twice.
- **Large edits in Elevation and Sloped view are faster** (GH #180): a Trees
  or Eye candy Draw stroke past 1000 tree changes, and its undo and redo,
  repaint only the stroke's area, and an edit or undo past 20,000 tiles
  refreshes the map in place instead of rebuilding it.
- **Faster large Trees strokes and undos in Stepped** (GH #180): a Trees or
  Eye candy Draw stroke past 1000 tree changes, and its undo and redo,
  repaint only the rectangles around the changed trees while those cover
  under a quarter of the visible map, instead of every chunk they touch.
- **Faster terrain repaints with Terrain Blending on** (GH #180): in
  Elevation and Sloped view the stall after a large stroke or undo is up to
  a quarter shorter, and a large Flat-view edit repaints about twice as fast.

- **Save into the game's own scenario folder works**: the Proton
  `compatdata/` profile is no longer refused, and a save into the game
  profile (on Windows too) always writes `.bak`/`.orig`, whatever Settings
  > Saving says. A `mods/subscribed/` folder is refused instead, since the
  game's mod manager re-syncs it.
- **Units inspector shows the unit's portrait and stat icons** (GH #148):
  hit points, attack, armour and range as icon and value pairs, two to a
  row, as in the in-game editor, in a shorter header. Display Instructions
  previews show a building's own portrait.
- **A read-only Rotation explains itself in a tooltip** (GH #147) instead of
  a paragraph under the Units inspector.
- **Elevation View and the View > Layers toggles are remembered between
  launches** (GH #182): Terrain Textures, Farm Terrain Overlay, Small Trees
  and Hero Glow. Perf Trace still starts off; set `DESCAPE_PERF_TRACE=1` to
  have it on from startup.
- **Settings > Appearance scrolls**, so the Settings dialog fits on a 768 px
  tall screen.
- **Menu mnemonics no longer clash**: with the Edit menu open, O picks
  Rotate Selection and E picks Settings; with File open, V picks Recover
  from Autosave.
- **Duplicate keeps a contiguous selection together** (`a, b` gives
  `a, b, a (copy), b (copy)`) instead of interleaving copies with their
  sources. Its trigger links still point at the originals; use Copy + Paste
  to re-link a block.
- **Show Eye Candy now hides only passable decor** (grass, plants, stumps,
  barrels), and "Walls skip occupied tiles" treats obstacles as occupied, so
  a wall run leaves a gap at a rock. The gap is on the obstacle's own
  (anchor) tile only, so a run can still cross the rest of a large one.
- **AoE2ScenarioParser pin moved from 0.8.3 to 0.9.3.** Version 1.59 files now
  read through the library's own definitions, and the 1.59 condition field
  Allow In Fog is no longer shown in the trigger form (its value is kept).
- **Settings > Appearance's Dark mode checkbox is now a Theme selector**; an
  existing dark-mode setting carries over as the Dark theme.
- **View mode's info page is one scrollable table** with collapsible
  sections and Ctrl+C copy; trebuchets count as Military units, not
  Buildings.
- **Faster large undo in Stepped**: undoing a ~16k-tile Elevate or Set
  elevation edit repaints faster.
- **Faster brush outline in Sloped** (GH #180): the hover and drag outline
  rebuilds about 25x faster. Perf Trace drag lines name the brush size and
  shape, and a Trees stroke's end line splits `unit_plan` into its parts.
- **Elevation strokes are slightly faster on maps with many units**: each
  step no longer scans every unit to size its repaint.
- **Faster elevation edits that change the steepest slope in Sloped** (GH
  #180): an edit that steepens or flattens the map's steepest slope no longer
  redraws every unit sprite.
- **Faster large elevation undos in Sloped** (GH #180): undoing a stroke
  of up to a few thousand units' worth no longer rebuilds every unit.
- **Fewer hitches on the first zoom to the closest level**: blocker,
  revealer and invisible-object markers build in a few ms instead of ~40.
- **Buildings draw in their owner's architecture and starting age** (GH
  #48): town centres, walls and gates included; Gaia keeps today's art.
  Changing a player's civilization, architecture or starting age repaints
  their buildings at once, undo included.
- **A host's owner change takes its garrison along** (GH #115), from the
  Inspector's Owner field and the Convert brush.
- **Stepped contact shadows are back to the earlier line style** (GH #15)
  while the filled-shadow rework continues; the
  `tools/gen_contact_shadow_eyeball.py` A/B tool goes with it.
- **Triggers: the Copy buttons that copied in place are now called
  Duplicate**, and a new Copy button beside Paste puts the selected
  triggers on the clipboard, like Edit > Copy Triggers (GH #27, #28).
- **Triggers: Paste stays enabled whenever triggers are copied** (GH #3).
  When they can't be pasted here (copied from a different scenario
  version), pressing Paste or Ctrl+V says why in the status log and changes
  nothing.
- **Triggers: Description, Short Description, message and script boxes sit
  full width under their caption**, like Messages mode (GH #38).
- **Triggers: Remove tag no longer asks for confirmation**; one undo
  reverses it (GH #101).
- **Triggers: every tag in a name's leading run counts, not only the first**
  (GH #101). `[Old] [New] x` is listed under New in the tag dropdown, its
  count, the filter and Select Tag, and Rename tag / Remove tag change New in
  place. Remove Tag from Selection… on a selection carrying several tags
  asks which one.
- **Adding, removing and clearing rulers are undo steps** that never mark
  the scenario as modified (GH #108). A ruler drawn while there are undone
  scenario edits to redo is not added to Undo, so the redo is kept; the status
  log says so. A ruler-only change never triggers an autosave.
- **The Units inspector's group Rotation note says what a typed Rotation
  turns** and which units keep their value, and names the current Rotate
  keys that still step trees, scenery and gates (GH #71).
- **Disabled Objects… moved from the Edit menu to the Map menu.** A saved
  keybind for it carries over.
- **Triggers: New with Conditions or Effects highlighted collapses the other
  group in the add list** (GH #136).
- **Perf Trace times the elevation predictor** as its own `elev_predict`
  phase on paste, undo and redo, rather than leaving it in `untimed`.
- **Perf Trace names more of what an elevation edit did**: an
  `elev_splice_refused` line when an edit or undo falls back to a full
  rebuild, an `elev_headroom` line when a Sloped edit changes the steepest
  slope, and the unit behind a level warm's slowest step.
- **The left pane has a minimum width in every mode, and it grows with the
  app font** (GH #142). Units, Players, Diplomacy and Messages join Terrain,
  Triggers and Map Options, and View's info page gets one too, so its player
  stats no longer clip at 150% scaling.
- **Footprint outlines default to light gray (`#c8c8c8`) instead of pink**
  (GH #143). If you ever changed an overlay colour, press the Footprint
  outlines row's Default in Settings > Appearance to get it. The
  "Multi-tile buildings" scope is renamed "Multi-tile objects".
- **Flat: a multi-tile editor-only marker, such as a 1x3 or 3x1 invisible
  blocker, is one badge filling its whole footprint**, as in Stepped and
  Sloped. Single-tile markers look the same as before.
- **Messages mode: an undragged text box in a tall window stays six lines**
  instead of stretching (GH #139).
- **The autosave "wrote to the default folder" status line says why the
  chosen folder was passed over** (in `mods/subscribed/`, missing, not a
  folder, and so on). It is logged once per change, not after every
  autosave, and a saved folder refused at startup is reported on the first
  autosave after a restart.

- **Drags handle at most one mouse move per repaint, on every platform**
  (GH #78, GH #179), instead of queueing a stroke step for each one. This
  is meant to stop the multi-second drag freezes on native Wayland, so
  DEscape runs natively there again; confirmation on a real Wayland session
  is pending. On Linux, Settings > General has an "X11 compatibility on
  Wayland" box that runs DEscape under XWayland instead from the next
  launch; XWayland may look blurry under fractional scaling. A
  `QT_QPA_PLATFORM` you set yourself still wins over the box, unless it
  names a `wayland` plugin.
- **Crash reports hide your home folder and username in file paths**,
  written as `~` and `<user>`, including a hard crash's faulthandler log.
- **Perf Trace stall lines print `covered >= X`** when a stall outlasts the
  trace's recent-event buffer, instead of under-reporting.
- **Place Unit and Scatter put resources and trees on GAIA** (GH #206):
  gold, stone, berry bushes, fish and trees always go to GAIA, whatever the
  owner picker says, and the status line says so. Reassigning one to a player
  (Owner, Convert, Find > Reassign) still works but warns.
- **The Filters, View, Sources and Targets menus stay open while you tick
  options** (GH #205). Space toggles the highlighted option, Enter toggles
  and closes.
- **Paint Can on a region that already has the picked terrain clears that
  region's layered terrain** instead of doing nothing. It is one undo step
  and asks first above 2000 layered tiles.
- **Paste Region, and moving a pasted region, carry the copied layered
  terrain** instead of dropping it.
- **Status text follows the theme.** Settings' install path status and Mirror
  Map's "BLOCKED" summary were a fixed green `#4caf50` and red `#e05252`;
  they are now shaded to stay readable on every theme, so they read darker
  on Light and lighter on Dark than in v0.9.
- **The trigger list starts taller**: the trigger list and the
  conditions/effects pane below it now start as equal halves, so the list
  keeps the height the removed button rows freed. Dragging the divider works
  as before.
- **Units inspector arrows move a group instead of aligning it** (GH #154):
  with several units selected, the X, Y and Z arrows, Up/Down and the wheel
  shift every unit by one step and stop at the map edge. Typing a value
  still sets them all.
- **GAIA units draw their facing** (GH #217): GAIA soldiers, wildlife,
  relics and gunpowder kegs draw with their stored facing instead of all
  facing one way, so editing a GAIA unit's Rotation now shows, and Place
  Unit turns a GAIA unit's preview before placing it like any other owner's.
  Trees and other variant scenery draw as before. (contributed by
  @teslatankx, #218)

### Fixed

- **New Create Object Attack and Create Object Armor effects save
  correctly**: one added through New effect now starts at amount 1, class 0
  (like Change Object Attack/Armor) instead of writing a Triggers section
  that would not load back.
- **No stacked-unit badge for grass and other eye candy** (GH #193): a
  building or unit standing on grass, plants or rubble no longer shows a
  stack count. Rocks and other obstacles still do. (contributed by
  @teslatankx, #235)
- **No more "Wayland does not support QWindow::requestActivate()" lines**
  (GH #236): on a native Wayland session the terminal no longer fills with
  that warning each time a dialog opens. Every other Qt message still
  prints. (contributed by @teslatankx, #237)
- **Save As adds the file to File > Open Recent** (GH #215), so a new map is
  listed after its first save.
- **Settings > Keybinds no longer clips the Mouse Wheel dropdowns** on
  systems with short font names.
- **Mountains, ruins and other large scenery** select, outline and block on
  their real footprint.
- **Farms show their farm texture in top-down Flat** (GH #150): with Show
  sprites and Farm Terrain Overlay on, a placed farm paints its footprint as
  farm terrain with a 1px owner-colour outline, as in Stepped and Sloped,
  and a unit standing on it can be clicked.
- **Clicking a unit on a farm in Stepped** selects the unit even when the
  farm was placed later or the unit reaches onto the next farm tile, and a
  farm's hover outline follows its tiles on uneven ground. With Farm Terrain
  Overlay off, Stepped and Sloped pick a farm as the diamond they draw. A
  selected or hovered farm's outline redraws when Show sprites or Farm
  Terrain Overlay is toggled.
- **Clicking a shared tile picks the unit drawn on top** right after placing
  a unit, pasting into a garrison or garrisoning a unit for any player but
  the last, and stacks list in paint order.
- **Mirror Map gives diagonal walls the right shape** under West ↔ North,
  West ↔ South, 4-way rotational, 4-way reflective (map axes) and 8-way, in
  files that store wall shapes as whole numbers. They kept the old diagonal
  and did not join. Modes 1, 2, 5 and 7 are unchanged.
- **A selected building's range ring is centred on its footprint** (GH #200).
  A building stored half a tile off its usual grid position, such as a Town
  Center or Castle at `.5`, drew its ring half a tile away from its outline.
- **Conditions and effects are listed in the order the in-game editor shows
  them** (GH #213), the file's display order, not the order they are stored
  in. A trigger whose OR or AND row is stored last now shows it between the
  conditions it joins, as the game does. This affects files where an author
  reordered entries in the game editor. "condition N" and "effect N" in a
  status tooltip count the rows as listed.
- **Delete, Cut and Paste of conditions and effects no longer reorder the
  entries that remain** (GH #213). On a trigger with a reordered list,
  removing or pasting an entry could shuffle the others and Save wrote the
  result, which could move an OR/AND row to a different place. Copy and Cut
  now take entries in the order shown, and Paste lands below the clicked
  row as shown.
- **Big objects no longer lose their lower half to the ground in front of
  them** (GH #107): in Stepped and Sloped with sprites on, mountains, ruins
  and other art wider than its tile was cut along a staircase of tile edges.
  Sprites and unit marks now draw over nearer ground unless that ground
  stands higher than the object's base, so a raised step still hides what is
  behind it. Step shadows no longer darken an object standing behind the
  step. From source, the fast renderer rebuilds itself once on the next
  launch.
- **Ships draw their sails and their owner's colour, and Butterflies draw as
  butterflies** (GH #20): most sailing ships showed a bare hull, several
  with no player colour at all, and the three Butterflies doodads showed a
  coloured mark.
- **View stats no longer clips the Player selector's tribe names**: the
  selector sits on its own full-width row.
- **Buildings with an even size (House, Mill, Market, Town Center, Castle,
  ...) now land on the game's grid** (GH #206). Place Unit, single-unit Move
  and Scatter used to put them half a tile off it, so the game showed them
  shifted. Snapped placement now
  centres them on the cursor. Dragging a misplaced one once fixes it.
- **Cliff drags connect at corners** (GH #44): a drag picks each piece from
  how real maps join cliffs, so L turns, zig-zags and diagonal staircases
  draw one continuous wall instead of separate lumps. Which pieces a run
  uses follows the direction it was drawn in: the full-size rock face one
  way, the thin ridge the other.
- **Scenario version 1.41 files no longer misread their Map settings**:
  Point of View reads clean values and now appears on these files, as does
  Lock Co-op Alliances, and Collide & Correcting and Villager Force Drop no
  longer show garbage (their exact byte order awaits an in-game check).
- **Painting forest with Trees or Eye candy on no longer plants trees on
  cliffs** (GH #183). The terrain under a cliff is still painted.
- **Fish draw at their in-game size and show their bodies** (GH #178): deep
  fish outline, pick and occupy 2x2 tiles and the Whale 3x3, and fish that
  showed only a mark or a thin splash draw the fish itself.
- **Placing a gate on a wall run replaces the wall segments under it** and
  reshapes the walls beside it (GH #159). A wall a trigger refers to stays,
  as it would on Delete.
- **Resize Map deletes a building the new map edge would cut through**,
  instead of keeping it with part of its footprint off the map.
- **Find and Replace no longer refuses a host** only because an occupant it
  also refused was in the same batch.
- **`batch_api.resize_map` keeps pending map-option and message edits**
  instead of silently dropping them.
- **A collapsed trigger section copies, cuts and deletes whole** (GH #134),
  and Paste onto one lands after the section's end. A copied section stays a
  section (`--- X ---` copies as `--- X (copy) ---`), and a pasted block
  holding a header no longer splits the target section (GH #137). The Cut,
  Copy and Paste tooltips say so.
- **Stepped and Sloped terrain textures continue across tile edges** instead
  of each tile showing its own separately rotated patch, and match Flat's
  texture orientation.
- **Feudal, Castle and Imperial Age town centres** no longer mix a later-age
  back piece with Dark Age front pieces.
- **Saving refuses a map whose tile list is longer than its terrain
  block**, instead of silently writing terrain over the Units section.
- **New trigger conditions and effects on 1.54 files with trigger version
  4.1 save correctly.** They used to leave a Triggers section that no longer
  parsed.
- **Range rings use a building's real reach**, so Poenari Castle (range 0 in
  the game's panel, reach 8) now draws its ring (GH #111).
- **Sloped: clicking a unit standing on a farm picks the unit**, not the farm,
  whatever order they were placed in.
- **Disabled Objects: Return on an Available or Disabled row moves it
  without closing the dialog.** Return in the filter box still presses OK.
- **Triggers: New Section and other list rebuilds no longer re-open
  collapsed sections** (GH #135).
- **Triggers: a tag created by renaming a trigger appears in the tag
  dropdown at once**, not only after leaving the mode (GH #101).
- **1x3 and 3x1 blockers cover their full three tiles** (GH #121): the
  editor marker in Stepped and Sloped, picking, footprint outlines and
  stacked-unit detection use the real footprint, not the centre tile.
- **Triggers: renaming a tag on a mixed `[ ]`/`( )` tag chain names the
  bracket the new name actually breaks.**
- **Saving refuses a path that reaches a `mods/subscribed/` folder through
  a symlink.** A linked file there used to be silently replaced by a real
  file; it is now refused. A sidecar autosave for such a file goes to the
  default folder, and the tools that write a scenario file (`strip_units`,
  `gen_blank_maps` and the fixture generators) refuse such a path too.
- **Unload with Show Garrisoned off keeps click priority on a shared tile in
  paint order.**
- **A symlink loop no longer breaks Save or autosave.** Saving to a path
  that cannot be resolved is refused with a "cannot be resolved" message
  instead of an internal error. A looped autosave folder is refused with the
  same reason and autosaves go to the default folder, as does the sidecar
  autosave of a file opened through a looped folder. This also holds when
  running from source on Python 3.13 or newer, and for Find's CSV export and
  theme export.
- **Triggers: the property form is sized to its fields on entering
  Triggers mode**, instead of starting squeezed until something re-fit it.
- **Triggers mode: selecting several conditions/effects highlights all of
  them**, and selecting several triggers draws all their areas and
  locations, up to 300 shapes (GH #168).
- **File > New Map** now creates a version 1.59 scenario (it was 1.58), so
  Capture Flag and the other 1.59-only fields work in a new map. Opening one
  needs the September 2026 game update or newer. Triggers copied from a 1.58
  scenario no longer paste into a new map (ones from a 1.59 scenario now
  do). Maps made earlier stay 1.58 until re-saved in the game.

## [0.9] - 2026-10-01

### Added

- **Opens scenario version 1.59 (Sept 2026 game update).** Terrain, units and
  triggers read, edit and save as usual. Known limit: each unit's capture
  setting and the Object Visible Multiplayer condition's "allow in fog" are
  kept through edits, copies and saves, but not shown or editable yet.
- **Help > Perf Trace covers one-shot edits, level builds and stalls.** Place,
  Move, Nudge, Undo, Paste, Fill, zoom and style switches get `perf op` lines
  (a held key's repeats merge into one), zoom-level builds and preload ticks
  say where they ran, and any freeze over 150 ms gets a `perf stall` line.
- **Perf Trace names garbage collection and splits more of the wait.** A full
  collection shows as `gc gen2` on the line it landed in; the load's first
  paint, mode switches and the slowest zoom-level warm tick now show their parts.
- **Perf Trace says how much of a stall it traced.** Each `perf stall` line ends
  with the traced share of the freeze and its three biggest parts, drag lines
  show wall time and the untimed rest, and a stroke's press, snapshot and
  release plus work deferred between events are now traced.
- **`tools/release_render_diff.py`: pixel-diff the map render against a
  release** (GH #87). Renders each scenario at `v0.6` and at this checkout in
  every view, sprites off and on, and fails on any pixel that differs outside
  the changes made on purpose since. `--frames-dir` writes side-by-side crops
  of those; `--inject` runs a control that must fail.
- **Filters > Show Buildings** (GH #120). Hides every building except walls
  and gates, whoever owns it; combine it with the Player checks to hide one
  player's buildings. Trebuchets and other packable siege stay visible, and a
  hidden building can't be selected.
- **Ruler measurements stay on the map** (GH #108, GH #109). You can keep
  several at once. Right-click a ruler's endpoint to remove it, or press
  Clear rulers on the Tool Options row. Rulers survive tool, mode and
  Elevation View switches; opening another scenario or closing the file
  clears them.
- **Stacked-unit badge position and background colour settings** (GH #100).
  Settings > Appearance places the count badge bottom-right, bottom-left,
  top-right, top-left, or above the tile as before. The new default is
  bottom-right, inside the tile against its lower-right edge. The badge
  background colour is its own entry in the colour list.
- **Players mode sets each player's AI Personality** (GH #126): Standard,
  None, or any AI from the game's ai folder, your profile or enabled mods. A
  custom AI's script and the files it loads are stored in the scenario the
  way the in-game editor stores them, and switching away removes files
  nothing uses any more. The read-only "Player type" row is now "AI type"
  (Custom/Standard/None) and follows the pick.
- **Every player selector shows the tribe name**, e.g. "P8 - Horde Army"
  (GH #130): Units Owner and the inspector, Scatter, Players, Diplomacy,
  trigger Source/Target Player, View stats, Disabled Objects, Convert
  Sources and Filters. Combo boxes also show the colour swatch, and all of
  them follow tribe name and colour edits and their undo.
- **Aqueducts place like walls** (GH #110): Place Unit drags a run, a click
  joins an existing one, and neighbours reshape. Aqueducts and walls now
  connect to each other. Cycle Variant no longer applies to Aqueducts, since
  their shape comes from their neighbours.
- **Place Unit previews the picked object under the cursor** (GH #128): a
  translucent copy, in the picked owner's colour, exactly where a click will
  place it. Flat shows a coloured mark. Walls keep their drag preview.

### Changed

- **Paste Region and undoing it are faster in Stepped and Sloped.** A paste
  no longer rebuilds every unit's tile index, nor does its undo or redo
  when the paste changed heights or held under about 1000 units, and an undo of
  a paste with height changes builds the visible level once instead of twice.
- **Maps open faster: the first paint loads terrain textures once per file, on
  background threads while the view builds** (old-allies first paint 1395 ->
  450 ms). Help > Perf Trace names the texture loads and waits on its load, op
  and view lines.
- **Place Unit and Move no longer rebuild the hidden Footprint Outlines path
  on every edit** (about 30 ms faster in Stepped, 110 ms in Sloped on large
  maps with outlines off).
- **Switching back to Units mode is faster.** Re-entering it with no unit edit
  in between, or any entry with Footprint Outlines on, takes about 5 ms
  instead of 30-60 ms on large maps.
- **Fewer hitches while zoom levels preload.** Python's full garbage
  collection now waits until preloading goes idle instead of landing inside a
  preload step, including right after a paste or an elevation stroke.
- **Startup is about 4 s faster and the first unit selection after loading no
  longer stalls.** Catalog names were re-reading config.yaml once per row.
- **Startup is another ~0.25 s faster.** The Cliff tool's piece list read
  config.yaml once per piece; the Disabled Objects dialog now reads it at most
  once per list too.
- **Copy Region is several times faster and Paste Region no longer rebuilds
  the visible level twice.** The copy thumbnail reuses the terrain textures
  already loaded, and a paste with units rebuilds the view once and places its
  units faster.
- **Drawing terrain with Trees or Eye candy on, undoing it, and moving a group
  of units no longer rebuild every unit layer** when an edited tile is shared
  with another unit, so releasing a stroke takes about a third as long.
- **Zooming in pauses far less on the first visit to a level** with unit
  sprites on: scaling and tinting unit art is several times cheaper, and the
  zoom levels warmed in the background now follow the level in view.
- **Less of a hitch after releasing a large Elevate or Set Elevation stroke.**
  Zoom levels not on screen now catch up on the edit in idle-time steps
  instead of one ~60 ms pause, and that idle-time work waits while a mouse
  button is held. Each idle-time step now stays within about 12 ms plus one
  small piece of work, instead of pausing 20-30 ms while a zoom level is put
  together.
- **The first save after editing units no longer pauses on large maps.**
- **Zoomed-out first paint with unit sprites on is about a third faster** on
  large maps, Flat included. Unit art is tinted to player colour after it is
  scaled down, and sprite frames decode only the layers and area actually
  drawn.
- **Paint and Elevate drags no longer hitch on a one-off memory cleanup.**
  Python's garbage collector is held off while the mouse is down, so its
  full sweep of the loaded map can't land in the middle of a stroke.
- **Fast Convert and Cliff drags no longer skip tiles.** A quick Convert drag
  converts every unit under the line, and a quick Cliff drag lays the same
  chain as a slow one instead of cutting diagonally across the corner.
- **Convert drags over walls, gates and shared tiles no longer hitch.** Those
  units are recoloured in place instead of every unit's art being rebuilt,
  now in Flat view too, and Stepped/Sloped repaint only around them.
- **Elevate no longer stalls next to stacked units or decorated buildings.**
  Units sharing a tile now update in place in Stepped and Sloped. A step that
  still can't (a very large edit) rebuilds only the zoom level on screen, and
  the other visited levels catch up in idle time, so zooming out stays smooth.
- **Elevate drags over units in Stepped view are about three times as fast.**
  Each step now updates only the buildings it moved, instead of re-indexing
  every building on the map, and the zoom levels kept ready off screen catch
  up once after the stroke. Sloped view and Convert drags get a smaller speedup.
- **No more random short pauses while editing a large map.** An opened map's
  data is set aside from Python's garbage collector, at the cost of a
  one-time pause of about 0.1 s at the end of each open.
- **Elevate and Set Elevation no longer redraw the map in Flat view**, where
  elevation isn't drawn.
- **Large scenarios open faster and File > New Map is near-instant.** Terrain
  is read straight from the file instead of tile by tile. New Map's log line
  now also shows the time spent generating the blank map.
- **Unit-heavy scenarios open much faster, and the first unit edit starts
  sooner.** Units are read straight from the file too.
- **Faster first open of unit-heavy maps, and faster first zoom into each
  level or switch to Sloped.** Sprite files are no longer re-read and
  re-parsed for every sprite frame, and their index holds far less memory.
  Decoded frames are now shared across zoom levels (up to 128 MB), so on the
  largest maps a first zoom into a new level takes under half as long.
- **Faster first paint of unit-heavy maps.** Each sprite file is now read
  once per level build and decoded by the compiled renderer. From source,
  the fast renderer rebuilds itself once on the next launch.
- **Game data refreshed for the Sept 2026 game update.** Jarls draw their
  sprite again and unit stats match the patch. The update's new objects and
  terrains draw correctly in a scenario that already has them, but DEscape
  can't place them yet and names them `UNKNOWN_<id>`. Flares now count as
  invisible objects, so Filters > Show Invisible Objects hides them.
- **Faster Stepped and Sloped rendering: the renderer's map drawing is now
  compiled.** Panning and painting are 2-3x faster, and 5-6x faster zoomed
  out. The downloads include it. From source, the launcher builds it on first launch
  when a C compiler is present, and otherwise runs the slower built-in
  renderer; see README "Faster renderer (optional C compiler)".
- **The map just off-screen is ready sooner when you pan.** While the view
  sits idle, DEscape draws the surrounding map chunks ahead of time, each
  pause at most about 8 ms, and with the compiled renderer much of that
  drawing now runs on background threads. Idle time after opening also
  prepares each zoom level's units ahead of time, so panning zoomed out
  pauses less. Help > Perf Trace reports it on its `perf view` lines as
  `warm:`, with the longest pause, the slowest chunk and the background time.
  Zoomed all the way out, each chunk now takes about half as long to prepare.
- **Elevate and Set Elevation no longer lag with sprites on.** An elevation
  edit now updates only the units on the changed tiles instead of rebuilding
  every unit's sprite and footprint.
- **Draw with Trees/Eye candy on is quicker at release.** The stroke is no
  longer repainted a second time when you let go (20-250 ms per drag), and
  Perf Trace shows the release's own phases on a separate `end:` line.
- **Trees/Eye candy edits repaint about twice as fast in Stepped and Sloped
  on dense maps.** Covers Draw strokes, their undo/redo, and undoing a
  Paint Can fill: unchanged units' sprites are reused instead of re-resolved,
  and only the edited area is repainted.
- **Editing units while a trigger is selected no longer lags on large maps.**
  Move, nudge, Place, Delete, Rotate and Convert update the trigger reference
  index for just the edited units instead of rebuilding it for the whole map.
- **Unit edits in Stepped and Sloped repaint less.** Draw's stroke end, Place,
  Move, Delete, Rotate, Convert and their undo/redo repaint only the edited
  units' real sprite extent on the zoom level on screen, not a worst-case pad.
- **Draw, Elevate and Set Elevation strokes do less work per mouse move.**
  Each step now checks only the tiles it wrote instead of scanning the whole
  map, which saves about 3 ms per step (a small-brush Stepped Draw step goes
  from about 4 ms to under 1 ms). Perf Trace calls this phase `stroke_dirty`
  now, not `stroke_scan`.
- **Rotate now steps trees and scenery through their graphic variants**
  (GH #123). The Rotate buttons and keys (`,` `.` `<` `>`, Edit > Rotate
  Selection) and the Units inspector's Rotation field change a tree's or
  scenery object's variant; the quarter-turn keys jump about a quarter of
  its variants. Walls, cliffs, gates and single-frame objects are still
  skipped.
- **Map Options' "Block humanity team change" is now "Lock co-op alliances"**
  (GH #43), the name the game's editor shows today.

### Fixed

- **Pick from map no longer offers a unit that was removed by an edit made
  outside Units mode.**
- **Rolling the mouse wheel steadily zooms all the way in or out.** A
  continuous roll used to stop at the next zoom level and ignore the wheel
  until you paused. The last notch now also lands exactly on the 6400% / 50%
  limit instead of one step short of it.
- **Zooming right after a pan no longer jumps the view to a map corner**
  (GH #146). It happened when the mouse wasn't moved between a middle-drag
  pan, or a pan pushed against the scroll limit, and the next wheel notch.
- **Units mode's marquee in isometric views selects the units standing inside
  the box** (GH #114). In Stepped, Sloped and Flat + Isometric View it used to
  grab a tall diamond of tiles, so a thin strip below a base picked up
  buildings far above it. Flat with Isometric View off is unchanged.
- **Players mode's Point of View spinboxes stop at the map edge** (GH #117).
  -1 still means unset, and a view already stored off the map shows as stored
  and stays editable.
- **The Disabled Objects dialog's player colour swatches now draw**
  (GH #130).
- **The Units inspector keeps X and Y on the map and Z within 0 to 15**
  (GH #118). A unit already stored off the map still shows its stored value
  and stays editable.
- **Edit > Undo and Redo work from the menu while typing in a multi-line
  box** (GH #38): trigger messages and descriptions, XS script bodies and the
  six Messages boxes. They act on the box's own typing, and leaving the box
  still records one undoable edit.
- **Help > Perf Trace now reports panning and zooming** on their own
  `perf view` lines. Before, those repaints and any hover time were folded
  into the next drag's line, overstating it, and Convert and Cliff strokes
  were never reported.
- **Turning off Settings > Preload zoom levels stops all preloading at
  once**, including the preload started when a file opens. Changing a unit
  filter also drops preloading done for the old filter.
- **A tile that an Elevate stroke raises and then lowers back to where it
  started now repaints.** Before, it could keep showing the in-between height
  until the next repaint of that area.
- **`tools/gen_iso_reference_pngs.py` no longer crashes when `--out-dir` is
  outside the repo.** It wrote the PNGs, then failed printing their paths.
- **Mirror Map with Units no longer refuses because of a building placed half
  a tile off the grid** (often a Mill, Castle or Siege Workshop), which blocked
  every mirror sourced from the slice holding it. Rotate ownership also counts
  slices from the chosen source slice: mirroring from any slice but the first
  used to keep or skip owners.

## [0.8] - 2026-09-23

### Added

- **File > Recover from Autosave can be given a keyboard shortcut** in
  Settings > Keybinds > File. Ships unbound.
- **Copy and paste multiple triggers** (GH #27, #28). The trigger list is
  multi-select (Ctrl/Shift-click); Copy, Delete and Move Up/Down act on the
  whole selection as one undo step. Edit > Copy Triggers / Paste Triggers
  (Ctrl+C / Ctrl+V in Triggers mode) and a Paste button paste the block below
  the current trigger, with links inside the block pointing at the pasted
  copies. A right-click menu offers Select Section and Select Tag.
- **Wall Rectangle tool** in Units mode: drag to place an outline ring of the
  wall picked in the Units catalog, one undo step per drag. Shift makes a
  square.
- **Tooltips on every Map Options and Diplomacy row** and on the Elevation
  View combo; Block humanity team change's tooltip says it locks co-op
  alliances (GH #43, #55).
- **`tools/ci_parity.sh [tag]`**: a CI-equivalent local run (release-tag
  check, then the default test tier with the Workshop corpus, DE install and
  `examples/` hidden) to run before every tag.
- **Trigger tags and sections are editable.** Rename tag… renames a leading
  `[tag]` on every trigger carrying it (merging into an existing tag after a
  confirm), and Remove tag… strips it. New Section…, Rename Section… and Move
  to Section work on `--- Section ---` dividers, and a new header copies the
  divider style the scenario already uses. Each action is one undo step.
- **A Sections menu in Triggers mode** offers Collapse All, Expand All and a
  jump to any section. Collapsed sections stay collapsed across edits, and a
  filter opens sections that hold a match.
- **The unit inspector edits a multi-unit selection** (GH #71): Owner, X, Y, Z
  and Rotation show the shared value or "(mixed)", and a typed value applies
  to every selected unit in one undo step. Rotation skips trees, walls, gates
  and scenery.
- **Drag a multi-unit selection to move the whole group** (GH #75), with a
  preview of every unit, stopping at the map edge with its shape intact. New
  Edit > Select Whole Stack (Ctrl+K) selects everything stacked with a
  selected unit.
- **Filters > Show Invisible Objects** hides Invisible Objects, Map Revealers
  and Blockers (GH #53). With sprites on, they now draw as owner-coloured
  editor-only markers instead of a plain box; revealers use the game's eye
  icon.
- **Hero units draw with a thin gold outline**, like the game's hero glow, in
  Stepped and Sloped (GH #39). Toggle it with View > Layers > Hero Glow.
- **Mirror Map gains 3-way rotational, 6-way rotational and 6-way reflective
  modes** for 3- and 6-player layouts. Corner tiles with no in-map source are
  left untouched and counted, and Elevation starts unticked for these modes.
- **Create Objects tool** in Triggers mode (GH #59): pick a Create Object
  effect, then click the map to add one copy of it per tile under the brush,
  one undo step per click. Tiles already holding that object are skipped.
- **DE 1.21 scenarios open natively** (older Steam Workshop coop mods):
  terrain, elevation and units load, render and save. Header editing and
  Players mode stay read-only, and their triggers can't be read yet.
- **Garrison editing in the unit inspector** (GH #42): a Garrison block lists
  a host's occupants, with Add restricted to what the game admits, and Delete.
  Garrisoned units are hidden by default behind a Filters toggle, and a moved
  or deleted host carries them. Map Analysis flags units garrisoned in a host
  that isn't on the map.
- **Range ring around a selected building** (GH #49): View > Show Range Rings
  draws its attack range, measured from the footprint edge. Off by default;
  the colour lives in Settings > Appearance.
- **Edit > Scatter Units in Region…**: fill a Select-tool region with
  randomized copies of the Units panel's object, restricted by water or
  terrain and sized by count or density, with seed, jitter and spacing, as one
  undo step.
- **Edit > History…** (GH #30): a window listing every recorded edit, current
  in bold and undone entries greyed. Double-click an entry to undo or redo the
  whole span in one step.
- **Multi-select conditions and effects** in Triggers mode (GH #60):
  Ctrl/Shift-click several entries of one trigger and edit them as a group.
  Shared fields show their value, differing ones read "(differs)" and are only
  written once changed. Copy and Delete act on the whole selection as one undo
  step, and right-click > Select Same Type selects every entry of that type.
- **Point of View buttons and player camera markers** (GH #22): Set View, Go to
  View and Reset View in Players mode, and View > Show Player Cameras marks each
  player's starting camera in their colour. Hidden on DE 1.41 files.
- **Paste triggers into another scenario** of the same version (GH #3). Links
  to uncopied triggers and placed-object references are cleared, as the
  in-game copy does, and named variables carry their names. The status log
  says what was cleared.
- **Select All / Deselect in Triggers mode**: Ctrl+A selects every visible
  trigger, collapsed sections included, and Ctrl+Shift+A clears the selection.
- **Map Analysis marks each located finding on the map** while its results
  dialog is open, with a severity glyph (`!!`, `!`, `i`, plus `xN` for shared
  tiles). The selected row's marker gets a ring; the colour is in Settings >
  Appearance.
- **The selected trigger is drawn on the map** (GH #41): its areas are outlined
  and tinted, following the ground in Stepped and Sloped, its locations are
  marked, and an entry with both (Patrol, Attack Move and the like) gets a line
  labelled with the Ruler's distance. The selected condition or effect is drawn
  strongest. View > Show Trigger Overlay (on by default); colours in Settings >
  Appearance.
- **Trigger fields that name a placed unit show which unit it is**, with its
  name, player and tile (or that the id is not on the map), and a **Pick**
  button sets the field by clicking a unit on the map; for a unit list, click
  to add or remove, then Esc. With the trigger overlay on, referenced units are
  outlined, and a run line goes from an entry's units to its location object.

### Changed

- **Linux builds run on older distros**: they are now built on AlmaLinux 8 and
  target glibc 2.28 (Ubuntu 20.04, Debian 10, RHEL 8 or later), down from
  v0.7's 2.35.
- **Wall Run is folded into Place Unit** (GH #98): pick a wall in the Units
  catalog and drag to place a run. A single wall click gets its real shape
  and reshapes its neighbours, and GAIA walls are allowed. The saved Wall Run
  keybind is dropped.
- **Placed Pastures draw like the game's** (GH #66): the tent in the middle, a
  post on each corner and broken fences along every side. Each pasture keeps
  its own mix of post and fence shapes across save and reload.
- **The selection highlight takes each owner's player colour** over a dark
  under-stroke, with View > Colour Selection by Owner (on by default). GAIA
  and the marquee keep the configured Selection colour.
- **Show Eye Candy no longer hides Blockers**; they belong to Show Invisible
  Objects now (GH #53).
- **Messages boxes behave like the trigger text fields**: Tab now moves to the
  next box and saves the edit, and opening a right-click menu or switching
  windows no longer saves it early.
- **Deleting a multi-unit selection no longer stalls on large maps**: a
  1000-unit delete on an 11k-unit map drops from ~640ms to ~7ms of model work.
- **The unit inspector's Rotation is a whole facing number** (GH #61), 0 to one
  less than the unit's direction count, wrapping on the scroll wheel with the
  stored radians in its tooltip. Mixed-count groups edit on the finest grid.
- **View mode shows a per-player breakdown** behind a player drop-down (GH #5):
  placements, units, buildings, trees, eye candy and triggers naming that
  player, replacing the old per-player unit list. Tools > Map Analysis now
  refreshes it instead of leaving it stale.
- **A scenario version DEscape cannot read now names the version and the
  cause** in place of the parsing library's raw error.
- **The terrain picker lives in Terrain mode's sidebar** (GH #56), always
  visible, with grouped swatches, a filter, a preview and a one-line hover
  readout. The toolbar's Terrain type drop-down and "…" browse window are gone,
  and map statistics show in View mode only.
- **Elevation edits repaint a smaller region**, sized to how far the terrain
  shading actually reaches: about 45% less height per single-tile edit at
  default settings.
- **The Convert brush, and Move/Place/Delete of units in Flat, update the map
  faster**: only the edited units are redrawn instead of every unit on the
  map. A 20-unit Convert on a large map drops from about 220-990ms to 10-100ms.

### Fixed

- **Fast brush drags no longer leave gaps.** Draw, Elevate and Set Elevation
  fill in every tile the cursor crossed between mouse moves, so a quick drag
  paints a continuous stroke instead of a dotted one, most visibly at small
  brush sizes.
- **The unit list of nine trigger effects is a list editor again** (Task
  Object, Build Object, Change Object Caption and six more). It showed as a
  number box reading "(unset)" even when units were stored, and an edit there
  would have replaced the list with one number.
- **View > Grid no longer draws over buildings and units.** With Follow
  Terrain Elevation on (the default), and always in Flat, the grid is now part
  of the map image, drawn under unit sprites, and nearer raised ground hides
  the lines behind it. Grid thickness now scales with zoom, like the terrain.
  Follow Terrain Elevation off still draws the flat ground-level grid on top.
- **Palisade, Fortified Palisade and Sea Wall banners stand on top of their
  tower** instead of hanging across the middle of the wall (GH #51).
- **The Map Options and Triggers panels widen with the app font**, so at 150%
  display scaling the status line no longer crowds out the form and trigger
  fields no longer overflow into a horizontal scrollbar.
- **Switching a Modify Attribute effect to or from Armor/Attack no longer
  crashes the next save**, and neither does retyping onto one of those
  effects. On a float attribute (e.g. Work Rate) Quantity Float is editable.
- **Moving or renaming triggers in a sectioned list, or switching Display/File
  order, no longer drops an unsaved Execution order change** from the position
  header and status line.
- **Footprint Outlines update right away when Show sprites is toggled in
  Sloped**, so draped farm outlines follow the switch.
- **Mirror Map turns units with a real facing** (soldiers, villagers, siege,
  ships) to the mirrored direction instead of keeping the original's. Trees,
  rocks and other variant-indexed objects are still copied as they are.
- **A terrain edit that fails partway no longer makes every later edit fail**
  (for example Draw on a non-square map). What it had already painted is kept
  as one undo step.

## [0.7] - 2026-09-20

### Added

- **View > Layers > Small Trees.** Draws tree sprites at 60% size so the
  tiles behind and beside a tree stay readable, without hiding the forest the
  way Filters > Show Trees does. Session-only, default off, Stepped and Sloped
  only; the tree still stands on the same tile and is still picked by its whole
  footprint. Rebindable in Settings > Keybinds; ships unbound.
- **Disable buildings, units and technologies per player.** A Disabled
  Objects dialog off Players mode, matching the in-game editor's own
  control: a player selector, Buildings / Units / Techs tabs, and a
  two-pane mover each. One OK is one undo step. Rebindable in Settings >
  Keybinds; ships unbound. A scenario that already carries disable lists
  now shows them instead of passing them through unseen, and a file that
  is only browsed still saves byte-identically.
- **Change an existing condition or effect's type.** A Type… button in the
  trigger panel's condition/effect row retypes the selected entry in place,
  keeping its position and every field the new type shares; anything that did
  not carry over is named in the status log, and the whole change is one undo
  step.
- **A Wall Run tool, Units mode.** Drag to place a whole run of walls in one
  undo record, for any of the eight wall families. The run is 45-degree
  aligned like the game's own: an off-angle drag bends once, into one
  diagonal segment and one axis-aligned one, and Shift constrains it to a
  single straight segment. Each piece's shape is derived from its
  neighbours, and walls the run meets are reshaped to match in the same undo
  record. Rebindable in Settings > Keybinds; ships unbound.
- **Filters > Show Walls and Show Eye Candy.** Two per-session toggles that
  hide walls and gates, or decorative objects (grass, rocks, flowers, stumps,
  barrels), from the map render and from picking alike. Resources, cliffs and
  trees are unaffected - gold, stone and berry bushes stay visible. Both are
  rebindable in Settings > Keybinds.
- **A UI font family and size, Settings > Appearance.** App chrome only -
  menus, dialogs, panels and the status log - applied live and remembered
  across restarts, with a Reset button for the platform default. The map
  view's own overlay text (the Ruler readout, distance-tick numbers,
  stacked-unit badges) keeps its own fixed sizes and no longer picks up the
  chrome font's family.
- **View > Layers.** Two per-session toggles for what the map draws at all:
  Terrain Textures (flat per-terrain colour instead of the real terrain
  textures) and Farm Terrain Overlay (Stepped and Sloped, with sprites on -
  turning it off draws farms as ordinary coloured marks rather than their own
  crop terrain). Both are rebindable in Settings > Keybinds.
- **Smooth, rebindable arrow-key panning.** Holding Pan Up/Down/Left/Right
  (Settings > Keybinds, defaulting to the arrow keys) now scrolls the map
  continuously instead of one step per keypress, at a speed set by the new Pan
  speed slider on Settings > Appearance. In Units mode an arrow still nudges the
  selection; with nothing selected it pans.
- **`tools/gen_review_pack.py`: review packs for an agent to judge a render.**
  Writes framed captures plus a checklist fixed before the images exist, for a
  blind agent to review, with injected-defect runs that show whether the
  reviewer can actually see a defect. See `tools/REVIEW_PACK.md`.

- **A move preview while you drag a unit.** Dragging a unit now shows a
  translucent copy of it following the cursor - its real sprite where sprites
  are on, its coloured mark otherwise - snapped to the destination tile and
  sitting at that tile's elevation. Escape cancels a drag. The original stays
  drawn at its source tile until you release.

- **Clipboard history.** Copy Region now keeps the last 10 copies instead of
  one. Edit > Clipboard History opens a list with a terrain thumbnail for each,
  where you can pick which one Paste Region uses, rename entries, or clear
  them. Session-only, so nothing is written to disk.

- **Move a pasted region.** After pasting, drag from inside the selection to
  re-place it somewhere else. The whole paste-plus-moves gesture collapses to a
  single undo step.

- **Terrain Mode: Draw Line and Draw Rectangle.** Drag out a straight line or
  a rectangle of terrain instead of freehanding it; nothing is painted until
  you release, so dragging back over your own path leaves no residue. Hold
  Shift to snap a line to one of 16 directions, or to square a rectangle.
  Rectangles paint filled or outlined, and an outline thickens with the brush.

- **A visual terrain browser**, on the "…" button beside the Terrain type
  combo: pick terrain by sight from category-grouped swatches of the real
  texture, with a filter and a box for the unused/moddable terrains. Falls
  back to flat colour swatches with no AoE2DE install configured.

- **Draw's new "Auto beach" option** paints a beach shoreline around water as
  you lay it down, one to three tiles wide. Which beach comes from the game's
  own terrain table rather than from terrain names, so ice gets an ice beach,
  and existing water, shallows and the non-navigable beaches are left alone.

- **View > Grid** draws a line on every tile boundary, every fourth one
  stronger, with blend and thickness sliders in Settings > Appearance. Blend
  is a smooth slider that leaves the lines invisible in the middle, darkens
  the terrain under them towards black to the left and whitens it to the
  right, like the in-game grid. Its
  **Follow Terrain Elevation** half (on by default) drapes the grid onto raised
  ground in Stepped and Sloped instead of leaving it on the flat ground plane.

- **View > Footprint Outlines** outlines the tiles each unit occupies, so
  buildings sharing an edge read apart and a footprint stays visible under
  sprite art. Scoped to multi-tile buildings, all buildings or all units, in a
  colour you can change in Settings > Appearance.

- **The distance-tick ruler labels each edge with the axis it measures**, X or
  Y, drawn outboard of the tile numbers.

- **The Ruler's two measuring-point tiles now glow**, pulsing in the ruler's
  own colour, instead of sitting as static outlines.

- **Edit > Cycle Variant** changes the graphic variant of selected trees,
  plants, rocks and scenery, which is what their `rotation` field really
  stores: Previous (`;`), Next (`'`) and Random (`-`), the whole selection in
  one undo step. Walls, cliffs and gates are skipped, since the game derives
  their shape from their neighbours.
- **Mirror Map can mirror units**, not just terrain and elevation: tick Units
  and every other slice's units are rewritten from the source slice in the
  same undo step. Optionally the copies change owner, one player per slice
  along the scenario's own defined-player list. A wall's run direction swaps
  with the axis, and a gate becomes the orientation it is mirrored into.
  Buildings whose footprint straddles the symmetry axis are reported and the
  mirror is refused rather than half-applied.
- **Map Options: Custom victory settings.** Conquest, Exploration, Relics and
  the Any one / All switch are now editable in the Global Victory group,
  greyed (still showing the stored values) unless Victory condition is Custom.
- **The info panel shows a scenario's XS attachment**: the attached script
  file name and the size of any embedded script, both read-only. See
  `docs/XS_SCRIPTING.md`.
- **Script Call XS opens in a multi-line editor.** A Script Call effect's
  `message` or condition's `xs_function` now shows its script as lines in a
  monospace box, where the old one-line field displayed every line break as a
  space.
- **`tools/census_xs_usage.py`**: counts Script Call XS and file-level XS
  attachments across a folder of scenarios, read-only.
- **`tools/census_player_ai.py`**: censuses each player's AI mode byte against
  its AI script name and embedded script length across a folder of scenarios,
  read-only.
- **Stacked units are marked and reachable.** In Units mode a count badge
  sits over every spot where a unit is hidden under another, and clicking
  that spot again selects the next unit down. View > Show Stacked-Unit
  Badges turns the badges off.
- **Triggers: a position column** shows each trigger's place in display
  order, headed "Exec #" when that is the execution order and "Display #"
  when it isn't (legacy ID order, or not stored in the file).
- **Tools > Map Analysis** runs a read-only check pass over the open map
  (elevation seams, off-map units, broken trigger and unit references, empty
  players, units stranded on small land areas, missing instructions). Each
  check reports clean, findings or unavailable; double-click a finding to jump
  to it.
- **`descape/scatter.py`** places units at random, reproducible positions
  across a tile set for batch scripts, with a runnable
  `batch_scripts/scatter_fish_in_water.py` example.
- **`tools/gen_contact_shadow_eyeball.py`** renders A/B sheets of Stepped
  contact-shadow settings, with connectivity and coverage numbers per cell.
- **Place Unit's Free placement checkbox** drops a unit exactly under the
  cursor instead of at the centre of the tile it fell in, in all three render
  styles; hold Alt for a one-off free placement without changing the setting.
- **Autosave**, on by default, writes a recovery snapshot every few minutes to
  its own rotating slot: never the file you have open, and it never clears the
  unsaved-changes marker. File > Recover from Autosave… lists the slots and
  opens one as a new untitled document. Settings > Saving holds the interval,
  how many to keep, whether they go beside `config.yaml` or beside the
  scenario, and a switch for the `.bak`/`.orig` pair a real save writes.

### Fixed

- **Map Options group boxes no longer clip their last rows at larger UI font
  sizes.** A group whose rows wrap in a narrow pane reported the height it
  would need if nothing wrapped, so Global Victory drew its custom-victory
  rows outside its own box. It now measures each group at the width it is
  actually given, and scrolls instead of clipping.

- **The trigger editor's message boxes fit real dialogue** (GH #38). The
  trigger's own Description and Short Description, and the message on Display
  Instructions, Send Chat, Display Timer, Change Object Description and Change
  Technology Description, are now word-wrapping six-line boxes instead of
  one-line fields. Each keeps whichever line separator the file already used,
  so editing one does not rewrite the rest of the field.

- **Clicking a unit in a downloaded build no longer crashes** (GH #72). Three
  data files, including the one the unit stats panel reads, were missing from
  the packaged build. The build now bundles every `descape/*.json` it finds
  rather than a hand-kept list, and the bundle's own `--self-check` derives the
  files it verifies from the code that reads them.

- **View > Grid no longer draws a line across the middle of a raised tile** in
  Stepped with Follow Terrain Elevation on. A tile boundary's lower copy is now
  skipped where the nearer tile's slab would bury it, so every grid line sits on
  a tile edge.

- **A Players-tab colour edit reaches the map.** Changing a player's colour now
  repaints its unit marks and sprite tint immediately, and updates the P1..P8
  swatches in both Players and Diplomacy mode. Undo and redo reverse all three.

- **The region selection's marching ants trace its true outer edge**, instead
  of outlining every boundary tile's own diamond. No ant marks land on the
  seams between tiles inside the selection any more.
- **Palisade Walls, Fortified Palisades and Sea Walls draw their banner**,
  which is also the only piece of a palisade that carries player colour, and a
  Sea Wall now sits on its submerged rocky base instead of on nothing.
- **A gate or corner pillar no longer disappears entirely** when one of its
  pieces fails to decode: the pieces that did resolve still draw, matching what
  two of the gate consts already did.
- **The Terrain brush cursor outlines every tile edge.** Each tile in the brush
  footprint was drawn from an unclosed path, so one of its four edges never
  stroked; the highlight's own fill had been hiding it. The Mirror Map overlay
  had the same open path and now strokes all its edges too.
- **Units render at the position their file actually stores.** Any sub-tile
  position was previously rounded away to the tile centre, so the 0.1
  arrow-key nudge and the inspector's two-decimal X/Y boxes moved a unit
  without moving it on screen, and units saved off-centre by the in-game
  editor were drawn up to half a tile from where they stand.
- **The hover tile readout** no longer stops updating on non-square maps.
- **Stepped contact shadows** no longer draw small tick marks at tile corners
  along straight terrace edges, or break at the vertex where an edge turns an
  inside corner.
- **Paste Region now preserves garrison links inside the copied region.**
  Copying a building with units garrisoned inside it and pasting it used to
  drop them to loose units standing on the same tile; the pasted occupant is
  now still garrisoned in the pasted building.

### Changed

- **Trigger fields with 20 or more choices** (attributes, object classes,
  damage classes and the like) use a type-ahead box with a "…" browse list
  instead of a long dropdown.

- **The Convert brush recolours units while you drag**, not only when the
  mouse is released. Still one undo step per drag.

- **Stepped contact shadows scale with step height**: taller steps cast longer
  shadows, filling in as triangles at high elevation step settings, and low
  settings are lighter than before.

- **A unit standing inside a town centre paints between the building's
  pieces** rather than behind the whole building, and a pasture's corner posts
  depth-sort against nearby units individually.

- **Elevation edits repaint a smaller region**, so a drag over hilly terrain
  keeps up better: the redrawn area now covers only the heights a tile was
  actually drawn at, instead of the whole 0-15 range.

## [0.6] - 2026-09-16

### Added

- **File > Open Recent**, listing the 10 most-recently-opened scenarios (by
  filename, full path on hover), plus a Clear Recent Files entry. Updated on
  every successful open; an entry whose file has since disappeared is hidden
  rather than pruned, so it reappears if the file comes back (e.g. a
  removable drive reconnected).
- **The Units mode inspector shows a selected unit's base stats**: hit
  points, attack, melee and pierce armour, and range, read from the game's
  own unit table. Values are base only, with no civ bonuses, tech upgrades
  or trigger effects applied, and the whole block hides for a unit with no
  combat stats (a tree, say).
- **The Units mode catalog and owner selector now live in the Units panel
  itself**, in a resizable vertical split above the inspector, replacing the
  separate toolbar pair.
- **A "More Tools" button** replaces Qt's anonymous `>>` chevron for tool
  buttons that don't fit the toolbar at the current window width, naming
  the active tool when it's one of the overflowed ones.

### Changed

- **Terrain painting is another 20-30% faster in Stepped and Sloped modes.**
  Tiles that end up drawing nothing in the repainted area are now skipped
  before any texture work. A size-9 brush stroke with sprites on drops from
  about 62 ms to 51 ms a step in Sloped and 40 ms to 31 ms in Stepped on a
  large map. Rendering output is unchanged, pixel for pixel.
- **Mouse-wheel zoom steps once per whole wheel notch**, so a
  high-resolution wheel or trackpad no longer zooms on every small scroll
  event, and one hard flick crosses at most one zoom level.
- **The first zoom after a stroke, paste or undo no longer stalls for
  seconds.** Neighbouring zoom levels are rebuilt in the background after
  every edit, not only after opening a file.
- **The tile highlight holds steady instead of pulsing while a stroke is in
  progress**, leaving those frames to the edit itself.

### Fixed

- **A pure horizontal wheel tilt no longer zooms out one step.**
- **The first unit edit of a file shows a wait cursor** instead of appearing
  to hang while unit editing is set up.
- **Place Unit, Paint Can fill, and Save no longer crash on a scenario older
  than version 1.55, or on any scenario opened after an older one earlier in
  the same session.** A caption-field compatibility shim could leave the
  `Unit` class "poisoned" against captions in a way that made these paths
  raise instead of just omitting the unsupported field.
- **Farms in Sloped mode no longer render as a plain coloured mark on open.**
  A freshly-opened scenario, or toggling `View > Show sprites` on, skipped
  the real terrain drape and fell back to the plain mark until the next
  elevation edit; now both routes drape immediately.

- **Cycling a gate's orientation no longer reshapes its neighbouring walls
  inconsistently.** The wall/gate connector set used to be a hand-kept
  15-const list that only covered some gate families; a palisade gate's
  cycle could flip whether an adjacent wall drew a connector while a stone
  gate's cycle didn't. It's now generated from every gate family, so the
  behaviour is consistent across gate types.

## [0.5] - 2026-09-09

### Added

- **Draw and Paint Can can auto-place trees and eye candy.** Two new toolbar
  checkboxes, Trees (on by default) and Eye candy (off), mirror the in-game
  editor's own option: painting a forest terrain scatters its matching GAIA
  tree per tile, with a varied graphic, instead of leaving a bare texture.
  Painting a different terrain over a tile removes what was there. One undo
  step covers both the terrain and the trees/eye candy it triggers.
- **Rotate now turns gates.** A gate stores its orientation in its object
  type rather than in the rotation field, so Rotate cycles a selected gate
  through its four orientations (45 degrees a press, 90 for the quarter-turn
  action) and re-anchors it so the new footprint keeps the tiles it stood on.
  Gates and ordinary units can be rotated together in one undo step; a gate
  with no room for its new footprint at the map edge is skipped and reported.
- **Settings > Appearance: distance-tick label size.** The map-edge distance
  ruler's major-tick numbers had a fixed 12px font; it's now a spinbox next
  to the Ruler label size one, 8-24px.
- **A Select tool in Terrain mode (bound to `S`).** Drag a tile rectangle to
  select a region; `Ctrl+A` selects the whole map, `Ctrl+Shift+A` or Escape
  clears it. Copy Region/Paste Region (`Ctrl+C`/`Ctrl+V`) now capture and
  stamp back a whole region's terrain, elevation and units together, with a
  checkbox per category deciding what a paste actually writes -- replacing
  the old single-tile, tool-scoped copy/paste. A paste with more than one
  category checked is a single undo step.
- **Settings > Appearance: tool overlay colors and Ruler label size.** Every
  overlay DEscape draws on the map -- the edit-tool highlight, Pan's hover
  outline, Units mode's hover/selection cues, the Ruler's line/label and the
  Select tool's marching ants -- was a hardcoded color; each is now its own
  picker, grouped by tool. The Ruler's on-map label font size is now a
  spinbox next to them instead of a fixed 18px.

### Changed

- **Terrain painting is roughly twice as fast in Sloped mode.** The
  per-tile compositing kernel was reworked (cached slope shading, a
  skirt-shade lookup table, direct terrain indexing, a scalar bounds
  pre-check, and a bucketed scan for buildings overlapping the repainted
  area). A size-9 brush stroke with sprites on drops from about 125 ms to
  62 ms a step on a large map, and Stepped mode from about 57 ms to 37 ms.
  Rendering output is unchanged, pixel for pixel.

- **The load/New status line now reports the deferred first-paint
  composite.** A second line, `First paint composited in X.XXs (total
  X.XXs, mip M)`, follows `Loaded ...`/`Created ...` once the map has
  actually drawn - previously that cost was visible only under Help > Perf
  Trace, and on a big map it is around a third of the real wait.

- Copy/Paste no longer depend on which edit tool is active -- they act on
  the Select tool's own region and clipboard instead, the same way Rotate
  acts on the unit selection regardless of tool.

### Fixed

- **Unit sprites face the right way in Flat mode.** With `View > Isometric
  View` unticked, every unit icon was drawn an eighth of a turn out: the
  isometric camera's own 45-degree facing correction was still being applied
  to a top-down grid that has no such rotation. A unit at rotation 0 now
  reads as facing screen-right. Stepped, Sloped and Flat with Isometric View
  ticked are unchanged, as are walls, cliffs, gates and trees, whose stored
  frames are shapes rather than facings.
- **Sloped terrain: unit and farm markers no longer spill off a ramped
  tile.** A unit or farm on a slope used to paint a flat, unwarped mark
  that could leave part of its own tile bare or bleed past its edge. A
  single-tile unit's marker now conforms exactly to its tile's warped
  footprint, and a farm drapes as real terrain (matching Stepped) with a
  warped perimeter outline whenever `View > Show sprites` is on; with
  sprites off, a farm keeps its previous plain mark. Multi-tile buildings
  are unaffected.

## [0.4] - 2026-09-07

### Added

- **A Cliff tool in Terrain mode.** Click to place one cliff of the family,
  piece and frame you picked, with a live sprite preview. Drag to lay a
  connected run: pieces step along their own footprint, and each one's shape
  is chosen from its neighbours, so runs and corners join up instead of
  needing to be assembled by hand. The whole drag is a single undo step. All
  ten cliff families are available, including the ones the in-game editor
  hides.
- **An Eyedropper tool in Terrain mode.** Click a tile to load its terrain
  and elevation straight into the toolbar (bound to `I`), instead of hunting
  the Terrain type combo's 131 entries. One pick feeds both Draw/Paint Can
  and Set Elevation.
- **Crash reports.** An unhandled exception (or a hard crash) now writes a
  dump with the traceback, app/OS version, and recent debug-log lines to a
  file next to your config, and shows it in a dialog with buttons to copy
  it, open its folder, or save your work to a new file. If the app dies too
  hard to show that dialog, it's surfaced the next time you launch instead.
- **The first zoom into a new map no longer stutters.** After a file opens,
  DEscape resolves the neighbouring zoom levels' unit sprites in idle time, a
  few milliseconds at a time, so the window stays fully interactive
  throughout. On by default; turn it off under `Settings > Appearance >
  Preload neighbouring zoom levels`.
- **Panning into never-visited territory stutters less.** DEscape now warms a
  ring of chunks just outside the current viewport in idle time as you pan,
  re-targeted continuously and prioritizing the direction you're heading, so
  scrolling past the edge of what's already on screen has less to composite
  on demand. Same `Preload neighbouring zoom levels` setting as above.
- **Units can now be rotated**, via `Edit > Rotate Selection`, the two
  toolbar buttons, or the `,` / `.` keys (`<` / `>` for a quarter turn). The
  whole selection turns in one undo step, each unit about its own centre.
  Only units whose rotation is a real facing turn: for walls, gates and most
  GAIA objects that field stores a graphic-variant index instead, and those
  are skipped rather than corrupted. The inspector's Rotation field is
  editable on the same units, in raw radians. The toolbar buttons are hidden
  outside Units mode instead of sitting permanently greyed out.
- **Packaged Linux, macOS and Windows builds.** DEscape now ships as a
  self-contained PyInstaller build, no separate Python or `.venv` setup
  needed, with a Linux AppImage on top of it. CI builds and smoke-tests all
  three platforms on every change.
- **`View > Isometric View` in Flat mode is now a real isometric render**,
  not a view rotation applied on top of the flat canvas. Terrain paints as
  real iso diamond tiles and units as upright, ground-anchored sprites (the
  same look Stepped mode draws), all at elevation 0 regardless of the
  scenario's real terrain heights. The checkbox ships checked, so opening
  Flat shows this by default; untick it for the plain top-down grid with
  footprint-fitted icons instead.
- **`View > Show sprites` now works in Flat mode too**, so it is no longer
  greyed out in any terrain style. Flat is a square top-down grid rather
  than an isometric one, so each unit gets its real sprite fitted into its
  own footprint square (aspect preserved, centred) instead of the isometric
  sprite Stepped and Sloped draw.
- **Tribe name is now editable in Players mode**, the one Identity field
  0.3's Players mode shipped read-only (it needed a text widget the panel
  hadn't built yet). Undo/redo alongside every other Players mode edit.
- **Civilization and Architecture are now editable in Players mode, on
  every scenario version.** Below version 1.56 both are a fixed-width
  field; from 1.56 on they're stored as variable-length text, which now
  resizes correctly when a shorter or longer civilization/architecture
  name is chosen.
- **Number of players is now editable in Players mode**, from a spinbox
  above the player selector. Raising it activates the next players in
  order, lowering it deactivates the highest-numbered ones; either way the
  Diplomacy tab's stance grid resizes to match straight away. A handful of
  older files store their header in a layout DEscape can't resolve, and
  show this one setting read-only while everything else stays editable.

- **Map mirroring** (`Map > Mirror Map…`, terrain and elevation only). Pick
  one of nine symmetries (mirror, 180°/90° rotation, 4-way or 8-way) and
  which half/quadrant/octant is authoritative, and DEscape rewrites the rest
  of the map to match in one undo step, with a live preview of both the
  source slice and the resulting map before you commit. Units are not
  mirrored yet.

### Changed

- **New app icon**: a green D on a gray background, replacing the placeholder
  icon.

### Fixed

- **The Keybinds tab's Default button no longer silently clears another
  action's binding** when the default it would restore collides with one you
  set deliberately elsewhere. It now leaves your binding alone and shows an
  inline warning explaining why.
- **A genuine zero-edit save (open, touch nothing, Ctrl+S) now writes back
  byte-for-byte identical to the file on disk**, for every corpus file, not
  just files whose original compression happened to match Python's zlib
  output. The write path now reuses the original compressed bytes verbatim
  when nothing changed, instead of always recompressing the decompressed
  body (which doesn't reliably reproduce the original compressed stream).
  Previously, a habitual save on an unaffected file silently rewrote it and
  churned its `.bak`/`.orig` backups even with no edits made.
- **Gates now render as whole buildings** with sprites on, instead of just
  their middle span (a 4-tile gate used to read as a floating portcullis
  arch with no corner towers or flags).
- **Diagonal gates now claim their real 6-tile footprint, not their full 4x4
  bounding box.** Fixes wrong tile-claiming/selection-depth in Stepped and
  Sloped (a diagonal gate's sprite/pick could land on a tile it doesn't
  actually occupy); Flat mode is unaffected by design. In-app selection,
  right-click convert, and picking near a diagonal gate's bbox corners now
  correctly miss the four "gap" tiles that were never really part of it.
- **The "in X.XXs" status/log messages after a load or render used to
  understate real time**, since they only ever covered synchronous prep with
  the deferred compositing pass (and, for a file open, the parse itself)
  excluded from the number entirely. A load's message now reports total
  synchronous time with a parse/prepare breakdown; every re-render message
  that still only times prep now says "prepared in" rather than "in"; Paint
  Can and the sprite toggle say "applied in", matching what they actually
  time. The deferred composite cost itself is exposed separately, under
  Help > Perf Trace, once a load's first paint completes.
- **Wall and gate rotation now reads correctly on scenario files whose
  rotation values carry no shape information at all** (radian-encoded
  files such as El Cid and the June Event scenario, reported 2026-08-29):
  a run/corner/junction's shape is now derived from which of its
  neighbours are also walls or gates, in every render mode. A wall piece
  with no wall/gate neighbour, and gates themselves, are known remaining
  exceptions.
- **Trees, and every other non-creatable object with more than one stored
  shape (Aqueduct, Granary, statues, decorative doodads, ...), now draw
  their real variant instead of always the first one.** Oak, with 42
  possible crowns, used to draw the same one everywhere; a forest now shows
  real variety. Fixes an out-of-range stored index (mangrove and a few
  others) landing on the wrong frame instead of wrapping back into range.

## [0.3] - 2026-09-01

### Added

- **`0`-`8` select a player** wherever the active mode has its own player
  selector: Units mode's Place/Convert owner combo, the Players panel, and
  the Diplomacy panel. Each selector is independent -- switching one never
  changes the others. Rebindable under Settings > Keybinds' new "Player
  Selection" section.
- **Keybinds for Units, Map Options, Players and Diplomacy mode**
  (Ctrl+U/M/P/D), plus every other mode's default moved to a consistent
  Ctrl+<letter> scheme (View: Ctrl+I, Terrain: Ctrl+E, Triggers: Ctrl+T).
  Isometric View's own default moved to Ctrl+Shift+I to free up Ctrl+I.
  Several existing toggles (New Map's default-size action, Show Sprites,
  Perf Trace, and the Filters menu's six commands) are now rebindable too,
  shipping unbound by default. All Settings > Keybinds.
- **A "Show editor-hidden objects" checkbox** in the trigger reference-field
  browse dialog, off by default: filters the `hide_in_editor` objects (trees,
  mines, and similar) out of the picker tree until opted into.
- **Name-based pickers for trigger reference fields**: `object_list`,
  `building_list`, `technology`, `trigger_id`, and `variable`/`variable2`
  fields in the trigger property form now show a searchable name (type-ahead,
  or a "..." browse dialog with a sprite preview) instead of a raw integer.
  Also fixes `object_list`-family fields silently showing no name at all for
  most real values (they can hold any object type, not just units). Optional:
  `tools/gen_object_catalog.py` plus a configured AoE2:DE install resolve real
  in-game display names (`config.yaml`'s new `language` key); without either,
  names still show in the library's own ALL-CAPS form.
- **A Units-section write path**: placing, removing, moving, and reassigning
  a unit's player now persists through `scenario_write.write_scenario()`,
  with undo/redo. Reachable via `descape.unit_model.UnitEditModel`, the
  scriptable batch-edit API (`batch_scripts/reassign_units_by_const.py`),
  and now a full in-editor UI (see below). Rotating an existing wall or gate
  is deliberately not supported yet (its stored `rotation` is a
  shape-variant index, not an angle, and the remap table between variants
  isn't derived).
- **Units mode is now editable**: a Place Unit tool (owner-selectable,
  snapped to tile centre), drag-to-move, arrow-key nudge, and Delete (no
  confirmation dialog -- Ctrl+Z is the safety net, same as every other edit
  tool here), plus an in-place inspector (X/Y/Z/Owner) for the selected
  unit. Multi-unit editing too: rubber-band marquee and click-to-add
  selection, group move (arrow-key nudge) and group delete as a single undo
  step, and a Convert brush that reassigns every unit it's dragged across to
  a new owner in one stroke. All with undo/redo alongside every other edit
  mode. Free (non-grid-snapped) placement and rotate are not supported yet.
- **File > Save** writes in place to the file you already have open, instead
  of always prompting for a path the way Save As does.
- **A new Messages mode** edits the scenario's prose fields (Instructions,
  Hints, Victory, Loss, History, Scouts), with undo/redo alongside terrain,
  trigger, Map Options, Players and Diplomacy edits. Warns when a field's
  in-game display is actually driven by a string-table ID rather than the
  stored text. The codebase's first length-changing write path.
- **A new Diplomacy mode** owns the whole in-game Diplomacy tab: a player
  selector, that player's stance (Ally/Neutral/Enemy) toward each other
  defined player, their allied-victory flag, and the four team-setup
  scalars (Lock teams, Players choose teams, Random start points, Max
  number of teams), moved here from Map Options mode. Editable with
  undo/redo alongside terrain, trigger, Map Options and Players edits. A
  self-stance stored as something other than the default is kept exactly
  as recorded and shown as a note, since a player has no in-game stance
  toward itself to edit.
- **Players mode is now editable**: Identity, Start and AI settings for
  P1..P8 (name string id, lock civilization/personality, starting age,
  food/wood/stone/gold, colour, population limit, base priority) can be
  changed, with undo/redo alongside terrain, trigger and Map Options edits.
  A field stored twice (the four resources, colour, population limit)
  writes both copies, matching what the in-game editor itself does on
  save. Tribe name, civilization, architecture and personality stay
  read-only for now (a text field this panel can't edit yet, or
  variable-length data no byte patch could reach); Player Type stays
  read-only permanently, since its meaning is unconfirmed.
- **The trigger browser shows each trigger's id**, in a narrow column ahead
  of the name, so a trigger referenced from an Activate/Deactivate Trigger
  effect can be found by that number. Read-only and cosmetic: filtering
  still matches on name only.
- **A Perf Trace toggle, Help > Perf Trace**: traces drag-paint latency by
  phase (tile pick, highlight, dirty scan, bbox, patch, repaint) to Help >
  Debug Log, one summary line per drag stroke. Off by default; also settable
  via the `DESCAPE_PERF_TRACE=1` environment variable for headless runs.
- **The trigger browser groups triggers into the author's own sections**,
  when a file uses the `--- Section ---`-style divider convention: sections
  are collapsible, and triggers before the first divider sit under a
  "(before the first section)" header. A **tag filter** (beside the
  existing text filter) narrows the list to triggers sharing a leading
  `[tag]`/`(tag)`/`<tag>` name prefix. Read-only: no new file bytes, no
  sidecar, nothing written differently. A file with no dividers or tags
  browses exactly as before.
- **Sloped view draws real unit sprites**, with Show sprites on: units now
  composite as their actual game art on ramps, the same as Stepped, anchored
  to the ground surface the compositor paints rather than a flat pad.
  Farms still keep their plain coloured mark in Sloped (their real crop
  terrain is Stepped-only for now).
- **`.bak` and `.orig` backup files on save**: saving now leaves a `.bak`
  (the state immediately before that save, refreshed every time) and a
  `.orig` (a one-time pristine snapshot, captured the first time a save
  would overwrite an existing file) beside the target. Unconditional, no
  Settings toggle yet. A save that would write byte-identical content is a
  no-op and touches neither backup nor the target file's own mtime.
- **Units mode works in Sloped view**: a unit is now placed on the ground
  the compositor actually paints, at its own sub-tile position rather than
  on a flat pad averaged from its tile's corners, and can be hovered,
  clicked and highlighted there. Sloped no longer forces Units mode back to
  View. Unit markers are still plain diamonds and do not follow the warped
  tile footprint on a ramp.
- **Farms render as their real crop terrain**, with Show sprites on: a
  placed Farm (and its RFarm/Pasture family) now paints the actual farmland
  texture across its footprint instead of a coloured mark, with a thin
  player-colour outline around the footprint so a placed unit stays
  distinguishable from hand-painted farm terrain. Stepped only, gated on
  the same Show sprites toggle as real unit sprites.
- **Trigger reordering**, in Triggers mode: a sort selector (Display order /
  File order) so the panel shows triggers in the order the game shows them
  by default, a read-only line reporting whether the file executes in
  display or legacy trigger-ID order, and Move Up/Down buttons to change
  display order. Available while sorted by Display order with no filter
  active; the file's execution-order mode itself is set from Map Options,
  not here.
- **Show All / Hide All** in the Filters menu: two shortcuts at the bottom
  that check or uncheck every entry at once - GAIA, Trees, and all 8
  players - instead of clearing each in turn.
- A **Ruler tool**, `R`: drag across the map, or click twice, to measure
  the straight-line distance between two tiles. Reads out in tiles plus
  signed X and Y components, both on the map and in the log. Available in
  every mode and every Elevation View, unlike the terrain tools, and it
  changes nothing. Escape, right-click, or switching tool or mode clears
  the measurement.
- **Distance ticks along the map edge**, View > Distance Ticks: a ruler strip
  of tick marks just outside the map border, on all four edges, with a tile
  number on every fourth one. Minor ticks land every 4 or 5 tiles, your
  choice, giving a numbered tile every 16 or 20, and the marks keep the same
  on-screen size at any zoom. Off by default; both the toggle and the
  interval are remembered.
- A **Map Options** mode, alongside View, Terrain, Units and Triggers: a
  scrolling form of the scenario's own settings - diplomacy, map flags, full
  tech tree, AI map type, victory condition, score to win, time limit, and the
  trigger execution-order mode. Editable, with undo/redo alongside terrain and
  trigger edits, and each setting written back as a minimal diff of its own
  bytes. The four custom-victory conditions (conquest / relics / explored % /
  require-all) are not in yet. A setting the file stores as a value no editor
  could show truthfully (a byte that was never a flag on an older scenario
  version) is listed as stored rather than shown as something else, and
  cannot be edited - so a save can never overwrite it. Score to win shows
  14000, the real editor's own default, on a file whose stored value is its
  "no score victory" sentinel - editable like any other value, and a save
  stays byte-identical until it is actually changed.
- **Trigger editing**, in Triggers mode: every field of a trigger and of its
  conditions and effects can now be changed, with full undo/redo alongside
  terrain edits. Triggers you do not touch keep their exact original bytes, so
  a save stays a minimal diff.
- **New, Copy and Delete** for triggers, and for the conditions and effects
  inside one. New opens a filtered list of every condition and effect the
  file's scenario version supports, and the entry it adds starts on that
  version's own defaults.
- **Trigger variables**, from a Variables button under the trigger panel: the
  scenario's variables with their ids, and buttons to add and remove one, with
  undo/redo like every other trigger edit. Names are shown read-only and there
  is no rename, deliberately - a rename would not be undoable. Removing a
  variable frees its id for the next one added, which then inherits any
  reference the scenario still holds to it.
- The trigger panel is now **two panes**: trigger names on top, and below them
  the selected trigger's conditions and effects with a property form for
  whichever is selected. Both panes scroll rather than truncating long names.
- A **Units** mode, alongside View, Terrain and Triggers: hover outlines the
  unit under the cursor and clicking selects it, both sized to the unit's
  real footprint rather than a single tile, so a building highlights as the
  whole slab it occupies. Works in Flat and Stepped; unavailable in Sloped,
  which has no unit hit-testing yet. Read-only - nothing here edits a unit.
- A **unit inspector** in the left panel, shown in Units mode: name, unit ID,
  owner, position, rotation, reference ID and garrison target for the
  selected unit. Rotation is shown raw and labelled, because for most GAIA
  objects it is a doodad graphic-variant index rather than an angle.
- A **Show sprites** toggle in the View menu: draws units as their real
  game sprites instead of coloured marks. Stepped Elevation View only for
  now, and it needs a configured AoE2DE install path. Off by default and
  resets on each launch, because switching it on decodes every sprite once
  and can take a few seconds.
- A **Filters** toolbar menu for hiding units by owner or kind: GAIA, trees,
  and a checkbox per player. A typical scenario is ~92% GAIA clutter, so
  hiding trees alone usually makes a map readable. Applies in every mode and
  every Elevation View, and resets to "show everything" on each launch.
  Hidden units can't be selected either.
- A **Triggers** mode, alongside View and Terrain (`Ctrl+T`): a read-only
  browser for a scenario's triggers, with each trigger's conditions and
  effects named and a filter box over the list. Read-only for now - editing
  triggers is not implemented yet, and a file opened in Triggers mode saves
  exactly as one that wasn't.
- `Sloped` mode now responds to the cursor: hovering a tile outlines it and
  reports its coordinates, where before the mode ignored the mouse entirely.
  The outline follows the tile's real warped silhouette, so it fits a ramp
  rather than sitting on it as a flat diamond.
- **Terrain editing works in `Sloped`.** Draw, Paint Can, Elevate, Set
  Elevation and Copy/Paste are no longer greyed out there, and each edit
  repaints just the tiles it touched rather than the whole map. `Units` mode
  is still unavailable in `Sloped` - it needs unit hit-testing, which is a
  separate piece of work.

### Changed

- **Tool params (Terrain type / Level / Object / Owner / Brush) now sit on
  their own toolbar row** below the tool buttons, instead of competing with
  them for width. The row holds its height even when empty, so switching to
  Pan or Ruler doesn't shift the layout.
- **Draw, Paint Can, Elevate and Set Elevation now hide from the toolbar
  outside Terrain mode**, instead of just greying out. A file that blocks
  terrain writes, or a non-square map, still greys them out visibly rather
  than hiding them.
- **Save As now retargets the open document to the file it just wrote**,
  for a normally-opened file as well as a new/untitled one - the usual
  editor convention. Previously this only happened for an untitled
  document; saving an already-open file to a new path left the window
  still "on" the original file.
- The **Elevate tool's default shortcut moved from `R` to `E`**, freeing
  `R` for the new Ruler. If your keybinds are already saved, an Elevate still
  set to `R` is moved to `E` for you the first time you run this version,
  including one you chose deliberately - it cannot be told apart from the old
  default. An Elevate you had bound to anything else is left alone.
- The **left panel now runs the full window height**, with the system log
  beside it under the map view instead of as a full-width strip under both.
  The log's height is draggable and remembered between sessions.
- View > **Show sprites** now defaults to on instead of off, so Stepped opens
  showing real unit sprites where an AoE2DE install is configured.
- `Sloped` now shapes its ramps the way the game itself does. A raised area's
  outline sits at full height and the ramp is the ring of tiles just outside
  it, instead of the transition straddling the outline two tiles wide. Read
  off in-game captures rather than guessed, which is what the previous
  behaviour was.
- The **Edit** mode is renamed **Terrain** (keybind moved `E` to `T`), and its
  **Terrain** tool is renamed **Draw** (keybind moved `T` to `D`) to remove
  the resulting name collision between the mode and the tool.
- The left panel and the map view are now separated by a draggable split
  whose position is remembered between sessions, instead of the panel being
  capped at a fixed width.
- `tools/gen_seam_eyeball.py`, for eyeballing the terrace-edge seam line at
  every "Stepped elevation height" setting and, for the first time, at the
  two coarsest mip levels (`tile_px` 8/16) - the zoom where terrain shape
  actually gets read.
- `config.yaml` now lives at the OS-standard per-user config location
  (`~/.config/DEscape/` on Linux, `~/Library/Application Support/DEscape/`
  on macOS, `%APPDATA%\DEscape\` on Windows) instead of inside the repo
  checkout. An existing repo-root `config.yaml` is copied there
  automatically the first time you launch this version.
- Terrain/sprite mip selection now picks the coarsest level that never
  exceeds native texture density, instead of the finest level that never
  falls short of it. Tiles render at or below native resolution everywhere
  in the zoom range rather than up to 2x magnified right before each level
  switch - visibly sharper through every zoom band, at the cost of always
  compositing one level finer than strictly necessary.
- **A live zoom readout in the bottom status bar**, shown as percent of
  fit-to-view (`Zoom: 100%`). Updates on every wheel zoom, on a viewport
  resize, and on View > Isometric, and reads `Zoom: --` with no map loaded.

### Fixed

- **Assigning a keybind that's already in use no longer silently kills both
  actions.** The Settings dialog's Keybinds tab now auto-clears the other
  action's binding and shows an inline warning explaining what happened,
  instead of leaving both shortcuts dead with the only diagnostic on a
  stderr stream a GUI user never sees. The same reconciliation now also
  runs once at startup against your saved keybinds, so an old custom
  binding that happens to collide with one of this release's new defaults
  self-heals instead of silently going dead.
- Selecting a long trigger condition/effect row (or a long trigger or picker
  entry) no longer yanks the horizontal scroll all the way to the right.
  Qt's default scroll-to-selection behavior was chasing a `ResizeToContents`
  column's full width; the trigger browser's trees now keep whatever
  horizontal position you had scrolled to.
- **Units now render with the color their owning player actually picked in
  the in-game editor**, instead of assuming player N always gets color N.
  17 of this project's 20 example files store a different assignment than
  that identity guess, from a simple two-player swap up to a near-full
  permutation - every one of them was rendering at least one player in the
  wrong color.
- **Player colors 6 and 7 are legible again**: player 6 rendered as a
  washed-out pink instead of magenta, and player 7 as brown instead of an
  orange separable from red and yellow.
- Terrain and elevation drawing stutter. Every stroke edit was rebuilding
  unit-derived render state (positions, building footprints, sprites) from
  scratch regardless of what actually changed, and with Show sprites on,
  every dirty tile was padded for the worst-case sprite reach whether or
  not a unit was anywhere near it. Both are gone: a plain terrain edit now
  skips that rebuild entirely, and the sprite padding only applies near an
  actual unit.
- Palisade Wall, Fortified Palisade Wall and Sea Wall now draw at all. Their
  entry in the graphic table pointed at the animated flag that sits on top of
  a palisade rather than at the wall itself, and that flag has art for only
  one of the five wall shapes - so a palisade drew a floating pennant at one
  rotation and nothing at the other four. The flag itself is not drawn for
  now; it needs the multi-piece compositing that gates and town centres also
  wait on.
- Wall pieces now draw the right shape. A wall graphic's five stored frames
  are shapes - two diagonal runs, a tower, a flatter run, a narrow column -
  not five facings, so the `rotation` field selects a variant rather than an
  angle. Reading it as an angle made lone posts draw the tall tower and drew
  a run where the narrow column belongs. Covers Stone, Palisade and Fortified
  Wall plus the scenario City Wall, Fence and Fortified Wall.
- Stables now draw their real sprite instead of a coloured mark, along with
  35 other placeable objects: the Elite Huskarl, the Elite Genoese Crossbowman,
  21 scenario flags, and six animals and props. Their `.sld` files use a second
  on-disk layout the decoder rejected outright; it differs from the usual one
  only by a two-byte header size, which also shifts every layer boundary in the
  file. 226 of the install's 7,372 sprite files use that layout, but most are
  per-civ architecture art the editor never picks, so stables are the only
  building affected.
- Zoom limits no longer go stale when the window or the map view is resized.
  Zooming out could stop short of the whole map (and zoom-in short of its real
  ceiling) until you toggled Isometric View to force a re-fit.
- `Sloped`'s slope shading was lit from the wrong side. Its light direction
  was inverted horizontally, so the flank the game shades was left almost
  unshaded and the flank the game lights was darkened - measurably worse than
  applying no shading at all. The light direction and strength are now
  measured against in-game reference captures rather than guessed, which also
  makes the lit side visible: it could previously only brighten a slope by
  4.6%.

- Multi-tile buildings now fill their whole footprint in `Stepped` and
  `Sloped`. They previously painted only the up-screen part of it - roughly
  half a Colosseum, three quarters of a House - because a building drew its
  entire slab at its own tile's turn, and every footprint tile drawn later
  then painted terrain back over it. `Flat` was never affected.

- Undoing an edit while `Sloped` mode is showing no longer repaints garbage.
  Undo/Redo were never gated the way `Sloped`'s Terrain tools then were, so
  undoing a `Stepped` edit after switching to `Sloped` repainted flat,
  grid-aligned squares onto the isometric canvas. `Sloped` now has a real
  incremental repaint path of its own.

- Buildings are no longer rendered, hit-tested and highlighted one tile too
  large in each axis. Houses and Mills are 2x2 rather than 3x3, Farms and
  Docks 3x3 rather than 5x5, Town Centres and Castles 4x4 rather than 5x5,
  gate segments 4x1 rather than 5x1, and the largest wonders 8x8 rather than
  9x9. Walls, towers and small decoratives are unchanged.

- `Sloped` mode no longer draws a fine lattice of black hairline seams across
  sloped ground. Neighbouring tiles now meet exactly at every shared screen
  column, and a slope's columns foreshorten with the terrain instead of
  keeping their flat length, so a ramp reads as a smooth surface rather than
  a mesh. Flat ground is unchanged, at any height.

- Contact shadows in `Stepped` mode now run the full length of a terrace
  edge instead of breaking into one dash per tile. The band tapers to
  nothing approaching each tile's apex, where the tile diagonally behind is
  what shows through, and no pass had ever drawn there; a terrace now reads
  as one continuous shadow. Also gives the tallest "Stepped elevation
  height" settings a faint up-screen cue where previously they had none.

- Tall hills in `Stepped` mode no longer read as a lattice of dark
  triangles on their up-screen half. The contact shadow still covers the
  whole strip of the neighbour tile a raised tile leaves visible, but its
  darkening now fades out within a quarter of a tile of the edge casting
  it, instead of being stretched across that whole strip - which meant a
  single-level step tinted up to 82% of the tile behind it, and tinted it
  more the shallower the "Stepped elevation height" setting was.
- Terrace edges in `Stepped` mode now read as continuous lines instead of
  dashed ones, because each height step draws a thin contour along the
  up-screen side of the higher tile. At the tallest "Stepped elevation
  height" setting this is the only up-screen cue there is - a hill's back
  half used to fade into flat ground with no boundary at all.

- An edit that fell back to a full map redraw (a Paint Can fill spanning a
  large fraction of the map, or an elevation edit pushed outside the cached
  range) no longer resets your zoom and pan back to fit-to-view. A plain
  settings-change re-render (e.g. newly configuring an install path) keeps
  your view too. Opening a file or switching Terrain Style still fits the
  whole map, as before.

## [0.2] - 2026-08-15

### Added

- A third Elevation View option, `Sloped`, showing real ramped transitions
  between differing elevations instead of Stepped's columnar terraces.
  View-only for now: clicking on the map, painting, and elevation editing
  are not yet wired up in this mode. Early preview - sloped ground still
  renders a fine lattice of unpainted seams along tile boundaries, so it
  does not yet read as smooth ramps; `Stepped` remains the mode to use.

- Brush size (1-9) and shape (square / circle) for the Terrain, Elevate and
  Set Elevation tools, with a hover preview of exactly the tiles a stroke
  will affect. Not persisted - resets to size 1, square, on launch. `]`/`[`
  now adjust brush size for any tool that has one, falling back to Set
  Elevation's target level otherwise.

### Fixed

- Terrain above elevation 7 no longer renders as corrupted pixels wrapped
  to the wrong part of the canvas. DE authors elevations up to 15, but the
  viewer sized its canvas for a ceiling of 7, so anything higher - loaded
  from a scenario, or raised with the Elevate tool, which has no upper
  clamp - was drawn outside that canvas and silently wrapped around.

- A first run interrupted partway through setup no longer leaves the
  launcher stuck on a half-built `.venv`. `python -m venv` creates the
  interpreter well before the environment is usable, so the old
  "interpreter exists, we're done" check trusted it and produced confusing
  pip/import errors; setup now marks completion explicitly and rebuilds the
  environment from scratch if that marker is missing.

- Contact shadows in `Stepped` mode no longer spill onto tiles at the same
  elevation as the tile casting them. A hill built with the Elevate tool
  rendered as a lattice of dark concentric lines; the shadow band is now a
  per-column wedge confined to the back neighbour whose height difference
  produced it, so each terrace reads as shaded relief instead. The band
  also covers the whole exposed sliver of that neighbour rather than a
  fixed-height strip, which is what makes low `elev_step` settings read as
  relief at all.

### Changed

- Settings > Appearance's "Stepped elevation height" slider now moves in
  eight fixed 25% stops (25%-200%) instead of any value in between, and its
  floor rises from 10% to 25%. Off-stop heights quietly reduced how much
  real detail the viewer could show when zoomed in; an existing setting
  below the new floor reads back as 25%.

- Fit-to-view on a large map now renders from a coarser mip level instead of
  the full-resolution canvas: on a 480x480 map it paints in about half the
  time and adds ~39 MB rather than ~241 MB over the loaded scenario. Zooming
  out is allowed correspondingly further than "half of fit-to-view" too,
  since the coarser levels take the aliasing that limit existed to avoid.
- Zooming in past roughly 2x now shows real added terrain detail instead of
  magnifying the same texels, where the map's size allows it. Big maps are
  rendered at a reduced tile resolution to bound memory, and the viewer can
  now composite from a finer level on demand once you zoom in far enough to
  see the difference. Every export path is unchanged.

## [0.1] - 2026-08-12

### Added

- A viewer with real per-tile terrain textures and two rendering modes:
  `Flat` and `Stepped` (per-tile elevation displacement).
- An Edit mode with Terrain/Elevate/Set Elevation tools, undo/redo, bounded
  incremental redraw, and single-slot copy/paste.
- A terrain+elevation write path (Save As only) and a scriptable batch-edit
  API (`descape/batch_api.py`) built on top of it, with runnable examples
  under `batch_scripts/`.
- File > New Map at all 7 real AoE2:DE sizes plus arbitrary custom square
  sizes 61x61 to 480x480.
- A Settings dialog (General/Appearance/Game Resources/Keybinds tabs,
  including a live-togglable dark theme).
- One-click setup/launch scripts (`LAUNCH_DESCAPE_*`) that bootstrap a
  `.venv` and install dependencies automatically.
- Licensed GPL-3.0 (`LICENSE`).
