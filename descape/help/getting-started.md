# Getting Started

DEscape opens, edits and saves Age of Empires II: Definitive Edition scenario files (`.aoe2scenario`) outside the game. It is not a copy of the in-game Scenario Editor. It is meant for the edits that are tedious there: painting large areas of terrain and elevation, changing many units at once, and working through long trigger lists.

**Help > DEscape Guide** opens the page for the mode you are in, and **Help > Keyboard and Mouse** lists your keys.

## Open a scenario

- **File > Open Scenario…** opens a file from disk. With a saved scenario open it starts in that file's folder, and otherwise in the game's scenario folder in your profile.
- **File > Browse Game Scenarios…** lists every scenario in the game's profile and mod folders in one list, newest first, with the profile or mod each comes from. Mods disabled in the game's mod list are included and marked. Type in the box to filter by name or source, and open one with Open or a double-click. Refresh rereads the folders.
- **File > Open Recent** lists the scenarios you opened before (how many is set on Settings > General). A file that has gone missing drops off the list until it is back.
- Drop a `.aoe2scenario`, `.scn`, `.scx`, `.scx2` or `.aoescn` file onto the window to open it. If you drop several, the first one opens.
- Older scenarios from before the Definitive Edition (Age of Kings and The Conquerors `.scn`/`.scx`, HD Edition `.scx` and UserPatch `.scx2`) open for viewing only: the map, units, players, messages and triggers show (except the rare oldest trigger format), and nothing can be edited or saved. With your own Age of Kings / The Conquerors or HD Edition install set under **Settings > Advanced > Game data**, they show with that game's own units and art. A file from The Conquerors shows its starting ages the way the game shows the file once it imports it, and its trees too while it is shown with AoE2:DE data (with its own game's data they draw as stored); the Units panel shows each tree's stored variant either way. Some cliffs, in Ensemble's own campaigns too, are stored on a blank image that the original game draws as nothing and lets units walk through: with that game's own data they show as coloured marks, with AoE2:DE data as the cliff piece AoE2:DE draws for them. To edit one, use **File > Convert to .aoe2scenario…**: it makes a new, untitled AoE2:DE scenario from the open file the way the game's own editor imports it, and leaves the original untouched. That import was measured on The Conquerors files; for an Age of Kings or HD Edition file the status log says the result may differ from the game's own. Trees, walls, fish and buildings get the image variants the game's import gives them. Triggers are not carried yet, nor objects AoE2:DE doesn't have, background pictures or cinematics; the status log lists what was left out, and a message box says so when anything was. The status log also counts the blank-image cliffs, which come across as stored and so show in AoE2:DE. The new scenario is unsaved, and Save As starts beside the original with the same name.
- Age of Empires (1997) and Rise of Rome `.scn`/`.scx` scenarios open for viewing only: the map, units, players and messages show (those files have no triggers), and nothing can be edited, saved or converted. With your own Age of Empires (Rise of Rome) install set under **Settings > Advanced > Game data** they show with that game's own units, art and terrain, and otherwise with Return of Rome's, each object and terrain matched to the Return of Rome one it most likely is by a built-in table (the status log says how many objects show only as the nearest kind, the Units panel's Unit ID adds the id the file stores, and the hover line adds a tile's stored terrain id where it differs). Their units are never garrisoned, so the Units panel greys out Garrisoned in. While they show with Return of Rome's data, a region or units copied from one with **Edit > Copy Region** or **Edit > Copy Units** pastes into a Return of Rome scenario: terrain, objects and tree looks land as the Return of Rome ones they show as, walls join their new neighbours, and objects with no Return of Rome match are left out (the status log counts them, and the objects copied as only the nearest kind).
- Age of Empires: Definitive Edition `.aoescn` scenarios open for viewing only, the same way, with Return of Rome's units, art and terrain unless Settings > Advanced > Game data picks another game: each object and terrain is matched to the Return of Rome one it most likely is by the same table, so its own grass, sand, dirt, road and forest terrains draw as the nearest Return of Rome ones, and the Unit ID and the hover line name the stored Age of Empires: Definitive Edition id. The map, units, players and messages show (no triggers), and nothing can be edited, saved or converted, but a region or units copied from one paste into a Return of Rome scenario as above. A few files in an older format of that game do not open, with a message saying so.
- A scenario saved by a newer game update than this DEscape knows opens in compatibility mode. The terrain always shows. The units, players and map settings show when they are stored the way DEscape already reads them, and otherwise say "Unknown in this version"; triggers are not read. A line in the status bar says what was read. When the units and map settings both show, the terrain tools (Draw, Spray Can, Paint Can, Draw Line, Draw Rectangle, Replace Brush, Clone Stamp (terrain only), Text, Elevation and Set Level) work and Save writes the terrain into the file, leaving everything else as it was; nothing else can be edited. An update of DEscape opens the file fully.
- **File > New Map…** starts a blank scenario. Pick its size (one of the game's sizes, or type any square size in the box beside it; Create stays greyed out while the typed size is below the minimum; a size that is not one of the game's own shows a warning, and one under 36×36 warns that the game may crash on it), the game it is for (Age of Empires II or Return of Rome), the terrain every tile starts with and its elevation. Elevation is the value stored in the file: the game's Scenario Editor shows it one higher. Plant's Trees box plants the terrain's trees the way the Terrain tool does (a tree on every tile of a full forest), and Eye candy adds the doodads a terrain carries, such as grass tufts; each is greyed out for a terrain with none. A map that would get over 100,000 of them, such as a Ludicrous forest, asks first and can be created without them. The new map opens with no unsaved changes, trees included. The dialog remembers your last choice.
- **File > Close Map** closes the scenario.

While a scenario opens, a bar on the right of the status bar shows how far along it is.

Opening another file, closing or quitting asks first when there are unsaved changes. While there are, the window title starts with `*`.

## Save

**File > Save** writes your changes back to the open file, and **File > Save As…** writes them to a new file. A new map, or a scenario recovered from an autosave, has no file yet, so Save asks for a name. Save As adds `.aoe2scenario` when the name you type has no scenario extension, and asks first if that file already exists. An AoE2:DE scenario is never saved under an older game's `.scn`, `.scx` or `.scx2` name, so an older file can't be overwritten with one by mistake; an older-format scenario keeps its own extension instead, and so does an HD Edition `.scx` saved in HD's newer format.

**File > Convert to Version 1.59…** upgrades an open 1.58 scenario to the format the September 2026 game update saves, so it gains the Capture Flag and can take pasted 1.59 triggers that use settings 1.58 lacks. A 1.59 scenario does not open in an older game. The conversion clears the undo history and writes nothing until you save: Save then overwrites the file as 1.59, while Save As keeps the 1.58 original.

Saving leaves a `.bak` and, on the first save of a given file, a one-time `.orig` snapshot beside it, so there is always something to fall back to. The `.bak` holds the file as it was just before the latest save. **Settings > Saving** can switch that pair off, except in the game's own profile folder, where Save always writes both.

You can save straight into the game's scenario folder. A subscribed-mods `mods/subscribed/` folder is refused, because the game's mod manager re-syncs it and would silently undo the edit. Save on a scenario opened from there asks for a new name instead, starting in the game's scenario folder. Save As on such a scenario, or on a new map, starts there too.

## Autosave

Autosave (**Settings > Saving**, on by default) writes a recovery snapshot every few minutes to its own rotating slot. It never writes the file you have open, and never clears the unsaved-changes marker. It skips a turn while the document has no unsaved changes, is unchanged since its last autosave, or is in the middle of a stroke, so it only ever writes an idle map.

Snapshots go in an `autosave` folder beside DEscape's `config.yaml`, or a folder you pick in **Settings > Saving**, or beside the scenario itself if you choose that. A scenario in the game's profile folder keeps its snapshots in the autosave folder, out of the game's own folder. A `mods/subscribed/` folder is refused. Switching folders leaves earlier snapshots where they are, and Recover still lists them.

**File > Recover from Autosave…** lists the snapshots and opens one as a new untitled document, so recovering can never overwrite the file you are comparing it against. It works with no map open. Saving a document removes its snapshots, since the file on disk now holds that state.

## Return of Rome and data mods

A Return of Rome scenario opens with Return of Rome's own units, names, art, civilizations and terrain, and the window title says `[Return of Rome]`. Without the Return of Rome DLC installed, a name the two games share shows Age of Empires II's, and the rest show the name in Return of Rome's game data. Its own units and buildings then draw as coloured marks, and the status log says so. **Settings > Advanced** can show a file with the other game's data instead. A file shown that way is read-only, and the status bar says why. Set Game data back to Auto to edit it.

**File > Data Mod** shows an Age of Empires II scenario with a data mod's own units, stats and names. The Players tab lists the mod's civilizations and its age names, which the game shows in play while its own editor keeps the classic ones. DEscape remembers the choice for each saved scenario. A data mod read for the first time is parsed once, which takes 5 to 25 seconds, with its progress on the right of the status bar; the map stays usable meanwhile. A mod that differs from what DEscape measured on the game's own data still loads: those objects are drawn simplified or left out. The status log under the map says once what is drawn differently, with counts and example names, and what you can do about it where there is anything; your scenario is saved as usual. The technical list, for a bug report to the mod's author, is in DEscape's cache folder, at the path the status log names. Its own art draws once its art mod is installed and **View > Layers > Mod Art** is on. Unit and building portraits come from the mod's own files first, then from that art mod, then from the game.

## Move around the map

- Drag with the Pan tool, which every mode has, or middle-drag in any tool.
- Zoom with the mouse wheel. **Settings > General** picks whether it zooms around the cursor or the middle of the view, and **Settings > Keybinds** sets what the wheel does with each modifier held.
- Hold a Pan key (the Pan Up, Down, Left and Right rows in **Settings > Keybinds**) to scroll. Keys on the map only work while it has focus, so click it first.
- The Elevation View box on the toolbar picks how the map shows height: Flat (none), Stepped (each tile raised to its height, as blocks) or Sloped (smooth slopes between heights).
- **Settings > Keybinds > Elevation View** can assign a key to each style; all three start unbound and follow the toolbar's choice.
- In Flat, **View > Isometric View (game-style)** switches between the game's isometric look and a plain top-down grid.

[View and Filters](view-and-filters.md) covers what else the map can show or hide.

## Modes

The Mode box at the left of the toolbar picks what the side panel shows and which tools appear. The side panel can float as its own window or dock on the right; see [View and Filters](view-and-filters.md). Each mode also has a command in **Settings > Keybinds**. Pan and Ruler work in every mode; the other tools show only where they apply.

| Mode | For | Page |
|---|---|---|
| View | Statistics about the open file | This page |
| Terrain | Terrain, elevation, cliffs, copying and pasting regions | [Terrain](terrain.md) |
| Units | Selecting, placing, moving and turning units | [Units](units.md) |
| Triggers | Triggers, their conditions and effects | [Triggers](triggers.md) |
| Map Options | Scenario-wide settings and victory | [Map Options](map-options.md) |
| Players | Each player's settings | [Players](players.md) |
| Diplomacy | Who is allied with whom | [Diplomacy](diplomacy.md) |
| Messages | Instructions, hints, victory and defeat text | [Messages](messages.md) |

View mode's side panel shows the file, one player's counts at a time (pick the player in its first row), the eight most common terrains, and technical details. You can select rows and copy them as text ([Keyboard and Mouse](keyboard-and-mouse.md) has the key). The in-game editor has no counterpart to View mode.

The commands that work on the whole map, such as Resize Map, Mirror Map, Find and Replace and Map Analysis, are in [Map Tools](map-tools.md).

## Find a command

**Help > Find Command…** opens a search box over the window. Type part of a command's name and the list narrows to the commands that match, best first; Enter runs the highlighted one exactly as its menu item would, Up and Down move, and Esc closes without running anything. It searches every menu command, the toolbar tools, the mode switches, View > Panels, and your macros, scripts and addon commands.

You need not spell a name out, and some commands answer to other words (symmetry finds Mirror Map). Each row shows the menu the command lives in and its key, so it also teaches you where to find it next time. A command that cannot run right now is still listed, greyed, with the reason under it. With nothing typed, the commands you last ran from here come first. Its key is on the Keyboard and Mouse page.

## What stays in the in-game editor

DEscape never runs a scenario: nothing here fires a trigger, so play-test it in the game. It makes blank maps, not random ones, and has nothing for the in-game editor's Cinematics tab. The elevation tools, **Map > Mirror Map…** and **Map > Resize Map…** need a square map.

## Further reading

- The community [AoE2 Scenario Editor guide](https://ugc.aoe2.rocks/scenarios/) (also **Help > AoE2 Scenario Editor Guide (ugc.aoe2.rocks)**), with its [trigger effects](https://ugc.aoe2.rocks/scenarios/triggers/effects/effects/), [trigger conditions](https://ugc.aoe2.rocks/scenarios/triggers/conditions/conditions/), [XS](https://ugc.aoe2.rocks/general/xs/) and [XS function](https://ugc.aoe2.rocks/general/xs/functions/functions/) references.
- [Scriptable batch edits](https://github.com/Combinebobnt/DEscape#scriptable-batch-edits): edit scenarios from a Python script.
- [XS scripting in DEscape](https://github.com/Combinebobnt/DEscape/blob/main/docs/XS_SCRIPTING.md), including scripts longer than the in-game editor accepts.
- **Help > Release Notes** and **Help > Report a Bug…**.
