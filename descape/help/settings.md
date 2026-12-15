# Settings

**Edit > Settings…** opens the Settings dialog. A change shows as soon as you make it. Apply keeps your changes, OK keeps them and closes the dialog, and Cancel puts every setting back as it was when the dialog opened or when you last chose Apply. Reset puts the tab you are on back to its defaults, except the autosave folder on Saving; that shows at once too, and Cancel undoes it. Closing the dialog any other way with changes not applied asks first: Apply keeps them, Discard puts them back, and Back returns to Settings. The install path, the profile folder, Rescan mods and a staged settings import take effect on their own buttons, and neither Cancel nor Reset undoes them. Applied settings are remembered between launches. DEscape keeps its settings in a `config.yaml` file in your user settings folder: `~/.config/DEscape` on Linux, `~/Library/Application Support/DEscape` on macOS and `%APPDATA%\DEscape` on Windows.

Each tab:

## General

- Mouse wheel zoom: zoom around the mouse cursor, or around the middle of the view.
- Trigger section headers: which trigger names head a section in the Triggers panel. A name like `--- Name ---` always does, since it is the shape **New Section** writes. Untick a bare rule (`------`), a leading rule only (`----- Name`) or a single `~` wrap (`~Name~`) to stop counting that shape, or list starting characters of your own, separated by spaces (`>> //` makes `>> Setup` a header titled Setup). They match exactly, capitals included; you can list up to 8, each up to 16 characters. A lone opening bracket is refused, since it would turn every tagged trigger into a header, and so is a run of rule characters such as `--`, which the shape boxes above already cover. The open scenario re-groups at once; the file itself is not changed.
- Double-click a trigger to rename it: on by default. Untick it and a double-click in the Triggers panel only selects the trigger; right-click > **Rename** still renames it. A section header with triggers under it collapses or expands on a double-click either way.
- Recent files kept: how many scenarios **File > Open Recent** lists, from 1 to 50 (10 by default). Lowering it shortens the menu at once.
- On Linux, X11 compatibility on Wayland runs DEscape under XWayland from the next launch. Try it if map drags lag or freeze for seconds at a time; it costs a blurry window under fractional display scaling.
- Settings file: Export settings… saves your preferences as a `.descape-settings.yaml` file, and Import settings… loads one, say on another computer. The file carries the preferences from every tab, the View menu and the panels: keybinds and mouse wheel actions, the look, tool defaults, saving options and the rest. It never carries folder paths (the install, the profile and the autosave folder), your recent files, the New Map dialog's last choices, **File > Data Mod**'s choice for each map, each map's **View > Saved Views**, the window's size and layout, or X11 compatibility on Wayland; those stay as they are on this computer. Export refuses a `mods/subscribed/` folder, and will not replace `config.yaml` or the import files kept beside it.
- An import replaces your preferences rather than adding to them: one the file leaves at its default goes back to the default here too. Import settings… first lists what would change and what would reset. Nothing changes until the next time DEscape starts, so once you confirm the import you can quit DEscape at once or carry on and restart later. Until then a line under the buttons names the file, and Discard cancels the import; if this version of DEscape cannot apply the staged import, the line says so instead. When it is applied, the old `config.yaml` is kept as `config.before-import.yaml` beside it.

## Game

- AoE2DE install path: recommended. Type the game's install folder or Browse… to it, then Load, which checks the path and saves it; Clear forgets it. With an install, terrain draws with its real textures, **View > Show sprites** can draw units as the game does, **File > Data Mod** can read data mods, and Players mode lists the game's AIs. Without one, terrain falls back to flat colours and units to coloured marks. While none is set, a line in the status bar says so from launch, with a link that opens this tab and one that dismisses it for the session.
- AoE2DE profile folder: usually found on its own from the install. It is where Players mode finds custom AIs from your profile and mods, where your mods' art comes from, and where **File > Browse Game Scenarios…** lists scenarios and Open and Save As start. Browse… and Load set it; Use auto-detect forgets your choice and finds it from the install again. Below it is every folder DEscape reads AIs and other content from. A mod disabled in the game's mod list is left out there, though the Mod art list on Mods can still tick its art on, and **File > Data Mod** still offers a disabled data mod.
- Both take effect on their own buttons, so this tab has nothing for Reset to put back.

## Mods

- Mod art list: every mod in the profile the game last used that ships art, in the game's mod order, the top one winning where two ship the same file. Untick a mod to leave it out of **View > Layers > Mod Art**; it stays off even if you reinstall it. A mod disabled in the game's own mod list is listed too, marked "(disabled in game)" and off until you tick it. Ticking it draws its art in DEscape only; the game's mod list is not changed. A mod you enable, disable or reorder in the game while DEscape is open is picked up the next time you open a scenario, turn **View > Layers > Mod Art** on or off, tick a mod here or open Settings, and the status line says so. Personality's AI list follows it too.
- Rescan mods, beside the Mod art list, re-reads every mod folder. Use it after the game updated a mod's own files while DEscape was open, which is not picked up on its own.
- Data mods: Hide unchanged objects in the Units catalog lists only what the data mod picked in **File > Data Mod** adds or changes: new objects, objects it reuses or renames, and objects with other art or stats than the game's own. A note under the catalog counts what is hidden, and an object picked with the Eyedropper shows while it is the pick. Show "(data mod)" after mod-only objects turns that label on or off. List the data mod's own terrains in one group puts every terrain the mod adds or changes in a "Mod terrains" group at the top of the Terrain panel.

## Appearance

Theme, chrome colours, UI font and toolbar buttons are covered in [View and Filters](view-and-filters.md). The rest of the tab:

- Preload neighbouring zoom levels prepares the next zoom levels and the map just outside the view in idle time, so zooming and panning don't stutter. It costs some background work after a map opens, and memory.
- Graphics quality: Potatest, Potato, Default or Enhanced. Enhanced draws large maps at double resolution and, with the game's free Enhanced Graphics DLC installed, uses its high-resolution unit art when zoomed in. The line below the slider says whether the DLC was found. Return of Rome scenarios use Return of Rome's own high-resolution art, with no DLC needed.
- Stepped elevation height: how tall one elevation level looks in Stepped and in Flat with Isometric View.
- Sloped elevation height: the same for Sloped, which keeps its own height. 100% matches the game's own height, and is the default.
- Each height row has a Default button that puts its slider back.
- Pan speed: how fast holding a Pan key scrolls the map.
- Wall opacity: how solid walls and gates look while **View > Layers > Translucent Walls** is on.
- Tool overlay colors: the colours the tools and overlays draw on the map, grouped by what draws them, such as the terrain brush, the unit selection, the ruler, the Select tool's region and the trigger overlay. Each colour has a Default button, and some groups have an opacity slider. The Units group's Refused placement row is the red a refused Place Unit or Move ghost is tinted toward; the cross-hatch on a refused mark is black or white, whichever reads on that colour. Its Garrison placement row is the yellow a Place Unit preview is tinted toward when the click would put the object inside a host; that mark is filled with no cross-hatch.
- Ruler label size, Distance ticks label size and Stacked-unit badge position set the text drawn on the map.
- Draw distance ticks behind elevated terrain: in Stepped and Sloped, the **View > Distance Ticks** ruler is hidden wherever raised terrain covers the map border, so it reads as sitting behind the hills. In Stepped it can hide slightly more of the ruler than the terrain covers. Trees and buildings still draw under the ruler. On a map whose lowest tiles are above elevation 0, the terrain sits above the border all along the top two edges, so the ruler there is hidden as deep as that lowest height.
- Favorite star: how the Units catalog and the Favorite Objects window mark a favorite. Gold has a dark outline so it reads on light themes; Black and white is white on dark themes and black on light ones (in Grid, a white star on the dark disc). Theme files carry it.
- Terrain grid swatch size: how big each swatch is when Terrain mode's terrain picker shows a grid.
- Trigger Details under the map: how Triggers mode's Trigger Details lays out when docked above or below the map. Game layout puts each field where the game's trigger editor does; Compact columns keeps the form's order in columns that fit the panel's height ([Triggers](triggers.md)).
- Grid line blend and Grid thickness: how **View > Grid** looks. Left of the middle, blend darkens the terrain under the lines towards black; right of it, it lightens it towards white; in the middle the lines are invisible.

### Trigger status

**Settings > Appearance > Trigger status** sets how the Triggers panel marks each trigger, condition and effect as complete or missing something: Colour, Tick and cross icons, Colour and icons, or Off. Unticking Mark triggers that pass leaves only the problems marked. Colour section rows colours a section's own row by its own conditions and effects. The two swatches change the Complete and Something missing colours.

The icons sit in their own column between ID and Trigger, so the names line up, and a section with no conditions or effects shows a dash there. What counts as complete is in [Triggers](triggers.md).

### Condition and effect details

**Settings > Appearance > Condition and effect details** sets how the Triggers panel's Detail column reads:

- **Detail view**: Readable sentences, or Raw fields (`attribute=value` pairs).
- **Sentence style**: Short (`P2 to P1, visible`, the default) or Full (`P2 sees P1 as visible`).
- **Player text**: `P2`, `P2 - Name` or `Name`. **Player colour** shows the player's colour as a box before it, as its text colour, both, or not at all.
- **Flags that are off** adds them, as in `not forced`. **Ids after names** adds the id, as in `Castle #82`.
- **Shorten text to** cuts quoted text at that many characters; Never keeps it whole.
- **Colour tags** draws quoted text after a colour tag such as `<AQUA>` in that colour, or shows the tags as written.
- **Placed object ids** adds a placed object's own id, as in `P1 Archer #500`.
- **HP on heal and damage** reads `5 HP to P1 Archer` rather than `5 to P1 Archer` on Heal Object and Damage Object.
- **List selected** sets how many ids several selected objects list, as in `5 selected objects (#500, #501, …)`; Count only shows just the count. They take their owner's colour when they all have one.
- **Objects and area** sets what an effect with both selected objects and an area shows: the selected objects (the default), the area, or both with either first.
- **Links in the Detail column** turns the coordinate, object and trigger name links on or off.

The Preview shows sample rows as you change them, and **Reset to Defaults** puts every option back.

## Tools

**Settings > Tools** sets what each control on the Tool Options row starts at when you launch DEscape: the brush size, shape and outline thickness; Auto beach, the beach terrain and width, Trees and Eye candy; the Replace Brush's Flood; the Spray Can's flow and hardness; the Set Elevation level and whether Draw Rectangle is filled; the Paste Region ticks; the Clone Stamp's Terrain and Elevation ticks; the Text tool's Scale, Direction and Bold; Free placement, Off-grid, Place Unit's Random facing/variant, Walls skip occupied tiles and Moving a gate updates walls; the Eyedropper's Switch back after a pick; the wall the Wall button picks, and the Cliff family, piece, frame and facing; the Unit Brush's density and Random facing/variant; Unit Line and Unit Shape's Shape, Filled, Spacing and Random facing/variant; Convert's sources, the Eraser's targets, and the Edit Area options for trigger areas and locations.

A change on this tab shows on the toolbar at once and, once applied, is kept for every later launch; Cancel puts back both the defaults and the toolbar as they were. A change you make on the toolbar itself lasts until you close DEscape. **Default** on a row puts that option back to DEscape's own default, **Load From Toolbar** makes everything the toolbar shows right now the default, and **Reset All to Defaults** puts every option, and the toolbar, back to DEscape's own defaults, as the dialog's Reset does on this tab; both are pending until you apply them. Changing the Cliff family resets the piece and frame, and changing the piece resets the frame. A wall, beach or cliff the current game data doesn't have shows as Unavailable and is kept until you change it. Target always starts on Terrain.

## Saving

- Autosave on a timer, Autosave every and Keep per document: whether autosave runs, how often, and how many snapshots each document keeps.
- Autosaves go: in the autosave folder, or beside the scenario file. Beside the file falls back to the autosave folder for an untitled document, a `mods/subscribed/` path, a scenario in the game's own profile folder, or a shipped template.
- Autosave folder: Browse… picks one and Use Default goes back to the folder beside `config.yaml`. A `mods/subscribed/` folder is refused.
- Write .bak and .orig backups on save. Saves into the game's own profile folder write both even when this is off.

[Getting Started](getting-started.md) explains saving, autosave and recovering.

## Keybinds

**Settings > Keybinds** rebinds every shortcut and sets what the mouse wheel does over the map. The search box at the top filters the rows by command or key. [Keyboard and Mouse](keyboard-and-mouse.md) shows what you have now.

The Mouse Wheel section comes first, with a row for the wheel alone and one each for Ctrl + Wheel, Shift + Wheel and Alt + Wheel. Each row is one of:

- Zoom.
- Brush size: steps the size in tools with a Brush size box.
- Rotate preview: turns a unit you're dragging with Move, Place Unit's or the Unit Brush's preview, or a just-pasted region.
- Brush size or rotate preview: whichever of the two applies. In the Unit Brush it steps the size.
- Rotate preview or selection: as Rotate preview, and otherwise turns the selected units in Units mode, as the Rotate commands do, unless Place Unit or the Unit Brush has an object to place. It never turns a selected region in place.
- Brush size, rotate preview or selection: as Brush size or rotate preview, and otherwise turns the selected units in Units mode, the same way.
- Pan up / down, or Pan left / right.
- Nothing.

Under the Cliff tool, each of the four choices that can rotate (or step a brush, which the Cliff tool has none of) flips the Cliff Facing instead, once per turn of the wheel, unless a region was just pasted.

Each choice's tooltip says where it applies. Where Brush size or one of the rotate choices has nothing to act on, the wheel does nothing rather than zoom. A modifier combination with no row of its own zooms. Holding Shift or Alt for a tool's own modifier, such as a straight wall run or off-grid placement, also uses that row. Some desktops take Alt + Wheel for themselves.

Below it is a row for every command, grouped like the menus. Click a row's box and press the keys you want. A command that works only in some modes shows them after its name, and its key can also go on a command of another mode, each working in its own. Commands that work in every mode keep their key to themselves. Giving one command a key another has in a mode they share clears it from the other, and the tab says which. Default puts the shipped key back, unless another command has it now in a mode they share, and Clear removes the key.

## Advanced

- Game data: which game's units, names and art draw a scenario. Auto uses the game the file was made for; leave it there unless a file names the wrong game. Any other choice shows every file in that game's data, and a file made for another game opens read-only. It shows on the open scenario at once, and Cancel switches it back.
- Age of Empires (Rise of Rome) install (optional, under Game data): the folder of your own Age of Empires with Rise of Rome, the one holding `language.dll`, `data/` and `data2/`. Set, Auto shows an Age of Empires or Rise of Rome `.scn`/`.scx` file with that game's own units, names, art and terrain, read-only, unpacked once into DEscape's cache the first time one opens; unset, those files show with Return of Rome data, each object matched to its Return of Rome counterpart by a built-in table, with trees and rocks drawn in varied looks. It has no unit portraits, and the game's blended edges between terrains are not drawn. Load checks and saves it, Clear forgets it.
- Age of Kings / The Conquerors install (optional, under Game data): the folder of your own 1999 game, the one holding `language.dll` and `Data/`. Set, Auto shows that game's scenarios (and UserPatch `.scx2` files, whose format matches some HD Edition `.scx` files too) with its own units, names, art and portraits, unpacked once into DEscape's cache the first time one opens; unset, they show with Age of Empires II data. Load checks and saves it, Clear forgets it.
- Age of Empires II: HD Edition install (optional, under Game data): the `Age2HD` folder of your own HD Edition, the one holding `resources/`. Set, Auto shows HD Edition's older-format `.scx` files with its own units, names, art and portraits, gathered once into DEscape's cache; its newer-format files (`.aoe2scenario`, and `.scx` files saved in that format) stay Age of Empires II's, and Game data > Age of Empires II: HD Edition shows one with HD data, read-only. Load checks and saves it, Clear forgets it.
- GAIA-only objects: wild animals, resources and trees can only belong to GAIA, as in the game's editor. Choose whether the Units catalog hides them while the owner is a player, or keeps them listed. Placing one gives it to GAIA either way.
- Right-click an object in the Units catalog: opens a menu to add or remove it as a favorite, or adds or removes its star at once. The Favorite Objects window's right-click always opens its menu.
