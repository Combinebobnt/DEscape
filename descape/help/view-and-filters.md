# View and Filters

The View menu, the Filters button and the look settings change what you see. None of them change the scenario.

## The View menu

The View menu stays open while you tick its entries, so you can switch several in a row. It remembers its choices between launches, except Show sprites and Isometric View, which start on each time.

- **View > Isometric View (game-style)** draws Flat the way the game does: terrain as diamonds and units as upright sprites. Untick it for a plain top-down grid. It is greyed in Stepped and Sloped, which always draw that way.
- **View > Zoom to Native Sprite Size** zooms so one tile spans 96 screen pixels, where unit sprites are drawn at their own size, pixel for pixel. It needs Graphics quality Default or Enhanced in **Settings > Appearance**, and is greyed in top-down Flat. At Enhanced the stop shows the high-resolution art scaled down by half.
- Zooming with the wheel stops at each zoom level's own size on the way past, the native sprite size among them, so the map is drawn there without a second resample and looks sharpest. At Graphics quality Default, zooming in past the native size also reaches a stop where unit sprites are drawn at exactly twice their size, every pixel doubled. Between the native size and that stop, unit sprites (and top-down Flat's unit icons, at any size that is not a whole multiple) are resized smoothly so every pixel keeps an even size, when the native renderer is built.
- **View > Saved Views** keeps nine places on the map, each with its zoom. **Save View** stores the place you are looking at in a numbered slot, and **Go to View** closes the menu and returns to it, in whichever Elevation View is showing. An empty slot reads "(empty)", and **Clear Saved Views** forgets all nine. The commands have no keys until you set them in **Settings > Keybinds**, under Saved Views. Views are kept per scenario file in DEscape's settings, never in the scenario. A new map keeps its views once it is saved, and a file moved or renamed outside DEscape starts without them.
- **View > Show sprites** draws units as their real game sprites instead of coloured marks. It needs the AoE2:DE install path in **Settings > Game**, or for a scenario shown with The Conquerors or HD Edition data, that game's install under **Settings > Advanced > Game data**. Turning it on decodes the sprites once, which can take a few seconds.
- **View > Show Stacked-Unit Badges** puts a count, in Units mode, over every spot where a unit is hidden under another. Grass and other passable eye candy never count. Click the spot repeatedly to cycle through the stack.
- **View > Colour Selection by Owner** outlines selected units in their owner's colour. GAIA and the box you drag keep the Selection colour from **Settings > Appearance**.
- **View > Show Player Cameras** puts a camera on each player's starting view tile, in that player's colour. In Players mode the selected player's camera stands out.
- **View > Show Trigger Overlay** draws the trigger selected in Triggers mode on the map, in every mode: its areas, its locations, and a line with the distance from an area to its destination. The selected condition or effect is drawn strongest.
- **View > Show Trigger-Created Units** draws the units the selected trigger's Create Object and Place Foundation effects would create, see-through on their tiles, with or without the overlay. A created unit faces the way its effect's Facet says, as the arrow under that field shows; a unit with no facet, or a negative (random) one, draws the default facing.
- **View > Show Instruction on Map** draws the selected Display Instructions effect's message over the map, in Triggers mode only, sized and placed as the game draws it. On by default.
- **View > Show Objectives on Map** draws the game's objectives box over the map's top-right corner, where the game draws it, in Triggers mode only. It matches the Objectives panel's Preview On map ([Triggers](triggers.md)).

### Range Rings

- **View > Range Rings > Selected Buildings** circles each selected building's attack range, in Units mode.
- **View > Range Rings > Trigger Changes** adds a dashed ring for each trigger that changes a selected building's range, as if that trigger fired once. Open Triggers mode once first so the triggers are read.
- **View > Range Rings > All Buildings** circles every building that has a range, in every mode.
- **View > Range Rings > Selected Map Revealers** and **View > Range Rings > All Map Revealers** circle the area a map revealer reveals.
- **View > Range Rings > Selected Auras** and **View > Range Rings > All Auras** outline the area a hero's aura reaches, and that of other aura units such as the Strategos or the Caravanserai. Some buildings' auras are square. The colour is the Aura ring in **Settings > Appearance**.
- **View > Range Rings > Colour by Owner** draws each ring in its owner's colour.

No technology effects are applied (the Inspector's Range with technologies line lists them, see [Units](units.md)), and siege units get no ring. Auras ignore trigger changes, and only the auras the game shows are drawn.

### Distance Ticks, Grid and Footprint Outlines

- **View > Distance Ticks > Show** draws ruler ticks just outside the map border, numbered, with each edge marked X or Y for the axis it measures. Pick **View > Distance Ticks > Every 4 tiles** or **View > Distance Ticks > Every 5 tiles** for the spacing.
- **View > Grid > Show** draws a line on every tile boundary, with a stronger line every 2, 4, 8 or 16 tiles (**View > Grid > Stronger line every 4 tiles** and its neighbours). **View > Grid > Follow Terrain Elevation** drapes the grid over raised ground in Stepped and Sloped. With it on, and always in Flat, the grid is part of the map: units stand over it and nearer high ground hides the lines behind. Line blend and thickness are in **Settings > Appearance**.
- **View > Footprint Outlines > Show** outlines the tiles each unit occupies, which helps where two buildings share an edge or sprite art hides the ground. Pick which units get one: Multi-tile objects, All buildings, Units only or All units. Merge tiles draws one outline per footprint, and Colour by Owner uses each owner's colour.

### Layers

**View > Layers** turns whole kinds of drawing on or off:

- Terrain Textures: off, each tile is its flat terrain colour.
- Terrain Blending: tiles blend into higher-priority neighbouring terrain, and a tile's layered terrain draws over it and blends with its neighbours as that terrain would.
- Farm Terrain Overlay: a farm's footprint draws as farm terrain in its owner's colour.
- Small Trees: trees at 60% size, so the tiles around them stay readable.
- Hero Glow: a gold outline round hero units, as in the game.
- Fish Outlines: a ring round every fish, so they are easy to find on the water. A deep-water fish, dolphin or whale is ringed round its whole footprint. Fish the Filters hide get no ring, and the colour is set in **Settings > Appearance**. The ring also shows round Place Unit's and the Unit Brush's preview when a fish is picked.
- Translucent Walls: see-through walls and gates, at the opacity set in **Settings > Appearance**.
- Mod Art: the art your enabled cosmetic mods ship, plus any mod disabled in the game that you tick in **Settings > Mods**, which lists them all. With a data mod picked in **File > Data Mod**, it also draws that mod's own units and terrains from its art mod; the status log names any art file nothing provides. The data mod's unit and building portraits come from the same mods. Mods are AoE2:DE's, so the row is greyed on a scenario shown with The Conquerors or HD Edition data.
- Colour Mood: on by default. The preview follows the scenario's colour mood (Map Options), approximating the game's brightness and tint but not fog, bloom, shadows or the water definition. DEscape's own overlays keep their colours. To see a mood a trigger would set, pick it in Map Options, look, then undo.

A greyed layer has nothing to do in the current view, and its tooltip says why.

### Panels

The side panel, the status log, the minimap and Trigger Details can leave their places. Drag any of them by its title bar to float it as its own window, say on a second monitor so the map gets the whole main window. Drag a floating one back onto an edge of the main window to dock it there: the left or right edge for the side panel, any edge for the others. Drop one onto the middle of another to put both in tabs. The side panel's title names the current mode. In every mode, the line at the bottom of the side panel describes the tile under the cursor: its coordinates, terrain and elevation. Widen the panel if the line is cut short.

**View > Panels** shows or hides the Editor Panel, the Status Log and the Minimap; the close button on a title bar hides it too. Switching mode brings a hidden side panel back, in front of any panel it shares tabs with. **View > Panels > Trigger Details** shows or hides the selected condition or effect's fields in Triggers mode, the only mode that shows them; switching to Triggers mode brings it back and to the front ([Triggers](triggers.md)). **View > Panels > Objectives** shows or hides the Objectives panel, also in Triggers mode only, in a tab behind the Status Log by default; closed there, it stays closed until you show it again or restart DEscape. **View > Panels > Reset Layout** docks the side panel on the left with Trigger Details under it and the log under the map again with Objectives behind it, closes the minimap (it reopens right of the log), and brings back a toolbar hidden from the right-click menu. DEscape remembers where all five are between launches; a panel left on a monitor that is gone comes back on a live one.

**View > Panels > Minimap** shows or hides a panel, closed by default, that shows the whole map, one dot per tile, in the main view's orientation: a diamond in the isometric views, a square in Flat top-down. Terrain takes each texture's average colour once that texture has loaded, and units are drawn over their footprint, trees dark green, resources in their own colour and everything else in its owner's colour; units the Filters hide are left out, and so are GAIA's plants, kelp, rocks and other decorations, so the terrain under them shows as in the game's minimap. A white outline marks what the map shows, and in Stepped and Sloped it sits on the ground at elevation 0, as the game's does. Click or drag on the minimap to move the view there. It refreshes shortly after each edit, undo or Filters change, and a brush stroke shows when you let go. Roll the wheel over the minimap to zoom it in or out about the pointer; zoomed in, it scrolls along when the view nears its edge. Right-click it for **Zoom In**, **Zoom Out** and **Fit Whole Map**. The panel can be as short as 64 pixels, so opening it under the map leaves the bottom row's height alone unless the row is shorter than that.

## Filters

The Filters button on the toolbar shows or hides units by kind and owner, in every mode. Its menu stays open while you tick entries: Show GAIA, Show Trees, Show Walls, Show Buildings, Show Eye Candy, Show Obstacles, Show Invisible Objects, Show Garrisoned Units and Show Inactive Units, one entry per player, then All Players, No Players, **Filters > Show All** and **Filters > Hide All**.

Hidden units can't be selected, and the Eraser never erases them, but **Edit > Find and Replace…** still finds them. Show Garrisoned Units starts off, as in the game: a garrisoned unit is stored at its host's position, so showing it stacks it on the host. A unit whose Unit State is anything but Alive or Almost Alive draws faded (with Farm Terrain Overlay on, a farm shows only its outline), and unticking Show Inactive Units hides it. Filters reset at every launch, so a map never opens with units hidden by a choice you have forgotten.

## Themes and fonts

**Settings > Appearance** holds the app's look. Theme picks a preset for the app's menus, dialogs and toolbars: System, Light, Dark, Dim, two high contrast, two Solarized, and Wood and Dark Wood in red, blue, green or purple. The map's own colours never change with it. System, the default until you pick another, follows your computer's light or dark setting (Windows app mode, macOS appearance, or on Linux the desktop's colour scheme or GTK theme name): Wood (red) when light, Dark Wood (red) when dark. It switches when you come back to DEscape, or within seconds, and the line under the combo says what it read. Chrome colours need a fixed theme, so they are greyed out under System. Chrome colours overrides single colours on top of the preset, and picking another preset clears those overrides.

Export theme… saves the tab's look as a `.descape-theme.yaml` file, and Import theme… loads one: theme and chrome colours, UI font, tool overlay colours and opacities, label sizes, badge position, grid look, and how the Triggers panel marks trigger status, with its two colours. Graphics quality, preloading, the elevation heights, wall opacity, pan speed and toolbar buttons are not part of a theme file, though a settings file from **Settings > General** carries them with the rest of your preferences. Export refuses a `mods/subscribed/` folder, and will not replace `config.yaml` or the import files kept beside it.

UI font sets the font and size of menus, dialogs, panels, toolbars and the status log; Reset to default goes back to the platform's. Text drawn on the map keeps its own sizes, set by Ruler label size and Distance ticks label size. Toolbar buttons shows the tools as icons, text, or both.
