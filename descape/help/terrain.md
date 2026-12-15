# Terrain

Terrain mode paints the ground: terrain types, elevation, cliffs and the layered terrain drawn over a tile. Pick a tool on the toolbar, choose a terrain in the panel on the left, and set the tool's options on the Tool Options row under the toolbar. Each drag or click is one undo step.

Where this is in the in-game editor: the Terrain tab (painting, elevation, cliffs, map copy and erase). The map's water look and shore waves are set in [Map Options](map-options.md) here.

## Choosing a terrain

The panel on the left lists every terrain by category, each with a swatch of its ground texture. Type in the filter box to find one by name or number. The List and Grid buttons switch between a list and a grid of swatches; **Settings > Appearance** sets the grid's swatch size. In the grid, click a category heading to collapse it or open it again. Tick "Show unused / moddable terrains" to list the unused, moddable and obsolete terrain slots too. With a data mod picked in **File > Data Mod**, the panel lists the mod's own terrains under its names: in Forest when their trees grow on them, in Water or Beach by the mod's data, else by name, or in Other. **Settings > Mods** can list them in one "Mod terrains" group at the top instead. Forest and snow variants share a ground texture, so their swatches look alike. The line at the bottom of the panel describes the tile under the cursor.

## The tools

- **Draw** paints the picked terrain under the brush. Drag to paint a trail.
- **Spray Can** sprays a random scatter of the picked terrain under the brush. Hold the button to spray; holding still fills it in, and a quick pass leaves it sparse. Right-drag sprays the same way.
- **Paint Can** fills the connected area of matching terrain with one click. Clicking an area that already has the picked terrain clears its layered terrain.
- **Draw Line** paints a straight line as you drag. Hold Shift to snap it to one of 16 directions.
- **Draw Rectangle** paints a rectangle, Filled or Outline. Hold Shift to make it a square.
- **Replace Brush** paints the picked terrain under the brush, but only over tiles that match the one you press on, and leaves every other tile alone: paint Dirt over a meadow's Grass without touching the Forest or Water running through it. The tile under the cursor at the press is the one matched, even where an outline brush leaves it unpainted. It matches as Paint Can does, by the tile's own terrain and not by how blending draws it. Right-drag does the same.
- **Clone Stamp** copies one part of the map onto another. Ctrl+click the tile to copy from, then drag where the copy should go: the brush paints the terrain, layered terrain and height found at the same offset from the cursor, and a dashed outline shows the tiles it is copying. The offset stays for every later drag until the next Ctrl+click. Each drag copies the map as it was when you pressed, so a copy that overlaps its own source never copies what it just painted. Where the source runs off the map, nothing is painted. Objects are not copied: **Edit > Copy Region** and **Edit > Paste Region** carry those. Right-drag does the same.
- **Text** writes lettering in the picked terrain: type the text in the box on the Tool Options row, and an outline on the map shows the tiles it will cover, centred on the cursor. Click to write it; **Edit > Undo** takes it back. Enter or Esc in the box returns the keys to the map, and Undo while the box has the keys undoes the typing, not the map. Letters outside the built-in font (plain ASCII) are left out, and the Status Log names them.
- **Elevate** raises the ground under the brush by one level. Right-drag, or Shift+drag, lowers it.
- **Set Elevation** sets the ground under the brush to the Level on the Tool Options row, 0 to 15.
- **Cliff**, **Eraser** and **Select** are described below.
- **Eyedropper**: click a tile to load its terrain into the panel and its height into Level. With Target on Layer it picks the tile's layered terrain. Tick **Switch back after a pick** on the Tool Options row to return to the tool you used before the Eyedropper once a pick changes something; Ctrl+click picks and stays.

Pan and Ruler work in every mode; see [Keyboard and Mouse](keyboard-and-mouse.md).

Draw Line and Draw Rectangle show the shape while you drag and paint it when you let go. Right-click or Esc cancels the drag.

When you change a tile's height, the tiles around it rise or fall with it, so no step between neighbours is more than one level. Raising with an outline brush fills holes up to two tiles wide. Elevate, Set Elevation, pasting elevation and cloning elevation work on square maps only.

## Tool options

The controls on the Tool Options row keep what you set until you close DEscape, Trees and Eye candy included. **Settings > Tools** sets what they start at ([Settings](settings.md)).

- **Target** (Draw, Spray Can, Paint Can, Draw Line, Draw Rectangle, Replace Brush, Text) picks which terrain a tool writes. Terrain paints the base terrain and clears any layered terrain on the tile. Layer paints the layered terrain drawn over the base, like the in-game Layering Mode. Clear layer removes it. Target is hidden for a file that stores no layered terrain. For Paint Can and the Replace Brush it also sets what matches: on Terrain a tile matches by its base terrain alone, on Layer and Clear layer by its base and layered terrain together.
- **Auto beach** (Draw, Draw Line, Draw Rectangle, Text) lays a beach shoreline between water and the terrain your stroke paints. Pick the beach terrain (Auto matches the land's climate) and its width, 1 to 3 tiles. Painting a beach, bridge or non-navigable shore lays none. The Replace Brush has no Auto beach: a shoreline would paint tiles that don't match.
- **Trees** and **Eye candy** (with Target on Terrain, and for the Clone Stamp with its Terrain ticked) place the matching GAIA trees on forest terrain, and the grass tufts and underbrush a terrain carries, like the in-game Eye Candy option. Painting another terrain over the tile removes them.
- **Flow** and **Hardness** (Spray Can) set how fast a held spray fills in, and how much of the brush, from its centre out, sprays at full strength; the rest fades towards the edge, which still fills in if you hold long enough. Each stroke scatters differently.
- **Scale**, **Direction** and **Bold** (Text). Scale, 1 to 8, sets how many tiles each pixel of a letter covers. Direction In-game view makes the text read left to right in the isometric views, as the game's camera shows the map; in Flat with Isometric off the same tiles look turned. Tile grid runs the text along the tile rows: it reads normally in Flat with Isometric off and along a diagonal in the isometric views. Either way the tiles written are the same in every view. On a hill the letters lean with the ground, as anything painted there does. Bold thickens each letter by one pixel.
- **Flood** (Replace Brush) is Global or Contiguous. Global replaces every matching tile the brush passes over. Contiguous replaces only the matching tiles connected to the one you pressed on, so a patch of the same terrain cut off by another stays as it is even under the brush.
- **Terrain** and **Elevation** (Clone Stamp) choose what a drag copies: the terrain with its layered terrain, the height, or both. With Elevation, the ground around the copy rises or falls just enough that no step between neighbours is more than one level, so a copied hill keeps its shape. Elevation works on square maps only, and not in compatibility mode, where the Clone Stamp copies terrain only. If the map already holds a step of more than one level at the source or beside the copy, the copy can keep it and the Status Log says so; **Tools > Map Analysis…** lists such steps ([Map Tools](map-tools.md)).

### The brush

Draw, the Spray Can, the Replace Brush, the Clone Stamp, Elevate, Set Elevation, Draw Line, the Eraser and Draw Rectangle's Outline paint through a brush. Size runs from 1 to 9 tiles. Shape is Square, Circle, Rounded square, Square outline, Circle outline, Plus, or one of two lines along the tile axes (diagonal in the isometric views). An outline shape adds a Thickness.

The mouse wheel's brush size binding and the Increase Tool Value and Decrease Tool Value commands step the size. Where a tool has no brush, those two commands step Level instead. [Keyboard and Mouse](keyboard-and-mouse.md) shows their current keys.

## Cliffs

The Cliff tool's options pick a Cliff family, a Piece and a Frame, with a preview beside them, and a Facing. Hovering the map shows what a click would place.

- Click to place one piece, centred on the tile.
- Drag to lay a connected run in the picked family. With Facing on Front, a straight run shows the rock face whichever way you drag it, as in the game; a run keeps its face on one side through its turns, so a leg turned the other way can come out as the low back ridge. The face goes on the side that makes the run's first leg of two or more pieces the rock face, so a diagonal staircase faces the same way however the drag starts. Start the drag on an existing cliff to continue it as one wall; the piece it joins is reshaped to fit where the family allows.
- Facing on Back lays the low back ridge instead, the other side of the same run. The Rotate commands of **Edit > Rotate Selection** and the mouse wheel's rotate bindings flip Facing while the Cliff tool is active, before a drag or during one, and the run being dragged changes at once. A run that starts on or beside an existing cliff keeps the facing that joins it, and the status log says so when that overrides Facing.
- Right-click or right-drag erases cliffs. A run left with one neighbour gets its end cap back.
- A placed cliff removes the trees under it, in the same undo step. Other objects under it stay.

Cliffs belong to GAIA, so unticking **Filters > Show GAIA** hides them.

## Eraser

Drag to remove the objects under the brush that match a ticked entry in the Targets menu: Units, Buildings, Trees, Terrain Overlay (the layered terrain), Invisible Objects and Gaia Objects. Everything ticks those six. Cliffs is a separate tick, because erasing one piece breaks its chain. Objects that Filters hide are never erased, and erasing a building also erases what it garrisons. When you let go, the walls left beside an erased wall or gate reshape to fit their remaining neighbours. A cliff run left with one neighbour gets its end cap back, as with the Cliff tool's right-click. The Eraser works the same way in Units mode.

## Regions: copy, paste and turn

With Select, drag a rectangle to select a region. **Edit > Select All** selects the whole map, and **Edit > Deselect** or Esc clears the region.

A selected region shows small square handles on its corners and edges: drag one to grow or shrink the selection. Nothing on the map changes. On a region drawn small on screen only the corner handles show, and on a tiny one none do; zoom in to get them back.

**Edit > Copy Region** copies the region's terrain, elevation and units. **Edit > Paste Region** pastes them at the tile under the cursor, as one undo step. While Select is the tool, the Terrain, Elevation and Units ticks on the Tool Options row choose what a paste writes.

A region copied from an Age of Empires or Age of Empires: Definitive Edition scenario shown with Return of Rome's data pastes only into a Return of Rome scenario, with the terrain and objects it showed; objects with no match are left out, and its walls always take the shape their new neighbours give them.

A region you have just pasted stays live until your next edit:

- Drag inside it with Select to move it.
- **Edit > Rotate Selection** turns it a quarter turn, and so does the mouse wheel's rotate binding.
- Drag the round knob above it with Select: the outline shows the turn, snapped to quarter turns, and releasing makes it. Esc or a right click during the drag cancels.
- **Edit > Flip Selection** mirrors it across its own edges: **Flip West ↔ North** or **Flip West ↔ South** swaps those two corners, and the region keeps its place and shape.

Walls, gates, bridges, chains, longhouses, blockers and unit facings turn with the block (a bridge's end pieces stay at its ends, and a gate's corner pieces stay on its ends), and pasted walls join the walls they land beside. Each move, turn and flip is its own undo step, and undoing one leaves the paste live where it was, selected, so you can keep moving or turning it from there; Redo steps forward the same way.

A selected region that you did not just paste is flipped or turned in place: **Edit > Flip Selection** mirrors it, and **Edit > Rotate Selection** (any of its turn entries) turns it a quarter turn, as long as no units are selected in Units mode and the Cliff tool is not active (there it flips the cliff Facing). Its terrain, its elevation and the units standing on it move together, and the units stay the same units, so triggers that name them still work. A region that is not square turns about its own centre: the tiles it no longer covers keep what they had, and the selection follows the turned rectangle. Ctrl+drag inside the region to move it the same way, and once you have flipped, turned or moved it a plain drag inside moves it too: the tiles it leaves keep their terrain and elevation, and walls it carries join their new neighbours, reshaping the walls beside where they left and landed. Its units stay the same units, and a move onto another unit is refused unless Free placement is ticked. A run of flips, turns and moves is one undo step; press Enter to keep it, or Esc to put the region back as it was. A macro does not record a run of flips and turns that includes a move. The turn or move is refused if part of the region would leave the map, on a map that is not square, or where the file's terrain can't be edited. The mouse wheel's rotate binding still turns only a just-pasted region; the round knob above the region turns it in place too.

Copied regions are kept in **Edit > Clipboard History…** (saved for good with **Edit > Save as Prefab…**), and **Edit > Scatter Units in Region…** fills a region with objects; both are in [Map Tools](map-tools.md).

## Not in DEscape yet

- A paste keeps every unit's owner. The in-game Map Copy can hand pasted units to another player; here, use Convert in [Units](units.md) mode afterwards.
- Rotate never turns a placed cliff, so an existing cliff keeps its frame; with the Cliff tool active it flips the next run's Facing instead. Pick the Frame before you place the piece.
- Elevation edits need a square map.
