# Keyboard and Mouse

In DEscape this page shows your current keys and mouse wheel settings next, read from **Settings > Keybinds** each time you open it, so it stays right after you rebind something. Below them are the gestures you cannot rebind, grouped by where they work. Everything else in the guide names a command rather than its key, and you find the key here. A toolbar or panel control whose command has a key, such as a button, a Mode or Elevation View row or Brush size, also shows that key in its tooltip while the key is live in the current mode.

## Anywhere on the map

- Middle-drag pans, whatever the mode or tool, and also while you pick something on the map.
- With the Pan tool, a left drag pans too.
- The mouse wheel's actions, alone or with Ctrl, Shift or Alt held, are set in **Settings > Keybinds** and listed under Your current keys.
- A double-click counts as two clicks, so on a stack of units it steps down twice.
- Keys reach the map only while it has keyboard focus. If one seems to do nothing, click the map first.
- Esc cancels whatever is in progress, nearest first: a pick on the map, an area drag, a selection handle or knob drag, a line, rectangle or wall drag, a ruler measurement, a unit drag or selection box, a region move or a region drag. Next, a live flip, turn or move of a selection or region goes back to where it started; Enter keeps it instead. With nothing in progress, Esc clears the unit selection under Units mode's Select tool, and otherwise clears the selected region.
- Dropping a `.aoe2scenario`, `.scn`, `.scx`, `.scx2` or `.aoescn` file onto the window opens it.

## Picking on the map

These apply while a trigger field's Set, Pick or eyedropper button, or the Garrison list's Pick from map, is waiting for the map.

- A location takes one click. An area takes a drag, and is set when you let go.
- Picking units: click a unit, and click again to walk down a stack.
- For a trigger field's list of objects (not the Garrison list), drag a box to add every unit it covers; Ctrl+drag adds or removes each of them instead. Each box is one undo step.
- Right-click or Esc cancels the pick, or finishes Pick from map.
- With Edit Area ticked under Pan in Triggers mode, drag the middle of the shown area to move it, or an edge or corner to resize it. With Move ticked too, drag a location's mark to move it, unless the mark is dimmed. Right-click or Esc during the drag cancels it.
- With the Create Objects tool, a left click stamps; a right click does nothing.

## Ruler

- Drag, or click, move and click again, to measure between two tiles. The result stays pinned on the map.
- Right-click cancels a measurement in progress, or removes the pinned ruler whose end is under the cursor. Clear rulers removes them all.

## Terrain mode

- Elevate: right-drag or Shift+drag lowers instead of raising.
- Draw, the Spray Can, the Replace Brush, Set Elevation and the Eraser: right-drag does the same as a left drag.
- Clone Stamp: Ctrl+click sets the source; right-drag does the same as a left drag.
- Cliff: right-click or right-drag erases cliffs.
- Draw Line: hold Shift to snap to one of 16 directions. Draw Rectangle: hold Shift for a square. Both follow Shift as you press or release it during the drag.
- Right-click cancels a line or rectangle drag.
- Select: drag to select a region. Dragging inside a region you have just pasted moves it. Ctrl+drag inside a selected region moves its contents, and once it is flipped, turned or moved a plain drag inside does too. Drag a region's square handle to resize the selection, or the round knob above it to turn it in quarter turns; right-click or Esc during the drag cancels it.
- Paint Can, Text and the Eyedropper ignore the right button.

## Units mode

- Select: a click selects a unit, and a repeat click walks down a stack. Ctrl+click toggles a unit, Shift+click adds one, and a plain click on empty ground clears the selection. A drag draws a box, even from on top of a unit; Ctrl+drag toggles what it covers, Shift+drag adds it. With two or more units selected, under Select or Move, drag a square handle of the box around them to spread or contract them, or the round knob to turn them in quarter turns.
- Move: drag a unit, or a selected unit to move the whole selection. Dropping on a building that can hold them garrisons them; hold Shift to keep it a move.
- Hold Alt as you click with Place Unit, drop with Move, or start a Unit Brush drag, for one off-grid placement. Buildings bigger than 1x1 stay on the grid.
- Arrow keys nudge the selection by a tenth of a tile, Shift+arrow by a whole tile. A selection holding a building bigger than 1x1 moves a whole tile, unless every such building is a gate stepped across its one-tile width. With nothing selected, an arrow key does whatever the Pan commands bind it to.
- Delete deletes the selection, without asking.
- Place Unit with a wall picked: drag to lay a run, and hold Shift for one straight segment in one of 8 directions. Unit Line: hold Shift for a line at an even angle (with a wall, Place Unit's straight segment). Unit Shape: hold Shift for a square, a circle, or a triangle with 45-degree sides. Shift answers at once, without a mouse move. Right-click or Esc cancels any of these drags.
- Eyedropper: a click copies a unit's type, owner and facing or variant; Shift+click copies the type only; a repeat click walks down a stack. With *Switch back after a pick* ticked, Ctrl+click picks and stays on the Eyedropper.
- Convert and the Eraser: right-drag does the same as a left drag. The Unit Brush paints with the left button only.
- Pan: the first click on a unit shows a hint naming the tools that select and move units.

## Triggers panel

- The Move Up and Move Down arrow buttons: a click moves the selection one place, Shift+click five places, and Ctrl+click to the top or bottom. Ctrl wins when both are held.
- Right-click the trigger list for Cut, Copy, Paste, the four Move commands, Renumber IDs to Display Order, Select Section and Select Tag.
- Right-click the conditions and effects for Cut, Copy, Paste, the four Move commands and Select Same Type.
- Double-click a trigger to rename it in the list (**Settings > General** can turn this off). A section header with triggers under it collapses or expands instead.
- Double-click a variable in the Trigger Variables window to rename it. Double-click in the type picker to accept a type.
- Neither list reorders by dragging, and Delete does nothing in them.

## Other panels and windows

- Units catalog: double-click an object, or press Enter, to switch to Place Unit with it.
- Units catalog: right-click an object to add or remove a favorite. With Favorites on, drag a row to reorder them.
- Favorite Objects: click a favorite to pick it, right-click it or press Delete while the list has focus to remove it, and drag a row to reorder.
- Garrison list: double-click a row to select that unit (with **Filters > Show Garrisoned Units** on).
- Facing dial: click to set the facing, drag to turn the unit as you go, scroll to step it once you have clicked it (which sets a facing) or the Rotation box.
- X, Y and Z with several units selected: the arrows, the arrow keys or the wheel move every selected unit by one step.
- Rotation with several units selected: the arrows or the wheel turn every selected unit by one step.
- In a scrolling panel (the editor panel, Trigger Details, the Units Inspector) and in the Settings and Scatter Units in Region dialogs, the wheel over a number box, dropdown or the facing dial scrolls the panel until you click the field. The mouse wheel dropdowns in **Settings > Keybinds** ignore the wheel.
- Text boxes in the trigger form and Messages mode: drag the grip on the bottom edge to change the height in whole lines; double-click the grip to reset it, or use **Reset text boxes** on the Tool Options row to reset them all.
- Filters menu: a click or Space toggles an entry, and the menu stays open.
- Find and Replace results: Space ticks or unticks the highlighted rows, and right-click offers Tick selected and Untick selected. Double-click a row to centre the map on that object (Objects tab) or open the trigger (Triggers tab). Click a type chip to remove it.
- Map Analysis, History and Clipboard History: double-click a row to go to that finding, jump to that point in the history, or make that copy (or, on the Prefabs tab, that prefab) the one Paste uses.
- Disabled Objects: Enter or a double-click moves a row to the other list.
- View mode's stats table: Ctrl+C (Cmd+C on a Mac) copies the selected rows as tab-separated text.
