# Macros

A macro records a run of terrain and unit edits so you can repeat it somewhere else: raise and paint the same hill at several spots, ring it with cliffs, or run the same cleanup on sibling maps. It records what you did, not the tiles it produced, so an Elevate step raises whatever ground is under it, and a Draw step's beaches and trees fit the new spot.

## Recording

**Tools > Record Macro** starts a recording on the open map; the status bar counts its steps. Choose it again to stop and save it; Cancel there keeps it recording. A recording also stops, and offers to save, when you open, close or create a map, resize it, or switch game data, since what it recorded belongs to that map. Quitting while recording asks too, and Cancel there keeps DEscape open and the recording running.

These edits are recorded, each as one step:

- the Terrain mode tools Draw, Spray Can, Replace Brush, Clone Stamp, Paint Can, Elevate, Set Elevation, Draw Line and Draw Rectangle, with the terrain, Target and Tool Options each one used;
- **Place Unit** clicks, at the point each unit landed, Place Unit wall drags, **Unit Line** and **Unit Shape** drags, and the Units mode brushes Unit Brush, Convert and Eraser, with the object, Owner, facing and Tool Options each one used, and for Convert, the Eraser and Cliff the **Filters** menu's view, since they reach only the units it shows;
- Cliff, placing and (with the right button) erasing, with its family, piece and frame;
- a region drawn with Select, **Edit > Select All** and **Edit > Deselect**. Deselect stays available while recording, so a macro can start from no selection;
- **Edit > Scatter Units in Region…** placing new units in the selected region, with the object, Owner and every setting the dialog had. The step scatters in whatever region is selected when it runs: the one an earlier step selected, or yours. A scatter around the selected units, or one that moves them, is not recorded;
- **Flip Selection** and **Rotate Group** on the selected region, as one step for each run of flips and turns, holding where they ended up. If that end place does not fit the map the run lands on, the run stops, even where a single turn on the way would fit. Like Scatter, the step acts on whatever region is selected when it runs. Flipping or turning selected units in Units mode is not recorded;
- **Map > Mirror Map…**, with the symmetry, source slice and every box the dialog had when you applied it. It mirrors the whole map, wherever the run lands, and plans afresh on the map it runs on, so a mirror that map refuses (an elevation seam, a unit in the way) stops the run. A preview you took back, a cancelled dialog, or a mirror that changed nothing is not recorded;
- **Edit > Find and Replace…**'s Objects tab, when Delete, Replace or Change owner acts on every object the search found: the step holds the search and the action, and a run searches again on the map it lands on and acts on everything it finds there (finding nothing, or only objects the action already left as it would, changes nothing; an action that every found object refuses, such as a delete a garrison blocks, stops the run). A search limited to an area moves with the macro like any other position. An action on objects you picked out of the results by hand, a Replace that also retargets trigger effects, and the Triggers tab are not recorded;
- a field you set in Map Options, Players (Number of Players and AI Personality included), Diplomacy or Messages, one step per field, holding the value you set. **Disabled Objects…** is one step for each list you changed, and Point of View one for each coordinate, so a camera set from the view lands on the same tile wherever the run lands. A run sets the field the way the panel does, and a field that already holds the value changes nothing. A field the map it runs on holds read-only or does not have, a Point of View off that map, or an AI Personality not in its AI folders stops the run before it starts. Personality keeps the choice you picked from the list, so "the file's own" sets each map back to its own AI.

Undo and Redo while recording take steps out of the recording and put them back, and a new edit after an Undo drops the undone steps, as it drops the redo. Edits a macro cannot record (a Place Unit click that puts the object inside another unit, moves and other edits to selected units, trigger edits including Map Options' trigger execution order, Swap Players, paste) still happen, and the save prompt lists them under "Not recorded".

## Saving

When a recording stops, the save prompt shows its steps. Give it a title (a blank title keeps the "Macro N" it offers) and choose where it runs:

- **At the hovered tile**: the low corner of everything it touched lands on the tile under the mouse, or on the selected region's corner when the mouse is off the map, as Paste does.
- **Where it was recorded**: on the same tiles every time, for a fix that belongs to one place or for maps of the same size.

A title another macro already has asks whether to replace that macro. Discard throws the recording away, and a recording with no steps saves nothing. Macros are files in a macros folder beside your settings, one per macro, shared by every map you open.

## Running

**Tools > Run Macro Here** runs the current macro: the one you last saved, ran or picked in the manager, else the most recently saved one. It runs at the tile under the mouse, so bind it a key in Settings > Keybinds and press it over each spot. **Tools > Macros** lists every saved macro; choosing one runs it the same way and makes it the current macro.

A run is one undo step, labelled with the macro's title, so **Edit > Undo** takes the whole run back. Before changing anything, a run refuses with the reason in the status bar when the macro would reach past the map's edge, when it uses a terrain this game data cannot show, when it was recorded with another game's data, or when a tool it uses is not available on this map. Those checks read the map as it is before the run, so a macro that raises Number of Players and then places units for a new player is refused: run the two parts as separate macros. A Macros row that cannot run here is greyed out, and its tooltip says why. A run that would change units, or plant Trees or Eye candy, on a file whose units are read-only stops when it starts, after the warning a hand edit there shows; a hand edit paints the terrain and skips the trees, so record such a macro with Trees and Eye candy off. If a step is refused partway, everything the run had done is taken back. Your own tool, Tool Options, terrain, Target, object, Owner, facing and Filters view come back after a run, and so do the Units list's category, class, search and hidden box and what the inspector showed; the selection is whatever the macro last selected, or yours again when the run was refused.

Random choices, such as the trees Draw plants, the Spray Can's scatter, a Scatter Units in Region with **Random each time** ticked, or a facing with **Random facing/variant** ticked (even one you turned by hand while it was ticked), are rolled again on every run. Walls take their shapes from the walls next to them where the run lands. A Place Unit click or drag, Unit Line or Unit Shape that placed nothing is not recorded, and one that would place nothing where the run lands stops the run.

## Managing macros

**Tools > Manage Macros…** lists your macros with each one's steps. There you can rename or delete a macro, change where it runs, or run it here or where it was recorded. A step whose stored Tool Options this version reads differently is marked: "(default)" for an option the macro was saved without, "(ignored)" for one this version no longer has, and "(clamped)" for a value outside the option's range. Files in the macros folder that cannot be read are listed at the bottom with the reason.
