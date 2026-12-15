"""ViewerWindow's macros (GH #321): the recorder's hooks, a replay that drives
the handlers a hand edit drives, and the session state a run puts back. The
format is macro.py, the step kinds macro_steps.py, the recording
macro_recorder.py.

**The hooks sit at each handler's commit point** (`_macro_note()`), after its
prompts and refusals, and a gesture opens with `_macro_begin()`, so a push no
step claims is counted as unrecorded. While a replay runs the same calls only
set `_macro_hit`: a step whose handler returned without reaching its commit
point was refused, whatever it logged.

**A run is one undo entry and refuses whole.** It folds the history after
every step (`EditHistory.fold_since()`), so a long macro never evicts the
user's older records or its own early ones, and a refusal undoes the one
folded entry and drops the redo. No `_busy` is held: each handler keeps its
own pair, and `_replaying` gates a second run, recording and autosave.

**A long run can be cancelled** (TASK-730). Past MACRO_PROGRESS_DELAY_S a
modal progress dialog shows (macro_progress.py), and the run enters the
event pump guards (`_event_pump_guards()`) until it ends. `_busy` is held only
inside the dialog's own pump, never across a step: the replayed handlers
return early on it. Cancel is read between steps and takes the run back as a
refusal does; a Cancel during the last step is too late, and the run applies.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from descape import (
    debug_log,
    disables_fields,
    find_objects,
    find_text,
    game_dataset,
    games,
    gc_hold,
    legacy_write,
    macro,
    macro_dialogs,
    macro_steps,
    macro_store,
    macro_transform,
    macro_unit_steps,
    mirror_dialog,
    mirror_tools,
    option_fields,
    place_rotation,
    player_fields,
    region_transform,
    scatter_dialog,
    scenario_compat,
    settings,
    shape_tools,
    terrain_catalog,
    terrain_target,
    tool_options,
)
from descape.edit_history import HistoryMoveFailed
from descape.macro_progress import MacroProgress
from descape.macro_provenance import StepProvenance, extract, records_since, tag
from descape.macro_recorder import Recording
from descape.messages_fields import MESSAGE_FIELDS
from descape.players_panel import STORED_PERSONALITY
from descape.render_units import NON_BUILDING_SPAN
from descape.terrain_palette import name_for_terrain_id, tile_span
from descape.unit_filter import UnitFilter
from descape.viewer_common import _TOOL_LABELS, brush_applicable
from descape.viewer_options import _EXEC_ORDER_FIELD

_MODIFIER_FLAGS = {"shift": Qt.ShiftModifier, "ctrl": Qt.ControlModifier, "alt": Qt.AltModifier, "meta": Qt.MetaModifier}
_ELEVATION_TOOLS = ("elevation", "set_level")


@dataclass(frozen=True)
class MacroOutcome:
    """A run's result: whether it changed the document, its status line, and whether it was refused or
    cancelled. A cancel whose take-back undo failed is both, as a refusal's would be refused."""

    applied: bool
    message: str
    refused: bool = False
    cancelled: bool = False


@dataclass(frozen=True)
class _Session:
    """What a run changes on the way and puts back afterwards."""

    mode: str
    tool: str
    options: dict
    terrain_id: int
    target_index: int
    clone: tuple
    eyedropper_return: str | None
    region: tuple | None
    pick: tuple
    owner: int
    place_rotation: place_rotation.PlaceRotation
    place_roll_const: int | None
    unit_filter: UnitFilter
    selection: tuple


def _transform_paths(element: str) -> list[tuple[str, ...]]:
    """Every shortest run of Flip and Rotate Group steps whose lift composes to `element`."""
    moves = (region_transform.ROTATE_CW, region_transform.ROTATE_CCW, region_transform.FLIP_WEST_NORTH, region_transform.FLIP_WEST_SOUTH)
    layer, seen = {"id": [()]}, {"id"}
    while element not in layer:
        reached: dict[str, list[tuple[str, ...]]] = {}
        for current, paths in layer.items():
            for move in moves:
                after = mirror_tools.compose(move, current)
                if after not in seen:
                    reached.setdefault(after, []).extend((*path, move) for path in paths)
        if not reached:
            raise ValueError(f"{element!r} is not a Flip and Rotate Group element")
        seen |= reached.keys()
        layer = reached
    return layer[element]


def _span_inside(shape: str, data: dict, map_size) -> bool:
    """Whether a shape step's snapped span is on its recorded map, so nothing was clipped there."""
    ax, ay, ex, ey = shape_tools.snapped_span(shape, tuple(data["span"]), "shift" in data.get("mods", ()))
    width, height = map_size
    return all(0 <= x < width for x in (ax, ex)) and all(0 <= y < height for y in (ay, ey))


def _mod_names(modifiers) -> list[str]:
    return [name for name, flag in _MODIFIER_FLAGS.items() if modifiers & flag]


def _modifiers(names) -> Qt.KeyboardModifiers:
    flags = Qt.KeyboardModifiers()
    for name in names:
        flags |= _MODIFIER_FLAGS[name]
    return flags


class _ViewerMacrosMixin:
    """ViewerWindow's macros (viewer.py's docstring has the split's rules)."""

    # -- Recording ----------------------------------------------------------

    def start_macro_recording(self) -> bool:
        """Starts a recording on the open map; False when there is none, a run is going or one is already recording."""
        if self.scenario is None or self._replaying or self._macro_recorder.is_recording:
            return False
        mm = self.scenario.map_manager
        self._macro_recorder.start(
            self.edit_history, self._file_game_dataset(), self._file_is_legacy(), (mm.map_width, mm.map_height)
        )
        self._update_tool_enabled()
        self._macro_changed()
        return True

    def stop_macro_recording(self):
        """Ends the recording and returns it (macro_recorder.Recording), or None when none was running."""
        if not self._macro_recorder.is_recording:
            return None
        recording = self._macro_recorder.stop()
        self._update_tool_enabled()
        self._macro_changed()
        return recording

    def macro_stop_and_prompt(self, cancellable: bool = False) -> bool:
        """Ends a recording with its save prompt (the map it belongs to is
        going, or Record Macro stops it). False only when a `cancellable` prompt
        (a quit, or Record Macro's stop) was cancelled, which keeps the recording running."""
        recorder = self._macro_recorder
        if not recorder.is_recording:
            return True
        if cancellable and recorder.step_count:
            if not macro_dialogs.prompt_save(self, recorder.peek(), cancellable=True):
                return False
            self.stop_macro_recording()
            return True
        macro_dialogs.prompt_save(self, self.stop_macro_recording())
        return True

    def _macro_changed(self) -> None:
        """The recording's step count moved: the status-bar label follows, once it exists."""
        label = self.macro_status_label
        if label is None:
            return
        recorder = self._macro_recorder
        label.setVisible(recorder.is_recording)
        count = recorder.step_count
        label.setText(f"Recording macro: {count} step{'' if count == 1 else 's'}")

    def _macro_history_changed(self) -> None:
        """EditHistory.on_change, through _on_history_changed(): the recording follows undo and redo."""
        with self._macro_capture("history"):
            self._macro_tagger.on_history_change(self.edit_history)
        if self._macro_recorder.is_recording:
            self._macro_recorder.on_history_change()
            self._macro_changed()

    def _macro_begin(self) -> None:
        """A hooked handler's entry: what was pushed since the last gesture and not claimed is unrecorded."""
        if not self._replaying:
            self._macro_recorder.begin_gesture()
            with self._macro_capture("begin"):
                self._macro_tagger.begin_gesture(self.edit_history, self._region)

    def _macro_note(self, kind: str, tag_region=None, **fields) -> None:
        """A hooked handler reached its commit point. A tool step takes the tool's state as it is now.
        `tag_region` stands in for the region the gesture began with, in its History tag."""
        if self._replaying:
            self._macro_hit = True
            return
        if not self._macro_recorder.is_recording:
            with self._macro_capture("tag"):
                if macro_steps.STEP_KINDS[kind].tool_step:
                    fields = {**self._macro_tool_fields(), **fields}
                self._macro_tag(kind, fields, tag_region)
            return
        if macro_steps.STEP_KINDS[kind].tool_step:
            fields = {**self._macro_tool_fields(), **fields}
        self._macro_record(kind, fields, tag_region)

    @contextlib.contextmanager
    def _macro_capture(self, what: str):
        """Capture with no recording running never disturbs the edit: a raise leaves its record untagged."""
        try:
            yield
        except Exception as e:  # noqa: BLE001 - an untagged record is the whole cost
            debug_log.log(f"Macro capture ({what}) skipped: {type(e).__name__}: {e}")

    def _macro_tag(self, kind: str, fields: dict, region=None) -> None:
        """Tags the records this gesture pushed with its steps so far (macro_provenance.py)."""
        mm = self.scenario.map_manager
        self._macro_tagger.note(
            kind,
            fields,
            self._file_game_dataset(),
            self._file_is_legacy(),
            self._macro_data_epoch,
            (mm.map_width, mm.map_height),
            region,
        )
        # The push already refreshed the History window, before this tag existed.
        self._refresh_history_dialog()

    def _macro_record(self, kind: str, fields: dict, tag_region=None) -> None:
        """A handler has already pushed its edit, so a step the format refuses is logged, never raised."""
        with self._macro_capture("tag"):
            self._macro_tag(kind, fields, tag_region)
        try:
            self._macro_recorder.note(kind, fields)
        except macro.MacroError as e:
            self._log_status(f"Macro recording: this edit was not recorded ({e})", level=debug_log.WARNING)
        self._macro_changed()

    def _macro_step(self, kind: str, **fields) -> None:
        """A gesture that is its own commit point (a region, Select All, Deselect)."""
        self._macro_begin()
        self._macro_note(kind, **fields)

    def _macro_region_step(self, region) -> None:
        """A Select drag's region, or its Escape-clear, which is a Deselect."""
        if region is None:
            self._macro_step("deselect")
        else:
            self._macro_step("region", region=list(region))

    def _macro_tool_fields(self) -> dict:
        tool = self._current_tool
        values = self.tool_option_values()
        fields = {
            "mode": self.mode,
            "tool": tool,
            "options": {name: values[name] for name in macro_steps.option_names_for(tool) or ()},
            "picks": {},
        }
        picks = fields["picks"]
        if tool in macro_steps.TERRAIN_PICK_TOOLS:
            picks.update(terrain_id=self.terrain_panel.terrain_id(), target=self._terrain_target())
        if tool in macro_steps.OBJECT_PICK_TOOLS:
            state = self._place_rotation
            picks["object_id"] = self.units_panel.pending_pick()
            picks["place_rotation"] = {"facing": state.facing, "variant": state.variant, "variant_const": state.variant_const}
        if tool in macro_steps.OWNER_PICK_TOOLS:
            picks["owner"] = self.units_panel.owner_id()
        if tool in macro_steps.FILTER_PICK_TOOLS:
            picks["unit_filter"] = self._macro_filter_pick()
        return fields

    def _macro_filter_pick(self) -> dict:
        """The Filters menu's view as a step's `unit_filter` pick."""
        view = self._unit_filter
        players = None if view.players is None else sorted(view.players)
        return {**{name: getattr(view, name) for name in macro_steps.FILTER_FIELDS}, "players": players}

    def _macro_stroke_start(self, button) -> None:
        self._macro_begin()
        tool = self._current_tool
        if self._replaying or tool not in macro_steps.STROKE_TOOLS:
            return
        if not self._macro_recorder.is_recording:
            with self._macro_capture("stroke"):
                self._macro_open_stroke(tool, button)
            return
        self._macro_open_stroke(tool, button)

    def _macro_open_stroke(self, tool: str, button) -> None:
        fields = self._macro_tool_fields()
        if tool in macro_steps.BUTTON_TOOLS:
            fields["button"] = "right" if button == Qt.RightButton else "left"
        self._macro_recorder.open_stroke(fields)

    def _macro_stroke_event(self, tiles, modifiers) -> None:
        recorder = self._macro_recorder
        if not recorder.stroke_open:
            return
        if recorder.is_recording:
            self._macro_add_stroke_event(tiles, modifiers)
            return
        try:
            self._macro_add_stroke_event(tiles, modifiers)
        except Exception as e:  # noqa: BLE001 - the stroke goes untagged, the edit goes on
            recorder.take_stroke()
            debug_log.log(f"Macro capture (stroke event) skipped: {type(e).__name__}: {e}")

    def _macro_add_stroke_event(self, tiles, modifiers) -> None:
        # The mid-stroke rows' bindings only, not every row: this runs on every event of every stroke.
        self._macro_recorder.stroke_event(tiles, _mod_names(modifiers), self._macro_mid_stroke_options())

    def _macro_mid_stroke_options(self) -> dict:
        reads = macro_steps.option_names_for(self._current_tool) or ()
        bindings = self.tool_option_bindings
        return {name: bindings[name].read() for name in macro_steps.MID_STROKE_OPTIONS if name in reads}

    def _macro_drop_stroke(self) -> None:
        """A stroke that raised is not a step, though its own end still commits what it did."""
        self._macro_recorder.take_stroke()

    def _macro_stroke_done(self) -> None:
        """A terrain stroke's release pushed its record: the open stroke is a step."""
        if self._replaying:
            self._macro_hit = True
            return
        # A Facing flipped after the last cursor move is the release's (TASK-793); a brush row's is not.
        facing = {k: v for k, v in self._macro_mid_stroke_options().items() if k == "cliff_facing"}
        self._macro_recorder.release_options(facing)
        data = self._macro_recorder.take_stroke()
        if data is None:
            return
        if data["tool"] == "clone" and self._stroke_clone is not None and self._clone.offset is not None:
            # The offset the first touch fixed, and the effective pair, not the boxes.
            terrain, elevation = self._stroke_clone
            data["clone"] = {"offset": list(self._clone.offset), "terrain": terrain, "elevation": elevation}
        if not self._macro_recorder.is_recording:
            with self._macro_capture("tag"):
                self._macro_tag("stroke", data)
            return
        self._macro_record("stroke", data)

    def _macro_field_note(self, domain: str, field_id: str, value, label: str) -> None:
        """A panel field edit pushed its record (_option_edit(), _messages_edit())."""
        self._macro_note("field", domain=domain, field=field_id, value=macro_steps.field_value(value), label=label)

    def _macro_field_records(self, records) -> None:
        """One push of several fields (Point of View, Disabled Objects): a step for each."""
        for record in records:
            self._macro_field_note("options", record.field_id, record.after, record.label)

    def _macro_shape_press_fields(self) -> dict | None:
        """A latched shape's press: the tool's fields as the latch reads them (not while replaying)."""
        if self._replaying:
            return None
        if not self._macro_recorder.is_recording:
            with self._macro_capture("shape press"):
                return self._macro_tool_fields()
            return None
        return self._macro_tool_fields()

    def _macro_shape_done(self, span, shift: bool, press_fields: dict | None = None) -> None:
        """on_shape_commit() committed; a commit with no span (a direct call) is not a step.
        `press_fields`, a latched shape's, stand in for the fields read now."""
        if span is not None:
            self._macro_note("shape", **(press_fields or {}), span=list(span), mods=["shift"] if shift else [])

    def _save_history_macro(self, targets) -> bool:
        """The History window's Save as Macro: the selected rows' steps, oldest first,
        through the recording's own save prompt. Leaves the history and any recording alone."""
        if self._replaying:
            self._log_status("Save as Macro: a macro is running", level=debug_log.WARNING)
            return False
        history = self.edit_history
        got = extract(history.records, targets, history.cursor)
        if got.refusal:
            self._log_status(f"Save as Macro: {got.refusal}", level=debug_log.WARNING)
            return False
        recording = Recording(got.steps, got.unsaveable, got.game, got.legacy, got.map_size)
        return macro_dialogs.prompt_save(self, recording, source=macro_dialogs.HISTORY)

    def _confirm_large(self, title: str, text: str) -> bool:
        """The Large edit / Large fill confirm. Yes while a replay runs: the step
        was confirmed when it was recorded (a declined one never was), and the run was too."""
        if self._replaying:
            return True
        reply = QMessageBox.question(self, title, text, QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        return reply == QMessageBox.Yes

    # -- Replay -------------------------------------------------------------

    def run_macro(
        self, mac: macro.Macro, anchor_tile: tuple[int, int] | None = None, resolve=None, element: str | None = None
    ) -> MacroOutcome:
        """Runs `mac` on the open map as one undo entry, landing a `cursor`
        macro on `anchor_tile`, else the hovered tile, else the region's low
        corner, else the last tile hovered. Refuses before any step on a document, game or position it
        cannot run on; a step refused mid-run undoes the whole run. Its call
        steps run the macros `resolve` (`macro_store.resolver()`) finds, by
        default the macros folder's. `element` turns the run (macro_transform.py),
        by default Tools > Macro Orientation's."""
        element = self._macro_element if element is None else element
        title = self._macro_run_title(mac, element)
        if self.scenario is not None:
            self.map_view.flush_pending_move()
        remembered = None
        # A menu pick moves the pointer off the map: a cursor macro lands where it last was (TASK-726).
        if anchor_tile is None and self._hover_tile is None and self._region is None and mac.anchor == macro.ANCHOR_CURSOR:
            anchor_tile = remembered = self._hover_memory.last
        with gc_hold.editing():
            refusal, prepared, expanded, turned = self._macro_prepare(mac, anchor_tile, resolve, element)
        with gc_hold.editing():
            if not refusal and self._macro_plants(prepared) and self._ensure_unit_edits() is None:
                refusal = "a step changes units or plants Trees or Eye candy, and units are read-only for this file"
            if refusal:
                return self._macro_outcome(MacroOutcome(False, f"{title} refused: {refusal}", refused=True), remembered)
            self.on_lift_finalize()
            # A typed value is the user's own edit, not the run's: committed before the run's mark.
            self._commit_focused_field()
            session = self._macro_session()
            self._replaying = True
            # No dialog mid-run: a step's warning (a delete a garrison blocks) goes to the Status Log.
            warn, self._warn = self._warn, self._macro_warn
            QApplication.setOverrideCursor(Qt.WaitCursor)
            outcome = None
            guards = contextlib.ExitStack()

            def first_show() -> None:
                guards.enter_context(self._event_pump_guards())
                # The arrow with an hourglass, so Cancel reads as clickable.
                QApplication.changeOverrideCursor(Qt.BusyCursor)

            progress = MacroProgress(self, title, len(prepared), on_first_show=first_show, pump_guard=self._macro_pump_guard)
            self._macro_progress = progress
            self._macro_turned = turned
            try:
                with guards:
                    try:
                        outcome = self._macro_replay(expanded, prepared, progress, title)
                    finally:
                        progress.close()
                        self._macro_progress = None
                        self._macro_turned = self._macro_shape_image = self._macro_fit = None
            finally:
                self._warn = warn
                QApplication.restoreOverrideCursor()
                try:
                    # Still replaying, so the mode switch back leaves the user's panels as they were.
                    refused = outcome is None or outcome.refused or outcome.cancelled
                    self._macro_restore(session, refused=refused)
                finally:
                    self._replaying = False
                # A selection step re-gated the menu while _replaying held, and the restore may change nothing.
                self._update_tool_enabled()
                # The History window's Save as Macro was off for the run.
                self._refresh_history_dialog()
            return self._macro_outcome(outcome, remembered)

    @contextlib.contextmanager
    def _macro_pump_guard(self):
        """Busy inside the progress dialog's pump only, for the timers that defer on `_busy`."""
        was, self._busy = self._busy, True
        try:
            yield
        finally:
            self._busy = was

    def macro_close_refused(self) -> bool:
        """The window's close while a run is under way: refused, and it asks the run to cancel."""
        if not self._replaying:
            return False
        if self._macro_progress is not None:
            self._macro_progress.request_cancel()
        return True

    def _macro_warn(self, title: str, text: str) -> None:
        self._log_status(f"{title}: {text}", level=debug_log.WARNING)

    def _macro_plants(self, prepared) -> bool:
        """Whether a step would change or plant units, so the unit model is built (and a read-only file refused) once, up front."""
        if self._file_is_legacy() or scenario_compat.plan_of(self.scenario) is not None:
            return False
        return any(self._macro_step_plants(ready) for ready in prepared)

    @staticmethod
    def _macro_step_plants(ready: macro_steps.PreparedStep) -> bool:
        """A unit tool, bar an Eraser ticked for Terrain Overlay alone; else planting, which
        reads a base-terrain edit only (the Target Terrain), or a Clone Stamp copying terrain."""
        if ready.kind.name in ("scatter", "transform", "find", macro_steps.UNITS):
            # A turned region's units are only known when it runs, so a turn counts as changing them.
            return True
        if ready.kind.name == "mirror":
            return ready.data["units"]
        if not ready.kind.tool_step:
            return False
        data = ready.data
        if data["tool"] == "eraser":
            return any(target != "overlay" for target in ready.options.get("eraser_targets", ()))
        if data["tool"] in macro_steps.UNIT_TOOLS:
            return True
        if not any(ready.options.get(name) for name in macro_steps.PLANT):
            return False
        if data["tool"] == "clone":
            # A step with no clone field runs on its Tool Options' boxes.
            clone = data.get("clone")
            return bool(clone["terrain"] if clone is not None else ready.options.get("clone_terrain"))
        return data.get("picks", {}).get("target") == terrain_target.TERRAIN

    def _macro_replay(self, expanded: macro.Expanded, prepared, progress: MacroProgress, label: str) -> MacroOutcome:
        mark = self.edit_history.top_serial
        had_redo = self.edit_history.can_redo
        folded = selected = False
        total = len(prepared)
        turned = self._macro_turned
        for index, ready in enumerate(prepared):
            flat = expanded.steps[index]
            where = flat.label
            # A shape step builds its tiles on its own macro's recorded map, then moves them (_macro_run_shape()).
            self._macro_frame = (*flat.offset, *flat.map_size)
            if turned is not None:
                self._macro_shape_image, self._macro_fit = turned.shapes.get(index), turned.fits.get(index)
            step_mark, region = self.edit_history.top_serial, self._region
            with gc_hold.editing():
                reason = self._macro_run_step(ready, where)
                if not reason:
                    with self._macro_capture("replay tag"):
                        self._macro_tag_replayed(ready, step_mark, region, flat.map_size)
                folded = self.edit_history.fold_since(mark, label) or folded
            if reason:
                # The tool checks share the dry pass's wording, which leads with the step.
                if reason.startswith(where):
                    reason = reason[len(where) :].lstrip(":").strip()
                where = where[0].lower() + where[1:]
                return self._macro_take_back(f"{label}: refused at {where}: {reason}", folded, had_redo)
            selected = selected or ready.kind.name in macro_steps.SELECTION_KINDS
            if index + 1 < total:
                step = expanded.steps[index + 1].step
                if progress.after_step(index + 1, macro_steps.tool_label(step.kind, step.data, _TOOL_LABELS.get)):
                    # The last step that ran: a click is only read once the step the dialog showed has ended.
                    stopped = f"{label}: cancelled after step {index + 1} of {total}"
                    return self._macro_take_back(stopped, folded, had_redo, cancelled=True)
        if folded:
            count = len(prepared)
            return MacroOutcome(True, f"{label}: {count} step{'' if count == 1 else 's'} applied")
        # No undo row, so never "N steps applied".
        return MacroOutcome(False, f"{label}: changed only the selection" if selected else f"{label}: ran, but changed nothing")

    def _macro_take_back(self, stopped: str, folded: bool, had_redo: bool, cancelled: bool = False) -> MacroOutcome:
        """A refused or cancelled run: undo its one folded entry quietly, then drop the redo."""
        refused = not cancelled
        if not folded:
            return MacroOutcome(False, f"{stopped}, nothing changed", refused=refused, cancelled=cancelled)
        try:
            self._move_history(self.edit_history.peek_undo(), self.edit_history.undo, "Undo", quiet=True)
        except HistoryMoveFailed as e:
            message = f"{stopped}, and undoing the run stopped part way ({e})"
            return MacroOutcome(True, message, refused=True, cancelled=cancelled)
        self.edit_history.drop_redo()
        cleared = " (the redo history was cleared)" if had_redo else ""
        return MacroOutcome(False, f"{stopped}, nothing changed{cleared}", refused=refused, cancelled=cancelled)

    def _macro_tag_replayed(self, ready: macro_steps.PreparedStep, step_mark: int, region, map_size) -> None:
        """A replayed step tags what it pushed with itself, as it ran here (a shape moved by the
        run's and its call's offset too, since _macro_prepare() kept it unshifted), on its own macro's map size.
        A step whose clipping measured another frame than this map's stays untagged (unsaveable)."""
        mm = self.scenario.map_manager
        if tuple(map_size) != (mm.map_width, mm.map_height) or self._macro_turned_untagged(ready):
            return
        data = ready.data
        if ready.kind.name == "shape":
            dx, dy = self._macro_frame[:2]
            shape = macro_steps.SHAPE_OF[data["tool"]]
            if (dx or dy) and (shape in shape_tools.LATCHED_SHAPES or not _span_inside(shape, data, map_size)):
                return
            data = ready.kind.shift(data, dx, dy)
        provenance = StepProvenance(
            (macro.MacroStep(ready.kind.name, data),),
            self._file_game_dataset(),
            self._file_is_legacy(),
            self._macro_data_epoch,
            tuple(map_size),
            region,
        )
        tag(records_since(self.edit_history, step_mark), provenance)

    def _macro_outcome(self, outcome: MacroOutcome, remembered: tuple[int, int] | None = None) -> MacroOutcome:
        """Logged last, after the session's own restore lines, so it is the line the user reads.
        A run landed on the remembered hover tile names it, since that tile may be stale."""
        if remembered is not None:
            outcome = replace(outcome, message=f"{outcome.message} (at the last hovered tile {remembered[0]}, {remembered[1]})")
        self._log_status(outcome.message, level=debug_log.WARNING if outcome.refused else debug_log.INFO)
        return outcome

    def macro_refusal(self, mac: macro.Macro, resolve=None) -> str:
        """Why `mac` cannot run on this document whatever tile it lands on, or "":
        the run's checks short of the anchor and extent. Read-only, for a menu row."""
        reason, expanded = self._macro_expand(mac, resolve)
        if not reason:
            reason, _prepared = self._macro_dry_pass(expanded)
        return reason

    @staticmethod
    def macro_expansion(mac: macro.Macro, resolve=None) -> tuple[macro.Expanded | None, str]:
        """`mac` with its calls expanded (`macro.expand()`), resolved from the
        macros folder unless `resolve` is given; read only when `mac` calls."""
        if resolve is None:
            if any(step.kind == macro_steps.CALL for step in mac.steps):
                resolve = macro_store.resolver(*macro_store.load_all())
            else:
                resolve = lambda _stem: None  # noqa: E731 - never asked: there is no call
        return macro.expand(mac, resolve, _TOOL_LABELS.get)

    def _macro_expand(self, mac: macro.Macro, resolve) -> tuple[str, macro.Expanded | None]:
        """`("", expansion)` once the document can take a run and every call
        resolves, or `(refusal, None)`."""
        reason = self._macro_busy_refusal()
        if reason:
            return reason, None
        expanded, reason = self.macro_expansion(mac, resolve)
        if expanded is None:
            return reason, None
        for owner in expanded.macros():
            reason = self._macro_game_refusal(owner)
            if reason:
                return (reason if owner is mac else f'called macro "{owner.title}": {reason}'), None
        return "", expanded

    def _macro_busy_refusal(self) -> str:
        if self.scenario is None:
            return "no map is open"
        if self._macro_recorder.is_recording:
            return "stop recording before running a macro"
        if self._replaying or self._busy or self._stroke_in_progress():
            return "another edit is still running"
        return ""

    def _macro_game_refusal(self, mac: macro.Macro) -> str:
        """Why `mac`'s own steps' ids cannot run on this document's game data, or ""."""
        if macro_steps.holds_data_id(mac.steps):
            if mac.game not in games.ids():
                return f"it was recorded on a game this version does not know ({mac.game!r}), and it names terrain or object ids"
            here, here_legacy = self._file_game_dataset(), self._file_is_legacy()
            return game_dataset.cross_game_refusal(mac.game, mac.legacy, here, here_legacy, "Recorded", "run") or ""
        return ""

    def _macro_dry_pass(self, expanded: macro.Expanded):
        """`("", prepared steps)` or `(refusal, None)`: every step prepared and checked against this map."""
        prepared, _index, reason = macro.prepare(expanded, macro_steps.option_names_for)
        if prepared is None:
            return reason, None
        for flat, ready in zip(expanded.steps, prepared, strict=True):
            reason = self._macro_step_refusal(ready, flat.label)
            if reason:
                return reason, None
        return "", prepared

    def _macro_prepare(self, mac: macro.Macro, anchor_tile, resolve=None, element: str = "id"):
        """`("", prepared steps, expansion, turned)`, the expansion moved to the anchor (a
        shape step's offset grows instead: its runner moves it), or `(refusal,
        None, None, None)`. `turned` is a turned run's macro_transform.Landed, else None.
        Changes nothing."""
        refusal, expanded = self._macro_expand(mac, resolve)
        if refusal:
            return refusal, None, None, None
        if anchor_tile is None:
            anchor_tile = self._hover_tile or (self._region[:2] if self._region is not None else None)
        if element != macro_transform.ID:
            return self._macro_prepare_turned(mac, expanded, anchor_tile, element)
        box = expanded.extent()
        offset = macro.offset_for(box, mac.anchor, anchor_tile)
        if offset is None:
            return "no target tile, hover the map or select a region first", None, None, None
        mm = self.scenario.map_manager
        if box is not None:
            dx, dy = offset
            box = (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
        overhang = macro.overhang(box, mm.map_width, mm.map_height)
        if overhang:
            return overhang, None, None, None
        # A shape keeps its recorded span: its raw end can lie past the extent its snap clipped to.
        expanded = expanded.moved(*offset)
        reason, prepared = self._macro_dry_pass(expanded)
        return reason, prepared, expanded if prepared is not None else None, None

    def _macro_prepare_turned(self, mac: macro.Macro, expanded: macro.Expanded, anchor_tile, element: str):
        """_macro_prepare()'s turned run (macro_transform.py): prepared unturned, so an unknown
        step refuses as it always does, then turned, landed, checked for overhang and prepared again."""
        prepared, _index, reason = macro.prepare(expanded, macro_steps.option_names_for)
        if prepared is None:
            return reason, None, None, None
        run = macro_transform.turn_expansion(expanded, prepared, element)
        offset = macro_transform.land(run, mac.anchor, anchor_tile)
        if offset is None:
            return "no target tile, hover the map or select a region first", None, None, None
        mm = self.scenario.map_manager
        overhang = macro.overhang(macro_transform.landed_box(run, offset), mm.map_width, mm.map_height)
        if overhang:
            return overhang, None, None, None
        expanded, landed = macro_transform.build(run, offset)
        reason, prepared = self._macro_dry_pass(expanded)
        if prepared is None:
            return reason, None, None, None
        return "", prepared, expanded, landed

    def _macro_run_call(self, _ready: macro_steps.PreparedStep) -> None:
        raise ValueError("a call step runs only expanded (macro.expand())")

    def _macro_step_refusal(self, ready: macro_steps.PreparedStep, where: str) -> str:
        """The dry pass over one step: its tool's gate on this map as it stands
        (an earlier step can change it, which the run's own check catches), and
        every id this game data must be able to show. Read-only."""
        if ready.kind.name == "scatter":
            return self._macro_scatter_refusal(ready.data, where)
        if ready.kind.name == "transform":
            reason = self._region_write_refusal("Turn") if self.scenario is not None else None
            return f"{where}: {reason.split(': ', 1)[1]}" if reason else ""
        if ready.kind.name == "find":
            reason = self._macro_find_refusal(ready.data)
            return f"{where}: {reason}" if reason else ""
        if ready.kind.name == "mirror":
            reason = self._macro_mirror_refusal(ready.data)
            return f"{where}: {reason}" if reason else ""
        if ready.kind.name == "field":
            reason = self._macro_field_refusal(ready.data)
            return f"{where}: {reason}" if reason else ""
        if ready.kind.name == macro_steps.UNITS:
            if ready.data["op"] not in macro_unit_steps.RUNNABLE:
                return f"{where}: this version cannot run a selected-units {ready.data['op']} step"
            # Its units are found when it runs, since earlier steps change the map.
            reason = self.game_data_lock_reason()
            return f"{where}: {reason}" if reason else ""
        if not ready.kind.tool_step:
            return ""
        data = ready.data
        tool = data["tool"]
        if data["mode"] not in settings.MODE_LABELS:
            return f"{where} uses a mode this program does not have"
        reason = self._macro_tool_refusal(tool, where)
        if reason:
            return reason
        clone = data.get("clone")
        if clone is not None and clone["elevation"] and not self._clone_elevation_ok():
            return f"{where} clones elevation, which this map cannot take (it needs a square, writable map)"
        picks = data.get("picks", {})
        if tool in macro_steps.TERRAIN_PICK_TOOLS:
            terrain_id = picks.get("terrain_id")
            if terrain_id not in {entry.id for entry in terrain_catalog.terrains()}:
                return f"{where}: terrain id {terrain_id} is not one this game data shows"
            if self._file_is_legacy() and terrain_id not in legacy_write.legal_terrain(self.scenario):
                return f"{where}: {name_for_terrain_id(terrain_id)} is not a terrain this older-format file holds"
            target = picks.get("target")
            if self.terrain_target_combo.findData(target) < 0:
                return f"{where}: {target!r} is not a Target this program has"
            if target != terrain_target.TERRAIN and not self._layer_write_ok():
                return f"{where} paints layered terrain, which this file does not store"
        if tool in macro_steps.OBJECT_PICK_TOOLS and self.units_panel.catalog_view.entry(picks.get("object_id")) is None:
            return f"{where}: object id {picks.get('object_id')} is not one this game data lists"
        if "owner" in picks and self.units_panel.owner_combo.findData(picks["owner"]) < 0:
            return f"{where}: Player {picks['owner']} is not an owner this file has"
        values = {**self.tool_option_values(), **ready.options}
        for name, value in ready.options.items():
            entries = self.tool_option_bindings[name].entries
            is_id = tool_options.BY_NAME[name].kind == tool_options.ID and entries is not None and value is not None
            if is_id and value not in [v for _label, v in entries(values)]:
                return f"{where}: {tool_options.BY_NAME[name].label} id {value} is not one this game data shows"
        return ""

    def _macro_scatter_refusal(self, data, where: str) -> str:
        """A scatter step's ids against this game data, and the lock a unit tool also meets."""
        reason = self.game_data_lock_reason()
        if reason:
            return f"{where}: {reason}"
        picks = data["picks"]
        if self.units_panel.catalog_view.entry(picks["object_id"]) is None:
            return f"{where}: object id {picks['object_id']} is not one this game data lists"
        if self.units_panel.owner_combo.findData(picks.get("owner", 0)) < 0:
            return f"{where}: Player {picks.get('owner', 0)} is not an owner this file has"
        terrain_id = picks.get("terrain_id")
        if data["restrict"] == "terrain" and terrain_id not in {entry.id for entry in terrain_catalog.terrains()}:
            return f"{where}: terrain id {terrain_id} is not one this game data shows"
        return ""

    def _macro_find_refusal(self, data) -> str:
        """A Find and Replace step's search text, its new object and owner against this file, and the unit lock."""
        reason = self.game_data_lock_reason()
        if reason:
            return reason
        try:
            find_text.compile_pattern(data["text"], data["regex"], data["case_sensitive"])
        except find_text.FindPatternError as e:
            return f"its search text is not a valid pattern ({e})"
        picks = data["picks"]
        if data["action"] == "replace" and self.units_panel.catalog_view.entry(picks["replace_id"]) is None:
            return f"object id {picks['replace_id']} is not one this game data lists"
        if data["action"] == "owner" and self.units_panel.owner_combo.findData(picks["owner"]) < 0:
            return f"Player {picks['owner']} is not an owner this file has"
        return ""

    def _macro_mirror_refusal(self, data) -> str:
        """A Mirror Map step's mode and slice in this build, and the menu item's own gate."""
        mode = mirror_tools.MODE_BY_ID.get(data["mode_id"])
        if mode is None:
            return f"symmetry {data['mode_id']} is not one this program has"
        if data["slice"] >= len(mode.slice_labels):
            return f"{mode.label} has no source slice {data['slice'] + 1}"
        if not self.mirror_action.isEnabled():
            return "Mirror Map is not available on this map (it needs a square map whose elevation can be written)"
        return ""

    def _macro_field_refusal(self, data) -> str:
        """Whether this file takes a field step's field: the gate that greys its panel row."""
        field_id = data["field"]
        what = data.get("label") or field_id
        if data["domain"] == "messages":
            if field_id.removesuffix("_id") not in {spec.field_id for spec in MESSAGE_FIELDS}:
                return f"{field_id!r} is not a Messages field this program has"
            reason = self.game_data_lock_reason(legacy_write.MESSAGES)
            if reason:
                return reason
            if not self.scenario.messages_write_supported:
                return "Messages are read-only for this file"
            return self._LEGACY_STRING_ID_REASON if field_id.endswith("_id") and self._file_is_legacy() else ""
        try:
            editable = self._macro_option_field_editable(field_id)
        except ValueError:
            editable = False
        if not editable:
            return f"{what}: this file does not take that field, or holds it read-only"
        value = data["value"]
        if field_id.startswith(player_fields.PERSONALITY_FIELD_PREFIX):
            if not isinstance(value, str) or (value != STORED_PERSONALITY and value not in {c.key for c in self._ai_scan()}):
                return f"{what}: {value!r} is not in the AI folders"
        elif field_id.startswith("player:"):
            name, _player = player_fields.parse_player_field_id(field_id)
            if name in (player_fields.POV_X_FIELD, player_fields.POV_Y_FIELD):
                mm = self.scenario.map_manager
                low, high = player_fields.pov_bounds(name, mm.map_width, mm.map_height)
                if not isinstance(value, int) or not low <= value <= high:
                    return f"{what}: {value} is off this map (Point of View takes {low} to {high})"
        return ""

    def _macro_option_field_editable(self, field_id: str) -> bool:
        """An OptionsEditModel field id against its panel's gate; ValueError for a malformed id."""
        if field_id.startswith(player_fields.PERSONALITY_FIELD_PREFIX):
            player_fields.personality_field_id(player_fields.parse_personality_field_id(field_id))
            return "personality" in self._editable_player_fields()
        if field_id == player_fields.PLAYER_COUNT_FIELD_ID:
            return field_id in self._editable_player_fields()
        if field_id.startswith("player:"):
            name, _player = player_fields.parse_player_field_id(field_id)
            return name in self._editable_player_fields() and field_id in player_fields.write_targets(self.scenario)
        if field_id.startswith("disabled:"):
            disables_fields.parse_disables_field_id(field_id)
            return self._disables_editable()
        if field_id.startswith(("stance:", "allied_victory:")):
            return field_id in self._editable_diplomacy_fields()
        # Trigger execution order is a trigger edit, never a field step.
        return field_id in self._editable_option_fields() and field_id != _EXEC_ORDER_FIELD

    def _macro_tool_refusal(self, tool: str, where: str) -> str:
        action = getattr(self, f"{tool}_action", None)
        if action is None:
            return f"{where} uses a tool this program does not have"
        if action.isEnabled():
            return ""
        if tool in macro_steps.UNIT_TOOLS:
            reason = self.game_data_lock_reason()
            if reason:
                return f"{where}: {reason}"
            # Hidden by another mode, which also disables it; the run checks again in the step's mode.
            return "" if not action.isVisible() else f"{where}: {_TOOL_LABELS.get(tool, tool)} is not available on this map"
        family = legacy_write.ELEVATION if tool in _ELEVATION_TOOLS else legacy_write.TERRAIN
        reason = self.terrain_lock_reason(family)
        if reason:
            return f"{where}: {reason}"
        if tool in _ELEVATION_TOOLS and not self.scenario.map_is_square:
            return f"{where} needs a square map"
        if not action.isVisible() and self.scenario.terrain_write_supported:
            # Hidden by another mode, which also disables it; the run checks again in the step's mode.
            return ""
        return f"{where}: {_TOOL_LABELS.get(tool, tool)} is not available on this map"

    def _macro_run_step(self, ready: macro_steps.PreparedStep, where: str) -> str:
        """Runs one prepared step through its handler; the refusal, or ""."""
        self._macro_hit = False
        try:
            # A units step enters its own mode, tool, Filters view and options as a tool step does.
            if ready.kind.tool_step or ready.kind.name == macro_steps.UNITS:
                reason = self._macro_enter_tool(ready, where)
                if reason:
                    return reason
            getattr(self, ready.kind.runner)(ready)
        except Exception as e:  # noqa: BLE001 - any raise refuses the run, which then rolls back
            return f"{type(e).__name__}: {e}"
        if not self._macro_hit:
            return "the tool did not apply it (the Status Log says why)"
        return ""

    def _macro_enter_tool(self, ready: macro_steps.PreparedStep, where: str) -> str:
        """Mode, tool, picks and Tool Options as the step recorded them, through
        the widgets a hand edit uses; the refusal, or ""."""
        data = ready.data
        mode, tool = data["mode"], data["tool"]
        if self.mode != mode:
            self.mode_combo.setCurrentText(settings.MODE_LABELS[mode])
        reason = self._macro_tool_refusal(tool, where)
        if reason:
            return reason
        getattr(self, f"{tool}_action").setChecked(True)
        if self.mode != mode or self._current_tool != tool:
            return f"{where}: {_TOOL_LABELS.get(tool, tool)} could not be selected"
        picks = data.get("picks", {})
        if "terrain_id" in picks and not self.terrain_panel.set_terrain(picks["terrain_id"]):
            return f"{where}: terrain id {picks['terrain_id']} is not one this game data shows"
        if "target" in picks:
            self.terrain_target_combo.setCurrentIndex(self.terrain_target_combo.findData(picks["target"]))
        reason = self._macro_enter_unit_picks(picks, where)
        if reason:
            return reason
        options = dict(ready.options)
        clone = data.get("clone")
        if clone is not None:
            options.update(clone_terrain=clone["terrain"], clone_elevation=clone["elevation"])
        skipped = self.reset_tool_options_to(options)
        if skipped:
            return f"{where}: {', '.join(skipped)} cannot be set here"
        return ""

    def _macro_enter_unit_picks(self, picks, where: str) -> str:
        """Owner before the catalog pick: Owner can drop a GAIA-only pick, and the pick moves Owner to GAIA itself
        where it must. Then the ghost's rotation and the Filters view."""
        panel = self.units_panel
        if "owner" in picks and not panel.select_owner(picks["owner"]):
            return f"{where}: Player {picks['owner']} is not an owner this file has"
        if "object_id" in picks and not panel.pick_object(picks["object_id"]):
            return f"{where}: object id {picks['object_id']} is not one this game data lists"
        if "place_rotation" in picks:
            state = picks["place_rotation"]
            self._place_rotation = place_rotation.PlaceRotation(float(state["facing"]), state["variant"], state["variant_const"])
            # As a new pick: Random facing/variant rolls afresh, never the recorded roll.
            self._place_roll_const = None
        if "unit_filter" in picks:
            view = picks["unit_filter"]
            players = view["players"]
            fields = {name: view[name] for name in macro_steps.FILTER_FIELDS}
            self._macro_set_unit_filter(UnitFilter(**fields, players=None if players is None else frozenset(players)))
        return ""

    def _macro_set_unit_filter(self, view: UnitFilter) -> None:
        """The Filters menu's boxes, then one filter change, as a hand toggle makes."""
        if view == self._unit_filter:
            return
        boxes = [(getattr(self, f"{name}_action"), getattr(view, name)) for name in macro_steps.FILTER_FIELDS]
        boxes += [(action, view.players is None or pid in view.players) for pid, action in self.player_actions.items()]
        for action, checked in boxes:
            action.blockSignals(True)
            action.setChecked(checked)
            action.blockSignals(False)
        self._on_filter_changed()

    def _macro_run_stroke(self, ready: macro_steps.PreparedStep) -> None:
        events = ready.data["events"]
        clone = ready.data.get("clone")
        if clone is not None:
            # The anchor the first touch turns back into the recorded offset.
            (px, py), (ox, oy) = events[0]["tiles"][0], clone["offset"]
            self._clone.set_anchor((px - ox, py - oy))
        self.on_edit_stroke_start(button=Qt.RightButton if ready.data.get("button") == "right" else Qt.LeftButton)
        try:
            for event, changed in zip(events, ready.event_options, strict=True):
                if changed and self.reset_tool_options_to(changed):
                    raise ValueError(f"{', '.join(changed)} cannot be set here")
                self.on_edit_stroke_tiles([tuple(tile) for tile in event["tiles"]], _modifiers(event["mods"]))
            release = ready.data.get("release_options")
            if release and self.reset_tool_options_to(release):
                raise ValueError(f"{', '.join(release)} cannot be set here")
        finally:
            # Always closed, so a raise can't leave a stroke open.
            self.on_edit_stroke_end()

    def _macro_run_place(self, ready: macro_steps.PreparedStep) -> None:
        """A Place Unit click at its recorded map point, moved by the run's offset; never into a host.
        A footprint the recorded map held whole must fit this map whole; an off-grid one that hung
        past the recorded edge is placed as the click placed it. A turned run read the recorded
        map's answer before the turn (`_macro_fit`)."""
        x, y = ready.data["point"]
        object_id = self.units_panel.selected_object_const()
        if object_id is None:
            return
        mm = self.scenario.map_manager
        dx, dy, width, height = self._macro_frame
        sx, sy = tile_span(object_id, NON_BUILDING_SPAN)

        def fits(px, py, w, h):
            return px - sx / 2 >= 0 and py - sy / 2 >= 0 and px + sx / 2 <= w and py + sy / 2 <= h

        whole = fits(x - dx, y - dy, width, height) if self._macro_fit is None else self._macro_fit
        if whole and not fits(x, y, mm.map_width, mm.map_height):
            raise ValueError(f"the object at ({x:g}, {y:g}) would reach past the map's edge")
        self._place_unit_at(x, y, object_id)

    def _macro_run_click(self, ready: macro_steps.PreparedStep) -> None:
        x, y = ready.data["tile"]
        self._on_fill(x, y, _modifiers(ready.data.get("mods", ())))

    def _macro_run_shape(self, ready: macro_steps.PreparedStep) -> None:
        """The drag's one-tile line or ring, wall run or lattice cells as it
        committed on the recorded map (its edges clip a Shift-snapped end),
        moved by the run's offset, kept on this map, then brushed on this map,
        as a stroke's tiles are. A latched shape's latch is read by the press
        query a drag asks, from the step's picks and options."""
        if self._macro_shape_image is not None:
            self._macro_run_shape_turned(ready, self._macro_shape_image)
            return
        data = ready.data
        mm = self.scenario.map_manager
        dx, dy, width, height = self._macro_frame
        shift = "shift" in data.get("mods", ())
        shape = macro_steps.SHAPE_OF[data["tool"]]
        latch = None
        if shape in shape_tools.LATCHED_SHAPES:
            latch = self._shape_press()
            if latch is None:
                return
        span = tuple(data["span"])  # unshifted: _macro_prepare() keeps shapes in the recorded frame
        core = shape_tools.committed_tiles(
            shape,
            shape_tools.snapped_span(shape, span, shift),
            width,
            height,
            rect_filled=self._rect_filled(),
            latch=latch,
            shift=shift,
        )
        if latch is not None:
            # A wall branch too: its Shift snap can reach past the raw span the extent check saw.
            tiles = self._macro_shift_cells(core, latch, width, height)
        else:
            tiles = [(x + dx, y + dy) for x, y in core if 0 <= x + dx < mm.map_width and 0 <= y + dy < mm.map_height]
        if shape in ("line", "rect") and brush_applicable(data["tool"], rect_filled=self._rect_filled()):
            # The brush MapView would hold (_sync_map_view_brush()), so the tiles are a drag's.
            tiles = shape_tools.brush_union(
                tiles,
                self.brush_size_spin.value(),
                self.brush_shape_combo.currentData(),
                self.brush_thickness_spin.value(),
                mm.map_width,
                mm.map_height,
            )
        ax, ay, ex, ey = span
        self.on_shape_commit(tiles, latch=latch, span=(ax + dx, ay + dy, ex + dx, ey + dy), shift=shift)

    def _macro_shift_cells(self, cells, latch, width: int, height: int) -> list[tuple[int, int]]:
        """A latched shape's cells (a wall branch's are tiles) moved by the run's offset. A cell
        the recorded map held whole must fit this map whole, as a place step must; one the drag
        kept partly off stays so. The extent check saw only the raw span, which a cell or a Shift
        snap can overshoot."""
        mm = self.scenario.map_manager
        dx, dy = self._macro_frame[:2]
        W, H = latch.W, latch.H

        def fits(x, y, w, h):
            return x >= 0 and y >= 0 and x + W <= w and y + H <= h

        moved = []
        for x, y in cells:
            mx, my = x + dx, y + dy
            if fits(x, y, width, height) and not fits(mx, my, mm.map_width, mm.map_height):
                raise ValueError(f"the cell at ({mx}, {my}) would reach past the map's edge")
            # lattice_cells() drops a cell wholly off the map.
            if mx + W > 0 and my + H > 0 and mx < mm.map_width and my < mm.map_height:
                moved.append((mx, my))
        return moved

    def _macro_run_scatter(self, ready: macro_steps.PreparedStep) -> None:
        """Scatter Units in Region's place mode on the region committed now (an earlier
        step's, or the user's), with the recorded settings; the rolls are fresh (D8)."""
        data = ready.data
        if self._region is None:
            raise ValueError("it scatters in the selected region, and none is selected")
        picks = data["picks"]
        panel = self.units_panel
        if not panel.pick_object(picks["object_id"]):
            raise ValueError(f"object id {picks['object_id']} is not one this game data lists")
        choices = panel.selected_object_choices()
        random_label = panel.selected_object_label() if choices and len(choices) > 1 else None
        tiles = scatter_dialog.place_tiles(
            self.scenario, self._region, data["restrict"], picks.get("terrain_id"), data["avoid"]
        )
        if not tiles:
            raise ValueError("the selected region has no eligible tile")
        count = data["count"]
        density = data["density_percent"]
        params = scatter_dialog.ScatterParams(
            tiles=tiles,
            unit_const=panel.selected_object_const(),
            player=picks.get("owner", 0),
            count=tuple(count) if isinstance(count, (list, tuple)) else count,
            density=None if density is None else density / 100.0,
            seed=data["seed"],
            jitter=float(data["jitter"]),
            min_spacing=data["min_spacing"],
            unit_consts=choices if random_label is not None else None,
            random_rotation=data["random_rotation"],
        )
        if self._scatter_place(params, random_label):
            self._macro_hit = True

    def _macro_run_transform(self, ready: macro_steps.PreparedStep) -> None:
        """Flip and Rotate Group on the region committed now, as one lift reaching the
        recorded element by the fewest Edit menu steps, then applied as Enter applies it, so
        the next turn step is a lift of its own (run_macro() ends the user's before step 1).
        A path whose first move is refused tries the next; the element itself refused leaves
        the step unapplied, whatever earlier move took."""
        if self._region is None:
            raise ValueError("it turns the selected region, and none is selected")

        def move(step: str) -> None:
            flip = step in (region_transform.FLIP_WEST_NORTH, region_transform.FLIP_WEST_SOUTH)
            self._transform_region(step, "Flip" if flip else "Rotate Group")

        self._macro_lift_to(ready.data["element"], move, "region")

    def _macro_lift_to(self, element: str, move, kind: str) -> None:
        """Drives `move(step)` (one Flip or Rotate Group step) along the shortest paths to
        `element` on the `kind` lift; `_macro_hit` stays False unless one reaches it."""
        for path in _transform_paths(element):
            for step in path:
                move(step)
                if self._live_lift(kind) is None:
                    break
            lift = self._live_lift(kind)
            if lift is None:
                continue
            if lift.element != element:
                # Each move plans from the first state, so another path would meet the same refusal.
                break
            self.on_lift_finalize()
            return
        self._macro_hit = False

    def _find_macro_query(self, keys):
        """A Find op's entry: `(fields, serial)`, fields None unless it acts on every
        object its last search finds on the map as it stands (else not recorded)."""
        self._macro_begin()
        serial = self.edit_history.top_serial
        dialog = self._find_dialog
        if self._replaying or dialog is None:
            return None, serial
        if not self._macro_recorder.is_recording:
            with self._macro_capture("find"):
                return self._find_macro_fields(dialog, keys), serial
            return None, serial
        return self._find_macro_fields(dialog, keys), serial

    def _find_macro_fields(self, dialog, keys):
        criteria = dialog.objects_tab.last_criteria
        if criteria is None:
            return None
        mm = self.scenario.map_manager
        rows = find_objects.find(self.scenario, criteria, mm.map_width, mm.map_height)
        if {row.key for row in rows if not row.duplicate_ref} != set(keys):
            return None
        return macro_steps.find_fields(criteria)

    def _find_macro_note(self, query, action: str, blocked: bool, **pick) -> None:
        """A Find op returned: a step when it pushed an edit. While replaying, a hit unless it
        pushed nothing because a found object refused; every hit already done is a no-op."""
        if query is None:
            return
        fields, serial = query
        pushed = self.edit_history.top_serial != serial
        if self._replaying:
            self._macro_hit = pushed or not blocked
        elif pushed and fields is not None:
            self._macro_note("find", **{**fields, "picks": {**fields["picks"], **pick}, "action": action})

    def _macro_run_find(self, ready: macro_steps.PreparedStep) -> None:
        """Find and Replace's search, re-run on this map, then the action on every object
        it finds, through the dialog's own callbacks. Finding nothing is a no-op."""
        data = ready.data
        reason = self._macro_find_refusal(data)
        if reason:
            raise ValueError(reason)
        picks = data["picks"]

        def frozen(values):
            return None if values is None else frozenset(values)

        criteria = find_objects.FindCriteria(
            text=data["text"],
            **{flag: data[flag] for flag in macro_steps.FIND_FLAGS},
            players=frozen(data["players"]),
            categories=frozen(data["categories"]),
            kinds=frozen(data["kinds"]),
            consts=frozen(picks["type_ids"]),
            area=None if data["area"] is None else tuple(data["area"]),
        )
        mm = self.scenario.map_manager
        keys = [row.key for row in find_objects.find(self.scenario, criteria, mm.map_width, mm.map_height) if not row.duplicate_ref]
        if not keys:
            self._macro_hit = True
            return
        if data["action"] == "delete":
            self._find_delete_keys(keys)
        elif data["action"] == "owner":
            self._find_reassign_keys(keys, picks["owner"])
        else:
            new_const = picks["replace_id"]
            if len(self._find_replace_preflight(keys, new_const)) == len(keys):
                if all(int(e.unit.unit_const) == new_const for e in self._find_entries(keys)):
                    self._macro_hit = True  # every hit is already that object: a no-op
                    return
                raise ValueError(f"every object it finds refuses object id {new_const}")
            self._find_replace_keys(keys, new_const)

    def _macro_run_mirror(self, ready: macro_steps.PreparedStep) -> None:
        """Mirror Map with the recorded values, planned afresh on this map; on_mirror()'s
        refusals (an elevation seam, a blocked unit plan) refuse the step."""
        data = ready.data
        reason = self._macro_mirror_refusal(data)
        if reason:
            raise ValueError(reason)
        model = None
        if data["units"]:
            model = self._ensure_unit_edits()
            if model is None:
                raise ValueError("it mirrors units, and units are read-only for this file")
        plan = mirror_dialog.mirror_plan(self, data)
        unit_plan = mirror_dialog.mirror_unit_plan(self, data, plan, model) if model is not None else None
        if self.on_mirror(plan, unit_plan) is not None:
            self._macro_hit = True

    def _macro_run_field(self, ready: macro_steps.PreparedStep) -> None:
        """Through the panel's own entry, so its after-edit refresh runs too; a field
        already holding the value is a no-op, and a personality is set by its pick."""
        data = ready.data
        field_id, value = data["field"], data["value"]
        if data["domain"] == "messages":
            model = self._ensure_message_edits()
            if model is None:
                raise ValueError("Messages are read-only for this file")
            if macro_steps.field_value(model.current_value(field_id)) == value:
                self._macro_hit = True
                return
            self.set_message_field(field_id, value)
            # The panel shows only what its own widgets typed: a run's edit needs the repopulate an undo gets.
            self._repopulate_messages()
            return
        model = self._ensure_option_edits(legacy_write.DIPLOMACY if field_id.startswith("stance:") else None)
        if model is None:
            raise ValueError("this file's options are read-only")
        self._macro_run_option_field(model, field_id, value)
        self._repopulate_map_options()
        self._repopulate_players()
        self._repopulate_diplomacy()

    def _macro_run_option_field(self, model, field_id: str, value) -> None:
        if field_id.startswith(player_fields.PERSONALITY_FIELD_PREFIX):
            if self._apply_personality(player_fields.parse_personality_field_id(field_id), value):
                self._macro_hit = True
            return
        if macro_steps.field_value(model.current_value(field_id)) == value:
            self._macro_hit = True
            return
        if field_id == player_fields.PLAYER_COUNT_FIELD_ID:
            self.set_player_count(value)
        elif field_id.startswith("player:"):
            # A Point of View axis too: the entry's after-edit refresh moves the camera marker.
            name, player_id = player_fields.parse_player_field_id(field_id)
            spec = next(s for s in player_fields.specs_for_player(self.scenario, player_id) if s.field_id == name)
            self.set_player_field(spec, player_id, value)
        elif field_id.startswith("disabled:"):
            self.set_disabled_ids({disables_fields.parse_disables_field_id(field_id): value})
        elif field_id.startswith(("stance:", "allied_victory:")):
            self.set_diplomacy_field(field_id, value)
        else:
            self.set_option_field(next(s for s in option_fields.specs_for(self.scenario) if s.field_id == field_id), value)

    def _macro_run_region(self, ready: macro_steps.PreparedStep) -> None:
        self._on_region_gesture(tuple(ready.data["region"]))

    def _macro_run_select_all(self, _ready: macro_steps.PreparedStep) -> None:
        self.select_all()

    def _macro_run_deselect(self, _ready: macro_steps.PreparedStep) -> None:
        self.deselect()

    # -- Session state --------------------------------------------------------

    def _macro_session(self) -> _Session:
        return _Session(
            self.mode,
            self._current_tool,
            self.tool_option_values(),
            self.terrain_panel.terrain_id(),
            self.terrain_target_combo.currentIndex(),
            (self._clone.anchor, self._clone.offset),
            self._eyedropper_return_tool,
            self._region,
            self.units_panel.pick_state(),
            self.units_panel.owner_id(),
            self._place_rotation,
            self._place_roll_const,
            self._unit_filter,
            tuple(self._selection),
        )

    def _macro_restore(self, session: _Session, refused: bool) -> None:
        """Puts the user's own mode, tool, options, picks and clone source back,
        refused run or not. An applied run's region stays whatever it selected,
        as after a paste; a refused run puts the user's region and selected units back."""
        if refused and self._region != session.region:
            self.on_region_selected(session.region)
        if self.mode != session.mode:
            self.mode_combo.setCurrentText(settings.MODE_LABELS[session.mode])
        self.reset_tool_options_to(session.options)
        self.terrain_panel.set_terrain(session.terrain_id)
        self.terrain_target_combo.setCurrentIndex(session.target_index)
        # The filter changes what the canvas shows, so it goes back first; Owner before the pick, as a step sets them.
        self._macro_set_unit_filter(session.unit_filter)
        panel = self.units_panel
        if panel.owner_id() != session.owner:
            panel.select_owner(session.owner)
        panel.restore_pick_state(session.pick)
        self._place_rotation, self._place_roll_const = session.place_rotation, session.place_roll_const
        action = getattr(self, f"{session.tool}_action")
        if action.isEnabled() and self._current_tool != session.tool:
            action.setChecked(True)
        # Entering the Eyedropper above takes the run's last tool as its return tool.
        self._eyedropper_return_tool = session.eyedropper_return
        # run_macro()'s trailing _update_tool_enabled() redraws the clone marker.
        self._clone.anchor, self._clone.offset = session.clone
        if refused and list(session.selection) != self._selection:
            # A place step selects what it placed; the rollback leaves the keys of units it took away.
            self._selection = list(session.selection)
            self._refresh_selection_view()
