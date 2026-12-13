"""ViewerWindow's undo history: the edit actions' state, undo, redo, history moves and the refresh after one."""

from __future__ import annotations

import contextlib
import dataclasses

from descape import (
    debug_log,
    gc_hold,
    perf_trace,
    render_cache_splice,
    script_menu,
    scripting,
    unit_sprites,
)
from descape.edit_history import (
    CompositeDiffRecord,
    HistoryMoveFailed,
    TileDiffRecord,
    UnitDiffRecord,
    elevation_only_indices,
)
from descape.render_cache_splice import UnitSplice
from descape.scatter_dialog import region_tiles
from descape.text_edits import _MultiLineEdit
from descape.unit_filter import GAIA_PLAYER_ID
from descape.unit_model import UnitEditModel
from descape.viewer_render import STEPPED_FULL_RERENDER_THRESHOLD

# Flat only. Batch splice ~0.3-0.4ms per spliced unit (eager patch), wholesale ~20us per map
# unit: splice only below 1/16 of the map's units. Measured by tools/bench_stroke_end.py when the
# patch still covered every resident level; it covers the visible one since TASK-442.
_SPLICE_COST_RATIO = 16

# `rotation`'s place in unit_model.unit_state()'s tuple.
_ROTATION = 3


def _rotation_only(old: tuple, new: tuple) -> bool:
    """Whether two unit_state() tuples differ in `rotation` and nothing else."""
    return old[:_ROTATION] == new[:_ROTATION] and old[_ROTATION + 1 :] == new[_ROTATION + 1 :]


@dataclasses.dataclass
class _PendingRefresh:
    """A deferred history move's window refresh (_move_history(defer=True)):
    the arguments _refresh_after_history_move() would have taken, plus the
    moved `record` for _refresh_merged()'s net E. `done` once flushed or
    folded, so no error path runs it twice."""

    kinds: set
    dirty: list
    splices: list | None
    batch: bool
    elev_changed: set
    record: object
    done: bool = False


class _ViewerHistoryMixin:
    """ViewerWindow's undo and redo (viewer.py's docstring has the split's rules)."""

    def _update_edit_actions(self) -> None:
        # The post-edit sweep: an edit under a still pointer must not leave the readout on the old tile (TASK-419).
        self._refresh_hover_text()
        self._refresh_paste_move_validity()
        if self._lift is not None and self._live_lift() is None:
            self._set_lift(None)
        self._push_region_movable()  # TASK-448: after both sweeps, so a lapsed lift stops dragging
        box = self._focused_text_box()
        if box is not None:
            self.undo_action.setEnabled(box.document().isUndoAvailable())
            self.redo_action.setEnabled(box.document().isRedoAvailable())
            return
        can_undo = self.scenario is not None and self.edit_history.can_undo
        can_redo = self.scenario is not None and self.edit_history.can_redo
        self.undo_action.setEnabled(can_undo)
        self.redo_action.setEnabled(can_redo)

    def _focused_text_box(self) -> _MultiLineEdit | None:
        """The multi-line box Edit > Undo/Redo act on (GH #38), or None for
        EditHistory. A box deleted by a form rebuild reads as None."""
        box = self._text_undo_box
        if box is None:
            return None
        try:
            box.document()
        except RuntimeError:
            self._text_undo_box = None
            return None
        return box

    def _menu_bar_held_box(self) -> _MultiLineEdit | None:
        """TASK-648: the docked box the menu bar's keyboard mode took focus from,
        still uncommitted, or None. A box deleted by a form rebuild reads as None."""
        box = self._menu_bar_box
        if box is None:
            return None
        try:
            box.document()
        except RuntimeError:
            self._menu_bar_box = None
            return None
        return box

    def _release_menu_bar_box(self) -> None:
        """TASK-648: a mode switch hides the held box, so it commits now and stops being the Undo target."""
        held, self._menu_bar_box = self._menu_bar_held_box(), None
        if held is None:
            return
        with contextlib.suppress(RuntimeError):
            held.editingFinished.emit()
        if self._focused_text_box() is held:
            held.document().undoAvailable.disconnect(self._on_text_undo_available)
            held.document().redoAvailable.disconnect(self._on_text_undo_available)
            self._text_undo_box = None
            self._update_edit_actions()

    def _on_app_focus_changed(self, old, new) -> None:
        """GH #38: while one of this window's _MultiLineEdit boxes has focus,
        the Edit menu follows its document's own undo stack. Opening the menu
        leaves focusWidget() on the box (a popup focus-out, which the box also
        exempts from committing), so the menu stays live while it is open.
        While the menu bar's keyboard mode holds a box (TASK-648), the menu
        follows that box until focus lands elsewhere here, which commits it."""
        # GH #64, #387: a move from a box into another of this window's windows (a floating dock) commits it,
        # as the same click would with everything docked. A WM may report it in two steps, via no focus widget.
        if isinstance(old, _MultiLineEdit) and self._owns_widget(old):
            self._left_window_box = old
        if new is not None:
            left, self._left_window_box = self._left_window_box, None
            if left is not None and self._owns_widget(new):
                # A deleted box (the form rebuilt) raises on window() too.
                with contextlib.suppress(RuntimeError):
                    if new.window() is not left.window():
                        left.editingFinished.emit()
        # TASK-648: the bar's keyboard mode holds a docked box (its focus-out is exempt); focus landing on
        # anything else here commits it. Focus moving to no widget or another window (a switch) keeps it.
        bar = self.menuBar()
        if new is bar and isinstance(old, _MultiLineEdit) and self.isAncestorOf(old):
            self._menu_bar_box = old
        elif new is not bar and self._owns_widget(new):
            held, self._menu_bar_box = self._menu_bar_held_box(), None
            if held is not None and held is not new:
                with contextlib.suppress(RuntimeError):
                    held.editingFinished.emit()
        # GH #137: before the early return, which every non-box move takes.
        self._update_clipboard_actions()
        if isinstance(new, _MultiLineEdit) and self._owns_widget(new):
            box = new
        else:
            box = self._menu_bar_held_box() if new is bar else None
        if box is self._text_undo_box:
            return
        old_box = self._focused_text_box()
        if old_box is not None:
            document = old_box.document()
            document.undoAvailable.disconnect(self._on_text_undo_available)
            document.redoAvailable.disconnect(self._on_text_undo_available)
        self._text_undo_box = box
        if box is not None:
            box.document().undoAvailable.connect(self._on_text_undo_available)
            box.document().redoAvailable.connect(self._on_text_undo_available)
        self._update_edit_actions()

    def _on_text_undo_available(self, _available: bool) -> None:
        self._update_edit_actions()

    def undo(self) -> None:
        box = self._focused_text_box()
        if box is not None:
            box.undo()
            return
        if self.scenario is None or self._replaying:
            return
        self._move_history(self.edit_history.peek_undo(), self.edit_history.undo, "Undo")

    def redo(self) -> None:
        box = self._focused_text_box()
        if box is not None:
            box.redo()
            return
        if self.scenario is None or self._replaying:
            return
        self._move_history(self.edit_history.peek_redo(), self.edit_history.redo, "Redo")

    def _move_history(
        self,
        record,
        move,
        action: str,
        quiet: bool = False,
        undo: bool | None = None,
        note: bool = True,
        defer: bool = False,
    ) -> _PendingRefresh | None:
        with gc_hold.editing():
            try:
                with perf_trace.op(action):
                    return self._move_history_traced(record, move, action, quiet, undo, note, defer)
            finally:
                # The Cliff hover ghost reads the map's cliffs: re-resolve it at the cursor, after a stopped move too.
                self.map_view.refresh_cliff_ghost()

    def _move_history_traced(
        self,
        record,
        move,
        action: str,
        quiet: bool = False,
        undo: bool | None = None,
        note: bool = True,
        defer: bool = False,
    ) -> _PendingRefresh | None:
        """One undo or redo step: read what the record needs *before* the
        cursor moves, move it, then hand the rest to
        _refresh_after_history_move() (shared with the History window's jump,
        so the two cannot drift apart).

        Batch D's D6: a plain UnitDiffRecord for a fields_only edit (Move/
        Nudge/Rotate/Set field/gate orientation) exposes unit_field_entries,
        which lets the unit branch below build one render_cache_splice.UnitSplice
        per touched unit -- the same scoped _after_unit_mutation() path
        _unit_edit() itself takes -- instead of the wholesale invalidation
        every other unit record (place/delete/reassign/paste, or a
        CompositeDiffRecord, neither of which carries that attribute) still
        gets. The pre-mutation footprint has to be read before `move()` runs
        below: by the time the unit branch is reached the model has already
        been put back to the record's other side.

        An add/remove record, alone or in its CompositeDiffRecord, gets the
        same scoped path through _membership_diff() in every style: the tail
        shape (every snapshotted player a pure tail append or truncation:
        Paste Region, Place, a wall run) or the ordered one (units leave and
        arrive mid-list in any players: Delete, Draw's Trees/Eye candy, Mirror
        Map), each with the walls it reshaped beside it, a wall add or remove
        included (TASK-031.44 lifted TASK-739's Stepped/Sloped gate).

        E, the tiles a unit record's tile child changes the elevation of, goes
        to _refresh_after_history_move() as elev_changed, which then runs the
        unit sources before the tile patch (Stepped/Sloped).

        `move` may also be a record's own undo or redo, applied with the
        cursor left alone (a paste step's rewind, TASK-748): `undo` then says
        which direction it is. `note` False keeps the move out of
        _last_history_move, which the paste re-arm reads.

        `defer` (quiet only; a paste step's rewind, TASK-031.30) moves the
        models and builds the splices as above, then returns the window's
        refresh as a _PendingRefresh instead of running it, for the re-paste
        to merge with its own (_refresh_merged()). A HistoryMoveFailed still
        refreshes at once.
        """
        assert quiet or not defer, "a deferred history move is an internal step: quiet only"
        if record is None:
            # Still logs, exactly as paste_region() and fill do on a genuine
            # no-op: silently doing nothing reads as a broken keybind rather
            # than as an empty history.
            self._update_edit_actions()
            self._log_status(f"Nothing to {action.lower()}")
            return None
        field_entries = getattr(record, "unit_field_entries", None)
        with perf_trace.phase("history_diff"):
            old_footprints = (
                [(player_id, index, unit, *self._unit_footprint(unit)) for player_id, index, unit in field_entries]
                if field_entries
                else None
            )
            backward = move == self.edit_history.undo if undo is None else undo
            membership = None if field_entries else self._membership_diff(record, backward)
            elevation_only = self._flat_elevation_only([record])
        elev_changed = set()
        if "unit" in record.kinds():
            # Its own leaf phase, not inside history_diff: phase times sum flat, so nesting double-counts.
            with perf_trace.phase("elev_predict"):
                elev_changed = self._elevation_changed_tiles(record)
        collapse = self.trigger_panel.collapse_snapshot() if "trigger" in record.kinds() else None
        try:
            with perf_trace.phase("history_restore"):
                dirty = move(
                    self.scenario.map_manager.terrain,
                    self.trigger_edits,
                    self.option_edits,
                    self.unit_edits,
                    self.message_edits,
                )
        except HistoryMoveFailed as exc:
            # The precomputed splices assumed a finished move: refresh wholesale, then crash-report as before.
            self.trigger_panel.follow_collapse(collapse)
            self._refresh_after_history_move(exc.kinds, exc.touched)
            self._log_status(f"{action} stopped: {exc}", level=debug_log.WARNING)
            raise
        self.trigger_panel.follow_collapse(collapse)
        splices = None
        if old_footprints is not None:
            splices = []
            for player_id, index, unit, old_own, old_tiles in old_footprints:
                new_own, new_tiles = self._unit_footprint(unit)
                splices.append(UnitSplice(player_id, index, unit, old_own, new_own, old_tiles, new_tiles))
        elif membership is not None:
            splices, arriving = membership
            for player_id, index, unit in arriving:
                own, tiles = self._unit_footprint(unit)
                splices.append(UnitSplice(player_id, index, unit, None, own, (), tiles))
            # Stepped/Sloped uncapped (TASK-031.61 A3): past the cap the cache refuses with `cap` itself.
            splices = self._if_spliceable(
                splices, cap=None if self._render_style != "flat" else render_cache_splice.UNIT_SPLICE_MAX_UNITS
            )
        if note:
            # Read by the refresh's validity sweep, which re-arms a paste step (TASK-748).
            self._last_history_move = record
        if defer:
            return _PendingRefresh(
                record.kinds(), list(dirty), splices, membership is not None, elev_changed, record
            )
        # `record.kinds()`, not `record.kind`: a CompositeDiffRecord
        # (phase 2.8's region paste) can carry more than one domain in a
        # single record, and each still needs the same refresh a plain
        # record of that domain would get.
        self._refresh_after_history_move(
            record.kinds(), dirty, splices, batch=membership is not None, elev_changed=elev_changed,
            elevation_only=elevation_only,
        )
        # quiet: a region move undoes its own previous paste as an internal
        # step, and logging "Undo: Paste Region" there would read as the
        # user's own undo. Suppresses only this line, nothing else.
        if not quiet:
            self._log_status(f"{action}: {record.label}")
        return None

    @contextlib.contextmanager
    def _event_pump_guards(self):
        """The trigger parse's guards (_run_first_trigger_parse()) for a span
        that pumps events on a half-edited map: no warm, zoom preframe, held
        pan or unit model prebuild runs inside it. Entered before the span's
        first pump. `_busy` is the caller's: run_code() holds it throughout,
        a macro run only inside its own pump (viewer_macros.py)."""
        self._cancel_warms()
        self.map_view.hold_preframes(True)
        self.map_view.release_held_pan()
        prebuild_owed = self._unit_model_prebuild.is_active
        self._unit_model_prebuild.cancel()
        self._first_parse_running = True
        try:
            yield
        finally:
            self._first_parse_running = False
            self.map_view.hold_preframes(False)
            if self.isVisible():
                self.map_view.repoll_viewport()
            if prebuild_owed and self.unit_edits is None:
                self._schedule_unit_model_prebuild()

    def run_code(self, title: str, label: str, fn):
        """Runs `fn(run)`, a script or an addon command, inside one
        scripting.ScriptRun on the open document, then refreshes the window as
        an undo would (_move_history()) and reports. `fn` returns the
        ScriptOutcome; the run itself pushes its one record or rolls back.

        The caller has checked script_menu.refusal(). Busy for the span, with
        the trigger parse's guards (_run_first_trigger_parse()): the progress
        dialog pumps events, so no warm, held pan or unit model prebuild may
        run on a half-edited map. A failed run refreshes what it rolled back
        too, since the canvas may have painted mid-run state meanwhile."""
        if self.scenario is None:
            return None
        scenario = self.scenario
        outcome = None

        def unit_model() -> UnitEditModel:
            # Not _ensure_unit_edits(): its box would land mid-run. The run reports the raise.
            if self.unit_edits is None:
                self.unit_edits = UnitEditModel(scenario)
            return self.unit_edits

        def selected_tiles():
            mm = scenario.map_manager
            return () if self._region is None else region_tiles(self._region, mm.map_width, mm.map_height)

        with gc_hold.editing():
            progress = script_menu.Progress(self, title)
            # Read once: the pick index is not updated mid-run, so a later read could name removed units.
            selected = [entry.unit for entry in self._selected_unit_entries()]
            run = scripting.ScriptRun(
                scenario,
                self.edit_history,
                model=self.unit_edits,
                model_getter=unit_model,
                selected_units=lambda: selected,
                selected_tiles=selected_tiles,
                progress=progress,
            )
            try:
                with self._event_pump_guards():
                    was_busy, self._busy = self._busy, True
                    try:
                        outcome = fn(run)
                    finally:
                        progress.close()
                        self._busy = was_busy
            finally:
                if outcome is None:
                    # A KeyboardInterrupt and its kind: the run rolled back first, so repaint all it may have touched.
                    everything = list(range(len(scenario.map_manager.terrain)))
                    self._refresh_after_history_move(frozenset({"tile", "unit"}), everything)
            try:
                record = outcome.record
                if record is not None:
                    kinds = record.kinds()
                    elev = self._elevation_changed_tiles(record) if "unit" in kinds else set()
                    self._refresh_after_history_move(kinds, record.touched_indices(), None, elev_changed=elev)
                elif outcome.rolled_back or (run.expected and not outcome.ok):
                    # A unit the facade moved away and back is not in rolled_back, yet the canvas may show it away.
                    kinds = frozenset(
                        kind for kind, part in (("tile", "terrain"), ("unit", "units")) if part in outcome.rolled_back
                    ) | ({"unit"} if run.expected else set())
                    self._refresh_after_history_move(kinds, list(outcome.touched))
                else:
                    self._update_edit_actions()
            finally:
                self.map_view.refresh_cliff_ghost()
        script_menu.report(self, outcome)
        return outcome

    def _if_spliceable(self, splices: list[UnitSplice] | None, cap: int | None = None) -> list[UnitSplice] | None:
        """`splices` for the scoped repaint (_patch_unit_edit_cache()), or
        None for the lazy whole-canvas one. Used by the batch callers (Draw's
        stroke end, membership undo/redo, the multi-unit wall paths and a
        units-only Paste, TASK-031.44), not the single-unit tools, whose
        small eager patch is always the cheaper of the two. None past `cap`
        splices when one is given (Flat's membership undo/redo; Stepped/Sloped
        pass none since TASK-031.61 A3, leaving the cap to the cache).

        Stepped/Sloped: always `splices`. invalidate_units(splices) either
        splices every level, splices the visible one alone past the caps
        (TASK-031.61 c2x), or falls back to a source rebuild that the sprite
        memo keeps cheap, and the whole-canvas path pays that same rebuild. Whether the
        bbox is then patched eagerly or only evicted is
        _patch_unit_edit_cache()'s call, by area.

        Flat has no memo, so a batch its cache refuses would pay the icon
        layer rebuild inside the eager patch: None then, and past
        1/_SPLICE_COST_RATIO of the map's units."""
        if splices is None or self._cache is None or (cap is not None and len(splices) > cap):
            return None
        if self._render_style == "flat":
            total = sum(len(units) for units in self.scenario.unit_manager.units)
            if len(splices) * _SPLICE_COST_RATIO > total or not self._cache.can_splice(splices):
                return None
            return splices
        return splices

    def _membership_diff(self, record, undo: bool):
        """The undo/redo counterpart of Draw's stroke-end and Paste Region's
        splices: for a unit record that only adds or removes units (the tail
        shape also reshapes walls in place), alone or as a CompositeDiffRecord
        child, returns (removal and reshape splices, [(player_id,
        index, unit), ...] still to add) with the removals' footprints read now,
        before `move()` restores anything. The arriving units' footprints must
        be read after it. None (the wholesale path) for any other shape.

        Two shapes, every style. A GAIA-only record (Trees/Eye candy, GAIA
        Place/Delete/Scatter) takes _ordered_membership_diff() alone. Any other
        (Paste Region, Place, Delete, a wall run, Mirror Map) tries
        _tail_membership_diff() first, the proven paste path, then the ordered
        diff. Flat refuses first when a player's list length moves past
        UNIT_SPLICE_MAX_UNITS, so a big paste reads no footprints."""
        children = record.children if isinstance(record, CompositeDiffRecord) else [record]
        unit_records = [c for c in children if isinstance(c, UnitDiffRecord)]
        if len(unit_records) != 1:
            return None
        current, target = unit_records[0].before, unit_records[0].after
        if undo:
            current, target = target, current
        players = getattr(current, "players", None)
        if players is None or set(players) != set(target.players):
            return None
        flat = self._render_style == "flat"
        if flat and any(
            abs(len(now.units) - len(target.players[p].units)) > render_cache_splice.UNIT_SPLICE_MAX_UNITS
            for p, now in players.items()
        ):
            return None
        if set(players) != {GAIA_PLAYER_ID}:
            tail = self._tail_membership_diff(players, target.players)
            if tail is not None:
                return tail
        return self._ordered_membership_diff(players, target.players)

    def _tail_membership_diff(self, now_players: dict, then_players: dict):
        """_membership_diff()'s paste shape: every snapshotted player's list is
        a pure tail append (`then == now + tail`) or a pure tail truncation, and
        no unit is on both sides (so a Convert of a list's last unit is
        refused). The units that stay keep their state, except a
        rotation-variant wall whose `rotation` alone differs: the wall planners'
        neighbour rewrites (wall_run.apply_rewrites(), TASK-585) that a paste or
        wall run records. Each such wall rides along as a same-tile splice after
        the removals (TASK-031.97). No cap: the cache picks splice, in-place or
        wholesale."""
        removals: list[UnitSplice] = []
        rewrites: list[UnitSplice] = []
        arriving: list[tuple[int, int, object]] = []
        for player_id, now in now_players.items():
            then = then_players[player_id]
            keep = min(len(now.units), len(then.units))
            if any(a is not b for a, b in zip(now.units[:keep], then.units[:keep], strict=True)):
                return None
            if now.states[:keep] != then.states[:keep]:
                for index in range(keep):
                    old, new = now.states[index], then.states[index]
                    if old == new:
                        continue
                    unit = now.units[index]
                    if not _rotation_only(old, new) or not unit_sprites.rotation_variant_eligible(unit.unit_const):
                        return None
                    own, tiles = self._unit_footprint(unit)
                    rewrites.append(UnitSplice(player_id, index, unit, own, own, tiles, tiles))
            for index in range(keep, len(now.units)):
                unit = now.units[index]
                own, tiles = self._unit_footprint(unit)
                removals.append(UnitSplice(player_id, index, unit, own, None, tiles, ()))
            arriving.extend((player_id, index, then.units[index]) for index in range(keep, len(then.units)))
        if {id(s.unit) for s in removals} & {id(unit) for _p, _i, unit in arriving}:
            return None
        return removals + rewrites, arriving

    def _ordered_membership_diff(self, now_players: dict, then_players: dict):
        """_membership_diff()'s ordered shape, over every snapshotted player's
        two snapshots: units leave and arrive anywhere in a list, the staying
        units keep their relative order and their state, except a
        rotation-variant wall whose `rotation` alone differs (as in
        _tail_membership_diff()). A rewrite's splice carries its post-move
        index, which Flat's row splice and Stepped's in-place check read on the
        restored lists; a removal's carries its pre-move one. None for a unit
        on both sides in different players (a Convert), and on Flat past
        UNIT_SPLICE_MAX_UNITS splices in total. Stepped/Sloped have no cap here
        (TASK-031.61 A3): the cache splices the visible level alone or refuses
        with `cap`, and the repaint stays scoped."""
        leaving: list[tuple[int, int, object]] = []
        changed: list[tuple[int, int, object]] = []
        arriving: list[tuple[int, int, object]] = []
        for player_id, now in now_players.items():
            then = then_players[player_id]
            now_states = {id(u): state for u, state in zip(now.units, now.states, strict=True)}
            then_ids: set[int] = set()
            for index, (unit, state) in enumerate(zip(then.units, then.states, strict=True)):
                then_ids.add(id(unit))
                known = now_states.get(id(unit))
                if known is None:
                    arriving.append((player_id, index, unit))
                elif known != state:
                    if not _rotation_only(known, state) or not unit_sprites.rotation_variant_eligible(unit.unit_const):
                        return None
                    changed.append((player_id, index, unit))
            # Flat's rows follow list order, and a splice cannot reorder the units that stay.
            staying_now = [id(u) for u in now.units if id(u) in then_ids]
            if staying_now != [id(u) for u in then.units if id(u) in now_states]:
                return None
            leaving.extend((player_id, index, unit) for index, unit in enumerate(now.units) if id(unit) not in then_ids)
        if {id(unit) for _p, _i, unit in leaving} & {id(unit) for _p, _i, unit in arriving}:
            return None
        cap = render_cache_splice.UNIT_SPLICE_MAX_UNITS
        if self._render_style == "flat" and len(leaving) + len(changed) + len(arriving) > cap:
            return None
        # Footprints only once the cap has passed: a big balanced record reads none.
        splices = []
        for player_id, index, unit in leaving:
            own, tiles = self._unit_footprint(unit)
            splices.append(UnitSplice(player_id, index, unit, own, None, tiles, ()))
        for player_id, index, unit in changed:
            own, tiles = self._unit_footprint(unit)
            splices.append(UnitSplice(player_id, index, unit, own, own, tiles, tiles))
        return splices, arriving

    def _flat_elevation_only(self, records) -> set[int] | None:
        """In Flat, the tiles `records` change only the elevation of
        (elevation_only_indices()); None elsewhere. Read before the move or
        after, records being immutable once pushed."""
        if self._terrain_style != "flat" or not any("tile" in r.kinds() for r in records):
            return None
        return elevation_only_indices(records)

    def _refresh_after_history_move(
        self, kinds, dirty, splices=None, batch: bool = False, elev_changed: set | None = None,
        elevation_only: set[int] | None = None,
    ) -> None:
        """Everything the window has to put back in step once the history
        cursor has moved and the models have been restored -- shared by
        undo/redo (_move_history above) and by the History window's multi-step
        jump (_on_history_jump), so the two cannot drift apart.

        Branches on `kinds` rather than on a record: a trigger record needs
        the trigger panel rebuilt and yields no tile indices, a tile record
        needs the incremental repaint, either a trigger or an option record
        needs the Map Options form put back in step with the models, and a
        unit record needs the render caches invalidated and the
        selection/inspector reconciled (_after_unit_mutation()).

        _update_title() runs here rather than in _apply_dirty(), which
        early-returns on an empty index list: since a trigger undo produces no
        dirty tiles, the window's "*" marker would otherwise never update on
        one. Every other _apply_dirty() caller already updates the title
        itself.

        `splices` is Batch D's D6 scoped unit path: a list of UnitSplice for a
        fields_only record or a membership change (_membership_diff()), or None
        for the wholesale invalidation. A jump
        always passes None -- its span reads each record's old footprints
        immediately before that record moves, which a one-shot multi-record
        move cannot do. `batch` marks the membership case for
        _after_unit_mutation().

        `elev_changed` is E, the tiles the record's tile child changed the
        elevation of (a jump passes None). A unit record with a non-empty E on
        Stepped/Sloped (the paste composite, Mirror Map) runs its unit sources
        BEFORE the tile patch, as Paste Region does: the patch then reads
        units_by_tile that agrees with the units (_flush_pending), and a gen
        bump lands before its one level build rather than throwing it away.
        The level splice is skipped when the patch will bump the gen anyway
        (_elevation_bumps_anyway()). This skips _patch_unit_edit_cache() and
        its ordering constraint; _after_unit_mutation(changed=None) rebuilds
        the pick index in Units mode (and rebuilds or drops it elsewhere).
        Everything else keeps the tiles-first order below, where a tile patch
        that took a full branch (_apply_dirty() returns True) runs the unit
        step wholesale: a re-rendered cache was built from the restored units,
        so the splices would insert an add twice (TASK-031.61 A2b), and A5's
        in-place refresh rebuilds Sloped's unit layers from them too. The
        sources-first branch needs no such rule: its splices run on the
        pre-move sources, before any full branch.

        On the tiles-first branch, Stepped/Sloped splices that touch a tile
        composite the terrain once (TASK-031.61 A4): the tile patch runs only
        its source half (_apply_dirty()'s `deferred`) and the unit step
        repaints the union of the terrain bbox and its own. Patching the
        terrain first would recomposite chunks the unit step then evicts.
        `dirty` goes with the bbox as terrain_tiles (TASK-031.61 C1), so
        Stepped's per-chunk rects can size the terrain by block of tiles.

        `elevation_only` (Flat only, else None): the tiles the moved records
        changed only the elevation of (_flat_elevation_only()). They leave
        `dirty` before either branch, since neither Flat render path reads
        elevation: an elevation-only move repaints nothing, and a mixed one
        patches, and counts against the thresholds, its painted tiles alone.
        When that empties `dirty`, the terrain memos are still reset and the
        warms re-armed, as _apply_dirty() would have.

        terrain_current: that scoped unit step is told the terrain mirrors
        are current (_after_unit_mutation()). Every tile the move restored
        whose terrain or layer changed is in `dirty` (the tiles
        `elevation_only` drops kept both, so their mirror entries did not
        change), and _apply_dirty() re-read the mirrors over it on each
        branch that leaves the splices standing (patch(), A4's
        patch_sources(), or top-down Flat's patch_rects() and its eviction,
        which keeps terrain_changed); a full branch runs the unit step
        wholesale. Not inside an open Erase stroke, whose Terrain Overlay
        writes are not in the mirrors until it ends.
        """
        # Undo/redo rewrites what the armed field and its form show.
        self.disarm_unit_picker()
        if elevation_only and dirty:
            # Flat draws no elevation (test_an_elevation_edit_changes_no_flat_pixel): those tiles' pixels stand.
            kept = [i for i in dirty if i not in elevation_only]
            if not kept:
                self._reset_terrain_memos()
                with perf_trace.phase("warm_restart"):
                    self._cancel_warms()
                    self._start_level_warm()
            dirty = kept
        sources_first = (
            "unit" in kinds and bool(elev_changed) and self._cache is not None and self._render_style != "flat"
        )
        if sources_first:
            self._cancel_warms()
            with perf_trace.phase("elev_predict"):
                bumps = self._elevation_bumps_anyway(elev_changed)
            self._sources_first_refresh(splices, dirty, bumps)
        else:
            # A4: Stepped/Sloped splices that touch a tile composite the terrain bbox with their own.
            deferred = (
                []
                if "unit" in kinds and self._cache is not None and self._render_style != "flat"
                and splices and any(s.old_tiles or s.new_tiles for s in splices)
                else None
            )
            full = self._apply_dirty(dirty, deferred=deferred)
        if "unit" in kinds and not sources_first:
            # A full branch rebuilt the cache (or Sloped's unit layers) from the restored units: no splicing.
            if splices is not None and not full:
                # _after_unit_mutation() leaves the pick index alone whenever
                # `changed` is given, trusting the call site: here this method,
                # which patches it from the splices (TASK-764) or rebuilds.
                if self.mode == "units":
                    with perf_trace.phase("unit_index"):
                        self._patch_unit_index_for_splices(splices)
                # _apply_dirty() above re-read the mirrors over `dirty`; an open Erase stroke's writes are not in them.
                self._after_unit_mutation(
                    splices, batch=batch, terrain_bbox=deferred[0] if deferred else None,
                    terrain_current=self._erase is None, terrain_tiles=dirty if deferred else None,
                )
            else:
                self._after_unit_mutation()
        if "trigger" in kinds and self.mode == "triggers":
            # Rebuilt wholesale rather than patched: the panel is a read-only
            # view over the parsed manager, and an undo can change trigger
            # membership, order and ids at once.
            self._show_triggers()
        if "trigger" in kinds:
            self.trigger_panel.refresh_variables()
            # Mode-free: the overlay persists into View, where the panel is not refreshed.
            self._rederive_trigger_overlay()
            # Mode-free too, so a trigger undo from any mode reaches Find (GH #144).
            self._find_triggers_bumped()
            self._invalidate_trigger_ranges()
        if kinds & {"options", "trigger"}:
            # Both kinds, not just "options": the exec-order row is shown in
            # the Map Options panel but recorded as a trigger edit, so undoing
            # one produces a "trigger" record while the user is looking at this
            # form. A no-op outside the mode.
            self._repopulate_map_options()
        if "options" in kinds:
            # A Players mode field, and a Diplomacy grid cell, both ride an
            # OptionsDiffRecord too (decision 1), so their own undo/redo
            # must refresh those panels the same way -- a no-op outside
            # their own mode, same as the call above.
            self._repopulate_players()
            self._repopulate_diplomacy()
            # Runs after the caller's move has applied the undo/redo to
            # option_edits, so the recompute reads the post-move pending values.
            self._after_player_color_change()
            # An undone Number of Players edit changes the stats combo's list, and Swap's gate.
            self._repopulate_stats_players()
            self._regate_swap()
            self._update_technical_info()
            self._refresh_colour_mood_preview()
            # A civ, start age or Disables change moves the Inspector's technology range line (GH #49 slice 3).
            self._show_tech_range_line()
        elif "trigger" in kinds:
            self._update_player_stats()
        if "messages" in kinds:
            self._repopulate_messages()
        self._update_title()
        self._update_edit_actions()

    def _flush_pending_refresh(self, pending: _PendingRefresh | None, wholesale: bool = False) -> None:
        """Runs a deferred history move's own refresh, unmerged; a no-op once done."""
        if pending is None or pending.done:
            return
        pending.done = True
        self._refresh_after_history_move(
            pending.kinds,
            pending.dirty,
            None if wholesale else pending.splices,
            batch=pending.batch,
            elev_changed=pending.elev_changed,
        )

    def _merge_crosses_cap(
        self, pending: _PendingRefresh, paste_record, paste_splices, dirty: list, net_elev: set
    ) -> bool:
        """Whether the merged refresh crosses a bound neither half crosses alone,
        where one refresh would cost more than two: a splice cap (the in-place
        gen bump, or the visible-only splice), the full re-render threshold, or
        the elevation re-anchor's seed cap (a skipped level splice and a build)."""
        if pending.splices is not None and paste_splices is not None:
            halves = (len(pending.splices), len(paste_splices))
            splice_caps = (
                min(render_cache_splice.UNIT_SPLICE_MAX_UNITS, render_cache_splice._COMPONENT_SPLICE_MAX_UNITS),
                render_cache_splice.VISIBLE_SPLICE_MAX_UNITS,
            )
            if any(sum(halves) > cap >= max(halves) for cap in splice_caps):
                return True
        halves = (len(pending.dirty), len(paste_record.touched_indices()))
        if len(dirty) > STEPPED_FULL_RERENDER_THRESHOLD >= max(halves):
            return True
        if not net_elev or self._render_style == "flat":
            return False
        # Each half's seeds against the map as it now is: an estimate, asked only when the merge would bump.
        with perf_trace.phase("elev_predict"):
            return (
                self._elevation_bumps_anyway(net_elev)
                and not self._elevation_bumps_anyway(pending.elev_changed)
                and not self._elevation_bumps_anyway(self._elevation_changed_tiles(paste_record))
            )

    def _net_elevation_changed(self, pending: _PendingRefresh, paste_record) -> set[tuple[int, int]]:
        """Net E of a deferred undo plus a re-paste: the tiles whose elevation
        now differs from what the caches last saw, the map before that undo.
        Empty in Flat+Iso, as _elevation_changed_tiles()."""
        if self._terrain_style == "flat":
            return set()
        seen: dict[int, int] = {}
        # The pre-undo elevation: the undone record's `new` side, else the paste's `old` side.
        for record, undone in ((pending.record, True), (paste_record, False)):
            children = record.children if isinstance(record, CompositeDiffRecord) else [record]
            for child in children:
                if isinstance(child, TileDiffRecord):
                    for i, old, new in child.changes:
                        seen.setdefault(i, (new if undone else old)[1])
        terrain = self.scenario.map_manager.terrain
        return {(terrain[i].x, terrain[i].y) for i, elevation in seen.items() if terrain[i].elevation != elevation}

    def _refresh_merged(self, pending: _PendingRefresh, paste_record, paste_splices) -> bool:
        """One refresh for a deferred undo and the re-paste after it (TASK-031.30):
        the models are final, the caches still pre-undo. Splices are the
        undo's removals then the paste's adds, or wholesale when either side
        has none. False, with nothing run, when the merge would cross a cap
        (_merge_crosses_cap()): the caller then flushes `pending` and runs the
        paste's own refresh."""
        dirty = sorted(set(pending.dirty) | set(paste_record.touched_indices()))
        net_elev = self._net_elevation_changed(pending, paste_record)
        if self._merge_crosses_cap(pending, paste_record, paste_splices, dirty, net_elev):
            return False
        splices = None
        if pending.splices is not None and paste_splices is not None:
            splices = pending.splices + paste_splices
        # Done only once nothing above can raise: a raise before here leaves the caller's wholesale flush.
        pending.done = True
        self._refresh_after_history_move(
            pending.kinds | paste_record.kinds(), dirty, splices, batch=True, elev_changed=net_elev
        )
        return True
