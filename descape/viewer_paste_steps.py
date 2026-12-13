"""ViewerWindow's armed paste (GH #197, TASK-748): moving, turning and flipping
the region just pasted, each step its own undo record, and the re-arm that
keeps the paste live when undo, redo or a History jump lands on one of them."""

from __future__ import annotations

import contextlib
import dataclasses
from typing import NamedTuple

from descape import debug_log, edit_history, gc_hold, region_transform
from descape.edit_history import CompositeDiffRecord, TileDiffRecord
from descape.mirror_tools import compose, walls_are_radian
from descape.viewer_common import _reshaping_clause

# A step's undo record label, by region_transform direction; a drag is _MOVE_LABEL.
_STEP_LABELS = {
    region_transform.ROTATE_CW: "Rotate Pasted Region ↻",
    region_transform.ROTATE_CCW: "Rotate Pasted Region ↺",
    region_transform.ROTATE_HALF: "Rotate Pasted Region 180°",
    region_transform.FLIP_WEST_NORTH: "Flip Pasted Region West ↔ North",
    region_transform.FLIP_WEST_SOUTH: "Flip Pasted Region West ↔ South",
}
_MOVE_LABEL = "Move Pasted Region"

_STEP_STATUS = {
    region_transform.ROTATE_CW: "Rotated pasted region ↻",
    region_transform.ROTATE_CCW: "Rotated pasted region ↺",
    region_transform.ROTATE_HALF: "Rotated pasted region 180°",
    region_transform.FLIP_WEST_NORTH: "Flipped pasted region West ↔ North",
    region_transform.FLIP_WEST_SOUTH: "Flipped pasted region West ↔ South",
}


class _StepOutcome(NamedTuple):
    """_write_paste_step()'s result: `changed` False for a step that left the
    document as it was, `landed` False for a turn that nothing would land from."""

    changed: bool
    landed: bool = True
    reshaped: int = 0


class _ViewerPasteStepsMixin:
    """ViewerWindow's armed paste and its steps (viewer.py's docstring has the split's rules)."""

    # True for a whole paste step or re-arm: the validity sweep stands aside. Set per instance.
    _paste_step_active = False
    # The record the last noted undo, redo or History jump moved, read once by that sweep.
    _last_history_move = None

    def _set_paste_move(self, state) -> None:
        """The ONE assignment path for _paste_move, so MapView's movable flag
        is pushed from the same place and can never disagree with it. Rotate
        and Flip re-gate here too: a paste arms after on_region_selected()'s
        own _update_tool_enabled(), so nothing else would see it (GH #197).
        It never touches the step chain: a step and a re-arm run through here."""
        self._paste_move = state
        self._push_region_movable()
        self._update_rotate_enabled()

    def _arm_paste(self, state) -> None:
        """Arms `state` and registers it under its record, so an undo or redo
        landing on that record arms it again (TASK-748)."""
        self._set_paste_move(state)
        self._paste_chain[id(state.record)] = (state.record, state)

    def _drop_paste_chain(self) -> None:
        self._paste_chain.clear()

    def _lapse_paste(self) -> None:
        """A user's lapse (a clipboard change, a load): the paste is no longer
        movable, and no undo or redo arms it again."""
        self._set_paste_move(None)
        self._drop_paste_chain()

    def _chain_state(self, record):
        """The armed state registered under `record`, or None."""
        entry = None if record is None else self._paste_chain.get(id(record))
        return entry[1] if entry is not None and entry[0] is record else None

    @contextlib.contextmanager
    def _paste_step_scope(self):
        """Holds the validity sweep off for a whole step or re-arm, whose own
        refreshes see the history mid-change."""
        held = self._paste_step_active
        self._paste_step_active = True
        try:
            yield
        finally:
            self._paste_step_active = held
            self._last_history_move = None

    def _refresh_paste_move_validity(self) -> None:
        """One identity check, not a list of event hooks: the state is valid
        only while its own record is still the next thing undo would take.
        That single condition covers every way it should lapse: any other
        edit pushes a record on top, an undo or redo moves the cursor off it,
        and loading or closing a file resets the history entirely.

        Each step is its own record (TASK-748), so an undo, redo or History
        jump (_last_history_move, set by a noted move) that lands on another
        record of the same paste arms that record's state again, with its
        placement selected. Anything else that lapses it, an edit pushed on
        top above all, drops the chain, so undoing that edit leaves the paste
        lapsed. The chain survives a lapse only while the new top or the next
        redo is one of its records: undoing the paste itself keeps it for a
        redo, but an undo or History jump landing two or more records before
        the paste drops it, so coming back from there does not re-arm.

        Called from _update_edit_actions(), which is already the
        post-mutation and post-undo/redo sweep point. The two things this
        cannot see (a new selection, and a clipboard change) lapse the state
        explicitly at their own call sites."""
        if self._paste_step_active:
            return
        moved, self._last_history_move = self._last_history_move, None
        history = self.edit_history
        top = history.peek_undo()
        state = self._paste_move
        if state is not None and top is state.record:
            return
        if state is not None:
            self._set_paste_move(None)
        if not self._paste_chain:
            return
        target = self._chain_state(top)
        if target is not None and self._chain_state(moved) is not None:
            with self._paste_step_scope():
                # Select first, then arm: on_region_selected() clears the state, as in a step.
                self.on_region_selected(self._pasted_region(target.block, *target.anchor))
                self._set_paste_move(target)
        elif target is None and self._chain_state(history.peek_redo()) is None:
            self._drop_paste_chain()

    @gc_hold.editing()
    def on_region_move(self, dx: int, dy: int) -> None:
        """Commit a region drag: an armed paste re-placed (_move_paste()), else
        the committed region's contents moved in place (_move_region(), TASK-448)."""
        if self.scenario is None:
            return
        self._refresh_paste_move_validity()
        if self._paste_move is None and self._region_move_target():
            self._move_region(dx, dy)
        else:
            self._move_paste(dx, dy)

    def _move_paste(self, dx: int, dy: int) -> None:
        """The paste re-placed at the anchor shifted by (dx, dy), as its own
        undo record (_write_paste_step())."""
        state = self._paste_move
        if state is None:
            self._log_status("Move Region: the pasted region is no longer movable")
            return
        tx0, ty0 = state.anchor[0] + dx, state.anchor[1] + dy
        # A turned block carries its turn state along; the pivot moves with it.
        pivot2 = None if state.pivot2 is None else (state.pivot2[0] + 2 * dx, state.pivot2[1] + 2 * dy)
        new = dataclasses.replace(state, anchor=(tx0, ty0), pivot2=pivot2)
        outcome = self._write_paste_step(state, new, _MOVE_LABEL, "Move Region", turn=False)
        if outcome is None:
            return
        suffix = _reshaping_clause(outcome.reshaped) if outcome.changed else " (no change)"
        self._log_status(f"Moved pasted region to ({tx0}, {ty0}){suffix}")

    @gc_hold.editing()
    def on_region_transform(self, step: str) -> None:
        """Turn or flip the just-pasted region as a block (GH #197), as its own
        undo record (_write_paste_step()). `step` is a region_transform direction.

        Every turn re-derives from the block as first pasted and the element
        accumulated since, about a pivot fixed at the first turn, so four
        quarter turns give back the very first paste. The paste's own category
        flags are replayed, not the checkboxes. The clipboard is untouched.
        The Rotate and Flip actions call this, and so does the wheel's rotate
        binding (GH #245, MapView.set_wheel_paste_hooks), one call and one
        record per notch. The rotate knob (TASK-255) calls it too, a half
        turn as one r2 step."""
        verb = "Rotate" if step in region_transform.ROTATIONS else "Flip"
        if self.scenario is None or self._stroke_in_progress() or self.map_view.region_drag_live():
            return
        self._refresh_paste_move_validity()
        state = self._paste_move
        if state is None:
            self._log_status(f"{verb}: paste a region first, then turn it")
            return
        element = compose(step, state.element)
        source = state.source or state.block
        pivot2 = state.pivot2 or region_transform.pivot2_of(state.anchor, state.block)
        units = [unit for player_units in self.scenario.unit_manager.units for unit in player_units]
        file_radian = walls_are_radian([*units, *source.units])
        result = region_transform.transform_block(source, element, file_radian)
        block = result.block
        tx0, ty0 = region_transform.anchor_for(pivot2, block)
        mm = self.scenario.map_manager
        # Checked before anything is written, so a refusal leaves the paste as it was and still armed.
        if not region_transform.lands_on_map(block, (tx0, ty0), mm.map_width, mm.map_height):
            self._log_status(f"{verb}: the turned block would land off the map, move it inward first")
            return
        new = dataclasses.replace(state, block=block, anchor=(tx0, ty0), source=source, element=element, pivot2=pivot2)
        outcome = self._write_paste_step(state, new, _STEP_LABELS[step], verb, turn=True)
        if outcome is None:
            return
        if not outcome.landed:
            self._log_status(f"{verb}: nothing would land there, left as it was")
            return
        status = _STEP_STATUS[step]
        status += _reshaping_clause(outcome.reshaped) if outcome.changed else " (no change)"
        if result.kept_orientation:
            status += f"; {result.kept_orientation} objects kept their orientation (cliffs, and objects with no turned form)"
        self._log_status(status)

    def _write_paste_step(self, state, new, label: str, verb: str, turn: bool) -> _StepOutcome | None:
        """One step of the armed paste `state` to the placement `new` (its
        record and whole still `state`'s), pushed as ONE record from the
        previous placement to the new one (TASK-748). None when refused.

        The document is rewound to before the paste outside the history
        (`state.whole`'s own undo, the cursor left alone), the block re-pasted
        from there, which pushes base -> new over `state.record`, and that
        push replaced with edit_history.compose_from_base()'s difference. A
        raise puts the paste back as it was and still armed (TASK-503).

        At EditHistory's record cap (500) the re-paste's push evicts the
        oldest record before it is replaced, so a step that then turns out a
        no-op (discard_top()) or fails (its push undone and dropped) still
        costs that one old record."""
        try:
            edit_history.paste_leaves(state.whole)
        except ValueError as exc:
            self._log_status(f"{verb}: {exc}", level=debug_log.WARNING)
            return None
        if new.block == state.block and new.anchor == state.anchor:
            # Lands where it is (a flip of a symmetric block): no write, and later turns compose from the new element.
            self._arm_paste(new)
            return _StepOutcome(changed=False)
        with self._paste_step_scope():
            pending = None
            if state.whole is not None:
                # No warm job may install while the caches lag the rewind (the re-paste pumps no events but a warning box).
                self._cancel_warms()
                try:
                    # The old placement is gone before the new one is written, so a short drag reads restored terrain.
                    # Its refresh is deferred, to run once, merged with the re-paste's (TASK-031.30).
                    pending = self._move_history(
                        state.whole, state.whole.undo, "Undo", quiet=True, undo=True, note=False, defer=True
                    )
                except Exception:
                    # A record's own undo raises plainly, not HistoryMoveFailed: repaint wholesale, as a stopped undo does.
                    try:
                        self._refresh_after_history_move(state.whole.kinds(), state.whole.touched_indices())
                    finally:
                        self._lapse_paste()
                    raise
            try:
                record, _parts, _skipped, _added, reshaped = self._paste_block_at(
                    new.block, *new.anchor, state.do_terrain, state.do_elevation, state.do_units, pending=pending
                )
                vanished = record is None and turn
                if not vanished:
                    armed, changed = self._settle_paste_step(state, new, record, label)
            except Exception:
                try:
                    # A rewind the paste did not fold or run: wholesale, from caches that may be either side.
                    self._flush_pending_refresh(pending, wholesale=True)
                finally:
                    # Undoes and drops a re-paste left on top, then puts `state`'s placement back.
                    self._restore_paste_step(state)
                raise
            if vanished:
                # Nothing landed (a units-only paste turned wholly off the map): a turn must not make it vanish.
                self._restore_paste_step(state)
                return _StepOutcome(changed=False, landed=False)
            self.on_region_selected(self._pasted_region(new.block, *new.anchor))
            self._arm_paste(armed)
            self._update_edit_actions()
            self._update_title()
        return _StepOutcome(changed=changed, reshaped=reshaped)

    def _settle_paste_step(self, state, new, record, label: str):
        """The history half of a step once the re-paste `record` (None when
        nothing changed) is written: (state to arm, whether the step changed
        the document). The re-paste is replaced by the step record, or
        discarded when the two placements land the same."""
        history = self.edit_history
        step = edit_history.compose_from_base(state.whole, record, label)
        if step is None:
            # Clipping landed two different blocks the same: the document is already at `state`'s placement.
            if record is not None:
                history.discard_top(record)
            return dataclasses.replace(new, record=state.record, whole=state.whole), False
        if record is None:
            # A move onto tiles and units that already match: the paste still left its old place.
            self._push_paste_step(step)
        elif not history.replace_top(record, step):
            raise RuntimeError("replace_top() refused the paste step: the re-paste was not the top record")
        return dataclasses.replace(new, record=step, whole=record), True

    def _push_paste_step(self, record) -> None:
        if isinstance(record, TileDiffRecord):
            self.edit_history.push_tile_record(record)
        elif isinstance(record, CompositeDiffRecord):
            self.edit_history.push_composite_record(record)
        else:
            self.edit_history.push_unit_record(record)

    def _restore_paste_step(self, state) -> None:
        """Puts `state`'s placement back after a step's re-paste raised or
        landed nothing, quietly, and re-arms it: the document and history as
        before the step. A raise in the tile half pushed a partial record
        (_close_stroke_on_error()), which is undone and dropped first."""
        history = self.edit_history
        top = history.peek_undo()
        if top is not state.record and top is not None and not history.can_redo:
            self._move_history(top, history.undo, "Undo", quiet=True, note=False)
            history.drop_redo()
        if state.whole is not None:
            self._move_history(state.whole, state.whole.redo, "Redo", quiet=True, undo=False, note=False)
        self._set_paste_move(state)

