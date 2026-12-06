"""ViewerWindow's `units` macro steps (TASK-732): edits to the units selected
in Units mode, recorded with the selection as the points of the units it held
(macro_unit_steps.py) and replayed through the handlers a hand edit drives.

**One scope per op** (`_macro_unit_op()`), opened by the handler after its
branches that act on something other than the unit selection (a live drag's
turn, a Place ghost, a region turn). Its commit signal is a history push: an
op that pushed nothing is not a step, and on replay it refuses the step, so a
nudge clamped at the map edge stops the run instead of silently doing less.
A selection handle's spread scopes the same way, holding the box it started
from and the box it ended at. Flip and Rotate Group are the exception: a lift notes its step on every move
(`_macro_note_lift_units()`, from `_lift_step()`), as a region's turn does.
"""

from __future__ import annotations

import contextlib
import dataclasses

from PyQt5.QtCore import Qt

from descape import macro_steps, macro_unit_steps, move_turn
from descape.macro_dialogs import pick_name
from descape.region_transform import image_on_map
from descape.selection_handles import KIND_GROUP
from descape.viewer_common import clamp_group_delta
from descape.viewer_macros import _mod_names, _modifiers

# A History tag with no recording keeps its step on the record for as long as History does,
# so a huge selection's descriptors (a held arrow over Select All) are not tagged.
HISTORY_TAG_MAX_UNITS = 2000


class _ViewerMacroUnitsMixin:
    """ViewerWindow's units steps (viewer.py's docstring has the split's rules)."""

    # True inside an op's scope, so an op another op calls (the quarter turn's Rotate) is not a step of its own.
    _macro_unit_scope = False

    @contextlib.contextmanager
    def _macro_unit_op(self, op: str, modifiers=None, pairs=None, **args):
        """A unit op on the selection, or on `pairs` (`(player_id, unit)`) when given: a `units`
        step when it pushed (`modifiers`, a nudge's keys, stored by name). Yields the step's args,
        for an op that learns one as it runs (a Move's `by`). Replaying, the push is the step's
        hit. Nested in another op's scope, or with no map, it does nothing."""
        # An open stroke (an arrow pressed mid Unit Brush drag) keeps its gesture: the op is not a step.
        if self._macro_unit_scope or self.scenario is None or self._stroke_in_progress():
            yield args
            return
        self._macro_unit_scope = True
        try:
            self._macro_begin()
            serial = self.edit_history.top_serial
            fields = None
            if not self._replaying:
                if modifiers is not None:
                    args["mods"] = _mod_names(modifiers)
                with self._macro_capture("units"):
                    fields = self._macro_unit_fields(op, args) if pairs is None else self._macro_units_step(op, args, pairs)
            yield args
            pushed = self.edit_history.top_serial != serial
            if self._replaying:
                self._macro_hit = pushed
            elif pushed and fields is not None:
                self._macro_note(macro_steps.UNITS, **fields)
        finally:
            self._macro_unit_scope = False

    def _macro_unit_move(self, key, entry, group: bool):
        """A Move drag's scope, opened past its garrison drop (never a step): the selection for a
        group, else the one dragged unit. The drop sets the yielded args' `by`."""
        turn = dataclasses.asdict(self._drag_turn)
        if group:
            return self._macro_unit_op("move", grab=[tuple(k) for k in self._selection].index(tuple(key)), turn=turn)
        return self._macro_unit_op("move", pairs=[(entry.player_id, entry.unit)], grab=0, turn=turn)

    def _macro_unit_fields(self, op: str, args: dict) -> dict | None:
        """The step's fields from the selection as it is before the op, or None
        when a selected key has no index entry (the push is then left unrecorded)."""
        index = self.map_view._unit_index
        if index is None or not self._selection:
            return None
        pairs = []
        for key in self._selection:
            entry = index.entry_for_key(key)
            if entry is None:
                return None
            pairs.append((entry.player_id, entry.unit))
        return self._macro_units_step(op, args, pairs)

    def _macro_note_lift_units(self, state, element: str) -> None:
        """A unit Flip or Rotate Group, noted on every step of its lift as a region's is (the
        quiet undo hides the last step's). The selected units are the lift's first members, and
        their FirstUnits hold the points they had before the lift's first step."""
        if self._replaying:
            self._macro_hit = True
            return
        fields = None
        with self._macro_capture("units"):
            count = len(state.keys)
            selected = state.members[:count]
            # A selected key with no shown unit is not a member: the push is left unrecorded.
            if [(player_id, unit.reference_id) for player_id, unit in selected] == [tuple(key) for key in state.keys]:
                pairs = [(player_id, first) for (player_id, _unit), first in zip(selected, state.first_units[:count], strict=True)]
                fields = self._macro_units_step("transform", {"element": element}, pairs)
        if fields is not None:
            self._macro_note(macro_steps.UNITS, **fields)

    def _macro_units_step(self, op: str, args: dict, pairs: list) -> dict | None:
        """A `units` step's fields from `(player_id, unit)` pairs, each unit as it was before the op
        (anything with `x`, `y` and `unit_const`), and the live Tool Options and Filters view."""
        if not self._macro_recorder.is_recording and len(pairs) > HISTORY_TAG_MAX_UNITS:
            return None
        spec = macro_unit_steps.OPS[op]
        values = self.tool_option_values()
        return {
            "op": op,
            "mode": "units",
            "tool": spec.tool,
            "args": args,
            "units": macro_unit_steps.describe_units(pairs),
            "options": {name: values[name] for name in spec.rows},
            "picks": {"unit_filter": self._macro_filter_pick()},
        }

    def _macro_run_units(self, ready: macro_steps.PreparedStep) -> None:
        """Selects the units the step names, found by their points (moved by the run's offset), then
        runs its op through the handler. `_macro_run_step()` has already entered its mode, tool,
        Filters view and Tool Options; a unit with no match refuses the step."""
        data = ready.data
        self.on_lift_finalize()
        index = self.map_view._unit_index
        if index is None:
            raise ValueError("this map shows no units to select")
        keys, missing = macro_unit_steps.resolve(data["units"], index)
        if missing:
            unit = data["units"][missing[0]]
            x, y = unit["at"]
            more = f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""
            raise ValueError(f"no {macro_unit_steps.unit_text(unit, pick_name)} at ({x:g}, {y:g}){more}")
        self._selection = keys
        self._refresh_selection_view()
        op, args = data["op"], data.get("args", {})
        if op in ("rotate", "rotate_coarse") and self._macro_rotate_split(op, args):
            pass
        elif op == "rotate":
            self.on_unit_rotate(args["steps"])
        elif op == "rotate_coarse":
            self.on_unit_rotate_coarse(args["direction"])
        elif op == "variant":
            self.on_unit_variant(steps=args.get("steps", 0), randomize=bool(args.get("random")))
        elif op == "nudge":
            self.on_unit_nudge(args["dx"], args["dy"], _modifiers(args.get("mods", ())))
        elif op == "delete":
            self.on_unit_delete(Qt.NoModifier)
        elif op == "transform":
            self._macro_lift_to(args["element"], self.on_selection_transform, "units")
        elif op == "move":
            self._macro_run_move([index.entry_for_key(key) for key in keys], args)
        elif op == "spread":
            self._macro_run_spread(args)
        else:
            raise ValueError(f"this build cannot run a selected-units {op} step yet")

    def _macro_run_spread(self, args: dict) -> None:
        """A handle spread to the step's `to`, only from a live group box that is its `box`:
        a clamp or a differently sized group would make a different spread than the recording's."""
        box, to = tuple(args["box"]), tuple(args["to"])
        spec = self.map_view.selection_handle_spec()
        if spec is None or spec.kind != KIND_GROUP:
            raise ValueError("the selected units are not a group with a box to spread")
        if not spec.resize:
            raise ValueError("the selected units' box reaches past the map's edge")
        if tuple(spec.rect) != box:
            raise ValueError(f"the selected units' box is {list(spec.rect)}, not the recorded {list(box)}")
        if to[2] - to[0] < spec.min_size[0] or to[3] - to[1] < spec.min_size[1]:
            raise ValueError(f"the box {list(to)} is too small for the selected units")
        self.on_group_spread(to)

    def _macro_run_move(self, entries, args: dict) -> None:
        """A Move drag's drop by its `by`, holding its turn: one unit lands at its turned point plus
        `by`, a group moves by it whole. A landing the edge would cut, which the recorded map did
        not, refuses: Free placement would otherwise let a footprint hang past the edge."""
        bx, by = args["by"]
        mm = self.scenario.map_manager
        self._drag_turn = move_turn.MoveTurn(**args["turn"])
        try:
            with self._macro_unit_op("move"):
                if len(entries) == 1:
                    stand_in = self._drag_stand_in(entries[0], False)
                    x, y = stand_in.x + bx, stand_in.y + by
                    ox, oy, width, height = self._macro_frame
                    const = stand_in.unit_const
                    # A turned run read the recorded map's answer before the turn (macro_transform, D10).
                    whole = image_on_map(const, x - ox, y - oy, width, height) if self._macro_fit is None else self._macro_fit
                    if whole and not image_on_map(const, x, y, mm.map_width, mm.map_height):
                        raise ValueError(f"the unit would land at ({x:g}, {y:g}), past the map's edge")
                    self._commit_unit_drag_to(entries[0], stand_in, (x, y))
                else:
                    stand_ins = [self._drag_stand_in(entry, True) for entry in entries]
                    if clamp_group_delta(stand_ins, bx, by, mm.map_width, mm.map_height, whole_tiles=False)[:2] != (bx, by):
                        raise ValueError(f"moving {len(entries)} units by ({bx:g}, {by:g}) would reach past the map's edge")
                    self._move_group_by(entries, bx, by, False)
        finally:
            self._drag_turn = move_turn.MoveTurn()
