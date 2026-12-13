"""ViewerWindow's selection handles (TASK-255): which selection shows
handles (one HandleSpec pushed to MapView), and what a finished handle drag
does. A region's resize needs nothing here: MapView commits it through the
region callback, as a Select drag's release does.

- The rotate knob turns through the paths Edit > Rotate Selection and Rotate
  Group already take: an armed paste through on_region_transform(), a
  committed region and a unit group through TASK-256's lift. A half turn is
  one ROTATE_HALF step, never two quarter calls, so it cannot half apply.
- A unit group's box spreads or contracts the members' spacing
  (group_spread.plan_spread()): positions only, through the group move's
  setter, all or nothing, one undo record."""

from __future__ import annotations

from descape import debug_log, gc_hold, group_spread, placement_rules, region_transform
from descape.mirror_tools import compose
from descape.render_units import unit_at, unit_tile_bounds
from descape.scatter_dialog import units_region
from descape.selection_handles import KIND_GROUP, KIND_PASTE, KIND_REGION, HandleSpec
from descape.viewer_unit_move import GROUP_GHOST_CAP

_ROTATE = "Rotate"
_ROTATE_GROUP = "Rotate Group"


def _spread_members(top) -> list[group_spread.SpreadMember]:
    return [group_spread.SpreadMember(i, e.unit.unit_const, float(e.unit.x), float(e.unit.y)) for i, e in enumerate(top)]


class _ViewerHandlesMixin:
    """ViewerWindow's selection handles (viewer.py's docstring has the split's rules)."""

    # -- which selection shows handles ----------------------------------------

    def _push_selection_handles(self) -> None:
        self.map_view.set_selection_handles(self._selection_handle_spec())

    def _selection_handle_spec(self) -> HandleSpec | None:
        """A Units-mode group of 2+ top-level units gets a spread box and a
        knob; outside Units mode an armed paste gets a knob only and a
        committed region resize handles, plus a knob where its in-place turn
        could run. MapView gates the tool itself."""
        if self.scenario is None:
            return None
        if self.mode == "units":
            return self._group_handle_spec()
        if self._region is None:
            return None
        if self._paste_armed():
            if not self._region_turn_target() or self.game_data_lock_reason() is not None:
                return None
            return HandleSpec(KIND_PASTE, self._region, resize=False, rotate=True)
        rotate = self.mode != "triggers" and self._region_write_refusal("") is None
        return HandleSpec(KIND_REGION, self._region, resize=True, rotate=rotate)

    def _group_handle_spec(self) -> HandleSpec | None:
        if self.game_data_lock_reason() is not None:
            return None
        _entries, top = self._spread_entries()
        if len(top) < 2:
            return None
        mm = self.scenario.map_manager
        rect = units_region([e.unit for e in top], mm.map_width, mm.map_height)
        if rect is None:
            return None
        members = _spread_members(top)
        resize = not group_spread.any_clipped(members, mm.map_width, mm.map_height)
        return HandleSpec(KIND_GROUP, rect, resize=resize, rotate=True, min_size=group_spread.min_extent(members))

    def _spread_entries(self) -> tuple[list, list]:
        """(the selection's shown entries, its top-level on-map ones): the
        group box's members. An occupant rides its host, and an off-map unit
        or one held by an unselected host stays put."""
        index = self.map_view._unit_index
        if index is None:
            return [], []
        entries = [e for e in (index.entry_for_key(k) for k in self._selection) if e is not None]
        mm = self.scenario.map_manager
        top = [
            e
            for e in entries
            if e.unit.garrisoned_in_id in (-1, e.unit.reference_id)
            and unit_tile_bounds(e.unit, mm.map_width, mm.map_height) is not None
        ]
        return entries, top

    # -- the rotate knob -------------------------------------------------------

    def on_rotate_handle(self, quarter: int) -> None:
        """MapView's knob release: `quarter` clockwise quarter turns (1..3) of
        the spec's selection, as one step of its own back end."""
        spec = self.map_view.selection_handle_spec()
        if spec is None or self.scenario is None or self._stroke_in_progress() or self.map_view.region_drag_live():
            return
        step = region_transform.ROTATIONS[quarter - 1]
        if spec.kind == KIND_PASTE:
            self.on_region_transform(step)
        elif spec.kind == KIND_REGION:
            self._transform_region(step, _ROTATE)
        else:
            self._macro_begin()
            state = self._live_lift("units") or self._units_lift(_ROTATE_GROUP)
            if state is not None:
                self._lift_step(state, step, _ROTATE_GROUP)

    def _turned_handle_rect(self, quarter: int) -> tuple[int, int, int, int] | None:
        """The rect on_rotate_handle(quarter) would leave selected, for the
        knob drag's outline, or None where that turn would land off the map."""
        spec = self.map_view.selection_handle_spec()
        if spec is None or self.scenario is None:
            return None
        step = region_transform.ROTATIONS[quarter - 1]
        mm = self.scenario.map_manager
        width, height = mm.map_width, mm.map_height
        if spec.kind == KIND_PASTE:
            state = self._paste_move
            if state is None:
                return None
            source = state.source or state.block
            pivot2 = state.pivot2 or region_transform.pivot2_of(state.anchor, state.block)
            x0, y0, x1, y1 = region_transform.turned_rect(pivot2, source.width, source.height, compose(step, state.element))
            # on_region_transform()'s lands_on_map(): any tile on the map, and the selection is the clipped part.
            if x0 >= width or y0 >= height or x1 <= 0 or y1 <= 0:
                return None
            return max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if spec.kind == KIND_REGION:
            lift = self._live_lift("region")
            rect, element = (lift.rect, lift.element) if lift is not None else (self._region, "id")
            if rect is None:
                return None
            x0, y0, x1, y1 = rect
            turned = region_transform.turned_rect((x0 + x1, y0 + y1), x1 - x0, y1 - y0, compose(step, element))
            # _lift_refusal(): a region's turned rectangle must fit whole.
            fits = turned[0] >= 0 and turned[1] >= 0 and turned[2] <= width and turned[3] <= height
            return turned if fits else None
        lift = self._live_lift("units") or self._units_lift(_ROTATE_GROUP, preview=True)
        if lift is None:
            return None
        plan = region_transform.plan_in_place(lift.first_units, compose(step, lift.element), lift.rect, lift.file_radian)
        if not all(region_transform.image_on_map(i.unit_const, i.x, i.y, width, height) for i in plan.images):
            return None
        top = [i for i, first in zip(plan.images, lift.first_units, strict=True) if first.holder == -1 and first.gate == -1]
        return units_region(top, width, height)

    # -- spreading a unit group ------------------------------------------------

    def _spread_plan(self, rect):
        """(top, plan) for spreading the spec's group box to `rect`, or None."""
        spec = self.map_view.selection_handle_spec()
        if spec is None or spec.kind != KIND_GROUP or self.scenario is None:
            return None
        _entries, top = self._spread_entries()
        if len(top) < 2:
            return None
        return top, group_spread.plan_spread(_spread_members(top), spec.rect, rect)

    def on_group_spread_preview(self, rect) -> None:
        """A ghost per member at its planned point, as a group move's; none
        past GROUP_GHOST_CAP members or for a refused plan, where the ring alone shows."""
        planned = self._spread_plan(rect)
        if planned is None or len(planned[0]) > GROUP_GHOST_CAP or planned[1].refusal is not None:
            self.map_view.set_unit_ghost()
            return
        top, plan = planned
        draws, marks, sprites = [], [], []
        for entry, (_key, x, y) in zip(top, plan.positions, strict=True):
            ghost = unit_at(entry.unit, x, y)
            sprite = self._drag_ghost_sprite(entry, ghost)
            if sprite is not None:
                draws.extend(sprite.level0())
                sprites.append(sprite)
            else:
                marks.append(self._ghost_mark(entry.player_id, ghost))
        self.map_view.set_unit_ghosts(draws=draws, marks=marks, sprites=sprites)

    def on_group_spread(self, rect) -> None:
        """MapView's spread release: every top-level member to its planned
        point and its garrison with it, in one record, or a refusal that
        writes nothing."""
        if self.scenario is None or self._stroke_in_progress():
            return
        spec = self.map_view.selection_handle_spec()
        if spec is None or spec.kind != KIND_GROUP:
            return
        with self._macro_unit_op("spread", box=list(spec.rect), to=list(rect)):
            self._spread_group(spec.rect, rect)

    @gc_hold.editing()
    def _spread_group(self, old, rect) -> None:
        lock = self.game_data_lock_reason()
        if lock is not None:
            self._log_status(f"Spread: {lock}", level=debug_log.WARNING)
            return
        planned = self._spread_plan(rect)
        if planned is None:
            return
        top, plan = planned
        if plan.refusal is not None:
            self._log_status(plan.refusal, level=debug_log.WARNING)
            return
        model = self._ensure_unit_edits()
        if model is None:
            return
        points = [(entry, x, y) for entry, (_key, x, y) in zip(top, plan.positions, strict=True)]
        moves = [(e, x, y) for e, x, y in points if (x, y) != (e.unit.x, e.unit.y)]
        if not moves:
            self._log_status("Spread: no unit would move")
            return
        if not self._restrictions_lifted():
            refusal = self._spread_refusal(points, moves)
            if refusal is not None:
                self._log_status(refusal, level=debug_log.WARNING)
                return
        self.on_lift_finalize()
        riders = {id(e.unit): self._garrison_occupant_entries(model, [e]) for e in top}
        entries, _top = self._spread_entries()
        carried = {id(e.unit) for e in top} | {id(r.unit) for rows in riders.values() for r in rows}
        left = sum(1 for e in entries if id(e.unit) not in carried)
        writes, moved = [], set()
        for entry, x, y in moves:
            for row in (entry, *riders[id(entry.unit)]):
                if id(row.unit) not in moved:
                    moved.add(id(row.unit))
                    writes.append((row, x, y))
        players = sorted({row.player_id for row, _x, _y in writes})
        splices: list = []
        with self._unit_edit(model, "Resize unit group", players, splices, fields_only=True):
            for row, x, y in writes:
                self._move_occupant_to(model, row, x, y, splices)
        self._log_status(self._spread_status(old, rect, len(top), left))

    def _spread_refusal(self, points, moves) -> str | None:
        """Placement, all or nothing (_group_move_refusal()'s rule and wording):
        the grid leaves every member out, then learns the unmoved members and
        each moved one at its planned point after its check, so a contraction
        that piles members together is refused. Members that already overlap
        where they stand never block each other."""
        scenario = self.scenario
        member_ids = {id(e.unit) for e, _x, _y in points}
        grid = placement_rules.BlockerGrid(scenario, exclude=[e.unit for e, _x, _y in points])
        others = [u for units in scenario.unit_manager.units for u in units if id(u) not in member_ids]
        stored = placement_rules.BlockerGrid(scenario, exclude=others)
        moved_ids = {id(e.unit) for e, _x, _y in moves}
        for entry, x, y in points:
            if id(entry.unit) not in moved_ids:
                grid.add_at(entry.player_id, entry.unit, x, y)
        laid = None
        if any(e.unit.unit_const in placement_rules.FOUNDATION_TERRAIN for e, _x, _y in points):
            laid = placement_rules.moved_laid_terrain(scenario, {id(e.unit): (x, y) for e, x, y in points})
        refused, reason = 0, None
        for entry, x, y in moves:
            unit = entry.unit
            partners: list = []
            while (found := stored.blocker(unit.unit_const, unit.x, unit.y, exclude=[unit, *partners])) is not None:
                partners.append(found[1])
            if placement_rules.move_refused(scenario, unit, x, y, exclude=partners, grid=grid, laid=laid):
                refused += 1
                if reason is None:
                    # Only the first refusal's message is built, against the grid as it stands (TASK-327).
                    reason = placement_rules.move_refusal(scenario, unit, x, y, exclude=partners, grid=grid, laid=laid)
            grid.add_at(entry.player_id, unit, x, y)
        if not refused:
            return None
        return (
            f"Spread: {refused} of {len(moves)} units can't go there (first: {reason}). "
            "Tick Free placement to move them anyway."
        )

    @staticmethod
    def _spread_status(old, new, count: int, left: int) -> str:
        ow, oh, nw, nh = old[2] - old[0], old[3] - old[1], new[2] - new[0], new[3] - new[1]
        grows, shrinks = nw > ow or nh > oh, nw < ow or nh < oh
        verb = "Resized" if grows and shrinks else ("Spread" if grows else "Contracted")
        status = f"{verb} {count} units to {nw} x {nh} tiles"
        return status + (f", {left} left as they were" if left else "")
