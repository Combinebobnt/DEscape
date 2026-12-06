"""ViewerWindow's turned macro runs (TASK-729): Tools > Macro Orientation's
session element, and the runner parts a turned run needs beside a plain one.
The turn itself is macro_transform.py; the run path is viewer_macros.py, which
reads `_macro_turned` (a macro_transform.Landed) while a turned run replays.
"""

from __future__ import annotations

from descape import macro, macro_menu, macro_steps, macro_transform, shape_tools, unit_rotation
from descape.viewer_common import brush_applicable


class _ViewerMacroTurnMixin:
    """ViewerWindow's turned macro runs (viewer.py's docstring has the split's rules)."""

    # Tools > Macro Orientation: not saved, so every launch starts As Recorded.
    _macro_element = macro_transform.ID
    # While a turned run replays: its Landed, and the current step's shape image and fit flag.
    _macro_turned = None
    _macro_shape_image = None
    _macro_fit = None

    def set_macro_element(self, element: str) -> None:
        """Tools > Macro Orientation's pick: the element every later run turns by."""
        if element not in macro_transform.ELEMENTS:
            raise ValueError(f"{element!r} is not a macro orientation")
        self._macro_element = element
        if getattr(self, "macro_orient_actions", None) is not None:
            macro_menu.sync_orientation(self)

    @staticmethod
    def _macro_run_title(mac: macro.Macro, element: str) -> str:
        """ 'Macro "Wall corner"', with the element when the run is turned: '(a quarter turn clockwise)'."""
        text = macro_transform.element_text(element)
        return f'Macro "{mac.title}"' + (f" ({text})" if text else "")

    def _macro_turned_untagged(self, ready: macro_steps.PreparedStep) -> bool:
        """D11: a turned shape, or a Rotate under a mirror, whose stored counts cannot hold the split it ran with."""
        turned = self._macro_turned
        if turned is None:
            return False
        if ready.kind.name == "shape":
            return True
        return (
            ready.kind.name == macro_steps.UNITS
            and ready.data["op"] in ("rotate", "rotate_coarse")
            and self._macro_turn_mirrors()
        )

    def _macro_turn_mirrors(self) -> bool:
        turned = self._macro_turned
        return turned is not None and turned.element in macro_transform.MIRRORS

    def _macro_run_shape_turned(self, ready: macro_steps.PreparedStep, image: macro_transform.ShapeImage) -> None:
        """D8: the drag's core tiles or cells as it committed on its recorded map, from the recorded
        step (a latch read back to the recorded pick), then through the element and onto this map,
        then brushed with the turned brush. The commit's span is the step's turned one."""
        data = image.data
        mm = self.scenario.map_manager
        width, height = image.map_size
        shift = "shift" in data.get("mods", ())
        shape = macro_steps.SHAPE_OF[data["tool"]]
        latch = recorded = None
        if shape in shape_tools.LATCHED_SHAPES:
            latch = self._shape_press()
            if latch is None:
                return
            recorded = macro_transform.recorded_latch(latch, image.turn.element)
        core = shape_tools.committed_tiles(
            shape,
            shape_tools.snapped_span(shape, tuple(data["span"]), shift),
            width,
            height,
            rect_filled=self._rect_filled(),
            latch=recorded,
            shift=shift,
        )

        def on_map(x, y):
            return 0 <= x < mm.map_width and 0 <= y < mm.map_height

        if recorded is not None:
            tiles = self._macro_turn_cells(core, recorded, latch, image)
        elif shape in ("line", "rect") and brush_applicable(data["tool"], rect_filled=self._rect_filled()):
            size, live_shape = self.brush_size_spin.value(), self.brush_shape_combo.currentData()
            # The brush the drag held: the turned shape's swap is its own inverse.
            held = image.turn.brush_shape(live_shape)
            cursors = [image.cursor(x, y, size, held) for x, y in core]
            tiles = shape_tools.brush_union(
                [c for c in cursors if on_map(*c)],
                size,
                live_shape,
                self.brush_thickness_spin.value(),
                mm.map_width,
                mm.map_height,
            )
        else:
            tiles = [t for t in (image.tile(x, y) for x, y in core) if on_map(*t)]
        self.on_shape_commit(tiles, latch=latch, span=tuple(ready.data["span"]), shift=False)

    def _macro_turn_cells(self, cells, recorded, latch, image) -> list[tuple[int, int]]:
        """_macro_shift_cells()' rule for a turned latch: a cell the recorded map held whole
        must fit this map whole as its image."""
        mm = self.scenario.map_manager
        width, height = image.map_size

        def fits(x, y, w, h, map_w, map_h):
            return x >= 0 and y >= 0 and x + w <= map_w and y + h <= map_h

        moved = []
        for x, y in cells:
            ix, iy = image.cell(x, y, recorded.W, recorded.H)
            if fits(x, y, recorded.W, recorded.H, width, height) and not fits(ix, iy, latch.W, latch.H, mm.map_width, mm.map_height):
                raise ValueError(f"the cell at ({ix}, {iy}) would reach past the map's edge")
            if ix + latch.W > 0 and iy + latch.H > 0 and ix < mm.map_width and iy < mm.map_height:
                moved.append((ix, iy))
        return moved

    def _macro_rotate_split(self, op: str, args) -> bool:
        """D9: a rotate step under a mirror, its facing and gate turns reversed and its variant
        steps kept; False when the run does not mirror (the plain runner applies)."""
        if not self._macro_turn_mirrors():
            return False
        entry = self._first_rotatable_entry() if op == "rotate_coarse" else None
        count = None if entry is None else unit_rotation.angle_count_for(entry.unit.unit_const)
        facing, gate, variant_steps = macro_transform.mirrored_rotate_counts(op, args, count)
        self.on_unit_rotate(facing, gate_steps=gate, variant_steps=variant_steps)
        return True

