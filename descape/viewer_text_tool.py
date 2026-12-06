"""ViewerWindow's Text tool (GH #297): its Tool Options row, the hover ghost's
query and the click that writes the lettering. The font and the tile layout
are descape/pixel_font.py and descape/terrain_text.py; the write is
on_shape_commit()'s, as Draw Rectangle's."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QAction, QCheckBox, QComboBox, QLabel, QLineEdit, QSpinBox

from descape import terrain_text, tool_options

_DIRECTION_LABELS = {terrain_text.VIEW: "In-game view", terrain_text.GRID: "Tile grid"}


class _ViewerTextToolMixin:
    """ViewerWindow's Text tool (viewer.py's docstring has the split's rules)."""

    def _build_text_tool_row(self, param_toolbar) -> None:
        """The wording box, Scale, Direction and Bold, shown under Text alone (_update_tool_enabled())."""
        self.text_label_action = param_toolbar.addWidget(QLabel(" Text: "))
        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("Type the text")
        self.text_edit.setMinimumWidth(120)
        self.text_edit.setEnabled(False)  # re-gated by _update_tool_enabled()
        self.text_edit.setToolTip(
            "The text to write; the outline on the map shows where it lands. Enter or Escape returns to the map"
        )
        self.text_edit.textChanged.connect(self._refresh_text_ghost)
        self.text_edit.returnPressed.connect(self._focus_map_view)
        # A QAction, not an event filter: Escape in the box hands the keys back to the map.
        leave = QAction(self.text_edit)
        leave.setShortcut(QKeySequence(Qt.Key_Escape))
        leave.setShortcutContext(Qt.WidgetShortcut)
        leave.triggered.connect(self._focus_map_view)
        self.text_edit.addAction(leave)
        self.text_param_action = param_toolbar.addWidget(self.text_edit)

        self.text_scale_label_action = param_toolbar.addWidget(QLabel(" Scale: "))
        self.text_scale_spin = QSpinBox()
        scale = tool_options.option("text_scale")
        self.text_scale_spin.setRange(scale.minimum, scale.maximum)
        self.text_scale_spin.setValue(tool_options.default("text_scale"))
        self.text_scale_spin.setEnabled(False)  # re-gated by _update_tool_enabled()
        self.text_scale_spin.setToolTip("How many tiles each pixel of the lettering covers across")
        self.text_scale_spin.valueChanged.connect(self._refresh_text_ghost)
        self.text_scale_param_action = param_toolbar.addWidget(self.text_scale_spin)

        self.text_direction_combo = QComboBox()
        for value in tool_options.option("text_direction").choices:
            self.text_direction_combo.addItem(_DIRECTION_LABELS[value], value)
        self.text_direction_combo.setCurrentIndex(
            self.text_direction_combo.findData(tool_options.default("text_direction"))
        )
        self.text_direction_combo.setEnabled(False)  # re-gated by _update_tool_enabled()
        self.text_direction_combo.setToolTip(
            "In-game view: the text reads left to right in the isometric views, as the game's camera shows it. "
            "Tile grid: it runs along the tile rows, reading normally in Flat with Isometric off"
        )
        self.text_direction_combo.currentIndexChanged.connect(self._refresh_text_ghost)
        self.text_direction_param_action = param_toolbar.addWidget(self.text_direction_combo)

        self.text_bold_check = QCheckBox("Bold")
        self.text_bold_check.setChecked(tool_options.default("text_bold"))
        self.text_bold_check.setEnabled(False)  # re-gated by _update_tool_enabled()
        self.text_bold_check.setToolTip("Thicken each letter by one pixel")
        self.text_bold_check.toggled.connect(self._refresh_text_ghost)
        self.text_bold_param_action = param_toolbar.addWidget(self.text_bold_check)

    def _text_tool_actions(self) -> tuple:
        return (
            self.text_label_action, self.text_param_action, self.text_scale_label_action,
            self.text_scale_param_action, self.text_direction_param_action, self.text_bold_param_action,
        )

    def _text_spec(self) -> terrain_text.TextSpec:
        return terrain_text.TextSpec(
            self.text_edit.text(), self.text_scale_spin.value(),
            self.text_direction_combo.currentData(), self.text_bold_check.isChecked(),
        )

    def _text_layout(self, spec: terrain_text.TextSpec):
        """layout() for the row's wording, cached on (text, bold): the ghost asks on every tile crossed."""
        key = (spec.text, spec.bold)
        if self._text_cache["layout"][0] != key:
            self._text_cache["layout"] = (key, terrain_text.layout(spec.text, spec.bold))
        return self._text_cache["layout"][1]

    def _text_place(self, tile: tuple[int, int]):
        """(spec, tiles, clipped, missing) for a stamp centred on `tile`."""
        spec = self._text_spec()
        mask, missing = self._text_layout(spec)
        mm = self.scenario.map_manager
        tiles, clipped = terrain_text.text_tiles(spec, tile, mm.map_width, mm.map_height, mask=mask)
        return spec, tiles, clipped, missing

    def _text_preview(self, tile: tuple[int, int]) -> tuple:
        """MapView's ghost query: (key, tiles), the exact tiles a click on `tile` writes."""
        if self.scenario is None:
            return (), ()
        mm = self.scenario.map_manager
        # Every mouse move asks; only a new tile, wording, option or map rebuilds the tiles.
        key = (self._text_spec(), tile, mm.map_width, mm.map_height)
        if self._text_cache["preview"][0] != key:
            self._text_cache["preview"] = (key, self._text_place(tile)[1])
        return key, self._text_cache["preview"][1]

    def _refresh_text_ghost(self, *_args) -> None:
        if self._current_tool == "text":
            self.map_view.refresh_highlight(self._hover_tile)

    def stamp_text(self, x: int, y: int) -> None:
        """on_click_edit() under Text: one undo record through on_shape_commit()."""
        if self.scenario is None:
            return
        _spec, tiles, clipped, missing = self._text_place((x, y))
        if not tiles:
            if clipped:
                self._log_status("The text falls off the map")
            else:
                self._log_status(f"Not in the font: {missing}" if missing else "Type the text on the Tool Options row")
            return
        if not self.on_shape_commit(tiles):
            return
        extras = []
        if clipped:
            extras.append(f"{clipped} tiles off the map")
        if missing:
            extras.append(f"Not in the font: {missing}")
        if extras:
            self._log_status("; ".join(extras))
