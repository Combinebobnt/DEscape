"""UnitsPanel: the Units-mode left page.

A vertical splitter: the object catalog and Owner combo -- the placement
vocabulary, used on every click -- on top, and a small selected-unit(s)
inspector at the bottom, sized like TriggerPanel's own property form. This
replaces both the modal CatalogBrowseDialog the param toolbar used to open
and the toolbar's own Object/Owner pair, which is why the catalog and
inspector live in one class: they share the splitter, the MIN_USEFUL_WIDTH
this mode needs, and (via the sticky pending object const) the moment a
double-click or Enter should ask the window to place something.

Dumb and callback-driven like TriggerPanel/PlayersPanel: it never touches
EditHistory or a UnitEditModel itself, reporting "the user set field X of
the selected unit(s) to raw value V" or "the user asked to place
object N" through the callbacks it is constructed with. Selection itself --
which unit(s) show here at all -- and the write path stay entirely on
ViewerWindow: see its own _refresh_selection_view() docstring for why that
reconciliation point has to stay one piece rather than splitting across a
panel boundary.
"""

from __future__ import annotations

import random

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QFont, QPalette
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from descape import (
    catalog_thumbs,
    data_mods,
    facing_dial,
    game_dataset,
    gate_orientation,
    object_catalog,
    place_random,
    player_labels,
    settings,
    unit_fields,
    unit_kind,
    unit_rotation,
    unit_variant,
)
from descape.catalog_browser import CatalogBrowserView
from descape.terrain_palette import portrait_rgb
from descape.unit_card import _MIXED_TEXT, UnitCard
from descape.unit_filter import GAIA_PLAYER_ID, MAX_PLAYER_ID
from descape.unit_model import capture_flag_of
from descape.viewer_common import (
    FocusWheelComboBox,
    FontScaledWidth,
    _add_player_item,
    _fit_combo_width,
    _relabel_player_rows,
)

# unit_fields.UnitFieldSpec.conditional -> the rule it names. The specs stay
# Qt-free and data-only by naming a rule as a string; this is the one place
# that resolves it, so the rule itself stays independently testable.
_FIELD_CONDITIONALS = {"rotation_is_editable": unit_variant.is_rotation_editable}

# On the Z caption: the 1.59 editor's save replaced every authored z in the test map.
_Z_TOOLTIP = (
    "The AoE2:DE editor recalculates Z from the terrain and stacking when it "
    "saves the map, so a typed value does not survive that save."
)

# Always on the Rotation caption's tooltip. GH #147: a lone read-only unit gets a one-line per-kind tooltip on its value
# instead of this inline. GH #198: a group's note leads the same tooltip (see _apply_conditional_fields).
_ROTATION_TOOLTIP = (
    "Rotation is shown as a facing number, 0 to one less than the unit's "
    "direction count, stored in radians (hover the field). Trees, plants and "
    "scenery show their graphic variant number instead, and gates their "
    "orientation, 0 to 3 in the order Rotate steps. Walls and cliffs store a "
    "graphic-variant index the game derives itself, and single-frame objects "
    "have nothing to change: both are shown raw and not editable. For facings "
    "and gates, the dial beside the number points the way the unit faces on "
    "the map: click it to turn, drag it to turn a facing as you go (one undo "
    "step; a gate turns on release), or scroll over it to step."
)

# GH #186: how a CHOICE row reads its raw value. getattr and capture_flag_of
# because a test fake has neither field and a pre-1.59 unit has no capture flag.
_CHOICE_READERS = {
    "status": lambda unit: getattr(unit, "status", 2),
    "capture_flag": capture_flag_of,
}
# A stored value the row has no label for: shown, selected, never rewritten.
_OTHER_CHOICE = "Other ({value})"
# UnitFieldSpec.requires_codec_field -> why the row is disabled in a file without it.
_CODEC_FIELD_TOOLTIPS = {
    "garrisoned_in_id": "This scenario's format stores no garrison: Age of Empires (1997) units are never inside another.",
    "capture_flag": (
        "Capture Flag needs a scenario saved by the September 2026 game update (version 1.59). "
        "File > Convert to Version 1.59 upgrades a 1.58 one."
    ),
}

# unit_fields.FIELDS rows the header shows instead of the field grid (GH #148).
_HEADER_FIELDS = ("name", "unit_const")

# Four rows plus the header, measured at the test font: the corpus never puts
# more than 6 units in one host, and a taller list would push Add/Delete below
# the fold of an inspector pane that already scrolls.
_GARRISON_TREE_MAX_PX = 120

_GARRISON_OVER_CAPACITY = (
    "This file puts {count} units in a host the game gives {capacity} places. "
    "Shown as it is; DEscape never changes it."
)
_GARRISON_WRONG_TYPE = "{count} of these cannot garrison here in game. Shown as it is; DEscape never changes it."
# GH #204: on each row a pending Cut marked, which is also drawn italic and dimmed.
_GARRISON_CUT_TIP = "Cut: Paste inside another host moves it there"

# Group-mode notes on the Rotation caption's tooltip (GH #198): {skipped} of {total} selected.
# GH #71: leads with what a typed value does, since "won't rotate" read as "trees can't".
_GROUP_ROTATION_NOTE = (
    "Typing a Rotation turns the {turned} selected {units} with a facing. "
    "The other {skipped} of {total} (trees, walls, gates, buildings, scenery) keep theirs."
)
_GROUP_NO_ROTATION_NOTE = (
    "Typing a Rotation changes none of the {total} selected: walls, cliffs, "
    "gates and single-frame objects keep their stored value."
)
# Appended when Rotate would step a member the typed value skips.
_GROUP_ROTATE_TAIL = " Rotate{keys} still {does}."
_ROTATE_TAIL_TREES = "steps trees and scenery through their variants"
_ROTATE_TAIL_GATES = "turns gates through their four orientations"
# GH #61: gate_orientation's cycle order, as the game names it (graphic tokens _ne_/_e_/_se_/_n_).
_GATE_ORIENTATION_NAMES = ("SW to NE", "W to E", "NW to SE", "N to S")
_GROUP_VARIANT_NOTE = (
    "Typing a Rotation picks that variant for the {turned} selected {objects} with graphic variants. "
    "The other {skipped} of {total} (walls, cliffs, gates, single-frame objects) keep theirs."
)
# GH #154: on X, Y and Z while a group is shown.
_GROUP_STEP_TOOLTIP = "Arrows move every selected unit by one step. A typed value sets them all."
# TASK-548: on Rotation while a group is shown, after the mode's own tooltip.
_GROUP_TURN_TOOLTIP = "Arrows and the wheel turn every selected unit by one step. A typed value sets them all."


class _FacingSpinBox(QSpinBox):
    """Rotation's editor. Over a group's "(mixed)" (TASK-548) a step is reported
    as a relative `stepped` count instead of moving the value, so every member
    turns and keeps its offset. Set by _set_spin_mixed in all three field modes."""

    stepped = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.relative_steps = False

    def stepBy(self, steps: int) -> None:
        if not self.relative_steps:
            super().stepBy(steps)
            return
        # Text typed but not committed lands first, as Qt's own stepBy() does.
        self.interpretText()
        if self.relative_steps:
            self.stepped.emit(steps)
        else:  # the typed text just aligned the group
            super().stepBy(steps)


class _CoordSpinBox(QDoubleSpinBox):
    """X/Y/Z's editor. In a group (GH #154) every step, from the arrows, the
    keys or the wheel, is reported as a relative `stepped` delta instead of
    moving the value, so the selection keeps its formation."""

    stepped = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        self.relative_steps = False

    def stepBy(self, steps: int) -> None:
        if not self.relative_steps:
            super().stepBy(steps)
            return
        # Text typed but not committed lands first, as Qt's own stepBy() does.
        self.interpretText()
        self.stepped.emit(steps * self.singleStep())

    def stepEnabled(self):
        # The viewer owns the edge rule; both arrows stay live on the "(mixed)" sentinel.
        if self.relative_steps and not self.isReadOnly():
            return QAbstractSpinBox.StepUpEnabled | QAbstractSpinBox.StepDownEnabled
        return super().stepEnabled()


def _limit_owner_rows(combo, gaia_only: bool) -> None:
    """Hides and disables every player row but GAIA's while `gaia_only` (GH
    #32): hidden from the popup, disabled so the wheel and arrow keys skip
    them too. The viewer refuses such a change anyway."""
    model = combo.model()
    for row in range(combo.count()):
        player_id = combo.itemData(row)
        if player_id is None or player_id == GAIA_PLAYER_ID:
            continue
        model.item(row).setEnabled(not gaia_only)
        combo.view().setRowHidden(row, gaia_only)


def _rotate_tail(units) -> str:
    """" Rotate (. and ,) still ..." for the members Rotate steps, or "" if none."""
    does = []
    if any(unit_variant.is_cyclable(unit.unit_const) for unit in units):
        does.append(_ROTATE_TAIL_TREES)
    if any(gate_orientation.is_gate(unit.unit_const) for unit in units):
        does.append(_ROTATE_TAIL_GATES)
    if not does:
        return ""
    # Read live: both keys are rebindable, and either may be cleared.
    bound = [key for key in (settings.get_keybind("unit_rotate_cw"), settings.get_keybind("unit_rotate_ccw")) if key]
    keys = f" ({' and '.join(bound)})" if bound else ""
    return _GROUP_ROTATE_TAIL.format(keys=keys, does=" and ".join(does))


def _gate_index(unit) -> int:
    """A gate's orientation index: its const's place in gate_orientation's cycle order."""
    return gate_orientation.orientation_siblings(unit.unit_const).index(unit.unit_const)


def _variant_of(unit) -> int:
    """A cyclable unit's current variant, via the one shared reader."""
    const = unit.unit_const
    return unit_variant.variant_of(
        unit.rotation, unit_rotation.angle_count_for(const), unit_variant.variant_count_for(const)
    )


def _readonly_rotation_tooltip(unit_const: int) -> str:
    """GH #147: why a lone unit's Rotation is read-only, in two sentences; the caption keeps the full text."""
    if unit_rotation.semantics_for(unit_const) == unit_rotation.INERT:
        return "Single-frame object: nothing to rotate. Shown raw, not editable."
    # A lone gate never reaches here: it takes gate mode.
    if unit_const in unit_variant.excluded_consts():
        return "Graphic variant index the game derives from neighbouring pieces. Shown raw, not editable."
    return "Only one graphic variant: nothing to change. Shown raw, not editable."


class UnitsPanel(QWidget):
    # Re-measured for GH #68 at the test font: the inspector holds it, the
    # selection card's 334 px without an install plus 34 px of frame,
    # scrollbar and margins (368); the catalog browser's class row needs 342.
    # Between messages/map_options (300) and diplomacy (430) -- see
    # tools/gen_units_panel_eyeball.py's screenshot pass for confirmation;
    # adjust there; not by argument. Scales with the app font (FontScaledWidth, GH #142).
    MIN_USEFUL_WIDTH = FontScaledWidth(380)

    def __init__(
        self,
        on_unit_field=None,
        on_place_requested=None,
        on_pending_changed=None,
        on_garrison_add=None,
        on_garrison_delete=None,
        on_garrison_navigate=None,
        map_size=None,
        on_garrison_pick=None,
        on_garrison_copy=None,
        on_garrison_paste=None,
        on_garrison_unload=None,
        on_garrison_owner=None,
        on_garrison_cut=None,
        on_garrison_duplicate=None,
        codec_field_supported=None,
        portrait_civ_for=None,
        stored_const_text=None,
        rng=None,
        on_unit_field_step=None,
        on_rotation_drag=None,
        on_favorites_changed=None,
        on_placing_art=None,
    ):
        super().__init__()
        # GH #164: rolls a random pick's real const; injectable so a test can seed it.
        self._rng = rng if rng is not None else random.Random()
        # The real const a random pending pick places next; None for a real pick.
        self._rolled_const: int | None = None
        # GH #68: one loader, so the list and both cards share one thumbnail memo.
        self.thumb_loader = catalog_thumbs.ThumbLoader(self)
        # (width, height) of the loaded map, or None: queried at populate time
        # so a load or resize needs no push (GH #118).
        self._map_size = map_size or (lambda: None)
        # GH #186: does the loaded file store this Unit field? Pulled at populate time too.
        self._codec_field_supported = codec_field_supported or (lambda _name: True)
        # GH #372: a player's portrait civ (civ_art.player_portrait_civ()), None for GAIA's portraits.
        self._portrait_civ_for = portrait_civ_for or (lambda _player_id: None)
        # TASK-515.08: [(player_id, unit)] -> a note on the ids the file stores while an id map shows them, else None.
        self._stored_const_text = stored_const_text or (lambda _pairs: None)
        # No-op defaults so the panel stays constructible on its own, the
        # same contract MapOptionsPanel/TriggerPanel/PlayersPanel's
        # callbacks have.
        self._on_unit_field = on_unit_field or (lambda *args: None)
        # GH #154: a group's X/Y/Z step, as (spec, delta): move every member by delta.
        self._on_unit_field_step = on_unit_field_step or (lambda *args: None)
        # TASK-548: a compass drag's bracket, as FacingDial.on_drag. False refuses the drag.
        self._on_rotation_drag = on_rotation_drag or (lambda _active, hidden=False: True)
        # True while the dial's spoke reaches the spinbox, so a typed value stands alone mid-drag.
        self.dial_committing = False
        self._on_place_requested = on_place_requested or (lambda *args: None)
        # GH #195: the favorites or the rows they name changed, so the Favorite Objects window refills.
        self._on_favorites_changed = on_favorites_changed or (lambda: None)
        # GH #195: the Owner combo's portrait fill and civ, (rgb, civ), for the Favorite Objects window.
        self._on_placing_art = on_placing_art or (lambda *args: None)
        # GH #128: the picked object or the owner changed, so Place Unit's ghost re-resolves.
        self._on_pending_changed = on_pending_changed or (lambda *args: None)
        self._on_garrison_add = on_garrison_add or (lambda *args: None)
        self._on_garrison_delete = on_garrison_delete or (lambda *args: None)
        self._on_garrison_navigate = on_garrison_navigate or (lambda *args: None)
        # GH #115: Pick from map (checked), Copy/Unload (row ids), Paste, and Owner (row ids, pid).
        self._on_garrison_pick = on_garrison_pick or (lambda *args: None)
        self._on_garrison_copy = on_garrison_copy or (lambda *args: None)
        self._on_garrison_paste = on_garrison_paste or (lambda *args: None)
        self._on_garrison_unload = on_garrison_unload or (lambda *args: None)
        self._on_garrison_owner = on_garrison_owner or (lambda *args: None)
        # GH #204: Cut (row ids). It marks rows; the next Paste moves them.
        self._on_garrison_cut = on_garrison_cut or (lambda *args: None)
        # TASK-549: Duplicate (row ids), copies inside the same host.
        self._on_garrison_duplicate = on_garrison_duplicate or (lambda *args: None)
        # True while show_unit()/show_group()/clear() are populating widgets
        # programmatically -- suppresses _field_changed() the same way
        # PlayersPanel._changed()'s own _populating guard does, so a
        # populate never looks like a user edit and never records a phantom
        # undo step.
        self._populating = False
        # Sticky, mirroring CatalogLineEdit._value (never cleared by a
        # filter or selection change that lands on nothing): the object the
        # next Place click/Enter places. See _on_catalog_current_changed.
        self._pending_object_const: int | None = None
        # GH #265: an unchanged object pick_object() shows until it becomes the pending pick,
        # and the unchanged set the last refresh_owner_filter() applied.
        self._keep_shown: int | None = None
        self._unchanged_applied: frozenset[int] = frozenset()
        # GH #32: the shown garrison's GAIA-only occupants, by reference_id (show_garrison()).
        self._garrison_gaia_only: frozenset[int] = frozenset()
        self._garrison_host: int | None = None  # the shown block's host reference_id (TASK-710)
        self._pending_name: str | None = None
        # The placing civ the pending name was last given for; refresh_portrait_civs() renames on a change.
        self._placing_civ: int | None = None
        # GH #130: what the owner combos show, pushed by refresh_player_labels().
        self._player_labels = player_labels.DEFAULT_LABELS
        self._player_colors = None
        # GH #374: the portraits' colour index per player, None for each player's own.
        self._team_indices = None
        # GH #357: the inspector's one slot shows what was touched last, the selection or a
        # catalog pick (_apply_slot). The selection's own count, for the count line.
        self._has_selection = False
        self._pick_in_slot = False
        self._selection_count = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.splitter = QSplitter(Qt.Vertical)
        # Without this, a user dragging this splitter to the bottom of its
        # travel collapses the inspector to zero height while every
        # isVisibleTo() assertion in tests/test_unit_selection_viewer.py still
        # passes -- collapsed-to-zero is not hidden as far as Qt is concerned.
        self.splitter.setChildrenCollapsible(False)
        layout.addWidget(self.splitter, stretch=1)

        self.splitter.addWidget(self._build_catalog_pane())
        self.splitter.addWidget(self._build_inspector_pane())
        # (1, 0), not TriggerPanel's own (1, 1): the catalog absorbs
        # vertical resize, the inspector keeps whatever height it was given.
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        # The default split is set in pixels on the first show (_default_split, TASK-420).
        self._split_sized = False

        self._apply_slot()
        self._sync_team_colors()
        self.refresh_owner_filter()

    # -- catalog pane ------------------------------------------------------

    def _build_catalog_pane(self) -> QWidget:
        pane = QWidget()
        pane_layout = QVBoxLayout(pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)

        # GH #68: category buttons, a class combo and three display modes,
        # sharing the cards' thumbnail loader; it lists the GH #164 random
        # rows too. Its list takes ClickFocus, not Qt's default: MapView's own
        # arrow-key unit nudge (map_view_input.py's keyPressEvent) only fires while
        # MapView has focus, and _on_catalog_activated is the common flow's
        # way back to it.
        # GH #195: favorites per game, read at call time so a dataset switch needs no rebinding.
        self.catalog_view = CatalogBrowserView(
            loader=self.thumb_loader,
            favorites=(
                lambda: settings.get_unit_favorites(game_dataset.active()),
                lambda ids: settings.set_unit_favorites(game_dataset.active(), ids),
            ),
        )
        self.catalog_view.favorites_changed.connect(self._on_favorites_changed)
        self.catalog_view.favorites_view_left.connect(lambda: self.catalog_view.highlight(self._pending_object_const))
        self.catalog_view.current_changed.connect(self._on_catalog_current_changed)
        self.catalog_view.picked.connect(self._on_catalog_picked)
        self.catalog_view.activated.connect(self._on_catalog_activated)
        pane_layout.addWidget(self.catalog_view, stretch=1)
        self.unchanged_note = QLabel("")
        self.unchanged_note.setWordWrap(True)
        self.unchanged_note.hide()
        pane_layout.addWidget(self.unchanged_note)

        owner_row = QHBoxLayout()
        owner_row.setContentsMargins(0, 0, 0, 0)
        owner_row.addWidget(QLabel("Owner:"))
        self.owner_combo = QComboBox()
        for player_id in range(GAIA_PLAYER_ID, MAX_PLAYER_ID + 1):
            _add_player_item(self.owner_combo, player_id, self._player_labels, self._player_colors, player_id)
        self.owner_combo.setCurrentIndex(1)  # Player 1, preserved default
        self.owner_combo.currentIndexChanged.connect(lambda _index: self.refresh_owner_filter())
        self.owner_combo.currentIndexChanged.connect(lambda _index: self._on_pending_changed())
        self.owner_combo.currentIndexChanged.connect(lambda _index: self._sync_team_colors())
        owner_row.addWidget(self.owner_combo, stretch=1)
        pane_layout.addLayout(owner_row)
        return pane

    def _on_catalog_current_changed(self, value) -> None:
        """Updates the sticky pending value, but only when the new current
        row is a real, visible object -- ValuePickerView.current_value()
        (what feeds this signal) already folds in the group-heading and
        hidden-row guards, returning None for either, so a filter that hides
        the previously-picked row leaves the pending value untouched rather
        than silently blanking "choose an object first"."""
        if value is None:
            return
        self._set_pending_object(value)

    def _on_catalog_picked(self, value: int) -> None:
        """GH #357: a user's click on a row, the current one included, or a key
        that moved it, shows the pick in the inspector over any selection.
        Re-picking the pending row keeps a random pick's roll."""
        if value != self._pending_object_const:
            self._set_pending_object(value)
        self.show_pick()

    def _on_catalog_activated(self, value: int) -> None:
        self._set_pending_object(value)
        self._on_place_requested(value)
        # After the tool switch, so nothing it refreshes can take the slot back.
        self.show_pick()

    def _set_pending_object(self, value: int) -> None:
        changed = value != self._pending_object_const
        self._pending_object_const = value
        if place_random.is_random(value):
            # GH #164: rolled now, so the ghost already shows what the next click places.
            self._rolled_const = place_random.roll(value, self._rng)
            name = place_random.label(value)
            # The card stands for the whole pick with one fixed const, not the roll; Unit ID lists every choice.
            shown = place_random.preview_const(value)
            const_text = " / ".join(str(const) for const in place_random.choices(value)) + " (random)"
        else:
            self._rolled_const = None
            name = self._owner_pick_name(value)
            shown = value
            const_text = None
        self._show_pending_name(shown, name, const_text)
        self._on_pending_changed()
        # GH #265: the unchanged object picked before this one hides again.
        if changed and self._hides_unchanged():
            self._keep_shown = None
            self.refresh_owner_filter()

    def _owner_pick_name(self, value: int) -> str:
        """A real pick's name as the Owner combo's player sees it (an Athenian Archer reads Bowman)."""
        base = object_catalog.name_for(object_catalog.objects(), value) or str(value)
        return object_catalog.owner_name(value, self._portrait_civ(self.owner_combo.currentData()), base)

    def _show_pending_name(self, shown: int, name: str, const_text: str | None) -> None:
        self._pending_name = name
        self.placing_card.show_const(shown, prefix="Placing: ", name=name, const_text=const_text)
        # The name line elides a long name (the longest run 36 characters),
        # so the full one stays reachable by hover.
        self.placing_label.setToolTip(name)

    def selected_object_const(self) -> int | None:
        """The real const the next placement adds: a random pick's rolled one (GH #164)."""
        if place_random.is_random(self._pending_object_const):
            return self._rolled_const
        return self._pending_object_const

    def selected_object_choices(self) -> tuple[int, ...] | None:
        """Every const the pending pick may place (Scatter rolls per copy), or None with nothing picked."""
        if self._pending_object_const is None:
            return None
        return place_random.choices(self._pending_object_const)

    def pending_pick(self) -> int | None:
        """The pick as made: a const, a random pick's id (GH #164), or None. pick_object() takes it back."""
        return self._pending_object_const

    def clear_pick(self) -> None:
        self.catalog_view.clear_current()
        self._clear_pending()

    def pick_state(self) -> tuple:
        """The pick with what pick_object() changes around it: the catalog's view, the
        unchanged object kept listed, whether the pick holds the inspector's slot, and a random pick's roll."""
        return (self._pending_object_const, self._keep_shown, self._pick_in_slot, self.catalog_view.view_state(), self._rolled_const)

    def restore_pick_state(self, state: tuple) -> None:
        """Puts pick_state() back, after Owner (whose filter can drop a pick). The view's signals are
        blocked meanwhile: a row its restore makes current is not a pick."""
        pick, keep_shown, in_slot, view_state, rolled = state
        view = self.catalog_view
        view.blockSignals(True)
        try:
            view.restore_view_state(view_state)
        finally:
            view.blockSignals(False)
        if pick is None:
            if self._pending_object_const is not None:
                view.clear_current()
                self._clear_pending()
        elif pick != self._pending_object_const:
            self._set_pending_object(pick)
        if pick is not None and rolled != self._rolled_const:
            # A run's placements re-roll a random pick: the ghost shows the user's roll again.
            self._rolled_const = rolled
            self._on_pending_changed()
        if keep_shown != self._keep_shown:
            self._keep_shown = keep_shown
            self.refresh_owner_filter()
        view.highlight(pick)
        if in_slot != self._pick_in_slot:
            self._pick_in_slot = in_slot
            self._apply_slot()

    def selected_object_label(self) -> str | None:
        """The pending pick's name as "Placing:" shows it, or None with nothing picked."""
        return self._pending_name

    def reroll_pending(self) -> None:
        """After a placement: a random pick rolls its next const and the ghost follows. No-op for a real pick."""
        if not place_random.is_random(self._pending_object_const):
            return
        self._rolled_const = place_random.roll(self._pending_object_const, self._rng)
        self._on_pending_changed()

    def select_object(self, const: int) -> None:
        self.catalog_view.select(const)

    def pick_object(self, const: int) -> bool:
        """select_object() that also lands on a row the catalog filter hides,
        by clearing that filter (GH #125's wall button), on an editor-hidden
        row, by ticking the show-hidden box, or on a GAIA-only row hidden for a
        player owner, by setting Owner to GAIA (GH #32), or on a data mod's
        unchanged object, by listing it while it is the pick (GH #265). True if `const` is now the pending
        object, which then shows in the inspector over any selection (GH #357);
        False, changing nothing, for a const the catalog doesn't list."""
        view = self.catalog_view
        # The view's entry, not object_catalog's: it lists the random rows too (GH #195's window picks them).
        entry = view.entry(const)
        if entry is None:
            return False
        # GH #32: a GAIA-only object is listed only for GAIA in hide mode, so the eyedropper switches Owner.
        if self._hides_gaia_only() and unit_kind.owner_refused(const, self.owner_id()):
            self.select_owner(GAIA_PLAYER_ID)
        if self._hides_unchanged() and const in data_mods.unchanged_ids():
            self._keep_shown = const
            self.refresh_owner_filter()
        in_view = view.in_favorites_view()
        if in_view and const not in view.favorites():
            # GH #195: a gate turn or the Eyedropper changes the pick, and the favorites view stays, with no row current.
            view.clear_current()
            if self._pending_object_const != const:
                self._set_pending_object(const)
        else:
            # Before select(), as TerrainPanel.set_terrain does: a row the box hides never reads as picked.
            if entry.hidden and not in_view and view.show_hidden_checkbox is not None:
                view.show_hidden_checkbox.setChecked(True)
            view.select(const)
            if view.current_value() != const and view.filter_edit.text():
                view.filter_edit.clear()
            # A row that became current while hidden emits nothing when the filter unhides it.
            if view.current_value() == const and self._pending_object_const != const:
                self._set_pending_object(const)
        # A random pick's selected const is its roll.
        took = (self._pending_object_const if place_random.is_random(const) else self.selected_object_const()) == const
        if took:
            self.show_pick()
        return took

    def owner_id(self) -> int:
        return self.owner_combo.currentData()

    def _hides_gaia_only(self) -> bool:
        return settings.get_gaia_only_catalog_mode() == "hide" and self.owner_id() != GAIA_PLAYER_ID

    def _hides_unchanged(self) -> bool:
        return settings.get_data_mod_hide_unchanged() and game_dataset.data_mod() is not None

    def refresh_owner_filter(self) -> None:
        """Both catalog filters: the GAIA-only objects while Owner is a player
        in hide mode (GH #32), and a data mod's unchanged objects while
        Settings > Mods hides them (GH #265), with a note counting those.
        A pending pick either filter newly hides is dropped (user decision
        for the second), except one pick_object() made while hiding, which
        stays listed while it is the pick."""
        gaia_only = unit_kind.gaia_only_consts() if self._hides_gaia_only() else frozenset()
        unchanged = data_mods.unchanged_ids() if self._hides_unchanged() else frozenset()
        newly_unchanged = unchanged != self._unchanged_applied
        self._unchanged_applied = unchanged
        pending = self._pending_object_const
        if pending is not None:
            choices = place_random.choices(pending)
            if gaia_only.issuperset(choices) or (newly_unchanged and unchanged.issuperset(choices)):
                self.catalog_view.clear_current()
                self._clear_pending()
                pending = None
        kept = {self._keep_shown, *(() if pending is None else place_random.choices(pending))}
        hidden = unchanged - kept
        self.catalog_view.set_excluded(gaia_only | hidden)
        count = sum(1 for entry in object_catalog.objects() if not entry.hidden and entry.id in hidden)
        noun = "object" if count == 1 else "objects"
        self.unchanged_note.setText(f"{count} unchanged {noun} hidden (Settings > Mods)")
        self.unchanged_note.setVisible(count > 0)

    def refresh_player_labels(self, labels, colors, team_indices) -> None:
        """GH #130: relabel the Place owner combo and the inspector's Owner
        field in place, keeping each one's selection and "(mixed)" row.
        `team_indices` picks each owner's portrait colour (GH #374)."""
        self._player_labels = labels
        self._player_colors = colors
        self._team_indices = team_indices
        _relabel_player_rows(self.owner_combo, labels, colors)
        _relabel_player_rows(self.garrison_owner_combo, labels, colors)
        owner = self.unit_field_editors.get("player")
        if owner is not None:
            _relabel_player_rows(owner, labels, colors)
        self._sync_team_colors()

    def _team_rgb(self, player_id: int | None) -> tuple[int, int, int]:
        """The owner's portrait colour, the game editor panel's (GH #374); GAIA's for None (a mixed-owner group)."""
        return portrait_rgb(self._team_indices, GAIA_PLAYER_ID if player_id is None else player_id)

    def _sync_team_colors(self) -> None:
        """Portrait fills: the Owner combo's for the pick and the list, the inspector Owner's for the selection.
        The portrait civs follow the same owners."""
        placing = self._team_rgb(self.owner_combo.currentData())
        self.placing_card.set_team_color(placing)
        self.catalog_view.set_team_color(placing)
        self.selection_card.set_team_color(self._team_rgb(self.unit_field_editors["player"].currentData()))
        self.refresh_portrait_civs()

    def refresh_portrait_civs(self) -> None:
        """GH #372: each portrait in its owner's civ, the Owner combo's for the pick and
        the list, the inspector Owner's for the selection (GAIA's for a mixed group).
        The viewer calls it when a player's civ can change without a label or colour."""
        placing = self._portrait_civ(self.owner_combo.currentData())
        old, self._placing_civ = self._placing_civ, placing
        self.placing_card.set_civ(placing)
        self.catalog_view.set_civ(placing)
        pending = self._pending_object_const
        renamed = pending is not None and object_catalog.name_civ_key(pending, old) != object_catalog.name_civ_key(pending, placing)
        if renamed and not place_random.is_random(pending):
            self._show_pending_name(pending, self._owner_pick_name(pending), None)
        self.selection_card.set_civ(self._portrait_civ(self.unit_field_editors["player"].currentData()))
        self._on_placing_art(self._team_rgb(self.owner_combo.currentData()), placing)

    def _portrait_civ(self, player_id) -> int | None:
        return self._portrait_civ_for(player_id) if isinstance(player_id, int) else None

    def select_owner(self, player_id: int) -> bool:
        index = self.owner_combo.findData(player_id)
        if index < 0:
            return False
        self.owner_combo.setCurrentIndex(index)
        return True

    # -- inspector pane ------------------------------------------------------

    def _build_inspector_pane(self) -> QWidget:
        """Wrapped in a QScrollArea(widgetResizable=True), exactly like
        TriggerPanel._build_property_page(): nothing outside it may have a
        large intrinsic minimum, because QStackedWidget.minimumSizeHint() is
        the max over every page and would make this page a floor for the
        whole window otherwise."""
        self.inspector_area = QScrollArea()
        self.inspector_area.setWidgetResizable(True)
        self.inspector_host = QWidget()
        self.inspector_layout = QVBoxLayout(self.inspector_host)

        # The count line, and GH #357's way back from a pick to the selection beside it.
        # The row hides whole: a shown, empty row would still take a layout gap.
        self.count_row = QWidget()
        count_layout = QHBoxLayout(self.count_row)
        count_layout.setContentsMargins(0, 0, 0, 0)
        self.unit_inspector_empty = QLabel("No unit selected")
        self.unit_inspector_empty.setWordWrap(True)
        count_layout.addWidget(self.unit_inspector_empty, stretch=1)
        self.show_selection_button = QPushButton("Show selection")
        self.show_selection_button.setFlat(True)
        # NoFocus, like the catalog's buttons: the map keeps the focus its arrow-key nudge needs.
        self.show_selection_button.setFocusPolicy(Qt.NoFocus)
        self.show_selection_button.setToolTip("Show the selected units' portrait and fields again")
        self.show_selection_button.clicked.connect(lambda *_: self._show_selection_clicked())
        count_layout.addWidget(self.show_selection_button)
        self.inspector_layout.addWidget(self.count_row)

        # GH #148's follow-up: the pick's portrait, Unit ID and base stats. It
        # shares one slot with the selection block below, so the two never
        # compete for the pane's height: it shows while nothing is selected, or
        # over a selection after a catalog pick (GH #357, _apply_slot).
        self.placing_card = UnitCard(stable=True, loader=self.thumb_loader)
        self.placing_card.clear("Placing: (none)")
        self.placing_label = self.placing_card.name_label
        self.inspector_layout.addWidget(self.placing_card)

        # Everything about the selection, hidden whole while the pick has the slot, so each
        # child keeps the visibility the viewer gave it. Default spacing: the same style metric as inspector_layout's.
        self.selection_block = QWidget()
        selection_layout = QVBoxLayout(self.selection_block)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        self.inspector_layout.addWidget(self.selection_block)

        self.unit_field_labels: dict[str, QLabel] = {}
        self.unit_field_editors: dict[str, QWidget] = {}
        self.unit_field_captions: dict[str, QLabel] = {}
        # GH #148: portrait, name, Unit ID and stats; the names below are aliases of its widgets.
        self.selection_card = UnitCard(loader=self.thumb_loader)
        self.unit_header = self.selection_card
        self.unit_portrait = self.selection_card.portrait
        self.unit_stats_grid = self.selection_card.stats_grid
        self.unit_stat_rows = self.selection_card.stat_rows
        self.unit_field_labels["name"] = self.selection_card.name_label
        self.unit_field_labels["unit_const"] = self.selection_card.const_label
        self.unit_field_captions["unit_const"] = self.selection_card.const_caption
        selection_layout.addWidget(self.selection_card)
        # GH #49 slices 2 and 3: what the triggers and the technologies set a selected building's
        # range to, filled by the viewer (show_trigger_ranges, show_tech_ranges), hidden otherwise.
        self.trigger_range_label, self.tech_range_label = QLabel(""), QLabel("")
        for label in (self.trigger_range_label, self.tech_range_label):
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            label.setVisible(False)
            selection_layout.addWidget(label)

        self.unit_inspector_grid = QWidget()
        grid = QGridLayout(self.unit_inspector_grid)
        grid.setContentsMargins(0, 0, 0, 0)
        # Extra pane width goes to the editors: unstretched, Qt widens the captions first (TASK-247).
        grid.setColumnStretch(1, 1)
        # Group mode's "(mixed)" spinbox value, one step below the live minimum.
        # A FLOAT's is set per group by _set_spin_mixed (None when not mixed).
        self._mixed_sentinels: dict[str, float | None] = {}
        grid_specs = [spec for spec in unit_fields.FIELDS if spec.field_id not in _HEADER_FIELDS]
        for row, spec in enumerate(grid_specs):
            caption = QLabel(f"{spec.label}:")
            grid.addWidget(caption, row, 0)
            self.unit_field_captions[spec.field_id] = caption
            if spec.field_id == "rotation":
                # The full caveat, always reachable at zero vertical cost; never shown inline (GH #147).
                caption.setToolTip(_ROTATION_TOOLTIP)
                self.unit_rotation_label = caption
            elif spec.field_id == "z":
                caption.setToolTip(_Z_TOOLTIP)
            # A conditional field gets BOTH widgets, in the same cell: the
            # editor for consts its rule admits, and the plain read-only label
            # every other const keeps. _apply_conditional_fields() shows one
            # and hides the other per selection, and a hidden widget takes no
            # layout space, so the row never doubles in height.
            if not spec.editable or spec.conditional:
                value = QLabel("")
                value.setWordWrap(True)
                value.setTextInteractionFlags(Qt.TextSelectableByMouse)
                grid.addWidget(value, row, 1)
                self.unit_field_labels[spec.field_id] = value
            if not spec.editable:
                continue
            if spec.kind == unit_fields.PLAYER:
                # TASK-344: a stray wheel over the inspector scrolls it, not the owner.
                combo = FocusWheelComboBox()
                for player_id in range(GAIA_PLAYER_ID, MAX_PLAYER_ID + 1):
                    _add_player_item(combo, player_id, self._player_labels, self._player_colors, player_id)
                combo.currentIndexChanged.connect(
                    lambda _, s=spec, w=combo: self._field_changed(s, w.currentData())
                )
                combo.currentIndexChanged.connect(lambda _index: self._sync_team_colors())
                grid.addWidget(combo, row, 1)
                self.unit_field_editors[spec.field_id] = combo
            elif spec.kind == unit_fields.FACING:
                # GH #61: whole facings, one per wheel notch, wrapping n-1 -> 0.
                # The per-const range is set by _apply_conditional_fields.
                spin = _FacingSpinBox()
                spin.setWrapping(True)
                spin.setKeyboardTracking(False)  # see the FLOAT branch below
                # TASK-023: the dial only drives the spinbox, which stays the one emitter.
                dial = facing_dial.FacingDial()
                dial.on_commit = self._dial_commit
                dial.on_step = spin.stepBy
                # Unguarded by _populating: a selection change hides the dial under it, and that close must land.
                dial.on_drag = self._on_rotation_drag
                # Before _field_changed, and read live: an edit's re-populate may set a newer value.
                spin.valueChanged.connect(lambda _value: self._sync_rotation_dial_value())
                spin.valueChanged.connect(
                    lambda value, s=spec: self._field_changed(s, value)
                )
                spin.stepped.connect(lambda steps, s=spec: self._field_stepped(s, steps))
                cell = QWidget()
                cell_layout = QHBoxLayout(cell)
                cell_layout.setContentsMargins(0, 0, 0, 0)
                cell_layout.addWidget(spin, 1)
                cell_layout.addWidget(dial, 0)
                grid.addWidget(cell, row, 1)
                self.unit_field_editors[spec.field_id] = spin
                self.unit_rotation_dial = dial
                self.unit_rotation_cell = cell
                self._mixed_sentinels[spec.field_id] = -1
            elif spec.kind == unit_fields.CHOICE:
                # GH #186. Never in _mixed_sentinels: a -1 sentinel would swallow
                # Capture Flag's "Default". Its "(mixed)" is an item with data None.
                combo = FocusWheelComboBox()
                for raw, label in spec.choices:
                    combo.addItem(label, raw)
                # The longest label would otherwise set the pane's minimum width.
                _fit_combo_width(combo)
                combo.currentIndexChanged.connect(
                    lambda _, s=spec, w=combo: self._field_changed(s, w.currentData())
                )
                grid.addWidget(combo, row, 1)
                self.unit_field_editors[spec.field_id] = combo
            else:  # FLOAT: X, Y or Z
                spin = _CoordSpinBox()
                spin.setDecimals(spec.decimals)
                # Initial only: the map-derived range is applied at populate.
                spin.setRange(spec.minimum, spec.maximum)
                # setKeyboardTracking(False) is load-bearing the same way
                # viewer_common._make_spinbox's own comment explains: without
                # it, typing a multi-digit value over an old one fires
                # valueChanged once per digit, recording one undo step per
                # keystroke instead of one per commit (trap 3).
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(
                    lambda value, s=spec: self._field_changed(s, value)
                )
                spin.stepped.connect(lambda delta, s=spec: self._field_stepped(s, delta))
                grid.addWidget(spin, row, 1)
                self.unit_field_editors[spec.field_id] = spin
                self._mixed_sentinels[spec.field_id] = None
        selection_layout.addWidget(self.unit_inspector_grid)

        # A separate grid (GH #42), on the stats grid's own pattern and for
        # the same reason: a garrison is a list of OTHER units, not a field of
        # the selected one. The panel stays model-free -- show_garrison() is
        # handed finished rows by the viewer, which owns the model.
        self.garrison_header = QLabel("<b>Garrison</b>")
        selection_layout.addWidget(self.garrison_header)

        self.garrison_tree = QTreeWidget()
        self.garrison_tree.setHeaderLabels(["Unit", "Owner"])
        self.garrison_tree.setRootIsDecorated(False)
        self.garrison_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.garrison_tree.setMaximumHeight(_GARRISON_TREE_MAX_PX)
        self.garrison_tree.setToolTip(
            "Units inside this one. They are hidden on the map unless "
            "Filters > Show Garrisoned Units is on; double-click a row to select one"
        )
        self.garrison_tree.itemSelectionChanged.connect(self._garrison_selection_changed)
        self.garrison_tree.itemDoubleClicked.connect(self._garrison_double_clicked)
        selection_layout.addWidget(self.garrison_tree)

        self.garrison_note = QLabel("")
        self.garrison_note.setWordWrap(True)
        selection_layout.addWidget(self.garrison_note)

        # Three rows of at most three (GH #115; GH #204 regrouped them around Cut): a fourth
        # button overflows the inspector at MIN_USEFUL_WIDTH or leaves 8 px (measured offscreen).
        self.garrison_buttons = QWidget()
        rows_layout = QVBoxLayout(self.garrison_buttons)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        self.garrison_button_rows = (QWidget(), QWidget(), QWidget())
        for row in self.garrison_button_rows:
            QHBoxLayout(row).setContentsMargins(0, 0, 0, 0)
            rows_layout.addWidget(row)
        self.garrison_add_button = QPushButton("Add...")
        self.garrison_add_button.clicked.connect(lambda *_: self._on_garrison_add())
        self.garrison_pick_button = QPushButton("Pick from map")
        self.garrison_pick_button.setCheckable(True)
        self.garrison_pick_button.setToolTip("Click units on the map to put them inside; Esc or right-click to finish")
        self.garrison_pick_button.toggled.connect(self._garrison_pick_toggled)
        self.garrison_duplicate_button = QPushButton("Duplicate")
        self.garrison_duplicate_button.setToolTip("Copy the selected rows inside this same host")
        self.garrison_duplicate_button.clicked.connect(
            lambda *_: self._garrison_rows_clicked(self._on_garrison_duplicate)
        )
        self.garrison_cut_button = QPushButton("Cut")
        self.garrison_cut_button.setToolTip(
            "Mark the selected rows to move: Paste inside another host moves the same units there, "
            "so triggers naming them keep working"
        )
        self.garrison_cut_button.clicked.connect(lambda *_: self._garrison_rows_clicked(self._on_garrison_cut))
        self.garrison_copy_button = QPushButton("Copy")
        self.garrison_copy_button.setToolTip("Copy the selected rows, to paste inside this or another host")
        self.garrison_copy_button.clicked.connect(lambda *_: self._garrison_rows_clicked(self._on_garrison_copy))
        self.garrison_paste_button = QPushButton("Paste")
        self.garrison_paste_button.setToolTip(
            "Add copies of the copied rows inside this host, or move the cut rows here; each keeps its own owner"
        )
        self.garrison_paste_button.clicked.connect(lambda *_: self._on_garrison_paste())
        self.garrison_unload_button = QPushButton("Unload")
        self.garrison_unload_button.setToolTip("Take the selected rows out, onto the tile beside this host")
        self.garrison_unload_button.clicked.connect(lambda *_: self._garrison_rows_clicked(self._on_garrison_unload))
        self.garrison_delete_button = QPushButton("Delete")
        self.garrison_delete_button.clicked.connect(lambda *_: self._garrison_delete_clicked())
        # TASK-480: it acts on activated, which Qt 5 emits for a wheel notch.
        self.garrison_owner_combo = FocusWheelComboBox()
        self.garrison_owner_combo.setToolTip("Give the selected rows a new owner")
        self.garrison_owner_combo.addItem("Owner...", None)
        for player_id in range(GAIA_PLAYER_ID, MAX_PLAYER_ID + 1):
            _add_player_item(self.garrison_owner_combo, player_id, self._player_labels, self._player_colors, player_id)
        self.garrison_owner_combo.activated.connect(self._garrison_owner_activated)
        groups = (
            (self.garrison_add_button, self.garrison_pick_button, self.garrison_duplicate_button),
            (self.garrison_cut_button, self.garrison_copy_button, self.garrison_paste_button),
            (self.garrison_unload_button, self.garrison_delete_button, self.garrison_owner_combo),
        )
        for row, widgets in zip(self.garrison_button_rows, groups, strict=True):
            for widget in widgets:
                row.layout().addWidget(widget)
            row.layout().addStretch(1)
        self._set_garrison_row_actions_enabled(False)
        selection_layout.addWidget(self.garrison_buttons)
        self.hide_garrison()

        self.inspector_layout.addStretch(1)
        self.inspector_area.setWidget(self.inspector_host)
        return self.inspector_area

    @property
    def portrait_source(self) -> str | None:
        """The selection card's: "icon", "sprite" or None."""
        return self.selection_card.portrait_source

    def reload_catalog(self) -> None:
        """After a game dataset switch (GH #67): the catalog's rows, re-read from
        object_catalog. The pending pick stays, under its new name, while the
        new catalog lists its const as the same object (object_catalog.
        same_object_in_aoe2), ticking the show-hidden box for a hidden row as
        pick_object() does. It is dropped otherwise: an empty slot (Mule Cart
        1808 under RoR) or a reused one (93, Spearman and Hoplite)."""
        self.catalog_view.reload_entries()
        self._keep_pending_after_reload()
        # The new dataset has its own GAIA-only set (GH #32).
        self.refresh_owner_filter()
        self._on_favorites_changed()

    def rename_catalog(self) -> None:
        """After Settings > Mods' "(data mod)" label changes (GH #265): the same
        rows and pending pick, under the names object_catalog now gives them."""
        self.catalog_view.reload_entries()
        pending = self._pending_object_const
        if pending is not None and not place_random.is_random(pending):
            self._set_pending_object(pending)
        self._on_favorites_changed()

    def _keep_pending_after_reload(self) -> None:
        pending = self._pending_object_const
        if pending is None or place_random.is_random(pending):
            return
        entry = object_catalog.entry(object_catalog.objects(), pending)
        if entry is not None and object_catalog.same_object_in_aoe2(pending):
            if entry.hidden and self.catalog_view.show_hidden_checkbox is not None:
                self.catalog_view.show_hidden_checkbox.setChecked(True)
            self._set_pending_object(pending)
            return
        self._clear_pending()

    def _clear_pending(self) -> None:
        self._pending_object_const = None
        self._rolled_const = None
        self._pending_name = None
        self.placing_card.clear("Placing: (none)")
        self.placing_label.setToolTip("")
        self._on_pending_changed()
        if self._pick_in_slot:
            # A pick that went away (an owner filter, a dataset switch) hands the slot back.
            self._pick_in_slot = False
            self._apply_slot()

    def refresh_thumbnails(self) -> None:
        """After an install change: the list's thumbnails and modes, and both cards' stat icons and portraits."""
        self.thumb_loader.clear()
        self.catalog_view.refresh_thumbnails()
        self.placing_card.refresh_thumbnails()
        self.selection_card.refresh_thumbnails()
        self._on_favorites_changed()

    def _apply_slot(self) -> None:
        """The one slot under the count line (GH #357): the selection block, or
        the placing card while nothing is selected or a catalog pick holds the
        slot. The selection stays selected under a pick, so the count line
        names it and Show selection brings it back."""
        pick_shown = self._has_selection and self._pick_in_slot
        self.selection_block.setVisible(self._has_selection and not pick_shown)
        self.placing_card.setVisible(not self._has_selection or pick_shown)
        count = self._selection_count
        if not self._has_selection:
            self.unit_inspector_empty.setText("No unit selected")
        elif pick_shown or count > 1:
            self.unit_inspector_empty.setText("1 unit selected" if count == 1 else f"{count} units selected")
        # One unit's own card stands in for its count line.
        self.count_row.setVisible(not self._has_selection or pick_shown or count > 1)
        self.show_selection_button.setVisible(pick_shown)
        self._fit_inspector_height()

    def show_pick(self) -> None:
        """A user's catalog pick takes the slot over the selection until the next
        show_unit()/show_group() or Show selection (GH #357). With nothing
        selected the placing card already has the slot: no-op."""
        if not self._has_selection:
            return
        # Pick from map would keep filling a host whose garrison block just hid.
        self.garrison_pick_button.setChecked(False)
        self._pick_in_slot = True
        self._apply_slot()

    def _show_selection_clicked(self) -> None:
        self._pick_in_slot = False
        self._apply_slot()

    def show_unit(self, entry) -> None:
        """Populates every field from `entry` (a unit_pick index entry), or
        blanks and hides the grid for None -- the "nothing selected" state,
        whose count line reads "No unit selected"; follow a None call with
        show_selection_count() when the caller has another count to report.
        Either way the selection takes the slot back from a pick (GH #357)."""
        self._pick_in_slot = False
        # Undo any group-mode state first: the "(mixed)" combo item, the
        # widened spin ranges, the hidden per-unit rows and the reworded note.
        self._populating = True
        try:
            self._leave_group_mode()
        finally:
            self._populating = False
        # The viewer follows with show_trigger_ranges()/show_tech_ranges() for a building it has a line for.
        self.trigger_range_label.setVisible(False)
        self.tech_range_label.setVisible(False)
        if entry is None:
            self._has_selection = False
            self._selection_count = 0
            for label in self.unit_field_labels.values():
                label.setText("")
            self.unit_field_labels["rotation"].setToolTip("")
            self.selection_card.clear()
            self.hide_garrison()
            self._apply_slot()
            return
        unit = entry.unit
        # The viewer's _apply_garrison_block() then shows or hides the block; the
        # same host isn't hidden here, so it refreshes in place, focus kept (TASK-710).
        if unit.reference_id != self._garrison_host:
            self.hide_garrison()
        texts = {
            "rotation": f"{unit.rotation:g}",
            "reference_id": str(unit.reference_id),
            "garrisoned_in_id": str(getattr(unit, "garrisoned_in_id", -1)),
        }
        for field, text in texts.items():
            self.unit_field_labels[field].setText(text)
        self._apply_text_gates()
        # Guards the editors below against _field_changed recording a
        # phantom undo step from this programmatic populate -- the same
        # _populating guard players_panel._changed() uses.
        self._populating = True
        try:
            self.unit_field_editors["player"].setCurrentIndex(
                max(self.unit_field_editors["player"].findData(entry.player_id), 0)
            )
            _limit_owner_rows(self.unit_field_editors["player"], unit.unit_const in unit_kind.gaia_only_consts())
            for field_id, value in (("x", unit.x), ("y", unit.y), ("z", getattr(unit, "z", 0.0))):
                spin = self.unit_field_editors[field_id]
                # Range before value, or setValue clamps silently to the
                # previous unit's range (GH #118).
                spin.setRange(*self._coordinate_range(field_id, [value]))
                spin.setValue(value)
            self._apply_choice_fields([unit])
            self._apply_conditional_fields([unit])
        finally:
            self._populating = False
        self.selection_card.show_const(unit.unit_const, const_text=self._const_text(unit.unit_const, [entry]))
        self._has_selection = True
        self._selection_count = 1
        self._apply_slot()

    def _const_text(self, const: int, entries) -> str | None:
        note = self._stored_const_text([(entry.player_id, entry.unit) for entry in entries])
        return None if note is None else f"{const} ({note})"

    def show_group(self, entries) -> None:
        """2+ selected units (GH #71): the same grid, each field showing the
        members' common value or "(mixed)". A typed value then applies to
        every member (ViewerWindow._on_unit_field_changed), while a step on
        X, Y or Z shifts every member by that step (GH #154, reported through
        on_unit_field_step), as does a step on a "(mixed)" Rotation, which
        turns every member by it (TASK-548). Reference ID and Garrisoned in are
        per-unit only, so their rows are hidden. Takes the slot back from a pick (GH #357)."""
        self._pick_in_slot = False
        # A garrison is per-host, so the block has nothing to say about a
        # 2+ selection (GH #42), like Reference ID and Garrisoned in.
        self.hide_garrison()
        # The range lines are per unit too (GH #49 slices 2 and 3).
        self.trigger_range_label.setVisible(False)
        self.tech_range_label.setVisible(False)
        units = [entry.unit for entry in entries]
        consts = {unit.unit_const for unit in units}
        common_const = next(iter(consts)) if len(consts) == 1 else None
        # Stats and portrait only when every member shares one const.
        if common_const is None:
            self.selection_card.show_mixed(len(consts))
        else:
            self.selection_card.show_const(common_const, const_text=self._const_text(common_const, entries))
        self.unit_field_labels["reference_id"].setText("")
        self.unit_field_labels["garrisoned_in_id"].setText("")
        coords = {
            "x": [unit.x for unit in units],
            "y": [unit.y for unit in units],
            "z": [getattr(unit, "z", 0.0) for unit in units],
        }
        self._populating = True
        try:
            self._set_group_owner({entry.player_id for entry in entries})
            gaia_only = unit_kind.gaia_only_consts()
            _limit_owner_rows(self.unit_field_editors["player"], all(unit.unit_const in gaia_only for unit in units))
            for field_id, values in coords.items():
                self._set_group_spin(field_id, values)
                self.unit_field_editors[field_id].relative_steps = True
                self.unit_field_editors[field_id].setToolTip(_GROUP_STEP_TOOLTIP)
            self._apply_choice_fields(units)
            self._apply_conditional_fields(units)
        finally:
            self._populating = False
        for field_id in ("reference_id", "garrisoned_in_id"):
            self.unit_field_captions[field_id].setVisible(False)
            self.unit_field_labels[field_id].setVisible(False)
        self._has_selection = True
        self._selection_count = len(entries)
        self._apply_slot()

    def _leave_group_mode(self) -> None:
        """Restores single-unit state. Caller holds the populating guard:
        setRange clamping off the sentinel and removeItem both emit."""
        combo = self.unit_field_editors["player"]
        if combo.count() and combo.itemData(0) is None:
            combo.removeItem(0)
        for spec in unit_fields.FIELDS:
            if spec.kind == unit_fields.CHOICE:
                self._strip_choice_extras(spec)
        for field_id in self._mixed_sentinels:
            self._set_spin_mixed(field_id, False)
        for field_id in ("x", "y", "z"):
            self.unit_field_editors[field_id].relative_steps = False
            self.unit_field_editors[field_id].setToolTip("")
        for field_id in ("reference_id", "garrisoned_in_id"):
            self.unit_field_captions[field_id].setVisible(True)
            self.unit_field_labels[field_id].setVisible(True)
        self.unit_rotation_label.setToolTip(_ROTATION_TOOLTIP)

    def _set_group_owner(self, players: set[int]) -> None:
        combo = self.unit_field_editors["player"]
        has_mixed_item = combo.count() and combo.itemData(0) is None
        if len(players) == 1:
            if has_mixed_item:
                combo.removeItem(0)
            combo.setCurrentIndex(max(combo.findData(next(iter(players))), 0))
            return
        if not has_mixed_item:
            combo.insertItem(0, _MIXED_TEXT, None)
        combo.setCurrentIndex(0)

    def _strip_choice_extras(self, spec: unit_fields.UnitFieldSpec) -> None:
        """Takes a CHOICE combo back to its spec's own items: drops a leading
        "(mixed)" and a trailing "Other (N)". Caller holds the populating guard."""
        combo = self.unit_field_editors[spec.field_id]
        if combo.count() and combo.itemData(0) is None:
            combo.removeItem(0)
        while combo.count() > len(spec.choices):
            combo.removeItem(combo.count() - 1)

    def _apply_text_gates(self) -> None:
        """Disables each read-only TEXT row whose field the loaded file does not store, with why."""
        for spec in unit_fields.FIELDS:
            gate = spec.requires_codec_field
            if spec.kind != unit_fields.TEXT or gate is None:
                continue
            supported = self._codec_field_supported(gate)
            for widget in (self.unit_field_captions[spec.field_id], self.unit_field_labels[spec.field_id]):
                widget.setEnabled(supported)
                widget.setToolTip("" if supported else _CODEC_FIELD_TOOLTIPS[gate])

    def _apply_choice_fields(self, units) -> None:
        """Populates each CHOICE row (GH #186) for the selected unit(s): the
        shared raw value's label, "Other (N)" for a shared value the spec has
        no label for, or "(mixed)", repeated as the combo's tooltip. A row
        whose field the loaded file does not store is disabled on "Default"
        with a tooltip saying why.

        Only ever called with the populating guard already held, like
        _apply_conditional_fields: every step here emits currentIndexChanged.
        """
        for spec in unit_fields.FIELDS:
            if spec.kind != unit_fields.CHOICE:
                continue
            combo = self.unit_field_editors[spec.field_id]
            self._strip_choice_extras(spec)
            gate = spec.requires_codec_field
            supported = gate is None or self._codec_field_supported(gate)
            combo.setEnabled(supported)
            self.unit_field_captions[spec.field_id].setToolTip("" if supported else _CODEC_FIELD_TOOLTIPS[gate])
            if not supported:
                # The first choice is the field's default, the only value such a file can hold.
                combo.setCurrentIndex(0)
                combo.setToolTip(_CODEC_FIELD_TOOLTIPS[gate])
                continue
            values = {_CHOICE_READERS[spec.field_id](unit) for unit in units}
            if len(values) > 1:
                combo.insertItem(0, _MIXED_TEXT, None)
                index = 0
            else:
                value = next(iter(values))
                index = combo.findData(value)
                if index < 0:
                    combo.addItem(_OTHER_CHOICE.format(value=value), value)
                    index = combo.count() - 1
            combo.setCurrentIndex(index)
            # The closed combo cuts the longest label at MIN_USEFUL_WIDTH, so the full one is on hover.
            combo.setToolTip(combo.currentText())

    def _coordinate_range(self, field_id: str, values) -> tuple[float, float]:
        """X/Y/Z's live range (GH #118): the loaded map's bounds, or the
        spec's wide fallback with no scenario, widened over `values`."""
        size = self._map_size()
        if size is None:
            spec = unit_fields.FIELDS_BY_ID[field_id]
            bounds = (spec.minimum, spec.maximum)
        else:
            bounds = unit_fields.coordinate_bounds(field_id, *size)
        return unit_fields.widen(bounds, values)

    def _set_spin_mixed(self, field_id: str, mixed: bool, values=()) -> None:
        """"(mixed)" is the special value text, shown only at minimum(), so
        the range widens down to the sentinel and the value parks there.
        `values` widens a FLOAT's live range over the selected units'. A
        FACING step over "(mixed)" turns rather than aligns (TASK-548)."""
        spec = unit_fields.FIELDS_BY_ID[field_id]
        spin = self.unit_field_editors[field_id]
        # A facing's maximum is per-const (set by _apply_conditional_fields),
        # so only its minimum toggles here.
        if spec.kind == unit_fields.FACING:
            minimum, maximum = 0, spin.maximum()
            step = 1
            spin.relative_steps = mixed
        else:
            minimum, maximum = self._coordinate_range(field_id, values)
            # One display step, not singleStep() (1.0): nothing off-map is
            # typeable between the sentinel and the minimum.
            step = 10 ** -spec.decimals
        if mixed:
            spin.setRange(minimum - step, maximum)
            if spec.kind != unit_fields.FACING:
                # Qt's rounded bound, which is what valueChanged will emit.
                self._mixed_sentinels[field_id] = spin.minimum()
            spin.setSpecialValueText(_MIXED_TEXT)
            spin.setValue(self._mixed_sentinels[field_id])
        else:
            # Cleared too: special text would otherwise show for a real 0.
            spin.setSpecialValueText("")
            spin.setRange(minimum, maximum)
            if spec.kind != unit_fields.FACING:
                self._mixed_sentinels[field_id] = None

    def _set_group_spin(self, field_id: str, values: list[float]) -> None:
        # Compared at the spinbox's own decimals: raw == would read units
        # rotated or moved by different paths as "(mixed)" forever.
        spec = unit_fields.FIELDS_BY_ID[field_id]
        facing = spec.kind == unit_fields.FACING
        decimals = 0 if facing else spec.decimals
        # A facing's range is per-const, so only a FLOAT widens over values.
        range_values = () if facing else values
        if len({round(value, decimals) for value in values}) == 1:
            self._set_spin_mixed(field_id, False, range_values)
            self.unit_field_editors[field_id].setValue(values[0])
        else:
            self._set_spin_mixed(field_id, True, range_values)

    def _apply_conditional_fields(self, units) -> None:
        """Swaps each conditional field between its editor and its read-only
        label for the selected unit(s) -- today only Rotation, whose rule is
        unit_variant.is_rotation_editable. The editor shows if ANY unit's const
        admits it, or if every selected unit is a gate (rotation_field_mode's
        "gate" mode); for a group, the Rotation caption's tooltip leads with a
        note if a typed value would skip any member, never an inline label
        (GH #198). A lone read-only unit gets a tooltip on its value (GH #147).

        Only ever called with the populating guard already held: it sets an
        editor's value, and the resulting valueChanged must not record a
        phantom undo step.

        Rotation has three modes (unit_variant.rotation_field_mode). As a facing
        (GH #61), rotation_to_facing wraps a junk stored value like 7.0 (574
        corpus placements) onto its own frame, and a group whose members
        differ in direction count edits on the finest grid and reads as one
        facing when every member sits where that facing puts it
        (unit_rotation.common_facing). As a variant
        (GH #123), on a selection with no ANGLE member, the range is the fewest
        variants any member has. As a gate orientation (GH #61), on an all-gate
        selection, 0..3 in Rotate's order. Every way the range is set before the value,
        or the value would clamp to the previous selection's maximum.
        """
        group = len(units) > 1
        for spec in unit_fields.FIELDS:
            if not spec.conditional:
                continue
            rule = _FIELD_CONDITIONALS[spec.conditional]
            admitted = [unit for unit in units if rule(unit.unit_const)]
            # Over every unit, as the viewer asks it: "gate" needs the whole selection.
            mode = unit_variant.rotation_field_mode(unit.unit_const for unit in units)
            allowed = bool(admitted) or (spec.field_id == "rotation" and mode == "gate")
            editor = self.unit_field_editors[spec.field_id]
            editor.setVisible(allowed)
            label = self.unit_field_labels[spec.field_id]
            label.setVisible(not allowed)
            if spec.field_id != "rotation":
                continue
            # Counted from the active mode's writable set, not the rule's
            # admitted one: in facing mode a typed value skips a tree too.
            if mode == "facing":
                writable = [unit for unit in admitted if unit_rotation.rotation_is_angle(unit.unit_const)]
            elif mode == "gate":
                writable = list(units)
            else:
                writable = admitted
            skipped = len(units) - len(writable)
            # GH #147: a lone read-only unit explains itself in a tooltip on its value.
            readonly_single = not group and not allowed
            label.setToolTip(_readonly_rotation_tooltip(units[0].unit_const) if readonly_single else "")
            # Only for a group a typed value would skip part of; "gate" mode skips nobody.
            note = ""
            if group and skipped > 0:
                if mode == "variant":
                    turned = len(writable)
                    note = _GROUP_VARIANT_NOTE.format(
                        turned=turned, objects="object" if turned == 1 else "objects", skipped=skipped, total=len(units)
                    )
                    # Tail over the skipped members only: the typed value already steps the trees.
                    note += _rotate_tail([unit for unit in units if not unit_variant.is_cyclable(unit.unit_const)])
                elif mode == "facing":
                    turned = len(writable)
                    note = _GROUP_ROTATION_NOTE.format(
                        turned=turned, units="unit" if turned == 1 else "units", skipped=skipped, total=len(units)
                    )
                    note += _rotate_tail(units)
                else:  # mode is None: nothing in the group takes a typed value
                    note = _GROUP_NO_ROTATION_NOTE.format(total=len(units)) + _rotate_tail(units)
            # GH #198: the note leads the caption's tooltip instead of taking an inline line.
            self.unit_rotation_label.setToolTip(f"{note}\n\n{_ROTATION_TOOLTIP}" if note else _ROTATION_TOOLTIP)
            if group and not allowed:
                label.setText("(n/a)")
            if mode == "facing":
                scale = unit_rotation.facing_scale(unit.unit_const for unit in writable)
                editor.setRange(editor.minimum(), scale - 1)
                common = unit_rotation.common_facing(
                    [(unit.rotation, unit_rotation.angle_count_for(unit.unit_const)) for unit in writable]
                )
                self._set_spin_mixed(spec.field_id, common is None)
                if common is not None:
                    editor.setValue(common)
                editor.setToolTip(self._facing_tooltip(writable, scale))
            elif mode == "variant":
                scale = unit_variant.variant_scale(unit.unit_const for unit in writable)
                editor.setRange(editor.minimum(), scale - 1)
                self._set_group_spin(spec.field_id, [_variant_of(unit) for unit in writable])
                editor.setToolTip(self._variant_tooltip(writable, scale))
            elif mode == "gate":
                editor.setRange(editor.minimum(), len(_GATE_ORIENTATION_NAMES) - 1)
                self._set_group_spin(spec.field_id, [_gate_index(unit) for unit in writable])
                editor.setToolTip(self._gate_tooltip(writable))
            if group and mode is not None:
                editor.setToolTip(f"{editor.toolTip()}\n{_GROUP_TURN_TOOLTIP}")
            # TASK-023: shown and hidden with the spinbox, so a read-only label never sits under an empty cell.
            self.unit_rotation_cell.setVisible(allowed)
            dial = self.unit_rotation_dial
            dial_shown = allowed and mode in ("facing", "gate")
            dial.setVisible(dial_shown)
            if dial_shown:
                dial.set_mode(mode, editor.maximum() + 1)
                dial.setToolTip(editor.toolTip())
                self._sync_rotation_dial_value()

    def _sync_rotation_dial_value(self) -> None:
        """The dial follows the spinbox; its "(mixed)" sentinel (-1) shows no pointer."""
        value = self.unit_field_editors["rotation"].value()
        self.unit_rotation_dial.set_value(None if value < 0 else value)

    def _dial_commit(self, value: int) -> None:
        self.dial_committing = True
        try:
            self.unit_field_editors["rotation"].setValue(value)
        finally:
            self.dial_committing = False

    def set_rotation_projection(self, flat: bool) -> None:
        """TASK-023: draw the dial as a plain circle (Flat) or with the iso 2:1 squash."""
        self.unit_rotation_dial.set_flat(flat)

    @staticmethod
    def _facing_tooltip(units, scale: int) -> str:
        if len(units) == 1:
            unit = units[0]
            facing = unit_rotation.rotation_to_facing(unit.rotation, scale)
            return f"Facing {facing} of {scale} (stored: {unit.rotation:.4f} rad)"
        counts = sorted({unit_rotation.angle_count_for(unit.unit_const) for unit in units})
        if len(counts) == 1:
            return f"Facing 0 to {scale - 1} of {scale} for every selected unit"
        others = ", ".join(str(count) for count in counts[:-1])
        return (
            f"Facing on a {scale}-direction scale. Units with fewer directions "
            f"({others}) turn to their nearest frame."
        )

    @staticmethod
    def _gate_tooltip(units) -> str:
        order = ", ".join(f"{i} {name}" for i, name in enumerate(_GATE_ORIENTATION_NAMES))
        if len(units) == 1:
            index = _gate_index(units[0])
            head = f"Orientation {index} of 4: {_GATE_ORIENTATION_NAMES[index]} (const {units[0].unit_const})"
        else:
            head = "Orientation for every selected gate"
        return f"{head}. Order {order}, the order Rotate steps."

    @staticmethod
    def _variant_tooltip(units, scale: int) -> str:
        if len(units) == 1:
            unit = units[0]
            return f"Variant {_variant_of(unit)} of {scale} (stored: {unit.rotation:g})"
        counts = sorted({unit_variant.variant_count_for(unit.unit_const) for unit in units})
        if len(counts) == 1:
            return f"Variant 0 to {scale - 1} of {scale} for every selected object"
        return (
            f"Variant 0 to {scale - 1}: the fewest any selected object has. "
            f"Others have {', '.join(str(count) for count in counts[1:])}."
        )

    def clear(self) -> None:
        """Blanks the inspector with no count to report, for _force_mode,
        which resets the selection outright rather than reconciling it."""
        self.show_unit(None)

    def show_selection_count(self, count: int) -> None:
        """Hides the field grids and shows a "No unit selected" / "N units
        selected" readout. The viewer calls it only for an empty selection:
        one unit goes to show_unit(), 2+ to show_group()."""
        self.show_unit(None)
        self.unit_inspector_empty.setText(f"{count} units selected" if count else "No unit selected")

    def show_trigger_ranges(self, text: str, tooltip: str = "") -> None:
        """GH #49 slice 2's Inspector line (trigger_range.describe()), shown
        under the unit header; an empty `text` hides it."""
        self._show_range_line(self.trigger_range_label, text, tooltip)

    def show_tech_ranges(self, text: str, tooltip: str = "") -> None:
        """GH #49 slice 3's line (tech_range.describe()), under the trigger line."""
        self._show_range_line(self.tech_range_label, text, tooltip)

    def _show_range_line(self, label: QLabel, text: str, tooltip: str) -> None:
        label.setText(text)
        label.setToolTip(tooltip)
        label.setVisible(bool(text))
        self._fit_inspector_height()

    def _fit_inspector_height(self) -> None:
        """Tell the scroll area how tall the wrapped content actually is --
        copied from TriggerPanel._fit_property_height() verbatim, including
        its activate()-first trap (measuring before Qt has laid out rows
        added moments ago answers for the PREVIOUS content instead). Three
        word-wrapping labels inside a widgetResizable scroll area reproduce
        the exact defect that method documents: rows draw on top of each
        other while every measurement still reads correct. The outer
        activate() does not reach a child widget's own layout (TASK-339), so
        every nested one is activated first, deepest first."""
        for widget in reversed(self.inspector_host.findChildren(QWidget)):
            layout = widget.layout()
            if layout is not None:
                layout.activate()
        self.inspector_layout.activate()
        height = self.inspector_layout.minimumSize().height()
        width = self.inspector_area.viewport().width()
        if width > 0 and self.inspector_layout.hasHeightForWidth():
            height = max(height, self.inspector_layout.heightForWidth(width))
        self.inspector_host.setMinimumHeight(height)

    def resizeEvent(self, event) -> None:
        """Re-fit the inspector height, whose wrap-driven minimum is a
        function of the pane width -- see TriggerPanel.resizeEvent()."""
        super().resizeEvent(event)
        self._fit_inspector_height()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._split_sized:
            # After the show's layout and resizes: a standalone show() resizes while still hidden.
            QTimer.singleShot(0, self._default_split)

    def _default_split(self) -> None:
        """Once, on the first show: give the inspector its content's height, capped at a
        third of the split, so the placing card shows whole (TASK-420). setSizes([2, 1])
        never did: both values sit under each pane's minimum, and stretch (1, 0) then
        hands every extra pixel to the catalog. A later drag is never overridden."""
        self._fit_inspector_height()
        if self._split_sized or not self.isVisible():
            return
        total = sum(self.splitter.sizes())
        catalog_min = self.splitter.widget(0).minimumSizeHint().height()
        want = self.inspector_host.minimumHeight() + 2 * self.inspector_area.frameWidth()
        want = max(self.inspector_area.minimumSizeHint().height(), min(want, total // 3, total - catalog_min))
        self.splitter.setSizes([total - want, want])
        self._split_sized = True

    # -- garrison block (GH #42) ---------------------------------------------

    def show_garrison(
        self, rows, capacity: int, wrong_type: int = 0, can_paste: bool = False, cut=(), gaia_only=(), host=None
    ) -> None:
        """The Garrison block for the one selected host.

        `rows` is a sequence of (label, owner, reference_id) the viewer built
        from the model -- this panel never reads a model itself. `capacity` is
        the base .dat figure, and `wrong_type` counts occupants the game
        itself would not admit; both are reported, never corrected, since a
        file is shown as it is. `can_paste` is the viewer's call (GH #115): a
        garrison clipboard holding something, and a host that can hold it.
        `cut` is the reference_ids a pending Cut marked here (GH #204).
        `gaia_only` is the reference_ids of GAIA-only occupants (GH #32): a
        selection of only those greys out the Owner combo's player rows.
        Pick from map's checked state is not touched; see set_garrison_pick_armed().
        `host` is the host's reference_id: the same host again keeps the
        selected rows still listed (TASK-710). The caller re-reads its Edit actions.
        """
        rows = list(rows)
        keep = set(self.garrison_selection()) if host is not None and host == self._garrison_host else set()
        self._garrison_host = None if host == -1 else host
        self._garrison_gaia_only = frozenset(gaia_only)
        self.garrison_header.setText(f"<b>Garrison ({len(rows)} / {capacity})</b>")
        # Signals held so the row buttons never pass through disabled, which would move focus.
        self.garrison_tree.blockSignals(True)
        try:
            self.garrison_tree.clear()
            for label, owner, reference_id in rows:
                item = QTreeWidgetItem([label, owner])
                item.setData(0, Qt.UserRole, reference_id)
                self.garrison_tree.addTopLevelItem(item)
                item.setSelected(reference_id in keep)
        finally:
            self.garrison_tree.blockSignals(False)
        self.set_garrison_cut(cut)
        notes = []
        if len(rows) > capacity:
            notes.append(_GARRISON_OVER_CAPACITY.format(count=len(rows), capacity=capacity))
        if wrong_type:
            notes.append(_GARRISON_WRONG_TYPE.format(count=wrong_type))
        self.garrison_note.setText(" ".join(notes))
        self.garrison_note.setVisible(bool(notes))
        self._set_block_widget_enabled(self.garrison_add_button, len(rows) < capacity)
        self.garrison_add_button.setToolTip(
            "" if len(rows) < capacity else f"Full: the game gives this one {capacity} places"
        )
        # An armed pick stays enabled so it can still be switched off.
        pick = self.garrison_pick_button
        self._set_block_widget_enabled(pick, len(rows) < capacity or pick.isChecked())
        self._set_block_widget_enabled(self.garrison_paste_button, can_paste)
        self._garrison_selection_changed()
        for widget in (self.garrison_header, self.garrison_tree, self.garrison_buttons):
            widget.setVisible(True)
        self._fit_inspector_height()

    def hide_garrison(self) -> None:
        """Whenever the selection isn't a single unit that can hold one."""
        self._garrison_host = None
        self.garrison_tree.clear()
        for widget in (self.garrison_header, self.garrison_tree, self.garrison_note, self.garrison_buttons):
            widget.setVisible(False)

    def garrison_selection(self) -> list[int]:
        """The reference_ids of the selected occupant rows."""
        return [item.data(0, Qt.UserRole) for item in self.garrison_tree.selectedItems()]

    def set_garrison_can_paste(self, can_paste: bool) -> None:
        """Paste's enablement alone, so a Copy or a Cut keeps its rows selected."""
        self._set_block_widget_enabled(self.garrison_paste_button, can_paste)

    def set_garrison_cut(self, reference_ids) -> None:
        """Draws the rows a pending Cut holds italic and dimmed, and every
        other row plain, in place: a Cut keeps the rows it cut selected (GH #204)."""
        cut = set(reference_ids)
        italic = QFont()
        italic.setItalic(True)
        dimmed = QBrush(self.garrison_tree.palette().color(QPalette.Disabled, QPalette.Text))
        for index in range(self.garrison_tree.topLevelItemCount()):
            item = self.garrison_tree.topLevelItem(index)
            marked = item.data(0, Qt.UserRole) in cut
            for column in range(self.garrison_tree.columnCount()):
                # None clears the role, back to the tree's own font, colour and tooltip.
                item.setData(column, Qt.FontRole, italic if marked else None)
                item.setData(column, Qt.ForegroundRole, dimmed if marked else None)
                item.setData(column, Qt.ToolTipRole, _GARRISON_CUT_TIP if marked else None)

    def set_garrison_pick_armed(self, armed: bool) -> None:
        """The viewer's word on Pick from map, shown without reporting back."""
        self.garrison_pick_button.blockSignals(True)
        self.garrison_pick_button.setChecked(armed)
        self.garrison_pick_button.blockSignals(False)
        if armed:
            self.garrison_pick_button.setEnabled(True)

    def _set_garrison_row_actions_enabled(self, enabled: bool) -> None:
        for widget in (
            self.garrison_duplicate_button,
            self.garrison_cut_button,
            self.garrison_copy_button,
            self.garrison_unload_button,
            self.garrison_delete_button,
            self.garrison_owner_combo,
        ):
            self._set_block_widget_enabled(widget, enabled)

    def _set_block_widget_enabled(self, widget, enabled: bool) -> None:
        """TASK-710: a focused block widget being disabled hands focus to the
        list first, so the keys keep reaching the Garrison block."""
        if not enabled and widget.window().focusWidget() is widget:
            self.garrison_tree.setFocus(Qt.OtherFocusReason)
        widget.setEnabled(enabled)

    def _garrison_selection_changed(self) -> None:
        selected = self.garrison_selection()
        self._set_garrison_row_actions_enabled(bool(selected))
        _limit_owner_rows(self.garrison_owner_combo, bool(selected) and self._garrison_gaia_only.issuperset(selected))

    def _garrison_pick_toggled(self, checked: bool) -> None:
        self._on_garrison_pick(checked)

    def _garrison_rows_clicked(self, callback) -> None:
        selected = self.garrison_selection()
        if selected:
            callback(selected)

    def _garrison_owner_activated(self, index: int) -> None:
        player_id = self.garrison_owner_combo.itemData(index)
        # Back to the prompt row first, so picking the same owner again still fires.
        self.garrison_owner_combo.setCurrentIndex(0)
        selected = self.garrison_selection()
        if player_id is not None and selected:
            self._on_garrison_owner(selected, player_id)

    def _garrison_delete_clicked(self) -> None:
        selected = self.garrison_selection()
        if selected:
            self._on_garrison_delete(selected)

    def _garrison_double_clicked(self, item, _column: int) -> None:
        self._on_garrison_navigate(item.data(0, Qt.UserRole))

    # -- reporting an edit ---------------------------------------------------

    def _field_changed(self, spec: unit_fields.UnitFieldSpec, value) -> None:
        if self._populating:
            return
        # Landing on a group-mode "(mixed)" placeholder is not an edit.
        if value is None or value == self._mixed_sentinels.get(spec.field_id):
            return
        self._on_unit_field(spec, value)

    def _field_stepped(self, spec: unit_fields.UnitFieldSpec, delta: float) -> None:
        if self._populating:
            return
        self._on_unit_field_step(spec, delta)
