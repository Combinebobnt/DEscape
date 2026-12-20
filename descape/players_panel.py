"""PlayersPanel: the Players mode's left page -- per-player settings for
GAIA and P1..P8.

Structurally a sibling of MapOptionsPanel (same group-box-per-spec-group
form, same _fit_combo_width/_make_spinbox reuse, same three-way tooltip
precedence, same edit-callback/`values`/`current_values()` shape), plus one
thing MapOptionsPanel has no equivalent of: a player selector, since every
spec here is an 8-wide array rather than a scalar.

Writable as of step 3c, for whichever fields the window's
`editable_fields` names -- never worked out here, the same split
MapOptionsPanel keeps (two independent gates: the per-player write path
verifying at all, and the Map Options carrier model it additively rides in
also having to verify -- see the maintainer plan's decision 1). Two
distinct read-only reasons:

- Fields (fixed byte length, a resizable str16, or Personality's own
  splices) that this file's own write path failed to verify for -- the
  window's `read_only_reasons`.
- `player_type` (ai_type, the "AI type" row), which follows Personality and
  is only ever written as part of a Personality choice -- `_PLAYER_TYPE_REASON`,
  resolved here since it is a fact about the field, not the file. The
  in-game Player Type control is the separate, editable `human` row.

`tribe_name` is the one TEXT-kind spec: a `QLineEdit` when editable, a
read-only `QLabel` otherwise. civilization/architecture are COMBO-kind as of
Step A -- see `player_fields.civilization_choices()`.

Personality (GH #126) is its own PERSONALITY kind, a non-editable combo:
the window's `PersonalityOptions` supplies the scanned choices, and a stored
value matching none of them gets a "(stored)" row that restores the file's
own bytes. It reports the chosen key, never a name, through the same
on_player_field callback, and never reads any AI script text itself.

Number of Players (step 3e) is the one row here that is not a
PlayerFieldSpec and not per-player: a single spinbox above the player
selector, outside every group box, since it describes the scenario rather
than the selected player. It carries its own gate too -- writing it needs
FileHeader.player_count's offset as well as the eight `active` flags, and
the header walk that supplies it fails on a scenario version 1.37 file, so
it can be the only read-only row on a file whose other rows all edit fine.

GAIA is the selector's first row (GH #187), showing only
`player_fields.GAIA_FIELDS`: the rows the in-game editor's Players tab shows
for GAIA. Tribe name, name string ID, base priority and Personality are
absent there, and the Point of View pair is not a Players-tab control at all.
GAIA's Pop Limit is Map.per_player_population_cap's slot 8, so a pre-1.44
file has no Pop Limit row for GAIA (`specs_for_player()`).

The selector always lists all eight players, whatever Number of Players
says (TASK-063). A player past the count is greyed, with a tooltip saying
so, but stays selectable and editable: lowering the count leaves its
settings on disk by design, and this selector is how to read or repair
them. The marks follow the count as edited, on every repopulate.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from AoE2ScenarioParser.helper.bytes_conversions import str_to_bytes
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QBrush, QPalette, QValidator
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from descape import ai_scripts, player_labels, scenario_compat
from descape.ai_scripts import AiChoice
from descape.map_options_panel import FitHost
from descape.player_fields import (
    CHECKBOX,
    COMBO,
    NUM_PLAYERS,
    PERSONALITY,
    PLAYER_COUNT_FIELD_ID,
    POV_X_FIELD,
    POV_Y_FIELD,
    TEXT,
    civilization_choices,
    current_value,
    defined_player_count,
    defined_player_ids,
    pov_bounds,
    shown_value,
    specs_for_player,
    starting_age_choices,
    starting_age_tooltip,
    unlisted_civ_shown,
    unlisted_civ_tooltip,
)
from descape.scenario_io import LoadedScenario
from descape.viewer_common import (
    FocusWheelComboBox,
    FontScaledWidth,
    _add_player_item,
    _fit_combo_width,
    _make_spinbox,
    _set_player_item,
)

# Number of Players' own editable range. 1 is refused rather than shown as a
# floor: every corpus file measured stores 2..8, and a one-player scenario
# is not something the in-game editor offers either. Widened downward only
# if a file somehow stores a smaller count, the same never-redraw-a-stored-
# value rule _out_of_range_label() follows.
_MIN_PLAYER_COUNT = 2

# tribe_name's own DataHeader.tribe_names slot is a fixed 256-byte "c256"
# buffer (player_fields.py). One byte of that is reserved for the NUL
# terminator bytes_to_fixed_chars()/encode_target() rely on to find the
# string's end on the next load, leaving 255 usable encoded bytes -- not
# characters, since str_to_bytes() (the same function encode_target() itself
# calls) is MAIN_CHARSET (utf-8), multi-byte for non-ASCII input.
_TRIBE_NAME_MAX_ENCODED_BYTES = 255


class _EncodedByteLengthValidator(QValidator):
    """Rejects a keystroke that would push the encoded byte length (not
    character count -- see _TRIBE_NAME_MAX_ENCODED_BYTES) past `max_bytes`.
    QLineEdit.setMaxLength() cannot express this: it counts QChars, which
    silently over- or under-shoots for multi-byte input."""

    def __init__(self, max_bytes: int, parent=None):
        super().__init__(parent)
        self._max_bytes = max_bytes

    def validate(self, text: str, pos: int):
        if len(str_to_bytes(text)) > self._max_bytes:
            return QValidator.Invalid, text, pos
        return QValidator.Acceptable, text, pos

# Fields that key their own combo choices off this file's resolved codec
# rather than a static spec.choices tuple -- see civilization_choices().
_DYNAMIC_CHOICE_FIELDS = frozenset({"civilization", "architecture"})

# The Personality combo's row for a stored value no scanned choice matches.
STORED_PERSONALITY = "stored"


@dataclass(frozen=True)
class PersonalityOptions:
    """What the window tells the panel about Personality. `custom_reason`
    non-empty disables every custom row with it as the tooltip;
    `unresolvable` disables single rows (key -> reason); `pending_keys`
    names the exact choice a pending edit holds, for same-named copies."""

    choices: tuple[AiChoice, ...] = ai_scripts.BUILTINS
    custom_reason: str = ""
    unresolvable: Mapping[str, str] = field(default_factory=dict)
    pending_keys: Mapping[int, str] = field(default_factory=dict)


def stored_personality_label(name: str, ai_type: int | None) -> str:
    """A stored value no choice matches: "Standard (unset)" for the empty
    name a new scenario carries, "(stored) <name>" otherwise."""
    if name == "" and ai_type == ai_scripts.AI_TYPE_STANDARD:
        return "Standard (unset)"
    return f"(stored) {name or '(empty)'}"


def personality_choice_label(choice: AiChoice) -> str:
    if choice.key == ai_scripts.KEY_STANDARD:
        return "Standard"
    if choice.key == ai_scripts.KEY_NONE:
        return "None"
    return choice.stored_name

# The four resource-mirrored fields plus Pop Limit: each has an f32 mirror
# (player_data_4), so the largest integer either stored copy can hold
# exactly is 2**24, well below the s32 range the spec itself declares.
# Narrowing the spinbox (not spec.minimum/maximum, which _is_representable()
# still uses -- see that function) makes the editable range match what a
# save can actually preserve. Safe against every corpus file measured: the
# real maximum anywhere is 99999, so no existing row's appearance changes.
_F32_EXACT_RANGE_FIELDS = frozenset({"food", "wood", "stone", "gold", "pop_limit"})
_F32_EXACT_RANGE = 16_777_216
_F32_EXACT_RANGE_TOOLTIP = (
    "Limited to {range}, the largest integer this field's "
    "f32 mirror can represent exactly. A larger value would desync the two "
    "stored copies."
)

# The group both Point of View specs declare -- matched by name because that
# string is what _build_groups() keys its QFormLayouts by, and GH #22's
# buttons ride inside that group rather than beside it.
_POV_GROUP = "Point of View"


class PlayersPanel(QWidget):
    """Per-player settings: a GAIA, P1..P8 selector (players past Number of
    Players greyed but selectable) plus one form (the Players mode's left
    page).

    Dumb by design, same as MapOptionsPanel/TriggerPanel: it reports "the
    user set field X for player N to raw value V" through the callback it
    is constructed with, and never touches an edit model itself.
    """

    # Measured against the widest row this panel actually builds (Tribe
    # name / Personality can run long) -- see tests/test_players_panel.py's
    # width check. Scales with the app font (FontScaledWidth, GH #142).
    MIN_USEFUL_WIDTH = FontScaledWidth(320)

    _NO_DOCUMENT = "No map open."
    _PLAYER_TYPE_REASON = (
        "Follows Personality: Custom for a .ai script, Standard or None. "
        "Change it by picking a Personality; the two are always written together."
    )
    _DISABLES_LABEL = "Disabled Objects…"
    _DISABLES_TOOLTIP = (
        "Which buildings, units and technologies each player cannot build or "
        "research. The in-game editor's Disable Objects control."
    )
    _DISABLES_CARRIER_GATE_REASON = (
        "Read-only for this file: its map-option block failed verification, "
        "which the disable lists' write path shares a model with."
    )
    _DISABLES_GATE_REASON = (
        "Read-only for this file: its Options disable lists failed verification, "
        "so rewriting that region would land at an offset that cannot be trusted."
    )
    # GH #185. Its finer refusals are the dialog's own preview line.
    _SWAP_LABEL = "Swap Players…"
    _SWAP_TOOLTIP = (
        "Exchange two players' slots: settings, Personality and disabled "
        "objects, and optionally their units, trigger references and diplomacy."
    )
    _SWAP_GATE_REASON = "Needs a scenario with at least two players, open in its own game's data."
    _SET_VIEW_LABEL = "Set View"
    _SET_VIEW_TOOLTIP = (
        "Set this player's starting camera to the tile at the centre of the "
        "map view. Both coordinates change together, as one undo step."
    )
    _CENTRE_VIEW_LABEL = "Set to Centre"
    _CENTRE_VIEW_TOOLTIP = (
        "Set this player's starting camera to the middle of the map ({x}, {y}). "
        "Both coordinates change together, as one undo step."
    )
    _GO_TO_VIEW_LABEL = "Go to View"
    _GO_TO_VIEW_TOOLTIP = (
        "Scroll the map to this player's starting camera. Disabled while the "
        "view is unset."
    )
    _RESET_VIEW_LABEL = "Reset View"
    _RESET_VIEW_TOOLTIP = (
        "Clear this player's starting camera back to unset (-1, -1), which is "
        "what every scenario with no view set stores."
    )
    _INACTIVE_PLAYER_NOTE = (
        " (past Number of players: not in play in this scenario; its settings "
        "stay in the file and can still be edited)"
    )
    _PLAYER_COUNT_LABEL = "Number of players"
    _PLAYER_COUNT_TOOLTIP = (
        "How many players this scenario defines. Lowering it deactivates the "
        "highest-numbered players; their other settings are left on disk "
        "untouched. Written to two places at once (each player's own active "
        "flag and the file header's count), which is why it can be read-only "
        "on a file whose other player settings are editable."
    )

    def __init__(
        self,
        on_player_field=None,
        on_player_count=None,
        on_disables_requested=None,
        on_set_view=None,
        on_go_to_view=None,
        on_reset_view=None,
        on_player_selected=None,
        on_centre_view=None,
        on_swap_requested=None,
    ):
        super().__init__()
        # No-op defaults so the panel stays constructible on its own, the
        # same contract MapOptionsPanel/TriggerPanel's callbacks have.
        self._on_player_field = on_player_field or (lambda *args: None)
        self._on_player_count = on_player_count or (lambda *args: None)
        self._on_disables_requested = on_disables_requested or (lambda *args: None)
        self._on_swap_requested = on_swap_requested or (lambda *args: None)
        # GH #22's four Point of View buttons (GH #157 added Set to Centre) and
        # the selection notice the camera markers' emphasis follows. All five
        # stay model-free: the panel reports the gesture and the player it was
        # made for, and the window does every read and write.
        self._on_set_view = on_set_view or (lambda *args: None)
        self._on_centre_view = on_centre_view or (lambda *args: None)
        self._on_go_to_view = on_go_to_view or (lambda *args: None)
        self._on_reset_view = on_reset_view or (lambda *args: None)
        self._on_player_selected = on_player_selected or (lambda *args: None)

        self._loaded: LoadedScenario | None = None
        self._specs = ()
        self._player_id = 1
        self._widgets: dict[str, QWidget] = {}
        # field_id -> the raw value the CURRENT player's widget is showing.
        # Not derivable from the widget once editing lands, for the same
        # reason MapOptionsPanel._values isn't: a byte-patch write leaves
        # the parsed retriever holding the ORIGINAL value.
        self._values: dict[str, int | str] = {}
        self._editable_fields: frozenset[str] = frozenset()
        self._read_only_reasons: dict[str, str] = {}
        # {field_id: {player_id: value}} for every player at once, so
        # switching the player combo can show pending edits for the newly
        # selected player without a round trip back to the window.
        self._pending_values: dict[str, dict[int, int | str]] = {}
        # Number of Players' currently-shown value -- the same "not
        # derivable from the file once an edit is pending" reasoning
        # _values has, for the one row that isn't per-player.
        self._player_count = _MIN_PLAYER_COUNT
        # Players 1..8 in play (as edited); the selector greys the rest (TASK-063).
        self._active_players: frozenset[int] = frozenset()
        self._personality = PersonalityOptions()
        self._populating = False
        # GH #130: pushed by refresh_player_labels(), read when the combo is built.
        self._player_labels = player_labels.DEFAULT_LABELS

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.status = QLabel(self._NO_DOCUMENT)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        # Above the player selector and outside every group box: this is
        # the one scenario-wide row on this panel, not a per-player
        # setting, so putting it inside the form would make it look like it
        # only applied to whichever player is selected.
        count_row = QHBoxLayout()
        count_row.setContentsMargins(0, 0, 0, 0)
        self.player_count_label = QLabel(self._PLAYER_COUNT_LABEL)
        count_row.addWidget(self.player_count_label)
        self.player_count_spin = _make_spinbox(
            _MIN_PLAYER_COUNT, False, minimum=_MIN_PLAYER_COUNT, maximum=NUM_PLAYERS
        )
        self.player_count_spin.valueChanged.connect(self._count_changed)
        count_row.addWidget(self.player_count_spin)
        count_row.addStretch(1)
        layout.addLayout(count_row)

        self.player_combo = FocusWheelComboBox()
        self.player_combo.setEnabled(False)
        self.player_combo.currentIndexChanged.connect(self._on_player_changed)
        layout.addWidget(self.player_combo)

        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        layout.addWidget(self.area, stretch=1)

        # Below the form, outside every group box: like Number of Players
        # above, this opens something scenario-wide (all eight players at
        # once), not a setting of whichever player is selected. It matches
        # where the in-game editor puts the control -- on the Players tab,
        # not in a menu -- and is duplicated as a menu action so it can be
        # keybound.
        self.disables_button = QPushButton(self._DISABLES_LABEL)
        self.disables_button.setEnabled(False)
        self.disables_button.clicked.connect(lambda *_: self._on_disables_requested())
        # GH #185, beside it: also scenario-wide, also a dialog (Map > Swap Players… too).
        self.swap_button = QPushButton(self._SWAP_LABEL)
        self.swap_button.clicked.connect(lambda *_: self._on_swap_requested())
        self.set_swap_enabled(False)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self.disables_button)
        buttons.addWidget(self.swap_button)
        self.scenario_buttons = QWidget()
        self.scenario_buttons.setLayout(buttons)
        layout.addWidget(self.scenario_buttons)

        self._rebuild_host()

    def _rebuild_host(self) -> None:
        """Replace the scroll area's contents with a fresh, empty host --
        wholesale rather than clearing rows in place, since which groups
        exist depends on which specs the file has (see
        MapOptionsPanel._rebuild_host, same reasoning)."""
        self.host = FitHost(self.area)
        self.host_layout = QVBoxLayout(self.host)
        self.host_layout.setContentsMargins(6, 6, 6, 6)
        self.area.setWidget(self.host)
        self._widgets = {}
        # Rebuilt with the form (they live inside the Point of View group),
        # so the old C++ objects go with the old host -- see _build_groups().
        self.set_view_button = None
        self.centre_view_button = None
        self.go_to_view_button = None
        self.reset_view_button = None

    # -- document state -------------------------------------------------

    def clear_document(self) -> None:
        self._populating = True
        try:
            self._loaded = None
            self._specs = ()
            self._player_id = 1
            self._values = {}
            self._editable_fields = frozenset()
            self._read_only_reasons = {}
            self._pending_values = {}
            self._player_count = _MIN_PLAYER_COUNT
            self._active_players = frozenset()
            self._personality = PersonalityOptions()
            self.player_count_spin.setEnabled(False)
            self._set_disables_enabled(False)
            self.set_swap_enabled(False)
            self.player_combo.blockSignals(True)
            self.player_combo.clear()
            self.player_combo.blockSignals(False)
            self.player_combo.setEnabled(False)
            self._rebuild_host()
            self.status.setText(self._NO_DOCUMENT)
            self.status.setToolTip("")
        finally:
            self._populating = False

    def show_scenario(
        self,
        loaded: LoadedScenario | None,
        editable_fields: Iterable[str] = (),
        read_only_reasons: Mapping[str, str] | None = None,
        pending_values: Mapping[str, Mapping[int, int | str]] | None = None,
        player_count: int | None = None,
        disables_editable: bool = False,
        disables_carrier_ok: bool = True,
        personality: PersonalityOptions | None = None,
        swap_editable: bool = False,
        active_players: Iterable[int] | None = None,
    ) -> None:
        """Populate from `loaded`. The single repopulate path -- both
        ViewerWindow._show_players() (mode entry, a new document) and
        ._repopulate_players() (after an edit, an undo, or a refused edit)
        call only this.

        The player selector is only rebuilt -- and the selection reset to
        P1 -- when `loaded` is a genuinely different document (identity,
        not equality: the same LoadedScenario is passed on every
        repopulate of one open file). Otherwise the selector and the
        player currently showing are left alone, so an edit on P5 does not
        silently jump the panel back to P1.

        `editable_fields` names the rows the window will accept edits for
        (bare field ids -- the write path's gate is document-wide, not
        per-player, so this set is the same regardless of which player is
        selected). `read_only_reasons` is why, per field id, for ordinary
        Tier-1 rows (including `tribe_name`, as of step 3d) a gate refused;
        Tier 2 and `player_type` get their own reasons unconditionally,
        resolved here rather than by the window (see the module docstring).

        `pending_values` is `{field_id: {player_id: value}}` for every
        player at once, not just the one currently shown -- switching the
        player combo has to be able to show a *different* player's pending
        edit without a round trip back to the window.

        `player_count` is Number of Players, which is scenario-wide and so
        rides neither of those two per-player maps: the window passes its
        pending value if there is one, and this falls back to what the file
        stores. Editable when `editable_fields` contains
        `player_fields.PLAYER_COUNT_FIELD_ID`, with its own gate reason
        from `read_only_reasons` under the same key -- it is gated
        separately from every per-player row (its header half needs an
        offset a scenario version 1.37 header walk cannot supply), so it
        can legitimately be the only read-only row on a file, or the only
        editable one.

        `disables_editable` is the Disabled Objects button's own gate --
        a sixth independent one (options_model.disables_write_supported),
        since that region is spliced rather than byte-patched and fails
        for its own reasons. A False here greys the button and explains
        why; it does not affect any row above it.
        `disables_carrier_ok` is which of its two gates refused, so the
        tooltip can name the right one -- the same carrier/own split
        `read_only_reasons` already carries for the per-player rows.

        `personality` is the Personality combo's choices and per-row
        refusals (GH #126); None means Standard and None only.

        `swap_editable` is the Swap Players… button's gate (GH #185), the
        window's _swap_editable(): not the Disabled Objects one, which would
        grey Swap out wherever the disables block fails to verify.

        `active_players` is which of P1..P8 are in play as edited (the
        window's _current_active_players(), so it follows a pending Number
        of Players); None means what the file stores. The selector keeps all
        eight either way, and greys the rest with a tooltip saying why, on
        every call rather than only on a new document (TASK-063): a player
        past the count is still selectable and editable, since its settings
        stay on disk and the selector is how to read or repair them.
        """
        if loaded is None:
            self.clear_document()
            return

        same_document = loaded is self._loaded
        self._loaded = loaded
        self._editable_fields = frozenset(editable_fields)
        self._read_only_reasons = dict(read_only_reasons or {})
        self._pending_values = {k: dict(v) for k, v in (pending_values or {}).items()}
        self._personality = personality or PersonalityOptions()
        self._populate_player_count(
            defined_player_count(loaded) if player_count is None else player_count
        )
        self._active_players = frozenset(defined_player_ids(loaded) if active_players is None else active_players)
        self._set_disables_enabled(disables_editable, disables_carrier_ok)
        self.set_swap_enabled(swap_editable)

        if not same_document:
            self._player_id = 1
            self.player_combo.blockSignals(True)
            self.player_combo.clear()
            # GAIA first, as in the Units owner combo; Player 1 stays the default.
            for player_id in range(NUM_PLAYERS + 1):
                _add_player_item(self.player_combo, player_id, self._player_labels, loaded.player_colors, player_id)
            self.player_combo.setCurrentIndex(self.player_combo.findData(1))
            self.player_combo.blockSignals(False)
            self.player_combo.setEnabled(True)
        self._mark_inactive_players()

        self._populate_current_player()

    def _mark_inactive_players(self) -> None:
        """Grey each selector row past Number of Players and say so in its
        tooltip; restore the plain label on the rest. Touches only the
        foreground and tooltip, so the selection and swatches stay put."""
        grey = QBrush(self.palette().color(QPalette.Disabled, QPalette.Text))
        for i in range(self.player_combo.count()):
            pid = self.player_combo.itemData(i)
            inactive = pid != 0 and pid not in self._active_players
            self.player_combo.setItemData(i, grey if inactive else None, Qt.ForegroundRole)
            tooltip = self._player_labels.full[pid]
            if inactive:
                tooltip += self._INACTIVE_PLAYER_NOTE
            self.player_combo.setItemData(i, tooltip, Qt.ToolTipRole)

    def changeEvent(self, event) -> None:
        # A theme switch changes the disabled-text grey baked into those rows, and repopulates nothing.
        if event.type() == QEvent.PaletteChange and hasattr(self, "player_combo"):
            self._mark_inactive_players()
        super().changeEvent(event)

    def _set_disables_enabled(self, editable: bool, carrier_ok: bool = True) -> None:
        """Enable the Disabled Objects button, or grey it out and say which
        of its two gates refused -- the same carrier/own split every
        per-player row here already makes, and for the same reason: "this
        file's map options failed" and "this file's disable lists failed" are
        different facts, and a tooltip that names the wrong one sends the
        reader to the wrong place."""
        self.disables_button.setEnabled(editable)
        if editable:
            reason = self._DISABLES_TOOLTIP
        elif carrier_ok:
            reason = self._DISABLES_GATE_REASON
        else:
            reason = self._DISABLES_CARRIER_GATE_REASON
        self.disables_button.setToolTip(reason)

    def set_swap_enabled(self, editable: bool) -> None:
        """The window re-gates the button here too, after edits that skip show_scenario() (a player count)."""
        self.swap_button.setEnabled(editable)
        self.swap_button.setToolTip(self._SWAP_TOOLTIP if editable else self._SWAP_GATE_REASON)

    def _populate_player_count(self, count: int) -> None:
        """Put Number of Players' spinbox in step with `count`, widening its
        range downward rather than clamping if a file stores fewer than
        _MIN_PLAYER_COUNT -- never redraw a stored value as something else,
        the same rule _out_of_range_label() states for per-player rows."""
        editable = PLAYER_COUNT_FIELD_ID in self._editable_fields
        # The stored count too: a repopulate after an edit must not narrow the floor out from under it.
        floor = min(_MIN_PLAYER_COUNT, count, defined_player_count(self._loaded))
        self._populating = True
        try:
            self._player_count = count
            self.player_count_spin.setRange(floor, NUM_PLAYERS)
            self.player_count_spin.setValue(count)
            self.player_count_spin.setEnabled(editable)
            self.player_count_spin.setToolTip(
                self._PLAYER_COUNT_TOOLTIP
                if editable
                else (self._read_only_reasons.get(PLAYER_COUNT_FIELD_ID, "")
                      or self._PLAYER_COUNT_TOOLTIP)
            )
        finally:
            self._populating = False

    def _count_changed(self, value: int) -> None:
        """Number of Players' own edit path -- the same two guards
        _changed() uses, and for the same reasons."""
        if self._populating or PLAYER_COUNT_FIELD_ID not in self._editable_fields:
            return
        if self._player_count == value:
            return
        self._player_count = value
        self._on_player_count(value)

    def select_player(self, player_id: int) -> bool:
        """Backs the player_select_0..8 shortcuts in Players mode (0 is
        GAIA). False with no scenario loaded or for an id the selector lacks."""
        index = self.player_combo.findData(player_id)
        if index < 0 or not self.player_combo.isEnabled():
            return False
        self.player_combo.setCurrentIndex(index)
        return True

    def _on_player_changed(self, index: int) -> None:
        if index < 0:
            return
        self._player_id = self.player_combo.itemData(index)
        self._populate_current_player()
        # After the repopulate, so anything the callback reads back off this
        # panel (current_view(), current_player_id()) already describes the
        # newly selected player. Covers select_player()'s number-key path
        # too, since that goes through the combo.
        self._on_player_selected(self._player_id)

    def _populate_current_player(self) -> None:
        self._populating = True
        try:
            self._rebuild_host()
            self._specs = specs_for_player(self._loaded, self._player_id)
            self._values = {
                spec.field_id: self._pending_values.get(spec.field_id, {}).get(
                    # shown_value(): a legacy starting age in DE's encoding, all else raw.
                    self._player_id, shown_value(self._loaded, spec, self._player_id)
                )
                for spec in self._specs
            }
            self._build_groups()
        finally:
            self._populating = False

        total = len(self._specs)
        # Counted per spec, not as `total - len(self._editable_fields)`:
        # that set also carries PLAYER_COUNT_FIELD_ID, which has no spec, so
        # subtracting its size reported "-1 read-only" on a file where every
        # row is editable.
        read_only = sum(1 for spec in self._specs if spec.field_id not in self._editable_fields)
        version = scenario_compat.display_version(self._loaded)
        who = "GAIA" if self._player_id == 0 else f"P{self._player_id}"
        summary = f"{total} setting{'' if total == 1 else 's'} for {who} — scenario {version}"
        if read_only == total and total:
            summary += ", all read-only"
        elif read_only:
            summary += f", {read_only} read-only"
        self.status.setText(summary + ".")
        self.status.setToolTip(
            "Settings this scenario version does not store are not listed. "
            "A setting the file stores as a value no editor could show "
            "truthfully is shown as stored instead. Hover it for details."
        )

    # -- building the form ------------------------------------------------

    def _build_groups(self) -> None:
        """One QGroupBox per spec group, in first-appearance order -- order
        comes from player_fields._SPECS rather than a second list here, same
        reasoning as MapOptionsPanel._build_groups()."""
        forms: dict[str, QFormLayout] = {}
        for spec in self._specs:
            form = forms.get(spec.group)
            if form is None:
                box = QGroupBox(spec.group)
                form = QFormLayout(box)
                form.setRowWrapPolicy(QFormLayout.WrapLongRows)
                form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
                forms[spec.group] = form
                self.host_layout.addWidget(box)
            value = self._values[spec.field_id]
            widget = self._build_widget(spec, value)
            self._widgets[spec.field_id] = widget
            # Three-way precedence, same as MapOptionsPanel: an out-of-range
            # label has already set its own explanatory tooltip, so only a
            # widget that hasn't gets a reason -- player_type resolves its
            # own unconditionally (a fact about the field, not the file);
            # everything else falls back to the window's per-file gate
            # reason, then the spec's own tooltip.
            if not widget.toolTip():
                if spec.field_id == "player_type":
                    reason = self._PLAYER_TYPE_REASON
                else:
                    reason = self._read_only_reasons.get(spec.field_id, "")
                    if not reason and spec.field_id == "starting_age":
                        reason = starting_age_tooltip(self._age_civ_value())
                    if not reason and spec.field_id in _DYNAMIC_CHOICE_FIELDS:
                        reason = unlisted_civ_tooltip(spec.field_id, value, civilization_choices(self._loaded))
                widget.setToolTip(reason or spec.tooltip)
            form.addRow(spec.label, widget)
        self._build_point_of_view_buttons(forms.get(_POV_GROUP))
        self.host_layout.addStretch(1)
        # TASK-122: scroll instead of squeezing the groups into the viewport.
        self.host.refit()

    def _build_point_of_view_buttons(self, form: QFormLayout | None) -> None:
        """GH #22's Set View / Set to Centre / Go to View / Reset View
        buttons, appended to the Point of View group when the file has one,
        so a scenario version that never stored the field gets no buttons
        along with no spinboxes.

        A 2x2 grid, the two that write a position over the other two: four
        in one row need more than MIN_USEFUL_WIDTH (GH #157).

        Rebuilt on every player switch with the rest of the form, which is
        what keeps the enabled states in step with the newly shown player
        without a second refresh path."""
        if form is None:
            return
        row = QWidget()
        row_layout = QGridLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        editable = POV_X_FIELD in self._editable_fields
        self.set_view_button = QPushButton(self._SET_VIEW_LABEL)
        self.set_view_button.setToolTip(
            self._SET_VIEW_TOOLTIP if editable else self._read_only_reasons.get(POV_X_FIELD, "")
        )
        self.set_view_button.setEnabled(editable)
        self.set_view_button.clicked.connect(lambda *_: self._on_set_view(self._player_id))
        self.centre_view_button = QPushButton(self._CENTRE_VIEW_LABEL)
        map_manager = self._loaded.map_manager
        centre_tooltip = self._CENTRE_VIEW_TOOLTIP.format(
            x=map_manager.map_width // 2, y=map_manager.map_height // 2
        )
        self.centre_view_button.setToolTip(
            centre_tooltip if editable else self._read_only_reasons.get(POV_X_FIELD, "")
        )
        self.centre_view_button.setEnabled(editable)
        self.centre_view_button.clicked.connect(lambda *_: self._on_centre_view(self._player_id))
        self.go_to_view_button = QPushButton(self._GO_TO_VIEW_LABEL)
        self.go_to_view_button.setToolTip(self._GO_TO_VIEW_TOOLTIP)
        # Read-only files still navigate: Go to View changes nothing on disk.
        self.go_to_view_button.setEnabled(self.current_view() is not None)
        self.go_to_view_button.clicked.connect(lambda *_: self._on_go_to_view(self._player_id))
        self.reset_view_button = QPushButton(self._RESET_VIEW_LABEL)
        self.reset_view_button.setToolTip(
            self._RESET_VIEW_TOOLTIP if editable else self._read_only_reasons.get(POV_X_FIELD, "")
        )
        self.reset_view_button.setEnabled(editable)
        self.reset_view_button.clicked.connect(lambda *_: self._on_reset_view(self._player_id))
        row_layout.addWidget(self.set_view_button, 0, 0)
        row_layout.addWidget(self.centre_view_button, 0, 1)
        row_layout.addWidget(self.go_to_view_button, 1, 0)
        row_layout.addWidget(self.reset_view_button, 1, 1)
        form.addRow(row)

    def current_view(self) -> tuple[int, int] | None:
        """The selected player's Point of View as currently shown, or None
        when it is unset (-1 on either axis) or the file has no such field.
        What Go to View's enabled state is read from."""
        x = self._values.get(POV_X_FIELD)
        y = self._values.get(POV_Y_FIELD)
        if not isinstance(x, int) or not isinstance(y, int):
            return None
        if x < 0 or y < 0:
            return None
        return x, y

    def current_player_id(self) -> int:
        """Which player the form is showing. The camera markers' emphasis
        reads this rather than tracking a copy in the window, which would go
        stale on the load path: show_scenario() resets to P1 with the combo's
        signals blocked, so no selection callback fires there."""
        return self._player_id

    def _build_widget(self, spec, value: int | str) -> QWidget:
        if not self._is_representable(spec, value):
            return self._out_of_range_label(spec, value)
        editable = spec.field_id in self._editable_fields

        if spec.kind == PERSONALITY:
            return self._build_personality_combo(spec, str(value), editable)

        if spec.kind == TEXT:
            if editable:
                # tribe_name, the only TEXT spec.
                widget = QLineEdit(str(value))
                widget.setValidator(_EncodedByteLengthValidator(_TRIBE_NAME_MAX_ENCODED_BYTES, widget))
                # editingFinished, not textChanged, so one undo record per
                # edit rather than one per keystroke.
                widget.editingFinished.connect(lambda s=spec, w=widget: self._text_changed(s, w))
                return widget
            label = QLabel(str(value))
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            return label

        if spec.kind == CHECKBOX:
            widget = QCheckBox()
            widget.setChecked(bool(value))
            widget.setEnabled(editable)
            widget.toggled.connect(lambda checked, s=spec: self._changed(s, int(checked)))
            return widget

        if spec.kind == COMBO:
            widget = FocusWheelComboBox()
            _fit_combo_width(widget)
            if spec.field_id in _DYNAMIC_CHOICE_FIELDS:
                choices = civilization_choices(self._loaded)
            elif spec.field_id == "starting_age":
                choices = starting_age_choices(self._age_civ_value())
            else:
                choices = spec.choices
            for choice, choice_label in choices:
                widget.addItem(choice_label, choice)
            # GH #263: a civ a data mod lacks shows what the game's editor shows; nothing is written until picked.
            shown = unlisted_civ_shown(spec.field_id, value, choices) if spec.field_id in _DYNAMIC_CHOICE_FIELDS else None
            if shown is None and widget.findData(value) < 0:
                # Same rule as MapOptionsPanel/TriggerPanel: an out-of-enum
                # value is kept as its own row rather than snapped to the
                # nearest legal one.
                widget.addItem(f"unknown ({value})", value)
            widget.setCurrentIndex(max(widget.findData(value if shown is None else shown), 0))
            widget.setEnabled(editable)
            widget.currentIndexChanged.connect(
                lambda _, s=spec, w=widget: self._changed(s, w.currentData())
            )
            if shown is not None:
                # Picking the shown choice changes no index, so only activated reports it.
                widget.activated.connect(lambda _, s=spec, w=widget: self._changed(s, w.currentData()))
            return widget

        # SPINBOX -- value is guaranteed int here, never str (current_value()
        # only returns a str for a TEXT-kind spec).
        minimum, maximum = spec.minimum, spec.maximum
        # GAIA's copies have no f32 mirror, so its rows keep the spec's own range.
        f32_bounded = spec.field_id in _F32_EXACT_RANGE_FIELDS and self._player_id != 0
        if f32_bounded:
            # Widened rather than clamped if `value` itself somehow falls
            # outside ±_F32_EXACT_RANGE (no corpus file's does): a spinbox
            # range narrower than the value it is about to show would
            # silently redraw it as something else, the exact thing
            # AGENTS.md's pass-it-through-verbatim rules exist to prevent.
            # Never below the spec's own floor: Pop Limit's is 0 (TASK-293).
            floor = max(-_F32_EXACT_RANGE, spec.minimum)
            minimum = min(floor, value)
            maximum = max(_F32_EXACT_RANGE, value)
        pov_last_tile = None
        if spec.field_id in (POV_X_FIELD, POV_Y_FIELD):
            # GH #117: the map's range, widened (same rule as above) over an
            # off-map stored value, so it shows as stored and stays editable.
            map_manager = self._loaded.map_manager
            lo, pov_last_tile = pov_bounds(spec.field_id, map_manager.map_width, map_manager.map_height)
            minimum, maximum = min(lo, value), max(pov_last_tile, value)
        widget = _make_spinbox(value, editable, minimum=minimum, maximum=maximum)
        # Range notes only when editable: a read-only row's tooltip is its
        # gate reason, which the note would otherwise displace (_build_groups()).
        if editable and f32_bounded:
            span = f"±{_F32_EXACT_RANGE:,}" if floor < 0 else f"{floor:,} to {_F32_EXACT_RANGE:,}"
            widget.setToolTip(_F32_EXACT_RANGE_TOOLTIP.format(range=span))
        if editable and pov_last_tile is not None:
            widget.setToolTip(f"0 to {pov_last_tile}, or -1 for unset")
        widget.valueChanged.connect(lambda new, s=spec: self._changed(s, new))
        return widget

    def _original_personality(self) -> tuple[str, int | None]:
        """The file's own (name, ai_type) for the current player, pending edits aside."""
        specs = {s.field_id: s for s in self._specs}
        name = current_value(self._loaded, specs["personality"], self._player_id)
        type_spec = specs.get("player_type")
        ai_type = None if type_spec is None else current_value(self._loaded, type_spec, self._player_id)
        return str(name), ai_type

    def _personality_rows(self, name: str) -> tuple[list[tuple[str, str, str, str]], str]:
        """(label, key, disabled reason, tooltip) per combo row, and the key of
        the row the current player shows. The file's own value, when it matches
        no choice (exact name bytes and ai_type), gets a first row that
        stays offered after a switch, so picking it restores those bytes.
        A custom row's tooltip names the folder it came from (GH #126), after
        its disabled reason if it has one."""
        ai_type = self._values.get("player_type")
        options = self._personality
        original_name, original_type = self._original_personality()
        rows: list[tuple[str, str, str, str]] = []
        if not any(ai_scripts.matches_stored(c, original_name, original_type) for c in options.choices):
            label = stored_personality_label(original_name, original_type)
            rows.append((label, STORED_PERSONALITY, "", ""))
        pending_key = options.pending_keys.get(self._player_id)
        matched = [c.key for c in options.choices if ai_scripts.matches_stored(c, name, ai_type)]
        if pending_key in matched:
            current = pending_key
        elif matched:
            current = matched[0]
        else:
            current = STORED_PERSONALITY
        name_counts = Counter(c.stored_name for c in options.choices)
        for choice in options.choices:
            label = personality_choice_label(choice)
            if name_counts[choice.stored_name] > 1:
                label = f"{label} ({choice.source})"
            reason = options.custom_reason if choice.is_custom and options.custom_reason else ""
            reason = reason or options.unresolvable.get(choice.key, "")
            tooltip = reason
            if choice.is_custom and choice.marker is not None:
                source = f"From {choice.source}: {choice.marker}"
                tooltip = f"{reason}\n{source}" if reason else source
            rows.append((label, choice.key, reason, tooltip))
        return rows, current

    def _build_personality_combo(self, spec, name: str, editable: bool) -> QComboBox:
        widget = FocusWheelComboBox()
        _fit_combo_width(widget)
        rows, current = self._personality_rows(name)
        for i, (label, key, reason, tooltip) in enumerate(rows):
            widget.addItem(label, key)
            if reason:
                widget.model().item(i).setEnabled(False)
            if tooltip:
                widget.setItemData(i, tooltip, Qt.ToolTipRole)
        widget.setCurrentIndex(max(widget.findData(current), 0))
        # Only when editable: a read-only row's tooltip is its gate reason (_build_groups()).
        if editable and current == STORED_PERSONALITY:
            if name == "" and self._values.get("player_type") == ai_scripts.AI_TYPE_STANDARD:
                widget.setToolTip(
                    "No personality stored, as in a new scenario (it plays as Standard). "
                    "Kept as is until you pick one."
                )
            else:
                widget.setToolTip(
                    f"Stored as {name!r}, which matches no AI found in the game, profile or "
                    "mod folders. Kept as stored; pick another to replace it."
                )
        widget.setEnabled(editable)
        widget.currentIndexChanged.connect(lambda _, s=spec, w=widget: self._personality_changed(s, w))
        return widget

    def _personality_changed(self, spec, widget: QComboBox) -> None:
        """Report the chosen key; the window repopulates, since the AI type
        row follows it. Same guards as _changed()."""
        if self._populating or spec.field_id not in self._editable_fields:
            return
        self._on_player_field(spec, self._player_id, widget.currentData())

    def shown_personality(self) -> str | None:
        """The current player's Personality combo key, for the window and tests."""
        widget = self._widgets.get("personality")
        return widget.currentData() if isinstance(widget, QComboBox) else None

    @staticmethod
    def _is_representable(spec, value: int | str) -> bool:
        """Whether this row's normal editor can show `value` truthfully --
        widened for int | str (TEXT specs may hold either), same rule
        MapOptionsPanel's own version follows for its int-only specs.

        TEXT is always representable (a label shows any int or str
        verbatim), which is what makes the Tier-2 civ type switch -- the
        same field storing an int below scenario version 1.56 and a str
        from it on -- a non-issue here despite being exactly the kind of
        version-dependent type surprise that would need special-casing for
        a CHECKBOX or SPINBOX row.
        """
        if spec.kind in (TEXT, PERSONALITY):
            return True
        if spec.kind == CHECKBOX:
            return isinstance(value, int) and value in (0, 1)
        if spec.kind == COMBO:
            return True
        return isinstance(value, int) and spec.minimum <= value <= spec.maximum

    @staticmethod
    def _out_of_range_label(spec, value: int | str) -> QLabel:
        """A stored value this row's editor could not show truthfully,
        shown as stored instead -- same rule AGENTS.md states for GAIA
        rotation and MapOptionsPanel follows for its own out-of-range rows:
        never redraw a value the user did not touch as something else."""
        expected = "0 or 1" if spec.kind == CHECKBOX else f"{spec.minimum} to {spec.maximum}"
        label = QLabel(str(value))
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setToolTip(
            f"Stored as {value}, outside this setting's editable range "
            f"({expected}). Shown as stored and kept verbatim rather than "
            f"forced into range."
        )
        return label

    # -- reporting an edit -------------------------------------------------

    def _changed(self, spec, value: int | str) -> None:
        """The one place a widget signal becomes a reported edit -- same two
        guards as MapOptionsPanel._changed(), and for the same reasons its
        docstring gives: `_populating` covers a programmatic populate, and
        the equality check stops tabbing through the form from recording a
        phantom undo step per field.

        Also updates `_pending_values` for the current player, not just
        `_values` for the currently-shown widget: the window's own callback
        does not repopulate this panel on a successful edit (only on a
        refused one, or an undo/redo), so without this, switching to
        another player and back would show the file's original value until
        some unrelated event happened to trigger a repopulate.
        """
        if self._populating or spec.field_id not in self._editable_fields:
            return
        if self._values.get(spec.field_id) == value:
            return
        self._values[spec.field_id] = value
        self._pending_values.setdefault(spec.field_id, {})[self._player_id] = value
        if spec.field_id == "civilization":
            self._relabel_starting_age()
        self._on_player_field(spec, self._player_id, value)

    def _age_civ_value(self) -> int | str | None:
        """The shown player's civilization for its age names, pending value first
        (GH #263). None for GAIA, so its row shows the era most of the mod's civs
        share, like the players', whatever era the mod's list gives GAIA itself."""
        return None if self._player_id == 0 else self._values.get("civilization")

    def _relabel_starting_age(self) -> None:
        """A civ edit moves a data mod's age names: relabelled in place, values and selection kept."""
        widget = self._widgets.get("starting_age")
        if widget is None:
            return
        civ_value = self._age_civ_value()
        labels = dict(starting_age_choices(civ_value))
        self._populating = True
        try:
            for i in range(widget.count()):
                if widget.itemData(i) in labels:
                    widget.setItemText(i, labels[widget.itemData(i)])
        finally:
            self._populating = False
        widget.setToolTip(self._read_only_reasons.get("starting_age", "") or starting_age_tooltip(civ_value))

    def _text_changed(self, spec, widget: QLineEdit) -> None:
        """QLineEdit.editingFinished carries no value -- read it back off
        the widget and report it the same way every other kind does."""
        self._changed(spec, widget.text())

    # -- read access, for the window and for tests -------------------------

    def widget_for(self, field_id: str) -> QWidget | None:
        return self._widgets.get(field_id)

    def current_values(self) -> dict[str, int | str]:
        """Value per field_id, as currently shown for the selected player:
        raw, except a measured legacy file's starting age, DE-encoded
        (player_fields.shown_value()). Number of Players is deliberately absent -- it is
        scenario-wide, not one of this player's settings; see
        current_player_count()."""
        return dict(self._values)

    def current_player_count(self) -> int:
        """Number of Players as currently shown."""
        return self._player_count

    def refresh_player_labels(self, labels, colors) -> None:
        """Relabel and re-icon the GAIA, P1..P8 combo (GH #130), after a tribe
        name or colour edit.

        Its own path rather than a show_scenario() round trip: the combo is
        built under `if not same_document`, which is False on every edit, so
        a repopulate alone never relabels it. Each row's pid is its itemData,
        relabelled in place with no clear() or setCurrentIndex(), which keeps
        that guard's selection-preservation intent.
        """
        self._player_labels = labels
        for i in range(self.player_combo.count()):
            _set_player_item(self.player_combo, i, self.player_combo.itemData(i), labels, colors)
        self._mark_inactive_players()  # _set_player_item() reset each tooltip
