"""The status bar's startup notice when no AoE2:DE install path is set (TASK-778).

Non-modal and once per session: it shows from launch while no install is set,
and once dismissed or once an install is set it stays hidden until the next
launch, even if the install is cleared again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QSizePolicy

from descape import asset_source
from descape.settings_game_tab import GAME_TAB, NO_INSTALL_STATUS

if TYPE_CHECKING:
    from descape.viewer import ViewerWindow


def build(window: ViewerWindow) -> QLabel:
    """The notice label, shown only when no install path is set at launch."""
    # Links first: a narrow status bar cuts the label from the right.
    label = QLabel(
        f'<a href="settings">Set the AoE2DE install path…</a> &nbsp; <a href="dismiss">Dismiss</a> &nbsp; {NO_INSTALL_STATUS}'
    )
    label.setObjectName("install_notice")
    label.setTextFormat(Qt.RichText)
    label.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
    # Only the room the permanent labels leave: it never squeezes Mode, Tool or Zoom.
    label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    label.setToolTip("Edit > Settings…, Game tab, sets the AoE2DE install path.")
    label.linkActivated.connect(lambda href: _on_link(window, label, href))
    label.setVisible(asset_source.get_de_install_path() is None)
    return label


def _on_link(window: ViewerWindow, label: QLabel, href: str) -> None:
    if href == "dismiss":
        label.hide()
        return
    window._show_settings(tab=GAME_TAB)


def refresh(label: QLabel) -> None:
    """Hides the notice once an install path is set; never shows it again."""
    if asset_source.get_de_install_path() is not None:
        label.hide()
