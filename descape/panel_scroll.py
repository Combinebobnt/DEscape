"""The editor panel dock's scroll wrapper (TASK-750).

The dock used to hold the page stack directly, so its minimum height was the
tallest page's (the trigger panel's, about 390 px). In Triggers mode the left
column also holds Trigger Details, and a window too short for both minimums
(1024x600 on a small screen) made Qt's dock layout overlap the two docks: the
trigger panel's entry buttons drew over the Trigger Details title bar. Inside
this wrapper the panel scrolls instead, while its widths stay the stack's own,
so the drag floor and the default column width do not change. While it
scrolls, the floor grows by the scroll bar's width, and a column that floor
widened keeps that width once the bar hides.

The stack is sized here, not by `setWidgetResizable(True)`: that one takes a
height-for-width page's full height, and `QStackedLayout` answers that with the
tallest page's (the Units panel's ~800 px), so the panel would scroll at any
window height. Here the stack fills the viewport and scrolls only below the
current page's minimum height.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QSize, Qt
from PyQt5.QtWidgets import QFrame, QScrollArea, QStackedWidget, QStyle, QVBoxLayout, QWidget


class PanelScrollArea(QScrollArea):
    """Scrolls `stack` vertically only; its width hints are the stack's, plus the bar while it scrolls."""

    def __init__(self, stack: QStackedWidget) -> None:
        super().__init__()
        self.setObjectName("panel_scroll")
        # A click on a NoFocus button would otherwise focus this, taking the map's arrow-key nudge.
        self.setFocusPolicy(Qt.NoFocus)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidget(stack)
        stack.currentChanged.connect(lambda _index: self._fit_stack())
        # A shown bar takes width from the stack, so the minimum width is re-read as it shows and hides.
        self.verticalScrollBar().installEventFilter(self)

    def refit(self) -> None:
        """Drops the cached size hints here and in with_footer()'s box, so a resizeDocks() right after sees them."""
        self.updateGeometry()
        if self.parentWidget() is not None:
            self.parentWidget().updateGeometry()

    def _extra_width(self) -> int:
        # From the geometry, not the bar's visibility: that lags on the first show and would widen
        # the default column for good, since a dock keeps a width its minimum once forced.
        scrolls = self.isVisible() and self.viewport().height() < self._page_min_height()
        return 2 * self.frameWidth() + (self.verticalScrollBar().sizeHint().width() if scrolls else 0)

    def _min_width(self) -> int:
        # Qt's own rule (qSmartMinSize): an explicit minimum wins over the hint, so the mode floors
        # set by _apply_left_pane_floor() can sit under the widest page's hint.
        stack = self.widget()
        return stack.minimumWidth() or stack.minimumSizeHint().width()

    def _page_min_height(self) -> int:
        page = self.widget().currentWidget() or self.widget()
        return page.minimumHeight() or page.minimumSizeHint().height()

    def _fit_stack(self) -> None:
        viewport = self.viewport()
        self.widget().resize(max(viewport.width(), self._min_width()), max(viewport.height(), self._page_min_height()))

    def minimumSizeHint(self) -> QSize:
        return QSize(self._min_width() + self._extra_width(), super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:
        # QScrollArea caps its hint at 36x24 lines; the dock sized itself by the stack's before.
        stack = self.widget().sizeHint()
        return QSize(max(stack.width() + self._extra_width(), self.minimumSizeHint().width()), stack.height())

    def resizeEvent(self, event) -> None:  # Qt override; the viewport's resizes arrive here too
        super().resizeEvent(event)
        self._fit_stack()

    def viewportEvent(self, event) -> bool:  # Qt override
        # The stack's own geometry changes (setMinimumWidth on a mode switch) stop at the viewport.
        if event.type() == QEvent.LayoutRequest:
            self.refit()
            self._fit_stack()
        return super().viewportEvent(event)

    def eventFilter(self, watched, event) -> bool:  # Qt override
        if watched is self.verticalScrollBar() and event.type() in (QEvent.Show, QEvent.Hide):
            self.refit()
        return super().eventFilter(watched, event)


def with_footer(scroll: PanelScrollArea, footer: QWidget) -> QWidget:
    """The dock's widget: `scroll` over a fixed `footer` row (TASK-824, the hover readout), which never scrolls."""
    box = QWidget()
    box.setObjectName("panel_box")
    layout = QVBoxLayout(box)
    margin = box.style().pixelMetric(QStyle.PM_LayoutLeftMargin)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    footer.setContentsMargins(margin, 2, margin, 2)
    layout.addWidget(scroll, stretch=1)
    layout.addWidget(footer)
    return box
