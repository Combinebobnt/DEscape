"""A one-line QLabel that elides to whatever width its layout gives it."""

from __future__ import annotations

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QPainter
from PyQt5.QtWidgets import QLabel


class ElidedLabel(QLabel):
    """One line, elided to whatever width the layout gives it. text() stays
    the full string and the minimum width is zero, so a long text can never
    raise its pane's minimum. Not mouse-selectable: custom painting breaks
    the selection drawing."""

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        rect = self.contentsRect()
        painter.drawText(rect, int(self.alignment()), self.fontMetrics().elidedText(self.text(), Qt.ElideRight, rect.width()))
