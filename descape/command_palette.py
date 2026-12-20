"""Help > Find Command: a popup that finds any command by name and runs it.

Ported from daubED's Find Command (the same author's image editor).

**A view of the window's own actions, not a surface with controls of its
own.** Each row is a `command_search.Entry` the window built from a real
`QAction` (`viewer_palette.py`), and running one calls that action's
`trigger()`, the path a menu click takes, so the macro recorder and every
handler's own refusals behave exactly as they do from the menu.

**Greyed rows stay listed, with their reason** (`command_refusal.py`). Enter
on one runs nothing: the popup stays open and the footer shows why.

**Opening, typing and closing run nothing.** The palette commits no field
itself, and a multi-line box keeps its typed text live; a single-line field or
spin box commits on the popup's focus-out exactly as it does when a menu-bar
menu opens. Esc, a click outside or a run hands focus back to the widget that
held it, in its own window when that is a floating dock. The click that
closes the popup is not replayed onto the map (`WA_NoMouseReplay`), where with
Draw active it would paint.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
)

from descape import command_search

#: Rows shown before the list scrolls.
MAX_VISIBLE_ROWS = 12
#: The popup's width when the window has room for it.
POPUP_WIDTH = 600
MIN_WIDTH = 200
GONE_REASON = "That command is no longer available."
FOOTER_HINT = "Enter runs  ·  Up/Down moves  ·  Esc closes"
#: How long a refusal stays in the footer after Enter on a greyed row.
REASON_FLASH_MS = 2500
_ENTRY_ROLE = Qt.UserRole
_NOTE_ROLE = Qt.UserRole + 1
_PAD = 6


def _blend(top: QColor, under: QColor, amount: float) -> QColor:
    """`amount` of `top` over `under`."""
    return QColor(
        round(top.red() * amount + under.red() * (1 - amount)),
        round(top.green() * amount + under.green() * (1 - amount)),
        round(top.blue() * amount + under.blue() * (1 - amount)),
    )


class _RowDelegate(QStyledItemDelegate):
    """Two lines per row: the label (matched characters bold) with its path
    and key at the right, then the reason, the matched keyword, or nothing."""

    def __init__(self, palette_popup) -> None:
        super().__init__(palette_popup)
        self._popup = palette_popup

    def sizeHint(self, option, index) -> QSize:
        height = option.fontMetrics.height()
        return QSize(option.rect.width(), 2 * height + 2 * _PAD)

    def paint(self, painter, option, index) -> None:
        entry: command_search.Entry = index.data(_ENTRY_ROLE)
        note: str = index.data(_NOTE_ROLE) or ""
        palette = option.palette
        selected = bool(option.state & QStyle.State_Selected)
        painter.save()
        if selected:
            painter.fillRect(option.rect, palette.color(QPalette.Highlight))
        group = QPalette.Active if entry.enabled else QPalette.Disabled
        role = QPalette.HighlightedText if selected else QPalette.Text
        main = palette.color(group, role)
        quiet = palette.color(QPalette.Disabled, role)
        if selected and not entry.enabled:
            # Most themes' disabled highlighted text is plain white, which would make a greyed first row look runnable.
            main = _blend(palette.color(QPalette.HighlightedText), palette.color(QPalette.Highlight), 0.55)
            quiet = main
        painter.setFont(option.font)
        metrics = painter.fontMetrics()
        line = metrics.height()
        rect = option.rect.adjusted(_PAD, _PAD, -_PAD, -_PAD)
        tick_width = metrics.horizontalAdvance("✓ ")
        top = QRect(rect.left() + tick_width, rect.top(), rect.width() - tick_width, line)

        right = "    ".join(part for part in (entry.path, ", ".join(entry.keys)) if part)
        # A pixel of slack: an exact fit can still elide on rounding.
        right_width = min(metrics.horizontalAdvance(right) + 2, top.width() // 2)
        painter.setPen(quiet)
        painter.drawText(
            QRect(top.right() - right_width, top.top(), right_width, line),
            Qt.AlignRight | Qt.AlignVCenter,
            metrics.elidedText(right, Qt.ElideLeft, right_width),
        )
        painter.setPen(main)
        if entry.checked:
            painter.drawText(QRect(rect.left(), rect.top(), tick_width, line), Qt.AlignVCenter, "✓")
        self._paint_label(painter, option.font, top, right_width, entry.label)
        if note:
            painter.setPen(quiet if entry.enabled else main)
            second = QRect(top.left(), top.top() + line, top.width(), line)
            painter.drawText(second, Qt.AlignVCenter, metrics.elidedText(note, Qt.ElideRight, second.width()))
        painter.restore()

    def _paint_label(self, painter, font, rect: QRect, right_width: int, label: str) -> None:
        bold = QFont(font)
        bold.setBold(True)
        spans = command_search.match_spans(self._popup.query(), label)
        pieces, cursor = [], 0
        for start, end in spans:
            pieces.append((label[cursor:start], False))
            pieces.append((label[start:end], True))
            cursor = end
        pieces.append((label[cursor:], False))
        x = rect.left()
        limit = rect.right() - right_width - _PAD
        for text, is_bold in pieces:
            if not text:
                continue
            painter.setFont(bold if is_bold else font)
            width = painter.fontMetrics().horizontalAdvance(text)
            shown = text
            if x + width > limit:
                shown = painter.fontMetrics().elidedText(text, Qt.ElideRight, max(0, limit - x))
                width = limit - x
            painter.drawText(QRect(x, rect.top(), max(0, width), rect.height()), Qt.AlignVCenter, shown)
            x += width
            if x >= limit:
                break
        painter.setFont(font)


_MOUSE_PRESSES = (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease)


class _SwallowDoubleClick(QObject):
    """Eats the second press of a double-click on a row: the popup is gone by
    then, so it would land on the map (with Draw active, a painted tile).
    Removes itself after the double-click interval."""

    _live = None

    @classmethod
    def install(cls) -> None:
        app = QApplication.instance()
        if app is None or cls._live is not None:
            return
        cls._live = cls(app)
        app.installEventFilter(cls._live)
        QTimer.singleShot(app.doubleClickInterval(), cls._remove)

    @classmethod
    def _remove(cls) -> None:
        live, cls._live = cls._live, None
        if live is not None:
            QApplication.instance().removeEventFilter(live)
            live.deleteLater()

    def eventFilter(self, watched, event) -> bool:
        return event.type() in _MOUSE_PRESSES


class CommandPalette(QFrame):
    """The popup. `window` supplies `palette_entries()`,
    `recent_palette_commands()`, `run_palette_command(id)` and
    `restore_palette_focus(widget)`."""

    def __init__(self, window) -> None:
        super().__init__(window, Qt.Popup)
        self.setObjectName("commandPalette")
        self.setFrameShape(QFrame.StyledPanel)
        self.setAttribute(Qt.WA_NoMouseReplay)
        self._window = window
        self._entries: list[command_search.Entry] = []
        self._recent: list[str] = []
        self._return_focus = None
        self._anchor = None
        self.edit = QLineEdit(self)
        self.edit.setObjectName("commandPaletteQuery")
        self.edit.setPlaceholderText("Type a command name")
        self.edit.setClearButtonEnabled(True)
        self.list = QListWidget(self)
        self.list.setObjectName("commandPaletteList")
        self.list.setItemDelegate(_RowDelegate(self))
        self.list.setUniformItemSizes(True)
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Clicks only: on a single-click-activation desktop one release also emits itemActivated, a second run.
        self.list.itemClicked.connect(lambda _item: self.run_selected(clicked=True))
        self.footer = QLabel(FOOTER_HINT, self)
        self.footer.setObjectName("commandPaletteFooter")
        self.footer.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(_PAD, _PAD, _PAD, _PAD)
        layout.setSpacing(_PAD)
        layout.addWidget(self.edit)
        layout.addWidget(self.list)
        layout.addWidget(self.footer)
        self.edit.textChanged.connect(self._refilter)
        self.edit.installEventFilter(self)
        self._flash = QTimer(self)
        self._flash.setSingleShot(True)
        self._flash.timeout.connect(self._restore_footer)

    def query(self) -> str:
        return self.edit.text()

    def visible_entries(self) -> list[command_search.Entry]:
        return [self.list.item(row).data(_ENTRY_ROLE) for row in range(self.list.count())]

    def selected_entry(self) -> command_search.Entry | None:
        item = self.list.currentItem()
        return None if item is None else item.data(_ENTRY_ROLE)

    def open(self, return_focus, host) -> None:
        """Rebuilds the rows and shows over `host` (the main window or a
        floating dock), query cleared. The rows are built before the popup
        takes focus, so they see the state the focused widget gives them."""
        self._return_focus = return_focus
        self._entries = self._window.palette_entries()
        self._recent = self._window.recent_palette_commands()
        self._restore_footer()
        self.edit.blockSignals(True)
        self.edit.clear()
        self.edit.blockSignals(False)
        self._refilter()
        self._place(host)
        self.show()
        self.raise_()
        self.activateWindow()
        self.edit.setFocus(Qt.PopupFocusReason)

    def _fit_height(self) -> None:
        """As many rows tall as there are, up to `MAX_VISIBLE_ROWS`."""
        row = self.list.sizeHintForRow(0) if self.list.count() else 0
        if row <= 0:
            row = 2 * self.fontMetrics().height() + 2 * _PAD
        rows = max(1, min(MAX_VISIBLE_ROWS, self.list.count()))
        frame = 2 * self.list.frameWidth()
        self.list.setFixedHeight(rows * row + frame)
        self.adjustSize()
        if self._anchor is None:
            return
        # A short floating dock cannot hold the popup: keep it on its screen instead, fewer rows if need be.
        area = self._screen_area()
        spare = self.height() - area.height()
        if spare > 0:
            rows = max(1, rows - (spare + row - 1) // row)
            self.list.setFixedHeight(rows * row + frame)
            self.adjustSize()
        x = min(max(self._anchor.x(), area.left()), area.right() + 1 - self.width())
        y = min(max(self._anchor.y(), area.top()), area.bottom() + 1 - self.height())
        self.move(x, max(y, area.top()))

    def _screen_area(self) -> QRect:
        screen = QApplication.screenAt(self._anchor) or QApplication.primaryScreen()
        return screen.availableGeometry()

    def _place(self, host) -> None:
        width = max(MIN_WIDTH, min(POPUP_WIDTH, host.width() - 4 * _PAD))
        self.setFixedWidth(width)
        origin = host.mapToGlobal(host.rect().topLeft())
        top = origin.y() + 2
        if host is self._window:
            bar = host.menuBar()
            top = bar.mapToGlobal(bar.rect().bottomLeft()).y() + 2
        self._anchor = QPoint(origin.x() + (host.width() - width) // 2, top)
        self._fit_height()

    def _refilter(self) -> None:
        query = self.query()
        ranked = command_search.rank(query, self._entries, self._recent)
        self.list.clear()
        for entry in ranked:
            item = QListWidgetItem(entry.label)
            item.setData(_ENTRY_ROLE, entry)
            note = entry.reason if not entry.enabled else ""
            if not note:
                keyword = command_search.matched_keyword(query, entry)
                note = f"Also known as: {keyword}" if keyword else ""
            item.setData(_NOTE_ROLE, note)
            # A greyed row's reason can be longer than its line.
            item.setToolTip(entry.reason or entry.tip)
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)
        self._fit_height()

    def run_selected(self, *, clicked: bool = False) -> None:
        if not self.isVisible():
            return
        entry = self.selected_entry()
        if entry is None:
            return
        if not entry.enabled:
            self.flash_reason(entry.reason)
            return
        # The rows' state is the snapshot taken before the popup took focus; the live re-check
        # runs once focus is back (`run_palette_command`), since gates such as Undo follow focus.
        if not self._window.run_palette_command(entry.id):
            self.flash_reason(GONE_REASON)
            return
        self.hide()
        if clicked:
            _SwallowDoubleClick.install()

    def flash_reason(self, reason: str) -> None:
        self.footer.setText(reason)
        self.footer.setEnabled(True)
        self._flash.start(REASON_FLASH_MS)

    def _restore_footer(self) -> None:
        self.footer.setText(FOOTER_HINT)
        self.footer.setEnabled(False)

    def _move(self, step: int) -> None:
        count = self.list.count()
        if not count:
            return
        row = max(0, min(count - 1, self.list.currentRow() + step))
        self.list.setCurrentRow(row)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        widget, self._return_focus = self._return_focus, None
        self._window.restore_palette_focus(widget)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.edit and event.type() == QEvent.KeyPress:
            key = event.key()
            page = MAX_VISIBLE_ROWS - 1
            steps = {Qt.Key_Up: -1, Qt.Key_Down: 1, Qt.Key_PageUp: -page, Qt.Key_PageDown: page}
            if key in steps:
                self._move(steps[key])
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                self.run_selected()
                return True
            if key == Qt.Key_Escape:
                self.hide()
                return True
        return super().eventFilter(watched, event)
