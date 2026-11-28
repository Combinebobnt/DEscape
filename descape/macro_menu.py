"""Tools > Record Macro, Run Macro Here, the Macros submenu and Manage
Macros…, plus the status bar's "Recording macro: N steps" label.

Record Macro is checkable: checking it starts a recording on the open map,
unchecking it stops the recording and shows the save prompt. Run Macro Here
runs the current macro (the last one saved, run or picked in the manager
this session, else the newest file) at the hovered tile. The three keyed
actions are gated in `_update_tool_enabled()` on document state only
(`regate()`), since a disabled QAction drops its shortcut; a macro's own
refusals are a status line when it runs.

The Macros submenu's rows are reread from the folder each time it opens
(`aboutToShow`). Each row runs the read-only part of a run's checks
(`ViewerWindow.macro_refusal()`) and greys out with the reason as its tooltip.

Kept out of the viewer family: this module is Qt, but owns no window state
beyond the widgets it stores on the window and the current macro.
"""

from __future__ import annotations

from PyQt5.QtWidgets import QAction, QLabel, QMenu

from descape import macro, macro_dialogs, macro_store

_RECORD_TIP = "Start recording your terrain edits as a macro; choose it again to stop and save"
_RUN_TIP = "Run the current macro at the hovered tile, as one undo step"
_MANAGE_TIP = "Rename, delete, re-anchor or run your saved macros"
_NO_MACROS_TEXT = "(No macros)"
_NO_MACROS_TIP = "Record Macro records one; each saved macro gets a row here"


def build(window, tools_menu: QMenu) -> None:
    """The Tools menu's macro rows and the status-bar label. Sets
    `window.macro_record_action`, `macro_run_action`, `macro_manage_action`,
    `macros_menu` and `macro_status_label`."""
    record = QAction("Re&cord Macro", window)
    record.setCheckable(True)
    record.setToolTip(_RECORD_TIP)
    record.triggered.connect(lambda checked: toggle_recording(window, checked))
    run = QAction("Run Macro &Here", window)
    run.setToolTip(_RUN_TIP)
    run.triggered.connect(lambda: run_current(window))
    manage = QAction("Ma&nage Macros…", window)
    manage.setToolTip(_MANAGE_TIP)
    manage.triggered.connect(lambda: macro_dialogs.manage(window))
    tools_menu.addAction(record)
    tools_menu.addAction(run)
    menu = tools_menu.addMenu("&Macros")
    menu.menuAction().setToolTip("Run one of your saved macros at the hovered tile")
    menu.setToolTipsVisible(True)
    menu.aboutToShow.connect(lambda: refresh_rows(window))
    tools_menu.addAction(manage)
    window.macro_record_action, window.macro_run_action, window.macro_manage_action = record, run, manage
    window.macros_menu = menu
    label = QLabel()
    label.setVisible(False)
    window.statusBar().addPermanentWidget(label)
    window.macro_status_label = label
    window._macro_current = None
    window._macro_any = bool(macro_store.existing_names())


def regate(window) -> None:
    """From `_update_tool_enabled()`: document state only, never a folder scan."""
    has_map = window.scenario is not None
    free = not window._replaying
    window.macro_record_action.setChecked(window._macro_recorder.is_recording)
    window.macro_record_action.setEnabled(free and (has_map or window._macro_recorder.is_recording))
    window.macro_run_action.setEnabled(free and has_map and window._macro_any)
    window.macro_run_action.setToolTip(_RUN_TIP if window._macro_any else "No macro saved yet: Record Macro records one")
    window.macro_manage_action.setEnabled(free)


def toggle_recording(window, checked: bool) -> None:
    if checked:
        if window._macro_recorder.is_recording:
            return
        if window.start_macro_recording():
            window._log_status("Recording a macro: Record Macro again stops it")
        else:
            window.macro_record_action.setChecked(False)
        return
    # Cancellable: the map stays, so Cancel (or Escape) keeps the recording going.
    if not window.macro_stop_and_prompt(cancellable=True):
        window.macro_record_action.setChecked(True)


def current_macro(window) -> macro.Macro | None:
    """The session's current macro, else the newest saved file."""
    macros, _failures = macro_store.load_all()
    chosen = next((m for m in macros if m.name == window._macro_current), None)
    return chosen or macro_store.newest(macros)


def run_current(window) -> None:
    mac = current_macro(window)
    if mac is None:
        window._log_status("Run Macro Here: no macro saved yet")
        return
    macro_dialogs.set_current(window, mac.name)
    window.run_macro(mac)


def refresh_rows(window) -> None:
    """Rereads the macros folder into the submenu, each row greyed with its refusal."""
    menu = window.macros_menu
    for action in menu.actions():
        menu.removeAction(action)
        if not action.isSeparator():
            action.deleteLater()
    macros, failures = macro_store.load_all()
    macros.sort(key=lambda m: macro_store.title_key(m.title))
    for mac in macros:
        row = QAction(mac.title.replace("&", "&&"), window)
        reason = window.macro_refusal(mac)
        count = len(mac.steps)
        tip = f"{macro.anchor_text(mac)}; {count} step{'' if count == 1 else 's'}"
        row.setToolTip(f"{tip} (unavailable: {reason})" if reason else tip)
        row.setEnabled(not reason)
        row.triggered.connect(lambda _checked=False, m=mac: _run_row(window, m))
        menu.addAction(row)
    if not macros:
        empty = QAction(_NO_MACROS_TEXT, window)
        empty.setToolTip(_NO_MACROS_TIP)
        empty.setEnabled(False)
        menu.addAction(empty)
    if failures:
        menu.addSeparator()
        noun = "file" if len(failures) == 1 else "files"
        summary = QAction(f"{len(failures)} macro {noun} could not be read", window)
        summary.setToolTip("Manage Macros… lists each one and why")
        summary.setEnabled(False)
        menu.addAction(summary)


def _run_row(window, mac: macro.Macro) -> None:
    # set_current() also re-reads "any macro saved": a file copied into the folder counts from its first run.
    macro_dialogs.set_current(window, mac.name)
    window.run_macro(mac)
