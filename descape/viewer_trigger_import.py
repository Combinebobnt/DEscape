"""ViewerWindow's Import Triggers from Scenario (GH #318), in the File menu and
the trigger list's right-click menu: pick triggers from a file that is not
open and paste them into this one as one undo step, through
trigger_structural_edit()'s paste. trigger_import.py has the load contract;
the clipboard is never touched."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from descape import debug_log, trigger_import
from descape.scenario_io import parse_triggers
from descape.trigger_import_dialog import TriggerImportDialog
from descape.trigger_parse_progress import CANCELLED_MESSAGE, TriggerParseCancelled
from descape.viewer_file import OPEN_FILTER

ACTION_LABEL = "Import Triggers from Scenario…"
ACTION_TIP = "Pick triggers from another scenario file and add them to this one"
_CURRENT = object()


class _ViewerTriggerImportMixin:
    def _import_triggers_refusal(self) -> str | None:
        """Why the import is off, None when it is on. Write support is only known
        once this document's triggers are parsed, which the command does first."""
        if self.scenario is None:
            return "Open a scenario to import triggers into it"
        if (lock := self.game_data_lock_reason()) is not None:
            return lock
        if self.scenario.trigger_read_supported is False:
            return "This scenario's triggers can't be read, so none can be imported into it"
        if self.scenario.trigger_read_supported and not self.scenario.trigger_write_supported:
            return "This scenario's triggers are read-only"
        return None

    def import_triggers_from_scenario(self, anchor=_CURRENT) -> None:
        """The command. `anchor` is the trigger the import lands below (the
        right-click menu's row); by default the current one, as Paste."""
        if self._busy:
            return
        if (reason := self._import_triggers_refusal()) is not None:
            self._log_status(f"Cannot import triggers: {reason}", level=debug_log.WARNING)
            return
        # This document parsed first: reactivate() restores only a parsed one's class state.
        if not self._read_triggers():
            self._log_status(CANCELLED_MESSAGE)
            return
        if self._ensure_trigger_edits() is None:
            return
        if anchor is _CURRENT:
            anchor = self.trigger_panel.current_paste_anchor()
        path, _ = QFileDialog.getOpenFileName(self, "Import triggers from scenario", self._open_start_dir(), OPEN_FILTER)
        if not path:
            return
        source = self._read_import_source(path)
        if source is None:
            return
        # Refusals that hold for any selection (another game, an older format) are said before the picker.
        try:
            reason = self._paste_refusal(trigger_import.take_block(source, ()))
        except Exception as e:  # noqa: BLE001 (GUI boundary, as File > Open's catch-all)
            self._report_import_failure(path, e)
            return
        if reason:
            self._log_status(f"Cannot import from {source.path.name}: {reason}", level=debug_log.WARNING)
            self._warn("Import Triggers from Scenario", f"Cannot import from {source.path.name}: {reason}")
            return
        chosen: list = []

        def try_import(indices: list[int]) -> str:
            try:
                block = trigger_import.take_block(source, indices)
            except Exception as e:  # noqa: BLE001 (GUI boundary: logged, and the picker stays open)
                debug_log.error(f"Failed to import from {path}: {type(e).__name__}: {e}")
                return f"{type(e).__name__}: {e}"
            if reason := self._paste_refusal(block):
                return reason
            chosen.append(block)
            return ""

        dialog = TriggerImportDialog(source, try_import, self)
        accepted = dialog.exec_() == QDialog.Accepted
        dialog.deleteLater()
        if accepted and chosen:
            self.trigger_structural_edit("paste", [] if anchor is None else [anchor], arg=chosen[-1])

    def _read_import_source(self, path: str) -> trigger_import.ImportSource | None:
        """read_source() under the window's parse runner, with Cancel and no gc.freeze(); None once reported."""
        # The load runs before the parse runner's progress dialog, so a wait cursor covers it.
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with self._cancellable_trigger_read():
                return trigger_import.read_source(path, self.scenario, parse=self._parse_import_source)
        except TriggerParseCancelled:
            self._log_status(CANCELLED_MESSAGE)
        except trigger_import.ImportRefused as e:
            self._log_status(str(e), level=debug_log.WARNING)
            self._warn("Import Triggers from Scenario", str(e))
        except Exception as e:  # noqa: BLE001 (GUI boundary, as File > Open's catch-all)
            self._report_import_failure(path, e)
        finally:
            QApplication.restoreOverrideCursor()
        return None

    def _parse_import_source(self, loaded):
        # Lifted for the parse, whose progress dialog and Cancel button take over.
        QApplication.restoreOverrideCursor()
        try:
            return parse_triggers(loaded, freeze=False)
        finally:
            QApplication.setOverrideCursor(Qt.WaitCursor)

    def _report_import_failure(self, path: str, e: Exception) -> None:
        self._log_status(f"Failed to import from {path}: {type(e).__name__}: {e}", level=debug_log.ERROR)
        QMessageBox.critical(self, "Import failed", f"{type(e).__name__}: {e}")
