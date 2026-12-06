"""Tears the main window down while the QApplication still lives.

Without this, the window and its parentless QObjects (warm timers, labels, a
graphics scene) sit in uncollected reference cycles until interpreter exit,
where PyQt's atexit cleanup deletes every Python-owned parentless QObject
while walking sip's wrapper map. A delete there that frees a wrapper the walk
still holds makes it visit freed memory: a segfault after the last line of
output (TASK-031.100). After shutdown(), only module-held objects are left
for that cleanup, and none of their wrappers can be freed by it.
"""

from __future__ import annotations

import gc


def shutdown(window) -> None:
    """Stops the worker pools, deletes window and collects what it held.

    Call once the event loop has returned and window has closed, before the
    interpreter starts to exit."""
    from PyQt5.QtCore import QCoreApplication, QEvent

    from descape import asset_source, catalog_thumbs, margin_warm, sprite_prefetch, system_theme

    window._cancel_warms()  # closeEvent ran it too; repeated in case the window never closed
    asset_source.shutdown_prefetch_pool()
    sprite_prefetch.shutdown_pool()
    catalog_thumbs.shutdown_thumb_pool()
    system_theme.shutdown_pool()
    margin_warm.shutdown_pool()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    # No loop will deliver the rest; a queued worker result holds its warmer (and the warmer's timer).
    QCoreApplication.removePostedEvents(None)
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    # The caller still holds the dead wrapper; its attributes (warmers and their timers) go now.
    vars(window).clear()
    gc.unfreeze()  # a load's gc.freeze(); closeEvent undoes it, a quit without close does not
    gc.collect()
