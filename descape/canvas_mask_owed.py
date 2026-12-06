"""The live canvas's cores still owed a terrain layer mask (TASK-031.94).

A live paint that meets a cold layer mask leaves that block's exposed core
to a fallback and records it here, until a later paint draws the core for
real. One paint block can carry several owed cores (each partial exposure
clips its own), so entries are kept per block as (core, mask key) and a
drawn core pays only the entries it contains. Entries leave on a level or
reduction change and when they scroll out of view, so mask_owed() reaches
zero once the visible frame is complete.
"""

from __future__ import annotations

from PyQt5.QtCore import QRectF

BlockKey = tuple[int, int, int, int]  # (mip, k, block x, block y) in level pixels
MaskKey = tuple[str, int]


def _contains(outer: QRectF, inner: QRectF) -> bool:
    # QRectF.contains() is strict on float edges the block grid shares exactly; compare the edges instead.
    return (outer.left() <= inner.left() and outer.top() <= inner.top()
            and inner.right() <= outer.right() and inner.bottom() <= outer.bottom())


class OwedCores:
    def __init__(self):
        self._blocks: dict[BlockKey, list[tuple[QRectF, MaskKey]]] = {}

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._blocks.values())

    def entries(self) -> list[tuple[QRectF, MaskKey]]:
        return [entry for entries in self._blocks.values() for entry in entries]

    def owe(self, block: BlockKey, core: QRectF, key: MaskKey) -> None:
        """`core` of `block` drew a fallback while `key` loads; it replaces the entries it covers."""
        kept = [(c, k) for c, k in self._blocks.get(block, ()) if not _contains(core, c)]
        self._blocks[block] = [*kept, (QRectF(core), key)]

    def paid(self, block: BlockKey, core: QRectF) -> None:
        """`core` of `block` drew for real: the entries inside it are settled, others in the block stay."""
        kept = [(c, k) for c, k in self._blocks.get(block, ()) if not _contains(core, c)]
        if kept:
            self._blocks[block] = kept
        else:
            self._blocks.pop(block, None)

    def paid_within(self, mip: int, rect: QRectF) -> None:
        """A complete frame (a pre-rendered one) covered `rect` at `mip`: every entry inside it is settled."""
        for block in [b for b in self._blocks if b[0] == mip]:
            self.paid(block, rect)

    def prune(self, mip: int, k: int, visible: QRectF | None) -> None:
        """Keeps only `mip`'s entries at reduction `k`, and with `visible` those
        that intersect it, clipped to it: Qt exposes only a core's visible
        part, which must still pay it. Scrolled back in, the rest is exposed
        and owes afresh if its mask is still loading."""
        for block in list(self._blocks):
            if block[:2] != (mip, k):
                del self._blocks[block]
                continue
            if visible is not None:
                kept = [(c.intersected(visible), key) for c, key in self._blocks[block] if c.intersects(visible)]
                if kept:
                    self._blocks[block] = kept
                else:
                    del self._blocks[block]

    def cores_for(self, key: MaskKey) -> list[QRectF]:
        return [c for c, k in self.entries() if k == key]

    def clear(self) -> None:
        self._blocks = {}


def visible_scene_rect(painter, widget) -> QRectF | None:
    """The item-space rect a live paint's viewport shows: its device rect
    mapped back through the painter's device transform. None if singular."""
    from descape import zoom_preframe

    inverse, ok = painter.deviceTransform().inverted()
    if not ok:
        return None
    return inverse.mapRect(QRectF(zoom_preframe.viewport_device_rect(widget, widget.size())))
