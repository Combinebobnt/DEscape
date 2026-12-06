"""The viewer's half of the off-thread layer mask queue (TASK-031.94):
installing it with a queued GUI delivery, and seeding the masks a document
uses so a first visit to a level finds them loaded.

Correctness never depends on the seeding: a live paint or warm that meets a
cold mask demands it (mask_queue.live()). Seeding only moves the decode
ahead of the visit. The app and the zoom bench opt in
(ViewerWindow.enable_live_masks()); tests and tools stay synchronous unless
they install a queue themselves.
"""

from __future__ import annotations

from collections.abc import Iterable

from descape import asset_source, mask_queue, terrain_blend


def enable() -> mask_queue.MaskQueue:
    """Installs the process's queue once; later calls return it."""
    queue = mask_queue.installed()
    if queue is None:
        queue = mask_queue.MaskQueue(deliver=_post)
        mask_queue.install(queue)
    return queue


def _post(fn) -> None:
    from descape import margin_warm

    margin_warm.post_to_gui(fn)


def layer_mask_names(layer_ids: Iterable[int]) -> tuple[str, ...]:
    """The distinct mask names the layered terrain ids `layer_ids` blend through."""
    return tuple(dict.fromkeys(terrain_blend.layer_mask_name(int(tid)) for tid in layer_ids))


def speculate(names: Iterable[str], tile_pxs: Iterable[int]) -> int:
    """Queues each of `names` at each tile size's texture side, sizes in the
    order given (the anchor first), behind every demand. No queue, no work."""
    queue = mask_queue.installed()
    names = tuple(names)
    if queue is None or not names:
        return 0
    requests = []
    for size in dict.fromkeys(asset_source.terrain_texture_size(px) for px in tile_pxs):
        requests += [((name, size), lambda name=name: asset_source.terrain_mask_candidates(name)) for name in names]
    return queue.speculate(requests)
