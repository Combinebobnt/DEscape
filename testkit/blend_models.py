"""Earlier terrain-blend models, put back for a review pack inject.

`tools/gen_review_pack.py`'s `layer-base-rank` inject draws the pre-TASK-605 keys from these, and
its `layer-tie-hard` inject the pre-TASK-746.01 ties, which `tools/release_render_diff.py`'s
`layer-tie` entry shares, and its `layer-order-raw` inject the pre-TASK-746.07 draw order, which
the `layer-order` entry shares.
"""

from __future__ import annotations

import numpy as np


def base_rank_influences(real):
    """An influences() stand-in keyed as before TASK-605: neighbours ranked and bled by their own
    terrain with every layer cleared, then each candidate's own layer put back on its key."""

    def keys(tid_mirror, layer_mirror, xs, ys):
        out = real(tid_mirror, np.full_like(layer_mirror, -1), xs, ys)
        own = tid_mirror[np.asarray(ys), np.asarray(xs)].tolist()
        layer = layer_mirror[np.asarray(ys), np.asarray(xs)].tolist()
        for i, (tid, raw) in enumerate(zip(own, layer, strict=True)):
            lid = -1 if raw == tid else int(raw)
            if lid >= 0 or out[i] is not None:
                out[i] = (int(tid), lid, () if out[i] is None else out[i][2])
        return out

    return keys


def no_tie_bleeds(own, layer, eff, eff_prio, n_tids, n_layers, n_eff, prio_lut):
    """terrain_blend.tie_bleeds() as before TASK-746.01: no bleed at a tie, so it keeps a hard edge."""
    return np.zeros(n_tids.shape, dtype=bool)


def raw_draw_order(sources, prio_lut):
    """terrain_blend._draw_order() as before TASK-746.07: (effective priority, effective id, n_tid,
    n_layer) alone, so two layered sources of one effective terrain draw by raw base id."""
    return sorted(sources, key=lambda s: (int(prio_lut[s[0]]), *s))
