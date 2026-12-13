"""Earlier terrain-blend models, put back for a review pack inject or a release render diff patch.

`tools/gen_review_pack.py`'s `layer-base-rank` inject and `tools/release_render_diff.py`'s
`layer-blend` entry share these, so both draw the same pre-TASK-605 keys.
"""

from __future__ import annotations

import numpy as np

# The empty-name layer mask before TASK-605 Step 4.
OLD_LAYER_MASK_FALLBACK = "neutral_50.png"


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
