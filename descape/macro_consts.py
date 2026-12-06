"""Constants the macro step modules share. A leaf: `macro_steps` builds its
registry from `macro_unit_steps` at import, so neither may import the other's
constants from it. `macro_steps` re-exports these under the same names."""

from __future__ import annotations

# A recorded coordinate is below this; no map DEscape opens comes near it.
COORD_LIMIT = 1 << 16
MODIFIERS = ("shift", "ctrl", "alt", "meta")
OWNER_MAX = 8
# Flip and Rotate Group's composed D4 element (mirror_tools.TRANSFORMS' names but the identity, which writes nothing), as a reader reads it.
TRANSFORM_ELEMENTS = {
    "r": "a quarter turn clockwise",
    "r2": "a half turn",
    "r3": "a quarter turn counterclockwise",
    "mx": "flipped West to North",
    "my": "flipped West to South",
    "d": "flipped on one diagonal",
    "a": "flipped on the other diagonal",
}
