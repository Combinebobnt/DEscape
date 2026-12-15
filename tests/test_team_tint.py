"""The sprite team tint (GH #82): descape/team_tint.py against a scalar
transcription of the game's decoded SpritesSLD_ps shader, and against numbers
sampled from an AoE2:DE capture of every player colour.

The transcription is written register by register from the shader listing, in
float64, with the shader's three runtime values as arguments; tinted() fixes
them as legacy mode, team luminance 1 and alpha = Rec.601 luma of the team
colour, the fit to the capture. The capture samples are (MAIN r, g, b,
coverage, captured r, g, b) per colour, GAIA first: numbers only, no game art.
The capture is a bilinear upscale of the game's render, so a single pixel is
blurred by its neighbours and the bounds below are loose; what they catch is a
tint that drifts back towards the old multiply (4-6x further off) or swaps
colours.
"""

from __future__ import annotations

import numpy as np
import pytest

from descape import composite_backend, sprite_art, team_tint

TEAMS = sprite_art.DE_TEAM_COLORS
_OFF_PALETTE = ((0, 0, 0), (37, 201, 90), (255, 255, 0), (1, 254, 128))


def _shader_pixel(main, m, team, a, lum=1.0, legacy=True):
    """SpritesSLD_ps's team block for one covered pixel; main and team in 0..1."""
    c = [ch * lum for ch in main]  # mul r2.yzw, r1.xxyz, cb0[30].y
    y = c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114  # dp3 r3.x
    k_legacy = m * (a - 0.5) + 0.5  # mad r4.y
    p_legacy = m * (0.5 - a) + a  # mad r4.x
    p, k = (p_legacy, k_legacy) if legacy else (a, 0.5)  # movc r3.yz
    below = y < p  # lt r3.w
    hi = ((y - 0.5) * 2 * (0.5 - k) + k) * 2  # add/add/mad/add r3.x
    base = [ch * (k + k) for ch in c] if below else [ch * hi for ch in c]  # movc r2.yzw
    w, lift = (y / p, 0.0) if below else ((1.0 - y) / (1.0 - p), 1.0)  # div; movc r3.xy
    bias = -0.0 if below else -1.0  # movc r3.z
    shade = [w * (t + bias) + lift for t in team]  # add r4.xyz; mad r3.xyz
    return [m * (s - b) + b for s, b in zip(shade, base, strict=True)]  # add r3.xyz; mad r1.xyz


def _reference(main_rgb, strength, team):
    """Unrounded 0..255 values."""
    t = [v / 255 for v in team]
    a = t[0] * 0.299 + t[1] * 0.587 + t[2] * 0.114
    out = _shader_pixel([v / 255 for v in main_rgb], strength / 255, t, a)
    return [min(255.0, max(0.0, v * 255)) for v in out]


def _layers(rows):
    """(1, N, 4) MAIN and PLAYERCOLOR from (r, g, b, m) rows, every pixel opaque."""
    main = np.array([[(r, g, b, 255) for r, g, b, _m in rows]], np.uint8)
    pc = np.zeros_like(main)
    pc[..., 0] = [m for *_rgb, m in rows]
    pc[..., 3] = 255
    return main, pc


@pytest.fixture(params=["numpy", "native"])
def backend(request, monkeypatch):
    if request.param == "native":
        if composite_backend.native is None:
            pytest.skip("native kernel not built")
    else:
        monkeypatch.setattr(composite_backend, "native", None)
    return request.param


@pytest.mark.parametrize("team", (*TEAMS, *_OFF_PALETTE))
def test_the_tint_is_the_decoded_shader(backend, team):
    """The float64 transcription rounded to nearest, for random MAIN and coverage, every team: exact
    except within 0.01 of a .5, where float32 may land either way (so truncation fails it)."""
    rng = np.random.default_rng(sum(team) + 1)
    rows = [(*(int(v) for v in rng.integers(0, 256, 3)), int(rng.integers(1, 256))) for _ in range(400)]
    rows += [(v, v, v, 255) for v in range(0, 256, 5)] + [(v, v, v, 1) for v in (0, 128, 255)]
    main, pc = _layers(rows)
    got = team_tint.tinted(main, pc, team)[0, :, :3].astype(int)
    raw = np.array([_reference(r[:3], r[3], team) for r in rows])
    want = np.floor(raw + 0.5).astype(int)
    near_half = np.abs(raw - np.floor(raw) - 0.5) < 0.01
    assert np.abs(got - want).max() <= 1 and (got == want)[~near_half].all(), team


def test_full_coverage_is_the_overlay_and_gaia_brightens():
    """At m = 1 the pivot is 0.5 for every colour: dark cloth scales T, light
    cloth lifts T towards white. GAIA's white is no identity: it doubles a dark grey."""
    main, pc = _layers([(64, 64, 64, 255), (192, 192, 192, 255)])
    dark, light = team_tint.tinted(main, pc, TEAMS[1])[0, :, :3].tolist()
    assert dark == [0, 0, 128] and light[2] == 255 and 0 < light[0] == light[1] < 192
    assert team_tint.tinted(main, pc, TEAMS[0])[0, 0, :3].tolist() == [128, 128, 128]


# Per colour, GAIA first: (MAIN r, g, b, coverage 0-255, captured r, g, b), from the capture's fit run.
CAPTURE_SAMPLES = (
    ((8, 8, 8, 255, 43, 43, 43), (48, 51, 48, 255, 108, 108, 108), (68, 72, 68, 255, 150, 150, 150),
     (96, 89, 75, 254, 188, 189, 190), (112, 112, 112, 255, 241, 241, 241), (136, 140, 136, 254, 247, 246, 248),
     (208, 192, 160, 255, 217, 216, 212), (0, 4, 8, 71, 0, 0, 0), (91, 91, 91, 244, 168, 168, 168),
     (240, 240, 224, 66, 244, 245, 243)),
    ((8, 8, 8, 255, 8, 8, 48), (48, 51, 48, 255, 10, 10, 130), (68, 72, 68, 255, 11, 11, 153),
     (96, 89, 75, 254, 4, 5, 191), (112, 112, 112, 255, 21, 21, 234), (136, 140, 136, 254, 38, 39, 255),
     (208, 192, 160, 255, 112, 111, 215), (0, 4, 8, 71, 3, 6, 4), (91, 91, 91, 244, 2, 2, 186),
     (240, 240, 224, 66, 240, 238, 245)),
    ((8, 8, 8, 255, 46, 6, 6), (48, 51, 48, 255, 128, 8, 8), (68, 72, 68, 255, 151, 8, 8),
     (96, 89, 75, 254, 186, 4, 5), (112, 112, 112, 255, 232, 18, 18), (136, 140, 136, 254, 255, 34, 35),
     (208, 192, 160, 255, 219, 108, 106), (0, 4, 8, 71, 0, 3, 5), (91, 91, 91, 244, 178, 2, 4),
     (240, 240, 224, 66, 252, 236, 228)),
    ((8, 8, 8, 255, 4, 29, 8), (48, 51, 48, 255, 6, 85, 19), (68, 72, 68, 255, 6, 101, 21),
     (96, 89, 75, 254, 2, 122, 22), (112, 112, 112, 255, 17, 158, 39), (136, 140, 136, 254, 33, 178, 56),
     (208, 192, 160, 255, 107, 179, 116), (0, 4, 8, 71, 0, 0, 3), (91, 91, 91, 244, 4, 116, 22),
     (240, 240, 224, 66, 239, 246, 229)),
    ((8, 8, 8, 255, 34, 34, 6), (48, 51, 48, 255, 104, 104, 17), (68, 72, 68, 255, 124, 124, 19),
     (96, 89, 75, 254, 150, 150, 22), (112, 112, 112, 255, 194, 194, 37), (136, 140, 136, 254, 217, 217, 54),
     (208, 192, 160, 255, 196, 194, 114), (0, 4, 8, 71, 0, 0, 0), (91, 91, 91, 244, 139, 140, 25),
     (240, 240, 224, 66, 248, 246, 218)),
    ((8, 8, 8, 255, 29, 47, 47), (48, 51, 48, 255, 70, 124, 125), (68, 70, 68, 255, 94, 171, 172),
     (88, 88, 88, 255, 89, 160, 161), (112, 112, 112, 255, 119, 215, 217), (136, 140, 136, 255, 140, 250, 253),
     (208, 192, 160, 255, 194, 250, 249), (0, 4, 8, 71, 0, 2, 4), (91, 91, 91, 244, 100, 155, 155),
     (240, 240, 224, 66, 222, 247, 248)),
    ((8, 8, 8, 255, 29, 10, 46), (48, 51, 48, 255, 73, 18, 125), (68, 70, 68, 255, 100, 24, 173),
     (88, 88, 88, 255, 95, 20, 162), (112, 112, 112, 255, 126, 25, 219), (136, 140, 136, 255, 150, 44, 254),
     (208, 192, 160, 255, 196, 140, 247), (0, 4, 8, 71, 0, 1, 1), (91, 91, 91, 244, 103, 41, 161),
     (240, 240, 224, 66, 223, 190, 245)),
    ((8, 8, 8, 255, 21, 21, 21), (48, 51, 48, 255, 54, 54, 54), (68, 70, 68, 255, 75, 75, 75),
     (88, 88, 88, 255, 70, 70, 70), (112, 112, 112, 255, 91, 91, 91), (136, 140, 136, 255, 113, 114, 116),
     (208, 192, 160, 255, 179, 179, 177), (0, 4, 8, 71, 0, 0, 1), (91, 91, 91, 244, 82, 82, 82),
     (240, 240, 224, 66, 214, 212, 206)),
    ((8, 8, 8, 255, 42, 25, 2), (48, 51, 48, 255, 124, 73, 7), (68, 70, 68, 255, 173, 103, 10),
     (88, 88, 88, 255, 163, 95, 8), (112, 112, 112, 255, 223, 130, 12), (136, 140, 136, 255, 255, 156, 28),
     (208, 192, 160, 255, 252, 198, 129), (0, 4, 8, 71, 0, 0, 0), (91, 91, 91, 244, 155, 102, 35),
     (240, 240, 224, 66, 249, 220, 176)),
)


def _rms(a, b):
    return float(np.sqrt(((np.asarray(a, float) - np.asarray(b, float)) ** 2).mean()))


@pytest.mark.parametrize("slot", range(len(TEAMS)))
def test_the_tint_tracks_the_game_capture(slot):
    """Each colour's samples sit within 20 levels RMS of the capture (12-19
    measured) and under a third of the old multiply's error (46-76)."""
    samples = CAPTURE_SAMPLES[slot]
    main, pc = _layers([s[:4] for s in samples])
    captured = [s[4:] for s in samples]
    got = team_tint.tinted(main, pc, TEAMS[slot])[0, :, :3]
    m = pc[0, :, :1] / 255
    multiply = main[0, :, :3] * (1 - m) + main[0, :, :3] * np.array(TEAMS[slot]) / 255 * m
    assert _rms(got, captured) < 20
    assert _rms(got, captured) < _rms(multiply, captured) / 3


def test_no_coverage_keeps_main_and_alpha():
    main, pc = _layers([(10, 200, 30, 255), (90, 90, 90, 0)])
    main[0, 1, 3] = 77
    pc[0, 1, 3] = 0
    out = team_tint.tinted(main, pc, TEAMS[2])
    assert out[0, 1].tolist() == [90, 90, 90, 77] and out[0, 0, 3] == 255
    assert team_tint.tinted(main, None, TEAMS[2]) is main
