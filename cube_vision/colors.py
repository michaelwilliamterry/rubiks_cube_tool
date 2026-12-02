"""Rough sticker color labels from mean HSV (OpenCV ranges: H 0-179, S/V 0-255).

This is the step-2a classifier: fixed references measured with preview.py (see CLAUDE.md).
Step 2e replaces it with per-face normalisation against the center stickers.
"""

import numpy as np

COLOR_NAMES = ["white", "yellow", "green", "blue", "red", "orange"]

# Display colors (BGR) for overlays and the cube net.
BGR = {
    "white": (235, 235, 235),
    "yellow": (0, 220, 255),
    "green": (60, 190, 0),
    "blue": (220, 90, 0),
    "red": (30, 30, 220),
    "orange": (0, 130, 255),
    None: (80, 80, 80),
}

# Reference hues for the saturated colors. Green and blue are estimates until measured.
HUE_REF = {"red": 0.0, "orange": 10.0, "yellow": 21.0, "green": 65.0, "blue": 105.0}
WHITE_MAX_S = 110        # measured: white S 35-108 (pink tint, H 0-10 / 170-180)
WHITE_HUE = 4.0          # the room light tints white stickers slightly pink
WHITE_HUE_TOL = 20       # white's hue stays within this of WHITE_HUE
ALWAYS_WHITE_S = 60      # below this, hue is meaningless: white whatever the hue
# In shadow, green/blue lose saturation (a green center read S 108) but keep their hue
# (H 64), so between ALWAYS_WHITE_S and WHITE_MAX_S only white's own tint counts as white.


def hue_dist(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def classify(h, s, v):
    """Return (label, confidence 0..1)."""
    white_tint = hue_dist(h, WHITE_HUE) <= WHITE_HUE_TOL
    if s < ALWAYS_WHITE_S or (s < WHITE_MAX_S and white_tint):
        # Further from the threshold = more confident.
        return "white", float(np.clip((WHITE_MAX_S - s) / 50, 0, 1))
    dists = sorted((hue_dist(h, ref), name) for name, ref in HUE_REF.items())
    (d0, best), (d1, _) = dists[0], dists[1]
    # Confidence from how much closer the best reference is than the runner-up.
    conf = (d1 - d0) / max(d1 + d0, 1e-6)
    return best, float(np.clip(conf, 0, 1))


def mean_hsv(hsv_pixels):
    """Mean of an (N, 3) array of HSV pixels with a circular mean for hue."""
    p = hsv_pixels.astype(np.float64)
    ang = p[:, 0] * (2 * np.pi / 180)
    h = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 180 / (2 * np.pi)) % 180
    return h, p[:, 1].mean(), p[:, 2].mean()
