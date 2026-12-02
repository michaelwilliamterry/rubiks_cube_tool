"""Live cube net (unfolded cube) panel drawn into a corner of the video.

Layout (standard cross):         U
                               L F R B
                                 D
Each face is 3x3, stickers indexed 0..8 left-to-right, top-to-bottom as seen when looking
at that face in the net (same order as kociemba's facelet string).
"""

import cv2
import numpy as np

from . import colors
from .cube import CENTER_COLOR, FACES

# Grid position (col, row) of each face in the cross, in face units.
NET_POS = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}


def empty_state():
    """54 stickers, all unknown except the fixed centers."""
    state = {f: [None] * 9 for f in FACES}
    for f in FACES:
        state[f][4] = CENTER_COLOR[f]
    return state


def state_from_observations(obs):
    """Cube net state from (facelet index, color, confidence) observations."""
    state = empty_state()
    for i, color, _ in obs:
        state[FACES[i // 9]][i % 9] = color
    return state


def known_count(state):
    return sum(c is not None for f in FACES for c in state[f])


def _frame(shape, cell, gap, margin, corner):
    face_px = 3 * cell + 2 * gap
    face_gap = 6
    W = 4 * face_px + 3 * face_gap + 2 * margin
    H = 3 * face_px + 2 * face_gap + 2 * margin + 22
    ih, iw = shape[:2]
    x0 = iw - W - 10 if "r" in corner else 10
    y0 = ih - H - 10 if "b" in corner else 10
    return face_px, face_gap, W, H, x0, y0


def net_layout(shape, cell=18, gap=2, margin=12, corner="br"):
    """Where draw_net puts things: (face -> (x, y) of its top-left cell, cell, gap)."""
    face_px, face_gap, W, H, x0, y0 = _frame(shape, cell, gap, margin, corner)
    top = y0 + margin + 20
    pos = {f: (x0 + margin + c * (face_px + face_gap), top + r * (face_px + face_gap))
           for f, (c, r) in NET_POS.items()}
    return pos, cell, gap


def draw_net(img, state, pending=None, title=None, cell=18, gap=2, margin=12, corner="br",
             highlight=()):
    """Draw the net onto img in place.
    state:     face -> 9 known colors (None = unknown)
    pending:   face -> 9 colors seen but not settled yet (drawn as a small inset square)
    highlight: faces currently in view (outlined in white)"""
    face_px, face_gap, W, H, x0, y0 = _frame(img.shape, cell, gap, margin, corner)

    roi = img[y0:y0 + H, x0:x0 + W]
    roi[:] = (roi * 0.3).astype(roi.dtype)

    title = title or f"cube state {known_count(state)}/54 known"
    cv2.putText(img, title, (x0 + margin, y0 + margin + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    top = y0 + margin + 20
    for f in FACES:
        fc, fr = NET_POS[f]
        fx = x0 + margin + fc * (face_px + face_gap)
        fy = top + fr * (face_px + face_gap)
        for i, label in enumerate(state[f]):
            r, c = divmod(i, 3)
            px, py = fx + c * (cell + gap), fy + r * (cell + gap)
            cv2.rectangle(img, (px, py), (px + cell, py + cell), colors.BGR[label], -1)
            if label is None:
                # Hatch unknown stickers so they read as "not seen yet", not as a grey color.
                cv2.line(img, (px + 3, py + cell - 3), (px + cell - 3, py + 3), (120, 120, 120), 1)
                p = pending[f][i] if pending else None
                if p is not None:
                    k = cell // 4
                    cv2.rectangle(img, (px + k, py + k), (px + cell - k, py + cell - k), colors.BGR[p], -1)
        if f in highlight:
            cv2.rectangle(img, (fx - 3, fy - 3), (fx + face_px + 2, fy + face_px + 2), (255, 255, 255), 1)
    return img
